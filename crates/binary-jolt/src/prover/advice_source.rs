//! Where the honest prover's advice values come from (J12.1, J11.5): the runtime advice tape for the
//! AdviceL* rows, the tracer's advice words per inline call (J2's `inlines::effect`, all 27 kinds after J2F), and
//! the GLV check's own words (J4d's `templates::inlines::glv`). Frozen by the J4 skeleton.

/// The next advice value for a mode-ADVICE row.
pub trait AdviceSource {
    /// `pc_a` is the instruction's PC, `row` the row's index in its template (0 for a guest AdviceL* row).
    fn next(&mut self, pc_a: u64, row: usize) -> Result<u64, AdviceError>;
}

/// An advice value the source cannot supply (the honest prover's typed error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdviceError(pub String);

use super::exec::{Host, MachineJ, CODE_BASE};
use super::templates::inlines::glv;
use crate::inlines::{self as j2i, InlineFault, InlineOperands};
use crate::jolt_eei::layout::Layout;
use crate::jolt_eei::machine::{advice_write_range, TraceDigest, ADVICE_WRITE_CALL_ID};
use std::collections::VecDeque;

/// A source with no advice (programs without ADVICE rows).
pub struct NoAdvice;

impl Host for NoAdvice {}

impl AdviceSource for NoAdvice {
    fn next(&mut self, pc_a: u64, row: usize) -> Result<u64, AdviceError> {
        Err(AdviceError(format!("no advice for row {row} of the instruction at {pc_a:#x}")))
    }
}

/// Values in order, whatever the row (tests).
#[derive(Clone, Debug, Default)]
pub struct QueueAdvice(pub VecDeque<u64>);

impl Host for QueueAdvice {}

impl AdviceSource for QueueAdvice {
    fn next(&mut self, pc_a: u64, row: usize) -> Result<u64, AdviceError> {
        self.0.pop_front().ok_or_else(|| AdviceError(format!("advice exhausted at row {row} of the instruction at {pc_a:#x}")))
    }
}

/// The window's memory as an inline's advice builder reads it (aligned doublewords inside the window).
struct WindowView<'a>(&'a MachineJ);

impl j2i::InlineMemory for WindowView<'_> {
    fn load(&mut self, address: u64) -> Result<u64, InlineFault> {
        match self.0.ram.index(address) {
            Some(k) => Ok(self.0.ram.get(k)),
            None if address % 8 != 0 => Err(InlineFault::Misaligned { address }),
            None => Err(InlineFault::Memory { address }),
        }
    }
    fn store(&mut self, address: u64, _: u64) -> Result<(), InlineFault> {
        Err(InlineFault::Memory { address })
    }
}

/// The honest prover's host (J11.5, J12.1). Per inline call, at its guest row: the upstream tracer's advice words
/// (the reference row evaluator derives them from the operands and memory) and, for
/// SECP256K1_GLVR_ADV, the pinning check's 16 words (J4d's `glv::advice` of the scalar at x[rs1]), in the order of
/// the template's ADVICE rows (`InlineTemplate::advice_rows`). Per AdviceLB/LH/LW/LD: the next 1, 2, 4 or 8 bytes of
/// the runtime tape (zero-extended; the template's SLLI/SRAI sign-extend), also for rd = x0, whose read only moves
/// the tape. Every queued word must be consumed by the instruction that queued it. Per VirtualHostIO advice write
/// (with [`HonestHost::with_host_io`]): the guest bytes Jolt appends to the tape (J12.3; J2's `advice_write_range`),
/// so that the prover's tape is the tracer's whole tape (J12.1: the tape is existential, the honest prover takes the
/// tracer's) and the trace digest absorbs the appends at the instruction that makes them, as J2's.
pub struct HonestHost {
    text_start: u64,
    text: Vec<u8>,
    queue: VecDeque<u64>,
    /// The runtime advice tape (J12.1: existential, the prover's) and its read position.
    pub tape: Vec<u8>,
    pub tape_at: usize,
    digested: (usize, usize),
    /// The layout for VirtualHostIO's advice writes; `None`: they append nothing (a host for tests).
    host_io: Option<Layout>,
    /// The device's panic flag: set by any store into the panic doubleword ([`Host::panic_stored`]).
    panic: bool,
}

impl HonestHost {
    /// A host for the text bytes at `text_start` with the prover's tape.
    pub fn new(text_start: u64, text: Vec<u8>, tape: Vec<u8>) -> HonestHost {
        let digested = (tape.len(), 0);
        HonestHost { text_start, text, queue: VecDeque::new(), tape, tape_at: 0, digested, host_io: None, panic: false }
    }

    /// The host also makes VirtualHostIO's advice writes (J12.3) under `layout`, as the tracer does.
    pub fn with_host_io(mut self, layout: Layout) -> HonestHost {
        self.host_io = Some(layout);
        self
    }

    fn word_at(&self, pc_a: u64) -> Option<u32> {
        let o = pc_a.checked_sub(self.text_start)? as usize;
        let b = self.text.get(o..o + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl AdviceSource for HonestHost {
    fn next(&mut self, pc_a: u64, row: usize) -> Result<u64, AdviceError> {
        self.queue.pop_front().ok_or_else(|| AdviceError(format!("no advice word for row {row} of the instruction at {pc_a:#x}")))
    }
}

impl HonestHost {
    fn prepare(&mut self, m: &MachineJ, pc_f: u64, traced: Option<(&[u64], &[u8])>) -> Result<(), AdviceError> {
        let pc_a = CODE_BASE + pc_f;
        if !self.queue.is_empty() {
            return Err(AdviceError(format!("{} advice words left over before {pc_a:#x}", self.queue.len())));
        }
        let Some(w) = self.word_at(pc_a) else { return Ok(()) };
        match w & 0x7f {
            0x0b | 0x2b => {
                let reg = |shift: u32| m.x[((w >> shift) & 31) as usize];
                let ops = InlineOperands { rs1: reg(15), rs2: reg(20), rs3: reg(7) };
                let mut view = WindowView(m);
                if let Some((words, _)) = traced {
                    self.queue.extend(words);
                } else {
                    let words = j2i::advice::for_word(w, ops, &mut view).map_err(|f| AdviceError(format!("the inline at {pc_a:#x} aborts: {f:?}")))?;
                    self.queue.extend(words);
                }
                if (w & 0x7f, (w >> 12) & 7, w >> 25) == (0x0b, 7, 5) {
                    // SECP256K1_GLVR_ADV: the pinning check's words for the scalar at x[rs1] (J11.6).
                    let mut k = [0u64; 4];
                    for (i, l) in k.iter_mut().enumerate() {
                        *l = j2i::InlineMemory::load(&mut view, ops.rs1.wrapping_add(8 * i as u64))
                            .map_err(|f| AdviceError(format!("the GLV scalar at {pc_a:#x}: {f:?}")))?;
                    }
                    self.queue.extend(glv::advice(k));
                }
            }
            0x5b if (w >> 12) & 7 == 0 && w >> 25 <= 3 => {
                let n = 1usize << (w >> 25);
                let bytes = self.tape.get(self.tape_at..self.tape_at + n).ok_or_else(|| AdviceError(format!("the advice tape ends at {pc_a:#x}")))?;
                let mut v = [0u8; 8];
                v[..n].copy_from_slice(bytes);
                self.tape_at += n;
                if (w >> 7) & 31 != 0 {
                    self.queue.push_back(u64::from_le_bytes(v));
                }
            }
            0x5b if (w >> 12) & 7 == 2 && (w >> 7) & 31 == 0 => {
                // VirtualHostIO with x10 = ADVICE_WRITE_CALL_ID: append the guest bytes [x11, x11 + x12) (J12.3).
                if let Some((_, appended)) = traced {
                    self.tape.extend_from_slice(appended);
                } else if let Some(l) = &self.host_io {
                    if m.x[10] as u32 == ADVICE_WRITE_CALL_ID {
                        if let Some(range) = advice_write_range(l, m.x[11], m.x[12]) {
                            // The tracer reads the panic and termination doublewords through its device: the panic
                            // flag in every byte, zero (`JoltDevice::load`; J2 `Device::byte`), not as stored. Before,
                            // such a write was refused, an honest run the prover could not prove (security review
                            // D, V4).
                            let panic = self.panic as u8;
                            let byte = |a: u64| {
                                if (l.panic..l.termination).contains(&a) {
                                    panic
                                } else if (l.termination..l.io_end).contains(&a) {
                                    0
                                } else {
                                    m.ram.index(a & !7).map_or(0, |k| (m.ram.get(k) >> (8 * (a & 7))) as u8)
                                }
                            };
                            self.tape.extend(range.map(byte));
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl Host for HonestHost {
    fn begin(&mut self, m: &MachineJ, pc_f: u64) -> Result<(), AdviceError> {
        self.prepare(m, pc_f, None)
    }

    fn begin_traced(&mut self, m: &MachineJ, pc_f: u64, words: &[u64], appended: &[u8]) -> Result<(), AdviceError> {
        self.prepare(m, pc_f, Some((words, appended)))
    }

    fn panic_stored(&mut self) {
        self.panic = true;
    }

    fn absorb_tape(&mut self, digest: &mut TraceDigest) {
        if self.tape.len() > self.digested.0 {
            digest.absorb_tape(&self.tape[self.digested.0..]);
        }
        if self.tape_at != self.digested.1 {
            digest.absorb(TraceDigest::READ);
            digest.absorb(self.tape_at as u64);
        }
        self.digested = (self.tape.len(), self.tape_at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_eei::layout::MemConfig;
    use crate::prover::exec::WindowRam;

    /// Security review D, V4: an advice write over the panic and termination doublewords appends the device's bytes,
    /// the panic flag (set by any store into the panic doubleword, whatever the value) and zero, never the RAM words
    /// a proof holds there (the termination word holds 1 after the SDK's exit).
    #[test]
    fn advice_writes_read_the_device_view_of_panic_and_termination() {
        let config = MemConfig {
            max_input_size: 64,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 64,
            stack_size: 4096,
            heap_size: 4096,
            program_size: 4,
        };
        let layout = Layout::new(&config).unwrap();
        let host_io = 0x5Bu32 | 2 << 12;
        let mut host = HonestHost::new(CODE_BASE, host_io.to_le_bytes().to_vec(), Vec::new()).with_host_io(layout);
        let io = layout.io_start();
        let mut ram = WindowRam::new(io, 17);
        ram.set((layout.panic - io) / 8, 0x0101);
        ram.set((layout.termination - io) / 8, 1);
        let mut m = MachineJ::new(0, 9, ram);
        (m.x[10], m.x[11], m.x[12]) = (ADVICE_WRITE_CALL_ID as u64, layout.panic, 16);
        host.begin(&m, 0).unwrap();
        assert_eq!(host.tape, vec![0; 16], "no store into the panic doubleword yet: flag 0, termination 0");
        host.panic_stored();
        host.begin(&m, 0).unwrap();
        assert_eq!(&host.tape[16..], &[[1u8; 8], [0; 8]].concat()[..], "the flag in every panic byte, termination 0");
    }
}
