//! The honest prover's host: where the advice values come from (J12.1, J11.5). The runtime advice tape for the
//! AdviceL* rows, the tracer's advice words per inline call (Jolt's own builders, `InlineRegistration::build_advice`,
//! when the run is not traced), and the GLV check's own words (`templates::inlines::glv`).

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};

use jolt_inlines_fixtures as _;
use jolt_tracer::instruction::format::format_inline::FormatInline;
use jolt_tracer::instruction::format::InstructionFormat;
use jolt_tracer::instruction::inline::{find_inline_registration, InlineAdviceContext};

use super::exec::{MachineJ, CODE_BASE};
use super::templates::inlines::glv;
use crate::zkvm::jolt_eei::layout::{advice_write_range, Layout, ADVICE_WRITE_CALL_ID};

/// An advice value the host cannot supply (the honest prover's typed error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdviceError(pub String);

/// The machine as an inline's advice builder reads it: the registers, and aligned doublewords inside the window.
struct MachineView<'a>(&'a MachineJ);

impl InlineAdviceContext for MachineView<'_> {
    fn register(&self, index: usize) -> u64 {
        self.0.x[index]
    }

    fn load_doubleword(&mut self, address: u64) -> Option<u64> {
        self.0.ram.index(address).map(|k| self.0.ram.get(k))
    }
}

/// Jolt's advice words for the inline `word` from the machine's state (what the tracer's `VirtualAdvice` rows read).
fn inline_advice(word: u32, m: &MachineJ) -> Result<Vec<u64>, String> {
    let reg = find_inline_registration(word & 0x7f, (word >> 12) & 7, word >> 25).ok_or("no inline registered")?;
    let operands = FormatInline::parse(word);
    let words = catch_unwind(AssertUnwindSafe(|| (reg.build_advice)(operands, &mut MachineView(m))))
        .map_err(|_| "the advice builder panics".to_owned())?
        .map_err(|e| e.to_string())?;
    Ok(words.map(Vec::from).unwrap_or_default())
}

/// The honest prover's host (J11.5, J12.1). Per inline call, at its guest row: the upstream tracer's advice words
/// (the reference row evaluator derives them from the operands and memory) and, for
/// SECP256K1_GLVR_ADV, the pinning check's 16 words (`glv::advice` of the scalar at x[rs1]), in the order of
/// the template's ADVICE rows (`InlineTemplate::advice_rows`). Per AdviceLB/LH/LW/LD: the next 1, 2, 4 or 8 bytes of
/// the runtime tape (zero-extended; the template's SLLI/SRAI sign-extend), also for rd = x0, whose read only moves
/// the tape. Every queued word must be consumed by the instruction that queued it. Per VirtualHostIO advice write
/// (with [`HonestHost::with_host_io`]): the guest bytes Jolt appends to the tape (J12.3; `advice_write_range`),
/// so that the prover's tape is the tracer's whole tape (J12.1: the tape is existential, the honest prover takes the
/// tracer's).
///
/// [`HonestHost::with_forged_advice`] replaces every advice value by the given generator's (tests of refutation).
pub struct HonestHost {
    text_start: u64,
    text: std::sync::Arc<[u8]>,
    queue: VecDeque<u64>,
    /// The runtime advice tape (J12.1: existential, the prover's) and its read position.
    pub tape: Vec<u8>,
    pub tape_at: usize,
    /// The layout for VirtualHostIO's advice writes; `None`: they append nothing (a host for tests).
    host_io: Option<Layout>,
    /// The device's panic flag: set by any store into the panic doubleword ([`HonestHost::panic_stored`]).
    panic: bool,
    forged: Option<Box<dyn FnMut() -> Vec<u64>>>,
}

impl HonestHost {
    /// A host for the text bytes at `text_start` with the prover's tape.
    pub fn new(text_start: u64, text: Vec<u8>, tape: Vec<u8>) -> HonestHost {
        HonestHost {
            text_start,
            text: text.into(),
            queue: VecDeque::new(),
            tape,
            tape_at: 0,
            host_io: None,
            panic: false,
            forged: None,
        }
    }

    /// The host's state now, to continue from with [`HostState::resume`] (a checkpoint of the witness pass). Panics on a
    /// forged host.
    pub(super) fn state(&self) -> HostState {
        assert!(self.forged.is_none(), "a checkpoint of an honest host");
        HostState {
            text_start: self.text_start,
            text: self.text.clone(),
            queue: self.queue.clone(),
            tape_len: self.tape.len(),
            tape_at: self.tape_at,
            host_io: self.host_io,
            panic: self.panic,
        }
    }

    /// The host also makes VirtualHostIO's advice writes (J12.3) under `layout`, as the tracer does.
    pub fn with_host_io(mut self, layout: Layout) -> HonestHost {
        self.host_io = Some(layout);
        self
    }

    /// A dishonest host: before each guest row the queue is `words()`, and an exhausted queue gives 0.
    pub fn with_forged_advice(mut self, words: impl FnMut() -> Vec<u64> + 'static) -> HonestHost {
        self.forged = Some(Box::new(words));
        self
    }

    fn word_at(&self, pc_a: u64) -> Option<u32> {
        let o = pc_a.checked_sub(self.text_start)? as usize;
        let b = self.text.get(o..o + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// An honest host's state ([`HonestHost::state`]): the host continues from it as it would have from that point. The text
/// is shared and the queue (the current instruction's advice words) copied. The tape is kept by its length: it only
/// grows, by appends at its end, so the tape at the end of the run starts with the tape of every earlier point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HostState {
    text_start: u64,
    text: std::sync::Arc<[u8]>,
    queue: VecDeque<u64>,
    tape_len: usize,
    tape_at: usize,
    host_io: Option<Layout>,
    panic: bool,
}

impl HostState {
    /// The length of the host's tape at this state.
    pub(super) fn tape_len(&self) -> usize {
        self.tape_len
    }

    /// The host at this state, `tape` being the host's tape at the end of the same run.
    pub(super) fn resume(&self, tape: &[u8]) -> HonestHost {
        let HostState {
            text_start,
            ref text,
            ref queue,
            tape_len,
            tape_at,
            host_io,
            panic,
        } = *self;
        let tape = tape[..tape_len].to_vec();
        HonestHost {
            text_start,
            text: text.clone(),
            queue: queue.clone(),
            tape,
            tape_at,
            host_io,
            panic,
            forged: None,
        }
    }
}

impl HonestHost {
    /// The value of a mode-ADVICE row: `pc_a` is the instruction's PC, `row` the row's index in its template.
    pub fn next(&mut self, pc_a: u64, row: usize) -> Result<u64, AdviceError> {
        match self.queue.pop_front() {
            Some(v) => Ok(v),
            None if self.forged.is_some() => Ok(0),
            None => Err(AdviceError(format!("no advice word for row {row} of the instruction at {pc_a:#x}"))),
        }
    }

    /// Called before the guest row at `pc_f` executes, with the machine's state then (an inline call takes its
    /// advice words here, an AdviceL* its tape bytes). `traced`: the tracer's advice words and tape appends.
    pub fn begin(&mut self, m: &MachineJ, pc_f: u64, traced: Option<(&[u64], &[u8])>) -> Result<(), AdviceError> {
        let pc_a = CODE_BASE + pc_f;
        if let Some(words) = &mut self.forged {
            self.queue = words().into();
            return Ok(());
        }
        if !self.queue.is_empty() {
            return Err(AdviceError(format!("{} advice words left over before {pc_a:#x}", self.queue.len())));
        }
        let Some(w) = self.word_at(pc_a) else { return Ok(()) };
        match w & 0x7f {
            0x0b | 0x2b => {
                match traced {
                    Some((words, _)) => self.queue.extend(words),
                    None => self.queue.extend(inline_advice(w, m).map_err(|e| AdviceError(format!("the inline at {pc_a:#x} aborts: {e}")))?),
                }
                if (w & 0x7f, (w >> 12) & 7, w >> 25) == (0x0b, 7, 5) {
                    // SECP256K1_GLVR_ADV: the pinning check's words for the scalar at x[rs1] (J11.6).
                    let rs1 = m.x[((w >> 15) & 31) as usize];
                    let mut k = [0u64; 4];
                    for (i, l) in k.iter_mut().enumerate() {
                        let a = rs1.wrapping_add(8 * i as u64);
                        *l = MachineView(m).load_doubleword(a).ok_or_else(|| AdviceError(format!("the GLV scalar at {pc_a:#x}: unreadable {a:#x}")))?;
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
                            // flag in every byte, zero (`JoltDevice::load`; ), not as stored. Before,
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

    /// A cycle stored into the panic doubleword: the device's panic flag is set from now on, whatever the value
    /// (J5.4; the tracer's `JoltDevice::store`). A host read of the panic word sees the flag (J12.3's advice writes).
    pub fn panic_stored(&mut self) {
        self.panic = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::jolt_eei::layout::MemConfig;
    use crate::zkvm::prover::exec::WindowRam;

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
        host.begin(&m, 0, None).unwrap();
        assert_eq!(host.tape, vec![0; 16], "no store into the panic doubleword yet: flag 0, termination 0");
        host.panic_stored();
        host.begin(&m, 0, None).unwrap();
        assert_eq!(&host.tape[16..], &[[1u8; 8], [0; 8]].concat()[..], "the flag in every panic byte, termination 0");
    }
}
