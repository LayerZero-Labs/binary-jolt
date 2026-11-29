//! The advice host of the tracer path's per-group layer (`tracer_group`, `tracer_layer`): the honest prover's
//! advice, taken from Jolt's tracer instead of computed by the executor path's host.
//!
//! - Inline calls (0x0B, 0x2B): the tracer's advice words for the call, in the order its VirtualAdvice rows wrote them
//!   (J11.5: the honest prover supplies the tracer's words), then for SECP256K1_GLVR_ADV the pinning check's 16 words
//!   (J11.6), which are binary-jolt's own and computed here from the scalar at x[rs1]. The tracer's advice words of other
//!   lowerings (DIV/REM's quotient and remainder) are Jolt's, not kind 1's, and are dropped.
//! - AdviceLB/LH/LW/LD (0x5B, funct3 0): the next 1, 2, 4 or 8 bytes of the run's final advice tape. The tape is
//!   append-only (J12.1, J12.3), so the bytes at a read position are the same at the end of the run as when the read
//!   happened.
//! - VirtualHostIO advice writes (x10 = ADVICE_WRITE_CALL_ID, J12.3): recomputed by kind 1's host semantics (J2's
//!   `advice_write_range`, the panic and termination words refused) from the guest doublewords the layer seeded, and
//!   checked against the final tape at the tape's length then (`tape_len`), which then grows by the appended bytes.
//!   Without [`TracerHost::with_host_io`] an accepted advice write is refused (fail closed).
//!
//! The trace digest is not computed on this path (`Host::absorb_tape` keeps its no-op default).

use super::advice_source::{AdviceError, AdviceSource};
use super::exec::{Host, MachineJ, CODE_BASE};
use super::templates::inlines::glv;
use crate::jolt_eei::layout::Layout;
use crate::jolt_eei::machine::{advice_write_range, ADVICE_WRITE_CALL_ID};
use std::collections::{HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// SECP256K1_GLVR_ADV's word fields (opcode 0x0B, funct3 7, funct7 5).
fn is_glvr_adv(w: u32) -> bool {
    (w & 0x7f, (w >> 12) & 7, w >> 25) == (0x0b, 7, 5)
}

/// VirtualHostIO (0x5B, funct3 2, rd = x0).
fn is_host_io(w: u32) -> bool {
    w & 0x7f == 0x5b && (w >> 12) & 7 == 2 && (w >> 7) & 31 == 0
}

/// A hasher for window indices (Fibonacci hashing of the u64, rotated so the low and the top bits are mixed; the set is
/// the layer's own, keyed by window indices).
#[derive(Default)]
pub struct IndexHasher(u64);

impl Hasher for IndexHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_u64(&mut self, v: u64) {
        // The product's high half is well mixed, its low half not for strided indices (a stride of 2^m leaves m low
        // bits 0); the table takes its bucket from the hash's low bits and its tag from the top ones, so both get the
        // product's mixed middle.
        self.0 = v.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32);
    }
}

/// The chunk's known window indices.
pub(crate) type KnownSet = HashSet<u64, BuildHasherDefault<IndexHasher>>;

/// The tracer-fed host of one replay task (one chunk; [`TracerHost::reset`] reuses it for the next one).
pub struct TracerHost {
    text_start: u64,
    text: Arc<Vec<u8>>,
    tape: Arc<Vec<u8>>,
    /// The read position in the tape (a prefix sum of the AdviceL* widths before this instruction).
    pub tape_at: usize,
    /// The tape's length so far by kind 1's host semantics (the tracer's length at the chunk start, then the advice
    /// writes' appends); the orchestration compares it with the next chunk's start and with the final tape.
    pub tape_len: usize,
    /// The window index of the panic doubleword (`GroupOut::panic_store`).
    pub panic_k: Option<u64>,
    host_io: Option<Layout>,
    /// The window indices whose value the task's RAM already holds from this chunk (window word 0, the doublewords
    /// earlier groups seeded or stored): a later group's record of one must agree with it (`tracer_group`, within a
    /// chunk).
    pub(crate) known: KnownSet,
    /// Set when the host refuses because the tracer's data disagrees with kind 1's (an appended byte, an append past
    /// the tracer's tape), as opposed to kind 1's own refusals: the layer reports it as a divergence.
    pub(crate) divergence: Option<String>,
    /// The layer's per-group buffers and the decoded records (kept for their allocations).
    pub(crate) scratch: super::tracer_group::Scratch,
    pub(crate) records: super::tracer_group::GroupRecords,
    /// The current group's tracer advice words, not yet handed to an inline call.
    pending: VecDeque<u64>,
    /// The words of the current instruction, consumed by its ADVICE rows.
    queue: VecDeque<u64>,
}

impl TracerHost {
    /// A host for the text bytes at `text_start`, the run's final advice tape and the read position at the chunk
    /// start.
    pub fn new(text_start: u64, text: Arc<Vec<u8>>, tape: Arc<Vec<u8>>, tape_at: usize) -> TracerHost {
        let mut known = KnownSet::default();
        known.insert(0);
        TracerHost {
            text_start,
            text,
            tape,
            tape_at,
            tape_len: 0,
            panic_k: None,
            host_io: None,
            known,
            divergence: None,
            scratch: Default::default(),
            records: Default::default(),
            pending: VecDeque::new(),
            queue: VecDeque::new(),
        }
    }

    /// A refusal because the tracer's data disagrees with kind 1's.
    fn diverge(&mut self, why: String) -> AdviceError {
        self.divergence = Some(why.clone());
        AdviceError(why)
    }

    /// The host for the next chunk on the same worker, keeping its buffers' and set's allocations: the text, the
    /// tape and the tape's read position and length at that chunk's start (the device and the host-IO layout stay).
    pub fn reset(&mut self, text_start: u64, text: Arc<Vec<u8>>, tape: Arc<Vec<u8>>, tape_at: usize, tape_len: usize) {
        self.text_start = text_start;
        self.text = text;
        self.tape = tape;
        self.tape_at = tape_at;
        self.tape_len = tape_len;
        self.known.clear();
        self.known.insert(0);
        self.divergence = None;
        self.pending.clear();
        self.queue.clear();
    }

    /// The panic doubleword's window index.
    pub fn with_device(mut self, panic_k: Option<u64>) -> TracerHost {
        self.panic_k = panic_k;
        self
    }

    /// VirtualHostIO's advice writes under `layout`, the tape being `tape_len` bytes long at the chunk start.
    pub fn with_host_io(mut self, layout: Layout, tape_len: usize) -> TracerHost {
        self.host_io = Some(layout);
        self.tape_len = tape_len;
        self
    }

    /// Starts a group: the tracer's advice words for its instruction.
    pub fn begin_group(&mut self, advice: &[u64]) {
        self.divergence = None;
        self.pending.clear();
        self.queue.clear();
        self.pending.extend(advice);
    }

    /// Ends a group: every tracer word of an inline call was handed out and every queued word consumed (else the
    /// template and the tracer disagree on the call's advice).
    pub fn end_group(&self, pc_a: u64) -> Result<(), AdviceError> {
        if !self.pending.is_empty() || !self.queue.is_empty() {
            return Err(AdviceError(format!(
                "the instruction at {pc_a:#x} left {} tracer advice words and {} queued words unused",
                self.pending.len(),
                self.queue.len()
            )));
        }
        Ok(())
    }

    /// The instruction word at `pc_a`, if it is in the text.
    pub fn word_at(&self, pc_a: u64) -> Option<u32> {
        let o = usize::try_from(pc_a.checked_sub(self.text_start)?).ok()?;
        let b = self.text.get(o..o.checked_add(4)?)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// The bytes an advice write at the VirtualHostIO word `w` with registers `x` appends, by kind 1's host semantics
    /// (none if it is not an advice write, Jolt ignores the call, or the host has no layout).
    fn host_io_range(&self, w: u32, x: &[u64; 128]) -> Option<Range<u64>> {
        let l = self.host_io.as_ref()?;
        if !is_host_io(w) || x[10] as u32 != ADVICE_WRITE_CALL_ID {
            return None;
        }
        advice_write_range(l, x[11], x[12])
    }

    /// The byte addresses of the doublewords the host itself reads at the instruction at `pc_a` with registers `x`:
    /// the GLV scalar's four for SECP256K1_GLVR_ADV, every doubleword of an advice write's range for VirtualHostIO.
    /// The layer requires each one with a window index among the group's seeded doublewords (strict RAM).
    pub fn reads_at(&self, pc_a: u64, x: &[u64; 128]) -> Vec<u64> {
        let mut out = Vec::new();
        self.reads_into(pc_a, x, &mut out);
        out
    }

    /// [`TracerHost::reads_at`] into `out` (cleared first).
    pub fn reads_into(&self, pc_a: u64, x: &[u64; 128], out: &mut Vec<u64>) {
        out.clear();
        match self.word_at(pc_a) {
            Some(w) if is_glvr_adv(w) => {
                let rs1 = x[((w >> 15) & 31) as usize];
                out.extend((0..4).map(|i| rs1.wrapping_add(8 * i)));
            }
            Some(w) => {
                if let Some(r) = self.host_io_range(w, x) {
                    out.extend((r.start & !7..r.end).step_by(8));
                }
            }
            None => {}
        }
    }
}

impl AdviceSource for TracerHost {
    fn next(&mut self, pc_a: u64, row: usize) -> Result<u64, AdviceError> {
        // The template wants more words than the tracer gave the call: a divergence.
        match self.queue.pop_front() {
            Some(w) => Ok(w),
            None => Err(self.diverge(format!("no advice word for row {row} of the instruction at {pc_a:#x}"))),
        }
    }
}

impl Host for TracerHost {
    fn begin(&mut self, m: &MachineJ, pc_f: u64) -> Result<(), AdviceError> {
        let pc_a = CODE_BASE + pc_f;
        if !self.queue.is_empty() {
            return Err(AdviceError(format!("{} advice words left over before {pc_a:#x}", self.queue.len())));
        }
        let Some(w) = self.word_at(pc_a) else { return Ok(()) };
        if !matches!(w & 0x7f, 0x0b | 0x2b) {
            self.pending.clear();
        }
        match w & 0x7f {
            0x0b | 0x2b => {
                self.queue.extend(self.pending.drain(..));
                if is_glvr_adv(w) {
                    // J11.6: the pinning check's words for the scalar at x[rs1] (four doublewords the group read).
                    let rs1 = m.x[((w >> 15) & 31) as usize];
                    let mut k = [0u64; 4];
                    for (i, l) in k.iter_mut().enumerate() {
                        let a = rs1.wrapping_add(8 * i as u64);
                        let idx = m.ram.index(a).ok_or_else(|| AdviceError(format!("the GLV scalar at {pc_a:#x}: {a:#x} is outside the window")))?;
                        *l = m.ram.get(idx);
                    }
                    self.queue.extend(glv::advice(k));
                }
            }
            0x5b if (w >> 12) & 7 == 0 && w >> 25 <= 3 => {
                let n = 1usize << (w >> 25);
                let bytes = self
                    .tape
                    .get(self.tape_at..self.tape_at + n)
                    .ok_or_else(|| AdviceError(format!("the advice tape ends at {pc_a:#x}")))?;
                let mut v = [0u8; 8];
                v[..n].copy_from_slice(bytes);
                self.tape_at += n;
                if (w >> 7) & 31 != 0 {
                    self.queue.push_back(u64::from_le_bytes(v));
                }
            }
            _ if is_host_io(w) && m.x[10] as u32 == ADVICE_WRITE_CALL_ID => {
                let Some(l) = self.host_io.as_ref() else {
                    return Err(AdviceError(format!("an advice write at {pc_a:#x} without the host's layout")));
                };
                let Some(range) = advice_write_range(l, m.x[11], m.x[12]) else { return Ok(()) };
                // J2 reads the panic and termination doublewords through the device (the flag, zero), not as stored.
                if range.start < l.io_end && l.panic < range.end {
                    return Err(AdviceError(format!("an advice write at {pc_a:#x} reads the panic or termination word")));
                }
                let n = (range.end - range.start) as usize;
                let at = self.tape_len;
                let byte = |a: u64| m.ram.index(a & !7).map_or(0, |k| (m.ram.get(k) >> (8 * (a & 7))) as u8);
                let mismatch = match self.tape.get(at..at + n) {
                    None => Some(format!("the advice write at {pc_a:#x} appends past the tracer's tape")),
                    Some(tape) => range.enumerate().find(|&(i, a)| byte(a) != tape[i]).map(|(i, a)| {
                        format!("the advice write at {pc_a:#x} appends {:#04x} at tape byte {}, the tracer's tape has {:#04x}", byte(a), at + i, tape[i])
                    }),
                };
                if let Some(why) = mismatch {
                    return Err(self.diverge(why));
                }
                self.tape_len += n;
            }
            _ => {}
        }
        Ok(())
    }
}
