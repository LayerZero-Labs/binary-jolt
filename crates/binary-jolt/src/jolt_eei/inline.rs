//! Dispatch of Jolt's inline instructions (custom-0 0x0B and custom-1 0x2B, Jolt's `INLINE`), identified by
//! (opcode, funct3, funct7). Jolt executes an inline as a registered virtual sequence whose architectural effect
//! is on memory only: the three register fields (`rs1`, `rs2` and `rs3`, the rd slot) hold pointers and stay
//! unchanged. The decode and the dispatch are the EEI's; the semantics of each inline live in a pure
//! module (`src/inlines/`) behind [`InlineBackend`].
//!
//! The pointer operands are the values the sequence's rows read: for an rs3 field of x0 that is Jolt's
//! instruction temporary vr40 ([`super::temps`], J3 spec J5.6 N8), which the caller substitutes. The advice
//! builders of all 27 registered kinds read only rs1 and rs2, so the rows' view is also the advice's.
//!
//! [`Pure`] runs that module; [`Unavailable`] (no inline semantics) fails every call.

use super::layout::MemError;
use crate::inlines::Invalid;
use std::collections::BTreeMap;

/// Guest memory as an inline sees it: aligned 8-byte words, with the EEI's layout checks.
pub trait InlineMemory {
    fn load(&mut self, address: u64) -> Result<u64, MemError>;
    fn store(&mut self, address: u64, value: u64) -> Result<(), MemError>;
}

/// Why an inline call aborts the run (Jolt's tracer panics in each case).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineError {
    /// The backend has no semantics for the word's key: for [`Pure`], Jolt's all-inlines registry has no inline
    /// there (the tracer panics "No inline registered").
    Unsupported,
    /// An access left Jolt's layout.
    Memory { address: u64, error: MemError },
    /// An access was not 8-byte aligned.
    Misaligned { address: u64 },
    /// An input Jolt's advice or sequence rejects.
    Invalid(Invalid),
}

/// (opcode, funct3, funct7) of an inline word.
pub fn key(word: u32) -> (u32, u32, u32) {
    (word & 0x7f, (word >> 12) & 7, word >> 25)
}

/// Jolt's registration name at the pin of an inline word's key (the 27 of the all-inlines registry), for the census.
pub fn jolt_name(word: u32) -> Option<&'static str> {
    crate::inlines::jolt_name(word)
}

/// Whether the sequence of the inline `word`'s kind reads its rs3 operand (J3 spec J11.2: the 19 kinds whose
/// template names x12: BLAKE3_KEYED64, BIGINT256_MUL and every secp256k1, grumpkin and P-256 kind). A call of
/// such a kind with rs3 = x0 uses vr40's leftover value as a pointer (N8).
pub fn reads_rs3(word: u32) -> bool {
    matches!(key(word), (0x0b, 1, 0x03) | (0x0b, 0, 0x04) | (0x0b, _, 0x05..=0x07))
}

/// The semantics of inline calls.
pub trait InlineBackend {
    /// Executes the inline `word` at `pc` (the call is the guest's `tick`-th instruction, from 0) with operand
    /// pointer values `ops` = [rs1, rs2, rs3] (rs3 = vr40 for an rs3 field of x0) on `mem`; `temp` is Jolt's
    /// instruction temporary vr40, which a kind whose sequence uses instruction temporaries leaves changed. An error
    /// aborts the run, as Jolt's tracer panics.
    fn call(&mut self, tick: u64, pc: u64, word: u32, ops: [u64; 3], temp: &mut u64, mem: &mut dyn InlineMemory) -> Result<(), InlineError>;

    /// A short name for reports.
    fn name(&self) -> &'static str;
}

/// No inline semantics: every call fails.
pub struct Unavailable;

impl InlineBackend for Unavailable {
    fn call(&mut self, _: u64, _: u64, _: u32, _: [u64; 3], _: &mut u64, _: &mut dyn InlineMemory) -> Result<(), InlineError> {
        Err(InlineError::Unsupported)
    }

    fn name(&self) -> &'static str {
        "none"
    }
}

/// The pure inline module (`crate::inlines`): Jolt's effect of each call of the 27
/// registered kinds, computed from the operands and memory (natively for the 14 kinds of the external guest programs, from
/// Jolt's rows for the other 13), stored through the EEI's memory.
#[derive(Default)]
pub struct Pure {
    /// Calls per kind.
    pub calls: BTreeMap<&'static str, u64>,
}

impl InlineBackend for Pure {
    fn call(&mut self, _: u64, _: u64, word: u32, ops: [u64; 3], temp: &mut u64, mem: &mut dyn InlineMemory) -> Result<(), InlineError> {
        use crate::inlines::{self, InlineFault, InlineOperands};
        let name = inlines::jolt_name(word).ok_or(InlineError::Unsupported)?;
        /// The EEI's memory under the module's trait; the module's refusal carries no reason, so the adapter keeps
        /// the EEI's.
        struct Adapt<'m> {
            mem: &'m mut dyn InlineMemory,
            error: Option<MemError>,
        }
        impl inlines::InlineMemory for Adapt<'_> {
            fn load(&mut self, address: u64) -> Result<u64, InlineFault> {
                self.mem.load(address).map_err(|e| {
                    self.error = Some(e);
                    InlineFault::Memory { address }
                })
            }
            fn store(&mut self, address: u64, value: u64) -> Result<(), InlineFault> {
                self.mem.store(address, value).map_err(|e| {
                    self.error = Some(e);
                    InlineFault::Memory { address }
                })
            }
        }
        let mut adapt = Adapt { mem, error: None };
        let ops = InlineOperands { rs1: ops[0], rs2: ops[1], rs3: ops[2] };
        let result = inlines::execute_word(word, ops, temp, &mut adapt).ok_or(InlineError::Unsupported)?;
        result.map_err(|f| match f {
            InlineFault::Memory { address } => {
                InlineError::Memory { address, error: adapt.error.expect("the EEI's memory gave its reason") }
            }
            InlineFault::Misaligned { address } => InlineError::Misaligned { address },
            InlineFault::Invalid(i) => InlineError::Invalid(i),
        })?;
        *self.calls.entry(name).or_default() += 1;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "inlines"
    }
}
