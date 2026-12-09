//! Jolt-compatible proof construction and verification (EEI kind 1).
//!
//! [`assemble`] builds the public inputs and witness from a guest program. [`frontend`] runs
//! the reductions in transcript order and [`e2e`] binds the statement, commitments, and openings.

pub mod advice;
pub mod advice_source;
pub mod assemble;
pub mod circuit;
pub mod e2e;
pub mod exec;
mod guest_trace;
pub mod frontend;
pub mod honest;
pub mod inputs;
pub mod modules;
pub mod keygen;
pub mod params;
pub mod program_slot;
pub mod ram;
pub mod shout_sparse;
pub mod sites;
pub mod slots;
pub mod stage;
pub mod table;
pub mod templates;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;
pub mod trace;
pub mod types;

use crate::pow::ParGrind;
use crate::protocol::Labeled;
use crate::protocol::VerifierTr;

/// The fixed EEI byte in the parameter-set identity (J4.1).
pub const JOLT_EEI_ID: u8 = 1;

/// The Jolt spec version string (J4.1 item 1).
pub const SPEC_VERSION: &[u8] = b"magnetar/jolt/register-selectors/v1";

/// `RAM_START` = code_base (J5.3, J9.1).
pub const RAM_START: u64 = 1 << 31;
/// The code-table index width bounds (J9.1: W_F_MIN, W_F_MAX; w_pc = w_f + 1).
pub const W_F_MIN: u32 = 8;
pub const W_F_MAX: u32 = 29;
/// Full-program mode bounds (J9.3): at most 2^15 table rows and 2^13 image doublewords.
pub const FULL_MODE_MAX_W_F: u32 = 15;
pub const FULL_MODE_MAX_IMAGE_WORDS: u64 = 1 << 13;
/// The longest template's rows after its entry (P4J.5; pinned in the spec:
/// NTT64_I32_POINTWISE_DOT6 has 3,311 rows).
pub const MAX_SEQ: usize = 3_310;
/// The RAM window's log2 doublewords (J14.3: 17 <= L <= 32).
pub const L_MIN: u32 = 17;
pub const L_MAX: u32 = 32;

/// The 128-cell register file (J3.1, J8.4): 7-bit register fields.
pub mod cells {
    pub const REG_BITS: u32 = 7;
    pub const COUNT: usize = 128;
    /// x0..x31: guest registers.
    pub const GUEST_END: u8 = 32;
    /// LR/SC reservations, word and doubleword (v32, v33).
    pub const RES_W: u8 = 32;
    pub const RES_D: u8 = 33;
    /// CSR cells (v34..v39): mtvec, mscratch, mepc, mcause, mtval, mstatus (MIE and MPIE only).
    pub const MTVEC: u8 = 34;
    pub const MSCRATCH: u8 = 35;
    pub const MEPC: u8 = 36;
    pub const MCAUSE: u8 = 37;
    pub const MTVAL: u8 = 38;
    pub const MSTATUS: u8 = 39;
    /// Sequence temporaries (Jolt's instruction registers v40..v47); `t0`..`t3` of J8 are 40..43. Cells 48..127 are
    /// Jolt's inline registers (`allocate_for_inline`); J12.4's strict-block cells s0..s6 are 120..126.
    pub const TEMP_START: u8 = 40;
}

/// The transcript bounds of every Jolt prover stage (the M block needs both, and the stages on the per-core pool move
/// the transcript to its workers).
pub trait ProverJ: ParGrind + Labeled + Send {}
impl<T: ParGrind + Labeled + Send> ProverJ for T {}
/// The transcript bounds of every Jolt verifier stage.
pub trait VerifierJ: VerifierTr + Labeled {}
impl<T: VerifierTr + Labeled> VerifierJ for T {}

/// Selects the error for a malformed witness or a rejected proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prover,
    Verifier,
}

/// Kind 1 is not admitted until J5's review (plan convention 8): the public verifier entry refuses it, and only
/// tests reach the kind-1 stages.
pub const fn admitted() -> bool {
    false
}

#[cfg(feature = "pcs-flock")]
pub mod keccak_shout;
