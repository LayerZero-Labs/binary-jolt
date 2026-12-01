//! binary-jolt (specs/binary-jolt/jolt.md): EEI kind 1, the Jolt-compatible mode. Experimental and
//! **not admitted** ([`admitted`] is false until J5's review).
//!
//! This module tree fixes the types, the enum variants and the stage signatures of the Jolt mode. A stage that is
//! not implemented yet fails closed: the prover returns
//! `Error::Witness`, the verifier `Error::Reject`, both with the message [`not_implemented`] gives.
//!
//! | Module | Owner | Spec |
//! |---|---|---|
//! | [`mod@self`], [`types`], [`frontend`], [`e2e`], [`testkit`] (synthetic part), [`stage::mblock`] | J4.0 | J0, J3, J13.2 |
//! | [`params`], [`keygen`], `crate::statement_jolt` | J4s | J4, J13.1, J14 |
//! | [`table`], [`templates`] (the API, `templates/mod.rs`), [`stage::next`] | J4b1 | J9.1-J9.3 (mode 0), J5.7 |
//! | [`stage::shout`], [`program_slot`], [`shout_sparse`] | J4b2 | J9.3 (mode 1), J9.4, J9.5 |
//! | [`ram`], [`stage::ram`], [`stage::trees_a`] | J4a | J6 |
//! | [`advice`] | J4c | J7 |
//! | [`templates::inlines`], [`templates::virt`], [`stage::routers`] (the Routers' kind-1 wiring) | J4d | J11, J12 |
//! | [`templates::traps`], [`templates::atomic`], [`templates::system`], [`stage::register`], [`stage::trees_b`] | J4g | J8 |
//! | [`exec`], [`trace`], [`advice_source`], [`honest`], [`testkit`] (honest part) | J4x | J5.2, J5.7, J2.3 |
//! | [`slots`], [`stage::mosaic`] | J4m | J10 |
//! | [`circuit`], [`stage::spartan`], [`stage::dl`] (DL-A/B/C wiring) | J4k | J9.1, J6.3, J8.4, J11.4, J4.4 |
//! | [`sites`] | J4l | J13.3 |
//!
//! Shared stage files outside this tree get kind-parametric changes from one owner each (plan §2.14): `shout.rs`
//! (J4b2), `next.rs` (J4b1), `twist/{ram,mod,sparse}.rs` and `tree.rs` (J4a), `twist/register.rs` (J4g),
//! `router.rs` (J4d), `circuit.rs`, `spartan.rs`, `dl.rs` (J4k), `columns.rs` (`GLayout`) and `mosaic.rs` (J4m),
//! `exec.rs` and `witness.rs` (J4x). Kind 0 takes the RV64IMAC protocol's code path bit for bit: the RV64IMAC protocol's 31 reference digests never
//! move.

pub mod advice;
pub mod advice_source;
pub mod assemble;
pub mod circuit;
pub mod e2e;
pub mod exec;
pub mod frontend;
pub mod honest;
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
pub mod testkit;
pub mod trace;
pub mod types;

use crate::bitz::ParGrind;
use crate::fpcheck::Labeled;
use crate::protocol::{Error, VerifierTr};

/// A spec version this crate proves. The RV64IMAC protocol is frozen; the Jolt mode has two EEI kinds (J0, J5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecVersion {
    Rv64imac,
    Jolt,
}

/// The EEI kind byte of the Jolt-mode parameter-set identity (J4.1 item 2).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// The RV64IMAC protocol's EEI, circuit, table and stages under the Jolt-mode identity.
    BinaryJolt = 0,
    /// The Jolt EEI of J5 (this module tree).
    Jolt = 1,
}

/// The Jolt-mode spec version string (J4.1 item 1).
pub const SPEC_VERSION: &[u8] = b"magnetar/jolt";
/// The transcript's session tag (J13.1 item 1).
pub const SEPARATOR: &[u8] = b"magnetar/jolt/1";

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
    /// Sequence temporaries (Jolt's instruction registers v40..v47); `t0`..`t3` of J8 are 40..43.
    pub const TEMP_START: u8 = 40;
    /// Inline registers (Jolt's `allocate_for_inline`), 48..127; J12.4's strict-block cells s0..s6 are 120..126.
    pub const INLINE_START: u8 = 48;
    pub const STRICT_S0: u8 = 120;
}

/// The transcript bounds of every kind-1 prover stage (the M block needs both).
pub trait ProverJ: ParGrind + Labeled {}
impl<T: ParGrind + Labeled> ProverJ for T {}
/// The transcript bounds of every kind-1 verifier stage.
pub trait VerifierJ: VerifierTr + Labeled {}
impl<T: VerifierTr + Labeled> VerifierJ for T {}

/// Which side fails, for [`not_implemented`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prover,
    Verifier,
}

/// The fail-closed error of a stage that its lane has not implemented yet: the prover reports a witness error,
/// the verifier rejects. `what` names the lane and the item (e.g. "J4a: RAM Twist kind 1").
pub fn not_implemented(side: Side, what: &'static str) -> Error {
    match side {
        Side::Prover => Error::Witness(what),
        Side::Verifier => Error::Reject(what),
    }
}

/// Kind 1 is not admitted until J5's review (plan convention 8): the public verifier entry refuses it, and only
/// tests reach the kind-1 stages.
pub const fn admitted() -> bool {
    false
}
