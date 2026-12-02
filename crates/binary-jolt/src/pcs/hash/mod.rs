//! Hash-based PCS backends behind [`super::Pcs`]. Each lives in its own module, and every one runs on binary-jolt's transcript through [`super::channel`].
//!
//! - [`whir`]: binary WHIR, Plonky3's additive-domain WHIR with the deferred bit ring switch.

pub mod whir;

/// Binary WHIR's backend at rate 1/4: what `BackendId::BinaryWhir` dispatches to (binary-jolt's default
/// backend). Rate 1/16 ([`whir::Sixteenth`]) and per-role rates ([`PerRoleHash`])
/// are proved by naming their types.
pub type DefaultHash = whir::BinaryWhir<whir::Quarter>;

/// Binary WHIR with per-role rates, an opt-in parameter set ([`whir::PerRole`]): the program and trusted advice
/// committed and opened at the certified rate 1/16, the trace at rate 1/4, each slot on its own row. A trace-only layout
/// is exactly rate 1/4's; a precommitment made at rate 1/4 must be made again under it.
pub type PerRoleHash = whir::BinaryWhir<whir::PerRole>;
