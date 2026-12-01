//! Hash-based PCS backends behind [`super::Pcs`] (J7). Each lives in its own module behind its own feature, and every
//! one runs on binary-jolt's transcript through [`super::channel`].
//!
//! - [`whir`] (feature `pcs-whir`): binary WHIR, Plonky3's additive-domain WHIR with the deferred bit ring switch
//!   (J7w).

#[cfg(feature = "pcs-whir")]
pub mod whir;

/// Binary WHIR's backend at rate 1/4: what `BackendId::BinaryWhir` dispatches to, and `pcs::DefaultPcs` under
/// `default-pcs-whir` (binary-jolt's default). Rate 1/16 ([`whir::Sixteenth`]) is the optional smallest-proof profile
/// for multi-GPU nodes, and per-role rates ([`PerRoleHash`]) the optional smaller proofs of layouts with precommitted
/// slots; Akita/LaBinius and flock stay supported behind the same seam.
///
/// The opt-in feature `whir-per-role` makes the per-role set the backend's: `BackendId::BinaryWhir` and the default
/// then prove under [`PerRoleHash`] (proofs of layouts with a precommitted slot change; trace-only proofs do not).
#[cfg(all(feature = "pcs-whir", not(feature = "whir-per-role")))]
pub type DefaultHash = whir::BinaryWhir<whir::Quarter>;
/// Binary WHIR's backend under the opt-in feature `whir-per-role`: the per-role set ([`PerRoleHash`]), what
/// `BackendId::BinaryWhir` dispatches to and `pcs::DefaultPcs` under `default-pcs-whir` in this build.
#[cfg(all(feature = "pcs-whir", feature = "whir-per-role"))]
pub type DefaultHash = whir::BinaryWhir<whir::PerRole>;

/// Binary WHIR with per-role rates, an opt-in parameter set ([`whir::PerRole`]): the program and trusted advice
/// committed and opened at the certified rate 1/16, the trace at rate 1/4, each slot on its own row. A trace-only layout
/// is exactly rate 1/4's; a precommitment made at rate 1/4 must be made again under it.
#[cfg(feature = "pcs-whir")]
pub type PerRoleHash = whir::BinaryWhir<whir::PerRole>;
