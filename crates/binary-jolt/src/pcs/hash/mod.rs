//! Hash-based PCS backends behind [`super::Pcs`] (J7). Each lives in its own module behind its own feature, and every
//! one runs on binary-jolt's transcript through [`super::channel`].
//!
//! - [`whir`] (feature `pcs-whir`): binary WHIR, Plonky3's additive-domain WHIR with the deferred bit ring switch
//!   (J7w).

#[cfg(feature = "pcs-whir")]
pub mod whir;

/// Binary WHIR's backend at rate 1/4: what `BackendId::BinaryWhir` dispatches to, and `pcs::DefaultPcs` under
/// `default-pcs-whir` (binary-jolt's default). Rate 1/16 ([`whir::Sixteenth`]) is the optional
/// smallest-proof profile for multi-GPU nodes; Akita/LaBinius and flock stay supported behind the same seam.
#[cfg(feature = "pcs-whir")]
pub type DefaultHash = whir::BinaryWhir<whir::Quarter>;
