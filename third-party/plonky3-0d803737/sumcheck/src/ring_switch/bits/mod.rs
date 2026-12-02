// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
//! Ring switching at a bit alphabet.
//!
//! The reduction beside this one is generic over a field and an extension.
//! It cannot be instantiated at `F_2`, because its basis accessor borrows.
//! A borrowed slice cannot hold 128 coefficients of one bit each.
//!
//! # What changes at a bit alphabet
//!
//! Two things about the same construction stop being incidental.
//!
//! A coefficient is one bit, so a product by one is a conditional add:
//!
//! ```text
//!     general alphabet   ->  d multiplications per point
//!     bit alphabet       ->  the set bits, added
//! ```
//!
//! And the tensor element is a bit matrix, one packed element per row:
//!
//! ```text
//!     one byte per coefficient   ->  16 KB at d = 128
//!     one bit per coefficient    ->   2 KB
//! ```
//!
//! That matters because the element crosses the wire, so it is held by rows.
//! The two readings of the matrix are then a transpose apart.
//!
//! # The pieces
//!
//! ```text
//!     Coefficients    the F_2-coordinates of one element
//!     BitPacking      a bit witness read as the multilinear a commitment holds
//!     BitTensor       an element of EF (x) EF, as a bit matrix
//!     BitRingSwitch   one reduction, before the batching draw
//!     BitRingSwitchBatch  the same reduction, after it
//!     SuccessorTensors    the two elements a successor view adds past one element's rows
//!     BitRingSwitchClaims     several claims at their own points, one sumcheck for all
//! ```
//!
//! The reduction owns the two sides that run it, as methods over its own transcript.
//! The module beside this one exposes free functions because it has no such type.
//!
//! Booleanity comes from the packing itself, not from the wrapper.
//! At a byte-aligned level a packed multilinear unpacks to one bit witness.
//!
//! The reduction is split where the protocol splits.
//! The batching challenge is drawn after the tensor element is bound.
//! A type taking it up front would invite the unsound order.
//!
//! # Two fields
//!
//! The bits are packed into a tower level `F`, and the challenges come from a field `EF`.
//!
//! ```text
//!     F    GF(2^128)   or   GF(2^64)
//!     EF   GF(2^128)   or   GF(2^192)
//! ```
//!
//! The packing needs `F` to have a power-of-two dimension, so a hypercube splits at it.
//! `EF` only indexes the rows of the tensor element, so its dimension is free.
//! A dimension that is no power of two pads the batching index, the extra indices weighing nothing.
//!
//! # The basis
//!
//! A tower level may hold its elements in any `F_2`-basis.
//! This module fixes the one its byte representation already defines.
//! Coefficient `j` is bit `j` of the little-endian bytes, so `beta_0 = 1`.
//!
//! Nothing depends on which basis that is, only on both sides agreeing.
//! The payoff is that packing becomes a reinterpretation, not a computation.

pub mod basis;
pub mod claims;
mod deferred;
mod equality;
pub mod packing;
mod products;
pub mod reduction;
pub mod tensor;
pub mod transcript;
// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the suffix banks over 64-bit words as bit-block
// products, on a target with `8 x 8` bit-matrix multiplication, wide registers and byte permutes.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
mod wide;

/// BINARY-JOLT FORK (test support, prover-only; `local-prover.diff`): how many bank passes in this process have
/// returned the bit-block kernel's banks, and how many have run the sweep, as `(kernel, sweep)`, counted where
/// `BitRingSwitch::suffix_bank_tensors_many` returns each path's banks, so a test can tell which path an opening took.
/// The kernel count is always 0 on a build without the kernel. A pass with no claim to compute counts on neither.
#[doc(hidden)]
pub fn bank_passes() -> (usize, usize) {
    use core::sync::atomic::Ordering::Relaxed;
    (KERNEL_BANK_PASSES.load(Relaxed), SWEEP_BANK_PASSES.load(Relaxed))
}

/// The kernel count behind [`bank_passes`].
static KERNEL_BANK_PASSES: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// The sweep count behind [`bank_passes`].
static SWEEP_BANK_PASSES: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub use basis::Coefficients;
pub use claims::{BitRingSwitchClaims, BitRingSwitchClaimsProof, ClaimElements};
pub use deferred::{BitRingSwitchDeferredProof, DeferredClosing, DeferredWeight};
pub use packing::{BitPacking, BitPackingError, BitPackingView};
pub use reduction::{
    BitRingSwitch, BitRingSwitchBatch, BitRingSwitchError, BitRingSwitchProof,
    BitRingSwitchProofError, SuccessorTensors,
};
pub use tensor::{BitTensor, MalformedBitTensor, SuffixTensors};
pub use transcript::{
    BitRingSwitchClaimsProverTranscript, BitRingSwitchClaimsShape,
    BitRingSwitchClaimsVerifierTranscript, BitRingSwitchProverTranscript, BitRingSwitchShape,
    BitRingSwitchVerifierTranscript, ClaimForm, ClaimStatement, ClaimsDraws, TranscriptWidth,
};
