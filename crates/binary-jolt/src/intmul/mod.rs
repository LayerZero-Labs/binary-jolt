// SPDX-License-Identifier: MIT OR Apache-2.0
// Portions adapted from binius-zk/binius64 (Apache-2.0 OR MIT), taken under either licence:
//   crates/verifier/src/protocols/intmul/{common,verify}.rs @ ce21fc8910d61f57593e99a3f1e01fe579002639
//   (the full-GKR IntMul before the logup* rewrite, an ancestor of the pinned 19b8f6fe9c09df4e8e19574573007d11fe47b2d9).
// Upstream notices: "Copyright 2025 Irreducible Inc.", "Copyright 2026 The Binius Developers"; licence files:
// "Copyright (c) 2025 The Binius Developers", "Copyright (c) 2025 Irreducible, Inc." (no NOTICE file upstream).
// Modifications for binary-jolt (2026): see docs/third-party-provenance.md.

//! What remains of IntMul (rv64m.md M9), which BitZ replaced by fpcheck and BitZ
//! (specs/binary-jolt/bitz.md, `mstages::mul_prove`): the generator of K* = GF(2^128)* and its
//! helpers ([`field`]; BitZ's exponent tables use the generator), and the AVX-512 fold kernel of the
//! M Router's dense product rounds (`fold_pair_chunk`). The IntMul protocol itself (Binius64's
//! full-GKR reduction "in the exponent", with its prover engines, verifier and ledger) was an earlier
//! design of this module and is not part of this tree.

pub mod field;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
mod x86;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
pub(crate) use x86::fold_pair_chunk;

/// Bits per word.
pub const BITS: usize = 64;

/// Domain-separation labels: public constants absorbed by both sides (fpcheck's trait).
pub use crate::fpcheck::Labeled;
