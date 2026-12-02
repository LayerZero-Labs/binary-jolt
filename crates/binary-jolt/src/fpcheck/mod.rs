// SPDX-License-Identifier: MIT OR Apache-2.0
//! fpcheck: a zerocheck over the prime field F_p (p = 2^128 − 2^32 + 22537, Akita's fp128) that an
//! integer constraint polynomial vanishes on every row of the M table
//! (specs/binary-jolt/bitz.md).
//!
//! # Statement
//!
//! The constraint system ([`design_a`]) has m = 6 *inputs* and constraints c_0, c_1 of degree d = 2
//! in them. Each input is an integer linear form in the bits of one M row (A = Σ_f 2^f a_f, the value
//! of the 64-bit word a, or the single bit a_0). The relation is
//!
//! ```text
//!   c_i(in_1(j), …, in_m(j)) = 0  over Z,  for every constraint i and every row j ∈ {0,1}^ℓ.
//! ```
//!
//! The protocol checks it modulo p. That is exact for the M relations: on bit-valued rows every
//! residual h of every constraint satisfies |h| < p, except the unsigned 128-bit product, whose only
//! alias h = −p is excluded by its parity constraint (study §4.2; [`design_a`] states the exact
//! range). A zero mod p is then a zero over Z: no fingerprinting error.
//!
//! # Protocol (fpcheck v1)
//!
//! Rows are indexed little-endian, and every point lists its variables low first (binary-jolt's
//! convention).
//! 1. Both sides absorb the label `magnetar/fpcheck/v1` ‖ `/design-a` ‖ ℓ.
//! 2. One challenge site: β_1, …, β_{k−1} (batching coefficients, β_0 = 1) then τ ∈ F_p^ℓ. The
//!    batched polynomial is C = Σ_i β_i c_i.
//! 3. ℓ sumcheck rounds of Σ_j eq(τ, j)·C(in(j)) = 0, low variable first. Round v sends the
//!    compressed s_v(X) = (s_0, s_2, …, s_{d+1}) (s_1 follows from s_v(0) + s_v(1) = claim), grinds,
//!    and draws r_v. The prover factors eq (Gruen): s_v(X) = π_v·eq(τ_v, X)·q_v(X) with
//!    π_v = Π_{u<v} eq(τ_u, r_u), and evaluates q_v at X = 0, 2, …, d with a split eq table.
//! 4. The prover sends the m input values v_k = in_k~(r) at r = (r_0, …, r_{ℓ−1}); the verifier
//!    checks eq(τ, r)·C(v) against the last round's claim.
//!
//! The output is a [`Claims`]: the point r and the m values. [`combine_prove`] /
//! [`combine_verify`] turn it into the single [`BitClaim`] that BitZ proves in the exponent.
//!
//! # Module map
//!
//! - [`field`]: F_p (`jolt-algebra`'s `Fp128`, BMI2/ADX or AArch64 assembly), unreduced sums, eq
//!   tables, the F_p transcript codec and grinding rule.
//! - `prove` / `verify`: the protocol.
//! - [`design_a`]: the constraint system of the M product (a·b = lo + 2^64·hi).
//!
//! # Claim interface (for BitZ)
//!
//! The inputs read the words a, b, lo, hi of the M row; word c has 64 bit columns bit_{c,f}, each
//! with its MLE bit~_{c,f} over the 2^ℓ rows, and each input is Σ 2^e · bit_{c,f}
//! ([`design_a::bit_weights`]). The zerocheck's claims
//! are in_k~(r) = v_k, i.e. linear claims on the bits over F_p. [`combine`] batches them with
//! ρ_0 = 1 and independent ρ_1, …, ρ_{m−1} into one claim
//!
//! ```text
//!   Σ_{c,f} w_{c,f} · bit~_{c,f}(r) = μ   over F_p,   w_{c,f} = Σ_k ρ_k · coeff_k(c, f),  μ = Σ_k ρ_k v_k,
//! ```
//!
//! which is ⟨eq(r) ⊗ w, bits⟩ = μ: the u = u_row ⊗ u_bit tensor of BitZ (study §2.2 step 4, §3.2
//! step 2). BitZ must prove it with the integer lift of every weight in [0, p). Coefficients are
//! exact: 2^e with e < 128, reduced mod p.
//!
//! # Fiat–Shamir sites
//!
//! Every challenge is uniform on F_p ([`field::FpProver`]); a site of loss L grinds
//! b = [`field::grind_bits_fp`](L): ⌈log2 L⌉, plus one when L is a power of two (p < 2^128).
//! - β ‖ τ: loss ℓ + 1 (ℓ for τ: Σ_j eq(τ, j)·C(j) is a multilinear polynomial of degree ℓ in τ,
//!   nonzero when some C(j) ≠ 0; 1 for β: independent coefficients, C(j*) = Σ β_i c_i(j*) vanishes
//!   with probability ≤ 1/p for a fixed nonzero row j*). With a single constraint there is no β
//!   and the loss is ℓ. ℓ = 22: 5 bits, rate 23/(p·2^5) = 2^-128.48.
//! - each round r_v: loss d + 1 (degree of s_v): design A 3 → 2 bits.
//! - ρ (combination, [`combine_prove`]): loss 1 → 1 bit (a wrong v_k survives only if
//!   Σ ρ_k (v_k − in_k~(r)) = 0).
//!
//! Every site is preceded by a prover message (a round polynomial, the final values, or a grinding
//! nonce), except β ‖ τ: the caller must absorb a prover message between its own last challenge and
//! this site, else they share a squeeze run (as for IntMul's r0).
//! ΣL = (ℓ + 1) + ℓ·(d + 1) + 1 for the zerocheck plus the combination.

pub mod design_a;
pub mod field;
mod prove;
mod verify;

pub use field::{Fp, P};
pub use prove::prove;
pub use verify::verify;

use crate::protocol::{ProverTr, Result, VerifierTr};
use field::{FpProver, FpVerifier};

/// Domain-separation labels: public constants absorbed by both sides (not part of the NARG string).
pub trait Labeled {
    fn label(&mut self, bytes: &[u8]);
}

impl<T: jolt_transcript::Transcript> Labeled for crate::protocol::jt::P<T> {
    fn label(&mut self, bytes: &[u8]) {
        self.0.append_bytes(bytes);
    }
}

impl<T: jolt_transcript::Transcript> Labeled for crate::protocol::jt::V<T> {
    fn label(&mut self, bytes: &[u8]) {
        self.0.append_bytes(bytes);
    }
}

/// Protocol label; followed by design A's label and ℓ (u64 LE) in the same absorption.
pub const LABEL: &[u8] = b"magnetar/fpcheck/v1";

/// LABEL ‖ design A's label ‖ ℓ.
pub fn header(log_n: usize) -> Vec<u8> {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(design_a::LABEL);
    v.extend_from_slice(&(log_n as u64).to_le_bytes());
    v
}

/// The zerocheck's output: in_k~(point) = evals[k] for every input k (point low first).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    pub point: Vec<Fp>,
    pub evals: Vec<Fp>,
}

/// One linear claim on the bits, over F_p: Σ_{c,f} weights[c][f] · bit~_{c,f}(point) = value, where
/// c indexes the word columns (a, b, lo, hi) and f < 64.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitClaim {
    pub point: Vec<Fp>,
    pub weights: [[Fp; 64]; 4],
    pub value: Fp,
}

/// Grinding bits of the combination site ρ (loss 1).
pub fn g_rho() -> u32 {
    field::grind_bits_fp(1)
}

/// The weights and value of Σ_k rho[k]·(in_k~(point) − evals[k]) as one bit claim (rho[0] = 1).
pub fn combine(claims: &Claims, rho: &[Fp; design_a::INPUTS]) -> BitClaim {
    assert_eq!(claims.evals.len(), design_a::INPUTS);
    let value = rho.iter().zip(&claims.evals).fold(field::zero(), |acc, (&r, &v)| acc + r * v);
    BitClaim { point: claims.point.clone(), weights: design_a::bit_weights(rho), value }
}

/// ρ = (1, ρ_1, …, ρ_5) from one squeeze.
fn rho(drawn: Vec<Fp>) -> [Fp; design_a::INPUTS] {
    let mut rho = [field::one(); design_a::INPUTS];
    rho[1..].copy_from_slice(&drawn);
    rho
}

/// Prover: grind, draw ρ_1.. (ρ_0 = 1) and combine the zerocheck's claims into one bit claim.
pub fn combine_prove<T: ProverTr + ?Sized>(tr: &mut T, claims: &Claims) -> BitClaim {
    tr.grind(g_rho());
    combine(claims, &rho(tr.challenges_fp(design_a::INPUTS - 1)))
}

/// Verifier side of [`combine_prove`].
pub fn combine_verify<T: VerifierTr + ?Sized>(tr: &mut T, claims: &Claims) -> Result<BitClaim> {
    tr.check_grind(g_rho())?;
    Ok(combine(claims, &rho(tr.challenges_fp(design_a::INPUTS - 1))))
}
