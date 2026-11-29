// SPDX-License-Identifier: MIT OR Apache-2.0
//! fpcheck: a zerocheck over the prime field F_p (p = 2^128 − 2^32 + 22537, Akita's fp128) that an
//! integer constraint polynomial vanishes on every row of the M table (BitZ plan, task 3;
//! `docs/m-extension-bitz-study.md` §3–§4).
//!
//! # Statement
//!
//! A [`System`] fixes m *inputs* and constraints c_0, …, c_{k−1} of degree ≤ d in them. Each input
//! is an integer linear form in the bits of one M row (for example X = Σ_f 2^f x_f, the value of the
//! 64-bit word x, or the single bit x_63). The relation is
//!
//! ```text
//!   c_i(in_1(j), …, in_m(j)) = 0  over Z,  for every constraint i and every row j ∈ {0,1}^ℓ.
//! ```
//!
//! The protocol checks it modulo p. That is exact for the M relations: on bit-valued rows every
//! residual h of every constraint satisfies |h| < p, except the unsigned 128-bit product, whose only
//! alias h = −p is excluded by its parity constraint (study §4.2; [`design_a`] and [`design_b`]
//! state the exact ranges). A zero mod p is then a zero over Z: no fingerprinting error.
//!
//! # Protocol (fpcheck v1)
//!
//! Rows are indexed little-endian, and every point lists its variables low first (binary-jolt's
//! convention).
//! 1. Both sides absorb the label `magnetar/fpcheck/v1` ‖ system label ‖ ℓ.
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
//! - [`lanes`]: the [`Arith`] abstraction the constraints are written in; eight-lane batching.
//! - `x86` (x86-64 with AVX-512F and IFMA): `F8`, eight F_p lanes in radix 2^52.
//! - `prove` / `verify`: the protocol; [`ledger`]: its Fiat–Shamir sites.
//! - [`design_a`], [`design_b`]: the two constraint systems of the study.
//!
//! # Claim interface (for BitZ)
//!
//! [`System::columns`] lists the bit column groups of the M row that the inputs read (for design A:
//! the words a, b, lo, hi; for design B: x, y, w, Q, R, D, the 13 op bits k and the flags z, ov).
//! Column c has `width` bit columns bit_{c,f}, each with its MLE bit~_{c,f} over the 2^ℓ rows.
//! [`System::inputs`] gives each input as Σ ± 2^e · bit_{c,f} ([`Term`]). The zerocheck's claims
//! are in_k~(r) = v_k, i.e. linear claims on the bits over F_p. [`combine`] batches them with
//! ρ_0 = 1 and independent ρ_1, …, ρ_{m−1} into one claim
//!
//! ```text
//!   Σ_{c,f} w_{c,f} · bit~_{c,f}(r) = μ   over F_p,   w_{c,f} = Σ_k ρ_k · coeff_k(c, f),  μ = Σ_k ρ_k v_k,
//! ```
//!
//! which is ⟨eq(r) ⊗ w, bits⟩ = μ: the u = u_row ⊗ u_bit tensor of BitZ (study §2.2 step 4, §3.2
//! step 2). BitZ must prove it with the integer lift of every weight in [0, p). Coefficients are
//! exact: ±2^e with e < 128, reduced mod p.
//!
//! # Fiat–Shamir sites ([`ledger`])
//!
//! Every challenge is uniform on F_p ([`field::FpProver`]); a site of loss L grinds
//! b = [`field::grind_bits_fp`](L): ⌈log2 L⌉, plus one when L is a power of two (p < 2^128).
//! - β ‖ τ: loss ℓ + 1 (ℓ for τ: Σ_j eq(τ, j)·C(j) is a multilinear polynomial of degree ℓ in τ,
//!   nonzero when some C(j) ≠ 0; 1 for β: independent coefficients, C(j*) = Σ β_i c_i(j*) vanishes
//!   with probability ≤ 1/p for a fixed nonzero row j*). With a single constraint there is no β
//!   and the loss is ℓ. ℓ = 22: 5 bits, rate 23/(p·2^5) = 2^-128.48.
//! - each round r_v: loss d + 1 (degree of s_v): design A 3 → 2 bits; design B 4 (multiplications
//!   and unsigned divisions) or 5 (with a signed division) → 3 bits.
//! - ρ (combination, [`combine_prove`]): loss 1 → 1 bit (a wrong v_k survives only if
//!   Σ ρ_k (v_k − in_k~(r)) = 0).
//!
//! Every site is preceded by a prover message (a round polynomial, the final values, or a grinding
//! nonce), except β ‖ τ: the caller must absorb a prover message between its own last challenge and
//! this site, else they share a squeeze run (as for IntMul's r0).
//! ΣL = (ℓ + 1) + ℓ·(d + 1) + 1 for the zerocheck plus the combination.

pub mod design_a;
pub mod design_b;
pub mod field;
pub mod lanes;
pub mod ledger;
mod prove;
mod verify;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512ifma"))]
pub mod x86;

#[cfg(test)]
mod oracle;
#[cfg(test)]
mod tests;

pub use field::{Fp, P};
pub use lanes::Arith;
pub use prove::{clear_tables, prove, prove_with, Config};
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

/// Protocol label; followed by the system label and ℓ (u64 LE) in the same absorption.
pub const LABEL: &[u8] = b"magnetar/fpcheck/v1";

/// LABEL ‖ system label ‖ ℓ.
pub fn header(system_label: &[u8], log_n: usize) -> Vec<u8> {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(system_label);
    v.extend_from_slice(&(log_n as u64).to_le_bytes());
    v
}

/// A bit column group of the M row: `width` bit columns (a 64-bit word, the op bits, the flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Column {
    pub name: &'static str,
    pub width: u32,
}

/// One term ± 2^log2 · bit_{column, bit} of an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term {
    /// Index into [`System::columns`].
    pub column: usize,
    pub bit: u32,
    pub negative: bool,
    pub log2: u32,
}

/// An input of the constraints: an integer linear form in the bits of one row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub name: &'static str,
    pub terms: Vec<Term>,
}

impl Input {
    /// Σ_{f<n} 2^(f + shift) · bit_{column, lo + f}: the unsigned value of bits lo..lo+n of a column,
    /// scaled by 2^shift.
    pub fn word(name: &'static str, column: usize, lo: u32, n: u32, shift: u32) -> Self {
        let terms = (0..n).map(|f| Term { column, bit: lo + f, negative: false, log2: f + shift }).collect();
        Input { name, terms }
    }
    /// The single bit bit_{column, bit}.
    pub fn bit(name: &'static str, column: usize, bit: u32) -> Self {
        Input { name, terms: vec![Term { column, bit, negative: false, log2: 0 }] }
    }
    /// The coefficient of every term as an F_p element.
    pub fn coeff(t: &Term) -> Fp {
        let c = field::pow2(t.log2);
        if t.negative {
            -c
        } else {
            c
        }
    }
}

/// An integer constraint system on the rows of a table, checked by the zerocheck.
///
/// Contract:
/// - [`eval`](Self::eval) computes Σ_i β_i c_i on F_p input values, with `beta[0] = 1`;
/// - every c_i has degree ≤ [`degree`](Self::degree) in the inputs;
/// - every input is a nonnegative form (no negative [`Term`]), so its values are integers in
///   [0, 2^128); [`load`](Self::load) returns them exactly, with the row's *guard mask*;
/// - if [`guarded`](Self::guarded), eval may drop the terms of a constraint whose guard bits are all
///   0 in its `mask` argument, and a row (or bound subcube) whose mask is 0 must contribute C = 0
///   (every constraint carries a guard factor that is 0 there). The prover passes the OR of the
///   masks of the rows it combines, which keeps both rules exact: a guard bit that is 0 on every
///   row stays 0 under binding. An unguarded system's masks are ignored.
pub trait System: Sync {
    /// The prover's witness (borrowed columns).
    type Witness<'a>: Sync;

    /// Bound in the transcript: the constraint set (and op set) of this instance.
    fn label(&self) -> Vec<u8>;
    fn columns(&self) -> &[Column];
    fn inputs(&self) -> &[Input];
    fn num_constraints(&self) -> usize;
    fn degree(&self) -> usize;
    /// Σ_i beta[i]·c_i(x), skipping terms whose guard misses `mask`; scalar or in lanes.
    fn eval<A: Arith>(&self, x: &[A], beta: &[A], mask: u32) -> A;
    /// log2 of the number of rows.
    fn log_len(&self, w: &Self::Witness<'_>) -> usize;
    /// Row j's input values into `out` (one integer per input) and its guard mask.
    fn load(&self, w: &Self::Witness<'_>, j: usize, out: &mut [u128]) -> u32;
    /// Whether the constraints carry op-bit guards (see the contract above).
    fn guarded(&self) -> bool {
        true
    }
    /// The inputs [`eval`](Self::eval) reads under guard mask `mask`, as a bit set over input
    /// indices (inputs ≥ 64 are always read). The prover prepares only these per pair.
    fn reads(&self, _mask: u32) -> u64 {
        u64::MAX
    }
}

/// The zerocheck's output: in_k~(point) = evals[k] for every input k (point low first).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    pub point: Vec<Fp>,
    pub evals: Vec<Fp>,
}

/// One linear claim on the bits, over F_p: Σ_{c,f} weights[c][f] · bit~_{c,f}(point) = value, where
/// c indexes [`System::columns`] and f < its width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitClaim {
    pub point: Vec<Fp>,
    pub weights: Vec<Vec<Fp>>,
    pub value: Fp,
}

/// Grinding bits of the combination site ρ (loss 1).
pub fn g_rho() -> u32 {
    field::grind_bits_fp(1)
}

/// The weights and value of Σ_k rho[k]·(in_k~(point) − evals[k]) as one bit claim (rho[0] = 1).
pub fn combine<S: System>(sys: &S, claims: &Claims, rho: &[Fp]) -> BitClaim {
    let inputs = sys.inputs();
    assert_eq!(rho.len(), inputs.len());
    assert_eq!(claims.evals.len(), inputs.len());
    let mut weights: Vec<Vec<Fp>> = sys.columns().iter().map(|c| vec![field::zero(); c.width as usize]).collect();
    let mut value = field::zero();
    for ((input, &r), &v) in inputs.iter().zip(rho).zip(&claims.evals) {
        for t in &input.terms {
            weights[t.column][t.bit as usize] += r * Input::coeff(t);
        }
        value += r * v;
    }
    BitClaim { point: claims.point.clone(), weights, value }
}

/// Prover: grind, draw ρ_1.. (ρ_0 = 1) and combine the zerocheck's claims into one bit claim.
pub fn combine_prove<S: System, T: ProverTr + ?Sized>(tr: &mut T, sys: &S, claims: &Claims) -> BitClaim {
    tr.grind(g_rho());
    let mut rho = vec![field::one()];
    rho.extend(tr.challenges_fp(sys.inputs().len() - 1));
    combine(sys, claims, &rho)
}

/// Verifier side of [`combine_prove`].
pub fn combine_verify<S: System, T: VerifierTr + ?Sized>(tr: &mut T, sys: &S, claims: &Claims) -> Result<BitClaim> {
    tr.check_grind(g_rho())?;
    let mut rho = vec![field::one()];
    rho.extend(tr.challenges_fp(sys.inputs().len() - 1));
    Ok(combine(sys, claims, &rho))
}
