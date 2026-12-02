// SPDX-License-Identifier: MIT OR Apache-2.0
//! Design A (study §3.2): the zerocheck replaces IntMul on the existing M-table words a, b, lo, hi
//! (DL-M2 / DL-M1, rv64m.md M5), with the relation of every row
//!
//! ```text
//!   c_0 = A·B − L = 0           A = Σ 2^f a_f,  B = Σ 2^f b_f,  L = Σ 2^f lo_f + Σ 2^(64+f) hi_f
//!   c_1 = a_0·b_0 − lo_0 = 0    (parity)
//! ```
//!
//! Inputs (in order): A, B, L, a_0, b_0, lo_0 ([`load`]). Degree 2 (3 with eq). Padding
//! rows hold a = b = lo = hi = 0 (M5, "Padding rows").
//!
//! **Exactness mod p.** With bit-valued words, h = A·B − L ∈ [−(2^128 − 1), (2^64 − 1)^2]. The only
//! nonzero multiple of p in that range is −p (p > (2^64 − 1)^2 and 2p > 2^128). h = −p means
//! L = A·B + p; p is odd, so lo_0 = a_0·b_0 ⊕ 1 and c_1 = ±1 ≠ 0. Hence c_0 ≡ c_1 ≡ 0 (mod p)
//! implies c_0 = c_1 = 0 over Z (study §4.2).

use super::field::{self, Fp};

/// The constraint set's label in the transcript header.
pub const LABEL: &[u8] = b"/design-a";
/// Number of inputs (A, B, L, a₀, b₀, lo₀), constraints and the constraints' degree.
pub const INPUTS: usize = 6;
pub const CONSTRAINTS: usize = 2;
pub const DEGREE: usize = 2;

/// Input indices.
pub const IN_A: usize = 0;
pub const IN_B: usize = 1;
pub const IN_L: usize = 2;
pub const IN_A0: usize = 3;
pub const IN_B0: usize = 4;
pub const IN_LO0: usize = 5;

/// The witness: the four word columns, one entry per row (2^ℓ rows).
#[derive(Clone, Copy, Debug)]
pub struct Words<'a> {
    pub a: &'a [u64],
    pub b: &'a [u64],
    pub lo: &'a [u64],
    pub hi: &'a [u64],
}

impl Words<'_> {
    /// log2 of the number of rows.
    pub fn log_len(&self) -> usize {
        let n = self.a.len();
        assert!(n.is_power_of_two(), "row count must be a power of two");
        assert!(self.b.len() == n && self.lo.len() == n && self.hi.len() == n, "word columns differ in length");
        n.trailing_zeros() as usize
    }
}

/// c_0 + β_1·c_1 on F_p input values (`beta[0] = 1`).
#[inline(always)]
pub fn eval(x: &[Fp], beta: &[Fp]) -> Fp {
    let c0 = x[IN_A] * x[IN_B] - x[IN_L];
    c0 + beta[1] * (x[IN_A0] * x[IN_B0] - x[IN_LO0])
}

/// Row j's input values (integers below 2^128) into `out[..INPUTS]`.
#[inline(always)]
pub fn load(w: &Words<'_>, j: usize, out: &mut [u128]) {
    let (a, b, lo, hi) = (w.a[j], w.b[j], w.lo[j], w.hi[j]);
    out[IN_A] = a as u128;
    out[IN_B] = b as u128;
    out[IN_L] = lo as u128 | (hi as u128) << 64;
    out[IN_A0] = (a & 1) as u128;
    out[IN_B0] = (b & 1) as u128;
    out[IN_LO0] = (lo & 1) as u128;
}

/// The bit weights of Σ_k ρ_k·in_k over the columns (a, b, lo, hi): A, B and L contribute ρ·2^f to bit f of their
/// words (L: 2^(64+f) on hi), the parity inputs ρ to bit 0 of a, b and lo.
pub fn bit_weights(rho: &[Fp; INPUTS]) -> [[Fp; 64]; 4] {
    let word = |r: Fp, shift: u32| std::array::from_fn(|f| r * field::pow2(f as u32 + shift));
    let mut w = [word(rho[IN_A], 0), word(rho[IN_B], 0), word(rho[IN_L], 0), word(rho[IN_L], 64)];
    w[0][0] += rho[IN_A0];
    w[1][0] += rho[IN_B0];
    w[2][0] += rho[IN_LO0];
    w
}
