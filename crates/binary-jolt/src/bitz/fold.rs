// SPDX-License-Identifier: MIT OR Apache-2.0
// Portions adapted from albert-garreta/BitZ-pcs `src/bitz/fold.rs` @ 318ea393d124a933e64b69a8bea0c0c4d91add0a (MIT,
// "Copyright (c) 2026 The BitZ authors"; licence text in `prime.rs`): the digit-table fold (subset sums of the
// row weights per 4-bit digit, one lookup per digit and column) and the verifier's range and reconstruction
// checks. Rewritten for binary-jolt (2026): word-major bit storage, weights split into 64-bit lanes with
// exact u128 accumulators, and K-element transport.

//! The integer column folds of BitZ's Round 2 (eq. (38)–(39)) and the values the proof carries.
//!
//! For row weights γ_b (naturals) the fold of column c is F_c = Σ_b γ_b·bit(b, c), an exact natural. The prover
//! computes every fold in one pass per weight set: per word row (64 rows), sixteen 16-entry tables of subset sums
//! of the rows' weights (one per 4-bit digit), then one lookup per digit and column. Weights are split into 64-bit
//! lanes and each lane accumulates in a u128, so sums stay exact for t ≤ 64.
//!
//! **Messages.** µ′ = Σ_c u2[c]·F_c as [`MU_PRIME_LIMBS`] K elements (128-bit little-endian limbs), then, after q′,
//! the folds µ_c = Σ_b (γ_b mod q′)·bit(b, c) < ℓ₁·q′ < 2^128, one K each.

use super::arith::{mul_wide, Mont, Nat};
use super::bits::BitMatrix;
use crate::protocol::K;
use rayon::prelude::*;

/// K elements carrying µ′ (384 bits ≥ 1 + t + s + 256 for t + s ≤ 127).
pub const MU_PRIME_LIMBS: usize = 3;

/// Σ_b w[b][j]·bit(b, c) for every column c and lane j < L (u128 accumulators; exact while 64 + t ≤ 128).
pub fn fold_lanes<const L: usize>(bits: &BitMatrix, w: &[[u64; L]]) -> Vec<[u128; L]> {
    assert_eq!(w.len(), bits.rows());
    let ncols = bits.cols();
    let word_rows = bits.word_rows();
    // Word rows per task: enough tasks for every thread, few enough that the per-task accumulators are reused.
    let per_task = word_rows.div_ceil(4 * rayon::current_num_threads()).max(1);
    let partial = (0..word_rows.div_ceil(per_task))
        .into_par_iter()
        .map(|task| {
            let mut acc = vec![[0u128; L]; ncols];
            // tables[d][v][j] = Σ_{i ∈ v} w[64·wr + 4d + i][j].
            let mut tables = vec![[[0u128; L]; 16]; 16];
            for wr in task * per_task..((task + 1) * per_task).min(word_rows) {
                for (d, tab) in tables.iter_mut().enumerate() {
                    for v in 1..16usize {
                        let low = v & (v - 1);
                        let row = &w[64 * wr + 4 * d + v.trailing_zeros() as usize];
                        for j in 0..L {
                            tab[v][j] = tab[low][j] + row[j] as u128;
                        }
                    }
                }
                for (a, &x) in acc.iter_mut().zip(bits.word_row(wr)) {
                    if x == 0 {
                        continue;
                    }
                    for (d, tab) in tables.iter().enumerate() {
                        let e = &tab[((x >> (4 * d)) & 15) as usize];
                        for j in 0..L {
                            a[j] = a[j].wrapping_add(e[j]);
                        }
                    }
                }
            }
            acc
        })
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                for j in 0..L {
                    x[j] = x[j].wrapping_add(y[j]);
                }
            }
            a
        });
    partial.unwrap_or_else(|| vec![[0u128; L]; ncols])
}

/// The 64-bit lanes (lo, hi) of 128-bit weights.
pub fn split_weights(w: &[u128]) -> Vec<[u64; 2]> {
    w.iter().map(|&x| [x as u64, (x >> 64) as u64]).collect()
}

/// lo_sum + 2^64·hi_sum as (lo, hi) 128-bit halves.
#[inline]
pub fn join_lanes(lo_sum: u128, hi_sum: u128) -> (u128, u128) {
    let (lo, c) = lo_sum.overflowing_add(hi_sum << 64);
    (lo, (hi_sum >> 64) + c as u128)
}

/// Exact folds F_c of 128-bit weights, as (lo, hi) halves.
pub fn exact_folds(bits: &BitMatrix, w: &[u128]) -> Vec<(u128, u128)> {
    fold_lanes::<2>(bits, &split_weights(w)).into_iter().map(|[l, h]| join_lanes(l, h)).collect()
}

/// Round 1's µ′ = Σ_c u2[c]·F_c.
pub fn mu_prime(col_weights: &[u128], folds: &[(u128, u128)]) -> Nat {
    let mut acc = Nat::zero();
    for (&u, &(lo, hi)) in col_weights.iter().zip(folds) {
        acc.add_product(u, lo);
        acc.add_assign(&Nat::from_u128(u).mul_u128(hi).shl(128));
    }
    acc
}

/// The largest µ′ the verifier accepts: ℓ·(q − 1)².
pub fn mu_prime_bound(q: u128, log_bits: usize) -> Nat {
    let (lo, hi) = mul_wide(q - 1, q - 1);
    Nat::from_parts(lo, hi).shl(log_bits)
}

pub fn encode_mu_prime(mu: &Nat) -> Vec<K> {
    mu.to_u128s(MU_PRIME_LIMBS).expect("µ′ fits 384 bits").into_iter().map(K::from_raw).collect()
}

pub fn decode_mu_prime(v: &[K]) -> Nat {
    Nat::from_u128s(&v.iter().map(|x| x.to_raw()).collect::<Vec<_>>())
}

/// Σ_c w[c]·x[c] mod q (w, x any naturals below 2^128).
pub fn dot_mod(m: &Mont, w: &[u128], x: &[u128]) -> u128 {
    w.par_iter().zip(x.par_iter()).with_min_len(1 << 10).map(|(&a, &b)| m.mul(a, b)).reduce(|| 0, |a, b| m.add(a, b))
}
