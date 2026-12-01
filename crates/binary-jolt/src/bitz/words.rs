// SPDX-License-Identifier: MIT OR Apache-2.0
//! Design A's view of BitZ (study §3.2): word columns of an M table and F_p claims on their integer values.
//!
//! **Layout.** For `nw = 2^v` word columns of 2^ℓ rows (MUL's a, b, lo, hi: nw = 4), the bit matrix has
//! 64·nw·2^ℓ bits; row index b = f + 64·w + 64·nw·j_low (bit f of word w of M row j) and column c = j_high, with
//! j = j_low + 2^(t − 6 − v)·c. The bit point of a [`super::BitClaim`] is then its first 6 coordinates, the word
//! selector point the next v, and the M-row point everything after ([`split_point`]): one bit point and one row
//! point for every word the claim covers.
//!
//! **Claim.** Given the zerocheck's point r ∈ F_p^ℓ and claimed values W̃_w(r) (integer words read in F_p), and
//! batching coefficients λ ∈ F_p^nw drawn after them, Σ_w λ_w·W̃_w(r) = Σ_{b,c} u1[b]·u2[c]·bit(b, c) with
//! u1[f + 64w + 64·nw·j_low] = 2^f·λ_w·eq_p(r_low, j_low) and u2[c] = eq_p(r_high, c), all mod p ([`word_claim`]).

use super::arith::{add_mod, Mont};
use super::bits::{BitMatrix, WORD_ROWS};
use super::LinearClaim;
use crate::protocol::K;
use rayon::prelude::*;

/// The bit matrix of `words` (nw columns of 2^ℓ words each, nw a power of two) with 2^t rows.
pub fn word_matrix(words: &[&[u64]], t: usize) -> BitMatrix {
    let nw = words.len();
    assert!(nw.is_power_of_two() && words.iter().all(|w| w.len() == words[0].len() && w.len().is_power_of_two()));
    let v = nw.trailing_zeros() as usize;
    let ell = words[0].len().trailing_zeros() as usize;
    assert!(t >= 6 + v && t <= 6 + v + ell, "rows must hold whole words of every column");
    let s = 6 + v + ell - t;
    let low = 1usize << (t - 6 - v);
    let cols = 1usize << s;
    let mut out = vec![0u64; (1usize << (t + s)) / WORD_ROWS];
    out.par_chunks_mut(cols).enumerate().for_each(|(wr, row)| {
        let (w, j_low) = (wr % nw, wr / nw);
        for (c, x) in row.iter_mut().enumerate() {
            *x = words[w][j_low + low * c];
        }
    });
    BitMatrix::from_words(t, s, out)
}

/// eq(r, x) mod p for every x ∈ {0,1}^len(r), r low first (canonical residues; one Montgomery product per entry:
/// a canonical a times r_i in Montgomery form is a·r_i mod p).
pub fn eq_table_p(m: &Mont, r: &[u128]) -> Vec<u128> {
    let q = m.modulus();
    let mut t = vec![1u128 % q; 1 << r.len()];
    for (i, &ri) in r.iter().enumerate() {
        let half = 1usize << i;
        let r_m = m.to_m(ri);
        let (lo, hi) = t.split_at_mut(half);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            *b = m.mul_m(*a, r_m);
            // The siblings sum to their parent: a * (1 - r) = a - a * r.
            *a = if *a >= *b { *a - *b } else { q - (*b - *a) };
        }
    }
    t
}

/// The linear claim of Σ_w λ_w·W̃_w(r) = Σ_w λ_w·values[w] (mod p) on [`word_matrix`]'s bits with 2^t rows.
pub fn word_claim(m: &Mont, r: &[u128], lambda: &[u128], values: &[u128], t: usize) -> LinearClaim {
    assert_eq!(values.len(), lambda.len());
    let q = m.modulus();
    let weights: Vec<[u128; 64]> = lambda.iter().map(|&l| {
        let mut weight = l % q;
        std::array::from_fn(|_| {
            let current = weight;
            weight = add_mod(weight, weight, q);
            current
        })
    }).collect();
    let target = lambda.iter().zip(values).fold(0u128, |acc, (&l, &x)| m.add(acc, m.mul(l, x)));
    bit_claim(m, r, &weights, target, t)
}

/// The linear claim Σ_{w,f} weights[w][f]·bit~_{w,f}(r) = target (mod p) on [`word_matrix`]'s bits with 2^t rows,
/// for arbitrary per-bit weights (canonical residues): u1[f + 64w + 64·nw·j_low] = weights[w][f]·eq_p(r_low, j_low)
/// and u2[c] = eq_p(r_high, c). This is the form of fpcheck's combined claim ([`crate::fpcheck::BitClaim`]: the
/// word weights 2^f·ρ plus the parity inputs' single-bit weights), and [`word_claim`] is its 2^f·λ_w case.
pub fn bit_claim(m: &Mont, r: &[u128], weights: &[[u128; 64]], target: u128, t: usize) -> LinearClaim {
    let nw = weights.len();
    assert!(nw.is_power_of_two());
    let v = nw.trailing_zeros() as usize;
    assert!(t >= 6 + v, "rows must hold whole words of every column");
    let low_bits = t - 6 - v;
    assert!(low_bits <= r.len());
    let (el, eh) = (eq_table_p(m, &r[..low_bits]), eq_table_p(m, &r[low_bits..]));
    // Row f + 64w + 64·nw·j is weights[w][f]·el[j]: the weights in Montgomery form times the canonical el[j] give the
    // canonical product with one Montgomery multiplication (the verifier computes 2^t of them).
    let wm: Vec<u128> = weights.iter().flat_map(|w| w.iter().map(|&x| m.to_m(x))).collect();
    let mut rows = vec![0u128; 1 << t];
    rows.par_chunks_mut(wm.len()).zip(el.par_iter()).with_min_len(1 << 4).for_each(|(chunk, &e)| {
        for (o, &w) in chunk.iter_mut().zip(&wm) {
            *o = m.mul_m(w, e);
        }
    });
    LinearClaim { rows, cols: eh, target }
}

/// (bit point, word-selector point, M-row point) of a bit claim's point for nw = 2^v word columns.
pub fn split_point(point: &[K], v: usize) -> (&[K], &[K], &[K]) {
    (&point[..6], &point[6..6 + v], &point[6 + v..])
}
