// SPDX-License-Identifier: MIT OR Apache-2.0
//! Design A's view of BitZ (study §3.2): word columns of an M table and F_p claims on their integer values.
//!
//! **Layout.** For `nw = 2^v` word columns of 2^ℓ rows (MUL's a, b, lo, hi: nw = 4), the bit matrix has
//! 64·nw·2^ℓ bits; row index b = f + 64·w + 64·nw·j_low (bit f of word w of M row j) and column c = j_high, with
//! j = j_low + 2^(t − 6 − v)·c. The bit point of a [`super::BitClaim`] is then its first 6 coordinates, the word
//! selector point the next v, and the M-row point everything after ([`split_point`]): one bit point and one row
//! point for every word the claim covers.
//!
//! **Claim.** fpcheck's combined claim Σ_{w,f} weights[w][f]·bit~_{w,f}(r) = µ over F_p, r ∈ F_p^ℓ, is
//! Σ_{b,c} u1[b]·u2[c]·bit(b, c) with u1[f + 64w + 64·nw·j_low] = weights[w][f]·eq_p(r_low, j_low) and
//! u2[c] = eq_p(r_high, c), all mod p ([`bit_claim`]).

use super::bits::{BitMatrix, WORD_ROWS};
use super::LinearClaim;
use crate::fpcheck::field::{canon, eq_table};
use crate::fpcheck::BitClaim as FpClaim;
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

/// fpcheck's combined claim on [`word_matrix`]'s bits with 2^t rows, as BitZ's linear claim (canonical residues):
/// the word weights 2^f·ρ plus the parity inputs' single-bit weights, times eq_p(r_low, ·) on the rows.
pub fn bit_claim(claim: &FpClaim, t: usize) -> LinearClaim {
    let nw = claim.weights.len();
    assert!(nw.is_power_of_two() && claim.weights.iter().all(|w| w.len() == 64));
    let v = nw.trailing_zeros() as usize;
    assert!(t >= 6 + v, "rows must hold whole words of every column");
    let low_bits = t - 6 - v;
    assert!(low_bits <= claim.point.len());
    let (el, eh) = (eq_table(&claim.point[..low_bits]), eq_table(&claim.point[low_bits..]));
    // Row f + 64w + 64·nw·j is weights[w][f]·el[j].
    let w = claim.weights.concat();
    let mut rows = vec![0u128; 1 << t];
    rows.par_chunks_mut(w.len()).zip(el.par_iter()).with_min_len(1 << 4).for_each(|(chunk, &e)| {
        for (o, &x) in chunk.iter_mut().zip(&w) {
            *o = canon(x * e);
        }
    });
    LinearClaim { rows, cols: eh.into_iter().map(canon).collect(), target: canon(claim.value) }
}

/// (bit point, word-selector point, M-row point) of a bit claim's point for nw = 2^v word columns.
pub fn split_point(point: &[K], v: usize) -> (&[K], &[K], &[K]) {
    (&point[..6], &point[6..6 + v], &point[6 + v..])
}
