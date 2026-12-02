// SPDX-License-Identifier: MIT OR Apache-2.0
//! From the GKR's claim on the leaves to one claim on the bit matrix's multilinear extension (BitZ §2.3 output,
//! worldfnd `crates/post_gkr`; a reimplementation on binary-jolt's `dense_product_rounds`).
//!
//! At the leaf point (α_b ‖ α_c′) the leaves' extension is
//!   L̃(α_b, α_c) = 1 + Σ_b w(b)·B(b),  w(b) = eq(α_b, b)·(A_b − 1),  B(b) = Σ_c eq(α_c, c)·bit(b, c),
//! where α_c are the s column coordinates. A degree-2 sumcheck over the t row variables (loss 2: [`G_POST`] = 1 bit per
//! round) reduces Σ_b w(b)·B(b) to w̃(β)·B̃(β); the prover sends B̃(β) = bits~(β ‖ α_c), and the verifier computes
//! w̃(β) from the row images in O(ℓ₁). The output claim is on the bits' extension over the flat index b + ℓ₁·c.

use super::bits::BitMatrix;
use super::LazyImages;
use super::gkr::LevelClaim;
use super::kernels;
use crate::field::eq::{eq_table, eq_table_par, Acc};
use jolt_algebra::Accumulator;
use crate::protocol::{one, verify_rounds, Error, ProverTr, Result, VerifierTr, K};
use crate::subprotocols::sumcheck::dense_product_rounds;
use rayon::prelude::*;

/// Grinding bits of a post-GKR round (degree 2: loss 2).
pub const G_POST: u32 = 1;

/// A claim on the bit matrix: bits~(point) = value, point = (row coordinates ‖ column coordinates).
#[derive(Clone, Debug, PartialEq)]
pub struct BitClaim {
    pub point: Vec<K>,
    pub value: K,
}

/// w(b) for every row.
pub fn row_weights(alpha_b: &[K], images: &[K]) -> Vec<K> {
    assert_eq!(images.len(), 1 << alpha_b.len());
    let mut w = eq_table_par(alpha_b);
    w.par_iter_mut().zip(images.par_iter()).with_min_len(1 << 10).for_each(|(x, &a)| *x *= a + one());
    w
}

/// B(b) = Σ_c eq(α_c, c)·bit(b, c) for every row: per word row, one accumulation of the 64 rows' bits.
pub fn column_mle(bits: &BitMatrix, alpha_c: &[K]) -> Vec<K> {
    let eq_c = eq_table(alpha_c);
    assert_eq!(eq_c.len(), bits.cols());
    let mut out = vec![K::from_raw(0); bits.rows()];
    out.par_chunks_mut(64).enumerate().for_each(|(wr, rows)| {
        let mut acc = [0u128; 64];
        kernels::acc_bits(bits.word_row(wr), &eq_c, &mut acc);
        for (o, a) in rows.iter_mut().zip(acc) {
            *o = K::from_raw(a);
        }
    });
    out
}

/// Prover: the post-GKR sumcheck from the leaf claim; sends B̃(β).
pub fn prove<P: ProverTr + ?Sized>(tr: &mut P, bits: &BitMatrix, images: &[K], leaf: &LevelClaim, grind: u32) -> Result<BitClaim> {
    let (t, s) = (bits.log_rows(), bits.log_cols());
    assert_eq!((leaf.point_y.len(), leaf.point_c.len()), (t, s));
    let w = row_weights(&leaf.point_y, images);
    let b = column_mle(bits, &leaf.point_c);
    let (beta, _wv, bv, _fin) = dense_product_rounds(tr, w, b, leaf.value + one(), t, grind);
    tr.send(&[bv]);
    Ok(BitClaim { point: beta.into_iter().chain(leaf.point_c.iter().copied()).collect(), value: bv })
}

/// w̃(β) = Σ_b eq(α_b, b)·eq(β, b)·(A_b + 1), in one pass over the rows: eq(α_b, ·)·eq(β, ·) is the product of a table
/// over the low h row bits and one over the high t − h, and each high row's sum over the low rows is accumulated
/// unreduced (one reduction per 2^h rows). The images are computed four at a time and never stored.
pub fn image_sum(alpha: &[K], beta: &[K], images: &LazyImages) -> K {
    let t = alpha.len();
    assert!(t >= 2 && beta.len() == t);
    let h = t.div_ceil(2).max(2);
    let prod = |a: &[K], b: &[K]| -> Vec<K> { eq_table(a).into_iter().zip(eq_table(b)).map(|(x, y)| x * y).collect() };
    let (lo, hi) = (prod(&alpha[..h], &beta[..h]), prod(&alpha[h..], &beta[h..]));
    hi.par_iter()
        .enumerate()
        .map(|(j, &eh)| {
            let mut acc = Acc::default();
            for i in (0..lo.len()).step_by(4) {
                for (k, x) in images.images4((j << h) | i).into_iter().enumerate() {
                    acc.fmadd(lo[i + k], x + one());
                }
            }
            eh * acc.reduce()
        })
        .reduce(|| K::from_raw(0), |a, b| a + b)
}

/// Verifier: replays the sumcheck, reads B̃(β) and checks it against w̃(β) computed from the row images
/// ([`image_sum`]).
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, t: usize, s: usize, images: &LazyImages, leaf: &LevelClaim, grind: u32) -> Result<BitClaim> {
    assert_eq!((leaf.point_y.len(), leaf.point_c.len()), (t, s));
    let (beta, fin) = verify_rounds(tr, leaf.value + one(), t, 2, grind)?;
    let bv = tr.recv(1)?[0];
    if fin != image_sum(&leaf.point_y, &beta, images) * bv {
        return Err(Error::Reject("bitz reduce: final product"));
    }
    Ok(BitClaim { point: beta.into_iter().chain(leaf.point_c.iter().copied()).collect(), value: bv })
}
