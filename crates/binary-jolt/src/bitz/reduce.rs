// SPDX-License-Identifier: MIT OR Apache-2.0
//! From the GKR's claim on the leaves to one claim on the bit matrix's multilinear extension (BitZ §2.3 output,
//! worldfnd `crates/post_gkr`; a reimplementation on binary-jolt's `dense_product_rounds`).
//!
//! At the leaf point (α_b ‖ α_c′) the leaves' extension is
//!   L̃(α_b, α_c′) = 1 + Σ_b w(b)·B(b),  w(b) = eq(α_b, b)·Σ_σ eq(α_σ, σ)·(A^σ_b − 1),  B(b) = Σ_c eq(α_c, c)·bit(b, c),
//! where α_c are the s physical column coordinates and α_σ the batch coordinate (Method 2 only). A degree-2
//! sumcheck over the t row variables (loss 2: [`G_POST`] = 1 bit per round) reduces Σ_b w(b)·B(b) to
//! w̃(β)·B̃(β); the prover sends B̃(β) = bits~(β ‖ α_c), and the verifier computes w̃(β) from the row images in
//! O(ℓ₁). The output claim is on the bits' extension over the flat index b + ℓ₁·c.
//!
//! **One point for many claims** ([`batch_prove`] / [`batch_verify`]). A caller with further linear claims on the
//! same bit matrix (for example claims routed at other row or bit points) can reduce all of them, BitZ's own leaf
//! claim included, to ONE evaluation bits~(β ‖ γ) at a fresh point. Each claim is a [`TensorClaim`]
//! Σ_{b,c} rows[b]·cols[c]·bit(b, c) = value (an evaluation at a point is the eq ⊗ eq case; a block selector is a
//! 0/1 factor). The claims are combined with coefficients (1, λ_1, …, λ_k), λ ∈ K^k one squeeze of loss 1 (a
//! nonzero linear form in λ), then a degree-2 sumcheck over the t row variables of Σ_i λ_i·rows_i(b)·F_i(b),
//! F_i(b) = Σ_c cols_i[c]·bit(b, c), leaves Σ_c V(c)·bits~(β, c) with V(c) = Σ_i λ_i·rows~_i(β)·cols_i[c], and a
//! degree-2 sumcheck over the s column variables ends at γ. The prover sends bits~(β ‖ γ); the verifier computes
//! every rows~_i(β) and cols~_i(γ) itself (O(k·(ℓ₁ + ℓ₂))). Prover cost: one pass over the bits per claim (the
//! F_i), one more for bits~(β, ·), and dense sumchecks over ℓ₁ and ℓ₂ entries. The claims' values and weights
//! must already be bound by the transcript (derived from it, or sent by the caller's protocol).

use super::bits::BitMatrix;
use super::gkr::LevelClaim;
use super::kernels;
use crate::eq::{eq_table, eq_table_par, Acc};
use jolt_algebra::Accumulator;
use crate::protocol::{one, verify_rounds, Error, ProverTr, Result, VerifierTr, K};
use crate::sumcheck::dense_product_rounds;
use rayon::prelude::*;

/// Grinding bits of a post-GKR round (degree 2: loss 2).
pub const G_POST: u32 = 1;

/// A claim on the bit matrix: bits~(point) = value, point = (row coordinates ‖ column coordinates).
#[derive(Clone, Debug, PartialEq)]
pub struct BitClaim {
    pub point: Vec<K>,
    pub value: K,
}

/// The batch weights eq(α_σ, σ) (one weight without a batch coordinate).
fn sigma_weights(point_c: &[K], s: usize) -> Vec<K> {
    match point_c.len() - s {
        0 => vec![one()],
        1 => vec![one() + point_c[s], point_c[s]],
        _ => panic!("one batch coordinate at most"),
    }
}

/// w(b) for every row.
pub fn row_weights(alpha_b: &[K], point_c: &[K], s: usize, images: &[Vec<K>]) -> Vec<K> {
    let eqs = sigma_weights(point_c, s);
    assert_eq!(eqs.len(), images.len());
    let mut w = eq_table_par(alpha_b);
    w.par_iter_mut().enumerate().with_min_len(1 << 10).for_each(|(b, x)| {
        let f = eqs.iter().zip(images).fold(K::from_raw(0), |a, (&e, im)| a + e * (im[b] + one()));
        *x *= f;
    });
    w
}

/// B(b) = Σ_c eq(α_c, c)·bit(b, c) for every row.
pub fn column_mle(bits: &BitMatrix, alpha_c: &[K]) -> Vec<K> {
    column_sums(bits, &eq_table(alpha_c))
}

/// F(b) = Σ_c weights[c]·bit(b, c) for every row.
pub fn column_sums(bits: &BitMatrix, eq_c: &[K]) -> Vec<K> {
    assert_eq!(eq_c.len(), bits.cols());
    let mut out = vec![K::from_raw(0); bits.rows()];
    out.par_chunks_mut(64).enumerate().for_each(|(wr, rows)| {
        let mut acc = [0u128; 64];
        kernels::acc_bits(bits.word_row(wr), eq_c, &mut acc);
        for (o, a) in rows.iter_mut().zip(acc) {
            *o = K::from_raw(a);
        }
    });
    out
}

/// Prover: the post-GKR sumcheck from the leaf claim; sends B̃(β).
pub fn prove<P: ProverTr + ?Sized>(tr: &mut P, bits: &BitMatrix, images: &[Vec<K>], leaf: &LevelClaim, grind: u32) -> Result<BitClaim> {
    let (t, s) = (bits.log_rows(), bits.log_cols());
    assert_eq!(leaf.point_y.len(), t);
    let w = row_weights(&leaf.point_y, &leaf.point_c, s, images);
    let b = column_mle(bits, &leaf.point_c[..s]);
    // An honest prover's final claim is w̃(β)·B̃(β); the prover sends B̃(β) without checking, so that the
    // invalid-witness tests can run a prover whose claims are inconsistent.
    let (beta, _wv, bv, _fin) = dense_product_rounds(tr, w, b, leaf.value + one(), t, grind);
    tr.send(&[bv]);
    Ok(BitClaim { point: beta.into_iter().chain(leaf.point_c[..s].iter().copied()).collect(), value: bv })
}

/// The row images A^σ_b of the GKR batch as the verifier reads them: four rows at a time (b .. b + 4, b a multiple
/// of 4), from stored images or computed from their exponents on the spot, so that the verifier's 2^t images are
/// never stored ([`super::verify`]).
pub trait RowImages: Sync {
    /// The batch count (1 under Round 1, 2 under Method 2).
    fn batches(&self) -> usize;
    /// A^σ_b .. A^σ_(b+3).
    fn images4(&self, sigma: usize, b: usize) -> [K; 4];
}

/// Row images already computed (one vector per batch σ).
pub struct StoredImages<'a>(pub &'a [Vec<K>]);

impl RowImages for StoredImages<'_> {
    fn batches(&self) -> usize {
        self.0.len()
    }

    fn images4(&self, sigma: usize, b: usize) -> [K; 4] {
        std::array::from_fn(|k| self.0[sigma][b + k])
    }
}

/// w̃(β) = Σ_b eq(α_b, b)·eq(β, b)·Σ_σ eqs[σ]·(A^σ_b + 1), in one pass over the rows: eq(α_b, ·)·eq(β, ·) is the
/// product of a table over the low h row bits and one over the high t − h, and each high row's sum over the low rows
/// is accumulated unreduced (one reduction per 2^h rows).
pub fn image_sum<R: RowImages + ?Sized>(alpha: &[K], beta: &[K], eqs: &[K], images: &R) -> K {
    let t = alpha.len();
    assert!(t >= 2 && beta.len() == t && eqs.len() == images.batches());
    let h = t.div_ceil(2).max(2);
    let prod = |a: &[K], b: &[K]| -> Vec<K> { eq_table(a).into_iter().zip(eq_table(b)).map(|(x, y)| x * y).collect() };
    let (lo, hi) = (prod(&alpha[..h], &beta[..h]), prod(&alpha[h..], &beta[h..]));
    let plain = eqs.len() == 1 && eqs[0] == one();
    hi.par_iter()
        .enumerate()
        .map(|(j, &eh)| {
            let mut acc = Acc::default();
            for i in (0..lo.len()).step_by(4) {
                let b = (j << h) | i;
                let f: [K; 4] = if plain {
                    images.images4(0, b).map(|x| x + one())
                } else {
                    let mut f = [K::from_raw(0); 4];
                    for (sigma, &e) in eqs.iter().enumerate() {
                        for (fk, x) in f.iter_mut().zip(images.images4(sigma, b)) {
                            *fk += e * (x + one());
                        }
                    }
                    f
                };
                for (k, fk) in f.into_iter().enumerate() {
                    acc.fmadd(lo[i + k], fk);
                }
            }
            eh * acc.reduce()
        })
        .reduce(|| K::from_raw(0), |a, b| a + b)
}

/// Verifier: replays the sumcheck, reads B̃(β) and checks it against w̃(β) computed from the row images
/// ([`image_sum`]).
pub fn verify<V: VerifierTr + ?Sized, R: RowImages + ?Sized>(tr: &mut V, t: usize, s: usize, images: &R, leaf: &LevelClaim, grind: u32) -> Result<BitClaim> {
    assert_eq!(leaf.point_y.len(), t);
    let (beta, fin) = verify_rounds(tr, leaf.value + one(), t, 2, grind)?;
    let bv = tr.recv(1)?[0];
    let eqs = sigma_weights(&leaf.point_c, s);
    let wv = image_sum(&leaf.point_y, &beta, &eqs, images);
    if fin != wv * bv {
        return Err(Error::Reject("bitz reduce: final product"));
    }
    Ok(BitClaim { point: beta.into_iter().chain(leaf.point_c[..s].iter().copied()).collect(), value: bv })
}

/// Grinding bits of the batching coefficients λ (loss 1).
pub const G_LAMBDA: u32 = 0;

/// A linear claim on the bits over K with tensor weights: Σ_{b,c} rows[b]·cols[c]·bit(b, c) = value.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorClaim {
    pub rows: Vec<K>,
    pub cols: Vec<K>,
    pub value: K,
}

impl TensorClaim {
    /// bits~(point) = value, with point = (t row coordinates ‖ column coordinates).
    pub fn at_point(point: &[K], t: usize, value: K) -> Self {
        TensorClaim { rows: eq_table_par(&point[..t]), cols: eq_table(&point[t..]), value }
    }
}

/// The GKR's leaf claim as a tensor claim: Σ_{b,c} w(b)·eq(α_c, c)·bit(b, c) = L̃(α) − 1.
pub fn leaf_tensor(images: &[Vec<K>], leaf: &LevelClaim, s: usize) -> TensorClaim {
    TensorClaim { rows: row_weights(&leaf.point_y, &leaf.point_c, s, images), cols: eq_table(&leaf.point_c[..s]), value: leaf.value + one() }
}

/// G(c) = bits~(β, c) = Σ_b eq(β, b)·bit(b, c) for every column: per word row, eight byte tables of eq(β) subset
/// sums, then one lookup per byte and column.
pub fn row_mle(bits: &BitMatrix, beta: &[K]) -> Vec<K> {
    let eb = eq_table_par(beta);
    let (cols, word_rows) = (bits.cols(), bits.word_rows());
    let per = word_rows.div_ceil(4 * rayon::current_num_threads()).max(1);
    let acc = (0..word_rows.div_ceil(per))
        .into_par_iter()
        .map(|task| {
            let mut acc = vec![0u128; cols];
            let mut tabs = vec![[0u128; 256]; 8];
            for wr in task * per..((task + 1) * per).min(word_rows) {
                for (d, tab) in tabs.iter_mut().enumerate() {
                    for v in 1..256usize {
                        tab[v] = tab[v & (v - 1)] ^ eb[64 * wr + 8 * d + v.trailing_zeros() as usize].to_raw();
                    }
                }
                for (a, &x) in acc.iter_mut().zip(bits.word_row(wr)) {
                    let mut sum = 0u128;
                    for (d, tab) in tabs.iter().enumerate() {
                        sum ^= tab[((x >> (8 * d)) & 0xff) as usize];
                    }
                    *a ^= sum;
                }
            }
            acc
        })
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x ^= y);
            a
        })
        .unwrap_or_else(|| vec![0; cols]);
    acc.into_iter().map(K::from_raw).collect()
}

/// The batching coefficients (1, λ_1, …, λ_k).
fn coefficients(lambda: Vec<K>) -> Vec<K> {
    std::iter::once(one()).chain(lambda).collect()
}

/// Degree-2 rounds of Σ_i coef_i·a_i(x)·b_i(x) (low variable first) on the transcript; returns the challenges,
/// the folded a_i and the final claim.
fn multi_product_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    coef: &[K],
    mut a: Vec<Vec<K>>,
    mut b: Vec<Vec<K>>,
    mut claim: K,
    rounds: usize,
    grind: u32,
) -> (Vec<K>, Vec<K>, K) {
    let zero = K::from_raw(0);
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let half = a[0].len() / 2;
        let (c0, c2) = (0..half)
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|x| {
                let (mut s0, mut s2) = (zero, zero);
                for i in 0..coef.len() {
                    let (a0, a1, b0, b1) = (a[i][2 * x], a[i][2 * x + 1], b[i][2 * x], b[i][2 * x + 1]);
                    s0 += coef[i] * a0 * b0;
                    s2 += coef[i] * (a0 + a1) * (b0 + b1);
                }
                (s0, s2)
            })
            .reduce(|| (zero, zero), |(p, q), (r, s)| (p + r, q + s));
        let c1 = claim + c2;
        let r = crate::protocol::prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        for v in a.iter_mut().chain(b.iter_mut()) {
            let folded: Vec<K> = (0..half).into_par_iter().with_min_len(1 << 10).map(|x| v[2 * x] + r * (v[2 * x] + v[2 * x + 1])).collect();
            *v = folded;
        }
    }
    (point, a.into_iter().map(|v| v[0]).collect(), claim)
}

/// Prover: reduce `claims` (all on `bits`) to one evaluation of the bits' extension at a fresh point.
pub fn batch_prove<P: ProverTr + ?Sized>(tr: &mut P, bits: &BitMatrix, claims: &[TensorClaim], grind: u32) -> BitClaim {
    let (t, s) = (bits.log_rows(), bits.log_cols());
    assert!(!claims.is_empty() && claims.iter().all(|c| c.rows.len() == 1 << t && c.cols.len() == 1 << s));
    let coef = if claims.len() > 1 {
        tr.grind(G_LAMBDA);
        coefficients(tr.challenges(claims.len() - 1))
    } else {
        vec![one()]
    };
    let claim0 = coef.iter().zip(claims).fold(K::from_raw(0), |a, (&l, c)| a + l * c.value);
    let a: Vec<Vec<K>> = claims.iter().map(|c| c.rows.clone()).collect();
    let f: Vec<Vec<K>> = claims.iter().map(|c| column_sums(bits, &c.cols)).collect();
    let (beta, ra, claim1) = multi_product_rounds(tr, &coef, a, f, claim0, t, grind);
    let g = row_mle(bits, &beta);
    let v: Vec<K> = (0..1usize << s)
        .into_par_iter()
        .map(|c| claims.iter().zip(&coef).zip(&ra).fold(K::from_raw(0), |acc, ((cl, &l), &r)| acc + l * r * cl.cols[c]))
        .collect();
    let (gamma, gv) = if s == 0 {
        (Vec::new(), g[0])
    } else {
        let (gamma, _, gv, _) = dense_product_rounds(tr, v, g, claim1, s, grind);
        (gamma, gv)
    };
    tr.send(&[gv]);
    BitClaim { point: beta.into_iter().chain(gamma).collect(), value: gv }
}

/// Verifier of [`batch_prove`].
pub fn batch_verify<V: VerifierTr + ?Sized>(tr: &mut V, t: usize, s: usize, claims: &[TensorClaim], grind: u32) -> Result<BitClaim> {
    assert!(!claims.is_empty() && claims.iter().all(|c| c.rows.len() == 1 << t && c.cols.len() == 1 << s));
    let coef = if claims.len() > 1 {
        tr.check_grind(G_LAMBDA)?;
        coefficients(tr.challenges(claims.len() - 1))
    } else {
        vec![one()]
    };
    let claim0 = coef.iter().zip(claims).fold(K::from_raw(0), |a, (&l, c)| a + l * c.value);
    let (beta, claim1) = verify_rounds(tr, claim0, t, 2, grind)?;
    let (gamma, fin) = verify_rounds(tr, claim1, s, 2, grind)?;
    let gv = tr.recv(1)?[0];
    let (eb, eg) = (eq_table_par(&beta), eq_table(&gamma));
    let dot = |x: &[K], e: &[K]| x.par_iter().zip(e.par_iter()).with_min_len(1 << 10).map(|(&p, &q)| p * q).reduce(|| K::from_raw(0), |p, q| p + q);
    let vg = claims.iter().zip(&coef).fold(K::from_raw(0), |acc, (c, &l)| acc + l * dot(&c.rows, &eb) * dot(&c.cols, &eg));
    if fin != vg * gv {
        return Err(Error::Reject("bitz batch: final product"));
    }
    Ok(BitClaim { point: beta.into_iter().chain(gamma).collect(), value: gv })
}
