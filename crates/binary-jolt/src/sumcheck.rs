//! Dense degree-3 product sumcheck kernel  sum_u eq(p, u) * L(u) * R(u)  with Gruen's split-eq
//! factorization and in-place folding (low variable first).
//!
//! Round message: q(X) of degree 2 with s(X) = eq(p_i, X) * prefix * q(X); we return q(0) and the
//! leading coefficient q_inf = sum E_rest * dL * dR, and q(1) is derived from the running claim.

use crate::eq::{eq_table_par, Hole};
use jolt_algebra::F128;
use rayon::prelude::*;

pub struct ProductSumcheck {
    pub left: Vec<F128>,
    pub right: Vec<F128>,
    point: Vec<F128>,
    round: usize,
}

impl ProductSumcheck {
    pub fn new(left: Vec<F128>, right: Vec<F128>, point: &[F128]) -> Self {
        assert_eq!(left.len(), 1 << point.len());
        ProductSumcheck { left, right, point: point.to_vec(), round: 0 }
    }

    /// (q(0), q_inf) for the current low variable.
    pub fn message(&self) -> (F128, F128) {
        let rest = &self.point[self.round + 1..];
        // eq over the remaining variables, split into low and high halves (Gruen/Dao-Thaler).
        let split = rest.len() / 2;
        let e_lo = eq_table_par(&rest[..split]);
        let e_hi = eq_table_par(&rest[split..]);
        let lo_len = e_lo.len();
        let (l, r) = (&self.left, &self.right);
        let (a, b) = e_hi
            .par_iter()
            .enumerate()
            .fold(
                || (F128::from_raw(0), F128::from_raw(0)),
                |(a0, ai), (h, &eh)| {
                    let (mut s0, mut si) = (F128::from_raw(0), F128::from_raw(0));
                    for (lo, &el) in e_lo.iter().enumerate() {
                        let j = h * lo_len + lo;
                        let (l0, l1, r0, r1) = (l[2 * j], l[2 * j + 1], r[2 * j], r[2 * j + 1]);
                        s0 += el * (l0 * r0);
                        si += el * ((l0 + l1) * (r0 + r1));
                    }
                    (a0 + eh * s0, ai + eh * si)
                },
            )
            .reduce(|| (F128::from_raw(0), F128::from_raw(0)), |(a, b), (c, d)| (a + c, b + d));
        (a, b)
    }

    /// Bind the low variable to r in place.
    pub fn bind(&mut self, r: F128) {
        // In-place: write folded values into the first half.
        fold_in_place(&mut self.left, r);
        fold_in_place(&mut self.right, r);
        self.round += 1;
    }
}

/// Bind the low variable of a dense table to r: v'[j] = v[2j] + r (v[2j] + v[2j+1]).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
pub fn fold_in_place(v: &mut Vec<F128>, r: F128) {
    let half = v.len() / 2;
    if half <= 1 << 12 {
        for j in 0..half {
            v[j] = v[2 * j] + r * (v[2 * j] + v[2 * j + 1]);
        }
        v.truncate(half);
        return;
    }
    let m = Mul::new(r);
    let out = crate::pool::collect(half, |j| m.fold_at(v, 2 * j).get());
    crate::pool::give(std::mem::replace(v, out));
}

/// Bind the low variable of a dense table to r: v'[j] = v[2j] + r (v[2j] + v[2j+1]).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub fn fold_in_place(v: &mut Vec<F128>, r: F128) {
    let half = v.len() / 2;
    if half <= 1 << 12 {
        // In place, ascending: four outputs per ZMM product from the eight inputs at 2p, which
        // include every output position p .. p + 4 (read before being written).
        let p = v.as_mut_ptr() as *mut u128;
        // SAFETY: v holds 2 half entries; see above for the in-place order.
        unsafe { crate::simd::fold_pairs_raw(p, p, half, r, false) };
        v.truncate(half);
        return;
    }
    let out = folded(v, r);
    crate::pool::give(std::mem::replace(v, out));
}

/// [v[2j] + r (v[2j] + v[2j+1]) for j < v.len() / 2] in a new table (pool storage, written in
/// parallel; non-temporal stores when it is large).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub(crate) fn folded(v: &[F128], r: F128) -> Vec<F128> {
    const CHUNK: usize = 1 << 12;
    let half = v.len() / 2;
    let mut out: Vec<F128> = crate::pool::storage(half);
    let nt = streams(half);
    out.spare_capacity_mut()[..half].par_chunks_mut(CHUNK).enumerate().for_each(|(c, o)| {
        // SAFETY: chunk c reads v[2 c CHUNK .. 2 (c CHUNK + o.len())] and writes its own slots;
        // F128 is a 16-byte u128 wrapper.
        unsafe { crate::simd::fold_pairs_raw(v.as_ptr().add(2 * c * CHUNK) as *const u128, o.as_mut_ptr() as *mut u128, o.len(), r, nt) }
    });
    // SAFETY: every slot below `half` was written above.
    unsafe { out.set_len(half) };
    out
}

/// Transpose an 8 x 8 bit matrix held as 8 bytes (row b in byte b, column j in bit j).
#[inline]
pub fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^= t ^ (t << 28);
    x
}

/// For 8 words w_0..w_7 of 128 bits, idx[x] = sum_b bit_x(w_b) << b for x in 0..128.
#[inline]
pub fn column_bytes(w8: &[u128; 8]) -> [u8; 128] {
    let mut out = [0u8; 128];
    for q in 0..16 {
        let mut m = 0u64;
        for (b, w) in w8.iter().enumerate() {
            m |= (((w >> (8 * q)) & 0xff) as u64) << (8 * b);
        }
        let t = transpose8(m);
        out[8 * q..8 * q + 8].copy_from_slice(&t.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_bytes_matches_naive() {
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..50 {
            let w: [u128; 8] = core::array::from_fn(|_| ((next() as u128) << 64) | next() as u128);
            let got = column_bytes(&w);
            for x in 0..128 {
                let mut idx = 0u8;
                for (b, wb) in w.iter().enumerate() {
                    idx |= (((wb >> x) & 1) as u8) << b;
                }
                assert_eq!(got[x], idx, "x={x}");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fused dense product rounds: one pass per round folds the previous challenge and accumulates
// the next message. Degree 2 in each variable (product of two multilinears).
// ---------------------------------------------------------------------------------------------

use crate::eq::eq_table_par as eqp;
use crate::protocol::{prove_round, ProverTr, K};
use crate::simd::{Mul, Wide, V};

#[inline]
fn fz() -> K {
    K::from_raw(0)
}

/// (c0, c2) of sum_j a(2j..) b(2j..) for the low variable, from unfolded tables.
pub(crate) fn plain_msg(a: &[K], b: &[K]) -> (K, K) {
    let h = a.len() / 2;
    let (x0, x2) = (0..h)
        .into_par_iter()
        .with_min_len(1 << 12)
        .fold(
            || (fz(), fz()),
            |(x0, x2), j| {
                let (a0, a1, b0, b1) = (a[2 * j], a[2 * j + 1], b[2 * j], b[2 * j + 1]);
                (x0 + a0 * b0, x2 + (a0 + a1) * (b0 + b1))
            },
        )
        .reduce(|| (fz(), fz()), |(a, b), (c, d)| (a + c, b + d));
    (x0, x2)
}

/// Fold both tables by r (low variable) and return the next round's (c0, c2), in one pass.
pub(crate) fn fold_and_msg(a: &mut Vec<K>, b: &mut Vec<K>, r: K) -> (K, K) {
    let h = a.len() / 2;
    let mut na = crate::pool::take(h);
    let mut nb = crate::pool::take(h);
    let (x0, x2) = na
        .par_chunks_mut(2)
        .zip(nb.par_chunks_mut(2))
        .enumerate()
        .with_min_len(1 << 11)
        .fold(
            || (fz(), fz()),
            |(mut x0, mut x2), (m, (oa, ob))| {
                let i = 4 * m;
                let a0 = a[i] + r * (a[i] + a[i + 1]);
                let b0 = b[i] + r * (b[i] + b[i + 1]);
                oa[0] = a0;
                ob[0] = b0;
                if oa.len() == 2 {
                    let a1 = a[i + 2] + r * (a[i + 2] + a[i + 3]);
                    let b1 = b[i + 2] + r * (b[i + 2] + b[i + 3]);
                    oa[1] = a1;
                    ob[1] = b1;
                    x0 += a0 * b0;
                    x2 += (a0 + a1) * (b0 + b1);
                }
                (x0, x2)
            },
        )
        .reduce(|| (fz(), fz()), |(a, b), (c, d)| (a + c, b + d));
    crate::pool::give(std::mem::replace(a, na));
    crate::pool::give(std::mem::replace(b, nb));
    (x0, x2)
}

/// Prove `rounds` rounds of sum_x a(x) b(x) = claim (degree 2), low variable first. Returns the
/// challenges, the final folded values (a(r), b(r)) and the final claim.
pub fn dense_product_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    mut a: Vec<K>,
    mut b: Vec<K>,
    mut claim: K,
    rounds: usize,
    grind: u32,
) -> (Vec<K>, K, K, K) {
    assert_eq!(a.len(), 1 << rounds);
    let mut point = Vec::with_capacity(rounds);
    let (mut c0, mut c2) = plain_msg(&a, &b);
    for k in 0..rounds {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        if k + 1 < rounds {
            let m = fold_and_msg(&mut a, &mut b, r);
            c0 = m.0;
            c2 = m.1;
        } else {
            fold_in_place(&mut a, r);
            fold_in_place(&mut b, r);
        }
    }
    (point, a[0], b[0], claim)
}

/// Gruen rounds for sum_u eq(tau, u) L(u) R(u) with a running claim: per round the prover sends
/// s(X) = pi eq(tau_k, X) q(X). `pi` is the eq prefix already accumulated by the caller (e.g.
/// from earlier variables of the same sumcheck); returns challenges, final L, R, claim and pi.
/// `combine` lets a caller batch several such instances: it receives each instance's s coefficients
/// and must return the round challenge (it sends the batched message itself).
pub struct EqProduct {
    pub l: Vec<K>,
    pub r: Vec<K>,
    pub tau: Vec<K>,
    pub claim: K,
    pub pi: K,
    round: usize,
    pending: Option<(K, K)>,
}

impl EqProduct {
    pub fn new(l: Vec<K>, r: Vec<K>, tau: Vec<K>, claim: K, pi: K) -> Self {
        assert_eq!(l.len(), 1 << tau.len());
        EqProduct { l, r, tau, claim, pi, round: 0, pending: None }
    }

    /// Coefficients of this round's s(X) (degree 3).
    pub fn round_poly(&mut self) -> crate::protocol::Result<Vec<K>> {
        let (q0, qi) = match self.pending.take() {
            Some(m) => m,
            None => eq_msg(&self.l, &self.r, &self.tau[self.round + 1..]),
        };
        crate::protocol::gruen_coeffs(self.claim, self.pi, self.tau[self.round], q0, &[qi])
    }

    /// Bind this round's variable to `ch`, given this round's s coefficients.
    pub fn bind(&mut self, s: &[K], ch: K) {
        self.claim = crate::protocol::poly_eval(s, ch);
        self.pi *= crate::protocol::eq1(self.tau[self.round], ch);
        self.round += 1;
        if self.round < self.tau.len() {
            let rest = &self.tau[self.round + 1..];
            self.pending = Some(fold_and_eq_msg(&mut self.l, &mut self.r, ch, rest));
        } else {
            fold_in_place(&mut self.l, ch);
            fold_in_place(&mut self.r, ch);
        }
    }
}

/// (q0, q_inf) with split-eq weights over `rest` (variables above the current one).
fn eq_msg(l: &[K], r: &[K], rest: &[K]) -> (K, K) {
    let split = rest.len() / 2;
    let e_lo = eqp(&rest[..split]);
    let e_hi = eqp(&rest[split..]);
    let lo_len = e_lo.len();
    let (a, b) = e_hi
        .par_iter()
        .enumerate()
        .fold(
            || (fz(), fz()),
            |(a0, ai), (h, &eh)| {
                let (mut s0, mut si) = (fz(), fz());
                for (lo, &el) in e_lo.iter().enumerate() {
                    let j = h * lo_len + lo;
                    let (l0, l1, r0, r1) = (l[2 * j], l[2 * j + 1], r[2 * j], r[2 * j + 1]);
                    s0 += el * (l0 * r0);
                    si += el * ((l0 + l1) * (r0 + r1));
                }
                (a0 + eh * s0, ai + eh * si)
            },
        )
        .reduce(|| (fz(), fz()), |(a, b), (c, d)| (a + c, b + d));
    (a, b)
}

/// Fold by ch and compute the next (q0, q_inf) in one pass.
fn fold_and_eq_msg(l: &mut Vec<K>, r: &mut Vec<K>, ch: K, rest: &[K]) -> (K, K) {
    let h = l.len() / 2; // new length
    let mut nl = crate::pool::take(h);
    let mut nr = crate::pool::take(h);
    let split = rest.len() / 2;
    let e_lo = eqp(&rest[..split]);
    let e_hi = eqp(&rest[split..]);
    let lo_len = e_lo.len();
    // new pair j = (nl[2j], nl[2j+1]) from old l[4j..4j+4]; j = hi * lo_len + lo.
    let (a, b) = nl
        .par_chunks_mut(2 * lo_len)
        .zip(nr.par_chunks_mut(2 * lo_len))
        .zip(e_hi.par_iter())
        .enumerate()
        .fold(
            || (fz(), fz()),
            |(a0, ai), (hi, ((cl, cr), &eh))| {
                let (mut s0, mut si) = (fz(), fz());
                for (lo, &el) in e_lo.iter().enumerate() {
                    let j = hi * lo_len + lo;
                    let i = 4 * j;
                    let l0 = l[i] + ch * (l[i] + l[i + 1]);
                    let l1 = l[i + 2] + ch * (l[i + 2] + l[i + 3]);
                    let r0 = r[i] + ch * (r[i] + r[i + 1]);
                    let r1 = r[i + 2] + ch * (r[i + 2] + r[i + 3]);
                    cl[2 * lo] = l0;
                    cl[2 * lo + 1] = l1;
                    cr[2 * lo] = r0;
                    cr[2 * lo + 1] = r1;
                    s0 += el * (l0 * r0);
                    si += el * ((l0 + l1) * (r0 + r1));
                }
                (a0 + eh * s0, ai + eh * si)
            },
        )
        .reduce(|| (fz(), fz()), |(a, b), (c, d)| (a + c, b + d));
    crate::pool::give(std::mem::replace(l, nl));
    crate::pool::give(std::mem::replace(r, nr));
    (a, b)
}

#[cfg(test)]
mod fused_tests {
    use super::*;
    use crate::protocol::{eq1, jt, mle, poly_eval, verify_rounds, TestRng};

    #[test]
    fn dense_product_rounds_match_verifier_and_oracle() {
        let mut rng = TestRng(81);
        for m in [1usize, 2, 5, 13] {
            let a = rng.ks(1 << m);
            let b = rng.ks(1 << m);
            let claim = a.iter().zip(&b).fold(fz(), |s, (&x, &y)| s + x * y);
            let mut p = jt::prover(b"dpr");
            let (pt, fa, fb, fin) = dense_product_rounds(&mut p, a.clone(), b.clone(), claim, m, 1);
            assert_eq!(fa, mle(&a, &pt));
            assert_eq!(fb, mle(&b, &pt));
            assert_eq!(fin, fa * fb);
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"dpr", &narg);
            let (vp, vfin) = verify_rounds(&mut v, claim, m, 2, 1).unwrap();
            assert_eq!(vp, pt);
            assert_eq!(vfin, fin);
        }
    }

    #[test]
    fn eq_product_matches_oracle() {
        let mut rng = TestRng(82);
        for m in [1usize, 3, 12] {
            let l = rng.ks(1 << m);
            let r = rng.ks(1 << m);
            let tau = rng.ks(m);
            let e = crate::eq::eq_table(&tau);
            let claim = (0..1 << m).fold(fz(), |s, u| s + e[u] * l[u] * r[u]);
            let mut ep = EqProduct::new(l.clone(), r.clone(), tau.clone(), claim, K::from_raw(1));
            let mut pt = Vec::new();
            let mut c = claim;
            for k in 0..m {
                let s = ep.round_poly().unwrap();
                assert_eq!(poly_eval(&s, fz()) + poly_eval(&s, K::from_raw(1)), c);
                let ch = rng.k();
                c = poly_eval(&s, ch);
                ep.bind(&s, ch);
                pt.push(ch);
                let _ = k;
            }
            let pi = tau.iter().zip(&pt).fold(K::from_raw(1), |a, (&t, &x)| a * eq1(t, x));
            assert_eq!(ep.pi, pi);
            assert_eq!(c, pi * mle(&l, &pt) * mle(&r, &pt));
            assert_eq!(ep.l[0], mle(&l, &pt));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Batched split-eq passes. Every round of an eq-weighted sumcheck is one parallel pass over the
// pairs (2j, 2j+1) of the current low variable: a producer computes the pair values (streamed from
// compact witness data, materialized, or folded from the previous round's tables) and the pass
// accumulates sum_j eq(rest, j) v(j) per instance with Gruen's split eq (rest = lo || hi).
// ---------------------------------------------------------------------------------------------

/// Pairs handed to a producer per call (32 pairs = one 64-cycle chunk when pairs are cycles).
pub const BLOCK: usize = 128;

/// inner[i * comps + c] += sum_k lo[i][lo0 + k] vals[k * ni * comps + i * comps + c] over the
/// block's pairs (vals.len() / (ni * comps) of them): per instance, its components' sums stay in
/// registers over the block, one reduction each.
#[inline]
fn weigh_block(inner: &mut [K], vals: &[K], lo: &[Vec<K>], lo0: usize, comps: usize) {
    let width = lo.len() * comps;
    let cnt = vals.len() / width;
    for (i, (l, acc)) in lo.iter().zip(inner.chunks_exact_mut(comps)).enumerate() {
        let (w, v) = (&l[lo0..lo0 + cnt], &vals[i * comps..]);
        match comps {
            1 => crate::simd::weigh::<1>(w, v, width, acc),
            2 => crate::simd::weigh::<2>(w, v, width, acc),
            4 => crate::simd::weigh::<4>(w, v, width, acc),
            // x86-64: one pass over the weights for all components (the weights' lanes shared).
            #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            3 => crate::simd::weigh::<3>(w, v, width, acc),
            #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            6 => crate::simd::weigh::<6>(w, v, width, acc),
            #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            8 => crate::simd::weigh::<8>(w, v, width, acc),
            _ => {
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += crate::simd::dot_strided(w, &v[c..], width);
                }
            }
        }
    }
}

/// The constant tail of a padding-aware pass: every pair in `pairs` has the values `vals`
/// (v_{i,c} at vals[i * comps + c]), e.g. the pairs of a trace's halted padding.
#[derive(Clone, Debug)]
pub struct PassTail<'a> {
    pub pairs: std::ops::Range<usize>,
    pub vals: &'a [K],
}

/// The blocks of an eq pass over `pairs` pairs (2^(m/2) pairs, m = log2 `pairs`, sharing one high
/// eq weight) and those of them a pass with tail pairs `tail` skips (holding only tail pairs): the
/// one rule for [`eq_pass_tail`], [`eq_pass_waves_tail`], the Routers' fused passes and the tables
/// that leave those pairs unstored (`ProductBatch::messages`, the Routers' cycle rounds). Returns
/// (pairs per block, the skipped blocks).
pub(crate) fn pass_blocks(pairs: usize, tail: Option<&std::ops::Range<usize>>) -> (usize, std::ops::Range<usize>) {
    let lo_len = 1usize << (pairs.trailing_zeros() / 2);
    (lo_len, tail.map_or(0..0, |t| crate::eq::hole_blocks(pairs / lo_len, lo_len, t)))
}

/// out[i * comps + c] += (the eq mass of the blocks of `hole`) * tail value: the skipped pairs'
/// share of a pass (the low eq weights of a block sum to 1).
fn add_tail(out: &mut [K], hi: &[Vec<K>], comps: usize, hole: &std::ops::Range<usize>, tail: Option<&PassTail>) {
    if let Some(t) = tail.filter(|_| !hole.is_empty()) {
        assert_eq!(t.vals.len(), out.len(), "tail values per instance and component");
        for (i, h) in hi.iter().enumerate() {
            let mass = crate::eq::hole_mass(h, hole.clone());
            for c in 0..comps {
                out[i * comps + c] += mass * t.vals[i * comps + c];
            }
        }
    }
}

/// For instances i with eq points `rests[i]` (all of length log2 `pairs`) and components c < comps:
///   out[i * comps + c] = sum_j eq(rests[i], j) v_{i,c}(j).
/// `fill(j0, dst, vals)` produces pairs j0 .. j0 + cnt into vals[(j - j0) * ni * comps + i * comps + c]
/// (cnt = vals.len() / (ni * comps), at most BLOCK) and may write `per_pair` raw values per pair into
/// `dst`, the matching slice of the caller's table (empty when `per_pair` is 0).
pub fn eq_pass<F>(rests: &[&[K]], comps: usize, pairs: usize, dst: &mut [u128], per_pair: usize, fill: F) -> Vec<K>
where
    F: Fn(usize, &mut [u128], &mut [K]) + Sync,
{
    eq_pass_tail(rests, comps, pairs, dst, per_pair, None, fill).0
}

/// [`eq_pass`] with a constant tail (padding-aware): `fill` produces only the blocks of pairs
/// (`2^(m/2)` pairs sharing one high eq weight) that hold a pair outside `tail.pairs`, and the
/// blocks it skips add `tail.vals` times their eq mass. Returns the sums and the pairs skipped (a
/// whole number of blocks; `dst` is written everywhere else).
pub fn eq_pass_tail<F>(rests: &[&[K]], comps: usize, pairs: usize, dst: &mut [u128], per_pair: usize, tail: Option<PassTail>, fill: F) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [u128], &mut [K]) + Sync,
{
    let ni = rests.len();
    let m = pairs.trailing_zeros() as usize;
    assert_eq!(1usize << m, pairs);
    assert!(rests.iter().all(|r| r.len() == m), "eq_pass: rest length");
    assert_eq!(dst.len(), pairs * per_pair);
    let (lo_len, hole) = pass_blocks(pairs, tail.as_ref().map(|t| &t.pairs));
    let split = lo_len.trailing_zeros() as usize;
    let lo: Vec<Vec<K>> = rests.iter().map(|r| eqp(&r[..split])).collect();
    let hi: Vec<Vec<K>> = rests.iter().map(|r| eqp(&r[split..])).collect();
    let width = ni * comps;
    type State = (Vec<K>, Vec<K>, Vec<K>);
    let init = || -> State { (vec![fz(); width], vec![fz(); width], vec![fz(); BLOCK.min(lo_len) * width]) };
    let body = |mut st: State, (h, dst_h): (usize, &mut [u128])| -> State {
        let (outer, inner, vals) = &mut st;
        inner.iter_mut().for_each(|a| *a = fz());
        let mut lo0 = 0;
        while lo0 < lo_len {
            let cnt = BLOCK.min(lo_len - lo0);
            let v = &mut vals[..cnt * width];
            fill(h * lo_len + lo0, &mut dst_h[lo0 * per_pair..(lo0 + cnt) * per_pair], v);
            let t0 = prof::t();
            weigh_block(inner, v, &lo, lo0, comps);
            prof::add(&prof::WEIGH, t0);
            lo0 += cnt;
        }
        for i in 0..ni {
            for c in 0..comps {
                outer[i * comps + c] += hi[i][h] * inner[i * comps + c];
            }
        }
        st
    };
    let merge = |mut a: State, b: State| -> State {
        for (x, y) in a.0.iter_mut().zip(b.0) {
            *x += y;
        }
        a
    };
    let min_h = (1usize << 12).div_ceil(lo_len).max(1);
    let st = if per_pair > 0 {
        dst.par_chunks_mut(lo_len * per_pair).enumerate().with_min_len(min_h).filter(|(h, _)| !hole.contains(h)).fold(init, body).reduce(init, merge)
    } else {
        let blocks: Vec<usize> = crate::eq::outside(pairs / lo_len, &hole).collect();
        blocks.into_par_iter().with_min_len(min_h).map(|h| (h, &mut [][..])).fold(init, body).reduce(init, merge)
    };
    let mut out = st.0;
    add_tail(&mut out, &hi, comps, &hole, tail.as_ref());
    (out, hole.start * lo_len..hole.end * lo_len)
}

/// `eq_pass` without a table output, its blocks of pairs (the `2^split` pairs sharing one `hi`
/// weight) run in dependency waves: block h only after block h/2 (wave k holds blocks 2^(k-1) ..
/// 2^k), so a `fill` that writes the outputs of block h where block h/2 read its inputs (an
/// in-place fold) never overwrites a value before it is read. The sums are exact field sums, so
/// they equal `eq_pass`'s in any order.
pub fn eq_pass_waves<F>(rests: &[&[K]], comps: usize, pairs: usize, fill: F) -> Vec<K>
where
    F: Fn(usize, &mut [K]) + Sync,
{
    eq_pass_waves_tail(rests, comps, pairs, None, fill).0
}

/// [`eq_pass_waves`] with a constant tail, as [`eq_pass_tail`] is [`eq_pass`]'s.
pub fn eq_pass_waves_tail<F>(rests: &[&[K]], comps: usize, pairs: usize, tail: Option<PassTail>, fill: F) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [K]) + Sync,
{
    let ni = rests.len();
    let m = pairs.trailing_zeros() as usize;
    assert_eq!(1usize << m, pairs);
    assert!(rests.iter().all(|r| r.len() == m), "eq_pass_waves: rest length");
    let (lo_len, hole) = pass_blocks(pairs, tail.as_ref().map(|t| &t.pairs));
    let split = lo_len.trailing_zeros() as usize;
    let lo: Vec<Vec<K>> = rests.iter().map(|r| eqp(&r[..split])).collect();
    let hi: Vec<Vec<K>> = rests.iter().map(|r| eqp(&r[split..])).collect();
    let width = ni * comps;
    type State = (Vec<K>, Vec<K>, Vec<K>);
    let init = || -> State { (vec![fz(); width], vec![fz(); width], vec![fz(); BLOCK.min(lo_len) * width]) };
    let body = |mut st: State, h: usize| -> State {
        let (outer, inner, vals) = &mut st;
        inner.iter_mut().for_each(|a| *a = fz());
        let mut lo0 = 0;
        while lo0 < lo_len {
            let cnt = BLOCK.min(lo_len - lo0);
            let v = &mut vals[..cnt * width];
            fill(h * lo_len + lo0, v);
            let t0 = prof::t();
            weigh_block(inner, v, &lo, lo0, comps);
            prof::add(&prof::WEIGH, t0);
            lo0 += cnt;
        }
        for i in 0..ni {
            for c in 0..comps {
                outer[i * comps + c] += hi[i][h] * inner[i * comps + c];
            }
        }
        st
    };
    let merge = |mut a: State, b: State| -> State {
        for (x, y) in a.0.iter_mut().zip(b.0) {
            *x += y;
        }
        a
    };
    let min_h = (1usize << 12).div_ceil(lo_len).max(1);
    let blocks = pairs >> split;
    let mut total = vec![fz(); width];
    let mut start = 0;
    // A skipped block writes nothing, and the blocks that read where it would have written (in
    // place) read only their own inputs, so the waves keep their order with the hole left out.
    while start < blocks {
        let end = (2 * start).clamp(1, blocks);
        let st = (start..end).into_par_iter().with_min_len(min_h).filter(|h| !hole.contains(h)).fold(init, body).reduce(init, merge);
        for (t, x) in total.iter_mut().zip(st.0) {
            *t += x;
        }
        start = end;
    }
    add_tail(&mut total, &hi, comps, &hole, tail.as_ref());
    (total, hole.start * lo_len..hole.end * lo_len)
}

/// A pointer shared by the tasks of an in-place fold (see `ProductBatch::messages`).
#[derive(Clone, Copy)]
struct SharedRows(*mut u128);
// SAFETY: only used by `eq_pass_waves` fills, whose blocks touch disjoint or already-read rows.
unsafe impl Send for SharedRows {}
unsafe impl Sync for SharedRows {}

/// Fold positions 2p, 2p+1 of interleaved tables (`width` values per position) into position p,
/// in place, for p in `range` ascending. Position p overwrites the rows of position p, which the
/// caller has already folded into position p/2 (or, for p = 0, reads first).
///
/// # Safety
/// `base` points to at least 2 * range.end * width values, no other thread touches the rows of
/// positions `range` or 2 * range, and every position in p / 2 for p in `range`, p > 0, outside
/// `range` has been folded already.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
unsafe fn fold_rows_in_place(base: *mut u128, range: std::ops::Range<usize>, width: usize, r: K) {
    let m = Mul::new(r);
    for p in range {
        // Value c of position p from values c of positions 2p and 2p + 1. For p = 0 the output
        // row is the first input row: each value is read before it is overwritten.
        // SAFETY: positions up to 2 range.end - 1 lie in the buffer, and the caller owns them.
        for c in 0..width {
            let x0 = V::load(base.add(2 * p * width + c));
            let x1 = V::load(base.add((2 * p + 1) * width + c));
            x0.add(m.mul(x0.add(x1))).store(base.add(p * width + c));
        }
    }
}

/// `fold_rows_in_place` with four values per ZMM product (see [`fold_rows_x4`]). The batched
/// reads of a step (positions 2p .. 2p + 2s) all precede its writes (positions p .. p + s), and
/// the positions it writes, other than those it reads, were read by earlier steps.
///
/// # Safety
/// As `fold_rows_in_place`.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
unsafe fn fold_rows_in_place(base: *mut u128, range: std::ops::Range<usize>, width: usize, r: K) {
    fold_rows_x4(base, base, range, width, r)
}

/// Position p of `dst` (`width` values) from positions 2p, 2p + 1 of `src`, for p in `range`
/// ascending, on ZMM registers: four positions per product for width 1, two for width 2, else
/// four values of a position per product and the last width mod 4 one at a time.
///
/// # Safety
/// `src` holds positions up to 2 range.end - 1 and `dst` up to range.end - 1. When they overlap,
/// `dst == src` and every position written was read before (as `fold_rows_in_place`).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
unsafe fn fold_rows_x4(src: *const u128, dst: *mut u128, range: std::ops::Range<usize>, width: usize, r: K) {
    use crate::simd::{Mul4, V4};
    let m = Mul::new(r);
    let m4 = Mul4::splat(&m);
    let mut p = range.start;
    match width {
        1 => {
            while p + 4 <= range.end {
                let (a, b) = (V4::load(src.add(2 * p)), V4::load(src.add(2 * p + 4)));
                m4.fold(V4::evens(a, b), V4::odds(a, b)).store(dst.add(p));
                p += 4;
            }
        }
        2 => {
            while p + 2 <= range.end {
                let (a, b) = (V4::load(src.add(4 * p)), V4::load(src.add(4 * p + 4)));
                m4.fold(V4::low_halves(a, b), V4::high_halves(a, b)).store(dst.add(2 * p));
                p += 2;
            }
        }
        w if w % 4 == 2 => {
            // Two positions per step (2w values, w / 2 ZMM products): position p's chunks, the
            // chunk straddling p and p + 1 (two 32-byte halves), then position p + 1's chunks.
            // From p = 2 on a step's writes (positions p, p + 1) miss its reads (2p .. 2p + 4), so
            // in place too; positions 0 and 1 go one at a time.
            let h = w - 2;
            let one = |p: usize| {
                let (s0, s1, d) = (src.add(2 * p * w), src.add((2 * p + 1) * w), dst.add(p * w));
                for c in (0..h).step_by(4) {
                    m4.fold(V4::load(s0.add(c)), V4::load(s1.add(c))).store(d.add(c));
                }
                for c in h..w {
                    m.fold(V::load(s0.add(c)), V::load(s1.add(c))).store(d.add(c));
                }
            };
            while p < range.end && p < 2 {
                one(p);
                p += 1;
            }
            while p + 2 <= range.end {
                let (a, b, d) = (src.add(2 * p * w), src.add((2 * p + 2) * w), dst.add(p * w));
                for c in (0..h).step_by(4) {
                    m4.fold(V4::load(a.add(c)), V4::load(a.add(w + c))).store(d.add(c));
                }
                m4.fold(V4::load2(a.add(h), b), V4::load2(a.add(w + h), b.add(w))).store(d.add(h));
                for c in (2..w).step_by(4) {
                    m4.fold(V4::load(b.add(c)), V4::load(b.add(w + c))).store(d.add(w + c));
                }
                p += 2;
            }
        }
        _ => {
            let w4 = width & !3;
            while p < range.end {
                let (s0, s1, d) = (src.add(2 * p * width), src.add((2 * p + 1) * width), dst.add(p * width));
                for c in (0..w4).step_by(4) {
                    m4.fold(V4::load(s0.add(c)), V4::load(s1.add(c))).store(d.add(c));
                }
                for c in w4..width {
                    m.fold(V::load(s0.add(c)), V::load(s1.add(c))).store(d.add(c));
                }
                p += 1;
            }
        }
    }
    while p < range.end {
        for c in 0..width {
            m.fold(V::load(src.add(2 * p * width + c)), V::load(src.add((2 * p + 1) * width + c))).store(dst.add(p * width + c));
        }
        p += 1;
    }
}

/// One instance of a batched product sumcheck:
///   coef * sum_u eq(tau, u) [ sum_{(a,b) in prods} T_a(u) T_b(u) + sum_{c in lin} T_c(u) ]
/// over shared tables T. `claim` and `pi` are the running claim and eq prefix of the instance.
#[derive(Clone, Debug)]
pub struct ProductInst {
    pub tau: Vec<K>,
    pub coef: K,
    pub claim: K,
    pub pi: K,
    pub prods: Vec<(usize, usize)>,
    pub lin: Vec<usize>,
}

impl ProductInst {
    /// (q(0), q_inf) contributions of one pair, from the tables' values at 2j (v0) and 2j+1 (v1).
    #[inline]
    fn pair(&self, v0: &[u128], v1: &[u128]) -> (K, K) {
        // The products are added unreduced (one reduction per sum).
        let (mut q0, mut qi) = (Wide::zero(), Wide::zero());
        for &(x, y) in &self.prods {
            let (a, b) = (V::at_raw(v0, x), V::at_raw(v0, y));
            q0.madd2(a, b);
            qi.madd2(a.add(V::at_raw(v1, x)), b.add(V::at_raw(v1, y)));
        }
        let lin = self.lin.iter().fold(V::zero(), |s, &c| s.add(V::at_raw(v0, c)));
        (q0.get() + lin.get(), qi.get())
    }
}

/// Every instance's (q(0), q_inf) contributions of every pair of `rows` (pair k: positions 2k and
/// 2k + 1, `width` values each): out[(k ni + i) 2 ..][..2] for instance i of ni.
#[inline(always)]
fn pair_values(insts: &[ProductInst], rows: &[u128], width: usize, out: &mut [K]) {
    let ni = insts.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let done = pair_values_x4(insts, rows, width, out);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    let done = 0;
    for (k, rows) in rows.chunks_exact(2 * width).enumerate().skip(done) {
        let (v0, v1) = rows.split_at(width);
        for (i, inst) in insts.iter().enumerate() {
            let (a, c) = inst.pair(v0, v1);
            out[(k * ni + i) * 2] = a;
            out[(k * ni + i) * 2 + 1] = c;
        }
    }
}

/// `pair_values` on four pairs per ZMM product, for the pairs in groups of four; returns how many
/// pairs it did.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
fn pair_values_x4(insts: &[ProductInst], rows: &[u128], width: usize, out: &mut [K]) -> usize {
    use crate::simd::{Wide4, V4};
    let ni = insts.len();
    let pairs = rows.len() / (2 * width);
    let p4 = pairs & !3;
    assert!(out.len() >= 2 * ni * pairs && insts.iter().all(|i| i.prods.iter().all(|&(x, y)| x.max(y) < width) && i.lin.iter().all(|&c| c < width)));
    let st = 2 * width;
    let o = out.as_mut_ptr() as *mut u128;
    for k in (0..p4).step_by(4) {
        // SAFETY: pairs k .. k + 4 lie in `rows` (stride 2 width, every index below 2 width,
        // asserted) and their outputs in `out` (asserted); K is a 16-byte u128 wrapper.
        unsafe {
            let base = rows.as_ptr().add(k * st);
            for (i, inst) in insts.iter().enumerate() {
                let (mut q0, mut qi) = (Wide4::zero(), Wide4::zero());
                for &(x, y) in &inst.prods {
                    let (a, b, a1, b1) = if y == x + 1 {
                        // Adjacent factors: one 32-byte load per pair and side.
                        let pairs = |o: usize| {
                            let (u, v) = (V4::load2(base.add(o), base.add(st + o)), V4::load2(base.add(2 * st + o), base.add(3 * st + o)));
                            (V4::evens(u, v), V4::odds(u, v))
                        };
                        let ((a, b), (a1, b1)) = (pairs(x), pairs(width + x));
                        (a, b, a1, b1)
                    } else {
                        (V4::gather(base.add(x), st), V4::gather(base.add(y), st), V4::gather(base.add(width + x), st), V4::gather(base.add(width + y), st))
                    };
                    q0.madd2(a, b);
                    qi.madd2(a.add(a1), b.add(b1));
                }
                let lin = inst.lin.iter().fold(V4::zero(), |s, &c| s.add(V4::gather(base.add(c), st)));
                V4::store_pairs(q0.reduced().add(lin), qi.reduced(), o.add((k * ni + i) * 2), 2 * ni);
            }
        }
    }
    p4
}

/// Fold the low variable of interleaved tables (`width` raw values per position) by r: position p
/// of `dst` from positions 2p, 2p+1 of `src`, for dst positions p0 .. p0 + dst.len() / width.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
fn fold_rows(src: &[u128], dst: &mut [u128], p0: usize, width: usize, r: K) {
    let rows = dst.len() / width;
    assert!(src.len() >= 2 * (p0 + rows) * width);
    // SAFETY: src holds positions 2 p0 .. 2 (p0 + rows) and dst positions p0 .. p0 + rows
    // (relative to its start); they do not overlap.
    unsafe { fold_rows_x4(src[2 * p0 * width..].as_ptr(), dst.as_mut_ptr(), 0..rows, width, r) }
}

/// Fold the low variable of interleaved tables (`width` raw values per position) by r: position p
/// of `dst` from positions 2p, 2p+1 of `src`, for dst positions p0 .. p0 + dst.len() / width.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
fn fold_rows(src: &[u128], dst: &mut [u128], p0: usize, width: usize, r: K) {
    let m = Mul::new(r);
    let s = &src[2 * p0 * width..];
    for (p, row) in dst.chunks_exact_mut(width).enumerate() {
        let (a, b) = (&s[2 * p * width..(2 * p + 1) * width], &s[(2 * p + 1) * width..(2 * p + 2) * width]);
        for c in 0..width {
            let (x0, x1) = (V::at_raw(a, c), V::at_raw(b, c));
            x0.add(m.mul(x0.add(x1))).put_raw(row, c);
        }
    }
}

/// Fold `filled` (2^(j+1) rows per pair, `width` raw values per row) by rs[0], .., rs[j-1] (low variable first) into
/// `dst` (2 rows per pair), through `tmp` (at least half of `filled`; unused when j = 1). The deep producers' rows at
/// their bound positions.
fn fold_chain(filled: &mut [u128], tmp: &mut [u128], dst: &mut [u128], width: usize, rs: &[K]) {
    let mut rows = filled.len() / width;
    let (mut a, mut b): (&mut [u128], &mut [u128]) = (filled, tmp);
    for (i, &r) in rs.iter().enumerate() {
        let half = rows / 2;
        if i + 1 == rs.len() {
            fold_rows(&a[..rows * width], &mut dst[..half * width], 0, width, r);
        } else {
            fold_rows(&a[..rows * width], &mut b[..half * width], 0, width, r);
            std::mem::swap(&mut a, &mut b);
        }
        rows = half;
    }
}

/// Tables of more bytes than this are written with non-temporal stores on x86-64 (`streamed`):
/// they exceed the last-level cache, so the next pass reads them from memory anyway, and plain
/// stores would first read every line they write (half again the traffic of a fold). Unit tests
/// stream from 1 KiB, so that both paths run.
const STREAM_BYTES: usize = if cfg!(test) { 1 << 10 } else { 64 << 20 };

/// Whether a table of `len` raw values is written through `streamed` (or with non-temporal
/// stores directly).
#[inline]
pub(crate) fn streams(len: usize) -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) && len * 16 > STREAM_BYTES
}

/// `f` on a per-thread scratch table of `len` values (stale contents), whose values then go to
/// dst .. dst + len with non-temporal stores (fenced). The scratch stays in cache, so `f` can
/// read back what it wrote.
///
/// # Safety
/// dst .. dst + len is writable and no other thread accesses it during the call.
unsafe fn streamed<R>(dst: *mut u128, len: usize, f: impl FnOnce(&mut [u128]) -> R) -> R {
    with_scratch(len, |buf| {
        let r = f(buf);
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            crate::simd::stream_copy(dst, buf.as_ptr(), len);
            crate::simd::stream_fence();
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, len);
        r
    })
}

/// `f` on a per-thread scratch table of `len` values (stale contents).
fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [u128]) -> R) -> R {
    thread_local!(static SCRATCH: std::cell::Cell<Vec<u128>> = const { std::cell::Cell::new(Vec::new()) });
    // Taken out while in use: a nested call on this thread (rayon work stealing inside `f`)
    // finds it empty and allocates its own.
    let mut buf = SCRATCH.with(|c| c.take());
    if buf.len() < len {
        buf.resize(len, 0);
    }
    let r = f(&mut buf[..len]);
    SCRATCH.with(|c| c.set(buf));
    r
}

/// Cycle counters of the batch passes' parts (fill, fold, pair values, weigh, stream copies), on
/// with BINARY_JOLT_BATCH_PROF (x86-64; profiling only, printed per traced batch).
pub(crate) mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static FILL: AtomicU64 = AtomicU64::new(0);
    pub static FOLD: AtomicU64 = AtomicU64::new(0);
    pub static PAIR: AtomicU64 = AtomicU64::new(0);
    pub static WEIGH: AtomicU64 = AtomicU64::new(0);
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        cfg!(target_arch = "x86_64") && *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_BATCH_PROF").is_some())
    }
    #[inline(always)]
    pub fn t() -> u64 {
        #[cfg(target_arch = "x86_64")]
        if on() {
            // SAFETY: RDTSC is baseline on x86-64.
            return unsafe { std::arch::x86_64::_rdtsc() };
        }
        0
    }
    #[inline(always)]
    pub fn add(c: &AtomicU64, t0: u64) {
        if on() {
            c.fetch_add(t().wrapping_sub(t0), Ordering::Relaxed);
        }
    }
    /// Print and reset the counters (milliseconds of thread time at the TSC rate in GHz).
    pub fn dump(label: &str) {
        if on() {
            let ghz = 4.3;
            let g = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / ghz / 1e6;
            eprintln!("[batchprof] {label} fill={:.1} fold={:.1} pair={:.1} weigh={:.1} (thread-ms)", g(&FILL), g(&FOLD), g(&PAIR), g(&WEIGH));
        }
    }
}

/// With BINARY_JOLT_TWIST_TRACE set: one line per batch (shape and table size), for profiling.
fn batch_trace(kind: &str, width: usize, m: usize, insts: &[ProductInst]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_TWIST_TRACE").is_some()) {
        let prods: usize = insts.iter().map(|i| i.prods.len()).sum();
        let lin: usize = insts.iter().map(|i| i.lin.len()).sum();
        eprintln!("[batch] {kind} width={width} m={m} insts={} prods={prods} lin={lin} mib={}", insts.len(), (width << m) * 16 >> 20);
    }
}

/// The constant row of the positions `tail` of a table, from `fill` at two of them (empty when the
/// tail holds no pair of positions).
fn tail_row<F>(width: usize, tail: &std::ops::Range<usize>, fill: &F) -> Vec<u128>
where
    F: Fn(usize, &mut [u128]) + Sync,
{
    let p = tail.start.next_multiple_of(2);
    if p + 2 > tail.end {
        return Vec::new();
    }
    let mut rows = vec![0u128; 2 * width];
    fill(p, &mut rows);
    rows.truncate(width);
    rows
}

/// The pairs whose `per` positions all lie in `tail` (pair j covers positions per j .. per (j + 1)).
fn tail_pairs(tail: &std::ops::Range<usize>, per: usize) -> std::ops::Range<usize> {
    let (a, b) = (tail.start.div_ceil(per), tail.end / per);
    a..b.max(a)
}

/// The pairs a pass over `pairs` pairs skips when `tail` are tail pairs (`eq_pass_tail`'s blocks,
/// [`pass_blocks`]).
fn skipped_pairs(pairs: usize, tail: &std::ops::Range<usize>) -> std::ops::Range<usize> {
    let (lo_len, h) = pass_blocks(pairs, Some(tail));
    h.start * lo_len..h.end * lo_len
}

/// Resize a raw table without serial writes, taking storage from the table pool when it grows
/// (every caller writes the entries it reads).
fn set_len(v: &mut Vec<u128>, n: usize) {
    crate::pool::fit(v, n);
}

/// Batched Gruen rounds over interleaved tables (position-major, `width` values per position), low
/// variable first. Each round is one pass that folds the previous challenge into the tables and
/// computes every instance's message.
///
/// One buffer holds the tables: the first fold runs in place, and later folds alternate between
/// its low part and the part right after the current tables, so the batch never holds more than
/// its produced tables.
pub struct ProductBatch {
    width: usize,
    vals: Vec<u128>,
    /// The current tables are vals[cur .. cur + len].
    cur: usize,
    len: usize,
    spare: Vec<u128>,
    pub insts: Vec<ProductInst>,
    /// Variables of every tau bound so far.
    round: usize,
    msg: Option<Vec<(K, K)>>,
    pending: Option<K>,
    /// Degree of the round polynomials: 3, or 2 when no instance has a product.
    degree: usize,
    /// Padding-aware batches (`produce_bound_live`, `produce_with_bound_live`): the positions
    /// `hole` of the current tables are the constant row `tail` (`width` raw values) and are not
    /// stored; a pass stores the tail where it reads ([`ProductBatch::shrink_hole`]); a fold of two
    /// tail positions is the tail again, and a pass adds the skipped pairs' messages times their eq
    /// mass. Without a tail (`tail` empty) the hole is empty.
    hole: Hole,
    tail: Vec<u128>,
}

impl ProductBatch {
    /// Degree-2 rounds (every instance linear in the tables).
    pub fn with_degree(mut self, degree: usize) -> Self {
        assert!(degree == 3 || (degree == 2 && self.insts.iter().all(|i| i.prods.is_empty())));
        self.degree = degree;
        self
    }

    /// Tables of 2^m positions produced by `fill(p0, rows)` (rows for positions p0 .. p0 +
    /// rows.len() / width), with the first round's messages computed in the same pass. The first
    /// `round` coordinates of every tau are already bound; `bufs` are recycled table buffers.
    pub fn produce<F>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        Self::produce_live(width, m, insts, round, bufs, fill, 0..0)
    }

    /// [`ProductBatch::produce`], padding-aware: the positions `tail` are one constant row, which
    /// `fill` gives there; only the blocks of pairs holding another position are filled and
    /// stored, and the skipped pairs add their messages times their eq mass (as
    /// [`ProductBatch::produce_bound_live`], with the tables stored at full size).
    pub fn produce_live<F>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tail: std::ops::Range<usize>) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        assert!(insts.iter().all(|i| i.tau.len() == round + m), "produce: tau length");
        batch_trace("produce", width, m, &insts);
        let (mut vals, spare) = bufs;
        set_len(&mut vals, width << m);
        let row = if m == 0 { Vec::new() } else { tail_row(width, &tail, &fill) };
        let mut b = ProductBatch { width, vals, cur: 0, len: width << m, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        if m == 0 {
            fill(0, &mut b.vals);
            return b;
        }
        let tv = b.tail_values();
        let pt = (!b.tail.is_empty()).then(|| PassTail { pairs: tail_pairs(&tail, 2), vals: &tv });
        let rests: Vec<&[K]> = b.insts.iter().map(|i| &i.tau[round + 1..]).collect();
        let (q, skip) = if streams(width << m) {
            let (tab, insts, ni) = (SharedRows(b.vals.as_mut_ptr()), &b.insts, b.insts.len());
            eq_pass_tail(&rests, 2, 1 << (m - 1), &mut [], 0, pt, |j0, _, out| {
                let tab = tab;
                let len = 2 * width * (out.len() / (2 * ni));
                // SAFETY: the pairs of this call own positions 2 j0 .. of the table, which holds
                // 2^m positions.
                unsafe {
                    streamed(tab.0.add(2 * j0 * width), len, |rows| {
                        let t0 = prof::t();
                        fill(2 * j0, rows);
                        prof::add(&prof::FILL, t0);
                        let t0 = prof::t();
                        pair_values(insts, rows, width, out);
                        prof::add(&prof::PAIR, t0);
                    })
                }
            })
        } else {
            let insts = &b.insts;
            eq_pass_tail(&rests, 2, 1 << (m - 1), &mut b.vals, 2 * width, pt, |j0, dst, out| {
                fill(2 * j0, dst);
                pair_values(insts, dst, width, out);
            })
        };
        b.hole = Hole::new(2 * skip.start..2 * skip.end);
        b.msg = Some(q.chunks_exact(2).map(|x| (x[0], x[1])).collect());
        b
    }

    /// `produce` without storing the tables at 2^m positions (m >= 2): the first round's messages
    /// come from `fill`, the round goes on the transcript (as `prove_rounds` sends it), and a
    /// second `fill` pass stores the tables already bound to its challenge (2^(m-1) positions)
    /// with the second round's messages. Fills twice but writes the tables once at half size and
    /// never reads them at full size: the cheaper trade where memory bandwidth bounds the passes
    /// and `fill` is lookups. Returns the batch (first round done) and the first challenge.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound<F, P>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tr: &mut P, grind: u32) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_bound_live(width, m, insts, round, bufs, fill, tr, grind, 0..0)
    }

    /// [`ProductBatch::produce_bound`], padding-aware: the positions `tail` are one constant row (a
    /// trace's halted padding), which `fill` gives there. Only the blocks of pairs holding another
    /// position are filled and stored; the skipped pairs add their messages times their eq mass.
    /// Same messages and challenges as the dense batch.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_live<F, P>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tr: &mut P, grind: u32, tail: std::ops::Range<usize>) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_bound_deep_live(width, m, insts, round, bufs, fill, tr, grind, tail, 1).map(|(b, rs)| (b, rs[0]))
    }

    /// [`ProductBatch::produce_bound_live`] with the tables stored after `depth` bound challenges (1 <= depth < m), at
    /// 2^(m - depth) positions: a 2^(depth - 1)-th of the memory, for `depth - 1` more `fill` passes. Round 1 as there;
    /// then each further round before the store takes its messages from `fill`'s rows folded on the fly by the
    /// challenges so far ([`ProductBatch::stream_pass`], nothing stored); the last pass stores the tables bound to every
    /// challenge with the next round's messages ([`ProductBatch::deep_bound_pass`]). Every message is the one the
    /// stored tables would give (field arithmetic is exact), so the proof bytes do not depend on `depth`. Returns the
    /// batch and the `depth` challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_deep_live<F, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        fill: F,
        tr: &mut P,
        grind: u32,
        tail: std::ops::Range<usize>,
        depth: usize,
    ) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_bound: tau length");
        assert!((1..m).contains(&depth), "produce_bound: depth {depth} with {m} variables");
        batch_trace("produce_bound", width, m, &insts);
        let (mut vals, spare) = bufs;
        let half = width << (m - depth);
        set_len(&mut vals, half);
        let row = tail_row(width, &tail, &fill);
        let mut b = ProductBatch { width, vals, cur: 0, len: half, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        let ni = b.insts.len();
        let tv = b.tail_values();
        // Round 1 from filled scratch rows.
        let (q, _) = {
            let (rests, insts): (Vec<&[K]>, _) = (b.insts.iter().map(|i| &i.tau[round + 1..]).collect(), &b.insts);
            eq_pass_tail(&rests, 2, 1 << (m - 1), &mut [], 0, b.pass_tail(tail_pairs(&tail, 2), &tv), |j0, _, out| {
                with_scratch(2 * width * (out.len() / (2 * ni)), |rows| {
                    let t0 = prof::t();
                    fill(2 * j0, rows);
                    prof::add(&prof::FILL, t0);
                    let t0 = prof::t();
                    pair_values(insts, rows, width, out);
                    prof::add(&prof::PAIR, t0);
                })
            })
        };
        b.msg = Some(q.chunks_exact(2).map(|x| (x[0], x[1])).collect());
        let rs = b.deep_rounds(m, depth, &fill, &tail, tr, grind)?;
        Ok((b, rs))
    }

    /// The rounds of a deep producer from round 1's messages (in `msg`) on: round 1 and the `depth - 1` streamed rounds
    /// on the transcript, then the storing pass with the next round's messages. Returns the `depth` challenges.
    fn deep_rounds<F, P>(&mut self, m: usize, depth: usize, fill: &F, tail: &std::ops::Range<usize>, tr: &mut P, grind: u32) -> crate::protocol::Result<Vec<K>>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        let mut rs = Vec::with_capacity(depth);
        loop {
            let polys = self.round_polys()?;
            let r = prove_round(tr, &self.combine(&polys), grind);
            self.bind(&polys, r);
            // The tables are not stored yet: the next pass folds every challenge itself.
            self.pending = None;
            rs.push(r);
            if rs.len() == depth {
                break;
            }
            self.msg = Some(self.stream_pass(m, &rs, fill, tail));
        }
        self.msg = Some(self.deep_bound_pass(m, &rs, fill, tail));
        Ok(rs)
    }

    /// `produce` then every round (`prove_rounds`): on x86-64 with m >= 2 through `produce_bound`,
    /// so the tables are never stored at full size (memory bandwidth bounds these passes there).
    /// Same proof bytes either way. Returns the batch (for `finals`) and the challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_produced<F, P>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tr: &mut P, grind: u32) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        if cfg!(target_arch = "x86_64") && m >= 2 {
            let (mut b, r) = Self::produce_bound(width, m, insts, round, bufs, fill, tr, grind)?;
            let mut rs = vec![r];
            rs.extend(b.prove_rounds(tr, grind)?);
            return Ok((b, rs));
        }
        let mut b = Self::produce(width, m, insts, round, bufs, fill);
        let rs = b.prove_rounds(tr, grind)?;
        Ok((b, rs))
    }

    /// `produce` with the first round's messages computed by the caller in the same pass:
    /// `fill(p0, rows, out)` fills the rows of positions p0 .. (two per pair) and writes `comps`
    /// values per pair and instance into `out` (pair-major); `finish` maps an instance's
    /// eq-weighted component sums to its (q(0), q_inf).
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with<F, G>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), comps: usize, fill: F, finish: G) -> Self
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
    {
        assert!(m >= 1 && insts.iter().all(|i| i.tau.len() == round + m), "produce_with: tau length");
        batch_trace("produce_with", width, m, &insts);
        let (mut vals, spare) = bufs;
        set_len(&mut vals, width << m);
        let mut b = ProductBatch { width, vals, cur: 0, len: width << m, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: Vec::new() };
        let rests: Vec<&[K]> = b.insts.iter().map(|i| &i.tau[round + 1..]).collect();
        let q = if streams(width << m) {
            let (tab, ni) = (SharedRows(b.vals.as_mut_ptr()), b.insts.len());
            eq_pass(&rests, comps, 1 << (m - 1), &mut [], 0, |j0, _, out| {
                let tab = tab;
                let len = 2 * width * (out.len() / (comps * ni));
                // SAFETY: as in `produce`.
                unsafe {
                    streamed(tab.0.add(2 * j0 * width), len, |rows| {
                        let t0 = prof::t();
                        fill(2 * j0, rows, out);
                        prof::add(&prof::FILL, t0);
                    })
                }
            })
        } else {
            eq_pass(&rests, comps, 1 << (m - 1), &mut b.vals, 2 * width, |j0, dst, out| fill(2 * j0, dst, out))
        };
        b.msg = Some(q.chunks_exact(comps).map(finish).collect());
        b
    }

    /// `produce_with` without storing the tables at 2^m positions (m >= 2), as `produce_bound` is
    /// `produce`'s: the first round's messages come from `fill` into scratch rows (with the
    /// caller's components and `finish`), the round goes on the transcript, and a second pass of
    /// `rows` (the same rows, without the components) stores the tables bound to its challenge
    /// at 2^(m-1) positions with the second round's messages. The tables take half the memory of
    /// `produce_with`'s. Returns the batch (first round done) and the first challenge.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with_bound<F, G, R, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        comps: usize,
        fill: F,
        finish: G,
        rows: R,
        tr: &mut P,
        grind: u32,
    ) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
        R: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_with_bound_live(width, m, insts, round, bufs, comps, fill, finish, rows, tr, grind, 0..0)
    }

    /// [`ProductBatch::produce_with_bound`], padding-aware as [`ProductBatch::produce_bound_live`]
    /// (the tail's components from `fill` at a pair of tail positions).
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with_bound_live<F, G, R, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        comps: usize,
        fill: F,
        finish: G,
        rows: R,
        tr: &mut P,
        grind: u32,
        tail: std::ops::Range<usize>,
    ) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
        R: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_with_bound_deep_live(width, m, insts, round, bufs, comps, fill, finish, rows, tr, grind, tail, 1).map(|(b, rs)| (b, rs[0]))
    }

    /// [`ProductBatch::produce_with_bound_live`] with the tables stored after `depth` bound challenges, as
    /// [`ProductBatch::produce_bound_deep_live`] is [`ProductBatch::produce_bound_live`]'s: round 1 from `fill`'s
    /// components, `depth - 1` streamed rounds from `rows`, the store at 2^(m - depth) positions. Same proof bytes for
    /// every depth. Returns the batch and the `depth` challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with_bound_deep_live<F, G, R, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        comps: usize,
        fill: F,
        finish: G,
        rows: R,
        tr: &mut P,
        grind: u32,
        tail: std::ops::Range<usize>,
        depth: usize,
    ) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
        R: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_with_bound: tau length");
        assert!((1..m).contains(&depth), "produce_with_bound: depth {depth} with {m} variables");
        batch_trace("produce_with_bound", width, m, &insts);
        let (mut vals, spare) = bufs;
        let half = width << (m - depth);
        set_len(&mut vals, half);
        let row = tail_row(width, &tail, &rows);
        let mut b = ProductBatch { width, vals, cur: 0, len: half, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        let ni = b.insts.len();
        // The tail pair's components (both positions the tail row).
        let tc: Vec<K> = if b.tail.is_empty() {
            Vec::new()
        } else {
            let (mut scratch, mut out) = (vec![0u128; 2 * width], vec![fz(); comps * ni]);
            fill(tail.start.next_multiple_of(2), &mut scratch, &mut out);
            out
        };
        // Round 1 from filled scratch rows.
        let (q, _) = {
            let rests: Vec<&[K]> = b.insts.iter().map(|i| &i.tau[round + 1..]).collect();
            eq_pass_tail(&rests, comps, 1 << (m - 1), &mut [], 0, b.pass_tail(tail_pairs(&tail, 2), &tc), |j0, _, out| {
                with_scratch(2 * width * (out.len() / (comps * ni)), |scratch| {
                    let t0 = prof::t();
                    fill(2 * j0, scratch, out);
                    prof::add(&prof::FILL, t0);
                })
            })
        };
        b.msg = Some(q.chunks_exact(comps).map(finish).collect());
        let rs = b.deep_rounds(m, depth, &rows, &tail, tr, grind)?;
        Ok((b, rs))
    }

    /// The tables of a bound producer stored after challenges drawn elsewhere: the first `round` coordinates of every
    /// tau are bound in `fill`'s rows, and `rs` (1 <= j < m) more were drawn by the caller, whose rounds (from a
    /// small-value grid, for example) left every instance's claim and eq prefix at `insts`. One storing pass
    /// ([`ProductBatch::deep_bound_pass`]) writes the tables at 2^(m - j) positions bound to `rs`, with the next round's
    /// messages: the batch is where [`ProductBatch::produce_bound_deep_live`] at depth j would be after its rounds.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_after<F>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        fill: F,
        rs: &[K],
        tail: std::ops::Range<usize>,
    ) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let depth = rs.len();
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_bound_after: tau length");
        assert!((1..m).contains(&depth), "produce_bound_after: {depth} challenges with {m} variables");
        batch_trace("produce_bound_after", width, m, &insts);
        let (mut vals, spare) = bufs;
        let len = width << (m - depth);
        set_len(&mut vals, len);
        let row = tail_row(width, &tail, &fill);
        let mut b = ProductBatch { width, vals, cur: 0, len, spare, insts, round: round + depth, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        b.msg = Some(b.deep_bound_pass(m, rs, &fill, &tail));
        b
    }

    /// Per instance (q(0), q_inf) of a pair of tail positions (empty without a tail).
    fn tail_values(&self) -> Vec<K> {
        if self.tail.is_empty() {
            return Vec::new();
        }
        let mut out = vec![fz(); 2 * self.insts.len()];
        let pair: Vec<u128> = self.tail.iter().chain(&self.tail).copied().collect();
        pair_values(&self.insts, &pair, self.width, &mut out);
        out
    }

    /// The pass tail on pairs `pairs` with values `vals` (`None` without a tail).
    fn pass_tail<'a>(&self, pairs: std::ops::Range<usize>, vals: &'a [K]) -> Option<PassTail<'a>> {
        (!self.tail.is_empty()).then_some(PassTail { pairs, vals })
    }

    /// Store the tail in the positions of the hole outside `keep`, which a pass is about to read;
    /// the hole becomes its part inside `keep`.
    fn shrink_hole(&mut self, keep: std::ops::Range<usize>) {
        let w = self.width;
        for range in self.hole.keep(keep) {
            for row in self.vals[self.cur + range.start * w..self.cur + range.end * w].chunks_exact_mut(w) {
                row.copy_from_slice(&self.tail);
            }
        }
    }

    /// The storing pass of the bound producers (`produce_bound*`, `produce_with_bound*`), after `rs` (j >= 1) bound
    /// challenges: the tables at 2^(m-j) positions bound to every one of them, from `fill`'s rows at 2^m positions (each
    /// pair of the stored tables from 2^(j+1) filled positions, filled into scratch, folded j times, stored), with the
    /// next round's messages. j = 1 is `produce_bound`'s second pass.
    fn deep_bound_pass<F>(&mut self, m: usize, rs: &[K], fill: &F, tail: &std::ops::Range<usize>) -> Vec<(K, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let (width, half, ni) = (self.width, self.len, self.insts.len());
        let per = 2usize << rs.len();
        debug_assert_eq!(half, width << (m - rs.len()));
        // Pairs j of the bound tables from positions per j .. per (j + 1) of the filled ones; with a tail, the pairs
        // whose positions are all tail positions are tail pairs (the bound tail is the tail row).
        let tv = self.tail_values();
        let tail = self.pass_tail(tail_pairs(tail, per), &tv);
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let insts = &self.insts;
        let (q, read) = if streams(half) {
            let tab = SharedRows(self.vals.as_mut_ptr());
            eq_pass_tail(&rests, 2, 1 << (m - 1 - rs.len()), &mut [], 0, tail, |j0, _, out| {
                let tab = tab;
                let cnt = out.len() / (2 * ni);
                let filled_len = per * cnt * width;
                with_scratch(filled_len + filled_len / 2 + 2 * cnt * width, |s| {
                    let (filled, rest) = s.split_at_mut(filled_len);
                    let (tmp, bound) = rest.split_at_mut(filled_len / 2);
                    fill(per * j0, filled);
                    fold_chain(filled, tmp, bound, width, rs);
                    pair_values(insts, bound, width, out);
                    // SAFETY: the pairs of this call own positions 2 j0 .. 2 (j0 + cnt) of the
                    // bound tables (2^(m-j) positions).
                    unsafe {
                        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                        {
                            crate::simd::stream_copy(tab.0.add(2 * j0 * width), bound.as_ptr(), bound.len());
                            crate::simd::stream_fence();
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                        std::ptr::copy_nonoverlapping(bound.as_ptr(), tab.0.add(2 * j0 * width), bound.len());
                    }
                })
            })
        } else {
            eq_pass_tail(&rests, 2, 1 << (m - 1 - rs.len()), &mut self.vals[..half], 2 * width, tail, |j0, d, out| {
                let filled_len = per / 2 * d.len();
                with_scratch(filled_len + filled_len / 2, |s| {
                    let (filled, tmp) = s.split_at_mut(filled_len);
                    fill(per * j0, filled);
                    fold_chain(filled, tmp, d, width, rs);
                });
                pair_values(insts, d, width, out);
            })
        };
        self.hole = Hole::new(2 * read.start..2 * read.end);
        q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
    }

    /// A streamed round of the deep producers after `rs` (j >= 1) bound challenges: the round's messages from
    /// `fill`'s rows at 2^m positions folded by every challenge (2^(j+1) filled positions per pair), nothing stored.
    fn stream_pass<F>(&self, m: usize, rs: &[K], fill: &F, tail: &std::ops::Range<usize>) -> Vec<(K, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let (width, ni) = (self.width, self.insts.len());
        let per = 2usize << rs.len();
        let tv = self.tail_values();
        let tail = self.pass_tail(tail_pairs(tail, per), &tv);
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let insts = &self.insts;
        let (q, _) = eq_pass_tail(&rests, 2, 1 << (m - 1 - rs.len()), &mut [], 0, tail, |j0, _, out| {
            let cnt = out.len() / (2 * ni);
            let filled_len = per * cnt * width;
            with_scratch(filled_len + filled_len / 2 + 2 * cnt * width, |s| {
                let (filled, rest) = s.split_at_mut(filled_len);
                let (tmp, bound) = rest.split_at_mut(filled_len / 2);
                let t0 = prof::t();
                fill(per * j0, filled);
                prof::add(&prof::FILL, t0);
                fold_chain(filled, tmp, bound, width, rs);
                pair_values(insts, bound, width, out);
            })
        });
        q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
    }

    /// Remaining variables (log2 of the table positions after folding the pending challenge).
    pub fn vars(&self) -> usize {
        let p = (self.len / self.width).trailing_zeros() as usize;
        p - self.pending.is_some() as usize
    }

    /// Per instance (q(0), q_inf) of the current round.
    fn messages(&mut self) -> Vec<(K, K)> {
        if let Some(m) = self.msg.take() {
            return m;
        }
        let w = self.width;
        let m = self.vars();
        let pairs = 1usize << (m - 1);
        // Padding-aware: the pairs whose positions all lie in the hole are tail pairs, and the
        // positions a pass reads are stored first (the tail row outside the pairs it skips).
        let per = if self.pending.is_some() { 4 } else { 2 };
        let tp = tail_pairs(&self.hole.range(), per);
        let tv = self.tail_values();
        if !self.tail.is_empty() {
            let skip = skipped_pairs(pairs, &tp);
            self.shrink_hole(per * skip.start..per * skip.end);
        }
        let tail = self.pass_tail(tp, &tv);
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let insts = &self.insts;
        let ni = insts.len();
        let (q, read) = match self.pending.take() {
            Some(r) if self.cur != 0 || self.len + (w << m) <= self.vals.len() => {
                // The tables fill part of the buffer: fold into the other part (from the low
                // part to right after it, from a high part to the start of the buffer).
                let (src_at, dst_at) = if self.cur == 0 { (0, self.len) } else { (self.cur, 0) };
                let (low, high) = self.vals.split_at_mut(src_at.max(dst_at));
                let (src, dst) = if self.cur == 0 { (&low[..self.len], &mut high[..w << m]) } else { (&high[..self.len], &mut low[..w << m]) };
                let q = if streams(w << m) {
                    let tab = SharedRows(dst.as_mut_ptr());
                    eq_pass_tail(&rests, 2, pairs, &mut [], 0, tail, |j0, _, out| {
                        let tab = tab;
                        // SAFETY: the pairs of this call own positions 2 j0 .. of the table.
                        unsafe {
                            streamed(tab.0.add(2 * j0 * w), 2 * w * (out.len() / (2 * ni)), |d| {
                                let t0 = prof::t();
                                fold_rows(src, d, 2 * j0, w, r);
                                prof::add(&prof::FOLD, t0);
                                let t0 = prof::t();
                                pair_values(insts, d, w, out);
                                prof::add(&prof::PAIR, t0);
                            })
                        }
                    })
                } else {
                    eq_pass_tail(&rests, 2, pairs, dst, 2 * w, tail, |j0, d, out| {
                        let t0 = prof::t();
                        fold_rows(src, d, 2 * j0, w, r);
                        prof::add(&prof::FOLD, t0);
                        let t0 = prof::t();
                        pair_values(insts, d, w, out);
                        prof::add(&prof::PAIR, t0);
                    })
                };
                (self.cur, self.len) = (dst_at, w << m);
                (q.0, Some(q.1))
            }
            Some(r) => {
                // The tables fill the buffer (the first fold): fold in place. The pairs j0 ..
                // j0 + cnt of a fill write positions 2 j0 .. 2 (j0 + cnt) from positions 4 j0 ..
                // 4 (j0 + cnt), so the block of pairs h writes where block h/2 read, and
                // `eq_pass_waves` runs block h after block h/2; within a fill the positions go
                // up, behind the reads.
                assert!(self.cur == 0 && self.len == 2 * (w << m));
                let base = SharedRows(self.vals.as_mut_ptr());
                let stream = streams(self.len);
                let q = eq_pass_waves_tail(&rests, 2, pairs, tail, |j0, out| {
                    let cnt = out.len() / (2 * ni);
                    let base = base;
                    if stream {
                        // Folded into scratch, then written: every read of the call precedes its
                        // writes.
                        // SAFETY: as above; the call reads positions 4 j0 .. 4 (j0 + cnt), which
                        // no concurrent call writes, and writes 2 j0 .. 2 (j0 + cnt).
                        unsafe {
                            let src = std::slice::from_raw_parts(base.0.add(4 * j0 * w), 4 * cnt * w);
                            streamed(base.0.add(2 * j0 * w), 2 * cnt * w, |d| {
                                let t0 = prof::t();
                                fold_rows(src, d, 0, w, r);
                                prof::add(&prof::FOLD, t0);
                                let t0 = prof::t();
                                pair_values(insts, d, w, out);
                                prof::add(&prof::PAIR, t0);
                            })
                        }
                        return;
                    }
                    // SAFETY: as above; the buffer holds 2^(m+1) positions and outlives the pass.
                    let d = unsafe {
                        fold_rows_in_place(base.0, 2 * j0..2 * (j0 + cnt), w, r);
                        std::slice::from_raw_parts(base.0.add(2 * j0 * w), 2 * cnt * w)
                    };
                    pair_values(insts, d, w, out);
                });
                self.len = w << m;
                (q.0, Some(q.1))
            }
            None => {
                let src = &self.vals[self.cur..self.cur + self.len];
                let (q, _) = eq_pass_tail(&rests, 2, pairs, &mut [], 0, tail, |j0, _, out| {
                    let cnt = out.len() / (2 * ni);
                    pair_values(insts, &src[2 * j0 * w..2 * (j0 + cnt) * w], w, out);
                });
                (q, None)
            }
        };
        // A fold pass stores the bound positions of the pairs it read.
        if let Some(skip) = read {
            self.hole = Hole::new(2 * skip.start..2 * skip.end);
        }
        q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
    }

    /// Every instance's round polynomial s_i(X) = pi_i eq(tau_i, X) q_i(X) (degree 3).
    pub fn round_polys(&mut self) -> crate::protocol::Result<Vec<Vec<K>>> {
        let msgs = self.messages();
        self.insts
            .iter()
            .zip(msgs)
            .map(|(inst, (q0, qi))| {
                let hi: &[K] = if self.degree == 3 { &[qi] } else { &[] };
                crate::protocol::gruen_coeffs(inst.claim, inst.pi, inst.tau[self.round], q0, hi)
            })
            .collect()
    }

    /// sum_i coef_i s_i.
    pub fn combine(&self, polys: &[Vec<K>]) -> Vec<K> {
        let mut total = vec![fz(); self.degree + 1];
        for (inst, s) in self.insts.iter().zip(polys) {
            for (t, &c) in total.iter_mut().zip(s) {
                *t += inst.coef * c;
            }
        }
        total
    }

    /// Bind the current variable to `ch` (the fold happens in the next pass).
    pub fn bind(&mut self, polys: &[Vec<K>], ch: K) {
        for (inst, s) in self.insts.iter_mut().zip(polys) {
            inst.claim = crate::protocol::poly_eval(s, ch);
            inst.pi *= crate::protocol::eq1(inst.tau[self.round], ch);
        }
        self.round += 1;
        self.pending = Some(ch);
    }

    /// Prove every remaining round on the transcript (batched messages), returning the challenges.
    pub fn prove_rounds<P: ProverTr + ?Sized>(&mut self, tr: &mut P, grind: u32) -> crate::protocol::Result<Vec<K>> {
        prof::dump("produce");
        let mut out = Vec::new();
        while self.vars() > 0 {
            let polys = self.round_polys()?;
            let ch = prove_round(tr, &self.combine(&polys), grind);
            self.bind(&polys, ch);
            out.push(ch);
        }
        prof::dump("rounds");
        Ok(out)
    }

    /// The tables' values at the bound point (all variables bound).
    pub fn finals(&mut self) -> Vec<K> {
        let w = self.width;
        self.shrink_hole(0..0);
        if let Some(r) = self.pending.take() {
            assert_eq!(self.len, 2 * w, "finals before the last round");
            // SAFETY: the two positions at `cur` lie inside the buffer, which `self` holds mutably.
            unsafe { fold_rows_in_place(self.vals.as_mut_ptr().add(self.cur), 0..1, w, r) };
            self.len = w;
        }
        assert_eq!(self.len, w, "finals before the last round");
        self.vals[self.cur..self.cur + w].iter().map(|&x| K::from_raw(x)).collect()
    }

    /// Release the table buffers for reuse.
    pub fn into_buffers(mut self) -> (Vec<u128>, Vec<u128>) {
        (std::mem::take(&mut self.vals), std::mem::take(&mut self.spare))
    }
}

impl Drop for ProductBatch {
    fn drop(&mut self) {
        crate::pool::give(std::mem::take(&mut self.vals));
        crate::pool::give(std::mem::take(&mut self.spare));
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::protocol::{eq1, jt, mle, poly_eval, verify_rounds, TestRng};

    /// The row folds (out of place and in place) and the per-pair instance values against `K`
    /// arithmetic, for widths with and without a tail of fewer than four values and pair counts
    /// with and without a tail of fewer than four pairs.
    #[test]
    fn row_folds_and_pair_values_match_field_arithmetic() {
        let mut rng = TestRng(0x5c3);
        for width in [1usize, 2, 3, 4, 5, 6, 8, 10] {
            for rows in [1usize, 2, 3, 4, 5, 8, 13] {
                let src: Vec<u128> = rng.ks(2 * rows * width + 2 * width).iter().map(|x| x.to_raw()).collect();
                let r = rng.k();
                let want: Vec<u128> = (0..rows * width)
                    .map(|i| {
                        let (p, c) = (i / width, i % width);
                        let (x0, x1) = (K::from_raw(src[2 * width * (p + 1) + c]), K::from_raw(src[2 * width * (p + 1) + width + c]));
                        (x0 + r * (x0 + x1)).to_raw()
                    })
                    .collect();
                let mut dst = vec![0u128; rows * width];
                fold_rows(&src, &mut dst, 1, width, r);
                assert_eq!(dst, want, "fold_rows width {width} rows {rows}");
                // In place from position 0: position p of the first `rows`.
                let mut buf = src.clone();
                // SAFETY: buf holds 2 rows + 2 positions of `width` values.
                unsafe { fold_rows_in_place(buf.as_mut_ptr(), 0..rows, width, r) };
                for i in 0..rows * width {
                    let (p, c) = (i / width, i % width);
                    let (x0, x1) = (K::from_raw(src[2 * width * p + c]), K::from_raw(src[2 * width * p + width + c]));
                    assert_eq!(buf[i], (x0 + r * (x0 + x1)).to_raw(), "in place width {width} rows {rows} at {i}");
                }
                // Pair values: two instances with products, a repeated table and a linear term.
                let insts: Vec<ProductInst> = [(vec![(0usize, width - 1)], vec![]), (vec![(width / 2, width / 2), (0, width - 1)], vec![width - 1, 0])]
                    .into_iter()
                    .map(|(prods, lin)| ProductInst { tau: vec![], coef: K::from_raw(1), claim: K::from_raw(0), pi: K::from_raw(1), prods, lin })
                    .collect();
                let pairs = rows;
                let rows_raw = &src[..2 * pairs * width];
                let mut out = vec![K::from_raw(0); 2 * insts.len() * pairs];
                pair_values(&insts, rows_raw, width, &mut out);
                for k in 0..pairs {
                    let v = |side: usize, c: usize| K::from_raw(rows_raw[2 * width * k + side * width + c]);
                    for (i, inst) in insts.iter().enumerate() {
                        let q0 = inst.prods.iter().fold(K::from_raw(0), |a, &(x, y)| a + v(0, x) * v(0, y)) + inst.lin.iter().fold(K::from_raw(0), |a, &c| a + v(0, c));
                        let qi = inst.prods.iter().fold(K::from_raw(0), |a, &(x, y)| a + (v(0, x) + v(1, x)) * (v(0, y) + v(1, y)));
                        assert_eq!((out[(k * 2 + i) * 2], out[(k * 2 + i) * 2 + 1]), (q0, qi), "pair_values width {width} pair {k} inst {i}");
                    }
                }
            }
        }
    }

    /// `fold_in_place` (in place below 2^13 entries, streamed above) against field arithmetic.
    #[test]
    fn fold_in_place_matches_field_arithmetic() {
        let mut rng = TestRng(0x5c4);
        for len in [2usize, 4, 6, 8, 10, 14, 64, 8190, 8192, 8194, 1 << 14] {
            let v = rng.ks(len);
            let r = rng.k();
            let mut w = v.clone();
            fold_in_place(&mut w, r);
            let want: Vec<K> = (0..len / 2).map(|j| v[2 * j] + r * (v[2 * j] + v[2 * j + 1])).collect();
            assert_eq!(w, want, "len {len}");
        }
    }

    #[test]
    fn produce_with_bound_matches_produce_with() {
        // The caller's first-round components are the instances' own pair values (comps = 2, finish
        // the identity), so `produce_with` and `produce_with_bound` must give `produce`'s rounds.
        let mut rng = TestRng(85);
        for m in [2usize, 3, 5, 9] {
            let width = 3;
            let t: Vec<Vec<K>> = (0..width).map(|_| rng.ks(1 << m)).collect();
            let taus: Vec<Vec<K>> = (0..2).map(|_| rng.ks(m)).collect();
            let insts: Vec<ProductInst> = [(vec![(0usize, 1usize)], vec![2usize]), (vec![(1, 2), (0, 0)], vec![])]
                .into_iter()
                .zip(&taus)
                .map(|((prods, lin), tau)| ProductInst { tau: tau.clone(), coef: rng.k(), claim: rng.k(), pi: K::from_raw(1), prods, lin })
                .collect();
            let (tt, ii) = (&t, insts.clone());
            let rows = |p0: usize, rows: &mut [u128]| {
                for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                    for (c, o) in row.iter_mut().enumerate() {
                        *o = tt[c][p0 + k].to_raw();
                    }
                }
            };
            let fill = |p0: usize, r: &mut [u128], out: &mut [K]| {
                rows(p0, r);
                pair_values(&ii, r, width, out);
            };
            let finish = |q: &[K]| (q[0], q[1]);
            let mut pa = jt::prover(b"with-bound");
            let mut a = ProductBatch::produce(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows);
            let pt_a = a.prove_rounds(&mut pa, 1).unwrap();
            let mut pb = jt::prover(b"with-bound");
            let mut b = ProductBatch::produce_with(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), 2, fill, finish);
            let pt_b = b.prove_rounds(&mut pb, 1).unwrap();
            let mut pc = jt::prover(b"with-bound");
            let (mut c, r) = ProductBatch::produce_with_bound(width, m, insts, 0, (Vec::new(), Vec::new()), 2, fill, finish, rows, &mut pc, 1).unwrap();
            let mut pt_c = vec![r];
            pt_c.extend(c.prove_rounds(&mut pc, 1).unwrap());
            assert_eq!((&pt_b, b.finals()), (&pt_a, a.finals()), "produce_with m {m}");
            assert_eq!((&pt_c, c.finals()), (&pt_a, a.finals()), "produce_with_bound m {m}");
            assert_eq!((pb.narg(), pc.narg()), (pa.narg(), pa.narg()), "m {m}");
        }
    }

    /// The padding-aware batches (`produce_bound_live`, `produce_with_bound_live`: positions of a
    /// tail range one constant row, never stored) give the proof bytes, point and finals of the
    /// dense `produce`, for tails from the second position to the last pair, with and without live
    /// positions after them, streamed tables or not.
    #[test]
    fn live_batches_match_dense() {
        let mut rng = TestRng(86);
        for m in [2usize, 3, 5, 8, 11, 13] {
            let width = 3;
            let tail: Vec<K> = rng.ks(width);
            let n = 1usize << m;
            for (live, after) in [(1usize, 0usize), (2, 0), (3, 1), (n / 3, 0), (n / 3, 64), (n / 2 + 1, 2), (n - 2, 0), (n / 4, n / 4), (n, 0)] {
                let live = live.clamp(1, n);
                let end = n.saturating_sub(after).max(live);
                let t: Vec<Vec<K>> = (0..width).map(|c| (0..n).map(|p| if p < live || p >= end { rng.k() } else { tail[c] }).collect()).collect();
                let taus: Vec<Vec<K>> = (0..2).map(|_| rng.ks(m)).collect();
                let insts: Vec<ProductInst> = [(vec![(0usize, 1usize)], vec![2usize]), (vec![(1, 2), (0, 0)], vec![])]
                    .into_iter()
                    .zip(&taus)
                    .map(|((prods, lin), tau)| ProductInst { tau: tau.clone(), coef: rng.k(), claim: rng.k(), pi: K::from_raw(1), prods, lin })
                    .collect();
                let (tt, ii) = (&t, insts.clone());
                let rows = |p0: usize, rows: &mut [u128]| {
                    for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                        for (c, o) in row.iter_mut().enumerate() {
                            *o = tt[c][p0 + k].to_raw();
                        }
                    }
                };
                let fill = |p0: usize, r: &mut [u128], out: &mut [K]| {
                    rows(p0, r);
                    pair_values(&ii, r, width, out);
                };
                let finish = |q: &[K]| (q[0], q[1]);
                let mut pa = jt::prover(b"live");
                let mut a = ProductBatch::produce(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows);
                let pt_a = a.prove_rounds(&mut pa, 1).unwrap();
                let fin_a = a.finals();
                let mut pb = jt::prover(b"live");
                let (mut b, r) = ProductBatch::produce_bound_live(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows, &mut pb, 1, live..end).unwrap();
                let mut pt_b = vec![r];
                pt_b.extend(b.prove_rounds(&mut pb, 1).unwrap());
                assert_eq!((&pt_b, b.finals()), (&pt_a, fin_a.clone()), "produce_bound_live m {m} tail {live}..{end}");
                assert!(pb.narg() == pa.narg(), "produce_bound_live m {m} tail {live}..{end}: bytes");
                let mut pd = jt::prover(b"live");
                let mut d = ProductBatch::produce_live(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows, live..end);
                let pt_d = d.prove_rounds(&mut pd, 1).unwrap();
                assert_eq!((&pt_d, d.finals()), (&pt_a, fin_a.clone()), "produce_live m {m} tail {live}..{end}");
                assert!(pd.narg() == pa.narg(), "produce_live m {m} tail {live}..{end}: bytes");
                let mut pc = jt::prover(b"live");
                let (mut c, r) = ProductBatch::produce_with_bound_live(width, m, insts, 0, (Vec::new(), Vec::new()), 2, fill, finish, rows, &mut pc, 1, live..end).unwrap();
                let mut pt_c = vec![r];
                pt_c.extend(c.prove_rounds(&mut pc, 1).unwrap());
                assert_eq!((&pt_c, c.finals()), (&pt_a, fin_a), "produce_with_bound_live m {m} tail {live}..{end}");
                assert!(pc.narg() == pa.narg(), "produce_with_bound_live m {m} tail {live}..{end}: bytes");
            }
        }
    }

    /// The deep producers (G5 lane M1: `produce_bound_deep_live`, `produce_with_bound_deep_live`, tables stored after
    /// `depth` bound challenges, the rounds before the store streamed from `rows`) give the dense `produce`'s proof bytes,
    /// point and finals at every depth 1 .. min(4, m - 1), with and without a constant tail (whole streamed pairs, partial
    /// pairs, a tail to the end), streamed tables or not.
    #[test]
    fn deep_live_batches_match_dense() {
        let mut rng = TestRng(0x6d31);
        for m in [3usize, 4, 6, 9, 12] {
            let width = 4;
            let tail: Vec<K> = rng.ks(width);
            let n = 1usize << m;
            for (live, after) in [(n, 0usize), (1, 0), (3, 1), (n / 3, 0), (n / 2 + 1, 2), (n / 4, n / 4), (n - 5, 0)] {
                let live = live.clamp(1, n);
                let end = n.saturating_sub(after).max(live);
                let t: Vec<Vec<K>> = (0..width).map(|c| (0..n).map(|p| if p < live || p >= end { rng.k() } else { tail[c] }).collect()).collect();
                let taus: Vec<Vec<K>> = (0..3).map(|_| rng.ks(m)).collect();
                let insts: Vec<ProductInst> = [(vec![(0usize, 1usize)], vec![2usize]), (vec![(1, 2), (0, 3)], vec![]), (vec![], vec![3usize])]
                    .into_iter()
                    .zip(&taus)
                    .map(|((prods, lin), tau)| ProductInst { tau: tau.clone(), coef: rng.k(), claim: rng.k(), pi: K::from_raw(1), prods, lin })
                    .collect();
                let (tt, ii) = (&t, insts.clone());
                let rows = |p0: usize, rows: &mut [u128]| {
                    for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                        for (c, o) in row.iter_mut().enumerate() {
                            *o = tt[c][p0 + k].to_raw();
                        }
                    }
                };
                let fill = |p0: usize, r: &mut [u128], out: &mut [K]| {
                    rows(p0, r);
                    pair_values(&ii, r, width, out);
                };
                let finish = |q: &[K]| (q[0], q[1]);
                let mut pa = jt::prover(b"deep");
                let mut a = ProductBatch::produce(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows);
                let pt_a = a.prove_rounds(&mut pa, 1).unwrap();
                let fin_a = a.finals();
                for depth in 1..m.min(5) {
                    let what = format!("m {m} depth {depth} tail {live}..{end}");
                    let mut pb = jt::prover(b"deep");
                    let (mut b, mut pt_b) = ProductBatch::produce_bound_deep_live(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows, &mut pb, 1, live..end, depth).unwrap();
                    assert_eq!(pt_b.len(), depth, "{what}");
                    pt_b.extend(b.prove_rounds(&mut pb, 1).unwrap());
                    assert_eq!((&pt_b, b.finals()), (&pt_a, fin_a.clone()), "produce_bound_deep_live {what}");
                    assert!(pb.narg() == pa.narg(), "produce_bound_deep_live {what}: bytes");
                    let mut pc = jt::prover(b"deep");
                    let (mut c, mut pt_c) =
                        ProductBatch::produce_with_bound_deep_live(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), 2, fill, finish, rows, &mut pc, 1, live..end, depth).unwrap();
                    pt_c.extend(c.prove_rounds(&mut pc, 1).unwrap());
                    assert_eq!((&pt_c, c.finals()), (&pt_a, fin_a.clone()), "produce_with_bound_deep_live {what}");
                    assert!(pc.narg() == pa.narg(), "produce_with_bound_deep_live {what}: bytes");
                }
            }
        }
    }

    /// Review test: random tails, including the whole table, an empty tail, a
    /// single position and a tail at position 0, for random sizes and widths, against `produce`.
    #[test]
    fn review_w12_live_batches_fuzz() {
        let mut rng = TestRng(1212);
        let mut cases = 0;
        for trial in 0..400 {
            let m = 2 + (rng.next_u64() % 13) as usize;
            let n = 1usize << m;
            let width = 3 + (rng.next_u64() % 3) as usize;
            let tail: Vec<K> = rng.ks(width);
            let (live, end) = match trial % 8 {
                0 => (0, n),
                1 => (0, (rng.next_u64() as usize) % (n + 1)),
                2 => {
                    let a = (rng.next_u64() as usize) % n;
                    (a, a + 1)
                }
                3 => (n, n),
                _ => {
                    let a = (rng.next_u64() as usize) % (n + 1);
                    (a, a + (rng.next_u64() as usize) % (n - a + 1))
                }
            };
            let t: Vec<Vec<K>> = (0..width).map(|c| (0..n).map(|p| if p >= live && p < end { tail[c] } else { rng.k() }).collect()).collect();
            let taus: Vec<Vec<K>> = (0..2).map(|_| rng.ks(m)).collect();
            let insts: Vec<ProductInst> = [(vec![(0usize, 1usize)], vec![2usize]), (vec![(1, 2), (0, 0)], vec![])]
                .into_iter()
                .zip(&taus)
                .map(|((prods, lin), tau)| ProductInst { tau: tau.clone(), coef: rng.k(), claim: rng.k(), pi: K::from_raw(1), prods, lin })
                .collect();
            let (tt, ii) = (&t, insts.clone());
            let rows = |p0: usize, rows: &mut [u128]| {
                for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                    for (c, o) in row.iter_mut().enumerate() {
                        *o = tt[c][p0 + k].to_raw();
                    }
                }
            };
            let fill = |p0: usize, r: &mut [u128], out: &mut [K]| {
                rows(p0, r);
                pair_values(&ii, r, width, out);
            };
            let finish = |q: &[K]| (q[0], q[1]);
            let mut pa = jt::prover(b"w12");
            let mut a = ProductBatch::produce(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows);
            let pt_a = a.prove_rounds(&mut pa, 1).unwrap();
            let fin_a = a.finals();
            let mut pb = jt::prover(b"w12");
            let (mut b, r) = ProductBatch::produce_bound_live(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), rows, &mut pb, 1, live..end).unwrap();
            let mut pt_b = vec![r];
            pt_b.extend(b.prove_rounds(&mut pb, 1).unwrap());
            assert_eq!((&pt_b, b.finals()), (&pt_a, fin_a.clone()), "bound_live m {m} w {width} tail {live}..{end}");
            assert!(pb.narg() == pa.narg(), "bound_live m {m} tail {live}..{end}: bytes");
            let mut pc = jt::prover(b"w12");
            let (mut c, r) = ProductBatch::produce_with_bound_live(width, m, insts, 0, (Vec::new(), Vec::new()), 2, fill, finish, rows, &mut pc, 1, live..end).unwrap();
            let mut pt_c = vec![r];
            pt_c.extend(c.prove_rounds(&mut pc, 1).unwrap());
            assert_eq!((&pt_c, c.finals()), (&pt_a, fin_a), "with_bound_live m {m} w {width} tail {live}..{end}");
            assert!(pc.narg() == pa.narg(), "with_bound_live m {m} tail {live}..{end}: bytes");
            cases += 1;
        }
        eprintln!("review_w12_live_batches_fuzz: {cases} cases");
    }

    /// Review test: `eq_pass_tail` / `eq_pass_waves_tail` against `eq_pass` /
    /// `eq_pass_waves` on random tails: equal sums, the table written outside the skipped pairs,
    /// the skipped pairs whole blocks inside the tail.
    #[test]
    fn review_w12_eq_pass_tail_fuzz() {
        let mut rng = TestRng(1213);
        for trial in 0..300 {
            let m = (rng.next_u64() % 15) as usize;
            let pairs = 1usize << m;
            let (ni, comps) = (1 + (rng.next_u64() % 3) as usize, 1 + (rng.next_u64() % 4) as usize);
            let rests: Vec<Vec<K>> = (0..ni).map(|_| rng.ks(m)).collect();
            let rr: Vec<&[K]> = rests.iter().map(|r| &r[..]).collect();
            let (a, b) = match trial % 4 {
                0 => (0, pairs),
                1 => (pairs, pairs),
                _ => {
                    let a = (rng.next_u64() as usize) % (pairs + 1);
                    (a, a + (rng.next_u64() as usize) % (pairs - a + 1))
                }
            };
            let tv = rng.ks(ni * comps);
            let vals: Vec<Vec<K>> = (0..pairs).map(|j| if j >= a && j < b { tv.clone() } else { rng.ks(ni * comps) }).collect();
            let fill = |j0: usize, dst: &mut [u128], out: &mut [K]| {
                for (k, o) in out.chunks_exact_mut(ni * comps).enumerate() {
                    o.copy_from_slice(&vals[j0 + k]);
                }
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = (j0 + k) as u128 + 1;
                }
            };
            let (mut d1, mut d2) = (vec![0u128; pairs], vec![0u128; pairs]);
            let want = eq_pass(&rr, comps, pairs, &mut d1, 1, fill);
            let (got, skip) = eq_pass_tail(&rr, comps, pairs, &mut d2, 1, Some(PassTail { pairs: a..b, vals: &tv }), fill);
            assert_eq!(got, want, "eq_pass_tail m {m} tail {a}..{b}");
            assert!(skip.is_empty() || (skip.start >= a && skip.end <= b), "skipped {skip:?} inside {a}..{b}");
            for j in 0..pairs {
                assert_eq!(d2[j], if skip.contains(&j) { 0 } else { d1[j] }, "dst at {j}, skipped {skip:?}");
            }
            let fw = |j0: usize, out: &mut [K]| {
                for (k, o) in out.chunks_exact_mut(ni * comps).enumerate() {
                    o.copy_from_slice(&vals[j0 + k]);
                }
            };
            let want_w = eq_pass_waves(&rr, comps, pairs, fw);
            let (got_w, skip_w) = eq_pass_waves_tail(&rr, comps, pairs, Some(PassTail { pairs: a..b, vals: &tv }), fw);
            assert_eq!((got_w, &skip_w), (want_w, &skip), "eq_pass_waves_tail m {m} tail {a}..{b}");
            assert_eq!(want, eq_pass(&rr, comps, pairs, &mut [], 0, |j0, _, o| fw(j0, o)), "no table");
        }
    }

    /// `produce_bound` (no stored first-round tables) gives the proof bytes, point and finals of
    /// `produce` + `prove_rounds`, streamed (larger tables) or not.
    #[test]
    fn produce_bound_matches_produce() {
        let mut rng = TestRng(84);
        for m in [2usize, 3, 6, 11] {
            let width = 3;
            let t: Vec<Vec<K>> = (0..width).map(|_| rng.ks(1 << m)).collect();
            let taus: Vec<Vec<K>> = (0..2).map(|_| rng.ks(m)).collect();
            let insts: Vec<ProductInst> = [(vec![(0usize, 1usize)], vec![2usize]), (vec![(1, 2), (0, 0)], vec![])]
                .into_iter()
                .zip(&taus)
                .map(|((prods, lin), tau)| ProductInst { tau: tau.clone(), coef: rng.k(), claim: rng.k(), pi: K::from_raw(1), prods, lin })
                .collect();
            let tt = &t;
            let fill = |p0: usize, rows: &mut [u128]| {
                for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                    for (c, o) in row.iter_mut().enumerate() {
                        *o = tt[c][p0 + k].to_raw();
                    }
                }
            };
            let insts0 = insts.clone();
            let mut pa = jt::prover(b"bound");
            let mut a = ProductBatch::produce(width, m, insts.clone(), 0, (Vec::new(), Vec::new()), fill);
            let pt_a = a.prove_rounds(&mut pa, 1).unwrap();
            let mut pb = jt::prover(b"bound");
            let (mut b, r) = ProductBatch::produce_bound(width, m, insts, 0, (Vec::new(), Vec::new()), fill, &mut pb, 1).unwrap();
            let mut pt_b = vec![r];
            pt_b.extend(b.prove_rounds(&mut pb, 1).unwrap());
            assert_eq!(pt_a, pt_b, "m {m}");
            assert_eq!(a.finals(), b.finals(), "m {m}");
            assert_eq!(pa.narg(), pb.narg(), "m {m}");
            let mut pc = jt::prover(b"bound");
            let (mut c, pt_c) = ProductBatch::prove_produced(width, m, insts0, 0, (Vec::new(), Vec::new()), fill, &mut pc, 1).unwrap();
            assert_eq!((pt_c, c.finals()), (pt_a, a.finals()), "prove_produced m {m}");
            assert_eq!(pc.narg(), pa.narg(), "prove_produced m {m}");
        }
    }

    /// Two instances sharing a table, a product and a linear term; checked against the verifier
    /// and a dense oracle, with tables produced from position closures.
    #[test]
    fn product_batch_matches_oracle_and_verifier() {
        let mut rng = TestRng(83);
        for m in [1usize, 2, 3, 6, 11] {
            let t: Vec<Vec<K>> = (0..3).map(|_| rng.ks(1 << m)).collect();
            let taus: Vec<Vec<K>> = (0..2).map(|_| rng.ks(m)).collect();
            let coefs = [K::from_raw(1), rng.k()];
            let prods = [vec![(0usize, 1usize)], vec![(0, 2), (1, 2)]];
            let lin = [vec![2usize], vec![]];
            let value = |i: usize, u: usize| -> K {
                let v = prods[i].iter().fold(fz(), |a, &(x, y)| a + t[x][u] * t[y][u]);
                lin[i].iter().fold(v, |a, &c| a + t[c][u])
            };
            let claims: Vec<K> = (0..2)
                .map(|i| {
                    let e = crate::eq::eq_table(&taus[i]);
                    (0..1 << m).fold(fz(), |a, u| a + e[u] * value(i, u))
                })
                .collect();
            let insts: Vec<ProductInst> =
                (0..2).map(|i| ProductInst { tau: taus[i].clone(), coef: coefs[i], claim: claims[i], pi: K::from_raw(1), prods: prods[i].clone(), lin: lin[i].clone() }).collect();
            let tt = &t;
            let mut b = ProductBatch::produce(3, m, insts, 0, (Vec::new(), Vec::new()), |p0, rows| {
                for (k, row) in rows.chunks_exact_mut(3).enumerate() {
                    for (c, o) in row.iter_mut().enumerate() {
                        *o = tt[c][p0 + k].to_raw();
                    }
                }
            });
            let mut p = jt::prover(b"batch");
            let pt = b.prove_rounds(&mut p, 1).unwrap();
            let fin = b.finals();
            for c in 0..3 {
                assert_eq!(fin[c], mle(&t[c], &pt));
            }
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"batch", &narg);
            let total = claims[0] * coefs[0] + claims[1] * coefs[1];
            let (vp, vfin) = verify_rounds(&mut v, total, m, 3, 1).unwrap();
            assert_eq!(vp, pt);
            let fv = |i: usize| prods[i].iter().fold(fz(), |a, &(x, y)| a + fin[x] * fin[y]) + lin[i].iter().fold(fz(), |a, &c| a + fin[c]);
            let expect = (0..2).fold(fz(), |a, i| a + coefs[i] * crate::eq::eq_eval(&taus[i], &pt) * fv(i));
            assert_eq!(vfin, expect);
            for (i, inst) in b.insts.iter().enumerate() {
                let pi = taus[i].iter().zip(&pt).fold(K::from_raw(1), |a, (&x, &y)| a * eq1(x, y));
                assert_eq!(inst.pi, pi);
                assert_eq!(inst.claim, pi * fv(i));
            }
            let _ = poly_eval;
        }
    }
}
