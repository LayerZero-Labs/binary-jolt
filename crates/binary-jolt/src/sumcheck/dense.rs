//! Dense product round messages and in-place multilinear binding.

use crate::eq::eq_table_par;
use crate::protocol::{prove_round, zero, ProverTr, K};
use rayon::prelude::*;

/// Bind the low variable of a dense table to r: v'[j] = v[2j] + r (v[2j] + v[2j+1]).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
pub fn fold_in_place(v: &mut Vec<K>, r: K) {
    let half = v.len() / 2;
    if half <= 1 << 12 {
        for j in 0..half {
            v[j] = v[2 * j] + r * (v[2 * j] + v[2 * j + 1]);
        }
        v.truncate(half);
        return;
    }
    let m = crate::simd::Mul::new(r);
    let out = crate::pool::collect(half, |j| m.fold_at(v, 2 * j).get());
    crate::pool::give(std::mem::replace(v, out));
}

/// Bind the low variable of a dense table to r: v'[j] = v[2j] + r (v[2j] + v[2j+1]).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub fn fold_in_place(v: &mut Vec<K>, r: K) {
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
pub(crate) fn folded(v: &[K], r: K) -> Vec<K> {
    const CHUNK: usize = 1 << 12;
    let half = v.len() / 2;
    let mut out: Vec<K> = crate::pool::storage(half);
    let nt = super::streams(half);
    out.spare_capacity_mut()[..half].par_chunks_mut(CHUNK).enumerate().for_each(|(c, o)| {
        // SAFETY: chunk c reads v[2 c CHUNK .. 2 (c CHUNK + o.len())] and writes its own slots;
        // F128 is a 16-byte u128 wrapper.
        unsafe { crate::simd::fold_pairs_raw(v.as_ptr().add(2 * c * CHUNK) as *const u128, o.as_mut_ptr() as *mut u128, o.len(), r, nt) }
    });
    // SAFETY: every slot below `half` was written above.
    unsafe { out.set_len(half) };
    out
}

/// (c0, c2) of sum_j a(2j..) b(2j..) for the low variable, from unfolded tables.
fn plain_msg(a: &[K], b: &[K]) -> (K, K) {
    let h = a.len() / 2;
    let (x0, x2) = (0..h)
        .into_par_iter()
        .with_min_len(1 << 12)
        .fold(
            || (zero(), zero()),
            |(x0, x2), j| {
                let (a0, a1, b0, b1) = (a[2 * j], a[2 * j + 1], b[2 * j], b[2 * j + 1]);
                (x0 + a0 * b0, x2 + (a0 + a1) * (b0 + b1))
            },
        )
        .reduce(|| (zero(), zero()), |(a, b), (c, d)| (a + c, b + d));
    (x0, x2)
}

/// Fold both tables by r (low variable) and return the next round's (c0, c2), in one pass.
fn fold_and_msg(a: &mut Vec<K>, b: &mut Vec<K>, r: K) -> (K, K) {
    let h = a.len() / 2;
    let mut na = crate::pool::take(h);
    let mut nb = crate::pool::take(h);
    let (x0, x2) = na
        .par_chunks_mut(2)
        .zip(nb.par_chunks_mut(2))
        .enumerate()
        .with_min_len(1 << 11)
        .fold(
            || (zero(), zero()),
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
        .reduce(|| (zero(), zero()), |(a, b), (c, d)| (a + c, b + d));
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
    let e_lo = eq_table_par(&rest[..split]);
    let e_hi = eq_table_par(&rest[split..]);
    let lo_len = e_lo.len();
    let (a, b) = e_hi
        .par_iter()
        .enumerate()
        .fold(
            || (zero(), zero()),
            |(a0, ai), (h, &eh)| {
                let (mut s0, mut si) = (zero(), zero());
                for (lo, &el) in e_lo.iter().enumerate() {
                    let j = h * lo_len + lo;
                    let (l0, l1, r0, r1) = (l[2 * j], l[2 * j + 1], r[2 * j], r[2 * j + 1]);
                    s0 += el * (l0 * r0);
                    si += el * ((l0 + l1) * (r0 + r1));
                }
                (a0 + eh * s0, ai + eh * si)
            },
        )
        .reduce(|| (zero(), zero()), |(a, b), (c, d)| (a + c, b + d));
    (a, b)
}

/// Fold by ch and compute the next (q0, q_inf) in one pass.
fn fold_and_eq_msg(l: &mut Vec<K>, r: &mut Vec<K>, ch: K, rest: &[K]) -> (K, K) {
    let h = l.len() / 2; // new length
    let mut nl = crate::pool::take(h);
    let mut nr = crate::pool::take(h);
    let split = rest.len() / 2;
    let e_lo = eq_table_par(&rest[..split]);
    let e_hi = eq_table_par(&rest[split..]);
    let lo_len = e_lo.len();
    // new pair j = (nl[2j], nl[2j+1]) from old l[4j..4j+4]; j = hi * lo_len + lo.
    let (a, b) = nl
        .par_chunks_mut(2 * lo_len)
        .zip(nr.par_chunks_mut(2 * lo_len))
        .zip(e_hi.par_iter())
        .enumerate()
        .fold(
            || (zero(), zero()),
            |(a0, ai), (hi, ((cl, cr), &eh))| {
                let (mut s0, mut si) = (zero(), zero());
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
        .reduce(|| (zero(), zero()), |(a, b), (c, d)| (a + c, b + d));
    crate::pool::give(std::mem::replace(l, nl));
    crate::pool::give(std::mem::replace(r, nr));
    (a, b)
}
