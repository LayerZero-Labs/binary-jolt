//! Dense product round messages and in-place multilinear binding.

use crate::protocol::{eq1, gruen_coeffs, poly_eval, prove_round, zero, ProverTr, Result, K};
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

/// The running claim of one eq-weighted sumcheck sum_x eq(tau, x) f(x) in Gruen form: after binding variables to
/// r_<k, claim = sum over the rest, of which pi = eq(tau_<k, r_<k) is the bound eq prefix.
#[derive(Clone, Copy, Debug)]
pub struct GruenClaim {
    pub claim: K,
    pub pi: K,
}

impl GruenClaim {
    /// Send s(X) = pi eq(tau_k, X) q(X), with q(0) = `q0` and higher coefficients `q_hi` (q_inf for degree 3), and
    /// bind the variable to the challenge, which it returns.
    pub fn round<P: ProverTr + ?Sized>(&mut self, tr: &mut P, tau_k: K, q0: K, q_hi: &[K], grind: u32) -> Result<K> {
        let s = gruen_coeffs(self.claim, self.pi, tau_k, q0, q_hi)?;
        let r = prove_round(tr, &s, grind);
        self.claim = poly_eval(&s, r);
        self.pi *= eq1(tau_k, r);
        Ok(r)
    }
}
