//! Dense product round messages and in-place multilinear binding.

use crate::protocol::{eq1, gruen_coeffs, poly_eval, prove_round, zero, ProverTr, Result, K};
use rayon::prelude::*;

/// Bind the low variable of a dense table to r: v'[j] = v[2j] + r (v[2j] + v[2j+1]).
#[cfg(not(zmm))]
pub fn fold_in_place(v: &mut Vec<K>, r: K) {
    let half = v.len() / 2;
    if half <= 1 << 12 {
        for j in 0..half {
            v[j] = v[2 * j] + r * (v[2 * j] + v[2 * j + 1]);
        }
        v.truncate(half);
        return;
    }
    let m = crate::field::simd::Mul::new(r);
    let out = crate::runtime::pool::collect(half, |j| m.fold_at(v, 2 * j).get());
    crate::runtime::pool::give(std::mem::replace(v, out));
}

/// Bind the low variable of a dense table to r: v'[j] = v[2j] + r (v[2j] + v[2j+1]).
#[cfg(zmm)]
pub fn fold_in_place(v: &mut Vec<K>, r: K) {
    let half = v.len() / 2;
    if half <= 1 << 12 {
        // In place, ascending: four outputs per ZMM product from the eight inputs at 2p, which
        // include every output position p .. p + 4 (read before being written).
        let p = v.as_mut_ptr() as *mut u128;
        // SAFETY: v holds 2 half entries; see above for the in-place order.
        unsafe { crate::field::simd::fold_pairs_raw(p, p, half, r, false) };
        v.truncate(half);
        return;
    }
    let out = folded(v, r);
    crate::runtime::pool::give(std::mem::replace(v, out));
}

/// [v[2j] + r (v[2j] + v[2j+1]) for j < v.len() / 2] in a new table (pool storage, written in
/// parallel; non-temporal stores when it is large).
#[cfg(zmm)]
pub(crate) fn folded(v: &[K], r: K) -> Vec<K> {
    const CHUNK: usize = 1 << 12;
    let half = v.len() / 2;
    let mut out: Vec<K> = crate::runtime::pool::storage(half);
    let nt = super::streams(half);
    out.spare_capacity_mut()[..half].par_chunks_mut(CHUNK).enumerate().for_each(|(c, o)| {
        // SAFETY: chunk c reads v[2 c CHUNK .. 2 (c CHUNK + o.len())] and writes its own slots;
        // F128 is a 16-byte u128 wrapper.
        unsafe { crate::field::simd::fold_pairs_raw(v.as_ptr().add(2 * c * CHUNK) as *const u128, o.as_mut_ptr() as *mut u128, o.len(), r, nt) }
    });
    // SAFETY: every slot below `half` was written above.
    unsafe { out.set_len(half) };
    out
}

/// (c0, c2) of sum_j a(2j..) b(2j..) for the low variable, from unfolded tables.
pub(crate) fn plain_msg(a: &[K], b: &[K]) -> (K, K) {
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

/// Prove `rounds` rounds of sum_x a(x) b(x) = claim (degree 2), low variable first. Returns the
/// challenges, the final folded values (a(r), b(r)) and the final claim.
pub fn dense_product_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    a: Vec<K>,
    b: Vec<K>,
    claim: K,
    rounds: usize,
    grind: u32,
) -> (Vec<K>, K, K, K) {
    assert_eq!(a.len(), 1 << rounds);
    let mut point = Vec::with_capacity(rounds);
    let msg = plain_msg(&a, &b);
    let (a, b, claim) = super::product::product_rounds_after(tr, a, b, msg, claim, grind, &mut point);
    (point, a, b, claim)
}

/// The running claim of one eq-weighted sumcheck sum_x eq(tau, x) f(x) in Gruen form: after binding variables to
/// r_<k, claim = sum over the rest, of which pi = eq(tau_<k, r_<k) is the bound eq prefix.
#[derive(Clone, Copy, Debug)]
pub struct GruenClaim {
    pub claim: K,
    pub pi: K,
}

impl GruenClaim {
    /// The random equality factor is public. Send q(0) and the quadratic
    /// coefficient, then recover the omitted linear coefficient from the claim.
    pub(crate) fn send_factored<P: ProverTr>(
        &mut self,
        tr: &mut P,
        tau: K,
        q0: K,
        qi: K,
        grind: u32,
    ) -> Result<K> {
        tr.send(&[q0, qi]);
        tr.grind(grind);
        let r = tr.challenge();
        self.bind_factored(tau, q0, qi, r)?;
        Ok(r)
    }

    pub(crate) fn bind_factored(&mut self, tau: K, q0: K, qi: K, r: K) -> Result<()> {
        let s = gruen_coeffs(self.claim, self.pi, tau, q0, &[qi])?;
        self.claim = poly_eval(&s, r);
        self.pi *= eq1(tau, r);
        Ok(())
    }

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
