//! Dense tables: folds of the low variable and the degree-2 sumcheck over dense vectors.

use crate::protocol::{prove_round, zero, ProverTr, K};
use rayon::prelude::*;

/// Pairs per parallel task.
pub(crate) fn chunk_len(items: usize) -> usize {
    items.div_ceil(rayon::current_num_threads() * 8).max(64)
}

/// Fold the low variable of a dense table at r.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
fn fold_low(v: &[K], r: K) -> Vec<K> {
    let m = crate::simd::Mul::new(r);
    crate::pool::collect(v.len() / 2, |j| m.fold_at(v, 2 * j).get())
}

/// Fold the low variable of a dense table at r.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
fn fold_low(v: &[K], r: K) -> Vec<K> {
    crate::sumcheck::folded(v, r)
}

/// Fold a dense table in place of the old one (returned to the table pool).
pub(crate) fn fold_table(v: &mut Vec<K>, r: K) {
    let out = fold_low(v, r);
    crate::pool::give(std::mem::replace(v, out));
}

/// A degree-2 sum over dense vectors: sum_x (sum_j w_j f_j(x) g_j(x) + sum_l w_l h_l(x)).
pub(crate) struct Quadratic {
    pub vecs: Vec<Vec<K>>,
    /// (weight, f, g) indices into `vecs`.
    pub prods: Vec<(K, usize, usize)>,
    /// (weight, h) indices into `vecs`.
    pub lins: Vec<(K, usize)>,
}

impl Quadratic {
    /// Run every round (low variable first). Returns the point and every vector's value there.
    pub fn prove<P: ProverTr + ?Sized>(mut self, tr: &mut P, grind: u32) -> (Vec<K>, Vec<K>) {
        let len = self.vecs[0].len();
        assert!(len.is_power_of_two() && self.vecs.iter().all(|v| v.len() == len));
        let rounds = len.trailing_zeros() as usize;
        let (np, nl) = (self.prods.len(), self.lins.len());
        let mut point = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let half = self.vecs[0].len() / 2;
            let ch = chunk_len(half);
            let vecs = &self.vecs;
            let (prods, lins) = (&self.prods, &self.lins);
            // Per product: sums at X = 0, 1, inf; per linear term: at X = 0, 1.
            let sums = (0..half.div_ceil(ch))
                .into_par_iter()
                .map(|chunk| {
                    let mut s = vec![zero(); 3 * np + 2 * nl];
                    for j in chunk * ch..((chunk + 1) * ch).min(half) {
                        for (i, &(_, f, g)) in prods.iter().enumerate() {
                            let (f0, f1, g0, g1) = (vecs[f][2 * j], vecs[f][2 * j + 1], vecs[g][2 * j], vecs[g][2 * j + 1]);
                            s[3 * i] += f0 * g0;
                            s[3 * i + 1] += f1 * g1;
                            s[3 * i + 2] += (f0 + f1) * (g0 + g1);
                        }
                        for (i, &(_, h)) in lins.iter().enumerate() {
                            s[3 * np + 2 * i] += vecs[h][2 * j];
                            s[3 * np + 2 * i + 1] += vecs[h][2 * j + 1];
                        }
                    }
                    s
                })
                .reduce(
                    || vec![zero(); 3 * np + 2 * nl],
                    |mut x, y| {
                        for (p, q) in x.iter_mut().zip(y) {
                            *p += q;
                        }
                        x
                    },
                );
            let (mut q0, mut q1, mut qi) = (zero(), zero(), zero());
            for (i, &(w, _, _)) in prods.iter().enumerate() {
                q0 += w * sums[3 * i];
                q1 += w * sums[3 * i + 1];
                qi += w * sums[3 * i + 2];
            }
            for (i, &(w, _)) in lins.iter().enumerate() {
                q0 += w * sums[3 * np + 2 * i];
                q1 += w * sums[3 * np + 2 * i + 1];
            }
            // q(X) = c0 + c1 X + c2 X^2 with c0 = q(0), c2 = q(inf), c1 = q(1) + c0 + c2.
            let r = prove_round(tr, &[q0, q1 + q0 + qi, qi], grind);
            point.push(r);
            for v in self.vecs.iter_mut() {
                fold_table(v, r);
            }
        }
        let finals = self.vecs.iter().map(|v| v[0]).collect();
        (point, finals)
    }
}
