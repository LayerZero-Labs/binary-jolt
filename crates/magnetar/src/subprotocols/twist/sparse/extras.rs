//! Dense terms of the cycle rounds: extra tables and bit products.

use crate::protocol::{zero, K};
use rayon::prelude::*;
#[cfg(zmm)]
use crate::field::simd::Mul;

/// The dense extras' message pass (`run_rounds`) reads them in tasks of this many entries.
pub(super) const EXTRA_CHUNK: usize = 2 << 12;

/// The protected-increment and final-output terms share the same word fold.
pub(crate) struct RamProducts {
    // A constant padding row has zero increment. All products past the live prefix vanish.
    rows: Vec<[K; 3]>,
    padding: [K; 3],
    protected: K,
    output: K,
}

impl RamProducts {
    /// Products whose rows a source supplies: its virtual rounds compute their sums ([`super::Level::product_sums`])
    /// and its first stored level hands over their rows ([`super::Level::product_rows`]).
    pub fn from_source(protected: K, output: K) -> Self {
        Self { rows: Vec::new(), padding: [zero(); 3], protected, output }
    }

    /// The rows bound at the first stored level and the padding row after them.
    pub(super) fn set_rows(&mut self, rows: Vec<[K; 3]>, padding: [K; 3]) {
        assert!(!rows.is_empty() && self.rows.is_empty());
        self.rows = rows;
        self.padding = padding;
    }

    pub(super) fn message(&self, e: &[K], protected: &mut [K; 3]) -> [K; 3] {
        self.apply(self.sums(e), protected)
    }

    /// The round's coefficients from its pair sums: the protected ones (scaled) added to `protected` (the terms of
    /// their eq point), the output ones (scaled) returned.
    pub(super) fn apply(&self, sums: [K; 6], protected: &mut [K; 3]) -> [K; 3] {
        for i in 0..3 {
            protected[i] += self.protected * sums[i];
        }
        std::array::from_fn(|i| self.output * sums[3 + i])
    }

    /// The pair sums over the stored rows (a pair past them is two padding rows, whose increments are zero): the
    /// protected ones weighted by e, the output ones unweighted.
    pub(super) fn sums(&self, e: &[K]) -> [K; 6] {
        self.rows.par_chunks(2).zip(e.par_iter())
            .fold(|| [zero(); 6], |mut sums: [K; 6], (pair, &eq)| {
                let [inc0, mask0, out0] = pair[0];
                let [inc1, mask1, out1] = pair.get(1).copied().unwrap_or(self.padding);
                sums[0] += eq * (inc0 * mask0);
                sums[1] += eq * (inc1 * mask1);
                sums[2] += eq * ((inc0 + inc1) * (mask0 + mask1));
                sums[3] += inc0 * out0;
                sums[4] += inc1 * out1;
                sums[5] += (inc0 + inc1) * (out0 + out1);
                sums
            }).reduce(|| [zero(); 6], |a, b| std::array::from_fn(|i| a[i] + b[i]))
    }

    pub(super) fn bind(&mut self, r: K) {
        self.rows = self.rows.par_chunks(2).map(|pair| {
            let right = pair.get(1).copied().unwrap_or(self.padding);
            std::array::from_fn(|i| pair[0][i] + r * (pair[0][i] + right[i]))
        }).collect();
    }

    pub fn inc(&self) -> K {
        assert_eq!(self.rows.len(), 1);
        self.rows[0][0]
    }
}

/// Fold a dense extra table at r (low variable, into a new table) and return the next round's
/// (sum_p e[p] x'(2p), sum_p e[p] x'(2p + 1)) over the folded table x', in one pass: four pairs
/// per ZMM product, the folded table streamed when large.
#[cfg(zmm)]
pub(super) fn fold_extra(x: &mut Vec<K>, r: K, e: &[K]) -> (K, K) {
    use crate::field::simd::{Mul4, Wide4, V4};
    const CH: usize = 1 << 11;
    let half = x.len() / 2;
    assert!(half >= 2 && half == 2 * e.len());
    let nt = crate::subprotocols::sumcheck::streams(half);
    let mut out: Vec<K> = crate::runtime::pool::storage(half);
    let (m, src) = (Mul::new(r), &x[..]);
    let m4 = Mul4::splat(&m);
    let (s0, s1) = out.spare_capacity_mut()[..half]
        .par_chunks_mut(2 * CH)
        .zip(e.par_chunks(CH))
        .enumerate()
        .map(|(c, (o, ec))| {
            let base = 2 * c * CH;
            let (sp, op) = (src.as_ptr() as *const u128, o.as_mut_ptr() as *mut u128);
            let (mut w0, mut w1) = (Wide4::zero(), Wide4::zero());
            let n4 = ec.len() & !3;
            // SAFETY: output pairs p < ec.len() of this chunk read inputs 2 (base + 2p) .. + 4 of
            // x (base + 2 ec.len() <= half) and write outputs 2p, 2p + 1 of `o`; K is a 16-byte
            // u128 wrapper.
            unsafe {
                for p in (0..n4).step_by(4) {
                    let q = sp.add(2 * (base + 2 * p));
                    let (u0, u1, u2, u3) = (V4::load(q), V4::load(q.add(4)), V4::load(q.add(8)), V4::load(q.add(12)));
                    let y1 = m4.fold(V4::evens(u0, u1), V4::odds(u0, u1));
                    let y2 = m4.fold(V4::evens(u2, u3), V4::odds(u2, u3));
                    if nt {
                        y1.stream(op.add(2 * p));
                        y2.stream(op.add(2 * p + 4));
                    } else {
                        y1.store(op.add(2 * p));
                        y2.store(op.add(2 * p + 4));
                    }
                    let w = Mul4::of(V4::load(ec.as_ptr().add(p) as *const u128));
                    w0.madd(&w, V4::evens(y1, y2));
                    w1.madd(&w, V4::odds(y1, y2));
                }
            }
            let (mut a, mut b) = (w0.sum(), w1.sum());
            for p in n4..ec.len() {
                let (y0, y1) = (m.fold_at(src, 2 * (base + 2 * p)), m.fold_at(src, 2 * (base + 2 * p) + 2));
                y0.write_to(&mut o[2 * p], nt);
                y1.write_to(&mut o[2 * p + 1], nt);
                let w = Mul::new(ec[p]);
                a.madd(&w, y0);
                b.madd(&w, y1);
            }
            if nt {
                crate::field::simd::stream_fence();
            }
            (a.get(), b.get())
        })
        .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1));
    // SAFETY: the chunks cover the `half` output slots, each written once.
    unsafe { out.set_len(half) };
    crate::runtime::pool::give(std::mem::replace(x, out));
    (s0, s1)
}
