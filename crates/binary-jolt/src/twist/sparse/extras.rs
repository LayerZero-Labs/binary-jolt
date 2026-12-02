//! Dense terms of the cycle rounds: extra tables stored up to their zero tail, and bit products.

use crate::protocol::{zero, K};
use rayon::prelude::*;
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use crate::simd::Mul;

/// Dense extras (`run_rounds`) may be stored only up to their zero tail (a halted trace's zero
/// increments), in whole chunks of this many entries: the message pass reads them in these chunks,
/// and the x86 fold in its own (a divisor).
pub(crate) const EXTRA_CHUNK: usize = 2 << 12;

/// After a fold: an extra stored up to its zero tail keeps whole [`EXTRA_CHUNK`]s (zeros appended)
/// or becomes the full table of `full` entries.
pub(super) fn pad_extra(x: &mut Vec<K>, full: usize) {
    let want = x.len().next_multiple_of(EXTRA_CHUNK).max(EXTRA_CHUNK).min(full).max(x.len());
    x.resize(want, zero());
}

/// A dense two-table product of the cycle rounds (Jolt's region terms, J6.3, J6.5 step 1):
///   coef eq(tau_j, t) a(t) b(t)
/// for bit columns a and b (acc and phi_F, one bit per cycle, as a bitmap). Its Q_j share is degree 2
/// (Q(0), Q(1), Q(inf) per pair: a0 b0, a1 b1, (a0 + a1)(b0 + b1), weighted by e[j]).
pub(crate) struct BitProduct {
    pub j: usize,
    pub coef: K,
    pub a: Vec<u64>,
    pub b: Vec<u64>,
}

/// The cycle rounds' [`BitProduct`]s. The first `virt` rounds (at most 4) read the bitmaps: a block of 2^i cycles
/// bound at the first i challenges is the sum of eq(r[..i], off) over its set bits, looked up by its 2^i-bit
/// pattern in a table of 2^(2^i) subset sums. Level `virt` is then stored as K tables of T / 2^virt entries
/// (2 per product: 4 GiB at n = 30 for Jolt's two products and virt = 4) and folded each round.
pub(crate) struct Products {
    items: Vec<BitProduct>,
    n: usize,
    virt: usize,
    point: Vec<K>,
    tabs: Option<Vec<(Vec<K>, Vec<K>)>>,
}

impl Products {
    pub const MAX_VIRT: usize = 4;

    pub fn new(items: Vec<BitProduct>, n: usize, virt: usize) -> Self {
        assert!((1..=Self::MAX_VIRT).contains(&virt) && items.iter().all(|p| p.a.len() == (1usize << n).div_ceil(64) && p.b.len() == p.a.len()));
        Products { items, n, virt: virt.min(n), point: Vec::new(), tabs: None }
    }

    /// Subset sums of eq(r, .) by bit pattern: table[pat] = sum over the set bits o of pat of eq(r, o).
    fn patterns(r: &[K]) -> Vec<K> {
        let w = crate::eq::eq_table(r);
        let mut t = vec![zero(); 1usize << w.len()];
        for pat in 1..t.len() {
            let low = pat.trailing_zeros() as usize;
            t[pat] = t[pat & (pat - 1)] + w[low];
        }
        t
    }

    /// The `width` bits of `bits` from bit `at` (width <= 32, at a multiple of width).
    #[inline(always)]
    fn bits_at(bits: &[u64], at: usize, width: usize) -> usize {
        ((bits[at / 64] >> (at % 64)) & ((1u64 << width) - 1)) as usize
    }

    /// Adds each product's share of the next round to Q_j (Q(0), Q(1), Q(inf)); e[j] = eq(tau_j[i+1..], .).
    #[allow(clippy::needless_range_loop)]
    pub(super) fn message(&self, e: &[Vec<K>], big_q: &mut [[K; 3]]) {
        let i = self.point.len();
        let pairs = 1usize << (self.n - i - 1);
        let c = crate::twist::chunk_len(pairs);
        let pat = self.tabs.is_none().then(|| Self::patterns(&self.point));
        for (k, p) in self.items.iter().enumerate() {
            let ej = &e[p.j];
            let at = |tab: Option<&Vec<K>>, bits: &[u64], q: usize| -> K {
                match (tab, &pat) {
                    (Some(t), _) => t[q],
                    (None, Some(pt)) => pt[Self::bits_at(bits, q << i, 1 << i)],
                    _ => unreachable!(),
                }
            };
            let tabs = self.tabs.as_ref().map(|t| (&t[k].0, &t[k].1));
            let s = (0..pairs.div_ceil(c))
                .into_par_iter()
                .map(|ch| {
                    let mut s = [zero(); 3];
                    for q in ch * c..((ch + 1) * c).min(pairs) {
                        let (a0, a1) = (at(tabs.map(|t| t.0), &p.a, 2 * q), at(tabs.map(|t| t.0), &p.a, 2 * q + 1));
                        let (b0, b1) = (at(tabs.map(|t| t.1), &p.b, 2 * q), at(tabs.map(|t| t.1), &p.b, 2 * q + 1));
                        let w = ej[q];
                        s[0] += w * (a0 * b0);
                        s[1] += w * (a1 * b1);
                        s[2] += w * ((a0 + a1) * (b0 + b1));
                    }
                    s
                })
                .reduce(|| [zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
            for x in 0..3 {
                big_q[p.j][x] += p.coef * s[x];
            }
        }
    }

    /// Binds the current low variable at r: folds the stored tables, or stores level `virt` from the bitmaps.
    pub(super) fn bind(&mut self, r: K) {
        self.point.push(r);
        let i = self.point.len();
        if let Some(tabs) = &mut self.tabs {
            for (a, b) in tabs.iter_mut() {
                crate::twist::fold_table(a, r);
                crate::twist::fold_table(b, r);
            }
        } else if i == self.virt && i < self.n {
            let pt = Self::patterns(&self.point);
            let blocks = 1usize << (self.n - i);
            let level = |bits: &[u64]| -> Vec<K> { (0..blocks).into_par_iter().map(|q| pt[Self::bits_at(bits, q << i, 1 << i)]).collect() };
            self.tabs = Some(self.items.iter().map(|p| (level(&p.a), level(&p.b))).collect());
        }
    }

    /// a(r) and b(r) of every product once all n variables are bound at r.
    pub fn finals(&self) -> Vec<(K, K)> {
        assert_eq!(self.point.len(), self.n);
        match &self.tabs {
            Some(t) => t.iter().map(|(a, b)| (a[0], b[0])).collect(),
            None => {
                let pt = Self::patterns(&self.point);
                self.items.iter().map(|p| (pt[Self::bits_at(&p.a, 0, 1 << self.n)], pt[Self::bits_at(&p.b, 0, 1 << self.n)])).collect()
            }
        }
    }
}

/// Fold a dense extra table at r (low variable, into a new table) and return the next round's
/// (sum_p e[p] x'(2p), sum_p e[p] x'(2p + 1)) over the folded table x', in one pass: four pairs
/// per ZMM product, the folded table streamed when large.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub(super) fn fold_extra(x: &mut Vec<K>, r: K, e: &[K]) -> (K, K) {
    use crate::simd::{Mul4, Wide4, V4};
    const CH: usize = 1 << 11;
    const _: () = assert!(EXTRA_CHUNK.is_multiple_of(4 * CH));
    let half = x.len() / 2;
    // A table stored up to its zero tail (whole EXTRA_CHUNKs) or in full.
    assert!(half >= 2 && (half == 2 * e.len() || half < 2 * e.len() && half.is_multiple_of(2 * CH)));
    let nt = crate::sumcheck::streams(half);
    let mut out: Vec<K> = crate::pool::storage(half);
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
                crate::simd::stream_fence();
            }
            (a.get(), b.get())
        })
        .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1));
    // SAFETY: the chunks cover the `half` output slots, each written once.
    unsafe { out.set_len(half) };
    crate::pool::give(std::mem::replace(x, out));
    (s0, s1)
}
