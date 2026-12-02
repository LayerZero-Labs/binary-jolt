//! Degree-2 product sumcheck rounds over GF(2^128) (dense products, Mosaic's high rounds, Shout's cycle rounds), binding the low
//! variable first, each round folding and computing the next message in one pass between two buffers.

use crate::protocol::*;
use crate::simd::{Mul, Wide};
use rayon::prelude::*;


// Per-task sums of products are added unreduced in registers (`simd::Wide`); tasks merge reduced.
type Acc2 = (K, K);

pub(crate) fn acc2() -> Acc2 {
    (zero(), zero())
}

pub(crate) fn merge2((a, b): Acc2, (c, d): Acc2) -> Acc2 {
    (a + c, b + d)
}

/// Pairs per parallel task in a pass over `items` pairs (even).
pub(crate) fn pair_chunk(items: usize) -> usize {
    2 * (items / 2).div_ceil(rayon::current_num_threads() * 8).max(256)
}

/// Bind the low variable of a and b at r into oa, ob (half length, even) and return the next
/// round's (c0, c2) of sum a b from the bound pairs.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
pub(crate) fn fold_msg(a: &[K], b: &[K], oa: &mut [K], ob: &mut [K], r: K) -> (K, K) {
    let half = oa.len();
    debug_assert!(half >= 2 && half.is_multiple_of(2) && a.len() == 2 * half && b.len() == a.len() && ob.len() == half);
    let c = pair_chunk(half);
    let rm = Mul::new(r);
    let (s0, s2) = oa
        .par_chunks_mut(c)
        .zip(ob.par_chunks_mut(c))
        .enumerate()
        .map(|(k, (xa, xb))| {
            let (mut s0, mut s2) = (Wide::zero(), Wide::zero());
            let base = 2 * k * c;
            for i in (0..xa.len()).step_by(2) {
                let j = base + 2 * i;
                let (a0, a1, b0, b1) = (rm.fold_at(a, j), rm.fold_at(a, j + 2), rm.fold_at(b, j), rm.fold_at(b, j + 2));
                a0.put(xa, i);
                a1.put(xa, i + 1);
                b0.put(xb, i);
                b1.put(xb, i + 1);
                s0.madd2(a0, b0);
                s2.madd2(a0.add(a1), b0.add(b1));
            }
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    (s0, s2)
}

/// `fold_msg` with four pairs per ZMM product; large tables are written with non-temporal stores
/// (the next round reads them from memory anyway).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub(crate) fn fold_msg(a: &[K], b: &[K], oa: &mut [K], ob: &mut [K], r: K) -> (K, K) {
    use crate::simd::{Mul4, Wide4, V4};
    let half = oa.len();
    debug_assert!(half >= 2 && half % 2 == 0 && a.len() == 2 * half && b.len() == a.len() && ob.len() == half);
    assert!(a.len() >= 2 * half && b.len() >= 2 * half && ob.len() >= half);
    let c = pair_chunk(half);
    let nt = crate::sumcheck::streams(half);
    let rm = Mul::new(r);
    let rm4 = Mul4::splat(&rm);
    let (s0, s2) = oa
        .par_chunks_mut(c)
        .zip(ob.par_chunks_mut(c))
        .enumerate()
        .map(|(k, (xa, xb))| {
            let base = 2 * k * c;
            // Outputs i .. i + 8 of a table (from inputs base + 2i .. + 16) and their even and odd
            // entries: the four pairs' (x0, x1).
            let fold8 = |t: &[K], o: &mut [K], i: usize| -> (V4, V4) {
                // SAFETY: base + 2i + 16 <= 2 half <= t.len() and i + 8 <= o.len() (callers);
                // K is a 16-byte u128 wrapper.
                unsafe {
                    let (p, q) = (t.as_ptr().add(base + 2 * i) as *const u128, o.as_mut_ptr().add(i) as *mut u128);
                    let (u0, u1, u2, u3) = (V4::load(p), V4::load(p.add(4)), V4::load(p.add(8)), V4::load(p.add(12)));
                    let y1 = rm4.fold(V4::evens(u0, u1), V4::odds(u0, u1));
                    let y2 = rm4.fold(V4::evens(u2, u3), V4::odds(u2, u3));
                    if nt {
                        y1.stream(q);
                        y2.stream(q.add(4));
                    } else {
                        y1.store(q);
                        y2.store(q.add(4));
                    }
                    (V4::evens(y1, y2), V4::odds(y1, y2))
                }
            };
            let n8 = xa.len() & !7;
            let (mut w0, mut w2) = (Wide4::zero(), Wide4::zero());
            for i in (0..n8).step_by(8) {
                let ((a0, a1), (b0, b1)) = (fold8(a, &mut *xa, i), fold8(b, &mut *xb, i));
                w0.madd2(a0, b0);
                w2.madd2(a0.add(a1), b0.add(b1));
            }
            let (mut s0, mut s2) = (w0.sum(), w2.sum());
            for i in (n8..xa.len()).step_by(2) {
                let j = base + 2 * i;
                let (a0, a1, b0, b1) = (rm.fold_at(a, j), rm.fold_at(a, j + 2), rm.fold_at(b, j), rm.fold_at(b, j + 2));
                a0.put(xa, i);
                a1.put(xa, i + 1);
                b0.put(xb, i);
                b1.put(xb, i + 1);
                s0.madd2(a0, b0);
                s2.madd2(a0.add(a1), b0.add(b1));
            }
            if nt {
                crate::simd::stream_fence();
            }
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    (s0, s2)
}

/// The remaining rounds of the degree-2 product sumcheck sum_x a(x) b(x) = claim (low variable
/// first, messages as `sumcheck::dense_product_rounds` sends them), from tables a, b of equal
/// power-of-two length >= 2 and the current round's (c0, c2). Each round binds and computes the
/// next message in one pass between two buffers. Appends the challenges to `point`; returns a and
/// b at the point and the final claim. The tables are freed here (Mosaic is the last stage).
pub(crate) fn product_rounds_after<P: ProverTr + ?Sized>(
    tr: &mut P,
    a: Vec<K>,
    b: Vec<K>,
    msg: (K, K),
    mut claim: K,
    grind: u32,
    point: &mut Vec<K>,
) -> (K, K, K) {
    let mut len = a.len();
    assert!(len >= 2 && len.is_power_of_two() && b.len() == len);
    let (mut c0, mut c2) = msg;
    let mut cur = [a, b];
    let mut spare = [Vec::new(), Vec::new()];
    loop {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        if len == 2 {
            let [a, b] = &cur;
            return (a[0] + r * (a[0] + a[1]), b[0] + r * (b[0] + b[1]), claim);
        }
        let half = len / 2;
        for s in spare.iter_mut() {
            crate::pool::fit(s, half);
        }
        let ([a, b], [sa, sb]) = (&cur, &mut spare);
        (c0, c2) = fold_msg(&a[..len], &b[..len], &mut sa[..half], &mut sb[..half], r);
        std::mem::swap(&mut cur, &mut spare);
        len = half;
    }
}

/// The entries of a table's halted tail with closed forms ([`ProductTail`]).
pub(crate) trait TailEntries {
    /// The entry at position p.
    fn at(&self, p: usize) -> K;
    /// The sum of the entries 2p over the pairs p >= `from`.
    fn even_sum(&self, from: usize) -> K;
    /// Bind the low variable at r.
    fn bind(&mut self, r: K);
}

/// sum_g w_g eq(tau_g, x) over the unbound variables (Shout's E).
pub(crate) struct EqSum(pub Vec<(K, Vec<K>)>);

impl TailEntries for EqSum {
    fn at(&self, p: usize) -> K {
        self.0.iter().fold(zero(), |acc, (w, tau)| acc + *w * crate::eq::eq_at(tau, p))
    }

    fn even_sum(&self, from: usize) -> K {
        self.0.iter().fold(zero(), |acc, (w, tau)| acc + *w * (one() + tau[0]) * crate::eq::eq_suffix_mass(&tau[1..], from))
    }

    fn bind(&mut self, r: K) {
        for (w, tau) in self.0.iter_mut() {
            *w *= crate::protocol::eq1(tau[0], r);
            tau.remove(0);
        }
    }
}

/// The halted tail of a degree-2 product sumcheck's tables ([`product_rounds_tail`]): from the
/// stored length on, one table is the constant `constant` (Shout's RA at the halted fetch address,
/// Next's D of the halted pc, cause, halt) and the other has closed-form entries (`other`). A pair
/// of tail positions adds constant x other(2p) to c0 and nothing to c2 (c + c = 0), so the tail's
/// share of a message, and any tail entry, is a closed form.
pub(crate) struct ProductTail<T: TailEntries> {
    pub constant: K,
    pub other: T,
    /// Whether a (else b) is the constant table.
    pub constant_is_a: bool,
}

impl<T: TailEntries> ProductTail<T> {
    /// The tail pairs' c0: sum over pairs p >= `from` of a(2p) b(2p).
    pub fn c0(&self, from: usize) -> K {
        self.constant * self.other.even_sum(from)
    }

    /// (a, b) at position p.
    fn at(&self, p: usize) -> (K, K) {
        let x = self.other.at(p);
        if self.constant_is_a {
            (self.constant, x)
        } else {
            (x, self.constant)
        }
    }
}

/// Stored lengths of [`product_rounds_tail`]'s tables are multiples of this (or the full length):
/// a fold's outputs then come in whole pairs and whole groups of the x86 pass's 8.
pub(crate) const TAIL_STORE: usize = 16;

/// The stored length of a table of `len` entries whose first `entries` are not the tail's: a
/// multiple of [`TAIL_STORE`], at least that, at most `len`.
pub(crate) fn tail_stored(entries: usize, len: usize) -> usize {
    entries.next_multiple_of(TAIL_STORE).max(TAIL_STORE).min(len)
}

/// [`product_rounds_after`] with a halted tail: a and b hold the first entries of tables of `len`
/// entries (a multiple of [`TAIL_STORE`] of them, or all), every later entry `tail`'s; `msg`
/// includes the tail pairs' share. Each round folds the stored pairs, adds the tail's share in
/// closed form and stores the tail's entries up to the next multiple of TAIL_STORE: the same field
/// elements as the dense rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn product_rounds_tail<P: ProverTr + ?Sized>(
    tr: &mut P,
    a: Vec<K>,
    b: Vec<K>,
    msg: (K, K),
    mut claim: K,
    grind: u32,
    point: &mut Vec<K>,
    mut tail: ProductTail<impl TailEntries>,
    mut len: usize,
) -> (K, K, K) {
    let mut stored = a.len();
    assert!(len >= 2 && len.is_power_of_two() && b.len() == stored && stored <= len && (stored == len || stored.is_multiple_of(TAIL_STORE)));
    let (mut c0, mut c2) = msg;
    let mut cur = [a, b];
    let mut spare = [Vec::new(), Vec::new()];
    loop {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        if len == 2 {
            assert_eq!(stored, 2);
            let [a, b] = &cur;
            let out = (a[0] + r * (a[0] + a[1]), b[0] + r * (b[0] + b[1]), claim);
            cur.into_iter().chain(spare).for_each(crate::pool::give);
            return out;
        }
        let half = len / 2;
        tail.other.bind(r);
        let out = stored / 2;
        let next = if stored == len { half } else { tail_stored(out, half) };
        for s in spare.iter_mut() {
            crate::pool::fit(s, next);
        }
        let ([a, b], [sa, sb]) = (&cur, &mut spare);
        (c0, c2) = fold_msg(&a[..stored], &b[..stored], &mut sa[..out], &mut sb[..out], r);
        for p in out..next {
            (sa[p], sb[p]) = tail.at(p);
        }
        // Pairs of the folded tables from out / 2 on are tail pairs (the stored ones among them too).
        c0 += tail.c0(out / 2);
        std::mem::swap(&mut cur, &mut spare);
        (len, stored) = (half, next);
    }
}
