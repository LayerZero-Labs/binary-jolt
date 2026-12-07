//! The Val evaluation shared by both Twists (README 5.6 step 2, 5.7 step 2):
//!   sum_p beta_p (Val_p(r_k, r_t) - M0_p(r_k)) = sum_{t'} LT(t', r_t) WA(r_k, t') Inc_beta(t'),
//! and the LT polynomial it is weighted by.

use super::dense::chunk_len;
use super::word::{word_mle_multi, EqSplit, WordFold};
use super::{sparse, Phases, GAMMA_LOSS, VAL_LOSS};
use crate::field::eq::eq_table;
use crate::protocol::{grind_bits, one, prove_round, verify_rounds, zero, ProverTr, Result, VerifierTr, K};
use crate::field::simd::{mul, Mul, Wide, V};
use rayon::prelude::*;

/// LT~(x, y): the multilinear extension of [x < y] for integers read low bit first. O(len).
/// Over the bits from low to high, LT_i = (1 + x_i) y_i + eq(x_i, y_i) LT_{i-1}.
pub fn lt_eval(x: &[K], y: &[K]) -> K {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).fold(zero(), |lt, (&xi, &yi)| (one() + xi) * yi + (one() + xi + yi) * lt)
}

/// LT~(t', r) for every Boolean t' (index low bit first), in O(2^len(r)).
pub(crate) fn lt_table(r: &[K]) -> Vec<K> {
    let mut t = Vec::with_capacity(1 << r.len());
    t.push(zero());
    for &ri in r {
        let len = t.len();
        t.resize(2 * len, zero());
        let (lo, hi) = t.split_at_mut(len);
        let one_r = one() + ri;
        let step = |(a, b): (&mut K, &mut K)| {
            let o = *a;
            *b = ri * o; // t'_i = 1: r_i LT
            *a = ri + one_r * o; // t'_i = 0: r_i + (1 + r_i) LT
        };
        if len >= 1 << 14 {
            lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(step);
        } else {
            lo.iter_mut().zip(hi.iter_mut()).for_each(step);
        }
    }
    t
}

/// Sums of cubics (a0 + da X)(b0 + db X)(c0 + dc X) (coefficients of X^0..X^3), unreduced in
/// vector registers, with (a0 + da X)(b0 + db X) = ab0 + ab1 X + ab2 X^2 by Karatsuba
/// (a1 = a0 + da): three reduced products and six unreduced ones per cubic.
#[derive(Clone, Copy)]
struct Cubic([Wide; 4]);

impl Cubic {
    #[inline(always)]
    fn zero() -> Self {
        Cubic([Wide::zero(); 4])
    }

    #[inline(always)]
    fn add(&mut self, a0: V, a1: V, b0: V, b1: V, c0: V, c1: V) {
        let (mc, md) = (Mul::of(c0), Mul::of(c0.add(c1)));
        let ab0 = mul(a0, b0);
        let ab2 = mul(a0.add(a1), b0.add(b1));
        let ab1 = mul(a1, b1).add3(ab0, ab2);
        let s = &mut self.0;
        s[0].madd(&mc, ab0);
        s[1].madd(&mc, ab1);
        s[1].madd(&md, ab0);
        s[2].madd(&mc, ab2);
        s[2].madd(&md, ab1);
        s[3].madd(&md, ab2);
    }

    #[inline(always)]
    fn get(self) -> [K; 4] {
        self.0.map(Wide::get)
    }
}

/// `Cubic` for four pairs at once (lane by lane), on ZMM products.
#[cfg(zmm)]
#[derive(Clone, Copy)]
struct Cubic4([crate::field::simd::Wide4; 4]);

#[cfg(zmm)]
impl Cubic4 {
    #[inline(always)]
    fn zero() -> Self {
        Cubic4([crate::field::simd::Wide4::zero(); 4])
    }

    #[inline(always)]
    fn add(&mut self, a0: crate::field::simd::V4, a1: crate::field::simd::V4, b0: crate::field::simd::V4, b1: crate::field::simd::V4, c0: crate::field::simd::V4, c1: crate::field::simd::V4) {
        use crate::field::simd::{mul4, Mul4};
        let (mc, md) = (Mul4::of(c0), Mul4::of(c0.add(c1)));
        let ab0 = mul4(a0, b0);
        let ab2 = mul4(a0.add(a1), b0.add(b1));
        let ab1 = mul4(a1, b1).add(ab0).add(ab2);
        let s = &mut self.0;
        s[0].madd(&mc, ab0);
        s[1].madd(&mc, ab1);
        s[1].madd(&md, ab0);
        s[2].madd(&mc, ab2);
        s[2].madd(&md, ab1);
        s[3].madd(&md, ab2);
    }

    /// The lane sums, added into a `Cubic`.
    #[inline(always)]
    fn into(self, c: &mut Cubic) {
        for (a, b) in c.0.iter_mut().zip(self.0) {
            a.merge(b.sum());
        }
    }
}

fn merge4(x: [K; 4], y: [K; 4]) -> [K; 4] {
    std::array::from_fn(|i| x[i] + y[i])
}

/// LT~((ρ, x'), y) over the free coordinates x' (low bit first) once the first k coordinates are
/// bound at ρ: LT(x', y'') + eq(x', y'') LT(ρ, y') with y = (y', y'') (the high part decides unless
/// it is equal), evaluated on split tables: with x' = l + 2^s h it is LT_H[h] + EQ_H[h] lo[l],
/// lo[l] = LT_L[l] + c EQ_L[l] and c = LT(ρ, y'). Every table has about sqrt(2^len(y'')) entries.
struct LtRest {
    s: usize,
    lo: Vec<K>,
    lt_h: Vec<K>,
    eq_h: Vec<K>,
}

impl LtRest {
    fn new(y: &[K], c: K) -> Self {
        let s = y.len().div_ceil(2);
        let (yl, yh) = y.split_at(s);
        let lo = lt_table(yl).into_iter().zip(eq_table(yl)).map(|(l, e)| l + c * e).collect();
        LtRest { s, lo, lt_h: lt_table(yh), eq_h: eq_table(yh) }
    }

    #[inline(always)]
    fn at(&self, x: usize) -> K {
        let h = x >> self.s;
        self.lt_h[h] + self.eq_h[h] * self.lo[x & ((1 << self.s) - 1)]
    }
}

/// LT(ρ, y') with one more coordinate bound at r against y_k: (1 + r) y_k + eq(r, y_k) LT.
#[inline]
fn lt_step(c: K, r: K, yk: K) -> K {
    (one() + r) * yk + (one() + r + yk) * c
}

/// The rounds of the Val evaluation's degree-3 sumcheck sum_x LT(x, y) b(x) c(x) after its first
/// round. Only b and c are stored (back to back in `cur`, `len` >= 2 entries each, power of two);
/// LT at the bound coordinates is not a table: `lt` = LT(ρ, y[..k]) for the k = log2(2^n / len)
/// coordinates bound so far, and every pass evaluates LT at its outputs from [`LtRest`]. Each pass
/// binds the previous challenge and accumulates the next message from the freshly bound pairs,
/// between two buffers. Appends the challenges to `point`; returns LT, b, c at the point.
///
/// Padding-aware: only the first `live` entries of b and c are stored (`live` a multiple of
/// [`TAIL_PAD`] or `len`); every later entry is the tail's, b = `b_tail` and c = 0 (the increment
/// of a halted cycle). A tail pair adds nothing to the cubic (c = 0 at both ends) and folds to the
/// tail's values, so each pass reads the stored entries and stores the tail's values up to the next
/// stored length: the same field elements as the dense passes.
#[allow(clippy::too_many_arguments)]
fn lt_pair_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    mut cur: Vec<K>,
    mut len: usize,
    mut live: usize,
    b_tail: K,
    mut coeffs: [K; 4],
    grind: u32,
    point: &mut Vec<K>,
    y: &[K],
    mut lt: K,
) -> [K; 3] {
    assert!(cur.len() == 2 * live && len.is_power_of_two() && len >= 2 && live <= len && (live == len || live.is_multiple_of(TAIL_PAD)));
    let n = y.len();
    // Table strides of the two buffers (each its stored length).
    let mut cs = live;
    let mut spare: Vec<K> = crate::runtime::pool::take(2 * live_next(live, len / 2));
    loop {
        let r = prove_round(tr, &coeffs, grind);
        point.push(r);
        let k = n - len.trailing_zeros() as usize;
        lt = lt_step(lt, r, y[k]);
        let half = len / 2;
        if half == 1 {
            let m = Mul::new(r);
            let out = [lt, m.fold_at(&cur, 0).get(), m.fold_at(&cur, cs).get()];
            crate::runtime::pool::give(cur);
            crate::runtime::pool::give(spare);
            return out;
        }
        let rest = LtRest::new(&y[k + 1..], lt);
        // The outputs from stored pairs, then the tail's values up to the next stored length.
        let (out, next) = (live / 2, live_next(live, half));
        let nt = crate::subprotocols::sumcheck::streams(2 * out);
        let c = chunk_len(out / 2) * 2;
        let (sb, sc) = spare[..2 * next].split_at_mut(next);
        let (b, cc) = (&cur[..live], &cur[cs..cs + live]);
        coeffs = sb[..out]
            .par_chunks_mut(c)
            .zip(sc[..out].par_chunks_mut(c))
            .enumerate()
            .map(|(k, (ob, oc))| lt_pass(b, cc, ob, oc, k * c, r, &rest, nt))
            .reduce(|| [zero(); 4], merge4);
        sb[out..].fill(b_tail);
        sc[out..].fill(zero());
        std::mem::swap(&mut cur, &mut spare);
        cs = next;
        live = next;
        len = half;
    }
}

/// Stored entries of a padding-aware Val-evaluation table are a multiple of this (whole groups of
/// the x86 pass's 8 outputs, so every stored pair is whole).
pub(crate) const TAIL_PAD: usize = 16;

/// The stored length after a fold of a table of `live` stored entries into `half` entries: the
/// outputs from stored pairs, rounded up to [`TAIL_PAD`] (the table's whole length once that is
/// reached).
fn live_next(live: usize, half: usize) -> usize {
    stored(live / 2, half)
}

/// The stored length of a table of `len` entries whose first `entries` are not the tail's: rounded
/// up to [`TAIL_PAD`], at least that, at most `len`.
fn stored(entries: usize, len: usize) -> usize {
    entries.next_multiple_of(TAIL_PAD).max(TAIL_PAD).min(len)
}

/// One task of [`lt_pair_rounds`]: outputs base .. base + ob.len() of b and c bound at r, and their
/// pairs' cubic with LT from `rest`.
#[cfg(not(zmm))]
#[allow(clippy::too_many_arguments)]
fn lt_pass(b: &[K], cc: &[K], ob: &mut [K], oc: &mut [K], base: usize, r: K, rest: &LtRest, _nt: bool) -> [K; 4] {
    let m = Mul::new(r);
    let mut s = Cubic::zero();
    for i in (0..ob.len()).step_by(2) {
        let (j0, j1) = (2 * (base + i), 2 * (base + i + 1));
        let (b0, b1) = (m.fold_at(b, j0), m.fold_at(b, j1));
        let (c0, c1) = (m.fold_at(cc, j0), m.fold_at(cc, j1));
        for (o, x0, x1) in [(&mut *ob, b0, b1), (&mut *oc, c0, c1)] {
            x0.put(o, i);
            x1.put(o, i + 1);
        }
        s.add(V::of(rest.at(base + i)), V::of(rest.at(base + i + 1)), b0, b1, c0, c1);
    }
    s.get()
}

/// `lt_pass` with four pairs per ZMM product (LT from the split tables: one product per four
/// outputs within a block of `rest`) and, for tables larger than the caches, non-temporal stores
/// of the bound tables.
#[cfg(zmm)]
#[allow(clippy::too_many_arguments)]
fn lt_pass(b: &[K], cc: &[K], ob: &mut [K], oc: &mut [K], base: usize, r: K, rest: &LtRest, nt: bool) -> [K; 4] {
    use crate::field::simd::{Mul4, V4};
    let m = Mul::new(r);
    let m4 = Mul4::splat(&m);
    // Outputs i .. i + 8 of a table (from inputs 2 (base + i) .. + 16) and the even and odd ones:
    // the four pairs' (x0, x1).
    let fold8 = |t: &[K], o: &mut [K], i: usize| -> (V4, V4) {
        // SAFETY: 2 (base + i) + 16 <= t.len() and i + 8 <= o.len() (callers); K is a 16-byte
        // u128 wrapper.
        unsafe {
            let (p, q) = (t.as_ptr().add(2 * (base + i)) as *const u128, o.as_mut_ptr().add(i) as *mut u128);
            let (u0, u1, u2, u3) = (V4::load(p), V4::load(p.add(4)), V4::load(p.add(8)), V4::load(p.add(12)));
            let y1 = m4.fold(V4::evens(u0, u1), V4::odds(u0, u1));
            let y2 = m4.fold(V4::evens(u2, u3), V4::odds(u2, u3));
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
    let blk = 1usize << rest.s;
    // LT at outputs g .. g + 8: the pairs' (x0, x1) lanes.
    let lt8 = |g: usize| -> (V4, V4) {
        let l = g & (blk - 1);
        let (y1, y2) = if l + 8 <= blk {
            let h = g >> rest.s;
            let (base_v, scale) = (V4::splat(V::of(rest.lt_h[h])), Mul4::splat(&Mul::new(rest.eq_h[h])));
            // SAFETY: l + 8 <= blk = rest.lo.len(); K is a 16-byte u128 wrapper.
            let (x1, x2) = unsafe { (V4::load(rest.lo.as_ptr().add(l) as *const u128), V4::load(rest.lo.as_ptr().add(l + 4) as *const u128)) };
            (base_v.add(scale.mul(x1)), base_v.add(scale.mul(x2)))
        } else {
            (V4::from_lanes(std::array::from_fn(|u| V::of(rest.at(g + u)))), V4::from_lanes(std::array::from_fn(|u| V::of(rest.at(g + 4 + u)))))
        };
        (V4::evens(y1, y2), V4::odds(y1, y2))
    };
    let n8 = ob.len() & !7;
    let mut s4 = Cubic4::zero();
    for i in (0..n8).step_by(8) {
        let ((b0, b1), (c0, c1)) = (fold8(b, &mut *ob, i), fold8(cc, &mut *oc, i));
        let (a0, a1) = lt8(base + i);
        s4.add(a0, a1, b0, b1, c0, c1);
    }
    let mut s = Cubic::zero();
    s4.into(&mut s);
    for i in (n8..ob.len()).step_by(2) {
        let (j0, j1) = (2 * (base + i), 2 * (base + i + 1));
        let (b0, b1) = (m.fold_at(b, j0), m.fold_at(b, j1));
        let (c0, c1) = (m.fold_at(cc, j0), m.fold_at(cc, j1));
        for (o, x0, x1) in [(&mut *ob, b0, b1), (&mut *oc, c0, c1)] {
            x0.put(o, i);
            x1.put(o, i + 1);
        }
        s.add(V::of(rest.at(base + i)), V::of(rest.at(base + i + 1)), b0, b1, c0, c1);
    }
    if nt {
        crate::field::simd::stream_fence();
    }
    s.get()
}

/// The end of a Val evaluation: its point r', WA(r_k, r') and Inc(nu_p, r') for every value
/// point.
pub(crate) struct ValEval {
    pub r_val: Vec<K>,
    pub addr: K,
    pub inc: Vec<K>,
}

/// Padding-aware: the first cycle of the longest run that ends the trace's `len` cycles in which
/// `halted(u)` holds (a halted trace's padding: the last cycle's address, a zero increment), found
/// from the end in parallel blocks, so the work follows the run; `len` when the last cycle is not
/// halted or the padding-aware passes are off (`witness::dense_passes`).
pub(crate) fn halted_tail(len: usize, halted: impl Fn(usize) -> bool + Sync) -> usize {
    if crate::zkvm::witness::dense_passes() {
        return len;
    }
    crate::subprotocols::sumcheck::tail::run_start(len, halted)
}

/// Prover of the Val evaluation (README 5.6 step 2, 5.7 step 2), from batching onwards:
///   sum_p beta_p (Val_p(r_k, r_t) - M0_p(r_k)) = sum_{t'} LT(t', r_t) WA(r_k, t') Inc_beta(t').
/// One beta per value point, in order. Sends WA(r_k, r') and Inc(nu_p, r') for every p.
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) fn prove_val_eval<P: ProverTr + ?Sized>(
    tr: &mut P,
    r_k: &[K],
    r_t: &[K],
    addr: impl Fn(usize) -> usize + Sync,
    inc: impl Fn(usize) -> u64 + Sync,
    nus: &[&[K]],
) -> ValEval {
    prove_val_eval_tail(tr, r_k, r_t, addr, inc, nus, 1 << r_t.len())
}

/// The Val evaluation prover (`prove_val_eval`, its dense form, is the tests' reference) with a
/// halted tail: every cycle from `tail` on writes a zero increment at
/// the last cycle's address (a data property the caller checked; `tail` = 2^n without one). Inc =
/// 0 there, so the tail's pairs add nothing to any message: the first round reads the cycles before
/// it, and the bound tables store their entries up to it and then the tail's (WA = eq(r_k, its
/// address), Inc = 0) only as far as a pass reads (`lt_pair_rounds`). The same proof bytes.
pub(crate) fn prove_val_eval_tail<P: ProverTr + ?Sized>(
    tr: &mut P,
    r_k: &[K],
    r_t: &[K],
    addr: impl Fn(usize) -> usize + Sync,
    inc: impl Fn(usize) -> u64 + Sync,
    nus: &[&[K]],
    tail: usize,
) -> ValEval {
    let mut ph = Phases::new("val evaluation");
    tr.grind(grind_bits(GAMMA_LOSS));
    let beta = tr.challenges(nus.len());
    let fold = WordFold::combined(nus, &beta);
    let (r_val, wa_r) = val_rounds(tr, r_k, r_t, &addr, &inc, &fold, tail, &mut ph);
    let folds: Vec<WordFold> = nus.iter().map(|nu| WordFold::at(nu)).collect();
    let incs = word_mle_multi(&r_val, &inc, &sparse::MultiFold::new(&folds.iter().collect::<Vec<_>>()), tail);
    ph.mark("inc values");
    tr.send(&[wa_r]);
    tr.send(&incs);
    ValEval { r_val, addr: wa_r, inc: incs }
}

/// Collect rare departures from the idle address and zero increment. Keep the
/// idle address implicit, including the checked halted tail. A failed density
/// check falls back to the ordinary folded tables before drawing a challenge.
fn sparse_writes(
    addr: &(impl Fn(usize) -> usize + Sync), inc: &(impl Fn(usize) -> u64 + Sync),
    eq_k: &EqSplit, fold: &WordFold, t: usize, tail: usize,
) -> Option<(K, Vec<(usize, [K; 2])>)> {
    const LIMIT: usize = 128;
    if tail < 4096 { return None; }
    let idle = addr(t - 1);
    let entry = |u| addr(u) != idle || inc(u) != 0;
    // Reject busy traces before allocating per-block exception lists.
    if (0..tail).step_by((tail / 256).max(1)).filter(|&u| entry(u)).take(8).count() == 8 {
        return None;
    }
    let default = eq_k.at(idle);
    let blocks: Option<Vec<_>> = (0..tail.div_ceil(4096)).into_par_iter().map(|b| {
        let mut out = Vec::new();
        for u in 4096 * b..(4096 * (b + 1)).min(tail) {
            let (a, w) = (addr(u), inc(u));
            if a != idle || w != 0 {
                if out.len() == LIMIT { return None; }
                out.push((u, [eq_k.at(a) + default, fold.fold(w)]));
            }
        }
        Some(out)
    }).collect();
    let blocks = blocks?;
    (blocks.iter().map(Vec::len).sum::<usize>() <= LIMIT)
        .then(|| (default, blocks.into_iter().flatten().collect()))
}

/// At any untouched row, WA is the idle address's evaluation and Inc is zero.
/// Sum cubics only on pairs touching the differing rows and fold their two
/// deviations. LT comes from the prefix and the unbound coordinates.
fn sparse_val_rounds<P: ProverTr + ?Sized>(
    tr: &mut P, r_t: &[K], idle: K, mut entries: Vec<(usize, [K; 2])>,
) -> (Vec<K>, K) {
    let mut point = Vec::with_capacity(r_t.len());
    let mut lt = zero();
    let rows = |p: &[(usize, [K; 2])]| {
        let mut pair = [[zero(); 2]; 2];
        for &(u, row) in p { pair[u % 2] = row; }
        pair
    };
    for (j, &y) in r_t.iter().enumerate() {
        let rest = LtRest::new(&r_t[j..], lt);
        let mut msg = Cubic::zero();
        for p in entries.chunk_by(|a, b| a.0 / 2 == b.0 / 2) {
            let [[b0, c0], [b1, c1]] = rows(p);
            if c0 != zero() || c1 != zero() {
                let i = p[0].0 & !1;
                msg.add(V::of(rest.at(i)), V::of(rest.at(i + 1)), V::of(idle + b0), V::of(idle + b1), V::of(c0), V::of(c1));
            }
        }
        let r = prove_round(tr, &msg.get(), grind_bits(VAL_LOSS));
        entries = entries.chunk_by(|a, b| a.0 / 2 == b.0 / 2).filter_map(|p| {
            let [a, b] = rows(p);
            let row = std::array::from_fn(|i| a[i] + r * (a[i] + b[i]));
            (row != [zero(); 2]).then_some((p[0].0 / 2, row))
        }).collect();
        lt = lt_step(lt, r, y);
        point.push(r);
    }
    (point, idle + entries.first().map_or(zero(), |e| e.1[0]))
}

/// The n rounds of sum_{t'} LT(t', r_t) WA(r_k, t') Inc_fold(t') (+ `extra`), from the first round on the trace
/// (`prove_val_eval_tail`'s rounds without its draws and sends). Returns r' and WA(r_k, r').
#[allow(clippy::too_many_arguments)]
pub(crate) fn val_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    r_k: &[K],
    r_t: &[K],
    addr: &(impl Fn(usize) -> usize + Sync),
    inc: &(impl Fn(usize) -> u64 + Sync),
    fold: &WordFold,
    tail: usize,
    ph: &mut Phases,
) -> (Vec<K>, K) {
    let n = r_t.len();
    let t = 1usize << n;
    // eq(r_k, .) at the accessed addresses, factored above 2^12 addresses (never 2^L entries).
    assert!(tail <= t);
    let eq_k = EqSplit::new(r_k);
    if let Some((idle, entries)) = sparse_writes(addr, inc, &eq_k, fold, t, tail) {
        return sparse_val_rounds(tr, r_t, idle, entries);
    }
    // The tables LT(., r_t), WA(r_k, .) and Inc_beta are never stored at full length: round 0 runs
    // on the trace, and they are first stored bound to its challenge. LT is split at s bits:
    // LT(v, r) = LT(v_lo, r_lo) eq(v_hi, r_hi) + LT(v_hi, r_hi).
    let s = n / 2;
    let (lt_lo, eq_hi, lt_hi) = (lt_table(&r_t[..s]), eq_table(&r_t[s..]), lt_table(&r_t[s..]));
    let lt_at = |v: usize| lt_lo[v & ((1 << s) - 1)] * eq_hi[v >> s] + lt_hi[v >> s];
    let inc_at = |v: usize| match inc(v) {
        0 => zero(),
        w => fold.fold(w),
    };
    let half = t / 2;
    // The pairs before the tail's (a tail pair has both increments zero).
    let pairs = tail.div_ceil(2);
    let c = chunk_len(pairs.max(1));
    // Pairs with both increments zero contribute nothing to the cubic.
    let coeffs = (0..pairs.div_ceil(c))
        .into_par_iter()
        .map(|k| {
            let mut acc = Cubic::zero();
            for j in k * c..((k + 1) * c).min(pairs) {
                let (u0, u1) = (2 * j, 2 * j + 1);
                if inc(u0) != 0 || inc(u1) != 0 {
                    let v = |x: K| V::of(x);
                    acc.add(v(lt_at(u0)), v(lt_at(u1)), v(eq_k.at(addr(u0))), v(eq_k.at(addr(u1))), v(inc_at(u0)), v(inc_at(u1)));
                }
            }
            acc.get()
        })
        .reduce(|| [zero(); 4], merge4);
    ph.mark("first round");
    let grind = grind_bits(VAL_LOSS);
    let r0 = prove_round(tr, &coeffs, grind);
    let mut r_val = vec![r0];
    // The three tables bound at r0, and the next message.
    let m0 = Mul::new(r0);
    let bound = |u0: usize| {
        [
            m0.fold(V::of(lt_at(u0)), V::of(lt_at(u0 + 1))),
            m0.fold(V::of(eq_k.at(addr(u0))), V::of(eq_k.at(addr(u0 + 1)))),
            m0.fold(V::of(inc_at(u0)), V::of(inc_at(u0 + 1))),
        ]
    };
    let wa_r = if half == 1 {
        bound(0)[1].get()
    } else {
        // WA and Inc back to back in one pooled buffer; LT bound at r0 is not stored (see
        // `lt_pair_rounds`). Padding-aware: the entries up to the tail's pairs, rounded up to
        // TAIL_PAD (those of tail pairs hold the tail's values, from the trace like the others).
        let live = stored(pairs, half);
        let mut tabs: Vec<K> = crate::runtime::pool::storage(2 * live);
        let c = chunk_len(live / 2) * 2;
        let nt = crate::subprotocols::sumcheck::streams(2 * live);
        let (tb, tc) = tabs.spare_capacity_mut()[..2 * live].split_at_mut(live);
        let coeffs = tb
            .par_chunks_mut(c)
            .zip(tc.par_chunks_mut(c))
            .enumerate()
            .map(|(k, (ob, oc))| {
                let mut acc = Cubic::zero();
                for i in (0..ob.len()).step_by(2) {
                    let j = k * c + i;
                    let ([a0, b0, c0], [a1, b1, c1]) = (bound(2 * j), bound(2 * j + 2));
                    for (o, x) in [(&mut *ob, [b0, b1]), (&mut *oc, [c0, c1])] {
                        x[0].write_to(&mut o[i], nt);
                        x[1].write_to(&mut o[i + 1], nt);
                    }
                    acc.add(a0, a1, b0, b1, c0, c1);
                }
                crate::field::simd::stream_fence();
                acc.get()
            })
            .reduce(|| [zero(); 4], merge4);
        // SAFETY: the chunks partition the two tables' slots and each wrote all of its slots.
        unsafe { tabs.set_len(2 * live) };
        // LT(r0, r_t[0]).
        let lt0 = (one() + r0) * r_t[0];
        // WA of a tail pair bound at r0: its address's eq weight (unused without a tail).
        let wa_tail = eq_k.at(addr(t - 1));
        lt_pair_rounds(tr, tabs, half, live, wa_tail, coeffs, grind, &mut r_val, r_t, lt0)[1]
    };
    ph.mark("rounds");
    (r_val, wa_r)
}

/// Verifier of the Val evaluation given v_p = Val_p(r_k, r_t) - M0_p(r_k) per value point.
pub(crate) fn verify_val_eval<V: VerifierTr + ?Sized>(tr: &mut V, r_t: &[K], v: &[K]) -> Result<ValEval> {
    tr.check_grind(grind_bits(GAMMA_LOSS))?;
    let beta = tr.challenges(v.len());
    let claim = beta.iter().zip(v).fold(zero(), |acc, (&b, &x)| acc + b * x);
    let (r_val, fin) = verify_rounds(tr, claim, r_t.len(), 3, grind_bits(VAL_LOSS))?;
    let wa_r = tr.recv(1)?[0];
    let inc = tr.recv(v.len())?;
    let incb = beta.iter().zip(&inc).fold(zero(), |acc, (&b, &x)| acc + b * x);
    if fin != lt_eval(&r_val, r_t) * wa_r * incb {
        return Err(crate::protocol::Error::Reject("Twist Val evaluation final identity"));
    }
    Ok(ValEval { r_val, addr: wa_r, inc })
}

#[cfg(test)]
mod sparse_tests {
    use super::*;
    use crate::protocol::{jt, TestRng};

    #[test]
    fn sparse_val_messages_match_the_table_folds() {
        let mut rng = TestRng(314);
        let (rk, rt) = (rng.ks(7), rng.ks(9));
        let eq = EqSplit::new(&rk);
        let f = WordFold::at(&rng.ks(6));
        let idle = eq.at(4);
        for indices in [vec![], vec![511], vec![1, 2, 3, 190, 191, 420]] {
            let mut addr = vec![4; 512];
            let mut inc = vec![0; 512];
            let mut entries = Vec::new();
            for (j, &u) in indices.iter().enumerate() {
                addr[u] = if j % 3 == 0 { 4 } else { rng.next_u64() as usize & 127 };
                inc[u] = if j % 3 == 1 { 0 } else { rng.next_u64() };
                entries.push((u, [idle + eq.at(addr[u]), f.fold(inc[u])]));
            }
            let (mut a, mut b) = (jt::prover(b"sparse-val"), jt::prover(b"sparse-val"));
            let sparse = sparse_val_rounds(&mut a, &rt, idle, entries);
            let dense = val_rounds(&mut b, &rk, &rt, &|i| addr[i], &|i| inc[i], &f, 512, &mut Phases::new("test"));
            assert_eq!(sparse, dense);
            assert_eq!(a.narg(), b.narg());
        }
    }
}
