//! Register and RAM Twist (specs/binary-jolt README 5.6 and 5.7).
//!
//! Both reductions prove read (and, for registers, write) values against a memory whose cells
//! evolve only through committed increments:
//!
//!   Val(k, o, t) = M0(k, o) + sum_{t' < t} WA(k, t') Inc(o, t'),
//!
//! with k the address, o in {0,1}^6 the bit of a 64-bit word and t the cycle. A value point
//! nu in K^6 folds the word: Val_nu(k, t) = sum_o eq(nu, o) Val(k, o, t). Each Twist runs
//!
//! 1. read(/write) checking, batched over its input claims: n cycle rounds (degree 3), then the
//!    address rounds (degree 2), ending with the prover's values at (r_k, r_t);
//! 2. Val evaluation, batched over every distinct value point: n rounds (degree 3) of
//!    sum_{t'} LT(t', r_t) WA(r_k, t') Inc_nu(t'), ending at r'.
//!
//! The prover never materializes Val(k, t). The cycle rounds run on a cycle-major sparse matrix
//! ([`sparse`]): one entry per accessed (cycle, address), adjacent cycle rows merged as each
//! cycle variable binds, so the entry count never grows. The register Twist builds its first
//! rounds' row pairs directly from the trace and stores the matrix only from a higher level on
//! (`register::Rows`); the RAM Twist runs its first cycle round on the trace, keeps cells that
//! stay zero out of the matrix and runs its address rounds on the nonzero support (`ram`). The
//! register address rounds run on dense K-length vectors. The Val evaluation runs its first round
//! on the trace, then on T/2-length tables, binding and computing the next message in one pass.
//! Round messages take q(1) from per-point claims (Gruen) when the input claims are given; the values sent are
//! the same as computing q(1) from the tables, so with a wrong input claim the proof fails a
//! later check instead of the first one.

pub(crate) mod kind1;
pub mod ram;
pub mod register;
pub(crate) mod sparse;

use crate::eq::{eq_table, eq_table_par};
use crate::protocol::{grind_bits, one, prove_round, verify_rounds, zero, ProverTr, Result, VerifierTr, K};
use crate::simd::{mul, Mul, Wide, V};
use rayon::prelude::*;

/// Variables of a 64-bit word: value points live in K^6.
pub const WORD_VARS: usize = 6;

/// Interactive losses per challenge site (fiat-shamir.md, rows 5.6/5.7).
pub(crate) const GAMMA_LOSS: u64 = 1;
pub(crate) const CYCLE_LOSS: u64 = 3;
pub(crate) const ADDRESS_LOSS: u64 = 2;
pub(crate) const VAL_LOSS: u64 = 3;

/// The claims a Twist hands on, and the points it ended at (for the caller and for oracles).
#[derive(Clone, Debug, PartialEq)]
pub struct TwistOutput {
    /// Mosaic claims (Inc components; PI for RAM).
    pub mosaic: Vec<crate::protocol::Claim>,
    /// Address claims for the product trees (stage 9).
    pub addr: Vec<crate::protocol::EqAddrClaim>,
    /// Cycle point of read/write checking.
    pub r_t: Vec<K>,
    /// Address point of read/write checking.
    pub r_k: Vec<K>,
    /// Cycle point of the Val evaluation.
    pub r_val: Vec<K>,
    /// Val_nu(r_k, r_t) for every distinct value point, in input order, as the prover sent them.
    pub val: Vec<K>,
}

/// Phase timer, printed when BINARY_JOLT_TWIST_TRACE is set (benchmarks only).
pub(crate) struct Phases {
    on: bool,
    start: std::time::Instant,
    name: &'static str,
}

impl Phases {
    pub fn new(name: &'static str) -> Self {
        Phases { on: std::env::var_os("BINARY_JOLT_TWIST_TRACE").is_some(), start: std::time::Instant::now(), name }
    }
    pub fn mark(&mut self, phase: &str) {
        if self.on {
            eprintln!("[{}] {phase}: {:.4}s", self.name, self.start.elapsed().as_secs_f64());
            self.start = std::time::Instant::now();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Words and points
// ---------------------------------------------------------------------------------------------

/// Byte tables folding a 64-bit word against 64 weights: fold(w) = sum_o weight_o bit_o(w).
pub(crate) struct WordFold {
    tables: Vec<[K; 256]>,
}

impl WordFold {
    pub fn new(weights: &[K]) -> Self {
        assert_eq!(weights.len(), 64);
        let tables = (0..8)
            .map(|g| {
                let mut t = [zero(); 256];
                for bit in 0..8 {
                    let step = 1usize << bit;
                    for m in 0..step {
                        t[m + step] = t[m] + weights[8 * g + bit];
                    }
                }
                t
            })
            .collect();
        WordFold { tables }
    }

    /// Folding by eq(nu, .) for a value point nu in K^6.
    pub fn at(nu: &[K]) -> Self {
        assert_eq!(nu.len(), WORD_VARS);
        Self::new(&eq_table(nu))
    }

    /// Folding by sum_p beta_p eq(nu_p, .).
    pub fn combined(nus: &[&[K]], betas: &[K]) -> Self {
        assert_eq!(nus.len(), betas.len());
        let mut w = vec![zero(); 64];
        for (nu, &b) in nus.iter().zip(betas) {
            for (x, e) in w.iter_mut().zip(eq_table(nu)) {
                *x += b * e;
            }
        }
        Self::new(&w)
    }

    #[inline(always)]
    pub fn fold(&self, w: u64) -> K {
        // Zero words (no access, idle values) read only the zero entries.
        if w == 0 {
            return zero();
        }
        let t = &self.tables;
        (t[0][(w & 0xff) as usize] + t[1][((w >> 8) & 0xff) as usize])
            + (t[2][((w >> 16) & 0xff) as usize] + t[3][((w >> 24) & 0xff) as usize])
            + ((t[4][((w >> 32) & 0xff) as usize] + t[5][((w >> 40) & 0xff) as usize])
                + (t[6][((w >> 48) & 0xff) as usize] + t[7][(w >> 56) as usize]))
    }
}

/// eq(r, a) for every integer a < 2^len(r) (bit i of a against r_i), without a table of 2^len(r)
/// entries above [`EqSplit::DENSE_VARS`] variables: eq(r, a) = eq(r_lo, a_lo) eq(r_hi, a_hi) from
/// two tables of about 2^(len(r)/2) entries (jolt.md J6.5: the Val evaluation's dense eq(r_k, .) is
/// 64 GiB at L = 32). Field products are exact, so every value is the dense table's. For a point
/// whose high coordinates are Boolean (the Jolt mode's final-RAM point (r_f ‖ c)) the high table is the
/// indicator of c.
pub(crate) struct EqSplit {
    /// Low variables (all of them when `hi` is empty).
    s: usize,
    lo: Vec<K>,
    /// Empty: `lo` is the dense table.
    hi: Vec<K>,
}

impl EqSplit {
    /// Up to this many variables the table is dense (64 KiB).
    pub const DENSE_VARS: usize = 12;

    pub fn new(r: &[K]) -> Self {
        if r.len() <= Self::DENSE_VARS {
            return EqSplit { s: r.len(), lo: eq_table(r), hi: Vec::new() };
        }
        let s = r.len() / 2;
        EqSplit { s, lo: eq_table(&r[..s]), hi: eq_table(&r[s..]) }
    }

    #[inline(always)]
    pub fn at(&self, a: usize) -> K {
        if self.hi.is_empty() {
            self.lo[a]
        } else {
            self.lo[a & ((1 << self.s) - 1)] * self.hi[a >> self.s]
        }
    }
}

/// eq(r, x) for an integer x read as len(r) bits, low bit first. O(len(r)).
pub fn eq_int(r: &[K], x: u64) -> K {
    r.iter().enumerate().fold(one(), |acc, (i, &ri)| acc * if (x >> i) & 1 == 1 { ri } else { one() + ri })
}

/// Split a claim point into (word point, cycle point).
pub(crate) fn split_point(point: &[K]) -> (&[K], &[K]) {
    point.split_at(WORD_VARS)
}

/// sum_t eq(r, t) fold_q(word(t)) over t in {0,1}^len(r), for every value slot of `mf` (one
/// combined lookup per word).
///
/// Padding-aware: the words are 0 from `live` on (a halted tail's increments; `live` = 2^len(r)
/// without one), and the blocks from there on are not read.
pub(crate) fn word_mle_multi(r: &[K], word: impl Fn(usize) -> u64 + Sync, mf: &sparse::MultiFold, live: usize) -> Vec<K> {
    fn run<const NQ: usize>(r: &[K], word: &(impl Fn(usize) -> u64 + Sync), mf: &sparse::MultiFold, live: usize) -> Vec<K> {
        let lo_vars = r.len() / 2;
        let lo = eq_table(&r[..lo_vars]);
        let hi = eq_table_par(&r[lo_vars..]);
        let width = lo.len();
        let sum = hi[..live.div_ceil(width)]
            .par_iter()
            .enumerate()
            .map(|(h, &eh)| {
                // Unreduced in registers over the block, one reduction per slot.
                let mut acc = [Wide::zero(); NQ];
                for (l, &el) in lo.iter().enumerate() {
                    let w = word(h * width + l);
                    if w != 0 {
                        let f = mf.fold::<NQ>(w);
                        let m = Mul::new(el);
                        for q in 0..NQ {
                            acc[q].madd(&m, V::of(f[q]));
                        }
                    }
                }
                acc.map(|a| eh * a.get())
            })
            .reduce(|| [zero(); NQ], |a, b| std::array::from_fn(|q| a[q] + b[q]));
        sum.to_vec()
    }
    match mf.slots() {
        1 => run::<1>(r, &word, mf, live),
        2 => run::<2>(r, &word, mf, live),
        3 => run::<3>(r, &word, mf, live),
        4 => run::<4>(r, &word, mf, live),
        _ => {
            let folds: Vec<WordFold> = (0..mf.slots()).map(|q| mf.slot(q)).collect();
            word_mle(r, word, &folds.iter().collect::<Vec<_>>())
        }
    }
}

/// sum_t eq(r, t) fold_j(word(t)) over t in {0,1}^len(r), for every fold j.
pub(crate) fn word_mle(r: &[K], word: impl Fn(usize) -> u64 + Sync, folds: &[&WordFold]) -> Vec<K> {
    let lo_vars = r.len() / 2;
    let lo = eq_table(&r[..lo_vars]);
    let hi = eq_table_par(&r[lo_vars..]);
    let width = lo.len();
    let nf = folds.len();
    hi.par_iter()
        .enumerate()
        .map(|(h, &eh)| {
            let mut acc = vec![zero(); nf];
            for (l, &el) in lo.iter().enumerate() {
                let w = word(h * width + l);
                for (a, f) in acc.iter_mut().zip(folds) {
                    *a += el * f.fold(w);
                }
            }
            acc.into_iter().map(|a| eh * a).collect::<Vec<K>>()
        })
        .reduce(|| vec![zero(); nf], |a, b| a.iter().zip(&b).map(|(&x, &y)| x + y).collect())
}

// ---------------------------------------------------------------------------------------------
// LT
// ---------------------------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------------------------
// Dense sumchecks
// ---------------------------------------------------------------------------------------------

/// Pairs per parallel task.
pub(crate) fn chunk_len(items: usize) -> usize {
    items.div_ceil(rayon::current_num_threads() * 8).max(64)
}

/// Fold the low variable of a dense table at r.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
pub(crate) fn fold_low(v: &[K], r: K) -> Vec<K> {
    let m = Mul::new(r);
    crate::pool::collect(v.len() / 2, |j| m.fold_at(v, 2 * j).get())
}

/// Fold the low variable of a dense table at r.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub(crate) fn fold_low(v: &[K], r: K) -> Vec<K> {
    crate::sumcheck::folded(v, r)
}

/// Fold a dense table in place of the old one (returned to the table pool).
pub(crate) fn fold_table(v: &mut Vec<K>, r: K) {
    let out = fold_low(v, r);
    crate::pool::give(std::mem::replace(v, out));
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
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[derive(Clone, Copy)]
struct Cubic4([crate::simd::Wide4; 4]);

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
impl Cubic4 {
    #[inline(always)]
    fn zero() -> Self {
        Cubic4([crate::simd::Wide4::zero(); 4])
    }

    #[inline(always)]
    fn add(&mut self, a0: crate::simd::V4, a1: crate::simd::V4, b0: crate::simd::V4, b1: crate::simd::V4, c0: crate::simd::V4, c1: crate::simd::V4) {
        use crate::simd::{mul4, Mul4};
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

/// The cubic of one pair in field arithmetic (test oracle of [`Cubic`]).
#[cfg(test)]
fn cubic_oracle(a0: K, a1: K, b0: K, b1: K, c0: K, c1: K) -> [K; 4] {
    // Coefficients of prod over (x0, x1) of (x0 + (x0 + x1) X), schoolbook.
    let mut p = vec![one()];
    for (x0, x1) in [(a0, a1), (b0, b1), (c0, c1)] {
        let mut q = vec![zero(); p.len() + 1];
        for (k, &c) in p.iter().enumerate() {
            q[k] += c * x0;
            q[k + 1] += c * (x0 + x1);
        }
        p = q;
    }
    p.try_into().unwrap()
}

/// Prover of sum_x a(x) b(x) c(x) over dense tables (degree 3, low variable first) in plain field
/// arithmetic: every round sends the full cubic computed from the tables, then folds them. Returns
/// the point and a, b, c there. (Test oracle of the Val evaluation, which runs its first round on
/// the trace and later rounds in `triple_rounds`.)
#[cfg(test)]
pub(crate) fn prove_triple<P: ProverTr + ?Sized>(tr: &mut P, tabs: [Vec<K>; 3], grind: u32) -> (Vec<K>, [K; 3]) {
    let mut cur = tabs;
    let len = cur[0].len();
    assert!(cur.iter().all(|t| t.len() == len) && len.is_power_of_two() && len >= 2);
    let mut point = Vec::new();
    while cur[0].len() > 1 {
        let half = cur[0].len() / 2;
        let [a, b, c] = &cur;
        let coeffs = (0..half).fold([zero(); 4], |s, j| merge4(s, cubic_oracle(a[2 * j], a[2 * j + 1], b[2 * j], b[2 * j + 1], c[2 * j], c[2 * j + 1])));
        let r = prove_round(tr, &coeffs, grind);
        point.push(r);
        for t in cur.iter_mut() {
            *t = (0..half).map(|j| t[2 * j] + r * (t[2 * j] + t[2 * j + 1])).collect();
        }
    }
    (point, cur.map(|t| t[0]))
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
    mut extra: Option<&mut dyn ValExtra>,
) -> [K; 3] {
    assert!(cur.len() == 2 * live && len.is_power_of_two() && len >= 2 && live <= len && (live == len || live.is_multiple_of(TAIL_PAD)));
    let n = y.len();
    // Table strides of the two buffers (each its stored length).
    let mut cs = live;
    let mut spare: Vec<K> = crate::pool::take(2 * live_next(live, len / 2));
    loop {
        if let Some(x) = extra.as_deref_mut() {
            add4(&mut coeffs, x.message());
        }
        let r = prove_round(tr, &coeffs, grind);
        point.push(r);
        if let Some(x) = extra.as_deref_mut() {
            x.bind(r);
        }
        let k = n - len.trailing_zeros() as usize;
        lt = lt_step(lt, r, y[k]);
        let half = len / 2;
        if half == 1 {
            let m = Mul::new(r);
            let out = [lt, m.fold_at(&cur, 0).get(), m.fold_at(&cur, cs).get()];
            crate::pool::give(cur);
            crate::pool::give(spare);
            return out;
        }
        let rest = LtRest::new(&y[k + 1..], lt);
        // The outputs from stored pairs, then the tail's values up to the next stored length.
        let (out, next) = (live / 2, live_next(live, half));
        let nt = crate::sumcheck::streams(2 * out);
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
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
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
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[allow(clippy::too_many_arguments)]
fn lt_pass(b: &[K], cc: &[K], ob: &mut [K], oc: &mut [K], base: usize, r: K, rest: &LtRest, nt: bool) -> [K; 4] {
    use crate::simd::{Mul4, V4};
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
        crate::simd::stream_fence();
    }
    s.get()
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

// ---------------------------------------------------------------------------------------------
// Val evaluation (shared by both Twists)
// ---------------------------------------------------------------------------------------------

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
    if crate::witness::dense_passes() {
        return len;
    }
    crate::eq::run_start(len, halted)
}

/// Prover of the Val evaluation (README 5.6 step 2, 5.7 step 2), from batching onwards:
///   sum_p beta_p (Val_p(r_k, r_t) - M0_p(r_k)) = sum_{t'} LT(t', r_t) WA(r_k, t') Inc_beta(t').
/// One beta per value point, in order. Sends WA(r_k, r') and Inc(nu_p, r') for every p.
#[cfg(test)]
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
    let (r_val, wa_r) = val_rounds(tr, r_k, r_t, &addr, &inc, &fold, None, tail, &mut ph);
    let folds: Vec<WordFold> = nus.iter().map(|nu| WordFold::at(nu)).collect();
    let incs = word_mle_multi(&r_val, &inc, &sparse::MultiFold::new(&folds.iter().collect::<Vec<_>>()), tail);
    ph.mark("inc values");
    tr.send(&[wa_r]);
    tr.send(&incs);
    ValEval { r_val, addr: wa_r, inc: incs }
}

/// A term of degree <= 3 that joins the Val evaluation's rounds (kind 1's final-RAM term): its round
/// polynomials are added to the triple product's before each round is sent.
pub(crate) trait ValExtra {
    /// The next round's polynomial, coefficients low first.
    fn message(&mut self) -> [K; 4];
    /// Binds the current low variable at r.
    fn bind(&mut self, r: K);
}

fn add4(a: &mut [K; 4], b: [K; 4]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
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
    mut extra: Option<&mut dyn ValExtra>,
    tail: usize,
    ph: &mut Phases,
) -> (Vec<K>, K) {
    let n = r_t.len();
    let t = 1usize << n;
    // eq(r_k, .) at the accessed addresses, factored above 2^12 addresses (never 2^L entries).
    let eq_k = EqSplit::new(r_k);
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
    assert!(tail <= t);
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
    let mut coeffs = coeffs;
    if let Some(x) = extra.as_deref_mut() {
        add4(&mut coeffs, x.message());
    }
    let r0 = prove_round(tr, &coeffs, grind);
    if let Some(x) = extra.as_deref_mut() {
        x.bind(r0);
    }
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
        let mut tabs: Vec<K> = crate::pool::storage(2 * live);
        let c = chunk_len(live / 2) * 2;
        let nt = crate::sumcheck::streams(2 * live);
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
                crate::simd::stream_fence();
                acc.get()
            })
            .reduce(|| [zero(); 4], merge4);
        // SAFETY: the chunks partition the two tables' slots and each wrote all of its slots.
        unsafe { tabs.set_len(2 * live) };
        // LT(r0, r_t[0]).
        let lt0 = (one() + r0) * r_t[0];
        // WA of a tail pair bound at r0: its address's eq weight (unused without a tail).
        let wa_tail = eq_k.at(addr(t - 1));
        lt_pair_rounds(tr, tabs, half, live, wa_tail, coeffs, grind, &mut r_val, r_t, lt0, extra)[1]
    };
    ph.mark("rounds");
    (r_val, wa_r)
}

/// kind 1's final-RAM term of the Val evaluation (J6.4, J6.5 step 2): coef * RA(fp, t') Inc_o(t'), degree 2,
/// with RA(fp, t') = eq(fp, addr(t')) for the point fp = (r_f ‖ c) ([`EqSplit`]) and Inc_o = fold_{r_o}(inc).
/// RA(fp, .) is not sparse (idle cycles read window word 0, inside the output block when c = 0), so the term is
/// dense, but no table of T entries is stored: the first `virt` rounds read the trace (a block of 2^i cycles bound
/// at the first i challenges is the eq-weighted sum of its cycles), and level `virt` is then stored as two tables
/// of T / 2^virt entries and folded.
pub(crate) struct FinalRam<'a, A, I> {
    coef: K,
    eq_f: EqSplit,
    fold: WordFold,
    addr: &'a A,
    inc: &'a I,
    n: usize,
    virt: usize,
    point: Vec<K>,
    /// RA(fp, .) and Inc_o bound at `point`, once stored.
    tabs: Option<(Vec<K>, Vec<K>)>,
}

impl<'a, A: Fn(usize) -> usize + Sync, I: Fn(usize) -> u64 + Sync> FinalRam<'a, A, I> {
    pub fn new(coef: K, fp: &[K], r_o: &[K], addr: &'a A, inc: &'a I, n: usize, virt: usize) -> Self {
        assert!(virt >= 1, "level 0 is read from the trace");
        FinalRam { coef, eq_f: EqSplit::new(fp), fold: WordFold::at(r_o), addr, inc, n, virt: virt.min(n), point: Vec::new(), tabs: None }
    }

    /// RA(fp, .) and Inc_o of the block of 2^w.len() cycles from `start`, bound at the weights w = eq(point, .).
    fn block(&self, start: usize, w: &[K]) -> (K, K) {
        let (mut ra, mut io) = (zero(), zero());
        for (off, &wo) in w.iter().enumerate() {
            let u = start + off;
            ra += wo * self.eq_f.at((self.addr)(u));
            let x = (self.inc)(u);
            if x != 0 {
                io += wo * self.fold.fold(x);
            }
        }
        (ra, io)
    }

    /// RA(fp, r') once every variable is bound.
    pub fn ra_value(&self) -> K {
        assert_eq!(self.point.len(), self.n);
        match &self.tabs {
            Some((ra, _)) => ra[0],
            None => self.block(0, &eq_table(&self.point)).0,
        }
    }
}

impl<A: Fn(usize) -> usize + Sync, I: Fn(usize) -> u64 + Sync> ValExtra for FinalRam<'_, A, I> {
    fn message(&mut self) -> [K; 4] {
        let i = self.point.len();
        let pairs = 1usize << (self.n - i - 1);
        let c = chunk_len(pairs);
        let [q0, q1, qi] = match &self.tabs {
            Some((ra, io)) => (0..pairs.div_ceil(c))
                .into_par_iter()
                .map(|k| {
                    let mut s = [zero(); 3];
                    for p in k * c..((k + 1) * c).min(pairs) {
                        let (a0, a1, b0, b1) = (ra[2 * p], ra[2 * p + 1], io[2 * p], io[2 * p + 1]);
                        s[0] += a0 * b0;
                        s[1] += a1 * b1;
                        s[2] += (a0 + a1) * (b0 + b1);
                    }
                    s
                })
                .reduce(|| [zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
            None => {
                let w = eq_table(&self.point);
                let bs = w.len();
                (0..pairs.div_ceil(c))
                    .into_par_iter()
                    .map(|k| {
                        let mut s = [zero(); 3];
                        for p in k * c..((k + 1) * c).min(pairs) {
                            let start = 2 * p * bs;
                            // A pair whose cycles all have a zero increment adds nothing.
                            if (start..start + 2 * bs).all(|u| (self.inc)(u) == 0) {
                                continue;
                            }
                            let ((a0, b0), (a1, b1)) = (self.block(start, &w), self.block(start + bs, &w));
                            s[0] += a0 * b0;
                            s[1] += a1 * b1;
                            s[2] += (a0 + a1) * (b0 + b1);
                        }
                        s
                    })
                    .reduce(|| [zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
            }
        };
        let k = self.coef;
        [k * q0, k * (q1 + q0 + qi), k * qi, zero()]
    }

    fn bind(&mut self, r: K) {
        self.point.push(r);
        let i = self.point.len();
        if let Some((ra, io)) = &mut self.tabs {
            fold_table(ra, r);
            fold_table(io, r);
        } else if i == self.virt && i < self.n {
            let w = eq_table(&self.point);
            let blocks = 1usize << (self.n - i);
            let (ra, io): (Vec<K>, Vec<K>) = (0..blocks).into_par_iter().map(|p| self.block(p << i, &w)).unzip();
            self.tabs = Some((ra, io));
        }
    }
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
mod tests {
    use super::*;
    use crate::protocol::{bits_point, jt, mle, TestRng};

    #[test]
    fn lt_matches_dense_definition() {
        let mut rng = TestRng(5);
        for n in 1..7 {
            let r = rng.ks(n);
            let table = lt_table(&r);
            for (x, &v) in table.iter().enumerate() {
                assert_eq!(v, lt_eval(&bits_point(x, n), &r));
            }
            // Boolean y: LT(x, y) = [x < y].
            for y in 0..1usize << n {
                let yt = bits_point(y, n);
                for x in 0..1usize << n {
                    let want = K::from_raw((x < y) as u128);
                    assert_eq!(lt_eval(&bits_point(x, n), &yt), want);
                }
            }
            // Multilinear in x: the table's MLE at a random x equals lt_eval.
            let x = rng.ks(n);
            assert_eq!(mle(&table, &x), lt_eval(&x, &r));
        }
    }

    /// EqSplit against the dense table, dense (<= 12 variables) and factored, and at a point with Boolean high
    /// coordinates (the Jolt mode's (r_f ‖ c)).
    #[test]
    fn eq_split_matches_the_dense_table() {
        let mut rng = TestRng(0xe9);
        for l in [0usize, 1, 7, 12, 13, 16, 19] {
            let mut r = rng.ks(l);
            for boolean_high in [false, true] {
                if boolean_high {
                    for (i, x) in r.iter_mut().enumerate().skip(l / 2) {
                        *x = if i % 3 == 0 { one() } else { zero() };
                    }
                }
                let (e, dense) = (EqSplit::new(&r), eq_table(&r));
                assert_eq!(e.hi.is_empty(), l <= EqSplit::DENSE_VARS);
                assert!(dense.iter().enumerate().all(|(a, &x)| e.at(a) == x), "l={l}");
            }
        }
    }

    /// The Val evaluation against the dense tables, with eq(r_k, .) dense (6 address variables) and factored
    /// (13 and 20), without and with a halted tail (`prove_val_eval_tail`, whose tail pairs read the factored
    /// table at the last address).
    #[test]
    fn val_eval_matches_the_dense_tables() {
        let mut rng = TestRng(13);
        for (n, lk, tailed) in [(1usize, 6usize, false), (2, 6, false), (5, 6, false), (9, 6, false), (12, 6, false), (9, 13, false), (12, 20, false), (9, 13, true), (12, 20, true)] {
            let t = 1usize << n;
            // With a tail: from t/2 + 3 on, the last cycle's address and zero increments.
            let tail = if tailed { t / 2 + 3 } else { t };
            let a_tail = (rng.next_u64() % (1 << lk)) as usize;
            let addr: Vec<usize> = (0..t).map(|u| if u >= tail { a_tail } else { (rng.next_u64() % (1 << lk)) as usize }).collect();
            let inc: Vec<u64> = (0..t).map(|u| if u < tail && rng.next_u64().is_multiple_of(4) { rng.next_u64() } else { 0 }).collect();
            let (r_k, r_t) = (rng.ks(lk), rng.ks(n));
            let nus = [rng.ks(6), rng.ks(6)];
            let nus: Vec<&[K]> = nus.iter().map(|x| x.as_slice()).collect();
            let mut p1 = jt::prover(b"val");
            let ve = prove_val_eval_tail(&mut p1, &r_k, &r_t, |u| addr[u], |u| inc[u], &nus, tail);
            // The dense prover: full tables, then prove_triple.
            let mut p2 = jt::prover(b"val");
            p2.grind(grind_bits(GAMMA_LOSS));
            let beta = p2.challenges(2);
            let (eq_k, fold) = (eq_table(&r_k), WordFold::combined(&nus, &beta));
            let tabs = [lt_table(&r_t), (0..t).map(|u| eq_k[addr[u]]).collect(), (0..t).map(|u| fold.fold(inc[u])).collect()];
            let (r_val, [_, wa_r, _]) = prove_triple(&mut p2, tabs, grind_bits(VAL_LOSS));
            let folds: Vec<WordFold> = nus.iter().map(|nu| WordFold::at(nu)).collect();
            let incs = word_mle(&r_val, |u| inc[u], &folds.iter().collect::<Vec<_>>());
            p2.send(&[wa_r]);
            p2.send(&incs);
            assert_eq!((ve.r_val, ve.addr, ve.inc), (r_val, wa_r, incs), "n={n} lk={lk} tail={tail}");
            assert_eq!(p1.narg(), p2.narg(), "n={n} lk={lk} tail={tail}");
        }
    }

    /// The Val evaluation with a halted tail (from every start: the first cycle, mid-table, at a
    /// pad edge, the last cycle, none) gives the dense passes' bytes and values.
    #[test]
    fn val_eval_with_a_tail_matches_dense() {
        let mut rng = TestRng(17);
        for n in [1usize, 2, 4, 5, 6, 9, 12] {
            let t = 1usize << n;
            let mut starts = vec![0, 1, t / 2, t / 2 + 1, t - 1, t, (t / 3) | 1];
            starts.extend([2 * TAIL_PAD, 2 * TAIL_PAD + 3, 6 * TAIL_PAD - 1].into_iter().filter(|&s| s <= t));
            for tail in starts {
                let a_tail = (rng.next_u64() % 64) as usize;
                let addr: Vec<usize> = (0..t).map(|u| if u >= tail { a_tail } else { (rng.next_u64() % 64) as usize }).collect();
                let inc: Vec<u64> = (0..t).map(|u| if u < tail && !rng.next_u64().is_multiple_of(3) { rng.next_u64() } else { 0 }).collect();
                let (r_k, r_t) = (rng.ks(6), rng.ks(n));
                let nus = [rng.ks(6), rng.ks(6)];
                let nus: Vec<&[K]> = nus.iter().map(|x| x.as_slice()).collect();
                let mut p1 = jt::prover(b"val-tail");
                let a = prove_val_eval_tail(&mut p1, &r_k, &r_t, |u| addr[u], |u| inc[u], &nus, tail);
                let mut p2 = jt::prover(b"val-tail");
                let b = prove_val_eval(&mut p2, &r_k, &r_t, |u| addr[u], |u| inc[u], &nus);
                assert_eq!((a.r_val, a.addr, a.inc), (b.r_val, b.addr, b.inc), "n={n} tail={tail}");
                assert_eq!(p1.narg(), p2.narg(), "n={n} tail={tail}");
            }
        }
    }

    #[test]
    fn cubic_sums_match_field_arithmetic() {
        let mut rng = TestRng(0xc0b);
        let mut acc = Cubic::zero();
        let mut want = [zero(); 4];
        for k in 0..100 {
            let mut x = rng.ks(6);
            if k % 7 == 0 {
                x[k % 6] = zero();
            }
            acc.add(V::of(x[0]), V::of(x[1]), V::of(x[2]), V::of(x[3]), V::of(x[4]), V::of(x[5]));
            want = merge4(want, cubic_oracle(x[0], x[1], x[2], x[3], x[4], x[5]));
            assert_eq!(acc.get(), want);
        }
        let v = rng.ks(64);
        let r = rng.k();
        let f = fold_low(&v, r);
        assert!((0..32).all(|j| f[j] == v[2 * j] + r * (v[2 * j] + v[2 * j + 1])));
    }

    #[test]
    fn word_fold_and_word_mle() {
        let mut rng = TestRng(9);
        let nu = rng.ks(6);
        let f = WordFold::at(&nu);
        let eq = eq_table(&nu);
        for _ in 0..20 {
            let w = rng.next_u64();
            let want = (0..64).filter(|o| (w >> o) & 1 == 1).fold(zero(), |a, o| a + eq[o]);
            assert_eq!(f.fold(w), want);
        }
        let words: Vec<u64> = (0..1 << 7).map(|_| rng.next_u64()).collect();
        let r = rng.ks(7);
        let table: Vec<K> = words.iter().map(|&w| f.fold(w)).collect();
        assert_eq!(word_mle(&r, |t| words[t], &[&f])[0], mle(&table, &r));
        assert_eq!(eq_int(&r, 77), crate::eq::eq_eval(&r, &bits_point(77, 7)));
    }
}
