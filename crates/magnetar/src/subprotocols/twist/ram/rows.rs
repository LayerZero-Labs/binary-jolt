//! The RAM Twist's cycle rows built from the replayed trace (`sparse::Source`): the first cycle rounds' messages,
//! the dense products' sums and the first stored level, without storing a lower level.
//!
//! A row of level i is a block of B = 2^i cycles bound at r, with weights w_c = eq(r, c). Its entries are the live
//! cells the block accesses, by column:
//!   ra(k) = sum_{c accessing k} w_c,
//!   Val_q(k) = fold_q(k's word at the block start) + sum_{c writing k} S_c fold_q(inc_c),  S_c = sum_{c' > c} w_c',
//! (fold_q is F2-linear and Val changes only at writes), prev the word at the block start and next the word at its
//! end. A cell is indexed by its rank in its replay chunk ([`super::Replay::rank`]), so a pass over blocks of at
//! most [`CHUNK`] aligned cycles finds a cycle's cell without hashing and visits a block's cells in column order by
//! sorting their ranks. Zero cells (never live) are left out, as in the stored levels.
//!
//! The dense products (`sparse::RamProducts`: the increment folded at r_o times the protected mask and times the
//! output weight) are rows of the same blocks: sum_c w_c of each cycle's values. A virtual round's pass adds their
//! pair sums; the first stored level hands over their rows.

use super::{LiveCycles, CHUNK};
use crate::field::eq::eq_table;
use crate::field::simd::{Mul, Wide, V};
use crate::protocol::{one, zero, K};
use crate::subprotocols::twist::chunk_len;
use crate::subprotocols::twist::sparse::{CycleMajor, Level, Meta, MultiFold, Segment, Sink, Source, SplitEq, TailRow};
use rayon::prelude::*;
use std::sync::Mutex;

/// The public functions of a cell that the dense products multiply the increments by: the protected mask and the
/// output weight.
pub(crate) struct CellFns<'a> {
    /// Sorted disjoint half-open intervals of protected cells.
    pub protected: &'a [(u64, u64)],
    /// The output weight of cell `k_out + i` is `weights[i]`; every other cell's is 0.
    pub k_out: u64,
    pub weights: &'a [K],
}

impl CellFns<'_> {
    #[inline(always)]
    pub fn protected(&self, a: u32) -> bool {
        let k = a as u64;
        self.protected.iter().any(|&(x, y)| x <= k && k < y)
    }

    #[inline(always)]
    pub fn weight(&self, a: u32) -> Option<K> {
        (a as u64).checked_sub(self.k_out).and_then(|i| self.weights.get(i as usize)).copied()
    }
}

/// The trace as a [`Source`] of the RAM layout (one address slot, value slots at rho1_o and rho2_o, terms
/// (0, 0, 0) and (1, 0, 1)) with the dense products at eq point 2.
pub(crate) struct Rows<'a> {
    addr: &'a [u32],
    inc: &'a [u64],
    /// The replay's columns, for the cycles up to the halted tail's first (included): the word at the cycle's cell
    /// before it and the cell's rank in its chunk.
    prev: &'a [u64],
    rank: &'a [u16],
    live: &'a LiveCycles,
    /// Padding-aware: every cycle from `tail` on reads the last cycle's address, holding `tail_word`, with a zero
    /// increment (`addr.len()` without such a run).
    tail: usize,
    tail_word: u64,
    /// The folds at the two value points.
    values: &'a MultiFold,
    /// The folds at the two value points and at r_o (the products' increment), for a write.
    writes: &'a MultiFold,
    fns: &'a CellFns<'a>,
    /// Whether some cycle writes (else every product vanishes).
    any_store: bool,
    /// The level first stored (the virtual rounds' count): its rows' entry counts, recorded by the last virtual
    /// round's pass, for the rows before the tail's.
    stored: usize,
    counts: Mutex<Vec<u32>>,
}

impl<'a> Rows<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        addr: &'a [u32],
        inc: &'a [u64],
        prev: &'a [u64],
        rank: &'a [u16],
        live: &'a LiveCycles,
        tail: usize,
        tail_word: u64,
        values: &'a MultiFold,
        writes: &'a MultiFold,
        fns: &'a CellFns<'a>,
        any_store: bool,
        stored: usize,
    ) -> Self {
        let t = addr.len();
        assert!(t.is_power_of_two() && inc.len() == t && tail <= t);
        assert!(prev.len() == rank.len() && prev.len() == (tail + 1).min(t), "the replay reaches the tail's first cycle");
        assert!(values.slots() == 2 && writes.slots() == 3);
        assert!(stored >= 1 && 1 << stored <= CHUNK.min(t), "a stored level's rows lie within a replay chunk");
        Rows { addr, inc, prev, rank, live, tail, tail_word, values, writes, fns, any_store, stored, counts: Mutex::new(Vec::new()) }
    }

    /// The word at addr[u] before cycle u.
    #[inline(always)]
    fn prev(&self, u: usize) -> u64 {
        if u < self.prev.len() {
            self.prev[u]
        } else {
            self.tail_word
        }
    }

    /// The rank of cycle u's cell in its chunk. A cycle past the replayed ones is the halted tail's, at the last
    /// replayed cycle's cell; every block that holds it holds that cycle too, so they share a chunk.
    #[inline(always)]
    fn rank(&self, u: usize) -> usize {
        self.rank[u.min(self.rank.len() - 1)] as usize
    }

    #[inline(always)]
    fn value(&self, w: u64) -> [K; 2] {
        if w == 0 {
            [zero(); 2]
        } else {
            self.values.fold::<2>(w)
        }
    }

    /// The products' row of the halted tail's cycles: a zero increment, the mask and weight of the last cell.
    fn padding(&self) -> [K; 3] {
        let a = self.addr[self.addr.len() - 1];
        [zero(), if self.fns.protected(a) { one() } else { zero() }, self.fns.weight(a).unwrap_or_else(zero)]
    }

    /// The tail row's entry: the last cell if it is live (ra 1, the folded tail word).
    fn tail_entry(&self) -> Option<(Meta, [K; 2])> {
        let last = self.addr.len() - 1;
        self.live.get(last).then(|| (Meta { prev: self.tail_word, next: self.tail_word, col: self.addr[last] }, self.value(self.tail_word)))
    }
}

pub(crate) struct RowsLevel<'a> {
    src: &'a Rows<'a>,
    block: usize,
    /// w_c, and as multipliers.
    w: Vec<K>,
    weight: Vec<Mul>,
    /// S_c = sum_{c' > c} w_c' as multipliers (zero at the block's last cycle).
    suffix: Vec<Mul>,
    /// The products' pair sums of this round, from the message's pass ([`Level::product_sums`]).
    sums: Mutex<Option<[K; 6]>>,
}

impl Source for Rows<'_> {
    type Level<'s>
        = RowsLevel<'s>
    where
        Self: 's;

    fn level(&self, r: &[K]) -> RowsLevel<'_> {
        let w = eq_table(r);
        let block = w.len();
        assert!(block <= CHUNK && block <= self.addr.len());
        let mut suffix = vec![Mul::new(zero()); block];
        let mut acc = zero();
        for c in (0..block).rev() {
            suffix[c] = Mul::new(acc);
            acc += w[c];
        }
        let weight = w.iter().map(|&x| Mul::new(x)).collect();
        RowsLevel { src: self, block, w, weight, suffix, sums: Mutex::new(None) }
    }

    /// The passes weigh their pairs by split eq weights: no table of every pair's weight.
    fn split_eq(&self) -> bool {
        true
    }
}

/// A cell's sums over a walk of H consecutive blocks (H = 2: a pair of rows; H = 1: one row).
#[derive(Clone, Copy)]
struct Cell<const H: usize> {
    col: u32,
    /// The word at the walk's start (the word before the cell's first access in it).
    first: u64,
    seen: [bool; H],
    ra: [K; H],
    /// The XOR of the cell's increments in each block.
    xinc: [u64; H],
    /// The write terms sum S_c fold_q(inc_c) per block and value slot.
    wv: [[V; 2]; H],
}

/// A task's state for walks: rank -> 1 + index into `cells` (0: not in this walk), the walk's cells and their
/// ranks.
struct Scratch<const H: usize> {
    local: Vec<u16>,
    cells: Vec<Cell<H>>,
    ranks: Vec<u16>,
}

impl<const H: usize> Scratch<H> {
    fn new() -> Self {
        Scratch { local: vec![0; CHUNK], cells: Vec::new(), ranks: Vec::new() }
    }
}

/// The products' row sums of one block: (sum_c w_c fold_ro(inc_c), sum_c w_c mask_c, sum_c w_c weight_c).
type ProductRow = [K; 3];

impl RowsLevel<'_> {
    /// Walk the H blocks from cycle `start`: every live cycle's cell in `sc` (its ranks sorted on return), and each
    /// block's increment row sum (sum_c w_c fold_ro(inc_c)) in `pinc` when given. Only live cycles are visited: a
    /// zero cell is never incremented. Returns whether a cycle writes.
    #[inline(always)]
    fn walk<const H: usize>(&self, start: usize, sc: &mut Scratch<H>, mut pinc: Option<&mut [K; H]>) -> bool {
        let (b, s) = (self.block, self.src);
        for &r in &sc.ranks {
            sc.local[r as usize] = 0;
        }
        sc.ranks.clear();
        sc.cells.clear();
        let mut wrote = false;
        for h in 0..H {
            let base = start + h * b;
            let mut acc = Wide::zero();
            let mut from = base;
            while let Some(u) = s.live.next(from, base + b) {
                from = u + 1;
                let c = u - base;
                let (a, x) = (s.addr[u], s.inc[u]);
                let r = s.rank(u);
                let li = match sc.local[r] {
                    0 => {
                        sc.cells.push(Cell { col: a, first: s.prev(u), seen: [false; H], ra: [zero(); H], xinc: [0; H], wv: [[V::zero(); 2]; H] });
                        sc.local[r] = sc.cells.len() as u16;
                        sc.ranks.push(r as u16);
                        sc.cells.len() - 1
                    }
                    l => l as usize - 1,
                };
                let cell = &mut sc.cells[li];
                cell.seen[h] = true;
                cell.ra[h] += self.w[c];
                if x != 0 {
                    wrote = true;
                    cell.xinc[h] ^= x;
                    let f = s.writes.fold::<3>(x);
                    if c + 1 < b {
                        for (wv, &fq) in cell.wv[h].iter_mut().zip(&f[..2]) {
                            *wv = wv.add(self.suffix[c].mul(V::of(fq)));
                        }
                    }
                    acc.madd(&self.weight[c], V::of(f[2]));
                }
            }
            if let Some(p) = pinc.as_deref_mut() {
                p[h] = acc.get();
            }
        }
        sc.ranks.sort_unstable();
        wrote
    }

    /// The block from cycle `start`'s mask and output row sums (sum_c w_c mask_c, sum_c w_c weight_c), by runs of
    /// equal addresses (a run adds its eq mass once).
    #[inline(always)]
    fn masks(&self, start: usize) -> [K; 2] {
        let s = self.src;
        let (mut sums, mut a, mut run) = ([zero(); 2], s.addr[start], self.w[0]);
        let flush = |a: u32, run: K, sums: &mut [K; 2]| {
            if s.fns.protected(a) {
                sums[0] += run;
            }
            if let Some(wt) = s.fns.weight(a) {
                sums[1] += run * wt;
            }
        };
        for c in 1..self.block {
            let x = s.addr[start + c];
            if x != a {
                flush(a, run, &mut sums);
                (a, run) = (x, zero());
            }
            run += self.w[c];
        }
        flush(a, run, &mut sums);
        sums
    }

    /// The pair sums of rows (2m, 2m + 1) for the two terms (lane q: value slot q's S0, S1, S_inf), their
    /// products' rows, and the pair's cell count. Walks the pair's 2B cycles.
    #[inline(always)]
    fn pair_sums(&self, m: usize, sc: &mut Scratch<2>) -> ([[K; 3]; 2], [ProductRow; 2], usize) {
        let (s, b) = (self.src, self.block);
        let mut pinc = [zero(); 2];
        // Without a write both increments are 0: the products vanish whatever the masks.
        let rows = if self.walk::<2>(2 * m * b, sc, Some(&mut pinc)) {
            let ([m0, o0], [m1, o1]) = (self.masks(2 * m * b), self.masks((2 * m + 1) * b));
            [[pinc[0], m0, o0], [pinc[1], m1, o1]]
        } else {
            [[zero(); 3]; 2]
        };
        let mut acc = [[Wide::zero(); 3]; 2];
        for &r in &sc.ranks {
            let cell = &sc.cells[sc.local[r as usize] as usize - 1];
            let f0 = s.value(cell.first);
            let mut f1 = f0;
            if cell.xinc[0] != 0 {
                let d = s.values.fold::<2>(cell.xinc[0]);
                f1 = [f0[0] + d[0], f0[1] + d[1]];
            }
            for q in 0..2 {
                let (ve, vo) = (V::of(f0[q]).add(cell.wv[0][q]), V::of(f1[q]).add(cell.wv[1][q]));
                let (re, ro) = (V::of(cell.ra[0]), V::of(cell.ra[1]));
                if cell.seen[0] {
                    acc[q][0].madd2(re, ve);
                }
                if cell.seen[1] {
                    acc[q][1].madd2(ro, vo);
                }
                acc[q][2].madd2(re.add(ro), ve.add(vo));
            }
        }
        (acc.map(|a| a.map(Wide::get)), rows, sc.ranks.len())
    }

    /// Round 0's pair sums (one cycle per row), in closed form: S0 = fold_q(p0), S1 = fold_q(p1) and S_inf =
    /// fold_q(inc0) if the two cycles access different cells (else 0); zero cells hold word 0 and no increment, so
    /// they add 0 without a liveness test. Also the products' rows and the pair's live cell count. The masks are
    /// looked up only for a pair that writes.
    #[inline(always)]
    fn pair_sums_one(&self, m: usize) -> ([[K; 3]; 2], [ProductRow; 2], usize) {
        let s = self.src;
        let (u0, u1) = (2 * m, 2 * m + 1);
        let (a0, a1) = (s.addr[u0], s.addr[u1]);
        let (f0, f1) = (s.value(s.prev(u0)), s.value(s.prev(u1)));
        let fold = |x: u64| if x == 0 { [zero(); 3] } else { s.writes.fold::<3>(x) };
        let (i0, i1) = (fold(s.inc[u0]), fold(s.inc[u1]));
        let row = |a: u32, i: [K; 3]| [i[2], if s.fns.protected(a) { one() } else { zero() }, s.fns.weight(a).unwrap_or_else(zero)];
        let prods = if s.inc[u0] != 0 || s.inc[u1] != 0 { [row(a0, i0), row(a1, i1)] } else { [[zero(); 3]; 2] };
        let (rows, cells) = if a0 == a1 {
            (std::array::from_fn(|q| [f0[q], f1[q], zero()]), s.live.get(u0) as usize)
        } else {
            (std::array::from_fn(|q| [f0[q], f1[q], i0[q]]), s.live.get(u0) as usize + s.live.get(u1) as usize)
        };
        (rows, prods, cells)
    }

    /// The live cells of row `row`, in column order (with `sc` holding their sums).
    fn row_cells(&self, row: usize, sc: &mut Scratch<1>) {
        self.walk::<1>(row * self.block, sc, None);
    }

    /// The products' sums of one pair from its rows (as `RamProducts::sums`): the protected ones (to be weighted by
    /// the pair's eq weight at point 2) and the output ones.
    #[inline(always)]
    fn product_pair(rows: &[ProductRow; 2]) -> ([K; 3], [K; 3]) {
        let ([i0, m0, o0], [i1, m1, o1]) = (rows[0], rows[1]);
        if i0 == zero() && i1 == zero() {
            return ([zero(); 3], [zero(); 3]);
        }
        ([i0 * m0, i1 * m1, (i0 + i1) * (m0 + m1)], [i0 * o0, i1 * o1, (i0 + i1) * (o0 + o1)])
    }
}

/// A task's sums over consecutive pairs, weighted by split eq weights per point: within a block of pairs sharing
/// m >> s, unreduced sums by the low weights; each block's sums scaled by its high weight when the block ends.
/// Field sums are exact, so the totals are the per-pair weighted sums'.
struct Weighted<'e, const P: usize> {
    e: [&'e SplitEq; P],
    lo: [&'e [Mul]; P],
    h: usize,
    block: [[Wide; 3]; P],
    total: [[K; 3]; P],
}

impl<'e, const P: usize> Weighted<'e, P> {
    fn new(e: [&'e SplitEq; P], lo: [&'e [Mul]; P], first: usize) -> Self {
        Weighted { e, lo, h: first >> e[0].s, block: [[Wide::zero(); 3]; P], total: [[zero(); 3]; P] }
    }

    fn close(&mut self) {
        for j in 0..P {
            for x in 0..3 {
                self.total[j][x] += self.e[j].hi[self.h] * self.block[j][x].get();
            }
        }
        self.block = [[Wide::zero(); 3]; P];
    }

    /// Add pair m's sums per point.
    #[inline(always)]
    fn add(&mut self, m: usize, v: [[K; 3]; P]) {
        let s = self.e[0].s;
        if m >> s != self.h {
            self.close();
            self.h = m >> s;
        }
        let l = m & ((1 << s) - 1);
        for ((block, lo), vj) in self.block.iter_mut().zip(&self.lo).zip(&v) {
            for (acc, &x) in block.iter_mut().zip(vj) {
                acc.madd(&lo[l], V::of(x));
            }
        }
    }

    fn finish(mut self) -> [[K; 3]; P] {
        self.close();
        self.total
    }
}

impl Level for RowsLevel<'_> {
    fn count(&self, row: usize) -> usize {
        let mut sc = Scratch::<1>::new();
        self.row_cells(row, &mut sc);
        sc.ranks.len()
    }

    fn row<W: Sink>(&self, row: usize, w: &mut W) {
        let mut sc = Scratch::<1>::new();
        self.push_row(row, &mut sc, w);
    }

    /// The pair sums of every pair of rows from the trace, weighted from full eq tables (as split weights with
    /// every weight high).
    fn message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]> {
        let split: Vec<SplitEq> = e.iter().map(|x| SplitEq { s: 0, lo: vec![one()], hi: x.clone() }).collect();
        self.message_split(terms, &split, s1)
    }

    /// One pass over the pairs of rows before the tail's ([`Self::pair_sums`], or the closed form of round 0): the
    /// two terms' sums weighted by eq points 0 and 1, the products' protected sums by point 2 and their output sums
    /// unweighted (kept for [`Level::product_sums`]). The tail's pairs (two equal rows) add their eq mass times
    /// (X, X, 0), X the tail cell's ra Val, and no product. The last virtual round records its pairs' cell counts,
    /// the first stored level's row counts.
    fn message_split(&self, terms: &[(usize, usize, usize)], e: &[SplitEq], _s1: bool) -> Vec<[K; 3]> {
        assert!(terms == [(0, 0, 0), (1, 0, 1)] && e.len() == 3, "the RAM layout");
        let (b, src) = (self.block, self.src);
        let t = src.addr.len();
        let (all, live) = (t / (2 * b), src.tail.div_ceil(2 * b));
        assert!(e.iter().all(|x| x.len() == all && x.s == e[0].s));
        let record = 2 * b == 1 << src.stored;
        let lo: Vec<Vec<Mul>> = e.iter().map(|x| x.lo.iter().map(|&w| Mul::new(w)).collect()).collect();
        let ch = chunk_len(live.max(1));
        let parts: Vec<_> = (0..live.div_ceil(ch))
            .into_par_iter()
            .map(|k| {
                let (from, to) = (k * ch, ((k + 1) * ch).min(live));
                let mut acc = Weighted::<3>::new([&e[0], &e[1], &e[2]], [&lo[0], &lo[1], &lo[2]], from);
                let mut out = [zero(); 3];
                let mut counts = if record { vec![0u32; to - from] } else { Vec::new() };
                let mut sc = (b > 1).then(Scratch::<2>::new);
                // A pair without a live cycle adds nothing (zero cells: word 0, no increment) and has no cell.
                let mut u = 2 * b * from;
                while let Some(v) = src.live.next(u, 2 * b * to) {
                    let m = v / (2 * b);
                    u = 2 * b * (m + 1);
                    let (q, rows, cells) = match sc.as_mut() {
                        Some(sc) => self.pair_sums(m, sc),
                        None => self.pair_sums_one(m),
                    };
                    let (prot, output) = Self::product_pair(&rows);
                    for x in 0..3 {
                        out[x] += output[x];
                    }
                    acc.add(m, [q[0], q[1], prot]);
                    if record {
                        counts[m - from] = cells as u32;
                    }
                }
                (acc.finish(), out, counts)
            })
            .collect();
        let (mut g, mut out, mut counts) = ([[zero(); 3]; 3], [zero(); 3], Vec::new());
        for (p, o, c) in parts {
            for j in 0..3 {
                for x in 0..3 {
                    g[j][x] += p[j][x];
                }
            }
            for x in 0..3 {
                out[x] += o[x];
            }
            counts.extend(c);
        }
        if record {
            *src.counts.lock().unwrap() = counts;
        }
        if live < all {
            if let Some((_, f)) = src.tail_entry() {
                for q in 0..2 {
                    let v = e[q].suffix_mass(live) * f[q];
                    g[q][0] += v;
                    g[q][1] += v;
                }
            }
        }
        let [p0, p1, p2] = g[2];
        *self.sums.lock().unwrap() = Some([p0, p1, p2, out[0], out[1], out[2]]);
        vec![g[0], g[1]]
    }

    fn product_sums(&self) -> Option<[K; 6]> {
        Some(self.sums.lock().unwrap().take().expect("the products' sums come with the round's message"))
    }

    /// The products' rows of this level: one per row up to the one holding the halted tail's first cycle (the
    /// later rows are the padding row), each sum_c w_c of its cycles' rows. Without a write every increment row is
    /// 0, so every product is 0 whatever the masks: zero rows.
    fn product_rows(&self) -> Option<(Vec<[K; 3]>, [K; 3])> {
        let (b, src) = (self.block, self.src);
        let t = src.addr.len();
        let rows = (src.tail + 1).min(t).div_ceil(b);
        if !src.any_store {
            return Some((vec![[zero(); 3]; rows], [zero(); 3]));
        }
        let ch = chunk_len(rows).max(1);
        let out: Vec<[K; 3]> = (0..rows.div_ceil(ch))
            .into_par_iter()
            .flat_map_iter(|k| {
                let mut sc = Scratch::<1>::new();
                (k * ch..((k + 1) * ch).min(rows)).map(move |row| {
                    let mut pinc = [zero()];
                    self.walk::<1>(row * b, &mut sc, Some(&mut pinc));
                    let [mask, out] = self.masks(row * b);
                    [pinc[0], mask, out]
                })
            })
            .collect();
        Some((out, src.padding()))
    }

    /// Segments walk their rows with one scratch; the row counts come from the last virtual round's pass where
    /// it recorded them (the rows before the tail's).
    fn materialize_then<B: Send>(&self, rows: usize, stride: usize, after: impl Fn(usize, &Segment) -> B + Sync) -> (CycleMajor, Vec<B>) {
        let recorded = std::mem::take(&mut *self.src.counts.lock().unwrap());
        let recorded = if self.block == 1 << self.src.stored { recorded } else { Vec::new() };
        let count = |row: usize| recorded.get(row).map_or_else(|| self.count(row), |&c| c as usize);
        CycleMajor::build_with_then(rows, stride, count, |_| Scratch::<1>::new(), |sc, row, w| self.push_row(row, sc, w), after, self.tail())
    }

    /// Padding-aware: the rows from the halted tail's on are one entry at the tail's cell if it is live (ra 1, Val
    /// its folded word), else empty.
    fn tail(&self) -> Option<TailRow> {
        let src = self.src;
        let t = src.addr.len();
        let from = src.tail.div_ceil(self.block);
        (from < t / self.block).then(|| match src.tail_entry() {
            Some((meta, f)) => TailRow { from, ks: vec![one(), f[0], f[1]], meta: vec![meta] },
            None => TailRow { from, ks: Vec::new(), meta: Vec::new() },
        })
    }
}

impl RowsLevel<'_> {
    /// Push row `row`'s entries in column order.
    fn push_row<W: Sink>(&self, row: usize, sc: &mut Scratch<1>, w: &mut W) {
        let s = self.src;
        self.row_cells(row, sc);
        for &r in &sc.ranks {
            let cell = &sc.cells[sc.local[r as usize] as usize - 1];
            let f = s.value(cell.first);
            let val = [V::of(f[0]).add(cell.wv[0][0]).get(), V::of(f[1]).add(cell.wv[0][1]).get()];
            w.push(Meta { prev: cell.first, next: cell.first ^ cell.xinc[0], col: cell.col }, &[cell.ra[0]], &val);
        }
    }
}
