//! The register Twist's cycle rows built from the trace (`sparse::Source`): the first cycle rounds'
//! messages and the first stored level, without storing a lower level.

use super::trace::{mask_of, CellSet, Trace, Walk, PORTS, SNAP_BITS, WRITE};
use super::CELLS;
use crate::field::eq::eq_table;
use crate::field::simd::{Mul, Wide, V};
use crate::protocol::{zero, K};
use crate::subprotocols::twist::sparse::{
    CycleMajor, Extra, LaneAcc, LaneFold, LaneMul, Lanes, Layout, Level, Meta, MultiFold, NextMessage, Segment, Sink, Source, SplitEq,
    TailRow,
};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// Cycle rounds whose rows are built from the trace instead of stored: the matrix is first
/// materialized at this level. A virtual round costs a pass over the compact trace (two rounds per
/// pass, [`Level::message_fused`]); the materialized level halves with every extra one (measured on
/// the M4: 6 at 2^21..2^22, 7 from 2^23 on; on Zen 5, 7 from 2^22 on).
///
/// Where 7 applies (from 2^22 on x86-64, from 2^23 elsewhere), 9 when the level-7 matrix would be
/// large and dense: d >= [`DENSE_ENTRIES`] entries per live cycle ([`entry_density`] at 2^7-cycle rows)
/// and d T >= [`LARGE_ENTRIES`] entries (T the live cycles). Building that level and binding it in the
/// stored rounds then costs more than one more pass over the trace (Zen 5, two-round passes, 16 guest
/// traces at 7..11 virtual rounds: 9 takes 6-9% off the stage at 2.7M and 10.6M level-7 entries with
/// d = 0.16, is within 1% at 0.7M, and costs 3-9% on the smaller or sparser traces).
pub(super) fn virtual_rounds(n: usize, trace: &Trace) -> usize {
    #[cfg(target_arch = "x86_64")]
    let seven = 22;
    #[cfg(not(target_arch = "x86_64"))]
    let seven = 23;
    match n {
        n if n >= seven && large_dense_level(trace) => 9,
        n if n >= seven => 7,
        21.. => 6,
        _ => 5,
    }
}

/// Entries per live cycle from which the level-7 matrix counts as dense ([`virtual_rounds`]).
const DENSE_ENTRIES: f64 = 0.125;
/// Entries from which the level-7 matrix counts as large ([`virtual_rounds`]): 1.5 Mi.
const LARGE_ENTRIES: f64 = (3u64 << 19) as f64;

/// Whether the level of 2^7-cycle rows has at least [`DENSE_ENTRIES`] entries per live cycle and at least
/// [`LARGE_ENTRIES`] in all (at most one entry per cycle, so no sampling below that many live cycles).
fn large_dense_level(trace: &Trace) -> bool {
    let live = trace.tail as f64;
    if live < LARGE_ENTRIES {
        return false;
    }
    let d = entry_density(trace, 7);
    d >= DENSE_ENTRIES && d * live >= LARGE_ENTRIES
}

/// Rows sampled by [`entry_density`].
const DENSITY_SAMPLES: usize = 1 << 10;

/// The entries per live cycle of the level of 2^v-cycle rows (a row's entries: its cells but the zero ones),
/// estimated from up to [`DENSITY_SAMPLES`] rows spread evenly over the live rows (the rows below `tail`).
pub(super) fn entry_density(trace: &Trace, v: usize) -> f64 {
    let b = 1usize << v;
    let rows = (trace.tail / b).max(1).min(trace.len() / b);
    if rows == 0 {
        return 0.0;
    }
    let step = rows.div_ceil(DENSITY_SAMPLES);
    let sampled: Vec<usize> = (0..rows).step_by(step).collect();
    let entries: usize = sampled
        .par_iter()
        .map(|&row| {
            let mut cells = CellSet::default();
            for u in row * b..(row + 1) * b {
                for a in trace.ports(u) {
                    cells.insert(a);
                }
            }
            cells.len() - cells.intersection(trace.zero).len()
        })
        .sum();
    entries as f64 / (sampled.len() * b) as f64
}

/// The rows of any level, built from the trace (`sparse::Source`) for N terms, term t with address slot t and
/// value slot t (`register`'s layout). A row of level i is a block of B = 2^i cycles bound at r with weights
/// w_c = eq(r, c):
///   ra_t(k) = sum_c w_c comb_t[ports of cycle c at k],
///   Val_t(k) = fold_t(k's word at the block start) + sum_{writes to k at c} S_c fold_t(inc_c),
/// with S_c = sum_{c' > c} w_c' (fold_q is F2-linear and Val changes only at writes). Passes walk
/// the trace in order and keep every register's fold current (one fold per write), so a cell's
/// value at a block start is read, not folded.
///
/// The passes hold the per-term quantities as [`Lanes`], lane t the term t's (its ra and its value), so a term's
/// product is one lane of one lane-by-lane product.
///
/// The dense increment terms (per cycle point j with writes, x_j(t) = sum_{Wv claims at j} gamma fold_q(inc_t))
/// are not tabulated over the cycles: x_j = sum_{terms t at j} xw_t fold_t(inc), with xw_t the Wv claims' weight in
/// term t, so the passes add them to the messages from the folds of the writes they make anyway, and the first
/// stored level builds their tables bound at its point ([`Level::extras`]).
pub(super) struct Rows<'a, const N: usize> {
    trace: &'a Trace<'a>,
    comb: [[K; 8]; N],
    /// comb as lanes, per access mask.
    comb_lanes: [Lanes<N>; 8],
    /// The value slots' folds, one by one (the tail row) and as lanes (the passes).
    mf: &'a MultiFold,
    lf: LaneFold<N>,
    /// The cycle point of each term.
    point: [usize; N],
    /// The level first stored (the virtual rounds' count).
    stored: usize,
    /// Per term, the weight of its Wv claims (xw_t); the cycle points with Wv claims.
    xw: [K; N],
    xpoints: Vec<usize>,
    /// Its rows' entry counts, recorded by the last virtual round's pass (whose pairs are those rows), for the
    /// pairs before the tail's.
    counts: std::sync::Mutex<Vec<u32>>,
}

impl<'a, const N: usize> Rows<'a, N> {
    /// The rows of `lay`, whose term t is (j, t, t) (cycle point j, address and value slot t), with the dense
    /// increment terms of the points `xpoints` (term t's weight in them `xw[t]`).
    pub fn new(trace: &'a Trace<'a>, comb: [[K; 8]; N], mf: &'a MultiFold, lay: &Layout, stored: usize, xw: [K; N], xpoints: Vec<usize>) -> Self {
        assert!(lay.ra == N && lay.folds.len() == N && layout_points::<N>(&lay.terms).is_some(), "register layout");
        Rows {
            trace,
            comb,
            comb_lanes: std::array::from_fn(|mask| Lanes::of(|t| comb[t][mask])),
            mf,
            lf: LaneFold::new(std::array::from_fn(|t| lay.folds[t])),
            point: layout_points(&lay.terms).unwrap(),
            stored,
            xw,
            xpoints,
            counts: std::sync::Mutex::new(Vec::new()),
        }
    }
}

/// The cycle point of each term when the terms are (j, t, t).
fn layout_points<const N: usize>(terms: &[(usize, usize, usize)]) -> Option<[usize; N]> {
    (terms.len() == N && terms.iter().enumerate().all(|(t, &(_, a, q))| a == t && q == t)).then(|| std::array::from_fn(|t| terms[t].0))
}

pub(super) struct RowsLevel<'a, const N: usize> {
    src: &'a Rows<'a, N>,
    block: usize,
    /// w_c comb_t[mask] in lane t, at (c 8 + mask).
    wcomb: Vec<Lanes<N>>,
    /// S_c = sum_{c' > c} w_c' (zero at the block's last cycle), in every lane.
    suffix: Vec<LaneMul<N>>,
    /// w_c in every lane.
    weight: Vec<LaneMul<N>>,
}

impl<const N: usize> Source for Rows<'_, N> {
    type Level<'s>
        = RowsLevel<'s, N>
    where
        Self: 's;

    fn level(&self, r: &[K]) -> RowsLevel<'_, N> {
        let w = eq_table(r);
        let block = w.len();
        let mut suffix = Vec::with_capacity(block);
        let mut acc = zero();
        for c in (0..block).rev() {
            suffix.push(LaneMul::splat(acc));
            acc += w[c];
        }
        suffix.reverse();
        let wcomb = (0..block * 8).map(|i| Lanes::of(|t| w[i / 8] * self.comb[t][i % 8])).collect();
        let weight = w.iter().map(|&x| LaneMul::splat(x)).collect();
        RowsLevel { src: self, block, wcomb, suffix, weight }
    }

    /// The passes weigh their pairs by split eq weights ([`PairWeights`]): no table of every pair's weight.
    fn split_eq(&self) -> bool {
        true
    }
}

/// One virtual round's pair weights, lane t the weight of term t's cycle point j: eq(tau_j[i+1..], m) =
/// lo_j[m mod 2^s] hi_j[m >> s] ([`SplitEq`]).
struct PairWeights<const N: usize> {
    s: usize,
    lo: Vec<LaneMul<N>>,
    hi: Vec<LaneMul<N>>,
}

impl<const N: usize> PairWeights<N> {
    fn new(e: &[SplitEq], point: &[usize; N]) -> Self {
        let s = e[point[0]].s;
        assert!(point.iter().all(|&j| e[j].s == s && e[j].lo.len() == e[point[0]].lo.len() && e[j].hi.len() == e[point[0]].hi.len()));
        let lanes = |f: &dyn Fn(&SplitEq) -> &Vec<K>, n: usize| (0..n).map(|x| LaneMul::of(Lanes::of(|t| f(&e[point[t]])[x]))).collect();
        let (nl, nh) = (e[point[0]].lo.len(), e[point[0]].hi.len());
        PairWeights { s, lo: lanes(&|x| &x.lo, nl), hi: lanes(&|x| &x.hi, nh) }
    }
}

/// A task's eq-weighted message parts over consecutive pairs: within a block of pairs sharing m >> s, unreduced
/// sums by the low weights; each block's sums scaled by its high weight when the block ends. Field sums are
/// exact, so the parts are the per-pair weighted sums'.
struct WeightedParts<'w, const N: usize, const L: usize> {
    w: &'w PairWeights<N>,
    h: usize,
    block: [LaneAcc<N>; L],
    total: [LaneAcc<N>; L],
}

impl<'w, const N: usize, const L: usize> WeightedParts<'w, N, L> {
    fn new(w: &'w PairWeights<N>, first: usize) -> Self {
        WeightedParts { w, h: first >> w.s, block: [LaneAcc::zero(); L], total: [LaneAcc::zero(); L] }
    }

    /// Pair m's low weight, closing the block before it when m starts a new one.
    #[inline(always)]
    fn weight(&mut self, m: usize) -> &'w LaneMul<N> {
        if m >> self.w.s != self.h {
            self.close();
            self.h = m >> self.w.s;
        }
        &self.w.lo[m & ((1 << self.w.s) - 1)]
    }

    fn close(&mut self) {
        for x in 0..L {
            self.total[x].madd(&self.w.hi[self.h], self.block[x].reduced());
        }
        self.block = [LaneAcc::zero(); L];
    }

    /// Add pair m's values, weighted.
    #[inline(always)]
    fn add(&mut self, m: usize, v: [Lanes<N>; L]) {
        let w = self.weight(m);
        for (a, x) in self.block.iter_mut().zip(v) {
            a.madd(w, x);
        }
    }

    fn finish(mut self) -> [Lanes<N>; L] {
        self.close();
        self.total.map(LaneAcc::reduced)
    }
}

/// The bound increment terms' tasks ([`Level::extras`]): cycles per task, pairs per task.
const EXTRA_TASK_CYCLES: usize = 1 << 13;
const EXTRA_TASK_PAIRS: usize = 1 << 12;

/// Parallel tasks over `items` units of `unit` cycles each: (first unit, end unit) ranges.
fn tasks(items: usize, unit: usize) -> impl IndexedParallelIterator<Item = (usize, usize)> {
    // Whole snapshot chunks per task when they fit, so walks start at a snapshot.
    let ch = crate::subprotocols::twist::chunk_len(items).next_multiple_of(((1usize << SNAP_BITS) / unit).max(1));
    (0..items.div_ceil(ch)).into_par_iter().map(move |k| (k * ch, ((k + 1) * ch).min(items)))
}

/// Per-cell lanes of one block (or pair of blocks), set on a cell's first use.
type CellLanes<const N: usize> = [MaybeUninit<Lanes<N>>; CELLS];
type CellAccs<const N: usize> = [MaybeUninit<LaneAcc<N>>; CELLS];

/// `acc[col] += m x` in the cells of `set`, setting it (and `set`) on the cell's first use.
#[inline(always)]
fn add_product<const N: usize>(accs: &mut CellAccs<N>, set: &mut CellSet, col: usize, m: &LaneMul<N>, x: Lanes<N>) {
    if !set.has(col) {
        set.insert(col);
        let mut a = LaneAcc::zero();
        a.madd(m, x);
        accs[col].write(a);
    } else {
        // SAFETY: set with the cell's first use (`set`).
        unsafe { accs[col].assume_init_mut() }.madd(m, x);
    }
}

/// `lanes[col] += x` in the cells of `set`, setting it (and `set`) on the cell's first use.
#[inline(always)]
fn add_lanes<const N: usize>(lanes: &mut CellLanes<N>, set: &mut CellSet, col: usize, x: Lanes<N>) {
    if !set.has(col) {
        set.insert(col);
        lanes[col].write(x);
    } else {
        // SAFETY: set with the cell's first use (`set`).
        let a = unsafe { lanes[col].assume_init_mut() };
        *a = a.add(x);
    }
}

impl<const N: usize> RowsLevel<'_, N> {
    /// Push row `row`'s entries, with `walk` at the row's first cycle (advanced past it). Cells whose value is
    /// always zero (`Trace::zero`) are left out.
    fn row_walk<W: Sink>(&self, walk: &mut Walk<N>, row: usize, w: &mut W) {
        let (b, tr, lf) = (self.block, self.src.trace, &self.src.lf);
        // Per cell: ra, the folded word at the row start and the write terms, set on first use.
        let mut ra: CellLanes<N> = [const { MaybeUninit::uninit() }; CELLS];
        let mut start: CellLanes<N> = [const { MaybeUninit::uninit() }; CELLS];
        let mut first: [MaybeUninit<u64>; CELLS] = [const { MaybeUninit::uninit() }; CELLS];
        let mut wv: CellAccs<N> = [const { MaybeUninit::uninit() }; CELLS];
        let (mut touched, mut written) = (CellSet::default(), CellSet::default());
        let zero_cells = tr.zero;
        for c in 0..b {
            let u = row * b + c;
            let a = tr.ports(u);
            for p in 0..PORTS {
                let col = a[p];
                if zero_cells.has(col) || (p > 0 && a[0] == col) || (p > 1 && a[1] == col) {
                    continue;
                }
                if !touched.has(col) {
                    first[col].write(walk.regs[col]);
                    start[col].write(walk.folded[col]);
                }
                add_lanes(&mut ra, &mut touched, col, self.wcomb[c * 8 + mask_of(&a, col)]);
            }
            let inc = tr.inc[u];
            if inc != 0 {
                let col = a[WRITE];
                let f = lf.fold(inc);
                if c + 1 < b {
                    add_product(&mut wv, &mut written, col, &self.suffix[c], f);
                }
                walk.write(col, inc, f);
            }
        }
        while let Some(col) = touched.pop() {
            // SAFETY: every cell of `touched` has its ra, start and first word set, and its write terms when
            // in `written`.
            let (ra, mut val, first) = unsafe { (ra[col].assume_init(), start[col].assume_init(), first[col].assume_init()) };
            if written.has(col) {
                val = val.add(unsafe { wv[col].assume_init() }.reduced());
            }
            w.push(Meta { prev: first, next: walk.regs[col], col: col as u32 }, &ra.get(), &val.get());
        }
    }

    /// The sums of the block quad m (rows 4m..4m+3 of this level, B0..B3; `walk` at its first cycle and advanced
    /// past it) for this round and the next one ([`Level::message_fused`]). Per cell touched in the quad: its ra
    /// in each block (0 where untouched) and its value in each block (its value at the quad start plus the earlier
    /// blocks' write folds plus the block's write terms). Then, lane by lane:
    ///   `pairs[p]` = (S0, S1, S_inf) of this round's pair p, (B0, B1) or (B2, B3);
    ///   `next_inf` = (T0, T2, TP) for the next round's S_inf as a polynomial in this round's challenge r: the bound
    ///   pairs sum to ra A + r A' and value V + r V' (A = ra0 + ra2, A' = ra0 + ra1 + ra2 + ra3, likewise V and
    ///   V'), so S_inf = T0 + (TP + T0 + T2) r + T2 r^2 with T0 = sum A V, T2 = sum A' V', TP = sum (A + A')(V + V');
    ///   `x[h]` = sum_c w_c fold(inc_c) over block h's writes (the increment terms).
    /// The next round's S0 and S1 are the bound pairs' sums ra(r) Val(r), that is q(r) of this round's pairs. Also
    /// the number of cells. Always-zero cells are left out.
    #[inline(always)]
    fn quad_sums(&self, walk: &mut Walk<N>, m: usize) -> (QuadSums<N>, usize) {
        let (b, tr, lf) = (self.block, self.src.trace, &self.src.lf);
        let mut ra: [CellLanes<N>; 4] = [const { [const { MaybeUninit::uninit() }; CELLS] }; 4];
        let mut wv: [CellAccs<N>; 4] = [const { [const { MaybeUninit::uninit() }; CELLS] }; 4];
        let mut fin: [CellLanes<N>; 3] = [const { [const { MaybeUninit::uninit() }; CELLS] }; 3];
        let mut start: CellLanes<N> = [const { MaybeUninit::uninit() }; CELLS];
        let (mut touched, mut in_h, mut wr_h, mut fin_h): (CellSet, [CellSet; 4], [CellSet; 4], [CellSet; 3]) = Default::default();
        let mut x = [LaneAcc::zero(); 4];
        let zero_cells = tr.zero;
        for h in 0..4 {
            for cc in 0..b {
                let u = (4 * m + h) * b + cc;
                let a = tr.ports(u);
                for p in 0..PORTS {
                    let col = a[p];
                    if zero_cells.has(col) || (p > 0 && a[0] == col) || (p > 1 && a[1] == col) {
                        continue;
                    }
                    if !touched.has(col) {
                        touched.insert(col);
                        start[col].write(walk.folded[col]);
                    }
                    add_lanes(&mut ra[h], &mut in_h[h], col, self.wcomb[cc * 8 + mask_of(&a, col)]);
                }
                let inc = tr.inc[u];
                if inc != 0 {
                    let col = a[WRITE];
                    let f = lf.fold(inc);
                    if cc + 1 < b {
                        add_product(&mut wv[h], &mut wr_h[h], col, &self.suffix[cc], f);
                    }
                    if h < 3 {
                        add_lanes(&mut fin[h], &mut fin_h[h], col, f);
                    }
                    x[h].madd(&self.weight[cc], f);
                    walk.write(col, inc, f);
                }
            }
        }
        let cells = touched.len();
        let (mut pairs, mut next_inf) = ([[LaneAcc::zero(); 3]; 2], [LaneAcc::zero(); 3]);
        let zero = Lanes::zero();
        while let Some(col) = touched.pop() {
            // SAFETY: each read below is guarded by the mask that records its write.
            let mut run = unsafe { start[col].assume_init() };
            let mut v = [zero; 4];
            let mut r = [None; 4];
            for h in 0..4 {
                v[h] = if wr_h[h].has(col) { run.add(unsafe { wv[h][col].assume_init() }.reduced()) } else { run };
                if h < 3 && fin_h[h].has(col) {
                    run = run.add(unsafe { fin[h][col].assume_init() });
                }
                if in_h[h].has(col) {
                    r[h] = Some(unsafe { ra[h][col].assume_init() });
                }
            }
            for p in 0..2 {
                let (re, ro, ve, vo) = (r[2 * p], r[2 * p + 1], v[2 * p], v[2 * p + 1]);
                if re.is_none() && ro.is_none() {
                    continue;
                }
                let s = &mut pairs[p];
                if let Some(re) = re {
                    s[0].madd2(re, ve);
                }
                if let Some(ro) = ro {
                    s[1].madd2(ro, vo);
                }
                s[2].madd2(re.unwrap_or(zero).add(ro.unwrap_or(zero)), ve.add(vo));
            }
            let ra = r.map(|x| x.unwrap_or(zero));
            let (big_a, big_v) = (ra[0].add(ra[2]), v[0].add(v[2]));
            let (big_a1, big_v1) = (big_a.add(ra[1]).add(ra[3]), big_v.add(v[1]).add(v[3]));
            next_inf[0].madd2(big_a, big_v);
            next_inf[1].madd2(big_a1, big_v1);
            next_inf[2].madd2(ra[1].add(ra[3]), v[1].add(v[3]));
        }
        let q = QuadSums { pairs: pairs.map(|s| s.map(LaneAcc::reduced)), next_inf: next_inf.map(LaneAcc::reduced), x: x.map(LaneAcc::reduced) };
        (q, cells)
    }

    /// The sums of the block pair m (rows 2m, 2m+1 of this level, `walk` at its first cycle and advanced past it):
    /// over the cells it touches, S0 = ra_e ve, S1 = ra_o vo (with `S1`) and S_inf = (ra_e + ra_o)(ve + vo), lane
    /// by lane; and the number of cells. A cell's even value is fold(start) + its even write terms, its odd value
    /// fold(start) + the sum of the even writes' fold(inc) + its odd write terms; a cell absent from a half has
    /// ra = 0 there (its products there are skipped). Cells whose value is always zero (`Trace::zero`) are left
    /// out: all their products are zero. Also the pair's increment folds sum_c w_c fold(inc_c) per row (the dense
    /// increment terms' x(2m), x(2m + 1) in lanes).
    #[inline(always)]
    fn pair_sums<const S1: bool>(&self, walk: &mut Walk<N>, m: usize) -> ([Lanes<N>; 3], [Lanes<N>; 2], usize) {
        let (b, tr, lf) = (self.block, self.src.trace, &self.src.lf);
        // Per cell and half: ra (masks `in_h`) and the write terms (`wr_h`); the sum of the even writes' fold(inc)
        // (`fin`); the folded word at the pair start.
        let mut ra: [CellLanes<N>; 2] = [[const { MaybeUninit::uninit() }; CELLS], [const { MaybeUninit::uninit() }; CELLS]];
        let mut wv: [CellAccs<N>; 2] = [[const { MaybeUninit::uninit() }; CELLS], [const { MaybeUninit::uninit() }; CELLS]];
        let mut finc: CellLanes<N> = [const { MaybeUninit::uninit() }; CELLS];
        let mut start: CellLanes<N> = [const { MaybeUninit::uninit() }; CELLS];
        let (mut touched, mut in_h, mut wr_h, mut fin): (CellSet, [CellSet; 2], [CellSet; 2], CellSet) = Default::default();
        let mut x = [LaneAcc::zero(); 2];
        let zero_cells = tr.zero;
        for half in 0..2 {
            for cc in 0..b {
                let u = (2 * m + half) * b + cc;
                let a = tr.ports(u);
                for p in 0..PORTS {
                    let col = a[p];
                    if zero_cells.has(col) || (p > 0 && a[0] == col) || (p > 1 && a[1] == col) {
                        continue;
                    }
                    if !touched.has(col) {
                        touched.insert(col);
                        start[col].write(walk.folded[col]);
                    }
                    add_lanes(&mut ra[half], &mut in_h[half], col, self.wcomb[cc * 8 + mask_of(&a, col)]);
                }
                let inc = tr.inc[u];
                if inc != 0 {
                    let col = a[WRITE];
                    let f = lf.fold(inc);
                    if cc + 1 < b {
                        add_product(&mut wv[half], &mut wr_h[half], col, &self.suffix[cc], f);
                    }
                    if half == 0 {
                        add_lanes(&mut finc, &mut fin, col, f);
                    }
                    x[half].madd(&self.weight[cc], f);
                    walk.write(col, inc, f);
                }
            }
        }
        let cells = touched.len();
        let mut s = [LaneAcc::zero(); 3];
        while let Some(col) = touched.pop() {
            // SAFETY: each read below is guarded by the mask that records its write.
            let fs = unsafe { start[col].assume_init() };
            let (mut ve, mut vo) = (fs, fs);
            if wr_h[0].has(col) {
                ve = ve.add(unsafe { wv[0][col].assume_init() }.reduced());
            }
            if fin.has(col) {
                vo = vo.add(unsafe { finc[col].assume_init() });
            }
            if wr_h[1].has(col) {
                vo = vo.add(unsafe { wv[1][col].assume_init() }.reduced());
            }
            let (re, ro) = unsafe { (in_h[0].has(col).then(|| ra[0][col].assume_init()), in_h[1].has(col).then(|| ra[1][col].assume_init())) };
            let vs = ve.add(vo);
            match (re, ro) {
                (Some(re), Some(ro)) => {
                    s[0].madd2(re, ve);
                    if S1 {
                        s[1].madd2(ro, vo);
                    }
                    s[2].madd2(re.add(ro), vs);
                }
                (Some(re), None) => {
                    s[0].madd2(re, ve);
                    s[2].madd2(re, vs);
                }
                (None, Some(ro)) => {
                    if S1 {
                        s[1].madd2(ro, vo);
                    }
                    s[2].madd2(ro, vs);
                }
                (None, None) => unreachable!("a touched cell is in a half"),
            }
        }
        (s.map(LaneAcc::reduced), x.map(LaneAcc::reduced), cells)
    }

    /// Padding-aware: the halted tail's cells (its ports' distinct cells but the zero ones, ascending) with their
    /// words, ra (comb of the cell's access mask: a row's eq weights sum to 1) and folded values.
    fn tail_cells(&self) -> Vec<(usize, u64, [K; N], [K; N])> {
        let tr = self.src.trace;
        let (a, regs) = (tr.ports(tr.len() - 1), tr.regs_at(tr.tail));
        let mut cells: Vec<usize> = a.into_iter().filter(|&c| !tr.zero.has(c)).collect();
        cells.sort_unstable();
        cells.dedup();
        cells.into_iter().map(|c| (c, regs[c], std::array::from_fn(|t| self.src.comb[t][mask_of(&a, c)]), self.src.mf.fold::<N>(regs[c]))).collect()
    }

    /// The tail's pairs of rows of this level (pairs from the first one holding only tail cycles):
    /// each is two equal rows, so it adds its eq weight times (X, X, 0) per term, X = sum over the
    /// tail's cells of ra Val (q(1) left zero without `s1`).
    fn tail_message(&self, e: &[SplitEq], s1: bool) -> Vec<[K; 3]> {
        self.tail_message_at(self.block, e, s1)
    }

    /// [`Self::tail_message`] for the level of `block` cycles per row.
    fn tail_message_at(&self, block: usize, e: &[SplitEq], s1: bool) -> Vec<[K; 3]> {
        let tr = self.src.trace;
        let (live, pairs) = (tr.tail.div_ceil(2 * block), tr.len() / (2 * block));
        if live >= pairs {
            return vec![[zero(); 3]; N];
        }
        let cells = self.tail_cells();
        (0..N)
            .map(|t| {
                let x = cells.iter().fold(zero(), |acc, (_, _, ra, val)| acc + ra[t] * val[t]);
                let ej = &e[self.src.point[t]];
                assert_eq!(ej.len(), pairs);
                let v = ej.suffix_mass(live) * x;
                [v, if s1 { v } else { zero() }, zero()]
            })
            .collect()
    }
}

impl<const N: usize> Level for RowsLevel<'_, N> {
    fn tail(&self) -> Option<TailRow> {
        let tr = self.src.trace;
        let from = tr.tail.div_ceil(self.block);
        (from < tr.len() / self.block).then(|| {
            let cells = self.tail_cells();
            let ks = cells.iter().flat_map(|(_, _, ra, val)| ra.iter().chain(val).copied()).collect();
            let meta = cells.iter().map(|&(c, w, _, _)| Meta { prev: w, next: w, col: c as u32 }).collect();
            TailRow { from, ks, meta }
        })
    }

    /// The row's cells but the zero ones.
    fn count(&self, row: usize) -> usize {
        let (b, tr) = (self.block, self.src.trace);
        let mut cells = CellSet::default();
        for u in row * b..(row + 1) * b {
            for a in tr.ports(u) {
                cells.insert(a);
            }
        }
        cells.len() - cells.intersection(tr.zero).len()
    }

    fn row<W: Sink>(&self, row: usize, w: &mut W) {
        let mut walk = Walk::at(self.src.trace, &self.src.lf, row * self.block);
        self.row_walk(&mut walk, row, w);
    }

    /// Segments walk their rows in order from one register snapshot.
    fn materialize(&self, rows: usize, stride: usize) -> CycleMajor {
        self.materialize_then(rows, stride, |_, _| ()).0
    }

    /// The row counts come from the last virtual round's pass where it recorded them (the rows before the tail's).
    fn materialize_then<B: Send>(&self, rows: usize, stride: usize, after: impl Fn(usize, &Segment) -> B + Sync) -> (CycleMajor, Vec<B>) {
        let (tr, lf, b) = (self.src.trace, &self.src.lf, self.block);
        let recorded = std::mem::take(&mut *self.src.counts.lock().unwrap());
        let recorded = if b == 1 << self.src.stored { recorded } else { Vec::new() };
        let count = |row: usize| recorded.get(row).map_or_else(|| self.count(row), |&c| c as usize);
        CycleMajor::build_with_then(rows, stride, count, |row| Walk::at(tr, lf, row * b), |walk, row, w| self.row_walk(walk, row, w), after, self.tail())
    }

    /// This round's message and the next one's in one pass over block quads ([`Self::quad_sums`]): the next
    /// round's as a polynomial in this round's challenge, per term (q(0), q(1), q(inf)) each (c0, c1, c2) of
    /// c0 + c1 r + c2 r^2, its tail pairs included (they do not depend on r). Round 0 (one cycle per row) has its
    /// closed form instead (None). Every q(1) is computed.
    fn message_fused(&self, terms: &[(usize, usize, usize)], e: &[SplitEq], e_next: &[SplitEq]) -> Option<(Vec<[K; 3]>, NextMessage)> {
        if self.block == 1 {
            return None;
        }
        assert!(layout_points::<N>(terms) == Some(self.src.point), "register layout");
        let (b, tr, lf, src) = (self.block, self.src.trace, &self.src.lf, self.src);
        let (w, w_next) = (PairWeights::new(e, &src.point), PairWeights::new(e_next, &src.point));
        // The last virtual round's quads are the first stored level's rows: record their cell counts.
        let record = 4 * b == 1 << src.stored;
        // This round's pairs from `live` on hold only tail cycles (`tail_message` adds them).
        let live = tr.tail.div_ceil(2 * b);
        let parts: Vec<(Parts<N>, NextParts<N>, Vec<u32>)> = tasks(tr.tail.div_ceil(4 * b), 4 * b)
            .map(|(lo, hi)| {
                let mut walk = Walk::at(tr, lf, 4 * lo * b);
                let (mut cur, mut next) = (WeightedParts::<N, 5>::new(&w, 2 * lo), WeightedParts::<N, 13>::new(&w_next, lo));
                let mut counts = Vec::with_capacity(if record { hi - lo } else { 0 });
                for m in lo..hi {
                    let (q, cells) = self.quad_sums(&mut walk, m);
                    if record {
                        counts.push(cells as u32);
                    }
                    for p in 0..2 {
                        if 2 * m + p < live {
                            let [s0, s1, si] = q.pairs[p];
                            cur.add(2 * m + p, [s0, s1, si, q.x[2 * p], q.x[2 * p + 1]]);
                        }
                    }
                    let ([a0, a1, ai], [b0, b1, bi], [t0, t2, tp]) = (q.pairs[0], q.pairs[1], q.next_inf);
                    next.add(m, [a0, a1, ai, b0, b1, bi, t0, t2, tp, q.x[0], q.x[1], q.x[2], q.x[3]]);
                }
                (cur.finish(), next.finish(), counts)
            })
            .collect();
        let mut cur = [Lanes::zero(); 5];
        let mut next = [Lanes::zero(); 13];
        let mut counts = Vec::new();
        for (c, n, k) in parts {
            cur = std::array::from_fn(|x| cur[x].add(c[x]));
            next = std::array::from_fn(|x| next[x].add(n[x]));
            counts.extend(k);
        }
        if record {
            *src.counts.lock().unwrap() = counts;
        }
        let mut q = sum_parts([cur], &src.xw);
        for (a, t) in q.iter_mut().zip(self.tail_message(e, true)) {
            for x in 0..3 {
                a[x] += t[x];
            }
        }
        // The next round, per term: q(0) = q_{B0,B1}(r) and q(1) = q_{B2,B3}(r) (a pair's q(X) = S0 + (S0 + S1 +
        // S_inf) X + S_inf X^2), with the bound increment terms xw (x_e + (x_e + x_o) r); q(inf) from (T0, T2, TP).
        let l = next.map(Lanes::get);
        let tail = self.tail_message_at(2 * b, e_next, true);
        let poly = (0..N)
            .map(|t| {
                let pair = |s0: K, s1: K, si: K, xe: K, xo: K, tail: K| {
                    let xw = src.xw[t];
                    [s0 + xw * xe + tail, s0 + s1 + si + xw * (xe + xo), si]
                };
                [
                    pair(l[0][t], l[1][t], l[2][t], l[9][t], l[10][t], tail[t][0]),
                    pair(l[3][t], l[4][t], l[5][t], l[11][t], l[12][t], tail[t][1]),
                    [l[6][t], l[8][t] + l[6][t] + l[7][t], l[7][t]],
                ]
            })
            .collect();
        Some((q, poly))
    }

    /// The dense increment terms bound at this level's point: row k's x_j = sum_{terms t at j} xw_t sum_c w_c
    /// fold_t(inc at the row's cycle c), equal, value for value, to the table of x_j(t) bound round by round.
    fn extras(&self, e: &[Vec<K>]) -> Vec<Extra> {
        let (b, src) = (self.block, self.src);
        let (tr, lf) = (src.trace, &src.lf);
        if src.xpoints.is_empty() {
            return Vec::new();
        }
        let rows = tr.len() / b;
        // Per row, lane t: sum_c w_c fold_t(inc_c); the rows from `live` on hold only the tail's cycles (zero
        // increments).
        let live = tr.tail.div_ceil(b);
        let per_task = (EXTRA_TASK_CYCLES / b).max(1);
        let mut folds = vec![Lanes::<N>::zero(); live];
        folds.par_chunks_mut(per_task).enumerate().for_each(|(k, out)| {
            for (i, x) in out.iter_mut().enumerate() {
                let u = (k * per_task + i) * b;
                let mut acc = LaneAcc::zero();
                for (c, &inc) in tr.inc[u..u + b].iter().enumerate() {
                    if inc != 0 {
                        acc.madd(&self.weight[c], lf.fold(inc));
                    }
                }
                *x = acc.reduced();
            }
        });
        src.xpoints
            .iter()
            .map(|&j| {
                assert_eq!(2 * e[j].len(), rows);
                let x: Vec<K> = (0..rows)
                    .into_par_iter()
                    .map(|row| {
                        folds.get(row).map_or(zero(), |f| {
                            let l = f.get();
                            (0..N).filter(|&t| src.point[t] == j).fold(zero(), |a, t| a + src.xw[t] * l[t])
                        })
                    })
                    .collect();
                let sums = x
                    .par_chunks(2 * EXTRA_TASK_PAIRS)
                    .zip(e[j].par_chunks(EXTRA_TASK_PAIRS))
                    .map(|(xs, ej)| {
                        let (mut a, mut c) = (Wide::zero(), Wide::zero());
                        for (p, &w) in ej.iter().enumerate() {
                            let w = Mul::new(w);
                            a.madd(&w, V::of(xs[2 * p]));
                            c.madd(&w, V::of(xs[2 * p + 1]));
                        }
                        (a.get(), c.get())
                    })
                    .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1));
                ((j, x), sums)
            })
            .collect()
    }

    /// The register rows split their eq weights (`Rows::split_eq`): `run_rounds` calls `message_split`.
    fn message(&self, _terms: &[(usize, usize, usize)], _e: &[Vec<K>], _s1: bool) -> Vec<[K; 3]> {
        unreachable!("the register rows take split eq weights")
    }

    /// The pair messages directly from the trace ([`Self::pair_sums`]), equal, value for value, to
    /// the stored rows'.
    ///
    /// Padding-aware: the passes read the pairs up to the tail's and add the tail's pairs in closed
    /// form (`tail_message`).
    fn message_split(&self, terms: &[(usize, usize, usize)], e: &[SplitEq], s1: bool) -> Vec<[K; 3]> {
        assert!(layout_points::<N>(terms) == Some(self.src.point), "register layout");
        let w = PairWeights::new(e, &self.src.point);
        let mut q = match (self.block, s1) {
            (1, true) => self.message_cycles::<true>(&w),
            (1, false) => self.message_cycles::<false>(&w),
            (_, true) => self.message_pairs::<true>(&w),
            (_, false) => self.message_pairs::<false>(&w),
        };
        for (a, b) in q.iter_mut().zip(self.tail_message(e, s1)) {
            for x in 0..3 {
                a[x] += b[x];
            }
        }
        q
    }
}

/// Per-task message parts, lane t the term t's: its (q(0), q(1), q(inf)) and its increment folds' (x(0), x(1)).
type Parts<const N: usize> = [Lanes<N>; 5];

/// A block quad's sums for two rounds ([`RowsLevel::quad_sums`]).
struct QuadSums<const N: usize> {
    pairs: [[Lanes<N>; 3]; 2],
    next_inf: [Lanes<N>; 3],
    x: [Lanes<N>; 4],
}

/// The next round's parts of a fused pass, lane t the term t's, weighted by the next round's eq weights: both
/// pairs' (S0, S1, S_inf), (T0, T2, TP) and the four blocks' increment folds.
type NextParts<const N: usize> = [Lanes<N>; 13];

/// Sum per-task message parts into (q(0), q(1), q(inf)) per term, with the dense increment terms: term t adds
/// xw_t (x(0), x(1), 0) (a linear term; Q_j sums its point's terms).
fn sum_parts<const N: usize>(parts: impl IntoIterator<Item = Parts<N>>, xw: &[K; N]) -> Vec<[K; 3]> {
    let mut total = [Lanes::zero(); 5];
    for g in parts {
        for x in 0..5 {
            total[x] = total[x].add(g[x]);
        }
    }
    let l = total.map(Lanes::get);
    (0..N).map(|t| [l[0][t] + xw[t] * l[3][t], l[1][t] + xw[t] * l[4][t], l[2][t]]).collect()
}

impl<const N: usize> RowsLevel<'_, N> {
    /// The first round's message (level 0, one cycle per row) in closed form. With w_t(p) the
    /// weight of port p in term t's address slot (comb[t][1 << p]) and F_t the fold of its value
    /// slot, a cycle's cells contribute sum_p w_t(p) F_t(prev_p) (ports on one cell share its
    /// value, and comb adds their weights), so for the pair (2m, 2m+1):
    ///   S0 = sum_p w_t(p) F_t(prev_p(2m)),   S1 = sum_p w_t(p) F_t(prev_p(2m + 1)),
    /// and in S_inf = sum_cells (ra_e + ra_o)(v_e + v_o) only the cell written at 2m changes
    /// value (v_e + v_o = F_t(inc(2m))), with ra_e + ra_o = comb[t][ports on it at 2m] +
    /// comb[t][ports on it at 2m + 1]. Equal to the general pair messages, value for value. Ports on cells whose
    /// value is always zero add nothing.
    fn message_cycles<const S1: bool>(&self, pw_eq: &PairWeights<N>) -> Vec<[K; 3]> {
        let (tr, lf, comb) = (self.src.trace, &self.src.lf, &self.src.comb_lanes);
        let pw: [LaneMul<N>; PORTS] = [1, 2, 4].map(|mask| LaneMul::of(comb[mask]));
        let zero_cells = tr.zero;
        // sum_p w_t(p) F_t(prev_p) at a cycle with ports `a`, one reduction.
        let ports_sum = |fr: &[Lanes<N>; CELLS], a: &[usize; PORTS]| -> Lanes<N> {
            let mut s = LaneAcc::zero();
            for p in 0..PORTS {
                if !zero_cells.has(a[p]) {
                    s.madd(&pw[p], fr[a[p]]);
                }
            }
            s.reduced()
        };
        let parts: Vec<Parts<N>> = tasks(tr.tail.div_ceil(2), 2)
            .map(|(lo, hi)| {
                let mut walk = Walk::at(tr, lf, 2 * lo);
                let mut parts = WeightedParts::<N, 5>::new(pw_eq, lo);
                for m in lo..hi {
                    let (a0, a1) = (tr.ports(2 * m), tr.ports(2 * m + 1));
                    let w = parts.weight(m);
                    let g = &mut parts.block;
                    g[0].madd(w, ports_sum(&walk.folded, &a0));
                    let inc0 = tr.inc[2 * m];
                    if inc0 != 0 {
                        let c = a0[WRITE];
                        let f = lf.fold(inc0);
                        g[2].madd(w, LaneMul::of(comb[mask_of(&a0, c)].add(comb[mask_of(&a1, c)])).mul(f));
                        g[3].madd(w, f);
                        walk.write(c, inc0, f);
                    }
                    if S1 {
                        g[1].madd(w, ports_sum(&walk.folded, &a1));
                    }
                    let inc1 = tr.inc[2 * m + 1];
                    if inc1 != 0 {
                        let f = lf.fold(inc1);
                        if S1 {
                            g[4].madd(w, f);
                        }
                        walk.write(a1[WRITE], inc1, f);
                    }
                }
                parts.finish()
            })
            .collect();
        sum_parts(parts, &self.src.xw)
    }

    /// The pair messages of the levels of two or more cycles per row ([`Self::pair_sums`]); level 0 is
    /// [`Self::message_cycles`]. The last virtual round's pass records its pairs' cell counts (the first stored
    /// level's row counts).
    fn message_pairs<const S1: bool>(&self, pw_eq: &PairWeights<N>) -> Vec<[K; 3]> {
        let (b, tr, lf) = (self.block, self.src.trace, &self.src.lf);
        let record = 2 * b == 1 << self.src.stored;
        let parts: Vec<(Parts<N>, Vec<u32>)> = tasks(tr.tail.div_ceil(2 * b), 2 * b)
            .map(|(lo, hi)| {
                let mut walk = Walk::at(tr, lf, 2 * lo * b);
                let mut parts = WeightedParts::<N, 5>::new(pw_eq, lo);
                let mut counts = Vec::with_capacity(if record { hi - lo } else { 0 });
                for m in lo..hi {
                    let (s, xs, cells) = self.pair_sums::<S1>(&mut walk, m);
                    if record {
                        counts.push(cells as u32);
                    }
                    let w = parts.weight(m);
                    let g = &mut parts.block;
                    for x in 0..3 {
                        if x != 1 || S1 {
                            g[x].madd(w, s[x]);
                        }
                    }
                    g[3].madd(w, xs[0]);
                    if S1 {
                        g[4].madd(w, xs[1]);
                    }
                }
                (parts.finish(), counts)
            })
            .collect();
        let (sums, counts): (Vec<Parts<N>>, Vec<Vec<u32>>) = parts.into_iter().unzip();
        if record {
            *self.src.counts.lock().unwrap() = counts.concat();
        }
        sum_parts(sums, &self.src.xw)
    }
}
