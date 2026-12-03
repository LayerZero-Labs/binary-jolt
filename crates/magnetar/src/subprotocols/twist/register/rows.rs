//! The register Twist's cycle rows built from the trace (`sparse::Source`): the first cycle rounds'
//! messages and the first stored level, without storing a lower level.

use super::trace::{mask_of, CellSet, Trace, Walk, PORTS, SNAP_BITS, WRITE};
use super::CELLS;
use crate::field::eq::eq_table;
use crate::protocol::{zero, K};
use crate::field::simd::{mul, Mul, Wide, V};
use crate::subprotocols::twist::sparse::{CycleMajor, Level, Meta, MultiFold, Segment, Sink, Source, TailRow};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// Cycle rounds whose rows are built from the trace instead of stored: the matrix is first
/// materialized at this level. A virtual round costs a pass over the compact trace; the
/// materialized level halves with every extra one (measured on the M4: 6 at 2^21..2^22, 7 from
/// 2^23 on; on Zen 5, 7 from 2^22 on, which shortens bignum-mul's cycle rounds at n = 22,
/// while 6, 7 and 8 are within noise at n = 24).
pub(super) fn virtual_rounds(n: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    let seven = 22;
    #[cfg(not(target_arch = "x86_64"))]
    let seven = 23;
    match n {
        n if n >= seven => 7,
        21.. => 6,
        _ => 5,
    }
}

/// The rows of any level, built from the trace (`sparse::Source`) for NT terms and NQ value
/// points. A row of level i is a block of B = 2^i cycles bound at r with weights w_c = eq(r, c):
///   ra_tau(k) = sum_c w_c comb_tau[ports of cycle c at k],
///   Val_q(k) = fold_q(k's word at the block start) + sum_{writes to k at c} S_c fold_q(inc_c),
/// with S_c = sum_{c' > c} w_c' (fold_q is F2-linear and Val changes only at writes). Passes walk
/// the trace in order and keep every register's fold current (one fold per write), so a cell's
/// value at a block start is read, not folded.
pub(super) struct Rows<'a, const NT: usize, const NQ: usize> {
    trace: &'a Trace<'a>,
    comb: [[K; 8]; NT],
    mf: &'a MultiFold,
    /// The level first stored (the virtual rounds' count).
    stored: usize,
    /// Its rows' entry counts, recorded by the last virtual round's pass (whose pairs are those rows), for the
    /// pairs before the tail's.
    counts: std::sync::Mutex<Vec<u32>>,
}

impl<'a, const NT: usize, const NQ: usize> Rows<'a, NT, NQ> {
    pub fn new(trace: &'a Trace<'a>, comb: [[K; 8]; NT], mf: &'a MultiFold, stored: usize) -> Self {
        Rows { trace, comb, mf, stored, counts: std::sync::Mutex::new(Vec::new()) }
    }
}

pub(super) struct RowsLevel<'a, const NT: usize, const NQ: usize> {
    src: &'a Rows<'a, NT, NQ>,
    block: usize,
    /// w_c comb_tau[mask] at (c 8 + mask).
    wcomb: Vec<[K; NT]>,
    /// S_c = sum_{c' > c} w_c'.
    suffix: Vec<K>,
}

impl<const NT: usize, const NQ: usize> Source for Rows<'_, NT, NQ> {
    type Level<'s>
        = RowsLevel<'s, NT, NQ>
    where
        Self: 's;

    fn level(&self, r: &[K]) -> RowsLevel<'_, NT, NQ> {
        let w = eq_table(r);
        let block = w.len();
        let mut suffix = vec![zero(); block];
        let mut acc = zero();
        for c in (0..block).rev() {
            suffix[c] = acc;
            acc += w[c];
        }
        let wcomb = (0..block * 8).map(|i| std::array::from_fn(|t| w[i / 8] * self.comb[t][i % 8])).collect();
        RowsLevel { src: self, block, wcomb, suffix }
    }
}

/// Parallel tasks over `items` units of `unit` cycles each: (first unit, end unit) ranges.
fn tasks(items: usize, unit: usize) -> impl IndexedParallelIterator<Item = (usize, usize)> {
    // Whole snapshot chunks per task when they fit, so walks start at a snapshot.
    let ch = crate::subprotocols::twist::chunk_len(items).next_multiple_of(((1usize << SNAP_BITS) / unit).max(1));
    (0..items.div_ceil(ch)).into_par_iter().map(move |k| (k * ch, ((k + 1) * ch).min(items)))
}

/// Per cell and half of a block pair, its ra (set when the cell is in that half).
type HalfRa<const NT: usize> = [[MaybeUninit<[K; NT]>; CELLS]; 2];

impl<const NT: usize, const NQ: usize> RowsLevel<'_, NT, NQ> {
    /// Push row `row`'s entries, with `walk` at the row's first cycle (advanced past it).
    fn row_walk<W: Sink>(&self, walk: &mut Walk<NQ>, row: usize, w: &mut W) {
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        // Per-cell accumulators, initialized on a cell's first touch in this row.
        let mut ra: [MaybeUninit<[K; NT]>; CELLS] = [const { MaybeUninit::uninit() }; CELLS];
        let mut val: [MaybeUninit<[K; NQ]>; CELLS] = [const { MaybeUninit::uninit() }; CELLS];
        let mut first: [MaybeUninit<u64>; CELLS] = [const { MaybeUninit::uninit() }; CELLS];
        let mut touched = CellSet::default();
        let zero_cells = tr.zero;
        for c in 0..b {
            let u = row * b + c;
            let a = tr.ports(u);
            for p in 0..PORTS {
                let col = a[p];
                if zero_cells.has(col) {
                    continue;
                }
                if !touched.has(col) {
                    touched.insert(col);
                    first[col].write(walk.regs[col]);
                    ra[col].write([zero(); NT]);
                    val[col].write(walk.folded[col]);
                }
                if (p > 0 && a[0] == a[p]) || (p > 1 && a[1] == a[p]) {
                    continue;
                }
                let wc = &self.wcomb[c * 8 + mask_of(&a, col)];
                // SAFETY: cell `col` was initialized above (touched).
                let acc = unsafe { ra[col].assume_init_mut() };
                for t in 0..NT {
                    acc[t] += wc[t];
                }
            }
            let inc = tr.inc[u];
            if inc != 0 {
                let col = a[WRITE];
                let f = mf.fold::<NQ>(inc);
                let sw = self.suffix[c];
                if sw != zero() {
                    // SAFETY: the written cell is one of this cycle's (touched) cells.
                    let acc = unsafe { val[col].assume_init_mut() };
                    for q in 0..NQ {
                        acc[q] += sw * f[q];
                    }
                }
                walk.write(col, inc, &f);
            }
        }
        while let Some(col) = touched.pop() {
            // SAFETY: every cell of `touched` is initialized.
            let (ra, val, first) = unsafe { (ra[col].assume_init_ref(), val[col].assume_init_ref(), first[col].assume_init()) };
            w.push(Meta { prev: first, next: walk.regs[col], col: col as u32 }, ra, val);
        }
    }

    /// Walk the block pair m (rows 2m, 2m+1 of this level, `walk` at its first cycle and advanced
    /// past it) and call `visit(acc, ra, in_h, col, ve, vo)` for every cell it touches: its ra per half
    /// (set for the halves of `in_h` that hold the cell) and its even and odd values. A cell's even
    /// value is fold(start) + its even write terms, its odd value fold(start) + the sum of the even
    /// writes' fold(inc) + its odd write terms; a cell absent from a half has ra = 0 there and the
    /// same formula gives its constant value. Cells whose value is always zero (`Trace::zero`) are left out.
    /// Returns the number of cells visited.
    #[inline(always)]
    fn pair_cells<A>(&self, walk: &mut Walk<NQ>, m: usize, acc: &mut A, visit: impl Fn(&mut A, &HalfRa<NT>, [CellSet; 2], usize, &[K; NQ], &[K; NQ])) -> usize {
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        // Per cell and half: ra and write terms, set on first use (masks `in_h`, `wr_h`); the sum
        // of the even writes' fold(inc) (set with `wr_h[0]`); the folded word at the block start.
        let mut ra: HalfRa<NT> = [[const { MaybeUninit::uninit() }; CELLS]; 2];
        let mut wv: [[MaybeUninit<[K; NQ]>; CELLS]; 2] = [[const { MaybeUninit::uninit() }; CELLS]; 2];
        let mut finc: [MaybeUninit<[K; NQ]>; CELLS] = [const { MaybeUninit::uninit() }; CELLS];
        let mut start: [MaybeUninit<[K; NQ]>; CELLS] = [const { MaybeUninit::uninit() }; CELLS];
        let (mut touched, mut in_h, mut wr_h): (CellSet, [CellSet; 2], [CellSet; 2]) = Default::default();
        let zero_cells = tr.zero;
        for c in 0..2 * b {
            let u = 2 * m * b + c;
            let (half, cc) = (c / b, c % b);
            let a = tr.ports(u);
            for p in 0..PORTS {
                let col = a[p];
                if zero_cells.has(col) {
                    continue;
                }
                if !touched.has(col) {
                    touched.insert(col);
                    start[col].write(walk.folded[col]);
                }
                if (p > 0 && a[0] == a[p]) || (p > 1 && a[1] == a[p]) {
                    continue;
                }
                let wc = &self.wcomb[cc * 8 + mask_of(&a, col)];
                if !in_h[half].has(col) {
                    in_h[half].insert(col);
                    ra[half][col].write(*wc);
                } else {
                    // SAFETY: set on this half's first use of the cell (in_h).
                    let acc = unsafe { ra[half][col].assume_init_mut() };
                    for t in 0..NT {
                        acc[t] += wc[t];
                    }
                }
            }
            let inc = tr.inc[u];
            if inc != 0 {
                let col = a[WRITE];
                let sw = self.suffix[cc];
                let f = mf.fold::<NQ>(inc);
                if half == 0 || sw != zero() {
                    let term: [K; NQ] = std::array::from_fn(|q| sw * f[q]);
                    if !wr_h[half].has(col) {
                        wr_h[half].insert(col);
                        wv[half][col].write(term);
                        if half == 0 {
                            finc[col].write(f);
                        }
                    } else {
                        // SAFETY: set on this half's first write to the cell (wr_h).
                        let acc = unsafe { wv[half][col].assume_init_mut() };
                        for q in 0..NQ {
                            acc[q] += term[q];
                        }
                        if half == 0 {
                            // SAFETY: set with wv[0][col].
                            let fi = unsafe { finc[col].assume_init_mut() };
                            for q in 0..NQ {
                                fi[q] += f[q];
                            }
                        }
                    }
                }
                walk.write(col, inc, &f);
            }
        }
        let cells = touched.len();
        while let Some(col) = touched.pop() {
            // SAFETY: each read below is guarded by the mask that records its write.
            let fs = unsafe { start[col].assume_init() };
            let (mut ve, mut vo) = (fs, fs);
            if wr_h[0].has(col) {
                let (w0, fi) = unsafe { (wv[0][col].assume_init_ref(), finc[col].assume_init_ref()) };
                for q in 0..NQ {
                    ve[q] += w0[q];
                    vo[q] += fi[q];
                }
            }
            if wr_h[1].has(col) {
                let w1 = unsafe { wv[1][col].assume_init_ref() };
                for q in 0..NQ {
                    vo[q] += w1[q];
                }
            }
            visit(acc, &ra, in_h, col, &ve, &vo);
        }
        cells
    }

    /// Padding-aware: the halted tail's cells (its ports' distinct cells but the zero ones, ascending) with their
    /// words, ra (comb of the cell's access mask: a row's eq weights sum to 1) and folded values.
    fn tail_cells(&self) -> Vec<(usize, u64, [K; NT], [K; NQ])> {
        let tr = self.src.trace;
        let (a, regs) = (tr.ports(tr.len() - 1), tr.regs_at(tr.tail));
        let mut cells: Vec<usize> = a.into_iter().filter(|&c| !tr.zero.has(c)).collect();
        cells.sort_unstable();
        cells.dedup();
        cells.into_iter().map(|c| (c, regs[c], std::array::from_fn(|t| self.src.comb[t][mask_of(&a, c)]), self.src.mf.fold::<NQ>(regs[c]))).collect()
    }

    /// The tail's pairs of rows of this level (pairs from the first one holding only tail cycles):
    /// each is two equal rows, so it adds its eq weight times (X, X, 0) per term, X = sum over the
    /// tail's cells of ra Val (q(1) left zero without `s1`).
    fn tail_message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]> {
        let tr = self.src.trace;
        let (live, pairs) = (tr.tail.div_ceil(2 * self.block), tr.len() / (2 * self.block));
        if live >= pairs {
            return vec![[zero(); 3]; terms.len()];
        }
        let cells = self.tail_cells();
        terms
            .iter()
            .enumerate()
            .map(|(t, &(j, _, q))| {
                let x = cells.iter().fold(zero(), |acc, (_, _, ra, val)| acc + ra[t] * val[q]);
                let v = crate::subprotocols::sumcheck::tail::hole_mass(&e[j], live..pairs) * x;
                [v, if s1 { v } else { zero() }, zero()]
            })
            .collect()
    }
}

impl<const NT: usize, const NQ: usize> Level for RowsLevel<'_, NT, NQ> {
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
        let mut walk = Walk::at(self.src.trace, self.src.mf, row * self.block);
        self.row_walk(&mut walk, row, w);
    }

    /// Segments walk their rows in order from one register snapshot.
    fn materialize(&self, rows: usize, stride: usize) -> CycleMajor {
        self.materialize_then(rows, stride, |_, _| ()).0
    }

    /// The row counts come from the last virtual round's pass where it recorded them (the rows before the tail's).
    fn materialize_then<B: Send>(&self, rows: usize, stride: usize, after: impl Fn(usize, &Segment) -> B + Sync) -> (CycleMajor, Vec<B>) {
        let (tr, mf, b) = (self.src.trace, self.src.mf, self.block);
        let recorded = std::mem::take(&mut *self.src.counts.lock().unwrap());
        let recorded = if b == 1 << self.src.stored { recorded } else { Vec::new() };
        let count = |row: usize| recorded.get(row).map_or_else(|| self.count(row), |&c| c as usize);
        CycleMajor::build_with_then(rows, stride, count, |row| Walk::<NQ>::at(tr, mf, row * b), |walk, row, w| self.row_walk(walk, row, w), after, self.tail())
    }

    /// The pair messages directly from the trace ([`Self::pair_cells`]), equal, value for value, to
    /// the stored rows'.
    ///
    /// Padding-aware: the passes read the pairs up to the tail's and add the tail's pairs in closed
    /// form (`tail_message`).
    fn message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]> {
        let terms: &[(usize, usize, usize); NT] = terms.try_into().expect("term count");
        assert!(terms.iter().enumerate().all(|(t, &(_, a, q))| a == t && q < NQ), "register layout");
        let mut q = if s1 { self.message_impl::<true>(terms, e) } else { self.message_impl::<false>(terms, e) };
        for (a, b) in q.iter_mut().zip(self.tail_message(terms, e, s1)) {
            for x in 0..3 {
                a[x] += b[x];
            }
        }
        q
    }
}

/// A block's pair sum, as unreduced products reduced once per block (register virtual rounds
/// 1.08x on the M4 at 2^24).
#[derive(Clone, Copy, Default)]
struct PairSum(crate::field::eq::Acc);

impl PairSum {
    #[inline(always)]
    fn madd(&mut self, a: K, b: K) {
        jolt_algebra::Accumulator::fmadd(&mut self.0, a, b);
    }

    #[inline(always)]
    fn get(self) -> K {
        jolt_algebra::Accumulator::reduce(self.0)
    }
}

/// Add one cell's products to the pair sums: S0 += ra_e ve, S1 += ra_o vo, S_inf += (ra_e + ra_o)
/// (ve + vo), with ra = 0 in a half the cell is absent from (those products are skipped).
#[inline(always)]
fn products<const NT: usize, const NQ: usize, const S1: bool>(
    s: &mut [[PairSum; 3]; NT],
    qs: &[usize; NT],
    ra: &HalfRa<NT>,
    in_h: [CellSet; 2],
    col: usize,
    ve: &[K; NQ],
    vo: &[K; NQ],
) {
    let (ie, io) = (in_h[0].has(col), in_h[1].has(col));
    // SAFETY: ra[h][col] is set exactly when cell `col` is in in_h[h].
    let (re, ro) = unsafe { (ie.then(|| ra[0][col].assume_init_ref()), io.then(|| ra[1][col].assume_init_ref())) };
    for t in 0..NT {
        let q = qs[t];
        let vs = ve[q] + vo[q];
        match (re, ro) {
            (Some(re), Some(ro)) => {
                s[t][0].madd(re[t], ve[q]);
                if S1 {
                    s[t][1].madd(ro[t], vo[q]);
                }
                s[t][2].madd(re[t] + ro[t], vs);
            }
            (Some(re), None) => {
                s[t][0].madd(re[t], ve[q]);
                s[t][2].madd(re[t], vs);
            }
            (None, Some(ro)) => {
                if S1 {
                    s[t][1].madd(ro[t], vo[q]);
                }
                s[t][2].madd(ro[t], vs);
            }
            (None, None) => unreachable!(),
        }
    }
}

/// Lane l of group g is f(4g + l) for 4g + l < NT, zero beyond.
#[cfg(zmm)]
#[inline(always)]
fn lanes<const NT: usize>(g: usize, f: impl Fn(usize) -> K) -> crate::field::simd::V4 {
    crate::field::simd::V4::from_lanes(std::array::from_fn(|l| if 4 * g + l < NT { V::of(f(4 * g + l)) } else { V::zero() }))
}

/// `products` with term t in lane t mod 4 of group t / 4 (LG groups): S0 += ra_e ve, S1 += ra_o
/// vo, S_inf += (ra_e + ra_o)(ve + vo) lane by lane, `qs[t]` the value slot of term t.
#[cfg(zmm)]
#[inline(always)]
fn products4<const NT: usize, const NQ: usize, const S1: bool, const LG: usize>(
    s: &mut [[crate::field::simd::Wide4; LG]; 3],
    qs: &[usize; NT],
    ra: &HalfRa<NT>,
    in_h: [CellSet; 2],
    col: usize,
    ve: &[K; NQ],
    vo: &[K; NQ],
) {
    let (ie, io) = (in_h[0].has(col), in_h[1].has(col));
    // SAFETY: ra[h][col] is set exactly when cell `col` is in in_h[h].
    let (re, ro) = unsafe { (ie.then(|| ra[0][col].assume_init_ref()), io.then(|| ra[1][col].assume_init_ref())) };
    for g in 0..LG {
        let (ve4, vo4) = (lanes::<NT>(g, |t| ve[qs[t]]), lanes::<NT>(g, |t| vo[qs[t]]));
        let vs4 = ve4.add(vo4);
        match (re, ro) {
            (Some(re), Some(ro)) => {
                let (re4, ro4) = (lanes::<NT>(g, |t| re[t]), lanes::<NT>(g, |t| ro[t]));
                s[0][g].madd2(re4, ve4);
                if S1 {
                    s[1][g].madd2(ro4, vo4);
                }
                s[2][g].madd2(re4.add(ro4), vs4);
            }
            (Some(re), None) => {
                let re4 = lanes::<NT>(g, |t| re[t]);
                s[0][g].madd2(re4, ve4);
                s[2][g].madd2(re4, vs4);
            }
            (None, Some(ro)) => {
                let ro4 = lanes::<NT>(g, |t| ro[t]);
                if S1 {
                    s[1][g].madd2(ro4, vo4);
                }
                s[2][g].madd2(ro4, vs4);
            }
            (None, None) => unreachable!(),
        }
    }
}

/// Sum per-task message parts.
fn sum_parts<const NT: usize>(parts: Vec<[[K; 3]; NT]>) -> Vec<[K; 3]> {
    let mut total = [[zero(); 3]; NT];
    for g in parts {
        for t in 0..NT {
            for x in 0..3 {
                total[t][x] += g[t][x];
            }
        }
    }
    total.to_vec()
}

impl<const NT: usize, const NQ: usize> RowsLevel<'_, NT, NQ> {
    /// The first round's message (level 0, one cycle per row) in closed form. With w_t(p) the
    /// weight of port p in term t's address slot (comb[t][1 << p]) and F_q the fold of value
    /// slot q, a cycle's cells contribute sum_p w_t(p) F_q(prev_p) (ports on one cell share its
    /// value, and comb adds their weights), so for the pair (2m, 2m+1):
    ///   S0 = sum_p w_t(p) F_q(prev_p(2m)),   S1 = sum_p w_t(p) F_q(prev_p(2m + 1)),
    /// and in S_inf = sum_cells (ra_e + ra_o)(v_e + v_o) only the cell written at 2m changes
    /// value (v_e + v_o = F_q(inc(2m))), with ra_e + ra_o = comb[t][ports on it at 2m] +
    /// comb[t][ports on it at 2m + 1]. Equal to the general pair messages, value for value.
    #[allow(clippy::needless_range_loop)]
    fn message_cycles<const S1: bool>(&self, terms: &[(usize, usize, usize); NT], e: &[Vec<K>]) -> Vec<[K; 3]> {
        #[cfg(zmm)]
        if NT <= 4 {
            return self.message_cycles4::<S1, 1>(terms, e);
        } else if NT <= 8 {
            return self.message_cycles4::<S1, 2>(terms, e);
        }
        let (tr, comb, mf) = (self.src.trace, &self.src.comb, self.src.mf);
        let pw: [[Mul; PORTS]; NT] = std::array::from_fn(|t| [1, 2, 4].map(|mask| Mul::new(comb[t][mask])));
        // sum_p w_t(p) F_q(prev_p) at a cycle with ports `a`, one reduction.
        let ports_sum = |fr: &[[K; NQ]; CELLS], a: &[usize; PORTS], t: usize| -> V {
            let q = terms[t].2;
            let mut s = Wide::zero();
            for p in 0..PORTS {
                s.madd(&pw[t][p], V::of(fr[a[p]][q]));
            }
            s.reduced()
        };
        let parts: Vec<[[K; 3]; NT]> = tasks(tr.tail.div_ceil(2), 2)
            .map(|(lo, hi)| {
                let mut walk = Walk::<NQ>::at(tr, mf, 2 * lo);
                // The task's eq-weighted sums stay unreduced (one reduction each at the end).
                let mut g = [[Wide::zero(); 3]; NT];
                for m in lo..hi {
                    let (a0, a1) = (tr.ports(2 * m), tr.ports(2 * m + 1));
                    let w: [Mul; NT] = std::array::from_fn(|t| Mul::new(e[terms[t].0][m]));
                    for t in 0..NT {
                        g[t][0].madd(&w[t], ports_sum(&walk.folded, &a0, t));
                    }
                    let inc0 = tr.inc[2 * m];
                    if inc0 != 0 {
                        let c = a0[WRITE];
                        let f = mf.fold::<NQ>(inc0);
                        let (m0, m1) = (mask_of(&a0, c), mask_of(&a1, c));
                        for t in 0..NT {
                            let q = terms[t].2;
                            g[t][2].madd(&w[t], mul(V::of(comb[t][m0]).add(V::of(comb[t][m1])), V::of(f[q])));
                        }
                        walk.write(c, inc0, &f);
                    }
                    if S1 {
                        for t in 0..NT {
                            g[t][1].madd(&w[t], ports_sum(&walk.folded, &a1, t));
                        }
                    }
                    let inc1 = tr.inc[2 * m + 1];
                    if inc1 != 0 {
                        walk.write(a1[WRITE], inc1, &mf.fold::<NQ>(inc1));
                    }
                }
                g.map(|x| x.map(Wide::get))
            })
            .collect();
        sum_parts(parts)
    }

    /// `message_cycles` with the terms in the lanes of LG ZMM registers (at most 4 LG terms).
    #[cfg(zmm)]
    fn message_cycles4<const S1: bool, const LG: usize>(&self, terms: &[(usize, usize, usize); NT], e: &[Vec<K>]) -> Vec<[K; 3]> {
        use crate::field::simd::{mul4, Mul4, Wide4, V4};
        let (tr, comb, mf) = (self.src.trace, &self.src.comb, self.src.mf);
        let qs: [usize; NT] = std::array::from_fn(|t| terms[t].2);
        let pw: [[Mul4; LG]; PORTS] = std::array::from_fn(|p| std::array::from_fn(|g| Mul4::of(lanes::<NT>(g, |t| comb[t][1 << p]))));
        // sum_p w_t(p) F_q(prev_p) at a cycle with ports `a`, term lanes of group g, one reduction.
        let ports_sum = |fr: &[[K; NQ]; CELLS], a: &[usize; PORTS], g: usize| -> V4 {
            let mut s = Wide4::zero();
            for p in 0..PORTS {
                s.madd(&pw[p][g], lanes::<NT>(g, |t| fr[a[p]][qs[t]]));
            }
            s.reduced()
        };
        let parts: Vec<[[K; 3]; NT]> = tasks(tr.tail.div_ceil(2), 2)
            .map(|(lo, hi)| {
                let mut walk = Walk::<NQ>::at(tr, mf, 2 * lo);
                let mut acc = [[Wide4::zero(); LG]; 3];
                for m in lo..hi {
                    let (a0, a1) = (tr.ports(2 * m), tr.ports(2 * m + 1));
                    let w: [Mul4; LG] = std::array::from_fn(|g| Mul4::of(lanes::<NT>(g, |t| e[terms[t].0][m])));
                    for g in 0..LG {
                        acc[0][g].madd(&w[g], ports_sum(&walk.folded, &a0, g));
                    }
                    let inc0 = tr.inc[2 * m];
                    if inc0 != 0 {
                        let c = a0[WRITE];
                        let f = mf.fold::<NQ>(inc0);
                        let (m0, m1) = (mask_of(&a0, c), mask_of(&a1, c));
                        for g in 0..LG {
                            acc[2][g].madd(&w[g], mul4(lanes::<NT>(g, |t| comb[t][m0] + comb[t][m1]), lanes::<NT>(g, |t| f[qs[t]])));
                        }
                        walk.write(c, inc0, &f);
                    }
                    if S1 {
                        for g in 0..LG {
                            acc[1][g].madd(&w[g], ports_sum(&walk.folded, &a1, g));
                        }
                    }
                    let inc1 = tr.inc[2 * m + 1];
                    if inc1 != 0 {
                        walk.write(a1[WRITE], inc1, &mf.fold::<NQ>(inc1));
                    }
                }
                let r = acc.map(|x| x.map(|y| y.reduced().lanes()));
                std::array::from_fn(|t| std::array::from_fn(|x| r[x][t / 4][t % 4].get()))
            })
            .collect();
        sum_parts(parts)
    }

    /// The pair messages of the levels of two or more cycles per row ([`Self::pair_cells`]); level
    /// 0 is [`Self::message_cycles`].
    #[allow(clippy::needless_range_loop)]
    fn message_impl<const S1: bool>(&self, terms: &[(usize, usize, usize); NT], e: &[Vec<K>]) -> Vec<[K; 3]> {
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        if b == 1 {
            return self.message_cycles::<S1>(terms, e);
        }
        let qs: [usize; NT] = std::array::from_fn(|t| terms[t].2);
        #[cfg(zmm)]
        if NT <= 4 {
            return self.message_impl4::<S1, 1>(terms, e);
        } else if NT <= 8 {
            return self.message_impl4::<S1, 2>(terms, e);
        }
        let record = self.records_counts();
        let parts: Vec<([[K; 3]; NT], Vec<u32>)> = tasks(tr.tail.div_ceil(2 * b), 2 * b)
            .map(|(lo, hi)| {
                let mut walk = Walk::<NQ>::at(tr, mf, 2 * lo * b);
                let mut g = [[zero(); 3]; NT];
                let mut counts = Vec::with_capacity(if record { hi - lo } else { 0 });
                for m in lo..hi {
                    let mut s = [[PairSum::default(); 3]; NT];
                    let cells = self.pair_cells(&mut walk, m, &mut s, |s, ra, in_h, col, ve, vo| products::<NT, NQ, S1>(s, &qs, ra, in_h, col, ve, vo));
                    if record {
                        counts.push(cells as u32);
                    }
                    for t in 0..NT {
                        let w = e[terms[t].0][m];
                        for x in 0..3 {
                            if x != 1 || S1 {
                                g[t][x] += w * s[t][x].get();
                            }
                        }
                    }
                }
                (g, counts)
            })
            .collect();
        self.sum_parts_recording(parts, record)
    }

    /// Whether this level's pairs are the rows of the first stored level (the last virtual round).
    fn records_counts(&self) -> bool {
        2 * self.block == 1 << self.src.stored
    }

    /// `sum_parts`, keeping the parts' pair counts (in pair order) for the materialization when `record`.
    fn sum_parts_recording(&self, parts: Vec<([[K; 3]; NT], Vec<u32>)>, record: bool) -> Vec<[K; 3]> {
        let (sums, counts): (Vec<[[K; 3]; NT]>, Vec<Vec<u32>>) = parts.into_iter().unzip();
        if record {
            *self.src.counts.lock().unwrap() = counts.concat();
        }
        sum_parts(sums)
    }

    /// `message_impl` with the terms in the lanes of LG ZMM registers (at most 4 LG terms): each
    /// cell's products and each block's weighting are one ZMM product per sum and group instead
    /// of one per term.
    #[cfg(zmm)]
    fn message_impl4<const S1: bool, const LG: usize>(&self, terms: &[(usize, usize, usize); NT], e: &[Vec<K>]) -> Vec<[K; 3]> {
        use crate::field::simd::{Mul4, Wide4};
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        let qs: [usize; NT] = std::array::from_fn(|t| terms[t].2);
        let record = self.records_counts();
        let parts: Vec<([[K; 3]; NT], Vec<u32>)> = tasks(tr.tail.div_ceil(2 * b), 2 * b)
            .map(|(lo, hi)| {
                let mut walk = Walk::<NQ>::at(tr, mf, 2 * lo * b);
                let mut g4 = [[Wide4::zero(); LG]; 3];
                let mut counts = Vec::with_capacity(if record { hi - lo } else { 0 });
                for m in lo..hi {
                    let mut s = [[Wide4::zero(); LG]; 3];
                    let cells = self.pair_cells(&mut walk, m, &mut s, |s, ra, in_h, col, ve, vo| products4::<NT, NQ, S1, LG>(s, &qs, ra, in_h, col, ve, vo));
                    if record {
                        counts.push(cells as u32);
                    }
                    for g in 0..LG {
                        let w = Mul4::of(lanes::<NT>(g, |t| e[terms[t].0][m]));
                        for x in 0..3 {
                            if x != 1 || S1 {
                                g4[x][g].madd(&w, s[x][g].reduced());
                            }
                        }
                    }
                }
                let r = g4.map(|a| a.map(|y| y.reduced().lanes()));
                (std::array::from_fn(|t| std::array::from_fn(|x| r[x][t / 4][t % 4].get())), counts)
            })
            .collect();
        self.sum_parts_recording(parts, record)
    }
}
