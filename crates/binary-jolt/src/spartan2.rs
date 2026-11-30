//! Kernels of the virtual Spartan relations (README 5.1), and split-eq cycle weights shared with
//! other stages.
//!
//! F2 relation, cycles first. With row weights w_r the cycle phase sums, over u in {0,1}^n,
//! eq(tau_u, u) sum_r w_r (A_r B_r + C_r)(u), where A_r, B_r, C_r are the multilinear extensions
//! in u of the row bits. Rounds 0..l use small-value sums: the extension of a bit column to the
//! grid {0,1,inf}^l (inf = leading coefficient) is still bit valued, the inf value being a XOR, so
//! per block of 2^l cycles every grid product is an AND of row vectors, combined over rows with
//! byte tables. At Boolean points the summand is the row residual, zero for a satisfying witness,
//! and C vanishes at every point with an inf coordinate; so only A B at the 3^l - 2^l non-Boolean
//! points is accumulated. Round l reads the row bit planes again with eq tables of the bound
//! challenges, and from round l + 1 on per-row tables, built the same way, are folded.

use crate::eq::{eq_table, eq_table_par, hole_blocks, hole_mass, reuse, Acc, ByteTables, Hole};
use std::ops::Range;
use crate::simd::{Mul, Wide, V};
use crate::witness::{transpose64, Planes};
use jolt_algebra::{Accumulator, F128};
use rayon::prelude::*;

type K = F128;

#[inline]
fn zero() -> K {
    K::from_raw(0)
}

/// Rows of the F2 relation as z indices of (A, B, C).
pub type F2Rows = [[Vec<usize>; 3]];

/// The z columns of rows `rows`.
fn f2_columns(rows: &F2Rows) -> Vec<usize> {
    rows.iter().flat_map(|r| r.iter().flatten().copied()).collect()
}
/// Row vectors are held in two words per cycle.
pub const MAX_ROWS: usize = 128;
/// Low cycle bits handled inside one parallel task; eq weights over cycles split there.
pub const TASK_BITS: usize = 12;

/// Bit-plane words of one 64-cycle chunk: out[r] bit t is side `side` of row r at cycle t.
#[inline]
pub fn row_words(rows: &F2Rows, side: usize, cw: &[u64], out: &mut [u64; MAX_ROWS]) {
    for (o, row) in out.iter_mut().zip(rows) {
        *o = row[side].iter().fold(0, |acc, &y| acc ^ cw[y]);
    }
}

/// Cycle-major row vectors of a chunk: out[t] = (rows 0..64, rows 64..128) at cycle t.
fn row_vectors(words: &[u64; MAX_ROWS], rows: usize) -> [[u64; 2]; 64] {
    let mut out = [[0u64; 2]; 64];
    for half in 0..rows.div_ceil(64) {
        let mut m = [0u64; 64];
        m.copy_from_slice(&words[64 * half..64 * half + 64]);
        transpose64(&mut m);
        for (o, &v) in out.iter_mut().zip(&m) {
            o[half] = v;
        }
    }
    out
}

/// The grid {0,1,inf}^l, indexed in base 3 with digit k for cycle variable k (2 stands for inf).
pub struct Grid {
    pub l: usize,
    /// Base-3 index of each Boolean point b (bit k of b is digit k).
    pub(crate) binary: Vec<usize>,
    /// (dst, src0, src1): dst has its highest inf digit at some k, and src0, src1 replace that digit
    /// by 0 and 1, so the value at dst is their XOR. Sources precede destinations; the dst are
    /// exactly the non-Boolean points.
    pub(crate) steps: Vec<(usize, usize, usize)>,
}

impl Grid {
    pub fn new(l: usize) -> Self {
        let p3 = |k: usize| 3usize.pow(k as u32);
        let enc = |bits: usize, from: usize, count: usize| (0..count).map(|j| ((bits >> j) & 1) * p3(from + j)).sum::<usize>();
        let binary = (0..1usize << l).map(|b| enc(b, 0, l)).collect();
        let mut steps = Vec::with_capacity(p3(l) - (1 << l));
        for k in 0..l {
            for hi in 0..1usize << (l - k - 1) {
                let above = enc(hi, k + 1, l - k - 1);
                for below in 0..p3(k) {
                    let b = above + below;
                    steps.push((b + 2 * p3(k), b, b + p3(k)));
                }
            }
        }
        Grid { l, binary, steps }
    }

    /// Number of grid points, 3^l.
    pub fn points(&self) -> usize {
        3usize.pow(self.l as u32)
    }
}

/// Q(w) = sum_beta eq(tau_u[l..], beta) sum_r w_r (A_r B_r)(w, beta) for every non-Boolean grid
/// point w of the low l cycle variables, beta indexing blocks of 2^l cycles. Boolean entries are 0:
/// there the summand is the residual, which a satisfying witness makes zero. Padding-aware: the
/// tasks within the tail chunks are not read; a block of 2^l equal cycles (the tail's)
/// adds nothing to any non-Boolean point, where the extension's inf coordinate is the XOR of
/// equal rows, 0.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
pub fn small_value_sums(rows: &F2Rows, planes: &Planes, grid: &Grid, tau_u: &[K], weights: &[K], tail: &Range<usize>) -> Vec<K> {
    let plan = planes.plan(&f2_columns(rows));
    let (n, l) = (tau_u.len(), grid.l);
    assert!(l <= 6 && n >= 6 && rows.len() <= MAX_ROWS && planes.words << 6 == 1 << n);
    let task = n.min(TASK_BITS);
    let lo = eq_table(&tau_u[l..task]);
    let hi = eq_table_par(&tau_u[task..]);
    let tabs = ByteTables::new(weights);
    let chunks = 1usize << (task - 6);
    let per_chunk = 64 >> l;
    let size = grid.points();
    let hole = hole_blocks(hi.len(), chunks, tail);
    hi.par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        .map(|(h, &eh)| {
            // Per grid point, the task's eq-weighted sums stay unreduced (one reduction each).
            let mut acc = vec![Wide::zero(); size];
            let mut ga = vec![[0u64; 2]; size];
            let mut gb = vec![[0u64; 2]; size];
            let (mut wa, mut wb) = ([0u64; MAX_ROWS], [0u64; MAX_ROWS]);
            let mut buf = planes.buf();
            for c in 0..chunks {
                let cw = planes.chunk_plan(h * chunks + c, plan.as_ref(), &mut buf);
                row_words(rows, 0, cw, &mut wa);
                row_words(rows, 1, cw, &mut wb);
                let (va, vb) = (row_vectors(&wa, rows.len()), row_vectors(&wb, rows.len()));
                for blk in 0..per_chunk {
                    let e = Mul::new(lo[c * per_chunk + blk]);
                    for (b, &i) in grid.binary.iter().enumerate() {
                        ga[i] = va[(blk << l) | b];
                        gb[i] = vb[(blk << l) | b];
                    }
                    for &(d, s0, s1) in &grid.steps {
                        let x = [ga[s0][0] ^ ga[s1][0], ga[s0][1] ^ ga[s1][1]];
                        let y = [gb[s0][0] ^ gb[s1][0], gb[s0][1] ^ gb[s1][1]];
                        ga[d] = x;
                        gb[d] = y;
                        let xy = [x[0] & y[0], x[1] & y[1]];
                        // Many grid products vanish (guards); their table sums are zero.
                        if xy[0] | xy[1] != 0 {
                            acc[d].madd(&e, V::of(tabs.sum_bits(&xy)));
                        }
                    }
                }
            }
            acc.iter().map(|&a| eh * a.get()).collect::<Vec<K>>()
        })
        .reduce(
            || vec![zero(); size],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        )
}

/// `small_value_sums` with the grid steps' weighted sums in ZMM lanes: four consecutive steps (each
/// destination point is one step's) per product with the block weight, instead of one each.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub fn small_value_sums(rows: &F2Rows, planes: &Planes, grid: &Grid, tau_u: &[K], weights: &[K], tail: &Range<usize>) -> Vec<K> {
    let plan = planes.plan(&f2_columns(rows));
    use crate::simd::{Mul4, Wide4, V4};
    let (n, l) = (tau_u.len(), grid.l);
    assert!(l <= 6 && n >= 6 && rows.len() <= MAX_ROWS && planes.words << 6 == 1 << n);
    let task = n.min(TASK_BITS);
    let lo = eq_table(&tau_u[l..task]);
    let hi = eq_table_par(&tau_u[task..]);
    let tabs = ByteTables::new(weights);
    let chunks = 1usize << (task - 6);
    let per_chunk = 64 >> l;
    let size = grid.points();
    let ns = grid.steps.len();
    let hole = hole_blocks(hi.len(), chunks, tail);
    hi.par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        .map(|(h, &eh)| {
            // Per step, the task's eq-weighted sums stay unreduced (one reduction each).
            let mut acc = vec![Wide4::zero(); ns.div_ceil(4)];
            let mut ga = vec![[0u64; 2]; size];
            let mut gb = vec![[0u64; 2]; size];
            let (mut wa, mut wb) = ([0u64; MAX_ROWS], [0u64; MAX_ROWS]);
            let mut buf = planes.buf();
            for c in 0..chunks {
                let cw = planes.chunk_plan(h * chunks + c, plan.as_ref(), &mut buf);
                row_words(rows, 0, cw, &mut wa);
                row_words(rows, 1, cw, &mut wb);
                let (va, vb) = (row_vectors(&wa, rows.len()), row_vectors(&wb, rows.len()));
                for blk in 0..per_chunk {
                    let e = Mul4::splat(&Mul::new(lo[c * per_chunk + blk]));
                    for (b, &i) in grid.binary.iter().enumerate() {
                        ga[i] = va[(blk << l) | b];
                        gb[i] = vb[(blk << l) | b];
                    }
                    for (g, a) in grid.steps.chunks(4).zip(acc.iter_mut()) {
                        let mut v = [V::zero(); 4];
                        let mut any = false;
                        for (&(d, s0, s1), vk) in g.iter().zip(v.iter_mut()) {
                            let x = [ga[s0][0] ^ ga[s1][0], ga[s0][1] ^ ga[s1][1]];
                            let y = [gb[s0][0] ^ gb[s1][0], gb[s0][1] ^ gb[s1][1]];
                            ga[d] = x;
                            gb[d] = y;
                            let xy = [x[0] & y[0], x[1] & y[1]];
                            // Many grid products vanish (guards); their table sums are zero.
                            if xy[0] | xy[1] != 0 {
                                *vk = V::of(tabs.sum_bits(&xy));
                                any = true;
                            }
                        }
                        if any {
                            a.madd(&e, V4::from_lanes(v));
                        }
                    }
                }
            }
            let mut out = vec![zero(); size];
            for (g, a) in grid.steps.chunks(4).zip(&acc) {
                for (&(d, _, _), v) in g.iter().zip(a.reduced().lanes()) {
                    out[d] = eh * v.get();
                }
            }
            out
        })
        .reduce(
            || vec![zero(); size],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        )
}

/// Lagrange weights of the grid points at r, base-3 indexed: per variable L_0 = 1 + x, L_1 = x,
/// L_inf = x (1 + x), so that p(x) = sum_d L_d(x) p(d) for p of degree <= 2 with p(inf) its
/// leading coefficient.
fn grid_weights(r: &[K]) -> Vec<K> {
    let one = K::from_raw(1);
    let mut w = vec![one];
    for &x in r {
        let l = [one + x, x, x * (one + x)];
        w = l.iter().flat_map(|&ld| w.iter().map(move |&v| v * ld)).collect();
    }
    w
}

/// (q(0), q(inf)) of round i = r.len() < l from the grid sums, where r are the earlier challenges
/// and `tau_mid` = tau_u[i+1..l]:
/// q(X) = sum_{v in grid^i} L_v(r) sum_{y in {0,1}^(l-i-1)} eq(tau_mid, y) Q(v, X, y).
pub fn small_round(q: &[K], r: &[K], tau_mid: &[K]) -> (K, K) {
    let lw = grid_weights(r);
    let p = lw.len();
    let ey = eq_table(tau_mid);
    let (mut q0, mut qi) = (Acc::default(), Acc::default());
    for (y, &e) in ey.iter().enumerate() {
        let base = 3 * p * (0..tau_mid.len()).map(|j| ((y >> j) & 1) * 3usize.pow(j as u32)).sum::<usize>();
        let (mut s0, mut si) = (Acc::default(), Acc::default());
        for (v, &w) in lw.iter().enumerate() {
            s0.fmadd(w, q[base + v]);
            si.fmadd(w, q[base + 2 * p + v]);
        }
        q0.fmadd(e, s0.reduce());
        qi.fmadd(e, si.reduce());
    }
    (q0.reduce(), qi.reduce())
}

/// sum_h e_h (x_h, y_h) over parallel parts (e_h, x_h, y_h).
pub fn sum_weighted(parts: impl ParallelIterator<Item = (K, K, K)>) -> (K, K) {
    let (a, b) = parts
        .map(|(e, x, y)| {
            let (mut a, mut b) = (Acc::default(), Acc::default());
            a.fmadd(e, x);
            b.fmadd(e, y);
            (a, b)
        })
        .reduce(
            || (Acc::default(), Acc::default()),
            |(mut a, mut b), (c, d)| {
                a.merge(c);
                b.merge(d);
                (a, b)
            },
        );
    (a.reduce(), b.reduce())
}

/// `sum_weighted` of `f(h)` over the blocks h < `blocks`, run in dependency waves: block h only after
/// block h/2 (wave k holds the blocks 2^(k-1) .. 2^k). A fold in place whose block h writes its
/// outputs where block h/2 read its inputs (and behind its own reads for h = 0) never overwrites a
/// value before it is read, and the writes of a wave never meet its reads. The sums are exact field
/// sums, so they equal `sum_weighted`'s in any order.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub fn sum_weighted_waves(blocks: usize, f: impl Fn(usize) -> (K, K, K) + Sync + Send) -> (K, K) {
    let (mut a, mut b) = (zero(), zero());
    let mut start = 0;
    while start < blocks {
        let end = (2 * start).clamp(1, blocks);
        let (x, y) = sum_weighted((start..end).into_par_iter().map(&f));
        a += x;
        b += y;
        start = end;
    }
    (a, b)
}

/// A table base shared by the blocks of a fold in place ([`sum_weighted_waves`]).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[derive(Clone, Copy)]
pub struct InPlace(pub *mut u128);
// SAFETY: the blocks of a wave read and write disjoint entries (see `sum_weighted_waves`).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
unsafe impl Send for InPlace {}
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
unsafe impl Sync for InPlace {}

/// The table entries of the 64 >> l blocks of one chunk (see `F2Tables`), with `tabs` the byte
/// tables of eq(rho, .) over the 2^l cycles of a block.
fn chunk_entries(rows: &F2Rows, cw: &[u64], tabs: &ByteTables, l: usize, weights: &[K], out: &mut [K]) {
    let r = rows.len();
    let bytes = (1usize << l) / 8;
    let mut words = [[0u64; MAX_ROWS]; 3];
    for (side, ws) in words.iter_mut().enumerate() {
        row_words(rows, side, cw, ws);
    }
    for (blk, o) in out.chunks_mut(2 * r + 1).enumerate() {
        // The block's bits of a row word (zero for most guard and flag rows).
        let block_bits = |word: u64| {
            let x = word >> (8 * bytes * blk);
            if bytes == 8 {
                x
            } else {
                x & ((1u64 << (8 * bytes)) - 1)
            }
        };
        // Lookups summed in vector registers; the C side's weighted sum is reduced once.
        let bound = |x: u64| (0..bytes).fold(V::zero(), |s, t| s.add(V::at(&tabs.tables[t], ((x >> (8 * t)) & 0xff) as usize)));
        let mut c = Wide::zero();
        for row in 0..r {
            let (a, b, cc) = (block_bits(words[0][row]), block_bits(words[1][row]), block_bits(words[2][row]));
            o[row] = if a == 0 { zero() } else { bound(a).get() };
            o[r + row] = if b == 0 { zero() } else { Mul::new(weights[row]).mul(bound(b)).get() };
            if cc != 0 {
                c.madd(&Mul::new(weights[row]), bound(cc));
            }
        }
        o[2 * r] = c.get();
    }
}

/// The F2 part after the small rounds. Entry beta (a block of the remaining cycle variables) holds
/// A_r(rho, beta) for r < R, then w_r B_r(rho, beta), then sum_r w_r C_r(rho, beta), where rho are
/// the small-round challenges. Folds alternate between `data` and `spare`. Padding-aware: the
/// entries `hole` are the constant tail's entry `tail` and are not stored; a pass stores the tail
/// where it reads ([`F2Tables::shrink_hole`]), and a fold of two tail entries is the tail again.
pub struct F2Tables {
    rows: usize,
    data: Vec<K>,
    spare: Vec<K>,
    hole: Hole,
    tail: Vec<K>,
}

impl F2Tables {
    /// Give the tables' storage back to the table pool.
    pub fn recycle(self) {
        crate::pool::give(self.data);
        crate::pool::give(self.spare);
    }

    /// Store the tail in the hole's entries outside `keep`, which a pass is about to read; the hole
    /// becomes its part inside `keep`.
    fn shrink_hole(&mut self, keep: Range<usize>) {
        let fill = self.hole.keep(keep);
        self.store_tail(fill);
    }

    /// Store the tail in the entries `ranges` (leaving the hole).
    fn store_tail(&mut self, ranges: [Range<usize>; 2]) {
        let w = self.width();
        for range in ranges {
            for e in self.data[range.start * w..range.end * w].chunks_exact_mut(w) {
                e.copy_from_slice(&self.tail);
            }
        }
    }

    /// The blocks of `entries` entries (one e_hi weight each) a fold pass skips (inside the hole),
    /// with the tail stored in the hole's other entries.
    fn skip_blocks(&mut self, entries: usize) -> Range<usize> {
        let (hb, fill) = self.hole.skip_blocks(self.len() / entries, entries);
        self.store_tail(fill);
        hb
    }

    /// The skipped blocks' share of a message: (sum_r A B + C)(tail) times their eq mass to q(0),
    /// nothing to q(inf) (the two entries of a pair are equal).
    fn tail_message(rows: usize, tail: &[K], e_hi: &[K], hb: &Range<usize>) -> K {
        if hb.is_empty() {
            return zero();
        }
        hole_mass(e_hi, hb.clone()) * Self::pair(rows, tail, tail).0
    }

    /// The entry of a tail chunk (every block of it).
    fn tail_entry(rows: &F2Rows, planes: &Planes, tail: &Range<usize>, tabs: &ByteTables, l: usize, weights: &[K]) -> Vec<K> {
        let width = 2 * rows.len() + 1;
        let mut out = vec![zero(); (64 >> l) * width];
        chunk_entries(rows, &planes.tail_chunk(tail), tabs, l, weights, &mut out);
        out.truncate(width);
        out
    }

    pub fn new(rows: &F2Rows, planes: &Planes, rho: &[K], weights: &[K]) -> Self {
        let l = rho.len();
        assert!((3..=6).contains(&l) && rows.len() <= MAX_ROWS);
        let width = 2 * rows.len() + 1;
        let tabs = ByteTables::new(&eq_table(rho));
        let per_chunk = 64 >> l;
        let mut data = crate::pool::take(planes.words * per_chunk * width);
        let plan = planes.plan(&f2_columns(rows));
        data.par_chunks_mut(per_chunk * width).enumerate().for_each_init(|| planes.buf(), |buf, (w, out)| {
            chunk_entries(rows, planes.chunk_plan(w, plan.as_ref(), buf), &tabs, l, weights, out);
        });
        F2Tables { rows: rows.len(), data, spare: Vec::new(), hole: Hole::default(), tail: Vec::new() }
    }

    /// `new` and `message(rest)` in one pass: each task fills its entries and adds their pairs.
    /// Padding-aware: the tasks within the tail chunks are not filled.
    pub fn new_with_message(rows: &F2Rows, planes: &Planes, rho: &[K], weights: &[K], rest: &[K], tail: &Range<usize>) -> (Self, (K, K)) {
        let plan = planes.plan(&f2_columns(rows));
        let l = rho.len();
        assert!((3..=6).contains(&l) && rows.len() <= MAX_ROWS);
        let (r, width) = (rows.len(), 2 * rows.len() + 1);
        let tabs = ByteTables::new(&eq_table(rho));
        let per_chunk = 64 >> l;
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        // A task covers 2 e_lo.len() entries, a whole number of chunks.
        let task_chunks = 2 * e_lo.len() / per_chunk;
        assert!(task_chunks * per_chunk == 2 * e_lo.len() && e_hi.len() * task_chunks == planes.words);
        let mut data = crate::pool::take(planes.words * per_chunk * width);
        let hole = hole_blocks(e_hi.len(), task_chunks, tail);
        let parts = data.par_chunks_mut(2 * width * e_lo.len()).zip(e_hi.par_iter()).enumerate().filter(|(h, _)| !hole.contains(h)).map(|(h, (out, &eh))| {
            let mut buf = planes.buf();
            for (c, o) in out.chunks_mut(per_chunk * width).enumerate() {
                chunk_entries(rows, planes.chunk_plan(h * task_chunks + c, plan.as_ref(), &mut buf), &tabs, l, weights, o);
            }
            let (mut s0, mut si) = (zero(), zero());
            for (pair, &el) in out.chunks(2 * width).zip(&e_lo) {
                let (x0, xi) = Self::pair(r, &pair[..width], &pair[width..]);
                s0 += el * x0;
                si += el * xi;
            }
            (eh, s0, si)
        });
        let (s0, si) = sum_weighted(parts);
        let entry = if hole.is_empty() { Vec::new() } else { Self::tail_entry(rows, planes, tail, &tabs, l, weights) };
        let s0 = s0 + Self::tail_message(r, &entry, &e_hi, &hole);
        let per = 2 * e_lo.len();
        (F2Tables { rows: r, data, spare: Vec::new(), hole: Hole::new(per * hole.start..per * hole.end), tail: entry }, (s0, si))
    }

    /// The message of round l from the row bit planes, without storing entries: with l = 5 a
    /// 64-cycle chunk is one pair of blocks. `rest` = tau_u[l+1..]. Padding-aware: the tasks within
    /// the tail chunks are not read.
    pub fn stream_message(rows: &F2Rows, planes: &Planes, rho: &[K], weights: &[K], rest: &[K], tail: &Range<usize>) -> (K, K) {
        let plan = planes.plan(&f2_columns(rows));
        assert_eq!(rho.len(), 5);
        let width = 2 * rows.len() + 1;
        let tabs = ByteTables::new(&eq_table(rho));
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        let hole = hole_blocks(e_hi.len(), e_lo.len(), tail);
        let parts = e_hi.par_iter().enumerate().filter(|(h, _)| !hole.contains(h)).map(|(h, &eh)| {
            let mut out = vec![zero(); 2 * width];
            let (mut s0, mut si) = (zero(), zero());
            let mut buf = planes.buf();
            for (lo, &el) in e_lo.iter().enumerate() {
                chunk_entries(rows, planes.chunk_plan(h * e_lo.len() + lo, plan.as_ref(), &mut buf), &tabs, 5, weights, &mut out);
                let (x0, xi) = Self::pair(rows.len(), &out[..width], &out[width..]);
                s0 += el * x0;
                si += el * xi;
            }
            (eh, s0, si)
        });
        let (s0, si) = sum_weighted(parts);
        let entry = if hole.is_empty() { Vec::new() } else { Self::tail_entry(rows, planes, tail, &tabs, 5, weights) };
        (s0 + Self::tail_message(rows.len(), &entry, &e_hi, &hole), si)
    }

    fn width(&self) -> usize {
        2 * self.rows + 1
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.width()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// For adjacent entries (x, y) of `r` rows: sum_r A B + C at x, and sum_r (A_x + A_y)(B_x + B_y).
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    #[inline]
    fn pair(r: usize, x: &[K], y: &[K]) -> (K, K) {
        // The row products are added unreduced (one reduction per sum).
        let (mut s0, mut si) = (Wide::zero(), Wide::zero());
        for k in 0..r {
            let (a, b) = (V::at(x, k), V::at(x, r + k));
            s0.madd2(a, b);
            si.madd2(a.add(V::at(y, k)), b.add(V::at(y, r + k)));
        }
        (s0.get() + x[2 * r], si.get())
    }

    /// `pair` on four rows per ZMM product.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    #[inline]
    fn pair(r: usize, x: &[K], y: &[K]) -> (K, K) {
        use crate::simd::{Wide4, V4};
        assert!(x.len() > 2 * r && y.len() >= 2 * r);
        let (xp, yp) = (x.as_ptr() as *const u128, y.as_ptr() as *const u128);
        let r4 = r & !3;
        let (mut w0, mut wi) = (Wide4::zero(), Wide4::zero());
        for k in (0..r4).step_by(4) {
            // SAFETY: k + 4 <= r and r + k + 4 <= 2r < x.len(), y.len() (asserted); K is a
            // 16-byte u128 wrapper.
            let (a, b, a1, b1) = unsafe { (V4::load(xp.add(k)), V4::load(xp.add(r + k)), V4::load(yp.add(k)), V4::load(yp.add(r + k))) };
            w0.madd2(a, b);
            wi.madd2(a.add(a1), b.add(b1));
        }
        let (mut s0, mut si) = (w0.sum(), wi.sum());
        for k in r4..r {
            let (a, b) = (V::at(x, k), V::at(x, r + k));
            s0.madd2(a, b);
            si.madd2(a.add(V::at(y, k)), b.add(V::at(y, r + k)));
        }
        (s0.get() + x[2 * r], si.get())
    }

    /// (q(0), q(inf)) of the low variable with eq weights over `rest`, the variables above it.
    pub fn message(&mut self, rest: &[K]) -> (K, K) {
        self.shrink_hole(0..0);
        let w = self.width();
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        let parts = self.data.par_chunks(2 * w * e_lo.len()).zip(e_hi.par_iter()).map(|(chunk, &eh)| {
            let (mut s0, mut si) = (zero(), zero());
            for (pair, &el) in chunk.chunks(2 * w).zip(&e_lo) {
                let (x0, xi) = Self::pair(self.rows, &pair[..w], &pair[w..]);
                s0 += el * x0;
                si += el * xi;
            }
            (eh, s0, si)
        });
        sum_weighted(parts)
    }

    /// Bind the low variable to c and return the next variable's message, eq weights over `rest`.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    pub fn fold_message(&mut self, c: K, rest: &[K]) -> (K, K) {
        let w = self.width();
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        reuse(&mut self.spare, self.data.len() / 2);
        let hb = self.skip_blocks(4 * e_lo.len());
        let rows = self.rows;
        let cm = Mul::new(c);
        let parts = self.spare.par_chunks_mut(2 * w * e_lo.len()).zip(self.data.par_chunks(4 * w * e_lo.len())).zip(e_hi.par_iter()).enumerate().filter(|(h, _)| !hb.contains(h)).map(|(_, ((out, old), &eh))| {
            let (mut s0, mut si) = (zero(), zero());
            for ((o, p), &el) in out.chunks_mut(2 * w).zip(old.chunks(4 * w)).zip(&e_lo) {
                for k in 0..w {
                    cm.fold(V::at(p, k), V::at(p, w + k)).put(o, k);
                    cm.fold(V::at(p, 2 * w + k), V::at(p, 3 * w + k)).put(o, w + k);
                }
                let (x0, xi) = Self::pair(rows, &o[..w], &o[w..]);
                s0 += el * x0;
                si += el * xi;
            }
            (eh, s0, si)
        });
        let m = sum_weighted(parts);
        std::mem::swap(&mut self.data, &mut self.spare);
        self.hole = Hole::new(2 * e_lo.len() * hb.start..2 * e_lo.len() * hb.end);
        (m.0 + Self::tail_message(rows, &self.tail, &e_hi, &hb), m.1)
    }

    /// `fold_message` with four values per ZMM product, the folded pair in a stack buffer and,
    /// for tables larger than the caches, non-temporal stores. The fold runs in place (the bound
    /// entries go to the first half of the table, in dependency waves), so the table never needs
    /// a second buffer of half its size.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    pub fn fold_message(&mut self, c: K, rest: &[K]) -> (K, K) {
        use crate::simd::{Mul4, V4};
        let w = self.width();
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        let half = self.data.len() / 2;
        let lo = e_lo.len();
        assert!(self.data.len() == 4 * w * lo * e_hi.len() && w <= 2 * MAX_ROWS + 1);
        let nt = crate::sumcheck::streams(half);
        let rows = self.rows;
        let cm = Mul::new(c);
        let cm4 = Mul4::splat(&cm);
        let w4 = w & !3;
        let hb = self.skip_blocks(4 * lo);
        let base = InPlace(self.data.as_mut_ptr() as *mut u128);
        let m = sum_weighted_waves(e_hi.len(), |h| {
            if hb.contains(&h) {
                // Inside the hole: nothing to read or store (its share is `tail_message`).
                return (zero(), zero(), zero());
            }
            let base = base;
            let mut buf = [K::from_raw(0); 2 * (2 * MAX_ROWS + 1)];
            let bp = buf.as_mut_ptr() as *mut u128;
            let (mut s0, mut si) = (Wide::zero(), Wide::zero());
            for (j, &el) in e_lo.iter().enumerate() {
                let at = h * lo + j;
                // SAFETY: pair `at` reads entries 4w at .. 4w (at + 1) and writes 2w at .. 2w (at + 1)
                // of the table (4w lo e_hi.len() entries, asserted); buf holds at least 2w. The reads
                // finish (into buf) before the writes, which land where block h/2 (an earlier wave)
                // or an earlier pair of this block read (`sum_weighted_waves`). K is a 16-byte u128.
                unsafe {
                    let pp = base.0.add(4 * w * at) as *const u128;
                    for k in (0..w4).step_by(4) {
                        cm4.fold(V4::load(pp.add(k)), V4::load(pp.add(w + k))).store(bp.add(k));
                        cm4.fold(V4::load(pp.add(2 * w + k)), V4::load(pp.add(3 * w + k))).store(bp.add(w + k));
                    }
                    for k in w4..w {
                        cm.fold(V::load(pp.add(k)), V::load(pp.add(w + k))).store(bp.add(k));
                        cm.fold(V::load(pp.add(2 * w + k)), V::load(pp.add(3 * w + k))).store(bp.add(w + k));
                    }
                }
                let (x0, xi) = Self::pair(rows, &buf[..w], &buf[w..2 * w]);
                // SAFETY: as above.
                unsafe {
                    let op = base.0.add(2 * w * at);
                    for k in 0..2 * w {
                        let v = V::load(bp.add(k));
                        if nt {
                            v.stream(op.add(k))
                        } else {
                            v.store(op.add(k))
                        }
                    }
                }
                let m = Mul::new(el);
                s0.madd(&m, V::of(x0));
                si.madd(&m, V::of(xi));
            }
            if nt {
                crate::simd::stream_fence();
            }
            (e_hi[h], s0.get(), si.get())
        });
        self.data.truncate(half);
        self.hole = Hole::new(2 * lo * hb.start..2 * lo * hb.end);
        (m.0 + Self::tail_message(rows, &self.tail, &e_hi, &hb), m.1)
    }

    /// Bind the low variable to c.
    pub fn fold(&mut self, c: K) {
        self.shrink_hole(0..0);
        let w = self.width();
        reuse(&mut self.spare, self.data.len() / 2);
        let cm = Mul::new(c);
        self.spare.par_chunks_mut(w).zip(self.data.par_chunks(2 * w)).with_min_len(64).for_each(|(o, p)| {
            for k in 0..w {
                cm.fold(V::at(p, k), V::at(p, w + k)).put(o, k);
            }
        });
        std::mem::swap(&mut self.data, &mut self.spare);
    }

    /// (A_r, w_r B_r) for every row and the C sum, once every variable is bound.
    pub fn values(&self) -> &[K] {
        assert_eq!(self.len(), 1);
        &self.data
    }
}

/// sum_u eq(r, u) z_y(u) for every column y of `cols` (r of n = log2 cycles variables), in one
/// walk over the chunk-major planes: per block of 2^10 cycles, a chunk reads only its eight byte
/// tables (they stay in L1) and its row of column words; one product per column and block
/// applies the high eq weight.
pub fn columns_at(planes: &Planes, cols: &[usize], r: &[K]) -> Vec<K> {
    columns_at_many(planes, &[(cols, r)]).pop().expect("one item")
}

/// [`columns_at`] of several (columns, point) items in one walk over the planes (one chunk read
/// or rebuild for all of them; the points have the same length).
pub fn columns_at_many(planes: &Planes, items: &[(&[usize], &[K])]) -> Vec<Vec<K>> {
    columns_at_many_live(planes, items, &planes.tail_chunks())
}

/// [`columns_at_many`] with the tail chunks given ([`Planes::tail_chunks`]; an empty range reads
/// every chunk): the blocks within the tail are not read, and a tail column adds its bit times
/// their eq mass.
pub fn columns_at_many_live(planes: &Planes, items: &[(&[usize], &[K])], tail: &Range<usize>) -> Vec<Vec<K>> {
    let Some(&(_, r0)) = items.first() else { return Vec::new() };
    assert!(items.iter().all(|(_, r)| r.len() == r0.len()) && planes.words << 6 == 1 << r0.len());
    let lo_bits = r0.len().min(10);
    let tabs: Vec<ByteTables> = items.iter().map(|(_, r)| ByteTables::new(&eq_table(&r[..lo_bits]))).collect();
    let his: Vec<Vec<K>> = items.iter().map(|(_, r)| eq_table_par(&r[lo_bits..])).collect();
    let chunks = 1usize << (lo_bits - 6);
    let mut idx: Vec<Vec<usize>> = items.iter().map(|(c, _)| c.to_vec()).collect();
    let rd = planes.reader(&mut idx.iter_mut().collect::<Vec<_>>());
    let idx = &idx;
    let fresh = || idx.iter().map(|c| vec![Acc::default(); c.len()]).collect::<Vec<_>>();
    let hole = hole_blocks(his[0].len(), chunks, tail);
    let mut acc = (0..his[0].len())
        .into_par_iter()
        .filter(|b| !hole.contains(b))
        .fold(
            || (fresh(), idx.iter().map(|c| vec![zero(); c.len()]).collect::<Vec<_>>(), rd.buf()),
            |(mut acc, mut ps, mut buf), b| {
                ps.iter_mut().for_each(|p| p.fill(zero()));
                for c in 0..chunks {
                    let cw = rd.chunk(b * chunks + c, &mut buf);
                    for ((p, cols), tb) in ps.iter_mut().zip(idx).zip(&tabs) {
                        let t = &tb.tables[8 * c..8 * c + 8];
                        for (p, &y) in p.iter_mut().zip(cols) {
                            // Zero words (sparse columns) add the tables' zero entries.
                            let w = cw[y];
                            if w != 0 {
                                let s = (0..8).fold(V::zero(), |s, k| s.add(V::at(&t[k], ((w >> (8 * k)) & 0xff) as usize)));
                                *p += s.get();
                            }
                        }
                    }
                }
                for ((a, p), hi) in acc.iter_mut().zip(&ps).zip(&his) {
                    for (a, &p) in a.iter_mut().zip(p) {
                        a.fmadd(hi[b], p);
                    }
                }
                (acc, ps, buf)
            },
        )
        .map(|(acc, _, _)| acc)
        .reduce(fresh, |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                for (x, y) in x.iter_mut().zip(y) {
                    x.merge(y);
                }
            }
            a
        });
    if !hole.is_empty() {
        // Every tail word is 0 or all ones, and the low eq weights of a block sum to 1.
        let cw = rd.chunk(tail.end - 1, &mut rd.buf()).to_vec();
        for ((a, cols), hi) in acc.iter_mut().zip(idx).zip(&his) {
            let mass = hole_mass(hi, hole.clone());
            for (a, &y) in a.iter_mut().zip(cols) {
                if cw[y] != 0 {
                    a.fmadd(mass, K::from_raw(1));
                }
            }
        }
    }
    acc.into_iter().map(|a| a.into_iter().map(|a| a.reduce()).collect()).collect()
}

/// Split-eq subset-sum over cycles: sum_u eq(tau_u, u) * bit(u) for a bit plane.
pub struct CycleWeights {
    pub lo: Vec<[F128; 256]>, // 32 byte tables for the low 8 cycle bits (one per byte of a 256-bit block)
    pub hi: Vec<F128>,        // eq over the high n-8 cycle bits, one per 256-cycle block
}

impl CycleWeights {
    pub fn new(tau_u: &[F128]) -> Self {
        let lo_eq = eq_table(&tau_u[..8]);
        let hi = eq_table_par(&tau_u[8..]);
        let tabs = ByteTables::new(&lo_eq);
        let lo = tabs.tables.into_iter().collect();
        CycleWeights { lo, hi }
    }
    /// sum over cycles with the plane given by a closure producing each 64-cycle word.
    #[inline]
    pub fn sum(&self, words: usize, word: impl Fn(usize) -> u64 + Sync) -> F128 {
        let blocks = words / 4;
        (0..blocks)
            .into_par_iter()
            .with_min_len(256)
            .fold(Acc::default, |mut acc, blk| {
                let mut s = F128::from_raw(0);
                for q in 0..4 {
                    let w = word(blk * 4 + q);
                    for byte in 0..8 {
                        s += self.lo[q * 8 + byte][((w >> (8 * byte)) & 0xff) as usize];
                    }
                }
                acc.fmadd(self.hi[blk], s);
                acc
            })
            .reduce(Acc::default, |mut a, b| {
                a.merge(b);
                a
            })
            .reduce()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;
    use crate::testkit::fixture;

    /// Dense per-row tables of one side over all cycles.
    fn dense(rows: &F2Rows, planes: &Planes, side: usize) -> Vec<Vec<K>> {
        let t = planes.words * 64;
        rows.iter()
            .map(|row| {
                (0..t)
                    .map(|u| {
                        let bit = row[side].iter().fold(0, |a, &y| a ^ (planes.word(y, u >> 6) >> (u & 63)) & 1);
                        K::from_raw(bit as u128)
                    })
                    .collect()
            })
            .collect()
    }

    /// (q(0), q(inf)) of every cycle round from dense tables folded at r.
    fn dense_messages(rows: &F2Rows, planes: &Planes, tau_u: &[K], weights: &[K], r: &[K]) -> Vec<(K, K)> {
        let mut t: Vec<Vec<Vec<K>>> = (0..3).map(|s| dense(rows, planes, s)).collect();
        let mut out = Vec::new();
        for (i, &ri) in r.iter().enumerate() {
            let rest = eq_table(&tau_u[i + 1..]);
            let (mut q0, mut qi) = (zero(), zero());
            for (j, &e) in rest.iter().enumerate() {
                for (k, &w) in weights.iter().enumerate() {
                    let (a0, a1, b0, b1, c0) = (t[0][k][2 * j], t[0][k][2 * j + 1], t[1][k][2 * j], t[1][k][2 * j + 1], t[2][k][2 * j]);
                    q0 += e * w * (a0 * b0 + c0);
                    qi += e * w * ((a0 + a1) * (b0 + b1));
                }
            }
            out.push((q0, qi));
            for side in t.iter_mut() {
                for v in side.iter_mut() {
                    *v = (0..v.len() / 2).map(|j| v[2 * j] + ri * (v[2 * j] + v[2 * j + 1])).collect();
                }
            }
        }
        out
    }

    #[test]
    fn columns_at_matches_cycle_weights() {
        for n in [8usize, 11] {
            let f = fixture(n, 40 + n as u64);
            let r = TestRng(n as u64).ks(n);
            let cols: Vec<usize> = (0..f.planes.z_cols).step_by(7).collect();
            let cw = CycleWeights::new(&r);
            let want: Vec<K> = cols.iter().map(|&z| cw.sum(f.planes.words, |w| f.planes.word(z, w))).collect();
            assert_eq!(columns_at(&f.planes, &cols, &r), want);
        }
    }

    #[test]
    fn grid_steps_cover_non_boolean_points_once() {
        for l in 1..=5 {
            let g = Grid::new(l);
            let mut seen = vec![false; g.points()];
            for &b in &g.binary {
                seen[b] = true;
            }
            for &(d, s0, s1) in &g.steps {
                assert!(seen[s0] && seen[s1] && !seen[d]);
                seen[d] = true;
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    #[test]
    fn f2_fold_message_matches_the_reference_fold_over_many_blocks() {
        // n = 14 with the tables built at l = 3: the first folds run over 2^5 .. 2^2 blocks of the
        // eq split (on x86 in place, in dependency waves), each checked against the pairwise fold
        // of the previous table and against the dense messages.
        let n = 14;
        let f = fixture(n, 37);
        let rows = &f.circuit.f2[..];
        let mut rng = TestRng(7);
        let (tau_u, weights, r) = (rng.ks(n), rng.ks(rows.len()), rng.ks(n));
        let want = dense_messages(rows, &f.planes, &tau_u, &weights, &r);
        let l = 3;
        let mut t = F2Tables::new(rows, &f.planes, &r[..l], &weights);
        let w = t.width();
        assert_eq!(t.message(&tau_u[l + 1..]), want[l]);
        for i in l + 1..n {
            let old = t.data[..t.len() * w].to_vec();
            let c = r[i - 1];
            assert_eq!(t.fold_message(c, &tau_u[i + 1..]), want[i], "round {i}");
            let folded: Vec<K> = (0..old.len() / (2 * w)).flat_map(|p| (0..w).map(move |k| (p, k))).map(|(p, k)| old[2 * p * w + k] + c * (old[2 * p * w + k] + old[(2 * p + 1) * w + k])).collect();
            assert_eq!(&t.data[..t.len() * w], &folded[..], "round {i} folded table");
        }
    }

    /// The padding-aware passes (the chunks before the planes' constant tail read, the tail's row
    /// weighed by its eq mass) against the dense passes and messages on a trace that halts at 3/8
    /// of T: small-value sums, the streamed round, the fused tables and every fold, the bound
    /// values, and the column values at a point (dense and compact planes).
    #[test]
    fn padding_aware_passes_match_dense() {
        let n = 12;
        let f = crate::testkit::fixture_words(n, crate::testkit::random_program(41, (1 << n) * 3 / 8));
        let rows = &f.circuit.f2[..];
        let tail = f.planes.tail_chunks();
        assert!(tail.len() > f.planes.words / 2, "a tail of more than half the chunks");
        let none = 0..0;
        let mut rng = TestRng(9);
        let (tau_u, weights, r) = (rng.ks(n), rng.ks(rows.len()), rng.ks(n));
        let want = dense_messages(rows, &f.planes, &tau_u, &weights, &r);
        let grid = Grid::new(5);
        assert_eq!(small_value_sums(rows, &f.planes, &grid, &tau_u, &weights, &tail), small_value_sums(rows, &f.planes, &grid, &tau_u, &weights, &none));
        assert_eq!(F2Tables::stream_message(rows, &f.planes, &r[..5], &weights, &tau_u[6..], &tail), want[5], "streamed round 5");
        let l = 6;
        let (mut t, m) = F2Tables::new_with_message(rows, &f.planes, &r[..l], &weights, &tau_u[l + 1..], &tail);
        assert_eq!(m, want[l], "fused round {l}");
        assert!(!t.hole.is_empty(), "the tail is not stored");
        for i in l + 1..n {
            assert_eq!(t.fold_message(r[i - 1], &tau_u[i + 1..]), want[i], "round {i}");
        }
        t.fold(r[n - 1]);
        let (mut d, _) = F2Tables::new_with_message(rows, &f.planes, &r[..l], &weights, &tau_u[l + 1..], &none);
        for i in l + 1..n {
            d.fold_message(r[i - 1], &tau_u[i + 1..]);
        }
        d.fold(r[n - 1]);
        assert_eq!(t.values(), d.values(), "bound values");
        let cols: Vec<usize> = (0..1usize << f.circuit.z_bits).collect();
        for planes in [&f.planes, &f.compact_planes().0] {
            let got = columns_at_many_live(planes, &[(&cols, &r)], &planes.tail_chunks());
            assert_eq!(got, columns_at_many_live(planes, &[(&cols, &r)], &(0..0)), "column values");
        }
    }

    #[test]
    fn small_rounds_and_tables_match_dense_messages() {
        let f = fixture(8, 31);
        let rows = &f.circuit.f2[..];
        let mut rng = TestRng(5);
        let tau_u = rng.ks(8);
        let weights = rng.ks(rows.len());
        let r = rng.ks(8);
        let want = dense_messages(rows, &f.planes, &tau_u, &weights, &r);
        for l in [3usize, 5] {
            let grid = Grid::new(l);
            let q = small_value_sums(rows, &f.planes, &grid, &tau_u, &weights, &(0..0));
            for i in 0..l {
                assert_eq!(small_round(&q, &r[..i], &tau_u[i + 1..l]), want[i], "l={l} round {i}");
            }
            if l == 5 {
                assert_eq!(F2Tables::stream_message(rows, &f.planes, &r[..5], &weights, &tau_u[6..], &(0..0)), want[5], "streamed round 5");
            }
            let mut t = F2Tables::new(rows, &f.planes, &r[..l], &weights);
            assert_eq!(t.message(&tau_u[l + 1..]), want[l], "l={l} round {l}");
            let (t2, m) = F2Tables::new_with_message(rows, &f.planes, &r[..l], &weights, &tau_u[l + 1..], &(0..0));
            assert_eq!((m, &t2.data), (want[l], &t.data), "l={l} fused round {l}");
            for i in l + 1..8 {
                assert_eq!(t.fold_message(r[i - 1], &tau_u[i + 1..]), want[i], "l={l} round {i}");
            }
            t.fold(r[7]);
            let v = t.values();
            let ds: Vec<Vec<Vec<K>>> = (0..3).map(|s| dense(rows, &f.planes, s)).collect();
            for k in [0usize, 7, rows.len() - 1] {
                assert_eq!(v[k], crate::protocol::mle(&ds[0][k], &r));
                assert_eq!(v[rows.len() + k], weights[k] * crate::protocol::mle(&ds[1][k], &r));
            }
            let c = (0..rows.len()).fold(zero(), |a, k| a + weights[k] * crate::protocol::mle(&ds[2][k], &r));
            assert_eq!(v[2 * rows.len()], c);
        }
    }
}
