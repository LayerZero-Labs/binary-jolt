//! Cycle-major sparse read/write matrix for the Twist cycle rounds (after jolt-kernels'
//! `rw_matrix`, over GF(2^128) with word-valued memory folded at several value points).
//!
//! Row r covers the cycle range [r 2^i, (r+1) 2^i) after i cycle variables are bound; its entries
//! are the addresses accessed in that range, sorted. An entry carries `ra` bound address
//! coefficients, one bound folded value Val_q(col, row) per value point q, and the raw word of
//! its cell before the range (`prev`) and after it (`next`). A cell with no entry in a row has
//! ra = 0 and a value constant over the range, which the neighbouring entry's checkpoint supplies:
//! after an even-row entry, the odd row holds `even.next`; before an odd-row entry, the even row
//! holds `odd.prev`. Binding merges rows 2m and 2m+1 into row m, so the entry count never grows.
//!
//! The field elements of an entry are stored contiguously (`ra` slots, then value slots) with a
//! runtime stride, so the layout follows the number of claims. Rows live in segments that are
//! bound in place. The per-round kernels are specialized to the layouts in use (`Fixed`), with
//! runtime-shaped ones (`DynRounds`) for the rest; both compute the same values. A `Source` can
//! instead supply the first rounds' messages and the first stored level directly from the trace.

use super::WordFold;
use crate::protocol::{zero, K};
use crate::simd::{Mul, Wide, V};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// The raw words and the column of an entry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Meta {
    pub prev: u64,
    pub next: u64,
    pub col: u32,
}

/// How entries enter the cycle polynomial
///   sum_terms scale eq(tau_j, t) sum_k ra_a(k, t) Val_q(k, t)
/// for terms (j, a, q): j indexes the eq points, a the address slots and q the value slots.
pub(crate) struct Layout<'a> {
    /// Address-coefficient slots per entry.
    pub ra: usize,
    /// One fold per value slot; implicit values of slot q are folds[q] of raw words.
    pub folds: Vec<&'a WordFold>,
    pub terms: Vec<(usize, usize, usize)>,
}

impl Layout<'_> {
    pub fn stride(&self) -> usize {
        self.ra + self.folds.len()
    }
}

/// The folds of one word at every value slot at once: 8 byte tables whose rows hold one folded
/// value per slot (row (g, b) at ((256 g + b) nq)).
pub(crate) struct MultiFold {
    nq: usize,
    rows: Vec<K>,
}

impl MultiFold {
    pub fn new(folds: &[&WordFold]) -> Self {
        let nq = folds.len();
        let mut rows = vec![zero(); 8 * 256 * nq];
        for g in 0..8 {
            for b in 0..256 {
                for (q, f) in folds.iter().enumerate() {
                    rows[(g * 256 + b) * nq + q] = f.tables[g][b];
                }
            }
        }
        MultiFold { nq, rows }
    }

    pub fn slots(&self) -> usize {
        self.nq
    }

    /// The single fold of value slot q.
    pub fn slot(&self, q: usize) -> WordFold {
        let tables = (0..8).map(|g| std::array::from_fn(|b| self.rows[(g * 256 + b) * self.nq + q])).collect();
        WordFold { tables }
    }

    /// out[q] = fold_q(w) for every value slot.
    #[inline(always)]
    pub fn fold_into(&self, w: u64, out: &mut [K]) {
        let nq = self.nq;
        assert_eq!(out.len(), nq);
        let b0 = (w & 0xff) as usize;
        out.copy_from_slice(&self.rows[b0 * nq..(b0 + 1) * nq]);
        for g in 1..8 {
            let b = ((w >> (8 * g)) & 0xff) as usize;
            for (o, &x) in out.iter_mut().zip(&self.rows[(g * 256 + b) * nq..(g * 256 + b + 1) * nq]) {
                *o += x;
            }
        }
    }

    /// fold_q(w) for every value slot, with the slot count known at compile time.
    #[inline(always)]
    pub fn fold<const NQ: usize>(&self, w: u64) -> [K; NQ] {
        debug_assert_eq!(self.nq, NQ);
        let mut out = [zero(); NQ];
        for g in 0..8 {
            let b = ((w >> (8 * g)) & 0xff) as usize;
            let row: &[K; NQ] = self.rows[(g * 256 + b) * NQ..(g * 256 + b + 1) * NQ].try_into().unwrap();
            for q in 0..NQ {
                out[q] += row[q];
            }
        }
        out
    }
}

/// Appends whole entries to one row: each `push` writes all `stride` field slots.
pub(crate) struct RowWriter<'a> {
    ks: &'a mut [MaybeUninit<K>],
    meta: &'a mut [MaybeUninit<Meta>],
    stride: usize,
    n: usize,
}

impl RowWriter<'_> {
    #[inline(always)]
    pub fn push(&mut self, meta: Meta, mut slot: impl FnMut(usize) -> K) {
        let base = self.n * self.stride;
        for s in 0..self.stride {
            self.ks[base + s].write(slot(s));
        }
        self.meta[self.n].write(meta);
        self.n += 1;
    }

    /// Push an entry whose `stride` field slots are given.
    #[inline(always)]
    pub fn push_slice(&mut self, meta: Meta, ks: &[K]) {
        assert_eq!(ks.len(), self.stride);
        let base = self.n * self.stride;
        for (d, &x) in self.ks[base..base + self.stride].iter_mut().zip(ks) {
            d.write(x);
        }
        self.meta[self.n].write(meta);
        self.n += 1;
    }
}

/// Where row entries go: a matrix row being built, or a scratch pair of rows. An entry's slots
/// are given in two parts (address slots, then value slots).
pub(crate) trait Sink {
    fn push(&mut self, meta: Meta, ra: &[K], val: &[K]);
}

impl Sink for RowWriter<'_> {
    #[inline(always)]
    fn push(&mut self, meta: Meta, ra: &[K], val: &[K]) {
        assert_eq!(ra.len() + val.len(), self.stride);
        let base = self.n * self.stride;
        for (d, &x) in self.ks[base..base + self.stride].iter_mut().zip(ra.iter().chain(val)) {
            d.write(x);
        }
        self.meta[self.n].write(meta);
        self.n += 1;
    }
}

/// A trace that can produce the rows of any level directly, without binding level by level:
/// `level(r)` binds the low len(r) cycle variables at r. The cycle rounds below the stored
/// level take their messages from the levels; the first stored level is built from `row`.
pub(crate) trait Source: Sync {
    type Level<'s>: Level
    where
        Self: 's;
    fn level(&self, r: &[K]) -> Self::Level<'_>;
}

/// The rows of one level: row `row` has `count(row)` entries, pushed in column order by `row`.
pub(crate) trait Level: Sync {
    fn count(&self, row: usize) -> usize;
    fn row<W: Sink>(&self, row: usize, w: &mut W);
    /// The round message over this level's row pairs, as `Rounds::message` computes it from
    /// stored rows (with `s1` false the q(1) values may be left zero).
    fn message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]>;
    /// The stored matrix of this level (`rows` rows of `stride` slots).
    fn materialize(&self, rows: usize, stride: usize) -> CycleMajor {
        self.materialize_then(rows, stride, |_, _| ()).0
    }
    /// `materialize`, with `after(index, segment)` run on each segment right after it is built.
    fn materialize_then<B: Send>(&self, rows: usize, stride: usize, after: impl Fn(usize, &Segment) -> B + Sync) -> (CycleMajor, Vec<B>) {
        CycleMajor::build_with_then(rows, stride, |row| self.count(row), |_| (), |_, row, w| self.row(row, w), after, self.tail())
    }
    /// Padding-aware: the rows of a halted tail, from the first one on all equal to one row (a
    /// constant access with no write): (that first row, the row's entries). `None` without one.
    fn tail(&self) -> Option<TailRow> {
        None
    }
}

/// A row that repeats to the end of the matrix (`CycleMajor` stores it once): from row `from` on,
/// every row has these entries (`ks`, `stride` slots each, and `meta`, sorted by column).
pub(crate) struct TailRow {
    pub from: usize,
    pub ks: Vec<K>,
    pub meta: Vec<Meta>,
}

/// Rows [s R, (s + 1) R) of the matrix, R = `CycleMajor::seg_rows`: local row r holds entries
/// offsets[r]..offsets[r + 1], sorted by column.
pub(crate) struct Segment {
    ks: Vec<K>,
    meta: Vec<Meta>,
    offsets: Vec<u32>,
}

/// The matrix, stored as equal-sized row segments so that binding can drop each old segment as
/// soon as its successor exists (peak memory about one level, not two).
///
/// Padding-aware: the rows after the stored segments may be one repeated row (`tail`: a halted
/// trace's constant access, stored once). A pair of equal rows binds to the same row and adds
/// e(pair) times the pair's message to a round, so the kernels read the stored segments and the
/// driver adds the tail's pairs in closed form ([`Rounds::tail_message`]); the stored segments are
/// whole, so no pair straddles the two. When segments are merged pairwise, an odd stored count
/// takes one segment of the repeated row.
pub(crate) struct CycleMajor {
    segs: Vec<Segment>,
    seg_rows: usize,
    stride: usize,
    tail: Option<Tail>,
}

/// The rows of a [`CycleMajor`] after its segments: `rows` is the whole matrix's row count, every
/// row from `segs.len() * seg_rows` on has the entries (`ks`, `meta`).
struct Tail {
    rows: usize,
    ks: Vec<K>,
    meta: Vec<Meta>,
}

/// Segments are merged pairwise once they would hold fewer rows than this. One row pair: the
/// late rounds (few rows, many entries) keep one parallel task per pair.
const MIN_SEG_ROWS: usize = 2;

impl Segment {
    /// Fill rows with known entry counts, in order; `fill(r, w)` pushes the sorted entries of
    /// local row r.
    fn build(counts: &[u32], stride: usize, mut fill: impl FnMut(usize, &mut RowWriter)) -> Self {
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        let mut total = 0u32;
        offsets.push(0);
        for &c in counts {
            total = total.checked_add(c).expect("sparse Twist segment exceeds 2^32 entries");
            offsets.push(total);
        }
        let total = total as usize;
        let mut ks: Vec<K> = Vec::with_capacity(total * stride);
        let mut meta: Vec<Meta> = Vec::with_capacity(total);
        {
            let (kspare, mspare) = (&mut ks.spare_capacity_mut()[..total * stride], &mut meta.spare_capacity_mut()[..total]);
            for r in 0..counts.len() {
                let (lo, hi) = (offsets[r] as usize, offsets[r + 1] as usize);
                let mut w = RowWriter { ks: &mut kspare[lo * stride..hi * stride], meta: &mut mspare[lo..hi], stride, n: 0 };
                fill(r, &mut w);
                assert_eq!(w.n, hi - lo, "sparse row {r} filled incompletely");
            }
        }
        // SAFETY: the row slices partition the first `total` entries; every row pushed exactly
        // its count of entries (asserted above), and each push writes all `stride` slots.
        unsafe {
            ks.set_len(total * stride);
            meta.set_len(total);
        }
        Segment { ks, meta, offsets }
    }

    #[inline(always)]
    fn row(&self, r: usize, stride: usize) -> (&[K], &[Meta]) {
        let (lo, hi) = (self.offsets[r] as usize, self.offsets[r + 1] as usize);
        (&self.ks[lo * stride..hi * stride], &self.meta[lo..hi])
    }

    /// Bind in place: local row m := merge(row 2m, row 2m+1), written over the storage it
    /// replaces. Pair m's output starts at the sum of the earlier pairs' outputs, which is at
    /// most the start of row 2m, and the pair is copied to scratch before it is overwritten.
    fn bind_in_place(&mut self, counts: &[u32], stride: usize, mut merge: impl FnMut(Row, Row, &mut RowWriter)) {
        assert_eq!(2 * counts.len() + 1, self.offsets.len());
        let (mut sk, mut sm): (Vec<K>, Vec<Meta>) = (Vec::new(), Vec::new());
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        offsets.push(0u32);
        let mut out = 0usize;
        for (m, &cnt) in counts.iter().enumerate() {
            let (lo, mid, hi) = (self.offsets[2 * m] as usize, self.offsets[2 * m + 1] as usize, self.offsets[2 * m + 2] as usize);
            let cnt = cnt as usize;
            assert!(out <= lo && cnt <= hi - lo);
            sk.clear();
            sk.extend_from_slice(&self.ks[lo * stride..hi * stride]);
            sm.clear();
            sm.extend_from_slice(&self.meta[lo..hi]);
            let split = mid - lo;
            let even = (&sk[..split * stride], &sm[..split]);
            let odd = (&sk[split * stride..], &sm[split..]);
            let ks = &mut self.ks[out * stride..(out + cnt) * stride];
            let meta = &mut self.meta[out..out + cnt];
            // SAFETY: MaybeUninit<T> has T's layout, and the writer only stores initialized values.
            let mut w = RowWriter {
                ks: unsafe { &mut *(ks as *mut [K] as *mut [MaybeUninit<K>]) },
                meta: unsafe { &mut *(meta as *mut [Meta] as *mut [MaybeUninit<Meta>]) },
                stride,
                n: 0,
            };
            merge(even, odd, &mut w);
            assert_eq!(w.n, cnt, "sparse row {m} bound incompletely");
            out += cnt;
            offsets.push(out as u32);
        }
        self.ks.truncate(out * stride);
        self.meta.truncate(out);
        self.offsets = offsets;
    }
}

/// Visit the column union of two sorted rows, in column order, as entry indices.
#[inline(always)]
fn union(even: &[Meta], odd: &[Meta], mut f: impl FnMut(Option<usize>, Option<usize>)) {
    let (mut i, mut j) = (0, 0);
    while i < even.len() && j < odd.len() {
        match even[i].col.cmp(&odd[j].col) {
            std::cmp::Ordering::Equal => {
                f(Some(i), Some(j));
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                f(Some(i), None);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                f(None, Some(j));
                j += 1;
            }
        }
    }
    (i..even.len()).for_each(|i| f(Some(i), None));
    (j..odd.len()).for_each(|j| f(None, Some(j)));
}

/// One row: its entries' field slots and metas.
type Row<'s> = (&'s [K], &'s [Meta]);

impl CycleMajor {
    /// Build a matrix of `rows` rows (a power of two) with `stride` field slots per entry:
    /// `count(r)` entries in row r, pushed in column order by `fill(r, w)`.
    #[cfg(test)]
    pub fn build(
        rows: usize,
        stride: usize,
        count: impl Fn(usize) -> usize + Sync,
        fill: impl Fn(usize, &mut RowWriter) + Sync,
    ) -> Self {
        Self::build_with(rows, stride, count, |_| (), |_, r, w| fill(r, w))
    }

    /// `build` with the rows from `tail.from` on all equal to `tail`'s entries (built once).
    #[cfg(test)]
    pub fn build_tail(
        rows: usize,
        stride: usize,
        count: impl Fn(usize) -> usize + Sync,
        fill: impl Fn(usize, &mut RowWriter) + Sync,
        tail: Option<TailRow>,
    ) -> Self {
        Self::build_with_then(rows, stride, count, |_| (), |_, r, w| fill(r, w), |_, _| (), tail).0
    }

    /// `build` with per-segment state: segment rows are filled in order by `fill(state, r, w)`,
    /// starting from `init(first row of the segment)`.
    pub fn build_with<S>(
        rows: usize,
        stride: usize,
        count: impl Fn(usize) -> usize + Sync,
        init: impl Fn(usize) -> S + Sync,
        fill: impl Fn(&mut S, usize, &mut RowWriter) + Sync,
    ) -> Self {
        Self::build_with_then(rows, stride, count, init, fill, |_, _| (), None).0
    }

    /// `build_with`, then `after(index, segment)` on each segment in the task that built it. With
    /// `tail`, only the segments up to the one holding row `tail.from - 1` are built (at least one);
    /// the later rows are the tail's row, stored once.
    pub fn build_with_then<S, B: Send>(
        rows: usize,
        stride: usize,
        count: impl Fn(usize) -> usize + Sync,
        init: impl Fn(usize) -> S + Sync,
        fill: impl Fn(&mut S, usize, &mut RowWriter) + Sync,
        after: impl Fn(usize, &Segment) -> B + Sync,
        tail: Option<TailRow>,
    ) -> (Self, Vec<B>) {
        assert!(rows.is_power_of_two());
        let target = (rayon::current_num_threads() * 16).next_power_of_two();
        let seg_rows = (rows / target).max(MIN_SEG_ROWS).min(rows);
        let built = tail.as_ref().map_or(rows / seg_rows, |t| t.from.div_ceil(seg_rows).clamp(1, rows / seg_rows));
        let (segs, outs) = (0..built)
            .into_par_iter()
            .map(|s| {
                let lo = s * seg_rows;
                let counts: Vec<u32> = (lo..lo + seg_rows).map(|r| count(r) as u32).collect();
                let mut state = init(lo);
                let seg = Segment::build(&counts, stride, |r, w| fill(&mut state, lo + r, w));
                let out = after(s, &seg);
                (seg, out)
            })
            .unzip();
        let tail = tail.filter(|_| built * seg_rows < rows).map(|t| {
            assert_eq!(t.ks.len(), t.meta.len() * stride, "tail row slots");
            Tail { rows, ks: t.ks, meta: t.meta }
        });
        (CycleMajor { segs, seg_rows, stride, tail }, outs)
    }

    pub fn rows(&self) -> usize {
        self.tail.as_ref().map_or(self.segs.len() * self.seg_rows, |t| t.rows)
    }

    /// The pairs of tail rows (pair m = rows 2m, 2m + 1) and the tail's row, if any.
    fn tail_pairs(&self) -> Option<(std::ops::Range<usize>, Row<'_>)> {
        self.tail.as_ref().map(|t| (self.segs.len() * self.seg_rows / 2..t.rows / 2, (&t.ks[..], &t.meta[..])))
    }

    /// A segment of `seg_rows` copies of the tail's row (to pair with an odd last stored segment).
    fn tail_segment(&self) -> Segment {
        let t = self.tail.as_ref().expect("a tail");
        let counts = vec![t.meta.len() as u32; self.seg_rows];
        Segment::build(&counts, self.stride, |_, w| {
            for (m, ks) in t.meta.iter().zip(t.ks.chunks(self.stride)) {
                w.push_slice(*m, ks);
            }
        })
    }

    /// After a bind (`rows` halved): the tail's rows halve too, and it ends when the stored
    /// segments cover the matrix.
    fn halve_tail(&mut self) {
        let stored = self.segs.len() * self.seg_rows;
        if let Some(t) = self.tail.as_mut() {
            t.rows /= 2;
            if stored >= t.rows {
                assert_eq!(stored, t.rows, "stored rows past the matrix");
                self.tail = None;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.segs.iter().map(|s| s.meta.len()).sum()
    }

    /// Visit every row pair (2m, 2m+1) with one state per segment; `pair(state, m, even, odd)`
    /// returns the pair's column-union size. Returns the states and, per segment, the sizes.
    fn pairs<A: Send>(
        &self,
        init: impl Fn() -> A + Sync,
        pair: impl Fn(&mut A, usize, Row, Row) -> u32 + Sync,
    ) -> (Vec<A>, Vec<Vec<u32>>) {
        let (half, stride) = (self.seg_rows / 2, self.stride);
        assert!(half >= 1);
        self.segs
            .par_iter()
            .enumerate()
            .map(|(sg, seg)| {
                let mut state = init();
                let counts = (0..half)
                    .map(|i| pair(&mut state, sg * half + i, seg.row(2 * i, stride), seg.row(2 * i + 1, stride)))
                    .collect();
                (state, counts)
            })
            .unzip()
    }

    /// Bind the low cycle variable: row m becomes `merge(state, row 2m, row 2m+1, w)`, with
    /// `counts` the union sizes from [`Self::pairs`]. Each old segment is freed once bound.
    fn rebind<A>(mut self, mut counts: Vec<Vec<u32>>, init: impl Fn() -> A + Sync, merge: impl Fn(&mut A, Row, Row, &mut RowWriter) + Sync) -> Self {
        assert_eq!(self.segs.len(), counts.len());
        if self.seg_rows < 2 * MIN_SEG_ROWS && self.rows() > self.seg_rows && self.segs.len() % 2 == 1 {
            // Merged pairwise below: the last stored segment pairs with one of the tail's.
            let t = self.tail.as_ref().expect("an odd number of segments leaves a tail");
            counts.push(vec![t.meta.len() as u32; self.seg_rows / 2]);
            let seg = self.tail_segment();
            self.segs.push(seg);
        }
        let tail = self.tail.take();
        let CycleMajor { segs, seg_rows, stride, .. } = self;
        let mut out = if seg_rows >= 2 * MIN_SEG_ROWS || (segs.len() == 1 && tail.is_none()) {
            let mut segs = segs;
            segs.par_iter_mut().zip(counts).for_each(|(seg, cnt)| {
                let mut state = init();
                seg.bind_in_place(&cnt, stride, |even, odd, w| merge(&mut state, even, odd, w));
            });
            CycleMajor { segs, seg_rows: seg_rows / 2, stride, tail }
        } else {
            // Small segments: bind adjacent pairs into one segment of the same row count.
            let mut groups = Vec::with_capacity(segs.len() / 2);
            let (mut it, mut ct) = (segs.into_iter(), counts.into_iter());
            while let (Some(a), Some(b)) = (it.next(), it.next()) {
                groups.push((a, b, [ct.next().unwrap(), ct.next().unwrap()].concat()));
            }
            let segs = groups
                .into_par_iter()
                .map(|(a, b, cnt)| {
                    let half = seg_rows / 2;
                    let mut state = init();
                    Segment::build(&cnt, stride, |m, w| {
                        let seg = if m < half { &a } else { &b };
                        let i = m % half;
                        merge(&mut state, seg.row(2 * i, stride), seg.row(2 * i + 1, stride), w)
                    })
                })
                .collect();
            CycleMajor { segs, seg_rows, stride, tail }
        };
        out.halve_tail();
        out
    }

    /// `rebind` (in place), then `after(segment, bound segment)` in the same task, while the bound
    /// rows are still in cache. Every bound segment must hold whole row pairs (`seg_rows` >= 4).
    fn rebind_then<A, B: Send>(
        self,
        counts: Vec<Vec<u32>>,
        init: impl Fn() -> A + Sync,
        merge: impl Fn(&mut A, Row, Row, &mut RowWriter) + Sync,
        after: impl Fn(usize, &Segment) -> B + Sync,
    ) -> (Self, Vec<B>) {
        let CycleMajor { mut segs, seg_rows, stride, tail } = self;
        assert!(seg_rows >= 2 * MIN_SEG_ROWS && segs.len() == counts.len());
        let out = segs
            .par_iter_mut()
            .zip(counts)
            .enumerate()
            .map(|(sg, (seg, cnt))| {
                let mut state = init();
                seg.bind_in_place(&cnt, stride, |even, odd, w| merge(&mut state, even, odd, w));
                after(sg, seg)
            })
            .collect();
        let mut m = CycleMajor { segs, seg_rows: seg_rows / 2, stride, tail };
        m.halve_tail();
        (m, out)
    }

    /// The entries of a fully bound matrix (one row), sorted by column: (field slots, metas).
    pub fn into_row(self) -> (Vec<K>, Vec<Meta>) {
        assert!(self.rows() == 1 && self.tail.is_none());
        let s = self.segs.into_iter().next().unwrap();
        (s.ks, s.meta)
    }
}

/// The two per-round kernels of the cycle rounds.
trait Rounds: Sync {
    /// For every term (j, a, q): (q(0), q(1), q(inf)) of q(X) = sum_m e[j][m] sum_col ra_a(X)
    /// Val_q(X), where (X = 0, 1) are rows 2m, 2m+1; and the per-segment union sizes.
    /// With `s1` false the q(1) values are left zero (the driver derives them from its claims).
    fn message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<Vec<u32>>);
    /// Row m := (1 + r) row 2m + r row 2m+1, entrywise with implicit values.
    fn bind(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>) -> CycleMajor;
    /// `bind`, and the next round's `message` over the bound rows (eq weights `e`) in the same
    /// pass; None when the kernels do not fuse the two (the caller then calls `message`).
    fn bind_message(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>, _e: &[Vec<K>], _s1: bool) -> (CycleMajor, Option<Msg>) {
        (self.bind(m, r, counts), None)
    }
    /// The message terms and union sizes of one segment's row pairs (global pairs first, ..),
    /// if the kernels compute messages per segment.
    fn segment_message(&self, _seg: &Segment, _first: usize, _e: &[Vec<K>], _s1: bool) -> Option<(Vec<[K; 3]>, Vec<u32>)> {
        None
    }
    /// The message terms of one pair of rows (even, odd), weighted per eq point j by `w[j]`.
    fn pair_message(&self, w: &[K], even: Row, odd: Row, s1: bool) -> Vec<[K; 3]>;
    /// The message terms of the matrix's tail pairs (`CycleMajor::tail_pairs`; zero without a
    /// tail): two equal rows, weighted by the eq mass of their pairs.
    fn tail_message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> Option<Vec<[K; 3]>> {
        let (pairs, row) = m.tail_pairs()?;
        let w: Vec<K> = e.iter().map(|x| crate::eq::hole_mass(x, pairs.clone())).collect();
        Some(self.pair_message(&w, row, row, s1))
    }
}

/// A round message: per term (q(0), q(1), q(inf)), and the per-segment pair union sizes.
type Msg = (Vec<[K; 3]>, Vec<Vec<u32>>);

fn reduce_terms(accs: Vec<Vec<[K; 3]>>, nt: usize) -> Vec<[K; 3]> {
    let mut total = vec![[zero(); 3]; nt];
    for g in accs {
        for (t, x) in total.iter_mut().zip(g) {
            for i in 0..3 {
                t[i] += x[i];
            }
        }
    }
    total
}

/// Kernels for any layout (runtime slot and term counts).
struct DynRounds<'a> {
    lay: &'a Layout<'a>,
    mf: MultiFold,
}

/// Per-task state of the runtime-shaped message: totals, pair sums, implicit values.
type DynState = (Vec<[K; 3]>, Vec<[K; 3]>, Vec<K>);

impl DynRounds<'_> {
    fn state(&self) -> DynState {
        let (nt, nq) = (self.lay.terms.len(), self.lay.folds.len());
        (vec![[zero(); 3]; nt], vec![[zero(); 3]; nt], vec![zero(); nq])
    }

    /// Add pair m's contribution to the totals; returns its column-union size.
    #[inline(always)]
    fn pair_msg(&self, e: &[Vec<K>], mi: usize, even: Row, odd: Row, (g, s, imp): &mut DynState, s1: bool) -> u32 {
        let (lay, na) = (self.lay, self.lay.ra);
        let stride = lay.stride();
        s.iter_mut().for_each(|x| *x = [zero(); 3]);
        let mut k = 0u32;
        union(even.1, odd.1, |ei, oi| {
            k += 1;
            match (ei, oi) {
                (Some(ei), Some(oi)) => {
                    let (ev, od) = (&even.0[ei * stride..], &odd.0[oi * stride..]);
                    for (x, &(_, a, q)) in s.iter_mut().zip(&lay.terms) {
                        let (fe, fo, ve, vo) = (ev[a], od[a], ev[na + q], od[na + q]);
                        x[0] += fe * ve;
                        if s1 {
                            x[1] += fo * vo;
                        }
                        x[2] += (fe + fo) * (ve + vo);
                    }
                }
                (Some(ei), None) => {
                    let ev = &even.0[ei * stride..];
                    self.mf.fold_into(even.1[ei].next, imp);
                    for (x, &(_, a, q)) in s.iter_mut().zip(&lay.terms) {
                        let (fe, ve) = (ev[a], ev[na + q]);
                        x[0] += fe * ve;
                        x[2] += fe * (ve + imp[q]);
                    }
                }
                (None, Some(oi)) => {
                    let od = &odd.0[oi * stride..];
                    self.mf.fold_into(odd.1[oi].prev, imp);
                    for (x, &(_, a, q)) in s.iter_mut().zip(&lay.terms) {
                        let (fo, vo) = (od[a], od[na + q]);
                        if s1 {
                            x[1] += fo * vo;
                        }
                        x[2] += fo * (imp[q] + vo);
                    }
                }
                (None, None) => unreachable!(),
            }
        });
        for ((gt, st), &(j, _, _)) in g.iter_mut().zip(s.iter()).zip(&lay.terms) {
            for x in 0..3 {
                if x != 1 || s1 {
                    gt[x] += e[j][mi] * st[x];
                }
            }
        }
        k
    }
}

impl Rounds for DynRounds<'_> {
    fn pair_message(&self, w: &[K], even: Row, odd: Row, s1: bool) -> Vec<[K; 3]> {
        let e: Vec<Vec<K>> = w.iter().map(|&x| vec![x]).collect();
        let mut st = self.state();
        self.pair_msg(&e, 0, even, odd, &mut st, s1);
        st.0
    }

    fn message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<Vec<u32>>) {
        assert!(m.stride == self.lay.stride() && e.iter().all(|x| x.len() == m.rows() / 2));
        let (states, counts) = m.pairs(|| self.state(), |st, mi, even, odd| self.pair_msg(e, mi, even, odd, st, s1));
        (reduce_terms(states.into_iter().map(|(g, _, _)| g).collect(), self.lay.terms.len()), counts)
    }

    fn bind(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>) -> CycleMajor {
        let (stride, na, nq) = (m.stride, self.lay.ra, self.lay.folds.len());
        m.rebind(counts, || vec![zero(); nq], |imp, even, odd, w| {
            union(even.1, odd.1, |ei, oi| match (ei, oi) {
                (Some(i), Some(j)) => {
                    let (e, o) = (&even.0[i * stride..(i + 1) * stride], &odd.0[j * stride..(j + 1) * stride]);
                    w.push(Meta { prev: even.1[i].prev, next: odd.1[j].next, col: even.1[i].col }, |s| e[s] + r * (e[s] + o[s]));
                }
                (Some(i), None) => {
                    let (e, meta) = (&even.0[i * stride..(i + 1) * stride], even.1[i]);
                    self.mf.fold_into(meta.next, imp);
                    w.push(meta, |s| if s < na { e[s] + r * e[s] } else { e[s] + r * (e[s] + imp[s - na]) });
                }
                (None, Some(j)) => {
                    let (o, meta) = (&odd.0[j * stride..(j + 1) * stride], odd.1[j]);
                    self.mf.fold_into(meta.prev, imp);
                    w.push(meta, |s| if s < na { r * o[s] } else { imp[s - na] + r * (imp[s - na] + o[s]) });
                }
                (None, None) => unreachable!(),
            })
        })
    }
}

/// Kernels specialized to a layout shape: NA address slots, NQ value slots, NT terms, stride
/// S = NA + NQ, so accumulators stay in registers and slot loops unroll.
struct Fixed<const NA: usize, const NQ: usize, const NT: usize, const S: usize> {
    terms: [(usize, usize, usize); NT],
    mf: MultiFold,
}

impl<const NA: usize, const NQ: usize, const NT: usize, const S: usize> Fixed<NA, NQ, NT, S> {
    fn new(lay: &Layout) -> Self {
        assert!(S == NA + NQ && lay.ra == NA && lay.folds.len() == NQ && lay.terms.len() == NT);
        assert!(lay.terms.iter().all(|&(_, a, q)| a < NA && q < NQ));
        Fixed { terms: lay.terms.as_slice().try_into().unwrap(), mf: MultiFold::new(&lay.folds) }
    }
}

#[inline(always)]
fn entry<const S: usize>(ks: &[K], i: usize) -> &[K; S] {
    ks[i * S..(i + 1) * S].try_into().unwrap()
}

impl<const NA: usize, const NQ: usize, const NT: usize, const S: usize> Fixed<NA, NQ, NT, S> {
    /// Add pair m's contribution to the totals `g`; returns its column-union size.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn pair_msg<const S1: bool>(&self, e: &[Vec<K>], mi: usize, even: Row, odd: Row, g: &mut [[K; 3]; NT]) -> u32 {
        // The pair's products are added unreduced (one reduction per sum).
        let mut s = [[Wide::zero(); 3]; NT];
        let mut k = 0u32;
        union(even.1, odd.1, |ei, oi| {
            k += 1;
            match (ei, oi) {
                (Some(ei), Some(oi)) => {
                    let (ev, od) = (entry::<S>(even.0, ei), entry::<S>(odd.0, oi));
                    for t in 0..NT {
                        let (_, a, q) = self.terms[t];
                        let (fe, fo, ve, vo) = (V::of(ev[a]), V::of(od[a]), V::of(ev[NA + q]), V::of(od[NA + q]));
                        s[t][0].madd2(fe, ve);
                        if S1 {
                            s[t][1].madd2(fo, vo);
                        }
                        s[t][2].madd2(fe.add(fo), ve.add(vo));
                    }
                }
                (Some(ei), None) => {
                    let ev = entry::<S>(even.0, ei);
                    let imp = self.mf.fold::<NQ>(even.1[ei].next);
                    for t in 0..NT {
                        let (_, a, q) = self.terms[t];
                        let (fe, ve) = (Mul::new(ev[a]), V::of(ev[NA + q]));
                        s[t][0].madd(&fe, ve);
                        s[t][2].madd(&fe, ve.add(V::of(imp[q])));
                    }
                }
                (None, Some(oi)) => {
                    let od = entry::<S>(odd.0, oi);
                    let imp = self.mf.fold::<NQ>(odd.1[oi].prev);
                    for t in 0..NT {
                        let (_, a, q) = self.terms[t];
                        let (fo, vo) = (Mul::new(od[a]), V::of(od[NA + q]));
                        if S1 {
                            s[t][1].madd(&fo, vo);
                        }
                        s[t][2].madd(&fo, vo.add(V::of(imp[q])));
                    }
                }
                (None, None) => unreachable!(),
            }
        });
        for t in 0..NT {
            let w = e[self.terms[t].0][mi];
            for x in 0..3 {
                if x != 1 || S1 {
                    g[t][x] += w * s[t][x].get();
                }
            }
        }
        k
    }
}

impl<const NA: usize, const NQ: usize, const NT: usize, const S: usize> Rounds for Fixed<NA, NQ, NT, S> {
    fn pair_message(&self, w: &[K], even: Row, odd: Row, s1: bool) -> Vec<[K; 3]> {
        let e: Vec<Vec<K>> = w.iter().map(|&x| vec![x]).collect();
        let mut g = [[zero(); 3]; NT];
        if s1 {
            self.pair_msg::<true>(&e, 0, even, odd, &mut g);
        } else {
            self.pair_msg::<false>(&e, 0, even, odd, &mut g);
        }
        g.to_vec()
    }

    fn message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<Vec<u32>>) {
        assert!(m.stride == S && e.iter().all(|x| x.len() == m.rows() / 2));
        let init = || [[zero(); 3]; NT];
        let (states, counts) = if s1 {
            m.pairs(init, |g, mi, even, odd| self.pair_msg::<true>(e, mi, even, odd, g))
        } else {
            m.pairs(init, |g, mi, even, odd| self.pair_msg::<false>(e, mi, even, odd, g))
        };
        (reduce_terms(states.into_iter().map(|g| g.to_vec()).collect(), NT), counts)
    }

    fn bind(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>) -> CycleMajor {
        m.rebind(counts, || (), |_, even, odd, w| self.merge(r, even, odd, w))
    }

    /// Each segment's next-round pairs are summed right after the segment is bound (the stored
    /// rounds read the matrix once per round instead of twice).
    fn bind_message(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>, e: &[Vec<K>], s1: bool) -> (CycleMajor, Option<Msg>) {
        if m.seg_rows < 2 * MIN_SEG_ROWS {
            return (self.bind(m, r, counts), None);
        }
        assert!(e.iter().all(|x| x.len() == m.rows() / 4));
        let half = m.seg_rows / 4;
        let (m, parts) = m.rebind_then(counts, || (), |_, even, odd, w| self.merge(r, even, odd, w), |sg, seg| {
            if s1 {
                self.segment_pairs::<true>(e, seg, sg * half)
            } else {
                self.segment_pairs::<false>(e, seg, sg * half)
            }
        });
        let (gs, cs): (Vec<[[K; 3]; NT]>, Vec<Vec<u32>>) = parts.into_iter().unzip();
        (m, Some((reduce_terms(gs.into_iter().map(|g| g.to_vec()).collect(), NT), cs)))
    }

    fn segment_message(&self, seg: &Segment, first: usize, e: &[Vec<K>], s1: bool) -> Option<(Vec<[K; 3]>, Vec<u32>)> {
        let (g, c) = if s1 { self.segment_pairs::<true>(e, seg, first) } else { self.segment_pairs::<false>(e, seg, first) };
        Some((g.to_vec(), c))
    }
}

impl<const NA: usize, const NQ: usize, const NT: usize, const S: usize> Fixed<NA, NQ, NT, S> {
    /// The pair messages of one segment's rows (pairs first, first + 1, ..) and their union sizes.
    fn segment_pairs<const S1: bool>(&self, e: &[Vec<K>], seg: &Segment, first: usize) -> ([[K; 3]; NT], Vec<u32>) {
        let mut g = [[zero(); 3]; NT];
        let half = (seg.offsets.len() - 1) / 2;
        let counts = (0..half).map(|i| self.pair_msg::<S1>(e, first + i, seg.row(2 * i, S), seg.row(2 * i + 1, S), &mut g)).collect();
        (g, counts)
    }
}

impl<const NA: usize, const NQ: usize, const NT: usize, const S: usize> Fixed<NA, NQ, NT, S> {
    /// Bound row := (1 + r) even + r odd, entrywise with implicit values.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn merge(&self, r: K, even: Row, odd: Row, w: &mut RowWriter) {
        let (m, m1) = (Mul::new(r), Mul::new(crate::protocol::one() + r));
        union(even.1, odd.1, |ei, oi| {
            let mut out = [zero(); S];
            match (ei, oi) {
                (Some(i), Some(j)) => {
                    let (e, o) = (entry::<S>(even.0, i), entry::<S>(odd.0, j));
                    for s in 0..S {
                        out[s] = m.fold(V::of(e[s]), V::of(o[s])).get();
                    }
                    w.push_slice(Meta { prev: even.1[i].prev, next: odd.1[j].next, col: even.1[i].col }, &out);
                }
                (Some(i), None) => {
                    let (e, meta) = (entry::<S>(even.0, i), even.1[i]);
                    let imp = self.mf.fold::<NQ>(meta.next);
                    for s in 0..NA {
                        out[s] = m1.mul(V::of(e[s])).get();
                    }
                    for q in 0..NQ {
                        out[NA + q] = m.fold(V::of(e[NA + q]), V::of(imp[q])).get();
                    }
                    w.push_slice(meta, &out);
                }
                (None, Some(j)) => {
                    let (o, meta) = (entry::<S>(odd.0, j), odd.1[j]);
                    let imp = self.mf.fold::<NQ>(meta.prev);
                    for s in 0..NA {
                        out[s] = m.mul(V::of(o[s])).get();
                    }
                    for q in 0..NQ {
                        out[NA + q] = m.fold(V::of(imp[q]), V::of(o[NA + q])).get();
                    }
                    w.push_slice(meta, &out);
                }
                (None, None) => unreachable!(),
            }
        })
    }
}

/// The kernels for a layout: specialized for the shapes in use (RAM; registers with 2, 3 or 4
/// distinct claim points), the runtime-shaped kernels otherwise. Both compute the same values.
fn kernels<'a>(lay: &'a Layout<'a>, force_dyn: bool) -> Box<dyn Rounds + 'a> {
    macro_rules! fixed {
        ($(($na:literal, $nq:literal, $nt:literal)),*) => {
            match (force_dyn, lay.ra, lay.folds.len(), lay.terms.len()) {
                $((false, $na, $nq, $nt) => Box::new(Fixed::<$na, $nq, $nt, { $na + $nq }>::new(lay)),)*
                _ => Box::new(DynRounds { lay, mf: MultiFold::new(&lay.folds) }),
            }
        };
    }
    // x86-64: also the register Twist's six-term shape of images with M instructions.
    #[cfg(target_arch = "x86_64")]
    return fixed!((1, 2, 2), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 6, 6));
    #[cfg(not(target_arch = "x86_64"))]
    fixed!((1, 2, 2), (2, 2, 2), (3, 3, 3), (4, 4, 4))
}

/// The n cycle rounds of a read/write-checking sumcheck whose cycle polynomial is
///   sum_terms scale_term eq(tau_j, t) sum_k ra_a(k, t) Val_q(k, t) + sum_extras eq(tau_j, t) x(t)
/// with dense extras (j, x). Each round sends s(X) = sum_j pi_j eq(tau_j,i, X) Q_j(X) in full,
/// with pi_j the bound eq prefix of point j. Returns the point and the bound matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cycle_rounds<P: crate::protocol::ProverTr + ?Sized>(
    tr: &mut P,
    m: CycleMajor,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    extras: Vec<(usize, Vec<K>)>,
    claims: Option<Vec<K>>,
    grind: u32,
) -> (Vec<K>, CycleMajor) {
    run_rounds::<P, NoSource>(tr, Start::Matrix(m), lay, tau, scale, extras, None, claims, grind, false, None)
}

/// The same rounds, with the first `virtual_rounds` rounds' rows built on the fly from `src` and
/// the matrix materialized directly at level `virtual_rounds` (no lower level is ever stored).
/// `first`, when given, holds every extra's first-round pair sums (sum_p eq(tau_j[1..], p) x(2p),
/// the same with x(2p + 1)), computed by whoever built the extra in that pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cycle_rounds_from<P: crate::protocol::ProverTr + ?Sized, L: Source>(
    tr: &mut P,
    src: &L,
    virtual_rounds: usize,
    stride: usize,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    extras: Vec<(usize, Vec<K>)>,
    first: Option<Vec<(K, K)>>,
    claims: Option<Vec<K>>,
    grind: u32,
) -> (Vec<K>, CycleMajor) {
    run_rounds(tr, Start::Virtual { src, rounds: virtual_rounds, stride }, lay, tau, scale, extras, first, claims, grind, false, None)
}

/// [`cycle_rounds_from`] with dense [`Products`] (kind 1's region terms) and no per-point claims (their round
/// messages come from the tables, as the dense reference's). The products end bound at the returned point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cycle_rounds_with_products<P: crate::protocol::ProverTr + ?Sized, L: Source>(
    tr: &mut P,
    src: &L,
    virtual_rounds: usize,
    stride: usize,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    prods: &mut Products,
    grind: u32,
) -> (Vec<K>, CycleMajor) {
    run_rounds(tr, Start::Virtual { src, rounds: virtual_rounds, stride }, lay, tau, scale, Vec::new(), None, None, grind, false, Some(prods))
}

/// A source with no rows (the materialized start).
pub(crate) struct NoSource;
impl Source for NoSource {
    type Level<'s> = NoSource;
    fn level(&self, _: &[K]) -> NoSource {
        unreachable!()
    }
}
impl Level for NoSource {
    fn count(&self, _: usize) -> usize {
        unreachable!()
    }
    fn row<W: Sink>(&self, _: usize, _: &mut W) {
        unreachable!()
    }
    fn message(&self, _: &[(usize, usize, usize)], _: &[Vec<K>], _: bool) -> Vec<[K; 3]> {
        unreachable!()
    }
}

/// Dense extras (`run_rounds`) may be stored only up to their zero tail (a halted trace's zero
/// increments), in whole chunks of this many entries: the message pass reads them in these chunks,
/// and the x86 fold in its own (a divisor).
pub(crate) const EXTRA_CHUNK: usize = 2 << 12;

/// After a fold: an extra stored up to its zero tail keeps whole [`EXTRA_CHUNK`]s (zeros appended)
/// or becomes the full table of `full` entries.
fn pad_extra(x: &mut Vec<K>, full: usize) {
    let want = x.len().next_multiple_of(EXTRA_CHUNK).max(EXTRA_CHUNK).min(full).max(x.len());
    x.resize(want, zero());
}

/// A dense two-table product of the cycle rounds (kind 1's region terms, J6.3, J6.5 step 1):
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
/// (2 per product: 4 GiB at n = 30 for kind 1's two products and virt = 4) and folded each round.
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
    fn message(&self, e: &[Vec<K>], big_q: &mut [[K; 3]]) {
        let i = self.point.len();
        let pairs = 1usize << (self.n - i - 1);
        let c = super::chunk_len(pairs);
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
    fn bind(&mut self, r: K) {
        self.point.push(r);
        let i = self.point.len();
        if let Some(tabs) = &mut self.tabs {
            for (a, b) in tabs.iter_mut() {
                super::fold_table(a, r);
                super::fold_table(b, r);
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

enum Start<'a, L> {
    Matrix(CycleMajor),
    Virtual { src: &'a L, rounds: usize, stride: usize },
}

#[allow(clippy::too_many_arguments)]
/// Fold a dense extra table at r (low variable, into a new table) and return the next round's
/// (sum_p e[p] x'(2p), sum_p e[p] x'(2p + 1)) over the folded table x', in one pass: four pairs
/// per ZMM product, the folded table streamed when large.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
fn fold_extra(x: &mut Vec<K>, r: K, e: &[K]) -> (K, K) {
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

#[allow(clippy::too_many_arguments)]
fn run_rounds<P: crate::protocol::ProverTr + ?Sized, L: Source>(
    tr: &mut P,
    start: Start<L>,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    mut extras: Vec<(usize, Vec<K>)>,
    first: Option<Vec<(K, K)>>,
    mut claims: Option<Vec<K>>,
    grind: u32,
    force_dyn: bool,
    mut prods: Option<&mut Products>,
) -> (Vec<K>, CycleMajor) {
    use jolt_algebra::Field;
    let kern = kernels(lay, force_dyn);
    use crate::protocol::{eq1, one, prove_round};
    let n = tau[0].len();
    let (mut m, src, virt) = match start {
        Start::Matrix(m) => {
            assert_eq!(m.rows(), 1 << n);
            (Some(m), None, 0)
        }
        Start::Virtual { src, rounds, stride } => {
            assert_eq!(stride, lay.stride());
            let virt = rounds.min(n);
            // No virtual round: store level 0 from the source.
            let m = (virt == 0).then(|| {
                src.level(&[]).materialize(1 << n, stride)
            });
            (m, Some(src), virt)
        }
    };
    assert!(n >= 1 && tau.iter().all(|t| t.len() == n) && scale.len() == lay.terms.len());
    // e[j][m] = eq(tau_j[i+1..], m) over the unbound variables above the current one.
    let mut e: Vec<Vec<K>> = tau.iter().map(|t| crate::eq::eq_table_par(&t[1..])).collect();
    let mut pi = vec![one(); tau.len()];
    let mut point = Vec::with_capacity(n);
    let trace = std::env::var_os("BINARY_JOLT_TWIST_TRACE").is_some();
    if let Some(c) = &claims {
        assert_eq!(c.len(), tau.len());
    }
    // The message of the next stored round when the bind computed it.
    let mut pending: Option<Msg> = None;
    // The extras' next-round sums when their fold (or, for the first round, their builder)
    // computed them.
    assert!(first.as_ref().is_none_or(|f| f.len() == extras.len()));
    let mut extras_msg: Option<Vec<(K, K)>> = first;
    for i in 0..n {
        let start = std::time::Instant::now();
        // With per-point claims, Q_j(1) follows from claim_j = s_j(0) + s_j(1) (Gruen), so the
        // kernels skip it; without them (or when pi_j tau_j,i = 0) they compute it.
        let inv: Option<Vec<K>> = claims.as_ref().and_then(|_| pi.iter().zip(tau).map(|(&p, t)| (p * t[i]).inverse()).collect());
        let s1 = inv.is_none();
        let (mut q, counts) = if i < virt {
            (src.unwrap().level(&point).message(&lay.terms, &e, s1), None)
        } else if let Some((q, counts)) = pending.take() {
            (q, Some(counts))
        } else {
            let (q, counts) = kern.message(m.as_ref().unwrap(), &e, s1);
            (q, Some(counts))
        };
        // The stored rounds' kernels read the stored rows; a repeated tail row adds its pairs here.
        if let Some(tq) = m.as_ref().filter(|_| i >= virt).and_then(|m| kern.tail_message(m, &e, s1)) {
            for (a, b) in q.iter_mut().zip(tq) {
                for x in 0..3 {
                    a[x] += b[x];
                }
            }
        }
        let t_msg = start.elapsed().as_secs_f64();
        // Q_j as (Q(0), Q(1), Q(inf)).
        let mut big_q = vec![[zero(); 3]; tau.len()];
        for ((qt, &(j, _, _)), &sc) in q.iter().zip(&lay.terms).zip(scale) {
            for x in 0..3 {
                big_q[j][x] += sc * qt[x];
            }
        }
        let fused = extras_msg.take();
        for (k, (j, x)) in extras.iter().enumerate() {
            if let Some(f) = &fused {
                big_q[*j][0] += f[k].0;
                big_q[*j][1] += f[k].1;
                continue;
            }
            // Unreduced per task (one reduction each).
            let (x0, x1) = x
                .par_chunks(EXTRA_CHUNK)
                .zip(e[*j].par_chunks(EXTRA_CHUNK / 2))
                .map(|(xs, ej)| {
                    let (mut a, mut b) = (Wide::zero(), Wide::zero());
                    for (p, &w) in ej[..xs.len() / 2].iter().enumerate() {
                        let w = Mul::new(w);
                        a.madd(&w, V::at(xs, 2 * p));
                        b.madd(&w, V::at(xs, 2 * p + 1));
                    }
                    (a.get(), b.get())
                })
                .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1));
            big_q[*j][0] += x0;
            big_q[*j][1] += x1;
        }
        if let Some(pr) = prods.as_deref() {
            // Per-point claims (Gruen) would have to include the products: kind 1 passes none.
            assert!(claims.is_none(), "products with per-point claims");
            pr.message(&e, &mut big_q);
        }
        if let (Some(inv), Some(cl)) = (&inv, &claims) {
            for j in 0..tau.len() {
                // pi_j (a_j Q_j(0) + tau_j,i Q_j(1)) = claim_j, with a_j = 1 + tau_j,i.
                big_q[j][1] = (cl[j] + pi[j] * (one() + tau[j][i]) * big_q[j][0]) * inv[j];
            }
        }
        // s(X) = sum_j pi_j ((1 + tau_j,i) + X) Q_j(X), Q_j = c0 + c1 X + c2 X^2.
        let mut s = [zero(); 4];
        for (j, &[q0, q1, qi]) in big_q.iter().enumerate() {
            let c = [q0, q1 + q0 + qi, qi];
            let a = one() + tau[j][i];
            for (d, &cd) in c.iter().enumerate() {
                s[d] += pi[j] * a * cd;
                s[d + 1] += pi[j] * cd;
            }
        }
        let r = prove_round(tr, &s, grind);
        point.push(r);
        if let Some(cl) = &mut claims {
            for (j, &[q0, q1, qi]) in big_q.iter().enumerate() {
                let qr = q0 + r * ((q1 + q0 + qi) + r * qi);
                cl[j] = pi[j] * (one() + tau[j][i] + r) * qr;
            }
        }
        for (p, t) in pi.iter_mut().zip(tau) {
            *p *= eq1(t[i], r);
        }
        if let Some(pr) = prods.as_deref_mut() {
            pr.bind(r);
        }
        if i + 1 < n {
            #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
            for ej in e.iter_mut() {
                let next = crate::pool::collect(ej.len() / 2, |j| ej[2 * j] + ej[2 * j + 1]);
                crate::pool::give(std::mem::replace(ej, next));
            }
            // e[j] summed over its low variable is eq(tau_j[i + 2..], .): computed afresh (one
            // product per entry, written once) instead of a pass reading the old table.
            #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            for (ej, t) in e.iter_mut().zip(tau) {
                let next = crate::eq::eq_table_par(&t[i + 2..]);
                crate::pool::give(std::mem::replace(ej, next));
            }
        }
        let t_b = std::time::Instant::now();
        // The next round's s1, as the next iteration derives it.
        let s1_next = || claims.is_none() || pi.iter().zip(tau).any(|(&p, t)| (p * t[i + 1]).inverse().is_none());
        if i + 1 == virt && i + 1 < n {
            // Materialize the first stored level directly, with its round's message per segment.
            let s1n = s1_next();
            let (mm, parts) = src.unwrap().level(&point).materialize_then(1 << (n - virt), lay.stride(), |sg, seg| {
                let half = (seg.offsets.len() - 1) / 2;
                kern.segment_message(seg, sg * half, &e, s1n)
            });
            if parts.iter().all(|p| p.is_some()) {
                let (gs, cs): (Vec<Vec<[K; 3]>>, Vec<Vec<u32>>) = parts.into_iter().map(|p| p.unwrap()).unzip();
                pending = Some((reduce_terms(gs, lay.terms.len()), cs));
            }
            m = Some(mm);
        } else if i + 1 == virt {
            m = Some(src.unwrap().level(&point).materialize(1 << (n - virt), lay.stride()));
        } else if i >= virt && i + 1 < n {
            // Bind, with the next round's message.
            let (bound, msg) = kern.bind_message(m.take().unwrap(), r, counts.unwrap(), &e, s1_next());
            m = Some(bound);
            pending = msg;
        } else if i >= virt {
            m = Some(kern.bind(m.take().unwrap(), r, counts.unwrap()));
        }
        let t_bind = t_b.elapsed().as_secs_f64();
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        if i + 1 < n {
            // Fold each extra and sum the next round's pairs (weights e, already updated) in the
            // same pass, instead of a fold pass and a message pass reading the folded table.
            extras_msg = Some(
                extras
                    .iter_mut()
                    .map(|(j, x)| {
                        let sums = fold_extra(x, r, &e[*j]);
                        pad_extra(x, 2 * e[*j].len());
                        sums
                    })
                    .collect(),
            );
        } else {
            for (_, x) in extras.iter_mut() {
                super::fold_table(x, r);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        for (j, x) in extras.iter_mut() {
            super::fold_table(x, r);
            if i + 1 < n {
                pad_extra(x, 2 * e[*j].len());
            }
        }
        if trace && (i < 7 || i + 1 == n) {
            let entries = m.as_ref().map_or(0, |m| m.len());
            let kind = if i < virt { "virtual" } else { "stored" };
            eprintln!("  cycle round {i} ({kind}): -> {entries} entries, {:.4}s (message {t_msg:.4}s, bind {t_bind:.4}s)", start.elapsed().as_secs_f64());
        }
    }
    (point, m.unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{jt, mle, verify_rounds, TestRng};

    /// Random sparse memory traffic over `cells` cells with three eq points and the given
    /// address-slot count and terms, checked against dense Val tables; the specialized and the
    /// runtime-shaped kernels must produce the same proof bytes.
    /// Padding-aware: a matrix whose rows from `from` on repeat one row (stored once, `build_tail`)
    /// gives the bytes and the bound row of the same matrix stored in full, for every kernel and
    /// claim mode, with the repeated row empty or not, from the first row, mid-segment and the
    /// last row; dense extras stored up to their zero tail too.
    #[test]
    fn repeated_tail_rows_match_the_stored_matrix() {
        let mut rng = TestRng(23);
        let lay_terms: Vec<(usize, usize, usize)> = vec![(0, 0, 0), (1, 1, 1), (0, 1, 1)];
        let nus: Vec<Vec<K>> = (0..2).map(|_| rng.ks(6)).collect();
        let folds: Vec<WordFold> = nus.iter().map(|nu| WordFold::at(nu)).collect();
        let lay = Layout { ra: 2, folds: folds.iter().collect(), terms: lay_terms.clone() };
        let stride = lay.stride();
        for n in [2usize, 5, 9, 12, 15] {
            let rows = 1usize << n;
            let entries = |rng: &mut TestRng| -> (Vec<K>, Vec<Meta>) {
                let mut cols: Vec<u32> = (0..rng.next_u64() % 4).map(|_| (rng.next_u64() % 16) as u32).collect();
                cols.sort();
                cols.dedup();
                let meta: Vec<Meta> = cols.iter().map(|&c| Meta { prev: rng.next_u64(), next: rng.next_u64(), col: c }).collect();
                (rng.ks(meta.len() * stride), meta)
            };
            for (k, from) in [0, 1, rows / 2 + 1, rows / 3, rows - 1].into_iter().enumerate() {
                let live: Vec<(Vec<K>, Vec<Meta>)> = (0..from).map(|_| entries(&mut rng)).collect();
                let (tk, tm) = if k == 2 { (Vec::new(), Vec::new()) } else { entries(&mut rng) };
                let row = |r: usize| if r < from { (&live[r].0, &live[r].1) } else { (&tk, &tm) };
                let count = |r: usize| row(r).1.len();
                let fill = |r: usize, w: &mut RowWriter| {
                    let (ks, meta) = row(r);
                    for (m, e) in meta.iter().zip(ks.chunks(stride)) {
                        w.push_slice(*m, e);
                    }
                };
                let tau: Vec<Vec<K>> = (0..2).map(|_| rng.ks(n)).collect();
                let taus: Vec<&[K]> = tau.iter().map(|x| x.as_slice()).collect();
                let scale = rng.ks(lay_terms.len());
                // An extra that is zero from cycle `from` on, stored in full and up to its zero tail.
                let x: Vec<K> = (0..rows).map(|u| if u < from { rng.k() } else { K::from_raw(0) }).collect();
                let short = x[..from.next_multiple_of(EXTRA_CHUNK).max(EXTRA_CHUNK).min(rows)].to_vec();
                let claims = Some(rng.ks(2));
                for force_dyn in [false, true] {
                    for cl in [None, claims.clone()] {
                        let mut pa = jt::prover(b"tail-rows");
                        let m = CycleMajor::build(rows, stride, count, fill);
                        let (ra, a) = run_rounds::<_, NoSource>(&mut pa, Start::Matrix(m), &lay, &taus, &scale, vec![(1, x.clone())], None, cl.clone(), 2, force_dyn, None);
                        let mut pb = jt::prover(b"tail-rows");
                        let tail = Some(TailRow { from, ks: tk.clone(), meta: tm.clone() });
                        let m = CycleMajor::build_tail(rows, stride, count, fill, tail);
                        let (rb, b) = run_rounds::<_, NoSource>(&mut pb, Start::Matrix(m), &lay, &taus, &scale, vec![(1, short.clone())], None, cl.clone(), 2, force_dyn, None);
                        let what = format!("n={n} from={from} dyn={force_dyn} claims={}", cl.is_some());
                        assert_eq!(ra, rb, "{what}: point");
                        assert_eq!(pa.narg(), pb.narg(), "{what}: bytes");
                        let ((ka, ma), (kb, mb)) = (a.into_row(), b.into_row());
                        assert_eq!(ka, kb, "{what}: bound row");
                        assert_eq!(ma.iter().map(|m| (m.prev, m.next, m.col)).collect::<Vec<_>>(), mb.iter().map(|m| (m.prev, m.next, m.col)).collect::<Vec<_>>(), "{what}: metas");
                    }
                }
            }
        }
    }

    #[test]
    fn cycle_rounds_match_dense_oracle() {
        let mut rng = TestRng(21);
        type Terms = Vec<(usize, usize, usize)>;
        let layouts: [(usize, Terms); 3] = [
            (2, vec![(0, 0, 0), (1, 1, 1), (2, 0, 2), (0, 1, 2)]),
            (3, vec![(0, 0, 0), (1, 1, 1), (2, 2, 2)]),
            (1, vec![(0, 0, 0), (1, 0, 1), (2, 0, 2)]),
        ];
        for (n, cells) in [(1usize, 4usize), (3, 4), (5, 8), (7, 16), (8, 32), (9, 32), (13, 64)] {
            let t = 1usize << n;
            // Each cycle touches 1..=3 distinct cells and writes a random increment to one.
            let mut mem: Vec<u64> = (0..cells).map(|_| rng.next_u64()).collect();
            let mut accesses: Vec<Vec<(u32, [bool; 3])>> = Vec::new();
            let mut writes = Vec::new();
            let mut before = Vec::new();
            for _ in 0..t {
                let mut cols: Vec<u32> = (0..1 + rng.next_u64() % 3).map(|_| (rng.next_u64() % cells as u64) as u32).collect();
                cols.sort();
                cols.dedup();
                let acc = cols.iter().map(|&c| (c, [0, 1, 2].map(|_| rng.next_u64() & 1 == 1))).collect();
                let wcol = cols[(rng.next_u64() % cols.len() as u64) as usize];
                let inc = rng.next_u64();
                before.push(mem.clone());
                mem[wcol as usize] ^= inc;
                writes.push((wcol, inc));
                accesses.push(acc);
            }
            let nus: Vec<Vec<K>> = (0..3).map(|_| rng.ks(6)).collect();
            let folds: Vec<WordFold> = nus.iter().map(|nu| WordFold::at(nu)).collect();
            let tau: Vec<Vec<K>> = (0..3).map(|_| rng.ks(n)).collect();
            let xs = [rng.ks(t), rng.ks(t)];
            for (na, terms) in &layouts {
                let (na, terms) = (*na, terms.clone());
                let scale = rng.ks(terms.len());
                let lay = Layout { ra: na, folds: folds.iter().collect(), terms: terms.clone() };
                let build = || {
                    CycleMajor::build(t, lay.stride(), |u| accesses[u].len(), |u, w| {
                        for &(c, ra) in &accesses[u] {
                            let prev = before[u][c as usize];
                            let next = if writes[u].0 == c { prev ^ writes[u].1 } else { prev };
                            w.push(Meta { prev, next, col: c }, |s| if s < na { K::from_raw(ra[s] as u128) } else { folds[s - na].fold(prev) });
                        }
                    })
                };
                // Dense oracle tables over (cycle, cell), cycle low.
                let idx = |u: usize, k: usize| u + t * k;
                let mut ra = vec![vec![K::from_raw(0); t * cells]; na];
                let mut val = vec![vec![K::from_raw(0); t * cells]; 3];
                for u in 0..t {
                    for k in 0..cells {
                        for q in 0..3 {
                            val[q][idx(u, k)] = folds[q].fold(before[u][k]);
                        }
                    }
                    for &(c, b) in &accesses[u] {
                        for a in 0..na {
                            ra[a][idx(u, c as usize)] = K::from_raw(b[a] as u128);
                        }
                    }
                }
                let eqs: Vec<Vec<K>> = tau.iter().map(|x| crate::eq::eq_table(x)).collect();
                let mut claim = K::from_raw(0);
                for u in 0..t {
                    for k in 0..cells {
                        for (&(j, a, q), &sc) in terms.iter().zip(&scale) {
                            claim += sc * eqs[j][u] * ra[a][idx(u, k)] * val[q][idx(u, k)];
                        }
                    }
                    claim += eqs[0][u] * xs[0][u] + eqs[2][u] * xs[1][u];
                }
                let taus: Vec<&[K]> = tau.iter().map(|x| x.as_slice()).collect();
                let mut proofs = Vec::new();
                // Per-eq-point sums, for the claim-tracking path.
                let mut per_j = vec![K::from_raw(0); 3];
                for u in 0..t {
                    for k in 0..cells {
                        for (&(j, a, q), &sc) in terms.iter().zip(&scale) {
                            per_j[j] += sc * eqs[j][u] * ra[a][idx(u, k)] * val[q][idx(u, k)];
                        }
                    }
                    per_j[0] += eqs[0][u] * xs[0][u];
                    per_j[2] += eqs[2][u] * xs[1][u];
                }
                for (force_dyn, claims) in [(false, None), (true, None), (false, Some(per_j.clone())), (true, Some(per_j))] {
                    let mut pr = jt::prover(b"sparse");
                    let extras = vec![(0, xs[0].clone()), (2, xs[1].clone())];
                    let (r_t, bound) = run_rounds::<_, NoSource>(&mut pr, Start::Matrix(build()), &lay, &taus, &scale, extras, None, claims.clone(), 2, force_dyn, None);
                    let (ks, metas) = bound.into_row();
                    // Every bound entry equals the dense MLE at (r_t, col); untouched cells have ra = 0.
                    for (e, meta) in ks.chunks(lay.stride()).zip(&metas) {
                        let k = meta.col as usize;
                        let at = |tab: &Vec<K>| mle(&tab[t * k..t * (k + 1)], &r_t);
                        for a in 0..na {
                            assert_eq!(e[a], at(&ra[a]), "n={n} ra");
                        }
                        for q in 0..3 {
                            assert_eq!(e[na + q], at(&val[q]), "n={n} val");
                        }
                    }
                    let narg = pr.narg().to_vec();
                    let mut v = jt::verifier(b"sparse", &narg);
                    let (pt, fin) = verify_rounds(&mut v, claim, n, 3, 2).unwrap();
                    assert_eq!(pt, r_t);
                    let e_r: Vec<K> = tau.iter().map(|x| crate::eq::eq_eval(x, &r_t)).collect();
                    let mut want = e_r[0] * mle(&xs[0], &r_t) + e_r[2] * mle(&xs[1], &r_t);
                    for e in ks.chunks(lay.stride()) {
                        for (&(j, a, q), &sc) in terms.iter().zip(&scale) {
                            want += sc * e_r[j] * e[a] * e[na + q];
                        }
                    }
                    assert_eq!(fin, want);
                    proofs.push(narg);
                }
                assert!(proofs.iter().all(|p| *p == proofs[0]), "n={n} na={na}: kernels or claim tracking differ");
            }
        }
    }
}
