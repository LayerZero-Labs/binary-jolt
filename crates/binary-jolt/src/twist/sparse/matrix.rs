//! The cycle-major matrix: rows of sorted entries in segments bound in place.

use super::{Meta, Sink, TailRow};
use crate::protocol::K;
use rayon::prelude::*;
use std::mem::MaybeUninit;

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

/// Rows [s R, (s + 1) R) of the matrix, R = `CycleMajor::seg_rows`: local row r holds entries
/// offsets[r]..offsets[r + 1], sorted by column.
pub(crate) struct Segment {
    ks: Vec<K>,
    meta: Vec<Meta>,
    pub(super) offsets: Vec<u32>,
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
    pub(super) seg_rows: usize,
    pub(super) stride: usize,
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
pub(super) const MIN_SEG_ROWS: usize = 2;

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
    pub(super) fn row(&self, r: usize, stride: usize) -> (&[K], &[Meta]) {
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
pub(super) fn union(even: &[Meta], odd: &[Meta], mut f: impl FnMut(Option<usize>, Option<usize>)) {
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
pub(super) type Row<'s> = (&'s [K], &'s [Meta]);

impl CycleMajor {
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
    pub(super) fn tail_pairs(&self) -> Option<(std::ops::Range<usize>, Row<'_>)> {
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
    pub(super) fn pairs<A: Send>(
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
    pub(super) fn rebind<A>(mut self, mut counts: Vec<Vec<u32>>, init: impl Fn() -> A + Sync, merge: impl Fn(&mut A, Row, Row, &mut RowWriter) + Sync) -> Self {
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
    pub(super) fn rebind_then<A, B: Send>(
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
