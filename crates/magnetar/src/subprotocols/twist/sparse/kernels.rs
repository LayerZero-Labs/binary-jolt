//! The per-round kernels over the stored matrix, specialized to the layouts in use (`Fixed`, and `LaneKernels`
//! for the layouts with one address and value slot per term).

use super::matrix::{union, CycleMajor, Row, RowWriter, Segment, MIN_SEG_ROWS};
use super::{LaneAcc, LaneFold, LaneMul, Lanes, Layout, Meta, MultiFold};
use crate::protocol::{zero, K};
use crate::field::simd::{Mul, Wide, V};

/// The two per-round kernels of the cycle rounds.
pub(super) trait Rounds: Sync {
    /// For every term (j, a, q): (q(0), q(1), q(inf)) of q(X) = sum_m e[j][m] sum_col ra_a(X)
    /// Val_q(X), where (X = 0, 1) are rows 2m, 2m+1; and the per-segment union sizes.
    /// With `s1` false the q(1) values are left zero (the driver derives them from its claims).
    fn message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<Vec<u32>>);
    /// Row m := (1 + r) row 2m + r row 2m+1, entrywise with implicit values.
    fn bind(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>) -> CycleMajor;
    /// `bind`, and the next round's `message` over the bound rows (eq weights `e`) in the same
    /// pass; None when the kernels do not fuse the two (the caller then calls `message`).
    fn bind_message(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>, e: &[Vec<K>], s1: bool) -> (CycleMajor, Option<Msg>);
    /// The message terms and union sizes of one segment's row pairs (global pairs first, ..).
    fn segment_message(&self, seg: &Segment, first: usize, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<u32>);
    /// The message terms of one pair of rows (even, odd), weighted per eq point j by `w[j]`.
    fn pair_message(&self, w: &[K], even: Row, odd: Row, s1: bool) -> Vec<[K; 3]>;
    /// The message terms of the matrix's tail pairs (`CycleMajor::tail_pairs`; zero without a
    /// tail): two equal rows, weighted by the eq mass of their pairs.
    fn tail_message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> Option<Vec<[K; 3]>> {
        let (pairs, row) = m.tail_pairs()?;
        let w: Vec<K> = e.iter().map(|x| crate::subprotocols::sumcheck::tail::hole_mass(x, pairs.clone())).collect();
        Some(self.pair_message(&w, row, row, s1))
    }
}

/// A round message: per term (q(0), q(1), q(inf)), and the per-segment pair union sizes.
pub(super) type Msg = (Vec<[K; 3]>, Vec<Vec<u32>>);

pub(super) fn reduce_terms(accs: Vec<Vec<[K; 3]>>, nt: usize) -> Vec<[K; 3]> {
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

    fn segment_message(&self, seg: &Segment, first: usize, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<u32>) {
        let (g, c) = if s1 { self.segment_pairs::<true>(e, seg, first) } else { self.segment_pairs::<false>(e, seg, first) };
        (g.to_vec(), c)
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

/// Kernels of the layouts whose term t is (j_t, t, t): N address slots, N value slots (stride 2N), one term per
/// slot pair (the register Twist's). An entry's address slots and value slots are each one [`Lanes`], so its
/// products and its bind are lane-by-lane operations, one per entry instead of one per term.
struct LaneKernels<const N: usize> {
    point: [usize; N],
    lf: LaneFold<N>,
}

impl<const N: usize> LaneKernels<N> {
    fn new(lay: &Layout) -> Self {
        assert!(lay.ra == N && lay.folds.len() == N && lay.terms.len() == N);
        assert!(lay.terms.iter().enumerate().all(|(t, &(_, a, q))| a == t && q == t), "one address and value slot per term");
        LaneKernels { point: std::array::from_fn(|t| lay.terms[t].0), lf: LaneFold::new(std::array::from_fn(|t| lay.folds[t])) }
    }

    /// Entry i's address and value slots.
    #[inline(always)]
    fn entry(ks: &[K], i: usize) -> (Lanes<N>, Lanes<N>) {
        let e = &ks[2 * N * i..2 * N * (i + 1)];
        (Lanes::load(&e[..N]), Lanes::load(&e[N..]))
    }

    /// Add pair m's contribution to the totals `g` (lane t: term t's (q(0), q(1), q(inf))); returns its
    /// column-union size.
    #[inline(always)]
    fn pair_msg<const S1: bool>(&self, e: &[Vec<K>], mi: usize, even: Row, odd: Row, g: &mut [LaneAcc<N>; 3]) -> u32 {
        // The pair's products are added unreduced (one reduction per sum).
        let mut s = [LaneAcc::zero(); 3];
        let mut k = 0u32;
        union(even.1, odd.1, |ei, oi| {
            k += 1;
            match (ei, oi) {
                (Some(ei), Some(oi)) => {
                    let ((re, ve), (ro, vo)) = (Self::entry(even.0, ei), Self::entry(odd.0, oi));
                    s[0].madd2(re, ve);
                    if S1 {
                        s[1].madd2(ro, vo);
                    }
                    s[2].madd2(re.add(ro), ve.add(vo));
                }
                (Some(ei), None) => {
                    let (re, ve) = Self::entry(even.0, ei);
                    s[0].madd2(re, ve);
                    s[2].madd2(re, ve.add(self.lf.fold(even.1[ei].next)));
                }
                (None, Some(oi)) => {
                    let (ro, vo) = Self::entry(odd.0, oi);
                    if S1 {
                        s[1].madd2(ro, vo);
                    }
                    s[2].madd2(ro, vo.add(self.lf.fold(odd.1[oi].prev)));
                }
                (None, None) => unreachable!(),
            }
        });
        let w = LaneMul::of(Lanes::of(|t| e[self.point[t]][mi]));
        for x in 0..3 {
            if x != 1 || S1 {
                g[x].madd(&w, s[x].reduced());
            }
        }
        k
    }

    /// The pair messages of one segment's rows (pairs first, first + 1, ..) and their union sizes.
    fn segment_pairs<const S1: bool>(&self, e: &[Vec<K>], seg: &Segment, first: usize) -> ([LaneAcc<N>; 3], Vec<u32>) {
        let mut g = [LaneAcc::zero(); 3];
        let half = (seg.offsets.len() - 1) / 2;
        let counts = (0..half).map(|i| self.pair_msg::<S1>(e, first + i, seg.row(2 * i, 2 * N), seg.row(2 * i + 1, 2 * N), &mut g)).collect();
        (g, counts)
    }

    /// Bound row := (1 + r) even + r odd, entrywise with implicit values: every slot is A + r (A + B) with (A, B)
    /// the even and odd entries' slots, an absent entry's address slots 0 and value slots its neighbour's
    /// checkpoint folded.
    #[inline(always)]
    fn merge(&self, r: &LaneMul<N>, even: Row, odd: Row, w: &mut RowWriter) {
        union(even.1, odd.1, |ei, oi| {
            let (meta, (ra, va), (rb, vb)) = match (ei, oi) {
                (Some(i), Some(j)) => (Meta { prev: even.1[i].prev, next: odd.1[j].next, col: even.1[i].col }, Self::entry(even.0, i), Self::entry(odd.0, j)),
                (Some(i), None) => (even.1[i], Self::entry(even.0, i), (Lanes::zero(), self.lf.fold(even.1[i].next))),
                (None, Some(j)) => (odd.1[j], (Lanes::zero(), self.lf.fold(odd.1[j].prev)), Self::entry(odd.0, j)),
                (None, None) => unreachable!(),
            };
            w.push_lanes(meta, ra.add(r.mul(ra.add(rb))), va.add(r.mul(va.add(vb))));
        })
    }
}

/// Per-term (q(0), q(1), q(inf)) from lane sums.
fn lane_terms<const N: usize>(g: [LaneAcc<N>; 3]) -> Vec<[K; 3]> {
    let l = g.map(|a| a.reduced().get());
    (0..N).map(|t| std::array::from_fn(|x| l[x][t])).collect()
}

/// Sum per-segment lane sums.
fn merge_lanes<const N: usize>(parts: impl IntoIterator<Item = [LaneAcc<N>; 3]>) -> Vec<[K; 3]> {
    let mut total = [Lanes::<N>::zero(); 3];
    for g in parts {
        for x in 0..3 {
            total[x] = total[x].add(g[x].reduced());
        }
    }
    let l = total.map(Lanes::get);
    (0..N).map(|t| std::array::from_fn(|x| l[x][t])).collect()
}

impl<const N: usize> Rounds for LaneKernels<N> {
    fn pair_message(&self, w: &[K], even: Row, odd: Row, s1: bool) -> Vec<[K; 3]> {
        let e: Vec<Vec<K>> = w.iter().map(|&x| vec![x]).collect();
        let mut g = [LaneAcc::zero(); 3];
        if s1 {
            self.pair_msg::<true>(&e, 0, even, odd, &mut g);
        } else {
            self.pair_msg::<false>(&e, 0, even, odd, &mut g);
        }
        lane_terms(g)
    }

    fn message(&self, m: &CycleMajor, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<Vec<u32>>) {
        assert!(m.stride == 2 * N && e.iter().all(|x| x.len() == m.rows() / 2));
        let init = || [LaneAcc::zero(); 3];
        let (states, counts) = if s1 {
            m.pairs(init, |g, mi, even, odd| self.pair_msg::<true>(e, mi, even, odd, g))
        } else {
            m.pairs(init, |g, mi, even, odd| self.pair_msg::<false>(e, mi, even, odd, g))
        };
        (merge_lanes(states), counts)
    }

    fn bind(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>) -> CycleMajor {
        let r = LaneMul::splat(r);
        m.rebind(counts, || (), |_, even, odd, w| self.merge(&r, even, odd, w))
    }

    /// Each segment's next-round pairs are summed right after the segment is bound (the stored
    /// rounds read the matrix once per round instead of twice).
    fn bind_message(&self, m: CycleMajor, r: K, counts: Vec<Vec<u32>>, e: &[Vec<K>], s1: bool) -> (CycleMajor, Option<Msg>) {
        if m.seg_rows < 2 * MIN_SEG_ROWS {
            return (self.bind(m, r, counts), None);
        }
        assert!(e.iter().all(|x| x.len() == m.rows() / 4));
        let half = m.seg_rows / 4;
        let r = LaneMul::splat(r);
        let (m, parts) = m.rebind_then(counts, || (), |_, even, odd, w| self.merge(&r, even, odd, w), |sg, seg| {
            if s1 {
                self.segment_pairs::<true>(e, seg, sg * half)
            } else {
                self.segment_pairs::<false>(e, seg, sg * half)
            }
        });
        let (gs, cs): (Vec<[LaneAcc<N>; 3]>, Vec<Vec<u32>>) = parts.into_iter().unzip();
        (m, Some((merge_lanes(gs), cs)))
    }

    fn segment_message(&self, seg: &Segment, first: usize, e: &[Vec<K>], s1: bool) -> (Vec<[K; 3]>, Vec<u32>) {
        let (g, c) = if s1 { self.segment_pairs::<true>(e, seg, first) } else { self.segment_pairs::<false>(e, seg, first) };
        (lane_terms(g), c)
    }
}

/// The kernels for a layout: the RAM Twist's (one address slot, two value points) and the register
/// Twist's two claim shapes (`register::Plan`; one address and value slot per term).
pub(super) fn kernels<'a>(lay: &'a Layout<'a>) -> Box<dyn Rounds + 'a> {
    match (lay.ra, lay.folds.len(), lay.terms.len()) {
        (1, 2, 2) => Box::new(Fixed::<1, 2, 2, 3>::new(lay)),
        (2, 2, 2) => Box::new(LaneKernels::<2>::new(lay)),
        (3, 3, 3) => Box::new(LaneKernels::<3>::new(lay)),
        shape => panic!("no cycle-round kernel for the layout {shape:?}"),
    }
}
