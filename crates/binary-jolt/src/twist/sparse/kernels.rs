//! The per-round kernels over the stored matrix: specialized to the layouts in use (`Fixed`), with
//! runtime-shaped ones (`DynRounds`) for the rest; both compute the same values.

use super::matrix::{union, CycleMajor, Row, RowWriter, Segment, MIN_SEG_ROWS};
use super::{Layout, Meta, MultiFold};
use crate::protocol::{zero, K};
use crate::simd::{Mul, Wide, V};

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
        let w: Vec<K> = e.iter().map(|x| crate::sumcheck::tail::hole_mass(x, pairs.clone())).collect();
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
pub(super) fn kernels<'a>(lay: &'a Layout<'a>) -> Box<dyn Rounds + 'a> {
    macro_rules! fixed {
        ($(($na:literal, $nq:literal, $nt:literal)),*) => {
            match (lay.ra, lay.folds.len(), lay.terms.len()) {
                $(($na, $nq, $nt) => Box::new(Fixed::<$na, $nq, $nt, { $na + $nq }>::new(lay)),)*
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
