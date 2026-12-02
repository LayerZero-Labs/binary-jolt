//! Evaluate the GF(2^128) Spartan relation over bit-sliced trace columns.
//! Per cycle, each guard is a parity and the B and C terms are 64-bit words.
//! Packing the words into slots shares each transpose across the rows that read it.

use super::{f128_row_vars, kernels::TASK_BITS};
use crate::circuit::Circuit;
use crate::eq::{eq_table, eq_table_par, ByteTables};
use crate::field::WordAcc;
use crate::sumcheck::tail::{hole_blocks, hole_mass, Hole};
use crate::protocol::*;
use crate::simd::{mul, Mul, Wide};
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
use crate::simd::V;
use crate::sumcheck::fold_in_place;
use crate::witness::{transpose64, Planes};
use rayon::prelude::*;
use std::ops::Range;

/// Where a row's word sits in the slot words: (slot, shift, mask).
#[derive(Clone, Copy, Debug)]
struct Lane {
    slot: usize,
    shift: u32,
    mask: u64,
}

impl Lane {
    #[inline]
    fn get(self, words: &[[u64; 64]], t: usize) -> u64 {
        (words[self.slot][t] >> self.shift) & self.mask
    }
}

/// One 64-bit slot per chunk: bit k is the XOR of z planes given as contiguous segments
/// (dst bit, src column, len) and single columns spread over the bits of a mask.
#[derive(Default)]
struct Slot {
    segments: Vec<(usize, usize, usize)>,
    terms: Vec<(usize, u64)>,
}

pub(super) struct F128Rows {
    guards: Vec<Vec<usize>>,
    slots: Vec<Slot>,
    b: Vec<Lane>,
    /// (row, lane) for the rows with a nonzero C.
    c: Vec<(usize, Lane)>,
}

/// An F2-linear word of z of degree < 64: runs (z start, len, shift) of consecutive z with
/// consecutive single-bit coefficients, and terms (z, coefficient).
struct WordForm {
    runs: Vec<(usize, usize, usize)>,
    terms: Vec<(usize, u64)>,
    width: usize,
}

impl WordForm {
    fn compile(entries: &[(usize, u128)]) -> Self {
        let mut e = entries.to_vec();
        e.sort_unstable_by_key(|&(z, _)| z);
        let (mut runs, mut terms, mut width) = (Vec::new(), Vec::new(), 0);
        let mut i = 0;
        while i < e.len() {
            let (z0, c0) = e[i];
            assert!(c0 >> 64 == 0, "F2^128 B/C coefficients have degree below 64");
            if c0.count_ones() != 1 {
                terms.push((z0, c0 as u64));
                width = width.max(128 - c0.leading_zeros() as usize);
                i += 1;
                continue;
            }
            let shift = c0.trailing_zeros() as usize;
            let mut len = 1;
            while i + len < e.len() && shift + len < 64 && e[i + len].0 == z0 + len && e[i + len].1 == 1u128 << (shift + len) {
                len += 1;
            }
            runs.push((z0, len, shift));
            width = width.max(shift + len);
            i += len;
        }
        WordForm { runs, terms, width }
    }
}

impl F128Rows {
    pub(super) fn new(circ: &Circuit) -> Self {
        assert!(circ.f128.len() <= 1 << f128_row_vars(circ) && circ.f128.len() <= 64);
        let guards = circ
            .f128
            .iter()
            .map(|r| {
                assert!(r[0].iter().all(|&(_, c)| c == 1), "F2^128 A rows are parities");
                r[0].iter().map(|&(z, _)| z).collect()
            })
            .collect();
        // Words widest first, each into the first slot with room.
        let mut items: Vec<(usize, usize, WordForm)> = Vec::new();
        for (j, r) in circ.f128.iter().enumerate() {
            items.push((1, j, WordForm::compile(&r[1])));
            items.push((2, j, WordForm::compile(&r[2])));
        }
        items.sort_by_key(|(side, j, f)| (std::cmp::Reverse(f.width), *side, *j));
        let mut slots: Vec<Slot> = Vec::new();
        let mut used: Vec<usize> = Vec::new();
        let mut b = vec![Lane { slot: 0, shift: 0, mask: 0 }; circ.f128.len()];
        let mut c = Vec::new();
        for (side, j, f) in items {
            if f.width == 0 {
                continue;
            }
            let slot = match used.iter().position(|&u| u + f.width <= 64) {
                Some(s) => s,
                None => {
                    slots.push(Slot::default());
                    used.push(0);
                    slots.len() - 1
                }
            };
            let at = used[slot];
            slots[slot].segments.extend(f.runs.iter().map(|&(z, len, sh)| (at + sh, z, len)));
            slots[slot].terms.extend(f.terms.iter().map(|&(z, coef)| (z, coef << at)));
            used[slot] += f.width;
            let lane = Lane { slot, shift: at as u32, mask: if f.width == 64 { u64::MAX } else { (1 << f.width) - 1 } };
            if side == 1 {
                b[j] = lane;
            } else {
                c.push((j, lane));
            }
        }
        c.sort_by_key(|&(j, _)| j);
        F128Rows { guards, slots, b, c }
    }

    fn rows(&self) -> usize {
        self.guards.len()
    }

    /// The z columns `chunk` reads.
    fn columns(&self) -> Vec<usize> {
        let segs = self.slots.iter().flat_map(|s| s.segments.iter().flat_map(|&(_, src, len)| src..src + len));
        let terms = self.slots.iter().flat_map(|s| s.terms.iter().map(|&(y, _)| y));
        self.guards.iter().flatten().copied().chain(segs).chain(terms).collect()
    }

    /// Slot words of a chunk (words[s][t] at cycle t) and its guard bits (bit j of g[t] = guard j).
    fn chunk(&self, cw: &[u64], words: &mut [[u64; 64]], g: &mut [u64; 64]) {
        for (slot, m) in self.slots.iter().zip(words.iter_mut()) {
            *m = [0; 64];
            for &(dst, src, len) in &slot.segments {
                for (x, &v) in m[dst..dst + len].iter_mut().zip(&cw[src..src + len]) {
                    *x ^= v;
                }
            }
            for &(y, mask) in &slot.terms {
                let v = cw[y];
                for (k, x) in m.iter_mut().enumerate() {
                    *x ^= v & ((mask >> k) & 1).wrapping_neg();
                }
            }
            transpose64(m);
        }
        *g = [0; 64];
        for (o, gr) in g.iter_mut().zip(&self.guards) {
            *o = gr.iter().fold(0, |a, &y| a ^ cw[y]);
        }
        transpose64(g);
    }
}

/// Sums of eq(tau_u, u) B_j(u) per guard pattern (a small open-addressing map), as unreduced
/// word products (two carry-less multiplications each instead of three; reduced once per task).
struct Buckets {
    rows: usize,
    keys: Vec<u64>,
    slots: Vec<usize>,
    patterns: Vec<u64>,
    acc: Vec<WordAcc>,
}

impl Buckets {
    const EMPTY: u64 = u64::MAX;

    fn new(rows: usize) -> Self {
        Buckets { rows, keys: vec![Self::EMPTY; 64], slots: vec![0; 64], patterns: Vec::new(), acc: Vec::new() }
    }

    #[inline]
    fn get(&mut self, p: u64) -> &mut [WordAcc] {
        let mask = self.keys.len() - 1;
        let mut i = (p.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & mask;
        let s = loop {
            if self.keys[i] == p {
                break self.slots[i];
            }
            if self.keys[i] == Self::EMPTY {
                self.keys[i] = p;
                self.slots[i] = self.patterns.len();
                self.patterns.push(p);
                self.acc.resize(self.acc.len() + self.rows, WordAcc::default());
                if 2 * self.patterns.len() > self.keys.len() {
                    self.grow();
                }
                return self.get(p);
            }
            i = (i + 1) & mask;
        };
        &mut self.acc[s * self.rows..(s + 1) * self.rows]
    }

    fn grow(&mut self) {
        let size = 2 * self.keys.len();
        self.keys = vec![Self::EMPTY; size];
        self.slots = vec![0; size];
        for (s, &p) in self.patterns.iter().enumerate() {
            let mut i = (p.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & (size - 1);
            while self.keys[i] != Self::EMPTY {
                i = (i + 1) & (size - 1);
            }
            self.keys[i] = p;
            self.slots[i] = s;
        }
    }
}

/// One pass: M[i][j] = sum_u eq(tau_u, u) A_i(u) B_j(u) and L[j] = sum_u eq(tau_u, u) C_j(u).
/// Cycles are grouped by guard pattern, so a cycle costs one product per B row. Padding-aware:
/// the tasks within the tail chunks (`Planes::tail_chunks`) hold the tail's row only, which adds
/// its products times the tasks' eq mass.
pub(super) fn f128_moments(rows: &F128Rows, planes: &Planes, tau_u: &[K], tail: &Range<usize>) -> (Vec<Vec<K>>, Vec<K>) {
    let (r, n) = (rows.rows(), tau_u.len());
    let task = n.min(TASK_BITS);
    let lo = eq_table(&tau_u[..task]);
    let hi = eq_table_par(&tau_u[task..]);
    let chunks = 1usize << (task - 6);
    let plan = planes.plan(&rows.columns());
    let hole = hole_blocks(hi.len(), chunks, tail);
    let (mut m, mut l) = hi
        .par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        .map(|(h, &eh)| {
            let mut buckets = Buckets::new(r);
            let mut lacc = vec![WordAcc::default(); r];
            let (mut words, mut g) = (vec![[0u64; 64]; rows.slots.len()], [0u64; 64]);
            let mut buf = planes.buf();
            for c in 0..chunks {
                rows.chunk(planes.chunk_plan(h * chunks + c, plan.as_ref(), &mut buf), &mut words, &mut g);
                for t in 0..64 {
                    let e = lo[(c << 6) | t];
                    // Zero words (rows idle at this cycle) add nothing, and a cycle with no guard
                    // set adds to no row of M (M[i][j] needs guard i).
                    if g[t] != 0 {
                        for (acc, lane) in buckets.get(g[t]).iter_mut().zip(&rows.b) {
                            let w = lane.get(&words, t);
                            if w != 0 {
                                acc.fmadd_word(e, w);
                            }
                        }
                    }
                    for &(j, lane) in &rows.c {
                        let w = lane.get(&words, t);
                        if w != 0 {
                            lacc[j].fmadd_word(e, w);
                        }
                    }
                }
            }
            let mut m = vec![zero(); r * r];
            for (s, &p) in buckets.patterns.iter().enumerate() {
                let v: Vec<K> = buckets.acc[s * r..(s + 1) * r].iter().map(|&a| eh * a.reduce()).collect();
                for i in (0..r).filter(|&i| (p >> i) & 1 == 1) {
                    for (x, &y) in m[i * r..(i + 1) * r].iter_mut().zip(&v) {
                        *x += y;
                    }
                }
            }
            (m, lacc.iter().map(|&a| eh * a.reduce()).collect::<Vec<K>>())
        })
        .reduce(
            || (vec![zero(); r * r], vec![zero(); r]),
            |(mut m, mut l), (m2, l2)| {
                for (x, y) in m.iter_mut().zip(m2) {
                    *x += y;
                }
                for (x, y) in l.iter_mut().zip(l2) {
                    *x += y;
                }
                (m, l)
            },
        );
    if !hole.is_empty() {
        let mass = hole_mass(&hi, hole);
        let (mut words, mut g) = (vec![[0u64; 64]; rows.slots.len()], [0u64; 64]);
        rows.chunk(planes.chunk_plan(tail.end - 1, plan.as_ref(), &mut planes.buf()), &mut words, &mut g);
        let word = |lane: &Lane| K::from_raw(lane.get(&words, 0) as u128);
        for i in (0..r).filter(|&i| (g[0] >> i) & 1 == 1) {
            for (x, lane) in m[i * r..(i + 1) * r].iter_mut().zip(&rows.b) {
                *x += mass * word(lane);
            }
        }
        for &(j, lane) in &rows.c {
            l[j] += mass * word(&lane);
        }
    }
    ((0..r).map(|i| m[i * r..(i + 1) * r].to_vec()).collect(), l)
}

/// Row-phase message (q0, q_inf) for the F2^128 relation from the moments, at round k (1-based)
/// with prefix challenges `r` (len k-1).
pub(super) fn f128_round_msg(m: &[Vec<K>], l: &[K], tau: &[K], r: &[K], k: usize) -> (K, K) {
    let rows = m.len();
    let g = 1usize << (k - 1);
    let e = eq_table(r);
    let eq_rest = eq_table(&tau[k..]);
    let get_m = |i: usize, j: usize| if i < rows && j < rows { m[i][j] } else { zero() };
    let get_l = |j: usize| if j < rows { l[j] } else { zero() };
    let (mut q0, mut qi) = (zero(), zero());
    for (bp, &w) in eq_rest.iter().enumerate() {
        let idx = |c: usize, x: usize| c + g * (x + 2 * bp);
        for c in 0..g {
            for c2 in 0..g {
                let coeff = w * e[c] * e[c2];
                let (i0, i1, j0, j1) = (idx(c, 0), idx(c, 1), idx(c2, 0), idx(c2, 1));
                q0 += coeff * get_m(i0, j0);
                qi += coeff * (get_m(i0, j0) + get_m(i0, j1) + get_m(i1, j0) + get_m(i1, j1));
            }
            q0 += w * e[c] * get_l(idx(c, 0));
        }
    }
    (q0, qi)
}

/// Per-cycle (A, B, C) of the F2^128 relation bound at r_128, and in the same pass the first
/// cycle round's (q(0), q(inf)) of sum_u eq(tau, u)(A B + C)(u), with `rest` the eq point above
/// the first cycle variable (what `F128Cycle::message` computes from the tables). Padding-aware:
/// the e_hi blocks within the tail chunks (`Planes::tail_chunks`) are neither read nor stored;
/// their cycles are the tail's row, whose pairs add (A B + C)(tail) times their eq mass to q(0)
/// and nothing to q(inf).
pub(super) fn f128_bound(rows: &F128Rows, planes: &Planes, r_128: &[K], rest: &[K], tail_chunks: &Range<usize>) -> (F128Cycle, (K, K)) {
    let r = rows.rows();
    let e = eq_table(r_128);
    let guard_tabs = ByteTables::new(&e[..r]);
    let t = planes.words * 64;
    assert!(rest.len() >= 5 && t == 2 << rest.len());
    // Pair j = 32 w + k of chunk w: eq(rest, j) = e_lo[j mod 2^split] e_hi[j >> split], and with
    // split >= 5 the 32 pairs of a chunk share e_hi.
    let split = (rest.len() / 2).max(5);
    let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
    let mask = e_lo.len() - 1;
    // Chunks per e_hi block, and the blocks skipped.
    let per_block = 1usize << (split - 5);
    let hole = hole_blocks(e_hi.len(), per_block, tail_chunks);
    let (mut a, mut b, mut c) = (crate::pool::take(t), crate::pool::take(t), crate::pool::take(t));
    let plan = planes.plan(&rows.columns());
    // (A, B, C) of the 64 cycles of chunk w.
    let values = |w: usize, words: &mut [[u64; 64]], buf: &mut crate::witness::ChunkBuf, ac: &mut [K], bc: &mut [K], cc: &mut [K]| {
        let mut g = [0u64; 64];
        rows.chunk(planes.chunk_plan(w, plan.as_ref(), buf), words, &mut g);
        let words: &[[u64; 64]] = words;
        for t in 0..64 {
            ac[t] = guard_tabs.sum_bits(&[g[t]]);
            // Unreduced word products, one reduction per side; zero words add nothing.
            let (mut ab, mut acx) = (WordAcc::default(), WordAcc::default());
            for (&ej, lane) in e.iter().zip(&rows.b) {
                let w = lane.get(words, t);
                if w != 0 {
                    ab.fmadd_word(ej, w);
                }
            }
            for &(j, lane) in &rows.c {
                let w = lane.get(words, t);
                if w != 0 {
                    acx.fmadd_word(e[j], w);
                }
            }
            bc[t] = ab.reduce();
            cc[t] = acx.reduce();
        }
    };
    let mut msg = a
        .par_chunks_mut(64)
        .zip(b.par_chunks_mut(64))
        .zip(c.par_chunks_mut(64))
        .enumerate()
        .filter(|(w, _)| !hole.contains(&(w / per_block)))
        .map_init(
            || (vec![[0u64; 64]; rows.slots.len()], planes.buf()),
            |(words, buf), (w, ((ac, bc), cc))| {
                values(w, words, buf, ac, bc, cc);
                // The chunk's eq-weighted pair sums stay unreduced (one reduction each).
                #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                let (s0, si) = {
                    let (mut s0, mut si) = (Wide::zero(), Wide::zero());
                    for k in 0..32 {
                        let el = Mul::new(e_lo[(32 * w + k) & mask]);
                        let (a0, a1, b0, b1) = (V::at(ac, 2 * k), V::at(ac, 2 * k + 1), V::at(bc, 2 * k), V::at(bc, 2 * k + 1));
                        s0.madd(&el, mul(a0, b0).add(V::at(cc, 2 * k)));
                        si.madd(&el, mul(a0.add(a1), b0.add(b1)));
                    }
                    (s0, si)
                };
                #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                let (s0, si) = cycle_pair_sums(ac, bc, cc, &e_lo[(32 * w) & mask..][..32]);
                let eh = e_hi[(32 * w) >> split];
                (eh * s0.get(), eh * si.get())
            },
        )
        .reduce(|| (zero(), zero()), |x, y| (x.0 + y.0, x.1 + y.1));
    let mut tail = [zero(); 3];
    if !hole.is_empty() {
        let (mut ac, mut bc, mut cc) = ([zero(); 64], [zero(); 64], [zero(); 64]);
        values(tail_chunks.end - 1, &mut vec![[0u64; 64]; rows.slots.len()], &mut planes.buf(), &mut ac, &mut bc, &mut cc);
        tail = [ac[0], bc[0], cc[0]];
        msg.0 += hole_mass(&e_hi, hole.clone()) * (tail[0] * tail[1] + tail[2]);
    }
    let per = 64 * per_block;
    (F128Cycle { t: [a, b, c], spare: Default::default(), hole: Hole::new(per * hole.start..per * hole.end), tail }, msg)
}

/// sum_k e[k] (A B + C)(2k) and sum_k e[k] ((A(2k) + A(2k+1)) (B(2k) + B(2k+1))) over the 32 cycle
/// pairs of a chunk (unreduced), four pairs per ZMM product.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
fn cycle_pair_sums(a: &[K], b: &[K], c: &[K], e: &[K]) -> (Wide, Wide) {
    use crate::simd::{mul4, Mul4, Wide4, V4};
    assert!(a.len() >= 64 && b.len() >= 64 && c.len() >= 64 && e.len() >= 32);
    let at = |t: &[K], i: usize| -> (V4, V4) {
        // SAFETY: i + 8 <= 64 <= t.len(); K is a 16-byte u128 wrapper.
        let (x, y) = unsafe { (V4::load(t.as_ptr().add(i) as *const u128), V4::load(t.as_ptr().add(i + 4) as *const u128)) };
        (V4::evens(x, y), V4::odds(x, y))
    };
    let (mut s0, mut si) = (Wide4::zero(), Wide4::zero());
    for k in (0..32).step_by(4) {
        // SAFETY: k + 4 <= 32 <= e.len().
        let el = Mul4::of(unsafe { V4::load(e.as_ptr().add(k) as *const u128) });
        let ((a0, a1), (b0, b1), (c0, _)) = (at(a, 2 * k), at(b, 2 * k), at(c, 2 * k));
        s0.madd(&el, mul4(a0, b0).add(c0));
        si.madd(&el, mul4(a0.add(a1), b0.add(b1)));
    }
    (s0.sum(), si.sum())
}

// ---------------------------------------------------------------------------------------------
// The F2^128 part of the cycle phase over its bound per-cycle tables: sum_u eq(tau_u, u)(A B + C)(u).
// ---------------------------------------------------------------------------------------------

/// Folds alternate between `t` = (A, B, C) and `spare`. Padding-aware: the entries `hole` are the
/// constant tail's (A, B, C) `tail` and are not stored; a pass stores the tail where it reads
/// ([`F128Cycle::shrink_hole`]), and a fold of two tail entries is the tail again.
pub(super) struct F128Cycle {
    t: [Vec<K>; 3],
    spare: [Vec<K>; 3],
    hole: Hole,
    tail: [K; 3],
}

impl F128Cycle {
    pub(super) fn recycle(self) {
        self.t.into_iter().chain(self.spare).for_each(crate::pool::give);
    }

    /// Store the tail in the hole's entries outside `keep`, which a pass is about to read; the hole
    /// becomes its part inside `keep`.
    fn shrink_hole(&mut self, keep: Range<usize>) {
        let fill = self.hole.keep(keep);
        self.store_tail(fill);
    }

    /// Store the tail in the entries `ranges` (leaving the hole).
    fn store_tail(&mut self, ranges: [Range<usize>; 2]) {
        for (t, &v) in self.t.iter_mut().zip(&self.tail) {
            for r in ranges.clone() {
                t[r].fill(v);
            }
        }
    }

    /// The blocks of 2m entries (one e_hi weight each) a fold pass skips (inside the hole), with
    /// the tail stored in the hole's other entries.
    fn skip_blocks(&mut self, m: usize) -> Range<usize> {
        let (hb, fill) = self.hole.skip_blocks(self.t[0].len() / (2 * m), 2 * m);
        self.store_tail(fill);
        hb
    }

    /// The skipped blocks' share of a message: (A B + C)(tail) times their eq mass to q(0),
    /// nothing to q(inf) (the two entries of a pair are equal).
    fn tail_message(&self, e_hi: &[K], hb: &Range<usize>) -> K {
        let [a, b, c] = self.tail;
        hole_mass(e_hi, hb.clone()) * (a * b + c)
    }

    /// Bind the low variable to r and return the next variable's message, eq weights over `rest`.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    pub(super) fn fold_message(&mut self, r: K, rest: &[K]) -> (K, K) {
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        let m = 2 * e_lo.len();
        let h = self.t[0].len() / 2;
        for s in self.spare.iter_mut() {
            crate::pool::fit(s, h);
        }
        let hb = self.skip_blocks(m);
        let rm = Mul::new(r);
        let [a, b, c] = &self.t;
        let [na, nb, nc] = &mut self.spare;
        let parts = (na.par_chunks_mut(m).zip(nb.par_chunks_mut(m)).zip(nc.par_chunks_mut(m)))
            .zip(a.par_chunks(2 * m).zip(b.par_chunks(2 * m)).zip(c.par_chunks(2 * m)))
            .zip(e_hi.par_iter())
            .enumerate()
            .filter(|(blk, _)| !hb.contains(blk))
            .map(|(_, ((((na, nb), nc), ((a, b), c)), &eh))| {
                let (mut s0, mut si) = (Wide::zero(), Wide::zero());
                for (j, &el) in e_lo.iter().enumerate() {
                    let (a0, a1) = (rm.fold_at(a, 4 * j), rm.fold_at(a, 4 * j + 2));
                    let (b0, b1) = (rm.fold_at(b, 4 * j), rm.fold_at(b, 4 * j + 2));
                    let (c0, c1) = (rm.fold_at(c, 4 * j), rm.fold_at(c, 4 * j + 2));
                    for (t, x0, x1) in [(&mut *na, a0, a1), (&mut *nb, b0, b1), (&mut *nc, c0, c1)] {
                        x0.put(t, 2 * j);
                        x1.put(t, 2 * j + 1);
                    }
                    let w = Mul::new(el);
                    s0.madd(&w, mul(a0, b0).add(c0));
                    si.madd(&w, mul(a0.add(a1), b0.add(b1)));
                }
                (eh, s0.get(), si.get())
            });
        let msg = super::kernels::sum_weighted(parts);
        std::mem::swap(&mut self.t, &mut self.spare);
        self.hole = Hole::new(m * hb.start..m * hb.end);
        (msg.0 + self.tail_message(&e_hi, &hb), msg.1)
    }

    /// `fold_message` with four pairs per ZMM product; large tables are written with
    /// non-temporal stores (the next round reads them from memory anyway). The fold runs in
    /// place: the bound entries go to the first half of each table, in dependency waves
    /// (`kernels::sum_weighted_waves`), so no second set of tables is allocated.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    pub(super) fn fold_message(&mut self, r: K, rest: &[K]) -> (K, K) {
        use crate::simd::{mul4, Mul4, Wide4, V, V4};
        use super::kernels::{sum_weighted_waves, InPlace};
        let split = rest.len() / 2;
        let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table_par(&rest[split..]));
        let m = 2 * e_lo.len();
        let len = self.t[0].len();
        let h = len / 2;
        assert!(self.t.iter().all(|t| t.len() == len) && len == 2 * m * e_hi.len());
        let nt = crate::sumcheck::streams(h);
        let rm = Mul::new(r);
        let rm4 = Mul4::splat(&rm);
        let n4 = e_lo.len() & !3;
        let hb = self.skip_blocks(m);
        let [a, b, c] = self.t.each_mut().map(|t| InPlace(t.as_mut_ptr() as *mut u128));
        let msg = sum_weighted_waves(e_hi.len(), |blk| {
            if hb.contains(&blk) {
                // Inside the hole: nothing to read or store (its share is `tail_message`).
                return (zero(), zero(), zero());
            }
            let (a, b, c) = (a, b, c);
            // Block blk reads entries 2m blk .. 2m (blk + 1) of each table and writes m blk ..
            // m (blk + 1): pairs j .. j + 4 write outputs 2j .. 2j + 8 from inputs 4j .. 4j + 16
            // (relative to the block), whose even and odd entries are the pairs' (x0, x1).
            let fold8 = |t: InPlace, j: usize| -> (V4, V4) {
                // SAFETY: 4j + 16 <= 2m and 2j + 8 <= m within the block (the table holds 2m
                // e_hi.len() entries, asserted); the loads precede the stores, which land where
                // this block's earlier pairs or block blk/2 (an earlier wave) read.
                unsafe {
                    let (p, q) = (t.0.add(2 * m * blk + 4 * j) as *const u128, t.0.add(m * blk + 2 * j));
                    let y1 = rm4.fold(V4::evens(V4::load(p), V4::load(p.add(4))), V4::odds(V4::load(p), V4::load(p.add(4))));
                    let y2 = rm4.fold(V4::evens(V4::load(p.add(8)), V4::load(p.add(12))), V4::odds(V4::load(p.add(8)), V4::load(p.add(12))));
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
            // The scalar tail: pair j's two outputs 2j, 2j + 1 from inputs 4j .. 4j + 4.
            let fold2 = |t: InPlace, j: usize| -> (V, V) {
                // SAFETY: as for fold8, with 4j + 4 <= 2m and 2j + 2 <= m.
                unsafe {
                    let (p, q) = (t.0.add(2 * m * blk + 4 * j) as *const u128, t.0.add(m * blk + 2 * j));
                    let (x0, x1) = (rm.fold(V::load(p), V::load(p.add(1))), rm.fold(V::load(p.add(2)), V::load(p.add(3))));
                    x0.store(q);
                    x1.store(q.add(1));
                    (x0, x1)
                }
            };
            let (mut w0, mut wi) = (Wide4::zero(), Wide4::zero());
            for j in (0..n4).step_by(4) {
                let ((a0, a1), (b0, b1), (c0, _)) = (fold8(a, j), fold8(b, j), fold8(c, j));
                // SAFETY: j + 4 <= e_lo.len().
                let el = Mul4::of(unsafe { V4::load(e_lo.as_ptr().add(j) as *const u128) });
                w0.madd(&el, mul4(a0, b0).add(c0));
                wi.madd(&el, mul4(a0.add(a1), b0.add(b1)));
            }
            let (mut s0, mut si) = (w0.sum(), wi.sum());
            for (j, &el) in e_lo.iter().enumerate().skip(n4) {
                let ((a0, a1), (b0, b1), (c0, _)) = (fold2(a, j), fold2(b, j), fold2(c, j));
                let w = Mul::new(el);
                s0.madd(&w, mul(a0, b0).add(c0));
                si.madd(&w, mul(a0.add(a1), b0.add(b1)));
            }
            if nt {
                crate::simd::stream_fence();
            }
            (e_hi[blk], s0.get(), si.get())
        });
        for t in self.t.iter_mut() {
            t.truncate(h);
        }
        self.hole = Hole::new(m * hb.start..m * hb.end);
        (msg.0 + self.tail_message(&e_hi, &hb), msg.1)
    }

    pub(super) fn fold(&mut self, r: K) {
        self.shrink_hole(0..0);
        for t in self.t.iter_mut() {
            fold_in_place(t, r);
        }
    }

    /// Move the tables into storage of their length and give the larger storage (and the spares)
    /// back to the pool.
    pub(super) fn compact(&mut self) {
        for t in self.t.iter_mut() {
            if t.capacity() > 2 * t.len() {
                let live = t.to_vec();
                crate::pool::give(std::mem::replace(t, live));
            }
        }
        self.spare.iter_mut().for_each(|s| crate::pool::give(std::mem::take(s)));
    }

    /// (A, B, C) once every variable is bound.
    pub(super) fn values(&self) -> [K; 3] {
        [self.t[0][0], self.t[1][0], self.t[2][0]]
    }
}
