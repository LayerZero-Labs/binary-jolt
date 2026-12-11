//! Cycle-variable sumcheck of the multiplication router.

use super::{coverage_point, has_pairs, parse_claim, router_claim, source_blocks, RouterTables, G_T};
use crate::zkvm::circuit::Circuit;
use crate::field::eq::{eq_eval, eq_table, ByteTables};
use crate::protocol::*;
use crate::subprotocols::tree::RootWeight;
use crate::zkvm::witness::{transpose64, Planes};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// The pair table's part of the t phase's final value (prover, bitz.md M16): Σ_j E′(j)·eq(r_t, τ′(j)) with the pair
/// table's row weight E′.
pub(super) fn pair_part(weight: &RootWeight, r_t: &[K], ptau: &[u32]) -> K {
    let et = SplitEq::new(r_t);
    let ws: Vec<SplitEq> = weight.terms.iter().map(|(r, _)| SplitEq::new(r)).collect();
    ptau.par_iter()
        .enumerate()
        .with_min_len(1 << 12)
        .map(|(j, &t)| ws.iter().zip(&weight.terms).fold(weight.constant, |a, (e, (_, c))| a + *c * e.at(j)) * et.at(t as usize))
        .reduce(zero, |a, b| a + b)
}

/// eq(r, x) for x < 2^len(r) as lo[x mod 2^s] · hi[x >> s] (s = len(r) / 2): the factors of an
/// `eq_table_par` entry, without its 2^len(r) table.
struct SplitEq {
    lo: Vec<K>,
    hi: Vec<K>,
    s: usize,
}

impl SplitEq {
    fn new(r: &[K]) -> Self {
        let s = r.len() / 2;
        SplitEq { lo: eq_table(&r[..s]), hi: eq_table(&r[s..]), s }
    }

    #[inline(always)]
    fn at(&self, x: usize) -> K {
        self.lo[x & ((1 << self.s) - 1)] * self.hi[x >> self.s]
    }
}

/// The row weight of one t-phase pair: H(t) = Σ_j weight(j)·[τ(j) = t]. A routed row point r has
/// weight eq(r, j); the coverage pair (M8, folded into the Router) has weight 1, so its H is
/// mcov(t) = Σ_j [τ(j) = t] (a parity in characteristic 2).
enum RowWeight {
    Eq(SplitEq),
    One,
}

impl RowWeight {
    #[inline(always)]
    fn at(&self, j: usize) -> K {
        match self {
            RowWeight::Eq(e) => e.at(j),
            RowWeight::One => one(),
        }
    }
}

/// The coverage pair's U with its first k = ρ.len() variables bound to ρ:
/// γ_c·eq(r_u[..k], ρ)·eq(r_u[k..], t), as a split eq with the scalar folded into its high factor.
fn cov_eq(gamma_c: K, r_u: &[K], rho: &[K]) -> SplitEq {
    let k = rho.len();
    let scale = gamma_c * eq_eval(&r_u[..k], rho);
    let mut e = SplitEq::new(&r_u[k..]);
    e.hi.iter_mut().for_each(|h| *h *= scale);
    e
}

/// The coverage pair of the fused t phase after round k = ρ.len() ≥ 1, without tables: H_c^(k)(t')
/// = Σ_{j: τ(j) >> k = t'} eq(ρ, τ(j) mod 2^k) comes from the rows, U_c^(k) from its split eq.
struct CovRound {
    eq_k: Vec<K>,
    u: SplitEq,
    k: usize,
}

impl CovRound {
    fn new(gamma_c: K, r_u: &[K], rho: &[K]) -> Self {
        CovRound { eq_k: eq_table(rho), u: cov_eq(gamma_c, r_u, rho), k: rho.len() }
    }

    /// H_c^(k) at 64-cycle block w's 64 >> k positions, from the block's rows in every table
    /// (`rows[i]` the block's positions in `views[i]`).
    #[inline]
    fn h(&self, views: &[RowView], rows: &[(usize, usize)], out: &mut [K]) {
        let mask = (1usize << self.k) - 1;
        out.fill(zero());
        for (v, &(j0, j1)) in views.iter().zip(rows) {
            for &t in &v.tau[j0..j1] {
                let t = t as usize & 63;
                out[t >> self.k] += self.eq_k[t & mask];
            }
        }
    }

    /// Block w's part of the next round's message (k ≤ 5: its pairs lie inside the block).
    fn msg(&self, views: &[RowView], rows: &[(usize, usize)], w: usize) -> (K, K) {
        let (mut x0, mut x2) = (zero(), zero());
        if rows.iter().all(|r| r.0 == r.1) {
            return (x0, x2);
        }
        let seg = 64 >> self.k;
        let mut h = [zero(); 32];
        self.h(views, rows, &mut h[..seg]);
        for i in 0..seg / 2 {
            let (u0, u1) = (self.u.at(seg * w + 2 * i), self.u.at(seg * w + 2 * i + 1));
            x0 += h[2 * i] * u0;
            x2 += (h[2 * i] + h[2 * i + 1]) * (u0 + u1);
        }
        (x0, x2)
    }
}

/// Points per group of the U tables: one row of a byte table holds a group's 4 sums (64 bytes).
const UG: usize = 4;

/// Byte subset-sum tables of one group of up to UG points: row (s, q, v) holds, for every point
/// of the group, Σ_{bit k of v} w_p(lane s, bit 8q + k) (zero for absent points).
struct UTables {
    rows: Vec<[u128; UG]>,
}

impl UTables {
    fn new(lane_w: &[&[Vec<K>]]) -> Self {
        let lanes = lane_w[0].len();
        let mut rows = vec![[0u128; UG]; lanes * 8 * 256];
        for s in 0..lanes {
            for q in 0..8 {
                let t = &mut rows[(s * 8 + q) * 256..(s * 8 + q + 1) * 256];
                for k in 0..8 {
                    let step = 1usize << k;
                    for v in 0..step {
                        for (p, w) in lane_w.iter().enumerate() {
                            t[v + step][p] = t[v][p] ^ w[s][8 * q + k].to_raw();
                        }
                    }
                }
            }
        }
        UTables { rows }
    }

    /// The group's sums for word `w` of lane s.
    #[inline(always)]
    fn add(&self, acc: &mut [u128; UG], s: usize, w: u64) {
        let base = s * 8 * 256;
        for q in 0..8 {
            let row = &self.rows[base + q * 256 + ((w >> (8 * q)) & 0xff) as usize];
            for (a, x) in acc.iter_mut().zip(row) {
                *a ^= x;
            }
        }
    }
}

/// U_r(t) = Σ_s Σ_f w_r(s, f) S_{s,f}(t) for every point r (weights over the source columns,
/// lanes `blocks` padded to 64 bits): per 64-cycle chunk the lanes are transposed and each
/// cycle's sums are byte-table lookups, UG points per table row. Every entry is written once
/// (no zero pass).
fn u_tables(planes: &Planes, blocks: &[(usize, usize)], weights: &[Vec<K>], t_len: usize) -> Vec<Vec<K>> {
    let gen = UGen::new(planes, blocks, weights);
    let mut u: Vec<Vec<K>> = weights.iter().map(|_| crate::runtime::pool::storage::<K>(t_len)).collect();
    let outs: Vec<Out> = u.iter_mut().map(|v| Out(v.spare_capacity_mut()[..t_len].as_mut_ptr() as *mut K)).collect();
    (0..t_len / 64).into_par_iter().for_each(|w| {
        gen.chunk(w, |p, t, x| {
            // SAFETY: entry 64 w + t < t_len of table p, written by this chunk only.
            unsafe { outs[p].0.add(64 * w + t).write(x) };
        });
    });
    for v in u.iter_mut() {
        // SAFETY: the pass above wrote all t_len entries (t_len is a multiple of 64).
        unsafe { v.set_len(t_len) };
    }
    u
}

/// A table's storage, written by disjoint parts in parallel tasks.
#[derive(Clone, Copy)]
struct Out(*mut K);
// SAFETY: every user writes disjoint entries from its tasks (see each use).
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The pointer (a method, so closures capture the Sync wrapper, not its field).
    #[inline(always)]
    fn ptr(self) -> *mut K {
        self.0
    }
}

/// Store x at p, bypassing the caches on x86-64: for tables far larger than the last-level cache,
/// whose lines a regular store would first read. The store is weakly ordered: the writing task
/// calls [`stream_fence`] before its data is read elsewhere.
///
/// # Safety
/// `p` is valid for a 16-byte write and 16-byte aligned (as every `K` in a table).
#[inline(always)]
unsafe fn stream(p: *mut K, x: K) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_stream_si128};
        _mm_stream_si128(p as *mut __m128i, std::mem::transmute::<u128, __m128i>(x.to_raw()));
    }
    #[cfg(not(target_arch = "x86_64"))]
    p.write(x);
}

/// Order this thread's [`stream`] stores before its later stores (the end of a parallel task).
#[inline(always)]
fn stream_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is baseline on x86-64.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
}

/// Tables at least this long (entries) are written with [`stream`] stores.
const STREAM_MIN: usize = 1 << 20;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
use super::fold_x86::fold_pair_chunk;

/// The fold kernel of the dense product rounds on every other target (NEON with PMULL on AArch64,
/// through `crate::field::simd`; the AVX-512 one is `fold_x86::fold_pair_chunk`): with a' the fold
/// of a at r (a'(j) = a(2j) + r (a(2j) + a(2j+1))) and b' alike, write a'(0..cnt) to oa and
/// b'(0..cnt) to ob, and return (Σ_j a'(2j) b'(2j), Σ_j (a'(2j) + a'(2j+1))(b'(2j) + b'(2j+1)))
/// over the cnt / 2 new pairs (cnt even). The fold multiplier's lane swap is computed once and each
/// sum adds unreduced products (one reduction per sum); the values are those of `K` arithmetic.
/// With `nt` the outputs are [`stream`] stores (the caller fences).
///
/// # Safety
/// oa, ob are valid for cnt writes (16-byte aligned) and do not overlap a or b; a, b hold 2 cnt
/// elements.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
#[inline]
unsafe fn fold_pair_chunk(a: &[K], b: &[K], oa: *mut K, ob: *mut K, cnt: usize, r: K, nt: bool) -> (K, K) {
    use crate::field::simd::{Mul, Wide, V};
    assert!(cnt.is_multiple_of(2) && a.len() >= 2 * cnt && b.len() >= 2 * cnt);
    let m = Mul::new(r);
    let (pa, pb) = (a.as_ptr() as *const u128, b.as_ptr() as *const u128);
    let put = |p: *mut K, x: V| {
        if nt {
            stream(p, x.get());
        } else {
            x.store(p as *mut u128);
        }
    };
    // Two accumulator pairs (even and odd steps) keep two independent product chains in flight.
    let (mut q0, mut q2, mut r0, mut r2) = (Wide::zero(), Wide::zero(), Wide::zero(), Wide::zero());
    let step = |j: usize, q0: &mut Wide, q2: &mut Wide| {
        let i = 2 * j;
        let a0 = m.fold(V::load(pa.add(i)), V::load(pa.add(i + 1)));
        let a1 = m.fold(V::load(pa.add(i + 2)), V::load(pa.add(i + 3)));
        let b0 = m.fold(V::load(pb.add(i)), V::load(pb.add(i + 1)));
        let b1 = m.fold(V::load(pb.add(i + 2)), V::load(pb.add(i + 3)));
        put(oa.add(j), a0);
        put(oa.add(j + 1), a1);
        put(ob.add(j), b0);
        put(ob.add(j + 1), b1);
        q0.madd2(a0, b0);
        q2.madd2(a0.add(a1), b0.add(b1));
    };
    let mut j = 0;
    while j + 4 <= cnt {
        step(j, &mut q0, &mut q2);
        step(j + 2, &mut r0, &mut r2);
        j += 4;
    }
    if j < cnt {
        step(j, &mut q0, &mut q2);
    }
    q0.merge(r0);
    q2.merge(r2);
    (q0.get(), q2.get())
}

/// The U_r values of a 64-cycle chunk (see [`u_tables`]).
struct UGen<'a> {
    planes: &'a Planes,
    /// (stored slot, width) of each source block.
    blocks: Vec<(usize, usize)>,
    groups: Vec<std::ops::Range<usize>>,
    tabs: Vec<UTables>,
}

impl<'a> UGen<'a> {
    fn new(planes: &'a Planes, blocks: &'a [(usize, usize)], weights: &[Vec<K>]) -> Self {
        let lane_w: Vec<Vec<Vec<K>>> = weights
            .iter()
            .map(|w| {
                let mut at = 0;
                blocks
                    .iter()
                    .map(|&(_, wd)| {
                        let mut v = vec![zero(); 64];
                        v[..wd].copy_from_slice(&w[at..at + wd]);
                        at += wd;
                        v
                    })
                    .collect()
            })
            .collect();
        let groups: Vec<std::ops::Range<usize>> = (0..weights.len().div_ceil(UG)).map(|g| g * UG..((g + 1) * UG).min(weights.len())).collect();
        let tabs = groups.iter().map(|g| UTables::new(&lane_w[g.clone()].iter().map(|w| &w[..]).collect::<Vec<_>>())).collect();
        // Stored slots of the blocks (compact CPU planes keep every source block).
        let blocks = blocks.iter().map(|&(b, w)| (planes.stored_range(b, w), w)).collect();
        UGen { planes, blocks, groups, tabs }
    }

    /// Evaluate each U on the six low coordinates directly from bit planes.
    /// A column's 64-bit mask selects equality weights shared by every routed point.
    fn folded_chunk(&self, w: usize, eq: &ByteTables, weights: &[Vec<K>], sums: &mut [crate::field::simd::Wide]) {
        sums.fill(crate::field::simd::Wide::zero());
        let chunk = self.planes.stored_chunk(w);
        let mut offset = 0;
        for &(start, width) in &self.blocks {
            for (i, &mask) in chunk[start..start + width].iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                let mass = crate::field::simd::Mul::new(eq.sum_bits(&[mask]));
                for (sum, row) in sums.iter_mut().zip(weights) {
                    let weight = row[offset + i];
                    if weight != zero() {
                        sum.madd(&mass, crate::field::simd::V::of(weight));
                    }
                }
            }
            offset += width;
        }
    }

    /// f(p, t, U_p(64 w + t)) for every point p and t < 64.
    #[inline]
    fn chunk(&self, w: usize, mut f: impl FnMut(usize, usize, K)) {
        let cw = self.planes.stored_chunk(w);
        let mut lanes = [[0u64; 64]; 5];
        for (lane, &(base, wd)) in lanes.iter_mut().zip(&self.blocks) {
            lane[..wd].copy_from_slice(&cw[base..base + wd]);
            transpose64(lane);
        }
        for t in 0..64 {
            for (g, tb) in self.groups.iter().zip(&self.tabs) {
                let mut acc = [0u128; UG];
                for (s, lane) in lanes.iter().enumerate() {
                    if lane[t] != 0 {
                        tb.add(&mut acc, s, lane[t]);
                    }
                }
                for (k, p) in g.clone().enumerate() {
                    f(p, t, K::from_raw(acc[k]));
                }
            }
        }
    }
}

/// The rows j0 .. j1 with τ(j) in t0 .. t0 + len, for a non-decreasing τ.
#[inline]
fn rows_of(tau: &[u32], t0: usize, len: usize) -> (usize, usize) {
    let j0 = tau.partition_point(|&t| (t as usize) < t0);
    (j0, j0 + tau[j0..].partition_point(|&t| (t as usize) < t0 + len))
}

/// One table's rows in cycle order for the fused t phase: τ ascending, with each position's row in
/// the table (`idx`; `None` when the table's own order is ascending, as the honest single table's).
/// The pair table's τ′ is not ascending (its halves interleave MULs and MULHUs), so the prover walks
/// it through this index (prover-only: the messages are those of the tables in row order).
struct RowView<'a> {
    tau: std::borrow::Cow<'a, [u32]>,
    idx: Option<Vec<u32>>,
}

impl<'a> RowView<'a> {
    fn new(tau: &'a [u32]) -> Self {
        if sorted(tau) {
            return RowView { tau: std::borrow::Cow::Borrowed(tau), idx: None };
        }
        let mut keyed: Vec<u64> = tau.par_iter().enumerate().map(|(j, &t)| ((t as u64) << 32) | j as u64).collect();
        keyed.par_sort_unstable();
        RowView { tau: std::borrow::Cow::Owned(keyed.par_iter().map(|&k| (k >> 32) as u32).collect()), idx: Some(keyed.par_iter().map(|&k| k as u32).collect()) }
    }

    /// The table row at position k.
    #[inline(always)]
    fn row(&self, k: usize) -> usize {
        self.idx.as_ref().map_or(k, |i| i[k] as usize)
    }
}

/// H_r(t0 + i) for i < out.len() into `out`, from positions j0 .. j1 of a view ([`rows_of`]).
#[inline]
fn h_chunk(e: &RowWeight, v: &RowView, (j0, j1): (usize, usize), t0: usize, out: &mut [K]) {
    out.fill(zero());
    for k in j0..j1 {
        out[v.tau[k] as usize - t0] += e.at(v.row(k));
    }
}

/// Rounds of the t phase folded in place inside each 64-cycle block (the message pairs of rounds 1 ..= 5 lie inside
/// a block); round IN_PLACE + 1 moves the blocks' values to compact tables.
const IN_PLACE: usize = 5;

fn add_pair(p: (K, K), q: (K, K)) -> (K, K) {
    (p.0 + q.0, p.1 + q.1)
}

/// Fold a block's two segments (h then u, `seg` values each) by r into its first seg values, returning the message
/// of the new pairs (seg / 4 of them).
#[inline]
fn fold_block(blk: *mut K, h: &[K], us: &[K], seg: usize, r: K) -> (K, K) {
    if seg >= 4 {
        // SAFETY: blk holds seg (>= 4) writable, 16-byte aligned entries; h and us are copies.
        return unsafe { fold_pair_chunk(h, us, blk, blk.add(seg / 2), seg / 2, r, false) };
    }
    let (mut x0, mut x2) = (zero(), zero());
    let half = seg / 2;
    let f = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
    for j in 0..half / 2 {
        let (a0, a1, b0, b1) = (f(h, 2 * j), f(h, 2 * j + 1), f(us, 2 * j), f(us, 2 * j + 1));
        // SAFETY: entries below seg of the block, written by this task only.
        unsafe {
            blk.add(2 * j).write(a0);
            blk.add(2 * j + 1).write(a1);
            blk.add(half + 2 * j).write(b0);
            blk.add(half + 2 * j + 1).write(b1);
        }
        x0 += a0 * b0;
        x2 += (a0 + a1) * (b0 + b1);
    }
    (x0, x2)
}

/// The fixed data of the t phase for a non-decreasing τ: the pairs (routed row points, then the coverage pair), the
/// 64-cycle blocks holding a routed row (`occupied`, and each block's slot in the in-place tables), and the planes'
/// row-free tail.
struct TPhase<'a> {
    views: &'a [RowView<'a>],
    weights: &'a [Vec<K>],
    gen: UGen<'a>,
    gamma_c: K,
    r_u: &'a [K],
    /// Row weights of the routed points, then the coverage pair's (weight 1).
    eqs: Vec<RowWeight>,
    /// The view of each routed point's table.
    table_of: Vec<usize>,
    /// Routed points (nr) and all pairs (np = nr + 1).
    nr: usize,
    np: usize,
    /// 64-cycle blocks (2^n / 64).
    blocks: usize,
    /// Block w's positions in view i are starts[i][w] .. starts[i][w + 1].
    starts: Vec<Vec<usize>>,
    occupied: Vec<usize>,
    slots: Vec<Option<usize>>,
    /// Blocks of the planes' tail without an M row, and each routed point's U there.
    tail: std::ops::Range<usize>,
    ut: Vec<K>,
}

impl<'a> TPhase<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(planes: &'a Planes, blocks: &'a [(usize, usize)], weights: &'a [Vec<K>], points: &[(usize, &[K])], (gamma_c, r_u): (K, &'a [K]), views: &'a [RowView<'a>], n: usize) -> Self {
        let nr = points.len();
        let eqs: Vec<RowWeight> = points.iter().map(|(_, r)| RowWeight::Eq(SplitEq::new(r))).chain([RowWeight::One]).collect();
        let np = eqs.len();
        let table_of: Vec<usize> = points.iter().map(|p| p.0).collect();
        let gen = UGen::new(planes, blocks, weights);
        let (tail, ut) = Self::tail(planes, views, &gen, nr);
        let nblocks = (1usize << n) / 64;
        let starts: Vec<Vec<usize>> = views.iter().map(|v| (0..=nblocks).into_par_iter().map(|w| v.tau.partition_point(|&t| (t as usize) < 64 * w)).collect()).collect();
        let mut phase = TPhase { views, weights, gen, gamma_c, r_u, eqs, table_of, nr, np, blocks: nblocks, starts, occupied: Vec::new(), slots: Vec::new(), tail, ut };
        // Until six low variables are bound, H is identically zero on each block containing no routed row. Its U is
        // still needed at the compact level: it is generated once, after those six challenges are known.
        let mut occupied = Vec::new();
        phase.slots = (0..nblocks)
            .map(|w| {
                if phase.rows(w).iter().any(|&(a, b)| a < b) {
                    occupied.push(w);
                    Some(occupied.len() - 1)
                } else {
                    None
                }
            })
            .collect();
        phase.occupied = occupied;
        phase
    }

    /// Padding-aware: the blocks of the planes' tail chunks hold no M row (checked), so H is zero there and they add
    /// nothing to any message, and U is one value per point there (from the tail's words): they are neither
    /// generated nor folded, and enter the compact tables as (0, U(tail)).
    ///
    /// The M table's unused rows point at cycle T - 1. With an odd count of them the CPU tail stops one chunk early
    /// and holds no M row; with an even count it runs to the end, so the last chunk (T - 1's) is left out of this
    /// phase's tail instead of losing the whole tail.
    fn tail(planes: &Planes, views: &[RowView], gen: &UGen, nr: usize) -> (std::ops::Range<usize>, Vec<K>) {
        let t = planes.tail_chunks();
        let empty = |r: &std::ops::Range<usize>| {
            views.iter().all(|v| {
                let (a, b) = rows_of(&v.tau, 64 * r.start, 64 * r.len());
                a == b
            })
        };
        let tail = if t.is_empty() {
            0..0
        } else if empty(&t) {
            t
        } else if t.len() > 1 && empty(&(t.start..t.end - 1)) {
            t.start..t.end - 1
        } else {
            0..0
        };
        if tail.is_empty() {
            return (tail, Vec::new());
        }
        let mut ut = vec![zero(); nr];
        gen.chunk(tail.start, |p, t, x| {
            if t == 0 {
                ut[p] = x;
            }
        });
        (tail, ut)
    }

    /// Block w's positions in each view (at most two tables, single and pair; unused entries are empty).
    fn rows(&self, w: usize) -> [(usize, usize); 2] {
        let mut out = [(0usize, 0usize); 2];
        for (o, s) in out.iter_mut().zip(&self.starts) {
            *o = (s[w], s[w + 1]);
        }
        out
    }

    /// Round 0: generate U of every occupied block into `u` (stream stores) and return the first message.
    fn first_message(&self, u: &mut [Vec<K>]) -> (K, K) {
        let _s = crate::runtime::measure::span("m.router.u");
        let (nr, np, views, table_of) = (self.nr, self.np, self.views, &self.table_of);
        let stored_len = 64 * self.occupied.len();
        let cov = cov_eq(self.gamma_c, self.r_u, &[]);
        let outs: Vec<Out> = u.iter_mut().map(|v| Out(v.spare_capacity_mut()[..stored_len].as_mut_ptr() as *mut K)).collect();
        self.occupied
            .par_iter()
            .enumerate()
            .fold(
                || (zero(), zero(), vec![[zero(); 64]; np]),
                |(mut x0, mut x2, mut uv), (slot, &w)| {
                    self.gen.chunk(w, |p, t, x| {
                        uv[p][t] = x;
                    });
                    for (out, uv) in outs.iter().zip(&uv) {
                        for (t, &x) in uv.iter().enumerate() {
                            // SAFETY: entry 64 slot + t < stored_len of the table (16-byte aligned), written
                            // by this chunk only; the task fences before returning.
                            unsafe { stream(out.0.add(64 * slot + t), x) };
                        }
                    }
                    stream_fence();
                    let rows = self.rows(w);
                    for (t, o) in uv[nr].iter_mut().enumerate() {
                        *o = cov.at(64 * w + t);
                    }
                    let mut h = [zero(); 64];
                    let mut part = [zero(); 64];
                    for (p, (e, uv)) in self.eqs.iter().zip(&uv).enumerate() {
                        if p < nr {
                            h_chunk(e, &views[table_of[p]], rows[table_of[p]], 64 * w, &mut h);
                        } else {
                            // Coverage: every table's rows.
                            h.fill(zero());
                            for (v, &rr) in views.iter().zip(&rows) {
                                h_chunk(e, v, rr, 64 * w, &mut part);
                                h.iter_mut().zip(&part).for_each(|(a, &b)| *a += b);
                            }
                        }
                        for j in 0..32 {
                            let (h0, h1) = (h[2 * j], h[2 * j + 1]);
                            if h0 != zero() || h1 != zero() {
                                x0 += h0 * uv[2 * j];
                                x2 += (h0 + h1) * (uv[2 * j] + uv[2 * j + 1]);
                            }
                        }
                    }
                    (x0, x2, uv)
                },
            )
            .map(|(x0, x2, _)| (x0, x2))
            .reduce(|| (zero(), zero()), add_pair)
    }

    /// Round 1's fold by r: H regenerated from its rows, U from the block; returns round 2's message.
    fn fold_first(&self, outs: &[Out], r: K) -> (K, K) {
        let (views, table_of) = (self.views, &self.table_of);
        let cov = CovRound::new(self.gamma_c, self.r_u, &[r]);
        self.occupied
            .par_iter()
            .enumerate()
            .fold(
                || (zero(), zero()),
                |(mut x0, mut x2), (slot, &w)| {
                    let mut h = [zero(); 64];
                    let rows = self.rows(w);
                    let (y0, y2) = cov.msg(views, &rows[..views.len()], w);
                    x0 += y0;
                    x2 += y2;
                    for p in 0..self.nr {
                        h_chunk(&self.eqs[p], &views[table_of[p]], rows[table_of[p]], 64 * w, &mut h);
                        // SAFETY: block w of table p, read then written by this task only.
                        let blk = unsafe { outs[p].ptr().add(64 * slot) };
                        let us: [K; 64] = std::array::from_fn(|i| unsafe { *blk.add(i) });
                        let (y0, y2) = fold_block(blk, &h, &us, 64, r);
                        x0 += y0;
                        x2 += y2;
                    }
                    (x0, x2)
                },
            )
            .reduce(|| (zero(), zero()), add_pair)
    }

    /// An in-place round k ∈ 2 ..= IN_PLACE: fold each block's segments (`seg` values each) by the last of `point`;
    /// returns the next message.
    fn fold_in_place(&self, outs: &[Out], point: &[K], seg: usize) -> (K, K) {
        let r = *point.last().expect("a challenge");
        let cov = CovRound::new(self.gamma_c, self.r_u, point);
        self.occupied
            .par_iter()
            .enumerate()
            .with_min_len(64)
            .fold(
                || (zero(), zero()),
                |(mut x0, mut x2), (slot, &w)| {
                    let (y0, y2) = cov.msg(self.views, &self.rows(w)[..self.views.len()], w);
                    x0 += y0;
                    x2 += y2;
                    for out in outs {
                        // SAFETY: block w of the table, read then written by this task only.
                        let blk = unsafe { out.ptr().add(64 * slot) };
                        let src: [K; 64] = std::array::from_fn(|i| if i < 2 * seg { unsafe { *blk.add(i) } } else { zero() });
                        let (y0, y2) = fold_block(blk, &src[..seg], &src[seg..2 * seg], seg, r);
                        x0 += y0;
                        x2 += y2;
                    }
                    (x0, x2)
                },
            )
            .reduce(|| (zero(), zero()), add_pair)
    }

    /// Round IN_PLACE + 1: fold the blocks' last pairs (2 values per segment) by the last of `point` into compact
    /// tables (H, U per pair, one entry per block); empty blocks get U from the bit planes, the tail its U.
    fn compact(&self, outs: &[Out], point: &[K]) -> Tables {
        let (nr, blocks, slots, tail) = (self.nr, self.blocks, &self.slots, &self.tail);
        let r = *point.last().expect("a challenge");
        let mut compact = Tables::new(2 * self.np, blocks);
        let low_weights = ByteTables::new(&eq_table(point));
        let destinations: Vec<_> = (0..2 * nr).map(|p| compact.out(p)).collect();
        (0..blocks).into_par_iter().for_each_init(|| vec![crate::field::simd::Wide::zero(); nr], |sums, w| {
            if slots[w].is_none() && !tail.contains(&w) {
                self.gen.folded_chunk(w, &low_weights, self.weights, sums);
            }
            for (p, out) in outs.iter().enumerate() {
                let (h, u) = if let Some(slot) = slots[w] {
                    // SAFETY: this occupied slot holds two H values followed by two U values after round five.
                    let block = unsafe { std::slice::from_raw_parts(out.ptr().add(64 * slot), 4) };
                    (block[0] + r * (block[0] + block[1]), block[2] + r * (block[2] + block[3]))
                } else if tail.contains(&w) {
                    (zero(), self.ut[p])
                } else {
                    (zero(), sums[p].get())
                };
                // SAFETY: each worker owns index w in all destination tables.
                unsafe {
                    destinations[2 * p].ptr().add(w).write(h);
                    destinations[2 * p + 1].ptr().add(w).write(u);
                }
            }
        });
        let cov = CovRound::new(self.gamma_c, self.r_u, point);
        compact.fill(2 * nr, |w| {
            let mut h = [zero()];
            cov.h(self.views, &self.rows(w)[..self.views.len()], &mut h);
            h[0]
        });
        compact.fill(2 * nr + 1, |w| cov.u.at(w));
        // SAFETY: every table was filled above.
        unsafe { compact.written() };
        compact
    }
}

/// Send a degree-2 round message (c0, c2) on the running claim; returns the challenge and the next claim.
fn round(tr: &mut impl ProverTr, (c0, c2): (K, K), claim: K, grind: u32) -> (K, K) {
    let c1 = claim + c2;
    let r = prove_round(tr, &[c0, c1, c2], grind);
    (r, c0 + r * (c1 + r * c2))
}

/// The t phase Σ_t Σ_r H_r(t) U_r(t) for a non-decreasing τ. The first six rounds only fold
/// 64-cycle blocks containing a routed row. At that point, the bit planes give the folded U in
/// each empty block. The remaining rounds run on the compact tables for all blocks.
/// The coverage pair has no table until then. Its U is an eq and its H comes from the rows
/// ([`CovRound`]). Messages and challenges agree with [`product_rounds`] on the full tables.
///
/// The first rounds fold in place, block by block: block w of U_r (entries 64 w .. 64 w + 63) holds after round
/// k ≥ 1 the 32 >> (k − 1) values of H_r^(k) then those of U_r^(k) at positions (32 >> (k − 1)) w .. — so no table
/// is allocated and every write lands on lines the task has just read. Round 1 regenerates H from its rows. A message
/// pair lies inside a block up to round 5; then the blocks' values move to compact tables for the remaining rounds.
/// The coverage pair's message comes from [`CovRound`] each round, and its compact tables from it too.
#[allow(clippy::too_many_arguments)]
fn t_phase_sorted<P: ProverTr>(tr: &mut P, planes: &Planes, blocks: &[(usize, usize)], weights: &[Vec<K>], points: &[(usize, &[K])], cov: (K, &[K]), views: &[RowView], n: usize, mut claim: K, grind: u32) -> (Vec<K>, K) {
    let phase = TPhase::new(planes, blocks, weights, points, cov, views, n);
    let stored_len = 64 * phase.occupied.len();
    let mut u: Vec<Vec<K>> = (0..phase.nr).map(|_| crate::runtime::pool::storage::<K>(stored_len)).collect();
    let msg = phase.first_message(&mut u);
    let _s = crate::runtime::measure::span("m.router.t");
    let (r, c) = round(tr, msg, claim, grind);
    claim = c;
    let span_b = crate::runtime::measure::span("m.router.t1");
    let outs: Vec<Out> = u.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
    let mut msg = phase.fold_first(&outs, r);
    let mut point = vec![r];
    for k in 2..=IN_PLACE {
        let (r, c) = round(tr, msg, claim, grind);
        claim = c;
        point.push(r);
        // Values per segment before this fold.
        msg = phase.fold_in_place(&outs, &point, 64 >> (k - 1));
    }
    let (r, c) = round(tr, msg, claim, grind);
    claim = c;
    point.push(r);
    assert_eq!(64 >> IN_PLACE, 2);
    let compact = phase.compact(&outs, &point);
    for v in u {
        crate::runtime::pool::give(v);
    }
    drop(span_b);
    let _span_r = crate::runtime::measure::span("m.router.trest");
    let blocks = phase.blocks;
    let first = (0..phase.np).map(|p| pair_msg(compact.table(2 * p), compact.table(2 * p + 1), blocks)).fold((zero(), zero()), add_pair);
    let (rest, claim, _) = rounds_from(tr, vec![compact], claim, first, n - 1 - IN_PLACE, grind);
    point.extend(rest);
    (point, claim)
}

/// Whether τ is non-decreasing (the honest table: M cycles ascending, then padding at T − 1).
fn sorted(tau: &[u32]) -> bool {
    tau.par_windows(2).all(|w| w[0] <= w[1])
}

/// H(t) = Σ_j weight(j) [τ(j) = t] for t < t_len. For a non-decreasing τ, ranges of t are
/// filled in parallel from their (contiguous) rows; otherwise the rows are scattered in order.
fn h_table(e: &RowWeight, tau: &[u32], t_len: usize, tau_sorted: bool) -> Result<Vec<K>> {
    if tau.par_iter().any(|&t| t as usize >= t_len) {
        return Err(Error::Witness("M Router: tau beyond the trace"));
    }
    let mut h = crate::runtime::pool::storage::<K>(t_len);
    let spare = &mut h.spare_capacity_mut()[..t_len];
    if tau_sorted {
        const CH: usize = 1 << 14;
        spare.par_chunks_mut(CH).enumerate().for_each(|(c, out)| {
            out.iter_mut().for_each(|o| {
                o.write(zero());
            });
            // SAFETY: every entry of the chunk was just written.
            let out = unsafe { &mut *(out as *mut [std::mem::MaybeUninit<K>] as *mut [K]) };
            let t0 = c * CH;
            let j0 = tau.partition_point(|&t| (t as usize) < t0);
            let j1 = tau.partition_point(|&t| (t as usize) < t0 + out.len());
            for (j, &t) in tau.iter().enumerate().take(j1).skip(j0) {
                out[t as usize - t0] += e.at(j);
            }
        });
        // SAFETY: the chunks wrote all t_len entries.
        unsafe { h.set_len(t_len) };
    } else {
        spare.par_iter_mut().for_each(|o| {
            o.write(zero());
        });
        // SAFETY: every entry was just written.
        unsafe { h.set_len(t_len) };
        for (j, &t) in tau.iter().enumerate() {
            h[t as usize] += e.at(j);
        }
    }
    Ok(h)
}

/// (Σ_j a(2j) b(2j), Σ_j (a(2j) + a(2j+1))(b(2j) + b(2j+1))) over the first `len` positions.
fn pair_msg(a: &[K], b: &[K], len: usize) -> (K, K) {
    a[..len]
        .par_chunks(2)
        .zip(b[..len].par_chunks(2))
        .with_min_len(1 << 12)
        .fold(
            || (zero(), zero()),
            |(x0, x2), (a, b)| (x0 + a[0] * b[0], x2 + (a[0] + a[1]) * (b[0] + b[1])),
        )
        .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1))
}

/// Fold positions 0 .. 2 len' of a, b by r into positions 0 .. len' of da, db (len' = da.len()),
/// returning the next round's message (zero when len' = 1).
fn fold_pair_msg(a: &[K], b: &[K], da: &mut [MaybeUninit<K>], db: &mut [MaybeUninit<K>], r: K) -> (K, K) {
    let half = da.len();
    if half == 1 {
        da[0].write(a[0] + r * (a[0] + a[1]));
        db[0].write(b[0] + r * (b[0] + b[1]));
        return (zero(), zero());
    }
    const CH: usize = 1 << 12;
    let nt = half >= STREAM_MIN;
    da.par_chunks_mut(CH)
        .zip(db.par_chunks_mut(CH))
        .enumerate()
        .fold(
            || (zero(), zero()),
            |(x0, x2), (c, (oa, ob))| {
                let (sa, sb) = (&a[2 * c * CH..], &b[2 * c * CH..]);
                // SAFETY: oa, ob are this chunk of the destinations (16-byte aligned K), sa, sb
                // hold 2 oa.len() elements; the task fences below.
                let (y0, y2) = unsafe { fold_pair_chunk(sa, sb, oa.as_mut_ptr() as *mut K, ob.as_mut_ptr() as *mut K, oa.len(), r, nt) };
                if nt {
                    stream_fence();
                }
                (x0 + y0, x2 + y2)
            },
        )
        .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1))
}

/// Dense multi-product degree-2 rounds Σ_x Σ_p a_p(x) b_p(x) = claim, low variable first, sent as
/// (c0, c1, c2) (the messages of `sumcheck::dense_product_rounds`, batched over the products). Each
/// round folds and computes the next message in one pass per product, between two buffers per
/// table (the second half as long), so no table is allocated after the first round. Returns the
/// challenges, the final claim and every table's value at the point.
pub(in crate::subprotocols::mtable) fn product_rounds<P: ProverTr>(tr: &mut P, pairs: Vec<(Vec<K>, Vec<K>)>, claim: K, rounds: usize, grind: u32) -> (Vec<K>, K, Vec<(K, K)>) {
    let n = 1usize << rounds;
    assert!(rounds >= 1 && pairs.iter().all(|(a, b)| a.len() == n && b.len() == n));
    let mut t = Tables::new(2 * pairs.len(), n);
    for (p, (a, b)) in pairs.into_iter().enumerate() {
        t.fill(2 * p, |i| a[i]);
        t.fill(2 * p + 1, |i| b[i]);
        crate::runtime::pool::give(a);
        crate::runtime::pool::give(b);
    }
    // SAFETY: every table was filled above.
    unsafe { t.written() };
    let first = (0..t.count / 2).map(|p| pair_msg(t.table(2 * p), t.table(2 * p + 1), n)).fold((zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1));
    rounds_from(tr, vec![t], claim, first, rounds, grind)
}

/// `count` tables of `len` entries in one pooled buffer (table i at i len): one large allocation,
/// which the table pool keeps between proofs, instead of many fresh ones.
struct Tables {
    buf: Vec<K>,
    count: usize,
    len: usize,
}

impl Tables {
    /// Storage for the tables (written through [`Tables::out`] / [`Tables::fill`], then marked
    /// with [`Tables::written`]).
    fn new(count: usize, len: usize) -> Self {
        let mut buf = crate::runtime::pool::storage::<K>(count * len);
        buf.clear();
        Tables { buf, count, len }
    }

    /// Table i's storage.
    fn out(&mut self, i: usize) -> Out {
        Out(self.buf.spare_capacity_mut()[i * self.len..(i + 1) * self.len].as_mut_ptr() as *mut K)
    }

    /// Table i := [f(0), .., f(len − 1)], in parallel.
    fn fill(&mut self, i: usize, f: impl Fn(usize) -> K + Sync) {
        let len = self.len;
        self.buf.spare_capacity_mut()[i * len..(i + 1) * len].par_iter_mut().with_min_len(1 << 12).enumerate().for_each(|(k, o)| {
            o.write(f(k));
        });
    }

    /// Mark every table written.
    ///
    /// # Safety
    /// Every entry of every table was written.
    unsafe fn written(&mut self) {
        self.buf.set_len(self.count * self.len);
    }

    fn table(&self, i: usize) -> &[K] {
        &self.buf[i * self.len..(i + 1) * self.len]
    }
}

impl Drop for Tables {
    fn drop(&mut self) {
        crate::runtime::pool::give(std::mem::take(&mut self.buf));
    }
}

/// [`product_rounds`] from groups of tables (pairs 2p, 2p + 1 of each group) of 2^rounds positions
/// whose first message (c0, c2) is known. Each round folds every pair into one new buffer (half
/// as long), and the folded buffers go back to the table pool for the next round's buffer.
fn rounds_from<P: ProverTr>(tr: &mut P, mut cur: Vec<Tables>, mut claim: K, first: (K, K), rounds: usize, grind: u32) -> (Vec<K>, K, Vec<(K, K)>) {
    assert!(cur.iter().all(|t| t.len == 1usize << rounds && t.count % 2 == 0));
    let count: usize = cur.iter().map(|t| t.count).sum();
    let add = |p: (K, K), q: (K, K)| (p.0 + q.0, p.1 + q.1);
    let (mut c0, mut c2) = first;
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        let half = cur[0].len / 2;
        let mut next = Tables::new(count, half);
        let pairs: Vec<(&[K], &[K])> = cur.iter().flat_map(|t| (0..t.count / 2).map(move |p| (t.table(2 * p), t.table(2 * p + 1)))).collect();
        (c0, c2) = pairs
            .iter()
            .enumerate()
            .map(|(p, (a, b))| {
                let (da, db) = (next.out(2 * p), next.out(2 * p + 1));
                // SAFETY: tables 2p and 2p + 1 of the new buffer (half entries each, inside its
                // capacity), written only here.
                let (da, db) = unsafe { (std::slice::from_raw_parts_mut(da.ptr() as *mut MaybeUninit<K>, half), std::slice::from_raw_parts_mut(db.ptr() as *mut MaybeUninit<K>, half)) };
                fold_pair_msg(a, b, da, db, r)
            })
            .fold((zero(), zero()), add);
        drop(pairs);
        // SAFETY: every table of the new buffer was folded into above.
        unsafe { next.written() };
        cur = vec![next];
    }
    let t = &cur[0];
    let finals = (0..count / 2).map(|p| (t.table(2 * p)[0], t.table(2 * p + 1)[0])).collect();
    (point, claim, finals)
}

/// The Router's t phase (M7 step 2) for the batching coefficients `gamma_all`: its n rounds on
/// `tr` (alone, or in lockstep inside DL-B through a channel transcript, R3). Returns (r_t, e_t).
/// With a pair table (bitz.md M16) each row point belongs to one table and H reads that table's τ;
/// the coverage pair's H counts the slots of both tables.
#[allow(clippy::too_many_arguments)]
pub(super) fn router_t_phase<P: ProverTr>(tr: &mut P, c: &Circuit, planes: &Planes, tabs: RouterTables, n: usize, claims: &[Claim], mcov: &Claim, gamma_all: &[K]) -> Result<(Vec<K>, K)> {
    let blocks = source_blocks(c);
    let widths: Vec<usize> = blocks.iter().map(|b| b.1).collect();
    let ls = tabs.ls;
    let taus = tabs.taus();
    if tabs.tau.len() != 1 << ls[0] || (has_pairs(ls) && tabs.ptau.len() != 1 << ls[1]) || planes.words * 64 != 1 << n {
        return Err(Error::Reject("M Router inputs"));
    }
    let r_u = coverage_point(mcov, n)?;
    let (gamma, gamma_c) = (&gamma_all[..claims.len()], gamma_all[claims.len()]);
    let claim0 = router_claim(claims, mcov, gamma_all);
    // Group the claims by (table, row point r): H_r(t) = Σ_j eq(r, j)[τ(j) = t] over the table's
    // rows, and U_r(t) = Σ_{i: r_i = r} γ_i Σ_f eq(ρ_i, f) S_{i,f}(t) over the 272 source columns.
    let ncols: usize = widths.iter().sum();
    let mut points: Vec<(usize, &[K])> = Vec::new();
    let mut weights: Vec<Vec<K>> = Vec::new();
    for (cl, &g) in claims.iter().zip(gamma) {
        let (table, s, rho, r) = parse_claim(cl, ls, &widths)?;
        let p = match points.iter().position(|q| *q == (table, r)) {
            Some(p) => p,
            None => {
                points.push((table, r));
                weights.push(vec![zero(); ncols]);
                points.len() - 1
            }
        };
        let off: usize = widths[..s].iter().sum();
        for (f, e) in eq_table(rho).into_iter().enumerate() {
            weights[p][off + f] += g * e;
        }
    }
    let t_len = 1usize << n;
    if taus.iter().any(|tau| tau.par_iter().any(|&t| t as usize >= t_len)) {
        return Err(Error::Witness("M Router: tau beyond the trace"));
    }
    let tables = if has_pairs(ls) { 2 } else { 1 };
    let fused = n >= 7;
    Ok(if fused {
        let views: Vec<RowView> = {
            let _s = crate::runtime::measure::span("m.router.views");
            taus[..tables].iter().map(|tau| RowView::new(tau)).collect()
        };
        t_phase_sorted(tr, planes, &blocks, &weights, &points, (gamma_c, r_u), &views, n, claim0, G_T)
    } else {
        let mut u = {
            let _s = crate::runtime::measure::span("m.router.u");
            u_tables(planes, &blocks, &weights, t_len)
        };
        let span_h = crate::runtime::measure::span("m.router.h");
        let mut pairs: Vec<(Vec<K>, Vec<K>)> = Vec::with_capacity(points.len() + 1);
        for (p, &(table, r)) in points.iter().enumerate() {
            pairs.push((h_table(&RowWeight::Eq(SplitEq::new(r)), taus[table], t_len, sorted(taus[table]))?, std::mem::take(&mut u[p])));
        }
        // The coverage pair: H = mcov over both tables (row weight 1), U = γ_c eq(r_u, ·).
        let mut hc = h_table(&RowWeight::One, taus[0], t_len, sorted(taus[0]))?;
        if tables == 2 {
            let hp = h_table(&RowWeight::One, taus[1], t_len, sorted(taus[1]))?;
            hc.par_iter_mut().zip(hp.par_iter()).for_each(|(a, &b)| *a += b);
        }
        let cov = cov_eq(gamma_c, r_u, &[]);
        pairs.push((hc, crate::runtime::pool::collect(t_len, |t| cov.at(t))));
        drop(span_h);
        let _s = crate::runtime::measure::span("m.router.t");
        let (r_t, e_t, _) = product_rounds(tr, pairs, claim0, n, G_T);
        (r_t, e_t)
    })
}

#[cfg(all(test, not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))))]
mod fold_tests {
    use super::fold_pair_chunk;
    use crate::protocol::{zero, TestRng, K};

    /// The portable fold_pair_chunk against the scalar fold and message, every even count up to 40, both store
    /// kinds (the AVX-512 kernel has its own test in `fold_x86`).
    #[test]
    fn fold_pair_chunk_matches_scalar() {
        let mut rng = TestRng(0xf01d);
        for cnt in (2..=40usize).step_by(2) {
            for nt in [false, true] {
                let (a, b) = (rng.ks(2 * cnt), rng.ks(2 * cnt));
                let r = rng.k();
                let (mut oa, mut ob) = (vec![zero(); cnt], vec![zero(); cnt]);
                // SAFETY: oa and ob hold cnt elements; Vec<K> is 16-byte aligned; a, b hold 2 cnt.
                let got = unsafe { fold_pair_chunk(&a, &b, oa.as_mut_ptr(), ob.as_mut_ptr(), cnt, r, nt) };
                super::stream_fence();
                let f = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
                let (wa, wb): (Vec<K>, Vec<K>) = (0..cnt).map(|i| (f(&a, i), f(&b, i))).unzip();
                assert_eq!((&oa, &ob), (&wa, &wb), "cnt={cnt}");
                let want = (0..cnt / 2).fold((zero(), zero()), |(x0, x2), j| (x0 + wa[2 * j] * wb[2 * j], x2 + (wa[2 * j] + wa[2 * j + 1]) * (wb[2 * j] + wb[2 * j + 1])));
                assert_eq!(got, want, "cnt={cnt} nt={nt}");
            }
        }
    }
}
