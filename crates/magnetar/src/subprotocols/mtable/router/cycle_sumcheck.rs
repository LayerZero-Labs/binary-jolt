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

    /// eq(r, x0 + i) for i < out.len() (x0 a multiple of out.len(), a power of two): one high factor for the whole
    /// run when the low table is at least that long.
    #[inline]
    fn run(&self, x0: usize, out: &mut [K]) {
        let len = out.len();
        if len > 1 << self.s {
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.at(x0 + i);
            }
            return;
        }
        let (lo, hi) = (
            &self.lo[x0 & ((1 << self.s) - 1)..][..len],
            self.hi[x0 >> self.s],
        );
        #[cfg(zmm)]
        if len.is_multiple_of(4) {
            use crate::field::simd::{Mul, Mul4, V4};
            let m = Mul4::splat(&Mul::new(hi));
            for (o, l) in out.chunks_exact_mut(4).zip(lo.chunks_exact(4)) {
                // SAFETY: four elements each (K is a 16-byte u128 wrapper).
                unsafe {
                    m.mul(V4::load(l.as_ptr() as *const u128))
                        .store(o.as_mut_ptr() as *mut u128)
                };
            }
            return;
        }
        for (o, &l) in out.iter_mut().zip(lo) {
            *o = l * hi;
        }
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

/// The U_r values of a 64-cycle chunk (see [`u_tables`]).
struct UGen<'a> {
    planes: &'a Planes,
    /// (stored slot, width) of each source block.
    blocks: Vec<(usize, usize)>,
    groups: Vec<std::ops::Range<usize>>,
    tabs: Vec<UTables>,
}

impl<'a> UGen<'a> {
    fn new(planes: &'a Planes, blocks: &[(usize, usize)], weights: &[Vec<K>]) -> Self {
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

/// Rounds of the t phase inside each 64-cycle block: the message pairs of rounds 1 ..= 5 lie inside a block, and
/// round IN_BLOCK + 1 ([`TPhase::compact`]) moves the blocks' values to compact tables.
const IN_BLOCK: usize = 5;

/// In-block rounds 1 ..= MOMENT_ROUNDS are answered from one pass after round 0 ([`TPhase::moments`]): their
/// variables t1 .. t4 span the grid {0, 1, ∞}^4 of MOMENT_POINTS points, MOMENT_SLOTS with the padding to whole
/// four-point groups.
const MOMENT_ROUNDS: usize = 4;
const MOMENT_POINTS: usize = 81;
const MOMENT_SLOTS: usize = 84;
const _: () = assert!(
    MOMENT_ROUNDS + 1 == IN_BLOCK
        && 64 >> IN_BLOCK == 2
        && MOMENT_POINTS == 3usize.pow(MOMENT_ROUNDS as u32)
        && MOMENT_SLOTS == MOMENT_POINTS.next_multiple_of(4)
);

fn add_pair(p: (K, K), q: (K, K)) -> (K, K) {
    (p.0 + q.0, p.1 + q.1)
}

/// x[2j] + r (x[2j] + x[2j + 1]) for j < 32: a block's 64 values with t0 bound to r.
#[inline(always)]
fn bind_first(x: &[K; 64], r: K) -> [K; 32] {
    let mut out = [zero(); 32];
    #[cfg(zmm)]
    // SAFETY: x holds 64 elements and out 32 (K is a 16-byte u128 wrapper); they do not overlap.
    unsafe {
        crate::field::simd::fold_pairs_raw(
            x.as_ptr() as *const u128,
            out.as_mut_ptr() as *mut u128,
            32,
            r,
            false,
        )
    };
    #[cfg(not(zmm))]
    for (j, o) in out.iter_mut().enumerate() {
        *o = x[2 * j] + r * (x[2 * j] + x[2 * j + 1]);
    }
    out
}

/// A multilinear's 16 values on {0, 1}^4 (bit k of the index for variable k) extended to the grid {0, 1, ∞}^4 in
/// ext[..81] (base 3, digit k for variable k, 2 for ∞; the value at ∞ is the sum of those at 0 and 1). The variables
/// are extended in turn, each over the points where the ones below it are already extended.
#[inline(always)]
fn extend_grid(v: &[K], ext: &mut [K; MOMENT_SLOTS]) {
    for (b, &x) in v[..16].iter().enumerate() {
        ext[(b & 1) + 3 * (b >> 1 & 1) + 9 * (b >> 2 & 1) + 27 * (b >> 3)] = x;
    }
    for a in 0..8 {
        let at = 3 * (a & 1) + 9 * (a >> 1 & 1) + 27 * (a >> 2);
        ext[at + 2] = ext[at] + ext[at + 1];
    }
    for a in 0..4 {
        let at = 9 * (a & 1) + 27 * (a >> 1);
        for x in at..at + 3 {
            ext[x + 6] = ext[x] + ext[x + 3];
        }
    }
    for at in [0, 27] {
        for x in at..at + 9 {
            ext[x + 18] = ext[x] + ext[x + 9];
        }
    }
    for x in 0..27 {
        ext[x + 54] = ext[x] + ext[x + 27];
    }
}

/// One pair's moment products in a block, from its 32 values after round 0 (bit k of the index for t_{k+1}): for
/// each value of t5 the 16 values of H and of U are extended over the grid of t1 .. t4, and `add` takes the two
/// extensions (their padding slots zero).
#[inline(always)]
fn extend_halves(
    h1: &[K; 32],
    u1: &[K; 32],
    mut add: impl FnMut(&[K; MOMENT_SLOTS], &[K; MOMENT_SLOTS]),
) {
    let (mut he, mut ue) = ([zero(); MOMENT_SLOTS], [zero(); MOMENT_SLOTS]);
    for half in [0, 16] {
        extend_grid(&h1[half..], &mut he);
        extend_grid(&u1[half..], &mut ue);
        add(&he, &ue);
    }
}

/// Sums of the moment products Σ he[x] ue[x] per grid point x, unreduced: four points per accumulator (lane q of
/// accumulator g is point 4g + q, so lanes are never added together).
#[cfg(zmm)]
#[derive(Clone, Copy)]
struct LaneMoments([crate::field::simd::Wide4; MOMENT_SLOTS / 4]);

#[cfg(zmm)]
impl LaneMoments {
    fn zero() -> Self {
        LaneMoments([crate::field::simd::Wide4::zero(); MOMENT_SLOTS / 4])
    }

    #[inline(always)]
    fn add(&mut self, he: &[K; MOMENT_SLOTS], ue: &[K; MOMENT_SLOTS]) {
        use crate::field::simd::V4;
        for (g, acc) in self.0.iter_mut().enumerate() {
            // SAFETY: slots 4g .. 4g + 4 of both arrays (K is a 16-byte u128 wrapper).
            let (a, b) = unsafe {
                (
                    V4::load(he.as_ptr().add(4 * g) as *const u128),
                    V4::load(ue.as_ptr().add(4 * g) as *const u128),
                )
            };
            acc.madd2(a, b);
        }
    }

    fn merge(&mut self, o: &Self) {
        for (a, &b) in self.0.iter_mut().zip(&o.0) {
            a.merge(b);
        }
    }

    /// The reduced sum at each grid point.
    fn values(&self) -> [K; MOMENT_POINTS] {
        let mut out = [zero(); MOMENT_SLOTS];
        for (o, acc) in out.chunks_exact_mut(4).zip(&self.0) {
            for (x, v) in o.iter_mut().zip(acc.reduced().lanes()) {
                *x = v.get();
            }
        }
        std::array::from_fn(|x| out[x])
    }
}

/// Sums of the moment products Σ he[x] ue[x] per grid point x, unreduced, one point per accumulator.
#[cfg(any(not(zmm), test))]
#[derive(Clone, Copy)]
struct ScalarMoments([crate::field::simd::Wide; MOMENT_POINTS]);

#[cfg(any(not(zmm), test))]
impl ScalarMoments {
    fn zero() -> Self {
        ScalarMoments([crate::field::simd::Wide::zero(); MOMENT_POINTS])
    }

    #[inline(always)]
    fn add(&mut self, he: &[K; MOMENT_SLOTS], ue: &[K; MOMENT_SLOTS]) {
        use crate::field::simd::V;
        for ((acc, &a), &b) in self.0.iter_mut().zip(he).zip(ue) {
            acc.madd2(V::of(a), V::of(b));
        }
    }

    fn merge(&mut self, o: &Self) {
        for (a, &b) in self.0.iter_mut().zip(&o.0) {
            a.merge(b);
        }
    }

    /// The reduced sum at each grid point.
    fn values(&self) -> [K; MOMENT_POINTS] {
        self.0.map(|a| a.get())
    }
}

#[cfg(zmm)]
type Moments = LaneMoments;
#[cfg(not(zmm))]
type Moments = ScalarMoments;

/// Σ_i e[i] x[32 s + i] for s = 0, 1: a block's 64 values with t0 .. t4 bound (e = eq(r0 .. r4, ·)).
#[inline(always)]
fn bind_five(e: &[K; 32], x: &[K; 64]) -> [K; 2] {
    #[cfg(zmm)]
    {
        use crate::field::simd::{Wide4, V4};
        std::array::from_fn(|s| {
            let mut acc = Wide4::zero();
            for g in 0..8 {
                // SAFETY: entries 4g .. 4g + 4 of e and 32 s + 4g .. 32 s + 4g + 4 of x (K is a 16-byte u128 wrapper).
                let (a, b) = unsafe {
                    (
                        V4::load(x.as_ptr().add(32 * s + 4 * g) as *const u128),
                        V4::load(e.as_ptr().add(4 * g) as *const u128),
                    )
                };
                acc.madd2(a, b);
            }
            acc.sum().get()
        })
    }
    #[cfg(not(zmm))]
    {
        use crate::field::simd::{Wide, V};
        std::array::from_fn(|s| {
            let mut acc = Wide::zero();
            for (&w, &v) in e.iter().zip(&x[32 * s..32 * s + 32]) {
                acc.madd2(V::of(w), V::of(v));
            }
            acc.get()
        })
    }
}

/// H at the block's two positions with t0 .. t4 bound (e = eq(r0 .. r4, ·)), from its positions j0 .. j1 of a view.
#[inline]
fn bind_five_rows(
    weight: &RowWeight,
    v: &RowView,
    (j0, j1): (usize, usize),
    e: &[K; 32],
) -> [K; 2] {
    let mut h = [zero(); 2];
    for k in j0..j1 {
        let t = v.tau[k] as usize & 63;
        h[t >> 5] += weight.at(v.row(k)) * e[t & 31];
    }
    h
}

/// The fixed data of the t phase for a non-decreasing τ: the pairs (routed row points, then the coverage pair), the
/// 64-cycle blocks holding a routed row (`occupied`, and each block's slot in the tables of their U), and the planes'
/// row-free tail. It borrows only the planes, the tables' τ and the coverage point, so it lives as long as the joint
/// stage's rounds ([`TRounds`]).
struct TPhase<'a> {
    views: Vec<RowView<'a>>,
    weights: Vec<Vec<K>>,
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
    fn new(planes: &'a Planes, blocks: &[(usize, usize)], weights: Vec<Vec<K>>, points: &[(usize, &[K])], (gamma_c, r_u): (K, &'a [K]), views: Vec<RowView<'a>>, n: usize) -> Self {
        let nr = points.len();
        let eqs: Vec<RowWeight> = points.iter().map(|(_, r)| RowWeight::Eq(SplitEq::new(r))).chain([RowWeight::One]).collect();
        let np = eqs.len();
        let table_of: Vec<usize> = points.iter().map(|p| p.0).collect();
        let gen = UGen::new(planes, blocks, &weights);
        let (tail, ut) = Self::tail(planes, &views, &gen, nr);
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
        let (nr, np, views, table_of) = (self.nr, self.np, &self.views[..], &self.table_of);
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

    /// The moments of in-block rounds 1 ..= MOMENT_ROUNDS, in one read-only pass after round 0: M(x) = Σ_w Σ_pairs
    /// Σ_{t5} H^(1)(x, t5) U^(1)(x, t5) at each point x of the grid of t1 .. t4, with H and U of 64-cycle block w
    /// bound at r0 (H from the rows, U from the block, the coverage pair's from [`CovRound`]). A pair without rows in
    /// a block adds nothing (its H is zero there). The blocks keep round 0's U.
    fn moments(&self, outs: &[Out], r0: K) -> [K; MOMENT_POINTS] {
        let _s = crate::runtime::measure::span("m.router.moments");
        let (views, table_of) = (&self.views[..], &self.table_of);
        let cov = CovRound::new(self.gamma_c, self.r_u, &[r0]);
        let sums = self
            .occupied
            .par_iter()
            .enumerate()
            .with_min_len(64)
            .fold(
                || Box::new(Moments::zero()),
                |mut acc, (slot, &w)| {
                    let rows = self.rows(w);
                    let mut h = [zero(); 64];
                    for p in 0..self.nr {
                        let (view, rr) = (&views[table_of[p]], rows[table_of[p]]);
                        if rr.0 == rr.1 {
                            continue;
                        }
                        h_chunk(&self.eqs[p], view, rr, 64 * w, &mut h);
                        // SAFETY: block `slot` of table p (64 entries written by `first_message`), only read here.
                        let u = unsafe { &*(outs[p].ptr().add(64 * slot) as *const [K; 64]) };
                        extend_halves(&bind_first(&h, r0), &bind_first(u, r0), |he, ue| {
                            acc.add(he, ue)
                        });
                    }
                    let (mut h1, mut u1) = ([zero(); 32], [zero(); 32]);
                    cov.h(views, &rows[..views.len()], &mut h1);
                    cov.u.run(32 * w, &mut u1);
                    extend_halves(&h1, &u1, |he, ue| acc.add(he, ue));
                    acc
                },
            )
            .reduce(
                || Box::new(Moments::zero()),
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            );
        sums.values()
    }

    /// Round IN_BLOCK's message after r0 .. r4 (`point`): per occupied block, each routed pair's two values of H
    /// and of U with t0 .. t4 bound (U from the block's 64 entries, H from its rows) are written to the block's first
    /// four entries (H, then U: what [`TPhase::compact`] reads) and enter the message; the coverage pair's part comes
    /// from [`CovRound`].
    fn round_five(&self, outs: &[Out], point: &[K]) -> (K, K) {
        let _s = crate::runtime::measure::span("m.router.round5");
        let (views, table_of) = (&self.views[..], &self.table_of);
        let e: [K; 32] = eq_table(point).try_into().expect("five challenges");
        let cov = CovRound::new(self.gamma_c, self.r_u, point);
        self.occupied
            .par_iter()
            .enumerate()
            .with_min_len(64)
            .fold(
                || (zero(), zero()),
                |(mut x0, mut x2), (slot, &w)| {
                    let rows = self.rows(w);
                    let (y0, y2) = cov.msg(views, &rows[..views.len()], w);
                    x0 += y0;
                    x2 += y2;
                    for p in 0..self.nr {
                        let blk = outs[p].ptr();
                        // SAFETY: block `slot` of table p (64 entries written by `first_message`), read then written by
                        // this task only; the shared view ends before the writes.
                        let u = bind_five(&e, unsafe { &*(blk.add(64 * slot) as *const [K; 64]) });
                        let h = bind_five_rows(
                            &self.eqs[p],
                            &views[table_of[p]],
                            rows[table_of[p]],
                            &e,
                        );
                        x0 += h[0] * u[0];
                        x2 += (h[0] + h[1]) * (u[0] + u[1]);
                        for (i, x) in [h[0], h[1], u[0], u[1]].into_iter().enumerate() {
                            // SAFETY: as above.
                            unsafe { blk.add(64 * slot + i).write(x) };
                        }
                    }
                    (x0, x2)
                },
            )
            .reduce(|| (zero(), zero()), add_pair)
    }

    /// Round IN_BLOCK + 1: fold the blocks' last pairs (2 values per segment) by the last of `point` into compact
    /// tables (H, U per pair, one entry per block); empty blocks get U from the bit planes, the tail its U.
    fn compact(&self, outs: &[Out], point: &[K]) -> Tables {
        let (nr, blocks, slots, tail) = (self.nr, self.blocks, &self.slots, &self.tail);
        let r = *point.last().expect("a challenge");
        let mut compact = Tables::new(2 * self.np, blocks);
        let low_weights = ByteTables::new(&eq_table(point));
        let destinations: Vec<_> = (0..2 * nr).map(|p| compact.out(p)).collect();
        (0..blocks).into_par_iter().for_each_init(|| vec![crate::field::simd::Wide::zero(); nr], |sums, w| {
            if slots[w].is_none() && !tail.contains(&w) {
                self.gen.folded_chunk(w, &low_weights, &self.weights, sums);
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
            cov.h(&self.views, &self.rows(w)[..self.views.len()], &mut h);
            h[0]
        });
        compact.fill(2 * nr + 1, |w| cov.u.at(w));
        // SAFETY: every table was filled above.
        unsafe { compact.written() };
        compact
    }
}

/// The message (c0, c2) of in-block round `digit` + 1 from the [`TPhase::moments`], with rs = r1 .. r_digit the
/// in-block challenges bound since: a bound digit weighs the moments at (0, 1, ∞) by (1 + r, r, r + r²) (the
/// product of two multilinear factors at r), a free one by (1, 1, 0) (a sum over its Boolean values); the round's
/// own digit 0 gives c0 and ∞ gives c2. The broadcast stage's grid rounds use the same expansion with eq weights on
/// the free digits.
fn moment_message(m: &[K; MOMENT_POINTS], digit: usize, rs: &[K]) -> (K, K) {
    let weights: [[K; 3]; MOMENT_ROUNDS] = std::array::from_fn(|k| match k.cmp(&digit) {
        std::cmp::Ordering::Less => [one() + rs[k], rs[k], rs[k] + rs[k] * rs[k]],
        std::cmp::Ordering::Greater => [one(), one(), zero()],
        std::cmp::Ordering::Equal => [one(); 3],
    });
    let (mut c0, mut c2) = (zero(), zero());
    for (at, &v) in m.iter().enumerate() {
        let (mut term, mut x, mut own) = (v, at, 0);
        for (k, w) in weights.iter().enumerate() {
            let d = x % 3;
            x /= 3;
            if k == digit {
                own = d;
            } else {
                term *= w[d];
            }
        }
        match own {
            0 => c0 += term,
            2 => c2 += term,
            _ => {}
        }
    }
    (c0, c2)
}

/// The Router's t phase Σ_t Σ_r H_r(t) U_r(t), one round at a time: DL-B's companion in the joint rounds (R3,
/// [`crate::subprotocols::dl::Companion`]). It holds the current round's message (c0, c2) on the running claim (c1 =
/// claim + c2); binding the round's challenge computes the next message, which is the round's work.
///
/// For a non-decreasing τ (the fused phase, [`TPhase`]), the first six rounds only touch the occupied 64-cycle blocks,
/// those holding an M row of any table. At that point, the bit planes give the folded U in each empty block. The
/// remaining rounds run on the compact tables for all blocks. The coverage pair has no table until then. Its U is an
/// eq and its H comes from the rows ([`CovRound`]). Messages and challenges agree with [`product_rounds`] on the full
/// tables, which a trace below 2^7 cycles runs ([`TRounds::dense`]).
///
/// Round 0 stores U_r of the occupied blocks (block w at entries 64 slot .. 64 slot + 63). The message pairs of rounds
/// 1 ..= IN_BLOCK lie inside a block. Rounds 1 ..= MOMENT_ROUNDS come from one read-only pass after r0 (H regenerated
/// from its rows): the moments of the block products over the grid {0, 1, ∞}^4 of t1 .. t4, which give each round's
/// message once its challenges are known ([`moment_message`]), with no pass in between. After r4, one pass binds t0 ..
/// t4 in each block, H from its rows and U from its 64 values, for round IN_BLOCK's message, and writes the two values
/// of each to the block's first four entries; [`TPhase::compact`] binds the last in-block variable and moves the values
/// to compact tables for the remaining rounds ([`Folds`]). No table is allocated for the in-block rounds.
pub(super) struct TRounds<'a> {
    claim: K,
    /// The challenges bound so far.
    point: Vec<K>,
    msg: (K, K),
    /// Rounds not yet bound.
    left: usize,
    step: Step<'a>,
    /// The phase timers ([`crate::runtime::measure::span`]), open from one round to a later one as on a single
    /// thread: `m.router.t` over the rounds and, in the fused phase, `m.router.t1` over the in-block rounds, then
    /// `m.router.trest` over the rest. Both close with the last round's binding.
    spans: [Option<crate::runtime::measure::Span>; 2],
}

/// The round whose message [`TRounds`] holds.
enum Step<'a> {
    /// Round 0 of the fused phase.
    First(Fused<'a>),
    /// In-block round `digit` + 1, from round 0's moments.
    Moments(Fused<'a>, Box<[K; MOMENT_POINTS]>, usize),
    /// Round IN_BLOCK (round five's pass).
    Five(Fused<'a>),
    /// A round on the compact (or, below 2^7 cycles, the full) tables.
    Folds(Folds),
    /// Between two steps of [`TRounds::bind`].
    Moving,
}

/// The fused phase before its compact tables: the phase, and U of its occupied blocks (`u`, written through `outs`).
struct Fused<'a> {
    phase: TPhase<'a>,
    u: Vec<Vec<K>>,
    outs: Vec<Out>,
}

impl<'a> TRounds<'a> {
    /// The fused phase over 2^n cycles on `claim`, at round 0.
    fn fused(phase: TPhase<'a>, n: usize, claim: K) -> Self {
        let stored_len = 64 * phase.occupied.len();
        let mut u: Vec<Vec<K>> = (0..phase.nr).map(|_| crate::runtime::pool::storage::<K>(stored_len)).collect();
        let msg = phase.first_message(&mut u);
        let outs = u.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
        let spans = [Some(crate::runtime::measure::span("m.router.t")), None];
        TRounds { claim, point: Vec::with_capacity(n), msg, left: n, step: Step::First(Fused { phase, u, outs }), spans }
    }

    /// The dense rounds of [`product_rounds`] on `pairs` (2^n entries each) on `claim`, at round 0.
    fn dense(pairs: Vec<(Vec<K>, Vec<K>)>, n: usize, claim: K) -> Self {
        let spans = [Some(crate::runtime::measure::span("m.router.t")), None];
        let (tables, msg) = product_tables(pairs, n);
        TRounds { claim, point: Vec::with_capacity(n), msg, left: n, step: Step::Folds(Folds::new(vec![tables])), spans }
    }

    /// The current round's message as a transcript gets it, (c0, c2).
    fn message(&self) -> [K; 2] {
        [self.msg.0, self.msg.1]
    }

    /// Binds the current round's challenge: the next claim, then the next round's message.
    fn bind(&mut self, r: K) {
        assert!(self.left > 0, "the t phase's rounds are all bound");
        let (c0, c2) = self.msg;
        let c1 = self.claim + c2;
        self.claim = c0 + r * (c1 + r * c2);
        self.point.push(r);
        self.left -= 1;
        let rs = &self.point;
        let (step, msg) = match std::mem::replace(&mut self.step, Step::Moving) {
            Step::First(f) => {
                self.spans[1] = Some(crate::runtime::measure::span("m.router.t1"));
                let moments = Box::new(f.phase.moments(&f.outs, r));
                let msg = moment_message(&moments, 0, &rs[1..]);
                (Step::Moments(f, moments, 0), msg)
            }
            Step::Moments(f, moments, digit) if digit + 1 < MOMENT_ROUNDS => {
                let msg = moment_message(&moments, digit + 1, &rs[1..]);
                (Step::Moments(f, moments, digit + 1), msg)
            }
            Step::Moments(f, _, _) => {
                let msg = f.phase.round_five(&f.outs, rs);
                (Step::Five(f), msg)
            }
            Step::Five(f) => {
                let compact = f.phase.compact(&f.outs, rs);
                for v in f.u {
                    crate::runtime::pool::give(v);
                }
                drop(self.spans[1].take());
                self.spans[1] = Some(crate::runtime::measure::span("m.router.trest"));
                let blocks = f.phase.blocks;
                let first = (0..f.phase.np).map(|p| pair_msg(compact.table(2 * p), compact.table(2 * p + 1), blocks)).fold((zero(), zero()), add_pair);
                assert_eq!(compact.len, 1 << self.left, "the compact tables hold the rounds after the in-block ones");
                (Step::Folds(Folds::new(vec![compact])), first)
            }
            Step::Folds(mut folds) => {
                let msg = folds.fold(r);
                (Step::Folds(folds), msg)
            }
            Step::Moving => unreachable!("a step in progress"),
        };
        self.step = step;
        self.msg = msg;
        if self.left == 0 {
            drop(self.spans[1].take());
            drop(self.spans[0].take());
        }
    }
}

impl crate::subprotocols::dl::Companion for TRounds<'_> {
    /// (r_t, e_t): the point and the final claim.
    type Out = (Vec<K>, K);
    const GRIND: u32 = G_T;

    fn message(&self) -> Vec<K> {
        TRounds::message(self).to_vec()
    }

    fn bind(&mut self, r: K) {
        TRounds::bind(self, r)
    }

    fn finish(self) -> (Vec<K>, K) {
        assert_eq!(self.left, 0, "the t phase's rounds are not all bound");
        (self.point, self.claim)
    }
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
// The portable chunk loop accumulates into the fold state; the x86-64 path returns before it.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"), allow(unused_mut))]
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
            |(mut x0, mut x2), (c, (oa, ob))| {
                let (sa, sb) = (&a[2 * c * CH..], &b[2 * c * CH..]);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
                {
                    // SAFETY: oa, ob are this chunk of the destinations (16-byte aligned K), sa, sb
                    // hold 2 oa.len() elements; the task fences below.
                    let (y0, y2) = unsafe { super::fold_x86::fold_pair_chunk(sa, sb, oa.as_mut_ptr() as *mut K, ob.as_mut_ptr() as *mut K, oa.len(), r, nt) };
                    if nt {
                        stream_fence();
                    }
                    return (x0 + y0, x2 + y2);
                }
                #[allow(unreachable_code)]
                for j in 0..oa.len() / 2 {
                    let i = 4 * j;
                    let a0 = sa[i] + r * (sa[i] + sa[i + 1]);
                    let a1 = sa[i + 2] + r * (sa[i + 2] + sa[i + 3]);
                    let b0 = sb[i] + r * (sb[i] + sb[i + 1]);
                    let b1 = sb[i + 2] + r * (sb[i + 2] + sb[i + 3]);
                    if nt {
                        // SAFETY: the four entries lie in this chunk of the destinations (16-byte
                        // aligned K); the task fences below.
                        unsafe {
                            stream(oa.as_mut_ptr().add(2 * j) as *mut K, a0);
                            stream(oa.as_mut_ptr().add(2 * j + 1) as *mut K, a1);
                            stream(ob.as_mut_ptr().add(2 * j) as *mut K, b0);
                            stream(ob.as_mut_ptr().add(2 * j + 1) as *mut K, b1);
                        }
                    } else {
                        oa[2 * j].write(a0);
                        oa[2 * j + 1].write(a1);
                        ob[2 * j].write(b0);
                        ob[2 * j + 1].write(b1);
                    }
                    x0 += a0 * b0;
                    x2 += (a0 + a1) * (b0 + b1);
                }
                if nt {
                    stream_fence();
                }
                (x0, x2)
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
    let (t, first) = product_tables(pairs, rounds);
    rounds_from(tr, vec![t], claim, first, rounds, grind)
}

/// [`product_rounds`]' tables (every pair in one buffer) and their first message.
fn product_tables(pairs: Vec<(Vec<K>, Vec<K>)>, rounds: usize) -> (Tables, (K, K)) {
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
    (t, first)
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
/// whose first message (c0, c2) is known ([`Folds`]).
fn rounds_from<P: ProverTr>(tr: &mut P, cur: Vec<Tables>, mut claim: K, first: (K, K), rounds: usize, grind: u32) -> (Vec<K>, K, Vec<(K, K)>) {
    assert!(cur.iter().all(|t| t.len == 1usize << rounds && t.count % 2 == 0));
    let mut folds = Folds::new(cur);
    let (mut c0, mut c2) = first;
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        (c0, c2) = folds.fold(r);
    }
    (point, claim, folds.finals())
}

/// Groups of tables (pairs 2p, 2p + 1 of each group) of equal length, bound one variable a round: each round folds every
/// pair into one new buffer (half as long), and the folded buffers go back to the table pool for the next round's
/// buffer.
struct Folds {
    cur: Vec<Tables>,
    /// Tables over all groups.
    count: usize,
}

impl Folds {
    fn new(cur: Vec<Tables>) -> Self {
        let count = cur.iter().map(|t| t.count).sum();
        Folds { cur, count }
    }

    /// Folds every pair by r; returns the next round's message (c0, c2) (zero once the tables hold one entry).
    fn fold(&mut self, r: K) -> (K, K) {
        let half = self.cur[0].len / 2;
        let mut next = Tables::new(self.count, half);
        let pairs: Vec<(&[K], &[K])> = self.cur.iter().flat_map(|t| (0..t.count / 2).map(move |p| (t.table(2 * p), t.table(2 * p + 1)))).collect();
        let msg = pairs
            .iter()
            .enumerate()
            .map(|(p, (a, b))| {
                let (da, db) = (next.out(2 * p), next.out(2 * p + 1));
                // SAFETY: tables 2p and 2p + 1 of the new buffer (half entries each, inside its
                // capacity), written only here.
                let (da, db) = unsafe { (std::slice::from_raw_parts_mut(da.ptr() as *mut MaybeUninit<K>, half), std::slice::from_raw_parts_mut(db.ptr() as *mut MaybeUninit<K>, half)) };
                fold_pair_msg(a, b, da, db, r)
            })
            .fold((zero(), zero()), add_pair);
        drop(pairs);
        // SAFETY: every table of the new buffer was folded into above.
        unsafe { next.written() };
        self.cur = vec![next];
        msg
    }

    /// Each pair's two values, once the tables hold one entry.
    fn finals(&self) -> Vec<(K, K)> {
        let t = &self.cur[0];
        (0..self.count / 2).map(|p| (t.table(2 * p)[0], t.table(2 * p + 1)[0])).collect()
    }
}

/// The Router's t phase (M7 step 2) for the batching coefficients `gamma_all`, at its first round: DL-B's companion,
/// which runs its n rounds in lockstep with DL-B's (R3, [`TRounds`]) and gives (r_t, e_t). With a pair table (bitz.md
/// M16) each row point belongs to one table and H reads that table's τ; the coverage pair's H counts the slots of both
/// tables.
#[allow(clippy::too_many_arguments)]
pub(super) fn router_t_rounds<'a>(c: &Circuit, planes: &'a Planes, tabs: RouterTables<'a>, n: usize, claims: &[Claim], mcov: &'a Claim, gamma_all: &[K]) -> Result<TRounds<'a>> {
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
        TRounds::fused(TPhase::new(planes, &blocks, weights, &points, (gamma_c, r_u), views, n), n, claim0)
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
        TRounds::dense(pairs, n, claim0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    /// One fold of a segment by r: x[2j] + r (x[2j] + x[2j + 1]).
    fn fold(x: &[K], r: K) -> Vec<K> {
        x.chunks_exact(2)
            .map(|p| p[0] + r * (p[0] + p[1]))
            .collect()
    }

    /// A round's message on the pairs' current values: (Σ_j h(2j) u(2j), Σ_j (h(2j) + h(2j + 1)) (u(2j) + u(2j + 1))).
    fn message(pairs: &[(Vec<K>, Vec<K>)]) -> (K, K) {
        pairs.iter().fold((zero(), zero()), |acc, (h, u)| {
            h.chunks_exact(2)
                .zip(u.chunks_exact(2))
                .fold(acc, |(x0, x2), (h, u)| {
                    (x0 + h[0] * u[0], x2 + (h[0] + h[1]) * (u[0] + u[1]))
                })
        })
    }

    /// The per-block work of the in-block rounds against the folds it replaces, on one block and several: routed
    /// pairs of 64 values of H and U (one with H zero, which the moments skip as a pair without rows), and
    /// coverage-style pairs given by their 32 values after round 0. Rounds 1 ..= 4 from the moments (every moment
    /// accumulator, partial sums merged) against the messages after the folds by r0 .. r3; round five's values and
    /// message against the folds by r0 .. r4.
    #[test]
    fn moments_and_round_five_match_the_folds() {
        let mut rng = TestRng(0x6d0e_5eed);
        for blocks in [1usize, 3, 7] {
            let r = rng.ks(IN_BLOCK);
            let routed: Vec<(Vec<K>, Vec<K>)> = (0..3 * blocks)
                .map(|i| {
                    (
                        if i % 3 == 1 {
                            vec![zero(); 64]
                        } else {
                            rng.ks(64)
                        },
                        rng.ks(64),
                    )
                })
                .collect();
            let coverage: Vec<(Vec<K>, Vec<K>)> =
                (0..blocks).map(|_| (rng.ks(32), rng.ks(32))).collect();
            let mut cur: Vec<(Vec<K>, Vec<K>)> = routed
                .iter()
                .map(|(h, u)| (fold(h, r[0]), fold(u, r[0])))
                .chain(coverage.iter().cloned())
                .collect();
            let mut want = Vec::new();
            for &rk in &r[1..] {
                want.push(message(&cur));
                cur = cur
                    .iter()
                    .map(|(h, u)| (fold(h, rk), fold(u, rk)))
                    .collect();
            }

            // Two partial sums per accumulator kind, merged below.
            let mut scalar = [ScalarMoments::zero(); 2];
            #[cfg(zmm)]
            let mut lanes = [LaneMoments::zero(); 2];
            let bound = routed
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 3 != 1)
                .map(|(_, (h, u))| {
                    (
                        bind_first(h[..].try_into().unwrap(), r[0]),
                        bind_first(u[..].try_into().unwrap(), r[0]),
                    )
                });
            let bound: Vec<([K; 32], [K; 32])> = bound
                .chain(
                    coverage
                        .iter()
                        .map(|(h, u)| (h[..].try_into().unwrap(), u[..].try_into().unwrap())),
                )
                .collect();
            for (i, (h1, u1)) in bound.iter().enumerate() {
                let part = usize::from(i >= bound.len() / 2);
                extend_halves(h1, u1, |he, ue| {
                    scalar[part].add(he, ue);
                    #[cfg(zmm)]
                    lanes[part].add(he, ue);
                });
            }
            let [mut m, rest] = scalar;
            m.merge(&rest);
            let m = m.values();
            #[cfg(zmm)]
            {
                let [mut l, rest] = lanes;
                l.merge(&rest);
                assert_eq!(l.values(), m, "blocks={blocks}: lane and scalar moments");
            }
            for digit in 0..MOMENT_ROUNDS {
                assert_eq!(
                    moment_message(&m, digit, &r[1..=digit]),
                    want[digit],
                    "blocks={blocks} round {}",
                    digit + 1
                );
            }

            let e: [K; 32] = eq_table(&r).try_into().unwrap();
            let mut got = (zero(), zero());
            for (i, (h, u)) in routed.iter().enumerate() {
                let (h5, u5) = (
                    bind_five(&e, h[..].try_into().unwrap()),
                    bind_five(&e, u[..].try_into().unwrap()),
                );
                assert_eq!(
                    (&h5[..], &u5[..]),
                    (&cur[i].0[..], &cur[i].1[..]),
                    "blocks={blocks} pair {i}"
                );
                got = add_pair(got, (h5[0] * u5[0], (h5[0] + h5[1]) * (u5[0] + u5[1])));
            }
            got = add_pair(got, message(&cur[routed.len()..]));
            assert_eq!(got, message(&cur), "blocks={blocks} round 5");
        }
    }

    /// H of a block with t0 .. t4 bound, from its rows, against binding its 64 values: rows in cycle order and in
    /// another order (the pair table's index), in the first block and a later one.
    #[test]
    fn round_five_rows_match_the_values() {
        let mut rng = TestRng(0x40b5_f1fe);
        for (block, sorted_rows) in [(0usize, true), (5, true), (5, false)] {
            let mut tau: Vec<u32> = (0..16)
                .map(|_| (64 * block) as u32 + (rng.next_u64() % 64) as u32)
                .collect();
            if sorted_rows {
                tau.sort_unstable();
            }
            let view = RowView::new(&tau);
            let weight = RowWeight::Eq(SplitEq::new(&rng.ks(4)));
            let mut h = [zero(); 64];
            h_chunk(&weight, &view, (0, 16), 64 * block, &mut h);
            let e: [K; 32] = eq_table(&rng.ks(IN_BLOCK)).try_into().unwrap();
            assert_eq!(
                bind_five_rows(&weight, &view, (0, 16), &e),
                bind_five(&e, &h),
                "block {block} sorted {sorted_rows}"
            );
        }
    }

    /// A run of a split eq against its entries, with a low table shorter than the run and at least as long.
    #[test]
    fn split_eq_runs_match_the_entries() {
        let mut rng = TestRng(0x5b1e_7e0a);
        for vars in [5usize, 9, 10, 11, 14] {
            let e = SplitEq::new(&rng.ks(vars));
            for len in [4usize, 32] {
                let starts = [
                    0,
                    len,
                    (1 << vars) - len,
                    len * (rng.next_u64() as usize % ((1 << vars) / len)),
                ];
                for x0 in starts.into_iter().filter(|&x0| x0 + len <= 1 << vars) {
                    let mut out = vec![zero(); len];
                    e.run(x0, &mut out);
                    assert_eq!(
                        out,
                        (x0..x0 + len).map(|x| e.at(x)).collect::<Vec<_>>(),
                        "vars={vars} len={len} x0={x0}"
                    );
                }
            }
        }
    }

    /// Records the messages; its challenges come from a fixed stream, whatever is sent.
    struct Recorder {
        sent: Vec<Vec<K>>,
        rng: TestRng,
    }

    impl ProverTr for Recorder {
        fn send(&mut self, v: &[K]) {
            self.sent.push(v.to_vec());
        }
        fn challenge(&mut self) -> K {
            self.rng.k()
        }
        fn grind(&mut self, _bits: u32) {}
    }

    /// The t phase's rounds alone on `tr`, without grinding: the messages and challenges of the joint rounds' companion.
    fn drive(tr: &mut impl ProverTr, mut t: TRounds) -> (Vec<K>, K) {
        while t.left > 0 {
            let r = crate::protocol::prove_compressed_round(tr, &t.message(), 0);
            t.bind(r);
        }
        crate::subprotocols::dl::Companion::finish(t)
    }

    /// Source blocks (column base, width) of the planes below, and their column count.
    const SOURCES: [(usize, usize); 3] = [(0, 64), (70, 20), (95, 33)];
    const Z_COLS: usize = 130;

    /// The fused t phase against the dense rounds on the full tables (U from [`u_tables`], H from [`h_table`], the
    /// coverage pair's H over every table) for random planes whose chunks from `tail` on repeat one chunk of
    /// constant words: every message, the challenges and the final claim.
    fn check_fused(
        rng: &mut TestRng,
        n: usize,
        taus: &[Vec<u32>],
        points: &[(usize, Vec<K>)],
        tail: usize,
    ) {
        let words = (1usize << n) / 64;
        let fill: Vec<u64> = (0..Z_COLS)
            .map(|_| if rng.next_u64() & 1 == 1 { u64::MAX } else { 0 })
            .collect();
        let chunk: Vec<u64> = (0..words)
            .flat_map(|w| {
                if w >= tail {
                    fill.clone()
                } else {
                    (0..Z_COLS).map(|_| rng.next_u64()).collect()
                }
            })
            .collect();
        let planes = Planes::dense(Z_COLS, words, chunk);
        let ncols: usize = SOURCES.iter().map(|b| b.1).sum();
        let weights: Vec<Vec<K>> = points.iter().map(|_| rng.ks(ncols)).collect();
        let (gamma_c, r_u, claim, seed) = (rng.k(), rng.ks(n), rng.k(), rng.next_u64() | 1);
        let pts: Vec<(usize, &[K])> = points.iter().map(|(t, r)| (*t, &r[..])).collect();
        let views: Vec<RowView> = taus.iter().map(|t| RowView::new(t)).collect();
        let mut fused = Recorder {
            sent: Vec::new(),
            rng: TestRng(seed),
        };
        let got = drive(&mut fused, TRounds::fused(TPhase::new(&planes, &SOURCES, weights.clone(), &pts, (gamma_c, &r_u), views, n), n, claim));

        let t_len = 1usize << n;
        let mut u = u_tables(&planes, &SOURCES, &weights, t_len);
        let mut pairs: Vec<(Vec<K>, Vec<K>)> = Vec::new();
        for (p, (table, r)) in points.iter().enumerate() {
            let tau = &taus[*table];
            pairs.push((
                h_table(&RowWeight::Eq(SplitEq::new(r)), tau, t_len, sorted(tau)).unwrap(),
                std::mem::take(&mut u[p]),
            ));
        }
        let mut hc = vec![zero(); t_len];
        for tau in taus {
            for (a, b) in hc
                .iter_mut()
                .zip(h_table(&RowWeight::One, tau, t_len, sorted(tau)).unwrap())
            {
                *a += b;
            }
        }
        let cov = cov_eq(gamma_c, &r_u, &[]);
        pairs.push((hc, (0..t_len).map(|t| cov.at(t)).collect()));
        let mut dense = Recorder {
            sent: Vec::new(),
            rng: TestRng(seed),
        };
        let (r_t, e_t, _) = product_rounds(&mut dense, pairs, claim, n, 0);

        assert_eq!((fused.sent.len(), dense.sent.len()), (n, n));
        for (k, (a, b)) in fused.sent.iter().zip(&dense.sent).enumerate() {
            assert_eq!(a, b, "n={n} round {k}");
        }
        assert_eq!(got, (r_t, e_t), "n={n}");
    }

    /// `len` row cycles in the given 64-cycle blocks (random positions, repeats allowed), ascending or not.
    fn taus_in(rng: &mut TestRng, len: usize, blocks: &[usize], ascending: bool) -> Vec<u32> {
        let mut tau: Vec<u32> = (0..len)
            .map(|_| {
                (64 * blocks[rng.next_u64() as usize % blocks.len()]) as u32
                    + (rng.next_u64() % 64) as u32
            })
            .collect();
        if ascending {
            tau.sort_unstable();
        }
        tau
    }

    /// The fused t phase (moments for rounds 1 ..= 4, round five's pass, the compact tables) gives the dense rounds'
    /// messages: blocks without rows between occupied ones, a pair table in another order, a row-free constant tail,
    /// a tail whose last chunk holds the padding rows at T − 1, a single occupied block and a single table, and enough
    /// occupied blocks that the moments and round-five passes split into tasks and merge their sums.
    #[test]
    fn fused_t_phase_matches_the_dense_rounds() {
        let mut rng = TestRng(0x7f05_ed00);
        // Two tables over 8 blocks: rows in blocks 0, 1, 3 and 4; blocks 2 and 5 empty; chunks 6 and 7 a row-free tail.
        let taus = vec![
            taus_in(&mut rng, 64, &[0, 1, 3], true),
            taus_in(&mut rng, 128, &[0, 3, 4], false),
        ];
        let points = vec![(0, rng.ks(6)), (1, rng.ks(7)), (1, rng.ks(7))];
        check_fused(&mut rng, 9, &taus, &points, 6);
        // The padding rows at T − 1 in the last chunk of a constant tail (chunks 5 .. 7).
        let mut single = taus_in(&mut rng, 60, &[0, 2], true);
        single.extend([511; 4]);
        let taus = vec![single, taus_in(&mut rng, 128, &[1, 2, 3], false)];
        check_fused(&mut rng, 9, &taus, &points, 5);
        // One table with rows in one block of two, no tail.
        let taus = vec![taus_in(&mut rng, 32, &[0], true)];
        let points = vec![(0, rng.ks(5)), (0, rng.ks(5))];
        check_fused(&mut rng, 7, &taus, &points, 2);
        // Many blocks, half of them occupied, five routed points (two groups of U tables).
        let occupied: Vec<usize> = (0..56).filter(|b| b % 2 == 0 || b % 7 == 3).collect();
        let taus = vec![
            taus_in(&mut rng, 512, &occupied, true),
            taus_in(&mut rng, 1024, &occupied[3..], false),
        ];
        let points: Vec<(usize, Vec<K>)> = (0..5)
            .map(|p| {
                if p < 2 {
                    (0, rng.ks(9))
                } else {
                    (1, rng.ks(10))
                }
            })
            .collect();
        check_fused(&mut rng, 12, &taus, &points, 60);
        // 144 occupied blocks of 256, more than twice the passes' minimum task length (64); blocks 0, 1, 2, 4 and 6
        // with rows of the first table only; a row-free constant tail from block 248.
        let occupied: Vec<usize> = (0..240).filter(|b| b % 2 == 0 || b % 5 == 1).collect();
        assert_eq!(occupied.len(), 144);
        let taus = vec![
            taus_in(&mut rng, 2048, &occupied, true),
            taus_in(&mut rng, 4096, &occupied[5..], false),
        ];
        let points = vec![(0, rng.ks(11)), (1, rng.ks(12)), (1, rng.ks(12))];
        check_fused(&mut rng, 14, &taus, &points, 248);
    }
}
