//! RAM Twist (README 5.7): K = 2^L words; direct address ramaddr (L bits), RA(k, t) =
//! eq(k, ramaddr(t)). Each cycle reads at ramaddr, then adds Inc_ram there (zero without a store).
//!
//! M0 is the public initial memory (sparse public words and the public input window, evaluated by
//! the verifier from an explicit list) plus the private input window, words 528..543 = 33*16 + w,
//! which contributes eq(r_k[4..L], 33) PI~(nu, r_k[0..4]): the prover sends PI~(nu, r_k[0..4]) and
//! it becomes a Mosaic claim on PI.
//!
//! Input claims (`inputs`, read in this order; the Routers absorbed their values):
//!   0. ramrv at the load Router's point (rho1_o ‖ rho1_t)  — Poly::Virtual(Segment::RamRv)
//!   1. ramrv at the store Router's point (rho2_o ‖ rho2_t) — Poly::Virtual(Segment::RamRv)
//!
//! Points are (6 word variables, n cycle variables); gamma_i batches claim i - 1.
//!
//! Proof layout:
//! 1. gamma_1, gamma_2; n cycle rounds (degree 3), L address rounds (degree 2); the prover sends
//!    Val_rho1(r_k, r_t), Val_rho2(r_k, r_t), RA(r_k, r_t), then PI~(rho1_o, r_k[0..4]),
//!    PI~(rho2_o, r_k[0..4]).
//! 2. beta_1, beta_2; n Val-evaluation rounds (degree 3); the prover sends RA(r_k, r'),
//!    Inc_ram(rho1_o, r'), Inc_ram(rho2_o, r').
//!
//! Prover memory (jolt.md J6.5's prover obligations, J4a-p): no table has 2^L entries. M0 is the
//! list of its nonzero words ([`sparse_m0`]); the replay keys its tables by any u32 word index,
//! 2^32 - 1 included, and works on O(T) tables ([`replay`]); live cells are a bitmap over the
//! cycles, not over the cells; the address rounds run on the support and evaluate public masks at
//! untouched siblings ([`address_rounds`], [`PartialMle`]); the Val evaluation's eq(r_k, .) is
//! factored ([`super::EqSplit`]). The prover runs at any L <= [`MAX_L`] ([`prove_bits`]); the RV64IMAC protocol's
//! circuits have L <= 30.

use super::sparse::{cycle_rounds_from, Layout, Level, Meta, MultiFold, Sink, Source, TailRow};
use super::{
    eq_int, prove_val_eval_tail, split_point, verify_val_eval, Phases, TwistOutput, ValEval, WordFold, ADDRESS_LOSS,
    CYCLE_LOSS, GAMMA_LOSS, WORD_VARS,
};
use crate::circuit::Circuit;
use crate::columns::{roles, Component};
use crate::eq::{eq_eval, eq_table};
use crate::exec::{Init, TraceColumns, PRIVATE_INPUT};
use crate::protocol::{
    grind_bits, one, prove_round, verify_rounds, zero, Claim, EqAddrClaim, Error, Poly, ProverTr, Result, Segment,
    VerifierTr, K,
};
use rayon::prelude::*;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// The largest L the prover runs at: ramaddr is a u32 word index (kind 1's L_hi, J14).
pub const MAX_L: usize = 32;

/// The private input window: words 33*16 .. 33*16 + 15 (byte 4224, eei.md).
const _: () = assert!(PRIVATE_BLOCK == 33);
pub const WINDOW_VARS: usize = 4;
pub const PRIVATE_BLOCK: u64 = PRIVATE_INPUT >> (3 + WINDOW_VARS);
pub const PRIVATE_WORDS: std::ops::Range<u64> = PRIVATE_BLOCK << WINDOW_VARS..(PRIVATE_BLOCK + 1) << WINDOW_VARS;

/// Output: Mosaic claims [PI(rho1_o ‖ r_k[0..4]), PI(rho2_o ‖ r_k[0..4]), Inc_ram(rho1_o ‖ r'),
/// Inc_ram(rho2_o ‖ r')] and address claims [RA(r_t), RA(r')] on the L ramaddr bits, rho = r_k.
pub type RamOut = TwistOutput;

/// The public part of M0 for an EEI initial state: every initial word outside the private window
/// (public input window and public words), as (word index, value) ascending.
pub fn public_memory(init: &Init) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = init.memory.iter().copied().filter(|(k, _)| !PRIVATE_WORDS.contains(k)).collect();
    v.sort_unstable();
    v
}

/// The 16 private-window words (528..543) of an EEI initial state.
pub fn private_window(init: &Init) -> [u64; 16] {
    let mut w = [0u64; 16];
    for &(k, v) in &init.memory {
        if PRIVATE_WORDS.contains(&k) {
            w[(k - PRIVATE_WORDS.start) as usize] = v;
        }
    }
    w
}

/// z columns of the committed ramaddr bits, low bit first: L of them, 10 <= L <= 30.
pub(crate) fn ramaddr_bits(c: &Circuit) -> Option<Vec<usize>> {
    c.segments.get(roles::RAMADDR).filter(|v| (WINDOW_VARS + 6..=30).contains(&v.len())).cloned()
}

/// A public memory list is strictly ascending, below 2^L and outside the private window.
fn canonical_public(l: usize, public: &[(u64, u64)]) -> bool {
    public.iter().all(|&(k, _)| k >> l == 0 && !PRIVATE_WORDS.contains(&k))
        && public.windows(2).all(|w| w[0].0 < w[1].0)
}

/// The input claims' points (rho1_o, rho1_t, rho2_o, rho2_t) and values, in the order of the
/// module documentation, after checking owners and shapes.
fn parse(inputs: &[Claim]) -> Result<([&[K]; 4], [K; 2])> {
    let ok = inputs.len() == 2
        && inputs.iter().all(|c| c.poly == Poly::Virtual(Segment::RamRv))
        && inputs[0].point.len() > WORD_VARS
        && inputs[1].point.len() == inputs[0].point.len();
    if !ok {
        return Err(Error::Reject("RAM Twist input claims"));
    }
    let (o1, t1) = split_point(&inputs[0].point);
    let (o2, t2) = split_point(&inputs[1].point);
    Ok(([o1, t1, o2, t2], [inputs[0].value, inputs[1].value]))
}

/// Public M0_nu(r_k) = sum over a canonical public list of eq(r_k, k) fold_nu(value), in
/// O(#words (L + 64)).
pub fn public_m0_eval(r_k: &[K], nu: &[K], public: &[(u64, u64)]) -> K {
    let eq_nu = eq_table(nu);
    public.iter().fold(zero(), |acc, &(k, v)| {
        let fold = (0..64).filter(|o| (v >> o) & 1 == 1).fold(zero(), |a, o| a + eq_nu[o]);
        acc + eq_int(r_k, k) * fold
    })
}

/// eq(r_k[4..L], 33): the private window's selector.
fn window_eq(r_k: &[K]) -> K {
    eq_int(&r_k[WINDOW_VARS..], PRIVATE_BLOCK)
}

/// Read-checking values sent at (r_k, r_t), and the PI values at r_k[0..4].
struct Opened {
    val: [K; 2],
    ra: K,
    pi: [K; 2],
}

fn output(bits: &[usize], pts: [&[K]; 4], r_t: Vec<K>, r_k: Vec<K>, o: &Opened, ve: ValEval) -> RamOut {
    let [rho1_o, _, rho2_o, _] = pts;
    let claim = |c: Component, nu: &[K], r: &[K], value: K| Claim { poly: Poly::Committed(c), point: [nu, r].concat(), value };
    let window = &r_k[..WINDOW_VARS];
    let addr = |point: &[K], value: K| EqAddrClaim { bits: bits.to_vec(), rho: r_k.clone(), point: point.to_vec(), value };
    TwistOutput {
        mosaic: vec![
            claim(Component::Pi, rho1_o, window, o.pi[0]),
            claim(Component::Pi, rho2_o, window, o.pi[1]),
            claim(Component::IncRam, rho1_o, &ve.r_val, ve.inc[0]),
            claim(Component::IncRam, rho2_o, &ve.r_val, ve.inc[1]),
        ],
        addr: vec![addr(&r_t, o.ra), addr(&ve.r_val, ve.addr)],
        val: o.val.to_vec(),
        r_t,
        r_k,
        r_val: ve.r_val,
    }
}

/// M0 as its nonzero words (word index, value), strictly ascending: the public list (canonical, so
/// outside the private window) and the private window's words. The prover never holds M0 densely
/// (J6.5: 32 GiB at L = 32).
fn sparse_m0(public: &[(u64, u64)], private: &[u64; 16]) -> Vec<(u64, u64)> {
    let mut m0: Vec<(u64, u64)> = public.iter().copied().chain(PRIVATE_WORDS.zip(private.iter().copied())).filter(|w| w.1 != 0).collect();
    m0.sort_unstable();
    m0
}

/// The word at addr[u] before every cycle u, from M0 and the increments alone (never the read
/// values), and the bitmap over the cycles of those whose cell is live: nonzero in M0 or given a
/// nonzero increment by some cycle. `m0` holds M0's nonzero words, ascending ([`sparse_m0`]).
///
/// Every table is O(T), whatever L (J6.5). Chunks of cycles replay their own increments over the
/// distinct addresses they touch (in-chunk XOR prefixes). The chunks' (address, net increment)
/// entries, sorted by address and then by chunk, form one run per address; a pass over a run from
/// the address's M0 word gives each of its chunks the word at the chunk's start, and tells whether
/// the cell is live.
pub(crate) fn replay(m0: &[(u64, u64)], addr: &[u32], inc: &[u64]) -> (Vec<u64>, Vec<u64>) {
    const CH: usize = 1 << 13;
    const SLOTS: usize = 2 * CH;
    // A free slot of a chunk's table. A chunk touches at most CH addresses, so an index into its
    // lists is below CH and never EMPTY; every u32 is a key, word 2^32 - 1 at L = 32 included
    // (RV64IMAC keyed by address + 1 in a u32, which wraps there).
    const EMPTY: u16 = u16::MAX;
    const _: () = assert!(CH < EMPTY as usize);
    let t = addr.len();
    // An entry's position in the sort key's low half.
    assert!(t as u64 <= 1 << 32, "at most 2^32 cycles");
    // Every slot of prev and slot is written below (stale pooled storage is fine).
    let mut prev: Vec<u64> = crate::pool::take(t);
    let mut slot = vec![0u16; t];
    // Per chunk: its distinct addresses in order of first touch, their net increments, and
    // whether each receives a nonzero increment.
    let lists: Vec<(Vec<u32>, Vec<u64>, Vec<bool>)> = prev
        .par_chunks_mut(CH)
        .zip(slot.par_chunks_mut(CH))
        .enumerate()
        .map(|(c, (pv, sl))| {
            // Open addressing: address -> index into the lists.
            let mut keys = vec![0u32; SLOTS];
            let mut vals = vec![EMPTY; SLOTS];
            let (mut addrs, mut net, mut wrote): (Vec<u32>, Vec<u64>, Vec<bool>) = (Vec::new(), Vec::new(), Vec::new());
            for (i, (p, s)) in pv.iter_mut().zip(sl.iter_mut()).enumerate() {
                let (a, x) = (addr[c * CH + i], inc[c * CH + i]);
                let mut h = (a.wrapping_mul(0x9E37_79B1) >> 18) as usize % SLOTS;
                let k = loop {
                    if vals[h] == EMPTY {
                        keys[h] = a;
                        vals[h] = addrs.len() as u16;
                        addrs.push(a);
                        net.push(0);
                        wrote.push(false);
                        break addrs.len() - 1;
                    }
                    if keys[h] == a {
                        break vals[h] as usize;
                    }
                    h = (h + 1) % SLOTS;
                };
                *p = net[k];
                *s = k as u16;
                net[k] ^= x;
                wrote[k] |= x != 0;
            }
            (addrs, net, wrote)
        })
        .collect();
    // The entries chunk after chunk: chunk c's at offs[c] ...
    let offs: Vec<usize> = lists
        .iter()
        .scan(0, |o, l| {
            *o += l.0.len();
            Some(*o - l.0.len())
        })
        .collect();
    // ... keyed address << 32 | position, so sorting the keys orders each address's entries by
    // chunk.
    let mut keys: Vec<u64> =
        lists.par_iter().zip(&offs).flat_map_iter(|((a, _, _), &o)| a.iter().enumerate().map(move |(j, &x)| (x as u64) << 32 | (o + j) as u64)).collect();
    let net: Vec<u64> = lists.par_iter().flat_map_iter(|l| l.1.iter().copied()).collect();
    let wrote: Vec<bool> = lists.par_iter().flat_map_iter(|l| l.2.iter().copied()).collect();
    drop(lists);
    keys.par_sort_unstable();
    let d = keys.len();
    // Parts of whole runs for the parallel pass (one part for few entries).
    let parts = if d < 1 << 14 { 1 } else { rayon::current_num_threads() * 4 };
    let mut cuts = vec![0];
    for p in 1..parts {
        let mut c = (d * p / parts).max(*cuts.last().unwrap());
        while c > 0 && c < d && keys[c - 1] >> 32 == keys[c] >> 32 {
            c += 1;
        }
        cuts.push(c);
    }
    cuts.push(d);
    // Per entry (by position): the word at its chunk's start, and whether its cell is live. Each
    // position is written once.
    let start: Vec<AtomicU64> = (0..d).into_par_iter().map(|_| AtomicU64::new(0)).collect();
    let live: Vec<AtomicBool> = (0..d).into_par_iter().map(|_| AtomicBool::new(false)).collect();
    let pos = |key: u64| (key & 0xffff_ffff) as usize;
    cuts.par_windows(2).for_each(|c| {
        let mut i = c[0];
        while i < c[1] {
            let a = keys[i] >> 32;
            let e = i + keys[i..c[1]].iter().take_while(|&&k| k >> 32 == a).count();
            let mut w = m0.binary_search_by_key(&a, |m| m.0).map_or(0, |j| m0[j].1);
            let is_live = w != 0 || keys[i..e].iter().any(|&k| wrote[pos(k)]);
            for &k in &keys[i..e] {
                start[pos(k)].store(w, Relaxed);
                live[pos(k)].store(is_live, Relaxed);
                w ^= net[pos(k)];
            }
            i = e;
        }
    });
    drop((keys, net, wrote));
    let mut live_cycles = vec![0u64; t.div_ceil(64)];
    prev.par_chunks_mut(CH).zip(slot.par_chunks(CH)).zip(live_cycles.par_chunks_mut(CH / 64)).zip(&offs).for_each(|(((pv, sl), lw), &o)| {
        for (i, (p, &s)) in pv.iter_mut().zip(sl).enumerate() {
            let e = o + s as usize;
            *p ^= start[e].load(Relaxed);
            lw[i / 64] |= (live[e].load(Relaxed) as u64) << (i % 64);
        }
    });
    (prev, live_cycles)
}

/// Liveness by cycle: whether cycle u's cell is live (nonzero in M0 or given a nonzero increment),
/// stored for the `len` replayed cycles ([`replay`]); every later cycle is the halted tail's, at the
/// last replayed cycle's cell, so it answers that cycle's bit. T bits, never one per cell.
pub(crate) struct LiveCycles {
    bits: Vec<u64>,
    len: usize,
}

impl LiveCycles {
    pub(crate) fn new(bits: Vec<u64>, len: usize) -> Self {
        assert!(len >= 1 && bits.len() == len.div_ceil(64));
        LiveCycles { bits, len }
    }

    #[inline(always)]
    fn get(&self, u: usize) -> bool {
        let u = u.min(self.len - 1);
        self.bits[u / 64] >> (u % 64) & 1 == 1
    }
}

/// The trace as a `sparse::Source` for the first cycle round: level 0 has one entry per cycle
/// (ra = 1 at ramaddr, Val_q = fold_q(prev)), level 1 merges each cycle pair exactly as binding
/// level 0 does. Two value slots (rho1_o, rho2_o).
///
/// Zero cells (initial word 0, never incremented) are left out of the rows: their Val is 0 at every
/// level, so they add exactly 0 to every cycle-round message; the address rounds take their RA
/// values from [`zero_cells_ra`]. Their level-0 terms vanish by themselves.
pub(crate) struct Trace<'a> {
    addr: &'a [u32],
    /// The word before each cycle up to the halted tail's first (`prev(u)` beyond).
    prev: &'a [u64],
    inc: &'a [u64],
    mf: &'a MultiFold,
    /// Whether cycle u's cell is not a zero cell ([`LiveCycles`]).
    live: &'a LiveCycles,
    /// Padding-aware: every cycle from `tail` on reads the last cycle's address, holding the word
    /// `tail_word`, with a zero increment (`addr.len()` without such a run).
    tail: usize,
    tail_word: u64,
}

pub(crate) struct TraceLevel<'a> {
    src: &'a Trace<'a>,
    /// The bound challenge of level 1; None at level 0.
    r: Option<K>,
}

impl Source for Trace<'_> {
    type Level<'s>
        = TraceLevel<'s>
    where
        Self: 's;

    fn level(&self, r: &[K]) -> TraceLevel<'_> {
        assert!(r.len() <= 1, "one virtual round");
        TraceLevel { src: self, r: r.first().copied() }
    }
}

impl<'a> Trace<'a> {
    /// The trace source of the first cycle round (also kind 1's, `twist::kind1`): the replay's words and
    /// liveness, and the halted tail from `tail` on (its cycles' word `tail_word`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(addr: &'a [u32], prev: &'a [u64], inc: &'a [u64], mf: &'a MultiFold, live: &'a LiveCycles, tail: usize, tail_word: u64) -> Self {
        Trace { addr, prev, inc, mf, live, tail, tail_word }
    }
}

impl Trace<'_> {
    /// The word at addr[u] before cycle u.
    #[inline(always)]
    fn prev(&self, u: usize) -> u64 {
        if u < self.prev.len() {
            self.prev[u]
        } else {
            debug_assert!(u >= self.tail);
            self.tail_word
        }
    }

    #[inline(always)]
    fn live(&self, u: usize) -> bool {
        self.live.get(u)
    }

    #[inline(always)]
    fn fold(&self, w: u64) -> [K; 2] {
        if w == 0 {
            [zero(); 2]
        } else {
            self.mf.fold::<2>(w)
        }
    }
}

impl Level for TraceLevel<'_> {
    fn count(&self, row: usize) -> usize {
        let s = self.src;
        match self.r {
            None => s.live(row) as usize,
            Some(_) if s.addr[2 * row] == s.addr[2 * row + 1] => s.live(2 * row) as usize,
            Some(_) => s.live(2 * row) as usize + s.live(2 * row + 1) as usize,
        }
    }

    fn row<W: Sink>(&self, row: usize, w: &mut W) {
        let s = self.src;
        let meta = |u: usize| Meta { prev: s.prev(u), next: s.prev(u) ^ s.inc[u], col: s.addr[u] };
        let Some(r) = self.r else {
            if s.live(row) {
                w.push(meta(row), &[one()], &s.fold(s.prev(row)));
            }
            return;
        };
        // Binding rows 2m, 2m+1 at r: a shared cell keeps ra = 1 and Val = fold(p0) + r fold(inc0);
        // otherwise the even cell gets ra = 1 + r and the same Val, the odd one ra = r and fold(p1).
        let (u0, u1) = (2 * row, 2 * row + 1);
        let (f0, fi) = (s.fold(s.prev(u0)), s.fold(s.inc[u0]));
        let v0 = [f0[0] + r * fi[0], f0[1] + r * fi[1]];
        if s.addr[u0] == s.addr[u1] {
            if s.live(u0) {
                w.push(Meta { next: s.prev(u1) ^ s.inc[u1], ..meta(u0) }, &[one()], &v0);
            }
            return;
        }
        let even = (s.live(u0), meta(u0), [one() + r], v0);
        let odd = (s.live(u1), meta(u1), [r], s.fold(s.prev(u1)));
        let (x, y) = if s.addr[u0] < s.addr[u1] { (even, odd) } else { (odd, even) };
        for (live, meta, ra, val) in [x, y] {
            if live {
                w.push(meta, &ra, &val);
            }
        }
    }

    /// Level 0's pair messages: per pair, S0 = fold_q(p0), S1 = fold_q(p1) and
    /// S_inf = fold_q(inc0) if the two cycles access different cells (else 0), as the stored
    /// kernels compute them from one-entry rows.
    ///
    /// Padding-aware: the pairs from the halted tail's first on are two equal cycles reading
    /// `tail_word` (S0 = S1 = its fold, S_inf = 0): their eq mass times that, not read.
    fn message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]> {
        assert!(self.r.is_none() && terms.iter().all(|&(_, a, q)| a == 0 && q < 2));
        let s = self.src;
        let (all, pairs) = (s.addr.len() / 2, s.tail.div_ceil(2));
        let ch = super::chunk_len(pairs.max(1));
        let mut g = (0..pairs.div_ceil(ch))
            .into_par_iter()
            .map(|k| {
                let mut g = vec![[zero(); 3]; terms.len()];
                for m in k * ch..((k + 1) * ch).min(pairs) {
                    let (u0, u1) = (2 * m, 2 * m + 1);
                    let f0 = s.fold(s.prev(u0));
                    let f1 = if s1 { s.fold(s.prev(u1)) } else { [zero(); 2] };
                    let fi = if s.addr[u0] != s.addr[u1] { s.fold(s.inc[u0]) } else { [zero(); 2] };
                    for (gt, &(j, _, q)) in g.iter_mut().zip(terms) {
                        let w = e[j][m];
                        gt[0] += w * f0[q];
                        if s1 {
                            gt[1] += w * f1[q];
                        }
                        gt[2] += w * fi[q];
                    }
                }
                g
            })
            .reduce(
                || vec![[zero(); 3]; terms.len()],
                |a, b| a.iter().zip(&b).map(|(x, y)| std::array::from_fn(|i| x[i] + y[i])).collect(),
            );
        if pairs < all {
            let f = s.fold(s.tail_word);
            for (gt, &(j, _, q)) in g.iter_mut().zip(terms) {
                let v = crate::eq::hole_mass(&e[j], pairs..all) * f[q];
                gt[0] += v;
                if s1 {
                    gt[1] += v;
                }
            }
        }
        g
    }

    /// Padding-aware, level 1: the rows (cycle pairs) from the halted tail's on are one entry at
    /// the tail's address if it is not a zero cell (ra = 1, Val = fold(tail_word)), else empty.
    fn tail(&self) -> Option<TailRow> {
        let s = self.src;
        let from = s.tail.div_ceil(2);
        (self.r.is_some() && from < s.addr.len() / 2).then(|| {
            let a = s.addr[s.addr.len() - 1];
            let w = s.tail_word;
            if s.live(s.addr.len() - 1) {
                let f = s.fold(w);
                TailRow { from, ks: vec![one(), f[0], f[1]], meta: vec![Meta { prev: w, next: w, col: a }] }
            } else {
                TailRow { from, ks: Vec::new(), meta: Vec::new() }
            }
        })
    }
}

/// RA(k, r_t) = sum_t eq(r_t, t) [ramaddr(t) = k] for every zero cell k read, ascending, also where
/// that sum is 0. `live` tells whether a cycle's cell is not a zero cell ([`LiveCycles`]). eq(r_t,
/// .) is split at s = n/2 bits: each block of 2^s cycles gives one (cell,
/// sum) pair per zero cell it reads ([`ZeroCellBlocks`]). Rayon tasks take contiguous groups of
/// blocks. A first pass counts each task's pairs and a second writes them into the task's slice of
/// one vector, so the P pairs (at most T) take 32 bytes each, once, whatever the allocator keeps of
/// freed memory. The pairs are then sorted by cell and each cell's run is added up in place. That
/// is O(T) for the blocks and O(P log P) for the pairs. The sums are exact, so their order does not
/// change the values: the output depends neither on the thread count nor on the hash.
///
/// Padding-aware: from cycle `tail` on every cycle reads the last cycle's address (a halted tail;
/// `tail` = T without one). The blocks wholly inside it are not read, and their eq mass goes to that
/// address if it is a zero cell.
pub(crate) fn zero_cells_ra(addr: &[u32], live: &LiveCycles, r_t: &[K], tail: usize) -> Vec<(u64, K)> {
    let s = r_t.len() / 2;
    let (lo, hi) = (eq_table(&r_t[..s]), crate::eq::eq_table_par(&r_t[s..]));
    let blocks = ZeroCellBlocks { addr, live, lo: &lo, s, hasher: std::hash::RandomState::new() };
    let read = &hi[..tail.div_ceil(1 << s)];
    let group = read.len().div_ceil(4 * rayon::current_num_threads()).max(1);
    let counts: Vec<usize> = read
        .par_chunks(group)
        .enumerate()
        .map(|(c, his)| {
            let mut count = 0;
            blocks.each(c * group, his, |_, _| count += 1);
            count
        })
        .collect();
    let mut pairs = vec![(0u64, zero()); counts.iter().sum()];
    let mut slices = Vec::with_capacity(counts.len());
    let mut rest = &mut pairs[..];
    for &count in &counts {
        let (slice, after) = std::mem::take(&mut rest).split_at_mut(count);
        slices.push(slice);
        rest = after;
    }
    read.par_chunks(group).zip(slices).enumerate().for_each(|(c, (his, slice))| {
        let mut i = 0;
        blocks.each(c * group, his, |a, v| {
            slice[i] = (a as u64, v);
            i += 1;
        });
        assert_eq!(i, slice.len(), "the two passes over the blocks agree");
    });
    pairs.par_sort_unstable_by_key(|x| x.0);
    pairs.dedup_by(|x, kept| {
        let same = x.0 == kept.0;
        if same {
            kept.1 += x.1;
        }
        same
    });
    let a = addr[addr.len() - 1];
    if read.len() < hi.len() && !live.get(addr.len() - 1) {
        let mass = crate::eq::hole_mass(&hi, read.len()..hi.len());
        match pairs.binary_search_by_key(&(a as u64), |x| x.0) {
            Ok(i) => pairs[i].1 += mass,
            Err(i) => pairs.insert(i, (a as u64, mass)),
        }
    }
    pairs.shrink_to_fit();
    pairs
}

/// The zero cells of blocks of 2^s cycles: per block, the low weights eq(r_t[..s], .) of its
/// accesses to cells that are not live (`live`: by cycle), summed per cell in an open-addressing table. The hash is
/// keyed per call (std's `RandomState`), so a guest cannot choose addresses that share one probe
/// chain in every block. An access to the cell of the previous zero-cell access skips the table:
/// cycles without a RAM access read word 0, usually a zero cell. The pairs a block gives do not
/// depend on the hash.
struct ZeroCellBlocks<'a> {
    addr: &'a [u32],
    live: &'a LiveCycles,
    lo: &'a [K],
    s: usize,
    hasher: std::hash::RandomState,
}

impl ZeroCellBlocks<'_> {
    /// For the blocks first, first + 1, ... with high weights `his`, block by block: emit(cell,
    /// eh * sum) once per zero cell the block reads, in the order of first reads.
    fn each(&self, first: usize, his: &[K], mut emit: impl FnMut(u32, K)) {
        // Slot -> (cell, index into `sums`). An index is below 2^s <= 2^31, so never EMPTY.
        const EMPTY: u32 = u32::MAX;
        let s = self.s;
        assert!(s < 32, "a block of 2^{s} cycles");
        // A block reads at most 2^s cells, so a table of 2^(s+1) slots stays at most half full.
        let bits = s as u32 + 1;
        let mask = (1usize << bits) - 1;
        let mut table = vec![(0u32, EMPTY); mask + 1];
        let mut sums: Vec<(u32, K)> = Vec::new();
        let mut used: Vec<usize> = Vec::new();
        for (j, &eh) in his.iter().enumerate() {
            let h = first + j;
            // The previous zero-cell access of the block: (cell, index into `sums`).
            let mut last: Option<(u32, u32)> = None;
            for (u, (&a, &el)) in (h << s..).zip(self.addr[h << s..(h + 1) << s].iter().zip(self.lo)) {
                if self.live.get(u) {
                    continue;
                }
                let i = match last {
                    Some((cell, i)) if cell == a => i,
                    _ => {
                        let mut p = (self.hasher.hash_one(a) >> (64 - bits)) as usize;
                        loop {
                            let (key, i) = table[p];
                            if i == EMPTY {
                                let i = sums.len() as u32;
                                table[p] = (a, i);
                                used.push(p);
                                sums.push((a, zero()));
                                break i;
                            }
                            if key == a {
                                break i;
                            }
                            p = (p + 1) & mask;
                        }
                    }
                };
                sums[i as usize].1 += el;
                last = Some((a, i));
            }
            for p in used.drain(..) {
                table[p] = (0, EMPTY);
            }
            for (a, v) in sums.drain(..) {
                emit(a, eh * v);
            }
        }
    }
}

/// A public function F on {0,1}^L that the sparse address rounds multiply by RA (kind 1's
/// region masks F_ld and F_st, J6.3), given by its multilinear extension at partly bound points.
///
/// J6.5 ("masks at untouched siblings"): a pair of sibling cells may have one cell that no cycle
/// touched, where RA is 0 but F may be 1, and the round polynomial's degree-2 coefficient
/// (RA_1 - RA_0)(F_1 - F_0) needs F~ there. So [`address_rounds`] evaluates F~ at both cells of
/// every pair it visits, never assuming F = 0 off the support.
pub(crate) trait PartialMle: Sync {
    /// h -> F~(r ‖ h) once the low coordinates are bound at r: h < 2^(L - len(r)) holds the free
    /// coordinates, low bit first.
    fn bind(&self, r: &[K]) -> Box<dyn Fn(u64) -> K + Sync + '_>;
}

/// The address rounds (degree 2) of
///   sum_k RA(k) (w_1 Val_1(k) + w_2 Val_2(k) + sum_m c_m F_m(k))
/// on the support of RA, Val_1 and Val_2: `entries` (k ascending, [RA, Val_1, Val_2]) hold every
/// k where one of them is nonzero, so absent cells are zero there. The masks F_m (`masks`: (c_m,
/// F_m), none in the RV64IMAC protocol) are public and need not vanish off the support: every round evaluates them
/// at both cells of each pair it visits ([`PartialMle`]); a pair whose RA is 0 at both cells adds
/// nothing to their terms. Messages as `Quadratic` sends them. Returns r_k and RA, Val_1, Val_2
/// there (the verifier evaluates the masks itself).
pub(crate) fn address_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    mut entries: Vec<(u64, [K; 3])>,
    l: usize,
    w: [K; 2],
    masks: &[(K, &dyn PartialMle)],
    grind: u32,
) -> (Vec<K>, [K; 3]) {
    let mut point = Vec::with_capacity(l);
    let nm = masks.len();
    for _ in 0..l {
        // Split at pair boundaries for the parallel passes (one part for small supports).
        let parts = if entries.len() < 1 << 14 { 1 } else { rayon::current_num_threads() * 4 };
        let mut cuts = vec![0];
        for p in 1..parts {
            let mut c = (entries.len() * p / parts).max(*cuts.last().unwrap());
            while c > 0 && c < entries.len() && entries[c - 1].0 >> 1 == entries[c].0 >> 1 {
                c += 1;
            }
            cuts.push(c);
        }
        cuts.push(entries.len());
        let pair = |i: usize, e: &[(u64, [K; 3])]| -> (usize, [K; 3], [K; 3]) {
            let (k, x) = e[i];
            match e.get(i + 1) {
                Some(&(k1, y)) if k1 >> 1 == k >> 1 => (2, x, y),
                _ if k & 1 == 0 => (1, x, [zero(); 3]),
                _ => (1, [zero(); 3], x),
            }
        };
        // F_m~(r_k[..round] ‖ h) for the free coordinates h.
        let fs: Vec<_> = masks.iter().map(|(_, f)| f.bind(&point)).collect();
        // Per part: [X = 0, 1, inf] for RA Val_1, RA Val_2, then RA F_m per mask.
        let sums = cuts
            .par_windows(2)
            .map(|c| {
                let mut s = vec![zero(); 6 + 3 * nm];
                let mut i = c[0];
                while i < c[1] {
                    let (step, x, y) = pair(i, &entries);
                    for (q, wq) in [(1, 0), (2, 3)] {
                        s[wq] += x[0] * x[q];
                        s[wq + 1] += y[0] * y[q];
                        s[wq + 2] += (x[0] + y[0]) * (x[q] + y[q]);
                    }
                    if nm > 0 && (x[0] != zero() || y[0] != zero()) {
                        // Both siblings, present or not.
                        let h = entries[i].0 & !1;
                        for (f, sm) in fs.iter().zip(s[6..].chunks_mut(3)) {
                            let (f0, f1) = (f(h), f(h | 1));
                            sm[0] += x[0] * f0;
                            sm[1] += y[0] * f1;
                            sm[2] += (x[0] + y[0]) * (f0 + f1);
                        }
                    }
                    i += step;
                }
                s
            })
            .reduce(
                || vec![zero(); 6 + 3 * nm],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        drop(fs);
        let mut q = [0, 1, 2].map(|j| w[0] * sums[j] + w[1] * sums[3 + j]);
        for (m, &(c, _)) in masks.iter().enumerate() {
            for (j, qj) in q.iter_mut().enumerate() {
                *qj += c * sums[6 + 3 * m + j];
            }
        }
        let [q0, q1, qi] = q;
        let r = prove_round(tr, &[q0, q1 + q0 + qi, qi], grind);
        point.push(r);
        let parts: Vec<Vec<(u64, [K; 3])>> = cuts
            .par_windows(2)
            .map(|c| {
                let mut out = Vec::with_capacity(c[1] - c[0]);
                let mut i = c[0];
                while i < c[1] {
                    let (step, x, y) = pair(i, &entries);
                    out.push((entries[i].0 >> 1, std::array::from_fn(|s| x[s] + r * (x[s] + y[s]))));
                    i += step;
                }
                out
            })
            .collect();
        entries = parts.concat();
    }
    let fin = entries.first().map_or([zero(); 3], |e| e.1);
    (point, fin)
}

/// Prover. `trace` supplies ramaddr and inc_ram (T = 2^n cycles). M0 is `public_memory` (the
/// verifier's list) plus `private_window` (words 528..543). Val comes from M0 and the increments
/// alone, never from the read values. `circuit` names the address columns (L = their number).
pub fn prove<P: ProverTr + ?Sized>(
    tr: &mut P,
    circuit: &Circuit,
    trace: &TraceColumns,
    public_memory: &[(u64, u64)],
    private_window: &[u64; 16],
    inputs: &[Claim],
) -> Result<RamOut> {
    let bits = ramaddr_bits(circuit).ok_or(Error::Witness("RAM Twist address columns"))?;
    prove_bits(tr, bits, trace, public_memory, private_window, inputs)
}

/// [`prove`] with the address columns given instead of read from an RV64IMAC circuit (which has
/// L <= 30): any 10 <= L <= [`MAX_L`] (the private window needs L >= 10, as the RV64IMAC protocol's circuits). A test and benchmark entry for J6.5's prover obligations at
/// The Jolt mode's L_hi = 32, not an RV64IMAC entry point. `inputs` are README 5.7's inputs 0 and 1 in this
/// order, as kind 1's `Pool::take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE])` hands them
/// over (plan §2.15 interface 18).
#[doc(hidden)]
pub fn prove_bits<P: ProverTr + ?Sized>(
    tr: &mut P,
    bits: Vec<usize>,
    trace: &TraceColumns,
    public_memory: &[(u64, u64)],
    private_window: &[u64; 16],
    inputs: &[Claim],
) -> Result<RamOut> {
    let read = prove_read(tr, bits, trace, public_memory, private_window, inputs)?;
    Ok(prove_val(tr, trace, read))
}

/// RAM Twist after its read-checking sumcheck and its sent values (README 5.7 step 1): what Val evaluation needs.
pub(crate) struct RamRead {
    bits: Vec<usize>,
    pts: [Vec<K>; 4],
    r_t: Vec<K>,
    r_k: Vec<K>,
    opened: Opened,
    tail: usize,
}

impl RamRead {
    /// The read-checking end point (r_t ‖ r_k).
    pub(crate) fn point(&self) -> Vec<K> {
        self.r_t.iter().chain(&self.r_k).copied().collect()
    }
}

/// README 5.7 step 1 on `tr`: γ, the n cycle rounds, the L address rounds, then Val_1, Val_2, RA and the two PI values.
/// Under a batch ([`crate::router::joint::JointRounds`]) its rounds carry the batch's other members.
pub(crate) fn prove_read<P: ProverTr + ?Sized>(
    tr: &mut P,
    bits: Vec<usize>,
    trace: &TraceColumns,
    public_memory: &[(u64, u64)],
    private_window: &[u64; 16],
    inputs: &[Claim],
) -> Result<RamRead> {
    if !(WINDOW_VARS + 6..=MAX_L).contains(&bits.len()) {
        return Err(Error::Witness("RAM Twist address columns"));
    }
    let (pts, values) = parse(inputs)?;
    let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
    let (n, l) = (rho1_t.len(), bits.len());
    if !canonical_public(l, public_memory) {
        return Err(Error::Witness("public RAM memory list"));
    }
    if trace.len() != 1 << n {
        return Err(Error::Witness("RAM Twist trace length"));
    }
    let ramaddr = trace.ramaddr.read();
    let (addr, inc) = (&ramaddr[..], &trace.inc_ram[..]);
    if addr.par_iter().any(|&a| (a as u64) >> l != 0) {
        return Err(Error::Witness("RAM address outside 2^L words"));
    }
    let mut ph = Phases::new("ram twist");
    let m0 = sparse_m0(public_memory, private_window);
    tr.grind(grind_bits(GAMMA_LOSS));
    let g = tr.challenges(2);
    let (f1, f2) = (WordFold::at(rho1_o), WordFold::at(rho2_o));
    // One address slot shared by both terms (gamma_p eq(rho_p,t, t) RA Val_p), two value slots.
    let lay = Layout { ra: 1, folds: vec![&f1, &f2], terms: vec![(0, 0, 0), (1, 0, 1)] };

    // Padding-aware: the halted tail (the last cycle's address, zero increments) is not replayed;
    // its word is the one before its first cycle, and its cell's liveness that of that cycle.
    let last = addr.len() - 1;
    let tail = super::halted_tail(addr.len(), |u| inc[u] == 0 && addr[u] == addr[last]);
    // Old word at ramaddr before each cycle, from M0 and the increments alone, and the cycles
    // whose cell is live.
    let end = (tail + 1).min(addr.len());
    let (prev, live_bits) = replay(&m0, &addr[..end], &inc[..end]);
    let tail_word = if tail < addr.len() { prev[tail] } else { 0 };
    let live = LiveCycles::new(live_bits, end);
    ph.mark("replay");
    let mf = MultiFold::new(&lay.folds);
    let src = Trace { addr, prev: &prev, inc, mf: &mf, live: &live, tail, tail_word };
    // Per cycle point, its batched claim (the honest inputs' values).
    let claims = Some(vec![g[0] * values[0], g[1] * values[1]]);
    let (r_t, m) = cycle_rounds_from(tr, &src, 1, lay.stride(), &lay, &[rho1_t, rho2_t], &g, vec![], None, claims, grind_bits(CYCLE_LOSS));
    crate::pool::give(prev);
    ph.mark("cycle rounds");

    // Address rounds on the support of RA, Val_1, Val_2: the accessed cells (their bound entries)
    // and the untouched cells with a nonzero initial word (Val = fold(M0)).
    let (ks, metas) = m.into_row();
    // Zero cells: Val 0, RA from the trace. The three lists have disjoint cells.
    let mut cells: Vec<(u64, [K; 3])> = m0
        .iter()
        .filter(|&&(k, _)| metas.binary_search_by_key(&(k as u32), |m| m.col).is_err())
        .map(|&(k, v)| (k, [zero(), f1.fold(v), f2.fold(v)]))
        .collect();
    cells.extend(zero_cells_ra(addr, &live, &r_t, tail).into_iter().map(|(k, ra)| (k, [ra, zero(), zero()])));
    cells.extend(ks.chunks(lay.stride()).zip(&metas).map(|(e, meta)| (meta.col as u64, [e[0], e[1], e[2]])));
    cells.par_sort_unstable_by_key(|c| c.0);
    let entries = cells;
    drop((ks, metas));
    let (e1, e2) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t));
    let (r_k, fin) = address_rounds(tr, entries, l, [g[0] * e1, g[1] * e2], &[], grind_bits(ADDRESS_LOSS));
    tr.send(&[fin[1], fin[2], fin[0]]);
    // PI~(nu, r_k[0..4]) from the private window words.
    let eq_w = eq_table(&r_k[..WINDOW_VARS]);
    let pi = [&f1, &f2].map(|f| private_window.iter().zip(&eq_w).fold(zero(), |acc, (&v, &e)| acc + e * f.fold(v)));
    tr.send(&pi);
    let opened = Opened { val: [fin[1], fin[2]], ra: fin[0], pi };
    ph.mark("address rounds");
    Ok(RamRead { bits, pts: pts.map(|p| p.to_vec()), r_t, r_k, opened, tail })
}

/// README 5.7 step 2 (Val evaluation) after [`prove_read`], and the stage's outputs.
pub(crate) fn prove_val<P: ProverTr + ?Sized>(tr: &mut P, trace: &TraceColumns, read: RamRead) -> RamOut {
    let mut ph = Phases::new("ram twist val");
    let ramaddr = trace.ramaddr.read();
    let (addr, inc) = (&ramaddr[..], &trace.inc_ram[..]);
    let RamRead { bits, pts, r_t, r_k, opened, tail } = read;
    let ve = prove_val_eval_tail(tr, &r_k, &r_t, |u| addr[u] as usize, |u| inc[u], &[&pts[0][..], &pts[2][..]], tail);
    ph.mark("val evaluation");
    output(&bits, [&pts[0][..], &pts[1][..], &pts[2][..], &pts[3][..]], r_t, r_k, &opened, ve)
}

/// Verifier. `public_memory` is the public part of M0 (see [`public_memory`]): strictly ascending
/// (word index, value) pairs below 2^L, outside the private window. Its evaluation costs
/// O(#words (L + 64)), LT O(n).
pub fn verify<V: VerifierTr + ?Sized>(
    tr: &mut V,
    circuit: &Circuit,
    public_memory: &[(u64, u64)],
    inputs: &[Claim],
) -> Result<RamOut> {
    let bits = ramaddr_bits(circuit).ok_or(Error::Reject("RAM Twist address columns"))?;
    verify_bits(tr, bits, public_memory, inputs)
}

/// [`verify`] with the address columns given (10 <= L <= [`MAX_L`]): the counterpart of
/// [`prove_bits`] for its tests and benchmark, not an RV64IMAC entry point (the RV64IMAC protocol's circuits have
/// L <= 30).
#[doc(hidden)]
pub fn verify_bits<V: VerifierTr + ?Sized>(tr: &mut V, bits: Vec<usize>, public_memory: &[(u64, u64)], inputs: &[Claim]) -> Result<RamOut> {
    let read = verify_read(tr, bits, public_memory, inputs, 2, zero(), |_, _| Ok(zero()))?;
    verify_val(tr, public_memory, read)
}

/// The verifier's README 5.7 step 1. A batch member (README 5.9.5) adds `extra_claim` to the starting claim, raises
/// the address rounds' degree to `address_degree` (2 alone), and adds `extra_term(tr, r_t ‖ r_k)` (which receives the
/// member's terminal values after the PI values) to the final identity.
pub(crate) fn verify_read<V: VerifierTr + ?Sized>(
    tr: &mut V,
    bits: Vec<usize>,
    public_memory: &[(u64, u64)],
    inputs: &[Claim],
    address_degree: usize,
    extra_claim: K,
    extra_term: impl FnOnce(&mut V, &[K]) -> Result<K>,
) -> Result<RamRead> {
    if !(WINDOW_VARS + 6..=MAX_L).contains(&bits.len()) {
        return Err(Error::Reject("RAM Twist address columns"));
    }
    let (pts, values) = parse(inputs)?;
    let [_, rho1_t, _, rho2_t] = pts;
    let (n, l) = (rho1_t.len(), bits.len());
    if !canonical_public(l, public_memory) {
        return Err(Error::Reject("public RAM memory list"));
    }
    tr.check_grind(grind_bits(GAMMA_LOSS))?;
    let g = tr.challenges(2);
    let claim = g[0] * values[0] + g[1] * values[1] + extra_claim;
    let (r_t, c) = verify_rounds(tr, claim, n, 3, grind_bits(CYCLE_LOSS))?;
    let address_grind = if address_degree == 2 { grind_bits(ADDRESS_LOSS) } else { grind_bits(address_degree as u64) };
    let (r_k, c) = verify_rounds(tr, c, l, address_degree, address_grind)?;
    let m = tr.recv(3)?;
    let (e1, e2) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t));
    let p = tr.recv(2)?;
    let point: Vec<K> = r_t.iter().chain(&r_k).copied().collect();
    let extra = extra_term(tr, &point)?;
    if c != m[2] * (g[0] * e1 * m[0] + g[1] * e2 * m[1]) + extra {
        return Err(Error::Reject("RAM Twist read-checking final identity"));
    }
    let o = Opened { val: [m[0], m[1]], ra: m[2], pi: [p[0], p[1]] };
    Ok(RamRead { bits, pts: pts.map(|p| p.to_vec()), r_t, r_k, opened: o, tail: 0 })
}

/// The verifier's README 5.7 step 2 after [`verify_read`], and the stage's outputs.
pub(crate) fn verify_val<V: VerifierTr + ?Sized>(tr: &mut V, public_memory: &[(u64, u64)], read: RamRead) -> Result<RamOut> {
    let RamRead { bits, pts, r_t, r_k, opened: o, .. } = read;
    let w = window_eq(&r_k);
    let m0 = [&pts[0][..], &pts[2][..]].map(|nu| public_m0_eval(&r_k, nu, public_memory));
    let ve = verify_val_eval(tr, &r_t, &[o.val[0] + m0[0] + w * o.pi[0], o.val[1] + m0[1] + w * o.pi[1]])?;
    Ok(output(&bits, [&pts[0][..], &pts[1][..], &pts[2][..], &pts[3][..]], r_t, r_k, &o, ve))
}
