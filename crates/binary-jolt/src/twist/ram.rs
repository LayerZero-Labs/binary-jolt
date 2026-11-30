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
#[cfg(test)]
use super::sparse::{cycle_rounds, CycleMajor};
#[cfg(test)]
use super::{prove_val_eval, Quadratic};
use super::{
    eq_int, prove_val_eval_tail, split_point, verify_val_eval, Phases, TwistOutput, ValEval, WordFold, ADDRESS_LOSS,
    CYCLE_LOSS, GAMMA_LOSS, WORD_VARS,
};
use crate::circuit::Circuit;
use crate::columns::{roles, Component};
use crate::eq::{eq_eval, eq_table};
use crate::exec::{Init, TraceColumns, PRIVATE_INPUT};
#[cfg(test)]
use crate::exec::Cycle;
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

/// Prover. `cycles` supplies ramaddr and inc_ram (T = 2^n cycles). M0 is `public_memory` (the
/// verifier's list) plus `private_window` (words 528..543). Val comes from M0 and the increments
/// alone, never from the read values. `circuit` names the address columns (L = their number).
/// The prover before the parallel replay, the virtual first cycle round and the sparse address
/// rounds (test oracle: same bytes).
#[cfg(test)]
fn prove_reference<P: ProverTr + ?Sized>(
    tr: &mut P,
    circuit: &Circuit,
    cycles: &[Cycle],
    public_memory: &[(u64, u64)],
    private_window: &[u64; 16],
    inputs: &[Claim],
) -> Result<RamOut> {
    let bits = ramaddr_bits(circuit).ok_or(Error::Witness("RAM Twist address columns"))?;
    let (pts, values) = parse(inputs)?;
    let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
    let (n, l) = (rho1_t.len(), bits.len());
    if !canonical_public(l, public_memory) {
        return Err(Error::Witness("public RAM memory list"));
    }
    if cycles.len() != 1 << n {
        return Err(Error::Witness("RAM Twist trace length"));
    }
    if cycles.par_iter().any(|c| (c.ramaddr as u64) >> l != 0) {
        return Err(Error::Witness("RAM address outside 2^L words"));
    }
    let mut ph = Phases::new("ram twist");
    let mut m0 = vec![0u64; 1 << l];
    for &(k, v) in public_memory {
        m0[k as usize] = v;
    }
    for (k, &v) in PRIVATE_WORDS.zip(private_window) {
        m0[k as usize] = v;
    }
    tr.grind(grind_bits(GAMMA_LOSS));
    let g = tr.challenges(2);
    let (f1, f2) = (WordFold::at(rho1_o), WordFold::at(rho2_o));
    // One address slot shared by both terms (gamma_p eq(rho_p,t, t) RA Val_p), two value slots.
    let lay = Layout { ra: 1, folds: vec![&f1, &f2], terms: vec![(0, 0, 0), (1, 0, 1)] };

    // Old word at ramaddr before each cycle, from M0 and the increments alone.
    let prev: Vec<u64> = {
        let mut mem = m0.clone();
        cycles
            .iter()
            .map(|c| {
                let a = c.ramaddr as usize;
                let p = mem[a];
                mem[a] ^= c.inc_ram;
                p
            })
            .collect()
    };
    ph.mark("replay");
    let m = CycleMajor::build(cycles.len(), lay.stride(), |_| 1, |u, w| {
        let (c, p) = (&cycles[u], prev[u]);
        w.push(Meta { prev: p, next: p ^ c.inc_ram, col: c.ramaddr }, |s| match s {
            0 => one(),
            1 => f1.fold(p),
            _ => f2.fold(p),
        });
    });
    drop(prev);
    ph.mark("level 0");

    // Per cycle point, its batched claim (the honest inputs' values).
    let claims = Some(vec![g[0] * values[0], g[1] * values[1]]);
    let (r_t, m) = cycle_rounds(tr, m, &lay, &[rho1_t, rho2_t], &g, vec![], claims, grind_bits(CYCLE_LOSS));
    ph.mark("cycle rounds");

    // Address rounds on dense 2^L vectors: untouched words keep M0.
    let mut ra = vec![zero(); 1 << l];
    let mut v1: Vec<K> = m0.par_iter().map(|&w| f1.fold(w)).collect();
    let mut v2: Vec<K> = m0.par_iter().map(|&w| f2.fold(w)).collect();
    let (ks, metas) = m.into_row();
    for (e, meta) in ks.chunks(lay.stride()).zip(&metas) {
        let k = meta.col as usize;
        (ra[k], v1[k], v2[k]) = (e[0], e[1], e[2]);
    }
    let (e1, e2) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t));
    let quad = Quadratic { vecs: vec![ra, v1, v2], prods: vec![(g[0] * e1, 0, 1), (g[1] * e2, 0, 2)], lins: vec![] };
    let (r_k, fin) = quad.prove(tr, grind_bits(ADDRESS_LOSS));
    tr.send(&[fin[1], fin[2], fin[0]]);
    // PI~(nu, r_k[0..4]) from the private window words.
    let eq_w = eq_table(&r_k[..WINDOW_VARS]);
    let pi = [&f1, &f2].map(|f| PRIVATE_WORDS.zip(&eq_w).fold(zero(), |acc, (k, &e)| acc + e * f.fold(m0[k as usize])));
    tr.send(&pi);
    let opened = Opened { val: [fin[1], fin[2]], ra: fin[0], pi };
    ph.mark("address rounds");

    let ve = prove_val_eval(tr, &r_k, &r_t, |u| cycles[u].ramaddr as usize, |u| cycles[u].inc_ram, &[rho1_o, rho2_o]);
    ph.mark("val evaluation");
    Ok(output(&bits, pts, r_t, r_k, &opened, ve))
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

/// The verifier's README 5.7 step 1. A batch member (README 5.9.1) adds `extra_claim` to the starting claim, raises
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
    let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{jt, TestRng};
    use crate::testkit::fixture;

    /// The prover sends the reference prover's bytes, on fixtures and with a private window.
    #[test]
    fn prover_matches_the_reference_bytes() {
        for (n, seed) in [(8usize, 71u64), (10, 72), (12, 73)] {
            let f = fixture(n, seed);
            let mut rng = TestRng(seed);
            let init = crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
            let pm = public_memory(&init);
            let private: [u64; 16] = std::array::from_fn(|i| if i % 3 == 0 { 0 } else { rng.next_u64() });
            // Claims at random points; the bytes do not depend on their values being true.
            let inputs: Vec<Claim> =
                (0..2).map(|_| Claim { poly: Poly::Virtual(Segment::RamRv), point: rng.ks(WORD_VARS + n), value: rng.k() }).collect();
            let run = |fast: bool| {
                let mut p = jt::prover(b"ram-reference");
                let out = if fast {
                    prove(&mut p, &f.circuit, &crate::exec::TraceColumns::new(&f.trace.cycles), &pm, &private, &inputs)
                } else {
                    prove_reference(&mut p, &f.circuit, &f.trace.cycles, &pm, &private, &inputs)
                };
                (p.narg().to_vec(), out.unwrap())
            };
            assert_eq!(run(true), run(false), "n={n}");
        }
    }

    /// Padding-aware: the prover equals the reference (dense) prover on halted tails at a zero
    /// cell (honest), at a cell with a nonzero initial word (the private window), at a cell
    /// written before the tail, from cycle 0 (the whole trace, at each of these cells), from cycle
    /// 1 or the middle of a replay chunk, without a tail (the last cycle writes), and on runs with
    /// one poisoned cycle (a write or another cell inside the run, a write right before it, the
    /// second last cycle: the review's cases).
    #[test]
    fn padding_aware_matches_the_reference_bytes() {
        let init = crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let pm = public_memory(&init);
        // private[1] is nonzero (below).
        let private_cell = (PRIVATE_WORDS.start + 1) as u32;
        for (n, seed) in [(10usize, 75u64), (13, 76)] {
            let f = fixture(n, seed);
            let t = 1usize << n;
            let mut rng = TestRng(seed);
            let private: [u64; 16] = std::array::from_fn(|i| if i % 3 == 0 { 0 } else { rng.next_u64() });
            let inputs: Vec<Claim> =
                (0..2).map(|_| Claim { poly: Poly::Virtual(Segment::RamRv), point: rng.ks(WORD_VARS + n), value: rng.k() }).collect();
            let written = f.trace.cycles.iter().find(|c| c.inc_ram != 0).map(|c| c.ramaddr).expect("a store");
            let forge = |from: usize, cell: Option<u32>, last_writes: bool| {
                let mut c = f.trace.cycles.clone();
                let a = cell.unwrap_or(c[t - 1].ramaddr);
                for x in &mut c[from..] {
                    (x.ramaddr, x.inc_ram) = (a, 0);
                }
                if last_writes {
                    c[t - 1].inc_ram = 1;
                }
                c
            };
            let poison = |from: usize, cell: Option<u32>, at: usize, f: &dyn Fn(&mut crate::exec::Cycle)| {
                let mut c = forge(from, cell, false);
                f(&mut c[at]);
                c
            };
            let cases = [
                ("honest", f.trace.cycles.clone()),
                ("private window cell", forge(t / 2 + 3, Some(private_cell), false)),
                ("written cell", forge(t / 3, Some(written), false)),
                ("from cycle 0", forge(0, None, false)),
                ("from cycle 0 at the private window cell", forge(0, Some(private_cell), false)),
                ("from cycle 0 at the honest trace's store cell", forge(0, Some(written), false)),
                ("from cycle 1", forge(1, None, false)),
                ("mid chunk", forge(t - 5, Some(written), false)),
                ("no tail", forge(t / 2, None, true)),
                ("a write inside the run", poison(t / 4, Some(written), t / 2, &|c| c.inc_ram = 7)),
                ("another cell inside the run", poison(t / 4, Some(private_cell), t / 2 + 1, &|c| c.ramaddr = written)),
                ("a write right before the run", poison(t / 3, Some(written), t / 3 - 1, &|c| (c.ramaddr, c.inc_ram) = (written, 0x55))),
                ("poison at the second last cycle", poison(t / 4, Some(private_cell), t - 2, &|c| c.inc_ram = 3)),
            ];
            for (what, cycles) in cases {
                let run = |fast: bool| {
                    let mut p = jt::prover(b"ram-padding");
                    let out = if fast {
                        prove(&mut p, &f.circuit, &crate::exec::TraceColumns::new(&cycles), &pm, &private, &inputs)
                    } else {
                        prove_reference(&mut p, &f.circuit, &cycles, &pm, &private, &inputs)
                    };
                    (p.narg().to_vec(), out.unwrap())
                };
                assert_eq!(run(true), run(false), "n={n} {what}");
            }
        }
    }

    /// zero_cells_ra against its definition: eq(r_t, t) from the bits of t, summed per zero cell,
    /// with an entry for every zero cell read, also where the sum is 0. The address patterns cover
    /// many distinct cells read once or a few times across blocks, few cells read often, the cell-0
    /// runs of cycles without an access, all cells live, odd and even n, and n <= 3. r_t is uniform,
    /// boolean (one cycle has weight 1, so every other cell sums to 0) or zero in every other
    /// coordinate (many cells sum to 0). Every case also runs in pools of 1 and 3 threads, which
    /// group the blocks into tasks differently from the global pool.
    #[test]
    fn zero_cells_ra_matches_the_definition() {
        let mut rng = TestRng(75);
        let pools = [1, 3].map(|k| rayon::ThreadPoolBuilder::new().num_threads(k).build().unwrap());
        let patterns: [(usize, &str); 11] = [
            (9, "spread"),
            (10, "few"),
            (11, "sweep"),
            (12, "spread"),
            (13, "sweep"),
            (14, "spread"),
            (12, "few"),
            (10, "live"),
            (0, "spread"),
            (1, "few"),
            (3, "sweep"),
        ];
        let mut zero_ra = 0;
        for (n, kind) in patterns {
            for point in ["uniform", "boolean", "half zero"] {
                let t = 1usize << n;
                let cells = 1u32 << (n + 2).max(6);
                let addr: Vec<u32> = (0..t)
                    .map(|u| match (kind, rng.next_u64() % 4) {
                        // Cycles without an access read word 0.
                        (_, 0) => 0,
                        ("few", _) => (rng.next_u64() % 7) as u32,
                        // Three passes over t/3 consecutive words.
                        ("sweep", _) => (u % (t / 3)) as u32 + 1,
                        _ => (rng.next_u64() % cells as u64) as u32,
                    })
                    .collect();
                // A third of the cells live, word 0 not (every cell for "live").
                let mut live: Vec<u64> =
                    (0..cells / 64).map(|_| (0..64).fold(0, |w, b| w | (rng.next_u64().is_multiple_of(3) as u64) << b)).collect();
                live[0] &= !1;
                if kind == "live" {
                    live.fill(!0);
                }
                let r_t: Vec<K> = match point {
                    "uniform" => rng.ks(n),
                    "boolean" => (0..n).map(|_| if rng.next_u64() & 1 == 0 { zero() } else { one() }).collect(),
                    _ => (0..n).map(|i| if i & 1 == 0 { zero() } else { rng.k() }).collect(),
                };
                let mut want = std::collections::BTreeMap::new();
                for (u, &a) in addr.iter().enumerate() {
                    if live[a as usize / 64] >> (a % 64) & 1 == 0 {
                        *want.entry(a as u64).or_insert(zero()) += eq_int(&r_t, u as u64);
                    }
                }
                let want: Vec<(u64, K)> = want.into_iter().collect();
                zero_ra += want.iter().filter(|c| c.1 == zero()).count();
                // zero_cells_ra reads liveness by cycle.
                let live = by_cycle(&addr, &live);
                assert_eq!(zero_cells_ra(&addr, &live, &r_t, t), want, "n={n} {kind} {point}");
                for pool in &pools {
                    let got = pool.install(|| zero_cells_ra(&addr, &live, &r_t, t));
                    assert_eq!(got, want, "n={n} {kind} {point}, {} threads", pool.current_num_threads());
                }
                if n >= 9 {
                    assert_eq!(want.is_empty(), kind == "live");
                }
            }
        }
        // The boolean and half-zero points give many cells whose RA is 0.
        assert!(zero_ra > 1000, "{zero_ra} cells with RA = 0");
    }

    /// zero_cells_ra with a halted tail (every cycle from `tail` on reads the last cycle's cell)
    /// against its definition on the whole trace, and against the call without a tail. The tail
    /// starts at cycle 0, 1, a third, past the middle, at the last block's edge or at the last
    /// cycle; its cell is a zero cell also read before it (word 0), a zero cell read only in it, or
    /// a live cell; r_t is uniform, boolean or zero in every other coordinate; and every case also
    /// runs in pools of 1 and 3 threads. The counts at the end check that the tail's eq mass is
    /// both added to an entry read before the tail and inserted as a new entry, and that it is
    /// nonzero in some cases and zero in others.
    #[test]
    fn zero_cells_ra_with_a_tail_matches_the_definition() {
        let mut rng = TestRng(77);
        let pools = [1, 3].map(|k| rayon::ThreadPoolBuilder::new().num_threads(k).build().unwrap());
        // [added to an entry of the blocks read, inserted] x [mass zero, mass nonzero]
        let mut seen = [[0usize; 2]; 2];
        for n in [0usize, 3, 9, 10, 13] {
            let t = 1usize << n;
            let cells = 1u32 << (n + 2).max(6);
            // A quarter of the cells live, word 0 not.
            let mut live: Vec<u64> = (0..cells / 64).map(|_| rng.next_u64() & rng.next_u64()).collect();
            live[0] &= !1;
            let is_live = |a: u32| live[a as usize / 64] >> (a % 64) & 1 == 1;
            let before: Vec<u32> =
                (0..t).map(|_| if rng.next_u64().is_multiple_of(4) { 0 } else { (rng.next_u64() % cells as u64) as u32 }).collect();
            let unread = (1..cells).find(|&a| !is_live(a) && !before.contains(&a)).expect("an unread zero cell");
            let live_cell = (1..cells).find(|&a| is_live(a)).expect("a live cell");
            for from in [0, 1, t / 3, t / 2 + 3, t - (1 << (n / 2)), t - 1].map(|f| f.min(t - 1)) {
                for cell in [0, unread, live_cell] {
                    for point in ["uniform", "boolean", "half zero"] {
                        let mut addr = before.clone();
                        addr[from..].fill(cell);
                        let r_t: Vec<K> = match point {
                            "uniform" => rng.ks(n),
                            "boolean" => (0..n).map(|_| if rng.next_u64() & 1 == 0 { zero() } else { one() }).collect(),
                            _ => (0..n).map(|i| if i & 1 == 0 { zero() } else { rng.k() }).collect(),
                        };
                        let mut want = std::collections::BTreeMap::new();
                        for (u, &a) in addr.iter().enumerate() {
                            if !is_live(a) {
                                *want.entry(a as u64).or_insert(zero()) += eq_int(&r_t, u as u64);
                            }
                        }
                        let want: Vec<(u64, K)> = want.into_iter().collect();
                        let what = format!("n={n} tail from {from} at cell {cell} {point}");
                        // zero_cells_ra reads liveness by cycle.
                        let lc = by_cycle(&addr, &live);
                        assert_eq!(zero_cells_ra(&addr, &lc, &r_t, from), want, "{what}");
                        assert_eq!(zero_cells_ra(&addr, &lc, &r_t, t), want, "{what}, no tail");
                        for pool in &pools {
                            let got = pool.install(|| zero_cells_ra(&addr, &lc, &r_t, from));
                            assert_eq!(got, want, "{what}, {} threads", pool.current_num_threads());
                        }
                        // The cycles of the blocks before the tail's whole blocks are read.
                        let read = from.next_multiple_of(1 << (n / 2));
                        if read < t && cell != live_cell {
                            let mass = (read..t).map(|u| eq_int(&r_t, u as u64)).fold(zero(), |a, x| a + x);
                            let inserted = !addr[..read].contains(&cell);
                            seen[inserted as usize][(mass != zero()) as usize] += 1;
                        }
                    }
                }
            }
        }
        assert!(seen.iter().flatten().all(|&c| c > 0), "tail masses seen: {seen:?}");
    }

    /// A bitmap over cells read by cycle (every cycle stored): bit u = bit addr[u].
    fn by_cycle(addr: &[u32], cells: &[u64]) -> LiveCycles {
        let mut v = vec![0u64; addr.len().div_ceil(64)];
        for (u, &a) in addr.iter().enumerate() {
            v[u / 64] |= (cells[a as usize / 64] >> (a % 64) & 1) << (u % 64);
        }
        LiveCycles::new(v, addr.len())
    }

    /// The replay against a sequential one over a map, with M0 as its nonzero words: words before each cycle and
    /// liveness by cycle (nonzero in M0 or given a nonzero increment). Address sets: few cells, many cells, a
    /// cell range at the top of the u32 words (2^32 - 1 included, the u32 `a + 1` key of RV64IMAC wrapped there), and
    /// one cell per cycle; M0 nonzero on part of each.
    #[test]
    fn replay_matches_the_sequential_replay() {
        let mut rng = TestRng(74);
        let top = u32::MAX as u64;
        // (1 << 16, 0, 3000), review: 8 chunks of ~2800 distinct cells, so 2^14+ entries and several parts, with every
        // cell's run of entries crossing the parts' nominal cuts (the run alignment of the parallel pass).
        for (t, base, cells) in [(1usize << 14, 0u64, 7u64), (1 << 15, 0, 1 << 12), (3 << 13, 0, 40), (1 << 15, top - 99, 100), (1 << 14, top - (1 << 14) + 1, 1 << 14), (100, top - 3, 4), (1 << 16, 0, 3000)] {
            let addr: Vec<u32> = (0..t)
                .map(|u| if cells == 1 << 14 && base > 0 { (base + u as u64 % cells) as u32 } else { (base + rng.next_u64() % cells) as u32 })
                .collect();
            let inc: Vec<u64> = (0..t).map(|_| if rng.next_u64().is_multiple_of(3) { rng.next_u64() } else { 0 }).collect();
            let mut m0: Vec<(u64, u64)> = Vec::new();
            for k in base..base + cells {
                if rng.next_u64().is_multiple_of(2) {
                    m0.push((k, rng.next_u64() | 1));
                }
            }
            let mut mem: std::collections::HashMap<u32, u64> = m0.iter().map(|&(k, v)| (k as u32, v)).collect();
            let mut live_cells: std::collections::HashSet<u32> = mem.keys().copied().collect();
            let want: Vec<u64> = addr
                .iter()
                .zip(&inc)
                .map(|(&a, &x)| {
                    let w = mem.entry(a).or_insert(0);
                    let p = *w;
                    *w ^= x;
                    if x != 0 {
                        live_cells.insert(a);
                    }
                    p
                })
                .collect();
            let mut live = vec![0u64; t.div_ceil(64)];
            for (u, a) in addr.iter().enumerate() {
                live[u / 64] |= (live_cells.contains(a) as u64) << (u % 64);
            }
            assert!(addr.contains(&u32::MAX) == (base > 0), "t={t}");
            assert_eq!(replay(&m0, &addr, &inc), (want, live), "t={t} base={base} cells={cells}");
        }
    }

    /// sum_t eq(r, t) fold_nu(w_t) over a short column.
    fn word_mle_naive(words: &[u64], nu: &[K], r: &[K]) -> K {
        let f = WordFold::at(nu);
        words.iter().enumerate().fold(zero(), |acc, (t, &w)| acc + eq_int(r, t as u64) * f.fold(w))
    }

    /// The RV64IMAC protocol's RAM Twist at L = 32 (J6.5, J6.6 "prover"): a run that stores to and loads from window word 2^32 - 1,
    /// and other words at the top and the bottom of the window, with M0 nonzero there, proves through the replay
    /// (no 2^L table), verifies, and every claim it hands on holds on the trace. The RV64IMAC replay keyed word
    /// 2^32 - 1 as 0 = empty and allocated M0 densely (32 GiB twice).
    #[test]
    fn proves_word_2_32_minus_1_at_l_32() {
        let (n, l) = (10usize, 32usize);
        let t = 1usize << n;
        let mut rng = TestRng(0x3232);
        let top = u32::MAX;
        let hot = [top, top - 1, top - 2, top - 64, 0, 1, 600, 1 << 31];
        let cycles: Vec<Cycle> = (0..t)
            .map(|u| {
                let a = match u % 5 {
                    0 | 1 => top,
                    2 => hot[rng.next_u64() as usize % hot.len()],
                    3 => rng.next_u64() as u32,
                    _ => 0,
                };
                let inc_ram = if rng.next_u64().is_multiple_of(3) { rng.next_u64() } else { 0 };
                Cycle { ramaddr: a, inc_ram, ..Cycle::default() }
            })
            .collect();
        assert!(cycles.iter().any(|c| c.ramaddr == top && c.inc_ram != 0));
        let public: Vec<(u64, u64)> = vec![(1, 5), (600, 0), (1 << 31, 7), (top as u64 - 2, 9), (top as u64, 0xdead_beef)];
        let private: [u64; 16] = std::array::from_fn(|i| if i % 4 == 0 { 0 } else { rng.next_u64() });
        // The read values: the replay done here over a map.
        let mut mem: std::collections::HashMap<u64, u64> = public.iter().copied().chain(PRIVATE_WORDS.zip(private)).collect();
        let ramrv: Vec<u64> = cycles
            .iter()
            .map(|c| {
                let w = mem.entry(c.ramaddr as u64).or_insert(0);
                let p = *w;
                *w ^= c.inc_ram;
                p
            })
            .collect();
        let claims: Vec<Claim> = (0..2)
            .map(|_| {
                let point = rng.ks(WORD_VARS + n);
                Claim { poly: Poly::Virtual(Segment::RamRv), value: word_mle_naive(&ramrv, &point[..WORD_VARS], &point[WORD_VARS..]), point }
            })
            .collect();
        // The hand-off kind 1 uses (plan §2.15 interface 18): the load Router's claim, then the store Router's.
        use crate::jolt_mode::types::{tag, Claims, Pool};
        let mut pool = Pool::default();
        for (t, c) in [tag::ROUTERS, tag::STORE].into_iter().zip(&claims) {
            pool.push(t, Claims { claims: vec![c.clone()], ..Claims::default() });
        }
        let inputs = pool.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).unwrap();
        assert_eq!(inputs, claims);
        let trace = crate::exec::TraceColumns::new(&cycles);
        let bits: Vec<usize> = (0..l).collect();
        let mut p = jt::prover(b"ram-l32");
        let out = prove_bits(&mut p, bits.clone(), &trace, &public, &private, &inputs).unwrap();
        let mut v = jt::verifier(b"ram-l32", p.narg());
        let vout = verify_bits(&mut v, bits.clone(), &public, &inputs).unwrap();
        v.finish().unwrap();
        assert_eq!(out, vout);
        assert_eq!(out.r_k.len(), l);
        // The claims handed on, against the trace.
        let ra = |rk: &[K], r: &[K]| cycles.iter().enumerate().fold(zero(), |acc, (u, c)| acc + eq_int(r, u as u64) * eq_int(rk, c.ramaddr as u64));
        for c in &out.addr {
            assert_eq!(c.bits, bits);
            assert_eq!(c.value, ra(&c.rho, &c.point));
        }
        let inc: Vec<u64> = cycles.iter().map(|c| c.inc_ram).collect();
        for c in &out.mosaic {
            let (nu, r) = c.point.split_at(WORD_VARS);
            let want = match c.poly {
                Poly::Committed(Component::IncRam) => word_mle_naive(&inc, nu, r),
                _ => word_mle_naive(&private, nu, r),
            };
            assert_eq!(c.value, want, "{:?}", c.poly);
        }
        // The RV64IMAC entry refuses L = 32 (its circuits have L <= 30).
        let mut circuit = Circuit::ram20();
        circuit.segments.insert(roles::RAMADDR.to_string(), bits);
        assert!(prove(&mut jt::prover(b"ram-l32"), &circuit, &trace, &public, &private, &inputs).is_err());
    }

    /// Review: public words whose value is 0, at cells the trace reads and never writes (zero cells), are
    /// not M0 cells: the address rounds see each such cell once (its RA entry), and the proof verifies with honest
    /// claims. 16 such cells, odd and even, next to written cells and nonzero public words.
    #[test]
    fn zero_public_words_at_read_only_cells() {
        let (n, l) = (8usize, 12usize);
        let t = 1usize << n;
        let mut rng = TestRng(0x2e70);
        let ro: Vec<u32> = (0..16).map(|i| 2000 + 3 * i).collect();
        let cycles: Vec<Cycle> = (0..t)
            .map(|u| {
                let (a, w) = if u % 2 == 0 { (ro[u / 2 % ro.len()], false) } else { (3000 + (rng.next_u64() % 64) as u32, true) };
                let inc_ram = if w && rng.next_u64().is_multiple_of(2) { rng.next_u64() } else { 0 };
                Cycle { ramaddr: a, inc_ram, ..Cycle::default() }
            })
            .collect();
        let mut public: Vec<(u64, u64)> = ro.iter().map(|&a| (a as u64, 0)).collect();
        public.extend((3000..3008).map(|k| (k, rng.next_u64() | 1)));
        let private: [u64; 16] = std::array::from_fn(|_| rng.next_u64());
        let mut mem: std::collections::HashMap<u64, u64> = public.iter().copied().chain(PRIVATE_WORDS.zip(private)).collect();
        let ramrv: Vec<u64> = cycles
            .iter()
            .map(|c| {
                let w = mem.entry(c.ramaddr as u64).or_insert(0);
                let p = *w;
                *w ^= c.inc_ram;
                p
            })
            .collect();
        let inputs: Vec<Claim> = (0..2)
            .map(|_| {
                let point = rng.ks(WORD_VARS + n);
                Claim { poly: Poly::Virtual(Segment::RamRv), value: word_mle_naive(&ramrv, &point[..WORD_VARS], &point[WORD_VARS..]), point }
            })
            .collect();
        let trace = crate::exec::TraceColumns::new(&cycles);
        let bits: Vec<usize> = (0..l).collect();
        let mut p = jt::prover(b"ram-zero-public");
        let out = prove_bits(&mut p, bits.clone(), &trace, &public, &private, &inputs).unwrap();
        let mut v = jt::verifier(b"ram-zero-public", p.narg());
        let vout = verify_bits(&mut v, bits, &public, &inputs).expect("verifies");
        v.finish().unwrap();
        assert_eq!(out, vout);
        let ra = |rk: &[K], r: &[K]| cycles.iter().enumerate().fold(zero(), |acc, (u, c)| acc + eq_int(r, u as u64) * eq_int(rk, c.ramaddr as u64));
        for c in &out.addr {
            assert_eq!(c.value, ra(&c.rho, &c.point));
        }
    }

    /// A masked-rounds case: name, masks with their coefficients, and the masks as dense tables.
    type Case<'a> = (&'static str, Vec<(K, &'a dyn PartialMle)>, Vec<Vec<K>>);

    /// F as a dense 0/1 table (test oracle of [`PartialMle`]): bind folds the table at the bound coordinates.
    struct DenseMask(Vec<K>);

    impl PartialMle for DenseMask {
        fn bind(&self, r: &[K]) -> Box<dyn Fn(u64) -> K + Sync + '_> {
            let mut t = self.0.clone();
            for &x in r {
                t = (0..t.len() / 2).map(|j| t[2 * j] + x * (t[2 * j] + t[2 * j + 1])).collect();
            }
            Box::new(move |h| t[h as usize])
        }
    }

    /// The sparse address rounds with masks (J6.5, J6.6 "prover") against `Quadratic` on dense vectors: the same
    /// bytes, point and final values. Supports with isolated cells (one sibling absent) and Val-only cells; masks
    /// that are 1 at every absent sibling of a present cell (a random dense table, and the union of the present
    /// cells' pairs as intervals), next to a fixed interval union. Without masks the kernel is the RV64IMAC protocol's.
    #[test]
    fn address_rounds_with_masks_match_the_dense_rounds() {
        use crate::jolt_mode::ram::masks::Mask;
        let mut rng = TestRng(0xa11);
        for (l, density) in [(1usize, 2u64), (2, 2), (5, 3), (9, 4), (12, 8), (12, 64)] {
            let cells = 1usize << l;
            // RA, Val_1, Val_2 on a sparse support; some cells Val-only (RA = 0), some with Val = 0.
            let mut dense = [vec![zero(); cells], vec![zero(); cells], vec![zero(); cells]];
            let mut entries = Vec::new();
            for k in 0..cells {
                if !rng.next_u64().is_multiple_of(density) && k != cells - 1 {
                    continue;
                }
                let e: [K; 3] = match rng.next_u64() % 4 {
                    0 => [zero(), rng.k(), rng.k()],
                    1 => [rng.k(), zero(), zero()],
                    _ => [rng.k(), rng.k(), rng.k()],
                };
                for (d, &x) in dense.iter_mut().zip(&e) {
                    d[k] = x;
                }
                entries.push((k as u64, e));
            }
            let present: std::collections::HashSet<u64> = entries.iter().map(|e| e.0).collect();
            let untouched_siblings = entries.iter().filter(|e| !present.contains(&(e.0 ^ 1))).count();
            if l >= 9 {
                assert!(untouched_siblings > 10, "l={l}: {untouched_siblings}");
            }
            // F = 1 at every absent sibling of a present cell, random elsewhere.
            let f_dense: Vec<K> = (0..cells as u64)
                .map(|k| if !present.contains(&k) && present.contains(&(k ^ 1)) || rng.next_u64().is_multiple_of(2) { one() } else { zero() })
                .collect();
            // The present cells' pairs as merged intervals: 1 at both cells of every pair with a present cell.
            let mut pairs: Vec<(u64, u64)> = Vec::new();
            for &(k, _) in &entries {
                let p = k & !1;
                match pairs.last_mut() {
                    Some(last) if last.1 >= p => last.1 = p + 2,
                    _ => pairs.push((p, p + 2)),
                }
            }
            let pair_mask = Mask(pairs);
            let fixed_mask = Mask(if l > 1 { vec![(1, cells as u64 / 3 + 1), (cells as u64 / 2, cells as u64)] } else { vec![(1, 2)] });
            let interval_table = |m: &Mask| -> Vec<K> { (0..cells as u64).map(|k| if m.0.iter().any(|&(a, b)| a <= k && k < b) { one() } else { zero() }).collect() };
            let dm = DenseMask(f_dense.clone());
            let w = [rng.k(), rng.k()];
            let cs = [rng.k(), rng.k(), rng.k()];
            let cases: [Case<'_>; 3] = [
                ("none", vec![], vec![]),
                ("dense", vec![(cs[0], &dm as &dyn PartialMle)], vec![f_dense.clone()]),
                (
                    "intervals",
                    vec![(cs[1], &pair_mask as &dyn PartialMle), (cs[2], &fixed_mask as &dyn PartialMle)],
                    vec![interval_table(&pair_mask), interval_table(&fixed_mask)],
                ),
            ];
            for (name, masks, tables) in cases {
                let mut p1 = jt::prover(b"masked");
                let (r1, fin1) = address_rounds(&mut p1, entries.clone(), l, w, &masks, 0);
                let mut vecs = dense.to_vec();
                vecs.extend(tables);
                let mut prods = vec![(w[0], 0, 1), (w[1], 0, 2)];
                prods.extend(masks.iter().enumerate().map(|(m, &(c, _))| (c, 0, 3 + m)));
                let mut p2 = jt::prover(b"masked");
                let (r2, fin2) = Quadratic { vecs, prods, lins: vec![] }.prove(&mut p2, 0);
                assert_eq!((r1, fin1.to_vec()), (r2, fin2[..3].to_vec()), "l={l} {name}");
                assert_eq!(p1.narg(), p2.narg(), "l={l} {name}");
            }
        }
    }
}

