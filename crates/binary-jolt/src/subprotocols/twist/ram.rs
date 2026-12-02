//! Sparse RAM replay and address sumcheck used by the guest RAM proof.
use super::sparse::{Level, Meta, MultiFold, Sink, Source, TailRow};
use crate::field::eq::eq_table;
use crate::protocol::{one, prove_round, zero, ProverTr, K};
use rayon::prelude::*;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// The word at addr[u] before every cycle u, from M0 and the increments alone (never the read
/// values), and the bitmap over the cycles of those whose cell is live: nonzero in M0 or given a
/// nonzero increment by some cycle. `m0` holds M0's nonzero words, ascending.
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
    // lists is below CH and never EMPTY; every u32 is a key, word 2^32 - 1 at L = 32 included.
    const EMPTY: u16 = u16::MAX;
    const _: () = assert!(CH < EMPTY as usize);
    let t = addr.len();
    // An entry's position in the sort key's low half.
    assert!(t as u64 <= 1 << 32, "at most 2^32 cycles");
    // Every slot of prev and slot is written below (stale pooled storage is fine).
    let mut prev: Vec<u64> = crate::runtime::pool::take(t);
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
    /// The trace source of the first cycle round (also Jolt's, `twist::guest_ram`): the replay's words and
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
    #[allow(clippy::needless_range_loop)]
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
                let v = crate::subprotocols::sumcheck::tail::hole_mass(&e[j], pairs..all) * f[q];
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
    let (lo, hi) = (eq_table(&r_t[..s]), crate::field::eq::eq_table_par(&r_t[s..]));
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
        let mass = crate::subprotocols::sumcheck::tail::hole_mass(&hi, read.len()..hi.len());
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

/// A public function F on {0,1}^L that the sparse address rounds multiply by RA (Jolt's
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

/// The address terms of a sparse address sumcheck over slot vectors f_0..f_{S-1}:
///   sum_k (sum_(c, a, b) c f_a(k) f_b(k) + sum_(c, h) c f_h(k) + sum_(c, a, F) c f_a(k) F(k)),
/// products of two slots, linear slots, and slots times public masks F ([`PartialMle`]).
pub(crate) struct AddressTerms<'a> {
    pub prods: Vec<(K, usize, usize)>,
    pub lins: Vec<(K, usize)>,
    pub masks: Vec<(K, usize, &'a dyn PartialMle)>,
}

/// The address rounds (degree 2) of [`AddressTerms`] on the support of the slots: `entries` (k
/// ascending) hold every k where some slot is nonzero, so absent cells are zero there (a dense
/// table is the support of every cell). The masks need not vanish off the support: every round
/// evaluates them at both cells of each pair it visits; a pair whose masked slot is 0 at both cells
/// adds nothing to that term. Each round sends (q(0), q(1) + q(0) + q(inf), q(inf)). Returns the
/// point and every slot there (the verifier evaluates the masks itself).
pub(crate) fn address_rounds<P: ProverTr + ?Sized, const S: usize>(
    tr: &mut P,
    mut entries: Vec<(u64, [K; S])>,
    l: usize,
    terms: &AddressTerms,
    grind: u32,
) -> (Vec<K>, [K; S]) {
    let mut point = Vec::with_capacity(l);
    let (np, nl, nm) = (terms.prods.len(), terms.lins.len(), terms.masks.len());
    let width = 3 * np + 2 * nl + 3 * nm;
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
        let pair = |i: usize, e: &[(u64, [K; S])]| -> (usize, [K; S], [K; S]) {
            let (k, x) = e[i];
            match e.get(i + 1) {
                Some(&(k1, y)) if k1 >> 1 == k >> 1 => (2, x, y),
                _ if k & 1 == 0 => (1, x, [zero(); S]),
                _ => (1, [zero(); S], x),
            }
        };
        // F~(r_k[..round] ‖ h) for the free coordinates h.
        let fs: Vec<_> = terms.masks.iter().map(|(_, _, f)| f.bind(&point)).collect();
        // Per part: [X = 0, 1, inf] per product, [X = 0, 1] per linear slot, [X = 0, 1, inf] per mask.
        let sums = cuts
            .par_windows(2)
            .map(|c| {
                let mut s = vec![zero(); width];
                let mut i = c[0];
                while i < c[1] {
                    let (step, x, y) = pair(i, &entries);
                    for (sp, &(_, a, b)) in s.chunks_mut(3).zip(&terms.prods) {
                        sp[0] += x[a] * x[b];
                        sp[1] += y[a] * y[b];
                        sp[2] += (x[a] + y[a]) * (x[b] + y[b]);
                    }
                    for (sl, &(_, h)) in s[3 * np..].chunks_mut(2).zip(&terms.lins) {
                        sl[0] += x[h];
                        sl[1] += y[h];
                    }
                    for ((sm, &(_, a, _)), f) in s[3 * np + 2 * nl..].chunks_mut(3).zip(&terms.masks).zip(&fs) {
                        if x[a] != zero() || y[a] != zero() {
                            // Both siblings, present or not.
                            let h = entries[i].0 & !1;
                            let (f0, f1) = (f(h), f(h | 1));
                            sm[0] += x[a] * f0;
                            sm[1] += y[a] * f1;
                            sm[2] += (x[a] + y[a]) * (f0 + f1);
                        }
                    }
                    i += step;
                }
                s
            })
            .reduce(
                || vec![zero(); width],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        drop(fs);
        let mut q = [zero(); 3];
        for (sp, &(c, _, _)) in sums.chunks(3).zip(&terms.prods) {
            for j in 0..3 {
                q[j] += c * sp[j];
            }
        }
        for (sl, &(c, _)) in sums[3 * np..].chunks(2).zip(&terms.lins) {
            q[0] += c * sl[0];
            q[1] += c * sl[1];
        }
        for (sm, &(c, _, _)) in sums[3 * np + 2 * nl..].chunks(3).zip(&terms.masks) {
            for j in 0..3 {
                q[j] += c * sm[j];
            }
        }
        let [q0, q1, qi] = q;
        let r = prove_round(tr, &[q0, q1 + q0 + qi, qi], grind);
        point.push(r);
        let parts: Vec<Vec<(u64, [K; S])>> = cuts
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
    let fin = entries.first().map_or([zero(); S], |e| e.1);
    (point, fin)
}
