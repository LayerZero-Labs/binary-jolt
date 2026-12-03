//! Sparse RAM replay, cycle rows and address sumcheck used by the guest RAM proof.
mod rows;

pub(crate) use rows::{CellFns, Rows};

use crate::field::eq::eq_table;
use crate::protocol::{prove_round, zero, ProverTr, K};
use rayon::prelude::*;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Cycle rounds whose rows are built from the trace ([`Rows`]): the matrix is first stored at this level, at most n
/// and the replay chunk's bits. A virtual round is a pass over the live cycles only, so the stored level can be small;
/// on the captured guests' RAM stages 8 was about 4% faster in sum than 5 to 7, and 9 and 11 gained no more.
/// MAGNETAR_RAM_VIRTUAL (benchmarks only, the A/B knob) sets the count; every count sends the same bytes.
pub(crate) fn virtual_rounds(n: usize) -> usize {
    const VIRTUAL_ROUNDS: usize = 8;
    let most = n.min(CHUNK.trailing_zeros() as usize);
    match std::env::var("MAGNETAR_RAM_VIRTUAL").ok().and_then(|s| s.parse::<usize>().ok()) {
        Some(v) => v.clamp(1, most),
        None => VIRTUAL_ROUNDS.min(most),
    }
}

/// Cycles per chunk of the replay ([`replay`]): a cycle's cell is numbered by its rank among the cells its chunk
/// touches, so the passes over blocks of at most this many aligned cycles index their cells directly.
pub(crate) const CHUNK: usize = 1 << 13;

/// The replayed trace ([`replay`]), for its first `prev.len()` cycles.
pub(crate) struct Replay {
    /// The word at addr[u] before cycle u.
    pub prev: Vec<u64>,
    /// The rank of addr[u] among the distinct addresses of u's chunk of [`CHUNK`] cycles, ascending by address.
    pub rank: Vec<u16>,
    /// Bit u: whether cycle u's cell is live ([`LiveCycles`]).
    pub live: Vec<u64>,
    /// The cycles with a nonzero increment, ascending.
    pub stores: Vec<u32>,
}

/// The word at addr[u] before every cycle u, from M0 and the increments alone (never the read
/// values), the rank of the cycle's cell in its chunk, and the bitmap over the cycles of those whose
/// cell is live: nonzero in M0 or given a nonzero increment by some cycle. `m0` holds M0's nonzero
/// words, ascending.
///
/// Every table is O(T), whatever L (J6.5). Chunks of cycles replay their own increments over the
/// distinct addresses they touch (in-chunk XOR prefixes). The chunks' (address, net increment)
/// entries, sorted by address and then by chunk, form one run per address; a pass over a run from
/// the address's M0 word gives each of its chunks the word at the chunk's start, and tells whether
/// the cell is live.
pub(crate) fn replay(m0: &[(u64, u64)], addr: &[u32], inc: &[u64]) -> Replay {
    const CH: usize = CHUNK;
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
    // Per chunk: its distinct addresses ascending, their net increments, and whether each receives
    // a nonzero increment; each cycle's slot is its address's index there.
    let lists: Vec<_> = prev
        .par_chunks_mut(CH)
        .zip(slot.par_chunks_mut(CH))
        .enumerate()
        .map(|(c, (pv, sl))| {
            // Open addressing: address -> index into the lists.
            let mut keys = vec![0u32; SLOTS];
            let mut vals = vec![EMPTY; SLOTS];
            let (mut addrs, mut net, mut wrote): (Vec<u32>, Vec<u64>, Vec<bool>) = (Vec::new(), Vec::new(), Vec::new());
            let mut stores = Vec::new();
            // The previous cycle's address and index (a run of one address skips the table).
            let mut last: Option<(u32, usize)> = None;
            for (i, (p, s)) in pv.iter_mut().zip(sl.iter_mut()).enumerate() {
                let (a, x) = (addr[c * CH + i], inc[c * CH + i]);
                let k = match last {
                    Some((b, k)) if b == a => k,
                    _ => {
                        let mut h = (a.wrapping_mul(0x9E37_79B1) >> 18) as usize % SLOTS;
                        loop {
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
                        }
                    }
                };
                last = Some((a, k));
                *p = net[k];
                *s = k as u16;
                if x != 0 {
                    net[k] ^= x;
                    wrote[k] = true;
                    stores.push((c * CH + i) as u32);
                }
            }
            // Renumber the chunk's addresses by rank (ascending address).
            let mut order: Vec<u16> = (0..addrs.len() as u16).collect();
            order.sort_unstable_by_key(|&j| addrs[j as usize]);
            let mut rank = vec![0u16; addrs.len()];
            for (r, &j) in order.iter().enumerate() {
                rank[j as usize] = r as u16;
            }
            for s in sl.iter_mut() {
                *s = rank[*s as usize];
            }
            let by_rank = |v: &[u64]| order.iter().map(|&j| v[j as usize]).collect::<Vec<u64>>();
            let net = by_rank(&net);
            let wrote: Vec<bool> = order.iter().map(|&j| wrote[j as usize]).collect();
            let addrs: Vec<u32> = order.iter().map(|&j| addrs[j as usize]).collect();
            (addrs, net, wrote, stores)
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
        lists.par_iter().zip(&offs).flat_map_iter(|((a, _, _, _), &o)| a.iter().enumerate().map(move |(j, &x)| (x as u64) << 32 | (o + j) as u64)).collect();
    let net: Vec<u64> = lists.par_iter().flat_map_iter(|l| l.1.iter().copied()).collect();
    let wrote: Vec<bool> = lists.par_iter().flat_map_iter(|l| l.2.iter().copied()).collect();
    let stores: Vec<u32> = lists.par_iter().flat_map_iter(|l| l.3.iter().copied()).collect();
    // Chunk c's entries: offs[c] .. offs[c] + spans[c].
    let spans: Vec<usize> = lists.iter().map(|l| l.0.len()).collect();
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
    let chunks = offs.par_iter().zip(spans.par_iter());
    prev.par_chunks_mut(CH).zip(slot.par_chunks(CH)).zip(live_cycles.par_chunks_mut(CH / 64)).zip(chunks).for_each(|(((pv, sl), lw), (&o, &d))| {
        // A chunk whose cells all start at word 0 keeps its in-chunk prefixes; one without a live cell has no bits.
        let started = (o..o + d).any(|e| start[e].load(Relaxed) != 0);
        let lives = (o..o + d).any(|e| live[e].load(Relaxed));
        if started {
            for (i, (p, &s)) in pv.iter_mut().zip(sl).enumerate() {
                let e = o + s as usize;
                *p ^= start[e].load(Relaxed);
                lw[i / 64] |= (live[e].load(Relaxed) as u64) << (i % 64);
            }
        } else if lives {
            for (i, &s) in sl.iter().enumerate() {
                lw[i / 64] |= (live[o + s as usize].load(Relaxed) as u64) << (i % 64);
            }
        }
    });
    Replay { prev, rank: slot, live: live_cycles, stores }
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

    /// The first live cycle in [from, to), a word of bits at a time.
    #[inline(always)]
    fn next(&self, from: usize, to: usize) -> Option<usize> {
        let stored = to.min(self.len);
        let mut u = from;
        while u < stored {
            let w = self.bits[u / 64] >> (u % 64);
            if w != 0 {
                let v = u + w.trailing_zeros() as usize;
                if v < stored {
                    return Some(v);
                }
                break;
            }
            u = (u | 63) + 1;
        }
        let v = from.max(self.len);
        (v < to && self.get(self.len - 1)).then_some(v)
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
/// cycles without a RAM access read word 0, usually a zero cell; a block without a live cycle that reads one
/// address gives that cell its high weight at once (its low weights add up to 1). The pairs a block gives do not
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
            // A block of one zero cell (no live cycle, one address): its low weights add up to 1.
            let (base, len) = (h << s, 1usize << s);
            if s >= 6
                && base + len <= self.live.len
                && self.live.bits[base / 64..(base + len) / 64].iter().all(|&w| w == 0)
                && self.addr[base..base + len].iter().all(|&a| a == self.addr[base])
            {
                emit(self.addr[base], eh);
                continue;
            }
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
