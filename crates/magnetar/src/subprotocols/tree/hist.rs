//! Eq-weighted address histograms: the i rounds and the small alphabets' first u round as sums over addresses.

use super::*;

/// Address alphabets small enough for pair histograms (2^(2d) bins).
pub(super) const PAIR_HIST_BITS: usize = 6;
/// Address alphabets small enough for single histograms (2^d bins per thread).
pub(super) const HIST_BITS: usize = 14;

/// Eq-weighted address histograms of one tree at the cycle point tau of its layer claim:
///   single[a] = sum_u eq(tau, u) [a(u) = a],
///   pair[a0 + 2^d a1] = sum_j eq(tau[1..], j) [a(2j) = a0, a(2j+1) = a1] (small alphabets).
pub(super) struct AddrHist {
    pub(super) single: Vec<K>,
    pub(super) pair: Option<Vec<K>>,
    /// Address of each `single` entry when sparse (dense: the entry index).
    pub(super) addrs: Option<std::sync::Arc<Vec<u32>>>,
}

impl AddrHist {
    /// (q0, q_inf) of an i round: sum_a single[a] (s0(a), s_inf(a)) over the histogram's addresses,
    /// with s0(a) = sum_rest L_{0,rest} R_{0,rest} and s_inf(a) = sum_rest (L_0 + L_1)(R_0 + R_1)
    /// at address a (`bs`). Portable/NEON form: unreduced products (one reduction per address for
    /// the rest sums, one per task for the weighted sums); the values are those of `K` arithmetic.
    #[cfg(not(zmm))]
    pub(super) fn isum(&self, bs: &ByteSlots, nrest: usize) -> (K, K) {
        use crate::field::simd::{Mul, Wide, V};
        assert!(4 * nrest <= 32);
        let addr = |k: usize| self.addrs.as_ref().map_or(k as u32, |a| a[k]);
        self.single
            .par_iter()
            .enumerate()
            .with_min_len(1 << 10)
            .fold(
                || (Wide::zero(), Wide::zero()),
                |(mut a, mut b), (k, &w)| {
                    let mut buf = [zero(); 32];
                    bs.add(addr(k), &mut buf[..4 * nrest]);
                    let (mut s0, mut si) = (Wide::zero(), Wide::zero());
                    for rest in 0..nrest {
                        let (l0, l1) = (V::at(&buf, 2 * rest), V::at(&buf, 2 * rest + 1));
                        let (r0, r1) = (V::at(&buf, 2 * nrest + 2 * rest), V::at(&buf, 2 * nrest + 2 * rest + 1));
                        s0.madd2(l0, r0);
                        si.madd2(l0.add(l1), r0.add(r1));
                    }
                    let w = Mul::new(w);
                    a.madd(&w, s0.reduced());
                    b.madd(&w, si.reduced());
                    (a, b)
                },
            )
            .map(|(a, b)| (a.get(), b.get()))
            .reduce(|| (zero(), zero()), |x, y| (x.0 + y.0, x.1 + y.1))
    }
}

impl AddrHist {
    /// [`AddrHist::isum`] with four addresses in the lanes of ZMM registers: their rest products
    /// and their histogram weights are one ZMM product per sum.
    #[cfg(zmm)]
    pub(super) fn isum(&self, bs: &ByteSlots, nrest: usize) -> (K, K) {
        use crate::field::simd::{Mul4, Wide4, V, V4};
        assert!(4 * nrest <= 32);
        let addr = |k: usize| self.addrs.as_ref().map_or(k as u32, |a| a[k]);
        let n = self.single.len();
        (0..n.div_ceil(4))
            .into_par_iter()
            .with_min_len(1 << 8)
            .fold(
                || (Wide4::zero(), Wide4::zero()),
                |(mut a, mut b), q| {
                    let (k0, cnt) = (4 * q, 4.min(n - 4 * q));
                    let mut bufs = [[zero(); 32]; 4];
                    for (i, buf) in bufs.iter_mut().enumerate().take(cnt) {
                        bs.add(addr(k0 + i), &mut buf[..4 * nrest]);
                    }
                    let lane = |off: usize| V4::from_lanes(std::array::from_fn(|i| V::at(&bufs[i], off)));
                    let (mut s0, mut si) = (Wide4::zero(), Wide4::zero());
                    for rest in 0..nrest {
                        let (l0, l1, r0, r1) = (lane(2 * rest), lane(2 * rest + 1), lane(2 * nrest + 2 * rest), lane(2 * nrest + 2 * rest + 1));
                        s0.madd2(l0, r0);
                        si.madd2(l0.add(l1), r0.add(r1));
                    }
                    let w = Mul4::of(V4::from_lanes(std::array::from_fn(|i| if i < cnt { V::at(&self.single, k0 + i) } else { V::zero() })));
                    a.madd(&w, s0.reduced());
                    b.madd(&w, si.reduced());
                    (a, b)
                },
            )
            .map(|(a, b)| (a.sum().get(), b.sum().get()))
            .reduce(|| (zero(), zero()), |x, y| (x.0 + y.0, x.1 + y.1))
    }
}

/// Cycles grouped by address, once per tree, or per set of trees on the same bits (addresses do
/// not change across layers): `order` lists the cycles sorted by address and `groups` holds
/// (address, end offset in `order`) per distinct address. Eq-weighted address histograms of large
/// alphabets are then one sequential pass, which skips one group, `big`, as eq(tau, .) sums to 1
/// over all cycles: address 0 (every cycle without a memory access), whose cycles are not even
/// sorted, or else the largest group.
pub(super) struct AddrGroups {
    order: Vec<u32>,
    groups: Vec<(u32, u32)>,
    big: usize,
    /// The groups' addresses (shared by every histogram).
    addrs: std::sync::Arc<Vec<u32>>,
}

impl AddrGroups {
    /// Cycles sorted by address, cycles ascending within an address; address 0 is an implicit
    /// first group (empty in `order`). Addresses that are already non-decreasing over the nonzero
    /// cycles (the honest τ map of Trees M: ascending M cycles, then padding rows at T - 1) keep
    /// their cycle order; any other order is radix-sorted.
    ///
    /// One scan of the addresses by chunks gives every chunk's nonzero count, so every later pass
    /// writes its outputs in place, chunk by chunk, at offsets known in advance.
    pub(super) fn new(addr: &[u32]) -> Self {
        // Cycle positions are u32 (T = 2^n <= 2^31; the protocol's 32-bit τ caps n at 32): fail loudly
        // rather than wrap if a larger trace ever reaches here.
        assert!(u32::try_from(addr.len()).is_ok(), "AddrGroups: {} positions exceed u32 indices", addr.len());
        let scans: Vec<ChunkScan> = addr.par_chunks(GROUP_CHUNK).map(ChunkScan::of).collect();
        let nonzero: usize = scans.iter().map(|c| c.nonzero as usize).sum();
        let zeros = nonzero < addr.len();
        let sorted = scans.iter().all(|c| c.sorted)
            && scans.iter().filter(|c| c.nonzero > 0).try_fold(0u32, |prev, c| (c.first >= prev).then_some(c.last)).is_some();
        if sorted {
            Self::in_cycle_order(addr, &scans, nonzero, zeros)
        } else {
            Self::by_radix_sort(addr, &scans, nonzero, zeros)
        }
    }

    /// [`AddrGroups::new`] for non-decreasing nonzero addresses: `order` is the nonzero cycles in
    /// cycle order, and a group ends at a nonzero cycle whose next nonzero cycle (in its chunk or a
    /// later one) has another address. One pass writes both.
    fn in_cycle_order(addr: &[u32], scans: &[ChunkScan], nonzero: usize, zeros: bool) -> Self {
        // The first nonzero address after each chunk (0: none).
        let mut next = vec![0u32; scans.len()];
        for c in (0..scans.len().saturating_sub(1)).rev() {
            next[c] = if scans[c + 1].nonzero > 0 { scans[c + 1].first } else { next[c + 1] };
        }
        let ends: Vec<usize> = scans.iter().zip(&next).map(|(c, &nx)| c.changes as usize + (c.nonzero > 0 && c.last != nx) as usize).collect();
        let (order_at, group_at) = (offsets(scans.iter().map(|c| c.nonzero as usize)), offsets(ends.iter().copied()));
        let ngroups = zeros as usize + group_at[scans.len()];
        let mut order: Vec<u32> = crate::runtime::pool::storage(nonzero);
        let mut groups: Vec<(u32, u32)> = Vec::with_capacity(ngroups);
        let (o, g) = (Shared(order.as_mut_ptr()), Shared(groups.as_mut_ptr()));
        addr.par_chunks(GROUP_CHUNK).enumerate().for_each(|(c, chunk)| {
            let (o, g) = (o, g);
            let (mut i, mut k) = (order_at[c], zeros as usize + group_at[c]);
            let mut prev = 0u32;
            for (j, &a) in chunk.iter().enumerate() {
                if a == 0 {
                    continue;
                }
                if prev != 0 && a != prev {
                    // SAFETY: the chunk's groups are k .. k + ends[c] < ngroups (its runs that end in it).
                    unsafe { g.at(k).write((prev, i as u32)) };
                    k += 1;
                }
                // SAFETY: the chunk's nonzero cycles go to order_at[c] .. order_at[c + 1] <= nonzero.
                unsafe { o.at(i).write((c * GROUP_CHUNK + j) as u32) };
                i += 1;
                prev = a;
            }
            if prev != 0 && prev != next[c] {
                // SAFETY: as above (the run open at the chunk's end ends in it).
                unsafe { g.at(k).write((prev, i as u32)) };
            }
        });
        // SAFETY: every entry below the lengths was written above (the passes count what they write).
        unsafe {
            order.set_len(nonzero);
            if zeros {
                groups.as_mut_ptr().write((0, 0));
            }
            groups.set_len(ngroups);
        }
        Self::with_groups(order, groups, zeros)
    }

    /// [`AddrGroups::new`] by radix sort, whatever the order of the addresses.
    fn by_radix_sort(addr: &[u32], scans: &[ChunkScan], nonzero: usize, zeros: bool) -> Self {
        // Keys (address << 32 | cycle) of the nonzero addresses, in cycle order, then sorted by address.
        let bits = 32 - scans.iter().fold(0, |a, c| a | c.or).leading_zeros() as usize;
        let at = offsets(scans.iter().map(|c| c.nonzero as usize));
        let mut keys: Vec<u64> = crate::runtime::pool::storage(nonzero);
        let dst = Shared(keys.as_mut_ptr());
        addr.par_chunks(GROUP_CHUNK).enumerate().for_each(|(c, chunk)| {
            for (i, (j, &a)) in (at[c]..).zip(chunk.iter().enumerate().filter(|(_, &a)| a != 0)) {
                // SAFETY: the chunk's nonzero cycles go to at[c] .. at[c + 1] <= nonzero.
                unsafe { dst.at(i).write((a as u64) << 32 | (c * GROUP_CHUNK + j) as u64) };
            }
        });
        // SAFETY: every key was written above.
        unsafe { keys.set_len(nonzero) };
        let keys = radix_sort_keys(keys, bits);
        // Group ends: the positions whose address differs from the next one's; `order` drops the addresses.
        let addr_of = |i: usize| (keys[i] >> 32) as u32;
        let is_end = |i: usize| i + 1 == keys.len() || addr_of(i) != addr_of(i + 1);
        let mut order: Vec<u32> = crate::runtime::pool::storage(nonzero);
        let o = Shared(order.as_mut_ptr());
        let ends: Vec<usize> = keys
            .par_chunks(GROUP_CHUNK)
            .enumerate()
            .map(|(c, ks)| {
                let i0 = c * GROUP_CHUNK;
                for (j, &k) in ks.iter().enumerate() {
                    // SAFETY: position i0 + j < nonzero, written by this chunk only.
                    unsafe { o.at(i0 + j).write(k as u32) };
                }
                (i0..i0 + ks.len()).filter(|&i| is_end(i)).count()
            })
            .collect();
        // SAFETY: every position was written above.
        unsafe { order.set_len(nonzero) };
        let group_at = offsets(ends.iter().copied());
        let ngroups = zeros as usize + group_at[ends.len()];
        let mut groups: Vec<(u32, u32)> = Vec::with_capacity(ngroups);
        let g = Shared(groups.as_mut_ptr());
        (0..ends.len()).into_par_iter().for_each(|c| {
            let chunk_ends = (c * GROUP_CHUNK..((c + 1) * GROUP_CHUNK).min(keys.len())).filter(|&i| is_end(i));
            for (k, i) in (zeros as usize + group_at[c]..).zip(chunk_ends) {
                // SAFETY: the chunk's group ends go to k .. (its offset + ends[c]) <= ngroups.
                unsafe { g.at(k).write((addr_of(i), i as u32 + 1)) };
            }
        });
        // SAFETY: as in `in_cycle_order`.
        unsafe {
            if zeros {
                groups.as_mut_ptr().write((0, 0));
            }
            groups.set_len(ngroups);
        }
        crate::runtime::pool::give(keys);
        Self::with_groups(order, groups, zeros)
    }

    fn with_groups(order: Vec<u32>, groups: Vec<(u32, u32)>, zeros: bool) -> Self {
        let size = |k: usize| groups[k].1 - if k == 0 { 0 } else { groups[k - 1].1 };
        // The last largest group (rayon keeps the later of equal maxima, as std does).
        let big = if zeros { 0 } else { (0..groups.len()).into_par_iter().with_min_len(GROUP_CHUNK).max_by_key(|&k| size(k)).unwrap_or(0) };
        let addrs = std::sync::Arc::new(groups.par_iter().with_min_len(GROUP_CHUNK).map(|&(a, _)| a).collect());
        AddrGroups { order, groups, big, addrs }
    }

    /// single[k] = sum over the cycles u of group k of eq(tau, u).
    pub(super) fn hist(&self, tau: &[K]) -> AddrHist {
        let split = tau.len() / 2;
        let (lo, hi) = (eq_table(&tau[..split]), eq_table(&tau[split..]));
        let mask = (1usize << split) - 1;
        #[cfg(zmm)]
        let w = |u: u32| lo[u as usize & mask] * hi[u as usize >> split];
        // Segmented sums over fixed chunks of `order` (groups may be very unequal), outside the
        // largest group.
        const CHUNK: usize = 1 << 14;
        let (b0, b1) = (if self.big == 0 { 0 } else { self.groups[self.big - 1].1 as usize }, self.groups[self.big].1 as usize);
        let chunks: Vec<(usize, usize)> =
            [(0, b0), (b1, self.order.len())].into_iter().flat_map(|(lo, hi)| (lo..hi).step_by(CHUNK).map(move |s| (s, (s + CHUNK).min(hi)))).collect();
        // Each chunk writes the sums of the groups that start in it straight into `single`, and
        // returns only the partial sum of the group it starts inside of; no per-group list and no
        // serial pass over the groups. x86-64: four cycles' eq products per ZMM product; other
        // targets: unreduced products, one reduction per group and chunk.
        let single = {
            #[cfg(zmm)]
            use crate::field::simd::{mul4, V4, V};
            #[cfg(not(zmm))]
            use crate::field::simd::{Wide, V};
            #[derive(Clone, Copy)]
            struct Out(*mut K);
            // SAFETY: each group's entry is written by the one chunk where the group starts.
            unsafe impl Send for Out {}
            unsafe impl Sync for Out {}
            let mut single: Vec<K> = crate::runtime::pool::take(self.groups.len());
            let out = Out(single.as_mut_ptr());
            let start = |g: usize| if g == 0 { 0 } else { self.groups[g - 1].1 as usize };
            let heads: Vec<(usize, K)> = chunks
                .into_par_iter()
                .filter_map(|(s, e)| {
                    // The Send wrapper whole: the closure would otherwise capture its raw-pointer field alone.
                    #[allow(clippy::redundant_locals)]
                    let out = out;
                    let mut g = self.groups.partition_point(|&(_, end)| end as usize <= s);
                    let first = (g, start(g) < s);
                    let mut head = None;
                    let close = |g: usize, acc: K, head: &mut Option<(usize, K)>| {
                        if g == first.0 && first.1 {
                            *head = Some((g, acc));
                        } else {
                            // SAFETY: group g starts in this chunk (see `Out`), g < groups.len().
                            unsafe { *out.0.add(g) = acc };
                        }
                    };
                    #[cfg(zmm)]
                    let acc = {
                        let mut acc = zero();
                        let mut i = s;
                        while i < e {
                            let n = (e - i).min(4);
                            let p: [V; 4] = if n == 4 {
                                let us: [usize; 4] = std::array::from_fn(|k| self.order[i + k] as usize);
                                mul4(V4::from_lanes(us.map(|u| V::at(&lo, u & mask))), V4::from_lanes(us.map(|u| V::at(&hi, u >> split)))).lanes()
                            } else {
                                std::array::from_fn(|k| if k < n { V::of(w(self.order[i + k])) } else { V::zero() })
                            };
                            for (k, pk) in p.into_iter().enumerate().take(n) {
                                while self.groups[g].1 as usize <= i + k {
                                    close(g, acc, &mut head);
                                    acc = zero();
                                    g += 1;
                                }
                                acc += pk.get();
                            }
                            i += n;
                        }
                        acc
                    };
                    #[cfg(not(zmm))]
                    let acc = {
                        let mut acc = Wide::zero();
                        for i in s..e {
                            while self.groups[g].1 as usize <= i {
                                close(g, acc.get(), &mut head);
                                acc = Wide::zero();
                                g += 1;
                            }
                            let u = self.order[i] as usize;
                            acc.madd2(V::at(&lo, u & mask), V::at(&hi, u >> split));
                        }
                        acc.get()
                    };
                    close(g, acc, &mut head);
                    head
                })
                .collect();
            for (g, v) in heads {
                single[g] += v;
            }
            // eq(tau, .) sums to 1 over all cycles: the big group (no chunk visits it; its entry is
            // stale pooled storage) gets the rest.
            single[self.big] = zero();
            single[self.big] = one() + single.par_iter().copied().reduce(zero, |a, b| a + b);
            single
        };
        AddrHist { single, pair: None, addrs: Some(self.addrs.clone()) }
    }
}

/// Cycles per chunk of the passes that build [`AddrGroups`].
const GROUP_CHUNK: usize = 1 << 14;

/// One chunk of addresses as [`AddrGroups::new`] scans it (over its nonzero entries).
#[derive(Clone, Copy)]
struct ChunkScan {
    nonzero: u32,
    /// OR of the entries.
    or: u32,
    /// The first and last nonzero entries (0 when there are none).
    first: u32,
    last: u32,
    /// Whether the nonzero entries are non-decreasing.
    sorted: bool,
    /// Nonzero entries that differ from the nonzero entry before them in the chunk.
    changes: u32,
}

impl ChunkScan {
    fn of(chunk: &[u32]) -> Self {
        let mut s = ChunkScan { nonzero: 0, or: 0, first: 0, last: 0, sorted: true, changes: 0 };
        for &a in chunk.iter().filter(|&&a| a != 0) {
            if s.nonzero == 0 {
                s.first = a;
            } else if a != s.last {
                s.changes += 1;
                s.sorted &= a > s.last;
            }
            s.last = a;
            s.or |= a;
            s.nonzero += 1;
        }
        s
    }
}

/// Exclusive prefix sums of `counts`, with the total last.
fn offsets(counts: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut at = vec![0];
    for c in counts {
        at.push(at.last().unwrap() + c);
    }
    at
}

/// Sort keys (a << 32 | u), u ascending and a < 2^bits, by address, stably: least-significant-digit passes of at most
/// `DIGIT` bits, each a count and a scatter over parts of at least `PART_KEYS` keys (at most one per thread).
fn radix_sort_keys(mut keys: Vec<u64>, bits: usize) -> Vec<u64> {
    const DIGIT: usize = 11;
    const PART_KEYS: usize = 1 << 15;
    let n = keys.len();
    if bits == 0 || n < 2 {
        return keys;
    }
    let passes = bits.div_ceil(DIGIT);
    let digit = bits.div_ceil(passes);
    let buckets = 1usize << digit;
    let part_len = n.div_ceil((n / PART_KEYS).clamp(1, rayon::current_num_threads()));
    let parts = n.div_ceil(part_len);
    // Every pass writes all n slots (stale pooled storage is fine).
    let mut tmp: Vec<u64> = crate::runtime::pool::take(n);
    // Per part, its count of each bucket, then the start of its run of that bucket.
    let mut runs = vec![0usize; parts * buckets];
    for p in 0..passes {
        let shift = 32 + p * digit;
        let mask = (buckets - 1) as u64;
        runs.par_chunks_mut(buckets).zip(keys.par_chunks(part_len)).for_each(|(h, c)| {
            h.fill(0);
            for &k in c {
                h[((k >> shift) & mask) as usize] += 1;
            }
        });
        // Starts of the (part, bucket) runs: bucket-major, part-minor (stable).
        let mut at = 0usize;
        for b in 0..buckets {
            for q in 0..parts {
                let r = &mut runs[q * buckets + b];
                (*r, at) = (at, at + *r);
            }
        }
        let dst = Shared(tmp.as_mut_ptr());
        keys.par_chunks(part_len).zip(runs.par_chunks_mut(buckets)).for_each(|(c, st)| {
            for &k in c {
                let b = ((k >> shift) & mask) as usize;
                // SAFETY: the (part, bucket) runs partition 0..n and each part writes only its runs.
                unsafe { dst.at(st[b]).write(k) };
                st[b] += 1;
            }
        });
        std::mem::swap(&mut keys, &mut tmp);
    }
    crate::runtime::pool::give(tmp);
    keys
}

/// A pointer for disjoint parallel writes.
pub(super) struct Shared<T>(pub(super) *mut T);
impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Shared<T> {}
// SAFETY: only used for disjoint writes (see the passes that build `AddrGroups` and `radix_sort_keys`).
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> {
    /// The element pointer at `i`; taking `self` whole keeps closures capturing the `Send` wrapper, not its field.
    ///
    /// # Safety
    /// `i` is within the allocation, as for [`pointer::add`].
    pub(super) unsafe fn at(self, i: usize) -> *mut T {
        // SAFETY: by the caller.
        unsafe { self.0.add(i) }
    }
}

/// One pass over the cycle pairs for all trees of a layer. Padding-aware: the blocks of cycle pairs
/// within `tail` (cycle pairs of the planes' tail) are skipped, and the tail pair's bin takes their
/// eq mass.
pub(super) fn addr_hists(trees: &[TreeLayer], ivars: usize, pairs: bool, tail: &std::ops::Range<usize>) -> Vec<AddrHist> {
    let n = trees[0].point.len() - ivars;
    let rests: Vec<&[K]> = trees.iter().map(|tl| &tl.point[ivars + 1..]).collect();
    let split = (n - 1) / 2;
    let lo: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[..split])).collect();
    let hi: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[split..])).collect();
    let lo_len = 1usize << split;
    // Per tree: pair bins (one per pair), or even and odd single bins (2 x 2^d).
    let bins: Vec<usize> = trees.iter().map(|tl| if pairs { tl.pairs.as_ref().expect("small alphabet").count() } else { 2 << tl.d }).collect();
    let init = || -> Vec<Vec<K>> { bins.iter().map(|&b| vec![zero(); b]).collect() };
    // Pair bins: a block's low eq weights are summed per pair first (additions only), then each pair the block touched
    // takes its sum times the block's high weight. A pair whose partial sum returns to zero is listed again and adds
    // zero the second time.
    let scratch = || -> Vec<(Vec<K>, Vec<u16>)> { bins.iter().map(|&b| if pairs { (vec![zero(); b], Vec::with_capacity(lo_len.min(b))) } else { (Vec::new(), Vec::new()) }).collect() };
    let hole = crate::subprotocols::sumcheck::tail::hole_blocks(hi[0].len(), lo_len, tail);
    let mut hs = (0..hi[0].len())
        .into_par_iter()
        .with_min_len((1usize << 12).div_ceil(lo_len).max(1))
        .filter(|h| !hole.contains(h))
        .fold(
            || (init(), scratch()),
            |(mut hs, mut sc), h| {
                for (ti, tl) in trees.iter().enumerate() {
                    let (eh, el, hst) = (hi[ti][h], &lo[ti], &mut hs[ti]);
                    let j0 = h * lo_len;
                    match (pairs, &tl.pairs) {
                        (true, Some(pr)) => {
                            let (acc, touched) = &mut sc[ti];
                            for (&e, &p) in el.iter().zip(&pr.ids()[j0..j0 + lo_len]) {
                                let a = &mut acc[p as usize];
                                if *a == zero() {
                                    touched.push(p);
                                }
                                *a += e;
                            }
                            for p in touched.drain(..) {
                                hst[p as usize] += eh * std::mem::replace(&mut acc[p as usize], zero());
                            }
                        }
                        (true, None) => unreachable!("pair histograms of a wide alphabet"),
                        (false, _) => {
                            for (k, &e) in el.iter().enumerate() {
                                let j = j0 + k;
                                let w = e * eh;
                                hst[tl.addr[2 * j] as usize] += w;
                                hst[(1 << tl.d) + tl.addr[2 * j + 1] as usize] += w;
                            }
                        }
                    }
                }
                (hs, sc)
            },
        )
        .map(|(hs, _)| hs)
        .reduce(init, |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                for (p, q) in x.iter_mut().zip(y) {
                    *p += q;
                }
            }
            a
        });
    if !hole.is_empty() {
        let j = tail.start;
        for (ti, tl) in trees.iter().enumerate() {
            let mass = crate::subprotocols::sumcheck::tail::hole_mass(&hi[ti], hole.clone());
            let hst = &mut hs[ti];
            match (pairs, &tl.pairs) {
                (true, Some(pr)) => hst[pr.ids()[j] as usize] += mass,
                (true, None) => unreachable!("pair histograms of a wide alphabet"),
                (false, _) => {
                    hst[tl.addr[2 * j] as usize] += mass;
                    hst[(1 << tl.d) + tl.addr[2 * j + 1] as usize] += mass;
                }
            }
        }
    }
    trees
        .iter()
        .zip(hs)
        .map(|(tl, h)| {
            let t0 = tl.point[ivars];
            // Even and odd single bins per address slot (pairs) or address.
            let (even, odd, addrs): (Vec<K>, Vec<K>, _) = if pairs {
                let pr = tl.pairs.as_ref().unwrap();
                let mut e = vec![zero(); pr.slot_count()];
                let mut o = vec![zero(); pr.slot_count()];
                for (p, &w) in h.iter().enumerate() {
                    let (s0, s1) = pr.slots(p);
                    e[s0] += w;
                    o[s1] += w;
                }
                (e, o, if let Pairs::Numbered { addrs, .. } = pr { Some(addrs.clone()) } else { None })
            } else {
                let size = 1usize << tl.d;
                (h[..size].to_vec(), h[size..].to_vec(), None)
            };
            // eq(tau, 2j + x) = eq(tau_0, x) eq(tau[1..], j).
            let single = even.iter().zip(&odd).map(|(&e, &o)| (one() + t0) * e + t0 * o).collect();
            AddrHist { single, pair: pairs.then_some(h), addrs }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    /// The groups by a stable sort: (order, groups, big).
    fn reference(addr: &[u32]) -> (Vec<u32>, Vec<(u32, u32)>, usize) {
        let zeros = addr.contains(&0);
        let mut order: Vec<u32> = (0..addr.len() as u32).filter(|&u| addr[u as usize] != 0).collect();
        order.sort_by_key(|&u| addr[u as usize]);
        let mut groups: Vec<(u32, u32)> = if zeros { vec![(0, 0)] } else { Vec::new() };
        for i in 0..order.len() {
            if i + 1 == order.len() || addr[order[i] as usize] != addr[order[i + 1] as usize] {
                groups.push((addr[order[i] as usize], i as u32 + 1));
            }
        }
        let size = |k: usize| groups[k].1 - if k == 0 { 0 } else { groups[k - 1].1 };
        let big = if zeros { 0 } else { (0..groups.len()).max_by_key(|&k| size(k)).unwrap_or(0) };
        (order, groups, big)
    }

    /// Address lists: sorted and unsorted, with and without zeros, all zeros, one address, wide and narrow.
    fn cases(n: usize) -> Vec<(&'static str, Vec<u32>)> {
        let mut rng = TestRng(n as u64 + 7);
        let mut out = Vec::new();
        let random = |rng: &mut TestRng, bits: u32, zero_in: u64| -> Vec<u32> {
            (0..n).map(|_| if zero_in > 0 && rng.next_u64().is_multiple_of(zero_in) { 0 } else { 1 + (rng.next_u64() as u32 & ((1u32 << bits) - 1)) }).collect()
        };
        out.push(("unsorted, wide, zeros", random(&mut rng, 26, 3)));
        out.push(("unsorted, 16 bits, no zeros", random(&mut rng, 16, 0)));
        out.push(("unsorted, 5 bits, zeros", random(&mut rng, 5, 2)));
        out.push(("unsorted, 31 bits, zeros", random(&mut rng, 31, 5)));
        let mut sorted = random(&mut rng, 12, 0);
        sorted.sort_unstable();
        out.push(("sorted, no zeros", sorted.clone()));
        for (u, a) in sorted.iter_mut().enumerate() {
            if u % 3 == 1 || (u / 5000) % 2 == 1 {
                *a = 0;
            }
        }
        out.push(("sorted, zeros and empty chunks", sorted));
        out.push(("all zeros", vec![0; n]));
        out.push(("one address", vec![9; n]));
        let mut runs: Vec<u32> = (0..n as u32).map(|u| 1 + u / 4096).collect();
        runs[n - 1] = 0;
        out.push(("sorted runs across chunks, zero last", runs));
        out
    }

    #[test]
    fn groups_equal_a_stable_sort_and_histograms_the_direct_sums() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for n in [2, 64, 1 << 10, 3 << 14, 1 << 17] {
            for (name, addr) in cases(n) {
                let g = pool.install(|| AddrGroups::new(&addr));
                let (order, groups, big) = reference(&addr);
                assert_eq!(g.order, order, "{name}, n {n}: order");
                assert_eq!(g.groups, groups, "{name}, n {n}: groups");
                assert_eq!(g.big, big, "{name}, n {n}: big");
                assert_eq!(*g.addrs, groups.iter().map(|&(a, _)| a).collect::<Vec<_>>(), "{name}, n {n}: addresses");
                if !n.is_power_of_two() {
                    continue;
                }
                let tau = TestRng(n as u64).ks(n.trailing_zeros() as usize);
                let e = eq_table(&tau);
                let h = pool.install(|| g.hist(&tau));
                let direct: Vec<K> = groups.iter().map(|&(a, _)| (0..n).filter(|&u| addr[u] == a).fold(zero(), |s, u| s + e[u])).collect();
                assert_eq!(h.single, direct, "{name}, n {n}: histogram");
            }
        }
    }

    #[test]
    fn radix_sort_is_stable_for_every_digit_split() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for bits in [1, 8, 11, 12, 22, 23, 32] {
            let mut rng = TestRng(bits as u64);
            let n = 5 << 15;
            let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
            let keys: Vec<u64> = (0..n as u64).map(|u| ((rng.next_u64() as u32 & mask) as u64) << 32 | u).collect();
            let mut want = keys.clone();
            want.sort_by_key(|&k| k >> 32);
            assert_eq!(pool.install(|| radix_sort_keys(keys, bits)), want, "{bits} bits");
        }
    }

    /// The pair histograms of a layer's pass (per block: summed per pair, then weighed) are the direct eq-weighted
    /// counts of every pair, with and without a tail, for few pairs and for every pair occurring.
    #[test]
    fn pair_histograms_are_the_direct_sums() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut rng = TestRng(31);
        for (d, distinct, n, tail) in [(3, 2, 12, 0..0), (6, 64, 14, 0..0), (7, 40, 15, 3000..1 << 14), (2, 4, 9, 200..256)] {
            let pick: Vec<u32> = (0..distinct).map(|_| rng.next_u64() as u32 & ((1 << d) - 1)).collect();
            let mut addr: Vec<u32> = (0..1usize << n).map(|_| pick[rng.next_u64() as usize % distinct]).collect();
            // The tail's cycle pairs hold one pair.
            for j in tail.clone() {
                addr[2 * j] = pick[0];
                addr[2 * j + 1] = pick[1 % distinct];
            }
            let trees: Vec<TreeLayer> = (0..2)
                .map(|_| TreeLayer { pairs: Pairs::new(&addr, d), addr: addr.clone(), rho: rng.ks(d), d, point: rng.ks(n + 1), claim: zero() })
                .collect();
            let hs = pool.install(|| addr_hists(&trees, 1, true, &tail));
            for (tl, h) in trees.iter().zip(&hs) {
                let pr = tl.pairs.as_ref().unwrap();
                let e = eq_table(&tl.point[2..]);
                let mut want = vec![zero(); pr.count()];
                for (j, &p) in pr.ids().iter().enumerate() {
                    want[p as usize] += e[j];
                }
                assert_eq!(h.pair.as_ref().unwrap(), &want, "d {d}, {distinct} addresses, tail {tail:?}");
            }
        }
    }
}
