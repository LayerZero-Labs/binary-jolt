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
    /// sum_a single[a] f(a) over the histogram's addresses (in parallel).
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    pub(super) fn sum2(&self, f: impl Fn(u32) -> (K, K) + Sync) -> (K, K) {
        let addr = |k: usize| self.addrs.as_ref().map_or(k as u32, |a| a[k]);
        self.single
            .par_iter()
            .enumerate()
            .with_min_len(1 << 10)
            .map(|(k, &w)| {
                let (x, y) = f(addr(k));
                (w * x, w * y)
            })
            .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1))
    }
}

impl AddrHist {
    /// `sum2(|a| i_round_value(bs, a, nrest))` with four addresses in the lanes of ZMM registers:
    /// their rest products and their histogram weights are one ZMM product per sum.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    pub(super) fn isum(&self, bs: &ByteSlots, nrest: usize) -> (K, K) {
        use crate::simd::{Mul4, Wide4, V, V4};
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
    pub(super) fn new(addr: &[u32]) -> Self {
        // Cycle positions are u32 (T = 2^n <= 2^31; the protocol's 32-bit τ caps n at 32): fail loudly
        // rather than wrap if a larger trace ever reaches here.
        assert!(u32::try_from(addr.len()).is_ok(), "AddrGroups: {} positions exceed u32 indices", addr.len());
        let zeros = addr.par_iter().any(|&a| a == 0);
        if !nonzero_sorted(addr) {
            return Self::by_radix_sort(addr, zeros);
        }
        let order: Vec<u32> = if zeros {
            (0..addr.len() as u32).into_par_iter().filter(|&u| addr[u as usize] != 0).collect()
        } else {
            (0..addr.len() as u32).into_par_iter().collect()
        };
        let at = |i: usize| addr[order[i] as usize];
        let groups = Self::groups_of(order.len(), zeros, at);
        Self::with_groups(order, groups, zeros)
    }

    /// [`AddrGroups::new`] by radix sort, whatever the order of the addresses.
    fn by_radix_sort(addr: &[u32], zeros: bool) -> Self {
        // Keys (address << 32 | cycle) of the nonzero addresses sorted by address, then cycle.
        let bits = 32 - addr.par_iter().copied().reduce(|| 0, |a, b| a | b).leading_zeros() as usize;
        let keys = if zeros {
            let keys = addr.par_iter().enumerate().filter(|&(_, &a)| a != 0).map(|(u, &a)| (a as u64) << 32 | u as u64).collect();
            radix_sort_keys(keys, bits)
        } else {
            radix_sort_by_address(addr, bits)
        };
        let groups = Self::groups_of(keys.len(), zeros, |i| (keys[i] >> 32) as u32);
        let order = keys.par_iter().map(|&k| k as u32).collect();
        crate::pool::give(keys);
        Self::with_groups(order, groups, zeros)
    }

    /// (address, end offset) of every group of `len` sorted positions, position i at address
    /// `at(i)`, after the implicit address-0 group when there are zeros.
    fn groups_of(len: usize, zeros: bool, at: impl Fn(usize) -> u32 + Sync + Send) -> Vec<(u32, u32)> {
        // Group ends: the positions whose address differs from the next one's.
        let ends = (0..len).into_par_iter().filter(|&i| i + 1 == len || at(i) != at(i + 1)).map(|i| (at(i), i as u32 + 1));
        zeros.then_some((0, 0)).into_par_iter().chain(ends).collect()
    }

    fn with_groups(order: Vec<u32>, groups: Vec<(u32, u32)>, zeros: bool) -> Self {
        let size = |k: usize| groups[k].1 - if k == 0 { 0 } else { groups[k - 1].1 };
        // The last largest group (rayon keeps the later of equal maxima, as std does).
        let big = if zeros { 0 } else { (0..groups.len()).into_par_iter().max_by_key(|&k| size(k)).unwrap_or(0) };
        let addrs = std::sync::Arc::new(groups.par_iter().map(|&(a, _)| a).collect());
        AddrGroups { order, groups, big, addrs }
    }

    /// single[k] = sum over the cycles u of group k of eq(tau, u).
    pub(super) fn hist(&self, tau: &[K]) -> AddrHist {
        let split = tau.len() / 2;
        let (lo, hi) = (eq_table(&tau[..split]), eq_table(&tau[split..]));
        let mask = (1usize << split) - 1;
        let w = |u: u32| lo[u as usize & mask] * hi[u as usize >> split];
        // Segmented sums over fixed chunks of `order` (groups may be very unequal), outside the
        // largest group.
        const CHUNK: usize = 1 << 14;
        let (b0, b1) = (if self.big == 0 { 0 } else { self.groups[self.big - 1].1 as usize }, self.groups[self.big].1 as usize);
        let chunks: Vec<(usize, usize)> =
            [(0, b0), (b1, self.order.len())].into_iter().flat_map(|(lo, hi)| (lo..hi).step_by(CHUNK).map(move |s| (s, (s + CHUNK).min(hi)))).collect();
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        let single = {
            let parts: Vec<Vec<(usize, K)>> = chunks
                .into_par_iter()
                .map(|(s, e)| {
                    let mut g = self.groups.partition_point(|&(_, end)| end as usize <= s);
                    let (mut out, mut acc) = (Vec::new(), zero());
                    for i in s..e {
                        while self.groups[g].1 as usize <= i {
                            out.push((g, acc));
                            acc = zero();
                            g += 1;
                        }
                        acc += w(self.order[i]);
                    }
                    out.push((g, acc));
                    out
                })
                .collect();
            let mut single = vec![zero(); self.groups.len()];
            for (g, v) in parts.into_iter().flatten() {
                single[g] += v;
            }
            single[self.big] = single.iter().fold(one(), |a, &x| a + x);
            single
        };
        // x86-64: each chunk writes the sums of the groups that start in it straight into `single`
        // (four cycles' eq products per ZMM product), and returns only the partial sum of the group
        // it starts inside of; no per-group list and no serial pass over the groups.
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        let single = {
            use crate::simd::{mul4, V4, V};
            #[derive(Clone, Copy)]
            struct Out(*mut K);
            // SAFETY: each group's entry is written by the one chunk where the group starts.
            unsafe impl Send for Out {}
            unsafe impl Sync for Out {}
            let mut single: Vec<K> = crate::pool::take(self.groups.len());
            let out = Out(single.as_mut_ptr());
            let start = |g: usize| if g == 0 { 0 } else { self.groups[g - 1].1 as usize };
            let heads: Vec<(usize, K)> = chunks
                .into_par_iter()
                .filter_map(|(s, e)| {
                    let out = out;
                    let mut g = self.groups.partition_point(|&(_, end)| end as usize <= s);
                    let first = (g, start(g) < s);
                    let mut head = None;
                    let mut acc = zero();
                    let close = |g: usize, acc: K, head: &mut Option<(usize, K)>| {
                        if g == first.0 && first.1 {
                            *head = Some((g, acc));
                        } else {
                            // SAFETY: group g starts in this chunk (see `Out`), g < groups.len().
                            unsafe { *out.0.add(g) = acc };
                        }
                    };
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

/// Whether the nonzero entries of `addr` are non-decreasing (zeros anywhere): per chunk its first
/// and last nonzero entry, then the chunks in order.
fn nonzero_sorted(addr: &[u32]) -> bool {
    let ends: Option<Vec<(u32, u32)>> = addr
        .par_chunks(1 << 16)
        .map(|c| {
            let (mut first, mut last) = (0u32, 0u32);
            for &a in c.iter().filter(|&&a| a != 0) {
                if a < last {
                    return None;
                }
                if first == 0 {
                    first = a;
                }
                last = a;
            }
            Some((first, last))
        })
        .collect();
    ends.is_some_and(|ends| ends.iter().filter(|&&(first, _)| first != 0).try_fold(0u32, |prev, &(first, last)| (first >= prev).then_some(last)).is_some())
}

/// Keys (a << 32 | u) for u = 0 .. len(addr) - 1, a = addr[u] < 2^bits, sorted (by address, then
/// cycle): stable least-significant-digit radix passes over the address.
fn radix_sort_by_address(addr: &[u32], bits: usize) -> Vec<u64> {
    radix_sort_keys(crate::pool::collect(addr.len(), |u| (addr[u] as u64) << 32 | u as u64), bits)
}

/// Sort keys (a << 32 | u), u ascending and a < 2^bits, by address, stably.
fn radix_sort_keys(mut keys: Vec<u64>, bits: usize) -> Vec<u64> {
    const DIGIT: usize = 11;
    let n = keys.len();
    if bits == 0 || n < 2 {
        return keys;
    }
    let passes = bits.div_ceil(DIGIT);
    let digit = bits.div_ceil(passes);
    let buckets = 1usize << digit;
    let parts = (rayon::current_num_threads() * 4).min(n);
    let part_len = n.div_ceil(parts);
    // Every pass writes all n slots (stale pooled storage is fine).
    let mut tmp: Vec<u64> = crate::pool::take(n);
    for p in 0..passes {
        let shift = 32 + p * digit;
        let mask = (buckets - 1) as u64;
        let counts: Vec<Vec<u32>> = keys
            .par_chunks(part_len)
            .map(|c| {
                let mut h = vec![0u32; buckets];
                for &k in c {
                    h[((k >> shift) & mask) as usize] += 1;
                }
                h
            })
            .collect();
        // Start of every (part, bucket) run: bucket-major, part-minor (stable).
        let mut starts = vec![vec![0usize; buckets]; counts.len()];
        let mut at = 0usize;
        for b in 0..buckets {
            for (st, h) in starts.iter_mut().zip(&counts) {
                st[b] = at;
                at += h[b] as usize;
            }
        }
        let dst = SyncU64(tmp.as_mut_ptr());
        keys.par_chunks(part_len).zip(starts.into_par_iter()).for_each(|(c, mut st)| {
            let dst = dst;
            for &k in c {
                let b = ((k >> shift) & mask) as usize;
                // SAFETY: the (part, bucket) runs partition 0..n and each part writes only its runs.
                unsafe { *dst.0.add(st[b]) = k };
                st[b] += 1;
            }
        });
        std::mem::swap(&mut keys, &mut tmp);
    }
    crate::pool::give(tmp);
    keys
}

/// A pointer for disjoint parallel writes.
#[derive(Clone, Copy)]
struct SyncU64(*mut u64);
// SAFETY: only used for disjoint writes (see `radix_sort_by_address`).
unsafe impl Send for SyncU64 {}
unsafe impl Sync for SyncU64 {}

/// One pass over the cycle pairs for all trees of a layer. Padding-aware: the blocks of cycle pairs
/// within `tail` (cycle pairs of the planes' tail) are skipped, and the tail pair's bin takes their
/// eq mass.
pub(super) fn addr_hists(trees: &[TreeLayer], ivars: usize, pairs: bool, tail: &std::ops::Range<usize>) -> Vec<AddrHist> {
    let n = trees[0].addr.len().trailing_zeros() as usize;
    let rests: Vec<&[K]> = trees.iter().map(|tl| &tl.point[ivars + 1..]).collect();
    let split = (n - 1) / 2;
    let lo: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[..split])).collect();
    let hi: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[split..])).collect();
    let lo_len = 1usize << split;
    // Per tree: pair bins (one per pair), or even and odd single bins (2 x 2^d).
    let bins: Vec<usize> = trees.iter().map(|tl| if pairs { tl.pairs.as_ref().expect("small alphabet").count() } else { 2 << tl.d }).collect();
    let init = || -> Vec<Vec<K>> { bins.iter().map(|&b| vec![zero(); b]).collect() };
    let hole = crate::sumcheck::tail::hole_blocks(hi[0].len(), lo_len, tail);
    let mut hs = (0..hi[0].len())
        .into_par_iter()
        .with_min_len((1usize << 12).div_ceil(lo_len).max(1))
        .filter(|h| !hole.contains(h))
        .fold(init, |mut hs, h| {
            for (ti, tl) in trees.iter().enumerate() {
                let (eh, el, hst) = (hi[ti][h], &lo[ti], &mut hs[ti]);
                let j0 = h * lo_len;
                match (pairs, &tl.pairs) {
                    (true, Some(Pairs::Numbered { id, .. })) => {
                        for (&e, &p) in el.iter().zip(&id[j0..j0 + lo_len]) {
                            hst[p as usize] += e * eh;
                        }
                    }
                    (true, None) => unreachable!("pair histograms of a wide alphabet"),
                    (true, Some(Pairs::All { d })) => {
                        let d = *d;
                        for (k, &e) in el.iter().enumerate() {
                            let j = j0 + k;
                            hst[(tl.addr[2 * j] | tl.addr[2 * j + 1] << d) as usize] += e * eh;
                        }
                    }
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
            hs
        })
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
            let mass = crate::sumcheck::tail::hole_mass(&hi[ti], hole.clone());
            let hst = &mut hs[ti];
            match (pairs, &tl.pairs) {
                (true, Some(Pairs::Numbered { id, .. })) => hst[id[j] as usize] += mass,
                (true, None) => unreachable!("pair histograms of a wide alphabet"),
                (true, Some(Pairs::All { d })) => hst[(tl.addr[2 * j] | tl.addr[2 * j + 1] << d) as usize] += mass,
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
