//! Per-cycle packed addresses of a tree and the address pairs of small alphabets.

use super::*;

/// The address of the cycles of the planes' tail chunks (their bits are uniform), from the tail's
/// first chunk read through `rd` (whose column indices are `bits`).
fn tail_address(rd: &crate::zkvm::witness::Reader, tail: &std::ops::Range<usize>, bits: &[usize]) -> u32 {
    let cw = rd.chunk(tail.start, &mut rd.buf()).to_vec();
    bits.iter().enumerate().fold(0u32, |a, (k, &z)| a | ((cw[z] & 1) as u32) << k)
}

/// Per-cycle packed addresses of a tree (bit t of addr[u] = a_t(u)). Padding-aware: the tail
/// chunks of the planes ([`Planes::tail_chunks`]) get their one address without a read.
pub(crate) fn addresses(planes: &Planes, bits: &[usize]) -> Vec<u32> {
    assert!(bits.len() <= 32);
    let t = planes.words * 64;
    let mut out = crate::runtime::pool::take(t);
    let mut idx = bits.to_vec();
    let rd = planes.reader(&mut [&mut idx]);
    let tail = planes.tail_chunks();
    let ta = (!tail.is_empty()).then(|| tail_address(&rd, &tail, &idx));
    out.par_chunks_mut(64).enumerate().for_each_init(|| rd.buf(), |buf, (w, chunk)| {
        if let Some(a) = ta.filter(|_| tail.contains(&w)) {
            chunk.fill(a);
            return;
        }
        let mut m = [0u64; 64];
        let cw = rd.chunk(w, buf);
        for (mi, &z) in m.iter_mut().zip(&idx) {
            *mi = cw[z];
        }
        crate::zkvm::witness::transpose64(&mut m);
        for (o, &x) in chunk.iter_mut().zip(&m) {
            *o = x as u32;
        }
    });
    out
}

/// [`addresses`] of several bit lists in one walk over the planes (one chunk read or rebuild for
/// all of them).
pub(crate) fn addresses_all(planes: &Planes, lists: &[&[usize]]) -> Vec<Vec<u32>> {
    let t = planes.words * 64;
    let mut idx: Vec<Vec<usize>> = lists.iter().map(|b| b.to_vec()).collect();
    assert!(idx.iter().all(|b| b.len() <= 32));
    let rd = planes.reader(&mut idx.iter_mut().collect::<Vec<_>>());
    let tail = planes.tail_chunks();
    let ta: Vec<u32> = if tail.is_empty() { Vec::new() } else { idx.iter().map(|b| tail_address(&rd, &tail, b)).collect() };
    let mut outs: Vec<Vec<u32>> = lists.iter().map(|_| crate::runtime::pool::storage(t)).collect();
    struct Out(*mut u32);
    // SAFETY (Send/Sync): every task writes only its own chunk's 64 entries of each output.
    unsafe impl Send for Out {}
    unsafe impl Sync for Out {}
    let ptrs: Vec<Out> = outs.iter_mut().map(|o| Out(o.as_mut_ptr())).collect();
    (0..planes.words).into_par_iter().for_each_init(
        || rd.buf(),
        |buf, w| {
            if tail.contains(&w) {
                for (&a, p) in ta.iter().zip(&ptrs) {
                    for u in 0..64 {
                        // SAFETY: as below.
                        unsafe { p.0.add(64 * w + u).write(a) };
                    }
                }
                return;
            }
            let cw = rd.chunk(w, buf);
            for (bits, p) in idx.iter().zip(&ptrs) {
                let mut m = [0u64; 64];
                for (mi, &z) in m.iter_mut().zip(bits) {
                    *mi = cw[z];
                }
                crate::zkvm::witness::transpose64(&mut m);
                for (u, &x) in m.iter().enumerate() {
                    // SAFETY: entry 64 w + u < t of a buffer of t entries, written by this task only.
                    unsafe { p.0.add(64 * w + u).write(x as u32) };
                }
            }
        },
    );
    for o in &mut outs {
        // SAFETY: every chunk's 64 entries were written above.
        unsafe { o.set_len(t) };
    }
    outs
}

/// Every cycle pair's raw pair key a(2j) | a(2j+1) << d per bit list (d = its length, at most RAW_PAIR_BITS), in one
/// walk over the planes like [`addresses_all`], without the addresses.
pub(super) fn pair_keys_all(planes: &Planes, lists: &[&[usize]]) -> Vec<Vec<u16>> {
    let pairs = planes.words * 32;
    let mut idx: Vec<Vec<usize>> = lists.iter().map(|b| b.to_vec()).collect();
    assert!(idx.iter().all(|b| b.len() <= RAW_PAIR_BITS));
    let rd = planes.reader(&mut idx.iter_mut().collect::<Vec<_>>());
    let tail = planes.tail_chunks();
    let key = |a0: u32, a1: u32, d: usize| (a0 | a1 << d) as u16;
    let tk: Vec<u16> = if tail.is_empty() { Vec::new() } else { idx.iter().map(|b| tail_address(&rd, &tail, b)).zip(lists).map(|(a, b)| key(a, a, b.len())).collect() };
    let mut outs: Vec<Vec<u16>> = lists.iter().map(|_| Vec::with_capacity(pairs)).collect();
    let ptrs: Vec<Shared<u16>> = outs.iter_mut().map(|o| Shared(o.as_mut_ptr())).collect();
    (0..planes.words).into_par_iter().for_each_init(
        || rd.buf(),
        |buf, w| {
            // SAFETY (every write): entry 32 w + j < pairs of a buffer with that capacity, written by this task only.
            if tail.contains(&w) {
                for (&k, p) in tk.iter().zip(&ptrs) {
                    for j in 0..32 {
                        unsafe { p.at(32 * w + j).write(k) };
                    }
                }
                return;
            }
            let cw = rd.chunk(w, buf);
            for (bits, p) in idx.iter().zip(&ptrs) {
                let mut m = [0u64; 64];
                for (mi, &z) in m.iter_mut().zip(bits) {
                    *mi = cw[z];
                }
                crate::zkvm::witness::transpose64(&mut m);
                for j in 0..32 {
                    unsafe { p.at(32 * w + j).write(key(m[2 * j] as u32, m[2 * j + 1] as u32, bits.len())) };
                }
            }
        },
    );
    for o in &mut outs {
        // SAFETY: every chunk's 32 entries were written above.
        unsafe { o.set_len(pairs) };
    }
    outs
}

/// The address pairs of a small-alphabet tree. Cycle pair j (cycles 2j and 2j + 1) has pair index
/// `TreeLayer::pair(j)`; pair p holds the address slots `slots(p)` of its two cycles and slot s
/// stands for address `addr_of(s)`. The pair histograms, the first u round and the u tables bound
/// to r0 are then sums and lookups over the pairs instead of passes over the cycles; every sum is
/// the same as over the raw addresses. Every pair index fits 16 bits, so the passes over the cycle
/// pairs read 2 bytes per pair instead of two 4-byte addresses.
pub(super) enum Pairs {
    /// At most 2^PAIR_HIST_BITS addresses: every pair of addresses, pair index a(2j) | a(2j+1) << d,
    /// and the slots are the addresses.
    All {
        d: usize,
        /// Pair index of every cycle pair.
        id: Vec<u16>,
    },
    /// A wide alphabet with few distinct addresses and pairs (the program counters of a program of
    /// up to 2^NUMBERED_SLOT_BITS words): only the pairs that occur, numbered once per tree.
    Numbered {
        /// Pair index of every cycle pair.
        id: Vec<u16>,
        /// The slots of each pair, in increasing order of (slot0 + na slot1).
        slots: Vec<[u32; 2]>,
        /// The distinct addresses, ascending (slot s is addrs[s]).
        addrs: std::sync::Arc<Vec<u32>>,
    },
}

/// Numbered pairs: at most this many distinct addresses (slot pairs are bits of a 2^(2 bits) map).
const NUMBERED_SLOT_BITS: usize = 10;
/// Numbered pairs: addresses of at most this many bits (the distinct addresses are found with a
/// 2^d bitmap). 16 covers the RV64IMAC fetch index pc[0:16] (Shout's tree), so a program of up to
/// 2^NUMBERED_SLOT_BITS executed PCs keeps the pair path it had with BitZ's 14-bit pc[2:16]
/// instead of the radix-sorted groups of wide alphabets.
const NUMBERED_BITS: usize = 16;
/// Numbered pairs: at most this many distinct pairs. The per-layer pair tables (histogram, the
/// (L, R) values bound to r0 and their two scalings) then stay within 1 MiB, one core's L2.
const NUMBERED_PAIRS_MAX: usize = 1 << 14;
const _: () = assert!(NUMBERED_PAIRS_MAX <= 1 << 16 && 2 * PAIR_HIST_BITS <= 16, "pair indices are 16 bits");
/// Numbered pairs of alphabets of at most this many bits find their distinct pairs in one pass, over a bitmap of every
/// address pair (2^(2 d) bits), and number them from it: the distinct addresses are the pairs' slots.
pub(super) const RAW_PAIR_BITS: usize = 8;

/// [f(0), .., f(len - 1)], written in parallel.
fn pair_ids(len: usize, f: impl Fn(usize) -> u16 + Sync + Send) -> Vec<u16> {
    let mut id = Vec::with_capacity(len);
    id.par_extend((0..len).into_par_iter().with_min_len(1 << 12).map(f));
    id
}

impl Pairs {
    /// The pairs of a tree with addresses `addr` (values below 2^d), if its alphabet is small.
    pub(super) fn new(addr: &[u32], d: usize) -> Option<Self> {
        if d <= RAW_PAIR_BITS {
            Self::from_keys(pair_ids(addr.len() / 2, |j| (addr[2 * j] | addr[2 * j + 1] << d) as u16), d)
        } else {
            Self::numbered(addr, d)
        }
    }

    /// The pairs of an alphabet of at most RAW_PAIR_BITS bits from every cycle pair's raw key a(2j) | a(2j+1) << d
    /// ([`pair_keys_all`]): every pair of addresses (the keys are the pair indices), or the pairs, slots and
    /// numbering of [`Pairs::numbered`], the keys renumbered in place.
    pub(super) fn from_keys(mut keys: Vec<u16>, d: usize) -> Option<Self> {
        if d <= PAIR_HIST_BITS {
            return Some(Pairs::All { d, id: keys });
        }
        if keys.is_empty() {
            return None;
        }
        let rseen = or_bitmaps(keys.par_chunks(1 << 15), 1 << (2 * d), |m, c| {
            for &k in c {
                m[k as usize / 64] |= 1 << (k % 64);
            }
        });
        let mask = (1usize << d) - 1;
        let pairs_seen = || rseen.iter().enumerate().flat_map(|(wi, &w)| (0..64).filter(move |b| w >> b & 1 == 1).map(move |b| 64 * wi + b));
        // The distinct addresses: every address of an occurring pair (every cycle is in a pair).
        let mut seen = vec![false; 1 << d];
        for k in pairs_seen() {
            seen[k & mask] = true;
            seen[k >> d] = true;
        }
        let addrs: Vec<u32> = (0..1u32 << d).filter(|&a| seen[a as usize]).collect();
        let na = addrs.len();
        if na > 1 << NUMBERED_SLOT_BITS {
            return None;
        }
        let mut slot = vec![0u32; 1 << d];
        for (s, &a) in addrs.iter().enumerate() {
            slot[a as usize] = s as u32;
        }
        // The occurring pairs' keys slot0 + na slot1, ascending: their ranks are the pair indices.
        let mut order: Vec<(usize, usize)> = pairs_seen().map(|k| (slot[k & mask] as usize + na * slot[k >> d] as usize, k)).collect();
        if order.len() > NUMBERED_PAIRS_MAX {
            return None;
        }
        order.sort_unstable();
        let mut rank = vec![0u16; 1 << (2 * d)];
        let slots = order
            .iter()
            .enumerate()
            .map(|(i, &(key, k))| {
                rank[k] = i as u16;
                [(key % na) as u32, (key / na) as u32]
            })
            .collect();
        keys.par_iter_mut().with_min_len(1 << 12).for_each(|k| *k = rank[*k as usize]);
        Some(Pairs::Numbered { id: keys, slots, addrs: std::sync::Arc::new(addrs) })
    }

    /// The pairs that occur, if `addr` (at most NUMBERED_BITS wide) has at most
    /// 2^NUMBERED_SLOT_BITS distinct addresses and NUMBERED_PAIRS_MAX distinct pairs.
    fn numbered(addr: &[u32], d: usize) -> Option<Self> {
        if d > NUMBERED_BITS || addr.len() < 2 {
            return None;
        }
        // Distinct addresses: a bitmap over 2^d.
        let seen = or_bitmaps(addr.par_chunks(1 << 14), 1 << d, |m, c| {
            for &a in c {
                m[a as usize / 64] |= 1 << (a % 64);
            }
        });
        if seen.iter().map(|w| w.count_ones() as usize).sum::<usize>() > 1 << NUMBERED_SLOT_BITS {
            return None;
        }
        let addrs: Vec<u32> = (0..1u32 << d).filter(|&a| seen[a as usize / 64] >> (a % 64) & 1 == 1).collect();
        let na = addrs.len();
        let mut slot = vec![0u32; 1 << d];
        for (s, &a) in addrs.iter().enumerate() {
            slot[a as usize] = s as u32;
        }
        let key = |p: &[u32]| slot[p[0] as usize] as usize + na * slot[p[1] as usize] as usize;
        // Distinct pairs: a bitmap over the na^2 slot pairs, ranked by prefix popcounts.
        let pseen = or_bitmaps(addr.par_chunks(1 << 15), na * na, |m, c| {
            for p in c.chunks_exact(2) {
                let k = key(p);
                m[k / 64] |= 1 << (k % 64);
            }
        });
        let mut rank = Vec::with_capacity(pseen.len());
        let mut np = 0u32;
        for &w in &pseen {
            rank.push(np);
            np += w.count_ones();
        }
        if np as usize > NUMBERED_PAIRS_MAX {
            return None;
        }
        let mut slots = Vec::with_capacity(np as usize);
        for (wi, &w) in pseen.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let k = 64 * wi + w.trailing_zeros() as usize;
                slots.push([(k % na) as u32, (k / na) as u32]);
                w &= w - 1;
            }
        }
        let id = pair_ids(addr.len() / 2, |j| {
            let k = key(&addr[2 * j..2 * j + 2]);
            (rank[k / 64] + (pseen[k / 64] & ((1u64 << (k % 64)) - 1)).count_ones()) as u16
        });
        Some(Pairs::Numbered { id, slots, addrs: std::sync::Arc::new(addrs) })
    }

    /// Pair index of every cycle pair.
    #[inline]
    pub(super) fn ids(&self) -> &[u16] {
        match self {
            Pairs::All { id, .. } | Pairs::Numbered { id, .. } => id,
        }
    }

    /// Release the pair indices for reuse.
    pub(super) fn into_ids(self) -> Vec<u16> {
        match self {
            Pairs::All { id, .. } | Pairs::Numbered { id, .. } => id,
        }
    }

    /// Number of pairs (pair indices are below it).
    pub(super) fn count(&self) -> usize {
        match self {
            Pairs::All { d, .. } => 1 << (2 * d),
            Pairs::Numbered { slots, .. } => slots.len(),
        }
    }

    /// Number of address slots.
    pub(super) fn slot_count(&self) -> usize {
        match self {
            Pairs::All { d, .. } => 1 << d,
            Pairs::Numbered { addrs, .. } => addrs.len(),
        }
    }

    /// The address slots of the two cycles of pair p.
    #[inline]
    pub(super) fn slots(&self, p: usize) -> (usize, usize) {
        match self {
            Pairs::All { d, .. } => (p & ((1 << d) - 1), p >> d),
            Pairs::Numbered { slots, .. } => (slots[p][0] as usize, slots[p][1] as usize),
        }
    }

    /// The address of slot s.
    pub(super) fn addr_of(&self, s: usize) -> u32 {
        match self {
            Pairs::All { .. } => s as u32,
            Pairs::Numbered { addrs, .. } => addrs[s],
        }
    }
}

/// OR of the bitmaps (`bits` bits) that `mark` sets over each chunk.
fn or_bitmaps<'a, T: Sync + 'a, I, F>(chunks: I, bits: usize, mark: F) -> Vec<u64>
where
    I: IndexedParallelIterator<Item = &'a [T]>,
    F: Fn(&mut [u64], &[T]) + Sync + Send,
{
    let words = bits.div_ceil(64);
    chunks
        .with_min_len(8)
        .fold(
            || vec![0u64; words],
            |mut m, c| {
                mark(&mut m, c);
                m
            },
        )
        .reduce(|| vec![0u64; words], |a, b| a.iter().zip(&b).map(|(x, y)| x | y).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    fn parts(p: &Pairs) -> (Vec<u16>, Vec<[u32; 2]>, Vec<u32>) {
        match p {
            Pairs::Numbered { id, slots, addrs } => (id.clone(), slots.clone(), addrs.to_vec()),
            Pairs::All { .. } => panic!("numbered pairs expected"),
        }
    }

    /// The numbering of narrow alphabets from their raw pair keys gives the pairs, slots and indices of the general
    /// pass, and every pair index names its cycle pair's addresses.
    #[test]
    fn narrow_alphabets_number_their_pairs_as_the_general_pass() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for (d, distinct, n) in [(7, 3, 1 << 6), (7, 100, 1 << 16), (8, 120, 1 << 17), (8, 5, 1 << 12), (8, 1, 1 << 10)] {
            let mut rng = TestRng(d as u64 * 1000 + distinct as u64);
            let pick: Vec<u32> = (0..distinct).map(|_| rng.next_u64() as u32 & ((1 << d) - 1)).collect();
            let addr: Vec<u32> = (0..n).map(|_| pick[rng.next_u64() as usize % distinct]).collect();
            let (raw, general) = pool.install(|| (Pairs::new(&addr, d), Pairs::numbered(&addr, d)));
            let (raw, general) = (raw.expect("raw numbering"), general.expect("general numbering"));
            assert_eq!(parts(&raw), parts(&general), "d {d}, {distinct} addresses");
            for (j, &p) in raw.ids().iter().enumerate() {
                let (s0, s1) = raw.slots(p as usize);
                assert_eq!([raw.addr_of(s0), raw.addr_of(s1)], [addr[2 * j], addr[2 * j + 1]], "d {d}: pair {j}");
            }
        }
        // Too many distinct pairs for 16-bit indices: both refuse.
        let addr: Vec<u32> = (0..1u32 << 18).map(|u| u.wrapping_mul(2654435761u32.wrapping_mul(u | 1)) >> 24).collect();
        assert!(Pairs::new(&addr, 8).is_none() && Pairs::numbered(&addr, 8).is_none());
    }

    /// The pair keys read from the planes are the gathered addresses' keys, the constant tail included, and give the
    /// same pairs.
    #[test]
    fn pair_keys_from_the_planes_match_the_addresses() {
        let (z_cols, words, live) = (24, 96, 80);
        let mut rng = TestRng(11);
        let mut chunk: Vec<u64> = (0..z_cols * live).map(|_| rng.next_u64()).collect();
        // A constant tail: every word 0 or all ones.
        let tail: Vec<u64> = (0..z_cols).map(|y| if y % 3 == 0 { u64::MAX } else { 0 }).collect();
        for _ in live..words {
            chunk.extend(&tail);
        }
        // Few distinct values on columns 16.. so that the 8-bit list stays within the numbered limits.
        for w in 0..live {
            let pick = rng.next_u64() % 4;
            for y in 16..z_cols {
                chunk[w * z_cols + y] = if (pick >> (y % 2)) & 1 == 1 { u64::MAX } else { 0 };
            }
        }
        let planes = Planes::dense(z_cols, words, chunk);
        assert_eq!(planes.tail_chunks(), live..words);
        let lists: [&[usize]; 4] = [&[0, 3, 5], &[9, 1, 2, 7, 4, 13], &[17, 16, 19, 18, 20, 21, 22], &[16, 17, 18, 19, 20, 21, 22, 23]];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let (keys, addrs) = pool.install(|| (pair_keys_all(&planes, &lists), addresses_all(&planes, &lists)));
        for ((k, a), bits) in keys.into_iter().zip(&addrs).zip(lists) {
            let d = bits.len();
            assert!(k.iter().enumerate().all(|(j, &x)| x as u32 == a[2 * j] | a[2 * j + 1] << d), "{d} bits");
            let (from_keys, from_addr) = (Pairs::from_keys(k, d).expect("small"), Pairs::new(a, d).expect("small"));
            assert_eq!((from_keys.ids(), from_keys.count()), (from_addr.ids(), from_addr.count()), "{d} bits");
        }
    }

    #[test]
    fn small_alphabets_index_every_address_pair() {
        let mut rng = TestRng(5);
        let addr: Vec<u32> = (0..1 << 12).map(|_| rng.next_u64() as u32 & 63).collect();
        let p = Pairs::new(&addr, 6).unwrap();
        assert_eq!(p.count(), 1 << 12);
        for (j, &id) in p.ids().iter().enumerate() {
            assert_eq!(p.slots(id as usize), (addr[2 * j] as usize, addr[2 * j + 1] as usize));
        }
    }
}
