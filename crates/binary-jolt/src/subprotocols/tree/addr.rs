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

/// The address pairs of a small-alphabet tree. Cycle pair j (cycles 2j and 2j + 1) has pair index
/// `TreeLayer::pair(j)`; pair p holds the address slots `slots(p)` of its two cycles and slot s
/// stands for address `addr_of(s)`. The pair histograms, the first u round and the u tables bound
/// to r0 are then sums and lookups over the pairs instead of passes over the cycles; every sum is
/// the same as over the raw addresses.
pub(super) enum Pairs {
    /// At most 2^PAIR_HIST_BITS addresses: every pair of addresses, pair index a(2j) | a(2j+1) << d,
    /// and the slots are the addresses.
    All { d: usize },
    /// A wide alphabet with few distinct addresses and pairs (the program counters of a program of
    /// up to 2^NUMBERED_SLOT_BITS words): only the pairs that occur, numbered once per tree.
    Numbered {
        /// Pair index of every cycle pair.
        id: Vec<u32>,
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

impl Pairs {
    /// The pairs of a tree with addresses `addr` (values below 2^d), if its alphabet is small.
    pub(super) fn new(addr: &[u32], d: usize) -> Option<Self> {
        if d <= PAIR_HIST_BITS {
            Some(Pairs::All { d })
        } else {
            Self::numbered(addr, d)
        }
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
        let id = crate::runtime::pool::collect(addr.len() / 2, |j| {
            let k = key(&addr[2 * j..2 * j + 2]);
            rank[k / 64] + (pseen[k / 64] & ((1u64 << (k % 64)) - 1)).count_ones()
        });
        Some(Pairs::Numbered { id, slots, addrs: std::sync::Arc::new(addrs) })
    }

    /// Number of pairs (pair indices are below it).
    pub(super) fn count(&self) -> usize {
        match self {
            Pairs::All { d } => 1 << (2 * d),
            Pairs::Numbered { slots, .. } => slots.len(),
        }
    }

    /// Number of address slots.
    pub(super) fn slot_count(&self) -> usize {
        match self {
            Pairs::All { d } => 1 << d,
            Pairs::Numbered { addrs, .. } => addrs.len(),
        }
    }

    /// The address slots of the two cycles of pair p.
    #[inline]
    pub(super) fn slots(&self, p: usize) -> (usize, usize) {
        match self {
            Pairs::All { d } => (p & ((1 << d) - 1), p >> d),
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
fn or_bitmaps<'a, I, F>(chunks: I, bits: usize, mark: F) -> Vec<u64>
where
    I: IndexedParallelIterator<Item = &'a [u32]>,
    F: Fn(&mut [u64], &[u32]) + Sync + Send,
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
