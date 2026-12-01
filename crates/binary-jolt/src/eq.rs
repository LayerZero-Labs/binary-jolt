//! Equality polynomials and byte subset-sum tables over GF(2^128).

use jolt_algebra::{WithAccumulator, F128};
use rayon::prelude::*;

pub type Acc = <F128 as WithAccumulator>::Accumulator;

#[inline]
pub fn one() -> F128 {
    F128::from_raw(1)
}

/// eq(r, x) for all x in {0,1}^len(r), little-endian (r[0] is the lowest index bit).
pub fn eq_table(r: &[F128]) -> Vec<F128> {
    let mut t = vec![F128::from_raw(0); 1 << r.len()];
    t[0] = one();
    for (i, &ri) in r.iter().enumerate() {
        let half = 1usize << i;
        let (lo, hi) = t.split_at_mut(half);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            *b = *a * ri;
            *a += *b; // a*(1+r) = a + a*r in characteristic 2
        }
    }
    t
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
pub fn eq_table_par(r: &[F128]) -> Vec<F128> {
    if r.len() < 16 {
        return eq_table(r);
    }
    let split = r.len() / 2;
    let lo = eq_table(&r[..split]);
    let hi = eq_table(&r[split..]);
    let len = 1usize << r.len();
    let mut out: Vec<F128> = crate::pool::storage(len);
    out.spare_capacity_mut()[..len].par_chunks_mut(lo.len()).zip(hi.par_iter()).for_each(|(chunk, &h)| {
        let multiplier = crate::simd::Mul::new(h);
        for (slot, &l) in chunk.iter_mut().zip(&lo) {
            slot.write(multiplier.mul(crate::simd::V::of(l)).get());
        }
    });
    // SAFETY: each pair of high and low weights initializes its own slot.
    unsafe { out.set_len(len) };
    out
}

/// `eq_table` in parallel for long points: lo x hi products four per ZMM product, written once
/// into unfilled storage (non-temporal stores when the table exceeds the caches).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub fn eq_table_par(r: &[F128]) -> Vec<F128> {
    use crate::simd::{Mul, Mul4, V4};
    if r.len() < 16 {
        return eq_table(r);
    }
    let split = r.len() / 2;
    let lo = eq_table(&r[..split]);
    let hi = eq_table(&r[split..]);
    let len = 1usize << r.len();
    let nt = crate::sumcheck::streams(len);
    let mut out: Vec<F128> = crate::pool::storage(len);
    out.spare_capacity_mut()[..len].par_chunks_mut(lo.len()).zip(hi.par_iter()).for_each(|(chunk, &h)| {
        let m = Mul4::splat(&Mul::new(h));
        let (src, dst) = (lo.as_ptr() as *const u128, chunk.as_mut_ptr() as *mut u128);
        // SAFETY: chunk and lo both hold lo.len() (a multiple of 4) entries; F128 is a 16-byte
        // u128 wrapper.
        unsafe {
            for i in (0..chunk.len()).step_by(4) {
                let y = m.mul(V4::load(src.add(i)));
                if nt {
                    y.stream(dst.add(i))
                } else {
                    y.store(dst.add(i))
                }
            }
        }
        if nt {
            crate::simd::stream_fence();
        }
    });
    // SAFETY: the chunks cover every entry.
    unsafe { out.set_len(len) };
    out
}

/// sum_{h in blocks} e[h]: with e the high half of a split eq table, the eq mass of those blocks
/// (the low half sums to 1), i.e. the weight of a constant tail that fills them (padding-aware
/// passes, `Planes::tail_chunks`). The blocks must be blocks of `e` (a block size that does not
/// match the table's split would otherwise lose a term).
pub fn hole_mass(e: &[F128], blocks: std::ops::Range<usize>) -> F128 {
    assert!(blocks.start <= blocks.end && blocks.end <= e.len(), "hole blocks {blocks:?} of {} eq weights", e.len());
    e[blocks].iter().fold(F128::from_raw(0), |a, &x| a + x)
}

/// The blocks of `per_block` units (of `blocks`) that hold only units of `tail`: a pass reads the
/// others and weighs the tail by these blocks' eq mass ([`hole_mass`]). Empty when the tail fills no
/// whole block.
pub fn hole_blocks(blocks: usize, per_block: usize, tail: &std::ops::Range<usize>) -> std::ops::Range<usize> {
    let a = tail.start.div_ceil(per_block).min(blocks);
    let b = (tail.end / per_block).min(blocks).max(a);
    a..b
}

/// The unstored positions of a padding-aware table: a range of positions that all hold the
/// table's tail row. A pass skips the blocks inside the hole (they add the tail row times their eq
/// mass, [`hole_mass`]); before it reads any other position of the hole, the table stores the tail
/// row there ([`Hole::keep`]). A fold of two hole positions is the tail row, so the new hole of a
/// fold is the image of the blocks it skipped. Each table keeps its own storage; this holds the
/// bookkeeping.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Hole(std::ops::Range<usize>);

impl Hole {
    /// The hole `positions` (every position stored when empty).
    pub fn new(positions: std::ops::Range<usize>) -> Self {
        Hole(positions)
    }

    pub fn range(&self) -> std::ops::Range<usize> {
        self.0.clone()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Keep only the hole's part inside `keep` (the positions a pass is about to skip); returns the
    /// positions that leave the hole, where the caller stores the tail row before the pass reads
    /// them.
    #[must_use]
    pub fn keep(&mut self, keep: std::ops::Range<usize>) -> [std::ops::Range<usize>; 2] {
        let (hl, hh) = (self.0.start, self.0.end);
        let (kl, kh) = (keep.start.max(hl), keep.end.min(hh));
        let (kl, kh) = if kl < kh { (kl, kh) } else { (hl, hl) };
        self.0 = kl..kh;
        [hl..kl, kh..hh]
    }

    /// The blocks of `per_block` positions (of `blocks`) inside the hole, which a pass skips: keeps
    /// only them in the hole and returns them with the positions that leave it ([`Hole::keep`]).
    #[must_use]
    pub fn skip_blocks(&mut self, blocks: usize, per_block: usize) -> (std::ops::Range<usize>, [std::ops::Range<usize>; 2]) {
        let hb = hole_blocks(blocks, per_block, &self.0);
        let fill = self.keep(per_block * hb.start..per_block * hb.end);
        (hb, fill)
    }
}

/// The start of the run of positions in [0, len) where `inside` holds that ends at len - 1 (len
/// when it does not hold there): a padding-aware data check on a halted tail. Found from the end in
/// parallel blocks whose size doubles, so the work is at most about twice the run plus one block
/// and the passes are logarithmic in it (a fixed block size made a long run, such as a mostly-zero
/// region, cost one parallel pass per block).
pub fn run_start(len: usize, inside: impl Fn(usize) -> bool + Sync) -> usize {
    if len == 0 || !inside(len - 1) {
        return len;
    }
    let (mut end, mut block) = (len - 1, 1usize << 14);
    while end > 0 {
        let start = end.saturating_sub(block);
        if let Some(i) = (start..end).into_par_iter().with_min_len(1 << 12).filter(|&i| !inside(i)).max() {
            return i + 1;
        }
        end = start;
        block *= 2;
    }
    0
}

/// The blocks outside `hole`, ascending.
pub fn outside(blocks: usize, hole: &std::ops::Range<usize>) -> impl Iterator<Item = usize> + Clone {
    (0..hole.start).chain(hole.end.max(hole.start)..blocks)
}

/// eq(r, p) for one index p of `eq_table(r)` (bit i of p is variable i).
pub fn eq_at(r: &[F128], p: usize) -> F128 {
    r.iter().enumerate().fold(one(), |acc, (i, &ri)| acc * if p >> i & 1 == 1 { ri } else { one() + ri })
}

/// sum_{from <= p < 2^len(r)} eq(r, p), in O(len(r)): one minus the prefix sum, whose indices
/// p < from first differ from `from` (from the top) at a bit j where `from` has 1 and p has 0, the
/// bits below j free (their eq weights sum to 1). The eq mass of a halted tail that runs from
/// `from` to the end of a table.
pub fn eq_suffix_mass(r: &[F128], from: usize) -> F128 {
    if from >= 1usize << r.len() {
        return F128::from_raw(0);
    }
    let (mut prefix, mut above) = (F128::from_raw(0), one());
    for j in (0..r.len()).rev() {
        if from >> j & 1 == 1 {
            let selected = above * r[j];
            prefix += above + selected;
            above = selected;
        } else {
            above *= one() + r[j];
        }
    }
    one() + prefix
}

/// eq(a, b) for two field points.
pub fn eq_eval(a: &[F128], b: &[F128]) -> F128 {
    let mut acc = one();
    for (&x, &y) in a.iter().zip(b) {
        acc *= crate::protocol::eq1(x, y);
    }
    acc
}

/// Byte subset-sum tables: for each group of 8 consecutive weights, table[g][m] = sum of weights
/// selected by mask m. A bit vector's weighted sum is one lookup per byte.
pub struct ByteTables {
    pub tables: Vec<[F128; 256]>,
}

impl ByteTables {
    pub fn new(weights: &[F128]) -> Self {
        let groups = weights.len().div_ceil(8);
        let mut tables = vec![[F128::from_raw(0); 256]; groups];
        for (g, t) in tables.iter_mut().enumerate() {
            for bit in 0..8 {
                let w = weights.get(8 * g + bit).copied().unwrap_or(F128::from_raw(0));
                let step = 1usize << bit;
                for m in 0..step {
                    t[m + step] = t[m] + w;
                }
            }
        }
        ByteTables { tables }
    }

    /// sum_i bit_i * w_i for a little-endian bit vector stored in u64 words.
    #[inline]
    pub fn sum_bits(&self, words: &[u64]) -> F128 {
        let mut acc = F128::from_raw(0);
        // Zero vectors (idle guards and flags) read only the zero entries.
        if words.iter().all(|&w| w == 0) {
            return acc;
        }
        for (g, t) in self.tables.iter().enumerate() {
            let byte = (words[g / 8] >> (8 * (g % 8))) & 0xff;
            acc += t[byte as usize];
        }
        acc
    }
}

/// Subset-sum tables for up to 8 weight vectors at once: the bit vector (<= 64 bits) is cut into
/// byte or nibble chunks, and one lookup per chunk returns that chunk's partial sums under every
/// weight vector. Rows are u64 limbs ([chunk][mask][column][limb]) so the fixed-size row loop
/// vectorizes. Nibble tables take twice the lookups in a sixteenth of the space; callers choose
/// them when the tables of one loop would not stay in L1 as bytes.
pub struct MultiByteTables {
    cols: usize,
    chunks: usize,
    shift: u32,
    tab: Vec<u64>,
}

/// Columns per [`MultiByteTables`].
pub const MAX_COLS: usize = 8;

impl MultiByteTables {
    /// `weights[c]` is the weight vector of column c (all of equal length <= 64); 4-bit chunks
    /// with `nibbles`, bytes otherwise.
    pub fn new(weights: &[&[F128]], nibbles: bool) -> Self {
        let cols = weights.len();
        let bits = weights.first().map(|w| w.len()).unwrap_or(0);
        assert!((1..=MAX_COLS).contains(&cols) && bits <= 64 && weights.iter().all(|w| w.len() == bits));
        let shift = if nibbles { 4u32 } else { 8 };
        let w = shift as usize;
        let chunks = bits.div_ceil(w).max(1);
        let rows = 1usize << w;
        let mut tab = vec![F128::from_raw(0); chunks * rows * cols];
        for g in 0..chunks {
            let t = &mut tab[g * rows * cols..(g + 1) * rows * cols];
            for bit in 0..w.min(bits.saturating_sub(w * g)) {
                let step = 1usize << bit;
                for m in 0..step {
                    for c in 0..cols {
                        t[(m + step) * cols + c] = t[m * cols + c] + weights[c][w * g + bit];
                    }
                }
            }
        }
        let tab = tab.iter().flat_map(|v| [v.to_raw() as u64, (v.to_raw() >> 64) as u64]).collect();
        MultiByteTables { cols, chunks, shift, tab }
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Size of the tables in bytes.
    pub fn bytes(&self) -> usize {
        self.tab.len() * 8
    }

    /// [sum_k w_c(k) bit_k(word) for c < cols] (zero beyond `cols`).
    #[inline]
    pub fn sums(&self, word: u64) -> [F128; MAX_COLS] {
        self.sums2(word, None)
    }

    /// sums(a) + other.sums(b) for tables of the same shape, in one row loop.
    #[inline]
    pub fn sums_pair(&self, a: u64, other: &Self, b: u64) -> [F128; MAX_COLS] {
        assert!(self.cols == other.cols && self.chunks == other.chunks && self.shift == other.shift);
        self.sums2(a, Some((other, b)))
    }

    #[inline]
    fn sums2(&self, a: u64, other: Option<(&Self, u64)>) -> [F128; MAX_COLS] {
        // A zero word reads only the zero rows (guard-masked words are mostly zero).
        let other = match other {
            Some((_, 0)) => None,
            Some((o, b)) if a == 0 => return o.sums2(b, None),
            x => x,
        };
        if a == 0 && other.is_none() {
            return [F128::from_raw(0); MAX_COLS];
        }
        macro_rules! by_shift {
            ($l:literal) => {
                match self.shift {
                    8 => self.emit::<$l, 8>(a, other),
                    _ => self.emit::<$l, 4>(a, other),
                }
            };
        }
        match self.cols {
            1 => by_shift!(2),
            2 => by_shift!(4),
            3 => by_shift!(6),
            4 => by_shift!(8),
            5 => by_shift!(10),
            6 => by_shift!(12),
            7 => by_shift!(14),
            _ => by_shift!(16),
        }
    }

    /// Fixed-shape row loop: L = 2 cols limbs, chunks of SH bits (accumulators stay in vector
    /// registers); with `other`, its rows for the second word are added in the same loop.
    #[inline(always)]
    fn emit<const L: usize, const SH: u32>(&self, a: u64, other: Option<(&Self, u64)>) -> [F128; MAX_COLS] {
        let mut acc = [0u64; L];
        let mask = (1u64 << SH) - 1;
        let row = |tab: &[u64], g: usize, word: u64| -> [u64; L] {
            let m = ((word >> (SH as usize * g)) & mask) as usize;
            tab[((g << SH) + m) * L..][..L].try_into().unwrap()
        };
        match other {
            None => {
                for g in 0..self.chunks {
                    let r = row(&self.tab, g, a);
                    for l in 0..L {
                        acc[l] ^= r[l];
                    }
                }
            }
            Some((o, b)) => {
                for g in 0..self.chunks {
                    let (ra, rb) = (row(&self.tab, g, a), row(&o.tab, g, b));
                    for l in 0..L {
                        acc[l] ^= ra[l] ^ rb[l];
                    }
                }
            }
        }
        let mut out = [F128::from_raw(0); MAX_COLS];
        for c in 0..L / 2 {
            out[c] = F128::from_raw(acc[2 * c] as u128 | (acc[2 * c + 1] as u128) << 64);
        }
        out
    }
}

#[inline]
pub fn acc_zero() -> Acc {
    Acc::default()
}

/// A zero vector written in parallel, so that first-touch page faults are spread over threads.
pub fn par_zeros(len: usize) -> Vec<F128> {
    let mut v = Vec::with_capacity(len);
    v.par_extend(rayon::iter::repeat_n(F128::from_raw(0), len));
    v
}

/// Make a scratch buffer `len` elements long (stale contents), reusing its pages when it is long
/// enough and the table pool's otherwise.
pub fn reuse(buf: &mut Vec<F128>, len: usize) {
    crate::pool::fit(buf, len);
}

/// Free a large value on a helper thread: releasing hundreds of MB of pages takes milliseconds
/// on the calling thread.
pub fn drop_in_background<T: Send + 'static>(x: T) {
    std::thread::spawn(move || drop(x));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `run_start` against a scan from the end, for runs of every length (none, one, a block edge,
    /// longer than several doubled blocks, the whole range).
    #[test]
    fn run_start_matches_a_scan() {
        for len in [0usize, 1, 2, 5, 1 << 14, (1 << 14) + 1, 3 << 16, 1 << 18] {
            for run in [0usize, 1, 2, 1 << 14, (1 << 14) + 7, 1 << 16, (1 << 17) + 3, len] {
                let run = run.min(len);
                let v: Vec<u8> = (0..len).map(|i| if i >= len - run { 7 } else { (i % 5) as u8 }).collect();
                let want = (0..len).rev().take_while(|&i| v[i] == 7).last().unwrap_or(len);
                assert_eq!(run_start(len, |i| v[i] == 7), want, "len {len} run {run}");
            }
        }
    }

    /// `eq_at` and `eq_suffix_mass` against the table, for every start.
    #[test]
    fn eq_suffix_mass_matches_the_table() {
        let mut rng = crate::protocol::TestRng(0x5f);
        for len in [0usize, 1, 2, 5, 8] {
            let r = rng.ks(len);
            let t = eq_table(&r);
            for from in 0..=t.len() {
                let want = t[from..].iter().fold(F128::from_raw(0), |a, &x| a + x);
                assert_eq!(eq_suffix_mass(&r, from), want, "len {len} from {from}");
                if from < t.len() {
                    assert_eq!(eq_at(&r, from), t[from], "len {len} at {from}");
                }
            }
        }
    }

    /// The parallel table (lo x hi products, the x86 path's ZMM products and streamed stores)
    /// equals the sequential one, and summing a table over its low variable gives the table of
    /// the shorter point (the register/RAM Twist cycle rounds rely on this).
    #[test]
    fn eq_table_par_matches_eq_table() {
        let mut rng = crate::protocol::TestRng(0xe9);
        for len in [15usize, 16, 17] {
            let r = rng.ks(len);
            let t = eq_table(&r);
            assert_eq!(eq_table_par(&r), t, "len {len}");
            let halved: Vec<F128> = (0..t.len() / 2).map(|j| t[2 * j] + t[2 * j + 1]).collect();
            assert_eq!(eq_table_par(&r[1..]), halved, "len {len}");
        }
    }

    #[test]
    fn multi_byte_tables_match_naive_sums() {
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        // Byte and nibble layouts, every column count, narrow and full widths.
        for bits in [3usize, 12, 20, 36, 64] {
            for cols in 1..=MAX_COLS {
                let w: Vec<Vec<F128>> = (0..cols).map(|_| (0..bits).map(|_| F128::from_raw((next() as u128) << 64 | next() as u128)).collect()).collect();
                let refs: Vec<&[F128]> = w.iter().map(|v| &v[..]).collect();
                let nib = cols % 2 == 0;
                let t = MultiByteTables::new(&refs, nib);
                let w2: Vec<Vec<F128>> = (0..cols).map(|_| (0..bits).map(|_| F128::from_raw((next() as u128) << 64 | next() as u128)).collect()).collect();
                let refs2: Vec<&[F128]> = w2.iter().map(|v| &v[..]).collect();
                let t2 = MultiByteTables::new(&refs2, nib);
                for _ in 0..50 {
                    let word = if bits == 64 { next() } else { next() & ((1u64 << bits) - 1) };
                    let word2 = if bits == 64 { next() } else { next() & ((1u64 << bits) - 1) };
                    let (got, a, b) = (t.sums_pair(word, &t2, word2), t.sums(word), t2.sums(word2));
                    assert!((0..MAX_COLS).all(|c| got[c] == a[c] + b[c]), "sums2 bits={bits} cols={cols}");
                    let got = t.sums(word);
                    for c in 0..MAX_COLS {
                        let want = if c < cols { (0..bits).filter(|&k| (word >> k) & 1 == 1).fold(F128::from_raw(0), |a, k| a + w[c][k]) } else { F128::from_raw(0) };
                        assert_eq!(got[c], want, "bits={bits} cols={cols} c={c}");
                    }
                }
            }
        }
    }
}
