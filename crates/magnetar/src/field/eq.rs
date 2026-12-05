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

#[cfg(not(zmm))]
pub fn eq_table_par(r: &[F128]) -> Vec<F128> {
    if r.len() < 16 {
        return eq_table(r);
    }
    let split = r.len() / 2;
    let lo = eq_table(&r[..split]);
    let hi = eq_table(&r[split..]);
    let len = 1usize << r.len();
    let mut out: Vec<F128> = crate::runtime::pool::storage(len);
    out.spare_capacity_mut()[..len].par_chunks_mut(lo.len()).zip(hi.par_iter()).for_each(|(chunk, &h)| {
        let multiplier = crate::field::simd::Mul::new(h);
        for (slot, &l) in chunk.iter_mut().zip(&lo) {
            slot.write(multiplier.mul(crate::field::simd::V::of(l)).get());
        }
    });
    // SAFETY: each pair of high and low weights initializes its own slot.
    unsafe { out.set_len(len) };
    out
}

/// `eq_table` in parallel for long points: lo x hi products four per ZMM product, written once
/// into unfilled storage (non-temporal stores when the table exceeds the caches).
#[cfg(zmm)]
pub fn eq_table_par(r: &[F128]) -> Vec<F128> {
    use crate::field::simd::{Mul, Mul4, V4};
    if r.len() < 16 {
        return eq_table(r);
    }
    let split = r.len() / 2;
    let lo = eq_table(&r[..split]);
    let hi = eq_table(&r[split..]);
    let len = 1usize << r.len();
    let nt = crate::subprotocols::sumcheck::streams(len);
    let mut out: Vec<F128> = crate::runtime::pool::storage(len);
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
            crate::field::simd::stream_fence();
        }
    });
    // SAFETY: the chunks cover every entry.
    unsafe { out.set_len(len) };
    out
}

/// The 2^len(w) subset sums of `w`: entry m is the sum of w[i] over the set bits i of m.
pub fn subset_sums(w: &[F128]) -> Vec<F128> {
    let mut t = vec![F128::from_raw(0); 1 << w.len()];
    for (i, &wi) in w.iter().enumerate() {
        let step = 1usize << i;
        for m in 0..step {
            t[m + step] = t[m] + wi;
        }
    }
    t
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

    /// Fixed-shape row loop: L = 2 cols limbs, chunks of SH bits; with `other`, its rows for the
    /// second word are added in the same loop. A full 64-bit word (the broadcast stages' common
    /// case) takes a compile-time chunk count, so the loop unrolls.
    #[inline(always)]
    fn emit<const L: usize, const SH: u32>(&self, a: u64, other: Option<(&Self, u64)>) -> [F128; MAX_COLS] {
        debug_assert_eq!(L, 2 * self.cols);
        if self.chunks == (64 / SH) as usize {
            self.emit_n::<L, SH, true>(a, other)
        } else {
            self.emit_n::<L, SH, false>(a, other)
        }
    }

    /// The row loop over `chunks` chunks (64 / SH when FULL). Rows are read unchecked: every index
    /// is ((g << SH) + m) * L with g < chunks and m < 2^SH, and `tab` holds chunks · 2^SH rows of L
    /// limbs ([`Self::new`]; L = 2 · cols, `emit`'s dispatch).
    #[inline(always)]
    fn emit_n<const L: usize, const SH: u32, const FULL: bool>(&self, a: u64, other: Option<(&Self, u64)>) -> [F128; MAX_COLS] {
        let chunks = if FULL { (64 / SH) as usize } else { self.chunks };
        assert!(self.tab.len() == (chunks << SH) * L && other.is_none_or(|(o, _)| o.tab.len() == self.tab.len()));
        let mask = (1u64 << SH) - 1;
        /// Row g of `word` in a table starting at `base`.
        ///
        /// # Safety
        /// `base` starts a table of at least (g + 1) << SH rows of L limbs, and `mask` = 2^SH - 1.
        #[inline(always)]
        unsafe fn row<const L: usize, const SH: u32>(base: *const u64, g: usize, word: u64, mask: u64) -> *const u64 {
            let m = ((word >> (SH as usize * g)) & mask) as usize;
            // SAFETY: (g << SH) + m < (g + 1) << SH, inside the table (the caller's contract).
            unsafe { base.add(((g << SH) + m) * L) }
        }
        let (pa, pb, b) = match other {
            Some((o, b)) => (self.tab.as_ptr(), Some(o.tab.as_ptr()), b),
            None => (self.tab.as_ptr(), None, 0),
        };
        let mut out = [F128::from_raw(0); MAX_COLS];
        // Two NEON accumulator chains win for nibble tables of up to 7 columns; with 8 columns
        // (16 accumulators and 16 loads per chunk) they spill, and byte tables (half the chunks)
        // gain nothing over the scalar loop.
        #[cfg(target_arch = "aarch64")]
        if SH == 4 && L < 16 {
            // SAFETY: NEON is baseline on aarch64; g < chunks for every `row` (tables of chunks << SH
            // rows, asserted above), and every load reads L limbs of a row.
            unsafe {
                use core::arch::aarch64::*;
                // Chunk g's rows into `acc`.
                //
                // Safety: as `row` (g < chunks of tables of chunks << SH rows), for `pa` and for `pb`
                // when given; each row has L limbs.
                #[inline(always)]
                #[allow(clippy::needless_range_loop)]
                unsafe fn step<const L: usize, const SH: u32>(acc: &mut [uint64x2_t; MAX_COLS], pa: *const u64, pb: Option<*const u64>, g: usize, a: u64, b: u64, mask: u64) {
                    let ra = row::<L, SH>(pa, g, a, mask);
                    match pb {
                        None => {
                            for c in 0..L / 2 {
                                acc[c] = veorq_u64(acc[c], vld1q_u64(ra.add(2 * c)));
                            }
                        }
                        Some(pb) => {
                            let rb = row::<L, SH>(pb, g, b, mask);
                            for c in 0..L / 2 {
                                acc[c] = veorq_u64(acc[c], veorq_u64(vld1q_u64(ra.add(2 * c)), vld1q_u64(rb.add(2 * c))));
                            }
                        }
                    }
                }
                // Two accumulator chains (even and odd chunks) halve the dependent EORs.
                let (mut acc0, mut acc1) = ([vdupq_n_u64(0); MAX_COLS], [vdupq_n_u64(0); MAX_COLS]);
                let mut g = 0;
                while g + 1 < chunks {
                    step::<L, SH>(&mut acc0, pa, pb, g, a, b, mask);
                    step::<L, SH>(&mut acc1, pa, pb, g + 1, a, b, mask);
                    g += 2;
                }
                if g < chunks {
                    step::<L, SH>(&mut acc0, pa, pb, g, a, b, mask);
                }
                for c in 0..L / 2 {
                    let v = veorq_u64(acc0[c], acc1[c]);
                    out[c] = F128::from_raw(vgetq_lane_u64::<0>(v) as u128 | (vgetq_lane_u64::<1>(v) as u128) << 64);
                }
            }
            return out;
        }
        let mut acc = [0u64; L];
        for g in 0..chunks {
            // SAFETY: g < chunks (tables of chunks << SH rows, asserted above); L limbs from a row start.
            let ra: &[u64; L] = unsafe { &*(row::<L, SH>(pa, g, a, mask) as *const [u64; L]) };
            match pb {
                None => {
                    for l in 0..L {
                        acc[l] ^= ra[l];
                    }
                }
                Some(pb) => {
                    // SAFETY: as for `ra`, in `other`'s table of the same shape.
                    let rb: &[u64; L] = unsafe { &*(row::<L, SH>(pb, g, b, mask) as *const [u64; L]) };
                    for l in 0..L {
                        acc[l] ^= ra[l] ^ rb[l];
                    }
                }
            }
        }
        for c in 0..L / 2 {
            out[c] = F128::from_raw(acc[2 * c] as u128 | (acc[2 * c + 1] as u128) << 64);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`MultiByteTables`] against the naive sums: byte and nibble layouts at every column count, narrow and full
    /// widths (a full 64-bit word takes the unrolled row loop, a narrow one the runtime chunk count), single and paired.
    #[test]
    fn multi_byte_tables_match_naive_sums() {
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for bits in [3usize, 12, 20, 36, 60, 64] {
            for (cols, nib) in (1..=MAX_COLS).flat_map(|c| [(c, false), (c, true)]) {
                let mut weights = || -> Vec<Vec<F128>> { (0..cols).map(|_| (0..bits).map(|_| F128::from_raw((next() as u128) << 64 | next() as u128)).collect()).collect() };
                let (w, w2) = (weights(), weights());
                let refs: Vec<&[F128]> = w.iter().map(|v| &v[..]).collect();
                let refs2: Vec<&[F128]> = w2.iter().map(|v| &v[..]).collect();
                let (t, t2) = (MultiByteTables::new(&refs, nib), MultiByteTables::new(&refs2, nib));
                let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                for _ in 0..50 {
                    let (word, word2) = (next() & mask, next() & mask);
                    let (got, a, b) = (t.sums_pair(word, &t2, word2), t.sums(word), t2.sums(word2));
                    assert!((0..MAX_COLS).all(|c| got[c] == a[c] + b[c]), "sums_pair bits={bits} cols={cols} nibbles={nib}");
                    for c in 0..MAX_COLS {
                        let want = if c < cols { (0..bits).filter(|&k| (word >> k) & 1 == 1).fold(F128::from_raw(0), |a, k| a + w[c][k]) } else { F128::from_raw(0) };
                        assert_eq!(a[c], want, "bits={bits} cols={cols} nibbles={nib} c={c}");
                    }
                }
            }
        }
    }
}
