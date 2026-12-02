//! Weighted sums of bit vectors over GF(2^128), eight vectors per call: sum_i bit_i w_i for one
//! weight vector w and eight bit vectors.
//!
//! The sum is GF(2)-linear in the bits. Byte g of a vector adds, to byte o of the sum, the product
//! of an 8 x 8 bit matrix M[g][o] with that byte, where bit j of row i of M[g][o] is bit 8o + i of
//! w_{8g + j}. On x86-64 with AVX-512 (F, BW, VBMI) and GFNI, one GF2P8AFFINEQB applies eight of
//! these matrices (one per 64-bit lane) to byte g of eight vectors (byte v of every lane being
//! vector v's), so a byte of eight vectors costs two such products and their XORs for the 16 bytes
//! of the eight sums, where byte tables take eight lookups. Elsewhere the sums are byte-table
//! lookups ([`ByteTables`](super::eq::ByteTables)). Both give the exact XOR of the selected weights.
//! [`ColumnSums`] does the same for up to [`MAX_COLS`] weight vectors at once (the columns of
//! [`MultiByteTables`](super::eq::MultiByteTables)).

pub use super::eq::MAX_COLS;
pub use imp::{BitSums, ColumnSums};

/// Whether every word lies below 2^bits, the precondition of [`ColumnSums`].
fn below(bits: usize, words: &[u64]) -> bool {
    words.iter().all(|&w| w.checked_shr(bits as u32).unwrap_or(0) == 0)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
mod imp {
    use jolt_algebra::F128;
    use std::arch::x86_64::*;

    /// The matrices of every byte group g: lane o of the first half of `mats[g]` is M[g][o], of
    /// the second half M[g][8 + o], in GF2P8AFFINEQB's layout (row i in byte 7 - i).
    pub struct BitSums {
        mats: Vec<[u64; 16]>,
    }

    /// Bytes 0..8 (`lo`) and 8..16 (`hi`) of eight sums: byte v of lane o is byte o (8 + o) of
    /// the sum of vector v.
    #[derive(Clone, Copy)]
    struct Acc {
        lo: __m512i,
        hi: __m512i,
    }

    impl Acc {
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { Acc { lo: _mm512_setzero_si512(), hi: _mm512_setzero_si512() } }
        }

        /// Add the products of group matrices `m` with `slice`, whose byte v is the group's byte
        /// of vector v.
        #[inline(always)]
        fn add(&mut self, m: &[u64; 16], slice: u64) {
            // SAFETY: the module is compiled only with avx512f and gfni; the two loads read the
            // 128 bytes of `m`.
            unsafe {
                let x = _mm512_set1_epi64(slice as i64);
                let p = m.as_ptr() as *const __m512i;
                self.lo = _mm512_xor_si512(self.lo, _mm512_gf2p8affine_epi64_epi8::<0>(x, _mm512_loadu_si512(p)));
                self.hi = _mm512_xor_si512(self.hi, _mm512_gf2p8affine_epi64_epi8::<0>(x, _mm512_loadu_si512(p.add(1))));
            }
        }

        /// The eight sums.
        #[inline(always)]
        fn sums(self) -> [F128; 8] {
            /// Byte 16u + o of half h (the sum of vector 4h + u) from byte 8o + 4h + u of (lo, hi).
            const fn index(h: usize) -> [u8; 64] {
                let mut t = [0u8; 64];
                let mut i = 0;
                while i < 64 {
                    t[i] = (8 * (i % 16) + 4 * h + i / 16) as u8;
                    i += 1;
                }
                t
            }
            const H0: [u8; 64] = index(0);
            const H1: [u8; 64] = index(1);
            let mut out = [0u128; 8];
            // SAFETY: the module is compiled only with avx512f and avx512vbmi; the index loads read
            // 64 bytes each and the stores write the 128 bytes of `out`.
            unsafe {
                let o = out.as_mut_ptr() as *mut __m512i;
                _mm512_storeu_si512(o, _mm512_permutex2var_epi8(self.lo, _mm512_loadu_si512(H0.as_ptr() as *const _), self.hi));
                _mm512_storeu_si512(o.add(1), _mm512_permutex2var_epi8(self.lo, _mm512_loadu_si512(H1.as_ptr() as *const _), self.hi));
            }
            out.map(F128::from_raw)
        }
    }

    /// The matrices M[0][0..16] of at most eight weights (zero beyond them). Lane o gathers byte o
    /// of w_j into its byte 7 - j; GF2P8AFFINEQB of the bytes 1 << (7 - b) with that lane is its
    /// bit transpose, which is M[0][o] (byte b, row 7 - b, has bit j = bit 8o + 7 - b of w_j).
    fn matrices(weights: &[F128]) -> [u64; 16] {
        /// Byte 8o + t of half h (lane 8h + o) from byte 16(7 - t) + 8h + o of the eight weights.
        const fn index(h: usize) -> [u8; 64] {
            let mut t = [0u8; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = (16 * (7 - i % 8) + 8 * h + i / 8) as u8;
                i += 1;
            }
            t
        }
        const H0: [u8; 64] = index(0);
        const H1: [u8; 64] = index(1);
        let w: [u128; 8] = std::array::from_fn(|j| weights.get(j).map_or(0, |x| x.to_raw()));
        // SAFETY: the module is compiled only with avx512f, avx512vbmi and gfni; the loads read the
        // 128 bytes of `w` and 64 bytes of each index, and both types have 1024 bits.
        unsafe {
            let p = w.as_ptr() as *const __m512i;
            let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
            let x = _mm512_set1_epi64(0x0102_0408_1020_4080);
            let lo = _mm512_gf2p8affine_epi64_epi8::<0>(x, _mm512_permutex2var_epi8(a, _mm512_loadu_si512(H0.as_ptr() as *const _), b));
            let hi = _mm512_gf2p8affine_epi64_epi8::<0>(x, _mm512_permutex2var_epi8(a, _mm512_loadu_si512(H1.as_ptr() as *const _), b));
            std::mem::transmute::<[__m512i; 2], [u64; 16]>([lo, hi])
        }
    }

    /// The byte slices of eight words: byte v of slice t is byte t of word v.
    #[inline(always)]
    fn slices(words: &[u64; 8]) -> [u64; 8] {
        /// Byte 8t + v from byte 8v + t.
        const T: [u8; 64] = {
            let mut t = [0u8; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = (8 * (i % 8) + i / 8) as u8;
                i += 1;
            }
            t
        };
        // SAFETY: the module is compiled only with avx512f and avx512vbmi; the loads read the 64
        // bytes of `T` and of `words`, and both types have 512 bits.
        unsafe {
            let x = _mm512_permutexvar_epi8(_mm512_loadu_si512(T.as_ptr() as *const _), _mm512_loadu_si512(words.as_ptr() as *const _));
            std::mem::transmute::<__m512i, [u64; 8]>(x)
        }
    }

    /// The byte slices of eight 128-bit vectors (two words each): byte v of slice t is byte t of
    /// vector v.
    #[inline(always)]
    fn slices2(words: &[[u64; 2]; 8]) -> [u64; 16] {
        /// Byte 8s + v of half h (slice t = 8h + s) from byte 16v + t of the 128 input bytes.
        const fn index(h: usize) -> [u8; 64] {
            let mut t = [0u8; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = (16 * (i % 8) + 8 * h + i / 8) as u8;
                i += 1;
            }
            t
        }
        const H0: [u8; 64] = index(0);
        const H1: [u8; 64] = index(1);
        // SAFETY: the module is compiled only with avx512f and avx512vbmi; the loads read the 128
        // bytes of `words` and 64 bytes of each index, and both types have 1024 bits.
        unsafe {
            let p = words.as_ptr() as *const __m512i;
            let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
            let lo = _mm512_permutex2var_epi8(a, _mm512_loadu_si512(H0.as_ptr() as *const _), b);
            let hi = _mm512_permutex2var_epi8(a, _mm512_loadu_si512(H1.as_ptr() as *const _), b);
            std::mem::transmute::<[__m512i; 2], [u64; 16]>([lo, hi])
        }
    }

    impl BitSums {
        pub fn new(weights: &[F128]) -> Self {
            BitSums { mats: weights.chunks(8).map(matrices).collect() }
        }

        /// The number of byte groups (the weights over 8, rounded up).
        pub fn groups(&self) -> usize {
            self.mats.len()
        }

        /// [sum_i bit_i(v) w_i for v < 8], bit i of vector v being bit i % 64 of words[v][i / 64]
        /// (at most 16 groups).
        #[inline]
        pub fn sums(&self, words: &[[u64; 2]; 8]) -> [F128; 8] {
            assert!(self.mats.len() <= 16);
            let s = slices2(words);
            let mut acc = Acc::zero();
            for (m, &x) in self.mats.iter().zip(&s) {
                acc.add(m, x);
            }
            acc.sums()
        }

        /// [sum_{j < 64} bit_j(words[v]) w_{8 first + j} for v < 8]: the words under groups
        /// first .. first + 8 (those that exist). Panics if `first > groups()`.
        #[inline]
        pub fn sums_at(&self, first: usize, words: &[u64; 8]) -> [F128; 8] {
            let s = slices(words);
            let mut acc = Acc::zero();
            for (m, &x) in self.mats[first..(first + 8).min(self.mats.len())].iter().zip(&s) {
                acc.add(m, x);
            }
            acc.sums()
        }

        /// Block sums of eight words, a block being b = `groups()` bytes (1, 2, 4 or 8): out[k][v]
        /// = sum_{j < 8b} bit_{8bk + j}(words[v]) w_j for every block k < 8 / b.
        #[inline]
        pub fn block_sums(&self, words: &[u64; 8], out: &mut [[F128; 8]]) {
            let b = self.mats.len();
            assert!(b.is_power_of_two() && b <= 8 && out.len() >= 8 / b);
            let s = slices(words);
            for (o, s) in out.iter_mut().zip(s.chunks_exact(b)) {
                let mut acc = Acc::zero();
                for (m, &x) in self.mats.iter().zip(s) {
                    acc.add(m, x);
                }
                *o = acc.sums();
            }
        }
    }

    /// The matrices of every (byte group g, column c) at `mats[g cols + c]`, as in [`BitSums`].
    /// Every word must lie below 2^bits (`words[v] >> bits == 0`, `bits` being the length of the
    /// weight vectors). Both backends give the sums below for such words; on others they may
    /// differ (the matrices ignore higher bits, the tables drop the sum of a chunk that holds one).
    pub struct ColumnSums {
        cols: usize,
        groups: usize,
        bits: usize,
        /// The table backend's chunk count and chunk width, which the two sides of a pair must
        /// share there; checked here too, so that both backends accept the same pairs.
        chunks: usize,
        nibbles: bool,
        mats: Vec<[u64; 16]>,
    }

    impl ColumnSums {
        /// `weights[c]` is the weight vector of column c (all of equal length <= 64). `nibbles`
        /// selects nibble tables on targets with table lookups; the matrices are the same either way.
        pub fn new(weights: &[&[F128]], nibbles: bool) -> Self {
            let cols = weights.len();
            let bits = weights.first().map(|w| w.len()).unwrap_or(0);
            assert!((1..=super::MAX_COLS).contains(&cols) && bits <= 64 && weights.iter().all(|w| w.len() == bits));
            let groups = bits.div_ceil(8).max(1);
            let chunks = bits.div_ceil(if nibbles { 4 } else { 8 }).max(1);
            let mats = (0..groups).flat_map(|g| weights.iter().map(move |w| matrices(&w[(8 * g).min(bits)..(8 * g + 8).min(bits)]))).collect();
            ColumnSums { cols, groups, bits, chunks, nibbles, mats }
        }

        /// Size of the matrices in bytes.
        pub fn bytes(&self) -> usize {
            self.mats.len() * 128
        }

        /// out[c][v] = sum_k w_c(k) bit_k(words[v]) for c < cols (zero beyond `cols`).
        #[inline]
        pub fn sums8(&self, words: &[u64; 8]) -> [[F128; 8]; super::MAX_COLS] {
            self.sums_pair8(words, None)
        }

        /// sums8(a) + other.sums8(b) for matrices of the same shape.
        #[inline]
        pub fn sums_pair8(&self, a: &[u64; 8], other: Option<(&Self, &[u64; 8])>) -> [[F128; 8]; super::MAX_COLS] {
            debug_assert!(super::below(self.bits, a));
            if let Some((o, b)) = other {
                assert!(self.cols == o.cols && self.groups == o.groups && self.chunks == o.chunks && self.nibbles == o.nibbles);
                debug_assert!(super::below(o.bits, b));
            }
            match self.cols {
                1 => self.emit::<1>(a, other),
                2 => self.emit::<2>(a, other),
                3 => self.emit::<3>(a, other),
                4 => self.emit::<4>(a, other),
                5 => self.emit::<5>(a, other),
                6 => self.emit::<6>(a, other),
                7 => self.emit::<7>(a, other),
                _ => self.emit::<8>(a, other),
            }
        }

        /// The sums of one word (the first of eight; for loops that do not batch words).
        #[inline]
        pub fn sums(&self, word: u64) -> [F128; super::MAX_COLS] {
            let s = self.sums8(&[word, 0, 0, 0, 0, 0, 0, 0]);
            std::array::from_fn(|c| s[c][0])
        }

        /// Fixed column count C (the accumulators stay in vector registers).
        #[inline(always)]
        fn emit<const C: usize>(&self, a: &[u64; 8], other: Option<(&Self, &[u64; 8])>) -> [[F128; 8]; super::MAX_COLS] {
            let mut acc = [Acc::zero(); C];
            let mut add = |mats: &[[u64; 16]], words: &[u64; 8]| {
                let s = slices(words);
                for (m, &x) in mats.chunks_exact(C).zip(&s[..self.groups]) {
                    // A byte group that is zero in all eight words (sparse, guard-masked words)
                    // adds nothing.
                    if x == 0 {
                        continue;
                    }
                    for (acc, m) in acc.iter_mut().zip(m) {
                        acc.add(m, x);
                    }
                }
            };
            add(&self.mats, a);
            if let Some((o, b)) = other {
                add(&o.mats, b);
            }
            let mut out = [[F128::from_raw(0); 8]; super::MAX_COLS];
            for (o, acc) in out.iter_mut().zip(acc) {
                *o = acc.sums();
            }
            out
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni")))]
mod imp {
    use crate::field::eq::{ByteTables, MultiByteTables, MAX_COLS};
    use crate::field::simd::V;
    use jolt_algebra::F128;

    /// The byte tables of the weights.
    pub struct BitSums {
        tabs: ByteTables,
    }

    impl BitSums {
        pub fn new(weights: &[F128]) -> Self {
            BitSums { tabs: ByteTables::new(weights) }
        }

        /// The number of byte groups (the weights over 8, rounded up).
        pub fn groups(&self) -> usize {
            self.tabs.tables.len()
        }

        /// [sum_i bit_i(v) w_i for v < 8], bit i of vector v being bit i % 64 of words[v][i / 64]
        /// (at most 16 groups).
        #[inline]
        pub fn sums(&self, words: &[[u64; 2]; 8]) -> [F128; 8] {
            assert!(self.groups() <= 16);
            words.map(|w| self.tabs.sum_bits(&w))
        }

        /// [sum_{j < 64} bit_j(words[v]) w_{8 first + j} for v < 8]: the words under groups
        /// first .. first + 8 (those that exist). Panics if `first > groups()`.
        #[inline]
        pub fn sums_at(&self, first: usize, words: &[u64; 8]) -> [F128; 8] {
            let t = &self.tabs.tables[first..(first + 8).min(self.groups())];
            // Zero words (sparse columns) add the tables' zero entries.
            words.map(|w| if w == 0 { F128::from_raw(0) } else { t.iter().enumerate().fold(V::zero(), |s, (k, t)| s.add(V::at(t, ((w >> (8 * k)) & 0xff) as usize))).get() })
        }

        /// Block sums of eight words, a block being b = `groups()` bytes (1, 2, 4 or 8): out[k][v]
        /// = sum_{j < 8b} bit_{8bk + j}(words[v]) w_j for every block k < 8 / b.
        #[inline]
        pub fn block_sums(&self, words: &[u64; 8], out: &mut [[F128; 8]]) {
            let b = self.groups();
            assert!(b.is_power_of_two() && b <= 8 && out.len() >= 8 / b);
            let t = &self.tabs.tables;
            for (k, o) in out.iter_mut().take(8 / b).enumerate() {
                *o = words.map(|w| {
                    let x = if b == 8 { w } else { (w >> (8 * b * k)) & ((1u64 << (8 * b)) - 1) };
                    // Zero blocks (most guard and flag rows) read nothing.
                    if x == 0 {
                        F128::from_raw(0)
                    } else {
                        (0..b).fold(V::zero(), |s, j| s.add(V::at(&t[j], ((x >> (8 * j)) & 0xff) as usize))).get()
                    }
                });
            }
        }
    }

    /// The subset-sum tables of the columns. Every word must lie below 2^bits (`words[v] >> bits
    /// == 0`, `bits` being the length of the weight vectors): a table has no entries for higher
    /// bits, and a chunk that holds one adds zero instead of its sum.
    pub struct ColumnSums {
        tabs: MultiByteTables,
        bits: usize,
    }

    impl ColumnSums {
        /// `weights[c]` is the weight vector of column c (all of equal length <= 64); 4-bit
        /// chunks with `nibbles`, bytes otherwise.
        pub fn new(weights: &[&[F128]], nibbles: bool) -> Self {
            ColumnSums { tabs: MultiByteTables::new(weights, nibbles), bits: weights.first().map(|w| w.len()).unwrap_or(0) }
        }

        /// Size of the tables in bytes.
        pub fn bytes(&self) -> usize {
            self.tabs.bytes()
        }

        /// out[c][v] = sum_k w_c(k) bit_k(words[v]) for c < cols (zero beyond `cols`).
        #[inline]
        pub fn sums8(&self, words: &[u64; 8]) -> [[F128; 8]; MAX_COLS] {
            self.sums_pair8(words, None)
        }

        /// sums8(a) + other.sums8(b) for tables of the same shape.
        #[inline]
        pub fn sums_pair8(&self, a: &[u64; 8], other: Option<(&Self, &[u64; 8])>) -> [[F128; 8]; MAX_COLS] {
            debug_assert!(super::below(self.bits, a) && other.is_none_or(|(o, b)| super::below(o.bits, b)));
            let mut out = [[F128::from_raw(0); 8]; MAX_COLS];
            for v in 0..8 {
                let s = match other {
                    Some((o, b)) => self.tabs.sums_pair(a[v], &o.tabs, b[v]),
                    None => self.tabs.sums(a[v]),
                };
                for (o, s) in out.iter_mut().zip(s) {
                    o[v] = s;
                }
            }
            out
        }

        /// The sums of one word.
        #[inline]
        pub fn sums(&self, word: u64) -> [F128; MAX_COLS] {
            debug_assert!(super::below(self.bits, &[word]));
            self.tabs.sums(word)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::eq::{ByteTables, MultiByteTables};
    use crate::protocol::TestRng;
    use jolt_algebra::F128;

    /// sum_i bit_i w_i of a bit vector from its words, bit by bit.
    fn naive(weights: &[F128], words: &[u64]) -> F128 {
        weights.iter().enumerate().filter(|(i, _)| words[i / 64] >> (i % 64) & 1 == 1).fold(F128::from_raw(0), |a, (_, &w)| a + w)
    }

    /// A random word, sparse for some seeds (guard-like rows: mostly zero bytes).
    fn word(rng: &mut TestRng, sparse: bool) -> u64 {
        let w = rng.next_u64();
        if sparse {
            w & rng.next_u64() & rng.next_u64() & 0x00ff_0000_ff00_00ff
        } else {
            w
        }
    }

    #[test]
    fn sums_match_byte_tables() {
        let mut rng = TestRng(0x5eed_b175);
        for len in [1, 5, 8, 9, 63, 64, 88, 100, 127, 128] {
            let weights = rng.ks(len);
            let (sums, tabs) = (BitSums::new(&weights), ByteTables::new(&weights));
            assert_eq!(sums.groups(), tabs.tables.len());
            for trial in 0..64 {
                let mut words = [[0u64; 2]; 8];
                for (v, w) in words.iter_mut().enumerate() {
                    if (trial + v) % 5 != 0 {
                        // Bits beyond the weights are zero, as in the rows of a relation.
                        let mask = |k: usize| if len >= 64 * (k + 1) { u64::MAX } else if len <= 64 * k { 0 } else { (1u64 << (len - 64 * k)) - 1 };
                        *w = [word(&mut rng, trial % 3 == 0) & mask(0), word(&mut rng, trial % 3 == 1) & mask(1)];
                    }
                }
                let got = sums.sums(&words);
                for (v, w) in words.iter().enumerate() {
                    assert_eq!(got[v], tabs.sum_bits(w), "len {len} trial {trial} vector {v}");
                    assert_eq!(got[v], naive(&weights, w));
                }
            }
        }
    }

    #[test]
    fn sums_at_match_byte_tables() {
        let mut rng = TestRng(0xc01_5a75);
        for len in [5, 40, 64, 256, 1024] {
            let weights = rng.ks(len);
            let (sums, tabs) = (BitSums::new(&weights), ByteTables::new(&weights));
            let mask = if len >= 64 { u64::MAX } else { (1u64 << len) - 1 };
            for first in (0..tabs.tables.len()).step_by(8) {
                let words: [u64; 8] = std::array::from_fn(|v| if v == 3 { 0 } else { word(&mut rng, v % 2 == 0) & mask });
                let got = sums.sums_at(first, &words);
                for (v, &w) in words.iter().enumerate() {
                    let want = (0..8).filter(|k| first + k < tabs.tables.len()).fold(F128::from_raw(0), |a, k| a + tabs.tables[first + k][((w >> (8 * k)) & 0xff) as usize]);
                    assert_eq!(got[v], want, "len {len} first {first} word {v}");
                    assert_eq!(got[v], naive(&weights[8 * first..(8 * first + 64).min(len)], &[w]));
                }
            }
        }
    }

    #[test]
    fn column_sums_match_multi_byte_tables() {
        let mut rng = TestRng(0xc0_1a55);
        for (cols, bits) in [(1, 1), (1, 64), (2, 9), (3, 24), (5, 40), (7, 63), (8, 64), (8, 17)] {
            let make = |rng: &mut TestRng| -> Vec<Vec<F128>> { (0..cols).map(|_| rng.ks(bits)).collect() };
            let (wa, wb) = (make(&mut rng), make(&mut rng));
            let (ra, rb): (Vec<&[F128]>, Vec<&[F128]>) = (wa.iter().map(|w| &w[..]).collect(), wb.iter().map(|w| &w[..]).collect());
            let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
            for nibbles in [false, true] {
                let (sa, sb) = (ColumnSums::new(&ra, nibbles), ColumnSums::new(&rb, nibbles));
                let (ta, tb) = (MultiByteTables::new(&ra, nibbles), MultiByteTables::new(&rb, nibbles));
                for trial in 0..32 {
                    let words = |rng: &mut TestRng| -> [u64; 8] { std::array::from_fn(|v| if (trial + v) % 6 == 0 { 0 } else { word(rng, trial % 2 == 0) & mask }) };
                    let (a, b) = (words(&mut rng), words(&mut rng));
                    let (one, pair) = (sa.sums8(&a), sa.sums_pair8(&a, Some((&sb, &b))));
                    for v in 0..8 {
                        let (want, want_pair) = (ta.sums(a[v]), ta.sums_pair(a[v], &tb, b[v]));
                        for c in 0..MAX_COLS {
                            assert_eq!(one[c][v], want[c], "cols {cols} bits {bits} trial {trial} word {v} column {c}");
                            assert_eq!(pair[c][v], want_pair[c], "cols {cols} bits {bits} trial {trial} word {v} column {c}");
                        }
                        assert_eq!(sa.sums(a[v]), want);
                    }
                    for c in 0..cols {
                        assert_eq!(one[c][1], naive(&wa[c], &[a[1]]));
                    }
                }
            }
        }
    }

    /// Byte and nibble columns of one shape are not a pair, on either backend.
    #[test]
    #[should_panic]
    fn byte_and_nibble_columns_do_not_pair() {
        let weights = TestRng(0x9a1e).ks(8);
        let (bytes, nibbles) = (ColumnSums::new(&[&weights[..]], false), ColumnSums::new(&[&weights[..]], true));
        bytes.sums_pair8(&[1; 8], Some((&nibbles, &[1; 8])));
    }

    #[test]
    fn block_sums_match_byte_tables() {
        let mut rng = TestRng(0xb10c5);
        for bytes in [1usize, 2, 4, 8] {
            let weights = rng.ks(8 * bytes);
            let (sums, tabs) = (BitSums::new(&weights), ByteTables::new(&weights));
            for trial in 0..64 {
                let words: [u64; 8] = std::array::from_fn(|v| if (trial + v) % 7 == 0 { 0 } else { word(&mut rng, trial % 2 == 0) });
                let mut got = [[F128::from_raw(0); 8]; 8];
                sums.block_sums(&words, &mut got);
                for (k, row) in got.iter().take(8 / bytes).enumerate() {
                    for (v, &w) in words.iter().enumerate() {
                        let x = w >> (8 * bytes * k);
                        let block = if bytes == 8 { x } else { x & ((1u64 << (8 * bytes)) - 1) };
                        assert_eq!(row[v], tabs.sum_bits(&[block]), "bytes {bytes} trial {trial} block {k} word {v}");
                        assert_eq!(row[v], naive(&weights, &[block]));
                    }
                }
            }
        }
    }
}
