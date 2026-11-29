//! x86-64 kernels of [`crate::simd`]: field elements in XMM registers with PCLMULQDQ products,
//! and, with AVX-512F and VPCLMULQDQ, four elements per ZMM register ([`x4`]).
//!
//! Carry-less multiplication bounds these loops on x86: one (V)PCLMULQDQ issues about every two
//! cycles whatever its width, so a ZMM product does four 64 x 64 products for the price of one.
//! Products are Karatsuba (three carry-less multiplications: a0 b0, a1 b1 and (a0 + a1)(b0 + b1));
//! sums keep the three terms apart and form the middle part a0 b1 + a1 b0 = (a0 + a1)(b0 + b1) +
//! a0 b0 + a1 b1 once, at the reduction. Every value is the exact product or sum, reduced modulo
//! the same polynomial as `K` arithmetic, so results equal `K`'s bit for bit.

use super::K;
use std::arch::x86_64::*;

/// One field element in an XMM register (lane 0 the low 64 coefficients).
#[derive(Clone, Copy)]
pub struct V(pub(crate) __m128i);

impl V {
    #[inline(always)]
    pub fn zero() -> Self {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { V(_mm_setzero_si128()) }
    }

    #[inline(always)]
    pub fn of(x: K) -> Self {
        let r = x.to_raw();
        // SAFETY: SSE2 is baseline on x86_64. Building from the two halves avoids a 16-byte reload
        // of two 8-byte stores (a store-forwarding stall).
        unsafe { V(_mm_set_epi64x((r >> 64) as i64, r as i64)) }
    }

    #[inline(always)]
    pub fn get(self) -> K {
        // SAFETY: both types have 128 bits, every bit pattern is valid and x86_64 is little-endian.
        K::from_raw(unsafe { std::mem::transmute::<__m128i, u128>(self.0) })
    }

    /// The element at `p`.
    ///
    /// # Safety
    /// `p` points to 16 readable bytes.
    #[inline(always)]
    pub unsafe fn load(p: *const u128) -> Self {
        V(_mm_loadu_si128(p as *const __m128i))
    }

    /// Store the element at `p`.
    ///
    /// # Safety
    /// `p` points to 16 writable bytes.
    #[inline(always)]
    pub unsafe fn store(self, p: *mut u128) {
        _mm_storeu_si128(p as *mut __m128i, self.0)
    }

    /// Store the element at `p` without bringing its cache line in (MOVNTDQ): for tables larger
    /// than the caches, a write-only line then costs one memory write instead of a read and a
    /// write. The store is weakly ordered: call [`stream_fence`] before the data is handed to
    /// another thread.
    ///
    /// # Safety
    /// `p` points to 16 writable bytes and is 16-byte aligned.
    #[inline(always)]
    pub unsafe fn stream(self, p: *mut u128) {
        _mm_stream_si128(p as *mut __m128i, self.0)
    }

    #[inline(always)]
    pub fn add(self, o: V) -> V {
        V(xor(self.0, o.0))
    }

    #[inline(always)]
    pub fn add3(self, a: V, b: V) -> V {
        V(xor(self.0, xor(a.0, b.0)))
    }
}

/// Order the calling thread's earlier [`V::stream`] stores before its later stores (SFENCE).
#[cfg_attr(not(all(target_feature = "avx512f", target_feature = "vpclmulqdq")), allow(dead_code))]
#[inline(always)]
pub fn stream_fence() {
    // SAFETY: SSE is baseline on x86_64.
    unsafe { _mm_sfence() }
}

#[inline(always)]
fn xor(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe { _mm_xor_si128(a, b) }
}

/// The 64 x 64 carry-less product of the lanes `I` selects (bit 0: lane of `a`, bit 4: of `b`).
#[inline(always)]
fn clmul<const I: i32>(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: the module is compiled only with pclmulqdq.
    unsafe { _mm_clmulepi64_si128::<I>(a, b) }
}

/// a0 + a1 in both lanes (the Karatsuba middle operand).
#[inline(always)]
fn fold64(a: __m128i) -> __m128i {
    // SAFETY: SSE2 is baseline on x86_64; 0x4e swaps the two 64-bit lanes.
    xor(a, unsafe { _mm_shuffle_epi32::<0x4e>(a) })
}

/// Karatsuba terms of a b from a, b and their folds: [a0 b0, (a0 + a1)(b0 + b1), a1 b1].
#[inline(always)]
fn kara(a: __m128i, fa: __m128i, b: __m128i, fb: __m128i) -> [__m128i; 3] {
    [clmul::<0x00>(a, b), clmul::<0x00>(fa, fb), clmul::<0x11>(a, b)]
}

/// Reduce a sum of Karatsuba terms [lo, k, hi] (the product lo + (k + lo + hi) x^64 + hi x^128)
/// modulo x^128 + x^7 + x^2 + x + 1: the parts above x^128 fold back through a product with 0x87,
/// twice (as `F128`'s reduction).
#[inline(always)]
fn reduce([lo, k, hi]: [__m128i; 3]) -> V {
    // SAFETY: SSE2 is baseline on x86_64; BSLLI moves lane 0 up into lane 1.
    unsafe {
        let p = _mm_set_epi64x(0, 0x87);
        let mid = xor(k, xor(lo, hi));
        let mid = xor(xor(mid, _mm_slli_si128::<8>(hi)), clmul::<0x01>(hi, p));
        V(xor(xor(lo, _mm_slli_si128::<8>(mid)), clmul::<0x01>(mid, p)))
    }
}

/// A fixed multiplier: the element and its fold.
#[derive(Clone, Copy)]
pub struct Mul {
    m: __m128i,
    f: __m128i,
}

impl Mul {
    #[inline(always)]
    pub fn new(m: K) -> Self {
        Self::of(V::of(m))
    }

    /// The multiplier held in a register.
    #[inline(always)]
    pub fn of(m: V) -> Self {
        Mul { m: m.0, f: fold64(m.0) }
    }

    /// The Karatsuba terms of the product with x.
    #[inline(always)]
    fn terms(&self, x: V) -> [__m128i; 3] {
        kara(x.0, fold64(x.0), self.m, self.f)
    }

    /// m x.
    #[inline(always)]
    pub fn mul(&self, x: V) -> V {
        reduce(self.terms(x))
    }
}

/// a b.
#[inline(always)]
pub fn mul(a: V, b: V) -> V {
    Mul::of(b).mul(a)
}

/// A sum of products, unreduced: the sums of their Karatsuba terms, one reduction in `get`.
#[derive(Clone, Copy)]
pub struct Wide([__m128i; 3]);

impl Wide {
    #[inline(always)]
    pub fn zero() -> Self {
        Wide([V::zero().0; 3])
    }

    /// self += m x.
    #[inline(always)]
    pub fn madd(&mut self, m: &Mul, x: V) {
        let t = m.terms(x);
        for (a, b) in self.0.iter_mut().zip(t) {
            *a = xor(*a, b);
        }
    }

    /// self += a b.
    #[inline(always)]
    pub fn madd2(&mut self, a: V, b: V) {
        self.madd(&Mul::of(b), a);
    }

    #[inline(always)]
    pub fn merge(&mut self, o: Wide) {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a = xor(*a, b);
        }
    }

    #[inline(always)]
    pub fn get(self) -> K {
        self.reduced().get()
    }

    /// The reduced sum, in a register.
    #[inline(always)]
    pub fn reduced(self) -> V {
        reduce(self.0)
    }
}

/// Four field elements per ZMM register (lane i the element i), with AVX-512F and VPCLMULQDQ.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub mod x4 {
    use super::{Mul, Wide, V};
    use std::arch::x86_64::*;

    /// Four field elements.
    #[derive(Clone, Copy)]
    pub struct V4(pub(crate) __m512i);

    #[inline(always)]
    fn xor(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module is compiled only with avx512f.
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        // SAFETY: the module is compiled only with avx512f; 0x96 is the truth table of a ^ b ^ c.
        unsafe { _mm512_ternarylogic_epi64::<0x96>(a, b, c) }
    }

    /// Per 128-bit lane: the 64 x 64 carry-less product of the halves `I` selects (as `super::clmul`).
    #[inline(always)]
    fn clmul<const I: i32>(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module is compiled only with avx512f and vpclmulqdq.
        unsafe { _mm512_clmulepi64_epi128::<I>(a, b) }
    }

    /// Per lane, a0 + a1 in both halves.
    #[inline(always)]
    fn fold64(a: __m512i) -> __m512i {
        // SAFETY: the module is compiled only with avx512f; 0x4e swaps the halves of every lane.
        xor(a, unsafe { _mm512_shuffle_epi32::<0x4e>(a) })
    }

    #[inline(always)]
    fn kara(a: __m512i, fa: __m512i, b: __m512i, fb: __m512i) -> [__m512i; 3] {
        [clmul::<0x00>(a, b), clmul::<0x00>(fa, fb), clmul::<0x11>(a, b)]
    }

    /// `super::reduce` in every lane.
    #[inline(always)]
    fn reduce([lo, k, hi]: [__m512i; 3]) -> V4 {
        // SAFETY: the module is compiled only with avx512f; BSLLI moves the low half of every lane up.
        unsafe {
            let p = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
            let mid = xor3(k, lo, hi);
            let mid = xor3(mid, _mm512_bslli_epi128::<8>(hi), clmul::<0x01>(hi, p));
            V4(xor3(lo, _mm512_bslli_epi128::<8>(mid), clmul::<0x01>(mid, p)))
        }
    }

    /// The sum of the four lanes of `a` (every lane is a polynomial of the same form).
    #[inline(always)]
    fn lane_sum(a: __m512i) -> __m128i {
        // SAFETY: the module is compiled only with avx512f.
        unsafe {
            let h = _mm256_xor_si256(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64::<1>(a));
            _mm_xor_si128(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
        }
    }

    impl V4 {
        #[inline(always)]
        pub fn zero() -> Self {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_setzero_si512()) }
        }

        /// The four lanes from registers (inserts, no trip through memory).
        #[inline(always)]
        pub fn from_lanes(v: [V; 4]) -> Self {
            // SAFETY: the module is compiled only with avx512f.
            unsafe {
                let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v[0].0), v[1].0);
                let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v[2].0), v[3].0);
                V4(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi))
            }
        }

        /// Lane i is f(i).
        #[inline(always)]
        pub fn of_fn(f: impl Fn(usize) -> super::K) -> Self {
            let raw: [u128; 4] = std::array::from_fn(|i| f(i).to_raw());
            // SAFETY: `raw` holds four elements.
            unsafe { Self::load(raw.as_ptr()) }
        }

        /// x in every lane.
        #[inline(always)]
        pub fn splat(x: V) -> Self {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_broadcast_i32x4(x.0)) }
        }

        /// The four elements at p .. p + 4.
        ///
        /// # Safety
        /// `p` points to 64 readable bytes.
        #[inline(always)]
        pub unsafe fn load(p: *const u128) -> Self {
            V4(_mm512_loadu_si512(p as *const _))
        }

        /// Store the four elements at p .. p + 4.
        ///
        /// # Safety
        /// `p` points to 64 writable bytes.
        #[inline(always)]
        pub unsafe fn store(self, p: *mut u128) {
            _mm512_storeu_si512(p as *mut _, self.0)
        }

        /// Lane i from p + i stride.
        ///
        /// # Safety
        /// p + i stride is a readable element for i < 4.
        #[inline(always)]
        pub unsafe fn gather(p: *const u128, stride: usize) -> Self {
            let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(V::load(p).0), V::load(p.add(stride)).0);
            let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(V::load(p.add(2 * stride)).0), V::load(p.add(3 * stride)).0);
            V4(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi))
        }

        /// The four lanes.
        #[inline(always)]
        pub fn lanes(self) -> [V; 4] {
            // SAFETY: the module is compiled only with avx512f.
            unsafe {
                [
                    V(_mm512_castsi512_si128(self.0)),
                    V(_mm512_extracti32x4_epi32::<1>(self.0)),
                    V(_mm512_extracti32x4_epi32::<2>(self.0)),
                    V(_mm512_extracti32x4_epi32::<3>(self.0)),
                ]
            }
        }

        /// Store lane i at p + i stride.
        ///
        /// # Safety
        /// p + i stride is a writable element for i < 4.
        #[inline(always)]
        pub unsafe fn scatter(self, p: *mut u128, stride: usize) {
            for (i, v) in self.lanes().into_iter().enumerate() {
                v.store(p.add(i * stride));
            }
        }

        /// Store the four elements at p .. p + 4 without bringing the line in; `p` is 64-byte
        /// aligned (one whole cache line).
        ///
        /// # Safety
        /// `p` points to 64 writable bytes and is 64-byte aligned.
        #[inline(always)]
        pub unsafe fn stream_line(self, p: *mut u128) {
            _mm512_stream_si512(p as *mut _, self.0)
        }

        /// `V::stream` of the four elements at p .. p + 4.
        ///
        /// # Safety
        /// `p` points to 64 writable bytes and is 16-byte aligned.
        #[inline(always)]
        pub unsafe fn stream(self, p: *mut u128) {
            for (i, v) in self.lanes().into_iter().enumerate() {
                v.stream(p.add(i));
            }
        }

        #[inline(always)]
        pub fn add(self, o: V4) -> V4 {
            V4(xor(self.0, o.0))
        }

        /// The sum of the four lanes.
        #[inline(always)]
        pub fn sum(self) -> V {
            V(lane_sum(self.0))
        }

        /// Lanes (a0, a2, b0, b2): the even elements of a run of eight.
        #[inline(always)]
        pub fn evens(a: V4, b: V4) -> V4 {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_shuffle_i64x2::<0x88>(a.0, b.0)) }
        }

        /// Lanes (a1, a3, b1, b3): the odd elements of a run of eight.
        #[inline(always)]
        pub fn odds(a: V4, b: V4) -> V4 {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_shuffle_i64x2::<0xdd>(a.0, b.0)) }
        }

        /// Lanes (a0, a1, b0, b1).
        #[inline(always)]
        pub fn low_halves(a: V4, b: V4) -> V4 {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_shuffle_i64x2::<0x44>(a.0, b.0)) }
        }

        /// Lanes (a2, a3, b2, b3).
        #[inline(always)]
        pub fn high_halves(a: V4, b: V4) -> V4 {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_shuffle_i64x2::<0xee>(a.0, b.0)) }
        }

        /// Store (a_i, b_i) at p + i stride (two elements) for every lane i.
        ///
        /// # Safety
        /// p + i stride and the element after it are writable for i < 4.
        #[inline(always)]
        pub unsafe fn store_pairs(a: V4, b: V4, p: *mut u128, stride: usize) {
            let lo = _mm512_permutex2var_epi64(a.0, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), b.0);
            let hi = _mm512_permutex2var_epi64(a.0, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), b.0);
            _mm256_storeu_si256(p as *mut __m256i, _mm512_castsi512_si256(lo));
            _mm256_storeu_si256(p.add(stride) as *mut __m256i, _mm512_extracti64x4_epi64::<1>(lo));
            _mm256_storeu_si256(p.add(2 * stride) as *mut __m256i, _mm512_castsi512_si256(hi));
            _mm256_storeu_si256(p.add(3 * stride) as *mut __m256i, _mm512_extracti64x4_epi64::<1>(hi));
        }

        /// Lanes (a0, a0, a1, a1).
        #[inline(always)]
        pub fn dup_lo(self) -> V4 {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_shuffle_i64x2::<0x50>(self.0, self.0)) }
        }

        /// Lanes (a2, a2, a3, a3).
        #[inline(always)]
        pub fn dup_hi(self) -> V4 {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { V4(_mm512_shuffle_i64x2::<0xfa>(self.0, self.0)) }
        }

        /// Lanes (a0, a1) from p and (a2, a3) from q.
        ///
        /// # Safety
        /// p and q each point to two readable elements.
        #[inline(always)]
        pub unsafe fn load2(p: *const u128, q: *const u128) -> Self {
            let lo = _mm256_loadu_si256(p as *const __m256i);
            V4(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), _mm256_loadu_si256(q as *const __m256i)))
        }
    }

    /// Four fixed multipliers (one per lane) and their folds.
    #[derive(Clone, Copy)]
    pub struct Mul4 {
        m: __m512i,
        f: __m512i,
    }

    impl Mul4 {
        #[inline(always)]
        pub fn of(m: V4) -> Self {
            Mul4 { m: m.0, f: fold64(m.0) }
        }

        /// One multiplier in every lane.
        #[inline(always)]
        pub fn splat(m: &Mul) -> Self {
            // SAFETY: the module is compiled only with avx512f.
            unsafe { Mul4 { m: _mm512_broadcast_i32x4(m.m), f: _mm512_broadcast_i32x4(m.f) } }
        }

        #[inline(always)]
        fn terms(&self, x: V4) -> [__m512i; 3] {
            kara(x.0, fold64(x.0), self.m, self.f)
        }

        /// m x, lane by lane.
        #[inline(always)]
        pub fn mul(&self, x: V4) -> V4 {
            reduce(self.terms(x))
        }

        /// x0 + m (x0 + x1), lane by lane.
        #[inline(always)]
        pub fn fold(&self, x0: V4, x1: V4) -> V4 {
            x0.add(self.mul(x0.add(x1)))
        }
    }

    /// a b, lane by lane.
    #[inline(always)]
    pub fn mul4(a: V4, b: V4) -> V4 {
        Mul4::of(b).mul(a)
    }

    /// Four unreduced sums of products (lane by lane).
    #[derive(Clone, Copy)]
    pub struct Wide4([__m512i; 3]);

    impl Wide4 {
        #[inline(always)]
        pub fn zero() -> Self {
            Wide4([V4::zero().0; 3])
        }

        /// self += m x.
        #[inline(always)]
        pub fn madd(&mut self, m: &Mul4, x: V4) {
            let t = m.terms(x);
            for (a, b) in self.0.iter_mut().zip(t) {
                *a = xor(*a, b);
            }
        }

        /// self += a b.
        #[inline(always)]
        pub fn madd2(&mut self, a: V4, b: V4) {
            self.madd(&Mul4::of(b), a);
        }

        #[inline(always)]
        pub fn merge(&mut self, o: Wide4) {
            for (a, b) in self.0.iter_mut().zip(o.0) {
                *a = xor(*a, b);
            }
        }

        /// The four reduced sums.
        #[inline(always)]
        pub fn reduced(self) -> V4 {
            reduce(self.0)
        }

        /// The sum of the four lanes, unreduced.
        #[inline(always)]
        pub fn sum(self) -> Wide {
            Wide(self.0.map(lane_sum))
        }

        /// The sums of lanes 0 and 2 and of lanes 1 and 3, unreduced.
        #[inline(always)]
        pub fn sum_pairs(self) -> [Wide; 2] {
            // SAFETY: the module is compiled only with avx512f.
            let h = self.0.map(|a| unsafe { _mm256_xor_si256(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64::<1>(a)) });
            // SAFETY: as above.
            unsafe { [Wide(h.map(|x| _mm256_castsi256_si128(x))), Wide(h.map(|x| _mm256_extracti128_si256::<1>(x)))] }
        }
    }
}
