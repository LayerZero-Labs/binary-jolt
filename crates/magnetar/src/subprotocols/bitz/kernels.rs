// SPDX-License-Identifier: MIT OR Apache-2.0
//! GF(2^128) kernels of the BitZ prover on magnetar's vector types ([`crate::field::simd`]).
//!
//! Every kernel has a generic body over [`crate::field::simd::V`] / [`Mul`] / [`Wide`] — NEON registers on AArch64,
//! PCLMULQDQ XMM registers on x86-64, `K` arithmetic elsewhere (the portable fallback) — and, on x86-64 with
//! AVX-512F and VPCLMULQDQ, a four-lane ZMM body ([`crate::field::simd::V4`]) whose tails (fewer than four
//! elements) run through the generic body. On AArch64 the Gruen sums ([`pair_sums`], [`pair_sums_rows`]) and the
//! elementwise products have explicit PMULL/EOR3 bodies instead ([`neon`]: two elements per iteration with
//! independent accumulators); the folds and scalings keep the generic body. Results are the same field elements as
//! `K` arithmetic (products are exact, sums are XOR), which the tests check against plain `K` operations, tails
//! included.
//!
//! Like the rest of the crate, the vector paths are selected at compile time (`-C target-cpu=native` on the
//! benchmark hosts): `cfg(target_feature)` rather than runtime detection, so no dispatch sits in the hot loops.

use crate::protocol::K;
#[cfg(zmm)]
use crate::field::simd::{mul4, Mul4, V4};
use crate::field::simd::{Mul, V};

/// out[i] = a[i]·b[i] for i < out.len().
#[cfg_attr(target_arch = "aarch64", allow(unreachable_code, unused_variables))]
#[inline]
pub fn mul_elems(a: &[u128], b: &[u128], out: &mut [u128]) {
    let n = out.len();
    assert!(a.len() >= n && b.len() >= n);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every slice has n elements (asserted).
    return unsafe { neon::mul_elems(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n) };
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { n & !3 } else { 0 };
    #[cfg(zmm)]
    {
        let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ every length (asserted).
            unsafe { mul4(V4::load(pa.add(i)), V4::load(pb.add(i))).store(po.add(i)) };
        }
    }
    for i in done..n {
        crate::field::simd::mul(V::at_raw(a, i), V::at_raw(b, i)).put_raw(out, i);
    }
}

/// a[i] ← a[i]·b[i] for i < a.len().
#[cfg_attr(target_arch = "aarch64", allow(unreachable_code, unused_variables))]
#[inline]
pub fn mul_assign_elems(a: &mut [u128], b: &[u128]) {
    let n = a.len();
    assert!(b.len() >= n);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: both slices have n elements (asserted); the kernel reads each element before it writes it.
    return unsafe { neon::mul_elems(a.as_ptr(), b.as_ptr(), a.as_mut_ptr(), n) };
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { n & !3 } else { 0 };
    #[cfg(zmm)]
    {
        let (pa, pb) = (a.as_mut_ptr(), b.as_ptr());
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ both lengths (asserted).
            unsafe { mul4(V4::load(pa.add(i)), V4::load(pb.add(i))).store(pa.add(i)) };
        }
    }
    for i in done..n {
        crate::field::simd::mul(V::at_raw(a, i), V::at_raw(b, i)).put_raw(a, i);
    }
}

/// dst[i] = m·src[i] for i < dst.len().
#[inline]
pub fn scale_into(src: &[u128], m: K, dst: &mut [u128]) {
    let n = dst.len();
    assert!(src.len() >= n);
    let mm = Mul::new(m);
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { n & !3 } else { 0 };
    #[cfg(zmm)]
    {
        let m4 = Mul4::splat(&mm);
        let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ both lengths (asserted).
            unsafe { m4.mul(V4::load(ps.add(i))).store(pd.add(i)) };
        }
    }
    for i in done..n {
        mm.mul(V::at_raw(src, i)).put_raw(dst, i);
    }
}

/// AArch64 bodies of the hot kernels: explicit PMULL/EOR3 sequences, two elements per iteration with independent
/// accumulators (the generic body's one-element loop leaves the PMULL pipes waiting on its dependency chain and spends
/// more instructions on lane moves). Same field elements as the generic body: products are exact, sums are XOR.
///
/// The register helpers ([`add`], [`x3`], [`mulr`], [`Acc`]'s methods, ...) are `unsafe` only because the NEON
/// intrinsics are: NEON is baseline on AArch64 and they touch no memory. [`ld`] and [`st`] and the kernels below
/// state their pointer contracts.
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use crate::protocol::K;
    use std::arch::aarch64::*;

    pub(crate) type U = uint64x2_t;

    /// The reduction constant 0x87 in both lanes and zero ([`mulr`]'s k and z).
    #[inline(always)]
    pub(crate) unsafe fn consts() -> (U, U) {
        (vdupq_n_u64(0x87), vdupq_n_u64(0))
    }

    #[inline(always)]
    pub(crate) unsafe fn add(a: U, b: U) -> U {
        veorq_u64(a, b)
    }

    /// # Safety
    /// p points to a readable u128.
    #[inline(always)]
    pub(crate) unsafe fn ld(p: *const u128) -> U {
        vld1q_u64(p as *const u64)
    }

    /// # Safety
    /// p points to a writable u128.
    #[inline(always)]
    pub(crate) unsafe fn st(p: *mut u128, v: U) {
        vst1q_u64(p as *mut u64, v)
    }

    /// a ^ b ^ c (one EOR3 where the target has FEAT_SHA3).
    #[inline(always)]
    pub(crate) unsafe fn x3(a: U, b: U, c: U) -> U {
        #[cfg(target_feature = "sha3")]
        {
            veor3q_u64(a, b, c)
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            veorq_u64(a, veorq_u64(b, c))
        }
    }

    #[inline(always)]
    unsafe fn pl(a: U, b: U) -> U {
        vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b)))
    }

    #[inline(always)]
    unsafe fn ph(a: U, b: U) -> U {
        vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b)))
    }

    /// The lane swap of b (the cross terms' operand). One EXT, opaque to the compiler: otherwise LLVM rewrites the
    /// cross products PMULL(a, swap(b)) and PMULL2(a, swap(b)) as PMULL2(DUP(a₀), b) and PMULL2(a, DUP(b₀)), one more
    /// vector op per product in kernels bound by the vector pipes.
    #[inline(always)]
    pub(crate) unsafe fn swap(b: U) -> U {
        let r: U;
        std::arch::asm!("ext {r:v}.16b, {b:v}.16b, {b:v}.16b, #8", r = lateout(vreg) r, b = in(vreg) b, options(pure, nomem, nostack, preserves_flags));
        r
    }

    /// a·b reduced modulo x^128 + x^7 + x^2 + x + 1 (as `field::simd::Mul`), b's swap given; k = 0x87 in both lanes,
    /// z = 0.
    #[inline(always)]
    pub(crate) unsafe fn mulr(a: U, b: U, bs: U, k: U, z: U) -> U {
        let (t0, t2) = (pl(a, b), ph(a, b));
        let t1 = x3(pl(a, bs), ph(a, bs), vextq_u64::<1>(z, t2));
        let t1 = veorq_u64(t1, ph(t2, k));
        x3(t0, vextq_u64::<1>(z, t1), ph(t1, k))
    }

    /// An unreduced sum of products (low, middle, high 128-bit parts).
    #[derive(Clone, Copy)]
    pub(crate) struct Acc([U; 3]);

    impl Acc {
        #[inline(always)]
        pub(crate) unsafe fn zero() -> Self {
            Acc([vdupq_n_u64(0); 3])
        }

        /// self += a·b (b's swap bs).
        #[inline(always)]
        pub(crate) unsafe fn madd(&mut self, a: U, b: U, bs: U) {
            self.0[0] = veorq_u64(self.0[0], pl(a, b));
            self.0[1] = x3(self.0[1], pl(a, bs), ph(a, bs));
            self.0[2] = veorq_u64(self.0[2], ph(a, b));
        }

        #[inline(always)]
        pub(crate) unsafe fn merge(&mut self, o: Acc) {
            for (a, b) in self.0.iter_mut().zip(o.0) {
                *a = veorq_u64(*a, b);
            }
        }

        /// The reduced sum.
        #[inline(always)]
        pub(crate) unsafe fn get(self) -> K {
            let (k, z) = (vdupq_n_u64(0x87), vdupq_n_u64(0));
            let [t0, t1, t2] = self.0;
            let t1 = x3(t1, vextq_u64::<1>(z, t2), ph(t2, k));
            let r = x3(t0, vextq_u64::<1>(z, t1), ph(t1, k));
            K::from_raw(vreinterpretq_p128_u64(r))
        }
    }

    /// One position of a lookup round: a += w·(x0·y0), c += w·((x0 + x1)·(y0 + y1)).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pair_step(w: U, x0: U, y0: U, x1: U, y1: U, k: U, z: U, a: &mut Acc, c: &mut Acc) {
        let ws = swap(w);
        let p = mulr(x0, y0, swap(y0), k, z);
        let (xs, ys) = (veorq_u64(x0, x1), veorq_u64(y0, y1));
        let q = mulr(xs, ys, swap(ys), k, z);
        a.madd(p, w, ws);
        c.madd(q, w, ws);
    }

    /// [`super::pair_sums`] on raw pointers, n positions.
    ///
    /// # Safety
    /// Every pointer has n readable elements.
    #[inline]
    pub(crate) unsafe fn pair_sums(e0: *const u128, o0: *const u128, e1: *const u128, o1: *const u128, w: *const u128, n: usize) -> [K; 2] {
        let (k, z) = consts();
        let (mut a0, mut c0, mut a1, mut c1) = (Acc::zero(), Acc::zero(), Acc::zero(), Acc::zero());
        let mut i = 0;
        while i + 2 <= n {
            pair_step(ld(w.add(i)), ld(e0.add(i)), ld(o0.add(i)), ld(e1.add(i)), ld(o1.add(i)), k, z, &mut a0, &mut c0);
            let j = i + 1;
            pair_step(ld(w.add(j)), ld(e0.add(j)), ld(o0.add(j)), ld(e1.add(j)), ld(o1.add(j)), k, z, &mut a1, &mut c1);
            i += 2;
        }
        if i < n {
            pair_step(ld(w.add(i)), ld(e0.add(i)), ld(o0.add(i)), ld(e1.add(i)), ld(o1.add(i)), k, z, &mut a0, &mut c0);
        }
        a0.merge(a1);
        c0.merge(c1);
        [a0.get(), c0.get()]
    }

    /// [`super::pair_sums_rows`] on raw pointers, n positions ((E, O) interleaved in both rows).
    ///
    /// # Safety
    /// r0 and r1 have 2n readable elements, w has n.
    #[inline]
    pub(crate) unsafe fn pair_sums_rows(r0: *const u128, r1: *const u128, w: *const u128, n: usize) -> [K; 2] {
        let (k, z) = consts();
        let (mut a0, mut c0, mut a1, mut c1) = (Acc::zero(), Acc::zero(), Acc::zero(), Acc::zero());
        let mut i = 0;
        let at = |r: *const u128, i: usize, side: usize| ld(r.add(2 * i + side));
        while i + 2 <= n {
            pair_step(ld(w.add(i)), at(r0, i, 0), at(r0, i, 1), at(r1, i, 0), at(r1, i, 1), k, z, &mut a0, &mut c0);
            let j = i + 1;
            pair_step(ld(w.add(j)), at(r0, j, 0), at(r0, j, 1), at(r1, j, 0), at(r1, j, 1), k, z, &mut a1, &mut c1);
            i += 2;
        }
        if i < n {
            pair_step(ld(w.add(i)), at(r0, i, 0), at(r0, i, 1), at(r1, i, 0), at(r1, i, 1), k, z, &mut a0, &mut c0);
        }
        a0.merge(a1);
        c0.merge(c1);
        [a0.get(), c0.get()]
    }

    /// out[i] = a[i]·b[i], two per iteration.
    ///
    /// # Safety
    /// a and b have n readable elements, out n writable ones (out may equal a).
    #[inline]
    pub(crate) unsafe fn mul_elems(a: *const u128, b: *const u128, out: *mut u128, n: usize) {
        let (k, z) = consts();
        let mut i = 0;
        while i + 2 <= n {
            let (b0, b1) = (ld(b.add(i)), ld(b.add(i + 1)));
            let p0 = mulr(ld(a.add(i)), b0, swap(b0), k, z);
            let p1 = mulr(ld(a.add(i + 1)), b1, swap(b1), k, z);
            st(out.add(i), p0);
            st(out.add(i + 1), p1);
            i += 2;
        }
        if i < n {
            let b0 = ld(b.add(i));
            st(out.add(i), mulr(ld(a.add(i)), b0, swap(b0), k, z));
        }
    }
}

/// A lookup round's two Gruen sums over a run of columns: Σ_i eq[i]·e0[i]·o0[i] and Σ_i eq[i]·(e0[i] + e1[i])·(o0[i] + o1[i]).
#[inline]
pub fn pair_sums(e0: &[u128], o0: &[u128], e1: &[u128], o1: &[u128], eq: &[K]) -> [K; 2] {
    let n = eq.len();
    assert!(e0.len() >= n && o0.len() >= n && e1.len() >= n && o1.len() >= n);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every slice has n elements (asserted); K is a u128 wrapper.
    return unsafe { neon::pair_sums(e0.as_ptr(), o0.as_ptr(), e1.as_ptr(), o1.as_ptr(), eq.as_ptr() as *const u128, n) };
    #[allow(unreachable_code)]
    pair_sums_generic(e0, o0, e1, o1, eq)
}

/// [`pair_sums`] through the generic (and x86-64) body: the reference of the AArch64 one (tests, benchmarks).
#[doc(hidden)]
#[inline]
pub fn pair_sums_generic(e0: &[u128], o0: &[u128], e1: &[u128], o1: &[u128], eq: &[K]) -> [K; 2] {
    let n = eq.len();
    assert!(e0.len() >= n && o0.len() >= n && e1.len() >= n && o1.len() >= n);
    let (mut a, mut c) = (crate::field::simd::Wide::zero(), crate::field::simd::Wide::zero());
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { n & !3 } else { 0 };
    #[cfg(zmm)]
    {
        use crate::field::simd::Wide4;
        let (mut a4, mut c4) = (Wide4::zero(), Wide4::zero());
        let w = eq.as_ptr() as *const u128;
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ every length (asserted); K is a u128 wrapper.
            unsafe {
                let (x0, y0) = (V4::load(e0.as_ptr().add(i)), V4::load(o0.as_ptr().add(i)));
                let (x1, y1) = (V4::load(e1.as_ptr().add(i)), V4::load(o1.as_ptr().add(i)));
                let m = Mul4::of(V4::load(w.add(i)));
                a4.madd(&m, mul4(x0, y0));
                c4.madd(&m, mul4(x0.add(x1), y0.add(y1)));
            }
        }
        a.merge(a4.sum());
        c.merge(c4.sum());
    }
    for (i, &w) in eq.iter().enumerate().skip(done) {
        let m = Mul::new(w);
        let (x0, y0, x1, y1) = (V::at_raw(e0, i), V::at_raw(o0, i), V::at_raw(e1, i), V::at_raw(o1, i));
        a.madd(&m, crate::field::simd::mul(x0, y0));
        c.madd(&m, crate::field::simd::mul(x0.add(x1), y0.add(y1)));
    }
    [a.get(), c.get()]
}

/// The Gruen sums of [`pair_sums`] over rows of positions (E, O) interleaved: e0, o0 from r0[2i], r0[2i + 1] and e1,
/// o1 from r1[2i], r1[2i + 1], for i < eq.len().
#[cfg_attr(target_arch = "aarch64", allow(unreachable_code, unused_variables))]
#[inline]
pub fn pair_sums_rows(r0: &[u128], r1: &[u128], eq: &[K]) -> [K; 2] {
    let n = eq.len();
    assert!(r0.len() >= 2 * n && r1.len() >= 2 * n);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: both rows have 2n elements and eq n (asserted); K is a u128 wrapper.
    return unsafe { neon::pair_sums_rows(r0.as_ptr(), r1.as_ptr(), eq.as_ptr() as *const u128, n) };
    let (mut a, mut c) = (crate::field::simd::Wide::zero(), crate::field::simd::Wide::zero());
    // The positions the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { n & !3 } else { 0 };
    #[cfg(zmm)]
    {
        use crate::field::simd::Wide4;
        let (mut a4, mut c4) = (Wide4::zero(), Wide4::zero());
        let w = eq.as_ptr() as *const u128;
        for i in (0..done).step_by(4) {
            // SAFETY: positions i .. i + 4 lie in both rows (2(i + 3) + 1 < 2n, asserted); K is a u128 wrapper.
            unsafe {
                let (u0, v0) = (V4::load(r0.as_ptr().add(2 * i)), V4::load(r0.as_ptr().add(2 * i + 4)));
                let (u1, v1) = (V4::load(r1.as_ptr().add(2 * i)), V4::load(r1.as_ptr().add(2 * i + 4)));
                let (x0, y0, x1, y1) = (V4::evens(u0, v0), V4::odds(u0, v0), V4::evens(u1, v1), V4::odds(u1, v1));
                let m = Mul4::of(V4::load(w.add(i)));
                a4.madd(&m, mul4(x0, y0));
                c4.madd(&m, mul4(x0.add(x1), y0.add(y1)));
            }
        }
        a.merge(a4.sum());
        c.merge(c4.sum());
    }
    for (i, &w) in eq.iter().enumerate().skip(done) {
        let m = Mul::new(w);
        let (x0, y0, x1, y1) = (V::at_raw(r0, 2 * i), V::at_raw(r0, 2 * i + 1), V::at_raw(r1, 2 * i), V::at_raw(r1, 2 * i + 1));
        a.madd(&m, crate::field::simd::mul(x0, y0));
        c.madd(&m, crate::field::simd::mul(x0.add(x1), y0.add(y1)));
    }
    [a.get(), c.get()]
}

/// out[i] = a[i] + x·(a[i] + b[i]) for i < out.len(): a pair of tables bound at x.
#[inline]
pub fn fold_into(a: &[u128], b: &[u128], x: K, out: &mut [u128]) {
    let n = out.len();
    assert!(a.len() >= n && b.len() >= n);
    let m = Mul::new(x);
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { n & !3 } else { 0 };
    #[cfg(zmm)]
    {
        let m4 = Mul4::splat(&m);
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ every length (asserted).
            unsafe { m4.fold(V4::load(a.as_ptr().add(i)), V4::load(b.as_ptr().add(i))).store(out.as_mut_ptr().add(i)) };
        }
    }
    for i in done..n {
        m.fold(V::at_raw(a, i), V::at_raw(b, i)).put_raw(out, i);
    }
}

/// dst[i] = src[i] for i < src.len(), with non-temporal stores on x86-64 with AVX-512 (the writing task fences with
/// [`crate::field::simd::stream_fence`] before the data is read elsewhere: SFENCE orders only the calling thread's stores).
///
/// # Safety
/// dst .. dst + src.len() is writable, 16-byte aligned and does not overlap `src`.
#[inline]
pub unsafe fn stream_into(dst: *mut u128, src: &[u128]) {
    #[cfg(zmm)]
    crate::field::simd::stream_copy(dst, src.as_ptr(), src.len());
    #[cfg(not(zmm))]
    std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
}

/// out[2i] = e[i], out[2i + 1] = o[i] for i < e.len().
#[inline]
pub fn interleave(e: &[u128], o: &[u128], out: &mut [u128]) {
    assert!(o.len() >= e.len() && out.len() >= 2 * e.len());
    for ((pair, &x), &y) in out.chunks_exact_mut(2).zip(e).zip(o) {
        pair[0] = x;
        pair[1] = y;
    }
}

/// Words with at most this many set bits take [`acc_bits`]'s bit walk, denser ones its byte buckets (measured on M4:
/// about 0.9 ns per set bit walked against about 4 ns per word bucketed).
const SPARSE_BITS: u32 = 8;

/// acc[j] += Σ_c eq[c]·bit j of words[c], for the 64 rows of a word row (the post-GKR B(b) = Σ_c eq(α_c, c)·bit).
#[inline]
pub fn acc_bits(words: &[u64], eq: &[K], acc: &mut [u128; 64]) {
    assert_eq!(words.len(), eq.len());
    #[cfg(zmm)]
    {
        use std::arch::x86_64::*;
        // Each bit selects one 128-bit lane, i.e. two 64-bit mask bits.
        const SPREAD: [u8; 16] = {
            let mut t = [0u8; 16];
            let mut v = 0;
            while v < 16 {
                let mut m = 0u8;
                let mut i = 0;
                while i < 4 {
                    if (v >> i) & 1 == 1 {
                        m |= 3 << (2 * i);
                    }
                    i += 1;
                }
                t[v] = m;
                v += 1;
            }
            t
        };
        // SAFETY: the module is compiled with avx512f; acc holds 64 elements, read and written as 16 groups.
        unsafe {
            let p = acc.as_mut_ptr();
            let mut a: [__m512i; 16] = std::array::from_fn(|g| _mm512_loadu_si512(p.add(4 * g) as *const _));
            for (&w, e) in words.iter().zip(eq) {
                if w == 0 {
                    continue;
                }
                let ev = _mm512_broadcast_i32x4(_mm_loadu_si128(e as *const K as *const __m128i));
                for (g, x) in a.iter_mut().enumerate() {
                    let k = SPREAD[((w >> (4 * g)) & 15) as usize];
                    *x = _mm512_mask_xor_epi64(*x, k, *x, ev);
                }
            }
            for (g, x) in a.iter().enumerate() {
                _mm512_storeu_si512(p.add(4 * g) as *mut _, *x);
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        // A sparse word walks its set bits (one 16-byte update each); a dense one goes to byte buckets, bk[g][v] = Σ eq[c]
        // over the dense words whose byte g is v (eight updates whatever its density, against about 32 for a random
        // word), and row 8g + i then gets the buckets of the bytes with bit i set. The density is mostly uniform along a
        // word row (one M word kind per row), so the branch predicts well. Bucket 0 of a byte collects the dense words
        // without bits there and is never read.
        let mut bk = [[0u128; 256]; 8];
        let mut dense = false;
        for (&w, e) in words.iter().zip(eq) {
            let e = e.to_raw();
            if w.count_ones() <= SPARSE_BITS {
                let mut x = w;
                while x != 0 {
                    acc[x.trailing_zeros() as usize] ^= e;
                    x &= x - 1;
                }
            } else {
                dense = true;
                for (g, b) in bk.iter_mut().enumerate() {
                    b[((w >> (8 * g)) & 0xff) as usize] ^= e;
                }
            }
        }
        if dense {
            for (g, b) in bk.iter().enumerate() {
                let rows = &mut acc[8 * g..8 * g + 8];
                for (v, &x) in b.iter().enumerate().skip(1) {
                    if x == 0 {
                        continue;
                    }
                    let mut bits = v;
                    while bits != 0 {
                        rows[bits.trailing_zeros() as usize] ^= x;
                        bits &= bits - 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    fn raw(rng: &mut TestRng, n: usize) -> Vec<u128> {
        rng.ks(n).into_iter().map(|x| x.to_raw()).collect()
    }

    /// The products, the Gruen sums and the bit accumulation against plain `K` arithmetic, at every length up to 13
    /// (the two-element and four-element bodies and their tails).
    #[test]
    fn kernels_match_k_arithmetic() {
        let mut rng = TestRng(0x6e0_7ab5);
        let k = |x: u128| K::from_raw(x);
        for n in 0..14usize {
            let (a, b) = (raw(&mut rng, n), raw(&mut rng, n));
            let want: Vec<u128> = (0..n).map(|i| (k(a[i]) * k(b[i])).to_raw()).collect();
            let mut out = vec![0u128; n];
            mul_elems(&a, &b, &mut out);
            assert_eq!(out, want, "mul_elems n={n}");
            let mut inplace = a.clone();
            mul_assign_elems(&mut inplace, &b);
            assert_eq!(inplace, want, "mul_assign_elems n={n}");
            let (e0, o0, e1, o1, eq) = (raw(&mut rng, n), raw(&mut rng, n), raw(&mut rng, n), raw(&mut rng, n), rng.ks(n));
            let sums = (0..n).fold([K::from_raw(0); 2], |[x, y], i| {
                [x + eq[i] * k(e0[i]) * k(o0[i]), y + eq[i] * (k(e0[i]) + k(e1[i])) * (k(o0[i]) + k(o1[i]))]
            });
            assert_eq!(pair_sums(&e0, &o0, &e1, &o1, &eq), sums, "pair_sums n={n}");
            assert_eq!(pair_sums_generic(&e0, &o0, &e1, &o1, &eq), sums, "pair_sums_generic n={n}");
            let (mut r0, mut r1) = (vec![0u128; 2 * n], vec![0u128; 2 * n]);
            interleave(&e0, &o0, &mut r0);
            interleave(&e1, &o1, &mut r1);
            assert_eq!(pair_sums_rows(&r0, &r1, &eq), sums, "pair_sums_rows n={n}");
        }
    }

    #[test]
    fn bit_accumulation_matches_the_bit_walk() {
        let mut rng = TestRng(42);
        for n in [0usize, 1, 5, 64, 100] {
            // Zero, sparse (both paths of the portable body) and random words.
            let words: Vec<u64> = (0..n)
                .map(|i| match i % 7 {
                    3 => 0,
                    5 => rng.next_u64() & rng.next_u64() & rng.next_u64() & rng.next_u64(),
                    _ => rng.next_u64(),
                })
                .collect();
            let eq = rng.ks(n);
            let init: [u128; 64] = std::array::from_fn(|i| (i as u128) * 0x9e37_79b9);
            let mut acc = init;
            acc_bits(&words, &eq, &mut acc);
            let mut want = init;
            for (&w, e) in words.iter().zip(&eq) {
                for (j, x) in want.iter_mut().enumerate() {
                    if w >> j & 1 == 1 {
                        *x ^= e.to_raw();
                    }
                }
            }
            assert_eq!(acc, want, "n={n}");
        }
    }
}
