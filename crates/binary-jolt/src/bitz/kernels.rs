// SPDX-License-Identifier: MIT OR Apache-2.0
//! GF(2^128) kernels of the BitZ prover on binary-jolt's vector types ([`crate::simd`]).
//!
//! Every kernel has a generic body over [`crate::simd::V`] / [`Mul`] / [`Wide`] — NEON registers on AArch64,
//! PCLMULQDQ XMM registers on x86-64, `K` arithmetic elsewhere (the portable fallback) — and, on x86-64 with
//! AVX-512F and VPCLMULQDQ, a four-lane ZMM body ([`crate::simd::V4`]) whose tails (fewer than four
//! elements) run through the generic body. Results are the same field elements as `K` arithmetic (products
//! are exact, sums are XOR), which the tests check against plain `K` operations, tails included.
//!
//! Like the rest of the crate, the vector paths are selected at compile time (`-C target-cpu=native` on the
//! benchmark hosts): `cfg(target_feature)` rather than runtime detection, so no dispatch sits in the hot loops.

use crate::protocol::K;
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use crate::simd::{mul4, Mul4, V4};
use crate::simd::{Mul, V};

/// out[i] = a[i]·b[i] for i < out.len().
#[inline]
pub fn mul_elems(a: &[u128], b: &[u128], out: &mut [u128]) {
    let n = out.len();
    assert!(a.len() >= n && b.len() >= n);
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) { n & !3 } else { 0 };
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    {
        let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ every length (asserted).
            unsafe { mul4(V4::load(pa.add(i)), V4::load(pb.add(i))).store(po.add(i)) };
        }
    }
    for i in done..n {
        crate::simd::mul(V::at_raw(a, i), V::at_raw(b, i)).put_raw(out, i);
    }
}

/// a[i] ← a[i]·b[i] for i < a.len().
#[inline]
pub fn mul_assign_elems(a: &mut [u128], b: &[u128]) {
    let n = a.len();
    assert!(b.len() >= n);
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) { n & !3 } else { 0 };
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    {
        let (pa, pb) = (a.as_mut_ptr(), b.as_ptr());
        for i in (0..done).step_by(4) {
            // SAFETY: i + 3 < n ≤ both lengths (asserted).
            unsafe { mul4(V4::load(pa.add(i)), V4::load(pb.add(i))).store(pa.add(i)) };
        }
    }
    for i in done..n {
        crate::simd::mul(V::at_raw(a, i), V::at_raw(b, i)).put_raw(a, i);
    }
}

/// dst[i] = m·src[i] for i < dst.len().
#[inline]
pub fn scale_into(src: &[u128], m: K, dst: &mut [u128]) {
    let n = dst.len();
    assert!(src.len() >= n);
    let mm = Mul::new(m);
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) { n & !3 } else { 0 };
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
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

/// A lookup round's two Gruen sums over a run of columns: Σ_i eq[i]·e0[i]·o0[i] and Σ_i eq[i]·(e0[i] + e1[i])·(o0[i] + o1[i]).
#[inline]
pub fn pair_sums(e0: &[u128], o0: &[u128], e1: &[u128], o1: &[u128], eq: &[K]) -> [K; 2] {
    let n = eq.len();
    assert!(e0.len() >= n && o0.len() >= n && e1.len() >= n && o1.len() >= n);
    let (mut a, mut c) = (crate::simd::Wide::zero(), crate::simd::Wide::zero());
    // The elements the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) { n & !3 } else { 0 };
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    {
        use crate::simd::Wide4;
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
        a.madd(&m, crate::simd::mul(x0, y0));
        c.madd(&m, crate::simd::mul(x0.add(x1), y0.add(y1)));
    }
    [a.get(), c.get()]
}

/// The Gruen sums of [`pair_sums`] over rows of positions (E, O) interleaved: e0, o0 from r0[2i], r0[2i + 1] and e1,
/// o1 from r1[2i], r1[2i + 1], for i < eq.len().
#[inline]
pub fn pair_sums_rows(r0: &[u128], r1: &[u128], eq: &[K]) -> [K; 2] {
    let n = eq.len();
    assert!(r0.len() >= 2 * n && r1.len() >= 2 * n);
    let (mut a, mut c) = (crate::simd::Wide::zero(), crate::simd::Wide::zero());
    // The positions the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) { n & !3 } else { 0 };
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    {
        use crate::simd::Wide4;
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
        a.madd(&m, crate::simd::mul(x0, y0));
        c.madd(&m, crate::simd::mul(x0.add(x1), y0.add(y1)));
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
    let done = if cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) { n & !3 } else { 0 };
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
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
/// [`crate::simd::stream_fence`] before the data is read elsewhere: SFENCE orders only the calling thread's stores).
///
/// # Safety
/// dst .. dst + src.len() is writable, 16-byte aligned and does not overlap `src`.
#[inline]
pub unsafe fn stream_into(dst: *mut u128, src: &[u128]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    crate::simd::stream_copy(dst, src.as_ptr(), src.len());
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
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

/// acc[j] += Σ_c eq[c]·bit j of words[c], for the 64 rows of a word row (the post-GKR B(b) = Σ_c eq(α_c, c)·bit).
#[inline]
pub fn acc_bits(words: &[u64], eq: &[K], acc: &mut [u128; 64]) {
    assert_eq!(words.len(), eq.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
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
    for (&w, e) in words.iter().zip(eq) {
        let e = e.to_raw();
        let mut x = w;
        while x != 0 {
            acc[x.trailing_zeros() as usize] ^= e;
            x &= x - 1;
        }
    }
}
