// SPDX-License-Identifier: MIT OR Apache-2.0
//! AVX-512 kernels on x86-64: four field elements per 512-bit register, products by VPCLMULQDQ
//! (four 64 x 64 carry-less products per instruction). Written for IntMul (rv64m.md M9); since BitZ
//! (fpcheck + BitZ) they serve the M Router's dense product-round folds ([`fold_pair_chunk`]).
//!
//! Compiled only when the target enables AVX-512F/BW and VPCLMULQDQ (e.g. `-C target-cpu=native`
//! on Zen 4/5 or Ice Lake and later); other targets use the generic `K` code. The results are the
//! same field elements as `K` arithmetic: products are exact, the reduction is the same map modulo
//! X^128 + X^7 + X^2 + X + 1, and addition is XOR, so only the instruction sequence differs.

#![allow(unused_unsafe)]

use crate::protocol::K;
use std::arch::x86_64::*;

/// Four field elements; lane i (bits 128 i .. 128 i + 127) holds one element, low 64
/// coefficients in its low quadword (the layout of four consecutive `u128` in memory).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct X4(__m512i);

#[inline(always)]
fn clmul<const IMM: i32>(a: __m512i, b: __m512i) -> __m512i {
    // SAFETY: the module is compiled only with VPCLMULQDQ and AVX-512F enabled.
    unsafe { _mm512_clmulepi64_epi128::<IMM>(a, b) }
}

#[inline(always)]
fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    // SAFETY: AVX-512F; 0x96 is the truth table of a ^ b ^ c.
    unsafe { _mm512_ternarylogic_epi64::<0x96>(a, b, c) }
}

#[inline(always)]
fn xor(a: __m512i, b: __m512i) -> __m512i {
    // SAFETY: AVX-512F.
    unsafe { _mm512_xor_si512(a, b) }
}

/// Each lane shifted left by 64 bits (its low quadword moved to the high one, zero below).
#[inline(always)]
fn up64(a: __m512i) -> __m512i {
    // SAFETY: AVX-512BW.
    unsafe { _mm512_bslli_epi128::<8>(a) }
}

/// X^128 = X^7 + X^2 + X + 1 in every quadword.
#[inline(always)]
fn poly() -> __m512i {
    // SAFETY: AVX-512F.
    unsafe { _mm512_set1_epi64(0x87) }
}

/// Reduce lo + mid X^64 + hi X^128 (per lane, each part below degree 128).
#[inline(always)]
fn reduce(lo: __m512i, mid: __m512i, hi: __m512i) -> __m512i {
    let k = poly();
    // hi X^128 = hi_l X^128 + hi_h X^192, and X^192 = X^64 (X^7 + X^2 + X + 1): fold into mid.
    let t = xor3(mid, up64(hi), clmul::<0x01>(hi, k));
    // lo + t X^64 = lo + t_l X^64 + t_h (X^7 + X^2 + X + 1).
    xor3(lo, up64(t), clmul::<0x01>(t, k))
}

/// Each lane shifted right by 64 bits.
#[inline(always)]
fn down64(a: __m512i) -> __m512i {
    // SAFETY: AVX-512BW.
    unsafe { _mm512_bsrli_epi128::<8>(a) }
}

/// The lanes with their two quadwords exchanged.
#[inline(always)]
fn swap64(a: __m512i) -> __m512i {
    // SAFETY: AVX-512F; 0x4e exchanges the two 64-bit halves of every 128-bit lane.
    unsafe { _mm512_shuffle_epi32::<0x4e>(a) }
}

/// x (X^7 + X^2 + X + 1) per 64-bit word, without the bits shifted out of each word.
#[inline(always)]
fn times_tail(x: __m512i) -> __m512i {
    // SAFETY: AVX-512F.
    unsafe { xor3(x, _mm512_slli_epi64::<1>(x), xor3(_mm512_slli_epi64::<2>(x), _mm512_slli_epi64::<7>(x), _mm512_setzero_si512())) }
}

/// Reduce low + high X^128 (per lane) by shifts: high X^128 = high (X^7 + X^2 + X + 1); the bits
/// that leave each 64-bit word move to the next word, and those beyond X^128 are reduced again
/// (fewer than 7 of them, so the second step cannot overflow).
#[inline(always)]
fn reduce_shift(low: __m512i, high: __m512i) -> __m512i {
    // SAFETY: AVX-512F.
    let carry = unsafe { xor3(_mm512_srli_epi64::<63>(high), _mm512_srli_epi64::<62>(high), _mm512_srli_epi64::<57>(high)) };
    let first = xor(times_tail(high), up64(carry));
    xor3(low, first, times_tail(down64(carry)))
}

/// Alternative product sequences (benchmarked in `speed`; the products are equal).
#[allow(dead_code)]
pub(super) mod alt {
    use super::*;

    /// Schoolbook products (four carry-less products), carry-less reduction.
    #[inline(always)]
    pub fn mul_school_clmul(a: X4, b: X4) -> X4 {
        let (a, b) = (a.0, b.0);
        let mid = xor(clmul::<0x01>(a, b), clmul::<0x10>(a, b));
        X4(reduce(clmul::<0x00>(a, b), mid, clmul::<0x11>(a, b)))
    }

    /// Schoolbook products, shift reduction.
    #[inline(always)]
    pub fn mul_school_shift(a: X4, b: X4) -> X4 {
        let (a, b) = (a.0, b.0);
        let mid = xor(clmul::<0x01>(a, b), clmul::<0x10>(a, b));
        let (lo, hi) = (clmul::<0x00>(a, b), clmul::<0x11>(a, b));
        X4(reduce_shift(xor(lo, up64(mid)), xor(hi, down64(mid))))
    }

    /// Karatsuba products (3 carry-less multiplications), carry-less reduction.
    #[inline(always)]
    pub fn mul_kara_clmul(a: X4, b: X4) -> X4 {
        let (a, b) = (a.0, b.0);
        let (lo, hi) = (clmul::<0x00>(a, b), clmul::<0x11>(a, b));
        let m = xor3(clmul::<0x00>(xor(a, swap64(a)), xor(b, swap64(b))), lo, hi);
        X4(reduce(lo, m, hi))
    }

    /// Karatsuba products, shift reduction.
    #[inline(always)]
    pub fn mul_kara_shift(a: X4, b: X4) -> X4 {
        let (a, b) = (a.0, b.0);
        let (lo, hi) = (clmul::<0x00>(a, b), clmul::<0x11>(a, b));
        let m = xor3(clmul::<0x00>(xor(a, swap64(a)), xor(b, swap64(b))), lo, hi);
        X4(reduce_shift(xor(lo, up64(m)), xor(hi, down64(m))))
    }

    /// Squaring with shift reduction.
    #[inline(always)]
    pub fn square_shift(a: X4) -> X4 {
        let a = a.0;
        X4(reduce_shift(clmul::<0x00>(a, a), clmul::<0x11>(a, a)))
    }
}

impl X4 {
    #[inline(always)]
    pub fn zero() -> Self {
        // SAFETY: AVX-512F.
        unsafe { X4(_mm512_setzero_si512()) }
    }

    /// The element k in every lane.
    #[inline(always)]
    pub fn splat(k: K) -> Self {
        // SAFETY: AVX-512F; u128 and __m128i have the same size and every bit pattern is valid.
        unsafe { X4(_mm512_broadcast_i32x4(std::mem::transmute::<u128, __m128i>(k.to_raw()))) }
    }

    /// Lanes p[0..4].
    ///
    /// # Safety
    /// `p` points to 4 readable u128.
    #[inline(always)]
    pub unsafe fn load(p: *const u128) -> Self {
        X4(_mm512_loadu_si512(p as *const _))
    }

    /// Store the lanes to p[0..4].
    ///
    /// # Safety
    /// `p` points to 4 writable u128.
    #[inline(always)]
    pub unsafe fn store(self, p: *mut u128) {
        _mm512_storeu_si512(p as *mut _, self.0)
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn of(k: [K; 4]) -> Self {
        let raw = k.map(|x| x.to_raw());
        // SAFETY: raw holds 4 u128.
        unsafe { Self::load(raw.as_ptr()) }
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn get(self) -> [K; 4] {
        let mut raw = [0u128; 4];
        // SAFETY: raw holds 4 u128.
        unsafe { self.store(raw.as_mut_ptr()) };
        raw.map(K::from_raw)
    }

    /// Lane i (i < 4).
    #[cfg(test)]
    #[inline(always)]
    pub fn lane(self, i: usize) -> K {
        self.get()[i]
    }

    #[inline(always)]
    pub fn add(self, o: X4) -> X4 {
        X4(xor(self.0, o.0))
    }

    /// The sum of the four lanes.
    #[inline(always)]
    pub fn sum(self) -> K {
        // SAFETY: AVX-512F / AVX2 lane extraction; u128 and __m128i have the same size.
        unsafe {
            let h = _mm256_xor_si256(_mm512_castsi512_si256(self.0), _mm512_extracti64x4_epi64::<1>(self.0));
            let q = _mm_xor_si128(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
            K::from_raw(std::mem::transmute::<__m128i, u128>(q))
        }
    }

    /// Per lane: self if `mask` has the lane's bit (bit i for lane i), else `other`.
    #[cfg(test)]
    #[inline(always)]
    pub fn select(mask: u8, a: X4, other: X4) -> X4 {
        // Spread lane bit i to quadword bits 2i and 2i + 1.
        let m = (mask & 1) * 3 | (mask & 2) * 6 | (mask & 4) * 12 | (mask & 8) * 24;
        // SAFETY: AVX-512F.
        unsafe { X4(_mm512_mask_blend_epi64(m, other.0, a.0)) }
    }

    /// Per lane: self if bit `bit` of the lane's quadword pair in `words` (see [`Bits4`]) is set,
    /// else 1.
    #[cfg(test)]
    #[inline(always)]
    pub fn or_one(self, bits: Bits4, bit: u32) -> X4 {
        // SAFETY: AVX-512F: the mask of quadwords whose word has the bit set (both quadwords of a
        // lane hold the same word).
        unsafe {
            let m = _mm512_test_epi64_mask(bits.0, _mm512_set1_epi64(1i64 << bit));
            X4(_mm512_mask_blend_epi64(m, _mm512_set_epi64(0, 1, 0, 1, 0, 1, 0, 1), self.0))
        }
    }

    /// The product (Karatsuba: three carry-less products; the carry-less unit is the bottleneck).
    #[inline(always)]
    pub fn mul(self, o: X4) -> X4 {
        let (lo, m, hi) = kara(self.0, o.0);
        X4(reduce(lo, xor3(m, lo, hi), hi))
    }

    /// The square (tests and the `speed` benchmark).
    #[cfg(test)]
    #[inline(always)]
    pub fn square(self) -> X4 {
        let a = self.0;
        let k = poly();
        let (lo, hi) = (clmul::<0x00>(a, a), clmul::<0x11>(a, a));
        let t = xor(up64(hi), clmul::<0x01>(hi, k));
        X4(xor3(lo, up64(t), clmul::<0x01>(t, k)))
    }
}

/// Four 64-bit words, one per lane (in both quadwords of the lane), for per-lane bit selects
/// (tests and the `speed` benchmark).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) struct Bits4(__m512i);

#[cfg(test)]
impl Bits4 {
    #[inline(always)]
    pub fn new(w: [u64; 4]) -> Self {
        // SAFETY: AVX-512F; set_epi64 takes the highest quadword first.
        unsafe {
            let w = w.map(|x| x as i64);
            Bits4(_mm512_set_epi64(w[3], w[3], w[2], w[2], w[1], w[1], w[0], w[0]))
        }
    }
}

/// Karatsuba parts of a b per lane: (a_l b_l, (a_l + a_h)(b_l + b_h), a_h b_h); the middle
/// coefficient of the product is the sum of the three.
#[inline(always)]
fn kara(a: __m512i, b: __m512i) -> (__m512i, __m512i, __m512i) {
    (clmul::<0x00>(a, b), clmul::<0x00>(xor(a, swap64(a)), xor(b, swap64(b))), clmul::<0x11>(a, b))
}

/// Unreduced sums of products, four lanes: Σ lo + Σ (lo + m + hi) X^64 + Σ hi X^128 per lane,
/// the Karatsuba parts summed separately (the middle coefficient is formed at the reduction).
#[derive(Clone, Copy)]
pub(super) struct W4 {
    lo: __m512i,
    mid: __m512i,
    hi: __m512i,
}

impl W4 {
    #[inline(always)]
    pub fn zero() -> Self {
        let z = X4::zero().0;
        W4 { lo: z, mid: z, hi: z }
    }

    /// self += a b (per lane).
    #[inline(always)]
    pub fn madd(&mut self, a: X4, b: X4) {
        let (lo, m, hi) = kara(a.0, b.0);
        self.lo = xor(self.lo, lo);
        self.mid = xor(self.mid, m);
        self.hi = xor(self.hi, hi);
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn merge(&mut self, o: W4) {
        self.lo = xor(self.lo, o.lo);
        self.mid = xor(self.mid, o.mid);
        self.hi = xor(self.hi, o.hi);
    }

    #[inline(always)]
    pub fn reduce(self) -> X4 {
        X4(reduce(self.lo, xor3(self.mid, self.lo, self.hi), self.hi))
    }
}

// ---------------------------------------------------------------------------------------------
// Dense product-round folds for the M Router (mtable::router::cycle_sumcheck::fold_pair_msg and its fused first fold).
// ---------------------------------------------------------------------------------------------

/// Even and odd positions of two consecutive vectors of a table: (x0, x2, y0, y2), (x1, x3, y1, y3).
#[inline(always)]
fn deinterleave(a: X4, b: X4) -> (X4, X4) {
    // SAFETY: AVX-512F.
    unsafe { (X4(_mm512_shuffle_i64x2::<0x88>(a.0, b.0)), X4(_mm512_shuffle_i64x2::<0xdd>(a.0, b.0))) }
}

/// Store the four lanes of x at p .. p + 4, bypassing the caches (16-byte non-temporal stores:
/// tables start 16 bytes past a 64-byte boundary). The caller fences before the data is shared.
///
/// # Safety
/// `p` is 16-byte aligned and valid for four elements.
#[inline(always)]
unsafe fn stream4(x: X4, p: *mut K) {
    let p = p as *mut __m128i;
    _mm_stream_si128(p, _mm512_castsi512_si128(x.0));
    _mm_stream_si128(p.add(1), _mm512_extracti32x4_epi32::<1>(x.0));
    _mm_stream_si128(p.add(2), _mm512_extracti32x4_epi32::<2>(x.0));
    _mm_stream_si128(p.add(3), _mm512_extracti32x4_epi32::<3>(x.0));
}

/// Fold positions 0 .. 2 cnt of two tables a, b by r into positions 0 .. cnt of oa, ob, and
/// return (Σ_j a'(2j) b'(2j), Σ_j (a'(2j) + a'(2j+1))(b'(2j) + b'(2j+1))) over the cnt / 2 new
/// pairs (cnt even). Non-temporal stores with `nt` (the caller fences).
///
/// # Safety
/// oa, ob are 16-byte aligned and valid for cnt writes; a, b hold 2 cnt elements.
pub(crate) unsafe fn fold_pair_chunk(a: &[K], b: &[K], oa: *mut K, ob: *mut K, cnt: usize, r: K, nt: bool) -> (K, K) {
    debug_assert!(cnt % 2 == 0 && a.len() >= 2 * cnt && b.len() >= 2 * cnt);
    let s = X4::splat(r);
    let (mut q0, mut q2) = (W4::zero(), W4::zero());
    let full = cnt / 8 * 8;
    let fold8 = |t: &[K], i: usize| -> (X4, X4) {
        let p = t.as_ptr().add(2 * i) as *const u128;
        let (e1, o1) = deinterleave(X4::load(p), X4::load(p.add(4)));
        let (e2, o2) = deinterleave(X4::load(p.add(8)), X4::load(p.add(12)));
        (e1.add(s.mul(e1.add(o1))), e2.add(s.mul(e2.add(o2))))
    };
    for i in (0..full).step_by(8) {
        let (a1, a2) = fold8(a, i);
        let (b1, b2) = fold8(b, i);
        if nt {
            stream4(a1, oa.add(i));
            stream4(a2, oa.add(i + 4));
            stream4(b1, ob.add(i));
            stream4(b2, ob.add(i + 4));
        } else {
            a1.store(oa.add(i) as *mut u128);
            a2.store(oa.add(i + 4) as *mut u128);
            b1.store(ob.add(i) as *mut u128);
            b2.store(ob.add(i + 4) as *mut u128);
        }
        let (a0, a1) = deinterleave(a1, a2);
        let (b0, b1) = deinterleave(b1, b2);
        q0.madd(a0, b0);
        q2.madd(a0.add(a1), b0.add(b1));
    }
    let (mut x0, mut x2) = (q0.reduce().sum(), q2.reduce().sum());
    for j in (full..cnt).step_by(2) {
        let f = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
        let (a0, a1, b0, b1) = (f(a, j), f(a, j + 1), f(b, j), f(b, j + 1));
        oa.add(j).write(a0);
        oa.add(j + 1).write(a1);
        ob.add(j).write(b0);
        ob.add(j + 1).write(b1);
        x0 += a0 * b0;
        x2 += (a0 + a1) * (b0 + b1);
    }
    (x0, x2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{one, zero, TestRng};
    use jolt_algebra::Ring;

    /// fold_pair_chunk against the scalar fold and message, every count up to 40, both store kinds.
    #[test]
    fn fold_pair_chunk_matches_scalar() {
        let mut rng = TestRng(0xf01d);
        for cnt in (2..=40usize).step_by(2) {
            for nt in [false, true] {
                let (a, b) = (rng.ks(2 * cnt), rng.ks(2 * cnt));
                let r = rng.k();
                let (mut oa, mut ob) = (vec![zero(); cnt], vec![zero(); cnt]);
                // SAFETY: oa and ob hold cnt elements; Vec<K> is 16-byte aligned.
                let got = unsafe { fold_pair_chunk(&a, &b, oa.as_mut_ptr(), ob.as_mut_ptr(), cnt, r, nt) };
                unsafe { _mm_sfence() };
                let f = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
                let (wa, wb): (Vec<K>, Vec<K>) = (0..cnt).map(|i| (f(&a, i), f(&b, i))).unzip();
                assert_eq!((&oa, &ob), (&wa, &wb), "cnt={cnt}");
                let want = (0..cnt / 2).fold((zero(), zero()), |(x0, x2), j| (x0 + wa[2 * j] * wb[2 * j], x2 + (wa[2 * j] + wa[2 * j + 1]) * (wb[2 * j] + wb[2 * j + 1])));
                assert_eq!(got, want, "cnt={cnt} nt={nt}");
            }
        }
    }

    fn edge(rng: &mut TestRng) -> Vec<K> {
        let mut v = vec![zero(), one(), K::from_raw(u128::MAX), K::from_raw(1 << 127), K::from_raw(u64::MAX as u128), K::from_raw((u64::MAX as u128) << 64), K::from_raw(0x87)];
        v.extend((0..64).map(|_| rng.k()));
        v
    }

    #[test]
    fn lane_arithmetic_matches_k() {
        let mut rng = TestRng(0x4a86);
        let xs = edge(&mut rng);
        for w in xs.chunks_exact(4) {
            for v in xs.chunks_exact(4) {
                let (a, b) = ([w[0], w[1], w[2], w[3]], [v[0], v[1], v[2], v[3]]);
                let (xa, xb) = (X4::of(a), X4::of(b));
                assert_eq!(xa.get(), a);
                assert_eq!(xa.mul(xb).get(), std::array::from_fn(|i| a[i] * b[i]));
                assert_eq!(xa.square().get(), a.map(|x| x.square()));
                assert_eq!(alt::square_shift(xa).get(), a.map(|x| x.square()));
                for f in [alt::mul_school_clmul, alt::mul_school_shift, alt::mul_kara_clmul, alt::mul_kara_shift] {
                    assert_eq!(f(xa, xb).get(), std::array::from_fn(|i| a[i] * b[i]));
                }
                assert_eq!(xa.add(xb).get(), std::array::from_fn(|i| a[i] + b[i]));
                assert_eq!(xa.sum(), a[0] + a[1] + a[2] + a[3]);
                let mut acc = W4::zero();
                acc.madd(xa, xb);
                acc.madd(xb, xb);
                let mut acc2 = W4::zero();
                acc2.madd(xa, xa);
                acc.merge(acc2);
                assert_eq!(acc.reduce().get(), std::array::from_fn(|i| a[i] * b[i] + b[i] * b[i] + a[i] * a[i]));
                for m in 0..16u8 {
                    assert_eq!(X4::select(m, xa, xb).get(), std::array::from_fn(|i| if m >> i & 1 == 1 { a[i] } else { b[i] }));
                }
                let words = [rng.next_u64(), rng.next_u64(), 0, u64::MAX];
                for bit in [0u32, 1, 31, 63] {
                    let got = xa.or_one(Bits4::new(words), bit).get();
                    assert_eq!(got, std::array::from_fn(|i| if words[i] >> bit & 1 == 1 { a[i] } else { one() }));
                }
            }
        }
    }
}

#[cfg(test)]
mod speed {
    use super::*;
    use crate::protocol::TestRng;
    use std::time::Instant;

    /// Throughput of lane products, squarings and unreduced multiply-adds against `K` arithmetic
    /// (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn x4_throughput() {
        const N: usize = 1 << 22;
        let mut rng = TestRng(9);
        let mut v: [X4; 8] = std::array::from_fn(|_| X4::of([rng.k(), rng.k(), rng.k(), rng.k()]));
        let m = X4::of([rng.k(), rng.k(), rng.k(), rng.k()]);
        let t = Instant::now();
        for _ in 0..N / 32 {
            for x in v.iter_mut() {
                *x = x.mul(m);
            }
        }
        let mul = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let t = Instant::now();
        for _ in 0..N / 32 {
            for x in v.iter_mut() {
                *x = x.square();
            }
        }
        let sq = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let t = Instant::now();
        let mut acc: [W4; 4] = [W4::zero(); 4];
        for i in 0..N / 16 {
            for (j, a) in acc.iter_mut().enumerate() {
                a.madd(v[(i + j) & 7], m);
            }
        }
        let madd = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let mut alts = Vec::new();
        for (name, f) in [("school_clmul", alt::mul_school_clmul as fn(X4, X4) -> X4), ("school_shift", alt::mul_school_shift), ("kara_clmul", alt::mul_kara_clmul), ("kara_shift", alt::mul_kara_shift)] {
            let t = Instant::now();
            for _ in 0..N / 32 {
                for x in v.iter_mut() {
                    *x = f(*x, m);
                }
            }
            alts.push(format!("{name} {:.3}", t.elapsed().as_secs_f64() * 1e9 / N as f64));
        }
        for (name, f) in [("sq_clmul", X4::square as fn(X4) -> X4), ("sq_shift", alt::square_shift)] {
            let t = Instant::now();
            for _ in 0..N / 32 {
                for x in v.iter_mut() {
                    *x = f(*x);
                }
            }
            alts.push(format!("{name} {:.3}", t.elapsed().as_secs_f64() * 1e9 / N as f64));
        }
        // Two chains only (latency).
        for (name, f) in [("sq_clmul_lat2", X4::square as fn(X4) -> X4), ("sq_shift_lat2", alt::square_shift)] {
            let t = Instant::now();
            for _ in 0..N / 8 {
                for x in v[..2].iter_mut() {
                    *x = f(*x);
                }
            }
            alts.push(format!("{name} {:.3}", t.elapsed().as_secs_f64() * 1e9 / N as f64));
        }
        {
            // Alternating reductions across independent chains (balance the carry-less unit).
            let t = Instant::now();
            for _ in 0..N / 32 {
                for (i, x) in v.iter_mut().enumerate() {
                    *x = if i % 2 == 0 { x.mul(m) } else { alt::mul_kara_shift(*x, m) };
                }
            }
            alts.push(format!("mul_mixed {:.3}", t.elapsed().as_secs_f64() * 1e9 / N as f64));
            let t = Instant::now();
            for _ in 0..N / 32 {
                for (i, x) in v.iter_mut().enumerate() {
                    *x = if i % 2 == 0 { x.square() } else { alt::square_shift(*x) };
                }
            }
            alts.push(format!("sq_mixed {:.3}", t.elapsed().as_secs_f64() * 1e9 / N as f64));
        }
        println!("ns per element (8 chains): {}", alts.join(", "));
        // Leaf chains only (63 squarings + selects per row) for 4, 8 and 12 vectors per block.
        // SHIFT: 0 carry-less reductions, 1 shift reductions, 2 alternating per vector.
        fn leaves<const W: usize, const SHIFT: u8>(a: &[K], b: &[u64], out: &mut [[X4; W]; 64]) {
            for x in (0..a.len()).step_by(4 * W) {
                let mut p: [X4; W] = std::array::from_fn(|v| X4::of(std::array::from_fn(|i| a[x + 4 * v + i])));
                let bits: [Bits4; W] = std::array::from_fn(|v| Bits4::new(std::array::from_fn(|i| b[x + 4 * v + i])));
                for m in 0..64 {
                    for v in 0..W {
                        out[m][v] = p[v].or_one(bits[v], m as u32);
                        p[v] = if SHIFT == 1 || (SHIFT == 2 && v % 2 == 1) { alt::square_shift(p[v]) } else { p[v].square() };
                    }
                }
            }
        }
        {
            let a: Vec<K> = (0..3 << 12).map(|_| rng.k()).collect();
            let b: Vec<u64> = (0..3 << 12).map(|_| rng.next_u64()).collect();
            let mut res = Vec::new();
            macro_rules! run {
                ($w:literal, $sh:literal) => {{
                    let mut o = [[X4::zero(); $w]; 64];
                    let t = Instant::now();
                    for _ in 0..4 {
                        leaves::<$w, $sh>(&a, &b, &mut o);
                    }
                    res.push(format!("W={} shift={} {:.1}", $w, $sh, t.elapsed().as_secs_f64() * 1e9 / (4.0 * a.len() as f64)));
                    std::hint::black_box(&o);
                }};
            }
            run!(4, 0);
            run!(4, 1);
            run!(4, 2);
            run!(8, 0);
            run!(8, 1);
            run!(8, 2);
            run!(12, 2);
            println!("leaf chains ns per row: {}", res.join(", "));
        }
        let mut k: [K; 8] = std::array::from_fn(|_| rng.k());
        let km = rng.k();
        let t = Instant::now();
        for _ in 0..N / 8 {
            for x in k.iter_mut() {
                *x *= km;
            }
        }
        let kmul = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let t = Instant::now();
        for _ in 0..N / 8 {
            for x in k.iter_mut() {
                *x = jolt_algebra::Ring::square(x);
            }
        }
        let ksq = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let s = acc.iter().fold(X4::zero(), |a, w| a.add(w.reduce()));
        println!(
            "ns per element: X4 mul {mul:.3} square {sq:.3} madd {madd:.3} | K mul {kmul:.3} square {ksq:.3} ({:?} {:?} {:?})",
            v[0].lane(0),
            s.lane(1),
            k[0]
        );
    }
}
