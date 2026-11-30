//! GF(2^128) kernels for the prover's hot loops, kept in vector registers.
//!
//! `K` stores its 128 coefficient bits as a `u128`, so generic code moves every product between
//! the vector unit (carry-less multiplication) and integer registers (the XOR of `+`). These
//! kernels load table entries straight into NEON registers, keep sums there and, where a sum of
//! products is wanted, add the 255-bit products before one reduction. Results are the same field
//! elements as `K` arithmetic: products are exact and addition is XOR, so only the instruction
//! sequence differs. On x86-64 with PCLMULQDQ the same API lives in XMM registers
//! (`simd_x86.rs`), with four-lane ZMM kernels where AVX-512F and VPCLMULQDQ are available; other
//! targets use `K` arithmetic directly.
//!
//! The multiplier of a fold or a weighted sum is usually fixed for a whole pass ([`Mul`]), so its
//! lane swap is computed once.

use crate::protocol::K;

// PMULL is part of the AES extension, which AArch64 does not guarantee (Linux targets do not enable it by default):
// without the `aes` target feature the portable `K` arithmetic below is used, as jolt-algebra does.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod imp {
    use super::K;
    use std::arch::aarch64::*;

    /// One field element in a vector register (lane 0 the low 64 coefficients).
    #[derive(Clone, Copy)]
    pub struct V(uint64x2_t);

    impl V {
        #[inline(always)]
        pub fn zero() -> Self {
            // SAFETY: NEON is baseline on AArch64.
            unsafe { V(vdupq_n_u64(0)) }
        }

        #[inline(always)]
        pub fn of(x: K) -> Self {
            // SAFETY: NEON is baseline on AArch64; the reinterpretation keeps lane order (low word in lane 0).
            unsafe { V(vreinterpretq_u64_p128(x.to_raw())) }
        }

        #[inline(always)]
        pub fn get(self) -> K {
            // SAFETY: as in `of`.
            unsafe { K::from_raw(vreinterpretq_p128_u64(self.0)) }
        }

        /// The element at `p`.
        ///
        /// # Safety
        /// `p` points to 16 readable bytes.
        #[inline(always)]
        pub unsafe fn load(p: *const u128) -> Self {
            V(vld1q_u64(p as *const u64))
        }

        /// Store the element at `p`.
        ///
        /// # Safety
        /// `p` points to 16 writable bytes.
        #[inline(always)]
        pub unsafe fn store(self, p: *mut u128) {
            vst1q_u64(p as *mut u64, self.0)
        }

        #[inline(always)]
        pub fn add(self, o: V) -> V {
            // SAFETY: NEON is baseline on AArch64.
            unsafe { V(veorq_u64(self.0, o.0)) }
        }

        #[inline(always)]
        pub fn add3(self, a: V, b: V) -> V {
            // SAFETY: NEON is baseline on AArch64 (the compiler fuses the two XORs where it can).
            unsafe { V(veorq_u64(self.0, veorq_u64(a.0, b.0))) }
        }
    }

    /// 64 x 64 carry-less product of lane 0 of both operands.
    #[inline(always)]
    fn mul_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: the target has the AES extension (PMULL), required by jolt-algebra's F128 too.
        unsafe { vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b))) }
    }

    /// 64 x 64 carry-less product of lane 1 of both operands.
    #[inline(always)]
    fn mul_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: as in `mul_lo`.
        unsafe { vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b))) }
    }

    /// A fixed multiplier: the element and its lane swap.
    #[derive(Clone, Copy)]
    pub struct Mul {
        m: uint64x2_t,
        swapped: uint64x2_t,
    }

    impl Mul {
        #[inline(always)]
        pub fn new(m: K) -> Self {
            Self::of(V::of(m))
        }

        /// The multiplier held in a register.
        #[inline(always)]
        pub fn of(m: V) -> Self {
            // SAFETY: NEON is baseline on AArch64; a one-lane EXT of a register with itself swaps the lanes.
            Mul { m: m.0, swapped: unsafe { vextq_u64::<1>(m.0, m.0) } }
        }

        /// The unreduced product with x as (low, middle, high) 128-bit parts.
        #[inline(always)]
        fn product(&self, x: V) -> [uint64x2_t; 3] {
            // SAFETY: NEON is baseline on AArch64.
            let mid = unsafe { veorq_u64(mul_lo(x.0, self.swapped), mul_hi(x.0, self.swapped)) };
            [mul_lo(x.0, self.m), mid, mul_hi(x.0, self.m)]
        }

        /// m x.
        #[inline(always)]
        pub fn mul(&self, x: V) -> V {
            reduce(self.product(x))
        }
    }

    /// Reduce t0 + t1 x^64 + t2 x^128 modulo x^128 + x^7 + x^2 + x + 1 (as `F128`'s reduction:
    /// the high halves fold back through a product with 0x87, twice).
    #[inline(always)]
    fn reduce([t0, t1, t2]: [uint64x2_t; 3]) -> V {
        // SAFETY: NEON is baseline on AArch64; EXT with a zero register shifts a lane up.
        unsafe {
            let k = vdupq_n_u64(0x87);
            let z = vdupq_n_u64(0);
            let t1 = veorq_u64(veorq_u64(t1, vextq_u64::<1>(z, t2)), mul_hi(t2, k));
            V(veorq_u64(veorq_u64(t0, vextq_u64::<1>(z, t1)), mul_hi(t1, k)))
        }
    }

    /// a b.
    #[inline(always)]
    pub fn mul(a: V, b: V) -> V {
        Mul::new(b.get()).mul(a)
    }

    /// A sum of products, unreduced (`add` of 255-bit products, one reduction in `get`).
    #[derive(Clone, Copy)]
    pub struct Wide([uint64x2_t; 3]);

    impl Wide {
        #[inline(always)]
        pub fn zero() -> Self {
            // SAFETY: NEON is baseline on AArch64.
            unsafe { Wide([vdupq_n_u64(0); 3]) }
        }

        /// self += m x.
        #[inline(always)]
        pub fn madd(&mut self, m: &Mul, x: V) {
            let p = m.product(x);
            // SAFETY: NEON is baseline on AArch64.
            unsafe {
                for (a, b) in self.0.iter_mut().zip(p) {
                    *a = veorq_u64(*a, b);
                }
            }
        }

        /// self += a b.
        #[inline(always)]
        pub fn madd2(&mut self, a: V, b: V) {
            self.madd(&Mul::of(b), a);
        }

        #[inline(always)]
        pub fn merge(&mut self, o: Wide) {
            // SAFETY: NEON is baseline on AArch64.
            unsafe {
                for (a, b) in self.0.iter_mut().zip(o.0) {
                    *a = veorq_u64(*a, b);
                }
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
}

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[path = "simd_x86.rs"]
mod imp;

#[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"))))]
mod imp {
    use super::K;

    #[derive(Clone, Copy)]
    pub struct V(K);

    impl V {
        #[inline(always)]
        pub fn zero() -> Self {
            V(K::from_raw(0))
        }
        #[inline(always)]
        pub fn of(x: K) -> Self {
            V(x)
        }
        #[inline(always)]
        pub fn get(self) -> K {
            self.0
        }
        /// # Safety
        /// `p` points to 16 readable bytes.
        #[inline(always)]
        pub unsafe fn load(p: *const u128) -> Self {
            V(K::from_raw(p.read()))
        }
        /// # Safety
        /// `p` points to 16 writable bytes.
        #[inline(always)]
        pub unsafe fn store(self, p: *mut u128) {
            p.write(self.0.to_raw())
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            V(self.0 + o.0)
        }
        #[inline(always)]
        pub fn add3(self, a: V, b: V) -> V {
            V(self.0 + a.0 + b.0)
        }
    }

    #[derive(Clone, Copy)]
    pub struct Mul(K);

    impl Mul {
        #[inline(always)]
        pub fn new(m: K) -> Self {
            Mul(m)
        }
        #[inline(always)]
        pub fn of(m: V) -> Self {
            Mul(m.0)
        }
        #[inline(always)]
        pub fn mul(&self, x: V) -> V {
            V(self.0 * x.0)
        }
    }

    #[inline(always)]
    pub fn mul(a: V, b: V) -> V {
        V(a.0 * b.0)
    }

    #[derive(Clone, Copy)]
    pub struct Wide(K);

    impl Wide {
        #[inline(always)]
        pub fn zero() -> Self {
            Wide(K::from_raw(0))
        }
        #[inline(always)]
        pub fn madd(&mut self, m: &Mul, x: V) {
            self.0 += m.0 * x.0;
        }
        #[inline(always)]
        pub fn madd2(&mut self, a: V, b: V) {
            self.0 += a.0 * b.0;
        }
        #[inline(always)]
        pub fn merge(&mut self, o: Wide) {
            self.0 += o.0;
        }
        #[inline(always)]
        pub fn get(self) -> K {
            self.0
        }
        #[inline(always)]
        pub fn reduced(self) -> V {
            V(self.0)
        }
    }
}

pub use imp::{mul, Mul, Wide, V};
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub use imp::{
    stream_fence,
    x4::{mul4, Mul4, Wide4, V4},
};

impl V {
    /// s[i] in a register.
    #[inline(always)]
    pub fn at(s: &[K], i: usize) -> V {
        assert!(i < s.len());
        // SAFETY: i is in bounds, and K is a 16-byte u128 wrapper.
        unsafe { V::load(s.as_ptr().add(i) as *const u128) }
    }

    /// s[i] of a raw table in a register.
    #[inline(always)]
    pub fn at_raw(s: &[u128], i: usize) -> V {
        assert!(i < s.len());
        // SAFETY: i is in bounds.
        unsafe { V::load(s.as_ptr().add(i)) }
    }

    /// Store into s[i].
    #[inline(always)]
    pub fn put(self, s: &mut [K], i: usize) {
        assert!(i < s.len());
        // SAFETY: i is in bounds, and K is a 16-byte u128 wrapper.
        unsafe { self.store(s.as_mut_ptr().add(i) as *mut u128) }
    }

    /// Store into s[i] of a raw table.
    #[inline(always)]
    pub fn put_raw(self, s: &mut [u128], i: usize) {
        assert!(i < s.len());
        // SAFETY: i is in bounds.
        unsafe { self.store(s.as_mut_ptr().add(i)) }
    }

    /// Initialize `slot`; with `nt` by a non-temporal store where the target has them (x86-64
    /// with AVX-512 here; the writer calls [`stream_fence`] before handing the table over).
    #[inline(always)]
    pub fn write_to(self, slot: &mut std::mem::MaybeUninit<K>, nt: bool) {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            // SAFETY: the slot is 16 writable, 16-byte aligned bytes (K is a u128 wrapper).
            unsafe {
                if nt {
                    self.stream(slot.as_mut_ptr() as *mut u128)
                } else {
                    self.store(slot.as_mut_ptr() as *mut u128)
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        {
            let _ = nt;
            slot.write(self.get());
        }
    }
}

/// Order this thread's earlier non-temporal stores (`V::write_to`) before its later stores; a
/// no-op on targets without them.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline(always)]
pub fn stream_fence() {}

/// out[c] += sum_k w[k] vals[k * stride + c] for c < C: the C sums stay unreduced in registers
/// over the whole run of weights (one reduction each).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline(always)]
pub fn weigh<const C: usize>(w: &[K], vals: &[K], stride: usize, out: &mut [K]) {
    assert!(C <= stride && out.len() >= C && (w.is_empty() || (w.len() - 1) * stride + C <= vals.len()));
    let mut acc = [Wide::zero(); C];
    for (k, &wk) in w.iter().enumerate() {
        let m = Mul::new(wk);
        for (c, a) in acc.iter_mut().enumerate() {
            // SAFETY: k * stride + c < vals.len() (asserted for the largest k and c).
            a.madd(&m, unsafe { V::load(vals.as_ptr().add(k * stride + c) as *const u128) });
        }
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o += a.get();
    }
}

/// `weigh` on four weights per ZMM product: C a multiple of 4 multiplies four values of a weight at
/// once, C = 2 the two values of two weights, other C gather the values of four weights.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline(always)]
pub fn weigh<const C: usize>(w: &[K], vals: &[K], stride: usize, out: &mut [K]) {
    assert!(C <= stride && out.len() >= C && (w.is_empty() || (w.len() - 1) * stride + C <= vals.len()));
    let mut acc = [Wide::zero(); C];
    let n4 = w.len() & !3;
    let (wp, vp) = (w.as_ptr() as *const u128, vals.as_ptr() as *const u128);
    // SAFETY (all loads below): k + 3 < w.len() and (k + 3) stride + c < vals.len() for the
    // weights k of a group of four (asserted for the largest k and c).
    if C % 4 == 0 {
        // Each weight times C / 4 contiguous groups of four values.
        let mut a4 = [Wide4::zero(); C];
        for k in 0..w.len() {
            let m = unsafe { Mul4::splat(&Mul::of(V::load(wp.add(k)))) };
            for (q, a) in a4.iter_mut().take(C / 4).enumerate() {
                unsafe { a.madd(&m, V4::load(vp.add(k * stride + 4 * q))) };
            }
        }
        for (q, a) in a4.into_iter().take(C / 4).enumerate() {
            for (o, x) in out[4 * q..4 * q + 4].iter_mut().zip(a4_lanes(a)) {
                *o += x;
            }
        }
        return;
    } else if C == 2 {
        let mut a4 = Wide4::zero();
        for k in (0..n4).step_by(4) {
            let wk = unsafe { V4::load(wp.add(k)) };
            let (x0, x1) = unsafe { (V4::load2(vp.add(k * stride), vp.add((k + 1) * stride)), V4::load2(vp.add((k + 2) * stride), vp.add((k + 3) * stride))) };
            a4.madd(&Mul4::of(wk.dup_lo()), x0);
            a4.madd(&Mul4::of(wk.dup_hi()), x1);
        }
        let [a0, a1] = a4.sum_pairs();
        acc[0].merge(a0);
        acc[1].merge(a1);
    } else {
        let mut a4 = [Wide4::zero(); C];
        for k in (0..n4).step_by(4) {
            let m = Mul4::of(unsafe { V4::load(wp.add(k)) });
            for (c, a) in a4.iter_mut().enumerate() {
                a.madd(&m, unsafe { V4::gather(vp.add(k * stride + c), stride) });
            }
        }
        for (a, a4) in acc.iter_mut().zip(a4) {
            a.merge(a4.sum());
        }
    }
    for k in n4..w.len() {
        let m = Mul::new(w[k]);
        for (c, a) in acc.iter_mut().enumerate() {
            // SAFETY: k * stride + c < vals.len() (asserted for the largest k and c).
            a.madd(&m, unsafe { V::load(vp.add(k * stride + c)) });
        }
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o += a.get();
    }
}

/// The four lanes of a reduced `Wide4`.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline(always)]
fn a4_lanes(a: Wide4) -> [K; 4] {
    a.reduced().lanes().map(V::get)
}

impl Mul {
    /// x0 + m (x0 + x1): the bound value of a pair at m.
    #[inline(always)]
    pub fn fold(&self, x0: V, x1: V) -> V {
        x0.add(self.mul(x0.add(x1)))
    }

    /// The pair (s[i], s[i + 1]) bound at m.
    #[inline(always)]
    pub fn fold_at(&self, s: &[K], i: usize) -> V {
        self.fold(V::at(s, i), V::at(s, i + 1))
    }
}

/// dst[p] = src[2p] + r (src[2p] + src[2p + 1]) over raw tables (`dst.len()` outputs).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
pub fn fold_pairs(src: &[u128], dst: &mut [u128], r: K) {
    assert!(src.len() >= 2 * dst.len());
    let m = Mul::new(r);
    for (p, o) in dst.iter_mut().enumerate() {
        // SAFETY: 2p + 1 < src.len() (asserted), and `o` is a valid element of dst.
        unsafe {
            let x0 = V::load(src.as_ptr().add(2 * p));
            let x1 = V::load(src.as_ptr().add(2 * p + 1));
            x0.add(m.mul(x0.add(x1))).store(o);
        }
    }
}

/// `fold_pairs` four outputs per ZMM product.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub fn fold_pairs(src: &[u128], dst: &mut [u128], r: K) {
    assert!(src.len() >= 2 * dst.len());
    let m = Mul::new(r);
    let m4 = Mul4::splat(&m);
    let n4 = dst.len() & !3;
    let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
    for p in (0..n4).step_by(4) {
        // SAFETY: 2p + 7 < 2 dst.len() <= src.len(), and p + 3 < dst.len().
        unsafe {
            let (a, b) = (V4::load(s.add(2 * p)), V4::load(s.add(2 * p + 4)));
            m4.fold(V4::evens(a, b), V4::odds(a, b)).store(d.add(p));
        }
    }
    for p in n4..dst.len() {
        // SAFETY: 2p + 1 < src.len() and p < dst.len().
        unsafe { m.fold(V::load(s.add(2 * p)), V::load(s.add(2 * p + 1))).store(d.add(p)) };
    }
}

/// dst[p] = src[2p] + r (src[2p] + src[2p + 1]) for p < n, four outputs per ZMM product, with
/// non-temporal stores (fenced) when `nt`.
///
/// # Safety
/// src .. src + 2n is readable, dst .. dst + n writable (16-byte aligned when `nt`), and they do
/// not overlap, or dst == src (in place: outputs go up behind the inputs, each group of four
/// outputs written after the eight inputs that cover it are read).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub unsafe fn fold_pairs_raw(src: *const u128, dst: *mut u128, n: usize, r: K, nt: bool) {
    let m = Mul::new(r);
    let m4 = Mul4::splat(&m);
    let n4 = n & !3;
    for p in (0..n4).step_by(4) {
        let (a, b) = (V4::load(src.add(2 * p)), V4::load(src.add(2 * p + 4)));
        let y = m4.fold(V4::evens(a, b), V4::odds(a, b));
        if nt {
            y.stream(dst.add(p))
        } else {
            y.store(dst.add(p))
        }
    }
    for p in n4..n {
        let y = m.fold(V::load(src.add(2 * p)), V::load(src.add(2 * p + 1)));
        if nt {
            y.stream(dst.add(p))
        } else {
            y.store(dst.add(p))
        }
    }
    if nt {
        stream_fence();
    }
}

/// sum_k w[k] x[k * stride] (k < w.len()), one reduction.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
pub fn dot_strided(w: &[K], x: &[K], stride: usize) -> K {
    assert!(w.is_empty() || (w.len() - 1) * stride < x.len());
    let mut acc = Wide::zero();
    for (k, &wk) in w.iter().enumerate() {
        // SAFETY: k * stride < x.len() (asserted for the largest k).
        let xk = unsafe { V::load(x.as_ptr().add(k * stride) as *const u128) };
        acc.madd2(xk, V::of(wk));
    }
    acc.get()
}

/// Copy `len` elements from src to dst: whole 64-byte lines of dst with non-temporal stores, the
/// partial lines at either end with plain ones (so interleaved runs into several tables never
/// leave partly written non-temporal lines). The caller fences ([`stream_fence`]) before handing
/// dst over.
///
/// # Safety
/// src .. src + len is readable, dst .. dst + len writable (16-byte aligned), not overlapping.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub unsafe fn stream_copy(dst: *mut u128, src: *const u128, len: usize) {
    let mut i = 0;
    while i < len && (dst.add(i) as usize) & 63 != 0 {
        V::load(src.add(i)).store(dst.add(i));
        i += 1;
    }
    while i + 4 <= len {
        V4::load(src.add(i)).stream_line(dst.add(i));
        i += 4;
    }
    while i < len {
        V::load(src.add(i)).store(dst.add(i));
        i += 1;
    }
}

/// `dot_strided` on four weights per ZMM product.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub fn dot_strided(w: &[K], x: &[K], stride: usize) -> K {
    assert!(w.is_empty() || (w.len() - 1) * stride < x.len());
    let n4 = w.len() & !3;
    let (wp, xp) = (w.as_ptr() as *const u128, x.as_ptr() as *const u128);
    let mut a4 = Wide4::zero();
    for k in (0..n4).step_by(4) {
        // SAFETY: k + 3 < w.len() and (k + 3) stride < x.len() (asserted for the largest k).
        unsafe { a4.madd(&Mul4::of(V4::load(wp.add(k))), V4::gather(xp.add(k * stride), stride)) };
    }
    let mut acc = a4.sum();
    for k in n4..w.len() {
        // SAFETY: k * stride < x.len() (asserted for the largest k).
        acc.madd2(unsafe { V::load(xp.add(k * stride)) }, V::of(w[k]));
    }
    acc.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    #[test]
    fn kernels_match_field_arithmetic() {
        let mut rng = TestRng(0x51d);
        let edge = [K::from_raw(0), K::from_raw(1), K::from_raw(u128::MAX), K::from_raw(1 << 127), K::from_raw(0x87)];
        let mut xs: Vec<K> = rng.ks(200);
        xs.extend_from_slice(&edge);
        for (i, &a) in xs.iter().enumerate() {
            let b = xs[(7 * i + 3) % xs.len()];
            assert_eq!(mul(V::of(a), V::of(b)).get(), a * b);
            assert_eq!(Mul::new(b).mul(V::of(a)).get(), a * b);
            assert_eq!(V::of(a).add(V::of(b)).get(), a + b);
        }
        // Long unreduced sums against reduced ones.
        let mut w = Wide::zero();
        let mut want = K::from_raw(0);
        for (i, &a) in xs.iter().enumerate() {
            let b = xs[(11 * i + 5) % xs.len()];
            if i % 2 == 0 {
                w.madd2(V::of(a), V::of(b));
            } else {
                w.madd(&Mul::new(b), V::of(a));
            }
            want += a * b;
        }
        let mut w2 = Wide::zero();
        w2.madd2(V::of(xs[0]), V::of(xs[1]));
        w.merge(w2);
        want += xs[0] * xs[1];
        assert_eq!(w.get(), want);
    }

    /// The four-lane kernels and the batched `weigh`, `fold_pairs` and `dot_strided` against `K`
    /// arithmetic, on lengths with and without a tail of fewer than four.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    #[test]
    fn four_lane_kernels_match_field_arithmetic() {
        let mut rng = TestRng(0x51f);
        let edge = [K::from_raw(0), K::from_raw(1), K::from_raw(u128::MAX), K::from_raw(1 << 127), K::from_raw(0x87), K::from_raw(u64::MAX as u128)];
        let mut xs: Vec<K> = rng.ks(64);
        xs.extend_from_slice(&edge);
        let raw: Vec<u128> = xs.iter().map(|x| x.to_raw()).collect();
        let at = |i: usize| xs[i % xs.len()];
        for i in 0..xs.len() {
            let (a, b) = (unsafe { V4::gather(raw.as_ptr().add(i % 8), 9) }, V4::of_fn(|l| at(7 * i + 3 * l + 1)));
            let want: [K; 4] = std::array::from_fn(|l| at(i % 8 + 9 * l) * at(7 * i + 3 * l + 1));
            assert_eq!(mul4(a, b).lanes().map(V::get), want);
            assert_eq!(Mul4::of(b).mul(a).lanes().map(V::get), want);
            let m = Mul::new(at(5 * i));
            let want: [K; 4] = std::array::from_fn(|l| at(i % 8 + 9 * l) * at(5 * i));
            assert_eq!(Mul4::splat(&m).mul(a).lanes().map(V::get), want);
        }
        // Long unreduced sums, lane sums and pair sums.
        let mut w4 = Wide4::zero();
        let mut want = [K::from_raw(0); 4];
        for i in 0..xs.len() {
            let (a, b) = (V4::of_fn(|l| at(i + l)), V4::of_fn(|l| at(3 * i + 2 * l + 1)));
            if i % 2 == 0 {
                w4.madd2(a, b);
            } else {
                w4.madd(&Mul4::of(b), a);
            }
            for (l, x) in want.iter_mut().enumerate() {
                *x += at(i + l) * at(3 * i + 2 * l + 1);
            }
        }
        assert_eq!(w4.reduced().lanes().map(V::get), want);
        assert_eq!(w4.sum().get(), want.iter().fold(K::from_raw(0), |a, &b| a + b));
        let [p0, p1] = w4.sum_pairs();
        assert_eq!((p0.get(), p1.get()), (want[0] + want[2], want[1] + want[3]));
        // Lane moves.
        let (a, b) = (V4::of_fn(|l| at(l)), V4::of_fn(|l| at(4 + l)));
        assert_eq!(V4::evens(a, b).lanes().map(V::get), [at(0), at(2), at(4), at(6)]);
        assert_eq!(V4::odds(a, b).lanes().map(V::get), [at(1), at(3), at(5), at(7)]);
        assert_eq!(a.dup_lo().lanes().map(V::get), [at(0), at(0), at(1), at(1)]);
        assert_eq!(a.dup_hi().lanes().map(V::get), [at(2), at(2), at(3), at(3)]);
        assert_eq!(unsafe { V4::load2(raw.as_ptr().add(3), raw.as_ptr().add(10)) }.lanes().map(V::get), [at(3), at(4), at(10), at(11)]);
        assert_eq!(a.sum().get(), at(0) + at(1) + at(2) + at(3));
        assert_eq!(V4::splat(V::of(at(9))).lanes().map(V::get), [at(9); 4]);
        assert_eq!(V4::from_lanes([5, 6, 7, 8].map(|i| V::of(at(i)))).lanes().map(V::get), [at(5), at(6), at(7), at(8)]);
        let mut out = [0u128; 4];
        unsafe { a.store(out.as_mut_ptr()) };
        assert_eq!(out, [0, 1, 2, 3].map(|l| at(l).to_raw()));
        // Batched kernels against the naive sums, with tails.
        for len in [0usize, 1, 3, 4, 5, 8, 13, 31] {
            let src: Vec<u128> = rng.ks(2 * len + 1).iter().map(|x| x.to_raw()).collect();
            let r = rng.k();
            let mut dst = vec![0u128; len];
            fold_pairs(&src, &mut dst, r);
            for p in 0..len {
                let (x0, x1) = (K::from_raw(src[2 * p]), K::from_raw(src[2 * p + 1]));
                assert_eq!(K::from_raw(dst[p]), x0 + r * (x0 + x1));
            }
            let w = rng.ks(len);
            for stride in [1usize, 4, 5, 7, 8, 9] {
                let x = rng.ks(len * stride + 8);
                let want = |c: usize| w.iter().enumerate().fold(K::from_raw(0), |a, (k, &wk)| a + wk * x[k * stride + c]);
                assert_eq!(dot_strided(&w, &x, stride), want(0));
                let init = rng.ks(8);
                if stride >= 8 {
                    for c_count in [6usize, 8] {
                        let mut out = init.clone();
                        if c_count == 6 {
                            weigh::<6>(&w, &x, stride, &mut out);
                        } else {
                            weigh::<8>(&w, &x, stride, &mut out);
                        }
                        assert_eq!(out[..c_count], (0..c_count).map(|c| init[c] + want(c)).collect::<Vec<_>>()[..], "weigh<{c_count}> len {len} stride {stride}");
                    }
                }
                if stride >= 4 {
                    let mut out = init.clone();
                    weigh::<4>(&w, &x, stride, &mut out);
                    assert_eq!(out[..4], (0..4).map(|c| init[c] + want(c)).collect::<Vec<_>>()[..], "weigh<4> len {len} stride {stride}");
                    let mut out = init.clone();
                    weigh::<3>(&w, &x, stride, &mut out);
                    assert_eq!(out[..3], (0..3).map(|c| init[c] + want(c)).collect::<Vec<_>>()[..], "weigh<3> len {len} stride {stride}");
                }
                if stride >= 2 {
                    let mut out = init.clone();
                    weigh::<2>(&w, &x, stride, &mut out);
                    assert_eq!(out[..2], [init[0] + want(0), init[1] + want(1)], "weigh<2> len {len} stride {stride}");
                }
                let mut out = init.clone();
                weigh::<1>(&w, &x, stride, &mut out);
                assert_eq!(out[0], init[0] + want(0), "weigh<1> len {len} stride {stride}");
            }
        }
    }

    #[test]
    fn fold_and_dot_match_naive() {
        let mut rng = TestRng(0x51e);
        let src: Vec<u128> = rng.ks(64).iter().map(|x| x.to_raw()).collect();
        let r = rng.k();
        let mut dst = vec![0u128; 32];
        fold_pairs(&src, &mut dst, r);
        for p in 0..32 {
            let (x0, x1) = (K::from_raw(src[2 * p]), K::from_raw(src[2 * p + 1]));
            assert_eq!(K::from_raw(dst[p]), x0 + r * (x0 + x1));
        }
        let x = rng.ks(40);
        let w = rng.ks(13);
        let want = w.iter().enumerate().fold(K::from_raw(0), |a, (k, &wk)| a + wk * x[3 * k]);
        assert_eq!(dot_strided(&w, &x, 3), want);
        let init = rng.ks(2);
        let mut out = init.clone();
        weigh::<2>(&w, &x, 3, &mut out);
        for c in 0..2 {
            let want = w.iter().enumerate().fold(init[c], |a, (k, &wk)| a + wk * x[3 * k + c]);
            assert_eq!(out[c], want);
        }
    }
}
