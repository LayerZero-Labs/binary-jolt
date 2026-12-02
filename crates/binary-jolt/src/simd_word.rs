//! [`WordAcc`]: unreduced sums of GF(2^128) elements times 64-bit words.
//!
//! A word `w` is the polynomial of degree below 64 whose coefficients are its bits (not the integer ring map, which
//! keeps only the parity). `a * w` takes two carry-less 64x64 products, `a.lo * w` and `a.hi * w`, against three or
//! four for a general product; sums of them stay unreduced until [`WordAcc::reduce`]. The result equals
//! `sum a_i * K::from_raw(w_i)` exactly.
//!
//! A build whose target features include PMULL (`aes`) or PCLMULQDQ keeps the sums in vector registers. Any other build
//! detects the instruction at run time, as jolt-algebra's portable backend does, and falls back to shift-and-XOR only
//! on a CPU without it.

use crate::protocol::K;

/// x^128 reduced modulo x^128 + x^7 + x^2 + x + 1.
const X128: u64 = 0x87;

/// Folds the unreduced product `low + mid * x^64` (degree below 191) into a field element.
#[inline]
fn reduce(low: u128, mid: u128) -> K {
    let high = (mid >> 64) as u64;
    // `high` has degree below 63, so `high * X128` has degree below 70 and needs no second fold.
    K::from_raw(low ^ (mid << 64) ^ imp::clmul(high, X128))
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
mod clmul {
    use super::{reduce, K};

    #[cfg(target_arch = "aarch64")]
    mod arch {
        use super::{reduce, K};
        use std::arch::aarch64::{
            uint64x2_t, vdupq_n_u64, veorq_u64, vgetq_lane_u64, vmull_p64, vreinterpretq_p128_u64, vreinterpretq_u64_p128,
        };

        #[inline]
        pub fn clmul(a: u64, b: u64) -> u128 {
            // SAFETY: the parent module's cfg guarantees `aes`, which enables PMULL.
            unsafe { vmull_p64(a, b) }
        }

        /// `low = sum a.lo * w`, `mid = sum a.hi * w`, kept in vector registers.
        #[derive(Clone, Copy)]
        pub struct WordAcc {
            low: uint64x2_t,
            mid: uint64x2_t,
        }

        impl Default for WordAcc {
            #[inline]
            fn default() -> Self {
                // SAFETY: NEON is baseline on AArch64.
                unsafe { Self { low: vdupq_n_u64(0), mid: vdupq_n_u64(0) } }
            }
        }

        impl WordAcc {
            /// Adds `a * w`.
            #[inline]
            pub fn fmadd_word(&mut self, a: K, w: u64) {
                // SAFETY: `aes` as in `clmul`; the reinterpretations keep lane order (low word in lane 0).
                unsafe {
                    let a = vreinterpretq_u64_p128(a.to_raw());
                    let low = vmull_p64(vgetq_lane_u64::<0>(a), w);
                    let mid = vmull_p64(vgetq_lane_u64::<1>(a), w);
                    self.low = veorq_u64(self.low, vreinterpretq_u64_p128(low));
                    self.mid = veorq_u64(self.mid, vreinterpretq_u64_p128(mid));
                }
            }

            #[inline]
            pub fn reduce(self) -> K {
                // SAFETY: as in `fmadd_word`.
                unsafe { reduce(vreinterpretq_p128_u64(self.low), vreinterpretq_p128_u64(self.mid)) }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod arch {
        use super::{reduce, K};
        use std::arch::x86_64::{__m128i, _mm_clmulepi64_si128, _mm_cvtsi64_si128, _mm_setzero_si128, _mm_xor_si128};

        #[inline]
        fn to_vec(x: u128) -> __m128i {
            // SAFETY: both types are 16 plain bytes; x86-64 is little-endian, so the low word is lane 0.
            unsafe { std::mem::transmute::<u128, __m128i>(x) }
        }

        #[inline]
        fn from_vec(x: __m128i) -> u128 {
            // SAFETY: as in `to_vec`.
            unsafe { std::mem::transmute::<__m128i, u128>(x) }
        }

        #[inline]
        pub fn clmul(a: u64, b: u64) -> u128 {
            // SAFETY: the parent module's cfg guarantees `pclmulqdq`; SSE2 is baseline on x86-64.
            unsafe { from_vec(_mm_clmulepi64_si128::<0x00>(_mm_cvtsi64_si128(a as i64), _mm_cvtsi64_si128(b as i64))) }
        }

        /// `low = sum a.lo * w`, `mid = sum a.hi * w`, kept in XMM registers.
        #[derive(Clone, Copy)]
        pub struct WordAcc {
            low: __m128i,
            mid: __m128i,
        }

        impl Default for WordAcc {
            #[inline]
            fn default() -> Self {
                // SAFETY: SSE2 is baseline on x86-64.
                unsafe { Self { low: _mm_setzero_si128(), mid: _mm_setzero_si128() } }
            }
        }

        impl WordAcc {
            /// Adds `a * w`.
            #[inline]
            pub fn fmadd_word(&mut self, a: K, w: u64) {
                // SAFETY: `pclmulqdq` as in `clmul`. Selector 0x00 multiplies the low words, 0x01 the high word of
                // `a` by the low word of `w`.
                unsafe {
                    let (a, w) = (to_vec(a.to_raw()), _mm_cvtsi64_si128(w as i64));
                    self.low = _mm_xor_si128(self.low, _mm_clmulepi64_si128::<0x00>(a, w));
                    self.mid = _mm_xor_si128(self.mid, _mm_clmulepi64_si128::<0x01>(a, w));
                }
            }

            #[inline]
            pub fn reduce(self) -> K {
                reduce(from_vec(self.low), from_vec(self.mid))
            }
        }
    }

    pub use arch::{clmul, WordAcc};
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
use clmul as imp;

#[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"))))]
mod portable {
    use super::{reduce, K};

    /// The 64x64 carry-less product, with the instruction chosen at run time (the detection is cached).
    #[inline]
    pub fn clmul(a: u64, b: u64) -> u128 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("pclmulqdq") {
            // SAFETY: the CPU reports PCLMULQDQ.
            return unsafe { pclmulqdq(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: the CPU reports AES, which includes PMULL.
            return unsafe { pmull(a, b) };
        }
        (0..64).filter(|i| (b >> i) & 1 == 1).fold(0, |acc, i| acc ^ (u128::from(a) << i))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "pclmulqdq")]
    unsafe fn pclmulqdq(a: u64, b: u64) -> u128 {
        use std::arch::x86_64::{_mm_clmulepi64_si128, _mm_cvtsi64_si128};
        // SAFETY: `__m128i` and `u128` are 16 plain bytes; x86-64 is little-endian, so the low word is lane 0.
        unsafe { std::mem::transmute(_mm_clmulepi64_si128::<0x00>(_mm_cvtsi64_si128(a as i64), _mm_cvtsi64_si128(b as i64))) }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "aes")]
    unsafe fn pmull(a: u64, b: u64) -> u128 {
        std::arch::aarch64::vmull_p64(a, b)
    }

    /// `low = sum a.lo * w`, `mid = sum a.hi * w`.
    #[derive(Clone, Copy, Default)]
    pub struct WordAcc {
        low: u128,
        mid: u128,
    }

    impl WordAcc {
        /// Adds `a * w`.
        #[inline]
        pub fn fmadd_word(&mut self, a: K, w: u64) {
            let a = a.to_raw();
            self.low ^= clmul(a as u64, w);
            self.mid ^= clmul((a >> 64) as u64, w);
        }

        #[inline]
        pub fn reduce(self) -> K {
            reduce(self.low, self.mid)
        }
    }
}

#[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"))))]
use portable as imp;

pub use imp::WordAcc;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::zero;

    fn sample(seed: u64) -> (K, u64) {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let a = (u128::from(next()) << 64) | u128::from(next());
        (K::from_raw(a), next())
    }

    #[test]
    fn word_sums_equal_field_products() {
        for n in [0, 1, 2, 7, 64, 300] {
            let mut acc = WordAcc::default();
            let mut want = zero();
            for i in 0..n {
                let (a, w) = sample(i);
                acc.fmadd_word(a, w);
                want += a * K::from_raw(u128::from(w));
            }
            assert_eq!(acc.reduce(), want);
        }
        let all = K::from_raw(u128::MAX);
        let mut acc = WordAcc::default();
        acc.fmadd_word(all, u64::MAX);
        assert_eq!(acc.reduce(), all * K::from_raw(u128::from(u64::MAX)));
    }

    #[test]
    fn x128_is_the_modulus_tail() {
        let x64 = K::from_raw(1 << 64);
        assert_eq!(x64 * x64, K::from_raw(u128::from(X128)));
    }
}
