// SPDX-License-Identifier: MIT OR Apache-2.0
//! Eight F_p lanes on AVX-512 IFMA (x86-64; compiled in with `avx512f` and `avx512ifma`).
//!
//! A lane holds an element of F_p (p = 2^128 − C, C = 0xFFFF_A7F7) in radix 2^52: three 64-bit
//! limbs v = l0 + l1·2^52 + l2·2^104 with l0, l1 < 2^52, l2 < 2^24 and v < p (canonical). Every
//! operation returns canonical lanes.
//!
//! Multiplication: 17 `vpmadd52{lo,hi}uq` form the five column sums of the 256-bit product (each
//! below 5·2^52); after carry normalization the product V = L + 2^128·H is folded twice through
//! 2^128 ≡ C (C·H < 2^160, then C·H' < 2^65 with H' < 2^33, 8 more IFMA), and one conditional
//! subtraction of p canonicalizes (the folded value is below 2^128 + 2^66 < 2p). Addition and
//! subtraction normalize carries and correct by p once.

use super::field::{fp_u, Fp, P};
use super::lanes::Arith;
use std::arch::x86_64::*;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

const M52: u64 = (1 << 52) - 1;
const M24: u64 = (1 << 24) - 1;
const C: u64 = 0u128.wrapping_sub(P) as u64;
const P0: u64 = (P as u64) & M52;
const P1: u64 = ((P >> 52) as u64) & M52;
const P2: u64 = (P >> 104) as u64;

/// Eight F_p lanes (canonical, radix 2^52).
#[derive(Clone, Copy)]
pub struct F8 {
    l: [__m512i; 3],
}

// SAFETY (whole module): it is compiled only when the target enables avx512f and avx512ifma, so
// every intrinsic below is available; the intrinsics touch registers only, except the explicit
// unaligned loads and stores of stack arrays of the right size.

#[inline(always)]
fn splat64(x: u64) -> __m512i {
    unsafe { _mm512_set1_epi64(x as i64) }
}

/// Carry normalization of three limbs: l0, l1 < 2^52 afterwards (l2 keeps the carry).
#[inline(always)]
fn norm3(l: [__m512i; 3]) -> [__m512i; 3] {
    unsafe {
        let m = splat64(M52);
        let c0 = _mm512_srli_epi64(l[0], 52);
        let l0 = _mm512_and_si512(l[0], m);
        let l1 = _mm512_add_epi64(l[1], c0);
        let c1 = _mm512_srli_epi64(l1, 52);
        [l0, _mm512_and_si512(l1, m), _mm512_add_epi64(l[2], c1)]
    }
}

/// Canonicalize a normalized value below 2^128 + 2^127: subtract p when v ≥ p, i.e. when
/// v + C ≥ 2^128 (bit 24 of the top limb of v + C).
#[inline(always)]
fn reduce_once(v: [__m512i; 3]) -> [__m512i; 3] {
    unsafe {
        let t = norm3([_mm512_add_epi64(v[0], splat64(C)), v[1], v[2]]);
        let ge = _mm512_test_epi64_mask(t[2], splat64(1 << 24));
        [
            _mm512_mask_blend_epi64(ge, v[0], t[0]),
            _mm512_mask_blend_epi64(ge, v[1], t[1]),
            _mm512_mask_blend_epi64(ge, v[2], _mm512_and_si512(t[2], splat64(M24))),
        ]
    }
}

impl F8 {
    /// Lanes from eight canonical elements.
    #[inline(always)]
    pub fn from_fps(v: &[Fp; 8]) -> Self {
        let mut w = [0u64; 16];
        for (i, x) in v.iter().enumerate() {
            let [lo, hi] = x.to_limbs();
            w[2 * i] = lo;
            w[2 * i + 1] = hi;
        }
        unsafe {
            let a = _mm512_loadu_si512(w.as_ptr() as *const _);
            let b = _mm512_loadu_si512(w.as_ptr().add(8) as *const _);
            let lo = _mm512_permutex2var_epi64(a, _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0), b);
            let hi = _mm512_permutex2var_epi64(a, _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1), b);
            Self::from_halves(lo, hi)
        }
    }

    /// Lanes from the low and high 64-bit halves of eight canonical elements.
    #[inline(always)]
    fn from_halves(lo: __m512i, hi: __m512i) -> Self {
        unsafe {
            let m = splat64(M52);
            let l0 = _mm512_and_si512(lo, m);
            let l1 = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(lo, 52), _mm512_slli_epi64(hi, 12)), m);
            let l2 = _mm512_srli_epi64(hi, 40);
            F8 { l: [l0, l1, l2] }
        }
    }

    /// The eight elements.
    #[inline(always)]
    pub fn to_fps(self) -> [Fp; 8] {
        let mut w = [0u64; 16];
        unsafe {
            let lo = _mm512_or_si512(self.l[0], _mm512_slli_epi64(self.l[1], 52));
            let hi = _mm512_or_si512(_mm512_srli_epi64(self.l[1], 12), _mm512_slli_epi64(self.l[2], 40));
            let a = _mm512_permutex2var_epi64(lo, _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0), hi);
            let b = _mm512_permutex2var_epi64(lo, _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4), hi);
            _mm512_storeu_si512(w.as_mut_ptr() as *mut _, a);
            _mm512_storeu_si512(w.as_mut_ptr().add(8) as *mut _, b);
        }
        std::array::from_fn(|i| fp_u(w[2 * i] as u128 | (w[2 * i + 1] as u128) << 64))
    }
}

impl Add for F8 {
    type Output = F8;
    #[inline(always)]
    fn add(self, o: F8) -> F8 {
        unsafe {
            let s = norm3([
                _mm512_add_epi64(self.l[0], o.l[0]),
                _mm512_add_epi64(self.l[1], o.l[1]),
                _mm512_add_epi64(self.l[2], o.l[2]),
            ]);
            F8 { l: reduce_once(s) }
        }
    }
}

impl Sub for F8 {
    type Output = F8;
    #[inline(always)]
    fn sub(self, o: F8) -> F8 {
        unsafe {
            // Signed limb differences, normalized with arithmetic shifts: the top limb carries the
            // sign of a − b (|a − b| < 2^128).
            let m = splat64(M52);
            let d0 = _mm512_sub_epi64(self.l[0], o.l[0]);
            let d1 = _mm512_sub_epi64(self.l[1], o.l[1]);
            let d2 = _mm512_sub_epi64(self.l[2], o.l[2]);
            let d1 = _mm512_add_epi64(d1, _mm512_srai_epi64(d0, 52));
            let d0 = _mm512_and_si512(d0, m);
            let d2 = _mm512_add_epi64(d2, _mm512_srai_epi64(d1, 52));
            let d1 = _mm512_and_si512(d1, m);
            // Negative: add p (the sum is in [0, p)).
            let neg = _mm512_cmplt_epi64_mask(d2, _mm512_setzero_si512());
            let e = norm3([
                _mm512_mask_add_epi64(d0, neg, d0, splat64(P0)),
                _mm512_mask_add_epi64(d1, neg, d1, splat64(P1)),
                _mm512_mask_add_epi64(d2, neg, d2, splat64(P2)),
            ]);
            F8 { l: [e[0], e[1], _mm512_and_si512(e[2], splat64(M24))] }
        }
    }
}

impl Neg for F8 {
    type Output = F8;
    #[inline(always)]
    fn neg(self) -> F8 {
        F8::zero() - self
    }
}

impl AddAssign for F8 {
    #[inline(always)]
    fn add_assign(&mut self, o: F8) {
        *self = *self + o;
    }
}

impl Mul for F8 {
    type Output = F8;
    #[inline(always)]
    fn mul(self, o: F8) -> F8 {
        unsafe {
            let [a0, a1, a2] = self.l;
            let [b0, b1, b2] = o.l;
            let z = _mm512_setzero_si512();
            // Column sums of the product in radix 2^52 (the top column hi(a2·b2) is 0: a2·b2 < 2^48).
            let p0 = _mm512_madd52lo_epu64(z, a0, b0);
            let p1 = _mm512_madd52hi_epu64(_mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, b1), a1, b0), a0, b0);
            let p2 = _mm512_madd52lo_epu64(
                _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(_mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, b1), a1, b0), a0, b2), a1, b1),
                a2,
                b0,
            );
            let p3 = _mm512_madd52lo_epu64(
                _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(_mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, b2), a1, b1), a2, b0), a1, b2),
                a2,
                b1,
            );
            let p4 = _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a1, b2), a2, b1), a2, b2);
            // Normalize: p0..p3 < 2^52, p4 holds bits 208.. (V < 2^256).
            let m = splat64(M52);
            let p1 = _mm512_add_epi64(p1, _mm512_srli_epi64(p0, 52));
            let p0 = _mm512_and_si512(p0, m);
            let p2 = _mm512_add_epi64(p2, _mm512_srli_epi64(p1, 52));
            let p1 = _mm512_and_si512(p1, m);
            let p3 = _mm512_add_epi64(p3, _mm512_srli_epi64(p2, 52));
            let p2 = _mm512_and_si512(p2, m);
            let p4 = _mm512_add_epi64(p4, _mm512_srli_epi64(p3, 52));
            let p3 = _mm512_and_si512(p3, m);
            // Fold 1: V = L + 2^128·H, H = bits 128.. in radix 2^52 (h0, h1 < 2^52, h2 < 2^24).
            let c = splat64(C);
            let h0 = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(p2, 24), _mm512_slli_epi64(p3, 28)), m);
            let h1 = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(p3, 24), _mm512_slli_epi64(p4, 28)), m);
            let h2 = _mm512_srli_epi64(p4, 24);
            let q0 = _mm512_madd52lo_epu64(p0, h0, c);
            let q1 = _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(p1, h0, c), h1, c);
            let q2 = _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(_mm512_and_si512(p2, splat64(M24)), h1, c), h2, c);
            let q3 = _mm512_madd52hi_epu64(z, h2, c);
            let q1 = _mm512_add_epi64(q1, _mm512_srli_epi64(q0, 52));
            let q0 = _mm512_and_si512(q0, m);
            let q2 = _mm512_add_epi64(q2, _mm512_srli_epi64(q1, 52));
            let q1 = _mm512_and_si512(q1, m);
            let q3 = _mm512_add_epi64(q3, _mm512_srli_epi64(q2, 52));
            let q2 = _mm512_and_si512(q2, m);
            // Fold 2: H' = bits 128.. of the folded value (< 2^33), C·H' < 2^65.
            let hh = _mm512_or_si512(_mm512_srli_epi64(q2, 24), _mm512_slli_epi64(q3, 28));
            let r0 = _mm512_madd52lo_epu64(q0, hh, c);
            let r1 = _mm512_madd52hi_epu64(q1, hh, c);
            let r = norm3([r0, r1, _mm512_and_si512(q2, splat64(M24))]);
            // Below 2^128 + 2^66 < 2p: one conditional subtraction.
            F8 { l: reduce_once(r) }
        }
    }
}

impl Arith for F8 {
    #[inline(always)]
    fn splat(v: Fp) -> Self {
        let [lo, hi] = v.to_limbs();
        F8 { l: [splat64(lo & M52), splat64(((lo >> 52) | (hi << 12)) & M52), splat64(hi >> 40)] }
    }
    #[inline(always)]
    fn mul_pow2(self, e: u32) -> Self {
        self * F8::splat(super::field::pow2(e))
    }
}

/// An unreduced sum of F8 lanes: limbs are added without carries (each canonical addend adds below
/// 2^52 per limb), so up to 2^11 addends fit; [`Acc8::lanes`] reduces each lane.
#[derive(Clone, Copy)]
pub struct Acc8 {
    l: [__m512i; 3],
}

impl Default for Acc8 {
    fn default() -> Self {
        unsafe { Acc8 { l: [_mm512_setzero_si512(); 3] } }
    }
}

impl Acc8 {
    /// Most addends before the limbs could overflow.
    pub const CAPACITY: usize = 1 << 11;

    #[inline(always)]
    pub fn add(&mut self, v: F8) {
        unsafe {
            for i in 0..3 {
                self.l[i] = _mm512_add_epi64(self.l[i], v.l[i]);
            }
        }
    }

    /// Each lane's sum mod p.
    pub fn lanes(&self) -> [Fp; 8] {
        let mut w = [[0u64; 8]; 3];
        unsafe {
            for (wi, &li) in w.iter_mut().zip(&self.l) {
                _mm512_storeu_si512(wi.as_mut_ptr() as *mut _, li);
            }
        }
        std::array::from_fn(|j| {
            // l0 + l1·2^52 + l2·2^104 with every limb below 2^63: three 64-bit limbs.
            let (l0, l1, l2) = (w[0][j] as u128, w[1][j] as u128, w[2][j] as u128);
            let low = l0 + (l1 << 52);
            let (sum, carry) = low.overflowing_add(l2 << 104);
            let top = (l1 >> 76) + (l2 >> 24) + carry as u128;
            Fp::solinas_reduce(&[sum as u64, (sum >> 64) as u64, top as u64])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::field::{fp, fp_u, one, zero};
    use super::super::lanes::PortableF8;
    use super::*;

    fn random_lanes(rng: &mut crate::protocol::TestRng, edge: bool) -> [Fp; 8] {
        let specials = [zero(), one(), fp_u(P - 1), fp_u(P - 2), fp(u64::MAX), fp_u(1 << 127), fp_u((1 << 104) - 1), fp_u(1 << 104)];
        std::array::from_fn(|i| if edge { specials[(i + rng.next_u64() as usize) % 8] } else { fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128) })
    }

    #[test]
    fn lanes_match_scalar_arithmetic() {
        let mut rng = crate::protocol::TestRng(0x1f3a);
        for it in 0..20000 {
            let (a, b) = (random_lanes(&mut rng, it % 4 == 0), random_lanes(&mut rng, it % 3 == 0));
            let (x, y) = (F8::from_fps(&a), F8::from_fps(&b));
            let (pa, pb) = (PortableF8(a), PortableF8(b));
            assert_eq!(x.to_fps(), a, "round trip");
            assert_eq!((x + y).to_fps(), (pa + pb).0, "add");
            assert_eq!((x - y).to_fps(), (pa - pb).0, "sub");
            assert_eq!((x * y).to_fps(), (pa * pb).0, "mul {a:?} {b:?}");
            assert_eq!((-x).to_fps(), (-pa).0, "neg");
            assert_eq!(x.mul_pow2(64).to_fps(), pa.mul_pow2(64).0, "mul_pow2");
            assert_eq!(F8::splat(a[3]).to_fps(), [a[3]; 8], "splat");
        }
    }

    #[test]
    fn accumulated_lanes_reduce_exactly() {
        let mut rng = crate::protocol::TestRng(0xacc8);
        let mut acc = Acc8::default();
        let mut sums = [zero(); 8];
        for it in 0..Acc8::CAPACITY {
            let a = random_lanes(&mut rng, it % 5 == 0);
            acc.add(F8::from_fps(&a));
            for (s, x) in sums.iter_mut().zip(a) {
                *s += x;
            }
        }
        assert_eq!(acc.lanes(), sums);
        // The largest canonical addend, CAPACITY times.
        let mut acc = Acc8::default();
        let top = F8::splat(fp_u(P - 1));
        for _ in 0..Acc8::CAPACITY {
            acc.add(top);
        }
        assert_eq!(acc.lanes(), [fp_u(P - 1) * fp(Acc8::CAPACITY as u64); 8]);
    }
}
