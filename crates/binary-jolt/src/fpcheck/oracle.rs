// SPDX-License-Identifier: MIT OR Apache-2.0
//! Test oracles, independent of the F_p code paths:
//! - [`riscv_ref`]: the RV64M result of every op at word width n (n = 64 is RISC-V; small even n
//!   are the same rules on narrow words, for exhaustive checks), from the ISA manual's rules;
//! - [`residuals_b`] / [`residuals_a`]: every constraint of design B / A evaluated over Z, from the
//!   row's words, at word width n;
//! - [`I256`]: just enough signed 256-bit arithmetic for the 64-bit residuals.

use super::design_b::{op, Row, FLAG_OV, FLAG_Z};
use super::field::{fp_i, fp_u, pow2, Fp};
use std::ops::{Add, Mul, Neg, Sub};

/// Two's-complement 256-bit integer: value = hi·2^128 + lo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct I256 {
    lo: u128,
    hi: i128,
}

impl I256 {
    pub fn from_i128(v: i128) -> Self {
        I256 { lo: v as u128, hi: if v < 0 { -1 } else { 0 } }
    }
    pub fn from_u128(v: u128) -> Self {
        I256 { lo: v, hi: 0 }
    }
    pub fn is_zero(&self) -> bool {
        self.lo == 0 && self.hi == 0
    }
    fn is_neg(&self) -> bool {
        self.hi < 0
    }
    /// |self| as (lo, hi) unsigned halves.
    fn magnitude(&self) -> (u128, u128) {
        let v = if self.is_neg() { -*self } else { *self };
        (v.lo, v.hi as u128)
    }
    /// The residue mod p.
    pub fn to_fp(self) -> Fp {
        fp_u(self.lo) + fp_i(self.hi) * pow2(128)
    }
    pub fn to_i128(self) -> Option<i128> {
        let fits = (self.hi == 0 && (self.lo as i128) >= 0) || (self.hi == -1 && (self.lo as i128) < 0);
        fits.then_some(self.lo as i128)
    }
}

impl PartialOrd for I256 {
    fn partial_cmp(&self, o: &I256) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for I256 {
    fn cmp(&self, o: &I256) -> std::cmp::Ordering {
        (self.hi, self.lo).cmp(&(o.hi, o.lo))
    }
}

fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let m = u64::MAX as u128;
    let (a0, a1, b0, b1) = (a & m, a >> 64, b & m, b >> 64);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & m) + (p10 & m);
    ((mid << 64) | (p00 & m), p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64))
}

impl Add for I256 {
    type Output = I256;
    fn add(self, o: I256) -> I256 {
        let (lo, c) = self.lo.overflowing_add(o.lo);
        I256 { lo, hi: self.hi.wrapping_add(o.hi).wrapping_add(c as i128) }
    }
}
impl Neg for I256 {
    type Output = I256;
    fn neg(self) -> I256 {
        I256 { lo: !self.lo, hi: !self.hi } + I256::from_i128(1)
    }
}
impl Sub for I256 {
    type Output = I256;
    fn sub(self, o: I256) -> I256 {
        self + (-o)
    }
}
impl Mul for I256 {
    type Output = I256;
    /// Truncated to 256 bits (exact while |result| < 2^255).
    fn mul(self, o: I256) -> I256 {
        let neg = self.is_neg() != o.is_neg();
        let ((al, ah), (bl, bh)) = (self.magnitude(), o.magnitude());
        let (lo, carry) = mul_u128_wide(al, bl);
        let hi = carry.wrapping_add(al.wrapping_mul(bh)).wrapping_add(ah.wrapping_mul(bl));
        let v = I256 { lo, hi: hi as i128 };
        if neg {
            -v
        } else {
            v
        }
    }
}

/// The integer type of the oracle: i128 for narrow words, I256 at 64 bits.
pub trait OInt: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + PartialEq {
    fn int(v: i128) -> Self;
}
impl OInt for i128 {
    fn int(v: i128) -> Self {
        v
    }
}
impl OInt for I256 {
    fn int(v: i128) -> Self {
        I256::from_i128(v)
    }
}

/// Signed reading of the low n bits of a word.
fn sx(v: u64, n: u32) -> i128 {
    let v = (v & mask(n)) as i128;
    if v >> (n - 1) & 1 == 1 {
        v - (1i128 << n)
    } else {
        v
    }
}

fn mask(n: u32) -> u64 {
    if n == 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

/// The result written to rd by op `o` on n-bit operands (x, y) (RV64M rules with 64 → n, 32 → n/2):
/// MULH* return the high half of the 2n-bit signed / signed-unsigned / unsigned product; division
/// rounds toward zero; x/0 gives all ones and x%0 gives x; the signed overflow −2^(n−1)/−1 gives
/// −2^(n−1) with remainder 0; W forms work on the low halves and sign-extend their n/2-bit result.
pub fn riscv_ref(o: u32, n: u32, x: u64, y: u64) -> u64 {
    let h = n / 2;
    let full = mask(n);
    let wrap = |v: i128| (v as u128 as u64) & full;
    let sext_h = |v: u64| wrap(sx(v & mask(h), h));
    let div = |xs: i128, ys: i128, min: i128| -> (i128, i128) {
        if ys == 0 {
            (-1, xs)
        } else if xs == min && ys == -1 {
            (min, 0)
        } else {
            // Truncating division: |q| = ⌊|x|/|y|⌋ with the sign of x·y; r = x − q·y.
            let q = (xs.abs() / ys.abs()) * if (xs < 0) != (ys < 0) { -1 } else { 1 };
            (q, xs - q * ys)
        }
    };
    let udiv = |xu: i128, yu: i128| if yu == 0 { (-1i128, xu) } else { (xu / yu, xu % yu) };
    let (xu, yu) = ((x & full) as i128, (y & full) as i128);
    let (xh, yh) = ((x & mask(h)) as i128, (y & mask(h)) as i128);
    match o {
        op::MUL => ((xu as u128 * yu as u128) as u64) & full,
        op::MULHU => ((xu as u128 * yu as u128) >> n) as u64 & full,
        op::MULH => wrap((sx(x, n) * sx(y, n)) >> n),
        op::MULHSU => wrap((sx(x, n) * yu) >> n),
        op::MULW => sext_h((xh * yh) as u64),
        op::DIV => wrap(div(sx(x, n), sx(y, n), -(1i128 << (n - 1))).0),
        op::REM => wrap(div(sx(x, n), sx(y, n), -(1i128 << (n - 1))).1),
        op::DIVU => wrap(udiv(xu, yu).0),
        op::REMU => wrap(udiv(xu, yu).1),
        op::DIVW => sext_h(wrap(div(sx(x, h), sx(y, h), -(1i128 << (h - 1))).0)),
        op::REMW => sext_h(wrap(div(sx(x, h), sx(y, h), -(1i128 << (h - 1))).1)),
        op::DIVUW => sext_h(wrap(udiv(xh, yh).0)),
        op::REMUW => sext_h(wrap(udiv(xh, yh).1)),
        _ => panic!("no op {o}"),
    }
}

/// Every design-B constraint (catalogue order, all 36) of one row, over Z, at word width n
/// (half width n/2), including its op-bit guard.
pub fn residuals_b<T: OInt>(n: u32, row: &Row) -> Vec<T> {
    let h = n / 2;
    let i = T::int;
    let t = |e: u32| i(1i128 << e);
    let word = |v: u64| i((v & mask(n)) as i128);
    let low = |v: u64| i((v & mask(h)) as i128);
    let b = |v: u64, f: u32| i((v >> f & 1) as i128);
    let kb = |o: u32| i((row.k >> o & 1) as i128);
    let (x, y, w, q, r, d) = (word(row.x), word(row.y), word(row.w), word(row.q), word(row.r), word(row.d));
    let (xl, yl, wl, ql, rl, dl) = (low(row.x), low(row.y), low(row.w), low(row.q), low(row.r), low(row.d));
    let z = i((row.flags & FLAG_Z != 0) as i128);
    let ov = i((row.flags & FLAG_OV != 0) as i128);
    let one = i(1);
    let tn = t(n);
    let th = t(h);
    let signed = |v: T, bitv: T, base: T| v - base * bitv;
    let abs = |vs: T, s: T| (one - i(2) * s) * vs;
    let mut out = Vec::with_capacity(36);
    // MUL, MULHU (+ parity), MULH, MULHSU, MULW, sext.
    out.push(kb(op::MUL) * (x * y - w - tn * q));
    out.push(kb(op::MUL) * (b(row.x, 0) * b(row.y, 0) - b(row.w, 0)));
    out.push(kb(op::MULHU) * (x * y - q - tn * w));
    out.push(kb(op::MULHU) * (b(row.x, 0) * b(row.y, 0) - b(row.q, 0)));
    let (xs, ys, ws) = (signed(x, b(row.x, n - 1), tn), signed(y, b(row.y, n - 1), tn), signed(w, b(row.w, n - 1), tn));
    out.push(kb(op::MULH) * (xs * ys - q - tn * ws));
    out.push(kb(op::MULHSU) * (xs * y - q - tn * ws));
    out.push(kb(op::MULW) * (xl * yl - wl - th * q));
    let sext_g = kb(op::MULW) + kb(op::DIVW) + kb(op::DIVUW) + kb(op::REMW) + kb(op::REMUW);
    out.push(sext_g * (w - wl - (tn - th) * b(row.w, h - 1)));
    // Divisions at width m on (X, Y, Q, R, D) with sign bit m − 1.
    let divs = |out: &mut Vec<T>, m: u32, ops: [u32; 4], v: [T; 5], bits: [T; 4]| {
        let [divs_, divu, rems, remu] = ops;
        let [xv, yv, qv, rv, dv] = v;
        let [sxb, syb, sqb, srb] = bits;
        let tm = t(m);
        let g_all = kb(divs_) + kb(divu) + kb(rems) + kb(remu);
        out.push(g_all * z * yv);
        out.push(g_all * z * (qv - tm + one));
        let gu = kb(divu) + kb(remu);
        out.push(gu * (qv * yv + rv - xv));
        out.push(gu * (one - z) * (rv + dv + one - yv));
        let gs = kb(divs_) + kb(rems);
        let (xs, ys, qs, rs) = (signed(xv, sxb, tm), signed(yv, syb, tm), signed(qv, sqb, tm), signed(rv, srb, tm));
        out.push(gs * (qs * ys + rs - xs - tm * ov));
        out.push(gs * (one - z) * (abs(ys, syb) - abs(rs, srb) - one - dv));
        out.push(gs * srb * (one - sxb));
        out.push(gs * sxb * (one - srb) * rv);
        out.push(gs * ov * (xv - t(m - 1)));
        out.push(gs * ov * (yv - tm + one));
    };
    // Catalogue order: d64.zy, d64.zq, ud64.eq, ud64.range, sd64.* (6).
    divs(
        &mut out,
        n,
        [op::DIV, op::DIVU, op::REM, op::REMU],
        [x, y, q, r, d],
        [b(row.x, n - 1), b(row.y, n - 1), b(row.q, n - 1), b(row.r, n - 1)],
    );
    divs(
        &mut out,
        h,
        [op::DIVW, op::DIVUW, op::REMW, op::REMUW],
        [xl, yl, ql, rl, dl],
        [b(row.x, h - 1), b(row.y, h - 1), b(row.q, h - 1), b(row.r, h - 1)],
    );
    out.push(kb(op::DIV) * (w - q));
    out.push(kb(op::DIVU) * (w - q));
    out.push(kb(op::REM) * (w - r));
    out.push(kb(op::REMU) * (w - r));
    out.push(kb(op::DIVW) * (wl - ql));
    out.push(kb(op::DIVUW) * (wl - ql));
    out.push(kb(op::REMW) * (wl - rl));
    out.push(kb(op::REMUW) * (wl - rl));
    out
}

/// Design A's two constraints over Z: a·b − lo − 2^64·hi and a_0·b_0 − lo_0.
pub fn residuals_a(a: u64, b: u64, lo: u64, hi: u64) -> [I256; 2] {
    let i = |v: u128| I256::from_i128(v as i128);
    let l = i(lo as u128) + i(hi as u128) * i(1u128 << 64);
    let ab = i(a as u128) * i(b as u128);
    [ab - l, i((a & b & 1) as u128) - i((lo & 1) as u128)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i256_arithmetic() {
        let big = I256::from_i128(i128::MAX);
        let p = big * big;
        // (2^127 − 1)^2 = 2^254 − 2^128 + 1.
        assert_eq!(p.lo, 1);
        assert_eq!(p.hi, (1i128 << 126) - 1);
        assert_eq!(-p * I256::from_i128(-1), p);
        assert!((p - p).is_zero());
        let m = I256::from_i128(-5) * I256::from_i128(7);
        assert_eq!(m.to_i128(), Some(-35));
        assert_eq!(I256::from_i128(-3).to_fp(), -fp_u(3));
        let two128 = I256::from_i128(1 << 64) * I256::from_i128(1 << 64);
        assert_eq!(two128.to_fp(), pow2(128));
    }

    #[test]
    fn reference_matches_the_isa_examples() {
        let m1 = u64::MAX;
        let min = 1u64 << 63;
        // Division by zero and overflow (RISC-V spec, table "Semantics for division by zero and division overflow").
        assert_eq!(riscv_ref(op::DIVU, 64, 7, 0), m1);
        assert_eq!(riscv_ref(op::REMU, 64, 7, 0), 7);
        assert_eq!(riscv_ref(op::DIV, 64, 7, 0), m1);
        assert_eq!(riscv_ref(op::REM, 64, 7, 0), 7);
        assert_eq!(riscv_ref(op::DIV, 64, min, m1), min);
        assert_eq!(riscv_ref(op::REM, 64, min, m1), 0);
        assert_eq!(riscv_ref(op::DIVW, 64, 0x8000_0000, 0xffff_ffff), 0xffff_ffff_8000_0000);
        assert_eq!(riscv_ref(op::REMW, 64, 0x8000_0000, 0xffff_ffff), 0);
        assert_eq!(riscv_ref(op::DIVUW, 64, 5, 0), m1);
        assert_eq!(riscv_ref(op::REMUW, 64, 0x8000_0005, 0), 0xffff_ffff_8000_0005);
        // Rounding toward zero; the remainder has the dividend's sign.
        assert_eq!(riscv_ref(op::DIV, 64, (-7i64) as u64, 2), (-3i64) as u64);
        assert_eq!(riscv_ref(op::REM, 64, (-7i64) as u64, 2), (-1i64) as u64);
        assert_eq!(riscv_ref(op::REM, 64, 7, (-2i64) as u64), 1);
        // High halves.
        assert_eq!(riscv_ref(op::MULHU, 64, m1, m1), m1 - 1);
        assert_eq!(riscv_ref(op::MULH, 64, m1, m1), 0);
        assert_eq!(riscv_ref(op::MULHSU, 64, m1, m1), m1);
        assert_eq!(riscv_ref(op::MULW, 64, 0x8000_0000, 1), 0xffff_ffff_8000_0000);
        assert_eq!(riscv_ref(op::MULW, 64, 1 << 40 | 3, 5), 15);
    }
}
