//! The runtime advice of the Jolt inlines whose semantics `inlines::template` runs from Jolt's rows: the values the
//! tracer patches into the `VirtualAdvice` rows, computed as the pin's `build_advice` computes them (a16z/jolt
//! 44a878f0 `jolt-inlines/{p256,grumpkin}/src`, `jolt-inlines/sdk/src/host.rs`). BIGINT256_MUL and the two NTT kinds
//! take no advice. Each builder reads its inputs at rs1 and rs2 only (never rs3), through the guest memory with the
//! LD row's checks, and aborts (the tracer panics) where the pin's builder panics.
//!
//! - P-256 MULQ/SQUAREQ (mod p), MULR/SQUARER (mod n): the quotient floor(a·b / m) of the raw 256-bit words, four
//!   limbs (`mulq_quotient_advice`; a quotient of 2^256 or more panics in `nbiguint_to_field_limbs`).
//! - P-256 DIVQ/DIVR: c = (a mod m)·(b mod m)^(−1) mod m (arkworks `Fp::new` reduces; b ≡ 0 panics "Attempted to
//!   invert zero") and w = floor(b·c / m) for the raw b, as c0, w0, c1, w1, ... (`mulq_division_advice`).
//! - P256_FAKE_GLV_ADV: R = s·P on P-256 (s mod n, P = (x mod p, y mod p), which `Affine::new` asserts is on the
//!   curve; the point at infinity is (0, 0)), and the half-GCD split of s mod n (`fake_glv.rs`): Rx, Ry, then
//!   |a| low, high, sign(a), |b| low, high, sign(b).
//! - GRUMPKIN_DIVQ_ADV/DIVR_ADV: the raw words are Montgomery representations (`new_unchecked`); the advice is
//!   the representation of a/b, or 0 when b's representation is 0 (`inverse` is `None`); a nonzero multiple of the
//!   modulus never terminates in the tracer.
//! - GRUMPKIN_GLVR_ADV: k = `into_bigint` of the raw representation, split as `glv.rs` does (Babai rounding against
//!   the grumpkin scalar lattice): sign(k1), |k1| low, high, sign(k2), |k2| low, high; a half above 2^128 panics.

use super::bignum::{self as bn, Mont, U256};
use super::{InlineFault, InlineMemory, InlineOperands, Invalid};

/// Four doublewords at `base` (`load_field_element_limbs`).
fn limbs(mem: &mut dyn InlineMemory, base: u64) -> Result<U256, InlineFault> {
    let mut out = [0u64; 4];
    for (i, w) in out.iter_mut().enumerate() {
        let address = base.wrapping_add(8 * i as u64);
        if address & 7 != 0 {
            return Err(InlineFault::Misaligned { address });
        }
        *w = mem.load(address)?;
    }
    Ok(out)
}

/// The runtime advice of the inline `word` (any of the 27 registered kinds; the secp256k1 values from
/// [`super::secp256k1`]), read from memory at the operands' rs1 and rs2 as the pin's builder reads them. Kinds
/// without advice give none.
pub fn for_word(word: u32, ops: InlineOperands, mem: &mut dyn InlineMemory) -> Result<Vec<u64>, InlineFault> {
    use super::secp256k1 as k1;
    let (f3, f7) = ((word >> 12) & 7, word >> 25);
    let pair = |mem: &mut dyn InlineMemory, square: bool| -> Result<(U256, U256), InlineFault> {
        let a = limbs(mem, ops.rs1)?;
        Ok((a, limbs(mem, if square { ops.rs1 } else { ops.rs2 })?))
    };
    Ok(match (f7, f3) {
        (5, 0 | 1 | 4 | 5) => {
            let (a, b) = pair(mem, f3 & 1 == 1)?;
            k1::mul(&a, &b, if f3 < 4 { &k1::P } else { &k1::N })?.1.to_vec()
        }
        (5, 2 | 6) => {
            let (a, b) = pair(mem, false)?;
            // The builder computes the advice for any dividend; the rows reject a non-canonical one.
            let (c, w) = k1::div_advice(&a, &b, if f3 < 4 { &k1::P } else { &k1::N })?;
            (0..4).flat_map(|i| [c[i], w[i]]).collect()
        }
        (5, 7) => k1::glv_decompose(&limbs(mem, ops.rs1)?).to_vec(),
        (6, 0 | 1) => {
            let (a, b) = pair(mem, false)?;
            grumpkin_div(&a, &b, if f3 == 0 { &GRUMPKIN_FQ } else { &GRUMPKIN_FR })?
        }
        (6, 2) => grumpkin_glvr(&limbs(mem, ops.rs1)?)?,
        (7, 0 | 1 | 4 | 5) => {
            let (a, b) = pair(mem, f3 & 1 == 1)?;
            p256_mul(&a, &b, if f3 < 4 { &P256_P } else { &P256_N })?
        }
        (7, 2 | 6) => {
            let (a, b) = pair(mem, false)?;
            p256_div(&a, &b, if f3 < 4 { &P256_P } else { &P256_N })?
        }
        (7, 7) => {
            let s = limbs(mem, ops.rs1)?;
            let px = limbs(mem, ops.rs2)?;
            let py = limbs(mem, ops.rs2.wrapping_add(32))?;
            p256_fake_glv(&s, &px, &py)?
        }
        _ => Vec::new(),
    })
}

/// P-256 base field p and group order n (little-endian limbs).
pub const P256_P: U256 = [0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_FFFF_FFFF, 0, 0xFFFF_FFFF_0000_0001];
pub const P256_N: U256 = [0xF3B9_CAC2_FC63_2551, 0xBCE6_FAAD_A717_9E84, 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_0000_0000];
/// The curve's b (y² = x³ − 3x + b).
pub const P256_B: U256 = [0x3BCE_3C3E_27D2_604B, 0x651D_06B0_CC53_B0F6, 0xB3EB_BD55_7698_86BC, 0x5AC6_35D8_AA3A_93E7];
/// floor(sqrt(n)), the half-GCD bound of `fake_glv.rs`.
pub const P256_SQRT_N: U256 = [0x6000_0000_2FFF_FFFF, 0xFFFF_FFFF_8000_0000, 0, 0];

/// BN254's scalar field r (grumpkin's base field Fq) and base field p (grumpkin's scalar field Fr).
pub const GRUMPKIN_FQ: Mont = Mont {
    m: [0x43E1_F593_F000_0001, 0x2833_E848_79B9_7091, 0xB850_45B6_8181_585D, 0x3064_4E72_E131_A029],
    inv: 0xC2E1_F593_EFFF_FFFF,
    r2: [0x1BB8_E645_AE21_6DA7, 0x53FE_3AB1_E35C_59E3, 0x8C49_833D_53BB_8085, 0x0216_D0B1_7F4E_44A5],
};
pub const GRUMPKIN_FR: Mont = Mont {
    m: [0x3C20_8C16_D87C_FD47, 0x9781_6A91_6871_CA8D, 0xB850_45B6_8181_585D, 0x3064_4E72_E131_A029],
    inv: 0x87D2_0782_E486_6389,
    r2: [0xF32C_FC5B_538A_FA89, 0xB5E7_1911_D445_01FB, 0x47AB_1EFF_0A41_7FF6, 0x06D8_9F71_CAB8_351F],
};

/// P-256 MUL/SQUARE: floor(a·b / m).
pub fn p256_mul(a: &U256, b: &U256, m: &U256) -> Result<Vec<u64>, InlineFault> {
    let (q, _) = bn::divrem(&bn::mul_wide(a, b), m);
    if !bn::is_zero(&q[4..]) {
        return Err(InlineFault::Invalid(Invalid::QuotientOverflow));
    }
    Ok(q[..4].to_vec())
}

/// P-256 DIV: c = (a mod m) / (b mod m) and w = floor(b·c / m), interleaved.
pub fn p256_div(a: &U256, b: &U256, m: &U256) -> Result<Vec<u64>, InlineFault> {
    let inv = bn::inv_mod(b, m).ok_or(InlineFault::Invalid(Invalid::DivisionByZero))?;
    let c = bn::mul_mod(&bn::reduce(a, m), &inv, m);
    let (w, _) = bn::divrem(&bn::mul_wide(b, &c), m);
    Ok((0..4).flat_map(|i| [c[i], w[i]]).collect())
}

/// A P-256 point in Jacobian coordinates (X, Y, Z), Z = 0 the point at infinity.
#[derive(Clone, Copy)]
struct Jac([U256; 3]);

const P: &U256 = &P256_P;

fn fmul(a: &U256, b: &U256) -> U256 {
    bn::mul_mod(a, b, P)
}
fn fadd(a: &U256, b: &U256) -> U256 {
    bn::add_mod(a, b, P)
}
fn fsub(a: &U256, b: &U256) -> U256 {
    bn::sub_mod(a, b, P)
}

impl Jac {
    const INFINITY: Jac = Jac([[1, 0, 0, 0], [1, 0, 0, 0], [0; 4]]);

    fn is_infinity(&self) -> bool {
        bn::is_zero(&self.0[2])
    }

    /// 2·Q for a = −3 (dbl-2001-b).
    fn double(&self) -> Jac {
        let [x, y, z] = self.0;
        if self.is_infinity() || bn::is_zero(&y) {
            return Jac::INFINITY;
        }
        let delta = fmul(&z, &z);
        let gamma = fmul(&y, &y);
        let beta = fmul(&x, &gamma);
        let t = fmul(&fsub(&x, &delta), &fadd(&x, &delta));
        let alpha = fadd(&fadd(&t, &t), &t);
        let beta4 = fadd(&fadd(&beta, &beta), &fadd(&beta, &beta));
        let x3 = fsub(&fmul(&alpha, &alpha), &fadd(&beta4, &beta4));
        let yz = fadd(&y, &z);
        let z3 = fsub(&fsub(&fmul(&yz, &yz), &gamma), &delta);
        let g2 = fmul(&gamma, &gamma);
        let g8 = {
            let g2x2 = fadd(&g2, &g2);
            let g2x4 = fadd(&g2x2, &g2x2);
            fadd(&g2x4, &g2x4)
        };
        let y3 = fsub(&fmul(&alpha, &fsub(&beta4, &x3)), &g8);
        Jac([x3, y3, z3])
    }

    /// Q + (x2, y2) for an affine point (madd, with the doubling and inverse cases).
    fn add_affine(&self, x2: &U256, y2: &U256) -> Jac {
        if self.is_infinity() {
            return Jac([*x2, *y2, [1, 0, 0, 0]]);
        }
        let [x1, y1, z1] = self.0;
        let z1z1 = fmul(&z1, &z1);
        let u2 = fmul(x2, &z1z1);
        let s2 = fmul(&fmul(y2, &z1), &z1z1);
        if u2 == x1 {
            return if s2 == y1 { self.double() } else { Jac::INFINITY };
        }
        let h = fsub(&u2, &x1);
        let r = fsub(&s2, &y1);
        let hh = fmul(&h, &h);
        let hhh = fmul(&hh, &h);
        let v = fmul(&x1, &hh);
        let x3 = fsub(&fsub(&fmul(&r, &r), &hhh), &fadd(&v, &v));
        let y3 = fsub(&fmul(&r, &fsub(&v, &x3)), &fmul(&y1, &hhh));
        let z3 = fmul(&z1, &h);
        Jac([x3, y3, z3])
    }

    /// The affine coordinates, (0, 0) for the point at infinity (arkworks' `Affine::identity`).
    fn affine(&self) -> (U256, U256) {
        if self.is_infinity() {
            return ([0; 4], [0; 4]);
        }
        let zi = bn::inv_mod(&self.0[2], P).expect("Z != 0");
        let zi2 = fmul(&zi, &zi);
        (fmul(&self.0[0], &zi2), fmul(&self.0[1], &fmul(&zi2, &zi)))
    }
}

/// P256_FAKE_GLV_ADV: the 14 advice words for the scalar `s` and the point (`px`, `py`).
pub fn p256_fake_glv(s: &U256, px: &U256, py: &U256) -> Result<Vec<u64>, InlineFault> {
    let (x, y) = (bn::reduce(px, P), bn::reduce(py, P));
    // y² = x³ − 3x + b (`Affine::new` asserts it; P-256's cofactor is 1).
    let rhs = fadd(&fsub(&fmul(&fmul(&x, &x), &x), &fadd(&fadd(&x, &x), &x)), &P256_B);
    if fmul(&y, &y) != rhs {
        return Err(InlineFault::Invalid(Invalid::PointNotOnCurve));
    }
    let s = bn::reduce(s, &P256_N);
    let mut acc = Jac::INFINITY;
    for bit in (0..256).rev() {
        acc = acc.double();
        if (s[bit / 64] >> (bit % 64)) & 1 == 1 {
            acc = acc.add_affine(&x, &y);
        }
    }
    let (rx, ry) = acc.affine();
    let (a, b) = half_gcd(&s);
    let mut out = Vec::with_capacity(14);
    out.extend_from_slice(&rx);
    out.extend_from_slice(&ry);
    for v in [a, b] {
        let (neg, mag) = bn::sign_abs(&v);
        out.extend_from_slice(&[mag[0], mag[1], neg as u64]);
    }
    Ok(out)
}

/// `fake_glv::decompose_scalar`: the extended Euclid on (n, s) stopped at the first remainder below sqrt(n),
/// returning (u, v) with v·s ≡ u (mod n). Remainders are non-negative; v is signed (two's complement).
fn half_gcd(s: &U256) -> (bn::I512, bn::I512) {
    let wide = |a: &U256| bn::widen(a);
    let (mut old_u, mut u) = (wide(&P256_N), wide(s));
    let (mut old_v, mut v): (bn::I512, bn::I512) = ([0; 8], [1, 0, 0, 0, 0, 0, 0, 0]);
    while bn::cmp(&u, &wide(&P256_SQRT_N)) != core::cmp::Ordering::Less {
        // q = old_u / u (both non-negative and below 2^256).
        let (q, _) = bn::divrem(&old_u, &[u[0], u[1], u[2], u[3]]);
        let mut new_u = old_u;
        bn::sub_assign(&mut new_u, &bn::mul512(&q[..4], &u[..4]));
        // new_v = old_v − q·v (signed).
        let (neg, mag) = bn::sign_abs(&v);
        let qv = bn::mul512(&q[..4], &mag[..4]);
        let mut new_v = old_v;
        if neg {
            bn::add_assign(&mut new_v, &qv);
        } else {
            bn::sub_assign(&mut new_v, &qv);
        }
        (old_u, u, old_v, v) = (u, new_u, v, new_v);
    }
    (u, v)
}

/// GRUMPKIN_DIVQ_ADV / DIVR_ADV: the representation of (a/b) in `field`, or 0 when b's representation is 0.
pub fn grumpkin_div(a: &U256, b: &U256, field: &Mont) -> Result<Vec<u64>, InlineFault> {
    match field.inverse(b) {
        Ok(Some(b_inv)) => Ok(field.mul(&b_inv, a).to_vec()),
        Ok(None) => Ok(vec![0; 4]),
        Err(bn::NonTerminating) => Err(InlineFault::Invalid(Invalid::NonTerminating)),
    }
}

/// GRUMPKIN_GLVR_ADV: `glv::decompose_scalar` of k = `into_bigint`(raw).
pub fn grumpkin_glvr(raw: &U256) -> Result<Vec<u64>, InlineFault> {
    let fr = &GRUMPKIN_FR;
    let k = fr.into_bigint(raw);
    let n11: [u64; 2] = split(147_946_756_881_789_319_000_765_030_803_803_410_729);
    let n12_abs: [u64; 2] = split(9_931_322_734_385_697_762);
    let n22: [u64; 2] = split(147_946_756_881_789_319_010_696_353_538_189_108_491);
    // rounded_div(k, c, m): q = floor(k·c / m), plus 1 when 2·(k·c mod m) > m.
    let rounded = |c: &[u64; 2]| -> bn::I512 {
        let prod = bn::mul512(&k, c);
        let (mut q, r) = bn::divrem(&prod, &fr.m);
        let mut twice = [r[0], r[1], r[2], r[3], 0];
        bn::add_assign(&mut twice, &r);
        if bn::cmp(&twice, &[fr.m[0], fr.m[1], fr.m[2], fr.m[3], 0]) == core::cmp::Ordering::Greater {
            bn::add_assign(&mut q, &[1]);
        }
        q
    };
    let beta1 = rounded(&n22);
    let beta2 = rounded(&n12_abs);
    // k1 = k − β1·n11 − β2·n21 (n21 = |n12|); k2 = β1·|n12| − β2·n22.
    let mut k1 = bn::widen(&k);
    bn::sub_assign(&mut k1, &bn::mul512(&beta1, &n11));
    bn::sub_assign(&mut k1, &bn::mul512(&beta2, &n12_abs));
    let mut k2 = bn::mul512(&beta1, &n12_abs);
    bn::sub_assign(&mut k2, &bn::mul512(&beta2, &n22));
    let mut out = Vec::with_capacity(6);
    for v in [k1, k2] {
        let (neg, mag) = bn::sign_abs(&v);
        if !bn::is_zero(&mag[2..]) {
            return Err(InlineFault::Invalid(Invalid::DecompositionOutOfRange));
        }
        out.extend_from_slice(&[neg as u64, mag[0], mag[1]]);
    }
    Ok(out)
}

fn split(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

#[cfg(test)]
mod tests {
    use super::*;

    const GX: U256 = [0xF4A1_3945_D898_C296, 0x7703_7D81_2DEB_33A0, 0xF8BC_E6E5_63A4_40F2, 0x6B17_D1F2_E12C_4247];
    const GY: U256 = [0xCBB6_4068_37BF_51F5, 0x2BCE_3357_6B31_5ECE, 0x8EE7_EB4A_7C0F_9E16, 0x4FE3_42E2_FE1A_7F9B];

    /// Known answers from an independent Python model (affine double-and-add, `math.isqrt`, Python integers).
    #[test]
    fn p256_fake_glv_known_answers() {
        let w = p256_fake_glv(&[2, 0, 0, 0], &GX, &GY).unwrap();
        assert_eq!(&w[..4], &[0xA60B_48FC_4766_9978, 0xC089_69E2_77F2_1B35, 0x8A52_3803_04B5_1AC3, 0x7CF2_7B18_8D03_4F7E]);
        assert_eq!(&w[4..8], &[0x9E04_B79D_2278_73D1, 0xBA7D_ADE6_3CE9_8229, 0x293D_9AC6_9F74_30DB, 0x0777_5510_DB8E_D040]);
        let s = [0x0F1E_2D3C_4B5A_6978, 0x8899_AABB_CCDD_EEFF, 0x0011_2233_4455_6677, 0x1234_5678_90AB_CDEF];
        assert_eq!(
            p256_fake_glv(&s, &GX, &GY).unwrap(),
            vec![
                0x88d4_dd91_b543_43b0, 0xfd69_c6dc_e907_6af9, 0x99f2_0d1f_8d8b_cb3b, 0x13b3_b6fe_5ce3_1b54,
                0x0d1a_0667_6bef_d00b, 0x407c_12bd_07b3_8a59, 0xe20e_3b32_8c65_878c, 0xed8b_709d_2fad_2e85,
                0xa564_ef84_2c97_d0b5, 0x68ce_cf85_50ed_0767, 0, 0x226e_96fa_854e_3b0b, 0x005b_2cde_c7f4_c450, 0,
            ]
        );
        // n·G is the point at infinity, (0, 0), and 0 splits as (0, 1).
        let w = p256_fake_glv(&P256_N, &GX, &GY).unwrap();
        assert_eq!(&w[..8], &[0; 8]);
        assert_eq!(&w[8..], &[0, 0, 0, 1, 0, 0]);
        // Off the curve: the tracer's Affine::new panics.
        assert_eq!(p256_fake_glv(&[1, 0, 0, 0], &GX, &GX), Err(InlineFault::Invalid(Invalid::PointNotOnCurve)));
    }

    #[test]
    fn grumpkin_known_answers() {
        assert_eq!(
            grumpkin_glvr(&[1, 2, 3, 4]).unwrap(),
            vec![1, 0x0241_d093_bb9e_fc69, 0x005a_b5eb_3d45_6db6, 1, 0x9c11_20ed_ddc4_a266, 0x16e2_2b56_8de0_41b6]
        );
        assert_eq!(
            grumpkin_glvr(&[0x1234, 0, 0, 0x0FFF_FFFF]).unwrap(),
            vec![1, 0x45ed_efc5_ed3c_012d, 0x27fc_f178_a65a_3c9f, 1, 0x6492_507e_a277_397a, 0x34d5_2d90_fa22_3066]
        );
        // a/b in Montgomery form: the representation of (a·R^(−1)) / (b·R^(−1)) is a·R/b mod q.
        assert_eq!(
            grumpkin_div(&[0x0123_4567_89ab_cdef, 0, 0, 0], &[0xfedc_ba98_7654_3210, 0, 0, 0], &GRUMPKIN_FQ).unwrap(),
            vec![0xCCA2_D7F1_0257_B04F, 0x55C3_8DF8_923E_B5AF, 0x9B72_43C7_8235_AE60, 0x0AB0_15E7_917C_9228]
        );
        assert_eq!(grumpkin_div(&[5, 0, 0, 0], &[0; 4], &GRUMPKIN_FQ).unwrap(), vec![0; 4]);
        assert_eq!(grumpkin_div(&[5, 0, 0, 0], &GRUMPKIN_FQ.m, &GRUMPKIN_FQ), Err(InlineFault::Invalid(Invalid::NonTerminating)));
    }

    #[test]
    fn half_gcd_splits_satisfy_the_relation() {
        // b·s ≡ a (mod n) with |a|, |b| about sqrt(n).
        for s in [[0x1234_5678_9ABC_DEF0u64, 0x1111, 0x2222, 0x3333_4444], [5, 0, 0, 0], [u64::MAX, u64::MAX, 0, 0x7FFF_FFFF]] {
            let (a, b) = half_gcd(&s);
            let (an, am) = bn::sign_abs(&a);
            let (bneg, bm) = bn::sign_abs(&b);
            assert!(bn::is_zero(&am[2..]) && bn::is_zero(&bm[2..]));
            let lhs = bn::mul_mod(&[bm[0], bm[1], 0, 0], &s, &P256_N);
            let lhs = if bneg { bn::sub_mod(&[0; 4], &lhs, &P256_N) } else { lhs };
            let rhs = [am[0], am[1], 0, 0];
            let rhs = if an { bn::sub_mod(&[0; 4], &rhs, &P256_N) } else { rhs };
            assert_eq!(lhs, rhs);
        }
    }
}
