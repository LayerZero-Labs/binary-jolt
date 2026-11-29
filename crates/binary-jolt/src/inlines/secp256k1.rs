//! secp256k1 arithmetic for Jolt's SECP256K1 inlines: products and quotients modulo the base-field prime p and the
//! group order n, and the GLV decomposition of a scalar.
//!
//! Both moduli have the form m = 2^256 − c with a short c (33 bits for p, 129 bits for n). [`divrem`] divides a
//! 512-bit integer by m by folding 2^256 ≡ c (mod m) and accumulating the quotient, so every result here comes with
//! its exact quotient: Jolt's inlines take the quotient as prover advice and check the product identity
//! a·b + w·c = 2^256·w + r (see `inlines/mod.rs`). Inverses use Fermat's little theorem. Written from the
//! definitions (SEC 2 §2.4.1 for the curve constants; Gallant–Lambert–Vanstone 2001 §4 for the decomposition with
//! the standard secp256k1 lattice basis, which the tests check is a basis of the λ lattice).
//!
//! Integers are little-endian `u64` limbs. `no_std`: the RISC-V cost harness compiles this file for the guest.

use core::cmp::Ordering;

pub type U256 = [u64; 4];
pub type U512 = [u64; 8];

/// A modulus m = 2^256 − c with c < 2^192.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Modulus {
    pub m: U256,
    pub c: [u64; 3],
}

/// The base-field prime p = 2^256 − 2^32 − 977.
pub const P: Modulus = Modulus {
    m: [0xFFFF_FFFE_FFFF_FC2F, u64::MAX, u64::MAX, u64::MAX],
    c: [0x1_0000_03D1, 0, 0],
};

/// The group order n.
pub const N: Modulus = Modulus {
    m: [0xBFD2_5E8C_D036_4141, 0xBAAE_DCE6_AF48_A03B, 0xFFFF_FFFF_FFFF_FFFE, u64::MAX],
    c: [0x402D_A173_2FC9_BEBF, 0x4551_2319_50B7_5FC4, 1],
};

/// λ: the cube root of unity mod n with λ·(x, y) = (β·x, y) on the curve.
pub const LAMBDA: U256 = [0xDF02_967C_1B23_BD72, 0x122E_22EA_2081_6678, 0xA526_1C02_8812_645A, 0x5363_AD4C_C05C_30E0];

/// The reduced lattice basis of {(x, y) : x + y·λ ≡ 0 (mod n)}: v1 = (A1, −B1), v2 = (A2, A1).
pub const A1: [u64; 2] = [0xE86C_90E4_9284_EB15, 0x3086_D221_A7D4_6BCD];
pub const B1: [u64; 2] = [0x6F54_7FA9_0ABF_E4C3, 0xE443_7ED6_010E_8828];
pub const A2: [u64; 3] = [0x57C1_108D_9D44_CFD8, 0x14CA_50F7_A8E2_F3F6, 1];

/// Why Jolt's advice or check cannot complete (each aborts Jolt's tracer: no trace, no proof).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecpFault {
    /// The advised quotient floor(x / m) is 2^256 or more (inputs far above m).
    QuotientOverflow,
    /// The divisor is 0 mod m.
    DivisionByZero,
    /// The dividend is not below m, so no 256-bit quotient satisfies the division check.
    DividendNotCanonical,
}

/// `out += a·b`; `out` must be wide enough that no carry leaves it.
fn mul_add(out: &mut [u64], a: &[u64], b: &[u64]) {
    for (i, &ai) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &bj) in b.iter().enumerate() {
            let t = out[i + j] as u128 + ai as u128 * bj as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        let mut k = i + b.len();
        while carry != 0 {
            let t = out[k] as u128 + carry;
            out[k] = t as u64;
            carry = t >> 64;
            k += 1;
        }
    }
}

/// `out += x` (x no longer than out); returns the carry out of `out`.
fn add_assign(out: &mut [u64], x: &[u64]) -> bool {
    let mut carry = 0u128;
    for (i, o) in out.iter_mut().enumerate() {
        let t = *o as u128 + x.get(i).copied().unwrap_or(0) as u128 + carry;
        *o = t as u64;
        carry = t >> 64;
    }
    carry != 0
}

/// `out −= x` (x no longer than out), wrapping; returns the borrow out of `out`.
fn sub_assign(out: &mut [u64], x: &[u64]) -> bool {
    let mut borrow = false;
    for (i, o) in out.iter_mut().enumerate() {
        let (d, b1) = o.overflowing_sub(x.get(i).copied().unwrap_or(0));
        let (d, b2) = d.overflowing_sub(borrow as u64);
        *o = d;
        borrow = b1 || b2;
    }
    borrow
}

/// Compare two little-endian integers of the same length.
fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    a.iter().rev().cmp(b.iter().rev())
}

fn is_zero(a: &[u64]) -> bool {
    a.iter().all(|&x| x == 0)
}

/// The 512-bit product a·b.
pub fn mul_wide(a: &U256, b: &U256) -> U512 {
    let mut out = [0; 8];
    mul_add(&mut out, a, b);
    out
}

/// (floor(x / m), x mod m) for any 512-bit x. The quotient is below 2^257, so it takes five limbs.
pub fn divrem(x: &U512, md: &Modulus) -> ([u64; 5], U256) {
    let mut q = [0u64; 5];
    let mut r = *x;
    // Invariant x = q·m + r. While r ≥ 2^256, write r = hi·2^256 + lo = hi·m + (lo + hi·c): each step shrinks hi
    // by the 63 or more bits that c is short of 2^256, and the last steps leave r < 2^256 + c.
    while !is_zero(&r[4..]) {
        let mut hi = [0u64; 4];
        hi.copy_from_slice(&r[4..]);
        add_assign(&mut q, &hi);
        let mut next = [0u64; 8];
        next[..4].copy_from_slice(&r[..4]);
        mul_add(&mut next, &hi, &md.c);
        r = next;
    }
    let mut rem = [r[0], r[1], r[2], r[3]];
    // r < 2^256 < 2m: at most one subtraction.
    if cmp(&rem, &md.m) != Ordering::Less {
        sub_assign(&mut rem, &md.m);
        add_assign(&mut q, &[1]);
    }
    (q, rem)
}

/// x mod m for a 256-bit x (one conditional subtraction, as 2^256 < 2m).
pub fn reduce(x: &U256, md: &Modulus) -> U256 {
    let mut r = *x;
    if cmp(&r, &md.m) != Ordering::Less {
        sub_assign(&mut r, &md.m);
    }
    r
}

/// a·b mod m.
pub fn mul_mod(a: &U256, b: &U256, md: &Modulus) -> U256 {
    divrem(&mul_wide(a, b), md).1
}

/// b^e mod m (left-to-right square and multiply).
pub fn pow_mod(b: &U256, e: &U256, md: &Modulus) -> U256 {
    let b = reduce(b, md);
    let mut acc: U256 = [1, 0, 0, 0];
    for bit in (0..256).rev() {
        acc = mul_mod(&acc, &acc, md);
        if (e[bit / 64] >> (bit % 64)) & 1 == 1 {
            acc = mul_mod(&acc, &b, md);
        }
    }
    acc
}

/// b^(−1) mod m (m is prime), or `None` when b ≡ 0.
pub fn inverse(b: &U256, md: &Modulus) -> Option<U256> {
    if is_zero(&reduce(b, md)) {
        return None;
    }
    let mut e = md.m;
    sub_assign(&mut e, &[2]);
    Some(pow_mod(b, &e, md))
}

/// MULQ / MULR / SQUAREQ / SQUARER: the result c = a·b mod m and the advised quotient w = floor(a·b / m), for the
/// raw (possibly unreduced) 256-bit a and b.
pub fn mul(a: &U256, b: &U256, md: &Modulus) -> Result<(U256, U256), SecpFault> {
    let (q, c) = divrem(&mul_wide(a, b), md);
    if q[4] != 0 {
        return Err(SecpFault::QuotientOverflow);
    }
    Ok((c, [q[0], q[1], q[2], q[3]]))
}

/// DIVQ / DIVR: the result c = (a mod m)·(b mod m)^(−1) mod m and the advised quotient w = floor(b·c / m) for the
/// raw b, after Jolt's check c·b − w·m = a, which holds exactly when a < m.
pub fn div(a: &U256, b: &U256, md: &Modulus) -> Result<(U256, U256), SecpFault> {
    let (c, w) = div_advice(a, b, md)?;
    let (_, r) = divrem(&mul_wide(b, &c), md);
    if r != *a {
        return Err(SecpFault::DividendNotCanonical);
    }
    Ok((c, w))
}

/// DIVQ / DIVR advice as Jolt's builder computes it, for any dividend: c = (a mod m)·(b mod m)^(−1) mod m and
/// w = floor(b·c / m) (the rows then reject a dividend that is not below m).
pub fn div_advice(a: &U256, b: &U256, md: &Modulus) -> Result<(U256, U256), SecpFault> {
    let inv = inverse(b, md).ok_or(SecpFault::DivisionByZero)?;
    let c = mul_mod(&reduce(a, md), &inv, md);
    let (q, _) = divrem(&mul_wide(b, &c), md);
    if q[4] != 0 {
        return Err(SecpFault::QuotientOverflow);
    }
    Ok((c, [q[0], q[1], q[2], q[3]]))
}

/// round(x / n) for x below 2^320, with ties impossible (n is odd).
fn round_div_n(x: &U512) -> [u64; 5] {
    let (mut q, r) = divrem(x, &N);
    let mut twice = [r[0], r[1], r[2], r[3], 0];
    add_assign(&mut twice, &r);
    if cmp(&twice, &[N.m[0], N.m[1], N.m[2], N.m[3], 0]) == Ordering::Greater {
        add_assign(&mut q, &[1]);
    }
    q
}

/// x·y for short operands, as a 320-bit two's-complement value (the products here stay below 2^258).
fn product320(x: &[u64], y: &[u64]) -> [u64; 5] {
    let mut out = [0u64; 8];
    mul_add(&mut out, x, y);
    [out[0], out[1], out[2], out[3], out[4]]
}

/// (is_negative, |v| truncated to 128 bits) of a 320-bit two's-complement value.
fn sign_magnitude(v: [u64; 5]) -> (bool, [u64; 2]) {
    if v[4] >> 63 == 1 {
        let mut neg = [0u64; 5];
        sub_assign(&mut neg, &v);
        (true, [neg[0], neg[1]])
    } else {
        (false, [v[0], v[1]])
    }
}

/// SECP256K1_GLVR_ADV: k' = k mod n split as k' ≡ k1 + k2·λ (mod n) with β1 = round(k'·A1 / n),
/// β2 = round(k'·B1 / n), k1 = k' − β1·A1 − β2·A2 and k2 = β1·B1 − β2·A1. Returns the six words Jolt stores:
/// [sign(k1), |k1| low, |k1| high, sign(k2), |k2| low, |k2| high], a sign word being 1 for negative. Jolt keeps
/// only 128 bits of each magnitude; both are below 2^128 for every k (tested).
pub fn glv_decompose(k: &U256) -> [u64; 6] {
    let k = reduce(k, &N);
    let mut wide = [0u64; 8];
    mul_add(&mut wide, &k, &A1);
    let beta1 = round_div_n(&wide);
    let mut wide = [0u64; 8];
    mul_add(&mut wide, &k, &B1);
    let beta2 = round_div_n(&wide);
    // β1, β2 < 2^129: three limbs carry them.
    let (beta1, beta2) = (&beta1[..3], &beta2[..3]);

    let mut k1 = [k[0], k[1], k[2], k[3], 0];
    sub_assign(&mut k1, &product320(beta1, &A1));
    sub_assign(&mut k1, &product320(beta2, &A2));
    let mut k2 = product320(beta1, &B1);
    sub_assign(&mut k2, &product320(beta2, &A1));

    let (s1, m1) = sign_magnitude(k1);
    let (s2, m2) = sign_magnitude(k2);
    [s1 as u64, m1[0], m1[1], s2 as u64, m2[0], m2[1]]
}
