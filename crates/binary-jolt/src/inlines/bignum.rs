//! Integer arithmetic for the advice of Jolt's P-256 and grumpkin inlines: 256-bit integers as little-endian `u64`
//! limbs, any odd modulus below 2^256 (bit-serial division; the advice is rare and correctness is the point), and
//! the arkworks Montgomery operations the grumpkin advice applies to raw guest words (`new_unchecked`): the
//! fork's no-carry CIOS multiplication and `into_bigint`'s reduction, written from a16z/arkworks-algebra
//! b8f0f512 `ff/src/fields/models/fp/montgomery_backend.rs` (the revision Jolt 44a878f0 links) so that every input,
//! reduced or not, gives the tracer's words.

use core::cmp::Ordering;

pub type U256 = [u64; 4];
pub type U512 = [u64; 8];

pub fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    debug_assert_eq!(a.len(), b.len());
    a.iter().rev().cmp(b.iter().rev())
}

pub fn is_zero(a: &[u64]) -> bool {
    a.iter().all(|&x| x == 0)
}

/// `a += b` (b no longer than a), returning the carry out.
pub fn add_assign(a: &mut [u64], b: &[u64]) -> bool {
    let mut carry = 0u128;
    for (i, x) in a.iter_mut().enumerate() {
        let t = *x as u128 + b.get(i).copied().unwrap_or(0) as u128 + carry;
        *x = t as u64;
        carry = t >> 64;
    }
    carry != 0
}

/// `a -= b` (b no longer than a), wrapping, returning the borrow out.
pub fn sub_assign(a: &mut [u64], b: &[u64]) -> bool {
    let mut borrow = false;
    for (i, x) in a.iter_mut().enumerate() {
        let (d, b1) = x.overflowing_sub(b.get(i).copied().unwrap_or(0));
        let (d, b2) = d.overflowing_sub(borrow as u64);
        *x = d;
        borrow = b1 || b2;
    }
    borrow
}

/// `out += a·b`; `out` must hold the product.
pub fn mul_add(out: &mut [u64], a: &[u64], b: &[u64]) {
    for (i, &ai) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &bj) in b.iter().enumerate() {
            let k = i + j;
            if k >= out.len() {
                break;
            }
            let t = out[k] as u128 + ai as u128 * bj as u128 + carry;
            out[k] = t as u64;
            carry = t >> 64;
        }
        let mut k = i + b.len();
        while carry != 0 && k < out.len() {
            let t = out[k] as u128 + carry;
            out[k] = t as u64;
            carry = t >> 64;
            k += 1;
        }
    }
}

pub fn mul_wide(a: &U256, b: &U256) -> U512 {
    let mut out = [0; 8];
    mul_add(&mut out, a, b);
    out
}

/// (floor(x / m), x mod m) for a nonzero 256-bit m (bit-serial long division).
pub fn divrem(x: &U512, m: &U256) -> (U512, U256) {
    assert!(!is_zero(m), "division by zero");
    let mut q = [0u64; 8];
    let mut r = [0u64; 5];
    let m5 = [m[0], m[1], m[2], m[3], 0];
    for bit in (0..512).rev() {
        // r = 2r + bit; r < 2m < 2^257 fits five limbs.
        let mut carry = (x[bit / 64] >> (bit % 64)) & 1;
        for limb in r.iter_mut() {
            let top = *limb >> 63;
            *limb = *limb << 1 | carry;
            carry = top;
        }
        if cmp(&r, &m5) != Ordering::Less {
            sub_assign(&mut r, &m5);
            q[bit / 64] |= 1 << (bit % 64);
        }
    }
    (q, [r[0], r[1], r[2], r[3]])
}

pub fn widen(a: &U256) -> U512 {
    [a[0], a[1], a[2], a[3], 0, 0, 0, 0]
}

/// a mod m.
pub fn reduce(a: &U256, m: &U256) -> U256 {
    divrem(&widen(a), m).1
}

pub fn mul_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    divrem(&mul_wide(a, b), m).1
}

pub fn add_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    let mut s = [a[0], a[1], a[2], a[3], 0];
    add_assign(&mut s, b);
    let m5 = [m[0], m[1], m[2], m[3], 0];
    if cmp(&s, &m5) != Ordering::Less {
        sub_assign(&mut s, &m5);
    }
    [s[0], s[1], s[2], s[3]]
}

/// a − b mod m for reduced a and b.
pub fn sub_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    let mut d = *a;
    if sub_assign(&mut d, b) {
        add_assign(&mut d, m);
    }
    d
}

/// b^e mod m.
pub fn pow_mod(b: &U256, e: &U256, m: &U256) -> U256 {
    let b = reduce(b, m);
    let mut acc = reduce(&[1, 0, 0, 0], m);
    for bit in (0..256).rev() {
        acc = mul_mod(&acc, &acc, m);
        if (e[bit / 64] >> (bit % 64)) & 1 == 1 {
            acc = mul_mod(&acc, &b, m);
        }
    }
    acc
}

/// a^(−1) mod a prime m, or `None` when a ≡ 0.
pub fn inv_mod(a: &U256, m: &U256) -> Option<U256> {
    if is_zero(&reduce(a, m)) {
        return None;
    }
    let mut e = *m;
    sub_assign(&mut e, &[2]);
    Some(pow_mod(a, &e, m))
}

/// The fork's binary inversion of a nonzero multiple of the modulus: its loop never ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonTerminating;

/// A Montgomery modulus of the fork's `MontBackend` with N = 4: m, INV = −m^(−1) mod 2^64, R² mod m.
#[derive(Clone, Copy, Debug)]
pub struct Mont {
    pub m: U256,
    pub inv: u64,
    pub r2: U256,
}

#[inline]
fn mac(a: u64, b: u64, c: u64, carry: &mut u64) -> u64 {
    let t = a as u128 + b as u128 * c as u128;
    *carry = (t >> 64) as u64;
    t as u64
}

#[inline]
fn mac_with_carry(a: u64, b: u64, c: u64, carry: &mut u64) -> u64 {
    let t = a as u128 + b as u128 * c as u128 + *carry as u128;
    *carry = (t >> 64) as u64;
    t as u64
}

impl Mont {
    /// `mul_assign` with the no-carry optimization (`CAN_USE_NO_CARRY_MUL_OPT`, true for the BN254 moduli), the
    /// portable path, then `subtract_modulus`. The final `carry1 + carry2` wraps, as in a release build.
    pub fn mul(&self, a: &U256, b: &U256) -> U256 {
        let mut r = [0u64; 4];
        for &bi in b {
            let mut carry1 = 0u64;
            r[0] = mac(r[0], a[0], bi, &mut carry1);
            let k = r[0].wrapping_mul(self.inv);
            let mut carry2 = 0u64;
            mac(r[0], k, self.m[0], &mut carry2);
            for j in 1..4 {
                r[j] = mac_with_carry(r[j], a[j], bi, &mut carry1);
                r[j - 1] = mac_with_carry(r[j], k, self.m[j], &mut carry2);
            }
            r[3] = carry1.wrapping_add(carry2);
        }
        if cmp(&r, &self.m) != Ordering::Less {
            sub_assign(&mut r, &self.m);
        }
        r
    }

    /// `into_bigint`: Montgomery reduction of the representation, without a final subtraction.
    pub fn into_bigint(&self, a: &U256) -> U256 {
        let mut r = *a;
        for i in 0..4 {
            let k = r[i].wrapping_mul(self.inv);
            let mut carry = 0u64;
            mac_with_carry(r[i], k, self.m[0], &mut carry);
            for j in 1..4 {
                r[(j + i) % 4] = mac_with_carry(r[(j + i) % 4], k, self.m[j], &mut carry);
            }
            r[i % 4] = carry;
        }
        r
    }

    /// `inverse` of the representation `a` (the binary extended Euclid of the fork): the reduced representation
    /// R²·a^(−1) mod m. `None` for a = 0; `Err` where the tracer's loop never ends (a nonzero multiple of m).
    pub fn inverse(&self, a: &U256) -> Result<Option<U256>, NonTerminating> {
        if is_zero(a) {
            return Ok(None);
        }
        let inv = inv_mod(a, &self.m).ok_or(NonTerminating)?;
        Ok(Some(mul_mod(&self.r2, &inv, &self.m)))
    }
}

/// Signed 512-bit integers as two's complement (wrapping) limbs, for the GLV decompositions.
pub type I512 = [u64; 8];

pub fn neg512(a: &I512) -> I512 {
    let mut z = [0u64; 8];
    sub_assign(&mut z, a);
    z
}

pub fn is_neg512(a: &I512) -> bool {
    a[7] >> 63 == 1
}

/// a·b of two non-negative values, as a 512-bit integer.
pub fn mul512(a: &[u64], b: &[u64]) -> I512 {
    let mut out = [0u64; 8];
    mul_add(&mut out, a, b);
    out
}

/// (is_negative, |v|) of a signed 512-bit value.
pub fn sign_abs(v: &I512) -> (bool, I512) {
    if is_neg512(v) { (true, neg512(v)) } else { (false, *v) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn division_and_inverse() {
        let m: U256 = [0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_FFFF_FFFF, 0, 0xFFFF_FFFF_0000_0001];
        let a: U256 = [3, 1, 4, 1];
        let x = mul_wide(&[u64::MAX; 4], &[u64::MAX; 4]);
        let (q, r) = divrem(&x, &m);
        // q·m + r = x
        let mut back = [0u64; 8];
        mul_add(&mut back, &q, &m);
        add_assign(&mut back, &r);
        assert_eq!(back, x);
        assert_eq!(cmp(&r, &m), Ordering::Less);
        let inv = inv_mod(&a, &m).unwrap();
        assert_eq!(mul_mod(&a, &inv, &m), [1, 0, 0, 0]);
        assert_eq!(inv_mod(&m, &m), None);
    }

    #[test]
    fn montgomery_matches_the_definition_on_reduced_inputs() {
        let bn = Mont {
            m: [0x43E1_F593_F000_0001, 0x2833_E848_79B9_7091, 0xB850_45B6_8181_585D, 0x3064_4E72_E131_A029],
            inv: 0xC2E1_F593_EFFF_FFFF,
            r2: [0x1BB8_E645_AE21_6DA7, 0x53FE_3AB1_E35C_59E3, 0x8C49_833D_53BB_8085, 0x0216_D0B1_7F4E_44A5],
        };
        // INV·m ≡ −1 (mod 2^64), and R² is 2^512 mod m.
        assert_eq!(bn.inv.wrapping_mul(bn.m[0]), u64::MAX);
        assert_eq!(divrem(&[0, 0, 0, 0, 0, 0, 0, 0], &bn.m).1, [0; 4]);
        let r = divrem(&[0, 0, 0, 0, 1, 0, 0, 0], &bn.m).1; // R = 2^256 mod m
        assert_eq!(mul_mod(&r, &r, &bn.m), bn.r2);
        // mont(a, b) = a·b·R^(−1) mod m.
        let rinv = inv_mod(&r, &bn.m).unwrap();
        for (a, b) in [([5u64, 0, 0, 0], [7u64, 0, 0, 0]), ([1, 2, 3, 4], [9, 8, 7, 6]), (bn.r2, [1, 0, 0, 0])] {
            let want = mul_mod(&mul_mod(&a, &b, &bn.m), &rinv, &bn.m);
            assert_eq!(bn.mul(&a, &b), want);
            assert_eq!(bn.into_bigint(&a), mul_mod(&a, &rinv, &bn.m));
        }
        // into_bigint of a nonzero multiple of m is m itself (no final subtraction).
        assert_eq!(bn.into_bigint(&bn.m), bn.m);
        assert_eq!(bn.inverse(&bn.m), Err(NonTerminating));
        assert_eq!(bn.inverse(&[0; 4]), Ok(None));
    }
}
