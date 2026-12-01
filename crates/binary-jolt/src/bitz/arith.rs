// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integer arithmetic for BitZ's integer side: 128 × 128-bit products, Montgomery arithmetic modulo an
//! odd q < 2^128, and a small natural-number type for the exact Round-1 value µ′ and the test oracles.
//!
//! Nothing here is secret: every operand is public (claim weights, fold values, sampled primes), so the
//! code is variable time.

/// The fp128 prime p = 2^128 − 2^32 + 22537 (Akita's `Fp128`), the default claim modulus (study §3.6).
pub const FP128: u128 = u128::MAX - (1u128 << 32) + 22538;

/// (lo, hi) with a·b = lo + 2^128·hi.
#[inline]
pub fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    let (a0, a1) = (a as u64 as u128, a >> 64);
    let (b0, b1) = (b as u64 as u128, b >> 64);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let (mid, c1) = p01.overflowing_add(p10);
    let (mid, c2) = mid.overflowing_add(p00 >> 64);
    let lo = (p00 as u64 as u128) | (mid << 64);
    let hi = p11 + (mid >> 64) + (((c1 as u128) + (c2 as u128)) << 64);
    (lo, hi)
}

/// (a + b) mod q for a, b < q.
#[inline]
pub fn add_mod(a: u128, b: u128, q: u128) -> u128 {
    let (s, c) = a.overflowing_add(b);
    if c || s >= q {
        s.wrapping_sub(q)
    } else {
        s
    }
}

/// x mod q for 128-bit x with the quotient estimated in floating point: for a modulus 2^88 ≤ q < 2^125 (Round 1's q′
/// is below 2^(128 − t) and at least 2^89 for every shape, `prime::round1_params`' a ≥ 89) the quotient is below 2^40, which the f64 product
/// (x / 2^64)·(2^64 / q) gets within one; one correction finishes it. Other moduli take the plain remainder.
#[derive(Clone, Copy, Debug)]
pub struct RemQ {
    q: u128,
    /// 2^64 / q, or 0 for the plain remainder.
    inv: f64,
}

impl RemQ {
    pub fn new(q: u128) -> Self {
        assert!(q > 0, "remainder by zero");
        let fast = q >> 88 != 0 && q >> 125 == 0;
        RemQ { q, inv: if fast { 2f64.powi(64) / q as f64 } else { 0.0 } }
    }

    /// x mod q.
    #[inline]
    pub fn rem(&self, x: u128) -> u128 {
        if self.inv == 0.0 {
            return x % self.q;
        }
        // est ∈ {Q − 1, Q, Q + 1} for Q = ⌊x/q⌋: the f64 product (x div 2^64)·(2^64/q) has four roundings (x div
        // 2^64 and q to f64, the division, the product), a relative error of at most about 4·2^−53 on a value below
        // 2^40, so below 2^−11 absolutely; the ignored x mod 2^64 adds below 2^64/q ≤ 2^−24; and the cast truncates
        // a non-negative value. So x − est·q ∈ [−q, 2q): |·| < 2^126, exact as the wrapped i128, and one correction
        // each way lands in [0, q).
        let est = (((x >> 64) as u64) as f64 * self.inv) as u64 as u128;
        let q = self.q as i128;
        let mut r = x.wrapping_sub(est.wrapping_mul(self.q)) as i128;
        if r < 0 {
            r += q;
        } else if r >= q {
            r -= q;
        }
        r as u128
    }
}

/// Montgomery arithmetic modulo an odd q > 1 with R = 2^128. Values "in Montgomery form" are a·R mod q.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mont {
    q: u128,
    /// −q^(−1) mod 2^128.
    qinv: u128,
    /// R mod q (Montgomery form of 1).
    one: u128,
    /// R² mod q.
    r2: u128,
}

impl Mont {
    /// The context of an odd modulus q > 1.
    pub fn new(q: u128) -> Self {
        assert!(q > 1 && q & 1 == 1, "Montgomery needs an odd modulus above 1");
        // q·q ≡ 1 (mod 8) for odd q: three correct bits, doubled by each Newton step.
        let mut x = q;
        for _ in 0..7 {
            x = x.wrapping_mul(2u128.wrapping_sub(q.wrapping_mul(x)));
        }
        debug_assert_eq!(q.wrapping_mul(x), 1);
        let one = (u128::MAX % q + 1) % q;
        let mut r2 = one;
        for _ in 0..128 {
            r2 = add_mod(r2, r2, q);
        }
        Mont { q, qinv: x.wrapping_neg(), one, r2 }
    }

    pub fn modulus(&self) -> u128 {
        self.q
    }

    /// T·R^(−1) mod q for T = lo + 2^128·hi < q·R (i.e. hi < q).
    #[inline]
    fn redc(&self, lo: u128, hi: u128) -> u128 {
        debug_assert!(hi < self.q);
        let m = lo.wrapping_mul(self.qinv);
        let (mlo, mhi) = mul_wide(m, self.q);
        let (_, carry) = lo.overflowing_add(mlo);
        let (t, c1) = hi.overflowing_add(mhi);
        let (t, c2) = t.overflowing_add(carry as u128);
        if c1 || c2 || t >= self.q {
            t.wrapping_sub(self.q)
        } else {
            t
        }
    }

    /// Product of two values in Montgomery form (each below q).
    #[inline]
    pub fn mul_m(&self, a: u128, b: u128) -> u128 {
        let (lo, hi) = mul_wide(a, b);
        self.redc(lo, hi)
    }

    /// a·R mod q (any a).
    #[inline]
    pub fn to_m(&self, a: u128) -> u128 {
        self.mul_m(a % self.q, self.r2)
    }

    /// The plain residue of a value in Montgomery form.
    #[inline]
    pub fn from_m(&self, a: u128) -> u128 {
        self.redc(a, 0)
    }

    /// Montgomery form of 1.
    pub fn one_m(&self) -> u128 {
        self.one
    }

    /// a·b mod q for any a, b.
    #[inline]
    pub fn mul(&self, a: u128, b: u128) -> u128 {
        self.mul_m(self.mul_m(a % self.q, self.r2), b % self.q)
    }

    /// (lo + 2^128·hi) mod q.
    #[inline]
    pub fn reduce_wide(&self, lo: u128, hi: u128) -> u128 {
        let t = self.redc(lo, hi % self.q);
        self.mul_m(t, self.r2)
    }

    /// a + b mod q for any a, b.
    #[inline]
    pub fn add(&self, a: u128, b: u128) -> u128 {
        add_mod(a % self.q, b % self.q, self.q)
    }

    /// a^e mod q.
    pub fn pow(&self, a: u128, mut e: u128) -> u128 {
        let mut base = self.to_m(a);
        let mut acc = self.one;
        while e > 0 {
            if e & 1 == 1 {
                acc = self.mul_m(acc, base);
            }
            base = self.mul_m(base, base);
            e >>= 1;
        }
        self.from_m(acc)
    }
}

/// A natural number as little-endian 64-bit limbs (no trailing zero limbs). Small and slow: it carries the
/// Round-1 value µ′ (about 300 bits) and the test oracles' exact sums.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Nat(Vec<u64>);

impl Nat {
    pub fn zero() -> Self {
        Nat(Vec::new())
    }

    pub fn from_u128(x: u128) -> Self {
        let mut n = Nat(vec![x as u64, (x >> 64) as u64]);
        n.trim();
        n
    }

    /// lo + 2^128·hi.
    pub fn from_parts(lo: u128, hi: u128) -> Self {
        let mut n = Nat(vec![lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64]);
        n.trim();
        n
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub fn bits(&self) -> usize {
        match self.0.last() {
            None => 0,
            Some(&top) => 64 * (self.0.len() - 1) + (64 - top.leading_zeros() as usize),
        }
    }

    /// self += x·2^(64·at).
    fn add_limbs(&mut self, x: &[u64], at: usize) {
        if self.0.len() < at + x.len() {
            self.0.resize(at + x.len(), 0);
        }
        let mut carry = 0u64;
        let mut i = at;
        for &xi in x {
            let (s, c1) = self.0[i].overflowing_add(xi);
            let (s, c2) = s.overflowing_add(carry);
            self.0[i] = s;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        while carry != 0 {
            if i == self.0.len() {
                self.0.push(0);
            }
            let (s, c) = self.0[i].overflowing_add(carry);
            self.0[i] = s;
            carry = c as u64;
            i += 1;
        }
        self.trim();
    }

    pub fn add_assign(&mut self, x: &Nat) {
        self.add_limbs(&x.0, 0);
    }

    pub fn add_u128(&mut self, x: u128) {
        self.add_limbs(&[x as u64, (x >> 64) as u64], 0);
    }

    /// self + a·b for a, b < 2^128.
    pub fn add_product(&mut self, a: u128, b: u128) {
        let (lo, hi) = mul_wide(a, b);
        self.add_limbs(&[lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64], 0);
    }

    /// self·m for m < 2^128.
    pub fn mul_u128(&self, m: u128) -> Nat {
        let mut out = Nat::zero();
        for (i, &limb) in self.0.iter().enumerate() {
            let (lo, hi) = mul_wide(limb as u128, m);
            out.add_limbs(&[lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64], i);
        }
        out
    }

    /// self·2^k.
    pub fn shl(&self, k: usize) -> Nat {
        if self.is_zero() {
            return Nat::zero();
        }
        let (words, bits) = (k / 64, k % 64);
        let mut out = vec![0u64; words];
        let mut carry = 0u64;
        for &limb in &self.0 {
            out.push((limb << bits) | carry);
            carry = if bits == 0 { 0 } else { limb >> (64 - bits) };
        }
        out.push(carry);
        let mut n = Nat(out);
        n.trim();
        n
    }

    /// self mod q (q odd, below 2^128), by Horner over the limbs.
    pub fn rem(&self, m: &Mont) -> u128 {
        let mut acc = 0u128;
        for &limb in self.0.iter().rev() {
            // acc·2^64 + limb < 2^192: (lo, hi) = (acc << 64 | limb, acc >> 64).
            acc = m.reduce_wide((acc << 64) | limb as u128, acc >> 64);
        }
        acc
    }

    /// The 128-bit limbs, little-endian, padded to `n` limbs; `None` if the value needs more.
    pub fn to_u128s(&self, n: usize) -> Option<Vec<u128>> {
        if self.bits() > 128 * n {
            return None;
        }
        Some(
            (0..n)
                .map(|i| {
                    let w = |j: usize| self.0.get(j).copied().unwrap_or(0) as u128;
                    w(2 * i) | (w(2 * i + 1) << 64)
                })
                .collect(),
        )
    }

    pub fn from_u128s(limbs: &[u128]) -> Nat {
        let mut n = Nat(limbs.iter().flat_map(|&x| [x as u64, (x >> 64) as u64]).collect());
        n.trim();
        n
    }
}

impl PartialOrd for Nat {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Nat {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.len().cmp(&other.0.len()).then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}
