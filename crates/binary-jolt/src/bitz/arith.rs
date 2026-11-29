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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    /// x mod q by shift-subtract long division (no u128 `%`, no floating point): the independent oracle.
    fn rem_long_division(x: u128, q: u128) -> u128 {
        let mut r = 0u128;
        for i in (0..128).rev() {
            let carry = r >> 127;
            r = (r << 1) | ((x >> i) & 1);
            if carry == 1 || r >= q {
                r = r.wrapping_sub(q);
            }
        }
        r
    }

    /// The fast path's quotient estimate, as [`RemQ::rem`] computes it.
    fn estimate(x: u128, q: u128) -> u128 {
        (((x >> 64) as u64) as f64 * (2f64.powi(64) / q as f64)) as u64 as u128
    }

    /// Moduli that stress the f64 conversions: q at an f64 tie (rounds to even), just above and below one, at the top
    /// of a binade (rounds up to the next power of two), the fast range's ends, plain-path moduli, real q′ of
    /// `prime::round1_params` for t = 6..23, and random fast-path moduli of every bit length.
    fn remainder_moduli(rng: &mut TestRng) -> Vec<u128> {
        let mut out = vec![1u128, 2, 3, 5, (1 << 64) + 13, (1 << 88) - 1, 1 << 125, (1 << 125) + 1, (1 << 127) - 1, u128::MAX];
        for k in 88..125u32 {
            let (p, h) = (1u128 << k, 1u128 << (k - 53));
            for q in [p, p + 1, p + h, p + h + 1, p + h - 1, p + 3 * h, (p << 1) - h, (p << 1) - h - 1, (p << 1) - 1, p + (p >> 1) + h] {
                if q < (1 << 125) {
                    out.push(q);
                }
            }
        }
        for t in 6..=23usize {
            for log_bits in [t, t + 1, 30, 31, 36, 39, 40] {
                if log_bits >= t && log_bits <= 40 {
                    let r1 = crate::bitz::prime::round1_params(t, log_bits, 128);
                    for _ in 0..3 {
                        out.push(crate::bitz::prime::sample_prime(wide(rng), r1.a, r1.b).unwrap().q);
                    }
                }
            }
        }
        for _ in 0..200 {
            let bits = 88 + (rng.next_u64() % 37) as u32;
            out.push((1u128 << bits) | (wide(rng) & ((1u128 << bits) - 1)));
        }
        out
    }

    /// x values for one modulus: around every multiple the estimate can land on (± 0, 1, 2, q/2), the multiple's 2^64
    /// block with x mod 2^64 at 0 and at 2^64 − 1 (the term the estimate ignores), the ends of the u128 range, and
    /// random values of every width.
    fn remainder_inputs(q: u128, rng: &mut TestRng) -> Vec<u128> {
        let mut xs = vec![0u128, 1, q - 1, q, q.wrapping_add(1), u128::MAX, u128::MAX - 1, 1 << 127, (1 << 127) - 1, (1 << 64) - 1, 1 << 64];
        let kmax = u128::MAX / q;
        let mut ks: Vec<u128> = vec![0, 1, 2, 3, kmax, kmax - 1, kmax / 2, kmax.saturating_sub(2)];
        for j in 0..=(128 - q.leading_zeros()).min(127) {
            let p = 1u128 << j;
            ks.extend([p, p - 1, p + 1]);
        }
        ks.extend((0..64).map(|_| kmax.checked_add(1).map_or(wide(rng), |m| wide(rng) % m)));
        for k in ks.into_iter().filter(|&k| k <= kmax) {
            let base = k * q;
            xs.extend([0u128, 1, 2, q / 2, q.saturating_sub(2), q - 1].iter().filter_map(|&r| base.checked_add(r)));
            if base > 0 {
                xs.push(base - 1);
            }
            let hi = base >> 64;
            xs.extend([(hi << 64) | u64::MAX as u128, hi << 64]);
            if let Some(x) = ((hi + 1) << 64).checked_sub(1) {
                xs.push(x);
            }
        }
        for w in [1u32, 63, 64, 65, 88, 100, 105, 120, 126, 127, 128] {
            xs.extend((0..8).map(|_| if w == 128 { wide(rng) } else { wide(rng) & ((1u128 << w) - 1) }));
        }
        xs
    }

    /// [`RemQ`] equals a long division for every modulus class and adversarial input, and on the fast path the f64
    /// estimate is within one of ⌊x/q⌋ (the proof's claim), with both corrections exercised.
    #[test]
    fn estimated_remainder_matches_long_division() {
        let mut rng = TestRng(0x0060_17e3);
        let (mut below, mut above) = (0u64, 0u64);
        for q in remainder_moduli(&mut rng) {
            let r = RemQ::new(q);
            let fast = r.inv != 0.0;
            assert_eq!(fast, q >> 88 != 0 && q >> 125 == 0, "q {q}");
            for x in remainder_inputs(q, &mut rng) {
                let want = rem_long_division(x, q);
                assert_eq!(r.rem(x), want, "x {x} q {q}");
                if fast {
                    let (est, quo) = (estimate(x, q), x / q);
                    assert!(est + 1 >= quo && est <= quo + 1, "estimate {est} against the quotient {quo}: x {x} q {q}");
                    below += (est < quo) as u64;
                    above += (est > quo) as u64;
                }
            }
        }
        assert!(below > 0 && above > 0, "both corrections exercised ({below} below, {above} above)");
    }

    /// a·b mod q by doubling, the slow oracle.
    fn mulmod_slow(a: u128, b: u128, q: u128) -> u128 {
        let (mut acc, mut x, mut e) = (0u128, a % q, b % q);
        while e > 0 {
            if e & 1 == 1 {
                acc = add_mod(acc, x, q);
            }
            x = add_mod(x, x, q);
            e >>= 1;
        }
        acc
    }

    fn wide(rng: &mut TestRng) -> u128 {
        ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128
    }

    #[test]
    fn fp128_is_the_solinas_prime() {
        assert_eq!(FP128, (u128::MAX - (1u128 << 32) + 1) + 22537);
        assert_eq!(FP128 % 2, 1);
        assert_eq!(FP128 >> 96, 0xFFFF_FFFF);
    }

    #[test]
    fn wide_products_match_split_arithmetic() {
        let mut rng = TestRng(3);
        for _ in 0..2000 {
            let (a, b) = (wide(&mut rng), wide(&mut rng));
            let (lo, hi) = mul_wide(a, b);
            assert_eq!(lo, a.wrapping_mul(b));
            // The four 64 × 64 partial products, shifted and added as naturals.
            let (a0, a1, b0, b1) = (a as u64 as u128, a >> 64, b as u64 as u128, b >> 64);
            let mut n = Nat::from_u128(a0 * b0);
            n.add_assign(&Nat::from_u128(a0 * b1).shl(64));
            n.add_assign(&Nat::from_u128(a1 * b0).shl(64));
            n.add_assign(&Nat::from_u128(a1 * b1).shl(128));
            assert_eq!(n, Nat::from_parts(lo, hi));
        }
        assert_eq!(mul_wide(u128::MAX, u128::MAX), (1, u128::MAX - 1));
    }

    #[test]
    fn montgomery_matches_the_slow_oracle() {
        let mut rng = TestRng(5);
        for q in [3u128, 5, 17, (1 << 61) - 1, FP128, u128::MAX, (1u128 << 127) + 45, (1u128 << 113) - 199] {
            let m = Mont::new(q);
            for _ in 0..200 {
                let (a, b) = (wide(&mut rng), wide(&mut rng));
                assert_eq!(m.mul(a, b), mulmod_slow(a, b, q), "q {q}");
                let (lo, hi) = (wide(&mut rng), wide(&mut rng));
                // (lo + 2^128 hi) mod q = lo mod q + (hi mod q)(2^128 mod q).
                let r128 = (u128::MAX % q + 1) % q;
                let want = add_mod(lo % q, mulmod_slow(hi, r128, q), q);
                assert_eq!(m.reduce_wide(lo, hi), want, "q {q}");
                assert_eq!(m.from_m(m.to_m(a)), a % q);
            }
            assert_eq!(m.pow(2, 10), mulmod_slow(1024, 1, q));
            if q > 3 {
                // Fermat on primes.
                if [5u128, 17, (1 << 61) - 1, FP128].contains(&q) {
                    assert_eq!(m.pow(7, q - 1), 1, "q {q}");
                }
            }
        }
    }

    #[test]
    fn naturals_add_multiply_and_reduce() {
        let mut rng = TestRng(7);
        let q = FP128;
        let m = Mont::new(q);
        let mut n = Nat::zero();
        let mut want = 0u128;
        for _ in 0..300 {
            let (a, b) = (wide(&mut rng), wide(&mut rng));
            n.add_product(a, b);
            want = add_mod(want, mulmod_slow(a, b, q), q);
        }
        assert_eq!(n.rem(&m), want);
        assert!(n.bits() > 256 && n.bits() <= 265);
        let limbs = n.to_u128s(3).unwrap();
        assert_eq!(Nat::from_u128s(&limbs), n);
        assert!(n.to_u128s(2).is_none());
        assert_eq!(Nat::from_u128(5).shl(130), Nat::from_parts(0, 20));
        assert!(Nat::from_u128(5) < Nat::from_parts(0, 1));
        assert_eq!(Nat::from_u128(u128::MAX).mul_u128(2), Nat::from_parts(u128::MAX - 1, 1));
    }
}
