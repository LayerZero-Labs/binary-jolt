// SPDX-License-Identifier: MIT OR Apache-2.0
//! The prime field of the zerocheck and what the protocol needs on top of `jolt-algebra`'s `Fp128`.
//!
//! F_p with p = 2^128 − 2^32 + 22537 (Akita's fp128, `jolt_algebra::Prime128OffsetA7F7`, offset
//! C = 2^128 − p = 0xFFFF_A7F7). Elements are canonical two-limb words; a product is reduced by two
//! Solinas folds through 2^128 ≡ C. `jolt-algebra` multiplies with BMI2/ADX assembly on x86-64 (the
//! A7F7 kernel), with assembly on AArch64, and in portable Rust elsewhere (feature `asm`).
//!
//! This module adds:
//! - [`Acc`]: unreduced sums of products (one reduction per sum, not per term);
//! - eq tables and eq evaluations over F_p;
//! - the transcript codec ([`FpProver`], [`FpVerifier`]): F_p messages travel as K words holding the
//!   canonical residue (the verifier rejects a word ≥ p), and F_p challenges are K challenges
//!   rejection-sampled into [0, p);
//! - [`grind_bits_fp`], the proof-of-work rule for an F_p challenge site.

use crate::protocol::{DrawField, Error, ProverTr, Result, VerifierTr, K};
use jolt_algebra::{Field, Fp128ProductAccum, One, Ring, Unreduced, Zero};

/// The zerocheck field F_p.
pub type Fp = jolt_algebra::Prime128OffsetA7F7;

/// The modulus p = 2^128 − 2^32 + 22537.
pub const P: u128 = u128::MAX - 0xFFFF_A7F7 + 1;

#[inline(always)]
pub fn zero() -> Fp {
    Fp::zero()
}

#[inline(always)]
pub fn one() -> Fp {
    Fp::one()
}

/// The residue of a 64-bit integer.
#[inline(always)]
pub fn fp(v: u64) -> Fp {
    Fp::from_u64(v)
}

/// The residue of a signed integer.
#[inline(always)]
pub fn fp_i(v: i128) -> Fp {
    Fp::from_i128(v)
}

/// The residue of an unsigned 128-bit integer.
#[inline(always)]
pub fn fp_u(v: u128) -> Fp {
    Fp::from_u128(v)
}

/// The canonical residue in [0, p).
#[inline(always)]
pub fn canon(v: Fp) -> u128 {
    v.to_canonical_u128()
}

/// x · 2^e for 0 ≤ e ≤ 64: a shift into three limbs and one Solinas fold (no 128×128 product).
#[inline(always)]
pub fn mul_pow2(x: Fp, e: u32) -> Fp {
    debug_assert!(e <= 64);
    let [x0, x1] = x.to_limbs();
    let limbs = if e == 0 {
        [x0, x1, 0]
    } else if e == 64 {
        [0, x0, x1]
    } else {
        [x0 << e, (x0 >> (64 - e)) | (x1 << e), x1 >> (64 - e)]
    };
    Fp::solinas_reduce(&limbs)
}

/// x · n for a 64-bit integer n (one 64×128 product and one Solinas fold).
#[inline(always)]
pub fn mul_u64(x: Fp, n: u64) -> Fp {
    Fp::solinas_reduce(&x.mul_wide_u64(n))
}

/// 2^e mod p.
pub fn pow2(e: u32) -> Fp {
    if e < 128 {
        fp_u(1u128 << e)
    } else {
        fp_u(1u128 << 127) * fp_u(1u128 << (e - 127))
    }
}

/// An unreduced sum of F_p products: four 128-bit slots holding the limbs of the 256-bit
/// products, reduced once by [`Acc::reduce`]. Up to 2^64 − 1 terms (each slot grows by < 2^64 per
/// term; `jolt-algebra`'s `reduce_product` bound).
#[derive(Clone, Copy, Debug, Default)]
pub struct Acc(pub [u128; 4]);

impl Acc {
    /// self += a · b.
    #[inline(always)]
    pub fn fmadd(&mut self, a: Fp, b: Fp) {
        let [r0, r1, r2, r3] = a.mul_wide(b);
        self.0[0] += r0 as u128;
        self.0[1] += r1 as u128;
        self.0[2] += r2 as u128;
        self.0[3] += r3 as u128;
    }

    /// self += a · b for a 64-bit integer b.
    #[inline(always)]
    pub fn fmadd_u64(&mut self, a: Fp, b: u64) {
        let [r0, r1, r2] = a.mul_wide_u64(b);
        self.0[0] += r0 as u128;
        self.0[1] += r1 as u128;
        self.0[2] += r2 as u128;
    }

    /// self += a · b for a 128-bit integer b.
    #[inline(always)]
    pub fn fmadd_u128(&mut self, a: Fp, b: u128) {
        let [r0, r1, r2, r3] = a.mul_wide_u128(b);
        self.0[0] += r0 as u128;
        self.0[1] += r1 as u128;
        self.0[2] += r2 as u128;
        self.0[3] += r3 as u128;
    }

    /// self += a · bit (bit ∈ {0, 1}), without a branch.
    #[inline(always)]
    pub fn add_bit(&mut self, a: Fp, bit: u64) {
        let mask = 0u64.wrapping_sub(bit & 1);
        let [l0, l1] = a.to_limbs();
        self.0[0] += (l0 & mask) as u128;
        self.0[1] += (l1 & mask) as u128;
    }

    /// self += a.
    #[inline(always)]
    pub fn add(&mut self, a: Fp) {
        let [l0, l1] = a.to_limbs();
        self.0[0] += l0 as u128;
        self.0[1] += l1 as u128;
    }

    #[inline(always)]
    pub fn merge(&mut self, o: &Acc) {
        for i in 0..4 {
            self.0[i] += o.0[i];
        }
    }

    #[inline(always)]
    pub fn reduce(&self) -> Fp {
        Fp::reduce_product(Fp128ProductAccum(self.0))
    }
}

/// eq(r, x) for every x ∈ {0,1}^|r|, low variable first: bit i of x pairs with r[i].
pub fn eq_table(r: &[Fp]) -> Vec<Fp> {
    let mut t = Vec::with_capacity(1 << r.len());
    t.push(one());
    for &ri in r {
        let n = t.len();
        t.resize(2 * n, zero());
        let (lo, hi) = t.split_at_mut(n);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            *b = *a * ri;
            *a -= *b;
        }
    }
    t
}

/// eq(a, b) = Π (a_i b_i + (1 − a_i)(1 − b_i)).
pub fn eq_eval(a: &[Fp], b: &[Fp]) -> Fp {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(one(), |acc, (&x, &y)| acc * eq1(x, y))
}

/// eq for one variable: τ r + (1 − τ)(1 − r) = 1 − τ − r + 2 τ r.
#[inline]
pub fn eq1(tau: Fp, r: Fp) -> Fp {
    let tr = tau * r;
    one() - tau - r + tr + tr
}

/// Multilinear evaluation of a table indexed low variable first (test oracle and verifier helper).
pub fn mle(table: &[Fp], point: &[Fp]) -> Fp {
    assert_eq!(table.len(), 1 << point.len());
    let mut t = table.to_vec();
    for &r in point {
        let half = t.len() / 2;
        for j in 0..half {
            t[j] = t[2 * j] + r * (t[2 * j + 1] - t[2 * j]);
        }
        t.truncate(half);
    }
    t[0]
}

/// The inverse of a nonzero element.
pub fn inv(v: Fp) -> Option<Fp> {
    v.inverse()
}

#[inline]
fn to_k(v: Fp) -> K {
    K::from_raw(canon(v))
}

#[inline]
fn from_k(k: K) -> Option<Fp> {
    let raw = k.to_raw();
    (raw < P).then(|| fp_u(raw))
}

/// Prover side of the F_p codec, on any K transcript.
pub trait FpProver {
    /// Send F_p elements: one 16-byte word each, the canonical residue.
    fn send_fp(&mut self, v: &[Fp]);
    /// One uniform F_p challenge: K challenges until one is below p (each K challenge is a uniform
    /// 128-bit word, so the result is exactly uniform on F_p; a draw is rejected with probability
    /// C/2^128 < 2^-96).
    fn challenge_fp(&mut self) -> Fp;
    /// n uniform F_p challenges from one squeeze of n K challenges, each rejected entry redrawn
    /// alone, in order.
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp>;
}

impl<T: ProverTr + ?Sized> FpProver for T {
    fn send_fp(&mut self, v: &[Fp]) {
        let ks: Vec<K> = v.iter().map(|&x| to_k(x)).collect();
        self.send(&ks);
    }
    fn challenge_fp(&mut self) -> Fp {
        loop {
            if let Some(v) = from_k(self.challenge()) {
                return v;
            }
        }
    }
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp> {
        let ks = self.challenges(n);
        ks.into_iter().map(|k| from_k(k).unwrap_or_else(|| self.challenge_fp())).collect()
    }
}

/// Verifier side of the F_p codec.
pub trait FpVerifier {
    /// Read n F_p elements; a word ≥ p is a malformed proof.
    fn recv_fp(&mut self, n: usize) -> Result<Vec<Fp>>;
    fn challenge_fp(&mut self) -> Fp;
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp>;
}

impl<T: VerifierTr + ?Sized> FpVerifier for T {
    fn recv_fp(&mut self, n: usize) -> Result<Vec<Fp>> {
        self.recv(n)?.into_iter().map(|k| from_k(k).ok_or(Error::Decode("non-canonical F_p element"))).collect()
    }
    fn challenge_fp(&mut self) -> Fp {
        loop {
            self.observe_draw(DrawField::Fp, 1);
            if let Some(v) = from_k(self.challenge()) {
                return v;
            }
        }
    }
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp> {
        if n > 0 {
            self.observe_draw(DrawField::Fp, n);
        }
        let ks = self.challenges(n);
        ks.into_iter().map(|k| from_k(k).unwrap_or_else(|| self.challenge_fp())).collect()
    }
}

/// Grinding bits for an F_p challenge site of interactive loss `loss`: the least b with
/// p · 2^b ≥ loss · 2^128 (`grind_bits_for_loss` with |C| = p). Because p < 2^128 this is
/// ⌈log2 L⌉ when L is not a power of two and log2 L + 1 when it is (L = 1 needs 1 bit, L = 4 needs
/// 3): the "+1 bit at power-of-two loss sites" of the study (§4.4).
pub fn grind_bits_fp(loss: u64) -> u32 {
    let set = jolt_transcript::ChallengeSetSize::field_order(P, 1).expect("p >= 2");
    jolt_transcript::grind_bits_for_loss(loss, set, 128).expect("attainable grinding")
}
