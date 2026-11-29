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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulus_matches_jolt_algebra() {
        assert_eq!(Fp::MODULUS_LIMBS, [P as u64, (P >> 64) as u64]);
        assert_eq!(P, (1u128 << 127) - (1u128 << 32) + 22537 + (1u128 << 127));
        assert_eq!(canon(fp_u(P)), 0);
        assert_eq!(canon(fp_u(P - 1) + one()), 0);
    }

    #[test]
    fn grinding_rule_adds_a_bit_at_powers_of_two() {
        for (loss, bits) in [(1, 1), (2, 2), (3, 2), (4, 3), (5, 3), (7, 3), (8, 4), (22, 5), (23, 5), (32, 6), (33, 6)] {
            assert_eq!(grind_bits_fp(loss), bits, "loss {loss}");
        }
        // Every rate L / (p · 2^b) is at most 2^-128, and b − 1 bits would not do.
        // L · 2^128 <= p · 2^b  <=>  L · 2^(128 − b) <= p, false whenever L >= 2^b.
        let meets = |loss: u64, b: u32| (loss as u128) >> b == 0 && (loss as u128) << (128 - b) <= P;
        for loss in 1u64..=4096 {
            let b = grind_bits_fp(loss);
            assert!(meets(loss, b), "loss {loss} bits {b}");
            assert!(b == 0 || !meets(loss, b - 1), "loss {loss}: {} bits would suffice", b - 1);
        }
    }

    /// The observer hook (`VerifierTr::observe_draw`): the F_p codec announces each F_p draw with its element count
    /// right before its K draw(s); a K draw is not announced; observing changes no challenge.
    #[test]
    fn the_f_p_codec_announces_its_draws() {
        use crate::protocol::jt;
        struct Seen<V> {
            inner: V,
            log: Vec<(Option<DrawField>, usize)>,
            pending: Option<(DrawField, usize)>,
        }
        impl<V: VerifierTr> VerifierTr for Seen<V> {
            fn recv(&mut self, n: usize) -> Result<Vec<K>> {
                self.inner.recv(n)
            }
            fn challenge(&mut self) -> K {
                self.log.push((self.pending.take().map(|p| p.0), 1));
                self.inner.challenge()
            }
            fn challenges(&mut self, n: usize) -> Vec<K> {
                let field = self.pending.take().map(|(f, m)| {
                    assert_eq!(m, n);
                    f
                });
                self.log.push((field, n));
                self.inner.challenges(n)
            }
            fn check_grind(&mut self, bits: u32) -> Result<()> {
                self.inner.check_grind(bits)
            }
            fn observe_draw(&mut self, field: DrawField, elements: usize) {
                assert!(self.pending.is_none());
                self.pending = Some((field, elements));
            }
        }
        let draw = |v: &mut dyn VerifierTr| (v.challenge(), v.challenges_fp(3), v.challenges(2), v.challenge_fp());
        let mut seen = Seen { inner: jt::verifier(b"observer", &[]), log: Vec::new(), pending: None };
        let observed = draw(&mut seen);
        assert_eq!(observed, draw(&mut jt::verifier(b"observer", &[])));
        assert_eq!(seen.log, [(None, 1), (Some(DrawField::Fp), 3), (None, 2), (Some(DrawField::Fp), 1)]);
    }

    /// The announcement covers a rejection redraw: a K draw at or above p is drawn again, and each
    /// draw of `challenge_fp` is announced as one F_p element; `challenges_fp(n)` announces n, then each redraw.
    #[test]
    fn a_rejected_draw_is_announced_again() {
        #[derive(Debug, PartialEq)]
        enum Ev {
            Announce(DrawField, usize),
            Draw,
        }
        struct Queue {
            ks: std::collections::VecDeque<K>,
            log: Vec<Ev>,
        }
        impl VerifierTr for Queue {
            fn recv(&mut self, _n: usize) -> Result<Vec<K>> {
                Ok(Vec::new())
            }
            fn challenge(&mut self) -> K {
                self.log.push(Ev::Draw);
                self.ks.pop_front().expect("a queued challenge")
            }
            fn check_grind(&mut self, _bits: u32) -> Result<()> {
                Ok(())
            }
            fn observe_draw(&mut self, field: DrawField, elements: usize) {
                self.log.push(Ev::Announce(field, elements));
            }
        }
        let above_p = K::from_raw(u128::MAX);
        assert!(from_k(above_p).is_none());
        let mut q = Queue { ks: [above_p, K::from_raw(7)].into(), log: Vec::new() };
        assert_eq!(canon(q.challenge_fp()), 7);
        assert_eq!(q.log, [Ev::Announce(DrawField::Fp, 1), Ev::Draw, Ev::Announce(DrawField::Fp, 1), Ev::Draw]);
        let mut q = Queue { ks: [above_p, K::from_raw(5), K::from_raw(9)].into(), log: Vec::new() };
        assert_eq!(q.challenges_fp(2).into_iter().map(canon).collect::<Vec<_>>(), [9, 5]);
        assert_eq!(q.log, [Ev::Announce(DrawField::Fp, 2), Ev::Draw, Ev::Draw, Ev::Announce(DrawField::Fp, 1), Ev::Draw]);
    }

    #[test]
    fn acc_matches_field_arithmetic() {
        let mut rng = crate::protocol::TestRng(5);
        let mut acc = Acc::default();
        let mut direct = zero();
        for _ in 0..1000 {
            let a = fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128);
            let b = fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128);
            acc.fmadd(a, b);
            acc.add(a);
            direct += a * b + a;
        }
        assert_eq!(acc.reduce(), direct);
    }

    #[test]
    fn small_integer_accumulation_matches_field_arithmetic() {
        let mut rng = crate::protocol::TestRng(9);
        let mut acc = Acc::default();
        let mut direct = zero();
        for i in 0..3000u64 {
            let a = fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128);
            let (w, b) = (rng.next_u64(), (rng.next_u64() as u128) << 64 | rng.next_u64() as u128);
            acc.fmadd_u64(a, w);
            acc.fmadd_u128(a, b);
            acc.add_bit(a, i & 1);
            direct += a * fp(w) + a * fp_u(b) + if i & 1 == 1 { a } else { zero() };
        }
        acc.fmadd_u128(one(), u128::MAX);
        direct += fp_u(u128::MAX);
        assert_eq!(acc.reduce(), direct);
    }

    #[test]
    fn shifts_and_small_products_match_multiplication() {
        let mut rng = crate::protocol::TestRng(17);
        let edge = [zero(), one(), fp_u(P - 1), fp_u(u128::MAX >> 1), fp_u(1u128 << 127)];
        for i in 0..2000 {
            let x = if i < edge.len() { edge[i] } else { fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128) };
            for e in 0..=64 {
                assert_eq!(mul_pow2(x, e), x * pow2(e), "x·2^{e}");
            }
            let n = if i % 3 == 0 { u64::MAX } else { rng.next_u64() };
            assert_eq!(mul_u64(x, n), x * fp(n));
        }
    }

    #[test]
    fn eq_table_and_mle_agree() {
        let r: Vec<Fp> = (0..5).map(|i| fp(3 + 7 * i)).collect();
        let t = eq_table(&r);
        for (x, &tx) in t.iter().enumerate() {
            let pt: Vec<Fp> = (0..5).map(|i| fp(((x >> i) & 1) as u64)).collect();
            assert_eq!(tx, eq_eval(&r, &pt));
        }
        let vals: Vec<Fp> = (0..32).map(|i| fp(i * i + 1)).collect();
        let direct = vals.iter().zip(&t).fold(zero(), |a, (&v, &e)| a + v * e);
        assert_eq!(mle(&vals, &r), direct);
    }

    #[test]
    fn codec_round_trips_and_rejects_non_canonical_words() {
        use crate::protocol::jt;
        let vals = [zero(), one(), fp_u(P - 1), fp(12345)];
        let mut p = jt::prover(b"fp-codec");
        p.send_fp(&vals);
        let c1 = p.challenges_fp(3);
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"fp-codec", &narg);
        assert_eq!(v.recv_fp(4).unwrap(), vals);
        assert_eq!(v.challenges_fp(3), c1);
        v.finish().unwrap();
        // A word equal to p is not a residue.
        let mut p = jt::prover(b"fp-codec");
        p.send(&[K::from_raw(P)]);
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"fp-codec", &narg);
        assert_eq!(v.recv_fp(1), Err(Error::Decode("non-canonical F_p element")));
    }
}
