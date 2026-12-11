// SPDX-License-Identifier: MIT OR Apache-2.0
//! BitZ's Method 2 (ePrint 2026/2141, Remark A.1; bitz.md M18): the exponent step on the claim's own row weights,
//! without Round 1's projection.
//!
//! **Why it works.** The row weights γ_b = u1[b] are residues below q < 2^128 − 1 = ord(g), so the exact fold
//! F_c = Σ_b γ_b·bit(b, c) lies in [0, (q − 1)·ℓ₁] but may exceed 2^128. The grand product with A_b = g^(γ_b) proves
//! F_c modulo 2^128 − 1 only. A second batch with A′_b = g^(γ_b mod ℓ₁) proves m_c = Σ_b (γ_b mod ℓ₁)·bit(b, c), an
//! integer below ℓ₁² < 2^128 − 1, so exactly; the verifier builds m_c = (F_c mod ℓ₁) + a_c·ℓ₁ from the sent digit
//! a_c < ℓ₁, so F_c ≡ m_c ≡ (true fold) modulo ℓ₁. As ℓ₁ = 2^t is coprime to 2^128 − 1, the two congruences give the
//! true fold modulo ℓ₁·(2^128 − 1) > (q − 1)·ℓ₁, so F_c is the true fold (both are range-checked naturals). The claim
//! then follows from Σ_c u2[c]·F_c ≡ µ (mod q) with no fingerprinting error: no µ′, no seed, no prime, no grinding
//! before the exponent step.
//!
//! **Messages.** The folds: F_c mod 2^128 (one K each), then per pair of columns one K word of four 32-bit fields
//! (⌊F_c / 2^128⌋, a_c, ⌊F_(c+1) / 2^128⌋, a_(c+1)), each below ℓ₁ (so t ≤ [`T_MAX`]); with one column, the upper
//! half is zero.
//!
//! **The two trees as one.** The GKR runs on the stacked matrix of 2^(t+1) rows (the bits twice; images A, then A′):
//! its level t holds the two batches of roots, R(c) at y = 0 and R′(c) at y = 1. The verifier draws ζ ∈ K^s and the
//! tree selector η (loss s + 1, grinding ⌈log₂(s + 1)⌉) and the GKR starts from the claim
//! Ṽ_t(η, ζ) = Σ_c eq(ζ, c)·((1 + η)·R(c) + η·R′(c)) on layer t − 1 of the stacked tree: t layers of one more in-tree
//! variable than Round 1's. At the leaves (α_b ‖ η′ ‖ α_c) the stacked bits do not depend on η′, so the post-GKR
//! sumcheck is Round 1's on the t row variables with the mixed images Ã_b = (1 + η′)·A_b + η′·A′_b
//! ([`super::LazyImages::mixed`]), and its output claim is on the committed bits.

use super::arith::{mul_wide, Mont};
use super::bits::BitMatrix;
use super::expo::Comb;
use super::fold;
use super::gkr::{self, LevelClaim};
use super::{forest, reduce, root_value, BitClaim, LazyImages, LinearClaim, Params, ProveTimes, Q};
use crate::pow::ParGrind;
use crate::protocol::{Error, Result, VerifierTr, K};
use rayon::prelude::*;
use std::time::Instant;

/// The largest t: a fold's high part ⌊F_c / 2^128⌋ < ℓ₁ and its digit a_c < ℓ₁ each take a 32-bit field.
pub const T_MAX: usize = 32;

/// A column's fold message: F_c = lo + 2^128·hi and the ℓ₁-digit a_c of m_c = (F_c mod ℓ₁) + a_c·ℓ₁.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fold {
    pub lo: u128,
    pub hi: u128,
    pub a: u128,
}

impl Fold {
    /// m_c from the message: (F_c mod ℓ₁) + a_c·ℓ₁.
    pub fn small(&self, t: usize) -> u128 {
        (self.lo & ((1u128 << t) - 1)) | (self.a << t)
    }

    /// F_c mod (2^128 − 1), the exponent of R(c) (g has order 2^128 − 1).
    pub fn exponent(&self) -> u128 {
        let (x, carry) = self.lo.overflowing_add(self.hi);
        x + carry as u128
    }
}

/// K words of the fold message for 2^s columns.
pub fn message_len(s: usize) -> usize {
    (1usize << s) + (1usize << s).div_ceil(2)
}

pub fn encode(folds: &[Fold]) -> Vec<K> {
    let mut out: Vec<K> = folds.iter().map(|f| K::from_raw(f.lo)).collect();
    out.extend(folds.chunks(2).map(|pair| {
        let word = pair.iter().enumerate().fold(0u128, |w, (i, f)| w | (f.hi | f.a << 32) << (64 * i));
        K::from_raw(word)
    }));
    out
}

/// The folds of a message, or a rejection unless every 32-bit field is below 2^t and an unused half is zero.
pub fn decode(v: &[K], s: usize, t: usize) -> Result<Vec<Fold>> {
    let n = 1usize << s;
    assert_eq!(v.len(), message_len(s));
    let field = |w: u128, i: usize| (w >> (32 * i)) & 0xffff_ffff;
    let mut out = Vec::with_capacity(n);
    for c in 0..n {
        let w = v[n + c / 2].to_raw() >> (64 * (c % 2));
        let (hi, a) = (field(w, 0), field(w, 1));
        if hi >> t != 0 || a >> t != 0 {
            return Err(Error::Reject("bitz method 2: fold field out of range"));
        }
        out.push(Fold { lo: v[c].to_raw(), hi, a });
    }
    if n % 2 == 1 && v[n + n / 2].to_raw() >> 64 != 0 {
        return Err(Error::Reject("bitz method 2: nonzero padding"));
    }
    Ok(out)
}

/// The honest folds of the claim's row weights.
pub fn folds(bits: &BitMatrix, rows: &[u128]) -> Vec<Fold> {
    let t = bits.log_rows();
    let mask = (1u64 << t) - 1;
    let low: Vec<[u64; 1]> = rows.par_iter().with_min_len(1 << 12).map(|&x| [x as u64 & mask]).collect();
    let small = fold::fold_lanes::<1>(bits, &low);
    fold::exact_folds(bits, rows).into_iter().zip(small).map(|((lo, hi), [m])| Fold { lo, hi, a: m >> t }).collect()
}

/// The stacked matrix of the two trees: the bits, then the bits again (word-major storage, so a concatenation).
fn stacked(bits: &BitMatrix) -> BitMatrix {
    let mut words = Vec::with_capacity(2 * bits.words().len());
    words.extend_from_slice(bits.words());
    words.extend_from_slice(bits.words());
    BitMatrix::from_words(bits.log_rows() + 1, bits.log_cols(), words)
}

/// The GKR's starting claim from the two batches of roots and (ζ ‖ η).
fn start_claim(roots: &[K], roots2: &[K], challenges: Vec<K>) -> LevelClaim {
    let (zeta, eta) = (challenges[..challenges.len() - 1].to_vec(), challenges[challenges.len() - 1]);
    let (r, r2) = (root_value(&zeta, roots), root_value(&zeta, roots2));
    LevelClaim { point_y: vec![eta], point_c: zeta, value: r + eta * (r + r2) }
}

/// The two trees' roots: R(c) = g^(F_c mod (2^128 − 1)) and R′(c) = g^(m_c).
fn roots(folds: &[Fold], t: usize) -> (Vec<K>, Vec<K>) {
    let comb = Comb::generator();
    let e: Vec<u128> = folds.iter().map(Fold::exponent).collect();
    let m: Vec<u128> = folds.iter().map(|f| f.small(t)).collect();
    (comb.pows(&e), comb.pows(&m))
}

/// Method 2's prover (called by [`super::prove`] after its checks).
pub fn prove<P: ParGrind>(tr: &mut P, p: &Params, claim: &LinearClaim, bits: &BitMatrix) -> Result<(BitClaim, ProveTimes)> {
    let mut times = ProveTimes::default();
    let t0 = Instant::now();
    let honest = folds(bits, &claim.rows);
    times.fold = t0.elapsed().as_secs_f64();
    #[cfg(test)]
    let sent = forge::folds(&honest);
    #[cfg(not(test))]
    let sent = honest;
    tr.send(&encode(&sent));
    let t0 = Instant::now();
    let comb = Comb::generator();
    let mask = (1u128 << p.t) - 1;
    let low: Vec<u128> = claim.rows.par_iter().with_min_len(1 << 12).map(|&x| x & mask).collect();
    let mut images = comb.pows_below(&claim.rows, super::bits_of(Q));
    images.extend(comb.pows_below(&low, p.t as u32));
    let (r, r2) = roots(&sent, p.t);
    times.images = t0.elapsed().as_secs_f64();
    tr.grind(p.zeta_grind());
    let root = start_claim(&r, &r2, tr.challenges(p.root_vars()));
    let t0 = Instant::now();
    let tall = stacked(bits);
    let mut leaf = forest::Prover::new(&tall, &images, p.mat_log).prove(tr, root, &mut times.gkr_parts)?;
    drop(tall);
    times.gkr = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let eta = leaf.point_y.pop().expect("the stacked tree's top row coordinate");
    let (a, a2) = images.split_at(1 << p.t);
    let mixed: Vec<K> = a.par_iter().zip(a2.par_iter()).with_min_len(1 << 12).map(|(&x, &y)| x + eta * (x + y)).collect();
    drop(images);
    let out = reduce::prove(tr, bits, &mixed, &leaf, p.post_grind)?;
    times.reduce = t0.elapsed().as_secs_f64();
    Ok((out, times))
}

/// Method 2's verifier (called by [`super::verify`] after its checks).
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, p: &Params, claim: &LinearClaim) -> Result<BitClaim> {
    let folds = decode(&tr.recv(message_len(p.s))?, p.s, p.t)?;
    // F_c ≤ (q − 1)·ℓ₁, as 256-bit naturals (hi, lo).
    let bound = mul_wide(Q - 1, 1u128 << p.t);
    if folds.iter().any(|f| (f.hi, f.lo) > (bound.1, bound.0)) {
        return Err(Error::Reject("bitz method 2: fold out of range"));
    }
    let mq = Mont::new(Q);
    let residues: Vec<u128> = folds.iter().map(|f| mq.reduce_wide(f.lo, f.hi)).collect();
    if fold::dot_mod(&mq, &claim.cols, &residues) != claim.target {
        return Err(Error::Reject("bitz method 2: fold reconstruction"));
    }
    let (r, r2) = roots(&folds, p.t);
    tr.check_grind(p.zeta_grind())?;
    let root = start_claim(&r, &r2, tr.challenges(p.root_vars()));
    let mut leaf = gkr::verify(tr, p.t + 1, p.mat_log, root)?;
    let eta = leaf.point_y.pop().expect("the stacked tree's top row coordinate");
    reduce::verify(tr, p.t, p.s, &LazyImages::mixed(&claim.rows, p.t, eta), &leaf, p.post_grind)
}

/// Tests: a cheating prover whose fold message is rewritten before it is sent (its images and so its GKR stay the
/// honest ones; its roots follow the message, as the verifier's do).
#[cfg(test)]
pub(crate) mod forge {
    use super::Fold;
    use std::cell::RefCell;

    pub(crate) type FoldForgery = Box<dyn Fn(&mut [Fold])>;

    thread_local! {
        pub(crate) static FOLDS: RefCell<Option<FoldForgery>> = const { RefCell::new(None) };
    }

    pub(super) fn folds(honest: &[Fold]) -> Vec<Fold> {
        let mut sent = honest.to_vec();
        FOLDS.with(|c| {
            if let Some(f) = c.borrow().as_ref() {
                f(&mut sent);
            }
        });
        sent
    }
}
