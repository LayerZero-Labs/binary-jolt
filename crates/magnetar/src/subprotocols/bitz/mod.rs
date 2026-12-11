// SPDX-License-Identifier: MIT OR Apache-2.0
// The protocol follows BitZ (Bloemen, Garreta, Kostrzewa, Londhe, Soukhanov, Wu, ePrint 2026/2141, CC BY 4.0),
// Construction 4.4, Theorem 4.7, §6 and Remark A.1; the prover is adapted from albert-garreta/BitZ-pcs @ 318ea393
// (MIT, "Copyright (c) 2026 The BitZ authors"; per-file notices in `prime.rs`, `fold.rs` and `forest.rs`).

//! BitZ's commitment-side core for bit-committed data in K = GF(2^128) (specs/nullstar/bitz.md;
//! "the study" below is the BitZ decision study that preceded it).
//!
//! **Statement.** A bit matrix of ℓ₁ = 2^t rows and ℓ₂ = 2^s columns (fixed before the claim, e.g. committed
//! in Akita's G) and a linear claim over F_q, q an odd prime below 2^128 (fp128's p by default):
//!   Σ_{b,c} u1[b]·u2[c]·bit(b, c) ≡ µ (mod q),   u1, u2, µ canonical residues.
//! The output is one claim on the bits' multilinear extension (flat index b + ℓ₁·c), which the caller routes
//! to its commitment (Mosaic / the Router in magnetar), like IntMul's κ_I claims. The claim's weights and µ must
//! already be bound by the transcript (derived from it or in its statement).
//!
//! **The exponent step needs q′·ℓ₁ < 2^128 − 1** (BitZ Theorem 4.7, eq. (45)); q = p is too large, so the claim is
//! projected once more (Construction 4.4 Round 1): the prover sends µ′ = Σ lift(u1[b])·lift(u2[c])·bit(b, c) ∈ Z
//! (range- and residue-checked), grinds [`prime::round1_params`] bits (23 at t = 15, 25 at t = 17 for 2^30 bits), and
//! the verifier's seed fixes a random prime q′ < 2^(128−t); the claim continues modulo q′ with error κ₀ ([`prime`]).
//! Then the folds µ_c = Σ_b (u1[b] mod q′)·bit(b, c) < 2^128.
//!
//! **Method 2** (BitZ Remark A.1, [`method2`], bitz.md M18; opt-in with [`Method::Method2`], [`Profile::METHOD2`])
//! skips the projection: q < 2^128 − 1 already, so the folds of the claim's own weights are sent as integers below
//! 2^(128 + t) and a second batch of grand products, with the weights reduced modulo ℓ₁, proves them modulo ℓ₁; with
//! the first batch (modulo 2^128 − 1) the CRT makes them exact. No µ′, no grinding, no q′ and no κ₀; one more batch
//! in the GKR (the trees stacked as 2^(t+1) rows).
//!
//! **Flow of Round 1** (Fiat–Shamir sites, each with its soundness term; bitz.md tabulates them):
//! 1. µ′ (3 K), grinding, seed → q′.
//! 2. Fold values (ℓ₂ K), range and reconstruction checks.
//! 3. Images A_b = g^(γ_b) (row weights), G_c = g^(fold) (both parties, [`expo::Comb`]; the verifier computes the
//!    2^t row images only at step 5, four at a time, without storing them); ζ ∈ K^s after
//!    ⌈log₂ s⌉ grinding bits (loss s: the batched root claim Σ_c′ eq(ζ, c′)·(R(c′) − G(c′)) is a nonzero
//!    multilinear polynomial in ζ if any root differs).
//! 4. The batched grand-product GKR ([`gkr`], prover [`forest`]): t layers of degree-3 rounds, 2 bits each.
//! 5. The post-GKR sumcheck ([`reduce`]): t degree-2 rounds, 1 bit each, and the bit-claim value.
//!
//! The low-entropy prover changes no message: each round is the plain GKR round (BitZ footnote 9).
//!
//! **Modules.** [`arith`] (u128 Montgomery, naturals), [`prime`] (q′ sampling, κ₀ and grinding bits), [`method2`]
//! (Method 2's messages, prover and verifier), [`fold`]
//! (integer folds and their messages), [`expo`] (fixed-base g^e), [`bits`] (the matrix layout and bit selections),
//! [`gkr`] (round schedule, verifier), [`forest`] (the low-entropy prover; its lookup passes in `passes`),
//! [`kernels`] (GF(2^128) vector kernels), [`reduce`] (post-GKR sumcheck), [`words`] (design A: word columns, the
//! F_p bit claim, the point split). Round 1's grinding runs on [`crate::pow`]'s parallel search.

pub mod arith;
pub mod bits;
pub mod expo;
pub mod fold;
pub mod forest;
pub mod gkr;
pub mod kernels;
pub mod method2;
mod passes;
pub mod prime;
pub mod reduce;
pub mod words;

pub use bits::BitMatrix;
pub use reduce::BitClaim;

use crate::field::eq::eq_table;
use crate::pow::ParGrind;
use crate::protocol::{grind_bits, Error, Result, VerifierTr, K};
use arith::Mont;
use expo::Comb;
use gkr::LevelClaim;
use rayon::prelude::*;
use std::time::Instant;

/// The claim modulus: fp128's p, the field of fpcheck's zerocheck.
pub const Q: u128 = crate::subprotocols::fpcheck::P;

/// How the claim over F_q reaches the exponent step (bitz.md M18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Construction 4.4 Round 1: µ′, grinding, a random prime q′ < 2^(128 − t), folds modulo q′ ([`prime`]).
    Round1,
    /// BitZ Remark A.1, Method 2: no projection. The folds of the claim's own weights (below q < 2^128 − 1) are sent
    /// as integers below 2^(128 + t), and a second batch of grand products proves them modulo ℓ₁ ([`method2`]).
    Method2,
}

impl Method {
    /// The parameter-set and label byte: Round 1 = 1, Method 2 = 2.
    pub fn code(self) -> u8 {
        match self {
            Method::Round1 => 1,
            Method::Method2 => 2,
        }
    }
}

/// BitZ's choice in a parameter set (bitz.md M12′, with the RV64IMAC protocol's t rule): r₁, the least log₂ ℓ₁ of the
/// bit matrix (capped by the claim's size), and the method. The verifier takes it from its own parameter set, never
/// from the proof or the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub r1: usize,
    pub method: Method,
}

impl Profile {
    /// The selected profile: r₁ = 17, Round 1 (25 grinding bits before the seed at 2^30 bits).
    pub const SHIPPED: Profile = Profile { r1: 17, method: Method::Round1 };
    /// The shipped r₁ with Method 2 (no projection, no seed grinding; bitz.md M18). Opt-in.
    pub const METHOD2: Profile = Profile { r1: 17, method: Method::Method2 };
    /// The r₁ a parameter set admits: with the t rule ([`Self::t_for`]) the range `ledger_rv64imac.py` checks at every site
    /// (per query ≥ 128 bits, grinding counted) for n ≤ 32. It keeps whole 256-bit M rows in every column
    /// ([`words::word_matrix`] needs t ≥ 8). The shape's size t + s = ℓ + 8 does not depend on r₁: ℓ ≤ n − 1 bounds it.
    pub const R1_RANGE: std::ops::RangeInclusive<usize> = 12..=20;
    /// The t rule's column cap (rv64imac.md, M12′): t grows with the instance while s would exceed it.
    pub const S_MAX: usize = 13;
    /// The t rule's row cap (rv64imac.md, M12′): it bounds the verifier's 2^t row images and the seed's grinding (31 bits at
    /// t = 23). Above 2^(S_MAX + T_MAX) bits the folds grow again.
    pub const T_MAX: usize = 23;

    /// The t rule (rv64imac.md, M12′): log₂ ℓ₁ for a claim on 2^log_bits bits, t = clamp(log_bits − S_MAX, r₁, T_MAX), at most
    /// log_bits. It is min(r₁, log_bits) up to 2^(r₁ + S_MAX) bits (2^30 at r₁ = 17), so it changes no shape there.
    pub fn t_for(&self, log_bits: usize) -> usize {
        log_bits.saturating_sub(Self::S_MAX).clamp(self.r1, Self::T_MAX).min(log_bits)
    }

    /// A parameter error unless r₁ is in [`Self::R1_RANGE`].
    pub fn check(&self) -> Result<()> {
        if !Self::R1_RANGE.contains(&self.r1) {
            return Err(Error::Reject("BitZ profile: r₁ outside 12..=20"));
        }
        Ok(())
    }

    /// The parameter-set encoding: r₁ (u64 LE) ‖ method ([`Method::code`]: Round 1 = 1, Method 2 = 2).
    pub fn encode(&self) -> [u8; 9] {
        let mut out = [0u8; 9];
        out[..8].copy_from_slice(&(self.r1 as u64).to_le_bytes());
        out[8] = self.method.code();
        out
    }

    /// The profile the guest-proof assembly selects: [`Self::SHIPPED`], or [`Self::METHOD2`] with
    /// `MAGNETAR_BITZ_METHOD=2`. A benchmark switch, like `MAGNETAR_PCS`: the profile goes into the parameter set
    /// (`ProofParams::bitz`) that the prover and the caller's verifier both take from the assembled parts; a verifier
    /// with its own parameter set never reads it. Any other value than 1 or 2 is refused (panics).
    pub fn selected() -> Profile {
        match std::env::var("MAGNETAR_BITZ_METHOD").as_deref() {
            Err(_) | Ok("1") => Profile::SHIPPED,
            Ok("2") => Profile::METHOD2,
            Ok(v) => panic!("MAGNETAR_BITZ_METHOD={v}: 1 (Round 1) or 2 (Method 2)"),
        }
    }

    /// BitZ's parameters at shape (t, s) under this profile's method.
    pub fn params(&self, t: usize, s: usize) -> Params {
        Params { method: self.method, ..Params::new(t, s) }
    }
}

/// The public shape and options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// log₂ ℓ₁ (rows, product-reduced), at least 6.
    pub t: usize,
    /// log₂ ℓ₂ (columns, batched).
    pub s: usize,
    /// Largest dense table of the low layers, log₂ ([`gkr::layer_plan`]); part of the round order.
    pub mat_log: usize,
    /// Grinding of each post-GKR round ([`reduce::G_POST`] for its loss 2). A caller that evaluates further
    /// polynomials at the output point raises it to cover their Schwartz–Zippel terms on these rounds' challenges
    /// (design C's operand and kind checks, bitz.md M16: loss 3, 2 bits).
    pub post_grind: u32,
    /// Round 1 or Method 2 (part of the protocol: both parties take it from the parameter set).
    pub method: Method,
}

impl Params {
    /// Claims on 2^t × 2^s bits with the default schedule.
    pub fn new(t: usize, s: usize) -> Self {
        Params { t, s, mat_log: gkr::MAT_LOG, post_grind: reduce::G_POST, method: Method::Round1 }
    }

    /// The batched root claim's column variables: s, plus the tree selector η under Method 2.
    pub fn root_vars(&self) -> usize {
        self.s + (self.method == Method::Method2) as usize
    }

    /// Round 1's interval and grinding.
    pub fn round1(&self) -> prime::Round1Params {
        prime::round1_params(self.t, self.t + self.s, 128 - (Q - 1).leading_zeros())
    }

    /// The bits the verifier grinds before ζ (and η under Method 2): loss [`Self::root_vars`].
    pub fn zeta_grind(&self) -> u32 {
        match self.root_vars() {
            0 => 0,
            n => grind_bits(n as u64),
        }
    }

    fn check(&self) -> Result<()> {
        // The post-GKR rounds have loss 2: fewer than G_POST bits would leave each above 2^-128 per query. Method 2
        // packs a fold's high part and its ℓ₁-digit in 32 bits each, so t ≤ 32.
        let t_max = if self.method == Method::Method2 { method2::T_MAX } else { usize::MAX };
        if self.t >= bits::MIN_T && self.t <= t_max && self.t + self.s <= 40 && self.post_grind >= reduce::G_POST {
            Ok(())
        } else {
            Err(Error::Witness("bitz: unsupported parameters"))
        }
    }
}

/// The linear claim Σ_{b,c} rows[b]·cols[c]·bit(b, c) ≡ target (mod q), canonical residues.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearClaim {
    pub rows: Vec<u128>,
    pub cols: Vec<u128>,
    pub target: u128,
}

impl LinearClaim {
    fn check(&self, p: &Params) -> Result<()> {
        let ok = self.rows.len() == 1 << p.t && self.cols.len() == 1 << p.s && self.rows.iter().chain(&self.cols).chain([&self.target]).all(|&x| x < Q);
        if ok {
            Ok(())
        } else {
            Err(Error::Reject("bitz: malformed claim"))
        }
    }
}

/// Wall-clock phases of one proof (seconds).
#[derive(Clone, Debug, Default)]
pub struct ProveTimes {
    /// Integer folds (all passes).
    pub fold: f64,
    /// Round 1's proof of work.
    pub grind: f64,
    /// Row and column images (fixed-base exponentiations).
    pub images: f64,
    /// The GKR, all layers.
    pub gkr: f64,
    pub gkr_parts: forest::GkrTimes,
    /// The post-GKR sumcheck.
    pub reduce: f64,
}

/// Σ_c′ eq(ζ, c′)·roots[c′].
fn root_value(zeta: &[K], roots: &[K]) -> K {
    let e = eq_table(zeta);
    e.par_iter().zip(roots.par_iter()).with_min_len(1 << 10).map(|(&a, &b)| a * b).reduce(|| K::from_raw(0), |a, b| a + b)
}

/// The bits of q′ (its row exponents are below it).
fn bits_of(q: u128) -> u32 {
    128 - q.leading_zeros()
}

/// The verifier's row images, computed four at a time from the claim's row weights when the post-GKR check reads
/// them ([`reduce::image_sum`]), never stored. Round 1: A_b = g^(u1[b] mod q′). Method 2: the leaf point's mixture
/// Ã_b = (1 + η)·g^(u1[b]) + η·g^(u1[b] mod ℓ₁) of the two trees ([`method2`]).
pub struct LazyImages<'a> {
    rows: &'a [u128],
    rem: Option<arith::RemQ>,
    windows: usize,
    /// Method 2: (η, ℓ₁ − 1, the second set's windows).
    mix: Option<(K, u128, usize)>,
}

impl<'a> LazyImages<'a> {
    pub fn new(rows: &'a [u128], qp: u128) -> Self {
        LazyImages { rows, rem: Some(arith::RemQ::new(qp)), windows: Comb::windows(bits_of(qp)), mix: None }
    }

    /// Method 2's mixture at the tree selector `eta` for 2^t rows.
    pub fn mixed(rows: &'a [u128], t: usize, eta: K) -> Self {
        LazyImages { rows, rem: None, windows: Comb::windows(bits_of(Q)), mix: Some((eta, (1u128 << t) - 1, Comb::windows(t as u32))) }
    }

    /// A_b .. A_(b+3) (Method 2: Ã_b .. Ã_(b+3)).
    pub fn images4(&self, b: usize) -> [K; 4] {
        let x: [u128; 4] = std::array::from_fn(|k| match &self.rem {
            Some(r) => r.rem(self.rows[b + k]),
            None => self.rows[b + k],
        });
        let a = Comb::generator().pow4(x, self.windows);
        match self.mix {
            None => a,
            Some((eta, mask, w)) => {
                let a2 = Comb::generator().pow4(x.map(|v| v & mask), w);
                std::array::from_fn(|k| a[k] + eta * (a[k] + a2[k]))
            }
        }
    }
}

/// Prove the claim on `bits`. Returns the bit claim the caller must discharge (at (β ‖ α_c): β from the post-GKR
/// sumcheck, α_c the GKR's leaf column point), and the phase times.
pub fn prove<P: ParGrind>(tr: &mut P, p: &Params, claim: &LinearClaim, bits: &BitMatrix) -> Result<(BitClaim, ProveTimes)> {
    p.check()?;
    claim.check(p)?;
    assert_eq!((bits.log_rows(), bits.log_cols()), (p.t, p.s), "bitz: matrix shape");
    if p.method == Method::Method2 {
        return method2::prove(tr, p, claim, bits);
    }
    let mut times = ProveTimes::default();
    let t0 = Instant::now();
    let exact = fold::exact_folds(bits, &claim.rows);
    let mu = fold::mu_prime(&claim.cols, &exact);
    times.fold += t0.elapsed().as_secs_f64();
    tr.send(&fold::encode_mu_prime(&mu));
    let r1 = p.round1();
    let t0 = Instant::now();
    tr.grind_par(r1.grind_bits);
    times.grind = t0.elapsed().as_secs_f64();
    let seed = tr.challenge().to_raw();
    let qp = prime::sample_prime(seed, r1.a, r1.b).ok_or(Error::Witness("bitz: no prime from the seed"))?.q;
    let t0 = Instant::now();
    let rem = arith::RemQ::new(qp);
    let rows: Vec<u128> = claim.rows.par_iter().with_min_len(1 << 12).map(|&x| rem.rem(x)).collect();
    let folds: Vec<u128> = fold::fold_lanes::<2>(bits, &fold::split_weights(&rows))
        .into_iter()
        .map(|[l, h]| {
            let (lo, hi) = fold::join_lanes(l, h);
            debug_assert_eq!(hi, 0);
            lo
        })
        .collect();
    times.fold += t0.elapsed().as_secs_f64();
    #[cfg(test)]
    let sent = forge::folds(qp, &folds);
    #[cfg(not(test))]
    let sent = &folds[..];
    tr.send(&sent.iter().map(|&x| K::from_raw(x)).collect::<Vec<_>>());
    let t0 = Instant::now();
    let comb = Comb::generator();
    let images = comb.pows_below(&rows, bits_of(qp));
    let roots = comb.pows(&folds);
    times.images = t0.elapsed().as_secs_f64();
    tr.grind(p.zeta_grind());
    let zeta = tr.challenges(p.s);
    let root = LevelClaim { point_y: Vec::new(), point_c: zeta.clone(), value: root_value(&zeta, &roots) };
    let t0 = Instant::now();
    let leaf = forest::Prover::new(bits, &images, p.mat_log).prove(tr, root, &mut times.gkr_parts)?;
    times.gkr = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let out = reduce::prove(tr, bits, &images, &leaf, p.post_grind)?;
    times.reduce = t0.elapsed().as_secs_f64();
    Ok((out, times))
}

/// Tests: a cheating prover whose fold message is rewritten once q′ is known (its images, and so its GKR, stay the
/// honest ones), for the stage-level forgery of `bitz::profile_tests`.
#[cfg(test)]
pub(crate) mod forge {
    use std::cell::RefCell;

    /// Rewrites the fold message once q′ is known (q′, the folds).
    pub(crate) type FoldForgery = Box<dyn Fn(u128, &mut [u128])>;

    thread_local! {
        pub(crate) static FOLDS: RefCell<Option<FoldForgery>> = const { RefCell::new(None) };
    }

    pub(super) fn folds(qp: u128, folds: &[u128]) -> std::borrow::Cow<'_, [u128]> {
        FOLDS.with(|c| match c.borrow().as_ref() {
            Some(f) => {
                let mut sent = folds.to_vec();
                f(qp, &mut sent);
                std::borrow::Cow::Owned(sent)
            }
            None => std::borrow::Cow::Borrowed(folds),
        })
    }
}

/// Verify a proof of the claim; returns the bit claim to discharge.
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, p: &Params, claim: &LinearClaim) -> Result<BitClaim> {
    p.check().map_err(|_| Error::Reject("bitz: unsupported parameters"))?;
    claim.check(p)?;
    if p.method == Method::Method2 {
        return method2::verify(tr, p, claim);
    }
    let mu = fold::decode_mu_prime(&tr.recv(fold::MU_PRIME_LIMBS)?);
    if mu > fold::mu_prime_bound(Q, p.t + p.s) {
        return Err(Error::Reject("bitz round 1: µ′ above its bound"));
    }
    if mu.rem(&Mont::new(Q)) != claim.target {
        return Err(Error::Reject("bitz round 1: µ′ residue"));
    }
    let r1 = p.round1();
    tr.check_grind(r1.grind_bits)?;
    let seed = tr.challenge().to_raw();
    let qp = prime::sample_prime(seed, r1.a, r1.b).ok_or(Error::Reject("bitz: no prime from the seed"))?.q;
    let folds: Vec<u128> = tr.recv(1 << p.s)?.into_iter().map(|x| x.to_raw()).collect();
    if folds.iter().any(|&f| f > (qp - 1) << p.t) {
        return Err(Error::Reject("bitz round 1: fold out of range"));
    }
    let mq = Mont::new(qp);
    let rem = arith::RemQ::new(qp);
    let cols: Vec<u128> = claim.cols.iter().map(|&x| rem.rem(x)).collect();
    if fold::dot_mod(&mq, &cols, &folds) != mu.rem(&mq) {
        return Err(Error::Reject("bitz round 1: fold reconstruction"));
    }
    let roots = Comb::generator().pows(&folds);
    tr.check_grind(p.zeta_grind())?;
    let zeta = tr.challenges(p.s);
    let root = LevelClaim { point_y: Vec::new(), point_c: zeta.clone(), value: root_value(&zeta, &roots) };
    let leaf = gkr::verify(tr, p.t, p.mat_log, root)?;
    reduce::verify(tr, p.t, p.s, &LazyImages::new(&claim.rows, qp), &leaf, p.post_grind)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod profile_tests;
