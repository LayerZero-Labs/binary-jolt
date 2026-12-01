// SPDX-License-Identifier: MIT OR Apache-2.0
// The protocol follows BitZ (Bloemen, Garreta, Kostrzewa, Londhe, Soukhanov, Wu, ePrint 2026/2141, CC BY 4.0),
// Construction 4.4, Theorem 4.7, §6 and Remark A.1; the prover is adapted from albert-garreta/BitZ-pcs @ 318ea393
// (MIT, "Copyright (c) 2026 The BitZ authors"; per-file notices in `prime.rs`, `fold.rs` and `forest.rs`).

//! BitZ's commitment-side core for bit-committed data in K = GF(2^128) (study `docs/m-extension-bitz-study.md`
//! §2.2 steps 4–8 and §4.3; plan task 2).
//!
//! **Statement.** A bit matrix of ℓ₁ = 2^t rows and ℓ₂ = 2^s columns (fixed before the claim, e.g. committed
//! in Akita's G) and a linear claim over F_q, q an odd prime below 2^128 (fp128's p by default):
//!   Σ_{b,c} u1[b]·u2[c]·bit(b, c) ≡ µ (mod q),   u1, u2, µ canonical residues.
//! The output is one claim on the bits' multilinear extension (flat index b + ℓ₁·c), which the caller routes
//! to its commitment (Mosaic / the Router in binary-jolt), like IntMul's κ_I claims. The claim's weights and µ must
//! already be bound by the transcript (derived from it or in its statement).
//!
//! **The exponent step needs q′·ℓ₁ < 2^128 − 1** (BitZ Theorem 4.7, eq. (45)); q = p is too large, so two
//! options are implemented ([`Method`]), both sound at 128 bits per query:
//! - [`Method::Round1`] (Construction 4.4 Round 1): the prover sends µ′ = Σ lift(u1[b])·lift(u2[c])·bit(b, c) ∈ Z
//!   (range- and residue-checked), grinds [`prime::round1_params`] bits (23 at t = 15, 25 at t = 17 for 2^30
//!   bits), and the verifier's seed fixes a random prime q′ < 2^(128−t); the claim continues modulo q′ with error
//!   κ₀ ([`prime`]). Then the folds µ_c = Σ_b (u1[b] mod q′)·bit(b, c) < 2^128.
//! - [`Method::Method2`] (Remark A.1): no projection and no grinding. The prover sends m_c = F_c mod (2^128 − 1)
//!   with F_c = Σ_b u1[b]·bit(b, c), and ν_c = Σ_b (u1[b] mod ℓ₁)·bit(b, c) ≤ ℓ₁(ℓ₁ − 1). One GKR batch over
//!   2ℓ₂ columns proves both exponent equalities, g^(F_c) = g^(m_c) and g^(Σ (u1 mod ℓ₁)·bit) = g^(ν_c); the second
//!   is over Z (ℓ₁² < 2^128 − 1), so F_c ≡ ν_c (mod ℓ₁), and with gcd(ℓ₁, 2^128 − 1) = 1 the CRT gives F_c
//!   exactly (F_c < ℓ₁(2^128 − 1)). The verifier rebuilds F_c and checks Σ u2[c]·F_c ≡ µ (mod q).
//!
//! **Flow** (Fiat–Shamir sites in [`ledger`], each with its soundness term):
//! 1. Round 1 only: µ′ (3 K), grinding, seed → q′.
//! 2. Fold values (Round 1: ℓ₂ K; Method 2: ℓ₂ K plus the packed ν), range and reconstruction checks.
//! 3. Images A_b = g^(γ_b) (row weights), G_c = g^(fold) (both parties, [`expo::Comb`]; the verifier computes the
//!    2^t row images only at step 5, four at a time, without storing them); ζ ∈ K^(s′) after
//!    ⌈log₂ s′⌉ grinding bits (loss s′: the batched root claim Σ_c′ eq(ζ, c′)·(R(c′) − G(c′)) is a nonzero
//!    multilinear polynomial in ζ if any root differs).
//! 4. The batched grand-product GKR ([`gkr`], prover [`forest`]): t layers of degree-3 rounds, 2 bits each.
//! 5. The post-GKR sumcheck ([`reduce`]): t degree-2 rounds, 1 bit each, and the bit-claim value. With
//!    [`prove_batched`], the caller's further claims on the same bits join it and everything ends at ONE point
//!    (λ coefficients, then t + s degree-2 rounds).
//!
//! The low-entropy prover changes no message: each round is the plain GKR round (BitZ footnote 9).
//!
//! **Modules.** [`arith`] (u128 Montgomery, naturals), [`prime`] (q′ sampling, κ₀ and grinding bits), [`fold`]
//! (integer folds and their messages), [`expo`] (fixed-base g^e), [`bits`] (the matrix layout and bit selections),
//! [`gkr`] (round schedule, verifier), [`forest`] (the low-entropy prover; its lookup passes in `passes`),
//! [`kernels`] (GF(2^128) vector kernels), [`reduce`] (post-GKR sumcheck, one-point batching), [`grind`] (the fast proof-of-work search and its `jolt-transcript` hook), [`keccak`] (multi-way Keccak-f[1600]),
//! [`ledger`] (Fiat–Shamir sites), [`words`] (design A: word columns, F_p word claims, the point split).
//!
//! **One point for the M stage** (routing study §R2). [`prove`] ends at (β ‖ α_c), one point of the whole bit
//! matrix; with the integration's layout (bit-in-word and word selector in the low row bits, the M-table row index
//! in the remaining row bits and the column bits) that is one bit point and one row point for every block BitZ
//! covers. Claims the M stage makes elsewhere on the same bits join through [`prove_batched`], which ends at a
//! single fresh point for all of them.

pub mod arith;
pub mod bits;
pub mod expo;
pub mod fold;
pub mod forest;
pub mod gkr;
pub mod grind;
pub mod keccak;
pub mod kernels;
pub mod ledger;
mod passes;
pub mod prime;
pub mod reduce;
pub mod words;

pub use bits::BitMatrix;
pub use grind::ParGrind;
pub use reduce::{BitClaim, TensorClaim};

use crate::eq::eq_table;
use crate::protocol::{grind_bits, Error, Result, VerifierTr, K};
use arith::{Mont, FP128};
use expo::Comb;
use gkr::LevelClaim;
use rayon::prelude::*;
use std::time::Instant;

/// How the exponent step reaches q′·ℓ₁ < 2^128 − 1 (study §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Project once more to a random prime q′ < 2^(128 − t) (grinding before the seed).
    Round1,
    /// Keep q and add the exponent check modulo ℓ₁ (a second batch of grand products).
    Method2,
}

/// BitZ's choice in a parameter set (bitz.md M12′, with the RV64IMAC protocol's t rule): r₁, the least log₂ ℓ₁ of the bit matrix
/// (capped by the claim's size), and the [`Method`]. The verifier takes it from its own parameter set, never from the
/// proof or the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub r1: usize,
    pub method: Method,
}

impl Profile {
    /// The selected profile: r₁ = 17, Round 1 (25 grinding bits before the seed at 2^30 bits).
    pub const SHIPPED: Profile = Profile { r1: 17, method: Method::Round1 };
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

    /// A parameter error unless r₁ is in [`Self::R1_RANGE`] and the method is Round 1 (the M product stage, M9′, is
    /// specified with Round 1 only).
    pub fn check(&self) -> Result<()> {
        if !Self::R1_RANGE.contains(&self.r1) {
            return Err(Error::Reject("BitZ profile: r₁ outside 12..=20"));
        }
        if self.method != Method::Round1 {
            return Err(Error::Reject("BitZ profile: only Round 1 is specified"));
        }
        Ok(())
    }

    /// The parameter-set encoding: r₁ (u64 LE) ‖ method (Round 1 = 1, Method 2 = 2).
    pub fn encode(&self) -> [u8; 9] {
        let mut out = [0u8; 9];
        out[..8].copy_from_slice(&(self.r1 as u64).to_le_bytes());
        out[8] = match self.method {
            Method::Round1 => 1,
            Method::Method2 => 2,
        };
        out
    }
}

/// The public shape and options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// log₂ ℓ₁ (rows, product-reduced), at least 6.
    pub t: usize,
    /// log₂ ℓ₂ (columns, batched).
    pub s: usize,
    pub method: Method,
    /// The claim modulus, an odd prime below 2^128.
    pub q: u128,
    /// Largest dense table of the low layers, log₂ ([`gkr::layer_plan`]); part of the round order.
    pub mat_log: usize,
    /// Grinding of each post-GKR round ([`reduce::G_POST`] for its loss 2). A caller that evaluates further
    /// polynomials at the output point raises it to cover their Schwartz–Zippel terms on these rounds' challenges
    /// (design C's operand and kind checks, bitz.md M16: loss 3, 2 bits).
    pub post_grind: u32,
}

impl Params {
    /// fp128 claims on 2^t × 2^s bits with the default schedule.
    pub fn new(t: usize, s: usize, method: Method) -> Self {
        Params { t, s, method, q: FP128, mat_log: gkr::MAT_LOG, post_grind: reduce::G_POST }
    }

    /// Column variables of the GKR batch (s, plus the batch bit under Method 2).
    pub fn cvars(&self) -> usize {
        self.s + (self.method == Method::Method2) as usize
    }

    /// ⌈log₂ q⌉.
    pub fn log2_q(&self) -> u32 {
        128 - (self.q - 1).leading_zeros()
    }

    /// Round 1's interval and grinding (only meaningful under [`Method::Round1`]).
    pub fn round1(&self) -> prime::Round1Params {
        prime::round1_params(self.t, self.t + self.s, self.log2_q())
    }

    /// The bits the verifier grinds before ζ.
    pub fn zeta_grind(&self) -> u32 {
        if self.cvars() == 0 {
            0
        } else {
            grind_bits(self.cvars() as u64)
        }
    }

    fn check(&self) -> Result<()> {
        let ok = self.t >= bits::MIN_T
            && self.t + self.s <= 40
            // The post-GKR rounds have loss 2: fewer than G_POST bits would leave each above 2^-128 per query.
            && self.post_grind >= reduce::G_POST
            && self.q > 2
            && self.q & 1 == 1
            && prime::is_probable_prime(self.q, (0..prime::MR_ROUNDS as u128).map(|i| 0x9e37_79b9_7f4a_7c15 * (i + 1)))
            && match self.method {
                Method::Round1 => self.t <= 60,
                Method::Method2 => 2 * self.t <= 64,
            };
        if ok {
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
        let ok = self.rows.len() == 1 << p.t && self.cols.len() == 1 << p.s && self.rows.iter().chain(&self.cols).chain([&self.target]).all(|&x| x < p.q);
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

/// The prover's row exponents (each batch σ with its exponents' bit bound) and column exponents of the GKR batch.
struct Exponents {
    rows: Vec<(Vec<u128>, u32)>,
    cols: Vec<Vec<u128>>,
}

impl Exponents {
    fn images(&self) -> (Vec<Vec<K>>, Vec<K>) {
        let comb = Comb::generator();
        let rows: Vec<Vec<K>> = self.rows.iter().map(|(e, bits)| comb.pows_below(e, *bits)).collect();
        (rows, col_images(&self.cols))
    }
}

/// The column images of every batch, concatenated (the GKR's roots).
fn col_images(cols: &[Vec<u128>]) -> Vec<K> {
    let comb = Comb::generator();
    cols.iter().flat_map(|e| comb.pows(e)).collect()
}

/// The bits of q′ (its row exponents are below it).
fn bits_of(q: u128) -> u32 {
    128 - q.leading_zeros()
}

/// The verifier's row images, computed four at a time from the claim's row weights when the post-GKR check reads
/// them ([`reduce::RowImages`]): Round 1's A_b = g^(u1[b] mod q′), Method 2's g^(u1[b]) and g^(u1[b] mod ℓ₁).
pub struct LazyImages<'a> {
    rows: &'a [u128],
    kind: LazyKind,
}

#[derive(Clone, Copy)]
enum LazyKind {
    Round1 { rem: arith::RemQ, windows: usize },
    Method2 { t: usize },
}

impl reduce::RowImages for LazyImages<'_> {
    fn batches(&self) -> usize {
        match self.kind {
            LazyKind::Round1 { .. } => 1,
            LazyKind::Method2 { .. } => 2,
        }
    }

    fn images4(&self, sigma: usize, b: usize) -> [K; 4] {
        let comb = Comb::generator();
        let x: [u128; 4] = std::array::from_fn(|k| self.rows[b + k]);
        match (self.kind, sigma) {
            (LazyKind::Round1 { rem, windows }, 0) => comb.pow4(x.map(|v| rem.rem(v)), windows),
            (LazyKind::Method2 { .. }, 0) => comb.pow4(x, expo::WINDOWS),
            (LazyKind::Method2 { t }, 1) => comb.pow4(x.map(|v| v & ((1u128 << t) - 1)), Comb::windows(t as u32)),
            _ => unreachable!("one batch under Round 1, two under Method 2"),
        }
    }
}

impl<'a> LazyImages<'a> {
    /// Round 1's row images g^(rows[b] mod q′).
    pub fn round1(rows: &'a [u128], qp: u128) -> Self {
        LazyImages { rows, kind: LazyKind::Round1 { rem: arith::RemQ::new(qp), windows: Comb::windows(bits_of(qp)) } }
    }

    /// Every row image, stored (the batched reduction's leaf claim needs them as a vector).
    pub fn stored(&self) -> Vec<Vec<K>> {
        use reduce::RowImages;
        (0..self.batches())
            .map(|sigma| {
                let mut out = vec![K::from_raw(0); self.rows.len()];
                out.par_chunks_mut(4).enumerate().with_min_len(1 << 8).for_each(|(i, o)| o.copy_from_slice(&self.images4(sigma, 4 * i)));
                out
            })
            .collect()
    }
}

/// Layer 0's β grinding: with caller claims the batching coefficients follow β in one squeeze run (loss 2).
fn last_beta_grind(extra: Option<&[TensorClaim]>) -> u32 {
    if extra.is_some_and(|e| !e.is_empty()) {
        gkr::G_BETA_BATCHED
    } else {
        gkr::G_BETA
    }
}

/// Prove the claim on `bits`. Returns the bit claim the caller must discharge (at (β ‖ α_c): β from the post-GKR
/// sumcheck, α_c the GKR's leaf column point), and the phase times.
pub fn prove<P: ParGrind>(tr: &mut P, p: &Params, claim: &LinearClaim, bits: &BitMatrix) -> Result<(BitClaim, ProveTimes)> {
    prove_split(tr, p, claim, bits, bits, None)
}

/// [`prove`], with BitZ's leaf claim and the caller's `extra` claims on the same bits reduced together to ONE
/// evaluation of the bits' extension at a fresh point ([`reduce::batch_prove`]): every block of the matrix is then
/// opened at one row point and one bit point. The extra claims must be bound by the transcript already.
pub fn prove_batched<P: ParGrind>(tr: &mut P, p: &Params, claim: &LinearClaim, bits: &BitMatrix, extra: &[TensorClaim]) -> Result<(BitClaim, ProveTimes)> {
    prove_split(tr, p, claim, bits, bits, Some(extra))
}

/// [`prove`] with the folds taken from `bits` and the GKR and post-GKR sumcheck run on `gkr_bits` (equal for an
/// honest prover; the invalid-witness tests make them differ); `extra` selects the batched reduction.
pub(crate) fn prove_split<P: ParGrind>(
    tr: &mut P,
    p: &Params,
    claim: &LinearClaim,
    bits: &BitMatrix,
    gkr_bits: &BitMatrix,
    extra: Option<&[TensorClaim]>,
) -> Result<(BitClaim, ProveTimes)> {
    p.check()?;
    claim.check(p)?;
    assert_eq!((bits.log_rows(), bits.log_cols()), (p.t, p.s), "bitz: matrix shape");
    assert_eq!((gkr_bits.log_rows(), gkr_bits.log_cols()), (p.t, p.s), "bitz: matrix shape");
    let mut times = ProveTimes::default();
    let ex = match p.method {
        Method::Round1 => {
            let t0 = Instant::now();
            let exact = fold::exact_folds(bits, &claim.rows);
            #[allow(unused_mut)]
            let mut mu = fold::mu_prime(&claim.cols, &exact);
            #[cfg(test)]
            forge::mu(claim, &mut mu);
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
            let sent = forge::folds(claim, qp, &folds);
            #[cfg(not(test))]
            let sent = &folds[..];
            tr.send(&sent.iter().map(|&x| K::from_raw(x)).collect::<Vec<_>>());
            Exponents { rows: vec![(rows, bits_of(qp))], cols: vec![folds] }
        }
        Method::Method2 => {
            let t0 = Instant::now();
            let mask = (1u128 << p.t) - 1;
            let lanes: Vec<[u64; 3]> = claim.rows.iter().map(|&x| [x as u64, (x >> 64) as u64, (x & mask) as u64]).collect();
            let sums = fold::fold_lanes::<3>(bits, &lanes);
            let m: Vec<u128> = sums
                .iter()
                .map(|&[l, h, _]| {
                    let (lo, hi) = fold::join_lanes(l, h);
                    fold::mod_mersenne128(lo, hi)
                })
                .collect();
            let nu: Vec<u128> = sums.iter().map(|x| x[2]).collect();
            times.fold += t0.elapsed().as_secs_f64();
            tr.send(&m.iter().map(|&x| K::from_raw(x)).collect::<Vec<_>>());
            tr.send(&fold::pack_nu(p.t, &nu));
            let rows_mod: Vec<u128> = claim.rows.iter().map(|&x| x & mask).collect();
            Exponents { rows: vec![(claim.rows.clone(), 128), (rows_mod, p.t as u32)], cols: vec![m, nu] }
        }
    };
    let t0 = Instant::now();
    #[allow(unused_mut)]
    let (mut images, roots) = ex.images();
    #[cfg(test)]
    forge::images(&mut images);
    times.images = t0.elapsed().as_secs_f64();
    tr.grind(p.zeta_grind());
    let zeta = tr.challenges(p.cvars());
    let root = LevelClaim { point_y: Vec::new(), point_c: zeta.clone(), value: root_value(&zeta, &roots) };
    let t0 = Instant::now();
    let last_beta = last_beta_grind(extra);
    let leaf = forest::Prover::new(gkr_bits, &images, p.mat_log).with_last_beta_grind(last_beta).prove(tr, root, &mut times.gkr_parts)?;
    times.gkr = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let out = match extra {
        None => reduce::prove(tr, gkr_bits, &images, &leaf, p.post_grind)?,
        Some(extra) => {
            let mut claims = vec![reduce::leaf_tensor(&images, &leaf, p.s)];
            claims.extend_from_slice(extra);
            reduce::batch_prove(tr, gkr_bits, &claims, p.post_grind)
        }
    };
    times.reduce = t0.elapsed().as_secs_f64();
    Ok((out, times))
}

/// Tests: a cheating Round 1 prover and a verifier without the fold range check, for the stage-level forgeries of
/// `bitz::profile_tests` (review T1). The cheating prover of µ′ and the folds changes only what it sends: its images, and so
/// its GKR, stay the honest ones; the image forgery changes the row images its GKR and post-GKR sumcheck run on.
#[cfg(test)]
pub(crate) mod forge {
    use super::{arith::Nat, LinearClaim};
    use std::cell::{Cell, RefCell};

    /// Rewrites µ′ before it is sent (the prover's claim at hand).
    pub(crate) type MuForgery = Box<dyn Fn(&LinearClaim, &mut Nat)>;
    /// Rewrites the fold message once q′ is known (the prover's claim, q′, the folds).
    pub(crate) type FoldForgery = Box<dyn Fn(&LinearClaim, u128, &mut [u128])>;
    /// Rewrites the prover's row images (per batch σ) before its GKR and post-GKR sumcheck use them.
    pub(crate) type ImageForgery = Box<dyn Fn(&mut [Vec<crate::protocol::K>])>;

    thread_local! {
        pub(crate) static MU: RefCell<Option<MuForgery>> = const { RefCell::new(None) };
        pub(crate) static FOLDS: RefCell<Option<FoldForgery>> = const { RefCell::new(None) };
        pub(crate) static IMAGES: RefCell<Option<ImageForgery>> = const { RefCell::new(None) };
        /// The verifier skips the fold range check [0, (q′ − 1)·2^t] (to show that it is load-bearing).
        pub(crate) static NO_FOLD_RANGE: Cell<bool> = const { Cell::new(false) };
    }

    /// Clears every forgery and flag of this thread.
    pub(crate) fn reset() {
        MU.with(|c| *c.borrow_mut() = None);
        FOLDS.with(|c| *c.borrow_mut() = None);
        IMAGES.with(|c| *c.borrow_mut() = None);
        NO_FOLD_RANGE.with(|c| c.set(false));
    }

    pub(super) fn images(images: &mut [Vec<crate::protocol::K>]) {
        IMAGES.with(|c| {
            if let Some(f) = c.borrow().as_ref() {
                f(images)
            }
        });
    }

    pub(super) fn mu(claim: &LinearClaim, mu: &mut Nat) {
        MU.with(|c| {
            if let Some(f) = c.borrow().as_ref() {
                f(claim, mu)
            }
        });
    }

    pub(super) fn folds<'a>(claim: &LinearClaim, qp: u128, folds: &'a [u128]) -> std::borrow::Cow<'a, [u128]> {
        FOLDS.with(|c| match c.borrow().as_ref() {
            Some(f) => {
                let mut sent = folds.to_vec();
                f(claim, qp, &mut sent);
                std::borrow::Cow::Owned(sent)
            }
            None => std::borrow::Cow::Borrowed(folds),
        })
    }
}

/// Verify a proof of the claim; returns the bit claim to discharge.
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, p: &Params, claim: &LinearClaim) -> Result<BitClaim> {
    verify_inner(tr, p, claim, None)
}

/// Verify a [`prove_batched`] proof with the same extra claims.
pub fn verify_batched<V: VerifierTr + ?Sized>(tr: &mut V, p: &Params, claim: &LinearClaim, extra: &[TensorClaim]) -> Result<BitClaim> {
    verify_inner(tr, p, claim, Some(extra))
}

fn verify_inner<V: VerifierTr + ?Sized>(tr: &mut V, p: &Params, claim: &LinearClaim, extra: Option<&[TensorClaim]>) -> Result<BitClaim> {
    p.check().map_err(|_| Error::Reject("bitz: unsupported parameters"))?;
    claim.check(p)?;
    let (rows1, cols1) = (1usize << p.t, 1usize << p.s);
    let (images, cols) = match p.method {
        Method::Round1 => {
            let mu = fold::decode_mu_prime(&tr.recv(fold::MU_PRIME_LIMBS)?);
            let m = Mont::new(p.q);
            if mu > fold::mu_prime_bound(p.q, p.t + p.s) {
                return Err(Error::Reject("bitz round 1: µ′ above its bound"));
            }
            if mu.rem(&m) != claim.target {
                return Err(Error::Reject("bitz round 1: µ′ residue"));
            }
            let r1 = p.round1();
            tr.check_grind(r1.grind_bits)?;
            let seed = tr.challenge().to_raw();
            let qp = prime::sample_prime(seed, r1.a, r1.b).ok_or(Error::Reject("bitz: no prime from the seed"))?.q;
            let folds: Vec<u128> = tr.recv(cols1)?.into_iter().map(|x| x.to_raw()).collect();
            let bound = (qp - 1) << p.t;
            #[cfg(test)]
            let check_range = !forge::NO_FOLD_RANGE.with(|c| c.get());
            #[cfg(not(test))]
            let check_range = true;
            if check_range && folds.iter().any(|&f| f > bound) {
                return Err(Error::Reject("bitz round 1: fold out of range"));
            }
            let mq = Mont::new(qp);
            let rem = arith::RemQ::new(qp);
            let cols: Vec<u128> = claim.cols.iter().map(|&x| rem.rem(x)).collect();
            if fold::dot_mod(&mq, &cols, &folds) != mu.rem(&mq) {
                return Err(Error::Reject("bitz round 1: fold reconstruction"));
            }
            (LazyImages { rows: &claim.rows, kind: LazyKind::Round1 { rem, windows: Comb::windows(bits_of(qp)) } }, vec![folds])
        }
        Method::Method2 => {
            let m: Vec<u128> = tr.recv(cols1)?.into_iter().map(|x| x.to_raw()).collect();
            let nu = fold::unpack_nu(p.t, cols1, &tr.recv(fold::nu_elems(p.t, cols1))?)?;
            let nu_max = ((rows1 as u128) - 1) << p.t;
            if m.iter().any(|&x| x == u128::MAX) || nu.iter().any(|&x| x > nu_max) {
                return Err(Error::Reject("bitz method 2: fold out of range"));
            }
            let mq = Mont::new(p.q);
            let f: Vec<u128> = m.par_iter().zip(nu.par_iter()).map(|(&a, &b)| fold::crt_mod_q(&mq, a, b, p.t)).collect();
            if fold::dot_mod(&mq, &claim.cols, &f) != claim.target {
                return Err(Error::Reject("bitz method 2: fold reconstruction"));
            }
            (LazyImages { rows: &claim.rows, kind: LazyKind::Method2 { t: p.t } }, vec![m, nu])
        }
    };
    let roots = col_images(&cols);
    tr.check_grind(p.zeta_grind())?;
    let zeta = tr.challenges(p.cvars());
    let root = LevelClaim { point_y: Vec::new(), point_c: zeta.clone(), value: root_value(&zeta, &roots) };
    let leaf = gkr::verify(tr, p.t, p.mat_log, root, last_beta_grind(extra))?;
    match extra {
        None => reduce::verify(tr, p.t, p.s, &images, &leaf, p.post_grind),
        Some(extra) => {
            if extra.iter().any(|c| c.rows.len() != rows1 || c.cols.len() != cols1) {
                return Err(Error::Reject("bitz batch: malformed extra claim"));
            }
            let mut claims = vec![reduce::leaf_tensor(&images.stored(), &leaf, p.s)];
            claims.extend_from_slice(extra);
            reduce::batch_verify(tr, p.t, p.s, &claims, p.post_grind)
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod profile_tests;
