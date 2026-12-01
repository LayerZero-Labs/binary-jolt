//! Full frontend proofs check transcript tampering and the M product parameter set.
//! An opt-in test exercises the stage at a large input size.

use crate::bitz::{self, Method, Profile};
use crate::fpcheck::Labeled;
use crate::frontend::{self, Public, Witness};
use crate::mosaic::GClaim;
use crate::protocol::*;
use crate::testkit::{self, Fixture};
use crate::{exec, mstages, twist};
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn profile(r1: usize) -> Profile {
    Profile { r1, ..Profile::SHIPPED }
}

// ---------------------------------------------------------------------------------------------
// T1: the fpcheck → ρ → BitZ handoff
// ---------------------------------------------------------------------------------------------

/// ℓ and r₁ of the stage-level forgeries: t = 12 and s = 4, so 16 columns of 16 M rows each. The last quarter of
/// the rows is padding, so columns 12..15 fold to 0.
const L: usize = 8;
/// Honest word columns of 2^ℓ rows (a·b = lo + 2^64·hi), the last quarter zero padding rows. With `zero_b`,
/// b = lo = hi = 0 everywhere, so B̃ vanishes at every point.
fn product_words(seed: u64, zero_b: bool) -> [Vec<u64>; 4] {
    let mut rng = TestRng(seed);
    let n = 1usize << L;
    let mut w: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; n]);
    for j in 0..n - n / 4 {
        let (a, b) = (rng.next_u64(), if zero_b { 0 } else { rng.next_u64() });
        let p = a as u128 * b as u128;
        (w[0][j], w[1][j], w[2][j], w[3][j]) = (a, b, p as u64, (p >> 64) as u64);
    }
    w
}

// ---------------------------------------------------------------------------------------------
// T2: truncations and nonces of the M block
// ---------------------------------------------------------------------------------------------

/// The frontend fixtures' n.
const N: usize = 11;

/// Public memory and private window of the fixtures' (zero) inputs.
fn io() -> (Vec<(u64, u64)>, [u64; 16]) {
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    (twist::ram::public_memory(&init), twist::ram::private_window(&init))
}

/// The frontend verifier on `narg`, then the end-of-proof check. A panic fails the test.
fn verify_narg(public: &Public, narg: &[u8]) -> Result<GClaim> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut v = jt::verifier(b"bitz-m-block", narg);
        frontend::verify(&mut v, public).and_then(|g| v.finish().map(|_| g))
    }))
    .unwrap_or_else(|_| panic!("the frontend verifier panicked"))
}

/// The frontend prover: the NARG, or the prover's error. A panic fails the test.
fn prove_narg(f: &Fixture, public: &Public, private: &[u64; 16]) -> Result<Vec<u8>> {
    let words = f.pack(private);
    catch_unwind(AssertUnwindSafe(|| {
        let mut p = jt::prover(b"bitz-m-block");
        frontend::prove(&mut p, public, &Witness { stages: f.stages(private), words: &words })
            .map(|_| p.narg().to_vec())
    }))
    .unwrap_or_else(|_| panic!("the frontend prover panicked"))
}

/// A prover transcript that records the proof offset of every message and the proof range and difficulty of every
/// nonce (grinding with at least one bit).
struct Rec {
    p: jt::P<jt::ProverState>,
    msgs: Vec<usize>,
    nonces: Vec<(usize, usize, u32)>,
}

impl Rec {
    fn record(&mut self, at: usize, bits: u32) {
        if bits > 0 {
            self.nonces.push((at, self.p.narg().len(), bits));
        }
    }
}

impl ProverTr for Rec {
    fn send(&mut self, v: &[K]) {
        self.msgs.push(self.p.narg().len());
        self.p.send(v)
    }
    fn challenge(&mut self) -> K {
        self.p.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.p.challenges(n)
    }
    fn grind(&mut self, bits: u32) {
        let at = self.p.narg().len();
        self.p.grind(bits);
        self.record(at, bits);
    }
}

impl Labeled for Rec {
    fn label(&mut self, bytes: &[u8]) {
        self.p.label(bytes)
    }
}

impl bitz::ParGrind for Rec {
    fn grind_par(&mut self, bits: u32) {
        let at = self.p.narg().len();
        self.p.grind_par(bits);
        self.record(at, bits);
    }
}

/// T2 (review m3): truncations at every message and nonce boundary of the M stages [m.begin, m.end) (the batched
/// Spartan, fpcheck, BitZ, the word values, the shared stage with DL-M1, RAM Twist with DL-M2), and one byte past each; every byte of every nonce there flipped
/// in its low and high bit; a trailing byte. Each is an error, and the verifier never panics. ℓ = 10 makes t = 17,
/// so Round 1's seed nonce is the 25-bit one of the shipped profile.
#[test]
fn t2_truncations_and_nonce_flips_in_the_m_block_are_rejected() {
    let f = testkit::fixture_m_l(N, 0xb172, 10);
    let (pm, private) = io();
    let public = f.public(&pm);
    let words = f.pack(&private);
    let mut rec = Rec { p: jt::prover(b"bitz-m-block"), msgs: Vec::new(), nonces: Vec::new() };
    let mut marks: Vec<usize> = Vec::new();
    let claims = frontend::prove_stages_marked(&mut rec, &public, &f.stages(&private), &mut |_, tr: &Rec| {
        marks.push(tr.p.narg().len())
    })
    .unwrap();
    frontend::prove_mosaic(&mut rec, &public, &words, &claims).unwrap();
    let narg = rec.p.narg().to_vec();
    assert_eq!(marks.len(), 4, "m.begin, m.end, m.router, m.router.end");
    let (lo, hi) = (marks[0], marks[1]);
    verify_narg(&public, &narg).expect("the honest proof verifies");
    let seed_bits = mstages::bitz_params(&Profile::SHIPPED, f.l).unwrap().round1().grind_bits;
    assert_eq!(seed_bits, 25, "t = 17");
    let nonces: Vec<(usize, usize, u32)> =
        rec.nonces.iter().copied().filter(|&(a, _, _)| (lo..hi).contains(&a)).collect();
    assert!(nonces.iter().any(|&(_, _, bits)| bits == seed_bits), "Round 1's seed nonce is in the M block");
    let mut cuts: Vec<usize> = rec
        .msgs
        .iter()
        .copied()
        .chain(nonces.iter().flat_map(|&(a, b, _)| [a, b]))
        .filter(|&o| (lo..=hi).contains(&o))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    assert!(cuts.len() > 100, "the M block's messages and nonces: {}", cuts.len());
    cuts.par_iter().for_each(|&o| {
        for len in [o, o + 1] {
            assert!(verify_narg(&public, &narg[..len]).is_err(), "proof truncated to {len} bytes accepted");
        }
    });
    let flips: Vec<(usize, u8)> =
        nonces.iter().flat_map(|&(a, b, _)| (a..b).flat_map(|pos| [(pos, 0x01u8), (pos, 0x80)])).collect();
    assert!(flips.len() >= 2 * nonces.len());
    flips.par_iter().for_each(|&(pos, bit)| {
        let mut bad = narg.clone();
        bad[pos] ^= bit;
        assert!(verify_narg(&public, &bad).is_err(), "nonce byte {pos} flipped by {bit:#x} accepted");
    });
    let mut long = narg.clone();
    long.push(0);
    assert!(verify_narg(&public, &long).is_err(), "a trailing byte is accepted");
}

// ---------------------------------------------------------------------------------------------
// T3: r₁ in the parameter set
// ---------------------------------------------------------------------------------------------

/// The stage's honest proof of `words` under `profile`, or the prover's error.
fn stage_proof(words: &[Vec<u64>; 4], profile: &Profile) -> Result<Vec<u8>> {
    let mut p = jt::prover(b"bitz-r1");
    mstages::mul_prove_words(&mut p, [&words[0], &words[1], &words[2], &words[3]], profile)?;
    Ok(p.narg().to_vec())
}

/// The stage's verifier on `narg` under `profile`.
fn stage_check(narg: &[u8], profile: &Profile) -> Result<Vec<Claim>> {
    let mut v = jt::verifier(b"bitz-r1", narg);
    let out = mstages::mul_verify(&mut v, L, profile)?;
    v.finish()?;
    Ok(out)
}

/// The profiles no parameter set admits: r₁ outside 12..=20 (11 and 21 next to it), and Method 2 (M9′ specifies
/// Round 1 only).
fn unspecified() -> Vec<Profile> {
    vec![
        profile(0),
        profile(8),
        profile(11),
        profile(21),
        profile(40),
        profile(usize::MAX),
        Profile { method: Method::Method2, ..Profile::SHIPPED },
    ]
}

/// T3 (review M1): a proof at r₁ = 12 verifies at 12 and not at 17, at the stage and end to end, and the two
/// parameter-set identities differ. Unspecified profiles are parameter errors for the prover and the verifier, never
/// panics.
#[test]
fn t3_r1_is_part_of_the_parameter_set() {
    let words = product_words(0x75, false);
    let narg = stage_proof(&words, &profile(12)).unwrap();
    stage_check(&narg, &profile(12)).expect("verified at its own r₁");
    assert!(stage_check(&narg, &Profile::SHIPPED).is_err(), "a proof at r₁ = 12 verified at 17");
    for bad in unspecified() {
        let v = catch_unwind(AssertUnwindSafe(|| stage_check(&narg, &bad))).expect("the stage verifier does not panic");
        assert!(matches!(v, Err(Error::Reject(_))), "{bad:?}: {v:?}");
        let p = catch_unwind(AssertUnwindSafe(|| stage_proof(&words, &bad))).expect("the stage prover does not panic");
        assert!(matches!(p, Err(Error::Witness(_))), "{bad:?}: {p:?}");
    }
    // End to end: the profile travels in `Public`.
    let f = testkit::fixture_m(N, 0x5eef);
    let (pm, private) = io();
    let at12 = Public { bitz: profile(12), ..f.public(&pm) };
    let at17 = f.public(&pm);
    let narg = prove_narg(&f, &at12, &private).unwrap();
    verify_narg(&at12, &narg).expect("verified at its own r₁");
    assert!(verify_narg(&at17, &narg).is_err(), "a proof at r₁ = 12 verified at 17");
    let pcs = crate::statement::PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
    let st = |p: &Public| crate::statement::Statement::new(p, pcs).unwrap().parameter_set;
    assert_ne!(st(&at12), st(&at17), "r₁ is in the parameter-set identity");
    for bad in unspecified() {
        let public = Public { bitz: bad, ..f.public(&pm) };
        assert!(verify_narg(&public, &narg).is_err(), "{bad:?}");
        let want = if bad.method == Method::Round1 {
            "BitZ profile: r₁ outside 12..=20"
        } else {
            "BitZ profile: only Round 1 is specified"
        };
        assert_eq!(
            prove_narg(&f, &public, &private),
            Err(Error::Witness(want)),
            "{bad:?}: the prover names the profile"
        );
        assert!(crate::statement::Statement::new(&public, pcs).is_err(), "{bad:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// T5: the t rule
// ---------------------------------------------------------------------------------------------

/// The stage's proof of `words` at BitZ's shape `p` (any (t, s) of the table's size), and its verifier at shape `v`.
fn stage_at(words: &[Vec<u64>; 4], p: &bitz::Params) -> Vec<u8> {
    let mut tr = jt::prover(b"bitz-t-rule");
    mstages::mul_prove_words_with(&mut tr, [&words[0], &words[1], &words[2], &words[3]], p).unwrap();
    tr.narg().to_vec()
}

fn stage_verdict(narg: &[u8], l: usize, v: &bitz::Params) -> Result<Vec<Claim>> {
    let mut tr = jt::verifier(b"bitz-t-rule", narg);
    let out = mstages::mul_verify_with(&mut tr, l, v)?;
    tr.finish()?;
    Ok(out)
}

/// The label binds (t, s): proofs at the rule's shape and at its neighbours of the same size each verify at their own
/// shape only; the stage verifier (`mul_verify`, the rule's shape) accepts only the rule's.
fn check_rule_shape(words: &[Vec<u64>; 4], l: usize) {
    let rule = mstages::bitz_params(&Profile::SHIPPED, l).unwrap();
    let shapes: Vec<bitz::Params> = [rule.t - 1, rule.t, rule.t + 1]
        .into_iter()
        .filter(|&t| t >= 8 && t <= l + 8)
        .map(|t| bitz::Params::new(t, l + 8 - t, Method::Round1))
        .collect();
    for p in &shapes {
        let narg = stage_at(words, p);
        for v in &shapes {
            assert_eq!(stage_verdict(&narg, l, v).is_ok(), p == v, "ℓ {l}: proof at t {} verified at t {}", p.t, v.t);
        }
        let mut tr = jt::verifier(b"bitz-t-rule", &narg);
        let at_rule = mstages::mul_verify(&mut tr, l, &Profile::SHIPPED).and_then(|_| tr.finish());
        assert_eq!(at_rule.is_ok(), *p == rule, "ℓ {l}: the stage verifier on a proof at t {}", p.t);
    }
}

/// Honest word columns of 2^l rows (all live).
fn product_words_at(seed: u64, l: usize) -> [Vec<u64>; 4] {
    let mut w: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; 1 << l]);
    let (a, rest) = w.split_first_mut().unwrap();
    let (b, rest) = rest.split_first_mut().unwrap();
    let (lo, hi) = rest.split_at_mut(1);
    a.par_iter_mut().zip(b.par_iter_mut()).zip(lo[0].par_iter_mut().zip(hi[0].par_iter_mut())).enumerate().for_each(|(j, ((a, b), (lo, hi)))| {
        let mut rng = TestRng(seed ^ (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        (*a, *b) = (rng.next_u64(), rng.next_u64());
        let p = *a as u128 * *b as u128;
        (*lo, *hi) = (p as u64, (p >> 64) as u64);
    });
    w
}

/// T5 at the first M table the rule moves: ℓ = 23 (2^31 bits, divrem's n = 25 and bignum-mul's pair table at n = 26),
/// t = 18, s = 13 (min(r₁, ℓ + 8) would give 17, 14); a forged fold is rejected there too.
#[test]
#[ignore = "2^31 bits (about 1 GB, seconds on 16 threads): run with --ignored"]
fn t5_rule_shape_at_two_to_the_31_bits() {
    let l = 23;
    let rule = mstages::bitz_params(&Profile::SHIPPED, l).unwrap();
    assert_eq!((rule.t, rule.s), (18, 13));
    let words = product_words_at(0x7a6, l);
    check_rule_shape(&words, l);
    bitz::forge::FOLDS.with(|c| *c.borrow_mut() = Some(Box::new(|_, qp, f| f[f.len() - 1] += qp)));
    let narg = stage_at(&words, &rule);
    bitz::forge::reset();
    assert!(stage_verdict(&narg, l, &rule).is_err(), "a fold moved by q′ at t = 18, s = 13");
}

// ---------------------------------------------------------------------------------------------
// T4: the proof-of-work hook engages
// ---------------------------------------------------------------------------------------------
