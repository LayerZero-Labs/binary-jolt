//! Shared M-stage BitZ profile and shape checks.
use crate::subprotocols::bitz::{self, Profile};
use crate::{protocol::*, subprotocols::mtable::product};
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn profile(r1: usize) -> Profile {
    Profile { r1, method: bitz::Method::Round1 }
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
        for (col, v) in w.iter_mut().zip([a, b, p as u64, (p >> 64) as u64]) {
            col[j] = v;
        }
    }
    w
}

/// The stage's honest proof of `words` under `profile`, or the prover's error.
fn stage_proof(words: &[Vec<u64>; 4], profile: &Profile) -> Result<Vec<u8>> {
    let shape = product::bitz_params(profile, L).map_err(|_| Error::Witness("BitZ profile"))?;
    let mut p = jt::prover(b"bitz-r1");
    product::mul_prove_words(&mut p, [&words[0], &words[1], &words[2], &words[3]], &shape)?;
    Ok(p.narg().to_vec())
}

/// The stage's verifier on `narg` under `profile`.
fn stage_check(narg: &[u8], profile: &Profile) -> Result<Vec<Claim>> {
    let mut v = jt::verifier(b"bitz-r1", narg);
    let out = product::mul_verify(&mut v, L, &product::bitz_params(profile, L)?)?;
    v.finish()?;
    Ok(out)
}

/// The profiles no parameter set admits: r₁ outside 12..=20 (11 and 21 next to it).
fn unspecified() -> Vec<Profile> {
    vec![
        profile(0),
        profile(8),
        profile(11),
        profile(21),
        profile(40),
        profile(usize::MAX),
    ]
}

/// The product stage checks the selected profile and rejects unsupported parameters.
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
}

/// The product stage under Method 2 (bitz.md M18): its proof verifies under its own profile only, and every
/// admitted r₁ takes either method.
#[test]
fn t3_method_is_part_of_the_parameter_set() {
    let words = product_words(0x76, false);
    let m2 = |r1| Profile { r1, method: bitz::Method::Method2 };
    let narg = stage_proof(&words, &Profile::METHOD2).unwrap();
    stage_check(&narg, &Profile::METHOD2).expect("verified under Method 2");
    assert!(stage_check(&narg, &Profile::SHIPPED).is_err(), "a Method 2 proof verified under Round 1");
    let r1 = stage_proof(&words, &Profile::SHIPPED).unwrap();
    assert!(stage_check(&r1, &Profile::METHOD2).is_err(), "a Round 1 proof verified under Method 2");
    let narg = stage_proof(&words, &m2(12)).unwrap();
    stage_check(&narg, &m2(12)).expect("Method 2 at r₁ = 12");
    for bad in [m2(11), m2(21)] {
        assert!(matches!(stage_proof(&words, &bad), Err(Error::Witness(_))), "{bad:?}");
    }
}

/// The stage's proof of `words` at BitZ's shape `p` (any (t, s) of the table's size), and its verifier at shape `v`.
fn stage_at(words: &[Vec<u64>; 4], p: &bitz::Params) -> Vec<u8> {
    let mut tr = jt::prover(b"bitz-t-rule");
    product::mul_prove_words(&mut tr, [&words[0], &words[1], &words[2], &words[3]], p).unwrap();
    tr.narg().to_vec()
}

fn stage_verdict(narg: &[u8], l: usize, v: &bitz::Params) -> Result<Vec<Claim>> {
    let mut tr = jt::verifier(b"bitz-t-rule", narg);
    let out = product::mul_verify(&mut tr, l, v)?;
    tr.finish()?;
    Ok(out)
}

/// The label binds (t, s): proofs at the rule's shape and at its neighbours of the same size each verify at their own
/// shape only; the stage verifier at the rule's shape accepts only the rule's.
fn check_rule_shape(words: &[Vec<u64>; 4], l: usize) {
    let rule = product::bitz_params(&Profile::SHIPPED, l).unwrap();
    let shapes: Vec<bitz::Params> = [rule.t - 1, rule.t, rule.t + 1]
        .into_iter()
        .filter(|&t| t >= 8 && t <= l + 8)
        .map(|t| bitz::Params::new(t, l + 8 - t))
        .collect();
    for p in &shapes {
        let narg = stage_at(words, p);
        for v in &shapes {
            assert_eq!(stage_verdict(&narg, l, v).is_ok(), p == v, "ℓ {l}: proof at t {} verified at t {}", p.t, v.t);
        }
        let mut tr = jt::verifier(b"bitz-t-rule", &narg);
        let at_rule = product::mul_verify(&mut tr, l, &product::bitz_params(&Profile::SHIPPED, l).unwrap()).and_then(|_| tr.finish());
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
    let rule = product::bitz_params(&Profile::SHIPPED, l).unwrap();
    assert_eq!((rule.t, rule.s), (18, 13));
    let words = product_words_at(0x7a6, l);
    check_rule_shape(&words, l);
    bitz::forge::FOLDS.with(|c| *c.borrow_mut() = Some(Box::new(|qp, f| f[f.len() - 1] += qp)));
    let narg = stage_at(&words, &rule);
    bitz::forge::FOLDS.with(|c| *c.borrow_mut() = None);
    assert!(stage_verdict(&narg, l, &rule).is_err(), "a fold moved by q′ at t = 18, s = 13");
}
