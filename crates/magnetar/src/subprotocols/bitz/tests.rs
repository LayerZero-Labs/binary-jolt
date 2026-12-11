// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{arith::{Mont, Nat}, *};
use crate::protocol::{jt, TestRng};
use sha3::Digest;

/// Σ_{b,c} rows[b]·cols[c]·bit(b, c) mod q, by exact naturals.
fn oracle_claim(bits: &BitMatrix, rows: &[u128], cols: &[u128], q: u128) -> u128 {
    let mut total = Nat::zero();
    for (c, &col) in cols.iter().enumerate() {
        let mut f = Nat::zero();
        for (b, &row) in rows.iter().enumerate() {
            if bits.bit(b, c) {
                f.add_u128(row);
            }
        }
        total.add_assign(&f.mul_u128(col));
    }
    total.rem(&Mont::new(q))
}

fn random_bits(rng: &mut TestRng, t: usize, s: usize) -> BitMatrix {
    let words: Vec<u64> = (0..(1usize << (t + s)) / 64).map(|_| rng.next_u64() & rng.next_u64() | (rng.next_u64() & 0x0101)).collect();
    BitMatrix::from_words(t, s, words)
}

fn random_claim(rng: &mut TestRng, p: &Params, bits: &BitMatrix) -> LinearClaim {
    let wide = |rng: &mut TestRng| (((rng.next_u64() as u128) << 64) | rng.next_u64() as u128) % Q;
    let rows: Vec<u128> = (0..1 << p.t).map(|_| wide(rng)).collect();
    let cols: Vec<u128> = (0..1 << p.s).map(|_| wide(rng)).collect();
    let target = oracle_claim(bits, &rows, &cols, Q);
    LinearClaim { rows, cols, target }
}

/// The statement both parties bind: the parameters and the claim. Round 1's is the one from before `Params::method`
/// existed (so the pinned proof bytes stay); Method 2 appends its method.
fn statement(p: &Params, claim: &LinearClaim) -> Vec<u8> {
    let mut h = sha3::Sha3_256::new();
    h.update(format!("Params {{ t: {}, s: {}, mat_log: {}, post_grind: {} }}", p.t, p.s, p.mat_log, p.post_grind).as_bytes());
    if p.method != Method::Round1 {
        h.update(format!("{:?}", p.method).as_bytes());
    }
    for x in claim.rows.iter().chain(&claim.cols).chain([&claim.target]) {
        h.update(x.to_le_bytes());
    }
    h.finalize().to_vec()
}

fn run(p: &Params, claim: &LinearClaim, bits: &BitMatrix) -> (Vec<u8>, BitClaim) {
    let st = statement(p, claim);
    let mut tr = jt::prover(&st);
    let (out, _) = prove(&mut tr, p, claim, bits).expect("honest proof");
    (tr.narg().to_vec(), out)
}

fn check(p: &Params, claim: &LinearClaim, narg: &[u8]) -> crate::protocol::Result<BitClaim> {
    let st = statement(p, claim);
    let mut v = jt::verifier(&st, narg);
    let out = verify(&mut v, p, claim)?;
    v.finish()?;
    Ok(out)
}

/// The post-GKR rounds' grinding is at least [`reduce::G_POST`] (their loss is 2): both parties refuse parameters
/// with less, before any message (a caller-supplied `post_grind` of 0 would price each round at 2^-127).
#[test]
fn post_grind_below_its_loss_is_refused() {
    let mut rng = TestRng(0x9057);
    let mut p = Params::new(7, 3);
    let bits = random_bits(&mut rng, p.t, p.s);
    let claim = random_claim(&mut rng, &p, &bits);
    let (narg, out) = run(&p, &claim, &bits);
    assert_eq!(check(&p, &claim, &narg), Ok(out), "honest at G_POST");
    p.post_grind = reduce::G_POST - 1;
    assert_eq!(check(&p, &claim, &narg), Err(Error::Reject("bitz: unsupported parameters")));
    assert!(prove(&mut jt::prover(&statement(&p, &claim)), &p, &claim, &bits).is_err(), "prover");
}

/// The proof bytes at shapes that take every GKR path (direct cross sums at s ≤ 6 and the bucket pass above, levels
/// 4–5 from level-3 products, stored levels, and with a small `mat_log` the lookup rounds after the bit rounds) and
/// Round 1's grind, pinned to the prover that built the T3 table and bucketed every cross sum: prover-only changes must
/// leave them unchanged. First 12 bytes of SHA3-256 of the NARG string.
#[test]
fn proof_bytes_are_pinned() {
    const PINS: [(usize, usize, usize, &str); 14] = [
        (6, 0, gkr::MAT_LOG, "7d51fbebdc08bfcb0d97bc8b"),
        (7, 3, gkr::MAT_LOG, "b4e65a5b22c6aba27f3cdf77"),
        (8, 0, gkr::MAT_LOG, "9b3566977e1f5440c087d570"),
        (8, 6, gkr::MAT_LOG, "66b7e87ba0c348fdf70f378c"),
        (9, 7, gkr::MAT_LOG, "f61574ce3641b4a6263e1a5b"),
        (10, 2, gkr::MAT_LOG, "ef79c5b8993c5b6c6d405fd4"),
        (11, 6, gkr::MAT_LOG, "64d45c3f93ce8b2298ab4279"),
        (12, 9, gkr::MAT_LOG, "f3a1c91a6172a9c0e98af7c7"),
        (13, 4, gkr::MAT_LOG, "34e5097949c6ebcfeee60c45"),
        (6, 0, 1, "59b3544ea0335886189ef196"),
        (7, 3, 4, "175513530d3d5f72baaf3f12"),
        (8, 6, 8, "0e517e91d843abc80cf3d5cc"),
        (9, 7, 10, "09cd2ff0c6d035ab0bfe4a7c"),
        (12, 9, 12, "f86724f8aa45ab123d05cc0e"),
    ];
    let mut rng = TestRng(0xb17_2ba7e);
    let got: Vec<(usize, usize, usize, String)> = PINS
        .iter()
        .map(|&(t, s, mat_log, _)| {
            let p = Params { mat_log, ..Params::new(t, s) };
            let bits = random_bits(&mut rng, t, s);
            let claim = random_claim(&mut rng, &p, &bits);
            let (narg, out) = run(&p, &claim, &bits);
            assert_eq!(check(&p, &claim, &narg), Ok(out), "t={t} s={s} mat_log={mat_log}");
            (t, s, mat_log, sha3::Sha3_256::digest(&narg).iter().take(12).map(|b| format!("{b:02x}")).collect())
        })
        .collect();
    let want: Vec<(usize, usize, usize, String)> = PINS.iter().map(|&(t, s, m, pin)| (t, s, m, pin.to_string())).collect();
    assert_eq!(got, want);
}

// ---------------------------------------------------------------------------------------------
// Method 2 (bitz.md M18)
// ---------------------------------------------------------------------------------------------

fn m2(t: usize, s: usize) -> Params {
    Params { method: Method::Method2, ..Params::new(t, s) }
}

/// A Method 2 proof of `claim` whose fold message `forge` rewrites (honest images and GKR), checked by the verifier.
fn m2_forged(p: &Params, claim: &LinearClaim, bits: &BitMatrix, forge: impl Fn(&mut [method2::Fold]) + 'static) -> crate::protocol::Result<BitClaim> {
    method2::forge::FOLDS.with(|c| *c.borrow_mut() = Some(Box::new(forge)));
    let (narg, _) = run(p, claim, bits);
    method2::forge::FOLDS.with(|c| *c.borrow_mut() = None);
    check(p, claim, &narg)
}

/// Honest Method 2 proofs verify at shapes that take every GKR path of the stacked tree (stored levels, levels 4–5,
/// the bucket pass, lookup rounds with a small `mat_log`, s = 0 and an odd column count), and the output claim is the
/// bits' multilinear extension at the output point.
#[test]
fn method2_completeness() {
    let mut rng = TestRng(0x3e72);
    for &(t, s, mat_log) in &[
        (6, 0, gkr::MAT_LOG),
        (7, 3, gkr::MAT_LOG),
        (8, 1, gkr::MAT_LOG),
        (9, 7, gkr::MAT_LOG),
        (11, 6, gkr::MAT_LOG),
        (12, 9, gkr::MAT_LOG),
        (7, 3, 4),
        (9, 7, 10),
        (12, 9, 12),
    ] {
        let p = Params { mat_log, ..m2(t, s) };
        let bits = random_bits(&mut rng, t, s);
        let claim = random_claim(&mut rng, &p, &bits);
        let (narg, out) = run(&p, &claim, &bits);
        assert_eq!(check(&p, &claim, &narg), Ok(out.clone()), "t={t} s={s} mat_log={mat_log}");
        let flat: Vec<K> = (0..1usize << (t + s)).map(|i| K::from_raw(bits.bit(i % (1 << t), i >> t) as u128)).collect();
        assert_eq!(
            crate::field::eq::eq_table(&out.point).iter().zip(&flat).fold(K::from_raw(0), |a, (&e, &b)| a + e * b),
            out.value,
            "bit claim t={t} s={s}"
        );
        let r1 = Params { mat_log, ..Params::new(t, s) };
        assert!(check(&r1, &claim, &narg).is_err(), "a Method 2 proof verified as Round 1");
        let (narg1, _) = run(&r1, &claim, &bits);
        assert!(check(&p, &claim, &narg1).is_err(), "a Round 1 proof verified as Method 2");
    }
}

/// The message checks: a false target, a fold or digit outside its range, and nonzero padding are rejected before
/// any challenge.
#[test]
fn method2_rejects_bad_messages() {
    let mut rng = TestRng(0x3e73);
    let (t, s) = (8, 0);
    let p = m2(t, s);
    let bits = random_bits(&mut rng, t, s);
    let claim = random_claim(&mut rng, &p, &bits);
    let wrong = LinearClaim { target: (claim.target + 1) % Q, ..claim.clone() };
    let (narg, _) = run(&p, &wrong, &bits);
    assert_eq!(check(&p, &wrong, &narg), Err(Error::Reject("bitz method 2: fold reconstruction")), "wrong µ");
    let at = |hi: u128, a: u128| m2_forged(&p, &claim, &bits, move |f| f[0] = method2::Fold { hi, a, ..f[0] });
    assert_eq!(at(1 << t, 0), Err(Error::Reject("bitz method 2: fold field out of range")), "high part ≥ ℓ₁");
    assert_eq!(at(0, 1 << t), Err(Error::Reject("bitz method 2: fold field out of range")), "digit ≥ ℓ₁");
    // A high part below ℓ₁ but F_c above (q − 1)·ℓ₁.
    let over = m2_forged(&p, &claim, &bits, move |f| f[0] = method2::Fold { lo: u128::MAX, hi: (1 << t) - 1, ..f[0] });
    assert_eq!(over, Err(Error::Reject("bitz method 2: fold out of range")), "F_c > (q − 1)·ℓ₁");
    let (narg, _) = run(&p, &claim, &bits);
    let mut v = jt::verifier(&statement(&p, &claim), &narg);
    let mut msg = v.recv(method2::message_len(s)).unwrap();
    msg[1] = K::from_raw(msg[1].to_raw() | 1 << 64);
    assert_eq!(method2::decode(&msg, s, t), Err(Error::Reject("bitz method 2: nonzero padding")));
}

/// Folds consistent with a false target are caught by the exponent step. A tampered digit a_c, a fold off by one, and
/// a fold shifted by ord(g) = 2^128 − 1 (invisible to the first batch: g^(F + ord g) = g^F) with the target moved to
/// match: the second batch (modulo ℓ₁) rejects the last one.
#[test]
fn method2_rejects_forged_folds() {
    let mut rng = TestRng(0x3e74);
    let (t, s) = (9, 3);
    let p = m2(t, s);
    let bits = random_bits(&mut rng, t, s);
    let claim = random_claim(&mut rng, &p, &bits);
    let mq = Mont::new(Q);
    let honest = method2::folds(&bits, &claim.rows);
    // The target that makes Σ_c u2[c]·F′_c the claim, for forged folds F′.
    let retarget = |forged: &[method2::Fold]| LinearClaim {
        target: fold::dot_mod(&mq, &claim.cols, &forged.iter().map(|f| mq.reduce_wide(f.lo, f.hi)).collect::<Vec<_>>()),
        ..claim.clone()
    };
    let c = 2;
    let gkr_reject = |r: crate::protocol::Result<BitClaim>, what: &str| {
        assert!(matches!(r, Err(Error::Reject(m)) if m.starts_with("bitz gkr") || m.starts_with("bitz reduce")), "{what}: {r:?}");
    };
    // The digit.
    let mut f = honest.clone();
    f[c].a ^= 1;
    gkr_reject(m2_forged(&p, &retarget(&f), &bits, move |x| x[c].a ^= 1), "tampered a_c");
    // A fold off by one (lo + 1, digit kept).
    assert!(honest[c].lo < u128::MAX);
    let mut f = honest.clone();
    f[c].lo += 1;
    gkr_reject(m2_forged(&p, &retarget(&f), &bits, move |x| x[c].lo += 1), "wrong fold");
    // F + (2^128 − 1): lo − 1, hi + 1; same exponent, so the first batch's roots are the honest ones.
    let shift = |x: &mut method2::Fold| {
        x.lo -= 1;
        x.hi += 1;
    };
    assert!(honest[c].lo > 0 && honest[c].hi + 1 < 1 << t && honest[c].lo & ((1 << t) - 1) != 0);
    let mut f = honest.clone();
    shift(&mut f[c]);
    assert_eq!(f[c].exponent(), honest[c].exponent());
    gkr_reject(m2_forged(&p, &retarget(&f), &bits, move |x| shift(&mut x[c])), "fold + ord(g)");
    // Honest folds against the retargeted (false) claim: the reconstruction.
    assert_eq!(m2_forged(&p, &retarget(&f), &bits, |_| ()), Err(Error::Reject("bitz method 2: fold reconstruction")));
}

/// The profile encodes its method; the product stage binds it in its label, and a stage proof under one method does
/// not verify under the other.
#[test]
fn method2_profile_encoding() {
    assert_eq!(Profile::SHIPPED.encode()[8], 1);
    assert_eq!(Profile::METHOD2.encode()[8], 2);
    assert_eq!(Profile::METHOD2.params(17, 13).method, Method::Method2);
    assert_eq!(Profile::SHIPPED.params(17, 13), Params::new(17, 13));
    assert_eq!(m2(17, 13).zeta_grind(), crate::protocol::grind_bits(14));
    assert!(m2(33, 0).check().is_err() && m2(32, 0).check().is_ok());
}
