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

/// The statement both parties bind: the parameters and the claim.
fn statement(p: &Params, claim: &LinearClaim) -> Vec<u8> {
    let mut h = sha3::Sha3_256::new();
    h.update(format!("{p:?}").as_bytes());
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
