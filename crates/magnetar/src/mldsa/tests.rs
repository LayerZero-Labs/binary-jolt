// SPDX-License-Identifier: MIT OR Apache-2.0
//! The reference verifier against RustCrypto's `ml-dsa` (V10.1), and the Keccak sponge against known answers.

use super::keccak::Shake;
use super::params::*;
use super::reference::{self, intt, ntt};
use crate::protocol::TestRng;
use ml_dsa::{EncodedSignature, Signature, SigningKey};

/// One signed call: (pk, μ, σ) from a deterministic seed.
pub(crate) fn signed(seed: u64) -> ([u8; PK_BYTES], [u8; 64], [u8; SIG_BYTES]) {
    let mut rng = TestRng(seed | 1);
    let xi: [u8; 32] = std::array::from_fn(|_| rng.next_u64() as u8);
    let mu: [u8; 64] = std::array::from_fn(|_| rng.next_u64() as u8);
    let sk = SigningKey::<Scheme>::from_seed(&xi.into());
    let pk: [u8; PK_BYTES] = sk.expanded_key().verifying_key().encode().as_slice().try_into().unwrap();
    // The fixed-length variant (V17) checks μ against the record's message, which test calls leave zero: μ is then the
    // zero message's.
    let mu = if MSG_BYTES != 0 { reference::mu_of(&reference::tr_of(&pk).0, &[0; MSG_BYTES]).0 } else { mu };
    let sig: [u8; SIG_BYTES] = sk.expanded_key().sign_mu_deterministic(&mu.into()).encode().as_slice().try_into().unwrap();
    (pk, mu, sig)
}

/// The oracle's verdict on raw bytes (a signature that does not decode is invalid).
fn oracle(pk: &[u8; PK_BYTES], mu: &[u8; 64], sig: &[u8; SIG_BYTES]) -> bool {
    let vk = ml_dsa::VerifyingKey::<Scheme>::decode(&pk.as_slice().try_into().unwrap());
    let enc = EncodedSignature::<Scheme>::try_from(sig.as_slice()).unwrap();
    Signature::<Scheme>::decode(&enc).is_some_and(|s| vk.verify_mu(&(*mu).into(), &s))
}

#[test]
fn shake_known_answers() {
    let hex = |v: Vec<u8>| v.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(hex(Shake::shake128().squeeze(16)), "7f9c2ba4e88f827d616045507605853e");
    assert_eq!(hex(Shake::shake256().squeeze(16)), "46b9dd2b0ba88d13233b3feb743eeb24");
    // A message longer than one block, squeezed past one block: one absorb, the padded block, two more squeezes.
    let mut s = Shake::shake128();
    s.absorb(&[0xa3; 200]);
    let _ = s.squeeze(400);
    assert_eq!(s.perms.len(), 1 + 1 + 2);
}

/// The lane's permutation against the transcript's own Keccak-f[1600] (`pow::keccak`).
#[test]
fn f1600_matches_the_transcript_permutation() {
    let mut rng = TestRng(0xf1600);
    for _ in 0..16 {
        let a: [u64; 25] = std::array::from_fn(|_| rng.next_u64());
        let (mut x, mut y) = (a, a);
        super::keccak::f1600(&mut x);
        crate::pow::keccak::f1600(&mut y);
        assert_eq!(x, y);
    }
}

#[test]
fn ntt_round_trips_and_multiplies_negacyclically() {
    let mut rng = TestRng(0x4e77);
    let a: [u32; N] = std::array::from_fn(|_| (rng.next_u64() % Q as u64) as u32);
    let b: [u32; N] = std::array::from_fn(|_| (rng.next_u64() % Q as u64) as u32);
    assert_eq!(intt(&ntt(&a)), a);
    let (ah, bh) = (ntt(&a), ntt(&b));
    let prod = intt(&std::array::from_fn(|k| reference::mulq(ah[k], bh[k])));
    // Schoolbook product mod (X^256 + 1, q).
    let mut want = [0i128; N];
    for i in 0..N {
        for j in 0..N {
            let v = a[i] as i128 * b[j] as i128;
            if i + j < N {
                want[i + j] += v;
            } else {
                want[i + j - N] -= v;
            }
        }
    }
    assert_eq!(prod, want.map(|x| x.rem_euclid(Q as i128) as u32));
}

#[test]
fn reference_matches_the_oracle_on_valid_signatures() {
    for seed in 0..8 {
        let (pk, mu, sig) = signed(seed);
        let t = reference::verify(&pk, &mu, &sig).expect("fixed streams suffice");
        assert!(t.out, "seed {seed}");
        assert!(oracle(&pk, &mu, &sig));
        assert_eq!(t.perms.len(), K * L * EXPANDA_BLOCKS + BALL_BLOCKS + super::circuit::CHALLENGE_BLOCKS + super::circuit::TR_BLOCKS + super::circuit::MSG_BLOCKS, "seed {seed}");
    }
}

#[test]
fn reference_matches_the_oracle_on_tampered_inputs() {
    let (pk, mu, sig) = signed(0x7a);
    let hint_at = CTILDE_BYTES + L * Z_POLY_BYTES;
    let mut cases: Vec<(&str, [u8; PK_BYTES], [u8; 64], [u8; SIG_BYTES])> = Vec::new();
    let mut s = sig;
    s[0] ^= 1;
    cases.push(("c̃ bit", pk, mu, s));
    let mut m = mu;
    m[5] ^= 0x10;
    cases.push(("μ bit", pk, m, sig));
    let mut s = sig;
    s[CTILDE_BYTES + 100] ^= 0x04;
    cases.push(("z bit", pk, mu, s));
    // z coefficient 0 of z_0 at the encoding 0, i.e. z = γ₁ (out of the norm bound).
    let mut s = sig;
    s[CTILDE_BYTES] = 0;
    s[CTILDE_BYTES + 1] = 0;
    s[CTILDE_BYTES + 2] &= !((1u8 << (Z_BITS - 16)) - 1);
    cases.push(("z = γ₁", pk, mu, s));
    let mut p = pk;
    p[40] ^= 0x01;
    cases.push(("t1 bit", p, mu, sig));
    let mut p = pk;
    p[3] ^= 0x80;
    cases.push(("ρ bit", p, mu, sig));
    // Malformed hints: a count above ω, decreasing counts, an unused index byte set, a repeated index.
    let mut s = sig;
    s[hint_at + OMEGA] = OMEGA as u8 + 1;
    cases.push(("hint count > ω", pk, mu, s));
    let mut s = sig;
    s[hint_at + OMEGA + K - 1] = 0;
    cases.push(("hint counts decrease", pk, mu, s));
    let mut s = sig;
    s[hint_at + OMEGA - 1] = 7;
    cases.push(("hint padding", pk, mu, s));
    let mut s = sig;
    let n0 = s[hint_at + OMEGA] as usize;
    if n0 >= 2 {
        s[hint_at + 1] = s[hint_at];
        cases.push(("hint repeated index", pk, mu, s));
    }
    for (name, pk, mu, sig) in cases {
        let t = reference::verify(&pk, &mu, &sig).expect("fixed streams suffice");
        assert_eq!(t.out, oracle(&pk, &mu, &sig), "{name}");
        assert!(!t.out, "{name} must be invalid");
    }
}

/// V3 step 8's equivalence, for every w < q and h ∈ {0, 1}: the lanes' Decompose (the prime lane's unadjusted
/// w + γ₂ − 1 = 2γ₂·u + R0 with 0 ≤ R0 < 2γ₂ and u ≤ M, M = (q − 1)/(2γ₂)) followed by the F2 lane's
/// w1′ = (u + h·(2·[R0 ≥ γ₂] − 1)) mod M equals FIPS 204's Decompose followed by UseHint, corner case included; and
/// (u, R0) is the only pair R0's range admits.
#[test]
fn lane_use_hint_equals_fips_for_every_w() {
    let (g2, m) = (GAMMA2 as i64, W1_MOD as i64);
    for w in 0..Q as i64 {
        let mut r0 = w % (2 * g2);
        if r0 > g2 {
            r0 -= 2 * g2;
        }
        let u = (w - r0) / (2 * g2);
        let big_r0 = r0 + g2 - 1;
        assert!((0..2 * g2).contains(&big_r0) && (0..=m).contains(&u), "w = {w}");
        // With 0 ≤ R0 < 2γ₂ the pair is the quotient and remainder of w + γ₂ − 1 by 2γ₂: the only one.
        assert_eq!((u, big_r0), ((w + g2 - 1) / (2 * g2), (w + g2 - 1) % (2 * g2)), "w = {w}");
        let pos = big_r0 >= g2;
        for h in [false, true] {
            let lane = (u + if h { if pos { 1 } else { -1 } } else { 0 }).rem_euclid(m) as u32;
            assert_eq!(lane, reference::use_hint(h, w as u32), "w = {w}, h = {h}");
        }
    }
}
