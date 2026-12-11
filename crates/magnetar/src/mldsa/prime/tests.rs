// SPDX-License-Identifier: MIT OR Apache-2.0
//! The prime lane on real signatures: completeness, refusal of violating words, the linear families' soundness
//! through BitZ, and the output claim's binding to W (V10.2, V10.4).

use super::*;
use crate::field::eq::eq_table_par;
use super::super::reference;
use super::super::tests::signed;
use crate::protocol::{jt, K};
use sha3::Digest;

fn calls(n: usize, seed: u64) -> Vec<Words> {
    (0..n)
        .map(|i| {
            let (pk, mu, sig) = signed(seed + i as u64);
            witness(&reference::verify(&pk, &mu, &sig).expect("fixed streams suffice"))
        })
        .collect()
}

/// W's stand-in commitment (the PCS's job in the full lane): a digest of the bit matrix, bound before any challenge.
fn statement(lay: &Layout, calls: &[Words]) -> Vec<u8> {
    let mut h = sha3::Sha3_256::new();
    for w in calls {
        for x in w.bits(lay) {
            h.update(x.to_le_bytes());
        }
    }
    h.finalize().to_vec()
}

/// W's multilinear extension over K at `point` (flat index b + 2^t·c): what W's opening would prove.
fn w_mle(m: &bitz::BitMatrix, point: &[K]) -> K {
    let e = eq_table_par(point);
    let (t, s) = (m.log_rows(), m.log_cols());
    let mut acc = K::from_raw(0);
    for (i, &word) in m.words().iter().enumerate() {
        let (wr, c) = (i >> s, i & ((1 << s) - 1));
        let mut x = word;
        while x != 0 {
            let j = x.trailing_zeros() as usize;
            acc += e[(wr * 64 + j) + (c << t)];
            x &= x - 1;
        }
    }
    acc
}

fn run(lay: &Layout, calls: &[Words]) -> Result<(Vec<u8>, WClaim)> {
    let st = statement(lay, calls);
    let mut tr = jt::prover(&st);
    let out = prove(&mut tr, &st, lay, calls)?;
    Ok((tr.narg().to_vec(), out))
}

fn check(lay: &Layout, calls: &[Words], narg: &[u8]) -> Result<WClaim> {
    let st = statement(lay, calls);
    let mut v = jt::verifier(&st, narg);
    let out = verify(&mut v, &st, lay, Shape::new(calls.len().trailing_zeros() as usize))?;
    v.finish()?;
    Ok(out)
}

#[test]
fn layout_and_ranges() {
    let lay = Layout::new();
    assert!(lay.used <= 1 << LOG_LOCAL);
    assert!(ranges_fit());
    for f in families() {
        assert_eq!(f.f_width(), Layout::width(f.f));
    }
}

#[test]
fn honest_batches_prove_and_bind_to_w() {
    let lay = Layout::new();
    for n in [1usize, 2, 4] {
        let cs = calls(n, 0x100 * n as u64);
        let (narg, out) = run(&lay, &cs).expect("honest proof");
        let got = check(&lay, &cs, &narg).expect("honest proof verifies");
        assert_eq!(got, out);
        let m = bit_matrix(&lay, &cs);
        assert_eq!(w_mle(&m, &out.point), out.value, "the output claim is W's evaluation (n = {n})");
        // Binding: the same claim on a W with one flipped bit fails (what W's opening would catch).
        let mut words = m.words().to_vec();
        words[7] ^= 1 << 3;
        let m2 = bitz::BitMatrix::from_words(m.log_rows(), m.log_cols(), words);
        assert_ne!(w_mle(&m2, &out.point), out.value);
    }
}

/// Words that violate a zerocheck relation are refused by the honest prover before it sends a round.
#[test]
fn violating_rows_are_refused() {
    let lay = Layout::new();
    let mut cs = calls(2, 0x51);
    cs[1].get_mut(Grp::G)[17] += 1;
    assert!(matches!(run(&lay, &cs), Err(Error::Witness(_))));
}

/// A w that breaks only the inverse-NTT family (Decompose rebalanced so every zerocheck row holds) passes the
/// zerocheck; the combined claim is then false, and the honest prover's reshape sumcheck refuses it. (A prover that
/// forges the reshape rounds reaches BitZ, which rejects at µ′'s residue: `attacks::a7`, `attacks::c2`.)
#[test]
fn a_linear_family_violation_is_rejected() {
    let lay = Layout::new();
    let mut cs = calls(2, 0x77);
    let i = (0..K * N).find(|&x| cs[1].get(Grp::R0)[x] + 1 < 2 * GAMMA2 as u64).unwrap();
    cs[1].get_mut(Grp::W)[i] += 1;
    cs[1].get_mut(Grp::R0)[i] += 1;
    assert_eq!(run(&lay, &cs).err(), Some(Error::Witness("reshape: the claim is false")));
}

/// A non-canonical but congruent ẑ (ẑ + q, its family quotient adjusted) is a valid witness: the relations are mod q.
#[test]
fn congruent_representatives_are_accepted() {
    let lay = Layout::new();
    // A coefficient with room below 2^23 for ẑ + q occurs about once or twice per signature: take the first seed with one.
    let (mut cs, k) = (0x99u64..)
        .find_map(|seed| {
            let cs = calls(1, seed);
            let k = (0..L * N).find(|&x| cs[0].get(Grp::Zh)[x] + (Q as u64) < 1 << 23)?;
            Some((cs, k))
        })
        .unwrap();
    cs[0].get_mut(Grp::Zh)[k] += Q as u64;
    cs[0].get_mut(Grp::Fz)[k] -= 1;
    // The pointwise row of ẑ's slot changes by Σ_i Â·q: rebalance G on every polynomial.
    let (j, s) = (k / N, k % N);
    for i in 0..K {
        let a = cs[0].get(Grp::Ah)[(i * L + j) * N + s];
        cs[0].get_mut(Grp::G)[i * N + s] -= a;
    }
    let (narg, _) = run(&lay, &cs).expect("congruent witness");
    assert!(check(&lay, &cs, &narg).is_ok());
}
