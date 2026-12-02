//! `jolt-transcript`'s proof-of-work hook falls back to the sequential scan whenever an installed search declines
//! (`None`), answers with a nonce outside the range, or answers with a nonce in the range whose check fails (review
//! m3): the proof bytes must be the sequential scan's, and the verifier accepts them. (A search that returns a
//! passing nonce other than the least would change the bytes: that is its contract, which `pow`'s tests
//! check.) Its own process, because the hook is process-wide; the transcripts are built without `jt::prover`, which
//! would install BitZ's search.
use binary_jolt::pow::{search_nonce_oracle, sponge_state, KeccakPow};
use binary_jolt::protocol::{jt, ProverTr, VerifierTr, K};

fn leb128(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

/// The least nonce whose check fails at this sponge state (the first or second candidate, almost always).
fn failing_nonce(sponge: &dyn std::any::Any, bits: u32) -> Option<u64> {
    let (state, absorb) = sponge_state::read(sponge.downcast_ref::<jolt_transcript::Keccak>()?)?;
    let m = KeccakPow::new(&state, absorb, bits)?;
    (0..64).find(|&n| m.check_word(n) & ((1 << bits) - 1) != 0)
}

/// A wrong search, by difficulty: out of range, declining, or in range and failing.
fn wrong_search(sponge: &dyn std::any::Any, bits: u32, _: jolt_transcript::PowProbe) -> Option<u64> {
    match bits % 3 {
        0 => Some(u64::MAX),
        1 => None,
        _ => Some(failing_nonce(sponge, bits).expect("a failing nonce below 64")),
    }
}

/// The statement bytes unframed, as `jt::prover` absorbs them.
struct Unframed<'a>(&'a [u8]);

impl jolt_transcript::Encoding for Unframed<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0
    }
}

/// The prover transcript of `jt::prover`, without installing BitZ's search.
fn prover(statement: &[u8], pre: usize) -> jt::P<jt::ProverState> {
    let mut t = jt::P::new(jolt_transcript::prover_transcript::<jolt_transcript::Keccak>(&jt::SESSION, &Unframed(statement)));
    for i in 0..pre {
        t.send(&[K::from_raw(0x9e37_79b9 * (i as u128 + 1))]);
    }
    t
}

#[test]
fn a_wrong_search_falls_back_to_the_least_nonce() {
    assert!(jolt_transcript::set_pow_search(wrong_search));
    for i in 0..40usize {
        let statement = vec![i as u8; i % 7];
        let mut t = prover(&statement, i % 4);
        let mut sent = Vec::new();
        for bits in [4u32, 5, 6, 8, 9, 11, 12] {
            let want = search_nonce_oracle(&t, bits);
            if bits % 3 == 2 {
                let failing = failing_nonce(&t.0.duplex_sponge_state, bits).unwrap();
                assert_ne!(failing, want, "state {i} bits {bits}: the wrong answer is in range and fails");
            }
            let before = t.narg().len();
            t.grind(bits);
            assert_eq!(&t.narg()[before..], &leb128(want)[..], "state {i} bits {bits}");
            sent.push(bits);
            t.challenge();
        }
        let narg = t.narg().to_vec();
        let mut v = jt::verifier(&statement, &narg);
        v.recv(i % 4).unwrap();
        for bits in sent {
            v.check_grind(bits).unwrap();
            v.challenge();
        }
        v.finish().unwrap();
    }
}
