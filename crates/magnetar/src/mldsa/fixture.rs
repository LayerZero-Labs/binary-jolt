// SPDX-License-Identifier: MIT OR Apache-2.0
//! The batch of an ML-DSA guest fixture (`tests/fixtures/mldsa-guests/mldsa-batch-<N>` for ML-DSA-44,
//! `tests/fixtures/mldsa87-guests/mldsa87-batch-<N>` for ML-DSA-87: `params::GUEST_ENTRY`; built by
//! `tools/fixture-guests/mldsa/build.sh`) as the lane's statement, so the lane and the zkVM prove the same signatures.
//!
//! `fixture/input.bin` is the SDK's postcard serialization of the guest's `&[u8]` argument: a varint length, then
//! `batch.bin` (u32 LE N, then N records pk || μ (64 B) || σ, external μ). `fixture/expected.json`
//! has ml-dsa's own verdict for every case. The loader recomputes μ from the generator's key and message derivation
//! (FIPS 204 Algorithm 3 with ctx = "", SHAKE256 by the lane's KAT-tested sponge) where the case keeps pk and M, takes
//! `out` from [`reference::verify`] and checks it against expected.json.
//!
//! Benchmark (the same batch as `e2e_bench --guest <dir>`):
//! `MLDSA_FIXTURE=<dir> MLDSA_PCS=whir|flock|flock-fast cargo test --release --lib mldsa::fixture::e2e::bench -- --ignored --nocapture`
//! (comparison: docs/notes/mldsa-lane-vs-zkvm.md)

use super::batch::Call;
use super::params::{PK_BYTES, SIG_BYTES};
use super::reference;
use super::keccak::Shake;
use std::path::Path;

const RECORD: usize = PK_BYTES + 64 + SIG_BYTES;

/// A fixture's batch and what the zkVM side recorded for it.
pub struct Fixture {
    pub calls: Vec<Call>,
    /// The generator's case name per call (`valid`, `flipped-sig-byte`, ...).
    #[allow(dead_code)] // kept for reports and debugging; the loader checks verdicts itself
    pub cases: Vec<String>,
    /// From program.json's `mldsa` record: Jolt's trace length and RISC-V instruction count of the guest run.
    pub trace_length: Option<u64>,
    #[cfg_attr(not(feature = "pcs-whir"), allow(dead_code))] // read by the WHIR benchmark only
    pub riscv_instructions: Option<u64>,
}

fn shake256(parts: &[&[u8]], out: &mut [u8]) {
    let mut h = Shake::shake256();
    for p in parts {
        h.absorb(p);
    }
    out.copy_from_slice(&h.squeeze(out.len()));
}

/// The generator's per-index derivation (`gen/src/main.rs`: `derive`, `message`), with the set's name in the prefix
/// (`set` = 44 or 87).
fn message(set: u8, i: usize) -> Vec<u8> {
    let mut m = format!("nullstar ML-DSA-{set} batch message {i}: ").into_bytes();
    let mut tail = [0u8; 32];
    shake256(&[b"nullstar/mldsa-batch/v1/", b"msg", &(i as u32).to_le_bytes()], &mut tail);
    m.extend_from_slice(&tail);
    m
}

/// μ = H(H(pk, 64) || 0x00 || 0x00 || M, 64) (FIPS 204 Algorithm 3, ctx = "").
pub fn external_mu(pk: &[u8], m: &[u8]) -> [u8; 64] {
    let mut tr = [0u8; 64];
    shake256(&[pk], &mut tr);
    let mut mu = [0u8; 64];
    shake256(&[&tr, &[0u8], &[0u8], m], &mut mu);
    mu
}

/// Parse the batch of the fixture directory `dir` (the entry, holding `program.json` and `fixture/`).
pub fn load(dir: &Path) -> Fixture {
    let input = std::fs::read(dir.join("fixture/input.bin")).expect("fixture/input.bin");
    // postcard: a LEB128 length, then the bytes.
    let (mut len, mut at) = (0usize, 0usize);
    loop {
        let b = input[at];
        len |= ((b & 0x7f) as usize) << (7 * at);
        at += 1;
        if b & 0x80 == 0 {
            break;
        }
    }
    let batch = &input[at..];
    assert_eq!(batch.len(), len, "input.bin: postcard length");
    let n = u32::from_le_bytes(batch[..4].try_into().unwrap()) as usize;
    assert_eq!(batch.len(), 4 + n * RECORD, "batch.bin: N records");

    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("fixture/expected.json")).expect("fixture/expected.json")).expect("expected.json");
    assert_eq!(expected["n"].as_u64(), Some(n as u64));
    let cases = expected["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), n);

    let mut calls = Vec::with_capacity(n);
    let mut names = Vec::with_capacity(n);
    for (i, case) in cases.iter().enumerate() {
        assert_eq!(case["index"].as_u64(), Some(i as u64));
        let r = &batch[4 + i * RECORD..4 + (i + 1) * RECORD];
        let pk: [u8; PK_BYTES] = r[..PK_BYTES].try_into().unwrap();
        let mu: [u8; 64] = r[PK_BYTES..PK_BYTES + 64].try_into().unwrap();
        let sig: [u8; SIG_BYTES] = r[PK_BYTES + 64..].try_into().unwrap();
        let name = case["case"].as_str().expect("case name").to_string();
        // μ as the generator computes it, where the case leaves pk and M alone (wrong-key swaps pk after μ).
        // The message prefix names the set; the ML-DSA-87 generator may keep ML-DSA-44's, so either is accepted.
        let mu_of = |j: usize| [super::params::SET_ID, 44].map(|set| external_mu(&pk, &message(set, j)));
        match name.as_str() {
            "wrong-message" => assert!(mu_of(i + 1_000_000).contains(&mu), "μ of case {i}"),
            "wrong-key" => {}
            _ => assert!(mu_of(i).contains(&mu), "μ of case {i}"),
        }
        let out = reference::verify(&pk, &mu, &sig).expect("the fixed streams suffice").out;
        assert_eq!(Some(out), case["valid"].as_bool(), "case {i} ({name}): the lane's reference verdict vs ml-dsa");
        calls.push(Call::new(pk, mu, sig, out));
        names.push(name);
    }
    let valid = calls.iter().filter(|c| c.out).count() as u64;
    assert_eq!(expected["valid_count"].as_u64(), Some(valid));

    let program: Option<serde_json::Value> =
        std::fs::read(dir.join("program.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
    let rec = |k: &str| program.as_ref().and_then(|p| p["mldsa"][k].as_u64());
    Fixture { calls, cases: names, trace_length: rec("trace_length"), riscv_instructions: rec("riscv_instructions") }
}

#[cfg(test)]
fn fixtures_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

/// The checked-in fixtures parse, and the lane's reference verifier agrees with ml-dsa on every case.
#[test]
fn checked_in_fixtures_load() {
    for n in [1usize, 4, 32] {
        let dir = fixtures_dir().join(format!("{}-{n}", super::params::GUEST_ENTRY));
        if !dir.exists() {
            continue;
        }
        let f = load(&dir);
        assert_eq!(f.calls.len(), n);
        assert!(f.trace_length.is_some());
    }
}

#[cfg(feature = "pcs-whir")]
mod e2e {
    use super::*;
    use super::super::batch::{prove, verify, witness};
    use crate::pcs::Pcs;
    use std::time::Instant;

    /// `MLDSA_FIXTURE=<dir> MLDSA_PCS=whir|flock|flock-fast MLDSA_REPS=1 cargo test --release --lib
    /// mldsa::fixture::e2e::bench -- --ignored --nocapture` (peak RSS: run under `/usr/bin/time -l`).
    #[test]
    #[ignore = "benchmark"]
    fn bench() {
        match std::env::var("MLDSA_PCS").as_deref() {
            #[cfg(feature = "pcs-flock")]
            Ok("flock") => bench_with::<crate::pcs::flock::FlockSlim>("flock (Ligerito, slim)"),
            #[cfg(feature = "pcs-flock")]
            Ok("flock-fast") => bench_with::<crate::pcs::flock::FlockFast>("flock (Ligerito, fast)"),
            _ => bench_with::<crate::pcs::hash::DefaultHash>("WHIR rate 1/4"),
        }
    }

    fn bench_with<B: Pcs>(name: &str) {
        let dir = std::env::var("MLDSA_FIXTURE").unwrap_or_else(|_| fixtures_dir().join(format!("{}-4", super::super::params::GUEST_ENTRY)).display().to_string());
        let reps: usize = std::env::var("MLDSA_REPS").ok().and_then(|r| r.parse().ok()).unwrap_or(1);
        // Time the verifier as a release build runs it: without the test-only vacuity probe.
        crate::pcs::channel::VACUITY_PROBE.store(false, std::sync::atomic::Ordering::Relaxed);
        let t0 = Instant::now();
        let f = load(Path::new(&dir));
        let valid = f.calls.iter().filter(|c| c.out).count();
        eprintln!(
            "fixture: {dir}: N = {}, {valid} valid, zkVM trace_length = {:?}, riscv_instructions = {:?} (load {:.2} s)",
            f.calls.len(),
            f.trace_length,
            f.riscv_instructions,
            t0.elapsed().as_secs_f64()
        );
        eprintln!("PCS: {name}");
        let t0 = Instant::now();
        let (circ, _) = super::super::circuit::build();
        eprintln!("circuit build: {:.2} s, {} rows", t0.elapsed().as_secs_f64(), circ.rows.len());
        for rep in 0..reps {
            let t0 = Instant::now();
            let (bits, words) = witness(&f.calls);
            let tw = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (narg, r) = prove::<B>(&f.calls, &circ, &bits, &words).expect("honest");
            let tp = t0.elapsed().as_secs_f64();
            drop((bits, words));
            let t0 = Instant::now();
            verify::<B>(&f.calls, &narg).expect("verifies");
            let tv = t0.elapsed().as_secs_f64();
            // A flipped verdict is rejected (the statement is bound).
            let mut forged = f.calls.clone();
            forged[0].out = !forged[0].out;
            assert!(verify::<B>(&forged, &narg).is_err());
            println!(
                "rep={rep} n={} valid={valid} pcs={name} witness_ms={:.0} prove_ms={:.0} verify_ms={:.0} bytes={} commit_ms={:.0} f2_ms={:.0} keccak_ms={:.0} prime_ms={:.0} open_ms={:.0}",
                f.calls.len(),
                tw * 1e3,
                tp * 1e3,
                tv * 1e3,
                narg.len(),
                r.commit * 1e3,
                r.f2 * 1e3,
                r.keccak * 1e3,
                r.prime * 1e3,
                r.open * 1e3
            );
        }
    }
}
