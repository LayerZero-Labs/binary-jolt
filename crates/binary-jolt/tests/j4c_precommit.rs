//! J4c: the trusted-advice provider's tool (`jolt_trusted_advice`) end to end under the build's default backend
//! (`pcs::DefaultPcs`, plan §2.15 item 17), through J4m's slot-local `slots::precommit` at `slots::committed_log`'s
//! size (J7.3, J10.3, J10.5):
//! - the tool commits C_T and prints J4.3 item 7's digest of its encoding under the Jolt backend byte, which is J4s's
//!   `statement_jolt::trusted_advice_digest`; the encoding decodes as the trusted slot under the backend's key for the
//!   slot's one-slot layout, and equals an in-process precommit of the same string (deterministic, slot-local);
//! - another string gives another C_T; a string longer than s_T and a configuration Jolt's layout refuses are refused
//!   (exit 2, no commitment written).
//!
//! The proof-level forgeries through precommit (a run reading another string than the committed one) are in
//! `prover::advice::forgery_tests::the_provider_precommits_c_t` (the default backend too). Set BINARY_SOURCE_CATALOG_CACHE for Akita's catalog.
#![cfg(any(feature = "default-pcs-akita", feature = "default-pcs-whir", feature = "default-pcs-flock"))]

use binary_jolt::pcs::{DefaultPcs, KeyEnv, Layout, Lifetime, Pcs, Role};
use binary_jolt::prover::advice::{trusted_digest, trusted_slot_spec, TrustedAdvice, TRUSTED_SLOT};
use binary_jolt::prover::params::Backend;
use binary_jolt::prover::slots;
use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("j4c_precommit").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn string(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_mul(31).wrapping_add(i as u8) | 1).collect()
}

/// Runs the tool on a program.json with `max_trusted_advice_size` and the string; (exit code, stdout, C_T's encoding).
fn tool(dir: &Path, max_trusted: u64, s: &[u8]) -> (i32, String, Option<Vec<u8>>) {
    let json = format!(
        r#"{{"mem_conf": {{"heap_size": 4096, "stack_size": 4096, "max_input_size": 16, "max_output_size": 16, "max_trusted_advice_size": {max_trusted}, "max_untrusted_advice_size": 64}}}}"#
    );
    std::fs::write(dir.join("program.json"), json).unwrap();
    std::fs::write(dir.join("trusted_advice.bin"), s).unwrap();
    let _ = std::fs::remove_file(dir.join("trusted_advice.commitment"));
    let out = Command::new(env!("CARGO_BIN_EXE_jolt_trusted_advice"))
        .arg(dir.join("program.json"))
        .arg(dir.join("trusted_advice.bin"))
        .arg("--out")
        .arg(dir)
        .output()
        .unwrap();
    let enc = std::fs::read(dir.join("trusted_advice.commitment")).ok();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).to_string(), enc)
}

#[test]
fn the_tool_commits_c_t_under_the_default_backend() {
    let backend = Backend::of(DefaultPcs::ID).expect("the default backend has a Jolt byte");
    let dir = scratch("tool");
    let a = string(7, 40);
    let (code, stdout, enc) = tool(&dir, 64, &a);
    assert_eq!(code, 0, "{stdout}");
    let enc = enc.expect("C_T's encoding written");
    // J4.3 item 7: the printed digest, J4c's trusted_digest and J4s's trusted_advice_digest agree.
    let digest = trusted_digest(backend as u8, &enc);
    assert_eq!(digest, binary_jolt::statement_jolt::trusted_advice_digest(backend, &enc));
    assert!(stdout.contains(&format!("C_T digest (J4.3 item 7) = {}", hex(&digest))), "{stdout}");
    assert!(stdout.contains(&format!("C_T = {}", hex(&enc))), "{stdout}");

    // The encoding decodes as the trusted slot under the backend's key for the slot's one-slot layout (J10.3).
    let slice = TrustedAdvice::new(&a, 64).unwrap();
    let c_t = slots::committed_log::<DefaultPcs>(TRUSTED_SLOT, Role::TrustedAdvice, Lifetime::Trusted, slice.n_t()).unwrap();
    let keys = scratch("keys");
    let env = KeyEnv { scratch: &keys };
    let params = DefaultPcs::params(&Layout::new(vec![trusted_slot_spec(c_t)]).unwrap()).unwrap();
    let vk = DefaultPcs::verifier_key(&params, &env).unwrap();
    assert!(DefaultPcs::decode(&vk, TRUSTED_SLOT, &enc).is_ok());
    // An in-process precommit of the same string is the same C_T (deterministic, slot-local).
    let (_, again) = slots::precommit::<DefaultPcs>(&trusted_slot_spec(c_t), &slice.carriers(c_t).unwrap(), &env).unwrap();
    assert_eq!(again, enc);

    // Another string, another C_T.
    let mut b = a.clone();
    b[3] ^= 0x10;
    let (code, _, other) = tool(&dir, 64, &b);
    assert_eq!(code, 0);
    assert_ne!(other.unwrap(), enc);
}

#[test]
fn the_tool_refuses_what_it_cannot_commit() {
    let dir = scratch("refusals");
    // A string longer than s_T = 64 (J7.4).
    let (code, _, enc) = tool(&dir, 64, &string(9, 65));
    assert_eq!((code, enc), (2, None));
    // A trusted maximum Jolt's layout refuses (24 bytes: not 0 or a power of two after rounding; Π4).
    let (code, _, enc) = tool(&dir, 24, &string(9, 8));
    assert_eq!((code, enc), (2, None));
    // No trusted region (s_T = 0): nothing to commit (S6).
    let (code, _, enc) = tool(&dir, 0, &string(9, 1));
    assert_eq!((code, enc), (2, None));
}
