//! The Routers' row rounds (router/kernels.rs `ROW_ROUNDS`: the first cycle rounds read from the rows before the
//! tables are stored) do not move the proof: `frontend_bench` proves and verifies Jolt guests with every row-round
//! count (`BINARY_JOLT_ROUTER_ROW_ROUNDS` = 1, 2, 3; 1 stores the tables after one challenge) and with the dense
//! passes at one row round (`BINARY_JOLT_DENSE_PASSES`: no constant tail, every row read), and the proof bytes agree.
//! Both switches are read once per process, so each arm is its own run.
use std::path::PathBuf;
use std::process::Command;

/// One `frontend_bench` run of `guest` (one rep) with `env`: its proof's byte count and sha256 (the binary checks
/// that the proof verifies).
fn run(guest: &str, env: &[(&str, &str)]) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests").join(guest);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frontend_bench"));
    cmd.arg("--guest").arg(&dir);
    cmd.env_remove("BINARY_JOLT_ROUTER_ROW_ROUNDS").env_remove("BINARY_JOLT_DENSE_PASSES");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("frontend_bench runs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "frontend_bench {guest} {env:?} failed:\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    let line = stdout.lines().find(|l| l.starts_with("rep=0")).unwrap_or_else(|| panic!("no rep line in:\n{stdout}"));
    line.split_whitespace().filter(|w| w.starts_with("bytes=") || w.starts_with("sha256=")).collect::<Vec<_>>().join(" ")
}

#[test]
fn row_round_counts_and_dense_passes_give_the_same_proof() {
    // Without and with M operations (collatz-range and the ECDSA verifier run the M block).
    for guest in ["fibonacci", "sha3-chain", "collatz-range", "secp256k1-ecdsa-verify"] {
        let default = run(guest, &[]);
        assert!(default.contains("sha256="), "{guest}: {default}");
        for k in ["1", "2", "3"] {
            assert_eq!(run(guest, &[("BINARY_JOLT_ROUTER_ROW_ROUNDS", k)]), default, "{guest}: row rounds {k}");
        }
        let dense = run(guest, &[("BINARY_JOLT_ROUTER_ROW_ROUNDS", "1"), ("BINARY_JOLT_DENSE_PASSES", "1")]);
        assert_eq!(dense, default, "{guest}: dense passes, one row round");
    }
}
