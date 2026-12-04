//! Two prover switches that do not move the proof. The DL broadcast stages' small-value grid (`subprotocols::dl::grid`;
//! `MAGNETAR_DL_GRID` = 0 for off, or a depth of 2 to 5, the default 5): `frontend_bench` proves and verifies Jolt
//! guests at every depth, without and with M operations (collatz-range runs the M block, whose Router the grid's rounds
//! go beside), and the proof bytes agree. The prefaulted reserve (`runtime::reserve`, on by default under the pool's
//! `RoomAllocator`, which the benchmark binaries install; off with `MAGNETAR_PREFAULT_RESERVE=0` or
//! `MAGNETAR_PREFAULT=0`): `e2e_bench` proves and verifies a guest whose trace arms it under binary WHIR, the whole
//! proof, and the bytes with it on equal those with it off. Every switch is read once per process, so each arm is its
//! own run.
#![cfg(feature = "pcs-whir")]

use std::path::{Path, PathBuf};
use std::process::Command;

/// The switches under test, and the others that change how the proof is computed: each run sets its own.
const KNOBS: [&str; 8] = [
    "MAGNETAR_DL_GRID",
    "MAGNETAR_PREFAULT_RESERVE",
    "MAGNETAR_PREFAULT",
    "MAGNETAR_ALLOC_CENSUS",
    "MAGNETAR_PCS",
    "MAGNETAR_WHIR_RATES",
    "MAGNETAR_ROUTER_ROW_ROUNDS",
    "MAGNETAR_DENSE_PASSES",
];

/// One run of `bin` on `guest` (one rep, binary WHIR) with `env`: its proof's byte count and sha256 (the binary checks
/// that the proof verifies).
fn run(bin: &str, guest: &str, scratch: &Path, env: &[(&str, &str)]) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests")
        .join(guest);
    let mut cmd = Command::new(bin);
    cmd.arg("--guest")
        .arg(&dir)
        .args(["--pcs", "whir", "--scratch"])
        .arg(scratch);
    for k in KNOBS {
        cmd.env_remove(k);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("the benchmark runs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{bin} {guest} {env:?} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = stdout
        .lines()
        .find(|l| l.starts_with("rep=0"))
        .unwrap_or_else(|| panic!("no rep line in:\n{stdout}"));
    line.split_whitespace()
        .filter(|w| w.starts_with("bytes=") || w.starts_with("sha256="))
        .collect::<Vec<_>>()
        .join(" ")
}

/// A check that does not apply says so on the test log, and why: libtest holds back what `print!` and `eprint!` write
/// in a test that passes, but not what is written to the standard error stream itself.
fn skipped(test: &str, why: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{test}: skipped: {why}");
}

#[test]
fn every_grid_depth_gives_the_same_proof() {
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let bin = env!("CARGO_BIN_EXE_frontend_bench");
    for guest in ["fibonacci", "collatz-range"] {
        let default = run(bin, guest, scratch.path(), &[]);
        assert!(default.contains("sha256="), "{guest}: {default}");
        for depth in ["0", "2", "3", "4", "5"] {
            assert_eq!(
                run(bin, guest, scratch.path(), &[("MAGNETAR_DL_GRID", depth)]),
                default,
                "{guest}: grid depth {depth}"
            );
        }
    }
}

#[test]
fn the_reserve_on_or_off_gives_the_same_proof() {
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let bin = env!("CARGO_BIN_EXE_e2e_bench");
    // A trace of 798k steps: its chunks arm the reserve, which then serves the proof's large blocks to its end. The
    // census (written at exit after an arm) shows it did.
    let guest = "collatz-range";
    let census = scratch.path().join("census.tsv");
    let on = run(
        bin,
        guest,
        scratch.path(),
        &[("MAGNETAR_ALLOC_CENSUS", census.to_str().unwrap())],
    );
    assert!(on.contains("sha256="), "{guest}: {on}");
    for (knob, value) in [
        ("MAGNETAR_PREFAULT_RESERVE", "0"),
        ("MAGNETAR_PREFAULT", "0"),
    ] {
        assert_eq!(
            run(bin, guest, scratch.path(), &[(knob, value)]),
            on,
            "{guest}: {knob}={value}"
        );
    }
    // Rows "t_ns kind size old flags": kind 4 an arm, kind 6 a block served from the reserve.
    let rows = std::fs::read_to_string(&census).unwrap_or_default();
    let count = |kind: &str| {
        rows.lines()
            .filter(|l| !l.starts_with('#') && l.split('\t').nth(1) == Some(kind))
            .count()
    };
    let (arms, served) = (count("4"), count("6"));
    if arms == 0 {
        let why = if cfg!(target_os = "linux") {
            "no trace armed the reserve (a host that gives it no address space proves without it): both runs proved without it"
        } else {
            "the reserve serves on Linux only: both runs proved without it"
        };
        return skipped("the_reserve_on_or_off_gives_the_same_proof", why);
    }
    assert!(
        served > 0,
        "the reserve armed {arms} times and served no block"
    );
}
