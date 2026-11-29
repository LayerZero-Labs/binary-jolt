//! `e2e_bench` proves RV64IMAC statements with Akita whatever the build's `default-pcs-*` feature (the selection brief's
//! requirement 5: the RV64IMAC protocol's spec has no backend byte, so an RV64IMAC proof is an Akita proof). Run under each default (the
//! gate's matrix runs this test with `default-pcs-akita` and with `default-pcs-whir`): with no `--pcs`, the run's
//! banner names Akita and its proof is byte-identical to the one `--pcs akita` gives, at n = 17 (the smallest
//! admitted size, the benchmarks' random program, one rep). Set BINARY_SOURCE_CATALOG_CACHE to the `wide-c-v1` catalog
//! directory (otherwise the row is planned).
use std::process::Command;

/// One run of e2e_bench at n = 17 with `extra` arguments.
fn bench(extra: &[&str]) -> std::process::Output {
    let scratch = std::env::temp_dir().join(format!("binary-jolt-e2e-bench-rv64imac-{}", std::process::id()));
    // Without BINARY_SOURCE_CATALOG_CACHE the row is planned in the scratch directory, which must exist.
    std::fs::create_dir_all(&scratch).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_e2e_bench"))
        .args(["17", "1", "--scratch"])
        .arg(&scratch)
        .args(extra)
        .output()
        .expect("e2e_bench runs");
    let _ = std::fs::remove_dir_all(&scratch);
    out
}

/// One run: its banner's `pcs=` and its proof's sha256.
fn run(extra: &[&str]) -> (String, String) {
    let out = bench(extra);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "e2e_bench {extra:?} failed:\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    let field = |key: &str| -> String {
        stdout.split_whitespace().find_map(|w| w.strip_prefix(key)).unwrap_or_else(|| panic!("no {key} in:\n{stdout}")).to_string()
    };
    (field("pcs="), field("sha256="))
}

#[test]
fn e2e_bench_proves_rv64imac_with_akita_whatever_the_default() {
    let (pcs, by_default) = run(&[]);
    assert_eq!(pcs, "akita", "the RV64IMAC protocol's backend without --pcs");
    let (_, akita) = run(&["--pcs", "akita"]);
    assert_eq!(by_default, akita, "the default run is Akita's proof");
    assert_eq!(by_default.len(), 64);
}

/// A RV64IMAC statement is Akita's: e2e_bench refuses `--pcs` naming another backend with a clear error (before any key or
/// proof work), and runs it only as an explicit benchmark of that backend (`--rv64imac-any-backend`, not an RV64IMAC proof).
#[test]
fn e2e_bench_refuses_another_backend_for_rv64imac() {
    for other in ["whir", "whir16", "flock"] {
        let out = bench(&["--pcs", other]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "--pcs {other} ran on an RV64IMAC statement");
        assert!(stderr.contains("an RV64IMAC statement has no backend byte"), "--pcs {other}: {stderr}");
    }
    #[cfg(feature = "pcs-whir")]
    {
        let (pcs, _) = run(&["--pcs", "whir", "--rv64imac-any-backend"]);
        assert_eq!(pcs, "whir-r2", "the explicit benchmark override");
    }
}
