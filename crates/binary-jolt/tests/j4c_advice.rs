//! J4c's differential against Jolt's tracer at 44a878f0 (the J4 plan's §4.3 J4c row, J7.5): the advice part of
//! RAM Twist's M0 that `jolt_mode::advice` builds (honest d_U, C_T present iff the trusted string is nonempty) equals the
//! advice regions as the tracer's loads see them.
//!
//! - **Generated advice guests** (built by an external generator and run through the tracer and J2;
//!   the tracer's reports are committed under `tests/fixtures/advice-guests/`): each guest loads every
//!   doubleword of both regions and stores a fold of each region to its outputs. The folds of J4c's M0 words equal the
//!   tracer's outputs, also where the declared length D is below s_U (the words from D/8 on are the zero factor's),
//!   and the tracer's I/O digest is recomputed from them. The guest with a raw maximum of 1 runs with s_U = 8 (the
//!   maxima rounded up to 8, as Jolt's SDK rounds them).
//! - **The external guest programs' fixtures** (with `BINARY_JOLT_EXTERNAL_GUESTS`, as `tests/jolt_exec.rs`): for every fixture with a
//!   tracer report in `BINARY_JOLT_TRACER_REPORTS`, the tracer's I/O digest is recomputed from J4c's M0 words, the
//!   inputs and the reported outputs; the fixture count and each guest's bound on the declared lengths (J7.2) come from
//!   that directory's `expect/checks.json`.

use binary_jolt::jolt_eei::layout::{Layout, MemConfig, RAM_START};
use binary_jolt::jolt_eei::Fixture;
use binary_jolt::jolt_mode::advice::{honest_d_u, AdviceError, AdviceLayout, AdvicePublic, AdviceWitness, Region};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn hex_u64(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

fn words_of(bytes: &[u8]) -> Vec<u64> {
    bytes.chunks(8).map(|c| c.iter().rev().fold(0u64, |a, &b| (a << 8) | b as u64)).collect()
}

/// The program's `MemoryConfig`: `program.json` with the program size the tracer reports.
fn config(program_json: &Path, report: &serde_json::Value) -> MemConfig {
    let program_size = hex_u64(report["program_end"].as_str().unwrap()) - RAM_START;
    MemConfig::from_program_json(&std::fs::read(program_json).unwrap(), program_size).unwrap()
}

/// The prover's advice part of a fixture as the honest prover forms it: C_T present iff the trusted string is
/// nonempty, d_U honest (J7.2). The window is the largest (the regions' window indices do not depend on L).
fn witness(cfg: &MemConfig, trusted: &[u8], untrusted: &[u8]) -> Result<(AdviceWitness, AdvicePublic), AdviceError> {
    let layout = AdviceLayout::from_config(cfg, 32)?;
    let d_u = honest_d_u(untrusted, layout.s_u())?;
    let w = AdviceWitness { untrusted: untrusted.to_vec(), trusted: trusted.to_vec() };
    let public = w.public_of_layout(layout, d_u, !trusted.is_empty())?;
    Ok((w, public))
}

/// The tracer's I/O digest (`jolt-exec/io/v1`: SHA-256 over (address, value) of every nonzero doubleword of
/// [io_start, io_end) as a load sees it) from J4c's advice words, the inputs, the outputs and the panic flag; the
/// termination word reads 0 (`JoltDevice::load`).
fn io_digest(l: &Layout, advice: &[(u64, u64)], input: &[u8], outputs: &[u8], panic: bool) -> (String, u64) {
    let io_start = l.io_start();
    let mut words: BTreeMap<u64, u64> = advice.iter().map(|&(k, w)| (io_start + 8 * k, w)).collect();
    for (base, bytes) in [(l.input_start, input), (l.output_start, outputs)] {
        for (j, w) in words_of(bytes).into_iter().enumerate() {
            words.insert(base + 8 * j as u64, w);
        }
    }
    words.insert(l.panic, panic as u64);
    let mut h = Sha256::new();
    h.update(b"jolt-exec/io/v1");
    let mut n = 0;
    for (a, w) in words.into_iter().filter(|&(a, w)| w != 0 && a < l.io_end) {
        h.update(a.to_le_bytes());
        h.update(w.to_le_bytes());
        n += 1;
    }
    (h.finalize().iter().map(|b| format!("{b:02x}")).collect(), n)
}

/// A region's fold as the guests compute it: acc = rotl(acc, 1) ^ word over its words, ascending.
fn fold(region: Option<Region>, words: &BTreeMap<u64, u64>) -> u64 {
    let Some(r) = region else { return 0 };
    (0..1u64 << r.alpha).fold(0, |acc, j| acc.rotate_left(1) ^ words.get(&(r.first_word() + j)).copied().unwrap_or(0))
}

#[test]
fn generated_advice_guests_match_the_tracer() {
    let dir = root().join("tests/fixtures/advice-guests");
    let mut seen = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let g = entry.unwrap().path();
        if !g.is_dir() {
            continue;
        }
        let name = g.file_name().unwrap().to_string_lossy().to_string();
        let report = json(&g.join("tracer.json"));
        assert_eq!(report["side"], "jolt-tracer-44a878f0", "{name}");
        assert!(report["stalled"] == true && report["fault"].is_null(), "{name}: the tracer runs the guest to its halt");
        let cfg = config(&g.join("program.json"), &report);
        let fixture = Fixture::read(&g.join("fixture")).unwrap();
        let w = witness(&cfg, &fixture.trusted_advice, &fixture.untrusted_advice);
        let (aw, w) = w.unwrap_or_else(|e| panic!("{name}: {e}"));
        let initial = aw.initial_words(&w).unwrap();
        let layout = AdviceLayout::from_config(&cfg, 32).unwrap();
        let words: BTreeMap<u64, u64> = initial.iter().copied().collect();
        let outputs = hex_bytes(report["outputs_hex"].as_str().unwrap());
        let mut padded = outputs.clone();
        padded.resize(16, 0);
        let got = [fold(layout.trusted, &words), fold(layout.untrusted, &words)];
        let want = [0, 8].map(|o| u64::from_le_bytes(padded[o..o + 8].try_into().unwrap()));
        assert_eq!(got, want, "{name}: the region folds of J4c's M0 against the tracer's outputs");
        let l = Layout::new(&cfg).unwrap();
        let (digest, nonzero) = io_digest(&l, &initial, &fixture.input, &outputs, report["panic"] == true);
        assert_eq!(digest, report["io_digest"].as_str().unwrap(), "{name}: the tracer's I/O digest");
        assert_eq!(nonzero, report["io_nonzero_words"].as_u64().unwrap(), "{name}");
        // The declared length: below s_U where the guest's string is short.
        let d = w.d_u.map(|d| 1u64 << d);
        let expected = match name.as_str() {
            "adv-u-short" => Some(32),
            "adv-t-first" => Some(16),
            "adv-tie" => Some(64),
            "adv-min" => Some(8),
            "adv-empty" => None,
            // A raw maximum of 1, rounded up to 8 bytes (D1): the 1-byte string declares D = 8.
            "adv-raw1" => Some(8),
            other => panic!("unknown guest {other}"),
        };
        assert_eq!(d, expected, "{name}: D");
        assert_eq!(w.trusted.is_some(), !matches!(name.as_str(), "adv-empty" | "adv-raw1"), "{name}: C_T present");
        seen.push(name);
    }
    seen.sort();
    assert_eq!(seen, ["adv-empty", "adv-min", "adv-raw1", "adv-t-first", "adv-tie", "adv-u-short"]);
}

#[test]
fn external_fixtures_match_the_tracers_io() {
    let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
        eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipping the external guest programs' fixtures");
        return;
    };
    let Some(refs) = std::env::var_os("BINARY_JOLT_TRACER_REPORTS").map(std::path::PathBuf::from).filter(|p| p.is_dir()) else {
        eprintln!("BINARY_JOLT_TRACER_REPORTS unset or not a directory (the external harness's tracer reports): skipped");
        return;
    };
    let checks = json(&refs.join("expect/checks.json"));
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&refs).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    let mut max_d: BTreeMap<String, u8> = BTreeMap::new();
    let mut count = 0;
    for path in entries.into_iter().filter(|p| p.extension().is_some_and(|e| e == "json")) {
        let report = json(&path);
        let rel = report["fixture"].as_str().unwrap().split_once("examples/").unwrap().1.to_string();
        let fixture_dir = Path::new(&examples).join(&rel);
        let guest_dir = fixture_dir.parent().and_then(Path::parent).unwrap();
        let cfg = config(&guest_dir.join("program.json"), &report);
        let fixture = Fixture::read(&fixture_dir).unwrap();
        let (aw, w) = witness(&cfg, &fixture.trusted_advice, &fixture.untrusted_advice).unwrap_or_else(|e| panic!("{rel}: {e}"));
        let l = Layout::new(&cfg).unwrap();
        let outputs = hex_bytes(report["outputs_hex"].as_str().unwrap());
        let (digest, nonzero) = io_digest(&l, &aw.initial_words(&w).unwrap(), &fixture.input, &outputs, report["panic"] == true);
        assert_eq!(digest, report["io_digest"].as_str().unwrap(), "{rel}");
        assert_eq!(nonzero, report["io_nonzero_words"].as_u64().unwrap(), "{rel}");
        let guest = rel.split('/').next().unwrap().to_string();
        let d = w.d_u.expect("every fixture has untrusted advice");
        let e = max_d.entry(guest).or_insert(0);
        *e = (*e).max(d);
        count += 1;
    }
    eprintln!("{count} fixtures; the largest d_U per guest: {max_d:?}");
    let c = &checks["j4c"];
    assert_eq!(count, c["fixtures"].as_u64().unwrap());
    for (guest, bound) in c["max_d_u_at_most"].as_object().unwrap() {
        assert!(u64::from(max_d[guest]) <= bound.as_u64().unwrap(), "{guest}");
    }
    for (guest, want) in c["max_d_u_equal"].as_object().unwrap() {
        assert_eq!(u64::from(max_d[guest]), want.as_u64().unwrap(), "{guest}");
    }
}
