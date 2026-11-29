//! ACT4 S2 for RV64IMAC (docs/rv64imac-plan.md §6 item 3, milestone M2): riscv-arch-test a7c9930's
//! self-checking ELFs for I, M, Zca, Zaamo and Zalrsc, built for the binary-jolt DUT configuration with Sail's
//! expected results, run on the RV64IMAC executor.
//!
//! The corpus comes from an external build script (GCC 15.1 and sail-riscv 0.10, the suite's own CI
//! pins; not part of this release). For every built test `T` it holds:
//! - `T.elf`, the self-checking ELF (Sail's signature compiled in; RVMODEL_HALT_* = `li a0, {1, 3}; ebreak`).
//!   It must halt through EBREAK (cause 3) with a0 = 1.
//! - `T.sig.elf`, the exact binary Sail ran, and `T.sig`, Sail's signature (begin_signature..end_signature, one
//!   64-bit word per line). The harness runs `T.sig.elf` until it reaches `rvmodel_halt_pass` (Sail's HTIF halt
//!   loop is not part of the test) and compares the signature region word for word with `T.sig`. Every mismatch
//!   is attributed to its test case through the RVTEST_SIGUPD that stored it (the case string is the pointer
//!   20 bytes after the store).
//!
//! Every file must pass both checks: there is no known divergence (the 8-byte reservation granule, plan Q1, is
//! Sail's rule). The self-checking ELF must also pass from its EEI statement ([`Image::eei_init`]: the data words
//! as public memory, no code bytes in RAM, sp = 8192, a0 = 4096), which is what a proof claims. The files in
//! [`TOO_LARGE`] must be exactly the ones whose code does not fit the 2^16-byte image (plan Q8), and each is
//! replaced by its split parts, which must be in the corpus.
//!
//! Plan Q1: [`act4_s2_reservation_policy_matches_sail`] runs the independent reference interpreter (`imac_ref`,
//! from the M0 tests) on Sail's own Zalrsc and Zaamo binaries under each SC rule of `imac_ref::Policy` and
//! compares the signatures with Sail's. The corpus also holds `M2Zalrsc/M2-reservation-granule-00`
//! (a custom test): the same-granule LR/SC pairs ACT4 does not test (LR.D -> SC.W at +4 among them).
//!
//! End to end (feature `pcs-akita`): [`act4_s2_elfs_prove_and_verify`] proves and verifies every runnable self-checking
//! ELF from its EEI statement with public output a0 = 1, under A mode 1 if its image has an A parcel at an even PC
//! and A mode 0 otherwise, and checks that each proof is rejected under the other A mode. It runs with
//! BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS=1 (which requires the corpus; BINARY_SOURCE_CATALOG_CACHE speeds up the PCS
//! keys); `$BINARY_JOLT_ACT4_S2_PROOFS_REPORT` names an optional JSON report, `$BINARY_JOLT_ACT4_S2_SCRATCH` the key
//! directory.
//!
//! The corpus directory is `$BINARY_JOLT_ACT4_S2_DIR` (no default: the test skips without it); with
//! BINARY_JOLT_REQUIRE_ACT4_S2=1 it must be present. `$BINARY_JOLT_ACT4_S2_REPORT` names an optional JSON report.

mod imac_ref;

use imac_ref::{Policy, Ref};
use binary_jolt::exec::elf::{self, Elf, End, Image};
use binary_jolt::exec::{Init, DEFAULT_LOG_RAM_WORDS, PUBLIC_MEMORY_WORDS};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const MAX_CYCLES: u64 = 200_000_000;
/// `beq x0, x0, 24`: the second instruction of a non-self-checking RVTEST_SIGUPD (it skips the failure `jal` and
/// the two pointers).
const SIGUPD_BEQ: u32 = 0x0000_0c63;

/// Files whose code does not fit the 2^16-byte code image (plan Q8): (test, its split parts in the corpus, why).
const TOO_LARGE: &[(&str, &[&str], &str)] = &[(
    "I-jal-00",
    &["I-jal-00a", "I-jal-00b", "I-jal-00c"],
    "the +-8192 jump cases are placed with .align 13/14: 131232 code bytes; split into the cases up to +-4096 (a), \
     the +8192 case (b) and the -8192 case (c), each with the cp_rd cases",
)];

/// Where the M0 containment rule differed from Sail (plan Q1 evidence; the rule is now Sail's 8-byte granule):
/// (test, signature word indices).
const CONTAINMENT_VS_SAIL: &[(&str, &[usize])] = &[
    (
        // cp_custom_sc_lrsc prev_lr_lr.w and every later custom case of the file (cp_custom_sc.py leaves lr_insn =
        // lr.w): 20 cases x (rd, memory word).
        "Zalrsc-sc.d-00",
        &[
            481, 482, 483, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504,
            505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521,
        ],
    ),
    // LR.W A -> SC.D A, LR.W A+4 -> SC.W A, LR.W A -> SC.W A+4, LR.W A+4 -> SC.D A (rd and the word at A).
    ("M2-reservation-granule-00", &[7, 8, 10, 11, 13, 14, 16, 17]),
];

fn corpus() -> Option<PathBuf> {
    let dir = std::env::var_os("BINARY_JOLT_ACT4_S2_DIR").map(PathBuf::from);
    let ok = dir.as_ref().is_some_and(|d| d.join("manifest.json").is_file());
    assert!(
        ok || std::env::var_os("BINARY_JOLT_REQUIRE_ACT4_S2").is_none(),
        "BINARY_JOLT_REQUIRE_ACT4_S2 is set but BINARY_JOLT_ACT4_S2_DIR ({dir:?}) has no manifest.json (the corpus is built externally)"
    );
    if !ok {
        eprintln!("BINARY_JOLT_ACT4_S2_DIR unset or without manifest.json (the ACT4 corpus is built externally): skipped");
    }
    dir.filter(|_| ok)
}

/// `base` with `suffix` appended (test names contain dots, so `with_extension` would cut them).
fn suffixed(base: &Path, suffix: &str) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(suffix);
    s.into()
}

fn load(path: &Path) -> (Elf, Result<Image, String>) {
    let elf = Elf::parse(&std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let image = elf.image();
    (elf, image)
}

fn sym(elf: &Elf, name: &str) -> u64 {
    elf.symbol(name).unwrap_or_else(|| panic!("no symbol {name}"))
}

/// Nonzero initial RAM words at or above the code image (what an EEI statement would carry as public memory).
fn data_words(image: &Image) -> usize {
    image.memory.iter().filter(|&&(k, _)| k << 3 >= elf::IMAGE_BYTES).count()
}

/// Nonzero data words per region of the ACT4 layout (plan Q8): the scratch region and trap save areas, the test
/// data (operands), the case strings (only the failure handler reads them), the signature region (Sail's
/// expected values in a self-checking ELF) and the rest (failure-handler data, the RAM console).
fn data_regions(elf: &Elf, image: &Image) -> Value {
    let strings = elf
        .symbols
        .iter()
        .filter(|(n, &a)| n.ends_with("_str") && (sym(elf, "rvtest_data_begin")..sym(elf, "rvtest_data_end")).contains(&a))
        .map(|(_, &a)| a)
        .min()
        .unwrap_or(sym(elf, "rvtest_data_end"));
    let bounds = [
        ("scratch", sym(elf, "scratch"), sym(elf, "rvtest_data_begin")),
        ("test_data", sym(elf, "rvtest_data_begin"), strings),
        ("strings", strings, sym(elf, "rvtest_data_end")),
        ("signature", sym(elf, "begin_signature"), sym(elf, "end_signature")),
    ];
    let mut out = json!({"other": 0});
    for (name, ..) in bounds {
        out[name] = json!(0);
    }
    for &(k, _) in image.memory.iter().filter(|&&(k, _)| k << 3 >= elf::IMAGE_BYTES) {
        let name = bounds.iter().find(|b| (b.1..b.2).contains(&(k << 3))).map_or("other", |b| b.0);
        out[name] = json!(out[name].as_u64().unwrap() + 1);
    }
    out
}

fn end_name(end: End, cause: u8, a0: u64) -> String {
    match end {
        End::Halted if cause == 3 && a0 == 1 => "pass".into(),
        End::Halted if cause == 3 && a0 == 3 => "fail".into(),
        End::Halted => format!("halted cause {cause} a0 {a0:#x}"),
        End::Stopped => "stopped".into(),
        End::CycleLimit => "cycle limit".into(),
        End::Unsatisfiable(u) => format!("unsatisfiable: {}", u.reference_message()),
    }
}

/// Runs one test; returns its report.
fn check(dir: &Path, rec: &Value) -> Value {
    let ext = rec["ext"].as_str().unwrap();
    let test = rec["test"].as_str().unwrap();
    let stem = test.trim_end_matches(".S");
    let base = dir.join(ext).join(stem);
    let mut out = json!({"ext": ext, "test": stem, "code_bytes": rec["code_bytes"], "signature_words": rec["signature_words"]});

    // Self-checking ELF.
    let (elf, image) = load(&suffixed(&base, ".elf"));
    let image = match image {
        Ok(i) => i,
        Err(e) => {
            out["selfcheck"] = json!(format!("not runnable: {e}"));
            out["signature"] = json!("not runnable");
            return out;
        }
    };
    out["data_words"] = json!(data_words(&image));
    out["data_regions"] = data_regions(&elf, &image);
    // RAM accesses below 2^16 (the code bytes the loader mirrors into RAM): loads only on the failure path, never a
    // store (stores do not reach the code image).
    let (mut code_loads, mut code_stores) = (0u64, 0u64);
    let run = elf::run(&image, DEFAULT_LOG_RAM_WORDS, None, MAX_CYCLES, |c, row| {
        if c.memory_access() && (c.ramaddr as u64) << 3 < elf::IMAGE_BYTES {
            *if row.q_st != 0 { &mut code_stores } else { &mut code_loads } += 1;
        }
    })
    .unwrap();
    out["selfcheck"] = json!(end_name(run.end, run.machine.cause, run.machine.regs[10]));
    out["selfcheck_cycles"] = json!(run.cycles);
    out["code_loads"] = json!(code_loads);
    out["code_stores"] = json!(code_stores);
    if out["selfcheck"] != "pass" {
        out["console"] = json!(run.console(sym(&elf, "rvmodel_console")));
    }
    // The EEI statement a proof claims: the data words as public memory, no code bytes in RAM, EEI registers.
    out["eei"] = match image.eei_init() {
        Ok(init) => {
            let run = elf::run_from(&image, &init, DEFAULT_LOG_RAM_WORDS, None, MAX_CYCLES, |_, _| {}).unwrap();
            out["eei_cycles"] = json!(run.cycles);
            json!(end_name(run.end, run.machine.cause, run.machine.regs[10]))
        }
        Err(e) => json!(format!("no EEI statement: {e}")),
    };

    // Sail's signature ELF, compared word for word.
    let (sig_elf, sig_image) = load(&suffixed(&base, ".sig.elf"));
    let sig_image = sig_image.unwrap();
    out["sig_data_words"] = json!(data_words(&sig_image));
    let (b, e) = (sym(&sig_elf, "begin_signature"), sym(&sig_elf, "end_signature"));
    let n = ((e - b) / 8) as usize;
    let mut writer = vec![None; n];
    let run = elf::run(&sig_image, DEFAULT_LOG_RAM_WORDS, Some(sym(&sig_elf, "rvmodel_halt_pass")), MAX_CYCLES, |c, row| {
        if c.memory_access() && row.q_st != 0 {
            if let Some(k) = (c.ramaddr as u64).checked_sub(b >> 3).filter(|&k| (k as usize) < n) {
                writer[k as usize].get_or_insert(c.pc as u64);
            }
        }
    })
    .unwrap();
    out["sig_cycles"] = json!(run.cycles);
    if run.end != End::Stopped {
        out["signature"] = json!(format!("run ended: {}", end_name(run.end, run.machine.cause, run.machine.regs[10])));
        return out;
    }
    let sail = sail_signature(&suffixed(&base, ".sig"));
    assert_eq!(sail.len(), n, "{stem}: Sail's signature length");
    let ours = run.ram_words(b, n);
    let case = |k: usize| -> String {
        let Some(pc) = writer[k] else { return "(no store)".into() };
        let follows = sig_elf.read(pc + 4, 4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
        if follows != Some(SIGUPD_BEQ) {
            return format!("(stored by the test at pc {pc:#x})");
        }
        let ptr = u64::from_le_bytes(sig_elf.read(pc + 20, 8).unwrap().try_into().unwrap());
        sig_elf.c_string(ptr).unwrap_or_default().trim_matches('"').to_string()
    };
    let mismatches: Vec<Value> = (0..n)
        .filter(|&k| ours[k] != sail[k])
        .map(|k| json!({"index": k, "address": format!("{:#x}", b + 8 * k as u64), "sail": format!("{:016x}", sail[k]), "binary-jolt": format!("{:016x}", ours[k]), "case": case(k)}))
        .collect();
    out["signature"] = json!(if mismatches.is_empty() { "match".to_string() } else { format!("{} of {n} words differ", mismatches.len()) });
    out["mismatches"] = json!(mismatches);
    out
}

#[test]
fn act4_s2_elfs_match_sail() {
    let Some(dir) = corpus() else {
        eprintln!("skipped: no ACT4 S2 corpus (set BINARY_JOLT_ACT4_S2_DIR; BINARY_JOLT_REQUIRE_ACT4_S2=1 requires it)");
        return;
    };
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let tests = manifest["tests"].as_array().unwrap();
    let not_built: Vec<String> =
        tests.iter().filter(|r| r["status"] != "built").map(|r| format!("{}/{}: {} {}", r["ext"], r["test"], r["status"], r["reason"])).collect();
    let built: Vec<&Value> = tests.iter().filter(|r| r["status"] == "built").collect();
    let reports: Vec<Value> = built.par_iter().map(|r| check(&dir, r)).collect();

    let mut summary: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut unexpected = Vec::new();
    for r in &reports {
        let name = r["test"].as_str().unwrap();
        let s = summary.entry(r["ext"].as_str().unwrap().to_string()).or_default();
        s[0] += 1;
        let pass = r["selfcheck"] == "pass" && r["eei"] == "pass" && r["signature"] == "match" && r["code_stores"] == 0;
        let too_large = r["selfcheck"].as_str().unwrap().starts_with("not runnable: executable bytes");
        match TOO_LARGE.iter().any(|k| k.0 == name) {
            false if pass => s[1] += 1,
            true if too_large => s[2] += 1,
            _ => unexpected.push(r.clone()),
        }
        println!(
            "{:7} {:28} selfcheck {:10} eei {:10} signature {:24} cycles {:>9} code {:>6} B, data words {:>5} (sig.elf {:>5})",
            r["ext"].as_str().unwrap(),
            name,
            r["selfcheck"].as_str().unwrap(),
            r["eei"].as_str().unwrap_or("-"),
            r["signature"].as_str().unwrap(),
            r["selfcheck_cycles"],
            r["code_bytes"],
            r["data_words"],
            r["sig_data_words"]
        );
        for m in r["mismatches"].as_array().into_iter().flatten() {
            println!("    word {:>5} at {}: sail {} binary-jolt {}  {}", m["index"], m["address"].as_str().unwrap(), m["sail"].as_str().unwrap(), m["binary-jolt"].as_str().unwrap(), m["case"].as_str().unwrap());
        }
        if let Some(c) = r["console"].as_str() {
            println!("    console: {}", c.trim_end().replace('\n', "\n    console: "));
        }
    }
    for (ext, [n, pass, large]) in &summary {
        println!("{ext:7} {n:3} files: {pass} pass, {large} too large (split), {} unexpected", n - pass - large);
    }
    let max_data = reports.iter().filter_map(|r| r["data_words"].as_u64()).max().unwrap_or(0);
    println!("data words (public memory of the EEI statements): at most {max_data} of {PUBLIC_MEMORY_WORDS}");
    for t in &not_built {
        println!("not built: {t}");
    }
    if let Some(path) = std::env::var_os("BINARY_JOLT_ACT4_S2_REPORT") {
        let report = json!({"gcc": manifest["gcc"], "sail": manifest["sail"], "dut": manifest["dut"], "not_built": not_built, "tests": reports});
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    }
    assert!(not_built.is_empty(), "tests not built: {not_built:?}");
    let missing: Vec<&str> =
        TOO_LARGE.iter().flat_map(|k| std::iter::once(k.0).chain(k.1.iter().copied())).filter(|k| !reports.iter().any(|r| r["test"] == *k)).collect();
    assert!(missing.is_empty(), "too-large files or their split parts not in the corpus: {missing:?}");
    assert!(unexpected.is_empty(), "{} files fail or differ from Sail", unexpected.len());
}

fn sail_signature(path: &Path) -> Vec<u64> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| u64::from_str_radix(l.trim(), 16).unwrap())
        .collect()
}

/// Q1: which SC rule reproduces Sail's signatures on the Zalrsc and Zaamo files (`imac_ref::Ref`, run on the
/// same `T.sig.elf` Sail ran, up to `rvmodel_halt_pass`).
#[test]
fn act4_s2_reservation_policy_matches_sail() {
    let Some(dir) = corpus() else {
        eprintln!("skipped: no ACT4 S2 corpus");
        return;
    };
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let mut differing: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    let files: Vec<&Value> = manifest["tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["status"] == "built" && ["Zalrsc", "Zaamo", "M2Zalrsc"].contains(&r["ext"].as_str().unwrap()))
        .collect();
    assert_eq!(files.len(), 23, "Zalrsc, Zaamo and M2Zalrsc files in the corpus");
    for r in files {
        let stem = r["test"].as_str().unwrap().trim_end_matches(".S");
        let base = dir.join(r["ext"].as_str().unwrap()).join(stem);
        let (elf, image) = load(&suffixed(&base, ".sig.elf"));
        let image = image.unwrap();
        let (b, e, stop) = (sym(&elf, "begin_signature"), sym(&elf, "end_signature"), sym(&elf, "rvmodel_halt_pass"));
        let sail = sail_signature(&suffixed(&base, ".sig"));
        let init = Init { registers: [0; 32], memory: image.memory.clone() };
        for policy in [Policy::Containment, Policy::ExactAddress, Policy::Granule8] {
            let mut m = Ref::new(&image.words, &init, DEFAULT_LOG_RAM_WORDS, policy);
            while !m.halted && m.pc != stop {
                m.step().unwrap();
                m.pcs.clear();
            }
            assert_eq!(m.pc, stop, "{stem} {policy:?}: halted with cause {}", m.cause);
            let diff: Vec<usize> = (0..((e - b) / 8) as usize).filter(|&k| m.word((b / 8) as usize + k) != sail[k]).collect();
            println!("{stem:20} {policy:?}: {} of {} signature words differ from Sail {diff:?}", diff.len(), sail.len());
            differing.insert((stem.to_string(), format!("{policy:?}")), diff);
        }
    }
    // Sail 0.10 with reservation_set_size_exp = 3 reserves the aligned 8 bytes holding the LR's address and lets
    // any SC inside them succeed (c_emulator/riscv_model_impl.cpp: load_reservation, match_reservation).
    for ((stem, policy), diff) in &differing {
        let known = CONTAINMENT_VS_SAIL.iter().find(|k| k.0 == stem.as_str()).map(|k| k.1).unwrap_or(&[]);
        match policy.as_str() {
            "Granule8" => assert!(diff.is_empty(), "{stem}: Granule8 differs from Sail at {diff:?}"),
            "Containment" => assert_eq!(diff.as_slice(), known, "{stem}: Containment (the M0 rule) vs Sail"),
            _ => {}
        }
    }
}

/// End to end (feature `pcs-akita`, BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS=1): every runnable self-checking ELF is proved from
/// its EEI statement ([`Image::eei_init`]) at the least admitted n whose trace ends halted, with public output
/// a0 = 1 (every Sail check passed), and verified; A mode 1 if the image has an A parcel at an even PC, A mode 0
/// otherwise. Each proof is also checked against the image's table under the other A mode, which must reject it
/// (the A mode is a byte of the parameter set; the tables differ too when the image has A parcels).
#[cfg(feature = "pcs-akita")]
#[test]
fn act4_s2_elfs_prove_and_verify() {
    use binary_jolt::frontend::Public;
    use binary_jolt::pcs::{self, ProverKey, VerifierKey};
    use binary_jolt::rom::{AMode, Rom};
    use binary_jolt::{mtable, testkit, twist};
    use sha2::Digest;
    use std::time::Instant;
    if std::env::var_os("BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS").is_none() {
        eprintln!("skipped: set BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS=1 to prove the ACT4 S2 ELFs");
        return;
    }
    let dir = corpus().expect("BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS is set but there is no ACT4 S2 corpus (BINARY_JOLT_ACT4_S2_DIR)");
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let scratch = std::env::var_os("BINARY_JOLT_ACT4_S2_SCRATCH")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("binary-jolt-act4-s2-proofs-{}", std::process::id())));
    // BINARY_JOLT_ACT4_S2_PROOFS_FILTER (quick checks only): prove only the tests whose name contains it.
    let filter = std::env::var("BINARY_JOLT_ACT4_S2_PROOFS_FILTER").ok();
    let mut keys: BTreeMap<usize, (ProverKey, VerifierKey)> = BTreeMap::new();
    let mut rows: Vec<Value> = Vec::new();
    for r in manifest["tests"].as_array().unwrap().iter().filter(|r| r["status"] == "built") {
        let (ext, stem) = (r["ext"].as_str().unwrap(), r["test"].as_str().unwrap().trim_end_matches(".S"));
        if filter.as_ref().is_some_and(|f| !stem.contains(f.as_str())) {
            continue;
        }
        let (_, image) = load(&suffixed(&dir.join(ext).join(stem), ".elf"));
        let Ok(image) = image else {
            assert!(TOO_LARGE.iter().any(|k| k.0 == stem), "{stem}: not runnable");
            rows.push(json!({"ext": ext, "test": stem, "proof": "not runnable (too large; split)"}));
            continue;
        };
        let a_parcels = Rom::rv64imac(&image.words).unwrap().a_parcels();
        let (mode, other) = if a_parcels > 0 { (AMode::Rv64a, AMode::Illegal) } else { (AMode::Illegal, AMode::Rv64a) };
        let init = image.eei_init().unwrap();
        // The least admitted n whose trace holds the run and at least one halted cycle.
        let run = elf::run_from(&image, &init, DEFAULT_LOG_RAM_WORDS, None, MAX_CYCLES, |_, _| {}).unwrap();
        assert_eq!((run.end, run.machine.cause, run.machine.regs[10]), (End::Halted, 3, 1), "{stem}: EEI run");
        let n = (pcs::N_MIN..=pcs::N_MAX).find(|&n| run.cycles < 1 << n).expect("fits 2^24 cycles");
        let t = Instant::now();
        let f = testkit::fixture_rom(n, Rom::halfword(&image.words, mode).unwrap(), &init, None, None);
        let witness_ms = t.elapsed().as_secs_f64() * 1e3;
        let last = f.trace.cycles.last().unwrap();
        assert!(last.halt() && last.cause() == 3 && f.trace.public_output == 1, "{stem}: the proved run passes");
        let active = f.trace.cycles.iter().position(|c| c.halt()).unwrap();
        let pm = twist::ram::public_memory(&init);
        let private = twist::ram::private_window(&init);
        let log = pcs::log_carriers_with(n, f.l, f.lp).unwrap();
        let (pk, vk) = keys.entry(log).or_insert_with(|| {
            let pk = ProverKey::new(log, &scratch.join(format!("prover-{log}"))).expect("prover key");
            let vk = VerifierKey::new(log, &scratch.join(format!("verifier-{log}"))).expect("verifier key");
            (pk, vk)
        });
        let words = f.pack(&private);
        let witness = pcs::OwnedWitness { planes: f.planes.clone(), trace: f.columns.clone(), mplanes: f.mplanes.clone(), tau: f.mt.tau.clone(), words, private };
        let pairs = (f.lp != mtable::NO_TABLE).then(|| pcs::OwnedPairs { planes: f.pplanes.clone(), tau: f.pt.tau.clone() });
        let t = Instant::now();
        let (proof, _, _) = pcs::prove_with_pairs(pk, &f.public(&pm), witness, pairs).unwrap_or_else(|e| panic!("{stem}: prove: {e}"));
        let prove_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        pcs::verify(vk, &f.public(&pm), &proof).unwrap_or_else(|e| panic!("{stem}: verify: {e}"));
        let verify_ms = t.elapsed().as_secs_f64() * 1e3;
        let other_rom = Rom::halfword(&image.words, other).unwrap();
        let cross = pcs::verify(vk, &Public { rom: &other_rom, ..f.public(&pm) }, &proof).expect_err("accepted under the other A mode");
        let row = json!({
            "ext": ext, "test": stem, "a_mode": mode as u8, "a_parcels": a_parcels, "n": n, "l": f.l, "lp": f.lp,
            "log_carriers": log, "active_cycles": active, "public_memory_words": binary_jolt::exec::public_memory_words(&pm),
            "output": f.trace.public_output, "proof_bytes": proof.len(), "sha256": hex(&sha2::Sha256::digest(&proof)),
            "witness_ms": witness_ms, "prove_ms": prove_ms, "verify_ms": verify_ms, "other_a_mode": format!("{cross}"), "proof": "verified",
        });
        println!(
            "{ext:12} {stem:28} A mode {} n {n} l {:2} lp {:2} cycles {active:>6} data {:>5} output 1 proof {:>6} B {:>7.1} ms verify {:>6.1} ms sha256 {}; other A mode: {cross}",
            mode as u8, f.l, f.lp, row["public_memory_words"], proof.len(), prove_ms, verify_ms, &row["sha256"].as_str().unwrap()[..16]
        );
        rows.push(row);
    }
    let proved = rows.iter().filter(|r| r["proof"] == "verified").count();
    let by_mode = |m: u64| rows.iter().filter(|r| r["a_mode"] == m).count();
    println!("{proved} ELFs proved and verified ({} under A mode 1, {} under A mode 0), {} not runnable", by_mode(1), by_mode(0), rows.len() - proved);
    if let Some(path) = std::env::var_os("BINARY_JOLT_ACT4_S2_PROOFS_REPORT") {
        std::fs::write(path, serde_json::to_string_pretty(&json!({"proofs": rows})).unwrap() + "\n").unwrap();
    }
    if filter.is_none() {
        assert_eq!(rows.len() - proved, TOO_LARGE.len());
    }
}

#[cfg(feature = "pcs-akita")]
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS needs the `pcs-akita` feature, on by default (the proofs are
/// [`act4_s2_elfs_prove_and_verify`]).
#[cfg(not(feature = "pcs-akita"))]
#[test]
fn act4_s2_proofs_need_the_pcs_feature() {
    assert!(std::env::var_os("BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS").is_none(), "BINARY_JOLT_REQUIRE_ACT4_S2_PROOFS needs feature pcs-akita");
}

/// A little-endian ELF64 RISC-V executable: `segments` (vaddr, bytes, executable) and `symbols` (name, value).
fn tiny_elf(entry: u64, segments: &[(u64, Vec<u8>, bool)], symbols: &[(&str, u64)]) -> Vec<u8> {
    let le = |v: u64, n: usize| {
        let mut b = v.to_le_bytes().to_vec();
        b.resize(n, 0);
        b
    };
    let phoff = 64;
    let mut data_off = phoff + 56 * segments.len();
    let mut ph = Vec::new();
    let mut body: Vec<u8> = Vec::new();
    for (vaddr, bytes, exec) in segments {
        ph.extend(le(1, 4)); // PT_LOAD
        ph.extend(le(if *exec { 5 } else { 6 }, 4));
        ph.extend(le(data_off as u64, 8));
        ph.extend(le(*vaddr, 8));
        ph.extend(le(*vaddr, 8));
        ph.extend(le(bytes.len() as u64, 8));
        ph.extend(le(bytes.len() as u64 + 8, 8)); // memsz: 8 zero bytes past the file bytes
        ph.extend(le(8, 8));
        body.extend(bytes);
        data_off += bytes.len();
    }
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for (name, value) in symbols {
        symtab.extend(le(strtab.len() as u64, 4));
        symtab.extend([0, 0, 1, 0]);
        symtab.extend(le(*value, 8));
        symtab.extend(le(0, 8));
        strtab.extend(name.as_bytes());
        strtab.push(0);
    }
    let symoff = data_off;
    let stroff = symoff + symtab.len();
    let shoff = stroff + strtab.len();
    let mut sh = vec![0u8; 64]; // null section
    for (ty, off, size, link, entsize) in [(2u64, symoff, symtab.len(), 2u64, 24u64), (3, stroff, strtab.len(), 0, 0)] {
        sh.extend(le(0, 4));
        sh.extend(le(ty, 4));
        sh.extend(le(0, 16));
        sh.extend(le(off as u64, 8));
        sh.extend(le(size as u64, 8));
        sh.extend(le(link, 4));
        sh.extend(le(0, 12));
        sh.extend(le(entsize, 8));
    }
    let mut f = b"\x7fELF\x02\x01\x01".to_vec();
    f.resize(16, 0);
    f.extend(le(2, 2)); // ET_EXEC
    f.extend(le(0xf3, 2));
    f.extend(le(1, 4));
    f.extend(le(entry, 8));
    f.extend(le(phoff as u64, 8));
    f.extend(le(shoff as u64, 8));
    f.extend(le(0, 4));
    f.extend([64, 0, 56, 0]);
    f.extend(le(segments.len() as u64, 2));
    f.extend([64, 0, 3, 0, 0, 0]);
    f.extend(ph);
    f.extend(body);
    f.extend(symtab);
    f.extend(strtab);
    f.extend(sh);
    f
}

/// The loader without the toolchain: entry 0, code below 2^16 into the image, every loaded byte into RAM, symbols;
/// `li a0, 1; ebreak` is the DUT's pass; ELFs that do not fit the EEI are refused.
#[test]
fn elf_loader_maps_an_image() {
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    // ld a1, 0(x0 + 0x10000 via lui); li a0, 1; ebreak (with a compressed c.nop in front: IALIGN 16).
    let code = [vec![0x01, 0x00], words(&[0x0001_05b7, 0x0005_b583, 0x0010_0513, 0x0010_0073])].concat();
    let data = 0x1122_3344_5566_7788u64.to_le_bytes().to_vec();
    let file = tiny_elf(0, &[(0, code.clone(), true), (0x10000, data, false)], &[("begin_signature", 0x10000), ("rvmodel_halt_pass", 10)]);
    let elf = Elf::parse(&file).unwrap();
    assert_eq!((elf.symbol("begin_signature"), elf.symbol("rvmodel_halt_pass"), elf.symbol("x")), (Some(0x10000), Some(10), None));
    assert_eq!(elf.read(0x10000, 8).unwrap(), 0x1122_3344_5566_7788u64.to_le_bytes());
    let image = elf.image().unwrap();
    assert_eq!(image.code_end, code.len() as u64 + 8);
    assert_eq!(image.words.len(), (code.len() + 8).div_ceil(4));
    assert_eq!(image.words[0], 0x05b7_0001);
    assert!(image.memory.contains(&(0x2000, 0x1122_3344_5566_7788)));
    let run = elf::run(&image, DEFAULT_LOG_RAM_WORDS, None, 100, |_, _| {}).unwrap();
    assert_eq!((run.end, run.machine.cause, run.machine.regs[10], run.machine.regs[11], run.cycles), (End::Halted, 3, 1, 0x1122_3344_5566_7788, 5));
    let stopped = elf::run(&image, DEFAULT_LOG_RAM_WORDS, Some(10), 100, |_, _| {}).unwrap();
    assert_eq!((stopped.end, stopped.machine.pc, stopped.cycles), (End::Stopped, 10, 3));

    assert!(Elf::parse(&tiny_elf(4, &[(0, code.clone(), true)], &[])).unwrap().image().unwrap_err().contains("entry point"));
    let past = Elf::parse(&tiny_elf(0, &[(0xfff0, code, true)], &[])).unwrap();
    assert!(past.image().unwrap_err().contains("code image"));
    assert!(Elf::parse(b"\x7fELF\x01\x01").is_err());
}
