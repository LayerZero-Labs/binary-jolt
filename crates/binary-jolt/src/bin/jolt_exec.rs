//! J2: runs an external guest program's fixture in binary-jolt's Jolt-compatible execute-only mode (`binary_jolt::jolt_eei`) and
//! writes the report an external reference harness (Jolt's tracer at 44a878f0) writes,
//! plus binary-jolt's cycle count and the memory census.
//!
//! Usage: jolt_exec <elf-dir> <fixture-dir|-> <out.json> [--dump <first> <count> <path>] [--max-steps <n>]
//!                  [--advice-tape-out <path>]
//!
//! The fixture's `advice_tape.bin`, if present, pre-fills the advice tape; `--advice-tape-out` writes the tape the
//! run leaves (the SDK's `compute_advice` output). An ELF Jolt refuses gives a report with `refused` and exit
//! status 3; a fault, a report with `fault` and exit status 2. Inlines run through the inline module
//! (`binary_jolt::inlines`). `unprovable` counts the inline calls the tracer runs and the Jolt-mode prover makes
//! unsatisfiable (J3 spec J5.6: N8, rs3 = x0 on a kind that reads rs3; N9, a call at a PC that is not an
//! instruction start of Jolt's linear sweep).

use binary_jolt::jolt_eei::inline::{InlineBackend, Pure};
use binary_jolt::jolt_eei::{ext, machine, Fixture, Program};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;

fn h64(v: u64) -> String {
    format!("{v:#018x}")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 4,
        "usage: jolt_exec <elf-dir> <fixture-dir|-> <out.json> [--dump <first> <count> <path>] [--max-steps <n>] [--advice-tape-out <path>]"
    );
    let flag = |name: &str| args.iter().position(|a| a == name);
    let (elf_dir, fixture_dir, out) = (PathBuf::from(&args[1]), &args[2], PathBuf::from(&args[3]));
    let max_steps: u64 = flag("--max-steps").map_or(1 << 36, |i| args[i + 1].parse().expect("max steps"));

    let t0 = Instant::now();
    let elf = std::fs::read(elf_dir.join("program.elf")).expect("program.elf");
    let program = match Program::read(&elf_dir) {
        Ok(p) => p,
        Err(e) => {
            let doc = json!({"schema": "jolt-exec/v3", "side": "magnetar jolt_eei", "elf_sha256": machine::hex(&Sha256::digest(&elf)),
                             "fixture": fixture_dir, "refused": e});
            std::fs::write(&out, serde_json::to_vec_pretty(&doc).expect("encode")).expect("write");
            eprintln!("{fixture_dir}: refused: {e}");
            std::process::exit(3);
        }
    };
    let fixture = if fixture_dir == "-" { Fixture::default() } else { Fixture::read(&PathBuf::from(fixture_dir)).expect("fixture") };
    let segment_mismatches = program.image.segment_mismatches(&elf).ok();
    let mut m = program.machine(&fixture).unwrap_or_else(|e| panic!("{e}"));
    let setup = t0.elapsed().as_secs_f64();

    let mut pure = Pure::default();
    let backend: &mut dyn InlineBackend = &mut pure;
    let backend_name = backend.name();
    let mut dump_file = flag("--dump").map(|i| {
        let first: u64 = args[i + 1].parse().expect("first");
        let count: u64 = args[i + 2].parse().expect("count");
        (first, first + count, std::io::BufWriter::new(std::fs::File::create(&args[i + 3]).expect("dump")))
    });
    let dump = dump_file.as_mut().map(|(a, b, f)| (*a, *b, f as &mut dyn std::io::Write));

    let t1 = Instant::now();
    let outcome = m.run(backend, max_steps, dump);
    let secs = t1.elapsed().as_secs_f64();
    drop(dump_file);
    if let Some(i) = flag("--advice-tape-out") {
        std::fs::write(&args[i + 1], &m.advice_tape).expect("advice tape out");
    }

    let (ram_digest, ram_nonzero) = m.ram_digest();
    let (io_digest, io_nonzero) = m.io_digest();
    let l = &program.layout;
    let regions: Vec<_> = m
        .census
        .regions
        .iter()
        .map(|r| {
            json!({"name": r.name, "lo": h64(r.lo), "hi": h64(r.hi), "reads": r.reads, "writes": r.writes,
                   "distinct_words": r.distinct_words, "min_address": r.min_address.map(h64), "max_address": r.max_address.map(h64)})
        })
        .collect();
    let touched: Vec<u64> = m.census.regions.iter().filter_map(|r| r.max_address).collect();
    let lowest: Vec<u64> = m.census.regions.iter().filter_map(|r| r.min_address).collect();
    let classes = m.classes();
    let csr_ran = classes.keys().any(|c| c.starts_with("system "));
    // Jolt's rows for the inline calls (the per-kind sequence lengths at the pin).
    let inline_jolt_rows: u64 = classes
        .iter()
        .filter_map(|(c, n)| {
            let mut k = c.strip_prefix("inline ")?.split('/');
            let op = u32::from_str_radix(k.next()?.trim_start_matches("0x"), 16).ok()?;
            let f3: u32 = k.next()?.parse().ok()?;
            let f7 = u32::from_str_radix(k.next()?.trim_start_matches("0x"), 16).ok()?;
            Some(binary_jolt::inlines::jolt_rows(f7 << 25 | f3 << 12 | op)? as u64 * n)
        })
        .sum();
    let doc = json!({
        "schema": "jolt-exec/v3",
        "side": "magnetar jolt_eei",
        "elf_sha256": program.elf_sha256,
        "fixture": fixture_dir,
        "entry": h64(program.image.entry),
        "program_end": h64(program.image.program_end),
        "layout": format!("{l:?}"),
        "segment_vs_section_bytes": segment_mismatches,
        "raw_instructions": m.steps,
        "magnetar_cycles": m.magnetar_cycles,
        "fetched_instructions": m.fetched_steps,
        "stalled": m.stalled,
        "fault": outcome.as_ref().err().map(|f| f.to_string()),
        "fault_class": outcome.as_ref().err().map(|f| f.class()),
        "spoiled": m.spoiled,
        "final": {"pc": h64(m.pc), "x": m.x.iter().map(|&v| h64(v)).collect::<Vec<_>>(),
                  "csr": m.csr.iter().map(|&v| h64(v)).collect::<Vec<_>>(),
                  "reservation": m.reservation.iter().map(|&v| h64(v)).collect::<Vec<_>>(), "vr40": h64(m.vr40)},
        // Executions the tracer runs and the Jolt-mode prover cannot prove (J3 spec J5.6 N8, N9); J2 only.
        "unprovable": {"rs3_x0_inline_calls": m.unprovable.rs3_x0_calls, "n8_calls": m.unprovable.n8_calls,
                       "n8_first_pc": m.unprovable.n8_first_pc.map(h64), "n9_calls": m.unprovable.n9_calls,
                       "n9_first_pc": m.unprovable.n9_first_pc.map(h64)},
        "panic": m.device.panic,
        "outputs_hex": machine::hex(&m.device.outputs),
        "panic_writes": m.census.panic_writes,
        "termination_writes": m.census.termination_writes,
        "ram_digest": ram_digest,
        "ram_nonzero_words": ram_nonzero,
        "io_digest": io_digest,
        "io_nonzero_words": io_nonzero,
        "advice_tape": {"in_sha256": fixture.advice_tape.as_ref().map(|t| machine::hex(&Sha256::digest(t))),
                        "len": m.advice_tape.len(), "read_position": m.tape_at,
                        "sha256": machine::hex(&Sha256::digest(&m.advice_tape))},
        "trace_digest": m.digest.hex(),
        "checkpoint_log2": machine::CHECKPOINT_LOG2,
        "checkpoints": m.checkpoints,
        "classes": classes,
        "census": {
            "csr_ran": csr_ran,
            "inline_jolt_rows": inline_jolt_rows,
            "regions": regions,
            "distinct_words": m.census.distinct_words(),
            "lowest_address": lowest.iter().min().copied().map(h64),
            "highest_address": touched.iter().max().copied().map(h64),
            "csr_names": ext::CSRS.iter().map(|c| c.1).collect::<Vec<_>>(),
            "inline_backend": backend_name,
        },
        "setup_secs": setup,
        "secs": secs,
    });
    std::fs::write(&out, serde_json::to_vec_pretty(&doc).expect("encode")).expect("write");
    eprintln!(
        "{fixture_dir}: raw={} magnetar_cycles={} stalled={} fault={:?} panic={} secs={secs:.1} ({:.1} MHz)",
        m.steps,
        m.magnetar_cycles,
        m.stalled,
        outcome.as_ref().err(),
        m.device.panic,
        m.steps as f64 / secs / 1e6
    );
    if outcome.is_err() {
        std::process::exit(2);
    }
}
