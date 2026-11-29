//! The in-repo Jolt tracer (the workspace member `tracer/`) against J2 (`jolt_eei::Machine`) on the
//! corpus manifests (`name \t guest dir \t fixture dir` per line): the outputs, the panic flag, the halt, the guest
//! steps (the tracer's rows ending an instruction: `virtual_sequence_remaining` None or 0) and the advice tape.
//! `TRACER_CMP_MODE=trace` (default): the tracer's public `trace`, serial unless `TRACER_PARALLEL` is set (it reads the
//! variable itself); `TRACER_CMP_MODE=execute`: the emulator ticked execute-only through the public `create_emulator` seam,
//! one tick per guest instruction (stopping, as `trace` does, at the first tick that adds no row), for the traces too
//! large to keep. One JSON line per entry to `TRACER_CMP_OUT`, with each side's wall time. Ignored by default:
//! `TRACER_CMP_MANIFEST=… TRACER_CMP_OUT=… cargo test --release --test tracer_vs_j2 -- --ignored --nocapture`.

use binary_jolt::jolt_eei::inline::Pure;
use binary_jolt::jolt_eei::{Fixture, Program};
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn sha(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn entry(name: &str, guest: &Path, fixture_dir: Option<&Path>) -> Value {
    let mut doc = json!({"schema": "tracer-vs-j2/v1", "name": name, "tracer_parallel": std::env::var("TRACER_PARALLEL").ok()});
    let elf = match std::fs::read(guest.join("program.elf")) {
        Ok(e) => e,
        Err(e) => return json!({"name": name, "error": format!("program.elf: {e}")}),
    };
    let program = match Program::read(guest) {
        Ok(p) => p,
        Err(e) => return json!({"name": name, "error": format!("J2 refuses the program: {e}")}),
    };
    let fixture = match fixture_dir.map(Fixture::read) {
        Some(Ok(f)) => f,
        Some(Err(e)) => return json!({"name": name, "error": format!("fixture: {e}")}),
        None => Fixture::default(),
    };

    // J2, as `Machine::run` (the reference the corpus driver compares kind 1 with).
    let t = Instant::now();
    let j2 = match program.machine(&fixture) {
        Ok(mut m) => {
            let r = m.run(&mut Pure::default(), 1 << 40, None);
            json!({"steps": m.steps, "halted": r.is_ok() && m.stalled, "fault": r.err().map(|f| format!("{f:?}")),
                   "panic": m.device.panic, "outputs_sha256": sha(&m.device.outputs), "outputs_len": m.device.outputs.len(),
                   "tape_len": m.advice_tape.len(), "tape_sha256": sha(&m.advice_tape), "secs": t.elapsed().as_secs_f64()})
        }
        Err(e) => json!({"refused": e, "secs": t.elapsed().as_secs_f64()}),
    };

    // The tracer, through its public `trace` (serial, or two-pass parallel under TRACER_PARALLEL).
    let c = &program.config;
    let config = jolt_common::jolt_device::MemoryConfig {
        max_input_size: c.max_input_size,
        max_trusted_advice_size: c.max_trusted_advice_size,
        max_untrusted_advice_size: c.max_untrusted_advice_size,
        max_output_size: c.max_output_size,
        stack_size: c.stack_size,
        heap_size: c.heap_size,
        program_size: Some(c.program_size),
    };
    let tape = fixture.advice_tape.clone().map(tracer::AdviceTape::from_bytes);
    let execute_only = std::env::var("TRACER_CMP_MODE").as_deref() == Ok("execute");
    let t = Instant::now();
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if execute_only {
            let mut emulator = tracer::create_emulator(&elf, None, &fixture.input, &fixture.untrusted_advice, &fixture.trusted_advice, &config, tape);
            let mut steps = 0usize;
            loop {
                let before = emulator.get_cpu().trace_len;
                emulator.tick(None);
                if emulator.get_cpu().trace_len == before {
                    break;
                }
                steps += 1;
            }
            let rows = emulator.get_cpu().trace_len;
            let device = emulator.get_cpu().mmu.jolt_device.clone().expect("the JoltDevice");
            (steps, rows, device, emulator.take_advice_tape())
        } else {
            let (_lazy, cycles, _memory, device, tape) =
                tracer::trace(&elf, None, &fixture.input, &fixture.untrusted_advice, &fixture.trusted_advice, &config, tape);
            let steps = cycles.iter().filter(|c| matches!(c.instruction().virtual_sequence_remaining(), None | Some(0))).count();
            (steps, cycles.len(), device, tape)
        }
    }));
    let tr = match run {
        Ok((steps, rows, device, tape)) => {
            let secs = t.elapsed().as_secs_f64();
            let tape = tape.into_bytes();
            json!({"mode": if execute_only { "execute" } else { "trace" }, "steps": steps, "rows": rows, "panic": device.panic,
                   "outputs_sha256": sha(&device.outputs), "outputs_len": device.outputs.len(), "tape_len": tape.len(),
                   "tape_sha256": sha(&tape), "secs": secs})
        }
        Err(p) => {
            let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            json!({"panicked": why, "secs": t.elapsed().as_secs_f64()})
        }
    };

    let same = |k: &str| j2.get(k).is_some() && j2.get(k) == tr.get(k);
    let diffs: Vec<&str> = ["steps", "panic", "outputs_sha256", "tape_sha256"].into_iter().filter(|k| !same(k)).collect();
    doc["j2"] = j2;
    doc["tracer"] = tr;
    doc["identical"] = json!(diffs.is_empty());
    doc["differs"] = json!(diffs);
    doc
}

#[test]
#[ignore]
fn tracer_vs_j2() {
    let manifest = std::env::var("TRACER_CMP_MANIFEST").expect("TRACER_CMP_MANIFEST");
    let out = std::env::var("TRACER_CMP_OUT").expect("TRACER_CMP_OUT");
    let mut sink = std::fs::OpenOptions::new().create(true).append(true).open(&out).expect("TRACER_CMP_OUT");
    for line in std::fs::read_to_string(&manifest).expect("manifest").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if line.trim().is_empty() || line.starts_with('#') || f.len() < 2 {
            continue;
        }
        let doc = entry(f[0], Path::new(f[1]), f.get(2).filter(|s| !s.is_empty()).map(Path::new));
        eprintln!("tracer-vs-j2 {} identical={} differs={} j2_steps={} tracer_steps={} j2_s={:.2} tracer_s={:.2}", f[0], doc["identical"], doc["differs"],
                  doc["j2"]["steps"], doc["tracer"]["steps"], doc["j2"]["secs"].as_f64().unwrap_or(-1.0), doc["tracer"]["secs"].as_f64().unwrap_or(-1.0));
        writeln!(sink, "{doc}").expect("TRACER_CMP_OUT");
    }
}
