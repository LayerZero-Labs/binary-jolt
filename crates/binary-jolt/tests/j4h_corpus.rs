//! J4h: the corpus driver (J4 plan §2.12b, §5.3, §5.4 stage 1). For one corpus entry, a guest directory with
//! `program.elf` and `program.json` and a fixture directory or none, it runs
//! - Jolt's tracer at the pin (`jolt_eei::reference`), and
//! - J4x: the honest run (`prover::honest::run_with`: least n, L, ℓ, ℓ′, d_U, the outputs and p) and the Jolt
//!   executor (`prover::exec::stream_to_halt`) in lockstep with the tracer, which steps once per Jolt instruction
//!   boundary (`testkit::lockstep`); the PC, x1..x39, the set of stored doublewords and their values, and the advice
//!   tape cursor must agree at every boundary;
//!
//! and reports one JSON object: the tracer's verdict (halts, faults at a PC, refused), the Jolt verdict (proves at the
//! least admitted parameters; refused with its J14 row; unsatisfiable at a PC with the stopping constraint), the
//! parameters, the table's shape and the first divergence. A halting run also reports its MUL/MULHU pairs
//! (`pairs::count_pairs`, checked against `pairs::find_pairs`).
//!
//! The code table is J4b1's `TableJ::build_with` (J9.2; instructions no provider answers are non-live rows until
//! every provider lands) with J4d's and J4g's providers (J4H_TABLE=j4b1, the default), or the test kit's
//! (`testkit::honest::compile` over the runtime image's text with Jolt's sweep starts, J4H_TABLE=kit). Both are built
//! and compared row by row on every entry (`tables`).
//!
//! Record schema `j4h-corpus/v2`. From v1: the reference machine is Jolt's tracer, so `j2` is `tracer` (also in
//! `first_divergence`, whose `field` may now be `stored addresses` or `advice tape cursor`); the tracer's report
//! carries its fault message instead of a fault class, and the N8/N9 inline-call counters of the retired J2 machine
//! are gone.
//!
//! Driving: `cargo test --release --test j4h_corpus -- --ignored --exact corpus` with J4H_MANIFEST (lines
//! `name<TAB>guest dir<TAB>fixture dir or -`) and J4H_OUT (JSON lines, appended and flushed per entry); options
//! J4H_N_MIN (default 12), J4H_N_MAX (30) and J4H_MAX_LOG2 (26: the lockstep run streams its cycles; above 2^26
//! cycles the honest parameters come from the streamed run's statistics instead of `run_with`'s stored run, marked
//! `streamed`).

use binary_jolt::zkvm::jolt_eei::reference::{minimal_elf as elf, Fault, Reference};
use binary_jolt::subprotocols::mtable::pairs::{self, MRecord};
use binary_jolt::zkvm::jolt_eei::{Fixture, Program};
use binary_jolt::subprotocols::router::rows::FetchTable;
use binary_jolt::zkvm::prover::advice_source::HonestHost;
use binary_jolt::zkvm::prover::testkit::honest::IntervalRegions;
use binary_jolt::zkvm::prover::exec::{stream_to_halt, MachineJ, CODE_BASE};
use binary_jolt::zkvm::prover::testkit::lockstep::{Lockstep, Mismatch};
use binary_jolt::zkvm::prover::honest::{choose_d_u, choose_l_ram, choose_n, entry_ram, run_with, Setup};
use binary_jolt::zkvm::prover::params::{ElfBytes, ProgramMode, ProgramRecord, Refusal};
use binary_jolt::zkvm::prover::table::place::Unprovided;
use binary_jolt::zkvm::prover::table::wvec::kflag;
use binary_jolt::zkvm::prover::table::TableJ;
use binary_jolt::zkvm::prover::templates::atomic::Atomics;
use binary_jolt::zkvm::prover::templates::system::System;
use binary_jolt::zkvm::prover::templates::traps::Traps;
use binary_jolt::zkvm::prover::templates::TemplateProvider;
use binary_jolt::zkvm::prover::testkit::honest::{compile, TableFx};
use binary_jolt::zkvm::prover::{L_MAX, L_MIN, RAM_START};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
struct Opts {
    n_min: usize,
    n_max: usize,
    max_log2: usize,
    /// Run on the test kit's table instead of J4b1's.
    kit: bool,
}

impl Opts {
    fn from_env() -> Opts {
        let get = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap_or_else(|_| panic!("{k}={v}")));
        let kit = std::env::var("J4H_TABLE").is_ok_and(|v| v == "kit");
        Opts { n_min: get("J4H_N_MIN", 12), n_max: get("J4H_N_MAX", 30), max_log2: get("J4H_MAX_LOG2", 26), kit }
    }
}

/// The two tables' shapes and their row-by-row comparison.
fn compare_tables(kit: &Result<TableFx, String>, j4b1: &Result<TableJ, Refusal>) -> Value {
    let shape = |w_f: u32, j_g: u64, r_pool: u64, ops: u16| json!({"w_f": w_f, "j_g": j_g, "r_pool": r_pool, "ops": ops});
    let k = kit.as_ref().map(|t| shape(t.w_f, t.j_g, t.r_pool, t.rows.iter().fold(0u16, |a, r| a | r.mop))).map_err(|e| json!(e));
    let j = j4b1.as_ref().map(|t| shape(t.w_f, t.j_g, t.r_pool, t.ops)).map_err(|e| json!(format!("{}: {}", e.row, e.why)));
    let mut out = json!({"kit": k.clone().unwrap_or_else(|e| json!({"error": e})), "j4b1": j.clone().unwrap_or_else(|e| json!({"error": e}))});
    if let (Ok(a), Ok(b)) = (kit, j4b1) {
        let (ra, rb) = (&a.rows, b.rows());
        let n = ra.len().max(rb.len());
        let differ: Vec<usize> = (0..n).filter(|&i| ra.get(i) != rb.get(i)).collect();
        out["rows_differ"] = json!(differ.len());
        out["first_differences"] = json!(differ
            .iter()
            .take(3)
            .map(|&i| json!({"index": i, "kit": format!("{:?}", ra.get(i)), "j4b1": format!("{:?}", rb.get(i))}))
            .collect::<Vec<_>>());
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

fn ceil_log2(x: u64) -> u32 {
    if x <= 1 { 0 } else { 64 - (x - 1).leading_zeros() }
}

/// The template providers of Jolt: J4d's inlines and 0x5B rows, J4g's traps, CSRs, atomics, EBREAK and FENCE.
fn providers() -> Vec<&'static dyn TemplateProvider> {
    let mut v = binary_jolt::zkvm::prover::testkit::honest::gen::providers();
    v.extend([&Traps as &dyn TemplateProvider, &System, &Atomics]);
    v
}

/// The Jolt code table of a program (the test kit's, until J4b1's `TableJ::build`): guest slots from `RAM_START`
/// to text_end over the runtime image's text bytes (zero outside [text_start, text_end)), Jolt's sweep starts.
fn table_of(program: &Program) -> Result<TableFx, String> {
    let img = &program.image;
    let (ts, te) = (img.text_start, img.text_end);
    if ts < RAM_START || te % 2 == 1 {
        return Err(format!("text [{ts:#x}, {te:#x}) is not an even range at or above RAM_START"));
    }
    let mut bytes = vec![0u8; (te - RAM_START) as usize];
    for (a, run) in &img.loaded {
        for (i, &b) in run.iter().enumerate() {
            let x = a + i as u64;
            if (ts..te).contains(&x) {
                bytes[(x - RAM_START) as usize] = b;
            }
        }
    }
    let parcels: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let starts: Vec<u64> = (0..parcels.len() as u64).filter(|&j| img.is_sweep_start(RAM_START + 2 * j)).collect();
    compile(&parcels, &starts, 0u64.wrapping_sub(program.layout.io_start()), &providers())
}

/// Runs one corpus entry (see the module doc).
fn drive(name: &str, guest: &Path, fixture_dir: Option<&Path>, o: &Opts) -> Value {
    let t0 = Instant::now();
    let elf = std::fs::read(guest.join("program.elf")).unwrap_or_default();
    let mut doc = json!({"schema": "j4h-corpus/v2", "name": name, "guest": guest.display().to_string(),
                         "fixture": fixture_dir.map(|f| f.display().to_string()), "elf_sha256": sha(&elf)});
    let refused = |doc: &mut Value, row: &str, why: String| {
        doc["kind1"] = json!({"verdict": "refused", "row": row, "why": why});
    };
    let program = match Program::read(guest) {
        Ok(p) => p,
        Err(e) => {
            // Jolt refuses the ELF (decode_elf, tohost, program.json): so does Magnetar (Π1, Π4).
            doc["tracer"] = json!({"verdict": "refused", "why": e});
            refused(&mut doc, "Π1", e);
            return doc;
        }
    };
    let fixture = match fixture_dir {
        Some(d) => Fixture::read(d).unwrap_or_else(|e| panic!("{}: {e}", d.display())),
        None => Fixture::default(),
    };
    let mut tracer = match program.reference(&fixture) {
        Ok(m) => m,
        Err(e) => {
            doc["tracer"] = json!({"verdict": "refused", "why": e});
            refused(&mut doc, "S3", e);
            return doc;
        }
    };
    let layout = program.layout;
    let img = &program.image;
    let text = (img.text_start, img.text_end);
    let io = layout.io_start();
    doc["layout"] = json!({"io_start": format!("{io:#x}"), "text": [format!("{:#x}", text.0), format!("{:#x}", text.1)],
                           "heap_end": format!("{:#x}", layout.heap_end), "program_size": layout.program_size});

    // The tables (Π2, Π6) and the entry (Π1, P_entry).
    let t1 = Instant::now();
    let kit = table_of(&program);
    let record = ProgramRecord {
        image: img.clone(),
        elf: Some(ElfBytes::new(elf.clone())),
        config: program.config,
        layout,
        mode: ProgramMode::Committed,
        n_max: o.n_max as u8,
    };
    let j4b1 = TableJ::build_with(&elf, &record, &providers(), Unprovided::NonLive).map(|(t, _)| t);
    doc["tables"] = compare_tables(&kit, &j4b1);
    doc["tables"]["secs"] = json!(t1.elapsed().as_secs_f64());
    let (table, w_pc, ops): (&dyn FetchTable, u32, u16) = if o.kit {
        match &kit {
            Ok(t) => (t as &dyn FetchTable, t.w_pc(), t.rows.iter().fold(0u16, |a, r| a | r.mop)),
            Err(e) => {
                refused(&mut doc, "Π2", e.clone());
                return finish_tracer_only(doc, &mut tracer, t0);
            }
        }
    } else {
        match &j4b1 {
            Ok(t) => (t as &dyn FetchTable, t.w_pc(), t.ops),
            Err(e) => {
                refused(&mut doc, e.row, e.why.clone());
                return finish_tracer_only(doc, &mut tracer, t0);
            }
        }
    };
    doc["table"] = json!({"source": if o.kit { "kit" } else { "j4b1" }, "w_pc": w_pc, "ops": ops});
    let entry = img.entry;
    let entry_ok = entry % 2 == 0
        && (text.0..text.1).contains(&entry)
        && img.is_sweep_start(entry)
        && table.row_at(entry - CODE_BASE).flags & kflag::LIVE != 0;
    if !entry_ok {
        refused(&mut doc, "Π1", format!("e_entry {entry:#x}: not an even, live sweep start in the text (P_entry)"));
        return finish_tracer_only(doc, &mut tracer, t0);
    }
    // L's range (J14.1): L_lo = max(17, ⌈log2 k_c0⌉), L_hi = max(L_lo, ⌈log2 k_h⌉) <= 32.
    let up = |a: u64| (a - io).div_ceil(8);
    let l_lo = L_MIN.max(ceil_log2(up(layout.stack_end)));
    let l_hi = l_lo.max(ceil_log2(up(layout.heap_end)));
    if l_hi > L_MAX {
        refused(&mut doc, "Π4", format!("span 2^{l_hi} doublewords > 2^{L_MAX}"));
        return finish_tracer_only(doc, &mut tracer, t0);
    }

    // The executor in lockstep with the tracer.
    let t2 = Instant::now();
    let mut text_bytes = vec![0u8; (text.1 - text.0) as usize];
    for (a, run) in &img.loaded {
        for (i, &b) in run.iter().enumerate() {
            if let Some(t) = (a + i as u64).checked_sub(text.0).filter(|&t| t < text_bytes.len() as u64) {
                text_bytes[t as usize] = b;
            }
        }
    }
    // The honest prover's tape (J12.1: existential): the bytes the tracer's run reads, i.e. its whole tape at its end
    // (the fixture's tape and what VirtualHostIO appended), so the advice loads return the tracer's values.
    let tape = {
        let mut pre = program.reference(&fixture).expect("the tracer accepted the fixture above");
        let _ = pre.run(1 << 36);
        pre.take_advice_tape()
    };
    let fixture = Fixture { advice_tape: Some(tape.clone()), ..fixture };
    let mut host = HonestHost::new(text.0, text_bytes, tape);
    let ram = entry_ram(&img.loaded, &layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, l_hi);
    let mut m = MachineJ::new(entry - CODE_BASE, w_pc, ram);
    let panic_k = Some((layout.panic - io) / 8);
    let regions_p1 = IntervalRegions::from_layout(&layout, text, l_hi, true);
    let mut boundaries = 0u64;
    let mut tracer_fault: Option<Fault> = None;
    let mut divergence: Option<Value> = None;
    // The lockstep run streams its cycles (no cap but n_max): the statistics the honest parameters need are kept, the
    // M cycles as pairing records (`run_with_trace`'s, for `pairs::choose`).
    let t_max = 1usize << o.n_max;
    let (mut m_recs, mut streamed, mut max_k, mut panic_store) = (Vec::new(), 0u32, None::<u64>, false);
    let check = Lockstep::new(tracer, m.ram.io_start());
    let lock = stream_to_halt(&mut m, table, &regions_p1, &mut host, panic_k, t_max, |mj, bd| {
        if divergence.is_some() || tracer_fault.is_some() {
            return;
        }
        match check.boundary(mj, bd) {
            Err(Mismatch::Fault(f)) => tracer_fault = Some(f),
            verdict => {
                boundaries += 1;
                if let Err(Mismatch::Divergence(d)) = verdict {
                    divergence = Some(json!({"boundary": boundaries, "instruction_pc": format!("{:#x}", d.instruction_pc),
                                             "field": d.field, "tracer": d.tracer, "kind1": d.executor}));
                }
            }
        }
    }, |c| {
        check.record(&c);
        if c.mop != 0 {
            m_recs.push(MRecord { t: streamed, mop: c.mop, rv1: c.rv1, rv2: c.rv2 });
        }
        streamed += 1;
        if c.memory_access {
            max_k = max_k.max(Some(c.ramaddr));
            panic_store |= c.store && Some(c.ramaddr) == panic_k;
        }
    });
    let lock_secs = t2.elapsed().as_secs_f64();
    let mut tracer = check.into_tracer();
    let agree_so_far = divergence.is_none();
    let mut prover = json!({});
    match &lock {
        Ok(r) => {
            prover = json!({"verdict": "halts", "steps": r.steps, "halt_cycle": r.halt_cycle, "m_cycles": m_recs.len(),
                         "max_window_index": max_k, "L_lo": l_lo, "L_hi": l_hi});
            // `pairs::choose` counts the MUL/MULHU pairs without matching them; the count must be the matcher's.
            let (count, matched) = (pairs::count_pairs(&m_recs), pairs::find_pairs(&m_recs).len());
            assert_eq!(count, matched, "the pair count against the matcher's pairs");
            prover["pairs"] = json!(count);
        }
        Err(stop) => {
            prover = json!({"verdict": "unsat", "unsat": format!("{:?}", stop.unsat), "pc": format!("{:#x}", stop.pc_a),
                         "cycle": stop.cycle, "L_lo": l_lo, "L_hi": l_hi});
        }
    }
    let kind1_steps = lock.as_ref().map(|r| r.steps).ok();
    let halt_cycle = lock.as_ref().map(|r| r.halt_cycle).ok();
    // The tracer to its own end (it stopped at the Jolt halt, a fault, or the Jolt stop).
    let tracer_end = match tracer_fault {
        Some(f) => Some(f),
        None => tracer.run(1 << 36).err(),
    };
    doc["tracer"] = tracer_report(&tracer, tracer_end.as_ref());
    // The execution verdicts agree: both halt after the same instructions with the same final state, or Jolt
    // stops at the instruction the tracer faults at.
    let agree = agree_so_far
        && match (&prover["verdict"].as_str(), &tracer_end) {
            (Some("halts"), None) => tracer.halted() && Some(tracer.steps) == kind1_steps,
            (Some("unsat"), Some(f)) => Some(format!("{:#x}", f.pc).as_str()) == prover["pc"].as_str(),
            _ => false,
        };
    doc["differential"] = json!({"boundaries": boundaries, "first_divergence": divergence, "agree": agree, "secs": lock_secs});

    // The honest run (S1-S7) when the execution halts: run_with (which keeps the padded run) under the runner's memory
    // cap; above it, the same choices from the streamed run's statistics and the machine's final state.
    if prover["verdict"] == "halts" && halt_cycle.is_some_and(|h| h >= 1 << o.max_log2) {
        let h = halt_cycle.unwrap() as u64;
        let s_out = (layout.output_end - layout.output_start) as usize;
        let s_u = layout.untrusted_advice_end - layout.untrusted_advice_start;
        let outputs: Vec<u8> = (layout.output_start..layout.output_end).map(|a| (m.ram.get((a - io) / 8) >> (8 * (a & 7))) as u8).collect();
        let (w_pan, w_term) = (m.ram.get((layout.panic - io) / 8), m.ram.get((layout.termination - io) / 8));
        let params = (|| -> Result<Value, Refusal> {
            let n = choose_n(h, m_recs.len(), ops, o.n_min, o.n_max)?;
            let l_ram = choose_l_ram(max_k, l_lo, l_hi)?;
            let pairs::Choice { l, lp, .. } = pairs::choose(n, ops, &m_recs);
            let l_g = binary_jolt::subprotocols::mtable::prefix::choose_l_g(l, &m_recs);
            let d_u = choose_d_u(fixture.untrusted_advice.len(), s_u)?;
            if (w_pan, w_term) != (panic_store as u64, !panic_store as u64) {
                return Err(Refusal { row: "S5", why: format!("p = {}: the final panic word is {w_pan:#x} and the termination word {w_term:#x}", panic_store as u8) });
            }
            Ok(json!({"n": n, "L": l_ram, "l": l, "lp": lp, "l_g": l_g, "d_u": d_u}))
        })();
        match params {
            Ok(p) => {
                let mut tracer_out = tracer.outputs().to_vec();
                tracer_out.resize(s_out.max(tracer_out.len()), 0);
                prover["verdict"] = json!("proves");
                prover["params"] = p;
                prover["streamed"] = json!(true);
                prover["p"] = json!(panic_store);
                prover["outputs_sha256"] = json!(sha(&outputs));
                prover["outputs_match_tracer"] = json!(outputs == tracer_out && panic_store == tracer.panicked());
            }
            Err(e) => {
                prover["verdict"] = json!("refused");
                prover["row"] = json!(e.row);
                prover["why"] = json!(e.why);
            }
        }
    } else if prover["verdict"] == "halts" {
        let t3 = Instant::now();
        let setup = Setup {
            entry,
            loaded: &img.loaded,
            text,
            layout: &layout,
            w_pc,
            ops,
            n_range: (o.n_min, o.n_max.min(o.max_log2)),
            l_range: (l_lo, l_hi),
        };
        match run_with(&setup, table, |p| IntervalRegions::from_layout(&layout, text, l_hi, p), &fixture) {
            Ok(h) => {
                let s_out = (layout.output_end - layout.output_start) as usize;
                let mut tracer_out = tracer.outputs().to_vec();
                tracer_out.resize(s_out.max(tracer_out.len()), 0);
                prover["verdict"] = json!("proves");
                prover["params"] = json!({"n": h.n, "L": h.l_ram, "l": h.l, "lp": h.lp, "l_g": h.l_g, "d_u": h.d_u});
                prover["p"] = json!(h.panic);
                prover["outputs_sha256"] = json!(sha(&h.outputs));
                prover["outputs_match_tracer"] = json!(h.outputs == tracer_out && h.panic == tracer.panicked());
                prover["honest_secs"] = json!(t3.elapsed().as_secs_f64());
            }
            Err(e) => {
                prover["verdict"] = json!("refused");
                prover["row"] = json!(e.row);
                prover["why"] = json!(e.why);
            }
        }
    }
    doc["kind1"] = prover;
    doc["secs"] = json!(t0.elapsed().as_secs_f64());
    doc
}

fn tracer_report(tracer: &Reference, end: Option<&Fault>) -> Value {
    let mut r = json!({
        "verdict": match end { None if tracer.halted() => "halts", None => "steps", Some(_) => "faults" },
        "steps": tracer.steps, "pc": format!("{:#x}", tracer.pc()), "panic": tracer.panicked(),
        "outputs_sha256": sha(tracer.outputs()), "outputs_len": tracer.outputs().len(),
    });
    if let Some(f) = end {
        r["fault_pc"] = json!(format!("{:#x}", f.pc));
        r["fault_detail"] = json!(f.message);
    }
    r
}

/// The report of an entry Jolt refuses before running: the tracer alone.
fn finish_tracer_only(mut doc: Value, tracer: &mut Reference, t0: Instant) -> Value {
    let end = tracer.run(1 << 36).err();
    doc["tracer"] = tracer_report(tracer, end.as_ref());
    doc["secs"] = json!(t0.elapsed().as_secs_f64());
    doc
}

/// Runs every entry of J4H_MANIFEST into J4H_OUT (see the module doc). A panic inside an entry is reported as that
/// entry's `crash` and the run goes on.
#[test]
#[ignore]
fn corpus() {
    let manifest = std::env::var("J4H_MANIFEST").expect("J4H_MANIFEST");
    let out = std::env::var("J4H_OUT").expect("J4H_OUT");
    let o = Opts::from_env();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).expect("J4H_OUT");
    for line in std::fs::read_to_string(&manifest).expect("manifest").lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (name, guest, fx) = (cols[0], Path::new(cols[1]), cols.get(2).copied().unwrap_or("-"));
        let fixture = (fx != "-").then(|| Path::new(fx));
        let doc = std::panic::catch_unwind(|| drive(name, guest, fixture, &o)).unwrap_or_else(|e| {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
            json!({"schema": "j4h-corpus/v2", "name": name, "crash": msg})
        });
        writeln!(f, "{doc}").unwrap();
        f.flush().unwrap();
        eprintln!("{name}: tracer {} / kind1 {} ({:.1}s)", doc["tracer"]["verdict"], doc["kind1"]["verdict"], doc["secs"].as_f64().unwrap_or(0.0));
    }
}

// ---- The driver on small ELFs ----

const MEM_CONF: &str = r#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
    "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 32768}}"#;

/// Writes a guest directory for `words` (after the SDK's exit: output words, termination = 1, `j .` when `exit`).
fn guest(name: &str, words: &[u32]) -> std::path::PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("j4h-corpus").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let text: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(dir.join("program.elf"), elf(&text)).unwrap();
    std::fs::write(dir.join("program.json"), MEM_CONF).unwrap();
    dir
}

/// The output region and the termination word of [`MEM_CONF`]'s layout for a text of `words` words.
fn io_of(words: usize) -> (u64, u64) {
    let mut c = binary_jolt::zkvm::jolt_eei::layout::MemConfig::from_program_json(MEM_CONF.as_bytes(), 4 * words as u64).unwrap();
    c.program_size = 4 * words as u64;
    let l = binary_jolt::zkvm::jolt_eei::layout::Layout::new(&c).unwrap();
    (l.output_start, l.termination)
}

/// A body, then the SDK's exit: x9 = output_start; sd x7, 0(x9); x11 = 1; sd x11, (termination - output_start)(x9);
/// j . (the I/O block depends on the memory configuration only, not on the program size).
fn sdk_program(body: &[u32]) -> Vec<u32> {
    use binary_jolt::zkvm::prover::testkit::honest::gen::*;
    let (out, term) = io_of(0);
    let mut w = body.to_vec();
    w.extend(load_u32(9, out as u32));
    w.extend([s(3, 9, 7, 0), i(0x13, 0, 11, 0, 1), s(3, 9, 11, (term - out) as i32), HALT]);
    w
}

#[test]
fn small_elfs_get_the_verdicts_of_the_tracer() {
    use binary_jolt::zkvm::prover::testkit::honest::gen::*;
    let o = Opts { n_min: 8, n_max: 22, max_log2: 22, kit: false };
    // Proves: arithmetic, a FENCE (J4g's template) and the SDK's exit.
    let body = [i(0x13, 0, 7, 0, 40), i(0x13, 0, 8, 0, 2), r(0x33, 0, 1, 7, 7, 8), 0x0ff0_000f, i(0x13, 0, 7, 7, 1)];
    let d = drive("ok", &guest("ok", &sdk_program(&body)), None, &o);
    assert_eq!(d["tracer"]["verdict"], "halts", "{d:#}");
    assert_eq!(d["kind1"]["verdict"], "proves", "{d:#}");
    assert_eq!(d["differential"]["agree"], true, "{d:#}");
    assert_eq!(d["kind1"]["outputs_match_tracer"], true, "{d:#}");
    // n is the least admitted for the halt and the M cycles (one MUL: the M table's 2^ℓ <= T/2).
    let v = &d["kind1"];
    let n = binary_jolt::zkvm::prover::honest::choose_n(v["halt_cycle"].as_u64().unwrap(), v["m_cycles"].as_u64().unwrap() as usize, d["table"]["ops"].as_u64().unwrap() as u16, 8, 22).unwrap();
    assert_eq!(v["params"]["n"], n);
    assert!(n <= 9 && v["m_cycles"] == 1, "{d:#}");
    assert_eq!(d["kind1"]["p"], false);
    // Unsatisfiable where the tracer faults: a misaligned load (LD from output_start + 4).
    let mut body = load_u32(9, io_of(0).0 as u32);
    body.push(i(0x03, 3, 10, 9, 4));
    let d = drive("misaligned", &guest("misaligned", &sdk_program(&body)), None, &o);
    assert_eq!(d["tracer"]["verdict"], "faults", "{d:#}");
    assert_eq!(d["kind1"]["verdict"], "unsat", "{d:#}");
    assert_eq!(d["kind1"]["pc"], d["tracer"]["fault_pc"], "{d:#}");
    assert_eq!(d["differential"]["agree"], true, "{d:#}");
    // No termination store: the tracer halts, Jolt refuses (J6.4's E: termination = 1 - p).
    let mut w = sdk_program(&[i(0x13, 0, 7, 0, 5)]);
    let k = w.len() - 2;
    w[k] = i(0x13, 0, 0, 0, 0);
    let d = drive("no-exit", &guest("no-exit", &w), None, &o);
    assert_eq!((d["tracer"]["verdict"].as_str(), d["kind1"]["verdict"].as_str(), d["kind1"]["row"].as_str()), (Some("halts"), Some("refused"), Some("S5")), "{d:#}");
    // An ELF Jolt refuses (a text ending inside a 4-byte instruction): refused by both.
    let dir = guest("refused", &[]);
    std::fs::write(dir.join("program.elf"), elf(&[0x13, 0, 0, 0, 0x13, 0])).unwrap();
    let d = drive("refused", &dir, None, &o);
    assert_eq!((d["tracer"]["verdict"].as_str(), d["kind1"]["verdict"].as_str()), (Some("refused"), Some("refused")), "{d:#}");
}
