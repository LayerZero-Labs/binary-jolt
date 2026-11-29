//! J4h: the corpus driver (J4 plan §2.12b, §5.3, §5.4 stage 1). For one corpus entry, a guest directory with
//! `program.elf` and `program.json` and a fixture directory or none, it runs
//! - J2 (`jolt_eei::Machine`: Jolt's EEI, which matches Jolt's tracer at the pin on J2's corpus), and
//! - J4x: the honest run (`jolt_mode::honest::run_with`: least n, L, ℓ, ℓ′, d_U, the outputs and p) and the kind-1
//!   executor (`jolt_mode::exec::run_to_halt`) in lockstep with J2, which steps once per kind-1 instruction boundary; the
//!   PC, x1..x31 and the vr40-free trace digest must agree at every boundary;
//!
//! and reports one JSON object: J2's verdict (halts, faults at a PC, refused), the kind-1 verdict (proves at the least
//! admitted parameters; refused with its J14 row; unsatisfiable at a PC with the stopping constraint), the parameters,
//! the table's shape and the first divergence. The tracer's own verdict comes from its report (jolt-ref), which
//! `tools/jolt-examples/run.py` compares with J2's.
//!
//! The code table is J4b1's `TableJ::build_with` (J9.2; instructions no provider answers are non-live rows until
//! every provider lands) with J4d's and J4g's providers (J4H_TABLE=j4b1, the default), or the test kit's
//! (`testkit::honest::compile` over the runtime image's text with Jolt's sweep starts, J4H_TABLE=kit). Both are built
//! and compared row by row on every entry (`tables`).
//!
//! Driving: `cargo test --release --test j4h_corpus -- --ignored --exact corpus` with J4H_MANIFEST (lines
//! `name<TAB>guest dir<TAB>fixture dir or -`) and J4H_OUT (JSON lines, appended and flushed per entry); options
//! J4H_N_MIN (default 12), J4H_N_MAX (30) and J4H_MAX_LOG2 (26: the lockstep run streams its cycles; above 2^26
//! cycles the honest parameters come from the streamed run's statistics instead of `run_with`'s stored run, marked
//! `streamed`).
//!
//! The tracer path's oracle (J4H_TRACER = a chunk size in kind-1 cycles; off by default): where `run_with` keeps the run,
//! the run from the in-repo Jolt tracer plus the per-group layer (`jolt_mode::tracer_orchestrate::run`, chunks cut near
//! that size) must give the executor's cycles word for word to the halt, the same stall and the same facts
//! (`jolt_mode.tracer`: `same`, or `differs` with the first differing cycle, or the refusal).

use binary_jolt::jolt_eei::inline::Pure;
use binary_jolt::jolt_eei::machine::{Fault, Machine, TraceDigest};
use binary_jolt::jolt_eei::{Fixture, Program};
use binary_jolt::router::kind1::FetchTable;
use binary_jolt::jolt_mode::advice_source::HonestHost;
use binary_jolt::jolt_mode::exec::{stream_to_halt, DeviceView, MachineJ, CODE_BASE};
use binary_jolt::jolt_eei::layout::MemConfig;
use binary_jolt::jolt_mode::exec::IntervalRegions;
use binary_jolt::jolt_mode::honest::{choose_d_u, choose_l_ram, choose_n, entry_ram, run_with, HonestJ, Setup};
use binary_jolt::jolt_mode::params::{ElfBytes, ProgramMode, ProgramRecord, Refusal};
use binary_jolt::jolt_mode::tracer_orchestrate::{self, TracerOptions};
use binary_jolt::jolt_mode::table::place::Unprovided;
use binary_jolt::jolt_mode::table::wvec::kflag;
use binary_jolt::jolt_mode::table::TableJ;
use binary_jolt::jolt_mode::templates::atomic::Atomics;
use binary_jolt::jolt_mode::templates::system::System;
use binary_jolt::jolt_mode::templates::traps::Traps;
use binary_jolt::jolt_mode::templates::TemplateProvider;
use binary_jolt::jolt_mode::testkit::honest::{compile, regions, TableFx};
use binary_jolt::jolt_mode::{L_MAX, L_MIN, RAM_START};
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
    /// The tracer path's oracle: its chunk size in kind-1 cycles (0: off).
    tracer_chunk: u64,
}

impl Opts {
    fn from_env() -> Opts {
        let get = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap_or_else(|_| panic!("{k}={v}")));
        let kit = std::env::var("J4H_TABLE").is_ok_and(|v| v == "kit");
        let tracer_chunk = get("J4H_TRACER", 0) as u64;
        Opts { n_min: get("J4H_N_MIN", 12), n_max: get("J4H_N_MAX", 30), max_log2: get("J4H_MAX_LOG2", 26), kit, tracer_chunk }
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

/// The template providers of kind 1: J4d's inlines and 0x5B rows, J4g's traps, CSRs, atomics, EBREAK and FENCE.
fn providers() -> Vec<&'static dyn TemplateProvider> {
    let mut v = binary_jolt::jolt_mode::testkit::honest::gen::providers();
    v.extend([&Traps as &dyn TemplateProvider, &System, &Atomics]);
    v
}

/// J2's trace digest without J2F's vr40 term, rebuilt from J2's per-step effects (as `tests/j4x_exec.rs`): the new
/// PC; x1..x39 that changed; J2's store journal; the tape's read position (not the bytes VirtualHostIO appends).
struct J2View {
    digest: TraceDigest,
    regs: [u64; 39],
    tape: (usize, usize),
}

fn j2_regs(j2: &Machine) -> [u64; 39] {
    std::array::from_fn(|i| match i {
        0..=30 => j2.x[i + 1],
        31 | 32 => j2.reservation[i - 31],
        _ => j2.csr[i - 33],
    })
}

impl J2View {
    fn new(j2: &Machine) -> J2View {
        J2View { digest: TraceDigest::default(), regs: j2_regs(j2), tape: (j2.advice_tape.len(), j2.tape_at) }
    }

    fn step(&mut self, j2: &Machine) {
        self.digest.absorb(j2.pc);
        let regs = j2_regs(j2);
        for (r, (&a, &b)) in self.regs.iter().zip(&regs).enumerate() {
            if a != b {
                self.digest.absorb(TraceDigest::REGISTER | (r + 1) as u64);
                self.digest.absorb(b);
            }
        }
        self.regs = regs;
        for &(address, _, after) in &j2.stores {
            self.digest.absorb(TraceDigest::MEMORY);
            self.digest.absorb(address);
            self.digest.absorb(after);
        }
        // Bytes VirtualHostIO appends to the tape are host-only (J12.3: kind 1's row is a no-op), so the view leaves
        // them out; kind 1's host starts from the whole tape J2 reads (see `drive`).
        if j2.tape_at != self.tape.1 {
            self.digest.absorb(TraceDigest::READ);
            self.digest.absorb(j2.tape_at as u64);
        }
        self.tape = (j2.advice_tape.len(), j2.tape_at);
    }
}

fn fault_pc(f: &Fault) -> Option<u64> {
    match *f {
        Fault::Decode { pc, .. }
        | Fault::Fetch { pc, .. }
        | Fault::Misaligned { pc, .. }
        | Fault::Memory { pc, .. }
        | Fault::AssertEq { pc }
        | Fault::AdviceTape { pc }
        | Fault::ReservationOutsideRam { pc, .. }
        | Fault::Inline { pc, .. } => Some(pc),
        Fault::Steps { .. } => None,
    }
}

/// The kind-1 code table of a program (the test kit's, until J4b1's `TableJ::build`): guest slots from `RAM_START`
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
    let mut doc = json!({"schema": "j4h-corpus/v1", "name": name, "guest": guest.display().to_string(),
                         "fixture": fixture_dir.map(|f| f.display().to_string()), "elf_sha256": sha(&elf)});
    let refused = |doc: &mut Value, row: &str, why: String| {
        doc["kind1"] = json!({"verdict": "refused", "row": row, "why": why});
    };
    let program = match Program::read(guest) {
        Ok(p) => p,
        Err(e) => {
            // Jolt refuses the ELF (decode_elf, tohost, program.json): so does kind 1 (Π1, Π4).
            doc["j2"] = json!({"verdict": "refused", "why": e});
            refused(&mut doc, "Π1", e);
            return doc;
        }
    };
    let fixture = match fixture_dir {
        Some(d) => Fixture::read(d).unwrap_or_else(|e| panic!("{}: {e}", d.display())),
        None => Fixture::default(),
    };
    let mut j2 = match program.machine(&fixture) {
        Ok(m) => m,
        Err(e) => {
            doc["j2"] = json!({"verdict": "refused", "why": e});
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
                return finish_j2_only(doc, &mut j2, t0);
            }
        }
    } else {
        match &j4b1 {
            Ok(t) => (t as &dyn FetchTable, t.w_pc(), t.ops),
            Err(e) => {
                refused(&mut doc, e.row, e.why.clone());
                return finish_j2_only(doc, &mut j2, t0);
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
        return finish_j2_only(doc, &mut j2, t0);
    }
    // L's range (J14.1): L_lo = max(17, ⌈log2 k_c0⌉), L_hi = max(L_lo, ⌈log2 k_h⌉) <= 32.
    let up = |a: u64| (a - io).div_ceil(8);
    let l_lo = L_MIN.max(ceil_log2(up(layout.stack_end)));
    let l_hi = l_lo.max(ceil_log2(up(layout.heap_end)));
    if l_hi > L_MAX {
        refused(&mut doc, "Π4", format!("span 2^{l_hi} doublewords > 2^{L_MAX}"));
        return finish_j2_only(doc, &mut j2, t0);
    }

    // The executor in lockstep with J2.
    let t2 = Instant::now();
    let mut text_bytes = vec![0u8; (text.1 - text.0) as usize];
    for (a, run) in &img.loaded {
        for (i, &b) in run.iter().enumerate() {
            if let Some(t) = (a + i as u64).checked_sub(text.0).filter(|&t| t < text_bytes.len() as u64) {
                text_bytes[t as usize] = b;
            }
        }
    }
    // The honest prover's tape (J12.1: existential): the bytes J2's run reads, i.e. J2's whole tape at its end (the
    // fixture's tape and what VirtualHostIO appended), so the advice loads return J2's values.
    let tape = {
        let mut pre = program.machine(&fixture).expect("J2 accepted the fixture above");
        let _ = pre.run(&mut Pure::default(), 1 << 36, None);
        pre.advice_tape
    };
    let fixture = Fixture { advice_tape: Some(tape.clone()), ..fixture };
    let mut host = HonestHost::new(text.0, text_bytes, tape);
    let ram = entry_ram(&img.loaded, &layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, l_hi);
    let mut m = MachineJ::new(entry - CODE_BASE, w_pc, ram);
    let device = DeviceView { panic_k: Some((layout.panic - io) / 8), term_k: Some((layout.termination - io) / 8) };
    let regions_p1 = regions(&layout, text, l_hi, true);
    let mut view = J2View::new(&j2);
    let mut pure = Pure::default();
    let mut boundaries = 0u64;
    let mut j2_fault: Option<(u64, Fault)> = None;
    let mut divergence: Option<Value> = None;
    // The lockstep run streams its cycles (no cap but n_max): the statistics the honest parameters need are kept.
    let t_max = 1usize << o.n_max;
    let (mut m_cycles, mut max_k, mut panic_store) = (0usize, None::<u64>, false);
    let lock = stream_to_halt(&mut m, table, &regions_p1, &mut host, device, t_max, |mj, bd, digest| {
        if divergence.is_some() || j2_fault.is_some() {
            return;
        }
        let pc_a = CODE_BASE + bd.pc_f;
        if let Err(f) = j2.step(&mut pure) {
            j2_fault = Some((boundaries, f));
            return;
        }
        boundaries += 1;
        view.step(&j2);
        let field = if j2.pc != CODE_BASE + mj.pc_f {
            Some(("pc", format!("{:#x}", j2.pc), format!("{:#x}", CODE_BASE + mj.pc_f)))
        } else if j2.x[1..] != mj.x[1..32] {
            let r = (1..32).find(|&r| j2.x[r] != mj.x[r]).unwrap();
            Some(("register", format!("x{r} = {:#x}", j2.x[r]), format!("x{r} = {:#x}", mj.x[r])))
        } else if view.digest != *digest {
            Some(("digest", String::new(), String::new()))
        } else {
            None
        };
        if let Some((what, a, b)) = field {
            divergence = Some(json!({"boundary": boundaries, "instruction_pc": format!("{pc_a:#x}"), "field": what, "j2": a, "kind1": b}));
        }
    }, |c| {
        m_cycles += (c.mop != 0) as usize;
        if c.memory_access {
            max_k = max_k.max(Some(c.ramaddr));
            panic_store |= c.store && Some(c.ramaddr) == device.panic_k;
        }
    });
    let lock_secs = t2.elapsed().as_secs_f64();
    let agree_so_far = divergence.is_none();
    let mut jolt_mode = json!({});
    match &lock {
        Ok(r) => {
            jolt_mode = json!({"verdict": "halts", "steps": r.steps, "halt_cycle": r.halt_cycle, "m_cycles": m_cycles,
                         "max_window_index": max_k, "L_lo": l_lo, "L_hi": l_hi});
        }
        Err(stop) => {
            jolt_mode = json!({"verdict": "unsat", "unsat": format!("{:?}", stop.unsat), "pc": format!("{:#x}", stop.pc_a),
                         "cycle": stop.cycle, "L_lo": l_lo, "L_hi": l_hi});
        }
    }
    let kind1_steps = lock.as_ref().map(|r| r.steps).ok();
    let halt_cycle = lock.as_ref().map(|r| r.halt_cycle).ok();
    // J2 to its own end (it stopped at the kind-1 halt, a fault, or the kind-1 stop).
    let j2_rest = if j2_fault.is_none() && !j2.stalled { j2.run(&mut pure, 1 << 36, None).err() } else { None };
    let j2_end = j2_fault.as_ref().map(|(_, f)| f.clone()).or(j2_rest);
    doc["j2"] = j2_report(&j2, j2_end.as_ref());
    // The execution verdicts agree: both halt after the same instructions with the same final state, or kind 1
    // stops at the instruction J2 faults at.
    let agree = agree_so_far
        && match (&jolt_mode["verdict"].as_str(), &j2_end) {
            (Some("halts"), None) => j2.stalled && Some(j2.steps) == kind1_steps,
            (Some("unsat"), Some(f)) => fault_pc(f).map(|pc| format!("{pc:#x}")) == jolt_mode["pc"].as_str().map(str::to_string),
            _ => false,
        };
    doc["differential"] = json!({"boundaries": boundaries, "first_divergence": divergence, "agree": agree, "secs": lock_secs});

    // The honest run (S1-S7) when the execution halts: run_with (which keeps the padded run) under the runner's memory
    // cap; above it, the same choices from the streamed run's statistics and the machine's final state.
    if jolt_mode["verdict"] == "halts" && halt_cycle.is_some_and(|h| h >= 1 << o.max_log2) {
        let h = halt_cycle.unwrap() as u64;
        let s_out = (layout.output_end - layout.output_start) as usize;
        let s_u = layout.untrusted_advice_end - layout.untrusted_advice_start;
        let outputs: Vec<u8> = (layout.output_start..layout.output_end).map(|a| (m.ram.get((a - io) / 8) >> (8 * (a & 7))) as u8).collect();
        let (w_pan, w_term) = (m.ram.get((layout.panic - io) / 8), m.ram.get((layout.termination - io) / 8));
        let params = (|| -> Result<Value, Refusal> {
            let n = choose_n(h, m_cycles, ops, o.n_min, o.n_max)?;
            let l_ram = choose_l_ram(max_k, l_lo, l_hi)?;
            let l = binary_jolt::mtable::choose_l(n, ops, m_cycles).expect("choose_n admits the M table");
            let d_u = choose_d_u(fixture.untrusted_advice.len(), s_u)?;
            if (w_pan, w_term) != (panic_store as u64, !panic_store as u64) {
                return Err(Refusal { row: "S5", why: format!("p = {}: the final panic word is {w_pan:#x} and the termination word {w_term:#x}", panic_store as u8) });
            }
            Ok(json!({"n": n, "L": l_ram, "l": l, "lp": binary_jolt::mtable::NO_TABLE, "d_u": d_u}))
        })();
        match params {
            Ok(p) => {
                let mut j2_out = j2.device.outputs.clone();
                j2_out.resize(s_out.max(j2_out.len()), 0);
                jolt_mode["verdict"] = json!("proves");
                jolt_mode["params"] = p;
                jolt_mode["streamed"] = json!(true);
                jolt_mode["p"] = json!(panic_store);
                jolt_mode["outputs_sha256"] = json!(sha(&outputs));
                jolt_mode["outputs_match_j2"] = json!(outputs == j2_out && panic_store == j2.device.panic);
            }
            Err(e) => {
                jolt_mode["verdict"] = json!("refused");
                jolt_mode["row"] = json!(e.row);
                jolt_mode["why"] = json!(e.why);
            }
        }
    } else if jolt_mode["verdict"] == "halts" {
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
        match run_with(&setup, table, |p| regions(&layout, text, l_hi, p), &fixture) {
            Ok(h) => {
                let s_out = (layout.output_end - layout.output_start) as usize;
                let mut j2_out = j2.device.outputs.clone();
                j2_out.resize(s_out.max(j2_out.len()), 0);
                jolt_mode["verdict"] = json!("proves");
                jolt_mode["params"] = json!({"n": h.n, "L": h.l_ram, "l": h.l, "lp": h.lp, "d_u": h.d_u});
                jolt_mode["p"] = json!(h.panic);
                jolt_mode["outputs_sha256"] = json!(sha(&h.outputs));
                jolt_mode["outputs_match_j2"] = json!(h.outputs == j2_out && h.panic == j2.device.panic);
                jolt_mode["honest_secs"] = json!(t3.elapsed().as_secs_f64());
                if o.tracer_chunk > 0 {
                    // The tracer path runs the fixture as given (the tracer makes its own advice writes), not J2's
                    // final tape.
                    let fixture_b = fixture_dir.map(|d| Fixture::read(d).expect("read above")).unwrap_or_default();
                    let regions_b = regions(&layout, text, l_hi, h.panic);
                    jolt_mode["tracer"] = tracer_oracle(&setup, &elf, &program.config, table, &regions_b, &fixture_b, &h, o.tracer_chunk);
                }
            }
            Err(e) => {
                jolt_mode["verdict"] = json!("refused");
                jolt_mode["row"] = json!(e.row);
                jolt_mode["why"] = json!(e.why);
            }
        }
    }
    doc["kind1"] = jolt_mode;
    doc["secs"] = json!(t0.elapsed().as_secs_f64());
    doc
}

/// The tracer path's oracle on one entry: its run (`tracer_orchestrate::run` with chunks of about `chunk` kind-1 cycles)
/// against the executor's stored run `h`: every staged cycle to the halt, the stall and the facts.
#[allow(clippy::too_many_arguments)]
fn tracer_oracle(setup: &Setup, elf: &[u8], config: &MemConfig, table: &dyn FetchTable, regions: &IntervalRegions, fixture: &Fixture, h: &HonestJ, chunk: u64) -> Value {
    let t = Instant::now();
    let opts = TracerOptions { chunk_cycles: chunk, in_flight: 4, strict: true };
    let b = match tracer_orchestrate::run(setup, elf, config, table, regions, fixture, opts) {
        Ok(b) => b,
        Err(e) => return json!({"verdict": "refused", "row": e.row, "why": e.why, "secs": t.elapsed().as_secs_f64()}),
    };
    let halt = h.run.halt_cycle;
    let mut cycles = 0usize;
    let mut first_diff = None;
    for c in b.chunks.iter().flat_map(|ch| &ch.cycles) {
        if cycles > halt || h.run.cycles.get(cycles) != Some(c) {
            first_diff.get_or_insert(cycles);
        }
        cycles += 1;
    }
    if cycles != halt + 1 {
        first_diff.get_or_insert(cycles.min(halt + 1));
    }
    let stall_same = b.stall == h.run.cycles.get(halt + 1).copied();
    let f = &b.facts;
    let facts_same = (f.n, f.l_ram, f.l, f.lp, f.d_u, f.panic, f.halt_cycle, f.steps) == (h.n, h.l_ram, h.l, h.lp, h.d_u, h.panic, halt, h.run.steps)
        && f.outputs == h.outputs;
    let same = first_diff.is_none() && stall_same && facts_same;
    json!({"verdict": if same { "same" } else { "differs" }, "cycles": cycles, "first_diff": first_diff, "stall_same": stall_same,
           "facts_same": facts_same, "chunks": b.chunks.len(), "chunk_cycles": chunk, "secs": t.elapsed().as_secs_f64()})
}

fn j2_report(j2: &Machine, end: Option<&Fault>) -> Value {
    let mut r = json!({
        "verdict": match end { None if j2.stalled => "halts", None => "runs", Some(Fault::Steps { .. }) => "steps", Some(_) => "faults" },
        "steps": j2.steps, "pc": format!("{:#x}", j2.pc), "panic": j2.device.panic,
        "outputs_sha256": sha(&j2.device.outputs), "outputs_len": j2.device.outputs.len(),
        "n8_calls": j2.unprovable.n8_calls, "n9_calls": j2.unprovable.n9_calls,
    });
    if let Some(f) = end {
        r["fault"] = json!(f.class());
        r["fault_pc"] = json!(fault_pc(f).map(|pc| format!("{pc:#x}")));
        r["fault_detail"] = json!(format!("{f:?}"));
    }
    r
}

/// The report of an entry kind 1 refuses before running: J2 alone.
fn finish_j2_only(mut doc: Value, j2: &mut Machine, t0: Instant) -> Value {
    let mut pure = Pure::default();
    let end = j2.run(&mut pure, 1 << 36, None).err();
    doc["j2"] = j2_report(j2, end.as_ref());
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
            json!({"schema": "j4h-corpus/v1", "name": name, "crash": msg})
        });
        writeln!(f, "{doc}").unwrap();
        f.flush().unwrap();
        eprintln!("{name}: j2 {} / kind1 {} ({:.1}s)", doc["j2"]["verdict"], doc["kind1"]["verdict"], doc["secs"].as_f64().unwrap_or(0.0));
    }
}

// ---- The driver on small ELFs ----

const MEM_CONF: &str = r#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
    "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 32768}}"#;

/// A minimal ELF64 RISC-V executable: one `.text` section at `RAM_START`, entry there.
fn elf(text: &[u8]) -> Vec<u8> {
    let shstrtab = b"\0.text\0.shstrtab\0".to_vec();
    let mut out = vec![0u8; 64];
    let place = |data: &[u8], out: &mut Vec<u8>| {
        let at = out.len().next_multiple_of(8);
        out.resize(at, 0);
        out.extend(data);
        at as u64
    };
    let (t, sh) = (place(text, &mut out), place(&shstrtab, &mut out));
    let shoff = out.len().next_multiple_of(8) as u64;
    out.resize(shoff as usize, 0);
    type Header = (u32, u32, u64, u64, u64, u64);
    let headers: [Header; 3] = [(0, 0, 0, 0, 0, 0), (1, 1, 6, RAM_START, t, text.len() as u64), (7, 3, 0, 0, sh, shstrtab.len() as u64)];
    for (name, ty, flags, addr, offset, size) in headers {
        out.extend(name.to_le_bytes());
        out.extend(ty.to_le_bytes());
        out.extend(flags.to_le_bytes());
        out.extend(addr.to_le_bytes());
        out.extend(offset.to_le_bytes());
        out.extend(size.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(8u64.to_le_bytes());
        out.extend(0u64.to_le_bytes());
    }
    let mut h = b"\x7fELF\x02\x01\x01".to_vec();
    h.resize(16, 0);
    h.extend(2u16.to_le_bytes());
    h.extend(0xf3u16.to_le_bytes());
    h.extend(1u32.to_le_bytes());
    h.extend(RAM_START.to_le_bytes());
    h.extend(0u64.to_le_bytes());
    h.extend(shoff.to_le_bytes());
    h.extend(0u32.to_le_bytes());
    for v in [64u16, 56, 0, 64, 3, 2] {
        h.extend(v.to_le_bytes());
    }
    out[..64].copy_from_slice(&h);
    out
}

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
    let mut c = binary_jolt::jolt_eei::layout::MemConfig::from_program_json(MEM_CONF.as_bytes(), 4 * words as u64).unwrap();
    c.program_size = 4 * words as u64;
    let l = binary_jolt::jolt_eei::layout::Layout::new(&c).unwrap();
    (l.output_start, l.termination)
}

/// A body, then the SDK's exit: x9 = output_start; sd x7, 0(x9); x11 = 1; sd x11, (termination - output_start)(x9);
/// j . (the I/O block depends on the memory configuration only, not on the program size).
fn sdk_program(body: &[u32]) -> Vec<u32> {
    use binary_jolt::jolt_mode::testkit::honest::gen::*;
    let (out, term) = io_of(0);
    let mut w = body.to_vec();
    w.extend(load_u32(9, out as u32));
    w.extend([s(3, 9, 7, 0), i(0x13, 0, 11, 0, 1), s(3, 9, 11, (term - out) as i32), HALT]);
    w
}

#[test]
fn small_elfs_get_the_verdicts_of_j2() {
    use binary_jolt::jolt_mode::testkit::honest::gen::*;
    let o = Opts { n_min: 8, n_max: 22, max_log2: 22, kit: false, tracer_chunk: 0 };
    // Proves: arithmetic, a FENCE (J4g's template) and the SDK's exit.
    let body = [i(0x13, 0, 7, 0, 40), i(0x13, 0, 8, 0, 2), r(0x33, 0, 1, 7, 7, 8), 0x0ff0_000f, i(0x13, 0, 7, 7, 1)];
    let d = drive("ok", &guest("ok", &sdk_program(&body)), None, &o);
    assert_eq!(d["j2"]["verdict"], "halts", "{d:#}");
    assert_eq!(d["kind1"]["verdict"], "proves", "{d:#}");
    assert_eq!(d["differential"]["agree"], true, "{d:#}");
    assert_eq!(d["kind1"]["outputs_match_j2"], true, "{d:#}");
    // n is the least admitted for the halt and the M cycles (one MUL: the M table's 2^ℓ <= T/2).
    let v = &d["kind1"];
    let n = binary_jolt::jolt_mode::honest::choose_n(v["halt_cycle"].as_u64().unwrap(), v["m_cycles"].as_u64().unwrap() as usize, d["table"]["ops"].as_u64().unwrap() as u16, 8, 22).unwrap();
    assert_eq!(v["params"]["n"], n);
    assert!(n <= 9 && v["m_cycles"] == 1, "{d:#}");
    assert_eq!(d["kind1"]["p"], false);
    // Unsatisfiable where J2 faults: a misaligned load (LD from output_start + 4).
    let mut body = load_u32(9, io_of(0).0 as u32);
    body.push(i(0x03, 3, 10, 9, 4));
    let d = drive("misaligned", &guest("misaligned", &sdk_program(&body)), None, &o);
    assert_eq!(d["j2"]["verdict"], "faults", "{d:#}");
    assert_eq!(d["kind1"]["verdict"], "unsat", "{d:#}");
    assert_eq!(d["kind1"]["pc"], d["j2"]["fault_pc"], "{d:#}");
    assert_eq!(d["differential"]["agree"], true, "{d:#}");
    // No termination store: J2 halts, kind 1 refuses (J6.4's E: termination = 1 - p).
    let mut w = sdk_program(&[i(0x13, 0, 7, 0, 5)]);
    let k = w.len() - 2;
    w[k] = i(0x13, 0, 0, 0, 0);
    let d = drive("no-exit", &guest("no-exit", &w), None, &o);
    assert_eq!((d["j2"]["verdict"].as_str(), d["kind1"]["verdict"].as_str(), d["kind1"]["row"].as_str()), (Some("halts"), Some("refused"), Some("S5")), "{d:#}");
    // An ELF Jolt refuses (a text ending inside a 4-byte instruction): refused by both.
    let dir = guest("refused", &[]);
    std::fs::write(dir.join("program.elf"), elf(&[0x13, 0, 0, 0, 0x13, 0])).unwrap();
    let d = drive("refused", &dir, None, &o);
    assert_eq!((d["j2"]["verdict"].as_str(), d["kind1"]["verdict"].as_str()), (Some("refused"), Some("refused")), "{d:#}");
}
