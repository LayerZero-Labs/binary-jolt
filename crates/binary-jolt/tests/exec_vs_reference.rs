//! The Rust binary-jolt executor and ROM against vectors dumped from the reviewed Python reference
//! (`tools/gen_vectors.py`), and the witness rows on real traces.
//!
//! RV64IMAC (IALIGN = 16): the executor runs the halfword table (fetch index = pc on every cycle). The
//! reference covers RV64I rows (4-aligned 32-bit parcels, zero parcels, odd rows; plan Q4): a
//! program that reaches a parcel the reference does not compile stops there (`outside`), and only
//! its records before that cycle are compared (the Rust executor continues).

use jolt_algebra::F128;
use binary_jolt::circuit::Circuit;
use binary_jolt::exec::{self, inputs::TraceInputs, load_route, shift_route, store_route, Config, ExecError, Init, Trace};
use binary_jolt::rom::atomic::AInst;
use binary_jolt::rom::{self, Rom, WField, W_FIELDS};
use binary_jolt::witness::{self, InputSource, Planes};
use serde_json::Value;
use std::sync::OnceLock;

fn vectors() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/vectors.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("run tools/gen_vectors.py first")).unwrap()
    })
}

fn circuit() -> &'static Circuit {
    static C: OnceLock<Circuit> = OnceLock::new();
    C.get_or_init(|| Circuit::load(&artifact_dir()))
}

fn artifact_dir() -> String {
    std::env::var("BINARY_JOLT_CPU_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/protocol/cpu/ram20").into())
}

/// z index of every bit of a named segment (inputs and DAG-defined columns alike).
fn segment_z(name: &str) -> Vec<usize> {
    let read = |f: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(format!("{}/{f}", artifact_dir())).unwrap()).unwrap()
    };
    let (m, lay) = (read("matrices.json"), read("layout.json"));
    let mut out = Vec::new();
    for w in m["wires"].as_array().unwrap() {
        if w["segment"] == name {
            let bit = u(&w["bit"]) as usize;
            out.resize(out.len().max(bit + 1), usize::MAX);
            out[bit] = u(&lay["column_to_z"][u(&w["id"]).to_string()]) as usize;
        }
    }
    assert!(!out.is_empty() && !out.contains(&usize::MAX), "segment {name}");
    out
}

fn u(v: &Value) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("not a u64: {v}"))
}

fn hex_words(s: &str, n: usize) -> Vec<u64> {
    let mut out = vec![0u64; n];
    for (k, ch) in s.bytes().rev().enumerate() {
        let d = (ch as char).to_digit(16).unwrap() as u64;
        out[k / 16] |= d << (4 * (k % 16));
    }
    out
}

/// Mismatch list plus counts of the documented reference deviations.
#[derive(Default)]
struct Mismatches(Vec<String>, Deviations);

/// Side values where `datapath_rv64imac.micro_step` records something other than the committed witness:
/// `offset` on active BEQ/BNE rows is the scalar rv1 + rv2 rather than the circuit's adder sum.
/// (BitZ also had a stale `fetch` on inactive cycles; the RV64IMAC reference records fetch = pc.)
#[derive(Default, Debug)]
struct Deviations {
    eq_offset: usize,
}

impl Mismatches {
    fn eq(&mut self, ctx: &dyn Fn() -> String, field: &str, got: u64, want: u64) {
        if got != want {
            self.0.push(format!("{}: {field}: rust {got:#x} reference {want:#x}", ctx()));
        }
    }
    fn assert_empty(&self) {
        assert!(self.0.is_empty(), "{} mismatches, first:\n{}", self.0.len(), self.0[..self.0.len().min(40)].join("\n"));
    }
}

fn init_of(p: &Value) -> Init {
    let memory = p["memory"].as_array().unwrap().iter().map(|e| (u(&e[0]), u(&e[1]))).collect();
    let mut init = Init::with_memory(memory);
    if let Some(regs) = p["registers"].as_array() {
        for (k, r) in regs.iter().enumerate() {
            init.registers[k] = u(r);
        }
    }
    init
}

fn words_of(p: &Value) -> Vec<u32> {
    p["words"].as_array().unwrap().iter().map(|w| u(w) as u32).collect()
}

fn run_program(p: &Value) -> (Rom, Result<Trace, ExecError>) {
    let rom = Rom::rv64imc(&words_of(p)).expect("an image of at most 2^14 words");
    let cfg = Config { log_ram_words: u(&p["log_ram_words"]) as u32, ..Config::default() };
    let cycles = u(&p["cycles"]) as usize;
    let t = exec::run_with(&rom, cycles, &init_of(p), cfg);
    (rom, t)
}

fn compare_records(m: &mut Mismatches, name: &str, rom: &Rom, trace: &[exec::Cycle], records: &[Value]) {
    assert_eq!(trace.len(), records.len(), "{name}: record count");
    for (j, (c, r)) in trace.iter().zip(records).enumerate() {
        let ctx = || format!("{name} cycle {j}");
        let st = &r["state"];
        m.eq(&ctx, "state.pc", c.pc as u64, u(&st["pc"]));
        m.eq(&ctx, "state.halt", c.halt() as u64, u(&st["halt"]));
        m.eq(&ctx, "state.cause", c.cause() as u64, u(&st["cause"]));
        let nx = &r["next"];
        m.eq(&ctx, "next.pc", c.next_pc as u64, u(&nx["pc"]));
        m.eq(&ctx, "next.halt", c.next_halt() as u64, u(&nx["halt"]));
        m.eq(&ctx, "next.cause", c.next_cause() as u64, u(&nx["cause"]));
        assert_eq!(c.fetch, c.pc, "{name} cycle {j}: fetch is pc[0:16] on every cycle");
        assert_eq!(c.active(), !c.halt(), "{name} cycle {j}: active = 1 + halt");
        m.eq(&ctx, "fetch", c.fetch as u64, u(&r["fetch"]));
        m.eq(&ctx, "ramrv", c.ramrv, u(&r["ramrv"]));
        m.eq(&ctx, "inc_reg", c.inc_reg, u(&r["inc_reg"]));
        let row = rom.row(c.fetch as usize);
        let fields = r["rom"].as_object().unwrap();
        // The reference rows carry the T72 fields (every W field but the M extension's `mop`) with nphase and
        // tmis, which the RV64IMAC protocol does not read and which are 0 on every row; halted cycles also carry
        // `mop`, 0 on these RV64I traces.
        let roster = fields.len() - fields.contains_key("mop") as usize;
        assert_eq!(roster, W_FIELDS.len() - 1 + 2, "{name}: ROM field roster");
        assert_eq!(row.mop, 0, "{name}: RV64I trace");
        for (k, v) in fields {
            if k == "nphase" || k == "tmis" {
                m.eq(&ctx, &format!("rom.{k}"), 0, u(v));
            } else {
                let f = WField::by_name(k).unwrap_or_else(|| panic!("unknown ROM field {k}"));
                m.eq(&ctx, &format!("rom.{k}"), row.get(f), u(v));
            }
        }
        let p = &r["ports"];
        assert_eq!(p.as_object().unwrap().len(), 9, "{name}: binary-jolt port roster");
        m.eq(&ctx, "rv1", c.rv1, u(&p["rv1"]));
        m.eq(&ctx, "rv2", c.rv2, u(&p["rv2"]));
        m.eq(&ctx, "wv", c.wv, u(&p["wv"]));
        m.eq(&ctx, "ra1", c.ra1 as u64, u(&p["ra1"]));
        m.eq(&ctx, "ra2", c.ra2 as u64, u(&p["ra2"]));
        m.eq(&ctx, "wa", c.wa as u64, u(&p["wa"]));
        m.eq(&ctx, "ramaddr", c.ramaddr as u64, u(&p["ramaddr"]));
        m.eq(&ctx, "rx", c.rx, u(&p["rx"]));
        m.eq(&ctx, "ly", c.ly, u(&p["ly"]));
        let s = &r["side"];
        m.eq(&ctx, "memory_access", c.memory_access() as u64, u(&s["memory_access"]));
        if c.active() && row.has(rom::flag::BR_EQ) {
            // Checked against the committed c0.offset column in the z comparison instead.
            if c.offset as u64 != u(&s["offset"]) {
                m.1.eq_offset += 1;
            }
        } else {
            m.eq(&ctx, "offset", c.offset as u64, u(&s["offset"]));
        }
        m.eq(&ctx, "inc_ram", c.inc_ram, u(&s["inc_ram"]));
        m.eq(&ctx, "normal", c.normal() as u64, u(&s["normal"]));
        let (qk, qs, ql) = row.selectors();
        m.eq(&ctx, "q_kind", qk as u64, u(&s["q_kind"]));
        m.eq(&ctx, "q_st", qs as u64, u(&s["q_st"]));
        m.eq(&ctx, "q_ld", ql as u64, u(&s["q_ld"]));
    }
}

#[test]
fn rom_rows_match_reference() {
    let v = vectors();
    let schema: Vec<(String, u64)> =
        v["w_fields"].as_array().unwrap().iter().map(|e| (e[0].as_str().unwrap().to_string(), u(&e[1]))).collect();
    assert_eq!(schema.len(), W_FIELDS.len());
    for ((_, n, w), (sn, sw)) in W_FIELDS.iter().zip(&schema) {
        assert_eq!((*n, *w as u64), (sn.as_str(), *sw), "rom-schema.json order");
    }
    let mut m = Mismatches::default();
    let rows = v["rom_rows"].as_array().unwrap();
    // Halfword tables holding every corpus word at its pc (one table per word sharing a pc).
    let mut images: Vec<Vec<u32>> = Vec::new();
    let mut slot = Vec::with_capacity(rows.len());
    for e in rows {
        let (raw, k) = (u(&e["raw"]) as u32, u(&e["pc"]) as usize / 4);
        let i = images.iter().position(|w| w[k] == 0).unwrap_or_else(|| {
            images.push(vec![0; rom::ROM_WORDS]);
            images.len() - 1
        });
        images[i][k] = raw;
        slot.push(i);
    }
    let tables: Vec<Rom> = images.iter().map(|w| Rom::rv64imc(w).expect("corpus image")).collect();
    let (mut rust_defined_words, mut a_words) = (0, 0);
    for (i, e) in rows.iter().enumerate() {
        let raw = u(&e["raw"]) as u32;
        let pc = u(&e["pc"]) as u32;
        let ctx = || format!("raw {raw:#010x} pc {pc:#x}");
        // The reference is the RV64IMAC row of a 4-aligned word (`datapath_rv64imac.word_row`): T72's row
        // with tmis = 0, or the illegal row with pc4 = pc + 2 for a zero low parcel. It must be the
        // A mode 0 halfword table's row at pc (A words included: the illegal row), except for M words,
        // whose rows the Rust compiler defines (Q4; T72 compiles them as illegal words, like the
        // base word row). A words under A mode 1 are Rust-defined too (sequences; the M0/M2 tests).
        assert_eq!(pc & 3, 0, "{}: the corpus holds 4-aligned words", ctx());
        let base_ref = rom::compile_base(raw, pc);
        let rust_defined = rom::MOp::decode(raw).is_some();
        if AInst::decode(raw).is_some() {
            a_words += 1;
        }
        let row = if rust_defined {
            rust_defined_words += 1;
            rom::RomRow { flags: base_ref.flags & !rom::flag::TMIS, ..base_ref }
        } else {
            let hw = *tables[slot[i]].row(pc as usize);
            if raw & 0xffff != 0 {
                // A non-M 32-bit word: its BitZ word row with tmis cleared (P2, P3).
                assert_eq!(rom::compile(raw, pc), base_ref, "{}", ctx());
                assert_eq!(hw, rom::RomRow { flags: base_ref.flags & !rom::flag::TMIS, ..base_ref }, "{}", ctx());
            }
            hw
        };
        let op = if raw & 0xffff == 0 { None } else { rom::decode(raw).op.map(|o| o.name()) };
        if op != e["op"].as_str() {
            m.0.push(format!("{}: op rust {op:?} reference {}", ctx(), e["op"]));
        }
        for (k, val) in e["fields"].as_object().unwrap() {
            let got = if k == "nphase" || k == "tmis" { 0 } else { row.get(WField::by_name(k).unwrap()) };
            m.eq(&ctx, k, got, u(val));
        }
        let q = &e["router"];
        assert_eq!(q.as_object().unwrap().len(), 3);
        m.eq(&ctx, "q_kind", row.q_kind as u64, u(&q["q_kind"]));
        m.eq(&ctx, "q_st", row.q_st as u64, u(&q["q_st"]));
        m.eq(&ctx, "q_ld", row.q_ld as u64, u(&q["q_ld"]));
        let want = hex_words(e["wbits"].as_str().unwrap(), 4);
        let got = row.w_bits();
        for k in 0..4 {
            m.eq(&ctx, &format!("wbits[{k}]"), got[k], want[k]);
        }
    }
    m.assert_empty();
    // Every operation is exercised by the corpus.
    let seen: std::collections::HashSet<&str> = rows.iter().filter_map(|e| e["op"].as_str()).collect();
    for op in rom::Op::ALL {
        assert!(seen.contains(op.name()), "corpus misses {}", op.name());
    }
    println!(
        "{} ROM rows checked ({} M words checked as base rows, the rest against the A mode 0 halfword table, {} A words among them)",
        rows.len(),
        rust_defined_words,
        a_words
    );
}

/// Literal per-bit transcriptions of the reference Router tensors (datapath.load_sources,
/// datapath.store_sources, onecycle_router.source) against the word-level routes.
#[test]
fn routers_match_tensor_definitions() {
    fn load_sources(h: usize, a: u32, o: u32) -> Option<u32> {
        let w = 8 * [1, 2, 4, 8, 1, 2, 4][h];
        let base = 8 * a;
        let u = if o < w {
            base + o
        } else if h < 3 {
            base + w - 1
        } else {
            return None;
        };
        (u < 64).then_some(u)
    }
    fn shift_source(o: u32, h: u32, s: u32) -> Option<u32> {
        if h >= 6 {
            return None;
        }
        let width = if h < 3 { 64 } else { 32 };
        let a = s % width;
        let out = if h < 3 { o } else { o.min(31) };
        match h % 3 {
            0 => (out >= a).then(|| out - a),
            1 => (out + a < width).then_some(out + a),
            _ => Some((out + a).min(width - 1)),
        }
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..64 {
        let (xm, xs, b) = (rnd(), rnd(), rnd());
        for a in 0..8u32 {
            for h in 0..7usize {
                let mut want = 0u64;
                for o in 0..64 {
                    if let Some(s) = load_sources(h, a, o) {
                        want ^= ((xm >> s) & 1) << o;
                    }
                }
                assert_eq!(load_route(xm, 1 << h, a), want, "load h={h} a={a}");
            }
            for h in 0..4usize {
                let (lo, w) = (8 * a, 8 * [1u32, 2, 4, 8][h]);
                let mut want = 0u64;
                for o in lo..(lo + w).min(64) {
                    want ^= (((xm >> o) ^ (xs >> (o - lo))) & 1) << o;
                }
                assert_eq!(store_route(xm, xs, 1 << h, a), want, "store h={h} a={a}");
            }
            assert_eq!(load_route(xm, 0x7f, a), (0..7).fold(0, |y, h| y ^ load_route(xm, 1 << h, a)));
            assert_eq!(store_route(xm, xs, 0xf, a), (0..4).fold(0, |y, h| y ^ store_route(xm, xs, 1 << h, a)));
        }
        for h in 0..8u32 {
            for s in [b & 63, 0, 31, 32, 33, 63] {
                let bb = (b & !63) | s;
                let mut want = 0u64;
                for o in 0..64 {
                    if let Some(i) = shift_source(o, h, s as u32) {
                        want ^= ((xm >> i) & 1) << o;
                    }
                }
                assert_eq!(shift_route(1 << h, bb, xm), want, "shift h={h} s={s}");
            }
        }
    }
}

#[test]
fn exec_matches_reference() {
    let v = vectors();
    let mut m = Mismatches::default();
    let (mut ok, mut unsat, mut outside, mut cycles) = (0, 0, 0, 0);
    for p in v["programs"].as_array().unwrap() {
        let name = p["name"].as_str().unwrap();
        let records = p["records"].as_array().unwrap();
        let (rom, result) = run_program(p);
        if !p["outside"].is_null() {
            // The reference stops at a parcel it does not compile (a compressed parcel or a 32-bit
            // parcel at pc = 2 mod 4, reached by a transfer to 2 mod 4): the cycles before it are
            // ordinary records, and the Rust executor runs on.
            let at = u(&p["outside"]["cycle"]) as usize;
            assert_eq!(records.len(), at, "{name}: records before the outside cycle");
            assert!(p.get("final").is_none(), "{name}: no final state");
            let t = exec::run_with(&rom, at, &init_of(p), Config::default()).unwrap();
            compare_records(&mut m, name, &rom, &t.cycles, records);
            let pc = t.machine.pc as u32;
            assert!(!t.machine.halt && pc & 3 == 2, "{name}: the reference stops at a running pc = 2 mod 4");
            assert!(rom.row(pc as usize).has(rom::flag::LIVE), "{name}: the halfword table has a live row there");
            if let Err(e) = result {
                assert!(matches!(e, ExecError::Unsatisfiable { cycle, .. } if cycle > at), "{name}: {e}");
            }
            outside += 1;
            cycles += at;
        } else if p["unsat"].is_null() {
            let t = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            compare_records(&mut m, name, &rom, &t.cycles, records);
            let ctx = || name.to_string();
            m.eq(&ctx, "public_output", t.public_output, u(&p["public_output"]));
            let f = &p["final"];
            m.eq(&ctx, "final.pc", t.machine.pc as u64, u(&f["pc"]));
            m.eq(&ctx, "final.halt", t.machine.halt as u64, u(&f["halt"]));
            m.eq(&ctx, "final.cause", t.machine.cause as u64, u(&f["cause"]));
            // The reference keeps T72's 64 physical cells; binary-jolt rows never address cells 32..63.
            for (k, r) in f["regs"].as_array().unwrap().iter().enumerate() {
                m.eq(&ctx, &format!("final.x{k}"), t.machine.regs.get(k).copied().unwrap_or(0), u(r));
            }
            let mem: Vec<(u64, u64)> = f["memory"].as_array().unwrap().iter().map(|e| (u(&e[0]), u(&e[1]))).collect();
            assert_eq!(t.machine.memory(), mem, "{name}: final memory");
            ok += 1;
            cycles += t.len();
        } else {
            let at = u(&p["unsat"]["cycle"]) as usize;
            match result {
                Err(ExecError::Unsatisfiable { cycle, reason }) => {
                    assert_eq!(cycle, at, "{name}: unsatisfiable cycle");
                    assert_eq!(reason.reference_message(), p["unsat"]["reason"].as_str().unwrap(), "{name}");
                }
                other => panic!("{name}: expected Unsatisfiable at {at}, got {:?}", other.map(|t| t.len())),
            }
            // The cycles before the unsatisfiable one are ordinary records.
            let t = exec::run_with(&rom, at, &init_of(p), Config::default()).unwrap();
            compare_records(&mut m, name, &rom, &t.cycles, records);
            unsat += 1;
            cycles += at;
        }
    }
    m.assert_empty();
    assert!(outside > 0 && ok > 40, "the vectors cover transfers to 2 mod 4 and complete runs");
    println!(
        "{ok} complete, {unsat} unsatisfiable and {outside} outside-the-reference programs, {cycles} cycles equal to the \
         reference (reference {}); documented side-value deviations: {:?}",
        v["reference_head"], m.1
    );
}

/// Check every F128 row on every cycle; returns the number of violated (row, cycle) pairs.
fn check_f128(c: &Circuit, p: &Planes) -> usize {
    let mut bad = 0;
    for w in 0..p.words {
        for row in &c.f128 {
            let ev = |entries: &Vec<(usize, u128)>| {
                let mut out = [0u128; 64];
                for &(y, k) in entries {
                    let mut bits = p.word(y, w);
                    while bits != 0 {
                        out[bits.trailing_zeros() as usize] ^= k;
                        bits &= bits - 1;
                    }
                }
                out
            };
            let (a, b, cc) = (ev(&row[0]), ev(&row[1]), ev(&row[2]));
            for i in 0..64 {
                if F128::from_raw(a[i]) * F128::from_raw(b[i]) != F128::from_raw(cc[i]) {
                    bad += 1;
                }
            }
        }
    }
    bad
}

#[test]
fn witness_from_real_traces_matches_reference_z() {
    let v = vectors();
    let c = circuit();
    let names: Vec<&str> = v["input_segments"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    assert_eq!(c.inputs.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), names, "input segment roster");
    let zwords = (1usize << c.z_bits) / 64;
    let (offset_z, gate_z) = (segment_z("c0.offset"), segment_z("c0.memory_access"));
    assert_eq!((offset_z.len(), gate_z.len()), (3, 1));
    let mut m = Mismatches::default();
    let (mut programs, mut cycles) = (0, 0);
    for p in v["programs"].as_array().unwrap() {
        if !p["unsat"].is_null() || !p["outside"].is_null() {
            continue;
        }
        let name = p["name"].as_str().unwrap();
        let records = p["records"].as_array().unwrap();
        let (rom, t) = run_program(p);
        let t = t.unwrap();
        assert_eq!(t.len() % 64, 0);
        let src = TraceInputs::new(c, &t, &rom);
        // Segment values per cycle exactly as datapath_rv64imac.instance_inputs.
        let mut vals = vec![[0u64; 64]; c.inputs.len()];
        for chunk in 0..t.len() / 64 {
            src.chunk(chunk, &mut vals);
            for i in 0..64 {
                let j = 64 * chunk + i;
                let ctx = || format!("{name} cycle {j}");
                for (seg, val) in c.inputs.iter().zip(&vals) {
                    m.eq(&ctx, &seg.name, val[i], u(&records[j]["inputs"][&seg.name]));
                }
            }
        }
        let planes = witness::generate(c, t.len(), &src);
        for (j, r) in records.iter().enumerate() {
            let z = hex_words(r["z"].as_str().unwrap(), zwords);
            let (w, i) = (j / 64, j % 64);
            for y in 0..(1usize << c.z_bits) {
                let got = (planes.word(y, w) >> i) & 1;
                let want = (z[y / 64] >> (y % 64)) & 1;
                if got != want {
                    m.0.push(format!("{name} cycle {j}: z[{y}] rust {got} reference {want}"));
                }
            }
        }
        // Router side values equal the committed direct columns they stand for.
        let bit = |y: usize, j: usize| (planes.word(y, j / 64) >> (j % 64)) & 1;
        for (j, cy) in t.cycles.iter().enumerate() {
            let ctx = || format!("{name} cycle {j}");
            let col = offset_z.iter().enumerate().fold(0, |a, (k, &y)| a | bit(y, j) << k);
            m.eq(&ctx, "offset vs c0.offset", cy.offset as u64, col);
            m.eq(&ctx, "memory_access vs c0.memory_access", cy.memory_access() as u64, bit(gate_z[0], j));
        }
        assert_eq!(witness::check_f2(c, &planes), 0, "{name}: F2 rows");
        assert_eq!(check_f128(c, &planes), 0, "{name}: F128 rows");
        programs += 1;
        cycles += t.len();
    }
    m.assert_empty();
    println!("{programs} traces, {cycles} cycles: inputs and z equal the reference, F2/F128 rows hold");
}

#[test]
fn eei_initial_state() {
    let public: [u8; 128] = std::array::from_fn(|i| (i + 1) as u8);
    let private: [u8; 128] = std::array::from_fn(|i| (200 + i) as u8);
    let init = Init::eei(&public, &private, &[(0, 7), (8, 9)]).unwrap();
    assert_eq!(init.registers[2], 8192);
    assert_eq!(init.registers[10], 4096);
    assert_eq!(init.memory[0], (0, 7));
    assert_eq!(init.memory[2], (512, u64::from_le_bytes(public[..8].try_into().unwrap())));
    assert_eq!(init.memory.last().unwrap().0, 543);
    assert!(Init::eei(&public, &private, &[(4096, 1)]).is_err());
    assert!(Init::eei(&public, &private, &[(8, 1), (0, 1)]).is_err());
    assert!(Init::eei(&public, &private, &[(4, 1)]).is_err());
}
