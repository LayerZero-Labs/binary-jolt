//! J4x, I1 (plan §3.6 items 2, 4, 10): the honest run from Π, the key and J4b1's table (`honest::run`), the CPU witness
//! of a run (`CpuWitness::from_run`) and the register Twist's columns of its trace (TraceJ's `ports` and `inc_reg`,
//! J8.4), on small ELFs built here (one `.text` section at RAM_START, the SDK's exit).

use binary_jolt::subprotocols::bitz::Profile;
use binary_jolt::zkvm::jolt_eei::layout::ADVICE_WRITE_CALL_ID;
use binary_jolt::zkvm::jolt_eei::reference::minimal_elf as elf;
use binary_jolt::zkvm::jolt_eei::{Fixture, Program};
use binary_jolt::subprotocols::mtable;
use binary_jolt::zkvm::prover::circuit::CircuitsJ;
use binary_jolt::zkvm::prover::honest::{choose_l_ram, choose_n, run, run_stats, RunOptions};
use binary_jolt::zkvm::prover::params::{Backend, ElfBytes, ProgramKey, ProgramMode, ProgramRecord};
use binary_jolt::zkvm::prover::table::TableJ;
use binary_jolt::zkvm::prover::testkit::honest::gen::*;
use binary_jolt::zkvm::prover::trace::{check_f128, CpuWitness, TraceJ};
use binary_jolt::zkvm::witness::check_f2;

const MEM_CONF: &[u8] = br#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
    "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 32768}}"#;

/// `body`, then the SDK's exit: x9 = output_start; sd x7, 0(x9); x11 = 1; sd x11, (termination - output_start)(x9);
/// j . (the I/O block depends on the memory configuration only).
fn sdk_elf(body: &[u32]) -> (Vec<u8>, Program) {
    let probe = Program::new(&elf(&[0x13, 0, 0, 0]), MEM_CONF).unwrap();
    let (out, term) = (probe.layout.output_start, probe.layout.termination);
    let mut w = body.to_vec();
    w.extend(load_u32(9, out as u32));
    w.extend([s(3, 9, 7, 0), i(0x13, 0, 11, 0, 1), s(3, 9, 11, (term - out) as i32), HALT]);
    let bytes = elf(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let p = Program::new(&bytes, MEM_CONF).unwrap();
    assert_eq!((p.layout.output_start, p.layout.termination), (out, term), "the I/O block does not move with the text");
    (bytes, p)
}

/// Π (full mode, n_max = 22), J4b1's table with C's providers, and the key (J4.2) of an ELF.
fn keyed(elf: Vec<u8>, p: &Program) -> (ProgramRecord, ProgramKey, TableJ) {
    let record = ProgramRecord {
        image: p.image.clone(),
        // J9.2's admission source: key generation always sets it (keygen::program_record).
        elf: Some(ElfBytes::new(elf.clone())),
        config: p.config,
        layout: p.layout,
        mode: ProgramMode::Full,
        n_max: 22,
    };
    let mut templates = providers();
    templates.push(&binary_jolt::zkvm::prover::templates::atomic::Atomics);
    templates.push(&binary_jolt::zkvm::prover::templates::traps::Traps);
    let table = TableJ::build_elf(&elf, &record, &templates).expect("the table");
    let key = ProgramKey {
        mode: ProgramMode::Full,
        image_digest: None,
        program_commitment: None,
        text_start: p.image.text_start,
        text_end: p.image.text_end,
        entry: p.image.entry,
        config: p.config,
        n_max: 22,
        w_f: table.w_f,
        j_g: table.j_g,
        r_pool: table.r_pool,
        n_p: 0,
        ops: table.ops,
    };
    (record, key, table)
}

fn opts() -> RunOptions {
    RunOptions { bitz: Profile::SHIPPED, backend: Backend::Akita }
}

fn none() -> Fixture {
    Fixture { input: vec![], trusted_advice: vec![], untrusted_advice: vec![], advice_tape: None }
}

/// 40 · 2 + 1 = 81 in x7 (one MUL: an M table), then the exit stores it as the first output doubleword.
fn mul_body() -> Vec<u32> {
    vec![i(0x13, 0, 7, 0, 40), i(0x13, 0, 8, 0, 2), r(0x33, 0, 1, 7, 7, 8), i(0x13, 0, 7, 7, 1)]
}

#[test]
fn run_takes_pi_the_key_and_the_table() {
    let (bytes, p) = sdk_elf(&mul_body());
    let (record, key, table) = keyed(bytes, &p);
    let r = run(&record, &key, &table, &none(), opts()).expect("an honest run");
    let h = &r.honest;
    // The outcome: x7 = 81 at output_start, p = 0.
    assert_eq!(u64::from_le_bytes(h.outputs[..8].try_into().unwrap()), 81);
    assert!(h.outputs[8..].iter().all(|&b| b == 0));
    assert!(!h.panic);
    assert_eq!(h.d_u, None);
    // Padded to T = 2^n with the least admitted n (S1: N_MIN and the M table), L (S2), ℓ; ℓ′ none.
    assert_eq!(h.run.cycles.len(), 1 << h.n);
    assert_eq!(r.cycles, h.run.halt_cycle as u64);
    let (m, k) = run_stats(&h.run);
    assert_eq!(m, 1, "one M cycle");
    assert_eq!(h.n, choose_n(r.cycles, m, table.ops, binary_jolt::pcs::N_MIN, 22).unwrap());
    let (l_lo, l_hi) = binary_jolt::zkvm::prover::ram::window::Window::bounds(&p.layout, (p.image.text_start, p.image.text_end)).unwrap();
    assert_eq!(h.l_ram, choose_l_ram(k, l_lo, l_hi).unwrap());
    assert_eq!(h.l, mtable::choose_l(h.n, table.ops, m).unwrap());
    assert_eq!((h.lp, h.l_g), (mtable::NO_TABLE, mtable::L_G_MIN));
    // The proof parameters: the run's, the options' profile and backend, A mode 1; the key admits them.
    assert_eq!((r.params.n, r.params.l_ram, r.params.l, r.params.lp, r.params.l_g, r.params.a_mode), (h.n, h.l_ram, h.l, h.lp, h.l_g, 1));
    assert_eq!((r.params.bitz, r.params.backend), (Profile::SHIPPED, Backend::Akita));
    let statement = binary_jolt::zkvm::statement::JoltStatement { inputs: vec![], outputs: h.outputs.clone(), panic: h.panic, trusted_advice: None, d_u: None };
    key.check_proof(&r.params, &statement).expect("the key admits the run's parameters");
}

#[test]
fn run_refuses_a_key_of_another_program() {
    let (bytes, p) = sdk_elf(&mul_body());
    let (record, key, table) = keyed(bytes, &p);
    // One changed field per case: Π's copy (the record's), then the table builder's outputs (review j4x-n1).
    let cases: [(&str, fn(&mut ProgramKey)); 10] = [
        ("entry", |k| k.entry += 4),
        ("text_start", |k| k.text_start += 4),
        ("text_end", |k| k.text_end -= 4),
        ("config", |k| k.config.max_output_size += 8),
        ("n_max", |k| k.n_max = 21),
        ("mode", |k| k.mode = ProgramMode::Committed),
        ("w_f", |k| k.w_f += 1),
        ("j_g", |k| k.j_g += 1),
        ("r_pool", |k| k.r_pool += 1),
        ("ops", |k| k.ops ^= 1),
    ];
    for (field, change) in cases {
        let mut k = key.clone();
        change(&mut k);
        assert_ne!(k, key, "{field}: the case changes the key");
        let e = run(&record, &k, &table, &none(), opts()).unwrap_err();
        assert_eq!(e.row, "J4.2", "{field}: {}", e.why);
    }
    run(&record, &key, &table, &none(), opts()).expect("the key itself runs");
}

#[test]
fn a_run_without_the_exit_is_refused_s5() {
    // No termination store: J6.4's E fails (termination word 0).
    let (bytes, p) = sdk_elf(&mul_body());
    let mut text = p.image.loaded[0].1.clone();
    let k = text.len() - 8;
    text[k..k + 4].copy_from_slice(&i(0x13, 0, 0, 0, 0).to_le_bytes());
    let bytes2 = {
        let at = bytes.windows(text.len()).position(|w| w == p.image.loaded[0].1.as_slice()).unwrap();
        let mut b = bytes;
        b[at..at + text.len()].copy_from_slice(&text);
        b
    };
    let p2 = Program::new(&bytes2, MEM_CONF).unwrap();
    let (record, key, table) = keyed(bytes2, &p2);
    assert_eq!(run(&record, &key, &table, &none(), opts()).unwrap_err().row, "S5");
}

#[test]
fn cpu_witness_of_a_run_satisfies_the_circuit() {
    // With and without M rows; loads and stores in the scratch region.
    let scratch = scratch(64) as u32;
    let mut body = mul_body();
    body.extend(load_u32(12, scratch));
    body.extend([s(3, 12, 7, 0), i(0x03, 3, 13, 12, 0), r(0x33, 0, 0, 7, 7, 13)]);
    for b in [mul_body(), body, vec![i(0x13, 0, 7, 0, 5)]] {
        let (bytes, p) = sdk_elf(&b);
        let (record, key, table) = keyed(bytes, &p);
        let r = run(&record, &key, &table, &none(), opts()).unwrap();
        let h = &r.honest;
        let circuits = CircuitsJ::new(h.n, h.l_ram, table.w_pc(), table.ops, h.l != mtable::NO_TABLE).unwrap();
        let w = CpuWitness::from_run(h, &circuits, &table);
        assert_eq!(check_f2(&circuits.cpu, &w.planes()) + check_f128(&circuits.cpu, &w.planes()), 0, "the planes satisfy the kind-1 CPU circuit");
        assert_eq!(w.trace, TraceJ::new(&h.run.cycles));
        // The register Twist's columns (J8.4): 7-bit cells; Inc_reg = wv ^ x[wa] on a write, reads see the file.
        let (ports, incs) = (w.trace.ports.read(), w.trace.inc_reg.read());
        assert_eq!((ports.len(), incs.len()), (1 << h.n, 1 << h.n));
        let mut x = [0u64; 128];
        for (t, (&port, &inc)) in ports.iter().zip(incs.iter()).enumerate() {
            let (ra1, ra2, wa) = ((port & 0xff) as usize, ((port >> 8) & 0xff) as usize, (port >> 16) as usize);
            assert!(ra1 < 128 && ra2 < 128 && wa < 128, "cycle {t}: ports {port:#x}");
            let c = &h.run.cycles[t];
            assert_eq!((c.rv1, c.rv2), (x[ra1], x[ra2]), "cycle {t}: reads");
            assert_eq!(inc, c.wv ^ x[wa], "cycle {t}: Inc_reg");
            x[wa] ^= inc;
            assert_eq!(x[0], 0, "x0 stays 0");
        }
    }
}

/// x7 = the 8 bytes a VirtualHostIO advice write appends (J12.3: x10 = ADVICE_WRITE_CALL_ID, x11 = ptr, x12 = len),
/// read back with AdviceLD (J12.1): the guest stores 0x0A0B0C0D at output_start + 8, appends that doubleword to the
/// tape, then `reads` AdviceLD into x7 (and x8).
fn host_io_body(reads: usize) -> Vec<u32> {
    let probe = Program::new(&elf(&[0x13, 0, 0, 0]), MEM_CONF).unwrap();
    let out = probe.layout.output_start as u32;
    let mut w = load_u32(13, 0x0A0B_0C0D);
    w.extend(load_u32(14, out + 8));
    w.push(s(3, 14, 13, 0));
    w.extend(load_u32(10, ADVICE_WRITE_CALL_ID));
    w.extend([i(0x13, 0, 11, 14, 0), i(0x13, 0, 12, 0, 8)]);
    w.push(0x5B | 2 << 12); // VirtualHostIO
    for rd in [7u32, 8].into_iter().take(reads) {
        w.push(0x5B | rd << 7 | 3 << 25); // AdviceLD rd
    }
    w
}

/// W1's review/advice-tape gap: the honest run makes VirtualHostIO's advice writes as the tracer does (J12.1's tape is
/// the tracer's whole tape, J12.3), so a guest that reads back what it wrote proves without a fixture tape; reading past
/// the appended bytes is still refused.
#[test]
fn the_honest_run_takes_virtualhostio_advice_writes() {
    let (bytes, p) = sdk_elf(&host_io_body(1));
    let (record, key, table) = keyed(bytes, &p);
    let r = run(&record, &key, &table, &none(), opts()).expect("the advice write feeds AdviceLD");
    let word = |k: usize| u64::from_le_bytes(r.honest.outputs[8 * k..8 * k + 8].try_into().unwrap());
    assert_eq!((word(0), word(1)), (0x0A0B_0C0D, 0x0A0B_0C0D), "x7 = the appended doubleword");
    // A second AdviceLD reads past the 8 appended bytes: refused (S1, the tape ends).
    let (bytes, p) = sdk_elf(&host_io_body(2));
    let (record, key, table) = keyed(bytes, &p);
    let e = run(&record, &key, &table, &none(), opts()).unwrap_err();
    assert!(e.row == "S1" && e.why.contains("the advice tape ends"), "{e:?}");
    // With a fixture tape of 8 more bytes, both reads succeed: the fixture's bytes come first, then the appends.
    let fixture = Fixture { advice_tape: Some(0x1122_3344_5566_7788u64.to_le_bytes().to_vec()), ..none() };
    let r = run(&record, &key, &table, &fixture, opts()).expect("fixture bytes, then the appended ones");
    assert_eq!(u64::from_le_bytes(r.honest.outputs[..8].try_into().unwrap()), 0x1122_3344_5566_7788, "x7 = the fixture's doubleword first");
}

// Review tests: VirtualHostIO advice writes against Jolt's tracer, the
// accepted ones (the bytes read back), the refused ones (panic and termination words) and the ignored ones.

const HOST_IO: u32 = 0x5B | 2 << 12;

/// AdviceL{B,H,W,D} into rd: 2^w bytes of the tape.
fn advice_load(rd: u32, w: u32) -> u32 {
    0x5B | rd << 7 | w << 25
}

/// x10 = id, x11 = ptr, x12 = len, VirtualHostIO.
fn write_call(id: u32, ptr: u64, len: u64) -> Vec<u32> {
    let mut w = load_u32(10, id);
    w.extend(load_u32(11, u32::try_from(ptr).unwrap()));
    w.extend(load_u32(12, u32::try_from(len).unwrap()));
    w.push(HOST_IO);
    w
}

/// sd x13 (= v), 0(x14 = a).
fn store_at(a: u64, v: u32) -> Vec<u32> {
    let mut w = load_u32(13, v);
    w.extend(load_u32(14, u32::try_from(a).unwrap()));
    w.push(s(3, 14, 13, 0));
    w
}

/// The SDK ELF of `body(layout)`, built twice so the body sees the final layout (heap_end moves with the text).
fn sdk_elf_at(body: impl Fn(&Program) -> Vec<u32>) -> (Vec<u8>, Program) {
    let probe = Program::new(&elf(&[0x13, 0, 0, 0]), MEM_CONF).unwrap();
    let (_, p) = sdk_elf(&body(&probe));
    let (bytes, q) = sdk_elf(&body(&p));
    assert_eq!(q.layout.heap_end, p.layout.heap_end, "the body's length does not depend on the layout");
    (bytes, q)
}

#[test]
fn upstream_atomic_and_csr_results_reach_the_witness() {
    let (elf, program) = sdk_elf_at(|p| {
        let addr = (p.layout.heap_end - 8) & !7;
        let mut words = store_at(addr, 7); // x13 = 7, x14 = the aligned address
        words.extend([
            r(0x2f, 3, 0, 15, 14, 13), // amoadd.d x15,x13,(x14): old 7, memory 14
            i(0x73, 1, 0, 15, 0x340), // csrrw x0,mscratch,x15
            i(0x73, 2, 7, 0, 0x340),  // csrrs x7,mscratch,x0
            i(0x03, 3, 15, 14, 0),    // ld x15,0(x14)
            r(0x33, 0, 0, 7, 7, 15), // add x7,x7,x15
        ]);
        words
    });
    let (record, key, table) = keyed(elf, &program);
    let result = run(&record, &key, &table, &none(), opts()).unwrap();
    assert_eq!(u64::from_le_bytes(result.honest.outputs[..8].try_into().unwrap()), 21);
    assert_eq!(result.honest.outputs, tracer_run(&program, &none()).1);
}

/// Jolt's tracer on the ELF: its run's result, its outputs (padded to the output region) and its whole tape.
fn tracer_run(p: &Program, fixture: &Fixture) -> (Result<(), String>, Vec<u8>, Vec<u8>) {
    let mut m = p.reference(fixture).expect("the tracer accepts the fixture");
    let r = match m.run(1 << 20) {
        Ok(true) => Ok(()),
        Ok(false) => Err("no halt".to_owned()),
        Err(f) => Err(f.message),
    };
    let mut out = m.outputs().to_vec();
    out.resize(out.len().max((p.layout.output_end - p.layout.output_start) as usize), 0);
    (r, out, m.take_advice_tape())
}

type Case = (&'static str, Box<dyn Fn(&Program) -> Vec<u32>>);

fn case(name: &'static str, body: impl Fn(&Program) -> Vec<u32> + 'static) -> Case {
    (name, Box::new(body))
}

/// Writes Jolt accepts: the honest run's outputs (x7 = the bytes read back) equal the tracer's, from RAM (unaligned, across
/// doublewords), the input region (device bytes), below io_start (outside the window, the tracer's device reads 0), the byte at
/// io_end and the whole output region up to the panic word (the refusal's lower edge).
#[test]
fn w12_accepted_advice_writes_append_the_tracers_bytes() {
    let id = ADVICE_WRITE_CALL_ID;
    let cases: Vec<(Case, u32, usize, bool)> = vec![
        (case("ram, unaligned across doublewords", move |p: &Program| {
            let a = (p.layout.heap_end - 64) & !7;
            [store_at(a, 0x8899_AABB), store_at(a + 8, 0x1122_3344), write_call(id, a + 2, 8)].concat()
        }), 3, 1, true),
        (case("input region", move |p: &Program| write_call(id, p.layout.input_start + 3, 8)), 3, 1, true),
        (case("below io_start", move |_: &Program| write_call(id, 0x8000, 8)), 3, 1, false),
        (case("the byte at io_end", move |p: &Program| write_call(id, p.layout.io_end, 1)), 0, 1, false),
        (case("the output region up to the panic word", move |p: &Program| {
            let l = &p.layout;
            [store_at(l.output_start + 16, 0x5566_7788), write_call(id, l.output_start, l.panic - l.output_start)].concat()
        }), 3, 3, true),
    ];
    let fixture = Fixture { input: (0x40u8..0x80).collect(), ..none() };
    for ((name, body), w, reads, nonzero) in cases {
        let (bytes, p) = sdk_elf_at(|p| {
            let mut b = body(p);
            b.extend(std::iter::repeat(advice_load(7, w)).take(reads));
            b
        });
        let (tr, expected, tape) = tracer_run(&p, &fixture);
        assert!(tr.is_ok(), "{name}: the tracer runs: {tr:?}");
        assert!(!tape.is_empty(), "{name}: the tracer appends");
        assert_eq!(expected[..8] != [0u8; 8], nonzero, "{name}: x7 = {:02x?}", &expected[..8]);
        let (record, key, table) = keyed(bytes, &p);
        let r = run(&record, &key, &table, &fixture, opts()).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(r.honest.outputs, expected, "{name}: the outputs (x7 = the bytes read back) as the tracer's");
    }
}

/// Writes Jolt accepts that read the panic or termination doubleword: the tracer appends the device's bytes (the panic flag,
/// zero), and so does the honest run, whose outputs (x7 = the byte read back) are the tracer's (J12.3: the run is provable).
/// Before the fix (security review D, V4) the honest run refused them (S1).
#[test]
fn w12_advice_writes_over_the_panic_or_termination_word_append_the_device_bytes() {
    let cases: [(&str, fn(&Program) -> (u64, u64)); 4] = [
        ("the panic word", |p| (p.layout.panic, 8)),
        ("the termination word", |p| (p.layout.termination, 8)),
        ("the last output byte and the panic word's first", |p| (p.layout.panic - 1, 2)),
        ("the termination word's last byte and io_end", |p| (p.layout.io_end - 1, 2)),
    ];
    for (name, range) in cases {
        let (bytes, p) = sdk_elf_at(|p| {
            let (a, n) = range(p);
            let mut b = write_call(ADVICE_WRITE_CALL_ID, a, n);
            b.push(advice_load(7, 0));
            b
        });
        let (tr, expected, tape) = tracer_run(&p, &none());
        assert!(tr.is_ok() && tape.len() as u64 == range(&p).1, "{name}: the tracer accepts the write: {tr:?}, tape {}", tape.len());
        let (record, key, table) = keyed(bytes, &p);
        let r = run(&record, &key, &table, &none(), opts()).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(r.honest.outputs, expected, "{name}: the outputs (x7 = the byte read back) as the tracer's");
    }
}

/// Calls Jolt ignores append nothing: a following AdviceLB faults in the tracer and is refused in the honest run.
#[test]
fn w12_advice_writes_jolt_ignores_append_nothing() {
    let id = ADVICE_WRITE_CALL_ID;
    let cases: [(&str, fn(&Program) -> (u32, u64, u64)); 5] = [
        ("another call id", |p| (0x1234, p.layout.input_start, 8)),
        ("zero length", |p| (ADVICE_WRITE_CALL_ID, p.layout.input_start, 0)),
        ("between io_end and RAM_START", |p| (ADVICE_WRITE_CALL_ID, p.layout.io_end + 8, 4)),
        ("past the heap end", |p| (ADVICE_WRITE_CALL_ID, p.layout.heap_end - 4, 8)),
        ("a peripheral", |_| (ADVICE_WRITE_CALL_ID, 0x1020, 8)),
    ];
    assert_ne!(id, 0x1234);
    for (name, call) in cases {
        let (bytes, p) = sdk_elf_at(|p| {
            let (c, a, n) = call(p);
            let mut b = write_call(c, a, n);
            b.push(advice_load(7, 0));
            b
        });
        let (tr, _, tape) = tracer_run(&p, &none());
        assert!(tr.as_ref().is_err_and(|e| e.contains("advice tape")) && tape.is_empty(), "{name}: the tracer ignores the call: {tr:?}, tape {}", tape.len());
        let (record, key, table) = keyed(bytes, &p);
        let e = run(&record, &key, &table, &none(), opts()).unwrap_err();
        assert!(e.row == "S1" && e.why.contains("the advice tape ends"), "{name}: {e:?}");
    }
}

/// G5 M2: the CPU witness frees its trace columns and planes only when its owner allows it (a proof that owns the
/// witness and proves once), each group after its last reader; a release while a reader holds the planes panics.
#[test]
fn the_cpu_witness_is_released_only_when_its_owner_allows() {
    let (bytes, p) = sdk_elf(&mul_body());
    let (record, key, table) = keyed(bytes, &p);
    let r = run(&record, &key, &table, &none(), opts()).unwrap();
    let h = &r.honest;
    let circuits = CircuitsJ::new(h.n, h.l_ram, table.w_pc(), table.ops, h.l != mtable::NO_TABLE).unwrap();
    let w = CpuWitness::from_run(h, &circuits, &table);
    let (t, words) = (1usize << h.n, w.planes().words);
    let full = |w: &CpuWitness| [w.trace.fetch.read().len(), w.trace.ramrv.read().len(), w.trace.ramaddr.read().len(), w.trace.inc_ram.read().len(), w.trace.ports.read().len(), w.trace.inc_reg.read().len()];
    // Without the owner's permission every release is a no-op.
    w.trace.release_routers();
    w.trace.release_registers();
    w.release();
    assert_eq!((full(&w), w.planes().words), ([t; 6], words));
    w.allow_release();
    w.trace.release_routers();
    assert_eq!(full(&w), [0, 0, 0, 0, t, t], "the Routers' columns only");
    w.trace.release_registers();
    assert_eq!((full(&w), w.planes().words), ([0; 6], words), "the register Twist's columns; the planes stay");
    {
        let _reader = w.planes();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.release())).is_err(), "a reader holds the planes");
    }
    w.release();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.planes().words)).is_err(), "the planes are released");
    assert_eq!(w.trace.len(), t, "T stays known");
}
