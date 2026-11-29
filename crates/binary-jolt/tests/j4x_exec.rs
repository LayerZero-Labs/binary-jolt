//! J4x: the kind-1 executor (`jolt_mode::exec`) against J2's `jolt_eei::machine::Machine` (plan §4.3): on random RV64IM
//! programs and on inline calls (J4d's templates in the pool), J2 steps once per kind-1 instruction boundary and the
//! PC, the guest registers and J2's `TraceDigest` must agree at every boundary; the run halts where the tracer does
//! and pads with the stall. Unsatisfiable runs stop with the constraint that refutes them, against J2's `Fault`
//! class (or, for J5.5's by-design cases and J5.6's normalizations, where J2 runs on).

use binary_jolt::jolt_eei::inline::{Pure, Unavailable};
use binary_jolt::jolt_eei::layout::Layout;
use binary_jolt::jolt_eei::machine::{Device, Fault, Machine, TraceDigest};
use binary_jolt::protocol::TestRng;
use binary_jolt::rom::Rom;
use binary_jolt::jolt_mode::advice_source::{HonestHost, QueueAdvice};
use binary_jolt::jolt_mode::exec::{run, DeviceView, Host, MachineJ, RunJ, Stop, Unsat, CODE_BASE};
use binary_jolt::jolt_mode::testkit::honest::ProgramFx;
use binary_jolt::jolt_mode::trace::TraceJ;
use binary_jolt::jolt_mode::RAM_START;

use binary_jolt::jolt_mode::testkit::honest::gen::*;

/// J2's trace digest without J2F's vr40 term (Jolt's instruction temporary, which kind 1 does not have: its N8 sites
/// are non-live), rebuilt from J2's own per-step effects (review m5): after each step the new PC; x1..x39 (x32, x33
/// the reservations, x34..x39 the CSRs) that changed; J2's store journal (`Machine::stores`: the doublewords the step
/// changed, ascending, as a load sees them; exactly the digest's MEMORY terms); the tape's appended bytes and read
/// position.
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
    fn new(j2: &Machine, _: &Layout) -> J2View {
        J2View { digest: TraceDigest::default(), regs: j2_regs(j2), tape: (j2.advice_tape.len(), j2.tape_at) }
    }

    fn step(&mut self, j2: &Machine, _: &Layout) {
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
        if j2.advice_tape.len() > self.tape.0 {
            self.digest.absorb_tape(&j2.advice_tape[self.tape.0..]);
        }
        if j2.tape_at != self.tape.1 {
            self.digest.absorb(TraceDigest::READ);
            self.digest.absorb(j2.tape_at as u64);
        }
        self.tape = (j2.advice_tape.len(), j2.tape_at);
    }
}

/// Runs a program on the kind-1 executor (with the honest host and the advice tape) and on J2 in lockstep, comparing
/// at every boundary. Returns the run.
fn lockstep(words: Vec<u32>, t: usize, device: Device, tape: Vec<u8>, j2_inlines: bool) -> RunJ {
    let parcels = words.iter().flat_map(|&w| [w as u16, (w >> 16) as u16]).collect();
    lockstep_p(parcels, t, device, tape, j2_inlines, false)
}

/// [`lockstep`] on a halfword stream (16- and 32-bit instructions), under the statement's panic bit `panic`.
fn lockstep_p(parcels: Vec<u16>, t: usize, device: Device, tape: Vec<u8>, j2_inlines: bool, panic: bool) -> RunJ {
    let provs = providers();
    let fx = ProgramFx::from_parcels(parcels, config(), device.clone(), panic, &provs);
    let rom = Rom::jolt(&fx.words).unwrap();
    let mut j2 = Machine::new(fx.layout.clone(), fx.text, rom.rows(), &fx.words, &fx.image(), RAM_START, device).expect("J2 machine");
    j2.advice_tape = tape.clone();
    // The host makes VirtualHostIO's advice writes as J2 does (J12.3), so the digests compare the appended bytes too.
    let mut host = HonestHost::new(RAM_START, fx.bytes(), tape).with_host_io(fx.layout);
    let mut view_j2 = J2View::new(&j2, &fx.layout);
    let layout = fx.layout.clone();
    let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
    let io = fx.layout.io_start();
    let view = DeviceView { panic_k: Some((fx.layout.panic - io) / 8), term_k: Some((fx.layout.termination - io) / 8) };
    let mut boundaries = 0u64;
    let mut pure = Pure::default();
    let out = run(&mut m, &fx.table, &fx.regions, &mut host, view, t, |mj, bd, digest| {
        let r = if j2_inlines { j2.step(&mut pure) } else { j2.step(&mut Unavailable) };
        r.unwrap_or_else(|f| panic!("J2 faults at boundary {boundaries}: {f:?}"));
        boundaries += 1;
        assert_eq!(j2.pc, CODE_BASE + mj.pc_f, "PC after the instruction at {:#x} (boundary {boundaries})", CODE_BASE + bd.pc_f);
        assert_eq!(&j2.x[1..], &mj.x[1..32], "registers after the instruction at {:#x}", CODE_BASE + bd.pc_f);
        view_j2.step(&j2, &layout);
        assert_eq!(view_j2.digest, *digest, "trace digest after the instruction at {:#x}", CODE_BASE + bd.pc_f);
    })
    .unwrap_or_else(|u| panic!("kind-1 run unsatisfiable: {u:?}"));
    assert!(j2.stalled, "J2 halts where kind 1 does");
    assert_eq!(j2.steps, out.steps);
    out
}

#[test]
fn random_programs_match_j2_at_every_boundary() {
    for seed in 0..24u64 {
        let mut rng = TestRng(0x4a78 + seed);
        let words = program(&random_body(&mut rng, 300));
        let out = lockstep(words, 1 << 11, Device::default(), vec![], false);
        // The stall: every cycle after the halting one repeats it.
        assert!(out.halt_cycle + 1 < out.cycles.len());
        let stall = out.cycles[out.halt_cycle + 1];
        assert!(out.cycles[out.halt_cycle + 1..].iter().all(|c| *c == stall), "stall cycles identical");
        assert_eq!(stall.pc_f, stall.next_pc_f);
        // The trace columns (J4g's register Twist reads the ports and Inc_reg): replaying Inc_reg on the ports from
        // zero cells (J8.4: register M0 = 0) reads back every cycle's rv1 and rv2.
        let tr = TraceJ::new(&out.cycles);
        assert_eq!((tr.n, tr.len()), (11, 1 << 11));
        let mut cells = [0u64; 128];
        for (t, c) in out.cycles.iter().enumerate() {
            let p = tr.ports.read()[t];
            let (ra1, ra2, wa) = ((p & 0xff) as usize, (p >> 8 & 0xff) as usize, (p >> 16 & 0xff) as usize);
            assert!(ra1 < 128 && ra2 < 128 && wa < 128);
            assert_eq!((cells[ra1], cells[ra2]), (c.rv1, c.rv2), "register reads at cycle {t}");
            cells[wa] ^= tr.inc_reg.read()[t];
            assert_eq!(cells[0], 0, "x0 stays 0");
            assert_eq!(tr.fetch.read()[t] as u64, c.pc_f);
            assert_eq!((tr.ramrv.read()[t], tr.ramaddr.read()[t] as u64, tr.inc_ram.read()[t]), (c.ramrv, c.ramaddr, c.inc_ram));
            // The row's ld bit (J4a's acc_ld = memory_access · ld): every guest load, and no store, has it.
            if c.guest && c.memory_access {
                assert_eq!(c.ld, !c.store, "ld at cycle {t}");
            }
        }
        assert!(out.cycles.iter().any(|c| c.memory_access && c.ld), "loads in the body");
    }
}

#[test]
fn inline_calls_match_j2() {
    // SHA256, SHA256_INIT, KECCAK256, KECCAK256_ABSORB_PERMUTE (block at x11), BLAKE2 and BLAKE3 (no advice), as
    // J2's native semantics runs them; the kind-1 run executes J4d's templates in the pool.
    let word = |f3: u32, f7: u32| 0x0b | 12 << 7 | f3 << 12 | 10 << 15 | 11 << 20 | f7 << 25;
    let mut rng = TestRng(0x4a79);
    for call in [word(0, 0), word(1, 0), word(0, 1), word(1, 1), word(0, 2), word(0, 3), word(1, 3)] {
        let words = inline_program(&mut rng, &[call, call]);
        let out = lockstep(words, 1 << 14, Device::default(), vec![], true);
        assert!(out.cycles.iter().any(|c| c.pc_f & 1 == 1), "pool rows executed");
    }
}

// ---- Unsatisfiable runs ---------------------------------------------------------------------------------------

/// The kind-1 verdict of a program and J2's (a fault, or `None` if J2 halts).
/// The kind-1 verdict of a program and J2's (a fault, or `None` if J2 halts), and whether J2 executes the instruction
/// kind 1 stops at. Where J2 faults, it faults at that instruction (the place of the refusal, not only its class).
fn verdicts(body: &[u32], t: usize, device: Device) -> (Unsat, Option<Fault>) {
    let provs = providers();
    let words = program(body);
    let fx = ProgramFx::new(words, config(), device.clone(), false, &provs);
    let rom = Rom::jolt(&fx.words).unwrap();
    let mut j2 = Machine::new(fx.layout.clone(), fx.text, rom.rows(), &fx.words, &fx.image(), RAM_START, device).unwrap();
    let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
    let k1: Stop = run(&mut m, &fx.table, &fx.regions, &mut QueueAdvice::default(), DeviceView::default(), t, |_, _, _| {}).expect_err("unsatisfiable");
    // J2 step by step: the PCs it executes, then its fault.
    let mut seen = std::collections::BTreeSet::new();
    let mut j2v = None;
    while !j2.stalled && j2.steps < 1 << 20 {
        seen.insert(j2.pc);
        if let Err(f) = j2.step(&mut Unavailable) {
            j2v = Some(f);
            break;
        }
    }
    match (&k1.unsat, &j2v) {
        (Unsat::NoHalt { .. }, _) => {}
        // A JALR out of the code window: the tracer jumps and fetches there (J5.5 item 1), so J2's fault, if any, is
        // at the target; J2 ran the JALR.
        (Unsat::JalrTarget { .. }, _) => assert!(seen.contains(&k1.pc_a)),
        (_, Some(f)) => assert_eq!(fault_pc(f), Some(k1.pc_a), "kind 1 stops at {:#x}, J2 faults at {f:?}", k1.pc_a),
        (_, None) => assert!(seen.contains(&k1.pc_a), "J2 runs the instruction kind 1 stops at ({:#x})", k1.pc_a),
    }
    (k1.unsat, j2v)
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

fn layout_of(body_len: usize) -> binary_jolt::jolt_eei::layout::Layout {
    let mut c = config();
    c.program_size = 4 * (4 + body_len + 5) as u64;
    binary_jolt::jolt_eei::layout::Layout::new(&c).unwrap()
}

#[test]
fn unsatisfiable_runs_stop_at_the_refuting_constraint() {
    // A misaligned load: J2 faults (Misaligned), kind 1 is unsatisfiable (no trap).
    let (k1, j2) = verdicts(&[i(0x03, 3, 7, 6, 4)], 1 << 10, Device::default());
    assert!(matches!(k1, Unsat::Misaligned { .. }), "{k1:?}");
    assert!(matches!(j2, Some(Fault::Misaligned { .. })), "{j2:?}");

    // A load from the gap below RAM_START, from the panic word (N1, J2 runs on), and past the heap end.
    let l = layout_of(5);
    for (a, j2_faults) in [(l.io_end, true), (l.panic, false), ((l.heap_end + 4096) & !7, true)] {
        let mut body = load_u32(8, a as u32);
        body.push(i(0x03, 3, 7, 8, 0));
        let (k1, j2) = verdicts(&body, 1 << 10, Device::default());
        assert!(matches!(k1, Unsat::LoadForbidden { .. } | Unsat::Window { .. }), "load at {a:#x}: {k1:?}");
        assert_eq!(j2.is_some(), j2_faults, "J2 at {a:#x}: {j2:?}");
    }
    // A store into the inputs (J2 faults), into the text (J5.5 item 2: J2 runs the modified code), into the panic
    // word with p = 0 (N2: J2 sets the flag), into the canary (J2 faults).
    for (a, j2_faults) in [(l.input_start, true), (RAM_START, false), (l.panic, false), ((l.stack_end + 7) & !7, true)] {
        let mut body = load_u32(8, a as u32);
        body.push(s(3, 8, 0, 0));
        let (k1, j2) = verdicts(&body, 1 << 10, Device::default());
        assert!(matches!(k1, Unsat::StoreForbidden { .. }), "store at {a:#x}: {k1:?}");
        assert_eq!(matches!(j2, Some(Fault::Memory { .. })), j2_faults, "J2 at {a:#x}: {j2:?}");
    }
    // An access below io_start: outside the window (N4).
    let mut body = load_u32(8, 0x1000);
    body.push(i(0x03, 3, 7, 8, 0));
    let (k1, _) = verdicts(&body, 1 << 10, Device::default());
    assert!(matches!(k1, Unsat::Window { .. }), "{k1:?}");

    // A JALR into the heap (J5.5 item 1: J2 fetches there), and an undecodable word (J2: Decode).
    let mut body = load_u32(8, scratch(4 + 5 + 5) as u32);
    body.push(jalr(0, 8, 0));
    let (k1, _) = verdicts(&body, 1 << 10, Device::default());
    assert!(matches!(k1, Unsat::NonLive { .. } | Unsat::JalrTarget { .. }), "{k1:?}");
    let (k1, j2) = verdicts(&[0xffff_ffff], 1 << 10, Device::default());
    assert!(matches!(k1, Unsat::NonLive { .. }), "{k1:?}");
    assert!(matches!(j2, Some(Fault::Decode { .. })), "{j2:?}");

    // N5: a JALR with rd = rs1 that lands on itself and would again (J2 halts there).
    let body = [auipc(7, 0), i(0x13, 0, 7, 7, 12), jalr(7, 7, -4)];
    let (k1, j2) = verdicts(&body, 1 << 10, Device::default());
    assert!(matches!(k1, Unsat::HaltNotOk { .. }), "{k1:?}");
    assert_eq!(j2, None);
    // The same JALR landing on itself once (the repetition does not): the run goes on.
    let body = [auipc(7, 0), i(0x13, 0, 7, 7, 8), jalr(7, 7, 0)];
    let words = program(&body);
    let _ = lockstep(words, 1 << 10, Device::default(), vec![], false);

    // No halt within T (J5.5 Steps): a two-instruction loop.
    let (k1, _) = verdicts(&[i(0x13, 0, 7, 7, 1), jal(0, -4)], 1 << 9, Device::default());
    assert!(matches!(k1, Unsat::NoHalt { .. }), "{k1:?}");

    // VirtualAssertEQ on unequal registers, imm 0 (J2: AssertEq fault) and imm 2 (spoil_proof: J2 runs on, the
    // proof is unsatisfiable, T15): a taken SINK branch.
    for imm in [0u32, 2] {
        let assert_eq = 0x5b | 1 << 12 | 7 << 15 | 8 << 20 | (imm & 31) << 7;
        let body = [i(0x13, 0, 7, 0, 1), i(0x13, 0, 8, 0, 2), assert_eq];
        let (k1, j2) = verdicts(&body, 1 << 10, Device::default());
        assert!(matches!(k1, Unsat::StaticTarget { .. }), "imm {imm}: {k1:?}");
        assert_eq!(j2.is_some(), imm == 0, "imm {imm}: {j2:?}");
    }
}

#[test]
fn inline_calls_with_advice_match_j2() {
    // secp256k1 MULQ, SQUAREQ, DIVQ, MULR, SQUARER, DIVR (strict blocks) and GLVR_ADV (the pinning check): the honest
    // host supplies the tracer's advice words and the check's.
    let word = |f3: u32| 0x0b | 12 << 7 | f3 << 12 | 10 << 15 | 11 << 20 | 5 << 25;
    let mut rng = TestRng(0x4a7a);
    for f3 in [0u32, 1, 2, 4, 5, 6, 7] {
        let words = inline_program(&mut rng, &[word(f3), word(f3)]);
        let out = lockstep(words, 1 << 13, Device::default(), vec![], true);
        assert!(out.cycles.iter().any(|c| c.pc_f & 1 == 1), "pool rows executed");
    }
}

#[test]
fn advice_loads_read_the_tape_as_j2() {
    // AdviceLB/LH/LW/LD into x7..x10 and into x0 (the tape moves): the template's SLLI/SRAI sign-extend.
    let adv = |f7: u32, rd: u32| 0x5b | rd << 7 | f7 << 25;
    let body = [adv(0, 7), adv(1, 8), adv(2, 9), adv(3, 10), adv(2, 0), adv(0, 7)];
    let tape: Vec<u8> = (0..32u8).map(|b| b.wrapping_mul(97).wrapping_add(0x80)).collect();
    let out = lockstep(program(&body), 1 << 10, Device::default(), tape, false);
    assert!(out.steps > 6);
}

/// VirtualHostIO advice writes in lockstep with J2 (review j4x-ht-n2): the honest host appends the guest bytes at the
/// instruction that makes the write, so the trace digest (which absorbs the appended bytes) and the registers of the
/// AdviceL* that read them back equal J2's at every boundary. Two writes from the scratch doubleword, aligned and not.
#[test]
fn virtualhostio_appends_match_j2_at_every_boundary() {
    let adv = |f7: u32, rd: u32| 0x5b | rd << 7 | f7 << 25;
    let host_io = 0x5b | 2 << 12;
    let mut body = load_u32(13, 0x8899_AABB);
    body.push(s(2, 6, 13, 0)); // sw x13, 0(x6)
    body.extend(load_u32(13, 0xCCDD_EEFF));
    body.push(s(2, 6, 13, 4)); // sw x13, 4(x6)
    body.extend(load_u32(10, binary_jolt::jolt_eei::machine::ADVICE_WRITE_CALL_ID));
    body.extend([i(0x13, 0, 11, 6, 0), i(0x13, 0, 12, 0, 8), host_io]); // append [x6, x6 + 8)
    body.extend([i(0x13, 0, 11, 6, 3), i(0x13, 0, 12, 0, 5), host_io]); // append [x6 + 3, x6 + 8)
    body.extend([adv(3, 7), adv(2, 8), adv(0, 9)]); // LD, LW, LB: 13 of the 13 appended bytes
    let out = lockstep(program(&body), 1 << 10, Device::default(), vec![], false);
    assert!(out.steps as usize > body.len());
}

// ---- RV64C (review M1) --------------------------------------------------------------------------------------------

#[test]
fn mixed_compressed_programs_match_j2() {
    for seed in 0..24u64 {
        let mut rng = TestRng(0x4a90 + seed);
        let body = random_body_mixed(&mut rng, 260);
        let c_halt = seed % 2 == 1;
        let parcels = program_mixed(&body, c_halt);
        let n16 = body.iter().filter(|x| matches!(x, Ins::C(_))).count();
        assert!(n16 > 40, "compressed instructions in the body: {n16}");
        let out = lockstep_p(parcels.clone(), 1 << 11, Device::default(), vec![], false, false);
        // Guest rows at odd halfword indices (2-byte aligned instructions) were executed.
        assert!(out.cycles.iter().any(|c| c.guest && c.pc_f % 4 == 2), "an instruction at pc_F = 2 mod 4");
        if c_halt {
            // The text ends with the 2-byte halt at an odd halfword count or right after a 4-byte instruction.
            assert_eq!(*parcels.last().unwrap(), C_HALT);
        }
    }
}

#[test]
fn text_end_cases_match_j2() {
    // The halt as the last halfword of an odd-length text, after a 32-bit instruction that starts at pc = 2 mod 4.
    let body = [Ins::C(c_li(9, 5)), Ins::W(i(0x13, 0, 10, 9, 7)), Ins::C(c_mv(11, 10))];
    let p = program_mixed(&body, true);
    assert_eq!(p.len() % 2, 1, "an odd halfword count");
    lockstep_p(p, 1 << 9, Device::default(), vec![], false, false);
    // A compressed jump over a compressed instruction, then the epilogue and the compressed halt.
    let body = [Ins::C(c_j(4)), Ins::C(c_li(9, 1))];
    lockstep_p(program_mixed(&body, true), 1 << 9, Device::default(), vec![], false, false);
    // A 32-bit word straddling a 4-byte boundary as the last instruction before `j .`.
    let body = [Ins::C(c_li(9, 3)), Ins::W(r(0x33, 0, 1, 10, 9, 9))];
    lockstep_p(program_mixed(&body, false), 1 << 9, Device::default(), vec![], false, false);
}

// ---- p = 1 (review m1) --------------------------------------------------------------------------------------------

#[test]
fn panic_runs_match_j2() {
    // jolt_panic: store the byte 1 at the panic address, then loop; under p = 1 the store is allowed (N2) and the
    // panic word reads the flag. A store of 0 sets the flag too (J2, the tracer's JoltDevice::store).
    for v in [1i32, 0] {
        let l = {
            let mut c = config();
            c.program_size = 2 * (3 * 8 + 8 + 2 + 4 * 2 + 2) as u64;
            binary_jolt::jolt_eei::layout::Layout::new(&c).unwrap()
        };
        let mut body: Vec<Ins> = load_u32(9, l.panic as u32).into_iter().map(Ins::W).collect();
        body.push(Ins::W(i(0x13, 0, 10, 0, v)));
        body.push(Ins::W(s(0, 9, 10, 0)));
        let p = program_mixed(&body, false);
        let out = lockstep_p(p, 1 << 9, Device::default(), vec![], false, true);
        assert!(out.cycles.iter().any(|c| c.store && c.memory_access));
    }
}

// ---- Inline aborts (review m4) --------------------------------------------------------------------------------------

/// A host that supplies arbitrary words for every ADVICE row (all zeros, or random): a call the tracer aborts must
/// be refuted by the template's own rows whatever the advice (review m4).
struct AnyAdvice(Option<TestRng>, std::collections::VecDeque<u64>);

impl binary_jolt::jolt_mode::advice_source::AdviceSource for AnyAdvice {
    fn next(&mut self, _: u64, _: usize) -> Result<u64, binary_jolt::jolt_mode::advice_source::AdviceError> {
        Ok(self.1.pop_front().unwrap_or(0))
    }
}

impl Host for AnyAdvice {
    fn begin(&mut self, _: &MachineJ, _: u64) -> Result<(), binary_jolt::jolt_mode::advice_source::AdviceError> {
        self.1.clear();
        let words: Vec<u64> = match &mut self.0 {
            Some(rng) => (0..64).map(|_| rng.next_u64()).collect(),
            None => vec![0; 64],
        };
        self.1.extend(words);
        Ok(())
    }
}

#[test]
fn aborting_inlines_are_refuted_by_their_rows() {
    // secp256k1 DIVQ with a zero divisor (the builder panics: inverting 0), with a dividend at or above p (the
    // tracer's check fails), and MULQ with a misaligned rs1 pointer.
    let word = |f3: u32| 0x0b | 12 << 7 | f3 << 12 | 10 << 15 | 11 << 20 | 5 << 25;
    let mut rng = TestRng(0x4aa0);
    let base = inline_program(&mut rng, &[]);
    let n = base.len() - 5; // the body ends before the epilogue
    let cases: Vec<(&str, Vec<u32>, u32)> = vec![
        // b (at x11) = 0: four zero stores.
        ("DIVQ by 0", (0..4).map(|k| s(3, 11, 0, 8 * k)).collect(), word(2)),
        // a (at x10) = 2^256 - 1 >= p.
        ("DIVQ a >= p", [vec![i(0x13, 0, 7, 0, -1)], (0..4).map(|k| s(3, 10, 7, 8 * k)).collect()].concat(), word(2)),
        // rs1 misaligned by 4.
        ("MULQ misaligned", vec![i(0x13, 0, 10, 10, 4)], word(0)),
    ];
    for (what, setup, call) in cases {
        let mut body: Vec<u32> = base[4..n].to_vec();
        body.extend(setup);
        body.push(call);
        let words = program(&body);
        let provs = providers();
        let fx = ProgramFx::new(words, config(), Device::default(), false, &provs);
        let rom = Rom::jolt(&fx.words).unwrap();
        let mut j2 = Machine::new(fx.layout.clone(), fx.text, rom.rows(), &fx.words, &fx.image(), RAM_START, Device::default()).unwrap();
        let j2v = j2.run(&mut Pure::default(), 1 << 20, None).expect_err("the tracer aborts the inline");
        assert!(matches!(j2v, Fault::Inline { .. }), "{what}: {j2v:?}");
        for seed in [None, Some(1u64), Some(2), Some(3), Some(4)] {
            let mut host = AnyAdvice(seed.map(TestRng), Default::default());
            let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
            let k1 = run(&mut m, &fx.table, &fx.regions, &mut host, DeviceView::default(), 1 << 13, |_, _, _| {}).expect_err("unsatisfiable");
            assert_eq!(Some(k1.pc_a), fault_pc(&j2v), "{what}, advice {seed:?}: the refusal is at the call");
            assert!(matches!(k1.unsat, Unsat::StaticTarget { .. } | Unsat::Misaligned { .. }), "{what}, advice {seed:?}: {:?}", k1.unsat);
        }
    }
}

// ---- Writes to x0 (review m3) ---------------------------------------------------------------------------------------

#[test]
fn a_row_writing_cell_0_is_refused() {
    use binary_jolt::jolt_mode::table::wvec::kmode;
    let provs = providers();
    let mut fx = ProgramFx::new(program(&[i(0x13, 0, 7, 0, 5)]), config(), Device::default(), false, &provs);
    // The row of `addi x7, x0, 5` (slot 8, after the 4-word prologue) with wd forced to x0 but mode ADD kept.
    let row = &mut fx.table.rows[8];
    assert_eq!(row.mode, 1 << kmode::ADD);
    row.wd = 0;
    let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
    let k1 = run(&mut m, &fx.table, &fx.regions, &mut QueueAdvice::default(), DeviceView::default(), 1 << 9, |_, _, _| {}).expect_err("refused");
    assert_eq!(k1.unsat, Unsat::WriteX0 { pc_f: 16 });
    assert_eq!(k1.pc_a, RAM_START + 16);
}

/// `pad_stream` (G5's M4: the run padded as it streams) after `stream_to_halt` gives `run_to_halt` + `pad`'s cycles,
/// cycle for cycle, and leaves the machine in the same state; the padding is the first repetition of the halting
/// instruction, then copies of it (J5.7), `t - from` cycles.
#[test]
fn streamed_padding_equals_stored_padding() {
    use binary_jolt::jolt_mode::exec::{pad, pad_stream, run_to_halt, stream_to_halt};
    let provs = providers();
    for seed in 0..4u64 {
        let mut rng = TestRng(0x6b0 + seed);
        let fx = ProgramFx::new(program(&random_body(&mut rng, 200)), config(), Device::default(), false, &provs);
        let fresh = || (MachineJ::new(0, fx.table.w_pc(), fx.ram()), HonestHost::new(RAM_START, fx.bytes(), vec![]));
        let (mut m, mut host) = fresh();
        let mut stored = run_to_halt(&mut m, &fx.table, &fx.regions, &mut host, DeviceView::default(), 1 << 12, |_, _, _| {}).unwrap();
        let from = stored.cycles.len();
        let t = (from + 3).next_power_of_two();
        pad(&mut m, &fx.table, &fx.regions, &mut host, &mut stored, t).unwrap();
        let (mut m2, mut host2) = fresh();
        let mut cycles = Vec::new();
        let end = stream_to_halt(&mut m2, &fx.table, &fx.regions, &mut host2, DeviceView::default(), 1 << 12, |_, _, _| {}, |c| cycles.push(c)).unwrap();
        let inst = cycles[end.halt_cycle].pc_f;
        assert_eq!(cycles.len(), from);
        pad_stream(&mut m2, &fx.table, &fx.regions, &mut host2, inst, from, t, |c| cycles.push(c)).unwrap();
        assert_eq!(cycles, stored.cycles, "seed {seed}");
        assert_eq!((m2.pc_f, m2.x), (m.pc_f, m.x));
        let padding = &cycles[from..];
        assert_eq!(padding.len(), t - from);
        assert!(padding.iter().all(|c| *c == padding[0] && c.pc_f == inst && c.next_pc_f == inst), "the stall, repeated");
    }
}

/// `stream_to_halt` hands every cycle to its sink instead of storing it: the same cycles, halt cycle, steps and digest
/// as `run_to_halt`, and the same verdict on a run that does not halt within t_max.
#[test]
fn streamed_runs_equal_stored_runs() {
    use binary_jolt::jolt_mode::exec::{run_to_halt, stream_to_halt};
    let provs = providers();
    for seed in 0..4u64 {
        let mut rng = TestRng(0x5a0 + seed);
        let fx = ProgramFx::new(program(&random_body(&mut rng, 200)), config(), Device::default(), false, &provs);
        let fresh = || (MachineJ::new(0, fx.table.w_pc(), fx.ram()), HonestHost::new(RAM_START, fx.bytes(), vec![]));
        let (mut m, mut host) = fresh();
        let stored = run_to_halt(&mut m, &fx.table, &fx.regions, &mut host, DeviceView::default(), 1 << 12, |_, _, _| {}).unwrap();
        let (mut m2, mut host2) = fresh();
        let mut cycles = Vec::new();
        let end = stream_to_halt(&mut m2, &fx.table, &fx.regions, &mut host2, DeviceView::default(), 1 << 12, |_, _, _| {}, |c| cycles.push(c)).unwrap();
        assert_eq!(cycles, stored.cycles);
        assert_eq!((end.halt_cycle, end.steps, end.digest), (stored.halt_cycle, stored.steps, stored.digest));
        assert_eq!((m2.pc_f, m2.x), (m.pc_f, m.x));
        // A cap below the halt: NoHalt from both, at the same cycle.
        let (mut m3, mut host3) = fresh();
        let cap = stored.halt_cycle;
        let a = run_to_halt(&mut m3, &fx.table, &fx.regions, &mut host3, DeviceView::default(), cap, |_, _, _| {}).unwrap_err();
        let (mut m4, mut host4) = fresh();
        let b = stream_to_halt(&mut m4, &fx.table, &fx.regions, &mut host4, DeviceView::default(), cap, |_, _, _| {}, |_| {}).unwrap_err();
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }
}
