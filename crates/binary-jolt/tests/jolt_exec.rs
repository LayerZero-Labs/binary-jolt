//! J2: the Jolt-compatible execute-only mode (`jolt_eei`). The RV64IMAC prover, verifier and statement refuse its table;
//! its datapath is the RV64IMAC micro-step's; Jolt's EEI behaviours (halt, CSRs, traps, 0x5B instructions, device,
//! faults) on small programs. The fixture differential against Jolt's tracer is an external harness (not part of this release).

use binary_jolt::exec::{self, Config, Init};
use binary_jolt::jolt_eei::inline::{InlineBackend, InlineError, InlineMemory, Unavailable};
use binary_jolt::jolt_eei::layout::{Layout, MemConfig, MemError, RAM_START};
use binary_jolt::jolt_eei::machine::{Device, Fault, Machine};
use binary_jolt::rom::{self, enc, Layout as RomLayout, MOp, Rom};

/// The Jolt table of `words` at 0x8000_0000 and a small layout (program size 4 KiB, 64-byte input, trusted advice
/// and output, 4 KiB stack and heap), the same for every program of at most 1024 words.
fn jolt_rom(words: &[u32]) -> (Rom, Layout) {
    assert!(words.len() <= 1024);
    let config = MemConfig {
        max_input_size: 64,
        max_trusted_advice_size: 64,
        max_untrusted_advice_size: 0,
        max_output_size: 64,
        stack_size: 4096,
        heap_size: 4096,
        program_size: 4096,
    };
    (Rom::jolt(words).unwrap(), Layout::new(&config).unwrap())
}

fn machine<'a>(rom: &'a Rom, layout: Layout, device: Device) -> Machine<'a> {
    let n = rom.words().len() as u64;
    let bytes: Vec<u8> = rom.words().iter().flat_map(|w| w.to_le_bytes()).collect();
    Machine::new(layout, (RAM_START, RAM_START + 4 * n), rom.rows(), rom.words(), &[(RAM_START, bytes)], RAM_START, device).unwrap()
}

fn run(words: &[u32], device: Device) -> (Machine<'static>, Result<(), Fault>) {
    let (rom, layout) = jolt_rom(words);
    let rom: &'static Rom = Box::leak(Box::new(rom));
    let mut m = machine(rom, layout, device);
    let r = m.run(&mut Unavailable, 1 << 20, None);
    (m, r)
}

fn layout() -> Layout {
    jolt_rom(&[]).1
}

const J_SELF: u32 = 0x0000_006f; // jal x0, 0 (`j .`)

fn csrrw(rd: u32, csr: u32, rs1: u32) -> u32 {
    (csr << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x73
}

fn csrrs(rd: u32, csr: u32, rs1: u32) -> u32 {
    (csr << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x73
}

/// rd := the 32-bit `v` zero-extended (lui, addi, slli 32, srli 32).
fn li(rd: u32, v: u64) -> [u32; 4] {
    let v = v as u32;
    let lo = ((v & 0xfff) as i32) << 20 >> 20;
    let hi = v.wrapping_sub(lo as u32) >> 12;
    [enc::lui(rd, hi), enc::addi(rd, rd, lo), enc::iword(0x13, 1, 32, rd, rd), enc::iword(0x13, 5, 32, rd, rd)]
}

/// The byte address of word `k` of a program.
fn at(k: usize) -> u64 {
    RAM_START + 4 * k as u64
}

/// The RV64IMAC prover, verifier and statement refuse the Jolt table (C10's refusal, as for the word-table oracle),
/// and the RV64IMAC executor does not run it.
#[test]
fn the_rv64imac_prover_refuses_the_jolt_table() {
    use binary_jolt::{frontend, statement, testkit, twist};
    let words = vec![enc::addi(10, 0, 7), enc::EBREAK];
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let pcs = statement::PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
    let f = testkit::fixture_words(9, words.clone());
    let packed = f.pack(&private);
    let wit = frontend::Witness { stages: f.stages(&private), words: &packed };
    let jolt = Rom::jolt(&words).unwrap();
    assert_eq!((jolt.layout(), jolt.refusal(), jolt.admit()), (RomLayout::Jolt, Some(rom::JOLT_EXECUTE_ONLY), Err(rom::JOLT_EXECUTE_ONLY)));
    assert!(!jolt.provable());
    let public = frontend::Public { rom: &jolt, ..f.public(&pm) };
    let mut p = binary_jolt::protocol::jt::prover(b"jolt");
    let err = frontend::prove(&mut p, &public, &wit).expect_err("refused");
    assert!(format!("{err:?}").contains(rom::JOLT_EXECUTE_ONLY), "{err:?}");
    let mut v = binary_jolt::protocol::jt::verifier(b"jolt", &[]);
    assert!(format!("{:?}", frontend::verify(&mut v, &public).expect_err("refused")).contains(rom::JOLT_EXECUTE_ONLY));
    assert!(format!("{:?}", statement::Statement::new(&public, pcs).expect_err("refused")).contains(rom::JOLT_EXECUTE_ONLY));
    // The halfword table of the same words still proves (the refusal is the table's, not the image's).
    assert_eq!(f.rom.admit(), Ok(()));
    // exec::run_with takes RV64IMAC tables only.
    assert!(exec::run_with(&jolt, 4, &init, Config::default()).is_err());
    // Row k of the Jolt table is the parcel at 0x8000_0000 + 2k.
    assert_eq!((jolt.row_pc(3), jolt.parcel(0x8000_0004), jolt.parcel(0x8000_0006)), (0x8000_0006, 0x0073, 0x0010));
}

/// Jolt rows are RV64IMAC rows: on random register-only RV64IM programs (ALU, shifts, M, LUI) the Jolt machine at
/// 0x8000_0000 and the RV64IMAC executor at 0 leave the same registers.
#[test]
fn jolt_rows_run_the_rv64imac_datapath() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..40 {
        let mut words = Vec::new();
        for r in 1..32 {
            words.push(enc::lui(r, (next() & 0xfffff) as u32));
            words.push(enc::addi(r, r, (next() & 0xfff) as i32 - 2048));
        }
        for _ in 0..400 {
            let (rd, rs1, rs2) = ((next() % 32) as u32, (next() % 32) as u32, (next() % 32) as u32);
            let w = match next() % 6 {
                0 => {
                    let upper = if next() % 2 == 0 { 0 } else { 32 };
                    enc::rword((next() % 8) as u32, upper, next() % 2 == 0, rd, rs1, rs2)
                }
                1 => enc::iword(0x13, [0, 2, 3, 4, 6, 7][(next() % 6) as usize], (next() % 4096) as i32 - 2048, rd, rs1),
                2 => enc::iword(0x13, 1, (next() % 64) as i32, rd, rs1),
                3 => enc::iword(0x13, 5, (next() % 64) as i32 | if next() % 2 == 0 { 0x400 } else { 0 }, rd, rs1),
                4 => enc::mword(MOp::ALL[(next() % 13) as usize], rd, rs1, rs2),
                _ => enc::iword(0x1b, 0, (next() % 4096) as i32 - 2048, rd, rs1),
            };
            if rom::decode(w).op.is_some() || MOp::decode(w).is_some() {
                words.push(w);
            }
        }
        let steps = words.len();
        words.push(J_SELF);
        let (m, r) = run(&words, Device::default());
        assert_eq!(r, Ok(()));
        assert_eq!((m.steps, m.magnetar_cycles, m.stalled, m.pc), (steps as u64 + 1, steps as u64 + 1, true, RAM_START + 4 * steps as u64));
        let rv64imac = exec::run_with(&Rom::rv64imc(&words).unwrap(), steps, &Init::with_memory(Vec::new()), Config::default()).unwrap();
        // exec's initial sp and a0 are 8192 and 4096; every register is overwritten by the prologue.
        assert_eq!(&m.x[1..], &rv64imac.machine.regs[1..32]);
    }
}

/// Halting is Jolt's PC stall: `j .`, a branch to itself and EBREAK stop after executing once; a JALR whose rd is
/// its rs1 stops only at its fixed point.
#[test]
fn halt_is_the_pc_stall() {
    let (m, r) = run(&[enc::addi(5, 0, 3), J_SELF], Device::default());
    assert_eq!((r, m.steps, m.x[5], m.pc), (Ok(()), 2, 3, at(1)));
    let (m, r) = run(&[enc::bword(0, 0, 0, 0)], Device::default());
    assert_eq!((r, m.steps, m.stalled), (Ok(()), 1, true));
    let (m, r) = run(&[enc::addi(5, 0, 1), enc::EBREAK, enc::addi(5, 0, 2)], Device::default());
    assert_eq!((r, m.steps, m.x[5], m.pc), (Ok(()), 2, 1, at(1)));
    // C.EBREAK (0x9002) halts too.
    let (m, r) = run(&[0x0000_9002], Device::default());
    assert_eq!((r, m.steps, m.pc), (Ok(()), 1, at(0)));
    // jalr x5, -4(x5) at word 4 with x5 = at(5): lands on itself, x5 := at(5), and the re-run lands there again.
    let w = [li(5, at(5)).to_vec(), vec![enc::iword(0x67, 0, -4, 5, 5)]].concat();
    let (m, r) = run(&w, Device::default());
    assert_eq!((r, m.steps, m.pc, m.x[5]), (Ok(()), 5, at(4), at(5)));
    // jalr x5, 0(x5) with x5 = its own PC: lands on itself but x5 becomes the next PC, so it runs again.
    let w = [li(5, at(4)).to_vec(), vec![enc::iword(0x67, 0, 0, 5, 5), J_SELF]].concat();
    let (m, r) = run(&w, Device::default());
    assert_eq!((r, m.steps, m.pc), (Ok(()), 7, at(5)));
}

/// Jolt's M-mode CSRs and traps: CSRRW/CSRRS with the legalisation, ECALL to mtvec, MRET to mepc.
#[test]
fn csrs_ecall_and_mret_follow_jolt() {
    let handler = 32;
    let mut w = li(5, at(handler)).to_vec();
    w.push(csrrw(0, 0x305, 5)); // mtvec := handler
    w.push(enc::addi(6, 0, 0x7ff));
    w.push(csrrw(7, 0x300, 6)); // mstatus := 0x7ff & (MIE | MPIE) = 0x88; x7 := 0 | MPP = 0x1800
    w.push(csrrs(8, 0x300, 0)); // x8 := 0x1888
    w.push(enc::addi(9, 0, 0x123));
    w.push(csrrw(0, 0x341, 9)); // mepc := 0x122
    w.push(csrrs(10, 0x341, 0)); // x10 := 0x122
    w.push(enc::addi(11, 0, 7));
    w.push(csrrs(12, 0x305, 11)); // x12 := handler; mtvec |= 7 & !3 (bit 1 is a reserved MODE) = handler | 4
    w.push(csrrw(13, 0x340, 11)); // mscratch := 7, x13 := 0
    w.push(csrrw(14, 0x340, 0)); // mscratch := 0, x14 := 7
    let ecall = w.len();
    w.push(0x0000_0073); // -> pc = mtvec & !1 = handler + 4; mepc = ecall, mcause = 11, mstatus = 0x80
    w.resize(handler + 1, J_SELF);
    w.push(csrrs(15, 0x342, 0)); // x15 := mcause
    w.push(csrrs(16, 0x341, 0)); // x16 := mepc
    w.push(csrrs(17, 0x300, 0)); // x17 := mstatus | MPP = 0x1880
    let back = w.len() + 6;
    w.extend(li(18, at(back)));
    w.push(csrrw(0, 0x341, 18));
    w.push(0x3020_0073); // mret: mstatus := (0x80 >> 4) | 0x80 = 0x88, pc := mepc
    assert_eq!(w.len(), back);
    w.extend(li(19, at(0x20) | 2)); // a reserved MODE keeps mtvec's MODE bits: (old & 3) | (v & !3)
    w.push(csrrw(20, 0x305, 19));
    w.push(csrrs(21, 0x305, 0));
    w.push(J_SELF);
    let (m, r) = run(&w, Device::default());
    assert_eq!(r, Ok(()));
    assert_eq!((m.x[7], m.x[8], m.x[10], m.x[12], m.x[13], m.x[14]), (0x1800, 0x1888, 0x122, at(handler), 0, 7));
    assert_eq!((m.x[15], m.x[16], m.x[17]), (11, at(ecall), 0x1880));
    assert_eq!((m.x[20], m.x[21]), (at(handler) | 4, at(0x20)));
    assert_eq!(m.csr, [at(0x20), 0, at(back), 11, 0, 0x88]);
    assert_eq!((m.pc, m.steps), (at(w.len() - 1), (ecall + 1 + 3 + 4 + 2 + 4 + 2 + 1) as u64));
    assert_eq!(m.classes().get("system ECALL"), Some(&1));
}

/// The device: a byte stored at `panic` sets the flag whatever its value, termination stores are ignored, loads
/// of the panic word read the flag in every byte, outputs grow by whole doublewords, inputs are read-only.
#[test]
fn the_device_behaves_as_joltdevice() {
    let l = layout();
    let mut w = Vec::new();
    w.extend(li(5, l.panic));
    w.extend(li(6, l.termination));
    w.extend(li(7, l.output_start));
    w.extend(li(8, l.input_start));
    w.push(enc::sword(0, 0, 6, 0)); // sb x0, 0(termination): ignored
    w.push(enc::iword(0x03, 3, 0, 9, 6)); // ld x9, termination
    w.push(enc::iword(0x03, 3, 0, 10, 5)); // ld x10, panic (before)
    w.push(enc::sword(0, 1, 7, 0)); // sb x0, 1(output): the whole doubleword is written
    w.push(enc::addi(11, 0, 0x55));
    w.push(enc::sword(0, 2, 7, 11)); // sb 0x55, 2(output)
    w.push(enc::iword(0x03, 3, 0, 12, 8)); // ld x12, input
    w.push(enc::sword(0, 0, 5, 0)); // sb x0, 0(panic): panic = true
    w.push(enc::iword(0x03, 3, 0, 13, 5)); // ld x13, panic
    w.push(J_SELF);
    let device = Device { inputs: vec![1, 2, 3], ..Device::default() };
    let (m, r) = run(&w, device);
    assert_eq!(r, Ok(()));
    assert_eq!((m.x[9], m.x[10], m.x[12], m.x[13]), (0, 0, 0x03_0201, 0x0101_0101_0101_0101));
    assert!(m.device.panic);
    assert_eq!(m.device.outputs, vec![0, 0, 0x55, 0, 0, 0, 0, 0]);
    assert_eq!((m.census.panic_writes, m.census.termination_writes), (1, 1));
    let (_, r) = run(&[li(8, l.input_start).to_vec(), vec![enc::sword(3, 0, 8, 0)]].concat(), Device::default());
    assert!(matches!(r, Err(Fault::Memory { .. })), "{r:?}");
    let (_, r) = run(&[li(8, l.io_end).to_vec(), vec![enc::iword(0x03, 3, 0, 9, 8)]].concat(), Device::default());
    assert!(matches!(r, Err(Fault::Memory { error: MemError::IoOverflow, .. })), "{r:?}");
}

/// Jolt's faults: misaligned narrow or wide accesses, the stack canary, loads at the heap end, unsupported CSRs,
/// unknown opcodes, VirtualAssertEQ with imm 0; spoil_proof's AssertEQ (imm 2) only marks the run.
#[test]
fn jolt_faults() {
    let l = layout();
    let case = |pre: [u32; 4], op: u32| run(&[pre.to_vec(), vec![op, J_SELF]].concat(), Device::default());
    let r = case(li(5, l.heap_start() + 2), enc::iword(0x03, 2, 0, 6, 5)).1; // lw at +2
    assert!(matches!(r, Err(Fault::Misaligned { .. })), "{r:?}");
    let (m, r) = case(li(5, l.heap_start() + 4), enc::iword(0x03, 2, 0, 6, 5)); // lw at +4
    assert_eq!((r, m.x[6]), (Ok(()), 0));
    let r = case(li(5, l.heap_start() + 4), enc::iword(0x03, 3, 0, 6, 5)).1; // ld at +4
    assert!(matches!(r, Err(Fault::Misaligned { .. })), "{r:?}");
    let r = case(li(5, l.stack_end + 8), enc::sword(0, 0, 5, 0)).1; // sb into the canary
    assert!(matches!(r, Err(Fault::Memory { error: MemError::StackCanary, .. })), "{r:?}");
    let (_, r) = case(li(5, l.stack_end + 8), enc::iword(0x03, 3, 0, 6, 5)); // canary reads are fine
    assert_eq!(r, Ok(()));
    // A load at the heap end reads past the emulator's RAM (the tracer reads the doubleword before its checks).
    let r = case(li(5, l.heap_end), enc::iword(0x03, 0, 0, 6, 5)).1;
    assert!(matches!(r, Err(Fault::Memory { error: MemError::OutOfBounds, .. })), "{r:?}");
    let r = case(li(5, l.heap_end), enc::sword(3, 0, 5, 0)).1; // SD at the heap end
    assert!(matches!(r, Err(Fault::Memory { error: MemError::HeapOverflow, .. })), "{r:?}");
    let r = run(&[csrrs(5, 0x180, 0)], Device::default()).1; // satp
    assert!(matches!(r, Err(Fault::Decode { why: "unsupported CSR", .. })), "{r:?}");
    let r = run(&[0x0000_0007], Device::default()).1; // FLW
    assert!(matches!(r, Err(Fault::Decode { .. })), "{r:?}");
    let r = run(&[enc::addi(10, 0, 1), 0x00b5_105b], Device::default()).1; // check_advice_eq(1, 0)
    assert_eq!(r, Err(Fault::AssertEq { pc: at(1) }));
    let (m, r) = run(&[enc::addi(10, 0, 1), 0x00b5_115b, J_SELF], Device::default()); // spoil_proof (imm 2)
    assert_eq!((r, m.spoiled), (Ok(()), true));
    let r = run(&[0x0335_900b], Device::default()).1; // an inline without a backend
    assert!(matches!(r, Err(Fault::Inline { error: InlineError::Unsupported, .. })), "{r:?}");
    // A jump to address 8: the tracer fetches the device's zero bytes there, and the parcel 0 is reserved.
    let r = run(&[enc::addi(5, 0, 8), enc::iword(0x67, 0, 0, 0, 5)], Device::default()).1;
    assert!(matches!(r, Err(Fault::Decode { pc: 8, word: 0, .. })), "{r:?}");
}

/// Security review D, V7: LR and SC check RAM_START <= addr before alignment, as the pin's sequences assert the range
/// before their memory row; before the fix, LR.W and SC.D at 0x7fff_ffff reported Misaligned.
#[test]
fn lr_sc_below_ram_fault_before_alignment() {
    for op in [0x1005_a2af_u32 /* lr.w x5, (x11) */, 0x18c5_b2af /* sc.d x5, x12, (x11) */] {
        let r = run(&[li(11, 0x7fff_ffff).to_vec(), vec![op, J_SELF]].concat(), Device::default()).1;
        assert!(matches!(r, Err(Fault::ReservationOutsideRam { address: 0x7fff_ffff, .. })), "{op:#010x}: {r:?}");
    }
}

/// VirtualRev8W, RV64A as Jolt lowers it (LR.W then SC.D fails, LR.D then SC.W succeeds), and an inline through a
/// backend.
#[test]
fn rev8w_atomics_and_inline_dispatch() {
    use binary_jolt::rom::atomic::AOp::*;
    let heap = layout().heap_start();
    let a = |op, rd, rs1, rs2| enc::aword(op, rd, rs1, rs2, false, false);
    let mut w = li(5, 0x1122_3344).to_vec();
    w.push((5 << 25) | (5 << 15) | (6 << 7) | 0x5b); // rev8w x6, x5
    w.extend(li(7, heap));
    w.push(enc::sword(3, 0, 7, 5)); // sd x5, heap
    w.push(a(LrW, 8, 7, 0));
    w.push(a(ScD, 9, 7, 5)); // fails: a word reservation does not cover a doubleword SC
    w.push(a(LrD, 10, 7, 0));
    w.push(enc::addi(11, 0, -1));
    w.push(a(ScW, 12, 7, 11)); // succeeds: the low word becomes 0xffff_ffff
    w.push(a(AmoaddD, 13, 7, 11)); // old 0xffff_ffff, new 0xffff_fffe
    w.push(a(AmominW, 14, 7, 0)); // old word -2; min(-2, 0) = -2
    w.push((7 << 15) | (1 << 12) | 0x0b); // an inline with rs1 = x7
    w.push(J_SELF);
    struct Bump(u64);
    impl InlineBackend for Bump {
        fn call(&mut self, _: u64, _: u64, word: u32, ops: [u64; 3], _: &mut u64, mem: &mut dyn InlineMemory) -> Result<(), InlineError> {
            assert_eq!(word & 0x7f, 0x0b);
            let v = mem.load(ops[0]).map_err(|error| InlineError::Memory { address: ops[0], error })?;
            self.0 += 1;
            mem.store(ops[0] + 8, v ^ 0xff).map_err(|error| InlineError::Memory { address: ops[0] + 8, error })
        }
        fn name(&self) -> &'static str {
            "bump"
        }
    }
    let (rom, l) = jolt_rom(&w);
    let mut m = machine(&rom, l, Device::default());
    let mut b = Bump(0);
    assert_eq!(m.run(&mut b, 100, None), Ok(()));
    assert_eq!(m.x[6], 0x4433_2211);
    assert_eq!((m.x[8], m.x[9], m.x[10], m.x[12]), (0x1122_3344, 1, 0x1122_3344, 0));
    assert_eq!((m.x[13], m.x[14]), (0xffff_ffff, (-2i64) as u64));
    let word = |a: u64| m.ram[((a - RAM_START) / 8) as usize];
    assert_eq!((word(heap), word(heap + 8), b.0), (0xffff_fffe, 0xffff_fffe ^ 0xff, 1));
    // A instructions cost their RV64IMAC micro-sequence rows, the others one cycle each.
    assert!(m.magnetar_cycles > m.steps);
    assert_eq!(m.classes().get("custom VirtualRev8W"), Some(&1));
    assert_eq!(m.classes().get("amo"), Some(&6));
}

/// The differential's reference fixture end to end, when the external guest programs are available
/// (`BINARY_JOLT_EXTERNAL_GUESTS`, the directory holding them): the fixture whose tracer report `expect/checks.json` names (in
/// `BINARY_JOLT_TRACER_REPORTS`, the external harness's report directory), run with the inline module, leaves the state Jolt's tracer recorded: instruction
/// count, final PC, registers, CSRs and vr40, RAM and I/O digests, the 2^20-step state hashes. Skipped without them.
#[test]
fn reference_fixture_matches_jolt_when_examples_are_available() {
    use binary_jolt::jolt_eei::{inline::Pure, Fixture, Program};
    let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
        eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipped");
        return;
    };
    let Some(refs) = std::env::var_os("BINARY_JOLT_TRACER_REPORTS").map(std::path::PathBuf::from).filter(|p| p.is_dir()) else {
        eprintln!("BINARY_JOLT_TRACER_REPORTS unset or not a directory (the external harness's tracer reports): skipped");
        return;
    };
    let checks: serde_json::Value = serde_json::from_slice(&std::fs::read(refs.join("expect/checks.json")).unwrap()).unwrap();
    let report = refs.join(checks["jolt_exec"]["reference"].as_str().unwrap());
    let r: serde_json::Value = serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
    // `<guest>/inputs/<fixture>` below the guest programs' directory.
    let fixture_dir = std::path::Path::new(&examples).join(r["fixture"].as_str().unwrap().split_once("examples/").unwrap().1);
    let guest = fixture_dir.parent().and_then(std::path::Path::parent).unwrap();
    let program = Program::read(guest).unwrap();
    assert_eq!(program.elf_sha256, r["elf_sha256"].as_str().unwrap());
    let fixture = Fixture::read(&fixture_dir).unwrap();
    let mut m = program.machine(&fixture).unwrap();
    assert_eq!(m.run(&mut Pure::default(), 1 << 30, None), Ok(()));
    let h = |v: u64| format!("{v:#018x}");
    assert_eq!(m.steps, r["raw_instructions"].as_u64().unwrap());
    assert_eq!(h(m.pc), r["final"]["pc"].as_str().unwrap());
    let x: Vec<String> = m.x.iter().map(|&v| h(v)).collect();
    let csr: Vec<String> = m.csr.iter().map(|&v| h(v)).collect();
    assert_eq!(serde_json::json!(x), r["final"]["x"]);
    assert_eq!(serde_json::json!(csr), r["final"]["csr"]);
    assert_eq!(h(m.vr40), r["final"]["vr40"].as_str().unwrap());
    assert_eq!(m.ram_digest().0, r["ram_digest"].as_str().unwrap());
    assert_eq!(m.io_digest().0, r["io_digest"].as_str().unwrap());
    assert_eq!(serde_json::json!(m.checkpoints), r["checkpoints"]);
    assert!(m.stalled && !m.device.panic && !m.spoiled);
}

/// specs/m-mode-trap-csr-semantics.md (Jolt pin), mtvec: "With old mtvec = 5, operands 3 and 10 produce respectively
/// 1 and 9 for CSRRW, and 5 and 13 for CSRRS", a nonzero rd receiving 5 in every case; an all-ones CSRRW writes
/// !3 | old MODE.
#[test]
fn mtvec_follows_the_spec_examples() {
    for (set, v, want) in [(false, 3, 1), (false, 10, 9), (true, 3, 5), (true, 10, 13), (false, -1i32 as u32, !3u64 | 1)] {
        let w = [
            enc::addi(5, 0, 5),
            csrrw(0, 0x305, 5),
            enc::addi(6, 0, v as i32),
            if set { csrrs(7, 0x305, 6) } else { csrrw(7, 0x305, 6) },
            csrrs(8, 0x305, 0),
            J_SELF,
        ];
        let (m, r) = run(&w, Device::default());
        assert_eq!((r, m.x[7], m.x[8], m.csr[0]), (Ok(()), 5, want, want), "{} {v}", if set { "CSRRS" } else { "CSRRW" });
    }
}

// ---- the J2 review: m1-m5, n1, n5 ----------------------------------------------------------------------------

/// The small layout of [`jolt_rom`] with another program size.
fn layout_with(program_size: u64) -> Layout {
    let config = MemConfig {
        max_input_size: 64,
        max_trusted_advice_size: 64,
        max_untrusted_advice_size: 0,
        max_output_size: 64,
        stack_size: 4096,
        heap_size: 4096,
        program_size,
    };
    Layout::new(&config).unwrap()
}

/// Runs `words` (code at RAM_START) with a program size and extra initial bytes after the code, with a pre-filled
/// advice tape.
fn run_with(words: &[u32], program_size: u64, extra: &[(u64, Vec<u8>)], tape: &[u8]) -> (Machine<'static>, Result<(), Fault>) {
    let rom: &'static Rom = Box::leak(Box::new(Rom::jolt(words).unwrap()));
    let n = rom.words().len() as u64;
    let mut image = vec![(RAM_START, rom.words().iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())];
    image.extend(extra.iter().cloned());
    let mut m = Machine::new(layout_with(program_size), (RAM_START, RAM_START + 4 * n), rom.rows(), rom.words(), &image, RAM_START, Device::default())
        .unwrap();
    m.advice_tape = tape.to_vec();
    let r = m.run(&mut Unavailable, 1 << 20, None);
    (m, r)
}

/// m1: with a program size of 4 mod 8 the heap end is 4 mod 8. Jolt's RAM has div_ceil(heap_end - RAM_START, 8)
/// doublewords, so the word below the heap end is served, and so is a word store *at* the heap end (its doubleword
/// starts below it); a load of the next doubleword reads past the RAM.
#[test]
fn an_unaligned_heap_end_serves_its_last_doubleword() {
    let l = layout_with(4100);
    assert_eq!((l.heap_end % 8, l.ram_doublewords()), (4, (l.heap_end - RAM_START).div_ceil(8)));
    let mut w = li(7, l.heap_end - 4).to_vec();
    w.push(enc::addi(6, 0, 0x123));
    w.push(enc::sword(2, 0, 7, 6)); // sw x6, heap_end - 4
    w.push(enc::sword(2, 4, 7, 6)); // sw x6, heap_end: the doubleword at heap_end - 4
    w.push(enc::iword(0x03, 3, 0, 8, 7)); // ld x8, heap_end - 4
    w.push(enc::iword(0x03, 2, 4, 9, 7)); // lw x9, heap_end
    w.push(J_SELF);
    let (m, r) = run_with(&w, 4100, &[], &[]);
    assert_eq!((r, m.x[8], m.x[9]), (Ok(()), 0x123 << 32 | 0x123, 0x123));
    let mut w = li(7, l.heap_end + 4).to_vec();
    w.push(enc::iword(0x03, 3, 0, 8, 7)); // ld x8, heap_end + 4
    let r = run_with(&w, 4100, &[], &[]).1;
    assert!(matches!(r, Err(Fault::Memory { error: MemError::OutOfBounds, .. })), "{r:?}");
}

/// m4: a store into the code writes RAM (no fault), and the tracer fetches from memory: a data word sharing the
/// code's last doubleword is stored and read back while the code around it runs unchanged; a store over a later
/// instruction changes what executes there.
#[test]
fn stores_into_code_write_ram_and_change_what_executes() {
    // 7 instructions end at RAM_START + 28 (4 mod 8); the data word at RAM_START + 28 shares the `j .`'s doubleword.
    let mut w = li(7, RAM_START + 28).to_vec();
    w.push(enc::sword(2, 0, 7, 7)); // sw x7, data
    w.push(enc::iword(0x03, 2, 0, 8, 7)); // lw x8, data
    w.push(J_SELF);
    assert_eq!(w.len(), 7);
    let (m, r) = run_with(&w, 32, &[(RAM_START + 28, vec![0x55, 0, 0, 0])], &[]);
    assert_eq!((r, m.x[8], m.steps), (Ok(()), (RAM_START + 28) as u32 as i32 as u64, 7));
    assert_eq!(m.ram[3], (RAM_START + 28) << 32 | J_SELF as u64);
    // Overwrite word 9 (addi x10, x0, 1) with addi x10, x0, 42 before it runs.
    let mut w = li(5, enc::addi(10, 0, 42) as u64).to_vec();
    w.extend(li(7, at(9)));
    w.push(enc::sword(2, 0, 7, 5)); // word 8
    w.push(enc::addi(10, 0, 1)); // word 9, replaced
    w.push(J_SELF);
    let (m, r) = run(&w, Device::default());
    assert_eq!((r, m.x[10], m.fetched_steps), (Ok(()), 42, 1));
}

/// m4: code outside the text runs, fetched from memory: instructions written to the heap (a compressed one, then a
/// `j .` starting at 2 mod 4) execute.
#[test]
fn code_written_to_the_heap_executes() {
    let heap = layout().heap_start();
    let mut w = li(7, heap).to_vec();
    w.extend(li(5, 0x006f_4615)); // c.li x12, 5; then the low half of `j .` (its high half is the zero heap word)
    w.push(enc::sword(2, 0, 7, 5));
    w.push(enc::iword(0x67, 0, 0, 0, 7)); // jalr x0, 0(x7)
    let (m, r) = run(&w, Device::default());
    assert_eq!((r, m.x[12], m.pc, m.fetched_steps), (Ok(()), 5, heap + 2, 2));
}

/// The fetch faults as the tracer's `fetch_word`: within a page it checks only the first byte against the heap
/// end, then reads four bytes of RAM (past the RAM at heap_end - 2); below RAM_START it checks every byte.
#[test]
fn fetches_fault_where_the_tracer_panics() {
    let l = layout();
    for (target, address, error) in [
        (l.heap_end, l.heap_end, MemError::BeyondHeap),
        (l.heap_end - 2, l.heap_end, MemError::OutOfBounds),
        (l.io_end + 8, l.io_end + 8, MemError::IoOverflow),
        (0x1020, 0x1020, MemError::Peripheral),
    ] {
        let mut w = li(7, target).to_vec();
        w.push(enc::iword(0x67, 0, 0, 0, 7));
        let r = run(&w, Device::default()).1;
        assert_eq!(r, Err(Fault::Fetch { pc: target, address, error }), "{target:#x}");
    }
}

/// n1: a VirtualHostIO advice write of the byte at io_end: Jolt's host-read check (`ea > io_end`) passes and the byte
/// reads 0, so the tape gets a 0 that AdviceLB reads (the review guest x-advice-io-end).
#[test]
fn an_advice_write_of_the_byte_at_io_end_appends_a_zero() {
    let l = layout();
    let mut w = li(10, 0xADBABE).to_vec();
    w.extend(li(11, l.io_end));
    w.push(enc::addi(12, 0, 1));
    w.push(2 << 12 | 0x5b); // VirtualHostIO
    w.push(enc::addi(13, 0, -1));
    w.push(0x5b | 13 << 7); // AdviceLB x13
    w.push(J_SELF);
    let (m, r) = run(&w, Device::default());
    assert_eq!((r, m.x[13], m.advice_tape.clone(), m.tape_at), (Ok(()), 0, vec![0], 1));
    // One byte further is above io_end: the write is ignored and the load underflows the tape.
    let mut w = li(10, 0xADBABE).to_vec();
    w.extend(li(11, l.io_end + 1));
    w.push(enc::addi(12, 0, 1));
    w.push(2 << 12 | 0x5b);
    w.push(0x5b | 13 << 7);
    let r = run(&w, Device::default()).1;
    assert_eq!(r, Err(Fault::AdviceTape { pc: at(10) }));
}

/// m3: a pre-filled advice tape (the SDK's compute_advice output) is read from position 0, little-endian and
/// sign-extended; an advice write appends after it; reading past its end faults.
#[test]
fn a_prefilled_advice_tape_is_read_in_order() {
    let tape: Vec<u8> = (1..=13).map(|b| b * 0x11).collect();
    let mut w = vec![0x5b | 5 << 7 | 3 << 25, 0x5b | 6 << 7 | 2 << 25, 0x5b | 7 << 7]; // AdviceLD x5, AdviceLW x6, AdviceLB x7
    w.push(0x5b | 8 << 7); // AdviceLB x8: past the end
    let (m, r) = run_with(&w, 4096, &[], &tape);
    assert_eq!(r, Err(Fault::AdviceTape { pc: at(3) }));
    assert_eq!((m.x[5], m.x[6], m.x[7], m.tape_at), (0x8877_6655_4433_2211, 0xffff_ffff_ccbb_aa99, 0xffff_ffff_ffff_ffdd, 13));
}

/// m5: the trace digest sees what the final state and the 2^20-step checkpoints of the earlier hash could not: a
/// register value or a stored doubleword overwritten before the end, and the reservation registers.
#[test]
fn the_trace_digest_sees_transient_state() {
    let heap = layout().heap_start();
    let program = |v: i32, sc: bool| {
        let mut w = li(7, heap).to_vec();
        w.push(enc::addi(5, 0, v)); // a transient register value
        w.push(enc::sword(3, 0, 7, 5)); // a transient memory value
        w.push(enc::addi(5, 0, 0));
        w.push(enc::sword(3, 0, 7, 0));
        if sc {
            w.push(enc::aword(binary_jolt::rom::atomic::AOp::LrD, 0, 7, 0, false, false));
        } else {
            w.push(enc::addi(0, 0, 0));
        }
        w.push(J_SELF);
        run(&w, Device::default()).0
    };
    let (a, b, c, a2) = (program(1, false), program(2, false), program(1, true), program(1, false));
    let word = |m: &Machine| m.ram[((heap - RAM_START) / 8) as usize];
    assert_eq!((a.x, word(&a), a.steps), (b.x, word(&b), b.steps));
    assert_ne!(a.digest, b.digest);
    assert_ne!(a.state_hash(), b.state_hash());
    assert_eq!((a.x, c.reservation), (c.x, [heap, heap]));
    assert_ne!(a.digest, c.digest);
    assert_eq!((a.digest, a.state_hash()), (a2.digest, a2.state_hash()));
}

/// A minimal ELF64 RISC-V executable: `.text` at RAM_START, then (optionally) a symbol table with
/// (name, value, st_info) entries.
fn elf(text: &[u8], symbols: &[(&str, u64, u8)]) -> Vec<u8> {
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for (name, value, info) in symbols {
        symtab.extend((strtab.len() as u32).to_le_bytes());
        symtab.extend([*info, 0]);
        symtab.extend(1u16.to_le_bytes());
        symtab.extend(value.to_le_bytes());
        symtab.extend(0u64.to_le_bytes());
        strtab.extend(name.as_bytes());
        strtab.push(0);
    }
    let shstrtab = b"\0.text\0.symtab\0.strtab\0.shstrtab\0".to_vec();
    let mut out = vec![0u8; 64];
    let place = |data: &[u8], out: &mut Vec<u8>| {
        let at = out.len().next_multiple_of(8);
        out.resize(at, 0);
        out.extend(data);
        at as u64
    };
    let (t, s, st, sh) = (place(text, &mut out), place(&symtab, &mut out), place(&strtab, &mut out), place(&shstrtab, &mut out));
    let shoff = out.len().next_multiple_of(8) as u64;
    out.resize(shoff as usize, 0);
    // (name, type, flags, addr, offset, size, link, entsize)
    type Header = (u32, u32, u64, u64, u64, u64, u32, u64);
    let headers: [Header; 5] = [
        (0, 0, 0, 0, 0, 0, 0, 0),
        (1, 1, 6, RAM_START, t, text.len() as u64, 0, 0),
        (7, 2, 0, 0, s, symtab.len() as u64, 3, 24),
        (15, 3, 0, 0, st, strtab.len() as u64, 0, 0),
        (23, 3, 0, 0, sh, shstrtab.len() as u64, 0, 0),
    ];
    for (name, ty, flags, addr, offset, size, link, entsize) in headers {
        out.extend(name.to_le_bytes());
        out.extend(ty.to_le_bytes());
        out.extend(flags.to_le_bytes());
        out.extend(addr.to_le_bytes());
        out.extend(offset.to_le_bytes());
        out.extend(size.to_le_bytes());
        out.extend(link.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(8u64.to_le_bytes());
        out.extend(entsize.to_le_bytes());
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
    for v in [64u16, 56, 0, 64, 5, 4] {
        h.extend(v.to_le_bytes());
    }
    out[..64].copy_from_slice(&h);
    out
}

/// m2 and n5: an ELF Jolt refuses is refused before anything runs. Jolt's decode_elf sweeps the text linearly: a
/// nonzero parcel it does not decode (here a CSRRC after the halt, never executed), an odd-length text or a
/// truncated last instruction refuses the ELF; zero halfwords are padding, and a CSR it does not model passes the
/// sweep (only its execution faults). A nonzero `tohost` symbol of type NOTYPE or FUNC (the tracer's symbol map
/// skips OBJECT) would put the tracer in riscv-tests mode: refused.
#[test]
fn elfs_jolt_refuses_are_refused() {
    use binary_jolt::jolt_eei::Program;
    let json = br#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
        "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 4096}}"#;
    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let program = |text: &[u8], symbols: &[(&str, u64, u8)]| Program::new(&elf(text, symbols), json).map(|_| ());
    let ok = bytes(&[enc::addi(5, 0, 1), J_SELF]);
    assert_eq!(program(&ok, &[]), Ok(()));
    let csrrc = 0x3000_3573;
    let e = program(&bytes(&[enc::addi(5, 0, 1), J_SELF, csrrc]), &[]).unwrap_err();
    assert!(e.contains("Jolt refuses the ELF") && e.contains("0x3573"), "{e}");
    assert_eq!(program(&bytes(&[enc::addi(5, 0, 1), J_SELF, 0, csrrs(5, 0x180, 0)]), &[]), Ok(()));
    let mut odd = ok.clone();
    odd.push(0);
    assert!(program(&odd, &[]).unwrap_err().contains("truncated instruction halfword"));
    let mut cut = ok.clone();
    cut.extend([0x13, 0x00]);
    assert!(program(&cut, &[]).unwrap_err().contains("truncated RV64 instruction word"));
    assert_eq!(program(&ok, &[("main", RAM_START, 0x12), ("tohost", 0, 0x10)]), Ok(()));
    assert_eq!(program(&ok, &[("tohost", RAM_START + 0x100, 0x11)]), Ok(()), "OBJECT symbols are not in the map");
    for info in [0x10, 0x12] {
        let e = program(&ok, &[("tohost", RAM_START + 0x100, info)]).unwrap_err();
        assert!(e.contains("tohost"), "{e}");
    }
}

/// Every instruction Jolt decodes at execution (decode::accepts) is one the EEI executes: an RV64IMAC row or an
/// extension instruction, on the 2^22 structured 32-bit words of the decode table and every compressed parcel
/// (`jolt_decode_matches_the_pin` checks decode::accepts against the pin itself).
#[test]
fn the_eei_executes_every_instruction_jolt_decodes() {
    use binary_jolt::jolt_eei::decode::{self, When};
    use binary_jolt::jolt_eei::ext::{self, Ext};
    let executes = |p: u16, next: u16| {
        rom::jolt_row(p, next, rom::JOLT_BASE as u32).flags & rom::flag::STRAP == 0
            || ext::instruction(p, next).is_some_and(|w| !matches!(ext::decode(w), Ext::Illegal { .. }))
    };
    let mut accepted = 0;
    for w in table_words().take(1 << 22).chain((0..=u16::MAX).filter(|p| p & 3 != 3).map(u32::from)) {
        let (p, next) = (w as u16, (w >> 16) as u16);
        if decode::instruction(p, next, When::Execute).is_ok() {
            accepted += 1;
            assert!(executes(p, next), "{w:#010x}");
        }
    }
    assert!(accepted > 1 << 20, "{accepted}");
}

/// The 32-bit words of jolt-ref's decode table (the external harness's `table_words`): every (opcode with low
/// bits 11, funct3, funct7, rs2) with rd and rs1 in {0, 1}, then 2^20 xorshift64 words.
fn table_words() -> impl Iterator<Item = u32> {
    let structured = (0..1u32 << 22).map(|i| {
        let (rd, rs1, rs2, f7, f3, op) = (i & 1, (i >> 1) & 1, (i >> 2) & 31, (i >> 7) & 127, (i >> 14) & 7, (i >> 17) & 31);
        f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op << 2 | 3
    });
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let random = (0..1u32 << 20).map(move |_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u32 | 3
    });
    structured.chain(random)
}

/// decode::accepts against Jolt's two decoders at the pin, when jolt-ref's decode table is available
/// (`JOLT_DECODE_TABLE`, written by `jolt-ref --decode-table`): every 16-bit parcel and every word of
/// [`table_words`] is accepted at execution and at load exactly where Jolt accepts it. Where both accept a parcel
/// and the expansions differ, they are the same instruction: Jolt expands a HINT to `addi x0, x0, 0` (binary-jolt's
/// expansion writes x0 or changes nothing), and C.BEQZ/C.BNEZ to BEQ/BNE with x0 as rs1 (binary-jolt's as rs2).
#[test]
fn jolt_decode_matches_the_pin() {
    use binary_jolt::jolt_eei::decode::{self, When};
    use binary_jolt::rom::rvc;
    let Ok(path) = std::env::var("JOLT_DECODE_TABLE") else {
        eprintln!("JOLT_DECODE_TABLE unset: skipped");
        return;
    };
    let t = std::fs::read(path).unwrap();
    let head = b"jolt-decode-table/v1\n";
    assert_eq!(&t[..head.len()], head);
    let (parcels, words) = t[head.len()..].split_at(5 * 65536);
    let swap = |w: u32| w & !(0x3ff << 15) | ((w >> 20) & 31) << 15 | ((w >> 15) & 31) << 20;
    let (mut accepted, mut hints, mut branches) = (0, 0, 0);
    for p in (0..=u16::MAX).filter(|p| p & 3 != 3) {
        let r = &parcels[5 * p as usize..5 * p as usize + 5];
        let (flags, jolt) = (r[0], u32::from_le_bytes(r[1..5].try_into().unwrap()));
        let ours = |when| decode::instruction(p, 0, when).is_ok() as u8;
        assert_eq!(ours(When::Execute) | ours(When::Load) << 1, flags, "parcel {p:#06x}");
        if flags == 3 {
            accepted += 1;
            let mine = rvc::expand_rvc(p).unwrap();
            if mine == jolt {
                continue;
            }
            if jolt == 0x13 && rvc::decode_rvc(p).unwrap().hint {
                hints += 1;
            } else if jolt & 0x707f == mine & 0x707f && matches!(jolt & 0x707f, 0x63 | 0x1063) && swap(jolt) == mine {
                branches += 1;
            } else {
                panic!("parcel {p:#06x}: Jolt {jolt:#010x}, binary-jolt {mine:#010x}");
            }
        }
    }
    let mut n = 0;
    for (w, &flags) in table_words().zip(words) {
        let ours = |when| decode::accepts(w, when).is_ok() as u8;
        assert_eq!(ours(When::Execute) | ours(When::Load) << 1, flags, "word {w:#010x}");
        n += 1;
    }
    assert_eq!(n, words.len());
    eprintln!(
        "decode table: {accepted} compressed parcels accepted alike ({hints} HINTs Jolt expands to addi x0, x0, 0, \
         {branches} C.BEQZ/C.BNEZ with swapped comparands), {n} words accepted alike"
    );
}

/// An ELF64 RISC-V executable with the given sections in header order: (type, flags, address, bytes), each PROGBITS
/// or NOTE section's bytes in the file, entry `entry`.
fn elf_sections(sections: &[(u32, u64, u64, Vec<u8>)], entry: u64) -> Vec<u8> {
    let mut out = vec![0u8; 64];
    let mut offsets = Vec::new();
    for (_, _, _, data) in sections {
        let at = out.len().next_multiple_of(16);
        out.resize(at, 0);
        out.extend(data);
        offsets.push(at as u64);
    }
    let shoff = out.len().next_multiple_of(8) as u64;
    out.resize(shoff as usize + 64, 0);
    for ((ty, flags, addr, data), offset) in sections.iter().zip(offsets) {
        for v in [0u32, *ty] {
            out.extend(v.to_le_bytes());
        }
        for v in [*flags, *addr, offset, data.len() as u64] {
            out.extend(v.to_le_bytes());
        }
        out.extend([0u8; 8]);
        out.extend([8u64, 0].iter().flat_map(|v| v.to_le_bytes()));
    }
    let mut h = b"\x7fELF\x02\x01\x01".to_vec();
    h.resize(16, 0);
    h.extend(2u16.to_le_bytes());
    h.extend(0xf3u16.to_le_bytes());
    h.extend(1u32.to_le_bytes());
    h.extend(entry.to_le_bytes());
    h.extend(0u64.to_le_bytes());
    h.extend(shoff.to_le_bytes());
    h.extend(0u32.to_le_bytes());
    for v in [64u16, 56, 0, 64, sections.len() as u16 + 1, 0] {
        h.extend(v.to_le_bytes());
    }
    out[..64].copy_from_slice(&h);
    out
}

/// J3 spec J5.3 (round-1 fix, spec review #3): Jolt applies the ELF's sections in section-header order, a later header's
/// bytes winning where two overlap, in the runtime image (`setup_program`: initial memory, fetched bytes, table)
/// and in the admission image (`decode_elf`: the decode sweep). Here the later header is at the lower address, so
/// address order would give the other bytes. A NOTE section is in the admission image only.
#[test]
fn sections_apply_in_header_order() {
    use binary_jolt::jolt_eei::Program;
    let json = br#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
        "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 4096}}"#;
    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // T1 at RAM + 8 (header first): addi s0, x0, 1; j .   T2 at RAM (header second): two NOPs, then addi s0, x0, 2
    // over T1's first word. Data A at D, then B at D - 4.
    let t1 = bytes(&[enc::addi(8, 0, 1), J_SELF]);
    let t2 = bytes(&[enc::NOP, enc::NOP, enc::addi(8, 0, 2)]);
    let d = RAM_START + 0x40;
    let sections = vec![
        (1, 6, RAM_START + 8, t1),
        (1, 6, RAM_START, t2),
        (1, 3, d, vec![0x11; 8]),
        (1, 3, d - 4, vec![0x22; 8]),
    ];
    let p = Program::new(&elf_sections(&sections, RAM_START), json).unwrap();
    let mem = p.image.byte_map();
    assert_eq!(&mem.range(RAM_START + 8..RAM_START + 12).map(|(_, &b)| b).collect::<Vec<_>>(), &enc::addi(8, 0, 2).to_le_bytes());
    assert_eq!(mem.range(d - 4..d + 8).map(|(_, &b)| b).collect::<Vec<_>>(), [[0x22; 8].as_slice(), &[0x11; 4]].concat());
    assert_eq!(p.image.code_words()[2], enc::addi(8, 0, 2));
    let mut m = p.machine(&Default::default()).unwrap();
    assert_eq!(m.run(&mut Unavailable, 100, None), Ok(()));
    assert_eq!(m.x[8], 2);
    assert_eq!(m.ram[((d - RAM_START) / 8) as usize], 0x1111_1111_2222_2222);
    assert!(p.image.is_sweep_start(RAM_START + 8) && !p.image.is_sweep_start(RAM_START + 10));
    // The NOTE's bytes are decoded (refused) but never loaded; with decodable bytes the run executes the text's.
    for (note, expect) in [(0x0000_2007u32, None), (enc::addi(8, 0, 9), Some(2))] {
        let mut s = sections.clone();
        s.push((7, 2, RAM_START + 8, bytes(&[note])));
        match (Program::new(&elf_sections(&s, RAM_START), json), expect) {
            (Err(e), None) => assert!(e.contains("Jolt refuses the ELF"), "{e}"),
            (Ok(p), Some(x8)) => {
                let mut m = p.machine(&Default::default()).unwrap();
                assert_eq!(m.run(&mut Unavailable, 100, None), Ok(()));
                assert_eq!(m.x[8], x8);
                let admission = p.image.admission_byte_map(&elf_sections(&s, RAM_START));
                let word = (0..4).fold(0u32, |v, i| v | (admission[&(RAM_START + 8 + i)] as u32) << (8 * i));
                assert_eq!(word, note);
            }
            (r, e) => panic!("{:?} {e:?}", r.map(|_| ())),
        }
    }
}

/// Jolt's instruction temporary vr40 (`jolt_eei::temps`) after single instructions, from the recipes: a jump with
/// rd = x0 leaves its link, a narrow load the doubleword it read, a narrow store the doubleword it wrote, a load with
/// rd = x0 its value, SLL the power of two, DIV the advised quotient; LD, SD and ADD leave it.
#[test]
fn vr40_follows_jolts_expansions() {
    let heap = layout().heap_start();
    let mut w = li(5, heap).to_vec();
    w.extend(li(6, 0x8765_4321));
    w.push(enc::sword(3, 0, 5, 6)); // sd x6, 0(x5): vr40 stays 0
    w.push(enc::iword(0x03, 2, 4, 7, 5)); // lw x7, 4(x5): vr40 = the doubleword
    w.push(enc::iword(0x03, 1, 2, 0, 5)); // lh x0, 2(x5): vr40 = the halfword, sign-extended
    w.push(enc::sword(0, 3, 5, 6)); // sb x6, 3(x5): vr40 = the merged doubleword
    w.push(enc::rword(1, 0, false, 8, 6, 6)); // sll x8, x6, x6: vr40 = 1 << (x6 & 63)
    w.push(enc::mword(MOp::Div, 9, 6, 0)); // div x9, x6, x0: vr40 = u64::MAX
    w.push(enc::rword(0, 0, false, 10, 6, 6)); // add: vr40 stays
    w.push(enc::jword(4, 0)); // j . + 4: vr40 = its link
    w.push(J_SELF);
    let (rom, l) = jolt_rom(&w);
    let mut m = machine(&rom, l, Device::default());
    let mut seen = Vec::new();
    while !m.stalled {
        m.step(&mut Unavailable).unwrap();
        seen.push(m.vr40);
    }
    let n = li(5, 0).len() * 2;
    assert_eq!(&seen[..n + 1], &vec![0; n + 1][..]);
    let dw = 0x8765_4321u64;
    let merged = (dw & !0xff00_0000) | 0x2100_0000;
    assert_eq!(
        &seen[n + 1..],
        &[dw, 0xffff_ffff_ffff_8765, merged, 1 << (dw & 63), u64::MAX, u64::MAX, at(w.len() - 1), at(w.len())]
    );
}

/// J3 spec J5.6 N8: an inline whose rs3 field is x0 runs with rs3 = vr40 (Jolt's materializer renames the rd slot
/// to the temporary), here set by an LW to the doubleword it reads; the call is counted as unprovable when its kind
/// reads rs3. The rows' and the advice's rs1 and rs2 are the registers'.
#[test]
fn an_inline_with_rs3_x0_reads_vr40() {
    let heap = layout().heap_start();
    let mut w = li(5, heap).to_vec();
    w.extend(li(6, heap + 0x40));
    w.push(enc::sword(3, 8, 5, 6)); // sd x6, 8(x5)
    w.push(enc::iword(0x03, 2, 12, 7, 5)); // lw x7, 12(x5): vr40 = heap + 0x40
    w.push((5 << 25) | (6 << 20) | (5 << 15) | 0x0b); // SECP256K1_MULQ x0, x5, x6 (reads rs3)
    w.push((6 << 20) | (5 << 15) | 0x0b); // SHA256 x0, x5, x6 (does not read rs3)
    w.push(J_SELF);
    struct Seen(Vec<[u64; 3]>);
    impl InlineBackend for Seen {
        fn call(&mut self, _: u64, _: u64, _: u32, ops: [u64; 3], temp: &mut u64, _: &mut dyn InlineMemory) -> Result<(), InlineError> {
            assert_eq!(*temp, ops[2]);
            self.0.push(ops);
            Ok(())
        }
        fn name(&self) -> &'static str {
            "seen"
        }
    }
    let (rom, l) = jolt_rom(&w);
    let mut m = machine(&rom, l, Device::default());
    let mut seen = Seen(Vec::new());
    assert_eq!(m.run(&mut seen, 100, None), Ok(()));
    assert_eq!(seen.0, vec![[heap, heap + 0x40, heap + 0x40]; 2]);
    assert_eq!((m.unprovable.rs3_x0_calls, m.unprovable.n8_calls), (2, 1));
    assert_eq!(m.unprovable.n9_calls, 0, "no image: N9 is not counted");
}

/// The per-step store journal (`Machine::stores`, the hook for J4x): after every step it lists exactly the doublewords
/// that changed (RAM and device, as a load sees them), ascending, with their old and new values; and the trace digest
/// rebuilt from the new PC, the changed registers and the journal equals `Machine::digest`, so a caller can rebuild
/// it without diffing RAM, and leave out vr40 (kind 1's digest).
#[test]
fn the_store_journal_is_the_digests_memory_term() {
    use binary_jolt::jolt_eei::machine::TraceDigest;
    let l = layout();
    let mut w = li(7, l.heap_start()).to_vec();
    w.extend(li(8, l.output_start));
    w.extend(li(9, l.panic));
    w.push(enc::addi(5, 0, 0x55));
    w.push(enc::sword(3, 0, 7, 5)); // SD: a heap doubleword changes
    w.push(enc::sword(3, 0, 7, 5)); // the same value again: stored, unchanged, not listed
    w.push(enc::sword(0, 9, 7, 5)); // SB into the next doubleword (vr40: the merged doubleword)
    w.push(enc::sword(1, 2, 8, 5)); // SH into the outputs
    w.push(enc::iword(0x03, 2, 0, 6, 7)); // LW: vr40 is the loaded doubleword
    w.push(enc::addi(6, 0, 1));
    w.push(enc::sword(0, 0, 9, 6)); // SB 1 to the panic word
    w.push(J_SELF);
    let (rom, layout) = jolt_rom(&w);
    let mut m = machine(&rom, layout.clone(), Device::default());
    // The doublewords from output_start to io_end as a load sees them, then RAM.
    let snapshot = |m: &Machine| -> Vec<(u64, u64)> {
        let dev = (layout.output_start..layout.io_end).step_by(8).map(|a| {
            let v = (0..8u64).fold(0u64, |acc, i| {
                let b = a + i;
                let byte = if (layout.panic..layout.termination).contains(&b) {
                    m.device.panic as u64
                } else if b >= layout.termination {
                    0
                } else {
                    m.device.outputs.get((b - layout.output_start) as usize).copied().unwrap_or(0) as u64
                };
                acc | byte << (8 * i)
            });
            (a, v)
        });
        dev.chain(m.ram.iter().enumerate().map(|(k, &v)| (RAM_START + 8 * k as u64, v))).collect()
    };
    let regs = |m: &Machine| -> [u64; 40] {
        std::array::from_fn(|i| match i {
            0..=30 => m.x[i + 1],
            31 | 32 => m.reservation[i - 31],
            33..=38 => m.csr[i - 33],
            _ => m.vr40,
        })
    };
    let (mut full, mut kind1) = (TraceDigest::default(), TraceDigest::default());
    let (mut before, mut r0) = (snapshot(&m), regs(&m));
    let (mut listed, mut vr40_moves) = (0, 0);
    while !m.stalled {
        m.step(&mut Unavailable).expect("the program runs");
        let after = snapshot(&m);
        let changed: Vec<(u64, u64, u64)> = before.iter().zip(&after).filter(|(x, y)| x.1 != y.1).map(|(x, y)| (x.0, x.1, y.1)).collect();
        let mut sorted = changed.clone();
        sorted.sort_unstable();
        assert_eq!(m.stores, sorted, "step {}: the journal is the changed doublewords, ascending", m.steps);
        listed += m.stores.len();
        let r1 = regs(&m);
        for d in [&mut full, &mut kind1] {
            d.absorb(m.pc);
        }
        for i in 0..40 {
            if r0[i] != r1[i] {
                full.absorb(TraceDigest::REGISTER | (i + 1) as u64);
                full.absorb(r1[i]);
                if i < 39 {
                    kind1.absorb(TraceDigest::REGISTER | (i + 1) as u64);
                    kind1.absorb(r1[i]);
                } else {
                    vr40_moves += 1;
                }
            }
        }
        for &(a, _, v) in &m.stores {
            for d in [&mut full, &mut kind1] {
                d.absorb(TraceDigest::MEMORY);
                d.absorb(a);
                d.absorb(v);
            }
        }
        assert_eq!(full, m.digest, "step {}: the digest rebuilt from the journal", m.steps);
        (before, r0) = (after, r1);
    }
    assert_eq!(listed, 4, "SD, SB, SH and the panic byte change one doubleword each; the repeated SD changes none");
    assert!(vr40_moves > 0 && kind1 != full, "vr40 moved, so the kind-1 digest differs from J2F's");
}
