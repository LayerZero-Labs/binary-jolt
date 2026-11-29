//! RV64M in M-extension (specs/binary-jolt/rv64m.md): decode to the M row, the spec's division
//! table, an independent u128/i128 oracle, the riscv-arch-test (ACT4) rv64i/M operand sets run
//! through the ROM and executor and proved and verified by the frontend in batched programs, and a
//! program using all 13 operations (rd = x0 included) proved end to end.
//!
//! The ACT4 test reads `third-party/riscv-arch-test/tests/rv64i/M/M-*-00.S` (or
//! `$RISCV_ARCH_TEST_DIR/tests/rv64i/M`). ACT4 sources carry operands but not results (Sail computes
//! those when the self-checking ELFs are generated), so results come from the oracle below.

use binary_jolt::exec::{self, Config, Cycle, Init, Isa};
use binary_jolt::rom::{self, enc, flag, MInst, MOp, Rom, RomRow};
use binary_jolt::{frontend, testkit, twist};
use std::path::PathBuf;

/// Independent oracle: the M chapter's definitions in 128-bit arithmetic (no wrapping or checked
/// 64-bit operations, unlike `MOp::eval`).
fn oracle(op: MOp, a: u64, b: u64) -> u64 {
    use MOp::*;
    let (ua, ub) = (a as u128, b as u128);
    let (sa, sb) = (a as i64 as i128, b as i64 as i128);
    // 32-bit operands for the W forms, as 128-bit values.
    let (ua32, ub32) = (ua & 0xffff_ffff, ub & 0xffff_ffff);
    let (sa32, sb32) = (a as u32 as i32 as i128, b as u32 as i32 as i128);
    let low64 = |x: i128| x as u128 as u64;
    let sext32 = |x: i128| (x as u128 as u32) as i32 as i64 as u64;
    match op {
        Mul => low64((ua * ub) as i128),
        Mulh => low64((sa * sb) >> 64),
        Mulhsu => low64((sa * ub as i128) >> 64),
        Mulhu => low64(((ua * ub) >> 64) as i128),
        // i128 division cannot overflow on 64-bit operands; truncating 2^63 gives -2^63.
        Div => if sb == 0 { low64(-1) } else { low64(sa / sb) },
        Divu => if ub == 0 { u64::MAX } else { (ua / ub) as u64 },
        Rem => if sb == 0 { a } else { low64(sa % sb) },
        Remu => if ub == 0 { a } else { (ua % ub) as u64 },
        Mulw => sext32((ua32 * ub32) as i128),
        Divw => if sb32 == 0 { u64::MAX } else { sext32(sa32 / sb32) },
        Divuw => if ub32 == 0 { u64::MAX } else { sext32((ua32 / ub32) as i128) },
        Remw => if sb32 == 0 { sext32(sa32) } else { sext32(sa32 % sb32) },
        Remuw => if ub32 == 0 { sext32(ua32 as i128) } else { sext32((ua32 % ub32) as i128) },
    }
}

/// Run `words` from the EEI state with `regs` overriding registers (x0 stays 0), `cycles` cycles, on
/// the table of `isa` (the RV64IMAC protocol: the halfword table; `Isa::Rv64im`/`Rv64i`: the BitZ word-table oracle).
fn run(words: &[u32], regs: &[(usize, u64)], cycles: usize, isa: Isa) -> exec::Trace {
    let mut init = Init::default();
    for &(r, v) in regs {
        if r != 0 {
            init.registers[r] = v;
        }
    }
    let config = Config { log_ram_words: 10, isa };
    exec::run_with(&isa.rom(words).expect("image"), cycles, &init, config).expect("satisfiable")
}

const EDGES: [u64; 16] = [
    0,
    1,
    2,
    3,
    u64::MAX,
    u64::MAX - 1,
    i64::MIN as u64,
    i64::MAX as u64,
    (i64::MIN as u64) + 1,
    0xffff_ffff,
    0x8000_0000,
    0x7fff_ffff,
    0xffff_ffff_8000_0000,
    0x1_0000_0000,
    0x1_ffff_ffff,
    0xdead_beef_0bad_f00d,
];

#[test]
fn every_m_encoding_decodes_to_its_m_row() {
    let mut rng = binary_jolt::protocol::TestRng(0x6d);
    for (k, op) in MOp::ALL.into_iter().enumerate() {
        assert_eq!(op as usize, k);
        for _ in 0..64 {
            let (rd, rs1, rs2) = ((rng.next_u64() % 32) as u32, (rng.next_u64() % 32) as u32, (rng.next_u64() % 32) as u32);
            let w = enc::mword(op, rd, rs1, rs2);
            assert_eq!(MOp::decode(w), Some(op), "{} {w:#010x}", op.name());
            // The binary-jolt decode (microcode.decode) still calls it illegal.
            assert_eq!(rom::decode(w).op, None);
            let pc = 4 * (rng.next_u64() % (1 << 14)) as u32;
            let row = rom::compile(w, pc);
            assert_eq!(row.m, Some(MInst { op, rd: rd as u8, rs1: rs1 as u8, rs2: rs2 as u8 }));
            // rv64m.md M2: the M row (ports swapped, imm = 2^64 - 1, mop = e_op unless rd = x0); the
            // base row of the same word is the illegal-instruction row.
            assert_eq!(row, rom::m_row(MInst { op, rd: rd as u8, rs1: rs1 as u8, rs2: rs2 as u8 }, pc));
            assert_eq!((row.ra1, row.ra2, row.wd, row.imm, row.mode), (rs2 as u8, rs1 as u8, rd as u8, u64::MAX, 0));
            assert_eq!(row.mop, if rd != 0 { 1 << op.mop_bit() } else { 0 });
            assert!(!row.has(flag::STRAP) && row.has(flag::USE_IMM) && row.scause == 0);
            let base_ref = rom::compile_base(w, pc);
            assert_eq!(RomRow { m: None, ..base_ref }, rom::compile_base(0, pc));
            assert!(base_ref.has(flag::STRAP) && base_ref.scause == 2);
        }
    }
    // Reserved OP-32 funct7 = 1 encodings stay plain illegal words.
    for f3 in 1..4 {
        let w = enc::rword(f3, 1, true, 5, 6, 7);
        assert_eq!(MOp::decode(w), None);
        assert_eq!(rom::compile(w, 0).m, None);
    }
    // No overlap with RV64I, and only funct7 = 1 under OP/OP-32 decodes, over random words.
    let majors = [0x37, 0x17, 0x6f, 0x67, 0x63, 0x03, 0x23, 0x13, 0x33, 0x1b, 0x3b, 0x0f, 0x73];
    let mut m_words = 0;
    for k in 0..200_000u32 {
        let r = rng.next_u64() as u32;
        let mut w = (r & !0x7f) | majors[k as usize % majors.len()];
        if k % 3 == 0 {
            w = (w & 0x01ff_ffff) | (1 << 25);
        }
        let m = MOp::decode(w);
        let expect = w >> 25 == 1 && (w & 0x7f == 0x33 || (w & 0x7f == 0x3b && !(1..4).contains(&((w >> 12) & 7))));
        assert_eq!(m.is_some(), expect, "{w:#010x}");
        if m.is_some() {
            m_words += 1;
            assert_eq!(rom::decode(w).op, None, "{w:#010x} is both RV64I and RV64M");
        }
        assert_eq!(rom::compile(w, 0).m.map(|i| i.op), m);
    }
    assert!(m_words > 5_000, "{m_words}");
    // Names (the census and error messages use them).
    let names: Vec<&str> = MOp::ALL.iter().map(|o| o.name()).collect();
    assert_eq!(
        names,
        ["MUL", "MULH", "MULHSU", "MULHU", "DIV", "DIVU", "REM", "REMU", "MULW", "DIVW", "DIVUW", "REMW", "REMUW"]
    );
}

/// Unprivileged ISA 20240411, M chapter, table "Semantics for division by zero and division
/// overflow" (L = 64 for DIV/DIVU/REM/REMU, L = 32 sign-extended for the W forms), and worked
/// MUL* cases.
#[test]
fn spec_division_by_zero_and_overflow_table() {
    use MOp::*;
    let min64 = i64::MIN as u64;
    let neg1 = u64::MAX;
    for x in EDGES.into_iter().chain([42, 0x1234_5678_9abc_def0]) {
        // Division by zero: quotient all ones, remainder the dividend.
        assert_eq!(Div.eval(x, 0), neg1);
        assert_eq!(Divu.eval(x, 0), u64::MAX);
        assert_eq!(Rem.eval(x, 0), x);
        assert_eq!(Remu.eval(x, 0), x);
        // W forms: on the low 32 bits, results sign-extended from bit 31; the upper rs2 bits are
        // ignored, so 0xffffffff_00000000 is a zero divisor.
        for zero in [0, 0xffff_ffff_0000_0000] {
            assert_eq!(Divw.eval(x, zero), neg1);
            assert_eq!(Divuw.eval(x, zero), neg1);
            assert_eq!(Remw.eval(x, zero), x as u32 as i32 as i64 as u64);
            assert_eq!(Remuw.eval(x, zero), x as u32 as i32 as i64 as u64);
        }
    }
    // Signed overflow: -2^(L-1) / -1.
    assert_eq!(Div.eval(min64, neg1), min64);
    assert_eq!(Rem.eval(min64, neg1), 0);
    assert_eq!(Divw.eval(0x8000_0000, neg1), 0xffff_ffff_8000_0000);
    assert_eq!(Divw.eval(0x1234_5678_8000_0000, 0xffff_ffff), 0xffff_ffff_8000_0000);
    assert_eq!(Remw.eval(0x8000_0000, neg1), 0);
    // Unsigned forms never overflow.
    assert_eq!(Divu.eval(min64, neg1), 0);
    assert_eq!(Remu.eval(min64, neg1), min64);
    assert_eq!(Divuw.eval(0x8000_0000, 0xffff_ffff), 0);
    assert_eq!(Remuw.eval(0x8000_0000, 0xffff_ffff), 0xffff_ffff_8000_0000);
    // Truncating division: the remainder takes the dividend's sign.
    assert_eq!(Div.eval(-7i64 as u64, 2), -3i64 as u64);
    assert_eq!(Rem.eval(-7i64 as u64, 2), -1i64 as u64);
    assert_eq!(Rem.eval(7, -2i64 as u64), 1);
    assert_eq!(Divw.eval(-7i64 as u64, 2), -3i64 as u64);
    assert_eq!(Remw.eval(-7i64 as u64, 2), -1i64 as u64);
    assert_eq!(Divuw.eval(-7i64 as u64, 2), 0x7fff_fffc);
    // MUL family.
    assert_eq!(Mul.eval(neg1, neg1), 1);
    assert_eq!(Mulh.eval(neg1, neg1), 0);
    assert_eq!(Mulhu.eval(neg1, neg1), neg1 - 1);
    assert_eq!(Mulhsu.eval(neg1, neg1), neg1, "(-1) * (2^64 - 1) = -(2^64 - 1)");
    assert_eq!(Mulhsu.eval(1, neg1), 0);
    assert_eq!(Mulh.eval(min64, min64), 1 << 62);
    assert_eq!(Mulhsu.eval(min64, neg1), 1 << 63, "-2^63 * (2^64 - 1) = -2^127 + 2^63");
    assert_eq!(Mulhu.eval(1 << 63, 4), 2);
    assert_eq!(Mulw.eval(0x7fff_ffff, 2), -2i64 as u64);
    assert_eq!(Mulw.eval(0xabcd_0000_0001_0000, 0x1234_0000_0001_0000), 0);
    assert_eq!(Mulw.eval(0xffff_ffff_0000_0003, 0x5555_5555), 0xffff_ffff_ffff_ffff);
}

#[test]
fn eval_matches_the_128_bit_oracle() {
    let mut rng = binary_jolt::protocol::TestRng(0x0dd);
    let operand = |rng: &mut binary_jolt::protocol::TestRng| -> u64 {
        let r = rng.next_u64();
        match r % 8 {
            0 => EDGES[(r >> 8) as usize % EDGES.len()],
            1 => (r >> 8) % 17,
            2 => (r as i64 >> ((r >> 3) % 64)) as u64,
            3 => (r >> 8) as u32 as i32 as i64 as u64,
            _ => rng.next_u64(),
        }
    };
    for op in MOp::ALL {
        for &a in &EDGES {
            for &b in &EDGES {
                assert_eq!(op.eval(a, b), oracle(op, a, b), "{} {a:#x} {b:#x}", op.name());
            }
        }
        for _ in 0..200_000 {
            let (a, b) = (operand(&mut rng), operand(&mut rng));
            assert_eq!(op.eval(a, b), oracle(op, a, b), "{} {a:#x} {b:#x}", op.name());
        }
    }
}

/// One ACT4 test case: `op rd, rs1, rs2` with the loaded register values.
struct ActCase {
    rd: u32,
    rs1: u32,
    rs2: u32,
    loads: Vec<(u32, u64)>,
}

fn reg(s: &str) -> u32 {
    s.trim().trim_end_matches(',').strip_prefix('x').and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("register {s}"))
}

/// Parse `RVTEST_TESTDATA_LOAD_INT(..) # load rsK: xN = 0x..` lines and the `op xD, xA, xB`
/// line of every test case.
fn act_cases(source: &str, mnemonic: &str) -> Vec<ActCase> {
    let mut out = Vec::new();
    let mut loads = Vec::new();
    for line in source.lines() {
        let line = line.trim();
        if let Some((_, rest)) = line.split_once("# load rs") {
            let (_, assign) = rest.split_once(": ").expect("load comment");
            let (r, v) = assign.split_once(" = ").expect("load value");
            loads.push((reg(r), u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).expect("hex value")));
        } else if let Some(ops) = line.strip_prefix(&format!("{mnemonic} ")) {
            let ops = ops.split('#').next().unwrap();
            let r: Vec<u32> = ops.split(',').map(reg).collect();
            assert_eq!(r.len(), 3, "{line}");
            out.push(ActCase { rd: r[0], rs1: r[1], rs2: r[2], loads: std::mem::take(&mut loads) });
        }
    }
    out
}

fn act_dir() -> Option<PathBuf> {
    let root = std::env::var_os("RISCV_ARCH_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../third-party/riscv-arch-test")));
    let dir = root.join("tests/rv64i/M");
    // BINARY_JOLT_REQUIRE_ACT=1: the sources must be present (the ACT4 tests may not skip).
    assert!(dir.is_dir() || std::env::var_os("BINARY_JOLT_REQUIRE_ACT").is_none(), "BINARY_JOLT_REQUIRE_ACT is set but {} is missing", dir.display());
    dir.is_dir().then_some(dir)
}

#[test]
fn act4_rv64im_operands_through_rom_and_executor() {
    let Some(dir) = act_dir() else {
        eprintln!("SKIPPED: riscv-arch-test rv64i/M sources not found (set RISCV_ARCH_TEST_DIR)");
        return;
    };
    let mut total = 0;
    for op in MOp::ALL {
        let mnemonic = op.name().to_lowercase();
        let path = dir.join(format!("M-{mnemonic}-00.S"));
        let source = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let cases = act_cases(&source, &mnemonic);
        assert_eq!(cases.len(), 512, "{}", path.display());
        for (k, c) in cases.iter().enumerate() {
            let mut regs = [0u64; 32];
            for &(r, v) in &c.loads {
                regs[r as usize] = v;
            }
            regs[0] = 0;
            let regs_list: Vec<(usize, u64)> = (1..32).map(|r| (r, regs[r])).collect();
            let t = run(&[enc::mword(op, c.rd, c.rs1, c.rs2), enc::EBREAK], &regs_list, 4, Isa::Rv64imac);
            let want = if c.rd == 0 { 0 } else { oracle(op, regs[c.rs1 as usize], regs[c.rs2 as usize]) };
            let ctx = || format!("{} case {k}: x{} <- x{}, x{}", path.display(), c.rd, c.rs1, c.rs2);
            assert_eq!(t.machine.regs[c.rd as usize], want, "{}", ctx());
            assert_eq!(t.machine.regs[c.rd as usize], if c.rd == 0 { 0 } else { op.eval(regs[c.rs1 as usize], regs[c.rs2 as usize]) });
            // Every other register is unchanged, and the program halts on EBREAK.
            for r in (1..32).filter(|&r| r != c.rd as usize) {
                assert_eq!(t.machine.regs[r], regs[r], "{}: x{r} clobbered", ctx());
            }
            let c0 = &t.cycles[0];
            assert!(c0.normal() && !c0.memory_access() && c0.next_pc == 4, "{}", ctx());
            assert!(t.machine.halt && t.machine.cause == 3, "{}", ctx());
        }
        total += cases.len();
    }
    assert_eq!(total, 13 * 512);
    eprintln!("ACT4 rv64i/M: {total} operand cases from {} agree with the oracle", dir.display());
}

const A: i64 = 0xfedc_ba98_7654_3210u64 as i64;
const B: i64 = -12345;

/// Every M operation in one program on x5 = A, x6 = B: a0 accumulates the results.
fn m_program() -> (Vec<u32>, u64) {
    use enc::*;
    let (a, b) = (A, B);
    let mut w = vec![];
    // x5 = a, x6 = b (LUI/ADDI chains through x7).
    let load = |w: &mut Vec<u32>, rd: u32, v: i64| {
        w.push(addi(rd, 0, 0));
        for k in (0..64).step_by(8).rev() {
            w.push(iword(0x13, 1, 8, rd, rd)); // slli rd, rd, 8
            w.push(iword(0x13, 6, ((v >> k) & 0xff) as i32, rd, rd)); // ori rd, rd, byte
        }
    };
    load(&mut w, 5, a);
    load(&mut w, 6, b);
    w.push(addi(10, 0, 0));
    let mut want = 0u64;
    for op in MOp::ALL {
        w.push(mword(op, 7, 5, 6));
        w.push(rword(4, 0, false, 10, 10, 7)); // xor a0, a0, x7
        w.push(iword(0x13, 1, 1, 10, 10)); // slli a0, a0, 1
        want = (want ^ op.eval(a as u64, b as u64)) << 1;
    }
    // rd = x0 discards the result.
    w.push(mword(MOp::Mul, 0, 5, 6));
    w.push(EBREAK);
    (w, want)
}

#[test]
fn m_words_execute_with_swapped_ports_under_both_isa_values() {
    let (words, want) = m_program();
    for isa in [Isa::Rv64imac, Isa::Rv64im, Isa::Rv64i] {
        let t = run(&words, &[], 512, isa);
        assert!(t.machine.halt && t.machine.cause == 3);
        assert_eq!(t.public_output, want);
        assert_eq!(t.machine.regs[0], 0);
        let m_cycles: Vec<&Cycle> = t.cycles.iter().filter(|c| c.active() && MOp::decode(words[c.pc as usize / 4]).is_some()).collect();
        assert_eq!(m_cycles.len(), 14);
        for c in &m_cycles {
            let inst = rom::compile(words[c.pc as usize / 4], 0).m.unwrap();
            // M2: ra1 = rs2, ra2 = rs1, so rv1 = y = reg[rs2] and rv2 = x = reg[rs1].
            assert_eq!((c.ra1, c.ra2, c.rv1, c.rv2), (6, 5, B as u64, A as u64));
            assert_eq!((inst.rs1, inst.rs2), (5, 6));
            assert_eq!(c.wa, inst.rd);
            assert_eq!(c.wv, if inst.rd == 0 { 0 } else { inst.op.eval(c.rv2, c.rv1) });
            assert!(c.normal() && !c.memory_access() && !c.halt() && !c.next_halt());
            assert_eq!(c.next_pc, c.pc + 4);
            // The adder computes y + (2^64 - 1) = y - 1 (M3 item 6): offset is its low bits.
            assert_eq!((c.inc_ram, c.ramaddr, c.rx, c.ly, c.offset as u64, c.causes), (0, 0, 0, 0, (B as u64).wrapping_sub(1) & 7, 0));
        }
    }
    // The word-table oracle: a misaligned or halted machine never executes an M row.
    let mut m = exec::Machine::new(&Init::default(), 10).unwrap();
    m.pc = 2;
    let rom = Rom::new(&[enc::mword(MOp::Mul, 1, 2, 2)]);
    let c = m.step_rv64im(rom.rows()).unwrap();
    assert!(!c.active() && c.next_halt() && c.next_cause() == 0);
    let halted = m.clone();
    let c = m.step_rv64im(rom.rows()).unwrap();
    assert!(c.halt() && (m.pc, m.halt, m.cause, m.regs) == (halted.pc, halted.halt, halted.cause, halted.regs));
    // the RV64IMAC protocol: pc = 2 executes the parcel there (the M word's upper half, here the zero-extended
    // compressed parcel 0x0220); a halted machine at the M row executes nothing.
    let rom = Rom::rv64imc(&[enc::mword(MOp::Mul, 1, 2, 2)]).unwrap();
    let mut m = exec::Machine::new(&Init::default(), 10).unwrap();
    m.halt = true;
    m.cause = 3;
    let halted = m.clone();
    let c = m.step_rv64imac(rom.rows()).unwrap();
    assert!(c.halt() && !c.active() && rom.row(c.fetch as usize).m.is_some());
    assert!((c.wa, c.wv, c.inc_reg) == (0, 0, 0) && (m.pc, m.halt, m.cause, m.regs) == (halted.pc, halted.halt, halted.cause, halted.regs));
}

#[test]
fn m_word_at_the_image_end_leaves_the_image() {
    let mut words = vec![enc::NOP; rom::ROM_WORDS];
    let last = rom::ROM_WORDS - 1;
    words[0] = enc::jword(4 * last as i32, 0);
    words[last] = enc::mword(MOp::Mul, 1, 2, 2);
    let r = exec::run_with(&Rom::rv64imc(&words).unwrap(), 4, &Init::default(), Config::default());
    assert!(matches!(r, Err(exec::ExecError::Unsatisfiable { cycle: 1, reason: exec::Unsat::TransferOutsideImage })));
}

/// Prove and verify a program with the frontend (no PCS); returns the verified public output.
fn prove_verify(words: &[u32], n: usize, l: Option<usize>) -> u64 {
    let f = testkit::fixture_words_l(n, words.to_vec(), l);
    let last = f.trace.cycles.last().unwrap();
    assert!(last.halt() && last.cause() == 3, "the program halts on EBREAK within 2^{n} cycles");
    assert!(binary_jolt::mtable::violations(&f.mcircuit, &f.mplanes).is_empty());
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let words = f.pack(&private);
    let wit = frontend::Witness { stages: f.stages(&private), words: &words };
    let public = f.public(&pm);
    let mut p = binary_jolt::protocol::jt::prover(b"rv64m");
    let claim = frontend::prove(&mut p, &public, &wit).expect("prove");
    let narg = p.narg().to_vec();
    let mut v = binary_jolt::protocol::jt::verifier(b"rv64m", &narg);
    assert_eq!(frontend::verify(&mut v, &public).expect("verify"), claim);
    v.finish().unwrap();
    // A wrong public output is rejected.
    let bad = frontend::Public { public_output: public.public_output ^ 1, ..f.public(&pm) };
    let mut v = binary_jolt::protocol::jt::verifier(b"rv64m", &narg);
    assert!(frontend::verify(&mut v, &bad).is_err());
    f.trace.public_output
}

#[test]
fn the_all_ops_program_proves_and_verifies() {
    let (words, want) = m_program();
    assert_eq!(prove_verify(&words, 10, None), want);
    // l = n - 1 (the largest admitted table) and the floor l = 8.
    assert_eq!(prove_verify(&words, 10, Some(9)), want);
    assert_eq!(prove_verify(&words, 9, Some(8)), want);
}

/// ROM specialization: images whose op set is a proper subset prove and verify with the M circuit
/// of their own op set, and an image whose only M word writes x0 has no op set and no M block.
#[test]
fn op_subset_images_prove_and_verify() {
    use MOp::*;
    let subsets: [&[MOp]; 7] =
        [&[Mul, Mulhu], &[Divu, Remu, Mulw], &[Mulh, Remw], &[Mulw], &[Div], &[Mulhsu, Divuw, Rem], &[Divw, Remuw, Mul]];
    for ops in subsets {
        let mut w = Vec::new();
        load64(&mut w, 5, A as u64);
        load64(&mut w, 6, B as u64);
        w.push(enc::addi(10, 0, 0));
        let mut want = 0u64;
        for &op in ops {
            w.push(enc::mword(op, 7, 5, 6));
            w.push(enc::rword(4, 0, false, 10, 10, 7)); // xor a0, a0, x7
            w.push(enc::iword(0x13, 1, 1, 10, 10)); // slli a0, a0, 1
            want = (want ^ op.eval(A as u64, B as u64)) << 1;
        }
        w.push(enc::EBREAK);
        let mask = ops.iter().fold(0u16, |a, op| a | 1 << op.mop_bit());
        assert_eq!(Rom::rv64imc(&w).unwrap().m_ops(), mask);
        let f = testkit::fixture_words(9, w.clone());
        assert_eq!((f.mcircuit.m_ops, f.l), (Some(mask), binary_jolt::mtable::L_MIN));
        assert_eq!(prove_verify(&w, 9, None), want, "{ops:?}");
    }
    let w = vec![enc::addi(5, 0, 6), enc::addi(6, 0, 7), enc::mword(Mul, 0, 5, 6), enc::addi(10, 0, 5), enc::EBREAK];
    assert_eq!(Rom::rv64imc(&w).unwrap().m_ops(), 0);
    assert_eq!(testkit::fixture_words(9, w.clone()).l, binary_jolt::mtable::NO_TABLE);
    assert_eq!(prove_verify(&w, 9, None), 5);
}

/// x_rd <- v in 17 instructions touching only rd.
fn load64(w: &mut Vec<u32>, rd: u32, v: u64) {
    w.push(enc::addi(rd, 0, 0));
    for k in (0..64).step_by(8).rev() {
        w.push(enc::iword(0x13, 1, 8, rd, rd));
        w.push(enc::iword(0x13, 6, ((v >> k) & 0xff) as i32, rd, rd));
    }
}

/// ACT4 rv64i/M (M14 "honest proofs"): all 13 x 512 operand cases, each `op rd, rs1, rs2` after
/// loading its operands, the result folded into a word in RAM (acc = 2 acc ^ rd, through two
/// registers other than rd), batched 256 cases per program and proved and verified; the verified
/// public output is the fold of the oracle's results.
#[test]
fn act4_rv64im_cases_prove_and_verify() {
    let Some(dir) = act_dir() else {
        eprintln!("SKIPPED: riscv-arch-test rv64i/M sources not found (set RISCV_ARCH_TEST_DIR)");
        return;
    };
    let mut total = 0;
    for op in MOp::ALL {
        let mnemonic = op.name().to_lowercase();
        let source = std::fs::read_to_string(dir.join(format!("M-{mnemonic}-00.S"))).unwrap();
        let cases = act_cases(&source, &mnemonic);
        assert_eq!(cases.len(), 512);
        for batch in cases.chunks(256) {
            let mut w = Vec::new();
            let mut acc = 0u64;
            for c in batch {
                let mut regs = [0u64; 32];
                for &(r, v) in &c.loads {
                    regs[r as usize] = v;
                }
                regs[0] = 0;
                let (x, y) = (regs[c.rs1 as usize], regs[c.rs2 as usize]);
                if c.rs1 != 0 {
                    load64(&mut w, c.rs1, x);
                }
                if c.rs2 != 0 && c.rs2 != c.rs1 {
                    load64(&mut w, c.rs2, y);
                }
                w.push(enc::mword(op, c.rd, c.rs1, c.rs2));
                let result = if c.rd == 0 { 0 } else { oracle(op, x, y) };
                acc = (acc << 1) ^ result;
                let (p, q) = {
                    let mut free = (1..32u32).filter(|&r| r != c.rd);
                    (free.next().unwrap(), free.next().unwrap())
                };
                w.push(enc::lui(p, 0x40));
                w.push(enc::iword(0x03, 3, 0, q, p)); // ld q, 0(p)
                w.push(enc::iword(0x13, 1, 1, q, q)); // slli q, q, 1
                w.push(enc::rword(4, 0, false, q, q, c.rd)); // xor q, q, rd
                w.push(enc::sword(3, 0, p, q)); // sd q, 0(p)
            }
            w.push(enc::lui(1, 0x40));
            w.push(enc::iword(0x03, 3, 0, 10, 1)); // ld a0, 0(x1)
            w.push(enc::EBREAK);
            assert!(w.len() <= rom::ROM_WORDS);
            let n = (w.len() + 16).next_power_of_two().trailing_zeros() as usize;
            assert_eq!(prove_verify(&w, n, None), acc, "{mnemonic}");
            total += batch.len();
        }
    }
    assert_eq!(total, 13 * 512);
    eprintln!("ACT4 rv64i/M: {total} cases proved and verified");
}
