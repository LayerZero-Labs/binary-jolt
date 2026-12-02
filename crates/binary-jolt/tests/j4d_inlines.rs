//! J4d: Jolt's inlines and the 0x5B virtual rows in Jolt (specs/binary-jolt/jolt/J11-inlines.md,
//! J12-virtual.md), checked here against:
//! - the pinned template data and the spec's table T0 (row counts, classes, S2, R1/R2);
//! - Jolt's tracer at the pin (`jolt_eei::reference`) on the 14 kinds the external guest programs use: honest calls
//!   give the tracer's RAM, and calls the tracer aborts are unsatisfiable;
//! - an independent interpreter of C rows written below (binary-jolt's row semantics, not Jolt's code).
//!
//! A lockstep oracle for all 27 kinds and the relational attacks are external (not part of this release).

use binary_jolt::zkvm::jolt_eei::layout::MemConfig;
use binary_jolt::zkvm::jolt_eei::reference::{minimal_elf, Reference};
use binary_jolt::zkvm::jolt_eei::Fixture;
use binary_jolt::zkvm::prover::templates::inlines::{
    self as inl, check_premises, glv, lookup, templates, AluOp, Br, CRow, Class, Lookup, MOp, NonLive, Reg, ShiftKind, Src,
};
use binary_jolt::zkvm::prover::templates::virt;
use std::collections::{BTreeMap, VecDeque};

// ---------------------------------------------------------------------------------------------------------------
// An independent interpreter of C rows (binary-jolt's row semantics: RV64IMAC rows, J11.4 modes, J12.2 assertions).
// ---------------------------------------------------------------------------------------------------------------

const RAM_LO: u64 = 0x8000_0000;
const RAM_HI: u64 = 0x8010_0000;

#[derive(Debug, PartialEq, Eq)]
enum Unsat {
    Assert(usize),
    Memory(usize, u64),
}

struct St {
    x: [u64; 128],
    mem: BTreeMap<u64, u64>,
    advice: VecDeque<u64>,
}

fn sext32(v: u32) -> u64 {
    v as i32 as i64 as u64
}

fn rev8w(v: u64) -> u64 {
    ((v as u32).swap_bytes() as u64) | (((v >> 32) as u32).swap_bytes() as u64) << 32
}

fn cell(r: Reg) -> usize {
    match r {
        Reg::X(c) => c as usize,
        other => panic!("uninstantiated operand {other:?}"),
    }
}

fn run(rows: &[CRow], st: &mut St) -> Result<(), Unsat> {
    for (i, row) in rows.iter().enumerate() {
        let x = st.x;
        let v = |s: Src| match s {
            Src::Reg(r) => x[cell(r)],
            Src::Imm(k) => k,
        };
        let mut wr = |r: Reg, val: u64| {
            if cell(r) != 0 {
                st.x[cell(r)] = val;
            }
        };
        match *row {
            CRow::Alu { op, rd, rs1, src } => {
                let (a, b) = (x[cell(rs1)], v(src));
                wr(
                    rd,
                    match op {
                        AluOp::Add => a.wrapping_add(b),
                        AluOp::Sub => a.wrapping_sub(b),
                        AluOp::Xor => a ^ b,
                        AluOp::Or => a | b,
                        AluOp::And => a & b,
                        AluOp::Andn => a & !b,
                        AluOp::Sltu => (a < b) as u64,
                        AluOp::Addw => sext32(a.wrapping_add(b) as u32),
                        AluOp::Subw => sext32(a.wrapping_sub(b) as u32),
                    },
                );
            }
            CRow::Imm { rd, value } => wr(rd, value),
            CRow::Shift { kind, rd, rs1, xr, amount } => {
                let a = x[cell(rs1)] ^ xr.map_or(0, |r| x[cell(r)]);
                let s = amount as u32 & 63;
                wr(
                    rd,
                    match kind {
                        ShiftKind::Sll => a << s,
                        ShiftKind::Srl => a >> s,
                        ShiftKind::Sra => ((a as i64) >> s) as u64,
                        ShiftKind::Srlw => sext32((a as u32) >> s),
                        ShiftKind::Rotr => a.rotate_right(s),
                        ShiftKind::RotrwRev if s < 32 => (a as u32).rotate_right(s) as u64,
                        ShiftKind::RotrwRev => rev8w(a),
                    },
                );
            }
            CRow::Mul { op, rd, rs1, rs2 } => {
                let (a, b) = (x[cell(rs1)], x[cell(rs2)]);
                wr(
                    rd,
                    match op {
                        MOp::Mul => a.wrapping_mul(b),
                        MOp::Mulhu => ((a as u128 * b as u128) >> 64) as u64,
                        MOp::Mulw => sext32((a as u32).wrapping_mul(b as u32)),
                    },
                );
            }
            CRow::Load { bytes, rd, base, off } => {
                let ea = x[cell(base)].wrapping_add(off);
                if ea % bytes as u64 != 0 || !(RAM_LO..RAM_HI).contains(&ea) {
                    return Err(Unsat::Memory(i, ea));
                }
                let w = st.mem.get(&(ea & !7)).copied().unwrap_or(0);
                wr(rd, if bytes == 8 { w } else { sext32((w >> (8 * (ea & 4))) as u32) });
            }
            CRow::Store { base, src, off } => {
                let ea = x[cell(base)].wrapping_add(off);
                if ea % 8 != 0 || !(RAM_LO..RAM_HI).contains(&ea) {
                    return Err(Unsat::Memory(i, ea));
                }
                st.mem.insert(ea, x[cell(src)]);
            }
            CRow::Advice { rd } => {
                let a = st.advice.pop_front().unwrap_or(0);
                wr(rd, a);
            }
            CRow::Nop => {}
            CRow::Assert { br, a, b } => {
                let (p, q) = (x[cell(a)], v(b));
                let taken = match br {
                    Br::Ne => p != q,
                    Br::Eq => p == q,
                    Br::Ltu => p < q,
                    Br::Geu => p >= q,
                };
                if taken {
                    return Err(Unsat::Assert(i));
                }
            }
        }
    }
    Ok(())
}

/// splitmix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// T0, S2, R1/R2, dispatch.
// ---------------------------------------------------------------------------------------------------------------

/// J11.1 T0: (name, Jolt rows, resets, binary-jolt rows, class).
const T0: [(&str, usize, usize, usize, Class); 27] = [
    ("SHA256_INLINE", 1900, 36, 1864, Class::Hash),
    ("SHA256_INIT_INLINE", 1864, 28, 1836, Class::Hash),
    ("KECCAK256_INLINE", 3087, 37, 3170, Class::Hash),
    ("KECCAK256_ABSORB_PERMUTE_INLINE", 3121, 37, 3204, Class::Hash),
    ("BLAKE2_INLINE", 1067, 40, 1027, Class::Hash),
    ("BLAKE3_INLINE", 648, 32, 616, Class::Hash),
    ("BLAKE3_KEYED64_INLINE", 646, 32, 614, Class::Hash),
    ("BIGINT256_MUL_INLINE", 141, 11, 130, Class::Integer),
    ("SECP256K1_MULQ", 186, 16, 191, Class::Strict),
    ("SECP256K1_SQUAREQ", 167, 13, 175, Class::Strict),
    ("SECP256K1_DIVQ", 194, 16, 232, Class::Strict),
    ("SECP256K1_MULR", 232, 17, 236, Class::Strict),
    ("SECP256K1_SQUARER", 213, 14, 220, Class::Strict),
    ("SECP256K1_DIVR", 240, 17, 277, Class::Strict),
    ("SECP256K1_GLVR_ADV", 13, 1, 1039, Class::Pinned),
    ("GRUMPKIN_DIVQ_ADV", 9, 1, 16, Class::SdkChecked),
    ("GRUMPKIN_DIVR_ADV", 9, 1, 16, Class::SdkChecked),
    ("GRUMPKIN_GLVR_ADV", 13, 1, 16, Class::SdkChecked),
    ("P256_MULQ", 264, 18, 267, Class::Strict),
    ("P256_SQUAREQ", 245, 15, 251, Class::Strict),
    ("P256_DIVQ", 272, 18, 308, Class::Strict),
    ("P256_MULR", 252, 18, 255, Class::Strict),
    ("P256_SQUARER", 233, 15, 239, Class::Strict),
    ("P256_DIVR", 260, 18, 296, Class::Strict),
    ("P256_FAKE_GLV_ADV", 29, 1, 40, Class::SdkChecked),
    ("NTT64_I32_FORWARD", 3407, 74, 3205, Class::Integer),
    ("NTT64_I32_POINTWISE_DOT6", 3363, 52, 3311, Class::Integer),
];

#[test]
fn templates_match_t0() {
    let ts = templates().expect("the pinned templates build and pass their premises");
    assert_eq!(ts.len(), 27);
    for (name, jolt, resets, rows, class) in T0 {
        let t = ts.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!((t.jolt_rows, t.resets, t.rows.len(), t.class), (jolt, resets, rows, class), "{name}");
        assert_eq!(t.rows.len(), t.origin.len());
        assert!(check_premises(t).is_ok());
    }
    // S2 (J11.2): 19 kinds read x12.
    let rs3: Vec<&str> = ts.iter().filter(|t| t.reads_rs3).map(|t| t.name.as_str()).collect();
    assert_eq!(rs3.len(), 19, "{rs3:?}");
    // R2: only BLAKE3_KEYED64 reads never-written inline cells (x60, x61).
    for t in ts {
        assert_eq!(t.zero_reads, if t.name == "BLAKE3_KEYED64_INLINE" { 2 } else { 0 }, "{}", t.name);
    }
    assert_eq!(inl::data::SHA256, "502968cd780e69ec80e2d913e8d4377758228673829a3a8f1f495ce545b4c520");
    // Advice rows (J11.5): Jolt's words in order, then (GLVR_ADV only) the check's 16.
    for t in ts {
        let rows = t.advice_rows();
        let jolt = rows.iter().filter(|(_, f)| matches!(f, inl::AdviceFrom::Jolt(_))).count();
        let glv: Vec<usize> = rows.iter().filter_map(|(_, f)| match f {
            inl::AdviceFrom::Glv(i) => Some(*i),
            _ => None,
        }).collect();
        assert_eq!(glv, if t.name == "SECP256K1_GLVR_ADV" { (0..glv::EXTRA_ADVICE).collect() } else { vec![] }, "{}", t.name);
        assert!(rows.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(rows.iter().take(jolt).all(|(_, f)| matches!(f, inl::AdviceFrom::Jolt(_))), "{}: Jolt's words first", t.name);
        if t.class == Class::Hash || t.class == Class::Integer {
            assert!(rows.is_empty(), "{}", t.name);
        }
    }
}

#[test]
fn dispatch_follows_j11_1() {
    let word = |opcode: u32, f3: u32, f7: u32, rs1: u32, rs2: u32, rs3: u32| opcode | rs3 << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25;
    // A live site with its operands.
    match lookup(word(0x0B, 0, 5, 10, 11, 12)).unwrap() {
        Lookup::Site { template, ops } => assert_eq!((template.name.as_str(), ops), ("SECP256K1_MULQ", (10, 11, 12))),
        other => panic!("{other:?}"),
    }
    // N8: rs3 = x0 on an rs3-reading kind; a kind that does not read rs3 stays live.
    assert!(matches!(lookup(word(0x0B, 0, 5, 10, 11, 0)).unwrap(), Lookup::NonLive(NonLive::Rs3X0)));
    assert!(matches!(lookup(word(0x0B, 1, 1, 10, 11, 0)).unwrap(), Lookup::Site { .. }));
    // An unregistered key, every custom-1 key, and a non-inline word.
    assert!(matches!(lookup(word(0x0B, 3, 1, 1, 2, 3)).unwrap(), Lookup::NonLive(NonLive::Unregistered)));
    assert!(matches!(lookup(word(0x2B, 0, 0, 1, 2, 3)).unwrap(), Lookup::NonLive(NonLive::Unregistered)));
    assert!(matches!(lookup(0x0000_0013).unwrap(), Lookup::NotInline));
}

#[test]
fn premises_refuse_mutations() {
    let ts = templates().unwrap();
    let base = ts.iter().find(|t| t.name == "SECP256K1_MULQ").unwrap().clone();
    // P-I5: a write of a guest register.
    let mut t = base.clone();
    t.rows.insert(0, CRow::Imm { rd: Reg::X(5), value: 1 });
    assert!(check_premises(&t).is_err());
    // P-I5: a write of an operand register.
    let mut t = base.clone();
    t.rows.insert(0, CRow::Imm { rd: Reg::Rs1, value: 1 });
    assert!(check_premises(&t).is_err());
    // P-I3 (P5J): a read of a cell before any write.
    let mut t = base.clone();
    t.rows.insert(0, CRow::Alu { op: AluOp::Add, rd: Reg::X(100), rs1: Reg::X(101), src: Src::Imm(0) });
    assert!(check_premises(&t).is_err());
    // P-X: xr on a shift kind other than ROTR / ROTRW.
    let mut t = base.clone();
    t.rows.push(CRow::Shift { kind: ShiftKind::Sll, rd: Reg::X(100), rs1: Reg::Rs1, xr: Some(Reg::Rs2), amount: 3 });
    assert!(check_premises(&t).is_err());
    // P-I5: a memory row on a base the sequence did not write.
    let mut t = base;
    t.rows.insert(0, CRow::Store { base: Reg::X(110), src: Reg::Rs1, off: 0 });
    assert!(check_premises(&t).is_err());
}

// ---------------------------------------------------------------------------------------------------------------
// Honest calls against Jolt's tracer (the 14 kinds the external guest programs use).
// ---------------------------------------------------------------------------------------------------------------

const KINDS: [&str; 14] = [
    "SHA256_INLINE",
    "SHA256_INIT_INLINE",
    "KECCAK256_INLINE",
    "KECCAK256_ABSORB_PERMUTE_INLINE",
    "BLAKE2_INLINE",
    "SECP256K1_MULQ",
    "SECP256K1_SQUAREQ",
    "SECP256K1_DIVQ",
    "SECP256K1_MULR",
    "SECP256K1_SQUARER",
    "SECP256K1_DIVR",
    "SECP256K1_GLVR_ADV",
    "BLAKE3_INLINE",
    "BLAKE3_KEYED64_INLINE",
];

/// The tracer runs the inline `t` at (rs1, rs2, rs3) = `ops` from registers `x` and RAM `mem` (code at `RAM_LO`, the
/// operands from `RAM_LO + 0x1000` on, in the stack). Returns the RAM words at `mem`'s and the stored addresses after
/// the call and the call's `VirtualAdvice` words, or the tracer's fault.
fn tracer_call(t: &inl::InlineTemplate, ops: (u8, u8, u8), x: &[u64; 128], mem: &BTreeMap<u64, u64>) -> Result<(BTreeMap<u64, u64>, Vec<u64>), String> {
    let (opcode, f3, f7) = t.key;
    let word = opcode | (ops.2 as u32) << 7 | f3 << 12 | (ops.0 as u32) << 15 | (ops.1 as u32) << 20 | f7 << 25;
    let code: Vec<u8> = [word, 0x6f].iter().flat_map(|w| w.to_le_bytes()).collect();
    let config = MemConfig {
        max_input_size: 64,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 64,
        stack_size: 0x1_0000,
        heap_size: RAM_HI - RAM_LO,
        program_size: code.len() as u64,
    };
    let mut r = Reference::new(&minimal_elf(&code), &config, &Fixture::default())?;
    let cpu = r.cpu();
    for (r, &v) in cpu.x[1..32].iter_mut().zip(&x[1..32]) {
        *r = v as i64;
    }
    for (&a, &v) in mem {
        cpu.mmu.memory.write_doubleword(a, v);
    }
    let stores = r.step().map_err(|f| f.message)?;
    let advice = r.advice();
    let addresses: Vec<u64> = mem.keys().chain(stores.keys()).copied().collect();
    let memory = &mut r.cpu().mmu.memory;
    Ok((addresses.into_iter().map(|a| (a, memory.read_doubleword(a))).collect(), advice))
}

/// One call: the tracer and the instantiated sequence (with the tracer's advice, plus the GLV check's for
/// GLVR_ADV) on the same registers and RAM. Returns whether the tracer completed; panics if the two disagree.
fn call(t: &inl::InlineTemplate, ops: (u8, u8, u8), x: [u64; 128], mem: &BTreeMap<u64, u64>, what: &str) -> bool {
    let traced = tracer_call(t, ops, &x, mem);
    let mut advice: VecDeque<u64> = match &traced {
        Ok((_, words)) => words.iter().copied().collect(),
        Err(_) => VecDeque::new(),
    };
    if t.name == "SECP256K1_GLVR_ADV" {
        let p = x[ops.0 as usize];
        let k: [u64; 4] = std::array::from_fn(|i| mem.get(&(p.wrapping_add(8 * i as u64))).copied().unwrap_or(0));
        advice.extend(glv::advice(k));
    }
    let rows = t.instantiate(ops);
    let mut st = St { x, mem: mem.clone(), advice };
    let r = run(&rows, &mut st);
    match traced {
        Ok((after, _)) => {
            assert_eq!(r, Ok(()), "{} {what}: the tracer completes, the sequence is unsatisfiable", t.name);
            for (a, v) in &after {
                assert_eq!(st.mem.get(a).copied().unwrap_or(0), *v, "{} {what}: RAM at {a:#x}", t.name);
            }
            assert_eq!(st.x[1..32], x[1..32], "{} {what}: a guest register changed", t.name);
            assert!(st.advice.is_empty(), "{} {what}: advice left over", t.name);
            true
        }
        Err(f) => {
            assert!(r.is_err(), "{} {what}: the tracer faults ({f}), the sequence is satisfiable", t.name);
            false
        }
    }
}

fn template(name: &str) -> &'static inl::InlineTemplate {
    templates().unwrap().iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}"))
}

#[test]
fn honest_calls_match_the_tracer_and_faults_are_unsatisfiable() {
    let mut rng = Rng(0x4d0d);
    let (mut matched, mut faults) = (0, 0);
    for name in KINDS {
        let t = template(name);
        for n in 0..120usize {
            let regs = [5u8, 6, 7, 10, 11, 12, 28, 31];
            let mut ops = (regs[(rng.next() % 8) as usize], regs[(rng.next() % 8) as usize], regs[(rng.next() % 8) as usize]);
            if n % 7 == 3 {
                ops.1 = ops.0;
            }
            if n % 11 == 5 {
                ops.2 = ops.0;
            }
            let mut x = [0u64; 128];
            for i in 1..128 {
                x[i] = rng.next(); // junk in 32..127: the sequence must not depend on those cells (Lemma J11.Z)
            }
            let mut mem = BTreeMap::new();
            for (k, r) in [ops.0, ops.1, ops.2].iter().enumerate() {
                x[*r as usize] = RAM_LO + 0x1000 + k as u64 * 0x2000 + 8 * (rng.next() % 64);
            }
            for r in [ops.0, ops.1, ops.2] {
                for w in 0..40 {
                    mem.entry(x[r as usize] + 8 * w).or_insert_with(|| rng.next());
                }
            }
            // Operands near and above the moduli.
            if n % 3 == 0 {
                for r in [ops.0, ops.1] {
                    let base = x[r as usize];
                    let top = [u64::MAX, u64::MAX - 1, 0, 1][(rng.next() % 4) as usize];
                    for w in 0..4 {
                        mem.insert(base + 8 * w, if w == 3 { top } else { rng.next() });
                    }
                }
            }
            if n % 29 == 17 {
                x[ops.0 as usize] = x[ops.0 as usize].wrapping_add(4); // misaligned
            }
            if call(t, ops, x, &mem, &format!("call {n}")) {
                matched += 1;
            } else {
                faults += 1;
            }
        }
    }
    assert!(matched > 1000 && faults > 20, "matched {matched}, faults {faults}");
}

/// Directed strict edges (J12.4): DIV with b = m, a = 0 and 0/0; dividends at and above m; MUL/SQUARE with
/// operands that overflow the quotient; results at m - 1. The tracer decides each one; the sequence must agree.
#[test]
fn strict_edges_follow_the_tracer() {
    let sub = |m: [u64; 4], k: u64| -> [u64; 4] {
        let mut out = m;
        let (v, mut borrow) = out[0].overflowing_sub(k);
        out[0] = v;
        for l in out.iter_mut().skip(1) {
            let (v, b) = l.overflowing_sub(borrow as u64);
            *l = v;
            borrow = b;
        }
        out
    };
    let add = |m: [u64; 4], k: u64| -> [u64; 4] {
        let mut out = m;
        let (v, mut carry) = out[0].overflowing_add(k);
        out[0] = v;
        for l in out.iter_mut().skip(1) {
            let (v, c) = l.overflowing_add(carry as u64);
            *l = v;
            carry = c;
        }
        out
    };
    let (mut done, mut faults) = (0, 0);
    for name in ["SECP256K1_MULQ", "SECP256K1_SQUAREQ", "SECP256K1_DIVQ", "SECP256K1_MULR", "SECP256K1_SQUARER", "SECP256K1_DIVR"] {
        let t = template(name);
        let (m, _) = inl::strict::modulus(name).unwrap();
        let vals = [[0u64; 4], [1, 0, 0, 0], sub(m, 1), m, add(m, 1), [u64::MAX; 4], [2, 0, 0, 0]];
        for a in vals {
            for b in vals {
                for ops in [(10u8, 11u8, 12u8), (5, 5, 6), (7, 8, 7)] {
                    let mut x = [0u64; 128];
                    for (i, v) in x.iter_mut().enumerate().skip(1) {
                        *v = 0x1234_5678_9abc_def0 ^ i as u64;
                    }
                    x[ops.0 as usize] = RAM_LO + 0x1000;
                    if ops.1 != ops.0 {
                        x[ops.1 as usize] = RAM_LO + 0x3000;
                    }
                    if ops.2 != ops.0 && ops.2 != ops.1 {
                        x[ops.2 as usize] = RAM_LO + 0x5000;
                    }
                    let mut mem = BTreeMap::new();
                    for w in 0..4 {
                        mem.insert(x[ops.1 as usize] + 8 * w as u64, b[w]);
                        mem.insert(x[ops.0 as usize] + 8 * w as u64, a[w]);
                        mem.entry(x[ops.2 as usize] + 8 * w as u64).or_insert(0xdead);
                    }
                    if call(t, ops, x, &mem, &format!("a {a:x?} b {b:x?} ops {ops:?}")) {
                        done += 1;
                    } else {
                        faults += 1;
                    }
                }
            }
        }
    }
    assert!(done > 300 && faults > 100, "completed {done}, faults {faults}");
}

// ---------------------------------------------------------------------------------------------------------------
// J12: 0x5B rows and assertion forms.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn virtual_rows_follow_j12() {
    let mut rng = Rng(0x4d12);
    let w = |f3: u32, f7: u32, rd: u32, rs1: u32, rs2: u32| 0x5B | rd << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25;
    // AdviceL*: rd is the sign extension of b free bytes, nothing else is provable (J12.1).
    for (f7, b) in [(0u32, 1u32), (1, 2), (2, 4), (3, 8)] {
        let v = virt::decode(w(0, f7, 9, 0, 0)).unwrap();
        assert_eq!(v, virt::Virt::AdviceLoad { rd: 9, bytes: b as u8 });
        for _ in 0..200 {
            let a = rng.next();
            let mut st = St { x: [0; 128], mem: BTreeMap::new(), advice: VecDeque::from([a]) };
            run(&virt::rows(v), &mut st).unwrap();
            let want = if b == 8 { a } else { (((a << (64 - 8 * b)) as i64) >> (64 - 8 * b)) as u64 };
            assert_eq!(st.x[9], want);
        }
    }
    assert_eq!(virt::rows(virt::decode(w(0, 3, 0, 0, 0)).unwrap()), vec![CRow::Nop]);
    // Rev8W.
    let mut st = St { x: [0; 128], mem: BTreeMap::new(), advice: VecDeque::new() };
    st.x[11] = 0x0102_0304_0506_0708;
    run(&virt::rows(virt::decode(w(0, 5, 10, 11, 0)).unwrap()), &mut st).unwrap();
    assert_eq!(st.x[10], 0x0403_0201_0807_0605);
    // VirtualAssertEQ for imm 0 (check_advice) and imm 2 (spoil_proof, T15): unsatisfiable iff unequal.
    for imm_bits in [0u32, 1 << 8] {
        let word = w(1, 0, 0, 5, 6) | imm_bits;
        let v = virt::decode(word).unwrap();
        for (a, b, ok) in [(3u64, 3u64, true), (3, 4, false)] {
            let mut st = St { x: [0; 128], mem: BTreeMap::new(), advice: VecDeque::new() };
            st.x[5] = a;
            st.x[6] = b;
            assert_eq!(run(&virt::rows(v), &mut st).is_ok(), ok);
        }
    }
    // HostIO with rd = 0 is a no-op; rd != 0 and other 0x5B words do not decode (non-live).
    assert_eq!(virt::rows(virt::decode(w(2, 0, 0, 1, 2)).unwrap()), vec![CRow::Nop]);
    assert!(virt::decode(w(2, 0, 5, 1, 2)).is_none());
    assert!(virt::decode(w(0, 4, 5, 1, 2)).is_none());
    assert!(virt::decode(w(3, 0, 5, 1, 2)).is_none());
    // Assertion forms (J12.2) on edge values.
    let check = |rows: Vec<CRow>, a: u64, b: u64| {
        let mut st = St { x: [0; 128], mem: BTreeMap::new(), advice: VecDeque::new() };
        st.x[5] = a;
        st.x[6] = b;
        run(&rows, &mut st).is_ok()
    };
    for (a, b) in [(0u64, 0u64), (0, 1), (1, 0), (u64::MAX, 0), (5, u64::MAX), (u64::MAX, u64::MAX)] {
        assert_eq!(check(virt::assert_eq(Reg::X(5), Reg::X(6)), a, b), a == b);
        assert_eq!(check(virt::assert_leu(Reg::X(5), Reg::X(6)), a, b), a <= b);
        assert_eq!(check(virt::assert_geu_imm(Reg::X(5), b), a, 0), a >= b);
        assert_eq!(check(virt::assert_leu_imm(Reg::X(5), b), a, 0), a <= b);
        assert_eq!(check(virt::assert_eq_imm(Reg::X(5), b), a, 0), a == b);
        assert_eq!(check(virt::assert_nz(Reg::X(5)), a, 0), a != 0);
    }
    assert!(virt::assert_leu_imm(Reg::X(5), u64::MAX).is_empty());
}

// ---------------------------------------------------------------------------------------------------------------
// The translator's premises (P-I1, P-I2, P-I4, P-I7) on mutated Jolt templates.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn translator_refuses_premise_violations() {
    use inl::data::{load, JRow};
    use inl::translate::build;
    use inl::TemplateError;
    let jolt = load().unwrap();
    let get = |name: &str| jolt.iter().find(|t| t.name == name).unwrap().clone();
    let premise = |r: Result<inl::InlineTemplate, TemplateError>| match r {
        Err(TemplateError::Premise { premise, .. }) => premise,
        other => panic!("expected a premise refusal, got {:?}", other.map(|t| t.name)),
    };
    // Unmutated: every kind builds.
    for jt in &jolt {
        build(jt).unwrap();
    }
    // P-I7 before R4: a strict kind's template naming a strict cell (120..126) is refused, as is a GLV / SDK-checked
    // template naming a cell in 49..127.
    let mut t = get("SECP256K1_MULQ");
    let i = t.rows.iter().position(|r| r.rd.is_some_and(|d| d >= 40)).unwrap();
    t.rows[i].rd = Some(123);
    assert_eq!(premise(build(&t)), "P-I7");
    let mut t = get("GRUMPKIN_DIVQ_ADV");
    let i = t.rows.iter().position(|r| r.rd.is_some_and(|d| d >= 40)).unwrap();
    t.rows[i].rd = Some(60);
    assert_eq!(premise(build(&t)), "P-I7");
    // P-I1: a kind τ does not define.
    let mut t = get("SHA256_INLINE");
    t.rows[0].kind = "rv64.fence";
    assert_eq!(premise(build(&t)), "P-I1");
    // P-I2: a VirtualLoadW outside its LW group.
    let mut t = get("NTT64_I32_FORWARD");
    let i = t.rows.iter().position(|r| r.kind == "jolt.virtual.loadw").unwrap();
    t.rows.remove(i + 1);
    assert_eq!(premise(build(&t)), "P-I2");
    // P-I4: VirtualXORROTL1 with rd = rs1.
    if let Some(mut t) = jolt.iter().find(|t| t.rows.iter().any(|r| r.kind == "jolt.virtual.xorrotl1")).cloned() {
        let i = t.rows.iter().position(|r| r.kind == "jolt.virtual.xorrotl1").unwrap();
        t.rows[i].rd = t.rows[i].rs1;
        assert_eq!(premise(build(&t)), "P-I4");
    }
    // On the translation (`templates()` applies `check_premises` after `build`): P-I5, a write of a guest register;
    // P5J (P-I3), a read of a cell in 40..47 that no earlier row wrote (R2 covers only 48..127).
    let checked = |jt: &inl::data::JoltTemplate| build(jt).and_then(|t| check_premises(&t).map(|_| t));
    let mut t = get("BLAKE2_INLINE");
    t.rows.insert(0, JRow { kind: "rv64.add", rd: Some(5), rs1: Some(10), rs2: Some(10), imm: 0 });
    assert!(build(&t).is_ok());
    assert_eq!(premise(checked(&t)), "P-I5");
    let mut t = get("BLAKE2_INLINE");
    t.rows.insert(0, JRow { kind: "rv64.add", rd: Some(100), rs1: Some(45), rs2: Some(10), imm: 0 });
    assert_eq!(premise(checked(&t)), "P-I3 (P5J)");
    // The shapes R4 relies on fail closed.
    let rs3_stores = |t: &inl::data::JoltTemplate| -> Vec<usize> {
        t.rows.iter().enumerate().filter(|(_, r)| r.kind == "rv64.sd" && r.rs1 == Some(12)).map(|(i, _)| i).collect()
    };
    // The i-th result store at offset 8i (MUL limbs, DIV's c, GLV words): two stores swapped are refused.
    for name in ["SECP256K1_MULQ", "P256_DIVR", "SECP256K1_GLVR_ADV"] {
        let mut t = get(name);
        let s = rs3_stores(&t);
        let (a, b) = (t.rows[s[0]].imm, t.rows[s[1]].imm);
        t.rows[s[0]].imm = b;
        t.rows[s[1]].imm = a;
        assert_eq!(premise(build(&t)), "R4", "{name}");
    }
    // DIV: a row after the first result store that is not a result store (it could rewrite c after the block).
    let mut t = get("SECP256K1_DIVQ");
    let s = rs3_stores(&t);
    t.rows.insert(s[1], JRow { kind: "rv64.addi", rd: t.rows[s[1]].rs2, rs1: Some(0), rs2: None, imm: 7 });
    assert_eq!(premise(build(&t)), "R4");
    // R3: the LW group's d or mask outside Jolt's temporaries 40..47.
    let mut t = get("NTT64_I32_FORWARD");
    let i = t.rows.iter().position(|r| r.kind == "jolt.virtual.loadw").unwrap();
    let d = t.rows[i].rd;
    t.rows[i].rd = Some(20);
    t.rows[i + 2].rs1 = Some(20);
    assert_ne!(d, Some(20));
    assert_eq!(premise(build(&t)), "P-I2");
    // A kind outside S_J has no class (the default no longer makes it a hash kind).
    let mut t = get("SHA256_INLINE");
    t.name = "SHA512_INLINE".into();
    assert_eq!(premise(build(&t)), "P-I1");
    // J11.5: an advice row in a hash or an integer kind.
    for name in ["BLAKE3_INLINE", "BIGINT256_MUL_INLINE"] {
        let mut t = get(name);
        t.rows.insert(0, JRow { kind: "jolt.virtual.advice", rd: Some(40), rs1: None, rs2: None, imm: 0 });
        assert_eq!(premise(build(&t)), "J11.5", "{name}");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Lowering to the table's template rows, against the RV64IMAC protocol's row compiler.
// ---------------------------------------------------------------------------------------------------------------

/// The RV64IMAC protocol's flags in Jolt's bit positions (J9.1 order; the RV64IMAC protocol's `tmis` has no Jolt bit and is 0 here).
fn guest_flags(rv64imac: u32) -> u32 {
    use binary_jolt::zkvm::rom::flag as f;
    use binary_jolt::zkvm::prover::table::wvec::kflag as k;
    let map = [
        (f::LIVE, k::LIVE), (f::STRAP, k::STRAP), (f::EBREAK, k::EBREAK), (f::LAST, k::LAST), (f::USE_IMM, k::USE_IMM),
        (f::SUB, k::SUB), (f::SGN, k::SGN), (f::JUMP, k::JUMP), (f::JALR, k::JALR), (f::BR_EQ, k::BR_EQ),
        (f::BR_LT, k::BR_LT), (f::BR_INV, k::BR_INV), (f::MEM, k::MEM), (f::STORE, k::STORE), (f::M1, k::M1),
        (f::M2, k::M2), (f::M3, k::M3),
    ];
    assert_eq!(rv64imac & f::TMIS, 0);
    map.iter().filter(|(a, _)| rv64imac & a != 0).fold(0, |acc, (_, b)| acc | b)
}

#[test]
fn lowering_matches_rv64imac_rows() {
    use binary_jolt::zkvm::rom::compile;
    use binary_jolt::zkvm::prover::table::wvec::{kflag, kmode};
    use binary_jolt::zkvm::prover::templates::{Imm, Reg as T};
    let r = |op: u32, f3: u32, f7: u32, rd: u32, rs1: u32, rs2: u32| op | rd << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25;
    let i = |op: u32, f3: u32, rd: u32, rs1: u32, imm: u32| op | rd << 7 | f3 << 12 | rs1 << 15 | (imm & 0xfff) << 20;
    let s = |f3: u32, rs1: u32, rs2: u32, imm: u32| 0x23 | (imm & 31) << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | (imm >> 5) << 25;
    // Offset 4 (imm[2], bit 9): the word table's `tmis` stays clear (a target of 2 would set it), and the target is
    // the builder's (SINK for C's rows).
    let b = |f3: u32, rs1: u32, rs2: u32| 0x63 | f3 << 12 | rs1 << 15 | rs2 << 20 | 1 << 9;
    let x = Reg::X;
    // (C row, the RV64 word RV64IMAC compiles to the same row kind, extra Jolt flags)
    let cases: Vec<(CRow, u32, u32)> = vec![
        (CRow::Alu { op: AluOp::Add, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x33, 0, 0, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Sub, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x33, 0, 0x20, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Xor, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x33, 4, 0, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Or, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x33, 6, 0, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::And, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x33, 7, 0, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Sltu, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x33, 3, 0, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Addw, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x3b, 0, 0, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Subw, rd: x(5), rs1: x(6), src: Src::Reg(x(7)) }, r(0x3b, 0, 0x20, 5, 6, 7), 0),
        (CRow::Alu { op: AluOp::Add, rd: x(5), rs1: x(6), src: Src::Imm(9) }, i(0x13, 0, 5, 6, 9), 0),
        (CRow::Alu { op: AluOp::Xor, rd: x(5), rs1: x(6), src: Src::Imm(9) }, i(0x13, 4, 5, 6, 9), 0),
        (CRow::Alu { op: AluOp::Or, rd: x(5), rs1: x(6), src: Src::Imm(9) }, i(0x13, 6, 5, 6, 9), 0),
        (CRow::Alu { op: AluOp::And, rd: x(5), rs1: x(6), src: Src::Imm(9) }, i(0x13, 7, 5, 6, 9), 0),
        (CRow::Alu { op: AluOp::Sltu, rd: x(5), rs1: x(6), src: Src::Imm(9) }, i(0x13, 3, 5, 6, 9), 0),
        (CRow::Alu { op: AluOp::Addw, rd: x(5), rs1: x(6), src: Src::Imm(9) }, i(0x1b, 0, 5, 6, 9), 0),
        (CRow::Alu { op: AluOp::Add, rd: x(0), rs1: x(6), src: Src::Imm(9) }, i(0x13, 0, 0, 6, 9), 0),
        (CRow::Imm { rd: x(5), value: 0x7000 }, 0x37 | 5 << 7 | 7 << 12, 0),
        (CRow::Shift { kind: ShiftKind::Sll, rd: x(5), rs1: x(6), xr: None, amount: 13 }, i(0x13, 1, 5, 6, 13), 0),
        (CRow::Shift { kind: ShiftKind::Srl, rd: x(5), rs1: x(6), xr: None, amount: 13 }, i(0x13, 5, 5, 6, 13), 0),
        (CRow::Shift { kind: ShiftKind::Sra, rd: x(5), rs1: x(6), xr: None, amount: 13 }, i(0x13, 5, 5, 6, 13 | 0x400), 0),
        (CRow::Shift { kind: ShiftKind::Srlw, rd: x(5), rs1: x(6), xr: None, amount: 13 }, i(0x1b, 5, 5, 6, 13), 0),
        (CRow::Mul { op: MOp::Mul, rd: x(5), rs1: x(6), rs2: x(7) }, r(0x33, 0, 1, 5, 6, 7), 0),
        (CRow::Mul { op: MOp::Mulhu, rd: x(5), rs1: x(6), rs2: x(7) }, r(0x33, 3, 1, 5, 6, 7), 0),
        (CRow::Mul { op: MOp::Mulw, rd: x(5), rs1: x(6), rs2: x(7) }, r(0x3b, 0, 1, 5, 6, 7), 0),
        (CRow::Mul { op: MOp::Mul, rd: x(0), rs1: x(6), rs2: x(7) }, r(0x33, 0, 1, 0, 6, 7), 0),
        (CRow::Load { bytes: 8, rd: x(5), base: x(6), off: 16 }, i(0x03, 3, 5, 6, 16), kflag::LD),
        (CRow::Load { bytes: 4, rd: x(5), base: x(6), off: 16 }, i(0x03, 2, 5, 6, 16), kflag::LD),
        (CRow::Load { bytes: 8, rd: x(0), base: x(6), off: 16 }, i(0x03, 3, 0, 6, 16), kflag::LD),
        (CRow::Store { base: x(6), src: x(7), off: 24 }, s(3, 6, 7, 24), 0),
        (CRow::Assert { br: Br::Ne, a: x(6), b: Src::Reg(x(7)) }, b(1, 6, 7), 0),
        (CRow::Assert { br: Br::Eq, a: x(6), b: Src::Reg(x(7)) }, b(0, 6, 7), 0),
        (CRow::Assert { br: Br::Ltu, a: x(6), b: Src::Reg(x(7)) }, b(6, 6, 7), 0),
        (CRow::Assert { br: Br::Geu, a: x(6), b: Src::Reg(x(7)) }, b(7, 6, 7), 0),
        // E7 item 1: the no-op row is FENCE's (`fence 0, 0`: every register and immediate field 0).
        (CRow::Nop, 0x0000_000f, 0),
    ];
    for (c, word, extra) in cases {
        let v = compile(word, 0);
        let t = inl::lower(&[c]).unwrap().rows[0];
        let w = t.row;
        assert_eq!(w.flags, guest_flags(v.flags) | extra, "{c:?}: flags");
        assert_eq!(w.mode, v.mode, "{c:?}: mode");
        assert_eq!((w.q_kind, w.q_ld, w.q_st, w.mop, w.scause), (v.q_kind, v.q_ld, v.q_st, v.mop, v.scause), "{c:?}: selectors");
        // RV64IMAC fills ra1 / ra2 from the word's bit fields even where they are immediate bits (I-type: ra2; LUI: both);
        // C's rows name x0 there (P5J: a C row names only x0, the site's operands and cells 40..127).
        let (ra1, ra2) = match word & 0x7f {
            0x13 | 0x1b | 0x03 => (T::Cell(v.ra1), T::Cell(0)),
            0x37 => (T::Cell(0), T::Cell(0)),
            _ => (T::Cell(v.ra1), T::Cell(v.ra2)),
        };
        assert_eq!((t.ra1, t.ra2, t.wd), (ra1, ra2, T::Cell(v.wd)), "{c:?}: registers");
        let imm_used = v.flags & binary_jolt::zkvm::rom::flag::USE_IMM != 0 || v.mode == 1 << kmode::IMM;
        // A shift row reads s = imm[0..6]; the RV64IMAC protocol keeps the whole I-immediate there (SRAI's funct6 bit included).
        let want = if v.q_kind != 0 { v.imm & 63 } else { v.imm };
        if imm_used {
            assert_eq!(t.imm, Imm::Const(want), "{c:?}: imm");
        }
        assert_eq!(t.sink, matches!(c, CRow::Assert { .. }), "{c:?}");
    }
    // Jolt's own rows (J11.4, J12.2).
    let one = |c: CRow| inl::lower(&[c]).unwrap().rows[0];
    let rot = one(CRow::Shift { kind: ShiftKind::Rotr, rd: x(50), rs1: Reg::Rs1, xr: Some(Reg::Rs2), amount: 7 });
    assert_eq!((rot.row.q_kind, rot.row.mode, rot.row.flags), (1 << 6, 1 << kmode::SHIFT, kflag::LIVE | kflag::LAST | kflag::USE_IMM | kflag::XR));
    assert_eq!((rot.ra1, rot.ra2, rot.wd, rot.imm), (T::Rs1, T::Rs2, T::Cell(50), Imm::Const(7)));
    let rev = one(CRow::Shift { kind: ShiftKind::RotrwRev, rd: x(50), rs1: x(51), xr: None, amount: 32 });
    assert_eq!((rev.row.q_kind, rev.row.mode, rev.imm), (1 << 7, 1 << kmode::SHIFT, Imm::Const(32)));
    let andn = one(CRow::Alu { op: AluOp::Andn, rd: x(50), rs1: x(51), src: Src::Reg(x(52)) });
    assert_eq!((andn.row.mode, andn.row.flags), (1 << kmode::ANDN, kflag::LIVE | kflag::LAST));
    let nop = one(CRow::Nop);
    assert_eq!(
        (nop.row.flags, nop.row.mode, nop.row.q_kind, nop.row.mop, nop.ra1, nop.ra2, nop.wd, nop.imm, nop.sink),
        (kflag::LIVE | kflag::LAST, 0, 0, 0, T::Cell(0), T::Cell(0), T::Cell(0), Imm::Const(0), false),
        "E7 item 1: FENCE's row, use_imm 0"
    );
    let adv = one(CRow::Advice { rd: x(50) });
    assert_eq!((adv.row.mode, adv.row.flags, adv.wd), (1 << kmode::ADVICE, kflag::LIVE | kflag::LAST, T::Cell(50)));
    let geu = one(CRow::Assert { br: Br::Ltu, a: x(50), b: Src::Imm(1 << 31) });
    assert_eq!((geu.row.flags, geu.imm, geu.sink), (kflag::LIVE | kflag::LAST | kflag::BR_LT | kflag::SUB | kflag::USE_IMM, Imm::Const(1 << 31), true));
    let leu = one(CRow::Assert { br: Br::Geu, a: x(50), b: Src::Imm(8) });
    assert_eq!(leu.row.flags, kflag::LIVE | kflag::LAST | kflag::BR_LT | kflag::BR_INV | kflag::SUB | kflag::USE_IMM);
    // Refusals: P1, ANDN on an immediate, xr outside kinds 6/7 or writing x0, SRLIW >= 32, a 2-byte load.
    for bad in [
        CRow::Assert { br: Br::Ne, a: x(50), b: Src::Imm(2) },
        CRow::Assert { br: Br::Eq, a: x(50), b: Src::Imm(0) },
        CRow::Alu { op: AluOp::Andn, rd: x(50), rs1: x(51), src: Src::Imm(1) },
        CRow::Shift { kind: ShiftKind::Srl, rd: x(50), rs1: x(51), xr: Some(x(52)), amount: 3 },
        CRow::Shift { kind: ShiftKind::Rotr, rd: x(0), rs1: x(51), xr: Some(x(52)), amount: 3 },
        CRow::Shift { kind: ShiftKind::Srlw, rd: x(50), rs1: x(51), xr: None, amount: 32 },
        CRow::Load { bytes: 2, rd: x(50), base: x(51), off: 0 },
    ] {
        assert!(inl::lower(&[bad]).is_err(), "{bad:?}");
    }
    // Every template lowers, row for row.
    for t in templates().unwrap() {
        assert_eq!(inl::lower(&t.rows).unwrap().rows.len(), t.rows.len(), "{}", t.name);
    }
}

#[test]
fn providers_answer_per_site() {
    use binary_jolt::zkvm::prover::templates::{virt::Virtual, Provided, Site, TemplateProvider};
    let site = |word: u32| Site { pc_a: 0x8000_0000, len: 4, word };
    let inline = |f3: u32, f7: u32, rs1: u32, rs2: u32, rs3: u32| 0x0B | rs3 << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25;
    let p = inl::Inlines;
    for t in templates().unwrap() {
        let (_, f3, f7) = t.key;
        match p.provide(&site(inline(f3, f7, 5, 6, 7))) {
            Provided::Template(tp) => assert_eq!(tp.rows.len(), t.rows.len(), "{}", t.name),
            other => panic!("{}: {other:?}", t.name),
        }
        let n8 = p.provide(&site(inline(f3, f7, 5, 6, 0)));
        assert_eq!(matches!(n8, Provided::NonLive(_)), t.reads_rs3, "{}: N8", t.name);
    }
    assert!(matches!(p.provide(&site(inline(3, 1, 5, 6, 7))), Provided::NonLive(_)));
    assert!(matches!(p.provide(&site(0x2B | 5 << 15)), Provided::NonLive(_)));
    assert_eq!(p.provide(&site(0x0000_0013)), Provided::NotMine);
    assert_eq!(p.provide(&Site { pc_a: 0, len: 2, word: 0x0B }), Provided::NotMine);
    // 0x5B: P-V (rows write only x0 or the word's rd) on every decodable word shape, non-live otherwise.
    let v = Virtual;
    let mut rng = Rng(0x5b);
    let (mut live, mut dead) = (0, 0);
    for _ in 0..4000 {
        let w = 0x5B | (rng.next() as u32 & !0x7f);
        let rd = ((w >> 7) & 31) as u8;
        match v.provide(&site(w)) {
            Provided::Template(t) => {
                live += 1;
                for r in &t.rows {
                    // The word's rd is the template's Rd (x0 stays cell 0).
                    use binary_jolt::zkvm::prover::templates::Reg as T;
                    assert!(r.wd == T::Cell(0) || (r.wd == T::Rd && rd != 0), "{w:#x}: P-V");
                }
            }
            Provided::NonLive(_) => {
                dead += 1;
                assert!(virt::decode(w).is_none());
            }
            Provided::NotMine => panic!("{w:#x}"),
        }
    }
    assert!(live > 500 && dead > 500, "{live} live, {dead} non-live");
    assert_eq!(v.provide(&site(0x13)), Provided::NotMine);
}

// ---------------------------------------------------------------------------------------------------------------
// The invalid witnesses of the strict blocks (R4), the GLV pinning check
// and the guard loads (R5) in the crate suite, ported from an external oracle (attacks, glv_attacks), with extra
// witnesses. Each family is the only one that a disabled constraint lets through (one mutant per
// constraint), so every constraint has a failing test here. Arithmetic: `glv`'s limb helpers and a signed wrapper.
// ---------------------------------------------------------------------------------------------------------------

/// A signed integer over `glv`'s little-endian limb arithmetic.
#[derive(Clone, Debug, PartialEq)]
struct I {
    neg: bool,
    mag: Vec<u64>,
}

impl I {
    fn u(l: &[u64]) -> I {
        I { neg: false, mag: l.to_vec() }.norm()
    }
    fn norm(mut self) -> I {
        while self.mag.len() > 1 && *self.mag.last().unwrap() == 0 {
            self.mag.pop();
        }
        if self.mag.iter().all(|&x| x == 0) {
            self.neg = false;
        }
        self
    }
    /// Jolt's sign word and two magnitude words (sign 1: negative).
    fn sm(s: u64, lo: u64, hi: u64) -> I {
        I { neg: s == 1, mag: vec![lo, hi] }.norm()
    }
    fn add(&self, o: &I) -> I {
        if self.neg == o.neg {
            I { neg: self.neg, mag: glv::add(&self.mag, &o.mag) }.norm()
        } else if glv::ge(&self.mag, &o.mag) {
            I { neg: self.neg, mag: glv::sub(&self.mag, &o.mag) }.norm()
        } else {
            I { neg: o.neg, mag: glv::sub(&o.mag, &self.mag) }.norm()
        }
    }
    fn sub(&self, o: &I) -> I {
        self.add(&I { neg: !o.neg, mag: o.mag.clone() }.norm())
    }
    fn mul(&self, o: &I) -> I {
        I { neg: self.neg != o.neg, mag: glv::mul(&self.mag, &o.mag) }.norm()
    }
    fn small(k: i64) -> I {
        I { neg: k < 0, mag: vec![k.unsigned_abs()] }.norm()
    }
    /// (sign word, low, high) when |self| < 2^128.
    fn enc(&self) -> Option<[u64; 3]> {
        (self.mag.len() <= 2).then(|| [self.neg as u64, self.mag[0], self.mag.get(1).copied().unwrap_or(0)])
    }
    /// n limbs of a nonnegative value that fits.
    fn limbs(&self, n: usize) -> Option<Vec<u64>> {
        (!self.neg && self.mag.len() <= n).then(|| glv::limbs(&self.mag, n))
    }
    fn ge0(&self) -> bool {
        !self.neg
    }
}

/// Runs an instantiated template with the given advice; with `jolt_only`, only the rows that translate Jolt's
/// (R4's blocks, the GLV check and R5's guards dropped): the relation an attack must satisfy to be relational.
fn run_with(t: &inl::InlineTemplate, ops: (u8, u8, u8), x: [u64; 128], mem: &BTreeMap<u64, u64>, advice: &[u64], jolt_only: bool) -> Result<(), Unsat> {
    let rows: Vec<CRow> = t
        .instantiate(ops)
        .into_iter()
        .zip(&t.origin)
        .filter(|(_, o)| !jolt_only || matches!(o, inl::Origin::Jolt { .. }))
        .map(|(r, _)| r)
        .collect();
    let mut st = St { x, mem: mem.clone(), advice: advice.iter().copied().collect() };
    run(&rows, &mut st)
}

/// Registers and RAM for a call at (x10, x11, x12) with 4-word operands a at rs1, b at rs2 and the output at rs3.
fn site(a: &[u64], b: &[u64]) -> ([u64; 128], BTreeMap<u64, u64>) {
    let mut x = [0u64; 128];
    for (i, v) in x.iter_mut().enumerate().skip(1) {
        *v = 0x0123_4567_89ab_cdef ^ (i as u64).wrapping_mul(0x9E37_79B9);
    }
    x[10] = RAM_LO + 0x1000;
    x[11] = RAM_LO + 0x3000;
    x[12] = RAM_LO + 0x5000;
    let mut mem = BTreeMap::new();
    for w in 0..8 {
        mem.insert(x[10] + 8 * w as u64, a.get(w).copied().unwrap_or(0));
        mem.insert(x[11] + 8 * w as u64, b.get(w).copied().unwrap_or(0));
        mem.insert(x[12] + 8 * w as u64, 0xdead);
    }
    (x, mem)
}

fn pow_mod(b: &[u64], e: &[u64], m: &[u64]) -> Vec<u64> {
    let mut r = vec![1u64];
    let base = glv::divrem(b, m).1;
    for i in (0..e.len() * 64).rev() {
        r = glv::divrem(&glv::mul(&r, &r), m).1;
        if (e[i / 64] >> (i % 64)) & 1 == 1 {
            r = glv::divrem(&glv::mul(&r, &base), m).1;
        }
    }
    glv::limbs(&r, 4)
}

/// J12.4's relational attacks (the oracle's `attacks`): advice for which Jolt's rows hold on a result or input the
/// tracer rejects or never produces. MUL/SQUARE advice: w0..w3; DIV: c0, w0, c1, w1, ...
fn strict_attacks(m: &[u64; 4], div: bool, square: bool, a: &[u64], b: &[u64]) -> Vec<(&'static str, Vec<u64>)> {
    let two256 = I::u(&[0, 0, 0, 0, 1]);
    let (mi, ai, bi) = (I::u(m), I::u(a), I::u(if square { a } else { b }));
    let mut out = Vec::new();
    if !div {
        let prod = ai.mul(&bi);
        let (w, c) = glv::divrem(&prod.mag, &mi.mag);
        let (w, c) = (I::u(&w), I::u(&c));
        if c.add(&mi).limbs(4).is_some() && w != I::u(&[0]) {
            out.push(("non-canonical c + m", w.sub(&I::small(1)).limbs(4).unwrap()));
        }
        if w.limbs(4).is_none() {
            out.push(("quotient overflow", two256.sub(&I::small(1)).limbs(4).unwrap()));
        }
    } else {
        let interleave = |c: &I, w: &I| -> Option<Vec<u64>> {
            let (c, w) = (c.limbs(4)?, w.limbs(4)?);
            Some((0..4).flat_map(|i| [c[i], w[i]]).collect())
        };
        let b_mod = I::u(&glv::divrem(&bi.mag, &mi.mag).1);
        if b_mod == I::u(&[0]) {
            for c in [I::small(5), mi.sub(&I::small(1))] {
                let cb = c.mul(&bi).sub(&ai);
                if cb.ge0() {
                    let (w, r) = glv::divrem(&cb.mag, &mi.mag);
                    if I::u(&r) == I::u(&[0]) {
                        if let Some(adv) = interleave(&c, &I::u(&w)) {
                            out.push(("divisor ≡ 0", adv));
                        }
                    }
                }
            }
        } else {
            let binv = I::u(&pow_mod(&bi.mag, &mi.sub(&I::small(2)).limbs(4).unwrap(), &mi.mag));
            let amod = I::u(&glv::divrem(&ai.mag, &mi.mag).1);
            let c = I::u(&glv::divrem(&amod.mul(&binv).mag, &mi.mag).1);
            let cb = c.mul(&bi).sub(&ai);
            if glv::ge(&ai.mag, &mi.mag) && cb.ge0() {
                let w = I::u(&glv::divrem(&cb.mag, &mi.mag).0);
                if let Some(adv) = interleave(&c, &w) {
                    out.push(("dividend >= m", adv));
                }
            }
            let c2 = c.add(&mi);
            let cb2 = c2.mul(&bi).sub(&ai);
            if c2.limbs(4).is_some() && cb2.ge0() {
                let w = I::u(&glv::divrem(&cb2.mag, &mi.mag).0);
                if let Some(adv) = interleave(&c2, &w) {
                    out.push(("non-canonical c + m", adv));
                }
            }
        }
    }
    out
}

/// F2: every strict kind (secp256k1 and P-256), on operands at and around the modulus: each attack satisfies Jolt's
/// rows and is refuted by the template (LT256 on c, a < m, NZM).
#[test]
fn strict_attacks_satisfy_jolts_rows_and_are_refuted() {
    let mut rng = Rng(0x57a1);
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    for t in templates().unwrap().iter().filter(|t| t.class == Class::Strict) {
        let (m, op) = inl::strict::modulus(&t.name).unwrap();
        let (div, square) = (op == inl::strict::Op::Div, t.name.contains("SQUARE"));
        let m1 = I::u(&m).sub(&I::small(1)).limbs(4).unwrap();
        let mp = I::u(&m).add(&I::small(7)).limbs(4);
        // (2^256 - 1)(m + 1) = 2^256·m + 2^256 - m - 1: the quotient is 2^256 and w = 2^256 - 1 leaves c = 2^256 - 1, a
        // word, so the MUL overflow is relational (random operands miss its window of width 2^256 - m).
        let m1p = I::u(&m).add(&I::small(1)).limbs(4).unwrap();
        let mut vals: Vec<Vec<u64>> = vec![vec![0; 4], vec![5, 0, 0, 0], m1.clone(), m.to_vec(), m1p, vec![u64::MAX; 4]];
        if let Some(v) = mp {
            vals.push(v);
        }
        for _ in 0..6 {
            vals.push((0..4).map(|_| rng.next()).collect());
        }
        for a in &vals {
            for b in &vals {
                for (what, adv) in strict_attacks(&m, div, square, a, b) {
                    let (x, mem) = site(a, b);
                    let ops = (10u8, if square { 10 } else { 11 }, 12u8);
                    let (x, mem) = if square { site(a, a) } else { (x, mem) };
                    // Only the relational attacks count: Jolt's own rows accept them (the oracle: 1,259 of 1,380).
                    if run_with(t, ops, x, &mem, &adv, true).is_err() {
                        continue;
                    }
                    assert!(run_with(t, ops, x, &mem, &adv, false).is_err(), "{} {what}: accepted", t.name);
                    *by.entry(what).or_default() += 1;
                }
            }
        }
    }
    for what in ["non-canonical c + m", "quotient overflow", "dividend >= m", "divisor ≡ 0"] {
        assert!(by.get(what).copied().unwrap_or(0) >= 1, "{what} never relational: {by:?}");
    }
    eprintln!("strict attacks (relational, refuted): {by:?}");
}

/// The honest GLV words (the tracer's) and the check's extra advice for k at rs1.
fn glv_honest(k: [u64; 4]) -> (Vec<u64>, Vec<u64>) {
    let (x, mem) = site(&k, &[]);
    let (_, advice) = tracer_call(template("SECP256K1_GLVR_ADV"), (10, 11, 12), &x, &mem).expect("the tracer completes");
    (advice, glv::advice(k).to_vec())
}

/// F1 and F2 (GLV, J11.6): the pinning check refutes every alternative decomposition. Families (each is accepted by
/// exactly one disabled constraint, the review's mutants): a lattice shift with the honest β (the k1/k2 equality);
/// the same shift with β adjusted (the division identity); with β adjusted and ρ + 2n·i (ρ < 2n); a sign word 2,
/// plain and with the magnitudes solved (s ∈ {0, 1}); a negative zero (s = 1 ⇒ m ≠ 0); the decomposition of an
/// unreduced k ≥ n with its own β, ρ (k mod n).
#[test]
fn glv_alternatives_are_refuted() {
    let t = template("SECP256K1_GLVR_ADV");
    let (a1, b1, a2, n) = (I::u(&glv::A1), I::u(&glv::B1), I::u(&glv::A2), I::u(&glv::N));
    let two64 = I::u(&[0, 1]);
    let mut rng = Rng(0x61f);
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    let check = |what: &'static str, k: [u64; 4], words: &[u64], extra: &[u64], by: &mut BTreeMap<&'static str, usize>| {
        let (x, mem) = site(&k, &[]);
        let adv: Vec<u64> = words.iter().chain(extra).copied().collect();
        assert!(run_with(t, (10, 11, 12), x, &mem, &adv, false).is_err(), "GLV {what} accepted for k = {k:x?}");
        *by.entry(what).or_default() += 1;
    };
    let mut ks: Vec<[u64; 4]> = (0..40).map(|_| std::array::from_fn(|_| rng.next())).collect();
    ks.push([0, 0, 0, 0]);
    ks.push([1, 0, 0, 0]);
    for k in ks {
        // k < n for the honest families (Jolt reduces k ≥ n first; the unreduced family below covers it).
        let k: [u64; 4] = if glv::ge(&k, &glv::N) { glv::limbs(&glv::sub(&k, &glv::N), 4).try_into().unwrap() } else { k };
        let (words, extra) = glv_honest(k);
        {
            let (x, mem) = site(&k, &[]);
            let adv: Vec<u64> = words.iter().chain(&extra).copied().collect();
            assert_eq!(run_with(t, (10, 11, 12), x, &mem, &adv, false), Ok(()), "honest k = {k:x?}");
        }
        let (k1, k2) = (I::sm(words[0], words[1], words[2]), I::sm(words[3], words[4], words[5]));
        let (beta1, rho1, beta2, rho2) = (I::u(&extra[0..3]), I::u(&extra[3..8]), I::u(&extra[8..11]), I::u(&extra[11..16]));
        for i in -2i64..=2 {
            for j in -2i64..=2 {
                if i == 0 && j == 0 {
                    continue;
                }
                let x1 = k1.add(&I::small(i).mul(&a1)).add(&I::small(j).mul(&a2));
                let y1 = k2.sub(&I::small(i).mul(&b1)).add(&I::small(j).mul(&a1));
                let (Some(ex), Some(ey)) = (x1.enc(), y1.enc()) else { continue };
                let w: Vec<u64> = ex.iter().chain(&ey).copied().collect();
                check("lattice shift, honest β", k, &w, &extra, &mut by);
                let (Some(nb1), Some(nb2)) = (beta1.sub(&I::small(i)).limbs(3), beta2.sub(&I::small(j)).limbs(3)) else { continue };
                let mut e = extra.clone();
                e[0..3].copy_from_slice(&nb1);
                e[8..11].copy_from_slice(&nb2);
                check("lattice shift, β adjusted", k, &w, &e, &mut by);
                if i >= 0 && j >= 0 {
                    let two_n = n.add(&n);
                    let (Some(nr1), Some(nr2)) = (rho1.add(&I::small(i).mul(&two_n)).limbs(5), rho2.add(&I::small(j).mul(&two_n)).limbs(5)) else { continue };
                    e[3..8].copy_from_slice(&nr1);
                    e[11..16].copy_from_slice(&nr2);
                    check("lattice shift, β adjusted, ρ + 2n·i", k, &w, &e, &mut by);
                }
            }
        }
        for which in 0..2 {
            let mut w = words.clone();
            w[3 * which] = 2;
            check("sign word 2", k, &w, &extra, &mut by);
            // Solved: X = v + mask·(2^64 + 1), mask = 2^64 - s, s >= 2, X in [0, 2^128); words s, X.lo ^ mask, X.hi ^ mask.
            let v = if which == 0 { &k1 } else { &k2 };
            let num = v.add(&two64);
            if num.ge0() {
                let q = I::u(&glv::divrem(&num.mag, &two64.add(&I::small(1)).mag).0);
                let s = q.add(&I::small(1));
                let s = if glv::ge(&s.mag, &[2]) { s } else { I::small(2) };
                if s.limbs(1).is_some() {
                    let mask = two64.sub(&s);
                    let xx = v.add(&mask.mul(&two64.add(&I::small(1))));
                    if let (true, Some(xl)) = (xx.ge0(), xx.limbs(2)) {
                        let mk = mask.limbs(1).unwrap()[0];
                        let mut w = words.clone();
                        w[3 * which] = s.limbs(1).unwrap()[0];
                        w[3 * which + 1] = xl[0] ^ mk;
                        w[3 * which + 2] = xl[1] ^ mk;
                        check("sign word >= 2, magnitudes solved", k, &w, &extra, &mut by);
                    }
                }
            }
            if words[3 * which + 1] == 0 && words[3 * which + 2] == 0 {
                let mut w = words.clone();
                w[3 * which] = 1;
                check("negative zero", k, &w, &extra, &mut by);
            }
        }
    }
    // (k = 0 and k = 1 above give zero halves for the negative-zero family.) The unreduced family: k in [n, 2^256), Jolt's encoding of k's own decomposition (no reduction), with its β, ρ.
    for _ in 0..40 {
        // n = 2^256 - 0x1_4551_2319_50b7_5fc4_402d_a173_2fc9_bebf: two top limbs of ones put k in [n, 2^256).
        let mut k: [u64; 4] = std::array::from_fn(|_| rng.next());
        k[2] = u64::MAX;
        k[3] = u64::MAX;
        assert!(glv::ge(&k, &glv::N));
        let kk = I::u(&k);
        let (mut e, mut betas) = (Vec::new(), Vec::new());
        for c in [&a1, &b1] {
            let num = I::small(2).mul(c).mul(&kk).add(&n).sub(&I::small(1));
            let two_n = n.add(&n);
            let (beta, rho) = glv::divrem(&num.mag, &two_n.mag);
            let (beta, rho) = (I::u(&beta), I::u(&rho));
            e.extend(beta.limbs(3).unwrap());
            e.extend(rho.limbs(5).unwrap());
            betas.push(beta);
        }
        let x1 = kk.sub(&betas[0].mul(&a1)).sub(&betas[1].mul(&a2));
        let y1 = betas[0].mul(&b1).sub(&betas[1].mul(&a1));
        let (Some(ex), Some(ey)) = (x1.enc(), y1.enc()) else { continue };
        let w: Vec<u64> = ex.iter().chain(&ey).copied().collect();
        check("unreduced k >= n", k, &w, &e, &mut by);
    }
    eprintln!("GLV alternatives refuted: {by:?}");
    for what in [
        "lattice shift, honest β",
        "lattice shift, β adjusted",
        "lattice shift, β adjusted, ρ + 2n·i",
        "sign word 2",
        "sign word >= 2, magnitudes solved",
        "negative zero",
        "unreduced k >= n",
    ] {
        assert!(by.get(what).copied().unwrap_or(0) >= 1, "{what} never generated: {by:?}");
    }
}

/// F3 (R5, J11.6): the guard loads read every word the tracer's host builder reads, rs2's included. A misaligned rs1
/// or rs2, and P-256's rs2 at the end of RAM (its y words unreadable), are refuted by a guard row (the tracer panics
/// there; the template's own rows read no operand).
#[test]
fn guard_loads_refute_unreadable_operands() {
    let mut checked: Vec<&str> = templates().unwrap().iter().filter(|t| t.class == Class::SdkChecked).map(|t| t.name.as_str()).collect();
    checked.sort();
    assert_eq!(checked, ["GRUMPKIN_DIVQ_ADV", "GRUMPKIN_DIVR_ADV", "GRUMPKIN_GLVR_ADV", "P256_FAKE_GLV_ADV"], "the SDK-checked kinds");
    for t in templates().unwrap().iter().filter(|t| t.class == Class::SdkChecked) {
        let guards = inl::guard::rows(&t.name).len();
        let (x, mem) = site(&[1, 2, 3, 4], &[5, 6, 7, 8]);
        let advice = vec![0u64; 64];
        assert_eq!(run_with(t, (10, 11, 12), x, &mem, &advice, false), Ok(()), "{}: readable operands", t.name);
        let mut cases: Vec<(&str, u8, u64)> = vec![("rs1 misaligned", 10, x[10] + 4)];
        // J11.6, independent of guard.rs (whose rows a mutant may drop): the host functions that also read rs2.
        let reads_rs2 = t.name != "GRUMPKIN_GLVR_ADV";
        if reads_rs2 {
            cases.push(("rs2 misaligned", 11, x[11] + 4));
            if t.name.starts_with("P256") {
                cases.push(("rs2 at the RAM end, y unreadable", 11, RAM_HI - 32));
            }
        }
        for (what, r, v) in cases {
            let mut x2 = x;
            x2[r as usize] = v;
            match run_with(t, (10, 11, 12), x2, &mem, &advice, false) {
                Err(Unsat::Memory(i, _)) if i < guards => {}
                other => panic!("{} {what}: {other:?}, not refuted by a guard row (rows 0..{guards})", t.name),
            }
        }
    }
}

/// The digest J11.6 cites for `tools/jolt-inlines/data/glv-check.json` (E7 item 6): SHA-256 of the compact JSON
/// of its row list.
const GLV_CHECK_ROWS_SHA256: &str = "4d63f7bf7c789be998f41a778d51eef3b3b3887562ec2bee9a8bce6201cff53a";

/// C's row in the normative data's schema `[mnemonic, rd, rs1, rs2, imm]` (`jolt-rows glv-check`; imm a decimal
/// string, null where the row has no such operand), written here from the schema, not from the generator.
fn row_schema(r: &CRow) -> serde_json::Value {
    let c = |g: Reg| match g {
        Reg::X(c) => c,
        other => panic!("an instantiated row names {other:?}"),
    };
    let up = |s: String| s.to_uppercase();
    let (n, rd, a, b, imm): (String, Option<u8>, Option<u8>, Option<u8>, u64) = match *r {
        CRow::Alu { op, rd, rs1, src: Src::Reg(x) } => (up(format!("{op:?}")), Some(c(rd)), Some(c(rs1)), Some(c(x)), 0),
        CRow::Alu { op, rd, rs1, src: Src::Imm(k) } => (up(format!("{op:?}I")), Some(c(rd)), Some(c(rs1)), None, k),
        CRow::Imm { rd, value } => ("IMM".into(), Some(c(rd)), None, None, value),
        CRow::Shift { kind, rd, rs1, xr, amount } => {
            let n = match (kind, xr) {
                (ShiftKind::Rotr, Some(_)) => "XROTR".into(),
                (ShiftKind::RotrwRev, Some(_)) => "XROTRW".into(),
                (ShiftKind::RotrwRev, None) if amount >= 32 => "REV8W".into(),
                (ShiftKind::RotrwRev, None) => "ROTRIW".into(),
                (k, _) => up(format!("{k:?}I")),
            };
            (n, Some(c(rd)), Some(c(rs1)), xr.map(c), amount as u64)
        }
        CRow::Mul { op, rd, rs1, rs2 } => (up(format!("{op:?}")), Some(c(rd)), Some(c(rs1)), Some(c(rs2)), 0),
        CRow::Load { bytes, rd, base, off } => ((if bytes == 8 { "LD" } else { "LW" }).into(), Some(c(rd)), Some(c(base)), None, off),
        CRow::Store { base, src, off } => ("SD".into(), None, Some(c(base)), Some(c(src)), off),
        CRow::Advice { rd } => ("ADVICE".into(), Some(c(rd)), None, None, 0),
        CRow::Assert { br, a, b: Src::Reg(x) } => (up(format!("ASSERT_B{br:?}")), None, Some(c(a)), Some(c(x)), 0),
        CRow::Assert { br, a, b: Src::Imm(k) } => (up(format!("ASSERT_B{br:?}")), None, Some(c(a)), None, k),
        CRow::Nop => panic!("no no-op row in an inline sequence"),
    };
    serde_json::json!([n, rd, a, b, imm.to_string()])
}

/// E7 item 6 (J11.6): SECP256K1_GLVR_ADV's whole sequence (Jolt's translated rows, the loads of k, the word copies and
/// the pinning check) at x10, x11, x12 equals the normative data row by row, origins included, and the data's digest is
/// the one J11.6 cites.
#[test]
fn glv_sequence_equals_the_normative_data() {
    use sha2::{Digest, Sha256};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/jolt-inlines/data/glv-check.json");
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let rows = data["rows"].as_array().unwrap();
    let digest: String = Sha256::digest(serde_json::to_vec(rows).unwrap()).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(digest, GLV_CHECK_ROWS_SHA256, "rows_sha256 of {}", path.display());
    assert_eq!(data["rows_sha256"], digest.as_str());
    assert_eq!((data["name"].as_str(), data["rows_count"].as_u64()), (Some("SECP256K1_GLVR_ADV"), Some(rows.len() as u64)));
    assert_eq!(data["canonical_operands"], serde_json::json!({"rs1": 10, "rs2": 11, "rs3": 12}));
    let t = template("SECP256K1_GLVR_ADV");
    let ours = t.instantiate((10, 11, 12));
    assert_eq!(ours.len(), rows.len(), "row count");
    for (i, ((r, o), want)) in ours.iter().zip(&t.origin).zip(rows).enumerate() {
        let mut got = row_schema(r);
        got.as_array_mut().unwrap().push(match o {
            inl::Origin::Jolt { first, .. } => serde_json::json!(first),
            inl::Origin::Added => serde_json::Value::Null,
        });
        assert_eq!(&got, want, "row {i}: {r:?}");
    }
}

/// J4b1's P5J for C's templates (J3.1): a 0x5B template names only x0 and the site's operands Rd, Rs1, Rs2, no cell in
/// 1..39; instantiated at its site it is the instruction's own rows (the corpus c6 found concrete cells refused).
#[test]
fn virtual_templates_name_the_site_operands() {
    use binary_jolt::zkvm::prover::templates::{virt::Virtual, Provided, Reg as T, Site, TemplateProvider};
    let w = |f3: u32, f7: u32, rd: u32, rs1: u32, rs2: u32| 0x5B | rd << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25;
    let mut n = 0;
    for (f3, f7) in [(0, 0), (0, 1), (0, 2), (0, 3), (0, 5), (1, 0), (2, 0)] {
        for (rd, rs1, rs2) in [(0u32, 0u32, 0u32), (5, 6, 7), (9, 9, 9), (31, 1, 0), (1, 31, 31)] {
            let word = w(f3, f7, rd, rs1, rs2);
            let Some(v) = virt::decode(word) else { continue };
            let Provided::Template(t) = Virtual.provide(&Site { pc_a: RAM_LO, len: 4, word }) else { panic!("{word:#x}: no template") };
            let at = |g: T| match g {
                T::Rd => T::Cell(rd as u8),
                T::Rs1 => T::Cell(rs1 as u8),
                T::Rs2 => T::Cell(rs2 as u8),
                x => x,
            };
            for r in &t.rows {
                for g in [r.ra1, r.ra2, r.wd] {
                    assert!(!matches!(g, T::Cell(c) if (1..40).contains(&c)), "{word:#x}: {g:?}");
                    assert_ne!(g, T::Rs3, "{word:#x}: a 0x5B template names its rd as Rd");
                }
            }
            let concrete = inl::lower(&virt::rows(v)).unwrap();
            let inst: Vec<_> = t.rows.iter().map(|r| (r.row, at(r.ra1), at(r.ra2), at(r.wd), r.imm, r.sink)).collect();
            let want: Vec<_> = concrete.rows.iter().map(|r| (r.row, r.ra1, r.ra2, r.wd, r.imm, r.sink)).collect();
            assert_eq!(inst, want, "{word:#x}");
            n += 1;
        }
    }
    assert_eq!(n, 31);
}
