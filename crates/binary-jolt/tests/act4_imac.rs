//! ACT4 S1 for RV64IMAC M0 (docs/rv64imac-plan.md §6 item 2): the riscv-arch-test (a7c9930)
//! `rv64i/Zca` (32 files), `rv64i/Zaamo` (18) and `rv64i/Zalrsc` (4) sources, assembled whole by a
//! small assembler below and run on the halfword executor in lockstep with the independent
//! reference interpreter (`imac_ref`, the oracle: ACT4 sources carry operands but not results).
//!
//! The assembler follows the framework's non-self-checking macros (tests/env): code at address 0;
//! `RVTEST_TESTDATA_LOAD_INT(p, r)` = `ld r, 0(p); addi p, p, 8`; `RVTEST_SIGUPD(sig, .., r, ..)`
//! = `sd r, 0(sig); addi sig, sig, 8`; `LA` = `lui; addi` of the absolute address (the scratch
//! region of RVTEST_DATA_BEGIN and code labels); `LI` = an `addi`/`lui`/`slli` chain; GNU local
//! labels; `.align` pads with C.NOP; `.insn` emits a raw parcel; `RVTEST_CODE_END` is EBREAK. RAM
//! holds the scratch region (33 doublewords, initialised as in RVTEST_DATA_BEGIN), the test data
//! (x3 points at it) and the signature region (x2 points past its canary). Every file must run to
//! its EBREAK with every RVTEST_SIGUPD site executed, and the executor must agree with the
//! reference after every instruction.
//!
//! The Zalrsc files are also run under the other SC rules of `imac_ref::Policy`; the cases whose
//! signature differs from the 8-byte granule rule (the implemented one, Sail's) are listed (evidence
//! for plan Q1).
//!
//! Sources: `$RISCV_ARCH_TEST_DIR/tests/rv64i/{Zca,Zaamo,Zalrsc}` or the third-party submodule;
//! with BINARY_JOLT_REQUIRE_ACT=1 they must be present.

mod imac_ref;

use imac_ref::{c, lockstep, End, Policy, Ref};
use binary_jolt::exec::Init;
use binary_jolt::rom::atomic::AOp;
use binary_jolt::rom::enc;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

const SCRATCH: u64 = 0x1000;
const DATA: u64 = 0x2000;
const LOG_RAM_WORDS: u32 = 16;

fn act_dir(ext: &str) -> Option<PathBuf> {
    let root = std::env::var_os("RISCV_ARCH_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../third-party/riscv-arch-test")));
    let dir = root.join("tests/rv64i").join(ext);
    assert!(dir.is_dir() || std::env::var_os("BINARY_JOLT_REQUIRE_ACT").is_none(), "BINARY_JOLT_REQUIRE_ACT is set but {} is missing", dir.display());
    dir.is_dir().then_some(dir)
}

/// One source item.
#[derive(Clone, Debug)]
enum Item {
    Label(String),
    Align(u32),
    Half(u16),
    /// Mnemonic and operands (macros already expanded).
    Inst(String, Vec<String>),
}

/// An assembled test file.
struct Program {
    image: Vec<u32>,
    init: Init,
    /// PCs of the RVTEST_SIGUPD stores (the store tests write their signature words themselves).
    sigupd: Vec<u64>,
    sigupd_count: usize,
    /// Byte address of the first signature word.
    sig: u64,
    /// Label of the test case each SIGUPD site belongs to.
    sig_case: Vec<String>,
    end_pc: u64,
}

fn reg(s: &str) -> u32 {
    let s = s.trim();
    const ABI: [&str; 32] = [
        "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3",
        "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
    ];
    if let Some(n) = s.strip_prefix('x').and_then(|n| n.parse::<u32>().ok()) {
        return n;
    }
    if s == "fp" {
        return 8;
    }
    ABI.iter().position(|&a| a == s).unwrap_or_else(|| panic!("register {s}")) as u32
}

fn imm(s: &str) -> i64 {
    let s = s.trim();
    let (neg, t) = match s.strip_prefix('-') {
        Some(t) => (true, t.trim()),
        None => (false, s),
    };
    let v = if t == "SIG_STRIDE" {
        8
    } else if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).unwrap_or_else(|_| u64::from_str_radix(h, 16).map(|v| v as i64).unwrap_or_else(|e| panic!("{s}: {e}")))
    } else {
        t.parse().unwrap_or_else(|e| panic!("immediate {s}: {e}"))
    };
    if neg { v.wrapping_neg() } else { v }
}

/// `off(reg)` or `(reg)`.
fn mem_operand(s: &str) -> (i64, u32) {
    let (o, r) = s.trim().split_once('(').unwrap_or_else(|| panic!("memory operand {s}"));
    (if o.trim().is_empty() { 0 } else { imm(o) }, reg(r.trim_end_matches(')')))
}

/// The `addi`/`lui`/`slli` chain loading v (GNU-like: recursive on the upper part).
fn li_words(rd: u32, v: i64) -> Vec<u32> {
    if (-2048..2048).contains(&v) {
        return vec![enc::addi(rd, 0, v as i32)];
    }
    if v == v as i32 as i64 {
        let lo = (v << 52) >> 52;
        let hi = ((v - lo) >> 12) as u32 & 0xf_ffff;
        let mut w = vec![enc::lui(rd, hi)];
        if lo != 0 {
            w.push(enc::iword(0x1b, 0, lo as i32, rd, rd)); // addiw
        }
        return w;
    }
    let lo = (v << 52) >> 52;
    let hi = v.wrapping_sub(lo) >> 12;
    let mut w = li_words(rd, hi);
    w.push(enc::iword(0x13, 1, 12, rd, rd)); // slli rd, rd, 12
    if lo != 0 {
        w.push(enc::addi(rd, rd, lo as i32));
    }
    w
}

/// Splits `a, b, c` (memory operands keep their parentheses).
fn operands(s: &str) -> Vec<String> {
    s.split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
}

/// Parses the macro arguments of `NAME(a, b, ...)`.
fn macro_args(s: &str) -> Vec<String> {
    let inner = &s[s.find('(').unwrap() + 1..s.rfind(')').unwrap()];
    operands(inner)
}

fn parse(source: &str) -> (Vec<Item>, Vec<u64>, usize) {
    let mut items = Vec::new();
    let mut data = Vec::new();
    let mut sigupd_count = 0;
    #[derive(PartialEq)]
    enum Sec {
        Head,
        Code,
        Data,
        Tail,
    }
    let mut sec = Sec::Head;
    let mut skip = false; // inside #ifdef RVTEST_SELFCHECK
    for raw in source.lines() {
        let line = raw.trim();
        if let Some(n) = line.strip_prefix("#define SIGUPD_COUNT") {
            sigupd_count = n.trim().parse().unwrap();
            continue;
        }
        match line {
            "#ifdef RVTEST_SELFCHECK" => {
                skip = true;
                continue;
            }
            "#else" => {
                skip = false;
                continue;
            }
            "#endif" => continue,
            "RVTEST_BEGIN" => {
                sec = Sec::Code;
                continue;
            }
            "RVTEST_CODE_END" => {
                sec = Sec::Tail;
                continue;
            }
            "RVTEST_DATA_BEGIN" => {
                sec = Sec::Data;
                continue;
            }
            "RVTEST_DATA_END" => {
                sec = Sec::Tail;
                continue;
            }
            _ => {}
        }
        if skip {
            continue;
        }
        let line = line.split("//").next().unwrap();
        let line = line.split(" #").next().unwrap().split("\t#").next().unwrap();
        let mut line = line.trim();
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        if sec == Sec::Data {
            if let Some(v) = line.strip_prefix(".dword") {
                data.push(imm(v) as u64);
            } else {
                assert!(line.contains(".string") || line.starts_with(".align"), "data line {line}");
            }
            continue;
        }
        if sec != Sec::Code {
            continue;
        }
        // Labels (possibly several, possibly followed by an instruction).
        loop {
            let Some((head, rest)) = line.split_once(':') else { break };
            if head.is_empty() || !head.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '.') || head.contains(' ') {
                break;
            }
            items.push(Item::Label(head.to_string()));
            line = rest.trim();
        }
        if line.is_empty() {
            continue;
        }
        let (mn, rest) = line.split_once(char::is_whitespace).map(|(m, r)| (m, r.trim())).unwrap_or((line, ""));
        let ins = |m: &str, ops: &[&str]| Item::Inst(m.to_string(), ops.iter().map(|s| s.to_string()).collect());
        if mn.starts_with("RVTEST_TESTDATA_LOAD_INT") {
            let a = macro_args(line);
            items.push(ins("ld", &[&a[1], &format!("0({})", a[0])]));
            items.push(ins("addi", &[&a[0], &a[0], "8"]));
        } else if mn.starts_with("RVTEST_SIGUPD") {
            let a = macro_args(line);
            items.push(Item::Label("@sigupd".into()));
            items.push(ins("sd", &[&a[3], &format!("0({})", a[0])]));
            items.push(ins("addi", &[&a[0], &a[0], "8"]));
        } else if mn.starts_with("LA(") {
            let a = macro_args(line);
            items.push(ins("la", &[&a[0], &a[1]]));
        } else if mn.starts_with("LI(") {
            let a = macro_args(line);
            items.push(ins("li", &[&a[0], &a[1]]));
        } else if mn == ".align" {
            items.push(Item::Align(rest.parse().unwrap()));
        } else if mn == ".insn" {
            let v = imm(rest) as u32;
            assert!(v & 3 != 3, ".insn {rest}: only 16-bit parcels");
            items.push(Item::Half(v as u16));
        } else {
            let m = match mn {
                "LREG" => "ld",
                "SREG" => "sd",
                m => m,
            };
            items.push(Item::Inst(m.to_string(), operands(rest)));
        }
    }
    (items, data, sigupd_count)
}

/// The address of label `name` referenced from item `k` (GNU local labels `1f`, `1b`).
fn local_or_label(name: &str, k: usize, labels: &HashMap<String, u64>, locals: &[(String, u64, usize)]) -> Option<u64> {
    if let Some(n) = name.strip_suffix('f').filter(|n| n.chars().all(|ch| ch.is_ascii_digit())) {
        return locals.iter().find(|(l, _, i)| l == n && *i > k).map(|x| x.1);
    }
    if let Some(n) = name.strip_suffix('b').filter(|n| n.chars().all(|ch| ch.is_ascii_digit())) {
        return locals.iter().rev().find(|(l, _, i)| l == n && *i < k).map(|x| x.1);
    }
    labels.get(name).copied()
}

/// Size in bytes of an instruction item.
fn size(m: &str, ops: &[String]) -> u64 {
    if m.starts_with("c.") {
        2
    } else if m == "la" {
        8
    } else if m == "li" {
        4 * li_words(1, imm(&ops[1])).len() as u64
    } else {
        4
    }
}

fn assemble(source: &str) -> Program {
    let (items, data, sigupd_count) = parse(source);
    // Pass 1: addresses. Like GNU as, a C.J/C.BEQZ/C.BNEZ whose target is out of its range is
    // emitted as JAL/BEQ/BNE (`wide`); iterate until the layout is stable.
    let mut wide = std::collections::HashSet::new();
    let (labels, locals, at, end_pc) = loop {
        let mut labels: HashMap<String, u64> = HashMap::new();
        let mut locals: Vec<(String, u64, usize)> = Vec::new();
        let mut pc = 0u64;
        let mut at = Vec::with_capacity(items.len());
        for (k, it) in items.iter().enumerate() {
            at.push(pc);
            match it {
                Item::Label(l) if l.chars().all(|ch| ch.is_ascii_digit()) => locals.push((l.clone(), pc, k)),
                Item::Label(l) if l == "@sigupd" => {}
                Item::Label(l) => assert!(labels.insert(l.clone(), pc).is_none(), "label {l} twice"),
                Item::Align(n) => pc = pc.next_multiple_of(1 << n),
                Item::Half(_) => pc += 2,
                Item::Inst(m, ops) => pc += if wide.contains(&k) { 4 } else { size(m, ops) },
            }
        }
        let grown = wide.len();
        for (k, it) in items.iter().enumerate() {
            let Item::Inst(m, ops) = it else { continue };
            let range = match m.as_str() {
                "c.j" => -2048..=2046,
                "c.beqz" | "c.bnez" => -256..=254,
                _ => continue,
            };
            let name = ops.last().unwrap();
            let t = local_or_label(name, k, &labels, &locals).unwrap_or(SCRATCH) as i64;
            if !range.contains(&(t - at[k] as i64)) {
                wide.insert(k);
            }
        }
        if wide.len() == grown {
            break (labels, locals, at, pc);
        }
    };
    assert!(end_pc + 4 <= 1 << 16, "code of {end_pc} bytes does not fit the 64 KiB image");
    // RAM layout: scratch, data, then the signature region (canary first).
    let sig = (DATA + 8 * data.len() as u64).next_multiple_of(64) + 64;
    let mut labels = labels;
    labels.insert("scratch".into(), SCRATCH);
    let resolve = |name: &str, k: usize| -> u64 { local_or_label(name, k, &labels, &locals).unwrap_or_else(|| panic!("label {name}")) };
    // Pass 2: parcels.
    let mut parcels: Vec<u16> = Vec::new();
    let mut sigupd = Vec::new();
    let mut sig_case = Vec::new();
    let mut case = String::new();
    let w32 = |p: &mut Vec<u16>, w: u32| p.extend([w as u16, (w >> 16) as u16]);
    for (k, it) in items.iter().enumerate() {
        let pc = at[k];
        assert_eq!(2 * parcels.len() as u64, pc);
        match it {
            Item::Label(l) if l == "@sigupd" => {
                sigupd.push(pc);
                sig_case.push(case.clone());
            }
            Item::Label(l) => {
                if !l.chars().all(|ch| ch.is_ascii_digit()) && !l.starts_with("jalrlsb") && !l.starts_with("cp_") {
                    case = l.clone();
                }
            }
            Item::Align(n) => {
                while (2 * parcels.len() as u64) % (1 << n) != 0 {
                    parcels.push(c::NOP);
                }
            }
            Item::Half(h) => parcels.push(*h),
            Item::Inst(m, ops) if wide.contains(&k) => {
                let off = (resolve(ops.last().unwrap(), k) as i64 - pc as i64) as i32;
                w32(&mut parcels, match m.as_str() {
                    "c.j" => enc::jword(off, 0),
                    "c.beqz" => enc::bword(0, off, reg(&ops[0]), 0),
                    _ => enc::bword(1, off, reg(&ops[0]), 0),
                });
            }
            Item::Inst(m, ops) => {
                let r = |i: usize| reg(&ops[i]);
                let target = |i: usize| resolve(&ops[i], k) as i64 - pc as i64;
                if let Some(cm) = m.strip_prefix("c.") {
                    let mem = |i: usize| mem_operand(&ops[i]);
                    let h = match cm {
                        "add" => c::cr(1, r(0), r(1)),
                        "mv" => c::cr(0, r(0), r(1)),
                        "jr" => c::cr(0, r(0), 0),
                        "jalr" => c::cr(1, r(0), 0),
                        "ebreak" => c::EBREAK,
                        "nop" => c::addi(0, ops.first().map_or(0, |o| imm(o))),
                        "addi" => c::addi(r(0), imm(&ops[1])),
                        "addiw" => c::addiw(r(0), imm(&ops[1])),
                        "li" => c::li(r(0), imm(&ops[1])),
                        "lui" => {
                            let v = imm(&ops[1]);
                            c::lui(r(0), if v >= 0x80000 { v - 0x100000 } else { v })
                        }
                        "addi16sp" => c::addi16sp(imm(&ops[1])),
                        "addi4spn" => c::addi4spn(r(0), imm(&ops[2])),
                        "slli" => c::slli(r(0), imm(&ops[1])),
                        "srli" => c::cb_alu(0, r(0), imm(&ops[1])),
                        "srai" => c::cb_alu(1, r(0), imm(&ops[1])),
                        "andi" => c::cb_alu(2, r(0), imm(&ops[1])),
                        "sub" => c::ca(0, 0, r(0), r(1)),
                        "xor" => c::ca(0, 1, r(0), r(1)),
                        "or" => c::ca(0, 2, r(0), r(1)),
                        "and" => c::ca(0, 3, r(0), r(1)),
                        "subw" => c::ca(1, 0, r(0), r(1)),
                        "addw" => c::ca(1, 1, r(0), r(1)),
                        "lw" | "ld" | "sw" | "sd" => {
                            let f3 = match cm {
                                "lw" => 2,
                                "ld" => 3,
                                "sw" => 6,
                                _ => 7,
                            };
                            let (o, b) = mem(1);
                            c::mem(f3, r(0), b, o)
                        }
                        "lwsp" | "ldsp" | "swsp" | "sdsp" => {
                            let (o, b) = mem(1);
                            assert_eq!(b, 2);
                            match cm {
                                "lwsp" => c::lwsp(r(0), o),
                                "ldsp" => c::ldsp(r(0), o),
                                "swsp" => c::swsp(r(0), o),
                                _ => c::sdsp(r(0), o),
                            }
                        }
                        "j" => c::j(target(0)),
                        "beqz" => c::bz(false, r(0), target(1)),
                        "bnez" => c::bz(true, r(0), target(1)),
                        _ => panic!("compressed {m}"),
                    };
                    // The encoder must produce the instruction named (the reference decodes it).
                    let name = imac_ref::decode16(h).map(|d| d.0.to_lowercase());
                    let want = if cm == "nop" && ops.is_empty() { "c.nop".to_string() } else { m.clone() };
                    assert_eq!(name.as_deref(), Some(want.as_str()), "{m} {ops:?} -> {h:#06x}");
                    parcels.push(h);
                    continue;
                }
                let words: Vec<u32> = match m.as_str() {
                    "la" => {
                        let v = resolve(&ops[1], k) as i64;
                        let lo = (v << 52) >> 52;
                        vec![enc::lui(r(0), (((v - lo) >> 12) as u32) & 0xf_ffff), enc::addi(r(0), r(0), lo as i32)]
                    }
                    "li" => li_words(r(0), imm(&ops[1])),
                    "nop" => vec![enc::NOP],
                    "mv" => vec![enc::addi(r(0), r(1), 0)],
                    "j" => vec![enc::jword(target(0) as i32, 0)],
                    "addi" => vec![enc::addi(r(0), r(1), imm(&ops[2]) as i32)],
                    "auipc" => vec![0x17 | (r(0) << 7) | ((imm(&ops[1]) as u32) << 12)],
                    "sub" => vec![enc::rword(0, 32, false, r(0), r(1), r(2))],
                    "lb" | "lh" | "lw" | "ld" | "lbu" | "lhu" | "lwu" => {
                        let f3 = ["lb", "lh", "lw", "ld", "lbu", "lhu", "lwu"].iter().position(|x| x == m).unwrap() as u32;
                        let (o, b) = mem_operand(&ops[1]);
                        vec![enc::iword(0x03, f3, o as i32, r(0), b)]
                    }
                    "sb" | "sh" | "sw" | "sd" => {
                        let f3 = ["sb", "sh", "sw", "sd"].iter().position(|x| x == m).unwrap() as u32;
                        let (o, b) = mem_operand(&ops[1]);
                        vec![enc::sword(f3, o as i32, b, r(0))]
                    }
                    a => {
                        // amo<op>.<w|d>[.aq|.rl|.aqrl], lr.<w|d>[..], sc.<w|d>[..]
                        let mut parts = a.split('.');
                        let (base, width) = (parts.next().unwrap(), parts.next().unwrap_or_else(|| panic!("instruction {a}")));
                        let order = parts.next().unwrap_or("");
                        let name = format!("{}.{}", base, width).to_uppercase();
                        let op = AOp::ALL.into_iter().find(|o| o.name() == name).unwrap_or_else(|| panic!("instruction {a}"));
                        let (aq, rl) = (order.contains("aq"), order.contains("rl"));
                        let (rd, rs2, rs1) = if base == "lr" { (r(0), 0, mem_operand(&ops[1]).1) } else { (r(0), r(1), mem_operand(&ops[2]).1) };
                        vec![enc::aword(op, rd, rs1, rs2, aq, rl)]
                    }
                };
                for w in words {
                    w32(&mut parcels, w);
                }
            }
        }
    }
    w32(&mut parcels, enc::EBREAK);
    if parcels.len() % 2 == 1 {
        parcels.push(0);
    }
    let image: Vec<u32> = parcels.chunks(2).map(|p| p[0] as u32 | (p[1] as u32) << 16).collect();
    // Initial RAM: scratch (RVTEST_DATA_BEGIN's values), test data, signature canary and fill.
    let mut memory: Vec<(u64, u64)> = (1..=33u64).map(|k| (SCRATCH / 8 + k - 1, 0xdead_0000_0000_beef | k << 32 | (0xffff - k) << 16)).collect();
    memory.extend(data.iter().enumerate().filter(|(_, &v)| v != 0).map(|(i, &v)| (DATA / 8 + i as u64, v)));
    memory.push((sig / 8, 0x6f5c_a309_6f5c_a309));
    memory.extend((0..sigupd_count as u64).map(|i| (sig / 8 + 1 + i, FILL)));
    let mut init = Init::with_memory(memory);
    // RVTEST_INIT_REGS-like distinct values, then the framework's pointers.
    for r in 1..32 {
        init.registers[r] = 0xf0e1_d2c3_b4a5_9687u64.rotate_left(5 * r as u32) ^ r as u64;
    }
    init.registers[2] = sig + 8;
    init.registers[3] = DATA;
    Program { image, init, sigupd, sigupd_count, sig: sig + 8, sig_case, end_pc }
}

/// Runs one file on the executor in lockstep with the reference; returns the reference.
fn run_file(path: &std::path::Path) -> (Program, Ref, u64, usize) {
    let source = std::fs::read_to_string(path).unwrap();
    let p = assemble(&source);
    let (end, cycles, r) = lockstep(&p.image, &p.init, LOG_RAM_WORDS, 1 << 20);
    let name = path.file_name().unwrap().to_string_lossy();
    assert_eq!(end, End::Halted { cause: 3 }, "{name}: ended {end:?} at pc {:#x}", r.pc);
    assert_eq!(r.pc, p.end_pc, "{name}: halted before RVTEST_CODE_END");
    // Every RVTEST_SIGUPD site ran; the signature words written form a prefix of the region
    // (SIGUPD_COUNT is an upper bound; the store tests write their own words in the non-self-
    // checking variant).
    let ran: std::collections::HashSet<u64> = r.pcs.iter().copied().collect();
    assert!(p.sigupd.iter().all(|pc| ran.contains(pc)), "{name}: a test case did not run");
    let base = p.sig as usize / 8;
    let written = (0..p.sigupd_count).take_while(|&i| r.word(base + i) != FILL).count();
    assert!(written >= p.sigupd.len(), "{name}: {written} signature words");
    assert!((written..p.sigupd_count).all(|i| r.word(base + i) == FILL) && r.word(base + p.sigupd_count) == 0, "{name}");
    (p, r, cycles, written)
}

/// The signature region's initial value (`.fill .., 4, 0xdeadbeef`).
const FILL: u64 = 0xdead_beef_dead_beef;

fn run_extension(ext: &str, files: usize) {
    let Some(dir) = act_dir(ext) else {
        eprintln!("SKIPPED: riscv-arch-test rv64i/{ext} sources not found (set RISCV_ARCH_TEST_DIR)");
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "S")).collect();
    paths.sort();
    assert_eq!(paths.len(), files, "{}", dir.display());
    let (mut cases, mut instructions, mut cycles) = (0, 0, 0);
    for path in &paths {
        let (p, r, c, written) = run_file(path);
        // The instruction under test ran at least once per test case.
        let stem = path.file_stem().unwrap().to_string_lossy();
        let mnemonic = stem.split('-').nth(1).unwrap().to_uppercase();
        let tested: u64 = r.counts.iter().filter(|(k, _)| tested_key(k, &mnemonic)).map(|(_, &v)| v).sum();
        assert!(tested > 0, "{stem}: {mnemonic} never ran ({:?})", r.counts);
        eprintln!("{stem}: {written} signature words, {} instructions ({tested} {mnemonic}), {c} executor cycles, image {} B", r.retired, p.end_pc);
        cases += written;
        instructions += r.retired;
        cycles += c;
    }
    eprintln!("ACT4 rv64i/{ext}: {files} files, {cases} signature updates, {instructions} instructions, {cycles} executor cycles: executor = reference");
}

/// Whether a reference census key counts the file's instruction.
fn tested_key(key: &str, mnemonic: &str) -> bool {
    if mnemonic.starts_with("C.") {
        return key == mnemonic;
    }
    match mnemonic.split('.').next().unwrap() {
        "LR" => key == "LR",
        "SC" => key == "SC",
        "AMOSWAP" => key == "AMOSWAP",
        _ => key == "AMO",
    }
}

#[test]
fn act4_zca_on_the_executor() {
    run_extension("Zca", 32);
}

#[test]
fn act4_zaamo_on_the_executor() {
    run_extension("Zaamo", 18);
}

#[test]
fn act4_zalrsc_on_the_executor() {
    run_extension("Zalrsc", 4);
}

/// Debugging aid: `ACT_FILE=path cargo test --test act4_imac act_trace -- --ignored --nocapture`
/// prints the reference's last 64 control transfers on that file.
#[test]
#[ignore]
fn act_trace() {
    let path = std::env::var("ACT_FILE").expect("ACT_FILE");
    let p = assemble(&std::fs::read_to_string(path).unwrap());
    if let Ok(at) = std::env::var("ACT_DUMP") {
        let at = u64::from_str_radix(at.trim_start_matches("0x"), 16).unwrap();
        let (items, _, _) = parse(&std::fs::read_to_string(std::env::var("ACT_FILE").unwrap()).unwrap());
        let mut pc = 0u64;
        for it in &items {
            let next = match it {
                Item::Align(n) => pc.next_multiple_of(1 << n),
                Item::Half(_) => pc + 2,
                Item::Inst(m, ops) => pc + size(m, ops),
                Item::Label(_) => pc,
            };
            if pc + 64 >= at && pc <= at + 16 {
                eprintln!("{pc:#06x} {it:?}");
            }
            pc = next;
        }
    }
    let mut r = Ref::new(&p.image, &p.init, LOG_RAM_WORDS, Policy::Granule8);
    let mut last = std::collections::VecDeque::new();
    for _ in 0..1 << 16 {
        if r.halted {
            break;
        }
        let (i, len, name) = r.fetch();
        let pc = r.pc;
        r.step().unwrap();
        if r.pc != pc + len {
            last.push_back(format!("{pc:#06x} {name} {i:?} parcel {:#06x} -> {:#06x}", p.image[pc as usize / 4] >> (8 * (pc & 2)) & 0xffff, r.pc));
            if last.len() > 64 {
                last.pop_front();
            }
        }
    }
    for l in last {
        eprintln!("{l}");
    }
}

/// Plan Q1 evidence: the Zalrsc cases whose signature depends on the SC rule.
#[test]
fn act4_zalrsc_reservation_policy_evidence() {
    let Some(dir) = act_dir("Zalrsc") else {
        eprintln!("SKIPPED: riscv-arch-test rv64i/Zalrsc sources not found (set RISCV_ARCH_TEST_DIR)");
        return;
    };
    let mut report: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in ["Zalrsc-sc.w-00.S", "Zalrsc-sc.d-00.S", "Zalrsc-lr.w-00.S", "Zalrsc-lr.d-00.S"] {
        let p = assemble(&std::fs::read_to_string(dir.join(f)).unwrap());
        let sig_of = |policy: Policy| -> Vec<u64> {
            let mut r = Ref::new(&p.image, &p.init, LOG_RAM_WORDS, policy);
            for _ in 0..1 << 20 {
                if r.halted {
                    break;
                }
                r.step().unwrap();
            }
            assert_eq!((r.halted, r.cause), (true, 3));
            // The signature words, in test order.
            let base = p.sig as usize / 8;
            (0..p.sigupd_count).map(|i| r.word(base + i)).collect()
        };
        let granule = sig_of(Policy::Granule8);
        for policy in [Policy::Containment, Policy::ExactAddress] {
            let other = sig_of(policy);
            let diff: Vec<String> = (0..p.sig_case.len()).filter(|&i| other[i] != granule[i]).map(|i| p.sig_case[i].clone()).collect();
            let mut cases: Vec<String> = diff.clone();
            cases.dedup();
            eprintln!("{f}: Granule8 vs {policy:?}: {} signature words differ in {} cases {cases:?}", diff.len(), cases.len());
            report.insert(format!("{f} {policy:?}"), cases);
        }
    }
    // The 8-byte granule (Sail's rule, implemented) differs from containment (the M0 rule) and from
    // Jolt's exact-address rule on every SC.D after LR.W at the same address, which the granule lets
    // succeed: cp_custom_sc_lrsc's "prev lr.w" case and, since the generator's loop variable
    // `lr_insn` is left at "lr.w" after cp_custom_sc_lrsc (cp_custom_sc.py), every later custom case
    // of the sc.d file (after_sc, 4 after_store, 14 after_load). The other files agree under all
    // three rules (containment and exact-address differ only on LR.D -> SC.W at +4, which ACT4
    // does not test).
    for (k, v) in &report {
        if !k.contains("sc.d") {
            assert!(v.is_empty(), "{k}: {v:?}");
        }
    }
    for policy in ["Containment", "ExactAddress"] {
        let diff = &report[&format!("Zalrsc-sc.d-00.S {policy}")];
        assert_eq!(diff.len(), 20, "{policy}: {diff:?}");
        assert_eq!(diff[0], "Zalrsc_sc_d_cg_cp_custom_sc_lrsc_prev_lr_lr_w");
        assert!(diff[1..].iter().all(|c| c.starts_with("Zalrsc_sc_d_cg_cp_custom_sc_after_")), "{diff:?}");
    }
}
