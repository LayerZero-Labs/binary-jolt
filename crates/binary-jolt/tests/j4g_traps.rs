//! J4g (plan §4.4: the template lemmas of J8.2 and J8.3): the J8 templates (traps, CSRs, RV64A, EBREAK,
//! FENCE) as the table builder receives them from the three providers (`prover::templates::{traps::Traps,
//! atomic::Atomics, system::System}`), against the pin's tracer (`jolt_eei::reference`); premise P5J; the template premises of J9.2 and J6.3 that
//! concern the rows themselves.
//!
//! Each case runs one instruction on the tracer (a two-word program: the instruction, then `j .`) from a chosen state, and
//! runs the provider's template on a 128-cell register file from the same state by its W fields (the RV64IMAC protocol's modes and
//! flags, the shift kinds, the load and store selectors, the alignment masks, SINK branches). The cells x1..x31,
//! v32..v39, the PC and memory must agree; a tracer fault must be an unsatisfiable template run. The trap guest runs a
//! whole program on the tracer and compares every J8 instruction on the way.

use binary_jolt::zkvm::jolt_eei::ext::{self, Ext};
use binary_jolt::zkvm::jolt_eei::layout::{Layout, MemConfig, RAM_START};
use binary_jolt::zkvm::jolt_eei::reference::{minimal_elf, Reference};
use binary_jolt::zkvm::jolt_eei::Fixture;
use binary_jolt::zkvm::rom::atomic::{AKind, AOp};
use binary_jolt::zkvm::rom::Op;
use binary_jolt::zkvm::prover::cells;
use binary_jolt::zkvm::prover::table::wvec::{kflag, kmode};
use binary_jolt::zkvm::prover::templates::system::{self as sys, Kind, Row, T0, T3};
use binary_jolt::zkvm::prover::templates::{atomic, traps, Exit, Imm, Provided, Reg, Site, Template, TemplateProvider};
use binary_jolt::zkvm::prover::MAX_SEQ;

// ---------------------------------------------------------------------------------------------------------------------
// The tracer: one instruction
// ---------------------------------------------------------------------------------------------------------------------

const J_SELF: u32 = 0x0000_006f;
const ECALL: u32 = 0x0000_0073;
const MRET: u32 = 0x3020_0073;
const EBREAK: u32 = 0x0010_0073;
const FENCE: u32 = 0x0ff0_000f;

fn config() -> MemConfig {
    MemConfig {
        max_input_size: 64,
        max_trusted_advice_size: 64,
        max_untrusted_advice_size: 0,
        max_output_size: 64,
        stack_size: 4096,
        heap_size: 4096,
        program_size: 4096,
    }
}

fn layout() -> Layout {
    Layout::new(&config()).unwrap()
}

fn tracer(bytes: &[u8]) -> Reference {
    Reference::new(&minimal_elf(bytes), &config(), &Fixture::default()).unwrap()
}

/// The architectural state the comparison covers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    pc: u64,
    x: [u64; 32],
    reservation: [u64; 2],
    csr: [u64; 6],
    ram: Vec<u64>,
}

impl State {
    /// The tracer's state, with the RAM doublewords from `RAM_START` up to the heap end.
    fn of(r: &mut Reference) -> State {
        let x = r.cpu().x.map(|v| v as u64);
        let mmu = &mut r.cpu().mmu;
        let ram = (0..layout().ram_doublewords()).map(|k| mmu.memory.read_doubleword(RAM_START + 8 * k)).collect();
        State { pc: r.pc(), x: x[..32].try_into().unwrap(), reservation: [x[32], x[33]], csr: x[34..40].try_into().unwrap(), ram }
    }
}

/// The tracer runs `word` at RAM_START from `s`. `None`: the tracer faults.
fn tracer_step(word: u32, s: &State) -> Option<State> {
    let bytes: Vec<u8> = [word, J_SELF].iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut r = tracer(&bytes);
    let cpu = r.cpu();
    for (i, v) in s.x.iter().chain(&s.reservation).chain(&s.csr).enumerate().skip(1) {
        cpu.x[i] = *v as i64;
    }
    // The code doubleword stays the program's.
    for (k, &v) in s.ram.iter().enumerate().skip(1) {
        cpu.mmu.memory.write_doubleword(RAM_START + 8 * k as u64, v);
    }
    r.step().ok()?;
    let mut after = State::of(&mut r);
    after.ram[0] = s.ram[0];
    Some(after)
}

// ---------------------------------------------------------------------------------------------------------------------
// The providers, and a template run by its W fields on 128 cells
// ---------------------------------------------------------------------------------------------------------------------

fn providers() -> [&'static dyn TemplateProvider; 3] {
    [&traps::Traps, &atomic::Atomics, &sys::System]
}

fn site(word: u32) -> Site {
    Site { pc_a: RAM_START, len: 4, word }
}

/// J4g's answer for a site: `None` if no J4g provider claims it, else the template or the non-live reason. At most
/// one provider answers.
fn provide(site: &Site) -> Option<Result<Template, &'static str>> {
    let mut answers: Vec<Provided> = providers().iter().map(|p| p.provide(site)).filter(|a| *a != Provided::NotMine).collect();
    assert!(answers.len() <= 1, "{:#010x}: {} providers answer", site.word, answers.len());
    match answers.pop()? {
        Provided::Template(t) => Some(Ok(t)),
        Provided::NonLive(why) => Some(Err(why)),
        Provided::NotMine => unreachable!(),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Unsat(&'static str);

fn sext32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

fn cell(r: Reg, site: &Site) -> usize {
    match r {
        Reg::Cell(c) => c as usize,
        Reg::Rd => site.rd() as usize,
        Reg::Rs1 => site.rs1() as usize,
        Reg::Rs2 => site.rs2() as usize,
        Reg::Rs3 => panic!("no J8 template reads rs3"),
    }
}

/// Runs template `t` at `site` from `s` by its rows' W fields; returns the state and the cells 40..127.
fn run(t: &Template, site: &Site, s: &State) -> Result<(State, Vec<u64>), Unsat> {
    let l = layout();
    let mut c = [0u64; cells::COUNT];
    c[1..32].copy_from_slice(&s.x[1..]);
    c[32..34].copy_from_slice(&s.reservation);
    c[34..40].copy_from_slice(&s.csr);
    let mut ram = s.ram.clone();
    let (pc_a, len) = (site.pc_a, site.len as u64);
    let mut pc = pc_a.wrapping_add(len);
    // The doubleword of a memory row in RAM below the heap end and outside the stack canary for a store, else a
    // fault (J6.3's region check on these addresses, as the tracer's `load`/`store`).
    let dw = |a: u64, store: bool| -> Result<usize, Unsat> {
        if a < RAM_START || a >= l.heap_end {
            return Err(Unsat("memory row outside RAM"));
        }
        if store && a >= l.stack_end && a < l.stack_start() {
            return Err(Unsat("store into the stack canary"));
        }
        let k = ((a - RAM_START) >> 3) as usize;
        if k >= s.ram.len() {
            return Err(Unsat("memory row past the RAM"));
        }
        Ok(k)
    };
    for (i, tr) in t.rows.iter().enumerate() {
        let w = &tr.row;
        let f = |b: u32| w.flags & b != 0;
        assert!(f(kflag::LIVE), "row {i} is live");
        let imm = match tr.imm {
            Imm::Const(v) => v,
            Imm::PcA => pc_a,
            Imm::PcANext => pc_a.wrapping_add(len),
            Imm::Operand => panic!("no J8 template takes the decoded immediate"),
        };
        let a = c[cell(tr.ra1, site)];
        let b = if f(kflag::USE_IMM) { imm } else { c[cell(tr.ra2, site)] };
        let lt = if f(kflag::SGN) { (a as i64) < (b as i64) } else { a < b };
        if f(kflag::BR_EQ) || f(kflag::BR_LT) {
            assert!(tr.sink, "row {i}: a J8 conditional branch is a SINK assertion");
            let cond = if f(kflag::BR_EQ) { a == b } else { lt };
            if cond ^ f(kflag::BR_INV) {
                return Err(Unsat("SINK branch taken"));
            }
        }
        let mut loaded = None;
        if f(kflag::MEM) {
            let addr = a.wrapping_add(imm);
            let mask = (f(kflag::M1) as u64) | (f(kflag::M2) as u64) << 1 | (f(kflag::M3) as u64) << 2;
            if addr & mask != 0 {
                return Err(Unsat("misaligned"));
            }
            let k = dw(addr & !7, f(kflag::STORE))?;
            let off = (addr & 7) * 8;
            let old = ram[k];
            if f(kflag::LD) {
                assert_eq!(w.q_ld.count_ones(), 1, "row {i}: one load kind");
                let (bytes, signed) = [(1, true), (2, true), (4, true), (8, true), (1, false), (2, false), (4, false)][w.q_ld.trailing_zeros() as usize];
                let raw = if bytes == 8 { old } else { (old >> off) & ((1u64 << (8 * bytes)) - 1) };
                let shift = 64 - 8 * bytes;
                loaded = Some(if signed { (((raw << shift) as i64) >> shift) as u64 } else { raw });
            }
            if f(kflag::STORE) {
                assert_eq!(w.q_st.count_ones(), 1, "row {i}: one store kind");
                let bytes = 1u64 << w.q_st.trailing_zeros();
                let lane = if bytes == 8 { u64::MAX } else { ((1u64 << (8 * bytes)) - 1) << off };
                ram[k] = (old & !lane) | ((c[cell(tr.ra2, site)] << off) & lane);
            }
        }
        let value = match w.mode {
            0 => None,
            m => {
                assert_eq!(m.count_ones(), 1, "row {i}: a one-hot mode");
                let sum = if f(kflag::SUB) { a.wrapping_sub(b) } else { a.wrapping_add(b) };
                Some(match m.trailing_zeros() {
                    kmode::ADD => sum,
                    kmode::ADDW => sext32(sum),
                    kmode::LT => lt as u64,
                    kmode::AND => a & b,
                    kmode::OR => a | b,
                    kmode::XOR => a ^ b,
                    kmode::IMM => imm,
                    kmode::LINK => pc_a.wrapping_add(len),
                    k @ (kmode::SHIFT | kmode::SHIFTW) => {
                        assert_eq!(w.q_kind.count_ones(), 1, "row {i}: one shift kind");
                        let kind = w.q_kind.trailing_zeros();
                        assert_eq!(kind < 3, k == kmode::SHIFT, "row {i}: the shift kind matches the mode");
                        match kind {
                            0 => a << (b & 63),
                            1 => a >> (b & 63),
                            2 => ((a as i64) >> (b & 63)) as u64,
                            3 => sext32((a as u32 as u64) << (b & 31)),
                            4 => sext32(((a as u32) >> (b & 31)) as u64),
                            _ => sext32(((a as u32 as i32) >> (b & 31)) as u32 as u64),
                        }
                    }
                    kmode::LOAD => loaded.expect("mode LOAD on a reading row"),
                    other => panic!("row {i}: mode {other} in a J8 template"),
                })
            }
        };
        if f(kflag::JUMP) {
            assert_eq!(i, t.rows.len() - 1, "a jump is the last row");
            pc = if f(kflag::JALR) { a.wrapping_add(imm) & !1 } else { pc_a.wrapping_add(imm) };
        }
        let d = cell(tr.wd, site);
        if let (Some(v), true) = (value, d != 0) {
            c[d] = v;
        }
    }
    let mut x = [0u64; 32];
    x[1..].copy_from_slice(&c[1..32]);
    let state = State { pc, x, reservation: [c[32], c[33]], csr: c[34..40].try_into().unwrap(), ram };
    Ok((state, c[40..].to_vec()))
}

/// The premises of J9.2 and J6.3 that concern a template's rows by themselves (J4b1's builder checks them again with
/// placement): live rows, P_mem, P1, P4J.3 and P4J.5, SINK branches, exit kinds, and register operands (x0 and
/// cells >= 32 fixed, guest cells only as the site's operands).
fn premises(t: &Template, site: &Site) -> Result<(), String> {
    let m = t.rows.len().checked_sub(1).ok_or("an empty template")?;
    if m > MAX_SEQ {
        return Err(format!("{m} sequence rows > MAX_SEQ"));
    }
    let system = site.word & 0x7f == 0x73;
    for (i, tr) in t.rows.iter().enumerate() {
        let w = &tr.row;
        let f = |b: u32| w.flags & b != 0;
        let err = |what: &str| Err(format!("row {i}: {what}"));
        if !f(kflag::LIVE) || !f(kflag::LAST) {
            return err("not live with last = 1");
        }
        if f(kflag::STRAP) || f(kflag::EBREAK) || f(kflag::ODD) || f(kflag::HALT_OK) || f(kflag::XR) {
            return err("strap, ebreak, or a placement or C bit set (P4J.3)");
        }
        if w.mode.count_ones() > 1 || w.mode & (1 << kmode::LINK) != 0 || w.mode >> kmode::ADVICE != 0 {
            return err("not one-hot-or-zero over the RV64IMAC protocol's modes without LINK (P4J.3)");
        }
        if w.mode != 0 && tr.wd == Reg::Cell(0) {
            return err("a mode with wd = x0 (J8.1: a row with rd = x0 writes nothing)");
        }
        if f(kflag::MEM) != (f(kflag::LD) || f(kflag::STORE)) || f(kflag::STORE) != (w.q_st != 0) {
            return err("P_mem (a) or (b)");
        }
        if w.mode & (1 << kmode::LOAD) != 0 && !f(kflag::LD) {
            return err("P_mem (c): mode LOAD without ld");
        }
        if f(kflag::LD) != (w.q_ld != 0) {
            return err("ld without exactly a load selector");
        }
        if f(kflag::BR_EQ) && f(kflag::USE_IMM) {
            return err("P1");
        }
        if (w.ra1, w.ra2, w.wd, w.imm, w.pc4, w.target) != (0, 0, 0, 0, 0, 0) || w.mop != 0 {
            return err("a register, immediate, pc4, target or mop field in the W row");
        }
        for r in [tr.ra1, tr.ra2, tr.wd] {
            match r {
                Reg::Cell(c) if c != 0 && c < cells::GUEST_END => return err("a guest cell as a fixed cell"),
                Reg::Cell(c) if c as usize >= cells::COUNT => return err("a cell outside the register file"),
                Reg::Rs3 => return err("rs3"),
                Reg::Rs2 if system => return err("rs2 of a SYSTEM word (part of the CSR number)"),
                _ => {}
            }
        }
        let branch = f(kflag::BR_EQ) || f(kflag::BR_LT) || f(kflag::BR_INV);
        if tr.sink {
            if !(f(kflag::BR_EQ) || f(kflag::BR_LT)) || f(kflag::JUMP) || f(kflag::JALR) || w.mode != 0 || f(kflag::MEM) {
                return err("a SINK row that is not a pure conditional branch");
            }
        } else if branch {
            return err("a conditional branch to a static target");
        } else if f(kflag::JUMP) && i != m {
            return err("a jump before the last row");
        }
    }
    let last = &t.rows[m];
    let lf = |b: u32| last.row.flags & b != 0;
    match t.exit {
        Exit::RegisterJump => {
            let jalr = lf(kflag::JUMP) && lf(kflag::JALR) && lf(kflag::USE_IMM) && last.row.mode == 0;
            let on = matches!(last.ra1, Reg::Cell(cells::MTVEC) | Reg::Cell(cells::MEPC));
            if m == 0 || !jalr || last.imm != Imm::Const(0) || last.wd != Reg::Cell(0) || !on {
                return Err("exit (b) without `JALR x0, 0(v34 or v36)` as the last row".into());
            }
        }
        Exit::Sequential if m > 0 && lf(kflag::JUMP) => return Err("exit (a) ending in a jump".into()),
        Exit::Sequential if lf(kflag::JALR) => return Err("a one-row template with a register jump".into()),
        Exit::Sequential => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// Comparing with the tracer
// ---------------------------------------------------------------------------------------------------------------------

/// J8.1's invariants on the CSR cells: mstatus within MIE | MPIE, bit 1 of mtvec 0, bit 0 of mepc 0.
fn invariants(s: &State) -> Result<(), String> {
    let csr = &s.csr;
    match () {
        _ if csr[ext::MSTATUS] & !0x88 != 0 => Err(format!("mstatus {:#x} outside MIE | MPIE", csr[ext::MSTATUS])),
        _ if csr[ext::MTVEC] & 2 != 0 => Err(format!("mtvec {:#x} with bit 1 set", csr[ext::MTVEC])),
        _ if csr[ext::MEPC] & 1 != 0 => Err(format!("mepc {:#x} odd", csr[ext::MEPC])),
        _ => Ok(()),
    }
}

/// Runs `site` on the tracer (at RAM_START) and as template `t` from `s`. `Ok(faulted)` when they agree (or both fail) and
/// the result keeps J8.1's invariants, else what differs.
fn agree(site: &Site, t: &Template, s: &State) -> Result<bool, String> {
    let want = tracer_step(site.word, s);
    let got = run(t, site, s);
    match (want, got) {
        (Some(w), Ok((g, _))) => {
            let fields = [("pc", g.pc == w.pc), ("x1..x31", g.x == w.x), ("v32, v33", g.reservation == w.reservation), ("v34..v39", g.csr == w.csr), ("memory", g.ram == w.ram)];
            match fields.iter().find(|f| !f.1) {
                Some((name, _)) => Err(format!("{name} differs")),
                None => invariants(&g).map(|()| false),
            }
        }
        (None, Err(_)) => Ok(true),
        (w, g) => Err(format!("the tracer {} but the template {}", if w.is_some() { "succeeds" } else { "faults" }, if g.is_ok() { "is satisfiable" } else { "is unsatisfiable" })),
    }
}

/// The template J4g provides for `site`, after P5J on its instance and the row premises; it must be the instance's.
fn template(site: &Site, what: &str) -> Template {
    let t = match provide(site) {
        Some(Ok(t)) => t,
        Some(Err(why)) => panic!("{what}: {:#010x} is non-live: {why}", site.word),
        None => panic!("{what}: no J4g provider claims {:#010x}", site.word),
    };
    premises(&t, site).unwrap_or_else(|e| panic!("{what}: {e}"));
    if let Some(inst) = sys::instance(&ext::decode(site.word)) {
        inst.p5j().unwrap_or_else(|e| panic!("{what}: P5J: {e}"));
        assert_eq!(inst.template(), t, "{what}: the provider's template is the instance's");
    }
    t
}

/// Runs `word` on the tracer and as J4g's template; asserts they agree. Returns whether the tracer faulted.
fn check(word: u32, s: &State, what: &str) -> bool {
    let site = site(word);
    let t = template(&site, what);
    agree(&site, &t, s).unwrap_or_else(|e| panic!("{what}: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// A random state with J8.1's invariants: mstatus ⊆ 0x88, bit 1 of mtvec 0, bit 0 of mepc 0.
fn random_state(r: &mut Rng) -> State {
    let mut x = [0u64; 32];
    for v in x.iter_mut().skip(1) {
        *v = r.next();
    }
    let mut csr = [0u64; 6];
    for v in csr.iter_mut() {
        *v = r.next();
    }
    csr[ext::MSTATUS] &= 0x88;
    csr[ext::MTVEC] &= !2;
    csr[ext::MEPC] &= !1;
    let ram = vec![0u64; layout().ram_doublewords() as usize].into_iter().map(|_| r.next()).collect();
    State { pc: RAM_START, x, reservation: [r.next(), r.next()], csr, ram }
}

fn csr_word(set: bool, csr: u16, rd: u8, rs1: u8) -> u32 {
    ((csr as u32) << 20) | ((rs1 as u32) << 15) | (if set { 2 } else { 1 } << 12) | ((rd as u32) << 7) | 0x73
}

fn amo_word(op: AOp, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (op.funct5() << 27) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | ((if op.wide() { 3 } else { 2 }) << 12) | ((rd as u32) << 7) | 0x2f
}

/// x values that exercise the formulas: reserved and legal mtvec MODEs, odd mepc, MIE/MPIE combinations.
fn interesting(r: &mut Rng) -> Vec<u64> {
    let mut v = vec![0, 1, 2, 3, 8, 0x80, 0x88, 0x1800, !0, !1, !2, !3, 0x8000_0000, 0x8000_0002, 0x8000_0003];
    v.extend((0..6).map(|_| r.next()));
    v
}

#[test]
fn csr_cells_are_jolts_virtual_registers() {
    let names = [(ext::MTVEC, cells::MTVEC), (ext::MEPC, cells::MEPC), (ext::MCAUSE, cells::MCAUSE), (ext::MTVAL, cells::MTVAL), (ext::MSTATUS, cells::MSTATUS)];
    for (i, c) in names {
        assert_eq!(sys::csr_cell(i), c, "{}", ext::CSRS[i].1);
    }
    assert_eq!(sys::csr_cell(1), cells::MSCRATCH);
    assert_eq!((T0, T3), (cells::TEMP_START, cells::TEMP_START + 3));
}

#[test]
fn csr_templates_equal_the_tracer_on_every_operand_case() {
    let mut r = Rng(0x5EED_0001);
    let mut cases = 0;
    for set in [false, true] {
        for (i, &(csr, name)) in ext::CSRS.iter().enumerate() {
            for (rd, rs1) in [(0u8, 0u8), (0, 6), (5, 0), (5, 6), (6, 6), (7, 7), (1, 31), (31, 1)] {
                for x in interesting(&mut r) {
                    let mut s = random_state(&mut r);
                    s.x[rs1 as usize] = if rs1 == 0 { 0 } else { x };
                    // The old CSR value: legal values and the invariants' corners.
                    s.csr[i] = match i {
                        ext::MSTATUS => [0, 8, 0x80, 0x88][(r.next() & 3) as usize],
                        ext::MTVEC => r.next() & !2,
                        ext::MEPC => r.next() & !1,
                        _ => r.next(),
                    };
                    check(csr_word(set, csr, rd, rs1), &s, &format!("CSRR{} x{rd}, {name}, x{rs1}, x = {x:#x}", if set { "S" } else { "W" }));
                    cases += 1;
                }
            }
        }
    }
    eprintln!("J4g: {cases} CSRRW/CSRRS cases equal the tracer");
}

#[test]
fn ecall_and_mret_round_trips_equal_the_tracer() {
    let mut r = Rng(0x5EED_0002);
    for k in 0..400 {
        let mut s = random_state(&mut r);
        s.csr[ext::MSTATUS] = [0, 8, 0x80, 0x88][k % 4];
        assert!(!check(ECALL, &s, &format!("ECALL {k}")));
        assert!(!check(MRET, &s, &format!("MRET {k}")));
        // A round trip: ECALL, then MRET from the trap state, as the tracer.
        let after = tracer_step(ECALL, &s).unwrap();
        assert_eq!(after.csr[ext::MEPC], RAM_START);
        assert!(!check(MRET, &after, &format!("MRET after ECALL {k}")));
    }
}

#[test]
fn ebreak_and_fence_are_one_row() {
    let s = random_state(&mut Rng(0x5EED_0003));
    assert!(!check(EBREAK, &s, "EBREAK"));
    for word in [EBREAK, FENCE, 0x8330_000f] {
        let t = template(&site(word), "one row");
        assert_eq!(t.rows.len(), 1);
        assert_eq!((t.rows[0].row.mode, t.rows[0].wd), (0, Reg::Cell(0)), "{word:#010x} writes no register");
    }
    // C.EBREAK (expanded, two bytes) jumps to its own PC.
    let c_ebreak = Site { pc_a: RAM_START + 6, len: 2, word: EBREAK };
    let t = template(&c_ebreak, "C.EBREAK");
    let s1 = State { pc: c_ebreak.pc_a, ..s.clone() };
    assert_eq!(run(&t, &c_ebreak, &s1).unwrap().0, s1);
    // FENCE changes nothing but the PC.
    let fence = site(FENCE);
    let (after, _) = run(&template(&fence, "FENCE"), &fence, &s).unwrap();
    assert_eq!(after, State { pc: RAM_START + 4, ..s });
}

#[test]
fn rv64a_templates_equal_the_tracer_including_faults() {
    let mut r = Rng(0x5EED_0004);
    let l = layout();
    let heap = l.heap_end - 256;
    let (mut cases, mut faults) = (0, 0);
    for wide in [false, true] {
        for kind in [AKind::Lr, AKind::Sc, AKind::Swap, AKind::Add, AKind::Xor, AKind::And, AKind::Or, AKind::Min, AKind::Max, AKind::Minu, AKind::Maxu] {
            let op = AOp::new(kind, wide);
            for (rd, rs1, rs2) in [(5u8, 6u8, 7u8), (0, 6, 7), (6, 6, 7), (7, 6, 7), (5, 6, 6), (6, 6, 6), (5, 6, 0)] {
                let rs2 = if kind == AKind::Lr { 0 } else { rs2 };
                for trial in 0..24 {
                    let mut s = random_state(&mut r);
                    let off = (r.next() % 16) * 8 + if wide { 0 } else { (r.next() & 1) * 4 };
                    let addr = match trial {
                        0 => heap + off + 1,                // misaligned
                        1 => heap + off + 2,                // misaligned (.W: aligned to 2 only)
                        2 => 0x7fff_fff0,                   // below RAM_START (LR/SC fault)
                        _ => heap + off,
                    };
                    if trial == 2 && !matches!(kind, AKind::Lr | AKind::Sc) {
                        continue; // AMOs below RAM_START are J6.3's device region (J4a), not J8's
                    }
                    s.x[rs1 as usize] = addr;
                    if rs2 != rs1 && rs2 != 0 {
                        s.x[rs2 as usize] = if trial % 3 == 0 { r.next() & 0xffff_ffff } else { r.next() };
                    }
                    // Reservations: matching, the other width's, or stale.
                    match trial % 4 {
                        0 => s.reservation = [addr, addr],
                        1 => s.reservation = if wide { [addr, 0] } else { [0, addr] },
                        2 => s.reservation = [addr ^ 8, addr ^ 8],
                        _ => {}
                    }
                    let what = format!("{} x{rd}, x{rs2}, (x{rs1} = {addr:#x}) trial {trial}", op.name());
                    faults += check(amo_word(op, rd, rs1, rs2), &s, &what) as usize;
                    cases += 1;
                }
            }
        }
    }
    eprintln!("J4g: {cases} RV64A cases equal the tracer ({faults} faults, all unsatisfiable templates)");
    assert!(faults > 0);
}

#[test]
fn sc_after_lr_and_intervening_sc_as_the_tracer() {
    // LR.W then SC.W succeeds; a second SC.W fails (both reservations cleared); LR.W then SC.D fails (v33 = 0).
    let mut r = Rng(0x5EED_0005);
    let addr = layout().heap_end - 128;
    for (first, second, ok) in [(AOp::new(AKind::Lr, false), AOp::new(AKind::Sc, false), true), (AOp::new(AKind::Lr, true), AOp::new(AKind::Sc, true), true), (AOp::new(AKind::Lr, true), AOp::new(AKind::Sc, false), true), (AOp::new(AKind::Lr, false), AOp::new(AKind::Sc, true), false)] {
        let mut s = random_state(&mut r);
        s.x[6] = addr;
        let lr = amo_word(first, 5, 6, 0);
        check(lr, &s, "LR");
        let s1 = tracer_step(lr, &s).unwrap();
        let sc = amo_word(second, 8, 6, 7);
        check(sc, &s1, "SC");
        let s2 = tracer_step(sc, &s1).unwrap();
        assert_eq!(s2.x[8], !ok as u64, "{} then {}", first.name(), second.name());
        check(sc, &s2, "SC after SC");
        assert_eq!(tracer_step(sc, &s2).unwrap().x[8], 1, "an intervening SC clears the reservation");
    }
}

/// LR and SC below `RAM_START` fail on their second row, the SINK assertion GEU(rs1, RAM_START) (J8.3, J12.2), not
/// on a memory row: in Jolt a load below `RAM_START` may be a legal read of the I/O region (J6.3), which this
/// harness's memory model does not have, so the assertion is checked by itself here.
#[test]
fn lr_sc_range_check_is_the_sink_row() {
    let s = random_state(&mut Rng(0x5EED_0007));
    for op in [AOp::new(AKind::Lr, false), AOp::new(AKind::Lr, true), AOp::new(AKind::Sc, false), AOp::new(AKind::Sc, true)] {
        let site = site(amo_word(op, 5, 6, if op.kind() == AKind::Lr { 0 } else { 7 }));
        let t = template(&site, op.name());
        let row = t.rows[1];
        assert!(row.sink && row.ra1 == Reg::Rs1 && row.imm == Imm::Const(RAM_START), "{}: row 1 is GEU(rs1, RAM_START)", op.name());
        let alone = Template { rows: vec![row], exit: Exit::Sequential };
        for (x6, ok) in [(RAM_START - 8, false), (0, false), (RAM_START - 1, false), (RAM_START, true), (u64::MAX, true)] {
            let mut s1 = s.clone();
            s1.x[6] = x6;
            assert_eq!(run(&alone, &site, &s1).is_ok(), ok, "{}: GEU({x6:#x}, RAM_START)", op.name());
        }
        if op.kind() == AKind::Lr {
            let mut s1 = s.clone();
            s1.x[6] = RAM_START - 16;
            assert_eq!(run(&t, &site, &s1).unwrap_err(), Unsat("SINK branch taken"), "LR stops before its load");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The providers
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn providers_claim_exactly_the_j8_words() {
    let mut live = vec![ECALL, EBREAK, MRET, FENCE, 0x8330_000f];
    for set in [false, true] {
        for &(csr, _) in &ext::CSRS {
            live.push(csr_word(set, csr, 5, 6));
        }
    }
    for wide in [false, true] {
        for kind in [AKind::Lr, AKind::Sc, AKind::Swap, AKind::Add, AKind::Xor, AKind::And, AKind::Or, AKind::Min, AKind::Max, AKind::Minu, AKind::Maxu] {
            live.push(amo_word(AOp::new(kind, wide), 5, 6, if kind == AKind::Lr { 0 } else { 7 }));
        }
    }
    for word in live {
        assert!(matches!(provide(&site(word)), Some(Ok(_))), "{word:#010x} has a template");
    }
    let mut non_live = vec![
        0x1050_0073, // WFI
        0x1020_0073, // SRET
        0x0000_100f, // FENCE.I
        0x0000_200f, // MISC-MEM funct3 2
        0x0000_4073, // SYSTEM funct3 4
        0x0020_0073, // URET
        amo_word(AOp::new(AKind::Lr, true), 5, 6, 7), // LR with rs2 != 0
        0x1000_0000 | (6 << 15) | (5 << 7) | (1 << 12) | 0x2f, // AMO funct3 1
        (0b00101 << 27) | (6 << 15) | (5 << 7) | (2 << 12) | 0x2f, // AMO funct5 5
    ];
    for csr in [0x301u16, 0x344, 0xf14, 0x304, 0x7b0] {
        non_live.extend([csr_word(false, csr, 5, 6), csr_word(true, csr, 5, 6)]);
    }
    for f3 in [3u32, 5, 6, 7] {
        non_live.push((0x305 << 20) | (6 << 15) | (f3 << 12) | (5 << 7) | 0x73); // CSRRC, CSRRWI, CSRRSI, CSRRCI
    }
    for word in non_live {
        assert!(matches!(provide(&site(word)), Some(Err(_))), "{word:#010x} is non-live");
    }
    // Plain RV64IMC words, M rows, inlines and 0x5B rows are not J4g's.
    for word in [0x00b5_0533, 0x0015_0513, 0x0005_2503, J_SELF, 0x0000_0537, 0x02b5_0533, 0x0000_000b, 0x0000_002b, 0x0000_005b, 0x0000_105b] {
        assert!(provide(&site(word)).is_none(), "{word:#010x} is not J4g's");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// P5J
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn p5j_holds_for_every_template_and_refuses_forged_rows() {
    // Every J8 instance passes with its own operands and named cells.
    for set in [false, true] {
        for csr in 0..6 {
            for (rd, rs1) in [(0u8, 0u8), (5, 6), (6, 6), (0, 6), (5, 0)] {
                sys::instance(&Ext::Csr { set, csr, rd, rs1 }).unwrap().p5j().unwrap();
            }
        }
    }
    // A plain instruction's row addressing a cell >= 32 is refused (guest rows reach only x0..x31).
    for cell in [32u8, 33, 34, 39, 40, 63, 64, 127] {
        let forged = [Row::r(Op::Add, 5, cell, 6)];
        assert!(sys::p5j(&forged, &[5, 6], &[]).is_err(), "a guest row reading cell {cell}");
        let forged = [Row::i(Op::Addi, cell, 5, 0)];
        assert!(sys::p5j(&forged, &[5], &[]).is_err(), "a guest row writing cell {cell}");
    }
    // A template that reads a temporary before writing it, or names a cell outside its set, is refused.
    assert!(sys::p5j(&[Row::r(Op::Add, 5, T0, 6)], &[5, 6], &[T0]).is_err());
    assert!(sys::p5j(&[Row::i(Op::Addi, T0, 6, 0), Row::r(Op::Add, 5, T0, T3)], &[5, 6], &[T0, T3]).is_err());
    let mut ecall = sys::instance(&Ext::Ecall).unwrap();
    ecall.named = atomic::NAMED.to_vec();
    assert!(ecall.p5j().is_err(), "only J8's trap templates name the CSR cells");
    // Per instance (review j4g-n2): a CSR template whose rows touch another CSR is refused by P5J itself.
    for set in [false, true] {
        let mut mepc = sys::instance(&Ext::Csr { set, csr: ext::MEPC, rd: 5, rs1: 6 }).unwrap();
        mepc.p5j().unwrap();
        mepc.rows.push(Row::i(Op::Addi, cells::MSTATUS, cells::MSTATUS, 0));
        assert!(mepc.p5j().is_err(), "a mepc template writing mstatus");
    }
    let mut mret = sys::instance(&Ext::Mret).unwrap();
    mret.rows.insert(0, Row::i(Op::Addi, cells::MTVEC, 0, 0));
    assert!(mret.p5j().is_err(), "an MRET touching mtvec");
    // RV64A per instance: every kind passes with its own cells, and a row on a cell its kind does not name is refused
    // (an LR on a temporary, an AMOADD or AMOMIN on a reservation, an AMOSWAP on t0, an AMOMIN.D on t3).
    // (LR's rs2 field is zero: other values are not an LR encoding.)
    let amo = |op: AOp| {
        let rs2 = if matches!(op.kind(), AKind::Lr) { 0 } else { 7 };
        sys::instance(&ext::decode(amo_word(op, 5, 6, rs2))).unwrap_or_else(|| panic!("{op:?}: an RV64A instance"))
    };
    for op in AOp::ALL {
        amo(op).p5j().unwrap_or_else(|e| panic!("{op:?}: {e}"));
    }
    for (op, cell) in [
        (AOp::LrW, T0),
        (AOp::LrD, T3),
        (AOp::AmoaddW, cells::RES_W),
        (AOp::AmoxorD, cells::RES_D),
        (AOp::AmominW, cells::RES_W),
        (AOp::AmoswapD, T0),
        (AOp::AmominD, T3),
    ] {
        let mut forged = amo(op);
        forged.rows.insert(0, Row::i(Op::Addi, cell, 0, 0));
        assert!(forged.p5j().is_err(), "{op:?} writing cell {cell}");
    }
    for (op, cell) in [(AOp::LrW, cells::RES_D), (AOp::ScD, cells::RES_W), (AOp::AmoaddW, T0), (AOp::AmominW, T3)] {
        let mut named = amo(op);
        named.rows.insert(0, Row::i(Op::Addi, cell, 0, 0));
        named.p5j().unwrap_or_else(|e| panic!("{op:?} writing its own cell {cell}: {e}"));
    }
    // A guest-operand row that is not among the instruction's operands is refused.
    assert!(sys::p5j(&[Row::r(Op::Add, 5, 9, 6)], &[5, 6], &[]).is_err());
}

// ---------------------------------------------------------------------------------------------------------------------
// Mutation check: the comparison catches a wrong row
// ---------------------------------------------------------------------------------------------------------------------

/// Each template mutated in one row (a constant, an operand, a dropped or reordered row) disagrees with the tracer on some
/// state of the random sweep: the equality tests above would fail without the row being right.
#[test]
fn template_mutations_are_detected() {
    let mut r = Rng(0x5EED_0006);
    let heap = layout().heap_end - 256;
    type Mutate = fn(&mut Vec<Row>);
    let cases: Vec<(&str, u32, Mutate)> = vec![
        ("ECALL: mcause 11 -> 8", ECALL, |v| v[1].imm = Imm::Const(8)),
        ("ECALL: MPIE shift 4 -> 3", ECALL, |v| v[4].imm = Imm::Const(3)),
        ("ECALL: mepc row dropped", ECALL, |v| {
            v.remove(0);
        }),
        ("MRET: MPIE 0x80 -> 0x08", MRET, |v| v[1].imm = Imm::Const(0x08)),
        ("MRET: rows swapped", MRET, |v| v.swap(0, 1)),
        ("CSRRW mtvec: MODE mask bit 2 -> 1", csr_word(false, 0x305, 5, 6), |v| v[3].imm = Imm::Const(1)),
        ("CSRRW mstatus: 0x88 -> 0x8", csr_word(false, 0x300, 5, 6), |v| v[2].imm = Imm::Const(0x8)),
        ("CSRRW mepc: READ after WRITE", csr_word(false, 0x341, 6, 6), |v| v.swap(1, 2)),
        ("CSRRS mepc: LEGAL dropped", csr_word(true, 0x341, 5, 6), |v| {
            v.remove(2);
        }),
        ("CSRRS mstatus: read without MPP", csr_word(true, 0x300, 5, 6), |v| v[1].imm = Imm::Const(0)),
        ("SC.W: the doubleword reservation", amo_word(AOp::new(AKind::Sc, false), 5, 6, 7), |v| v[2].rs1 = 33),
        ("SC.D: v32 not cleared", amo_word(AOp::new(AKind::Sc, true), 5, 6, 7), |v| {
            v.remove(10);
        }),
        ("LR.W: v33 <- rs1", amo_word(AOp::new(AKind::Lr, false), 5, 6, 0), |v| v[2] = Row::i(Op::Addi, 33, 6, 0)),
        ("AMOMAX.W: ADDIW -> ADDI (no sign extension)", amo_word(AOp::new(AKind::Max, false), 5, 6, 7), |v| v[1].kind = Kind::Row(Op::Addi)),
        ("AMOMINU.D: SLTU -> SLT", amo_word(AOp::new(AKind::Minu, true), 5, 6, 7), |v| v[1].kind = Kind::Row(Op::Slt)),
        ("AMOADD.W: ADD -> XOR", amo_word(AOp::new(AKind::Add, false), 5, 6, 7), |v| v[1].kind = Kind::Row(Op::Xor)),
        ("AMOSWAP.W: LW -> LD", amo_word(AOp::new(AKind::Swap, false), 5, 6, 7), |v| v[0].kind = Kind::Row(Op::Ld)),
    ];
    for (name, word, mutate) in cases {
        let mut inst = sys::instance(&ext::decode(word)).unwrap();
        mutate(&mut inst.rows);
        let t = inst.template();
        let caught = (0..64).any(|k| {
            let mut s = random_state(&mut r);
            s.x[6] = if word & 0x7f == 0x2f { heap + 8 * (k % 16) as u64 + 4 * (k / 16 % 2) as u64 } else { [0x8000_0002u64, 0x8000_0001, r.next(), 0x1800][k % 4] };
            s.csr[ext::MSTATUS] = [0, 8, 0x80, 0x88][k % 4];
            s.reservation = match k % 3 {
                0 => [s.x[6], s.x[6]],
                1 => [s.x[6], 0],
                _ => [0, s.x[6]],
            };
            agree(&site(word), &t, &s).is_err()
        });
        assert!(caught, "{name}: the mutation is not detected");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A trapping guest, step by step
// ---------------------------------------------------------------------------------------------------------------------

const C_NOP: u16 = 0x0001;
const MSTATUS_CSR: u16 = 0x300;
const MTVEC_CSR: u16 = 0x305;
const MSCRATCH_CSR: u16 = 0x340;
const MEPC_CSR: u16 = 0x341;
const MCAUSE_CSR: u16 = 0x342;
const MTVAL_CSR: u16 = 0x343;

fn auipc(rd: u32, imm20: u32) -> u32 {
    0x17 | (rd << 7) | ((imm20 & 0xfffff) << 12)
}

/// Parcels of a program at RAM_START.
#[derive(Default)]
struct Asm(Vec<u16>);

impl Asm {
    fn at(&self) -> u64 {
        2 * self.0.len() as u64
    }
    fn w(&mut self, word: u32) -> &mut Asm {
        self.0.extend([word as u16, (word >> 16) as u16]);
        self
    }
    fn c(&mut self, parcel: u16) -> &mut Asm {
        self.0.push(parcel);
        self
    }
}

/// A miniature of the generated trap guest (an external generator), plus RV64A: the spec's mtvec WARL examples,
/// an aliased CSRRW and CSRRS, mstatus and mepc legalisation, the mscratch swap idiom, raw mcause and mtval, three
/// ECALLs into a handler that reads the trap CSRs and returns with MRET to mepc + 4 (the third from an address 2 mod
/// 4), and LR/SC/AMOs on doubleword `cell`. Returns the parcels, the handler's offset and the offset of the final
/// `j .`; `handler` is the handler's offset (a fixed point: the code before it does not depend on it).
fn trap_guest(handler: u64, cell: u64) -> (Vec<u16>, u64, u64) {
    use binary_jolt::zkvm::rom::enc::{addi, sword};
    let csrrw = |csr, rd, rs1| csr_word(false, csr, rd, rs1);
    let csrrs = |csr, rd, rs1| csr_word(true, csr, rd, rs1);
    let mut a = Asm::default();
    // x5 = the handler; mtvec := x5 (MODE 0).
    a.w(auipc(5, 0)).w(addi(5, 5, handler as i32)).w(csrrw(MTVEC_CSR, 0, 5));
    // The spec's examples from mtvec = 5: CSRRW 3 -> 1, 10 -> 9; CSRRS 3 -> 5, 10 -> 13 (read into x19..x22).
    for (set, v, rd) in [(false, 3, 19), (false, 10, 20), (true, 3, 21), (true, 10, 22)] {
        a.w(addi(7, 0, 5)).w(csrrw(MTVEC_CSR, 0, 7)).w(addi(7, 0, v)).w(csr_word(set, MTVEC_CSR, 0, 7)).w(csrrs(MTVEC_CSR, rd, 0));
    }
    // All ones (x23), then an aliased CSRRW: x27 := mtvec, mtvec := handler | 1 (vectored: ECALL still goes to BASE).
    a.w(addi(7, 0, -1)).w(csrrw(MTVEC_CSR, 0, 7)).w(csrrs(MTVEC_CSR, 23, 0));
    a.w(addi(27, 5, 1)).w(csrrw(MTVEC_CSR, 27, 27));
    // mstatus: all ones keeps MIE | MPIE (x24 = the old value with MPP, x25 = 0x1888); clear; CSRRS sets MIE.
    a.w(addi(7, 0, -1)).w(csrrw(MSTATUS_CSR, 24, 7)).w(csrrs(MSTATUS_CSR, 25, 0)).w(csrrw(MSTATUS_CSR, 0, 0));
    a.w(addi(7, 0, 8)).w(csrrs(MSTATUS_CSR, 0, 7));
    // mepc: a write of 3 reads 2 (x26); an aliased CSRRS x9, mepc, x9 with x9 = 5 (x9 = 2, mepc = 6).
    a.w(addi(7, 0, 3)).w(csrrw(MEPC_CSR, 0, 7)).w(csrrs(MEPC_CSR, 26, 0)).w(addi(9, 0, 5)).w(csrrs(MEPC_CSR, 9, 9));
    // mscratch = -7; the swap idiom `csrrw tp, mscratch, tp` twice (x18 = -7, tp = 0x55); CSRRS x0, mscratch, x0.
    a.w(addi(7, 0, -7)).w(csrrw(MSCRATCH_CSR, 0, 7)).w(addi(4, 0, 0x55)).w(csrrw(MSCRATCH_CSR, 4, 4));
    a.w(addi(18, 4, 0)).w(csrrw(MSCRATCH_CSR, 4, 4)).w(csrrs(MSCRATCH_CSR, 0, 0));
    // mcause and mtval raw; FENCE.
    a.w(addi(7, 0, 0x123)).w(csrrw(MCAUSE_CSR, 0, 7)).w(csrrw(MTVAL_CSR, 0, 7)).w(FENCE);
    // RV64A on `cell`: x28 = cell; SD 0x77; LR.D; SC.D 0x99 (x15 = 0); SC.D again (x16 = 1); AMOADD.W; AMOMAXU.D;
    // LR.W then SC.D (x17 = 1: the other width); LR.D then SC.W (x3 = 0).
    let d = cell as i64 - (RAM_START + a.at()) as i64;
    let hi = (d + 0x800) >> 12;
    a.w(auipc(28, hi as u32)).w(addi(28, 28, (d - (hi << 12)) as i32));
    let (lr_d, sc_d, lr_w, sc_w) = (AOp::new(AKind::Lr, true), AOp::new(AKind::Sc, true), AOp::new(AKind::Lr, false), AOp::new(AKind::Sc, false));
    a.w(addi(29, 0, 0x77)).w(sword(3, 0, 28, 29)).w(amo_word(lr_d, 30, 28, 0)).w(addi(29, 0, 0x99));
    a.w(amo_word(sc_d, 15, 28, 29)).w(amo_word(sc_d, 16, 28, 29));
    a.w(amo_word(AOp::new(AKind::Add, false), 30, 28, 29)).w(amo_word(AOp::new(AKind::Maxu, true), 31, 28, 29));
    a.w(amo_word(lr_w, 30, 28, 0)).w(amo_word(sc_d, 17, 28, 29)).w(amo_word(lr_d, 30, 28, 0)).w(amo_word(sc_w, 3, 28, 29));
    // Three ECALLs (x10 counts them in the handler); the third at an address 2 mod 4 after a compressed NOP.
    a.w(addi(10, 0, 0)).w(ECALL).w(ECALL).c(C_NOP).w(ECALL);
    let end = a.at();
    a.w(J_SELF);
    if a.0.len() % 2 == 1 {
        a.c(C_NOP);
    }
    let h = a.at();
    // The handler: x11 = mcause, x12 = mepc, x13 = mstatus, x14 = mtval; mepc += 4; MRET.
    a.w(csrrs(MCAUSE_CSR, 11, 0)).w(csrrs(MEPC_CSR, 12, 0)).w(csrrs(MSTATUS_CSR, 13, 0)).w(csrrs(MTVAL_CSR, 14, 0));
    a.w(addi(10, 10, 1)).w(addi(12, 12, 4)).w(csrrw(MEPC_CSR, 0, 12)).w(MRET);
    (a.0, h, end)
}

#[test]
fn trap_guest_equals_the_tracer_at_every_j8_instruction() {
    let l = layout();
    let cell = (l.heap_end - 64) & !7;
    let (_, h, _) = trap_guest(0, cell);
    let (mut parcels, h2, end) = trap_guest(h, cell);
    assert_eq!(h, h2);
    if parcels.len() % 2 == 1 {
        parcels.push(0);
    }
    let bytes: Vec<u8> = parcels.iter().flat_map(|p| p.to_le_bytes()).collect();
    let mut m = tracer(&bytes);
    let mstatus0 = State::of(&mut m).csr[ext::MSTATUS];
    let (mut steps, mut compared) = (0, 0);
    while m.pc() != RAM_START + end {
        assert!(steps < 1000, "the guest runs away");
        let k = ((m.pc() - RAM_START) / 2) as usize;
        let word = ext::instruction(parcels[k], parcels.get(k + 1).copied().unwrap_or(0)).unwrap();
        let len = if parcels[k] & 3 == 3 { 4 } else { 2 };
        let before = State::of(&mut m);
        m.step().unwrap_or_else(|e| panic!("the tracer faults at {:#x}: {e}", before.pc));
        steps += 1;
        let s = Site { pc_a: before.pc, len, word };
        if let Some(t) = provide(&s) {
            let what = format!("{word:#010x} at {:#x}", s.pc_a);
            let t = t.unwrap_or_else(|why| panic!("{what}: non-live: {why}"));
            premises(&t, &s).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (after, _) = run(&t, &s, &before).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(after, State::of(&mut m), "{what}");
            invariants(&after).unwrap_or_else(|e| panic!("{what}: {e}"));
            compared += 1;
        }
    }
    eprintln!("J4g: trap guest, {steps} steps, {compared} J8 instructions equal the tracer's");
    let State { x, csr, .. } = State::of(&mut m);
    // The spec's WARL examples and the legalised CSRs.
    assert_eq!([x[19], x[20], x[21], x[22]], [1, 9, 5, 13], "mtvec WARL");
    assert_eq!((x[23], x[27]), (!2, !2), "all ones keeps the old MODE");
    assert_eq!(csr[ext::MTVEC], RAM_START + h + 1, "vectored mtvec");
    assert_eq!((x[24], x[25]), (mstatus0 | 0x1800, 0x1888));
    assert_eq!((x[26], x[9]), (2, 2), "mepc clears bit 0; aliased CSRRS reads the old value");
    assert_eq!((x[18], x[4], csr[1]), ((-7i64) as u64, 0x55, (-7i64) as u64), "the mscratch swap idiom");
    // RV64A.
    assert_eq!([x[15], x[16], x[17], x[3]], [0, 1, 1, 0], "SC results");
    // Three traps, the last from 2 mod 4.
    assert_eq!((x[10], x[11], x[13], x[14]), (3, 11, 0x1880, 0));
    assert_eq!((x[12], csr[ext::MEPC]), (RAM_START + end, RAM_START + end));
    assert_eq!((RAM_START + end) % 4, 2);
    assert_eq!(csr[ext::MSTATUS], 0x88, "MRET: MIE <- MPIE, MPIE <- 1");
    assert!(compared >= 50);
}
