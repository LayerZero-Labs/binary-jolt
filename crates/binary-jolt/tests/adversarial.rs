//! Adversarial tests for the base definition layers and tree merge (review finding 11).
//!
//! 1. Forged virtual-defined columns, end to end through `frontend`. Each forged witness keeps
//!    every other owner consistent with the forgery (`owner_violations` is empty: the R1CS rows,
//!    Shout, Next, both Twists, the Routers and the statement), so only the forged column's
//!    definition fails, and the verifier must reject at that column's definition layer.
//! 2. Padding claims, 3. kappa sharing, 4. claim-list binding, 5. the bitwise layer and 6. the
//!    tree merge, stage by stage against dense oracles.
//! 7. The whole frontend on the T73 halted and fault programs.
//!
//! Some tests run the honest prover on a forged witness or a false claim. It has no release-mode
//! self-checks, so it emits a proof for the verifier to judge; in debug builds its debug
//! assertions stop it first, so those tests are ignored, and those checks skipped, unless built
//! with `--release`.

use binary_jolt::circuit::{Block, Circuit, Def};
use binary_jolt::columns::{virtual_segment, ColumnMap};
use binary_jolt::exec::{inputs::TraceInputs, load_route, shift_route, store_route, Config, Cycle, Init, Machine, Trace, TraceColumns};
use binary_jolt::frontend::{self, Public, Witness};
use binary_jolt::protocol::{bits_point, jt, mle, one, zero, Claim, EqAddrClaim, Error, Poly, Segment, TestRng, K};
use binary_jolt::rom::{enc, flag, mode, Rom, RomRow, W_FIELDS};
use binary_jolt::testkit::{fixture, Fixture};
use binary_jolt::witness::{self, Planes};
use binary_jolt::{dl, mosaic, shout, tree, twist};
use std::collections::HashMap;

const STMT: &[u8] = b"magnetar adversarial";
const LOG_RAM_WORDS: u32 = 20;
const FENCE: u32 = 0x0f;
const ECALL: u32 = 0x73;

const DL_A: [Segment; 1] = [Segment::RamAddr];
const DL_B: [Segment; 2] = [Segment::Xa, Segment::B];
const DL_C: [Segment; 5] = [Segment::Ra1, Segment::Ra2, Segment::Wa, Segment::ModeGuard, Segment::StaticCause];

const DL_FINAL: Error = Error::Reject("definition layer final check");
/// The bitwise layer is a member of the shared cycle rounds (README 5.9).
const SHARED_FINAL: Error = Error::Reject("shared cycle final identity");
const MOSAIC_FINAL: Error = Error::Reject("mosaic final check");

// ---------------------------------------------------------------------------------------------
// Witness plumbing
// ---------------------------------------------------------------------------------------------

fn bit(p: &Planes, z: usize, u: usize) -> bool {
    (p.word(z, u / 64) >> (u % 64)) & 1 == 1
}

/// Set column z at cycle u (dense planes: `dense_word_mut` panics on compact ones).
fn set_bit(p: &mut Planes, z: usize, u: usize, v: bool) {
    let m = 1u64 << (u % 64);
    let word = p.dense_word_mut(z, u / 64);
    *word = if v { *word | m } else { *word & !m };
}

fn copy_planes(p: &Planes) -> Planes {
    p.clone()
}

fn z_at(p: &Planes, u: usize) -> Vec<bool> {
    (0..p.z_cols).map(|y| bit(p, y, u)).collect()
}

fn form(z: &[bool], f: &[usize]) -> bool {
    f.iter().fold(false, |a, &i| a ^ z[i])
}

/// (column, value) of a definition evaluated on z.
fn def_value(z: &[bool], d: &Def) -> (usize, bool) {
    match d {
        Def::Product { col, a, b, offset } => (*col, (form(z, a) & form(z, b)) ^ form(z, offset)),
        Def::Select { col, cases } => (*col, cases.iter().fold(false, |acc, (g, s)| acc ^ (form(z, g) & form(z, s)))),
    }
}

/// Recompute every definition at cycle u in DAG order, except the `fixed` columns.
fn resolve(c: &Circuit, p: &mut Planes, u: usize, fixed: &[usize]) {
    let mut z = z_at(p, u);
    for d in &c.defs {
        let (col, v) = def_value(&z, d);
        if !fixed.contains(&col) {
            z[col] = v;
        }
    }
    for (y, &v) in z.iter().enumerate() {
        set_bit(p, y, u, v);
    }
}

/// (column, first cycle) of every definition the witness violates.
fn definition_violations(c: &Circuit, p: &Planes) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for u in 0..p.words * 64 {
        let z = z_at(p, u);
        for d in &c.defs {
            let (col, v) = def_value(&z, d);
            if z[col] != v && !out.iter().any(|&(x, _)| x == col) {
                out.push((col, u));
            }
        }
    }
    out
}

/// Violated (F128 row, cycle) pairs (exec_vs_reference.rs).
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
            bad += (0..64).filter(|&i| K::from_raw(a[i]) * K::from_raw(b[i]) != K::from_raw(cc[i])).count();
        }
    }
    bad
}

// ---------------------------------------------------------------------------------------------
// Whole runs: a program, its (possibly forged) trace and witness, and the frontend verdict
// ---------------------------------------------------------------------------------------------

struct Run {
    n: usize,
    rom: Rom,
    init: Init,
    trace: Trace,
    /// The trace values the stages read beside the planes.
    columns: TraceColumns,
    circuit: Circuit,
    map: ColumnMap,
    planes: Planes,
    /// the M extension: the honest M table of the (forged) trace.
    l: usize,
    mcircuit: Circuit,
    mmap: ColumnMap,
    mt: binary_jolt::mtable::MTable,
    mplanes: Planes,
}

impl Run {
    /// Execute `words` for 2^n cycles from the EEI state with public memory `memory` (byte
    /// address, value). `forge(u, row, cycle, machine)` may rewrite each executed cycle and the
    /// machine state after it; later cycles step honestly from that state, and the witness is
    /// generated from the resulting trace.
    fn new(words: &[u32], n: usize, memory: &[(u64, u64)], mut forge: impl FnMut(usize, &RomRow, &mut Cycle, &mut Machine)) -> Run {
        let rom = Rom::rv64imc(words).expect("an image of at most 2^14 words");
        let init = Init::eei(&[0; 128], &[0; 128], memory).expect("EEI state");
        let mut m = Machine::new(&init, LOG_RAM_WORDS).unwrap();
        let mut cycles = Vec::with_capacity(1 << n);
        let mut public_output = None;
        for u in 0..1usize << n {
            let mut c = m.step_rv64imac(rom.rows()).expect("satisfiable");
            let row = rom.row(c.fetch as usize);
            forge(u, row, &mut c, &mut m);
            // exec::run_into: rv1 of the first halted or active EBREAK cycle.
            if public_output.is_none() && (c.halt() || (c.active() && row.has(flag::EBREAK))) {
                public_output = Some(c.rv1);
            }
            cycles.push(c);
        }
        let config = Config { log_ram_words: LOG_RAM_WORDS, ..Config::default() };
        let trace = Trace { cycles, config, public_output: public_output.unwrap_or(0), machine: m };
        let circuit = Circuit::ram20();
        let count = binary_jolt::mtable::m_cycles(&trace, &rom).len();
        // the M extension: an M table needs n > l >= mtable::L_MIN = 8, so these runs use n >= 9 (RV64I images
        // have none).
        let l = binary_jolt::mtable::choose_l(n, rom.m_ops(), count).expect("n >= 9");
        let mt = binary_jolt::mtable::MTable::honest(&trace, &rom, l);
        let planes = witness::generate(&circuit, 1 << n, &TraceInputs::new(&circuit, &trace, &rom).with_mcov(&mt.mcov));
        let map = ColumnMap::new(&circuit);
        let mcircuit = Circuit::m_table_for(n, rom.m_ops());
        let mplanes = mt.planes(&mcircuit);
        let mmap = ColumnMap::new(&mcircuit);
        let columns = TraceColumns::new(&trace.cycles);
        Run { n, rom, init, trace, columns, circuit, map, planes, l, mcircuit, mmap, mt, mplanes }
    }

    fn public<'a>(&'a self, pm: &'a [(u64, u64)]) -> Public<'a> {
        Public {
            circuit: &self.circuit,
            map: &self.map,
            mcircuit: &self.mcircuit,
            mmap: &self.mmap,
            rom: &self.rom,
            n: self.n,
            l: self.l,
            lp: binary_jolt::mtable::NO_TABLE,
            bitz: binary_jolt::bitz::Profile::SHIPPED,
            public_output: self.trace.public_output,
            public_memory: pm,
        }
    }

    fn stages<'a>(&'a self, private: &'a [u64; 16]) -> binary_jolt::frontend::StageWitness<'a> {
        binary_jolt::frontend::StageWitness { planes: &self.planes, trace: &self.columns, mplanes: &self.mplanes, tau: &self.mt.tau, pair: None, private }
    }

    fn pack(&self, private: &[u64; 16]) -> Vec<u128> {
        let lay = binary_jolt::columns::GLayout::new(self.n, self.l);
        mosaic::pack(&lay, &self.circuit, &self.planes, &self.columns, &self.mcircuit, &self.mplanes, private)
    }

    fn honest(words: &[u32], n: usize, memory: &[(u64, u64)]) -> Run {
        Run::new(words, n, memory, |_, _, _, _| {})
    }

    fn value(&self, segment: &str, u: usize) -> u64 {
        self.circuit.segments[segment].iter().enumerate().fold(0, |a, (i, &z)| a | (bit(&self.planes, z, u) as u64) << i)
    }

    /// Overwrite a defined segment at cycle u and re-solve every other definition there, so only
    /// this segment's definition is violated.
    fn forge_column(&mut self, segment: &str, u: usize, v: u64) {
        let zs = self.circuit.segments[segment].clone();
        assert_ne!(self.value(segment, u), v, "{segment} at cycle {u} already holds the forged value");
        for (i, &z) in zs.iter().enumerate() {
            set_bit(&mut self.planes, z, u, (v >> i) & 1 == 1);
        }
        resolve(&self.circuit, &mut self.planes, u, &zs);
    }

    fn cycles_where(&self, pred: impl Fn(&Cycle, &RomRow) -> bool) -> Vec<usize> {
        (0..self.trace.cycles.len()).filter(|&u| pred(&self.trace.cycles[u], self.rom.row(self.trace.cycles[u].fetch as usize))).collect()
    }
}

/// Every relation the owners other than the definition layers check, on the run's witness and
/// trace: the R1CS rows; Shout (ROM ports = the public row at the committed pc[0:16]); Next;
/// the register and RAM Twists replayed from the trace's addresses and increments, with the
/// witness's address columns equal to the trace's; the three Router identities; the statement.
fn owner_violations(r: &Run) -> Vec<String> {
    let mut bad = Vec::new();
    if witness::check_f2(&r.circuit, &r.planes) != 0 {
        bad.push("F2 rows".to_string());
    }
    if check_f128(&r.circuit, &r.planes) != 0 {
        bad.push("F128 rows".to_string());
    }
    let t = r.trace.cycles.len();
    let mut regs = [0u64; 64];
    regs[..32].copy_from_slice(&r.init.registers);
    let mut mem: HashMap<u64, u64> = r.init.memory.iter().copied().collect();
    for (u, cy) in r.trace.cycles.iter().enumerate() {
        let mut fail = |what: &str| bad.push(format!("cycle {u}: {what}"));
        let pc = r.value("c0.state.pc", u);
        let row = r.rom.row(pc as usize);
        if cy.fetch as u64 != pc {
            fail("Router selector row");
        }
        for (f, name, _) in W_FIELDS {
            if r.value(&format!("c0.rom.{name}"), u) != row.get(f) {
                fail("Shout");
            }
        }
        for x in ["pc", "halt", "cause"] {
            if r.value(&format!("next.{x}"), u) != r.value(&format!("c0.state.{x}"), (u + 1).min(t - 1)) {
                fail("Next");
            }
        }
        let ports = (r.value("c0.ra1", u), r.value("c0.ra2", u), r.value("c0.wa", u));
        if ports != (cy.ra1 as u64, cy.ra2 as u64, cy.wa as u64) {
            fail("register addresses");
        }
        let (ra1, ra2, wa) = (cy.ra1 as usize, cy.ra2 as usize, cy.wa as usize);
        if regs[ra1] != r.value("c0.rv1", u) || regs[ra2] != r.value("c0.rv2", u) || regs[wa] ^ cy.inc_reg != r.value("c0.wv", u) {
            fail("register Twist");
        }
        regs[wa] ^= cy.inc_reg;
        let a = cy.ramaddr as u64;
        if r.value("c0.ramaddr", u) != a {
            fail("RAM address");
        }
        let old = mem.get(&a).copied().unwrap_or(0);
        if old != cy.ramrv {
            fail("RAM Twist");
        }
        mem.insert(a, old ^ cy.inc_ram);
        let (xa, b, off) = (r.value("c0.xa", u), r.value("c0.b", u), r.value("c0.offset", u) as u32);
        if shift_route(row.q_kind, b & 63, xa) != r.value("c0.rx", u) {
            fail("shift Router");
        }
        if load_route(cy.ramrv, row.q_ld, off) != r.value("c0.ly", u) {
            fail("load Router");
        }
        let inc = if r.value("c0.memory_access", u) == 1 { store_route(cy.ramrv, r.value("c0.rv2", u), row.q_st, off) } else { 0 };
        if inc != cy.inc_ram {
            fail("store Router");
        }
        if r.value("public.output", u) != r.trace.public_output {
            fail("public output");
        }
    }
    bad
}

#[derive(Debug, PartialEq)]
enum Verdict {
    /// Accepted; whether the final claim G~(r_G) = v_G holds for the committed P (the PCS
    /// opening's check).
    Accepted { true_word_claim: bool },
    Rejected(Error),
}

const ACCEPTED: Verdict = Verdict::Accepted { true_word_claim: true };

/// The honest frontend prover on the run's witness, then the verifier on its proof.
fn prove_and_verify(r: &Run) -> Verdict {
    let private = [0u64; 16];
    let words = r.pack(&private);
    let pm = twist::ram::public_memory(&r.init);
    let public = r.public(&pm);
    let wit = Witness { stages: r.stages(&private), words: &words };
    let mut p = jt::prover(STMT);
    let claimed = frontend::prove(&mut p, &public, &wit).expect("the prover emits a proof");
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(STMT, &narg);
    match frontend::verify(&mut v, &public).and_then(|w| v.finish().map(|_| w)) {
        Ok(w) => {
            assert_eq!(w, claimed);
            Verdict::Accepted { true_word_claim: w.v_g == mle(&mosaic::dense_g(&words), &w.r_g) }
        }
        Err(e) => Verdict::Rejected(e),
    }
}

/// The forged run violates only `segment`'s definition, every other owner is consistent with
/// it, and the frontend verifier rejects with `want`.
fn assert_forgery_rejected(r: &Run, segment: &str, want: Error) {
    let cols = &r.circuit.segments[segment];
    let violated = definition_violations(&r.circuit, &r.planes);
    assert!(!violated.is_empty(), "{segment}: nothing forged");
    assert!(violated.iter().all(|(z, _)| cols.contains(z)), "{segment}: other definitions fail too: {violated:?}");
    assert_eq!(owner_violations(r), Vec::<String>::new(), "{segment}: an owner is inconsistent with the forgery");
    assert_eq!(prove_and_verify(r), Verdict::Rejected(want), "{segment}");
}

// ---------------------------------------------------------------------------------------------
// 1. Forged virtual-defined columns, end to end
// ---------------------------------------------------------------------------------------------

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_ramaddr_redirecting_a_load_is_rejected_by_dl_a() {
    // ld x10, 0(x1) at word 100 (= 5); the forgery reads word 101 (= 9) and outputs it.
    let words = [enc::addi(1, 0, 800), enc::iword(0x03, 3, 0, 10, 1), enc::EBREAK];
    let memory = [(800, 5), (808, 9)];
    let honest = Run::honest(&words, 9, &memory);
    assert_eq!(honest.trace.public_output, 5);
    assert_eq!(prove_and_verify(&honest), ACCEPTED);
    let mut r = Run::new(&words, 9, &memory, |_, row, c, m| {
        if c.memory_access() && row.q_ld != 0 {
            let before = m.regs[c.wa as usize] ^ c.inc_reg;
            c.ramaddr += 1;
            c.ramrv = m.ram[c.ramaddr as usize];
            c.ly = load_route(c.ramrv, row.q_ld, c.offset as u32);
            c.wv = c.ly;
            c.inc_reg = c.wv ^ before;
            m.regs[c.wa as usize] = c.wv;
        }
    });
    let at = r.cycles_where(|c, _| c.ramaddr == 101);
    assert_eq!(at.len(), 1);
    r.forge_column("c0.ramaddr", at[0], 101);
    assert_eq!(r.trace.public_output, 9);
    assert_forgery_rejected(&r, "c0.ramaddr", DL_FINAL);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_ra1_reading_x5_for_the_public_output_is_rejected_by_dl_c() {
    // The EBREAK cycle and every halted cycle read x10 into rv1 = public output; read x5 instead.
    let words = [enc::addi(5, 0, 1234), enc::addi(10, 0, 77), enc::EBREAK];
    assert_eq!(prove_and_verify(&Run::honest(&words, 9, &[])), ACCEPTED);
    let mut r = Run::new(&words, 9, &[], |_, row, c, m| {
        if c.halt() || (c.active() && row.has(flag::EBREAK)) {
            assert_eq!(c.ra1, 10);
            c.ra1 = 5;
            c.rv1 = m.regs[5];
        }
    });
    let at = r.cycles_where(|c, _| c.ra1 == 5);
    assert!(at.len() > 200 && r.trace.cycles[at[0]].active(), "the EBREAK cycle and the halted cycles");
    for u in at {
        r.forge_column("c0.ra1", u, 5);
    }
    assert_eq!(r.trace.public_output, 1234);
    assert_forgery_rejected(&r, "c0.ra1", DL_FINAL);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_wa_on_a_non_write_cycle_is_rejected_by_dl_c() {
    // FENCE writes nothing (we = 0, wa = 0); the forgery writes wv = 0 into x10.
    let words = [enc::addi(10, 0, 77), FENCE, enc::EBREAK];
    assert_eq!(prove_and_verify(&Run::honest(&words, 9, &[])), ACCEPTED);
    let mut r = Run::new(&words, 9, &[], |u, _, c, m| {
        if u == 1 {
            assert_eq!((c.wa, c.wv, c.inc_reg), (0, 0, 0));
            c.wa = 10;
            c.inc_reg = m.regs[10];
            m.regs[10] = 0;
        }
    });
    r.forge_column("c0.wa", 1, 10);
    assert_eq!(r.trace.public_output, 0);
    assert_forgery_rejected(&r, "c0.wa", DL_FINAL);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_xa_ignoring_br_eq_is_rejected_by_dl_b() {
    // BEQ x1 = 5, x2 = 3 (not taken): xa = (1 + br_eq) rv1 = 0; the forgery uses rv1. The adder
    // then computes 5 - 6, whose carry-out (eq) is still 0, so control flow is unchanged.
    let words = [enc::addi(1, 0, 5), enc::addi(2, 0, 3), enc::bword(0, 8, 1, 2), enc::addi(10, 0, 77), enc::EBREAK];
    let mut r = Run::honest(&words, 9, &[]);
    assert_eq!(prove_and_verify(&r), ACCEPTED);
    let at = r.cycles_where(|c, row| c.active() && row.has(flag::BR_EQ));
    assert_eq!(at.len(), 1);
    let rv1 = r.trace.cycles[at[0]].rv1;
    assert_eq!((rv1, r.value("c0.xa", at[0])), (5, 0));
    r.forge_column("c0.xa", at[0], rv1);
    assert_forgery_rejected(&r, "c0.xa", DL_FINAL);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_and_bit_is_rejected_by_the_bitwise_layer() {
    // ADDI: xa = 0, b = 77, and = 0; only the AND/OR result rows read `and`, both unguarded here.
    let words = [enc::addi(10, 0, 77), enc::EBREAK];
    let mut r = Run::honest(&words, 9, &[]);
    assert_eq!(prove_and_verify(&r), ACCEPTED);
    assert_eq!(r.value("c0.and", 0), 0);
    r.forge_column("c0.and", 0, 1);
    assert_forgery_rejected(&r, "c0.and", SHARED_FINAL);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_mode_guard_bit_is_rejected_by_dl_c() {
    // FENCE: no mode, so every guard is 0; the forged AND guard is satisfied by wv = and = 0.
    let words = [enc::addi(10, 0, 77), FENCE, enc::EBREAK];
    let mut r = Run::honest(&words, 9, &[]);
    assert_eq!((r.value("c0.wv", 1), r.value("c0.and", 1)), (0, 0));
    r.forge_column("c0.mode_guard", 1, 1 << mode::AND);
    assert_forgery_rejected(&r, "c0.mode_guard", DL_FINAL);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn forged_static_cause_passing_ecall_off_as_ebreak_is_rejected_by_dl_c() {
    // ECALL halts with cause 8, so the honest proof fails the EBREAK exit (cause 3) boundary.
    // The forgery sets static_cause = 3 on the ECALL cycle: a clean exit with output 77.
    let words = [enc::addi(10, 0, 77), ECALL];
    assert_eq!(prove_and_verify(&Run::honest(&words, 9, &[])), Verdict::Rejected(MOSAIC_FINAL));
    let mut r = Run::new(&words, 9, &[], |u, _, c, m| {
        if u == 1 {
            assert_eq!(c.next_cause(), 8);
            c.causes = c.cause() | 3 << 4;
            m.cause = 3;
        }
    });
    r.forge_column("c0.static_cause", 1, 3);
    assert_eq!((r.trace.machine.cause, r.trace.public_output), (3, 77));
    assert_forgery_rejected(&r, "c0.static_cause", DL_FINAL);
}

// ---------------------------------------------------------------------------------------------
// Stage-level helpers on honest fixtures
// ---------------------------------------------------------------------------------------------

fn block_of(c: &Circuit, seg: Segment) -> &Block {
    c.blocks.iter().find(|b| virtual_segment(&b.name) == Some(seg)).unwrap_or_else(|| panic!("block {seg:?}"))
}

fn lw_of(c: &Circuit, seg: Segment) -> usize {
    block_of(c, seg).size.trailing_zeros() as usize
}

/// Dense MLE of a virtual block (padding columns included) at (bit point, cycle point).
fn block_mle(f: &Fixture, seg: Segment, point: &[K]) -> K {
    let b = block_of(&f.circuit, seg);
    let mut tab = vec![zero(); b.size << f.n];
    for u in 0..1usize << f.n {
        for j in 0..b.size {
            tab[j + b.size * u] = K::from_raw(f.bit(b.base + j, u) as u128);
        }
    }
    mle(&tab, point)
}

/// A virtual claim against its block's MLE, or a committed column claim against the column's.
fn claim_true(f: &Fixture, c: &Claim) -> bool {
    match c.poly {
        Poly::Virtual(seg) => block_mle(f, seg, &c.point) == c.value,
        Poly::Committed(comp) => {
            let (bits, u) = c.point.split_at(comp.log_width());
            assert!(bits.iter().all(|&x| x == zero() || x == one()), "committed claims here are column claims");
            let off = bits.iter().enumerate().fold(0, |a, (i, &x)| a | ((x == one()) as usize) << i);
            let z = (0..f.planes.z_cols).find(|&z| f.map.of(z) == Some((comp, off))).unwrap();
            mle(&f.column_table(z), u) == c.value
        }
    }
}

fn honest_claim(f: &Fixture, seg: Segment, mut point: Vec<K>, r: &[K]) -> Claim {
    point.extend_from_slice(r);
    Claim { poly: Poly::Virtual(seg), value: block_mle(f, seg, &point), point }
}

fn prove_dl(f: &Fixture, planes: &Planes, segs: &[Segment], claims: &[Claim]) -> (Vec<u8>, Vec<Claim>) {
    let mut p = jt::prover(STMT);
    let out = dl::prove_broadcast(&mut p, &f.circuit, &f.map, planes, segs, claims).expect("prover");
    (p.narg().to_vec(), out.claims)
}

fn verify_dl(f: &Fixture, segs: &[Segment], claims: &[Claim], narg: &[u8]) -> Result<Vec<Claim>, Error> {
    let mut v = jt::verifier(STMT, narg);
    let out = dl::verify_broadcast(&mut v, &f.circuit, &f.map, segs, claims)?;
    v.finish()?;
    Ok(out.claims)
}

/// One claim per block of the layer at the shared cycle point r1, plus a second one at r2 on
/// every other block.
fn layer_claims(f: &Fixture, segs: &[Segment], rng: &mut TestRng, r1: &[K], r2: &[K]) -> Vec<Claim> {
    let mut claims = Vec::new();
    for (i, &s) in segs.iter().enumerate() {
        let lw = lw_of(&f.circuit, s);
        claims.push(honest_claim(f, s, rng.ks(lw), r1));
        if i % 2 == 0 {
            claims.push(honest_claim(f, s, rng.ks(lw), r2));
        }
    }
    claims
}

// ---------------------------------------------------------------------------------------------
// 2. Padding claims
// ---------------------------------------------------------------------------------------------

#[test]
fn padding_column_claims_are_accepted_only_at_zero() {
    let f = fixture(9, 201);
    let mut rng = TestRng(201);
    let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
    let cases: [(&[Segment], Segment); 5] =
        [(&DL_A, Segment::RamAddr), (&DL_C, Segment::Ra1), (&DL_C, Segment::Ra2), (&DL_C, Segment::Wa), (&DL_C, Segment::ModeGuard)];
    for (segs, seg) in cases {
        let blk = block_of(&f.circuit, seg);
        let (used, lw) = (blk.columns.len(), lw_of(&f.circuit, seg));
        assert!(used < blk.size, "{seg:?} is padded");
        let honest = layer_claims(&f, segs, &mut rng, &r1, &r2);
        // The first and the last padding column, at a cycle point shared with honest claims.
        for (pad, r) in [(used, &r1), (blk.size - 1, &r2)] {
            let mut claims = honest.clone();
            claims.push(honest_claim(&f, seg, bits_point(pad, lw), r));
            assert_eq!(claims.last().unwrap().value, zero(), "{seg:?} padding column {pad} is zero");
            let (narg, po) = prove_dl(&f, &f.planes, segs, &claims);
            let vo = verify_dl(&f, segs, &claims, &narg).unwrap_or_else(|e| panic!("{seg:?} pad {pad}: zero claim rejected: {e:?}"));
            assert_eq!(po, vo);
            assert!(vo.iter().all(|c| claim_true(&f, c)), "{seg:?} pad {pad}: outputs");
            for v in [one(), rng.k()] {
                let mut bad = claims.clone();
                bad.last_mut().unwrap().value = v;
                assert!(verify_dl(&f, segs, &bad, &narg).is_err(), "{seg:?} pad {pad}: nonzero claim accepted");
                // The prover's own proof for the nonzero claim (it has no release self-check).
                if !cfg!(debug_assertions) {
                    let (narg2, _) = prove_dl(&f, &f.planes, segs, &bad);
                    assert!(verify_dl(&f, segs, &bad, &narg2).is_err(), "{seg:?} pad {pad}: proved nonzero claim accepted");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3. kappa sharing
// ---------------------------------------------------------------------------------------------

/// z columns any form of the layer's definitions reads.
fn layer_reads(c: &Circuit, segs: &[Segment]) -> Vec<usize> {
    let mut out = Vec::new();
    for &s in segs {
        let dl::Layer::Broadcast(b) = dl::layer(c, s) else { panic!("broadcast layer") };
        for (g, src) in &b.terms {
            out.extend(g.iter().chain(src.iter().flatten()));
        }
        out.extend(b.linear.iter().flatten());
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn find_claim(claims: &[Claim], seg: Segment) -> Claim {
    let v: Vec<&Claim> = claims.iter().filter(|c| c.poly == Poly::Virtual(seg)).collect();
    assert_eq!(v.len(), 1, "{seg:?}");
    v[0].clone()
}

fn with_true_value(f: &Fixture, c: &Claim) -> Claim {
    let Poly::Virtual(seg) = c.poly else { panic!("virtual claim") };
    Claim { value: block_mle(f, seg, &c.point), ..c.clone() }
}

#[test]
fn dl_b_kappa_sharing_does_not_shield_a_tampered_rv2() {
    let f = fixture(9, 202);
    let mut rng = TestRng(202);
    let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
    let claims = layer_claims(&f, &DL_B, &mut rng, &r1, &r2);
    // On cycles with use_imm = 1 and br_eq = 0, b = imm and xa = rv1: rv2 is not read, so a
    // prover may send rv2 values of any rv2 that differs only there. DL-B cannot see it; the
    // tampered rv2 claim, sharing kappa6 with the honest rv1 claim, is false for Twist.
    let (use_imm, br_eq) = (f.circuit.segments["c0.rom.use_imm"][0], f.circuit.segments["c0.rom.br_eq"][0]);
    let rv2_bit = f.circuit.segments["c0.rv2"][7];
    let mut tampered = copy_planes(&f.planes);
    let free: Vec<usize> = (0..1usize << f.n).filter(|&u| f.bit(use_imm, u) && !f.bit(br_eq, u)).collect();
    assert!(free.len() > 20);
    for &u in &free {
        set_bit(&mut tampered, rv2_bit, u, !f.bit(rv2_bit, u));
    }
    let (narg, po) = prove_dl(&f, &tampered, &DL_B, &claims);
    let vo = verify_dl(&f, &DL_B, &claims, &narg).expect("DL-B accepts: its relation never reads the tampered values");
    assert_eq!(po, vo);
    let (rv1, rv2) = (find_claim(&vo, Segment::Rv1), find_claim(&vo, Segment::Rv2));
    assert_eq!(rv1.point, rv2.point, "rv1 and rv2 share (kappa6, r')");
    assert!(claim_true(&f, &rv1), "rv1 is honest");
    assert!(!claim_true(&f, &rv2), "the tampered rv2 claim is false");
    // Register Twist on the true trace: the true rv2 value verifies, the tampered one does not.
    let truth = vec![rv1.clone(), with_true_value(&f, &rv2)];
    let mut p = jt::prover(STMT);
    twist::register::prove(&mut p, &f.circuit, &f.columns, &truth).expect("register Twist");
    let narg = p.narg().to_vec();
    let twist_ok = |cs: &[Claim]| {
        let mut v = jt::verifier(STMT, &narg);
        twist::register::verify(&mut v, &f.circuit, cs).is_ok() && v.finish().is_ok()
    };
    assert!(twist_ok(&truth));
    assert!(!twist_ok(&[rv1, rv2]), "register Twist rejects DL-B's rv2 claim");
}

#[test]
fn dl_b_kappa_sharing_does_not_shield_a_tampered_rom0_value() {
    let f = fixture(9, 203);
    let mut rng = TestRng(203);
    let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
    let claims = layer_claims(&f, &DL_B, &mut rng, &r1, &r2);
    // A rom0 column no DL-B form reads is still sent (the whole block is) and kappa7-compressed.
    let rom0 = block_of(&f.circuit, Segment::Rom0);
    let reads = layer_reads(&f.circuit, &DL_B);
    assert!(reads.iter().any(|z| (rom0.base..rom0.base + rom0.size).contains(z)), "DL-B reads rom0");
    let unused = (rom0.base..rom0.base + rom0.size).find(|z| !reads.contains(z)).expect("an unread rom0 column");
    let mut tampered = copy_planes(&f.planes);
    for u in 0..1usize << f.n {
        set_bit(&mut tampered, unused, u, !f.bit(unused, u));
    }
    let (narg, po) = prove_dl(&f, &tampered, &DL_B, &claims);
    let vo = verify_dl(&f, &DL_B, &claims, &narg).expect("DL-B accepts: the column is never read");
    assert_eq!(po, vo);
    let rom = find_claim(&vo, Segment::Rom0);
    assert_eq!(rom.point.len(), 7 + f.n);
    assert!(!claim_true(&f, &rom), "the kappa7 rom0 claim is false");
    // Shout over the public ROM: the true value verifies, DL-B's does not.
    let truth = [with_true_value(&f, &rom)];
    let mut p = jt::prover(STMT);
    shout::prove(&mut p, &f.circuit, &f.rom, &f.planes, f.n, &truth).expect("Shout");
    let narg = p.narg().to_vec();
    let shout_ok = |cs: &[Claim]| {
        let mut v = jt::verifier(STMT, &narg);
        shout::verify(&mut v, &f.circuit, &f.rom, f.n, cs).is_ok() && v.finish().is_ok()
    };
    assert!(shout_ok(&truth));
    assert!(!shout_ok(&[rom]), "Shout rejects DL-B's rom0 claim");
}

// ---------------------------------------------------------------------------------------------
// 4. Definition-layer claim-list binding
// ---------------------------------------------------------------------------------------------

#[test]
fn dl_proofs_are_bound_to_their_claim_list() {
    let f = fixture(9, 204);
    let mut rng = TestRng(204);
    let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
    for segs in [&DL_A[..], &DL_B[..], &DL_C[..]] {
        let claims = layer_claims(&f, segs, &mut rng, &r1, &r2);
        let (narg, po) = prove_dl(&f, &f.planes, segs, &claims);
        let vo = verify_dl(&f, segs, &claims, &narg).expect("honest");
        assert_eq!(po, vo);
        assert!(vo.iter().all(|c| claim_true(&f, c)), "{segs:?}: outputs");
        let rejected = |cs: &[Claim]| verify_dl(&f, segs, cs, &narg).is_err();
        for i in 0..claims.len() {
            if i + 1 < claims.len() {
                let mut cs = claims.clone();
                assert_ne!(cs[i].value, cs[i + 1].value);
                cs.swap(i, i + 1);
                assert!(rejected(&cs), "{segs:?}: swap {i}");
            }
            let mut cs = claims.clone();
            cs.remove(i);
            assert!(rejected(&cs), "{segs:?}: drop {i}");
            let mut cs = claims.clone();
            cs.insert(i, claims[i].clone());
            assert!(rejected(&cs), "{segs:?}: duplicate {i}");
            for &other in DL_A.iter().chain(&DL_B).chain(&DL_C).chain(&[Segment::Rv1, Segment::Rom0]) {
                if Poly::Virtual(other) != claims[i].poly {
                    let mut cs = claims.clone();
                    cs[i].poly = Poly::Virtual(other);
                    assert!(rejected(&cs), "{segs:?}: claim {i} relabelled {other:?}");
                }
            }
            let mut cs = claims.clone();
            cs[i].point.pop();
            assert!(rejected(&cs), "{segs:?}: short point {i}");
        }
        assert_eq!(verify_dl(&f, segs, &[], &narg), Err(Error::Reject("dl claim list empty")));
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Bitwise layer
// ---------------------------------------------------------------------------------------------

#[test]
fn bitwise_layer_rejects_wrong_values_and_tampered_rounds() {
    let f = fixture(9, 205);
    let mut rng = TestRng(205);
    let pt = rng.ks(6 + f.n);
    let claim = Claim { poly: Poly::Virtual(Segment::And), value: block_mle(&f, Segment::And, &pt), point: pt.clone() };
    let mut p = jt::prover(STMT);
    let po = dl::prove_bitwise(&mut p, &f.circuit, &f.planes, Segment::And, &claim).unwrap();
    let narg = p.narg().to_vec();
    // None: rejected; Some(b): accepted, b = every output claim holds.
    let check = |c: &Claim, bytes: &[u8]| -> Option<bool> {
        let mut v = jt::verifier(STMT, bytes);
        let out = dl::verify_bitwise(&mut v, &f.circuit, Segment::And, c).ok()?;
        v.finish().ok()?;
        Some(out.claims.iter().all(|x| claim_true(&f, x)))
    };
    assert_eq!(check(&claim, &narg), Some(true));
    assert_eq!(po.claims.iter().map(|c| c.poly).collect::<Vec<_>>(), [Poly::Virtual(Segment::Xa), Poly::Virtual(Segment::B)]);
    for d in [one(), rng.k()] {
        let bad = Claim { value: claim.value + d, ..claim.clone() };
        assert_eq!(check(&bad, &narg), None, "wrong value");
        if !cfg!(debug_assertions) {
            let mut p = jt::prover(STMT);
            dl::prove_bitwise(&mut p, &f.circuit, &f.planes, Segment::And, &bad).unwrap();
            assert_eq!(check(&bad, p.narg()), None, "proved wrong value");
        }
    }
    for i in 0..narg.len() {
        let mut bad = narg.clone();
        bad[i] ^= 1 << (i % 8);
        assert_ne!(check(&claim, &bad), Some(true), "flip of byte {i} accepted with true outputs");
    }
    assert_eq!(check(&claim, &narg[..narg.len() - 1]), None);
    let mut long = narg.clone();
    long.push(0);
    assert_eq!(check(&claim, &long), None);
    let relabelled = Claim { poly: Poly::Virtual(Segment::Xa), ..claim.clone() };
    let short = Claim { point: pt[..5].to_vec(), ..claim.clone() };
    for bad in [relabelled, short] {
        let mut v = jt::verifier(STMT, &narg);
        assert_eq!(dl::verify_bitwise(&mut v, &f.circuit, Segment::And, &bad).err(), Some(Error::Reject("bitwise claim shape")));
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Tree merge
// ---------------------------------------------------------------------------------------------

#[test]
fn tree_merge_binds_every_claim_and_feeds_true_leaves() {
    let f = fixture(9, 206);
    let mut rng = TestRng(206);
    for segment in ["c0.ramaddr", "c0.wa", "c0.offset"] {
        let bits = f.circuit.segments[segment].clone();
        let (rho, other_rho) = (rng.ks(bits.len()), rng.ks(bits.len()));
        let mk = |rho: &[K], point: Vec<K>| EqAddrClaim {
            bits: bits.clone(),
            rho: rho.to_vec(),
            value: tree::ra_value(&f.planes, &bits, rho, &point),
            point,
        };
        // Three claims on one function, and one on the same bits at another rho in between.
        let claims = vec![mk(&rho, rng.ks(f.n)), mk(&other_rho, rng.ks(f.n)), mk(&rho, rng.ks(f.n)), mk(&rho, rng.ks(f.n))];
        let mut p = jt::prover(STMT);
        let po = tree::merge_prove(&mut p, &f.planes, &claims).unwrap();
        let narg = p.narg().to_vec();
        let merge = |cs: &[EqAddrClaim], bytes: &[u8]| -> Result<Vec<EqAddrClaim>, Error> {
            let mut v = jt::verifier(STMT, bytes);
            let out = tree::merge_verify(&mut v, cs)?;
            v.finish()?;
            Ok(out)
        };
        let vo = merge(&claims, &narg).expect("honest merge");
        assert_eq!(po, vo);
        assert_eq!(vo.len(), 2, "{segment}: one merged claim and the claim at the other rho");
        assert_eq!((&vo[0].bits, &vo[0].rho), (&bits, &rho));
        assert_eq!(vo[1], claims[1], "{segment}: a claim at another rho passes through unmerged");
        let holds = |c: &EqAddrClaim| c.value == tree::ra_value(&f.planes, &c.bits, &c.rho, &c.point);
        assert!(holds(&vo[0]));
        // A wrong value at any merged index: index 0 has gamma_0 = 1, the others drawn gammas.
        for i in [0, 2, 3] {
            let mut bad = claims.clone();
            bad[i].value += one();
            assert_eq!(merge(&bad, &narg).err(), Some(Error::Reject("tree merge final check")), "{segment}: index {i}");
        }
        // RA~(r*) is the last element sent; every other byte flip is caught too.
        let mut bad = narg.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(merge(&claims, &bad).err(), Some(Error::Reject("tree merge final check")), "{segment}: tampered RA~(r*)");
        for i in 0..narg.len() {
            let mut bad = narg.clone();
            bad[i] ^= 1 << (i % 8);
            if let Ok(out) = merge(&claims, &bad) {
                assert!(!holds(&out[0]), "{segment}: flip of byte {i} accepted with a true merged claim");
            }
        }
        let mut bad = claims.clone();
        bad[2].point.pop();
        assert_eq!(merge(&bad, &narg).err(), Some(Error::Reject("tree merge cycle arity")));
        // The merged claim through its product tree: every leaf is a true column claim.
        let merged = std::slice::from_ref(&vo[0]);
        let mut p = jt::prover(STMT);
        let pl = tree::prove(&mut p, &f.planes, &f.map, merged).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(STMT, &narg);
        let leaves = tree::verify(&mut v, &f.map, merged).expect("tree on the merged claim");
        v.finish().unwrap();
        assert_eq!(pl, leaves);
        assert_eq!(leaves.len(), bits.len());
        assert!(leaves.iter().all(|c| claim_true(&f, c)), "{segment}: leaves");
        let mut wrong = vo[0].clone();
        wrong.value += one();
        let mut v = jt::verifier(STMT, &narg);
        assert!(tree::verify(&mut v, &f.map, std::slice::from_ref(&wrong)).is_err());
    }
}

// ---------------------------------------------------------------------------------------------
// Malformed claim lists: every verifier entry point returns an error, never panics
// ---------------------------------------------------------------------------------------------

/// The error a verifier returns on `run`; accepting or panicking fails the test.
fn fails_closed(case: &str, run: impl FnOnce() -> Result<(), Error>) -> Error {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Err(e)) => e,
        Ok(Ok(())) => panic!("{case}: accepted"),
        Err(_) => panic!("{case}: panicked instead of rejecting"),
    }
}

#[test]
fn malformed_claim_lists_fail_closed() {
    let f = fixture(8, 207);
    let (c, map, rom, n) = (&f.circuit, &f.map, &f.rom, f.n);
    let mut rng = TestRng(207);
    let mut point = |len: usize| rng.ks(len);
    let virt = |seg: Segment, point: Vec<K>| Claim { poly: Poly::Virtual(seg), point, value: zero() };
    let reject = |case: &str, want: &'static str, run: &dyn Fn(&mut jt::V<jt::VerifierState<'_>>) -> Result<(), Error>| {
        let got = fails_closed(case, || run(&mut jt::verifier(STMT, &[])));
        assert_eq!(got, Error::Reject(want), "{case}");
    };

    // Definition layers.
    let xa = virt(Segment::Xa, point(6 + n));
    let dl_b = |cs: Vec<Claim>| move |v: &mut jt::V<jt::VerifierState<'_>>| dl::verify_broadcast(v, c, map, &DL_B, &cs).map(|_| ());
    reject("dl: empty", "dl claim list empty", &dl_b(vec![]));
    reject("dl: block outside the layer", "dl claim block", &dl_b(vec![xa.clone(), virt(Segment::Rv1, point(6 + n))]));
    reject("dl: point shorter than the block", "dl claim arity", &dl_b(vec![virt(Segment::B, point(3))]));
    reject("dl: cycle points of two lengths", "dl cycle arity", &dl_b(vec![xa.clone(), virt(Segment::B, point(7 + n))]));
    let bitwise = |cl: Claim| move |v: &mut jt::V<jt::VerifierState<'_>>| dl::verify_bitwise(v, c, Segment::And, &cl).map(|_| ());
    reject("bitwise: wrong block", "bitwise claim shape", &bitwise(xa.clone()));
    reject("bitwise: short point", "bitwise claim shape", &bitwise(virt(Segment::And, point(5))));

    // Tree merge and product trees.
    let bits = c.segments["c0.wa"].clone();
    let addr = |bits: &[usize], rho: usize, cyc: usize, rng: &mut TestRng| EqAddrClaim { bits: bits.to_vec(), rho: rng.ks(rho), point: rng.ks(cyc), value: zero() };
    let mut rng = TestRng(208);
    let w = bits.len(); // 6 (the RV64IMAC protocol)
    let a = addr(&bits, w, n, &mut rng);
    let same_fn_short = EqAddrClaim { point: rng.ks(n - 1), ..a.clone() };
    let merge = |cs: Vec<EqAddrClaim>| move |v: &mut jt::V<jt::VerifierState<'_>>| tree::merge_verify(v, &cs).map(|_| ());
    reject("merge: empty", "tree merge claim list empty", &merge(vec![]));
    reject("merge: rho shorter than the bits", "tree merge claim arity", &merge(vec![addr(&bits, w - 1, n, &mut rng)]));
    reject("merge: one function at two cycle lengths", "tree merge cycle arity", &merge(vec![a.clone(), same_fn_short]));
    let trees = |cs: Vec<EqAddrClaim>| move |v: &mut jt::V<jt::VerifierState<'_>>| tree::verify(v, map, &cs).map(|_| ());
    reject("tree: empty group", "product tree group empty", &trees(vec![]));
    reject("tree: one bit (D = 1)", "product tree group width", &trees(vec![addr(&bits[..1], 1, n, &mut rng)]));
    reject("tree: no bits", "product tree group width", &trees(vec![addr(&[], 0, n, &mut rng)]));
    let ramaddr = c.segments["c0.ramaddr"].clone();
    reject("tree: two D in a group", "product tree group width", &trees(vec![a.clone(), addr(&ramaddr, 20, n, &mut rng)]));
    reject("tree: two n in a group", "product tree claim arity", &trees(vec![a.clone(), addr(&bits, w, n + 1, &mut rng)]));
    reject("tree: rho shorter than the bits", "product tree claim arity", &trees(vec![addr(&bits, w - 1, n, &mut rng)]));

    // Shout, the Twists, Next, the Routers and Mosaic.
    let mut rng = TestRng(209);
    let shout_v = |cs: Vec<Claim>| move |v: &mut jt::V<jt::VerifierState<'_>>| shout::verify(v, c, rom, n, &cs).map(|_| ());
    reject("shout: empty", "shout claim list empty", &shout_v(vec![]));
    reject("shout: wrong segment", "shout input segment", &shout_v(vec![virt(Segment::Rv1, rng.ks(6 + n))]));
    reject("shout: rom1 at the rom0 arity", "shout claim arity", &shout_v(vec![virt(Segment::Rom1, rng.ks(7 + n))]));
    let reg = |cs: Vec<Claim>| move |v: &mut jt::V<jt::VerifierState<'_>>| twist::register::verify(v, c, &cs).map(|_| ());
    reject("register Twist: empty", "register Twist input claims", &reg(vec![]));
    reject("register Twist: wrong segment", "register Twist input claims", &reg(vec![virt(Segment::Xa, rng.ks(6 + n))]));
    reject("register Twist: two lengths", "register Twist input claims", &reg(vec![virt(Segment::Rv1, rng.ks(6 + n)), virt(Segment::Rv2, rng.ks(5 + n))]));
    let ram = |cs: Vec<Claim>| move |v: &mut jt::V<jt::VerifierState<'_>>| twist::ram::verify(v, c, &[], &cs).map(|_| ());
    reject("RAM Twist: one claim", "RAM Twist input claims", &ram(vec![virt(Segment::RamRv, rng.ks(6 + n))]));
    reject("RAM Twist: wrong segment", "RAM Twist input claims", &ram(vec![virt(Segment::RamRv, rng.ks(6 + n)), virt(Segment::Rv2, rng.ks(6 + n))]));
    let r_u = rng.ks(n);
    let next_claim = |seg: Segment, k: usize, rng: &mut TestRng| {
        let mut p = rng.ks(k);
        p.extend_from_slice(&r_u);
        virt(seg, p)
    };
    let nexts = vec![next_claim(Segment::NextPc, 4, &mut rng), next_claim(Segment::NextCause, 2, &mut rng), next_claim(Segment::NextHalt, 0, &mut rng)];
    let next_v = |cs: Vec<Claim>| move |v: &mut jt::V<jt::VerifierState<'_>>| binary_jolt::next::verify(v, n, &cs).map(|_| ());
    reject("next: missing part", "next claim count", &next_v(nexts[..2].to_vec()));
    reject("next: extra claim", "next claim count", &next_v([nexts.clone(), vec![nexts[0].clone()]].concat()));
    reject("next: a part twice", "next claim per part", &next_v(vec![nexts[0].clone(), nexts[0].clone(), nexts[2].clone()]));
    let mut short = nexts.clone();
    short[1].point.pop();
    reject("next: arity", "next claim arity", &next_v(short));
    let cols = &binary_jolt::router::Columns::new(c);
    let shift = |cl: Claim| move |v: &mut jt::V<jt::VerifierState<'_>>| binary_jolt::router::shift::verify(v, cols, n, &cl).map(|_| ());
    reject("shift Router: wrong segment", "Router input claim shape", &shift(virt(Segment::Ly, rng.ks(6 + n))));
    reject("shift Router: short point", "Router input claim shape", &shift(virt(Segment::Rx, rng.ks(5 + n))));
    let load = |cl: Claim| move |v: &mut jt::V<jt::VerifierState<'_>>| binary_jolt::router::load::verify(v, cols, n, &cl).map(|_| ());
    reject("load Router: wrong segment", "Router input claim shape", &load(virt(Segment::Rx, rng.ks(6 + n))));
    let committed = |comp, len: usize, rng: &mut TestRng| Claim { poly: Poly::Committed(comp), point: rng.ks(len), value: zero() };
    let lay = binary_jolt::columns::GLayout::new(n, binary_jolt::mtable::L_MIN);
    let mosaic_v = |cs: Vec<Claim>| { let lay = lay.clone(); move |v: &mut jt::V<jt::VerifierState<'_>>| mosaic::batch_verify(v, &cs, &lay).map(|_| ()) };
    use binary_jolt::columns::Component;
    reject("mosaic: empty", "mosaic claim list", &mosaic_v(vec![]));
    reject("mosaic: virtual claim", "mosaic claim list", &mosaic_v(vec![virt(Segment::Rv1, rng.ks(6 + n))]));
    reject("mosaic: arity", "mosaic claim list", &mosaic_v(vec![committed(Component::Rest0, 5 + n, &mut rng)]));
    reject("mosaic: PI arity", "mosaic claim list", &mosaic_v(vec![committed(Component::Pi, 10 + n, &mut rng)]));
}

// ---------------------------------------------------------------------------------------------
// 7. The T73 halted and fault programs through the whole frontend
// ---------------------------------------------------------------------------------------------

/// test_datapath_rv64imac.program_all_ops: every RV64I class, ending with EBREAK on x10.
fn program_all_ops() -> Vec<u32> {
    use enc::*;
    let mut w = vec![addi(1, 0, 5), addi(2, 0, -7), addi(4, 0, 2000), FENCE];
    for (f3, upper) in [(0, 0), (0, 32), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 32), (6, 0), (7, 0)] {
        w.push(rword(f3, upper, false, 3, 1, 2));
    }
    for (f3, upper) in [(0, 0), (0, 32), (1, 0), (5, 0), (5, 32)] {
        w.push(rword(f3, upper, true, 5, 2, 1));
    }
    for (f3, imm) in [(0, 3), (2, -1), (3, 9), (4, 0x55), (6, 0x0f0), (7, 0x7f), (1, 13), (5, 3), (5, 0x403)] {
        w.push(iword(0x13, f3, imm, 6, 2));
    }
    for (f3, imm) in [(0, 4), (1, 7), (5, 3), (5, 0x403)] {
        w.push(iword(0x1b, f3, imm, 7, 2));
    }
    w.extend([0x12345 << 12 | 0x37 | (8 << 7), 0x1000 | 0x17 | (9 << 7)]);
    w.extend([sword(3, 8, 4, 2), sword(2, 16, 4, 1), sword(1, 22, 4, 2), sword(0, 25, 4, 1)]);
    for f3 in 0..7 {
        w.push(iword(0x03, f3, if f3 == 3 { 8 } else { 16 }, 11, 4));
    }
    for f3 in [0, 1, 4, 5, 6, 7] {
        w.extend([bword(f3, 8, 1, 2), 0]);
    }
    w.extend([jword(8, 12), 0]);
    let here = w.len() as i32;
    w.extend([addi(13, 0, 4 * (here + 3)), iword(0x67, 0, 0, 14, 13), 0]);
    w.extend([addi(10, 3, 0), EBREAK]);
    // test_datapath_rv64imac.taken_fix: every branch is taken and skips its illegal successor word.
    w.into_iter()
        .map(|raw| {
            if raw & 0x7f != 0x63 {
                return raw;
            }
            let f3 = (raw >> 12) & 7;
            let (rs1, rs2) = match f3 {
                1 | 6 => (1, 2),
                4 => (2, 1),
                _ => (1, 1),
            };
            bword(f3, 8, rs1, rs2)
        })
        .collect()
}

#[test]
#[cfg_attr(debug_assertions, ignore = "trap programs make the prover batch a false boundary claim: release only")]
fn t73_halted_and_fault_programs_through_the_frontend() {
    use enc::*;
    let all_ops_memory = [(2000u64, 0x1122_3344_5566_7788u64)];
    // (name, words, public memory, final cause, n values): test_datapath_rv64imac.PROGRAMS and the
    // gen_vectors.py trap programs. RV64IMAC (IALIGN = 16): the three transfers to 2 mod 4 no longer
    // trap with cause 0; they write their link, continue at the target and trap with cause 2 at
    // the zero parcel there.
    let programs: Vec<(&str, Vec<u32>, &[(u64, u64)], u8, &[usize])> = vec![
        ("all_ops", program_all_ops(), &all_ops_memory, 3, &[9, 10]),
        ("loop", loop_program(40), &[], 3, &[10]),
        ("slli_at_0", vec![iword(0x13, 1, 3, 1, 2), addi(10, 1, 0), EBREAK], &[], 3, &[9, 10]),
        ("store_word_0", vec![addi(1, 0, 77), sword(3, 0, 0, 1), iword(0x03, 3, 0, 10, 0), EBREAK], &[], 3, &[9, 10]),
        ("ram_top_word", vec![lui(1, 0x800), addi(1, 1, -8), addi(2, 0, 9), sword(3, 0, 1, 2), iword(0x03, 3, 0, 10, 1), EBREAK], &[], 3, &[9, 10]),
        ("halted_on_store", vec![addi(1, 0, 4), sword(3, 1, 1, 1)], &[], 6, &[9, 10]),
        ("trap_load", vec![NOP, NOP, iword(0x03, 3, 4, 1, 0)], &[], 4, &[9, 10]),
        ("trap_ecall", vec![NOP, NOP, ECALL], &[], 8, &[9, 10]),
        ("trap_illegal", vec![NOP, NOP, 0xFFFF_FFFF], &[], 2, &[9, 10]),
        ("trap_jalr", vec![addi(1, 0, 6), iword(0x67, 0, 0, 2, 1)], &[], 2, &[9, 10]),
        ("trap_branch", vec![NOP, bword(0, 6, 0, 0)], &[], 2, &[9, 10]),
        ("trap_jal_misaligned", vec![jword(6, 1)], &[], 2, &[9]),
        ("trap_sh_misaligned", vec![addi(1, 0, 5), sword(1, 0, 1, 10)], &[], 6, &[9]),
        ("trap_empty_rom", vec![], &[], 2, &[9]),
    ];
    for (name, words, memory, cause, ns) in programs {
        for &n in ns {
            let r = Run::honest(&words, n, memory);
            assert!(r.trace.machine.halt, "{name}: halts");
            assert_eq!(r.trace.machine.cause, cause, "{name}: final cause");
            assert_eq!(owner_violations(&r), Vec::<String>::new(), "{name}");
            assert_eq!(definition_violations(&r.circuit, &r.planes), vec![], "{name}");
            if name == "ram_top_word" {
                assert!(r.trace.cycles.iter().any(|c| c.ramaddr == (1 << LOG_RAM_WORDS) - 1), "the top RAM word is accessed");
            }
            // Every stage accepts; a fault exit fails only the EBREAK exit boundary (cause 3 at
            // T - 1), a Mosaic claim.
            let want = if cause == 3 { ACCEPTED } else { Verdict::Rejected(MOSAIC_FINAL) };
            assert_eq!(prove_and_verify(&r), want, "{name} at n = {n}");
        }
    }
}
