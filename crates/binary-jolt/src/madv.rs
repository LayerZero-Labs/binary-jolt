//! Invalid witnesses of the M-extension M stages (specs/binary-jolt/rv64m.md M14), as unit tests:
//! each forged witness keeps every other owner consistent with the forgery (the CPU trace and
//! register file follow a forged rd value; the M row's carry chains are the carries its forged
//! words force; mcov is the parity of the forged τ unless the case forges mcov), the honest
//! prover runs on it (the provers do not check the relations they prove), and the frontend
//! verifier rejects. The product stage (fpcheck + BitZ, bitz.md M9′) also has word-level tests.
//!
//! The M circuit is the one of the image's op set (ROM specialization). Every forgery suite runs
//! twice ([`both_op_sets`]): on the program as written (its own, specialized op set) and with one
//! dead-code word of every M operation appended after EBREAK (the full circuit).

use crate::circuit::Circuit;
use crate::columns::ColumnMap;
use crate::exec::{inputs::TraceInputs, Config, Cycle, Init, Machine, Trace};
use crate::frontend::{self, Public, StageWitness, Witness};
use crate::mtable::{self, carries, complete_row, honest_qr, MRow};
use crate::protocol::*;
use crate::rom::{enc, flag, MOp, Rom, RomRow};
use crate::witness::{self, Planes};
use crate::{mosaic, mstages, twist};

const LOG_RAM_WORDS: u32 = 20;

/// A program, its (possibly forged) trace and witness, with an editable M table.
struct MRun {
    n: usize,
    l: usize,
    rom: Rom,
    init: Init,
    trace: Trace,
    circuit: Circuit,
    map: ColumnMap,
    mcircuit: Circuit,
    mmap: ColumnMap,
    rows: Vec<MRow>,
    /// mcov forged on these cycles (XOR into the parity of τ).
    mcov_flip: Vec<usize>,
    /// Design C (bitz.md M16): the pair table's slots (editable τ′; ℓ′ = NO_TABLE without one).
    lp: usize,
    ptau: Vec<u32>,
}

struct Built {
    planes: Planes,
    mplanes: Planes,
    tau: Vec<u32>,
    pplanes: Option<Planes>,
}

impl MRun {
    /// Execute `words` for 2^n cycles; `forge(u, row, cycle, machine)` may rewrite each cycle and
    /// the machine after it. The M table is then the honest table of the resulting trace.
    fn new(words: &[u32], n: usize, l: usize, mut forge: impl FnMut(usize, &RomRow, &mut Cycle, &mut Machine)) -> MRun {
        let rom = Rom::rv64imc(words).expect("an image of at most 2^14 words");
        let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let mut m = Machine::new(&init, LOG_RAM_WORDS).unwrap();
        let mut cycles = Vec::with_capacity(1 << n);
        let mut public_output = None;
        for u in 0..1usize << n {
            let mut c = m.step_rv64imac(rom.rows()).expect("satisfiable");
            let row = rom.row(c.fetch as usize);
            forge(u, row, &mut c, &mut m);
            if public_output.is_none() && (c.halt() || (c.active() && row.has(flag::EBREAK))) {
                public_output = Some(c.rv1);
            }
            cycles.push(c);
        }
        let config = Config { log_ram_words: LOG_RAM_WORDS, ..Config::default() };
        let trace = Trace { cycles, config, public_output: public_output.unwrap_or(0), machine: m };
        let rows = mtable::MTable::honest(&trace, &rom, l).rows;
        let circuit = Circuit::ram20();
        let map = ColumnMap::new(&circuit);
        let mcircuit = Circuit::m_table_for(n, rom.m_ops());
        let mmap = ColumnMap::new(&mcircuit);
        MRun { n, l, rom, init, trace, circuit, map, mcircuit, mmap, rows, mcov_flip: Vec::new(), lp: crate::mtable::NO_TABLE, ptau: Vec::new() }
    }

    /// The honest run with the honest pairing in a pair table of 2^lp slots (design C): the single table
    /// keeps the other M cycles.
    fn honest_paired(words: &[u32], n: usize, l: usize, lp: usize) -> MRun {
        let mut r = MRun::honest(words, n, l);
        let pairs = crate::mtable_pair::find_pairs(&r.trace, &r.rom);
        let live = pairs.len().min(1 << (lp - 1)) & !1;
        let pt = crate::mtable_pair::PairTable::honest(&pairs[..live], lp, 1 << n);
        r.rows = mtable::MTable::honest_excluding(&r.trace, &r.rom, l, Some(&pt.paired(1 << n))).rows;
        (r.lp, r.ptau) = (lp, pt.tau);
        r
    }

    fn honest(words: &[u32], n: usize, l: usize) -> MRun {
        MRun::new(words, n, l, |_, _, _, _| {})
    }

    fn build(&self) -> Built {
        let tau: Vec<u32> = self.rows.iter().map(|r| r.t).collect();
        let mut mcov = mtable::mcov_of(&tau, 1 << self.n);
        // Coverage counts the slots of both tables.
        for (m, p) in mcov.iter_mut().zip(mtable::mcov_of(&self.ptau, 1 << self.n)) {
            *m ^= p;
        }
        for &t in &self.mcov_flip {
            mcov[t / 64] ^= 1 << (t % 64);
        }
        let planes = witness::generate(&self.circuit, 1 << self.n, &TraceInputs::new(&self.circuit, &self.trace, &self.rom).with_mcov(&mcov));
        let mplanes = witness::generate(&self.mcircuit, self.rows.len(), &mtable::RowInputs::new(&self.mcircuit, &self.rows));
        let pplanes = (self.lp != mtable::NO_TABLE).then(|| crate::mtable_pair::planes_of(&self.ptau));
        Built { planes, mplanes, tau, pplanes }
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
            lp: self.lp,
            bitz: crate::bitz::Profile::SHIPPED,
            public_output: self.trace.public_output,
            public_memory: pm,
        }
    }

    /// The M rows of the cycles with g_m = 1, in table order.
    fn m_rows(&self) -> Vec<usize> {
        (0..self.rows.len()).filter(|&j| self.rows[j].k != 0).collect()
    }

    /// Violated M rows (labels) and the number of violated CPU F2 (row, cycle) pairs.
    fn violations(&self) -> (Vec<(usize, String)>, usize) {
        let b = self.build();
        (mtable::violations(&self.mcircuit, &b.mplanes), witness::check_f2(&self.circuit, &b.planes))
    }

    /// The honest prover (it does not check the relations it proves) and the verifier on its proof.
    fn verdict(&self) -> Result<()> {
        let b = self.build();
        let private = [0u64; 16];
        let lay = crate::columns::GLayout::with_pairs(self.n, self.l, self.lp);
        let columns = crate::exec::TraceColumns::new(&self.trace.cycles);
        let words = mosaic::pack_with_pairs(&lay, &self.circuit, &b.planes, &columns, &self.mcircuit, &b.mplanes, b.pplanes.as_ref(), &private);
        let pm = twist::ram::public_memory(&self.init);
        let public = self.public(&pm);
        let pair = b.pplanes.as_ref().map(|planes| crate::frontend::PairWitness { tau: &self.ptau, planes });
        let wit = Witness { stages: StageWitness { planes: &b.planes, trace: &columns, mplanes: &b.mplanes, tau: &b.tau, pair, private: &private }, words: &words };
        let mut p = jt::prover(b"m-adversarial");
        let claimed = frontend::prove(&mut p, &public, &wit)?;
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"m-adversarial", &narg);
        let got = frontend::verify(&mut v, &public)?;
        v.finish()?;
        assert_eq!(got, claimed);
        // The frontend accepted: the PCS opening would still check G~(r_G) = v_G against P.
        if got.v_g != mle(&mosaic::dense_g(&words), &got.r_g) {
            return Err(Error::Reject("false PCS claim"));
        }
        Ok(())
    }
}

thread_local! {
    /// [`program`] appends one dead-code word of every M operation (the full op set).
    static DEAD_ALL_OPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `suite` on the programs' own op sets (specialized M circuits), then again with every
/// operation present in dead code (the full M circuit).
fn both_op_sets(suite: impl Fn()) {
    for full in [false, true] {
        DEAD_ALL_OPS.with(|d| d.set(full));
        let before = REJECTED.with(|c| c.get());
        suite();
        let count = REJECTED.with(|c| c.get()) - before;
        eprintln!("op sets {}: {count} forged witnesses rejected", if full { "full (dead code)" } else { "the programs' own" });
    }
    DEAD_ALL_OPS.with(|d| d.set(false));
}

/// x5 = x, x6 = y, then `op x7, x5, x6` (`ops` of them, different x per instruction when
/// `vary`), a0 = x7, EBREAK; with [`DEAD_ALL_OPS`], one word of every M operation after EBREAK.
fn program(ops: &[(MOp, u64, u64)]) -> Vec<u32> {
    let mut w = Vec::new();
    let load = |w: &mut Vec<u32>, rd: u32, v: u64| {
        w.push(enc::addi(rd, 0, 0));
        for k in (0..64).step_by(8).rev() {
            w.push(enc::iword(0x13, 1, 8, rd, rd));
            w.push(enc::iword(0x13, 6, ((v >> k) & 0xff) as i32, rd, rd));
        }
    };
    for &(op, x, y) in ops {
        load(&mut w, 5, x);
        load(&mut w, 6, y);
        w.push(enc::mword(op, 7, 5, 6));
        w.push(enc::rword(4, 0, false, 10, 10, 7)); // xor a0, a0, x7
    }
    w.push(enc::EBREAK);
    if DEAD_ALL_OPS.with(|d| d.get()) {
        w.extend(MOp::ALL.iter().map(|&op| enc::mword(op, 7, 5, 6)));
    }
    w
}

const N: usize = 9;
const L: usize = 8;

/// The cycle of the k-th M instruction of a run.
fn m_cycle(r: &MRun, k: usize) -> usize {
    r.rows[r.m_rows()[k]].t as usize
}

/// A run whose k-th M cycle writes `forged` instead of the honest rd value (the register file,
/// Inc_reg and every later cycle follow), and whose M row is `row(x, y, forged, cc, t)`.
fn forge_rd(ops: &[(MOp, u64, u64)], k: usize, forged: impl Fn(u64) -> u64, row: impl Fn(MOp, u64, u64, u64, u64, u32) -> MRow) -> MRun {
    let words = program(ops);
    let target = {
        let r = MRun::honest(&words, N, L);
        m_cycle(&r, k)
    };
    let mut r = MRun::new(&words, N, L, |u, rr, c, m| {
        if u == target {
            assert!(rr.mop != 0);
            let w = forged(c.wv);
            c.inc_reg ^= c.wv ^ w;
            c.wv = w;
            m.regs[c.wa as usize] = w;
        }
    });
    let j = r.m_rows()[k];
    let (op, x, y, w, cc, t) = {
        let mr = &r.rows[j];
        (MOp::from_mop(mr.k).unwrap(), mr.x, mr.y, mr.w, mr.cc, mr.t)
    };
    r.rows[j] = row(op, x, y, w, cc, t);
    r
}

thread_local! {
    /// Forged witnesses rejected so far on this thread.
    static REJECTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rejecting checks the forgeries pin (`Error::Reject` messages; the trees are named by `frontend`).
const SPARTAN: &str = "spartan cycle-phase final check";
const FPCHECK: &str = "fpcheck final evaluation";
/// Trees M and the pair table's tree run in lockstep with Trees B (README 5.9): one step identity for every member.
const TREES_BM: &str = "Trees B and M: product tree layer";
const MERGE: &str = "single-table row merge final check";

/// Whether [`both_op_sets`] runs the full op set (dead code) now.
fn full_op_set() -> bool {
    DEAD_ALL_OPS.with(|d| d.get())
}

/// The forged run is rejected, by the check `want` (its `Error::Reject` message).
fn rejected(r: &MRun, case: &str, want: &str) {
    REJECTED.with(|c| c.set(c.get() + 1));
    let (mv, cpu) = r.violations();
    eprintln!("{case}: M-row violations {:?}, CPU F2 violations {cpu}", mv.iter().map(|v| &v.1).collect::<Vec<_>>());
    match r.verdict() {
        Ok(()) => panic!("{case}: the forged witness was accepted"),
        Err(e) => {
            eprintln!("{case}: rejected ({e:?})");
            assert_eq!(e, Error::Reject(want_static(want)), "{case}: rejected by another check");
        }
    }
}

/// `want` as one of the pinned messages (`Error::Reject` holds a `&'static str`).
fn want_static(want: &str) -> &'static str {
    [SPARTAN, FPCHECK, TREES_BM, MERGE, "mcov claim without M operations"]
        .into_iter()
        .find(|w| *w == want)
        .unwrap_or_else(|| panic!("unpinned rejection {want}"))
}

fn honest_with(op: MOp, x: u64, y: u64, w: u64, cc: u64, t: u32) -> MRow {
    let (q, rr, ov) = honest_qr(op, x, y);
    complete_row(op, x, y, w, cc, q, rr, rr == 0, ov, t)
}

#[test]
fn honest_runs_are_accepted() {
    both_op_sets(|| {
        let r = MRun::honest(&program(&[(MOp::Mul, 3, 5), (MOp::Div, (-7i64) as u64, 2), (MOp::Remw, 1 << 40, 3)]), N, L);
        assert_eq!(r.violations(), (vec![], 0));
        r.verdict().expect("honest");
    });
}

#[test]
fn product_relation_forgeries_are_rejected() {
    both_op_sets(|| {
        let (x, y) = (0x1234_5678_9abc_def1u64, 0xfedc_ba98_7654_3211u64);
        // A wrong product: MUL's lo (= w) bit flipped; MULHU's hi (= w) bit flipped.
        rejected(&forge_rd(&[(MOp::Mul, x, y)], 0, |w| w ^ 1, honest_with), "MUL wrong rd (lo)", FPCHECK);
        rejected(&forge_rd(&[(MOp::Mulhu, x, y)], 0, |w| w ^ (1 << 33), honest_with), "MULHU wrong rd (hi)", FPCHECK);
        // lo and hi swapped: MUL writes the high word and keeps the low word in Q.
        let prod = x as u128 * y as u128;
        rejected(
            &forge_rd(&[(MOp::Mul, x, y)], 0, |_| (prod >> 64) as u64, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, prod as u64, 0, true, false, t)),
            "MUL lo/hi swapped", FPCHECK,
        );
        // Binius64's aliasing witness a b = 0, hi = lo = 2^64 - 1 (≢ 0 mod p: c_0 rejects it).
        rejected(
            &forge_rd(&[(MOp::Mul, 0, y)], 0, |_| u64::MAX, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, u64::MAX, 0, true, false, t)),
            "MUL aliasing a b = 0, hi = lo = 2^64 - 1", FPCHECK,
        );
    });
}

#[test]
fn multiplication_forgeries_are_rejected() {
    both_op_sets(|| {
        let (x, y) = (0x8000_0000_0000_1234u64, 0xffff_ffff_ffff_fff3u64);
        // MULH with the MULHU answer (no sign correction) and MULHSU with MULH's.
        rejected(&forge_rd(&[(MOp::Mulh, x, y)], 0, |_| MOp::Mulhu.eval(x, y), honest_with), "MULH without sign correction", FPCHECK);
        rejected(&forge_rd(&[(MOp::Mulhsu, x, y)], 0, |_| MOp::Mulh.eval(x, y), honest_with), "MULHSU with the s_b correction", FPCHECK);
        // A wrong carry in C1 or C2 (everything else honest).
        for (name, bit) in [("C1", 5usize), ("C2", 9)] {
            let mut r = MRun::honest(&program(&[(MOp::Mulhsu, x, y)]), N, L);
            let j = r.m_rows()[0];
            if name == "C1" {
                r.rows[j].c1 ^= 1 << bit;
            } else {
                r.rows[j].c2 ^= 1 << bit;
            }
            rejected(&r, &format!("MULHSU wrong carry in {name}"), SPARTAN);
        }
        // MULW whose upper bits are not the sign extension.
        rejected(&forge_rd(&[(MOp::Mulw, 0x8000_0001, 3)], 0, |w| w & 0xFFFF_FFFF, honest_with), "MULW not sign-extended", SPARTAN);
    });
}

#[test]
fn division_forgeries_are_rejected() {
    both_op_sets(|| {
        let s = |v: i64| v as u64;
        // (op, x, y, forged Q, forged R, case): every quotient/remainder pair satisfies x' = Q y' + R
        // (signed or unsigned as the op reads them) but breaks a range, sign or zero rule.
        let cases: [(MOp, u64, u64, u64, u64, &str); 12] = [
            (MOp::Divu, 7, 2, 2, 3, "DIVU quotient with r > y"),
            (MOp::Divu, 6, 3, 1, 3, "DIVU r = y"),
            (MOp::Div, s(-7), 2, s(-2), s(-3), "DIV x < 0, y > 0, |r| >= |y|"),
            (MOp::Div, 7, s(-2), s(-2), 3, "DIV x > 0, y < 0, |r| >= |y|"),
            (MOp::Div, s(-7), s(-2), 2, s(-3), "DIV x < 0, y < 0, |r| >= |y|"),
            (MOp::Rem, s(-7), 2, s(-4), 1, "REM x < 0 with r > 0 (floor division)"),
            (MOp::Rem, 7, 2, 4, s(-1), "REM x > 0 with r < 0"),
            (MOp::Div, s(-6), 3, s(-1), s(-3), "DIV negative remainder r = -|y|"),
            (MOp::Divu, 5, 0, 0, 5, "DIVU by zero with q != 2^64 - 1"),
            (MOp::Remu, 5, 0, u64::MAX, 4, "REMU by zero with r != x"),
            (MOp::Divu, 1, (1 << 63) + 1, 1, 1 << 63, "DIVU unsigned wrap (c3_64 = 1)"),
            (MOp::Remw, s(-7), 2, 0xFFFF_FFFF_FFFF_FFFC, 1, "REMW x < 0 with r > 0"),
        ];
        for (op, x, y, q, rr, name) in cases {
            let w = match op {
                MOp::Div | MOp::Divu | MOp::Divw | MOp::Divuw => q,
                _ => rr,
            };
            let w = if matches!(op, MOp::Divw | MOp::Remw | MOp::Divuw | MOp::Remuw) { w as u32 as i32 as i64 as u64 } else { w };
            let want = if op == MOp::Remu { FPCHECK } else { SPARTAN };
            rejected(&forge_rd(&[(op, x, y)], 0, |_| w, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, q, rr, rr == 0, false, t)), name, want);
        }
        // Overflow (x = -2^63, y = -1) with ov = 0: no witness exists; the honest Q, R with ov = 0.
        rejected(
            &forge_rd(&[(MOp::Div, 1 << 63, u64::MAX)], 0, |w| w, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, 1 << 63, 0, true, false, t)),
            "DIV overflow with ov = 0", FPCHECK,
        );
        // ov = 1 on non-overflow inputs.
        rejected(
            &forge_rd(&[(MOp::Div, 7, 2)], 0, |w| w, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, 3, 1, false, true, t)),
            "DIV ov = 1 on 7 / 2", SPARTAN,
        );
        // W forms with a 64-bit answer: DIVW's zero-extended quotient.
        rejected(&forge_rd(&[(MOp::Divw, s(-7), 2)], 0, |w| w & 0xFFFF_FFFF, honest_with), "DIVW 64-bit answer", SPARTAN);
        // z_R = 1 with R != 0.
        rejected(
            &forge_rd(&[(MOp::Remu, 7, 2)], 0, |w| w, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, 3, 1, true, false, t)),
            "REMU z_R = 1 with R = 1", SPARTAN,
        );
    });
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn router_forgeries_are_rejected() {
    both_op_sets(|| {
        let ops = [(MOp::Mul, 11, 13), (MOp::Mul, 17, 19), (MOp::Divu, 100, 7)];
        let words = program(&ops);
        let base = MRun::honest(&words, N, L);
        let mr = base.m_rows();
        let row_for = |op: MOp, x: u64, y: u64, cc: u64, t: u32| honest_with(op, x, y, op.eval(x, y), cc, t);
        // x read from another cycle (the second MUL's row with the first MUL's x).
        let mut r = MRun::honest(&words, N, L);
        let (j, other) = (mr[1], mr[0]);
        let (x, y, cc, t) = (r.rows[other].x, r.rows[j].y, r.rows[j].cc, r.rows[j].t);
        r.rows[j] = row_for(MOp::Mul, x, y, cc, t);
        rejected(&r, "x read from another cycle", TREES_BM);
        // A padding row pointing at a non-M cycle with a forged k (MUL of that cycle's ports).
        let mut r = MRun::honest(&words, N, L);
        let pad = r.rows.len() - 1;
        let t2 = 3u32; // a LOAD/ALU cycle of the operand loads
        let c = r.trace.cycles[t2 as usize];
        let cc2 = mtable::cpu_carries(&c, r.rom.row(c.fetch as usize));
        r.rows[pad] = row_for(MOp::Mul, c.rv2, c.rv1, cc2, t2);
        rejected(&r, "row at a non-M cycle with forged k", TREES_BM);
        // A wrong kind selector: the DIVU cycle's row as a REMU row.
        let mut r = MRun::honest(&words, N, L);
        let j = mr[2];
        let (x, y, cc, t) = (r.rows[j].x, r.rows[j].y, r.rows[j].cc, r.rows[j].t);
        r.rows[j] = row_for(MOp::Remu, x, y, cc, t);
        // The programs' own op set has no REMU rows, so Spartan rejects the row; with every op set the Router does.
        rejected(&r, "k of another operation", if full_op_set() { TREES_BM } else { SPARTAN });
        // x and y swapped.
        let mut r = MRun::honest(&words, N, L);
        let j = mr[2];
        let (x, y, t) = (r.rows[j].x, r.rows[j].y, r.rows[j].t);
        r.rows[j] = row_for(MOp::Divu, y, x, carries(x, u64::MAX, false), t);
        rejected(&r, "x and y swapped", TREES_BM);
        // w different from the CPU's wv (the M row alone).
        let mut r = MRun::honest(&words, N, L);
        let j = mr[0];
        let (x, y, cc, t, w) = (r.rows[j].x, r.rows[j].y, r.rows[j].cc, r.rows[j].t, r.rows[j].w);
        r.rows[j] = honest_with(MOp::Mul, x, y, w ^ 4, cc, t);
        rejected(&r, "w != CPU wv", FPCHECK);
        // A forged cc on the division row.
        let mut r = MRun::honest(&words, N, L);
        let j = mr[2];
        let (x, y, cc, t) = (r.rows[j].x, r.rows[j].y, r.rows[j].cc, r.rows[j].t);
        r.rows[j] = row_for(MOp::Divu, x, y, cc ^ (1 << 40), t);
        rejected(&r, "forged cc", TREES_BM);
        // Two M cycles routed to each other's rows: τ swapped, the row values kept. Every M cycle
        // still has exactly one row (coverage holds), but each row's x, y, w are not its cycle's.
        let mut r = MRun::honest(&words, N, L);
        let (j0, j1) = (mr[0], mr[1]);
        let (t0, t1) = (r.rows[j0].t, r.rows[j1].t);
        r.rows[j0].t = t1;
        r.rows[j1].t = t0;
        rejected(&r, "two M cycles routed to each other's rows", TREES_BM);
    });
}

/// Completeness off the honest layout: the M rows in another order (τ not sorted, so the M Router
/// takes its materialized-table path) still prove and verify.
#[test]
fn permuted_m_rows_are_accepted() {
    let words = program(&[(MOp::Mul, 11, 13), (MOp::Mulhu, u64::MAX, 3), (MOp::Divu, 100, 7)]);
    let mut r = MRun::honest(&words, N, L);
    let mr = r.m_rows();
    let (j0, j2) = (mr[0], mr[2]);
    r.rows.swap(j0, j2);
    let pad = r.rows.len() - 1;
    r.rows.swap(mr[1], pad);
    assert!(!r.rows.windows(2).all(|w| w[0].t <= w[1].t), "τ is not sorted");
    r.verdict().expect("a permuted honest M table");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn coverage_forgeries_are_rejected() {
    both_op_sets(|| {
        let words = program(&[(MOp::Mul, 11, 13), (MOp::Mulhu, u64::MAX, 3)]);
        let base = MRun::honest(&words, N, L);
        let (j, pad) = (base.m_rows()[0], base.rows.len() - 1);
        let t = base.rows[j].t as usize;
        // An M cycle with no M row (its row replaced by padding): m.cover fails ...
        let mut r = MRun::honest(&words, N, L);
        r.rows[j] = r.rows[pad];
        rejected(&r, "M cycle without a row (mcov = parity)", SPARTAN);
        // ... and with mcov forged to 1 there, coverage fails.
        r.mcov_flip.push(t);
        rejected(&r, "M cycle without a row (mcov forged)", TREES_BM);
        // Two rows for one M cycle (parity 0), with and without forged mcov.
        let mut r = MRun::honest(&words, N, L);
        r.rows[pad] = r.rows[j];
        rejected(&r, "two rows for one M cycle (mcov = parity)", SPARTAN);
        r.mcov_flip.push(t);
        rejected(&r, "two rows for one M cycle (mcov forged)", TREES_BM);
        // mcov forged on a cycle with g_m = 0.
        let mut r = MRun::honest(&words, N, L);
        r.mcov_flip.push(5);
        rejected(&r, "mcov forged on a non-M cycle", TREES_BM);
    });
}

/// ROM specialization: witnesses for an operation outside the image's op set. The image has only
/// MUL, so the M circuit has no case of any other operation; the Router still binds every k column
/// to the ROM's mop, and the MUL relation is unchanged.
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn absent_op_forgeries_are_rejected() {
    let (x, y) = (1000u64, 7u64);
    let ops = [(MOp::Mul, x, y)];
    let mul = 1u16 << MOp::Mul.mop_bit();
    assert_eq!(Rom::rv64imc(&program(&ops)).unwrap().m_ops(), mul);
    let before = REJECTED.with(|c| c.get());
    // The MUL cycle writes DIVU's result with an honest DIVU row (k = e_DIVU, an absent operation).
    rejected(&forge_rd(&ops, 0, |_| x / y, |_, x, y, w, cc, t| honest_with(MOp::Divu, x, y, w, cc, t)), "absent op: DIVU row on a MUL cycle", SPARTAN);
    // The same row with the ROM's k = e_MUL: MUL's relation fails on DIVU's words.
    rejected(
        &forge_rd(&ops, 0, |_| x / y, |_, x, y, w, cc, t| MRow { k: mul, ..honest_with(MOp::Divu, x, y, w, cc, t) }),
        "absent op: DIVU words under k = e_MUL", SPARTAN,
    );
    // An honest MUL row with an extra absent-op bit in k: the specialized rows never read it, the
    // Router rejects it (k must equal rom3 at the row's cycle).
    let mut r = MRun::honest(&program(&ops), N, L);
    let j = r.m_rows()[0];
    r.rows[j].k |= 1 << MOp::Rem.mop_bit();
    assert!(r.violations().0.is_empty(), "the specialized rows do not read k_REM");
    rejected(&r, "absent op: k_REM set on a MUL row", TREES_BM);
    // A padding row pointing at a non-M cycle with an absent operation's honest row.
    let mut r = MRun::honest(&program(&ops), N, L);
    let pad = r.rows.len() - 1;
    let t2 = 3u32;
    let c = r.trace.cycles[t2 as usize];
    let cc2 = mtable::cpu_carries(&c, r.rom.row(c.fetch as usize));
    r.rows[pad] = honest_with(MOp::Remu, c.rv2, c.rv1, MOp::Remu.eval(c.rv2, c.rv1), cc2, t2);
    rejected(&r, "absent op: REMU row at a non-M cycle", TREES_BM);
    eprintln!("absent operations: {} forged witnesses rejected", REJECTED.with(|c| c.get()) - before);
}

/// An image without M operations has no M block; its only M-side check is that Spartan's claim on
/// mcov is 0. A forged mcov bit (m.cover still holds: g_m = 0 everywhere) is rejected, and so is an
/// M table smuggled into such an image (the parameters do not admit one).
#[test]
fn rv64i_images_bind_mcov_and_admit_no_m_table() {
    // rd = x0: the M word is a no-op and contributes no mop bit.
    let words = vec![enc::addi(5, 0, 6), enc::addi(6, 0, 7), enc::mword(MOp::Mul, 0, 5, 6), enc::addi(10, 0, 3), enc::EBREAK];
    assert_eq!(Rom::rv64imc(&words).unwrap().m_ops(), 0);
    let r = MRun::honest(&words, N, mtable::NO_TABLE);
    assert!(r.rows.is_empty());
    r.verdict().expect("an RV64I image proves without an M block");
    let mut forged = MRun::honest(&words, N, mtable::NO_TABLE);
    forged.mcov_flip.push(2);
    rejected(&forged, "RV64I: mcov forged on a cycle", "mcov claim without M operations");
    // l = 8 for an image without M operations: refused by the parameter check on both sides.
    let r8 = MRun::honest(&words, N, L);
    assert_eq!(r8.verdict(), Err(Error::Witness("parameters (n, l)")));
    let pm = twist::ram::public_memory(&r8.init);
    let mut v = jt::verifier(b"m-adversarial", &[]);
    assert_eq!(frontend::verify(&mut v, &r8.public(&pm)), Err(Error::Reject("parameters (n, l)")));
}

/// The op set is the image's: a Public whose M circuit has another op set, or that skips the M
/// block for an image with M operations, is refused by the prover and the verifier.
#[test]
fn op_set_binding_refuses_other_circuits() {
    let words = program(&[(MOp::Mul, 3, 5), (MOp::Divu, 100, 7)]);
    let r = MRun::honest(&words, N, L);
    r.verdict().expect("honest");
    let pm = twist::ram::public_memory(&r.init);
    for (ops, l, what) in [(crate::rom::MOP_ALL, L, "full circuit"), (1u16 << MOp::Mul.mop_bit(), L, "subset circuit"), (0, mtable::NO_TABLE, "no M block")] {
        let mc = Circuit::m_table_for(N, ops);
        let mmap = ColumnMap::new(&mc);
        let public = Public { mcircuit: &mc, mmap: &mmap, l, ..r.public(&pm) };
        let mut v = jt::verifier(b"m-adversarial", &[]);
        assert!(frontend::verify(&mut v, &public).is_err(), "{what}: verifier");
        let b = r.build();
        let private = [0u64; 16];
        let columns = crate::exec::TraceColumns::new(&r.trace.cycles);
        let stages = StageWitness { planes: &b.planes, trace: &columns, mplanes: &b.mplanes, tau: &b.tau, pair: None, private: &private };
        let mut p = jt::prover(b"m-adversarial");
        assert!(frontend::prove_stages(&mut p, &public, &stages).is_err(), "{what}: prover");
    }
}

// ---------------------------------------------------------------------------------------------
// Claim lists (M14 "Claim lists") and proof mutations of the M stages
// ---------------------------------------------------------------------------------------------

/// Proof mutations (M14): flipping the low or the high bit of bytes of the M stages (every
/// `MADV_STRIDE`-th byte, default 3, both bits) is rejected or changes the final claim; on an image
/// with a division (the full claim structure) and on bignum-mul's op set {MUL, MULHU} (no κ_4 in
/// DL-M1, fewer M Router and Mosaic claims).
#[test]
fn m_stage_byte_flips_are_rejected() {
    byte_flips(&program(&[(MOp::Mul, 3, 5), (MOp::Divw, (-9i64) as u64, 4), (MOp::Mulhsu, u64::MAX, 7)]));
    byte_flips(&program(&[(MOp::Mul, 0x1234_5678_9abc_def1, 5), (MOp::Mulhu, u64::MAX, 7)]));
}

fn byte_flips(words: &[u32]) {
    byte_flips_run(&MRun::honest(words, N, L));
}

/// [`m_stage_byte_flips_are_rejected`] on one run, with its pair table if it has one: the flips, then the proof cut
/// at every `MADV_STRIDE`-th byte of the same regions.
fn byte_flips_run(r: &MRun) {
    let b = r.build();
    let private = [0u64; 16];
    let lay = crate::columns::GLayout::with_pairs(r.n, r.l, r.lp);
    let columns = crate::exec::TraceColumns::new(&r.trace.cycles);
    let words = mosaic::pack_with_pairs(&lay, &r.circuit, &b.planes, &columns, &r.mcircuit, &b.mplanes, b.pplanes.as_ref(), &private);
    let pm = twist::ram::public_memory(&r.init);
    let public = r.public(&pm);
    let pair = b.pplanes.as_ref().map(|planes| crate::frontend::PairWitness { tau: &r.ptau, planes });
    let stages = StageWitness { planes: &b.planes, trace: &columns, mplanes: &b.mplanes, tau: &b.tau, pair, private: &private };
    let mut p = jt::prover(b"flips");
    let mut marks: Vec<usize> = Vec::new();
    let claims = frontend::prove_stages_marked(&mut p, &public, &stages, &mut |_, tr: &jt::P<jt::ProverState>| marks.push(tr.narg().len())).unwrap();
    let honest = frontend::prove_mosaic(&mut p, &public, &words, &claims).unwrap();
    let narg = p.narg().to_vec();
    // The M stages (the batched Spartan .. RAM Twist with DL-M2, and with a pair table the pair stage and the row
    // merge) and DL-B with the M Router (e_p), register Twist and the Trees B and M lockstep (both M trees).
    assert_eq!(marks.len(), 4, "m.begin, m.end, m.router, m.router.end");
    let (lo, hi) = (marks[0], marks[1]);
    let stride: usize = std::env::var("MADV_STRIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let positions = || (lo..hi).step_by(stride).chain((marks[2]..marks[3]).step_by(stride));
    let (mut tried, mut rejected) = (0, 0);
    for pos in positions() {
        for bit in [0x01u8, 0x80] {
            let mut bad = narg.clone();
            bad[pos] ^= bit;
            let mut v = jt::verifier(b"flips", &bad);
            tried += 1;
            match frontend::verify(&mut v, &public).and_then(|w| v.finish().map(|_| w)) {
                Err(_) => rejected += 1,
                Ok(w) => assert_ne!(w, honest, "silent flip of bit {bit:#x} at byte {pos}"),
            }
        }
    }
    eprintln!("M-stage bytes [{lo}, {hi}) and [{}, {}) of {} (op set {:#06x}, l' = {}): {tried} flips, {rejected} rejected outright", marks[2], marks[3], narg.len(), r.rom.m_ops(), r.lp);
    assert!(rejected * 100 >= tried * 99, "M-stage flips are rejected outright");
    // Truncations: the verifier runs out of bytes (or the transcript's end check fails) wherever the proof is cut.
    let mut cuts = 0;
    for pos in positions() {
        let mut v = jt::verifier(b"flips", &narg[..pos]);
        assert!(frontend::verify(&mut v, &public).and_then(|w| v.finish().map(|_| w)).is_err(), "proof cut at byte {pos} accepted");
        cuts += 1;
    }
    eprintln!("M-stage truncations (l' = {}): {cuts} cuts, all rejected", r.lp);
}

// ---------------------------------------------------------------------------------------------
// The M product stage (fpcheck design A, then BitZ; bitz.md M9′) on word columns
// ---------------------------------------------------------------------------------------------

/// p = 2^128 − 2^32 + 22537 as (low word, high word): the alias L = A·B + p at A·B = 0.
const P_LO: u64 = 0xFFFF_FFFF_0000_5809;
const P_HI: u64 = u64::MAX;

/// v_a += eq(σ, 1), v_b += eq(σ, 0): the selector-weighted sum is unchanged.
fn forge_along_selector(v: &mut [K; 4], point: &[K]) {
    let es = crate::eq::eq_table(&point[6..8]);
    v[0] += es[1];
    v[1] += es[0];
}

/// End to end: the p-alias (only the parity row excludes it; without it the frontend accepts), and word claims
/// forged along BitZ's selector (the DL layers reject them).
#[test]
fn product_forgeries_are_rejected() {
    both_op_sets(|| {
        let y = 0x9e37_79b9_7f4a_7c15u64;
        let alias = forge_rd(&[(MOp::Mul, 0, y)], 0, |_| P_LO, |op, x, y, w, cc, t| complete_row(op, x, y, w, cc, P_HI, 0, true, false, t));
        rejected(&alias, "MUL p-alias L = A·B + p", FPCHECK);
        mstages::NO_PARITY.with(|c| c.set(true));
        let without = alias.verdict();
        mstages::NO_PARITY.with(|c| c.set(false));
        assert!(without.is_ok(), "only the parity row excludes the p-alias: {without:?}");
        let honest = MRun::honest(&program(&[(MOp::Mul, 0x1234_5678_9abc_def1, y), (MOp::Mulhu, u64::MAX, 7)]), N, L);
        mstages::FORGE_WORDS.with(|c| c.set(Some(forge_along_selector)));
        let forged = honest.verdict();
        mstages::FORGE_WORDS.with(|c| c.set(None));
        assert!(forged.is_err(), "word claims forged along the selector");
        REJECTED.with(|c| c.set(c.get() + 1));
    });
}

// ---------------------------------------------------------------------------------------------
// Design C (bitz.md M16): the pair table
// ---------------------------------------------------------------------------------------------

/// Cycles of the paired runs (each op reloads its operands: 38 cycles per op).
const NP: usize = 11;
/// The pair table's slots in the paired runs: 2^LP (128 pair rows).
const LP: usize = 8;

/// Pairs of MUL then MULHU on equal operands, then `extra` operations (honestly unpaired).
fn pair_program(pairs: &[(u64, u64)], extra: &[(MOp, u64, u64)]) -> Vec<u32> {
    let ops: Vec<(MOp, u64, u64)> = pairs.iter().flat_map(|&(x, y)| [(MOp::Mul, x, y), (MOp::Mulhu, x, y)]).chain(extra.iter().copied()).collect();
    program(&ops)
}

fn some_pairs() -> Vec<(u64, u64)> {
    vec![(0x1234_5678_9abc_def1, 0xfedc_ba98_7654_3211), (u64::MAX, u64::MAX), (7, 9), (1 << 63, 3), (0xdead_beef, 0x1_0000_0001), (5, 0), (u64::MAX, 2), (0x8000_0000_0000_0001, 0x7fff_ffff_ffff_ffff)]
}

impl MRun {
    /// Rows per half of the pair table.
    fn half(&self) -> usize {
        1 << (self.lp - 1)
    }

    /// The single table rebuilt (honest rows) without every cycle the pair table points at.
    fn resingle(&mut self) {
        let t = 1usize << self.n;
        let mut bits = vec![0u64; t.div_ceil(64)];
        for &c in &self.ptau {
            bits[c as usize / 64] |= 1 << (c % 64);
        }
        self.rows = mtable::MTable::honest_excluding(&self.trace, &self.rom, self.l, Some(&bits)).rows;
    }

    /// The coverage parity of both tables (before `mcov_flip`).
    fn parity(&self) -> Vec<u64> {
        let t = 1usize << self.n;
        let tau: Vec<u32> = self.rows.iter().map(|r| r.t).collect();
        let mut par = mtable::mcov_of(&tau, t);
        for (m, p) in par.iter_mut().zip(mtable::mcov_of(&self.ptau, t)) {
            *m ^= p;
        }
        par
    }

    /// mcov set to the honest run's (which Spartan accepts) whatever the forged tables' parity: a coverage
    /// forgery then reaches the Router's coverage sum instead of Spartan.
    fn honest_mcov(&mut self, honest: &MRun) {
        let (par, want) = (self.parity(), honest.parity());
        self.mcov_flip = (0..1usize << self.n).filter(|&c| (par[c / 64] ^ want[c / 64]) >> (c % 64) & 1 == 1).collect();
        assert!(!self.mcov_flip.is_empty(), "the tables' coverage parity is honest");
    }

    /// The cycle of the first M operation `op` on operands (x, y).
    fn cycle_of(&self, op: MOp, x: u64, y: u64) -> u32 {
        (0..self.trace.cycles.len())
            .find(|&t| {
                let c = &self.trace.cycles[t];
                c.normal() && self.rom.row(c.fetch as usize).mop == 1 << op.mop_bit() && (c.rv2, c.rv1) == (x, y)
            })
            .expect("the operation runs") as u32
    }
}

/// Honest pairs (with unpaired operations in the single table, and permuted pair rows) are accepted.
#[test]
fn pair_table_honest_runs_are_accepted() {
    both_op_sets(|| {
        let extra = [(MOp::Mulh, 0x8000_0000_0000_0007, 11), (MOp::Mul, 3, 5), (MOp::Divu, 99, 7)];
        let r = MRun::honest_paired(&pair_program(&some_pairs(), &extra), NP, L, LP);
        assert_eq!((r.lp, r.ptau.len()), (LP, 1 << LP));
        assert_eq!(r.violations(), (vec![], 0));
        r.verdict().expect("honest pairs");
        // Pair rows in another order (both halves alike) and three copies of pair 1 among the padding (odd
        // multiplicity 1 + 2): coverage parity is unchanged.
        let mut p = MRun::honest_paired(&pair_program(&some_pairs(), &[]), NP, L, LP);
        let h = p.half();
        p.ptau.swap(1, 4);
        p.ptau.swap(h + 1, h + 4);
        let pad = some_pairs().len();
        for j in [pad, pad + 1] {
            (p.ptau[j], p.ptau[h + j]) = (p.ptau[1], p.ptau[h + 1]);
        }
        p.verdict().expect("permuted pairs and an even number of extra copies");
    });
}

/// Forged pair tables are rejected: operands that differ although the product holds, a MULHU paired with the
/// wrong MUL, an M operation in neither table, a MUL whose partner slot is not a MULHU, a missing slot, a
/// duplicated slot, padding of odd multiplicity, a low-half slot pointing at a MULHU, and a forged value of the
/// single table's row merge. Each forgery keeps
/// every other relation true where it can, so one check catches it: the operand and kind claims (through the
/// Router, at Trees M), the product (fpcheck), coverage with mcov the tables' parity (Spartan's mcov = g_m) and
/// coverage with mcov honest (the Router's coverage sum).
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn pair_table_forgeries_are_rejected() {
    both_op_sets(|| {
        let pairs = some_pairs();
        // MUL(2, 3) = 6 and MULHU(1, 6) = 0 run unpaired: as a pair, X·Y = 6 = W_lo + 2^64·W_hi holds, but the
        // operands differ.
        let extra = [(MOp::Mul, 2, 3), (MOp::Mulhu, 1, 6), (MOp::Mul, 11, 13)];
        let words = pair_program(&pairs, &extra);
        let honest = MRun::honest_paired(&words, NP, L, LP);
        honest.verdict().expect("honest");
        let h = honest.half();
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        (r.ptau[3], r.ptau[h + 3]) = (r.cycle_of(MOp::Mul, 2, 3), r.cycle_of(MOp::Mulhu, 1, 6));
        r.resingle();
        rejected(&r, "pair with different operands (the product holds)", TREES_BM);
        // Pairs 2 = (7, 9) and 5 = (5, 0) both have MULHU 0: swapped, each product still holds.
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(h + 2, h + 5);
        rejected(&r, "MULHU paired with the wrong MUL (the products hold)", TREES_BM);
        // Pairs 0 and 1 have different MULHUs: the product fails too.
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(h, h + 1);
        rejected(&r, "MULHU paired with the wrong MUL (the product fails)", FPCHECK);
        // A lone MUL in neither table.
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        let lone = r.cycle_of(MOp::Mul, 11, 13);
        r.rows.retain(|row| row.t != lone);
        let last = (1u32 << NP) - 1;
        let pad = *r.rows.last().unwrap();
        r.rows.push(MRow { t: last, ..pad });
        rejected(&r, "an M operation in neither table (mcov the tables' parity)", SPARTAN);
        r.honest_mcov(&honest);
        rejected(&r, "an M operation in neither table (mcov honest)", TREES_BM);
        // A MUL whose partner slot points at a non-M cycle (no product half from a MULHU).
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        let non_m = (0..r.trace.cycles.len() as u32).find(|&t| r.rom.row(r.trace.cycles[t as usize].fetch as usize).mop == 0).unwrap();
        r.ptau[h + 2] = non_m;
        // Pair 2's MULHU goes back to the single table.
        r.resingle();
        rejected(&r, "a MUL paired with a non-M cycle", TREES_BM);
        // Slot coverage.
        // Slot coverage, with mcov the tables' parity (Spartan) and honest (the Router's coverage sum).
        let p = pairs.len() + 1;
        let missing = |r: &mut MRun| (r.ptau[2], r.ptau[h + 2]) = (r.ptau[0], r.ptau[h]);
        let duplicated = |r: &mut MRun| (r.ptau[p], r.ptau[h + p]) = (r.ptau[3], r.ptau[h + 3]);
        let odd = |r: &mut MRun| {
            for k in p..p + 3 {
                (r.ptau[k], r.ptau[h + k]) = (r.ptau[1], r.ptau[h + 1]);
            }
        };
        type Forge<'a> = &'a dyn Fn(&mut MRun);
        let cases: [(&str, Forge); 3] = [
            ("a missing slot (pair 2 replaced by pair 0)", &missing),
            ("a duplicated slot (a padding row copies pair 3 once)", &duplicated),
            ("padding of odd multiplicity (three more copies of pair 1)", &odd),
        ];
        for (case, forge) in cases {
            let mut r = MRun::honest_paired(&words, NP, L, LP);
            forge(&mut r);
            rejected(&r, &format!("{case}, mcov the tables' parity"), SPARTAN);
            r.honest_mcov(&honest);
            rejected(&r, &format!("{case}, mcov honest"), TREES_BM);
        }
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(4, h + 4);
        rejected(&r, "a low-half slot pointing at a MULHU (the product fails)", FPCHECK);
        // Pair 5 = (5, 0): both halves are 0, so swapped the product holds; only the kinds are wrong.
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(5, h + 5);
        rejected(&r, "a low-half slot pointing at a MULHU (the product holds)", TREES_BM);
        // The single table's row merge (M16.3): a forged value at the merged row point.
        mstages::FORGE_MERGE.with(|c| c.set(Some(|v: &mut [K]| v[0] += one())));
        rejected(&honest, "a forged value at the single table's merged row point", MERGE);
        mstages::FORGE_MERGE.with(|c| c.set(None));
    });
}

/// m5 (review): the single table's row merge on a large single table with a pair table: a mixed program at n = 22
/// (single M operations of every kind, about 2^20 of them, and MUL/MULHU pairs, ℓ′ = 20), proved and verified with
/// and without the merge (forced either way; the size rule `mstages::row_merge` leaves it out at ℓ > n − 3). Phase times come from `BINARY_JOLT_TIMING=1`; run on an otherwise idle host with
/// `--ignored --nocapture` under the lock.
#[test]
#[ignore]
fn row_merge_cost_on_a_large_single_table() {
    let n = 22;
    let target = (1usize << n) - (1 << n) / 8 - 4;
    let words = crate::testkit::random_program_pairs(0x5eed_c0de, target, 8, &MOp::ALL, 2);
    let f = crate::testkit::fixture_words_pairs(n, words, None, Some(20));
    eprintln!("row merge cost: n={n} l={} lp={} live pairs={} single rows={}", f.l, f.lp, f.pt.m, f.mt.rows.len());
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let public = f.public(&pm);
    let packed = f.pack(&private);
    for merge in [true, false, true] {
        mstages::MERGE_OVERRIDE.with(|c| c.set(Some(merge)));
        let wit = Witness { stages: f.stages(&private), words: &packed };
        let t0 = std::time::Instant::now();
        let mut p = jt::prover(b"merge-cost");
        let claimed = frontend::prove(&mut p, &public, &wit).expect("prove");
        let t_prove = t0.elapsed().as_secs_f64();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"merge-cost", &narg);
        assert_eq!(frontend::verify(&mut v, &public).expect("verify"), claimed);
        v.finish().expect("finish");
        eprintln!("row merge cost: merge={merge} frontend_prove={:.1} ms narg={} bytes", 1e3 * t_prove, narg.len());
    }
    mstages::MERGE_OVERRIDE.with(|c| c.set(None));
}

/// `forge_along_selector` at the pair stage's BitZ point only (LP + 7 coordinates; the single table's has L + 8).
fn forge_pair_along_selector(v: &mut [K; 4], point: &[K]) {
    if point.len() == LP + 7 {
        forge_along_selector(v, point);
    }
}

/// A paired run whose cycles `targets` (cycle, forged wv) write a forged value (the register file follows), with
/// the honest pairing of the resulting trace in a pair table of 2^LP slots.
fn paired_forged(words: &[u32], targets: &[(usize, u64)]) -> MRun {
    let mut r = MRun::new(words, NP, L, |u, rr, c, m| {
        if let Some(&(_, w)) = targets.iter().find(|t| t.0 == u) {
            assert!(rr.mop != 0);
            c.inc_reg ^= c.wv ^ w;
            c.wv = w;
            m.regs[c.wa as usize] = w;
        }
    });
    let pairs = crate::mtable_pair::find_pairs(&r.trace, &r.rom);
    let live = pairs.len().min(1 << (LP - 1)) & !1;
    let pt = crate::mtable_pair::PairTable::honest(&pairs[..live], LP, 1 << NP);
    r.rows = mtable::MTable::honest_excluding(&r.trace, &r.rom, L, Some(&pt.paired(1 << NP))).rows;
    (r.lp, r.ptau) = (LP, pt.tau);
    r
}

/// Forged pair-stage messages and wrong results of paired cycles (review m3): the pair word values along
/// BitZ's selector kernel (bound only through PX, PY at r ‖ β), e_p + 1, a paired MULHU with a wrong result, a paired
/// MUL with a bit flipped, and the p-alias on a pair, which only the parity row stops.
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn pair_stage_forged_messages_and_results_are_rejected() {
    both_op_sets(|| {
        let words = pair_program(&some_pairs(), &[(MOp::Mul, 11, 13)]);
        let honest = MRun::honest_paired(&words, NP, L, LP);
        honest.verdict().expect("honest");
        let forged = |hook: &dyn Fn(bool), case: &str, want: &str| {
            hook(true);
            let got = honest.verdict();
            hook(false);
            eprintln!("{case}: {got:?}");
            assert_eq!(got, Err(Error::Reject(want_static(want))), "{case}");
        };
        forged(&|on| mstages::FORGE_WORDS.with(|c| c.set(on.then_some(forge_pair_along_selector as mstages::WordForgery))), "pair word values along the selector kernel", TREES_BM);
        forged(&|on| mstages::FORGE_EP.with(|c| c.set(on)), "e_p + 1", TREES_BM);
        // A paired MULHU of (7, 9) writes 1; a paired MUL with bit 37 flipped.
        let hi = honest.cycle_of(MOp::Mulhu, 7, 9) as usize;
        let r = paired_forged(&words, &[(hi, 1)]);
        assert!(r.ptau.contains(&(hi as u32)));
        rejected(&r, "a paired MULHU with a wrong result", FPCHECK);
        let lo = honest.cycle_of(MOp::Mul, 0x1234_5678_9abc_def1, 0xfedc_ba98_7654_3211) as usize;
        let r = paired_forged(&words, &[(lo, honest.trace.cycles[lo].wv ^ (1 << 37))]);
        assert!(r.ptau.contains(&(lo as u32)));
        rejected(&r, "a paired MUL with bit 37 flipped", FPCHECK);
        // The p-alias on a pair: MUL(0, y) = P_LO and MULHU(0, y) = P_HI, so W_lo + 2^64·W_hi = 0·y + p.
        let y = 0x9e37_79b9_7f4a_7c15u64;
        let words = pair_program(&[(0, y), (7, 9)], &[]);
        let h = MRun::honest_paired(&words, NP, L, LP);
        h.verdict().expect("honest alias base");
        let (cl, ch) = (h.cycle_of(MOp::Mul, 0, y) as usize, h.cycle_of(MOp::Mulhu, 0, y) as usize);
        let alias = paired_forged(&words, &[(cl, P_LO), (ch, P_HI)]);
        assert!(alias.ptau.contains(&(cl as u32)) && alias.ptau.contains(&(ch as u32)));
        rejected(&alias, "the p-alias on a pair, with the parity row", FPCHECK);
        mstages::NO_PARITY.with(|c| c.set(true));
        let without = alias.verdict();
        mstages::NO_PARITY.with(|c| c.set(false));
        assert_eq!(without, Ok(()), "without the parity row the p-alias passes: the row is load-bearing");
    });
}

/// Proof mutations on a run with a pair table (review m3): every `MADV_STRIDE`-th byte (default 3, both
/// bits) of the M block (the single table, the pair stage with its seed and β nonces, the row merge) and of DL-B with
/// the Router (e_p) and both trees is rejected or changes the final claim, and the proof cut anywhere in those
/// regions is rejected.
#[test]
fn pair_stage_byte_flips_and_truncations_are_rejected() {
    byte_flips_run(&MRun::honest_paired(&pair_program(&some_pairs(), &[(MOp::Mul, 11, 13)]), NP, L, LP));
}
