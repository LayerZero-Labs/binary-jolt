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
const TREES_M: &str = "Trees M: product tree layer";
const TREES_M_PAIR: &str = "Trees M pair: product tree layer";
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
    [SPARTAN, FPCHECK, TREES_M, TREES_M_PAIR, MERGE, "mcov claim without M operations"]
        .into_iter()
        .find(|w| *w == want)
        .unwrap_or_else(|| panic!("unpinned rejection {want}"))
}

fn honest_with(op: MOp, x: u64, y: u64, w: u64, cc: u64, t: u32) -> MRow {
    let (q, rr, ov) = honest_qr(op, x, y);
    complete_row(op, x, y, w, cc, q, rr, rr == 0, ov, t)
}

/// MTable::honest (one fused pass over the trace) against the definition: the rows of the
/// `m_cycles` cycles in order, then padding rows at T − 1; τ; mcov the parity of τ.
#[test]
fn honest_table_matches_definition() {
    for ops in [&[(MOp::Mul, 3, 5), (MOp::Divw, (-9i64) as u64, 4), (MOp::Mulhsu, u64::MAX, 7)][..], &[(MOp::Remu, 1 << 40, 3)][..]] {
        let r = MRun::honest(&program(ops), N, L);
        let t = mtable::MTable::honest(&r.trace, &r.rom, L);
        let ms = mtable::m_cycles(&r.trace, &r.rom);
        let last = (r.trace.cycles.len() - 1) as u32;
        let row_of = |t: u32| -> MRow {
            let c = &r.trace.cycles[t as usize];
            let rr = r.rom.row(c.fetch as usize);
            let cc = mtable::cpu_carries(c, rr);
            match MOp::from_mop(rr.mop) {
                Some(op) if c.normal() => mtable::honest_row(op, c.rv2, c.rv1, c.wv, cc, t),
                _ => MRow { x: c.rv2, y: c.rv1, w: c.wv, cc, k: rr.mop, t, ..MRow::default() },
            }
        };
        let want: Vec<MRow> = (0..1usize << L).map(|j| if j < ms.len() { row_of(ms[j]) } else { row_of(last) }).collect();
        let tau: Vec<u32> = want.iter().map(|w| w.t).collect();
        assert!(ms.len() < 1 << L, "the program leaves padding rows");
        assert_eq!(t.rows, want);
        assert_eq!(t.tau, tau);
        assert_eq!(t.mcov, mtable::mcov_of(&tau, r.trace.cycles.len()));
    }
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
        rejected(&r, "x read from another cycle", TREES_M);
        // A padding row pointing at a non-M cycle with a forged k (MUL of that cycle's ports).
        let mut r = MRun::honest(&words, N, L);
        let pad = r.rows.len() - 1;
        let t2 = 3u32; // a LOAD/ALU cycle of the operand loads
        let c = r.trace.cycles[t2 as usize];
        let cc2 = mtable::cpu_carries(&c, r.rom.row(c.fetch as usize));
        r.rows[pad] = row_for(MOp::Mul, c.rv2, c.rv1, cc2, t2);
        rejected(&r, "row at a non-M cycle with forged k", TREES_M);
        // A wrong kind selector: the DIVU cycle's row as a REMU row.
        let mut r = MRun::honest(&words, N, L);
        let j = mr[2];
        let (x, y, cc, t) = (r.rows[j].x, r.rows[j].y, r.rows[j].cc, r.rows[j].t);
        r.rows[j] = row_for(MOp::Remu, x, y, cc, t);
        // The programs' own op set has no REMU rows, so Spartan rejects the row; with every op set the Router does.
        rejected(&r, "k of another operation", if full_op_set() { TREES_M } else { SPARTAN });
        // x and y swapped.
        let mut r = MRun::honest(&words, N, L);
        let j = mr[2];
        let (x, y, t) = (r.rows[j].x, r.rows[j].y, r.rows[j].t);
        r.rows[j] = row_for(MOp::Divu, y, x, carries(x, u64::MAX, false), t);
        rejected(&r, "x and y swapped", TREES_M);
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
        rejected(&r, "forged cc", TREES_M);
        // Two M cycles routed to each other's rows: τ swapped, the row values kept. Every M cycle
        // still has exactly one row (coverage holds), but each row's x, y, w are not its cycle's.
        let mut r = MRun::honest(&words, N, L);
        let (j0, j1) = (mr[0], mr[1]);
        let (t0, t1) = (r.rows[j0].t, r.rows[j1].t);
        r.rows[j0].t = t1;
        r.rows[j1].t = t0;
        rejected(&r, "two M cycles routed to each other's rows", TREES_M);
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
        rejected(&r, "M cycle without a row (mcov forged)", TREES_M);
        // Two rows for one M cycle (parity 0), with and without forged mcov.
        let mut r = MRun::honest(&words, N, L);
        r.rows[pad] = r.rows[j];
        rejected(&r, "two rows for one M cycle (mcov = parity)", SPARTAN);
        r.mcov_flip.push(t);
        rejected(&r, "two rows for one M cycle (mcov forged)", TREES_M);
        // mcov forged on a cycle with g_m = 0.
        let mut r = MRun::honest(&words, N, L);
        r.mcov_flip.push(5);
        rejected(&r, "mcov forged on a non-M cycle", TREES_M);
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
    rejected(&r, "absent op: k_REM set on a MUL row", TREES_M);
    // A padding row pointing at a non-M cycle with an absent operation's honest row.
    let mut r = MRun::honest(&program(&ops), N, L);
    let pad = r.rows.len() - 1;
    let t2 = 3u32;
    let c = r.trace.cycles[t2 as usize];
    let cc2 = mtable::cpu_carries(&c, r.rom.row(c.fetch as usize));
    r.rows[pad] = honest_with(MOp::Remu, c.rv2, c.rv1, MOp::Remu.eval(c.rv2, c.rv1), cc2, t2);
    rejected(&r, "absent op: REMU row at a non-M cycle", TREES_M);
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

/// A claim on M block `name` at a random point, with its honest value (dense oracle).
fn m_claim(mc: &Circuit, mplanes: &Planes, seg: Segment, name: &str, rng: &mut TestRng) -> Claim {
    let b = mc.blocks.iter().find(|b| b.name == name).unwrap();
    let lw = b.size.trailing_zeros() as usize;
    let rows = mplanes.words * 64;
    let mut tab = vec![zero(); b.size * rows];
    for j in 0..rows {
        for f in 0..b.size {
            tab[f + b.size * j] = K::from_raw(((mplanes.word(b.base + f, j / 64) >> (j % 64)) & 1) as u128);
        }
    }
    let point = rng.ks(lw + rows.trailing_zeros() as usize);
    Claim { poly: Poly::Virtual(seg), value: mle(&tab, &point), point }
}

/// A prover transcript that records the proof offset and length of every message.
struct Sends(jt::P<jt::ProverState>, Vec<(usize, usize)>);

impl ProverTr for Sends {
    fn send(&mut self, v: &[K]) {
        self.1.push((self.0.narg().len(), v.len()));
        self.0.send(v)
    }
    fn challenge(&mut self) -> K {
        self.0.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.0.challenges(n)
    }
    fn grind(&mut self, bits: u32) {
        self.0.grind(bits)
    }
}

/// Every edit of an honest list (drop, swap, duplicate, wrong block) is rejected by `verify`, as an error: a
/// verifier that panics on a malformed list fails the test.
fn lists_rejected(case: &str, claims: &[Claim], wrong: Claim, verify: &dyn Fn(&[Claim], &[u8]) -> bool, prove: &dyn Fn(&[Claim]) -> Vec<u8>) {
    let narg = prove(claims);
    assert!(verify(claims, &narg), "{case}: the honest list verifies");
    let mut edits: Vec<(String, Vec<Claim>)> = Vec::new();
    for i in 0..claims.len() {
        let mut v = claims.to_vec();
        v.remove(i);
        edits.push((format!("drop {i}"), v));
        let mut v = claims.to_vec();
        v.push(claims[i].clone());
        edits.push((format!("duplicate {i}"), v));
    }
    for i in 1..claims.len() {
        if claims[i] != claims[0] {
            let mut v = claims.to_vec();
            v.swap(0, i);
            edits.push((format!("swap 0 {i}"), v));
        }
    }
    let mut v = claims.to_vec();
    v[0] = wrong;
    edits.push(("wrong block".into(), v));
    for (name, list) in edits {
        assert!(!verify(&list, &narg), "{case}: {name} accepted");
    }
}

#[test]
fn m_stage_claim_lists_are_bound() {
    // Every M block is nonzero somewhere (a duplicated claim on an all-zero block is a true claim).
    let r = MRun::honest(&program(&[(MOp::Mulh, 0x8000_0000_0000_0007, (-11i64) as u64), (MOp::Rem, 99, (-7i64) as u64), (MOp::Divuw, 1 << 35, 5)]), N, L);
    let b = r.build();
    let (mc, mmap) = (&r.mcircuit, &r.mmap);
    let mut rng = TestRng(0xc1a1);
    // DL-M1: p, pp, hi, yn and a second hi claim.
    let dl1: [Segment; 4] = [Segment::MP, Segment::MPp, Segment::MHi, Segment::MYn];
    let names1 = [("m.p", Segment::MP), ("m.pp", Segment::MPp), ("m.hi", Segment::MHi), ("m.yn", Segment::MYn), ("m.hi", Segment::MHi)];
    let claims: Vec<Claim> = names1.iter().map(|&(n, s)| m_claim(mc, &b.mplanes, s, n, &mut rng)).collect();
    assert!(claims.iter().all(|c| c.value != zero()), "nonzero blocks");
    let wrong = m_claim(mc, &b.mplanes, Segment::MA, "m.a", &mut rng);
    lists_rejected(
        "DL-M1",
        &claims,
        wrong,
        &|cs, narg| {
            let mut v = jt::verifier(b"lists", narg);
            crate::dl::verify_broadcast_with(&mut v, mc, mmap, &dl1, cs, true).is_ok()
        },
        &|cs| {
            let mut p = jt::prover(b"lists");
            crate::dl::prove_broadcast_with(&mut p, mc, mmap, &b.mplanes, &dl1, cs, true).unwrap();
            p.narg().to_vec()
        },
    );
    // DL-M2.
    let dl2: [Segment; 5] = [Segment::MA, Segment::MB, Segment::MLo, Segment::ME, Segment::MSg];
    let names2 = [("m.a", Segment::MA), ("m.b", Segment::MB), ("m.lo", Segment::MLo), ("m.E", Segment::ME), ("m.sg", Segment::MSg), ("m.a", Segment::MA)];
    let claims: Vec<Claim> = names2.iter().map(|&(n, s)| m_claim(mc, &b.mplanes, s, n, &mut rng)).collect();
    let wrong = m_claim(mc, &b.mplanes, Segment::MHi, "m.hi", &mut rng);
    lists_rejected(
        "DL-M2",
        &claims,
        wrong,
        &|cs, narg| {
            let mut v = jt::verifier(b"lists", narg);
            crate::dl::verify_broadcast_with(&mut v, mc, mmap, &dl2, cs, true).is_ok()
        },
        &|cs| {
            let mut p = jt::prover(b"lists");
            crate::dl::prove_broadcast_with(&mut p, mc, mmap, &b.mplanes, &dl2, cs, true).unwrap();
            p.narg().to_vec()
        },
    );
    // The M Router.
    let names3 = [("m.x", Segment::MX), ("m.y", Segment::MY), ("m.w", Segment::MW), ("m.cc", Segment::MCc), ("m.k", Segment::MK), ("m.y", Segment::MY)];
    let claims: Vec<Claim> = names3.iter().map(|&(n, s)| m_claim(mc, &b.mplanes, s, n, &mut rng)).collect();
    let wrong = m_claim(mc, &b.mplanes, Segment::MA, "m.a", &mut rng);
    let (c, n, l, tau) = (&r.circuit, r.n, r.l, &b.tau);
    // Spartan's mcov claim on the CPU planes (coverage, folded into the Router).
    let mcov = m_claim(c, &b.planes, Segment::Mcov, "virtual.mcov", &mut rng);
    // R6: the Router's final check is Trees M's root layer, so the Router is verified with the tree.
    let route_prove = |cs: &[Claim], mcov: &Claim| {
        let mut p = jt::prover(b"lists");
        let out = mstages::router_prove(&mut p, c, mc, &b.planes, tau, n, l, cs, mcov).unwrap();
        crate::tree::prove_weighted(&mut p, &b.mplanes, mmap, &out.addr).unwrap();
        p.narg().to_vec()
    };
    let route_verify = |cs: &[Claim], mcov: &Claim, narg: &[u8]| {
        let mut v = jt::verifier(b"lists", narg);
        mstages::router_verify(&mut v, c, mc, n, l, cs, mcov).and_then(|out| crate::tree::verify_weighted(&mut v, mmap, &out.addr)).is_ok()
    };
    lists_rejected("M Router", &claims, wrong, &|cs, narg| route_verify(cs, &mcov, narg), &|cs| route_prove(cs, &mcov));
    // The coverage claim is bound: a wrong mcov value, or one at another point, is rejected.
    let honest = route_prove(&claims, &mcov);
    let mut forged = mcov.clone();
    forged.value += one();
    let mut moved = mcov.clone();
    moved.point[0] += one();
    for (bad, what) in [(forged, "mcov value + 1"), (moved, "mcov at another point")] {
        assert!(!route_verify(&claims, &bad, &honest), "M Router accepted {what}");
    }
    // R6: the root weight is the verifier's own. A forged ζ (it sets the weight's C_r) is
    // rejected at Trees M's root, and so is a root weight with any part changed.
    let width: usize = ["direct.rest0", "virtual.rv1", "virtual.rv2", "virtual.wv", "virtual.rom3"].iter().map(|b| c.blocks.iter().find(|x| x.name == *b).unwrap().size).sum();
    let zeta_at = {
        let mut p = Sends(jt::prover(b"lists"), Vec::new());
        // Only the Router's messages matter here, not its output.
        let _ = mstages::router_prove(&mut p, c, mc, &b.planes, tau, n, l, &claims, &mcov).unwrap();
        // ζ: the Router's one message of `width` elements (16 bytes each).
        let z: Vec<usize> = p.1.iter().filter(|s| s.1 == width).map(|s| s.0).collect();
        assert_eq!(z.len(), 1, "one ζ message");
        z[0]
    };
    for k in [0usize, 70, width - 1] {
        let mut bad = honest.clone();
        bad[zeta_at + 16 * k] ^= 1;
        assert!(!route_verify(&claims, &mcov, &bad), "forged zeta {k} accepted");
    }
    let out = {
        let mut p = jt::prover(b"lists");
        mstages::router_prove(&mut p, c, mc, &b.planes, tau, n, l, &claims, &mcov).unwrap()
    };
    let tree_ok = |claim: &crate::tree::WeightedAddrClaim| {
        // The tree part of the honest proof, after the Router's bytes.
        let mut v = jt::verifier(b"lists", &honest);
        // The forged claim replaces the Router's own address claim.
        let _ = mstages::router_verify(&mut v, c, mc, n, l, &claims, &mcov).unwrap();
        crate::tree::verify_weighted(&mut v, mmap, claim).is_ok()
    };
    assert!(tree_ok(&out.addr));
    let mut edits: Vec<(&str, crate::tree::WeightedAddrClaim)> = Vec::new();
    let mut e = out.addr.clone();
    e.value += one();
    edits.push(("value + 1", e));
    let mut e = out.addr.clone();
    e.weight.constant += one();
    edits.push(("weight constant + 1", e));
    let mut e = out.addr.clone();
    e.weight.terms[0].1 += one();
    edits.push(("weight scale + 1", e));
    let mut e = out.addr.clone();
    e.weight.terms[0].0[0] += one();
    edits.push(("weight point moved", e));
    let mut e = out.addr.clone();
    e.weight.terms.pop();
    edits.push(("weight term dropped", e));
    let mut e = out.addr.clone();
    e.rho[0] += one();
    edits.push(("rho moved", e));
    for (what, claim) in edits {
        assert!(!tree_ok(&claim), "Trees M root accepted {what}");
    }
    // R3: DL-B and the Router in one sumcheck, then Trees M. The honest joint proof verifies; it is
    // rejected for a wrong DL-B claim, a wrong Router claim or a wrong mcov value, and with a
    // forged value of a column both read (rv1, sent with DL-B's values) or of a Router-only column
    // (wv, D.rest0 or rom3 among the extra values).
    let dlb_segs = [Segment::Xa, Segment::B];
    let dlb = vec![m_claim(c, &b.planes, Segment::Xa, "virtual.xa", &mut rng), m_claim(c, &b.planes, Segment::B, "virtual.b", &mut rng)];
    let map = &r.map;
    let joint_prove = |dl: &[Claim], cs: &[Claim]| {
        let mut p = Sends(jt::prover(b"joint"), Vec::new());
        let (_, mr) = mstages::router_with_dlb_prove(&mut p, c, mc, map, &b.planes, mstages::MTabs::single(tau, l), n, (&dlb_segs, dl), cs, &mcov).unwrap();
        crate::tree::prove_weighted(&mut p, &b.mplanes, mmap, &mr.addr).unwrap();
        (p.0.narg().to_vec(), p.1)
    };
    let joint_verify = |dl: &[Claim], cs: &[Claim], mcov: &Claim, narg: &[u8]| {
        let mut v = jt::verifier(b"joint", narg);
        mstages::router_with_dlb_verify(&mut v, c, mc, map, (n, [l, crate::mtable::NO_TABLE]), (&dlb_segs, dl), cs, mcov)
            .and_then(|(_, mr)| crate::tree::verify_weighted(&mut v, mmap, &mr.addr))
            .and_then(|o| v.finish().map(|_| o))
            .is_ok()
    };
    let (honest_j, sends) = joint_prove(&dlb, &claims);
    assert!(joint_verify(&dlb, &claims, &mcov, &honest_j), "joint stage: honest proof");
    let mut bad = dlb.clone();
    bad[0].value += one();
    assert!(!joint_verify(&bad, &claims, &mcov, &honest_j), "joint stage accepted a wrong DL-B claim");
    let mut bad = claims.clone();
    bad[2].value += one();
    assert!(!joint_verify(&dlb, &bad, &mcov, &honest_j), "joint stage accepted a wrong Router claim");
    let mut bad = mcov.clone();
    bad.value += one();
    assert!(!joint_verify(&dlb, &claims, &bad, &honest_j), "joint stage accepted a wrong mcov value");
    // The n joint rounds, then DL-B's values, then the Router's extra values.
    assert_eq!(sends.iter().take(n).filter(|s| s.1 == 3).count(), n, "n joint round messages");
    let (dl_msg, extra_msg) = (sends[n], sends[n + 1]);
    let dl_cols = crate::dl::broadcast_source_columns(c, map, &dlb_segs);
    let extra = mstages::router_extra(c, map, &dlb_segs);
    assert_eq!((dl_msg.1, extra_msg.1), (dl_cols.len(), extra.len()));
    // M12: the Router sends D.rest0, wv and rom3 (64 + 64 + 16); rv1 and rv2 are DL-B's values.
    assert_eq!(extra.len(), 144, "the Router's extra values");
    let block = |name: &str| c.blocks.iter().find(|x| x.name == name).unwrap().base;
    let rv1 = dl_cols.binary_search(&block("virtual.rv1")).expect("DL-B sends rv1");
    let mut forged: Vec<(&str, usize)> = vec![("shared rv1", dl_msg.0 + 16 * (rv1 + 3))];
    for name in ["virtual.wv", "direct.rest0", "virtual.rom3"] {
        if let Ok(i) = extra.binary_search(&block(name)) {
            forged.push((name, extra_msg.0 + 16 * (i + 1)));
        }
    }
    assert!(forged.len() >= 2, "the Router sends some column DL-B does not");
    for (what, pos) in forged {
        let mut bad = honest_j.clone();
        bad[pos] ^= 1;
        assert!(!joint_verify(&dlb, &claims, &mcov, &bad), "joint stage accepted a forged {what} value");
    }
    // The fused t phase (non-decreasing τ) sends the bytes of the one on materialized tables.
    let router_bytes = |tables: bool| {
        mstages::ROUTER_TABLES.with(|g| g.set(tables));
        let mut p = jt::prover(b"fused");
        // Only the proof bytes are compared.
        let _ = mstages::router_prove(&mut p, c, mc, &b.planes, tau, n, l, &claims, &mcov).unwrap();
        mstages::ROUTER_TABLES.with(|g| g.set(false));
        p.narg().to_vec()
    };
    assert!(tau.windows(2).all(|w| w[0] <= w[1]) && n >= 7);
    assert!(router_bytes(false) == router_bytes(true), "fused M Router t phase changes the proof bytes");
    // Trees M: the two address claims (different rho), swapped or dropped.
    let bits = mstages::tau_bits(mc, n);
    let ra = |rho: Vec<K>, point: Vec<K>| {
        let value = crate::tree::ra_value(&b.mplanes, &bits, &rho, &point);
        EqAddrClaim { bits: bits.clone(), rho, point, value }
    };
    let trees = vec![ra(rng.ks(n), rng.ks(l)), ra(rng.ks(n), rng.ks(l))];
    let mut p = jt::prover(b"trees");
    crate::tree::prove(&mut p, &b.mplanes, mmap, &trees).unwrap();
    let narg = p.narg().to_vec();
    let check = |cs: &[EqAddrClaim]| {
        let mut v = jt::verifier(b"trees", &narg);
        crate::tree::verify(&mut v, mmap, cs).is_ok()
    };
    assert!(check(&trees));
    assert!(!check(&[trees[1].clone(), trees[0].clone()]), "Trees M swapped");
    assert!(!check(&trees[..1]), "Trees M dropped");
    let mut bad = trees.clone();
    bad[1].value += one();
    assert!(!check(&bad), "Trees M wrong value");
}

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
    // The M block (M-Spartan .. DL-M2, and with a pair table the pair stage and the row merge) and, since R3, DL-B
    // with the M Router (e_p) and Trees M (both trees).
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

/// Honest word columns of 2^l rows (a·b = lo + 2^64·hi), the last quarter zero padding rows.
fn product_words(l: usize, seed: u64) -> [Vec<u64>; 4] {
    let mut rng = TestRng(seed);
    let n = 1usize << l;
    let mut w: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; n]);
    let [wa, wb, wlo, whi] = &mut w;
    for (((a, b), lo), hi) in wa.iter_mut().zip(wb.iter_mut()).zip(wlo.iter_mut()).zip(whi.iter_mut()).take(n - n / 4) {
        (*a, *b) = (rng.next_u64(), rng.next_u64());
        let p = *a as u128 * *b as u128;
        (*lo, *hi) = (p as u64, (p >> 64) as u64);
    }
    w
}

/// A prover transcript that records where each message starts in the NARG string, and its length.
struct Rec {
    p: jt::P<jt::ProverState>,
    sends: Vec<(usize, usize)>,
}

impl ProverTr for Rec {
    fn send(&mut self, v: &[K]) {
        self.sends.push((self.p.narg().len(), v.len()));
        self.p.send(v);
    }
    fn challenge(&mut self) -> K {
        self.p.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.p.challenges(n)
    }
    fn grind(&mut self, bits: u32) {
        self.p.grind(bits);
    }
}

impl crate::bitz::ParGrind for Rec {
    fn grind_par(&mut self, bits: u32) {
        self.p.grind_par(bits);
    }
}

impl crate::fpcheck::Labeled for Rec {
    fn label(&mut self, bytes: &[u8]) {
        self.p.label(bytes);
    }
}

/// BitZ's profile with r₁ = `r1` (BitZ's by default).
fn profile(r1: Option<usize>) -> crate::bitz::Profile {
    crate::bitz::Profile { r1: r1.unwrap_or(crate::bitz::Profile::SHIPPED.r1), ..crate::bitz::Profile::SHIPPED }
}

/// The stage's proof of `words` with r₁ = `r1`: (NARG, message offsets, the prover's claims).
fn mul_proof(words: &[Vec<u64>; 4], r1: Option<usize>) -> (Vec<u8>, Vec<(usize, usize)>, Vec<Claim>) {
    let mut tr = Rec { p: jt::prover(b"m-product"), sends: Vec::new() };
    let claims = mstages::mul_prove_words(&mut tr, [&words[0], &words[1], &words[2], &words[3]], &profile(r1)).expect("the prover runs");
    (tr.p.narg().to_vec(), tr.sends, claims)
}

/// The stage's verifier on `narg` for 2^l rows with r₁ = `r1`.
fn mul_check(narg: &[u8], l: usize, r1: Option<usize>) -> Result<Vec<Claim>> {
    let mut v = jt::verifier(b"m-product", narg);
    let claims = mstages::mul_verify(&mut v, l, &profile(r1))?;
    v.finish()?;
    Ok(claims)
}

/// W̃(f ‖ r) of a word column (bit f of row j), directly.
fn word_mle(words: &[u64], point: &[K]) -> K {
    let (ef, er) = (crate::eq::eq_table(&point[..6]), crate::eq::eq_table(&point[6..]));
    let mut acc = zero();
    for (j, &x) in words.iter().enumerate() {
        for (f, &e) in ef.iter().enumerate() {
            if (x >> f) & 1 == 1 {
                acc += e * er[j];
            }
        }
    }
    acc
}

/// Honest proofs verify, at the default r₁ (capped at ℓ + 8) and at a smaller one, and the four word claims are
/// the words' bit extensions at one bit point and one row point.
#[test]
fn mul_stage_proves_the_word_claims() {
    let l = 8;
    let words = product_words(l, 0x51);
    for r1 in [None, Some(12)] {
        let (narg, _, claims) = mul_proof(&words, r1);
        let got = mul_check(&narg, l, r1).expect("honest proof");
        assert_eq!(got, claims);
        assert_eq!(got.len(), 4);
        for (c, (claim, seg)) in got.iter().zip([Segment::MA, Segment::MB, Segment::MLo, Segment::MHi]).enumerate() {
            assert_eq!(claim.poly, Poly::Virtual(seg));
            assert_eq!(claim.point, got[0].point, "one point for the four words");
            assert_eq!(claim.point.len(), 6 + l);
            assert_eq!(claim.value, word_mle(&words[c], &claim.point), "word {c} (r₁ {r1:?})");
        }
    }
}

/// A wrong product on one row (a flipped bit in a, b, lo or hi), the alias L = A·B + p without its parity row,
/// and Binius64's Mersenne alias are rejected; dropping the parity row (both sides) accepts the p-alias.
#[test]
fn mul_stage_rejects_wrong_products() {
    let l = 8;
    let honest = product_words(l, 0x52);
    for c in 0..4 {
        for bit in [0u32, 37] {
            let mut w = honest.clone();
            w[c][3] ^= 1 << bit;
            let (narg, _, _) = mul_proof(&w, Some(12));
            assert!(mul_check(&narg, l, Some(12)).is_err(), "bit {bit} of word {c} flipped");
        }
    }
    // The alias: A·B = 0 on a row and L = p (lo_0 = 1 ≠ a_0·b_0).
    let mut alias = honest.clone();
    let j = 7;
    (alias[0][j], alias[2][j], alias[3][j]) = (0, P_LO, P_HI);
    assert_eq!(alias[0][j] as u128 * alias[1][j] as u128 + crate::fpcheck::P, P_LO as u128 | (P_HI as u128) << 64);
    let (narg, _, _) = mul_proof(&alias, Some(12));
    assert!(mul_check(&narg, l, Some(12)).is_err(), "the p-alias with the parity row");
    mstages::NO_PARITY.with(|c| c.set(true));
    let (narg, _, _) = mul_proof(&alias, Some(12));
    let accepted = mul_check(&narg, l, Some(12));
    mstages::NO_PARITY.with(|c| c.set(false));
    assert!(accepted.is_ok(), "without the parity row the p-alias is accepted: the row is load-bearing");
    // Binius64's alias (A·B = 0, lo = hi = 2^64 − 1): h = −(2^128 − 1) ≢ 0 mod p.
    let mut mersenne = honest.clone();
    (mersenne[0][j], mersenne[2][j], mersenne[3][j]) = (0, u64::MAX, u64::MAX);
    let (narg, _, _) = mul_proof(&mersenne, Some(12));
    assert!(mul_check(&narg, l, Some(12)).is_err(), "the Mersenne alias");
}

/// A forged BitZ fold or a forged word value is rejected; word values forged so that BitZ's bit claim still holds
/// pass the stage but are false claims (the DL layers reject them, `product_forgeries_are_rejected`).
#[test]
fn mul_stage_rejects_forged_folds_and_word_claims() {
    let l = 8;
    let words = product_words(l, 0x53);
    // r₁ = 12: t = 12, s = 4, so the fold message is the one of 16 elements.
    let (narg, sends, _) = mul_proof(&words, Some(12));
    let folds = sends.iter().filter(|s| s.1 == 16).collect::<Vec<_>>();
    assert_eq!(folds.len(), 1, "one fold message");
    for (k, byte) in [(0usize, 0usize), (5, 3), (15, 15)] {
        let mut bad = narg.clone();
        bad[folds[0].0 + 16 * k + byte] ^= 0x10;
        assert!(mul_check(&bad, l, Some(12)).is_err(), "fold {k} byte {byte}");
    }
    // One word value off: the selector check against BitZ's bit claim fails.
    mstages::FORGE_WORDS.with(|c| c.set(Some(|v: &mut [K; 4], _: &[K]| v[2] += one())));
    let (narg, _, _) = mul_proof(&words, Some(12));
    assert!(mul_check(&narg, l, Some(12)).is_err(), "a forged lo value");
    // a and b shifted along the selector's kernel: Σ_w eq(σ, w)·v_w is unchanged (characteristic 2).
    mstages::FORGE_WORDS.with(|c| c.set(Some(forge_along_selector)));
    let (narg, _, _) = mul_proof(&words, Some(12));
    mstages::FORGE_WORDS.with(|c| c.set(None));
    let claims = mul_check(&narg, l, Some(12)).expect("the stage alone cannot see it");
    assert_ne!(claims[0].value, word_mle(&words[0], &claims[0].point), "a false claim on a");
    assert_ne!(claims[1].value, word_mle(&words[1], &claims[1].point), "a false claim on b");
}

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
        rejected(&r, "pair with different operands (the product holds)", TREES_M);
        // Pairs 2 = (7, 9) and 5 = (5, 0) both have MULHU 0: swapped, each product still holds.
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(h + 2, h + 5);
        rejected(&r, "MULHU paired with the wrong MUL (the products hold)", TREES_M);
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
        rejected(&r, "an M operation in neither table (mcov honest)", TREES_M);
        // A MUL whose partner slot points at a non-M cycle (no product half from a MULHU).
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        let non_m = (0..r.trace.cycles.len() as u32).find(|&t| r.rom.row(r.trace.cycles[t as usize].fetch as usize).mop == 0).unwrap();
        r.ptau[h + 2] = non_m;
        // Pair 2's MULHU goes back to the single table.
        r.resingle();
        rejected(&r, "a MUL paired with a non-M cycle", TREES_M);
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
            rejected(&r, &format!("{case}, mcov honest"), TREES_M);
        }
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(4, h + 4);
        rejected(&r, "a low-half slot pointing at a MULHU (the product fails)", FPCHECK);
        // Pair 5 = (5, 0): both halves are 0, so swapped the product holds; only the kinds are wrong.
        let mut r = MRun::honest_paired(&words, NP, L, LP);
        r.ptau.swap(5, h + 5);
        rejected(&r, "a low-half slot pointing at a MULHU (the product holds)", TREES_M);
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
        forged(&|on| mstages::FORGE_WORDS.with(|c| c.set(on.then_some(forge_pair_along_selector as mstages::WordForgery))), "pair word values along the selector kernel", TREES_M);
        forged(&|on| mstages::FORGE_EP.with(|c| c.set(on)), "e_p + 1", TREES_M);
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
