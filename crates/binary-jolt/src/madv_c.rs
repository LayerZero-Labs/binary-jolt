//! Invalid witnesses of the RV64IMAC IALIGN = 16 code table (specs/binary-jolt/rv64imac.md C4, C9;
//! docs/rv64imac-plan.md §6.5), as unit tests: each forged witness keeps every other owner
//! consistent with the forgery (the cycle is executed under the forged row, so the register file,
//! RAM, Next and the Routers follow it, and every later cycle steps honestly from the forged state),
//! the honest prover runs on it, and the frontend verifier rejects. A transfer to 2 mod 4 (a JALR
//! target, a JAL and a branch target, a 32-bit instruction there) is accepted.
//!
//! The forgeries: a successor pc + 4 on a compressed row and pc + 2 on a 32-bit row; a row of the other
//! length through another table (every R1CS row holds: the witness is the honest run of a sibling
//! image, the statement names the claimed one); the ROM ports of the neighbouring halfword's row
//! (pc ± 2) at the committed pc; a transfer to an odd PC; a JALR target with bit 0 kept; a successor
//! past the image end taken as its low 16 bits (a 32-bit instruction at 0xFFFC and a compressed one
//! at 0xFFFE wrap to 0, a 32-bit one at 0xFFFE to 2).

use crate::circuit::Circuit;
use crate::columns::{ColumnMap, GLayout};
use crate::exec::{inputs::TraceInputs, Config, Cycle, Init, Machine, Trace};
use crate::frontend::{self, Public, StageWitness, Witness};
use crate::mtable::{MTable, NO_TABLE};
use crate::protocol::*;
use crate::rom::{enc, flag, rvc, Rom, RomRow, ROM_WORDS};
use crate::{mosaic, twist, witness};

const LOG_RAM_WORDS: u32 = 20;
pub(crate) const N: usize = 9;

/// Compressed parcels used below (checked against `rvc::expand_rvc` in [`parcels_expand_as_named`]).
mod c {
    /// C.LI a0, 5
    pub const LI_A0_5: u16 = 0x4515;
    /// C.LI a0, 3
    pub const LI_A0_3: u16 = 0x450d;
    /// C.ADDI a0, 1
    pub const ADDI_A0_1: u16 = 0x0505;
    pub const NOP: u16 = 0x0001;
    pub const EBREAK: u16 = 0x9002;
    /// C.J +6
    pub const J_6: u16 = 0xa019;
}

/// The image of a parcel stream (32-bit instructions as two parcels, low first), zero-padded.
fn image(parcels: &[u16]) -> Vec<u32> {
    parcels.chunks(2).map(|p| p[0] as u32 | (p.get(1).copied().unwrap_or(0) as u32) << 16).collect()
}

fn w32(v: u32) -> [u16; 2] {
    [v as u16, (v >> 16) as u16]
}

/// The main program (PCs on the right): a 32-bit row at 0, compressed rows at 4, 6, 8, a 32-bit JALR
/// at 10 (2 mod 4) to 26 (2 mod 4, x5 = 27 with bit 0 cleared), then C.ADDI and C.EBREAK; output 7.
fn program() -> Vec<u32> {
    let mut p: Vec<u16> = Vec::new();
    p.extend(w32(enc::addi(5, 0, 27))); // 0
    p.extend([c::LI_A0_5, c::ADDI_A0_1, c::NOP]); // 4, 6, 8
    p.extend(w32(enc::iword(0x67, 0, 0, 1, 5))); // 10: jalr x1, 0(x5)
    p.extend([c::NOP; 6]); // 14..24
    p.extend([c::ADDI_A0_1, c::EBREAK]); // 26, 28
    image(&p)
}

/// JAL and a branch to 2 mod 4: jal x1, 6 (into the upper half of word 1: C.LI a0, 3), beq x0, x0, 6
/// at 8 to 14 (C.ADDI a0, 1), C.EBREAK at 16; output 4.
fn program_jal_branch() -> Vec<u32> {
    let mut p: Vec<u16> = Vec::new();
    p.extend(w32(enc::jword(6, 1))); // 0
    p.extend([c::NOP, c::LI_A0_3]); // 4 (never run), 6
    p.extend(w32(enc::bword(0, 6, 0, 0))); // 8
    p.extend([c::NOP, c::ADDI_A0_1, c::EBREAK]); // 12 (never run), 14, 16
    image(&p)
}

/// A program that reaches the instruction at `end_pc` (0xFFFC or 0xFFFE) once: x6 = 0 on the first
/// pass, so it jumps there; a successor past the image end is unsatisfiable, and the forged run wraps
/// to 0, where x6 = 1 sends it to a0 = 5 and EBREAK. `last` is the image's last word.
fn program_image_end(end_pc: u32, last: u32) -> Vec<u32> {
    let mut w = vec![0u32; ROM_WORDS];
    w[0] = enc::bword(1, 12, 6, 0); // 0: bne x6, x0, +12
    w[1] = enc::addi(6, 0, 1); // 4
    w[2] = enc::jword(end_pc as i32 - 8, 0); // 8: jal x0, end_pc
    w[3] = enc::addi(10, 0, 5); // 12
    w[4] = enc::EBREAK; // 16
    w[ROM_WORDS - 1] = last;
    w
}

/// A 32-bit instruction at 0xFFFE (`last` is the image's last word) reached once, whose successor
/// 0x10002 has the low 16 bits 2: C.J to 6 at 0, then C.LI a0, 5 at 2 and C.EBREAK at 4 (reached only
/// from the wrapped successor), and `jal x0, 0xFFFE` at 6.
fn program_image_end_at_2(last: u32) -> Vec<u32> {
    let mut p: Vec<u16> = vec![c::J_6, c::LI_A0_5, c::EBREAK];
    p.extend(w32(enc::jword(0xfffe - 6, 0)));
    let mut w = image(&p);
    w.resize(ROM_WORDS, 0);
    w[ROM_WORDS - 1] = last;
    w
}

/// How cycle `at` is forged: the row it executes and the fetch index its ROM ports come from.
pub(crate) type Forge<'a> = &'a dyn Fn(u16, &Rom) -> (RomRow, usize);

/// A hook on every executed cycle (index, the fetched row, the cycle, the machine after it), which
/// may rewrite the cycle and the machine state: later cycles step honestly from that state.
pub(crate) type Hook<'a> = &'a mut dyn FnMut(usize, &RomRow, &mut Cycle, &mut Machine);

/// A run of 2^N cycles of a table whose cycle `at` (if any) executes the forged row of `forge` at its
/// committed pc, its ROM ports read from the forged fetch index, and whose cycles then pass the hook;
/// every other cycle is honest.
pub(crate) struct CRun {
    pub(crate) rom: Rom,
    pub(crate) init: Init,
    pub(crate) trace: Trace,
    circuit: Circuit,
    map: ColumnMap,
    mcircuit: Circuit,
    mmap: ColumnMap,
}

impl CRun {
    /// The RV64IMAC table (A mode 0) of `words`.
    fn new(words: &[u32], forged: Option<(usize, Forge)>) -> CRun {
        CRun::with(Rom::rv64imc(words).expect("an image of at most 2^14 words"), forged, &mut |_, _, _, _| {})
    }

    pub(crate) fn with(rom: Rom, forged: Option<(usize, Forge)>, hook: Hook) -> CRun {
        let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let mut m = Machine::new(&init, LOG_RAM_WORDS).unwrap();
        let mut cycles = Vec::with_capacity(1 << N);
        let mut public_output = None;
        for u in 0..1usize << N {
            let mut c = match forged {
                Some((at, forge)) if at == u => {
                    let (row, fetch) = forge(m.pc, &rom);
                    let mut rows = rom.rows().to_vec();
                    rows[m.pc as usize] = row;
                    let mut c = m.step_rv64imac(&rows).expect("the forged row's cycle is satisfiable");
                    c.fetch = fetch as u16;
                    c
                }
                _ => m.step_rv64imac(rom.rows()).unwrap_or_else(|e| panic!("cycle {u}: {}", e.reference_message())),
            };
            let row = rom.row(c.fetch as usize);
            hook(u, row, &mut c, &mut m);
            if public_output.is_none() && (c.halt() || (c.active() && row.has(flag::EBREAK))) {
                public_output = Some(c.rv1);
            }
            cycles.push(c);
        }
        assert!(m.halt, "the run halts");
        let config = Config { log_ram_words: LOG_RAM_WORDS, ..Config::default() };
        let trace = Trace { cycles, config, public_output: public_output.unwrap_or(0), machine: m };
        let circuit = Circuit::ram20();
        let map = ColumnMap::new(&circuit);
        assert_eq!(rom.m_ops(), 0);
        let mcircuit = Circuit::m_table_for(N, 0);
        let mmap = ColumnMap::new(&mcircuit);
        CRun { rom, init, trace, circuit, map, mcircuit, mmap }
    }

    /// The cycle at which the honest run of `words` first reaches `pc`.
    fn cycle_at(words: &[u32], pc: u16) -> usize {
        let r = CRun::new(words, None);
        r.trace.cycles.iter().position(|c| c.pc == pc && !c.halt()).unwrap_or_else(|| panic!("pc {pc:#x} not reached"))
    }

    /// (row, cycle) violations of the R1CS (F2 and F128 rows: the relations Spartan proves) by the
    /// witness.
    pub(crate) fn r1cs_violations(&self) -> usize {
        let planes = witness::generate(&self.circuit, 1 << N, &TraceInputs::new(&self.circuit, &self.trace, &self.rom));
        let mut bad = witness::check_f2(&self.circuit, &planes);
        for w in 0..planes.words {
            for row in &self.circuit.f128 {
                let ev = |entries: &Vec<(usize, u128)>| {
                    let mut out = [K::from_raw(0); 64];
                    for &(y, k) in entries {
                        let mut bits = planes.word(y, w);
                        while bits != 0 {
                            out[bits.trailing_zeros() as usize] += K::from_raw(k);
                            bits &= bits - 1;
                        }
                    }
                    out
                };
                let (a, b, cc) = (ev(&row[0]), ev(&row[1]), ev(&row[2]));
                bad += (0..64).filter(|&i| a[i] * b[i] != cc[i]).count();
            }
        }
        bad
    }

    /// The honest prover on the run's witness and the verifier on its proof.
    pub(crate) fn verdict(&self) -> Result<()> {
        self.verdict_against(&self.rom)
    }

    /// The honest prover on the run's witness (its ROM lanes from the run's own table) and the
    /// verifier, both with `public_rom` as the statement's table: a run of one table claimed for
    /// another (review M1 m-1, m-2).
    pub(crate) fn verdict_against(&self, public_rom: &Rom) -> Result<()> {
        assert_eq!(public_rom.m_ops(), 0);
        let planes = witness::generate(&self.circuit, 1 << N, &TraceInputs::new(&self.circuit, &self.trace, &self.rom));
        let mt = MTable::honest_excluding(&self.trace, &self.rom, NO_TABLE, None);
        let mplanes = mt.planes(&self.mcircuit);
        let private = twist::ram::private_window(&self.init);
        let lay = GLayout::with_pairs(N, NO_TABLE, NO_TABLE);
        let columns = crate::exec::TraceColumns::new(&self.trace.cycles);
        let words = mosaic::pack_with_pairs(&lay, &self.circuit, &planes, &columns, &self.mcircuit, &mplanes, None, &private);
        let pm = twist::ram::public_memory(&self.init);
        let public = Public {
            circuit: &self.circuit,
            map: &self.map,
            mcircuit: &self.mcircuit,
            mmap: &self.mmap,
            rom: public_rom,
            n: N,
            l: NO_TABLE,
            lp: NO_TABLE,
            bitz: crate::bitz::Profile::SHIPPED,
            public_output: self.trace.public_output,
            public_memory: &pm,
        };
        let wit = Witness { stages: StageWitness { planes: &planes, trace: &columns, mplanes: &mplanes, tau: &mt.tau, pair: None, private: &private }, words: &words };
        let mut p = jt::prover(b"c-adversarial");
        let claimed = frontend::prove(&mut p, &public, &wit)?;
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"c-adversarial", &narg);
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

/// The checks the forgeries pin (`Error::Reject` messages).
pub(crate) const SPARTAN: &str = "spartan cycle-phase final check";
pub(crate) const SHOUT: &str = "shout final check";

/// The forged run is rejected by the check `want`; `r1cs` says whether its witness violates an R1CS
/// row (a relation Spartan proves is false) or not (every row holds and another owner sees it).
pub(crate) fn rejected(r: &CRun, case: &str, want: &'static str, r1cs: bool) {
    rejected_against(r, &r.rom, case, want, r1cs)
}

/// [`rejected`] with `public_rom` as the statement's table ([`CRun::verdict_against`]).
pub(crate) fn rejected_against(r: &CRun, public_rom: &Rom, case: &str, want: &'static str, r1cs: bool) {
    let v = r.r1cs_violations();
    eprintln!("{case}: R1CS violations {v}");
    assert_eq!(v > 0, r1cs, "{case}: R1CS violations {v}");
    match r.verdict_against(public_rom) {
        Ok(()) => panic!("{case}: the forged witness was accepted"),
        Err(e) => {
            eprintln!("{case}: rejected ({e:?})");
            assert_eq!(e, Error::Reject(want), "{case}: rejected by another check");
        }
    }
}

/// The row at `pc` with successor `pc4`.
fn with_pc4(pc: u16, rom: &Rom, pc4: u32) -> (RomRow, usize) {
    (RomRow { pc4, ..*rom.row(pc as usize) }, pc as usize)
}

#[test]
fn parcels_expand_as_named() {
    assert_eq!(rvc::expand_rvc(c::LI_A0_5), Some(enc::addi(10, 0, 5)));
    assert_eq!(rvc::expand_rvc(c::LI_A0_3), Some(enc::addi(10, 0, 3)));
    assert_eq!(rvc::expand_rvc(c::ADDI_A0_1), Some(enc::addi(10, 10, 1)));
    assert_eq!(rvc::expand_rvc(c::NOP), Some(enc::NOP));
    assert_eq!(rvc::expand_rvc(c::EBREAK), Some(enc::EBREAK));
    assert_eq!(rvc::expand_rvc(c::J_6), Some(enc::jword(6, 0)));
    let rom = Rom::rv64imc(&program()).unwrap();
    // The rows the forgeries start from: compressed at 4 (pc4 6), 32-bit at 0 (pc4 4) and 10 (JALR,
    // pc4 14), and the zero odd rows.
    assert_eq!((rom.row(4).pc4, rom.row(0).pc4, rom.row(10).pc4), (6, 4, 14));
    assert!(rom.row(10).has(flag::JALR) && *rom.row(9) == RomRow::default());
}

/// Transfers to 2 mod 4 (JALR, JAL, a branch; 32-bit and compressed instructions there) prove and
/// verify, and the outputs are the RV64IMC ones.
#[test]
fn transfers_to_2_mod_4_are_accepted() {
    for (name, words, out, pcs) in [("jalr", program(), 7u64, &[10u16, 26][..]), ("jal and branch", program_jal_branch(), 4, &[6, 14][..])] {
        let r = CRun::new(&words, None);
        assert_eq!(r.trace.public_output, out, "{name}");
        for &pc in pcs {
            assert!(r.trace.cycles.iter().any(|c| c.pc == pc && c.normal()), "{name}: pc {pc} executes");
        }
        assert_eq!(r.r1cs_violations(), 0, "{name}");
        assert_eq!(r.verdict(), Ok(()), "{name}");
    }
}

/// next.pc = pc + 4 on a compressed row and pc + 2 on a 32-bit row.
#[test]
fn a_successor_of_the_other_length_is_rejected() {
    let words = program();
    let at = CRun::cycle_at(&words, 4);
    rejected(&CRun::new(&words, Some((at, &|pc, rom| with_pc4(pc, rom, pc as u32 + 4)))), "compressed row, successor pc + 4", SPARTAN, true);
    let at = CRun::cycle_at(&words, 0);
    rejected(&CRun::new(&words, Some((at, &|pc, rom| with_pc4(pc, rom, pc as u32 + 2)))), "32-bit row, successor pc + 2", SPARTAN, true);
    let at = CRun::cycle_at(&words, 10);
    rejected(&CRun::new(&words, Some((at, &|pc, rom| with_pc4(pc, rom, pc as u32 + 2)))), "32-bit row at 2 mod 4, successor pc + 2", SPARTAN, true);
}

/// A row of the other length through another table (review M1 m-1): the witness is the honest run of
/// a sibling image, so every R1CS row holds, and the statement names the claimed image, whose row at
/// 4 has the other length. A has C.LI a0, 5 at 4 (pc4 6), C.ADDI a0, 1 at 6 and C.EBREAK at 8
/// (output 6); B has the 32-bit `addi a0, x0, 5` at 4 (pc4 8) and C.EBREAK at 8 (output 5). Only the
/// table (P3) and Shout's binding of the row at pc[0:16] can reject either claim.
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn a_row_of_the_other_length_from_another_table_is_rejected() {
    let head = w32(enc::addi(5, 0, 27));
    let li = w32(enc::addi(10, 0, 5));
    let a = image(&[head[0], head[1], c::LI_A0_5, c::ADDI_A0_1, c::EBREAK]);
    let b = image(&[head[0], head[1], li[0], li[1], c::EBREAK]);
    let (ra, rb) = (Rom::rv64imc(&a).unwrap(), Rom::rv64imc(&b).unwrap());
    assert_eq!(RomRow { pc4: 6, ..*rb.row(4) }, *ra.row(4), "the rows at 4 differ only in pc4");
    assert_eq!((ra.row(0), ra.row(8)), (rb.row(0), rb.row(8)));
    for (case, run_of, claimed, out) in [
        ("B's run (32-bit row at 4, successor 8) claimed for A's compressed row", &b, &ra, 5u64),
        ("A's run (compressed row at 4, successor 6) claimed for B's 32-bit row", &a, &rb, 6),
    ] {
        let r = CRun::new(run_of, None);
        assert_eq!(r.trace.public_output, out, "{case}");
        rejected_against(&r, claimed, case, SHOUT, false);
    }
}

/// The ROM ports of the neighbouring halfword's row at the committed pc: every row of the circuit
/// holds (the cycle executes that row), and Shout sees a row other than the one at pc.
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn the_neighbouring_halfwords_row_is_rejected() {
    let words = program();
    for (pc, other) in [(4u16, 6usize), (6, 4), (8, 10)] {
        let at = CRun::cycle_at(&words, pc);
        let forge = move |_pc: u16, rom: &Rom| (*rom.row(other), other);
        rejected(&CRun::new(&words, Some((at, &forge))), &format!("pc {pc} with the row of {other}"), SHOUT, false);
    }
}

/// A transfer to an odd PC (a successor with bit 0 set), whose zero row is not live.
#[test]
fn an_odd_pc_is_rejected() {
    let words = program();
    for pc in [4u16, 6, 0] {
        let at = CRun::cycle_at(&words, pc);
        let forge = |pc: u16, rom: &Rom| with_pc4(pc, rom, rom.row(pc as usize).pc4 + 1);
        rejected(&CRun::new(&words, Some((at, &forge))), &format!("pc {pc}: successor + 1"), SPARTAN, true);
    }
}

/// JALR keeps bit 0 of its target (27 instead of 26).
#[test]
fn a_jalr_target_with_bit_0_is_rejected() {
    let words = program();
    let at = CRun::cycle_at(&words, 10);
    // The forged row jumps to the absolute target 27 (a JAL-like row with the honest link).
    let forge = |pc: u16, rom: &Rom| {
        let r = *rom.row(pc as usize);
        (RomRow { flags: r.flags & !(flag::JALR | flag::USE_IMM), target: 27, ..r }, pc as usize)
    };
    let r = CRun::new(&words, Some((at, &forge)));
    assert_eq!(r.trace.cycles[at].next_pc, 27);
    assert_eq!(r.trace.cycles[at + 1].pc, 27);
    rejected(&r, "JALR target 27", SPARTAN, true);
}

/// A successor past the image end (unsatisfiable) taken as its low 16 bits, so that only the 2^16
/// bound tells the forged next.pc from rom.pc4: a 32-bit instruction at 0xFFFC (0x10000, taken as 0),
/// a compressed one at 0xFFFE (0x10000, taken as 0) and a 32-bit one at 0xFFFE (0x10002, taken as 2).
#[test]
fn a_successor_past_the_image_end_is_rejected() {
    let addi7 = enc::addi(7, 0, 3);
    // (case, image, the instruction's pc, the cycle that executes it, the wrapped successor)
    let cases = [
        ("32-bit at 0xFFFC", program_image_end(0xfffc, addi7), 0xfffcu32, 3usize, 0u32),
        ("compressed at 0xFFFE", program_image_end(0xfffe, (c::NOP as u32) << 16 | c::NOP as u32), 0xfffe, 3, 0),
        ("32-bit at 0xFFFE", program_image_end_at_2((addi7 & 0xffff) << 16 | c::NOP as u32), 0xfffe, 2, 2),
    ];
    for (name, words, end, at, wrap) in cases {
        let rom = Rom::rv64imc(&words).unwrap();
        let pc4 = rom.row(end as usize).pc4;
        assert!(pc4 >= 1 << 16 && pc4 & 0xffff == wrap, "{name}: the successor {pc4:#x} leaves the image");
        // The honest run is unsatisfiable at that cycle.
        let honest = crate::exec::run_with(&rom, 1 << N, &Init::eei(&[0; 128], &[0; 128], &[]).unwrap(), Config::default());
        assert!(matches!(honest, Err(crate::exec::ExecError::Unsatisfiable { cycle, reason: crate::exec::Unsat::TransferOutsideImage }) if cycle == at), "{name}");
        let r = CRun::new(&words, Some((at, &|pc, rom| with_pc4(pc, rom, wrap))));
        assert_eq!((r.trace.cycles[at].pc as u32, r.trace.cycles[at].next_pc as u32), (end, wrap));
        assert_eq!(r.trace.public_output, 5);
        rejected(&r, name, SPARTAN, true);
    }
}
