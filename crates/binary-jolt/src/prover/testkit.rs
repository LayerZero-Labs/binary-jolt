//! 0 (the synthetic part), J4x (the honest part: [`honest`], kind-1 programs and witnesses).
//!
//! The kind-1 test kit (docs/j4-implementation-plan.md §2.15, §4.1). Until J4x's executor lands, a lane tests its
//! reduction on synthetic inputs (random tables, traces and claims built in the test, as the RV64IMAC protocol's `tests/twist.rs`
//! does) through [`prove_verify`], and forges by editing those inputs or the proof ([`flip`]); the forgery tests that
//! need a whole honest kind-1 witness land at I1 (plan §4.2).

use crate::jolt_eei::layout::MemConfig;
use crate::protocol::{jt, Result, TestRng};
use crate::prover::advice::{AdvicePublic, AdviceWitness};
use crate::prover::circuit::{CircuitsJ, ClaimManifest};
use crate::prover::params::{Backend, ProgramKey, ProgramMode, ProofParams};
use crate::prover::program_slot::{ProgramPublic, ProgramWitness};
use crate::prover::ram::final_ram::OutputBlock;
use crate::prover::ram::m0::InputTerm;
use crate::prover::ram::masks::{Mask, Masks};
use crate::prover::ram::window::Window;
use crate::prover::ram::{RamPublic, RamWitness};
use crate::prover::slots::{SlotLayout, SlotWitness};
use crate::prover::table::TableJ;
use crate::prover::trace::{CpuWitness, TraceJ};
use crate::prover::types::{MWitness, PublicJ, WitnessJ};
use crate::witness::Planes;

/// Read a corpus entry. Older exported entries keep the fixture files beside the ELF.
pub fn load_guest(
    dir: &std::path::Path,
    fixture: Option<&std::path::Path>,
) -> crate::pcs::Result<(Vec<u8>, MemConfig, crate::jolt_eei::Fixture)> {
    let elf = std::fs::read(dir.join("program.elf"))?;
    let json = std::fs::read(dir.join("program.json"))?;
    let image = crate::jolt_eei::image::Image::parse(&elf)?;
    let config = MemConfig::from_program_json(&json, image.program_size())?;
    let nested = dir.join("fixture");
    let fixture_dir = fixture.unwrap_or_else(|| if nested.is_dir() { &nested } else { dir });
    Ok((elf, config, crate::jolt_eei::Fixture::read(fixture_dir)?))
}

/// Assemble a full-program guest with the standard instruction templates.
pub fn guest_parts<B: crate::pcs::Pcs>(
    dir: &std::path::Path, fixture: Option<&std::path::Path>,
) -> crate::pcs::Result<Parts> {
    use super::templates::{atomic::Atomics, system::System, traps::Traps, TemplateProvider};
    let (elf, config, input) = load_guest(dir, fixture)?;
    let mut providers = honest::gen::providers();
    providers.extend([&System as &dyn TemplateProvider, &Traps, &Atomics]);
    let opts = super::assemble::PartsOptions { j2_digest: false };
    Ok(super::assemble::parts_from_elf_with::<B>(&elf, config, &input, &providers, opts)?.0)
}

#[cfg(test)]
pub(super) fn read_guest(dir: &std::path::Path, fixture: Option<&std::path::Path>) -> (Vec<u8>, MemConfig, crate::jolt_eei::Fixture) {
    load_guest(dir, fixture).expect("read guest fixture")
}

#[cfg(test)]
pub(super) fn corpus_guest(name: &str) -> (Vec<u8>, MemConfig, crate::jolt_eei::Fixture) {
    use std::path::PathBuf;

    let corpus = std::env::var_os("BINARY_JOLT_EXTERNAL_GUESTS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests"),
        PathBuf::from,
    );
    read_guest(&corpus.join(name), None)
}

/// Owned parts of a kind-1 public input and witness for stage tests: every lane's part, with placeholder values
/// where a test does not need the real one. Until J4k's circuits and J4x's executor land, [`Parts::from_rv64imac`] takes
/// the circuits and the CPU and M witnesses from the RV64IMAC protocol's honest fixture (`crate::testkit`): the M block's and the
/// Routers' inputs have the same shape there. A lane replaces the parts it owns as it implements them.
pub struct Parts {
    pub circuits: CircuitsJ,
    pub key: ProgramKey,
    pub params: ProofParams,
    pub statement: crate::statement_jolt::JoltStatement,
    pub table: TableJ,
    pub ram: RamPublic,
    pub advice: AdvicePublic,
    pub program: ProgramPublic,
    pub slots: SlotLayout,
    pub cpu: CpuWitness,
    pub mplanes: Planes,
    pub tau: Vec<u32>,
    /// The pair table's τ′ and planes (design C).
    pub pair: Option<(Vec<u32>, Planes)>,
    pub ram_w: RamWitness,
    pub advice_w: AdviceWitness,
    pub program_w: ProgramWitness,
    pub slots_w: SlotWitness,
}

impl Parts {
    /// The parts of an RV64IMAC fixture: its circuits, CPU planes and M (and pair) tables, n, ℓ, ℓ′ and the operation set
    /// P of its image; placeholders elsewhere (L = 20, an empty table and window, no advice, the trace slot alone).
    pub fn from_rv64imac(f: crate::testkit::Fixture) -> Parts {
        let crate::testkit::Fixture { n, rom, circuit, planes, map, l, mcircuit, mmap, mt, mplanes, lp, pt, pplanes, .. } = f;
        let g = crate::columns::GLayout::with_pairs(n, l, lp);
        let log_carriers = g.log_carriers() as u32;
        let ram_start = crate::prover::RAM_START;
        let config = MemConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 0,
            stack_size: 0,
            heap_size: 0,
            program_size: 0,
        };
        let window = Window {
            io_start: ram_start - 16,
            l: 20,
            k_in: 0,
            k_out: 0,
            k_pan: 0,
            k_term: 1,
            k_ioend: 2,
            k_ram: 2,
            k_t0: 2,
            k_t1: 3,
            k_c0: 3,
            k_c1: 19,
            k_h: 19,
        };
        Parts {
            circuits: CircuitsJ { cpu: circuit, map, m: mcircuit, mmap, manifest: [0; 32], claims: ClaimManifest::default() },
            key: ProgramKey {
                mode: ProgramMode::Committed,
                image_digest: None,
                program_commitment: Some(Vec::new()),
                text_start: ram_start,
                text_end: ram_start + 4,
                entry: ram_start,
                config,
                n_max: n as u8,
                w_f: crate::prover::W_F_MIN,
                j_g: 0,
                r_pool: 0,
                n_p: 0,
                ops: rom.m_ops(),
            },
            params: ProofParams { n, l_ram: 20, l, lp, bitz: crate::bitz::Profile::SHIPPED, a_mode: 1, backend: Backend::Akita },
            statement: crate::statement_jolt::JoltStatement { inputs: Vec::new(), outputs: Vec::new(), panic: false, trusted_advice: None, d_u: None },
            table: TableJ::default(),
            ram: RamPublic {
                window,
                masks: Masks { ld: Mask::default(), st: Mask::default() },
                output: OutputBlock { v: 1, c: 0, k_out: 0, expected: vec![0, 1] },
                input: InputTerm { k_in: 0, words: Vec::new() },
            },
            advice: AdvicePublic { d_u: None, untrusted: None, trusted: None },
            program: ProgramPublic::none(),
            slots: SlotLayout { pcs: crate::pcs::Layout::trace(log_carriers), g, n_p: None, n_t: None },
            cpu: CpuWitness::new(planes, TraceJ::empty(n)),
            mplanes,
            tau: mt.tau,
            pair: (lp != crate::mtable::NO_TABLE).then_some((pt.tau, pplanes)),
            ram_w: RamWitness::default(),
            advice_w: AdviceWitness::default(),
            program_w: ProgramWitness::none(),
            slots_w: SlotWitness { words: Vec::new(), program: None, trusted: None },
        }
    }

    pub fn public(&self) -> PublicJ<'_> {
        PublicJ {
            circuits: &self.circuits,
            key: &self.key,
            params: &self.params,
            statement: &self.statement,
            // The verifier's own code table in full-program mode (J9.3 mode 0: it rebuilds the table from the public
            // program); none in committed mode, where the program slot replaces it.
            table: (self.key.mode == ProgramMode::Full).then_some(&self.table),
            ram: &self.ram,
            advice: &self.advice,
            program: &self.program,
            slots: &self.slots,
        }
    }

    /// G, the trace slot's packed bits, moved out for `e2e::prove_owned`, which frees it at the opening (M3); the
    /// witness's `slots.words` is then empty, and Mosaic refuses to read it.
    pub fn take_g(&mut self) -> Vec<u128> {
        std::mem::take(&mut self.slots_w.words)
    }

    pub fn witness(&self) -> WitnessJ<'_> {
        WitnessJ {
            cpu: &self.cpu,
            table: &self.table,
            m: MWitness {
                mplanes: &self.mplanes,
                tau: &self.tau,
                pair: self.pair.as_ref().map(|(tau, planes)| super::types::PairWitness { tau, planes }),
            },
            ram: &self.ram_w,
            advice: &self.advice_w,
            program: &self.program_w,
            slots: &self.slots_w,
        }
    }
}

/// A code table from given rows (zero rows up to 2^w_f; P = the OR of `mop`; digest zero) for stage tests until J4b1's
/// `TableJ::build` lands.
#[cfg(test)]
pub fn table_from_rows(w_f: u32, rows: Vec<crate::prover::table::wvec::RowJ>, j_g: u64, r_pool: u64) -> TableJ {
    TableJ::from_rows(w_f, rows, j_g, r_pool)
}

/// The statement of the kit's transcripts (Jolt session tag, `jt::JOLT_SESSION`).
pub const STATEMENT: &[u8] = b"magnetar/jolt/testkit";

/// Runs `prove` on a fresh Jolt prover transcript, then `verify` on a verifier transcript over the prover's NARG,
/// requiring exact EOF after `verify`. Returns both results and the NARG.
pub fn prove_verify<A, B>(
    prove: impl FnOnce(&mut jt::P<jt::ProverState>) -> Result<A>,
    verify: impl FnOnce(&mut jt::V<jt::VerifierState<'_>>) -> Result<B>,
) -> (Result<A>, Result<B>, Vec<u8>) {
    let mut p = jt::jolt_prover(STATEMENT);
    let proved = prove(&mut p);
    let narg = p.narg().to_vec();
    let verified = verify_narg(&narg, verify);
    (proved, verified, narg)
}

/// Verifies a NARG (for example a forged one) with `verify`, requiring exact EOF.
pub fn verify_narg<B>(narg: &[u8], verify: impl FnOnce(&mut jt::V<jt::VerifierState<'_>>) -> Result<B>) -> Result<B> {
    let mut v = jt::jolt_verifier(STATEMENT, narg);
    let out = verify(&mut v)?;
    v.finish()?;
    Ok(out)
}

/// The NARG with bit `bit` of byte `at` flipped.
pub fn flip(narg: &[u8], at: usize, bit: u8) -> Vec<u8> {
    let mut v = narg.to_vec();
    v[at] ^= 1 << (bit & 7);
    v
}

/// A deterministic generator for synthetic inputs.
pub fn rng(seed: u64) -> TestRng {
    TestRng(seed)
}

/// J4x's honest part: kind-1 programs for the executor and its differential against J2, until J4b1's table builder
/// lands. A program is a list of 32-bit words at `RAM_START` (the text), as J2's `Rom::jolt` takes it.
pub mod honest {
    use crate::jolt_eei::layout::{Layout, MemConfig};
    use crate::jolt_eei::machine::Device;
    use crate::rom::{self, flag, mode, RomRow};
    use crate::router::kind1::FetchTable;
    use crate::prover::exec::{IntervalRegions, WindowRam, CODE_BASE};
    use crate::prover::table::wvec::{kflag, kmode, RowJ};
    use crate::prover::templates::{self as tpl, Imm, Provided, Site, TemplateProvider};
    use crate::prover::RAM_START;

    /// A code table of 2^w_f rows (J9.1): the row at pc_F[1..w_f+1].
    #[derive(Clone, Debug)]
    pub struct TableFx {
        pub w_f: u32,
        pub rows: Vec<RowJ>,
        /// J_G and R_pool (J9.2).
        pub j_g: u64,
        pub r_pool: u64,
    }

    impl TableFx {
        pub fn w_pc(&self) -> u32 {
            self.w_f + 1
        }
    }

    impl FetchTable for TableFx {
        fn row_at(&self, pc_f: u64) -> &RowJ {
            &self.rows[((pc_f >> 1) & ((1u64 << self.w_f) - 1)) as usize]
        }
    }

    /// The RV64IMAC protocol's flags in kind 1's bit positions (J9.1's W order; the word table's `tmis` has no kind-1 bit).
    fn kind1_flags(v: u32) -> u32 {
        const MAP: [(u32, u32); 16] = [
            (flag::LIVE, kflag::LIVE),
            (flag::STRAP, kflag::STRAP),
            (flag::EBREAK, kflag::EBREAK),
            (flag::LAST, kflag::LAST),
            (flag::USE_IMM, kflag::USE_IMM),
            (flag::SUB, kflag::SUB),
            (flag::SGN, kflag::SGN),
            (flag::JUMP, kflag::JUMP),
            (flag::JALR, kflag::JALR),
            (flag::BR_EQ, kflag::BR_EQ),
            (flag::BR_LT, kflag::BR_LT),
            (flag::BR_INV, kflag::BR_INV),
            (flag::MEM, kflag::MEM),
            (flag::STORE, kflag::STORE),
            (flag::M1, kflag::M1),
            (flag::M2, kflag::M2),
        ];
        MAP.iter().filter(|(a, _)| v & a != 0).fold(if v & flag::M3 != 0 { kflag::M3 } else { 0 }, |acc, (_, b)| acc | b)
    }

    /// The fetch coordinate of an RV64IMAC target computed at `at` = pc_F, or the marker when outside the window.
    fn coordinate(v: u64, w_pc: u32) -> u32 {
        if v >> w_pc == 0 { v as u32 } else { 1 << w_pc }
    }

    /// A guest row (J9.2) from the RV64IMAC protocol's row of the parcel compiled at pc_F (`rom::jolt_row`): flags in kind 1's
    /// positions, `ld` on loads, c_ram on memory immediates, AUIPC as mode IMM with pc_A + imm, targets and pc4 as
    /// fetch coordinates, `halt_ok` unless a JALR with rd = rs1 ≠ x0. A `strap` row (an instruction outside the
    /// test kit's RV64IMC rows) is a zero row (not live).
    fn guest_row(r: &RomRow, auipc: bool, c_ram: u64, w_pc: u32) -> RowJ {
        if r.flags & flag::STRAP != 0 || r.flags & flag::LIVE == 0 {
            return RowJ::default();
        }
        let mut row = RowJ {
            flags: kind1_flags(r.flags),
            scause: 0,
            ra1: r.ra1,
            ra2: r.ra2,
            wd: r.wd,
            mode: r.mode,
            imm: r.imm,
            pc4: coordinate(r.pc4 as u64, w_pc),
            target: coordinate(r.target, w_pc),
            mop: r.mop,
            q_kind: r.q_kind,
            q_ld: r.q_ld,
            q_st: r.q_st,
        };
        if r.flags & flag::MEM != 0 {
            row.imm = row.imm.wrapping_add(c_ram);
            if r.flags & flag::STORE == 0 {
                row.flags |= kflag::LD;
            }
        }
        if auipc {
            // AUIPC (J9.1, as J4b1's compile::guest): mode IMM when rd != x0, imm = pc_A + sext(imm20 << 12), target 0.
            row.mode = if r.mode == 1 << mode::TARGET { 1 << kmode::IMM } else { 0 };
            row.imm = CODE_BASE.wrapping_add(r.target);
            row.target = 0;
        }
        let jalr_self = r.flags & flag::JALR != 0 && r.wd != 0 && r.wd == r.ra1;
        if !jalr_self {
            row.flags |= kflag::HALT_OK;
        }
        row
    }

    /// A template row instantiated at the site (J9.2): operands substituted, c_ram on memory immediates, a SINK
    /// branch's target at the marker.
    fn template_row(t: &tpl::TemplateRow, word: u32, pc_a: u64, len: u64, c_ram: u64, w_pc: u32) -> RowJ {
        let reg = |r: tpl::Reg| match r {
            tpl::Reg::Cell(c) => c,
            tpl::Reg::Rd | tpl::Reg::Rs3 => ((word >> 7) & 31) as u8,
            tpl::Reg::Rs1 => ((word >> 15) & 31) as u8,
            tpl::Reg::Rs2 => ((word >> 20) & 31) as u8,
        };
        let mut row = t.row;
        row.ra1 = reg(t.ra1);
        row.ra2 = reg(t.ra2);
        row.wd = reg(t.wd);
        row.imm = match t.imm {
            Imm::Const(k) => k,
            Imm::PcA => pc_a,
            Imm::PcANext => pc_a + len,
            Imm::Operand => panic!("the kit's templates take no decoded immediate"),
        };
        if row.flags & kflag::MEM != 0 {
            row.imm = row.imm.wrapping_add(c_ram);
        }
        let static_control = (row.flags & kflag::JUMP != 0 && row.flags & kflag::JALR == 0) || row.flags & (kflag::BR_EQ | kflag::BR_LT) != 0;
        row.target = if t.sink {
            1 << w_pc
        } else if static_control {
            // A static target sits on the guest slot's row (PC = pc_A): coord(pc_A + offset), the offset in `imm` as
            // The RV64IMAC protocol's rows carry it (EBREAK: JAL x0, 0, a self-jump; J8.5, J9.2), as J4b1's `instantiate`.
            coordinate((pc_a - RAM_START).wrapping_add(row.imm), w_pc)
        } else {
            0
        };
        row
    }

    /// J9.2's code table of a text, as the test kit builds it until J4b1's `TableJ::build` (J4h's corpus runner uses it
    /// on ELFs): `parcels` are the halfwords of [`RAM_START`, text_end) (zero outside the text), `starts` the linear
    /// sweep's instruction starts (halfword indices, ascending). With `providers` for the instructions the RV64IMAC protocol's rows do
    /// not cover (J4d's inlines and 0x5B rows, J4g's traps, CSRs and atomics):
    /// - every guest slot is compiled from the parcel there (`rom::jolt_row`), so a slot inside a 32-bit instruction
    ///   holds that parcel's row, except an inline word there (a phantom, N9: zero row);
    /// - a provider's template is instantiated at every slot holding its instruction (2- or 4-byte site; a slot inside
    ///   another instruction included, as J4b1's builder): entry at the slot, the other rows in the pool in slot
    ///   order; a non-live answer is a zero row.
    ///
    /// Errors: two providers claiming a site, a template needing the decoded immediate (`Imm::Operand`), or w_f above
    /// `W_F_MAX` (Π2).
    pub fn compile(parcels: &[u16], starts: &[u64], c_ram: u64, providers: &[&dyn TemplateProvider]) -> Result<TableFx, String> {
        let j_g = parcels.len() as u64;
        let parcel = |j: u64| parcels.get(j as usize).copied().unwrap_or(0);
        let word_at = |j: u64| parcel(j) as u32 | (parcel(j + 1) as u32) << 16;
        let len_at = |j: u64| if parcel(j) & 3 == 3 { 4u64 } else { 2 };
        let is_start = |j: u64| starts.binary_search(&j).is_ok();
        // Templates first (the pool size fixes w_f), in slot order: every slot holding a template instruction, an
        // instruction start or not (J9.2: a slot inside an instruction is compiled from the parcel there), except a
        // phantom inline word (N9) and a 32-bit parcel straddling text_end, which are zero rows below.
        let mut sites: Vec<(u64, tpl::Template)> = Vec::new();
        let mut nonlive: Vec<u64> = Vec::new();
        for j in 0..j_g {
            let len = len_at(j);
            let phantom = len == 4 && matches!(parcel(j) as u32 & 0x7f, 0x0b | 0x2b) && !is_start(j);
            if (len == 4 && j + 1 >= j_g) || phantom || parcel(j) == 0 {
                continue;
            }
            // A compressed site's word is the parcel expanded (an illegal parcel: no provider's).
            let w = if len == 4 { word_at(j) } else { rom::rvc::expand_rvc(parcel(j)).unwrap_or(0) };
            let site = Site { pc_a: RAM_START + 2 * j, len: len as u8, word: w };
            let answers: Vec<Provided> = providers.iter().map(|p| p.provide(&site)).filter(|a| *a != Provided::NotMine).collect();
            match answers.as_slice() {
                [] => {}
                [Provided::Template(t)] => {
                    if t.rows.iter().any(|r| matches!(r.imm, Imm::Operand)) {
                        return Err(format!("the template at {:#x} ({w:#010x}) takes a decoded immediate", site.pc_a));
                    }
                    sites.push((j, t.clone()))
                }
                [Provided::NonLive(_)] => nonlive.push(j),
                _ => return Err(format!("more than one provider claims {w:#010x} at {:#x}", site.pc_a)),
            }
        }
        let r_pool: u64 = sites.iter().map(|(_, t)| t.rows.len() as u64 - 1).sum();
        let w_f = crate::prover::W_F_MIN.max(64 - (j_g + r_pool).max(2).saturating_sub(1).leading_zeros());
        if w_f > crate::prover::W_F_MAX {
            return Err(format!("w_f = {w_f} > {} (J_G = {j_g}, R_pool = {r_pool})", crate::prover::W_F_MAX));
        }
        let w_pc = w_f + 1;
        let mut rows = vec![RowJ::default(); 1 << w_f];
        for j in 0..j_g {
            let r = rom::jolt_row(parcel(j), parcel(j + 1), (2 * j) as u32);
            let auipc = parcel(j) & 0x7f == 0x17;
            rows[j as usize] = guest_row(&r, auipc, c_ram, w_pc);
            let phantom = parcel(j) & 3 == 3 && matches!(parcel(j) as u32 & 0x7f, 0x0b | 0x2b) && !is_start(j);
            // A 32-bit parcel at the last slot straddles text_end (J9.2: not live).
            let straddles = parcel(j) & 3 == 3 && j + 1 >= j_g;
            if phantom || straddles {
                rows[j as usize] = RowJ::default();
            }
        }
        for &j in &nonlive {
            rows[j as usize] = RowJ::default();
        }
        let mut next_pool = j_g;
        for (j, t) in &sites {
            let len = len_at(*j);
            let word = if len == 4 { word_at(*j) } else { rom::rvc::expand_rvc(parcel(*j)).unwrap_or(0) };
            let pc_a = RAM_START + 2 * j;
            let m = t.rows.len();
            for (i, tr) in t.rows.iter().enumerate() {
                let mut row = template_row(tr, word, pc_a, len, c_ram, w_pc);
                let index = if i == 0 { *j } else { next_pool + i as u64 - 1 };
                row.flags &= !(kflag::ODD | kflag::HALT_OK);
                if i > 0 {
                    row.flags |= kflag::ODD;
                }
                if m == 1 {
                    row.flags |= kflag::HALT_OK; // a single-row mode of C is a single-row instruction (P3J)
                }
                // pc_F of slot j is 2j; the successor of the last row is pc_A + len.
                row.pc4 = if i + 1 < m { (2 * (next_pool + i as u64) + 1) as u32 } else { (2 * j + len) as u32 };
                rows[index as usize] = row;
            }
            next_pool += m as u64 - 1;
        }
        Ok(TableFx { w_f, rows, j_g, r_pool })
    }

    /// A word program at `RAM_START` with its Jolt layout, kind-1 table, window and J6.3 regions.
    pub struct ProgramFx {
        /// The text as 32-bit words (J2's `Rom::jolt` input; the last one zero-padded) and as halfwords.
        pub words: Vec<u32>,
        pub parcels: Vec<u16>,
        /// The linear sweep's instruction starts (halfword indices).
        pub starts: Vec<u64>,
        pub config: MemConfig,
        pub layout: Layout,
        pub text: (u64, u64),
        pub table: TableFx,
        pub l: u32,
        pub regions: IntervalRegions,
        pub device: Device,
        /// The panic bit p of the statement the regions are for.
        pub panic: bool,
    }

    impl ProgramFx {
        /// Compiles 32-bit `words` (each an instruction start): [`ProgramFx::from_parcels`] of their halfwords.
        pub fn new(words: Vec<u32>, config: MemConfig, device: Device, panic: bool, providers: &[&dyn TemplateProvider]) -> ProgramFx {
            let parcels = words.iter().flat_map(|&w| [w as u16, (w >> 16) as u16]).collect();
            Self::from_parcels(parcels, config, device, panic, providers)
        }

        /// Compiles a halfword stream (RV64IMAC with 16- and 32-bit instructions, Jolt's customs) at `RAM_START`
        /// as J9.2 does, with `providers` for the instructions the RV64IMAC protocol's rows do not cover (J4d's inlines and 0x5B rows,
        /// J4g's when present):
        /// - the instruction starts are the linear sweep's (a parcel with low bits 11 starts a 32-bit instruction;
        ///   a zero halfword is padding, not a start);
        /// - every guest slot is compiled from the parcel there (`rom::jolt_row`), so a slot inside a 32-bit
        ///   instruction holds that parcel's row, except an inline word there (a phantom, N9: zero row);
        /// - the providers' templates are instantiated at their starts: entry at the slot, the other rows in the
        ///   pool in slot order.
        pub fn from_parcels(parcels: Vec<u16>, mut config: MemConfig, device: Device, panic: bool, providers: &[&dyn TemplateProvider]) -> ProgramFx {
            config.program_size = 2 * parcels.len() as u64;
            let layout = Layout::new(&config).expect("a valid layout");
            let text = (RAM_START, RAM_START + 2 * parcels.len() as u64);
            let io_start = layout.io_start();
            let c_ram = 0u64.wrapping_sub(io_start);
            // The sweep's instruction starts.
            let mut starts = Vec::new();
            let mut j = 0u64;
            while j < parcels.len() as u64 {
                let p = parcels[j as usize];
                if p & 3 == 3 {
                    starts.push(j);
                    j += 2;
                } else {
                    if p != 0 {
                        starts.push(j);
                    }
                    j += 1;
                }
            }
            let table = compile(&parcels, &starts, c_ram, providers).expect("the kit's table");
            // The least window holding everything up to the heap end (J6.1), at least L_MIN.
            let k_h = (layout.heap_end - io_start).div_ceil(8);
            let l = crate::prover::L_MIN.max(64 - (k_h - 1).leading_zeros());
            let regions = regions(&layout, text, l, panic);
            let words = parcels.chunks(2).map(|c| c[0] as u32 | (c.get(1).copied().unwrap_or(0) as u32) << 16).collect();
            ProgramFx { words, parcels, starts, config, layout, text, table, l, regions, device, panic }
        }

        /// The text bytes.
        pub fn bytes(&self) -> Vec<u8> {
            self.parcels.iter().flat_map(|p| p.to_le_bytes()).collect()
        }

        /// The window RAM at entry (J6.2's M0): the image, the inputs and the two advice strings.
        pub fn ram(&self) -> WindowRam {
            let io_start = self.layout.io_start();
            let mut ram = WindowRam::new(io_start, self.l);
            let mut put = |start: u64, bytes: &[u8]| {
                for (i, c) in bytes.chunks(8).enumerate() {
                    let mut w = [0u8; 8];
                    w[..c.len()].copy_from_slice(c);
                    ram.set((start - io_start) / 8 + i as u64, u64::from_le_bytes(w));
                }
            };
            put(RAM_START, &self.bytes());
            put(self.layout.input_start, &self.device.inputs);
            put(self.layout.trusted_advice_start, &self.device.trusted_advice);
            put(self.layout.untrusted_advice_start, &self.device.untrusted_advice);
            ram
        }

        /// The image bytes as J2's `Machine::new` takes them.
        pub fn image(&self) -> Vec<(u64, Vec<u8>)> {
            vec![(RAM_START, self.bytes())]
        }
    }

    /// RV64 encoders and random programs for the kind-1 tests (J4x's honest part).
    pub mod gen {
        use crate::jolt_eei::layout::MemConfig;
        use crate::protocol::TestRng;
        use crate::prover::templates::inlines::Inlines;
        use crate::prover::templates::virt::Virtual;
        use crate::prover::templates::TemplateProvider;


        pub fn r(op: u32, f3: u32, f7: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
            op | rd << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25
        }
        pub fn i(op: u32, f3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
            op | rd << 7 | f3 << 12 | rs1 << 15 | ((imm as u32) & 0xfff) << 20
        }
        pub fn s(f3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
            let m = imm as u32;
            0x23 | (m & 31) << 7 | f3 << 12 | rs1 << 15 | rs2 << 20 | ((m >> 5) & 0x7f) << 25
        }
        pub fn b(f3: u32, rs1: u32, rs2: u32, off: i32) -> u32 {
            let o = off as u32;
            0x63 | ((o >> 11) & 1) << 7 | ((o >> 1) & 0xf) << 8 | f3 << 12 | rs1 << 15 | rs2 << 20 | ((o >> 5) & 0x3f) << 25 | ((o >> 12) & 1) << 31
        }
        pub fn lui(rd: u32, imm20: u32) -> u32 {
            0x37 | rd << 7 | (imm20 & 0xfffff) << 12
        }
        pub fn auipc(rd: u32, imm20: u32) -> u32 {
            0x17 | rd << 7 | (imm20 & 0xfffff) << 12
        }
        pub fn jal(rd: u32, off: i32) -> u32 {
            let o = off as u32;
            0x6f | rd << 7 | ((o >> 12) & 0xff) << 12 | ((o >> 11) & 1) << 20 | ((o >> 1) & 0x3ff) << 21 | ((o >> 20) & 1) << 31
        }
        pub fn jalr(rd: u32, rs1: u32, imm: i32) -> u32 {
            i(0x67, 0, rd, rs1, imm)
        }
        pub const HALT: u32 = 0x0000_006f; // j .

        /// `x[rd] = v` for a 32-bit unsigned v (LUI, then clear the sign extension).
        pub fn load_u32(rd: u32, v: u32) -> Vec<u32> {
            let lo = (v & 0xfff) as i32;
            let lo = if lo >= 2048 { lo - 4096 } else { lo };
            let hi = (v.wrapping_sub(lo as u32)) >> 12;
            vec![lui(rd, hi), i(0x1b, 0, rd, rd, lo), i(0x13, 1, rd, rd, 32), i(0x13, 5, rd, rd, 32)]
        }

        pub fn config() -> MemConfig {
            MemConfig { max_input_size: 64, max_trusted_advice_size: 0, max_untrusted_advice_size: 0, max_output_size: 64, stack_size: 4096, heap_size: 32768, program_size: 0 }
        }

        pub fn providers() -> Vec<&'static dyn TemplateProvider> {
            vec![&Inlines, &Virtual]
        }

        /// The heap's first 4096-aligned byte for a program of `len` words (the scratch base).
        pub fn scratch(len: usize) -> u64 {
            let mut c = config();
            c.program_size = 4 * len as u64;
            let l = crate::jolt_eei::layout::Layout::new(&c).unwrap();
            (l.heap_start() + 4095) & !4095
        }

        /// A program: a prologue setting x6 to the scratch base, the body, an epilogue storing x7..x10, and `j .`.
        pub fn program(body: &[u32]) -> Vec<u32> {
            let len = 4 + body.len() + 5;
            let base = scratch(len) as u32;
            let mut w = load_u32(6, base);
            w.extend_from_slice(body);
            for (k, reg) in (7..=10).enumerate() {
                w.push(s(3, 6, reg, 2040 - 8 * k as i32));
            }
            w.push(HALT);
            assert_eq!(w.len(), len);
            w
        }

        /// A random RV64IM body of about `n` instructions: register inits, ALU and M operations, loads and stores in the
        /// scratch area, forward branches and jumps (JAL, and AUIPC + JALR as one unit). Control transfers skip whole units,
        /// so no jump lands between an AUIPC and its JALR, and every transfer is forward: the body ends. x6 (the base) is
        /// never written.
        pub fn random_body(rng: &mut TestRng, n: usize) -> Vec<u32> {
            enum Unit {
                Plain(u32),
                Branch { f3: u32, a: u32, c: u32, skip: usize },
                Jal { rd: u32, skip: usize },
                Jalr { rd: u32, skip: usize },
            }
            let mut units = Vec::new();
            let reg = |rng: &mut TestRng| 7 + (rng.next_u64() % 25) as u32;
            for rd in 7..=31 {
                units.push(Unit::Plain(lui(rd, rng.next_u64() as u32)));
                units.push(Unit::Plain(i(0x13, 0, rd, rd, (rng.next_u64() % 4096) as i32 - 2048)));
            }
            while units.len() < n {
                let (rd, a, c) = (reg(rng), reg(rng), reg(rng));
                let imm = (rng.next_u64() % 4096) as i32 - 2048;
                let skip = 1 + (rng.next_u64() % 4) as usize;
                units.push(match rng.next_u64() % 12 {
                    0 => {
                        let (f3, f7) = [(0, 0), (0, 32), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 32), (6, 0), (7, 0)][(rng.next_u64() % 10) as usize];
                        Unit::Plain(r(0x33, f3, f7, rd, a, c))
                    }
                    1 => {
                        let (f3, f7) = [(0, 0), (0, 32), (1, 0), (5, 0), (5, 32)][(rng.next_u64() % 5) as usize];
                        Unit::Plain(r(0x3b, f3, f7, rd, a, c))
                    }
                    2 => Unit::Plain(i(0x13, [0, 2, 3, 4, 6, 7][(rng.next_u64() % 6) as usize], rd, a, imm)),
                    3 => {
                        let sh = (rng.next_u64() % 64) as i32;
                        let (f3, hi) = [(1, 0), (5, 0), (5, 0x400)][(rng.next_u64() % 3) as usize];
                        Unit::Plain(i(0x13, f3, rd, a, sh | hi))
                    }
                    4 => {
                        let sh = (rng.next_u64() % 32) as i32;
                        let (f3, hi) = [(0, -1), (1, 0), (5, 0), (5, 0x400)][(rng.next_u64() % 4) as usize];
                        Unit::Plain(if hi < 0 { i(0x1b, 0, rd, a, imm) } else { i(0x1b, f3, rd, a, sh | hi) })
                    }
                    5 => Unit::Plain(r(0x33, (rng.next_u64() % 8) as u32, 1, rd, a, c)),
                    6 => Unit::Plain(r(0x3b, [0, 4, 5, 6, 7][(rng.next_u64() % 5) as usize], 1, rd, a, c)),
                    7 => {
                        let (f3, width) = [(0, 1), (1, 2), (2, 4), (3, 8), (4, 1), (5, 2), (6, 4)][(rng.next_u64() % 7) as usize];
                        let off = (rng.next_u64() % (2048 / width)) as i32 * width as i32;
                        Unit::Plain(i(0x03, f3, rd, 6, off.min(2040)))
                    }
                    8 => {
                        let (f3, width) = [(0, 1), (1, 2), (2, 4), (3, 8)][(rng.next_u64() % 4) as usize];
                        let off = (rng.next_u64() % (2048 / width)) as i32 * width as i32;
                        Unit::Plain(s(f3, 6, a, off.min(2040)))
                    }
                    9 => Unit::Branch { f3: [0, 1, 4, 5, 6, 7][(rng.next_u64() % 6) as usize], a, c, skip },
                    10 => Unit::Jal { rd: if rng.next_u64() % 2 == 0 { 0 } else { rd }, skip },
                    _ => Unit::Jalr { rd: if rng.next_u64() % 2 == 0 { 0 } else { rd }, skip },
                });
            }
            // Unit start offsets (instructions), then the encodings; a transfer past the end lands on the body's end.
            let size = |u: &Unit| if matches!(u, Unit::Jalr { .. }) { 2 } else { 1 };
            let mut at = vec![0usize];
            for u in &units {
                at.push(at.last().unwrap() + size(u));
            }
            let target = |k: usize, skip: usize| at[(k + 1 + skip).min(units.len())];
            let mut w = Vec::new();
            for (k, u) in units.iter().enumerate() {
                match *u {
                    Unit::Plain(x) => w.push(x),
                    Unit::Branch { f3, a, c, skip } => w.push(b(f3, a, c, 4 * (target(k, skip) - at[k]) as i32)),
                    Unit::Jal { rd, skip } => w.push(jal(rd, 4 * (target(k, skip) - at[k]) as i32)),
                    Unit::Jalr { rd, skip } => {
                        w.push(auipc(7, 0));
                        w.push(jalr(rd, 7, 4 * (target(k, skip) - at[k]) as i32));
                    }
                }
            }
            w
        }

        // ---- RV64C (the compressed extension, unprivileged ISA 20240411 chapter "C") -------------------------------

        /// A 16- or 32-bit instruction of a mixed stream.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Ins {
            W(u32),
            C(u16),
        }

        impl Ins {
            pub fn bytes(self) -> usize {
                match self {
                    Ins::W(_) => 4,
                    Ins::C(_) => 2,
                }
            }
        }

        /// The halfwords of a stream.
        pub fn parcels(ins: &[Ins]) -> Vec<u16> {
            ins.iter().flat_map(|&x| match x {
                Ins::W(w) => vec![w as u16, (w >> 16) as u16],
                Ins::C(c) => vec![c],
            }).collect()
        }

        fn bit(v: u32, k: u32) -> u32 {
            (v >> k) & 1
        }

        /// CI format: funct3, imm[5] at 12, rd at 11:7, imm[4:0] at 6:2, op.
        fn ci(f3: u32, op: u32, rd: u32, imm6: u32) -> u16 {
            (f3 << 13 | bit(imm6, 5) << 12 | (rd & 31) << 7 | (imm6 & 31) << 2 | op) as u16
        }
        /// C.ADDI rd, imm (rd != 0, imm != 0).
        pub fn c_addi(rd: u32, imm: i32) -> u16 {
            ci(0, 1, rd, imm as u32 & 63)
        }
        /// C.ADDIW rd, imm (rd != 0).
        pub fn c_addiw(rd: u32, imm: i32) -> u16 {
            ci(1, 1, rd, imm as u32 & 63)
        }
        /// C.LI rd, imm (rd != 0).
        pub fn c_li(rd: u32, imm: i32) -> u16 {
            ci(2, 1, rd, imm as u32 & 63)
        }
        /// C.LUI rd, nzimm[17:12] (rd not 0 or 2, nonzero).
        pub fn c_lui(rd: u32, imm6: u32) -> u16 {
            ci(3, 1, rd, imm6 & 63)
        }
        /// C.SLLI rd, shamt (rd != 0, shamt 1..63).
        pub fn c_slli(rd: u32, sh: u32) -> u16 {
            ci(0, 2, rd, sh & 63)
        }
        /// C.LWSP rd, off(sp) (rd != 0, off a multiple of 4 below 256).
        pub fn c_lwsp(rd: u32, off: u32) -> u16 {
            (2 << 13 | bit(off, 5) << 12 | (rd & 31) << 7 | ((off >> 2) & 7) << 4 | ((off >> 6) & 3) << 2 | 2) as u16
        }
        /// C.LDSP rd, off(sp) (rd != 0, off a multiple of 8 below 512).
        pub fn c_ldsp(rd: u32, off: u32) -> u16 {
            (3 << 13 | bit(off, 5) << 12 | (rd & 31) << 7 | ((off >> 3) & 3) << 5 | ((off >> 6) & 7) << 2 | 2) as u16
        }
        /// C.SWSP rs2, off(sp).
        pub fn c_swsp(rs2: u32, off: u32) -> u16 {
            (6 << 13 | ((off >> 2) & 15) << 9 | ((off >> 6) & 3) << 7 | (rs2 & 31) << 2 | 2) as u16
        }
        /// C.SDSP rs2, off(sp).
        pub fn c_sdsp(rs2: u32, off: u32) -> u16 {
            (7 << 13 | ((off >> 3) & 7) << 10 | ((off >> 6) & 7) << 7 | (rs2 & 31) << 2 | 2) as u16
        }
        /// C.LW / C.SW (f3 2 / 6) on x8..x15: off a multiple of 4 below 128.
        fn clw(f3: u32, r: u32, base: u32, off: u32) -> u16 {
            (f3 << 13 | ((off >> 3) & 7) << 10 | (base - 8) << 7 | bit(off, 2) << 6 | bit(off, 6) << 5 | (r - 8) << 2) as u16
        }
        /// C.LD / C.SD (f3 3 / 7) on x8..x15: off a multiple of 8 below 256.
        fn cld(f3: u32, r: u32, base: u32, off: u32) -> u16 {
            (f3 << 13 | ((off >> 3) & 7) << 10 | (base - 8) << 7 | ((off >> 6) & 3) << 5 | (r - 8) << 2) as u16
        }
        pub fn c_lw(rd: u32, base: u32, off: u32) -> u16 {
            clw(2, rd, base, off)
        }
        pub fn c_sw(rs2: u32, base: u32, off: u32) -> u16 {
            clw(6, rs2, base, off)
        }
        pub fn c_ld(rd: u32, base: u32, off: u32) -> u16 {
            cld(3, rd, base, off)
        }
        pub fn c_sd(rs2: u32, base: u32, off: u32) -> u16 {
            cld(7, rs2, base, off)
        }
        /// C.SRLI / C.SRAI / C.ANDI (kind 0 / 1 / 2) on rd' in x8..x15.
        pub fn c_cb_alu(kind: u32, rd: u32, imm6: u32) -> u16 {
            (4 << 13 | bit(imm6, 5) << 12 | kind << 10 | (rd - 8) << 7 | (imm6 & 31) << 2 | 1) as u16
        }
        /// C.SUB / XOR / OR / AND (k 0..3, w = 0) and C.SUBW / ADDW (k 0, 1, w = 1) on x8..x15.
        pub fn c_ca(w: u32, k: u32, rd: u32, rs2: u32) -> u16 {
            (4 << 13 | w << 12 | 3 << 10 | (rd - 8) << 7 | k << 5 | (rs2 - 8) << 2 | 1) as u16
        }
        /// C.MV rd, rs2 / C.ADD rd, rs2 (rd, rs2 != 0).
        pub fn c_mv(rd: u32, rs2: u32) -> u16 {
            (4 << 13 | (rd & 31) << 7 | (rs2 & 31) << 2 | 2) as u16
        }
        pub fn c_add(rd: u32, rs2: u32) -> u16 {
            (4 << 13 | 1 << 12 | (rd & 31) << 7 | (rs2 & 31) << 2 | 2) as u16
        }
        /// C.JR rs1 / C.JALR rs1 (rs1 != 0).
        pub fn c_jr(rs1: u32) -> u16 {
            (4 << 13 | (rs1 & 31) << 7 | 2) as u16
        }
        pub fn c_jalr(rs1: u32) -> u16 {
            (4 << 13 | 1 << 12 | (rs1 & 31) << 7 | 2) as u16
        }
        /// C.J off (even, within ±2 KiB).
        pub fn c_j(off: i32) -> u16 {
            let o = off as u32;
            (5 << 13 | bit(o, 11) << 12 | bit(o, 4) << 11 | ((o >> 8) & 3) << 9 | bit(o, 10) << 8 | bit(o, 6) << 7 | bit(o, 7) << 6
                | ((o >> 1) & 7) << 3 | bit(o, 5) << 2 | 1) as u16
        }
        /// C.BEQZ / C.BNEZ rs1', off (even, within ±256 bytes).
        pub fn c_bz(ne: bool, rs1: u32, off: i32) -> u16 {
            let o = off as u32;
            ((6 + ne as u32) << 13 | bit(o, 8) << 12 | ((o >> 3) & 3) << 10 | (rs1 - 8) << 7 | ((o >> 6) & 3) << 5 | ((o >> 1) & 3) << 3
                | bit(o, 5) << 2 | 1) as u16
        }
        /// `c.j .`: the compressed halt.
        pub const C_HALT: u16 = 0xa001;

        /// A mixed program as halfwords: a prologue setting x6 and x2 (sp) to the scratch base and x8 to base + 1024,
        /// the body, an epilogue storing x7, x9, x10, x11, and the halt (`c.j .` if `c_halt`, else `j .`).
        pub fn program_mixed(body: &[Ins], c_halt: bool) -> Vec<u16> {
            let body_parcels = parcels(body).len();
            let parcels_total = 3 * 8 + body_parcels + 4 * 2 + if c_halt { 1 } else { 2 };
            let mut c = config();
            c.program_size = 2 * parcels_total as u64;
            let base = (crate::jolt_eei::layout::Layout::new(&c).unwrap().heap_start() + 4095) & !4095;
            let mut ins: Vec<Ins> = Vec::new();
            for (reg, v) in [(6, base), (2, base), (8, base + 1024)] {
                ins.extend(load_u32(reg, v as u32).into_iter().map(Ins::W));
            }
            ins.extend_from_slice(body);
            for (k, reg) in [7, 9, 10, 11].into_iter().enumerate() {
                ins.push(Ins::W(s(3, 6, reg, 2040 - 8 * k as i32)));
            }
            ins.push(if c_halt { Ins::C(C_HALT) } else { Ins::W(HALT) });
            let p = parcels(&ins);
            assert_eq!(p.len(), parcels_total);
            p
        }

        /// A random RV64IMC body of about `n` units mixing 16- and 32-bit instructions: the RV64IM operations of
        /// [`random_body`] and the C extension's (CI, CSS/CIW stack-relative loads and stores at sp, CL/CS at x8,
        /// CB/CA arithmetic on x9..x15, C.MV, C.ADD), and forward transfers that skip whole units: B-type, JAL,
        /// AUIPC + JALR, C.BEQZ/C.BNEZ, C.J, and AUIPC + ADDI + C.JR/C.JALR. x2, x6 and x8 (the bases) are never
        /// written.
        pub fn random_body_mixed(rng: &mut TestRng, n: usize) -> Vec<Ins> {
            #[derive(Clone, Copy)]
            enum Unit {
                Plain(Ins),
                Branch { f3: u32, a: u32, c: u32, skip: usize },
                CBranch { ne: bool, a: u32, skip: usize },
                Jal { rd: u32, skip: usize },
                CJ { skip: usize },
                Jalr { rd: u32, skip: usize },
                CJr { link: bool, skip: usize },
            }
            let pool: Vec<u32> = (7..=31).filter(|&r| r != 8).collect();
            let reg = |rng: &mut TestRng| pool[(rng.next_u64() % pool.len() as u64) as usize];
            let creg = |rng: &mut TestRng| 9 + (rng.next_u64() % 7) as u32; // x9..x15
            let csrc = |rng: &mut TestRng| 8 + (rng.next_u64() % 8) as u32; // x8..x15
            let mut units: Vec<Unit> = Vec::new();
            for &rd in &pool {
                units.push(Unit::Plain(Ins::W(lui(rd, rng.next_u64() as u32))));
                units.push(Unit::Plain(Ins::C(c_addi(rd, 1 + (rng.next_u64() % 31) as i32))));
            }
            let words = random_body(rng, n / 2);
            let mut wi = 50; // skip random_body's register inits (x7..x31 rewritten above)
            while units.len() < n {
                let skip = 1 + (rng.next_u64() % 4) as usize;
                let (rd, a) = (reg(rng), reg(rng));
                let nz = |rng: &mut TestRng| 1 + (rng.next_u64() % 31) as u32;
                let u = match rng.next_u64() % 20 {
                    0..=5 if wi < words.len() => {
                        // A 32-bit RV64IM operation of random_body (its own transfers dropped: they count words).
                        let w = words[wi];
                        wi += 1;
                        let op = w & 0x7f;
                        if matches!(op, 0x63 | 0x6f | 0x67 | 0x17) || ((w >> 7) & 31) == 8 {
                            continue;
                        }
                        Unit::Plain(Ins::W(w))
                    }
                    0 | 1 => {
                        let v = (rng.next_u64() % 63) as i32 - 31; // a nonzero imm in [-31, 31]
                        Unit::Plain(Ins::C(c_addi(rd, if v == 0 { 1 } else { v })))
                    }
                    2 => Unit::Plain(Ins::C(c_addiw(rd, (rng.next_u64() % 64) as i32))),
                    3 => Unit::Plain(Ins::C(c_li(rd, (rng.next_u64() % 64) as i32))),
                    4 => Unit::Plain(Ins::C(c_lui(rd, nz(rng)))),
                    5 => Unit::Plain(Ins::C(c_slli(rd, 1 + (rng.next_u64() % 63) as u32))),
                    6 => Unit::Plain(Ins::C(if rng.next_u64() % 2 == 0 { c_ldsp(rd, 8 * (rng.next_u64() % 64) as u32) } else { c_lwsp(rd, 4 * (rng.next_u64() % 64) as u32) })),
                    7 => Unit::Plain(Ins::C(if rng.next_u64() % 2 == 0 { c_sdsp(a, 8 * (rng.next_u64() % 64) as u32) } else { c_swsp(a, 4 * (rng.next_u64() % 64) as u32) })),
                    8 => Unit::Plain(Ins::C(if rng.next_u64() % 2 == 0 { c_ld(creg(rng), 8, 8 * (rng.next_u64() % 32) as u32) } else { c_lw(creg(rng), 8, 4 * (rng.next_u64() % 32) as u32) })),
                    9 => Unit::Plain(Ins::C(if rng.next_u64() % 2 == 0 { c_sd(csrc(rng), 8, 8 * (rng.next_u64() % 32) as u32) } else { c_sw(csrc(rng), 8, 4 * (rng.next_u64() % 32) as u32) })),
                    10 => Unit::Plain(Ins::C(c_cb_alu((rng.next_u64() % 3) as u32, creg(rng), 1 + (rng.next_u64() % 63) as u32))),
                    11 => {
                        let w = (rng.next_u64() % 2) as u32;
                        Unit::Plain(Ins::C(c_ca(w, (rng.next_u64() % if w == 1 { 2 } else { 4 }) as u32, creg(rng), csrc(rng))))
                    }
                    12 => Unit::Plain(Ins::C(if rng.next_u64() % 2 == 0 { c_mv(rd, a) } else { c_add(rd, a) })),
                    13 => Unit::Branch { f3: [0, 1, 4, 5, 6, 7][(rng.next_u64() % 6) as usize], a, c: reg(rng), skip },
                    14 => Unit::CBranch { ne: rng.next_u64() % 2 == 0, a: csrc(rng), skip },
                    15 => Unit::Jal { rd: if rng.next_u64() % 2 == 0 { 0 } else { rd }, skip },
                    16 => Unit::CJ { skip },
                    17 => Unit::Jalr { rd: if rng.next_u64() % 2 == 0 { 0 } else { rd }, skip },
                    _ => Unit::CJr { link: rng.next_u64() % 2 == 0, skip },
                };
                units.push(u);
            }
            // Unit sizes and starts in bytes; a transfer past the end lands on the body's end.
            let size = |u: &Unit| match u {
                Unit::Plain(x) => x.bytes(),
                Unit::CBranch { .. } | Unit::CJ { .. } => 2,
                Unit::Branch { .. } | Unit::Jal { .. } => 4,
                Unit::Jalr { .. } => 8,
                Unit::CJr { .. } => 10,
            };
            let mut at = vec![0usize];
            for u in &units {
                at.push(at.last().unwrap() + size(u));
            }
            let target = |k: usize, skip: usize| at[(k + 1 + skip).min(units.len())];
            let mut out = Vec::new();
            for (k, u) in units.iter().enumerate() {
                let off = |skip: usize| (target(k, skip) - at[k]) as i32;
                match *u {
                    Unit::Plain(x) => out.push(x),
                    Unit::Branch { f3, a, c, skip } => out.push(Ins::W(b(f3, a, c, off(skip)))),
                    Unit::CBranch { ne, a, skip } => out.push(Ins::C(c_bz(ne, a, off(skip)))),
                    Unit::Jal { rd, skip } => out.push(Ins::W(jal(rd, off(skip)))),
                    Unit::CJ { skip } => out.push(Ins::C(c_j(off(skip)))),
                    Unit::Jalr { rd, skip } => {
                        out.push(Ins::W(auipc(7, 0)));
                        out.push(Ins::W(jalr(rd, 7, off(skip))));
                    }
                    Unit::CJr { link, skip } => {
                        out.push(Ins::W(auipc(7, 0)));
                        out.push(Ins::W(i(0x13, 0, 7, 7, off(skip))));
                        out.push(Ins::C(if link { c_jalr(7) } else { c_jr(7) }));
                    }
                }
            }
            out
        }

        /// x10, x11, x12 point at scratch + 0, + 512, + 1024 (filled with random words by stores first).
        pub fn inline_program(rng: &mut TestRng, calls: &[u32]) -> Vec<u32> {
            let mut body = Vec::new();
            for (k, rd) in [(0, 10), (1, 11), (2, 12)] {
                body.push(i(0x13, 0, rd, 6, 512 * k));
            }
            // Random doublewords below 2^63 (so 256-bit operands are below the secp256k1 moduli).
            for k in 0..48 {
                body.push(lui(7, rng.next_u64() as u32));
                body.push(i(0x13, 0, 7, 7, (rng.next_u64() % 2048) as i32));
                body.push(i(0x13, 1, 7, 7, 31));
                body.push(i(0x13, 0, 7, 7, (rng.next_u64() % 2048) as i32));
                body.push(i(0x13, 5, 7, 7, 1));
                body.push(s(3, 6, 7, 8 * (k % 16) + 512 * (k / 16)));
            }
            body.extend_from_slice(calls);
            program(&body)
        }
    }

    /// J6.3's F_ld and F_st of a layout, text and window at panic bit p, as window-index intervals clipped to 2^L.
    pub fn regions(layout: &Layout, text: (u64, u64), l: u32, panic: bool) -> IntervalRegions {
        let io = layout.io_start();
        let k = |a: u64| (a - io) / 8;
        let up = |a: u64| (a - io).div_ceil(8);
        let top = 1u64 << l;
        let (k_out, k_pan) = (k(layout.output_start), k(layout.panic));
        let (k_ioend, k_ram) = (k_pan + 2, k(RAM_START));
        let (k_t0, k_t1) = ((text.0 - io) / 8, up(text.1));
        let (k_c0, k_c1) = (up(layout.stack_end), up(layout.stack_end + 128));
        let k_h = up(layout.heap_end);
        let clip = |v: Vec<(u64, u64)>| v.into_iter().map(|(a, b)| (a.min(top), b.min(top))).filter(|(a, b)| a < b).collect();
        let mut st = vec![(0, k_out), (k_ioend, k_ram), (k_t0, k_t1), (k_c0, k_c1), (k_h, top)];
        if !panic {
            st.push((k_pan, k_pan + 1));
        }
        IntervalRegions { ld: clip(vec![(k_pan, k_ram), (k_h, top)]), st: clip(st) }
    }
}
