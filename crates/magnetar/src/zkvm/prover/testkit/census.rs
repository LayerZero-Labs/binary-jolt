//! The live census (specs/binary-jolt/jolt/J13-fs.md J13.3, test obligation J16): an honest frontend proof whose
//! configuration is exactly a census case's, and the implemented verifier, [`frontend::verify`], recorded on it under
//! [`Recorder`], for `sites::compare` and `sites::check_runs` against the case's data.
//!
//! A census case fixes (n, P, ℓ, ℓ′, ℓ_g, w_f, L, the program mode and n_P, the trusted-advice slot's n_T, U's d_U and
//! the output block's v). [`Plan::of`] reads them from the case; [`guest`] writes a program that has them: an ELF whose
//! image has the operation set P (one instruction of each operation, in dead code after the halt), whose run executes
//! [`Plan::singles`] M cycles for the single table and [`Plan::pairs`] MUL/MULHU pairs on equal operands for the pair
//! table, halts near 3·2^(n−2) cycles, and whose text and I/O block give w_f and L (with v = 1: no outputs); the
//! advice capacities give n_T and s_U, and an untrusted string gives d_U. [`parts`] runs it honestly
//! (`honest::run`), checks the run's own choices (n, L, d_U, and ℓ when the case has no pair table), and assembles the
//! parts at the case's (ℓ, ℓ′, ℓ_g) from the stored run, splitting the M cycles into the pair table (the live pairs, the
//! rest of each half copies of pair 0) and the single table, whose general-row prefix of 2^ℓ_g rows must hold the
//! run's general rows (a case's ℓ_g may exceed the honest least one: any prefix that holds them is admitted, J2.3). [`check_shape`] compares every derived dimension with
//! the case; [`record`] proves the frontend and records the verifier, on each transcript instance: the main one and,
//! with an M table, the M lane and the Trees M lane (J13.1).
//!
//! The frontend reads no commitment, so in committed-program mode the key carries a placeholder C_P, and the
//! statement a placeholder C_T digest (`e2e` binds both; the census is of the frontend's sites, J13.3).
//!
//! A case that needs a dimension this builder does not set yet (a new parameter, or a run the honest prover now
//! chooses differently) extends [`Plan`] and [`parts`]; the test only lists the census case.

use crate::pcs::Pcs;
use crate::protocol::jt;
use crate::subprotocols::mtable::NO_TABLE;
use crate::zkvm::jolt_eei::layout::{Layout, MemConfig};
use crate::zkvm::jolt_eei::reference::minimal_elf;
use crate::zkvm::jolt_eei::Fixture;
use crate::zkvm::prover::advice::{d_u_byte, AdvicePublic, AdviceWitness, TrustedAdvice, UntrustedAdvice};
use crate::zkvm::prover::assemble::{m_coverage, m_witness, ram_witness};
use crate::zkvm::prover::circuit::CircuitsJ;
use crate::zkvm::prover::exec::CycleJ;
use crate::zkvm::prover::frontend;
use crate::zkvm::prover::honest::{self, entry_ram, RunOptions};
use crate::zkvm::prover::inputs::ProverInputs;
use crate::zkvm::prover::keygen::{program_key, program_record_with, runtime_bytes, KeygenOptions};
use crate::zkvm::prover::params::{Backend, ProgramKey, ProgramMode, ProgramRecord, ProofParams};
use crate::zkvm::prover::program_slot::{image_and_ram_w, ProgramPublic, ProgramSlot, ProgramWitness};
use crate::zkvm::prover::ram::window::Window;
use crate::zkvm::prover::ram::{le_words, RamPublic};
use crate::zkvm::prover::sites::{Case, Draw, Recorder, Transcript};
use crate::zkvm::prover::slots::{SlotLayout, SlotWitness, PROGRAM, TRUSTED};
use crate::zkvm::prover::table::{place::Unprovided, TableJ};
use crate::zkvm::prover::templates::STANDARD_PROVIDERS;
use crate::zkvm::prover::testkit::honest::gen::{b, i, load_u32, r, s, HALT};
use crate::zkvm::prover::trace::{planes, CpuWitness, TraceJ};
use crate::zkvm::rom::MOp;
use crate::zkvm::statement::{statement_digest, trusted_advice_digest, JoltStatement};
use crate::zkvm::witness::{transpose64, Planes};

/// What a live proof of a census case needs: the case's parameters, and the M cycles its run executes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// T = 2^n: the run halts near 3·2^(n−2) cycles (n >= N_MIN).
    pub n: usize,
    /// The image's operation set P.
    pub ops: u16,
    /// ℓ and ℓ′ of the parameter set (`NO_TABLE` for none), and ℓ_g (`NO_TABLE` without an M table).
    pub l: usize,
    pub lp: usize,
    pub l_g: usize,
    /// M cycles of the single table: one of each operation of P, then MULs; 0 runs no M operation.
    pub singles: usize,
    /// MUL/MULHU pairs on equal operands, all in the pair table (an even number, at most 2^(ℓ′−1); 0 without one).
    pub pairs: usize,
    pub w_f: u32,
    pub l_ram: u32,
    pub mode: ProgramMode,
    /// The trusted-advice slot's logical size n_T (s_T = 2^(n_T − 3) bytes); none without trusted advice.
    pub n_t: Option<u32>,
    /// d_U (U of 2^(d_U + 3) bits); none without untrusted advice.
    pub d_u: Option<u8>,
    /// Whether the proof has its lanes (J13.1): the M lane and the Trees M lane, both exactly with an M table; the case
    /// has sites on each.
    pub m_lane: bool,
}

impl Plan {
    /// The plan of a census case: its parameters, 3·2^(ℓ−2) single M cycles (so ℓ is the least table that holds them,
    /// the honest prover's ℓ; none at ℓ = 0, the honest ℓ of a run without M cycles for every P) and 3·2^(ℓ′−3) pairs
    /// (the least ℓ′ that holds them). The case has both lanes exactly when it has an M table, the protocol's rule.
    pub fn of(case: &Case) -> Plan {
        let table = |x: usize| if x == 0 { NO_TABLE } else { x };
        let (l, lp) = (table(case.l), table(case.lp));
        let m_lane = case.has_m_lane();
        assert_eq!(m_lane, l != NO_TABLE, "{} n = {}: an M lane exactly with an M table", case.shape, case.n);
        assert_eq!(case.has_trees_m_lane(), m_lane, "{} n = {}: a Trees M lane exactly with an M lane", case.shape, case.n);
        Plan {
            n: case.n,
            ops: case.ops(),
            l,
            lp,
            l_g: if l == NO_TABLE { NO_TABLE } else { case.l_g },
            singles: if l == NO_TABLE { 0 } else { 3 << (l - 2) },
            pairs: if lp == NO_TABLE { 0 } else { 3 << (lp - 3) },
            w_f: case.w_f,
            l_ram: case.l_ram,
            mode: if case.program_mode == "full" { ProgramMode::Full } else { ProgramMode::Committed },
            n_t: case.n_t_logical.map(|n| n as u32),
            d_u: case.u_log_bits.map(|bits| (bits - 3) as u8),
            m_lane,
        }
    }
}

/// A census guest: its ELF, `MemoryConfig` and inputs.
pub struct Guest {
    pub elf: Vec<u8>,
    pub config: MemConfig,
    pub fixture: Fixture,
}

/// The instruction of `op` (OP or OP-32 with funct7 = 1).
fn m_word(op: MOp, rd: u32, rs1: u32, rs2: u32) -> u32 {
    use MOp::*;
    let (opcode, f3) = match op {
        Mul => (0x33, 0),
        Mulh => (0x33, 1),
        Mulhsu => (0x33, 2),
        Mulhu => (0x33, 3),
        Div => (0x33, 4),
        Divu => (0x33, 5),
        Rem => (0x33, 6),
        Remu => (0x33, 7),
        Mulw => (0x3b, 0),
        Divw => (0x3b, 4),
        Divuw => (0x3b, 5),
        Remw => (0x3b, 6),
        Remuw => (0x3b, 7),
    };
    r(opcode, f3, 1, rd, rs1, rs2)
}

fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i(0x13, 0, rd, rs1, imm)
}

/// `bne rs1, x0, -back` (instructions).
fn loop_back(rs1: u32, back: i32) -> u32 {
    b(1, rs1, 0, -4 * back)
}

/// The operations of P.
fn ops_of(ops: u16) -> Vec<MOp> {
    MOp::ALL.into_iter().filter(|o| (ops >> o.mop_bit()) & 1 == 1).collect()
}

/// The text: the single table's M cycles, the pairs, a counting loop to about 3·2^(n−2) cycles, the guest exit (the
/// termination word set to 1; no output), the halt, then P's operations as dead code and 32-bit no-ops up to
/// 2^(w_f−1) + 2^(w_f−4) halfword rows (J9.1's width rule then gives w_f, with room for template rows).
fn text(plan: &Plan, termination: u64) -> Result<Vec<u32>, String> {
    let ops = ops_of(plan.ops);
    let mut w: Vec<u32> = Vec::new();
    let mut cycles = 0usize;
    if plan.singles > 0 {
        if plan.singles < ops.len() {
            return Err(format!("{} single M cycles for {} operations", plan.singles, ops.len()));
        }
        w.extend(load_u32(8, 3));
        w.extend(load_u32(9, 5));
        // MULHU on (x9, x8): swapped operands, so it pairs with no MUL of this prologue.
        w.extend(ops.iter().map(|&op| if op == MOp::Mulhu { m_word(op, 7, 9, 8) } else { m_word(op, 7, 8, 9) }));
        let rest = plan.singles - ops.len();
        if rest > 0 {
            w.extend(load_u32(5, rest as u32));
            w.extend(load_u32(8, 1));
            w.extend(load_u32(9, 0x1357_9bdf));
            w.extend([m_word(MOp::Mul, 7, 8, 9), addi(8, 8, 1), addi(5, 5, -1), loop_back(5, 3)]);
        }
        cycles += 20 + ops.len() + 4 * rest;
    }
    if plan.pairs > 0 {
        w.extend(load_u32(5, plan.pairs as u32));
        w.extend(load_u32(8, 1));
        w.extend(load_u32(9, 0x2468_ace1));
        w.extend([m_word(MOp::Mul, 10, 8, 9), m_word(MOp::Mulhu, 11, 8, 9), addi(8, 8, 1), addi(5, 5, -1), loop_back(5, 4)]);
        cycles += 12 + 5 * plan.pairs;
    }
    let target = 3usize << (plan.n - 2);
    let spin = target.checked_sub(cycles + 32).ok_or_else(|| format!("{cycles} M-loop cycles leave no room below 3·2^{}", plan.n - 2))? / 2;
    if spin > 0 {
        w.extend(load_u32(5, spin as u32));
        w.extend([addi(5, 5, -1), loop_back(5, 1)]);
    }
    w.extend(load_u32(9, u32::try_from(termination).map_err(|_| "termination above 2^32")?));
    w.extend([addi(11, 0, 1), s(3, 9, 11, 0), HALT]);
    w.extend(ops.iter().map(|&op| m_word(op, 7, 8, 9)));
    let rows = (1usize << (plan.w_f - 1)) + (1usize << (plan.w_f - 4));
    let halfwords = 2 * w.len();
    if halfwords > rows {
        return Err(format!("{halfwords} text halfwords above the {rows} rows for w_f = {}", plan.w_f));
    }
    w.resize(w.len() + (rows - halfwords) / 2, addi(0, 0, 0));
    Ok(w)
}

/// The `MemoryConfig` of a plan: an I/O block of 2^(L−1) doublewords (the tracer's `MemoryLayout` pads it to a power of two), so L_lo(Π) =
/// L for an image of at most 2^(L−1) doublewords (J14.1), filled by the advice capacities s_T = 2^(n_T − 3) and s_U =
/// 2^d_U, no output (k_out is then even and the output block holds the panic and termination words: v = 1) and the
/// input region; a small stack and heap.
fn config(plan: &Plan, program_size: u64) -> Result<MemConfig, String> {
    let s_t = plan.n_t.map_or(0, |n_t| 1u64 << (n_t - 3));
    let s_u = plan.d_u.map_or(0, |d| 1u64 << d);
    let io_bytes = 8u64 << (plan.l_ram - 1);
    let input = io_bytes.checked_sub(s_t + s_u + 16).ok_or("the advice regions exceed the I/O block")?;
    Ok(MemConfig {
        max_input_size: input,
        max_trusted_advice_size: s_t,
        max_untrusted_advice_size: s_u,
        max_output_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size,
    })
}

/// The guest of a plan ([`text`], [`config`]): no input, 64 bytes of trusted advice with n_T, and an untrusted string
/// of 3·2^(d_U−2) bytes with d_U (D = 2^d_U, J7.2).
pub fn guest(plan: &Plan) -> Result<Guest, String> {
    let probe = Layout::new(&config(plan, 4)?)?;
    let words = text(plan, probe.termination)?;
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let config = config(plan, bytes.len() as u64)?;
    if Layout::new(&config)?.termination != probe.termination {
        return Err("the I/O block moved with the text".into());
    }
    let pattern = |len: usize, seed: u64| (0..len as u64).map(|k| (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ seed) as u8 | 1).collect::<Vec<u8>>();
    let fixture = Fixture {
        input: Vec::new(),
        trusted_advice: if plan.n_t.is_some() { pattern(64, 0x5a) } else { Vec::new() },
        untrusted_advice: plan.d_u.map_or(Vec::new(), |d| pattern(3usize << (d - 2), 0xa5)),
        advice_tape: None,
    };
    Ok(Guest { elf: minimal_elf(&bytes), config, fixture })
}

/// The honest pairs of a run (bitz.md M16, the rule of `mtable::pairs` on the pair-table branch): a MUL and a MULHU
/// with the same (rv1, rv2) are paired, each operation taking the earliest unmatched partner of the other kind;
/// ordered by the MUL's cycle, made even.
fn find_pairs(cycles: &[CycleJ]) -> Vec<(u32, u32)> {
    let (mul, mulhu) = (1u16 << MOp::Mul.mop_bit(), 1u16 << MOp::Mulhu.mop_bit());
    let mut waiting: std::collections::HashMap<(u64, u64, bool), std::collections::VecDeque<u32>> = Default::default();
    let mut pairs = Vec::new();
    for (t, c) in cycles.iter().enumerate() {
        let hi = match c.mop {
            m if m == mul => false,
            m if m == mulhu => true,
            _ => continue,
        };
        match waiting.get_mut(&(c.rv1, c.rv2, !hi)).and_then(|q| q.pop_front()) {
            Some(u) => pairs.push(if hi { (u, t as u32) } else { (t as u32, u) }),
            None => waiting.entry((c.rv1, c.rv2, hi)).or_default().push_back(t as u32),
        }
    }
    pairs.sort_unstable();
    if pairs.len() % 2 == 1 {
        pairs.pop();
    }
    pairs
}

/// τ′ of the honest pair table with 2^lp slots: the pairs' MULs, then their MULHUs, each half filled with copies of
/// pair 0 (an even number of them: every cycle keeps the parity of its one real slot).
fn pair_tau(pairs: &[(u32, u32)], lp: usize) -> Vec<u32> {
    let half = 1usize << (lp - 1);
    let at = |j: usize| if j < pairs.len() { pairs[j] } else { pairs[0] };
    (0..half).map(|j| at(j).0).chain((0..half).map(|j| at(j).1)).collect()
}

/// The pair circuit's planes (`Circuit::pair_table`): bit f of τ′(j) in column f.
fn pair_planes(tau: &[u32]) -> Planes {
    let words = tau.len() / 64;
    let mut chunk = vec![0u64; words * 32];
    for (w, out) in chunk.chunks_mut(32).enumerate() {
        let mut m = [0u64; 64];
        for (k, x) in m.iter_mut().enumerate() {
            *x = tau[64 * w + k] as u64;
        }
        transpose64(&mut m);
        out.copy_from_slice(&m[..32]);
    }
    Planes::dense(32, words, chunk)
}

/// The record, key and table of a guest: full mode through key generation (`keygen::program_key`); committed mode
/// with the table and Prog of key generation and a placeholder C_P (the frontend reads none).
fn keyed(g: &Guest, mode: ProgramMode) -> Result<(ProgramRecord, ProgramKey, TableJ), String> {
    let s = |what: &'static str| move |e: crate::zkvm::prover::params::Refusal| format!("{what}: {e}");
    let record = program_record_with(&g.elf, g.config, &KeygenOptions { mode: Some(mode), n_max: None }).map_err(s("program record"))?;
    if mode == ProgramMode::Full {
        let (key, table) = program_key(&record, STANDARD_PROVIDERS).map_err(s("program key"))?;
        return Ok((record, key, table));
    }
    let (table, _) = TableJ::build_with(&g.elf, &record, STANDARD_PROVIDERS, Unprovided::Refuse).map_err(s("table"))?;
    let image = &record.image;
    let text = (image.text_start, image.text_end);
    let (_, l_hi) = Window::bounds(&record.layout, text).map_err(s("L bounds"))?;
    let (_, ram_w) = image_and_ram_w(image, &record.layout);
    let slot = ProgramSlot::build(&table, image, ram_w, l_hi).map_err(s("Prog"))?;
    let key = ProgramKey {
        mode,
        image_digest: None,
        program_commitment: Some(b"census: C_P not committed".to_vec()),
        text_start: text.0,
        text_end: text.1,
        entry: image.entry,
        config: record.config,
        n_max: record.n_max,
        w_f: table.w_f,
        j_g: table.j_g,
        r_pool: table.r_pool,
        n_p: slot.n_p,
        ops: table.ops,
    };
    key.check().map_err(s("program key"))?;
    Ok((record, key, table))
}

/// The honest parts of a plan's guest under backend `B` (its rows fix the slots' committed sizes): the run's own n,
/// L and d_U, which must be the plan's (and its ℓ, without a pair table), and the case's (ℓ, ℓ′, ℓ_g) with the pairs
/// [`find_pairs`] gives in the pair table and every other M cycle in the single table (its general rows first, within
/// the case's prefix: the run's own ℓ_g is at most the case's).
pub fn parts<B: Pcs>(plan: &Plan) -> Result<ProverInputs, String> {
    let g = guest(plan)?;
    let (record, key, table) = keyed(&g, plan.mode)?;
    if (table.w_f, table.ops) != (plan.w_f, plan.ops) {
        return Err(format!("the table has (w_f, P) = ({}, {:#06x}), not ({}, {:#06x}) (J_G {}, R_pool {})", table.w_f, table.ops, plan.w_f, plan.ops, table.j_g, table.r_pool));
    }
    let backend = Backend::of(B::ID);
    let run = honest::run(&record, &key, &table, &g.fixture, RunOptions { bitz: crate::subprotocols::bitz::Profile::SHIPPED, backend })
        .map_err(|e| format!("honest run: {e}"))?;
    let h = &run.honest;
    let cycles = &h.run.cycles;
    if (h.n, h.l_ram, h.d_u.map(|d| d as u8)) != (plan.n, plan.l_ram, plan.d_u) {
        return Err(format!("the run chose (n, L, d_U) = ({}, {}, {:?}), not ({}, {}, {:?})", h.n, h.l_ram, h.d_u, plan.n, plan.l_ram, plan.d_u));
    }
    if h.panic || h.outputs.iter().any(|&x| x != 0) {
        return Err("the run panicked or wrote an output".into());
    }
    // The M cycles: the pairs to the pair table, every other one to the single table.
    let pairs = if plan.lp == NO_TABLE { Vec::new() } else { find_pairs(cycles) };
    if pairs.len() != plan.pairs {
        return Err(format!("{} pairs, the plan has {}", pairs.len(), plan.pairs));
    }
    let m_count = cycles.iter().filter(|c| c.mop != 0).count();
    if m_count != plan.singles + 2 * plan.pairs {
        return Err(format!("{m_count} M cycles, the plan has {} singles and {} pairs", plan.singles, plan.pairs));
    }
    if plan.lp == NO_TABLE && h.l != plan.l {
        return Err(format!("the honest ℓ is {}, the case's {}", h.l, plan.l));
    }
    if plan.l != NO_TABLE && h.l_g > plan.l_g {
        return Err(format!("the run's general rows need ℓ_g = {}, above the case's {}", h.l_g, plan.l_g));
    }
    let mut singles = cycles.clone();
    for &(a, b) in &pairs {
        singles[a as usize].mop = 0;
        singles[b as usize].mop = 0;
    }
    let mut mcov = m_coverage(&singles, plan.l)?;
    let pair = (plan.lp != NO_TABLE).then(|| pair_tau(&pairs, plan.lp));
    for &t in pairs.iter().flat_map(|(a, b)| [a, b]) {
        mcov[t as usize / 64] ^= 1 << (t % 64);
    }

    let statement = JoltStatement {
        inputs: g.fixture.input.clone(),
        outputs: h.outputs.clone(),
        panic: false,
        trusted_advice: plan.n_t.map(|_| trusted_advice_digest(backend as u8, b"census: C_T not committed")),
        d_u: plan.d_u,
    };
    let params = ProofParams { n: plan.n, l_ram: plan.l_ram, l: plan.l, lp: plan.lp, l_g: plan.l_g, bitz: run.params.bitz, a_mode: 1, backend };
    let refused = |what: &'static str| move |e: crate::zkvm::prover::params::Refusal| format!("{what}: {e}");
    key.check_proof(&params, &statement).map_err(refused("proof parameters"))?;
    if frontend::has_m_lane(&params) != plan.m_lane || frontend::has_trees_m_lane(&params) != plan.m_lane {
        return Err(format!("the parameters have an M lane: {}, a Trees M lane: {}, the plan: {}", frontend::has_m_lane(&params), frontend::has_trees_m_lane(&params), plan.m_lane));
    }
    let layout = &record.layout;
    let text = (record.image.text_start, record.image.text_end);
    let circuits = CircuitsJ::new(plan.n, plan.l_ram, table.w_pc(), table.ops, plan.l != NO_TABLE).map_err(refused("circuits"))?;
    let ram = RamPublic::new(layout, text, plan.l_ram, &statement).map_err(refused("RAM public"))?;
    let entry = entry_ram(&record.image.loaded, layout, &g.fixture.input, &g.fixture.trusted_advice, &g.fixture.untrusted_advice, plan.l_ram);
    let cpu = CpuWitness::new(planes(&circuits.cpu, cycles, &table, Some(&mcov)), TraceJ::new(cycles));
    let (mplanes, tau) = m_witness(&circuits, &cpu.planes(), &singles, plan.l, plan.l_g)?;
    let ram_w = ram_witness(cycles, &entry);
    let advice = AdvicePublic::new(&record.config, plan.l_ram, d_u_byte(statement.d_u), plan.n_t.is_some()).map_err(|e| format!("advice public: {e}"))?;
    let ram_w_index = (crate::zkvm::prover::RAM_START - layout.io_start()) / 8;
    let (program, program_w) = match plan.mode {
        ProgramMode::Full => {
            let words = le_words(&runtime_bytes(&record));
            (ProgramPublic::full(&words, ram_w_index, plan.l_ram, table.w_f).map_err(refused("program public"))?, ProgramWitness::none())
        }
        ProgramMode::Committed => {
            let (words, ram_w) = image_and_ram_w(&record.image, layout);
            let (_, l_hi) = Window::bounds(layout, text).map_err(refused("L bounds"))?;
            let slot = ProgramSlot::build(&table, &record.image, ram_w, l_hi).map_err(refused("Prog"))?;
            let public = ProgramPublic::committed(words.len() as u64, ram_w, plan.l_ram, table.w_f).map_err(refused("program public"))?;
            (public, ProgramWitness { slot: Some(slot) })
        }
    };
    let slots = SlotLayout::for_program::<B>(&key, &params, &statement).map_err(refused("slot layout"))?;
    let (c_p, c_t) = (slots.pcs.slot(PROGRAM).map(|s| s.log_carriers), slots.pcs.slot(TRUSTED).map(|s| s.log_carriers));
    let mut parts = ProverInputs {
        circuits,
        key,
        params,
        statement,
        table,
        ram,
        advice,
        program,
        slots,
        cpu,
        mplanes,
        tau,
        pair: pair.map(|tau| {
            let planes = pair_planes(&tau);
            (tau, planes)
        }),
        ram_w,
        advice_w: AdviceWitness { untrusted: g.fixture.untrusted_advice.clone(), trusted: g.fixture.trusted_advice.clone() },
        program_w,
        slots_w: SlotWitness { words: Vec::new(), program: None, trusted: None },
    };
    let u = match plan.d_u {
        Some(d) => Some(UntrustedAdvice::new(&g.fixture.untrusted_advice, d).map_err(|e| format!("untrusted advice: {e}"))?.words().to_vec()),
        None => None,
    };
    let mut slots_w = SlotWitness::for_program(&parts.slots.g, &parts.circuits, &parts.cpu, &parts.witness().m, u.as_deref());
    if let (Some(slot), Some(c_p)) = (&parts.program_w.slot, c_p) {
        slots_w.program = Some(slot.committed_carriers(c_p));
    }
    if let Some(c_t) = c_t {
        let t = TrustedAdvice::new(&g.fixture.trusted_advice, parts.key.config.max_trusted_advice_size).map_err(|e| format!("trusted advice: {e}"))?;
        slots_w.trusted = Some(t.carriers(c_t).map_err(|e| format!("trusted advice: {e}"))?);
    }
    parts.slots_w = slots_w;
    Ok(parts)
}

/// Every dimension of `parts` the census case fixes, against the case: n, P, ℓ, ℓ′, ℓ_g, w_f, L, the program mode and
/// n_P, n_T, U, v (the output block), n_G, the BitZ rule and the lanes.
pub fn check_shape(parts: &ProverInputs, case: &Case) -> Result<(), String> {
    let table = |x: usize| if x == NO_TABLE { 0 } else { x };
    let (p, key) = (&parts.params, &parts.key);
    let profile = p.bitz;
    let got = (
        (p.n, key.ops, table(p.l), table(p.lp), table(p.l_g), key.w_f, p.l_ram),
        (if key.mode == ProgramMode::Full { "full" } else { "committed" }, parts.slots.n_p.map(|n| n as usize), parts.slots.n_t.map(|n| n as usize)),
        (parts.statement.d_u.map(|d| d as u32 + 3), parts.ram.output.v, parts.slots.g.n_g),
        (profile.r1, crate::subprotocols::bitz::Profile::S_MAX, crate::subprotocols::bitz::Profile::T_MAX),
        (frontend::has_m_lane(p), frontend::has_trees_m_lane(p)),
    );
    let want = (
        (case.n, case.ops(), case.l, case.lp, case.l_g, case.w_f, case.l_ram),
        (case.program_mode.as_str(), case.n_p_logical, case.n_t_logical),
        (case.u_log_bits, case.window_log, case.n_g),
        (case.bitz_rule.r1, case.bitz_rule.s_max, case.bitz_rule.t_max),
        (case.has_m_lane(), case.has_trees_m_lane()),
    );
    if got != want {
        return Err(format!("the proof's configuration {got:?} is not the census case's {want:?}"));
    }
    Ok(())
}

/// The implemented verifier's draws on one proof, per transcript instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recording {
    /// The main transcript's draws.
    pub main: Vec<Draw>,
    /// The M lane's draws; none without an M lane.
    pub m_lane: Option<Vec<Draw>>,
    /// The Trees M lane's draws; none without a Trees M lane.
    pub trees_m_lane: Option<Vec<Draw>>,
}

impl Recording {
    /// The draws of instance `t`; none for a lane the proof does not have.
    pub fn of(&self, t: Transcript) -> Option<&[Draw]> {
        match t {
            Transcript::Main => Some(&self.main),
            Transcript::MLane => self.m_lane.as_deref(),
            Transcript::TreesMLane => self.trees_m_lane.as_deref(),
        }
    }
}

/// The frontend proof of `parts` on a transcript of its statement, and the implemented verifier's draws on it
/// ([`Recorder`] around the main transcript and, with an M table, around each lane's, through
/// `frontend::verify_with`); the verifier must accept, return the prover's claims and read every NARG whole.
pub fn record(parts: &ProverInputs) -> Result<Recording, String> {
    let digest = statement_digest(&[0; 32], &[0; 32], &parts.statement);
    let (public, witness) = (parts.public(), parts.witness());
    let mut p = jt::prover(&digest);
    let proof = frontend::prove(&mut p, &public, &witness).map_err(|e| format!("frontend::prove: {e:?}"))?;
    let lanes = (frontend::has_m_lane(&parts.params), frontend::has_trees_m_lane(&parts.params));
    if (proof.m_lane.is_some(), proof.trees_m_lane.is_some()) != lanes {
        return Err(format!("the prover's lanes: ({}, {}), the parameters': {lanes:?}", proof.m_lane.is_some(), proof.trees_m_lane.is_some()));
    }
    let sections = proof.lane_sections();
    let mut v = Recorder::new(jt::verifier(&digest, p.narg()));
    let open = |lane: frontend::Lane, sigma: &[u8; 64]| {
        Recorder::new(match lane {
            frontend::Lane::M => jt::m_lane_verifier(sigma, sections.m.unwrap_or_default()),
            frontend::Lane::TreesM => jt::trees_m_lane_verifier(sigma, sections.trees_m.unwrap_or_default()),
        })
    };
    let close = |_: frontend::Lane, recorder: Recorder<jt::V<jt::VerifierState<'_>>>| {
        let (inner, draws) = recorder.into_parts();
        inner.finish()?;
        Ok(draws)
    };
    let (verified, recorded) = frontend::verify_with(&mut v, &public, open, close).map_err(|e| format!("frontend::verify: {e:?}"))?;
    if verified != proof.claims {
        return Err("the verifier's slot claims are not the prover's".into());
    }
    let (inner, main) = v.into_parts();
    inner.finish().map_err(|e| format!("the verifier left NARG bytes: {e:?}"))?;
    if (recorded.m.is_some(), recorded.trees_m.is_some()) != lanes {
        return Err("the verifier's lanes are not the prover's".into());
    }
    Ok(Recording { main, m_lane: recorded.m, trees_m_lane: recorded.trees_m })
}
