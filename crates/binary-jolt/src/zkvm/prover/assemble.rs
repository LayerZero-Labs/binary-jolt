//! Prepare the public inputs and witness from a guest ELF, its memory configuration, and a fixture.

use super::advice::{d_u_byte, AdvicePublic, AdviceWitness};
use super::circuit::CircuitsJ;
use super::exec::{CycleJ, RunJ, WindowRam};
use crate::subprotocols::router::rows::FetchTable;
pub use super::honest::RunFacts;
use super::honest::{entry_ram, run_with_trace, Setup};
use super::keygen::{program_key, program_key_committed, program_record_with, runtime_bytes, KeygenOptions};
use super::params::{Backend, ProgramKey, ProgramMode, ProgramRecord, ProofParams};
use super::program_slot::{image_and_ram_w, CommittedProgram, ProgramPublic, ProgramWitness};
use super::table::TableJ;
use super::ram::{RamPublic, RamWitness};
use super::slots::{SlotLayout, SlotWitness};
use super::templates::TemplateProvider;
use super::inputs::ProverInputs;
use super::trace::{planes, CpuWitness, TraceInputsJ, TraceJ};
use crate::zkvm::jolt_eei::layout::MemConfig;
use crate::zkvm::jolt_eei::Fixture;
use crate::subprotocols::mtable::pairs::{self, MRecord, PairTable};
use crate::subprotocols::mtable::{self, honest_row, prefix, MRow, MTable};
use crate::pcs::Pcs;
use crate::zkvm::rom::MOp;
use crate::zkvm::statement::JoltStatement;
use crate::zkvm::prover::RAM_START;
use crate::zkvm::witness::{DenseBuilder, Planes};

fn s<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

/// The Jolt parts of `elf` run on `fixture` (full mode, no trusted advice), with `providers`' templates, under
/// backend `B` (its Jolt byte in the parameter set), and the facts of the honest run (its cycles are freed).
pub fn parts_from_elf<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
) -> Result<(ProverInputs, RunFacts), String> {
    let (parts, facts, _) = Preprocessed::<B>::full(elf, config, providers)?.parts(fixture)?;
    Ok((parts, facts))
}

/// [`parts_from_elf`] from the stored run (the assembly before G5's M4, the oracle of the streamed one), which it also
/// returns with its cycles, for the tests that read them (128 B per cycle kept).
#[cfg(test)]
pub fn parts_and_run_from_elf<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
) -> Result<(ProverInputs, RunFacts, RunJ), String> {
    let (parts, facts, run, _) = Preprocessed::<B>::full(elf, config, providers)?.assemble(fixture, true)?;
    Ok((parts, facts, run.ok_or("the run was not kept")?))
}

/// [`parts_from_elf`] with the parameter set's ℓ instead of the honest one (tests: an M table of 2^ℓ padding rows on a
/// run without M cycles, which J2.3 admits; or no M table on a run with M cycles, which the assembly refuses).
#[cfg(test)]
pub fn parts_from_elf_with_l<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
    l: usize,
    stored: bool,
) -> Result<(ProverInputs, RunFacts), String> {
    let pre = Preprocessed::<B>::full(elf, config, providers)?;
    let (parts, facts, _) = crate::runtime::workers::install("prover::assemble::parts_from_elf_with_l", move || {
        let Preprocessed { record, key, table, committed } = pre;
        parts_of::<B>(&record, key, table, fixture, committed.as_ref(), stored, Some(l))
    })?;
    Ok((parts, facts))
}

/// [`parts_from_elf`] in committed-program mode (J9.3 mode 1): the key with C_P under `B` (key
/// generation in `env`, [`program_key_committed`]), the program part's committed term (u_q sent, Prog's claims on the
/// program slot), the witness's Prog, and the program slot first in the layout with Prog's carriers at its committed
/// size. Also returns the facts of the honest run (its cycles are freed) and the committed program, whose
/// precommitment is the program slot's entry of `e2e::prove`'s list (C_P first, in layout order).
pub fn parts_from_elf_committed<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
    env: &crate::pcs::KeyEnv,
) -> Result<(ProverInputs, RunFacts, CommittedProgram<B>), String> {
    let (parts, facts, committed) = Preprocessed::<B>::committed(elf, config, providers, env)?.parts(fixture)?;
    Ok((parts, facts, committed.ok_or("committed mode without its committed program")?))
}

/// A program's preprocessing, once per program and before any input: its record, its key and its table, with C_P
/// under `B` in committed mode ([`program_key_committed`]). [`Preprocessed::parts`] then assembles the parts of a run;
/// [`parts_from_elf`] and [`parts_from_elf_committed`] are the two in turn, and a driver that times the preprocessing
/// apart from the run calls them itself. No proof reads how the parts were reached.
pub struct Preprocessed<B: Pcs> {
    record: ProgramRecord,
    key: ProgramKey,
    table: TableJ,
    committed: Option<CommittedProgram<B>>,
}

impl<B: Pcs> Preprocessed<B> {
    /// Full-program mode (J9.3 mode 0): the key and table from every provider's templates.
    pub fn full(elf: &[u8], config: MemConfig, providers: &[&dyn TemplateProvider]) -> Result<Self, String> {
        // On the prover's rayon pool ([`crate::runtime::workers`]): the program record and key.
        crate::runtime::workers::install("prover::assemble::Preprocessed::full", || {
            let keygen = KeygenOptions { mode: Some(ProgramMode::Full), n_max: None };
            let record = program_record_with(elf, config, &keygen).map_err(s("program record"))?;
            let (key, table) = program_key(&record, providers).map_err(s("program key"))?;
            Ok(Preprocessed { record, key, table, committed: None })
        })
    }

    /// Committed-program mode (J9.3 mode 1): the key with C_P under `B`, key generation in `env`.
    pub fn committed(elf: &[u8], config: MemConfig, providers: &[&dyn TemplateProvider], env: &crate::pcs::KeyEnv) -> Result<Self, String> {
        // On the prover's rayon pool ([`crate::runtime::workers`]): the program record and the key with C_P.
        crate::runtime::workers::install("prover::assemble::Preprocessed::committed", || {
            let keygen = KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None };
            let record = program_record_with(elf, config, &keygen).map_err(s("program record"))?;
            let (key, table, committed) = program_key_committed::<B>(&record, providers, env).map_err(s("program key"))?;
            Ok(Preprocessed { record, key, table, committed: Some(committed) })
        })
    }

    /// The parts of the program's run on `fixture`, the run's facts and, in committed mode, the committed program,
    /// whose precommitment is the program slot's entry of `e2e::prove`'s list.
    pub fn parts(self, fixture: &Fixture) -> Result<(ProverInputs, RunFacts, Option<CommittedProgram<B>>), String> {
        let (parts, facts, _, committed) = self.assemble(fixture, false)?;
        Ok((parts, facts, committed))
    }

    fn assemble(self, fixture: &Fixture, stored: bool) -> Result<(ProverInputs, RunFacts, Option<RunJ>, Option<CommittedProgram<B>>), String> {
        // On the prover's rayon pool ([`crate::runtime::workers`]): the honest run and the planes.
        crate::runtime::workers::install("prover::assemble::Preprocessed::assemble", || {
            let Preprocessed { record, key, table, committed } = self;
            let (parts, facts, run) = parts_of::<B>(&record, key, table, fixture, committed.as_ref(), stored, None)?;
            Ok((parts, facts, run, committed))
        })
    }
}

/// Build the parts of a record's run under its key and table. `committed` supplies the program slot.
/// Jolt executes the guest once. A first pass over its trace gives n, L, ℓ, d_U and the outputs. A second pass
/// expands the same recorded instructions into the sized witness
/// ([`RunWitnessBuilder`]). `stored` builds from the stored run instead and returns it (the tests' oracle). `l`, when
/// given, replaces the honest ℓ in both passes' facts (tests only; `None` in every prover path), with ℓ_g following it:
/// `NO_TABLE` without an M table, else the honest ℓ_g and at least `L_G_MIN` (a table of padding rows only).
fn parts_of<B: Pcs>(
    record: &ProgramRecord,
    key: ProgramKey,
    table: TableJ,
    fixture: &Fixture,
    committed: Option<&CommittedProgram<B>>,
    stored: bool,
    l: Option<usize>,
) -> Result<(ProverInputs, RunFacts, Option<RunJ>), String> {
    let with_l = |f: RunFacts| match l {
        None => f,
        Some(l) => RunFacts { l, l_g: if l == mtable::NO_TABLE { mtable::NO_TABLE } else { f.l_g.max(mtable::L_G_MIN) }, ..f },
    };
    let backend = Backend::of(B::ID);
    let layout = &record.layout;
    let text = (record.image.text_start, record.image.text_end);
    let (setup, largest_window) = Setup::of(record, &table, key.n_max).map_err(s("L bounds"))?;
    let regions = |panic| super::ram::masks::Masks::new(&largest_window, panic);
    // Measurement scopes (`crate::runtime::measure`; nothing when off): the witness's phases, by time and memory.
    let m = crate::runtime::measure::scope("parts.honest_run", None);
    let trace = super::guest_trace::GuestTrace::generate(record, fixture, &table, 1usize << key.n_max)?;
    let (facts, run) = if stored {
        let (facts, run) = super::honest::collect_run(&setup, &table, regions, fixture, Some(&mut trace.reader())).map_err(s("honest run"))?;
        (with_l(facts), Some(run))
    } else {
        // The first pass: the facts only.
        (with_l(run_with_trace(&setup, &table, regions, fixture, Some(&mut trace.reader()), |_| {}).map_err(s("honest run"))?), None)
    };
    m.end(None);
    trace.check_outcome(&facts)?;
    let statement = JoltStatement {
        inputs: fixture.input.clone(),
        outputs: facts.outputs.clone(),
        panic: facts.panic,
        trusted_advice: None,
        d_u: facts.d_u.map(|d| d as u8),
    };
    let params = ProofParams {
        n: facts.n,
        l_ram: facts.l_ram,
        l: facts.l,
        lp: facts.lp,
        l_g: facts.l_g,
        bitz: crate::subprotocols::bitz::Profile::SHIPPED,
        a_mode: 1,
        backend,
    };
    key.check_proof(&params, &statement).map_err(s("proof parameters"))?;
    let circuits = CircuitsJ::new(facts.n, facts.l_ram, table.w_pc(), table.ops, facts.l != mtable::NO_TABLE).map_err(s("circuits"))?;
    let ram = RamPublic::new(layout, text, facts.l_ram, &statement).map_err(s("RAM public"))?;
    let entry = entry_ram(&record.image.loaded, layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, facts.l_ram);
    // The CPU, M and RAM witnesses are built in one pass (the second run), so they share one scope.
    let m = crate::runtime::measure::scope("parts.witness", None);
    let RunWitness { cpu, mplanes, tau, pair, ram_w } = match &run {
        Some(run) => RunWitness::of_cycles(&circuits, &table, &run.cycles, facts.l, facts.lp, facts.l_g, &entry)?,
        None => {
            // Replay the recorded guest trace into the sized witness builder.
            let built = RunWitnessBuilder::new(&circuits, &table, facts.n, facts.l, facts.lp, facts.l_g);
            let mut replay = trace.reader();
            let (again, built) = pipelined(built, |sink| run_with_trace(&setup, &table, regions, fixture, Some(&mut replay), sink));
            // Both passes are done: free the recorded trace before the witness planes are finished.
            drop(trace);
            let again = with_l(again.map_err(s("honest run (witness pass)"))?);
            if again != facts {
                return Err(format!("the witness pass's run differs from the first: {again:?}, not {facts:?}"));
            }
            built.finish(&entry)?
        }
    };
    m.end(None);
    let advice = AdvicePublic::new(&record.config, facts.l_ram, d_u_byte(statement.d_u), false).map_err(s("advice public"))?;
    let advice_w = AdviceWitness { untrusted: fixture.untrusted_advice.clone(), trusted: Vec::new() };
    let program = match committed {
        None => {
            let words = super::ram::le_words(&runtime_bytes(record));
            let ram_w_index = (RAM_START - layout.io_start()) / 8;
            ProgramPublic::full(&words, ram_w_index, facts.l_ram, table.w_f).map_err(s("program public"))?
        }
        // J9.5: the verifier's block from the key's program_size (N = ⌈program_size/8⌉ doublewords at k_ram).
        Some(_) => {
            let (words, ram_w_index) = image_and_ram_w(&record.image, layout);
            ProgramPublic::committed(words.len() as u64, ram_w_index, facts.l_ram, table.w_f).map_err(s("program public"))?
        }
    };
    let slots = SlotLayout::for_program::<B>(&key, &params, &statement).map_err(s("slot layout"))?;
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
        pair,
        ram_w,
        advice_w,
        program_w: match committed {
            None => ProgramWitness::none(),
            Some(c) => ProgramWitness { slot: Some(c.slot.clone()) },
        },
        slots_w: SlotWitness { words: Vec::new(), program: None, trusted: None },
    };
    // G packed in GLayout::new's order (`SlotWitness::for_program`, P.T from the pair witness); no U without untrusted
    // advice.
    let u: Option<Vec<u64>> = match parts.statement.d_u {
        Some(d) => Some(
            super::advice::UntrustedAdvice::new(&fixture.untrusted_advice, d).map_err(s("untrusted advice"))?.words().to_vec(),
        ),
        None => None,
    };
    let m = crate::runtime::measure::scope("parts.g_pack", None);
    let mut slots_w = SlotWitness::for_program(&parts.slots.g, &parts.circuits, &parts.cpu, &parts.witness().m, u.as_deref());
    // The program slot's carriers as committed (J10.4: Prog, zero above its 2^n_P bits, at 2^c_P carriers).
    slots_w.program = committed.map(|c| c.slot.committed_carriers(c.log_carriers));
    parts.slots_w = slots_w;
    m.end(None);
    Ok((parts, facts, run))
}

/// The witness parts that read the run's cycles: the CPU witness (planes and trace columns), the single M table's
/// planes and τ, the pair table's τ′ and planes (design C, with ℓ′), and RAM's witness.
struct RunWitness {
    cpu: CpuWitness,
    mplanes: Planes,
    tau: Vec<u32>,
    pair: Option<(Vec<u32>, Planes)>,
    ram_w: RamWitness,
}

/// τ′ and the planes of a pair table.
fn pair_witness(table: PairTable) -> (Vec<u32>, Planes) {
    let planes = table.planes();
    (table.tau, planes)
}

impl RunWitness {
    /// From the stored run: mcov with the M tables' coverage (so the CPU's coverage is the multiset of τ and τ′), the
    /// planes, the trace columns, the M tables and RAM's witness. Without a pair table (ℓ′ = `NO_TABLE`): [`m_coverage`]
    /// and [`m_witness`]. With one: the M cycles split by [`pairs::split`], the singles' τ in [`prefix::order`] padded
    /// with T − 1 to 2^ℓ rows and mcov = mcov(τ) ⊕ mcov(τ′), which is the unpaired coverage (every M cycle once, T − 1
    /// with the same padding parity).
    #[allow(clippy::too_many_arguments)]
    fn of_cycles<T: FetchTable + ?Sized>(
        circuits: &CircuitsJ,
        table: &T,
        cycles: &[CycleJ],
        l: usize,
        lp: usize,
        l_g: usize,
        entry: &WindowRam,
    ) -> Result<RunWitness, String> {
        if lp == mtable::NO_TABLE {
            let mcov = m_coverage(cycles, l)?;
            let cpu = CpuWitness::new(planes(&circuits.cpu, cycles, table, Some(&mcov)), TraceJ::new(cycles));
            let (mplanes, tau) = m_witness(circuits, &cpu.planes(), cycles, l, l_g)?;
            return Ok(RunWitness { cpu, mplanes, tau, pair: None, ram_w: ram_witness(cycles, entry) });
        }
        let t_len = cycles.len();
        let recs = pairs::records_of(cycles);
        let (tau, _, pair) = pairs::split(&recs, &recs, lp, l, t_len)?;
        let pair = pair.ok_or("a pair table without its pairs")?;
        if l == mtable::NO_TABLE {
            return Err("a pair table without an M table".into());
        }
        let (order, _) = prefix::order(tau.len(), |j| prefix::is_general_mop(cycles[tau[j] as usize].mop));
        let mut tau = prefix::permute(&tau, &order);
        tau.resize(1 << l, (t_len - 1) as u32);
        let mut mcov = mtable::mcov_of(&tau, t_len);
        mcov.iter_mut().zip(&pair.mcov).for_each(|(a, b)| *a ^= b);
        debug_assert_eq!(mcov, m_coverage(cycles, mtable::L_MIN.max(recs.len().next_power_of_two().trailing_zeros() as usize))?, "the unpaired coverage");
        let cpu = CpuWitness::new(planes(&circuits.cpu, cycles, table, Some(&mcov)), TraceJ::new(cycles));
        let m = m_table_of(circuits, &cpu.planes(), tau, l_g, |_, t| cycles[t])?;
        Ok(RunWitness { cpu, mplanes: m.planes(&circuits.m), tau: m.tau, pair: Some(pair_witness(pair)), ram_w: ram_witness(cycles, entry) })
    }
}

/// Cycles per block of [`RunWitnessBuilder`]: 2^18 (32 MiB of cycles) fill 4,096 chunks of the planes in parallel; a
/// run of fewer than 8 such blocks takes 8 smaller ones (of whole chunks), so every run crosses block boundaries.
const BLOCK: usize = 1 << 18;

/// Cycles per hand-off of [`pipelined`] (2 MiB), and the hand-offs in flight: two blocks' worth, so the executor keeps
/// running while the builder flushes a block.
const HANDOFF: usize = 1 << 14;
/// The stack of [`pipelined`]'s executor thread: the prover pool's workers' ([`crate::runtime::workers::WORKER_STACK_BYTES`]).
const EXECUTOR_STACK_BYTES: usize = crate::runtime::workers::WORKER_STACK_BYTES;
const IN_FLIGHT: usize = 2 * BLOCK / HANDOFF;

/// The witness pass pipelined: `run`, the executor, executes on a scoped std thread, off the prover's pool (its only
/// rayon work, the pairing at the run's end (`mtable::pairs::choose`), runs on rayon's global pool), and its sink hands
/// the cycles, [`HANDOFF`] at a time, to `built` on the calling thread, which pushes them and flushes its blocks (rayon
/// joins on the caller's pool, the prover's pool under `workers::install`).
/// The builder waits only on that channel, fed by a thread outside the pool, so nothing on a pool waits on work queued
/// to the same pool (the `workers` rule), with one worker or many. The builder sees the same cycles in the same order
/// as a direct sink; the hand-off buffers go back to the executor for reuse. A panic on either side ends the other
/// (its channel end drops) and is raised again here.
fn pipelined<'a, T: FetchTable + ?Sized + Sync, E: Send>(
    mut built: RunWitnessBuilder<'a, T>,
    run: impl FnOnce(&mut dyn FnMut(CycleJ)) -> E + Send,
) -> (E, RunWitnessBuilder<'a, T>) {
    use std::sync::mpsc;
    std::thread::scope(|scope| {
        let (full_tx, full_rx) = mpsc::sync_channel::<Vec<CycleJ>>(IN_FLIGHT);
        let (empty_tx, empty_rx) = mpsc::channel::<Vec<CycleJ>>();
        // The executor's own stack: 64 MiB, as the prover pool's workers have (the inline advice builders run on
        // it); it costs address space, not memory.
        let executor = std::thread::Builder::new().stack_size(EXECUTOR_STACK_BYTES).spawn_scoped(scope, move || {
            let mut handoff = Vec::with_capacity(HANDOFF);
            let out = run(&mut |c| {
                handoff.push(c);
                if handoff.len() == HANDOFF {
                    let next = empty_rx.try_recv().unwrap_or_else(|_| Vec::with_capacity(HANDOFF));
                    // A send fails only after the builder stopped, by a panic, which unwinds through the scope.
                    let _ = full_tx.send(std::mem::replace(&mut handoff, next));
                }
            });
            let _ = full_tx.send(handoff);
            out
        });
        let executor = executor.expect("the executor's thread");
        for mut cycles in full_rx {
            cycles.drain(..).for_each(|c| built.push(c));
            let _ = empty_tx.send(cycles);
        }
        (executor.join().unwrap_or_else(|p| std::panic::resume_unwind(p)), built)
    })
}

/// [`RunWitness::of_cycles`] as the run streams, without the run: each cycle's M-row bookkeeping as it
/// arrives; the planes ([`DenseBuilder`], each 64-cycle chunk filled as `witness::generate` fills it) and the trace and
/// RAM columns a block of cycles at a time, in parallel; mcov's bit at T − 1 (the M table's padding parity) and
/// the M table at the end, from the M cycles kept (the rows read nothing else of the run). The same parts as from the
/// stored run.
struct RunWitnessBuilder<'a, T: FetchTable + ?Sized> {
    circuits: &'a CircuitsJ,
    table: &'a T,
    n: usize,
    l: usize,
    lp: usize,
    l_g: usize,
    planes: DenseBuilder,
    /// The cycles not yet in the planes (at most `block_len`); `seen` cycles so far.
    block_len: usize,
    block: Vec<CycleJ>,
    seen: usize,
    mcov: Vec<u64>,
    fetch: Vec<u32>,
    ramrv: Vec<u64>,
    ramaddr: Vec<u32>,
    inc_ram: Vec<u64>,
    inc_reg: Vec<u64>,
    ports: Vec<u32>,
    addr: Vec<u32>,
    acc_ld: Vec<bool>,
    acc_st: Vec<bool>,
    /// τ's M cycles (ascending as they arrive, in [`prefix::order`] after [`Self::finish`]) and those cycles; the last
    /// cycle (τ's padding repeats it).
    tau: Vec<u32>,
    m_cycles: Vec<CycleJ>,
    last: Option<CycleJ>,
}

/// The trace and RAM columns' slices of one block of the streamed run.
type BlockColumns<'c> =
    (&'c mut [u32], &'c mut [u64], &'c mut [u32], &'c mut [u64], &'c mut [u64], &'c mut [u32], &'c mut [u32], &'c mut [bool], &'c mut [bool]);

/// A block's per-cycle column values, as TraceJ::new (fetch = pc_F, ramrv, ramaddr, Inc_ram, Inc_reg, the ports) and
/// ram_witness (the access address, acc_ld, acc_st) compute them, in parallel over runs of cycles.
fn fill_columns(block: &[CycleJ], columns: BlockColumns<'_>) {
    use rayon::prelude::*;
    const RUN: usize = 1 << 12;
    let (fetch, ramrv, ramaddr, inc_ram, inc_reg, ports, addr, acc_ld, acc_st) = columns;
    block
        .par_chunks(RUN)
        .zip(fetch.par_chunks_mut(RUN))
        .zip(ramrv.par_chunks_mut(RUN))
        .zip(ramaddr.par_chunks_mut(RUN))
        .zip(inc_ram.par_chunks_mut(RUN))
        .zip(inc_reg.par_chunks_mut(RUN))
        .zip(ports.par_chunks_mut(RUN))
        .zip(addr.par_chunks_mut(RUN))
        .zip(acc_ld.par_chunks_mut(RUN))
        .zip(acc_st.par_chunks_mut(RUN))
        .for_each(|(((((((((cs, fe), rv), ra), ir), ig), po), ad), ld), st)| {
            for (i, c) in cs.iter().enumerate() {
                fe[i] = u32::try_from(c.pc_f).expect("pc_F below 2^30");
                rv[i] = c.ramrv;
                ra[i] = u32::try_from(c.ramaddr).expect("a window index below 2^32");
                ir[i] = c.inc_ram;
                ig[i] = c.inc_reg;
                po[i] = c.ra1 as u32 | (c.ra2 as u32) << 8 | (c.wa as u32) << 16;
                ad[i] = if c.memory_access { c.ramaddr as u32 } else { 0 };
                ld[i] = c.memory_access && c.ld;
                st[i] = c.memory_access && c.store;
            }
        });
}

impl<'a, T: FetchTable + ?Sized> RunWitnessBuilder<'a, T> {
    fn new(circuits: &'a CircuitsJ, table: &'a T, n: usize, l: usize, lp: usize, l_g: usize) -> Self {
        let t = 1usize << n;
        let block_len = BLOCK.min(t / 8).max(64);
        RunWitnessBuilder {
            circuits,
            table,
            n,
            l,
            lp,
            l_g,
            planes: DenseBuilder::new(&circuits.cpu, t),
            block_len,
            block: Vec::with_capacity(block_len),
            seen: 0,
            mcov: vec![0; t.div_ceil(64)],
            fetch: vec![0; t],
            ramrv: vec![0; t],
            ramaddr: vec![0; t],
            inc_ram: vec![0; t],
            inc_reg: vec![0; t],
            ports: vec![0; t],
            addr: vec![0; t],
            acc_ld: vec![false; t],
            acc_st: vec![false; t],
            tau: Vec::new(),
            m_cycles: Vec::new(),
            last: None,
        }
    }

    /// The next cycle of the padded run. A full block goes to the planes unless it holds the last cycle, whose mcov bit
    /// waits for [`Self::finish`].
    fn push(&mut self, c: CycleJ) {
        let t = self.seen;
        self.seen += 1;
        if c.mop != 0 {
            self.tau.push(t as u32);
            self.m_cycles.push(c);
            self.mcov[t / 64] |= 1 << (t % 64);
        }
        self.last = Some(c);
        self.block.push(c);
        if self.block.len() == self.block_len && self.seen < 1 << self.n {
            self.flush();
        }
    }

    /// The block into the planes (its chunks, with their mcov words) and into the trace and RAM columns (TraceJ::new's
    /// and ram_witness's per-cycle values at the block's indices), all in parallel.
    fn flush(&mut self) {
        let first = self.seen - self.block.len();
        debug_assert!(first.is_multiple_of(64) && self.block.len().is_multiple_of(64), "blocks of whole chunks");
        let r = first..first + self.block.len();
        let block = &self.block;
        let mcov = &self.mcov[first / 64..(first + block.len()) / 64];
        let src = TraceInputsJ::new(&self.circuits.cpu, block, self.table).with_mcov(mcov);
        let (cpu, planes) = (&self.circuits.cpu, &mut self.planes);
        let columns = (
            &mut self.fetch[r.clone()],
            &mut self.ramrv[r.clone()],
            &mut self.ramaddr[r.clone()],
            &mut self.inc_ram[r.clone()],
            &mut self.inc_reg[r.clone()],
            &mut self.ports[r.clone()],
            &mut self.addr[r.clone()],
            &mut self.acc_ld[r.clone()],
            &mut self.acc_st[r],
        );
        rayon::join(|| planes.push(cpu, &src, block.len() / 64), || fill_columns(block, columns));
        self.block.clear();
    }

    /// τ and mcov as [`m_rows`] gives them (refusing what it refuses), the last block, the M tables and the parts. With
    /// a pair table (ℓ′) the M cycles are first split by [`pairs::split`]: the single table takes the singles (τ and
    /// their own cycles). mcov needs no change: each paired cycle is covered once by the pair table (pair 0's extra
    /// copies are even in number) and each single once by the single table, and the padding parity at T − 1 is
    /// (2^ℓ − singles) mod 2 = (2^ℓ0 − count) mod 2, as both capacities are even and singles = count − 2·pairs. The
    /// singles are then put in [`prefix::order`], τ and their cycles by the same permutation (row j reads the cycle
    /// kept at j and the CPU carries at τ(j)), as the stored run orders τ.
    fn finish(mut self, entry: &WindowRam) -> Result<RunWitness, String> {
        let t_len = 1usize << self.n;
        if self.seen != t_len {
            return Err(format!("the run streamed {} cycles, not 2^{}", self.seen, self.n));
        }
        let mut pair = None;
        if self.l == mtable::NO_TABLE {
            if !self.tau.is_empty() {
                return Err("M cycles without an M table".into());
            }
        } else {
            if self.lp != mtable::NO_TABLE {
                use rayon::prelude::*;
                let count = self.tau.len();
                let recs: Vec<MRecord> = self
                    .tau
                    .par_iter()
                    .zip(self.m_cycles.par_iter())
                    .map(|(&t, c)| MRecord { t, mop: c.mop, rv1: c.rv1, rv2: c.rv2 })
                    .collect();
                let (tau, cycles, table) = pairs::split(&recs, &self.m_cycles, self.lp, self.l, t_len)?;
                debug_assert_eq!(((1usize << self.l) - tau.len()) % 2, count % 2, "the padding parity at T − 1 is the unpaired one");
                (self.tau, self.m_cycles, pair) = (tau, cycles, table.map(pair_witness));
            }
            if self.tau.len() > 1 << self.l {
                return Err("more M cycles than M rows".into());
            }
            let (order, _) = prefix::order(self.tau.len(), |j| prefix::is_general_mop(self.m_cycles[j].mop));
            (self.tau, self.m_cycles) = (prefix::permute(&self.tau, &order), prefix::permute(&self.m_cycles, &order));
            // τ's padding repeats the last cycle: its mcov bit is the parity of its occurrences in τ.
            let padding = (1usize << self.l) - self.tau.len();
            self.mcov[(t_len - 1) / 64] ^= ((padding % 2) as u64) << ((t_len - 1) % 64);
            self.tau.resize(1 << self.l, (t_len - 1) as u32);
        }
        self.flush();
        let RunWitnessBuilder { circuits, n, l_g, planes, fetch, ramrv, ramaddr, inc_ram, inc_reg, ports, addr, acc_ld, acc_st, tau, m_cycles, last, .. } =
            self;
        let ram_w = RamWitness { addr, inc: inc_ram.clone(), acc_ld, acc_st, m0: entry.nonzero() };
        let cpu = CpuWitness::new(planes.finish(), TraceJ::from_columns(n, fetch, ramrv, ramaddr, inc_ram, inc_reg, ports));
        let last = last.ok_or("an empty run")?;
        let m = m_table_of(circuits, &cpu.planes(), tau, l_g, |j, _| m_cycles.get(j).copied().unwrap_or(last))?;
        Ok(RunWitness { cpu, mplanes: m.planes(&circuits.m), tau: m.tau, pair, ram_w })
    }
}

/// The Jolt M table (J4.0's M block on Jolt): one row per M cycle, the general ones first ([`prefix::order`], J2.3),
/// padded with the last cycle's row (M4, as the RV64IMAC protocol's `MTable::honest_cycles`), ports as the RV64IMAC protocol's M2 (x = rv2 = reg[rs1], y = rv1 = reg[rs2]) and cc read
/// from the CPU planes' `direct.rest0` (the shared adder's carries, the column the M Router links). No table (ℓ =
/// `NO_TABLE`) without M operations. Unpaired only: a witness with a pair table (ℓ′) comes from [`RunWitness`], which
/// splits the M cycles between the two tables. A general row beyond the prefix of 2^ℓ_g rows is refused.
pub fn m_witness(circuits: &CircuitsJ, cpu: &Planes, cycles: &[CycleJ], l: usize, l_g: usize) -> Result<(Planes, Vec<u32>), String> {
    let table = m_table(circuits, cpu, cycles, l, l_g)?;
    Ok((table.planes(&circuits.m), table.tau))
}

/// The Jolt M table of [`m_witness`].
pub fn m_table(circuits: &CircuitsJ, cpu: &Planes, cycles: &[CycleJ], l: usize, l_g: usize) -> Result<MTable, String> {
    let (tau, _) = m_rows(cycles, l)?;
    m_table_of(circuits, cpu, tau, l_g, |_, t| cycles[t])
}

/// The M table of τ ([`m_rows`]'s), its row j from `cycle(j, τ(j))`, the cycle at τ(j) (the
/// streamed witness keeps the M cycles only). Refused when a row from 2^ℓ_g on needs R or a carry chain
/// ([`prefix::check_prefix`], in release builds too: the prefix G commits would not hold the table).
fn m_table_of(circuits: &CircuitsJ, cpu: &Planes, tau: Vec<u32>, l_g: usize, cycle: impl Fn(usize, usize) -> CycleJ + Sync) -> Result<MTable, String> {
    use rayon::prelude::*;
    // D.rest0's bit j is at z = base + j (the M Router's `source_blocks` reads it there). A block's `columns` are the
    // generator's wire ids, not z positions: planes are indexed by z (`Circuit::parse` maps wires through column_to_z).
    let rest0 = circuits.cpu.blocks.iter().find(|b| b.name == "direct.rest0").ok_or("the kind-1 CPU circuit has no direct.rest0 block")?;
    if rest0.size != 64 {
        return Err(format!("direct.rest0 has {} columns, not 64", rest0.size));
    }
    let base = rest0.base;
    let cc = |t: usize| (0..64).fold(0u64, |a, j| a | ((cpu.word(base + j, t / 64) >> (t % 64)) & 1) << j);
    let row = |j: usize, t: usize| {
        let c = cycle(j, t);
        match MOp::from_mop(c.mop) {
            Some(op) => honest_row(op, c.rv2, c.rv1, c.wv, cc(t), t as u32),
            None => MRow { x: c.rv2, y: c.rv1, w: c.wv, cc: cc(t), k: c.mop, t: t as u32, ..MRow::default() },
        }
    };
    let rows: Vec<MRow> = tau.par_iter().enumerate().map(|(j, &t)| row(j, t as usize)).collect();
    prefix::check_prefix(&rows, l_g)?;
    Ok(MTable { tau, rows })
}

/// The Jolt M table's τ (M4 with this frontend's row order, J2.3: the general M cycles ascending, then the simple
/// ones ascending ([`prefix::order`]), padded with the last cycle to 2^ℓ rows; empty without a table) and its coverage
/// mcov(t) = the parity of #{j : τ(j) = t}: 1 on the M cycles and, when the padding rows are odd in number, on the
/// last cycle too (they repeat its row). mcov does not depend on the order.
fn m_rows(cycles: &[CycleJ], l: usize) -> Result<(Vec<u32>, Vec<u64>), String> {
    let t_len = cycles.len();
    let ascending: Vec<u32> = (0..t_len).filter(|&t| cycles[t].mop != 0).map(|t| t as u32).collect();
    let (order, _) = prefix::order(ascending.len(), |j| prefix::is_general_mop(cycles[ascending[j] as usize].mop));
    let mut tau = prefix::permute(&ascending, &order);
    if l == mtable::NO_TABLE {
        if !tau.is_empty() {
            return Err("M cycles without an M table".into());
        }
        return Ok((tau, vec![0; t_len.div_ceil(64)]));
    }
    if tau.len() > 1 << l {
        return Err("more M cycles than M rows".into());
    }
    tau.resize(1 << l, (t_len - 1) as u32);
    let mcov = mtable::mcov_of(&tau, t_len);
    Ok((tau, mcov))
}

/// The CPU's mcov column for the M table of ℓ (the one the M Router links to τ): [`m_rows`]' coverage, not the M
/// cycles' bits alone, which miss the padding rows' parity at the last cycle (`trace::mcov_bits`).
pub fn m_coverage(cycles: &[CycleJ], l: usize) -> Result<Vec<u64>, String> {
    Ok(m_rows(cycles, l)?.1)
}

/// RAM Twist kind 1's prover columns from the run (`RamWitness`): ramaddr on an access cycle (0 otherwise),
/// Inc_ram, acc_ld = memory_access·rom.ld and acc_st = memory_access·store (J6.3), and M0's nonzero words at the
/// entry state.
pub fn ram_witness(cycles: &[CycleJ], entry: &WindowRam) -> RamWitness {
    RamWitness {
        addr: cycles.iter().map(|c| if c.memory_access { c.ramaddr as u32 } else { 0 }).collect(),
        inc: cycles.iter().map(|c| c.inc_ram).collect(),
        acc_ld: cycles.iter().map(|c| c.memory_access && c.ld).collect(),
        acc_st: cycles.iter().map(|c| c.memory_access && c.store).collect(),
        m0: entry.nonzero(),
    }
}

#[cfg(all(test, feature = "pcs-whir"))]
mod pair_tests;

#[cfg(all(test, feature = "pcs-whir"))]
mod no_table_tests;

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;

    use crate::zkvm::prover::{frontend, templates::STANDARD_PROVIDERS, types::PublicJ};

    #[test]
    fn fibonacci_frontend_rejects_tampered_program() {
        let (elf, config, fixture) = crate::zkvm::prover::testkit::corpus_guest("fibonacci");
        let (parts, _, run) = parts_and_run_from_elf::<crate::pcs::hash::DefaultHash>(&elf, config, &fixture, STANDARD_PROVIDERS)
            .expect("assemble Fibonacci");
        let digest = crate::zkvm::statement::statement_digest(&[0; 32], &[0; 32], &parts.statement);
        let mut tr = crate::protocol::jt::prover(&digest);
        let public = parts.public();
        let claims = frontend::prove(&mut tr, &public, &parts.witness()).expect("prove Fibonacci");
        let mut verifier = crate::protocol::jt::verifier(&digest, tr.narg());
        assert_eq!(frontend::verify(&mut verifier, &public).unwrap(), claims);
        verifier.finish().expect("read the whole NARG");

        assert_eq!(parts.key.mode, ProgramMode::Full);
        let table = &parts.table;
        let fetched = table.fetch(run.cycles[0].pc_f);
        let index = table.rows().iter().position(|row| std::ptr::eq(row, fetched)).unwrap();
        let mut rows = table.rows().to_vec();
        rows[index].imm ^= 1;
        let tampered = TableJ::from_rows(table.w_f, rows, table.j_g, table.r_pool);
        let public = PublicJ { table: Some(&tampered), ..public };
        let mut verifier = crate::protocol::jt::verifier(&digest, tr.narg());
        assert!(frontend::verify(&mut verifier, &public).and_then(|_| verifier.finish()).is_err());
    }
}
