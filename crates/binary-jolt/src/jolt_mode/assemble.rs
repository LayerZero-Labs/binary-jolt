//! I1's assembly (docs/j4-implementation-plan.md §3.6): a kind-1 public input and witness ([`Parts`])
//! from an ELF, its `MemoryConfig` and a fixture, in full-program mode: key generation (J4s-2, J4b1's table with
//! every provider), the honest run (J4x), the circuits (J4k), the CPU planes (J4x), the kind-1 M table (J4.0), RAM
//! (J4a), advice (J4c), the program term (J4b2) and the slot layout (J4m). [`prove_stages`] runs the frontend stage by
//! stage and names the first failing stage, the harness I1 reports blockers with.
//!
//! Open gap (a typed error, never a panic): the register Twist kind 1 (J4g + J4x).

use super::advice::{d_u_byte, AdvicePublic, AdviceWitness};
use super::circuit::CircuitsJ;
use super::exec::{CycleJ, RunJ, WindowRam};
use crate::router::kind1::FetchTable;
pub use super::honest::RunFacts;
use super::honest::{entry_ram, run_streamed, run_with, Setup};
use super::keygen::{program_key, program_key_committed, program_record_with, runtime_bytes, KeygenOptions};
use super::params::{Backend, ProgramKey, ProgramMode, ProgramRecord, ProofParams};
use super::program_slot::{image_and_ram_w, CommittedProgram, ProgramPublic, ProgramWitness};
use super::table::TableJ;
use super::ram::{window, RamPublic, RamWitness};
use super::slots::{SlotLayout, SlotWitness};
use super::stage;
use super::templates::TemplateProvider;
use super::testkit::Parts;
use super::trace::{planes, CpuWitness, TraceInputsJ, TraceJ};
use super::types::{Pool, PublicJ, WitnessJ};
use super::ProverJ;
use crate::jolt_eei::layout::MemConfig;
use crate::jolt_eei::Fixture;
use crate::mtable::{self, honest_row, MRow, MTable};
use crate::pcs::{BitClaim, Pcs};
use crate::rom::MOp;
use crate::statement_jolt::JoltStatement;
use crate::jolt_mode::RAM_START;
use crate::witness::{DenseBuilder, Planes};

fn s<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

/// How the parts are assembled, beyond the program and its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartsOptions {
    /// J2's trace digest of the honest run (`RunFacts::digest`): a check against J2, which no proof reads. On by
    /// default (the corpus, W1 and gate drivers compare it, `digest_match_j2`); off is the explicit choice of a timed
    /// proving path (P1), whose facts then carry no digest.
    pub j2_digest: bool,
}

impl Default for PartsOptions {
    fn default() -> Self {
        PartsOptions { j2_digest: true }
    }
}

/// The kind-1 parts of `elf` run on `fixture` (full mode, no trusted advice), with `providers`' templates, under
/// backend `B` (its Jolt-mode byte in the parameter set), and the facts of the honest run (its cycles are freed).
pub fn parts_from_elf<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
) -> Result<(Parts, RunFacts), String> {
    parts_from_elf_with::<B>(elf, config, fixture, providers, PartsOptions::default())
}

/// [`parts_from_elf`] with `opts`.
pub fn parts_from_elf_with<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
    opts: PartsOptions,
) -> Result<(Parts, RunFacts), String> {
    let (parts, facts, _) = Preprocessed::<B>::full(elf, config, providers)?.parts(fixture, opts)?;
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
) -> Result<(Parts, RunFacts, RunJ), String> {
    let (parts, facts, run, _) = Preprocessed::<B>::full(elf, config, providers)?.assemble(fixture, true, PartsOptions::default())?;
    Ok((parts, facts, run.ok_or("the run was not kept")?))
}

/// [`parts_from_elf`] in committed-program mode (J9.3 mode 1; J4b2's I1-02): the key with C_P under `B` (key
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
) -> Result<(Parts, RunFacts, CommittedProgram<B>), String> {
    parts_from_elf_committed_with::<B>(elf, config, fixture, providers, env, PartsOptions::default())
}

/// [`parts_from_elf_committed`] with `opts`.
pub fn parts_from_elf_committed_with<B: Pcs>(
    elf: &[u8],
    config: MemConfig,
    fixture: &Fixture,
    providers: &[&dyn TemplateProvider],
    env: &crate::pcs::KeyEnv,
    opts: PartsOptions,
) -> Result<(Parts, RunFacts, CommittedProgram<B>), String> {
    let (parts, facts, committed) = Preprocessed::<B>::committed(elf, config, providers, env)?.parts(fixture, opts)?;
    Ok((parts, facts, committed.ok_or("committed mode without its committed program")?))
}

/// A program's preprocessing, once per program and before any input: its record, its key and its table, with C_P
/// under `B` in committed mode ([`program_key_committed`]). [`Preprocessed::parts`] then assembles the parts of a run;
/// [`parts_from_elf`] and [`parts_from_elf_committed`] are the two in turn, and a driver that times the preprocessing
/// apart from the run calls them itself (P1). No proof reads how the parts were reached.
pub struct Preprocessed<B: Pcs> {
    record: ProgramRecord,
    key: ProgramKey,
    table: TableJ,
    committed: Option<CommittedProgram<B>>,
}

impl<B: Pcs> Preprocessed<B> {
    /// Full-program mode (J9.3 mode 0): the key and table from every provider's templates.
    pub fn full(elf: &[u8], config: MemConfig, providers: &[&dyn TemplateProvider]) -> Result<Self, String> {
        // On the prover's rayon pool ([`crate::workers`]): the program record and key.
        crate::workers::install("jolt_mode::assemble::Preprocessed::full", || {
            let keygen = KeygenOptions { mode: Some(ProgramMode::Full), n_max: None };
            let record = program_record_with(elf, config, &keygen).map_err(s("program record"))?;
            let (key, table) = program_key(&record, providers).map_err(s("program key"))?;
            Ok(Preprocessed { record, key, table, committed: None })
        })
    }

    /// Committed-program mode (J9.3 mode 1; J4b2's I1-02): the key with C_P under `B`, key generation in `env`.
    pub fn committed(elf: &[u8], config: MemConfig, providers: &[&dyn TemplateProvider], env: &crate::pcs::KeyEnv) -> Result<Self, String> {
        // On the prover's rayon pool ([`crate::workers`]): the program record and the key with C_P.
        crate::workers::install("jolt_mode::assemble::Preprocessed::committed", || {
            let keygen = KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None };
            let record = program_record_with(elf, config, &keygen).map_err(s("program record"))?;
            let (key, table, committed) = program_key_committed::<B>(&record, providers, env).map_err(s("program key"))?;
            Ok(Preprocessed { record, key, table, committed: Some(committed) })
        })
    }

    /// The parts of the program's run on `fixture`, the run's facts and, in committed mode, the committed program,
    /// whose precommitment is the program slot's entry of `e2e::prove`'s list.
    pub fn parts(self, fixture: &Fixture, opts: PartsOptions) -> Result<(Parts, RunFacts, Option<CommittedProgram<B>>), String> {
        let (parts, facts, _, committed) = self.assemble(fixture, false, opts)?;
        Ok((parts, facts, committed))
    }

    fn assemble(self, fixture: &Fixture, stored: bool, opts: PartsOptions) -> Result<(Parts, RunFacts, Option<RunJ>, Option<CommittedProgram<B>>), String> {
        // On the prover's rayon pool ([`crate::workers`]): the honest run and the planes.
        crate::workers::install("jolt_mode::assemble::Preprocessed::assemble", || {
            let Preprocessed { record, key, table, committed } = self;
            let (parts, facts, run) = parts_of::<B>(&record, key, table, fixture, committed.as_ref(), stored, opts)?;
            Ok((parts, facts, run, committed))
        })
    }
}

/// The parts of a record's run under its key and table; `committed` is the program slot in committed mode. The run's
/// cycles are never stored (G5's M4): a first pass of the run gives its facts (n, L, ℓ, d_U, the outputs), which fix
/// the circuits and the planes' size; a second pass streams the same cycles into the witness that reads them
/// ([`RunWitnessBuilder`]). `stored` builds from the stored run instead and returns it (the tests' oracle).
fn parts_of<B: Pcs>(
    record: &ProgramRecord,
    key: ProgramKey,
    table: TableJ,
    fixture: &Fixture,
    committed: Option<&CommittedProgram<B>>,
    stored: bool,
    opts: PartsOptions,
) -> Result<(Parts, RunFacts, Option<RunJ>), String> {
    let backend = Backend::of(B::ID).ok_or("the backend has no Jolt-mode byte")?;
    let layout = &record.layout;
    let text = (record.image.text_start, record.image.text_end);
    let (l_lo, l_hi) = window::Window::bounds(layout, text).map_err(s("L bounds"))?;
    let setup = Setup {
        entry: record.image.entry,
        loaded: &record.image.loaded,
        text,
        layout,
        w_pc: table.w_pc(),
        ops: table.ops,
        n_range: (crate::pcs::N_MIN, key.n_max as usize),
        l_range: (l_lo, l_hi),
    };
    let regions = |p| super::testkit::honest::regions(layout, text, l_hi, p);
    // Measurement scopes (`crate::measure`, I1-20; nothing when off): the witness's phases, by time and memory.
    let m = crate::measure::scope("parts.honest_run", None);
    let (mut facts, run) = if stored {
        let h = run_with(&setup, &table, regions, fixture).map_err(s("honest run"))?;
        (RunFacts::of(&h), Some(h.run))
    } else {
        // The first pass: the facts only (J2's digest, if asked for, is the witness pass's).
        (run_streamed(&setup, &table, regions, fixture, false, |_| {}).map_err(s("honest run"))?, None)
    };
    m.end(None);
    let statement = JoltStatement {
        inputs: fixture.input.clone(),
        outputs: facts.outputs.clone(),
        panic: facts.panic,
        trusted_advice: None,
        d_u: facts.d_u.map(|d| d as u8),
    };
    let params = ProofParams { n: facts.n, l_ram: facts.l_ram, l: facts.l, lp: facts.lp, bitz: crate::bitz::Profile::SHIPPED, a_mode: 1, backend };
    key.check_proof(&params, &statement).map_err(s("proof parameters"))?;
    let circuits = CircuitsJ::new(facts.n, facts.l_ram, table.w_pc(), table.ops).map_err(s("circuits"))?;
    let ram = RamPublic::new(layout, text, facts.l_ram, &statement).map_err(s("RAM public"))?;
    let entry = entry_ram(&record.image.loaded, layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, facts.l_ram);
    // G5 M4 builds the CPU, M and RAM witnesses in one pass (the second run), so I1-20's parts.cpu_witness,
    // parts.m_witness and parts.ram_witness are one scope.
    let m = crate::measure::scope("parts.witness", None);
    let RunWitness { cpu, mplanes, tau, ram_w } = match &run {
        Some(run) => RunWitness::of_cycles(&circuits, &table, &run.cycles, facts.l, &entry)?,
        None => {
            // The second pass: the executor is deterministic, so the same cycles, checked by the same facts (and J2's
            // digest when asked for); the builder takes them on its own thread as the executor runs ([`pipelined`]).
            let built = RunWitnessBuilder::new(&circuits, &table, facts.n, facts.l);
            let (again, built) = pipelined(built, |sink| run_streamed(&setup, &table, regions, fixture, opts.j2_digest, sink));
            let mut again = again.map_err(s("honest run (witness pass)"))?;
            let digest = again.digest.take();
            if again != facts {
                return Err(format!("the witness pass's run differs from the first: {again:?}, not {facts:?}"));
            }
            facts.digest = digest;
            built.finish(&entry)?
        }
    };
    m.end(None);
    let advice = AdvicePublic::new(&record.config, facts.l_ram, d_u_byte(statement.d_u), false).map_err(s("advice public"))?;
    let advice_w = AdviceWitness { untrusted: fixture.untrusted_advice.clone(), trusted: Vec::new() };
    let program = match committed {
        None => {
            let words: Vec<u64> = runtime_bytes(record)
                .chunks(8)
                .map(|c| c.iter().rev().fold(0u64, |a, &b| a << 8 | b as u64))
                .collect();
            let ram_w_index = (RAM_START - layout.io_start()) / 8;
            ProgramPublic::full(&words, ram_w_index, facts.l_ram, table.w_f).map_err(s("program public"))?
        }
        // J9.5: the verifier's block from the key's program_size (N = ⌈program_size/8⌉ doublewords at k_ram).
        Some(_) => {
            let (words, ram_w_index) = image_and_ram_w(&record.image, layout);
            ProgramPublic::committed(words.len() as u64, ram_w_index, facts.l_ram, table.w_f).map_err(s("program public"))?
        }
    };
    let slots = SlotLayout::kind1::<B>(&key, &params, &statement).map_err(s("slot layout"))?;
    let mut parts = Parts {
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
        pair: None,
        ram_w,
        advice_w,
        program_w: match committed {
            None => ProgramWitness::none(),
            Some(c) => ProgramWitness { slot: Some(c.slot.clone()) },
        },
        slots_w: SlotWitness { words: Vec::new(), program: None, trusted: None },
    };
    // G packed in GLayout::kind1's order (J4m's `SlotWitness::kind1`); no U without untrusted advice.
    let u: Option<Vec<u64>> = match parts.statement.d_u {
        Some(d) => Some(
            super::advice::UntrustedAdvice::new(&fixture.untrusted_advice, d).map_err(s("untrusted advice"))?.words().to_vec(),
        ),
        None => None,
    };
    let m = crate::measure::scope("parts.g_pack", None);
    let mut slots_w = SlotWitness::kind1(&parts.slots.g, &parts.circuits, &parts.cpu, &parts.witness().m, u.as_deref());
    // The program slot's carriers as committed (J10.4: Prog, zero above its 2^n_P bits, at 2^c_P carriers).
    slots_w.program = committed.map(|c| c.slot.committed_carriers(c.log_carriers));
    parts.slots_w = slots_w;
    m.end(None);
    Ok((parts, facts, run))
}

/// The witness parts that read the run's cycles: the CPU witness (planes and trace columns), the M table's planes and
/// τ, and RAM's witness.
struct RunWitness {
    cpu: CpuWitness,
    mplanes: Planes,
    tau: Vec<u32>,
    ram_w: RamWitness,
}

impl RunWitness {
    /// From the stored run: mcov with the M table's padding parity ([`m_coverage`], so the CPU's coverage is the
    /// table's τ multiset), the planes, the trace columns, the M table and RAM's witness.
    fn of_cycles<T: FetchTable + ?Sized>(circuits: &CircuitsJ, table: &T, cycles: &[CycleJ], l: usize, entry: &WindowRam) -> Result<RunWitness, String> {
        let mcov = m_coverage(cycles, l)?;
        let cpu = CpuWitness::new(planes(&circuits.cpu, cycles, table, Some(&mcov)), TraceJ::new(cycles));
        let (mplanes, tau) = m_witness(circuits, &cpu.planes(), cycles, l)?;
        Ok(RunWitness { cpu, mplanes, tau, ram_w: ram_witness(cycles, entry) })
    }
}

/// Cycles per block of [`RunWitnessBuilder`]: 2^18 (32 MiB of cycles) fill 4,096 chunks of the planes in parallel; a
/// run of fewer than 8 such blocks takes 8 smaller ones (of whole chunks), so every run crosses block boundaries.
const BLOCK: usize = 1 << 18;

/// Cycles per hand-off of [`pipelined`] (2 MiB), and the hand-offs in flight: two blocks' worth, so the executor keeps
/// running while the builder flushes a block.
const HANDOFF: usize = 1 << 14;
/// The stack of [`pipelined`]'s executor thread: the prover pool's workers' ([`crate::workers::WORKER_STACK_BYTES`]).
const EXECUTOR_STACK_BYTES: usize = crate::workers::WORKER_STACK_BYTES;
const IN_FLIGHT: usize = 2 * BLOCK / HANDOFF;

/// The witness pass pipelined (P1): `run`, the executor (which uses no rayon), executes on a scoped std thread, off
/// every rayon pool, and its sink hands the cycles, [`HANDOFF`] at a time, to `built` on the calling thread, which
/// pushes them and flushes its blocks (rayon joins on the caller's pool, the prover's pool under `workers::install`).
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

/// [`RunWitness::of_cycles`] as the run streams (G5's M4), without the run: each cycle's M-row bookkeeping as it
/// arrives; the planes ([`DenseBuilder`], each 64-cycle chunk filled as `witness::generate` fills it) and the trace and
/// RAM columns a block of cycles at a time, in parallel (P1); mcov's bit at T − 1 (the M table's padding parity) and
/// the M table at the end, from the M cycles kept (the rows read nothing else of the run). The same parts as from the
/// stored run.
struct RunWitnessBuilder<'a, T: FetchTable + ?Sized> {
    circuits: &'a CircuitsJ,
    table: &'a T,
    n: usize,
    l: usize,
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
    /// τ's M cycles (ascending) and those cycles; the last cycle (τ's padding repeats it).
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
    fn new(circuits: &'a CircuitsJ, table: &'a T, n: usize, l: usize) -> Self {
        let t = 1usize << n;
        let block_len = BLOCK.min(t / 8).max(64);
        RunWitnessBuilder {
            circuits,
            table,
            n,
            l,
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
    /// and ram_witness's per-cycle values at the block's indices), all in parallel (P1).
    fn flush(&mut self) {
        let first = self.seen - self.block.len();
        debug_assert!(first % 64 == 0 && self.block.len() % 64 == 0, "blocks of whole chunks");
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

    /// τ and mcov as [`m_rows`] gives them (refusing what it refuses), the last block, the M table and the parts.
    fn finish(mut self, entry: &WindowRam) -> Result<RunWitness, String> {
        let t_len = 1usize << self.n;
        if self.seen != t_len {
            return Err(format!("the run streamed {} cycles, not 2^{}", self.seen, self.n));
        }
        if self.l == mtable::NO_TABLE {
            if !self.tau.is_empty() {
                return Err("M cycles without an M table".into());
            }
        } else {
            if self.tau.len() > 1 << self.l {
                return Err("more M cycles than M rows".into());
            }
            // τ's padding repeats the last cycle: its mcov bit is the parity of its occurrences in τ.
            let padding = (1usize << self.l) - self.tau.len();
            self.mcov[(t_len - 1) / 64] ^= ((padding % 2) as u64) << ((t_len - 1) % 64);
            self.tau.resize(1 << self.l, (t_len - 1) as u32);
        }
        self.flush();
        let RunWitnessBuilder { circuits, n, l, planes, mcov, fetch, ramrv, ramaddr, inc_ram, inc_reg, ports, addr, acc_ld, acc_st, tau, m_cycles, last, .. } = self;
        let ram_w = RamWitness { addr, inc: inc_ram.clone(), acc_ld, acc_st, m0: entry.nonzero() };
        let cpu = CpuWitness::new(planes.finish(), TraceJ::from_columns(n, fetch, ramrv, ramaddr, inc_ram, inc_reg, ports));
        let last = last.ok_or("an empty run")?;
        let m = m_table_of(circuits, &cpu.planes(), l, tau, mcov, |j, _| m_cycles.get(j).copied().unwrap_or(last))?;
        Ok(RunWitness { cpu, mplanes: m.planes(&circuits.m), tau: m.tau, ram_w })
    }
}

/// The kind-1 M table (J4.0's M block on kind 1): one row per M cycle, ascending, padded with the last cycle's row
/// (M4, as the RV64IMAC protocol's `MTable::honest_cycles`), ports as the RV64IMAC protocol's M2 (x = rv2 = reg[rs1], y = rv1 = reg[rs2]) and cc read
/// from the CPU planes' `direct.rest0` (the shared adder's carries, the column the M Router links). No table (ℓ =
/// `NO_TABLE`) without M operations.
pub fn m_witness(circuits: &CircuitsJ, cpu: &Planes, cycles: &[CycleJ], l: usize) -> Result<(Planes, Vec<u32>), String> {
    let table = m_table(circuits, cpu, cycles, l)?;
    Ok((table.planes(&circuits.m), table.tau))
}

/// The kind-1 M table of [`m_witness`].
pub fn m_table(circuits: &CircuitsJ, cpu: &Planes, cycles: &[CycleJ], l: usize) -> Result<MTable, String> {
    let (tau, mcov) = m_rows(cycles, l)?;
    m_table_of(circuits, cpu, l, tau, mcov, |_, t| cycles[t])
}

/// The M table of τ and mcov ([`m_rows`]'s), its row j from `cycle(j, τ(j))`, the cycle at τ(j) (G5's M4: the
/// streamed witness keeps the M cycles only).
fn m_table_of(circuits: &CircuitsJ, cpu: &Planes, l: usize, tau: Vec<u32>, mcov: Vec<u64>, cycle: impl Fn(usize, usize) -> CycleJ + Sync) -> Result<MTable, String> {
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
    let rows = tau.par_iter().enumerate().map(|(j, &t)| row(j, t as usize)).collect();
    Ok(MTable { l, tau, rows, mcov })
}

/// The kind-1 M table's τ (M4: the M cycles ascending, padded with the last cycle to 2^ℓ rows; empty without a table)
/// and its coverage mcov(t) = the parity of #{j : τ(j) = t}: 1 on the M cycles and, when the padding rows are odd in
/// number, on the last cycle too (they repeat its row).
fn m_rows(cycles: &[CycleJ], l: usize) -> Result<(Vec<u32>, Vec<u64>), String> {
    let t_len = cycles.len();
    let mut tau: Vec<u32> = (0..t_len).filter(|&t| cycles[t].mop != 0).map(|t| t as u32).collect();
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

/// The M Router's links (M7): for every M row j, the CPU blocks at τ(j) against the row (rv2 = x, rv1 = y, wv = w,
/// D.rest0 = cc, rom3 = k); the count of rows whose field differs, per field. A diagnostic for I1.
pub fn m_link_mismatches(circuits: &CircuitsJ, cpu: &Planes, table: &MTable) -> Vec<(&'static str, usize, Option<(usize, u64, u64)>)> {
    // z positions base..base + size (a block's `columns` are wire ids, not z positions).
    let col = |name: &str| circuits.cpu.blocks.iter().find(|b| b.name == name).map(|b| (b.base..b.base + b.size).collect::<Vec<usize>>());
    let val = |cols: &[usize], t: usize| cols.iter().enumerate().fold(0u64, |a, (j, &y)| a | ((cpu.word(y, t / 64) >> (t % 64)) & 1) << j);
    let fields: [(&'static str, &str, fn(&MRow) -> u64); 5] = [
        ("x/rv2", "virtual.rv2", |r| r.x),
        ("y/rv1", "virtual.rv1", |r| r.y),
        ("w/wv", "virtual.wv", |r| r.w),
        ("cc/rest0", "direct.rest0", |r| r.cc),
        ("k/rom3", "virtual.rom3", |r| r.k as u64),
    ];
    fields
        .iter()
        .map(|(label, block, get)| match col(block) {
            None => (*label, usize::MAX, None),
            Some(cols) => {
                let bad: Vec<(usize, u64, u64)> = table.rows.iter().enumerate().filter_map(|(j, r)| {
                    let cpu_v = val(&cols, table.tau[j] as usize);
                    (cpu_v != get(r)).then_some((j, get(r), cpu_v))
                }).collect();
                (*label, bad.len(), bad.first().copied())
            }
        })
        .collect()
}

/// RAM Twist kind 1's prover columns from the run (J4a's `RamWitness`): ramaddr on an access cycle (0 otherwise),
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

/// The frontend's prover ([`super::frontend::prove`]) stage by stage: the stages that ran, then the first error with
/// its stage, or the bit claims.
pub fn prove_stages<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> (Vec<&'static str>, Result<Vec<BitClaim>, String>) {
    let mut pool = Pool::default();
    let mut done = Vec::new();
    macro_rules! step {
        ($name:literal, $e:expr) => {
            let waiting = pool.producers();
            if let Err(e) = $e {
                return (done, Err(format!("{}: {e:?}; waiting virtual claims (producer, poly): {waiting:?}", $name)));
            }
            done.push($name);
        };
    }
    step!("spartan", stage::spartan::prove(tr, pub_, wit, &mut pool));
    step!("next", stage::next::prove(tr, pub_, wit, &mut pool));
    step!("routers(shift,load)", stage::routers::prove_shift_load(tr, pub_, wit, &mut pool));
    step!("mblock", stage::mblock::prove(tr, pub_, wit, &mut pool));
    step!("routers(store)", stage::routers::prove_store(tr, pub_, wit, &mut pool));
    step!("ram", stage::ram::prove(tr, pub_, wit, &mut pool));
    step!("trees_a", stage::trees_a::prove(tr, pub_, wit, &mut pool));
    step!("dl_a", stage::dl::prove_a(tr, pub_, wit, &mut pool));
    step!("dl_b", stage::dl::prove_b(tr, pub_, wit, &mut pool));
    step!("register", stage::register::prove(tr, pub_, wit, &mut pool));
    step!("trees_b", stage::trees_b::prove(tr, pub_, wit, &mut pool));
    step!("dl_c", stage::dl::prove_c(tr, pub_, wit, &mut pool));
    step!("shout", stage::shout::prove(tr, pub_, wit, &mut pool));
    match stage::mosaic::prove(tr, pub_, wit, pool) {
        Ok(claims) => {
            done.push("mosaic");
            (done, Ok(claims))
        }
        Err(e) => (done, Err(format!("mosaic: {e:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// I1 on the external guest program `fibonacci` (with `BINARY_JOLT_EXTERNAL_GUESTS`): the parts assemble, and the frontend's prover runs
    /// stage by stage under the Jolt-mode transcript; the first failing stage is printed (the I1 blocker report).
    #[test]
    fn i1_fibonacci_stage_by_stage() {
        let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
            eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipping I1");
            return;
        };
        let dir = std::path::Path::new(&examples).join("fibonacci");
        let elf = std::fs::read(dir.join("program.elf")).unwrap();
        let json = std::fs::read(dir.join("program.json")).unwrap();
        let fixture = Fixture::read(&dir).unwrap();
        let image = crate::jolt_eei::image::Image::parse(&elf).unwrap();
        let config = MemConfig::from_program_json(&json, image.program_size()).unwrap();
        let provs = super::super::testkit::honest::gen::providers();
        let mut all: Vec<&dyn TemplateProvider> = provs.clone();
        all.extend([&super::super::templates::system::System as &dyn TemplateProvider, &super::super::templates::traps::Traps, &super::super::templates::atomic::Atomics]);
        let built = parts_and_run_from_elf::<crate::pcs::DefaultPcs>(&elf, config, &fixture, &all);
        let (parts, h, run) = match built {
            Ok(x) => x,
            Err(e) => panic!("I1 assembly blocker: {e}"),
        };
        eprintln!("I1 fibonacci: n = {}, L = {}, ℓ = {}, cycles to halt {}", h.n, h.l_ram, h.l, h.halt_cycle);
        {
            let cpu_planes = parts.cpu.planes();
            if let Ok(t) = m_table(&parts.circuits, &cpu_planes, &run.cycles, h.l) {
                let m_cycles = run.cycles.iter().filter(|c| c.mop != 0).count();
                eprintln!("I1 M rows: {} (M cycles {m_cycles}); link mismatches (field, rows, first (j, row, cpu)): {:?}", t.rows.len(), m_link_mismatches(&parts.circuits, &cpu_planes, &t));
            }
        }
        let digest = crate::statement_jolt::statement_digest(&[0; 32], &[0; 32], &parts.statement);
        let mut tr = crate::protocol::jt::jolt_prover(&digest);
        let (public, witness) = (parts.public(), parts.witness());
        let (done, res) = prove_stages(&mut tr, &public, &witness);
        eprintln!("I1 stages passed: {done:?}");
        let claims = res.unwrap_or_else(|e| panic!("I1 prover blocker: {e}"));
        // The verifier on the prover's NARG: every stage accepts and draws the same bit claims (the frontend level of
        // I1; the openings through J1's seam are I1-13).
        let narg = tr.narg().to_vec();
        let mut vt = crate::protocol::jt::jolt_verifier(&digest, &narg);
        match super::super::frontend::verify(&mut vt, &public) {
            Ok(vclaims) => {
                eprintln!("I1 verifier: accepted, {} bit claims, NARG {} bytes", vclaims.len(), narg.len());
                assert_eq!(format!("{vclaims:?}"), format!("{claims:?}"), "the verifier's bit claims are the prover's");
                vt.finish().expect("the verifier reads the whole NARG");
                eprintln!("I1 frontend: PROVED AND VERIFIED (fibonacci, kind 1)");
                // Invalid witness: the verifier's table with the row cycle 0 fetches tampered (imm ^ 1) rejects the
                // same NARG.
                assert_eq!(parts.key.mode, ProgramMode::Full, "fibonacci runs in full mode");
                let t = &parts.table;
                let fetched = t.fetch(run.cycles[0].pc_f);
                let j = t.rows().iter().position(|r| std::ptr::eq(r, fetched)).expect("the fetched row is a table row");
                let mut rows = t.rows().to_vec();
                rows[j].imm ^= 1;
                let tampered = crate::jolt_mode::table::TableJ::from_rows(t.w_f, rows, t.j_g, t.r_pool);
                let bad = PublicJ { table: Some(&tampered), ..parts.public() };
                let mut vt = crate::protocol::jt::jolt_verifier(&digest, &narg);
                let r = super::super::frontend::verify(&mut vt, &bad).and_then(|_| vt.finish());
                assert!(r.is_err(), "a tampered table entry (row {j}) is accepted");
                eprintln!("I1 tampered table (row {j}, imm ^ 1): {:?}", r.err());
            }
            Err(e) => panic!("I1 verifier blocker: {e:?}"),
        }
    }

    /// G5's M0: the facts [`parts_from_elf`] keeps are the run's (the run itself from [`parts_and_run_from_elf`], with
    /// the external guest program `fibonacci` from `BINARY_JOLT_EXTERNAL_GUESTS`): n is the padded run's, the halt cycle, the steps counted from
    /// the cycles (one per instruction boundary to the halt), the digest, the statement's outputs and panic flag, and
    /// the parameters; and dropping the cycles leaves the parts as they were.
    #[test]
    fn run_facts_are_the_runs() {
        let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
            eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipping the RunFacts test");
            return;
        };
        let dir = std::path::Path::new(&examples).join("fibonacci");
        let elf = std::fs::read(dir.join("program.elf")).unwrap();
        let json = std::fs::read(dir.join("program.json")).unwrap();
        let fixture = Fixture::read(&dir).unwrap();
        let image = crate::jolt_eei::image::Image::parse(&elf).unwrap();
        let config = MemConfig::from_program_json(&json, image.program_size()).unwrap();
        let mut all: Vec<&dyn TemplateProvider> = super::super::testkit::honest::gen::providers();
        all.extend([&super::super::templates::system::System as &dyn TemplateProvider, &super::super::templates::traps::Traps, &super::super::templates::atomic::Atomics]);
        let (parts, facts, run) = parts_and_run_from_elf::<crate::pcs::DefaultPcs>(&elf, config, &fixture, &all).unwrap();
        assert_eq!(run.cycles.len(), 1 << facts.n, "n is the padded run's");
        assert_eq!(facts.halt_cycle, run.halt_cycle);
        let boundaries = run.cycles[..=run.halt_cycle].iter().filter(|c| c.next_pc_f & 1 == 0).count() as u64;
        assert_eq!((facts.steps, run.steps), (boundaries, boundaries), "one step per instruction boundary to the halt");
        assert_eq!(facts.digest, Some(run.digest));
        assert_eq!((&facts.outputs, facts.panic), (&parts.statement.outputs, parts.statement.panic));
        assert_eq!(facts.d_u.map(|d| d as u8), parts.statement.d_u);
        let p = &parts.params;
        assert_eq!((facts.n, facts.l_ram, facts.l, facts.lp), (p.n, p.l_ram, p.l, p.lp));
        let (dropped, dropped_facts) = crate::workers::pins::on_the_pool(&["jolt_mode::assemble::Preprocessed::full", "jolt_mode::assemble::Preprocessed::assemble"], || parts_from_elf::<crate::pcs::DefaultPcs>(&elf, config, &fixture, &all).unwrap());
        assert_eq!(dropped_facts, facts, "the same facts with the cycles freed");
        assert_eq!(dropped.slots_w.words, parts.slots_w.words, "the same G");
        assert_eq!(dropped.cpu.trace, parts.cpu.trace, "the same trace columns");
        let ram = |r: &RamWitness| (r.addr.clone(), r.inc.clone(), r.acc_ld.clone(), r.acc_st.clone(), r.m0.clone());
        assert!(ram(&dropped.ram_w) == ram(&parts.ram_w), "the same RAM witness");
        // G5's M4: `parts_from_elf` streams the run twice and stores none of it (its blocks: 8 at fibonacci's 2^17);
        // the stored run's parts are the oracle, word for word.
        let same = |a: &Planes, b: &Planes| a.z_cols == b.z_cols && a.words == b.words && a.is_dense() && b.is_dense() && a.dense_words() == b.dense_words();
        assert!(same(&dropped.cpu.planes(), &parts.cpu.planes()), "the same CPU planes");
        assert!(same(&dropped.mplanes, &parts.mplanes), "the same M planes");
        assert_eq!(dropped.tau, parts.tau, "the same τ");
        assert_ne!(facts.l, crate::mtable::NO_TABLE, "fibonacci has M rows (mcov's padding parity is exercised)");
        assert_eq!(dropped.cpu.trace.n, 17, "fibonacci at 2^17: 8 blocks of 2^14");
        // P1: without J2's digest (the proving path's opt-out), the same parts and facts, and no digest.
        let (off, off_facts) = parts_from_elf_with::<crate::pcs::DefaultPcs>(&elf, config, &fixture, &all, PartsOptions { j2_digest: false }).unwrap();
        assert_eq!(off_facts, RunFacts { digest: None, ..facts.clone() }, "the same facts, without the digest");
        assert_eq!(off.slots_w.words, parts.slots_w.words, "the same G without the digest");
        assert_eq!(off.cpu.trace, parts.cpu.trace, "the same trace columns without the digest");
        assert!(ram(&off.ram_w) == ram(&parts.ram_w), "the same RAM witness without the digest");
        assert!(same(&off.cpu.planes(), &parts.cpu.planes()), "the same CPU planes without the digest");
        assert!(same(&off.mplanes, &parts.mplanes), "the same M planes without the digest");
        assert_eq!(off.tau, parts.tau, "the same τ without the digest");
    }

    /// P1 step 3 on a one-worker rayon pool: the pipelined witness pass returns (the builder, on the pool's only
    /// worker, waits only on the executor's std thread; nothing on the pool waits on the pool), within a timeout, with
    /// the same parts as on the default pool. Under `workers::install` the parts run on the prover pool; the one-worker
    /// case is this test (and the assemble set) under RAYON_NUM_THREADS=1, which the review run uses.
    #[test]
    fn pipelined_parts_return_on_a_one_worker_pool() {
        let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
            eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipping the one-worker pool test");
            return;
        };
        let dir = std::path::Path::new(&examples).join("fibonacci");
        let load = move || {
            let elf = std::fs::read(dir.join("program.elf")).unwrap();
            let json = std::fs::read(dir.join("program.json")).unwrap();
            let fixture = Fixture::read(&dir).unwrap();
            let image = crate::jolt_eei::image::Image::parse(&elf).unwrap();
            let config = MemConfig::from_program_json(&json, image.program_size()).unwrap();
            let mut all: Vec<&dyn TemplateProvider> = super::super::testkit::honest::gen::providers();
            all.extend([&super::super::templates::system::System as &dyn TemplateProvider, &super::super::templates::traps::Traps, &super::super::templates::atomic::Atomics]);
            parts_from_elf::<crate::pcs::DefaultPcs>(&elf, config, &fixture, &all).map(|(p, f)| (p.cpu.trace.clone(), p.tau.clone(), p.slots_w.words.clone(), f))
        };
        let reference = load.clone()().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let _ = tx.send(pool.install(load));
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(600)).expect("the pipelined parts return on a one-worker pool within 600 s").unwrap();
        assert!(got == reference, "the same parts on one worker as on the default pool");
    }

    /// Full mode gives the verifier its own table through `Parts::public` (J9.3 mode 0); committed mode gives none
    /// (pins the harness's full-mode table without the external guest programs).
    #[test]
    fn full_mode_parts_carry_the_verifiers_table() {
        let mut parts = Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        assert_eq!(parts.key.mode, ProgramMode::Committed);
        assert!(parts.public().table.is_none());
        parts.key.mode = ProgramMode::Full;
        let table = parts.public().table.expect("full mode carries the table");
        assert!(std::ptr::eq(table, &parts.table));
    }
}
