//! Prepare the public inputs and witness from a guest ELF, its memory configuration, and a fixture.

use super::advice::{d_u_byte, trusted_slot_spec, AdvicePublic, AdviceWitness, TrustedAdvice};
use super::circuit::CircuitsJ;
use super::exec::{CycleJ, RunJ, WindowRam};
use crate::subprotocols::router::rows::FetchTable;
pub use super::honest::RunFacts;
use super::honest::{entry_ram, run_checkpointed, Replay, Setup};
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
use crate::pcs::{KeyEnv, Lifetime, Pcs, Precommitment, Role};
use super::slots::{committed_log, precommit, TRUSTED};
use crate::zkvm::rom::MOp;
use crate::zkvm::statement::{trusted_advice_digest, JoltStatement};
use crate::zkvm::prover::RAM_START;
use crate::zkvm::witness::{ChunkFill, Planes};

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

/// Trusted advice as its provider commits it (J10.5): C_T's precommitment, its encoding (what the verifier receives
/// and the statement digests) and T's carriers at the committed size. The provider runs this once per T; the prover
/// takes the encoding and carriers ([`Preprocessed::parts_trusted`]) and the precommitment ([`TrustedCommitment::pre`]).
pub struct TrustedCommitment<B: Pcs> {
    pub encoding: Vec<u8>,
    pub carriers: Vec<u128>,
    spec: crate::pcs::SlotSpec,
    _b: std::marker::PhantomData<fn() -> B>,
}

impl<B: Pcs> TrustedCommitment<B> {
    /// Commit `trusted` (at most `config.max_trusted_advice_size` bytes) under `B` in `env`.
    pub fn new(config: &MemConfig, trusted: &[u8], env: &KeyEnv) -> Result<Self, String> {
        let t = TrustedAdvice::new(trusted, config.max_trusted_advice_size).map_err(s("trusted advice"))?;
        let log = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, t.n_t()).map_err(s("trusted slot"))?;
        let carriers = t.carriers(log).map_err(s("trusted carriers"))?;
        let spec = trusted_slot_spec(log);
        let (_, encoding) = precommit::<B>(&spec, &carriers, env).map_err(s("C_T"))?;
        Ok(TrustedCommitment { encoding, carriers, spec, _b: std::marker::PhantomData })
    }

    /// C_T's precommitment, the trusted slot's entry of `e2e::prove`'s list. A proof consumes its precommitments, so
    /// each proof takes a fresh one; its encoding is [`TrustedCommitment::encoding`] (the commitment is deterministic).
    pub fn pre(&self, env: &KeyEnv) -> Result<Precommitment<B>, String> {
        let (pre, encoding) = precommit::<B>(&self.spec, &self.carriers, env).map_err(s("C_T"))?;
        if encoding != self.encoding {
            return Err("C_T: the precommitment's encoding changed".into());
        }
        Ok(pre)
    }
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
    let (parts, facts, run, _) = Preprocessed::<B>::full(elf, config, providers)?.assemble(fixture, None, true)?;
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
    let pass = Pass::from_here(stored);
    let (parts, facts, _) = crate::runtime::workers::install("prover::assemble::parts_from_elf_with_l", move || {
        let Preprocessed { record, key, table, committed } = pre;
        parts_of::<B>(&record, key, table, fixture, None, committed.as_ref(), pass, Some(l))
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
        Self::full_with(elf, config, providers, None)
    }

    /// [`Preprocessed::full`] from the program's `program.json`, which gives its memory configuration and, when it
    /// declares one (`mldsa_lane`), the ML-DSA lane the key carries (V12.5).
    pub fn full_from_json(elf: &[u8], program_json: &[u8], providers: &[&dyn TemplateProvider]) -> Result<Self, String> {
        let keygen = KeygenOptions { mode: Some(ProgramMode::Full), n_max: None, mldsa: None };
        let declared = super::keygen::program_record(elf, program_json, &keygen).map_err(s("program record"))?;
        Self::full_with(elf, declared.config, providers, declared.mldsa)
    }

    /// [`Preprocessed::full`] with the program key declaring the ML-DSA lane `mldsa` (V12.5), if any.
    pub fn full_with(elf: &[u8], config: MemConfig, providers: &[&dyn TemplateProvider], mldsa: Option<crate::mldsa::lane::Lane>) -> Result<Self, String> {
        // On the prover's rayon pool ([`crate::runtime::workers`]): the program record and key.
        crate::runtime::workers::install("prover::assemble::Preprocessed::full", || {
            let keygen = KeygenOptions { mode: Some(ProgramMode::Full), n_max: None, mldsa };
            let record = program_record_with(elf, config, &keygen).map_err(s("program record"))?;
            let (key, table) = program_key(&record, providers).map_err(s("program key"))?;
            Ok(Preprocessed { record, key, table, committed: None })
        })
    }

    /// Committed-program mode (J9.3 mode 1): the key with C_P under `B`, key generation in `env`.
    pub fn committed(elf: &[u8], config: MemConfig, providers: &[&dyn TemplateProvider], env: &crate::pcs::KeyEnv) -> Result<Self, String> {
        // On the prover's rayon pool ([`crate::runtime::workers`]): the program record and the key with C_P.
        crate::runtime::workers::install("prover::assemble::Preprocessed::committed", || {
            let keygen = KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None, mldsa: None };
            let record = program_record_with(elf, config, &keygen).map_err(s("program record"))?;
            let (key, table, committed) = program_key_committed::<B>(&record, providers, env).map_err(s("program key"))?;
            Ok(Preprocessed { record, key, table, committed: Some(committed) })
        })
    }

    /// The parts of the program's run on `fixture`, the run's facts and, in committed mode, the committed program,
    /// whose precommitment is the program slot's entry of `e2e::prove`'s list. The guest's prints write to stdout
    /// from the tracer's thread, which may be another thread than the caller's: no caller may hold the stdout lock
    /// across this call while the guest may print. That was already so for a caller that is not a worker of the
    /// prover's pool, whose call runs on such a worker.
    pub fn parts(self, fixture: &Fixture) -> Result<(ProverInputs, RunFacts, Option<CommittedProgram<B>>), String> {
        let (parts, facts, _, committed) = self.assemble(fixture, None, false)?;
        Ok((parts, facts, committed))
    }

    /// [`Preprocessed::parts`] with the fixture's trusted advice committed as `trusted` (its provider's C_T, which
    /// must be the commitment of `fixture.trusted_advice`): the statement carries C_T's digest, the advice part its
    /// trusted term and the slots T's. When the program key declares an ML-DSA lane (V12.5), the lane's witness is
    /// computed from T's records, its verdicts must be the first 2^b words of the fixture's untrusted advice, and G
    /// gains its component W.
    pub fn parts_trusted(self, fixture: &Fixture, trusted: &TrustedCommitment<B>) -> Result<(ProverInputs, RunFacts, Option<CommittedProgram<B>>), String> {
        let (parts, facts, _, committed) = self.assemble(fixture, Some(trusted), false)?;
        Ok((parts, facts, committed))
    }

    fn assemble(self, fixture: &Fixture, trusted: Option<&TrustedCommitment<B>>, stored: bool) -> Result<(ProverInputs, RunFacts, Option<RunJ>, Option<CommittedProgram<B>>), String> {
        let pass = Pass::from_here(stored);
        // On the prover's rayon pool ([`crate::runtime::workers`]): the honest run and the planes.
        crate::runtime::workers::install("prover::assemble::Preprocessed::assemble", || {
            let Preprocessed { record, key, table, committed } = self;
            let (parts, facts, run) = parts_of::<B>(&record, key, table, fixture, trusted, committed.as_ref(), pass, None)?;
            Ok((parts, facts, run, committed))
        })
    }
}

/// How [`parts_of`] runs the tracer and the first pass over its trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// The tracer, then the stored run, which is returned (the tests' oracle).
    Stored,
    /// The tracer, then the first pass, on the calling thread.
    AfterTracer,
    /// The first pass beside the tracer ([`super::guest_trace::GuestTrace::record_beside`]).
    BesideTracer,
}

impl Pass {
    /// The pass for a call from this thread, before the call moves onto the prover's pool: beside the tracer, unless
    /// this thread is a worker of that pool, which runs the tracer and then the first pass on its own thread, as it did
    /// before the first pass ran beside the tracer.
    fn from_here(stored: bool) -> Self {
        if stored {
            Pass::Stored
        } else if crate::runtime::workers::pool().current_thread_index().is_some() {
            Pass::AfterTracer
        } else {
            Pass::BesideTracer
        }
    }
}

/// Build the parts of a record's run under its key and table. `trusted` is the fixture's trusted advice as committed
/// (none: the statement has no trusted advice); `committed` supplies the program slot. With trusted advice and a key
/// declaring an ML-DSA lane, the lane's witness comes from T's records (V12.5).
/// The tracer executes the guest once. A first pass over its trace gives n, L, ℓ, d_U and the outputs, and keeps
/// checkpoints of the run; the witness is then built from them in parallel ([`replayed_witness`]). `pass` says on
/// which thread each runs, or builds from the stored run instead and returns it (the tests' oracle). `l`, when given,
/// replaces the honest ℓ in the facts (tests only; `None` in every prover path), with ℓ_g following it: `NO_TABLE`
/// without an M table, else the honest ℓ_g and at least `L_G_MIN` (a table of padding rows only).
fn parts_of<B: Pcs>(
    record: &ProgramRecord,
    key: ProgramKey,
    table: TableJ,
    fixture: &Fixture,
    trusted: Option<&TrustedCommitment<B>>,
    committed: Option<&CommittedProgram<B>>,
    pass: Pass,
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
    let regions = |_| super::ram::masks::Masks::new(&largest_window);
    // Measurement scopes (`crate::runtime::measure`; nothing when off): the witness's phases, by time and memory.
    let m = crate::runtime::measure::scope("parts.honest_run", None);
    let max_steps = 1usize << key.n_max;
    let trace = super::guest_trace::GuestTrace::empty();
    let (facts, run, replay) = if pass == Pass::BesideTracer {
        // The first pass, beside the tracer: the facts and the checkpoints.
        let (facts, replay) = trace
            .record_beside(record, fixture, &table, max_steps, |reader| {
                run_checkpointed(&setup, &table, regions, fixture, Some(reader))
            })?
            .map_err(s("honest run"))?;
        (with_l(facts), None, Some(replay))
    } else {
        let traced = crate::runtime::measure::scope("parts.trace", None);
        trace.record(record, fixture, &table, max_steps)?;
        traced.end(None);
        if pass == Pass::Stored {
            let (facts, run) =
                super::honest::collect_run(&setup, &table, regions, fixture, Some(&mut trace.reader()))
                    .map_err(s("honest run"))?;
            (with_l(facts), Some(run), None)
        } else {
            let (facts, replay) =
                run_checkpointed(&setup, &table, regions, fixture, Some(trace.reader())).map_err(s("honest run"))?;
            (with_l(facts), None, Some(replay))
        }
    };
    m.end(None);
    trace.check_outcome(&facts)?;
    let statement = JoltStatement {
        inputs: fixture.input.clone(),
        outputs: facts.outputs.clone(),
        panic: facts.panic,
        trusted_advice: trusted.map(|t| trusted_advice_digest(backend as u8, &t.encoding)),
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
        mldsa: key.mldsa_lane(),
    };
    key.check_proof(&params, &statement).map_err(s("proof parameters"))?;
    let circuits = CircuitsJ::new(facts.n, facts.l_ram, table.w_pc(), table.ops, facts.l != mtable::NO_TABLE).map_err(s("circuits"))?;
    let ram = RamPublic::new(layout, text, facts.l_ram, &statement).map_err(s("RAM public"))?;
    let entry = entry_ram(&record.image.loaded, layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, facts.l_ram);
    // The CPU, M and RAM witnesses are built in one pass (the replay from the checkpoints), so they share one scope.
    let m = crate::runtime::measure::scope("parts.witness", None);
    let RunWitness {
        cpu,
        mplanes,
        tau,
        pair,
        ram_w,
    } = match (&run, replay) {
        (Some(run), _) => RunWitness::of_cycles(
            &circuits,
            &table,
            &run.cycles,
            facts.l,
            facts.lp,
            facts.l_g,
            &entry,
        )?,
        (None, Some(replay)) => {
            let built = replayed_witness(&circuits, &table, &facts, &replay, &entry, ITEM_BYTES);
            // The checkpoints borrow the recorded trace. The trace (GBs at large n) is freed off the path, before the
            // M table's memory is taken.
            drop(replay);
            super::trace::drop_off_path(trace);
            built?.finish(&circuits, facts.l, facts.lp, facts.l_g)?
        }
        (None, None) => unreachable!("a run or its checkpoints"),
    };
    m.end(None);
    let advice = AdvicePublic::new(&record.config, facts.l_ram, d_u_byte(statement.d_u), trusted.is_some()).map_err(s("advice public"))?;
    let advice_w = AdviceWitness {
        untrusted: fixture.untrusted_advice.clone(),
        trusted: if trusted.is_some() { fixture.trusted_advice.clone() } else { Vec::new() },
    };
    // The ML-DSA lane's witness from T's records (V12.5); check_proof has required trusted advice and d_U ≥ b + 3.
    let lane = match params.mldsa {
        None => None,
        Some(lane) => {
            let m = crate::runtime::measure::scope("parts.mldsa_lane", None);
            // (the lane's witness: W's words for every call, from T's records)
            let b = lane.b as usize;
            let wit = crate::mldsa::lane::LaneWitness::from_advice(lane.set, &fixture.trusted_advice, b).map_err(s("ML-DSA lane witness"))?;
            let verdicts = wit.verdict_words();
            if fixture.untrusted_advice.get(..verdicts.len()) != Some(&verdicts[..]) {
                return Err(format!("untrusted advice: its first {} words are not the {} verdicts of trusted advice's records", 1usize << b, lane.set));
            }
            m.end(None);
            Some((crate::mldsa::lane::LanePublic::new(lane.set, b), wit))
        }
    };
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
        mldsa: lane,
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
    let w: Option<Vec<u64>> = parts.mldsa.as_ref().map(|(_, wit)| wit.w_words());
    let mut slots_w = SlotWitness::for_program(&parts.slots.g, &parts.circuits, &parts.cpu, &parts.witness().m, u.as_deref(), w.as_deref());
    drop(w);
    // The program slot's carriers as committed (J10.4: Prog, zero above its 2^n_P bits, at 2^c_P carriers).
    slots_w.program = committed.map(|c| c.slot.committed_carriers(c.log_carriers));
    slots_w.trusted = trusted.map(|t| t.carriers.clone());
    parts.slots_w = slots_w;
    #[cfg(feature = "pcs-flock")]
    if let Some(t) = super::keccak_shout::descriptor(&parts.public()) {
        super::keccak_shout::pack::<B>(&mut parts, t)?;
    }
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

/// Cycles per batch of a witness item ([`replayed_witness`]): 16 chunks, whose cycles (128 KiB) and planes stay in the
/// core's caches between the replay that writes them and the fill that reads them.
const BATCH: usize = 1 << 10;

/// The memory the witness items running at once may take beyond their outputs (2 GiB): their copies of the RAM's
/// page table, of the tape and of the pages they write ([`Replay::item_bytes`]). Items that would take more run in
/// later waves ([`waves`]).
const ITEM_BYTES: usize = 1 << 31;

/// The items in consecutive waves (the number of items in each), built one wave after another so that the
/// `threads` largest items of a wave (`bytes`), all a pool of that many threads runs at once, take at most `budget`
/// together. A wave holds one item at least.
fn waves(bytes: &[usize], threads: usize, budget: usize) -> Vec<usize> {
    use std::cmp::Reverse;
    let mut out = Vec::new();
    // The wave's `threads` largest items (a min-heap), their sum and the wave's length.
    let (mut top, mut sum, mut len) = (std::collections::BinaryHeap::new(), 0usize, 0usize);
    for &b in bytes {
        let dropped = if top.len() == threads {
            top.peek().map_or(0, |r: &Reverse<usize>| r.0.min(b))
        } else {
            0
        };
        if len > 0 && sum + b - dropped > budget {
            out.push(len);
            (top, sum, len) = (std::collections::BinaryHeap::new(), 0, 0);
        }
        top.push(Reverse(b));
        (sum, len) = (sum + b, len + 1);
        if top.len() > threads.max(1) {
            sum -= top.pop().map_or(0, |r| r.0);
        }
    }
    if len > 0 {
        out.push(len);
    }
    out
}

/// The trace and RAM columns of [`RunWitness`], one entry per cycle: TraceJ's fetch = pc_F, ramrv, ramaddr, Inc_ram,
struct Columns {
    fetch: Vec<u32>,
    ramrv: Vec<u64>,
    ramaddr: Vec<u32>,
    inc_ram: Vec<u64>,
    inc_reg: Vec<u64>,
    ports: Vec<u32>,
    addr: Vec<u32>,
    inc: Vec<u64>,
}

/// A run of cycles' entries of [`Columns`].
struct ColumnsMut<'c> {
    fetch: &'c mut [u32],
    ramrv: &'c mut [u64],
    ramaddr: &'c mut [u32],
    inc_ram: &'c mut [u64],
    inc_reg: &'c mut [u64],
    ports: &'c mut [u32],
    addr: &'c mut [u32],
    inc: &'c mut [u64],
}

impl Columns {
    /// T zero entries per column: fresh pages, first written by the items that own them.
    fn zeroed(t: usize) -> Columns {
        Columns {
            fetch: vec![0; t],
            ramrv: vec![0; t],
            ramaddr: vec![0; t],
            inc_ram: vec![0; t],
            inc_reg: vec![0; t],
            ports: vec![0; t],
            addr: vec![0; t],
            inc: vec![0; t],
        }
    }

    /// The columns in runs of `len` cycles.
    fn runs(&mut self, len: usize) -> Vec<ColumnsMut<'_>> {
        let mut ramrv = self.ramrv.chunks_mut(len);
        let mut ramaddr = self.ramaddr.chunks_mut(len);
        let mut inc_ram = self.inc_ram.chunks_mut(len);
        let mut inc_reg = self.inc_reg.chunks_mut(len);
        let mut ports = self.ports.chunks_mut(len);
        let mut addr = self.addr.chunks_mut(len);
        let mut inc = self.inc.chunks_mut(len);
        self.fetch
            .chunks_mut(len)
            .map(|fetch| ColumnsMut {
                fetch,
                ramrv: ramrv.next().expect("equal columns"),
                ramaddr: ramaddr.next().expect("equal columns"),
                inc_ram: inc_ram.next().expect("equal columns"),
                inc_reg: inc_reg.next().expect("equal columns"),
                ports: ports.next().expect("equal columns"),
                addr: addr.next().expect("equal columns"),
                inc: inc.next().expect("equal columns"),
            })
            .collect()
    }
}

impl ColumnsMut<'_> {
    /// Entry i: the cycle's values, as TraceJ::new and ram_witness compute them.
    #[inline]
    fn put(&mut self, i: usize, c: &CycleJ) {
        self.fetch[i] = u32::try_from(c.pc_f).expect("pc_F below 2^30");
        self.ramrv[i] = c.ramrv;
        self.ramaddr[i] = u32::try_from(c.ramaddr).expect("a window index below 2^32");
        self.inc_ram[i] = c.inc_ram;
        self.inc_reg[i] = c.inc_reg;
        self.ports[i] = c.ra1 as u32 | (c.ra2 as u32) << 8 | (c.wa as u32) << 16;
        self.addr[i] = if c.memory_access { c.ramaddr as u32 } else { 0 };
        self.inc[i] = c.inc_ram;
    }
}

/// An M cycle as the M tables read it ([`m_table_of`] reads a cycle's `mop` and ports only): 32 bytes, not 128.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MCycle {
    mop: u16,
    rv1: u64,
    rv2: u64,
    wv: u64,
}

impl MCycle {
    fn of(c: &CycleJ) -> MCycle {
        MCycle {
            mop: c.mop,
            rv1: c.rv1,
            rv2: c.rv2,
            wv: c.wv,
        }
    }

    /// A cycle with these values and zero elsewhere, for [`m_table_of`].
    fn cycle(self) -> CycleJ {
        CycleJ {
            mop: self.mop,
            rv1: self.rv1,
            rv2: self.rv2,
            wv: self.wv,
            ..CycleJ::default()
        }
    }
}

/// [`RunWitness::of_cycles`] from the run's checkpoints instead of its cycles: T in items of `replay.every` cycles
/// (T at most), built in parallel. An item replays its cycles from its checkpoint up to the halt (the stall after it)
/// a batch at a time, and writes the batch's mcov words (the M cycles' bits, and at T − 1 the M table's padding
/// parity, from the run's M cycles counted before), its chunks of the planes (a chunk of stall cycles only, other
/// than the last, is one copied chunk), its columns, and its M cycles at their place in τ (the checkpoints count the
/// M cycles before them); [`Replayed::finish`] then builds the M table from them. The items run in [`waves`] whose
/// memory fits `budget`. The same parts as from the stored run.
fn replayed_witness<T: FetchTable + ?Sized + Sync, R: super::exec::Regions>(
    circuits: &CircuitsJ,
    table: &T,
    facts: &RunFacts,
    replay: &Replay<'_, R>,
    entry: &WindowRam,
    budget: usize,
) -> Result<Replayed, String> {
    use rayon::prelude::*;
    let (n, halt) = (facts.n, facts.halt_cycle);
    let t_len = 1usize << n;
    let item = replay.every.min(t_len);
    let (items, batch) = (t_len / item, BATCH.min(item));
    let cpu = &circuits.cpu;
    let fill = ChunkFill::new(cpu);
    let (z_cols, words) = (fill.z_cols(), t_len / 64);
    // The stall repeats from the halt to T − 1 (none when the halting step is cycle T − 1).
    let stall = replay.stall;
    if stall.is_none() != (halt + 1 == t_len) {
        return Err("the run's stall does not match its halt".into());
    }
    let stall_m = stall.is_some_and(|c| c.mop != 0) as usize;
    // The M cycles before each item (an item up to the halt starts at its checkpoint), and in all.
    let mut m_at = Vec::with_capacity(items + 1);
    for i in 0..items {
        let first = i * item;
        m_at.push(if first <= halt {
            match replay.checkpoints.get(i) {
                Some(ck) if ck.at == first => ck.m_before,
                _ => return Err(format!("no checkpoint at cycle {first}")),
            }
        } else {
            replay.m_cycles + stall_m * (first - halt - 1)
        });
    }
    let count = replay.m_cycles + stall_m * (t_len - 1 - halt);
    m_at.push(count);
    if m_at.windows(2).any(|w| w[0] > w[1]) {
        return Err("the checkpoints' M cycles are not ascending".into());
    }
    // The items' shares of τ and the M cycles are cut from index 0, so they cover [0, count) only when the first
    // checkpoint counts no M cycle before it (an honest one is taken at cycle 0).
    if m_at[0] != 0 {
        return Err("the first checkpoint counts M cycles before it".into());
    }
    // τ's padding rows repeat cycle T − 1: its mcov bit also holds their parity, (2^ℓ − #τ) mod 2.
    let parity = if facts.l == mtable::NO_TABLE {
        0
    } else {
        ((1usize << facts.l).wrapping_sub(count) & 1) as u64
    };
    let inputs = TraceInputsJ::new(cpu, &[], table);
    let stall_chunk = stall.map(|c| {
        let cycles = [c; 64];
        let mcov = [if c.mop != 0 { u64::MAX } else { 0 }];
        let mut z = vec![0u64; z_cols];
        fill.fill(cpu, &inputs.over(&cycles, &mcov), 0, &mut z);
        z
    });

    let items_scope = crate::runtime::measure::scope("parts.w.items", None);
    let mut planes = vec![0u64; z_cols * words];
    let mut columns = Columns::zeroed(t_len);
    // τ (with room for its padding) and the M cycles, written once each by the items.
    let mut tau: Vec<u32> = Vec::with_capacity(if facts.l == mtable::NO_TABLE {
        count
    } else {
        count.max(1 << facts.l)
    });
    let mut m_cycles: Vec<MCycle> = Vec::with_capacity(count);
    let mut tau_left = &mut tau.spare_capacity_mut()[..count];
    let mut m_left = &mut m_cycles.spare_capacity_mut()[..count];
    let mut m_slots = Vec::with_capacity(items);
    for w in m_at.windows(2) {
        let (t, rest) = std::mem::take(&mut tau_left).split_at_mut(w[1] - w[0]);
        let (c, more) = std::mem::take(&mut m_left).split_at_mut(w[1] - w[0]);
        (tau_left, m_left) = (rest, more);
        m_slots.push((t, c));
    }
    // An item past the halt replays nothing: it holds no copy of the run's state.
    let item_bytes: Vec<usize> = (0..items)
        .map(|i| {
            if i * item <= halt {
                replay.item_bytes(i)
            } else {
                0
            }
        })
        .collect();
    let mut work = planes
        .chunks_mut(item / 64 * z_cols)
        .zip(columns.runs(item))
        .zip(m_slots)
        .enumerate()
        .collect::<Vec<_>>()
        .into_iter();
    let mut lasts: Vec<CycleJ> = Vec::with_capacity(items);
    for len in waves(&item_bytes, rayon::current_num_threads(), budget) {
        let wave: Vec<CycleJ> = work
            .by_ref()
            .take(len)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(
                |(i, ((planes, mut columns), (tau, m_cycles)))| -> Result<CycleJ, String> {
                    let first = i * item;
                    let (mut m, mut last) = (0usize, CycleJ::default());
                    let mut buf: Vec<CycleJ> = Vec::with_capacity(batch);
                    // The batch of cycles from `b0` into the planes, the columns and the M cycles.
                    let mut flush = |b0: usize, buf: &mut Vec<CycleJ>| -> Result<(), String> {
                        let chunks = buf.len() / 64;
                        let mut mcov = [0u64; BATCH / 64];
                        for (t, c) in buf.iter().enumerate() {
                            if c.mop != 0 {
                                mcov[t / 64] |= 1 << (t % 64);
                                if m == tau.len() {
                                    return Err(format!(
                                        "more M cycles from cycle {first} than the checkpoints count"
                                    ));
                                }
                                tau[m].write((b0 + t) as u32);
                                m_cycles[m].write(MCycle::of(c));
                                m += 1;
                            }
                            columns.put(b0 - first + t, c);
                        }
                        if b0 + buf.len() == t_len {
                            mcov[chunks - 1] ^= parity << 63;
                        }
                        let src = inputs.over(buf, &mcov[..chunks]);
                        for k in 0..chunks {
                            let w = b0 / 64 + k;
                            let z =
                                &mut planes[(w - first / 64) * z_cols..(w - first / 64 + 1) * z_cols];
                            match &stall_chunk {
                                Some(copy) if 64 * w > halt && w + 1 < words => z.copy_from_slice(copy),
                                _ => fill.fill(cpu, &src, k, z),
                            }
                        }
                        last = *buf.last().expect("a batch of cycles");
                        buf.clear();
                        Ok(())
                    };
                    let (mut next, mut failed) = (first, Ok(()));
                    let mut push = |c: CycleJ, buf: &mut Vec<CycleJ>| {
                        buf.push(c);
                        if buf.len() == batch {
                            // After a failed batch the item's later cycles are dropped: it returns the failure.
                            if failed.is_ok() {
                                failed = flush(next + 1 - batch, buf);
                            }
                            buf.clear();
                        }
                        next += 1;
                    };
                    let live = if first <= halt {
                        replay.item(table, i, item, halt, |c| push(c, &mut buf))?;
                        (first + item).min(halt + 1) - first
                    } else {
                        0
                    };
                    if live < item {
                        let c = stall.ok_or("padding without a stall")?;
                        (live..item).for_each(|_| push(c, &mut buf));
                    }
                    failed?;
                    if m != tau.len() {
                        return Err(format!(
                            "fewer M cycles from cycle {first} than the checkpoints count"
                        ));
                    }
                    Ok(last)
                },
            )
            .collect::<Result<_, String>>()?;
        lasts.extend(wave);
    }
    // A share no item ran on would be left unwritten.
    if lasts.len() != items {
        return Err(format!("{} of the {items} items ran", lasts.len()));
    }
    // SAFETY: item i's share is [m_at[i], m_at[i + 1]) less m_at[0], with m_at[0] = 0 (checked above) and
    // m_at[items] = count, so the shares cover [0, count); every item ran (checked just above) and wrote each of its
    // τ and M cycle entries (it counted them: exactly its share); a failed item returns before.
    unsafe {
        tau.set_len(count);
        m_cycles.set_len(count);
    }
    let last = *lasts.last().ok_or("an empty run")?;
    let Columns {
        fetch,
        ramrv,
        ramaddr,
        inc_ram,
        inc_reg,
        ports,
        addr,
        inc,
    } = columns;
    let ram_w = RamWitness {
        addr,
        inc,
        m0: entry.nonzero(),
    };
    let cpu = CpuWitness::new(
        Planes::dense(z_cols, words, planes),
        TraceJ::from_columns(n, fetch, ramrv, ramaddr, inc_ram, inc_reg, ports),
    );
    items_scope.end(None);
    Ok(Replayed {
        cpu,
        ram_w,
        t_len,
        tau,
        m_cycles,
        last,
    })
}

/// [`replayed_witness`]'s parts before the M table: the CPU and RAM witnesses, the run's M cycles with their indices
/// (ascending) and its last cycle.
struct Replayed {
    cpu: CpuWitness,
    ram_w: RamWitness,
    t_len: usize,
    tau: Vec<u32>,
    m_cycles: Vec<MCycle>,
    last: CycleJ,
}

impl Replayed {
    /// The run's witness, with its M tables of ℓ = `l`, ℓ′ = `lp` and general-row prefix ℓ_g = `l_g`
    /// ([`streamed_m_tables`]).
    fn finish(
        self,
        circuits: &CircuitsJ,
        l: usize,
        lp: usize,
        l_g: usize,
    ) -> Result<RunWitness, String> {
        let finish = crate::runtime::measure::scope("parts.w.finish", None);
        let Replayed {
            cpu,
            ram_w,
            t_len,
            tau,
            m_cycles,
            last,
        } = self;
        let (mplanes, tau, pair) = streamed_m_tables(
            circuits,
            &cpu.planes(),
            t_len,
            l,
            lp,
            l_g,
            tau,
            m_cycles,
            last,
        )?;
        finish.end(None);
        Ok(RunWitness {
            cpu,
            mplanes,
            tau,
            pair,
            ram_w,
        })
    }
}

/// The M tables of the streamed witness from its M cycles (`tau[j]` the index of `m_cycles[j]`, ascending) and the
/// run's last cycle: none without an M table (refused with M cycles). With a pair table (ℓ′) the M cycles are first
/// split by [`pairs::split`], and the single table takes the singles. The singles are put in [`prefix::order`], τ and
/// their cycles by the same permutation, as the stored run orders τ; τ is then padded with T − 1 to 2^ℓ rows (refused
/// with more M cycles than rows), its padding rows the last cycle's ([`m_table_of`], which refuses a general row beyond
/// the prefix of 2^ℓ_g rows). The CPU planes' mcov bit at T − 1 holds the padding parity already: (2^ℓ − singles) mod
/// 2 = (2^ℓ − M cycles) mod 2, as the pair table takes an even number of them, and mcov does not depend on the order.
/// The single table's planes and τ, and the pair table's τ′ and planes.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn streamed_m_tables(
    circuits: &CircuitsJ,
    cpu: &Planes,
    t_len: usize,
    l: usize,
    lp: usize,
    l_g: usize,
    mut tau: Vec<u32>,
    mut m_cycles: Vec<MCycle>,
    last: CycleJ,
) -> Result<(Planes, Vec<u32>, Option<(Vec<u32>, Planes)>), String> {
    let mut pair = None;
    if l == mtable::NO_TABLE {
        if !tau.is_empty() {
            return Err("M cycles without an M table".into());
        }
    } else {
        if lp != mtable::NO_TABLE {
            use rayon::prelude::*;
            let count = tau.len();
            let recs: Vec<MRecord> = tau
                .par_iter()
                .zip(m_cycles.par_iter())
                .map(|(&t, c)| MRecord {
                    t,
                    mop: c.mop,
                    rv1: c.rv1,
                    rv2: c.rv2,
                })
                .collect();
            let (singles, cycles, table) = pairs::split(&recs, &m_cycles, lp, l, t_len)?;
            debug_assert_eq!(
                ((1usize << l) - singles.len()) % 2,
                count % 2,
                "the padding parity at T − 1 is the unpaired one"
            );
            (tau, m_cycles, pair) = (singles, cycles, table.map(pair_witness));
        }
        if tau.len() > 1 << l {
            return Err("more M cycles than M rows".into());
        }
        let (order, _) = prefix::order(tau.len(), |j| prefix::is_general_mop(m_cycles[j].mop));
        (tau, m_cycles) = (
            prefix::permute(&tau, &order),
            prefix::permute(&m_cycles, &order),
        );
        tau.resize(1 << l, (t_len - 1) as u32);
    }
    let m = m_table_of(circuits, cpu, tau, l_g, |j, _| {
        m_cycles.get(j).map_or(last, |c| c.cycle())
    })?;
    Ok((m.planes(&circuits.m), m.tau, pair))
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
/// Inc_ram (J6.3), and M0's nonzero words at the
/// entry state.
pub fn ram_witness(cycles: &[CycleJ], entry: &WindowRam) -> RamWitness {
    RamWitness {
        addr: cycles.iter().map(|c| if c.memory_access { c.ramaddr as u32 } else { 0 }).collect(),
        inc: cycles.iter().map(|c| c.inc_ram).collect(),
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

    /// The parts built in parallel from the run's checkpoints are the stored run's, word for word: CPU planes, trace
    /// columns, M planes and τ, the RAM witness and G (guests with M rows, inline advice and advice-tape writes; in
    /// committed mode, which holds programs of any size).
    #[test]
    fn replayed_parts_equal_the_stored_runs() {
        type B = crate::pcs::hash::DefaultHash;
        let scratch = std::env::temp_dir().join(format!("replayed-parts-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let env = crate::pcs::KeyEnv { scratch: &scratch };
        for name in [
            "fibonacci",
            "advice-consumer",
            "advice-demo",
            "sha2-ex",
            "secp256k1-ecdsa-verify",
        ] {
            let (elf, config, fixture) = crate::zkvm::prover::testkit::corpus_guest(name);
            let pre =
                || Preprocessed::<B>::committed(&elf, config, STANDARD_PROVIDERS, &env).unwrap();
            let (stored, stored_facts, run, _) = pre().assemble(&fixture, None, true).unwrap();
            assert!(run.is_some(), "{name}: the stored run");
            let (parts, facts, _) = pre().parts(&fixture).unwrap();
            assert_eq!(facts, stored_facts, "{name}: the facts");
            let same = |a: &Planes, b: &Planes| {
                a.z_cols == b.z_cols
                    && a.words == b.words
                    && a.is_dense()
                    && b.is_dense()
                    && a.dense_words() == b.dense_words()
            };
            assert!(
                same(&parts.cpu.planes(), &stored.cpu.planes()),
                "{name}: the CPU planes"
            );
            assert!(
                parts.cpu.trace == stored.cpu.trace,
                "{name}: the trace columns"
            );
            assert!(
                same(&parts.mplanes, &stored.mplanes),
                "{name}: the M planes"
            );
            assert_eq!(parts.tau, stored.tau, "{name}: τ");
            let pair = match (&parts.pair, &stored.pair) {
                (None, None) => true,
                (Some((ta, pa)), Some((tb, pb))) => ta == tb && same(pa, pb),
                _ => false,
            };
            assert!(pair, "{name}: the pair table");
            let ram = |r: &RamWitness| {
                (
                    r.addr.clone(),
                    r.inc.clone(),
                    r.m0.clone(),
                )
            };
            assert!(
                ram(&parts.ram_w) == ram(&stored.ram_w),
                "{name}: the RAM witness"
            );
            assert!(parts.slots_w.words == stored.slots_w.words, "{name}: G");
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// The items run in waves whose `threads` largest items fit the budget, one item at least per wave.
    #[test]
    fn waves_hold_the_items_running_at_once_within_the_budget() {
        assert_eq!(waves(&[1, 1, 1, 1], 2, 2), vec![4]);
        assert_eq!(waves(&[1, 1, 1, 1], 4, 2), vec![2, 2]);
        assert_eq!(waves(&[5, 1, 1], 2, 4), vec![1, 2]);
        assert_eq!(waves(&[1, 3, 1, 3], 1, 3), vec![4]);
        assert_eq!(waves(&[2, 2, 0, 0], 8, 0), vec![1, 1, 2]);
        assert_eq!(waves(&[], 4, 1), Vec::<usize>::new());
    }

    /// The witness built from checkpoints every 64 cycles, one item at a time (a zero memory budget: one wave per
    /// item), is the stored run's, word for word: CPU planes, trace columns, M planes and τ, the pair table, and the RAM
    /// witness. Checkpoints that count M cycles before cycle 0 are refused.
    #[test]
    fn replayed_witness_in_waves_equals_the_stored_run() {
        type B = crate::pcs::hash::DefaultHash;
        let scratch = std::env::temp_dir().join(format!("replayed-waves-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let env = crate::pcs::KeyEnv { scratch: &scratch };
        for name in [
            "fibonacci",
            "advice-demo",
            "sha2-ex",
            "secp256k1-ecdsa-verify",
        ] {
            let (elf, config, fixture) = crate::zkvm::prover::testkit::corpus_guest(name);
            let Preprocessed {
                record, key, table, ..
            } = Preprocessed::<B>::committed(&elf, config, STANDARD_PROVIDERS, &env).unwrap();
            let (setup, window) = Setup::of(&record, &table, key.n_max).unwrap();
            let regions = |_| super::super::ram::masks::Masks::new(&window);
            let trace = super::super::guest_trace::GuestTrace::generate(
                &record,
                &fixture,
                &table,
                1 << key.n_max,
            )
            .unwrap();
            let (facts, run) = super::super::honest::collect_run(
                &setup,
                &table,
                regions,
                &fixture,
                Some(&mut trace.reader()),
            )
            .unwrap();
            let (again, replay) = super::super::honest::run_checkpointed_with(
                &setup,
                &table,
                regions,
                &fixture,
                Some(trace.reader()),
                64,
                512,
                super::super::honest::CHECKPOINT_BYTES,
            )
            .unwrap();
            assert_eq!(again, facts, "{name}: the facts");
            assert!(replay.checkpoints.len() > 1, "{name}: several items");
            let circuits = CircuitsJ::new(
                facts.n,
                facts.l_ram,
                table.w_pc(),
                table.ops,
                facts.l != mtable::NO_TABLE,
            )
            .unwrap();
            let layout = &record.layout;
            let entry = entry_ram(
                &record.image.loaded,
                layout,
                &fixture.input,
                &fixture.trusted_advice,
                &fixture.untrusted_advice,
                facts.l_ram,
            );
            let stored = RunWitness::of_cycles(
                &circuits,
                &table,
                &run.cycles,
                facts.l,
                facts.lp,
                facts.l_g,
                &entry,
            )
            .unwrap();
            let waved = replayed_witness(&circuits, &table, &facts, &replay, &entry, 0)
                .unwrap()
                .finish(&circuits, facts.l, facts.lp, facts.l_g)
                .unwrap();
            let same = |a: &Planes, b: &Planes| {
                a.z_cols == b.z_cols
                    && a.words == b.words
                    && a.is_dense()
                    && b.is_dense()
                    && a.dense_words() == b.dense_words()
            };
            assert!(
                same(&waved.cpu.planes(), &stored.cpu.planes()),
                "{name}: the CPU planes"
            );
            assert!(
                waved.cpu.trace == stored.cpu.trace,
                "{name}: the trace columns"
            );
            assert!(
                same(&waved.mplanes, &stored.mplanes),
                "{name}: the M planes"
            );
            assert_eq!(waved.tau, stored.tau, "{name}: τ");
            let pair = match (&waved.pair, &stored.pair) {
                (None, None) => true,
                (Some((ta, pa)), Some((tb, pb))) => ta == tb && same(pa, pb),
                _ => false,
            };
            assert!(pair, "{name}: the pair table");
            let ram = |r: &RamWitness| {
                (
                    r.addr.clone(),
                    r.inc.clone(),
                    r.m0.clone(),
                )
            };
            assert!(
                ram(&waved.ram_w) == ram(&stored.ram_w),
                "{name}: the RAM witness"
            );
            // Checkpoints counting an M cycle before cycle 0 (every count one more) would leave τ's last entry
            // unwritten: refused before any item runs.
            let mut shifted = replay;
            for ck in &mut shifted.checkpoints {
                ck.m_before += 1;
            }
            shifted.m_cycles += 1;
            assert_eq!(
                replayed_witness(&circuits, &table, &facts, &shifted, &entry, 0)
                    .err()
                    .as_deref(),
                Some("the first checkpoint counts M cycles before it"),
                "{name}: M cycles before cycle 0"
            );
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn fibonacci_frontend_rejects_tampered_program() {
        let (elf, config, fixture) = crate::zkvm::prover::testkit::corpus_guest("fibonacci");
        let (parts, _, run) = parts_and_run_from_elf::<crate::pcs::hash::DefaultHash>(&elf, config, &fixture, STANDARD_PROVIDERS)
            .expect("assemble Fibonacci");
        let digest = crate::zkvm::statement::statement_digest(&[0; 32], &[0; 32], &parts.statement);
        let mut tr = crate::protocol::jt::prover(&digest);
        let public = parts.public();
        let proof = frontend::prove(&mut tr, &public, &parts.witness()).expect("prove Fibonacci");
        let lanes = proof.lane_sections();
        let mut verifier = crate::protocol::jt::verifier(&digest, tr.narg());
        assert_eq!(frontend::verify(&mut verifier, &public, lanes).unwrap(), proof.claims);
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
        assert!(frontend::verify(&mut verifier, &public, lanes).and_then(|_| verifier.finish()).is_err());
    }

    /// The threads of the tracer and of the first pass, as each entered them, in the call of `parts` from a plain
    /// thread (beside the tracer: two threads) and from a worker of the prover's pool (both on that worker).
    #[test]
    fn parts_runs_the_first_pass_beside_the_tracer_unless_called_on_the_prover_pool() {
        use crate::zkvm::prover::guest_trace::entries;
        type B = crate::pcs::hash::DefaultHash;
        let scratch = std::env::temp_dir().join(format!("parts-threads-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let env = crate::pcs::KeyEnv { scratch: &scratch };
        let (elf, config, fixture) = crate::zkvm::prover::testkit::corpus_guest("fibonacci");
        let pre = || Preprocessed::<B>::committed(&elf, config, STANDARD_PROVIDERS, &env).unwrap();
        let threads = |seen: Vec<(&'static str, std::thread::ThreadId)>| match seen[..] {
            [("tracer", tracer), ("first pass", first)] | [("first pass", first), ("tracer", tracer)] => (tracer, first),
            _ => panic!("one tracer and one first pass: {seen:?}"),
        };

        let plain = std::thread::current().id();
        entries::take(&fixture);
        pre().parts(&fixture).unwrap();
        let (tracer, first) = threads(entries::take(&fixture));
        assert_ne!(tracer, first, "from a plain thread: the first pass beside the tracer");
        assert!(tracer != plain && first != plain, "on the prover's threads");

        let (worker, seen) = crate::runtime::workers::install("prover::assemble::tests::parts_threads", || {
            let pre = pre();
            entries::take(&fixture);
            pre.parts(&fixture).unwrap();
            (std::thread::current().id(), entries::take(&fixture))
        });
        assert_eq!(seen, [("tracer", worker), ("first pass", worker)], "from a worker of the pool: both on it, in turn");
        let _ = std::fs::remove_dir_all(&scratch);
    }
}
