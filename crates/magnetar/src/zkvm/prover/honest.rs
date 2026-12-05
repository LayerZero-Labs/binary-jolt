//! The honest prover's run (J5.7, J2.3): execute to the tracer's halt, pad to T with the stall, and
//! choose the least admitted n, L, d_U and the M tables' (ℓ, ℓ′) (`mtable::pairs::choose`: no M table for a run without
//! M cycles, the design C pair table where it pays, ℓ′ = 0 otherwise) and the single table's general-row prefix ℓ_g
//! (`mtable::prefix::choose_l_g`).

use super::advice_source::{HonestHost, HostState};
use super::exec::{
    pad_stream, run_cycle, stream_rows, CycleJ, MachineJ, Regions, RunJ, Stop, WindowRam, CODE_BASE,
};
use super::guest_trace::TraceReader;
use super::params::{Backend, ProgramKey, ProgramRecord, ProofParams, Refusal};
use super::ram::masks::Masks;
use super::ram::window::Window;
use super::table::TableJ;
use crate::subprotocols::bitz::Profile;
use crate::zkvm::jolt_eei::layout::Layout;
use crate::zkvm::jolt_eei::Fixture;
use crate::subprotocols::mtable;
use crate::subprotocols::mtable::pairs;
use crate::subprotocols::router::rows::FetchTable;

/// The parameter set's choices the run does not make (J4.1): the BitZ profile and the backend. Jolt's A mode is 1.
#[derive(Clone, Copy, Debug)]
pub struct RunOptions {
    pub bitz: Profile,
    pub backend: Backend,
}

/// An honest Jolt run and its proof parameters. The statement (J4.3) is the caller's: inputs = the fixture's,
/// outputs and p = `honest.outputs` and `honest.panic`, d_U = `honest.d_u`, C_T from the trusted advice.
#[derive(Clone, Debug)]
pub struct HonestRun {
    /// The run padded to T = 2^n cycles, its least n, L, ℓ, ℓ′ and d_U, the output bytes and p.
    pub honest: HonestJ,
    /// n, L, ℓ, ℓ′ of the run with the options' profile and backend, A mode 1.
    pub params: ProofParams,
    /// Cycles to the halting step (before the stall padding).
    pub cycles: u64,
}

/// J5.7's honest run adapts the pinned Jolt guest trace using Π's entry,
/// verifier image, text and layout, the table's w_pc and P, S1's range [N_MIN, n_max(Π)], S2's [L_lo(Π), L_hi(Π)]
/// (J14.1), and J6.3's masks over the window at L_hi (on the indices below 2^L, for the L the run chooses, they are
/// L's masks). The key and the table must be the record's (J4.2: the key's copy of Π and of the table builder's
/// outputs). Refused (typed) where the run leaves J14's limits, as J2 reports its faults.
pub fn run(record: &ProgramRecord, key: &ProgramKey, table: &TableJ, fixture: &Fixture, opts: RunOptions) -> Result<HonestRun, Refusal> {
    let img = &record.image;
    let text = (img.text_start, img.text_end);
    if (key.entry, key.text_start, key.text_end, key.config, key.n_max, key.mode)
        != (img.entry, text.0, text.1, record.config, record.n_max, record.mode)
    {
        return Err(Refusal { row: "J4.2", why: "the program key is not the record's".into() });
    }
    if (key.w_f, key.j_g, key.r_pool, key.ops) != (table.w_f, table.j_g, table.r_pool, table.ops) {
        return Err(Refusal { row: "J4.2", why: "the program key is not the table's".into() });
    }
    let (setup, window) = Setup::of(record, table, key.n_max)?;
    let regions = |_| Masks::new(&window);
    let trace_error = |why| Refusal { row: "S1", why };
    let trace =
        super::guest_trace::GuestTrace::generate(record, fixture, table, 1usize << key.n_max)
            .map_err(trace_error)?;
    let (facts, run) = collect_run(&setup, table, regions, fixture, Some(&mut trace.reader()))?;
    trace.check_outcome(&facts).map_err(trace_error)?;
    let honest = HonestJ::from_run(facts, run);
    let params =
        ProofParams { n: honest.n, l_ram: honest.l_ram, l: honest.l, lp: honest.lp, l_g: honest.l_g, bitz: opts.bitz, a_mode: 1, backend: opts.backend };
    Ok(HonestRun { cycles: honest.run.halt_cycle as u64, honest, params })
}

/// ⌈log2 x⌉ for x >= 1.
fn ceil_log2(x: u64) -> u32 {
    64 - x.saturating_sub(1).leading_zeros()
}

/// S1 (J14.2, J2.3): the least n in [n_min, n_max] whose trace holds the run, the halting step at a cycle below
/// T = 2^n, and whose M table (2^ℓ rows, ℓ <= n: rv64m.md M4, at most T M cycles) holds its `m_cycles` M cycles under
/// the operation set `ops`. Refused (a prover error) when no n up to n_max does.
///
/// ℓ = n is taken at every such n, n_max included. Its G (J10.2) has up to 2^(n+3) carriers, which the slot layout
/// checks against the backend's rows and `pcs::MAX_LOG_CARRIERS` (`slots::SlotLayout::for_program`: a typed J14.4
/// refusal before the transcript). Padding to n + 1 would keep the M, pair and U components and double the CPU part,
/// so its G has at least as many carriers: where ℓ = n has no row, n + 1 has none either.
pub fn choose_n(halt_cycle: u64, m_cycles: usize, ops: u16, n_min: usize, n_max: usize) -> Result<usize, Refusal> {
    let by_halt = ceil_log2(halt_cycle + 1) as usize;
    let mut n = n_min.max(by_halt).max(1);
    while n <= n_max {
        if mtable::choose_l(n, ops, m_cycles).is_some() {
            return Ok(n);
        }
        n += 1;
    }
    Err(Refusal { row: "S1", why: format!("the run needs more than 2^{n_max} cycles (halt at cycle {halt_cycle}, {m_cycles} M cycles)") })
}

/// S2 (J14.2, J6.1): the least L in [l_lo, l_hi] whose window holds every doubleword the run accesses (the largest
/// window index `max_index`; none without an access). Refused when the accesses leave the largest window (N6).
pub fn choose_l_ram(max_index: Option<u64>, l_lo: u32, l_hi: u32) -> Result<u32, Refusal> {
    let need = max_index.map_or(0, |k| ceil_log2(k + 1));
    let l = l_lo.max(need);
    if l <= l_hi {
        Ok(l)
    } else {
        Err(Refusal { row: "S2", why: format!("an access at window index {} needs L = {l} > L_hi = {l_hi}", max_index.unwrap_or(0)) })
    }
}

/// S7 (J7.2): the declared untrusted length of a string of `len` bytes in a region of s_U bytes: none without a
/// string, else d_U = log2 D with D = max(8, the least power of two >= len). Refused when D exceeds s_U.
pub fn choose_d_u(len: usize, s_u: u64) -> Result<Option<u32>, Refusal> {
    if len == 0 {
        return Ok(None);
    }
    let d_u = 3.max(ceil_log2(len as u64));
    if 1u64 << d_u <= s_u {
        Ok(Some(d_u))
    } else {
        Err(Refusal { row: "S7", why: format!("an untrusted string of {len} bytes needs D = 2^{d_u} > s_U = {s_u}") })
    }
}

/// The M cycles of a run (cycles of M rows, the M extension) and the largest window index it accesses.
pub fn run_stats(r: &RunJ) -> (usize, Option<u64>) {
    let cycles = &r.cycles[..=r.halt_cycle];
    let m = cycles.iter().filter(|c| c.mop != 0).count();
    let k = cycles.iter().filter(|c| c.memory_access).map(|c| c.ramaddr).max();
    (m, k)
}

/// The window RAM at entry (J6.2: M0): the verifier image (its loaded runs in section-header
/// order, a later run winning, J5.3), the inputs and the two advice strings at their regions (J5.3, J7); zero
/// elsewhere.
pub fn entry_ram(loaded: &[(u64, Vec<u8>)], layout: &Layout, input: &[u8], trusted: &[u8], untrusted: &[u8], l: u32) -> WindowRam {
    let io_start = layout.io_start();
    let inputs = [(layout.input_start, input), (layout.trusted_advice_start, trusted), (layout.untrusted_advice_start, untrusted)];
    let segments: Vec<(u64, &[u8])> =
        loaded.iter().map(|(a, run)| (*a, run.as_slice())).chain(inputs).filter(|(_, bytes)| !bytes.is_empty()).collect();
    // A segment in the address space's last doubleword (or past its end) has no span end below 2^64: such a layout
    // (never a checked one) is built a byte at a time, as before the spans.
    if segments.iter().any(|&(a, bytes)| a.checked_add(bytes.len() as u64 + 7).is_none()) {
        return entry_ram_by_bytes(&segments, io_start, l);
    }
    let mut ram = WindowRam::new(io_start, l);
    // The doublewords the segments cover, as disjoint ascending spans of bytes: each segment is copied into its span
    // in order, so a later byte at an address wins.
    let mut covers: Vec<(u64, u64)> = segments.iter().map(|&(a, bytes)| (a & !7, (a + bytes.len() as u64 + 7) & !7)).collect();
    covers.sort_unstable();
    let mut spans: Vec<(u64, Vec<u8>)> = Vec::new();
    for (lo, hi) in covers {
        match spans.last_mut() {
            Some((at, span)) if lo <= *at + span.len() as u64 => {
                let len = span.len().max((hi - *at) as usize);
                span.resize(len, 0);
            }
            _ => spans.push((lo, vec![0; (hi - lo) as usize])),
        }
    }
    for (a, bytes) in segments {
        let i = spans.partition_point(|(at, _)| *at <= a) - 1;
        let (at, span) = &mut spans[i];
        let o = (a - *at) as usize;
        span[o..o + bytes.len()].copy_from_slice(bytes);
    }
    for (at, span) in &spans {
        for (j, word) in span.chunks_exact(8).enumerate() {
            let w = u64::from_le_bytes(word.try_into().expect("8 bytes"));
            if let Some(k) = ram.index(at + 8 * j as u64) {
                ram.set(k, w);
            }
        }
    }
    ram
}

/// [`entry_ram`] of the nonempty `segments` (in order, a later byte winning) a byte at a time: each byte into its
/// doubleword of an ordered map, then every doubleword the window holds, in ascending order.
fn entry_ram_by_bytes(segments: &[(u64, &[u8])], io_start: u64, l: u32) -> WindowRam {
    let mut ram = WindowRam::new(io_start, l);
    let mut words: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    for &(start, bytes) in segments {
        for (i, &b) in bytes.iter().enumerate() {
            let a = start + i as u64;
            let w = words.entry(a & !7).or_insert(0);
            *w = *w & !(0xff << (8 * (a & 7))) | (b as u64) << (8 * (a & 7));
        }
    }
    for (a, w) in words {
        if let Some(k) = ram.index(a) {
            ram.set(k, w);
        }
    }
    ram
}

/// An honest Jolt run and its least admitted parameters (J2.3, J14.2), over any code table and regions.
#[derive(Clone, Debug)]
pub struct HonestJ {
    /// The run, padded with the stall to T = 2^n cycles.
    pub run: RunJ,
    pub n: usize,
    /// L: the least admitted window holding every access.
    pub l_ram: u32,
    /// ℓ (the single M table; `mtable::NO_TABLE` for a run without M cycles, whatever P) and ℓ′ (the pair table of
    /// design C, `NO_TABLE` without one): `mtable::pairs::choose`'s, which pairs MUL/MULHU on equal operands where that
    /// commits fewer M bits (J2.3 admits any (ℓ, ℓ′) with a satisfying assignment).
    pub l: usize,
    pub lp: usize,
    /// ℓ_g: the single table's general-row prefix (`mtable::prefix::choose_l_g`: the least holding its general rows,
    /// MULH, MULHSU and the divisions; `NO_TABLE` without an M table).
    pub l_g: usize,
    /// The declared untrusted length (J7.2).
    pub d_u: Option<u32>,
    /// The output region's bytes at the halt (s_out of them) and the panic flag.
    pub outputs: Vec<u8>,
    pub panic: bool,
}

/// What [`run_with`] needs of the program and the parameter set's ranges.
#[derive(Clone, Copy)]
pub struct Setup<'a> {
    /// e_entry, the verifier image's loaded runs in section-header order (`Image::loaded`), the text range.
    pub entry: u64,
    pub loaded: &'a [(u64, Vec<u8>)],
    pub text: (u64, u64),
    pub layout: &'a Layout,
    /// w_pc of the table and its operation set P (the OR of `mop`).
    pub w_pc: u32,
    pub ops: u16,
    /// S1's and S2's ranges: N_MIN..=n_max(Π), L_lo(Π)..=L_hi(Π).
    pub n_range: (usize, usize),
    pub l_range: (u32, u32),
}

impl<'a> Setup<'a> {
    /// A record's run under its code table and n_max, with the largest window (L_hi), whose masks the run executes
    /// under.
    pub fn of(record: &'a ProgramRecord, table: &TableJ, n_max: u8) -> Result<(Self, Window), Refusal> {
        let img = &record.image;
        let text = (img.text_start, img.text_end);
        let (l_lo, window) = Window::largest(&record.layout, text)?;
        let setup = Setup {
            entry: img.entry,
            loaded: &img.loaded,
            text,
            layout: &record.layout,
            w_pc: table.w_pc(),
            ops: table.ops,
            n_range: (crate::pcs::N_MIN, n_max as usize),
            l_range: (l_lo, window.l),
        };
        Ok((setup, window))
    }
}

/// J5.7's honest trace for a fixture: run the semantics from the entry state to the tracer's halt (the J4x executor
/// over `table`), then choose the least n holding the run (S1) and pad with the stall to 2^n; choose the least L
/// holding every access (S2), (ℓ, ℓ′) from the M cycles by the pairing rule (`mtable::pairs::choose`: no M table without
/// M cycles; MUL/MULHU pairs on equal operands in a pair table of 2^ℓ′ slots where that commits fewer M bits, the other
/// M cycles in the single table of 2^ℓ rows), ℓ_g from its general rows (`mtable::prefix::choose_l_g`), and d_U (S7).
/// The statement's outcome is the device's
/// output bytes and panic flag p (S4, S5).
///
/// The RAM policy is independent of the exit kind. For compatibility the
/// region factory still receives its original boolean argument.
pub fn run_with<T: FetchTable + ?Sized, R: Regions>(s: &Setup, table: &T, regions: impl Fn(bool) -> R, fixture: &Fixture) -> Result<HonestJ, Refusal> {
    let (facts, run) = collect_run(s, table, regions, fixture, None)?;
    Ok(HonestJ::from_run(facts, run))
}

impl HonestJ {
    fn from_run(f: RunFacts, run: RunJ) -> Self {
        Self { run, n: f.n, l_ram: f.l_ram, l: f.l, lp: f.lp, l_g: f.l_g, d_u: f.d_u, outputs: f.outputs, panic: f.panic }
    }
}

pub(super) fn collect_run<T: FetchTable + ?Sized, R: Regions>(
    s: &Setup,
    table: &T,
    regions: impl Fn(bool) -> R,
    fixture: &Fixture,
    trace: Option<&mut TraceReader<'_>>,
) -> Result<(RunFacts, RunJ), Refusal> {
    let mut cycles = Vec::new();
    let f = run_with_trace(s, table, regions, fixture, trace, |c| cycles.push(c))?;
    let run = RunJ { cycles, halt_cycle: f.halt_cycle, steps: f.steps };
    Ok((f, run))
}

/// What an honest run leaves the statement, the parameters and the caller once its witness is built: [`HonestJ`]
/// without its cycles (128 B each: 17 GB at 2^27; G5's M0 and M4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunFacts {
    pub n: usize,
    /// L: the least admitted window holding every access.
    pub l_ram: u32,
    /// ℓ and ℓ′ (`mtable::NO_TABLE` without a table), and ℓ_g (the single table's general-row prefix).
    pub l: usize,
    pub lp: usize,
    pub l_g: usize,
    /// The declared untrusted length (J7.2).
    pub d_u: Option<u32>,
    /// The output region's bytes at the halt (s_out of them) and the panic flag.
    pub outputs: Vec<u8>,
    pub panic: bool,
    /// The index of the cycle that executes the halting instruction first (`exec::stream_to_halt`'s halt cycle) and
    /// the guest instructions to the halt (Jolt's steps).
    pub halt_cycle: usize,
    pub steps: u64,
}

impl RunFacts {
    /// The facts of a run with its cycles.
    pub fn of(h: &HonestJ) -> RunFacts {
        RunFacts {
            n: h.n,
            l_ram: h.l_ram,
            l: h.l,
            lp: h.lp,
            l_g: h.l_g,
            d_u: h.d_u,
            outputs: h.outputs.clone(),
            panic: h.panic,
            halt_cycle: h.run.halt_cycle,
            steps: h.run.steps,
        }
    }
}

/// [`run_with`] with the run's cycles, padded with the stall to T = 2^n, streamed to `sink` in order as they are
/// executed, so the run needs memory for the machine only. The executor is deterministic: a second call with the same
/// arguments streams the same cycles and returns the same facts.
pub(super) fn run_with_trace<T: FetchTable + ?Sized, R: Regions>(
    s: &Setup,
    table: &T,
    regions: impl Fn(bool) -> R,
    fixture: &Fixture,
    trace: Option<&mut TraceReader<'_>>,
    sink: impl FnMut(CycleJ),
) -> Result<RunFacts, Refusal> {
    Ok(run_core(
        s,
        table,
        regions,
        fixture,
        trace,
        |_, _, _, _| {},
        sink,
        false,
    )?
    .0)
}

/// A state of the run before its cycle `at`: the machine, the host and the trace's reader. [`Replay::item`] continues
/// the run from it.
pub(super) struct Checkpoint<'a> {
    pub at: usize,
    /// The M cycles before it.
    pub m_before: usize,
    /// The RAM pages the run allocated before it ([`WindowRam::made_pages`]).
    made_before: u64,
    machine: MachineJ,
    host: HostState,
    trace: Option<TraceReader<'a>>,
}

/// Checkpoints are kept at every multiple of `every` cycles (from [`CHECKPOINT_MIN`] cycles); when a new one would make
/// more than [`CHECKPOINTS`], every other one is dropped and `every` doubles.
const CHECKPOINT_MIN: usize = 1 << 12;
const CHECKPOINTS: usize = 512;
/// The memory the checkpoints may hold (1 GiB): their RAM page tables and the RAM pages they hold beyond the run's
/// own. A run over a larger window, or whose writes copy more pages, keeps fewer.
pub(super) const CHECKPOINT_BYTES: usize = 1 << 30;

/// What the witness pass needs of a run besides its facts: checkpoints at every multiple of `every` cycles up to the
/// halt, the host's tape at the end, the run's first stall cycle (`None` when the halting step is the last cycle),
/// the M cycles up to the halt, and what the run executed under (the masks and the panic doubleword's index).
pub(super) struct Replay<'a, R> {
    pub every: usize,
    pub checkpoints: Vec<Checkpoint<'a>>,
    tape: Vec<u8>,
    pub stall: Option<CycleJ>,
    pub m_cycles: usize,
    /// The RAM pages the run allocated in all.
    made: u64,
    regions: R,
}

impl<'a, R: Regions> Replay<'a, R> {
    /// A bound on the memory [`Self::item`] `i` takes: its copy of the RAM's page table and of the tape, and the pages
    /// the run allocated from checkpoint `i` to the next (the item writes the same doublewords from the same state, so
    /// it copies or allocates at most those pages; a page the run wrote between two dropped checkpoints counts twice).
    pub fn item_bytes(&self, i: usize) -> usize {
        let ck = &self.checkpoints[i];
        let made = self
            .checkpoints
            .get(i + 1)
            .map_or(self.made, |next| next.made_before)
            - ck.made_before;
        made as usize * WindowRam::PAGE_BYTES + ck.machine.ram.table_bytes() + ck.host.tape_len()
    }

    /// The cycles from checkpoint `i` up to the halt, at most `len` of them, to `sink`; then whether the run's state
    /// is checkpoint `i + 1`'s (at its pc_F, cells, instruction row, host and trace position) when that checkpoint
    /// exists. The same cycles as the run that took the checkpoints: [`run_cycle`] from the same state.
    pub fn item<T: FetchTable + ?Sized>(
        &self,
        table: &T,
        i: usize,
        len: usize,
        halt_cycle: usize,
        mut sink: impl FnMut(CycleJ),
    ) -> Result<(), String> {
        let ck = &self.checkpoints[i];
        let (mut m, mut host, mut trace) = (
            ck.machine.clone(),
            ck.host.resume(&self.tape),
            ck.trace.clone(),
        );
        let end = (ck.at + len).min(halt_cycle + 1);
        for t in ck.at..end {
            let c = run_cycle(
                &mut m,
                table,
                &self.regions,
                &mut host,
                trace.as_mut(),
            )
            .map_err(|u| format!("the witness pass's run stops at cycle {t}: {u:?}"))?;
            sink(c);
        }
        if let Some(next) = self.checkpoints.get(i + 1).filter(|next| next.at == end) {
            let same = m.same_point(&next.machine)
                && host.state() == next.host
                && trace.as_ref().map(TraceReader::position)
                    == next.trace.as_ref().map(TraceReader::position);
            if !same {
                return Err(format!(
                    "the witness pass's run differs from the first at cycle {end}"
                ));
            }
        }
        Ok(())
    }
}

/// [`run_with_trace`] without its sink, keeping what [`Replay`] needs: a checkpoint before every cycle at a multiple
/// of `every` (the least power of two from [`CHECKPOINT_MIN`] that keeps at most [`CHECKPOINTS`] within
/// [`CHECKPOINT_BYTES`]) up to the halt. The
/// stall padding is not streamed: its cycles are all the first one.
pub(super) fn run_checkpointed<'a, T: FetchTable + ?Sized, R: Regions>(
    s: &Setup,
    table: &T,
    regions: impl Fn(bool) -> R,
    fixture: &Fixture,
    trace: Option<TraceReader<'a>>,
) -> Result<(RunFacts, Replay<'a, R>), Refusal> {
    run_checkpointed_with(
        s,
        table,
        regions,
        fixture,
        trace,
        CHECKPOINT_MIN,
        CHECKPOINTS,
        CHECKPOINT_BYTES,
    )
}

/// [`run_checkpointed`] from a checkpoint every `every` cycles (a power of two, at least 64), keeping at most `kept`
/// within `budget` bytes (more than two of them only when they fit).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_checkpointed_with<'a, T: FetchTable + ?Sized, R: Regions>(
    s: &Setup,
    table: &T,
    regions: impl Fn(bool) -> R,
    fixture: &Fixture,
    trace: Option<TraceReader<'a>>,
    every: usize,
    kept: usize,
    budget: usize,
) -> Result<(RunFacts, Replay<'a, R>), Refusal> {
    #[cfg(test)]
    super::guest_trace::entries::record("first pass", fixture);
    assert!(
        every.is_power_of_two() && every >= 64 && kept >= 2,
        "checkpoints at multiples of whole chunks"
    );
    let mut trace = trace;
    let mut every = every;
    let mut checkpoints: Vec<Checkpoint<'a>> = Vec::new();
    // The RAM pages the checkpoints hold beyond the run's own are at most the run's page copies less `settled`: a copy
    // leaves at most one page to the checkpoints, and dropping checkpoints only frees pages. When that bound exceeds
    // the budget, the pages are counted exactly and `settled` is reset to the copies the count leaves out; the
    // checkpoints are thinned unless they take at most half the budget, so a count that keeps them all is followed
    // by half the budget's worth of copies before the next (and a count that thins them doubles `every`).
    let mut settled = 0u64;
    // The M cycles so far (the sink sees cycle n before `at_cycle` sees n + 1).
    let m_seen = std::cell::Cell::new(0usize);
    let at_cycle = |n: usize, m: &MachineJ, host: &HonestHost, reader: Option<&TraceReader<'a>>| {
        if !n.is_multiple_of(every) {
            return;
        }
        // The checkpoints' memory with the one taken now: page tables and pages held.
        let bytes = |pages: u64, kept: usize| {
            pages as usize * WindowRam::PAGE_BYTES + (kept + 1) * m.ram.table_bytes()
        };
        let mut thin = checkpoints.len() == kept;
        if !thin
            && checkpoints.len() > 2
            && bytes(m.ram.copied_pages() - settled, checkpoints.len()) > budget
        {
            let held = m
                .ram
                .pages_beyond(checkpoints.iter().map(|c| &c.machine.ram))
                as u64;
            settled = m.ram.copied_pages() - held;
            thin = bytes(held, checkpoints.len()) > budget / 2;
        }
        if thin {
            // Keep the multiples of 2·every (the even positions).
            let mut i = 0;
            checkpoints.retain(|_| {
                i += 1;
                i % 2 == 1
            });
            every *= 2;
            if !n.is_multiple_of(every) {
                return;
            }
        }
        checkpoints.push(Checkpoint {
            at: n,
            m_before: m_seen.get(),
            made_before: m.ram.made_pages(),
            machine: m.clone(),
            host: host.state(),
            trace: reader.cloned(),
        });
    };
    let m = crate::runtime::measure::scope("parts.facts", None);
    let count = |c: CycleJ| m_seen.set(m_seen.get() + (c.mop != 0) as usize);
    let (facts, end) = run_core(
        s,
        table,
        &regions,
        fixture,
        trace.as_mut(),
        at_cycle,
        count,
        true,
    )?;
    m.end(None);
    Ok((
        facts,
        Replay {
            every,
            checkpoints,
            tape: end.tape,
            stall: end.stall,
            m_cycles: end.m_cycles,
            made: end.made,
            regions: regions(true),
        },
    ))
}

/// The end of [`run_core`]'s run besides its facts.
struct RunEnd {
    tape: Vec<u8>,
    stall: Option<CycleJ>,
    m_cycles: usize,
    /// The RAM pages the run allocated ([`WindowRam::made_pages`]).
    made: u64,
}

/// [`run_with_trace`] with `at_cycle(n, machine, host, trace)` before each cycle n up to the halt. With `first_stall`,
/// the padding stops after its first cycle (the machine and host end as after the whole padding: its later cycles
/// are copies).
#[allow(clippy::too_many_arguments)]
fn run_core<'a, T: FetchTable + ?Sized, R: Regions>(
    s: &Setup,
    table: &T,
    regions: impl Fn(bool) -> R,
    fixture: &Fixture,
    trace: Option<&mut TraceReader<'a>>,
    at_cycle: impl FnMut(usize, &MachineJ, &HonestHost, Option<&TraceReader<'a>>),
    mut sink: impl FnMut(CycleJ),
    first_stall: bool,
) -> Result<(RunFacts, RunEnd), Refusal> {
    let layout = s.layout;
    let (n_min, n_max) = s.n_range;
    let (l_lo, l_hi) = s.l_range;
    let ram = entry_ram(s.loaded, layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, l_hi);
    let mut text = vec![0u8; (s.text.1 - s.text.0) as usize];
    for (a, run) in s.loaded {
        for (i, &b) in run.iter().enumerate() {
            if let Some(t) = (a + i as u64).checked_sub(s.text.0).filter(|&o| o < text.len() as u64) {
                text[t as usize] = b;
            }
        }
    }
    // The prover's tape (J12.1) is the tracer's: the fixture's bytes, then VirtualHostIO's advice writes as the run
    // makes them (J12.3).
    let mut host = HonestHost::new(s.text.0, text, fixture.advice_tape.clone().unwrap_or_default()).with_host_io(*layout);
    let mut m = MachineJ::new(s.entry - CODE_BASE, s.w_pc, ram);
    let io = layout.io_start();
    let refused = |e: Stop| Refusal { row: "S1", why: format!("the run is unsatisfiable at {:#x} (cycle {}): {:?}", e.pc_a, e.cycle, e.unsat) };
    let regions = regions(true);
    // Collect the M cycles, the RAM window and the final ROM row.
    let (mut m_recs, mut max_k, mut halt_pc, mut streamed) = (Vec::new(), None, 0u64, 0usize);
    let end = stream_rows(&mut m, table, &regions, &mut host, 1usize << n_max, trace, |_, _| {}, at_cycle, |c| {
        if c.mop != 0 {
            m_recs.push(pairs::MRecord { t: streamed as u32, mop: c.mop, rv1: c.rv1, rv2: c.rv2 });
        }
        if c.memory_access {
            max_k = max_k.max(Some(c.ramaddr));
        }
        halt_pc = c.pc_f;
        streamed += 1;
        sink(c);
    })
    .map_err(refused)?;
    let panic = table.row_at(halt_pc).flags & super::table::wvec::kflag::EBREAK != 0;
    let n = choose_n(end.halt_cycle as u64, m_recs.len(), s.ops, n_min, n_max)?;
    let pad_end = if first_stall {
        (end.halt_cycle + 2).min(1 << n)
    } else {
        1 << n
    };
    let mut stall = None;
    pad_stream(
        &mut m,
        table,
        &regions,
        &mut host,
        halt_pc,
        end.halt_cycle + 1,
        pad_end,
        |c| {
            stall.get_or_insert(c);
            streamed += 1;
            sink(c)
        },
    )
    .map_err(refused)?;
    debug_assert_eq!(streamed, pad_end, "the sink sees the padded run's cycles");
    let l_ram = choose_l_ram(max_k, l_lo, l_hi)?;
    // n admits every M cycle in one table; pairs only shrink ℓ (and ℓ′ <= ℓ0 <= n); a run without M cycles takes none.
    let m_cycles = m_recs.len();
    let pairs::Choice { l, lp, .. } = pairs::choose(n, s.ops, &m_recs);
    // Pairs take only MUL and MULHU: every general M cycle is a single (J2.3).
    let l_g = crate::subprotocols::mtable::prefix::choose_l_g(l, &m_recs);
    drop(m_recs);
    let s_u = layout.untrusted_advice_end - layout.untrusted_advice_start;
    let d_u = choose_d_u(fixture.untrusted_advice.len(), s_u)?;
    let outputs = (layout.output_start..layout.output_end)
        .map(|a| {
            let k = (a - io) / 8;
            (m.ram.get(k) >> (8 * (a & 7))) as u8
        })
        .collect();
    let facts = RunFacts {
        n,
        l_ram,
        l,
        lp,
        l_g,
        d_u,
        outputs,
        panic,
        halt_cycle: end.halt_cycle,
        steps: end.steps,
    };
    Ok((
        facts,
        RunEnd {
            tape: host.tape,
            stall,
            m_cycles,
            made: m.ram.made_pages(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::jolt_eei::layout::MemConfig;
    use crate::zkvm::prover::RAM_START;

    fn layout() -> Layout {
        let config = MemConfig {
            max_input_size: 64,
            max_trusted_advice_size: 64,
            max_untrusted_advice_size: 64,
            max_output_size: 64,
            stack_size: 4096,
            heap_size: 4096,
            program_size: 8192,
        };
        Layout::new(&config).unwrap()
    }

    /// `entry_ram` against the byte-at-a-time build of the same segments (the loaded runs, then the input and the two
    /// advice strings): the same nonzero doublewords and the same pages allocated.
    fn check(loaded: &[(u64, Vec<u8>)], inputs: [&[u8]; 3]) -> WindowRam {
        let (layout, l) = (layout(), 20);
        let ram = entry_ram(loaded, &layout, inputs[0], inputs[1], inputs[2], l);
        let starts = [layout.input_start, layout.trusted_advice_start, layout.untrusted_advice_start];
        let segments: Vec<(u64, &[u8])> = loaded
            .iter()
            .map(|(a, run)| (*a, run.as_slice()))
            .chain(starts.into_iter().zip(inputs))
            .filter(|(_, bytes)| !bytes.is_empty())
            .collect();
        let bytewise = entry_ram_by_bytes(&segments, layout.io_start(), l);
        assert_eq!(ram.nonzero(), bytewise.nonzero());
        assert_eq!((ram.made_pages(), ram.copied_pages()), (bytewise.made_pages(), bytewise.copied_pages()));
        ram
    }

    fn bytes(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed) | 1).collect()
    }

    /// Overlapping, adjacent and unaligned runs, a later run's zero bytes over earlier ones, a run across a page, the
    /// inputs and advice, and a run in the address space's last doublewords below the window's reach: the same RAM as
    /// byte by byte.
    #[test]
    fn entry_ram_matches_the_byte_build() {
        let loaded = vec![
            (RAM_START + 3, bytes(20, 1)),
            (RAM_START + 16, vec![0; 8]),
            (RAM_START + 40, bytes(13, 2)),
            (RAM_START + 53, bytes(3, 3)),
            (RAM_START + 4096 - 5, bytes(10, 4)),
            (RAM_START + 7, bytes(1, 5)),
            (u64::MAX - 23, bytes(8, 6)),
        ];
        let ram = check(&loaded, [&bytes(9, 7), &bytes(5, 8), &bytes(17, 9)]);
        assert!(!ram.nonzero().is_empty());
        check(&loaded, [&[], &[], &[]]);
        check(&[], [&bytes(1, 10), &[], &bytes(64, 11)]);
        check(&[], [&[], &[], &[]]);
    }

    /// Runs in the address space's last doubleword, whose spans would end at 2^64: built byte by byte, the same RAM,
    /// no overflow.
    #[test]
    fn entry_ram_takes_runs_in_the_last_doubleword() {
        let low = (RAM_START, bytes(8, 1));
        let ram = check(&[low.clone(), (u64::MAX - 15, bytes(15, 2)), (u64::MAX - 15, bytes(1, 3))], [&[], &[], &[]]);
        let k = ram.index(RAM_START).unwrap();
        assert_eq!(ram.get(k), u64::from_le_bytes(low.1.try_into().unwrap()));
        check(&[(u64::MAX - 7, bytes(8, 4))], [&bytes(3, 5), &[], &[]]);
    }
}
