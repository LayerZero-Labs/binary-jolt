//! The tracer path's orchestration: kind 1's run from the in-repo Jolt tracer (the workspace member `tracer/`, public
//! API only), in parallel.
//!
//! - Pass 1 is the tracer's execute-only `PassOne`, on its own std thread. Before each tick it reads the guest pc
//!   and adds that instruction's static kind-1 facts ([`PcTable`]: rows, M rows, AdviceL width), so it knows every
//!   tick's kind-1 cycle offset, the M count and the tape position. It cuts a chunk at the first tick boundary past
//!   the target size where the kind-1 offset is a multiple of 64, captures the tracer's checkpoint and memory image
//!   there, and sends the chunk over a bounded channel.
//! - Rayon workers (one tracer `ChunkWorker` each) take the chunks as they come. They install a chunk, read its
//!   start state from the tracer's CPU, replay it one tick at a time (one tick = one guest instruction = one group)
//!   and run the per-group layer ([`tracer_layer::run_group`]) into the chunk's staged kind-1 cycles. Nothing on the pool
//!   waits on pool work: the workers block only in the channel that pass 1's thread feeds.
//! - Then, serially over the chunks (O(chunks)): the seam check (each chunk's start equals the previous chunk's end as
//!   kind 1 computed it, chunk 0's equals kind 1's initial state), the halt check, the temps' carry (each chunk starts
//!   its cells 40..127 at 0; the carried value is XORed into the inc_reg of the chunk's first write of each), and the
//!   run's facts.

use super::tracer_layer::{self, ChunkStart, GroupOut, GroupRef, TracerHost};
use super::exec::{CycleJ, Regions, CODE_BASE};
use super::honest::{choose_d_u, choose_l_ram, choose_n, entry_ram, RunFacts, Setup};
use super::params::Refusal;
use super::table::wvec::kflag;
use crate::jolt_eei::layout::MemConfig;
use crate::jolt_eei::Fixture;
use crate::mtable;
use crate::router::kind1::FetchTable;
use rayon::prelude::*;
use std::sync::{mpsc, Arc};
use tracer::instruction::Cycle;
use super::cells;
use super::templates::traps::MSTATUS_WRITABLE;
use crate::jolt_eei::machine::{advice_write_range, ADVICE_WRITE_CALL_ID};
use jolt_common::jolt_device::JoltDevice;
use tracer::emulator::cpu::Cpu;
use tracer::emulator::mmu::DRAM_BASE;
use tracer::parallel::{ChunkCheckpoint, ChunkWorker, PassOne, SnapshotPool};

/// Pass 1's thread stack: 64 MiB, as the prover pool's workers have (the tracer's emulator runs on it); address space,
/// not memory.
const PASS_ONE_STACK_BYTES: usize = 64 << 20;

/// The refusal row of the tracer path's own failures (the tracer, the layer or the orchestration could not reproduce
/// the run); the layer's divergences have [`tracer_layer::DIVERGENCE`].
pub const TRACER: &str = "tracer";

/// Whether a refusal is the tracer path's own rather than a J14 row of the guest's semantics: production falls back to
/// the executor on these.
pub fn is_internal(r: &Refusal) -> bool {
    r.row == TRACER || r.row == tracer_layer::DIVERGENCE
}

thread_local! {
    static FALLBACK: std::cell::RefCell<Option<Refusal>> = const { std::cell::RefCell::new(None) };
}

/// Record that this thread's last tracer-path run fell back to the executor on `r` (read by [`take_fallback`]).
pub fn note_fallback(r: Refusal) {
    crate::timing::note(|| format!("tracer.fallback row={} why={}", r.row, r.why));
    eprintln!("the tracer path fell back to the executor: {}: {}", r.row, r.why);
    FALLBACK.with(|f| *f.borrow_mut() = Some(r));
}

/// The tracer path's own refusal this thread's last parts fell back from, if any (the drivers' `tracer_fallback`).
pub fn take_fallback() -> Option<Refusal> {
    FALLBACK.with(|f| f.borrow_mut().take())
}

fn refuse(row: &'static str, why: impl Into<String>) -> Refusal {
    Refusal { row, why: why.into() }
}

/// The static kind-1 facts of one guest instruction start, which pass 1 adds per tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcInfo {
    /// The guest row is live (else kind 1's run is unsatisfiable there: N8, N9, outside the text).
    pub live: bool,
    /// Kind-1 rows of the instruction's template (the guest row and its sequence rows) and the M rows among them.
    pub rows: u32,
    pub m_rows: u32,
    /// AdviceL{B,H,W,D}'s tape bytes (0 otherwise), and whether the instruction is VirtualHostIO (J12).
    pub tape: u8,
    pub host_io: bool,
}

/// [`PcInfo`] for every halfword of the text, from the kind-1 table and the text bytes.
pub struct PcTable {
    text_start: u64,
    info: Vec<PcInfo>,
}

impl PcTable {
    /// Templates are followed along `pc4` while the successor is a sequence row (odd pc_F); a run whose group emits
    /// another row count is refused by the orchestration (the static count is what places every cycle).
    pub fn new<T: FetchTable + ?Sized>(table: &T, text: (u64, u64), text_bytes: &[u8]) -> PcTable {
        let halfwords = ((text.1 - text.0) / 2) as usize;
        let info = (0..halfwords)
            .into_par_iter()
            .map(|h| {
                let pc_a = text.0 + 2 * h as u64;
                let pc_f = pc_a - CODE_BASE;
                let row = table.row_at(pc_f);
                if row.flags & kflag::LIVE == 0 {
                    return PcInfo::default();
                }
                let (mut rows, mut m_rows, mut next) = (1u32, (row.mop != 0) as u32, row.pc4 as u64);
                while next & 1 == 1 && rows < 1 << 16 {
                    let r = table.row_at(next);
                    rows += 1;
                    m_rows += (r.mop != 0) as u32;
                    next = r.pc4 as u64;
                }
                let o = (pc_a - text.0) as usize;
                let word = text_bytes.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(0);
                let (f3, f7, rd) = ((word >> 12) & 7, word >> 25, (word >> 7) & 31);
                let custom = word & 0x7f == 0x5b;
                let tape = if custom && f3 == 0 && f7 <= 3 { 1u8 << f7 } else { 0 };
                let host_io = custom && f3 == 2 && rd == 0;
                PcInfo { live: true, rows, m_rows, tape, host_io }
            })
            .collect();
        PcTable { text_start: text.0, info }
    }

    pub fn at(&self, pc_a: u64) -> Option<PcInfo> {
        let h = pc_a.checked_sub(self.text_start)?;
        if h % 2 != 0 {
            return None;
        }
        self.info.get((h / 2) as usize).copied().filter(|i| i.live)
    }
}

/// What kind 1 carries across an instruction boundary that the seam check compares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeamState {
    pub pc_f: u64,
    pub cells: [u64; 40],
    pub word0: u64,
    pub tape_at: usize,
    pub tape_len: usize,
}

/// One chunk's output: its staged kind-1 cycles from `first_cycle`, its start and end states, the temps' first
/// writes (staged index) and end values, its statistics and, for the last chunk, the halting group and the stall.
pub struct ChunkOut {
    pub index: usize,
    pub first_cycle: u64,
    pub cycles: Vec<CycleJ>,
    pub start: SeamState,
    pub end: SeamState,
    pub temps_first: Vec<(u8, usize)>,
    pub temps_end: [u64; 128],
    pub stats: ChunkStats,
    /// The run's last group (the last chunk only) and whether J5.2's halt rule halts there.
    pub halt: Option<(u64, GroupOut, bool)>,
    /// The chunk's first group, and the halt rule's pending JALR self-landing after its last (J5.2), checked across
    /// the seam.
    pub first_group: Option<(u64, GroupOut)>,
    pub end_pending: Option<u64>,
    /// Kind 1's panic and termination doublewords after the chunk's last store to each (None: no store; J6.4).
    pub final_words: [Option<u64>; 2],
    /// Whether a row of the chunk accesses the panic or termination doubleword (a later chunk's access to one an
    /// earlier chunk stored would be seeded from the tracer's device view, not kind 1's value: refused in `finish`).
    pub device_touched: [bool; 2],
    pub stall: Option<CycleJ>,
}

/// A chunk's share of the run's statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkStats {
    pub groups: u64,
    pub m_rows: usize,
    pub max_k: Option<u64>,
    pub panic_store: bool,
    /// The halt rule halts at a group before the run's last (the tracer continues past kind 1's halt).
    pub early_halt: bool,
}

/// The tracer path's run: the facts, the chunks in order (their staged cycles fixed up for the temps' carry), and
/// the stall.
pub struct TracerRun {
    pub facts: RunFacts,
    pub chunks: Vec<ChunkOut>,
    pub stall: Option<CycleJ>,
    pub m_total: usize,
}

/// One chunk as pass 1 cuts it.
struct Job {
    index: usize,
    checkpoint: ChunkCheckpoint,
    image: Vec<u64>,
    ticks: usize,
    first_cycle: u64,
    end_cycle: u64,
    pc_a: u64,
    end_pc_a: Option<u64>,
    tape_at: usize,
    /// The tracer's tape length at the chunk's start (the replay CPU holds only the unread suffix).
    tape_len: usize,
    /// The tracer's tape at the chunk's end (append-only: it holds every byte the chunk reads).
    tape: Arc<Vec<u8>>,
}

/// What pass 1 leaves after the last tick.
struct PassOneEnd {
    /// The tracer's state after the last tick: its pc, cells 1..39 and window word 0 (the run's end is a seam too).
    pc: u64,
    cells: [u64; 40],
    word0: u64,
    ticks: u64,
    cycles: u64,
    m_total: usize,
    tape_at: usize,
    tape: Vec<u8>,
    outputs: Vec<u8>,
    panic: bool,
}

/// Options of the tracer path's run (tests force small chunks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TracerOptions {
    /// The target chunk size in kind-1 cycles (chunks close at the first 64-aligned tick boundary past it).
    pub chunk_cycles: u64,
    /// Chunks in flight on the channel (each holds a memory image).
    pub in_flight: usize,
    /// Fail hard on the tracer path's own refusals ([`TRACER`], divergence) instead of falling back to the executor
    /// (production):
    /// tests, the oracle and the corpus driver's strict mode, so the tracer path's own gaps stay visible.
    pub strict: bool,
}

impl Default for TracerOptions {
    fn default() -> Self {
        TracerOptions { chunk_cycles: 1 << 21, in_flight: rayon::current_num_threads().max(2), strict: false }
    }
}

/// The tracer's `MemoryConfig` of kind 1's.
fn memory_config(c: &MemConfig) -> jolt_common::jolt_device::MemoryConfig {
    jolt_common::jolt_device::MemoryConfig {
        max_input_size: c.max_input_size,
        max_trusted_advice_size: c.max_trusted_advice_size,
        max_untrusted_advice_size: c.max_untrusted_advice_size,
        max_output_size: c.max_output_size,
        stack_size: c.stack_size,
        heap_size: c.heap_size,
        program_size: Some(c.program_size),
    }
}

/// The doubleword at `a` (8-aligned, below the RAM) as the tracer's device holds it: a region's bytes, 0 in a gap
/// between regions (the device's `load` asserts on those).
fn device_doubleword(d: &JoltDevice, a: u64) -> u64 {
    let byte = |x: u64| {
        let mapped = d.is_input(x) || d.is_trusted_advice(x) || d.is_untrusted_advice(x) || d.is_output(x) || d.is_panic(x) || d.is_termination(x);
        if mapped { d.load(x) } else { 0 }
    };
    (0..8).fold(0u64, |acc, i| acc | (byte(a + i) as u64) << (8 * i))
}

/// Window word 0 (the doubleword at the I/O window's start) as the tracer's device holds it: kind 1's seam value.
fn device_word0(device: Option<&JoltDevice>, io: u64) -> u64 {
    device.map_or(0, |d| device_doubleword(d, io))
}

/// The tracer's doubleword at `a` in kind 1's window: the device below DRAM_BASE (from the window's start `io`),
/// the RAM image in [DRAM_BASE, `heap_end`); None when unaligned or outside both.
fn tracer_doubleword(cpu: &Cpu, a: u64, io: u64, heap_end: u64) -> Option<u64> {
    if a % 8 != 0 || a < io {
        return None;
    }
    match a.checked_sub(DRAM_BASE) {
        Some(off) => (a.checked_add(8)? <= heap_end).then(|| cpu.mmu.memory.memory.get_doubleword(off)),
        None => cpu.mmu.jolt_device.as_ref().map(|d| device_doubleword(d, a)),
    }
}

/// Kind 1's cells 0..39 from the tracer's registers: x0 is 0, and v39 holds mstatus' MIE and MPIE only (J8.1).
fn kind1_cells(x: &[i64]) -> [u64; 40] {
    let mut out = [0u64; 40];
    for (c, v) in out.iter_mut().zip(x.iter()).skip(1) {
        *c = *v as u64;
    }
    out[cells::MSTATUS as usize] &= MSTATUS_WRITABLE;
    out
}

/// A worker thread's state across its chunks: the tracer's replay CPU, the tick's rows, and kind 1's window RAM and
/// host from its previous chunk (reused, not reallocated).
struct WorkerState {
    tracer: ChunkWorker,
    rows: Vec<Cycle>,
    ram: Option<super::exec::WindowRam>,
    host: Option<TracerHost>,
}

/// Adds a worker's busy time to the total when the chunk's closure returns (on every path).
struct Busy<'a>(&'a std::sync::atomic::AtomicU64, std::time::Instant);

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "a panic".into())
}

/// Kind 1's run of `fixture` on the program at `setup`, from the in-repo tracer (module doc). `elf` is the ELF the
/// record was parsed from, `config` its MemoryConfig, `table` the kind-1 table, `regions` F_ld and F_st at L_hi.
#[allow(clippy::too_many_arguments)]
pub fn run<T: FetchTable + ?Sized + Sync, R: Regions>(
    setup: &Setup,
    elf: &[u8],
    config: &MemConfig,
    table: &T,
    regions: &R,
    fixture: &Fixture,
    opts: TracerOptions,
) -> Result<TracerRun, Refusal> {
    let layout = setup.layout;
    let (n_min, n_max) = setup.n_range;
    let (l_lo, l_hi) = setup.l_range;
    let io = layout.io_start();
    // The text bytes (the static AdviceL widths, VirtualHostIO, and the layer's host).
    let mut text = vec![0u8; (setup.text.1 - setup.text.0) as usize];
    for (a, run) in setup.loaded {
        for (i, &b) in run.iter().enumerate() {
            if let Some(t) = (a + i as u64).checked_sub(setup.text.0).filter(|&o| o < text.len() as u64) {
                text[t as usize] = b;
            }
        }
    }
    let pcs = PcTable::new(table, setup.text, &text);
    let text = Arc::new(text);
    let entry = entry_ram(setup.loaded, layout, &fixture.input, &fixture.trusted_advice, &fixture.untrusted_advice, l_hi);
    let entry_word0 = entry.get(0);
    let panic_k = Some((layout.panic - io) / 8);
    let initial_tape = fixture.advice_tape.clone().unwrap_or_default();

    let (job_tx, job_rx) = mpsc::sync_channel::<Job>(opts.in_flight.max(1));
    let (back_tx, back_rx) = mpsc::channel::<Vec<u64>>();
    let (seed_tx, seed_rx) = mpsc::channel();
    let chunk_cycles = opts.chunk_cycles.max(64);
    let tracer_config = memory_config(config);

    // Timing (BINARY_JOLT_TIMING): pass 1's time blocked on a full channel and the workers' summed busy time say which
    // side bounds the run.
    let chunks_span = crate::timing::span("tracer.chunks");
    let timing = std::env::var_os("BINARY_JOLT_TIMING").is_some();
    let worker_ns = std::sync::atomic::AtomicU64::new(0);
    // The lowest chunk a worker refused; pass 1 stops sending past it and workers skip later chunks, so the run's
    // refusal is the first in program order, whatever the timing.
    let failed = std::sync::atomic::AtomicUsize::new(usize::MAX);
    let replay_ns = std::sync::atomic::AtomicU64::new(0);
    let layer_ns = std::sync::atomic::AtomicU64::new(0);
    let (pass1, outs) = std::thread::scope(|scope| {
        let pcs = &pcs;
        let failed = &failed;
        let tape0 = initial_tape.clone();
        let tracer_config = &tracer_config;
        // Pass 1 owns the tracer's emulator (not Send): it is built on pass 1's thread, which sends the workers'
        // seed (the device and the empty decode cache, taken before any tick) back first.
        let pass1 = std::thread::Builder::new().stack_size(PASS_ONE_STACK_BYTES).spawn_scoped(scope, move || -> Result<PassOneEnd, Refusal> {
            let started = std::time::Instant::now();
            let (mut blocked, mut captured) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracer::create_emulator(elf, None, &fixture.input, &fixture.untrusted_advice, &fixture.trusted_advice, tracer_config, Some(tracer::AdviceTape::from_bytes(tape0)))
            }));
            let emulator = match built {
                Ok(e) => e,
                Err(p) => {
                    let _ = seed_tx.send(None);
                    return Err(refuse(TRACER, format!("the tracer refuses the program: {}", panic_text(p))));
                }
            };
            let _ = seed_tx.send(Some((emulator.get_cpu().mmu.jolt_device.clone(), emulator.get_cpu().mmu.decode_cache.snapshot_with_empty_entries())));
            let mut pass = PassOne::new(emulator);
            let mut pool = SnapshotPool::new();
            let (mut cycles, mut m_total, mut tape_at, mut ticks) = (0u64, 0usize, 0usize, 0u64);
            let tape_now = |pass: &PassOne| pass.emulator().get_cpu().advice_tape.clone().into_bytes();
            let capture = |pass: &PassOne, pool: &mut SnapshotPool| (pass.checkpoint(), pool.capture(&pass.emulator().get_cpu().mmu.memory.memory));
            let (mut cp, mut image) = capture(&pass, &mut pool);
            let (mut first_cycle, mut first_tick, mut first_pc, mut first_tape_at) = (0u64, 0u64, pass.emulator().get_cpu().read_pc(), 0usize);
            let mut index = 0usize;
            let mut tape: Arc<Vec<u8>> = Arc::new(tape_now(&pass));
            let mut first_tape_len = tape.len();
            let stepped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), Refusal> {
                loop {
                    while let Ok(buf) = back_rx.try_recv() {
                        pool.put(buf);
                    }
                    let pc_a = pass.emulator().get_cpu().read_pc();
                    let info = pcs.at(pc_a);
                    if !pass.step() {
                        return Ok(());
                    }
                    let info = info.ok_or_else(|| refuse("S1", format!("the run executes {pc_a:#x}, which has no live kind-1 row (N8, N9 or outside the text)")))?;
                    ticks += 1;
                    cycles += info.rows as u64;
                    m_total += info.m_rows as usize;
                    tape_at += info.tape as usize;
                    if cycles - first_cycle >= chunk_cycles && cycles % 64 == 0 && !pass.emulator().get_cpu().has_stalled() {
                        let now = tape_now(&pass);
                        if now.len() != tape.len() {
                            tape = Arc::new(now);
                        }
                        let end_pc = pass.emulator().get_cpu().read_pc();
                        let t = std::time::Instant::now();
                        let (next_cp, next_image) = capture(&pass, &mut pool);
                        captured += t.elapsed();
                        let job = Job {
                            index,
                            checkpoint: std::mem::replace(&mut cp, next_cp),
                            image: std::mem::replace(&mut image, next_image),
                            ticks: (ticks - first_tick) as usize,
                            first_cycle,
                            end_cycle: cycles,
                            pc_a: first_pc,
                            end_pc_a: Some(end_pc),
                            tape_at: first_tape_at,
                            tape_len: first_tape_len,
                            tape: tape.clone(),
                        };
                        if failed.load(std::sync::atomic::Ordering::Relaxed) < index {
                            return Err(refuse(TRACER, "the workers stopped"));
                        }
                        let t = std::time::Instant::now();
                        if job_tx.send(job).is_err() {
                            return Err(refuse(TRACER, "the workers stopped"));
                        }
                        blocked += t.elapsed();
                        index += 1;
                        (first_cycle, first_tick, first_pc, first_tape_at, first_tape_len) = (cycles, ticks, end_pc, tape_at, tape.len());
                    }
                }
            }));
            match stepped {
                Ok(r) => r?,
                Err(p) => return Err(refuse(TRACER, format!("the tracer stops: {}", panic_text(p)))),
            }
            let final_tape = tape_now(&pass);
            if ticks > first_tick {
                let job = Job {
                    index,
                    checkpoint: cp,
                    image,
                    ticks: (ticks - first_tick) as usize,
                    first_cycle,
                    end_cycle: cycles,
                    pc_a: first_pc,
                    end_pc_a: None,
                    tape_at: first_tape_at,
                    tape_len: first_tape_len,
                    tape: Arc::new(final_tape.clone()),
                };
                if job_tx.send(job).is_err() {
                    return Err(refuse(TRACER, "the workers stopped"));
                }
            }
            drop(job_tx);
            let device = pass.emulator().get_cpu().mmu.jolt_device.clone().ok_or_else(|| refuse(TRACER, "the tracer has no device"))?;
            crate::timing::note(|| {
                let (wall, b, c) = (started.elapsed().as_secs_f64(), blocked.as_secs_f64(), captured.as_secs_f64());
                let pool_gb = pool.allocated_bytes() as f64 / 1e9;
                format!("tracer.pass1 secs={wall:.4} blocked={b:.4} capture={c:.4} pool_gb={pool_gb:.3} ticks={ticks} cycles={cycles} chunks={}", index + 1)
            });
            let cpu = pass.emulator().get_cpu();
            let cells = kind1_cells(&cpu.x);
            let word0 = device_word0(Some(&device), io);
            Ok(PassOneEnd { pc: cpu.read_pc(), cells, word0, ticks, cycles, m_total, tape_at, tape: final_tape, outputs: device.outputs, panic: device.panic })
        });
        let pass1 = match pass1 {
            Ok(h) => h,
            Err(e) => return (Err(refuse(TRACER, format!("pass 1's thread: {e}"))), Vec::new()),
        };

        let seed = seed_rx.recv().ok().flatten();
        let Some((seed_device, seed_decode)) = seed else {
            drop(job_rx);
            let pass1 = pass1.join().unwrap_or_else(|p| Err(refuse(TRACER, format!("pass 1 panicked: {}", panic_text(p)))));
            return (pass1, Vec::new());
        };
        // The workers: one tracer ChunkWorker per rayon thread, the chunks as pass 1 sends them.
        let (worker_ns, replay_ns, layer_ns) = (&worker_ns, &replay_ns, &layer_ns);
        let worker = |w: &mut WorkerState, job: Job| -> Result<ChunkOut, Refusal> {
            let _busy = Busy(worker_ns, std::time::Instant::now());
            let WorkerState { tracer: worker, rows, ram: ram_slot, host: host_slot } = w;
            let previous = worker.install_chunk(&job.checkpoint, job.image);
            if !previous.is_empty() {
                let _ = back_tx.send(previous);
            }
            let cpu = worker.cpu();
            let mut cells = [0u64; 128];
            cells[..40].copy_from_slice(&kind1_cells(&cpu.x));
            let word0 = device_word0(cpu.mmu.jolt_device.as_ref(), io);
            let tape_len = job.tape_len;
            let start = ChunkStart {
                pc_f: job.pc_a - CODE_BASE,
                cells,
                word0,
                tape_at: job.tape_at,
                tape_len,
                cycle: job.first_cycle,
                pending_self_jump: None,
            };
            let start_seam = SeamState {
                pc_f: start.pc_f,
                cells: cells[..40].try_into().expect("40 cells"),
                word0,
                tape_at: job.tape_at,
                tape_len,
            };
            // The worker's window RAM and host from its previous chunk, if any (no per-chunk allocation churn: their
            // pages and buffers stay; strict seeding means stale contents are never read, tracer_layer::chunk_machine_reusing).
            let mut m = match ram_slot.take() {
                Some(ram) => tracer_layer::chunk_machine_reusing(&start, setup.w_pc, ram)?,
                None => tracer_layer::chunk_machine(&start, setup.w_pc, io, l_hi)?,
            };
            let mut host = match host_slot.take() {
                Some(mut h) => {
                    h.reset(setup.text.0, text.clone(), job.tape.clone(), job.tape_at, tape_len);
                    h
                }
                None => TracerHost::new(setup.text.0, text.clone(), job.tape.clone(), job.tape_at).with_device(panic_k).with_host_io(*layout, tape_len),
            };
            let mut staged: Vec<CycleJ> = Vec::with_capacity((job.end_cycle - job.first_cycle) as usize);
            let mut stats = ChunkStats::default();
            let mut halt = None;
            // J5.2's halt rule per group, its pending self-landing carried within the chunk (and checked across
            // chunks in `finish`).
            let mut pending: Option<u64> = None;
            let mut first_group = None;
            // One tick at a time: replay it (VirtualHostIO's covering doublewords read before it), then its group,
            // whose next pc is the CPU's after the tick and whose doublewords outside the tracer's records come from
            // the replay CPU's memory after the tick (the tick left those unchanged).
            let mut host_io: Vec<(u64, u64)> = Vec::new();
            let (mut replay_t, mut layer_t) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
            for i in 0..job.ticks {
                let pc_a = worker.cpu().read_pc();
                host_io.clear();
                let cpu = worker.cpu();
                let advice_write = pcs.at(pc_a).is_some_and(|x| x.host_io) && cpu.x[10] as u32 == ADVICE_WRITE_CALL_ID;
                if let Some(r) = advice_write.then(|| advice_write_range(layout, cpu.x[11] as u64, cpu.x[12] as u64)).flatten() {
                    let mut d = r.start & !7;
                    while d < r.end {
                        let v = tracer_doubleword(cpu, d, io, layout.heap_end).ok_or_else(|| refuse(TRACER, format!("an advice write reads {d:#x}, which the tracer does not hold")))?;
                        host_io.push((d, v));
                        d += 8;
                    }
                }
                rows.clear();
                let t0 = timing.then(std::time::Instant::now);
                worker.run_ticks(1, rows);
                let t1 = timing.then(std::time::Instant::now);
                if rows.is_empty() {
                    return Err(refuse(TRACER, format!("the tracer's replay stops at {pc_a:#x}")));
                }
                // Every row of the tick is the instruction at pc_A (its expansion's rows carry its address).
                if let Some(r) = rows.iter().find(|r| r.instruction().address() != pc_a) {
                    return Err(refuse(TRACER, format!("the tick at {pc_a:#x} has a row of the instruction at {:#x}", r.instruction().address())));
                }
                let last = i + 1 == job.ticks;
                let next_pc = if last { job.end_pc_a } else { Some(worker.cpu().read_pc()) };
                let info = pcs.at(pc_a).ok_or_else(|| refuse("S1", format!("no live kind-1 row at {pc_a:#x}")))?;
                let cpu = worker.cpu();
                // The tracer's window: its device below DRAM_BASE, its RAM up to the heap's end (the layout's last
                // region); None elsewhere (unknown: refused).
                let memory = |a: u64| -> Option<u64> { tracer_doubleword(cpu, a, io, layout.heap_end) };
                let g = GroupRef { pc_a, rows, host_io: &host_io };
                let before = staged.len();
                let out = tracer_layer::run_group_with(&mut m, &mut host, table, regions, g, &memory, next_pc, |c| staged.push(c))?;
                if let (Some(t0), Some(t1)) = (t0, t1) {
                    replay_t += t1 - t0;
                    layer_t += t1.elapsed();
                }
                if out.rows != staged.len() - before || out.rows != info.rows as usize {
                    return Err(refuse(TRACER, format!("the group at {pc_a:#x} emits {} rows, its template has {}", staged.len() - before, info.rows)));
                }
                stats.groups += 1;
                stats.m_rows += out.m_rows;
                stats.max_k = stats.max_k.max(out.max_k);
                stats.panic_store |= out.panic_store;
                if i == 0 {
                    first_group = Some((pc_a, out));
                }
                let halts = tracer_layer::halt_rule(&out, pc_a, &mut pending)?;
                if !last || job.end_pc_a.is_some() {
                    stats.early_halt |= halts;
                } else {
                    halt = Some((pc_a, out, halts));
                }
            }
            replay_ns.fetch_add(replay_t.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            layer_ns.fetch_add(layer_t.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if staged.len() as u64 != job.end_cycle - job.first_cycle {
                return Err(refuse(TRACER, format!("chunk {} stages {} cycles, pass 1 placed {}", job.index, staged.len(), job.end_cycle - job.first_cycle)));
            }
            let mut end_cells = [0u64; 40];
            end_cells.copy_from_slice(&m.x[..40]);
            let end = SeamState { pc_f: m.pc_f, cells: end_cells, word0: m.ram.get(0), tape_at: host.tape_at, tape_len: host.tape_len };
            // The temps' first writes in this chunk (their carried values are fixed up in `finish`).
            let mut seen = [false; 128];
            let mut temps_first = Vec::new();
            for (k, c) in staged.iter().enumerate() {
                let wa = c.wa as usize;
                if wa >= 40 && !seen[wa] {
                    seen[wa] = true;
                    temps_first.push((c.wa, k));
                }
            }
            let mut temps_end = [0u64; 128];
            temps_end.copy_from_slice(&m.x);
            // The chunk's last stores to the panic and termination doublewords (kind 1's values after the chunk).
            let words = [(layout.panic - io) / 8, (layout.termination - io) / 8];
            let (mut stored, mut device_touched) = ([false; 2], [false; 2]);
            for c in staged.iter().filter(|c| c.memory_access) {
                for i in 0..2 {
                    if c.ramaddr == words[i] {
                        device_touched[i] = true;
                        stored[i] |= c.store;
                    }
                }
            }
            let final_words = [0, 1].map(|i| stored[i].then(|| m.ram.get(words[i])));
            // The last chunk: the stall (pad_stream's first repetition of the halting instruction).
            let stall = if job.end_pc_a.is_none() {
                let c = m.step(table, regions, &mut host).map_err(|u| refuse("S1", format!("the stall after the halt is unsatisfiable: {u:?}")))?;
                Some(c)
            } else {
                None
            };
            let end_pending = pending;
            *ram_slot = Some(tracer_layer::take_ram(&mut m));
            *host_slot = Some(host);
            Ok(ChunkOut {
                index: job.index,
                first_cycle: job.first_cycle,
                cycles: staged,
                start: start_seam,
                end,
                temps_first,
                temps_end,
                stats,
                halt,
                first_group,
                end_pending,
                final_words,
                device_touched,
                stall,
            })
        };
        let outs: Vec<Result<Option<ChunkOut>, (usize, Refusal)>> = job_rx
            .into_iter()
            .par_bridge()
            .map_init(
                || WorkerState { tracer: ChunkWorker::from_seed(seed_device.clone(), seed_decode.clone()), rows: Vec::new(), ram: None, host: None },
                |w, job| {
                    let index = job.index;
                    if index > failed.load(std::sync::atomic::Ordering::Relaxed) {
                        return Ok(None);
                    }
                    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker(w, job)))
                        .unwrap_or_else(|p| Err(refuse(TRACER, format!("the tracer's replay or the layer panics: {}", panic_text(p)))));
                    out.map(Some).map_err(|r| {
                        failed.fetch_min(index, std::sync::atomic::Ordering::Relaxed);
                        (index, r)
                    })
                },
            )
            .collect();
        let pass1 = pass1.join().unwrap_or_else(|p| Err(refuse(TRACER, format!("pass 1 panicked: {}", panic_text(p)))));
        (pass1, outs)
    });
    drop(chunks_span);
    crate::timing::note(|| {
        let secs = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
        format!("tracer.workers busy={:.4} replay={:.4} layer={:.4} threads={}", secs(&worker_ns), secs(&replay_ns), secs(&layer_ns), rayon::current_num_threads())
    });
    let (chunks, end) = settle(outs, pass1)?;
    let entry_words = [(layout.panic - io) / 8, (layout.termination - io) / 8].map(|k| entry.get(k));
    finish(setup, fixture, chunks, end, entry_word0, entry_words, initial_tape.len(), n_min, n_max, l_lo, l_hi)
}

/// The run's refusal is the lowest refused chunk's (earlier in program order than anything pass 1 meets later),
/// then pass 1's; else the chunks in order and pass 1's end.
fn settle(outs: Vec<Result<Option<ChunkOut>, (usize, Refusal)>>, pass1: Result<PassOneEnd, Refusal>) -> Result<(Vec<ChunkOut>, PassOneEnd), Refusal> {
    let mut chunks = Vec::with_capacity(outs.len());
    let mut first: Option<(usize, Refusal)> = None;
    for o in outs {
        match o {
            Ok(Some(c)) => chunks.push(c),
            Ok(None) => {}
            Err((k, r)) => {
                if first.as_ref().is_none_or(|(j, _)| k < *j) {
                    first = Some((k, r));
                }
            }
        }
    }
    if let Some((_, r)) = first {
        return Err(r);
    }
    let end = pass1?;
    chunks.sort_by_key(|c| c.index);
    Ok((chunks, end))
}

/// The seam check: chunk k starts where chunk k - 1 ended, as kind 1 computed it; chunk 0 at kind 1's initial state.
fn check_seams(chunks: &[ChunkOut], initial: &SeamState) -> Result<(), Refusal> {
    let mut expected = initial;
    for (k, c) in chunks.iter().enumerate() {
        if c.index != k {
            return Err(refuse(TRACER, format!("chunk {k} is missing")));
        }
        if &c.start != expected {
            return Err(refuse(TRACER, format!("chunk {k} starts off kind 1's state: {:?}, not {:?}", c.start, expected)));
        }
        expected = &c.end;
    }
    Ok(())
}

/// The temps' carry: the true value a chunk's first write of a temp overwrites is the last value an
/// earlier chunk left in it (0 before any write: kind 1's initial cells); it goes into that cycle's inc_reg.
fn carry_temps(chunks: &mut [ChunkOut]) {
    let mut carried = [0u64; 128];
    for c in chunks.iter_mut() {
        for &(cell, k) in &c.temps_first {
            c.cycles[k].inc_reg ^= carried[cell as usize];
        }
        for &(cell, _) in &c.temps_first {
            carried[cell as usize] = c.temps_end[cell as usize];
        }
    }
}

/// The serial part after the chunks (module doc): the seams, the halt, the temps' carry, the facts.
#[allow(clippy::too_many_arguments)]
fn finish(
    setup: &Setup,
    fixture: &Fixture,
    mut chunks: Vec<ChunkOut>,
    end: PassOneEnd,
    entry_word0: u64,
    entry_words: [u64; 2],
    initial_tape_len: usize,
    n_min: usize,
    n_max: usize,
    l_lo: u32,
    l_hi: u32,
) -> Result<TracerRun, Refusal> {
    let _s = crate::timing::span("tracer.finish");
    let layout = setup.layout;
    let last = chunks.last().ok_or_else(|| refuse("S1", "the tracer ran no instruction"))?;
    // The seams. Chunk 0 starts at kind 1's initial state.
    let initial = SeamState {
        pc_f: setup.entry - CODE_BASE,
        cells: [0; 40],
        word0: entry_word0,
        tape_at: 0,
        tape_len: initial_tape_len,
    };
    check_seams(&chunks, &initial)?;
    // The run's end is a seam too: kind 1's state after the last group against the tracer's final CPU, window
    // word 0 as the tracer's device holds it, and the tape.
    let tracer_end = SeamState {
        pc_f: end.pc.wrapping_sub(CODE_BASE),
        cells: end.cells,
        word0: end.word0,
        tape_at: end.tape_at,
        tape_len: end.tape.len(),
    };
    if last.end != tracer_end {
        return Err(refuse(TRACER, format!("the run ends at {:?}, the tracer's at {tracer_end:?}", last.end)));
    }
    // The halt (J5.2, J5.7): the halt rule halts at the run's last group and at no earlier one; its pending self-landing
    // crosses the seams (a JALR with rd = rs1 that lands on itself once and again in the next chunk's first group
    // is refused there, as stream_to_halt refuses it).
    if chunks.iter().any(|c| c.stats.early_halt) {
        return Err(refuse("S1", "kind 1 halts before the tracer's last instruction: the tracer continues past kind 1's halt"));
    }
    for w in chunks.windows(2) {
        if let (Some(p), Some((pc, out))) = (w[0].end_pending, w[1].first_group) {
            let mut pending = Some(p);
            tracer_layer::halt_rule(&out, pc, &mut pending)?;
        }
    }
    let (halt_pc, halt_out, halts) = last.halt.ok_or_else(|| refuse(TRACER, "the last chunk has no halting group"))?;
    if !halts || halt_out.rows != 1 {
        return Err(refuse("S1", format!("the tracer's run ends at {halt_pc:#x}, which is not kind 1's halt (J5.7, N5)")));
    }
    // The statistics: the static M count must be the groups'.
    let groups: u64 = chunks.iter().map(|c| c.stats.groups).sum();
    let m_cycles: usize = chunks.iter().map(|c| c.stats.m_rows).sum();
    let max_k = chunks.iter().map(|c| c.stats.max_k).max().flatten();
    let panic = chunks.iter().any(|c| c.stats.panic_store);
    if groups != end.ticks || m_cycles != end.m_total {
        return Err(refuse(TRACER, format!("the groups ({groups}, {m_cycles} M rows) are not pass 1's ({}, {})", end.ticks, end.m_total)));
    }
    if panic != end.panic {
        return Err(refuse(TRACER, format!("kind 1's panic stores ({panic}) and the tracer's flag ({}) differ", end.panic)));
    }
    // ChunkStart carries window word 0 only: a chunk that accesses the panic or termination doubleword after an earlier
    // chunk stored it would start from the tracer's device view of it, not kind 1's value (SDK guests store each once,
    // just before the halt). Refused (the executor in production).
    for i in 0..2 {
        if let Some(k) = chunks.iter().position(|c| c.final_words[i].is_some()) {
            if chunks[k + 1..].iter().any(|c| c.device_touched[i]) {
                let which = ["panic", "termination"][i];
                return Err(refuse(TRACER, format!("a chunk accesses the {which} doubleword after chunk {k} stored it (chunk starts do not carry it)")));
            }
        }
    }
    // J6.4, as run_streamed: the final panic and termination words, the last store to each (last writer wins over
    // the chunks, else the entry RAM's), must be (p, 1 - p).
    let word = |i: usize| chunks.iter().rev().find_map(|c| c.final_words[i]).unwrap_or(entry_words[i]);
    let (w_pan, w_term) = (word(0), word(1));
    if (w_pan, w_term) != (panic as u64, !panic as u64) {
        return Err(refuse("S5", format!("p = {}: the final panic word is {w_pan:#x} and the termination word {w_term:#x} (J6.4 needs {} and {})", panic as u8, panic as u8, !panic as u8)));
    }
    let halt_cycle = (end.cycles - 1) as usize;
    let n = choose_n(halt_cycle as u64, m_cycles, setup.ops, n_min, n_max)?;
    let l_ram = choose_l_ram(max_k, l_lo, l_hi)?;
    let l = mtable::choose_l(n, setup.ops, m_cycles).expect("choose_n admits the M table");
    let s_u = layout.untrusted_advice_end - layout.untrusted_advice_start;
    let d_u = choose_d_u(fixture.untrusted_advice.len(), s_u)?;
    let mut outputs = end.outputs.clone();
    outputs.resize((layout.output_end - layout.output_start) as usize, 0);
    carry_temps(&mut chunks);
    let stall = chunks.last().and_then(|c| c.stall);
    let facts = RunFacts {
        n,
        l_ram,
        l,
        lp: mtable::NO_TABLE,
        d_u,
        outputs,
        panic,
        halt_cycle,
        steps: end.ticks,
        digest: None,
    };
    Ok(TracerRun { facts, chunks, stall, m_total: m_cycles })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seam(pc_f: u64, cell: u64) -> SeamState {
        let mut cells = [0u64; 40];
        cells[5] = cell;
        SeamState { pc_f, cells, word0: 7, tape_at: 0, tape_len: 0 }
    }

    fn chunk(index: usize, start: SeamState, end: SeamState, cycles: Vec<CycleJ>, temps_first: Vec<(u8, usize)>, temps_end: [u64; 128]) -> ChunkOut {
        ChunkOut { index, first_cycle: 0, cycles, start, end, temps_first, temps_end, stats: ChunkStats::default(), halt: None, first_group: None, end_pending: None, final_words: [None; 2], device_touched: [false; 2], stall: None }
    }

    /// The seams chain, and a chunk that starts off the previous chunk's end (a cell, window word 0, the tape,
    /// the pc), or off kind 1's initial state, or out of order, is refused.
    #[test]
    fn seams_are_checked() {
        let initial = seam(0x100, 0);
        let a = seam(0x200, 3);
        let b = seam(0x300, 4);
        let ok = vec![chunk(0, initial.clone(), a.clone(), vec![], vec![], [0; 128]), chunk(1, a.clone(), b.clone(), vec![], vec![], [0; 128])];
        assert!(check_seams(&ok, &initial).is_ok());
        let mut off: Vec<SeamState> = Vec::new();
        for f in 0..5 {
            let mut s = a.clone();
            match f {
                0 => s.cells[5] ^= 1,
                1 => s.word0 ^= 1,
                2 => s.tape_at += 1,
                3 => s.tape_len += 1,
                _ => s.pc_f += 2,
            }
            off.push(s);
        }
        for s in off {
            let bad = vec![chunk(0, initial.clone(), a.clone(), vec![], vec![], [0; 128]), chunk(1, s.clone(), b.clone(), vec![], vec![], [0; 128])];
            assert!(check_seams(&bad, &initial).is_err(), "{s:?}");
        }
        let first_off = vec![chunk(0, a.clone(), b.clone(), vec![], vec![], [0; 128])];
        assert!(check_seams(&first_off, &initial).is_err(), "chunk 0 off the initial state");
        let swapped = vec![chunk(1, initial.clone(), a.clone(), vec![], vec![], [0; 128])];
        assert!(check_seams(&swapped, &initial).is_err(), "a chunk out of order");
    }

    /// The temps' carry: a chunk's first write of a temp gets the last value an earlier chunk left in it XORed into
    /// its inc_reg; a temp no earlier chunk wrote keeps inc_reg (old value 0); later writes are untouched.
    #[test]
    fn temps_carry_into_the_first_write() {
        let write = |wa: u8, wv: u64| CycleJ { wa, wv, inc_reg: wv, ..CycleJ::default() };
        let mut end0 = [0u64; 128];
        end0[40] = 0xaa;
        end0[41] = 0xbb;
        let mut end1 = [0u64; 128];
        end1[40] = 0x11;
        end1[41] = 0xbb;
        let mut end2 = [0u64; 128];
        end2[41] = 0x22;
        let s = seam(0, 0);
        let mut chunks = vec![
            chunk(0, s.clone(), s.clone(), vec![write(40, 0xaa), write(41, 0xbb)], vec![(40, 0), (41, 1)], end0),
            chunk(1, s.clone(), s.clone(), vec![write(40, 0x10), write(40, 0x11)], vec![(40, 0)], end1),
            chunk(2, s.clone(), s.clone(), vec![write(41, 0x22), write(42, 0x33)], vec![(41, 0), (42, 1)], end2),
        ];
        carry_temps(&mut chunks);
        assert_eq!((chunks[0].cycles[0].inc_reg, chunks[0].cycles[1].inc_reg), (0xaa, 0xbb), "chunk 0 starts from 0");
        assert_eq!(chunks[1].cycles[0].inc_reg, 0x10 ^ 0xaa, "v40's first write in chunk 1 overwrites chunk 0's 0xaa");
        assert_eq!(chunks[1].cycles[1].inc_reg, 0x11, "a later write in the chunk is untouched");
        assert_eq!(chunks[2].cycles[0].inc_reg, 0x22 ^ 0xbb, "v41 carries over chunk 1, which did not write it");
        assert_eq!(chunks[2].cycles[1].inc_reg, 0x33, "v42 was never written before");
    }

    /// The lowest refused chunk's refusal wins over a later chunk's and over pass 1's ("the workers stopped");
    /// skipped chunks are dropped; without a refusal the chunks come back in order.
    #[test]
    fn the_first_refused_chunk_wins() {
        let r = |row: &'static str, why: &str| Refusal { row, why: why.into() };
        let stopped = || Err(r(TRACER, "the workers stopped"));
        let outs = vec![Err((5, r("S1", "five"))), Ok(None), Err((3, r(tracer_layer::DIVERGENCE, "three"))), Err((4, r("S1", "four")))];
        let got = settle(outs, stopped()).err().expect("refused");
        assert_eq!((got.row, got.why.as_str()), (tracer_layer::DIVERGENCE, "three"));
        let pass1 = settle(Vec::new(), stopped()).err().expect("pass 1's refusal");
        assert_eq!(pass1.why, "the workers stopped");
        let (chunks, end) = honest_run();
        let shuffled: Vec<_> = chunks.into_iter().rev().map(|c| Ok(Some(c))).collect();
        let (chunks, _) = settle(shuffled, Ok(end)).ok().expect("accepted");
        assert_eq!(chunks.iter().map(|c| c.index).collect::<Vec<_>>(), vec![0, 1]);
    }

    /// The pinned tracer's reservation and CSR registers are J8.4's cells 32..39, which kind 1's cells are
    /// seeded from at every chunk start; a tracer change fails here instead of at a run's first seam.
    #[test]
    fn the_tracer_numbers_the_csr_cells_as_kind_1() {
        let v = tracer::utils::virtual_registers::VirtualRegisterAllocator::new();
        let tracer = [
            v.reservation_w_register(),
            v.reservation_d_register(),
            v.trap_handler_register(),
            v.mscratch_register(),
            v.mepc_register(),
            v.mcause_register(),
            v.mtval_register(),
            v.mstatus_register(),
        ];
        let kind1 = [cells::RES_W, cells::RES_D, cells::MTVEC, cells::MSCRATCH, cells::MEPC, cells::MCAUSE, cells::MTVAL, cells::MSTATUS];
        assert_eq!(tracer, kind1);
    }

    const ENTRY: u64 = 0x40;
    const SECOND: u64 = 0x60;
    const HALT: u64 = 0x80;

    fn step() -> GroupOut {
        GroupOut { rows: 1, ..GroupOut::default() }
    }

    fn halting() -> GroupOut {
        GroupOut { rows: 1, lands_on_itself: true, halt_ok: true, ..GroupOut::default() }
    }

    /// A two-chunk run `finish` accepts (64 + 10 cycles, 40 + 7 groups, 2 + 1 M rows, 4 tape bytes read 2 + 2) and
    /// pass 1's end that agrees with it: window word 0, a cell and the tape change on the way.
    fn honest_run() -> (Vec<ChunkOut>, PassOneEnd) {
        let initial = SeamState { pc_f: ENTRY, cells: [0; 40], word0: 7, tape_at: 0, tape_len: 4 };
        let mut mid = initial.clone();
        mid.pc_f = SECOND;
        mid.cells[5] = 3;
        mid.tape_at = 2;
        let mut last = mid.clone();
        last.pc_f = HALT;
        last.cells[6] = 9;
        last.word0 = 0x2a;
        last.tape_at = 4;
        let mut c0 = chunk(0, initial, mid.clone(), vec![CycleJ::default(); 64], vec![], [0; 128]);
        c0.stats = ChunkStats { groups: 40, m_rows: 2, max_k: Some(5), ..ChunkStats::default() };
        c0.first_group = Some((CODE_BASE + ENTRY, step()));
        let mut c1 = chunk(1, mid, last.clone(), vec![CycleJ::default(); 10], vec![], [0; 128]);
        c1.first_cycle = 64;
        c1.stats = ChunkStats { groups: 7, m_rows: 1, max_k: Some(9), ..ChunkStats::default() };
        c1.first_group = Some((CODE_BASE + SECOND, step()));
        c1.halt = Some((CODE_BASE + HALT, halting(), true));
        c1.final_words = [None, Some(1)];
        c1.device_touched = [false, true];
        let end = PassOneEnd {
            pc: CODE_BASE + HALT,
            cells: last.cells,
            word0: last.word0,
            ticks: 47,
            cycles: 74,
            m_total: 3,
            tape_at: 4,
            tape: vec![1, 2, 3, 4],
            outputs: vec![0x2a],
            panic: false,
        };
        (vec![c0, c1], end)
    }

    fn finish_run(chunks: Vec<ChunkOut>, end: PassOneEnd) -> Result<TracerRun, Refusal> {
        let config = MemConfig { max_input_size: 64, max_trusted_advice_size: 0, max_untrusted_advice_size: 0, max_output_size: 64, stack_size: 4096, heap_size: 32768, program_size: 0x100 };
        let layout = crate::jolt_eei::layout::Layout::new(&config).unwrap();
        let setup = Setup { entry: CODE_BASE + ENTRY, loaded: &[], text: (CODE_BASE, CODE_BASE + 0x100), layout: &layout, w_pc: 8, ops: 0, n_range: (1, 20), l_range: (4, 20) };
        finish(&setup, &Fixture::default(), chunks, end, 7, [0, 0], 4, 1, 20, 4, 20)
    }

    /// `finish` accepts the honest run (and the variants that only look like a refusal), with pass 1's facts.
    #[test]
    fn finish_accepts_the_honest_run() {
        let (chunks, end) = honest_run();
        let run = finish_run(chunks, end).expect("the honest run");
        let f = &run.facts;
        assert_eq!((f.steps, f.halt_cycle, f.n, f.l_ram, f.panic, run.m_total), (47, 73, 7, 4, false, 3));
        assert_eq!(f.outputs.len(), 64);
        assert_eq!(f.outputs[0], 0x2a);
        type Variant = fn(&mut Vec<ChunkOut>, &mut PassOneEnd);
        let variants: [(&str, Variant); 4] = [
            ("a pending self-landing, then another pc landing on itself", |c, _| {
                c[0].end_pending = Some(CODE_BASE + 0x50);
                c[1].first_group = Some((CODE_BASE + SECOND, GroupOut { lands_on_itself: true, ..step() }));
            }),
            ("a pending self-landing, then the same pc moving on", |c, _| c[0].end_pending = Some(CODE_BASE + SECOND)),
            ("both panic", |c, e| {
                c[1].stats.panic_store = true;
                c[1].final_words = [Some(1), None];
                e.panic = true;
            }),
            ("the termination word stored in an earlier chunk, untouched after", |c, _| {
                c[0].final_words = [None, Some(1)];
                c[0].device_touched = [false, true];
                c[1].final_words = [None, None];
                c[1].device_touched = [false, false];
            }),
        ];
        for (what, change) in variants {
            let (mut chunks, mut end) = honest_run();
            change(&mut chunks, &mut end);
            assert!(finish_run(chunks, end).is_ok(), "{what}");
        }
    }

    /// Every check of `finish` refuses its mutant of the honest run, with its own row and reason. Each mutant
    /// breaks exactly one check (the honest run passes all), so deleting that check makes its case fail.
    #[test]
    fn finish_refuses_each_mutant() {
        type Mutant = fn(&mut Vec<ChunkOut>, &mut PassOneEnd);
        let mutants: [(&str, &str, &str, Mutant); 24] = [
            ("seams: no chunk", "S1", "ran no instruction", |c, _| c.clear()),
            ("seams: chunk 0 off the initial pc", TRACER, "starts off", |c, _| c[0].start.pc_f += 4),
            ("seams: a seam's cell", TRACER, "starts off", |c, _| c[1].start.cells[5] ^= 1),
            ("seams: a seam's window word 0", TRACER, "starts off", |c, _| c[1].start.word0 ^= 1),
            ("seams: a seam's tape read", TRACER, "starts off", |c, _| c[1].start.tape_at += 1),
            ("seams: a missing chunk", TRACER, "is missing", |c, _| c[1].index = 2),
            ("end seam: the tracer ends elsewhere", TRACER, "the run ends at", |_, e| e.pc += 4),
            ("end seam: a kind-1-only cell write in the last chunk", TRACER, "the run ends at", |c, _| c[1].end.cells[7] ^= 1),
            ("end seam: a kind-1-only store to window word 0 in the last chunk", TRACER, "the run ends at", |c, _| c[1].end.word0 ^= 1),
            ("end seam: the end tape read", TRACER, "the run ends at", |_, e| e.tape_at += 1),
            ("end seam: the end tape length", TRACER, "the run ends at", |_, e| e.tape.push(5)),
            ("halt: kind 1 halts before the tracer's last", "S1", "kind 1 halts before", |c, _| c[0].stats.early_halt = true),
            ("halt: the tracer's last is not kind 1's halt", "S1", "not kind 1's halt", |c, _| c[1].halt.as_mut().unwrap().2 = false),
            ("halt: a multi-row halt", "S1", "not kind 1's halt", |c, _| c[1].halt.as_mut().unwrap().1.rows = 2),
            ("halt: no halting group", TRACER, "no halting group", |c, _| c[1].halt = None),
            ("halt across a seam: a JALR self-landing again across the seam", "S1", "HaltNotOk", |c, _| {
                c[0].end_pending = Some(CODE_BASE + SECOND);
                c[1].first_group = Some((CODE_BASE + SECOND, GroupOut { lands_on_itself: true, ..step() }));
            }),
            ("the group count", TRACER, "are not pass 1's", |_, e| e.ticks += 1),
            ("the M count", TRACER, "are not pass 1's", |_, e| e.m_total += 1),
            ("the tracer panics, kind 1 does not store", TRACER, "panic stores", |_, e| e.panic = true),
            ("kind 1 stores the panic word, the tracer's flag is clear", TRACER, "panic stores", |c, _| c[0].stats.panic_store = true),
            ("final words: no termination store", "S5", "termination word 0x0", |c, _| c[1].final_words = [None, None]),
            ("final words: the termination store is not 1", "S5", "termination word 0x2", |c, _| c[1].final_words = [None, Some(2)]),
            ("final words: a panic word without the flag", "S5", "panic word is 0x1", |c, _| c[0].final_words = [Some(1), None]),
            ("a chunk touches the termination word an earlier chunk stored", TRACER, "after chunk 0 stored it", |c, _| {
                c[0].final_words = [None, Some(1)];
                c[0].device_touched = [false, true];
            }),
        ];
        for (what, row, why, change) in mutants {
            let (mut chunks, mut end) = honest_run();
            change(&mut chunks, &mut end);
            match finish_run(chunks, end) {
                Ok(_) => panic!("{what}: accepted"),
                Err(r) => assert!(r.row == row && r.why.contains(why), "{what}: refused with {}: {}", r.row, r.why),
            }
        }
    }
}
