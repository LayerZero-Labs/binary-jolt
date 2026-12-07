//! Jolt executes each guest instruction once. Save the architectural values used by single-row
//! instructions and the inline advice used by expanded instructions, in memory, for both witness
//! passes to read. Only one guest instruction's Jolt cycles reside in memory at a time; the saved
//! trace stores 32 bytes per guest instruction, plus exceptional addresses and variable effects.
//!
//! The trace is kept in chunks, each readable once the tracer has filled it, so the first pass can run beside the
//! tracer ([`GuestTrace::record_beside`]): [`FIRST_CHUNK_STEPS`] instructions first, then twice as many in each next
//! chunk up to [`MAX_CHUNK_STEPS`].
use std::ops::Range;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use jolt_common::jolt_device::MemoryConfig;
use jolt_inlines_fixtures as _;
use jolt_riscv::RamAccess;
use jolt_tracer::emulator::cpu::{AdviceTape, Cpu};
use jolt_tracer::instruction::Cycle;

use super::exec::{Unsat, CODE_BASE};
use super::params::{ProgramRecord, Refusal};
use super::table::{
    wvec::{kflag, RowJ},
    TableJ,
};
use super::templates::inlines::{glv, lookup, InlineTemplate, Lookup, Origin};
use crate::runtime::prefault::{self, Prefault};
use crate::zkvm::jolt_eei::{reference, Fixture};

/// A guest instruction, before translation to the circuit's row sequence ([`TraceReader::advance`]
/// has checked its PC).
#[derive(Clone, Copy, Default)]
pub(super) struct GuestStep<'a> {
    pub next: u64,
    pub reads: [u64; 2],
    pub write: u64,
    pub advice: &'a [u64],
    /// Register writes whose Jolt row survives lowering. A split row forwards its final result;
    /// Magnetar computes the newly introduced intermediate. Indexed by Magnetar template row.
    pub writes: &'a [(usize, u64)],
    /// Ordinary RAM stores. Device writes must use the proof's panic/termination semantics.
    pub stores: &'a [(usize, u64, u64)],
}

/// The common step holds the two fetch coordinates and the three architectural values.
#[derive(Clone, Copy)]
struct Recorded {
    pc: u32,
    next: u32,
    reads: [u64; 2],
    write: u64,
}

#[derive(Clone, Copy)]
struct StepDetails {
    pc: u64,
    next: u64,
    appended: u32,
    advice: u32,
    writes: u32,
    stores: u32,
}

impl Recorded {
    // A validated guest PC fits in 30 bits. An escape holds the index of an
    // exceptional step within this chunk, including either full-width address.
    const EXTENDED: u32 = 1 << 31;
}

/// The variable fields of the instruction being traced.
#[derive(Default)]
struct Effects {
    advice: Vec<u64>,
    writes: Vec<(usize, u64)>,
    stores: Vec<(usize, u64, u64)>,
}

/// Guest instructions in the first chunk of a [`GuestTrace`]: a reader beside the tracer reads a chunk once it is
/// full, or once the tracer has stopped, so a small first chunk lets it start early.
const FIRST_CHUNK_STEPS: usize = 1 << 10;

/// Guest instructions in the largest chunk (32 MiB of [`Recorded`]). Each chunk holds twice as many as the one before
/// up to this size, so that a long run is recorded into few large blocks, which the allocator backs with huge pages
/// (small blocks take a page fault per 4 KiB). Only the chunk being filled is unpublished; a reader beside the tracer
/// can still trail it by any number of chunks (an instruction that appended to the advice tape waits for the run's end
/// while the tracer publishes the rest), which takes no memory beyond the trace's, kept whole for the witness anyway.
const MAX_CHUNK_STEPS: usize = 1 << 20;

/// Chunks from this many instructions on (2 MiB) are faulted in ahead of the tracer by [`PREFAULT_HELPERS`] helper
/// threads ([`crate::runtime::prefault`]), started at the first such chunk: a run that never reaches one starts none,
/// nor does any run with `MAGNETAR_PREFAULT=0`.
const PREFAULT_MIN_STEPS: usize = 1 << 16;

/// Helper threads faulting in a large chunk's pages ahead of the tracer: one faults pages in (about 20 GB/s with huge
/// pages) several times faster than the tracer fills them.
const PREFAULT_HELPERS: usize = 1;

/// The tracer reports its position in a prefaulted chunk every this many instructions (512 KiB).
const PREFAULT_REPORT_STEPS: usize = 1 << 14;

/// Consecutive recorded instructions with their variable fields, and the chunk after them once the tracer links it.
/// A linked chunk does not change.
#[derive(Default)]
struct Chunk {
    steps: Vec<Recorded>,
    details: Vec<StepDetails>,
    advice: Vec<u64>,
    writes: Vec<(usize, u64)>,
    stores: Vec<(usize, u64, u64)>,
    next: OnceLock<Box<Chunk>>,
}

/// What the tracer leaves at its stall.
struct TraceEnd {
    /// The advice tape at the end: the fixture's `from` bytes, then the run's appends.
    tape: Vec<u8>,
    from: usize,
    outputs: Vec<u8>,
    panic: bool,
    steps: usize,
}

/// Whether the recorder has started recording the guest's run (recorded its first instruction), and whether it has
/// stopped (no chunk will be linked any more): at the run's end, or at a failure, before the run's first instruction
/// too.
#[derive(Default)]
struct Recording {
    started: bool,
    stopped: bool,
}

/// A guest's trace: its chunks after an empty head, filled by one recorder ([`GuestTrace::generate`], or the tracer
/// thread of [`GuestTrace::record_beside`]) while readers may already read the linked ones.
pub(super) struct GuestTrace {
    head: Chunk,
    end: OnceLock<TraceEnd>,
    /// How far the recorder is; readers wait on `linked` for it to start, for a chunk, or for it to stop.
    recording: Mutex<Recording>,
    linked: Condvar,
    /// Instructions in the first chunk and in the largest one.
    first_chunk: usize,
    max_chunk: usize,
}

impl Drop for GuestTrace {
    /// Frees the chunks one after the other (a recursive drop of the list would take stack in proportion to it).
    fn drop(&mut self) {
        let mut next = self.head.next.take();
        while let Some(mut chunk) = next {
            next = chunk.next.take();
        }
    }
}

fn refuse_execution(why: String) -> String {
    format!("honest run: {:?}", Refusal { row: "S1", why })
}

impl GuestTrace {
    /// The trace of the guest's run to its stall, recorded before it is returned.
    pub fn generate(
        record: &ProgramRecord,
        fixture: &Fixture,
        table: &TableJ,
        max_steps: usize,
    ) -> Result<Self, String> {
        let trace = Self::empty();
        trace.record(record, fixture, table, max_steps)?;
        Ok(trace)
    }

    /// A trace to record ([`Self::record`], [`Self::record_beside`]).
    pub fn empty() -> Self {
        Self::in_chunks(FIRST_CHUNK_STEPS, MAX_CHUNK_STEPS)
    }

    /// A trace to record in chunks of `first` instructions, then twice as many as the chunk before, up to `max`.
    fn in_chunks(first: usize, max: usize) -> Self {
        assert!(0 < first && first <= max, "chunks hold instructions");
        Self {
            head: Chunk::default(),
            end: OnceLock::new(),
            recording: Mutex::default(),
            linked: Condvar::new(),
            first_chunk: first,
            max_chunk: max,
        }
    }

    /// Records the guest's run while `read` runs over a reader of the trace on the calling thread. The tracer runs on
    /// a thread of its own, with the stack of a prover worker, and makes no rayon call; `parts.trace` is its
    /// measurement scope, at the calling thread's depth. The guest's prints take the stdout lock on that thread, so no
    /// caller may hold it across this call while the guest may print (`assemble::Preprocessed::parts`); a call from a
    /// worker of the prover's pool traces on its own thread, as before (`assemble::Pass`). `read` starts once the
    /// tracer has recorded the run's first instruction, so that a refusal before or at it (an input too long, a fault
    /// of the entry instruction) is as prompt as the tracer's alone: `read` does not run then. The reader sees the
    /// instructions as [`Self::generate`]'s trace holds them, waiting for each chunk until the tracer has filled it.
    /// The tracer's result comes first, as if it had run first: its error, or a panic outside its guest-fault
    /// boundary, is returned or resumed whatever `read` did; `read`'s result, or its panic, only after the tracer has
    /// recorded the whole run.
    pub fn record_beside<'s, R>(
        &'s self,
        record: &ProgramRecord,
        fixture: &Fixture,
        table: &TableJ,
        max_steps: usize,
        read: impl FnOnce(TraceReader<'s>) -> R,
    ) -> Result<R, String> {
        let depth = crate::runtime::measure::depth();
        let trace = || {
            crate::runtime::measure::with_depth(depth, || {
                let m = crate::runtime::measure::scope("parts.trace", None);
                let traced = self.record(record, fixture, table, max_steps);
                m.end(None);
                traced
            })
        };
        let first_pass = || catch_unwind(AssertUnwindSafe(|| read(self.reader())));
        // Built before the thread and moved into it: however that thread ends (a panic before its recorder exists,
        // in a spawn hook or in its measurement scope), or when its closure is dropped uncalled (no thread), the trace
        // is stopped, so that this thread, waiting for the run's first instruction, goes on to join it.
        let stopped = StoppedOnDrop(self);
        let (traced, read) = std::thread::scope(|scope| {
            let tracer = std::thread::Builder::new()
                .name("magnetar-tracer".into())
                .stack_size(crate::runtime::workers::WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    let _stopped = stopped;
                    trace()
                });
            match tracer {
                Ok(tracer) if self.started() => {
                    let read = first_pass();
                    (tracer.join(), Some(read))
                }
                // The tracer stopped before recording an instruction; or no thread: record, then read, on this one.
                // Either way the first pass runs only after a whole run.
                tracer => {
                    let traced = match tracer {
                        Ok(tracer) => tracer.join(),
                        Err(_) => Ok(trace()),
                    };
                    let read = matches!(traced, Ok(Ok(()))).then(first_pass);
                    (traced, read)
                }
            }
        });
        match traced {
            Err(panic) => resume_unwind(panic),
            Ok(traced) => traced?,
        }
        let read = read.expect("the first pass of a recorded run");
        Ok(read.unwrap_or_else(|panic| resume_unwind(panic)))
    }

    /// Runs the tracer to the guest's stall, into this (empty) trace, on the calling thread.
    pub fn record(
        &self,
        record: &ProgramRecord,
        fixture: &Fixture,
        table: &TableJ,
        max_steps: usize,
    ) -> Result<(), String> {
        #[cfg(test)]
        entries::record("tracer", fixture);
        // Jolt reports guest faults with panics. Keep the prover API's typed failure boundary.
        catch_unwind(AssertUnwindSafe(|| {
            self.run(record, fixture, table, max_steps)
        }))
        .map_err(|e| {
            let reason = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("guest fault");
            if reason.starts_with("Failed to read from advice tape") {
                "the advice tape ends before the requested read".to_owned()
            } else {
                format!("Jolt tracer stopped: {reason}")
            }
        })?
    }

    fn run(
        &self,
        record: &ProgramRecord,
        fixture: &Fixture,
        table: &TableJ,
        max_steps: usize,
    ) -> Result<(), String> {
        // First: however the run ends, before its first instruction too, dropping the recorder marks the trace stopped.
        let mut trace = Recorder::new(self, max_steps);
        let config = MemoryConfig::from(&record.config);
        let elf = record
            .elf
            .as_ref()
            .ok_or("tracing requires the guest ELF")?;
        let tape = fixture.advice_tape.clone().map(AdviceTape::from_bytes);
        let mut emu = jolt_tracer::create_emulator(
            elf.bytes(),
            None,
            &fixture.input,
            &fixture.untrusted_advice,
            &fixture.trusted_advice,
            &config,
            tape,
        );
        let mut rows = Vec::new();
        let mut effects = Effects::default();
        // Only a direct row's operands and writeback are read; the others keep the last ones.
        let (mut reads, mut write) = ([0u64; 2], 0u64);
        while emu.get_cpu().halted().is_none() {
            if emu.get_cpu().has_stalled() {
                return Err(refuse_execution("guest stalled without a halt instruction".into()));
            }
            if trace.steps == max_steps {
                return Err(refuse_execution("guest trace exceeds the program's cycle bound".into()));
            }
            let pc = emu.get_cpu().read_pc();
            let pc_f = pc
                .checked_sub(CODE_BASE)
                .ok_or("guest PC below the code window")?;
            if pc_f >= 1 << table.w_pc() || pc_f & 1 != 0 {
                return Err(format!("guest PC outside the program table: {pc:#x}"));
            }
            let row = table.fetch(pc_f);
            if row.flags & kflag::LIVE == 0 {
                return Err(format!("non-live guest row at {pc:#x}"));
            }
            let inline = if row.pc4 & 1 != 0 {
                inline_site(emu.get_mut_cpu(), pc)?
            } else {
                None
            };
            let direct = direct_guest_row(row);
            if direct {
                reads = [row.ra1, row.ra2].map(|r| emu.get_cpu().read_register(r) as u64);
            }
            let tape_len = emu.get_cpu().advice_tape.len();
            rows.clear();
            reference::tick(&mut emu, &mut rows).map_err(|fault| {
                let why = if fault.message.starts_with("Failed to read from advice tape") {
                    format!("the advice tape ends at {pc:#x}")
                } else {
                    fault.to_string()
                };
                refuse_execution(why)
            })?;
            if rows.is_empty() {
                return Err(format!("Jolt produced no trace for instruction at {pc:#x}"));
            }
            let next = emu
                .get_cpu()
                .read_pc()
                .checked_sub(CODE_BASE)
                .ok_or("guest successor below code window")?;
            if direct {
                write = emu.get_cpu().read_register(row.wd) as u64;
            }
            let appended = emu.get_cpu().advice_tape.len() - tape_len;
            effects.advice.clear();
            effects.advice.extend(rows.iter().filter_map(|r| match r {
                Cycle::VirtualAdvice(c) => Some(c.instruction.advice),
                _ => None,
            }));
            effects.writes.clear();
            effects.stores.clear();
            if let Some(template) = inline {
                effects.inline_effects(template, &rows)?;
            } else if row.pc4 & 1 != 0 || row.flags & kflag::STORE != 0 {
                effects.architectural_effects(table, pc_f, emu.get_cpu(), &rows);
            }
            trace.record(pc_f, next, reads, write, appended, &effects)?;
        }
        let tape = std::mem::take(&mut emu.get_mut_cpu().advice_tape).into_bytes();
        let device = emu
            .get_cpu()
            .mmu
            .jolt_device
            .as_ref()
            .ok_or("guest device missing")?;
        trace.finish(TraceEnd {
            tape,
            from: fixture.advice_tape.as_ref().map_or(0, Vec::len),
            outputs: device.outputs.clone(),
            panic: emu.get_cpu().halted() == Some(jolt_tracer::HaltKind::Panic),
            steps: trace.steps,
        });
        Ok(())
    }

    pub fn reader(&self) -> TraceReader<'_> {
        TraceReader {
            trace: self,
            chunk: &self.head,
            next: 0,
            at: 0,
            advice_at: 0,
            writes_at: 0,
            stores_at: 0,
            tape_at: 0,
            appended: &[],
            step: GuestStep::default(),
        }
    }

    pub fn check_outcome(&self, facts: &super::honest::RunFacts) -> Result<(), String> {
        let end = self
            .end
            .get()
            .ok_or("the guest trace was not recorded to its end")?;
        let same_output = facts
            .outputs
            .strip_prefix(end.outputs.as_slice())
            .is_some_and(|padding| padding.iter().all(|&b| b == 0));
        if !same_output || end.panic != facts.panic || end.steps as u64 != facts.steps {
            return Err("Magnetar's adapted trace differs from Jolt's guest outcome".into());
        }
        Ok(())
    }

    /// The recorder's state, also after a panic of a thread that held it (it holds the lock only to set or read it).
    fn recording(&self) -> MutexGuard<'_, Recording> {
        self.recording.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks the recorder stopped and wakes the readers waiting for it.
    fn stop(&self) {
        self.recording().stopped = true;
        self.linked.notify_all();
    }

    /// Waits until the recorder has recorded the run's first instruction or has stopped: whether it recorded one. A
    /// recorder that stopped before failed (the emulator refused the guest, an input too long for instance, or its
    /// first instruction faulted), or the run has no instruction.
    fn started(&self) -> bool {
        let mut recording = self.recording();
        while !recording.started && !recording.stopped {
            recording = self
                .linked
                .wait(recording)
                .unwrap_or_else(|e| e.into_inner());
        }
        recording.started
    }

    /// The chunk after `chunk`: once the recorder has linked it, or `None` when the recorder stopped without one.
    fn after<'t>(&'t self, chunk: &'t Chunk) -> Option<&'t Chunk> {
        if let Some(next) = chunk.next.get() {
            return Some(next);
        }
        let mut recording = self.recording();
        loop {
            if let Some(next) = chunk.next.get() {
                return Some(next);
            }
            if recording.stopped {
                return None;
            }
            recording = self
                .linked
                .wait(recording)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The run's end once the recorder reached the stall, or `None` when it stopped before.
    fn end(&self) -> Option<&TraceEnd> {
        if let Some(end) = self.end.get() {
            return Some(end);
        }
        let mut recording = self.recording();
        while !recording.stopped {
            recording = self
                .linked
                .wait(recording)
                .unwrap_or_else(|e| e.into_inner());
        }
        self.end.get()
    }
}

/// The recorder of a [`GuestTrace`]: it fills a chunk and links it after the last one when full. Dropped, it marks the
/// trace stopped, also when the tracer fails or panics, so that no reader waits for a chunk that will not come.
struct Recorder<'t> {
    trace: &'t GuestTrace,
    last: &'t Chunk,
    /// The chunk being filled: allocated at its first instruction, so that a run ending on a full chunk (or before its
    /// first instruction) reserves no next one.
    open: Chunk,
    /// The instructions the open chunk holds when full, and the advice, register writes and stores reserved for it.
    size: usize,
    sides: [usize; 4],
    /// The instructions recorded, and the most the run may record (its cycle bound).
    steps: usize,
    max_steps: usize,
    /// Helpers faulting in the open chunk's instructions ahead of the tracer, from the first chunk of
    /// [`PREFAULT_MIN_STEPS`] on (`None` before).
    pages: Option<Prefault>,
}

impl<'t> Recorder<'t> {
    fn new(trace: &'t GuestTrace, max_steps: usize) -> Self {
        Self {
            trace,
            last: &trace.head,
            open: Chunk::default(),
            size: trace.first_chunk,
            sides: [0; 4],
            steps: 0,
            max_steps,
            pages: None,
        }
    }

    /// The run's first instruction is recorded: readers waiting for the run to start ([`GuestTrace::started`]) go on.
    fn start(&mut self) {
        self.trace.recording().started = true;
        self.trace.linked.notify_all();
    }

    /// Append one traced instruction.
    fn record(
        &mut self,
        pc: u64,
        next: u64,
        reads: [u64; 2],
        write: u64,
        appended: usize,
        effects: &Effects,
    ) -> Result<(), String> {
        let len = |n: usize| {
            u32::try_from(n).map_err(|_| {
                format!(
                    "guest instruction at {:#x}: a trace field exceeds 2^32 entries",
                    CODE_BASE + pc
                )
            })
        };
        if self.open.steps.is_empty() {
            self.reserve();
        }
        let chunk = &mut self.open;
        let plain = appended == 0 && effects.advice.is_empty() && effects.writes.is_empty() && effects.stores.is_empty();
        let (pc_code, next_code) = if plain && pc < u64::from(Recorded::EXTENDED) && next <= u64::from(u32::MAX) {
            (pc as u32, next as u32)
        } else {
            let index = len(chunk.details.len())?;
            if index >= Recorded::EXTENDED {
                return Err("too many exceptional instructions in a trace chunk".into());
            }
            chunk.details.push(StepDetails {
                pc, next, appended: len(appended)?, advice: len(effects.advice.len())?,
                writes: len(effects.writes.len())?, stores: len(effects.stores.len())?,
            });
            (Recorded::EXTENDED | index, 0)
        };
        chunk.steps.push(Recorded { pc: pc_code, next: next_code, reads, write });
        chunk.advice.extend_from_slice(&effects.advice);
        chunk.writes.extend_from_slice(&effects.writes);
        chunk.stores.extend_from_slice(&effects.stores);
        if chunk.steps.len().is_multiple_of(PREFAULT_REPORT_STEPS) {
            if let Some(pages) = &self.pages {
                pages.writer_at(chunk.steps.as_ptr_range().end);
            }
        }
        self.steps += 1;
        if self.steps == 1 {
            self.start();
        }
        if self.open.steps.len() == self.size {
            self.link();
        }
        Ok(())
    }

    /// Allocates the open chunk at its first instruction when the allocator grants it, else its vectors grow as it
    /// fills (a growing vector copies its contents): its instructions, as many as it holds or as the run may still
    /// record if fewer, and its advice, register writes and stores at the sizes the chunk before suggests. A granted
    /// instruction vector of [`PREFAULT_MIN_STEPS`] or more is faulted in ahead of the tracer, unless that is switched
    /// off ([`prefault::enabled`]): it never moves, since the chunk is linked when full and the run records no more than
    /// it may.
    fn reserve(&mut self) {
        let [details, advice, writes, stores] = self.sides;
        let steps = self.steps_to_reserve();
        let chunk = &mut self.open;
        let granted = chunk.steps.try_reserve_exact(steps).is_ok();
        let _ = chunk.details.try_reserve_exact(details.min(steps));
        let _ = chunk.advice.try_reserve_exact(advice);
        let _ = chunk.writes.try_reserve_exact(writes);
        let _ = chunk.stores.try_reserve_exact(stores);
        if granted && steps >= PREFAULT_MIN_STEPS && prefault::enabled() {
            let pages = self.pages.get_or_insert_with(|| Prefault::new("magnetar-pages", PREFAULT_HELPERS));
            pages.block(chunk.steps.spare_capacity_mut());
        }
    }

    /// The instructions [`Self::reserve`] reserves for the open chunk: as many as it holds, or as the run may still
    /// record if fewer.
    fn steps_to_reserve(&self) -> usize {
        self.size.min(self.max_steps.saturating_sub(self.steps))
    }

    /// Links the full open chunk. The next one, twice as large up to the largest, is allocated at its first instruction
    /// ([`Self::reserve`]).
    fn link(&mut self) {
        let full = std::mem::take(&mut self.open);
        let size = (2 * self.size).min(self.trace.max_chunk);
        let scaled = |len: usize| len.saturating_mul(size) / self.size;
        self.sides = [full.details.len(), full.advice.len(), full.writes.len(), full.stores.len()].map(scaled);
        self.size = size;
        self.append(full);
    }

    /// Links `chunk` after the last one and wakes the readers waiting for it.
    fn append(&mut self, chunk: Chunk) {
        let last = self.last;
        assert!(
            last.next.set(Box::new(chunk)).is_ok(),
            "one recorder links the chunks"
        );
        self.last = last.next.get().expect("the chunk just linked");
        let _recording = self.trace.recording();
        self.trace.linked.notify_all();
    }

    /// The run reached its stall: the last chunk and the run's end.
    fn finish(&mut self, end: TraceEnd) {
        let last = std::mem::take(&mut self.open);
        if !last.steps.is_empty() {
            self.append(last);
        }
        assert!(self.trace.end.set(end).is_ok(), "one end of the run");
    }
}

impl Drop for Recorder<'_> {
    /// Then the prefault helpers are joined, before the open chunk is freed.
    fn drop(&mut self) {
        self.trace.stop();
        drop(self.pages.take());
    }
}

/// Marks a [`GuestTrace`] stopped when dropped: the tracer thread's first value, so that the trace stops also when
/// that thread ends before its recorder exists.
struct StoppedOnDrop<'t>(&'t GuestTrace);

impl Drop for StoppedOnDrop<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// Grumpkin's base and scalar field moduli (little-endian limbs).
const GRUMPKIN_Q: [u64; 4] = [0x43E1_F593_F000_0001, 0x2833_E848_79B9_7091, 0xB850_45B6_8181_585D, 0x3064_4E72_E131_A029];
const GRUMPKIN_R: [u64; 4] = [0x3C20_8C16_D87C_FD47, 0x9781_6A91_6871_CA8D, 0xB850_45B6_8181_585D, 0x3064_4E72_E131_A029];

/// Check D6 before entering the pinned inverse routine, which loops on a nonzero
/// multiple of the Grumpkin modulus.
fn inline_site(cpu: &mut Cpu, pc: u64) -> Result<Option<&'static InlineTemplate>, String> {
    let word = cpu.get_mut_mmu().load_word_raw(pc);
    if word & 0xfe00_607f == (6 << 25 | 0x0b) {
        let addr = cpu.read_register(((word >> 20) & 31) as u8) as u64;
        let mut divisor = [0u64; 4];
        for (i, limb) in divisor.iter_mut().enumerate() {
            *limb = cpu
                .get_mut_mmu()
                .load_doubleword(addr.wrapping_add(8 * i as u64))
                .map_err(|_| "unreadable Grumpkin divisor")?
                .0;
        }
        let m = if word & 0x1000 == 0 { &GRUMPKIN_Q } else { &GRUMPKIN_R };
        let zero = |v: &[u64]| v.iter().all(|&l| l == 0);
        if !zero(&divisor) && zero(&glv::divrem(&divisor, m).1) {
            return Err("nonterminating Grumpkin inverse".into());
        }
    }

    Ok(match lookup(word).map_err(|e| e.to_string())? {
        Lookup::Site { template, .. } => Some(template),
        _ => None,
    })
}

pub(super) fn direct_guest_row(row: &RowJ) -> bool {
    row.pc4 & 1 == 0 && row.ra1 < 32 && row.ra2 < 32 && row.wd < 32
}

impl Effects {
    /// CSR, atomic and advice-load instructions have Magnetar-specific microcode. Inject
    /// the architectural result at its last destination write and the actual RAM store
    /// at the template's memory row. Intermediate cells belong to the circuit.
    fn architectural_effects(&mut self, table: &TableJ, pc: u64, cpu: &Cpu, rows: &[Cycle]) {
        let mut row = table.fetch(pc);
        let mut index = 0;
        let mut dest = None;
        let mut store = None;
        loop {
            if (row.mode != 0 || row.mop != 0) && (1..32).contains(&row.wd) {
                dest = Some((index, row.wd));
            }
            if row.flags & kflag::STORE != 0 {
                store = Some(index);
            }
            if row.pc4 & 1 == 0 {
                break;
            }
            row = table.fetch(u64::from(row.pc4));
            index += 1;
        }
        if index > 0 {
            if let Some((i, rd)) = dest {
                self.writes.push((i, cpu.read_register(rd) as u64));
            }
        }
        if let Some(i) = store {
            if let Some(w) = rows.iter().rev().find_map(|r| match r.ram_access() {
                RamAccess::Write(w) if w.address >= CODE_BASE => Some(w),
                _ => None,
            }) {
                self.stores.push((i, w.address, w.post_value));
            }
        }
    }

    fn inline_effects(&mut self, template: &InlineTemplate, rows: &[Cycle]) -> Result<(), String> {
        if template.jolt_rows != rows.len() {
            return Err(format!(
                "{}: expected {} tracer rows, received {}",
                template.name,
                template.jolt_rows,
                rows.len()
            ));
        }
        for (i, &origin) in template.origin.iter().enumerate() {
            let Origin::Jolt { first, count } = origin else {
                continue;
            };
            // The first half of a split is Magnetar-specific. A fused load takes its
            // register result from the final Jolt row in the group.
            if template.origin.get(i + 1) == Some(&origin) {
                continue;
            }
            let source = &rows[first + count - 1];
            if let Some((_, _, value)) = source.rd_write() {
                self.writes.push((i, value));
            }
            if let RamAccess::Write(w) = source.ram_access() {
                if w.address >= CODE_BASE {
                    self.stores.push((i, w.address, w.post_value));
                }
            }
        }
        Ok(())
    }
}

/// A pass over a [`GuestTrace`], one guest instruction at a time. A clone continues from the same instruction.
#[derive(Clone)]
pub(super) struct TraceReader<'a> {
    trace: &'a GuestTrace,
    /// The chunk of the next instruction (until that instruction is read: the chunk of the one before).
    chunk: &'a Chunk,
    /// The next instruction, its index in the chunk, and where its advice, register writes and stores start there.
    next: usize,
    at: usize,
    advice_at: usize,
    writes_at: usize,
    stores_at: usize,
    /// The bytes of the run's appends to the advice tape read so far.
    tape_at: usize,
    pub appended: &'a [u8],
    pub step: GuestStep<'a>,
}

/// The next `len` entries after `*at`, advancing `*at` past them.
fn take(at: &mut usize, len: u32) -> Range<usize> {
    let range = *at..*at + len as usize;
    *at = range.end;
    range
}

impl<'a> TraceReader<'a> {
    /// Where the reader is: the next instruction, the starts of its advice, writes and stores in its chunk, and the
    /// tape read. Chunks end at fixed instructions, so two readers that read the same instructions are at one position.
    pub fn position(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.next,
            self.advice_at,
            self.writes_at,
            self.stores_at,
            self.tape_at,
        )
    }

    /// Reads the next instruction, whose PC must be `pc`. Beside the tracer, it waits until the tracer has recorded
    /// that instruction's chunk, and an instruction that appended to the advice tape until the tracer has finished
    /// (the tape's bytes are known only then); past the last instruction recorded it is a refusal.
    pub fn advance(&mut self, pc: u64) -> Result<(), Unsat> {
        let invalid = || Unsat::GuestTrace { pc_f: pc };
        while self.at == self.chunk.steps.len() {
            self.chunk = self.trace.after(self.chunk).ok_or_else(invalid)?;
            (self.at, self.advice_at, self.writes_at, self.stores_at) = (0, 0, 0, 0);
        }
        let chunk = self.chunk;
        let s = chunk.steps.get(self.at).ok_or_else(invalid)?;
        if s.pc & Recorded::EXTENDED == 0 {
            if u64::from(s.pc) != pc {
                return Err(invalid());
            }
            self.appended = &[];
            self.step = GuestStep { next: u64::from(s.next), reads: s.reads, write: s.write, ..GuestStep::default() };
        } else {
            let d = chunk.details.get((s.pc ^ Recorded::EXTENDED) as usize).filter(|d| d.pc == pc).ok_or_else(invalid)?;
            self.appended = match d.appended {
                0 => &[],
                len => {
                    let end = self.trace.end().ok_or_else(invalid)?;
                    let from = end.from + self.tape_at;
                    end.tape.get(from..from + len as usize).ok_or_else(invalid)?
                }
            };
            self.tape_at += d.appended as usize;
            self.step = GuestStep {
                next: d.next, reads: s.reads, write: s.write,
                advice: &chunk.advice[take(&mut self.advice_at, d.advice)],
                writes: &chunk.writes[take(&mut self.writes_at, d.writes)],
                stores: &chunk.stores[take(&mut self.stores_at, d.stores)],
            };
        }
        self.next += 1;
        self.at += 1;
        Ok(())
    }
}

/// Test support: the threads that entered the tracer ([`GuestTrace::record`]) and the first pass
/// (`honest::run_checkpointed_with`), by the address of the fixture they ran on. A test's own fixture tells its calls
/// from those of the tests running beside it.
#[cfg(test)]
pub(super) mod entries {
    use super::Fixture;
    use std::sync::Mutex;
    use std::thread::ThreadId;

    static SEEN: Mutex<Vec<(&'static str, usize, ThreadId)>> = Mutex::new(Vec::new());

    fn seen() -> std::sync::MutexGuard<'static, Vec<(&'static str, usize, ThreadId)>> {
        SEEN.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records that `site` ran on this thread for `fixture`.
    pub(in crate::zkvm::prover) fn record(site: &'static str, fixture: &Fixture) {
        let at = fixture as *const Fixture as usize;
        seen().push((site, at, std::thread::current().id()));
    }

    /// The sites that ran for `fixture` and their threads, in order, forgotten once taken. Taken before a call too, it
    /// drops what an earlier fixture at the same address left.
    pub(in crate::zkvm::prover) fn take(fixture: &Fixture) -> Vec<(&'static str, ThreadId)> {
        let at = fixture as *const Fixture as usize;
        let mut seen = seen();
        let mine = seen
            .iter()
            .filter(|e| e.1 == at)
            .map(|e| (e.0, e.2))
            .collect();
        seen.retain(|e| e.1 != at);
        mine
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::prover::{honest, keygen, ram::window::Window, templates, testkit};
    use crate::zkvm::prover::testkit::honest::IntervalRegions;

    /// A step's fixed fields: (pc, next, reads, write, bytes appended to the advice tape).
    type Fixed = (u64, u64, [u64; 2], u64, usize);

    /// The steps of [`each_pass_replays_every_step_with_its_own_fields`]: their fixed fields and their variable ones.
    fn steps() -> ([Fixed; 3], [Effects; 3]) {
        let fixed = [
            (4, 12, [1, 2], 3, 0),
            (12, 8, [4, 5], 6, 2),
            (8, 8, [7, 8], 9, 1),
        ];
        let effects = [
            Effects {
                advice: vec![42],
                writes: vec![(0, 7)],
                stores: Vec::new(),
            },
            Effects {
                advice: vec![u64::MAX; 1000],
                writes: Vec::new(),
                stores: vec![(1, 0x8000_0000, 5), (3, 0x8000_0008, 6)],
            },
            Effects::default(),
        ];
        (fixed, effects)
    }

    /// A trace of [`steps`] in chunks of `first` instructions, then up to `max`, ending with the advice tape `tape` of
    /// which the fixture's were the first byte.
    fn recorded((first, max): (usize, usize), tape: Vec<u8>) -> GuestTrace {
        let (fixed, effects) = steps();
        let trace = GuestTrace::in_chunks(first, max);
        let mut recorder = Recorder::new(&trace, usize::MAX);
        for (&(pc, next, reads, write, appended), e) in fixed.iter().zip(&effects) {
            recorder
                .record(pc, next, reads, write, appended, e)
                .unwrap();
        }
        recorder.finish(TraceEnd {
            tape,
            from: 1,
            outputs: Vec::new(),
            panic: false,
            steps: fixed.len(),
        });
        drop(recorder);
        trace
    }

    #[test]
    fn compact_and_exceptional_addresses_round_trip_in_one_chunk() {
        let compact_max = u64::from(Recorded::EXTENDED) - 1;
        let steps = [(compact_max, u64::from(u32::MAX)), (0, u64::MAX), (u64::MAX, 4), (4, 8)];
        let trace = GuestTrace::in_chunks(4, 4);
        let mut recorder = Recorder::new(&trace, steps.len());
        for (pc, next) in steps {
            recorder.record(pc, next, [pc, next], 42, 0, &Effects::default()).unwrap();
        }
        drop(recorder);
        assert_eq!(trace.head.next.get().unwrap().details.len(), 2);
        let mut reader = trace.reader();
        for (pc, next) in steps {
            reader.advance(pc).unwrap();
            assert_eq!((reader.step.next, reader.step.reads, reader.step.write), (next, [pc, next], 42));
            assert!(reader.step.advice.is_empty() && reader.step.writes.is_empty() && reader.step.stores.is_empty());
        }
    }

    #[test]
    fn each_pass_replays_every_step_with_its_own_fields() {
        let (fixed, effects) = steps();
        // In one chunk, in chunks of two (an instruction's fields in two chunks' vectors), one by one, and in chunks
        // of one then two.
        for chunk_steps in [(FIRST_CHUNK_STEPS, MAX_CHUNK_STEPS), (2, 2), (1, 1), (1, 2)] {
            let trace = recorded(chunk_steps, vec![9, 1, 2, 3]);
            for _ in 0..2 {
                let mut reader = trace.reader();
                for ((&(pc, next, reads, write, _), e), appended) in
                    fixed.iter().zip(&effects).zip([&[][..], &[1, 2], &[3]])
                {
                    reader.advance(pc).unwrap();
                    let s = reader.step;
                    assert_eq!((s.next, s.reads, s.write), (next, reads, write));
                    assert_eq!(
                        (s.advice, s.writes, s.stores),
                        (&e.advice[..], &e.writes[..], &e.stores[..])
                    );
                    assert_eq!(reader.appended, appended);
                }
                assert!(reader.advance(8).is_err(), "past the last step");
            }
            // Another PC than the recorded one, or an append past the tape's end, is a refusal.
            assert!(trace.reader().advance(8).is_err());
            let short = recorded(chunk_steps, vec![9, 1]);
            let mut reader = short.reader();
            reader.advance(4).unwrap();
            assert!(reader.advance(12).is_err());
        }
    }

    /// A reader beside the recorder waits for each chunk and reads the same steps; one past the end of a recorder that
    /// stopped without reaching the stall is refused (no wait), as is an append whose bytes never came.
    #[test]
    fn a_reader_beside_the_recorder_waits_for_each_chunk() {
        let (fixed, effects) = steps();
        let n = 40;
        let trace = GuestTrace::in_chunks(3, 3);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut recorder = Recorder::new(&trace, usize::MAX);
                for i in 0..n {
                    let (pc, next, reads, write, _) = fixed[i % 3];
                    recorder
                        .record(pc, next, reads, write, 0, &effects[i % 3])
                        .unwrap();
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                recorder.finish(TraceEnd {
                    tape: Vec::new(),
                    from: 0,
                    outputs: Vec::new(),
                    panic: false,
                    steps: n,
                });
            });
            let mut reader = trace.reader();
            for i in 0..n {
                let (pc, next, reads, write, _) = fixed[i % 3];
                reader.advance(pc).unwrap();
                let s = reader.step;
                assert_eq!(
                    (s.next, s.reads, s.write, s.advice),
                    (next, reads, write, &effects[i % 3].advice[..])
                );
                assert_eq!(reader.position().0, i + 1);
            }
            assert!(
                reader.advance(fixed[n % 3].0).is_err(),
                "past the last step"
            );
        });

        // Stopped after 5 steps (a tracer error): 3 in a linked chunk, 2 never linked.
        let failed = GuestTrace::in_chunks(3, 3);
        let mut recorder = Recorder::new(&failed, usize::MAX);
        for i in 0..5 {
            let (pc, next, reads, write, _) = fixed[i % 3];
            recorder
                .record(pc, next, reads, write, 0, &effects[i % 3])
                .unwrap();
        }
        drop(recorder);
        let mut reader = failed.reader();
        for &(pc, ..) in &fixed {
            reader.advance(pc).unwrap();
        }
        assert!(
            reader.advance(fixed[0].0).is_err(),
            "the steps never linked"
        );
        // An append in a run that stopped before its end: the tape's bytes are unknown.
        let failed = GuestTrace::in_chunks(1, 1);
        let mut recorder = Recorder::new(&failed, usize::MAX);
        for (&(pc, next, reads, write, appended), e) in fixed.iter().zip(&effects) {
            recorder
                .record(pc, next, reads, write, appended, e)
                .unwrap();
        }
        drop(recorder);
        let mut reader = failed.reader();
        reader.advance(4).unwrap();
        assert!(reader.advance(12).is_err(), "no tape");
    }

    /// The witness pass's items replay the traced run: from checkpoints taken every 64 cycles and thinned to at most
    /// 4 by count, or to at most 3 by a zero memory budget (each thinning after an exact count of the pages they
    /// hold), so that on long runs `every` doubles many times and checkpoints fall inside expanded instructions, the
    /// items give the run's cycles to the halt; the stall is its next cycle and the M cycles are counted to the halt.
    #[test]
    fn checkpointed_items_replay_the_traced_run() {
        for name in [
            "fibonacci",
            "advice-consumer",
            "advice-demo",
            "sha2-ex",
            "secp256k1-ecdsa-verify",
        ] {
            let (elf, config, fixture) = testkit::corpus_guest(name);
            let keygen = keygen::KeygenOptions {
                mode: Some(super::super::params::ProgramMode::Committed),
                n_max: None,
            };
            let record = keygen::program_record_with(&elf, config, &keygen).unwrap();
            let table = TableJ::build(&record, templates::STANDARD_PROVIDERS).unwrap();
            let text = (record.image.text_start, record.image.text_end);
            let l_range = Window::bounds(&record.layout, text).unwrap();
            let regions =
                |panic| IntervalRegions::from_layout(&record.layout, text, l_range.1, panic);
            let setup = honest::Setup {
                entry: record.image.entry,
                loaded: &record.image.loaded,
                text,
                layout: &record.layout,
                w_pc: table.w_pc(),
                ops: table.ops,
                n_range: (8, 24),
                l_range,
            };
            let trace = GuestTrace::generate(&record, &fixture, &table, 1 << 24).unwrap();
            let mut cycles = Vec::new();
            let facts = honest::run_with_trace(
                &setup,
                &table,
                regions,
                &fixture,
                Some(&mut trace.reader()),
                |c| cycles.push(c),
            )
            .unwrap();
            // Thinned by count (at most 4), then by a zero budget (at most 3).
            for (kept, budget, most) in [(4, usize::MAX, 4), (512, 0, 3)] {
                let (again, replay) = honest::run_checkpointed_with(
                    &setup,
                    &table,
                    regions,
                    &fixture,
                    Some(trace.reader()),
                    64,
                    kept,
                    budget,
                )
                .unwrap();
                assert_eq!(again, facts, "{name}: the same facts");
                let halt = facts.halt_cycle;
                assert!(
                    replay.checkpoints.len() <= most && (replay.every > 64 || halt < most * 64),
                    "{name}: thinned checkpoints"
                );
                assert!(
                    replay
                        .checkpoints
                        .iter()
                        .enumerate()
                        .all(|(i, c)| c.at == i * replay.every),
                    "{name}: every multiple of `every`"
                );
                assert_eq!(
                    replay.checkpoints.len(),
                    halt / replay.every + 1,
                    "{name}: to the halt"
                );
                let mut replayed = Vec::new();
                for i in 0..replay.checkpoints.len() {
                    replay
                        .item(&table, i, replay.every, halt, |c| replayed.push(c))
                        .unwrap();
                }
                assert!(
                    replayed == cycles[..=halt],
                    "{name}: the run's cycles to the halt"
                );
                assert_eq!(
                    replay.stall,
                    cycles.get(halt + 1).copied(),
                    "{name}: the stall"
                );
                assert!(
                    cycles[halt + 1..].iter().all(|c| Some(*c) == replay.stall),
                    "{name}: the padding repeats the stall"
                );
                assert_eq!(
                    replay.m_cycles,
                    cycles[..=halt].iter().filter(|c| c.mop != 0).count(),
                    "{name}: the M cycles"
                );
            }
        }
    }

    #[test]
    fn adapted_witness_matches_each_reference_cycle() {
        for name in ["muldiv", "sha2-ex", "advice-demo", "secp256k1-ecdsa-verify"] {
            let (elf, config, fixture) = testkit::corpus_guest(name);
            let record = keygen::program_record_with(
                &elf,
                config,
                &keygen::KeygenOptions {
                    mode: Some(super::super::params::ProgramMode::Committed),
                    n_max: None,
                },
            )
            .unwrap();
            let table = TableJ::build(&record, templates::STANDARD_PROVIDERS).unwrap();
            let text = (record.image.text_start, record.image.text_end);
            let l_range = Window::bounds(&record.layout, text).unwrap();
            let regions = |panic| IntervalRegions::from_layout(&record.layout, text, l_range.1, panic);
            let setup = honest::Setup {
                entry: record.image.entry,
                loaded: &record.image.loaded,
                text,
                layout: &record.layout,
                w_pc: table.w_pc(),
                ops: table.ops,
                n_range: (8, 24),
                l_range,
            };
            let reference = honest::run_with(&setup, &table, regions, &fixture).unwrap();
            let trace = GuestTrace::generate(&record, &fixture, &table, 1 << 24).unwrap();
            let mut index = 0;
            let actual = honest::run_with_trace(
                &setup,
                &table,
                regions,
                &fixture,
                Some(&mut trace.reader()),
                |row| {
                    assert_eq!(reference.run.cycles[index], row, "{name}, cycle {index}");
                    index += 1;
                },
            )
            .unwrap();
            assert_eq!(index, reference.run.cycles.len(), "{name}");
            assert_eq!(actual, honest::RunFacts::of(&reference), "{name}");
            trace.check_outcome(&actual).unwrap();
        }
    }

    /// A corpus guest's record (committed mode), its table and its fixture.
    fn guest(name: &str) -> (ProgramRecord, TableJ, Fixture) {
        let (elf, config, fixture) = testkit::corpus_guest(name);
        let keygen = keygen::KeygenOptions {
            mode: Some(super::super::params::ProgramMode::Committed),
            n_max: None,
        };
        let record = keygen::program_record_with(&elf, config, &keygen).unwrap();
        let table = TableJ::build(&record, templates::STANDARD_PROVIDERS).unwrap();
        (record, table, fixture)
    }

    /// The run's setup for [`guest`]'s record and table, n up to 24, with the window's largest L.
    fn setup<'a>(record: &'a ProgramRecord, table: &TableJ) -> honest::Setup<'a> {
        let text = (record.image.text_start, record.image.text_end);
        honest::Setup {
            entry: record.image.entry,
            loaded: &record.image.loaded,
            text,
            layout: &record.layout,
            w_pc: table.w_pc(),
            ops: table.ops,
            n_range: (8, 24),
            l_range: Window::bounds(&record.layout, text).unwrap(),
        }
    }

    /// The first pass beside the tracer reads the run the recorded trace holds: in chunks of 1, 5 and 64 instructions,
    /// doubling from 1 to 64 and in the shipped sizes, the same cycles and facts, the same outcome, and checkpoints (every 64 cycles, thinned
    /// to at most 16) whose items replay the run's cycles, each item checking its end against the next checkpoint's
    /// reader position.
    #[test]
    fn the_first_pass_beside_the_tracer_reads_the_recorded_run() {
        for name in [
            "fibonacci",
            "advice-consumer",
            "advice-demo",
            "sha2-ex",
            "secp256k1-ecdsa-verify",
        ] {
            let (record, table, fixture) = guest(name);
            let setup = setup(&record, &table);
            let regions = |panic| {
                IntervalRegions::from_layout(&record.layout, setup.text, setup.l_range.1, panic)
            };
            let trace = GuestTrace::generate(&record, &fixture, &table, 1 << 24).unwrap();
            let mut cycles = Vec::new();
            let facts = honest::run_with_trace(
                &setup,
                &table,
                regions,
                &fixture,
                Some(&mut trace.reader()),
                |c| cycles.push(c),
            )
            .unwrap();
            let halt = facts.halt_cycle;
            for chunk_steps in [
                (1, 1),
                (5, 5),
                (64, 64),
                (1, 64),
                (FIRST_CHUNK_STEPS, MAX_CHUNK_STEPS),
            ] {
                let (first, max) = chunk_steps;
                let beside = GuestTrace::in_chunks(first, max);
                let mut streamed = Vec::new();
                let again = beside
                    .record_beside(&record, &fixture, &table, 1 << 24, |mut reader| {
                        honest::run_with_trace(
                            &setup,
                            &table,
                            regions,
                            &fixture,
                            Some(&mut reader),
                            |c| streamed.push(c),
                        )
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(again, facts, "{name}, chunks of {chunk_steps:?}: the facts");
                assert!(
                    streamed == cycles,
                    "{name}, chunks of {chunk_steps:?}: the cycles"
                );
                beside.check_outcome(&facts).unwrap();

                let beside = GuestTrace::in_chunks(first, max);
                let (again, replay) = beside
                    .record_beside(&record, &fixture, &table, 1 << 24, |reader| {
                        honest::run_checkpointed_with(
                            &setup,
                            &table,
                            regions,
                            &fixture,
                            Some(reader),
                            64,
                            16,
                            usize::MAX,
                        )
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    again, facts,
                    "{name}, chunks of {chunk_steps:?}: the checkpointed facts"
                );
                let mut replayed = Vec::new();
                for i in 0..replay.checkpoints.len() {
                    replay
                        .item(&table, i, replay.every, halt, |c| replayed.push(c))
                        .unwrap();
                }
                assert!(
                    replayed == cycles[..=halt],
                    "{name}, chunks of {chunk_steps:?}: the items"
                );
            }
        }
    }

    fn first_pass_panics(_: TraceReader<'_>) {
        panic!("the first pass")
    }

    /// The tracer's result comes first, as when it ran before the first pass: its error (here the cycle bound, half
    /// the guest's instructions, so that the first pass reads chunks before the error) is returned whatever the first
    /// pass did, a refusal at the end of what was recorded or a panic; with the tracer's success, the first pass's own
    /// result or panic.
    #[test]
    fn the_tracers_error_comes_before_the_first_pass() {
        let (record, table, fixture) = guest("sha2-ex");
        let setup = setup(&record, &table);
        let regions = |panic| {
            IntervalRegions::from_layout(&record.layout, setup.text, setup.l_range.1, panic)
        };
        let whole = GuestTrace::generate(&record, &fixture, &table, 1 << 24).unwrap();
        let bound = whole.end.get().unwrap().steps / 2;
        assert!(bound > 64, "sha2-ex runs {} instructions", 2 * bound);
        let Err(alone) = GuestTrace::generate(&record, &fixture, &table, bound) else {
            panic!("the cycle bound stops the tracer");
        };
        let beside = GuestTrace::in_chunks(4, 16);
        let refused = beside.record_beside(&record, &fixture, &table, bound, |reader| {
            honest::run_checkpointed(&setup, &table, regions, &fixture, Some(reader))
                .map(|(f, _)| f)
        });
        assert_eq!(
            refused.map(|_| ()),
            Err(alone.clone()),
            "after a refusal of the first pass"
        );
        let beside = GuestTrace::in_chunks(4, 16);
        let panicked = beside.record_beside(&record, &fixture, &table, bound, first_pass_panics);
        assert_eq!(panicked, Err(alone), "after a panic of the first pass");

        let beside = GuestTrace::empty();
        let own = beside.record_beside(&record, &fixture, &table, 1 << 24, |_| {
            Err::<(), _>("its own")
        });
        assert_eq!(own, Ok(Err("its own")));
        let payload = catch_unwind(AssertUnwindSafe(|| {
            GuestTrace::empty().record_beside(&record, &fixture, &table, 1 << 24, first_pass_panics)
        }))
        .unwrap_err();
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"the first pass"));
    }

    /// `elf` with the word at its entry point replaced by one that decodes to no instruction.
    fn faulting_at_entry(elf: &[u8]) -> Vec<u8> {
        let at = |o: usize, n: usize| {
            elf[o..o + n]
                .iter()
                .rev()
                .fold(0u64, |v, &b| v << 8 | u64::from(b))
        };
        let entry = at(0x18, 8);
        let (headers, size, count) = (
            at(0x20, 8) as usize,
            at(0x36, 2) as usize,
            at(0x38, 2) as usize,
        );
        let offset = (0..count)
            .map(|i| headers + i * size)
            .find_map(|h| {
                let (offset, vaddr, bytes) = (at(h + 8, 8), at(h + 16, 8), at(h + 32, 8));
                (at(h, 4) == 1 && (vaddr..vaddr + bytes).contains(&entry))
                    .then(|| (offset + entry - vaddr) as usize)
            })
            .expect("the entry point in a loaded segment");
        let mut faulting = elf.to_vec();
        faulting[offset..offset + 4].fill(0xff);
        faulting
    }

    /// A tracer that refuses the guest before or at its first instruction (no ELF to trace, an input longer than the
    /// program's largest, a cycle bound of 0, an entry instruction that does not decode) stops the trace without
    /// starting it: the first pass does not run (no setup of its run's memory), and the tracer's error is returned as
    /// promptly as when it runs alone.
    #[test]
    fn a_tracer_refusing_at_the_first_instruction_starts_no_first_pass() {
        let (record, table, fixture) = guest("fibonacci");
        let mut no_elf = record.clone();
        no_elf.elf = None;
        let long_input = Fixture {
            input: vec![0; record.config.max_input_size as usize + 1],
            ..fixture.clone()
        };
        let mut faulting = record.clone();
        faulting.elf = Some(super::super::params::ElfBytes::new(faulting_at_entry(
            record.elf.as_ref().unwrap().bytes(),
        )));
        for (record, fixture, max_steps) in [
            (&no_elf, &fixture, 1 << 24),
            (&record, &long_input, 1 << 24),
            (&record, &fixture, 0),
            (&faulting, &fixture, 1 << 24),
        ] {
            let alone = GuestTrace::generate(record, fixture, &table, max_steps).map(|_| ());
            assert!(alone.is_err(), "the tracer refuses the guest");
            let read = std::sync::atomic::AtomicBool::new(false);
            let beside = GuestTrace::empty();
            let refused = beside.record_beside(record, fixture, &table, max_steps, |_| {
                read.store(true, std::sync::atomic::Ordering::Relaxed)
            });
            assert_eq!(refused, alone);
            assert!(!read.into_inner(), "no first pass: {alone:?}");
            assert!(!beside.started(), "stopped before the run");
        }
    }

    /// The last chunk of a run at its cycle bound reserves only the instructions the run may still record: here 1 of
    /// the 8 the chunk holds, where an unbounded run reserves all 8.
    #[test]
    fn the_last_chunk_reserves_at_most_the_instructions_left() {
        let (fixed, effects) = steps();
        for (max_steps, next) in [(5, 1), (usize::MAX, 8)] {
            let trace = GuestTrace::in_chunks(4, 16);
            let mut recorder = Recorder::new(&trace, max_steps);
            assert_eq!(recorder.steps_to_reserve(), 4, "the first chunk");
            for i in 0..4 {
                let (pc, next, reads, write, _) = fixed[i % 3];
                recorder
                    .record(pc, next, reads, write, 0, &effects[i % 3])
                    .unwrap();
            }
            assert_eq!(recorder.steps_to_reserve(), next, "the next chunk");
        }
    }

    /// A full chunk is linked at once and the next is allocated at its first instruction: a run that ends on a full
    /// chunk reserves no next one, and one that goes on opens a chunk twice as large, its advice, register writes and
    /// stores reserved at twice the full chunk's.
    #[test]
    fn a_run_ending_on_a_full_chunk_allocates_no_next_one() {
        let (fixed, effects) = steps();
        let end = |steps| TraceEnd {
            tape: Vec::new(),
            from: 0,
            outputs: Vec::new(),
            panic: false,
            steps,
        };
        for n in [2, 3] {
            let trace = GuestTrace::in_chunks(2, 4);
            let mut recorder = Recorder::new(&trace, usize::MAX);
            let capacities = |chunk: &Chunk| {
                [
                    chunk.steps.capacity(),
                    chunk.advice.capacity(),
                    chunk.writes.capacity(),
                    chunk.stores.capacity(),
                ]
            };
            assert_eq!(
                capacities(&recorder.open),
                [0; 4],
                "nothing before the first instruction"
            );
            for (&(pc, next, reads, write, _), e) in fixed[..n].iter().zip(&effects) {
                recorder.record(pc, next, reads, write, 0, e).unwrap();
            }
            let open = capacities(&recorder.open);
            if n == 2 {
                assert_eq!(open, [0; 4], "nothing after the full chunk");
            } else {
                let full = trace.head.next.get().unwrap();
                assert!(open[0] >= 4, "twice as many instructions");
                assert!(
                    open[1] >= 2 * full.advice.len()
                        && open[2] >= 2 * full.writes.len()
                        && open[3] >= 2 * full.stores.len(),
                    "the full chunk's sides, twice"
                );
            }
            recorder.finish(end(n));
            drop(recorder);
            let first = trace.head.next.get().expect("the full chunk");
            assert_eq!(first.steps.len(), 2);
            assert_eq!(
                first.next.get().map(|c| c.steps.len()),
                (n == 3).then_some(1)
            );
            let mut reader = trace.reader();
            for &(pc, ..) in &fixed[..n] {
                reader.advance(pc).unwrap();
            }
            assert!(
                reader.advance(fixed[n % 3].0).is_err(),
                "past the last step"
            );
        }
    }
}
