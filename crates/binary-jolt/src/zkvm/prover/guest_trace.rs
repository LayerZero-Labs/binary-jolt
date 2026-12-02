//! Jolt executes each guest instruction once. Save the architectural values used by single-row
//! instructions and the inline advice used by expanded instructions, in memory, for both witness
//! passes to read. Only one guest instruction's Jolt cycles reside in memory at a time; the saved
//! trace takes 56 bytes per guest instruction, plus its advice, register writes and stores.
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};

use jolt_common::jolt_device::MemoryConfig;
use jolt_inlines_fixtures as _;
use jolt_riscv::RamAccess;
use jolt_tracer::emulator::cpu::{AdviceTape, Cpu};
use jolt_tracer::instruction::Cycle;

use super::exec::{Unsat, CODE_BASE};
use super::params::ProgramRecord;
use super::table::{
    wvec::{kflag, RowJ},
    TableJ,
};
use super::templates::inlines::{glv, lookup, InlineTemplate, Lookup, Origin};
use crate::zkvm::jolt_eei::Fixture;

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

/// A recorded guest instruction: its fixed fields and the lengths of its variable ones, which are
/// stored in order in [`GuestTrace`]'s shared vectors.
#[derive(Clone, Copy)]
struct Recorded {
    pc: u64,
    next: u64,
    reads: [u64; 2],
    write: u64,
    /// Bytes the instruction appended to the advice tape.
    appended: u32,
    advice: u32,
    writes: u32,
    stores: u32,
}

/// The variable fields of the instruction being traced.
#[derive(Default)]
struct Effects {
    advice: Vec<u64>,
    writes: Vec<(usize, u64)>,
    stores: Vec<(usize, u64, u64)>,
}

pub(super) struct GuestTrace {
    steps: Vec<Recorded>,
    advice: Vec<u64>,
    writes: Vec<(usize, u64)>,
    stores: Vec<(usize, u64, u64)>,
    outputs: Vec<u8>,
    panic: bool,
    tape: Vec<u8>,
    initial_tape_len: usize,
}

impl GuestTrace {
    pub fn generate(
        record: &ProgramRecord,
        fixture: &Fixture,
        table: &TableJ,
        max_steps: usize,
    ) -> Result<Self, String> {
        // Jolt reports guest faults with panics. Keep the prover API's typed failure boundary.
        catch_unwind(AssertUnwindSafe(|| {
            Self::run(record, fixture, table, max_steps)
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
        record: &ProgramRecord,
        fixture: &Fixture,
        table: &TableJ,
        max_steps: usize,
    ) -> Result<Self, String> {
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
        let mut trace = Self::empty(fixture.advice_tape.as_ref().map_or(0, Vec::len));
        let mut rows = Vec::new();
        let mut effects = Effects::default();
        // Only a direct row's operands and writeback are read; the others keep the last ones.
        let (mut reads, mut write) = ([0u64; 2], 0u64);
        while !emu.get_cpu().has_stalled() {
            if trace.steps.len() == max_steps {
                return Err("guest trace exceeds the program's cycle bound".into());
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
            emu.tick(Some(&mut rows));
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
        trace.tape = std::mem::take(&mut emu.get_mut_cpu().advice_tape).into_bytes();
        let device = emu
            .get_cpu()
            .mmu
            .jolt_device
            .as_ref()
            .ok_or("guest device missing")?;
        trace.outputs = device.outputs.clone();
        trace.panic = device.panic;
        Ok(trace)
    }

    fn empty(initial_tape_len: usize) -> Self {
        Self {
            steps: Vec::new(),
            advice: Vec::new(),
            writes: Vec::new(),
            stores: Vec::new(),
            outputs: Vec::new(),
            panic: false,
            tape: Vec::new(),
            initial_tape_len,
        }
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
        self.steps.push(Recorded {
            pc,
            next,
            reads,
            write,
            appended: len(appended)?,
            advice: len(effects.advice.len())?,
            writes: len(effects.writes.len())?,
            stores: len(effects.stores.len())?,
        });
        self.advice.extend_from_slice(&effects.advice);
        self.writes.extend_from_slice(&effects.writes);
        self.stores.extend_from_slice(&effects.stores);
        Ok(())
    }

    pub fn reader(&self) -> TraceReader<'_> {
        TraceReader {
            trace: self,
            next: 0,
            advice_at: 0,
            writes_at: 0,
            stores_at: 0,
            tape: &self.tape[self.initial_tape_len..],
            appended: &[],
            step: GuestStep::default(),
        }
    }

    pub fn check_outcome(&self, facts: &super::honest::RunFacts) -> Result<(), String> {
        let same_output = facts
            .outputs
            .strip_prefix(self.outputs.as_slice())
            .is_some_and(|padding| padding.iter().all(|&b| b == 0));
        if !same_output || self.panic != facts.panic || self.steps.len() as u64 != facts.steps {
            return Err("Magnetar's adapted trace differs from Jolt's guest outcome".into());
        }
        Ok(())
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
    /// The next instruction, and where its advice, register writes and stores start.
    next: usize,
    advice_at: usize,
    writes_at: usize,
    stores_at: usize,
    tape: &'a [u8],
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
    /// Where the reader is: the next instruction, the starts of its advice, writes and stores, and the tape left.
    pub fn position(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.next,
            self.advice_at,
            self.writes_at,
            self.stores_at,
            self.tape.len(),
        )
    }

    pub fn advance(&mut self, pc: u64) -> Result<(), Unsat> {
        let invalid = || Unsat::GuestTrace { pc_f: pc };
        let trace = self.trace;
        let s = trace
            .steps
            .get(self.next)
            .filter(|s| s.pc == pc)
            .ok_or_else(invalid)?;
        (self.appended, self.tape) = self
            .tape
            .split_at_checked(s.appended as usize)
            .ok_or_else(invalid)?;
        self.step = GuestStep {
            next: s.next,
            reads: s.reads,
            write: s.write,
            advice: &trace.advice[take(&mut self.advice_at, s.advice)],
            writes: &trace.writes[take(&mut self.writes_at, s.writes)],
            stores: &trace.stores[take(&mut self.stores_at, s.stores)],
        };
        self.next += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::prover::{honest, keygen, ram::window::Window, templates, testkit};
    use crate::zkvm::prover::testkit::honest::IntervalRegions;

    #[test]
    fn each_pass_replays_every_step_with_its_own_fields() {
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
        // (pc, next, reads, write, bytes appended to the advice tape)
        let fixed = [
            (4, 12, [1, 2], 3, 0),
            (12, 8, [4, 5], 6, 2),
            (8, 8, [7, 8], 9, 1),
        ];
        let mut trace = GuestTrace::empty(1);
        trace.tape = vec![9, 1, 2, 3];
        for (&(pc, next, reads, write, appended), e) in fixed.iter().zip(&effects) {
            trace.record(pc, next, reads, write, appended, e).unwrap();
        }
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
        trace.tape.truncate(2);
        let mut reader = trace.reader();
        reader.advance(4).unwrap();
        assert!(reader.advance(12).is_err());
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
}
