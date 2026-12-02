//! Jolt executes each guest instruction once. Save the architectural values used by single-row
//! instructions and the inline advice used by expanded instructions. Both witness passes read
//! this private, temporary stream. Only one guest instruction's Jolt cycles reside in memory.
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Seek};
use std::panic::{catch_unwind, AssertUnwindSafe};

use bincode::Options;
use jolt_common::jolt_device::MemoryConfig;
use jolt_inlines_fixtures as _;
use jolt_riscv::RamAccess;
use jolt_tracer::emulator::cpu::{AdviceTape, Cpu};
use jolt_tracer::instruction::Cycle;
use serde::{Deserialize, Serialize};

use super::exec::{Unsat, CODE_BASE};
use super::params::ProgramRecord;
use super::table::{
    wvec::{kflag, RowJ},
    TableJ,
};
use super::templates::inlines::{glv, lookup, InlineTemplate, Lookup, Origin};
use crate::zkvm::jolt_eei::Fixture;

/// A guest instruction, before translation to the circuit's row sequence.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct GuestStep {
    pub pc: u64,
    pub next: u64,
    pub reads: [u64; 2],
    pub write: u64,
    pub advice: Vec<u64>,
    pub appended: usize,
    /// Register writes whose Jolt row survives lowering. A split row forwards its final result;
    /// Magnetar computes the newly introduced intermediate. Indexed by Magnetar template row.
    pub writes: Vec<(usize, u64)>,
    /// Ordinary RAM stores. Device writes must use the proof's panic/termination semantics.
    pub stores: Vec<(usize, u64, u64)>,
}

pub(super) struct GuestTrace {
    file: File,
    steps: usize,
    outputs: Vec<u8>,
    panic: bool,
    tape: Vec<u8>,
    initial_tape_len: usize,
}

const TRACE_BUFFER_BYTES: usize = 64 * 1024;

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
        let file = tempfile::tempfile().map_err(|e| format!("guest trace storage: {e}"))?;
        let mut dst = BufWriter::with_capacity(TRACE_BUFFER_BYTES, file);
        let mut steps = 0;
        let mut rows = Vec::new();
        let mut step = GuestStep::default();
        while !emu.get_cpu().has_stalled() {
            if steps == max_steps {
                return Err("guest trace exceeds the program's cycle bound".into());
            }
            let pc = emu.get_cpu().read_pc();
            step.pc = pc
                .checked_sub(CODE_BASE)
                .ok_or("guest PC below the code window")?;
            if step.pc >= 1 << table.w_pc() || step.pc & 1 != 0 {
                return Err(format!("guest PC outside the program table: {pc:#x}"));
            }
            let row = table.fetch(step.pc);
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
                step.reads = [row.ra1, row.ra2].map(|r| emu.get_cpu().read_register(r) as u64);
            }
            let tape_len = emu.get_cpu().advice_tape.len();
            rows.clear();
            emu.tick(Some(&mut rows));
            if rows.is_empty() {
                return Err(format!("Jolt produced no trace for instruction at {pc:#x}"));
            }
            step.next = emu
                .get_cpu()
                .read_pc()
                .checked_sub(CODE_BASE)
                .ok_or("guest successor below code window")?;
            if direct {
                step.write = emu.get_cpu().read_register(row.wd) as u64;
            }
            step.appended = emu.get_cpu().advice_tape.len() - tape_len;
            step.advice.clear();
            step.advice.extend(rows.iter().filter_map(|r| match r {
                Cycle::VirtualAdvice(c) => Some(c.instruction.advice),
                _ => None,
            }));
            step.writes.clear();
            step.stores.clear();
            if let Some(template) = inline {
                step.inline_effects(template, &rows)?;
            } else if row.pc4 & 1 != 0 || row.flags & kflag::STORE != 0 {
                step.architectural_effects(table, emu.get_cpu(), &rows);
            }
            bincode::DefaultOptions::new()
                .serialize_into(&mut dst, &step)
                .map_err(|e| format!("writing guest trace: {e}"))?;
            steps += 1;
        }
        let tape = std::mem::take(&mut emu.get_mut_cpu().advice_tape).into_bytes();
        let device = emu
            .get_cpu()
            .mmu
            .jolt_device
            .as_ref()
            .ok_or("guest device missing")?;
        let file = dst
            .into_inner()
            .map_err(|e| format!("flushing guest trace: {e}"))?;
        Ok(Self {
            file,
            steps,
            outputs: device.outputs.clone(),
            panic: device.panic,
            tape,
            initial_tape_len: fixture.advice_tape.as_ref().map_or(0, Vec::len),
        })
    }

    pub fn reader(&mut self) -> Result<TraceReader<'_>, String> {
        self.file
            .rewind()
            .map_err(|e| format!("rewinding guest trace: {e}"))?;
        Ok(TraceReader {
            input: BufReader::with_capacity(TRACE_BUFFER_BYTES, &self.file),
            remaining: self.steps,
            tape: &self.tape[self.initial_tape_len..],
            appended: &[],
            step: GuestStep::default(),
        })
    }

    pub fn check_outcome(&self, facts: &super::honest::RunFacts) -> Result<(), String> {
        let same_output = facts
            .outputs
            .strip_prefix(self.outputs.as_slice())
            .is_some_and(|padding| padding.iter().all(|&b| b == 0));
        if !same_output || self.panic != facts.panic || self.steps as u64 != facts.steps {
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

impl GuestStep {
    /// CSR, atomic and advice-load instructions have Magnetar-specific microcode. Inject
    /// the architectural result at its last destination write and the actual RAM store
    /// at the template's memory row. Intermediate cells belong to the circuit.
    fn architectural_effects(&mut self, table: &TableJ, cpu: &Cpu, rows: &[Cycle]) {
        let mut row = table.fetch(self.pc);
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

pub(super) struct TraceReader<'a> {
    input: BufReader<&'a File>,
    remaining: usize,
    tape: &'a [u8],
    pub appended: &'a [u8],
    pub step: GuestStep,
}

impl TraceReader<'_> {
    pub fn advance(&mut self, pc: u64) -> Result<(), Unsat> {
        if self.remaining == 0 {
            return Err(Unsat::GuestTrace { pc_f: pc });
        }
        // Decode straight from the available bytes. At a buffer boundary, retry the
        // spanning step on the reader, whose cursor still points to its beginning.
        let invalid = || Unsat::GuestTrace { pc_f: pc };
        let buf = self.input.fill_buf().map_err(|_| invalid())?;
        let mut tail = buf;
        let options = bincode::DefaultOptions::new();
        self.step = match options.deserialize_from(&mut tail) {
            Ok(step) => {
                let used = buf.len() - tail.len();
                self.input.consume(used);
                step
            }
            Err(e) if matches!(*e, bincode::ErrorKind::Io(ref e) if e.kind() == ErrorKind::UnexpectedEof) => {
                options.deserialize_from(&mut self.input).map_err(|_| invalid())?
            }
            Err(_) => return Err(invalid()),
        };
        if self.step.pc != pc {
            return Err(Unsat::GuestTrace { pc_f: pc });
        }
        (self.appended, self.tape) = self
            .tape
            .split_at_checked(self.step.appended)
            .ok_or(Unsat::GuestTrace { pc_f: pc })?;
        self.remaining -= 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::prover::{honest, keygen, ram::window::Window, templates, testkit};
    use crate::zkvm::prover::testkit::honest::IntervalRegions;

    #[test]
    fn replay_rewinds_after_reading_a_step_larger_than_the_buffer() {
        let steps = [
            GuestStep {
                pc: 4,
                advice: vec![42],
                ..Default::default()
            },
            GuestStep {
                pc: 12,
                advice: vec![u64::MAX; TRACE_BUFFER_BYTES / 8 + 1],
                appended: 2,
                ..Default::default()
            },
            GuestStep {
                pc: 8,
                appended: 1,
                ..Default::default()
            },
        ];
        let mut writer = BufWriter::new(tempfile::tempfile().unwrap());
        for step in &steps {
            bincode::DefaultOptions::new()
                .serialize_into(&mut writer, step)
                .unwrap();
        }
        let mut trace = GuestTrace {
            file: writer.into_inner().unwrap(),
            steps: steps.len(),
            outputs: Vec::new(),
            panic: false,
            tape: vec![9, 1, 2, 3],
            initial_tape_len: 1,
        };
        for _ in 0..2 {
            let mut reader = trace.reader().unwrap();
            for (step, appended) in steps.iter().zip([&[][..], &[1, 2], &[3]]) {
                reader.advance(step.pc).unwrap();
                assert_eq!(reader.step.advice, step.advice);
                assert_eq!(reader.appended, appended);
            }
            assert!(reader.advance(0).is_err());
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
            let mut trace = GuestTrace::generate(&record, &fixture, &table, 1 << 24).unwrap();
            let mut index = 0;
            let actual = honest::run_with_trace(
                &setup,
                &table,
                regions,
                &fixture,
                Some(&mut trace.reader().unwrap()),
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
