//! Jolt's tracer at the execution pin as the reference machine of tests and drivers. One
//! [`Reference::step`] executes one guest instruction (all of its Jolt cycles). The tracer reports
//! guest faults by panicking; a step returns the panic message instead.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use jolt_common::jolt_device::MemoryConfig;
use jolt_inlines_fixtures as _;
use jolt_riscv::RamAccess;
use jolt_tracer::emulator::cpu::Cpu;
use jolt_tracer::emulator::Emulator;
use jolt_tracer::instruction::Cycle;
use jolt_tracer::AdviceTape;

use super::layout::{MemConfig, RAM_START};
use super::Fixture;

pub struct Reference {
    emu: Emulator,
    /// Guest instructions executed, the halting one included.
    pub steps: u64,
    /// Bytes read from the runtime advice tape: every read is one `VirtualAdviceLoad` cycle of `imm` bytes, including
    /// a load into x0, whose value is discarded.
    pub tape_read: usize,
    cycles: Vec<Cycle>,
}

/// A tracer panic: the instruction that raised it and the message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub pc: u64,
    pub message: String,
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (at {:#x})", self.message, self.pc)
    }
}

pub(crate) fn panic_message(e: Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "guest fault".to_owned())
}

/// Execute one upstream instruction and keep its fault attached to the guest PC.
pub(crate) fn tick(emu: &mut Emulator, cycles: &mut Vec<Cycle>) -> Result<(), Fault> {
    let pc = emu.get_cpu().read_pc();
    catch_unwind(AssertUnwindSafe(|| emu.tick(Some(cycles)))).map_err(|e| Fault { pc, message: panic_message(e) })
}

impl Reference {
    /// The tracer at the ELF's entry with the fixture in its device and on its advice tape.
    pub fn new(elf: &[u8], config: &MemConfig, fixture: &Fixture) -> Result<Reference, String> {
        let config = MemoryConfig::from(config);
        let emu = catch_unwind(AssertUnwindSafe(|| {
            jolt_tracer::create_emulator(
                elf,
                None,
                &fixture.input,
                &fixture.untrusted_advice,
                &fixture.trusted_advice,
                &config,
                fixture.advice_tape.clone().map(AdviceTape::from_bytes),
            )
        }))
        .map_err(panic_message)?;
        Ok(Reference { emu, steps: 0, tape_read: 0, cycles: Vec::new() })
    }

    /// The tracer's CPU, for tests that set or read its state directly.
    pub fn cpu(&mut self) -> &mut Cpu {
        self.emu.get_mut_cpu()
    }

    pub fn pc(&self) -> u64 {
        self.emu.get_cpu().read_pc()
    }

    /// x1..x39: the guest registers, the two reservations (x32, x33) and the CSRs (x34..x39).
    pub fn registers(&self) -> [u64; 39] {
        let x = &self.emu.get_cpu().x;
        std::array::from_fn(|i| x[i + 1] as u64)
    }

    /// True after the tracer executes a success or panic halt.
    pub fn halted(&self) -> bool {
        self.emu.get_cpu().halted().is_some()
    }

    /// One guest instruction. Returns the RAM doublewords at or above `RAM_START` it stored, with their final values.
    pub fn step(&mut self) -> Result<BTreeMap<u64, u64>, Fault> {
        self.cycles.clear();
        tick(&mut self.emu, &mut self.cycles)?;
        self.steps += 1;
        self.tape_read += self
            .cycles
            .iter()
            .map(|c| match c {
                Cycle::VirtualAdviceLoad(c) => c.instruction.operands.imm as usize,
                _ => 0,
            })
            .sum::<usize>();
        Ok(self
            .cycles
            .iter()
            .filter_map(|c| match c.ram_access() {
                RamAccess::Write(w) if w.address >= RAM_START => Some((w.address, w.post_value)),
                _ => None,
            })
            .collect())
    }

    /// The `VirtualAdvice` words of the last step, in order.
    pub fn advice(&self) -> Vec<u64> {
        self.cycles
            .iter()
            .filter_map(|c| match c {
                Cycle::VirtualAdvice(c) => Some(c.instruction.advice),
                _ => None,
            })
            .collect()
    }

    /// Runs to the halt or until `max_steps` instructions have run. Returns whether the tracer halted.
    pub fn run(&mut self, max_steps: u64) -> Result<bool, Fault> {
        while !self.halted() {
            if self.emu.get_cpu().has_stalled() || self.steps >= max_steps {
                return Ok(false);
            }
            self.step()?;
        }
        Ok(true)
    }

    pub fn outputs(&self) -> &[u8] {
        self.device().map_or(&[], |d| &d.outputs)
    }

    pub fn panicked(&self) -> bool {
        self.emu.get_cpu().halted() == Some(jolt_tracer::HaltKind::Panic)
    }

    /// The advice tape's bytes (the prefilled ones and every append).
    pub fn take_advice_tape(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.emu.get_mut_cpu().advice_tape).into_bytes()
    }

    fn device(&self) -> Option<&jolt_common::jolt_device::JoltDevice> {
        self.emu.get_cpu().mmu.jolt_device.as_ref()
    }
}

/// A minimal ELF64 RISC-V executable: one `.text` section at `RAM_START`, the entry there.
pub fn minimal_elf(text: &[u8]) -> Vec<u8> {
    let shstrtab = b"\0.text\0.shstrtab\0";
    let mut out = vec![0u8; 64];
    let mut place = |data: &[u8]| {
        let at = out.len().next_multiple_of(8);
        out.resize(at, 0);
        out.extend(data);
        at as u64
    };
    let (t, sh) = (place(text), place(shstrtab));
    let shoff = out.len().next_multiple_of(8) as u64;
    out.resize(shoff as usize, 0);
    // (name, type, flags, address, offset, size): null, .text (PROGBITS, ALLOC | EXECINSTR), .shstrtab (STRTAB).
    let headers: [(u32, u32, u64, u64, u64, u64); 3] =
        [(0, 0, 0, 0, 0, 0), (1, 1, 6, RAM_START, t, text.len() as u64), (7, 3, 0, 0, sh, shstrtab.len() as u64)];
    for (name, ty, flags, addr, offset, size) in headers {
        out.extend(name.to_le_bytes());
        out.extend(ty.to_le_bytes());
        for x in [flags, addr, offset, size] {
            out.extend(x.to_le_bytes());
        }
        out.extend([0u8; 8]); // link, info
        out.extend(8u64.to_le_bytes()); // alignment
        out.extend(0u64.to_le_bytes()); // entry size
    }
    let mut h = b"\x7fELF\x02\x01\x01".to_vec();
    h.resize(16, 0);
    h.extend(2u16.to_le_bytes()); // ET_EXEC
    h.extend(0xf3u16.to_le_bytes()); // EM_RISCV
    h.extend(1u32.to_le_bytes());
    h.extend(RAM_START.to_le_bytes());
    h.extend(0u64.to_le_bytes()); // no program headers
    h.extend(shoff.to_le_bytes());
    h.extend(0u32.to_le_bytes());
    for v in [64u16, 56, 0, 64, 3, 2] {
        h.extend(v.to_le_bytes());
    }
    out[..64].copy_from_slice(&h);
    out
}
