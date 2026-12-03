//! Jolt's guest memory layout at the pin (common/src/jolt_device.rs `MemoryLayout::try_new`, a16z/jolt 708e6a05).
//!
//! Below `RAM_START` (0x8000_0000) the padded I/O region holds, low to high, the larger then the smaller advice
//! region (trusted first on a tie), the inputs, the outputs, and padding up to `RAM_START`. Its size rounds up
//! to a power of two words. From `RAM_START` the
//! program image (`program_size` bytes), a 128-byte stack canary, the stack and the heap follow.

pub use jolt_common::constants::{RAM_START_ADDRESS as RAM_START, STACK_CANARY_SIZE as STACK_CANARY};
use jolt_common::jolt_device::{MemoryConfig, MemoryLayout};

/// `program.json` `mem_conf` plus the program size (`MemoryConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemConfig {
    pub max_input_size: u64,
    pub max_trusted_advice_size: u64,
    pub max_untrusted_advice_size: u64,
    pub max_output_size: u64,
    pub stack_size: u64,
    pub heap_size: u64,
    pub program_size: u64,
}

impl MemConfig {
    /// The `mem_conf` object of a guest's `program.json` (`heap_size`, or its older name `memory_size` as the tracer's
    /// ELF driver accepts it, `stack_size`, `max_input_size`, `max_output_size`, `max_trusted_advice_size`,
    /// `max_untrusted_advice_size`) with `program_size`.
    pub fn from_program_json(json: &[u8], program_size: u64) -> Result<MemConfig, String> {
        let v: serde_json::Value = serde_json::from_slice(json).map_err(|e| format!("program.json: {e}"))?;
        let m = &v["mem_conf"];
        let g = |k: &str| m[k].as_u64().ok_or_else(|| format!("program.json: mem_conf.{k} missing"));
        Ok(MemConfig {
            max_input_size: g("max_input_size")?,
            max_trusted_advice_size: g("max_trusted_advice_size")?,
            max_untrusted_advice_size: g("max_untrusted_advice_size")?,
            max_output_size: g("max_output_size")?,
            stack_size: g("stack_size")?,
            heap_size: if m.get("heap_size").is_some() { g("heap_size")? } else { g("memory_size")? },
            program_size,
        })
    }
}

/// Every boundary of Jolt's `MemoryLayout` (byte addresses; `*_end` exclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub program_size: u64,
    pub trusted_advice_start: u64,
    pub trusted_advice_end: u64,
    pub untrusted_advice_start: u64,
    pub untrusted_advice_end: u64,
    pub input_start: u64,
    pub input_end: u64,
    pub output_start: u64,
    pub output_end: u64,
    pub max_ram_words: u64,
    pub io_end: u64,
    pub stack_size: u64,
    /// The program image's end: the canary starts here, the stack proper 128 bytes higher.
    pub stack_end: u64,
    pub heap_size: u64,
    pub heap_end: u64,
}

impl From<&MemConfig> for MemoryConfig {
    fn from(config: &MemConfig) -> Self {
        Self {
            max_input_size: config.max_input_size,
            max_output_size: config.max_output_size,
            max_trusted_advice_size: config.max_trusted_advice_size,
            max_untrusted_advice_size: config.max_untrusted_advice_size,
            stack_size: config.stack_size,
            heap_size: config.heap_size,
            program_size: Some(config.program_size),
        }
    }
}

impl Layout {
    /// Project Jolt's checked guest layout onto the boundaries consumed by the executor and proof.
    pub fn new(config: &MemConfig) -> Result<Self, String> {
        let layout = MemoryLayout::try_new(&config.into()).map_err(|err| err.to_string())?;
        Ok(Self {
            program_size: layout.program_size,
            trusted_advice_start: layout.trusted_advice_start,
            trusted_advice_end: layout.trusted_advice_end,
            untrusted_advice_start: layout.untrusted_advice_start,
            untrusted_advice_end: layout.untrusted_advice_end,
            input_start: layout.input_start,
            input_end: layout.input_end,
            output_start: layout.output_start,
            output_end: layout.output_end,
            max_ram_words: layout.max_ram_k().map_err(|err| err.to_string())? as u64,
            io_end: layout.io_end,
            stack_size: layout.stack_size,
            stack_end: layout.stack_end,
            heap_size: layout.heap_size,
            heap_end: layout.heap_end,
        })
    }

    /// The lowest mapped address (`get_lowest_address`): the start of the I/O region.
    pub fn io_start(&self) -> u64 {
        self.trusted_advice_start.min(self.untrusted_advice_start)
    }

    /// The first byte of the stack proper (the canary is `[stack_end, stack_end + 128)`).
    pub fn stack_start(&self) -> u64 {
        self.stack_end + STACK_CANARY
    }

    /// The first heap byte: the top of the stack (the stack grows down from it, the heap up).
    pub fn heap_start(&self) -> u64 {
        self.stack_start() + self.stack_size
    }

    /// Doublewords of the emulator's RAM from `RAM_START` (`get_total_memory_size().div_ceil(8)`, memory.rs): one
    /// more than the whole doublewords below the heap end when the heap end is not 8-aligned.
    pub fn ram_doublewords(&self) -> u64 {
        (self.heap_end - RAM_START).div_ceil(8)
    }
}

/// `JOLT_ADVICE_WRITE_CALL_ID` (jolt-platform/src/advice.rs).
pub const ADVICE_WRITE_CALL_ID: u32 = 0xADBABE;

/// An advice write may read any nonempty range in the admitted RAM domain.
pub fn advice_write_range(layout: &Layout, ptr: u64, len: u64) -> Option<std::ops::Range<u64>> {
    let end = ptr.checked_add(len)?;
    let start = layout.io_start();
    let limit = start.checked_add(layout.max_ram_words.checked_mul(8)?)?;
    (len != 0 && ptr >= start && end <= limit).then_some(ptr..end)
}
