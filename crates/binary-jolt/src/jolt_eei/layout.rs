//! Jolt's guest memory layout at the pin (common/src/jolt_device.rs `MemoryLayout::try_new`, a16z/jolt 44a878f0).
//!
//! Below `RAM_START` (0x8000_0000) the padded I/O region holds, low to high, the larger then the smaller advice
//! region (trusted first on a tie), the inputs, the outputs and one 8-byte word each for the panic and the
//! termination bit; its size rounds up to a power of two words and it ends at `RAM_START`. From `RAM_START` the
//! program image (`program_size` bytes), a 128-byte stack canary, the stack and the heap follow.

/// Jolt's `RAM_START_ADDRESS`.
pub const RAM_START: u64 = 0x8000_0000;
/// Jolt's `STACK_CANARY_SIZE`.
pub const STACK_CANARY: u64 = 128;

/// Why an access leaves Jolt's memory layout: the first check of the tracer's access path that panics
/// (tracer/src/emulator/mmu.rs `AddressFault` and `unsupported_peripheral`, memory.rs `out_of_bounds`,
/// common/src/jolt_device.rs `JoltDevice::load`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemError {
    /// A RAM doubleword past the emulator's memory, `div_ceil(heap_end - RAM_START, 8)` doublewords (`out_of_bounds`):
    /// a load at or above the heap end reads its doubleword before any layout check.
    OutOfBounds,
    /// A fetch byte at or above the heap end (`BeyondHeap`).
    BeyondHeap,
    /// A store at or above the heap end (`HeapOverflow`).
    HeapOverflow,
    /// A store whose doubleword address is in the stack canary `[stack_end, stack_end + 128)` (`StackCanary`).
    StackCanary,
    /// Below `RAM_START`, a byte above `io_end` (`IoOverflow`).
    IoOverflow,
    /// Below `RAM_START`, a byte the device does not map: a store outside the output, panic and termination words, or
    /// a load byte above `RAM_START - 8` outside them (`UnmappedDevice`, `JoltDevice::load`'s assertion).
    UnmappedDevice,
    /// An emulator peripheral the tracer does not model (dtb, CLINT, PLIC, UART, disk).
    Peripheral,
    /// An inline access that is not 8-byte aligned.
    Misaligned,
}

impl std::fmt::Display for MemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MemError::OutOfBounds => "past the emulator's RAM",
            MemError::BeyondHeap => "fetch at or above the heap end",
            MemError::HeapOverflow => "store at or above the heap end",
            MemError::StackCanary => "store into the stack canary",
            MemError::IoOverflow => "above io_end",
            MemError::UnmappedDevice => "unmapped device address",
            MemError::Peripheral => "unsupported peripheral",
            MemError::Misaligned => "not 8-byte aligned",
        })
    }
}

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
    pub panic: u64,
    pub termination: u64,
    pub io_end: u64,
    pub stack_size: u64,
    /// The program image's end: the canary starts here, the stack proper 128 bytes higher.
    pub stack_end: u64,
    pub heap_size: u64,
    pub heap_end: u64,
}

fn align8(v: u64, region: &str) -> Result<u64, String> {
    v.checked_add(7).map(|x| x & !7).ok_or_else(|| format!("{region} size overflows"))
}

impl Layout {
    /// `MemoryLayout::try_new`: sizes rounded up to 8 bytes, advice sizes zero or powers of two, the I/O region
    /// padded to a power of two words below `RAM_START` and above address 0.
    pub fn new(c: &MemConfig) -> Result<Layout, String> {
        let trusted = align8(c.max_trusted_advice_size, "trusted advice")?;
        let untrusted = align8(c.max_untrusted_advice_size, "untrusted advice")?;
        let input = align8(c.max_input_size, "input")?;
        let output = align8(c.max_output_size, "output")?;
        let stack_size = align8(c.stack_size, "stack")?;
        let heap_size = align8(c.heap_size, "heap")?;
        for (name, size) in [("trusted", trusted), ("untrusted", untrusted)] {
            if size != 0 && !size.is_power_of_two() {
                return Err(format!("{name} advice size must be a power of two (got {size})"));
            }
        }
        let io_bytes = [input, trusted, untrusted, output, 16]
            .iter()
            .try_fold(0u64, |a, &b| a.checked_add(b))
            .ok_or("I/O size overflows")?;
        let io_words = (io_bytes / 8).checked_next_power_of_two().ok_or("I/O size overflows")?;
        let io_start = io_words
            .checked_mul(8)
            .and_then(|b| RAM_START.checked_sub(b))
            .filter(|&s| s != 0)
            .ok_or("the padded I/O region reaches address 0")?;
        let (trusted_advice_start, untrusted_advice_start) =
            if trusted >= untrusted { (io_start, io_start + trusted) } else { (io_start + untrusted, io_start) };
        let (trusted_advice_end, untrusted_advice_end) = (trusted_advice_start + trusted, untrusted_advice_start + untrusted);
        let input_start = trusted_advice_end.max(untrusted_advice_end);
        let output_start = input_start + input;
        let panic = output_start + output;
        let stack_end = RAM_START.checked_add(c.program_size).ok_or("program size overflows")?;
        let heap_end = stack_end
            .checked_add(STACK_CANARY)
            .and_then(|s| s.checked_add(stack_size))
            .and_then(|s| s.checked_add(heap_size))
            .ok_or("heap end overflows")?;
        Ok(Layout {
            program_size: c.program_size,
            trusted_advice_start,
            trusted_advice_end,
            untrusted_advice_start,
            untrusted_advice_end,
            input_start,
            input_end: output_start,
            output_start,
            output_end: panic,
            panic,
            termination: panic + 8,
            io_end: panic + 16,
            stack_size,
            stack_end,
            heap_size,
            heap_end,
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

    /// Whether `JoltDevice::load` maps byte `a` below `RAM_START` (mmu.rs `device_readable`): the advice, input,
    /// output, panic and termination regions, and every address up to `RAM_START - 8`.
    pub fn device_readable(&self, a: u64) -> bool {
        (self.input_start..self.input_end).contains(&a)
            || (self.trusted_advice_start..self.trusted_advice_end).contains(&a)
            || (self.untrusted_advice_start..self.untrusted_advice_end).contains(&a)
            || (self.output_start..self.io_end).contains(&a)
            || a <= RAM_START - 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A large-advice layout (8 MiB trusted, 32 MiB untrusted) as the reference tracer printed it (jolt-ref).
    #[test]
    fn large_advice_layout_matches_the_pin() {
        let c = MemConfig {
            max_input_size: 112,
            max_trusted_advice_size: 8 << 20,
            max_untrusted_advice_size: 32 << 20,
            max_output_size: 0,
            stack_size: 0x40000,
            heap_size: 0x4000_0000,
            program_size: 2408496,
        };
        let l = Layout::new(&c).unwrap();
        assert_eq!((l.trusted_advice_start, l.trusted_advice_end), (0x7E00_0000, 0x7E80_0000));
        assert_eq!((l.untrusted_advice_start, l.untrusted_advice_end), (0x7C00_0000, 0x7E00_0000));
        assert_eq!((l.input_start, l.input_end, l.output_start, l.output_end), (0x7E80_0000, 0x7E80_0070, 0x7E80_0070, 0x7E80_0070));
        assert_eq!((l.panic, l.termination, l.io_end), (0x7E80_0070, 0x7E80_0078, 0x7E80_0080));
        assert_eq!((l.stack_end, l.heap_end), (0x8024_C030, 0xC028_C0B0));
        assert_eq!(l.io_start(), 0x7C00_0000);
    }
}
