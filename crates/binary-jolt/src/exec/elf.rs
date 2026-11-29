//! ELF loading for execute-only RV64IMAC runs (docs/rv64imac-plan.md M2, the ACT4 S2 harness).
//!
//! binary-jolt is a Harvard machine: the code image is the 2^16 bytes at address 0 (the halfword table's domain,
//! PC_BITS = 16) and RAM is 2^L 8-byte words from address 0. An ELF maps onto it as follows:
//! - the entry point must be 0 (every execution starts at pc 0);
//! - every executable byte must lie below 2^16; the code image is the loaded bytes below 2^16, as little-endian
//!   32-bit words (unloaded bytes read as zero, which is the illegal parcel);
//! - initial RAM holds every loaded byte, code included, so that data reads of instruction words (the ACT4
//!   failure handler reads the failing `beq` through its link register) see what a unified memory would. Stores
//!   never reach the code image, so self-modifying code is out of scope.
//!
//! The statement a proof of the ELF claims ([`Image::eei_init`], the proofs' view) is the EEI's: the code image,
//! as public memory the nonzero loaded words at or above 2^16 (the data; at most
//! [`super::PUBLIC_MEMORY_WORDS`]), zero input windows, sp = 8192 and a0 = 4096. Code bytes are not in RAM
//! there, so a run that reads them (the ACT4 failure path) differs; a passing self-checking run reads none.
//!
//! Only little-endian ELF64 RISC-V executables are accepted; the parser checks every offset it reads.

use super::{Cycle, ExecError, Init, Isa, Machine, Unsat, INPUT_BYTES};
use crate::rom::RomRow;
use std::collections::BTreeMap;

const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const EM_RISCV: u16 = 0xf3;
/// One past the last code byte (the 2^16-byte image).
pub const IMAGE_BYTES: u64 = 1 << 16;

/// A loadable segment: `memsz` bytes at `vaddr` (zero past `filesz`).
#[derive(Clone, Debug)]
pub struct Segment {
    pub vaddr: u64,
    pub data: Vec<u8>,
    pub exec: bool,
}

#[derive(Clone, Debug)]
pub struct Elf {
    pub entry: u64,
    pub segments: Vec<Segment>,
    pub symbols: BTreeMap<String, u64>,
}

/// The executor's view of an ELF: the code image and the initial RAM.
#[derive(Clone, Debug)]
pub struct Image {
    /// Code image words (little-endian), through the last loaded byte below 2^16.
    pub words: Vec<u32>,
    /// One past the highest executable byte.
    pub code_end: u64,
    /// Every loaded byte as 8-byte words (word index, value), ascending; zero words omitted.
    pub memory: Vec<(u64, u64)>,
}

fn field(b: &[u8], off: usize, len: usize) -> Result<u64, String> {
    let s = off.checked_add(len).and_then(|end| b.get(off..end)).ok_or_else(|| format!("ELF truncated at {off:#x}"))?;
    Ok(s.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64))
}

impl Elf {
    pub fn parse(b: &[u8]) -> Result<Elf, String> {
        if b.get(..4) != Some(b"\x7fELF".as_slice()) || b.get(4) != Some(&2) || b.get(5) != Some(&1) {
            return Err("not a little-endian ELF64 file".into());
        }
        if field(b, 18, 2)? as u16 != EM_RISCV {
            return Err("not a RISC-V ELF".into());
        }
        let entry = field(b, 24, 8)?;
        let (phoff, shoff) = (field(b, 32, 8)? as usize, field(b, 40, 8)? as usize);
        let (phentsize, phnum) = (field(b, 54, 2)? as usize, field(b, 56, 2)? as usize);
        let (shentsize, shnum) = (field(b, 58, 2)? as usize, field(b, 60, 2)? as usize);

        let mut segments = Vec::new();
        for i in 0..phnum {
            let h = phoff + i * phentsize;
            if field(b, h, 4)? as u32 != PT_LOAD {
                continue;
            }
            let flags = field(b, h + 4, 4)? as u32;
            let (offset, vaddr) = (field(b, h + 8, 8)? as usize, field(b, h + 16, 8)?);
            let (filesz, memsz) = (field(b, h + 32, 8)? as usize, field(b, h + 40, 8)? as usize);
            if filesz > memsz || memsz > 1 << 32 {
                return Err(format!("segment at {vaddr:#x}: filesz {filesz:#x} memsz {memsz:#x}"));
            }
            let mut data = offset.checked_add(filesz).and_then(|end| b.get(offset..end)).ok_or("segment outside the file")?.to_vec();
            data.resize(memsz, 0);
            segments.push(Segment { vaddr, data, exec: flags & PF_X != 0 });
        }

        let mut symbols = BTreeMap::new();
        for i in 0..shnum {
            let h = shoff + i * shentsize;
            if field(b, h + 4, 4)? as u32 != SHT_SYMTAB {
                continue;
            }
            let (off, size, link, entsize) =
                (field(b, h + 24, 8)? as usize, field(b, h + 32, 8)? as usize, field(b, h + 40, 4)? as usize, field(b, h + 56, 8)? as usize);
            let sh = shoff + link * shentsize;
            let (stroff, strsize) = (field(b, sh + 24, 8)? as usize, field(b, sh + 32, 8)? as usize);
            let strtab = stroff.checked_add(strsize).and_then(|end| b.get(stroff..end)).ok_or("string table outside the file")?;
            if entsize == 0 {
                return Err("symbol table with zero entry size".into());
            }
            for s in (off..off.saturating_add(size)).step_by(entsize) {
                let name = field(b, s, 4)? as usize;
                let value = field(b, s + 8, 8)?;
                let raw = strtab.get(name..).ok_or("symbol name outside the string table")?;
                let name = &raw[..raw.iter().position(|&c| c == 0).unwrap_or(raw.len())];
                if !name.is_empty() {
                    symbols.entry(String::from_utf8_lossy(name).into_owned()).or_insert(value);
                }
            }
        }
        Ok(Elf { entry, segments, symbols })
    }

    pub fn symbol(&self, name: &str) -> Option<u64> {
        self.symbols.get(name).copied()
    }

    /// The code image and initial RAM, or why the ELF does not fit binary-jolt's EEI.
    pub fn image(&self) -> Result<Image, String> {
        if self.entry != 0 {
            return Err(format!("entry point {:#x}: execution starts at pc 0", self.entry));
        }
        let mut code = vec![0u8; IMAGE_BYTES as usize];
        let mut code_end = 0;
        let mut loaded_end = 0;
        let mut bytes: BTreeMap<u64, [u8; 8]> = BTreeMap::new();
        for s in &self.segments {
            let end = s.vaddr.checked_add(s.data.len() as u64).ok_or("segment wraps the address space")?;
            if s.exec {
                code_end = code_end.max(end);
            }
            if s.exec && end > IMAGE_BYTES {
                return Err(format!("executable bytes up to {end:#x}: the code image is {IMAGE_BYTES:#x} bytes"));
            }
            for (k, &v) in s.data.iter().enumerate() {
                let a = s.vaddr + k as u64;
                if a < IMAGE_BYTES {
                    code[a as usize] = v;
                    loaded_end = loaded_end.max(a + 1);
                }
                bytes.entry(a >> 3).or_insert([0; 8])[(a & 7) as usize] = v;
            }
        }
        let words = code[..loaded_end.next_multiple_of(4) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let memory = bytes.into_iter().map(|(k, w)| (k, u64::from_le_bytes(w))).filter(|&(_, v)| v != 0).collect();
        Ok(Image { words, code_end, memory })
    }
}

/// How a [`run`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// The machine halted (EBREAK: cause 3, or a trap with its cause).
    Halted,
    /// The PC reached the requested stop address (before executing it).
    Stopped,
    /// `max_cycles` ran without either.
    CycleLimit,
    /// The cycle has no satisfying witness (a successor PC or RAM word outside the bounds).
    Unsatisfiable(Unsat),
}

/// The state after a [`run`].
pub struct Run {
    pub machine: Machine,
    /// Executed cycles (the halted cycle that ended the run not included).
    pub cycles: u64,
    pub end: End,
}

impl Image {
    /// The public memory of the image's EEI statement: the nonzero loaded words at or above 2^16 (byte address,
    /// value), ascending.
    pub fn public_memory(&self) -> Vec<(u64, u64)> {
        self.memory.iter().filter(|&&(k, _)| k << 3 >= IMAGE_BYTES).map(|&(k, v)| (k << 3, v)).collect()
    }

    /// The EEI initial state of the image's statement ([`Init::eei`]: zero input windows, sp = 8192, a0 = 4096,
    /// [`Image::public_memory`]); an error if the data has more words than the EEI allows.
    pub fn eei_init(&self) -> Result<Init, ExecError> {
        Init::eei(&[0; INPUT_BYTES], &[0; INPUT_BYTES], &self.public_memory())
    }
}

/// Run `image` on the RV64IMAC executor (A mode 1) from pc 0 with zero registers and every loaded byte in RAM until
/// it halts, reaches `stop`, or has run `max_cycles` cycles. `on_cycle` sees every executed cycle with the ROM row it
/// fetched.
pub fn run(
    image: &Image,
    log_ram_words: u32,
    stop: Option<u64>,
    max_cycles: u64,
    on_cycle: impl FnMut(&Cycle, &RomRow),
) -> Result<Run, ExecError> {
    let init = Init { registers: [0; 32], memory: image.memory.clone() };
    run_from(image, &init, log_ram_words, stop, max_cycles, on_cycle)
}

/// [`run`] from the initial state `init` (e.g. [`Image::eei_init`]).
pub fn run_from(
    image: &Image,
    init: &Init,
    log_ram_words: u32,
    stop: Option<u64>,
    max_cycles: u64,
    mut on_cycle: impl FnMut(&Cycle, &RomRow),
) -> Result<Run, ExecError> {
    let rom = Isa::Rv64imac.rom(&image.words).map_err(|e| ExecError::Init(format!("{e}")))?;
    let mut machine = Machine::new(init, log_ram_words)?;
    let rows = rom.rows();
    let mut cycles = 0;
    let end = loop {
        if machine.halt {
            break End::Halted;
        }
        if stop == Some(machine.pc as u64) {
            break End::Stopped;
        }
        if cycles == max_cycles {
            break End::CycleLimit;
        }
        match machine.step_rv64imac(rows) {
            Ok(c) => on_cycle(&c, &rows[c.fetch as usize]),
            Err(reason) => break End::Unsatisfiable(reason),
        }
        cycles += 1;
    };
    Ok(Run { machine, cycles, end })
}

impl Run {
    /// The `words` 8-byte RAM words from byte address `base` (8-aligned).
    pub fn ram_words(&self, base: u64, words: usize) -> Vec<u64> {
        let k = (base >> 3) as usize;
        (k..k + words).map(|i| self.machine.ram.get(i).copied().unwrap_or(0)).collect()
    }

    /// The ACT4 RAM console (the suite's `rvmodel_macros.h`) at `base`: a byte count, then a ring of
    /// 2^14 bytes; the last (up to) 2^14 bytes written.
    pub fn console(&self, base: u64) -> String {
        const RING: u64 = 1 << 14;
        let count = self.ram_words(base, 1)[0];
        let ring: Vec<u8> = self.ram_words(base + 8, (RING / 8) as usize).iter().flat_map(|w| w.to_le_bytes()).collect();
        let start = count.saturating_sub(RING);
        String::from_utf8_lossy(&(start..count).map(|i| ring[(i % RING) as usize]).collect::<Vec<u8>>()).into_owned()
    }
}

impl Elf {
    /// `len` loaded bytes at `addr` (zero past a segment's file bytes), if one segment holds them all.
    pub fn read(&self, addr: u64, len: usize) -> Option<&[u8]> {
        self.segments.iter().find_map(|s| {
            let off = addr.checked_sub(s.vaddr)? as usize;
            s.data.get(off..off.checked_add(len)?)
        })
    }

    /// The NUL-terminated string at `addr`.
    pub fn c_string(&self, addr: u64) -> Option<String> {
        let s = self.segments.iter().find_map(|s| s.data.get(addr.checked_sub(s.vaddr)? as usize..))?;
        Some(String::from_utf8_lossy(&s[..s.iter().position(|&c| c == 0)?]).into_owned())
    }
}
