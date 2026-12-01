//! A Jolt guest ELF loaded as Jolt's emulator loads it (tracer/src/emulator/mod.rs `setup_program` and
//! crates/jolt-program/src/image/elf.rs `decode_elf`, a16z/jolt 44a878f0).
//!
//! Jolt builds two byte maps from the ELF, both in **section-header order** (where two sections overlap, the later
//! header's bytes win; J3 spec J5.3):
//! - the **admission image** of `decode_elf`: every section at or above `RAM_START` (NOBITS as no bytes), on which
//!   Jolt's linear decode sweep refuses ELFs ([`decode_sweep`]) and which defines the instruction starts of Jolt's
//!   bytecode ([`Image::is_sweep_start`]);
//! - the **runtime image** of the tracer's `setup_program`, which the run executes ([`Image::loaded`]): the bytes of
//!   every section of type PROGBITS, INIT_ARRAY, FINI_ARRAY or PREINIT_ARRAY at an address >= `RAM_START` with a
//!   nonzero file offset and size (`.text`, `.rodata`, `.data`, `.tdata`, ...); NOBITS sections (`.bss`, `.tbss`) and
//!   everything else read as zero. Jolt loads sections, not PT_LOAD segments; [`Image::segment_mismatches`] counts
//!   the bytes where the two views differ (0 for the external guest programs).
//!
//! The two differ only where a section outside the runtime whitelist (or one with a zero file offset) overlaps
//! another; the run then follows the tracer (the runtime image).
//! - `program_end`: the largest end of any section at an address >= `RAM_START`, NOBITS included; the program
//!   size `program_end - RAM_START` sizes the layout (as the tracer's ELF driver does).
//! - The code image: the executable loaded sections, `[text_start, text_end)`.
//! - Execution starts at `e_entry` with every register zero, in M-mode.
//!
//! Refused, as Jolt refuses them:
//! - an ELF whose executable sections do not decode (`decode_elf`'s linear sweep, which `tracer::decode` and
//!   Jolt's host run before anything executes: a nonzero parcel Jolt does not decode, a text range of odd length or
//!   ending inside an instruction; zero halfwords are padding);
//! - an ELF that defines a nonzero `tohost` symbol, which the tracer runs in riscv-tests mode (memory sized to the
//!   test capacity, not the layout; `setup_program`), a mode J2 does not implement.

use super::decode::{self, When};
use super::layout::RAM_START;
use std::collections::BTreeMap;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_NOBITS: u32 = 8;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_FINI_ARRAY: u32 = 15;
const SHT_PREINIT_ARRAY: u32 = 16;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const EM_RISCV: u64 = 0xf3;
/// The size of an ELF64 section header.
const SHDR_BYTES: usize = 64;
/// The sizes of an ELF64 program header and symbol.
const PHDR_BYTES: usize = 56;
const SYM_BYTES: u64 = 24;
const SHT_NULL: u32 = 0;
const SHT_STRTAB: u32 = 3;

/// Whether the table of `count` entries of `size` bytes at `offset` lies in the file.
fn table_in_file(b: &[u8], offset: usize, count: usize, size: usize) -> bool {
    count.checked_mul(size).and_then(|len| offset.checked_add(len)).is_some_and(|end| end <= b.len())
}

/// One ELF section header (the fields Jolt reads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub sh_type: u32,
    pub flags: u64,
    pub addr: u64,
    pub offset: u64,
    pub size: u64,
    pub link: u32,
}

/// The emulator's view of a guest ELF.
#[derive(Clone, Debug)]
pub struct Image {
    pub entry: u64,
    pub sections: Vec<Section>,
    /// The runtime image: initial RAM bytes as (address, bytes) runs, one per loaded section, in section-header
    /// order (apply them in this order: a later run's bytes win where two overlap, as the tracer's byte-wise
    /// `setup_program` copy).
    pub loaded: Vec<(u64, Vec<u8>)>,
    pub program_end: u64,
    pub text_start: u64,
    pub text_end: u64,
    /// The instruction starts of `decode_elf`'s linear sweep of the admission image: per merged text range
    /// `(start, end)`, one bit per halfword.
    sweep: Vec<(u64, u64, Vec<u64>)>,
}

/// `decode_elf`'s sweep at the pin (crates/jolt-program/src/image/elf.rs): the executable sections (PROGBITS with
/// ALLOC and EXECINSTR) at or above `RAM_START`, merged where they touch or overlap, read from the admission image
/// (the bytes of every section there in header order, a later section's bytes winning; NOBITS and unwritten bytes
/// are 0) and decoded linearly from each range's start. A zero halfword is padding; any other parcel must decode
/// ([`When::Load`]), and a range must not end inside an instruction. Returns, per merged range, the instruction
/// starts: the PCs of the nonzero parcels the sweep decodes (a zero padding halfword is no instruction).
fn decode_sweep(b: &[u8], sections: &[Section]) -> Result<Vec<(u64, u64, Vec<u64>)>, String> {
    let mut data = Vec::new();
    let mut ranges = Vec::new();
    for s in sections.iter().filter(|s| s.addr >= RAM_START) {
        let end = s.addr.checked_add(s.size).ok_or("section extent overflows address space")?;
        let bytes: &[u8] = if s.sh_type == SHT_NOBITS {
            &[]
        } else {
            let at = usize::try_from(s.offset).ok();
            let len = usize::try_from(s.size).ok();
            at.zip(len)
                .and_then(|(at, len)| b.get(at..at.checked_add(len)?))
                .ok_or_else(|| format!("section {} data is not readable", s.name))?
        };
        if s.sh_type == SHT_PROGBITS && s.flags & SHF_ALLOC != 0 && s.flags & SHF_EXECINSTR != 0 {
            ranges.push((s.addr, end));
        }
        data.push((s.addr, bytes));
    }
    ranges.sort_unstable_by_key(|r| r.0);
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    let mut sweep = Vec::new();
    for (start, end) in merged {
        let mut text = vec![0u8; usize::try_from(end - start).map_err(|_| "text range too large")?];
        let mut starts = vec![0u64; text.len().div_ceil(128)];
        for &(addr, bytes) in &data {
            let (lo, hi) = (addr.max(start), (addr + bytes.len() as u64).min(end));
            if lo < hi {
                text[(lo - start) as usize..(hi - start) as usize].copy_from_slice(&bytes[(lo - addr) as usize..(hi - addr) as usize]);
            }
        }
        let mut at = 0;
        while at < text.len() {
            let address = start + at as u64;
            let Some(h) = text.get(at..at + 2) else {
                return Err(format!("Jolt refuses the ELF: truncated instruction halfword at {address:#x}"));
            };
            let p = u16::from_le_bytes([h[0], h[1]]);
            let next = match text.get(at + 2..at + 4) {
                Some(n) => u16::from_le_bytes([n[0], n[1]]),
                None if p & 3 == 3 => return Err(format!("Jolt refuses the ELF: truncated RV64 instruction word at {address:#x}")),
                None => 0,
            };
            if p != 0 {
                decode::instruction(p, next, When::Load)
                    .map_err(|why| format!("Jolt refuses the ELF: the parcel {p:#06x} at {address:#x} does not decode ({why})"))?;
                starts[at / 128] |= 1 << ((at / 2) % 64);
            }
            at += if p & 3 == 3 { 4 } else { 2 };
        }
        sweep.push((start, end, starts));
    }
    Ok(sweep)
}

/// The value of the `tohost` symbol as the tracer reads it (`ElfAnalyzer::read_symbol_map`): every SHT_SYMTAB
/// section with its string table at `sh_link`, 24-byte entries of type NOTYPE or with type bit 1 set, the last
/// `tohost` winning; 0 if there is none.
fn tohost(b: &[u8], sections: &[Section]) -> Result<u64, String> {
    let mut value = 0;
    for symtab in sections.iter().filter(|s| s.sh_type == SHT_SYMTAB) {
        let Some(strtab) = sections.get(symtab.link as usize) else { continue };
        for e in 0..symtab.size / 24 {
            let at = usize::try_from(symtab.offset + 24 * e).map_err(|_| "symbol table outside the file")?;
            let (name, info) = (field(b, at, 4)?, field(b, at + 4, 1)?);
            if info & 2 != 2 && info & 0xf != 0 {
                continue;
            }
            let (lo, hi) = (strtab.offset.saturating_add(name), strtab.offset.saturating_add(strtab.size));
            let symbol: Vec<u8> = (lo..hi).map_while(|a| b.get(a as usize).copied().filter(|&c| c != 0)).collect();
            if symbol == b"tohost" {
                value = field(b, at + 8, 8)?;
            }
        }
    }
    Ok(value)
}

fn field(b: &[u8], off: usize, len: usize) -> Result<u64, String> {
    let s = off.checked_add(len).and_then(|end| b.get(off..end)).ok_or_else(|| format!("ELF truncated at {off:#x}"))?;
    Ok(s.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64))
}

impl Image {
    /// Parses a little-endian ELF64 RISC-V file; every offset is checked.
    pub fn parse(b: &[u8]) -> Result<Image, String> {
        if b.get(..4) != Some(b"\x7fELF".as_slice()) || b.get(4) != Some(&2) || b.get(5) != Some(&1) {
            return Err("not a little-endian ELF64 file (Jolt traces RV64 only)".into());
        }
        // What Jolt's ELF reader (`object::File::parse`, in `decode_elf`) refuses is refused here too, so that no key is
        // derived for a file Jolt has no reading of: the identification version, the program header table's extent and
        // entry size, the section table's extent, the section-name table index (below), the null section header 0 and
        // the symbol tables' shape (after the sections are read).
        if b.get(6) != Some(&1) {
            return Err("ELF identification version is not 1".into());
        }
        if field(b, 18, 2)? != EM_RISCV {
            return Err("not a RISC-V ELF".into());
        }
        let entry = field(b, 24, 8)?;
        let shoff = field(b, 40, 8)? as usize;
        let (shentsize, shnum, shstrndx) = (field(b, 58, 2)? as usize, field(b, 60, 2)? as usize, field(b, 62, 2)? as usize);
        // The tracer walks the section headers 64 bytes apart whatever e_shentsize says (`read_section_headers`), and
        // Jolt's ELF decoder refuses another entry size: with another stride this parser would read other sections than
        // the tracer runs.
        if shnum > 0 && shentsize != SHDR_BYTES {
            return Err(format!("section header entries of {shentsize} bytes: ELF64's are {SHDR_BYTES}"));
        }
        let (phoff, phentsize, phnum) = (field(b, 32, 8)? as usize, field(b, 54, 2)? as usize, field(b, 56, 2)? as usize);
        if phnum > 0 && (phentsize != PHDR_BYTES || !table_in_file(b, phoff, phnum, PHDR_BYTES)) {
            return Err("the program header table is malformed or outside the file".into());
        }
        if shnum > 0 && !table_in_file(b, shoff, shnum, SHDR_BYTES) {
            return Err("the section header table is outside the file".into());
        }
        if shnum > 0 && (shstrndx == 0 || shstrndx >= shnum) {
            return Err(format!("section-name table index {shstrndx} of {shnum} sections"));
        }
        // (sh_name, the section) of header i.
        let header = |i: usize| -> Result<(u64, Section), String> {
            let h = shoff + i * shentsize;
            let s = Section {
                name: String::new(),
                sh_type: field(b, h + 4, 4)? as u32,
                flags: field(b, h + 8, 8)?,
                addr: field(b, h + 16, 8)?,
                offset: field(b, h + 24, 8)?,
                size: field(b, h + 32, 8)?,
                link: field(b, h + 40, 4)? as u32,
            };
            Ok((field(b, h, 4)?, s))
        };
        let strtab = if shstrndx < shnum {
            let (_, s) = header(shstrndx)?;
            b.get(s.offset as usize..s.offset.saturating_add(s.size) as usize).unwrap_or(&[]).to_vec()
        } else {
            Vec::new()
        };
        let mut sections = Vec::new();
        for i in 0..shnum {
            let (name, mut s) = header(i)?;
            let raw = strtab.get(name as usize..).unwrap_or(&[]);
            s.name = String::from_utf8_lossy(&raw[..raw.iter().position(|&c| c == 0).unwrap_or(raw.len())]).into_owned();
            sections.push(s);
        }
        if sections.first().is_some_and(|s| s.sh_type != SHT_NULL) {
            return Err("section header 0 is not the null section (Jolt's reader skips it, its tracer loads it)".into());
        }
        // Jolt's decoder takes as code exactly the PROGBITS sections with ALLOC and EXECINSTR (the `object` reader's
        // SectionKind::Text) and reads them from the file: an executable section of another kind, or one with no file
        // offset, would give this image another text range than Jolt decodes.
        for s in sections.iter().filter(|s| s.flags & SHF_EXECINSTR != 0 && s.addr >= RAM_START && s.size > 0) {
            if s.sh_type != SHT_PROGBITS || s.flags & SHF_ALLOC == 0 || s.offset == 0 {
                return Err(format!("executable section {} is not a loaded PROGBITS section (Jolt decodes only those)", s.name));
            }
        }
        for s in sections.iter().filter(|s| s.sh_type == SHT_SYMTAB) {
            let strtab = sections.get(s.link as usize).map(|t| t.sh_type);
            if s.size % SYM_BYTES != 0 || strtab != Some(SHT_STRTAB) {
                return Err(format!("symbol table {}: {} bytes, string table type {strtab:?}", s.name, s.size));
            }
        }
        let sweep = decode_sweep(b, &sections)?;
        if tohost(b, &sections)? != 0 {
            return Err("the ELF defines `tohost`: Jolt's tracer runs it in riscv-tests mode (memory sized to its test capacity, \
                        not the layout), which J2 does not implement"
                .into());
        }

        let loads = |s: &Section| {
            matches!(s.sh_type, SHT_PROGBITS | SHT_INIT_ARRAY | SHT_FINI_ARRAY | SHT_PREINIT_ARRAY)
                && s.addr >= RAM_START
                && s.offset > 0
                && s.size > 0
        };
        let mut loaded = Vec::new();
        let (mut text_start, mut text_end) = (u64::MAX, 0);
        for s in sections.iter().filter(|s| loads(s)) {
            let end = s.offset.checked_add(s.size).ok_or("section extent overflows")?;
            let data = b.get(s.offset as usize..end as usize).ok_or_else(|| format!("section {} outside the file", s.name))?;
            loaded.push((s.addr, data.to_vec()));
            if s.flags & SHF_EXECINSTR != 0 {
                text_start = text_start.min(s.addr);
                text_end = text_end.max(s.addr + s.size);
            }
        }
        if text_start >= text_end {
            return Err("no executable section at or above RAM_START".into());
        }
        let mut program_end = RAM_START;
        for s in sections.iter().filter(|s| s.addr >= RAM_START) {
            program_end = program_end.max(s.addr.checked_add(s.size).ok_or("section extent overflows")?);
        }
        Ok(Image { entry, sections, loaded, program_end, text_start, text_end, sweep })
    }

    /// Whether `pc` is an instruction start of `decode_elf`'s linear sweep of the admission image (a decoded
    /// instruction of Jolt's bytecode). A jump into the middle of a 32-bit instruction lands on a PC that is not
    /// (J3 spec J5.6 N9).
    pub fn is_sweep_start(&self, pc: u64) -> bool {
        self.sweep.iter().any(|(start, end, bits)| {
            (*start..*end).contains(&pc) && (pc - start).is_multiple_of(2) && {
                let h = ((pc - start) / 2) as usize;
                bits[h / 64] >> (h % 64) & 1 == 1
            }
        })
    }

    /// The admission image as a sparse map: every section at or above `RAM_START` in header order, a later
    /// section's bytes winning (NOBITS sections have no bytes). `elf` is the file `self` was parsed from.
    pub fn admission_byte_map(&self, elf: &[u8]) -> BTreeMap<u64, u8> {
        let mut m = BTreeMap::new();
        for s in self.sections.iter().filter(|s| s.addr >= RAM_START && s.sh_type != SHT_NOBITS) {
            let Some(data) = elf.get(s.offset as usize..s.offset.saturating_add(s.size) as usize) else { continue };
            for (i, &x) in data.iter().enumerate() {
                m.insert(s.addr + i as u64, x);
            }
        }
        m
    }

    /// `program_end - RAM_START`, the `program_size` of the memory configuration.
    pub fn program_size(&self) -> u64 {
        self.program_end - RAM_START
    }

    /// The runtime image as a sparse map (a later section overwrites an earlier one, as the byte-wise setup does).
    pub fn byte_map(&self) -> BTreeMap<u64, u8> {
        let mut m = BTreeMap::new();
        for (a, d) in &self.loaded {
            for (i, &x) in d.iter().enumerate() {
                m.insert(a + i as u64, x);
            }
        }
        m
    }

    /// The code image as little-endian 32-bit words from `RAM_START` (the input of [`crate::rom::Rom::jolt`]):
    /// loaded bytes of `[RAM_START, text_end)`, zero elsewhere.
    pub fn code_words(&self) -> Vec<u32> {
        let len = (self.text_end - RAM_START).div_ceil(4) as usize;
        let mut bytes = vec![0u8; 4 * len];
        for (a, d) in &self.loaded {
            for (i, &x) in d.iter().enumerate() {
                let at = a + i as u64;
                if (RAM_START..self.text_end).contains(&at) {
                    bytes[(at - RAM_START) as usize] = x;
                }
            }
        }
        bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// Bytes at or above `RAM_START` where loading the PT_LOAD segments (file bytes, zero to `p_memsz`) would give
    /// another initial memory than Jolt's section loading.
    pub fn segment_mismatches(&self, elf: &[u8]) -> Result<u64, String> {
        let segs = crate::exec::elf::Elf::parse(elf)?;
        let sections = self.byte_map();
        let mut seg = BTreeMap::new();
        for s in segs.segments.iter().filter(|s| s.vaddr >= RAM_START) {
            for (i, &x) in s.data.iter().enumerate() {
                seg.insert(s.vaddr + i as u64, x);
            }
        }
        let keys: std::collections::BTreeSet<u64> = sections.keys().chain(seg.keys()).copied().collect();
        Ok(keys.into_iter().filter(|a| sections.get(a).copied().unwrap_or(0) != seg.get(a).copied().unwrap_or(0)).count() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOFF: usize = 96;

    /// A RISC-V ELF64 with one executable section of two NOPs at `RAM_START`, its section headers `stride` bytes
    /// apart: the null header, a 64-byte zero decoy where a 64-byte stride puts header 1, then (at `stride`) the
    /// `.text` header.
    fn elf(stride: u16) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        b[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        b[16..18].copy_from_slice(&2u16.to_le_bytes());
        b[18..20].copy_from_slice(&0xf3u16.to_le_bytes());
        b[24..32].copy_from_slice(&RAM_START.to_le_bytes());
        b[40..48].copy_from_slice(&(SHOFF as u64).to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[58..60].copy_from_slice(&stride.to_le_bytes());
        b[60..62].copy_from_slice(&3u16.to_le_bytes());
        b[62..64].copy_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&[0x13, 0, 0, 0, 0x13, 0, 0, 0]);
        let names = b"\0.text\0.shstrtab\0";
        let names_at = b.len();
        b.extend_from_slice(names);
        b.resize(SHOFF + usize::from(stride), 0);
        let mut text = vec![0u8; 64];
        text[..4].copy_from_slice(&1u32.to_le_bytes());
        text[4..8].copy_from_slice(&SHT_PROGBITS.to_le_bytes());
        text[8..16].copy_from_slice(&(SHF_ALLOC | SHF_EXECINSTR).to_le_bytes());
        text[16..24].copy_from_slice(&RAM_START.to_le_bytes());
        text[24..32].copy_from_slice(&64u64.to_le_bytes());
        text[32..40].copy_from_slice(&8u64.to_le_bytes());
        b.extend_from_slice(&text);
        b.resize(SHOFF + 2 * usize::from(stride), 0);
        let mut strtab = [0u8; SHDR_BYTES];
        strtab[..4].copy_from_slice(&7u32.to_le_bytes());
        strtab[4..8].copy_from_slice(&SHT_STRTAB.to_le_bytes());
        strtab[24..32].copy_from_slice(&(names_at as u64).to_le_bytes());
        strtab[32..40].copy_from_slice(&(names.len() as u64).to_le_bytes());
        b.extend_from_slice(&strtab);
        b
    }

    /// Each header field Jolt's ELF reader refuses, set on the valid 64-byte-stride image: refused here too (each was
    /// accepted before, and a program key derived for a file Jolt has no reading of).
    #[test]
    fn what_jolts_reader_refuses_is_refused() {
        let good = elf(64);
        assert!(Image::parse(&good).is_ok());
        let set = |at: usize, bytes: &[u8]| {
            let mut b = good.clone();
            b[at..at + bytes.len()].copy_from_slice(bytes);
            b
        };
        let text = SHOFF + SHDR_BYTES;
        for (what, bad) in [
            ("identification version 0", set(6, &[0])),
            ("a program header table past the end", set(32, &(1u64 << 20).to_le_bytes()).iter().copied().collect::<Vec<u8>>()),
            ("missing section-name table", set(62, &0u16.to_le_bytes())),
            ("section-name index past the table", set(62, &3u16.to_le_bytes())),
            ("a section table past the end", set(40, &(good.len() as u64 - 64).to_le_bytes())),
            ("header 0 a text section", set(SHOFF, &good[text..text + SHDR_BYTES])),
            ("an executable INIT_ARRAY section", set(text + 4, &SHT_INIT_ARRAY.to_le_bytes())),
            ("an executable section without file bytes", set(text + 24, &0u64.to_le_bytes())),
        ] {
            let bad = if what.starts_with("a program header") {
                let mut b = bad;
                b[56..58].copy_from_slice(&1u16.to_le_bytes());
                b[54..56].copy_from_slice(&56u16.to_le_bytes());
                b
            } else {
                bad
            };
            assert!(Image::parse(&bad).is_err(), "{what}");
        }
        // A symbol table whose size is not whole 24-byte entries, or whose link is not a string table.
        let mut b = good.clone();
        b[60..62].copy_from_slice(&4u16.to_le_bytes());
        let mut symtab = vec![0u8; 64];
        symtab[4..8].copy_from_slice(&SHT_SYMTAB.to_le_bytes());
        symtab[24..32].copy_from_slice(&64u64.to_le_bytes());
        symtab[32..40].copy_from_slice(&24u64.to_le_bytes());
        symtab[40..44].copy_from_slice(&2u32.to_le_bytes());
        let sym = b.len();
        b.extend_from_slice(&symtab);
        assert!(Image::parse(&b).is_ok(), "a well-formed symbol table");
        let mut short = b.clone();
        short[sym + 32..sym + 40].copy_from_slice(&25u64.to_le_bytes());
        assert!(Image::parse(&short).is_err(), "a symbol table of 25 bytes");
        let mut unlinked = b.clone();
        unlinked[sym + 40..sym + 44].copy_from_slice(&1u32.to_le_bytes());
        assert!(Image::parse(&unlinked).is_err(), "a symbol table linked to the text section");
    }

    /// The section table is read at the tracer's 64-byte stride only: another e_shentsize is refused, where it used to
    /// select other headers (here, the `.text` the tracer never sees) than the tracer runs.
    #[test]
    fn section_headers_have_the_tracers_stride() {
        let image = Image::parse(&elf(64)).expect("a 64-byte stride");
        assert_eq!((image.text_start, image.text_end), (RAM_START, RAM_START + 8));
        assert!(Image::parse(&elf(128)).is_err(), "a 128-byte stride");
    }
}
