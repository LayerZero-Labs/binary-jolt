//! Guest bytecode and initial RAM come from the pinned Jolt verifier's ELF decoder.
//! The tracer-specific header checks below also exclude unsupported executable formats and riscv-tests mode.

use super::layout::RAM_START;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
#[cfg(test)]
const SHT_INIT_ARRAY: u32 = 14;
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

/// The verifier's program image.
#[derive(Clone, Debug)]
pub struct Image {
    pub entry: u64,
    pub sections: Vec<Section>,
    /// Contiguous runs of upstream memory_init bytes, in decoder order (later writes win).
    pub loaded: Vec<(u64, Vec<u8>)>,
    pub program_end: u64,
    pub text_start: u64,
    pub text_end: u64,
    /// Addresses of the upstream decoder's source instructions, in ascending order.
    sweep: Vec<u64>,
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
        if shnum > 0 && shstrndx >= shnum {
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
        let decoded = jolt_program::image::decode_elf(b, jolt_tracer::emulator::GUEST_PROFILE)
            .map_err(|error| format!("Jolt refuses the ELF: {error}"))?;
        let mut sweep = Vec::with_capacity(decoded.instructions.len());
        let mut text_end = 0;
        for instruction in decoded.instructions {
            let row = instruction.row();
            let address = row.address as u64;
            sweep.push(address);
            text_end = address.checked_add(if row.is_compressed { 2 } else { 4 })
                .ok_or("source instruction end overflows")?;
        }
        let text_start = *sweep.first().ok_or("no executable instruction at or above RAM_START")?;
        if tohost(b, &sections)? != 0 {
            return Err("the ELF defines `tohost`: Jolt's tracer runs it in riscv-tests mode (memory sized to its test capacity, \
                        not the layout), which Magnetar does not implement"
                .into());
        }

        let mut loaded: Vec<(u64, Vec<u8>)> = Vec::new();
        for (address, byte) in decoded.memory_init {
            if let Some((start, bytes)) = loaded.last_mut() {
                if start.checked_add(bytes.len() as u64) == Some(address) {
                    bytes.push(byte);
                    continue;
                }
            }
            loaded.push((address, vec![byte]));
        }
        Ok(Image { entry, sections, loaded, program_end: decoded.program_end, text_start, text_end, sweep })
    }

    pub(crate) fn starts(&self) -> &[u64] {
        &self.sweep
    }

    /// Whether `pc` is an instruction start of `decode_elf`'s linear sweep of the admission image (a decoded
    /// instruction of Jolt's bytecode). A jump into the middle of a 32-bit instruction lands on a PC that is not
    /// (J3 spec J5.6 N9).
    pub fn is_sweep_start(&self, pc: u64) -> bool {
        self.sweep.binary_search(&pc).is_ok()
    }

    /// `program_end - RAM_START`, the `program_size` of the memory configuration.
    pub fn program_size(&self) -> u64 {
        self.program_end - RAM_START
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A RISC-V ELF64 with one executable section of two NOPs at `RAM_START`, its section headers `stride` bytes
    /// apart: the null header, a 64-byte zero decoy where a 64-byte stride puts header 1, then (at `stride`) the
    /// `.text` header.
    fn elf(stride: u16) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        b[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        b[16..18].copy_from_slice(&2u16.to_le_bytes());
        b[18..20].copy_from_slice(&0xf3u16.to_le_bytes());
        b[20..24].copy_from_slice(&1u32.to_le_bytes());
        b[24..32].copy_from_slice(&RAM_START.to_le_bytes());
        b[40..48].copy_from_slice(&72u64.to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[58..60].copy_from_slice(&stride.to_le_bytes());
        b[60..62].copy_from_slice(&3u16.to_le_bytes());
        b[62..64].copy_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&[0x13, 0, 0, 0, 0x13, 0, 0, 0]);
        b.resize(72 + usize::from(stride), 0);
        let mut text = vec![0u8; 64];
        text[..4].copy_from_slice(&1u32.to_le_bytes());
        text[4..8].copy_from_slice(&SHT_PROGBITS.to_le_bytes());
        text[8..16].copy_from_slice(&(SHF_ALLOC | SHF_EXECINSTR).to_le_bytes());
        text[16..24].copy_from_slice(&RAM_START.to_le_bytes());
        text[24..32].copy_from_slice(&64u64.to_le_bytes());
        text[32..40].copy_from_slice(&8u64.to_le_bytes());
        b.extend_from_slice(&text);
        b.resize(72 + 2 * usize::from(stride), 0);
        let names = b"\0.text\0.shstrtab\0";
        let offset = 72 + 3 * usize::from(stride);
        let mut strings = [0u8; 64];
        strings[..4].copy_from_slice(&7u32.to_le_bytes());
        strings[4..8].copy_from_slice(&SHT_STRTAB.to_le_bytes());
        strings[24..32].copy_from_slice(&(offset as u64).to_le_bytes());
        strings[32..40].copy_from_slice(&(names.len() as u64).to_le_bytes());
        b.extend_from_slice(&strings);
        b.resize(offset, 0);
        b.extend_from_slice(names);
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
        let text = good[136..200].to_vec();
        for (what, bad) in [
            ("identification version 0", set(6, &[0])),
            ("a program header table past the end", set(32, &(1u64 << 20).to_le_bytes()).to_vec()),
            ("section-name index past the table", set(62, &3u16.to_le_bytes())),
            ("a section table past the end", set(40, &(good.len() as u64 - 64).to_le_bytes())),
            ("header 0 a text section", set(72, &text)),
            ("an executable INIT_ARRAY section", set(140, &SHT_INIT_ARRAY.to_le_bytes())),
            ("an executable section without file bytes", set(160, &0u64.to_le_bytes())),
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
        // Insert header 3 before the section names and append a null symbol.
        let header = 72 + 3 * SHDR_BYTES;
        b.splice(header..header, [0u8; SHDR_BYTES]);
        b[224..232].copy_from_slice(&((header + SHDR_BYTES) as u64).to_le_bytes());
        let data = b.len() as u64;
        b.extend_from_slice(&[0; 24]);
        b[header + 4..header + 8].copy_from_slice(&SHT_SYMTAB.to_le_bytes());
        b[header + 24..header + 32].copy_from_slice(&data.to_le_bytes());
        b[header + 32..header + 40].copy_from_slice(&24u64.to_le_bytes());
        b[header + 40..header + 44].copy_from_slice(&2u32.to_le_bytes());
        b[header + 56..header + 64].copy_from_slice(&24u64.to_le_bytes());
        assert!(Image::parse(&b).is_ok(), "a well-formed symbol table");
        let mut short = b.clone();
        short[header + 32..header + 40].copy_from_slice(&25u64.to_le_bytes());
        assert!(Image::parse(&short).is_err(), "a symbol table of 25 bytes");
        let mut unlinked = b.clone();
        unlinked[header + 40..header + 44].copy_from_slice(&1u32.to_le_bytes());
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
