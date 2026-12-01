//! Parse little-endian RISC-V ELF64 segments.

use std::collections::BTreeMap;

const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const EM_RISCV: u16 = 0xf3;
/// The most bytes the PT_LOAD segments may declare in all (their `p_memsz` summed), zero fill included: far above
/// any image the EEI runs (2^16 code bytes and 2^L RAM words), and a bound on what [`Elf::parse`] and [`Elf::image`]
/// materialise (a few headers declaring 4 GiB each would otherwise make them allocate many GiB from a tiny file).
pub const MAX_LOAD_BYTES: usize = 1 << 28;
/// The sizes of an ELF64 program header and section header.
const PHDR_BYTES: usize = 56;
const SHDR_BYTES: usize = 64;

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

fn field(b: &[u8], off: usize, len: usize) -> Result<u64, String> {
    let s = off.checked_add(len).and_then(|end| b.get(off..end)).ok_or_else(|| format!("ELF truncated at {off:#x}"))?;
    Ok(s.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64))
}

/// The offset of entry `i` of the header table at `table` with `size`-byte entries (at least `min` bytes): an error
/// unless the whole entry lies in the file, so every field offset within it neither wraps nor leaves the file.
fn header_at(b: &[u8], table: usize, i: usize, size: usize, min: usize) -> Result<usize, String> {
    if size < min {
        return Err(format!("header entries of {size} bytes (ELF64 needs {min})"));
    }
    i.checked_mul(size)
        .and_then(|o| table.checked_add(o))
        .filter(|&h| h.checked_add(size).is_some_and(|end| end <= b.len()))
        .ok_or_else(|| format!("header {i} of the table at {table:#x} is outside the file"))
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
        let mut loaded = 0usize;
        for i in 0..phnum {
            let h = header_at(b, phoff, i, phentsize, PHDR_BYTES)?;
            if field(b, h, 4)? as u32 != PT_LOAD {
                continue;
            }
            let flags = field(b, h + 4, 4)? as u32;
            let (offset, vaddr) = (field(b, h + 8, 8)? as usize, field(b, h + 16, 8)?);
            let (filesz, memsz) = (field(b, h + 32, 8)? as usize, field(b, h + 40, 8)? as usize);
            if filesz > memsz || memsz > 1 << 32 {
                return Err(format!("segment at {vaddr:#x}: filesz {filesz:#x} memsz {memsz:#x}"));
            }
            loaded = loaded.checked_add(memsz).filter(|&total| total <= MAX_LOAD_BYTES).ok_or_else(|| {
                format!("the loadable segments declare more than {MAX_LOAD_BYTES:#x} bytes")
            })?;
            let mut data = offset.checked_add(filesz).and_then(|end| b.get(offset..end)).ok_or("segment outside the file")?.to_vec();
            data.resize(memsz, 0);
            segments.push(Segment { vaddr, data, exec: flags & PF_X != 0 });
        }

        let mut symbols = BTreeMap::new();
        for i in 0..shnum {
            let h = header_at(b, shoff, i, shentsize, SHDR_BYTES)?;
            if field(b, h + 4, 4)? as u32 != SHT_SYMTAB {
                continue;
            }
            let (off, size, link, entsize) =
                (field(b, h + 24, 8)? as usize, field(b, h + 32, 8)? as usize, field(b, h + 40, 4)? as usize, field(b, h + 56, 8)? as usize);
            if link >= shnum {
                return Err(format!("symbol table {i} links section {link} of {shnum}"));
            }
            let sh = header_at(b, shoff, link, shentsize, SHDR_BYTES)?;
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

}


#[cfg(test)]
mod tests {
    use super::*;

    /// A little-endian ELF64 RISC-V header and `segments` PT_LOAD headers (vaddr, memsz) with no file bytes, each
    /// program header `phentsize` bytes apart.
    fn elf(segments: &[(u64, u64)], phentsize: u16) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        b[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        b[16..18].copy_from_slice(&2u16.to_le_bytes());
        b[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[54..56].copy_from_slice(&phentsize.to_le_bytes());
        b[56..58].copy_from_slice(&(segments.len() as u16).to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        for &(vaddr, memsz) in segments {
            let mut h = vec![0u8; usize::from(phentsize).max(PHDR_BYTES)];
            h[..4].copy_from_slice(&PT_LOAD.to_le_bytes());
            h[4..8].copy_from_slice(&6u32.to_le_bytes());
            h[16..24].copy_from_slice(&vaddr.to_le_bytes());
            h[40..48].copy_from_slice(&memsz.to_le_bytes());
            h.truncate(usize::from(phentsize));
            b.extend_from_slice(&h);
        }
        b.resize(b.len() + PHDR_BYTES, 0);
        b
    }

    /// A small file cannot declare more zero fill than [`MAX_LOAD_BYTES`] in all: before the bound, two headers of
    /// half the bound each made `parse` allocate it (and 4 GiB per header was accepted), and `image` then built a map
    /// entry per word of it.
    #[test]
    fn the_declared_load_size_is_bounded() {
        let half = (MAX_LOAD_BYTES / 2 + 1) as u64;
        assert!(Elf::parse(&elf(&[(0x10000, half), (0x10000 + half, half)], 56)).is_err());
        assert!(Elf::parse(&elf(&[(0x10000, 1 << 32)], 56)).is_err());
        let ok = Elf::parse(&elf(&[(0x10000, 4096), (0x20000, 4096)], 56)).expect("small segments");
        assert_eq!(ok.segments.iter().map(|s| s.data.len()).collect::<Vec<_>>(), vec![4096, 4096]);
    }

    /// Program headers shorter than ELF64's 56 bytes overlap one another: refused instead of read.
    #[test]
    fn undersized_header_entries_are_refused() {
        assert!(Elf::parse(&elf(&[(0x10000, 64)], 56)).is_ok());
        assert!(Elf::parse(&elf(&[(0x10000, 64), (0x20000, 64)], 8)).is_err());
    }
}
