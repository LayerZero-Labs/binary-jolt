//! The instruction starts of Jolt's linear sweep (`decode_elf` on J5.3's admission image) and the
//! instruction-start map's encoding (specs/binary-jolt/jolt/J9-program.md J9.2 "Instruction starts and phantom
//! inline words", rounds 3 #1/#2 and 4 #1; J5.6 N9).
//!
//! - The executable ranges are the sections at or above `RAM_START` of kind text (PROGBITS with ALLOC and
//!   EXECINSTR), sorted by start and merged where one starts at or before the previous one's end
//!   (`jolt:crates/jolt-program/src/image/elf.rs` `merge_ranges`).
//! - Each merged range [a, e) is swept from a over the bytes of every section at or above `RAM_START` (a later
//!   section's bytes win, NOBITS and unwritten bytes are 0): at offset s with halfword h, if h's low bits are not 11
//!   then s is a start iff h != 0 and the sweep moves to s + 2; otherwise s is a start and the sweep moves to s + 4.
//! - The map's encoding is `digest_framed(magnetar/jolt/instruction-starts, [ranges, bitmap])`: `ranges` is the range
//!   count (u64 LE) then each range's start and end (u64 LE, ascending); `bitmap` has one bit per guest slot j < J_G
//!   (pc_A = code_base + 2j, J9.1), bit j at byte j >> 3, bit j & 7, set iff code_base + 2j is a start, in ⌈J_G/8⌉
//!   bytes. Starts at odd addresses have no bit (no guest fetch reaches an odd PC).
//!
//! TODO(J9.2, J2F): read the merged ranges from J2F's `Image` API when it lands and keep [`starts_from_elf`] as the
//! differential oracle. The fixtures in `tests/fixtures/table-model/` come from an independent model of J9.2
//! (`table_model.py`), written from the spec and not shipped.

use crate::jolt_eei::image::{Image, Section};
use crate::jolt_eei::layout::RAM_START;
use crate::statement::digest_framed;
use std::collections::BTreeSet;

/// The framing tag of the instruction-start map's digest (J9.2).
pub const TAG_INSTRUCTION_STARTS: &[u8] = b"magnetar/jolt/instruction-starts";

const SHT_PROGBITS: u32 = 1;
const SHT_NOBITS: u32 = 8;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;

/// The instruction starts of a program: the merged executable ranges and every start the sweep emits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Starts {
    /// Merged executable ranges [start, end), ascending.
    pub ranges: Vec<(u64, u64)>,
    /// Every start of every range (odd ones included).
    pub starts: BTreeSet<u64>,
}

/// The merged executable ranges of `sections` (`merge_ranges`): text sections at or above `RAM_START`, sorted by
/// start, joined where one starts at or before the previous end.
pub fn merged_ranges(sections: &[Section]) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = sections
        .iter()
        .filter(|s| {
            s.addr >= RAM_START
                && s.sh_type == SHT_PROGBITS
                && s.flags & SHF_ALLOC != 0
                && s.flags & SHF_EXECINSTR != 0
        })
        .map(|s| (s.addr, s.addr.saturating_add(s.size)))
        .collect();
    ranges.sort_unstable_by_key(|r| r.0);
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

/// The bytes of [a, e) as the sweep reads them: every section at or above `RAM_START` in header order, a later
/// section's bytes winning; NOBITS and unwritten bytes 0.
fn range_bytes(elf: &[u8], sections: &[Section], a: u64, e: u64) -> Result<Vec<u8>, String> {
    let len = usize::try_from(e - a).map_err(|_| "text range too large".to_string())?;
    let mut text = vec![0u8; len];
    for s in sections
        .iter()
        .filter(|s| s.addr >= RAM_START && s.sh_type != SHT_NOBITS)
    {
        let (off, size) = (usize::try_from(s.offset).ok(), usize::try_from(s.size).ok());
        let bytes = off
            .zip(size)
            .and_then(|(off, size)| elf.get(off..off.checked_add(size)?))
            .ok_or_else(|| format!("section {} data is not readable", s.name))?;
        let (lo, hi) = (
            s.addr.max(a),
            s.addr.saturating_add(bytes.len() as u64).min(e),
        );
        if lo < hi {
            text[(lo - a) as usize..(hi - a) as usize]
                .copy_from_slice(&bytes[(lo - s.addr) as usize..(hi - s.addr) as usize]);
        }
    }
    Ok(text)
}

/// The sweep of one merged range starting at `a` over its bytes: the starts, or an error if the range ends inside a
/// 32-bit instruction (Jolt refuses such an ELF, as `Image::parse` does).
pub fn sweep_range(a: u64, text: &[u8]) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < text.len() {
        let h = match text.get(at..at + 2) {
            Some(h) => u16::from_le_bytes([h[0], h[1]]),
            None => return Err(format!("truncated halfword at {:#x}", a + at as u64)),
        };
        if h & 3 != 3 {
            if h != 0 {
                out.push(a + at as u64);
            }
            at += 2;
        } else {
            if at + 4 > text.len() {
                return Err(format!(
                    "32-bit instruction at {:#x} crosses its range's end",
                    a + at as u64
                ));
            }
            out.push(a + at as u64);
            at += 4;
        }
    }
    Ok(out)
}

/// The instruction starts of the ELF `elf` whose parsed image is `image`.
pub fn starts_from_elf(elf: &[u8], image: &Image) -> Result<Starts, String> {
    let ranges = merged_ranges(&image.sections);
    let mut starts = BTreeSet::new();
    for &(a, e) in &ranges {
        starts.extend(sweep_range(a, &range_bytes(elf, &image.sections, a, e)?)?);
    }
    Ok(Starts { ranges, starts })
}

/// The byte at `a` of the image as loaded (the last loaded run holding it wins; 0 elsewhere).
pub fn image_byte(image: &Image, a: u64) -> u8 {
    image
        .loaded
        .iter()
        .rev()
        .find_map(|(at, d)| {
            a.checked_sub(*at)
                .and_then(|i| d.get(usize::try_from(i).ok()?))
                .copied()
        })
        .unwrap_or(0)
}

/// The sweep over the **runtime** image's loaded runs. This is NOT J9.2's sweep, which reads the admission image
/// ([`starts_from_elf`]); the two differ when a section the runtime does not load overlays the text (review F1). The
/// builder never uses it; it is kept for the tests that show the difference.
#[cfg(test)]
pub(crate) fn starts_from_image(image: &Image) -> Result<Starts, String> {
    let ranges = merged_ranges(&image.sections);
    let mut starts = BTreeSet::new();
    for &(a, e) in &ranges {
        let len = usize::try_from(e - a).map_err(|_| "text range too large".to_string())?;
        let mut text = vec![0u8; len];
        for (at, d) in &image.loaded {
            let (lo, hi) = ((*at).max(a), at.saturating_add(d.len() as u64).min(e));
            if lo < hi {
                text[(lo - a) as usize..(hi - a) as usize]
                    .copy_from_slice(&d[(lo - at) as usize..(hi - at) as usize]);
            }
        }
        starts.extend(sweep_range(a, &text)?);
    }
    Ok(Starts { ranges, starts })
}

/// J_G = ⌈(text_end − code_base)/2⌉ (J9.1), the number of guest slots.
pub fn guest_slots(text_end: u64) -> u64 {
    text_end.saturating_sub(RAM_START).div_ceil(2)
}

impl Starts {
    /// Whether `pc_a` is an instruction start.
    pub fn is_start(&self, pc_a: u64) -> bool {
        self.starts.contains(&pc_a)
    }

    /// The `ranges` part of the encoding.
    pub fn ranges_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 16 * self.ranges.len());
        out.extend_from_slice(&(self.ranges.len() as u64).to_le_bytes());
        for &(a, e) in &self.ranges {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
        }
        out
    }

    /// The `bitmap` part of the encoding: one bit per guest slot j < `j_g`. Fails if a start at an even address lies
    /// outside the guest slots (it cannot when the ranges lie in the text hull).
    pub fn bitmap(&self, j_g: u64) -> Result<Vec<u8>, String> {
        let mut out =
            vec![0u8; usize::try_from(j_g.div_ceil(8)).map_err(|_| "J_G too large".to_string())?];
        for &s in self.starts.iter().filter(|&&s| s & 1 == 0) {
            let j = s.checked_sub(RAM_START).map(|d| d / 2).filter(|&j| j < j_g);
            let j = j.ok_or_else(|| format!("instruction start {s:#x} outside the guest slots"))?;
            out[(j >> 3) as usize] |= 1 << (j & 7);
        }
        Ok(out)
    }

    /// The instruction-start map's digest (J9.2), bound by the full-mode program key (J4.2 item 2).
    pub fn digest(&self, j_g: u64) -> Result<[u8; 32], String> {
        Ok(digest_framed(
            TAG_INSTRUCTION_STARTS,
            &[&self.ranges_bytes(), &self.bitmap(j_g)?],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(addr: u64, size: u64) -> Section {
        Section {
            name: ".text".into(),
            sh_type: SHT_PROGBITS,
            flags: SHF_ALLOC | SHF_EXECINSTR,
            addr,
            offset: 0,
            size,
            link: 0,
        }
    }

    #[test]
    fn ranges_merge_when_touching_or_overlapping() {
        let s = [
            text(RAM_START + 0x20, 0x10),
            text(RAM_START, 0x10),
            text(RAM_START + 0x10, 0x4),
            text(RAM_START + 0x40, 2),
        ];
        assert_eq!(
            merged_ranges(&s),
            vec![
                (RAM_START, RAM_START + 0x14),
                (RAM_START + 0x20, RAM_START + 0x30),
                (RAM_START + 0x40, RAM_START + 0x42)
            ]
        );
        let below = text(RAM_START - 0x10, 0x10);
        assert!(
            merged_ranges(&[below]).is_empty(),
            "sections below RAM_START are not swept"
        );
    }

    #[test]
    fn sweep_skips_padding_and_steps_by_parcel_length() {
        // c.nop (0x0001), zero padding, a 32-bit addi (0x00000013), c.li (0x4501).
        let bytes = [0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x01, 0x45];
        let a = RAM_START;
        assert_eq!(sweep_range(a, &bytes).unwrap(), vec![a, a + 4, a + 8]);
        assert!(
            sweep_range(a, &bytes[..6]).is_err(),
            "a 32-bit word crossing the range end is refused"
        );
    }

    #[test]
    fn bitmap_is_indexed_by_guest_slot_whatever_the_parity_of_text_start() {
        // Round 4 #1: an odd range before an even one. The odd range's starts get no bit; the even range's do.
        let st = Starts {
            ranges: vec![
                (RAM_START + 1, RAM_START + 3),
                (RAM_START + 8, RAM_START + 16),
            ],
            starts: [RAM_START + 1, RAM_START + 8, RAM_START + 12]
                .into_iter()
                .collect(),
        };
        let j_g = guest_slots(RAM_START + 16);
        assert_eq!(j_g, 8);
        assert_eq!(st.bitmap(j_g).unwrap(), vec![0b0101_0000]);
        // Suppressing one even start changes the digest (the key test, on the encoding).
        let mut other = st.clone();
        other.starts.remove(&(RAM_START + 12));
        assert_ne!(st.digest(j_g).unwrap(), other.digest(j_g).unwrap());
        // Different ranges with the same even starts change it too.
        let mut moved = st.clone();
        moved.ranges[0] = (RAM_START + 3, RAM_START + 5);
        assert_ne!(st.digest(j_g).unwrap(), moved.digest(j_g).unwrap());
    }

    #[test]
    fn the_j4_2_known_answer_starts_digest() {
        // The spec's known answer (spec f3e85b0d1, J4.2): a 12-byte text at RAM_START with a 32-bit
        // word at 0, a 16-bit parcel at 4, a 32-bit word at 6 and a 16-bit parcel at 10; J_G = 6, starts at slots
        // 0, 2, 3, 5.
        let words: [&[u8]; 4] = [
            &0x0000_0013u32.to_le_bytes(),
            &0x0001u16.to_le_bytes(),
            &0x0000_0013u32.to_le_bytes(),
            &0x0001u16.to_le_bytes(),
        ];
        let text: Vec<u8> = words.concat();
        let starts: BTreeSet<u64> = sweep_range(RAM_START, &text).unwrap().into_iter().collect();
        let st = Starts {
            ranges: vec![(RAM_START, RAM_START + 12)],
            starts,
        };
        let j_g = guest_slots(RAM_START + 12);
        assert_eq!(j_g, 6);
        let hex: String = st
            .digest(j_g)
            .unwrap()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "823661a5e268c5babca7743129bb7e4913ff7177ee1b0cfa0781aee1a5340946"
        );
    }

    #[test]
    fn encoding_bytes_are_the_specified_ones() {
        let st = Starts {
            ranges: vec![(RAM_START, RAM_START + 6)],
            starts: [RAM_START, RAM_START + 2].into_iter().collect(),
        };
        let mut ranges = 1u64.to_le_bytes().to_vec();
        ranges.extend_from_slice(&RAM_START.to_le_bytes());
        ranges.extend_from_slice(&(RAM_START + 6).to_le_bytes());
        assert_eq!(st.ranges_bytes(), ranges);
        assert_eq!(st.bitmap(3).unwrap(), vec![0b011]);
        assert_eq!(
            st.digest(3).unwrap(),
            digest_framed(TAG_INSTRUCTION_STARTS, &[&ranges, &[0b011]])
        );
        assert!(st.bitmap(1).is_err(), "a start beyond J_G is refused");
    }
}
