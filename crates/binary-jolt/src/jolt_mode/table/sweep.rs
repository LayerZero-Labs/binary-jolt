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
