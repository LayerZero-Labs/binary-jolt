//! Which instructions Jolt decodes at the pin (a16z/jolt 708e6a05), as a predicate on the 32-bit instruction.
//!
//! Jolt decodes twice, with the same opcode table:
//! - [`When::Load`]: `decode_elf` sweeps the executable sections linearly before anything runs
//!   (crates/jolt-program/src/image/{elf,decode}.rs, `decode_instruction` under `RV64IMAC_JOLT`, through
//!   `tracer::decode`); one parcel it rejects refuses the whole ELF ([`super::image::Image::parse`]).
//! - [`When::Execute`]: the tracer decodes each instruction it fetches (tracer/src/instruction/mod.rs
//!   `Instruction::decode`), which also rejects a CSR instruction on a CSR it does not model (`is_supported_csr`);
//!   the tracer panics there.
//!
//! A compressed parcel is first expanded; magnetar's [`rvc::expand_rvc`] stands in for Jolt's
//! `uncompress_instruction`. An external harness checks [`instruction`] against the pin on every 16-bit
//! parcel and on 2^21 structured 32-bit words: the same parcels are accepted at load and at execution. Where the two
//! expansions differ they have the same effect: Jolt turns HINTs into `addi x0, x0, 0` (both expansions are
//! instructions without effect), and C.BEQZ/C.BNEZ compare rs1′ with x0 here (`beq rs1′, x0`) where Jolt writes
//! `beq x0, rs1′` (equality is symmetric; the row's register fields differ, not its effect).

use super::ext::CSRS;
use crate::zkvm::rom::rvc;

/// Which of Jolt's two decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// `decode_elf`, before the run.
    Load,
    /// `Instruction::decode`, at fetch.
    Execute,
}

/// Whether Jolt decodes the 32-bit instruction `w` (a compressed parcel already expanded).
pub fn accepts(w: u32, when: When) -> Result<(), &'static str> {
    let (op, f3, f7) = (w & 0x7f, (w >> 12) & 7, w >> 25);
    let (rd, rs2) = ((w >> 7) & 31, (w >> 20) & 31);
    let ok = match op {
        0x37 | 0x17 | 0x6f => true,
        0x67 => f3 == 0,
        0x63 => !matches!(f3, 2 | 3),
        0x03 => f3 != 7,
        0x23 => f3 <= 3,
        // OP-IMM: SLLI needs funct6 = 0, SRLI/SRAI funct6 = 0 or 0b010000 (RV64 shamt is 6 bits).
        0x13 => match f3 {
            1 => w >> 26 == 0,
            5 => matches!(w >> 26, 0 | 0x10),
            _ => true,
        },
        0x1b => matches!((f3, f7), (0, _) | (1, 0) | (5, 0) | (5, 0x20)),
        0x33 => f7 == 1 || matches!((f3, f7), (_, 0) | (0, 0x20) | (5, 0x20)),
        0x3b => matches!((f3, f7), (0, 0) | (0, 0x20) | (1, 0) | (5, 0) | (5, 0x20) | (0, 1) | (4..=7, 1)),
        // MISC-MEM: FENCE only (FENCE.I, the CBO instructions and the reserved funct3 are rejected).
        0x0f => f3 == 0,
        // RV64A: funct3 2 or 3, the eleven funct5, LR with rs2 = 0.
        0x2f => {
            let f5 = w >> 27;
            matches!(f3, 2 | 3) && matches!(f5, 0 | 1 | 3 | 4 | 8 | 0xc | 0x10 | 0x14 | 0x18 | 0x1c | 2) && (f5 != 2 || rs2 == 0)
        }
        0x73 => match f3 {
            0 => matches!(w, 0x0000_0073 | 0x0010_0073 | 0x3020_0073),
            1 | 2 if when == When::Execute => {
                return if CSRS.iter().any(|&(a, _)| a as u32 == w >> 20) { Ok(()) } else { Err("unsupported CSR") };
            }
            1 | 2 => true,
            _ => false,
        },
        // Jolt's inlines (custom-0, custom-1): any word decodes; dispatch checks the registration.
        0x0b | 0x2b => true,
        // Jolt's custom/virtual instructions.
        0x5b => match f3 {
            0 => matches!(f7, 0..=3 | 5),
            1 => true,
            2 => rd == 0,
            3 => w == jolt_riscv::JOLT_SUCCESS_WORD,
            _ => false,
        },
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err("Jolt does not decode the instruction")
    }
}

/// Jolt's view of the parcel `p` followed by `next`: the 32-bit instruction (a compressed parcel expanded) and its
/// length, or why Jolt does not decode it.
pub fn instruction(p: u16, next: u16, when: When) -> Result<(u32, u64), &'static str> {
    let (w, len) = if rvc::is_compressed(p) {
        (rvc::expand_rvc(p).ok_or("reserved or F/D compressed parcel")?, 2)
    } else {
        (p as u32 | (next as u32) << 16, 4)
    };
    accepts(w, when).map(|()| (w, len))
}
