//! RV64 Zca: strict expansion of 16-bit parcels (docs/rv64imac-plan.md §1.1).
//!
//! A parcel is compressed iff its low two bits are not 11. [`decode_rvc`] names the instruction
//! and gives its 32-bit RV64I expansion, following the RVC listings for RV64 (unprivileged ISA
//! 20240411, chapter "C" Standard Extension for Compressed Instructions) as the Sail model decodes
//! them:
//! - reserved code points and the F/D forms (C.FLD, C.FSD, C.FLDSP, C.FSDSP; binary-jolt has no F or
//!   D) have no expansion: the ROM compiles them as the illegal-instruction row (cause 2);
//! - HINTs (code points of a legal instruction that write x0 or change nothing) expand like the
//!   instruction and so execute as their expansion, which RISC-V permits.

use super::enc;

/// The 33 Zca instructions on RV64 (C.EBREAK included; no F/D forms).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum COp {
    Addi4spn, Lw, Ld, Sw, Sd,
    Nop, Addi, Addiw, Li, Addi16sp, Lui, Srli, Srai, Andi, Sub, Xor, Or, And, Subw, Addw, J, Beqz, Bnez,
    Slli, Lwsp, Ldsp, Jr, Mv, Ebreak, Jalr, Add, Swsp, Sdsp,
}

impl COp {
    pub const ALL: [COp; 33] = [
        COp::Addi4spn, COp::Lw, COp::Ld, COp::Sw, COp::Sd,
        COp::Nop, COp::Addi, COp::Addiw, COp::Li, COp::Addi16sp, COp::Lui, COp::Srli, COp::Srai, COp::Andi,
        COp::Sub, COp::Xor, COp::Or, COp::And, COp::Subw, COp::Addw, COp::J, COp::Beqz, COp::Bnez,
        COp::Slli, COp::Lwsp, COp::Ldsp, COp::Jr, COp::Mv, COp::Ebreak, COp::Jalr, COp::Add, COp::Swsp, COp::Sdsp,
    ];

    /// Upper-case mnemonic.
    pub fn name(self) -> &'static str {
        const NAMES: [&str; 33] = [
            "C.ADDI4SPN", "C.LW", "C.LD", "C.SW", "C.SD", "C.NOP", "C.ADDI", "C.ADDIW", "C.LI", "C.ADDI16SP",
            "C.LUI", "C.SRLI", "C.SRAI", "C.ANDI", "C.SUB", "C.XOR", "C.OR", "C.AND", "C.SUBW", "C.ADDW", "C.J",
            "C.BEQZ", "C.BNEZ", "C.SLLI", "C.LWSP", "C.LDSP", "C.JR", "C.MV", "C.EBREAK", "C.JALR", "C.ADD",
            "C.SWSP", "C.SDSP",
        ];
        NAMES[self as usize]
    }
}

/// A decoded compressed parcel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rvc {
    pub op: COp,
    /// The RV64I instruction the parcel expands to.
    pub word: u32,
    /// A HINT code point (it executes as `word`, which writes x0 or changes nothing).
    pub hint: bool,
}

/// Whether a parcel is a 16-bit instruction (low two bits not 11).
#[inline]
pub fn is_compressed(parcel: u16) -> bool {
    parcel & 3 != 3
}

/// The 32-bit expansion of a compressed parcel; `None` for a reserved or F/D code point and for
/// a parcel that is not compressed.
pub fn expand_rvc(parcel: u16) -> Option<u32> {
    decode_rvc(parcel).map(|c| c.word)
}

fn sext(value: u32, width: u32) -> i32 {
    ((value << (32 - width)) as i32) >> (32 - width)
}

pub fn decode_rvc(parcel: u16) -> Option<Rvc> {
    use enc::{addi, bword, iword, jword, lui, rword, sword};
    use COp::*;
    let x = parcel as u32;
    let b = |hi: u32, lo: u32| (x >> lo) & ((1 << (hi - lo + 1)) - 1);
    // Register fields: rd/rs1 and rs2 (5 bits), rd'/rs2' (bits 4:2) and rs1'/rd' (bits 9:7).
    let (r, rs2) = (b(11, 7), b(6, 2));
    let (rp_lo, rp_hi) = (b(4, 2) + 8, b(9, 7) + 8);
    // CI-format immediate imm[5] = bit 12, imm[4:0] = bits 6:2, sign-extended; shamt[5:0] alike.
    let imm6 = sext((b(12, 12) << 5) | b(6, 2), 6);
    let shamt = (b(12, 12) << 5) | b(6, 2);
    let inst = |op: COp, word: u32, hint: bool| Some(Rvc { op, word, hint });
    match (x & 3, b(15, 13)) {
        // Quadrant 0. nzuimm[5:4|9:6|2|3] = bits 12:11|10:7|6|5; 0 is reserved (0x0000 included).
        (0, 0) => {
            let u = (b(12, 11) << 4) | (b(10, 7) << 6) | (b(6, 6) << 2) | (b(5, 5) << 3);
            if u == 0 {
                return None;
            }
            inst(Addi4spn, addi(rp_lo, 2, u as i32), false)
        }
        // uimm[5:3|2|6] = bits 12:10|6|5.
        (0, 2) => inst(Lw, iword(0x03, 2, ((b(12, 10) << 3) | (b(6, 6) << 2) | (b(5, 5) << 6)) as i32, rp_lo, rp_hi), false),
        // uimm[5:3|7:6] = bits 12:10|6:5.
        (0, 3) => inst(Ld, iword(0x03, 3, ((b(12, 10) << 3) | (b(6, 5) << 6)) as i32, rp_lo, rp_hi), false),
        (0, 6) => inst(Sw, sword(2, ((b(12, 10) << 3) | (b(6, 6) << 2) | (b(5, 5) << 6)) as i32, rp_hi, rp_lo), false),
        (0, 7) => inst(Sd, sword(3, ((b(12, 10) << 3) | (b(6, 5) << 6)) as i32, rp_hi, rp_lo), false),
        // 001 C.FLD, 101 C.FSD (D), 100 reserved.
        (0, _) => None,

        // Quadrant 1.
        (1, 0) if r == 0 => inst(Nop, addi(0, 0, imm6), imm6 != 0),
        (1, 0) => inst(Addi, addi(r, r, imm6), imm6 == 0),
        (1, 1) if r != 0 => inst(Addiw, iword(0x1b, 0, imm6, r, r), false),
        (1, 1) => None,
        (1, 2) => inst(Li, addi(r, 0, imm6), r == 0),
        // nzimm[9|4|6|8:7|5] = bits 12|6|5|4:3|2; 0 is reserved.
        (1, 3) if r == 2 => {
            let i = sext((b(12, 12) << 9) | (b(6, 6) << 4) | (b(5, 5) << 6) | (b(4, 3) << 7) | (b(2, 2) << 5), 10);
            if i == 0 {
                return None;
            }
            inst(Addi16sp, addi(2, 2, i), false)
        }
        // nzimm[17|16:12] = bits 12|6:2; nzimm = 0 is reserved for every rd, rd = x0 is a HINT.
        (1, 3) => {
            if imm6 == 0 {
                return None;
            }
            inst(Lui, lui(r, (imm6 as u32) & 0xf_ffff), r == 0)
        }
        (1, 4) => match b(11, 10) {
            0 => inst(Srli, iword(0x13, 5, shamt as i32, rp_hi, rp_hi), shamt == 0),
            1 => inst(Srai, iword(0x13, 5, (shamt | 0x400) as i32, rp_hi, rp_hi), shamt == 0),
            2 => inst(Andi, iword(0x13, 7, imm6, rp_hi, rp_hi), false),
            _ => {
                let (op, f3, upper, word) = match (b(12, 12), b(6, 5)) {
                    (0, 0) => (Sub, 0, 32, false),
                    (0, 1) => (Xor, 4, 0, false),
                    (0, 2) => (Or, 6, 0, false),
                    (0, 3) => (And, 7, 0, false),
                    (1, 0) => (Subw, 0, 32, true),
                    (1, 1) => (Addw, 0, 0, true),
                    _ => return None,
                };
                inst(op, rword(f3, upper, word, rp_hi, rp_hi, rp_lo), false)
            }
        },
        // offset[11|4|9:8|10|6|7|3:1|5] = bits 12|11|10:9|8|7|6|5:3|2.
        (1, 5) => {
            let o = (b(12, 12) << 11) | (b(11, 11) << 4) | (b(10, 9) << 8) | (b(8, 8) << 10) | (b(7, 7) << 6)
                | (b(6, 6) << 7) | (b(5, 3) << 1) | (b(2, 2) << 5);
            inst(J, jword(sext(o, 12), 0), false)
        }
        // offset[8|4:3] = bits 12|11:10, offset[7:6|2:1|5] = bits 6:5|4:3|2.
        (1, f3) => {
            let o = (b(12, 12) << 8) | (b(11, 10) << 3) | (b(6, 5) << 6) | (b(4, 3) << 1) | (b(2, 2) << 5);
            let op = if f3 == 6 { Beqz } else { Bnez };
            inst(op, bword(f3 - 6, sext(o, 9), rp_hi, 0), false)
        }

        // Quadrant 2.
        (2, 0) => inst(Slli, iword(0x13, 1, shamt as i32, r, r), r == 0 || shamt == 0),
        // uimm[5] = bit 12, uimm[4:2|7:6] = bits 6:4|3:2; rd = x0 is reserved.
        (2, 2) if r != 0 => inst(Lwsp, iword(0x03, 2, ((b(12, 12) << 5) | (b(6, 4) << 2) | (b(3, 2) << 6)) as i32, r, 2), false),
        // uimm[5] = bit 12, uimm[4:3|8:6] = bits 6:5|4:2; rd = x0 is reserved.
        (2, 3) if r != 0 => inst(Ldsp, iword(0x03, 3, ((b(12, 12) << 5) | (b(6, 5) << 3) | (b(4, 2) << 6)) as i32, r, 2), false),
        (2, 4) => match (b(12, 12), r, rs2) {
            (0, 0, 0) => None,
            (0, _, 0) => inst(Jr, iword(0x67, 0, 0, 0, r), false),
            (0, _, _) => inst(Mv, rword(0, 0, false, r, 0, rs2), r == 0),
            (1, 0, 0) => inst(Ebreak, enc::EBREAK, false),
            (1, _, 0) => inst(Jalr, iword(0x67, 0, 0, 1, r), false),
            _ => inst(Add, rword(0, 0, false, r, r, rs2), r == 0),
        },
        // uimm[5:2|7:6] = bits 12:9|8:7.
        (2, 6) => inst(Swsp, sword(2, ((b(12, 9) << 2) | (b(8, 7) << 6)) as i32, 2, rs2), false),
        // uimm[5:3|8:6] = bits 12:10|9:7.
        (2, 7) => inst(Sdsp, sword(3, ((b(12, 10) << 3) | (b(9, 7) << 6)) as i32, 2, rs2), false),
        // 001 C.FLDSP, 101 C.FSDSP (D); C.LWSP/C.LDSP with rd = x0.
        (2, _) => None,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rom::{decode, Op};

    /// Spot checks against hand-assembled encodings (GNU as, rv64ic).
    #[test]
    fn known_encodings() {
        // c.addi4spn x8, sp, 16 = 0x0800 -> addi x8, x2, 16
        assert_eq!(expand_rvc(0x0800), Some(enc::addi(8, 2, 16)));
        // c.li a0, -1 = 0x557d -> addi a0, x0, -1
        assert_eq!(expand_rvc(0x557d), Some(enc::addi(10, 0, -1)));
        // c.mv a0, a1 = 0x852e -> add a0, x0, a1
        assert_eq!(expand_rvc(0x852e), Some(enc::rword(0, 0, false, 10, 0, 11)));
        // c.jr ra = 0x8082 -> jalr x0, 0(ra)
        assert_eq!(expand_rvc(0x8082), Some(0x0000_8067));
        // c.ebreak = 0x9002
        assert_eq!(expand_rvc(0x9002), Some(enc::EBREAK));
        // c.ldsp ra, 8(sp) = 0x60a2 -> ld ra, 8(sp)
        assert_eq!(expand_rvc(0x60a2), Some(enc::iword(0x03, 3, 8, 1, 2)));
        // c.sdsp ra, 8(sp) = 0xe406 -> sd ra, 8(sp)
        assert_eq!(expand_rvc(0xe406), Some(enc::sword(3, 8, 2, 1)));
        // c.addi sp, -16 = 0x1141 and c.addi16sp sp, -64 = 0x7139
        assert_eq!(expand_rvc(0x1141), Some(enc::addi(2, 2, -16)));
        assert_eq!(expand_rvc(0x7139), Some(enc::addi(2, 2, -64)));
        // c.j -2 (0xbffd) and c.beqz a0, +8 (0xc501)
        assert_eq!(expand_rvc(0xbffd), Some(enc::jword(-2, 0)));
        assert_eq!(expand_rvc(0xc501), Some(enc::bword(0, 8, 10, 0)));
        // Reserved: 0x0000, C.ADDI16SP 0, C.LUI nzimm 0, C.JR x0, C.LWSP x0, quadrant 0 funct3 100,
        // C.FLD, and C.SUBW-space funct2 10.
        for h in [0x0000u16, 0x6101, 0x6081, 0x8002, 0x4002, 0x8000, 0x2000, 0x9c41] {
            assert_eq!(expand_rvc(h), None, "{h:#06x}");
        }
        // Not compressed.
        assert_eq!(expand_rvc(0x0013), None);
    }

    /// Every expansion is an RV64I instruction (never M, A, F or D) and HINTs write x0 or nothing.
    #[test]
    fn every_expansion_is_rv64i() {
        let mut legal = 0;
        for h in 0..=u16::MAX {
            let Some(c) = decode_rvc(h) else { continue };
            assert!(is_compressed(h));
            legal += 1;
            let d = decode(c.word);
            let op = d.op.unwrap_or_else(|| panic!("{h:#06x} expands to a non-RV64I word {:#010x}", c.word));
            if c.hint {
                let no_effect = matches!(op, Op::Addi | Op::Srli | Op::Srai | Op::Slli) && d.rd == d.rs1 && d.imm & 63 == 0;
                assert!(d.rd == 0 || no_effect, "{h:#06x}: a HINT must write x0 or change nothing");
            }
        }
        // 3 * 2^14 compressed parcels less the reserved and F/D ones: quadrant 0 funct3 001, 100,
        // 101 (3 * 2^11) and C.ADDI4SPN 0 (8); quadrant 1 C.ADDIW x0 (64), C.ADDI16SP 0 (1),
        // C.LUI 0 (31), funct2 11 with bit 12 and funct2' 1x (128); quadrant 2 C.FLDSP and
        // C.FSDSP (2 * 2^11), C.LWSP and C.LDSP x0 (2 * 64), C.JR x0 (1).
        assert_eq!(legal, 3 * (1 << 14) - (3 * 2048 + 8) - (64 + 1 + 31 + 128) - (2 * 2048 + 128 + 1));
    }
}
