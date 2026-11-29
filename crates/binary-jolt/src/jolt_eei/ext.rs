//! Jolt's decode of the parcels whose RV64IMAC row is `strap` (tracer/src/instruction/mod.rs `Instruction::decode`,
//! a16z/jolt 44a878f0): every instruction the Jolt EEI executes beyond the RV64IMAC row compiler.
//!
//! | parcel | Jolt | here |
//! |---|---|---|
//! | 0x73 ECALL, EBREAK, MRET (exact words) | M-mode trap entry / halt / trap return | [`Ext::Ecall`], [`Ext::Ebreak`], [`Ext::Mret`] |
//! | 0x73 funct3 1, 2 on mstatus, mtvec, mscratch, mepc, mcause, mtval | CSRRW, CSRRS | [`Ext::Csr`] |
//! | 0x2F (funct3 2, 3; the 11 funct5; LR with rs2 = 0) | RV64A | [`Ext::Amo`] |
//! | 0x5B funct3 0, funct7 0..3 | AdviceLB/LH/LW/LD (advice tape) | [`Ext::AdviceLoad`] |
//! | 0x5B funct3 0, funct7 5 | VirtualRev8W | [`Ext::Rev8W`] |
//! | 0x5B funct3 1 | VirtualAssertEQ (B format) | [`Ext::AssertEq`] |
//! | 0x5B funct3 2, rd = 0 | VirtualHostIO | [`Ext::HostIo`] |
//! | 0x0B, 0x2B | INLINE (registered by key) | [`Ext::Inline`] |
//! | anything else | decode failure (the tracer panics when it fetches it) | [`Ext::Illegal`] |
//!
//! A compressed parcel is expanded first (Jolt's `uncompress_instruction`; binary-jolt's [`crate::rom::rvc`] agrees
//! on every legal parcel), so C.EBREAK is EBREAK.

use crate::rom::atomic::AInst;
use crate::rom::rvc;

/// The six CSRs Jolt models (`is_supported_csr`), in the order of their virtual registers x34..x39.
pub const CSRS: [(u16, &str); 6] =
    [(0x305, "mtvec"), (0x340, "mscratch"), (0x341, "mepc"), (0x342, "mcause"), (0x343, "mtval"), (0x300, "mstatus")];
pub const MTVEC: usize = 0;
pub const MEPC: usize = 2;
pub const MCAUSE: usize = 3;
pub const MTVAL: usize = 4;
pub const MSTATUS: usize = 5;

/// One Jolt instruction beyond the RV64IMAC rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ext {
    Ecall,
    Ebreak,
    Mret,
    /// CSRRW (`set` = false) or CSRRS (`set` = true) on CSR index `csr` of [`CSRS`].
    Csr { set: bool, csr: usize, rd: u8, rs1: u8 },
    Amo(AInst),
    /// AdviceLB/LH/LW/LD: `bytes` from the advice tape, sign-extended.
    AdviceLoad { rd: u8, bytes: u8 },
    Rev8W { rd: u8, rs1: u8 },
    AssertEq { rs1: u8, rs2: u8, imm: i64 },
    HostIo,
    Inline { word: u32, rs1: u8, rs2: u8, rs3: u8 },
    Illegal { word: u32, why: &'static str },
}

/// The census class of an instruction word, in the reference harness's spelling (`None`: RV64IMC).
pub fn class(word: u32) -> Option<String> {
    if word & 3 != 3 {
        return None;
    }
    let (op, f3, f7) = (word & 0x7f, (word >> 12) & 7, word >> 25);
    Some(match op {
        0x0b | 0x2b => format!("inline {op:#04x}/{f3}/{f7:#04x}"),
        0x5b => match (f3, f7) {
            (0, 0) => "custom AdviceLB".into(),
            (0, 1) => "custom AdviceLH".into(),
            (0, 2) => "custom AdviceLW".into(),
            (0, 3) => "custom AdviceLD".into(),
            (0, 5) => "custom VirtualRev8W".into(),
            (1, _) => "custom VirtualAssertEQ".into(),
            (2, _) => "custom VirtualHostIO".into(),
            _ => format!("custom {f3}/{f7:#04x}"),
        },
        0x73 => match (word, f3) {
            (0x0000_0073, _) => "system ECALL".into(),
            (0x0010_0073, _) => "system EBREAK".into(),
            (0x3020_0073, _) => "system MRET".into(),
            (_, 1) => format!("system CSRRW {:#05x}", word >> 20),
            (_, 2) => format!("system CSRRS {:#05x}", word >> 20),
            _ => format!("system {word:#010x}"),
        },
        0x0f => "fence".into(),
        0x2f => "amo".into(),
        _ => return None,
    })
}

/// The 32-bit instruction of a parcel at its PC: `parcel` alone if compressed (expanded; an illegal compressed
/// parcel gives `None`), else `parcel | next << 16`.
pub fn instruction(parcel: u16, next: u16) -> Option<u32> {
    if rvc::is_compressed(parcel) {
        rvc::expand_rvc(parcel)
    } else {
        Some(parcel as u32 | (next as u32) << 16)
    }
}

/// Jolt's decode of a 32-bit instruction (already expanded) the RV64IMAC compiler made a `strap` row.
pub fn decode(w: u32) -> Ext {
    let (op, f3, f7) = (w & 0x7f, (w >> 12) & 7, w >> 25);
    let (rd, rs1, rs2) = (((w >> 7) & 31) as u8, ((w >> 15) & 31) as u8, ((w >> 20) & 31) as u8);
    let illegal = |why| Ext::Illegal { word: w, why };
    match op {
        0x73 => match (w, f3) {
            (0x0000_0073, _) => Ext::Ecall,
            (0x0010_0073, _) => Ext::Ebreak,
            (0x3020_0073, _) => Ext::Mret,
            (_, 1 | 2) => match CSRS.iter().position(|&(a, _)| a as u32 == w >> 20) {
                Some(csr) => Ext::Csr { set: f3 == 2, csr, rd, rs1 },
                None => illegal("Unsupported CSR"),
            },
            _ => illegal("Unsupported SYSTEM instruction"),
        },
        0x2f => AInst::decode(w).map_or(illegal("Invalid atomic memory operation"), Ext::Amo),
        0x5b => match f3 {
            0 => match f7 {
                0..=3 => Ext::AdviceLoad { rd, bytes: 1 << f7 },
                5 => Ext::Rev8W { rd, rs1 },
                _ => illegal("Invalid funct7 for virtual R-type instruction"),
            },
            1 => {
                // FormatB: imm[12|10:5] = w[31|30:25], imm[11] = w[7], imm[4:1] = w[11:8].
                let r = w as u64;
                let imm = ((r >> 31) << 12) | (((r >> 7) & 1) << 11) | (((r >> 25) & 0x3f) << 5) | (((r >> 8) & 0xf) << 1);
                Ext::AssertEq { rs1, rs2, imm: ((imm << 51) as i64) >> 51 }
            }
            2 if rd == 0 => Ext::HostIo,
            2 => illegal("Invalid VirtualHostIO rd"),
            _ => illegal("Invalid custom/virtual instruction"),
        },
        0x0b | 0x2b => Ext::Inline { word: w, rs1, rs2, rs3: rd },
        _ => {
            let _ = f7;
            illegal("Unknown or invalid instruction")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jolt_extension_words_decode() {
        assert_eq!(decode(0x0000_0073), Ext::Ecall);
        assert_eq!(decode(0x0010_0073), Ext::Ebreak);
        assert_eq!(decode(0x3020_0073), Ext::Mret);
        // csrw mepc, t0; csrrw tp, mscratch, tp (from the guests' trap runtime).
        assert_eq!(decode(0x3412_9073), Ext::Csr { set: false, csr: MEPC, rd: 0, rs1: 5 });
        assert_eq!(decode(0x3402_1273), Ext::Csr { set: false, csr: 1, rd: 4, rs1: 4 });
        // csrr a0, mstatus = csrrs a0, mstatus, x0.
        assert_eq!(decode(0x3000_2573), Ext::Csr { set: true, csr: MSTATUS, rd: 10, rs1: 0 });
        // satp is not modelled; CSRRC is not decoded.
        assert!(matches!(decode((0x180 << 20) | (2 << 12) | (5 << 7) | 0x73), Ext::Illegal { .. }));
        assert!(matches!(decode((0x300 << 20) | (3 << 12) | (5 << 7) | 0x73), Ext::Illegal { .. }));
        // 0x5B: REV8W x10, x11; AssertEQ with imm 0 and with imm -2; HostIO; advice loads.
        assert_eq!(decode(0x0a05_855b), Ext::Rev8W { rd: 10, rs1: 11 });
        // check_advice_eq (`.insn b 0x5B, 1, a0, a1, .`) and spoil_proof (`. + 2`, the guests' 0x00b5115b).
        assert_eq!(decode(0x00b5_105b), Ext::AssertEq { rs1: 10, rs2: 11, imm: 0 });
        assert_eq!(decode(0x00b5_115b), Ext::AssertEq { rs1: 10, rs2: 11, imm: 2 });
        assert_eq!(decode(0xfeb5_1fdb), Ext::AssertEq { rs1: 10, rs2: 11, imm: -2 });
        assert_eq!(decode(0x0000_205b), Ext::HostIo);
        assert!(matches!(decode(0x0000_2a5b), Ext::Illegal { .. }));
        assert_eq!(decode(0x0600_055b), Ext::AdviceLoad { rd: 10, bytes: 8 });
        // A keccak absorb-permute inline.
        assert_eq!(decode(0x0335_900b), Ext::Inline { word: 0x0335_900b, rs1: 11, rs2: 19, rs3: 0 });
        assert_eq!(class(0x0335_900b).as_deref(), Some("inline 0x0b/1/0x01"));
        assert!(matches!(decode(0x0000_0007), Ext::Illegal { .. }));
    }
}
