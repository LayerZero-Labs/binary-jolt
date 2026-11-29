//! Independent RV64IMAC reference for the M0 tests (docs/rv64imac-plan.md §6 items 1, 2, 4).
//!
//! Written from the unprivileged ISA (20240411) without the crate's decoders:
//! - [`decode16`]: a table decoder for the 33 Zca instructions (riscv-opcodes style mask/match
//!   rows, immediates scattered with the manual's `imm[5:4|9:6|2|3]` notation, the reserved and
//!   HINT conditions of the RVC listings);
//! - [`decode32`]: RV64I, M and A by opcode/funct fields;
//! - [`Ref`]: a byte-addressed interpreter of the binary-jolt EEI with IALIGN = 16 (traps halt with
//!   cause 2 illegal, 3 EBREAK, 4 misaligned load or LR, 6 misaligned store, AMO or SC, 8 ECALL; a
//!   successor PC at or above 2^16 and a RAM word index at or above 2^L are unsatisfiable), with
//!   the reservation of the last LR under a selectable [`Policy`] ([`Policy::Granule8`], Sail's
//!   rule, is the one binary-jolt implements; the others are kept as Q1 evidence).
#![allow(dead_code)]

use binary_jolt::exec::{Init, Machine, Unsat};
use binary_jolt::rom::Rom;

/// Bits of `x` named by `spec` (e.g. "5:4|9:6|2|3"), read from instruction bit `top` downwards:
/// the manual's notation for scattered immediates.
pub fn scatter(x: u32, spec: &str, top: u32) -> u64 {
    let mut out = 0u64;
    let mut bit = top as i32;
    for part in spec.split('|') {
        let (hi, lo) = match part.split_once(':') {
            Some((h, l)) => (h.parse::<i32>().unwrap(), l.parse::<i32>().unwrap()),
            None => (part.parse().unwrap(), part.parse().unwrap()),
        };
        for imm_bit in (lo..=hi).rev() {
            out |= (((x >> bit) & 1) as u64) << imm_bit;
            bit -= 1;
        }
    }
    out
}

/// Instruction bits from an immediate and the manual's field notation (inverse of `scatter`).
pub fn place(imm: u64, spec: &str, top: u32) -> u32 {
    let mut out = 0u32;
    let mut bit = top as i32;
    for part in spec.split('|') {
        let (hi, lo) = match part.split_once(':') {
            Some((h, l)) => (h.parse::<u32>().unwrap(), l.parse::<u32>().unwrap()),
            None => (part.parse().unwrap(), part.parse().unwrap()),
        };
        for b in (lo..=hi).rev() {
            out |= (((imm >> b) & 1) as u32) << bit;
            bit -= 1;
        }
    }
    out
}

/// Compressed encoders for the generator (formats of the RVC listings).
pub mod c {
    use super::place;
    pub fn ci(f3: u32, q: u32, rd: u32, imm: i64, hi: &str, lo: &str) -> u16 {
        ((f3 << 13) | place(imm as u64, hi, 12) | (rd << 7) | place(imm as u64, lo, 6) | q) as u16
    }
    pub fn addi(rd: u32, imm: i64) -> u16 {
        ci(0, 1, rd, imm, "5", "4:0")
    }
    pub fn li(rd: u32, imm: i64) -> u16 {
        ci(2, 1, rd, imm, "5", "4:0")
    }
    pub fn addiw(rd: u32, imm: i64) -> u16 {
        ci(1, 1, rd, imm, "5", "4:0")
    }
    pub fn lui(rd: u32, nzimm: i64) -> u16 {
        ci(3, 1, rd, nzimm << 12, "17", "16:12")
    }
    pub fn addi16sp(imm: i64) -> u16 {
        ci(3, 1, 2, imm, "9", "4|6|8:7|5")
    }
    pub fn slli(rd: u32, sh: i64) -> u16 {
        ci(0, 2, rd, sh, "5", "4:0")
    }
    pub fn lwsp(rd: u32, off: i64) -> u16 {
        ci(2, 2, rd, off, "5", "4:2|7:6")
    }
    pub fn ldsp(rd: u32, off: i64) -> u16 {
        ci(3, 2, rd, off, "5", "4:3|8:6")
    }
    pub fn swsp(rs2: u32, off: i64) -> u16 {
        ((6 << 13) | place(off as u64, "5:2|7:6", 12) | (rs2 << 2) | 2) as u16
    }
    pub fn sdsp(rs2: u32, off: i64) -> u16 {
        ((7 << 13) | place(off as u64, "5:3|8:6", 12) | (rs2 << 2) | 2) as u16
    }
    pub fn addi4spn(rdp: u32, imm: i64) -> u16 {
        (place(imm as u64, "5:4|9:6|2|3", 12) | ((rdp - 8) << 2)) as u16
    }
    /// C.LW/C.LD/C.SW/C.SD (funct3 2, 3, 6, 7).
    pub fn mem(f3: u32, r_lo: u32, rs1p: u32, off: i64) -> u16 {
        let lo = if f3 & 1 == 0 { "2|6" } else { "7:6" };
        ((f3 << 13) | place(off as u64, "5:3", 12) | ((rs1p - 8) << 7) | place(off as u64, lo, 6) | ((r_lo - 8) << 2)) as u16
    }
    /// C.SRLI 0, C.SRAI 1, C.ANDI 2.
    pub fn cb_alu(f2: u32, rdp: u32, imm: i64) -> u16 {
        ((4 << 13) | place(imm as u64, "5", 12) | (f2 << 10) | ((rdp - 8) << 7) | place(imm as u64, "4:0", 6) | 1) as u16
    }
    /// C.SUB..C.AND (w = 0, f = 0..3), C.SUBW, C.ADDW (w = 1, f = 0, 1).
    pub fn ca(w: u32, f: u32, rdp: u32, rs2p: u32) -> u16 {
        (0x8c01 | (w << 12) | ((rdp - 8) << 7) | (f << 5) | ((rs2p - 8) << 2)) as u16
    }
    pub fn j(off: i64) -> u16 {
        ((5 << 13) | place(off as u64, "11|4|9:8|10|6|7|3:1|5", 12) | 1) as u16
    }
    pub fn bz(ne: bool, rs1p: u32, off: i64) -> u16 {
        (((6 + ne as u32) << 13) | place(off as u64, "8|4:3", 12) | ((rs1p - 8) << 7) | place(off as u64, "7:6|2:1|5", 6) | 1) as u16
    }
    pub fn cr(bit12: u32, rd: u32, rs2: u32) -> u16 {
        ((4 << 13) | (bit12 << 12) | (rd << 7) | (rs2 << 2) | 2) as u16
    }
    pub const EBREAK: u16 = 0x9002;
    pub const NOP: u16 = 0x0001;
}

pub fn sext(v: u64, bits: u32) -> u64 {
    if bits == 64 {
        return v;
    }
    let m = 1u64 << (bits - 1);
    ((v & ((1 << bits) - 1)) ^ m).wrapping_sub(m)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alu {
    Add, Sub, Sll, Slt, Sltu, Xor, Srl, Sra, Or, And,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MulDiv {
    Mul, Mulh, Mulhsu, Mulhu, Div, Divu, Rem, Remu, Mulw, Divw, Divuw, Remw, Remuw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Amo {
    Swap, Add, Xor, And, Or, Min, Max, Minu, Maxu,
}

/// One architectural operation (compressed parcels decode to the operation of their expansion).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inst {
    Lui { rd: u32, imm: u64 },
    Auipc { rd: u32, imm: u64 },
    Jal { rd: u32, off: u64 },
    Jalr { rd: u32, rs1: u32, imm: u64 },
    /// funct3 of the branch (0 BEQ, 1 BNE, 4 BLT, 5 BGE, 6 BLTU, 7 BGEU).
    Branch { f3: u32, rs1: u32, rs2: u32, off: u64 },
    Load { bytes: u32, signed: bool, rd: u32, rs1: u32, imm: u64 },
    Store { bytes: u32, rs1: u32, rs2: u32, imm: u64 },
    OpImm { op: Alu, word: bool, rd: u32, rs1: u32, imm: u64 },
    Op { op: Alu, word: bool, rd: u32, rs1: u32, rs2: u32 },
    M { op: MulDiv, rd: u32, rs1: u32, rs2: u32 },
    Amo { op: Amo, wide: bool, rd: u32, rs1: u32, rs2: u32 },
    Lr { wide: bool, rd: u32, rs1: u32 },
    Sc { wide: bool, rd: u32, rs1: u32, rs2: u32 },
    Fence,
    Ecall,
    Ebreak,
    Illegal,
}

fn f(x: u32, hi: u32, lo: u32) -> u32 {
    (x >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

/// RV64I + M + A, by major opcode.
pub fn decode32(x: u32) -> Inst {
    use Inst::*;
    let (rd, rs1, rs2) = (f(x, 11, 7), f(x, 19, 15), f(x, 24, 20));
    let (f3, f7) = (f(x, 14, 12), f(x, 31, 25));
    let imm_i = sext(f(x, 31, 20) as u64, 12);
    let imm_s = sext(scatter(x, "11:5", 31) | scatter(x, "4:0", 11), 12);
    let imm_b = sext(scatter(x, "12|10:5", 31) | scatter(x, "4:1|11", 11), 13);
    let imm_u = sext((f(x, 31, 12) as u64) << 12, 32);
    let imm_j = sext(scatter(x, "20|10:1|11|19:12", 31), 21);
    match f(x, 6, 0) {
        0b0110111 => Lui { rd, imm: imm_u },
        0b0010111 => Auipc { rd, imm: imm_u },
        0b1101111 => Jal { rd, off: imm_j },
        0b1100111 if f3 == 0 => Jalr { rd, rs1, imm: imm_i },
        0b1100011 if !matches!(f3, 2 | 3) => Branch { f3, rs1, rs2, off: imm_b },
        0b0000011 if f3 != 7 => Load { bytes: 1 << (f3 & 3), signed: f3 < 4, rd, rs1, imm: imm_i },
        0b0100011 if f3 < 4 => Store { bytes: 1 << f3, rs1, rs2, imm: imm_s },
        0b0010011 => {
            let shamt = f(x, 25, 20) as u64;
            let op = match (f3, f(x, 31, 26)) {
                (0, _) => Alu::Add,
                (2, _) => Alu::Slt,
                (3, _) => Alu::Sltu,
                (4, _) => Alu::Xor,
                (6, _) => Alu::Or,
                (7, _) => Alu::And,
                (1, 0) => Alu::Sll,
                (5, 0) => Alu::Srl,
                (5, 0b010000) => Alu::Sra,
                _ => return Illegal,
            };
            let imm = if matches!(op, Alu::Sll | Alu::Srl | Alu::Sra) { shamt } else { imm_i };
            OpImm { op, word: false, rd, rs1, imm }
        }
        0b0011011 => {
            let shamt = f(x, 24, 20) as u64;
            match (f3, f7) {
                (0, _) => OpImm { op: Alu::Add, word: true, rd, rs1, imm: imm_i },
                (1, 0) => OpImm { op: Alu::Sll, word: true, rd, rs1, imm: shamt },
                (5, 0) => OpImm { op: Alu::Srl, word: true, rd, rs1, imm: shamt },
                (5, 0b0100000) => OpImm { op: Alu::Sra, word: true, rd, rs1, imm: shamt },
                _ => Illegal,
            }
        }
        0b0110011 if f7 == 1 => {
            let op = [MulDiv::Mul, MulDiv::Mulh, MulDiv::Mulhsu, MulDiv::Mulhu, MulDiv::Div, MulDiv::Divu, MulDiv::Rem, MulDiv::Remu][f3 as usize];
            M { op, rd, rs1, rs2 }
        }
        0b0110011 => {
            let op = match (f3, f7) {
                (0, 0) => Alu::Add,
                (0, 0b0100000) => Alu::Sub,
                (1, 0) => Alu::Sll,
                (2, 0) => Alu::Slt,
                (3, 0) => Alu::Sltu,
                (4, 0) => Alu::Xor,
                (5, 0) => Alu::Srl,
                (5, 0b0100000) => Alu::Sra,
                (6, 0) => Alu::Or,
                (7, 0) => Alu::And,
                _ => return Illegal,
            };
            Op { op, word: false, rd, rs1, rs2 }
        }
        0b0111011 if f7 == 1 => match f3 {
            0 => M { op: MulDiv::Mulw, rd, rs1, rs2 },
            4 => M { op: MulDiv::Divw, rd, rs1, rs2 },
            5 => M { op: MulDiv::Divuw, rd, rs1, rs2 },
            6 => M { op: MulDiv::Remw, rd, rs1, rs2 },
            7 => M { op: MulDiv::Remuw, rd, rs1, rs2 },
            _ => Illegal,
        },
        0b0111011 => {
            let op = match (f3, f7) {
                (0, 0) => Alu::Add,
                (0, 0b0100000) => Alu::Sub,
                (1, 0) => Alu::Sll,
                (5, 0) => Alu::Srl,
                (5, 0b0100000) => Alu::Sra,
                _ => return Illegal,
            };
            Op { op, word: true, rd, rs1, rs2 }
        }
        0b0101111 if f3 == 2 || f3 == 3 => {
            let wide = f3 == 3;
            match f(x, 31, 27) {
                0b00010 if rs2 == 0 => Lr { wide, rd, rs1 },
                0b00011 => Sc { wide, rd, rs1, rs2 },
                f5 => {
                    let op = match f5 {
                        0b00001 => self::Amo::Swap,
                        0b00000 => self::Amo::Add,
                        0b00100 => self::Amo::Xor,
                        0b01100 => self::Amo::And,
                        0b01000 => self::Amo::Or,
                        0b10000 => self::Amo::Min,
                        0b10100 => self::Amo::Max,
                        0b11000 => self::Amo::Minu,
                        0b11100 => self::Amo::Maxu,
                        _ => return Illegal,
                    };
                    Amo { op, wide, rd, rs1, rs2 }
                }
            }
        }
        0b0001111 if f3 == 0 => Fence,
        0b1110011 if x == 0x0000_0073 => Ecall,
        0b1110011 if x == 0x0010_0073 => Ebreak,
        _ => Illegal,
    }
}

/// Formats of the RVC listings (operands only; the immediate comes from the row's spec).
#[derive(Clone, Copy)]
enum Fmt {
    /// rd' = bits 4:2, nzuimm at bits 12:5.
    Ciw,
    /// rs1' = bits 9:7, rd'/rs2' = bits 4:2, imm in bits 12:10 and 6:5.
    ClCs,
    /// rd/rs1 = bits 11:7, imm[5] = bit 12, rest in bits 6:2.
    Ci,
    /// rd'/rs1' = bits 9:7 with imm[5] = bit 12, imm in bits 6:2.
    Cb,
    /// rd'/rs1' = bits 9:7, rs2' = bits 4:2.
    Ca,
    /// rs2 = bits 6:2, imm at bits 12:7.
    Css,
    /// rd/rs1 = bits 11:7, rs2 = bits 6:2.
    Cr,
    /// offset at bits 12:2.
    Cj,
}

/// One row of the table: name, mask, match, format, immediate spec (lo part spec for split
/// formats after a ';'), and the operation built from the decoded operands; `None` marks a
/// reserved code point, `Some((inst, hint))` a legal one.
struct Row {
    name: &'static str,
    mask: u16,
    value: u16,
    fmt: Fmt,
    imm: &'static str,
    build: fn(&Ops) -> Option<(Inst, bool)>,
}

/// Operands of a parcel under a format.
pub struct Ops {
    pub rd: u32,
    pub rs1: u32,
    pub rs2: u32,
    /// The immediate, unsigned (as scattered).
    pub u: u64,
    /// Its width for sign extension.
    pub width: u32,
}

impl Ops {
    fn s(&self) -> u64 {
        sext(self.u, self.width)
    }
}

const fn row(name: &'static str, mask: u16, value: u16, fmt: Fmt, imm: &'static str, build: fn(&Ops) -> Option<(Inst, bool)>) -> Row {
    Row { name, mask, value, fmt, imm, build }
}

fn legal(i: Inst) -> Option<(Inst, bool)> {
    Some((i, false))
}

fn maybe_hint(i: Inst, hint: bool) -> Option<(Inst, bool)> {
    Some((i, hint))
}

/// The RV64 Zca table (riscv-opcodes rv_c / rv64_c rows; overlapping rows are told apart by the
/// listings' conditions in `build`, first match wins).
const TABLE: [Row; 33] = [
    row("C.ADDI4SPN", 0xe003, 0x0000, Fmt::Ciw, "5:4|9:6|2|3", |o| {
        (o.u != 0).then_some((Inst::OpImm { op: Alu::Add, word: false, rd: o.rd, rs1: 2, imm: o.u }, false))
    }),
    row("C.LW", 0xe003, 0x4000, Fmt::ClCs, "5:3;2|6", |o| legal(Inst::Load { bytes: 4, signed: true, rd: o.rd, rs1: o.rs1, imm: o.u })),
    row("C.LD", 0xe003, 0x6000, Fmt::ClCs, "5:3;7:6", |o| legal(Inst::Load { bytes: 8, signed: true, rd: o.rd, rs1: o.rs1, imm: o.u })),
    row("C.SW", 0xe003, 0xc000, Fmt::ClCs, "5:3;2|6", |o| legal(Inst::Store { bytes: 4, rs1: o.rs1, rs2: o.rs2, imm: o.u })),
    row("C.SD", 0xe003, 0xe000, Fmt::ClCs, "5:3;7:6", |o| legal(Inst::Store { bytes: 8, rs1: o.rs1, rs2: o.rs2, imm: o.u })),
    row("C.NOP", 0xef83, 0x0001, Fmt::Ci, "5;4:0", |o| maybe_hint(Inst::OpImm { op: Alu::Add, word: false, rd: 0, rs1: 0, imm: o.s() }, o.u != 0)),
    row("C.ADDI", 0xe003, 0x0001, Fmt::Ci, "5;4:0", |o| maybe_hint(Inst::OpImm { op: Alu::Add, word: false, rd: o.rd, rs1: o.rd, imm: o.s() }, o.u == 0)),
    row("C.ADDIW", 0xe003, 0x2001, Fmt::Ci, "5;4:0", |o| (o.rd != 0).then_some((Inst::OpImm { op: Alu::Add, word: true, rd: o.rd, rs1: o.rd, imm: o.s() }, false))),
    row("C.LI", 0xe003, 0x4001, Fmt::Ci, "5;4:0", |o| maybe_hint(Inst::OpImm { op: Alu::Add, word: false, rd: o.rd, rs1: 0, imm: o.s() }, o.rd == 0)),
    row("C.ADDI16SP", 0xef83, 0x6101, Fmt::Ci, "9;4|6|8:7|5", |o| (o.u != 0).then_some((Inst::OpImm { op: Alu::Add, word: false, rd: 2, rs1: 2, imm: o.s() }, false))),
    row("C.LUI", 0xe003, 0x6001, Fmt::Ci, "17;16:12", |o| (o.u != 0).then_some((Inst::Lui { rd: o.rd, imm: o.s() }, o.rd == 0))),
    row("C.SRLI", 0xec03, 0x8001, Fmt::Cb, "5;4:0", |o| maybe_hint(Inst::OpImm { op: Alu::Srl, word: false, rd: o.rd, rs1: o.rd, imm: o.u }, o.u == 0)),
    row("C.SRAI", 0xec03, 0x8401, Fmt::Cb, "5;4:0", |o| maybe_hint(Inst::OpImm { op: Alu::Sra, word: false, rd: o.rd, rs1: o.rd, imm: o.u }, o.u == 0)),
    row("C.ANDI", 0xec03, 0x8801, Fmt::Cb, "5;4:0", |o| legal(Inst::OpImm { op: Alu::And, word: false, rd: o.rd, rs1: o.rd, imm: o.s() })),
    row("C.SUB", 0xfc63, 0x8c01, Fmt::Ca, "", |o| legal(Inst::Op { op: Alu::Sub, word: false, rd: o.rd, rs1: o.rd, rs2: o.rs2 })),
    row("C.XOR", 0xfc63, 0x8c21, Fmt::Ca, "", |o| legal(Inst::Op { op: Alu::Xor, word: false, rd: o.rd, rs1: o.rd, rs2: o.rs2 })),
    row("C.OR", 0xfc63, 0x8c41, Fmt::Ca, "", |o| legal(Inst::Op { op: Alu::Or, word: false, rd: o.rd, rs1: o.rd, rs2: o.rs2 })),
    row("C.AND", 0xfc63, 0x8c61, Fmt::Ca, "", |o| legal(Inst::Op { op: Alu::And, word: false, rd: o.rd, rs1: o.rd, rs2: o.rs2 })),
    row("C.SUBW", 0xfc63, 0x9c01, Fmt::Ca, "", |o| legal(Inst::Op { op: Alu::Sub, word: true, rd: o.rd, rs1: o.rd, rs2: o.rs2 })),
    row("C.ADDW", 0xfc63, 0x9c21, Fmt::Ca, "", |o| legal(Inst::Op { op: Alu::Add, word: true, rd: o.rd, rs1: o.rd, rs2: o.rs2 })),
    row("C.J", 0xe003, 0xa001, Fmt::Cj, "11|4|9:8|10|6|7|3:1|5", |o| legal(Inst::Jal { rd: 0, off: o.s() })),
    row("C.BEQZ", 0xe003, 0xc001, Fmt::Cb, "8|4:3;7:6|2:1|5", |o| legal(Inst::Branch { f3: 0, rs1: o.rd, rs2: 0, off: o.s() })),
    row("C.BNEZ", 0xe003, 0xe001, Fmt::Cb, "8|4:3;7:6|2:1|5", |o| legal(Inst::Branch { f3: 1, rs1: o.rd, rs2: 0, off: o.s() })),
    row("C.SLLI", 0xe003, 0x0002, Fmt::Ci, "5;4:0", |o| maybe_hint(Inst::OpImm { op: Alu::Sll, word: false, rd: o.rd, rs1: o.rd, imm: o.u }, o.rd == 0 || o.u == 0)),
    row("C.LWSP", 0xe003, 0x4002, Fmt::Ci, "5;4:2|7:6", |o| (o.rd != 0).then_some((Inst::Load { bytes: 4, signed: true, rd: o.rd, rs1: 2, imm: o.u }, false))),
    row("C.LDSP", 0xe003, 0x6002, Fmt::Ci, "5;4:3|8:6", |o| (o.rd != 0).then_some((Inst::Load { bytes: 8, signed: true, rd: o.rd, rs1: 2, imm: o.u }, false))),
    row("C.JR", 0xf07f, 0x8002, Fmt::Cr, "", |o| (o.rd != 0).then_some((Inst::Jalr { rd: 0, rs1: o.rd, imm: 0 }, false))),
    row("C.MV", 0xf003, 0x8002, Fmt::Cr, "", |o| maybe_hint(Inst::Op { op: Alu::Add, word: false, rd: o.rd, rs1: 0, rs2: o.rs2 }, o.rd == 0)),
    row("C.EBREAK", 0xffff, 0x9002, Fmt::Cr, "", |_| legal(Inst::Ebreak)),
    row("C.JALR", 0xf07f, 0x9002, Fmt::Cr, "", |o| legal(Inst::Jalr { rd: 1, rs1: o.rd, imm: 0 })),
    row("C.ADD", 0xf003, 0x9002, Fmt::Cr, "", |o| maybe_hint(Inst::Op { op: Alu::Add, word: false, rd: o.rd, rs1: o.rd, rs2: o.rs2 }, o.rd == 0)),
    row("C.SWSP", 0xe003, 0xc002, Fmt::Css, "5:2|7:6", |o| legal(Inst::Store { bytes: 4, rs1: 2, rs2: o.rs2, imm: o.u })),
    row("C.SDSP", 0xe003, 0xe002, Fmt::Css, "5:3|8:6", |o| legal(Inst::Store { bytes: 8, rs1: 2, rs2: o.rs2, imm: o.u })),
];

/// A decoded compressed parcel: (mnemonic, operation, HINT).
pub fn decode16(h: u16) -> Option<(&'static str, Inst, bool)> {
    let x = h as u32;
    // The first row whose mask/match fits names the parcel; C.JR/C.MV and C.EBREAK/C.JALR/C.ADD
    // overlap: C.JR and C.JALR need rs2 = 0 (mask 0xf07f), C.EBREAK all of rd/rs2 = 0.
    let r = TABLE.iter().find(|r| h & r.mask == r.value)?;
    let p3 = |lo: u32| f(x, lo + 2, lo) + 8;
    let (hi, lo) = r.imm.split_once(';').unwrap_or((r.imm, ""));
    let (rd, rs1, rs2, u) = match r.fmt {
        Fmt::Ciw => (p3(2), 0, 0, scatter(x, hi, 12)),
        Fmt::ClCs => (p3(2), p3(7), p3(2), scatter(x, hi, 12) | scatter(x, lo, 6)),
        Fmt::Ci => (f(x, 11, 7), f(x, 11, 7), 0, scatter(x, hi, 12) | scatter(x, lo, 6)),
        Fmt::Cb => (p3(7), p3(7), 0, scatter(x, hi, 12) | scatter(x, lo, 6)),
        Fmt::Ca => (p3(7), p3(7), p3(2), 0),
        Fmt::Css => (0, 2, f(x, 6, 2), scatter(x, hi, 12)),
        Fmt::Cr => (f(x, 11, 7), f(x, 11, 7), f(x, 6, 2), 0),
        Fmt::Cj => (0, 0, 0, scatter(x, hi, 12)),
    };
    // Sign-extension width: one past the immediate's top bit.
    let width = hi.split(['|', ':']).filter_map(|t| t.parse::<u32>().ok()).max().map_or(1, |m| m + 1);
    // C.NOP's row matches only rd = x0 and C.ADDI16SP's only rd = x2 (their masks cover rd), so
    // C.ADDI and C.LUI see the other rd values.
    let ops = Ops { rd, rs1, rs2, u, width };
    let (inst, hint) = (r.build)(&ops)?;
    Some((r.name, inst, hint))
}

/// Canonical 32-bit encoding of an operation (the expansion a compressed parcel names).
pub fn encode(i: &Inst) -> u32 {
    let r = |f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32, opc: u32| (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
    let it = |imm: u64, rs1: u32, f3: u32, rd: u32, opc: u32| (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
    let st = |imm: u64, rs2: u32, rs1: u32, f3: u32| {
        let i = imm as u32;
        (((i >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((i & 31) << 7) | 0x23
    };
    match *i {
        Inst::Lui { rd, imm } => ((imm as u32) & 0xffff_f000) | (rd << 7) | 0x37,
        Inst::Auipc { rd, imm } => ((imm as u32) & 0xffff_f000) | (rd << 7) | 0x17,
        Inst::Jal { rd, off } => {
            let o = off as u32;
            (((o >> 20) & 1) << 31) | (((o >> 1) & 0x3ff) << 21) | (((o >> 11) & 1) << 20) | (((o >> 12) & 0xff) << 12) | (rd << 7) | 0x6f
        }
        Inst::Jalr { rd, rs1, imm } => it(imm, rs1, 0, rd, 0x67),
        Inst::Branch { f3, rs1, rs2, off } => {
            let o = off as u32;
            (((o >> 12) & 1) << 31) | (((o >> 5) & 0x3f) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (((o >> 1) & 15) << 8) | (((o >> 11) & 1) << 7) | 0x63
        }
        Inst::Load { bytes, signed, rd, rs1, imm } => {
            let f3 = bytes.trailing_zeros() | if signed { 0 } else { 4 };
            it(imm, rs1, f3, rd, 0x03)
        }
        Inst::Store { bytes, rs1, rs2, imm } => st(imm, rs2, rs1, bytes.trailing_zeros()),
        Inst::OpImm { op, word, rd, rs1, imm } => {
            let opc = if word { 0x1b } else { 0x13 };
            match op {
                Alu::Add => it(imm, rs1, 0, rd, opc),
                Alu::Slt => it(imm, rs1, 2, rd, opc),
                Alu::Sltu => it(imm, rs1, 3, rd, opc),
                Alu::Xor => it(imm, rs1, 4, rd, opc),
                Alu::Or => it(imm, rs1, 6, rd, opc),
                Alu::And => it(imm, rs1, 7, rd, opc),
                Alu::Sll => it(imm, rs1, 1, rd, opc),
                Alu::Srl => it(imm, rs1, 5, rd, opc),
                Alu::Sra => it(imm | 0x400, rs1, 5, rd, opc),
                Alu::Sub => unreachable!(),
            }
        }
        Inst::Op { op, word, rd, rs1, rs2 } => {
            let opc = if word { 0x3b } else { 0x33 };
            let (f7, f3) = match op {
                Alu::Add => (0, 0),
                Alu::Sub => (32, 0),
                Alu::Sll => (0, 1),
                Alu::Slt => (0, 2),
                Alu::Sltu => (0, 3),
                Alu::Xor => (0, 4),
                Alu::Srl => (0, 5),
                Alu::Sra => (32, 5),
                Alu::Or => (0, 6),
                Alu::And => (0, 7),
            };
            r(f7, rs2, rs1, f3, rd, opc)
        }
        Inst::Ebreak => 0x0010_0073,
        Inst::Ecall => 0x73,
        Inst::Fence => 0x0ff0_000f,
        _ => unreachable!("not an expansion: {i:?}"),
    }
}

/// SC success rules (plan §3.3 Q1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// SC's bytes inside LR's bytes (the M0 ROM-compiler rule, replaced after M2).
    Containment,
    /// Exactly LR's address with LR's width at least SC's (Jolt's tracer, `reservation_covers`).
    ExactAddress,
    /// The aligned 8 bytes containing LR's address cover any SC inside them (sail-riscv 0.10 with
    /// `reservation_set_size_exp: 3`, which the ACT4 S2 signatures confirm): the rule binary-jolt
    /// implements (A mode 1).
    Granule8,
}

/// Why a step leaves the EEI (mirrors `exec::Unsat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Ram,
    Pc,
}

impl From<Unsat> for Bound {
    fn from(u: Unsat) -> Bound {
        match u {
            Unsat::RamOutsideLayout => Bound::Ram,
            Unsat::TransferOutsideImage => Bound::Pc,
        }
    }
}

/// The byte-level reference machine.
#[derive(Clone)]
pub struct Ref {
    pub pc: u64,
    pub x: [u64; 32],
    pub mem: Vec<u8>,
    pub code: Vec<u8>,
    pub halted: bool,
    pub cause: u8,
    /// (address, bytes) of the last LR, until an SC.
    pub reservation: Option<(u64, u64)>,
    pub policy: Policy,
    /// Executed instructions (the halting one included), and per mnemonic.
    pub retired: u64,
    pub counts: std::collections::BTreeMap<&'static str, u64>,
    /// Byte address of the last store (for lockstep memory checks).
    pub last_store: Option<u64>,
    /// (address, bytes, old value) of the current instruction's store, to undo it on a bound.
    undo: Option<(u64, u64, u64)>,
    /// PC of every executed instruction.
    pub pcs: Vec<u64>,
}

impl Ref {
    pub fn new(image: &[u32], init: &Init, log_ram_words: u32, policy: Policy) -> Ref {
        let mut code: Vec<u8> = image.iter().flat_map(|w| w.to_le_bytes()).collect();
        code.resize(1 << 16, 0);
        let mut mem = vec![0u8; 8 << log_ram_words];
        for &(k, v) in &init.memory {
            mem[8 * k as usize..][..8].copy_from_slice(&v.to_le_bytes());
        }
        Ref { pc: 0, x: init.registers, mem, code, halted: false, cause: 0, reservation: None, policy, retired: 0, counts: Default::default(), last_store: None, undo: None, pcs: Vec::new() }
    }

    pub fn word(&self, k: usize) -> u64 {
        u64::from_le_bytes(self.mem[8 * k..][..8].try_into().unwrap())
    }

    fn half(&self, pc: u64) -> u32 {
        if pc + 1 < self.code.len() as u64 { self.code[pc as usize] as u32 | (self.code[pc as usize + 1] as u32) << 8 } else { 0 }
    }

    /// The instruction at the PC, its length and mnemonic.
    pub fn fetch(&self) -> (Inst, u64, &'static str) {
        let lo = self.half(self.pc);
        if lo & 3 != 3 {
            return match decode16(lo as u16) {
                Some((name, i, _)) => (i, 2, name),
                None => (Inst::Illegal, 2, "C.ILLEGAL"),
            };
        }
        let raw = lo | self.half(self.pc + 2) << 16;
        let i = decode32(raw);
        (i, 4, name32(&i))
    }

    fn check(&self, addr: u64, bytes: u64) -> Result<(), Bound> {
        if (addr >> 3) >= (self.mem.len() as u64 >> 3) {
            return Err(Bound::Ram);
        }
        debug_assert!(addr % bytes == 0);
        Ok(())
    }

    fn load(&self, addr: u64, bytes: u64) -> u64 {
        let mut v = 0u64;
        for k in 0..bytes {
            v |= (self.mem[(addr + k) as usize] as u64) << (8 * k);
        }
        v
    }

    fn store(&mut self, addr: u64, bytes: u64, v: u64) {
        self.undo = Some((addr, bytes, self.load(addr, bytes)));
        for k in 0..bytes {
            self.mem[(addr + k) as usize] = (v >> (8 * k)) as u8;
        }
        self.last_store = Some(addr);
    }

    fn trap(&mut self, cause: u8) {
        self.halted = true;
        self.cause = cause;
    }

    fn covers(&self, addr: u64, bytes: u64) -> bool {
        let Some((a, n)) = self.reservation else { return false };
        match self.policy {
            Policy::Containment => a <= addr && addr + bytes <= a + n,
            Policy::ExactAddress => a == addr && n >= bytes,
            Policy::Granule8 => a & !7 == addr & !7,
        }
    }

    /// One instruction. On a bound violation the machine is unchanged.
    pub fn step(&mut self) -> Result<(), Bound> {
        if self.halted {
            return Ok(());
        }
        let (inst, len, name) = self.fetch();
        let at = self.pc;
        let saved = (self.x, self.reservation);
        self.last_store = None;
        self.undo = None;
        match self.exec(inst, len) {
            Ok(()) => {
                self.pcs.push(at);
                self.retired += 1;
                *self.counts.entry(name).or_default() += 1;
                Ok(())
            }
            Err(e) => {
                (self.x, self.reservation) = saved;
                if let Some((a, n, old)) = self.undo.take() {
                    self.store(a, n, old);
                }
                self.last_store = None;
                Err(e)
            }
        }
    }

    fn wr(&mut self, rd: u32, v: u64) {
        if rd != 0 {
            self.x[rd as usize] = v;
        }
    }

    fn exec(&mut self, inst: Inst, len: u64) -> Result<(), Bound> {
        let pc = self.pc;
        let x = self.x;
        let mut next = pc + len;
        let wr = |s: &mut Ref, rd: u32, v: u64| s.wr(rd, v);
        match inst {
            Inst::Illegal => {
                self.trap(2);
                return Ok(());
            }
            Inst::Ecall => {
                self.trap(8);
                return Ok(());
            }
            Inst::Ebreak => {
                self.trap(3);
                return Ok(());
            }
            Inst::Fence => {}
            Inst::Lui { rd, imm } => wr(self, rd, imm),
            Inst::Auipc { rd, imm } => wr(self, rd, pc.wrapping_add(imm)),
            Inst::Jal { rd, off } => {
                wr(self, rd, pc + len);
                next = pc.wrapping_add(off);
            }
            Inst::Jalr { rd, rs1, imm } => {
                let t = x[rs1 as usize].wrapping_add(imm) & !1;
                wr(self, rd, pc + len);
                next = t;
            }
            Inst::Branch { f3, rs1, rs2, off } => {
                let (a, b) = (x[rs1 as usize], x[rs2 as usize]);
                let take = match f3 {
                    0 => a == b,
                    1 => a != b,
                    4 => (a as i64) < (b as i64),
                    5 => (a as i64) >= (b as i64),
                    6 => a < b,
                    _ => a >= b,
                };
                if take {
                    next = pc.wrapping_add(off);
                }
            }
            Inst::Load { bytes, signed, rd, rs1, imm } => {
                let a = x[rs1 as usize].wrapping_add(imm);
                if a % bytes as u64 != 0 {
                    self.trap(4);
                    return Ok(());
                }
                self.check(a, bytes as u64)?;
                let v = self.load(a, bytes as u64);
                wr(self, rd, if signed { sext(v, 8 * bytes) } else { v });
            }
            Inst::Store { bytes, rs1, rs2, imm } => {
                let a = x[rs1 as usize].wrapping_add(imm);
                if a % bytes as u64 != 0 {
                    self.trap(6);
                    return Ok(());
                }
                self.check(a, bytes as u64)?;
                self.store(a, bytes as u64, x[rs2 as usize]);
            }
            Inst::OpImm { op, word, rd, rs1, imm } => wr(self, rd, alu(op, word, x[rs1 as usize], imm)),
            Inst::Op { op, word, rd, rs1, rs2 } => wr(self, rd, alu(op, word, x[rs1 as usize], x[rs2 as usize])),
            Inst::M { op, rd, rs1, rs2 } => wr(self, rd, muldiv(op, x[rs1 as usize], x[rs2 as usize])),
            Inst::Amo { op, wide, rd, rs1, rs2 } => {
                let (a, n) = (x[rs1 as usize], if wide { 8 } else { 4 });
                if a % n != 0 {
                    self.trap(6);
                    return Ok(());
                }
                self.check(a, n)?;
                let old = self.load(a, n);
                self.store(a, n, amo(op, wide, old, x[rs2 as usize]));
                wr(self, rd, sext(old, 8 * n as u32));
            }
            Inst::Lr { wide, rd, rs1 } => {
                let (a, n) = (x[rs1 as usize], if wide { 8 } else { 4 });
                if a % n != 0 {
                    self.trap(4);
                    return Ok(());
                }
                self.check(a, n)?;
                let v = self.load(a, n);
                self.reservation = Some((a, n));
                wr(self, rd, sext(v, 8 * n as u32));
            }
            Inst::Sc { wide, rd, rs1, rs2 } => {
                let (a, n) = (x[rs1 as usize], if wide { 8 } else { 4 });
                if a % n != 0 {
                    self.trap(6);
                    return Ok(());
                }
                self.check(a, n)?;
                let ok = self.covers(a, n);
                if ok {
                    self.store(a, n, x[rs2 as usize]);
                }
                self.reservation = None;
                wr(self, rd, !ok as u64);
            }
        }
        if next >> 16 != 0 {
            return Err(Bound::Pc);
        }
        self.pc = next;
        Ok(())
    }
}

/// The value an AMO stores (the low 4 or 8 bytes count) from the old memory value and rs2.
pub fn amo(op: Amo, wide: bool, old: u64, rs2: u64) -> u64 {
    let bits = if wide { 64 } else { 32 };
    let (old, src) = (sext(old, bits), sext(rs2, bits));
    let (so, ss) = (old as i64, src as i64);
    // Unsigned order of the sign-extended values is the order of the 32-bit values.
    let v = match op {
        Amo::Swap => src,
        Amo::Add => old.wrapping_add(src),
        Amo::Xor => old ^ src,
        Amo::And => old & src,
        Amo::Or => old | src,
        Amo::Min => if so < ss { old } else { src },
        Amo::Max => if so > ss { old } else { src },
        Amo::Minu => old.min(src),
        Amo::Maxu => old.max(src),
    };
    if wide { v } else { v & 0xffff_ffff }
}

pub fn alu(op: Alu, word: bool, a: u64, b: u64) -> u64 {
    let sh = if word { b & 31 } else { b & 63 } as u32;
    let v = match op {
        Alu::Add => a.wrapping_add(b),
        Alu::Sub => a.wrapping_sub(b),
        Alu::Slt => ((a as i64) < (b as i64)) as u64,
        Alu::Sltu => (a < b) as u64,
        Alu::Xor => a ^ b,
        Alu::Or => a | b,
        Alu::And => a & b,
        Alu::Sll => if word { ((a as u32) << sh) as u64 } else { a << sh },
        Alu::Srl => if word { ((a as u32) >> sh) as u64 } else { a >> sh },
        Alu::Sra => if word { ((a as u32 as i32) >> sh) as u32 as u64 } else { ((a as i64) >> sh) as u64 },
    };
    if word { sext(v, 32) } else { v }
}

pub fn muldiv(op: MulDiv, a: u64, b: u64) -> u64 {
    use MulDiv::*;
    let (sa, sb, ua, ub) = (a as i64 as i128, b as i64 as i128, a as u128, b as u128);
    let (wa, wb) = (a as u32 as i32 as i128, b as u32 as i32 as i128);
    let (uwa, uwb) = (a as u32 as u128, b as u32 as u128);
    let lo = |v: i128| v as u64;
    let w = |v: i128| sext(v as u64, 32);
    match op {
        Mul => lo(sa * sb),
        Mulh => lo((sa * sb) >> 64),
        Mulhsu => lo((sa * ub as i128) >> 64),
        Mulhu => ((ua * ub) >> 64) as u64,
        Div => if sb == 0 { u64::MAX } else { lo(sa / sb) },
        Divu => if ub == 0 { u64::MAX } else { (ua / ub) as u64 },
        Rem => if sb == 0 { a } else { lo(sa % sb) },
        Remu => if ub == 0 { a } else { (ua % ub) as u64 },
        Mulw => w(wa * wb),
        Divw => if wb == 0 { u64::MAX } else { w(wa / wb) },
        Divuw => if uwb == 0 { u64::MAX } else { w((uwa / uwb) as i128) },
        Remw => if wb == 0 { w(wa) } else { w(wa % wb) },
        Remuw => if uwb == 0 { w(uwa as i128) } else { w((uwa % uwb) as i128) },
    }
}

/// Mnemonic of a 32-bit operation (census keys).
pub fn name32(i: &Inst) -> &'static str {
    match i {
        Inst::Lui { .. } => "LUI",
        Inst::Auipc { .. } => "AUIPC",
        Inst::Jal { .. } => "JAL",
        Inst::Jalr { .. } => "JALR",
        Inst::Branch { .. } => "BRANCH",
        Inst::Load { .. } => "LOAD",
        Inst::Store { .. } => "STORE",
        Inst::OpImm { .. } => "OP-IMM",
        Inst::Op { .. } => "OP",
        Inst::M { .. } => "M",
        Inst::Amo { op: Amo::Swap, .. } => "AMOSWAP",
        Inst::Amo { .. } => "AMO",
        Inst::Lr { .. } => "LR",
        Inst::Sc { .. } => "SC",
        Inst::Fence => "FENCE",
        Inst::Ecall => "ECALL",
        Inst::Ebreak => "EBREAK",
        Inst::Illegal => "ILLEGAL",
    }
}

/// How a lockstep run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    Halted { cause: u8 },
    Bound(Bound),
    Steps,
}

/// The executor's reservation tag of the reference's reservation (plan §3.3): the LR's granule with
/// its three low bits set, for either width.
pub fn tag(res: Option<(u64, u64)>) -> u64 {
    res.map_or(0, |(a, _)| a | 7)
}

/// Runs the halfword executor and the reference side by side for at most `steps` instructions,
/// comparing PC, halt, cause, the guest registers, the reservation tag and the last stored word
/// after every instruction, and all of RAM at the end (however the run ends). Returns how the run
/// ended, the executor's micro-cycles and the reference.
pub fn lockstep(image: &[u32], init: &Init, log_ram_words: u32, steps: usize) -> (End, u64, Ref) {
    lockstep_with(&Rom::rv64imac(image).expect("halfword table"), image, init, log_ram_words, steps)
}

/// [`lockstep`] on a table built once (`rom` is `Rom::rv64imac(image)`).
pub fn lockstep_with(rom: &Rom, image: &[u32], init: &Init, log_ram_words: u32, steps: usize) -> (End, u64, Ref) {
    let mut m = Machine::new(init, log_ram_words).unwrap();
    let mut r = Ref::new(image, init, log_ram_words, Policy::Granule8);
    let mut cycles = 0u64;
    for step in 0..steps {
        if r.halted {
            assert!(m.halt, "step {step}: the executor runs on after the reference halted");
            return (End::Halted { cause: r.cause }, cycles, r);
        }
        let at = r.pc;
        let inst = r.fetch().0;
        let want = r.step();
        // The executor: one architectural instruction is the cycles until an even successor (or a halt).
        let mut got = Ok(());
        loop {
            match m.step_rv64imac(rom.rows()) {
                Ok(_) => cycles += 1,
                Err(e) => {
                    got = Err(Bound::from(e));
                    break;
                }
            }
            if m.halt || m.pc % 2 == 0 {
                break;
            }
            assert!(cycles < 1 << 40);
        }
        let ctx = || format!("step {step} at pc {at:#x} ({inst:?})");
        assert_eq!(got, want, "{}: bound", ctx());
        if let Err(b) = want {
            // The bound shows at the instruction's own (entry) cycle: the machine is unchanged.
            assert_eq!(m.pc as u64, at, "{}", ctx());
            assert_eq!(&m.regs[..32], &r.x[..], "{}: registers", ctx());
            assert!(m.ram.iter().enumerate().all(|(k, &w)| w == r.word(k)), "{}: RAM", ctx());
            return (End::Bound(b), cycles, r);
        }
        assert_eq!((m.pc as u64, m.halt, m.cause), (r.pc, r.halted, r.cause), "{}: pc/halt/cause", ctx());
        assert_eq!(&m.regs[..32], &r.x[..], "{}: registers", ctx());
        assert_eq!(m.regs[63], tag(r.reservation), "{}: reservation tag", ctx());
        if let Some(a) = r.last_store {
            let k = (a >> 3) as usize;
            assert_eq!(m.ram[k], r.word(k), "{}: stored word {k}", ctx());
            if (a + 7) >> 3 != a >> 3 {
                assert_eq!(m.ram[k + 1], r.word(k + 1), "{}: stored word {}", ctx(), k + 1);
            }
        }
    }
    let end = if r.halted { End::Halted { cause: r.cause } } else { End::Steps };
    assert!(m.ram.iter().enumerate().all(|(k, &w)| w == r.word(k)), "final RAM differs");
    (end, cycles, r)
}
