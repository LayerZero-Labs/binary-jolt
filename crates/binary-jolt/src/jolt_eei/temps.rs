//! Jolt's instruction temporary vr40 (a16z/jolt 44a878f0, crates/jolt-program/src/expand).
//!
//! Jolt executes every instruction it does not have as one row by running its expansion: a short row sequence
//! over virtual registers. The instruction temporaries are vr40..vr47 (`ExpansionAllocator::allocate`, lowest free
//! first); the tracer keeps them in its register file and never clears them between instructions (execute mode
//! walks the same rows as trace mode, `Instruction::execute`). Their values are not architectural state, but one
//! instruction reads one of them: an inline whose rs3 field is x0. Jolt's materializer rewrites an `rd = x0` operand
//! of an instruction with side effects to a fresh temporary (`dispatch_source`, `materialize.rs:83`); an inline's rd
//! slot is its rs3, so the call runs with rs3 = vr40 and reads vr40's leftover value as its third pointer (J3 spec
//! J5.6 N8, J11.2 rule S2). No instruction reads vr41..vr47 before writing them, so vr40 is the one temporary the
//! architectural state can depend on, and [`super::machine::Machine::vr40`] holds it.
//!
//! This module gives, for every instruction J2 runs through an RV64IMAC row, what its Jolt expansion leaves in vr40; the
//! Jolt extension instructions (CSR, RV64A, ECALL, MRET, EBREAK, advice loads, inlines) set vr40 in
//! `Machine::ext_exec`. The rules follow the recipes (the first temporary a recipe allocates is vr40, unless the
//! rd = x0 rewrite took it):
//!
//! | instruction (expanded) | vr40 after it |
//! |---|---|
//! | JAL, JALR with rd = x0 (`j`, `ret`, C.J, C.JR) | the link pc + 4 (pc + 2 compressed): the rewrite to rd = vr40 |
//! | LB, LBU, LH, LHU, LW, LWU with rd != x0 (C.LW, C.LWSP) | the loaded doubleword (`VirtualLoad*` into the first temporary) |
//! | any load with rd = x0 (LD included) | the load's result: the rewrite to rd = vr40 |
//! | SB, SH, SW (C.SW, C.SWSP) | the merged doubleword the row stores (`LaneWindow::merge`) |
//! | SLL / SLLW, rd != x0 | `VirtualPow2(W)` of rs2: 1 << (rs2 & 63), 1 << (rs2 & 31) |
//! | SRL, SRA / SRLW, SRAW, rd != x0 | `VirtualShiftRightBitmask(W)` of rs2 |
//! | MULH, rd != x0 | movsign(rs1) · rs2 (`v_sx` after its MUL) |
//! | MULHSU, rd != x0 | the carry bit of the final sign fix (`v0` after its SLTU) |
//! | DIV, DIVU / REM, rd != x0 | the tracer's advice: the quotient / the quotient's magnitude |
//! | REMU, rd != x0 | the remainder (`v0` = rs1 − q·rs2) |
//! | DIVW, REMW / DIVUW, REMUW, rd != x0 | rs1 sign- / zero-extended from 32 bits (the recipe's `dividend`) |
//!
//! Every other instruction with rd = x0 and no side effects is Jolt's no-op and leaves vr40 unchanged, as do LD and SD
//! with rd != x0, the immediate shifts, MUL, MULHU, MULW and the rest of RV64IC, which are single Jolt rows.

/// What one instruction leaves in vr40, by class; register-class values read the instruction's pre-state rs1/rs2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Class {
    /// vr40 unchanged.
    #[default]
    None,
    /// pc + length (the rd = x0 rewrite of JAL/JALR).
    Link,
    /// The doubleword a narrow load read or a narrow store wrote.
    Doubleword,
    /// The value the load wrote to rd = vr40.
    LoadValue,
    Pow2,
    Pow2W,
    ShiftMask,
    ShiftMaskW,
    Mulh,
    Mulhsu,
    Div,
    Divu,
    Rem,
    Remu,
    SextRs1,
    ZextRs1,
}

/// An instruction's vr40 rule: its class, operand registers and length in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TempOp {
    pub class: Class,
    pub rs1: u8,
    pub rs2: u8,
    pub len: u8,
}

/// The vr40 rule of the 32-bit instruction `w` (a compressed parcel expanded; `len` = 2 then).
pub fn op(w: u32, len: u8) -> TempOp {
    let (opcode, f3, f7) = (w & 0x7f, (w >> 12) & 7, w >> 25);
    let rd = (w >> 7) & 31;
    let class = match opcode {
        0x6f | 0x67 if rd == 0 => Class::Link,
        0x03 => match f3 {
            _ if rd == 0 => Class::LoadValue,
            3 => Class::None,
            0 | 1 | 2 | 4 | 5 | 6 => Class::Doubleword,
            _ => Class::None,
        },
        0x23 if f3 <= 2 => Class::Doubleword,
        0x33 if rd != 0 => match (f7, f3) {
            (0, 1) => Class::Pow2,
            (0 | 0x20, 5) => Class::ShiftMask,
            (1, 1) => Class::Mulh,
            (1, 2) => Class::Mulhsu,
            (1, 4) => Class::Div,
            (1, 5) => Class::Divu,
            (1, 6) => Class::Rem,
            (1, 7) => Class::Remu,
            _ => Class::None,
        },
        0x3b if rd != 0 => match (f7, f3) {
            (0, 1) => Class::Pow2W,
            (0 | 0x20, 5) => Class::ShiftMaskW,
            (1, 4 | 6) => Class::SextRs1,
            (1, 5 | 7) => Class::ZextRs1,
            _ => Class::None,
        },
        _ => Class::None,
    };
    TempOp { class, rs1: ((w >> 15) & 31) as u8, rs2: ((w >> 20) & 31) as u8, len }
}

/// `VirtualShiftRightBitmask`: ones from bit (s & 63) up.
pub fn shift_mask(s: u64) -> u64 {
    let s = s & 63;
    (((1u128 << (64 - s)) - 1) << s) as u64
}

/// `VirtualShiftRightBitmaskW`: (1 << 32) − (1 << (s & 31)).
pub fn shift_mask_w(s: u64) -> u64 {
    (1u64 << 32) - (1u64 << (s & 31))
}

/// `VirtualMovsign`: all ones for a negative value, else 0.
fn movsign(v: u64) -> u64 {
    if (v as i64) < 0 { u64::MAX } else { 0 }
}

impl TempOp {
    /// vr40 after the instruction at `pc` with pre-state operand values `a` = x[rs1], `b` = x[rs2], the doubleword
    /// its memory row accessed (`dw`, read or merged and written) and the value it loaded (`loaded`); `old` = vr40
    /// before it.
    #[inline]
    pub fn value(&self, old: u64, pc: u64, a: u64, b: u64, dw: u64, loaded: u64) -> u64 {
        match self.class {
            Class::None => old,
            Class::Link => pc.wrapping_add(self.len as u64),
            Class::Doubleword => dw,
            Class::LoadValue => loaded,
            Class::Pow2 => 1 << (b & 63),
            Class::Pow2W => 1 << (b & 31),
            Class::ShiftMask => shift_mask(b),
            Class::ShiftMaskW => shift_mask_w(b),
            Class::Mulh => movsign(a).wrapping_mul(b),
            Class::Mulhsu => {
                // expand_mulhsu: v0 = movsign(rs1), v1 = v0 & 1, v2 = (rs1 ^ v0) + v1, then
                // v2 = (v2 * rs2) ^ v0 and v0 = (v2 + v1 <u v2).
                let s = movsign(a);
                let v1 = s & 1;
                let v2 = ((a ^ s).wrapping_add(v1)).wrapping_mul(b) ^ s;
                (v2.wrapping_add(v1) < v2) as u64
            }
            // div.rs: the advised quotient.
            Class::Div => {
                let (x, y) = (a as i64, b as i64);
                if y == 0 {
                    u64::MAX
                } else if x == i64::MIN && y == -1 {
                    x as u64
                } else {
                    (x / y) as u64
                }
            }
            // divu.rs.
            Class::Divu => a.checked_div(b).unwrap_or(u64::MAX),
            // rem.rs: the advised quotient's magnitude.
            Class::Rem => {
                let (x, y) = (a as i64, b as i64);
                if y == 0 {
                    0
                } else if x == i64::MIN && y == -1 {
                    1 << 63
                } else {
                    (x / y).unsigned_abs()
                }
            }
            // remu.rs: v0 = rs1 − q·rs2 with q = rs1 / rs2 (u64::MAX for rs2 = 0).
            Class::Remu => a.wrapping_sub(a.checked_div(b).unwrap_or(u64::MAX).wrapping_mul(b)),
            Class::SextRs1 => a as u32 as i32 as i64 as u64,
            Class::ZextRs1 => a as u32 as u64,
        }
    }
}
