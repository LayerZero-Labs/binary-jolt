//! Guest rows (specs/binary-jolt/jolt/J9-program.md J9.1-J9.2 "Guest rows"; jolt.md J3.2
//! items 1, 3, 5-7 and J3.3 items 1 and 3): the row of a single-row RV64IMC instruction at a guest slot, compiled from
//! The RV64IMAC protocol's row of the same parcel ([`crate::rom::jolt_row`]) with kind 1's changes:
//! - `pc4` and `target` are fetch coordinates (pc_F = pc_A − code_base, w_pc + 1 bits), the out-of-window marker
//!   2^w_pc when the successor or the static target is outside [code_base, code_base + 2^w_pc);
//! - AUIPC compiles to mode IMM with imm = pc_A + sext(imm20 << 12) (mod 2^64), so `target` holds control targets only;
//! - memory rows carry the biased immediate imm + c_ram, c_ram = 2^64 − io_start (J3.3 item 1), and the access bits
//!   `ld` (a load, rd = x0 included) and `store` (J3.3 item 3);
//! - `halt_ok` = 1 except on a JALR with rd = rs1 != x0 (J9.1, J5.7); `odd` = 0; register fields are 7 bits wide.
//!
//! The other instructions Jolt decodes are templates: A's system instructions, FENCE and RV64A (J8; J4g's
//! providers) and C's inlines and 0x5B virtual instructions (J11, J12; J4d's providers). An instruction Jolt does not
//! decode at execution is a non-live row ([`Guest::NonLive`]).
//!
//! TODO(J9.2): phantom inline words (N9) and straddling slots are decided by the builder (`place.rs`) from the
//! instruction starts ([`super::sweep`]) and the text range.

use super::wvec::{kflag, kmode, RowJ};
use crate::jolt_eei::decode::{self, When};
use crate::rom::{self, flag, mode, RomRow};

/// The kind-1 constants a guest row depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestCtx {
    /// code_base = `RAM_START` (J9.1).
    pub code_base: u64,
    /// w_pc = w_f + 1.
    pub w_pc: u32,
    /// c_ram = 2^64 − io_start (J3.3 item 1).
    pub c_ram: u64,
}

impl GuestCtx {
    pub fn new(code_base: u64, w_pc: u32, io_start: u64) -> GuestCtx {
        GuestCtx {
            code_base,
            w_pc,
            c_ram: io_start.wrapping_neg(),
        }
    }

    /// The out-of-window marker 2^w_pc (also SINK).
    pub fn marker(&self) -> u32 {
        1 << self.w_pc
    }

    /// The fetch coordinate of the architectural address `a`, or the marker outside the code window.
    pub fn coord(&self, a: u64) -> u32 {
        match a.checked_sub(self.code_base) {
            Some(f) if f < 1 << self.w_pc => f as u32,
            _ => self.marker(),
        }
    }
}

/// What a guest slot holds, before the builder's slot-level decisions (text range, N9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Guest {
    /// A single-row RV64IMC instruction this module compiles.
    Row(RowJ),
    /// An instruction a template provider owns (A: system, FENCE, RV64A; C: inlines, 0x5B), with its 32-bit word and
    /// length.
    Template { word: u32, len: u8 },
    /// Jolt does not decode it at execution: a non-live row.
    NonLive(&'static str),
    /// An internal inconsistency (the compilers disagree): the builder refuses the program, fail closed.
    Refused(&'static str),
}

/// Whether the 32-bit instruction `w` is a template provider's (J3.2 item 2): FENCE, SYSTEM, RV64A, the inline
/// opcodes 0x0B and 0x2B, and Jolt's virtual opcode 0x5B.
pub fn is_template_opcode(w: u32) -> bool {
    matches!(w & 0x7f, 0x0f | 0x73 | 0x2f | 0x0b | 0x2b | 0x5b)
}

/// The guest slot at pc_A holding the parcel `p` followed by `next`.
pub fn guest(p: u16, next: u16, pc_a: u64, ctx: &GuestCtx) -> Guest {
    let (w, len) = match decode::instruction(p, next, When::Execute) {
        Ok(x) => x,
        Err(why) => return Guest::NonLive(why),
    };
    if is_template_opcode(w) {
        return Guest::Template {
            word: w,
            len: len as u8,
        };
    }
    let at = u32::try_from(pc_a)
        .ok()
        .filter(|&a| a.checked_add(4).is_some());
    let Some(at) = at else {
        return Guest::NonLive("pc_A outside the 32-bit code window");
    };
    match from_rv64imac(&rom::jolt_row(p, next, at), w, pc_a, len, ctx) {
        Some(r) => Guest::Row(r),
        None => Guest::Refused("the RV64IMAC protocol's compiler gives a trap row for an instruction Jolt decodes"),
    }
}

/// Kind 1's row from the RV64IMAC protocol's row of the same instruction (module docs).
fn from_rv64imac(r: &RomRow, w: u32, pc_a: u64, len: u64, ctx: &GuestCtx) -> Option<RowJ> {
    if r.flags & (flag::STRAP | flag::EBREAK | flag::TMIS) != 0 {
        return None; // a plain instruction compiles without a trap; the builder refuses (fail closed)
    }
    const SAME: [(u32, u32); 15] = [
        (flag::LIVE, kflag::LIVE),
        (flag::LAST, kflag::LAST),
        (flag::USE_IMM, kflag::USE_IMM),
        (flag::SUB, kflag::SUB),
        (flag::SGN, kflag::SGN),
        (flag::JUMP, kflag::JUMP),
        (flag::JALR, kflag::JALR),
        (flag::BR_EQ, kflag::BR_EQ),
        (flag::BR_LT, kflag::BR_LT),
        (flag::BR_INV, kflag::BR_INV),
        (flag::MEM, kflag::MEM),
        (flag::STORE, kflag::STORE),
        (flag::M1, kflag::M1),
        (flag::M2, kflag::M2),
        (flag::M3, kflag::M3),
    ];
    let mut flags = SAME
        .iter()
        .filter(|&&(v, _)| r.flags & v != 0)
        .fold(0, |f, &(_, k)| f | k);
    let (rd, rs1) = ((w >> 7) & 31, (w >> 15) & 31);
    let mut row = RowJ {
        scause: 0,
        ra1: r.ra1,
        ra2: r.ra2,
        wd: r.wd,
        mode: r.mode,
        imm: r.imm,
        pc4: ctx.coord(pc_a.wrapping_add(len)),
        target: 0,
        mop: r.mop,
        q_kind: r.q_kind,
        q_ld: r.q_ld,
        q_st: r.q_st,
        ..RowJ::default()
    };
    if r.mode & (1 << mode::TARGET) != 0 || w & 0x7f == 0x17 {
        // AUIPC: mode IMM with the architectural value (the RV64IMAC protocol's target = pc + imm), no target (J9.1).
        row.mode = if rd != 0 { 1 << kmode::IMM } else { 0 };
        row.imm = r.target;
    } else if r.flags & (flag::BR_EQ | flag::BR_LT) != 0
        || (r.flags & flag::JUMP != 0 && r.flags & flag::JALR == 0)
    {
        row.target = ctx.coord(r.target);
    }
    if r.flags & flag::MEM != 0 {
        row.imm = r.imm.wrapping_add(ctx.c_ram);
        if r.flags & flag::STORE == 0 {
            flags |= kflag::LD;
        }
    }
    if !(r.flags & flag::JALR != 0 && rd == rs1 && rd != 0) {
        flags |= kflag::HALT_OK;
    }
    row.flags = flags;
    Some(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_eei::layout::RAM_START;

    const CTX: GuestCtx = GuestCtx {
        code_base: RAM_START,
        w_pc: 22,
        c_ram: 0x8400_0000u64.wrapping_neg(),
    };

    fn row(w: u32, pc_a: u64) -> RowJ {
        match guest(w as u16, (w >> 16) as u16, pc_a, &CTX) {
            Guest::Row(r) => r,
            g => panic!("{w:#010x}: {g:?}"),
        }
    }

    #[test]
    fn auipc_is_mode_imm_with_the_architectural_value() {
        let pc = RAM_START + 0x100;
        let r = row(0xfffff517, pc); // auipc a0, -1  (imm20 = 0xfffff)
        assert_eq!(r.mode, 1 << kmode::IMM);
        assert_eq!(r.imm, pc.wrapping_add(0xffff_ffff_ffff_f000));
        assert_eq!(r.target, 0, "target holds control targets only");
        assert_eq!(r.pc4, 0x104);
        assert_eq!(row(0x00001017, pc).mode, 0, "rd = x0: no mode");
    }

    #[test]
    fn control_targets_are_fetch_coordinates_or_the_marker() {
        let pc = RAM_START + 0x40;
        let j = row(0x0100_006f, pc); // jal x0, +16
        assert_eq!((j.target, j.pc4), (0x50, 0x44));
        assert_eq!(j.flags & kflag::JUMP, kflag::JUMP);
        let back = row(0xf81ff06f, RAM_START + 0x10); // jal x0, -128: below code_base
        assert_eq!(back.target, CTX.marker());
        let b = row(0x00b50463, pc); // beq a0, a1, +8
        assert_eq!(b.target, 0x48);
        let jalr = row(0x00008067, pc); // ret
        assert_eq!(jalr.target, 0, "a JALR has no static target");
        // The window's last instruction: its successor is the marker.
        let last = RAM_START + (1 << 22) - 4;
        assert_eq!(row(0x00000013, last).pc4, CTX.marker());
        // LINK = code_base | pc4 is pc_A + len on a guest control row inside the window (J9.1).
        assert_eq!(CTX.code_base | j.pc4 as u64, pc + 4);
    }

    #[test]
    fn memory_rows_are_biased_and_carry_their_access_bits() {
        let pc = RAM_START;
        let ld = row(0x0085_3503, pc); // ld a0, 8(a0)
        assert_eq!(ld.imm, 8u64.wrapping_add(CTX.c_ram));
        assert_eq!(
            ld.flags & (kflag::MEM | kflag::LD | kflag::STORE),
            kflag::MEM | kflag::LD
        );
        let ld0 = row(0x0085_3003, pc); // ld x0, 8(a0): still a guest-observed read
        assert_eq!(ld0.flags & kflag::LD, kflag::LD);
        let sd = row(0x00b5_3423, pc); // sd a1, 8(a0)
        assert_eq!(
            sd.flags & (kflag::MEM | kflag::LD | kflag::STORE),
            kflag::MEM | kflag::STORE
        );
        assert_eq!(sd.imm, 8u64.wrapping_add(CTX.c_ram));
    }

    #[test]
    fn halt_ok_except_jalr_with_rd_equal_rs1() {
        let pc = RAM_START;
        assert_eq!(row(0x00050513, pc).flags & kflag::HALT_OK, kflag::HALT_OK); // addi a0, a0, 0
        assert_eq!(row(0x000500e7, pc).flags & kflag::HALT_OK, kflag::HALT_OK); // jalr ra, 0(a0)
        assert_eq!(row(0x00050567, pc).flags & kflag::HALT_OK, 0); // jalr a0, 0(a0)
        assert_eq!(row(0x00008067, pc).flags & kflag::HALT_OK, kflag::HALT_OK); // jalr x0, 0(ra)
    }

    #[test]
    fn compressed_m_and_classes() {
        let pc = RAM_START + 2;
        let c = row(0x0000_4501, pc); // c.li a0, 0
        assert_eq!(c.pc4, 4, "a compressed parcel's successor is pc_A + 2");
        let m = row(0x02b5_0533, RAM_START); // mul a0, a0, a1
        assert!(m.mop != 0 && m.flags & kflag::LIVE != 0);
        for w in [
            0x0000_0073u32,
            0x0ff0_000f,
            0x1005_b52f,
            0x0000_000b,
            0x0000_005b,
        ] {
            assert!(
                matches!(
                    guest(w as u16, (w >> 16) as u16, RAM_START, &CTX),
                    Guest::Template { .. }
                ),
                "{w:#x}"
            );
        }
        assert!(
            matches!(guest(0x2007, 0, RAM_START, &CTX), Guest::NonLive(_)),
            "flw is not Jolt's"
        );
        // CSRRS on satp decodes at load but not at execution.
        let satp = (0x180u32 << 20) | (2 << 12) | (5 << 7) | 0x73;
        assert!(matches!(
            guest(satp as u16, (satp >> 16) as u16, RAM_START, &CTX),
            Guest::NonLive(_)
        ));
        assert!(row(0x00050513, RAM_START).fits(CTX.w_pc));
    }
}
