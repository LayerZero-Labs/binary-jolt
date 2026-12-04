//! One row of the Jolt code table: the values of its W fields and Router selectors
//! (specs/binary-jolt/jolt/J9-program.md J9.1). [`W_FIELDS_J`] is the one list of the W fields' order and widths:
//! the CPU circuit generator (`crate::zkvm::circuit::jolt`) emits its `rom-schema` from it, and that artifact is pinned
//! by the generator's grid.

/// Single-bit W fields of Jolt, packed in [`RowJ::flags`] (bit positions are this crate's, not W positions).
pub mod kflag {
    pub const LIVE: u32 = 1 << 0;
    pub const STRAP: u32 = 1 << 1;
    pub const EBREAK: u32 = 1 << 2;
    pub const LAST: u32 = 1 << 3;
    pub const USE_IMM: u32 = 1 << 4;
    pub const SUB: u32 = 1 << 5;
    pub const SGN: u32 = 1 << 6;
    pub const JUMP: u32 = 1 << 7;
    pub const JALR: u32 = 1 << 8;
    pub const BR_EQ: u32 = 1 << 9;
    pub const BR_LT: u32 = 1 << 10;
    pub const BR_INV: u32 = 1 << 11;
    pub const MEM: u32 = 1 << 12;
    pub const STORE: u32 = 1 << 13;
    /// J6.3: the row's access is a read the guest observes.
    pub const LD: u32 = 1 << 14;
    pub const M1: u32 = 1 << 15;
    pub const M2: u32 = 1 << 16;
    pub const M3: u32 = 1 << 17;
    /// J11.4: xor-rotate (xa = rv1 ^ rv2 on a shift row).
    pub const XR: u32 = 1 << 18;
    /// J9.1: a pool row (executed at an odd fetch coordinate).
    pub const ODD: u32 = 1 << 19;
    /// J9.1, J5.7: a guest row of a single-row instruction other than a JALR with rd = rs1 != x0.
    pub const HALT_OK: u32 = 1 << 20;
}

/// Result modes of Jolt, bit index in `mode`: the RV64IMAC protocol's twelve (`crate::zkvm::rom::mode`), then C's two (J11.4).
pub mod kmode {
    pub use crate::zkvm::rom::mode::{
        ADD, ADDW, AND, IMM, LINK, LOAD, LT, OR, SHIFT, SHIFTW, TARGET, XOR,
    };
    /// No `wv` row: the written value is the prover's (J12.1).
    pub const ADVICE: u32 = 12;
    /// wv = xa ^ and = xa & !b (J11.4 item 1).
    pub const ANDN: u32 = 13;
    pub const COUNT: u32 = 14;
}

/// Universal shift Router kinds of Jolt (J11.4 item 2): the RV64IMAC protocol's 0..5, then ROTR and ROTRW/REV8W. The historical RV64IMAC protocol keeps
/// kinds 6 and 7 at zero (pinned in the spec).
pub mod kshift {
    pub const ROTR: u8 = 6;
    pub const ROTRW: u8 = 7;
}

/// The Jolt W fields (J9.1 "Jolt W vector", normative order: each field low bit first, in this order). The
/// widths of `pc4` and `target` are w_pc + 1; every other width is fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WFieldJ {
    Live,
    Strap,
    Scause,
    Ebreak,
    Last,
    Ra1,
    Ra2,
    Wd,
    UseImm,
    Sub,
    Sgn,
    Jump,
    Jalr,
    BrEq,
    BrLt,
    BrInv,
    Mem,
    Store,
    Ld,
    M1,
    M2,
    M3,
    Mode,
    Xr,
    Odd,
    HaltOk,
    Imm,
    Pc4,
    Target,
    Mop,
}

/// The Jolt W fields in J9.1's order with their schema names; `None` widths are w_pc + 1 (`pc4`, `target`).
pub const W_FIELDS_J: [(WFieldJ, &str, Option<u32>); 30] = [
    (WFieldJ::Live, "live", Some(1)),
    (WFieldJ::Strap, "strap", Some(1)),
    (WFieldJ::Scause, "scause", Some(4)),
    (WFieldJ::Ebreak, "ebreak", Some(1)),
    (WFieldJ::Last, "last", Some(1)),
    (WFieldJ::Ra1, "ra1", Some(REG_BITS)),
    (WFieldJ::Ra2, "ra2", Some(REG_BITS)),
    (WFieldJ::Wd, "wd", Some(REG_BITS)),
    (WFieldJ::UseImm, "use_imm", Some(1)),
    (WFieldJ::Sub, "sub", Some(1)),
    (WFieldJ::Sgn, "sgn", Some(1)),
    (WFieldJ::Jump, "jump", Some(1)),
    (WFieldJ::Jalr, "jalr", Some(1)),
    (WFieldJ::BrEq, "br_eq", Some(1)),
    (WFieldJ::BrLt, "br_lt", Some(1)),
    (WFieldJ::BrInv, "br_inv", Some(1)),
    (WFieldJ::Mem, "mem", Some(1)),
    (WFieldJ::Store, "store", Some(1)),
    (WFieldJ::Ld, "ld", Some(1)),
    (WFieldJ::M1, "m1", Some(1)),
    (WFieldJ::M2, "m2", Some(1)),
    (WFieldJ::M3, "m3", Some(1)),
    (WFieldJ::Mode, "mode", Some(kmode::COUNT)),
    (WFieldJ::Xr, "xr", Some(1)),
    (WFieldJ::Odd, "odd", Some(1)),
    (WFieldJ::HaltOk, "halt_ok", Some(1)),
    (WFieldJ::Imm, "imm", Some(64)),
    (WFieldJ::Pc4, "pc4", None),
    (WFieldJ::Target, "target", None),
    (WFieldJ::Mop, "mop", Some(MOP_BITS)),
];

/// Register field width (J8.4: 128 cells).
pub use crate::zkvm::prover::cells::REG_BITS;
/// `mop` width (rv64m.md M2).
pub const MOP_BITS: u32 = 16;
/// rom0 is W bits 0..128 (J9.1); every single-bit field and `mode` lie in W bits 0..60.
pub const ROM0_BITS: u32 = 128;
/// rom1 is a 64-column block for every w_pc (J9.1, J4.4 answer 2): its first 2·w_pc − 2 columns are W bits
/// 128..W − 16, then zero columns.
pub const ROM1_COLUMNS: u32 = 64;

/// The Jolt W width: 124 + 2(w_pc + 1) + 16 (186 at w_pc = 22).
pub const fn w_width(w_pc: u32) -> u32 {
    124 + 2 * (w_pc + 1) + MOP_BITS
}

/// The W bit offset of `field` at w_pc (J9.1's order): e.g. `halt_ok` is W bit 59, so rom0 column 59, at every w_pc.
pub fn w_offset(field: WFieldJ, w_pc: u32) -> u32 {
    let mut off = 0;
    for &(f, _, w) in W_FIELDS_J.iter() {
        if f == field {
            return off;
        }
        off += field_width(w, w_pc);
    }
    unreachable!("every WFieldJ is in W_FIELDS_J")
}

/// The width of a field at w_pc.
pub fn field_width(width: Option<u32>, w_pc: u32) -> u32 {
    width.unwrap_or(w_pc + 1)
}

/// One row of the Jolt code table: its W fields and its Router selectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RowJ {
    /// [`kflag`] bits.
    pub flags: u32,
    pub scause: u8,
    /// Register cells (7 bits, J8.4).
    pub ra1: u8,
    pub ra2: u8,
    pub wd: u8,
    /// One-hot-or-zero result mode ([`kmode`], 14 bits).
    pub mode: u16,
    pub imm: u64,
    /// Fetch coordinate of the sequential successor (w_pc + 1 bits; 2^w_pc is the out-of-window marker).
    pub pc4: u32,
    /// Fetch coordinate of the static control target, or the marker (also SINK).
    pub target: u32,
    pub mop: u16,
    /// Router selectors (column groups q_kind 8, q_ld 8, q_st 4).
    pub q_kind: u8,
    pub q_ld: u8,
    pub q_st: u8,
}

impl RowJ {
    #[inline]
    fn bit(&self, f: u32) -> u64 {
        (self.flags & f != 0) as u64
    }

    /// The destination selected by Register Twist on an accepted cycle. Both halt
    /// columns are public zero, so the normal-execution guard is one.
    pub fn write_address(&self) -> u8 {
        let enabled = (self.mode.count_ones() + self.mop.count_ones()) & 1;
        if enabled == 1 { self.wd } else { 0 }
    }

    /// The value of one W field.
    pub fn get(&self, field: WFieldJ) -> u64 {
        use WFieldJ::*;
        match field {
            Live => self.bit(kflag::LIVE),
            Strap => self.bit(kflag::STRAP),
            Scause => self.scause as u64,
            Ebreak => self.bit(kflag::EBREAK),
            Last => self.bit(kflag::LAST),
            Ra1 => self.ra1 as u64,
            Ra2 => self.ra2 as u64,
            Wd => self.wd as u64,
            UseImm => self.bit(kflag::USE_IMM),
            Sub => self.bit(kflag::SUB),
            Sgn => self.bit(kflag::SGN),
            Jump => self.bit(kflag::JUMP),
            Jalr => self.bit(kflag::JALR),
            BrEq => self.bit(kflag::BR_EQ),
            BrLt => self.bit(kflag::BR_LT),
            BrInv => self.bit(kflag::BR_INV),
            Mem => self.bit(kflag::MEM),
            Store => self.bit(kflag::STORE),
            Ld => self.bit(kflag::LD),
            M1 => self.bit(kflag::M1),
            M2 => self.bit(kflag::M2),
            M3 => self.bit(kflag::M3),
            Mode => self.mode as u64,
            Xr => self.bit(kflag::XR),
            Odd => self.bit(kflag::ODD),
            HaltOk => self.bit(kflag::HALT_OK),
            Imm => self.imm,
            Pc4 => self.pc4 as u64,
            Target => self.target as u64,
            Mop => self.mop as u64,
        }
    }

    /// Whether every field fits its width at w_pc (a row that does not is a builder bug: refused, never truncated).
    pub fn fits(&self, w_pc: u32) -> bool {
        W_FIELDS_J.iter().all(|&(f, _, w)| {
            let w = field_width(w, w_pc);
            w >= 64 || self.get(f) >> w == 0
        })
    }

    /// The Jolt W vector at w_pc (J9.1's order, each field low bit first), zero-padded to 256 bits.
    pub fn w_bits(&self, w_pc: u32) -> [u64; 4] {
        debug_assert!(self.fits(w_pc), "a W field exceeds its width");
        let mut out = [0u64; 4];
        let mut off = 0u32;
        for &(f, _, w) in W_FIELDS_J.iter() {
            let (v, w) = (self.get(f), field_width(w, w_pc));
            let limb = (off / 64) as usize;
            let shift = off % 64;
            let value = if w == 64 { v } else { v & ((1 << w) - 1) };
            out[limb] |= value << shift;
            if w + shift > 64 {
                out[limb + 1] |= value >> (64 - shift);
            }
            off += w;
        }
        debug_assert_eq!(off, w_width(w_pc));
        out
    }
}

/// The column group `g` of a row at w_pc, column f at bit f (J9.1, J9.3): rom0 = W bits 0..128; rom1 = W bits
/// 128..W − 16 (2·w_pc − 2 columns) zero-padded to 64; rom3 = `mop`; q_kind (8), q_ld (8), q_st (4).
pub fn group_bits(row: &RowJ, g: crate::zkvm::prover::types::ProgGroup, w_pc: u32) -> u128 {
    use crate::zkvm::prover::types::ProgGroup::*;

    let width = w_width(w_pc);
    match g {
        Rom0 => {
            let [lo, hi, _, _] = row.w_bits(w_pc);
            u128::from(lo) | (u128::from(hi) << 64)
        }
        Rom1 => u128::from(row.w_bits(w_pc)[2]) & ((1 << (width - MOP_BITS - ROM0_BITS)) - 1),
        Rom3 => row.mop as u128,
        QKind => row.q_kind as u128,
        QLd => row.q_ld as u128,
        QSt => row.q_st as u128,
        WriteAddress => row.write_address() as u128,
        Read1Selector => 1 << row.ra1,
        Read2Selector => 1 << row.ra2,
        WriteSelector => 1 << row.write_address(),
    }
}

/// The column count of group `g` (J9.3: 128, 64, 16, 8, 8, 4; the ledger's TABLE_GROUPS).
pub const fn group_columns(g: crate::zkvm::prover::types::ProgGroup) -> u32 {
    use crate::zkvm::prover::types::ProgGroup::*;
    match g {
        Rom0 => ROM0_BITS,
        Rom1 => ROM1_COLUMNS,
        Rom3 => MOP_BITS,
        QKind => 8,
        QLd => 8,
        QSt => 4,
        WriteAddress => 8,
        Read1Selector | Read2Selector | WriteSelector => 128,
    }
}
