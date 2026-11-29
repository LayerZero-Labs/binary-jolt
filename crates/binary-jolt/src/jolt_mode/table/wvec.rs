//! One row of the kind-1 code table: the values of its W fields and Router selectors
//! (specs/binary-jolt/jolt/J9-program.md J9.1). The W fields' order and widths have one source, J4k's kind-1
//! `rom-schema` (the block manifest, normative by J4.4); J4b1 packs rows from it and tests the constants below
//! against it.

/// Single-bit W fields of kind 1, packed in [`RowJ::flags`] (bit positions are this crate's, not W positions).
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

/// Result modes of kind 1, bit index in `mode`: the RV64IMAC protocol's twelve (`crate::rom::mode`), then C's two (J11.4).
pub mod kmode {
    pub use crate::rom::mode::{
        ADD, ADDW, AND, IMM, LINK, LOAD, LT, OR, SHIFT, SHIFTW, TARGET, XOR,
    };
    /// No `wv` row: the written value is the prover's (J12.1).
    pub const ADVICE: u32 = 12;
    /// wv = xa ^ and = xa & !b (J11.4 item 1).
    pub const ANDN: u32 = 13;
    pub const COUNT: u32 = 14;
}

/// Universal shift Router kinds of kind 1 (J11.4 item 2): the RV64IMAC protocol's 0..5, then ROTR and ROTRW/REV8W. Kind 0 keeps
/// kinds 6 and 7 at zero (pinned in the spec).
pub mod kshift {
    pub const ROTR: u8 = 6;
    pub const ROTRW: u8 = 7;
}

/// The kind-1 W fields (J9.1 "Kind-1 W vector", normative order: each field low bit first, in this order). The
/// widths of `pc4` and `target` are w_pc + 1; every other width is fixed. TODO(J9.1, J4k W1): test this order and
/// these widths against J4k's kind-1 `rom-schema` (the block manifest, normative by J4.4) when it lands.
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

/// The kind-1 W fields in J9.1's order with their schema names; `None` widths are w_pc + 1 (`pc4`, `target`).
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
pub const REG_BITS: u32 = 7;
/// `mop` width (rv64m.md M2).
pub const MOP_BITS: u32 = 16;
/// rom0 is W bits 0..128 (J9.1); every single-bit field and `mode` lie in W bits 0..60.
pub const ROM0_BITS: u32 = 128;
/// rom1 is a 64-column block for every w_pc (J9.1, J4.4 answer 2): its first 2·w_pc − 2 columns are W bits
/// 128..W − 16, then zero columns.
pub const ROM1_COLUMNS: u32 = 64;

/// The kind-1 W width: 124 + 2(w_pc + 1) + 16 (186 at w_pc = 22).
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

/// One row of the kind-1 code table: its W fields and its Router selectors.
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

    /// The kind-1 W vector at w_pc (J9.1's order, each field low bit first), zero-padded to 256 bits.
    pub fn w_bits(&self, w_pc: u32) -> [u64; 4] {
        debug_assert!(self.fits(w_pc), "a W field exceeds its width");
        let mut out = [0u64; 4];
        let mut off = 0u32;
        for &(f, _, w) in W_FIELDS_J.iter() {
            let (v, w) = (self.get(f), field_width(w, w_pc));
            for k in 0..w {
                if (v >> k) & 1 == 1 {
                    let i = off + k;
                    out[(i / 64) as usize] |= 1 << (i % 64);
                }
            }
            off += w;
        }
        debug_assert_eq!(off, w_width(w_pc));
        out
    }
}

/// Bits [lo, lo + width) of a 256-bit vector, width <= 128.
fn slice_bits(v: &[u64; 4], lo: u32, width: u32) -> u128 {
    let mut out = 0u128;
    for k in 0..width {
        let i = lo + k;
        if i < 256 && (v[(i / 64) as usize] >> (i % 64)) & 1 == 1 {
            out |= 1u128 << k;
        }
    }
    out
}

/// The column group `g` of a row at w_pc, column f at bit f (J9.1, J9.3): rom0 = W bits 0..128; rom1 = W bits
/// 128..W − 16 (2·w_pc − 2 columns) zero-padded to 64; rom3 = `mop`; q_kind (8), q_ld (8), q_st (4).
pub fn group_bits(row: &RowJ, g: crate::jolt_mode::types::ProgGroup, w_pc: u32) -> u128 {
    use crate::jolt_mode::types::ProgGroup::*;
    let w = row.w_bits(w_pc);
    let width = w_width(w_pc);
    match g {
        Rom0 => slice_bits(&w, 0, ROM0_BITS),
        Rom1 => slice_bits(&w, ROM0_BITS, width - MOP_BITS - ROM0_BITS),
        Rom3 => row.mop as u128,
        QKind => row.q_kind as u128,
        QLd => row.q_ld as u128,
        QSt => row.q_st as u128,
    }
}

/// The column count of group `g` (J9.3: 128, 64, 16, 8, 8, 4; the ledger's TABLE_GROUPS).
pub const fn group_columns(g: crate::jolt_mode::types::ProgGroup) -> u32 {
    use crate::jolt_mode::types::ProgGroup::*;
    match g {
        Rom0 => ROM0_BITS,
        Rom1 => ROM1_COLUMNS,
        Rom3 => MOP_BITS,
        QKind => 8,
        QLd => 8,
        QSt => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_mode::types::ProgGroup;
    use crate::jolt_mode::{W_F_MAX, W_F_MIN};

    #[test]
    fn widths_follow_j9_1() {
        assert_eq!(w_width(22), 186, "J9.1: 186 bits at w_pc = 22");
        for w_pc in W_F_MIN + 1..=W_F_MAX + 1 {
            let sum: u32 = W_FIELDS_J
                .iter()
                .map(|&(_, _, w)| field_width(w, w_pc))
                .sum();
            assert_eq!(sum, w_width(w_pc));
            // rom1's used columns are 2·w_pc − 2 and fit its 64 columns at every admitted w_pc.
            assert_eq!(w_width(w_pc) - MOP_BITS - ROM0_BITS, 2 * w_pc - 2);
            assert!(2 * w_pc - 2 <= ROM1_COLUMNS);
        }
        // Every single-bit field and `mode` lie in W bits 0..60, inside rom0.
        let mut off = 0;
        for &(f, _, w) in W_FIELDS_J.iter() {
            if f == WFieldJ::Imm {
                break;
            }
            off += field_width(w, 22);
        }
        assert_eq!(off, 60);
        let total: u32 = [
            ProgGroup::Rom0,
            ProgGroup::Rom1,
            ProgGroup::Rom3,
            ProgGroup::QKind,
            ProgGroup::QLd,
            ProgGroup::QSt,
        ]
        .into_iter()
        .map(group_columns)
        .sum();
        assert_eq!(total, 228, "J9.3: 228 columns per row");
    }

    #[test]
    fn each_field_lands_at_its_offset_and_the_groups_partition_w() {
        let w_pc = 22;
        let mut off = 0u32;
        for &(f, name, w) in W_FIELDS_J.iter() {
            let w = field_width(w, w_pc);
            // A row with only this field's top bit set.
            let mut row = RowJ::default();
            let top = 1u64 << (w.min(64) - 1);
            match f {
                WFieldJ::Scause => row.scause = top as u8,
                WFieldJ::Ra1 => row.ra1 = top as u8,
                WFieldJ::Ra2 => row.ra2 = top as u8,
                WFieldJ::Wd => row.wd = top as u8,
                WFieldJ::Mode => row.mode = top as u16,
                WFieldJ::Imm => row.imm = top,
                WFieldJ::Pc4 => row.pc4 = top as u32,
                WFieldJ::Target => row.target = top as u32,
                WFieldJ::Mop => row.mop = top as u16,
                _ => {
                    row.flags = match f {
                        WFieldJ::Live => kflag::LIVE,
                        WFieldJ::Strap => kflag::STRAP,
                        WFieldJ::Ebreak => kflag::EBREAK,
                        WFieldJ::Last => kflag::LAST,
                        WFieldJ::UseImm => kflag::USE_IMM,
                        WFieldJ::Sub => kflag::SUB,
                        WFieldJ::Sgn => kflag::SGN,
                        WFieldJ::Jump => kflag::JUMP,
                        WFieldJ::Jalr => kflag::JALR,
                        WFieldJ::BrEq => kflag::BR_EQ,
                        WFieldJ::BrLt => kflag::BR_LT,
                        WFieldJ::BrInv => kflag::BR_INV,
                        WFieldJ::Mem => kflag::MEM,
                        WFieldJ::Store => kflag::STORE,
                        WFieldJ::Ld => kflag::LD,
                        WFieldJ::M1 => kflag::M1,
                        WFieldJ::M2 => kflag::M2,
                        WFieldJ::M3 => kflag::M3,
                        WFieldJ::Xr => kflag::XR,
                        WFieldJ::Odd => kflag::ODD,
                        WFieldJ::HaltOk => kflag::HALT_OK,
                        _ => unreachable!(),
                    }
                }
            }
            let bits = row.w_bits(w_pc);
            let i = off + w - 1;
            let ones: u32 = bits.iter().map(|x| x.count_ones()).sum();
            assert_eq!(ones, 1, "{name}");
            assert_eq!(
                (bits[(i / 64) as usize] >> (i % 64)) & 1,
                1,
                "{name} at W bit {i}"
            );
            // The bit lands in exactly one of rom0, rom1, rom3 (the selectors are not W fields).
            let in_groups: u32 = [ProgGroup::Rom0, ProgGroup::Rom1, ProgGroup::Rom3]
                .into_iter()
                .map(|g| group_bits(&row, g, w_pc).count_ones())
                .sum();
            assert_eq!(in_groups, 1, "{name}");
            off += w;
        }
    }

    #[test]
    fn offsets_of_the_fields_others_read() {
        for w_pc in W_F_MIN + 1..=W_F_MAX + 1 {
            assert_eq!(
                w_offset(WFieldJ::HaltOk, w_pc),
                59,
                "J5.7 reads rom0 column 59"
            );
            assert_eq!(w_offset(WFieldJ::Imm, w_pc), 60);
            assert_eq!(w_offset(WFieldJ::Pc4, w_pc), 124);
            assert_eq!(w_offset(WFieldJ::Target, w_pc), 125 + w_pc);
            assert_eq!(w_offset(WFieldJ::Mop, w_pc), w_width(w_pc) - MOP_BITS);
        }
        assert_eq!(w_offset(WFieldJ::Live, 22), 0);
        assert_eq!(w_offset(WFieldJ::Ld, 22), 39);
        assert_eq!(w_offset(WFieldJ::Odd, 22), 58);
    }

    #[test]
    fn rom1_is_zero_padded_to_64_columns() {
        let w_pc = 9;
        let row = RowJ {
            pc4: (1 << (w_pc + 1)) - 1,
            target: (1 << (w_pc + 1)) - 1,
            ..RowJ::default()
        };
        let rom1 = group_bits(&row, ProgGroup::Rom1, w_pc);
        assert_eq!(
            rom1 >> (2 * w_pc - 2),
            0,
            "columns past 2·w_pc − 2 are zero"
        );
        assert!(rom1 != 0);
        assert!(
            !RowJ {
                pc4: 1 << (w_pc + 1),
                ..RowJ::default()
            }
            .fits(w_pc),
            "pc4 above the marker does not fit"
        );
    }
}
