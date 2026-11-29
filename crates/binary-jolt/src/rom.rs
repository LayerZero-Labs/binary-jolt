//! RV64I decode and the binary-jolt micro-ROM.
//!
//! RV64IMAC (docs/rv64imac-plan.md, specs/binary-jolt/rv64imac.md; IALIGN = 16 for every image):
//! the provable table is the halfword table of [`Rom::rv64imac`], one row per byte PC (2^16 rows,
//! fetch index pc[0:16]). Even row k compiles the parcel at halfword k/2 with successor pc4 = k + 2
//! (a compressed parcel, expanded by [`rvc`]) or k + 4 (a 32-bit instruction, which reads the next
//! halfword, 0 past the image); an A instruction compiles to one row or to a micro-sequence in the
//! odd rows ([`atomic`]). No PC or target is ever misaligned (`tmis` is 0 and unread) and register
//! fields are 6 bits (x32..x63 are the sequences' virtual registers). Premises P2-P5
//! ([`check_halfword`]) are checked fail-closed when the table is built ([`halfword`]). The table
//! depends on the A mode (specs/binary-jolt/rv64imac.md C2, C8, part of the parameter set), and
//! The RV64IMAC protocol proves both: under A mode 1 ([`Rom::rv64imac`], RV64A with the 8-byte reservation granule)
//! A instructions compile to rows and micro-sequences, under A mode 0 ([`Rom::rv64imc`]) A words are
//! illegal (cause 2). The RV64IMAC prover and verifier refuse the word table ([`Rom::admit`]).
//!
//! The BitZ word table of [`Rom::new`] stays as a test oracle only: row k is the phase-0 row of the
//! T72 one-cycle table for instruction word k at byte PC 4k
//! (`onecycle_microcode.compile_instruction(words[k], 4k)[0]`), with fetch index pc[2:16]; the RV64IMAC protocol does
//! not prove it. Router selectors `q_kind`, `q_st` and `q_ld` are separate table columns read only by
//! the Routers; `nphase` is 0 on every row and is not stored.

pub mod atomic;
pub mod halfword;
pub mod rvc;

pub use halfword::{check as check_halfword, check_domain, check_p2 as check_p2_halfword, check_p3, check_p4, check_p5, ImageError};
pub use halfword::{MAX_SEQUENCE, ROWS as HALFWORD_ROWS};

/// 2^16-byte code image: 2^14 little-endian words (one word-table row per word).
pub const ROM_WORDS: usize = 1 << 14;
/// Width of the packed W-field vector (`rom-schema.json`; the RV64IMAC protocol: 196 + the 16 `mop` bits: `tmis` is
/// unread and ra1/ra2/wd are 6 bits).
pub const W_WIDTH: u32 = 212;
/// Width of the M-extension `mop` field (one-hot RV64M operation, bits 13..15 zero).
pub const MOP_WIDTH: u32 = 16;

pub const MASK: u64 = u64::MAX;

/// Result modes, bit index in the `mode` field (microcode.MODES).
pub mod mode {
    pub const ADD: u32 = 0;
    pub const ADDW: u32 = 1;
    pub const LT: u32 = 2;
    pub const AND: u32 = 3;
    pub const OR: u32 = 4;
    pub const XOR: u32 = 5;
    pub const IMM: u32 = 6;
    pub const TARGET: u32 = 7;
    pub const LINK: u32 = 8;
    pub const SHIFT: u32 = 9;
    pub const SHIFTW: u32 = 10;
    pub const LOAD: u32 = 11;
}

/// Single-bit W fields packed in `RomRow::flags`.
pub mod flag {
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
    pub const TMIS: u32 = 1 << 12;
    pub const MEM: u32 = 1 << 13;
    pub const STORE: u32 = 1 << 14;
    pub const M1: u32 = 1 << 15;
    pub const M2: u32 = 1 << 16;
    pub const M3: u32 = 1 << 17;
}

/// The 52 RV64I operations (microcode.OPS order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Lui, Auipc, Jal, Jalr, Beq, Bne, Blt, Bge, Bltu, Bgeu,
    Lb, Lh, Lw, Ld, Lbu, Lhu, Lwu, Sb, Sh, Sw, Sd,
    Addi, Slti, Sltiu, Xori, Ori, Andi, Slli, Srli, Srai,
    Add, Sub, Sll, Slt, Sltu, Xor, Srl, Sra, Or, And,
    Addiw, Slliw, Srliw, Sraiw, Addw, Subw, Sllw, Srlw, Sraw,
    Fence, Ecall, Ebreak,
}

impl Op {
    pub const ALL: [Op; 52] = [
        Op::Lui, Op::Auipc, Op::Jal, Op::Jalr, Op::Beq, Op::Bne, Op::Blt, Op::Bge, Op::Bltu, Op::Bgeu,
        Op::Lb, Op::Lh, Op::Lw, Op::Ld, Op::Lbu, Op::Lhu, Op::Lwu, Op::Sb, Op::Sh, Op::Sw, Op::Sd,
        Op::Addi, Op::Slti, Op::Sltiu, Op::Xori, Op::Ori, Op::Andi, Op::Slli, Op::Srli, Op::Srai,
        Op::Add, Op::Sub, Op::Sll, Op::Slt, Op::Sltu, Op::Xor, Op::Srl, Op::Sra, Op::Or, Op::And,
        Op::Addiw, Op::Slliw, Op::Srliw, Op::Sraiw, Op::Addw, Op::Subw, Op::Sllw, Op::Srlw, Op::Sraw,
        Op::Fence, Op::Ecall, Op::Ebreak,
    ];

    /// Upper-case mnemonic as in microcode.OPS.
    pub fn name(self) -> &'static str {
        const NAMES: [&str; 52] = [
            "LUI", "AUIPC", "JAL", "JALR", "BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "LB", "LH", "LW",
            "LD", "LBU", "LHU", "LWU", "SB", "SH", "SW", "SD", "ADDI", "SLTI", "SLTIU", "XORI", "ORI",
            "ANDI", "SLLI", "SRLI", "SRAI", "ADD", "SUB", "SLL", "SLT", "SLTU", "XOR", "SRL", "SRA", "OR",
            "AND", "ADDIW", "SLLIW", "SRLIW", "SRAIW", "ADDW", "SUBW", "SLLW", "SRLW", "SRAW", "FENCE",
            "ECALL", "EBREAK",
        ];
        NAMES[self as usize]
    }
}

/// The 13 RV64M operations (unprivileged ISA 20240411, chapter "M" Extension for Integer
/// Multiplication and Division). M-extension (specs/binary-jolt/rv64m.md M1, M2): an M word
/// compiles to the M row, whose `mop` bit [`MOp::mop_bit`] names the operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MOp {
    Mul, Mulh, Mulhsu, Mulhu, Div, Divu, Rem, Remu,
    Mulw, Divw, Divuw, Remw, Remuw,
}

impl MOp {
    pub const ALL: [MOp; 13] = [
        MOp::Mul, MOp::Mulh, MOp::Mulhsu, MOp::Mulhu, MOp::Div, MOp::Divu, MOp::Rem, MOp::Remu,
        MOp::Mulw, MOp::Divw, MOp::Divuw, MOp::Remw, MOp::Remuw,
    ];

    /// The operations in `mop` bit order (M2): MUL, MULH, MULHSU, MULHU, MULW, DIV, DIVU, REM,
    /// REMU, DIVW, DIVUW, REMW, REMUW.
    pub const MOP_ORDER: [MOp; 13] = [
        MOp::Mul, MOp::Mulh, MOp::Mulhsu, MOp::Mulhu, MOp::Mulw, MOp::Div, MOp::Divu, MOp::Rem, MOp::Remu,
        MOp::Divw, MOp::Divuw, MOp::Remw, MOp::Remuw,
    ];

    /// Bit index f of this operation in the `mop` field (M2): [`MOP_BITS`].
    pub fn mop_bit(self) -> u32 {
        MOP_BITS[self as usize]
    }

    /// The operation of a one-hot `mop` value.
    #[inline]
    pub fn from_mop(mop: u16) -> Option<MOp> {
        (mop.count_ones() == 1 && mop.trailing_zeros() < 13).then(|| Self::MOP_ORDER[mop.trailing_zeros() as usize])
    }

    /// Upper-case mnemonic.
    pub fn name(self) -> &'static str {
        const NAMES: [&str; 13] =
            ["MUL", "MULH", "MULHSU", "MULHU", "DIV", "DIVU", "REM", "REMU", "MULW", "DIVW", "DIVUW", "REMW", "REMUW"];
        NAMES[self as usize]
    }

    /// OP (0x33) or OP-32 (0x3b) with funct7 = 1, indexed by funct3; OP-32 funct3 1, 2, 3 are
    /// reserved.
    pub fn decode(raw: u32) -> Option<MOp> {
        use MOp::*;
        if raw >> 25 != 1 {
            return None;
        }
        let f3 = ((raw >> 12) & 7) as usize;
        match raw & 0x7f {
            0x33 => Some([Mul, Mulh, Mulhsu, Mulhu, Div, Divu, Rem, Remu][f3]),
            0x3b => [Some(Mulw), None, None, None, Some(Divw), Some(Divuw), Some(Remw), Some(Remuw)][f3],
            _ => None,
        }
    }

    /// rd for rs1 = `a`, rs2 = `b`. Division by zero and signed overflow follow the spec's table
    /// (quotient all ones / dividend, remainder dividend / zero); W forms read the low 32 bits
    /// and sign-extend the 32-bit result.
    pub fn eval(self, a: u64, b: u64) -> u64 {
        use MOp::*;
        let (sa, sb) = (a as i64, b as i64);
        let (wa, wb) = (a as u32, b as u32);
        match self {
            Mul => a.wrapping_mul(b),
            Mulh => ((sa as i128 * sb as i128) >> 64) as u64,
            Mulhsu => ((sa as i128 * b as i128) >> 64) as u64,
            Mulhu => ((a as u128 * b as u128) >> 64) as u64,
            Div => if b == 0 { u64::MAX } else { sa.wrapping_div(sb) as u64 },
            Divu => a.checked_div(b).unwrap_or(u64::MAX),
            Rem => if b == 0 { a } else { sa.wrapping_rem(sb) as u64 },
            Remu => a.checked_rem(b).unwrap_or(a),
            Mulw => sext32(wa.wrapping_mul(wb)),
            Divw => if wb == 0 { u64::MAX } else { sext32((wa as i32).wrapping_div(wb as i32) as u32) },
            Divuw => if wb == 0 { u64::MAX } else { sext32(wa / wb) },
            Remw => if wb == 0 { sext32(wa) } else { sext32((wa as i32).wrapping_rem(wb as i32) as u32) },
            Remuw => sext32(wa.checked_rem(wb).unwrap_or(wa)),
        }
    }
}

#[inline]
fn sext32(v: u32) -> u64 {
    v as i32 as i64 as u64
}

/// An RV64M instruction's operands (the W fields of its M-extension M row hold them as ra1 = rs2,
/// ra2 = rs1, wd = rd).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MInst {
    pub op: MOp,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
}

/// `microcode.decode`: legality and the semantic immediate (u64 two's complement).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoded {
    pub op: Option<Op>,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: u64,
    pub shamt: u8,
}

#[inline]
fn sext(value: u64, width: u32) -> u64 {
    let s = 64 - width;
    (((value << s) as i64) >> s) as u64
}

pub fn decode(raw: u32) -> Decoded {
    use Op::*;
    let r = raw as u64;
    let major = raw & 0x7f;
    let f3 = (raw >> 12) & 7;
    let f7 = raw >> 25;
    let f6 = raw >> 26;
    let op = match major {
        0x37 => Some(Lui),
        0x17 => Some(Auipc),
        0x6f => Some(Jal),
        0x67 => (f3 == 0).then_some(Jalr),
        0x63 => match f3 {
            0 => Some(Beq),
            1 => Some(Bne),
            4 => Some(Blt),
            5 => Some(Bge),
            6 => Some(Bltu),
            7 => Some(Bgeu),
            _ => None,
        },
        0x03 => [Some(Lb), Some(Lh), Some(Lw), Some(Ld), Some(Lbu), Some(Lhu), Some(Lwu), None][f3 as usize],
        0x23 => [Some(Sb), Some(Sh), Some(Sw), Some(Sd), None, None, None, None][f3 as usize],
        0x13 => match f3 {
            1 => (f6 == 0).then_some(Slli),
            5 => match f6 {
                0 => Some(Srli),
                16 => Some(Srai),
                _ => None,
            },
            0 => Some(Addi),
            2 => Some(Slti),
            3 => Some(Sltiu),
            4 => Some(Xori),
            6 => Some(Ori),
            _ => Some(Andi),
        },
        0x33 => match (f3, f7) {
            (0, 0) => Some(Add),
            (0, 32) => Some(Sub),
            (1, 0) => Some(Sll),
            (2, 0) => Some(Slt),
            (3, 0) => Some(Sltu),
            (4, 0) => Some(Xor),
            (5, 0) => Some(Srl),
            (5, 32) => Some(Sra),
            (6, 0) => Some(Or),
            (7, 0) => Some(And),
            _ => None,
        },
        0x1b => match (f3, f7) {
            (0, _) => Some(Addiw),
            (1, 0) => Some(Slliw),
            (5, 0) => Some(Srliw),
            (5, 32) => Some(Sraiw),
            _ => None,
        },
        0x3b => match (f3, f7) {
            (0, 0) => Some(Addw),
            (0, 32) => Some(Subw),
            (1, 0) => Some(Sllw),
            (5, 0) => Some(Srlw),
            (5, 32) => Some(Sraw),
            _ => None,
        },
        0x0f => (f3 == 0).then_some(Fence),
        _ if raw == 0x0000_0073 => Some(Ecall),
        _ if raw == 0x0010_0073 => Some(Ebreak),
        _ => None,
    };
    let imm = match major {
        0x37 | 0x17 => sext(r & 0xFFFF_F000, 32),
        0x6f => sext(
            ((r >> 31) << 20) | (((r >> 12) & 0xff) << 12) | (((r >> 20) & 1) << 11) | (((r >> 21) & 0x3ff) << 1),
            21,
        ),
        0x63 => sext(
            ((r >> 31) << 12) | (((r >> 7) & 1) << 11) | (((r >> 25) & 0x3f) << 5) | (((r >> 8) & 0xf) << 1),
            13,
        ),
        0x23 => sext(((r >> 25) << 5) | ((r >> 7) & 0x1f), 12),
        0x33 | 0x3b => 0,
        _ => sext(r >> 20, 12),
    };
    Decoded {
        op,
        rd: ((raw >> 7) & 31) as u8,
        rs1: ((raw >> 15) & 31) as u8,
        rs2: ((raw >> 20) & 31) as u8,
        imm,
        shamt: ((raw >> 20) & 63) as u8,
    }
}

/// One stride-1 ROM row: every binary-jolt W field (nphase omitted: always 0) and the Router selectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RomRow {
    pub imm: u64,
    pub target: u64,
    /// pc + 4 (17 bits).
    pub pc4: u32,
    /// Single-bit fields, see [`flag`].
    pub flags: u32,
    /// One-hot-or-zero result mode (12 bits, [`mode`]).
    pub mode: u16,
    pub scause: u8,
    pub ra1: u8,
    pub ra2: u8,
    pub wd: u8,
    /// Universal shift kind selector (8 bits; kinds 6, 7 never set).
    pub q_kind: u8,
    /// Store kind selector SB/SH/SW/SD (4 bits).
    pub q_st: u8,
    /// Load kind selector LB/LH/LW/LD/LBU/LHU/LWU (7 bits).
    pub q_ld: u8,
    /// M-extension W field `mop` (W bits 194..209): one-hot RV64M operation of an M row with rd != x0,
    /// else 0 (M2).
    pub mop: u16,
    /// Not a W field: the RV64M instruction of an M row (also when rd = x0 and mop = 0).
    pub m: Option<MInst>,
}

/// W fields read by the RV64IMAC circuit, in `rom-schema.json` order. The RV64IMAC protocol reads no `tmis` (the static
/// target-misalignment flag of the word table, which only the word-table oracle sets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WField {
    Live, Strap, Scause, Ebreak, Last, Ra1, Ra2, Wd, UseImm, Sub, Sgn, Jump, Jalr, BrEq, BrLt, BrInv,
    Mem, Store, M1, M2, M3, Mode, Imm, Pc4, Target, Mop,
}

/// Width of the register fields ra1, ra2, wd (the RV64IMAC protocol: 64 register cells).
pub const REG_FIELD_BITS: u32 = 6;

/// (field, schema name, width) in `rom-schema.json` order; widths sum to [`W_WIDTH`].
pub const W_FIELDS: [(WField, &str, u32); 26] = [
    (WField::Live, "live", 1),
    (WField::Strap, "strap", 1),
    (WField::Scause, "scause", 4),
    (WField::Ebreak, "ebreak", 1),
    (WField::Last, "last", 1),
    (WField::Ra1, "ra1", REG_FIELD_BITS),
    (WField::Ra2, "ra2", REG_FIELD_BITS),
    (WField::Wd, "wd", REG_FIELD_BITS),
    (WField::UseImm, "use_imm", 1),
    (WField::Sub, "sub", 1),
    (WField::Sgn, "sgn", 1),
    (WField::Jump, "jump", 1),
    (WField::Jalr, "jalr", 1),
    (WField::BrEq, "br_eq", 1),
    (WField::BrLt, "br_lt", 1),
    (WField::BrInv, "br_inv", 1),
    (WField::Mem, "mem", 1),
    (WField::Store, "store", 1),
    (WField::M1, "m1", 1),
    (WField::M2, "m2", 1),
    (WField::M3, "m3", 1),
    (WField::Mode, "mode", 12),
    (WField::Imm, "imm", 64),
    (WField::Pc4, "pc4", 17),
    (WField::Target, "target", 64),
    (WField::Mop, "mop", MOP_WIDTH),
];

impl WField {
    pub fn by_name(name: &str) -> Option<WField> {
        W_FIELDS.iter().find(|(_, n, _)| *n == name).map(|(f, _, _)| *f)
    }
}

impl RomRow {
    #[inline]
    pub fn has(&self, f: u32) -> bool {
        self.flags & f != 0
    }

    #[inline]
    fn bit(&self, f: u32) -> u64 {
        (self.flags & f != 0) as u64
    }

    /// Value of one W field.
    #[inline]
    pub fn get(&self, field: WField) -> u64 {
        match field {
            WField::Live => self.bit(flag::LIVE),
            WField::Strap => self.bit(flag::STRAP),
            WField::Scause => self.scause as u64,
            WField::Ebreak => self.bit(flag::EBREAK),
            WField::Last => self.bit(flag::LAST),
            WField::Ra1 => self.ra1 as u64,
            WField::Ra2 => self.ra2 as u64,
            WField::Wd => self.wd as u64,
            WField::UseImm => self.bit(flag::USE_IMM),
            WField::Sub => self.bit(flag::SUB),
            WField::Sgn => self.bit(flag::SGN),
            WField::Jump => self.bit(flag::JUMP),
            WField::Jalr => self.bit(flag::JALR),
            WField::BrEq => self.bit(flag::BR_EQ),
            WField::BrLt => self.bit(flag::BR_LT),
            WField::BrInv => self.bit(flag::BR_INV),
            WField::Mem => self.bit(flag::MEM),
            WField::Store => self.bit(flag::STORE),
            WField::M1 => self.bit(flag::M1),
            WField::M2 => self.bit(flag::M2),
            WField::M3 => self.bit(flag::M3),
            WField::Mode => self.mode as u64,
            WField::Imm => self.imm,
            WField::Pc4 => self.pc4 as u64,
            WField::Target => self.target,
            WField::Mop => self.mop as u64,
        }
    }

    /// The 26 W field values in schema order.
    pub fn w_fields(&self) -> [u64; 26] {
        W_FIELDS.map(|(f, _, _)| self.get(f))
    }

    /// The 212-bit W vector (schema order, each field low bit first), zero-padded to 256 bits.
    pub fn w_bits(&self) -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut off = 0u32;
        for (f, _, width) in W_FIELDS {
            let v = self.get(f);
            for k in 0..width {
                if (v >> k) & 1 == 1 {
                    let i = off + k;
                    out[(i / 64) as usize] |= 1 << (i % 64);
                }
            }
            off += width;
        }
        debug_assert_eq!(off, W_WIDTH);
        out
    }

    /// Router selector columns (q_kind, q_st, q_ld).
    #[inline]
    pub fn selectors(&self) -> (u8, u8, u8) {
        (self.q_kind, self.q_st, self.q_ld)
    }

    /// Public-ROM lemma for the `b` select: the guards br_eq and use_imm are never both set.
    /// The base definition b = XOR_c g_c x_c equals binary-jolt's select rows only under this premise.
    pub fn b_cases_exclusive(&self) -> bool {
        !(self.has(flag::BR_EQ) && self.has(flag::USE_IMM))
    }
}

/// Fail closed on a table that breaks the public-ROM lemma of [`RomRow::b_cases_exclusive`].
fn assert_b_cases_exclusive(rows: &[RomRow]) {
    if let Some(k) = rows.iter().position(|r| !r.b_cases_exclusive()) {
        panic!("ROM row {k} sets both br_eq and use_imm");
    }
}

/// Universal shift kind index of a shift operation (onecycle_router.KINDS).
fn shift_kind(op: Op) -> Option<(u8, bool)> {
    use Op::*;
    Some(match op {
        Slli => (0, true),
        Srli => (1, true),
        Srai => (2, true),
        Slliw => (3, true),
        Srliw => (4, true),
        Sraiw => (5, true),
        Sll => (0, false),
        Srl => (1, false),
        Sra => (2, false),
        Sllw => (3, false),
        Srlw => (4, false),
        Sraw => (5, false),
        _ => return None,
    })
}

/// Phase-0 row of the one-cycle table for `raw` at byte PC `pc` (aligned, below 2^16): the M-extension
/// M row for an M word, else the base row ([`compile_base`]).
pub fn compile(raw: u32, pc: u32) -> RomRow {
    match MOp::decode(raw) {
        Some(op) => {
            let d = decode(raw);
            m_row(MInst { op, rd: d.rd, rs1: d.rs1, rs2: d.rs2 }, pc)
        }
        None => compile_base(raw, pc),
    }
}

/// Row of a Jolt table ([`Rom::jolt`]) for the parcel `p` at byte PC `at`, followed by the parcel `next`: by the
/// A mode 0 rule of the halfword table, an RV64IC parcel or M word gets its RV64IMAC row with pc4 = at + 2 or at + 4,
/// every other parcel the illegal row (`strap`, cause 2). `at + 4` must fit 32 bits.
pub fn jolt_row(p: u16, next: u16, at: u32) -> RomRow {
    if rvc::is_compressed(p) {
        return i_row(&decode(rvc::expand_rvc(p).unwrap_or(0)), at, at + 2, false);
    }
    let raw = p as u32 | (next as u32) << 16;
    match MOp::decode(raw) {
        Some(op) => {
            let d = decode(raw);
            m_row(MInst { op, rd: d.rd, rs1: d.rs1, rs2: d.rs2 }, at)
        }
        None => i_row(&decode(raw), at, at + 4, false),
    }
}

/// The base row of a word (an M word is an illegal word there: the static-trap row, cause 2).
pub fn compile_base(raw: u32, pc: u32) -> RomRow {
    assert!(pc < 1 << 16 && pc & 3 == 0, "instruction PC must be an aligned image address");
    i_row(&decode(raw), pc, pc + 4, true)
}

/// The row of a decoded RV64I instruction at byte PC `pc` with sequential successor `pc4` (an
/// illegal one: the static-trap row, cause 2). `tmis`: whether the row sets the static
/// target-misalignment flag (the word table, IALIGN = 32); with IALIGN = 16 no target is
/// misaligned and the flag is 0. Register numbers may be virtual (up to 63) in sequence rows.
pub(crate) fn i_row(d: &Decoded, pc: u32, pc4: u32, tmis: bool) -> RomRow {
    use Op::*;
    let target = (pc as u64).wrapping_add(d.imm);
    let mut r = RomRow { pc4, imm: d.imm, flags: flag::LIVE | flag::LAST, ..RomRow::default() };
    // Mode flags are static and zero when the architectural write is to x0.
    let m = |k: u32| -> u16 { if d.rd != 0 { 1 << k } else { 0 } };
    let Some(op) = d.op else {
        // Illegal/reserved (and zero padding): reads x0/x0.
        r.flags |= flag::STRAP;
        r.scause = 2;
        return r;
    };
    r.ra1 = d.rs1;
    r.ra2 = d.rs2;
    let tmis = if tmis && (target >> 1) & 1 == 1 { flag::TMIS } else { 0 };
    match op {
        Ecall => {
            r.flags |= flag::STRAP;
            r.scause = 8;
        }
        Ebreak => {
            // Proof-only read of x10 for the public output.
            r.flags |= flag::STRAP | flag::EBREAK;
            r.scause = 3;
            r.ra1 = 10;
        }
        Fence => {}
        Lui => r.mode = m(mode::IMM),
        Auipc => {
            r.target = target;
            r.mode = m(mode::TARGET);
        }
        Jal => {
            r.flags |= flag::JUMP | tmis;
            r.target = target;
            r.mode = m(mode::LINK);
        }
        Jalr => {
            r.flags |= flag::JUMP | flag::JALR | flag::USE_IMM;
            r.mode = m(mode::LINK);
        }
        Beq | Bne | Blt | Bge | Bltu | Bgeu => {
            r.flags |= tmis
                | match op {
                    Beq => flag::BR_EQ,
                    Bne => flag::BR_EQ | flag::BR_INV,
                    Blt => flag::BR_LT | flag::SUB | flag::SGN,
                    Bge => flag::BR_LT | flag::BR_INV | flag::SUB | flag::SGN,
                    Bltu => flag::BR_LT | flag::SUB,
                    _ => flag::BR_LT | flag::BR_INV | flag::SUB,
                };
            r.target = target;
        }
        Lb | Lh | Lw | Ld | Lbu | Lhu | Lwu => {
            let (k, w) = match op {
                Lb => (0, 1),
                Lh => (1, 2),
                Lw => (2, 4),
                Ld => (3, 8),
                Lbu => (4, 1),
                Lhu => (5, 2),
                _ => (6, 4),
            };
            r.flags |= flag::USE_IMM | flag::MEM | align_masks(w);
            r.mode = m(mode::LOAD);
            r.q_ld = 1 << k;
        }
        Sb | Sh | Sw | Sd => {
            let (k, w) = match op {
                Sb => (0, 1),
                Sh => (1, 2),
                Sw => (2, 4),
                _ => (3, 8),
            };
            r.flags |= flag::USE_IMM | flag::MEM | flag::STORE | align_masks(w);
            r.q_st = 1 << k;
        }
        Addi | Slti | Sltiu | Xori | Ori | Andi | Add | Sub | Slt | Sltu | Xor | Or | And | Addiw | Addw
        | Subw => {
            let (md, imm, sub, sgn) = match op {
                Add => (mode::ADD, false, false, false),
                Sub => (mode::ADD, false, true, false),
                Addi => (mode::ADD, true, false, false),
                Addw => (mode::ADDW, false, false, false),
                Subw => (mode::ADDW, false, true, false),
                Addiw => (mode::ADDW, true, false, false),
                Slt => (mode::LT, false, true, true),
                Slti => (mode::LT, true, true, true),
                Sltu => (mode::LT, false, true, false),
                Sltiu => (mode::LT, true, true, false),
                And => (mode::AND, false, false, false),
                Andi => (mode::AND, true, false, false),
                Or => (mode::OR, false, false, false),
                Ori => (mode::OR, true, false, false),
                Xor => (mode::XOR, false, false, false),
                _ => (mode::XOR, true, false, false),
            };
            if imm {
                r.flags |= flag::USE_IMM;
            }
            if sub {
                r.flags |= flag::SUB;
            }
            if sgn {
                r.flags |= flag::SGN;
            }
            r.mode = m(md);
        }
        _ => {
            // One row reading original guest rs1/rs2 and writing rd once (onecycle _shift_entry).
            let (kind, immediate) = shift_kind(op).expect("shift operation");
            if immediate {
                r.flags |= flag::USE_IMM;
            }
            r.mode = m(if kind < 3 { mode::SHIFT } else { mode::SHIFTW });
            r.q_kind = 1 << kind;
        }
    }
    // A disabled write has zero destination.
    r.wd = if r.mode != 0 { d.rd } else { 0 };
    r
}

/// The M-extension M row (M2): ra1 = rs2, ra2 = rs1 (the CPU adder computes rv1 + (2^64 - 1) = y - 1),
/// wd = rd, use_imm = 1, imm = 2^64 - 1, every control and memory field 0, mode = 0, pc4 = pc + 4,
/// mop = e_op if rd != x0 (else 0: the word writes nothing and continues at pc + 4).
pub fn m_row(m: MInst, pc: u32) -> RomRow {
    RomRow {
        imm: u64::MAX,
        target: 0,
        pc4: pc + 4,
        flags: flag::LIVE | flag::LAST | flag::USE_IMM,
        mode: 0,
        scause: 0,
        ra1: m.rs2,
        ra2: m.rs1,
        wd: m.rd,
        q_kind: 0,
        q_st: 0,
        q_ld: 0,
        mop: if m.rd != 0 { 1 << m.op.mop_bit() } else { 0 },
        m: Some(m),
    }
}

/// Premise P2 (M2, review findings 1, 7), fail closed, per word class:
/// - every row: mop has at most one bit set and bits 13..15 are 0;
/// - a non-M word (illegal words and the zero padding included) keeps its base row (mop = 0);
/// - an M word is the M row, field by field: live = last = 1, use_imm = 1, imm = 2^64 - 1,
///   ra1 = rs2, ra2 = rs1, wd = rd, every other flag 0 (strap, sub, sgn, br_eq, control, memory),
///   scause = 0, mode = 0, pc4 = pc + 4, target = 0, no Router selector, and mop = e_op (the
///   [`MOp::MOP_ORDER`] bit of its decoded operation) if rd != x0, mop = 0 if rd = x0.
pub fn check_p2(words: &[u32], rows: &[RomRow]) -> Result<(), String> {
    for (k, (&raw, r)) in words.iter().zip(rows).enumerate() {
        let pc = 4 * k as u32;
        if r.mop.count_ones() > 1 || r.mop >> 13 != 0 {
            return Err(format!("ROM row {k}: mop is not one-hot over 13 operations"));
        }
        match MOp::decode(raw) {
            None => {
                if r.mop != 0 || r.m.is_some() || *r != compile_base(raw, pc) {
                    return Err(format!("ROM row {k}: a non-M word must keep its base row"));
                }
            }
            Some(op) => {
                let d = decode(raw);
                let want_mop = if d.rd != 0 { 1u16 << MOP_BITS[op as usize] } else { 0 };
                let ok = r.flags == flag::LIVE | flag::LAST | flag::USE_IMM
                    && r.imm == u64::MAX
                    && (r.ra1, r.ra2, r.wd) == (d.rs2, d.rs1, d.rd)
                    && r.scause == 0
                    && r.mode == 0
                    && r.pc4 == pc + 4
                    && r.target == 0
                    && (r.q_kind, r.q_st, r.q_ld) == (0, 0, 0)
                    && r.mop == want_mop
                    && r.m == Some(MInst { op, rd: d.rd, rs1: d.rs1, rs2: d.rs2 });
                if !ok {
                    return Err(format!("ROM row {k}: an M word must compile to its M row"));
                }
            }
        }
    }
    Ok(())
}

/// The mop bit of each [`MOp`] (indexed by the enum's declaration order Mul, Mulh, Mulhsu, Mulhu,
/// Div, Divu, Rem, Remu, Mulw, Divw, Divuw, Remw, Remuw), M2's order: MUL 0, MULH 1, MULHSU 2,
/// MULHU 3, MULW 4, DIV 5, DIVU 6, REM 7, REMU 8, DIVW 9, DIVUW 10, REMW 11, REMUW 12. The one
/// explicit table between the two orders (review finding 2): `mop_bit` and `from_mop`
/// are defined from it and `MOP_ORDER` is its inverse (checked by a test).
pub const MOP_BITS: [u32; 13] = [0, 1, 2, 3, 5, 6, 7, 8, 4, 9, 10, 11, 12];

/// The op-set mask of every M operation (bits 0..12 of `mop`).
pub const MOP_ALL: u16 = (1 << 13) - 1;

fn align_masks(width: u32) -> u32 {
    (if width >= 2 { flag::M1 } else { 0 }) | (if width >= 4 { flag::M2 } else { 0 }) | (if width >= 8 { flag::M3 } else { 0 })
}

/// Why the RV64IMAC prover and verifier refuse an image outside the domain of its A mode ([`check_domain`]).
pub const OUTSIDE_DOMAIN: &str = "the image is outside the domain of its A mode (more than 2^14 words, or A parcels needing more than the 2^15 odd rows)";

/// The A mode of a halfword table (specs/binary-jolt/rv64imac.md C8): a byte of the parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AMode {
    /// A mode 0: every A word is an illegal instruction (cause 2): RV64IMC.
    Illegal = 0,
    /// A mode 1: RV64A (Zaamo, Zalrsc) with the aligned 8-byte reservation granule (C1, Sail's rule):
    /// AMOSWAP rows and micro-sequences in the odd rows.
    Rv64a = 1,
}

/// How a table maps PCs to rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// BitZ (RV64IM, IALIGN = 32): 2^14 rows, row k at byte PC 4k, fetch index pc[2:16]. A test
    /// oracle in the RV64IMAC protocol, never proved.
    Word,
    /// RV64IMAC (RV64IMAC, IALIGN = 16): 2^16 rows, row k at byte PC k, fetch index pc[0:16]
    /// ([`Rom::rv64imac`]). The table the RV64IMAC protocol proves.
    Halfword,
    /// J2, execute-only (`crate::jolt_eei`): the Jolt-compatible table of a Jolt guest's code image, row k
    /// at byte PC 0x8000_0000 + 2k ([`Rom::jolt`]). Never proved: the RV64IMAC protocol refuses it ([`JOLT_EXECUTE_ONLY`]).
    Jolt,
}

/// Why the RV64IMAC prover and verifier refuse a word table: it is the BitZ oracle.
pub const WORD_TABLE: &str = "the word table (IALIGN = 32) is a test oracle: the RV64IMAC protocol proves the halfword table";

/// Why the RV64IMAC prover and verifier refuse a Jolt table ([`Layout::Jolt`]): the Jolt-compatible mode is execute-only.
pub const JOLT_EXECUTE_ONLY: &str = "Jolt-compatible images (jolt_eei) are execute-only: the RV64IMAC protocol proves the halfword table of its own EEI";

/// Byte PC of row 0 of a Jolt table (Jolt's RAM_START_ADDRESS, where guest code is linked).
pub const JOLT_BASE: u64 = 0x8000_0000;

/// The public table of a program image (zero-padded to 2^14 words). Its fields are only set by
/// the constructors, so the layout always matches the rows.
pub struct Rom {
    words: Vec<u32>,
    rows: Vec<RomRow>,
    layout: Layout,
    /// The halfword table's A mode (`Illegal` for the word table, where A words are illegal too).
    a_mode: AMode,
    /// Even PCs whose 32-bit parcel decodes as A (halfword table; 0 for the word table).
    a_parcels: usize,
}

impl Rom {
    /// The BitZ word table: compiles every row, including illegal-word and zero-padding rows, and
    /// panics if any row breaks the public-ROM lemma (prover and verifier build the same table).
    pub fn new(words: &[u32]) -> Rom {
        assert!(words.len() <= ROM_WORDS, "at most 2^14 instruction words");
        let mut w = words.to_vec();
        w.resize(ROM_WORDS, 0);
        let rows: Vec<RomRow> = w.iter().enumerate().map(|(k, &raw)| compile(raw, 4 * k as u32)).collect();
        assert_b_cases_exclusive(&rows);
        if let Err(e) = check_p2(&w, &rows) {
            panic!("{e}");
        }
        Rom { words: w, rows, layout: Layout::Word, a_mode: AMode::Illegal, a_parcels: 0 }
    }

    /// The RV64IMAC halfword table of an image (A mode 1: AMOSWAP rows and micro-sequences), for
    /// images with A instructions; an image outside A mode 1's domain is an error.
    pub fn rv64imac(words: &[u32]) -> Result<Rom, ImageError> {
        Rom::halfword(words, AMode::Rv64a)
    }

    /// The halfword table under A mode 0, where every A word is the illegal row (RV64IMC). Every
    /// image of at most 2^14 words has one.
    pub fn rv64imc(words: &[u32]) -> Result<Rom, ImageError> {
        Rom::halfword(words, AMode::Illegal)
    }

    /// The halfword table of an image under A mode `a` (the 2^14 little-endian words, so the
    /// program-image digest is unchanged; [`halfword`]). An error, never a panic, for any image:
    /// more than 2^14 words, A parcels needing more than the 2^15 odd rows (A mode 1, outside the
    /// image domain), or a row breaking the public-ROM lemma or P2-P5 (a compiler defect).
    pub fn halfword(words: &[u32], a: AMode) -> Result<Rom, ImageError> {
        check_domain(words, a)?;
        let mut w = words.to_vec();
        w.resize(ROM_WORDS, 0);
        let rows = halfword::compile(&w, a)?;
        if let Some(k) = rows.iter().position(|r| !r.b_cases_exclusive()) {
            return Err(ImageError::Premise(format!("ROM row {k} sets both br_eq and use_imm")));
        }
        // The Router selector columns Shout reads: q_kind and q_ld are 8 columns (u8), q_st 4.
        if let Some(k) = rows.iter().position(|r| r.q_st >> 4 != 0) {
            return Err(ImageError::Premise(format!("ROM row {k} selects a store kind outside the 4 store columns")));
        }
        halfword::check(&w, &rows).map_err(ImageError::Premise)?;
        let a_parcels = halfword::a_parcels(&w);
        Ok(Rom { words: w, rows, layout: Layout::Halfword, a_mode: a, a_parcels })
    }

    /// J2's execute-only Jolt table ([`Layout::Jolt`]) of a code image whose little-endian `words` start at
    /// [`JOLT_BASE`] (`crate::jolt_eei`): row k compiles the parcel at byte PC `JOLT_BASE + 2k` by the A mode 0
    /// rule of the halfword table (an RV64IC parcel or M word to its RV64IMAC row with pc4 = pc + 2 or pc + 4, the
    /// upper half read as 0 past the image; every other parcel to the illegal row, `strap` with cause 2). The
    /// Jolt EEI runs its own semantics on the `strap` rows (ECALL, EBREAK, A, CSR, MRET, Jolt's 0x5B and inline
    /// instructions). The RV64IMAC prover, verifier and statement refuse it ([`JOLT_EXECUTE_ONLY`]). An image whose
    /// rows' successors would not fit 32 bits (pc4) is an error.
    pub fn jolt(words: &[u32]) -> Result<Rom, String> {
        let bytes = 4 * words.len() as u64;
        if JOLT_BASE + bytes + 4 > 1 << 32 {
            return Err(format!("a Jolt code image ends below 2^32 - 4 (pc4 is 32 bits): {bytes} bytes from {JOLT_BASE:#x}"));
        }
        let parcel = |pc: u64| words.get((pc / 4) as usize).map_or(0, |&w| (w >> (8 * (pc & 2))) as u16);
        let rows = (0..bytes).step_by(2).map(|pc| jolt_row(parcel(pc), parcel(pc + 2), (JOLT_BASE + pc) as u32)).collect();
        Ok(Rom { words: words.to_vec(), rows, layout: Layout::Jolt, a_mode: AMode::Illegal, a_parcels: 0 })
    }

    /// The 2^14 image words (the program-image digest's input).
    #[inline]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Every row, indexed by the fetch index of the layout.
    #[inline]
    pub fn rows(&self) -> &[RomRow] {
        &self.rows
    }

    #[inline]
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Why the RV64IMAC protocol does not prove this table, if it does not: a word table (the BitZ
    /// oracle). Both A modes of the halfword table are proved. Prover and verifier compute it from
    /// their own table.
    pub fn refusal(&self) -> Option<&'static str> {
        match self.layout {
            Layout::Word => Some(WORD_TABLE),
            Layout::Halfword => None,
            Layout::Jolt => Some(JOLT_EXECUTE_ONLY),
        }
    }

    /// The image domain rule of the table's A mode ([`check_domain`]) on its image: always holds for a
    /// constructed table (the constructors check it first); [`Rom::admit`] re-runs it. A Jolt table has no
    /// RV64IMAC domain (its refusal is [`JOLT_EXECUTE_ONLY`]).
    pub fn domain(&self) -> Result<(), ImageError> {
        match self.layout {
            Layout::Jolt => Ok(()),
            _ => check_domain(&self.words, self.a_mode),
        }
    }

    /// Whether the RV64IMAC prover and verifier take this table, the one check both run before anything
    /// is proved (`Public::check`, `Statement::new`): the image is in the domain of the table's A mode
    /// ([`OUTSIDE_DOMAIN`]), then the table is not the word-table oracle ([`Rom::refusal`]).
    pub fn admit(&self) -> Result<(), &'static str> {
        self.domain().map_err(|_| OUTSIDE_DOMAIN)?;
        self.refusal().map_or(Ok(()), Err)
    }

    /// The table's A mode (the parameter-set byte, C8).
    pub fn a_mode(&self) -> AMode {
        self.a_mode
    }

    /// Whether the RV64IMAC protocol proves this table ([`Rom::refusal`]).
    pub fn provable(&self) -> bool {
        self.refusal().is_none()
    }

    /// Even PCs whose 32-bit parcel decodes as A, including parcels that start inside another
    /// instruction or in data (0 for the word table); under A mode 0 they are illegal rows.
    pub fn a_parcels(&self) -> usize {
        self.a_parcels
    }

    /// The byte PC of row `k`.
    #[inline]
    pub fn row_pc(&self, k: usize) -> u32 {
        match self.layout {
            Layout::Word => 4 * k as u32,
            Layout::Halfword => k as u32,
            Layout::Jolt => (JOLT_BASE + 2 * k as u64) as u32,
        }
    }

    /// The 16-bit parcel at even byte PC `pc` (0 past the image).
    pub fn parcel(&self, pc: u32) -> u16 {
        let at = match self.layout {
            Layout::Jolt => (pc as u64).wrapping_sub(JOLT_BASE) as usize,
            _ => pc as usize,
        };
        halfword::parcel(&self.words, at)
    }

    /// Rows that belong to an A micro-sequence outside the guest PCs (the live odd rows).
    pub fn sequence_rows(&self) -> usize {
        match self.layout {
            Layout::Word | Layout::Jolt => 0,
            Layout::Halfword => self.rows.iter().skip(1).step_by(2).filter(|r| r.has(flag::LIVE)).count(),
        }
    }

    #[inline]
    pub fn row(&self, k: usize) -> &RomRow {
        &self.rows[k]
    }

    /// The image's set of M operations (ROM specialization): the OR of every ROM row's `mop`
    /// field, a mask over the M2 bit order ([`MOP_ALL`] is every operation). Public: prover and
    /// verifier compute it from the program image. Words with rd = x0 (mop = 0) contribute
    /// nothing; dead code contributes.
    pub fn m_ops(&self) -> u16 {
        self.rows.iter().fold(0, |acc, r| acc | r.mop)
    }

    /// RV64M instructions of the image as (byte PC, instruction), ascending. In the halfword table
    /// every 32-bit parcel that decodes as M counts, including ones that start inside another
    /// instruction (plan Q7).
    pub fn m_instructions(&self) -> impl Iterator<Item = (u32, MInst)> + '_ {
        self.rows.iter().enumerate().filter_map(|(k, r)| r.m.map(|m| (self.row_pc(k), m)))
    }
}

/// Raw RV64I encoders (isa_fixtures.py), for tests and benchmarks.
pub mod enc {
    pub fn iword(major: u32, f3: u32, imm: i32, rd: u32, rs1: u32) -> u32 {
        major | (rd << 7) | (f3 << 12) | (rs1 << 15) | (((imm as u32) & 4095) << 20)
    }
    pub fn rword(f3: u32, upper: u32, word: bool, rd: u32, rs1: u32, rs2: u32) -> u32 {
        (if word { 0x3b } else { 0x33 }) | (rd << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | (upper << 25)
    }
    pub fn sword(f3: u32, imm: i32, rs1: u32, rs2: u32) -> u32 {
        let i = imm as u32;
        0x23 | ((i & 31) << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | (((i >> 5) & 127) << 25)
    }
    pub fn bword(f3: u32, imm: i32, rs1: u32, rs2: u32) -> u32 {
        let i = imm as u32;
        0x63 | (((i >> 11) & 1) << 7) | (((i >> 1) & 15) << 8) | (f3 << 12) | (rs1 << 15) | (rs2 << 20)
            | (((i >> 5) & 63) << 25) | (((i >> 12) & 1) << 31)
    }
    pub fn jword(imm: i32, rd: u32) -> u32 {
        let i = imm as u32;
        0x6f | (rd << 7) | (((i >> 12) & 255) << 12) | (((i >> 11) & 1) << 20) | (((i >> 1) & 1023) << 21)
            | (((i >> 20) & 1) << 31)
    }
    pub fn lui(rd: u32, imm20: u32) -> u32 {
        0x37 | (rd << 7) | (imm20 << 12)
    }
    pub fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
        iword(0x13, 0, imm, rd, rs1)
    }
    /// RV64M word (OP or OP-32, funct7 = 1).
    pub fn mword(op: super::MOp, rd: u32, rs1: u32, rs2: u32) -> u32 {
        let k = op as u32;
        let (f3, word) = if k < 8 { (k, false) } else { ([0, 4, 5, 6, 7][(k - 8) as usize], true) };
        rword(f3, 1, word, rd, rs1, rs2)
    }
    /// RV64A word (opcode 0x2F).
    pub fn aword(op: super::atomic::AOp, rd: u32, rs1: u32, rs2: u32, aq: bool, rl: bool) -> u32 {
        let f3 = if op.wide() { 3 } else { 2 };
        0x2f | (rd << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | ((rl as u32) << 25) | ((aq as u32) << 26) | (op.funct5() << 27)
    }
    pub const EBREAK: u32 = 0x0010_0073;
    pub const NOP: u32 = 0x13;

    /// test_datapath_rv64imac loop-with-memory program; `count` (12-bit signed in the T73 test) is set
    /// with LUI+ADDI so long runs fit the 2^20-word RAM (8 bytes walked per iteration from 6000).
    pub fn loop_program(count: u32) -> Vec<u32> {
        let mut w = if count < 2048 {
            vec![addi(1, 0, count as i32)]
        } else {
            let lo = ((count & 0xfff) as i32) << 20 >> 20;
            let hi = count.wrapping_sub(lo as u32) >> 12;
            vec![lui(1, hi), addi(1, 1, lo)]
        };
        w.extend([addi(2, 0, 0), addi(3, 0, 2000), addi(3, 3, 2000), addi(3, 3, 2000)]);
        let top = w.len() as i32;
        w.extend([
            sword(3, 0, 3, 2),
            iword(0x03, 3, 0, 4, 3),
            rword(0, 0, false, 2, 2, 4),
            addi(2, 2, 7),
            iword(0x13, 1, 3, 5, 2),
            rword(4, 0, false, 2, 2, 5),
            addi(3, 3, 8),
            addi(1, 1, -1),
        ]);
        let here = w.len() as i32;
        w.push(bword(1, 4 * (top - here), 1, 0));
        w.extend([addi(10, 2, 0), EBREAK]);
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_row_sets_both_b_guards() {
        // Every major opcode with random fields, raw random words, and the zero padding rows.
        let mut rng = crate::protocol::TestRng(0xb5e1);
        let majors = [0x37, 0x17, 0x6f, 0x67, 0x63, 0x03, 0x23, 0x13, 0x33, 0x1b, 0x3b, 0x0f, 0x73];
        let mut words: Vec<u32> = (0..ROM_WORDS / 2)
            .map(|k| {
                let r = rng.next_u64() as u32;
                if k % 8 == 7 { r } else { (r & !0x7f) | majors[k % majors.len()] }
            })
            .collect();
        words.extend([0, u32::MAX, enc::EBREAK, 0x73, enc::bword(0, 8, 1, 2), enc::addi(1, 2, 3)]);
        let rom = Rom::new(&words);
        assert!(rom.rows.iter().all(RomRow::b_cases_exclusive));
        let count = |f: u32| rom.rows.iter().filter(|r| r.has(f)).count();
        assert!(count(flag::BR_EQ) > 100 && count(flag::USE_IMM) > 1000, "both guards occur");
        let padding = rom.row(ROM_WORDS - 1);
        assert!(padding.has(flag::STRAP) && !padding.has(flag::BR_EQ) && !padding.has(flag::USE_IMM));
    }

    /// Review finding 2: each of the 13 M encodings maps to its M2 mop bit, the bit maps
    /// back to the operation, and the executed M row computes `MOp::eval`.
    #[test]
    fn mop_bits_pin_the_m2_order_and_the_m_row_evaluates_the_op() {
        let names = ["MUL", "MULH", "MULHSU", "MULHU", "MULW", "DIV", "DIVU", "REM", "REMU", "DIVW", "DIVUW", "REMW", "REMUW"];
        for (bit, name) in names.iter().enumerate() {
            let op = MOp::ALL.into_iter().find(|o| o.name() == *name).unwrap();
            assert_eq!(op.mop_bit() as usize, bit, "{name}");
            assert_eq!(MOp::MOP_ORDER[bit], op);
            assert_eq!(MOp::from_mop(1 << bit), Some(op));
            // The encoding decodes to the op and its row carries the bit (rd != 0) or 0 (rd = 0).
            let raw = enc::mword(op, 5, 6, 7);
            assert_eq!(MOp::decode(raw), Some(op));
            let row = compile(raw, 8);
            assert_eq!((row.mop, row.ra1, row.ra2, row.wd), (1 << bit, 7, 6, 5));
            assert_eq!(compile(enc::mword(op, 0, 6, 7), 8).mop, 0);
            // Executed: x5 = op(x6, x7).
            for (x, y) in [(7u64, 2u64), (u64::MAX, 3), (1 << 63, u64::MAX), (0x1234_5678_9abc_def0, 0), (5, 0xffff_fff0)] {
                let mut init = crate::exec::Init::with_memory(vec![]);
                init.registers[6] = x;
                init.registers[7] = y;
                let tr = crate::exec::run(&[enc::addi(1, 1, 0), raw, enc::EBREAK], 4, &init).unwrap();
                assert_eq!(tr.machine.regs[5], op.eval(x, y), "{name} x={x:#x} y={y:#x}");
            }
        }
        for mop in [0u16, 3, 1 << 13, 1 << 15, 0xffff] {
            assert_eq!(MOp::from_mop(mop), None);
        }
    }

    /// P2 per word class (review finding 1): non-M words keep the base row, M words with
    /// rd != x0 get the M row with mop = e_op, with rd = x0 the M row with mop = 0 (not a trap).
    #[test]
    fn p2_holds_per_word_class_and_rom_new_fails_closed() {
        let mut rng = crate::protocol::TestRng(0x9e2);
        let mut words: Vec<u32> = Vec::new();
        for op in MOp::ALL {
            for _ in 0..20 {
                let (rd, rs1, rs2) = ((rng.next_u64() % 32) as u32, (rng.next_u64() % 32) as u32, (rng.next_u64() % 32) as u32);
                words.push(enc::mword(op, rd, rs1, rs2));
            }
            words.push(enc::mword(op, 0, 3, 4));
        }
        // Reserved OP-32 funct7 = 1 encodings stay illegal words; raw random words; padding.
        for f3 in [1u32, 2, 3] {
            words.push(enc::rword(f3, 1, true, 5, 6, 7));
        }
        words.extend((0..2000).map(|_| rng.next_u64() as u32));
        words.extend([0, u32::MAX, enc::EBREAK]);
        let rom = Rom::new(&words);
        for (k, &raw) in rom.words.iter().enumerate() {
            let r = rom.row(k);
            match MOp::decode(raw) {
                None => assert_eq!((*r, r.mop), (compile_base(raw, 4 * k as u32), 0)),
                Some(op) => {
                    let rd = (raw >> 7) & 31;
                    assert!(!r.has(flag::STRAP) && r.has(flag::USE_IMM) && r.imm == u64::MAX && r.mode == 0);
                    assert_eq!(r.mop, if rd != 0 { 1 << op.mop_bit() } else { 0 });
                }
            }
        }
        for f3 in [1u32, 2, 3] {
            assert!(compile(enc::rword(f3, 1, true, 5, 6, 7), 0).has(flag::STRAP));
        }
        // Fail closed: a row breaking P2 is refused.
        let w = vec![enc::mword(MOp::Div, 5, 6, 7), enc::addi(1, 2, 3), enc::mword(MOp::Mul, 0, 1, 2)];
        let good = Rom::new(&w);
        let mut w2 = w.clone();
        w2.resize(ROM_WORDS, 0);
        let mut bad = good.rows.clone();
        bad[0].mop = 1 << 4; // DIV read as MULW
        assert!(check_p2(&w2, &bad).is_err());
        let mut bad = good.rows.clone();
        bad[1].mop = 1;
        assert!(check_p2(&w2, &bad).is_err());
        let mut bad = good.rows.clone();
        bad[2] = compile_base(w[2], 8); // the static-trap row for rd = x0
        assert!(check_p2(&w2, &bad).is_err());
        let mut bad = good.rows.clone();
        bad[0].mop |= 1 << 13;
        assert!(check_p2(&w2, &bad).is_err());
        assert!(check_p2(&w2, &good.rows).is_ok());
    }

    #[test]
    #[should_panic(expected = "ROM row 0 sets both br_eq and use_imm")]
    fn a_row_with_both_b_guards_is_refused() {
        let mut rows = Rom::new(&[enc::bword(0, 8, 1, 2)]).rows;
        assert!(rows[0].has(flag::BR_EQ));
        rows[0].flags |= flag::USE_IMM;
        assert_b_cases_exclusive(&rows);
    }
}
