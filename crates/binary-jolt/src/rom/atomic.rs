//! RV64A (Zaamo + Zalrsc) on the one-row-per-PC machine (docs/rv64imac-plan.md §1.2, §1.4, §3.3).
//!
//! One hart: aq/rl are no-ops, an AMO is its load, operation and store in program order with
//! nothing interleaved, and the reservation is one hidden register. Every A instruction compiles to
//! ordinary RV64I rows:
//! - AMOSWAP.W/D is one row at its PC: a load into rd and a store of rs2 at the same address (the
//!   RAM word is read once and written once, so the load and store Routers both see the old word);
//! - the other AMOs, LR and SC are micro-sequences: the entry row at the instruction's PC, the
//!   other rows in odd ROM slots, which guest code cannot reach (IALIGN = 16 and JALR clears bit
//!   0), linked through each row's `pc4`; the last row continues at PC + 4. Temporaries and the
//!   reservation live in the virtual registers x32..x63, which only sequence rows address.
//!
//! Traps happen only at the entry row, at the architectural PC: the entry row is the access's load
//! (an AMO or SC entry also sets the W bit `store` with q_st = 0, so a misaligned address reports
//! cause 6 rather than 4, and nothing is written), and every later memory row uses the same base
//! register, offset 0 and width. No row before the last writes a guest register, so a sequence
//! changes guest state only in its last row; sequences contain no M row and no control row.
//!
//! Reservation (§1.4, Q1, frozen after M2's Sail-signature check): [`VRES`] holds the tag of the
//! aligned 8-byte granule of the last LR, `rs1 | 7` for LR.W and LR.D alike (the address is
//! aligned, so the tag is `(rs1 & !7) | 7`, never 0), or 0 for no reservation (address 0 is valid
//! RAM). Every SC clears it, succeeding or not; ordinary loads and stores leave it alone. SC
//! succeeds iff the reservation is the granule of its own address (`rs1 | 7`), whatever the two
//! widths: LR.W or LR.D at A covers SC.W at A & !7 and (A & !7) + 4 and SC.D at A & !7. This is
//! sail-riscv 0.10's rule with `reservation_set_size_exp` 3 (the ACT4 S2 signatures, plan §10 M2).
//! A failed SC stores the old value back: memory is unchanged.
use super::{flag, i_row, Decoded, Op, RomRow};

/// Virtual registers of the sequences (x32..x63 are never addressed by guest rows, premise P5).
pub const V0: u8 = 32;
pub const V1: u8 = 33;
pub const V2: u8 = 34;
pub const V3: u8 = 35;
/// The reservation tag.
pub const VRES: u8 = 63;
/// Reservation tag low bits: `rs1 | TAG` after LR.W and LR.D (the aligned 8-byte granule of the
/// LR's address with its three low bits set).
pub const TAG: i64 = 7;

/// Operation kinds, in funct5 table order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AKind {
    Lr, Sc, Swap, Add, Xor, And, Or, Min, Max, Minu, Maxu,
}

const KINDS: [AKind; 11] = [
    AKind::Lr, AKind::Sc, AKind::Swap, AKind::Add, AKind::Xor, AKind::And, AKind::Or, AKind::Min, AKind::Max,
    AKind::Minu, AKind::Maxu,
];
/// funct5 (instruction bits 31:27) of each kind.
const FUNCT5: [u32; 11] = [0b00010, 0b00011, 0b00001, 0b00000, 0b00100, 0b01100, 0b01000, 0b10000, 0b10100, 0b11000, 0b11100];

/// The 22 RV64A instructions (unprivileged ISA 20240411, chapter "A" Extension for Atomic
/// Instructions): opcode AMO (0x2F), funct3 010 (.W) or 011 (.D).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AOp {
    LrW, ScW, AmoswapW, AmoaddW, AmoxorW, AmoandW, AmoorW, AmominW, AmomaxW, AmominuW, AmomaxuW,
    LrD, ScD, AmoswapD, AmoaddD, AmoxorD, AmoandD, AmoorD, AmominD, AmomaxD, AmominuD, AmomaxuD,
}

impl AOp {
    pub const ALL: [AOp; 22] = [
        AOp::LrW, AOp::ScW, AOp::AmoswapW, AOp::AmoaddW, AOp::AmoxorW, AOp::AmoandW, AOp::AmoorW, AOp::AmominW,
        AOp::AmomaxW, AOp::AmominuW, AOp::AmomaxuW, AOp::LrD, AOp::ScD, AOp::AmoswapD, AOp::AmoaddD, AOp::AmoxorD,
        AOp::AmoandD, AOp::AmoorD, AOp::AmominD, AOp::AmomaxD, AOp::AmominuD, AOp::AmomaxuD,
    ];

    pub fn new(kind: AKind, wide: bool) -> AOp {
        Self::ALL[kind as usize + 11 * wide as usize]
    }

    pub fn kind(self) -> AKind {
        KINDS[self as usize % 11]
    }

    /// .D (doubleword) rather than .W.
    pub fn wide(self) -> bool {
        self as usize >= 11
    }

    /// Access width in bytes.
    pub fn bytes(self) -> u32 {
        if self.wide() { 8 } else { 4 }
    }

    pub fn funct5(self) -> u32 {
        FUNCT5[self as usize % 11]
    }

    /// Upper-case mnemonic, e.g. "AMOADD.W".
    pub fn name(self) -> &'static str {
        const NAMES: [&str; 22] = [
            "LR.W", "SC.W", "AMOSWAP.W", "AMOADD.W", "AMOXOR.W", "AMOAND.W", "AMOOR.W", "AMOMIN.W", "AMOMAX.W",
            "AMOMINU.W", "AMOMAXU.W", "LR.D", "SC.D", "AMOSWAP.D", "AMOADD.D", "AMOXOR.D", "AMOAND.D", "AMOOR.D",
            "AMOMIN.D", "AMOMAX.D", "AMOMINU.D", "AMOMAXU.D",
        ];
        NAMES[self as usize]
    }
}

/// The A oracle (tests only: the executor runs the sequences, never this): what an instruction
/// leaves in memory and in rd.
#[cfg(test)]
impl AOp {
    /// The memory value the instruction leaves at its address (its low [`AOp::bytes`] bytes; a .W
    /// value is zero-extended) from the old value `old` there and `src` = rs2: the AMO's result,
    /// `old` for LR (nothing is written) and `src` for a successful SC.
    pub fn eval(self, old: u64, src: u64) -> u64 {
        let mask = if self.wide() { u64::MAX } else { 0xffff_ffff };
        let (o, s) = (old & mask, src & mask);
        let signed = |v: u64| if self.wide() { v as i64 } else { v as u32 as i32 as i64 };
        let v = match self.kind() {
            AKind::Lr => o,
            AKind::Sc | AKind::Swap => s,
            AKind::Add => o.wrapping_add(s),
            AKind::Xor => o ^ s,
            AKind::And => o & s,
            AKind::Or => o | s,
            AKind::Min => if signed(o) <= signed(s) { o } else { s },
            AKind::Max => if signed(o) >= signed(s) { o } else { s },
            AKind::Minu => o.min(s),
            AKind::Maxu => o.max(s),
        };
        v & mask
    }

    /// rd of an AMO or LR: the old value sign-extended from the access width.
    pub fn loaded(self, old: u64) -> u64 {
        if self.wide() { old } else { old as u32 as i32 as i64 as u64 }
    }
}

/// An RV64A instruction. aq and rl are decoded and ignored (one hart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AInst {
    pub op: AOp,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub aq: bool,
    pub rl: bool,
}

impl AInst {
    /// The 0x2F space: funct3 010 or 011 with one of the 11 funct5 values, LR only with rs2 = 0.
    /// Every other word of the space is illegal (Zabha's funct3 000/001, Zacas's funct5 00101 and
    /// the unassigned funct5 values included).
    pub fn decode(raw: u32) -> Option<AInst> {
        if raw & 0x7f != 0x2f {
            return None;
        }
        let wide = match (raw >> 12) & 7 {
            2 => false,
            3 => true,
            _ => return None,
        };
        let k = FUNCT5.iter().position(|&f| f == raw >> 27)?;
        let rs2 = ((raw >> 20) & 31) as u8;
        if KINDS[k] == AKind::Lr && rs2 != 0 {
            return None;
        }
        Some(AInst {
            op: AOp::new(KINDS[k], wide),
            rd: ((raw >> 7) & 31) as u8,
            rs1: ((raw >> 15) & 31) as u8,
            rs2,
            aq: (raw >> 26) & 1 == 1,
            rl: (raw >> 25) & 1 == 1,
        })
    }

    /// The rows of the instruction, the first at its PC (plan §3.3).
    pub fn sequence(&self) -> Vec<Micro> {
        use Op::*;
        let (rd, rs1, rs2, wide) = (self.rd, self.rs1, self.rs2, self.op.wide());
        let (load, store) = if wide { (Ld, Sd) } else { (Lw, Sw) };
        let entry = |store_cause: bool| Micro {
            op: load,
            rd: V0,
            rs1,
            rs2: 0,
            imm: 0,
            extra: if store_cause { Extra::StoreCause } else { Extra::None },
        };
        // rd <- the old value, M <- src, at rs1 (one RAM read and one increment).
        let swap = |src: u8| Micro { op: load, rd, rs1, rs2: src, imm: 0, extra: Extra::Swap };
        match self.op.kind() {
            AKind::Swap => vec![swap(rs2)],
            k @ (AKind::Add | AKind::Xor | AKind::And | AKind::Or) => {
                let op = match k {
                    AKind::Add => Op::Add,
                    AKind::Xor => Op::Xor,
                    AKind::And => Op::And,
                    _ => Op::Or,
                };
                vec![entry(true), r(op, V1, V0, rs2), swap(V1)]
            }
            k @ (AKind::Min | AKind::Max | AKind::Minu | AKind::Maxu) => {
                let mut s = vec![entry(true)];
                // .W compares the sign-extended words: both orders are those of the 32-bit values.
                let src = if wide {
                    rs2
                } else {
                    s.push(i(Addiw, V3, rs2, 0));
                    V3
                };
                let slt = if matches!(k, AKind::Min | AKind::Max) { Slt } else { Sltu };
                // take = 1 iff the result is src: MIN(U) iff src < old, MAX(U) iff old < src.
                s.push(if matches!(k, AKind::Min | AKind::Minu) { r(slt, V1, src, V0) } else { r(slt, V1, V0, src) });
                // new = old ^ ((old ^ src) & -take)
                s.extend([r(Sub, V1, 0, V1), r(Op::Xor, V2, V0, src), r(Op::And, V2, V2, V1), r(Op::Xor, V1, V0, V2), swap(V1)]);
                s
            }
            AKind::Lr => vec![entry(false), i(Ori, VRES, rs1, TAG), i(Addi, rd, V0, 0)],
            AKind::Sc => {
                let mut s = vec![entry(true)];
                // V1 = success: the reservation is the granule of rs1 (either LR width, either SC
                // width).
                s.extend(tag_equals(V1, rs1, TAG));
                s.extend([
                    i(Addi, VRES, 0, 0),
                    // V3 = success ? rs2 : old; storing it back on failure leaves memory unchanged.
                    r(Sub, V2, 0, V1),
                    r(Op::Xor, V3, rs2, V0),
                    r(Op::And, V3, V3, V2),
                    r(Op::Xor, V3, V3, V0),
                    Micro { op: store, rd: 0, rs1, rs2: V3, imm: 0, extra: Extra::None },
                    // rd = 0 on success, 1 on failure.
                    i(Xori, rd, V1, 1),
                ]);
                s
            }
        }
    }
}

/// dst = (vres == base | tag): three rows.
fn tag_equals(dst: u8, base: u8, tag: i64) -> [Micro; 3] {
    [i(Op::Ori, dst, base, tag), r(Op::Xor, dst, dst, VRES), i(Op::Sltiu, dst, dst, 1)]
}

fn i(op: Op, rd: u8, rs1: u8, imm: i64) -> Micro {
    Micro { op, rd, rs1, rs2: 0, imm, extra: Extra::None }
}

fn r(op: Op, rd: u8, rs1: u8, rs2: u8) -> Micro {
    Micro { op, rd, rs1, rs2, imm: 0, extra: Extra::None }
}

/// What a sequence row adds to its RV64I row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extra {
    None,
    /// Entry of an AMO or SC: the load also sets the W bit `store` (cause 6 when misaligned; q_st = 0
    /// writes nothing).
    StoreCause,
    /// The load into rd also stores rs2 at the same address (store kind of the load's width).
    Swap,
}

/// One row of a sequence before placement: an RV64I operation on guest and virtual registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Micro {
    pub op: Op,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: i64,
    pub extra: Extra,
}

impl Micro {
    /// The ROM row at byte PC `pc` continuing at `pc4`.
    pub fn row(&self, pc: u32, pc4: u32) -> RomRow {
        let d = Decoded { op: Some(self.op), rd: self.rd, rs1: self.rs1, rs2: self.rs2, imm: self.imm as u64, shamt: (self.imm & 63) as u8 };
        let mut row = i_row(&d, pc, pc4, false);
        match self.extra {
            Extra::None => {}
            Extra::StoreCause => row.flags |= flag::STORE,
            Extra::Swap => {
                debug_assert!(matches!(self.op, Op::Lw | Op::Ld));
                row.flags |= flag::STORE;
                row.q_st = if self.op == Op::Ld { 1 << 3 } else { 1 << 2 };
            }
        }
        row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_lengths_match_the_plan() {
        let len = |op: AOp| AInst { op, rd: 5, rs1: 6, rs2: 7, aq: false, rl: false }.sequence().len();
        for wide in [false, true] {
            assert_eq!(len(AOp::new(AKind::Swap, wide)), 1);
            for k in [AKind::Add, AKind::Xor, AKind::And, AKind::Or] {
                assert_eq!(len(AOp::new(k, wide)), 3);
            }
            for k in [AKind::Min, AKind::Max, AKind::Minu, AKind::Maxu] {
                assert_eq!(len(AOp::new(k, wide)), if wide { 7 } else { 8 });
            }
            assert_eq!(len(AOp::new(AKind::Lr, wide)), 3);
        }
        assert_eq!((len(AOp::ScD), len(AOp::ScW)), (11, 11));
    }

    /// Every AMO's sequence, run on the halfword executor at both word offsets, leaves `eval` in
    /// memory and `loaded` in rd; LR loads `loaded`; SC after LR of the same width stores rs2.
    #[test]
    fn sequences_compute_the_oracle() {
        use crate::exec::{self, Config, Init, Isa};
        use crate::rom::{enc, Rom};
        let mut rng = crate::protocol::TestRng(0xa0);
        let edges = [0u64, 1, u64::MAX, 1 << 63, (1 << 63) - 1, 0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 0xffff_ffff_8000_0000];
        let mut pairs: Vec<(u64, u64)> = edges.iter().flat_map(|&a| edges.iter().map(move |&b| (a, b))).collect();
        pairs.extend((0..64).map(|_| (rng.next_u64(), rng.next_u64())));
        let config = Config { log_ram_words: 10, isa: Isa::Rv64imac };
        for op in AOp::ALL {
            let prefix: Vec<u32> = match op.kind() {
                AKind::Sc => vec![enc::aword(AOp::new(AKind::Lr, op.wide()), 0, 5, 0, false, false)],
                _ => vec![],
            };
            let rs2 = if op.kind() == AKind::Lr { 0 } else { 6 };
            let mut w = prefix.clone();
            w.extend([enc::aword(op, 7, 5, rs2, false, false), enc::EBREAK]);
            let rom = Rom::rv64imac(&w).unwrap();
            for offset in if op.wide() { vec![0u64] } else { vec![0, 4] } {
                for &(word, src) in &pairs {
                    let mut init = Init::with_memory(vec![(64, word)]);
                    init.registers[5] = 512 + offset;
                    init.registers[6] = src;
                    let t = exec::run_with(&rom, 64, &init, config).unwrap();
                    assert!(t.machine.halt && t.machine.cause == 3, "{}", op.name());
                    let mask = if op.wide() { u64::MAX } else { 0xffff_ffff };
                    let old = (word >> (8 * offset)) & mask;
                    let new = op.eval(old, src);
                    let want = (word & !(mask << (8 * offset))) | (new << (8 * offset));
                    assert_eq!(t.machine.ram[64], want, "{} {word:#x} {src:#x} +{offset}", op.name());
                    let rd = if op.kind() == AKind::Sc { 0 } else { op.loaded(old) };
                    assert_eq!(t.machine.regs[7], rd, "{} rd", op.name());
                }
            }
        }
    }

    #[test]
    fn names_and_encoding_fields() {
        for (k, op) in AOp::ALL.into_iter().enumerate() {
            assert_eq!(op as usize, k);
            assert_eq!(AOp::new(op.kind(), op.wide()), op);
            assert!(op.name().ends_with(if op.wide() { ".D" } else { ".W" }));
            let raw = 0x2f | ((if op.wide() { 3 } else { 2 }) << 12) | (op.funct5() << 27) | (5 << 7) | (6 << 15);
            assert_eq!(AInst::decode(raw).map(|a| a.op), Some(op), "{}", op.name());
        }
    }
}
