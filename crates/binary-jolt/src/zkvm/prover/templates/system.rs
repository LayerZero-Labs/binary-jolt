//! EBREAK (a single-row self-jump without a write, `halt_ok` = 1) and FENCE (a no-op row)
//! (specs/binary-jolt/jolt/J8-traps.md J8.5), and what J8's three providers share:
//!
//! - the row form of J8's templates on the 128 register cells (J3.1, J8.4): rows of RV64IMAC kinds, mode IMM and the
//!   assertion GEU (J12.2), on concrete cells ([`Row`]);
//! - their translation to the table builder's [`Template`] ([`Instance::template`]): each row's W fields come from
//!   The RV64IMAC protocol's row compiler (`rom::atomic::Micro::row`) with the Jolt bit positions and `ld` (J6.3), and its guest
//!   cells become the site's operands ([`Reg::Rd`], [`Reg::Rs1`], [`Reg::Rs2`]);
//! - premise P5J per instance (J8.4), checked on every template the providers hand out.

use super::{Exit, Imm, Provided, Reg, Site, Template, TemplateProvider, TemplateRow};
use crate::zkvm::jolt_eei::ext::Ext;
use crate::zkvm::rom::atomic::{Extra, Micro};
use crate::zkvm::rom::{flag, Op, RomRow};
use crate::zkvm::prover::cells::{COUNT, GUEST_END, MTVEC, TEMP_START};
use crate::zkvm::prover::table::wvec::{kflag, RowJ};

/// J8's temporaries t0..t3 (Jolt's v40..v43).
pub const T0: u8 = TEMP_START;
pub const T1: u8 = TEMP_START + 1;
pub const T2: u8 = TEMP_START + 2;
pub const T3: u8 = TEMP_START + 3;

/// The cell of CSR index `csr` of `jolt_eei::ext::CSRS` (mtvec, mscratch, mepc, mcause, mtval, mstatus: v34..v39).
pub const fn csr_cell(csr: usize) -> u8 {
    MTVEC + csr as u8
}

/// EBREAK's word (C.EBREAK expands to it).
pub const EBREAK_WORD: u32 = 0x0010_0073;

/// What a template row does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A RV64IMAC one-cycle row of this operation (rd, rs1, rs2, imm as RV64I).
    Row(Op),
    /// Mode IMM: rd ← imm (J8.2: ECALL's `IMM v36, pc_A`).
    Imm,
    /// GEU(rs1, imm) of J12.2, the row `BLTU rs1, imm, SINK` (`br_lt`, `use_imm`): unsatisfiable unless
    /// x[rs1] >= imm, unsigned (J8.3's LR/SC range check). Writes nothing.
    AssertGe,
}

/// One template row on register cells 0..127. `imm` is [`Imm::Const`] or [`Imm::PcA`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub kind: Kind,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: Imm,
    /// The RV64IMAC protocol's memory-row extras: `Swap` is the AMOSWAP row (`ld` = `store` = 1: rd ← old lane, lane ← rs2).
    pub extra: Extra,
}

impl Row {
    pub const fn i(op: Op, rd: u8, rs1: u8, imm: u64) -> Row {
        Row { kind: Kind::Row(op), rd, rs1, rs2: 0, imm: Imm::Const(imm), extra: Extra::None }
    }
    pub const fn r(op: Op, rd: u8, rs1: u8, rs2: u8) -> Row {
        Row { kind: Kind::Row(op), rd, rs1, rs2, imm: Imm::Const(0), extra: Extra::None }
    }
    pub const fn imm(rd: u8, imm: Imm) -> Row {
        Row { kind: Kind::Imm, rd, rs1: 0, rs2: 0, imm, extra: Extra::None }
    }
    pub const fn assert_ge(rs1: u8, bound: u64) -> Row {
        Row { kind: Kind::AssertGe, rd: 0, rs1, rs2: 0, imm: Imm::Const(bound), extra: Extra::None }
    }
    /// A store row: `rs2` written at `rs1` + 0.
    pub const fn store(op: Op, rs1: u8, rs2: u8) -> Row {
        Row { kind: Kind::Row(op), rd: 0, rs1, rs2, imm: Imm::Const(0), extra: Extra::None }
    }

    /// The cells the row reads.
    pub fn reads(&self) -> Vec<u8> {
        match self.kind {
            Kind::Imm => vec![],
            Kind::AssertGe => vec![self.rs1],
            Kind::Row(op) => {
                let two = matches!(
                    op,
                    Op::Add | Op::Sub | Op::Sll | Op::Slt | Op::Sltu | Op::Xor | Op::Srl | Op::Sra | Op::Or | Op::And
                        | Op::Addw | Op::Subw | Op::Sllw | Op::Srlw | Op::Sraw
                        | Op::Beq | Op::Bne | Op::Blt | Op::Bge | Op::Bltu | Op::Bgeu
                        | Op::Sb | Op::Sh | Op::Sw | Op::Sd
                ) || self.extra == Extra::Swap;
                match op {
                    Op::Lui | Op::Auipc | Op::Jal | Op::Fence | Op::Ecall | Op::Ebreak => vec![],
                    _ if two => vec![self.rs1, self.rs2],
                    _ => vec![self.rs1],
                }
            }
        }
    }

    /// The cell the row writes (`None` for x0 and rows without a destination).
    pub fn writes(&self) -> Option<u8> {
        let writes = match self.kind {
            Kind::Imm => true,
            Kind::AssertGe => false,
            Kind::Row(op) => !matches!(
                op,
                Op::Beq | Op::Bne | Op::Blt | Op::Bge | Op::Bltu | Op::Bgeu | Op::Sb | Op::Sh | Op::Sw | Op::Sd
                    | Op::Fence | Op::Ecall | Op::Ebreak
            ),
        };
        (writes && self.rd != 0).then_some(self.rd)
    }

    /// The row for the table builder: the RV64IMAC protocol's compiled row of the same operation on the same cells, with Jolt's
    /// bit positions; its register fields through `reg`; the immediate symbolic. A memory row's immediate is
    /// unbiased (the builder adds c_ram, J3.3).
    pub fn template_row(&self, reg: impl Fn(u8) -> Reg) -> TemplateRow {
        let (op, rs2) = match self.kind {
            Kind::Row(op) => (op, self.rs2),
            // The RV64IMAC protocol's LUI row is mode IMM: rd ← imm.
            Kind::Imm => (Op::Lui, 0),
            Kind::AssertGe => (Op::Bltu, 0),
        };
        let micro = Micro { op, rd: self.rd, rs1: self.rs1, rs2, imm: 0, extra: self.extra };
        let rv64imac = micro.row(0, 0);
        let mut row = kind1_fields(&rv64imac);
        if self.kind == Kind::AssertGe {
            row.flags |= kflag::USE_IMM;
        }
        let sink = self.kind == Kind::AssertGe;
        TemplateRow { row, ra1: reg(rv64imac.ra1), ra2: reg(rv64imac.ra2), wd: reg(rv64imac.wd), imm: self.imm, sink }
    }
}

// The RV64IMAC protocol's single-bit fields sit at Jolt's bit positions up to `br_inv`; `tmis` (which the RV64IMAC protocol does not read) is dropped,
// and `mem`, `store` move down one bit.
const _: () = assert!(
    flag::LIVE == kflag::LIVE
        && flag::STRAP == kflag::STRAP
        && flag::EBREAK == kflag::EBREAK
        && flag::LAST == kflag::LAST
        && flag::USE_IMM == kflag::USE_IMM
        && flag::SUB == kflag::SUB
        && flag::SGN == kflag::SGN
        && flag::JUMP == kflag::JUMP
        && flag::JALR == kflag::JALR
        && flag::BR_EQ == kflag::BR_EQ
        && flag::BR_LT == kflag::BR_LT
        && flag::BR_INV == kflag::BR_INV
);
const SAME_BITS: u32 = (flag::BR_INV << 1) - 1;

/// The Jolt W fields and selectors of an RV64IMAC row (register fields, imm, pc4 and target left 0: the builder sets
/// them). `ld` = 1 iff the row reads RAM for the guest: a load (also with rd = x0) or a swap row (J6.3).
fn kind1_fields(r: &RomRow) -> RowJ {
    let mut flags = r.flags & SAME_BITS;
    let moved = [
        (flag::MEM, kflag::MEM),
        (flag::STORE, kflag::STORE),
        (flag::M1, kflag::M1),
        (flag::M2, kflag::M2),
        (flag::M3, kflag::M3),
    ];
    for (rv64imac, k1) in moved {
        if r.flags & rv64imac != 0 {
            flags |= k1;
        }
    }
    if r.flags & flag::MEM != 0 && r.q_ld != 0 {
        flags |= kflag::LD;
    }
    let (scause, mode, mop) = (r.scause, r.mode, r.mop);
    RowJ { flags, scause, mode, mop, q_kind: r.q_kind, q_ld: r.q_ld, q_st: r.q_st, ..RowJ::default() }
}

/// EBREAK (and C.EBREAK): one row, a static jump to pc_A writing no register; `halt_ok` = 1 (J8.5). Jolt expands it
/// to a self-jump `JAL t, 0` that writes a temporary; the architectural effect leaves pc unchanged and changes no register.
pub fn ebreak() -> Vec<Row> {
    vec![Row::i(Op::Jal, 0, 0, 0)]
}

/// FENCE (funct3 0): the RV64IMAC protocol's no-op row (J8.5). FENCE.I and the other MISC-MEM words are decode faults.
pub fn fence() -> Vec<Row> {
    vec![Row { kind: Kind::Row(Op::Fence), rd: 0, rs1: 0, rs2: 0, imm: Imm::Const(0), extra: Extra::None }]
}

/// Premise P5J for one instance of a J8 template (J8.4, J3.1): its rows address only x0, the instruction's
/// operands `operands` and the cells `named` (the cells the template names: 32..39 by J8's templates only, and
/// temporaries 40..127); a row reads a cell in 40..127 only after an earlier row of the instance wrote it.
/// A plain instruction's row is the case `named` = []: every address < 32.
pub fn p5j(rows: &[Row], operands: &[u8], named: &[u8]) -> Result<(), String> {
    let mut written = [false; COUNT];
    for (i, row) in rows.iter().enumerate() {
        let cells = row.reads().into_iter().chain(row.writes());
        for c in cells {
            if c as usize >= COUNT {
                return Err(format!("row {i}: cell {c} is outside the register file"));
            }
            let allowed = c == 0 || operands.contains(&c) || named.contains(&c);
            if !allowed {
                return Err(format!("row {i}: cell {c} is neither x0, an operand, nor a cell the template names"));
            }
        }
        for c in row.reads() {
            if c >= T0 && !written[c as usize] {
                return Err(format!("row {i}: reads temporary {c} before the instance wrote it"));
            }
        }
        if let Some(w) = row.writes() {
            written[w as usize] = true;
        }
    }
    Ok(())
}

/// One instance of a J8 template: its rows on concrete cells, the guest operands it may address (each with the
/// symbolic register it stands for; the first wins when two coincide), the cells it names (the inputs of [`p5j`])
/// and its exit kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    pub rows: Vec<Row>,
    pub operands: Vec<(Reg, u8)>,
    pub named: Vec<u8>,
    pub exit: Exit,
}

impl Instance {
    /// [`p5j`] on this instance.
    pub fn p5j(&self) -> Result<(), String> {
        let operands: Vec<u8> = self.operands.iter().map(|&(_, c)| c).collect();
        p5j(&self.rows, &operands, &self.named)
    }

    /// The table builder's template: x0 and cells >= 32 as [`Reg::Cell`], guest cells as the operand they are.
    /// Panics on a guest cell that is not an operand, a P5J violation that [`Instance::p5j`] refuses first.
    pub fn template(&self) -> Template {
        let reg = |c: u8| -> Reg {
            if c == 0 || c >= GUEST_END {
                return Reg::Cell(c);
            }
            match self.operands.iter().find(|&&(_, v)| v == c) {
                Some(&(r, _)) => r,
                None => panic!("J8: guest cell x{c} is not an operand of the template"),
            }
        };
        Template { rows: self.rows.iter().map(|row| row.template_row(reg)).collect(), exit: self.exit }
    }
}

/// The J8 instance of a Jolt extension instruction (`jolt_eei::ext::decode`); `None` for the instructions outside
/// J8 (the 0x5B rows and inlines of J11/J12, decode faults). FENCE is an RV64IMAC row, not an extension ([`fence`]).
pub fn instance(ext: &Ext) -> Option<Instance> {
    use super::{atomic, traps};
    let trap = |rows: Vec<Row>, operands: Vec<(Reg, u8)>, exit| Instance { rows, operands, named: traps::named(ext), exit };
    Some(match *ext {
        Ext::Ecall => trap(traps::ecall(), vec![], Exit::RegisterJump),
        Ext::Mret => trap(traps::mret(), vec![], Exit::RegisterJump),
        Ext::Csr { set, csr, rd, rs1 } => {
            trap(traps::csr(set, csr, rd, rs1), vec![(Reg::Rd, rd), (Reg::Rs1, rs1)], Exit::Sequential)
        }
        Ext::Ebreak => Instance { rows: ebreak(), operands: vec![], named: Vec::new(), exit: Exit::Sequential },
        Ext::Amo(a) => Instance {
            rows: atomic::template(&a),
            operands: vec![(Reg::Rd, a.rd), (Reg::Rs1, a.rs1), (Reg::Rs2, a.rs2)],
            named: atomic::named(&a),
            exit: Exit::Sequential,
        },
        _ => return None,
    })
}

/// A provider's answer for an instance: its template, after P5J (fail closed).
pub(super) fn provided(inst: Option<Instance>) -> Provided {
    match inst {
        Some(inst) if inst.p5j().is_ok() => Provided::Template(inst.template()),
        Some(_) => Provided::NonLive("J8: a template violates P5J"),
        None => Provided::NonLive("J8: no template"),
    }
}

/// J8.5's rows.
pub struct System;

impl TemplateProvider for System {
    fn name(&self) -> &'static str {
        "J4g system"
    }
    fn provide(&self, site: &Site) -> Provided {
        match site.word {
            EBREAK_WORD => provided(instance(&Ext::Ebreak)),
            w if w & 0x7f == 0x0f && (w >> 12) & 7 == 0 => {
                provided(Some(Instance { rows: fence(), operands: vec![], named: Vec::new(), exit: Exit::Sequential }))
            }
            w if w & 0x7f == 0x0f => Provided::NonLive("J8.5: FENCE.I and the other MISC-MEM words are decode faults"),
            _ => Provided::NotMine,
        }
    }
}
