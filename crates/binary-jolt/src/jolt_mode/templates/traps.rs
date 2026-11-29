//! ECALL, MRET, CSRRW and CSRRS on the six CSRs as Jolt (specs/binary-jolt/jolt/J8-traps.md J8.1,
//! J8.2: templates with READ, WRITE and LEGAL per CSR); every other CSR or SYSTEM word is a decode fault.
//!
//! The templates are bit-exact with `jolt_eei::machine::Machine::{ext_exec, csr_op}` (= the pin's tracer and
//! `jolt:specs/m-mode-trap-csr-semantics.md`). Every CSR template first copies rs1 into t0, so an aliased rd = rs1
//! needs no case split; READ precedes WRITE and LEGAL's OR, so rd receives the CSR's value before the instruction.
//! Only RV64IMAC kinds and mode IMM are used; Jolt's `VirtualShiftRightBitmask` (`!0 << (x & 63)`) is the two rows
//! `ADDI t3, x0, -1; SLL t2, t3, t2`.

use super::system::{self, csr_cell, Row, T0, T1, T2, T3};
use super::{Imm, Provided, Site, TemplateProvider};
use crate::jolt_eei::ext::{self, Ext};
use crate::rom::Op;
use crate::jolt_mode::cells::{MCAUSE, MEPC, MSCRATCH, MSTATUS, MTVAL, MTVEC};

/// mstatus reads with MPP = M (0b11 << 11).
pub const MSTATUS_READ_ONES: u64 = 0x1800;
/// The mstatus bits the cell keeps: MIE (bit 3) and MPIE (bit 7).
pub const MSTATUS_WRITABLE: u64 = 0x88;
/// mcause of an environment call from M-mode.
pub const CAUSE_ECALL_M: u64 = 11;

/// The cells J8's trap and CSR templates may name (P5J), as a family: the six CSRs and the temporaries. Each instance
/// names fewer ([`named`]).
pub const NAMED: [u8; 10] = [MTVEC, MSCRATCH, MEPC, MCAUSE, MTVAL, MSTATUS, T0, T1, T2, T3];

/// The cells one instance names (P5J per instance): ECALL the trap CSRs it writes or reads and t0;
/// MRET mstatus and mepc; CSRRW/CSRRS its own CSR and the temporaries (t1..t3 only for mtvec's WARL mask). A template
/// that touched another CSR is refused by P5J itself.
pub fn named(ext: &Ext) -> Vec<u8> {
    match *ext {
        Ext::Ecall => vec![MEPC, MCAUSE, MTVAL, MSTATUS, MTVEC, T0],
        Ext::Mret => vec![MSTATUS, MEPC],
        Ext::Csr { csr, .. } if csr_cell(csr) == MTVEC => vec![MTVEC, T0, T1, T2, T3],
        Ext::Csr { csr, .. } => vec![csr_cell(csr), T0],
        _ => Vec::new(),
    }
}

/// ECALL (6 rows): mepc ← pc_A, mcause ← 11, mtval ← 0, MPIE ← MIE and MIE ← 0, then jump to mtvec & !1.
pub fn ecall() -> Vec<Row> {
    vec![
        Row::imm(MEPC, Imm::PcA),
        Row::i(Op::Addi, MCAUSE, 0, CAUSE_ECALL_M),
        Row::i(Op::Addi, MTVAL, 0, 0),
        Row::i(Op::Andi, T0, MSTATUS, 8),
        Row::i(Op::Slli, MSTATUS, T0, 4),
        Row::i(Op::Jalr, 0, MTVEC, 0),
    ]
}

/// MRET (3 rows): MIE ← MPIE, MPIE ← 1, then jump to mepc & !1.
pub fn mret() -> Vec<Row> {
    vec![Row::i(Op::Srli, MSTATUS, MSTATUS, 4), Row::i(Op::Ori, MSTATUS, MSTATUS, 0x80), Row::i(Op::Jalr, 0, MEPC, 0)]
}

/// rd ← read(c): nothing for rd = x0; mstatus with MPP = M; the cell otherwise.
fn read(c: u8, rd: u8) -> Vec<Row> {
    match rd {
        0 => vec![],
        _ if c == MSTATUS => vec![Row::i(Op::Ori, rd, MSTATUS, MSTATUS_READ_ONES)],
        _ => vec![Row::i(Op::Addi, rd, c, 0)],
    }
}

/// t2 ← M(t0) = !0 << (t0 & 2): !0 if bit 1 of t0 is 0, else !3.
fn mtvec_mask() -> [Row; 3] {
    [Row::i(Op::Andi, T2, T0, 2), Row::i(Op::Addi, T3, 0, u64::MAX), Row::r(Op::Sll, T2, T3, T2)]
}

/// c ← (from t0) mtvec: old ^ ((t0 ^ old) & M(t0)); else legal(c, t0).
fn write(c: u8) -> Vec<Row> {
    match c {
        MSTATUS => vec![Row::i(Op::Andi, MSTATUS, T0, MSTATUS_WRITABLE)],
        MEPC => vec![Row::i(Op::Andi, MEPC, T0, !1)],
        MTVEC => {
            let mut rows = vec![Row::r(Op::Xor, T1, T0, MTVEC)];
            rows.extend(mtvec_mask());
            rows.extend([Row::r(Op::And, T1, T1, T2), Row::r(Op::Xor, MTVEC, MTVEC, T1)]);
            rows
        }
        _ => vec![Row::i(Op::Addi, c, T0, 0)],
    }
}

/// t0 ← legal(c, t0).
fn legal(c: u8) -> Vec<Row> {
    match c {
        MSTATUS => vec![Row::i(Op::Andi, T0, T0, MSTATUS_WRITABLE)],
        MEPC => vec![Row::i(Op::Andi, T0, T0, !1)],
        MTVEC => {
            let mut rows = mtvec_mask().to_vec();
            rows.push(Row::r(Op::And, T0, T0, T2));
            rows
        }
        _ => vec![],
    }
}

/// CSRRW (`set` = false) or CSRRS (`set` = true) rd, CSR index `csr` of `jolt_eei::ext::CSRS`, rs1 (J8.2).
pub fn csr(set: bool, csr: usize, rd: u8, rs1: u8) -> Vec<Row> {
    let c = csr_cell(csr);
    let copy = Row::i(Op::Addi, T0, rs1, 0);
    let mut rows = Vec::new();
    if !set {
        rows.push(copy);
        rows.extend(read(c, rd));
        rows.extend(write(c));
    } else if rs1 == 0 {
        rows.extend(read(c, rd));
        if rows.is_empty() {
            rows.push(Row::i(Op::Addi, 0, 0, 0));
        }
    } else {
        rows.push(copy);
        rows.extend(read(c, rd));
        rows.extend(legal(c));
        rows.push(Row::r(Op::Or, c, c, T0));
    }
    rows
}

/// J8.2's templates: the SYSTEM words other than EBREAK ([`system::System`]'s).
pub struct Traps;

impl TemplateProvider for Traps {
    fn name(&self) -> &'static str {
        "J4g traps"
    }
    fn provide(&self, site: &Site) -> Provided {
        if site.word & 0x7f != 0x73 || site.word == system::EBREAK_WORD {
            return Provided::NotMine;
        }
        match ext::decode(site.word) {
            e @ (Ext::Ecall | Ext::Mret | Ext::Csr { .. }) => system::provided(system::instance(&e)),
            _ => Provided::NonLive("J8.2: a SYSTEM word other than ECALL, EBREAK, MRET, CSRRW/CSRRS on the six CSRs"),
        }
    }
}
