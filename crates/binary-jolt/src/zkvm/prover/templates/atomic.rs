//! RV64A as Jolt (specs/binary-jolt/jolt/J8-traps.md J8.3): LR/SC with the reservation cells v32,
//! v33 and ASSERT_GE, AMOs as the RV64IMAC protocol's templates with renamed temporaries and a plain-load entry.
//!
//! The templates are bit-exact with the pin's tracer (`jolt:crates/jolt-program/src/expand/memory/`;
//! `tests/j4g_traps.rs`). This replaces the RV64IMAC protocol's granule reservation in Jolt; the historical RV64IMAC protocol keeps `rom::atomic`.
//!
//! - LR.W: v32 ← addr, v33 ← 0; LR.D: v32 ← addr, v33 ← addr; rd ← the loaded value.
//! - SC: ok = [v32 = addr] (.W) or [v33 = addr] (.D); the lane is always written (rs2 if ok, the old lane otherwise);
//!   rd ← 1 − ok; v32, v33 ← 0.
//! - LR and SC with addr < `RAM_START` fail (GEU, the second row); AMOs have no such bound.
//! - AMOs: rd ← o (the old value, .W sign-extended), the lane ← op(o, s).
//!
//! Misalignment and memory faults are the memory rows' (the RV64IMAC protocol's alignment masks and J6.3's region check).

use super::system::{self, Row, T0, T1, T2, T3};
use super::{Provided, Site, TemplateProvider};
use crate::zkvm::jolt_eei::ext::{self, Ext};
use crate::zkvm::rom::atomic::{AInst, AKind, Extra};
use crate::zkvm::rom::Op;
use crate::zkvm::prover::cells::{RES_D, RES_W};
use crate::zkvm::prover::RAM_START;

/// The cells J8's RV64A templates name together (P5J): the reservations and the temporaries. One instance names the
/// part its kind uses ([`named`]).
pub const NAMED: [u8; 6] = [RES_W, RES_D, T0, T1, T2, T3];

/// The cells one RV64A instance names (P5J per instance): LR the two reservations; SC both and
/// t0..t3; AMOSWAP none; AMOADD/XOR/AND/OR t0, t1; AMOMIN/MAX(U) t0..t2, and t3 for the .W sign extension of rs2.
pub fn named(a: &AInst) -> Vec<u8> {
    match a.op.kind() {
        AKind::Lr => vec![RES_W, RES_D],
        AKind::Sc => NAMED.to_vec(),
        AKind::Swap => Vec::new(),
        AKind::Add | AKind::Xor | AKind::And | AKind::Or => vec![T0, T1],
        AKind::Min | AKind::Max | AKind::Minu | AKind::Maxu if a.op.wide() => vec![T0, T1, T2],
        AKind::Min | AKind::Max | AKind::Minu | AKind::Maxu => vec![T0, T1, T2, T3],
    }
}

/// The RV64IMAC protocol's AMOSWAP row: rd ← the old lane (loaded), the lane ← `src` (`ld` = `store` = 1).
fn swap(load: Op, rd: u8, rs1: u8, src: u8) -> Row {
    Row { extra: Extra::Swap, ..Row::r(load, rd, rs1, src) }
}

/// The template of an RV64A instruction (J8.3).
pub fn template(a: &AInst) -> Vec<Row> {
    let (rd, rs1, rs2, wide) = (a.rd, a.rs1, a.rs2, a.op.wide());
    let (load, store) = if wide { (Op::Ld, Op::Sd) } else { (Op::Lw, Op::Sw) };
    let entry = Row::i(load, T0, rs1, 0);
    match a.op.kind() {
        AKind::Lr => vec![
            Row::i(Op::Addi, RES_W, rs1, 0),
            Row::assert_ge(rs1, RAM_START),
            if wide { Row::i(Op::Addi, RES_D, rs1, 0) } else { Row::i(Op::Addi, RES_D, 0, 0) },
            Row::i(load, rd, rs1, 0),
        ],
        AKind::Sc => vec![
            entry,
            Row::assert_ge(rs1, RAM_START),
            // t1 = ok: the width's reservation equals the address.
            Row::r(Op::Xor, T1, if wide { RES_D } else { RES_W }, rs1),
            Row::i(Op::Sltiu, T1, T1, 1),
            // t3 = ok ? rs2 : t0 (the old lane on failure: memory unchanged).
            Row::r(Op::Sub, T2, 0, T1),
            Row::r(Op::Xor, T3, rs2, T0),
            Row::r(Op::And, T3, T3, T2),
            Row::r(Op::Xor, T3, T3, T0),
            Row::store(store, rs1, T3),
            Row::i(Op::Xori, rd, T1, 1),
            Row::i(Op::Addi, RES_W, 0, 0),
            Row::i(Op::Addi, RES_D, 0, 0),
        ],
        AKind::Swap => vec![swap(load, rd, rs1, rs2)],
        k @ (AKind::Add | AKind::Xor | AKind::And | AKind::Or) => {
            let op = match k {
                AKind::Add => Op::Add,
                AKind::Xor => Op::Xor,
                AKind::And => Op::And,
                _ => Op::Or,
            };
            vec![entry, Row::r(op, T1, T0, rs2), swap(load, rd, rs1, T1)]
        }
        k @ (AKind::Min | AKind::Max | AKind::Minu | AKind::Maxu) => {
            // The RV64IMAC protocol's C5 template (`rom::atomic`) with v0..v3 renamed t0..t3 and a plain load as the entry.
            let mut rows = vec![entry];
            // .W compares the sign-extended words: both orders are those of the 32-bit values.
            let src = if wide {
                rs2
            } else {
                rows.push(Row::i(Op::Addiw, T3, rs2, 0));
                T3
            };
            let slt = if matches!(k, AKind::Min | AKind::Max) { Op::Slt } else { Op::Sltu };
            // take = 1 iff the result is src: MIN(U) iff src < old, MAX(U) iff old < src.
            let (a, b) = if matches!(k, AKind::Min | AKind::Minu) { (src, T0) } else { (T0, src) };
            rows.push(Row::r(slt, T1, a, b));
            // new = old ^ ((old ^ src) & -take)
            rows.extend([
                Row::r(Op::Sub, T1, 0, T1),
                Row::r(Op::Xor, T2, T0, src),
                Row::r(Op::And, T2, T2, T1),
                Row::r(Op::Xor, T1, T0, T2),
                swap(load, rd, rs1, T1),
            ]);
            rows
        }
    }
}

/// J8.3's templates.
pub struct Atomics;

impl TemplateProvider for Atomics {
    fn name(&self) -> &'static str {
        "J4g RV64A"
    }
    fn provide(&self, site: &Site) -> Provided {
        if site.word & 0x7f != 0x2f {
            return Provided::NotMine;
        }
        match ext::decode(site.word) {
            e @ Ext::Amo(_) => system::provided(system::instance(&e)),
            _ => Provided::NonLive("J8.3: an AMO-opcode word Jolt does not decode"),
        }
    }
}
