//! The J3 row translation τ (specs/binary-jolt/jolt/J11-inlines.md, J11.3) and its check against Jolt's tracer.
//!
//! τ maps an inline's Jolt template (its materialized row sequence, `main.rs`) to magnetar rows ([`MRow`]): RV64IMAC row
//! kinds plus the J11/J12 modes (ANDN, ADVICE, the rotate kinds 6 and 7 of the shift Router with optional
//! xor-in of rs2, REV8W, assertions as branches to the unsatisfiable target). Jolt's trailing reset rows are dropped,
//! a read of an inline cell (48..127) that the sequence has not written reads x0 (Jolt's reset rows keep those cells
//! zero between inlines), Jolt's lowering of LW (VirtualLoadW, VirtualWindowMaskW, VirtualPextSigned) is one LW row,
//! and the strict blocks of J12.4 are inserted into the modular-arithmetic kinds. [`interpret`] executes magnetar rows
//! with magnetar's row semantics, written here independently of Jolt's instruction code.
//!
//! `jolt-rows translate [calls]` runs every registered inline on Jolt's tracer at the pin (`INLINE::trace`: the
//! registered sequence and its runtime advice, on a fresh emulator) and the translated sequence on the interpreter in
//! lockstep: after the magnetar rows of each Jolt row (or LW group), the register the Jolt row wrote must hold the
//! value Jolt wrote. At the end x1..x31, RAM and the RAM writes must agree and every advice word must be consumed.
//! The interpreter starts with junk in cells 32..127, so the result cannot depend on them. A call on which the tracer
//! panics must be unsatisfiable with the advice the tracer computed. For the strict kinds it also runs the relational
//! attacks of J12.4 (advice satisfying Jolt's own rows on results the tracer never produces) and requires the strict
//! blocks to reject every one.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::{self, AssertUnwindSafe};

use jolt_riscv::{JoltInstructionRow, RamAccess};
use num_bigint::BigUint;
use serde_json::json;
use tracer::emulator::{cpu::Cpu, default_terminal::DefaultTerminal};
use tracer::instruction::{format::format_inline::FormatInline, inline::INLINE, Cycle, RISCVTrace};
use tracer::InlineRegistration;

use crate::{expand, kind_name, registrations, CANON};

pub const DRAM_BASE: u64 = 0x8000_0000;
pub const DRAM_BYTES: u64 = 1 << 20;
/// First inline cell (Jolt's `vr48`); a read of an unwritten inline cell reads x0 (J11.3 rule R2).
pub const FIRST_INLINE_CELL: u8 = 48;
/// Cells of the strict blocks (J12.4): bw, lt, eq, then four limbs. No template of a strict kind names them.
pub const STRICT_CELLS: [u8; 7] = [120, 121, 122, 123, 124, 125, 126];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    Reg(u8),
    Imm(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AluOp {
    Add,
    Sub,
    Xor,
    Or,
    And,
    /// Mode ANDN (J11.4): rd = rs1 & !src.
    Andn,
    Sltu,
    Addw,
    Subw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftKind {
    Sll,
    Srl,
    Sra,
    /// SRLIW: sext32(low32 >> s), s < 32.
    Srlw,
    /// Kind 6 (J11.4): 64-bit rotate right by s.
    Rotr,
    /// Kind 7 (J11.4): s < 32: zext32(rotr32(low32, s)); s >= 32: rev8w.
    RotrwRev,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MOp {
    Mul,
    Mulhu,
    Mulw,
}

/// The condition of an assertion branch (an RV64IMAC branch row whose static target is unsatisfiable, J12.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Br {
    Ne,
    Eq,
    Ltu,
    /// The immediate LEU form of J12.2 (BGEU a, k + 1); no template uses it.
    #[allow(dead_code)]
    Geu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MRow {
    Alu { op: AluOp, rd: u8, rs1: u8, src: Src },
    /// Mode IMM: rd = the 64-bit immediate.
    Imm { rd: u8, value: u64 },
    /// Shift Router row, amount = the immediate's low 6 bits; `xr` = Some(rs2) xors x[rs2] into the source (J11.4).
    Shift { kind: ShiftKind, rd: u8, rs1: u8, xr: Option<u8>, amount: u8 },
    Mul { op: MOp, rd: u8, rs1: u8, rs2: u8 },
    /// LD (8) or LW (4, sign-extended) at x[base] + off.
    Load { bytes: u8, rd: u8, base: u8, off: u64 },
    /// SD of x[src] at x[base] + off.
    Store { base: u8, src: u8, off: u64 },
    /// Mode ADVICE (J12.1): rd unconstrained.
    Advice { rd: u8 },
    /// A branch to the unsatisfiable target: the execution has no satisfying assignment if it is taken (J12.2).
    Assert { br: Br, a: u8, b: Src },
}

impl MRow {
    pub fn regs(&self) -> (Vec<u8>, Option<u8>) {
        let src = |s: Src| match s {
            Src::Reg(r) => vec![r],
            Src::Imm(_) => vec![],
        };
        match *self {
            MRow::Alu { rd, rs1, src: s, .. } => ([vec![rs1], src(s)].concat(), Some(rd)),
            MRow::Imm { rd, .. } => (vec![], Some(rd)),
            MRow::Shift { rd, rs1, xr, .. } => ([vec![rs1], xr.into_iter().collect()].concat(), Some(rd)),
            MRow::Mul { rd, rs1, rs2, .. } => (vec![rs1, rs2], Some(rd)),
            MRow::Load { rd, base, .. } => (vec![base], Some(rd)),
            MRow::Store { base, src, .. } => (vec![base, src], None),
            MRow::Advice { rd } => (vec![], Some(rd)),
            MRow::Assert { a, b, .. } => ([vec![a], src(b)].concat(), None),
        }
    }

    pub fn mnemonic(&self) -> String {
        match *self {
            MRow::Alu { op, src: Src::Imm(_), .. } => format!("{op:?}I").to_uppercase(),
            MRow::Alu { op, .. } => format!("{op:?}").to_uppercase(),
            MRow::Imm { .. } => "IMM".into(),
            MRow::Shift { kind: ShiftKind::Rotr, xr: Some(_), .. } => "XROTR".into(),
            MRow::Shift { kind: ShiftKind::RotrwRev, xr: Some(_), .. } => "XROTRW".into(),
            MRow::Shift { kind: ShiftKind::RotrwRev, amount, .. } if amount >= 32 => "REV8W".into(),
            MRow::Shift { kind: ShiftKind::RotrwRev, .. } => "ROTRIW".into(),
            MRow::Shift { kind, .. } => format!("{kind:?}I").to_uppercase(),
            MRow::Mul { op, .. } => format!("{op:?}").to_uppercase(),
            MRow::Load { bytes: 8, .. } => "LD".into(),
            MRow::Load { .. } => "LW".into(),
            MRow::Store { .. } => "SD".into(),
            MRow::Advice { .. } => "ADVICE".into(),
            MRow::Assert { br, .. } => format!("ASSERT_B{br:?}").to_uppercase(),
        }
    }
}

/// A magnetar row in `templates.json`'s row schema `[mnemonic, rd, rs1, rs2, imm]` (imm a decimal u64 string; null where
/// the row has no such operand): Alu `[OP, rd, rs1, rs2, "0"]` or `[OPI, rd, rs1, null, k]`; IMM `[IMM, rd, null, null,
/// value]`; shifts `[.., rd, rs1, xr or null, s]` (s the shift amount); M rows `[OP, rd, rs1, rs2, "0"]`; loads `[LD|LW,
/// rd, base, null, off]`; SD `[SD, null, base, src, off]`; ADVICE `[ADVICE, rd, null, null, "0"]`; assertions
/// `[ASSERT_B.., null, a, b, "0"]` or `[ASSERT_B.., null, a, null, k]`.
pub fn mrow_json(r: &MRow) -> serde_json::Value {
    let n = r.mnemonic();
    let (rd, a, b, imm): (Option<u8>, Option<u8>, Option<u8>, u64) = match *r {
        MRow::Alu { rd, rs1, src: Src::Reg(x), .. } => (Some(rd), Some(rs1), Some(x), 0),
        MRow::Alu { rd, rs1, src: Src::Imm(k), .. } => (Some(rd), Some(rs1), None, k),
        MRow::Imm { rd, value } => (Some(rd), None, None, value),
        MRow::Shift { rd, rs1, xr, amount, .. } => (Some(rd), Some(rs1), xr, amount as u64),
        MRow::Mul { rd, rs1, rs2, .. } => (Some(rd), Some(rs1), Some(rs2), 0),
        MRow::Load { rd, base, off, .. } => (Some(rd), Some(base), None, off),
        MRow::Store { base, src, off } => (None, Some(base), Some(src), off),
        MRow::Advice { rd } => (Some(rd), None, None, 0),
        MRow::Assert { a, b: Src::Reg(x), .. } => (None, Some(a), Some(x), 0),
        MRow::Assert { a, b: Src::Imm(k), .. } => (None, Some(a), None, k),
    };
    json!([n, rd, a, b, imm.to_string()])
}

/// One Jolt template row as τ reads it (the immediate as the tracer reads it: the low 64 bits).
#[derive(Clone, Copy, Debug)]
pub struct JRow {
    pub kind: &'static str,
    pub rd: Option<u8>,
    pub rs1: Option<u8>,
    pub rs2: Option<u8>,
    pub imm: u64,
}

impl From<&JoltInstructionRow> for JRow {
    fn from(r: &JoltInstructionRow) -> JRow {
        JRow { kind: kind_name(r), rd: r.operands.rd, rs1: r.operands.rs1, rs2: r.operands.rs2, imm: r.operands.imm as u64 }
    }
}

fn need(x: Option<u8>, what: &str, row: &JRow) -> Result<u8, String> {
    x.ok_or_else(|| format!("{}: no {what}", row.kind))
}

/// The tracer's shift amount of a bitmask immediate: trailing zeros of the u64 (64 for 0).
fn tz(imm: u64) -> u32 {
    imm.trailing_zeros()
}

/// τ on one row (J11.3, table T1).
pub fn tau(row: &JRow) -> Result<Vec<MRow>, String> {
    let rd = || need(row.rd, "rd", row);
    let rs1 = || need(row.rs1, "rs1", row);
    let rs2 = || need(row.rs2, "rs2", row);
    let alu = |op| -> Result<Vec<MRow>, String> { Ok(vec![MRow::Alu { op, rd: rd()?, rs1: rs1()?, src: Src::Reg(rs2()?) }]) };
    let alui = |op| -> Result<Vec<MRow>, String> { Ok(vec![MRow::Alu { op, rd: rd()?, rs1: rs1()?, src: Src::Imm(row.imm) }]) };
    let shift = |kind, amount: u32| -> Result<Vec<MRow>, String> {
        Ok(vec![MRow::Shift { kind, rd: rd()?, rs1: rs1()?, xr: None, amount: amount as u8 }])
    };
    let xrot = |kind, amount: u8| -> Result<Vec<MRow>, String> {
        Ok(vec![MRow::Shift { kind, rd: rd()?, rs1: rs1()?, xr: Some(rs2()?), amount }])
    };
    Ok(match row.kind {
        "rv64.add" => alu(AluOp::Add)?,
        "rv64.sub" => alu(AluOp::Sub)?,
        "rv64.xor" => alu(AluOp::Xor)?,
        "rv64.or" => alu(AluOp::Or)?,
        "rv64.and" => alu(AluOp::And)?,
        "rv64.andn" => alu(AluOp::Andn)?,
        "rv64.sltu" => alu(AluOp::Sltu)?,
        "rv64.addw" => alu(AluOp::Addw)?,
        "rv64.subw" => alu(AluOp::Subw)?,
        "rv64.addi" => alui(AluOp::Add)?,
        "rv64.xori" => alui(AluOp::Xor)?,
        "rv64.andi" => alui(AluOp::And)?,
        "rv64.addiw" => alui(AluOp::Addw)?,
        "rv64.lui" => vec![MRow::Imm { rd: rd()?, value: row.imm }],
        "rv64.mul" => vec![MRow::Mul { op: MOp::Mul, rd: rd()?, rs1: rs1()?, rs2: rs2()? }],
        "rv64.mulhu" => vec![MRow::Mul { op: MOp::Mulhu, rd: rd()?, rs1: rs1()?, rs2: rs2()? }],
        "rv64.mulw" => vec![MRow::Mul { op: MOp::Mulw, rd: rd()?, rs1: rs1()?, rs2: rs2()? }],
        "rv64.ld" => vec![MRow::Load { bytes: 8, rd: rd()?, base: rs1()?, off: row.imm }],
        "rv64.sd" => vec![MRow::Store { base: rs1()?, src: rs2()?, off: row.imm }],
        "jolt.virtual.advice" => vec![MRow::Advice { rd: rd()? }],
        "jolt.virtual.assert_eq" => vec![MRow::Assert { br: Br::Ne, a: rs1()?, b: Src::Reg(rs2()?) }],
        // rs1 <= rs2 (unsigned) fails iff rs2 < rs1.
        "jolt.virtual.assert_lte" => vec![MRow::Assert { br: Br::Ltu, a: rs2()?, b: Src::Reg(rs1()?) }],
        "jolt.virtual.muli" => {
            let k = row.imm;
            if k.is_power_of_two() {
                shift(ShiftKind::Sll, k.trailing_zeros())?
            } else if rd()? != rs1()? {
                vec![MRow::Imm { rd: rd()?, value: k }, MRow::Mul { op: MOp::Mul, rd: rd()?, rs1: rs1()?, rs2: rd()? }]
            } else {
                return Err("VirtualMULI with rd = rs1 and an immediate that is not a power of two".into());
            }
        }
        // VirtualSRLI / VirtualSRAI: Rust's wrapping_shr by tz(imm), i.e. by tz mod 64.
        "jolt.virtual.srli" => shift(ShiftKind::Srl, tz(row.imm) % 64)?,
        "jolt.virtual.srai" => shift(ShiftKind::Sra, tz(row.imm) % 64)?,
        // VirtualSRLIW: sext32(low32 >> tz), 0 when tz >= 32 (checked_shr).
        "jolt.virtual.srliw" => {
            if tz(row.imm) >= 32 {
                vec![MRow::Imm { rd: rd()?, value: 0 }]
            } else {
                shift(ShiftKind::Srlw, tz(row.imm))?
            }
        }
        "jolt.virtual.rotri" => shift(ShiftKind::Rotr, tz(row.imm) % 64)?,
        // VirtualROTRIW: rotr32(low32, min(tz, 32)) zero-extended; u32::rotate_right takes the amount mod 32.
        "jolt.virtual.rotriw" => shift(ShiftKind::RotrwRev, tz(row.imm).min(32) % 32)?,
        "jolt.virtual.xorrot2" => xrot(ShiftKind::Rotr, 2)?,
        "jolt.virtual.xorrot61" => xrot(ShiftKind::Rotr, 61)?,
        "jolt.virtual.xorrot32" => xrot(ShiftKind::Rotr, 32)?,
        "jolt.virtual.xorrot24" => xrot(ShiftKind::Rotr, 24)?,
        "jolt.virtual.xorrot16" => xrot(ShiftKind::Rotr, 16)?,
        "jolt.virtual.xorrot63" => xrot(ShiftKind::Rotr, 63)?,
        "jolt.virtual.xorrotw16" => xrot(ShiftKind::RotrwRev, 16)?,
        "jolt.virtual.xorrotw12" => xrot(ShiftKind::RotrwRev, 12)?,
        "jolt.virtual.xorrotw8" => xrot(ShiftKind::RotrwRev, 8)?,
        "jolt.virtual.xorrotw7" => xrot(ShiftKind::RotrwRev, 7)?,
        "jolt.virtual.xorrotw22" => xrot(ShiftKind::RotrwRev, 22)?,
        "jolt.virtual.xorrotw19" => xrot(ShiftKind::RotrwRev, 19)?,
        "jolt.virtual.xorrotw6" => xrot(ShiftKind::RotrwRev, 6)?,
        // VirtualXORROTL1: rd = rs1 ^ rotl1(rs2) = rs1 ^ rotr63(rs2), two rows through rd.
        "jolt.virtual.xorrotl1" => {
            if rd()? == rs1()? {
                return Err("VirtualXORROTL1 with rd = rs1".into());
            }
            vec![
                MRow::Shift { kind: ShiftKind::Rotr, rd: rd()?, rs1: rs2()?, xr: None, amount: 63 },
                MRow::Alu { op: AluOp::Xor, rd: rd()?, rs1: rs1()?, src: Src::Reg(rd()?) },
            ]
        }
        "jolt.virtual.rev8_w" => shift(ShiftKind::RotrwRev, 32)?,
        "jolt.virtual.zero_extend_word" => vec![MRow::Alu { op: AluOp::And, rd: rd()?, rs1: rs1()?, src: Src::Imm(0xFFFF_FFFF) }],
        "jolt.virtual.sign_extend_word" => vec![MRow::Alu { op: AluOp::Addw, rd: rd()?, rs1: rs1()?, src: Src::Imm(0) }],
        other => return Err(format!("τ undefined on {other}")),
    })
}

#[derive(Clone, Debug, Default)]
pub struct Translated {
    pub rows: Vec<MRow>,
    /// origin[i]: the first Jolt row of the group magnetar row i translates; usize::MAX for strict-block rows.
    pub origin: Vec<usize>,
    /// (first Jolt row, Jolt rows) of every group, in order.
    pub groups: Vec<(usize, usize)>,
    pub dropped_resets: usize,
    /// Reads of unwritten inline cells replaced by x0 (rule R2).
    pub zero_reads: usize,
}

/// Strict kinds (J12.4): (modulus, operation).
pub fn strict_modulus(name: &str) -> Option<(BigUint, &'static str)> {
    let hex = |s: &str| BigUint::parse_bytes(s.as_bytes(), 16).unwrap();
    let m = match name {
        "SECP256K1_MULQ" | "SECP256K1_SQUAREQ" | "SECP256K1_DIVQ" => "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f",
        "SECP256K1_MULR" | "SECP256K1_SQUARER" | "SECP256K1_DIVR" => "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141",
        "P256_MULQ" | "P256_SQUAREQ" | "P256_DIVQ" => "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",
        "P256_MULR" | "P256_SQUARER" | "P256_DIVR" => "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
        _ => return None,
    };
    let op = if name.ends_with("DIVQ") || name.ends_with("DIVR") {
        "div"
    } else if name.contains("SQUARE") {
        "square"
    } else {
        "mul"
    };
    Some((hex(m), op))
}

/// The cell R5's guard loads write (no row reads it).
pub const GUARD_CELL: u8 = 49;

/// R5's guard loads (J11.6): (operand 1 = rs1 / 2 = rs2, doublewords from offset 0) that the host advice function reads.
pub fn sdk_guard(name: &str) -> Vec<(u8, u64)> {
    match name {
        "GRUMPKIN_DIVQ_ADV" | "GRUMPKIN_DIVR_ADV" => vec![(1, 4), (2, 4)],
        "GRUMPKIN_GLVR_ADV" => vec![(1, 4)],
        "P256_FAKE_GLV_ADV" => vec![(1, 4), (2, 8)],
        _ => vec![],
    }
}

/// Advice-only kinds (J11.6): the template stores advice words and checks nothing.
pub fn advice_only(name: &str) -> bool {
    matches!(name, "SECP256K1_GLVR_ADV" | "GRUMPKIN_DIVQ_ADV" | "GRUMPKIN_DIVR_ADV" | "GRUMPKIN_GLVR_ADV" | "P256_FAKE_GLV_ADV")
}

pub fn limbs(m: &BigUint) -> [u64; 4] {
    let d = m.to_u64_digits();
    core::array::from_fn(|i| d.get(i).copied().unwrap_or(0))
}

/// LT256(x, M) (J12.4): unsatisfiable unless x < M as 256-bit integers. 17 rows.
pub fn lt256(x: [u8; 4], m: [u64; 4]) -> Vec<MRow> {
    let [bw, lt, eq, ..] = STRICT_CELLS;
    let mut out = vec![MRow::Alu { op: AluOp::Sltu, rd: bw, rs1: x[0], src: Src::Imm(m[0]) }];
    for i in 1..4 {
        out.push(MRow::Alu { op: AluOp::Sltu, rd: lt, rs1: x[i], src: Src::Imm(m[i]) });
        out.push(MRow::Alu { op: AluOp::Xor, rd: eq, rs1: x[i], src: Src::Imm(m[i]) });
        out.push(MRow::Alu { op: AluOp::Sltu, rd: eq, rs1: eq, src: Src::Imm(1) });
        out.push(MRow::Alu { op: AluOp::And, rd: eq, rs1: eq, src: Src::Reg(bw) });
        out.push(MRow::Alu { op: AluOp::Or, rd: bw, rs1: lt, src: Src::Reg(eq) });
    }
    out.push(MRow::Assert { br: Br::Eq, a: bw, b: Src::Reg(0) });
    out
}

/// NZ(b, M) (J12.4): unsatisfiable if b = 0 or b = M (the only multiples of M below 2^256, as M > 2^255). 12 rows.
pub fn nonzero_mod(b: [u8; 4], m: [u64; 4]) -> Vec<MRow> {
    let [acc, e, ..] = STRICT_CELLS;
    let mut out = vec![
        MRow::Alu { op: AluOp::Or, rd: acc, rs1: b[0], src: Src::Reg(b[1]) },
        MRow::Alu { op: AluOp::Or, rd: acc, rs1: acc, src: Src::Reg(b[2]) },
        MRow::Alu { op: AluOp::Or, rd: acc, rs1: acc, src: Src::Reg(b[3]) },
        MRow::Assert { br: Br::Eq, a: acc, b: Src::Reg(0) },
        MRow::Alu { op: AluOp::Xor, rd: acc, rs1: b[0], src: Src::Imm(m[0]) },
    ];
    for i in 1..4 {
        out.push(MRow::Alu { op: AluOp::Xor, rd: e, rs1: b[i], src: Src::Imm(m[i]) });
        out.push(MRow::Alu { op: AluOp::Or, rd: acc, rs1: acc, src: Src::Reg(e) });
    }
    out.push(MRow::Assert { br: Br::Eq, a: acc, b: Src::Reg(0) });
    out
}

fn is_reset(r: &JRow) -> bool {
    r.kind == "rv64.addi" && r.rs1 == Some(0) && r.imm == 0 && r.rd.is_some_and(|d| d >= 32)
}

/// The sequence of a template (J11.3): rules R1 (drop the reset suffix), R2 (unwritten inline cells read x0), R3 (the
/// LW group), τ on every other row, R4 (the strict blocks; `strict` = false gives Jolt's relation alone).
pub fn translate(name: &str, template: &[JRow], strict: bool) -> Result<Translated, String> {
    if strict && name == "SECP256K1_GLVR_ADV" {
        return translate_glv_pinned(template);
    }
    let resets = template.iter().rev().take_while(|r| is_reset(r)).count();
    let mut body: Vec<JRow> = template[..template.len() - resets].to_vec();
    let mut t = Translated { dropped_resets: resets, ..Default::default() };
    // R2.
    let mut written: BTreeSet<u8> = BTreeSet::new();
    for r in body.iter_mut() {
        for f in [&mut r.rs1, &mut r.rs2] {
            if let Some(c) = *f {
                if c >= FIRST_INLINE_CELL && !written.contains(&c) {
                    *f = Some(0);
                    t.zero_reads += 1;
                }
            }
        }
        if let Some(d) = r.rd {
            written.insert(d);
        }
    }
    let strict_m = if strict { strict_modulus(name) } else { None };
    if strict_m.is_some() && body.iter().flat_map(|r| [r.rd, r.rs1, r.rs2]).flatten().any(|c| STRICT_CELLS.contains(&c)) {
        return Err(format!("{name}: the template names a strict cell"));
    }
    let s = STRICT_CELLS;
    let (rs1, rs2, rs3) = CANON;
    let push = |t: &mut Translated, rows: Vec<MRow>, origin: usize| {
        for r in rows {
            t.rows.push(r);
            t.origin.push(origin);
        }
    };
    // R5 (J11.6): the SDK-checked advice-only kinds load the input words their host function reads, first (rs3 may
    // alias an input), so that a pointer the tracer cannot read is unsatisfiable. The loaded value goes to cell 49,
    // which nothing reads.
    for (base, words) in sdk_guard(name) {
        let reg = if base == 1 { rs1 } else { rs2 };
        for w in 0..words {
            push(&mut t, vec![MRow::Load { bytes: 8, rd: GUARD_CELL, base: reg, off: 8 * w }], usize::MAX);
        }
    }
    let first_store = body.iter().position(|r| r.kind == "rv64.sd" && r.rs1 == Some(rs3));
    let mut stores_seen = 0usize;
    let mut i = 0;
    while i < body.len() {
        let r = body[i];
        if let Some((m, "div")) = &strict_m {
            if Some(i) == first_store {
                // R4, DIV: c < M on the four stored registers, a < M and b ∉ {0, M} on reloaded operands.
                let m = limbs(m);
                let c: Vec<u8> = body[i..].iter().filter(|x| x.kind == "rv64.sd" && x.rs1 == Some(rs3)).map(|x| x.rs2.unwrap()).collect();
                if c.len() != 4 {
                    return Err(format!("{name}: {} result stores", c.len()));
                }
                let mut blk = lt256([c[0], c[1], c[2], c[3]], m);
                for k in 0..4 {
                    blk.push(MRow::Load { bytes: 8, rd: s[3 + k], base: rs1, off: 8 * k as u64 });
                }
                blk.extend(lt256([s[3], s[4], s[5], s[6]], m));
                for k in 0..4 {
                    blk.push(MRow::Load { bytes: 8, rd: s[3 + k], base: rs2, off: 8 * k as u64 });
                }
                blk.extend(nonzero_mod([s[3], s[4], s[5], s[6]], m));
                push(&mut t, blk, usize::MAX);
            }
        }
        // R3: Jolt's lowering of LW.
        if r.kind == "jolt.virtual.loadw" {
            let (w, p) = (body.get(i + 1).copied(), body.get(i + 2).copied());
            let ok = matches!((w, p), (Some(w), Some(p))
                if w.kind == "jolt.virtual.windowmaskw" && p.kind == "jolt.virtual.pextsigned"
                && w.rs1 == r.rs1 && w.imm == r.imm && p.rs1 == r.rd && p.rs2 == w.rd
                && r.rd != r.rs1 && w.rd != r.rs1 && w.rd != r.rd);
            if !ok {
                return Err(format!("{name} row {i}: VirtualLoadW outside the LW group"));
            }
            let p = p.unwrap();
            t.groups.push((i, 3));
            push(&mut t, vec![MRow::Load { bytes: 4, rd: need(p.rd, "rd", &p)?, base: need(r.rs1, "rs1", &r)?, off: r.imm }], i);
            i += 3;
            continue;
        }
        if r.kind == "jolt.virtual.windowmaskw" || r.kind == "jolt.virtual.pextsigned" {
            return Err(format!("{name} row {i}: {} outside the LW group", r.kind));
        }
        t.groups.push((i, 1));
        push(&mut t, tau(&r)?, i);
        if let Some((_, "mul" | "square")) = &strict_m {
            if r.kind == "rv64.sd" && r.rs1 == Some(rs3) {
                // R4, MUL/SQUARE: copy each result limb as it is stored.
                if stores_seen >= 4 {
                    return Err(format!("{name}: more than 4 result stores"));
                }
                push(&mut t, vec![MRow::Alu { op: AluOp::Add, rd: s[3 + stores_seen], rs1: need(r.rs2, "rs2", &r)?, src: Src::Imm(0) }], usize::MAX);
                stores_seen += 1;
            }
        }
        i += 1;
    }
    if let Some((m, "mul" | "square")) = &strict_m {
        if stores_seen != 4 {
            return Err(format!("{name}: {stores_seen} result stores"));
        }
        push(&mut t, lt256([s[3], s[4], s[5], s[6]], limbs(m)), usize::MAX);
    }
    let _ = rs2;
    Ok(t)
}

/// SECP256K1_GLVR_ADV with the proposed pinning check (J11.6): the template's rows, a copy of each stored word after
/// its store, then `glv::check_rows`.
pub fn translate_glv_pinned(template: &[JRow]) -> Result<Translated, String> {
    let base = translate("SECP256K1_GLVR_ADV", template, false)?;
    let mut t = Translated { dropped_resets: base.dropped_resets, groups: base.groups.clone(), ..Default::default() };
    let kcells: [u8; 4] = [55, 56, 57, 58];
    for r in crate::glv::load_k_rows(CANON.0, kcells) {
        t.rows.push(r);
        t.origin.push(usize::MAX);
    }
    let copies: [u8; 6] = [49, 50, 51, 52, 53, 54];
    let mut stored = 0;
    for (i, r) in base.rows.iter().enumerate() {
        t.rows.push(*r);
        t.origin.push(base.origin[i]);
        if let MRow::Store { base: b, src, .. } = *r {
            if b == CANON.2 {
                if stored >= 6 || src != 48 {
                    return Err("GLVR_ADV: unexpected template shape".into());
                }
                t.rows.push(MRow::Alu { op: AluOp::Add, rd: copies[stored], rs1: src, src: Src::Imm(0) });
                t.origin.push(usize::MAX);
                stored += 1;
            }
        }
    }
    if stored != 6 {
        return Err("GLVR_ADV: expected 6 stores".into());
    }
    let (rows, max) = crate::glv::check_rows(kcells, copies, 59, 128);
    if max > 128 {
        return Err("GLVR_ADV check: cells".into());
    }
    for r in rows {
        t.rows.push(r);
        t.origin.push(usize::MAX);
    }
    Ok(t)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unsat {
    Assert { row: usize },
    Memory { row: usize, address: u64 },
}

pub struct State {
    pub x: [u64; 128],
    pub mem: BTreeMap<u64, u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read { address: u64, value: u64 },
    Write { address: u64, value: u64 },
}

pub fn rev8w(v: u64) -> u64 {
    ((v as u32).swap_bytes() as u64) | (((v >> 32) as u32).swap_bytes() as u64) << 32
}

fn sext32(v: u32) -> u64 {
    v as i32 as i64 as u64
}

/// magnetar's semantics of rows `range` (RV64IMAC rows, J11.4 modes; memory: aligned, inside the harness RAM).
pub fn interpret(rows: &[MRow], range: std::ops::Range<usize>, st: &mut State, advice: &mut VecDeque<u64>, accesses: &mut Vec<Access>) -> Result<(), Unsat> {
    for i in range {
        let x = st.x;
        let v = |s: Src| match s {
            Src::Reg(r) => x[r as usize],
            Src::Imm(k) => k,
        };
        let write = |rd: u8, val: u64, st: &mut State| {
            if rd != 0 {
                st.x[rd as usize] = val;
            }
        };
        match rows[i] {
            MRow::Alu { op, rd, rs1, src } => {
                let (a, b) = (x[rs1 as usize], v(src));
                let r = match op {
                    AluOp::Add => a.wrapping_add(b),
                    AluOp::Sub => a.wrapping_sub(b),
                    AluOp::Xor => a ^ b,
                    AluOp::Or => a | b,
                    AluOp::And => a & b,
                    AluOp::Andn => a & !b,
                    AluOp::Sltu => (a < b) as u64,
                    AluOp::Addw => sext32(a.wrapping_add(b) as u32),
                    AluOp::Subw => sext32(a.wrapping_sub(b) as u32),
                };
                write(rd, r, st);
            }
            MRow::Imm { rd, value } => write(rd, value, st),
            MRow::Shift { kind, rd, rs1, xr, amount } => {
                let a = x[rs1 as usize] ^ xr.map_or(0, |r| x[r as usize]);
                let s = amount as u32 & 63;
                let r = match kind {
                    ShiftKind::Sll => a << s,
                    ShiftKind::Srl => a >> s,
                    ShiftKind::Sra => ((a as i64) >> s) as u64,
                    ShiftKind::Srlw => {
                        assert!(s < 32, "SRLIW amount");
                        sext32((a as u32) >> s)
                    }
                    ShiftKind::Rotr => a.rotate_right(s),
                    ShiftKind::RotrwRev if s < 32 => (a as u32).rotate_right(s) as u64,
                    ShiftKind::RotrwRev => rev8w(a),
                };
                write(rd, r, st);
            }
            MRow::Mul { op, rd, rs1, rs2 } => {
                let (a, b) = (x[rs1 as usize], x[rs2 as usize]);
                let r = match op {
                    MOp::Mul => a.wrapping_mul(b),
                    MOp::Mulhu => ((a as u128 * b as u128) >> 64) as u64,
                    MOp::Mulw => sext32((a as u32).wrapping_mul(b as u32)),
                };
                write(rd, r, st);
            }
            MRow::Load { bytes, rd, base, off } => {
                let address = x[base as usize].wrapping_add(off);
                if address % bytes as u64 != 0 || !(DRAM_BASE..DRAM_BASE + DRAM_BYTES).contains(&address) {
                    return Err(Unsat::Memory { row: i, address });
                }
                let dw = address & !7;
                let word = st.mem.get(&dw).copied().unwrap_or(0);
                accesses.push(Access::Read { address: dw, value: word });
                let r = if bytes == 8 { word } else { sext32((word >> (8 * (address & 4))) as u32) };
                write(rd, r, st);
            }
            MRow::Store { base, src, off } => {
                let address = x[base as usize].wrapping_add(off);
                if address % 8 != 0 || !(DRAM_BASE..DRAM_BASE + DRAM_BYTES).contains(&address) {
                    return Err(Unsat::Memory { row: i, address });
                }
                st.mem.insert(address, x[src as usize]);
                accesses.push(Access::Write { address, value: x[src as usize] });
            }
            MRow::Advice { rd } => {
                let a = advice.pop_front().unwrap_or(0);
                write(rd, a, st);
            }
            MRow::Assert { br, a, b } => {
                let (p, q) = (x[a as usize], v(b));
                let taken = match br {
                    Br::Ne => p != q,
                    Br::Eq => p == q,
                    Br::Ltu => p < q,
                    Br::Geu => p >= q,
                };
                if taken {
                    return Err(Unsat::Assert { row: i });
                }
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------------
// The harness against Jolt's tracer.
// ------------------------------------------------------------------------------------------------------------------

/// splitmix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[derive(Clone, Debug)]
pub struct Case {
    pub rs: (u8, u8, u8),
    pub x: [u64; 32],
    pub mem: BTreeMap<u64, u64>,
}

pub struct JoltRun {
    pub cycles: Vec<Cycle>,
    pub panic: Option<String>,
    pub x: [u64; 32],
    pub mem: BTreeMap<u64, u64>,
}

thread_local! {
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn quiet_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let default = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if !QUIET.with(|q| q.get()) {
                default(info);
            }
        }));
    });
}

/// Jolt's tracer on one call (fresh emulator, 1 MiB of DRAM); RAM read back at `read`.
pub fn run_jolt(reg: &InlineRegistration, case: &Case, read: &BTreeSet<u64>) -> JoltRun {
    quiet_hook();
    let mut cpu = Cpu::new(Box::new(DefaultTerminal::default()));
    cpu.get_mut_mmu().init_memory(DRAM_BYTES);
    for (&a, &v) in &case.mem {
        cpu.mmu.store_doubleword(a, v).expect("initial store");
    }
    for i in 1..32 {
        cpu.x[i] = case.x[i] as i64;
    }
    let inline = INLINE {
        opcode: reg.opcode,
        funct3: reg.funct3,
        funct7: reg.funct7,
        address: DRAM_BASE,
        operands: FormatInline { rs1: case.rs.0, rs2: case.rs.1, rs3: case.rs.2 },
        virtual_sequence_remaining: None,
        is_first_in_sequence: false,
        is_compressed: false,
    };
    let mut cycles: Vec<Cycle> = Vec::new();
    QUIET.with(|q| q.set(true));
    let r = panic::catch_unwind(AssertUnwindSafe(|| inline.trace(&mut cpu, Some(&mut cycles))));
    QUIET.with(|q| q.set(false));
    let panic = r
        .err()
        .map(|e| e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default());
    let x = core::array::from_fn(|i| cpu.x[i] as u64);
    let mem = read.iter().map(|&a| (a, cpu.mmu.load_doubleword(a).map(|v| v.0).unwrap_or(0))).collect();
    JoltRun { cycles, panic, x, mem }
}

const REGION: u64 = 1024;

fn edge_256(rng: &mut Rng, m: Option<&BigUint>) -> [u64; 4] {
    let two256 = BigUint::from(1u8) << 256;
    let pick = rng.below(14);
    let v: BigUint = match (pick, m) {
        (0, _) => BigUint::from(0u8),
        (1, _) => BigUint::from(1u8),
        (2, Some(m)) => m - 1u8,
        (3, Some(m)) => m.clone(),
        (4, Some(m)) => m + 1u8,
        (5, _) => &two256 - 1u8,
        (6, Some(m)) => m - 2u8,
        (7, _) => BigUint::from(rng.next_u64()),
        (8, Some(m)) => &two256 - m - 1u8 + BigUint::from(rng.below(4)),
        _ => {
            let l: [u64; 4] = core::array::from_fn(|_| rng.next_u64());
            let v = to_big(&l);
            match m {
                Some(m) if pick < 12 => v % m,
                _ => v,
            }
        }
    };
    limbs(&v)
}

fn make_case(reg: &InlineRegistration, rng: &mut Rng, n: usize) -> Case {
    let regs = [5u8, 6, 7, 10, 11, 12, 13, 28, 31];
    let mut rs = (regs[rng.below(9) as usize], regs[rng.below(9) as usize], regs[rng.below(9) as usize]);
    if n % 7 == 3 {
        rs.1 = rs.0;
    }
    if n % 11 == 5 {
        rs.2 = rs.0;
    }
    let mut x: [u64; 32] = core::array::from_fn(|_| rng.next_u64());
    x[0] = 0;
    let mut mem = BTreeMap::new();
    let m = strict_modulus(reg.name).map(|(m, _)| m);
    let numeric = m.is_some() || reg.name.contains("BIGINT") || reg.name.contains("GRUMPKIN") || reg.name.contains("GLV");
    for (k, r) in [rs.0, rs.1, rs.2].iter().enumerate() {
        x[*r as usize] = DRAM_BASE + 0x1000 + k as u64 * 0x2000 + 8 * rng.below(64);
    }
    if n % 13 == 7 && rs.1 != rs.0 {
        x[rs.1 as usize] = x[rs.0 as usize] + 8 * rng.below(4); // overlapping operands
    }
    for r in [rs.0, rs.1, rs.2] {
        let base = x[r as usize];
        for w in 0..REGION / 8 {
            mem.entry(base + 8 * w).or_insert_with(|| rng.next_u64());
        }
    }
    if numeric {
        for r in [rs.0, rs.1] {
            let base = x[r as usize];
            for (w, l) in edge_256(rng, m.as_ref()).iter().enumerate() {
                mem.insert(base + 8 * w as u64, *l);
            }
        }
    }
    if reg.name.starts_with("NTT64") {
        // NTT operands: rs2 points at a table of pointers (forward: psi, twiddles, then p | pinv << 32; pointwise:
        // the dot-product operands), each into its own region of random words.
        let table = x[rs.1 as usize];
        for j in 0..16u64 {
            let region = DRAM_BASE + 0x10000 + j * 0x800;
            mem.insert(table + 8 * j, region);
            for w in 0..REGION / 8 {
                mem.entry(region + 8 * w).or_insert_with(|| rng.next_u64());
            }
        }
    }
    if reg.name == "P256_FAKE_GLV_ADV" && n % 10 != 9 {
        // A scalar below n at rs1 and a curve point (canonical affine x, y) at rs2; every tenth call keeps random words
        // (an off-curve point: deviation D5).
        use ark_ec::{AffineRepr, CurveGroup};
        use ark_ff::{BigInteger, PrimeField};
        let scalar = |rng: &mut Rng| ark_secp256r1::Fr::from_le_bytes_mod_order(&(0..32).map(|_| rng.next_u64() as u8).collect::<Vec<_>>());
        let s = scalar(rng);
        let t = scalar(rng);
        let point = (ark_secp256r1::Affine::generator() * t).into_affine();
        let (px, py) = (point.x().unwrap().into_bigint().0, point.y().unwrap().into_bigint().0);
        let (sb, pb) = (x[rs.0 as usize], x[rs.1 as usize]);
        for (i, l) in s.into_bigint().0.iter().enumerate() {
            mem.insert(sb + 8 * i as u64, *l);
        }
        for i in 0..4 {
            mem.insert(pb + 8 * i as u64, px[i]);
            mem.insert(pb + 32 + 8 * i as u64, py[i]);
        }
        let _ = s.into_bigint().to_bytes_le();
    }
    match n % 97 {
        41 => x[rs.0 as usize] = x[rs.0 as usize].wrapping_add(4), // misaligned
        59 => x[rs.2 as usize] = 0x10,                              // outside DRAM
        _ => {}
    }
    Case { rs, x, mem }
}

/// Instantiate the canonical sequence at a call site (operands x10, x11, x12 renamed; J11.2).
pub fn instantiate(t: &Translated, rs: (u8, u8, u8)) -> Vec<MRow> {
    let f = |r: u8| match r {
        r if r == CANON.0 => rs.0,
        r if r == CANON.1 => rs.1,
        r if r == CANON.2 => rs.2,
        r => r,
    };
    let fs = |s: Src| match s {
        Src::Reg(r) => Src::Reg(f(r)),
        s => s,
    };
    t.rows
        .iter()
        .map(|&r| match r {
            MRow::Alu { op, rd, rs1, src } => MRow::Alu { op, rd: f(rd), rs1: f(rs1), src: fs(src) },
            MRow::Imm { rd, value } => MRow::Imm { rd: f(rd), value },
            MRow::Shift { kind, rd, rs1, xr, amount } => MRow::Shift { kind, rd: f(rd), rs1: f(rs1), xr: xr.map(f), amount },
            MRow::Mul { op, rd, rs1, rs2 } => MRow::Mul { op, rd: f(rd), rs1: f(rs1), rs2: f(rs2) },
            MRow::Load { bytes, rd, base, off } => MRow::Load { bytes, rd: f(rd), base: f(base), off },
            MRow::Store { base, src, off } => MRow::Store { base: f(base), src: f(src), off },
            MRow::Advice { rd } => MRow::Advice { rd: f(rd) },
            MRow::Assert { br, a, b } => MRow::Assert { br, a: f(a), b: fs(b) },
        })
        .collect()
}

pub fn to_big(l: &[u64]) -> BigUint {
    let mut v = BigUint::from(0u8);
    for k in (0..l.len()).rev() {
        v = (v << 64) + l[k];
    }
    v
}

/// Relational attacks (J12.4): advice for which Jolt's own rows hold on a result or input the tracer rejects or never
/// produces. Advice order: MUL/SQUARE w0..w3; DIV c0, w0, c1, w1, ... (the template's VirtualAdvice order).
fn attacks(m: &BigUint, op: &str, a: &BigUint, b: &BigUint) -> Vec<(&'static str, Vec<u64>)> {
    let two256 = BigUint::from(1u8) << 256;
    let zero = BigUint::from(0u8);
    let mut out = Vec::new();
    if op != "div" {
        let b = if op == "square" { a } else { b };
        let prod = a * b;
        let (w, c) = (&prod / m, &prod % m);
        if &c + m < two256 && w > zero {
            out.push(("non-canonical c + m", limbs(&(&w - 1u8)).to_vec()));
        }
        if w >= two256 {
            out.push(("quotient overflow", limbs(&(&two256 - 1u8)).to_vec()));
        }
    } else {
        let interleave = |c: &BigUint, w: &BigUint| -> Vec<u64> {
            let (c, w) = (limbs(c), limbs(w));
            (0..4).flat_map(|i| [c[i], w[i]]).collect()
        };
        if b % m == zero {
            for c in [BigUint::from(5u8), m - 1u8] {
                let cb = &c * b;
                if &cb >= a && (&cb - a) % m == zero {
                    let w = (&cb - a) / m;
                    if w < two256 {
                        out.push(("divisor ≡ 0", interleave(&c, &w)));
                    }
                }
            }
        } else {
            let binv = b.modpow(&(m - 2u8), m);
            let c = ((a % m) * &binv) % m;
            let cb = &c * b;
            if a >= m && &cb >= a {
                out.push(("dividend >= m", interleave(&c, &((&cb - a) / m))));
            }
            let c2 = &c + m;
            if c2 < two256 {
                let cb2 = &c2 * b;
                if &cb2 >= a && (&cb2 - a) / m < two256 {
                    out.push(("non-canonical c + m", interleave(&c2, &((&cb2 - a) / m))));
                }
            }
        }
    }
    out
}

pub fn run(args: &[String]) -> Result<(), String> {
    let calls: usize = args.first().map(|s| s.parse().unwrap()).unwrap_or(300);
    let mut report = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let mut glv_report: Option<serde_json::Value> = None;
    for reg in registrations() {
        let rows = expand(reg, CANON.0, CANON.1, CANON.2, 0x8000_0000, false);
        let template: Vec<JRow> = rows.iter().map(JRow::from).collect();
        let strict = translate(reg.name, &template, true).map_err(|e| format!("{}: {e}", reg.name))?;
        let plain = translate(reg.name, &template, false).map_err(|e| format!("{}: {e}", reg.name))?;
        // P5J on the translated sequence: cells 40..127 read only after written; nothing written in 1..39.
        let mut written = BTreeSet::new();
        for (i, r) in strict.rows.iter().enumerate() {
            let (reads, w) = r.regs();
            for c in reads {
                if c >= 32 && !written.contains(&c) {
                    failures.push(format!("{}: magnetar row {i} reads x{c} before writing it", reg.name));
                }
            }
            if let Some(w) = w {
                if (1..40).contains(&w) {
                    failures.push(format!("{}: magnetar row {i} writes x{w}", reg.name));
                }
                written.insert(w);
            }
        }
        let strict_m = strict_modulus(reg.name);
        let (mut ok, mut aborts, mut attacks_run, mut jolt_accepts, mut rejected) = (0, 0, 0, 0, 0);
        let mut advice_only_gap = 0;
        let glv_pinned = if reg.name == "SECP256K1_GLVR_ADV" { Some(translate_glv_pinned(&template)?) } else { None };
        if let Some(p) = &glv_pinned {
            // P5J and P-I5 on the pinned sequence too.
            let mut written = BTreeSet::new();
            for (i, r) in p.rows.iter().enumerate() {
                let (reads, w) = r.regs();
                for c in reads {
                    if c >= 32 && !written.contains(&c) {
                        failures.push(format!("GLV pinned: row {i} reads x{c} before writing it"));
                    }
                }
                if let Some(w) = w {
                    if (1..40).contains(&w) {
                        failures.push(format!("GLV pinned: row {i} writes x{w}"));
                    }
                    written.insert(w);
                }
            }
        }
        // (tracer aborts made unsatisfiable, honest calls matching, attacks, attacks Jolt's rows accept)
        let mut glv_stats = (0usize, 0usize, 0usize, 0usize);
        let mut glv_kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut attack_kinds: BTreeMap<&str, usize> = BTreeMap::new();
        let mut rng = Rng(0x4a33_c0de ^ ((reg.funct7 as u64) << 8) ^ reg.funct3 as u64);
        for n in 0..calls {
            let case = make_case(reg, &mut rng, n);
            let mut read: BTreeSet<u64> = case.mem.keys().copied().collect();
            let jolt = run_jolt(reg, &case, &read);
            let advice: Vec<u64> = jolt.cycles.iter().filter(|c| matches!(c, Cycle::VirtualAdvice(_))).map(|c| c.rd_write().unwrap().2).collect();
            let seq = instantiate(&strict, case.rs);
            let fresh = |rng: &mut Rng| {
                let mut st = State { x: [0; 128], mem: case.mem.clone() };
                st.x[..32].copy_from_slice(&case.x);
                for c in 32..128 {
                    st.x[c] = rng.next_u64(); // junk: the sequence must not depend on cells 32..127
                }
                st
            };
            let mut st = fresh(&mut rng);
            let mut adv: VecDeque<u64> = advice.iter().copied().collect();
            if reg.name == "SECP256K1_GLVR_ADV" {
                // The pinned check's own advice (J11.6), after the template's six words.
                let kp = case.x[case.rs.0 as usize];
                let k: [u64; 4] = core::array::from_fn(|i| case.mem.get(&(kp.wrapping_add(8 * i as u64))).copied().unwrap_or(0));
                adv.extend(crate::glv::honest_extra(&k));
            }
            let mut acc = Vec::new();
            if let Some(msg) = &jolt.panic {
                aborts += 1;
                if interpret(&seq, 0..seq.len(), &mut st, &mut adv, &mut acc).is_ok() {
                    if reg.name == "P256_FAKE_GLV_ADV" && msg.contains("is_on_curve") {
                        // Deviation D5 (J11.6): the host function rejects an off-curve point; the rows store advice.
                        advice_only_gap += 1;
                    } else {
                        failures.push(format!("{} call {n}: the tracer panics ({msg}) but the sequence is satisfiable with its advice", reg.name));
                    }
                }
            } else {
                let mut bad = None;
                if jolt.cycles.len() != rows.len() {
                    bad = Some(format!("{} cycles for {} rows", jolt.cycles.len(), rows.len()));
                }
                let mut pos = 0;
                for &(first, count) in &strict.groups {
                    if bad.is_some() {
                        break;
                    }
                    let end = (pos..seq.len()).find(|&k| strict.origin[k] != usize::MAX && strict.origin[k] > first).unwrap_or(seq.len());
                    if let Err(u) = interpret(&seq, pos..end, &mut st, &mut adv, &mut acc) {
                        bad = Some(format!("unsatisfiable ({u:?}) on a call the tracer completes"));
                        break;
                    }
                    pos = end;
                    if let Some((rd, _, post)) = jolt.cycles[first + count - 1].rd_write() {
                        let mine = if rd == 0 { 0 } else { st.x[rd as usize] };
                        // A Jolt row writing an inline cell whose later reads R2 redirects to x0 never occurs (R2 only
                        // rewrites reads of unwritten cells), so every write is compared.
                        if mine != post {
                            bad = Some(format!("after Jolt row {} ({}): x{rd} = {mine:#x}, Jolt {post:#x}", first + count - 1, template[first + count - 1].kind));
                        }
                    }
                }
                if bad.is_none() {
                    if let Err(u) = interpret(&seq, pos..seq.len(), &mut st, &mut adv, &mut acc) {
                        bad = Some(format!("unsatisfiable ({u:?}) on a call the tracer completes"));
                    }
                }
                if bad.is_none() {
                    let jw: Vec<Access> = jolt
                        .cycles
                        .iter()
                        .filter_map(|c| match c.ram_access() {
                            RamAccess::Write(w) => Some(Access::Write { address: w.address, value: w.post_value }),
                            _ => None,
                        })
                        .collect();
                    let mw: Vec<Access> = acc.iter().filter(|a| matches!(a, Access::Write { .. })).copied().collect();
                    if jw != mw {
                        bad = Some("RAM writes differ".into());
                    }
                    for a in &acc {
                        let (Access::Read { address, .. } | Access::Write { address, .. }) = a;
                        read.insert(*address);
                    }
                    let jolt2 = run_jolt(reg, &case, &read);
                    if let Some(a) = read.iter().find(|a| jolt2.mem.get(a).copied().unwrap_or(0) != st.mem.get(a).copied().unwrap_or(0)) {
                        bad = Some(format!("final RAM differs at {a:#x}"));
                    }
                    if jolt.x[1..] != st.x[1..32] {
                        bad = Some("x1..x31 differ".into());
                    }
                    if !adv.is_empty() {
                        bad = Some(format!("{} advice words unused", adv.len()));
                    }
                }
                match bad {
                    Some(b) => failures.push(format!("{} call {n} {:?}: {b}", reg.name, case.rs)),
                    None => ok += 1,
                }
            }
            if let Some(pinned) = &glv_pinned {
                let seqp = instantiate(pinned, case.rs);
                let kptr = case.x[case.rs.0 as usize];
                let k: [u64; 4] = core::array::from_fn(|i| case.mem.get(&(kptr.wrapping_add(8 * i as u64))).copied().unwrap_or(0));
                let run_p = |words: &[u64], extra: &[u64], rng: &mut Rng| {
                    let mut st = fresh(rng);
                    let mut q: VecDeque<u64> = words.iter().chain(extra.iter()).copied().collect();
                    let mut acc = Vec::new();
                    let r = interpret(&seqp, 0..seqp.len(), &mut st, &mut q, &mut acc);
                    (r, st)
                };
                if jolt.panic.is_some() {
                    let (r, _) = run_p(&advice, &crate::glv::honest_extra(&k), &mut rng);
                    if r.is_ok() {
                        failures.push(format!("GLV pinned call {n}: the tracer panics but the pinned sequence is satisfiable"));
                    } else {
                        glv_stats.0 += 1;
                    }
                } else {
                    let extra = crate::glv::honest_extra(&k);
                    let (r, st) = run_p(&advice, &extra, &mut rng);
                    match r {
                        Err(u) => failures.push(format!("GLV pinned call {n}: honest call unsatisfiable ({u:?})")),
                        Ok(()) => {
                            let out = case.x[case.rs.2 as usize];
                            if (0..6).any(|i| st.mem.get(&(out + 8 * i)).copied() != Some(advice[i as usize])) {
                                failures.push(format!("GLV pinned call {n}: stored words differ"));
                            } else {
                                glv_stats.1 += 1;
                            }
                        }
                    }
                    for (what, words, extra2) in glv_attacks(&advice, &extra) {
                        glv_stats.2 += 1;
                        let (r, _) = run_p(&words, &extra2, &mut rng);
                        let plain_ok = {
                            let seq0 = instantiate(&plain, case.rs);
                            let mut st = fresh(&mut rng);
                            let mut q: VecDeque<u64> = words.iter().copied().collect();
                            interpret(&seq0, 0..seq0.len(), &mut st, &mut q, &mut Vec::new()).is_ok()
                        };
                        if plain_ok {
                            glv_stats.3 += 1;
                        }
                        if r.is_ok() {
                            failures.push(format!("GLV pinned call {n}: attack '{what}' passes"));
                        } else {
                            *glv_kinds.entry(what).or_default() += 1;
                        }
                    }
                }
            }
            if let Some((m, op)) = &strict_m {
                let p = |r: u8| case.x[r as usize];
                let aligned = |a: u64| a % 8 == 0 && (DRAM_BASE..DRAM_BASE + DRAM_BYTES - 64).contains(&a);
                if !(aligned(p(case.rs.0)) && aligned(p(case.rs.1)) && aligned(p(case.rs.2))) {
                    continue;
                }
                let word = |base: u64| -> [u64; 4] { core::array::from_fn(|k| case.mem.get(&(base + 8 * k as u64)).copied().unwrap_or(0)) };
                let (a, b) = (to_big(&word(p(case.rs.0))), to_big(&word(p(case.rs.1))));
                for (what, words) in attacks(m, op, &a, &b) {
                    attacks_run += 1;
                    *attack_kinds.entry(what).or_default() += 1;
                    let mut try_with = |t: &Translated| {
                        let seq = instantiate(t, case.rs);
                        let mut st = fresh(&mut rng);
                        let mut q: VecDeque<u64> = words.iter().copied().collect();
                        interpret(&seq, 0..seq.len(), &mut st, &mut q, &mut Vec::new())
                    };
                    if try_with(&plain).is_ok() {
                        jolt_accepts += 1;
                    }
                    if try_with(&strict).is_err() {
                        rejected += 1;
                    } else {
                        failures.push(format!("{} call {n}: attack '{what}' passes the strict sequence", reg.name));
                    }
                }
            }
        }
        if let Some(p) = &glv_pinned {
            println!(
                "  GLVR_ADV pinned (J11.6 proposal): {} rows (template {} + copies 6 + check {}); aborts unsatisfiable {}, honest calls match {}, attacks rejected {} of {} (Jolt's rows accept {}) {:?}",
                p.rows.len(), plain.rows.len(), p.rows.len() - plain.rows.len() - 6, glv_stats.0, glv_stats.1,
                glv_kinds.values().sum::<usize>(), glv_stats.2, glv_stats.3, glv_kinds
            );
            glv_report = Some(json!({"rows": p.rows.len(), "aborts_unsatisfiable": glv_stats.0, "honest_match": glv_stats.1,
                "attacks": glv_stats.2, "attacks_accepted_by_jolt_rows": glv_stats.3, "attacks_rejected": glv_kinds}));
        }
        let mut mix: BTreeMap<String, usize> = BTreeMap::new();
        for r in &strict.rows {
            *mix.entry(r.mnemonic()).or_default() += 1;
        }
        let jolt_ld_sd = template.iter().filter(|r| r.kind == "rv64.ld" || r.kind == "rv64.sd").count();
        println!(
            "{:<32} jolt {:>5} resets {:>3} magnetar {:>5} strict +{:>2} zero-reads {:>2} | calls {} ok {} aborts {} (P-256 off-curve, rows satisfiable (D5): {}) attacks {} (Jolt's rows accept {}, strict rejects {})",
            reg.name,
            rows.len(),
            strict.dropped_resets,
            strict.rows.len(),
            strict.rows.len() - plain.rows.len(),
            strict.zero_reads,
            calls,
            ok,
            aborts,
            advice_only_gap,
            attacks_run,
            jolt_accepts,
            rejected
        );
        report.push(json!({
            "name": reg.name, "opcode": reg.opcode, "funct3": reg.funct3, "funct7": reg.funct7,
            "jolt_rows": rows.len(), "reset_rows": strict.dropped_resets, "zero_reads": strict.zero_reads,
            "jolt_ld_sd": jolt_ld_sd,
            "magnetar_rows": strict.rows.len(), "magnetar_rows_without_strict": plain.rows.len(),
            "strict_rows": strict.rows.len() - plain.rows.len(),
            "advice_only": advice_only(reg.name), "strict": strict_m.is_some(),
            "reads_rs3": template.iter().any(|r| [r.rd, r.rs1, r.rs2].contains(&Some(CANON.2))),
            "mix": mix,
            "calls": calls, "ok": ok, "aborts": aborts, "p256_off_curve_aborts_rows_satisfiable": advice_only_gap,
            "attacks": attacks_run, "attack_kinds": attack_kinds,
            "attacks_accepted_by_jolt_rows": jolt_accepts, "attacks_rejected_by_strict": rejected,
        }));
    }
    let out = json!({"schema": "j3-inline-translate/v1", "jolt_pin": crate::PIN, "calls_per_inline": calls, "inlines": report,
        "glvr_adv_pinned": glv_report, "failures": failures});
    std::fs::write("../data/translate.json", serde_json::to_string_pretty(&out).unwrap()).map_err(|e| e.to_string())?;
    if failures.is_empty() {
        println!("translate: OK");
        Ok(())
    } else {
        for f in failures.iter().take(40) {
            println!("FAIL {f}");
        }
        Err(format!("{} failures", failures.len()))
    }
}

/// Alternative GLV outputs the pinning check must reject: other lattice points with both magnitudes below 2^128
/// (basis (A1, -B1), (A2, A1)), a negative zero, a sign word of 2, and β1 - 1 with ρ1 + 2n.
fn glv_attacks(words: &[u64], extra: &[u64]) -> Vec<(&'static str, Vec<u64>, Vec<u64>)> {
    use crate::glv::{big, A1, A2, B1, N};
    use num_bigint::{BigInt, Sign};
    let signed = |s: u64, lo: u64, hi: u64| {
        let m = BigInt::from_biguint(Sign::Plus, big(&[lo, hi]));
        if s == 1 { -m } else { m }
    };
    let (k1, k2) = (signed(words[0], words[1], words[2]), signed(words[3], words[4], words[5]));
    let (a1, b1, a2) = (BigInt::from(big(&A1)), BigInt::from(big(&B1)), BigInt::from(big(&A2)));
    let bound: BigInt = BigInt::from(1u8) << 128usize;
    let enc = |v: &BigInt| -> (u64, u64, u64) {
        let (sg, m) = (v.sign() == Sign::Minus, v.magnitude().clone());
        let l = crate::translate::limbs(&m);
        (sg as u64, l[0], l[1])
    };
    let mut out = Vec::new();
    for i in -3i32..=3 {
        for j in -3i32..=3 {
            if i == 0 && j == 0 {
                continue;
            }
            let x = &k1 + BigInt::from(i) * &a1 + BigInt::from(j) * &a2;
            let y = &k2 - BigInt::from(i) * &b1 + BigInt::from(j) * &a1;
            if x.magnitude() < bound.magnitude() && y.magnitude() < bound.magnitude() {
                let (s1, l1, h1) = enc(&x);
                let (s2, l2, h2) = enc(&y);
                out.push(("lattice shift", vec![s1, l1, h1, s2, l2, h2], extra.to_vec()));
            }
        }
    }
    let mut w = words.to_vec();
    w[0] = 2;
    out.push(("sign word 2", w, extra.to_vec()));
    if words[1] == 0 && words[2] == 0 {
        let mut w = words.to_vec();
        w[0] = 1;
        out.push(("negative zero", w, extra.to_vec()));
    }
    // A zero k1 is rare; force the negative-zero case on k2 = 0 too.
    if words[4] == 0 && words[5] == 0 {
        let mut w = words.to_vec();
        w[3] = 1;
        out.push(("negative zero", w, extra.to_vec()));
    }
    // β1 - 1 with ρ1 + 2n (the identity still holds; the range check must fail).
    let beta1 = big(&extra[0..3]);
    if beta1 > num_bigint::BigUint::from(0u8) {
        let rho1 = big(&extra[3..8]) + big(&N) * 2u8;
        let mut e = Vec::new();
        e.extend(limbs_n5(&(beta1 - 1u8), 3));
        e.extend(limbs_n5(&rho1, 5));
        e.extend_from_slice(&extra[8..]);
        out.push(("beta - 1, rho + 2n", words.to_vec(), e));
    }
    out
}

fn limbs_n5(v: &num_bigint::BigUint, n: usize) -> Vec<u64> {
    let d = v.to_u64_digits();
    (0..n).map(|i| d.get(i).copied().unwrap_or(0)).collect()
}
