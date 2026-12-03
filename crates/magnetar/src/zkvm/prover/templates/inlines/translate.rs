//! The translation R of J11.3: R1 (drop the reset suffix), R2 (a read of a never-written inline cell reads x0), R3
//! (Jolt's LW lowering is one LW row), τ (table T1) on every other row, then R4 (the strict blocks, J12.4; the GLV
//! pinning check, J11.6) and R5 (the guard loads, J11.6). P-I1 (kinds), P-I2 (LW groups), P-I4 (rd ≠ rs1) and P-I7
//! (reserved cells, on Jolt's template before R4/R5) fail closed here.

use super::data::{JRow, JoltTemplate, CANON};
use super::{class_of, glv, guard, premises, strict, AluOp, Br, CRow, Class, InlineTemplate, MOp, Origin, Reg, ShiftKind, Src, TemplateError};

/// First inline cell (Jolt's vr48): R2 applies to cells 48..127.
pub const FIRST_INLINE_CELL: u8 = 48;

fn premise(name: &str, premise: &'static str, detail: String) -> TemplateError {
    TemplateError::Premise { kind: name.to_string(), premise, detail }
}

/// Canonical register number → operand: x10, x11, x12 are the site's rs1, rs2, rs3 (J11.2 S1).
fn reg(r: u8) -> Reg {
    match r {
        r if r == CANON.0 => Reg::Rs1,
        r if r == CANON.1 => Reg::Rs2,
        r if r == CANON.2 => Reg::Rs3,
        r => Reg::X(r),
    }
}

fn is_reset(r: &JRow) -> bool {
    r.kind == "rv64.addi" && r.rs1 == Some(0) && r.imm == 0 && r.rd.is_some_and(|d| d >= 32)
}

/// The tracer's shift amount of a bitmask immediate: trailing zeros of the u64 (64 for 0).
fn tz(imm: u64) -> u32 {
    imm.trailing_zeros()
}

/// τ on one row (table T1).
fn tau(name: &str, row: &JRow) -> Result<Vec<CRow>, TemplateError> {
    let need = |x: Option<u8>, what: &str| x.map(reg).ok_or_else(|| premise(name, "P-I1", format!("{}: no {what}", row.kind)));
    let rd = || need(row.rd, "rd");
    let rs1 = || need(row.rs1, "rs1");
    let rs2 = || need(row.rs2, "rs2");
    let alu = |op| -> Result<Vec<CRow>, TemplateError> { Ok(vec![CRow::Alu { op, rd: rd()?, rs1: rs1()?, src: Src::Reg(rs2()?) }]) };
    let alui = |op| -> Result<Vec<CRow>, TemplateError> { Ok(vec![CRow::Alu { op, rd: rd()?, rs1: rs1()?, src: Src::Imm(row.imm) }]) };
    let shift = |kind, amount: u32| -> Result<Vec<CRow>, TemplateError> {
        Ok(vec![CRow::Shift { kind, rd: rd()?, rs1: rs1()?, xr: None, amount: amount as u8 }])
    };
    let xrot = |kind, amount: u8| -> Result<Vec<CRow>, TemplateError> {
        Ok(vec![CRow::Shift { kind, rd: rd()?, rs1: rs1()?, xr: Some(rs2()?), amount }])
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
        "rv64.lui" => vec![CRow::Imm { rd: rd()?, value: row.imm }],
        "rv64.mul" => vec![CRow::Mul { op: MOp::Mul, rd: rd()?, rs1: rs1()?, rs2: rs2()? }],
        "rv64.mulhu" => vec![CRow::Mul { op: MOp::Mulhu, rd: rd()?, rs1: rs1()?, rs2: rs2()? }],
        "rv64.mulw" => vec![CRow::Mul { op: MOp::Mulw, rd: rd()?, rs1: rs1()?, rs2: rs2()? }],
        "rv64.ld" => vec![CRow::Load { bytes: 8, rd: rd()?, base: rs1()?, off: row.imm }],
        "rv64.sd" => vec![CRow::Store { base: rs1()?, src: rs2()?, off: row.imm }],
        "jolt.virtual.advice" => vec![CRow::Advice { rd: rd()? }],
        // VirtualAssertEQ: fails iff rs1 ≠ rs2 (every template has imm = 0).
        "jolt.virtual.assert_eq" => vec![CRow::Assert { br: Br::Ne, a: rs1()?, b: Src::Reg(rs2()?) }],
        // VirtualAssertLTE: rs1 <= rs2 (unsigned) fails iff rs2 < rs1.
        "jolt.virtual.assert_lte" => vec![CRow::Assert { br: Br::Ltu, a: rs2()?, b: Src::Reg(rs1()?) }],
        "jolt.virtual.muli" => {
            let k = row.imm;
            if k.is_power_of_two() {
                shift(ShiftKind::Sll, k.trailing_zeros())?
            } else if rd()? != rs1()? {
                vec![CRow::Imm { rd: rd()?, value: k }, CRow::Mul { op: MOp::Mul, rd: rd()?, rs1: rs1()?, rs2: rd()? }]
            } else {
                return Err(premise(name, "P-I4", "VirtualMULI with rd = rs1 and an imm that is not a power of two".into()));
            }
        }
        "jolt.virtual.srli" => shift(ShiftKind::Srl, tz(row.imm) % 64)?,
        "jolt.virtual.srai" => shift(ShiftKind::Sra, tz(row.imm) % 64)?,
        "jolt.virtual.srliw" => {
            if tz(row.imm) >= 32 {
                vec![CRow::Imm { rd: rd()?, value: 0 }]
            } else {
                shift(ShiftKind::Srlw, tz(row.imm))?
            }
        }
        "jolt.virtual.rotri" => shift(ShiftKind::Rotr, tz(row.imm) % 64)?,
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
                return Err(premise(name, "P-I4", "VirtualXORROTL1 with rd = rs1".into()));
            }
            vec![
                CRow::Shift { kind: ShiftKind::Rotr, rd: rd()?, rs1: rs2()?, xr: None, amount: 63 },
                CRow::Alu { op: AluOp::Xor, rd: rd()?, rs1: rs1()?, src: Src::Reg(rd()?) },
            ]
        }
        "jolt.virtual.rev8_w" => shift(ShiftKind::RotrwRev, 32)?,
        "jolt.virtual.zero_extend_word" => vec![CRow::Alu { op: AluOp::And, rd: rd()?, rs1: rs1()?, src: Src::Imm(0xFFFF_FFFF) }],
        other => return Err(premise(name, "P-I1", format!("τ undefined on {other}"))),
    })
}

/// M_k = R(J_k) for one kind (J11.3), with its class, R2 count and S2 flag.
pub fn build(jt: &JoltTemplate) -> Result<InlineTemplate, TemplateError> {
    let name = jt.name.as_str();
    let class = class_of(name).ok_or_else(|| premise(name, "P-I1", "a kind outside S_J's 27 has no class".into()))?;
    premises::check_reserved(jt, class).map_err(|d| premise(name, "P-I7", d))?;
    // J11.5: the hash and integer kinds take no advice (their rows are deterministic).
    if matches!(class, Class::Hash | Class::Integer) && jt.rows.iter().any(|r| r.kind == "jolt.virtual.advice") {
        return Err(premise(name, "J11.5", "an advice row in a hash or integer kind".into()));
    }
    let reads_rs3 = jt.rows.iter().any(|r| [r.rd, r.rs1, r.rs2].contains(&Some(CANON.2)));
    // R1.
    let resets = jt.rows.iter().rev().take_while(|r| is_reset(r)).count();
    let mut body: Vec<JRow> = jt.rows[..jt.rows.len() - resets].to_vec();
    // R2.
    let mut zero_reads = 0;
    let mut written = [false; 128];
    for r in body.iter_mut() {
        for f in [&mut r.rs1, &mut r.rs2] {
            if let Some(c) = *f {
                if c >= FIRST_INLINE_CELL && !written[c as usize] {
                    *f = Some(0);
                    zero_reads += 1;
                }
            }
        }
        if let Some(d) = r.rd {
            written[d as usize] = true;
        }
    }
    let mut t = InlineTemplate {
        name: jt.name.clone(),
        key: jt.key,
        class,
        jolt_rows: jt.rows.len(),
        resets,
        zero_reads,
        reads_rs3,
        jolt_sha256: jt.sha256.clone(),
        rows: Vec::new(),
        origin: Vec::new(),
    };
    let push = |t: &mut InlineTemplate, rows: Vec<CRow>, origin: Origin| {
        for r in rows {
            t.rows.push(r);
            t.origin.push(origin);
        }
    };
    // R5 (and the GLV check's loads of k): before the template's stores.
    match class {
        Class::SdkChecked => push(&mut t, guard::rows(name), Origin::Added),
        Class::Pinned => push(&mut t, glv::load_k_rows(), Origin::Added),
        _ => {}
    }
    let strict_m = if class == Class::Strict { strict::modulus(name) } else { None };
    let first_store = body.iter().position(|r| r.kind == "rv64.sd" && r.rs1 == Some(CANON.2));
    // R4's DIV block reads the four result registers before the first result store: the stores must be the template's
    // last rows, so that no row between the block and a store writes them.
    if let (Some((_, strict::Op::Div)), Some(f)) = (strict_m, first_store) {
        if !body[f..].iter().all(|x| x.kind == "rv64.sd" && x.rs1 == Some(CANON.2)) {
            return Err(premise(name, "R4", format!("DIV: a row after the first result store (row {f}) is not a result store")));
        }
    }
    let mut stores = 0usize;
    let mut result_stores = 0usize;
    let mut i = 0;
    while i < body.len() {
        let r = body[i];
        if let Some((m, strict::Op::Div)) = strict_m {
            if Some(i) == first_store {
                let c: Vec<Reg> =
                    body[i..].iter().filter(|x| x.kind == "rv64.sd" && x.rs1 == Some(CANON.2)).filter_map(|x| x.rs2).map(reg).collect();
                push(&mut t, strict::div_block(name, &c, m)?, Origin::Added);
            }
        }
        // R3: VirtualLoadW d, b, o; VirtualWindowMaskW k, b, o; VirtualPextSigned rd, d, k.
        if r.kind == "jolt.virtual.loadw" {
            let (w, p) = (body.get(i + 1).copied(), body.get(i + 2).copied());
            let group = match (w, p) {
                (Some(w), Some(p))
                    if w.kind == "jolt.virtual.windowmaskw"
                        && p.kind == "jolt.virtual.pextsigned"
                        && w.rs1 == r.rs1
                        && w.imm == r.imm
                        && p.rs1 == r.rd
                        && p.rs2 == w.rd
                        && r.rd != r.rs1
                        && w.rd != r.rs1
                        && w.rd != r.rd
                        // d and the mask are Jolt's instruction temporaries 40..47 (J11.3 R3): the one LW row writes
                        // neither, so a guest register there would keep Jolt's value only by accident.
                        && r.rd.is_some_and(|d| (40..48).contains(&d))
                        && w.rd.is_some_and(|d| (40..48).contains(&d)) =>
                {
                    Some((p.rd, r.rs1))
                }
                _ => None,
            };
            let Some((Some(rd), Some(base))) = group else {
                return Err(premise(name, "P-I2", format!("row {i}: VirtualLoadW outside an LW group")));
            };
            push(&mut t, vec![CRow::Load { bytes: 4, rd: reg(rd), base: reg(base), off: r.imm }], Origin::Jolt { first: i, count: 3 });
            i += 3;
            continue;
        }
        if r.kind == "jolt.virtual.windowmaskw" || r.kind == "jolt.virtual.pextsigned" {
            return Err(premise(name, "P-I2", format!("row {i}: {} outside an LW group", r.kind)));
        }
        push(&mut t, tau(name, &r)?, Origin::Jolt { first: i, count: 1 });
        if r.kind == "rv64.sd" && r.rs1 == Some(CANON.2) {
            // R4 takes the i-th result store as word i (the MUL/SQUARE limb copies, the DIV block's c in store order,
            // the GLV word copies): its offset must be 8i.
            if matches!(class, Class::Strict | Class::Pinned) {
                if r.imm != 8 * result_stores as u64 {
                    return Err(premise(name, "R4", format!("result store {result_stores} at offset {} (not {})", r.imm, 8 * result_stores)));
                }
                result_stores += 1;
            }
            match (class, strict_m) {
                (Class::Strict, Some((_, strict::Op::MulOrSquare))) => {
                    push(&mut t, strict::copy_limb(name, stores, r.rs2.map(reg))?, Origin::Added);
                    stores += 1;
                }
                (Class::Pinned, _) => {
                    push(&mut t, glv::copy_word(stores, r.rs2.map(reg)).map_err(|d| premise(name, "GLV", d))?, Origin::Added);
                    stores += 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    match (class, strict_m) {
        (Class::Strict, Some((m, strict::Op::MulOrSquare))) => {
            if stores != 4 {
                return Err(premise(name, "R4", format!("{stores} result stores")));
            }
            push(&mut t, strict::mul_tail(m), Origin::Added);
        }
        (Class::Pinned, _) => {
            if stores != 6 {
                return Err(premise(name, "GLV", format!("{stores} stores")));
            }
            push(&mut t, glv::check_rows(), Origin::Added);
        }
        _ => {}
    }
    Ok(t)
}
