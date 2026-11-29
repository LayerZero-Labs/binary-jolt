//! R4 for the twelve modular kinds (specs/binary-jolt/jolt/J12-virtual.md J12.4): blocks that make the
//! sequence satisfiable exactly when the tracer completes and force the tracer's canonical result. MUL/SQUARE: copy
//! each result limb as it is stored, then LT256(c, m). DIV: before the result stores, LT256(c, m), then a < m and
//! b ∉ {0, m} on reloaded operands (NZM). Cells s0..s6 = 120..126 (P-I7 keeps them free in Jolt's template).

use super::{AluOp, Br, CRow, Reg, Src, TemplateError};

/// The strict blocks' cells: bw, lt, eq, then four limbs (J12.4).
pub const CELLS: [u8; 7] = [120, 121, 122, 123, 124, 125, 126];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    MulOrSquare,
    Div,
}

/// The modulus (four little-endian limbs) and operation of a strict kind.
pub fn modulus(name: &str) -> Option<([u64; 4], Op)> {
    const SECP_P: [u64; 4] = [0xFFFF_FFFE_FFFF_FC2F, u64::MAX, u64::MAX, u64::MAX];
    const SECP_N: [u64; 4] = [0xBFD2_5E8C_D036_4141, 0xBAAE_DCE6_AF48_A03B, 0xFFFF_FFFF_FFFF_FFFE, u64::MAX];
    const P256_P: [u64; 4] = [u64::MAX, 0x0000_0000_FFFF_FFFF, 0, 0xFFFF_FFFF_0000_0001];
    const P256_N: [u64; 4] = [0xF3B9_CAC2_FC63_2551, 0xBCE6_FAAD_A717_9E84, u64::MAX, 0xFFFF_FFFF_0000_0000];
    let m = match name {
        "SECP256K1_MULQ" | "SECP256K1_SQUAREQ" | "SECP256K1_DIVQ" => SECP_P,
        "SECP256K1_MULR" | "SECP256K1_SQUARER" | "SECP256K1_DIVR" => SECP_N,
        "P256_MULQ" | "P256_SQUAREQ" | "P256_DIVQ" => P256_P,
        "P256_MULR" | "P256_SQUARER" | "P256_DIVR" => P256_N,
        _ => return None,
    };
    let op = if name.ends_with("DIVQ") || name.ends_with("DIVR") { Op::Div } else { Op::MulOrSquare };
    Some((m, op))
}

fn x(c: u8) -> Reg {
    Reg::X(c)
}

/// LT256(x, M): unsatisfiable unless x < M as 256-bit integers (17 rows; borrow chain, high limb decides).
pub fn lt256(v: [Reg; 4], m: [u64; 4]) -> Vec<CRow> {
    let (bw, lt, eq) = (x(CELLS[0]), x(CELLS[1]), x(CELLS[2]));
    let mut out = vec![CRow::Alu { op: AluOp::Sltu, rd: bw, rs1: v[0], src: Src::Imm(m[0]) }];
    for i in 1..4 {
        out.push(CRow::Alu { op: AluOp::Sltu, rd: lt, rs1: v[i], src: Src::Imm(m[i]) });
        out.push(CRow::Alu { op: AluOp::Xor, rd: eq, rs1: v[i], src: Src::Imm(m[i]) });
        out.push(CRow::Alu { op: AluOp::Sltu, rd: eq, rs1: eq, src: Src::Imm(1) });
        out.push(CRow::Alu { op: AluOp::And, rd: eq, rs1: eq, src: Src::Reg(bw) });
        out.push(CRow::Alu { op: AluOp::Or, rd: bw, rs1: lt, src: Src::Reg(eq) });
    }
    out.push(CRow::Assert { br: Br::Eq, a: bw, b: Src::Reg(Reg::X(0)) });
    out
}

/// NZM(y, M): unsatisfiable if y = 0 or y = M, the only multiples of M below 2^256 since M > 2^255 (12 rows).
pub fn nonzero_mod(y: [Reg; 4], m: [u64; 4]) -> Vec<CRow> {
    let (acc, e) = (x(CELLS[0]), x(CELLS[1]));
    let mut out = vec![
        CRow::Alu { op: AluOp::Or, rd: acc, rs1: y[0], src: Src::Reg(y[1]) },
        CRow::Alu { op: AluOp::Or, rd: acc, rs1: acc, src: Src::Reg(y[2]) },
        CRow::Alu { op: AluOp::Or, rd: acc, rs1: acc, src: Src::Reg(y[3]) },
        CRow::Assert { br: Br::Eq, a: acc, b: Src::Reg(Reg::X(0)) },
        CRow::Alu { op: AluOp::Xor, rd: acc, rs1: y[0], src: Src::Imm(m[0]) },
    ];
    for i in 1..4 {
        out.push(CRow::Alu { op: AluOp::Xor, rd: e, rs1: y[i], src: Src::Imm(m[i]) });
        out.push(CRow::Alu { op: AluOp::Or, rd: acc, rs1: acc, src: Src::Reg(e) });
    }
    out.push(CRow::Assert { br: Br::Eq, a: acc, b: Src::Reg(Reg::X(0)) });
    out
}

/// MUL/SQUARE: after the template's i-th result store `SD rs3, r, 8i`, copy r into s(3+i) (one row).
pub fn copy_limb(name: &str, i: usize, r: Option<Reg>) -> Result<Vec<CRow>, TemplateError> {
    match (i < 4, r) {
        (true, Some(r)) => Ok(vec![CRow::Alu { op: AluOp::Add, rd: x(CELLS[3 + i]), rs1: r, src: Src::Imm(0) }]),
        _ => Err(TemplateError::Premise { kind: name.into(), premise: "R4", detail: format!("result store {i}") }),
    }
}

/// MUL/SQUARE: LT256 on the four copies, at the end (17 rows).
pub fn mul_tail(m: [u64; 4]) -> Vec<CRow> {
    lt256([x(CELLS[3]), x(CELLS[4]), x(CELLS[5]), x(CELLS[6])], m)
}

/// DIV, before the template's first result store (54 rows): LT256 on the four registers the stores write (c),
/// then a (reloaded from rs1) < m, then b (reloaded from rs2) ∉ {0, m}.
pub fn div_block(name: &str, c: &[Reg], m: [u64; 4]) -> Result<Vec<CRow>, TemplateError> {
    if c.len() != 4 {
        return Err(TemplateError::Premise { kind: name.into(), premise: "R4", detail: format!("{} result stores", c.len()) });
    }
    let s = [x(CELLS[3]), x(CELLS[4]), x(CELLS[5]), x(CELLS[6])];
    let mut out = lt256([c[0], c[1], c[2], c[3]], m);
    for (k, &d) in s.iter().enumerate() {
        out.push(CRow::Load { bytes: 8, rd: d, base: Reg::Rs1, off: 8 * k as u64 });
    }
    out.extend(lt256(s, m));
    for (k, &d) in s.iter().enumerate() {
        out.push(CRow::Load { bytes: 8, rd: d, base: Reg::Rs2, off: 8 * k as u64 });
    }
    out.extend(nonzero_mod(s, m));
    Ok(out)
}
