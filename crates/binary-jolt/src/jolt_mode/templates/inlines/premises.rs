//! The table builder's fail-closed premises on C's inline templates (J11.3 P-I1..P-I6, J11.4 P-X, J12.4 P-I7).
//! P-I1, P-I2 and P-I4 are checked while translating ([`super::translate`]); P-I7 on Jolt's template before R4
//! and R5; P5J (P-I3), P-I5, P-I6 and P-X on the result.

use super::*;

fn err(t: &InlineTemplate, premise: &'static str, detail: String) -> TemplateError {
    TemplateError::Premise { kind: t.name.clone(), premise, detail }
}

/// P-I7 on Jolt's template (before R4/R5): the cells R4's blocks, the GLV check and R5's guards use are free.
pub fn check_reserved(jt: &data::JoltTemplate, class: Class) -> Result<(), String> {
    let named = jt.rows.iter().flat_map(|r| [r.rd, r.rs1, r.rs2]).flatten();
    match class {
        Class::Strict => match named.into_iter().find(|c| strict::CELLS.contains(c)) {
            Some(c) => Err(format!("names strict cell x{c}")),
            None => Ok(()),
        },
        Class::Pinned | Class::SdkChecked => match named.into_iter().find(|&c| (49..128).contains(&c)) {
            Some(c) => Err(format!("names cell x{c} (49..127 are the check's and the guards')")),
            None => Ok(()),
        },
        _ => Ok(()),
    }
}

pub fn check(t: &InlineTemplate) -> Result<(), TemplateError> {
    // P5J / P-I3: a cell in 32..127 is read only after a row of the sequence wrote it.
    let mut written = [false; 128];
    for (i, r) in t.rows.iter().enumerate() {
        let (reads, w) = r.regs();
        for g in reads {
            if let Some(c) = g.cell() {
                if c >= 32 && !written[c as usize] {
                    return Err(err(t, "P-I3 (P5J)", format!("row {i} reads x{c} before writing it")));
                }
            }
        }
        if let Some(w) = w {
            match w {
                // P-I5: writes only x0 and 40..127 (never an operand register, a guest register, v32..v39).
                Reg::X(c) if c == 0 || (40..128).contains(&c) => written[c as usize] = true,
                other => return Err(err(t, "P-I5", format!("row {i} writes {other:?}"))),
            }
        }
        // P-I5: memory rows are LD, LW, SD with base rs1, rs2, rs3 or a cell the sequence wrote.
        let mem = match *r {
            CRow::Load { base, bytes, .. } => Some((base, bytes == 8 || bytes == 4)),
            CRow::Store { base, .. } => Some((base, true)),
            _ => None,
        };
        if let Some((base, ok_width)) = mem {
            let ok_base = match base {
                Reg::Rs1 | Reg::Rs2 | Reg::Rs3 => true,
                Reg::X(c) => c >= 40 && written[c as usize],
            };
            if !ok_width || !ok_base {
                return Err(err(t, "P-I5", format!("row {i}: memory row {r:?}")));
            }
        }
        // P1 (br_eq·use_imm = 0): EQ / NE assertions compare registers; ANDN reads rv2 (J11.4 item 1).
        match *r {
            CRow::Assert { br: Br::Ne | Br::Eq, b: Src::Imm(_), .. } => return Err(err(t, "P1", format!("row {i}: {r:?}"))),
            CRow::Alu { op: AluOp::Andn, src: Src::Imm(_), .. } => return Err(err(t, "J11.4", format!("row {i}: ANDN on an immediate"))),
            _ => {}
        }
        // P-X: xr only on ROTR / ROTRW shift rows that write a register (mode SHIFT).
        if let CRow::Shift { kind, rd, xr: Some(_), .. } = *r {
            if !matches!(kind, ShiftKind::Rotr | ShiftKind::RotrwRev) || rd == Reg::X(0) {
                return Err(err(t, "P-X", format!("row {i}: xr on {kind:?} writing {rd:?}")));
            }
        }
        if let CRow::Shift { kind: ShiftKind::Srlw, amount, .. } = *r {
            if amount >= 32 {
                return Err(err(t, "T1", format!("row {i}: SRLIW by {amount}")));
            }
        }
    }
    // P-I6 holds by construction: CRow has no control row other than Assert (SINK branches).
    Ok(())
}
