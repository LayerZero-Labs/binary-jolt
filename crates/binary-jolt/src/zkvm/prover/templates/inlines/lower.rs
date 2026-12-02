//! C rows as the Jolt table's template rows (plan §2.15 item 1), and the inline provider (J11.1).
//!
//! Each [`CRow`] gets the RV64IMAC protocol's encoding of its row kind (`rom::i_row`, `rom::m_row`: flags, one-hot mode, Router
//! selectors, `mop`) with Jolt's additions (J9.1, J3.3, J11.4): `ld` on loads, `xr` on xor-rotate shift rows, modes
//! ANDN and ADVICE, shift kinds 6 (ROTR) and 7 (ROTRW/REV8W), and assertion rows as SINK branches (J12.2). Every row
//! has `live` = `last` = 1; `odd`, `halt_ok`, `pc4` and `target` are the table builder's (J9.2), which also adds
//! c_ram to memory rows' immediates and checks P_mem. As in the RV64IMAC protocol, a row that writes x0 has mode 0 and wd = x0 (and
//! an M row writing x0 has mop = 0).

use std::sync::OnceLock;

use super::{lookup, templates, AluOp, Br, CRow, Lookup, MOp, NonLive, Reg, ShiftKind, Src};
use crate::zkvm::rom::MOp as RvMOp;
use crate::zkvm::prover::table::wvec::{kflag, kmode, kshift, RowJ};
use crate::zkvm::prover::templates::{self as tpl, Exit, Imm, Provided, Site, Template, TemplateProvider, TemplateRow};

fn reg(r: Reg) -> tpl::Reg {
    match r {
        Reg::X(c) => tpl::Reg::Cell(c),
        Reg::Rs1 => tpl::Reg::Rs1,
        Reg::Rs2 => tpl::Reg::Rs2,
        Reg::Rs3 => tpl::Reg::Rs3,
    }
}

/// The alignment masks m1, m2, m3 of a `bytes`-wide access (the RV64IMAC protocol's `align_masks`).
fn align(bytes: u8) -> u32 {
    (if bytes >= 2 { kflag::M1 } else { 0 }) | (if bytes >= 4 { kflag::M2 } else { 0 }) | (if bytes >= 8 { kflag::M3 } else { 0 })
}

/// One C row as a template row. Refused (C's vocabulary, fail closed): an EQ or NE assertion on an immediate (P1:
/// br_eq·use_imm = 0), ANDN on an immediate (J11.4 item 1: b = rv2), `xr` outside kinds 6 and 7 or on a row writing
/// x0 (P-X: xr only with mode SHIFT), SRLIW by 32 or more, a load other than LD or LW.
pub fn lower_row(r: &CRow) -> Result<TemplateRow, String> {
    let mut row = RowJ { flags: kflag::LIVE | kflag::LAST, ..RowJ::default() };
    let (mut ra1, mut ra2, mut wd, mut imm, mut sink) = (Reg::X(0), Reg::X(0), Reg::X(0), 0u64, false);
    // The result mode, set only when the row writes a register other than x0.
    let mut set_mode = |rd: Reg, mode: u32, row: &mut RowJ| {
        if rd != Reg::X(0) {
            row.mode = 1 << mode;
            wd = rd;
        }
    };
    match *r {
        CRow::Alu { op, rd, rs1, src } => {
            let (mode, sub) = match op {
                AluOp::Add => (kmode::ADD, false),
                AluOp::Sub => (kmode::ADD, true),
                AluOp::Xor => (kmode::XOR, false),
                AluOp::Or => (kmode::OR, false),
                AluOp::And => (kmode::AND, false),
                AluOp::Andn => (kmode::ANDN, false),
                AluOp::Sltu => (kmode::LT, true),
                AluOp::Addw => (kmode::ADDW, false),
                AluOp::Subw => (kmode::ADDW, true),
            };
            ra1 = rs1;
            match src {
                Src::Reg(b) => ra2 = b,
                Src::Imm(_) if op == AluOp::Andn => return Err("ANDN on an immediate (J11.4 item 1)".into()),
                Src::Imm(k) => {
                    row.flags |= kflag::USE_IMM;
                    imm = k;
                }
            }
            if sub {
                row.flags |= kflag::SUB;
            }
            set_mode(rd, mode, &mut row);
        }
        CRow::Imm { rd, value } => {
            imm = value;
            set_mode(rd, kmode::IMM, &mut row);
        }
        CRow::Shift { kind, rd, rs1, xr, amount } => {
            let (q, mode) = match kind {
                ShiftKind::Sll => (0, kmode::SHIFT),
                ShiftKind::Srl => (1, kmode::SHIFT),
                ShiftKind::Sra => (2, kmode::SHIFT),
                ShiftKind::Srlw if amount < 32 => (4, kmode::SHIFTW),
                ShiftKind::Srlw => return Err(format!("SRLIW by {amount}")),
                ShiftKind::Rotr => (kshift::ROTR, kmode::SHIFT),
                ShiftKind::RotrwRev => (kshift::ROTRW, kmode::SHIFT),
            };
            if amount >= 64 {
                return Err(format!("shift amount {amount}"));
            }
            row.flags |= kflag::USE_IMM;
            row.q_kind = 1 << q;
            ra1 = rs1;
            imm = amount as u64;
            if let Some(x) = xr {
                if !matches!(kind, ShiftKind::Rotr | ShiftKind::RotrwRev) {
                    return Err(format!("xr on {kind:?} (P-X)"));
                }
                if rd == Reg::X(0) {
                    return Err("xr on a row writing x0 (P-X: xr needs mode SHIFT)".into());
                }
                row.flags |= kflag::XR;
                ra2 = x;
            }
            set_mode(rd, mode, &mut row);
        }
        CRow::Mul { op, rd, rs1, rs2 } => {
            // The M extension's M row: ra1 = rs2, ra2 = rs1, use_imm = 1, imm = 2^64 - 1, mode 0, mop one-hot unless rd = x0.
            let op = match op {
                MOp::Mul => RvMOp::Mul,
                MOp::Mulhu => RvMOp::Mulhu,
                MOp::Mulw => RvMOp::Mulw,
            };
            row.flags |= kflag::USE_IMM;
            imm = u64::MAX;
            (ra1, ra2, wd) = (rs2, rs1, rd);
            if rd != Reg::X(0) {
                row.mop = 1 << op.mop_bit();
            }
        }
        CRow::Load { bytes, rd, base, off } => {
            let k = match bytes {
                4 => 2,
                8 => 3,
                _ => return Err(format!("a {bytes}-byte load")),
            };
            row.flags |= kflag::USE_IMM | kflag::MEM | kflag::LD | align(bytes);
            row.q_ld = 1 << k;
            ra1 = base;
            imm = off;
            set_mode(rd, kmode::LOAD, &mut row);
        }
        CRow::Store { base, src, off } => {
            row.flags |= kflag::USE_IMM | kflag::MEM | kflag::STORE | align(8);
            row.q_st = 1 << 3;
            (ra1, ra2) = (base, src);
            imm = off;
        }
        CRow::Advice { rd } => set_mode(rd, kmode::ADVICE, &mut row),
        // FENCE's row (E7 item 1, J8.5): live = last = 1, use_imm 0, imm 0, no register.
        CRow::Nop => {}
        CRow::Assert { br, a, b } => {
            row.flags |= match br {
                Br::Ne => kflag::BR_EQ | kflag::BR_INV,
                Br::Eq => kflag::BR_EQ,
                Br::Ltu => kflag::BR_LT | kflag::SUB,
                Br::Geu => kflag::BR_LT | kflag::BR_INV | kflag::SUB,
            };
            ra1 = a;
            match b {
                Src::Reg(x) => ra2 = x,
                Src::Imm(_) if matches!(br, Br::Ne | Br::Eq) => return Err("an EQ/NE assertion on an immediate (P1)".into()),
                Src::Imm(k) => {
                    row.flags |= kflag::USE_IMM;
                    imm = k;
                }
            }
            sink = true;
        }
    }
    Ok(TemplateRow { row, ra1: reg(ra1), ra2: reg(ra2), wd: reg(wd), imm: Imm::Const(imm), sink })
}

/// A row list as a template with sequential exit (J9.2 exit (a): C's templates end with a non-control row or a SINK
/// branch).
pub fn lower(rows: &[CRow]) -> Result<Template, String> {
    let rows = rows.iter().enumerate().map(|(i, r)| lower_row(r).map_err(|e| format!("row {i}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    if rows.is_empty() {
        return Err("an empty template".into());
    }
    Ok(Template { rows, exit: Exit::Sequential })
}

/// The 27 kinds' templates as `Template`s, in [`templates`] order (built once).
fn lowered() -> Result<&'static [Template], &'static str> {
    static L: OnceLock<Result<Vec<Template>, String>> = OnceLock::new();
    L.get_or_init(|| {
        let ts = templates().map_err(|e| e.to_string())?;
        ts.iter().map(|t| lower(&t.rows).map_err(|e| format!("{}: {e}", t.name))).collect()
    })
    .as_ref()
    .map(|v| v.as_slice())
    .map_err(|_| "J4d: the pinned inline templates fail their checks")
}

/// The inline provider (J11.1): a live site's template (symbolic rs1, rs2, rs3; the builder instantiates it), or a
/// non-live row for an unregistered key, a 0x2B key, or an rs3 = x0 site of a kind that reads rs3 (J5.6 N8). Phantom
/// inline words (N9) never reach it: the builder asks only at instruction starts.
pub struct Inlines;

impl TemplateProvider for Inlines {
    fn name(&self) -> &'static str {
        "J4d inlines"
    }

    fn provide(&self, site: &Site) -> Provided {
        if site.len != 4 {
            return Provided::NotMine;
        }
        let found = match lookup(site.word) {
            Ok(Lookup::NotInline) => return Provided::NotMine,
            Ok(Lookup::NonLive(NonLive::Unregistered)) => return Provided::NonLive("J11.1: no inline registered for the key"),
            Ok(Lookup::NonLive(NonLive::Rs3X0)) => return Provided::NonLive("J5.6 N8: rs3 = x0 at an inline kind that reads rs3"),
            Ok(Lookup::Site { template, .. }) => template,
            Err(_) => return Provided::NonLive("J4d: the pinned inline templates fail their checks"),
        };
        let index = templates().ok().and_then(|ts| ts.iter().position(|t| t.key == found.key));
        match (lowered(), index) {
            (Ok(all), Some(i)) => Provided::Template(all[i].clone()),
            (Err(e), _) => Provided::NonLive(e),
            (Ok(_), None) => Provided::NonLive("J4d: the pinned inline templates fail their checks"),
        }
    }
}
