//! Jolt's 0x5B guest instructions and the assertion rows (specs/binary-jolt/jolt/J12-virtual.md).
//!
//! | Word (f3, f7) | Jolt | Rows |
//! |---|---|---|
//! | f3 0, f7 0/1/2/3 | AdviceLB/LH/LW/LD rd | `ADVICE rd`, then `SLLI rd, rd, 64 - 8b` and `SRAI rd, rd, 64 - 8b` for b < 8 (J12.1) |
//! | f3 0, f7 5 | VirtualRev8W rd, rs1 | shift kind 7 with s = 32 (J12.3) |
//! | f3 1 | VirtualAssertEQ rs1, rs2, imm (every imm, T15) | `BNE rs1, rs2 → SINK` (J12.2) |
//! | f3 2, rd = 0 | VirtualHostIO | a no-op row (J12.3) |
//! | any other | decode failure | none: the table builder's non-live row |
//!
//! An assertion row is an RV64IMAC branch row whose static target is SINK, so a taken branch is unsatisfiable (Lemma
//! J12.A); the constructors below give the register and immediate forms of J12.2 for A's and C's templates.

use super::inlines::{Br, CRow, Reg, ShiftKind, Src};
use super::{Provided, Site, TemplateProvider};

/// The major opcode of Jolt's custom/virtual guest instructions.
pub const OPCODE: u32 = 0x5B;

/// A 0x5B instruction as the tracer decodes it (`jolt:tracer/src/instruction/mod.rs:1339-1374`;
/// `jolt_eei::ext::decode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Virt {
    /// AdviceLB/LH/LW/LD: `bytes` of the advice tape, sign-extended into rd.
    AdviceLoad { rd: u8, bytes: u8 },
    Rev8W { rd: u8, rs1: u8 },
    /// Every imm (imm = 0 `check_advice`, imm ≠ 0 `spoil_proof`) is the same row (T15).
    AssertEq { rs1: u8, rs2: u8 },
    HostIo,
}

/// Decode a 32-bit word with major opcode 0x5B; `None` where the tracer's decoder refuses (a non-live row).
pub fn decode(w: u32) -> Option<Virt> {
    if w & 0x7f != OPCODE {
        return None;
    }
    let (f3, f7) = ((w >> 12) & 7, w >> 25);
    let (rd, rs1, rs2) = (((w >> 7) & 31) as u8, ((w >> 15) & 31) as u8, ((w >> 20) & 31) as u8);
    match (f3, f7) {
        (0, 0..=3) => Some(Virt::AdviceLoad { rd, bytes: 1 << f7 }),
        (0, 5) => Some(Virt::Rev8W { rd, rs1 }),
        (1, _) => Some(Virt::AssertEq { rs1, rs2 }),
        (2, _) if rd == 0 => Some(Virt::HostIo),
        _ => None,
    }
}

/// The no-op row: FENCE's row (E7 item 1, J8.5), as A's FENCE template.
pub fn nop() -> CRow {
    CRow::Nop
}

/// The rows of a 0x5B instruction over the site's operands (premise P-V: rows write only x0 or the instruction's rd):
/// rd (w[11:7]) as `Reg::Rs3`, rs1 and rs2 as `Reg::Rs1` and `Reg::Rs2`, so that the template names only x0 and the
/// site's operands (J4b1's P5J for C's templates: no cell in 1..39); a destination x0 stays `Reg::X(0)` (a row writing
/// x0 has mode 0, as the RV64IMAC protocol's). [`Virtual`] renames Rs3 to the template's Rd.
pub fn template_rows(v: Virt) -> Vec<CRow> {
    match v {
        Virt::AdviceLoad { rd: 0, .. } => vec![nop()],
        Virt::AdviceLoad { bytes, .. } => {
            let rd = Reg::Rs3;
            let mut out = vec![CRow::Advice { rd }];
            if bytes < 8 {
                let s = 64 - 8 * bytes;
                out.push(CRow::Shift { kind: ShiftKind::Sll, rd, rs1: rd, xr: None, amount: s });
                out.push(CRow::Shift { kind: ShiftKind::Sra, rd, rs1: rd, xr: None, amount: s });
            }
            out
        }
        Virt::Rev8W { rd, .. } => {
            let rd = if rd == 0 { Reg::X(0) } else { Reg::Rs3 };
            vec![CRow::Shift { kind: ShiftKind::RotrwRev, rd, rs1: Reg::Rs1, xr: None, amount: 32 }]
        }
        Virt::AssertEq { .. } => assert_eq(Reg::Rs1, Reg::Rs2),
        Virt::HostIo => vec![nop()],
    }
}

/// The rows of a 0x5B instruction at its own registers: [`template_rows`] with rd, rs1 and rs2 substituted.
pub fn rows(v: Virt) -> Vec<CRow> {
    let (rd, rs1, rs2) = match v {
        Virt::AdviceLoad { rd, .. } => (rd, 0, 0),
        Virt::Rev8W { rd, rs1 } => (rd, rs1, 0),
        Virt::AssertEq { rs1, rs2 } => (0, rs1, rs2),
        Virt::HostIo => (0, 0, 0),
    };
    let at = |g: Reg| match g {
        Reg::Rs1 => Reg::X(rs1),
        Reg::Rs2 => Reg::X(rs2),
        Reg::Rs3 => Reg::X(rd),
        x => x,
    };
    template_rows(v).iter().map(|r| r.map_regs(at)).collect()
}

/// EQ(a, b): unsatisfiable unless x[a] = x[b] (`BNE a, b → SINK`).
pub fn assert_eq(a: Reg, b: Reg) -> Vec<CRow> {
    vec![CRow::Assert { br: Br::Ne, a, b: Src::Reg(b) }]
}

/// LEU(a, b): unsatisfiable unless x[a] <= x[b] unsigned (`BLTU b, a → SINK`).
pub fn assert_leu(a: Reg, b: Reg) -> Vec<CRow> {
    vec![CRow::Assert { br: Br::Ltu, a: b, b: Src::Reg(a) }]
}

/// GEU(a, k): unsatisfiable unless x[a] >= k (`BLTU a, imm = k → SINK`; A's LR/SC: k = 2^31).
pub fn assert_geu_imm(a: Reg, k: u64) -> Vec<CRow> {
    vec![CRow::Assert { br: Br::Ltu, a, b: Src::Imm(k) }]
}

/// LEU(a, k): unsatisfiable unless x[a] <= k (`BGEU a, imm = k + 1 → SINK`; no row for k = 2^64 - 1).
pub fn assert_leu_imm(a: Reg, k: u64) -> Vec<CRow> {
    match k.checked_add(1) {
        Some(k1) => vec![CRow::Assert { br: Br::Geu, a, b: Src::Imm(k1) }],
        None => vec![],
    }
}

/// EQ(a, k) for an immediate: GEU(a, k) then LEU(a, k).
pub fn assert_eq_imm(a: Reg, k: u64) -> Vec<CRow> {
    [assert_geu_imm(a, k), assert_leu_imm(a, k)].concat()
}

/// NZ(a): unsatisfiable if x[a] = 0 (`BEQ a, x0 → SINK`).
pub fn assert_nz(a: Reg) -> Vec<CRow> {
    vec![CRow::Assert { br: Br::Eq, a, b: Src::Reg(Reg::X(0)) }]
}

/// J12's rows as a provider: the template of a decodable 0x5B word over the site's operands Rd, Rs1, Rs2 (the table
/// builder instantiates them), a non-live row for every other 0x5B word.
pub struct Virtual;

impl TemplateProvider for Virtual {
    fn name(&self) -> &'static str {
        "J4d 0x5B"
    }

    fn provide(&self, site: &Site) -> Provided {
        if site.word == jolt_riscv::JOLT_SUCCESS_WORD || site.len != 4 || site.word & 0x7f != OPCODE {
            return Provided::NotMine;
        }
        match decode(site.word).map(|v| super::inlines::lower(&template_rows(v))) {
            None => Provided::NonLive("J12: a 0x5B word the tracer does not decode"),
            Some(Ok(mut t)) => {
                // A 0x5B word's w[11:7] is its rd: the template names it as the site's Rd.
                let rd = |g: super::Reg| if g == super::Reg::Rs3 { super::Reg::Rd } else { g };
                for r in &mut t.rows {
                    (r.ra1, r.ra2, r.wd) = (rd(r.ra1), rd(r.ra2), rd(r.wd));
                }
                Provided::Template(t)
            }
            Some(Err(_)) => Provided::NonLive("J4d: a 0x5B template fails its checks"),
        }
    }
}
