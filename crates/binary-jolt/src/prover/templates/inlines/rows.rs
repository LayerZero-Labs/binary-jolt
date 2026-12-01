//! C rows and the inline templates (J11.1-J11.3): the row vocabulary [`CRow`] (the RV64IMAC protocol's row kinds and
//! C's modes with symbolic operands), the 27 templates built once from the pinned data ([`templates`]), dispatch by
//! key with S2 / N8 ([`lookup`]) and the premise check ([`check_premises`]). Nothing here depends on the kind-1
//! table types; `lower` maps these rows onto `TemplateRow`s. Jolt's tracer is the oracle for this module
//! (an external oracle compiles it with its siblings from the same files).

use super::{data, premises, strict, translate};
use std::sync::OnceLock;

/// The Jolt revision the templates come from.
pub const PIN: &str = "44a878f0748ccb176064312794d95440f525a180";

/// A register operand of a C row: a fixed cell (x0, or 40..127 per J3.1) or one of the site's operand registers
/// (the inline word's rs1 = w[19:15], rs2 = w[24:20], rs3 = w[11:7]; J11.2 S1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reg {
    X(u8),
    Rs1,
    Rs2,
    Rs3,
}

impl Reg {
    /// The register number at a site with operand fields (r1, r2, r3).
    pub fn at(self, ops: (u8, u8, u8)) -> u8 {
        match self {
            Reg::X(c) => c,
            Reg::Rs1 => ops.0,
            Reg::Rs2 => ops.1,
            Reg::Rs3 => ops.2,
        }
    }

    pub fn cell(self) -> Option<u8> {
        match self {
            Reg::X(c) => Some(c),
            _ => None,
        }
    }
}

/// The second ALU operand: a register or the row's 64-bit immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Src {
    Reg(Reg),
    Imm(u64),
}

/// ALU result modes of RV64IMAC plus ANDN (J11.4 item 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AluOp {
    Add,
    Sub,
    Xor,
    Or,
    And,
    Andn,
    Sltu,
    Addw,
    Subw,
}

/// Shift-Router kinds a C row uses (J11.4 item 2): the RV64IMAC protocol's SLL, SRL, SRA, SRLW and kind 1's ROTR, ROTRW/REV8W.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    Sll,
    Srl,
    Sra,
    /// SRLIW: sext32(low32 >> s), s < 32 (RV64IMAC kind 4 with mode SHIFTW).
    Srlw,
    /// Kind 6: 64-bit rotate right by s.
    Rotr,
    /// Kind 7: s < 32 the zero-extended 32-bit rotation of the low word; s >= 32 REV8W.
    RotrwRev,
}

/// RV64M operations the templates use (M-extension M rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MOp {
    Mul,
    Mulhu,
    Mulw,
}

/// Branch condition of an assertion row (J12.2); its static target is SINK, so a taken branch is unsatisfiable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Br {
    Ne,
    Eq,
    Ltu,
    Geu,
}

/// One C row (J11.3 table T1, J12): an RV64IMAC row kind or one of C's modes, with symbolic operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CRow {
    /// An ALU row (register or 64-bit immediate second operand).
    Alu { op: AluOp, rd: Reg, rs1: Reg, src: Src },
    /// Mode IMM: rd = the 64-bit immediate.
    Imm { rd: Reg, value: u64 },
    /// A shift-Router row with the amount in the immediate (s = amount & 63); `xr` = Some(rs2) xors x[rs2] into
    /// the source (J11.4 item 3, kinds ROTR and ROTRW only).
    Shift { kind: ShiftKind, rd: Reg, rs1: Reg, xr: Option<Reg>, amount: u8 },
    /// An M row.
    Mul { op: MOp, rd: Reg, rs1: Reg, rs2: Reg },
    /// LD (8 bytes) or LW (4 bytes, sign-extended) at x[base] + off; `ld` = 1 (J3.3).
    Load { bytes: u8, rd: Reg, base: Reg, off: u64 },
    /// SD of x[src] at x[base] + off; `store` = 1.
    Store { base: Reg, src: Reg, off: u64 },
    /// Mode ADVICE: rd unconstrained (J12.1).
    Advice { rd: Reg },
    /// An assertion: a branch to SINK (J12.2).
    Assert { br: Br, a: Reg, b: Src },
    /// The no-op row (E7 item 1: FENCE's row, J8.5): live and last, every other field 0 (J12.1 AdviceL* with rd = x0,
    /// J12.3 VirtualHostIO).
    Nop,
}

impl CRow {
    /// Registers read and written.
    pub fn regs(&self) -> (Vec<Reg>, Option<Reg>) {
        let src = |s: Src| match s {
            Src::Reg(r) => vec![r],
            Src::Imm(_) => vec![],
        };
        match *self {
            CRow::Alu { rd, rs1, src: s, .. } => ([vec![rs1], src(s)].concat(), Some(rd)),
            CRow::Imm { rd, .. } => (vec![], Some(rd)),
            CRow::Shift { rd, rs1, xr, .. } => ([vec![rs1], xr.into_iter().collect()].concat(), Some(rd)),
            CRow::Mul { rd, rs1, rs2, .. } => (vec![rs1, rs2], Some(rd)),
            CRow::Load { rd, base, .. } => (vec![base], Some(rd)),
            CRow::Store { base, src, .. } => (vec![base, src], None),
            CRow::Advice { rd } => (vec![], Some(rd)),
            CRow::Assert { a, b, .. } => ([vec![a], src(b)].concat(), None),
            CRow::Nop => (vec![], None),
        }
    }

    /// The row with every register operand mapped through `f`.
    pub fn map_regs(&self, f: impl Fn(Reg) -> Reg) -> CRow {
        let fs = |s: Src| match s {
            Src::Reg(r) => Src::Reg(f(r)),
            s => s,
        };
        match *self {
            CRow::Alu { op, rd, rs1, src } => CRow::Alu { op, rd: f(rd), rs1: f(rs1), src: fs(src) },
            CRow::Imm { rd, value } => CRow::Imm { rd: f(rd), value },
            CRow::Shift { kind, rd, rs1, xr, amount } => CRow::Shift { kind, rd: f(rd), rs1: f(rs1), xr: xr.map(&f), amount },
            CRow::Mul { op, rd, rs1, rs2 } => CRow::Mul { op, rd: f(rd), rs1: f(rs1), rs2: f(rs2) },
            CRow::Load { bytes, rd, base, off } => CRow::Load { bytes, rd: f(rd), base: f(base), off },
            CRow::Store { base, src, off } => CRow::Store { base: f(base), src: f(src), off },
            CRow::Advice { rd } => CRow::Advice { rd: f(rd) },
            CRow::Assert { br, a, b } => CRow::Assert { br, a: f(a), b: fs(b) },
            CRow::Nop => CRow::Nop,
        }
    }

    pub fn is_memory(&self) -> bool {
        matches!(self, CRow::Load { .. } | CRow::Store { .. })
    }
}

/// How a kind's sequence relates to the tracer (J11.1 T0 "class", J11.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// No advice: the rows are a function, equal to the tracer (hash kinds).
    Hash,
    /// No advice (BIGINT256_MUL, NTT).
    Integer,
    /// secp256k1 / P-256 MUL, SQUARE, DIV with the strict blocks of J12.4.
    Strict,
    /// SECP256K1_GLVR_ADV with the exact pinning check (J11.6).
    Pinned,
    /// The four advice-only kinds the guest SDK checks (owner-accepted deviation, J11.6 D1-D5), with R5's guards.
    SdkChecked,
}

/// Where a row of a template comes from (for lockstep tests): the first Jolt row of its group, or added by R4/R5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Jolt { first: usize, count: usize },
    Added,
}

/// One inline kind's template (J11.2-J11.3), at canonical operands.
#[derive(Clone, Debug)]
pub struct InlineTemplate {
    /// Jolt's registration name.
    pub name: String,
    /// (opcode, funct3, funct7).
    pub key: (u32, u32, u32),
    pub class: Class,
    /// Rows of Jolt's template (resets included) and its reset suffix (R1).
    pub jolt_rows: usize,
    pub resets: usize,
    /// Reads of never-written inline cells replaced by x0 (R2).
    pub zero_reads: usize,
    /// Whether Jolt's template reads x12, i.e. rs3 (S2, J5.6 N8).
    pub reads_rs3: bool,
    /// SHA-256 of Jolt's template rows (the pinned data's digest).
    pub jolt_sha256: String,
    /// The C rows (M_k of J11.3).
    pub rows: Vec<CRow>,
    pub origin: Vec<Origin>,
}

impl InlineTemplate {
    /// The site's rows: the template with Rs1, Rs2, Rs3 replaced by the site's register numbers (J11.2 S1). The
    /// caller applies S2 ([`Lookup`]) first.
    pub fn instantiate(&self, ops: (u8, u8, u8)) -> Vec<CRow> {
        self.rows.iter().map(|r| r.map_regs(|g| Reg::X(g.at(ops)))).collect()
    }

    /// Where the honest prover takes each ADVICE row's value (J11.5, for J4x's advice source): (row index, source),
    /// in row order. Jolt's `VirtualAdvice` rows take the tracer's words in order (J2's `inlines::effect`); the GLV
    /// check's rows take [`super::glv::advice`] of the scalar k at x[rs1], read before the call.
    pub fn advice_rows(&self) -> Vec<(usize, AdviceFrom)> {
        let (mut jolt, mut glv) = (0, 0);
        let mut out = Vec::new();
        for (i, (r, o)) in self.rows.iter().zip(&self.origin).enumerate() {
            if let CRow::Advice { .. } = r {
                let from = match o {
                    Origin::Jolt { .. } => AdviceFrom::Jolt(post_inc(&mut jolt)),
                    Origin::Added => AdviceFrom::Glv(post_inc(&mut glv)),
                };
                out.push((i, from));
            }
        }
        out
    }
}

fn post_inc(k: &mut usize) -> usize {
    *k += 1;
    *k - 1
}

/// The source of an ADVICE row's honest value ([`InlineTemplate::advice_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdviceFrom {
    /// The i-th advice word of the tracer's call.
    Jolt(usize),
    /// The i-th word of the GLV check's advice (SECP256K1_GLVR_ADV only).
    Glv(usize),
}

/// Why a template could not be built or fails a premise (fail closed; the table builder refuses).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TemplateError {
    /// The pinned data does not match its digest, or is malformed.
    Data(String),
    /// A premise of J11.3 / J11.4 / J12.4 (P-I1..P-I7, P-X) fails.
    Premise { kind: String, premise: &'static str, detail: String },
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemplateError::Data(d) => write!(f, "inline template data: {d}"),
            TemplateError::Premise { kind, premise, detail } => write!(f, "{kind}: premise {premise}: {detail}"),
        }
    }
}

/// The class of a kind by its registration name (J11.1 T0).
pub fn class_of(name: &str) -> Option<Class> {
    Some(match name {
        "SECP256K1_GLVR_ADV" => Class::Pinned,
        "GRUMPKIN_DIVQ_ADV" | "GRUMPKIN_DIVR_ADV" | "GRUMPKIN_GLVR_ADV" | "P256_FAKE_GLV_ADV" => Class::SdkChecked,
        n if strict::modulus(n).is_some() => Class::Strict,
        "BIGINT256_MUL_INLINE" | "NTT64_I32_FORWARD" | "NTT64_I32_POINTWISE_DOT6" => Class::Integer,
        "SHA256_INLINE" | "SHA256_INIT_INLINE" | "KECCAK256_INLINE" | "KECCAK256_ABSORB_PERMUTE_INLINE" | "BLAKE2_INLINE"
        | "BLAKE3_INLINE" | "BLAKE3_KEYED64_INLINE" => Class::Hash,
        // A kind outside the 27 (a pin move, task R) has no class until the spec gives it one (fail closed).
        _ => return None,
    })
}

/// Every kind of S_J (J11.1), built and premise-checked once from the pinned data.
pub fn templates() -> Result<&'static [InlineTemplate], TemplateError> {
    static T: OnceLock<Result<Vec<InlineTemplate>, TemplateError>> = OnceLock::new();
    T.get_or_init(build_all).as_ref().map(|v| v.as_slice()).map_err(Clone::clone)
}

fn build_all() -> Result<Vec<InlineTemplate>, TemplateError> {
    let jolt = data::load()?;
    let mut out = Vec::with_capacity(jolt.len());
    for jt in jolt {
        let t = translate::build(&jt)?;
        premises::check(&t)?;
        out.push(t);
    }
    Ok(out)
}

/// What the inline word at an instruction start compiles to (J11.1 dispatch; N9, the interior PCs, is the table
/// builder's: it calls this only at `decode_elf` sweep starts).
#[derive(Clone, Debug)]
pub enum Lookup<'a> {
    /// A live site: the kind's template and the operand registers (rs1, rs2, rs3).
    Site { template: &'a InlineTemplate, ops: (u8, u8, u8) },
    /// A non-live row (J11.1): no registered inline for the key (also every 0x2B key), or J5.6 N8.
    NonLive(NonLive),
    /// Not an inline word (major opcode neither 0x0B nor 0x2B).
    NotInline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonLive {
    /// A key outside S_J: unregistered, custom-1 (0x2B) or the feature-gated field inlines (J11.1).
    Unregistered,
    /// J5.6 N8: rs3 = x0 at a kind whose template reads rs3 (S2).
    Rs3X0,
}

/// The inline word `w` (a 32-bit instruction) at an instruction start.
pub fn lookup(w: u32) -> Result<Lookup<'static>, TemplateError> {
    let opcode = w & 0x7f;
    if opcode != 0x0B && opcode != 0x2B {
        return Ok(Lookup::NotInline);
    }
    let key = (opcode, (w >> 12) & 7, w >> 25);
    let ops = (((w >> 15) & 31) as u8, ((w >> 20) & 31) as u8, ((w >> 7) & 31) as u8);
    let Some(t) = templates()?.iter().find(|t| t.key == key) else {
        return Ok(Lookup::NonLive(NonLive::Unregistered));
    };
    if ops.2 == 0 && t.reads_rs3 {
        return Ok(Lookup::NonLive(NonLive::Rs3X0));
    }
    Ok(Lookup::Site { template: t, ops })
}

/// The fail-closed premises on a built template (P-I3 = P5J, P-I5, P-X; P-I6 holds by construction): the table
/// builder may re-check instances with it, and the tests mutate templates against it.
pub fn check_premises(t: &InlineTemplate) -> Result<(), TemplateError> {
    premises::check(t)
}

