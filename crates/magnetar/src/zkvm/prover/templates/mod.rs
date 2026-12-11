//! Templates are row lists over RV64IMAC row kinds and C's modes with
//! symbolic operands (specs/nullstar/jolt.md J3.2 item 2, J9.2 "Templates"); the table builder instantiates
//! them per site, places their sequence rows in the pool and checks the premises. Providers: A's traps, CSRs and
//! RV64A ([`traps`], [`atomic`], [`system`]: J4g) and C's inlines and 0x5B rows ([`inlines`], [`virt`]: J4d).

pub mod atomic;
pub mod inlines;

pub mod system;
pub mod traps;
pub mod virt;

use super::table::wvec::RowJ;

/// A register operand of a template row: a fixed cell (J3.1) or one of the site's operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reg {
    /// Cell 0..127 (x0, a CSR or reservation cell, a temporary, an inline cell).
    Cell(u8),
    Rd,
    Rs1,
    Rs2,
    /// An inline's third operand, w[11:7] (J11.2 S1).
    Rs3,
}

/// The 64-bit immediate of a template row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Imm {
    Const(u64),
    /// The instruction's own decoded immediate.
    Operand,
    /// pc_A, the instruction's architectural PC (J3.2 item 3; mode IMM).
    PcA,
    /// pc_A + len.
    PcANext,
}

/// One template row: its fixed W fields and selectors (`row`; its register fields, `imm`, `pc4` and `target` are
/// ignored), its symbolic registers and immediate, and whether it is a SINK branch (an assertion row: J12.2).
/// Memory rows carry the unbiased immediate; the builder adds c_ram and checks P_mem (J3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TemplateRow {
    pub row: RowJ,
    pub ra1: Reg,
    pub ra2: Reg,
    pub wd: Reg,
    pub imm: Imm,
    pub sink: bool,
}

/// How a template's last row exits (J9.2): sequentially to pc_A + len, or by a JALR on a cell it names (ECALL →
/// mtvec, MRET → mepc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Exit {
    Sequential,
    RegisterJump,
}

/// A template; `rows[0]` is the entry (the guest row at the site).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Template {
    pub rows: Vec<TemplateRow>,
    pub exit: Exit,
}

/// An instruction site the table builder asks providers about: a decoded parcel at pc_A.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Site {
    pub pc_a: u64,
    /// 2 or 4 bytes (inline and 0x5B words are 4).
    pub len: u8,
    /// The 32-bit instruction (a compressed parcel expanded).
    pub word: u32,
}

impl Site {
    pub fn rd(&self) -> u8 {
        ((self.word >> 7) & 31) as u8
    }
    pub fn rs1(&self) -> u8 {
        ((self.word >> 15) & 31) as u8
    }
    pub fn rs2(&self) -> u8 {
        ((self.word >> 20) & 31) as u8
    }
}

/// A provider's answer for a site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provided {
    /// Not an instruction of this provider.
    NotMine,
    /// The provider's instruction, but executing it is unsatisfiable here (a non-live row): an unregistered inline
    /// key, an rs3 = x0 site of an rs3-reading kind (N8), an unsupported CSR, ... The string names the reason.
    NonLive(&'static str),
    /// The instruction's template (one row: a single-row instruction).
    Template(Template),
}

/// A source of templates. The table builder asks every provider about every live-decodable site; at most one may
/// answer other than [`Provided::NotMine`].
pub trait TemplateProvider: Sync {
    /// Checked table required by the instruction templates this provider returns.
    fn module(&self) -> Option<super::modules::Table> { None }
    /// The provider's name in refusals (e.g. "J4g traps").
    fn name(&self) -> &'static str;
    fn provide(&self, site: &Site) -> Provided;
}


/// Instruction templates used to build the code table for guest proofs.
pub const STANDARD_PROVIDERS: &[&dyn TemplateProvider] =
    &[&inlines::Inlines, &virt::Virtual, &system::System, &traps::Traps, &atomic::Atomics];

// A branch to SINK rejects a CPU-provided pointer outside the checked table.
#[cfg(feature = "pcs-flock")]
pub(super) fn pointer_rows(log: u8, stride: u8, address: u64) -> Vec<inlines::CRow> {
    use inlines::*;
    let ptr = inlines::Reg::X(79);
    vec![
        CRow::Advice {rd:ptr},
        CRow::Assert {br:Br::Geu,a:ptr,b:Src::Imm(1u64<<log)},
        CRow::Shift {kind:ShiftKind::Sll,rd:ptr,rs1:ptr,xr:None,amount:stride},
        CRow::Alu {op:AluOp::Add,rd:ptr,rs1:ptr,src:Src::Imm(address)},
    ]
}
