//! R5 (specs/binary-jolt/jolt/J11-inlines.md J11.3, J11.6): the four SDK-checked advice-only kinds start with
//! a load of every input doubleword their host advice function reads, so that a pointer the tracer's host function
//! cannot read (it panics) is unsatisfiable. The loaded value goes to cell 49, which no row reads (P-I7 keeps it free).

use super::{CRow, Reg};

/// The cell R5's loads write.
pub const CELL: u8 = 49;

/// (operand, doublewords from offset 0) the host function reads: grumpkin DIV a at rs1 and b at rs2; grumpkin GLV k
/// at rs1; P-256 fake GLV s at rs1 and the point (x at rs2, y at rs2 + 32) at rs2.
pub fn reads(name: &str) -> &'static [(Reg, u64)] {
    match name {
        "GRUMPKIN_DIVQ_ADV" | "GRUMPKIN_DIVR_ADV" => &[(Reg::Rs1, 4), (Reg::Rs2, 4)],
        "GRUMPKIN_GLVR_ADV" => &[(Reg::Rs1, 4)],
        "P256_FAKE_GLV_ADV" => &[(Reg::Rs1, 4), (Reg::Rs2, 8)],
        _ => &[],
    }
}

/// The guard rows of a kind (empty for the others).
pub fn rows(name: &str) -> Vec<CRow> {
    reads(name)
        .iter()
        .flat_map(|&(base, words)| (0..words).map(move |w| CRow::Load { bytes: 8, rd: Reg::X(CELL), base, off: 8 * w }))
        .collect()
}
