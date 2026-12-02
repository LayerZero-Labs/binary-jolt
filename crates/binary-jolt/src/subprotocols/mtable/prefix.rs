//! The general-row prefix of the single M table in the frontend of `specs/binary-jolt/jolt/` (J2.3, J10.2): R and the
//! carry chains C1..C4 are committed for the first 2^ℓ_g rows only and read as zero beyond them; Q and T keep all 2^ℓ
//! rows.
//!
//! **General and simple operations.** MUL, MULHU and MULW are simple: with s_a = s_b = s_x = 0 and p = pp = 0 their
//! honest row has R = 0 and every chain 0, and z_R = 0 (C1 bit 63; M6 leaves it a one-sided hint there), so it is a
//! valid row anywhere in the table. MULH, MULHSU and the eight divisions are general: a valid row can need R or a
//! chain, so it belongs in the prefix.
//!
//! **Order and ℓ_g.** The honest single table is [general rows | simple rows | padding], each part in cycle order
//! ([`order`]), with ℓ_g = max([`L_G_MIN`], ⌈log2 #general⌉) ([`choose_l_g`]). Pairs (design C) take only MUL and MULHU,
//! so every general M cycle is a single. A row from 2^ℓ_g on with R or a chain nonzero is an assembly error
//! ([`check_prefix`]), in release builds too.

use super::pairs::MRecord;
use super::{MRow, L_G_MIN, NO_TABLE};
use crate::zkvm::rom::MOp;
use rayon::prelude::*;

/// Whether `op` is general: MULH, MULHSU and the divisions (a valid row can need R or a carry chain).
pub fn is_general(op: MOp) -> bool {
    !matches!(op, MOp::Mul | MOp::Mulhu | MOp::Mulw)
}

/// Whether a cycle's `mop` is a general M operation (0, a non-M cycle, is not).
pub fn is_general_mop(mop: u16) -> bool {
    MOp::from_mop(mop).is_some_and(is_general)
}

/// ℓ_g for a single table of ℓ rows holding `general` general rows: max([`L_G_MIN`], ⌈log2 general⌉), and
/// [`NO_TABLE`] without an M table. At most ℓ, since the general rows are singles (at most 2^ℓ) and L_G_MIN <= L_MIN.
pub fn l_g_for(l: usize, general: usize) -> usize {
    if l == NO_TABLE {
        return NO_TABLE;
    }
    let need = general.next_power_of_two().trailing_zeros() as usize;
    L_G_MIN.max(need)
}

/// The honest ℓ_g of a run whose single table has ℓ rows, from its M cycles: [`l_g_for`] of the general ones.
pub fn choose_l_g(l: usize, recs: &[MRecord]) -> usize {
    let general = recs.par_iter().filter(|r| is_general_mop(r.mop)).count();
    l_g_for(l, general)
}

/// The order of a single table's `len` M rows (given in cycle order, `general(i)` for the i-th): `order[j]` is the
/// index of the cycle row j holds, the general cycles first, then the simple ones, each in cycle order. Returns the
/// order and the number of general rows. Both producers apply it to τ and to the cycle records alike.
pub fn order(len: usize, general: impl Fn(usize) -> bool + Sync) -> (Vec<u32>, usize) {
    let len32 = u32::try_from(len).expect("fewer than 2^32 M rows");
    let mut out: Vec<u32> = (0..len32).into_par_iter().filter(|&i| general(i as usize)).collect();
    let count = out.len();
    out.par_extend((0..len32).into_par_iter().filter(|&i| !general(i as usize)));
    (out, count)
}

/// `values` in the order [`order`] gives (`order.len()` of them; the rest of `values`, the padding, is kept after them).
pub fn permute<T: Copy + Send + Sync>(values: &[T], order: &[u32]) -> Vec<T> {
    let mut out: Vec<T> = order.par_iter().map(|&i| values[i as usize]).collect();
    out.extend_from_slice(&values[order.len()..]);
    out
}

/// The rows from 2^ℓ_g on hold R = C1 = … = C4 = 0 (z_R and ov included): the zero extension of the committed prefix
/// is the table. An error names the first row that does not (an M row placed beyond the prefix that needs R or a chain).
pub fn check_prefix(rows: &[MRow], l_g: usize) -> Result<(), String> {
    let start = (1usize << l_g).min(rows.len());
    match rows[start..].par_iter().position_first(|r| (r.r | r.c1 | r.c2 | r.c3 | r.c4) != 0) {
        None => Ok(()),
        Some(j) => Err(format!(
            "M row {} (cycle {}) needs R or a carry chain beyond the general-row prefix of 2^{l_g} rows",
            start + j,
            rows[start + j].t
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;
    use crate::subprotocols::mtable::{carries, complete_row, honest_row, violations, MTable};
    use crate::zkvm::circuit::Circuit;

    /// The operand grid: the edge values of the Python oracle (`tools/protocol/m/mtable.py::edge_values`) in pairs, and
    /// random pairs.
    fn grid(seed: u64) -> Vec<(u64, u64)> {
        let edges = [
            0,
            1,
            2,
            3,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            0x1_0000_0000,
            (1 << 63) - 1,
            1 << 63,
            u64::MAX - 1,
            u64::MAX,
            0xFFFF_FFFF_8000_0000,
            0x8000_0000_8000_0000,
            0x1234_5678_9ABC_DEF0,
            7,
        ];
        let mut out: Vec<(u64, u64)> = edges.iter().flat_map(|&x| edges.iter().map(move |&y| (x, y))).collect();
        let mut rng = TestRng(seed);
        out.extend((0..100).map(|_| (rng.next_u64(), rng.next_u64())));
        out
    }

    /// The honest row of `op` on (x, y) at row t (cc from y, w = op(x, y)).
    fn row(op: MOp, x: u64, y: u64, t: u32) -> MRow {
        honest_row(op, x, y, op.eval(x, y), carries(y, u64::MAX, false), t)
    }

    /// Every R2_M / R128_M row and IntMul on `rows` (padded with inert rows to whole 64-row words).
    fn check_rows(rows: Vec<MRow>) -> Vec<(usize, String)> {
        let mut rows = rows;
        let pad = MRow { t: 1, ..MRow::default() };
        rows.resize(rows.len().next_multiple_of(64), pad);
        let mc = Circuit::m_table_for(20, crate::zkvm::rom::MOP_ALL);
        let table = MTable { tau: rows.iter().map(|r| r.t).collect(), rows };
        violations(&mc, &table.planes(&mc))
    }

    /// §6.1 of the split-table design: on every simple operation over the grid the honest row (z_R = 0) has R = C1 = … =
    /// C4 = 0 and satisfies every row; on every general operation some row of the grid needs R or a chain.
    #[test]
    fn simple_rows_need_no_prefix_and_general_rows_do() {
        let pairs = grid(0x5eed);
        for op in MOp::ALL {
            let rows: Vec<MRow> = pairs.iter().enumerate().map(|(j, &(x, y))| row(op, x, y, j as u32)).collect();
            let needs = rows.iter().filter(|r| (r.r | r.c1 | r.c2 | r.c3 | r.c4) != 0).count();
            if is_general(op) {
                assert!(needs > 0, "{op:?}: some row of the grid needs R or a chain");
            } else {
                assert_eq!(needs, 0, "{op:?}: a simple row with R or a chain");
                assert!(rows.iter().all(|r| r.c1 >> 63 == 0), "{op:?}: z_R = 0");
            }
            assert_eq!(check_rows(rows), Vec::<(usize, String)>::new(), "{op:?}: honest rows violate a row");
        }
    }

    /// §6.4(a): DIVU 4 / 3 has R = 1 and C3 = 3 in its only valid row, so it cannot sit beyond the prefix: the honest
    /// assembly refuses it there (`check_prefix`). The forged row that keeps it there with R and the chains zeroed and
    /// the definitions recomputed passes every M6 row and fails only the product relation (1 × 3 ≠ 4).
    #[test]
    fn a_division_beyond_the_prefix_is_refused_and_its_zeroed_row_fails_the_product() {
        let op = MOp::Divu;
        let honest = row(op, 4, 3, 64);
        assert_eq!((honest.q, honest.r, honest.c3), (1, 1, 3));
        let mut rows: Vec<MRow> = (0..64).map(|j| row(MOp::Mul, j as u64, 5, j as u32)).collect();
        rows.push(honest);
        assert!(check_prefix(&rows, 6).unwrap_err().contains("M row 64"));
        assert!(check_prefix(&rows, 7).is_ok(), "inside a prefix of 128 rows");
        let cc = carries(3, u64::MAX, false);
        let forged = complete_row(op, 4, 3, op.eval(4, 3), cc, honest.q, 0, false, false, 64);
        assert_eq!((forged.r, forged.c1, forged.c2, forged.c3, forged.c4), (0, 0, 0, 0, 0));
        rows[64] = forged;
        assert!(check_prefix(&rows, 6).is_ok());
        let bad = check_rows(rows);
        assert_eq!(bad, vec![(64, "intmul".to_string())], "only the product relation fails");
    }

    /// ℓ_g: max(L_G_MIN, ⌈log2 #general⌉) with an M table, NO_TABLE without; the 64/65 boundary.
    #[test]
    fn l_g_is_the_least_prefix_of_the_general_rows() {
        assert_eq!(l_g_for(NO_TABLE, 0), NO_TABLE);
        assert_eq!(l_g_for(8, 0), L_G_MIN);
        assert_eq!(l_g_for(8, 1), L_G_MIN);
        assert_eq!(l_g_for(8, 64), 6);
        assert_eq!(l_g_for(8, 65), 7);
        assert_eq!(l_g_for(17, 572), 10, "recover-ecdsa's MULH singles");
        let rec = |t: u32, op: MOp| MRecord { t, mop: 1 << op.mop_bit(), rv1: 0, rv2: 0 };
        let recs: Vec<MRecord> = (0..200).map(|t| rec(t, if t % 3 == 0 { MOp::Divu } else { MOp::Mulhu })).collect();
        assert_eq!(choose_l_g(9, &recs), 7, "67 general rows");
        assert_eq!(choose_l_g(NO_TABLE, &[]), NO_TABLE);
    }

    /// The order is [general | simple], each in cycle order, and the same permutation applies to any parallel array.
    #[test]
    fn order_puts_the_general_rows_first() {
        let ops = [MOp::Mul, MOp::Divu, MOp::Mulhu, MOp::Mulh, MOp::Mulw, MOp::Rem, MOp::Mul];
        let (ord, general) = order(ops.len(), |i| is_general(ops[i]));
        assert_eq!((ord, general), (vec![1, 3, 5, 0, 2, 4, 6], 3));
        let tau = [10u32, 11, 12, 13, 14, 15, 16, 99, 99];
        assert_eq!(permute(&tau, &[1, 3, 5, 0, 2, 4, 6]), vec![11, 13, 15, 10, 12, 14, 16, 99, 99]);
    }
}
