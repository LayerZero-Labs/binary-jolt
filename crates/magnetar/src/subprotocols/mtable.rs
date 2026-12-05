//! The M-extension M table (specs/binary-jolt/rv64m.md M4-M6): honest rows, the row-to-cycle map τ,
//! the coverage column mcov and the z_M witness planes.
//!
//! Rows: one per cycle with g_m = 1 (a normal cycle of an M row with rd != x0), in cycle order,
//! then padding rows pointing at cycle T − 1 (k = 0 there, so every definition is 0). The committed
//! columns of an M row are Q, R (quotient and remainder, or the unused product half), the carry
//! chains C1..C4 (with z_R in C1[63] and ov in C2[63]) and the 32 bits of τ. The Router blocks x,
//! y, w, cc, k are the CPU values at τ(j); the DL blocks are evaluated from the definitions.
//!
//! The Jolt frontend (specs/binary-jolt/jolt/) commits R and C1..C4 only on a prefix of 2^ℓ_g rows and orders the
//! rows [general | simple | padding] ([`prefix`]).

pub mod pairs;
pub mod prefix;
pub mod product;
pub mod router;
pub mod row_merge;

use crate::zkvm::circuit::Circuit;
use crate::zkvm::rom::MOp;
use crate::zkvm::witness::{self, InputSource, Planes};
use rayon::prelude::*;

/// Smallest ℓ of this prototype: the bit-sliced kernels (Spartan's small-value rounds, the
/// definition layers, the trees) work on 64-row chunks and Spartan needs 2^8 rows. ℓ = 8 is a
/// parameter set of the spec (1 <= ℓ <= n); programs with fewer than 256 M cycles use it.
pub const L_MIN: usize = 8;

/// ℓ without an M table, hence no M block: an image without M operations (ROM specialization) or a run without M
/// cycles (`pairs::choose`; the frontend's admission, J2.3).
pub const NO_TABLE: usize = 0;

/// Smallest ℓ_g, the general-row prefix of the single M table (R and C1..C4 committed on its first 2^ℓ_g
/// rows): one 64-row word of the planes.
pub const L_G_MIN: usize = 6;

/// One M-table row: Router values (CPU cycle τ(j)) and the committed words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MRow {
    pub x: u64,
    pub y: u64,
    pub w: u64,
    pub cc: u64,
    pub k: u16,
    pub q: u64,
    pub r: u64,
    pub c1: u64,
    pub c2: u64,
    pub c3: u64,
    pub c4: u64,
    pub t: u32,
}

/// Carries c_1..c_64 of u + v + cin: bit f is the carry out of bit f.
#[inline]
pub fn carries(u: u64, v: u64, cin: bool) -> u64 {
    let (s1, o1) = u.overflowing_add(v);
    let (s, o2) = s1.overflowing_add(cin as u64);
    ((u ^ v ^ s) >> 1) | (((o1 | o2) as u64) << 63)
}

const LO32: u64 = 0xFFFF_FFFF;
const HI32: u64 = !LO32;

#[inline]
fn sext32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// The honest committed words of an M row (M4, completeness of Lemma M) for x = reg[rs1],
/// y = reg[rs2] and the written value w = op(x, y); cc = carry[1..64] of y + (2^64 − 1). z_R = [R = 0] on the
/// general operations and 0 on the simple ones (MUL, MULHU, MULW: R = 0 there and z_R is a one-sided hint, M6), so a
/// simple row has R = C1 = … = C4 = 0 ([`prefix`]).
pub fn honest_row(op: MOp, x: u64, y: u64, w: u64, cc: u64, t: u32) -> MRow {
    let (q, r, ov) = honest_qr(op, x, y);
    complete_row(op, x, y, w, cc, q, r, prefix::is_general(op) && r == 0, ov, t)
}

/// The honest (Q, R, ov) of an M row: the quotient and remainder of (x′, y′), or the unused
/// product half in Q (M4).
pub fn honest_qr(op: MOp, x: u64, y: u64) -> (u64, u64, bool) {
    use MOp::*;
    match op {
        Mul => (((x as u128 * y as u128) >> 64) as u64, 0, false),
        Mulh | Mulhsu | Mulhu => ((x as u128 * y as u128) as u64, 0, false),
        Mulw => ((x & LO32) * (y & LO32), 0, false),
        Divu | Remu | Divuw | Remuw => {
            let wf = matches!(op, Divuw | Remuw);
            let (xp, yp) = if wf { (x & LO32, y & LO32) } else { (x, y) };
            let (q, r) = xp.checked_div(yp).map_or((u64::MAX, xp), |q| (q, xp % yp));
            (q, r, false)
        }
        Div | Rem | Divw | Remw => {
            let wf = matches!(op, Divw | Remw);
            let (xp, yp) = if wf { (sext32(x), sext32(y)) } else { (x, y) };
            let (xs, ys) = (xp as i64, yp as i64);
            if ys == 0 {
                (u64::MAX, xp, false)
            } else if xs == i64::MIN && ys == -1 {
                (xp, 0, true)
            } else {
                ((xs / ys) as u64, (xs % ys) as u64, false)
            }
        }
    }
}

/// The M row with the given Router values, Q, R, z_R and ov, and the carry chains C1..C4 that
/// the definitions and rows R2_M then force (the carries of E + p, (E + p) + pp, lo + R and
/// A + yn + s_x). With honest Q, R, z_R = [R = 0] and ov this is the honest row; tests forge
/// the inputs.
#[allow(clippy::too_many_arguments)]
pub fn complete_row(op: MOp, x: u64, y: u64, w: u64, cc: u64, q: u64, r: u64, zr: bool, ov: bool, t: u32) -> MRow {
    use MOp::*;
    let (a, b, lo, e, s_a, s_b, s_x);
    match op {
        Mul | Mulh | Mulhsu | Mulhu => {
            (a, b) = (x, y);
            lo = if op == Mul { w } else { q };
            e = if op == Mul { q } else { w };
            s_a = matches!(op, Mulh | Mulhsu) && x >> 63 == 1;
            s_b = op == Mulh && y >> 63 == 1;
            s_x = false;
        }
        Mulw => {
            (a, b) = (x & LO32, y & LO32);
            lo = (w & LO32) | (q & HI32);
            (e, s_a, s_b, s_x) = (0, false, false, false);
        }
        Divu | Remu | Divuw | Remuw => {
            let wf = matches!(op, Divuw | Remuw);
            let (xp, yp) = if wf { (x & LO32, y & LO32) } else { (x, y) };
            (a, b) = (q, yp);
            lo = xp.wrapping_sub(r);
            (e, s_a, s_b, s_x) = (0, false, false, false);
        }
        Div | Rem | Divw | Remw => {
            let wf = matches!(op, Divw | Remw);
            let (xp, yp) = if wf { (sext32(x), sext32(y)) } else { (x, y) };
            (a, b) = (q, yp);
            lo = xp.wrapping_sub(r);
            s_a = q >> 63 == 1;
            s_b = yp >> 63 == 1;
            s_x = xp >> 63 == 1;
            e = if (lo >> 63 == 1) ^ ov { u64::MAX } else { 0 };
        }
    }
    let p = if s_a { b } else { 0 };
    let pp = if s_b { a } else { 0 };
    let c1 = carries(e, p, false);
    let s1 = e.wrapping_add(p);
    let c2 = carries(s1, pp, false);
    let _hi = s1.wrapping_add(pp);
    let _ = (a, b);
    let c3 = carries(lo, r, false);
    // yn (DL-M1) from its definition; carry_f = cc_{f-1}, carry_0 = 0.
    let carry = cc << 1;
    let carry32 = (cc >> 31) & 1 == 1;
    let d64 = matches!(op, Div | Divu | Rem | Remu);
    let dw = matches!(op, Divw | Divuw | Remw | Remuw);
    let s_y64 = matches!(op, Mulh | Div | Rem) && y >> 63 == 1;
    let s_yw = matches!(op, Divw | Remw) && (y >> 31) & 1 == 1;
    let mut yn = 0;
    if d64 {
        yn ^= y ^ carry;
    }
    if dw {
        yn ^= ((y ^ carry) & LO32) | if carry32 { HI32 } else { 0 };
    }
    if s_y64 {
        yn ^= carry;
    }
    if s_yw {
        yn ^= carry & LO32;
    }
    let big_a = r ^ if s_x { u64::MAX } else { 0 };
    let c4 = carries(big_a, yn, s_x);
    let bit63 = 1u64 << 63;
    MRow {
        x,
        y,
        w,
        cc,
        k: 1 << op.mop_bit(),
        q,
        r,
        c1: (c1 & !bit63) | ((zr as u64) << 63),
        c2: (c2 & !bit63) | ((ov as u64) << 63),
        c3,
        c4,
        t,
    }
}

/// The honest M table of a trace.
pub struct MTable {
    /// τ(j) for every row.
    pub tau: Vec<u32>,
    pub rows: Vec<MRow>,
}

/// Choose the smallest supported table with space for `count` rows; `None` if it exceeds n (the trace must be padded to
/// a larger n). For an image with M operations this is at least `L_MIN`, also for `count` = 0 (the admission `choose_n`
/// checks; the honest prover's empty-run rule is `pairs::choose`'s). ℓ = n (more than T/2 M cycles, rv64m.md M4) keeps
/// the trace at n: its G has at most the carriers of the same tables at n + 1 (J10.2: only the CPU part grows with n),
/// so it is never worse than padding, and it halves the CPU part.
pub fn choose_l(n: usize, ops: u16, count: usize) -> Option<usize> {
    if ops == 0 {
        return Some(NO_TABLE);
    }
    let l = L_MIN.max(count.next_power_of_two().trailing_zeros() as usize);
    (l <= n).then_some(l)
}

impl MTable {
    /// The z_M planes (inputs, then the DL-M2 and DL-M1 definitions), storing the columns up to the last one the
    /// circuit uses ([`witness::generate_stored`]: the unused rest of the 2^z_bits layout is not kept).
    pub fn planes(&self, mc: &Circuit) -> Planes {
        let _s = crate::runtime::measure::span("m.table.planes");
        let src = RowInputs::new(mc, &self.rows);
        witness::generate_stored(mc, self.rows.len(), &src)
    }
}

/// mcov as a bit set over `t_len` cycles. A non-decreasing τ (the honest table) is split into
/// the contiguous rows of each 64-cycle word, in parallel.
pub fn mcov_of(tau: &[u32], t_len: usize) -> Vec<u64> {
    let words = t_len.div_ceil(64);
    if tau.par_windows(2).all(|w| w[0] <= w[1]) && tau.last().is_none_or(|&t| (t as usize) < t_len) {
        return (0..words)
            .into_par_iter()
            .with_min_len(256)
            .map(|w| {
                let j0 = tau.partition_point(|&t| (t as usize) < 64 * w);
                let j1 = j0 + tau[j0..].partition_point(|&t| (t as usize) < 64 * w + 64);
                tau[j0..j1].iter().fold(0u64, |m, &t| m ^ (1 << (t % 64)))
            })
            .collect();
    }
    let mut m = vec![0u64; words];
    for &t in tau {
        m[t as usize / 64] ^= 1 << (t % 64);
    }
    m
}

#[derive(Clone, Copy)]
enum Field {
    X,
    Y,
    W,
    Cc,
    K,
    Q,
    R,
    C1,
    C2,
    C3,
    C4,
    T,
}

/// `InputSource` over M rows: the input segments of z_M (Router blocks and committed blocks).
pub struct RowInputs<'a> {
    rows: &'a [MRow],
    fields: Vec<Field>,
}

impl<'a> RowInputs<'a> {
    pub fn new(mc: &Circuit, rows: &'a [MRow]) -> Self {
        let fields = mc
            .inputs
            .iter()
            .map(|s| match s.name.as_str() {
                "m.x" => Field::X,
                "m.y" => Field::Y,
                "m.w" => Field::W,
                "m.cc" => Field::Cc,
                "m.k" => Field::K,
                "m.Q" => Field::Q,
                "m.R" => Field::R,
                "m.C1" => Field::C1,
                "m.C2" => Field::C2,
                "m.C3" => Field::C3,
                "m.C4" => Field::C4,
                "m.T" => Field::T,
                other => panic!("unknown M input segment {other}"),
            })
            .collect();
        RowInputs { rows, fields }
    }
}

impl InputSource for RowInputs<'_> {
    fn chunk(&self, chunk: usize, out: &mut [[u64; 64]]) {
        for (i, r) in self.rows[64 * chunk..64 * chunk + 64].iter().enumerate() {
            for (o, f) in out.iter_mut().zip(&self.fields) {
                o[i] = match f {
                    Field::X => r.x,
                    Field::Y => r.y,
                    Field::W => r.w,
                    Field::Cc => r.cc,
                    Field::K => r.k as u64,
                    Field::Q => r.q,
                    Field::R => r.r,
                    Field::C1 => r.c1,
                    Field::C2 => r.c2,
                    Field::C3 => r.c3,
                    Field::C4 => r.c4,
                    Field::T => r.t as u64,
                };
            }
        }
    }
}

/// (row, label) of every violated R2_M / R128_M row (test and debug oracle), with the bit-level
/// IntMul relation a·b = 2^64 hi + lo checked as row "intmul".
pub fn violations(mc: &Circuit, planes: &Planes) -> Vec<(usize, String)> {
    let rows = planes.words * 64;
    let bit = |y: usize, j: usize| (planes.word(y, j / 64) >> (j % 64)) & 1 == 1;
    let word = |name: &str, j: usize| -> u64 {
        let b = mc.blocks.iter().find(|b| b.name == name).unwrap();
        (0..64.min(b.size)).fold(0u64, |acc, f| acc | ((bit(b.base + f, j) as u64) << f))
    };
    let mut out = Vec::new();
    for j in 0..rows {
        let ev = |v: &[usize]| v.iter().fold(false, |a, &y| a ^ bit(y, j));
        for (i, [a, b, c]) in mc.f2.iter().enumerate() {
            if (ev(a) & ev(b)) != ev(c) {
                out.push((j, format!("f2[{i}]")));
            }
        }
        for (i, [a, b, _]) in mc.f128.iter().enumerate() {
            let g = a.iter().fold(false, |acc, &(y, _)| acc ^ bit(y, j));
            let v = b.iter().fold(0u128, |acc, &(y, k)| if bit(y, j) { acc ^ k } else { acc });
            if g && v != 0 {
                out.push((j, format!("f128[{i}]")));
            }
        }
        let (a, b, lo, hi) = (word("m.a", j), word("m.b", j), word("m.lo", j), word("m.hi", j));
        if a as u128 * b as u128 != ((hi as u128) << 64) | lo as u128 {
            out.push((j, "intmul".into()));
        }
    }
    out
}

#[cfg(test)]
mod planes_tests {
    use super::*;
    use crate::protocol::TestRng;
    use crate::zkvm::witness::{generate, DenseBuilder};

    /// 40 chunks of M rows: random rows up to row 1500, then copies of one padding row (chunks 24 .. 40 a constant
    /// tail), with row `flip` (if any) changed.
    fn rows(flip: Option<usize>) -> Vec<MRow> {
        let mut rng = TestRng(0x5703);
        let mut r = |_: usize| MRow {
            x: rng.next_u64(),
            y: rng.next_u64(),
            w: rng.next_u64(),
            cc: rng.next_u64(),
            k: rng.next_u64() as u16,
            q: rng.next_u64(),
            r: rng.next_u64(),
            c1: rng.next_u64(),
            c2: rng.next_u64(),
            c3: rng.next_u64(),
            c4: rng.next_u64(),
            t: rng.next_u64() as u32,
        };
        let mut rows: Vec<MRow> = (0..1500).map(&mut r).collect();
        let pad = MRow { x: 7, y: u64::MAX, t: 2559, ..MRow::default() };
        rows.resize(40 * 64, pad);
        if let Some(j) = flip {
            rows[j].x ^= 1;
        }
        rows
    }

    /// Stored M planes ([`MTable::planes`]) read as the dense planes of [`generate`]: every word, readers and plans
    /// of each block's columns in place (the stored chunk itself), and fewer columns stored than the layout has.
    #[test]
    fn stored_planes_read_as_the_dense_planes() {
        let mc = Circuit::m_table_for(12, crate::zkvm::rom::MOP_ALL);
        let rows = rows(None);
        let dense = generate(&mc, rows.len(), &RowInputs::new(&mc, &rows));
        let stored = MTable { tau: rows.iter().map(|r| r.t).collect(), rows: rows.clone() }.planes(&mc);
        assert!(dense.is_dense() && !stored.is_dense() && stored.stride() < stored.z_cols, "stride {}", stored.stride());
        assert_eq!(stored.to_dense().dense_words(), dense.dense_words());
        for w in [0, 23, 39] {
            assert!((0..dense.z_cols).all(|y| stored.word(y, w) == dense.word(y, w)), "chunk {w}");
        }
        for b in &mc.blocks {
            let cols: Vec<usize> = (b.base..b.base + b.size).collect();
            let plan = stored.plan(&cols);
            let mut idx = cols.clone();
            let rd = stored.reader(&mut [&mut idx]);
            let (mut buf, mut rbuf) = (stored.buf(), rd.buf());
            for w in 0..stored.words {
                let cw = stored.chunk_plan(w, plan.as_ref(), &mut buf);
                assert!(std::ptr::eq(cw.as_ptr(), stored.stored_chunk(w).as_ptr()), "block {}: the plan reads in place", b.name);
                assert!(cols.iter().all(|&y| cw[y] == dense.word(y, w)), "block {} chunk {w}", b.name);
                let rw = rd.chunk(w, &mut rbuf);
                assert!(idx.iter().zip(&cols).all(|(&i, &y)| rw[i] == dense.word(y, w)), "block {} chunk {w}: reader", b.name);
            }
        }
    }

    /// The builders' tails (from the chunk equalities recorded as the chunks are written, in pushes that end inside
    /// blocks of 16 chunks and inside the tail; or from a run of copies) are the scanned ones, dense and stored, with
    /// the tail whole and cut short by a changed row.
    #[test]
    fn builder_tails_are_the_scanned_tails() {
        let mc = Circuit::m_table_for(12, crate::zkvm::rom::MOP_ALL);
        for (flip, want) in [(None, 24..40), (Some(64 * 31 + 5), 32..40)] {
            let rows = rows(flip);
            for stored in [false, true] {
                let mut b = if stored { DenseBuilder::stored(&mc, rows.len()) } else { DenseBuilder::new(&mc, rows.len()) };
                let mut at = 0;
                for cut in [5, 18, 26, 40] {
                    b.push(&mc, &RowInputs::new(&mc, &rows[64 * at..64 * cut]), cut - at);
                    at = cut;
                }
                let p = b.finish();
                assert!(p.has_equalities());
                assert_eq!(p.scanned_tail(), want, "stored={stored} flip={flip:?}: the scan");
                assert_eq!(p.tail_chunks(), want, "stored={stored} flip={flip:?}");
                // A run of copies that starts after the tail does, ends before it, or covers the changed chunk's
                // neighbours only.
                let dense = p.to_dense();
                for run in [26..39, 30..40, 33..38, 24..31, 0..0] {
                    let copies = Planes::dense(dense.z_cols, dense.words, dense.dense_words().to_vec()).with_copies(run.clone());
                    let ok = (run.start + 1..run.end).all(|w| dense.stored_chunk(w) == dense.stored_chunk(w - 1));
                    if ok {
                        assert_eq!(copies.tail_chunks(), want, "copies {run:?} flip={flip:?}");
                    }
                }
            }
        }
    }
}
