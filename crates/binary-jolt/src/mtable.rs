//! The M-extension M table (specs/binary-jolt/rv64m.md M4-M6): honest rows, the row-to-cycle map τ,
//! the coverage column mcov and the z_M witness planes.
//!
//! Rows: one per cycle with g_m = 1 (a normal cycle of an M row with rd != x0), in cycle order,
//! then padding rows pointing at cycle T − 1 (k = 0 there, so every definition is 0). The committed
//! columns of an M row are Q, R (quotient and remainder, or the unused product half), the carry
//! chains C1..C4 (with z_R in C1[63] and ov in C2[63]) and the 32 bits of τ. The Router blocks x,
//! y, w, cc, k are the CPU values at τ(j); the DL blocks are evaluated from the definitions.

use crate::circuit::Circuit;
use crate::exec::{Cycle, Trace};
use crate::rom::{flag, MOp, Rom, RomRow};
use crate::witness::{self, InputSource, Planes};
use rayon::prelude::*;

/// Smallest ℓ of this prototype: the bit-sliced kernels (Spartan's small-value rounds, the
/// definition layers, the trees) work on 64-row chunks and Spartan needs 2^8 rows. ℓ = 8 is a
/// parameter set of the spec (1 <= ℓ <= n − 1); programs with fewer than 256 M cycles use it.
pub const L_MIN: usize = 8;

/// ℓ of an image without M operations: no M table, no M block (ROM specialization).
pub const NO_TABLE: usize = 0;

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

/// D.rest0 of a CPU cycle: carry[1..64] of the shared adder (datapath_rv64imac steps 1-4).
pub fn cpu_carries(c: &Cycle, row: &RomRow) -> u64 {
    let br_eq = row.has(flag::BR_EQ);
    let xa = if br_eq { 0 } else { c.rv1 };
    let b = if br_eq {
        c.rv1 ^ c.rv2
    } else if row.has(flag::USE_IMM) {
        row.imm
    } else {
        c.rv2
    };
    let sub = row.has(flag::SUB) ^ br_eq;
    let s63 = (row.has(flag::SGN) as u64) << 63;
    carries(xa ^ s63, (if sub { !b } else { b }) ^ s63, sub)
}

const LO32: u64 = 0xFFFF_FFFF;
const HI32: u64 = !LO32;

#[inline]
fn sext32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// The honest committed words of an M row (M4, completeness of Lemma M) for x = reg[rs1],
/// y = reg[rs2] and the written value w = op(x, y); cc = carry[1..64] of y + (2^64 − 1).
pub fn honest_row(op: MOp, x: u64, y: u64, w: u64, cc: u64, t: u32) -> MRow {
    let (q, r, ov) = honest_qr(op, x, y);
    complete_row(op, x, y, w, cc, q, r, r == 0, ov, t)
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
            let (q, r) = if yp == 0 { (u64::MAX, xp) } else { (xp / yp, xp % yp) };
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
    pub l: usize,
    /// τ(j) for every row.
    pub tau: Vec<u32>,
    pub rows: Vec<MRow>,
    /// mcov(t) = parity of #{j : τ(j) = t}, one bit per cycle.
    pub mcov: Vec<u64>,
}

/// The honest row of cycle `c` at index t (padding rows: a non-M cycle's values with k = its mop).
fn row_of(rom: &Rom, c: &Cycle, t: u32) -> MRow {
    let rr = rom.row(c.fetch as usize);
    let cc = cpu_carries(c, rr);
    // Ports swapped on M rows (M2): rv1 = y = reg[rs2], rv2 = x = reg[rs1].
    match MOp::from_mop(rr.mop) {
        Some(op) if c.normal() => honest_row(op, c.rv2, c.rv1, c.wv, cc, t),
        _ => MRow { x: c.rv2, y: c.rv1, w: c.wv, cc, k: rr.mop, t, ..MRow::default() },
    }
}

/// Cycles with g_m = 1, ascending.
pub fn m_cycles(trace: &Trace, rom: &Rom) -> Vec<u32> {
    trace
        .cycles
        .par_iter()
        .enumerate()
        .filter(|(_, c)| c.normal() && rom.row(c.fetch as usize).mop != 0)
        .map(|(t, _)| t as u32)
        .collect()
}

/// The prover's ℓ for an image with op set `ops` and `count` M cycles: [`NO_TABLE`] without M
/// operations, else (M4, with this implementation's floor [`L_MIN`]) the least ℓ >= L_MIN with
/// 2^ℓ >= `count`; `None` if it exceeds n − 1 (the trace must be padded to a larger n).
pub fn choose_l(n: usize, ops: u16, count: usize) -> Option<usize> {
    if ops == 0 {
        return Some(NO_TABLE);
    }
    let l = L_MIN.max(count.next_power_of_two().trailing_zeros() as usize);
    (l < n).then_some(l)
}

impl MTable {
    /// The honest table of `trace` with 2^l rows (`l >= L_MIN`, at least the M-cycle count), or
    /// no rows for `l = NO_TABLE` (an image without M operations, so no M cycles and mcov = 0).
    pub fn honest(trace: &Trace, rom: &Rom, l: usize) -> Self {
        Self::honest_excluding(trace, rom, l, None)
    }

    /// [`MTable::honest`] without the M cycles set in `paired` (one bit per cycle): the single table
    /// of design C, whose remaining M cycles are the pair table's (bitz.md M16). Its mcov covers its own
    /// rows only.
    pub fn honest_excluding(trace: &Trace, rom: &Rom, l: usize, paired: Option<&[u64]>) -> Self {
        let t_len = trace.cycles.len();
        let skip = |t: usize| paired.is_some_and(|p| (p[t / 64] >> (t % 64)) & 1 == 1);
        if l == NO_TABLE {
            assert_eq!(rom.m_ops(), 0, "an image with M operations needs an M table");
            return MTable { l, tau: Vec::new(), rows: Vec::new(), mcov: vec![0; t_len.div_ceil(64)] };
        }
        let _s = crate::timing::span("m.table.rows");
        let last = (t_len - 1) as u32;
        let row_at = |c: &Cycle, t: u32| row_of(rom, c, t);
        // One pass over the trace: per chunk of cycles, the rows of its M cycles (the `m_cycles`
        // predicate) and their mcov bits; then the chunks' rows are placed in cycle order.
        const CH: usize = 1 << 16;
        let span_c = crate::timing::span("m.table.cycles");
        let parts: Vec<(Vec<MRow>, Vec<u64>)> = trace
            .cycles
            .par_chunks(CH)
            .enumerate()
            .map(|(k, cy)| {
                let mut rows = Vec::new();
                let mut words = vec![0u64; cy.len().div_ceil(64)];
                for (i, c) in cy.iter().enumerate() {
                    if c.normal() && rom.row(c.fetch as usize).mop != 0 && !skip(k * CH + i) {
                        rows.push(row_at(c, (k * CH + i) as u32));
                        words[i / 64] |= 1 << (i % 64);
                    }
                }
                (rows, words)
            })
            .collect();
        drop(span_c);
        let count: usize = parts.iter().map(|p| p.0.len()).sum();
        assert!(l >= L_MIN && count <= 1 << l, "M table too small");
        let span_r = crate::timing::span("m.table.rowvals");
        let pad = row_at(&trace.cycles[last as usize], last);
        let len = 1usize << l;
        let mut rows: Vec<MRow> = Vec::with_capacity(len);
        let mut tau: Vec<u32> = Vec::with_capacity(len);
        {
            /// Destinations written by disjoint ranges in parallel tasks.
            #[derive(Clone, Copy)]
            struct Dst(*mut MRow, *mut u32);
            // SAFETY: each task below writes its own range of rows and τ.
            unsafe impl Send for Dst {}
            unsafe impl Sync for Dst {}
            let d = Dst(rows.as_mut_ptr(), tau.as_mut_ptr());
            let mut offs = Vec::with_capacity(parts.len());
            let mut at = 0;
            for p in &parts {
                offs.push(at);
                at += p.0.len();
            }
            parts.par_iter().zip(offs.par_iter()).for_each(|((r, _), &o)| {
                let d = d;
                for (i, row) in r.iter().enumerate() {
                    // SAFETY: o + i < count <= len, a range written by this task only.
                    unsafe {
                        d.0.add(o + i).write(*row);
                        d.1.add(o + i).write(row.t);
                    }
                }
            });
            (count..len).into_par_iter().with_min_len(1 << 12).for_each(|j| {
                let d = d;
                // SAFETY: j < len, written by this iteration only.
                unsafe {
                    d.0.add(j).write(pad);
                    d.1.add(j).write(last);
                }
            });
            // SAFETY: every entry below len was written above.
            unsafe {
                rows.set_len(len);
                tau.set_len(len);
            }
        }
        drop(span_r);
        let span_t = crate::timing::span("m.table.tau");
        // mcov(t): parity of #{j : τ(j) = t} — the M cycles once each, the padding rows at T − 1.
        let mut mcov: Vec<u64> = parts.into_iter().flat_map(|p| p.1).collect();
        if (len - count) % 2 == 1 {
            mcov[last as usize / 64] ^= 1 << (last % 64);
        }
        drop(span_t);
        MTable { l, tau, rows, mcov }
    }

    /// The honest table of the M cycles `cycles` (ascending, each an M cycle: design C's single table, the cycles
    /// outside the live pairs), padded at T − 1 as [`MTable::honest`]; the same table as [`MTable::honest_excluding`]
    /// without a pass over the trace.
    pub fn honest_cycles(trace: &Trace, rom: &Rom, l: usize, cycles: &[u32]) -> Self {
        let _s = crate::timing::span("m.table.rows");
        let t_len = trace.cycles.len();
        let len = 1usize << l;
        assert!(l != NO_TABLE && l >= L_MIN && cycles.len() <= len, "M table too small");
        debug_assert!(cycles.windows(2).all(|w| w[0] < w[1]));
        let last = (t_len - 1) as u32;
        let pad = row_of(rom, &trace.cycles[last as usize], last);
        let mut rows: Vec<MRow> = cycles.par_iter().map(|&t| row_of(rom, &trace.cycles[t as usize], t)).collect();
        rows.resize(len, pad);
        let mut tau = cycles.to_vec();
        tau.resize(len, last);
        let mut mcov = vec![0u64; t_len.div_ceil(64)];
        for &t in cycles {
            mcov[t as usize / 64] ^= 1 << (t % 64);
        }
        if (len - cycles.len()) % 2 == 1 {
            mcov[last as usize / 64] ^= 1 << (last % 64);
        }
        MTable { l, tau, rows, mcov }
    }

    /// The z_M planes (inputs, then the DL-M2 and DL-M1 definitions).
    pub fn planes(&self, mc: &Circuit) -> Planes {
        let _s = crate::timing::span("m.table.planes");
        let src = RowInputs::new(mc, &self.rows);
        witness::generate(mc, self.rows.len(), &src)
    }

    /// [`MTable::planes`] as compact planes: the inputs stored, the defined columns rebuilt per
    /// chunk ([`witness::generate_compact`]).
    pub fn planes_compact(&self, mc: &Circuit) -> Planes {
        let _s = crate::timing::span("m.table.planes");
        let src = RowInputs::new(mc, &self.rows);
        witness::generate_compact(mc, self.rows.len(), &src, &[])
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
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    fn edge() -> Vec<u64> {
        vec![
            0, 1, 2, 3, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x1_0000_0000, i64::MAX as u64, 1 << 63, u64::MAX - 1, u64::MAX,
            0xFFFF_FFFF_8000_0000, 0x8000_0000_8000_0000, 0x1234_5678_9ABC_DEF0, 7,
        ]
    }

    /// mcov of a non-decreasing τ (parallel path) equals the parity scatter, with repeated cycles
    /// and a padding run at the last cycle.
    #[test]
    fn mcov_matches_parity_scatter() {
        let mut rng = TestRng(0x3c0f);
        for t_len in [64usize, 1000, 1 << 12] {
            let mut tau: Vec<u32> = (0..600).map(|_| (rng.next_u64() % t_len as u64) as u32).collect();
            tau.sort();
            tau.extend(std::iter::repeat_n((t_len - 1) as u32, 77));
            let mut want = vec![0u64; t_len.div_ceil(64)];
            for &t in &tau {
                want[t as usize / 64] ^= 1 << (t % 64);
            }
            assert_eq!(mcov_of(&tau, t_len), want);
            tau.swap(3, 500);
            let mut want2 = vec![0u64; t_len.div_ceil(64)];
            for &t in &tau {
                want2[t as usize / 64] ^= 1 << (t % 64);
            }
            assert_eq!(mcov_of(&tau, t_len), want2);
        }
    }

    /// Every honest row of every op over the edge grid and random pairs satisfies every R2_M and
    /// R128_M row and IntMul's relation (M14 item 1, against the executor's `MOp::eval`).
    #[test]
    fn honest_rows_satisfy_every_row() {
        let mc = Circuit::m_table(20);
        let mut rng = TestRng(0x3a11);
        let mut rows = Vec::new();
        for op in MOp::ALL {
            let mut pairs: Vec<(u64, u64)> = edge().iter().flat_map(|&x| edge().into_iter().map(move |y| (x, y))).collect();
            pairs.extend((0..400).map(|_| (rng.next_u64(), rng.next_u64())));
            for (x, y) in pairs {
                let cc = carries(y, u64::MAX, false);
                rows.push(honest_row(op, x, y, op.eval(x, y), cc, (rng.next_u64() % (1 << 20)) as u32));
            }
        }
        rows.resize(rows.len().next_power_of_two(), MRow::default());
        let planes = witness::generate(&mc, rows.len(), &RowInputs::new(&mc, &rows));
        let bad = violations(&mc, &planes);
        assert!(bad.is_empty(), "{:?}", &bad[..bad.len().min(8)]);
    }
}
