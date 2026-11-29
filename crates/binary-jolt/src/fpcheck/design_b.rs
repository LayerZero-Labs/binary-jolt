// SPDX-License-Identifier: MIT OR Apache-2.0
//! Design B (study §3.3): every RV64M relation as an integer constraint on one M row.
//!
//! **Columns** (bit groups of the row): the Router words x = rs1, y = rs2, w = rd (64 bits each), the
//! committed words Q, R, D (64 bits each), the 13 op bits k (M4: k0 MUL, k1 MULH, k2 MULHSU, k3 MULHU,
//! k4 MULW, k5 DIV, k6 DIVU, k7 REM, k8 REMU, k9 DIVW, k10 DIVUW, k11 REMW, k12 REMUW) and the
//! committed flags z (divisor is zero) and ov (signed overflow).
//!
//! **Inputs** (linear forms in the bits): for V ∈ {X, Y, W, Q, R, D} the word V = Σ 2^f v_f and its
//! low half V_l = Σ_{f<32} 2^f v_f; the bits v_63 (V ∈ {X, Y, W, Q, R}), v_31 (same), v_0
//! (V ∈ {X, Y, W, Q}); k_0..k_12; z; ov. An instance for an op set P keeps only the inputs its ops
//! read (M15's specialization: op bits outside P are 0 on every row).
//!
//! Notation: V_s = V − 2^64 v_63 (signed reading), V_ls = V_l − 2^32 v_31, |V_s| = (1 − 2 v_63)·V_s,
//! |V_ls| = (1 − 2 v_31)·V_ls; d64 = k5 + k6 + k7 + k8, ud64 = k6 + k8, sd64 = k5 + k7,
//! dW = k9 + k10 + k11 + k12, udW = k10 + k12, sdW = k9 + k11.
//!
//! **Constraints** (each over Z; the guard is the leading op-bit factor):
//!
//! | name | constraint | deg |
//! | --- | --- | ---: |
//! | mul, mul.par | k0·(X·Y − W − 2^64 Q), k0·(x_0 y_0 − w_0) | 3 |
//! | mulhu, mulhu.par | k3·(X·Y − Q − 2^64 W), k3·(x_0 y_0 − q_0) | 3 |
//! | mulh | k1·(X_s Y_s − Q − 2^64 W_s) | 3 |
//! | mulhsu | k2·(X_s Y − Q − 2^64 W_s) | 3 |
//! | mulw | k4·(X_l Y_l − W_l − 2^32 Q) | 3 |
//! | sext | (k4 + dW)·(W − W_l − (2^64 − 2^32) w_31) | 2 |
//! | d64.zy, d64.zq | d64·z·Y, d64·z·(Q − 2^64 + 1) | 3 |
//! | ud64.eq, ud64.range | ud64·(Q·Y + R − X), ud64·(1 − z)(R + D + 1 − Y) | 3 |
//! | sd64.eq | sd64·(Q_s Y_s + R_s − X_s − 2^64 ov) | 3 |
//! | sd64.range | sd64·(1 − z)(\|Y_s\| − \|R_s\| − 1 − D) | 4 |
//! | sd64.sgn, sd64.sgnr | sd64·r_63 (1 − x_63), sd64·x_63 (1 − r_63)·R | 3, 4 |
//! | sd64.ovx, sd64.ovy | sd64·ov·(X − 2^63), sd64·ov·(Y − 2^64 + 1) | 3 |
//! | dw.*, udw.*, sdw.* | the same on X_l, Y_l, Q_l, R_l, D_l, x_31, y_31, q_31, r_31, 2^32 | 3–4 |
//! | out.div, out.divu, out.rem, out.remu | k5 (W − Q), k6 (W − Q), k7 (W − R), k8 (W − R) | 2 |
//! | out.divw, …, out.remuw | k9 (W_l − Q_l), k10 (W_l − Q_l), k11 (W_l − R_l), k12 (W_l − R_l) | 2 |
//!
//! Every constraint carries an op-bit guard, so padding rows (k = 0) satisfy all of them, and the
//! guard mask of a row is its k bits. Degree: 3 for multiplications only, 4 with divisions (5 and 4
//! with eq). On an M row with one k bit set, the constraints of that op determine W uniquely:
//! - divisions: z = 1 forces Y = 0 (d64.zy) and Q = 2^64 − 1; z = 0 with Y = 0 makes the range
//!   constraint −(R + D + 1) = 0 or −(|R_s| + 1 + D) = 0, impossible for bit-committed R, D. So z is
//!   forced, and R < Y (unsigned) or |R_s| < |Y_s| (signed) with D the free slack. The sign
//!   constraints make R_s take the sign of X_s or be 0 (truncating division). ov = 1 only at
//!   X = 2^63, Y = 2^64 − 1, where ov = 0 would need the quotient 2^63, not a signed word.
//! - W-forms: the low halves carry the 32-bit relation; sext makes W the sign extension of W_l.
//!
//! **Exactness mod p** (inputs bit-valued, so words in [0, 2^64), flags in {0, 1}; residual h of each
//! body):
//! - mul, mulhu: h ∈ [−(2^128 − 1), (2^64 − 1)^2]; the only nonzero multiple of p is −p, and it flips
//!   bit 0 (p odd), which the parity constraint (w_0 for MUL, q_0 for MULHU) rejects.
//! - mulh: |h| ≤ 2^127 + 2^126. mulhsu: h ∈ [−2^128 + 2^63 + 1, 2^128 − 2^64 − 2^63 + 1], so
//!   |h| < 2^128 − 2^63 < p = 2^128 − 2^32 + 22537.
//! - ud64.eq: h ∈ [−2^64 + 1, 2^128 − 2^64]; sd64.eq: |h| < 2^126 + 2^65; all others |h| < 2^97.
//!
//! So every |h| < p except the parity-guarded alias, and a guard g ∈ [0, 5] times h vanishes mod p
//! only if g = 0 or h = 0 (p is prime): a zero mod p is a zero over Z.

use super::field::{fp, fp_u, one, zero, Fp};
use super::{Arith, Column, Input, System};

/// Op-bit indices (M4).
pub mod op {
    pub const MUL: u32 = 0;
    pub const MULH: u32 = 1;
    pub const MULHSU: u32 = 2;
    pub const MULHU: u32 = 3;
    pub const MULW: u32 = 4;
    pub const DIV: u32 = 5;
    pub const DIVU: u32 = 6;
    pub const REM: u32 = 7;
    pub const REMU: u32 = 8;
    pub const DIVW: u32 = 9;
    pub const DIVUW: u32 = 10;
    pub const REMW: u32 = 11;
    pub const REMUW: u32 = 12;
    pub const COUNT: u32 = 13;
    pub const NAMES: [&str; 13] =
        ["MUL", "MULH", "MULHSU", "MULHU", "MULW", "DIV", "DIVU", "REM", "REMU", "DIVW", "DIVUW", "REMW", "REMUW"];
}

/// Every operation.
pub const ALL_OPS: u16 = 0x1fff;
/// The bignum-mul operation set.
pub const MUL_MULHU: u16 = 1 << op::MUL | 1 << op::MULHU;

const fn bit(o: u32) -> u16 {
    1 << o
}
const MULS: u16 = bit(op::MUL) | bit(op::MULHU);
const MULHS: u16 = bit(op::MULH) | bit(op::MULHSU);
const D64: u16 = bit(op::DIV) | bit(op::DIVU) | bit(op::REM) | bit(op::REMU);
const UD64: u16 = bit(op::DIVU) | bit(op::REMU);
const SD64: u16 = bit(op::DIV) | bit(op::REM);
const DW: u16 = bit(op::DIVW) | bit(op::DIVUW) | bit(op::REMW) | bit(op::REMUW);
const UDW: u16 = bit(op::DIVUW) | bit(op::REMUW);
const SDW: u16 = bit(op::DIVW) | bit(op::REMW);
const SEXT: u16 = bit(op::MULW) | DW;

/// Column indices.
pub const COL_X: usize = 0;
pub const COL_Y: usize = 1;
pub const COL_W: usize = 2;
pub const COL_Q: usize = 3;
pub const COL_R: usize = 4;
pub const COL_D: usize = 5;
pub const COL_K: usize = 6;
pub const COL_FLAGS: usize = 7;

/// Flag bits of the flags column.
pub const FLAG_Z: u8 = 1;
pub const FLAG_OV: u8 = 2;

/// Input slots (the instance keeps a subset, in this order).
mod slot {
    pub const X: usize = 0;
    pub const Y: usize = 1;
    pub const W: usize = 2;
    pub const Q: usize = 3;
    pub const R: usize = 4;
    pub const D: usize = 5;
    pub const XL: usize = 6;
    pub const YL: usize = 7;
    pub const WL: usize = 8;
    pub const QL: usize = 9;
    pub const RL: usize = 10;
    pub const DL: usize = 11;
    pub const X63: usize = 12;
    pub const Y63: usize = 13;
    pub const W63: usize = 14;
    pub const Q63: usize = 15;
    pub const R63: usize = 16;
    pub const X31: usize = 17;
    pub const Y31: usize = 18;
    pub const W31: usize = 19;
    pub const Q31: usize = 20;
    pub const R31: usize = 21;
    pub const X0: usize = 22;
    pub const Y0: usize = 23;
    pub const W0: usize = 24;
    pub const Q0: usize = 25;
    pub const K0: usize = 26;
    pub const Z: usize = 39;
    pub const OV: usize = 40;
    pub const COUNT: usize = 41;
}

/// The slots one op reads.
fn slots_of(o: u32) -> &'static [usize] {
    use slot::*;
    match o {
        op::MUL => &[X, Y, W, Q, X0, Y0, W0],
        op::MULHU => &[X, Y, W, Q, X0, Y0, Q0],
        op::MULH => &[X, Y, W, Q, X63, Y63, W63],
        op::MULHSU => &[X, Y, W, Q, X63, W63],
        op::MULW => &[XL, YL, WL, W, Q, W31],
        op::DIV | op::REM => &[X, Y, W, Q, R, D, X63, Y63, Q63, R63, Z, OV],
        op::DIVU | op::REMU => &[X, Y, W, Q, R, D, Z],
        op::DIVW | op::REMW => &[XL, YL, WL, W, QL, RL, DL, W31, X31, Y31, Q31, R31, Z, OV],
        _ => &[XL, YL, WL, W, QL, RL, DL, W31, Z],
    }
}

/// The input (linear form) of a slot.
fn slot_input(s: usize) -> Input {
    use slot::*;
    let words = [("X", COL_X), ("Y", COL_Y), ("W", COL_W), ("Q", COL_Q), ("R", COL_R), ("D", COL_D)];
    const K_NAMES: [&str; 13] = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "k11", "k12"];
    match s {
        X..=D => Input::word(words[s].0, words[s].1, 0, 64, 0),
        XL..=DL => {
            const N: [&str; 6] = ["Xl", "Yl", "Wl", "Ql", "Rl", "Dl"];
            Input::word(N[s - XL], words[s - XL].1, 0, 32, 0)
        }
        X63..=R63 => {
            const N: [&str; 5] = ["x63", "y63", "w63", "q63", "r63"];
            Input::bit(N[s - X63], words[s - X63].1, 63)
        }
        X31..=R31 => {
            const N: [&str; 5] = ["x31", "y31", "w31", "q31", "r31"];
            Input::bit(N[s - X31], words[s - X31].1, 31)
        }
        X0..=Q0 => {
            const N: [&str; 4] = ["x0", "y0", "w0", "q0"];
            Input::bit(N[s - X0], words[s - X0].1, 0)
        }
        Z => Input::bit("z", COL_FLAGS, 0),
        OV => Input::bit("ov", COL_FLAGS, 1),
        _ => Input::bit(K_NAMES[s - K0], COL_K, (s - K0) as u32),
    }
}

/// The constraint catalogue: (name, guard op set, degree), in batching order.
const CONS: [(&str, u16, usize); 36] = [
    ("mul", bit(op::MUL), 3),
    ("mul.par", bit(op::MUL), 3),
    ("mulhu", bit(op::MULHU), 3),
    ("mulhu.par", bit(op::MULHU), 3),
    ("mulh", bit(op::MULH), 3),
    ("mulhsu", bit(op::MULHSU), 3),
    ("mulw", bit(op::MULW), 3),
    ("sext", SEXT, 2),
    ("d64.zy", D64, 3),
    ("d64.zq", D64, 3),
    ("ud64.eq", UD64, 3),
    ("ud64.range", UD64, 3),
    ("sd64.eq", SD64, 3),
    ("sd64.range", SD64, 4),
    ("sd64.sgn", SD64, 3),
    ("sd64.sgnr", SD64, 4),
    ("sd64.ovx", SD64, 3),
    ("sd64.ovy", SD64, 3),
    ("dw.zy", DW, 3),
    ("dw.zq", DW, 3),
    ("udw.eq", UDW, 3),
    ("udw.range", UDW, 3),
    ("sdw.eq", SDW, 3),
    ("sdw.range", SDW, 4),
    ("sdw.sgn", SDW, 3),
    ("sdw.sgnr", SDW, 4),
    ("sdw.ovx", SDW, 3),
    ("sdw.ovy", SDW, 3),
    ("out.div", bit(op::DIV), 2),
    ("out.divu", bit(op::DIVU), 2),
    ("out.rem", bit(op::REM), 2),
    ("out.remu", bit(op::REMU), 2),
    ("out.divw", bit(op::DIVW), 2),
    ("out.divuw", bit(op::DIVUW), 2),
    ("out.remw", bit(op::REMW), 2),
    ("out.remuw", bit(op::REMUW), 2),
];

/// Catalogue indices used by `eval`.
mod con {
    pub const MUL: usize = 0;
    pub const MUL_PAR: usize = 1;
    pub const MULHU: usize = 2;
    pub const MULHU_PAR: usize = 3;
    pub const MULH: usize = 4;
    pub const MULHSU: usize = 5;
    pub const MULW: usize = 6;
    pub const SEXT: usize = 7;
    pub const D64: usize = 8;
    pub const UD64: usize = 10;
    pub const SD64: usize = 12;
    pub const DW: usize = 18;
    pub const UDW: usize = 20;
    pub const SDW: usize = 22;
    pub const OUT: usize = 28;
}

/// The constraint catalogue: (name, guard op set, degree with the guard), in batching order. An
/// instance keeps the constraints whose guard meets its op set.
pub fn catalogue() -> &'static [(&'static str, u16, usize)] {
    &CONS
}

/// The names of the active constraints of an op set, in batching order.
pub fn constraint_names(ops: u16) -> Vec<&'static str> {
    CONS.iter().filter(|c| c.1 & ops != 0).map(|c| c.0).collect()
}

const NONE: u8 = u8::MAX;

/// Powers of two and the other constants of the constraints, as residues.
#[derive(Clone, Debug)]
struct Consts {
    t63: Fp,
    t31: Fp,
    t64m1: Fp,
    t32m1: Fp,
}

/// Design B for an op set.
#[derive(Clone, Debug)]
pub struct DesignB {
    ops: u16,
    /// Input index of every slot (NONE when absent).
    at: [u8; slot::COUNT],
    /// How every input reads its row (source, shift, mask), in input order.
    plan: Vec<(usize, u32, u64)>,
    /// The source columns the instance reads.
    reads: [bool; 8],
    /// The inputs each op's constraints read (bit set over input indices).
    op_reads: [u64; 13],
    /// Batching index of every catalogue constraint (NONE when inactive).
    bi: [u8; CONS.len()],
    ncons: usize,
    degree: usize,
    columns: Vec<Column>,
    inputs: Vec<Input>,
    c: Consts,
}

/// The witness: column-major M rows.
#[derive(Clone, Copy, Debug)]
pub struct MRows<'a> {
    pub x: &'a [u64],
    pub y: &'a [u64],
    pub w: &'a [u64],
    pub q: &'a [u64],
    pub r: &'a [u64],
    pub d: &'a [u64],
    /// Op bits k_0..k_12.
    pub k: &'a [u16],
    /// FLAG_Z | FLAG_OV.
    pub flags: &'a [u8],
}

impl DesignB {
    /// The instance for the op set `ops` (a nonempty subset of [`ALL_OPS`]).
    pub fn new(ops: u16) -> Self {
        assert!(ops != 0 && ops & !ALL_OPS == 0, "op set must be a nonempty subset of the 13 RV64M ops");
        let mut need = [false; slot::COUNT];
        for o in (0..op::COUNT).filter(|&o| ops >> o & 1 == 1) {
            for &s in slots_of(o) {
                need[s] = true;
            }
            need[slot::K0 + o as usize] = true;
        }
        let present: Vec<usize> = (0..slot::COUNT).filter(|&s| need[s]).collect();
        let mut at = [NONE; slot::COUNT];
        for (i, &s) in present.iter().enumerate() {
            at[s] = i as u8;
        }
        let mut bi = [NONE; CONS.len()];
        let mut ncons = 0;
        let mut degree = 0;
        for (i, c) in CONS.iter().enumerate() {
            if c.1 & ops != 0 {
                bi[i] = ncons as u8;
                ncons += 1;
                degree = degree.max(c.2);
            }
        }
        let columns = vec![
            Column { name: "x", width: 64 },
            Column { name: "y", width: 64 },
            Column { name: "w", width: 64 },
            Column { name: "Q", width: 64 },
            Column { name: "R", width: 64 },
            Column { name: "D", width: 64 },
            Column { name: "k", width: op::COUNT },
            Column { name: "flags", width: 2 },
        ];
        let inputs = present.iter().map(|&s| slot_input(s)).collect();
        let p2 = |e: u32| fp_u(1u128 << e);
        let c = Consts { t63: p2(63), t31: p2(31), t64m1: fp(u64::MAX), t32m1: fp(u32::MAX as u64) };
        let mut op_reads = [0u64; 13];
        for o in (0..op::COUNT).filter(|&o| ops >> o & 1 == 1) {
            // An op's constraints read its own slots and the guard bits of the groups it is in.
            let groups: &[u16] = &[MULS, MULHS, SEXT, D64, UD64, SD64, DW, UDW, SDW];
            let mut slots: Vec<usize> = slots_of(o).to_vec();
            for &g in groups.iter().filter(|&&g| g >> o & 1 == 1) {
                slots.extend((0..op::COUNT).filter(|&q| g >> q & 1 == 1 && ops >> q & 1 == 1).map(|q| slot::K0 + q as usize));
            }
            slots.push(slot::K0 + o as usize);
            for s in slots {
                if at[s] != NONE {
                    op_reads[o as usize] |= 1 << at[s];
                }
            }
        }
        let plan: Vec<(usize, u32, u64)> = present.iter().map(|&s| Self::slot_read(s)).collect();
        let mut reads = [false; 8];
        for p in &plan {
            reads[p.0] = true;
        }
        assert!(present.len() <= 64);
        DesignB { ops, at, plan, reads, op_reads, bi, ncons, degree, columns, inputs, c }
    }

    pub fn ops(&self) -> u16 {
        self.ops
    }

    /// How a slot reads its source word: (source, shift, mask). Sources: x, y, w, Q, R, D, k, flags.
    fn slot_read(s: usize) -> (usize, u32, u64) {
        use slot::*;
        match s {
            X..=D => (s, 0, u64::MAX),
            XL..=DL => (s - XL, 0, 0xffff_ffff),
            X63..=R63 => (s - X63, 63, 1),
            X31..=R31 => (s - X31, 31, 1),
            X0..=Q0 => (s - X0, 0, 1),
            Z => (7, 0, 1),
            OV => (7, 1, 1),
            _ => (6, (s - K0) as u32, 1),
        }
    }

    /// One row's inputs as integers, and its guard mask (its op bits in the instance's set).
    #[inline(always)]
    pub fn row_ints(&self, row: &Row, out: &mut [u128]) -> u32 {
        let src = [row.x, row.y, row.w, row.q, row.r, row.d, row.k as u64, row.flags as u64];
        for (o, &(i, sh, mk)) in out.iter_mut().zip(&self.plan) {
            *o = ((src[i] >> sh) & mk) as u128;
        }
        (row.k & self.ops) as u32
    }

    /// One row's inputs as field elements (the oracle's view).
    pub fn row_inputs(&self, row: &Row, out: &mut [Fp]) -> u32 {
        let mut ints = vec![0u128; out.len()];
        let mask = self.row_ints(row, &mut ints);
        for (o, &v) in out.iter_mut().zip(&ints) {
            *o = fp_u(v);
        }
        mask
    }

    /// Each active constraint's value (unbatched) at F_p inputs: the oracle compares these with the
    /// integer residuals.
    pub fn eval_each(&self, x: &[Fp]) -> Vec<Fp> {
        (0..self.ncons)
            .map(|i| {
                let mut beta = vec![zero(); self.ncons];
                beta[i] = one();
                self.eval_with::<Fp>(x, &beta, u32::MAX, false)
            })
            .collect()
    }

    /// Σ β_i c_i; `beta_one`: beta[0] is 1 (the engine's convention), not read.
    #[inline(always)]
    fn eval_with<A: Arith>(&self, x: &[A], beta: &[A], mask: u32, beta_one: bool) -> A {
        use slot::*;
        let live = self.ops as u32 & mask;
        if live == 0 {
            return A::zero();
        }
        let c = &self.c;
        let v = |s: usize| x[self.at[s] as usize];
        let k = |o: u32| if self.ops >> o & 1 == 1 { x[self.at[K0 + o as usize] as usize] } else { A::zero() };
        let b = |i: usize| {
            let j = self.bi[i] as usize;
            if j == 0 && beta_one {
                A::one()
            } else {
                beta[j]
            }
        };
        let on = |set: u16| live & set as u32 != 0;
        let sh = |v: A, e: u32| v.mul_pow2(e);
        let one = A::one();
        let mut acc = A::zero();
        if on(MULS) {
            let xy = v(X) * v(Y);
            let par = v(X0) * v(Y0);
            if on(bit(op::MUL)) {
                let body = b(con::MUL) * (xy - v(W) - sh(v(Q), 64)) + b(con::MUL_PAR) * (par - v(W0));
                acc += k(op::MUL) * body;
            }
            if on(bit(op::MULHU)) {
                let body = b(con::MULHU) * (xy - v(Q) - sh(v(W), 64)) + b(con::MULHU_PAR) * (par - v(Q0));
                acc += k(op::MULHU) * body;
            }
        }
        if on(MULHS) {
            let xs = v(X) - sh(v(X63), 64);
            let rhs = v(Q) + sh(v(W) - sh(v(W63), 64), 64);
            if on(bit(op::MULH)) {
                let ys = v(Y) - sh(v(Y63), 64);
                acc += k(op::MULH) * b(con::MULH) * (xs * ys - rhs);
            }
            if on(bit(op::MULHSU)) {
                acc += k(op::MULHSU) * b(con::MULHSU) * (xs * v(Y) - rhs);
            }
        }
        if on(bit(op::MULW)) {
            acc += k(op::MULW) * b(con::MULW) * (v(XL) * v(YL) - v(WL) - sh(v(Q), 32));
        }
        if on(SEXT) {
            let g = k(op::MULW) + k(op::DIVW) + k(op::DIVUW) + k(op::REMW) + k(op::REMUW);
            let w31 = v(W31);
            acc += g * b(con::SEXT) * (v(W) - v(WL) - (sh(w31, 64) - sh(w31, 32)));
        }
        // 64-bit divisions.
        if on(D64) {
            let (z, y, q, r) = (v(Z), v(Y), v(Q), v(R));
            let nz = one - z;
            let g = k(op::DIV) + k(op::DIVU) + k(op::REM) + k(op::REMU);
            acc += g * z * (b(con::D64) * y + b(con::D64 + 1) * (q - A::splat(c.t64m1)));
            if on(UD64) {
                let body = b(con::UD64) * (q * y + r - v(X)) + b(con::UD64 + 1) * (nz * (r + v(D) + one - y));
                acc += (k(op::DIVU) + k(op::REMU)) * body;
            }
            if on(SD64) {
                let body = self.signed_div(
                    [v(X), y, q, r, v(D)],
                    [v(X63), v(Y63), v(Q63), v(R63)],
                    z,
                    v(OV),
                    64,
                    [c.t63, c.t64m1],
                    |i| b(con::SD64 + i),
                );
                acc += (k(op::DIV) + k(op::REM)) * body;
            }
            if on(bit(op::DIV)) {
                acc += k(op::DIV) * b(con::OUT) * (v(W) - q);
            }
            if on(bit(op::DIVU)) {
                acc += k(op::DIVU) * b(con::OUT + 1) * (v(W) - q);
            }
            if on(bit(op::REM)) {
                acc += k(op::REM) * b(con::OUT + 2) * (v(W) - r);
            }
            if on(bit(op::REMU)) {
                acc += k(op::REMU) * b(con::OUT + 3) * (v(W) - r);
            }
        }
        // 32-bit divisions (W forms) on the low halves.
        if on(DW) {
            let (z, y, q, r) = (v(Z), v(YL), v(QL), v(RL));
            let nz = one - z;
            let g = k(op::DIVW) + k(op::DIVUW) + k(op::REMW) + k(op::REMUW);
            acc += g * z * (b(con::DW) * y + b(con::DW + 1) * (q - A::splat(c.t32m1)));
            if on(UDW) {
                let body = b(con::UDW) * (q * y + r - v(XL)) + b(con::UDW + 1) * (nz * (r + v(DL) + one - y));
                acc += (k(op::DIVUW) + k(op::REMUW)) * body;
            }
            if on(SDW) {
                let body = self.signed_div(
                    [v(XL), y, q, r, v(DL)],
                    [v(X31), v(Y31), v(Q31), v(R31)],
                    z,
                    v(OV),
                    32,
                    [c.t31, c.t32m1],
                    |i| b(con::SDW + i),
                );
                acc += (k(op::DIVW) + k(op::REMW)) * body;
            }
            let wl = v(WL);
            if on(bit(op::DIVW)) {
                acc += k(op::DIVW) * b(con::OUT + 4) * (wl - q);
            }
            if on(bit(op::DIVUW)) {
                acc += k(op::DIVUW) * b(con::OUT + 5) * (wl - q);
            }
            if on(bit(op::REMW)) {
                acc += k(op::REMW) * b(con::OUT + 6) * (wl - r);
            }
            if on(bit(op::REMUW)) {
                acc += k(op::REMUW) * b(con::OUT + 7) * (wl - r);
            }
        }
        acc
    }

    /// The six signed-division bodies, batched: words [X, Y, Q, R, D] of width n with sign bits
    /// [x, y, q, r] (bit n − 1), and consts [2^(n−1), 2^n − 1].
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn signed_div<A: Arith>(&self, w: [A; 5], s: [A; 4], z: A, ov: A, n: u32, t: [Fp; 2], b: impl Fn(usize) -> A) -> A {
        let [x, y, q, r, d] = w;
        let [sx, sy, sq, sr] = s;
        let (tn1, tnm1) = (A::splat(t[0]), A::splat(t[1]));
        let one = A::one();
        let xs = x - sx.mul_pow2(n);
        let ys = y - sy.mul_pow2(n);
        let qs = q - sq.mul_pow2(n);
        let rs = r - sr.mul_pow2(n);
        let abs_y = ys - (sy + sy) * ys;
        let abs_r = rs - (sr + sr) * rs;
        b(0) * (qs * ys + rs - xs - ov.mul_pow2(n))
            + b(1) * ((one - z) * (abs_y - abs_r - one - d))
            + b(2) * (sr * (one - sx))
            + b(3) * (sx * (one - sr) * r)
            + b(4) * (ov * (x - tn1))
            + b(5) * (ov * (y - tnm1))
    }
}

impl System for DesignB {
    type Witness<'a> = MRows<'a>;

    fn label(&self) -> Vec<u8> {
        let mut v = b"/design-b/ops=".to_vec();
        v.extend_from_slice(&self.ops.to_le_bytes());
        v
    }

    fn columns(&self) -> &[Column] {
        &self.columns
    }

    fn inputs(&self) -> &[Input] {
        &self.inputs
    }

    fn num_constraints(&self) -> usize {
        self.ncons
    }

    fn degree(&self) -> usize {
        self.degree
    }

    #[inline(always)]
    fn eval<A: Arith>(&self, x: &[A], beta: &[A], mask: u32) -> A {
        self.eval_with(x, beta, mask, true)
    }

    fn reads(&self, mask: u32) -> u64 {
        let live = mask & self.ops as u32;
        (0..op::COUNT).filter(|&o| live >> o & 1 == 1).fold(0, |acc, o| acc | self.op_reads[o as usize])
    }

    fn log_len(&self, w: &MRows<'_>) -> usize {
        let n = w.x.len();
        assert!(n.is_power_of_two(), "row count must be a power of two");
        for len in [w.y.len(), w.w.len(), w.q.len(), w.r.len(), w.d.len(), w.k.len(), w.flags.len()] {
            assert_eq!(len, n, "M-row columns differ in length");
        }
        n.trailing_zeros() as usize
    }

    #[inline(always)]
    fn load(&self, w: &MRows<'_>, j: usize, out: &mut [u128]) -> u32 {
        // Read only the columns the instance uses.
        let r = &self.reads;
        let get = |on: bool, col: &[u64]| if on { col[j] } else { 0 };
        let src = [
            get(r[0], w.x),
            get(r[1], w.y),
            get(r[2], w.w),
            get(r[3], w.q),
            get(r[4], w.r),
            get(r[5], w.d),
            w.k[j] as u64,
            if r[7] { w.flags[j] as u64 } else { 0 },
        ];
        for (o, &(i, sh, mk)) in out.iter_mut().zip(&self.plan) {
            *o = ((src[i] >> sh) & mk) as u128;
        }
        (w.k[j] & self.ops) as u32
    }
}

/// One M row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub x: u64,
    pub y: u64,
    pub w: u64,
    pub q: u64,
    pub r: u64,
    pub d: u64,
    pub k: u16,
    pub flags: u8,
}

impl MRows<'_> {
    #[inline(always)]
    pub fn row(&self, j: usize) -> Row {
        Row { x: self.x[j], y: self.y[j], w: self.w[j], q: self.q[j], r: self.r[j], d: self.d[j], k: self.k[j], flags: self.flags[j] }
    }
}

/// Owned column-major M rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MTable {
    pub x: Vec<u64>,
    pub y: Vec<u64>,
    pub w: Vec<u64>,
    pub q: Vec<u64>,
    pub r: Vec<u64>,
    pub d: Vec<u64>,
    pub k: Vec<u16>,
    pub flags: Vec<u8>,
}

impl MTable {
    pub fn from_rows(rows: &[Row]) -> Self {
        MTable {
            x: rows.iter().map(|r| r.x).collect(),
            y: rows.iter().map(|r| r.y).collect(),
            w: rows.iter().map(|r| r.w).collect(),
            q: rows.iter().map(|r| r.q).collect(),
            r: rows.iter().map(|r| r.r).collect(),
            d: rows.iter().map(|r| r.d).collect(),
            k: rows.iter().map(|r| r.k).collect(),
            flags: rows.iter().map(|r| r.flags).collect(),
        }
    }

    pub fn view(&self) -> MRows<'_> {
        MRows { x: &self.x, y: &self.y, w: &self.w, q: &self.q, r: &self.r, d: &self.d, k: &self.k, flags: &self.flags }
    }

    pub fn set(&mut self, j: usize, row: Row) {
        self.x[j] = row.x;
        self.y[j] = row.y;
        self.w[j] = row.w;
        self.q[j] = row.q;
        self.r[j] = row.r;
        self.d[j] = row.d;
        self.k[j] = row.k;
        self.flags[j] = row.flags;
    }
}

fn sext32(v: u32) -> u64 {
    v as i32 as i64 as u64
}

/// The honest row of op `o` on operands (x, y), or a padding row (`None`: k = 0, x, y kept, and
/// w = Q = R = D = 0, no flags). The prover's witness generation: the RISC-V result in w and the
/// auxiliary words of the constraints (the other product half in Q; quotient Q, remainder R, slack
/// D and the flags for divisions).
pub fn honest_row(o: Option<u32>, x: u64, y: u64) -> Row {
    let Some(o) = o else {
        return Row { x, y, ..Row::default() };
    };
    let mut row = Row { x, y, k: 1 << o, ..Row::default() };
    match o {
        op::MUL | op::MULHU => {
            let p = x as u128 * y as u128;
            let (lo, hi) = (p as u64, (p >> 64) as u64);
            (row.w, row.q) = if o == op::MUL { (lo, hi) } else { (hi, lo) };
        }
        op::MULH | op::MULHSU => {
            let ys = if o == op::MULH { y as i64 as i128 } else { y as i128 };
            let p = (x as i64 as i128) * ys;
            (row.q, row.w) = (p as u64, (p >> 64) as u64);
        }
        op::MULW => {
            let p = (x as u32 as u64) * (y as u32 as u64);
            row.w = sext32(p as u32);
            row.q = p >> 32;
        }
        op::DIVU | op::REMU => {
            match x.checked_div(y) {
                None => (row.q, row.r, row.flags) = (u64::MAX, x, FLAG_Z),
                Some(q) => {
                    (row.q, row.r) = (q, x % y);
                    row.d = y - row.r - 1;
                }
            }
            row.w = if o == op::DIVU { row.q } else { row.r };
        }
        op::DIV | op::REM => {
            let (xs, ys) = (x as i64, y as i64);
            if ys == 0 {
                (row.q, row.r, row.flags) = (u64::MAX, x, FLAG_Z);
            } else if xs == i64::MIN && ys == -1 {
                (row.q, row.r, row.flags) = (x, 0, FLAG_OV);
            } else {
                let (q, r) = (xs / ys, xs % ys);
                (row.q, row.r) = (q as u64, r as u64);
                row.d = ys.unsigned_abs() - r.unsigned_abs() - 1;
            }
            row.w = if o == op::DIV { row.q } else { row.r };
        }
        op::DIVUW | op::REMUW => {
            let (xl, yl) = (x as u32, y as u32);
            let (q, r) = if yl == 0 {
                row.flags = FLAG_Z;
                (u32::MAX, xl)
            } else {
                row.d = (yl - xl % yl - 1) as u64;
                (xl / yl, xl % yl)
            };
            (row.q, row.r) = (q as u64, r as u64);
            row.w = sext32(if o == op::DIVUW { q } else { r });
        }
        _ => {
            // DIVW, REMW
            let (xl, yl) = (x as u32 as i32, y as u32 as i32);
            let (q, r) = if yl == 0 {
                row.flags = FLAG_Z;
                (u32::MAX, xl as u32)
            } else if xl == i32::MIN && yl == -1 {
                row.flags = FLAG_OV;
                (xl as u32, 0)
            } else {
                let (q, r) = (xl / yl, xl % yl);
                row.d = (yl.unsigned_abs() - r.unsigned_abs() - 1) as u64;
                (q as u32, r as u32)
            };
            (row.q, row.r) = (q as u64, r as u64);
            row.w = sext32(if o == op::DIVW { q } else { r });
        }
    }
    row
}
