//! The exact pinning check of SECP256K1_GLVR_ADV (specs/binary-jolt/jolt/J11-inlines.md J11.6), and its honest advice.
//!
//! Jolt's host function (`jolt:jolt-inlines/secp256k1/src/glv.rs` `decompose_scalar`; J2's
//! `inlines::secp256k1::glv_decompose`) stores (sign(k1), |k1| lo, hi, sign(k2), |k2| lo, hi) for k' = k mod n,
//! β_c = div + [2·rem > n] = ⌊(2k'c + n - 1)/(2n)⌋ (c ∈ {A1, B1}), k1 = k' - β1·A1 - β2·A2, k2 = β1·B1 - β2·A1.
//! The check: k is loaded before the template's stores (rs3 may alias rs1); each stored word is copied; k' = k -
//! n·[k >= n]; advice β1, ρ1, β2, ρ2; (2c)·k' + (n - 1) = (2n)·β_c + ρ_c as 8-limb integers with ρ_c < 2n; k1, k2
//! mod 2^320 (exact: every value is below 2^260) equal (-1)^s·m, s ∈ {0, 1}, s = 1 ⇒ m ≠ 0. Cells: words 49..54, k
//! 55..58, temporaries 59..127 (P-I7 keeps them free in Jolt's template, which names only 48).
//!
//! Provenance: ported from `tools/jolt-inlines/jolt-rows/src/glv.rs` , where
//! it is checked against Jolt's tracer and 1,379 alternative decompositions.

use super::{AluOp, Br, CRow, MOp, Reg, Src};

pub const N: [u64; 4] = [0xBFD2_5E8C_D036_4141, 0xBAAE_DCE6_AF48_A03B, 0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFF];
pub const A1: [u64; 2] = [0xE86C_90E4_9284_EB15, 0x3086_D221_A7D4_6BCD];
pub const B1: [u64; 2] = [0x6F54_7FA9_0ABF_E4C3, 0xE443_7ED6_010E_8828];
pub const A2: [u64; 3] = [0x57C1_108D_9D44_CFD8, 0x14CA_50F7_A8E2_F3F6, 1];

/// Cells of the six stored-word copies.
pub const WORDS: [u8; 6] = [49, 50, 51, 52, 53, 54];
/// Cells of k.
pub const K_CELLS: [u8; 4] = [55, 56, 57, 58];
const FIRST_TEMP: u8 = 59;
const END_TEMP: u8 = 128;
/// Advice words the check consumes after the template's six: β1 (3), ρ1 (5), β2 (3), ρ2 (5).
pub const EXTRA_ADVICE: usize = 16;

// ---------------------------------------------------------------------------------------------------------------
// Fixed-width little-endian limb arithmetic (for the honest advice and the constants; public for J4d's tests).
// ---------------------------------------------------------------------------------------------------------------

/// a · b, length len a + len b.
pub fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = out[i + j] as u128 + x as u128 * y as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

/// a + b, length max(len) + 1.
pub fn add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = vec![0u64; n + 1];
    let mut carry = 0u128;
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let t = a.get(i).copied().unwrap_or(0) as u128 + b.get(i).copied().unwrap_or(0) as u128 + carry;
        *o = t as u64;
        carry = t >> 64;
    }
    out[n] = carry as u64;
    out
}

/// a - b for a >= b (len a).
pub fn sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = a.to_vec();
    let mut borrow = 0u64;
    for (i, o) in out.iter_mut().enumerate() {
        let (d1, b1) = o.overflowing_sub(b.get(i).copied().unwrap_or(0));
        let (d2, b2) = d1.overflowing_sub(borrow);
        *o = d2;
        borrow = (b1 || b2) as u64;
    }
    out
}

/// a >= b.
pub fn ge(a: &[u64], b: &[u64]) -> bool {
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
        if x != y {
            return x > y;
        }
    }
    true
}

/// (⌊a / d⌋, a mod d) by binary long division.
pub fn divrem(a: &[u64], d: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let bits = a.len() * 64;
    let mut q = vec![0u64; a.len()];
    let mut r = vec![0u64; d.len() + 1];
    for i in (0..bits).rev() {
        // r = 2r + bit_i(a)
        let mut carry = (a[i / 64] >> (i % 64)) & 1;
        for limb in r.iter_mut() {
            let next = *limb >> 63;
            *limb = *limb << 1 | carry;
            carry = next;
        }
        if ge(&r, d) {
            r = sub(&r, d);
            q[i / 64] |= 1 << (i % 64);
        }
    }
    (q, r)
}

/// The low n limbs of v (zero-padded).
pub fn limbs(v: &[u64], n: usize) -> Vec<u64> {
    (0..n).map(|i| v.get(i).copied().unwrap_or(0)).collect()
}

/// The check's honest advice for the scalar k (the four words at rs1): β1 (3 limbs), ρ1 (5), β2 (3), ρ2 (5).
pub fn advice(k: [u64; 4]) -> [u64; EXTRA_ADVICE] {
    let kp = if ge(&k, &N) { sub(&k, &N) } else { k.to_vec() };
    let two_n = add(&N, &N);
    let n_minus_1 = sub(&N, &[1]);
    let mut out = [0u64; EXTRA_ADVICE];
    for (j, c) in [&A1[..], &B1[..]].into_iter().enumerate() {
        let two_c = add(c, c);
        let num = add(&mul(&kp, &two_c), &n_minus_1);
        let (beta, rho) = divrem(&num, &two_n);
        out[8 * j..8 * j + 3].copy_from_slice(&limbs(&beta, 3));
        out[8 * j + 3..8 * j + 8].copy_from_slice(&limbs(&rho, 5));
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// The rows.
// ---------------------------------------------------------------------------------------------------------------

/// The rows that load k from rs1, before the template's stores.
pub fn load_k_rows() -> Vec<CRow> {
    (0..4).map(|i| CRow::Load { bytes: 8, rd: Reg::X(K_CELLS[i]), base: Reg::Rs1, off: 8 * i as u64 }).collect()
}

/// After the template's i-th store `SD rs3, r, 8i`: copy r into WORDS[i].
pub fn copy_word(i: usize, r: Option<Reg>) -> Result<Vec<CRow>, String> {
    match (WORDS.get(i), r) {
        (Some(&w), Some(r)) => Ok(vec![CRow::Alu { op: AluOp::Add, rd: Reg::X(w), rs1: r, src: Src::Imm(0) }]),
        _ => Err(format!("store {i}")),
    }
}

/// A limb operand: a cell or the constant 0.
#[derive(Clone, Copy)]
enum L {
    Cell(u8),
    Zero,
}

/// A row builder with a cell allocator over FIRST_TEMP..END_TEMP (released to a mark).
struct Asm {
    rows: Vec<CRow>,
    next: u8,
}

impl Asm {
    fn cell(&mut self) -> u8 {
        assert!(self.next < END_TEMP, "GLV check: out of cells");
        let c = self.next;
        self.next += 1;
        c
    }
    fn mark(&self) -> u8 {
        self.next
    }
    fn release(&mut self, m: u8) {
        self.next = m;
    }
    fn alu(&mut self, op: AluOp, rd: u8, rs1: u8, src: Src) {
        self.rows.push(CRow::Alu { op, rd: Reg::X(rd), rs1: Reg::X(rs1), src });
    }
    fn reg(c: u8) -> Src {
        Src::Reg(Reg::X(c))
    }
    fn consts(&mut self, v: &[u64]) -> Vec<L> {
        v.iter()
            .map(|&x| {
                if x == 0 {
                    L::Zero
                } else {
                    let c = self.cell();
                    self.rows.push(CRow::Imm { rd: Reg::X(c), value: x });
                    L::Cell(c)
                }
            })
            .collect()
    }
    fn cells(v: &[u8]) -> Vec<L> {
        v.iter().map(|&c| L::Cell(c)).collect()
    }
    fn assert_zero(&mut self, a: u8) {
        self.rows.push(CRow::Assert { br: Br::Ne, a: Reg::X(a), b: Src::Reg(Reg::X(0)) });
    }
    fn assert_nonzero(&mut self, a: u8) {
        self.rows.push(CRow::Assert { br: Br::Eq, a: Reg::X(a), b: Src::Reg(Reg::X(0)) });
    }

    /// Σ a_i·b_j·2^(64(i+j)) + Σ adds, column by column, truncated to `out` limbs (exact when the value fits): each
    /// column's sum is kept in one cell and its wraps are counted (SLTU) into the next column's carry.
    fn mul_cols(&mut self, a: &[L], b: &[L], adds: &[&[L]], out: usize) -> Vec<u8> {
        let (t, ov) = (self.cell(), self.cell());
        let cnt = [self.cell(), self.cell()];
        let mut result = Vec::with_capacity(out);
        let mut carry: Option<u8> = None;
        for k in 0..out {
            let mut terms: Vec<(u8, u8, u8)> = Vec::new();
            for (i, ai) in a.iter().enumerate() {
                for (j, bj) in b.iter().enumerate() {
                    if let (L::Cell(x), L::Cell(y)) = (ai, bj) {
                        if i + j == k {
                            terms.push((0, *x, *y));
                        }
                        if i + j + 1 == k {
                            terms.push((1, *x, *y));
                        }
                    }
                }
            }
            for add in adds {
                if let Some(L::Cell(x)) = add.get(k) {
                    terms.push((2, *x, 0));
                }
            }
            let acc = self.cell();
            let mut acc_set = false;
            if let Some(c) = carry {
                self.alu(AluOp::Add, acc, c, Src::Imm(0));
                acc_set = true;
            }
            let cur = cnt[k % 2];
            let mut counted = false;
            for (kind, x, y) in terms {
                let src = match kind {
                    0 => {
                        self.rows.push(CRow::Mul { op: MOp::Mul, rd: Reg::X(t), rs1: Reg::X(x), rs2: Reg::X(y) });
                        t
                    }
                    1 => {
                        self.rows.push(CRow::Mul { op: MOp::Mulhu, rd: Reg::X(t), rs1: Reg::X(x), rs2: Reg::X(y) });
                        t
                    }
                    _ => x,
                };
                if !acc_set {
                    self.alu(AluOp::Add, acc, src, Src::Imm(0));
                    acc_set = true;
                    continue;
                }
                self.alu(AluOp::Add, acc, acc, Self::reg(src));
                self.alu(AluOp::Sltu, ov, acc, Self::reg(src));
                if counted {
                    self.alu(AluOp::Add, cur, cur, Self::reg(ov));
                } else {
                    self.alu(AluOp::Add, cur, ov, Src::Imm(0));
                    counted = true;
                }
            }
            if !acc_set {
                self.alu(AluOp::Add, acc, 0, Src::Imm(0));
            }
            result.push(acc);
            carry = counted.then_some(cur);
        }
        result
    }

    /// Assert x = y limb by limb.
    fn assert_eq_limbs(&mut self, x: &[u8], y: &[u8]) {
        let m = self.mark();
        let (acc, t) = (self.cell(), self.cell());
        self.alu(AluOp::Xor, acc, x[0], Self::reg(y[0]));
        for i in 1..x.len() {
            self.alu(AluOp::Xor, t, x[i], Self::reg(y[i]));
            self.alu(AluOp::Or, acc, acc, Self::reg(t));
        }
        self.assert_zero(acc);
        self.release(m);
    }

    /// bw = [x < M] (borrow chain, high limb decides), no assertion.
    fn lt_const(&mut self, x: &[u8], m: &[u64]) -> u8 {
        let bw = self.cell();
        let mk = self.mark();
        let (lt, eq) = (self.cell(), self.cell());
        self.alu(AluOp::Sltu, bw, x[0], Src::Imm(m[0]));
        for i in 1..x.len() {
            self.alu(AluOp::Sltu, lt, x[i], Src::Imm(m[i]));
            self.alu(AluOp::Xor, eq, x[i], Src::Imm(m[i]));
            self.alu(AluOp::Sltu, eq, eq, Src::Imm(1));
            self.alu(AluOp::And, eq, eq, Self::reg(bw));
            self.alu(AluOp::Or, bw, lt, Self::reg(eq));
        }
        self.release(mk);
        bw
    }

    /// x - y mod 2^(64·len), limbs (y zero-extended).
    fn sub_limbs(&mut self, x: &[u8], y: &[L]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut borrow: Option<u8> = None;
        let (b1, b2) = (self.cell(), self.cell());
        for i in 0..x.len() {
            let d = self.cell();
            match y.get(i).copied().unwrap_or(L::Zero) {
                L::Cell(yi) => {
                    self.alu(AluOp::Sub, d, x[i], Self::reg(yi));
                    self.alu(AluOp::Sltu, b1, x[i], Self::reg(yi));
                }
                L::Zero => {
                    self.alu(AluOp::Add, d, x[i], Src::Imm(0));
                    self.alu(AluOp::Add, b1, 0, Src::Imm(0));
                }
            }
            if let Some(b) = borrow {
                self.alu(AluOp::Sltu, b2, d, Self::reg(b));
                self.alu(AluOp::Sub, d, d, Self::reg(b));
                self.alu(AluOp::Or, b, b1, Self::reg(b2));
            } else {
                let b = self.cell();
                self.alu(AluOp::Add, b, b1, Src::Imm(0));
                borrow = Some(b);
            }
            out.push(d);
        }
        out
    }
}

/// The check rows (after the template's rows and copies).
pub fn check_rows() -> Vec<CRow> {
    let mut a = Asm { rows: Vec::new(), next: FIRST_TEMP };
    let k = K_CELLS;
    // k' = k - n·[k >= n].
    let kp: Vec<u8> = (0..4).map(|_| a.cell()).collect();
    let m = a.mark();
    let bw = a.lt_const(&k, &N);
    let mask = a.cell();
    a.alu(AluOp::Add, mask, bw, Src::Imm(u64::MAX)); // bw - 1: all ones iff k >= n
    let nm: Vec<L> = (0..4)
        .map(|i| {
            let c = a.cell();
            a.alu(AluOp::And, c, mask, Src::Imm(N[i]));
            L::Cell(c)
        })
        .collect();
    let d = a.sub_limbs(&k, &nm);
    for i in 0..4 {
        a.alu(AluOp::Add, kp[i], d[i], Src::Imm(0));
    }
    a.release(m);
    // Advice β1, ρ1, β2, ρ2.
    let adv = |a: &mut Asm, n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                let c = a.cell();
                a.rows.push(CRow::Advice { rd: Reg::X(c) });
                c
            })
            .collect()
    };
    let beta1 = adv(&mut a, 3);
    let rho1 = adv(&mut a, 5);
    let beta2 = adv(&mut a, 3);
    let rho2 = adv(&mut a, 5);
    let two_n = limbs(&add(&N, &N), 5);
    let n_minus_1 = limbs(&sub(&N, &[1]), 4);
    for (c, beta, rho) in [(&A1[..], &beta1, &rho1), (&B1[..], &beta2, &rho2)] {
        let m = a.mark();
        let two_c = limbs(&add(c, c), 3);
        let cc = a.consts(&two_c);
        let nn = a.consts(&n_minus_1);
        let lhs = a.mul_cols(&Asm::cells(&kp), &cc, &[&nn], 8);
        let tn = a.consts(&two_n);
        let rh = Asm::cells(rho);
        let rhs = a.mul_cols(&Asm::cells(beta), &tn, &[&rh], 8);
        a.assert_eq_limbs(&lhs, &rhs);
        let in_range = a.lt_const(rho, &two_n);
        a.assert_nonzero(in_range);
        a.release(m);
    }
    // k1 = k' - β1·A1 - β2·A2, k2 = β1·B1 - β2·A1 (mod 2^320) against the stored sign / magnitude words.
    let w = WORDS;
    for (which, (s, mlo, mhi)) in [(0, (w[0], w[1], w[2])), (1, (w[3], w[4], w[5]))] {
        let m = a.mark();
        let value: Vec<u8> = (0..5).map(|_| a.cell()).collect();
        let mv = a.mark();
        let v: Vec<u8> = if which == 0 {
            let c1 = a.consts(&A1);
            let p = a.mul_cols(&Asm::cells(&beta1), &c1, &[], 5);
            let c2 = a.consts(&A2);
            let q = a.mul_cols(&Asm::cells(&beta2), &c2, &[], 5);
            let mut kp5 = kp.clone();
            let z = a.cell();
            a.alu(AluOp::Add, z, 0, Src::Imm(0));
            kp5.push(z);
            let d = a.sub_limbs(&kp5, &Asm::cells(&p));
            a.sub_limbs(&d, &Asm::cells(&q))
        } else {
            let c1 = a.consts(&B1);
            let p = a.mul_cols(&Asm::cells(&beta1), &c1, &[], 5);
            let c2 = a.consts(&A1);
            let q = a.mul_cols(&Asm::cells(&beta2), &c2, &[], 5);
            a.sub_limbs(&p, &Asm::cells(&q))
        };
        for i in 0..5 {
            a.alu(AluOp::Add, value[i], v[i], Src::Imm(0));
        }
        a.release(mv);
        // s ∈ {0, 1}; s = 1 ⇒ magnitude ≠ 0.
        a.rows.push(CRow::Assert { br: Br::Geu, a: Reg::X(s), b: Src::Imm(2) });
        let (t, u) = (a.cell(), a.cell());
        a.alu(AluOp::Or, t, mlo, Asm::reg(mhi));
        a.alu(AluOp::Xor, u, s, Src::Imm(1));
        a.alu(AluOp::Or, t, t, Asm::reg(u));
        a.assert_nonzero(t);
        // expected = (-1)^s · m (mod 2^320) = (m ^ mask) + s with mask = -s, computed as e - (-s).
        let mask = a.cell();
        a.alu(AluOp::Sub, mask, 0, Asm::reg(s));
        let e: Vec<u8> = [mlo, mhi, 0, 0, 0]
            .iter()
            .map(|&x| {
                let c = a.cell();
                if x == 0 {
                    a.alu(AluOp::Add, c, mask, Src::Imm(0));
                } else {
                    a.alu(AluOp::Xor, c, x, Asm::reg(mask));
                }
                c
            })
            .collect();
        let neg_s: Vec<L> = (0..5).map(|_| L::Cell(mask)).collect();
        let expected = a.sub_limbs(&e, &neg_s);
        a.assert_eq_limbs(&value, &expected);
        a.release(m);
    }
    a.rows
}
