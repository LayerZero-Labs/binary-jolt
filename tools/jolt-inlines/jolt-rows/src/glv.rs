//! The pinning check for SECP256K1_GLVR_ADV (J11.6): binary-jolt rows that make the
//! inline's six stored words exactly the tracer's, `glv::decompose_scalar` of k mod n
//! (`jolt:jolt-inlines/secp256k1/src/glv.rs`; J2 `inlines::secp256k1::glv_decompose`).
//!
//! With k' = k mod n, β_c = round(k'·c / n) (Jolt: div + [2·rem > n]) = ⌊(2k'c + n - 1) / (2n)⌋ for c = A1, B1,
//! k1 = k' - β1·A1 - β2·A2 and k2 = β1·B1 - β2·A1, the six words are (sign(k1), |k1| low, high, sign(k2), |k2| low,
//! high), sign 1 iff negative. The check takes β1, β2 and the remainders ρ_c = 2k'c + n - 1 - 2n·β_c as advice and
//! verifies: 2k'c + (n - 1) = (2n)·β_c + ρ_c as integers (8 limbs) with ρ_c < 2n, which pins β_c; then
//! k1 ≡ (-1)^s1·m1 and k2 ≡ (-1)^s2·m2 (mod 2^320, exact since every value is below 2^260), s_i ∈ {0, 1}, and
//! s_i = 1 ⇒ m_i ≠ 0 (Jolt's zero has sign 0). It loads k from rs1 before the template's stores, so an invalid rs1
//! is unsatisfiable, as the tracer's advice builder panics there, and rs3 = rs1 reads the input, as the tracer does.

use num_bigint::BigUint;

use crate::translate::{AluOp, Br, MOp, MRow, Src};

pub const N: [u64; 4] = [0xBFD2_5E8C_D036_4141, 0xBAAE_DCE6_AF48_A03B, 0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFF];
pub const A1: [u64; 2] = [0xE86C_90E4_9284_EB15, 0x3086_D221_A7D4_6BCD];
pub const B1: [u64; 2] = [0x6F54_7FA9_0ABF_E4C3, 0xE443_7ED6_010E_8828];
pub const A2: [u64; 3] = [0x57C1_108D_9D44_CFD8, 0x14CA_50F7_A8E2_F3F6, 1];

pub fn big(l: &[u64]) -> BigUint {
    let mut v = BigUint::from(0u8);
    for k in (0..l.len()).rev() {
        v = (v << 64) + l[k];
    }
    v
}

fn limbs_n(v: &BigUint, n: usize) -> Vec<u64> {
    let d = v.to_u64_digits();
    (0..n).map(|i| d.get(i).copied().unwrap_or(0)).collect()
}

/// A row builder with a cell allocator (cells `lo..hi`, released to a mark).
pub struct Asm {
    pub rows: Vec<MRow>,
    next: u8,
    hi: u8,
    pub max_used: u8,
}

/// A limb operand: a cell, or the constant 0 (no cell).
#[derive(Clone, Copy)]
enum L {
    Cell(u8),
    Zero,
}

impl Asm {
    pub fn new(lo: u8, hi: u8) -> Asm {
        Asm { rows: Vec::new(), next: lo, hi, max_used: lo }
    }
    fn cell(&mut self) -> u8 {
        assert!(self.next < self.hi, "GLV check: out of cells");
        let c = self.next;
        self.next += 1;
        self.max_used = self.max_used.max(self.next);
        c
    }
    fn mark(&self) -> u8 {
        self.next
    }
    fn release(&mut self, m: u8) {
        self.next = m;
    }
    fn alu(&mut self, op: AluOp, rd: u8, rs1: u8, src: Src) {
        self.rows.push(MRow::Alu { op, rd, rs1, src });
    }
    fn imm(&mut self, value: u64) -> u8 {
        let c = self.cell();
        self.rows.push(MRow::Imm { rd: c, value });
        c
    }
    fn consts(&mut self, v: &[u64]) -> Vec<L> {
        v.iter().map(|&x| if x == 0 { L::Zero } else { L::Cell(self.imm(x)) }).collect()
    }
    fn cells(v: &[u8]) -> Vec<L> {
        v.iter().map(|&c| L::Cell(c)).collect()
    }
    fn assert_zero(&mut self, a: u8) {
        self.rows.push(MRow::Assert { br: Br::Ne, a, b: Src::Reg(0) });
    }
    fn assert_nonzero(&mut self, a: u8) {
        self.rows.push(MRow::Assert { br: Br::Eq, a, b: Src::Reg(0) });
    }

    /// Σ a_i·b_j·2^(64(i+j)) + Σ adds, column by column, truncated to `out` limbs (exact when the value fits). Each
    /// column's sum is kept in one cell and its wraps are counted (SLTU) into the next column's carry.
    fn mul_cols(&mut self, a: &[L], b: &[L], adds: &[&[L]], out: usize) -> Vec<u8> {
        let (t, ov) = (self.cell(), self.cell());
        let cnt = [self.cell(), self.cell()];
        let mut result = Vec::with_capacity(out);
        let mut carry: Option<u8> = None;
        for k in 0..out {
            // Terms of column k: lo(a_i·b_j) for i + j = k, hi(a_i·b_j) for i + j + 1 = k, adds[k].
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
                        self.rows.push(MRow::Mul { op: MOp::Mul, rd: t, rs1: x, rs2: y });
                        t
                    }
                    1 => {
                        self.rows.push(MRow::Mul { op: MOp::Mulhu, rd: t, rs1: x, rs2: y });
                        t
                    }
                    _ => x,
                };
                if !acc_set {
                    self.alu(AluOp::Add, acc, src, Src::Imm(0));
                    acc_set = true;
                    continue;
                }
                self.alu(AluOp::Add, acc, acc, Src::Reg(src));
                self.alu(AluOp::Sltu, ov, acc, Src::Reg(src));
                if counted {
                    self.alu(AluOp::Add, cur, cur, Src::Reg(ov));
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
        let acc = self.cell();
        let t = self.cell();
        self.alu(AluOp::Xor, acc, x[0], Src::Reg(y[0]));
        for i in 1..x.len() {
            self.alu(AluOp::Xor, t, x[i], Src::Reg(y[i]));
            self.alu(AluOp::Or, acc, acc, Src::Reg(t));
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
            self.alu(AluOp::And, eq, eq, Src::Reg(bw));
            self.alu(AluOp::Or, bw, lt, Src::Reg(eq));
        }
        self.release(mk);
        bw
    }

    /// x - y mod 2^(64·len), limbs (y may be shorter, zero-extended).
    fn sub_limbs(&mut self, x: &[u8], y: &[L]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut borrow: Option<u8> = None;
        let (b1, b2) = (self.cell(), self.cell());
        for i in 0..x.len() {
            let d = self.cell();
            match y.get(i).copied().unwrap_or(L::Zero) {
                L::Cell(yi) => {
                    self.alu(AluOp::Sub, d, x[i], Src::Reg(yi));
                    self.alu(AluOp::Sltu, b1, x[i], Src::Reg(yi));
                }
                L::Zero => {
                    self.alu(AluOp::Add, d, x[i], Src::Imm(0));
                    self.alu(AluOp::Add, b1, 0, Src::Imm(0));
                }
            }
            if let Some(b) = borrow {
                self.alu(AluOp::Sltu, b2, d, Src::Reg(b));
                self.alu(AluOp::Sub, d, d, Src::Reg(b));
                self.alu(AluOp::Or, b, b1, Src::Reg(b2));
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

/// The check rows. `k_base` holds the pointer to k (the inline's rs1); `words` are the cells holding the six stored
/// words (copies made right after the template's stores). Returns the rows; advice order: β1 (3), ρ1 (5), β2 (3),
/// ρ2 (5).
/// The rows that load k (placed before the template's stores, which may overwrite it when rs3 aliases rs1, J11.2).
pub fn load_k_rows(k_base: u8, cells: [u8; 4]) -> Vec<MRow> {
    (0..4).map(|i| MRow::Load { bytes: 8, rd: cells[i], base: k_base, off: 8 * i as u64 }).collect()
}

pub fn check_rows(k: [u8; 4], words: [u8; 6], lo: u8, hi: u8) -> (Vec<MRow>, u8) {
    let mut a = Asm::new(lo, hi);
    // k' = k - n·[k >= n], into four cells kept for the whole check; the temporaries above them are released.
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
                a.rows.push(MRow::Advice { rd: c });
                c
            })
            .collect()
    };
    let beta1 = adv(&mut a, 3);
    let rho1 = adv(&mut a, 5);
    let beta2 = adv(&mut a, 3);
    let rho2 = adv(&mut a, 5);
    let two_n = limbs_n(&(big(&N) * 2u8), 5);
    let n_minus_1 = limbs_n(&(big(&N) - 1u8), 4);
    for (c, beta, rho) in [(&A1[..], &beta1, &rho1), (&B1[..], &beta2, &rho2)] {
        let m = a.mark();
        let two_c = limbs_n(&(big(c) * 2u8), 3);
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
    // k1 = k' - β1·A1 - β2·A2, k2 = β1·B1 - β2·A1 (mod 2^320), against the stored sign / magnitude words.
    for (which, (s, mlo, mhi)) in [(0, (words[0], words[1], words[2])), (1, (words[3], words[4], words[5]))] {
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
        a.rows.push(MRow::Assert { br: Br::Geu, a: s, b: Src::Imm(2) });
        let t = a.cell();
        let u = a.cell();
        a.alu(AluOp::Or, t, mlo, Src::Reg(mhi));
        a.alu(AluOp::Xor, u, s, Src::Imm(1));
        a.alu(AluOp::Or, t, t, Src::Reg(u));
        a.assert_nonzero(t);
        // expected = (-1)^s · m (mod 2^320) = (m ^ mask) + s with mask = -s.
        let mask = a.cell();
        a.alu(AluOp::Sub, mask, 0, Src::Reg(s));
        let e: Vec<u8> = [mlo, mhi, 0, 0, 0]
            .iter()
            .map(|&x| {
                let c = a.cell();
                if x == 0 {
                    a.alu(AluOp::Add, c, mask, Src::Imm(0));
                } else {
                    a.alu(AluOp::Xor, c, x, Src::Reg(mask));
                }
                c
            })
            .collect();
        // e + s with carry: neg = 0 - (-(e + s)) computed as e - (0 - s) = e - mask... use sub of the 5-limb
        // two's-complement value -s, i.e. mask in every limb.
        let neg_s: Vec<L> = (0..5).map(|_| L::Cell(mask)).collect();
        let expected = a.sub_limbs(&e, &neg_s);
        a.assert_eq_limbs(&value, &expected);
        a.release(m);
    }
    let max = a.max_used;
    (a.rows, max)
}

/// The honest extra advice for k (J2's `glv_decompose` internals): β1, ρ1, β2, ρ2.
pub fn honest_extra(k: &[u64; 4]) -> Vec<u64> {
    let n = big(&N);
    let kp = big(k) % &n;
    let mut out = Vec::new();
    for c in [&A1[..], &B1[..]] {
        let num = (&kp * big(c)) * 2u8 + &n - 1u8;
        let den = &n * 2u8;
        let (beta, rho) = (&num / &den, &num % &den);
        out.extend(limbs_n(&beta, 3));
        out.extend(limbs_n(&rho, 5));
    }
    out
}

