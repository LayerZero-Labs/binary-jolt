// SPDX-License-Identifier: MIT OR Apache-2.0
//! Design A (study §3.2): the zerocheck replaces IntMul on the existing M-table words a, b, lo, hi
//! (DL-M2 / DL-M1, rv64m.md M5), with the relation of every row
//!
//! ```text
//!   c_0 = A·B − L = 0           A = Σ 2^f a_f,  B = Σ 2^f b_f,  L = Σ 2^f lo_f + Σ 2^(64+f) hi_f
//!   c_1 = a_0·b_0 − lo_0 = 0    (parity)
//! ```
//!
//! Inputs (in order): A, B, L, a_0, b_0, lo_0. Degree 2 (3 with eq). There are no guards: padding
//! rows hold a = b = lo = hi = 0 (M5, "Padding rows").
//!
//! **Exactness mod p.** With bit-valued words, h = A·B − L ∈ [−(2^128 − 1), (2^64 − 1)^2]. The only
//! nonzero multiple of p in that range is −p (p > (2^64 − 1)^2 and 2p > 2^128). h = −p means
//! L = A·B + p; p is odd, so lo_0 = a_0·b_0 ⊕ 1 and c_1 = ±1 ≠ 0. Hence c_0 ≡ c_1 ≡ 0 (mod p)
//! implies c_0 = c_1 = 0 over Z (study §4.2).

use super::{Arith, Column, Input, System};

/// Column indices.
pub const COL_A: usize = 0;
pub const COL_B: usize = 1;
pub const COL_LO: usize = 2;
pub const COL_HI: usize = 3;

/// Input indices.
pub const IN_A: usize = 0;
pub const IN_B: usize = 1;
pub const IN_L: usize = 2;
pub const IN_A0: usize = 3;
pub const IN_B0: usize = 4;
pub const IN_LO0: usize = 5;

/// The witness: the four word columns, one entry per row (2^ℓ rows).
#[derive(Clone, Copy, Debug)]
pub struct Words<'a> {
    pub a: &'a [u64],
    pub b: &'a [u64],
    pub lo: &'a [u64],
    pub hi: &'a [u64],
}

#[derive(Clone, Debug)]
pub struct DesignA {
    columns: Vec<Column>,
    inputs: Vec<Input>,
}

impl Default for DesignA {
    fn default() -> Self {
        Self::new()
    }
}

impl DesignA {
    pub fn new() -> Self {
        let columns = vec![
            Column { name: "a", width: 64 },
            Column { name: "b", width: 64 },
            Column { name: "lo", width: 64 },
            Column { name: "hi", width: 64 },
        ];
        let mut l = Input::word("L", COL_LO, 0, 64, 0);
        l.terms.extend(Input::word("", COL_HI, 0, 64, 64).terms);
        let inputs = vec![
            Input::word("A", COL_A, 0, 64, 0),
            Input::word("B", COL_B, 0, 64, 0),
            l,
            Input::bit("a0", COL_A, 0),
            Input::bit("b0", COL_B, 0),
            Input::bit("lo0", COL_LO, 0),
        ];
        DesignA { columns, inputs }
    }
}

impl System for DesignA {
    type Witness<'a> = Words<'a>;

    fn label(&self) -> Vec<u8> {
        b"/design-a".to_vec()
    }

    fn columns(&self) -> &[Column] {
        &self.columns
    }

    fn inputs(&self) -> &[Input] {
        &self.inputs
    }

    fn num_constraints(&self) -> usize {
        2
    }

    fn degree(&self) -> usize {
        2
    }

    #[inline(always)]
    fn eval<A: Arith>(&self, x: &[A], beta: &[A], _mask: u32) -> A {
        let c0 = x[IN_A] * x[IN_B] - x[IN_L];
        c0 + beta[1] * (x[IN_A0] * x[IN_B0] - x[IN_LO0])
    }

    fn log_len(&self, w: &Words<'_>) -> usize {
        let n = w.a.len();
        assert!(n.is_power_of_two(), "row count must be a power of two");
        assert!(w.b.len() == n && w.lo.len() == n && w.hi.len() == n, "word columns differ in length");
        n.trailing_zeros() as usize
    }

    #[inline(always)]
    fn load(&self, w: &Words<'_>, j: usize, out: &mut [u128]) -> u32 {
        let (a, b, lo, hi) = (w.a[j], w.b[j], w.lo[j], w.hi[j]);
        out[IN_A] = a as u128;
        out[IN_B] = b as u128;
        out[IN_L] = lo as u128 | (hi as u128) << 64;
        out[IN_A0] = (a & 1) as u128;
        out[IN_B0] = (b & 1) as u128;
        out[IN_LO0] = (lo & 1) as u128;
        1
    }

    fn guarded(&self) -> bool {
        false
    }
}
