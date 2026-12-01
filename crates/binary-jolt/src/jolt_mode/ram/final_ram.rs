//! The final-RAM I/O check's block B_o (J6.4): v, c, the expected words E on W_o (outputs, panic word
//! p, termination word 1 - p) and D~(r_f, r_o).
//!
//! W_o = [k_out, k_ioend) is the s_out/8 output words, the panic word and the termination word. v is the least
//! integer with k_out >> v = (k_ioend - 1) >> v and c = k_out >> v, so the aligned block B_o = {k : k[v..L) = c} of
//! 2^v words contains W_o. D(k_lo, o) is bit o of E(k_lo ‖ c) on W_o and 0 elsewhere in B_o; its MLE is
//! D~(r_f, r_o) = Σ_{k ∈ W_o} eq(r_f, k mod 2^v)·fold_{r_o}(E(k)), O((s_out/8 + 2)·(v + 8)) operations.

use super::window::Window;
use super::{eq_run, le_words};
use crate::protocol::{zero, K};
use crate::statement_jolt::JoltStatement;
use crate::twist::WordFold;
use crate::jolt_mode::params::Refusal;

/// B_o = {k : k[v..L) = c} and E on W_o = [k_out, k_ioend).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputBlock {
    pub v: u32,
    pub c: u64,
    /// k_out: W_o starts at window index k_out = c·2^v + (k_out mod 2^v).
    pub k_out: u64,
    /// E(k) for k in W_o, from k_out: the outputs zero-padded to s_out, then p and 1 - p.
    pub expected: Vec<u64>,
}

impl OutputBlock {
    /// J6.4's block for the window and the statement's outputs and panic bit. Refused (J14 S4) when the outputs
    /// are longer than the output region s_out = 8·(k_pan - k_out).
    pub fn new(w: &Window, s: &JoltStatement) -> Result<OutputBlock, Refusal> {
        let s_out = 8 * (w.k_pan - w.k_out);
        if s.outputs.len() as u64 > s_out {
            return Err(Refusal { row: "S4", why: format!("{} output bytes exceed s_out = {s_out}", s.outputs.len()) });
        }
        let mut expected = le_words(&s.outputs);
        expected.resize((w.k_pan - w.k_out) as usize, 0);
        expected.extend([s.panic as u64, !s.panic as u64]);
        debug_assert_eq!(w.k_out + expected.len() as u64, w.k_ioend);
        let x = w.k_out ^ (w.k_ioend - 1);
        let v = if x == 0 { 0 } else { u64::BITS - x.leading_zeros() };
        let c = w.k_out >> v;
        // The io block is an aligned block of 2^w words below k_ram, so B_o lies inside it (v <= w <= L).
        debug_assert!((c + 1) << v <= w.k_ram && v <= w.l);
        Ok(OutputBlock { v, c, k_out: w.k_out, expected })
    }

    /// The point of RA's final-RAM claim: (r_f ‖ c) in K^L, c's bits as field constants.
    pub fn point(&self, r_f: &[K], l: u32) -> Vec<K> {
        assert_eq!(r_f.len(), self.v as usize);
        let hi = (self.v..l).map(|i| K::from_raw(((self.c >> (i - self.v)) & 1) as u128));
        r_f.iter().copied().chain(hi).collect()
    }

    /// D~(r_f, r_o), r_f in K^v, r_o in K^6.
    pub fn d_mle(&self, r_f: &[K], r_o: &[K]) -> K {
        assert_eq!(r_f.len(), self.v as usize);
        let fold = WordFold::at(r_o);
        let lo = self.k_out - (self.c << self.v);
        eq_run(r_f, lo, self.expected.len()).iter().zip(&self.expected).fold(zero(), |acc, (&e, &word)| acc + e * fold.fold(word))
    }
}
