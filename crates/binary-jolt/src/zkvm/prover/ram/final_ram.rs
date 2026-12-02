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
use crate::zkvm::statement::JoltStatement;
use crate::subprotocols::twist::WordFold;
use crate::zkvm::prover::params::Refusal;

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
    /// J6.4's block for the window and the statement's outputs and panic bit. Refused (J14 S4) when the outputs,
    /// trailing zero bytes removed as the statement digest and `check_proof` take them (J4.3 item 4), are longer than
    /// the output region s_out = 8·(k_pan - k_out). Trailing zeros change no expected word.
    pub fn new(w: &Window, s: &JoltStatement) -> Result<OutputBlock, Refusal> {
        let s_out = 8 * (w.k_pan - w.k_out);
        let outputs = s.trimmed_outputs();
        if outputs.len() as u64 > s_out {
            return Err(Refusal { row: "S4", why: format!("{} output bytes exceed s_out = {s_out}", outputs.len()) });
        }
        let mut expected = le_words(outputs);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::jolt_eei::layout::{Layout, MemConfig};
    use crate::zkvm::prover::RAM_START;

    fn window(input: u64, output: u64, l: u32) -> Window {
        let c = MemConfig {
            max_input_size: input,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: output,
            stack_size: 64,
            heap_size: 64,
            program_size: 0x100,
        };
        Window::new(&Layout::new(&c).unwrap(), (RAM_START, RAM_START + 0x100), l).unwrap()
    }

    fn statement(outputs: Vec<u8>, panic: bool) -> JoltStatement {
        JoltStatement { inputs: vec![], outputs, panic, trusted_advice: None, d_u: None }
    }

    #[test]
    fn block_and_expected_words() {
        // io block: 8 input bytes, 40 output bytes, panic, termination: 8 words from io_start, v = 3, c = 0.
        let w = window(8, 40, 17);
        assert_eq!((w.k_in, w.k_out, w.k_pan, w.k_ioend), (0, 1, 6, 8));
        let b = OutputBlock::new(&w, &statement(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], false)).unwrap();
        assert_eq!((b.v, b.c), (3, 0));
        assert_eq!(b.expected, vec![0x0807_0605_0403_0201, 9, 0, 0, 0, 0, 1]);
        let b = OutputBlock::new(&w, &statement(vec![], true)).unwrap();
        assert_eq!(b.expected, vec![0, 0, 0, 0, 0, 1, 0]);
        let long = OutputBlock::new(&w, &statement(vec![1; 41], false));
        assert_eq!(long.unwrap_err().row, "S4");
        // Trailing zero bytes carry nothing (J4.3 item 4): 41 bytes that trim to 1 fit, with [7]'s block; the
        // statement digest and `check_proof` see the same bytes (the block refused them before).
        let mut padded = vec![0u8; 41];
        padded[0] = 7;
        assert_eq!(OutputBlock::new(&w, &statement(padded, false)).unwrap(), OutputBlock::new(&w, &statement(vec![7], false)).unwrap());
    }
}
