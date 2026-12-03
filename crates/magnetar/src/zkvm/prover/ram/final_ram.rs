//! Public output words, their bit evaluation, and the restricted address weight in RAM Twist.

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
    /// E(k) for k in W_o, from k_out: the outputs zero-padded to s_out, in little-endian order.
    pub expected: Vec<u64>,
}

impl OutputBlock {
    /// J6.4's block for the window and the statement's outputs. Refused (J14 S4) when the outputs,
    /// trailing zero bytes removed as the statement digest and `check_proof` take them (J4.3 item 4), are longer than
    /// the output region s_out = 8·(k_ioend - k_out). Trailing zeros change no expected word.
    pub fn new(w: &Window, s: &JoltStatement) -> Result<OutputBlock, Refusal> {
        let s_out = 8 * (w.k_ioend - w.k_out);
        let outputs = s.trimmed_outputs();
        if outputs.len() as u64 > s_out {
            return Err(Refusal { row: "S4", why: format!("{} output bytes exceed s_out = {s_out}", outputs.len()) });
        }
        let mut expected = le_words(outputs);
        expected.resize((w.k_ioend - w.k_out) as usize, 0);
        debug_assert_eq!(w.k_out + expected.len() as u64, w.k_ioend);
        let x = w.k_out ^ w.k_ioend.saturating_sub(1).max(w.k_out);
        let v = if x == 0 { 0 } else { u64::BITS - x.leading_zeros() };
        let c = w.k_out >> v;
        // The io block is an aligned block of 2^w words below k_ram, so B_o lies inside it (v <= w <= L).
        debug_assert!(v <= w.l);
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
        assert_eq!(r_o.len(), crate::subprotocols::twist::WORD_VARS);
        let Some(last) = self.expected.iter().rposition(|&word| word != 0) else {
            return zero();
        };
        let words = &self.expected[..=last];
        let fold = WordFold::at(r_o);
        let lo = self.k_out - (self.c << self.v);
        eq_run(r_f, lo, words.len()).into_iter().zip(words).fold(zero(), |acc, (e, &word)| acc + e * fold.fold(word))
    }
}

/// The public address weight eq(r_f, k_low) restricted to output words.
pub(crate) struct OutputWeight<'a> {
    output: &'a OutputBlock,
    point: &'a [K],
}

impl OutputBlock {
    pub(crate) fn weight<'a>(&'a self, point: &'a [K]) -> OutputWeight<'a> {
        OutputWeight { output: self, point }
    }
}

impl crate::subprotocols::twist::ram::PartialMle for OutputWeight<'_> {
    fn bind(&self, r: &[K]) -> Box<dyn Fn(u64) -> K + Sync + '_> {
        use crate::field::eq::{eq_at, eq_eval};
        // Partition the output interval into aligned blocks. Each block has
        // free low bits and a fixed prefix, including after a partial bind.
        let mut start = self.output.k_out;
        let end = start + self.output.expected.len() as u64;
        let mut blocks = Vec::new();
        while start < end {
            let width = start.trailing_zeros().min((end - start).ilog2()) as usize;
            let free = width.min(r.len());
            let scale = eq_at(&self.point[width..], (start >> width) as usize)
                * eq_eval(&self.point[..free], &r[..free])
                * eq_at(&r[free..], (start >> free) as usize);
            blocks.push((scale, &self.point[free..width], start >> width.max(r.len())));
            start += 1 << width;
        }
        Box::new(move |high| blocks.iter().filter(|(_, bits, prefix)| high >> bits.len() == *prefix)
            .map(|(scale, bits, _)| *scale * eq_at(bits, high as usize)).fold(zero(), |a,b| a+b))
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
        // The 8-byte input and 40-byte output fit in one aligned block of 8 words.
        let w = window(8, 40, 17);
        assert_eq!((w.k_in, w.k_out, w.k_ioend), (0, 1, 6));
        let b = OutputBlock::new(&w, &statement(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], false)).unwrap();
        assert_eq!((b.v, b.c), (3, 0));
        assert_eq!(b.expected, vec![0x0807_0605_0403_0201, 9, 0, 0, 0]);
        let b = OutputBlock::new(&w, &statement(vec![], true)).unwrap();
        assert_eq!(b.expected, vec![0; 5]);
        let long = OutputBlock::new(&w, &statement(vec![1; 41], false));
        assert_eq!(long.unwrap_err().row, "S4");
        // Trailing zero bytes carry nothing (J4.3 item 4): 41 bytes that trim to 1 fit, with [7]'s block; the
        // statement digest and `check_proof` see the same bytes (the block refused them before).
        let mut padded = vec![0u8; 41];
        padded[0] = 7;
        assert_eq!(OutputBlock::new(&w, &statement(padded, false)).unwrap(), OutputBlock::new(&w, &statement(vec![7], false)).unwrap());
    }
}
