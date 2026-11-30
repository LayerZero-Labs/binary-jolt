//! RAM in kind 1 (specs/binary-jolt/jolt/J6-ram.md): the window of 2^L doublewords from io_start
//! ([`window`]), the region masks F_ld and F_st ([`masks`]), the M0 terms ([`m0`]) and the final-RAM I/O block
//! ([`final_ram`]). The RAM Twist stage itself is `crate::jolt_mode::stage::ram` and `crate::twist::ram`.

pub mod check;
pub mod final_ram;
pub mod m0;
pub mod masks;
pub mod twist1;
pub mod window;

use final_ram::OutputBlock;
use m0::InputTerm;
use masks::Masks;
use window::Window;

use crate::eq::eq_table;
use crate::protocol::{one, K};
use crate::twist::eq_int;

/// RAM Twist's public part of [`crate::jolt_mode::types::PublicJ`] (J4a extends it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamPublic {
    pub window: Window,
    pub masks: Masks,
    pub output: OutputBlock,
    pub input: InputTerm,
}

impl RamPublic {
    /// The public RAM data of a proof: the window at L (J6.1, J14 S2), the masks for the panic bit (J6.3), the
    /// output block (J6.4, J14 S4) and the input term (J6.2, J14 S3), with the refusal of the first failing row.
    pub fn new(
        layout: &crate::jolt_eei::layout::Layout,
        text: (u64, u64),
        l: u32,
        s: &crate::statement_jolt::JoltStatement,
    ) -> Result<RamPublic, crate::jolt_mode::params::Refusal> {
        let window = Window::new(layout, text, l)?;
        Ok(RamPublic {
            masks: Masks::new(&window, s.panic),
            output: OutputBlock::new(&window, s)?,
            input: InputTerm::new(&window, &s.inputs)?,
            window,
        })
    }
}

/// RAM Twist's prover data, per cycle (2^n entries): ramaddr (the window index of the accessed doubleword, 0 on a
/// cycle without access), Inc_ram (the XOR of the old and new word), acc_ld and acc_st (J6.3); and M0's nonzero
/// words (window index, value), ascending: the image, the inputs and the advice strings at the entry state (J6.2).
#[derive(Default)]
pub struct RamWitness {
    pub addr: Vec<u32>,
    pub inc: Vec<u64>,
    pub acc_ld: Vec<bool>,
    pub acc_st: Vec<bool>,
    pub m0: Vec<(u64, u64)>,
}

impl RamWitness {
    /// The columns as RAM Twist kind 1's trace, with the prover's M0 term sources (one per public term).
    pub fn trace<'a>(&'a self, terms: &'a [&'a dyn m0::M0Term]) -> twist1::Trace1<'a> {
        twist1::Trace1 { addr: &self.addr, inc: &self.inc, acc_ld: &self.acc_ld, acc_st: &self.acc_st, m0: &self.m0, terms }
    }
}

/// eq(r, start + j) for j < len, in O(len + len(r)): the run [start, start + len) meets at most two aligned blocks
/// of 2^b indices, 2^b >= len, so each value is a low table entry times one of two high factors.
pub fn eq_run(r: &[K], start: u64, len: usize) -> Vec<K> {
    if len == 0 {
        return Vec::new();
    }
    let n = r.len();
    assert!(n < 64 && start.checked_add(len as u64).is_some_and(|e| e <= 1u64 << n), "run outside {{0,1}}^{n}");
    let b = (usize::BITS - (len - 1).leading_zeros()).min(n as u32) as usize;
    let low = eq_table(&r[..b]);
    let (h0, mask) = (start >> b, (1u64 << b) - 1);
    let hi = [eq_int(&r[b..], h0), if (h0 + 1) >> (n - b) == 0 { eq_int(&r[b..], h0 + 1) } else { one() }];
    (start..start + len as u64).map(|k| low[(k & mask) as usize] * hi[((k >> b) - h0) as usize]).collect()
}

/// Bytes as little-endian 64-bit words, zero-padded to a whole word.
pub fn le_words(bytes: &[u8]) -> Vec<u64> {
    bytes.chunks(8).map(|c| c.iter().rev().fold(0u64, |w, &b| (w << 8) | b as u64)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eq::eq_eval;
    use crate::protocol::{bits_point, TestRng};

    #[test]
    fn eq_run_matches_eq_eval() {
        let mut rng = TestRng(0x6a4a);
        for n in [0usize, 1, 3, 9] {
            let r = rng.ks(n);
            for start in [0u64, 1, 5, (1u64 << n) / 2, (1u64 << n) - 1] {
                for len in [0usize, 1, 2, 3, 7, 64] {
                    if start + len as u64 > 1 << n {
                        continue;
                    }
                    let run = eq_run(&r, start, len);
                    for (j, &e) in run.iter().enumerate() {
                        let x = start + j as u64;
                        assert_eq!(e, eq_eval(&r, &bits_point(x as usize, n)), "n {n} start {start} j {j}");
                        assert_eq!(eq_int(&r, x), e);
                    }
                }
            }
        }
    }

    #[test]
    fn le_words_pads_the_last_word() {
        assert_eq!(le_words(&[]), Vec::<u64>::new());
        assert_eq!(le_words(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), vec![0x0807_0605_0403_0201, 9]);
    }
}
