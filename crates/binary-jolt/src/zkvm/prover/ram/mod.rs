//! RAM in Jolt (specs/binary-jolt/jolt/J6-ram.md): the window of 2^L doublewords from io_start
//! ([`window`]), the region masks F_ld and F_st ([`masks`]), the M0 terms ([`m0`]) and the final-RAM I/O block
//! ([`final_ram`]). The RAM Twist stage itself is `crate::zkvm::prover::stage::ram` and `crate::subprotocols::twist::ram`.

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

use crate::field::eq::eq_table;
use crate::protocol::{one, K};
use crate::field::eq::eq_at;

/// RAM Twist's public part of [`crate::zkvm::prover::types::PublicJ`] (J4a extends it).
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
        layout: &crate::zkvm::jolt_eei::layout::Layout,
        text: (u64, u64),
        l: u32,
        s: &crate::zkvm::statement::JoltStatement,
    ) -> Result<RamPublic, crate::zkvm::prover::params::Refusal> {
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
    /// The columns as RAM Twist Jolt's trace, with the prover's M0 term sources (one per public term).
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
    let hi = [eq_at(&r[b..], h0 as usize), if (h0 + 1) >> (n - b) == 0 { eq_at(&r[b..], (h0 + 1) as usize) } else { one() }];
    (start..start + len as u64).map(|k| low[(k & mask) as usize] * hi[((k >> b) - h0) as usize]).collect()
}

/// Bytes as little-endian 64-bit words, zero-padded to a whole word.
pub fn le_words(bytes: &[u8]) -> Vec<u64> {
    bytes.chunks(8).map(|c| c.iter().rev().fold(0u64, |w, &b| (w << 8) | b as u64)).collect()
}
