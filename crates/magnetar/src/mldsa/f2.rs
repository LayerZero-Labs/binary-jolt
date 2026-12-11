// SPDX-License-Identifier: MIT OR Apache-2.0
//! The F2 lane's constraint system (specs/nullstar/mldsa.md V4.1): a uniform GF(2) R1CS over one call's bits.
//!
//! **Call layout** ([`CALL_LOG`] bits per call, the same for every call: 21 for ML-DSA-44, 23 for ML-DSA-87; W's flat
//! index is x + 2^CALL_LOG·c). Every region a claim embeds is an aligned sub-cube (its base is a multiple of its size):
//! - [`PRIME_BASE`] = 0: the prime lane's words (`prime::Layout`, 2^PRIME_LOG bits);
//! - [`KECCAK_IN_BASE`] and [`KECCAK_OUT_BASE`]: the Keccak permutation states, 2^(STATE_LOG + PERMS_LOG) bits each,
//!   from the first multiple of their size after the prime region (ML-DSA-44: 2^19 and 2^19 + 2^18);
//! - [`STMT_BASE`]: the statement, 2^STMT_LOG bits: pk ‖ σ ‖ μ ‖ tr ‖ out (1 byte), tr = SHAKE256(pk, 64), bit j of byte i at STMT_BASE + 8i + j;
//!   the rest of the region is zero (ML-DSA-44: 2^20, 2^15 bits);
//! - [`F2_REST_BASE`] = STMT_BASE + 2^STMT_LOG: the rest of the F2 lane's witness (comparator bits, …) up to
//!   2^CALL_LOG.
//!
//! **Rows.** Each row is a·b = c over GF(2), with a, b, c affine forms ([`Lin`]): XORs of call bits plus a constant.
//! A linear constraint e = 0 is the row 1·e = 0 (`a = Lin::one()`, `c = Lin::zero()`, b = e). The same rows hold
//! for every call.

pub use super::params::{CALL_LOG, PERMS_LOG, PRIME_LOG, STMT_LOG};
pub const PRIME_BASE: usize = 0;
/// Keccak permutation states for the GKR (`keccak_gkr`): permutation k < 2^PERMS_LOG of a call has its input state at
/// KECCAK_IN_BASE + k·2^STATE_LOG + g and its output at KECCAK_OUT_BASE + k·2^STATE_LOG + g, g = 64·lane + bit
/// (lane x + 5y < 25, so g < 1600; positions 1600..2047 are zero). Unused slots (k ≥ the call's 89 permutations) hold
/// input 0 and output Keccak-f(0).
pub const STATE_LOG: usize = 11;
const KECCAK_LOG: usize = STATE_LOG + PERMS_LOG;
pub const KECCAK_IN_BASE: usize = (1usize << PRIME_LOG).next_multiple_of(1 << KECCAK_LOG);
pub const KECCAK_OUT_BASE: usize = KECCAK_IN_BASE + (1 << KECCAK_LOG);
pub const STMT_BASE: usize = (KECCAK_OUT_BASE + (1 << KECCAK_LOG)).next_multiple_of(1 << STMT_LOG);
/// The rest of the F2 witness (comparators, compaction, hint, …): allocated by [`Builder`] from here.
pub const F2_REST_BASE: usize = STMT_BASE + (1 << STMT_LOG);
const _: () = {
    // Aligned, disjoint sub-cubes: prime [0, 2^PRIME_LOG), Keccak in/out, statement, then the rest.
    assert!(PRIME_BASE.is_multiple_of(1 << PRIME_LOG));
    assert!(KECCAK_IN_BASE.is_multiple_of(1 << KECCAK_LOG) && KECCAK_OUT_BASE.is_multiple_of(1 << KECCAK_LOG));
    assert!(KECCAK_IN_BASE >= PRIME_BASE + (1 << PRIME_LOG) && KECCAK_OUT_BASE + (1 << KECCAK_LOG) <= STMT_BASE);
    assert!(STMT_BASE.is_multiple_of(1 << STMT_LOG) && F2_REST_BASE < 1 << CALL_LOG);
};
/// ExpandA's filter columns (specs/nullstar/mldsa.md V14.3), two aligned blocks at the top of the call: the flattened
/// samples t = 280·e + n of the K·L entries, padded to 2^SAMPLES_LOG ([`SAMPLES_LOG`]: 13 for ML-DSA-44, 14 for
/// ML-DSA-87); the rank block holds column i < 8 (bit i of the count A(t) of accepted samples before t in its entry) at
/// RANK_BASE + i·2^SAMPLES_LOG + t, and the accepted column a(t) = acc(t)·¬A₈(t) at ACC_BASE + t. The F2 witness
/// [`Builder`] allocates stays below ACC_BASE.
pub const SAMPLES: usize = super::params::K * super::params::L * SAMPLES_PER_ENTRY;
/// Samples per ExpandA entry (5 SHAKE128 blocks of 56 three-byte samples).
pub const SAMPLES_PER_ENTRY: usize = super::params::EXPANDA_BLOCKS * 56;
pub const SAMPLES_LOG: usize = SAMPLES.next_power_of_two().trailing_zeros() as usize;
pub const RANK_BASE: usize = (1 << CALL_LOG) - (1 << (SAMPLES_LOG + 3));
pub const ACC_BASE: usize = RANK_BASE - (1 << SAMPLES_LOG);
const _: () = assert!(ACC_BASE > F2_REST_BASE && RANK_BASE.is_multiple_of(1 << (SAMPLES_LOG + 3)) && ACC_BASE.is_multiple_of(1 << SAMPLES_LOG));

/// Statement byte offsets.
pub const STMT_PK: usize = 0;
pub const STMT_SIG: usize = STMT_PK + super::params::PK_BYTES;
pub const STMT_MU: usize = STMT_SIG + super::params::SIG_BYTES;
/// tr = SHAKE256(pk, 64) (FIPS 204's public-key hash), which the circuit computes and the record must hold.
pub const STMT_TR: usize = STMT_MU + 64;
/// The fixed-length variant's message (V17), MSG_BYTES bytes (none in the default variant).
pub const STMT_MSG: usize = STMT_TR + 64;
pub const STMT_OUT: usize = STMT_MSG + super::params::MSG_BYTES;
pub const STMT_BYTES: usize = STMT_OUT + 1;
const _: () = assert!(STMT_BYTES * 8 <= 1 << STMT_LOG);

/// An affine form over GF(2): ⊕ of the listed call bits, ⊕ 1 if `one`. Bits may repeat (they cancel in pairs).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lin {
    pub bits: Vec<u32>,
    pub one: bool,
}

impl Lin {
    pub fn zero() -> Self {
        Lin::default()
    }
    pub fn one() -> Self {
        Lin { bits: Vec::new(), one: true }
    }
    pub fn bit(b: usize) -> Self {
        Lin { bits: vec![b as u32], one: false }
    }
    pub fn xor(mut self, o: &Lin) -> Self {
        self.bits.extend_from_slice(&o.bits);
        self.one ^= o.one;
        self
    }
    pub fn not(mut self) -> Self {
        self.one ^= true;
        self
    }
    /// Evaluate on a call's bits (u64 words, bit b at word b/64, bit b%64).
    #[inline]
    pub fn eval(&self, w: &[u64]) -> bool {
        self.bits.iter().fold(self.one, |acc, &b| acc ^ ((w[b as usize / 64] >> (b % 64)) & 1 == 1))
    }
}

/// a·b = c.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub a: Lin,
    pub b: Lin,
    pub c: Lin,
}

/// The uniform circuit: rows over one call's 2^CALL_LOG bits.
#[derive(Clone, Debug, Default)]
pub struct Circuit {
    pub rows: Vec<Row>,
}

impl Circuit {
    /// The first violated row on a call's bits, if any.
    pub fn check(&self, w: &[u64]) -> Result<(), usize> {
        assert_eq!(w.len(), (1 << CALL_LOG) / 64);
        match self.rows.iter().position(|r| (r.a.eval(w) & r.b.eval(w)) != r.c.eval(w)) {
            Some(i) => Err(i),
            None => Ok(()),
        }
    }
    /// log₂ of the padded row count (at least 1).
    pub fn log_rows(&self) -> usize {
        self.rows.len().next_power_of_two().trailing_zeros().max(1) as usize
    }
}

/// Builds a circuit and allocates the F2 witness's bits: first the prime region's free bits (above the prime lane's
/// words, [`super::prime::Layout::used`], up to 2^PRIME_LOG), then [F2_REST_BASE, ACC_BASE). An allocation never
/// straddles the two ranges.
#[derive(Debug)]
pub struct Builder {
    pub circuit: Circuit,
    next: usize,
    range: usize,
    allocated: usize,
}

/// The F2 witness's ranges of a call, in allocation order.
pub fn f2_ranges() -> [std::ops::Range<usize>; 2] {
    [PRIME_BASE + super::prime::Layout::new().used..PRIME_BASE + (1 << PRIME_LOG), F2_REST_BASE..ACC_BASE]
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        Builder { circuit: Circuit::default(), next: f2_ranges()[0].start, range: 0, allocated: 0 }
    }
    /// n fresh, contiguous F2 witness bits; returns the first.
    pub fn alloc(&mut self, n: usize) -> usize {
        let ranges = f2_ranges();
        while self.next + n > ranges[self.range].end {
            self.range += 1;
            assert!(self.range < ranges.len(), "the F2 witness's ranges are full");
            self.next = ranges[self.range].start;
        }
        let b = self.next;
        self.next += n;
        self.allocated += n;
        b
    }
    /// Bits allocated so far.
    pub fn used(&self) -> usize {
        self.allocated
    }
    /// The allocated bits, as ranges of the call.
    pub fn used_ranges(&self) -> Vec<std::ops::Range<usize>> {
        let ranges = f2_ranges();
        (0..=self.range).map(|i| ranges[i].start..if i == self.range { self.next } else { ranges[i].end }).collect()
    }
    pub fn row(&mut self, a: Lin, b: Lin, c: Lin) {
        self.circuit.rows.push(Row { a, b, c });
    }
    /// e = 0.
    pub fn zero(&mut self, e: Lin) {
        self.row(Lin::one(), e, Lin::zero());
    }
    /// x = y.
    pub fn eq(&mut self, x: Lin, y: &Lin) {
        self.zero(x.xor(y));
    }
    /// A fresh bit z with z = x·y; returns z.
    pub fn and(&mut self, x: Lin, y: Lin) -> usize {
        let z = self.alloc(1);
        self.row(x, y, Lin::bit(z));
        z
    }
}

/// Sets bit b of a call's words.
#[inline]
pub fn set(w: &mut [u64], b: usize, v: bool) {
    if v {
        w[b / 64] |= 1 << (b % 64);
    } else {
        w[b / 64] &= !(1 << (b % 64));
    }
}

/// Reads bit b of a call's words.
#[inline]
pub fn get(w: &[u64], b: usize) -> bool {
    (w[b / 64] >> (b % 64)) & 1 == 1
}
