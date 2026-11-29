//! Execution semantics of the Jolt inlines that the external guest programs use (J2, the
//! execute-only Jolt-compatible mode), at Jolt pin `44a878f0748ccb176064312794d95440f525a180`.
//!
//! Jolt lowers an inline (custom-0 opcode 0x0B, R-type with the `rd` field read as a third source `rs3`) into a
//! fixed sequence of ordinary rows (`jolt-inlines/*/src/sequence_builder.rs`, materialized by
//! `crates/jolt-program/src/expand/inline.rs`), with prover advice for the secp256k1 operations. [`effect`] is a
//! pure, independent implementation of what that sequence does: which registers it reads, which 8-byte RAM words it
//! reads and writes in which order, the values written, the advice words it consumes, and when Jolt aborts. It does
//! not run Jolt's rows. An external differential harness checks it against Jolt's own tracer at the pin.
//!
//! # Common rules (all supported inlines)
//!
//! * Operands: `rs1`, `rs2` and `rs3` (bits 11:7, the R-type `rd` field) are registers whose values
//!   ([`InlineOperands`]) are byte pointers. No inline writes an architectural register: Jolt's sequence uses only
//!   virtual registers, which it zeroes again at the end (those reset rows are counted in [`JoltCost::rows`]).
//! * Memory: every access is an 8-byte word at `pointer + 8·i` (wrapping 64-bit addition). Jolt's MMU asserts
//!   8-byte alignment, so a misaligned pointer aborts (`InlineFault::Misaligned`). Region rules are the dispatcher's:
//!   its [`InlineMemory`] applies Jolt's LD/SD layout checks and refuses (`InlineFault::Memory`; the dispatcher
//!   keeps the typed reason).
//! * Order: every inline performs all its reads before its first write, so aliased or overlapping operands read the
//!   pre-inline memory and the writes land in the listed order (the last write to an address wins).
//! * Abort: Jolt panics (no trace, no proof) on a misaligned or invalid access, on advice that cannot be computed
//!   and on a failed `VirtualAssertEQ`; [`effect`] and [`execute`] return the corresponding [`InlineFault`]. An
//!   aborted inline has no architectural effect to apply ([`execute`] stores nothing).
//!
//! # Per inline (f7 = funct7, f3 = funct3; S = x[rs1], B = x[rs2], C = x[rs3])
//!
//! | Inline | Reads (in order) | Writes | Computes |
//! |---|---|---|---|
//! | SHA256 (f7 0, f3 0) | S+0..S+24 (4), B+0..B+56 (8) | S+0..S+24 (4) | SHA-256 compression |
//! | SHA256_INIT (f7 0, f3 1) | B+0..B+56 (8) | S+0..S+24 (4) | compression from the standard IV |
//! | KECCAK256 (f7 1, f3 0) | S+0..S+192 (25) | S+0..S+192 (25) | Keccak-f[1600] |
//! | KECCAK256_ABSORB_PERMUTE (f7 1, f3 1) | S+0..S+192 (25), B+0..B+128 (17) | S+0..S+192 (25) | XOR rate block, Keccak-f |
//! | BLAKE2 (f7 2, f3 0) | S+0..S+56 (8), B+0..B+136 (18) | S+0..S+56 (8) | BLAKE2b compression F |
//! | BLAKE3 (f7 3, f3 0) | S+0..S+24 (4), B+0..B+72 (10) | S+0..S+24 (4) | BLAKE3 compression, chaining value |
//! | BLAKE3_KEYED64 (f7 3, f3 1) | C+0..C+24 (4), S+0..S+24 (4), B+0..B+24 (4) | C+0..C+24 (4) | keyed hash of 64 bytes |
//! | SECP256K1 MULQ/MULR (f7 5, f3 0/4) | S+8i, B+8i interleaved (8) | C+0..C+24 (4) | a·b mod m |
//! | SQUAREQ/SQUARER (f7 5, f3 1/5) | S+0..S+24 (4) | C+0..C+24 (4) | a² mod m |
//! | DIVQ/DIVR (f7 5, f3 2/6) | B+0..B+24 (4), S+0..S+24 (4) | C+0..C+24 (4) | a / b mod m |
//! | GLVR_ADV (f7 5, f3 7) | none (advice reads S+0..S+24) | C+0..C+40 (6) | GLV split of k mod n |
//!
//! * SHA-256 words: the state is 8 `u32` H0..H7 stored little-endian, H(2i) in the low half of word S+8i and
//!   H(2i+1) in the high half; the block is 64 bytes read as 16 **big-endian** `u32` (Jolt byte-reverses each
//!   32-bit half of every loaded word). The output overwrites the state in the same layout.
//! * Keccak: lane (x, y) is the little-endian word S + 8·(x + 5y); the absorb variant XORs the 17 words at B into
//!   lanes 0..16 first.
//! * BLAKE2: h at S (8 words), the message m at B (16 words), the counter t at B+128 and a flag word f at B+136.
//!   Jolt computes F with v12 = IV4 ⊕ t, v13 = IV5 (no high counter word), v14 = IV6 ⊕ (0 − f mod 2^64) and
//!   v15 = IV7, 12 rounds. For f ∈ {0, 1} this is RFC 7693's F; any other f still executes (f = 2 XORs
//!   2^64 − 2 into v14).
//! * BLAKE3 (32-bit words packed two per 8-byte word, word 2i in the low half): the chaining value h (8 words) at
//!   S, the block m (16 words) at B, the 64-bit block counter t at B+64 (t0 low, t1 high), and at B+72 the block
//!   length (low half) and the flags (high half). All four are raw inputs: any values execute (a block length above
//!   64 or undefined flag bits included). The output is the first 8 words of the compression function,
//!   h'(i) = v(i) ⊕ v(i+8), stored over h at S. BLAKE3_KEYED64 reads the key k (8 words) at C, `left` (8 words) at
//!   S and `right` (8 words) at B, and stores BLAKE3's keyed hash of the 64 bytes left ‖ right over k at C: one
//!   compression of h = k with the block left ‖ right, t = 0, block length 64 and flags
//!   CHUNK_START | CHUNK_END | ROOT | KEYED_HASH (27). It is not a parent node: the comment on
//!   `BLAKE3_KEYED64_FUNCT3` in Jolt's `lib.rs` says PARENT, but the sequence (and Jolt's test of it against
//!   `blake3::keyed_hash`) uses flags 27.
//! * secp256k1 (m = p for f3 0..2, m = n for f3 4..6): a, b, c are 4 little-endian words. Jolt's prover computes the
//!   advice from the raw words (not reduced): for MUL/SQUARE w = floor(a·b / m), which must be below 2^256 (else
//!   abort, [`Invalid::QuotientOverflow`]; never for a, b < m), and the row sequence checks
//!   a·b + w·(2^256 − m) = 2^256·w + c as 512-bit integers, storing the low half c = a·b mod m. For DIV, the
//!   advice is c = (a mod m)·(b mod m)^(−1) mod m (abort if b ≡ 0, [`Invalid::DivisionByZero`], even for 0 / 0) and
//!   w = floor(b·c / m); the check c·b + w·(2^256 − m) = 2^256·w + a compares against the raw dividend, so it
//!   holds only when a < m (else abort, [`Invalid::DividendNotCanonical`]). The divisor may be unreduced. The
//!   check does not force c < m; honest advice gives the canonical c.
//! * GLVR_ADV: pure advice. Jolt's prover reads k (4 words at S) outside the trace, takes k mod n and stores the
//!   decomposition of [`secp256k1::glv_decompose`]; the sequence has no RAM read and no check (the guest SDK
//!   validates the sign words and k ≡ k1 + k2·λ itself).
//!
//! The other 13 kinds Jolt's all-inlines registry links (BIGINT256_MUL, f7 4; grumpkin, f7 6; P-256, f7 7; NTT,
//! f7 8 and 9), which the external guest programs do not use, run Jolt's own rows ([`template`], the pin's row sequences)
//! with the builders' runtime advice ([`advice`]): [`execute_word`]. [`InlineKind::decode`] returns `None` for them.
//! Custom-1 (0x2B) keys are registered by no in-tree crate; the tracer panics on them.

pub mod advice;
pub mod bignum;
pub mod blake2b;
pub mod blake3;
pub mod keccak;
pub mod secp256k1;
pub mod sha256;
pub mod template;

#[cfg(test)]
mod tests;

use secp256k1::{Modulus, SecpFault, U256};

/// Major opcode of Jolt's built-in inlines (RISC-V custom-0).
pub const OPCODE: u32 = 0x0B;

/// The Jolt inlines the external guest programs use, plus two unused siblings that share their code paths
/// (Keccak's bare permutation and the scalar-field square), and the two BLAKE3 inlines of a ZeroOS guest
/// (appended last, so the earlier kinds keep their order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum InlineKind {
    Sha256Compress,
    Sha256InitCompress,
    Keccak256Permute,
    Keccak256AbsorbPermute,
    Blake2bCompress,
    Secp256k1MulQ,
    Secp256k1SquareQ,
    Secp256k1DivQ,
    Secp256k1MulR,
    Secp256k1SquareR,
    Secp256k1DivR,
    Secp256k1GlvrAdv,
    Blake3Compress,
    Blake3Keyed64,
}

/// The values of the three operand registers: rs1 = x[w[19:15]], rs2 = x[w[24:20]], rs3 = x[w[11:7]] (the R-type
/// `rd` field, read as a source). The dispatcher reads them; [`InlineKind::registers`] says which ones matter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InlineOperands {
    pub rs1: u64,
    pub rs2: u64,
    pub rs3: u64,
}

/// Which operand registers an inline reads (none is written). `rs1_advice_only` marks GLVR_ADV, whose rs1 only the
/// prover's advice computation reads, not any row of Jolt's sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterUse {
    pub rs1: bool,
    pub rs2: bool,
    pub rs3: bool,
    pub rs1_advice_only: bool,
}

/// Jolt's cost of one inline at the pin, from its expanded sequence (the jolt-diff harness recomputes it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoltCost {
    /// Rows (cycles) of the expanded sequence, including the final virtual-register reset rows.
    pub rows: usize,
    /// RAM reads (LD rows) and writes (SD rows).
    pub reads: usize,
    pub writes: usize,
    /// Advice rows (`VirtualAdvice`) and assertion rows (`VirtualAssertEQ`, `VirtualAssertLTE`).
    pub advice: usize,
    pub asserts: usize,
}

impl InlineKind {
    pub const ALL: [InlineKind; 14] = [
        InlineKind::Sha256Compress,
        InlineKind::Sha256InitCompress,
        InlineKind::Keccak256Permute,
        InlineKind::Keccak256AbsorbPermute,
        InlineKind::Blake2bCompress,
        InlineKind::Secp256k1MulQ,
        InlineKind::Secp256k1SquareQ,
        InlineKind::Secp256k1DivQ,
        InlineKind::Secp256k1MulR,
        InlineKind::Secp256k1SquareR,
        InlineKind::Secp256k1DivR,
        InlineKind::Secp256k1GlvrAdv,
        InlineKind::Blake3Compress,
        InlineKind::Blake3Keyed64,
    ];

    /// (opcode, funct3, funct7).
    pub const fn key(self) -> (u32, u32, u32) {
        let (funct3, funct7) = match self {
            InlineKind::Sha256Compress => (0, 0),
            InlineKind::Sha256InitCompress => (1, 0),
            InlineKind::Keccak256Permute => (0, 1),
            InlineKind::Keccak256AbsorbPermute => (1, 1),
            InlineKind::Blake2bCompress => (0, 2),
            InlineKind::Secp256k1MulQ => (0, 5),
            InlineKind::Secp256k1SquareQ => (1, 5),
            InlineKind::Secp256k1DivQ => (2, 5),
            InlineKind::Secp256k1MulR => (4, 5),
            InlineKind::Secp256k1SquareR => (5, 5),
            InlineKind::Secp256k1DivR => (6, 5),
            InlineKind::Secp256k1GlvrAdv => (7, 5),
            InlineKind::Blake3Compress => (0, 3),
            InlineKind::Blake3Keyed64 => (1, 3),
        };
        (OPCODE, funct3, funct7)
    }

    /// The kind of a 32-bit word by (opcode, funct3, funct7) = (w & 0x7f, (w >> 12) & 7, w >> 25); `None` if this
    /// module does not implement it (inlines have no compressed form).
    pub fn decode(word: u32) -> Option<InlineKind> {
        let key = (word & 0x7f, (word >> 12) & 7, word >> 25);
        InlineKind::ALL.into_iter().find(|k| k.key() == key)
    }

    /// The register numbers (rs1, rs2, rs3) of an inline word.
    pub const fn operand_registers(word: u32) -> (u8, u8, u8) {
        (((word >> 15) & 0x1f) as u8, ((word >> 20) & 0x1f) as u8, ((word >> 7) & 0x1f) as u8)
    }

    /// Jolt's registration name at the pin.
    pub const fn name(self) -> &'static str {
        match self {
            InlineKind::Sha256Compress => "SHA256_INLINE",
            InlineKind::Sha256InitCompress => "SHA256_INIT_INLINE",
            InlineKind::Keccak256Permute => "KECCAK256_INLINE",
            InlineKind::Keccak256AbsorbPermute => "KECCAK256_ABSORB_PERMUTE_INLINE",
            InlineKind::Blake2bCompress => "BLAKE2_INLINE",
            InlineKind::Secp256k1MulQ => "SECP256K1_MULQ",
            InlineKind::Secp256k1SquareQ => "SECP256K1_SQUAREQ",
            InlineKind::Secp256k1DivQ => "SECP256K1_DIVQ",
            InlineKind::Secp256k1MulR => "SECP256K1_MULR",
            InlineKind::Secp256k1SquareR => "SECP256K1_SQUARER",
            InlineKind::Secp256k1DivR => "SECP256K1_DIVR",
            InlineKind::Secp256k1GlvrAdv => "SECP256K1_GLVR_ADV",
            InlineKind::Blake3Compress => "BLAKE3_INLINE",
            InlineKind::Blake3Keyed64 => "BLAKE3_KEYED64_INLINE",
        }
    }

    pub const fn registers(self) -> RegisterUse {
        let (rs1, rs2, rs3, rs1_advice_only) = match self {
            InlineKind::Sha256Compress
            | InlineKind::Sha256InitCompress
            | InlineKind::Keccak256AbsorbPermute
            | InlineKind::Blake2bCompress
            | InlineKind::Blake3Compress => (true, true, false, false),
            InlineKind::Keccak256Permute => (true, false, false, false),
            InlineKind::Secp256k1MulQ | InlineKind::Secp256k1MulR | InlineKind::Secp256k1DivQ | InlineKind::Secp256k1DivR => {
                (true, true, true, false)
            }
            InlineKind::Secp256k1SquareQ | InlineKind::Secp256k1SquareR => (true, false, true, false),
            InlineKind::Secp256k1GlvrAdv => (true, false, true, true),
            InlineKind::Blake3Keyed64 => (true, true, true, false),
        };
        RegisterUse { rs1, rs2, rs3, rs1_advice_only }
    }

    /// Jolt's expanded-sequence cost at the pin.
    pub const fn jolt_cost(self) -> JoltCost {
        let (rows, reads, writes, advice, asserts) = match self {
            InlineKind::Sha256Compress => (1900, 12, 4, 0, 0),
            InlineKind::Sha256InitCompress => (1864, 8, 4, 0, 0),
            InlineKind::Keccak256Permute => (3087, 25, 25, 0, 0),
            InlineKind::Keccak256AbsorbPermute => (3121, 42, 25, 0, 0),
            InlineKind::Blake2bCompress => (1067, 26, 8, 0, 0),
            InlineKind::Secp256k1MulQ => (186, 8, 4, 4, 5),
            InlineKind::Secp256k1SquareQ => (167, 4, 4, 4, 5),
            InlineKind::Secp256k1DivQ => (194, 8, 4, 8, 9),
            InlineKind::Secp256k1MulR => (232, 8, 4, 4, 5),
            InlineKind::Secp256k1SquareR => (213, 4, 4, 4, 5),
            InlineKind::Secp256k1DivR => (240, 8, 4, 8, 9),
            InlineKind::Secp256k1GlvrAdv => (13, 0, 6, 6, 0),
            InlineKind::Blake3Compress => (648, 14, 4, 0, 0),
            InlineKind::Blake3Keyed64 => (646, 12, 4, 0, 0),
        };
        JoltCost { rows, reads, writes, advice, asserts }
    }

    fn modulus(self) -> &'static Modulus {
        match self {
            InlineKind::Secp256k1MulR | InlineKind::Secp256k1SquareR | InlineKind::Secp256k1DivR | InlineKind::Secp256k1GlvrAdv => {
                &secp256k1::N
            }
            _ => &secp256k1::P,
        }
    }
}

/// An input the inline (Jolt's advice or its row checks) rejects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalid {
    /// secp256k1 / P-256 MUL/SQUARE: floor(a·b / m) does not fit 256 bits (operands far above m).
    QuotientOverflow,
    /// secp256k1 / P-256 DIV: the divisor is 0 mod m (also for 0 / 0).
    DivisionByZero,
    /// secp256k1 DIV: the dividend is not below m, so the division check fails.
    DividendNotCanonical,
    /// A `VirtualAssertEQ` (imm 0) or `VirtualAssertLTE` row of Jolt's sequence fails.
    AssertionFailed,
    /// P256_FAKE_GLV_ADV: the point is not on P-256 (`Affine::new` asserts).
    PointNotOnCurve,
    /// GRUMPKIN_GLVR_ADV: a half of the decomposition is 2^128 or more (`to_sign_abs` asserts).
    DecompositionOutOfRange,
    /// GRUMPKIN_DIV*_ADV with a divisor representation that is a nonzero multiple of the modulus: the tracer's
    /// inversion loop never ends (J2 stops instead).
    NonTerminating,
    /// A template row this interpreter does not model (a read of a temporary before the call writes it, a write
    /// to an architectural register, an advice count that differs from the rows'); none of the 27 templates has one.
    Unmodeled,
}

/// Why Jolt aborts an inline (its tracer panics: no trace, no proof).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineFault {
    /// An access to an address that is not 8-byte aligned (this module checks before any access).
    Misaligned { address: u64 },
    /// The dispatcher's [`InlineMemory`] refused the access (outside Jolt's layout); the dispatcher knows why.
    Memory { address: u64 },
    /// An input Jolt's advice or sequence rejects.
    Invalid(Invalid),
}

impl From<SecpFault> for InlineFault {
    fn from(f: SecpFault) -> InlineFault {
        InlineFault::Invalid(match f {
            SecpFault::QuotientOverflow => Invalid::QuotientOverflow,
            SecpFault::DivisionByZero => Invalid::DivisionByZero,
            SecpFault::DividendNotCanonical => Invalid::DividendNotCanonical,
        })
    }
}

/// Guest memory as an inline sees it: aligned 8-byte words at byte addresses. The dispatcher's implementation
/// applies Jolt's layout checks (the same as for LD and SD) and returns its fault.
pub trait InlineMemory {
    fn load(&mut self, address: u64) -> Result<u64, InlineFault>;
    fn store(&mut self, address: u64, value: u64) -> Result<(), InlineFault>;
}

/// One RAM access of Jolt's row sequence (an LD or SD row): byte address and the word read or written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read { address: u64, value: u64 },
    Write { address: u64, value: u64 },
}

/// Everything one inline does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Effect {
    /// The RAM accesses of Jolt's rows, in row order; all reads precede all writes.
    pub accesses: Vec<Access>,
    /// The advice words Jolt's `VirtualAdvice` rows consume, in order (empty for the hashes).
    pub advice: Vec<u64>,
    /// Words the prover's advice computation reads outside the trace (address, value), in Jolt's order.
    pub advice_reads: Vec<(u64, u64)>,
}

impl Effect {
    pub fn reads(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.accesses.iter().filter_map(|a| match *a {
            Access::Read { address, value } => Some((address, value)),
            Access::Write { .. } => None,
        })
    }

    pub fn writes(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.accesses.iter().filter_map(|a| match *a {
            Access::Write { address, value } => Some((address, value)),
            Access::Read { .. } => None,
        })
    }
}

/// Records accesses in order and enforces alignment.
struct Recorder<'a> {
    mem: &'a mut dyn InlineMemory,
    effect: Effect,
}

fn word_address(base: u64, i: usize) -> Result<u64, InlineFault> {
    let address = base.wrapping_add(8 * i as u64);
    if !address.is_multiple_of(8) {
        return Err(InlineFault::Misaligned { address });
    }
    Ok(address)
}

impl Recorder<'_> {
    /// An LD row.
    fn read(&mut self, base: u64, i: usize) -> Result<u64, InlineFault> {
        let address = word_address(base, i)?;
        let value = self.mem.load(address)?;
        self.effect.accesses.push(Access::Read { address, value });
        Ok(value)
    }

    fn read_words<const K: usize>(&mut self, base: u64) -> Result<[u64; K], InlineFault> {
        let mut out = [0; K];
        for (i, w) in out.iter_mut().enumerate() {
            *w = self.read(base, i)?;
        }
        Ok(out)
    }

    /// SD rows (recorded, not stored).
    fn write_words(&mut self, base: u64, words: &[u64]) -> Result<(), InlineFault> {
        for (i, &value) in words.iter().enumerate() {
            let address = word_address(base, i)?;
            self.effect.accesses.push(Access::Write { address, value });
        }
        Ok(())
    }

    /// A 256-bit operand read by the prover's advice computation (outside the trace).
    fn advice_read(&mut self, base: u64) -> Result<U256, InlineFault> {
        let mut out = [0; 4];
        for (i, w) in out.iter_mut().enumerate() {
            let address = word_address(base, i)?;
            *w = self.mem.load(address)?;
            self.effect.advice_reads.push((address, *w));
        }
        Ok(out)
    }
}

/// The pure semantics of one inline: everything it reads, writes and consumes, computed through `mem.load` only
/// (nothing is stored). See the module documentation for each kind.
pub fn effect(kind: InlineKind, ops: InlineOperands, mem: &mut dyn InlineMemory) -> Result<Effect, InlineFault> {
    let (s, b, c) = (ops.rs1, ops.rs2, ops.rs3);
    let mut rec = Recorder { mem, effect: Effect::default() };
    match kind {
        InlineKind::Sha256Compress | InlineKind::Sha256InitCompress => {
            let mut h = sha256::IV;
            if kind == InlineKind::Sha256Compress {
                let words: [u64; 4] = rec.read_words(s)?;
                h = core::array::from_fn(|i| (words[i / 2] >> (32 * (i % 2))) as u32);
            }
            let block: [u64; 8] = rec.read_words(b)?;
            let block: [u32; 16] = core::array::from_fn(|i| ((block[i / 2] >> (32 * (i % 2))) as u32).swap_bytes());
            sha256::compress(&mut h, &block);
            let out: [u64; 4] = core::array::from_fn(|i| h[2 * i] as u64 | (h[2 * i + 1] as u64) << 32);
            rec.write_words(s, &out)?;
        }
        InlineKind::Keccak256Permute | InlineKind::Keccak256AbsorbPermute => {
            let mut state: [u64; keccak::LANES] = rec.read_words(s)?;
            if kind == InlineKind::Keccak256AbsorbPermute {
                let block: [u64; keccak::RATE_LANES] = rec.read_words(b)?;
                keccak::absorb_permute(&mut state, &block);
            } else {
                keccak::keccak_f1600(&mut state);
            }
            rec.write_words(s, &state)?;
        }
        InlineKind::Blake2bCompress => {
            let mut h: [u64; 8] = rec.read_words(s)?;
            let tail: [u64; 18] = rec.read_words(b)?;
            let m: [u64; 16] = core::array::from_fn(|i| tail[i]);
            let (t, f) = (tail[16], tail[17]);
            blake2b::compress(&mut h, &m, [t, 0], [0u64.wrapping_sub(f), 0]);
            rec.write_words(s, &h)?;
        }
        InlineKind::Secp256k1MulQ | InlineKind::Secp256k1MulR | InlineKind::Secp256k1SquareQ | InlineKind::Secp256k1SquareR => {
            let square = matches!(kind, InlineKind::Secp256k1SquareQ | InlineKind::Secp256k1SquareR);
            // Advice first (Jolt computes it before the rows run); SQUARE reads a twice.
            let x = rec.advice_read(s)?;
            let y = rec.advice_read(if square { s } else { b })?;
            let (out, w) = secp256k1::mul(&x, &y, kind.modulus())?;
            rec.effect.advice.extend_from_slice(&w);
            for i in 0..4 {
                rec.read(s, i)?;
                if !square {
                    rec.read(b, i)?;
                }
            }
            rec.write_words(c, &out)?;
        }
        InlineKind::Secp256k1DivQ | InlineKind::Secp256k1DivR => {
            // The advice (result and quotient, interleaved per limb) is computed first; the rows then read b, and
            // read a limb by limb against the low half of c·b + w·(2^256 − m), storing c only after every check.
            let x = rec.advice_read(s)?;
            let y = rec.advice_read(b)?;
            let (out, w) = secp256k1::div(&x, &y, kind.modulus())?;
            for i in 0..4 {
                rec.effect.advice.extend_from_slice(&[out[i], w[i]]);
            }
            for i in 0..4 {
                rec.read(b, i)?;
            }
            for i in 0..4 {
                rec.read(s, i)?;
            }
            rec.write_words(c, &out)?;
        }
        InlineKind::Secp256k1GlvrAdv => {
            let k = rec.advice_read(s)?;
            let words = secp256k1::glv_decompose(&k);
            rec.effect.advice.extend_from_slice(&words);
            rec.write_words(c, &words)?;
        }
        InlineKind::Blake3Compress => {
            let h: [u64; 4] = rec.read_words(s)?;
            let tail: [u64; 10] = rec.read_words(b)?;
            let (t, block_len, flags) = (tail[8], tail[9] as u32, (tail[9] >> 32) as u32);
            let cv = blake3::compress_cv(&halves(&h), &halves(&tail[..8]), t, block_len, flags);
            rec.write_words(s, &pairs::<4>(&cv))?;
        }
        InlineKind::Blake3Keyed64 => {
            let key: [u64; 4] = rec.read_words(c)?;
            let left: [u64; 4] = rec.read_words(s)?;
            let right: [u64; 4] = rec.read_words(b)?;
            let block: [u64; 8] = core::array::from_fn(|i| if i < 4 { left[i] } else { right[i - 4] });
            let flags = blake3::CHUNK_START | blake3::CHUNK_END | blake3::ROOT | blake3::KEYED_HASH;
            let cv = blake3::compress_cv(&halves(&key), &halves(&block), 0, blake3::BLOCK_LEN as u32, flags);
            rec.write_words(c, &pairs::<4>(&cv))?;
        }
    }
    Ok(rec.effect)
}

/// The 32-bit halves of little-endian 8-byte words, low half first (BLAKE3's packing).
fn halves<const N: usize>(words: &[u64]) -> [u32; N] {
    core::array::from_fn(|i| (words[i / 2] >> (32 * (i % 2))) as u32)
}

/// The inverse of [`halves`].
fn pairs<const N: usize>(halves: &[u32]) -> [u64; N] {
    core::array::from_fn(|i| halves[2 * i] as u64 | (halves[2 * i + 1] as u64) << 32)
}

/// Jolt's effect of the inline `word` (any of the 27 kinds Jolt's all-inlines registry links) with operand pointer
/// values `ops` (rs3 = vr40 for an rs3 field of x0) and Jolt's instruction temporary `temp` (vr40): a native kind
/// through [`execute`], the others through Jolt's rows ([`template::run`] with [`advice::for_word`]). `None` if
/// Jolt registers no inline for the word's key.
pub fn execute_word(word: u32, ops: InlineOperands, temp: &mut u64, mem: &mut dyn InlineMemory) -> Option<Result<(), InlineFault>> {
    if let Some(kind) = InlineKind::decode(word) {
        return Some(execute(kind, ops, mem).map(|_| ()));
    }
    let t = template::find(word)?;
    Some(advice::for_word(word, ops, mem).and_then(|adv| template::run(t, word, [ops.rs1, ops.rs2, ops.rs3], temp, &adv, mem)))
}

/// Jolt's registration name of the inline `word`'s key, if Jolt registers one.
pub fn jolt_name(word: u32) -> Option<&'static str> {
    template::find(word).map(|t| t.name.as_str())
}

/// Jolt's rows (cycles) for one call of the inline `word`, reset rows included.
pub fn jolt_rows(word: u32) -> Option<usize> {
    template::find(word).map(|t| t.rows.len())
}

/// Jolt's architectural effect of one inline call: [`effect`], then every write stored in order through
/// `mem.store`. Guest registers are unchanged. Returns the effect (the access list for the protocol's RAM
/// accounting); on a fault nothing is stored.
pub fn execute(kind: InlineKind, ops: InlineOperands, mem: &mut dyn InlineMemory) -> Result<Effect, InlineFault> {
    let effect = effect(kind, ops, mem)?;
    for (address, value) in effect.writes() {
        mem.store(address, value)?;
    }
    Ok(effect)
}
