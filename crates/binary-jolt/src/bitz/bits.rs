// SPDX-License-Identifier: MIT OR Apache-2.0
//! The committed bit matrix and the bit selections the low-entropy GKR reads off it.
//!
//! **Layout.** ℓ₁ = 2^t rows by ℓ₂ = 2^s columns; the flat bit index is i = b + ℓ₁·c (row low). Storage is
//! word-major: `words[w·ℓ₂ + c]` holds rows 64w .. 64w + 63 of column c (bit j = row 64w + j). A pass over one
//! word row reads every column's 64 rows contiguously, which is what the folds, the bucket passes and the
//! lookup rounds iterate over (BitZ-pcs regroups its packed columns into "nibble rows" once per proof for the same
//! reason; with rows low in the index, a 16-row chunk is simply a quarter of a word here).
//!
//! **Chunks.** A chunk is 16 consecutive rows of one column (a `u16`). For the GKR level ℓ ≤ 3, a chunk holds
//! 2^(4−ℓ) level-ℓ positions of 2^ℓ rows; the E rows are those with bit ℓ of the in-chunk offset clear (the
//! left children of the next level), the O rows the others. [`e8_lanes`] / [`o8_lanes`] compact the eight E / O
//! bits of every chunk of a word into a byte, in row order.

use rayon::prelude::*;

/// Rows per storage word.
pub const WORD_ROWS: usize = 64;
/// The smallest supported row count, log₂ (one storage word, so that every GKR level below 6 lies in one word).
pub const MIN_T: usize = 6;

/// The committed bits: 2^t rows × 2^s columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitMatrix {
    t: usize,
    s: usize,
    words: Vec<u64>,
}

impl BitMatrix {
    /// All zeros.
    pub fn zeros(t: usize, s: usize) -> Self {
        assert!(t >= MIN_T, "BitZ needs at least 2^{MIN_T} rows");
        BitMatrix { t, s, words: vec![0; (1usize << (t + s)) / WORD_ROWS] }
    }

    /// From word-major storage (`words[w·2^s + c]`).
    pub fn from_words(t: usize, s: usize, words: Vec<u64>) -> Self {
        assert!(t >= MIN_T && words.len() == (1usize << (t + s)) / WORD_ROWS);
        BitMatrix { t, s, words }
    }

    /// From column-major words: `cols[c][w]` holds rows 64w .. 64w + 63 of column c.
    pub fn from_columns(t: usize, s: usize, cols: &[Vec<u64>]) -> Self {
        assert!(t >= MIN_T && cols.len() == 1 << s && cols.iter().all(|c| c.len() == (1 << t) / WORD_ROWS));
        let ncols = 1usize << s;
        let mut words = vec![0u64; (1usize << (t + s)) / WORD_ROWS];
        words.par_chunks_mut(ncols).enumerate().for_each(|(w, row)| {
            for (c, x) in row.iter_mut().enumerate() {
                *x = cols[c][w];
            }
        });
        BitMatrix { t, s, words }
    }

    /// Bit (b, c) = f(b, c).
    pub fn from_fn(t: usize, s: usize, f: impl Fn(usize, usize) -> bool + Sync) -> Self {
        let mut m = BitMatrix::zeros(t, s);
        let ncols = 1usize << s;
        m.words.par_chunks_mut(ncols).enumerate().for_each(|(w, row)| {
            for (c, x) in row.iter_mut().enumerate() {
                *x = (0..WORD_ROWS).fold(0u64, |acc, j| acc | ((f(w * WORD_ROWS + j, c) as u64) << j));
            }
        });
        m
    }

    pub fn log_rows(&self) -> usize {
        self.t
    }

    pub fn log_cols(&self) -> usize {
        self.s
    }

    pub fn rows(&self) -> usize {
        1 << self.t
    }

    pub fn cols(&self) -> usize {
        1 << self.s
    }

    /// Storage words per column (word rows).
    pub fn word_rows(&self) -> usize {
        self.rows() / WORD_ROWS
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Every column's word of word row w.
    #[inline]
    pub fn word_row(&self, w: usize) -> &[u64] {
        &self.words[w << self.s..(w + 1) << self.s]
    }

    #[inline]
    pub fn word(&self, w: usize, c: usize) -> u64 {
        self.words[(w << self.s) + c]
    }

    #[inline]
    pub fn bit(&self, b: usize, c: usize) -> bool {
        (self.word(b / WORD_ROWS, c) >> (b % WORD_ROWS)) & 1 == 1
    }

    pub fn set(&mut self, b: usize, c: usize, v: bool) {
        let i = ((b / WORD_ROWS) << self.s) + c;
        let m = 1u64 << (b % WORD_ROWS);
        if v {
            self.words[i] |= m;
        } else {
            self.words[i] &= !m;
        }
    }

    /// Flip bit (b, c) (invalid-witness tests).
    pub fn flip(&mut self, b: usize, c: usize) {
        let v = self.bit(b, c);
        self.set(b, c, !v);
    }
}

/// Per 16-bit lane of x, the E bits of level ℓ ≤ 3 (in-chunk offsets with bit ℓ clear) compacted into the lane's
/// low byte, in offset order; the high bytes are zero.
#[inline(always)]
pub fn e8_lanes(x: u64, level: usize) -> u64 {
    const M: [u64; 4] = [0x5555_5555_5555_5555, 0x3333_3333_3333_3333, 0x0f0f_0f0f_0f0f_0f0f, 0x00ff_00ff_00ff_00ff];
    let mut x = x & M[level];
    if level < 1 {
        x = (x | (x >> 1)) & M[1];
    }
    if level < 2 {
        x = (x | (x >> 2)) & M[2];
    }
    if level < 3 {
        x = (x | (x >> 4)) & M[3];
    }
    x
}

/// Per 16-bit lane of x, the O bits of level ℓ (offsets with bit ℓ set), compacted as [`e8_lanes`]. The bits a
/// lane receives from the next lane by the shift land on offsets the E mask clears.
#[inline(always)]
pub fn o8_lanes(x: u64, level: usize) -> u64 {
    e8_lanes(x >> (1 << level), level)
}

/// The byte of chunk j (0..4) of a compacted word.
#[inline(always)]
pub fn lane(x: u64, j: usize) -> usize {
    ((x >> (16 * j)) & 0xff) as usize
}

/// The E mask of a byte of rows at level ℓ ≤ 2 (bits whose offset has bit ℓ clear).
pub const fn byte_emask(level: usize) -> u8 {
    [0x55, 0x33, 0x0f][level]
}

/// The four pair bytes of a chunk at level ℓ ≤ 2 for the bucket pass, each holding E bits of one half of the
/// chunk and O bits of one half in place: [lo, hi, E of lo with O of hi, E of hi with O of lo].
#[inline(always)]
pub fn pair_bytes(chunk: u16, level: usize) -> [u8; 4] {
    let (lo, hi) = (chunk as u8, (chunk >> 8) as u8);
    let em = byte_emask(level);
    [lo, hi, (lo & em) | (hi & !em), (hi & em) | (lo & !em)]
}

/// Which half of the chunk each pair byte draws its E and O bits from (0 = rows 0..8, 1 = rows 8..16).
pub const PAIR_HALVES: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
