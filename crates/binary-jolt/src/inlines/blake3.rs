//! The BLAKE3 compression function, written from the BLAKE3 specification (J. O'Connor, J.-P. Aumasson, S. Neves,
//! Z. Wilcox-O'Hearn, "BLAKE3: one function, fast everywhere", 2020, §2.1 to §2.6).
//!
//! [`compress`] is the specification's compression function with all 16 output words; a chaining value (and a
//! digest of at most 32 bytes) is its first 8 words, [`compress_cv`]. Jolt's two BLAKE3 inlines compute
//! [`compress_cv`]; `inlines/mod.rs` documents their memory layout. Hashing a whole input (chunks, the tree of
//! parent nodes, extendable output) is not part of an inline: the unit tests build it from the inline to check the
//! specification's test vectors.
//!
//! `no_std`.

/// The IV: SHA-256's initial hash value H(0) (spec §2.2).
pub const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Domain flags (spec §2.1, Table 3).
pub const CHUNK_START: u32 = 1 << 0;
pub const CHUNK_END: u32 = 1 << 1;
pub const PARENT: u32 = 1 << 2;
pub const ROOT: u32 = 1 << 3;
pub const KEYED_HASH: u32 = 1 << 4;
pub const DERIVE_KEY_CONTEXT: u32 = 1 << 5;
pub const DERIVE_KEY_MATERIAL: u32 = 1 << 6;

/// Bytes per block and per chunk (spec §2.1).
pub const BLOCK_LEN: usize = 64;
pub const CHUNK_LEN: usize = 1024;

/// Rounds of the compression function (spec §2.2).
pub const ROUNDS: usize = 7;

/// The permutation of the 16 message words applied after every round (spec §2.2, Table 2).
pub const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// The quarter-round G (spec §2.2) with BLAKE3's rotations (16, 12, 8, 7).
#[inline(always)]
fn g(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(12);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(8);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(7);
}

/// The compression function (spec §2.2): chaining value `h`, message block `m`, the 64-bit block counter `t`
/// (t0 is its low word, t1 its high word), the number of input bytes in the block `b` and the domain flags `d`.
/// Returns the 16 output words: v'(i) = v(i) ⊕ v(i+8) and v'(i+8) = v(i+8) ⊕ h(i) for i < 8.
pub fn compress(h: &[u32; 8], m: &[u32; 16], t: u64, b: u32, d: u32) -> [u32; 16] {
    let mut v = [
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], IV[0], IV[1], IV[2], IV[3], t as u32, (t >> 32) as u32, b, d,
    ];
    let mut m = *m;
    for round in 0..ROUNDS {
        if round > 0 {
            m = core::array::from_fn(|i| m[MSG_PERMUTATION[i]]);
        }
        // Columns, then diagonals.
        g(&mut v, 0, 4, 8, 12, m[0], m[1]);
        g(&mut v, 1, 5, 9, 13, m[2], m[3]);
        g(&mut v, 2, 6, 10, 14, m[4], m[5]);
        g(&mut v, 3, 7, 11, 15, m[6], m[7]);
        g(&mut v, 0, 5, 10, 15, m[8], m[9]);
        g(&mut v, 1, 6, 11, 12, m[10], m[11]);
        g(&mut v, 2, 7, 8, 13, m[12], m[13]);
        g(&mut v, 3, 4, 9, 14, m[14], m[15]);
    }
    for i in 0..8 {
        v[i] ^= v[i + 8];
        v[i + 8] ^= h[i];
    }
    v
}

/// The first 8 output words of [`compress`]: the next chaining value (or a digest of at most 32 bytes).
pub fn compress_cv(h: &[u32; 8], m: &[u32; 16], t: u64, b: u32, d: u32) -> [u32; 8] {
    let out = compress(h, m, t, b, d);
    core::array::from_fn(|i| out[i])
}
