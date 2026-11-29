//! BLAKE2b compression F (RFC 7693 §3.2), written from the RFC.
//!
//! [`compress`] is the RFC's F with the full 128-bit counter and both finalization words. Jolt's BLAKE2 inline is
//! the special case `t1 = 0`, `f1 = 0` and `f0 = 0 − f` for the raw flag word `f` it reads (see `inlines/mod.rs`).
//!
//! `no_std`: the RISC-V cost harness compiles this file for the guest.

/// The BLAKE2b IV: SHA-512's H(0) (RFC 7693 §2.6).
pub const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// Message schedule σ (RFC 7693 §2.7); round i uses `SIGMA[i % 10]`.
pub const SIGMA: [[u8; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// Rounds of BLAKE2b.
pub const ROUNDS: usize = 12;

/// The mixing function G (RFC 7693 §3.1) with BLAKE2b's rotations (32, 24, 16, 63).
#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

/// F(h, m, t, f): `t = (t0, t1)` is the byte counter, `f = (f0, f1)` the finalization words that are XORed into
/// v[14] and v[15] (the RFC's final block has f0 = 2^64 − 1, f1 = 0).
pub fn compress(h: &mut [u64; 8], m: &[u64; 16], t: [u64; 2], f: [u64; 2]) {
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= t[0];
    v[13] ^= t[1];
    v[14] ^= f[0];
    v[15] ^= f[1];
    for round in 0..ROUNDS {
        let s = &SIGMA[round % 10];
        let m = |i: usize| m[s[i] as usize];
        g(&mut v, 0, 4, 8, 12, m(0), m(1));
        g(&mut v, 1, 5, 9, 13, m(2), m(3));
        g(&mut v, 2, 6, 10, 14, m(4), m(5));
        g(&mut v, 3, 7, 11, 15, m(6), m(7));
        g(&mut v, 0, 5, 10, 15, m(8), m(9));
        g(&mut v, 1, 6, 11, 12, m(10), m(11));
        g(&mut v, 2, 7, 8, 13, m(12), m(13));
        g(&mut v, 3, 4, 9, 14, m(14), m(15));
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}
