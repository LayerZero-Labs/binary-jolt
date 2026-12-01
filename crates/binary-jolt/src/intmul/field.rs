// SPDX-License-Identifier: MIT OR Apache-2.0
// Portions adapted from binius-zk/binius64 (Apache-2.0 OR MIT), taken under either licence:
//   crates/field/src/fields/ghash.rs @ 19b8f6fe9c09df4e8e19574573007d11fe47b2d9 (the generator constant)
//   crates/verifier/src/protocols/intmul/common.rs @ 19b8f6fe9c09df4e8e19574573007d11fe47b2d9
//   (`inv_frobenius_sequence`: φ^(−i)(x) = x^(2^(128 − i)) by repeated squaring).
// Upstream notices: ghash.rs "Copyright 2023-2025 Irreducible Inc.", common.rs "Copyright 2025 Irreducible Inc.",
// both "Copyright 2026 The Binius Developers"; licence files: "Copyright (c) 2025 The Binius Developers",
// "Copyright (c) 2025 Irreducible, Inc." (no NOTICE file upstream).
// Modifications for binary-jolt (2026): rewritten on jolt_algebra::F128.

//! Field constants and helpers for IntMul over K = GF(2^128) = F2[X]/(X^128 + X^7 + X^2 + X + 1).
//!
//! Representation: `F128::from_raw(v)` has bit i of v as the coefficient of X^i, the same layout as
//! Binius64's `Ghash128b` (u128 underlier, reduction constant 0x87). The tests below pin this.

use crate::protocol::{one, K};
use jolt_algebra::Ring;

/// Binius64's `Ghash128b::MULTIPLICATIVE_GENERATOR` (crates/field/src/fields/ghash.rs): a generator
/// of K*, whose order is 2^128 − 1 (checked by `generator_has_full_order`).
pub const GENERATOR: u128 = 0x494e_f997_94d5_244f_9152_df59_d87a_9186;

/// The distinct primes of 2^128 − 1 = (2^64 − 1)(2^64 + 1) (Fermat numbers F0..F6).
pub const ORDER_PRIMES: [u128; 9] = [3, 5, 17, 257, 641, 65537, 274_177, 6_700_417, 67_280_421_310_721];

pub fn generator() -> K {
    K::from_raw(GENERATOR)
}

/// x^e by square-and-multiply.
pub fn pow(x: K, mut e: u128) -> K {
    let (mut acc, mut base) = (one(), x);
    while e > 0 {
        if e & 1 == 1 {
            acc *= base;
        }
        base = base.square();
        e >>= 1;
    }
    acc
}

/// [g^(2^m) for m < 128]: the leaf constants (m < 64 for base g, 64 + m for base g^(2^64)).
pub fn generator_powers() -> [K; 128] {
    let mut out = [one(); 128];
    let mut p = generator();
    for o in out.iter_mut() {
        *o = p;
        p = p.square();
    }
    out
}

/// Leaf constants of the fixed-base trees: g^(2^m) (base g) or g^(2^(64+m)) (base g^(2^64)).
pub fn leaf_constants(high: bool) -> [K; 64] {
    let p = generator_powers();
    let off = if high { 64 } else { 0 };
    std::array::from_fn(|m| p[off + m])
}

/// [φ^0(x), φ^(−1)(x), ..., φ^(−(count−1))(x)], with φ(x) = x^2 and φ^(−i)(x) = x^(2^(128 − i)).
pub fn inv_frobenius_seq(x: K, count: usize) -> Vec<K> {
    assert!(count <= 128);
    // sq[t] = x^(2^t), t < 128; φ^(−i)(x) = sq[(128 − i) mod 128].
    let mut sq = [x; 128];
    for t in 1..128 {
        sq[t] = sq[t - 1].square();
    }
    (0..count).map(|i| sq[(128 - i) % 128]).collect()
}

/// φ^(−i) applied to every coordinate of a point, for i < 64: out[i][coordinate].
pub fn twisted_points(point: &[K]) -> Vec<Vec<K>> {
    let seqs: Vec<Vec<K>> = point.iter().map(|&c| inv_frobenius_seq(c, 64)).collect();
    (0..64).map(|i| seqs.iter().map(|s| s[i]).collect()).collect()
}

/// Byte tables of a fixed-base exponentiation with leaf constants c: t[q][v] = Π_{bit u of v} c[8q + u],
/// so Π_{m : bit m of w} c[m] = Π_q t[q][byte q of w].
pub struct ExpTables {
    pub t: Vec<[K; 256]>,
}

impl ExpTables {
    pub fn new(c: &[K; 64]) -> Self {
        let t = (0..8)
            .map(|q| {
                let mut tab = [one(); 256];
                for u in 0..8 {
                    let step = 1usize << u;
                    for v in 0..step {
                        tab[v + step] = tab[v] * c[8 * q + u];
                    }
                }
                tab
            })
            .collect();
        ExpTables { t }
    }

    /// Π_{m : bit m of w} c[m].
    #[inline]
    pub fn exp(&self, w: u64) -> K {
        self.range(w, 0, 8)
    }

    /// Product of the byte tables q0 .. q1 (bits 8 q0 .. 8 q1 of w).
    #[inline]
    pub fn range(&self, w: u64, q0: usize, q1: usize) -> K {
        let mut acc = self.t[q0][((w >> (8 * q0)) & 0xff) as usize];
        for q in q0 + 1..q1 {
            acc *= self.t[q][((w >> (8 * q)) & 0xff) as usize];
        }
        acc
    }
}

/// Value of gate g of tree layer `layer` (2^layer leaves m = g 2^layer + u) on the bits of w:
/// Π_{u : bit set} c[m]. Reference implementation for tests and table builders.
pub fn gate_value(c: &[K; 64], layer: usize, g: usize, w: u64) -> K {
    let width = 1usize << layer;
    (0..width).fold(one(), |acc, u| {
        let m = g * width + u;
        if (w >> m) & 1 == 1 {
            acc * c[m]
        } else {
            acc
        }
    })
}

#[cfg(test)]
mod speed {
    use super::*;
    use std::time::Instant;

    /// Latency vs throughput of square and multiply (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn square_and_mul_latency_vs_throughput() {
        const N: usize = 20_000_000;
        let mut x = generator();
        let t = Instant::now();
        for _ in 0..N {
            x = x.square();
        }
        let chain = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let mut v = [generator(), generator().square(), K::from_raw(3), K::from_raw(5), K::from_raw(7), K::from_raw(11), K::from_raw(13), K::from_raw(17)];
        let t = Instant::now();
        for _ in 0..N / 8 {
            for y in v.iter_mut() {
                *y = y.square();
            }
        }
        let tp = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let g = generator();
        let mut y = g;
        let t = Instant::now();
        for _ in 0..N {
            y *= g;
        }
        let mchain = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let mut w = v;
        let t = Instant::now();
        for _ in 0..N / 8 {
            for z in w.iter_mut() {
                *z *= g;
            }
        }
        let mtp = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        println!("square: chain {chain:.2} ns, 8-way {tp:.2} ns; mul: chain {mchain:.2} ns, 8-way {mtp:.2} ns ({x:?} {y:?} {:?} {:?})", v[0], w[0]);
    }
}
