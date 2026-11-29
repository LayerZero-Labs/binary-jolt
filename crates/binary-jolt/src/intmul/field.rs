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
mod tests {
    use super::*;
    use crate::protocol::{zero, TestRng};

    /// Bit i of the raw value is the coefficient of X^i, reduced by X^128 = X^7 + X^2 + X + 1
    /// (Binius64 crates/field/src/arch/portable/arithmetic/ghash.rs: POLY = 0x87).
    #[test]
    fn representation_matches_ghash_layout() {
        let x = K::from_raw(2);
        let x127 = K::from_raw(1 << 127);
        assert_eq!(x127 * x, K::from_raw(0x87));
        assert_eq!(x127.mul_x(), K::from_raw(0x87));
        assert_eq!(pow(x, 128), K::from_raw(0x87));
        // Multiplication is polynomial multiplication below degree 128: (X^3 + 1)(X^5 + X) = X^8 + X^5 + X^4 + X.
        assert_eq!(K::from_raw(0b1001) * K::from_raw(0b10_0010), K::from_raw(0b1_0011_0010));
    }

    /// Binius64 embeds Rijndael's GF(2^8) = F2[Y]/(Y^8 + Y^4 + Y^3 + Y + 1) into Ghash128b by a
    /// table (crates/field/src/fields/ghash.rs, `From<Rijndael8b>`); entry 2 is the image of Y. In
    /// our F128 it must satisfy the AES polynomial, which fails under any other bit order or
    /// reduction polynomial.
    #[test]
    fn binius_rijndael_embedding_satisfies_the_aes_polynomial() {
        let y = K::from_raw(0x0dcb_3646_40a2_22fe_6b83_3048_3c2e_9849);
        let y3 = K::from_raw(0x3090_e51a_d4c6_48da_1ef0_ea02_6359_88a4); // table entry 6 = Y^2 + Y
        assert_eq!(pow(y, 8) + pow(y, 4) + pow(y, 3) + y + one(), zero());
        assert_eq!(y * y + y, y3);
        assert_ne!(y, zero());
        assert_ne!(pow(y, 255), zero());
        assert_eq!(pow(y, 255), one());
    }

    #[test]
    fn generator_has_full_order() {
        let g = generator();
        let order = u128::MAX; // 2^128 − 1
        // g^(2^128) = g, i.e. g^(2^128 − 1) = 1.
        let mut x = g;
        for _ in 0..128 {
            x = x.square();
        }
        assert_eq!(x, g);
        let mut prod = 1u128;
        for &p in &ORDER_PRIMES {
            assert_eq!(order % p, 0);
            assert_ne!(pow(g, order / p), one(), "g^((2^128-1)/{p}) = 1");
            prod = prod.wrapping_mul(p);
        }
        // 2^128 − 1 is squarefree: the product of its prime factors is the order itself.
        assert_eq!(prod, order);
    }

    #[test]
    fn inverse_frobenius_inverts_squaring() {
        let mut rng = TestRng(5);
        for _ in 0..8 {
            let x = rng.k();
            let seq = inv_frobenius_seq(x, 128);
            assert_eq!(seq[0], x);
            for (i, &y) in seq.iter().enumerate() {
                let mut z = y;
                for _ in 0..i {
                    z = z.square();
                }
                assert_eq!(z, x, "φ^{i}(φ^(-{i})(x)) = x");
            }
        }
    }

    #[test]
    fn exp_tables_match_pow() {
        let c = leaf_constants(false);
        let h = leaf_constants(true);
        let (tg, th) = (ExpTables::new(&c), ExpTables::new(&h));
        let g = generator();
        let g64 = pow(g, 1u128 << 64);
        let mut rng = TestRng(9);
        for w in [0u64, 1, 2, u64::MAX, 1 << 63, rng.next_u64(), rng.next_u64()] {
            assert_eq!(tg.exp(w), pow(g, w as u128));
            assert_eq!(th.exp(w), pow(g64, w as u128));
            for layer in 0..=6 {
                let gates = 64 >> layer;
                let prod = (0..gates).fold(one(), |a, i| a * gate_value(&c, layer, i, w));
                assert_eq!(prod, tg.exp(w));
            }
        }
    }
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
