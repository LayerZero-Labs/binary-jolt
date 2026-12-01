// SPDX-License-Identifier: MIT OR Apache-2.0
// GF(2^128) generator from binius-zk/binius64 crates/field/src/fields/ghash.rs @ 19b8f6fe9c09df4e8e19574573007d11fe47b2d9.
// Copyright 2023-2025 Irreducible Inc. and 2026 The Binius Developers (Apache-2.0 OR MIT).
//! Fixed-base exponentiation g^e in K* for public 128-bit exponents: the row images g^(γ_b) and the column images
//! g^(µ_c) of BitZ's exponent step (BitZ §2.1 Step 3; BitZ-pcs `FixedBasePow` uses 8-bit windows). Variable time:
//! every exponent is a transcript value or a sent fold value.
//!
//! The comb holds g^(d·2^(W·i)) for the ⌈128/W⌉ windows i and the digits d < 2^W, W = [`WINDOW`] = 12 (11 windows,
//! 45,056 elements, 704 KiB), so g^e is the product of one entry per window below e's top bit: 9 entries for Round
//! 1's row exponents at t ≥ 20 (γ_b < q′ < 2^(128 − t)), 11 for a 128-bit fold. The entries are multiplied as a
//! balanced tree, not a chain, so the products of one level overlap in the multiplier; [`Comb::pow4`] takes four
//! exponents at once (four products per instruction sequence with AVX-512 VPCLMULQDQ). The verifier's 2^t row
//! images bound its cost at large t (bitz.md M12′); 8-bit windows in a chain are the cheapest per image.
//!
//! The AVX-512 path is chosen at compile time (`#[cfg(target_feature = ...)]`), like the crate's other four-way
//! kernels (`eq_table_par` and others): a binary built with `-C target-cpu=native` on an AVX-512 VPCLMULQDQ machine
//! needs those instructions at run time. Other targets take the portable path, [`Comb::pow4`] lane by lane.
//!
//! The windowed entry points ([`Comb::pow4`], [`Comb::pows_below`]) take a window count from the caller and assert
//! that every exponent is below 2^(W·windows), in every build: a larger exponent would otherwise be cut to its low
//! windows, so a prover and a verifier sharing the mistake would agree on g^(e mod 2^(W·windows)).

use crate::protocol::{one, K};
use crate::simd::{mul, V};
use rayon::prelude::*;

/// Generator of the multiplicative group of the GHASH field (order 2^128 − 1).
pub const GENERATOR: K = K::from_raw(0x494e_f997_94d5_244f_9152_df59_d87a_9186);

/// Bits per window.
pub const WINDOW: usize = 12;
const DIGITS: usize = 1 << WINDOW;
/// Windows of a 128-bit exponent.
pub const WINDOWS: usize = 128usize.div_ceil(WINDOW);

/// g^(d·2^(W·i)) at [i·2^W + d].
pub struct Comb(Vec<K>);

/// x[0]·x[1]·…, as a balanced tree (in place; `x` is not empty).
#[inline(always)]
fn tree_product<T: Copy>(x: &mut [T], mul: impl Fn(T, T) -> T) -> T {
    let mut n = x.len();
    while n > 1 {
        let half = n / 2;
        for j in 0..half {
            x[j] = mul(x[2 * j], x[2 * j + 1]);
        }
        if n % 2 == 1 {
            x[half] = x[n - 1];
        }
        n = half + n % 2;
    }
    x[0]
}

impl Comb {
    pub fn new(g: K) -> Self {
        let mut t = vec![one(); WINDOWS * DIGITS];
        // base = g^(2^(W·i)) for window i.
        let mut base = g;
        for i in 0..WINDOWS {
            let w = &mut t[i * DIGITS..(i + 1) * DIGITS];
            for d in 1..DIGITS {
                w[d] = w[d - 1] * base;
            }
            base = w[DIGITS - 1] * base;
        }
        Comb(t)
    }

    /// The comb over binary-jolt's generator ([`GENERATOR`], of order 2^128 − 1).
    pub fn generator() -> &'static Comb {
        static C: std::sync::OnceLock<Comb> = std::sync::OnceLock::new();
        C.get_or_init(|| Comb::new(GENERATOR))
    }

    /// The windows that cover every exponent below 2^bits (at least one).
    pub fn windows(bits: u32) -> usize {
        (bits as usize).div_ceil(WINDOW).clamp(1, WINDOWS)
    }

    /// The entry of e's digit in window i.
    #[inline(always)]
    fn entry(&self, i: usize, e: u128) -> &K {
        &self.0[i * DIGITS + ((e >> (WINDOW * i)) as usize & (DIGITS - 1))]
    }

    /// Panics unless every exponent is below 2^(W·windows): one OR per exponent.
    #[inline(always)]
    fn assert_below(exps: &[u128], windows: usize) {
        let all = exps.iter().fold(0, |a, &e| a | e);
        assert!(windows >= WINDOWS || all >> (WINDOW * windows) == 0, "comb: an exponent is at least 2^{}", WINDOW * windows);
    }

    /// g^e for e below 2^(W·windows) (the caller checks the bound).
    #[inline]
    fn pow_in(&self, e: u128, windows: usize) -> K {
        let mut f = [V::zero(); WINDOWS];
        for (i, x) in f[..windows].iter_mut().enumerate() {
            *x = V::of(*self.entry(i, e));
        }
        tree_product(&mut f[..windows], mul).get()
    }

    /// g^e.
    #[inline]
    pub fn pow(&self, e: u128) -> K {
        self.pow_in(e, Self::windows(128 - e.leading_zeros()))
    }

    /// g^e for four exponents, each below 2^(W·windows) (asserted).
    #[inline]
    pub fn pow4(&self, e: [u128; 4], windows: usize) -> [K; 4] {
        Self::assert_below(&e, windows);
        self.pow4_in(e, windows)
    }

    /// [`Comb::pow4`] without the check: the portable path, lane by lane.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    #[inline]
    fn pow4_in(&self, e: [u128; 4], windows: usize) -> [K; 4] {
        e.map(|x| self.pow_in(x, windows))
    }

    /// [`Comb::pow4`] without the check: x86 AVX-512 VPCLMULQDQ (selected at compile time), one ZMM product per tree
    /// node.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    #[inline]
    fn pow4_in(&self, e: [u128; 4], windows: usize) -> [K; 4] {
        use crate::simd::{mul4, V4};
        let mut f = [V4::zero(); WINDOWS];
        for (i, x) in f[..windows].iter_mut().enumerate() {
            // SAFETY: every entry is a 16-byte element of the table.
            *x = V4::from_lanes(e.map(|ek| unsafe { V::load(self.entry(i, ek) as *const K as *const u128) }));
        }
        tree_product(&mut f[..windows], mul4).lanes().map(V::get)
    }

    /// g^e for every exponent, each below 2^(W·windows(bits)) (asserted), in parallel. The OR-fold of the bound runs
    /// per chunk of 1024 exponents, on the chunk the powers are about to read.
    pub fn pows_below(&self, exps: &[u128], bits: u32) -> Vec<K> {
        let w = Self::windows(bits);
        let mut out = vec![one(); exps.len()];
        out.par_chunks_mut(1 << 10).zip(exps.par_chunks(1 << 10)).for_each(|(o, e)| {
            Self::assert_below(e, w);
            let (o4, ot) = o.split_at_mut(o.len() / 4 * 4);
            let (e4, et) = e.split_at(o4.len());
            for (o, e) in o4.chunks_exact_mut(4).zip(e4.chunks_exact(4)) {
                o.copy_from_slice(&self.pow4_in([e[0], e[1], e[2], e[3]], w));
            }
            for (o, &e) in ot.iter_mut().zip(et) {
                *o = self.pow_in(e, w);
            }
        });
        out
    }

    /// g^e for every exponent, in parallel.
    pub fn pows(&self, exps: &[u128]) -> Vec<K> {
        self.pows_below(exps, 128)
    }
}

#[cfg(test)]
mod speed {
    use super::GENERATOR;
    use crate::protocol::K;
    use jolt_algebra::Ring;
    use std::time::Instant;

    /// Latency vs throughput of square and multiply (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn square_and_mul_latency_vs_throughput() {
        const N: usize = 20_000_000;
        let mut x = GENERATOR;
        let t = Instant::now();
        for _ in 0..N {
            x = x.square();
        }
        let chain = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let mut v = [GENERATOR, GENERATOR.square(), K::from_raw(3), K::from_raw(5), K::from_raw(7), K::from_raw(11), K::from_raw(13), K::from_raw(17)];
        let t = Instant::now();
        for _ in 0..N / 8 {
            for y in v.iter_mut() {
                *y = y.square();
            }
        }
        let tp = t.elapsed().as_secs_f64() * 1e9 / N as f64;
        let g = GENERATOR;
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
