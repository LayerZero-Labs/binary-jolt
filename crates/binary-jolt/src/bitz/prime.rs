// SPDX-License-Identifier: MIT OR Apache-2.0
// Portions adapted from albert-garreta/BitZ-pcs `src/prime_sampling.rs` and `vendor/field/src/prime/sampling.rs`
// @ 318ea393d124a933e64b69a8bea0c0c4d91add0a (MIT, "Copyright (c) 2026 The BitZ authors"; the vendored field crate
// is MIT OR Apache-2.0): fresh uniform candidates per draw, trial division, then Miller–Rabin with drawn bases and a
// whole-search error budget. Rewritten for binary-jolt (2026): a SHA3-256 counter stream from one transcript
// seed instead of a transcript-wide byte source, Montgomery arithmetic from `arith.rs`, and the κ₀ / grinding
// bookkeeping of the BitZ paper's Lemma 4.3 (ePrint 2026/2141) with Dusart's prime-counting bounds.
//
// MIT License, Copyright (c) 2026 The BitZ authors. Permission is hereby granted, free of charge, to any person
// obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software
// without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions: The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
// KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
// PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
// IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

//! Round 1's projection prime q′ (BitZ Construction 4.4, Lemma 4.3) and its soundness bookkeeping.
//!
//! **Sampling.** The verifier draws one K challenge, the seed, right after the Round-1 grinding step. Both
//! parties then derive the same q′ from it: a SHA3-256 counter stream `H(DOMAIN ‖ seed ‖ i)` yields uniform odd
//! candidates in [2^a, 2^b) (a fresh draw per candidate, never "next prime after a start", which is not
//! uniform); the first candidate that passes trial division and [`MR_ROUNDS`] Miller–Rabin rounds with bases
//! drawn from the same stream is q′. With the seed uniform and the stream a random oracle, q′ is uniform over
//! the primes P of [2^a, 2^b), up to the probability that Miller–Rabin accepts a composite, at most
//! [`MAX_CANDIDATES`]·4^(−MR_ROUNDS) = 2^(−148) over the whole search. A search that finds no prime in
//! [`MAX_CANDIDATES`] candidates fails (probability below 2^(−140) at our widths); the prover then cannot
//! finish and the verifier rejects.
//!
//! **κ₀.** If the prover's integer µ′ differs from the true ⟨lift(u⁽¹⁾) ⊗ lift(u⁽²⁾), bits⟩, the difference D
//! satisfies 0 < |D| ≤ N = 2·ℓ·(q − 1)² (both are range-checked naturals), so at most ⌊log₂ N / a⌋ distinct
//! primes ≥ 2^a divide it. The projection hides the cheat with probability κ₀ = ⌊log₂ N / a⌋ / |P| per seed
//! (Lemma 4.3 with k = 0). |P| is bounded below with Dusart's bounds π(x) ≥ x/ln x·(1 + 1/ln x) (x ≥ 599)
//! and π(x) ≤ x/ln x·(1 + 1.2762/ln x) (x > 1). κ₀ also counts a composite q′ ([`LOG2_MR_ERROR`]). The seed is
//! one oracle query of loss 1/κ₀, so the site grinds ⌈128 + log₂ κ₀⌉ bits ([`round1_params`]).
//!
//! **Assumptions.** q′ is uniform over P only if the SHA3-256 counter stream is modelled as a random oracle, a
//! second one besides the transcript sponge (classical XOF-ROM for both). The search failure (below 2^(−140))
//! affects completeness only.
//!
//! **Fold bound.** b = 128 − t, so (q′ − 1)·ℓ₁ < 2^128 − 1 = ord(g): the exponent equalities of the folds are
//! equalities over Z (BitZ Theorem 4.7, eq. (45)).

use super::arith::{mul_wide, Mont};
use sha3::Digest;

/// Miller–Rabin rounds per candidate (BitZ-pcs's policy at 128 bits with 2^12 candidates: ⌈(144 + 12)/2⌉ = 78).
pub const MR_ROUNDS: usize = 80;
/// Candidates drawn before the search gives up.
pub const MAX_CANDIDATES: usize = 1 << 12;
/// log₂ of the probability that Miller–Rabin accepts a composite anywhere in the search: at most
/// [`MAX_CANDIDATES`]·4^(−[`MR_ROUNDS`]) = 2^(12 − 160). [`round1_params`] adds it to κ₀.
pub const LOG2_MR_ERROR: f64 = -148.0;

/// Domain separator of the q′ stream.
const DOMAIN: &[u8] = b"magnetar/bitz/round1-prime/v1";

/// Odd primes below 1000, for trial division.
fn small_primes() -> &'static [u32] {
    static P: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    P.get_or_init(|| (3u32..1000).step_by(2).filter(|&n| (3..n).step_by(2).take_while(|d| d * d <= n).all(|d| n % d != 0)).collect())
}

/// Whether odd n > 3 passes Miller–Rabin for base `base` (2 ≤ base ≤ n − 2).
fn mr_round(m: &Mont, n: u128, d: u128, r: u32, base: u128) -> bool {
    let one = m.one_m();
    let minus_one = m.to_m(n - 1);
    let mut x = m.to_m(m.pow(base, d));
    if x == one || x == minus_one {
        return true;
    }
    for _ in 1..r {
        x = m.mul_m(x, x);
        if x == minus_one {
            return true;
        }
        if x == one {
            return false;
        }
    }
    false
}

/// n − 1 = d·2^r with d odd.
fn split(n: u128) -> (u128, u32) {
    let r = (n - 1).trailing_zeros();
    ((n - 1) >> r, r)
}

/// Trial division by the odd primes below 1000: `Some(is_prime)` when it decides, `None` otherwise.
fn trial(n: u128) -> Option<bool> {
    if n < 2 {
        return Some(false);
    }
    if n % 2 == 0 {
        return Some(n == 2);
    }
    for &p in small_primes() {
        let p = p as u128;
        if n == p {
            return Some(true);
        }
        if n % p == 0 {
            return Some(false);
        }
    }
    if n < 1_000_000 {
        return Some(true);
    }
    None
}

/// Miller–Rabin with the given bases (each reduced into [2, n − 2]) after trial division.
pub fn is_probable_prime(n: u128, bases: impl IntoIterator<Item = u128>) -> bool {
    if let Some(answer) = trial(n) {
        return answer;
    }
    let m = Mont::new(n);
    let (d, r) = split(n);
    bases.into_iter().all(|b| mr_round(&m, n, d, r, 2 + b % (n - 3)))
}

/// The SHA3-256 counter stream of one seed.
struct Stream {
    seed: [u8; 16],
    counter: u64,
    buf: [u8; 32],
    used: usize,
}

impl Stream {
    fn new(seed: u128) -> Self {
        Stream { seed: seed.to_le_bytes(), counter: 0, buf: [0; 32], used: 32 }
    }

    fn byte(&mut self) -> u8 {
        if self.used == 32 {
            let mut h = sha3::Sha3_256::new();
            h.update(DOMAIN);
            h.update(self.seed);
            h.update(self.counter.to_le_bytes());
            self.buf.copy_from_slice(&h.finalize());
            self.counter += 1;
            self.used = 0;
        }
        self.used += 1;
        self.buf[self.used - 1]
    }

    fn u128(&mut self) -> u128 {
        let mut b = [0u8; 16];
        b.iter_mut().for_each(|x| *x = self.byte());
        u128::from_le_bytes(b)
    }
}

/// (lo + 2^128·hi) mod m for any m > 0, bit by bit (m may be even).
fn rem256(lo: u128, hi: u128, m: u128) -> u128 {
    let mut acc = 0u128;
    for word in [hi, lo] {
        for i in (0..128).rev() {
            acc = super::arith::add_mod(acc, acc, m);
            acc = super::arith::add_mod(acc, (word >> i) & 1, m);
        }
    }
    acc
}

/// A sampled projection prime and how many candidates it took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampled {
    pub q: u128,
    pub candidates: usize,
}

/// q′ from `seed`: the first candidate of the seed's stream, uniform odd in [2^a, 2^b), that passes trial
/// division and [`MR_ROUNDS`] Miller–Rabin rounds with stream-drawn bases (each a 256-bit draw reduced modulo
/// n − 3, so its bias is below 2^(b − 256)). `None` after [`MAX_CANDIDATES`] candidates.
pub fn sample_prime(seed: u128, a: u32, b: u32) -> Option<Sampled> {
    assert!(20 <= a && a < b && b <= 127, "prime interval [2^{a}, 2^{b})");
    let mut s = Stream::new(seed);
    for candidates in 1..=MAX_CANDIDATES {
        let n = loop {
            let c = (s.u128() >> (128 - b)) | 1;
            if c >> a != 0 {
                break c;
            }
        };
        let prime = match trial(n) {
            Some(answer) => answer,
            None => {
                let m = Mont::new(n);
                let (d, r) = split(n);
                (0..MR_ROUNDS).all(|_| {
                    let (lo, hi) = (s.u128(), s.u128());
                    mr_round(&m, n, d, r, 2 + rem256(lo, hi, n - 3))
                })
            }
        };
        if prime {
            return Some(Sampled { q: n, candidates });
        }
    }
    None
}

/// ln π lower / upper bounds (Dusart 2010) at x = 2^k, as f64 in log2.
fn log2_pi_lower(k: u32) -> f64 {
    let ln_x = k as f64 * std::f64::consts::LN_2;
    k as f64 - ln_x.log2() + (1.0 + 1.0 / ln_x).log2()
}

fn log2_pi_upper(k: u32) -> f64 {
    let ln_x = k as f64 * std::f64::consts::LN_2;
    k as f64 - ln_x.log2() + (1.0 + 1.2762 / ln_x).log2()
}

/// log₂ of a lower bound on the number of primes in [2^a, 2^b).
pub fn log2_primes_between(a: u32, b: u32) -> f64 {
    assert!(a >= 10 && b > a);
    let (hi, lo) = (log2_pi_lower(b), log2_pi_upper(a));
    hi + (1.0 - 2f64.powf(lo - hi)).log2()
}

/// Round 1's parameters for a claim modulus q (`log2_q` = ⌈log₂ q⌉) on ℓ = 2^log_bits bits with ℓ₁ = 2^t rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Round1Params {
    /// q′ ∈ [2^a, 2^b).
    pub a: u32,
    pub b: u32,
    /// log₂ κ₀ (negative).
    pub log2_kappa0: f64,
    /// ⌈128 + log₂ κ₀⌉ grinding bits before the seed.
    pub grind_bits: u32,
}

/// b = 128 − t and the a that minimises κ₀ = ⌊log₂ N / a⌋ / |P| with N = 2^(1 + log_bits + 2·log2_q) (a bound on
/// 2ℓ(q − 1)²). Ties keep the smallest κ₀ found scanning a upwards.
pub fn round1_params(t: usize, log_bits: usize, log2_q: u32) -> Round1Params {
    let b = 128 - t as u32;
    let log2_n = 1 + log_bits as u32 + 2 * log2_q;
    let mut best: Option<(u32, f64)> = None;
    for a in (b / 2).max(20)..b {
        let count = (log2_n / a).max(1);
        let k = (count as f64).log2() - log2_primes_between(a, b);
        if best.is_none_or(|(_, bk)| k < bk) {
            best = Some((a, k));
        }
    }
    let (a, log2_projection) = best.expect("an interval");
    // A composite q′ passes Miller–Rabin with probability at most 2^(−148) over the whole search: added to κ₀.
    let log2_kappa0 = (2f64.powf(log2_projection) + 2f64.powf(LOG2_MR_ERROR)).log2();
    // A small margin keeps the ceiling honest against floating-point error in the bound.
    let grind_bits = (128.0 + log2_kappa0 + 1e-9).ceil().max(0.0) as u32;
    Round1Params { a, b, log2_kappa0, grind_bits }
}

/// (q − 1)·ℓ₁ < 2^128 − 1: the fold bound of the exponent step (BitZ Theorem 4.7).
pub fn fold_bound_holds(q: u128, t: usize) -> bool {
    let (lo, hi) = mul_wide(q - 1, 1u128 << t);
    hi == 0 && lo < u128::MAX
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::arith::FP128;

    #[test]
    fn primality_matches_known_values() {
        let bases = || (0..MR_ROUNDS as u128).map(|i| i * 7919 + 13);
        for p in [2u128, 3, 5, 7, 97, 997, 1_000_003, (1 << 61) - 1, (1u128 << 89) - 1, (1u128 << 107) - 1, (1u128 << 127) - 1, FP128] {
            assert!(is_probable_prime(p, bases()), "{p}");
        }
        // Composites, including Carmichael numbers and a strong pseudoprime to small bases.
        let spsp = 3_215_031_751u128; // strong pseudoprime to bases 2, 3, 5, 7
        for c in [1u128, 4, 561, 1105, 41041, 825_265, spsp, ((1u128 << 61) - 1) * 1_000_003, (1u128 << 127) - 3, FP128 - 2] {
            assert!(!is_probable_prime(c, bases()), "{c}");
        }
    }

    #[test]
    fn sampled_primes_are_prime_in_range_and_deterministic() {
        for (seed, a, b) in [(1u128, 100u32, 113u32), (2, 97, 111), (u128::MAX, 60, 64), (77, 107, 113)] {
            let s = sample_prime(seed, a, b).expect("a prime");
            assert!(s.q >> a != 0 && s.q >> b == 0);
            assert!(is_probable_prime(s.q, (0..64).map(|i| i * 104_729 + 3)));
            assert_eq!(sample_prime(seed, a, b), Some(s));
            assert_ne!(sample_prime(seed ^ 1, a, b).map(|x| x.q), Some(s.q));
        }
    }

    #[test]
    fn the_miller_rabin_error_is_the_search_bound() {
        assert_eq!(LOG2_MR_ERROR, MAX_CANDIDATES.trailing_zeros() as f64 - 2.0 * MR_ROUNDS as f64);
        // It is in κ₀, and changes no grinding count of the admitted shapes.
        let p = round1_params(17, 30, 128);
        assert!(p.log2_kappa0 > -104.0 && p.log2_kappa0 < -103.0 && p.grind_bits == 25, "{p:?}");
    }

    #[test]
    fn kappa0_matches_the_study() {
        // Study §4.1: ℓ = 2^30, q ≈ 2^128: r₁ = 15 → 23 bits, 17 → 25 bits.
        let p15 = round1_params(15, 30, 128);
        assert_eq!(p15.b, 113);
        assert!(p15.log2_kappa0 < -105.0 && p15.log2_kappa0 > -106.5, "{p15:?}");
        assert_eq!(p15.grind_bits, 23);
        let p17 = round1_params(17, 30, 128);
        assert_eq!((p17.b, p17.grind_bits), (111, 25));
        let p19 = round1_params(19, 30, 128);
        assert_eq!(p19.grind_bits, 27);
        // The prime count bound is close to b·ln2 below 2^b.
        let lp = log2_primes_between(100, 113);
        assert!((lp - (113.0 - (113.0 * std::f64::consts::LN_2).log2())).abs() < 0.1);
    }

    #[test]
    fn fold_bound_is_the_exponent_condition() {
        assert!(fold_bound_holds(1u128 << 113, 15));
        assert!(fold_bound_holds((1u128 << 111) - 1, 17));
        assert!(!fold_bound_holds((1u128 << 111) + 1, 17));
        assert!(!fold_bound_holds((1u128 << 113) + 2, 15));
        assert!(!fold_bound_holds(FP128, 1));
    }
}
