// SPDX-License-Identifier: MIT OR Apache-2.0
// Portions adapted from albert-garreta/BitZ-pcs `src/bitz/fold.rs` @ 318ea393d124a933e64b69a8bea0c0c4d91add0a (MIT,
// "Copyright (c) 2026 The BitZ authors"; licence text in `prime.rs`): the digit-table fold (subset sums of the
// row weights per 4-bit digit, one lookup per digit and column) and the verifier's range and reconstruction
// checks. Rewritten for binary-jolt (2026): word-major bit storage, weights split into 64-bit lanes with
// exact u128 accumulators, the Method-2 CRT messages, and K-element transport.

//! The integer column folds of BitZ's Round 2 (eq. (38)–(39)) and the values the proof carries.
//!
//! For row weights γ_b (naturals) the fold of column c is F_c = Σ_b γ_b·bit(b, c), an exact natural. The prover
//! computes every fold in one pass per weight set: per word row (64 rows), sixteen 16-entry tables of subset sums
//! of the rows' weights (one per 4-bit digit), then one lookup per digit and column. Weights are split into 64-bit
//! lanes and each lane accumulates in a u128, so sums stay exact for t ≤ 64.
//!
//! **Messages.**
//! - Round 1: µ′ = Σ_c u2[c]·F_c as [`MU_PRIME_LIMBS`] K elements (128-bit little-endian limbs), then, after q′,
//!   the folds µ_c = Σ_b (γ_b mod q′)·bit(b, c) < ℓ₁·q′ < 2^128, one K each.
//! - Method 2: m_c = F_c mod (2^128 − 1), one K each, then ν_c = Σ_b (γ_b mod ℓ₁)·bit(b, c) ≤ ℓ₁(ℓ₁ − 1), packed
//!   ⌊128 / 2t⌋ per K. The verifier rebuilds F_c from (m_c, ν_c) by CRT (gcd(ℓ₁, 2^128 − 1) = 1).

use super::arith::{mul_wide, Mont, Nat};
use super::bits::BitMatrix;
use crate::protocol::{Error, Result, K};
use rayon::prelude::*;

/// K elements carrying µ′ (384 bits ≥ 1 + t + s + 256 for t + s ≤ 127).
pub const MU_PRIME_LIMBS: usize = 3;

/// Σ_b w[b][j]·bit(b, c) for every column c and lane j < L (u128 accumulators; exact while 64 + t ≤ 128).
pub fn fold_lanes<const L: usize>(bits: &BitMatrix, w: &[[u64; L]]) -> Vec<[u128; L]> {
    assert_eq!(w.len(), bits.rows());
    let ncols = bits.cols();
    let word_rows = bits.word_rows();
    // Word rows per task: enough tasks for every thread, few enough that the per-task accumulators are reused.
    let per_task = word_rows.div_ceil(4 * rayon::current_num_threads()).max(1);
    let partial = (0..word_rows.div_ceil(per_task))
        .into_par_iter()
        .map(|task| {
            let mut acc = vec![[0u128; L]; ncols];
            // tables[d][v][j] = Σ_{i ∈ v} w[64·wr + 4d + i][j].
            let mut tables = vec![[[0u128; L]; 16]; 16];
            for wr in task * per_task..((task + 1) * per_task).min(word_rows) {
                for (d, tab) in tables.iter_mut().enumerate() {
                    for v in 1..16usize {
                        let low = v & (v - 1);
                        let row = &w[64 * wr + 4 * d + v.trailing_zeros() as usize];
                        for j in 0..L {
                            tab[v][j] = tab[low][j] + row[j] as u128;
                        }
                    }
                }
                for (a, &x) in acc.iter_mut().zip(bits.word_row(wr)) {
                    if x == 0 {
                        continue;
                    }
                    for (d, tab) in tables.iter().enumerate() {
                        let e = &tab[((x >> (4 * d)) & 15) as usize];
                        for j in 0..L {
                            a[j] = a[j].wrapping_add(e[j]);
                        }
                    }
                }
            }
            acc
        })
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                for j in 0..L {
                    x[j] = x[j].wrapping_add(y[j]);
                }
            }
            a
        });
    partial.unwrap_or_else(|| vec![[0u128; L]; ncols])
}

/// The 64-bit lanes (lo, hi) of 128-bit weights.
pub fn split_weights(w: &[u128]) -> Vec<[u64; 2]> {
    w.iter().map(|&x| [x as u64, (x >> 64) as u64]).collect()
}

/// lo_sum + 2^64·hi_sum as (lo, hi) 128-bit halves.
#[inline]
pub fn join_lanes(lo_sum: u128, hi_sum: u128) -> (u128, u128) {
    let (lo, c) = lo_sum.overflowing_add(hi_sum << 64);
    (lo, (hi_sum >> 64) + c as u128)
}

/// Exact folds F_c of 128-bit weights, as (lo, hi) halves.
pub fn exact_folds(bits: &BitMatrix, w: &[u128]) -> Vec<(u128, u128)> {
    fold_lanes::<2>(bits, &split_weights(w)).into_iter().map(|[l, h]| join_lanes(l, h)).collect()
}

/// x mod (2^128 − 1) for x = lo + 2^128·hi (hi < 2^64), canonical in [0, 2^128 − 1).
#[inline]
pub fn mod_mersenne128(lo: u128, hi: u128) -> u128 {
    let (s, c) = lo.overflowing_add(hi);
    let s = s + c as u128; // no overflow: c = 1 implies s < hi < 2^64
    if s == u128::MAX {
        0
    } else {
        s
    }
}

/// Round 1's µ′ = Σ_c u2[c]·F_c.
pub fn mu_prime(col_weights: &[u128], folds: &[(u128, u128)]) -> Nat {
    let mut acc = Nat::zero();
    for (&u, &(lo, hi)) in col_weights.iter().zip(folds) {
        acc.add_product(u, lo);
        acc.add_assign(&Nat::from_u128(u).mul_u128(hi).shl(128));
    }
    acc
}

/// The largest µ′ the verifier accepts: ℓ·(q − 1)².
pub fn mu_prime_bound(q: u128, log_bits: usize) -> Nat {
    let (lo, hi) = mul_wide(q - 1, q - 1);
    Nat::from_parts(lo, hi).shl(log_bits)
}

pub fn encode_mu_prime(mu: &Nat) -> Vec<K> {
    mu.to_u128s(MU_PRIME_LIMBS).expect("µ′ fits 384 bits").into_iter().map(K::from_raw).collect()
}

pub fn decode_mu_prime(v: &[K]) -> Nat {
    Nat::from_u128s(&v.iter().map(|x| x.to_raw()).collect::<Vec<_>>())
}

/// Σ_c w[c]·x[c] mod q (w, x any naturals below 2^128).
pub fn dot_mod(m: &Mont, w: &[u128], x: &[u128]) -> u128 {
    w.par_iter().zip(x.par_iter()).with_min_len(1 << 10).map(|(&a, &b)| m.mul(a, b)).reduce(|| 0, |a, b| m.add(a, b))
}

/// Bits of a packed ν value: ν ≤ ℓ₁(ℓ₁ − 1) < 2^(2t).
pub fn nu_bits(t: usize) -> usize {
    2 * t
}

/// ν values per K element.
pub fn nu_per_elem(t: usize) -> usize {
    128 / nu_bits(t)
}

/// ν values packed into K elements (`nu_per_elem` per element, low first).
pub fn pack_nu(t: usize, nu: &[u128]) -> Vec<K> {
    let (bits, per) = (nu_bits(t), nu_per_elem(t));
    nu.chunks(per).map(|ch| K::from_raw(ch.iter().enumerate().fold(0u128, |acc, (i, &v)| acc | (v << (bits * i))))).collect()
}

/// K elements needed for `n` ν values.
pub fn nu_elems(t: usize, n: usize) -> usize {
    n.div_ceil(nu_per_elem(t))
}

/// The ν values from their packing; rejects set bits above the last value of each element.
pub fn unpack_nu(t: usize, n: usize, packed: &[K]) -> Result<Vec<u128>> {
    let (bits, per) = (nu_bits(t), nu_per_elem(t));
    let mask = (1u128 << bits) - 1;
    let mut out = Vec::with_capacity(n);
    for (k, x) in packed.iter().enumerate() {
        let raw = x.to_raw();
        let here = per.min(n - k * per);
        if here * bits < 128 && raw >> (here * bits) != 0 {
            return Err(Error::Reject("bitz: non-canonical ν packing"));
        }
        for i in 0..here {
            out.push((raw >> (bits * i)) & mask);
        }
    }
    Ok(out)
}

/// Method 2: F_c mod q from m_c = F_c mod (2^128 − 1) and ν_c = F_c mod ℓ₁ (as the exact ν fold), by CRT:
/// F_c = m_c + (2^128 − 1)·k with k = (m_c − ν_c) mod ℓ₁, since 2^128 − 1 ≡ −1 (mod ℓ₁).
#[inline]
pub fn crt_mod_q(m: &Mont, m_c: u128, nu_c: u128, t: usize) -> u128 {
    let k = m_c.wrapping_sub(nu_c) & ((1u128 << t) - 1);
    let mersenne_q = u128::MAX % m.modulus();
    m.add(m_c, m.mul(mersenne_q, k))
}

/// The exact F_c from (m_c, ν_c) (oracle and tests): (lo, hi) halves.
pub fn crt_exact(m_c: u128, nu_c: u128, t: usize) -> (u128, u128) {
    let k = m_c.wrapping_sub(nu_c) & ((1u128 << t) - 1);
    // m + (2^128 − 1)·k = m − k + 2^128·k.
    let (lo, borrow) = m_c.overflowing_sub(k);
    (lo, k - borrow as u128)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::arith::FP128;
    use crate::protocol::TestRng;

    fn wide(rng: &mut TestRng) -> u128 {
        ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128
    }

    #[test]
    fn folds_match_the_bit_walk() {
        let mut rng = TestRng(31);
        for (t, s) in [(6usize, 0usize), (6, 3), (7, 1), (9, 4), (10, 6)] {
            let bits = BitMatrix::from_fn(t, s, |b, c| (b * 7 + c * 13 + (b * c) % 11) % 3 == 0);
            let w: Vec<u128> = (0..1 << t).map(|_| wide(&mut rng)).collect();
            let got = exact_folds(&bits, &w);
            for c in 0..1 << s {
                let mut want = Nat::zero();
                for b in 0..1 << t {
                    if bits.bit(b, c) {
                        want.add_u128(w[b]);
                    }
                }
                assert_eq!(Nat::from_parts(got[c].0, got[c].1), want, "t {t} s {s} c {c}");
            }
        }
    }

    #[test]
    fn mersenne_and_crt_reconstruct_exact_folds() {
        let mut rng = TestRng(32);
        let t = 9;
        let m = Mont::new(FP128);
        for _ in 0..500 {
            // F = lo + 2^128 hi with hi < 2^t (a fold of ℓ₁ weights below 2^128).
            let (lo, hi) = (wide(&mut rng), (rng.next_u64() as u128) & ((1 << t) - 1));
            let m_c = mod_mersenne128(lo, hi);
            let nu = lo & ((1 << t) - 1); // F mod ℓ₁ (ℓ₁ | 2^128)
            assert_eq!(crt_exact(m_c, nu, t), (lo, hi));
            assert_eq!(crt_mod_q(&m, m_c, nu, t), Nat::from_parts(lo, hi).rem(&m));
        }
        assert_eq!(mod_mersenne128(u128::MAX, 0), 0);
        assert_eq!(mod_mersenne128(u128::MAX, 1), 1);
    }

    #[test]
    fn nu_packing_round_trips_and_rejects_padding() {
        let t = 17;
        let nu: Vec<u128> = (0..10u128).map(|i| (i * 0x1_2345_6789) & ((1 << 34) - 1)).collect();
        let packed = pack_nu(t, &nu);
        assert_eq!(packed.len(), nu_elems(t, nu.len()));
        assert_eq!(unpack_nu(t, nu.len(), &packed).unwrap(), nu);
        let mut bad = packed.clone();
        let last = bad.len() - 1;
        bad[last] = K::from_raw(bad[last].to_raw() | (1u128 << 127));
        assert!(unpack_nu(t, nu.len(), &bad).is_err());
    }

    #[test]
    fn mu_prime_is_the_exact_double_sum() {
        let mut rng = TestRng(33);
        let folds: Vec<(u128, u128)> = (0..8).map(|_| (wide(&mut rng), rng.next_u64() as u128 & 0xffff)).collect();
        let u: Vec<u128> = (0..8).map(|_| wide(&mut rng)).collect();
        let mut want = Nat::zero();
        for (&uc, &(lo, hi)) in u.iter().zip(&folds) {
            want.add_assign(&Nat::from_parts(lo, hi).mul_u128(uc));
        }
        assert_eq!(mu_prime(&u, &folds), want);
        let enc = encode_mu_prime(&want);
        assert_eq!(decode_mu_prime(&enc), want);
        assert!(want <= mu_prime_bound(u128::MAX, 3 + 16));
    }
}
