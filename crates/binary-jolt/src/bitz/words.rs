// SPDX-License-Identifier: MIT OR Apache-2.0
//! Design A's view of BitZ (study §3.2): word columns of an M table and F_p claims on their integer values.
//!
//! **Layout.** For `nw = 2^v` word columns of 2^ℓ rows (MUL's a, b, lo, hi: nw = 4), the bit matrix has
//! 64·nw·2^ℓ bits; row index b = f + 64·w + 64·nw·j_low (bit f of word w of M row j) and column c = j_high, with
//! j = j_low + 2^(t − 6 − v)·c. The bit point of a [`super::BitClaim`] is then its first 6 coordinates, the word
//! selector point the next v, and the M-row point everything after ([`split_point`]): one bit point and one row
//! point for every word the claim covers.
//!
//! **Claim.** Given the zerocheck's point r ∈ F_p^ℓ and claimed values W̃_w(r) (integer words read in F_p), and
//! batching coefficients λ ∈ F_p^nw drawn after them, Σ_w λ_w·W̃_w(r) = Σ_{b,c} u1[b]·u2[c]·bit(b, c) with
//! u1[f + 64w + 64·nw·j_low] = 2^f·λ_w·eq_p(r_low, j_low) and u2[c] = eq_p(r_high, c), all mod p ([`word_claim`]).

use super::arith::{add_mod, Mont};
use super::bits::{BitMatrix, WORD_ROWS};
use super::LinearClaim;
use crate::protocol::K;
use rayon::prelude::*;

/// The bit matrix of `words` (nw columns of 2^ℓ words each, nw a power of two) with 2^t rows.
pub fn word_matrix(words: &[&[u64]], t: usize) -> BitMatrix {
    let nw = words.len();
    assert!(nw.is_power_of_two() && words.iter().all(|w| w.len() == words[0].len() && w.len().is_power_of_two()));
    let v = nw.trailing_zeros() as usize;
    let ell = words[0].len().trailing_zeros() as usize;
    assert!(t >= 6 + v && t <= 6 + v + ell, "rows must hold whole words of every column");
    let s = 6 + v + ell - t;
    let low = 1usize << (t - 6 - v);
    let cols = 1usize << s;
    let mut out = vec![0u64; (1usize << (t + s)) / WORD_ROWS];
    out.par_chunks_mut(cols).enumerate().for_each(|(wr, row)| {
        let (w, j_low) = (wr % nw, wr / nw);
        for (c, x) in row.iter_mut().enumerate() {
            *x = words[w][j_low + low * c];
        }
    });
    BitMatrix::from_words(t, s, out)
}

/// eq(r, x) mod p for every x ∈ {0,1}^len(r), r low first (canonical residues; one Montgomery product per entry:
/// a canonical a times r_i in Montgomery form is a·r_i mod p).
pub fn eq_table_p(m: &Mont, r: &[u128]) -> Vec<u128> {
    let q = m.modulus();
    let mut t = vec![1u128 % q; 1 << r.len()];
    for (i, &ri) in r.iter().enumerate() {
        let half = 1usize << i;
        let r_m = m.to_m(ri);
        let (lo, hi) = t.split_at_mut(half);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            *b = m.mul_m(*a, r_m);
            // The siblings sum to their parent: a * (1 - r) = a - a * r.
            *a = if *a >= *b { *a - *b } else { q - (*b - *a) };
        }
    }
    t
}

/// The linear claim of Σ_w λ_w·W̃_w(r) = Σ_w λ_w·values[w] (mod p) on [`word_matrix`]'s bits with 2^t rows.
pub fn word_claim(m: &Mont, r: &[u128], lambda: &[u128], values: &[u128], t: usize) -> LinearClaim {
    assert_eq!(values.len(), lambda.len());
    let q = m.modulus();
    let weights: Vec<[u128; 64]> = lambda.iter().map(|&l| {
        let mut weight = l % q;
        std::array::from_fn(|_| {
            let current = weight;
            weight = add_mod(weight, weight, q);
            current
        })
    }).collect();
    let target = lambda.iter().zip(values).fold(0u128, |acc, (&l, &x)| m.add(acc, m.mul(l, x)));
    bit_claim(m, r, &weights, target, t)
}

/// The linear claim Σ_{w,f} weights[w][f]·bit~_{w,f}(r) = target (mod p) on [`word_matrix`]'s bits with 2^t rows,
/// for arbitrary per-bit weights (canonical residues): u1[f + 64w + 64·nw·j_low] = weights[w][f]·eq_p(r_low, j_low)
/// and u2[c] = eq_p(r_high, c). This is the form of fpcheck's combined claim ([`crate::fpcheck::BitClaim`]: the
/// word weights 2^f·ρ plus the parity inputs' single-bit weights), and [`word_claim`] is its 2^f·λ_w case.
pub fn bit_claim(m: &Mont, r: &[u128], weights: &[[u128; 64]], target: u128, t: usize) -> LinearClaim {
    let nw = weights.len();
    assert!(nw.is_power_of_two());
    let v = nw.trailing_zeros() as usize;
    assert!(t >= 6 + v, "rows must hold whole words of every column");
    let low_bits = t - 6 - v;
    assert!(low_bits <= r.len());
    let (el, eh) = (eq_table_p(m, &r[..low_bits]), eq_table_p(m, &r[low_bits..]));
    // Row f + 64w + 64·nw·j is weights[w][f]·el[j]: the weights in Montgomery form times the canonical el[j] give the
    // canonical product with one Montgomery multiplication (the verifier computes 2^t of them).
    let wm: Vec<u128> = weights.iter().flat_map(|w| w.iter().map(|&x| m.to_m(x))).collect();
    let mut rows = vec![0u128; 1 << t];
    rows.par_chunks_mut(wm.len()).zip(el.par_iter()).with_min_len(1 << 4).for_each(|(chunk, &e)| {
        for (o, &w) in chunk.iter_mut().zip(&wm) {
            *o = m.mul_m(w, e);
        }
    });
    LinearClaim { rows, cols: eh, target }
}

/// (bit point, word-selector point, M-row point) of a bit claim's point for nw = 2^v word columns.
pub fn split_point(point: &[K], v: usize) -> (&[K], &[K], &[K]) {
    (&point[..6], &point[6..6 + v], &point[6 + v..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::arith::{Nat, FP128};
    use crate::bitz::{prove, verify, Method, Params};
    use crate::eq::eq_table;
    use crate::protocol::{jt, TestRng};

    /// W̃(r) mod p of one word column, directly.
    fn word_mle(m: &Mont, r: &[u128], w: &[u64]) -> u128 {
        let e = eq_table_p(m, r);
        w.iter().zip(&e).fold(0u128, |acc, (&x, &ej)| m.add(acc, m.mul(x as u128, ej)))
    }

    /// Arbitrary per-bit weights (fpcheck's combined claim): the claim is the exact weighted bit sum, and it proves.
    #[test]
    fn bit_claims_with_arbitrary_weights_prove() {
        let m = Mont::new(FP128);
        let mut rng = TestRng(0xb17);
        let ell = 5;
        let cols: Vec<Vec<u64>> = (0..4).map(|_| (0..1 << ell).map(|_| rng.next_u64()).collect()).collect();
        let words: Vec<&[u64]> = cols.iter().map(|c| c.as_slice()).collect();
        let wide = |rng: &mut TestRng| (((rng.next_u64() as u128) << 64) | rng.next_u64() as u128) % FP128;
        let r: Vec<u128> = (0..ell).map(|_| wide(&mut rng)).collect();
        let weights: Vec<[u128; 64]> = (0..4).map(|_| std::array::from_fn(|_| wide(&mut rng))).collect();
        // Σ_{w,f} weights[w][f]·bit~_{w,f}(r), directly.
        let e = eq_table_p(&m, &r);
        let mut target = 0u128;
        for (col, wt) in words.iter().zip(&weights) {
            for (j, &x) in col.iter().enumerate() {
                for (f, &wf) in wt.iter().enumerate() {
                    if (x >> f) & 1 == 1 {
                        target = m.add(target, m.mul(wf, e[j]));
                    }
                }
            }
        }
        for t in [8usize, 9] {
            let bits = word_matrix(&words, t);
            let claim = bit_claim(&m, &r, &weights, target, t);
            let p = Params::new(t, bits.log_cols(), Method::Round1);
            let mut tr = jt::prover(b"bit-claim");
            let (out, _) = prove(&mut tr, &p, &claim, &bits).unwrap();
            let mut v = jt::verifier(b"bit-claim", tr.narg());
            assert_eq!(verify(&mut v, &p, &claim).unwrap(), out);
            // A wrong target is rejected.
            let bad = bit_claim(&m, &r, &weights, m.add(target, 1), t);
            let mut v = jt::verifier(b"bit-claim", tr.narg());
            assert!(verify(&mut v, &p, &bad).is_err(), "t {t}");
        }
    }

    #[test]
    fn word_claims_prove_and_split_into_one_row_point() {
        let m = Mont::new(FP128);
        let mut rng = TestRng(0xa11);
        let ell = 6;
        let cols: Vec<Vec<u64>> = (0..4).map(|_| (0..1 << ell).map(|_| rng.next_u64()).collect()).collect();
        let words: Vec<&[u64]> = cols.iter().map(|c| c.as_slice()).collect();
        let wide = |rng: &mut TestRng| (((rng.next_u64() as u128) << 64) | rng.next_u64() as u128) % FP128;
        let r: Vec<u128> = (0..ell).map(|_| wide(&mut rng)).collect();
        let values: Vec<u128> = words.iter().map(|w| word_mle(&m, &r, w)).collect();
        let lambda: Vec<u128> = (0..4).map(|_| wide(&mut rng)).collect();
        for method in [Method::Round1, Method::Method2] {
            for t in [8usize, 10] {
                let bits = word_matrix(&words, t);
                let claim = word_claim(&m, &r, &lambda, &values, t);
                // The claim is the bits' weighted sum (exact naturals reduced mod p).
                let mut want = Nat::zero();
                for c in 0..bits.cols() {
                    for b in 0..bits.rows() {
                        if bits.bit(b, c) {
                            want.add_assign(&Nat::from_u128(claim.rows[b]).mul_u128(claim.cols[c]));
                        }
                    }
                }
                assert_eq!(want.rem(&m), claim.target, "t {t}");
                let p = Params::new(t, bits.log_cols(), method);
                let mut tr = jt::prover(b"design-a");
                let (out, _) = prove(&mut tr, &p, &claim, &bits).unwrap();
                let mut v = jt::verifier(b"design-a", tr.narg());
                assert_eq!(verify(&mut v, &p, &claim).unwrap(), out);
                // One bit point and one row point for the four words: the claim's value is the selector-weighted
                // sum of each word's bit extension at (bit point, row point).
                let (fp, sp, rp) = split_point(&out.point, 2);
                let (ef, er, es) = (eq_table(fp), eq_table(rp), eq_table(sp));
                let per_word: Vec<K> = (0..4)
                    .map(|w| {
                        let mut acc = K::from_raw(0);
                        for (j, &x) in words[w].iter().enumerate() {
                            for f in 0..64 {
                                if (x >> f) & 1 == 1 {
                                    acc += ef[f] * er[j];
                                }
                            }
                        }
                        acc
                    })
                    .collect();
                let combined = (0..4).fold(K::from_raw(0), |a, w| a + es[w] * per_word[w]);
                assert_eq!(combined, out.value, "{method:?} t {t}");
            }
        }
    }
}
