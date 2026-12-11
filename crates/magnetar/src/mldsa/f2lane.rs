// SPDX-License-Identifier: MIT OR Apache-2.0
//! The F2 lane's proof (specs/nullstar/mldsa.md V4.1): the uniform GF(2) R1CS of [`super::f2`] on every call,
//! proved over K = GF(2^128), ending in one evaluation of W's multilinear extension over K.
//!
//! **Statement.** For every call c and row i: A_i(w_c)·B_i(w_c) = C_i(w_c) over GF(2), where A_i(w) = ⊕ bits ⊕ one.
//! In characteristic 2 the XOR is the sum in K, so A_i(w) = Σ_b A[i][b]·w(b) + one_i exactly, and the relation is
//! Σ_{i,c} eq(τ, (i, c))·(A·B + C)(i, c) = 0 for a random τ iff every row holds (Schwartz–Zippel, degree m + b).
//!
//! **Protocol.** After W's commitment and the label:
//! 1. τ ∈ K^(m+b) (loss m + b); m + b rounds of degree 3 (loss 3 each), rows low, calls high; the prover sends
//!    (A·z)~(r), (B·z)~(r), (C·z)~(r) and the verifier checks eq(τ, r)·(a·b + c) against the last claim. The prover
//!    is [`zerocheck_bits`]: A·z, B·z, C·z stay bit-packed for the first rounds and eq is never tabulated in full.
//! 2. γ (loss 2): Σ_b u(b)·W~(b, r_call) = a + γb + γ²c + κ with u(b) = Σ_i eq(r_row, i)·(A + γB + γ²C)[i][b]
//!    and κ the constants' part. u and κ are computed by the verifier from the circuit in O(nonzeros), independent of
//!    the number of calls.
//! 3. The reshape sumcheck over the 21 local variables (degree 2, loss 2 each) reduces it to W~(r* ‖ r_call) = v,
//!    the lane's output claim, opened by W's commitment.

use super::f2::{Circuit, Lin, CALL_LOG};
use crate::field::eq::eq_table_par;
use crate::protocol::{compressed_eval, eq1, grind_bits, one, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use rayon::prelude::*;

pub const LABEL: &[u8] = super::params::F2_LABEL;

/// The lane's output: W~(point) = value, point over W's flat index x + 2^21·c (21 local coordinates, then b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WEval {
    pub point: Vec<K>,
    pub value: K,
}

fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], m: usize, b: usize) {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [CALL_LOG, m, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    tr.label(&v);
}

#[cfg(test)]
#[inline]
fn kb(x: bool) -> K {
    K::from_raw(x as u128)
}

/// Bit tables of A·z, B·z, C·z over x = i + 2^m·c (packed u64).
fn bit_tables(circ: &Circuit, m: usize, calls: &[Vec<u64>]) -> [Vec<u64>; 3] {
    let rows = 1usize << m;
    let words = (rows * calls.len()).div_ceil(64);
    let mk = |sel: fn(&super::f2::Row) -> &Lin| -> Vec<u64> {
        let mut t = vec![0u64; words];
        t.par_chunks_mut(rows / 64).enumerate().for_each(|(wi, chunk)| {
            // chunk wi covers x ∈ [64·wi·(rows/64)...]: one call when rows ≥ 64.
            let c = wi;
            let w = &calls[c];
            for (k, word) in chunk.iter_mut().enumerate() {
                let mut acc = 0u64;
                for j in 0..64 {
                    let i = k * 64 + j;
                    if i < circ.rows.len() && sel(&circ.rows[i]).eval(w) {
                        acc |= 1 << j;
                    }
                }
                *word = acc;
            }
        });
        t
    };
    assert!(rows >= 64);
    [mk(|r| &r.a), mk(|r| &r.b), mk(|r| &r.c)]
}

#[inline]
#[cfg(test)]
fn bit(t: &[u64], x: usize) -> bool {
    (t[x / 64] >> (x % 64)) & 1 == 1
}

fn fold(t: &mut Vec<K>, r: K) {
    let h = t.len() / 2;
    *t = (0..h).into_par_iter().with_min_len(1 << 12).map(|y| t[2 * y] + r * (t[2 * y] + t[2 * y + 1])).collect();
}

/// The verifier-side weights u(b) (2^21 entries) and constant κ from the circuit, at the row point and γ:
/// u = u_A + γ·u_B + γ²·u_C with u_M(b) = Σ_i eq(r_row, i)·M[i][b], one dense accumulator per matrix (3 threads).
pub fn weights(circ: &Circuit, r_row: &[K], gamma: K) -> (Vec<K>, K) {
    let e = eq_table_par(r_row);
    let n = 1usize << CALL_LOG;
    let acc = |sel: fn(&super::f2::Row) -> &Lin| -> (Vec<K>, K) {
        let mut u = vec![zero(); n];
        let mut k = zero();
        for (row, &ei) in circ.rows.iter().zip(&e) {
            let lin = sel(row);
            if lin.one {
                k += ei;
            }
            for &bb in &lin.bits {
                u[bb as usize] += ei;
            }
        }
        (u, k)
    };
    let ((ua, ka), ((ub, kb_), (uc, kc))) =
        rayon::join(|| acc(|r| &r.a), || rayon::join(|| acc(|r| &r.b), || acc(|r| &r.c)));
    let g2 = gamma * gamma;
    let u: Vec<K> = ua.par_iter().zip(ub.par_iter()).zip(uc.par_iter()).with_min_len(1 << 14).map(|((&a, &b), &c)| a + gamma * b + g2 * c).collect();
    (u, ka + gamma * kb_ + g2 * kc)
}

/// Grinding: τ (loss m + b), rounds (3), γ (2), reshape rounds (2).
fn g_tau(l: usize) -> u32 {
    grind_bits(l as u64)
}

/// Prove the circuit on every call (2^b calls, each 2^21 bits), W committed as `commitment`.
pub fn prove<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], circ: &Circuit, calls: &[Vec<u64>]) -> Result<WEval> {
    prove_with(tr, commitment, circ, calls, Prover::Fast)
}

pub(crate) fn prove_with<T: ProverTr + Labeled + ?Sized>(
    tr: &mut T,
    commitment: &[u8],
    circ: &Circuit,
    calls: &[Vec<u64>],
    how: Prover,
) -> Result<WEval> {
    assert!(calls.len().is_power_of_two());
    let b = calls.len().trailing_zeros() as usize;
    let m = circ.log_rows().max(6);
    let l = m + b;
    bind(tr, commitment, m, b);
    tr.grind(g_tau(l));
    let tau = tr.challenges(l);
    let tables = bit_tables(circ, m, calls);
    // Honest check: every row holds on every call (padding rows are 0·0 = 0).
    let [ta, tb, tc] = &tables;
    if ta.par_iter().zip(tb.par_iter()).zip(tc.par_iter()).any(|((&a, &b), &c)| (a & b) ^ c != 0) {
        return Err(Error::Witness("mldsa F2 lane: a row is violated"));
    }
    let (r, [va, vb, vc]) = zerocheck_bits(tr, &tau, tables, zero(), how)?;
    tr.send(&[va, vb, vc]);
    tr.grind(grind_bits(2));
    let gamma = tr.challenge();
    // Reshape: Σ_x u(x)·Wc(x) with Wc = W~(·, r_call).
    let (r_row, r_call) = r.split_at(m);
    let (u, kappa) = weights(circ, r_row, gamma);
    let target = va + gamma * vb + gamma * gamma * vc + kappa;
    let wc = fold_calls_k(calls, r_call);
    let (r_star, v) = reshape_prove(tr, u, wc, target)?;
    Ok(WEval { point: r_star.into_iter().chain(r_call.iter().copied()).collect(), value: v })
}

/// Which zerocheck prover runs (the messages are the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prover {
    /// Bit-packed small rounds, then K tables of 2^(l − SMALL) entries; eq split in two half tables.
    Fast,
    /// The dense prover: every table lifted to K, the full 2^l eq table (test-only reference).
    #[cfg(test)]
    Reference,
}

/// Rounds the zerocheck keeps A, B, C bit-packed before it materializes K tables (at most 5: a round-j lookup table
/// has 2^(2^j) entries).
const SMALL: usize = 5;

/// T[mask] = Σ_{u ∈ mask} e[u], every mask of e.len() ≤ 16 bits.
fn subset_sums(e: &[K]) -> Vec<K> {
    assert!(e.len() <= 16);
    let mut t = vec![zero(); 1 << e.len()];
    for msk in 1..t.len() {
        t[msk] = t[msk & (msk - 1)] + e[msk.trailing_zeros() as usize];
    }
    t
}

/// eq(τ', ·) as two half tables: E(y) = lo[y mod 2^|lo|]·hi[y >> |lo|] (Gruen / split eq).
struct SplitEq {
    lo: Vec<K>,
    hi: Vec<K>,
    nlo: usize,
}

impl SplitEq {
    fn new(tau: &[K]) -> Self {
        let nlo = tau.len() / 2;
        SplitEq { lo: eq_table_par(&tau[..nlo]), hi: eq_table_par(&tau[nlo..]), nlo }
    }
    /// Σ_y E(y)·p(y) for the quadratics p(y) = [p0, p1, p2] (None: zero).
    fn sum<F: Fn(usize) -> Option<[K; 3]> + Sync>(&self, p: F) -> [K; 3] {
        let nlo = self.nlo;
        self.hi
            .par_iter()
            .enumerate()
            .with_min_len((1usize << 12 >> nlo).max(1))
            .map(|(yh, &eh)| {
                let base = yh << nlo;
                let mut acc = [zero(); 3];
                for (yl, &el) in self.lo.iter().enumerate() {
                    if let Some(q) = p(base + yl) {
                        acc[0] += el * q[0];
                        acc[1] += el * q[1];
                        acc[2] += el * q[2];
                    }
                }
                [eh * acc[0], eh * acc[1], eh * acc[2]]
            })
            .reduce(|| [zero(); 3], add3)
    }
}

fn add3(x: [K; 3], y: [K; 3]) -> [K; 3] {
    [x[0] + y[0], x[1] + y[1], x[2] + y[2]]
}

/// p(X) = a(X)·b(X) + c(X) from the values at X = 0, 1: [p0, p1, p2] (three products).
#[inline]
fn quad(a0: K, a1: K, b0: K, b1: K, c0: K, c1: K) -> [K; 3] {
    let p0 = a0 * b0 + c0;
    let p2 = (a0 + a1) * (b0 + b1);
    // p(1) = a1·b1 + c1 = p0 + p1 + p2 (characteristic 2).
    [p0, a1 * b1 + c1 + p0 + p2, p2]
}

/// The zerocheck Σ_x eq(τ, x)·(A·B + C)(x) = claim over l = |τ| variables (low first) for bit tables A, B, C
/// (2^l bits each, packed u64); returns the point r and (A~(r), B~(r), C~(r)). Each round sends (c0, c2, c3) of
/// s(X) = Σ_y eq(τ, (r, X, y))·(A·B + C)(r, X, y), grinds 3 bits and draws the challenge.
///
/// **Fast prover.** eq(τ, (r_{<j}, X, y)) = α_j·eq1(τ_j, X)·E_j(y) with α_j = Π_{i<j} eq1(τ_i, r_i) and E_j the split
/// table of τ_{>j}, so with q(X) = Σ_y E_j(y)·(a·b + c)(X, y) = q0 + q1 X + q2 X² the message is
/// (α e q0, α (e q2 + q1), α q2), e = 1 + τ_j: the same field elements the dense prover computes. In round j < SMALL
/// the tables stay bits: a(X, y) = Σ_{u ∈ {0,1}^j} eq(r_{<j}, u)·A(u, X, y) is one lookup of the 2^j-bit mask
/// A(·, X, y) in the subset-sum table of eq(r_{<j}, ·). After SMALL rounds the K tables have 2^(l − SMALL) entries.
pub(crate) fn zerocheck_bits<T: ProverTr + ?Sized>(tr: &mut T, tau: &[K], tables: [Vec<u64>; 3], claim: K, how: Prover) -> Result<(Vec<K>, [K; 3])> {
    let l = tau.len();
    assert!(tables.iter().all(|t| t.len() * 64 >= 1 << l));
    #[cfg(test)]
    if how == Prover::Reference {
        return reference::zerocheck_bits(tr, tau, tables, claim);
    }
    let _ = how;
    let g3 = grind_bits(3);
    let mut r: Vec<K> = Vec::with_capacity(l);
    let mut alpha = one();
    let mut claim = claim;
    let mut round = |tr: &mut T, r: &mut Vec<K>, q: [K; 3]| -> K {
        let j = r.len();
        let e = one() + tau[j];
        let s = [alpha * e * q[0], alpha * (e * q[2] + q[1]), alpha * q[2]];
        tr.send(&s);
        tr.grind(g3);
        let rv = tr.challenge();
        claim = compressed_eval(s[0], &s[1..], claim, rv);
        alpha *= eq1(tau[j], rv);
        r.push(rv);
        rv
    };
    let small = SMALL.min(l);
    let [ta, tb, tc] = &tables;
    for j in 0..small {
        let t = subset_sums(&crate::field::eq::eq_table(&r));
        let (w, half) = (1usize << (j + 1), 1usize << j);
        let lo_mask = (1u64 << half) - 1;
        let full = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let chunk = |tab: &[u64], y: usize| (tab[w * y / 64] >> (w * y % 64)) & full;
        let q = SplitEq::new(&tau[j + 1..]).sum(|y| {
            let (ca, cb, cc) = (chunk(ta, y), chunk(tb, y), chunk(tc, y));
            if cc == 0 && (ca == 0 || cb == 0) {
                return None;
            }
            let lk = |c: u64| (t[(c & lo_mask) as usize], t[(c >> half) as usize]);
            let ((a0, a1), (b0, b1), (c0, c1)) = (lk(ca), lk(cb), lk(cc));
            Some(quad(a0, a1, b0, b1, c0, c1))
        });
        round(tr, &mut r, q);
    }
    // Materialize: a(y) = Σ_u eq(r_{<small}, u)·A(u, y) over 2^small-bit chunks (two 16-bit lookups when small = 5).
    let n = 1usize << (l - small);
    let lo_vars = small.min(4);
    let t = subset_sums(&crate::field::eq::eq_table(&r[..lo_vars]));
    let hi = crate::field::eq::eq_table(&r[lo_vars..]); // 1 or 2 entries
    let w = 1usize << small;
    let full = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    let lift = |tab: &[u64]| -> Vec<K> {
        (0..n)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|y| {
                let c = (tab[w * y / 64] >> (w * y % 64)) & full;
                if hi.len() == 1 {
                    t[c as usize]
                } else {
                    hi[0] * t[(c & 0xffff) as usize] + hi[1] * t[(c >> 16) as usize]
                }
            })
            .collect()
    };
    let (mut a, mut bt, mut c) = (lift(ta), lift(tb), lift(tc));
    drop(tables);
    for j in small..l {
        let q = SplitEq::new(&tau[j + 1..]).sum(|y| {
            let (x0, x1) = (2 * y, 2 * y + 1);
            Some(quad(a[x0], a[x1], bt[x0], bt[x1], c[x0], c[x1]))
        });
        let rv = round(tr, &mut r, q);
        for t in [&mut a, &mut bt, &mut c] {
            fold(t, rv);
        }
    }
    let v = [a[0], bt[0], c[0]];
    if alpha * (v[0] * v[1] + v[2]) != claim {
        return Err(Error::Witness("mldsa zerocheck: the claim is false"));
    }
    Ok((r, v))
}

/// The dense reference prover (test-only): the protocol's messages computed the simple way.
#[cfg(test)]
pub(crate) mod reference {
    use super::*;

    /// (c0, c2, c3) of Σ_y e(y, X)·(a(y, X)·b(y, X) + c(y, X)), each factor linear in X.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn cubic(e0: K, de: K, a0: K, da: K, b0: K, db: K, c0: K, dc: K) -> [K; 3] {
        let p0 = a0 * b0 + c0;
        let p1 = a0 * db + da * b0 + dc;
        let p2 = da * db;
        [e0 * p0, e0 * p2 + de * p1, de * p2]
    }

    pub(crate) fn zerocheck_bits<T: ProverTr + ?Sized>(tr: &mut T, tau: &[K], tables: [Vec<u64>; 3], mut claim: K) -> Result<(Vec<K>, [K; 3])> {
        let l = tau.len();
        let lift = |t: &[u64]| -> Vec<K> { (0..1usize << l).map(|x| kb(bit(t, x))).collect() };
        let (mut a, mut bt, mut c) = (lift(&tables[0]), lift(&tables[1]), lift(&tables[2]));
        let mut eq = eq_table_par(tau);
        let g3 = grind_bits(3);
        let mut r = Vec::with_capacity(l);
        for _ in 0..l {
            let h = a.len() / 2;
            let s = (0..h)
                .into_par_iter()
                .map(|y| {
                    let (x0, x1) = (2 * y, 2 * y + 1);
                    cubic(eq[x0], eq[x0] + eq[x1], a[x0], a[x0] + a[x1], bt[x0], bt[x0] + bt[x1], c[x0], c[x0] + c[x1])
                })
                .reduce(|| [zero(); 3], add3);
            tr.send(&s);
            tr.grind(g3);
            let rv = tr.challenge();
            claim = compressed_eval(s[0], &s[1..], claim, rv);
            for t in [&mut a, &mut bt, &mut c, &mut eq] {
                fold(t, rv);
            }
            r.push(rv);
        }
        if eq[0] * (a[0] * bt[0] + c[0]) != claim {
            return Err(Error::Witness("mldsa zerocheck: the claim is false"));
        }
        Ok((r, [a[0], bt[0], c[0]]))
    }
}

/// Wc(x) = Σ_c eq(r_call, c)·W(x, c) over K.
pub fn fold_calls_k(calls: &[Vec<u64>], r_call: &[K]) -> Vec<K> {
    let e = eq_table_par(r_call);
    let words = calls[0].len();
    (0..words)
        .into_par_iter()
        .flat_map_iter(|wi| {
            let mut out = [zero(); 64];
            for (c, bits) in calls.iter().enumerate() {
                let mut x = bits[wi];
                while x != 0 {
                    let j = x.trailing_zeros() as usize;
                    out[j] += e[c];
                    x &= x - 1;
                }
            }
            out
        })
        .collect()
}

/// The reshape sumcheck over K: Σ_x u(x)·wc(x) = claim → (r*, wc~(r*)). Degree 2: sends (c0, c2).
pub fn reshape_prove<T: ProverTr + ?Sized>(tr: &mut T, mut u: Vec<K>, mut wc: Vec<K>, mut claim: K) -> Result<(Vec<K>, K)> {
    let n = u.len().trailing_zeros() as usize;
    let g = grind_bits(2);
    let mut r = Vec::with_capacity(n);
    for _ in 0..n {
        let h = u.len() / 2;
        let s = (0..h)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|y| {
                let (a0, a1, b0, b1) = (u[2 * y], u[2 * y + 1], wc[2 * y], wc[2 * y + 1]);
                let (da, db) = (a0 + a1, b0 + b1);
                // (a0 + da X)(b0 + db X) = a0 b0 + (a0 db + da b0) X + da db X²
                [a0 * b0, da * db]
            })
            .reduce(|| [zero(); 2], |x, y| [x[0] + y[0], x[1] + y[1]]);
        // (c0, c2); c1 follows from s(0) + s(1) = c1 + c2 = claim.
        let (c0, c2) = (s[0], s[1]);
        tr.send(&[c0, c2]);
        tr.grind(g);
        let rv = tr.challenge();
        claim = compressed_eval(c0, &[c2], claim, rv);
        fold(&mut u, rv);
        fold(&mut wc, rv);
        r.push(rv);
    }
    if u[0] * wc[0] != claim {
        return Err(Error::Witness("mldsa reshape over K: the claim is false"));
    }
    tr.send(&[wc[0]]);
    Ok((r, wc[0]))
}

/// Verifier side of [`reshape_prove`]; `u` is the verifier's own weight table.
pub fn reshape_verify<V: VerifierTr + ?Sized>(tr: &mut V, u: &[K], mut claim: K) -> Result<(Vec<K>, K)> {
    let n = u.len().trailing_zeros() as usize;
    let g = grind_bits(2);
    let mut r = Vec::with_capacity(n);
    for _ in 0..n {
        let m = tr.recv(2)?;
        tr.check_grind(g)?;
        let rv = tr.challenge();
        claim = compressed_eval(m[0], &m[1..], claim, rv);
        r.push(rv);
    }
    let v = tr.recv(1)?[0];
    let e = eq_table_par(&r);
    let u_at = u.par_iter().zip(e.par_iter()).with_min_len(1 << 14).map(|(&a, &b)| a * b).reduce(zero, |a, b| a + b);
    if u_at * v != claim {
        return Err(Error::Reject("mldsa reshape over K: final evaluation"));
    }
    Ok((r, v))
}

/// Verify the F2 lane for 2^b calls; returns the claim on W to open.
pub fn verify<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], circ: &Circuit, b: usize) -> Result<WEval> {
    let m = circ.log_rows().max(6);
    let l = m + b;
    bind(tr, commitment, m, b);
    tr.check_grind(g_tau(l))?;
    let tau = tr.challenges(l);
    let g3 = grind_bits(3);
    let mut claim = zero();
    let mut r = Vec::with_capacity(l);
    for _ in 0..l {
        let msg = tr.recv(3)?;
        tr.check_grind(g3)?;
        let rv = tr.challenge();
        claim = compressed_eval(msg[0], &msg[1..], claim, rv);
        r.push(rv);
    }
    let v = tr.recv(3)?;
    let eqv = tau.iter().zip(&r).fold(one(), |acc, (&t, &x)| acc * eq1(t, x));
    if eqv * (v[0] * v[1] + v[2]) != claim {
        return Err(Error::Reject("mldsa F2 lane: zerocheck final evaluation"));
    }
    tr.check_grind(grind_bits(2))?;
    let gamma = tr.challenge();
    let (r_row, r_call) = r.split_at(m);
    let (u, kappa) = weights(circ, r_row, gamma);
    let target = v[0] + gamma * v[1] + gamma * gamma * v[2] + kappa;
    let (r_star, val) = reshape_verify(tr, &u, target)?;
    Ok(WEval { point: r_star.into_iter().chain(r_call.iter().copied()).collect(), value: val })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::f2::{set, Builder};
    use crate::protocol::{jt, mle, TestRng};

    /// A toy uniform circuit: z_k = x_k·y_k and the linear check x_0 ⊕ y_0 ⊕ s = 1 on a few F2-region bits.
    fn toy() -> (Circuit, Vec<usize>) {
        let mut bld = Builder::new();
        let base = bld.alloc(3 * 100 + 1);
        for k in 0..100 {
            let (x, y, z) = (base + 3 * k, base + 3 * k + 1, base + 3 * k + 2);
            bld.row(Lin::bit(x), Lin::bit(y), Lin::bit(z));
        }
        let s = base + 300;
        bld.eq(Lin::bit(base).xor(&Lin::bit(base + 1)).xor(&Lin::bit(s)), &Lin::one());
        (bld.circuit, vec![base, s])
    }

    fn call(rng: &mut TestRng, base: usize, s: usize) -> Vec<u64> {
        let mut w = vec![0u64; (1 << CALL_LOG) / 64];
        for k in 0..100 {
            let (x, y) = (rng.next_u64() & 1 == 1, rng.next_u64() & 1 == 1);
            set(&mut w, base + 3 * k, x);
            set(&mut w, base + 3 * k + 1, y);
            set(&mut w, base + 3 * k + 2, x & y);
        }
        let v = !(super::super::f2::get(&w, base) ^ super::super::f2::get(&w, base + 1));
        set(&mut w, s, v);
        // Unconstrained noise elsewhere (prime region) must not matter.
        w[3] = rng.next_u64();
        w
    }

    fn w_eval(calls: &[Vec<u64>], point: &[K]) -> K {
        let mut t = Vec::with_capacity(calls.len() << CALL_LOG);
        for c in calls {
            for x in 0..1usize << CALL_LOG {
                t.push(kb(super::super::f2::get(c, x)));
            }
        }
        mle(&t, point)
    }

    #[test]
    fn toy_circuit_proves_and_binds() {
        let (circ, v) = toy();
        let mut rng = TestRng(0xf2);
        let calls: Vec<Vec<u64>> = (0..2).map(|_| call(&mut rng, v[0], v[1])).collect();
        for c in &calls {
            assert!(circ.check(c).is_ok());
        }
        let com = b"toy commitment".to_vec();
        let mut tr = jt::prover(&com);
        let out = prove(&mut tr, &com, &circ, &calls).expect("honest");
        let narg = tr.narg().to_vec();
        let mut vt = jt::verifier(&com, &narg);
        let got = verify(&mut vt, &com, &circ, 1).expect("verifies");
        vt.finish().expect("consumed");
        assert_eq!(got, out);
        assert_eq!(w_eval(&calls, &out.point), out.value, "the claim is W's evaluation");
        // A violated row is refused by the honest prover.
        let mut bad = calls.clone();
        let flipped = !super::super::f2::get(&bad[1], v[0] + 2);
        set(&mut bad[1], v[0] + 2, flipped);
        assert!(prove(&mut jt::prover(&com), &com, &circ, &bad).is_err());
    }

    /// The fast prover (bit-packed small rounds, split eq) sends exactly the reference prover's messages.
    #[test]
    fn fast_prover_matches_the_reference_byte_for_byte() {
        let (circ, v) = toy();
        let mut rng = TestRng(0xf2f2);
        for n in [1usize, 2, 4] {
            let calls: Vec<Vec<u64>> = (0..n).map(|_| call(&mut rng, v[0], v[1])).collect();
            let com = b"toy commitment".to_vec();
            let mut fast = jt::prover(&com);
            let out = prove_with(&mut fast, &com, &circ, &calls, Prover::Fast).expect("honest");
            let mut slow = jt::prover(&com);
            let out_ref = prove_with(&mut slow, &com, &circ, &calls, Prover::Reference).expect("honest");
            assert_eq!(out, out_ref);
            assert_eq!(fast.narg(), slow.narg(), "{n} calls");
        }
    }

    /// The zerocheck alone on random dense tables with a nonzero claim, every small/large round split.
    #[test]
    fn zerocheck_fast_matches_reference_on_random_tables() {
        let mut rng = TestRng(0x2c);
        for l in [1usize, 3, 5, 6, 7, 9, 12] {
            let words = (1usize << l).div_ceil(64);
            let mask = if l >= 6 { u64::MAX } else { (1u64 << (1 << l)) - 1 };
            let tabs: [Vec<u64>; 3] = std::array::from_fn(|_| (0..words).map(|_| rng.next_u64() & mask).collect());
            let tau: Vec<K> = (0..l).map(|_| K::from_raw(rng.next_u64() as u128 | (rng.next_u64() as u128) << 64)).collect();
            let claim = {
                let e = eq_table_par(&tau);
                (0..1usize << l).fold(zero(), |acc, x| if (bit(&tabs[0], x) & bit(&tabs[1], x)) ^ bit(&tabs[2], x) { acc + e[x] } else { acc })
            };
            let mut fast = jt::prover(b"zc");
            let a = zerocheck_bits(&mut fast, &tau, tabs.clone(), claim, Prover::Fast).expect("true claim");
            let mut slow = jt::prover(b"zc");
            let b = zerocheck_bits(&mut slow, &tau, tabs.clone(), claim, Prover::Reference).expect("true claim");
            assert_eq!(a, b, "l = {l}");
            assert_eq!(fast.narg(), slow.narg(), "l = {l}");
            assert!(zerocheck_bits(&mut jt::prover(b"zc"), &tau, tabs, claim + one(), Prover::Fast).is_err());
        }
    }
}
