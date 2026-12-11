// SPDX-License-Identifier: MIT OR Apache-2.0
//! ExpandA's filter (specs/nullstar/mldsa.md V14): proves that Â, the prime lane's NTT-domain matrix, is the sequence
//! of accepted ExpandA samples, without the compaction network.
//!
//! **The identity (F).** For every call c, entry e < K·L, rank m < 256 and bit f < 23:
//!   Â_f(e, m) = Σ_{n<280} a(t)·[A₀..₇(t) = m]·sample_f(t),   t = 280·e + n,
//! with the circuit's columns ([`super::f2`]: the rank block at RANK_BASE, the accepted column at ACC_BASE): A(t) the
//! count of accepted samples before n in its entry, a(t) = acc(t)·¬A₈(t). The rows make the accepted ranks distinct,
//! so each sum has at most one nonzero term, and (F) says Â(e, m) is the m-th accepted sample (V14.4).
//!
//! **The protocol** (V14.5), on the lane's transcript after the Keccak GKR:
//! 1. ζ = (ζ_m ∈ K^8, ζ_f ∈ K^5, ζ_e ∈ K^ε, ζ_c ∈ K^b) after grinding for loss b + ε + 13; the prover sends
//!    R = Σ eq(ζ_c, c)·eq(ζ_e, e)·eq(ζ_m, m)·eq(ζ_f, f)·Â_f(e, m);
//! 2. the filter sumcheck R = Σ_{t,c} w(t, c)·a(t, c)·Π_i (1 + ζ_{m,i} + A_i(t, c))·S(t, c) over SAMPLES_LOG + b
//!    variables (degree 11), with w(t, c) = eq(ζ_e, ⌊t/280⌋)·eq(ζ_c, c) (0 for t ≥ 280·K·L) and
//!    S(t, c) = Σ_f eq(ζ_f, f)·sample_f(t, c); the prover sends a~, A_0~ … A_7~, S~ at its end (r_t, r_c);
//! 3. ξ ∈ K^3 (loss 3): the rank block's claim Σ_i eq(ξ, i)·A_i~ at (r_t, ξ, r_c), the accepted column's a~ at
//!    (r_t, r_c);
//! 4. the gather sumchecks: R over the prime region against W~(·, ζ_c) with the public weights of φ, S~ over the
//!    Keccak output region against W~(·, r_c) with the public weights of ψ (degree 2 each); each ends in a claim on W.
//!
//! The four claims on W ([`CLAIMS`]: rank block, accepted column, Â, samples) are opened with the lane's others.

use super::f2::{ACC_BASE, CALL_LOG, KECCAK_OUT_BASE, PERMS_LOG, PRIME_BASE, PRIME_LOG, RANK_BASE, SAMPLES, SAMPLES_LOG, SAMPLES_PER_ENTRY, STATE_LOG};
use super::params as pp;
use super::prime::{Grp, Layout};
use crate::field::eq::eq_table_par;
use crate::protocol::{compressed_eval, grind_bits, one, poly_eval, prove_round, verify_round, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use rayon::prelude::*;

pub const LABEL: &[u8] = pp::FILTER_LABEL;
/// ExpandA entries per call, and ε = log₂ of their padded count.
pub const ENTRIES: usize = pp::K * pp::L;
pub const EPS: usize = ENTRIES.next_power_of_two().trailing_zeros() as usize;
/// The filter sumcheck's degree: w, a, the eight rank factors and S.
pub const DEG: usize = 11;
/// Claims on W: the rank block, the accepted column, the Â gather, the sample gather.
pub const CLAIMS: usize = 4;
/// Bits of a sample (the low 23 of its three bytes).
const SAMPLE_BITS: usize = 23;
/// ζ_f's coordinates (23 sample bits, padded to 32).
const F_LOG: usize = 5;
const KECCAK_LOG: usize = STATE_LOG + PERMS_LOG;

/// The point's loss: Δ's multilinear extension in (ζ_c, ζ_e, ζ_m, ζ_f) has b + ε + 13 variables.
pub fn point_loss(b: usize) -> u64 {
    (b + EPS + 8 + F_LOG) as u64
}

fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], b: usize) {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [SAMPLES_LOG, EPS, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    tr.label(&v);
}

/// W's point of a claim on a region at `base`: the local coordinates, then base's bits above them, then the calls'.
fn region_point(base: usize, local: &[K], calls: &[K]) -> Vec<K> {
    let mut p = local.to_vec();
    for bit in local.len()..CALL_LOG {
        p.push(if (base >> bit) & 1 == 1 { one() } else { zero() });
    }
    p.extend_from_slice(calls);
    p
}

/// Â_f(e, m)'s position in the call (prime region, PRIME_BASE = 0): the map φ.
fn phi(lay: &Layout, e: usize, m: usize, f: usize) -> usize {
    PRIME_BASE + lay.bit(Grp::Ah, e * pp::N + m) + f
}

/// sample_f(t)'s position relative to KECCAK_OUT_BASE: the map ψ (slot 5e + ⌊n/56⌋, bit 24·(n mod 56) + f).
fn psi(t: usize, f: usize) -> usize {
    let (e, n) = (t / SAMPLES_PER_ENTRY, t % SAMPLES_PER_ENTRY);
    ((e * pp::EXPANDA_BLOCKS + n / 56) << STATE_LOG) + 24 * (n % 56) + f
}

#[inline]
fn bit_of(w: &[u64], x: usize) -> bool {
    (w[x / 64] >> (x % 64)) & 1 == 1
}

/// Σ_c eq(point, c)·W(base + x, c) for x < 2^log (base and 2^log multiples of 64).
fn fold_calls(calls: &[Vec<u64>], base: usize, log: usize, point: &[K]) -> Vec<K> {
    let ec = eq_table_par(point);
    let mut out = vec![zero(); 1 << log];
    out.par_chunks_mut(64).enumerate().for_each(|(wi, o)| {
        for (w, &e) in calls.iter().zip(&ec) {
            let mut x = w[base / 64 + wi];
            while x != 0 {
                let j = x.trailing_zeros() as usize;
                o[j] += e;
                x &= x - 1;
            }
        }
    });
    out
}

/// eq(point, x) for many x: a low and a high table.
struct SplitEq {
    lo: Vec<K>,
    hi: Vec<K>,
    h: usize,
}

impl SplitEq {
    fn new(point: &[K]) -> Self {
        let h = point.len() / 2;
        SplitEq { lo: eq_table_par(&point[..h]), hi: eq_table_par(&point[h..]), h }
    }
    #[inline]
    fn at(&self, x: usize) -> K {
        self.lo[x & ((1 << self.h) - 1)] * self.hi[x >> self.h]
    }
}

/// The public weights: (position, weight) of φ under (ζ_e, ζ_m, ζ_f).
fn phi_weights(ze: &[K], zm: &[K], zf: &[K]) -> Vec<(usize, K)> {
    let lay = Layout::new();
    let (ee, em, ef) = (eq_table_par(ze), eq_table_par(zm), eq_table_par(zf));
    let mut v = Vec::with_capacity(ENTRIES * pp::N * SAMPLE_BITS);
    for e in 0..ENTRIES {
        for m in 0..pp::N {
            let w = ee[e] * em[m];
            for f in 0..SAMPLE_BITS {
                v.push((phi(&lay, e, m, f), w * ef[f]));
            }
        }
    }
    v
}

/// The public weights of ψ under (r_t, ζ_f).
fn psi_weights(rt: &[K], zf: &[K]) -> Vec<(usize, K)> {
    let (et, ef) = (eq_table_par(rt), eq_table_par(zf));
    let mut v = Vec::with_capacity(SAMPLES * SAMPLE_BITS);
    for t in 0..SAMPLES {
        for f in 0..SAMPLE_BITS {
            v.push((psi(t, f), et[t] * ef[f]));
        }
    }
    v
}

fn dense(weights: &[(usize, K)], log: usize) -> Vec<K> {
    let mut t = vec![zero(); 1 << log];
    for &(x, w) in weights {
        t[x] += w;
    }
    t
}

fn sparse_eval(weights: &[(usize, K)], point: &[K]) -> K {
    let s = SplitEq::new(point);
    weights.par_iter().map(|&(x, w)| s.at(x) * w).reduce(zero, |a, b| a + b)
}

/// w~(r_t) without its call factor: Σ_{t < SAMPLES} eq(r_t, t)·eq(ζ_e, ⌊t/280⌋).
fn w_eval(rt: &[K], ze: &[K]) -> K {
    let (et, ee) = (eq_table_par(rt), eq_table_par(ze));
    (0..SAMPLES).fold(zero(), |acc, t| acc + et[t] * ee[t / SAMPLES_PER_ENTRY])
}

fn fold(t: &mut Vec<K>, r: K) {
    let h = t.len() / 2;
    *t = (0..h).into_par_iter().with_min_len(1 << 12).map(|y| t[2 * y] + r * (t[2 * y] + t[2 * y + 1])).collect();
}

/// The degree-2 gather sumcheck Σ_x p(x)·q(x) = claim (prover): its point and q's last value, sent.
fn gather_prove<T: ProverTr + ?Sized>(tr: &mut T, mut p: Vec<K>, mut q: Vec<K>, mut claim: K, check: bool) -> Result<(Vec<K>, K)> {
    let g = grind_bits(2);
    let mut pt = Vec::with_capacity(p.len().trailing_zeros() as usize);
    while p.len() > 1 {
        let h = p.len() / 2;
        let (c0, c2) = (0..h)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|y| (p[2 * y] * q[2 * y], (p[2 * y] + p[2 * y + 1]) * (q[2 * y] + q[2 * y + 1])))
            .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1));
        tr.send(&[c0, c2]);
        tr.grind(g);
        let r = tr.challenge();
        claim = compressed_eval(c0, &[c2], claim, r);
        fold(&mut p, r);
        fold(&mut q, r);
        pt.push(r);
    }
    if check && p[0] * q[0] != claim {
        return Err(Error::Witness("mldsa filter: gather sumcheck"));
    }
    tr.send(&[q[0]]);
    Ok((pt, q[0]))
}

/// The verifier's gather sumcheck over `vars` variables: its point, the prover's last value and the final claim.
fn gather_verify<V: VerifierTr + ?Sized>(tr: &mut V, vars: usize, mut claim: K) -> Result<(Vec<K>, K, K)> {
    let g = grind_bits(2);
    let mut pt = Vec::with_capacity(vars);
    for _ in 0..vars {
        let (r, c) = verify_round(tr, claim, 2, g)?;
        claim = c;
        pt.push(r);
    }
    let u = tr.recv(1)?[0];
    Ok((pt, u, claim))
}

/// The claims on W: (points, values), [`CLAIMS`] of them.
pub type Claims = (Vec<Vec<K>>, Vec<K>);

/// A cheating prover's R (tests): the Â side's (true for that side; the filter side then fails) or the filter
/// side's (the Â gather then fails).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheatR {
    AHat,
    Filter,
}

/// Prove the filter for 2^b calls' bit vectors, W bound by `commitment`.
pub fn prove<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>]) -> Result<Claims> {
    prove_inner(tr, commitment, calls, None)
}

/// [`prove`] without the prover's own checks, R as `cheat` says (tests).
#[cfg(test)]
pub(crate) fn prove_cheat<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], cheat: CheatR) -> Claims {
    prove_inner(tr, commitment, calls, Some(cheat)).expect("a cheating prover does not check")
}

#[cfg(not(test))]
type Cheat = std::convert::Infallible;
#[cfg(test)]
type Cheat = CheatR;

fn prove_inner<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], cheat: Option<Cheat>) -> Result<Claims> {
    let honest = cheat.is_none();
    let b = calls.len().trailing_zeros() as usize;
    assert_eq!(calls.len(), 1 << b);
    bind(tr, commitment, b);
    tr.grind(grind_bits(point_loss(b)));
    let z = tr.challenges(8 + F_LOG + EPS + b);
    let (zm, rest) = z.split_at(8);
    let (zf, rest) = rest.split_at(F_LOG);
    let (ze, zc) = rest.split_at(EPS);
    // R from the Â side.
    let phi_w = phi_weights(ze, zm, zf);
    let wp = fold_calls(calls, PRIME_BASE, PRIME_LOG, zc);
    let phi_t = dense(&phi_w, PRIME_LOG);
    let r_ahat = phi_t.par_iter().zip(wp.par_iter()).map(|(&a, &c)| a * c).reduce(zero, |a, c| a + c);

    // The filter sumcheck's tables over y = t + 2^SAMPLES_LOG·c.
    let lt = SAMPLES_LOG;
    let n = 1usize << (lt + b);
    let (ee, ec, ef) = (eq_table_par(ze), eq_table_par(zc), eq_table_par(zf));
    let mut tabs: Vec<Vec<K>> = Vec::with_capacity(DEG);
    tabs.push((0..n).into_par_iter().map(|y| {
        let (t, c) = (y & ((1 << lt) - 1), y >> lt);
        if t < SAMPLES { ee[t / SAMPLES_PER_ENTRY] * ec[c] } else { zero() }
    }).collect());
    let col = |base: usize| -> Vec<K> {
        (0..n).into_par_iter().map(|y| {
            let (t, c) = (y & ((1 << lt) - 1), y >> lt);
            if bit_of(&calls[c], base + t) { one() } else { zero() }
        }).collect()
    };
    tabs.push(col(ACC_BASE));
    for (i, &zi) in zm.iter().enumerate() {
        let mut v = col(RANK_BASE + (i << lt));
        v.par_iter_mut().for_each(|x| *x += one() + zi);
        tabs.push(v);
    }
    tabs.push((0..n).into_par_iter().map(|y| {
        let (t, c) = (y & ((1 << lt) - 1), y >> lt);
        if t >= SAMPLES {
            return zero();
        }
        (0..SAMPLE_BITS).fold(zero(), |acc, f| if bit_of(&calls[c], KECCAK_OUT_BASE + psi(t, f)) { acc + ef[f] } else { acc })
    }).collect());
    debug_assert_eq!(tabs.len(), DEG);
    #[cfg(test)]
    let r_val = if cheat == Some(CheatR::Filter) {
        (0..n).into_par_iter().map(|y| tabs.iter().fold(one(), |acc, t| acc * t[y])).reduce(zero, |a, c| a + c)
    } else {
        r_ahat
    };
    #[cfg(not(test))]
    let r_val = r_ahat;
    tr.send(&[r_val]);
    let g = grind_bits(DEG as u64);
    let mut claim = r_val;
    let mut pt = Vec::with_capacity(lt + b);
    for _ in 0..lt + b {
        let h = tabs[0].len() / 2;
        let coeffs = (0..h)
            .into_par_iter()
            .with_min_len(1 << 10)
            .fold(
                || [zero(); DEG + 1],
                |mut acc, y| {
                    let mut poly = [zero(); DEG + 1];
                    poly[0] = one();
                    for (deg, t) in tabs.iter().enumerate() {
                        let (lo, d) = (t[2 * y], t[2 * y] + t[2 * y + 1]);
                        for k in (0..=deg + 1).rev() {
                            poly[k] = poly[k] * lo + if k > 0 { poly[k - 1] * d } else { zero() };
                        }
                    }
                    for k in 0..=DEG {
                        acc[k] += poly[k];
                    }
                    acc
                },
            )
            .reduce(|| [zero(); DEG + 1], |a, c| std::array::from_fn(|k| a[k] + c[k]));
        if honest && coeffs[1..].iter().fold(zero(), |a, &c| a + c) != claim {
            return Err(Error::Witness("mldsa filter: Â is not the accepted samples"));
        }
        let r = prove_round(tr, &coeffs, g);
        claim = poly_eval(&coeffs, r);
        for t in tabs.iter_mut() {
            fold(t, r);
        }
        pt.push(r);
    }
    let a_v = tabs[1][0];
    let ranks: Vec<K> = (0..8).map(|i| tabs[2 + i][0] + one() + zm[i]).collect();
    let s_v = tabs[DEG - 1][0];
    let mut vals = vec![a_v];
    vals.extend_from_slice(&ranks);
    vals.push(s_v);
    tr.send(&vals);
    let (rt, rc) = pt.split_at(lt);
    tr.grind(grind_bits(3));
    let xi = tr.challenges(3);
    let ex = eq_table_par(&xi);
    let rank_v = (0..8).fold(zero(), |acc, i| acc + ex[i] * ranks[i]);
    let mut points = vec![region_point(RANK_BASE, &[rt, &xi[..]].concat(), rc), region_point(ACC_BASE, rt, rc)];
    let mut values = vec![rank_v, a_v];
    // The gathers.
    let (px, u1) = gather_prove(tr, phi_t, wp, r_val, honest)?;
    points.push(region_point(PRIME_BASE, &px, zc));
    values.push(u1);
    let psi_t = dense(&psi_weights(rt, zf), KECCAK_LOG);
    let wk = fold_calls(calls, KECCAK_OUT_BASE, KECCAK_LOG, rc);
    let (kx, u2) = gather_prove(tr, psi_t, wk, s_v, honest)?;
    points.push(region_point(KECCAK_OUT_BASE, &kx, rc));
    values.push(u2);
    Ok((points, values))
}

/// Verify the filter for 2^b calls: the claims on W.
pub fn verify<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], b: usize) -> Result<Claims> {
    bind(tr, commitment, b);
    tr.check_grind(grind_bits(point_loss(b)))?;
    let z = tr.challenges(8 + F_LOG + EPS + b);
    let (zm, rest) = z.split_at(8);
    let (zf, rest) = rest.split_at(F_LOG);
    let (ze, zc) = rest.split_at(EPS);
    let r_val = tr.recv(1)?[0];
    let lt = SAMPLES_LOG;
    let g = grind_bits(DEG as u64);
    let mut claim = r_val;
    let mut pt = Vec::with_capacity(lt + b);
    for _ in 0..lt + b {
        let (r, c) = verify_round(tr, claim, DEG, g)?;
        claim = c;
        pt.push(r);
    }
    let vals = tr.recv(10)?;
    let (a_v, ranks, s_v) = (vals[0], &vals[1..9], vals[9]);
    let (rt, rc) = pt.split_at(lt);
    let w = w_eval(rt, ze) * crate::field::eq::eq_eval(zc, rc);
    let prod = ranks.iter().zip(zm).fold(w * a_v * s_v, |acc, (&a, &zi)| acc * (one() + zi + a));
    if prod != claim {
        return Err(Error::Reject("mldsa filter: final evaluation"));
    }
    tr.check_grind(grind_bits(3))?;
    let xi = tr.challenges(3);
    let ex = eq_table_par(&xi);
    let rank_v = (0..8).fold(zero(), |acc, i| acc + ex[i] * ranks[i]);
    let mut points = vec![region_point(RANK_BASE, &[rt, &xi[..]].concat(), rc), region_point(ACC_BASE, rt, rc)];
    let mut values = vec![rank_v, a_v];
    let (px, u1, fin) = gather_verify(tr, PRIME_LOG, r_val)?;
    if sparse_eval(&phi_weights(ze, zm, zf), &px) * u1 != fin {
        return Err(Error::Reject("mldsa filter: Â gather"));
    }
    points.push(region_point(PRIME_BASE, &px, zc));
    values.push(u1);
    let (kx, u2, fin) = gather_verify(tr, KECCAK_LOG, s_v)?;
    if sparse_eval(&psi_weights(rt, zf), &kx) * u2 != fin {
        return Err(Error::Reject("mldsa filter: sample gather"));
    }
    points.push(region_point(KECCAK_OUT_BASE, &kx, rc));
    values.push(u2);
    Ok((points, values))
}

#[cfg(test)]
mod tests {
    use super::super::batch::{witness, Call};
    use super::super::{reference, tests::signed};
    use super::*;
    use crate::protocol::jt;

    const COM: &[u8] = b"expand filter test";

    fn honest(n: u64, seed: u64) -> (Vec<Call>, Vec<Vec<u64>>) {
        let calls: Vec<Call> = (0..n)
            .map(|i| {
                let (pk, mu, sig) = signed(seed + 2 * i);
                Call::new(pk, mu, sig, reference::verify(&pk, &mu, &sig).expect("streams").out)
            })
            .collect();
        let bits = witness(&calls).0;
        (calls, bits)
    }

    /// W~ at a full point (local coordinates, then calls).
    fn w_eval(calls: &[Vec<u64>], p: &[K]) -> K {
        let (loc, cs) = p.split_at(CALL_LOG);
        let (sl, ec) = (SplitEq::new(loc), eq_table_par(cs));
        calls
            .par_iter()
            .zip(ec.par_iter())
            .map(|(w, &e)| {
                let mut acc = zero();
                for (wi, &x) in w.iter().enumerate() {
                    let mut x = x;
                    while x != 0 {
                        let j = x.trailing_zeros() as usize;
                        acc += sl.at(wi * 64 + j);
                        x &= x - 1;
                    }
                }
                acc * e
            })
            .reduce(zero, |a, c| a + c)
    }

    /// Ok if the verifier accepts and every claim is W's; else why not.
    fn run(bits: &[Vec<u64>], cheat: Option<CheatR>) -> std::result::Result<(), String> {
        let b = bits.len().trailing_zeros() as usize;
        let mut tr = jt::prover(COM);
        let out = match cheat {
            None => prove(&mut tr, COM, bits).map_err(|e| format!("prover: {e:?}"))?,
            Some(c) => prove_cheat(&mut tr, COM, bits, c),
        };
        let narg = tr.narg().to_vec();
        let mut v = jt::verifier(COM, &narg);
        let got = verify(&mut v, COM, b).map_err(|e| format!("verifier rejects: {e:?}"))?;
        v.finish().map_err(|e| format!("{e:?}"))?;
        assert_eq!(got, out);
        assert_eq!(got.0.len(), CLAIMS);
        for (i, (p, &val)) in got.0.iter().zip(&got.1).enumerate() {
            assert_eq!(p.len(), CALL_LOG + b);
            if w_eval(bits, p) != val {
                return Err(format!("verifier accepts; claim {i} on W is false"));
            }
        }
        Ok(())
    }

    #[track_caller]
    fn rejected(bits: &[Vec<u64>], what: &str) {
        for c in [CheatR::AHat, CheatR::Filter] {
            let r = run(bits, Some(c));
            assert!(r.is_err(), "{what} ({c:?}) is accepted");
            eprintln!("filter rejects {what} ({c:?}): {}", r.unwrap_err());
        }
        assert!(run(bits, None).is_err(), "{what}: the honest prover's check passes");
    }

    /// The honest filter verifies and its four claims are W's, for 1 and 2 calls.
    #[test]
    fn honest_filter_verifies_and_its_claims_are_w() {
        for n in [1u64, 2] {
            let (_, bits) = honest(n, 0xf11 + n);
            run(&bits, None).expect("honest");
            // A cheating prover sending the honest R is honest.
            run(&bits, Some(CheatR::AHat)).expect("honest R");
        }
    }

    fn ah_bit(e: usize, m: usize, f: usize) -> usize {
        phi(&Layout::new(), e, m, f)
    }

    fn flip(bits: &mut [u64], at: usize) {
        bits[at / 64] ^= 1 << (at % 64);
    }

    /// Â forgeries the F2 rows no longer see (V14): a flipped Â bit, Â shifted to select a rejected sample, Â
    /// shifted to skip an accepted one, and a flipped sample bit the comparator does not read.
    #[test]
    fn forged_a_hat_is_rejected() {
        let (calls, bits) = honest(2, 0xa11);
        let mut bad = bits.clone();
        flip(&mut bad[1], ah_bit(ENTRIES - 1, 77, 5));
        rejected(&bad, "a flipped Â bit");
        // A rejected sample selected / an accepted one skipped, in the first entry with a rejection below rank 256.
        let lay = Layout::new();
        let mut done = false;
        'outer: for (ci, c) in calls.iter().enumerate() {
            let rho: [u8; 32] = c.pk[..32].try_into().unwrap();
            for e in 0..ENTRIES {
                let (r, s) = (e / pp::L, e % pp::L);
                let x = reference::rej_ntt_poly(&rho, s as u8, r as u8).expect("entry");
                let Some(n) = x.accept.iter().position(|a| !a) else { continue };
                let m = x.accept[..n].iter().filter(|&&a| a).count();
                if m >= pp::N {
                    continue;
                }
                let set_word = |bits: &mut Vec<u64>, k: usize, v: u64| {
                    for f in 0..SAMPLE_BITS {
                        let at = PRIME_BASE + lay.bit(Grp::Ah, e * pp::N + k) + f;
                        let cur = (bits[at / 64] >> (at % 64)) & 1 == 1;
                        if cur != ((v >> f) & 1 == 1) {
                            flip(bits, at);
                        }
                    }
                };
                let accepted: Vec<u64> = x.samples.iter().zip(&x.accept).filter(|(_, &a)| a).map(|(&v, _)| v as u64).collect();
                // Rejected sample n at rank m, the rest moved up.
                let mut w = bits[ci].clone();
                set_word(&mut w, m, x.samples[n] as u64);
                for k in m + 1..pp::N {
                    set_word(&mut w, k, accepted[k - 1]);
                }
                let mut bad = bits.clone();
                bad[ci] = w;
                rejected(&bad, "a rejected sample selected");
                // The accepted sample at rank m skipped.
                let mut w = bits[ci].clone();
                for k in m..pp::N {
                    set_word(&mut w, k, accepted.get(k + 1).copied().unwrap_or(0));
                }
                let mut bad = bits.clone();
                bad[ci] = w;
                rejected(&bad, "an accepted sample skipped");
                done = true;
                break 'outer;
            }
        }
        assert!(done, "no entry with a rejection below rank 256");
        // A sample bit the comparator does not read (bit 22 of a sample whose bit 21 is 0): W changes only there.
        let t = (0..SAMPLES).find(|&t| {
            let at = KECCAK_OUT_BASE + psi(t, 21);
            (bits[0][at / 64] >> (at % 64)) & 1 == 0
        }).expect("a sample below 2^22");
        let mut bad = bits.clone();
        flip(&mut bad[0], KECCAK_OUT_BASE + psi(t, 22));
        rejected(&bad, "a flipped sample bit no row reads");
    }
}
