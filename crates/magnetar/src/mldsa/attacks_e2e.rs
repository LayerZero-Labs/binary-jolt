// SPDX-License-Identifier: MIT OR Apache-2.0
//! Red-team attacks on the end-to-end batch proof (`batch::prove` / `batch::verify`): cheating provers for the Keccak
//! GKR and the F2 lane (copies of the honest provers with hooks), false statements whose only violated relation sits in
//! one sub-protocol, and composition attacks (statement/W mismatch, padding, replay, truncation, claim order, lane
//! inputs that differ from the committed W).
//!
//! **False statements used.**
//! - *Keccak-only*: an invalid signature (c̃ flipped) claimed valid. W is the honest witness except that the output
//!   slot of the last challenge permutation carries σ's c̃ (so c̃′ = c̃), and the rows after it (the eq chain, the
//!   flags, out) are re-solved: every F2 row holds ([`Circuit::check`]), the prime words are honest, and the only false
//!   relation is out = Keccak-f(in) on one GKR slot.
//! - *F2-only*: a valid or invalid call with its out bit flipped (`circuit::call_bits` with the wrong verdict): one F2
//!   row (out = statement bit) is violated; Keccak slots and prime words are honest.
//!
//! **Verdict.** A composed proof is always completed: the cheating prover opens W with the TRUE evaluations of the
//! committed W at the five points (a false claim cannot be opened against a binding commitment), and records which
//! of its own lane claims were false. `batch::verify` is then run on the full proof. Sub-protocol attacks are also run
//! standalone (no PCS): "accepted" there means the lane verifier returns Ok AND its end claims equal W's multilinear
//! extension (what the opening checks).
//!
//! Every attack asserts rejection, except the by-design acceptances, which assert acceptance and say why.

#![cfg(feature = "pcs-whir")]

use super::batch::{self, log_calls, padded, statement_digest, Call};
use super::circuit::{self, CircuitLayout, Flag, TR_BLOCKS, USED_PERMS};
use super::f2::{Circuit, Lin, CALL_LOG, KECCAK_IN_BASE, KECCAK_OUT_BASE, PERMS_LOG, STATE_LOG, STMT_BASE, STMT_LOG, STMT_OUT, F2_REST_BASE};
use super::f2lane::{self, WEval};
use super::keccak::{RC, RHO};
use super::keccak_gkr::{self, KeccakClaims};
use super::pcs::{self, WCommitter};
use super::{prime, reference, tests::signed};
use crate::field::eq::eq_table_par;
use crate::pcs::hash::DefaultHash;
use crate::protocol::{compressed_eval, grind_bits, jt, one, zero, Labeled, ProverTr, VerifierTr, K};
use rayon::prelude::*;
use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------------------------------------------

/// Serializes the heavy tests (each holds a few GB at most; cargo runs tests on threads).
static HEAVY: Mutex<()> = Mutex::new(());

fn heavy() -> std::sync::MutexGuard<'static, ()> {
    HEAVY.lock().unwrap_or_else(|e| e.into_inner())
}

fn circ() -> &'static (Circuit, CircuitLayout) {
    static C: OnceLock<(Circuit, CircuitLayout)> = OnceLock::new();
    C.get_or_init(circuit::build)
}

fn valid(seed: u64) -> Call {
    let (pk, mu, sig) = signed(seed);
    let out = reference::verify(&pk, &mu, &sig).expect("streams").out;
    assert!(out);
    Call::new(pk, mu, sig, out)
}

/// c̃ flipped: invalid (eq = 0 is the only false flag).
fn invalid(seed: u64) -> Call {
    let (pk, mu, mut sig) = signed(seed);
    sig[0] ^= 1;
    let out = reference::verify(&pk, &mu, &sig).expect("streams").out;
    assert!(!out);
    Call::new(pk, mu, sig, out)
}

fn is_false(stmt: &[Call]) -> bool {
    stmt.iter().any(|c| reference::verify_record(&c.pk, &c.mu, &c.tr, &c.msg, &c.sig).expect("streams").out != c.out)
}

/// K inverse by Fermat: a^(2^128 − 2).
fn inv(a: K) -> K {
    assert!(a != zero());
    let (mut x, mut acc) = (a, one());
    for _ in 1..128 {
        x = x * x;
        acc *= x;
    }
    acc
}

/// W~(p) for 2^b calls' bits, p over the flat index x + 2^CALL_LOG·c.
fn w_eval(calls: &[Vec<u64>], p: &[K]) -> K {
    assert_eq!(p.len(), CALL_LOG + calls.len().trailing_zeros() as usize);
    let h = CALL_LOG / 2;
    let lo = eq_table_par(&p[..h]);
    let hi = eq_table_par(&p[h..CALL_LOG]);
    let ec = eq_table_par(&p[CALL_LOG..]);
    calls
        .par_iter()
        .zip(ec.par_iter())
        .map(|(w, &e)| {
            let s = w
                .par_iter()
                .enumerate()
                .map(|(wi, &word)| {
                    let mut acc = zero();
                    let mut x = word;
                    while x != 0 {
                        let i = wi * 64 + x.trailing_zeros() as usize;
                        acc += lo[i & ((1 << h) - 1)] * hi[i >> h];
                        x &= x - 1;
                    }
                    acc
                })
                .reduce(zero, |a, b| a + b);
            s * e
        })
        .reduce(zero, |a, b| a + b)
}

fn get(w: &[u64], b: usize) -> bool {
    (w[b / 64] >> (b % 64)) & 1 == 1
}

fn set(w: &mut [u64], b: usize, v: bool) {
    if v {
        w[b / 64] |= 1 << (b % 64);
    } else {
        w[b / 64] &= !(1 << (b % 64));
    }
}

fn flip(w: &mut [u64], b: usize) {
    w[b / 64] ^= 1 << (b % 64);
}

/// The Keccak-only forgery on call `c` of `bits` (its statement call is `call`, an invalid signature claimed valid):
/// the last challenge permutation's output carries σ's c̃, the rows after it are re-solved, and the statement's out
/// bit is the resulting out flag. Returns the modified bits; asserts every F2 row holds.
fn forge_ctilde(bits: &mut [u64], call: &Call) {
    let (circ, lay) = circ();
    // The challenge hash's last permutation (tr's hash follows it, V15).
    let last = USED_PERMS - circuit::MSG_BLOCKS - TR_BLOCKS - 1;
    let ob = lay.keccak_out[last];
    for k in 0..8 * super::params::CTILDE_BYTES {
        set(bits, ob + k, (call.sig[k / 8] >> (k % 8)) & 1 == 1);
    }
    let start = lay.keccak_rows[last].end;
    let end = lay.sections.iter().find(|(n, _)| *n == "out").expect("out section").1.end;
    let stmt_out0 = STMT_BASE + 8 * STMT_OUT;
    for row in &circ.rows[start..end] {
        let lin_row = row.a.bits.is_empty() && row.a.one && row.c.bits.is_empty() && !row.c.one;
        if lin_row {
            if !row.b.eval(bits) {
                continue;
            }
            let target = if row.b.bits.contains(&(stmt_out0 as u32)) {
                stmt_out0
            } else {
                // The highest bit outside the statement region (the F2 witness may also sit in the prime region's
                // free bits, below the statement).
                let stmt = STMT_BASE..STMT_BASE + (1 << STMT_LOG);
                row.b.bits.iter().map(|&x| x as usize).filter(|x| !stmt.contains(x)).max().expect("a nonconstant row")
            };
            assert!(!(STMT_BASE..STMT_BASE + (1 << STMT_LOG)).contains(&target) || target == stmt_out0, "would rewrite a statement bit");
            flip(bits, target);
            assert!(!row.b.eval(bits));
        } else if row.c.bits.len() == 1 && !row.c.one {
            let z = row.c.bits[0];
            assert!(!row.a.bits.contains(&z) && !row.b.bits.contains(&z));
            let v = row.a.eval(bits) & row.b.eval(bits);
            set(bits, z as usize, v);
        } else {
            assert!(row.a.eval(bits) & row.b.eval(bits) == row.c.eval(bits), "unexpected row shape");
        }
    }
    assert!(get(bits, lay.flag(Flag::Out)), "the forged out flag should be 1");
    assert!(get(bits, stmt_out0));
    assert_eq!(circ.check(bits), Ok(()), "the Keccak-only forgery satisfies every F2 row");
}

// ---------------------------------------------------------------------------------------------------------------
// Private helpers copied from batch.rs / keccak_gkr.rs / f2lane.rs (the copies must agree with the honest code: the
// `*_sanity` tests check that the hook-free cheating provers produce accepted proofs).
// ---------------------------------------------------------------------------------------------------------------

fn statement_eval(calls: &[Call], rho_y: &[K], rho_c: &[K]) -> K {
    let ey = eq_table_par(rho_y);
    let ec = eq_table_par(rho_c);
    calls
        .iter()
        .zip(ec.iter())
        .map(|(c, &e)| {
            let mut acc = zero();
            for (i, &byte) in c.stmt_bytes().iter().enumerate() {
                for j in 0..8 {
                    if (byte >> j) & 1 == 1 {
                        acc += ey[8 * i + j];
                    }
                }
            }
            acc * e
        })
        .fold(zero(), |a, b| a + b)
}

fn statement_point(rho_y: &[K], rho_c: &[K]) -> Vec<K> {
    let mut p = rho_y.to_vec();
    for bit in STMT_LOG..CALL_LOG {
        p.push(if (STMT_BASE >> bit) & 1 == 1 { one() } else { zero() });
    }
    p.extend_from_slice(rho_c);
    p
}

fn prime_point(p: &[K]) -> Vec<K> {
    let mut v = p[..prime::LOG_LOCAL].to_vec();
    v.extend(std::iter::repeat_n(zero(), CALL_LOG - prime::LOG_LOCAL));
    v.extend_from_slice(&p[prime::LOG_LOCAL..]);
    v
}

fn fold(t: &mut Vec<K>, r: K) {
    let h = t.len() / 2;
    *t = (0..h).into_par_iter().with_min_len(1 << 12).map(|y| t[2 * y] + r * (t[2 * y] + t[2 * y + 1])).collect();
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cubic(e0: K, de: K, a0: K, da: K, b0: K, db: K, c0: K, dc: K) -> [K; 3] {
    let p0 = a0 * b0 + c0;
    let p1 = a0 * db + da * b0 + dc;
    let p2 = da * db;
    [e0 * p0, e0 * p2 + de * p1, de * p2]
}

/// One dense round of Σ e·(a·b + c).
fn round3(e: &[K], a: &[K], b: &[K], c: &[K]) -> [K; 3] {
    (0..e.len() / 2)
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|y| {
            let (x0, x1) = (2 * y, 2 * y + 1);
            cubic(e[x0], e[x0] + e[x1], a[x0], a[x0] + a[x1], b[x0], b[x0] + b[x1], c[x0], c[x0] + c[x1])
        })
        .reduce(|| [zero(); 3], |p, q| [p[0] + q[0], p[1] + q[1], p[2] + q[2]])
}

/// One dense round of Σ u·v (degree 2): (c0, c2).
fn round2(u: &[K], v: &[K]) -> [K; 2] {
    (0..u.len() / 2)
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|y| {
            let (a0, a1, b0, b1) = (u[2 * y], u[2 * y + 1], v[2 * y], v[2 * y + 1]);
            [a0 * b0, (a0 + a1) * (b0 + b1)]
        })
        .reduce(|| [zero(); 2], |p, q| [p[0] + q[0], p[1] + q[1]])
}

fn kb(x: bool) -> K {
    K::from_raw(x as u128)
}

// --- Keccak GKR ---

fn l0(g: usize) -> [usize; 11] {
    let (lane, z) = (g / 64, g % 64);
    let (bx, by) = (lane % 5, lane / 5);
    let y = bx;
    let x = (3 * ((by + 15 - 3 * bx) % 5)) % 5;
    let zp = (z + 64 - RHO[x + 5 * y] as usize % 64) % 64;
    let mut out = [0usize; 11];
    out[0] = 64 * (x + 5 * y) + zp;
    for yy in 0..5 {
        out[1 + yy] = 64 * ((x + 4) % 5 + 5 * yy) + zp;
        out[6 + yy] = 64 * ((x + 1) % 5 + 5 * yy) + (zp + 63) % 64;
    }
    out
}

fn shift(g: usize, d: usize) -> usize {
    let (lane, z) = (g / 64, g % 64);
    64 * ((lane % 5 + d) % 5 + 5 * (lane / 5)) + z
}

fn wiring(r_g: &[K], alpha: K) -> Vec<K> {
    let e = eq_table_par(r_g);
    let a2 = alpha * alpha;
    let mut w = vec![zero(); 1 << STATE_LOG];
    for (g, &eg) in e.iter().enumerate().take(1600) {
        for (d, coef) in [(0usize, one()), (1, alpha), (2, a2)] {
            let c = eg * coef;
            for y in l0(shift(g, d)) {
                w[y] += c;
            }
        }
    }
    w
}

fn rc_eval(r: usize, z_g: &[K]) -> K {
    let e = eq_table_par(z_g);
    (0..64).filter(|&j| (RC[r] >> j) & 1 == 1).fold(zero(), |acc, j| acc + e[j])
}

fn b_lanes(a: &[u64; 25]) -> [[u64; 25]; 3] {
    let mut c = [0u64; 5];
    for x in 0..5 {
        c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    }
    let mut ap = *a;
    for x in 0..5 {
        let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        for y in 0..5 {
            ap[x + 5 * y] ^= d;
        }
    }
    let mut b = [0u64; 25];
    for x in 0..5 {
        for y in 0..5 {
            b[y + 5 * ((2 * x + 3 * y) % 5)] = ap[x + 5 * y].rotate_left(RHO[x + 5 * y]);
        }
    }
    let sh = |d: usize| -> [u64; 25] { std::array::from_fn(|l| b[(l % 5 + d) % 5 + 5 * (l / 5)]) };
    [b, sh(1), sh(2)]
}

fn k_bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], b: usize) {
    let mut v = keccak_gkr::LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    // The first instance's label (keccak_gkr::bind): its slots, and its first slot (0) unless it is the whole region.
    for x in [STATE_LOG, keccak_gkr::LOG0, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    if keccak_gkr::LOG0 != PERMS_LOG {
        v.extend_from_slice(&0u64.to_le_bytes());
    }
    tr.label(&v);
}

/// Hooks of the cheating Keccak GKR prover. Default = honest (the prover's layer states are Keccak's rounds of the
/// committed inputs; the top table is W's output slots).
#[derive(Clone, Debug, Default)]
struct KCheat {
    /// Use RC' = RC ^ x in round r for the prover's own states (its "Keccak" differs from the verifier's).
    rc_tweak: Option<(usize, u64)>,
    /// Claim V_24 = rounds(in) instead of W's output slots (a false claim on W when an output slot is wrong).
    out_from_states: bool,
    /// When the layer sumcheck's final check fails, solve b0 so that it holds.
    fix_layer: bool,
    /// When the wiring sumcheck's final check fails, solve the sent value so that it holds.
    fix_wiring: bool,
    /// Add 1 to b1 at layer r (before fixing).
    perturb_b1: Option<usize>,
    /// The bottom table is W's input slots (padding included) instead of the states' lanes.
    v0_from_w: bool,
}

/// Every copy's states under the prover's (possibly tweaked) round constants, for the first instance's slots;
/// copy = k + 2^LOG0·c.
fn k_states(calls: &[Vec<u64>], rc_tweak: Option<(usize, u64)>) -> Vec<[[u64; 25]; 25]> {
    let slots = 1usize << keccak_gkr::LOG0;
    (0..calls.len() * slots)
        .into_par_iter()
        .map(|ci| {
            let (k, c) = (ci % slots, ci / slots);
            let base = (KECCAK_IN_BASE + (k << STATE_LOG)) / 64;
            let mut a: [u64; 25] = std::array::from_fn(|l| calls[c][base + l]);
            let mut out = [[0u64; 25]; 25];
            out[0] = a;
            for r in 0..24 {
                let rc = match rc_tweak {
                    Some((rr, x)) if rr == r => RC[r] ^ x,
                    _ => RC[r],
                };
                super::keccak::round(&mut a, rc);
                out[r + 1] = a;
            }
            out
        })
        .collect()
}

fn lanes_table(n_copies: usize, lanes: impl Fn(usize) -> [u64; 25] + Sync) -> Vec<K> {
    let mut t = vec![zero(); n_copies << STATE_LOG];
    t.par_chunks_mut(1 << STATE_LOG).enumerate().for_each(|(ci, o)| {
        let l = lanes(ci);
        for (g, x) in o.iter_mut().enumerate().take(1600) {
            *x = kb((l[g / 64] >> (g % 64)) & 1 == 1);
        }
    });
    t
}

/// W's slot region (base = KECCAK_IN_BASE or KECCAK_OUT_BASE) as a table over (g, copy), padding included.
fn slot_table(calls: &[Vec<u64>], base: usize) -> Vec<K> {
    let slots = 1usize << keccak_gkr::LOG0;
    let mut t = vec![zero(); (calls.len() * slots) << STATE_LOG];
    t.par_chunks_mut(1 << STATE_LOG).enumerate().for_each(|(ci, o)| {
        let (k, c) = (ci % slots, ci / slots);
        for (g, x) in o.iter_mut().enumerate() {
            *x = kb(get(&calls[c], base + (k << STATE_LOG) + g));
        }
    });
    t
}

fn dot_eq(t: &[K], p: &[K]) -> K {
    let e = eq_table_par(p);
    t.par_iter().zip(e.par_iter()).map(|(&a, &b)| a * b).reduce(zero, |a, b| a + b)
}

/// The cheating Keccak GKR prover (a dense copy of `keccak_gkr::prove`, same transcript).
fn k_cheat<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], ch: &KCheat) -> KeccakClaims {
    let b = calls.len().trailing_zeros() as usize;
    let l1 = STATE_LOG + keccak_gkr::LOG0 + b;
    let nc = calls.len() << keccak_gkr::LOG0;
    k_bind(tr, commitment, b);
    let st = k_states(calls, ch.rc_tweak);
    let v24 = if ch.out_from_states { lanes_table(nc, |ci| st[ci][24]) } else { slot_table(calls, KECCAK_OUT_BASE) };
    tr.grind(grind_bits(l1 as u64));
    let mut z = tr.challenges(l1);
    let out_value = dot_eq(&v24, &z);
    drop(v24);
    tr.send(&[out_value]);
    let top = z.clone();
    let mut claim = out_value;
    let (g3, g2) = (grind_bits(3), grind_bits(2));
    for r in (0..24).rev() {
        let bl: Vec<[[u64; 25]; 3]> = st.par_iter().map(|s| b_lanes(&s[r])).collect();
        let mut a0 = lanes_table(nc, |ci| bl[ci][0]);
        let mut a1 = lanes_table(nc, |ci| bl[ci][1]);
        let mut a2 = lanes_table(nc, |ci| bl[ci][2]);
        drop(bl);
        let mut run = claim + rc_eval(r, &z[..STATE_LOG]);
        let mut eq = eq_table_par(&z);
        let mut pt = Vec::with_capacity(l1);
        for _ in 0..l1 {
            let c: Vec<K> = a0.par_iter().zip(a2.par_iter()).map(|(&x, &y)| x + y).collect();
            let s = round3(&eq, &a1, &a2, &c);
            tr.send(&s);
            tr.grind(g3);
            let rv = tr.challenge();
            run = compressed_eval(s[0], &s[1..], run, rv);
            for t in [&mut a0, &mut a1, &mut a2, &mut eq] {
                fold(t, rv);
            }
            pt.push(rv);
        }
        let (mut v0, mut v1, v2) = (a0[0], a1[0], a2[0]);
        if ch.perturb_b1 == Some(r) {
            v1 += one();
        }
        if ch.fix_layer && eq[0] * (v0 + v2 + v1 * v2) != run {
            v0 = run * inv(eq[0]) + v2 + v1 * v2;
        }
        tr.send(&[v0, v1, v2]);
        tr.grind(g2);
        let alpha = tr.challenge();
        let (r_g, r_c) = pt.split_at(STATE_LOG);
        let mut w = wiring(r_g, alpha);
        let vt = if r == 0 && ch.v0_from_w { slot_table(calls, KECCAK_IN_BASE) } else { lanes_table(nc, |ci| st[ci][r]) };
        let ec = eq_table_par(r_c);
        let mut vr: Vec<K> = (0..1usize << STATE_LOG)
            .into_par_iter()
            .map(|y| (0..nc).fold(zero(), |acc, ci| acc + ec[ci] * vt[y + (ci << STATE_LOG)]))
            .collect();
        drop(vt);
        let mut run2 = v0 + alpha * v1 + alpha * alpha * v2;
        let mut ry = Vec::with_capacity(STATE_LOG);
        for _ in 0..STATE_LOG {
            let s = round2(&w, &vr);
            tr.send(&s);
            tr.grind(g2);
            let rv = tr.challenge();
            run2 = compressed_eval(s[0], &s[1..], run2, rv);
            fold(&mut w, rv);
            fold(&mut vr, rv);
            ry.push(rv);
        }
        let mut val = vr[0];
        if ch.fix_wiring && w[0] * val != run2 {
            val = run2 * inv(w[0]);
        }
        tr.send(&[val]);
        claim = val;
        z = ry.into_iter().chain(r_c.iter().copied()).collect();
    }
    KeccakClaims {
        out_point: keccak_gkr::w_point(KECCAK_OUT_BASE, &top, b),
        out_value,
        in_point: keccak_gkr::w_point(KECCAK_IN_BASE, &z, b),
        in_value: claim,
        // The other instances and the zero claims, honest (the cheats target the first instance).
        more: keccak_gkr::prove_rest(tr, commitment, calls, super::f2lane::Prover::Fast, false).expect("the instances after the first"),
    }
}

// --- F2 lane ---

fn f_bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], m: usize, b: usize) {
    let mut v = f2lane::LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [CALL_LOG, m, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    tr.label(&v);
}

/// Hooks of the cheating F2 prover. Default = honest polynomials (no witness check).
#[derive(Clone, Debug, Default)]
struct FCheat {
    /// Solve (C·z)~ so that the zerocheck's final check holds.
    fix_zc: bool,
    /// Solve the reshape's final value so that its final check holds.
    fix_reshape: bool,
    /// Leave κ out of the reshape target.
    omit_kappa: bool,
}

/// The cheating F2 prover (a dense copy of `f2lane::prove`, same transcript).
fn f_cheat<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], circ: &Circuit, calls: &[Vec<u64>], ch: &FCheat) -> WEval {
    let b = calls.len().trailing_zeros() as usize;
    let m = circ.log_rows().max(6);
    let l = m + b;
    f_bind(tr, commitment, m, b);
    tr.grind(grind_bits(l as u64));
    let tau = tr.challenges(l);
    let tab = |sel: fn(&super::f2::Row) -> &Lin| -> Vec<K> {
        let mut t = vec![zero(); 1 << l];
        t.par_chunks_mut(1 << m).zip(calls.par_iter()).for_each(|(o, w)| {
            o.par_iter_mut().enumerate().take(circ.rows.len()).for_each(|(i, x)| *x = kb(sel(&circ.rows[i]).eval(w)));
        });
        t
    };
    let (mut a, mut bt, mut c) = (tab(|r| &r.a), tab(|r| &r.b), tab(|r| &r.c));
    let mut eq = eq_table_par(&tau);
    let mut claim = zero();
    let mut r = Vec::with_capacity(l);
    for _ in 0..l {
        let s = round3(&eq, &a, &bt, &c);
        tr.send(&s);
        tr.grind(grind_bits(3));
        let rv = tr.challenge();
        claim = compressed_eval(s[0], &s[1..], claim, rv);
        for t in [&mut a, &mut bt, &mut c, &mut eq] {
            fold(t, rv);
        }
        r.push(rv);
    }
    let (va, vb, mut vc) = (a[0], bt[0], c[0]);
    if ch.fix_zc && eq[0] * (va * vb + vc) != claim {
        vc = claim * inv(eq[0]) + va * vb;
    }
    tr.send(&[va, vb, vc]);
    tr.grind(grind_bits(2));
    let gamma = tr.challenge();
    let (r_row, r_call) = r.split_at(m);
    let (mut u, kappa) = f2lane::weights(circ, r_row, gamma);
    let mut run = va + gamma * vb + gamma * gamma * vc + if ch.omit_kappa { zero() } else { kappa };
    let mut wc = f2lane::fold_calls_k(calls, r_call);
    let mut rs = Vec::with_capacity(CALL_LOG);
    for _ in 0..CALL_LOG {
        let s = round2(&u, &wc);
        tr.send(&s);
        tr.grind(grind_bits(2));
        let rv = tr.challenge();
        run = compressed_eval(s[0], &s[1..], run, rv);
        fold(&mut u, rv);
        fold(&mut wc, rv);
        rs.push(rv);
    }
    let mut v = wc[0];
    if ch.fix_reshape && u[0] * v != run {
        v = run * inv(u[0]);
    }
    tr.send(&[v]);
    WEval { point: rs.into_iter().chain(r_call.iter().copied()).collect(), value: v }
}

// ---------------------------------------------------------------------------------------------------------------
// The cheating composition (a copy of `batch::prove` with hooks).
// ---------------------------------------------------------------------------------------------------------------

struct Plan<'a> {
    /// The statement the proof is for (digest, b, statement value unless `sv_calls`).
    stmt: &'a [Call],
    /// The committed W (2^b calls).
    commit: &'a [Vec<u64>],
    /// The bits the F2 lane and the Keccak GKR read (default: `commit`).
    lanes: Option<&'a [Vec<u64>]>,
    words: &'a [prime::Words],
    /// The padded calls the statement value is computed from (default: padded(stmt)).
    sv_calls: Option<Vec<Call>>,
    f2: Option<FCheat>,
    k: Option<KCheat>,
    /// Open the claims in another order than the verifier's (statement and F2 swapped).
    swap: bool,
}

impl<'a> Plan<'a> {
    fn new(stmt: &'a [Call], commit: &'a [Vec<u64>], words: &'a [prime::Words]) -> Self {
        Plan { stmt, commit, lanes: None, words, sv_calls: None, f2: None, k: None, swap: false }
    }
}

const CLAIMS: [&str; 9] = ["F2", "prime", "statement", "keccak-out", "keccak-in", "filter-rank", "filter-acc", "filter-Â", "filter-samples"];

struct Proof {
    narg: Vec<u8>,
    /// The prover's own claims that are false on the committed W (it opened the true values instead).
    false_claims: Vec<&'static str>,
}

fn cheat_prove(p: &Plan) -> Proof {
    let circ = &circ().0;
    let b = log_calls(p.stmt.len());
    let pad = padded(p.stmt);
    assert_eq!(p.commit.len(), 1 << b);
    let lanes = p.lanes.unwrap_or(p.commit);
    let mut tr = jt::prover(&statement_digest(&pad));
    let committer = WCommitter::<DefaultHash>::new(CALL_LOG + b).expect("committer");
    let flat: Vec<u64> = p.commit.concat();
    let (com, data) = pcs::commit(&committer, &mut tr, &flat).expect("commit");
    drop(flat);
    let f2c = match &p.f2 {
        None => f2lane::prove(&mut tr, &com, circ, lanes).expect("honest F2 lane"),
        Some(ch) => f_cheat(&mut tr, &com, circ, lanes, ch),
    };
    let kc = match &p.k {
        None => keccak_gkr::prove(&mut tr, &com, lanes).expect("honest Keccak GKR"),
        Some(ch) => k_cheat(&mut tr, &com, lanes, ch),
    };
    let (fp, fv) = super::expand_filter::prove(&mut tr, &com, lanes).expect("honest ExpandA filter");
    // The prime lane's region: the plan's words (they may disagree with W on purpose), with W's F2 bits above them.
    let lay = prime::Layout::new();
    let region: Vec<Vec<u64>> = p
        .words
        .iter()
        .zip(lanes)
        .map(|(w, l)| {
            let mut r = w.bits(&lay);
            for x in lay.used..r.len() * 64 {
                if (l[x / 64] >> (x % 64)) & 1 == 1 {
                    r[x / 64] |= 1 << (x % 64);
                }
            }
            r
        })
        .collect();
    let pc = prime::prove_with_region(&mut tr, &com, &lay, p.words, &region).expect("honest prime lane").0;
    tr.grind(grind_bits((STMT_LOG + b) as u64));
    let rho = tr.challenges(STMT_LOG + b);
    let (rho_y, rho_c) = rho.split_at(STMT_LOG);
    let sv = statement_eval(p.sv_calls.as_deref().unwrap_or(&pad), rho_y, rho_c);
    let mut points = vec![f2c.point, prime_point(&pc.point), statement_point(rho_y, rho_c), kc.out_point, kc.in_point];
    let mut claimed = vec![f2c.value, pc.value, sv, kc.out_value, kc.in_value];
    points.extend(fp);
    claimed.extend(fv);
    // The other Keccak instances and the zero claims (V16), honest.
    let (mp, mv): (Vec<_>, Vec<_>) = kc.more.iter().cloned().unzip();
    points.extend(mp);
    claimed.extend(mv);
    let mut values: Vec<K> = points.iter().map(|pt| w_eval(p.commit, pt)).collect();
    // Claims past CLAIMS are the other Keccak instances' and the zero claims (V16): "keccak-more".
    let false_claims = (0..points.len()).filter(|&i| values[i] != claimed[i]).map(|i| CLAIMS.get(i).copied().unwrap_or("keccak-more")).collect();
    if p.swap {
        points.swap(0, 2);
        values.swap(0, 2);
    }
    pcs::open(&committer, &mut tr, data, &points, &values).expect("the true values open");
    Proof { narg: tr.narg().to_vec(), false_claims }
}

fn verify(stmt: &[Call], narg: &[u8]) -> Result<(), String> {
    batch::verify::<DefaultHash>(stmt, narg).map_err(|e| format!("{e:?}"))
}

/// Logs one attack row and asserts rejection (unless `accept_by_design`).
fn report(name: &str, stmt: &[Call], prover_note: &str, res: &Result<(), String>, accept_by_design: bool) {
    let f = is_false(stmt);
    let verdict = match res {
        Ok(()) => "ACCEPTED".to_string(),
        Err(e) => format!("rejected: {e}"),
    };
    eprintln!("| {name} | statement {} | {prover_note} | {verdict} |", if f { "FALSE" } else { "true" });
    if accept_by_design {
        assert!(res.is_ok(), "{name}: expected acceptance by design");
        assert!(!f, "{name}: an accepted false statement");
    } else {
        assert!(res.is_err(), "ATTACK SUCCEEDS: {name}");
    }
}

fn note(p: &Proof) -> String {
    if p.false_claims.is_empty() {
        "all opened claims true".into()
    } else {
        format!("opening would refuse (false claims: {})", p.false_claims.join(", "))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Standalone sub-protocol harness (no PCS).
// ---------------------------------------------------------------------------------------------------------------

const COM: &[u8] = b"attacks_e2e commitment";

/// Keccak GKR standalone: Ok only if the verifier accepts and both end claims are W's.
fn k_standalone(calls: &[Vec<u64>], ch: &KCheat) -> Result<(), String> {
    let mut tr = jt::prover(COM);
    let out = k_cheat(&mut tr, COM, calls, ch);
    let narg = tr.narg().to_vec();
    let mut v = jt::verifier(COM, &narg);
    let got = keccak_gkr::verify(&mut v, COM, calls.len().trailing_zeros() as usize).map_err(|e| format!("lane rejects: {e:?}"))?;
    v.finish().map_err(|e| format!("{e:?}"))?;
    assert_eq!(got, out);
    let o = w_eval(calls, &got.out_point) == got.out_value;
    let i = w_eval(calls, &got.in_point) == got.in_value;
    // The other instances' claims and the zero claims (V16) go to the same opening.
    let m = got.more.iter().all(|(p, v)| w_eval(calls, p) == *v);
    match (o, i, m) {
        (true, true, true) => Ok(()),
        _ => Err(format!("lane accepts; opening refuses (out claim {}, in claim {}, other instances and zero claims {})", ok(o), ok(i), ok(m))),
    }
}

/// F2 lane standalone: Ok only if the verifier accepts and the end claim is W's.
fn f_standalone(calls: &[Vec<u64>], ch: &FCheat) -> Result<(), String> {
    let circ = &circ().0;
    let mut tr = jt::prover(COM);
    let out = f_cheat(&mut tr, COM, circ, calls, ch);
    let narg = tr.narg().to_vec();
    let mut v = jt::verifier(COM, &narg);
    let got = f2lane::verify(&mut v, COM, circ, calls.len().trailing_zeros() as usize).map_err(|e| format!("lane rejects: {e:?}"))?;
    v.finish().map_err(|e| format!("{e:?}"))?;
    assert_eq!(got, out);
    if w_eval(calls, &got.point) == got.value {
        Ok(())
    } else {
        Err("lane accepts; opening refuses (claim false)".into())
    }
}

fn ok(b: bool) -> &'static str {
    if b {
        "true"
    } else {
        "FALSE"
    }
}

fn row(name: &str, res: &Result<(), String>) {
    eprintln!("| {name} | {} |", match res {
        Ok(()) => "ACCEPTED".to_string(),
        Err(e) => format!("rejected: {e}"),
    });
}

/// One call's honest bits.
fn bits_of(c: &Call) -> Vec<u64> {
    batch::witness(std::slice::from_ref(c)).0.remove(0)
}

/// The Keccak-only forged W of one call (invalid signature claimed valid).
fn keccak_forged(seed: u64) -> (Call, Vec<u64>) {
    let mut c = invalid(seed);
    c.out = true;
    let mut bits = bits_of(&c);
    forge_ctilde(&mut bits, &c);
    (c, bits)
}

// ---------------------------------------------------------------------------------------------------------------
// Sanity: the copies match the honest code.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn sanity_cheating_provers_without_hooks_are_honest() {
    let _g = heavy();
    let c = valid(0xa11);
    let bits = vec![bits_of(&c)];
    // The Keccak copy's transcript equals the honest prover's byte for byte.
    let mut t1 = jt::prover(COM);
    let h = keccak_gkr::prove(&mut t1, COM, &bits).expect("honest");
    let mut t2 = jt::prover(COM);
    let k = k_cheat(&mut t2, COM, &bits, &KCheat::default());
    assert_eq!(h, k);
    assert_eq!(t1.narg(), t2.narg(), "the Keccak copy drifted from keccak_gkr::prove");
    assert_eq!(k_standalone(&bits, &KCheat::default()), Ok(()));
    // The F2 copy likewise.
    let mut t1 = jt::prover(COM);
    let h = f2lane::prove(&mut t1, COM, &circ().0, &bits).expect("honest");
    let mut t2 = jt::prover(COM);
    let f = f_cheat(&mut t2, COM, &circ().0, &bits, &FCheat::default());
    assert_eq!(h, f);
    assert_eq!(t1.narg(), t2.narg(), "the F2 copy drifted from f2lane::prove");
    assert_eq!(f_standalone(&bits, &FCheat::default()), Ok(()));
}

#[test]
fn sanity_composition_without_hooks_verifies_and_claims_are_w() {
    let _g = heavy();
    let calls = vec![valid(0xa21), invalid(0xa23)];
    let (bits, words) = batch::witness(&calls);
    let hooks = Plan { f2: Some(FCheat::default()), k: Some(KCheat::default()), ..Plan::new(&calls, &bits, &words) };
    let p = cheat_prove(&hooks);
    assert!(p.false_claims.is_empty(), "honest claims are W's (incl. the prime point's zero coordinates and the statement selector bits)");
    report("sanity: composed copy, no hooks (2 calls)", &calls, &note(&p), &verify(&calls, &p.narg), true);
    // The honest batch::prove gives the same proof bytes? (prover randomness may differ in the PCS: only verify.)
    let (narg, _) = batch::prove::<DefaultHash>(&calls, &circ().0, &bits, &words).expect("honest");
    assert_eq!(verify(&calls, &narg), Ok(()));
}

#[test]
fn layout_constants_are_aligned() {
    // The claim points fix the selector bits above each region: the regions must be aligned to their sizes.
    let slot = 1usize << (STATE_LOG + PERMS_LOG);
    assert_eq!(KECCAK_IN_BASE % slot, 0);
    assert_eq!(KECCAK_OUT_BASE % slot, 0);
    assert_eq!(STMT_BASE % (1 << STMT_LOG), 0);
    const { assert!(prime::LOG_LOCAL <= CALL_LOG) };
    // Regions are disjoint.
    let regions = [(0usize, 1usize << prime::LOG_LOCAL), (KECCAK_IN_BASE, slot), (KECCAK_OUT_BASE, slot), (STMT_BASE, 1 << STMT_LOG)];
    for (i, &(a, la)) in regions.iter().enumerate() {
        assert!(a + la <= 1 << CALL_LOG);
        for &(b, lb) in &regions[i + 1..] {
            assert!(a + la <= b || b + lb <= a, "overlapping regions {a:#x} {b:#x}");
        }
    }
    const { assert!(F2_REST_BASE >= STMT_BASE + (1 << STMT_LOG) || F2_REST_BASE < STMT_BASE) };
}

// ---------------------------------------------------------------------------------------------------------------
// Keccak GKR standalone (the Keccak-only false W, b = 0).
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn keccak_gkr_attacks_standalone() {
    let _g = heavy();
    let (_, w) = keccak_forged(0xb01);
    let calls = vec![w];
    eprintln!("| Keccak GKR attack (W: c̃′ slot forged) | result |\n|---|---|");
    let cases: Vec<(&str, KCheat)> = vec![
        ("K1 honest rounds, true top claim, no fixes", KCheat::default()),
        ("K2 + solve b0 at every layer (wiring honest)", KCheat { fix_layer: true, ..Default::default() }),
        ("K3 + solve b0 and the wiring value at every layer", KCheat { fix_layer: true, fix_wiring: true, ..Default::default() }),
        ("K4 top claim from Keccak(in) (lie about W_out)", KCheat { out_from_states: true, ..Default::default() }),
        ("K5 forged b1 at layer 11, fixes", KCheat { perturb_b1: Some(11), fix_layer: true, fix_wiring: true, ..Default::default() }),
        ("K6 forged b1 at layer 11, top from Keccak(in), fixes", KCheat { out_from_states: true, perturb_b1: Some(11), fix_layer: true, fix_wiring: true, ..Default::default() }),
    ];
    for (name, ch) in cases {
        let r = k_standalone(&calls, &ch);
        row(name, &r);
        assert!(r.is_err(), "ATTACK SUCCEEDS: {name}");
    }
}

#[test]
fn keccak_gkr_slot_attacks_standalone() {
    let _g = heavy();
    let c = valid(0xb11);
    let honest = bits_of(&c);
    let (circ, _) = circ();
    eprintln!("| Keccak GKR slot attack | GKR result | F2 rows |\n|---|---|---|");
    let unused = USED_PERMS + 3;
    let full = KCheat { fix_layer: true, fix_wiring: true, ..Default::default() };
    // Wrong output bit in an unused slot (no F2 row reads it).
    let mut w = honest.clone();
    flip(&mut w, KECCAK_OUT_BASE + (unused << STATE_LOG) + 77);
    let r = k_standalone(std::slice::from_ref(&w), &full);
    eprintln!("| K7 unused slot, output bit flipped, fixes | {} | {:?} |", fmt(&r), circ.check(&w).is_ok());
    assert!(r.is_err());
    // Output padding g ≥ 1600 nonzero (slot 0).
    let mut w = honest.clone();
    flip(&mut w, KECCAK_OUT_BASE + 1700);
    let r = k_standalone(std::slice::from_ref(&w), &full);
    eprintln!("| K8 output padding g = 1700 set, fixes | {} | rows hold: {} |", fmt(&r), circ.check(&w).is_ok());
    assert!(r.is_err());
    // Wrong RC: the slot's output is Keccak with ι of round 7 changed (an unused slot, so the F2 rows hold).
    let mut w = honest.clone();
    let mut a = [0u64; 25];
    for rr in 0..24 {
        super::keccak::round(&mut a, if rr == 7 { RC[7] ^ 0x8000 } else { RC[rr] });
    }
    let ob = (KECCAK_OUT_BASE + (unused << STATE_LOG)) / 64;
    w[ob..ob + 25].copy_from_slice(&a);
    assert_eq!(circ.check(&w), Ok(()), "unused outputs are not read by F2 rows");
    let r = k_standalone(std::slice::from_ref(&w), &KCheat { rc_tweak: None, ..full.clone() });
    eprintln!("| K9 unused slot = Keccak with RC_7 ^ 0x8000, honest states, fixes | {} | rows hold: true |", fmt(&r));
    assert!(r.is_err());
    // The same, the prover's states also using the wrong RC in that round for every slot.
    let r = k_standalone(std::slice::from_ref(&w), &KCheat { rc_tweak: Some((7, 0x8000)), ..full.clone() });
    eprintln!("| K10 prover's states use RC_7 ^ 0x8000 everywhere, fixes | {} | rows hold: true |", fmt(&r));
    assert!(r.is_err());
    // Slot mixup: outputs of slots 3 and 4 swapped.
    let mut w = honest.clone();
    let (o3, o4) = ((KECCAK_OUT_BASE + (3 << STATE_LOG)) / 64, (KECCAK_OUT_BASE + (4 << STATE_LOG)) / 64);
    for l in 0..25 {
        w.swap(o3 + l, o4 + l);
    }
    let r = k_standalone(std::slice::from_ref(&w), &full);
    eprintln!("| K11 outputs of slots 3 and 4 swapped, fixes | {} | rows hold: {} |", fmt(&r), circ.check(&w).is_ok());
    assert!(r.is_err());
    // Input padding g ≥ 1600 nonzero, the prover's bottom table is W's (padding included): the GKR is indifferent to
    // input padding (by design: wiring weights are 0 there); the F2 rows pin it to 0.
    let mut w = honest.clone();
    flip(&mut w, KECCAK_IN_BASE + (5 << STATE_LOG) + 1800);
    let r = k_standalone(std::slice::from_ref(&w), &KCheat { v0_from_w: true, ..Default::default() });
    let rows = circ.check(&w);
    eprintln!("| K12 input padding g = 1800 set, bottom from W (by design) | {} | rows hold: {} |", fmt(&r), rows.is_ok());
    assert!(r.is_ok(), "the GKR does not constrain input padding");
    assert!(rows.is_err(), "the F2 rows must reject input padding");
    // An unused slot with a nonzero input and its true Keccak-f output: the GKR accepts (it is a true permutation);
    // the F2 rows pin unused inputs to 0.
    let mut w = honest.clone();
    let mut x: [u64; 25] = std::array::from_fn(|i| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1));
    let ib = (KECCAK_IN_BASE + (unused << STATE_LOG)) / 64;
    w[ib..ib + 25].copy_from_slice(&x);
    super::keccak::f1600(&mut x);
    w[ob..ob + 25].copy_from_slice(&x);
    let r = k_standalone(std::slice::from_ref(&w), &KCheat::default());
    let rows = circ.check(&w);
    eprintln!("| K13 unused slot with input X ≠ 0, output f(X) (by design) | {} | rows hold: {} |", fmt(&r), rows.is_ok());
    assert!(r.is_ok());
    assert!(rows.is_err(), "the F2 rows must pin unused slot inputs to 0");
}

fn fmt(r: &Result<(), String>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(e) => format!("rejected: {e}"),
    }
}

#[test]
fn keccak_gkr_copy_mixup_two_calls_standalone() {
    let _g = heavy();
    // b = 1: call 1's used slot 0 output replaced by call 0's slot 0 output (a copy-index mixup across calls).
    let (c0, c1) = (valid(0xb21), valid(0xb23));
    let (bits, _) = batch::witness(&[c0, c1]);
    let mut w = bits.clone();
    let o = KECCAK_OUT_BASE / 64;
    let src: Vec<u64> = w[0][o..o + 25].to_vec();
    w[1][o..o + 25].copy_from_slice(&src);
    let r = k_standalone(&w, &KCheat { fix_layer: true, fix_wiring: true, ..Default::default() });
    row("K14 (2 calls) call 1 slot 0 output := call 0 slot 0 output, fixes", &r);
    assert!(r.is_err());
}

// ---------------------------------------------------------------------------------------------------------------
// F2 lane standalone (the F2-only false W, b = 0) and Lin semantics.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn f2_lane_attacks_standalone() {
    let _g = heavy();
    let mut c = invalid(0xc01);
    c.out = true;
    let w = vec![bits_of(&c)];
    assert!(circ().0.check(&w[0]).is_err());
    eprintln!("| F2 lane attack (W: out flipped, one row violated) | result |\n|---|---|");
    let cases: Vec<(&str, FCheat)> = vec![
        ("F1 honest rounds on the violated rows, no fixes", FCheat::default()),
        ("F2 + solve (C·z)~ (reshape honest)", FCheat { fix_zc: true, ..Default::default() }),
        ("F3 + solve (C·z)~ and the reshape value", FCheat { fix_zc: true, fix_reshape: true, ..Default::default() }),
        ("F4 κ omitted, fixes", FCheat { fix_zc: true, fix_reshape: true, omit_kappa: true }),
    ];
    for (name, ch) in cases {
        let r = f_standalone(&w, &ch);
        row(name, &r);
        assert!(r.is_err(), "ATTACK SUCCEEDS: {name}");
    }
    // (κ omitted with no fixes is a no-op: the round messages come from the tables, not from the prover's running
    // claim, so the proof is the honest one. F4 is the meaningful κ case.)
}

#[test]
fn f2_lin_repeated_bits_cancel_consistently() {
    // Toy circuit: rows with repeated bits (b ⊕ b cancels in Lin::eval and in the verifier's weights alike).
    use super::f2::Builder;
    let mut bld = Builder::new();
    let x = bld.alloc(4);
    // 1·(x0 ⊕ x0 ⊕ x1) = 0  ⇒ x1 = 0 ; x2·(x3 ⊕ x3 ⊕ 1) = x2 ⊕ x0 ⊕ x0.
    bld.zero(Lin { bits: vec![x as u32, x as u32, x as u32 + 1], one: false });
    bld.row(Lin::bit(x + 2), Lin { bits: vec![x as u32 + 3, x as u32 + 3], one: true }, Lin { bits: vec![x as u32 + 2, x as u32, x as u32], one: false });
    let circ = bld.circuit;
    let mk = |v: [bool; 4]| {
        let mut w = vec![0u64; (1 << CALL_LOG) / 64];
        for (i, &b) in v.iter().enumerate() {
            set(&mut w, x + i, b);
        }
        w
    };
    let good = mk([true, false, true, true]);
    assert_eq!(circ.check(&good), Ok(()));
    let bad = mk([true, true, false, false]);
    assert!(circ.check(&bad).is_err());
    // Honest proof on the good W verifies and binds.
    let mut tr = jt::prover(COM);
    let out = f2lane::prove(&mut tr, COM, &circ, std::slice::from_ref(&good)).expect("honest");
    let narg = tr.narg().to_vec();
    let mut v = jt::verifier(COM, &narg);
    assert_eq!(f2lane::verify(&mut v, COM, &circ, 0).expect("verifies"), out);
    assert_eq!(w_eval(std::slice::from_ref(&good), &out.point), out.value);
    // The bad W: cheating prover with all fixes is caught at the opening (the repeated bits cancel in the verifier's
    // weights exactly as in Lin::eval, so there is no gap to exploit).
    let mut tr = jt::prover(COM);
    let o = f_cheat(&mut tr, COM, &circ, std::slice::from_ref(&bad), &FCheat { fix_zc: true, fix_reshape: true, ..Default::default() });
    let narg = tr.narg().to_vec();
    let mut v = jt::verifier(COM, &narg);
    let got = f2lane::verify(&mut v, COM, &circ, 0).expect("the fixed transcript passes the lane's checks");
    assert_eq!(got, o);
    assert_ne!(w_eval(std::slice::from_ref(&bad), &got.point), got.value, "but its claim on W is false");
    eprintln!("| F6 Lin with repeated bits (toy) | weights and eval agree; forged claim false on W |");
}

// ---------------------------------------------------------------------------------------------------------------
// End to end: false statements through the full batch proof.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn e2e_keccak_only_false_statement() {
    let _g = heavy();
    let (forged, wf) = keccak_forged(0xd01);
    let other = valid(0xd03);
    let stmt = vec![other.clone(), forged];
    assert!(is_false(&stmt));
    let (mut bits, words) = batch::witness(&[other.clone(), invalid(0xd01)]);
    bits[1] = wf;
    // The prime words are honest for both calls (out does not enter them); F2 rows hold on both.
    for b in &bits {
        assert_eq!(circ().0.check(b), Ok(()));
    }
    eprintln!("| attack | statement | prover | batch::verify |\n|---|---|---|---|");
    let full = KCheat { fix_layer: true, fix_wiring: true, ..Default::default() };
    let p = cheat_prove(&Plan { k: Some(full), ..Plan::new(&stmt, &bits, &words) });
    report("E1 Keccak-only false W (2 calls), GKR with solved finals", &stmt, &note(&p), &verify(&stmt, &p.narg), false);
    // The forged slot (the challenge hash's last block) lies in the first GKR instance, or (ML-DSA-87) in another one,
    // whose claims are "keccak-more" (V16).
    let in_first = USED_PERMS - circuit::MSG_BLOCKS - TR_BLOCKS - 1 < 1 << keccak_gkr::LOG0;
    assert!(p.false_claims.contains(&if in_first { "keccak-in" } else { "keccak-more" }), "{:?}", p.false_claims);
    let p = cheat_prove(&Plan { k: Some(KCheat { out_from_states: true, ..Default::default() }), ..Plan::new(&stmt, &bits, &words) });
    report("E2 Keccak-only false W, GKR claims W_out = Keccak(W_in)", &stmt, &note(&p), &verify(&stmt, &p.narg), false);
    if in_first {
        assert_eq!(p.false_claims, vec!["keccak-out"]);
    } else {
        assert!(!p.false_claims.is_empty() && p.false_claims.iter().all(|c| *c == "keccak-more"), "{:?}", p.false_claims);
    }
    let p = cheat_prove(&Plan { k: Some(KCheat::default()), ..Plan::new(&stmt, &bits, &words) });
    report("E3 Keccak-only false W, GKR honest rounds, no fixes", &stmt, &note(&p), &verify(&stmt, &p.narg), false);
}

#[test]
fn e2e_f2_only_false_statement() {
    let _g = heavy();
    // b = 0: one valid signature claimed invalid (out = 0 on a valid call).
    let mut c = valid(0xd11);
    c.out = false;
    let stmt = vec![c];
    let (bits, words) = batch::witness(&stmt);
    assert!(circ().0.check(&bits[0]).is_err());
    let p = cheat_prove(&Plan { f2: Some(FCheat { fix_zc: true, fix_reshape: true, ..Default::default() }), ..Plan::new(&stmt, &bits, &words) });
    report("E4 F2-only false W (valid call, out = 0), F2 with solved finals", &stmt, &note(&p), &verify(&stmt, &p.narg), false);
    assert_eq!(p.false_claims, vec!["F2"]);
    let p = cheat_prove(&Plan { f2: Some(FCheat::default()), ..Plan::new(&stmt, &bits, &words) });
    report("E5 F2-only false W, F2 honest rounds, no fixes", &stmt, &note(&p), &verify(&stmt, &p.narg), false);
    let p = cheat_prove(&Plan { f2: Some(FCheat { fix_zc: true, ..Default::default() }), ..Plan::new(&stmt, &bits, &words) });
    report("E6 F2-only false W, F2 zerocheck final solved, reshape honest", &stmt, &note(&p), &verify(&stmt, &p.narg), false);
}

// ---------------------------------------------------------------------------------------------------------------
// End to end: composition.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn e2e_statement_and_w_mismatch() {
    let _g = heavy();
    // S′ (true): call 1 = (pk, μ, σ_valid, 1). S (false): call 1 = (pk, μ, σ_invalid, 1). Lanes run on W(S′); the proof
    // is for S.
    let a = valid(0xd21);
    let good = valid(0xd23);
    let mut bad = invalid(0xd23);
    bad.out = true;
    let s_true = vec![a.clone(), good];
    let s_false = vec![a, bad];
    let (bits, words) = batch::witness(&s_true);
    let p = cheat_prove(&Plan::new(&s_false, &bits, &words));
    report("E7 proof for S (false) on W(S′) (true), statement value from S", &s_false, &note(&p), &verify(&s_false, &p.narg), false);
    assert_eq!(p.false_claims, vec!["statement"]);
    let p = cheat_prove(&Plan { sv_calls: Some(padded(&s_true)), ..Plan::new(&s_false, &bits, &words) });
    report("E8 proof for S on W(S′), statement value from S′", &s_false, &note(&p), &verify(&s_false, &p.narg), false);
    // The honest proof of S′ presented for S.
    let (narg, _) = batch::prove::<DefaultHash>(&s_true, &circ().0, &bits, &words).expect("honest");
    report("E9 honest proof of S′ presented for S", &s_false, "honest", &verify(&s_false, &narg), false);
    // Statement-only flip on the honest proof (the e2e test's case, for the table).
    let mut flipped = s_true.clone();
    flipped[0].out = false;
    report("E10 honest proof of S′, out of call 0 flipped in the statement", &flipped, "honest", &verify(&flipped, &narg), false);
    // A proof made for W presented with a commitment to W′ (one F2-rest bit differs): lanes on W, commit W′.
    let mut w2 = bits.clone();
    flip(&mut w2[1], F2_REST_BASE + 12345);
    let p = cheat_prove(&Plan { lanes: Some(&bits), ..Plan::new(&s_true, &w2, &words) });
    report("E11 lanes on W, commitment to W′ (one F2 bit)", &s_true, &note(&p), &verify(&s_true, &p.narg), false);
    assert!(!p.false_claims.is_empty());
    // Claims opened in another order (all true).
    let p = cheat_prove(&Plan { swap: true, ..Plan::new(&s_true, &bits, &words) });
    report("E12 claims opened with the F2 and statement claims swapped", &s_true, &note(&p), &verify(&s_true, &p.narg), false);
    // Prime lane on words with calls 0 and 1 swapped (each call's relations hold; the call coordinates differ).
    let swapped = vec![words[1].clone(), words[0].clone()];
    let p = cheat_prove(&Plan::new(&s_true, &bits, &swapped));
    report("E13 prime lane on the calls' words in swapped order", &s_true, &note(&p), &verify(&s_true, &p.narg), false);
    assert_eq!(p.false_claims, vec!["prime"]);
}

#[test]
fn e2e_padding_replay_truncation() {
    let _g = heavy();
    let (a, b, c, d) = (valid(0xd31), invalid(0xd33), valid(0xd35), valid(0xd37));
    let three = vec![a.clone(), b.clone(), c.clone()];
    let (bits, words) = batch::witness(&three);
    let (narg, _) = batch::prove::<DefaultHash>(&three, &circ().0, &bits, &words).expect("honest");
    assert_eq!(verify(&three, &narg), Ok(()));
    // Padded call 3 differs from call 0 in W (it is another TRUE call D).
    let mut pbits = bits.clone();
    let mut pwords = words.clone();
    let (db, dw) = batch::witness(std::slice::from_ref(&d));
    pbits[3] = db[0].clone();
    pwords[3] = dw[0].clone();
    let p = cheat_prove(&Plan::new(&three, &pbits, &pwords));
    report("E14 N′ = 3, W's padded call 3 is another call D", &three, &note(&p), &verify(&three, &p.narg), false);
    let mut sv = padded(&three);
    sv[3] = d.clone();
    let p = cheat_prove(&Plan { sv_calls: Some(sv), ..Plan::new(&three, &pbits, &pwords) });
    report("E15 the same with the statement value padded by D", &three, &note(&p), &verify(&three, &p.narg), false);
    // Replay.
    report("E16 proof of [A,B,C] for [A,B,C,A] (same padded statement; the digest binds N′)", &[a.clone(), b.clone(), c.clone(), a.clone()], "honest", &verify(&[a.clone(), b.clone(), c.clone(), a.clone()], &narg), false);
    report("E17 proof of [A,B,C] for [A,B,C,B]", &[a.clone(), b.clone(), c.clone(), b.clone()], "honest", &verify(&[a.clone(), b.clone(), c.clone(), b.clone()], &narg), false);
    report("E18 proof of [A,B,C] for [A,B]", &[a.clone(), b.clone()], "honest", &verify(&[a.clone(), b.clone()], &narg), false);
    report("E19 proof of [A,B,C] for [A,D,C]", &[a.clone(), d.clone(), c.clone()], "honest", &verify(&[a.clone(), d.clone(), c.clone()], &narg), false);
    let mut bb = b.clone();
    bb.out = true;
    report("E20 proof of [A,B,C] for [A,B(out=1),C]", &[a.clone(), bb.clone(), c.clone()], "honest", &verify(&[a.clone(), bb, c.clone()], &narg), false);
    // Truncation / extension / bit flips.
    report("E21 truncated by one byte", &three, "honest", &verify(&three, &narg[..narg.len() - 1]), false);
    let mut ext = narg.clone();
    ext.push(0);
    report("E22 extended by one byte", &three, "honest", &verify(&three, &ext), false);
    let mut ext = narg.clone();
    ext.extend_from_slice(&narg[narg.len() - 16..]);
    report("E23 extended by a copy of the last 16 bytes", &three, "honest", &verify(&three, &ext), false);
    for at in [narg.len() / 3, narg.len() / 2, narg.len() - 20] {
        let mut t = narg.clone();
        t[at] ^= 1;
        report(&format!("E24 bit flip at byte {at}"), &three, "honest", &verify(&three, &t), false);
    }
    // A b = 0 proof for [A] presented for [A, A].
    let (b1, w1) = batch::witness(std::slice::from_ref(&a));
    let (n1, _) = batch::prove::<DefaultHash>(std::slice::from_ref(&a), &circ().0, &b1, &w1).expect("honest");
    assert_eq!(verify(std::slice::from_ref(&a), &n1), Ok(()));
    report("E25 proof of [A] for [A,A]", &[a.clone(), a.clone()], "honest", &verify(&[a.clone(), a.clone()], &n1), false);
}

#[test]
fn statement_point_selects_the_statement_region() {
    // No proof: W~(statement point) equals S~(ρ) on an honest W, and differs after any statement-region bit flip.
    let _g = heavy();
    let calls = vec![valid(0xe01), invalid(0xe03)];
    let (bits, _) = batch::witness(&calls);
    let mut rng = crate::protocol::TestRng(0xe05);
    let rho: Vec<K> = rng.ks(STMT_LOG + 1);
    let (ry, rc) = rho.split_at(STMT_LOG);
    let pt = statement_point(ry, rc);
    assert_eq!(w_eval(&bits, &pt), statement_eval(&padded(&calls), ry, rc));
    let mut w = bits.clone();
    flip(&mut w[1], STMT_BASE + 8 * STMT_OUT + 3); // an out byte's high bit
    assert_ne!(w_eval(&w, &pt), statement_eval(&padded(&calls), ry, rc));
}

#[test]
fn empty_statement_and_garbage_do_not_verify() {
    // An empty statement: batch::verify must not accept (it panics in `padded`'s assert today: a robustness note,
    // not a soundness problem).
    let r = std::panic::catch_unwind(|| batch::verify::<DefaultHash>(&[], &[0u8; 64]));
    match &r {
        Ok(v) => assert!(v.is_err(), "ATTACK SUCCEEDS: empty statement accepted"),
        Err(_) => panic!("E26: batch::verify must reject an empty statement, not panic"),
    }
    // Garbage and empty proofs for a real statement.
    let calls = vec![valid(0xe11)];
    report("E27 empty proof", &calls, "none", &verify(&calls, &[]), false);
    report("E28 4 KB of zeros", &calls, "none", &verify(&calls, &[0u8; 4096]), false);
}

/// Unused import guard for the verifier trait (k_standalone uses VerifierTr through keccak_gkr::verify).
#[allow(dead_code)]
fn _uses<V: VerifierTr>() {}
