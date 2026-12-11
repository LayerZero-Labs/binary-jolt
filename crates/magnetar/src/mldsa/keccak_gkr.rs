// SPDX-License-Identifier: MIT OR Apache-2.0
//! Data-parallel GKR for Keccak-f[1600] (specs/nullstar/mldsa.md V4.1, open question O1): proves out = Keccak-f(in)
//! for every permutation slot of every call, with only the input and output states committed in W
//! ([`super::f2`]: KECCAK_IN_BASE, KECCAK_OUT_BASE; 2^PERMS_LOG slots of 2^STATE_LOG bits per call).
//!
//! **Layers.** V_0 = in, V_24 = out, V_{r+1} = round_r(V_r) on every copy x_c = (slot k, call c). Position
//! g = 64·lane + bit (g < 1600; padding positions are 0 in every V_{r+1}). Let B = ρπθ(V_r) (linear, 11 terms per
//! bit), B1(g) = B(lane x+1), B2(g) = B(lane x+2) (same row y, same bit). Then over K (characteristic 2)
//!   V_{r+1}(g, x_c) = B + B2 + B1·B2 + RC_r(g),
//! since ¬B1·B2 = B2 + B1·B2.
//!
//! **One layer** reduces a claim V_{r+1}~(z_g, z_c) = v to a claim on V_r:
//! 1. sumcheck of Σ_{g,c} eq(z, (g, c))·(B + B2 + B1·B2) = v + RC_r~(z_g) over 11 + 7 + b variables (degree 3);
//!    the prover sends B~, B1~, B2~ at the end point (r_g, r_c) and the verifier checks eq·(b0 + b2 + b1·b2);
//! 2. α, then the sumcheck of Σ_y w(y)·V_r~(y, r_c) = b0 + α·b1 + α²·b2 over the 11 state variables (degree 2),
//!    with w(y) = Σ_g eq(r_g, g)·(L0 + α·L1 + α²·L2)(g, y), the wiring the verifier computes in O(2^11 · 11).
//!    It ends at V_r~(r_y, r_c): the next layer's claim.
//!
//! The layer sumcheck is [`super::f2lane::zerocheck_bits`] on the bit tables (a, b, c) = (B1, B2, B + B2): the first
//! rounds run on the packed bits, then K tables of 2^(l − 5) entries, with a split eq table.
//!
//! **Ends.** The top claim W_out~(z) (z drawn after the commitment; the prover sends the value) and the bottom claim
//! W_in~(z_0) are claims on W ([`KeccakClaims`]), opened with the others.

use super::f2::{CALL_LOG, KECCAK_IN_BASE, KECCAK_OUT_BASE, PERMS_LOG, STATE_LOG};
use super::params::{KECCAK_GKR, KECCAK_ZERO};
use super::f2lane::{zerocheck_bits, Prover};
use super::keccak::{RC, RHO};
use crate::field::eq::eq_table_par;
use crate::protocol::{compressed_eval, eq1, grind_bits, one, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use rayon::prelude::*;

pub const LABEL: &[u8] = super::params::KECCAK_LABEL;
/// The label before the zero claims' point (V16).
pub const ZERO_LABEL: &[u8] = b"magnetar/mldsa/keccak-zero-slots/v1";
/// log2 of the first instance's slots (the one [`prove`]'s main claims are of).
pub const LOG0: usize = KECCAK_GKR[0].1;
/// The slots the instances cover, [0, KECCAK_COVER): every used permutation's.
pub const KECCAK_COVER: usize = {
    let (s, l) = KECCAK_GKR[KECCAK_GKR.len() - 1];
    s + (1 << l)
};
const _: () = {
    // The instances tile [0, KECCAK_COVER) and the zero blocks [KECCAK_COVER, 2^PERMS_LOG), each block aligned.
    let mut at = 0;
    let mut i = 0;
    while i < KECCAK_GKR.len() {
        let (s, l) = KECCAK_GKR[i];
        assert!(s == at && s % (1 << l) == 0);
        at = s + (1 << l);
        i += 1;
    }
    assert!(at >= super::circuit::USED_PERMS);
    let mut i = 0;
    while i < KECCAK_ZERO.len() {
        let (s, l) = KECCAK_ZERO[i];
        assert!(s == at && s % (1 << l) == 0);
        at = s + (1 << l);
        i += 1;
    }
    assert!(at == 1 << PERMS_LOG);
};
const WORDS: usize = 1 << (STATE_LOG - 6); // 32 u64 words per state

/// The lane's two claims on W: the outputs at the top point and the inputs at the bottom point (W coordinates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakClaims {
    pub out_point: Vec<K>,
    pub out_value: K,
    pub in_point: Vec<K>,
    pub in_value: K,
    /// The other instances' (out, in) claims, then the zero claims (V16), in order: (point, value).
    pub more: Vec<(Vec<K>, K)>,
}

/// W's point of a claim on the first instance's block of a state region (`base` its region) at (z_g ‖ z_k ‖ z_c).
pub fn w_point(base: usize, z: &[K], b: usize) -> Vec<K> {
    w_point_at(base + (KECCAK_GKR[0].0 << STATE_LOG), LOG0, z, b)
}

/// W's point of a claim on the 2^log-slot block at bit `base` (aligned) at (z_g ‖ z_k ‖ z_c).
pub fn w_point_at(base: usize, log: usize, z: &[K], b: usize) -> Vec<K> {
    let lo = STATE_LOG + log;
    assert_eq!(z.len(), lo + b);
    let mut p = z[..lo].to_vec();
    for bit in lo..CALL_LOG {
        p.push(if (base >> bit) & 1 == 1 { one() } else { zero() });
    }
    p.extend_from_slice(&z[lo..]);
    p
}

/// The 11 positions y of V_r that B(g) sums (g in lane X + 5Y, bit z; g < 1600).
fn l0(g: usize) -> [usize; 11] {
    let (lane, z) = (g / 64, g % 64);
    let (bx, by) = (lane % 5, lane / 5);
    // B[X, Y] = rot(A'[x, y], ρ[x, y]) with X = y, Y = 2x + 3y: y = X, x = 3(Y − 3X) mod 5.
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

/// g of lane (x + d, y), same bit.
fn shift(g: usize, d: usize) -> usize {
    let (lane, z) = (g / 64, g % 64);
    64 * ((lane % 5 + d) % 5 + 5 * (lane / 5)) + z
}

/// w(y) = Σ_g eq(r_g, g)·(L0 + α L1 + α² L2)(g, y).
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

/// RC_r~(z_g).
fn rc_eval(r: usize, z_g: &[K]) -> K {
    let e = eq_table_par(z_g);
    (0..64).filter(|&j| (RC[r] >> j) & 1 == 1).fold(zero(), |acc, j| acc + e[j])
}

/// B, B1, B2 lanes of one state.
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

/// Every copy's states V_0..V_24 for the instance of 2^log slots from `slot0` (copy index k + 2^log·c).
fn states(calls: &[Vec<u64>], slot0: usize, log: usize) -> Vec<[[u64; 25]; 25]> {
    let slots = 1usize << log;
    (0..calls.len() * slots)
        .into_par_iter()
        .map(|ci| {
            let (k, c) = (ci % slots, ci / slots);
            let base = (KECCAK_IN_BASE + ((slot0 + k) << STATE_LOG)) / 64;
            let mut a: [u64; 25] = std::array::from_fn(|l| calls[c][base + l]);
            let mut out = [[0u64; 25]; 25];
            out[0] = a;
            for r in 0..24 {
                super::keccak::round(&mut a, RC[r]);
                out[r + 1] = a;
            }
            out
        })
        .collect()
}

fn fold(t: &mut Vec<K>, r: K) {
    let h = t.len() / 2;
    *t = (0..h).into_par_iter().with_min_len(1 << 12).map(|y| t[2 * y] + r * (t[2 * y] + t[2 * y + 1])).collect();
}

/// The instance's label: the commitment, STATE_LOG, log, b and, unless the instance is the whole region (one instance),
/// its first slot.
fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], b: usize, slot0: usize, log: usize) {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [STATE_LOG, log, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    if (slot0, log) != (0, PERMS_LOG) {
        v.extend_from_slice(&(slot0 as u64).to_le_bytes());
    }
    tr.label(&v);
}

/// Prove every used slot of every call (2^b calls' 2^CALL_LOG-bit vectors): each instance in turn, then the zero
/// claims on the unused blocks (V16).
pub fn prove<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>]) -> Result<KeccakClaims> {
    prove_with(tr, commitment, calls, Prover::Fast)
}

pub(crate) fn prove_with<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], how: Prover) -> Result<KeccakClaims> {
    let (slot0, log) = KECCAK_GKR[0];
    let mut first = prove_instance(tr, commitment, calls, how, slot0, log, true)?;
    first.more = prove_rest(tr, commitment, calls, how, true)?;
    Ok(first)
}

/// The instances after the first and the zero claims, as [`KeccakClaims::more`]. `check`: refuse a W whose outputs are
/// not Keccak-f of its inputs or whose unused blocks are not zero (off for the attack tests' cheating prover, which
/// continues with this after its first instance and lets the verifier find the false claims).
pub(crate) fn prove_rest<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], how: Prover, check: bool) -> Result<Vec<(Vec<K>, K)>> {
    let mut more = Vec::new();
    for &(slot0, log) in &KECCAK_GKR[1..] {
        let c = prove_instance(tr, commitment, calls, how, slot0, log, check)?;
        more.extend([(c.out_point, c.out_value), (c.in_point, c.in_value)]);
    }
    let b = calls.len().trailing_zeros() as usize;
    for &(slot0, log) in KECCAK_ZERO {
        for region in [KECCAK_OUT_BASE, KECCAK_IN_BASE] {
            let lo = (region + (slot0 << STATE_LOG)) / 64;
            if check && calls.iter().any(|w| w[lo..lo + ((1 << log) << STATE_LOG) / 64].iter().any(|&x| x != 0)) {
                return Err(Error::Witness("keccak GKR: an unused slot is not zero"));
            }
        }
    }
    if !KECCAK_ZERO.is_empty() {
        tr.label(ZERO_LABEL);
        tr.grind(grind_bits(zero_loss(b)));
        more.extend(zero_claims(&tr.challenges(zero_vars(b)), b));
    }
    Ok(more)
}

/// The zero claims' point size: the largest unused block's state and slot variables, then the calls'.
fn zero_vars(b: usize) -> usize {
    STATE_LOG + KECCAK_ZERO.iter().map(|&(_, l)| l).max().unwrap_or(0) + b
}

/// The zero claims' loss: a nonzero block's polynomial vanishes at the point with probability at most its variables
/// over |K|, summed over both regions' blocks.
fn zero_loss(b: usize) -> u64 {
    KECCAK_ZERO.iter().map(|&(_, l)| 2 * (STATE_LOG + l + b) as u64).sum()
}

/// The zero claims (V16) at the point z (drawn after the label and the grinding for [`zero_loss`]): each unused block
/// of both regions is claimed 0 at z's restriction (its state and slot coordinates, then the calls').
fn zero_claims(z: &[K], b: usize) -> Vec<(Vec<K>, K)> {
    let max = KECCAK_ZERO.iter().map(|&(_, l)| l).max().unwrap_or(0);
    let mut out = Vec::new();
    for &(slot0, log) in KECCAK_ZERO {
        let zl: Vec<K> = z[..STATE_LOG + log].iter().chain(&z[STATE_LOG + max..]).copied().collect();
        for region in [KECCAK_OUT_BASE, KECCAK_IN_BASE] {
            out.push((w_point_at(region + (slot0 << STATE_LOG), log, &zl, b), zero()));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn prove_instance<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], how: Prover, slot0: usize, log: usize, check: bool) -> Result<KeccakClaims> {
    let b = calls.len().trailing_zeros() as usize;
    let lc = log + b; // copy variables
    let l1 = STATE_LOG + lc;
    bind(tr, commitment, b, slot0, log);
    let st = states(calls, slot0, log);
    // The committed outputs must be Keccak-f of the committed inputs.
    let slots = 1usize << log;
    for (ci, s) in st.iter().enumerate() {
        let (k, c) = (ci % slots, ci / slots);
        let base = (KECCAK_OUT_BASE + ((slot0 + k) << STATE_LOG)) / 64;
        if check && (0..WORDS).any(|l| calls[c][base + l] != if l < 25 { s[24][l] } else { 0 }) {
            return Err(Error::Witness("keccak GKR: an output slot is not Keccak-f of its input"));
        }
    }
    tr.grind(grind_bits(l1 as u64));
    let mut z = tr.challenges(l1);
    // V_24~(z) from the outputs.
    let table_of = |r: usize| -> Vec<u64> {
        let mut t = vec![0u64; st.len() * WORDS];
        t.par_chunks_mut(WORDS).zip(st.par_iter()).for_each(|(o, s)| o[..25].copy_from_slice(&s[r]));
        t
    };
    let mle_bits = |t: &[u64], p: &[K]| -> K {
        let e = eq_table_par(p);
        t.par_iter().enumerate().map(|(wi, &w)| {
            let mut acc = zero();
            let mut x = w;
            while x != 0 {
                let j = x.trailing_zeros() as usize;
                acc += e[wi * 64 + j];
                x &= x - 1;
            }
            acc
        }).reduce(zero, |a, c| a + c)
    };
    let out_value = mle_bits(&table_of(24), &z);
    tr.send(&[out_value]);
    let top = z.clone();
    let mut claim = out_value;
    let g2 = grind_bits(2);
    for r in (0..24).rev() {
        // Bit tables of the zerocheck's a = B1, b = B2, c = B + B2 from V_r.
        let mut tb = [vec![0u64; st.len() * WORDS], vec![0u64; st.len() * WORDS], vec![0u64; st.len() * WORDS]];
        {
            let [t0, t1, t2] = &mut tb;
            t0.par_chunks_mut(WORDS).zip(t1.par_chunks_mut(WORDS)).zip(t2.par_chunks_mut(WORDS)).zip(st.par_iter()).for_each(|(((o0, o1), o2), s)| {
                let [b0, b1, b2] = b_lanes(&s[r]);
                o0[..25].copy_from_slice(&b1);
                o1[..25].copy_from_slice(&b2);
                for l in 0..25 {
                    o2[l] = b0[l] ^ b2[l];
                }
            });
        }
        let target = claim + rc_eval(r, &z[..STATE_LOG]);
        // Σ eq(z, ·)·(B1·B2 + B + B2) = target; the zerocheck checks its own last claim.
        let (pt, [va, vb, vc]) = zerocheck_bits(tr, &z, tb, target, how).map_err(|_| Error::Witness("keccak GKR: layer sumcheck"))?;
        let (v0, v1, v2) = (vc + vb, va, vb);
        tr.send(&[v0, v1, v2]);
        tr.grind(g2);
        let alpha = tr.challenge();
        let (r_g, r_c) = pt.split_at(STATE_LOG);
        // Sumcheck 2 over y: Σ_y w(y)·Vr(y) with Vr(y) = Σ_copies eq(r_c, copy)·V_r(y, copy).
        let mut w = wiring(r_g, alpha);
        let ec = eq_table_par(r_c);
        let mut vr: Vec<K> = (0..1usize << STATE_LOG)
            .into_par_iter()
            .map(|y| {
                let (lane, j) = (y / 64, y % 64);
                if lane >= 25 {
                    return zero();
                }
                st.iter().zip(&ec).fold(zero(), |acc, (s, &e)| if (s[r][lane] >> j) & 1 == 1 { acc + e } else { acc })
            })
            .collect();
        let mut run2 = v0 + alpha * v1 + alpha * alpha * v2;
        let mut ry = Vec::with_capacity(STATE_LOG);
        for _ in 0..STATE_LOG {
            let h = w.len() / 2;
            let (mut c0, mut c2) = (zero(), zero());
            for y in 0..h {
                let (p0, p1, q0, q1) = (w[2 * y], w[2 * y + 1], vr[2 * y], vr[2 * y + 1]);
                c0 += p0 * q0;
                c2 += (p0 + p1) * (q0 + q1);
            }
            tr.send(&[c0, c2]);
            tr.grind(g2);
            let rv = tr.challenge();
            run2 = compressed_eval(c0, &[c2], run2, rv);
            fold(&mut w, rv);
            fold(&mut vr, rv);
            ry.push(rv);
        }
        if w[0] * vr[0] != run2 {
            return Err(Error::Witness("keccak GKR: wiring sumcheck"));
        }
        tr.send(&[vr[0]]);
        claim = vr[0];
        z = ry.into_iter().chain(r_c.iter().copied()).collect();
    }
    let (ob, ib) = (KECCAK_OUT_BASE + (slot0 << STATE_LOG), KECCAK_IN_BASE + (slot0 << STATE_LOG));
    Ok(KeccakClaims { out_point: w_point_at(ob, log, &top, b), out_value, in_point: w_point_at(ib, log, &z, b), in_value: claim, more: Vec::new() })
}

/// Verify the Keccak GKR for 2^b calls: each instance in turn, then the zero claims (V16).
pub fn verify<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], b: usize) -> Result<KeccakClaims> {
    let (slot0, log) = KECCAK_GKR[0];
    let mut first = verify_instance(tr, commitment, b, slot0, log)?;
    for &(slot0, log) in &KECCAK_GKR[1..] {
        let c = verify_instance(tr, commitment, b, slot0, log)?;
        first.more.extend([(c.out_point, c.out_value), (c.in_point, c.in_value)]);
    }
    if !KECCAK_ZERO.is_empty() {
        tr.label(ZERO_LABEL);
        tr.check_grind(grind_bits(zero_loss(b)))?;
        first.more.extend(zero_claims(&tr.challenges(zero_vars(b)), b));
    }
    Ok(first)
}

fn verify_instance<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], b: usize, slot0: usize, log: usize) -> Result<KeccakClaims> {
    let l1 = STATE_LOG + log + b;
    bind(tr, commitment, b, slot0, log);
    tr.check_grind(grind_bits(l1 as u64))?;
    let mut z = tr.challenges(l1);
    let out_value = tr.recv(1)?[0];
    let top = z.clone();
    let mut claim = out_value;
    let (g3, g2) = (grind_bits(3), grind_bits(2));
    for r in (0..24).rev() {
        let mut run = claim + rc_eval(r, &z[..STATE_LOG]);
        let mut pt = Vec::with_capacity(l1);
        for _ in 0..l1 {
            let m = tr.recv(3)?;
            tr.check_grind(g3)?;
            let rv = tr.challenge();
            run = compressed_eval(m[0], &m[1..], run, rv);
            pt.push(rv);
        }
        let v = tr.recv(3)?;
        let eqv = z.iter().zip(&pt).fold(one(), |acc, (&a, &c)| acc * eq1(a, c));
        if eqv * (v[0] + v[2] + v[1] * v[2]) != run {
            return Err(Error::Reject("keccak GKR: layer final evaluation"));
        }
        tr.check_grind(g2)?;
        let alpha = tr.challenge();
        let (r_g, r_c) = pt.split_at(STATE_LOG);
        let w = wiring(r_g, alpha);
        let mut run2 = v[0] + alpha * v[1] + alpha * alpha * v[2];
        let mut ry = Vec::with_capacity(STATE_LOG);
        for _ in 0..STATE_LOG {
            let m = tr.recv(2)?;
            tr.check_grind(g2)?;
            let rv = tr.challenge();
            run2 = compressed_eval(m[0], &m[1..], run2, rv);
            ry.push(rv);
        }
        let val = tr.recv(1)?[0];
        let e = eq_table_par(&ry);
        let w_at = w.iter().zip(&e).fold(zero(), |acc, (&a, &c)| acc + a * c);
        if w_at * val != run2 {
            return Err(Error::Reject("keccak GKR: wiring final evaluation"));
        }
        claim = val;
        z = ry.into_iter().chain(r_c.iter().copied()).collect();
    }
    let (ob, ib) = (KECCAK_OUT_BASE + (slot0 << STATE_LOG), KECCAK_IN_BASE + (slot0 << STATE_LOG));
    Ok(KeccakClaims { out_point: w_point_at(ob, log, &top, b), out_value, in_point: w_point_at(ib, log, &z, b), in_value: claim, more: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::f2::set;
    use crate::protocol::{jt, mle, TestRng};

    /// Calls whose state slots hold random inputs and their Keccak-f outputs (nothing else).
    fn calls(n: usize, seed: u64) -> Vec<Vec<u64>> {
        let mut rng = TestRng(seed);
        (0..n)
            .map(|_| {
                let mut w = vec![0u64; (1 << CALL_LOG) / 64];
                for k in 0..KECCAK_COVER {
                    let mut a: [u64; 25] = std::array::from_fn(|_| if k < super::super::circuit::USED_PERMS { rng.next_u64() } else { 0 });
                    let (ib, ob) = ((KECCAK_IN_BASE + (k << STATE_LOG)) / 64, (KECCAK_OUT_BASE + (k << STATE_LOG)) / 64);
                    w[ib..ib + 25].copy_from_slice(&a);
                    super::super::keccak::f1600(&mut a);
                    w[ob..ob + 25].copy_from_slice(&a);
                }
                w
            })
            .collect()
    }

    fn w_eval(calls: &[Vec<u64>], p: &[K]) -> K {
        let e = eq_table_par(p);
        let mut acc = zero();
        for (c, w) in calls.iter().enumerate() {
            for (wi, &x) in w.iter().enumerate() {
                let mut x = x;
                while x != 0 {
                    let j = x.trailing_zeros() as usize;
                    acc += e[(c << CALL_LOG) + wi * 64 + j];
                    x &= x - 1;
                }
            }
        }
        acc
    }

    #[test]
    fn wiring_matches_the_round_function() {
        // L0 applied to a state's bits equals b_lanes' B.
        let mut rng = TestRng(0x1a7e);
        let a: [u64; 25] = std::array::from_fn(|_| rng.next_u64());
        let [b0, b1, b2] = b_lanes(&a);
        let get = |g: usize| (a[g / 64] >> (g % 64)) & 1 == 1;
        for g in 0..1600 {
            for (d, t) in [(0usize, &b0), (1, &b1), (2, &b2)] {
                let want = (t[g / 64] >> (g % 64)) & 1 == 1;
                let got = l0(shift(g, d)).iter().fold(false, |acc, &y| acc ^ get(y));
                assert_eq!(got, want, "g = {g}, d = {d}");
            }
        }
        // And V_{r+1} = B + B2 + B1·B2 + RC.
        let mut nxt = a;
        super::super::keccak::round(&mut nxt, RC[0]);
        for l in 0..25 {
            assert_eq!(nxt[l], b0[l] ^ (!b1[l] & b2[l]) ^ if l == 0 { RC[0] } else { 0 });
        }
        let _ = mle;
    }

    #[test]
    fn gkr_proves_and_binds() {
        let cs = calls(2, 0x6b7);
        let com = b"keccak gkr test".to_vec();
        let mut tr = jt::prover(&com);
        let out = prove(&mut tr, &com, &cs).expect("honest");
        let narg = tr.narg().to_vec();
        eprintln!("keccak GKR proof bytes (2 calls): {}", narg.len());
        let mut v = jt::verifier(&com, &narg);
        let got = verify(&mut v, &com, 1).expect("verifies");
        v.finish().expect("consumed");
        assert_eq!(got, out);
        assert_eq!(w_eval(&cs, &out.out_point), out.out_value, "output claim is W's");
        assert_eq!(w_eval(&cs, &out.in_point), out.in_value, "input claim is W's");
        assert_eq!(out.more.len(), 2 * (KECCAK_GKR.len() - 1) + 2 * KECCAK_ZERO.len());
        for (i, (p, v)) in out.more.iter().enumerate() {
            assert_eq!(w_eval(&cs, p), *v, "claim {i} of the other instances and the zero blocks is W's");
        }
        // A nonzero bit in an unused block (V16): the honest prover refuses, and the zero claim is false.
        if let Some(&(slot0, _)) = KECCAK_ZERO.first() {
            let mut bad = cs.clone();
            set(&mut bad[0], KECCAK_IN_BASE + ((slot0 + 1) << STATE_LOG) + 5, true);
            assert!(prove(&mut jt::prover(&com), &com, &bad).is_err());
            let (p, v) = &out.more[2 * (KECCAK_GKR.len() - 1) + 1];
            assert_ne!(w_eval(&bad, p), *v, "the zero claim on the input block sees the bit");
        }
        // A wrong output bit is refused by the honest prover.
        let mut bad = cs.clone();
        let at = KECCAK_OUT_BASE + (5 << STATE_LOG) + 77;
        let f = !super::super::f2::get(&bad[1], at);
        set(&mut bad[1], at, f);
        assert!(prove(&mut jt::prover(&com), &com, &bad).is_err());
    }

    /// The fast zerocheck prover sends exactly the reference prover's messages through all 24 layers.
    #[test]
    fn fast_prover_matches_the_reference_byte_for_byte() {
        let cs = calls(2, 0x6b8);
        let com = b"keccak gkr test".to_vec();
        let mut fast = jt::prover(&com);
        let a = prove_with(&mut fast, &com, &cs, Prover::Fast).expect("honest");
        let mut slow = jt::prover(&com);
        let b = prove_with(&mut slow, &com, &cs, Prover::Reference).expect("honest");
        assert_eq!(a, b);
        assert_eq!(fast.narg(), slow.narg());
    }
}
