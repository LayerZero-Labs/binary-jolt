// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linked mode (specs/nullstar/mldsa.md V12): the signatures come from trusted advice T and the verdicts go to
//! untrusted advice U, so the verifier never reads the signatures and the guest pays one load per verdict.
//!
//! **Records.** T holds 2^b records of [`RECORD_BYTES`] = 4096 bytes from offset 0. Record j is the statement region
//! of call j without its verdict: pk ‖ σ ‖ μ at the `STMT_*` offsets of [`super::f2`], and zero from `STMT_OUT` to
//! the end of the record. T's bit 64w + o is bit o of the little-endian word w, so bit y of record j is T's bit
//! 2^15·j + y: W's statement bit y of call j. A record slot left zero is an all-zero call, verdict 0.
//!
//! **Verdicts.** U's word j (8 bytes, little-endian) is out_j ∈ {0, 1}.
//!
//! **W** is G's component W (`zkvm::columns::Component::W`, 2^(21+b) bits), committed with the trace before the main
//! transcript forks the lane, so the lane's seed σ_V already binds W's commitment; the lane binds the label
//! [`W_IN_MAIN`] where the standalone batch binds W's commitment bytes.
//!
//! **What the verifier states.** b is in the statement (`JoltStatement::mldsa`), so the prover can neither drop the
//! lane nor shrink the batch, and the circuit is the canonical one ([`super::circuit::canonical`]), never the
//! caller's.
//!
//! **The lane's transcript** (a lane instance of the main proof, V12.5): [`super::batch::prove_lanes`] (the F2 lane,
//! the Keccak GKR, the prime lane) → grinding → ρ = (ρ_y, ρ_c), ρ_ν → the prover sends t = T̃(ρ_y, ρ_c) and
//! o = W̃_stmt(y_out, ρ_c) → the lane's digest δ_V, its last draw. The verifier checks nothing new: W̃_stmt(ρ) is
//! *defined* as t + eq(ρ_y, y_out)·o, so a W whose statement region differs from T + [y = y_out]·out makes that claim
//! on W false. Every claim [`Claims`] returns is the main proof's to discharge: the six on W and eq(ρ_ν, 0)·o on
//! U through G's Mosaic, t through T's slot Mosaic.

use super::batch::{prove_lanes, statement_eval, statement_point, verify_lanes, Call};
pub use crate::mldsa::lane::{Claim, Claims, LaneProof, Report};
use super::f2::{Circuit, CALL_LOG, STMT_LOG, STMT_MSG, STMT_MU, STMT_OUT, STMT_PK, STMT_SIG, STMT_TR};
use super::params::*;
use crate::field::eq::eq_eval;
use crate::pcs::ProverChannel;
use crate::protocol::{grind_bits, one, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use rayon::prelude::*;

/// Bytes per record: the statement region, 2^15 bits.
pub const RECORD_BYTES: usize = 1 << (STMT_LOG - 3);
/// log₂ of the bits of one U word (ν's coordinates).
pub const WORD_LOG: usize = 6;

/// What W's commitment is bound by in the lane's sub-protocols: W is committed in the main layout, absorbed before the
/// fork that seeds the lane.
pub const W_IN_MAIN: &[u8] = b"magnetar/mldsa/w: a component of the main trace slot, bound by the lane's seed";

/// The record of a call (its verdict is not in it).
pub fn record(c: &Call) -> Vec<u8> {
    let mut v = vec![0u8; RECORD_BYTES];
    v[STMT_PK..STMT_PK + PK_BYTES].copy_from_slice(&c.pk);
    v[STMT_SIG..STMT_SIG + SIG_BYTES].copy_from_slice(&c.sig);
    v[STMT_MU..STMT_MU + 64].copy_from_slice(&c.mu);
    v[STMT_TR..STMT_TR + 64].copy_from_slice(&c.tr);
    v[STMT_MSG..STMT_MSG + MSG_BYTES].copy_from_slice(&c.msg);
    v
}

/// The trusted advice of `calls`: their records, in order.
pub fn trusted_advice(calls: &[Call]) -> Vec<u8> {
    calls.iter().flat_map(record).collect()
}

/// The 2^b calls of trusted advice `t` with their verdicts (FIPS 204's, computed natively): record j from
/// t[4096j..], zero past t's end. Fails if a record's bytes from `STMT_OUT` on are not zero: the circuit forces them
/// to zero, so no W can match such a record. A record whose tr is not SHAKE256(pk, 64) has verdict 0 (V15).
pub fn calls_from_advice(t: &[u8], b: usize) -> Result<Vec<Call>> {
    (0..1usize << b)
        .into_par_iter()
        .map(|j| {
            let mut r = vec![0u8; RECORD_BYTES];
            let lo = (j * RECORD_BYTES).min(t.len());
            let hi = ((j + 1) * RECORD_BYTES).min(t.len());
            r[..hi - lo].copy_from_slice(&t[lo..hi]);
            if r[STMT_OUT..].iter().any(|&x| x != 0) {
                return Err(Error::Witness("mldsa link: a record's reserved bytes are not zero"));
            }
            let pk: [u8; PK_BYTES] = r[STMT_PK..STMT_PK + PK_BYTES].try_into().unwrap();
            let sig: [u8; SIG_BYTES] = r[STMT_SIG..STMT_SIG + SIG_BYTES].try_into().unwrap();
            let mu: [u8; 64] = r[STMT_MU..STMT_MU + 64].try_into().unwrap();
            let tr: [u8; 64] = r[STMT_TR..STMT_TR + 64].try_into().unwrap();
            let msg: [u8; MSG_BYTES] = r[STMT_MSG..STMT_MSG + MSG_BYTES].try_into().unwrap();
            let out = super::reference::verify_record(&pk, &mu, &tr, &msg, &sig).ok_or(Error::Witness("mldsa link: the fixed streams do not suffice"))?.out;
            Ok(Call { pk, mu, tr, msg, sig, out })
        })
        .collect()
}

/// The untrusted advice the guest reads: word j = out_j.
pub fn verdict_words(calls: &[Call]) -> Vec<u8> {
    calls.iter().flat_map(|c| (c.out as u64).to_le_bytes()).collect()
}

/// y_out's 15 coordinates: bit 0 of byte `STMT_OUT`.
fn y_out() -> Vec<K> {
    let y = 8 * STMT_OUT;
    (0..STMT_LOG).map(|i| if (y >> i) & 1 == 1 { one() } else { zero() }).collect()
}

fn g_link(b: usize) -> u32 {
    grind_bits((STMT_LOG + WORD_LOG + 2 * b) as u64)
}

/// The claims of both identities from (ρ, ρ_ν, t, o), and W's two statement claims.
fn finish(b: usize, rho: &[K], t: K, o: K) -> (Claim, Claim, [Claim; 2]) {
    let (rho_y, rest) = rho.split_at(STMT_LOG);
    let (rho_c, rho_nu) = rest.split_at(b);
    let yo = y_out();
    let vw = t + eq_eval(rho_y, &yo) * o;
    let zero_nu = vec![zero(); WORD_LOG];
    let mut tp = rho_y.to_vec();
    tp.extend_from_slice(rho_c);
    let mut up = rho_nu.to_vec();
    up.extend_from_slice(rho_c);
    let trusted = Claim { point: tp, value: t };
    let untrusted = Claim { point: up, value: eq_eval(rho_nu, &zero_nu) * o };
    let w = [Claim { point: statement_point(rho_y, rho_c), value: vw }, Claim { point: statement_point(&yo, rho_c), value: o }];
    (trusted, untrusted, w)
}

fn w_claims(points: Vec<Vec<K>>, values: Vec<K>) -> Vec<Claim> {
    points.into_iter().zip(values).map(|(point, value)| Claim { point, value }).collect()
}

/// The lane on `tr`, up to its digest: W's sub-protocols and the two identities, for the 2^b `calls` (padded,
/// verdicts set) and their witness.
pub fn prove(
    tr: &mut ProverChannel,
    b: usize,
    circ: &Circuit,
    calls: &[Call],
    bits: &[Vec<u64>],
    words: &[super::prime::Words],
    rep: &mut Report,
) -> Result<Claims> {
    if calls.len() != 1 << b {
        return Err(Error::Witness("mldsa link: the batch is not 2^b calls"));
    }
    let (points, values) = prove_lanes(tr, W_IN_MAIN, circ, bits, words, rep)?;
    tr.grind(g_link(b));
    let rho = tr.challenges(STMT_LOG + b + WORD_LOG);
    let (rho_y, rest) = rho.split_at(STMT_LOG);
    let rho_c = &rest[..b];
    let unsigned: Vec<Call> = calls.iter().map(|c| Call { out: false, ..c.clone() }).collect();
    let t = statement_eval(&unsigned, rho_y, rho_c);
    let ec = crate::field::eq::eq_table_par(rho_c);
    let o = calls.iter().zip(&ec).filter(|(c, _)| c.out).fold(zero(), |acc, (_, &e)| acc + e);
    tr.send(&[t, o]);
    let (trusted, untrusted, stmt) = finish(b, &rho, t, o);
    let mut w = w_claims(points, values);
    w.extend(stmt);
    Ok(Claims { w, trusted, untrusted })
}

/// The verifier's side of [`prove`] on any transcript, against the canonical circuit: the claims for the main proof.
pub fn verify<V: VerifierTr + Labeled>(tr: &mut V, b: usize) -> Result<Claims> {
    let (points, values) = verify_lanes(tr, W_IN_MAIN, b, super::circuit::canonical())?;
    tr.check_grind(g_link(b))?;
    let rho = tr.challenges(STMT_LOG + b + WORD_LOG);
    let to = tr.recv(2)?;
    let (trusted, untrusted, stmt) = finish(b, &rho, to[0], to[1]);
    let mut w = w_claims(points, values);
    w.extend(stmt);
    Ok(Claims { w, trusted, untrusted })
}

/// W's logical size n_W for 2^b calls.
pub fn n_w(b: usize) -> usize {
    CALL_LOG + b
}

/// The honest witness of 2^b linked calls: [`super::batch::witness`] on calls that are already padded.
pub fn witness(calls: &[Call]) -> (Vec<Vec<u64>>, Vec<super::prime::Words>) {
    debug_assert!(calls.len().is_power_of_two());
    super::batch::witness(calls)
}

/// The multilinear extension of a byte string as bits (bit 64w + o is bit o of LE word w), at `point` (low first,
/// zero above `point` beyond the string): what the main proof's opening of T or U certifies, computed directly.
pub fn bytes_mle(bytes: &[u8], point: &[K]) -> K {
    let n = point.len();
    assert!(bytes.len() * 8 <= 1 << n, "the point covers the string");
    let e = crate::field::eq::eq_table_par(point);
    bytes
        .par_iter()
        .enumerate()
        .map(|(i, &byte)| {
            let mut acc = zero();
            for j in 0..8 {
                if (byte >> j) & 1 == 1 {
                    acc += e[8 * i + j];
                }
            }
            acc
        })
        .reduce(zero, |a, c| a + c)
}

/// The K elements of the lane's digest δ_V (as the other lanes').
pub const DIGEST_ELEMENTS: usize = crate::protocol::jt::M_LANE_ELEMENTS;

/// The prover's part: the 2^b calls of T (verdicts set) and their witness.
pub struct LaneWitness {
    pub calls: Vec<Call>,
    pub bits: Vec<Vec<u64>>,
    pub words: Vec<super::prime::Words>,
}

impl LaneWitness {
    /// The witness of trusted advice `t`'s first 2^b records.
    pub fn from_advice(t: &[u8], b: usize) -> Result<Self> {
        let calls = calls_from_advice(t, b)?;
        let (bits, words) = witness(&calls);
        Ok(LaneWitness { calls, bits, words })
    }
}

/// The lane from σ_V on its own transcript: [`prove`], then the digest label and δ_V, its last draw.
pub fn prove_lane(b: usize, wit: &LaneWitness, seed: &[u8; 64]) -> Result<LaneProof> {
    use crate::protocol::jt;
    let mut tr = jt::mldsa_lane_prover(seed);
    let mut report = Report::default();
    let claims = prove(&mut tr, b, super::circuit::canonical(), &wit.calls, &wit.bits, &wit.words, &mut report)?;
    tr.label(jt::MLDSA_LANE_DIGEST);
    let digest = tr.challenges(DIGEST_ELEMENTS);
    let narg = tr.narg().to_vec();
    report.proof_bytes = narg.len();
    Ok(LaneProof { narg, claims, digest, report })
}

/// The verifier's side of [`prove_lane`] over the lane's NARG string, which must end at the digest: the claims and
/// δ_V.
pub fn verify_lane(b: usize, seed: &[u8; 64], narg: &[u8]) -> Result<(Claims, Vec<K>)> {
    use crate::protocol::jt;
    let mut tr = jt::mldsa_lane_verifier(seed, narg);
    let claims = verify(&mut tr, b)?;
    tr.label(jt::MLDSA_LANE_DIGEST);
    let digest = tr.challenges(DIGEST_ELEMENTS);
    tr.finish()?;
    Ok((claims, digest))
}

/// [`verify_lane`] with every draw recorded (`zkvm::prover::sites::Recorder`): the census of the lane instance
/// (specs/nullstar/mldsa.md V12.5; `docs/security/artifacts/ledger_mldsa.py --linked --census`).
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) fn record_lane(b: usize, seed: &[u8; 64], narg: &[u8]) -> Result<(Claims, Vec<crate::zkvm::prover::sites::Draw>)> {
    use crate::protocol::jt;
    use crate::zkvm::prover::sites::Recorder;
    let mut tr = Recorder::new(jt::mldsa_lane_verifier(seed, narg));
    let claims = verify(&mut tr, b)?;
    tr.label(jt::MLDSA_LANE_DIGEST);
    let _ = tr.challenges(DIGEST_ELEMENTS);
    let (inner, draws) = tr.into_parts();
    inner.finish()?;
    Ok((claims, draws))
}

#[cfg(all(test, feature = "pcs-whir"))]
#[path = "link/tests.rs"]
mod tests;
