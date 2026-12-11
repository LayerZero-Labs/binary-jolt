// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linked mode for either parameter set (specs/nullstar/mldsa.md V12, V13): what the zkVM sees of the ML-DSA lane.
//!
//! The verifier states the lane as a [`Lane`] (parameter set and b) in `JoltStatement::mldsa`; the proof's parameter
//! set carries the same value. Everything set-specific (circuit, layout, record size, labels) lives in the set's
//! instance ([`super::v44`], [`super::v87`]); this module only dispatches, and holds the types both instances share.

use crate::protocol::{Error, Result, K};

/// An ML-DSA parameter set (FIPS 204 Table 1) the lane implements, in one of its two message variants (V17): the
/// default, where the guest hashes each message at its own length, or the fixed-length variant, where the lane hashes a
/// 512-byte message into μ itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Set {
    Mldsa44,
    Mldsa87,
    /// ML-DSA-44 with 512-byte messages hashed in the lane.
    Mldsa44Msg,
    /// ML-DSA-87 with 512-byte messages hashed in the lane.
    Mldsa87Msg,
}

/// `$e` with `$v` the set's instance module.
macro_rules! of_set {
    ($set:expr, $v:ident => $e:expr) => {
        match $set {
            Set::Mldsa44 => { #[allow(unused_imports)] use super::v44 as $v; $e }
            Set::Mldsa87 => { #[allow(unused_imports)] use super::v87 as $v; $e }
            Set::Mldsa44Msg => { #[allow(unused_imports)] use super::v44m as $v; $e }
            Set::Mldsa87Msg => { #[allow(unused_imports)] use super::v87m as $v; $e }
        }
    };
}

impl Set {
    /// Every set and variant.
    pub const ALL: [Set; 4] = [Set::Mldsa44, Set::Mldsa87, Set::Mldsa44Msg, Set::Mldsa87Msg];

    /// The FIPS 204 parameter set's byte in the statement and parameter-set digests: 44 or 87.
    pub fn id(self) -> u8 {
        of_set!(self, v => v::params::SET_ID)
    }

    /// The bytes of the message the lane hashes into μ (V17): 0 in the default variant.
    pub fn message_bytes(self) -> usize {
        of_set!(self, v => v::params::MSG_BYTES)
    }

    /// The default variant of FIPS set `id`.
    pub fn from_id(id: u8) -> Option<Set> {
        Set::from_parts(id, 0)
    }

    /// The set of FIPS id `id` with `message_bytes` hashed in the lane (0: the default variant).
    pub fn from_parts(id: u8, message_bytes: usize) -> Option<Set> {
        Set::ALL.into_iter().find(|s| s.id() == id && s.message_bytes() == message_bytes)
    }

    /// log₂ of the bits per call in W.
    pub fn call_log(self) -> usize {
        of_set!(self, v => v::f2::CALL_LOG)
    }

    /// log₂ of the bits of one record (the statement region).
    pub fn record_log(self) -> usize {
        of_set!(self, v => v::f2::STMT_LOG)
    }

    /// Bytes per record of trusted advice.
    pub fn record_bytes(self) -> usize {
        1 << (self.record_log() - 3)
    }

    /// The most calls a proof takes, log₂ (BitZ's prime-stream analysis).
    pub fn b_max(self) -> usize {
        of_set!(self, v => v::prime::B_MAX)
    }

    /// W's logical size n_W for 2^b calls.
    pub fn n_w(self, b: usize) -> usize {
        self.call_log() + b
    }

    /// The statement byte offsets (pk, σ, μ, out) and the pk and σ lengths: (STMT_PK, STMT_SIG, STMT_MU, STMT_OUT,
    /// PK_BYTES, SIG_BYTES).
    pub fn record_layout(self) -> [usize; 6] {
        of_set!(self, v => [v::f2::STMT_PK, v::f2::STMT_SIG, v::f2::STMT_MU, v::f2::STMT_OUT, v::params::PK_BYTES, v::params::SIG_BYTES])
    }
}

impl std::fmt::Display for Set {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.message_bytes() {
            0 => write!(f, "ML-DSA-{}", self.id()),
            m => write!(f, "ML-DSA-{} ({m}-byte messages in the lane)", self.id()),
        }
    }
}

/// The lane as the verifier states it: the parameter set and b (2^b records).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Lane {
    pub set: Set,
    pub b: u8,
}

impl Lane {
    pub fn new(set: Set, b: u8) -> Self {
        Lane { set, b }
    }

    /// The bytes after the digest tag: the set's id, then b, then (only in the fixed-length variant, V17) the message
    /// length as u16 LE, so the default variant's identities are unchanged.
    pub fn digest_bytes(self) -> Vec<u8> {
        let mut v = vec![self.set.id(), self.b];
        if self.set.message_bytes() > 0 {
            v.extend_from_slice(&(self.set.message_bytes() as u16).to_le_bytes());
        }
        v
    }
}

/// An evaluation claim on an advice polynomial at its low coordinates: the full point is `point` then zeros up to the
/// polynomial's variable count ([`Claim::lifted`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub point: Vec<K>,
    pub value: K,
}

impl Claim {
    /// The point over `n` variables (low first), zero above `point`: the claim on the first 2^point.len() bits.
    pub fn lifted(&self, n: usize) -> Result<Vec<K>> {
        if self.point.len() > n {
            return Err(Error::Reject("mldsa link: the advice is smaller than the batch"));
        }
        let mut p = self.point.clone();
        p.resize(n, crate::protocol::zero());
        Ok(p)
    }
}

/// The claims linked mode leaves to the main proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    /// W̃(p) = v over W's n_W = CALL_LOG + b variables: the F2 lane's, the prime lane's, the Keccak GKR's output and
    /// input claims, then the statement region at ρ and at (y_out, ρ_c).
    pub w: Vec<Claim>,
    /// T̃(ρ_y, ρ_c, 0, …): STMT_LOG + b coordinates.
    pub trusted: Claim,
    /// Ũ(ρ_ν, ρ_c, 0, …) = eq(ρ_ν, 0)·o: 6 + b coordinates.
    pub untrusted: Claim,
}

/// Phase times of a proof (seconds) and its size.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub commit: f64,
    pub f2: f64,
    pub keccak: f64,
    pub prime: f64,
    pub open: f64,
    pub proof_bytes: usize,
}

/// The lane's proof: its NARG string (the frame's ML-DSA section), the claims for the main proof, the digest δ_V and
/// the phase times.
pub struct LaneProof {
    pub narg: Vec<u8>,
    pub claims: Claims,
    pub digest: Vec<K>,
    pub report: Report,
}

/// What the zkVM verifier knows of linked mode (its public input, never from the proof): the [`Lane`]. The circuit is
/// the set's canonical one, never the caller's. W is G's component W, so the lane itself needs no backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanePublic {
    pub lane: Lane,
}

/// The prover's part: the 2^b calls of T (verdicts set) and their witness, in the set's instance.
pub enum LaneWitness {
    V44(super::v44::link::LaneWitness),
    V87(super::v87::link::LaneWitness),
    V44Msg(super::v44m::link::LaneWitness),
    V87Msg(super::v87m::link::LaneWitness),
}

/// `$e` with `$w` the witness of whichever instance.
macro_rules! of_witness {
    ($wit:expr, $v:ident, $w:ident => $e:expr) => {
        match $wit {
            LaneWitness::V44($w) => { #[allow(unused_imports)] use super::v44 as $v; $e }
            LaneWitness::V87($w) => { #[allow(unused_imports)] use super::v87 as $v; $e }
            LaneWitness::V44Msg($w) => { #[allow(unused_imports)] use super::v44m as $v; $e }
            LaneWitness::V87Msg($w) => { #[allow(unused_imports)] use super::v87m as $v; $e }
        }
    };
}

impl LaneWitness {
    /// The witness of trusted advice `t`'s first 2^b records under `set`.
    pub fn from_advice(set: Set, t: &[u8], b: usize) -> Result<Self> {
        Ok(match set {
            Set::Mldsa44 => LaneWitness::V44(super::v44::link::LaneWitness::from_advice(t, b)?),
            Set::Mldsa87 => LaneWitness::V87(super::v87::link::LaneWitness::from_advice(t, b)?),
            Set::Mldsa44Msg => LaneWitness::V44Msg(super::v44m::link::LaneWitness::from_advice(t, b)?),
            Set::Mldsa87Msg => LaneWitness::V87Msg(super::v87m::link::LaneWitness::from_advice(t, b)?),
        })
    }

    pub fn set(&self) -> Set {
        match self {
            LaneWitness::V44(_) => Set::Mldsa44,
            LaneWitness::V87(_) => Set::Mldsa87,
            LaneWitness::V44Msg(_) => Set::Mldsa44Msg,
            LaneWitness::V87Msg(_) => Set::Mldsa87Msg,
        }
    }

    /// The untrusted advice the guest reads: word j = out_j.
    pub fn verdict_words(&self) -> Vec<u8> {
        of_witness!(self, v, w => v::link::verdict_words(&w.calls))
    }

    /// W's words: the calls' bit vectors, call after call (G's component W).
    pub fn w_words(&self) -> Vec<u64> {
        of_witness!(self, _v, w => w.bits.concat())
    }

    /// The verdicts, one per record.
    pub fn verdicts(&self) -> Vec<bool> {
        of_witness!(self, _v, w => w.calls.iter().map(|c| c.out).collect())
    }
}

impl LanePublic {
    pub fn new(set: Set, b: usize) -> Self {
        assert!(b <= u8::MAX as usize);
        LanePublic { lane: Lane::new(set, b as u8) }
    }

    pub fn set(&self) -> Set {
        self.lane.set
    }

    pub fn b(&self) -> usize {
        self.lane.b as usize
    }

    /// The lane from σ_V on its own transcript, up to its digest δ_V.
    pub fn prove(&self, wit: &LaneWitness, seed: &[u8; 64]) -> Result<LaneProof> {
        if wit.set() != self.lane.set {
            return Err(Error::Witness("mldsa link: the witness is of another parameter set"));
        }
        of_witness!(wit, v, w => v::link::prove_lane(self.b(), w, seed))
    }

    /// The verifier's side of [`LanePublic::prove`] over the lane's NARG string, which must end at the digest: the
    /// claims and δ_V.
    pub fn verify(&self, seed: &[u8; 64], narg: &[u8]) -> Result<(Claims, Vec<K>)> {
        of_set!(self.lane.set, v => v::link::verify_lane(self.b(), seed, narg))
    }
}
