//! The parameter sets of the binary-WHIR backend: two profiles, their derivation by Plonky3 at 129 bits, the pinned
//! query phases (certified at 128 bits per site by [`super::sites`]), the certified carrier counts and the identity.
//!
//! - **Rate 1/4 ([`Quarter`], the default hash backend).** First fold 6 variables dropping 4 domain bits, then folds of 4 dropping 1;
//!   query phases t = 122, 59, 33, 23, 18, 15, 12 with g = 16, 16, 16, 16, 14, 11, 16 PoW bits (the review
//!   m1/m3 of `docs/notes/binary-whir-adaptation.md`; the WHIR review's §5 and W-P1 for the seventh phase at
//!   2^32 carriers).
//! - **Rate 1/16 ([`Sixteenth`], the optional smallest-proof profile, for multi-GPU nodes).** The same folds on a 16x codeword; t = 59, 39, 26, 20, 16, 13,
//!   11 with g = 16, 15, 14, 11, 11, 13, 15: the same derivation (Plonky3's per-term query count at 129 bits with a
//!   16-bit PoW budget, then the least PoW reaching 129), as WHIR review §5 derives it independently (W-P3).
//! - **Per role ([`PerRole`], opt-in).** The precommitted slots (the program, trusted advice) at
//!   rate 1/16, every per-proof slot (the trace) at rate 1/4, each slot still opened alone on its own certified row
//!   (nothing is batched). A layout with no precommitted slot is exactly [`Quarter`]'s, protocol
//!   digest included; a layout with one binds [`protocol_r`].
//!
//! Certified rows: 2^15 ..= 2^32 carriers: both sizes J1's `admits_n` asks for (N = 2^(n+1) and 2^(n+2)) at n = 22..30
//! (W-P1), and the small program and advice slots of J3's layouts down to 2^15. Every key the prover or the verifier builds re-derives the schedule with Plonky3 and refuses it
//! unless the profile is one of the two, the size is certified, the query phases are exactly the pinned ones (review
//! m3) and the shape is the one the site table prices (one OOD point per round, no folding PoW, no opening-time
//! commitment OOD; W-I3, W-I4); the pin and the schedule are bound into the geometry identity.

use super::field::Poly256;
use crate::pcs::{Layout, Lifetime, PcsError, PcsIdentity, PcsResult, Role, SlotId, SlotSpec};
use crate::zkvm::statement::digest_framed;
use p3_binary_field::Poly64;
use p3_binary_pcs::whir::{BinaryWhirDomain, BooleanWhirDeferredProof};
pub(crate) use p3_binary_pcs::whir::BinaryWhirProfile;
use p3_challenger::{FieldChallenger, GrindingChallenger};
use p3_keccak::Keccak256Hash;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, CryptographicHasher, MerkleCap, SerializingHasher};
use p3_whir::WhirConfig;

#[doc(hidden)]
pub type F = Poly64;
#[doc(hidden)]
pub type EF = Poly256;
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Hash(SerializingHasher<Keccak256Hash>);

impl Hash {
    pub fn new(inner: Keccak256Hash) -> Self {
        Self(SerializingHasher::new(inner))
    }
}

impl CryptographicHasher<F, [u8; 32]> for Hash {
    const LANES: usize = <SerializingHasher<Keccak256Hash> as CryptographicHasher<F, [u8; 32]>>::LANES;

    fn hash_iter<I: IntoIterator<Item = F>>(&self, input: I) -> [u8; 32] {
        self.0.hash_iter(input)
    }

    fn hash_many(&self, input: &[F], out: &mut [[u8; 32]]) {
        // Only equal *encoded* leaves share a digest. A constant polynomial can give
        // a whole batch of the same zero or one-hot row. Dense batches exit on the first mismatch.
        if out.len() > 1 && !input.is_empty() && input.len() % out.len() == 0 {
            let width = input.len() / out.len();
            let (row, rest) = input.split_at(width);
            if rest.chunks_exact(width).all(|r| r == row) {
                out.fill(self.0.hash_slice(row));
                return;
            }
        }
        self.0.hash_many(input, out);
    }
}
#[doc(hidden)]
pub type Compress = CompressionFunctionFromHasher<Keccak256Hash, 2, 32>;
#[doc(hidden)]
pub type Mmcs = MerkleTreeMmcs<F, u8, Hash, Compress, 2, 32>;
#[doc(hidden)]
pub type Domain = BinaryWhirDomain<F>;
#[doc(hidden)]
pub type Root = MerkleCap<F, [u8; 32]>;
#[doc(hidden)]
pub type Proof = BooleanWhirDeferredProof<F, EF, Mmcs>;

/// The Plonky3 commit the vendored crates come from (`third-party/plonky3-0d803737`, with `local.diff`).
pub const PLONKY3_REV: &str = "0d803737b681774186cd283b1fd2d8e493655c82";

/// Bits of one committed word: the ring switch absorbs 6 bit coordinates.
pub const LOG_WORD: usize = 6;

/// The derivation target: Plonky3's per-term security level (review m1: derive at 129, certify at 128).
pub const DERIVATION_BITS: usize = 129;

/// The carrier counts with a certified row: 2^15 ..= 2^32. The trace's N = 2^(n+1) and 2^(n+2) for n = 22..30 (the WHIR review
/// W-P1), and from 2^15 the small program and advice slots of J3's layouts.
pub const CERTIFIED_LOGS: std::ops::RangeInclusive<usize> = 15..=32;

/// A WHIR schedule: log inverse rate R, first fold k0 dropping `first_reduction` domain bits, later folds `fold`
/// dropping one, the query PoW budget, and the pinned query phases (rounds 1.., then the final one) as (t, g).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Profile {
    pub tag: &'static str,
    pub log_inv_rate: usize,
    pub first_fold: usize,
    pub first_reduction: usize,
    pub fold: usize,
    pub query_pow: usize,
    pub pinned: &'static [(usize, usize)],
}

impl Profile {
    pub const QUARTER: Profile = Profile {
        tag: "r2-k6-d4-f4-pow16-b129",
        log_inv_rate: 2,
        first_fold: 6,
        first_reduction: 4,
        fold: 4,
        query_pow: 16,
        pinned: &[(122, 16), (59, 16), (33, 16), (23, 16), (18, 14), (15, 11), (12, 16)],
    };
    pub const SIXTEENTH: Profile = Profile {
        tag: "r4-k6-d4-f4-pow16-b129",
        log_inv_rate: 4,
        first_fold: 6,
        first_reduction: 4,
        fold: 4,
        query_pow: 16,
        pinned: &[(59, 16), (39, 15), (26, 14), (20, 11), (16, 11), (13, 13), (11, 15)],
    };

    /// The certified parameter sets; anything else is refused (W-I3).
    pub const CERTIFIED: [Profile; 2] = [Profile::QUARTER, Profile::SIXTEENTH];

    fn binary_profile(self) -> BinaryWhirProfile {
        BinaryWhirProfile::proven_list_decoding(DERIVATION_BITS, self.log_inv_rate, self.fold)
            .with_first_round(self.first_fold, self.first_reduction)
            .with_query_grinding(self.query_pow)
    }
}

/// A parameter set at the type level: the backend is `BinaryWhir<P>`. A set gives every slot one profile unless it
/// overrides [`WhirProfile::profile_for`]; such a set reads the slots' roles, so it validates the layout first
/// ([`WhirProfile::validate`]) and names its rule in its protocol digest ([`WhirProfile::protocol`]).
pub trait WhirProfile: Send + Sync + 'static {
    /// The set's base profile: every slot's, unless [`WhirProfile::profile_for`] says otherwise.
    const PROFILE: Profile;

    /// Checks a layout before any slot's profile is chosen. A uniform set has nothing to check.
    fn validate(_layout: &Layout) -> PcsResult<()> {
        Ok(())
    }

    /// The profile of a slot of a validated layout.
    fn profile_for(_spec: &SlotSpec) -> Profile {
        Self::PROFILE
    }

    /// The protocol digest of a validated layout.
    fn protocol(_layout: &Layout) -> [u8; 32] {
        protocol_identity()
    }
}

/// Rate 1/4 for every slot.
#[derive(Clone, Copy, Debug)]
pub struct Quarter;
impl WhirProfile for Quarter {
    const PROFILE: Profile = Profile::QUARTER;
}

/// Per-role rates, an opt-in set (`pcs::hash::PerRoleHash`): the precommitted slots,
/// the program (Preprocessed) and trusted advice (Trusted), at [`Profile::SIXTEENTH`], every per-proof slot at
/// [`Profile::QUARTER`]. Nothing is batched: each slot is opened alone, in layout order, on its own certified row, so
/// the per-slot argument applies to each opening and the errors add (one independent opening per slot).
///
/// The rate follows the role, so the layout is checked against J10.1 first ([`validate_slots`]). A layout with no
/// precommitted slot (the trace alone) is [`Quarter`]'s, rows and protocol digest included, so its proofs and its
/// statement digest are unchanged; a layout with a precommitted slot binds [`protocol_r`].
#[derive(Clone, Copy, Debug)]
pub struct PerRole;
impl WhirProfile for PerRole {
    const PROFILE: Profile = Profile::QUARTER;

    fn validate(layout: &Layout) -> PcsResult<()> {
        validate_slots(layout)
    }

    fn profile_for(spec: &SlotSpec) -> Profile {
        if spec.lifetime == Lifetime::Proof {
            Profile::QUARTER
        } else {
            Profile::SIXTEENTH
        }
    }

    fn protocol(layout: &Layout) -> [u8; 32] {
        if layout.slots().iter().any(|s| s.lifetime != Lifetime::Proof) {
            protocol_r()
        } else {
            protocol_identity()
        }
    }
}

/// [`PerRole`]'s rule, bound into [`protocol_r`].
pub const PER_ROLE_RULE: &[u8] = b"per-role profiles after J10.1 validation: Program (Preprocessed) and TrustedAdvice (Trusted) slots at r4-k6-d4-f4-pow16-b129 (rate 1/16), every per-proof slot at r2-k6-d4-f4-pow16-b129 (rate 1/4); each slot opened alone in layout order; a layout with no precommitted slot runs under the base protocol digest";

/// The protocol digest of a [`PerRole`] layout with a precommitted slot: the base protocol and the per-role rule.
pub fn protocol_r() -> [u8; 32] {
    digest_framed(b"magnetar/pcs/binary-whir/protocol-r", &[&protocol_identity(), PER_ROLE_RULE])
}

/// J10.1's slots, checked before a per-role set reads any role: every slot is one of the three, (program: id 2,
/// Program, Preprocessed), (trusted advice: id 1, TrustedAdvice, Trusted), (trace: id 0, Trace, Proof), in J10.1's
/// order (program, trusted advice, trace), and a layout of more than one slot has the trace. A one-slot layout of the
/// program or of trusted advice is admitted: it is the layout a precommitment is made under.
pub fn validate_slots(layout: &Layout) -> PcsResult<()> {
    const J10_1: [(SlotId, Role, Lifetime); 3] = [
        (SlotId(2), Role::Program, Lifetime::Preprocessed),
        (SlotId(1), Role::TrustedAdvice, Lifetime::Trusted),
        (SlotId(0), Role::Trace, Lifetime::Proof),
    ];
    let slots = layout.slots();
    if slots.is_empty() {
        return Err(PcsError::NotAdmitted("an empty layout".into()));
    }
    let mut last = None;
    for spec in slots {
        let rank = J10_1
            .iter()
            .position(|&(id, role, lifetime)| (id, role, lifetime) == (spec.id, spec.role, spec.lifetime))
            .ok_or_else(|| {
                PcsError::NotAdmitted(format!(
                    "slot {} ({:?}, {:?}) is not one of J10.1's slots",
                    spec.id.0, spec.role, spec.lifetime
                ))
            })?;
        if last.is_some_and(|l| rank <= l) {
            return Err(PcsError::NotAdmitted(format!("slot {} is out of J10.1's order", spec.id.0)));
        }
        last = Some(rank);
    }
    if slots.len() > 1 && !slots.iter().any(|s| s.role == Role::Trace) {
        return Err(PcsError::NotAdmitted("a layout of several slots without the trace".into()));
    }
    Ok(())
}

/// Rate 1/16, the optional smallest-proof set (multi-GPU nodes).
#[derive(Clone, Copy, Debug)]
pub struct Sixteenth;
impl WhirProfile for Sixteenth {
    const PROFILE: Profile = Profile::SIXTEENTH;
}

/// Plonky3's configuration for 2^log carriers (2^(log+1) words) under `profile`, without its opening-time commitment
/// OOD (the backend draws one at commitment time, O6), and checked against the pin.
#[doc(hidden)]
pub fn derive<C>(log: usize, profile: Profile) -> PcsResult<WhirConfig<EF, F, C>>
where
    C: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    derive_from(log, profile, profile.binary_profile())
}

/// [`derive`] with the derivation given apart from the certified profile it is checked against: the tests reach the
/// pin comparison through it with a derivation that drifts (another profile is refused before the comparison).
pub(crate) fn derive_from<C>(log: usize, profile: Profile, derivation: BinaryWhirProfile) -> PcsResult<WhirConfig<EF, F, C>>
where
    C: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    if !Profile::CERTIFIED.contains(&profile) {
        return Err(PcsError::NotAdmitted(format!("binary WHIR profile {} is not certified", profile.tag)));
    }
    if !CERTIFIED_LOGS.contains(&log) {
        return Err(PcsError::NotAdmitted(format!("binary WHIR has no certified row for 2^{log} carriers")));
    }
    let config = derivation
        .config::<EF, F, C, _>(log + 1, &Domain::default())
        .map_err(|e| PcsError::Setup(format!("WHIR schedule: {e}")))?
        .without_commitment_ood();
    let derived = query_phases(&config, profile).iter().map(|&(t, g, _)| (t, g)).collect::<Vec<_>>();
    if derived.len() > profile.pinned.len() || derived[..] != profile.pinned[..derived.len()] {
        return Err(PcsError::Setup(format!("WHIR 2^{log}: derived query phases {derived:?} differ from the pin {:?}", profile.pinned)));
    }
    Ok(config)
}

/// The query phases of a configuration, rounds 1.. then the final one: (t, PoW bits, log inverse rate of the
/// codeword the phase reads).
#[doc(hidden)]
pub fn query_phases<C>(config: &WhirConfig<EF, F, C>, profile: Profile) -> Vec<(usize, usize, usize)>
where
    C: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    let mut rate = profile.log_inv_rate;
    let mut out = Vec::new();
    for r in config.round_parameters() {
        out.push((r.num_queries, r.pow_bits, rate));
        rate = r.log_inv_rate;
    }
    out.push((config.terminal().num_queries, config.terminal().pow_bits, rate));
    out
}

/// One parameter set's geometry at 2^log carriers: what the identity binds and the transport and site table read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub log: usize,
    pub profile: Profile,
    /// μ₀ = log + 1: the packed polynomial's variables (2^(log+1) words).
    pub words_log: usize,
    /// Variables folded per round, the first one first.
    pub folds: Vec<usize>,
    /// Per round 1..: (OOD samples, query count t, PoW bits g, log inverse rate of the round's new codeword).
    pub rounds: Vec<RoundShape>,
    /// The final phase: queries and PoW bits on the last codeword.
    pub final_queries: usize,
    pub final_pow: usize,
    /// Variables of the polynomial sent in the clear (the final sumcheck's rounds).
    pub final_vars: usize,
    /// The configuration's folding PoW (zero for both profiles; checked).
    pub folding_pow: usize,
    /// The schedule as one line (logs, identity).
    pub schedule: String,
}

/// One WHIR round after the first fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundShape {
    pub ood_samples: usize,
    pub queries: usize,
    pub pow_bits: usize,
    pub log_inv_rate: usize,
}

impl Geometry {
    pub fn new(log: usize, profile: Profile) -> PcsResult<Self> {
        let config = derive::<super::transport::NullChallenger>(log, profile)?;
        let rounds: Vec<RoundShape> = config
            .round_parameters()
            .iter()
            .map(|r| RoundShape { ood_samples: r.ood_samples, queries: r.num_queries, pow_bits: r.pow_bits, log_inv_rate: r.log_inv_rate })
            .collect();
        let folding_pow = config.round_parameters().iter().map(|r| r.folding_pow_bits).chain([config.starting_folding_pow_bits(), config.final_folding_pow_bits()]).max().unwrap_or(0);
        if folding_pow != 0 || config.commitment_ood_samples() != 0 {
            return Err(PcsError::Setup("binary WHIR's rows have no folding PoW and no opening-time commitment OOD".into()));
        }
        if rounds.iter().any(|r| r.ood_samples != 1) || !(3..=6).contains(&config.final_sumcheck_rounds()) {
            return Err(PcsError::Setup("binary WHIR's rows draw one OOD point per round and send 3..=6 final variables".into()));
        }
        let schedule = format!(
            "folds={:?} rounds=[{}] final_t={} final_pow={} final_vars={}",
            config.folding_schedule(),
            rounds.iter().map(|r| format!("t{}:ood{}:pow{}:rate{}", r.queries, r.ood_samples, r.pow_bits, r.log_inv_rate)).collect::<Vec<_>>().join(","),
            config.terminal().num_queries,
            config.terminal().pow_bits,
            config.final_sumcheck_rounds()
        );
        Geometry {
            log,
            profile,
            words_log: log + 1,
            folds: config.folding_schedule().to_vec(),
            rounds,
            final_queries: config.terminal().num_queries,
            final_pow: config.terminal().pow_bits,
            final_vars: config.final_sumcheck_rounds(),
            folding_pow,
            schedule,
        }
        .admitted()
    }

    /// Every key's check of the whole derived schedule, not only its query phases (the pin): the shape the site table
    /// prices (folds [k₀, k, …, k] with the profile's first fold and fold, round i's codeword at log inverse rate
    /// R₀ + k₀ − d₀ then k − 1 more per round, d₀ the first fold's domain reduction, and the variables the folds leave,
    /// 3 to 6, sent in the clear), and every Fiat–Shamir site of the row at most 2^-128 per query ([`super::sites`]).
    /// A derivation that drifts in any of these is refused here, at key construction, not only by the tests.
    pub(crate) fn admitted(self) -> PcsResult<Self> {
        let p = self.profile;
        let folds = self.folds.len() == self.rounds.len() + 1
            && self.folds.first() == Some(&p.first_fold)
            && self.folds[1..].iter().all(|&k| k == p.fold);
        let mut rate = p.log_inv_rate + p.first_fold - p.first_reduction;
        let mut rates = true;
        for round in &self.rounds {
            rates &= round.log_inv_rate == rate;
            rate += p.fold - 1;
        }
        let left = self.words_log.checked_sub(self.folds.iter().sum());
        if !(folds && rates && left == Some(self.final_vars) && (3..=6).contains(&self.final_vars)) {
            return Err(PcsError::Setup(format!("binary WHIR 2^{}: the derived schedule ({}) is not the certified shape", self.log, self.schedule)));
        }
        super::sites::sites(&self)?;
        Ok(self)
    }

    /// Bit variables: log + 7 (Mosaic's n_G).
    pub fn bits_log(&self) -> usize {
        self.log + 7
    }

    /// The log inverse rate of each codeword: the committed one, then one per round.
    pub fn rates(&self) -> Vec<usize> {
        std::iter::once(self.profile.log_inv_rate).chain(self.rounds.iter().map(|r| r.log_inv_rate)).collect()
    }

    /// The identity this geometry binds (`PcsIdentity`'s three digests).
    pub fn identity(&self) -> PcsIdentity {
        PcsIdentity {
            protocol: protocol_identity(),
            geometry: digest_framed(
                b"magnetar/pcs/binary-whir/geometry",
                &[
                    &(self.log as u64).to_le_bytes(),
                    self.profile.tag.as_bytes(),
                    format!("{:?}", self.profile.pinned).as_bytes(),
                    self.schedule.as_bytes(),
                ],
            ),
            setup: digest_framed(b"magnetar/pcs/binary-whir/setup", &[b"transparent: additive NTT on the Cantor subspace of GF(2^64); no public matrix"]),
        }
    }
}

/// The protocol digest: the vendored library, the fields, the hash, the transport and the commitment-time OOD.
pub fn protocol_identity() -> [u8; 32] {
    digest_framed(
        b"magnetar/pcs/binary-whir/protocol",
        &[
            &[crate::pcs::BackendId::BinaryWhir as u8],
            PLONKY3_REV.as_bytes(),
            include_bytes!("../../../../../../third-party/plonky3-0d803737/local.diff"),
            super::transport::TRANSPORT,
            b"fields: alphabet F = poly64 x^64+x^4+x^3+x+1 (Plonky3 Poly64, bit v = coefficient of x^v); EF = poly256 = F[y]/(y^4+y^3+y+(x^3+x)), limbs c0..c3; F -> EF as c0; GHASH K -> EF by psi, the theta table below (images of t^0..t^127); a squeeze of two K elements (c0 then c1, 16 bytes LE each) read as EF limbs c0..c3, 8 bytes LE each (a byte bijection, used for challenges only); EF on the wire as limbs c0..c3, 8 bytes LE each",
            super::field::THETA_TABLE.as_bytes(),
            b"johnson eta=sqrt(rho)/20, derived at 129 bits per term, query phases pinned, certified at 128; keccak-256 merkle, cap height 0",
            b"commitment OOD: z uniform in EF^(log+1) right after the root, answer sent; opened as a second weighted ring-switch claim",
            b"precommitment OOD: z from a transcript of its own over the slot-local domain (backend id, profile, row descriptor, carrier count, role) and the root; the answer in the commitment, which names the role",
            b"one independent opening per slot, in layout order, each followed by its proof object as a hint",
            b"sites: folds priced by BCGM26's line-MCA count at m = 20 (W-P2)",
        ],
    )
}

/// Plonky3's configuration at any size, without the certified-range and pin checks: only for the oracle tests, which
/// run the library's code at sizes below the certified rows.
#[cfg(test)]
pub(crate) fn derive_any<C>(log: usize, profile: Profile) -> WhirConfig<EF, F, C>
where
    C: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    profile.binary_profile().config::<EF, F, C, _>(log + 1, &Domain::default()).expect("a WHIR schedule").without_commitment_ood()
}
