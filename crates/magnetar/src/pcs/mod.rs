//! The PCS seam of the end-to-end proof: one trait, [`Pcs`], for every
//! polynomial commitment backend, and the generic proof in [`seam`] that runs any of them after the frontend on one
//! transcript. Experimental and non-admitted.
//!
//! - **Bit claims only.** A backend opens claims G~(r) = v on one commitment slot of 2^L carriers of 128 bits: r is
//!   7 bit coordinates, then L carrier coordinates, little-endian, and bit j of a carrier is the coefficient of X^j
//!   in its GHASH form (README 7.3). The PIOP reduces every other shape to one such claim per slot.
//! - **Slots.** A parameter set fixes a [`Layout`]: an ordered list of slots, each with a role, a lifetime and a size.
//!   The order is the absorption order: the seam absorbs the commitments made before the proof first (public
//!   messages), then the backend sends the per-proof ones (the first NARG messages), each class in layout order.
//!   The RV64IMAC protocol's layout is one slot, the trace P ([`Layout::trace`]).
//! - **One transcript.** Every backend runs on magnetar's transcript (`jt`): the commitments are
//!   absorbed before the PIOP's first challenge, the opening runs once after the PIOP, and the proof ends at exact
//!   EOF. [`channel`] gives backends other than Akita typed sends, public messages, GF(2^128) and GF(2^256) squeezes,
//!   proof of work, and hints, which are not absorbed and may only carry values checked against absorbed data
//!   (the channel's rule).
//! - **Ledger.** A backend exports the Fiat–Shamir sites of a layout's proof ([`Pcs::sites`], [`sites_json`]), each at
//!   most 2^-128 per query after grinding.
//! - **Identity.** The Jolt parameter set binds the backend byte, protocol, geometry and setup.
//! - **Selection.** Each backend is a Cargo feature (`pcs-akita`, `pcs-whir`, `pcs-flock`, all on by default); which
//!   built backend proves is chosen at run time. See [`select`].

pub mod channel;
pub mod seam;
pub mod select;
pub use select::*;

/// The suite every backend passes.
#[cfg(test)]
pub(crate) mod conformance;
/// The verifier on malformed proofs (every registered backend).
#[cfg(test)]
mod robustness;

#[cfg(feature = "pcs-akita")]
mod akita;
/// Flock's binary Ligerito.
#[cfg(feature = "pcs-flock")]
pub mod flock;
#[cfg(feature = "pcs-akita")]
pub use akita::*;
/// Hash-based backends: binary WHIR in `hash::whir`.
#[cfg(feature = "pcs-whir")]
pub mod hash;

pub use crate::zkvm::statement::PcsIdentity;
pub use seam::{ProveTimings, Sizes, VerifyTimings};

use crate::subprotocols::mosaic::GClaim;
use crate::protocol::{jt, K};
use std::fmt;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;
pub type PcsResult<T> = std::result::Result<T, PcsError>;

/// The smallest admitted trace size, n >= 17 (README 2). The largest is a backend's: the largest n all of whose
/// layouts it admits ([`seam::admits_n`]), and never above [`seam::N_LIMIT`].
pub const N_MIN: usize = 17;

/// The largest slot any layout describes: 2^48 carriers.
pub const MAX_LOG_CARRIERS: u32 = 48;

/// The transcript a backend's prover writes to and the one its verifier reads: `jt` over Keccak, bound to the
/// statement (items 1–5).
pub type ProverChannel = jt::P<jt::ProverState>;
pub type VerifierChannel<'a> = jt::V<jt::VerifierState<'a>>;

/// A backend's byte in the parameter-set identity, from the spec version that admits a second backend: from the prover, 0 Akita, 1 binary WHIR, 2 flock's Ligerito. The RV64IMAC protocol encodes none: Akita is the
/// only admitted backend.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendId {
    Akita = 0,
    BinaryWhir = 1,
    Ligerito = 2,
}

/// A commitment slot of a layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u8);

/// The trace slot: P, the packed bits of G.
pub const TRACE: SlotId = SlotId(0);

/// When a slot is committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lifetime {
    /// At key generation, once per program (the committed program); the verifier has it from its key.
    Preprocessed,
    /// Before the proof, by whoever supplies the data (trusted advice); the statement carries it.
    Trusted,
    /// By the prover, in the proof: the first NARG messages, in layout order.
    Proof,
}

/// What a slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Trace,
    UntrustedAdvice,
    TrustedAdvice,
    Program,
    Precompile(u8),
}

/// One slot of a [`Layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotSpec {
    pub id: SlotId,
    pub role: Role,
    pub lifetime: Lifetime,
    /// The slot has 2^log_carriers carriers of 128 bits.
    pub log_carriers: u32,
    /// The public number of live carriers, for a length-aware commitment of a later spec version (the
    /// padding-aware prover, `docs/notes/padding-aware-prover.md` §6: the padding is then fixed by the statement and
    /// not committed). `None`, the whole slot committed, is the only value any backend admits today.
    pub live_carriers: Option<u64>,
}

/// The commitment slots of a parameter set, in absorption order; slot ids are distinct.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout(Vec<SlotSpec>);

impl Layout {
    /// A layout of `slots`, in this order. Fails on a repeated slot id, a slot of more than 2^[`MAX_LOG_CARRIERS`]
    /// carriers, or a precompile index of more than seven bits (its [`role_code`] is `0x80 | i`, so precompiles i and
    /// i + 128 would share a code, and with it a layout digest and a precommitment identity).
    pub fn new(slots: Vec<SlotSpec>) -> PcsResult<Self> {
        for (i, slot) in slots.iter().enumerate() {
            if slots[..i].iter().any(|other| other.id == slot.id) {
                return Err(PcsError::NotAdmitted(format!("slot {} appears twice in the layout", slot.id.0)));
            }
            if let Role::Precompile(index) = slot.role {
                if index >= 0x80 {
                    return Err(PcsError::NotAdmitted(format!("slot {}: precompile {index} has no role code", slot.id.0)));
                }
            }
            if slot.log_carriers > MAX_LOG_CARRIERS {
                return Err(PcsError::NotAdmitted(format!("slot {} has 2^{} carriers", slot.id.0, slot.log_carriers)));
            }
        }
        Ok(Layout(slots))
    }

    /// A layout with the trace slot alone, 2^log_carriers carriers made per proof. The size is a `u32`, so a caller
    /// converts it explicitly and fails closed on a larger one; no backend admits a
    /// slot above 2^[`MAX_LOG_CARRIERS`].
    pub fn trace(log_carriers: u32) -> Self {
        Layout(vec![SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers, live_carriers: None }])
    }

    pub fn slots(&self) -> &[SlotSpec] {
        &self.0
    }

    pub fn slot(&self, id: SlotId) -> Option<&SlotSpec> {
        self.0.iter().find(|slot| slot.id == id)
    }
}

/// J10.3's role code of a slot: 0 trace, 1 untrusted advice, 2 trusted advice, 3 program, 0x80 | i precompile i.
pub fn role_code(role: Role) -> u8 {
    match role {
        Role::Trace => 0,
        Role::UntrustedAdvice => 1,
        Role::TrustedAdvice => 2,
        Role::Program => 3,
        Role::Precompile(i) => 0x80 | i,
    }
}

/// J10.3's lifetime code of a slot: 0 preprocessed, 1 trusted, 2 per proof.
pub fn lifetime_code(lifetime: Lifetime) -> u8 {
    match lifetime {
        Lifetime::Preprocessed => 0,
        Lifetime::Trusted => 1,
        Lifetime::Proof => 2,
    }
}

/// J10.3's geometry digest of a Jolt layout under the backend whose Jolt byte is `byte`: `digest_framed`
/// (`magnetar/jolt/pcs-layout`, parts) with one framed part per field, 2 + 5k parts for k slots: the byte, the slot
/// count (u64 LE), then per slot in layout order its id, role code, lifetime code (one byte each), its committed log
/// carriers (u64 LE) and the backend's 32-byte geometry digest of the slot's certified row (`rows[i]`).
pub fn layout_geometry(byte: u8, layout: &Layout, rows: &[[u8; 32]]) -> [u8; 32] {
    assert_eq!(layout.slots().len(), rows.len(), "one row digest per slot");
    let byte = [byte];
    let count = (layout.slots().len() as u64).to_le_bytes();
    let fields: Vec<([u8; 3], [u8; 8])> = layout
        .slots()
        .iter()
        .map(|s| ([s.id.0, role_code(s.role), lifetime_code(s.lifetime)], u64::from(s.log_carriers).to_le_bytes()))
        .collect();
    let mut parts: Vec<&[u8]> = vec![&byte, &count];
    for ((codes, log), row) in fields.iter().zip(rows) {
        parts.extend([&codes[0..1], &codes[1..2], &codes[2..3], &log[..], &row[..]]);
    }
    crate::zkvm::statement::digest_framed(crate::zkvm::statement::TAG_PCS_LAYOUT, &parts)
}

/// The header of a hash backend's commitment encoding: a precommitment names its role, `[pre_tag, role_code]`, so one
/// precommitment serves every layout with a slot of that role and size; a per-proof commitment names its slot,
/// `[proof_tag, slot]` (no tag byte when `proof_tag` is `None`); then the backend's `shape` bytes.
#[cfg(any(feature = "pcs-whir", feature = "pcs-flock"))]
pub(crate) fn commitment_header(spec: (SlotId, Role, bool), tags: (Option<u8>, u8), shape: &[u8]) -> Vec<u8> {
    let (slot, role, precommitted) = spec;
    let (proof_tag, pre_tag) = tags;
    let mut header = if precommitted { vec![pre_tag, role_code(role)] } else { proof_tag.into_iter().chain([slot.0]).collect() };
    header.extend_from_slice(shape);
    header
}

/// G~(point) = value on one slot: point is 7 bit coordinates, then the slot's carrier coordinates, low first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitClaim {
    pub slot: SlotId,
    pub point: Vec<K>,
    pub value: K,
}

impl BitClaim {
    /// Mosaic's claim on G as the trace slot's bit claim (the same point and value).
    pub fn trace(claim: GClaim) -> Self {
        BitClaim { slot: TRACE, point: claim.r_g, value: claim.v_g }
    }

    pub fn into_gclaim(self) -> GClaim {
        GClaim { r_g: self.point, v_g: self.value }
    }
}

/// An element of GF(2^256) = K[u]/(u^2 + u + β) as c0 + c1·u, β fixed by the backend's identity. This is its
/// transport form only (32 bytes, c0 then c1, each 16 bytes LE); its arithmetic comes with the hash backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K2 {
    pub c0: K,
    pub c1: K,
}

impl K2 {
    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[..16].copy_from_slice(&self.c0.to_raw().to_le_bytes());
        out[16..].copy_from_slice(&self.c1.to_raw().to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        let half = |i: usize| {
            let mut word = [0u8; 16];
            word.copy_from_slice(&bytes[16 * i..16 * (i + 1)]);
            K::from_raw(u128::from_le_bytes(word))
        };
        K2 { c0: half(0), c1: half(1) }
    }
}

/// The carriers of one slot, read by range: the contract of Akita's `BinaryCarrierSource` (J6a) for one polynomial.
/// A source may hold its carriers or pack each range on demand (the Mosaic packer), and may be read concurrently, in
/// any order and more than once; every read of a range returns the same carriers.
pub trait CarrierSource: Sync {
    /// The number of carriers.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Share a contiguous backing allocation when the source already owns one.
    fn shared_words(&self) -> Option<std::sync::Arc<Vec<u128>>> {
        None
    }
    /// Writes carriers `first..first + out.len()` into `out`.
    fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()>;
}

/// A slot's carriers as the prover hands them to a backend.
pub enum Carriers<'a> {
    /// Moved in: a backend that keeps a copy takes this one (no copy).
    Owned(Vec<u128>),
    /// Lent for the call.
    Borrowed(&'a [u128]),
    /// Read by range ([`CarrierSource`]).
    Ranged(&'a dyn CarrierSource),
}

impl<'a> Carriers<'a> {
    /// The same carriers again without a copy, when they are lent or read by range; `None` when they are owned (the
    /// backend that takes them keeps what it needs).
    pub fn lend(&self) -> Option<Carriers<'a>> {
        match *self {
            Carriers::Owned(_) => None,
            Carriers::Borrowed(words) => Some(Carriers::Borrowed(words)),
            Carriers::Ranged(source) => Some(Carriers::Ranged(source)),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Carriers::Owned(words) => words.len(),
            Carriers::Borrowed(words) => words.len(),
            Carriers::Ranged(source) => source.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Carriers `first..first + out.len()`.
    pub fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
        let words = match self {
            Carriers::Owned(words) => words.as_slice(),
            Carriers::Borrowed(words) => words,
            Carriers::Ranged(source) => return source.read(first, out),
        };
        let range = first.checked_add(out.len()).and_then(|end| words.get(first..end));
        out.copy_from_slice(range.ok_or(PcsError::Witness("carrier range out of bounds".into()))?);
        Ok(())
    }

    /// Every carrier in one vector: moved when owned, otherwise copied (when lent, collected in place with no zeroing
    /// pass) or read (by range, in chunks of 2^16 carriers) on the current pool. A whole G is 2^(n_G - 7) carriers
    /// (1 GiB at n_G 33), so one thread copying it, and taking its fresh pages' faults, would stall the commit.
    pub fn into_vec(self) -> PcsResult<Vec<u128>> {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 16;
        match self {
            Carriers::Owned(words) => Ok(words),
            Carriers::Borrowed(words) => Ok(words.par_iter().copied().collect()),
            Carriers::Ranged(source) => {
                let mut words = vec![0u128; source.len()];
                words.par_chunks_mut(CHUNK).enumerate().try_for_each(|(i, chunk)| source.read(i * CHUNK, chunk))?;
                Ok(words)
            }
        }
    }
}

/// Carriers `first..first + len` are all `value`: the halted rows' padding of a component region (
/// `docs/notes/padding-aware-prover.md` §6). A prover-only hint: a backend may skip work with it, never change a byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantRun {
    pub first: usize,
    pub len: usize,
    pub value: u128,
}

/// 2^log_shards contiguous carrier ranges, one per device. Prover-only, never part of the identity: the commitment
/// does not depend on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShardPlan {
    pub log_shards: u32,
}

/// One slot's input to [`Pcs::commit`].
pub struct SlotInput<'a> {
    pub slot: SlotId,
    pub carriers: Carriers<'a>,
    /// Prover-only hints ([`ConstantRun`]); the commitment is the same with or without them.
    pub runs: Vec<ConstantRun>,
    pub shards: ShardPlan,
}

impl<'a> SlotInput<'a> {
    pub fn new(slot: SlotId, carriers: Carriers<'a>) -> Self {
        SlotInput { slot, carriers, runs: Vec::new(), shards: ShardPlan::default() }
    }
}

/// Where a backend's key derivation may keep its working files (Akita's catalog copy, the verifier-setup artifact).
#[derive(Clone, Copy, Debug)]
pub struct KeyEnv<'a> {
    pub scratch: &'a std::path::Path,
}

/// What the seam asks of a backend's keys: the layout they were derived for and the PCS identity they bind.
pub trait PcsKey {
    fn layout(&self) -> Layout;
    fn identity(&self) -> PcsIdentity;
}

/// The errors of a backend. The verifier treats every one as a rejection, and never panics on proof bytes.
#[derive(Debug)]
pub enum PcsError {
    /// No certified row, an unsupported layout or a backend not admitted under this spec version.
    NotAdmitted(String),
    /// Malformed, truncated or non-canonical bytes.
    Decode(&'static str),
    /// A verification check failed.
    Reject(&'static str),
    /// The prover's input is inconsistent (a false claim, a short source): no proof is emitted.
    Witness(String),
    /// Key derivation, an artifact pin or a cache mismatch.
    Setup(String),
    /// An error of the backend's library, with its own message.
    Backend(Error),
}

impl fmt::Display for PcsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PcsError::NotAdmitted(message) | PcsError::Witness(message) | PcsError::Setup(message) => f.write_str(message),
            PcsError::Decode(message) | PcsError::Reject(message) => f.write_str(message),
            PcsError::Backend(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PcsError {}

impl From<Error> for PcsError {
    fn from(error: Error) -> Self {
        PcsError::Backend(error)
    }
}

/// The set a Fiat–Shamir challenge is drawn from.
#[derive(Clone, Debug, PartialEq)]
pub enum ChallengeSet {
    /// 2^bits elements: a binary field, or a sparse set of that size.
    Pow2(u32),
    /// Another exact size, by name, with its log2.
    Named { name: &'static str, log2: f64 },
}

impl ChallengeSet {
    pub fn log2(&self) -> f64 {
        match *self {
            ChallengeSet::Pow2(bits) => f64::from(bits),
            ChallengeSet::Named { log2, .. } => log2,
        }
    }

    pub fn name(&self) -> String {
        match self {
            ChallengeSet::Pow2(bits) => format!("2^{bits}"),
            ChallengeSet::Named { name, .. } => name.to_string(),
        }
    }
}

/// What a cheating prover gains per attempt at a site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SiteError {
    /// ε = loss / |set|, exact (a Schwartz–Zippel or list-size loss factor).
    Loss(u64),
    /// ε <= 2^x, a bound from the site's reference (a proximity or query error).
    Log2(f64),
}

/// One Fiat–Shamir site of a backend's opening, or a run of `multiplicity` identical ones, for the ledger: every site
/// must fail with probability at most 2^-128 per query after `grind_bits` of proof of work (the convention of README
/// 9), and the interactive error is the sum over all sites.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    /// The opening's recursion level (0 for the root).
    pub level: u32,
    pub role: String,
    pub set: ChallengeSet,
    pub multiplicity: u64,
    pub error: SiteError,
    pub grind_bits: u32,
    /// Where the bound comes from: the theorem, lemma or ledger script.
    pub reference: &'static str,
}

impl Site {
    /// log2 ε per attempt, before grinding.
    pub fn error_log2(&self) -> f64 {
        match self.error {
            SiteError::Loss(loss) => (loss as f64).log2() - self.set.log2(),
            SiteError::Log2(bound) => bound,
        }
    }

    /// log2 of the success rate per query: ε / 2^grind_bits.
    pub fn rate_log2(&self) -> f64 {
        self.error_log2() - f64::from(self.grind_bits)
    }

    /// Bits below 2^-128 per query.
    pub fn margin_bits(&self) -> f64 {
        -128.0 - self.rate_log2()
    }

    /// Whether the site is at most 2^-128 per query. Exact for a loss over 2^bits elements (loss <= 2^(bits + grind −
    /// 128)); for a named set, which is not a power of two, it requires a positive margin (2^128 − 275 elements with
    /// loss 2^grind would miss the target by a hair, which a margin of 0 in floating point would hide); for a bound, a
    /// margin of at least 0.
    pub fn meets_target(&self) -> bool {
        match (&self.set, self.error) {
            (ChallengeSet::Pow2(bits), SiteError::Loss(loss)) => {
                let room = i64::from(*bits) + i64::from(self.grind_bits) - 128;
                room >= 0 && (room >= 64 || loss <= 1u64 << room)
            }
            (ChallengeSet::Named { .. }, SiteError::Loss(_)) => self.margin_bits() > 0.0,
            (_, SiteError::Log2(_)) => self.margin_bits() >= 0.0,
        }
    }
}

/// A backend's sites in the ledger's JSON (the fields of `docs/security/artifacts/pcs_sites_base.json`, plus `set`,
/// `reference` and `error_log2` for a bound): `site_count`, `interactive_error_log2` (Σ multiplicity · ε, before
/// grinding), `min_margin_bits`, `meets_target` and the sites in order.
pub fn sites_json(sites: &[Site]) -> serde_json::Value {
    let interactive: f64 = sites.iter().map(|s| s.multiplicity as f64 * s.error_log2().exp2()).sum();
    let min_margin = sites.iter().map(Site::margin_bits).fold(f64::INFINITY, f64::min);
    let rows: Vec<serde_json::Value> = sites
        .iter()
        .map(|s| {
            let mut row = serde_json::json!({
                "level": s.level, "role": s.role, "set": s.set.name(), "card_log2": s.set.log2(),
                "multiplicity": s.multiplicity, "grind_bits": s.grind_bits, "rate_log2": s.rate_log2(),
                "margin_bits": s.margin_bits(), "meets_target": s.meets_target(), "reference": s.reference,
            });
            match s.error {
                SiteError::Loss(loss) => row["loss"] = loss.into(),
                SiteError::Log2(bound) => row["error_log2"] = bound.into(),
            }
            row
        })
        .collect();
    serde_json::json!({
        "site_count": sites.iter().map(|s| s.multiplicity).sum::<u64>(),
        "interactive_error_log2": interactive.log2(),
        "min_margin_bits": min_margin,
        "meets_target": sites.iter().all(Site::meets_target),
        "sites": rows,
    })
}

/// Prover-only work a backend runs while the PIOP's last stage runs ([`Pcs::prepare_open`]). It only fills caches,
/// so it returns nothing: whatever it fails to do (an error, a panic), the backend does again when it opens and
/// reports there, and the PIOP's result decides the proof.
pub type Preparation<'a> = Box<dyn FnOnce() + Send + 'a>;

/// One slot's opening on the prover's side.
pub struct ProverOpening<'a, B: Pcs> {
    pub claim: BitClaim,
    pub commitment: &'a B::Commitment,
    /// Moved in, so the backend frees each part when it no longer needs it.
    pub data: B::ProverData,
    /// The slot's carriers again, when the PIOP still holds them and the backend reads them at the opening
    /// ([`Pcs::wants_carriers`]): Mosaic's re-packed P for the trace.
    pub carriers: Option<Carriers<'a>>,
    /// The slot's absorbed commitment, which hints are written against ([`channel::Absorbed`]): from
    /// [`Pcs::send_commitment`], or from the seam's public message for a slot committed before the proof.
    pub absorbed: channel::Absorbed,
}

/// One slot's opening on the verifier's side: the claim the PIOP verifier accepted and the slot's commitment.
pub struct VerifierOpening<'a, B: Pcs> {
    pub claim: BitClaim,
    pub commitment: &'a B::Commitment,
    /// As [`ProverOpening::absorbed`].
    pub absorbed: channel::Absorbed,
}

/// A slot committed before the proof (the program at key generation, trusted advice by its provider), with the
/// prover data its opening needs. Every slot of one layout uses the same backend and setup. The
/// seam binds it: it absorbs a tag with the slot id and the commitment's encoding, as public messages, before the
/// per-proof commitments, and hands the encoding's token to the opening.
pub struct Precommitment<B: Pcs> {
    pub slot: SlotId,
    pub commitment: B::Commitment,
    pub data: B::ProverData,
}

/// A backend whose precommitment can serve several proofs: a clone of its prover data shares what an opening only
/// reads (no copy, no re-encoding), no opening mutates state the clones share, and a handle whose data cannot be
/// shared (a released slot) fails closed instead of corrupting the original. Each backend that implements it is
/// reviewed for these three conditions (binary WHIR: `pcs::hash::whir`'s
/// `per_role_two_proofs_from_one_precommitment_cache`); a `Clone` derive alone does not make a backend reusable.
pub trait ReusablePrecommitment: Pcs
where
    Self::Commitment: Clone,
    Self::ProverData: Clone,
{
    /// Whether this prover data can be shared by several proofs (binary WHIR: a kept slot, not a released one).
    fn issuable(data: &Self::ProverData) -> bool;
}

/// A copy of the precommitment for another proof, for a backend reviewed for it ([`ReusablePrecommitment`]).
impl<B: ReusablePrecommitment> Clone for Precommitment<B>
where
    B::Commitment: Clone,
    B::ProverData: Clone,
{
    fn clone(&self) -> Self {
        Precommitment { slot: self.slot, commitment: self.commitment.clone(), data: self.data.clone() }
    }
}

/// A polynomial commitment scheme for packed binary data, as the seam drives it. Static dispatch: the verifier picks
/// the backend from its own parameter set, never from the proof.
///
/// **Threat model.** The NARG string, and every object a verifier decodes from it, is untrusted: no bytes may make an
/// honest verifier, holding an honest key, accept a false claim. Typed objects and prover data passed to this trait by
/// its caller (keys, parameters, commitments, precommitments and their prover data, claims) are the caller's own,
/// trusted state: a misused one may make a method fail or panic, but never makes an honest verifier accept a wrong
/// proof from wire bytes. The checks a backend runs on such objects (WHIR's key and precommitment checks) turn honest
/// mistakes into typed errors; they are not a defence against crafted caller state.
///
/// **Admission.** A backend that does not run the conformance suite (`pcs/conformance.rs`: `encodings`, `invariance`,
/// `commitments_are_absorbed`, `openings`, and `swapped_commitments` for a layout with two per-proof slots of one
/// size) in its tests is not admissible. The suite checks canonical encodings; a commitment that depends only on the
/// parameters and the carriers (not on the form of [`Carriers`], the read order, the chunking, the [`ShardPlan`] or
/// the [`ConstantRun`] hints); that `send_commitment` absorbs the commitment; honest openings that verify; and the
/// rejection of a false value, a moved point, another precommitment, swapped slots, flipped bytes and a truncated or
/// extended NARG, with no panic. Exact EOF is each backend's obligation: `verify` consumes the transcript, and its last
/// call must require that the NARG string is fully read (the suite's trailing-byte case).
///
/// **Obligations left to the hash backends.** A site table checked against the draws a backend actually makes (a
/// recording channel counted per site, as the WHIR prototype checks its challenger's events: not checkable for
/// Akita, which draws on the jolt-transcript state directly, and whose table is tied to the pinned plan instead); each
/// backend's hints listed with what they are checked against, and a tamper test per hint component, a valid opening
/// at another position included (the suite's vacuity detector is necessary, not sufficient, and its position tamper
/// reaches only positions drawn with `challenge_positions`); when a backend's hint tokens carry the root alone, the
/// detector also flips every byte of the token's data (today it complements and zeroes the whole of
/// it, which a check reading part of an encoding passes); and a peak-memory report (the design's `footprint`). A
/// backend never swaps, replaces or wraps a channel's transcript state (`ch.0`): the binding of hint tokens to their
/// transcript relies on it ([`channel`]); the source scan is a tripwire, and the backend's review checks it.
///
/// **Obligation on resuming the GPU backends (G7, paused).** The suite, the forged-token and vacuity detectors and the
/// source scan are this crate's unit tests (`cfg(test)`), so a backend in another crate (the GPU PCS crate's
/// `GpuBinaryWhir`, `GpuFlock`) runs none of them: before such a backend is gated, they move behind a test-support
/// feature, its crate runs them, and the scan reads its sources.
pub trait Pcs: Sized + 'static {
    const ID: BackendId;
    /// The backend's certified rows for one layout.
    type Params: Clone + fmt::Debug + Send + Sync;
    type ProverKey: PcsKey + Send + Sync;
    type VerifierKey: PcsKey + Send + Sync;
    type Commitment: Clone + Send + Sync;
    /// What the opening needs from the commitment: detached from the transcript, held across the frontend.
    type ProverData: Send;

    /// The certified parameters of `layout`; [`PcsError::NotAdmitted`] when the backend has no row for it.
    fn params(layout: &Layout) -> PcsResult<Self::Params>;
    /// The PCS identity the parameter set names, computed from the parameters alone.
    fn identity(params: &Self::Params) -> PcsResult<PcsIdentity>;
    /// Transparent and deterministic from the parameters; both check the pinned rows.
    fn prover_key(params: &Self::Params, env: &KeyEnv) -> PcsResult<Self::ProverKey>;
    fn verifier_key(params: &Self::Params, env: &KeyEnv) -> PcsResult<Self::VerifierKey>;
    /// Every Fiat–Shamir site of a proof under these parameters, for the ledger ([`sites_json`]): the opening's, and
    /// the commit phase's for every per-proof slot (a hash backend's out-of-domain sample). The table is per layout. A
    /// backend without a site table, or one with a site above 2^-128 per query, is not admissible.
    fn sites(params: &Self::Params, env: &KeyEnv) -> PcsResult<Vec<Site>>;

    /// J10.3's row digest of a slot: the backend's 32-byte geometry digest of the slot's certified row, the per-slot
    /// part of [`layout_geometry`]. The default is the geometry of the backend's identity of the slot alone, which is
    /// the row's digest where a one-slot identity is the row's (Akita: `geometry_identity(log, pin)`, erratum E14); a
    /// backend whose identity is J10.3's layout geometry on every layout returns its row digest itself.
    fn row_digest(spec: &SlotSpec) -> PcsResult<[u8; 32]> {
        let params = Self::params(&Layout::new(vec![SlotSpec { live_carriers: None, ..*spec }])?)?;
        Ok(Self::identity(&params)?.geometry)
    }

    /// Commits one slot. The commitment depends only on the parameters and the carriers.
    fn commit(pk: &Self::ProverKey, input: SlotInput<'_>) -> PcsResult<(Self::Commitment, Self::ProverData)>;
    /// The canonical, self-delimiting bytes of a commitment.
    fn encode(commitment: &Self::Commitment) -> PcsResult<Vec<u8>>;
    /// The commitment of `slot` that `bytes` encode; fails on any non-canonical encoding or another shape.
    fn decode(vk: &Self::VerifierKey, slot: SlotId, bytes: &[u8]) -> PcsResult<Self::Commitment>;

    /// Checks a precommitment handed to the prover against this key: its commitment is one this key opens for the
    /// slot (role, row and rate) and its prover data is that commitment's. The Jolt prover calls it before its
    /// transcript exists (`prover::e2e`); the seam calls it again before its first precommitment absorb, for every
    /// other caller. A precommitment this key's set does not open at that role, row and rate is refused here with a
    /// typed error, not inside its opening; one made under another set that opens it identically (WHIR: the uniform
    /// rate-1/16 set under the per-role set) passes. A check on the caller's own state (the trait's threat model):
    /// it turns honest mistakes into typed errors and is not a defence against crafted prover data. Default: nothing
    /// to check.
    fn check_precommitment(_pk: &Self::ProverKey, _pre: &Precommitment<Self>) -> PcsResult<()>
    where
        Self: Sized,
    {
        Ok(())
    }

    /// Writes a per-proof slot's commitment as the backend's NARG messages (R2 item 6 for the trace), with any
    /// commit-phase exchange that must precede the PIOP's first challenge (a hash backend's out-of-domain sample and
    /// its answer, kept in `data` for the opening). It must absorb the commitment. The seam calls it right after the
    /// slot's `commit`; `carriers` are the slot's carriers again when the prover lent them or reads them by range
    /// (the answer needs P), and `None` when `commit` took them (a backend then keeps in `data` what it needs: a move,
    /// no copy). Returns the token of the absorbed commitment, which the opening's hints are checked against. By
    /// default one `BytesMsg` of [`Pcs::encode`].
    fn send_commitment(
        pk: &Self::ProverKey,
        ch: &mut ProverChannel,
        commitment: &Self::Commitment,
        data: &mut Self::ProverData,
        carriers: Option<&Carriers<'_>>,
    ) -> PcsResult<channel::Absorbed> {
        use channel::ProverChannelExt;
        let _ = (pk, data, carriers);
        Ok(ch.send_bytes(&Self::encode(commitment)?))
    }

    /// Reads what [`Pcs::send_commitment`] wrote and decodes the commitment of `slot`, with the token of the absorbed
    /// commitment.
    fn receive_commitment(
        vk: &Self::VerifierKey,
        ch: &mut VerifierChannel<'_>,
        slot: SlotId,
    ) -> PcsResult<(Self::Commitment, channel::Absorbed)> {
        use channel::VerifierChannelExt;
        let (bytes, absorbed) = ch.recv_bytes().map_err(|_| PcsError::Decode("commitment message"))?;
        Ok((Self::decode(vk, slot, &bytes)?, absorbed))
    }

    /// Whether the opening reads the slot's carriers again (a backend that keeps no copy across the frontend: J6a's
    /// borrowed carriers). The seam then hands it the PIOP's copy instead of freeing it before the opening.
    fn wants_carriers(data: &Self::ProverData) -> bool {
        let _ = data;
        false
    }

    /// Prover-only work to run while the PIOP's last stage runs, such as deriving a released setup again before the
    /// opening (J6a's single-proof mode). The seam ignores its outcome ([`Preparation`]). None by default.
    fn prepare_open<'a>(pk: &'a Self::ProverKey, data: &'a Self::ProverData) -> Option<Preparation<'a>> {
        let _ = (pk, data);
        None
    }

    /// Opens exactly one bit claim on every slot of the layout, in layout order, in one proof on the live transcript.
    fn open(pk: &Self::ProverKey, ch: &mut ProverChannel, batch: Vec<ProverOpening<'_, Self>>) -> PcsResult<()>;

    /// Checks the opening of `batch` (one claim per slot, in layout order) and consumes the transcript: the opening
    /// ends the proof, with exact EOF (R1).
    fn verify(vk: &Self::VerifierKey, ch: VerifierChannel<'_>, batch: Vec<VerifierOpening<'_, Self>>) -> PcsResult<()>;
}

/// Known answers for the commitment headers: the bytes before each backend's root or cap, per lifetime and role. A
/// precommitment names its role (so one serves every layout), a per-proof commitment its slot.
#[cfg(all(test, feature = "pcs-whir", feature = "pcs-flock"))]
mod header_kats {
    use super::flock::{FlockCommitment, Ood as FlockOod};
    use super::hash::whir::{Ood as WhirOod, WhirCommitment};
    use super::*;

    fn whir(slot: u8, role: Role, precommitted: bool, log: u8, log_inv_rate: u8) -> Vec<u8> {
        let ood = precommitted.then(|| WhirOod { z: Vec::new(), answer: hash::whir::transport::ef_from_32([0; 32]) });
        let c = WhirCommitment { slot: SlotId(slot), role, log, log_inv_rate, root: [0xAA; 32], precommitted, ood };
        hash::DefaultHash::encode(&c).unwrap()
    }

    fn flock(slot: u8, role: Role, precommitted: bool, log: u32, ood: bool) -> Vec<u8> {
        let ood = ood.then(|| FlockOod { points: [Vec::new(), Vec::new()], values: [K::from_raw(1), K::from_raw(2)] });
        let c = FlockCommitment { slot: SlotId(slot), log_carriers: log, cap: vec![[0xBB; 32]; 2], ood, precommitted, role };
        flock::DefaultFlock::encode(&c).unwrap()
    }

    #[test]
    fn whir_headers() {
        let cases: [(Vec<u8>, [u8; 4], usize); 5] = [
            (whir(0, Role::Trace, false, 23, 2), [0x57, 0, 23, 2], 36),
            (whir(4, Role::UntrustedAdvice, false, 18, 2), [0x57, 4, 18, 2], 36),
            (whir(2, Role::Program, true, 15, 4), [0x58, 3, 15, 4], 68),
            (whir(1, Role::TrustedAdvice, true, 19, 2), [0x58, 2, 19, 2], 68),
            (whir(9, Role::Precompile(5), true, 20, 4), [0x58, 0x85, 20, 4], 68),
        ];
        for (bytes, header, len) in cases {
            assert_eq!((&bytes[..4], bytes.len()), (&header[..], len));
            assert_eq!(bytes[4..36], [0xAA; 32]);
        }
    }

    #[test]
    fn flock_headers() {
        let mut answers = vec![1u8];
        answers.resize(16, 0);
        answers.push(2);
        answers.resize(32, 0);
        let cases: [(Vec<u8>, Vec<u8>, Vec<u8>); 4] = [
            (flock(0, Role::Trace, false, 18, false), vec![0, 18], vec![]),
            (flock(3, Role::UntrustedAdvice, false, 16, true), vec![3, 16], vec![]),
            (flock(2, Role::Program, true, 15, false), vec![0xF7, 3, 15], vec![]),
            (flock(1, Role::TrustedAdvice, true, 17, true), vec![0xF7, 2, 17], answers),
        ];
        for (bytes, header, tail) in cases {
            assert_eq!(bytes[..header.len()], header[..]);
            assert_eq!(bytes[header.len()..header.len() + 64], [0xBB; 64]);
            assert_eq!(bytes[header.len() + 64..], tail[..]);
        }
    }
}
