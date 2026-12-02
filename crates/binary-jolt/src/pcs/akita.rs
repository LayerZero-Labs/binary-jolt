//! Akita's binary-source PCS behind the seam ([`Akita`], [`super::Pcs`]): the commitment of P and the
//! binary-source opening of the single claim G~(r_G) = v_G. Experimental and non-admitted.
//!
//! base seam (README 7.3): Mosaic's bit claim on G (n+8 variables: 7 bit coordinates, then n+1
//! carrier coordinates, little-endian) is opened directly as an Akita word claim of width
//! [`WORD_WIDTH`] = 1 over the same 2^(n+1) committed 128-bit carriers of P. Akita's carrier field
//! switch is the only ring/field switch; the frontend has none.
//!
//! The binding requirements (T79 F1/P3 and R1–R6) are enforced here, in [`super::seam`] (R1 and R2
//! items 1–5) and in [`crate::statement`]; the binding map maps each to its lines.
//!
//! - **R2 item 6.** The canonical Akita commitment, whose kind header carries the binary manifest,
//!   is the first NARG message. The verifier rebuilds the manifest and carrier profile itself and
//!   rejects any other ([`Akita`]'s `decode`).
//! - **R3.** Both keys derive the public matrix from [`registered_seed`]; neither takes a setup
//!   argument. Full-test jobs can load a SHA-256-pinned matrix and verifier artifact from the registered seed.
//!   Key cache: a process reuses the setup it derived from the registered seed (Level
//!   0), and a verifier may take the prefix part of its setup from a per-n artifact only when the
//!   artifact's SHA-256 equals the row's `verifier_setup` pin ([`PINS`]) (Level 1), re-deriving the matrix from the
//!   seed; otherwise it derives everything from the seed. The verifier recomputes the Akita
//!   instance descriptor it is about to absorb and requires its setup-seed digest to equal
//!   [`REGISTERED_SETUP_SEED_DIGEST`].
//! - **R4.** [`source_descriptor`] builds the only admitted source: one binary group, one
//!   polynomial, N = 2^(n+1) carriers of 128 bits read as 128 N words of width 1, C =
//!   [`columns`]`(n)` (Akita's wide-column geometry `wide-c-v1`: 256 up to N = 2^23, 512 at 2^24,
//!   1024 from 2^25 on), shape `binary-claim`, n in [`N_MIN`]..=[`N_MAX`] and N in
//!   2^[`LOG_MIN`]..=2^[`LOG_MAX`]. The only admitted layout is the trace slot alone.
//! - **R5.** [`PINS`] fixes the `wide-c-v1` catalog row and its grinding plan per N; any other
//!   row, schedule or plan is rejected at key derivation and again at every verification.

#![allow(clippy::too_many_arguments)]

#[allow(clippy::all)]
mod catalog;
use catalog::{config, native_catalog};
mod setup;
use setup::{derive_setup, registered_setup, sha256, verifier_artifact, verifier_setup, verifier_setup_from_artifact};
pub use setup::verifier_artifact_digest;
#[cfg(test)]
use setup::{cached_setup, setup_cache_key, VERIFIER_ARTIFACT_TAG};
mod shared_setup;
mod row;
pub use row::*;
mod sites;
pub use sites::*;
pub use shared_setup::prepare_shared_setup;
/// Several slots in one grouped opening (J1b).
mod grouped;
pub use grouped::*;

use super::{
    BackendId, BitClaim, Carriers, ChallengeSet, KeyEnv, Layout, Lifetime, Pcs, PcsError, PcsKey, PcsResult, ProverChannel,
    Preparation, ProverOpening, Result, Role, Site, SiteError, SlotId, SlotInput, SlotSpec, VerifierChannel, VerifierOpening,
    N_MIN, TRACE,
};
use crate::protocol::K;
use crate::statement::{digest_framed, PcsIdentity};
use akita_challenges::FoldChallengeDistribution;
use akita_cpu_backend::{AkitaProverSetup, CommitmentHandle, CpuBackend, GroupContext};
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::{
    BasisMode, FoldSchedule, GroupCommitPhaseParams, OpeningScheduleSelection, SetupPrefixSlotId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Valid};
use akita_types::binary::{
    BinaryCommittedGroupManifest, BinaryIndexMap, BinaryRootColumnPolicy, BinarySourceDescriptor,
    BinaryTypedPrefix, BinaryWordClaim,
};
use akita_types::{
    AkitaExpandedSetup, AkitaInstanceDescriptor, AkitaSetupDescriptor, AkitaSetupSeed,
    AkitaVerifierSetup, CommittedGroup, GroupBatchStatement, OpeningClaims,
    PolynomialGroupClaims,
};
use akita_types::proof::commitment::CommittedGroupKind;
use akita_verifier::{AkitaVerifier, SetupPolicy};
use config::{FullSize, F};
use std::path::Path;
use std::sync::Arc;

/// Everything about the committed geometry that prover and verifier derive alike (the M extension: keyed by
/// the carrier count N = 2^log, which (n, ℓ) determine).
pub struct Geometry {
    pub log: usize,
    count: usize,
    scheme: AkitaCommitmentScheme<FullSize>,
    schedule: FoldSchedule,
    selection: OpeningScheduleSelection,
    carrier: GroupCommitPhaseParams,
    descriptor: BinarySourceDescriptor,
    manifest: BinaryCommittedGroupManifest,
    typed: BinaryTypedPrefix,
    first: SetupPrefixSlotId,
    later: Vec<SetupPrefixSlotId>,
    /// The plan the root fold grinds with, computed from the row, and its digest.
    grinding_plan: akita_params::GrindingPlan,
    grinding_plan_digest: [u8; 32],
    pub identity: PcsIdentity,
}

/// The pinned values a geometry derives from its catalog (for the pin table and reports).
#[derive(Clone, Copy, Debug)]
pub struct Derived {
    pub row_digest: [u8; 32],
    pub grinding_plan_digest: [u8; 32],
    pub setup_seed_digest: [u8; 32],
}

impl Geometry {
    /// Admit the `wide-c-v1` catalog row for N = 2^log (BINARY_SOURCE_CATALOG_CACHE, else planned)
    /// and check it against [`PINS`]. `scratch` receives the planner's working copy of the catalog.
    pub fn new(log: usize, scratch: &Path) -> Result<Self> {
        let geometry = Self::unpinned(log, scratch)?;
        geometry.check_pin(pin(log)?)?;
        if geometry.identity.setup != REGISTERED_SETUP_SEED_DIGEST {
            return Err("the registered seed's digest differs from its pin".into());
        }
        Ok(geometry)
    }

    /// R5: the catalog's row and the plan it grinds with are the pinned ones.
    pub fn check_pin(&self, pin: &Pin) -> Result<()> {
        if pin.log_carriers != self.log || self.selection.row_digest.as_bytes() != &pin.row_digest {
            return Err(format!("catalog row for N = 2^{} is not the pinned row", self.log).into());
        }
        if self.grinding_plan_digest != pin.grinding_plan_digest {
            return Err(format!("grinding plan for N = 2^{} is not the pinned plan", self.log).into());
        }
        Ok(())
    }

    /// The row the catalog selects, without the pin check (used to produce the pin table).
    pub fn unpinned(log: usize, scratch: &Path) -> Result<Self> {
        plannable_columns(log)?;
        std::fs::create_dir_all(scratch)?;
        let (catalog, key) =
            native_catalog::build(log, SHAPE, COLUMN_POLICY, scratch).map_err(|e| e.to_string())?;
        let scheme = AkitaCommitmentScheme::<FullSize>::new(catalog);
        let selected = scheme.schedules().resolve_key(&key)?;
        let schedule = selected.schedule().clone();
        let profiles = selected.profiles().clone();
        // R4: exactly one committed group.
        if !profiles.precommitteds.is_empty() {
            return Err("the selected row commits more than one group".into());
        }
        let carrier = profiles.final_group;
        let selection = scheme.schedules().resolve_profiles(&profiles, 0)?.selection();
        let descriptor = plannable_source(log)?;
        let manifest =
            BinaryCommittedGroupManifest::with_field_profile(descriptor.clone(), 0, &carrier, BinaryFieldProfile::P128)?;
        let first = schedule
            .recursive_folds
            .first()
            .and_then(|fold| fold.params.setup_prefix())
            .and_then(|prefix| prefix.slot_id())
            .ok_or("the selected row has no typed setup prefix")?;
        let typed = BinaryTypedPrefix::new(&manifest, 0, schedule.recursive_folds[0].params.d_a())?;
        let mut later: Vec<SetupPrefixSlotId> = schedule
            .recursive_folds
            .iter()
            .skip(1)
            .filter_map(|fold| fold.params.setup_prefix().and_then(|prefix| prefix.slot_id()))
            .collect();
        later.sort();
        later.dedup();
        let grinding_plan = root_grinding_plan(log, &profiles, &schedule)?;
        let grinding_plan_digest = grinding_plan.digest()?;
        let setup_seed_digest = akita_types::setup_seed_digest(&registered_seed())?;
        let row = Pin {
            log_carriers: log,
            row_digest: *selection.row_digest.as_bytes(),
            grinding_plan_digest,
            catalog_sha256: "",
            verifier_setup: None,
        };
        let identity = PcsIdentity {
            protocol: protocol_identity()?,
            geometry: geometry_identity(log, &row)?,
            setup: setup_seed_digest,
        };
        Ok(Geometry {
            log,
            count: 1 << log,
            scheme,
            schedule,
            selection,
            carrier,
            descriptor,
            manifest,
            typed,
            first,
            later,
            grinding_plan,
            grinding_plan_digest,
            identity,
        })
    }

    pub fn derived(&self) -> Result<Derived> {
        Ok(Derived {
            row_digest: *self.selection.row_digest.as_bytes(),
            grinding_plan_digest: self.grinding_plan_digest,
            setup_seed_digest: akita_types::setup_seed_digest(&registered_seed())?,
        })
    }

    /// Carriers of P.
    pub fn count(&self) -> usize {
        self.count
    }

    /// The PCS claim: Mosaic's G~(r_G) = v_G, the trace slot's bit claim, as the width-1 word claim
    /// on P (README 7.3). Akita admits exactly n_G = log + 7 coordinates (7 within a carrier, log
    /// carrier coordinates).
    fn word_claim(&self, point: &[K], value: K) -> Result<BinaryWordClaim> {
        Ok(BinaryWordClaim::new(
            &self.descriptor,
            POLYNOMIAL_ID,
            point.iter().map(|r| r.to_raw().to_le_bytes()).collect(),
            value.to_raw().to_le_bytes(),
        )?)
    }
}

type Backend = CpuBackend<F, F>;
type Prefixes = akita_prover::SetupPrefixProverRegistry<F, CommitmentHandle<F, F>>;

/// The prover setup, backend, typed prefixes and verifier setup derived from one seed.
struct SeedSetup {
    setup: AkitaProverSetup<F>,
    backend: Arc<Backend>,
    prefixes: Prefixes,
    verifier_setup: AkitaVerifierSetup<F>,
}

impl Geometry {
    fn carrier_layout(&self) -> Result<akita_params::OpeningClaimsLayout> {
        let profiles = akita_params::CommittedGroupBatchProfile { final_group: self.carrier, precommitteds: vec![] };
        Ok(profiles.opening_layout()?)
    }
}

/// How a [`ProverKey`] treats Akita's setup caches between its commit and its opening: the
/// public A (centered, limb-prepared and its adjoint) and the expanded B digit table, 0.5 to
/// 2.9 GiB at 2^24 to 2^28 carriers. They live in the backend, which every key of a geometry
/// shares in the process. Proof bytes are the same in both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProverMode {
    /// Keep the caches for the next proof (warm or repeated proving): the default.
    #[default]
    Repeated,
    /// One proof per process (large-n runs): release the caches right after the commit, so the
    /// frontend runs without them, and derive them again on a worker while Mosaic proves, after
    /// the frontend's peak, for the attachment and the opening. A key in this mode slows a
    /// concurrent proof in the same process, which derives what the release dropped again.
    SingleProof,
}

/// The prover's key: geometry, the setup derived from the registered seed, and the
/// [`ProverMode`].
pub struct ProverKey {
    pub geometry: Geometry,
    seed: Arc<SeedSetup>,
    mode: ProverMode,
    /// The slot this row's key commits and opens (the RV64IMAC protocol: the trace).
    slot: SlotSpec,
    /// Jolt (J4m): the layout's precommitted slots before this one, each with its own row's key, in layout order;
    /// empty for a one-slot layout (the RV64IMAC protocol's).
    pre: Vec<ProverKey>,
    /// The layout's identity when it has several slots (J10.3's layout geometry); else the row's.
    layout_identity: Option<PcsIdentity>,
}

impl ProverKey {
    /// A key in the default mode, [`ProverMode::Repeated`].
    pub fn new(log: usize, scratch: &Path) -> Result<Self> {
        let geometry = Geometry::new(log, scratch)?;
        let seed = registered_setup(&geometry)?;
        let slot = trace_spec(log);
        Ok(ProverKey { geometry, seed, mode: ProverMode::default(), slot, pre: Vec::new(), layout_identity: None })
    }

    /// This key in `mode`.
    pub fn with_mode(self, mode: ProverMode) -> Self {
        let pre = self.pre.into_iter().map(|k| k.with_mode(mode)).collect();
        ProverKey { mode, pre, ..self }
    }

    pub fn mode(&self) -> ProverMode {
        self.mode
    }

    /// A prover whose public matrix comes from another seed. Only for negative tests: an honest
    /// verifier must reject every proof it makes.
    #[doc(hidden)]
    pub fn with_unregistered_seed(log: usize, scratch: &Path, seed: [u8; 32]) -> Result<Self> {
        let geometry = Geometry::new(log, scratch)?;
        let seed = Arc::new(derive_setup(&geometry, &AkitaSetupSeed::shake256_paged_v1(seed))?);
        let slot = trace_spec(log);
        Ok(ProverKey { geometry, seed, mode: ProverMode::default(), slot, pre: Vec::new(), layout_identity: None })
    }
}

/// The verifier's key. Its only constructor derives the setup from the registered seed (R3);
/// there is no way to hand it a setup.
pub struct VerifierKey {
    pub geometry: Geometry,
    setup: AkitaVerifierSetup<F>,
    verifier: AkitaVerifier<FullSize>,
    /// As [`ProverKey`]'s: this row's slot, the precommitted slots' row keys, the layout's identity.
    slot: SlotSpec,
    pre: Vec<VerifierKey>,
    layout_identity: Option<PcsIdentity>,
}

impl VerifierKey {
    pub fn new(log: usize, scratch: &Path) -> Result<Self> {
        let geometry = Geometry::new(log, scratch)?;
        let setup = verifier_setup(&geometry, scratch)?;
        if akita_types::setup_seed_digest(&setup.expanded().descriptor().setup_seed)? != REGISTERED_SETUP_SEED_DIGEST {
            return Err("verifier setup is not derived from the registered seed".into());
        }
        let verifier = geometry.scheme.verifier(setup.clone())?;
        let slot = trace_spec(log);
        Ok(VerifierKey { geometry, setup, verifier, slot, pre: Vec::new(), layout_identity: None })
    }

    /// Whether this key's setup equals the one derived from the registered seed (test oracle
    /// for the Level 1 artifact path; derives the full setup).
    pub fn equals_registered_derivation(&self) -> Result<bool> {
        Ok(registered_setup(&self.geometry)?.verifier_setup == self.setup)
    }
}

/// The RV64IMAC protocol's slot: the trace of 2^log carriers (log is a pinned row's, at most [`LOG_MAX`]).
fn trace_spec(log: usize) -> SlotSpec {
    Layout::trace(u32::try_from(log).unwrap_or(u32::MAX)).slots()[0]
}

/// What the prover's and the verifier's keys share: a row key per slot, the precommitted slots' before this row's.
macro_rules! row_key {
    ($key:ident) => {
        impl $key {
            /// The row key of `slot`: this one, or a precommitted slot's.
            fn row(&self, slot: SlotId) -> PcsResult<&$key> {
                if self.slot.id == slot {
                    return Ok(self);
                }
                self.pre
                    .iter()
                    .find(|k| k.slot.id == slot)
                    .ok_or_else(|| PcsError::NotAdmitted(format!("no slot {} in the key's layout", slot.0)))
            }

            /// The key of `params`' layout: a row key per slot, each made by `new` from its row, in layout order.
            fn of_layout(params: &AkitaParams, new: impl Fn(usize) -> Result<$key>) -> PcsResult<$key> {
                let row = |slot: &SlotSpec| -> PcsResult<$key> {
                    let key = new(slot.log_carriers as usize).map_err(|e| PcsError::Setup(e.to_string()))?;
                    Ok($key { slot: *slot, ..key })
                };
                let (last, pre) = params.slots.split_last().expect("params hold a slot");
                let pre = pre.iter().map(row).collect::<PcsResult<Vec<_>>>()?;
                let layout_identity = (!pre.is_empty()).then(|| Akita::identity(params)).transpose()?;
                Ok($key { pre, layout_identity, ..row(last)? })
            }
        }

        impl PcsKey for $key {
            /// The precommitted slots, then this row's slot (the RV64IMAC protocol: the trace alone).
            fn layout(&self) -> Layout {
                Layout::new(self.pre.iter().map(|k| k.slot).chain([self.slot]).collect()).expect("a key's slots are distinct")
            }
            fn identity(&self) -> PcsIdentity {
                self.layout_identity.unwrap_or(self.geometry.identity)
            }
        }
    };
}
row_key!(ProverKey);
row_key!(VerifierKey);

/// The canonical commitment encoding: Akita's compressed serialization, kind header (with the
/// binary manifest) included.
fn commitment_bytes(commitment: &CommittedGroup<F>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    commitment.serialize_compressed(&mut bytes)?;
    Ok(bytes)
}

type Committed = akita_cpu_backend::CommitOutput<F, F>;

/// The Akita commitment of P's carriers (J6a's borrowed carriers): `commit_binary_carriers` reads
/// them in place, owned, lent or ranged (through [`Source`]), and keeps no copy; owned carriers are
/// freed when it returns. In [`ProverMode::SingleProof`] the backend's setup caches are released
/// next, so the frontend runs without them; [`Akita`]'s `prepare_open` derives them again while
/// Mosaic proves, and [`open_claim`] attaches the carriers the seam hands back.
fn commit(key: &ProverKey, carriers: Carriers<'_>) -> Result<Committed> {
    let g = &key.geometry;
    // P's carriers as committed, read in place; the descriptor reads them as 128 N one-bit words.
    let committed = key.seed.backend.commit_binary_carriers(
        g.scheme.schedules(),
        g.manifest.clone(),
        g.carrier,
        &Source(&carriers),
        GroupContext::explicit(&g.carrier),
    )?;
    drop(carriers);
    if key.mode == ProverMode::SingleProof {
        key.seed.backend.release_binary_setup_caches()?;
    }
    Ok(committed)
}

/// One slot's carriers as Akita's one-polynomial `BinaryCarrierSource`.
struct Source<'a, 'b>(&'a Carriers<'b>);

impl akita_types::binary::BinaryCarrierSource for Source<'_, '_> {
    fn polynomials(&self) -> usize {
        1
    }
    fn carriers(&self, polynomial: usize) -> usize {
        if polynomial == 0 { self.0.len() } else { 0 }
    }
    fn read_carriers(&self, polynomial: usize, first: usize, out: &mut [u128]) -> std::result::Result<(), akita_error::AkitaError> {
        if polynomial != 0 {
            return Err(akita_error::AkitaError::InvalidInput("one polynomial per slot".into()));
        }
        self.0.read(first, out).map_err(|e| akita_error::AkitaError::InvalidInput(e.to_string()))
    }
}

/// R1: the opening of the frontend's claim G~(r_G) = v_G on the same transcript, right after Mosaic.
/// `carriers` is P again, which the seam hands back ([`Akita`]'s `wants_carriers`): Akita takes its
/// kernel-order copy (`attach_binary_carriers`, checked against the commitment's digest), and P is
/// freed before the opening's working set.
fn open_claim(key: &ProverKey, committed: &Committed, carriers: Option<Carriers<'_>>, claim: &BitClaim, p: &mut ProverChannel) -> Result<()> {
    let g = &key.geometry;
    let carriers = carriers.ok_or("the trace's carriers were not handed back")?;
    let handle = key.seed.backend.attach_binary_carriers(&committed.private_handle, &Source(&carriers))?;
    drop(carriers);
    let groups = vec![PolynomialGroupClaims::new_binary_planes(
        committed.committed_group.clone(),
        g.word_claim(&claim.point, claim.value)?,
        None,
    )?];
    let data = akita_prover::SelectedProverOpeningData::from_committed_claims::<FullSize>(
        OpeningClaims::from_groups(groups)?,
        vec![handle],
        g.scheme.schedules(),
    )?;
    let mut registry = akita_prover::BackendRegistry::<FullSize>::new()?;
    let root = registry.register(key.seed.backend.as_ref(), &key.seed.prefixes)?;
    let mut route = akita_prover::FixedFoldRoute::new(vec![root; g.schedule.num_fold_levels()]);
    akita_prover::batched_prove_embedded::<FullSize, _>(
        key.seed.setup.expanded.descriptor(),
        g.scheme.schedules(),
        &registry,
        data,
        &mut p.0,
        BasisMode::Lagrange,
        &mut route,
    )?;
    Ok(())
}

/// R2 item 6 and R4: a canonical encoding of one binary group over exactly the verifier's
/// manifest and carrier profile.
fn decode_commitment(key: &VerifierKey, bytes: &[u8]) -> Result<CommittedGroup<F>> {
    let g = &key.geometry;
    let commitment = CommittedGroup::<F>::deserialize_compressed(bytes, &())?;
    if commitment_bytes(&commitment)? != bytes {
        return Err("commitment encoding is not canonical".into());
    }
    match commitment.kind() {
        CommittedGroupKind::Binary(manifest) if manifest.canonical_bytes() == g.manifest.canonical_bytes() => {}
        _ => return Err("commitment is not the verifier's binary group".into()),
    }
    if *commitment.profile() != g.carrier {
        return Err("commitment profile is not the pinned carrier profile".into());
    }
    Ok(commitment)
}

/// R1, R3 and R5: one slot's opening, on the same transcript, of its claim, without the EOF check: a later slot's
/// opening may follow (J10.4: one opening per slot, in layout order), and [`Akita`]'s `verify` checks the end once
/// (Akita's `PendingEof`).
fn verify_opening_on(
    key: &VerifierKey,
    commitment: &CommittedGroup<F>,
    claim: &BitClaim,
    channel: &mut crate::protocol::jt::VerifierState<'_>,
) -> Result<akita_types::PendingEof> {
    let g = &key.geometry;
    let groups = vec![PolynomialGroupClaims::new_binary_planes(commitment.clone(), g.word_claim(&claim.point, claim.value)?, None)?
        .map_commitment(|_| commitment)];
    let claims = OpeningClaims::from_groups(groups)?;
    // R3 and R5: the descriptor Akita is about to absorb names the registered seed, the pinned
    // row and the pinned grinding plan.
    let pin = pin(g.log)?;
    let layout = claims.committed_layout()?;
    let (plan, descriptor) = akita_config::transcript_instance_descriptor::<F, FullSize>(
        key.setup.expanded().descriptor(),
        &layout,
        g.selection,
        &g.schedule,
        BasisMode::Lagrange,
        None,
        |plan| claims.root_grinding_plan(plan, &g.schedule),
    )?;
    let descriptor = AkitaInstanceDescriptor::deserialize_uncompressed(descriptor.as_slice(), &())?;
    if descriptor.setup.setup_seed_digest != REGISTERED_SETUP_SEED_DIGEST {
        return Err("Akita would absorb an unregistered setup seed".into());
    }
    if descriptor.plan.schedule_selection.row_digest.as_bytes() != &pin.row_digest
        || plan.digest()? != pin.grinding_plan_digest
    {
        return Err("Akita would replay an unpinned schedule or grinding plan".into());
    }
    let statement = GroupBatchStatement::new(g.selection, claims)?;
    Ok(key.verifier.batched_verify_embedded(channel, statement, BasisMode::Lagrange, SetupPolicy::Check(None))?)
}

/// Akita's binary-source PCS behind the seam. Its only admitted layout is the trace slot alone, with
/// a pinned row (R4, R5); a layout of several slots, one opening per slot, comes
/// with the spec version that encodes the layout in the identity.
pub struct Akita;

/// Akita's parameters for one layout: every slot, each on its pinned row.
#[derive(Clone, Debug)]
pub struct AkitaParams {
    /// The last slot's row: the trace's, or the one precommitted slot's when the layout holds it alone.
    pub log: usize,
    pub pin: &'static Pin,
    /// Every slot of the layout, in layout order, each on a pinned row.
    pub slots: Vec<SlotSpec>,
}

/// The slots Akita commits whole (`live_carriers` none), each on a pinned row: the trace (J1's `TRACE`), made in the
/// proof, last; before it, the prover's precommitted slots (J10.1: the program, made at key generation, and trusted advice,
/// made by its provider). A precommitted slot also stands alone: the layout its precommitment is made under (slot-local,
/// J10.3).
fn admitted_slot(slot: &SlotSpec, last: bool) -> PcsResult<&'static Pin> {
    let ok = match (slot.role, slot.lifetime) {
        (Role::Trace, Lifetime::Proof) => last && slot.id == TRACE,
        (Role::Program, Lifetime::Preprocessed) | (Role::TrustedAdvice, Lifetime::Trusted) => true,
        _ => false,
    };
    if !ok || slot.live_carriers.is_some() {
        return Err(PcsError::NotAdmitted(format!(
            "Akita commits whole slots: precommitted program or trusted advice, then the trace (slot {}: {:?}, {:?})",
            slot.id.0, slot.role, slot.lifetime
        )));
    }
    pin(slot.log_carriers as usize).map_err(|e| PcsError::NotAdmitted(e.to_string()))
}

/// What Akita keeps of a slot it committed: the backend's output, the slot, and a precommitted slot's carriers, which
/// no PIOP hands back at the opening (the seam holds only the per-proof slots' carriers).
pub struct AkitaData {
    committed: Committed,
    slot: SlotId,
    carriers: Option<Vec<u128>>,
}

impl Pcs for Akita {
    const ID: BackendId = BackendId::Akita;
    type Params = AkitaParams;
    type ProverKey = ProverKey;
    type VerifierKey = VerifierKey;
    type Commitment = CommittedGroup<F>;
    type ProverData = AkitaData;

    /// The RV64IMAC protocol's layout (the trace alone), the prover's (precommitted slots, then the trace: one opening per slot, J10.4), or
    /// one precommitted slot alone; every slot on a pinned row.
    fn params(layout: &Layout) -> PcsResult<AkitaParams> {
        let (last, pre) = layout.slots().split_last().ok_or_else(|| PcsError::NotAdmitted("an empty layout".into()))?;
        let alone = pre.is_empty() && last.lifetime != Lifetime::Proof;
        if !pre.is_empty() && last.role != Role::Trace {
            return Err(PcsError::NotAdmitted("a layout of several slots ends with the trace".into()));
        }
        for slot in pre {
            admitted_slot(slot, false)?;
        }
        let pin = admitted_slot(last, !alone)?;
        Ok(AkitaParams { log: last.log_carriers as usize, pin, slots: layout.slots().to_vec() })
    }

    /// One slot: the row's identity (the RV64IMAC protocol's bytes for the trace). Several: J10.3's layout geometry over the slots' row
    /// digests, with Akita's protocol and setup.
    fn identity(params: &AkitaParams) -> PcsResult<PcsIdentity> {
        let geometry = if params.slots.len() == 1 {
            geometry_identity(params.log, params.pin)?
        } else {
            let rows = params
                .slots
                .iter()
                .map(|s| geometry_identity(s.log_carriers as usize, pin(s.log_carriers as usize)?))
                .collect::<Result<Vec<_>>>()?;
            super::layout_geometry(0, &Layout::new(params.slots.clone())?, &rows)
        };
        Ok(PcsIdentity { protocol: protocol_identity()?, geometry, setup: REGISTERED_SETUP_SEED_DIGEST })
    }

    fn prover_key(params: &AkitaParams, env: &KeyEnv) -> PcsResult<ProverKey> {
        crate::workers::install("pcs::akita::prover_key", || ProverKey::of_layout(params, |log| ProverKey::new(log, env.scratch)))
    }

    fn verifier_key(params: &AkitaParams, env: &KeyEnv) -> PcsResult<VerifierKey> {
        crate::workers::install("pcs::akita::verifier_key", || VerifierKey::of_layout(params, |log| VerifierKey::new(log, env.scratch)))
    }

    /// The sites of each slot's pinned row ([`sites_of_plan`]), in layout order; plans each row's catalog
    /// (BINARY_SOURCE_CATALOG_CACHE, else planned in `env.scratch`) and checks it against the pins, but derives no setup.
    fn sites(params: &AkitaParams, env: &KeyEnv) -> PcsResult<Vec<Site>> {
        let mut sites = Vec::new();
        for slot in &params.slots {
            let log = slot.log_carriers as usize;
            let geometry = Geometry::new(log, env.scratch).map_err(|e| PcsError::Setup(e.to_string()))?;
            sites.extend(sites_of_plan(log, &geometry.grinding_plan)?);
        }
        Ok(sites)
    }

    /// [`commit`] on the slot's row. The kernel skips zero elements itself, so it needs neither the constant runs nor,
    /// on the CPU, the shard plan. A precommitted slot keeps its carriers for the opening.
    fn commit(key: &ProverKey, input: SlotInput<'_>) -> PcsResult<(CommittedGroup<F>, AkitaData)> {
        let row = key.row(input.slot)?;
        if input.carriers.len() != row.geometry.count {
            return Err(PcsError::Witness("instance size differs from the key's geometry".into()));
        }
        let (committed, carriers) = if row.slot.lifetime == Lifetime::Proof {
            (commit(row, input.carriers)?, None)
        } else {
            let words = input.carriers.into_vec()?;
            (commit(row, Carriers::Borrowed(&words))?, Some(words))
        };
        Ok((committed.committed_group.clone(), AkitaData { committed, slot: input.slot, carriers }))
    }

    fn encode(commitment: &CommittedGroup<F>) -> PcsResult<Vec<u8>> {
        Ok(commitment_bytes(commitment)?)
    }

    fn decode(key: &VerifierKey, slot: SlotId, bytes: &[u8]) -> PcsResult<CommittedGroup<F>> {
        Ok(decode_commitment(key.row(slot)?, bytes)?)
    }

    /// A per-proof slot keeps no copy of its carriers: the seam hands Mosaic's back for the attachment.
    fn wants_carriers(data: &AkitaData) -> bool {
        data.carriers.is_none()
    }

    /// Single proof: derive the setup the commit released again while Mosaic proves. It only fills
    /// caches: whatever it fails to derive, the attachment derives again and reports its own error.
    fn prepare_open<'a>(key: &'a ProverKey, data: &'a AkitaData) -> Option<Preparation<'a>> {
        // A precommitted slot is committed again at its opening ([`Akita`]'s `open`): nothing to prepare.
        if data.carriers.is_some() {
            return None;
        }
        let row = key.row(data.slot).ok()?;
        (row.mode == ProverMode::SingleProof).then(|| -> Preparation<'a> {
            Box::new(move || {
                let _ = row.seed.backend.prepare_binary_attachment(&data.committed.private_handle);
            })
        })
    }

    /// [`open_claim`] per slot, in layout order, on the same transcript: a precommitted slot attaches the carriers it
    /// kept, a per-proof slot those the seam hands back.
    fn open(key: &ProverKey, ch: &mut ProverChannel, batch: Vec<ProverOpening<'_, Self>>) -> PcsResult<()> {
        if batch.len() != key.pre.len() + 1 {
            return Err(PcsError::Witness("one opening per slot of the key's layout".into()));
        }
        for opening in batch {
            crate::measure::open_slot(opening.claim.slot.0, Some(ch.narg().len()));
            let row = key.row(opening.claim.slot)?;
            match &opening.data.carriers {
                // A precommitted slot: its handle belongs to the backend of the key that committed it (a key of its
                // own at key generation, dropped since), so the slot is committed again under this
                // row's key from the carriers kept, and must give the precommitment the seam absorbed (Akita's
                // commitment is deterministic).
                Some(words) => {
                    let again = commit(row, Carriers::Borrowed(words))?;
                    if commitment_bytes(&again.committed_group)? != commitment_bytes(opening.commitment)? {
                        return Err(PcsError::Witness("the precommitted carriers do not give the precommitment".into()));
                    }
                    open_claim(row, &again, Some(Carriers::Borrowed(words)), &opening.claim, ch)?;
                }
                None => open_claim(row, &opening.data.committed, opening.carriers, &opening.claim, ch)?,
            }
        }
        Ok(())
    }

    /// Each slot's opening in layout order on the same transcript state, then exact EOF once (J10.4).
    fn verify(key: &VerifierKey, ch: VerifierChannel<'_>, batch: Vec<VerifierOpening<'_, Self>>) -> PcsResult<()> {
        let Some((last, earlier)) = batch.split_last() else {
            return Err(PcsError::Reject("no opening"));
        };
        if batch.len() != key.pre.len() + 1 {
            return Err(PcsError::Reject("one opening per slot of the key's layout"));
        }
        // One opening per slot of the key's layout, in layout order (the seam's batch is; a direct caller's may not be:
        // the same slot twice would otherwise leave another slot unopened).
        if !batch.iter().map(|o| o.claim.slot).eq(key.layout().slots().iter().map(|s| s.id)) {
            return Err(PcsError::Reject("openings out of layout order"));
        }
        let mut channel = ch.0;
        for opening in earlier {
            let row = key.row(opening.claim.slot)?;
            let _accepted_so_far = verify_opening_on(row, opening.commitment, &opening.claim, &mut channel)?;
        }
        let pending = verify_opening_on(key.row(last.claim.slot)?, last.commitment, &last.claim, &mut channel)?;
        pending.check_eof(channel).map_err(|_| PcsError::Reject("trailing bytes after the openings"))?;
        Ok(())
    }
}

/// The pin-table row a geometry derives (for `e2e_bench --pins`).
pub fn derive_pin(log: usize, scratch: &Path) -> Result<Derived> {
    Geometry::unpinned(log, scratch)?.derived()
}

#[cfg(test)]
mod tests;
