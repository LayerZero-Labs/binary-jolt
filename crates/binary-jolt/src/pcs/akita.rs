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
//!   argument. Key cache: a process reuses the setup it derived from the registered seed (Level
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

#[allow(dead_code, clippy::all)]
#[path = "../akita_catalog/catalog.rs"]
mod catalog;
#[allow(dead_code, clippy::all)]
#[path = "../akita_catalog/claims.rs"]
mod claims;
#[allow(dead_code, clippy::all)]
#[path = "../akita_catalog/config.rs"]
mod config;
#[allow(dead_code, clippy::all)]
#[path = "../akita_catalog/native_catalog.rs"]
mod native_catalog;
/// Several slots in one grouped opening (J1b).
#[path = "akita_grouped.rs"]
mod grouped;
pub use grouped::*;
mod metrics {
    pub(super) fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }
}

use super::seam::{self, OwnedPairs, OwnedWitness, ProveTimings, Sizes, VerifyTimings};
use super::{
    BackendId, BitClaim, Carriers, ChallengeSet, KeyEnv, Layout, Lifetime, Pcs, PcsError, PcsKey, PcsResult, ProverChannel,
    Preparation, ProverOpening, Result, Role, Site, SiteError, SlotId, SlotInput, SlotSpec, VerifierChannel, VerifierOpening,
    N_MIN, TRACE,
};
use crate::frontend::{Public, Witness};
use crate::mosaic::GClaim;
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

/// The admitted trace sizes: n >= [`N_MIN`] = 17 (README 2) and a certified, pinned PCS row for the
/// carrier count N = 2^(n_G - 7) (rv64m.md M12), n_G in {n + 8, n + 9}. The rows bound the range: n is
/// admitted up to [`N_MAX`] = [`LOG_MAX`] - 2, the largest n all of whose layouts have a row
/// (N <= 2^(n+2)), so every layout of an admitted n has one; [`log_carriers_with`] still checks
/// the row of each layout. With the rows to 2^32 (the largest pinned row; the evidence is binary-jolt's own, upstream
/// Akita certifies nothing for this route), n <= 30.
pub const N_MAX: usize = LOG_MAX - 2;
/// The carrier counts with a row in [`PINS`]: 2^LOG_MIN ..= 2^LOG_MAX, contiguous.
pub const LOG_MIN: usize = N_MIN + 1;
pub const LOG_MAX: usize = LOG_MIN + PINS.len() - 1;
/// Bits per committed carrier, the width of the opened words (the base protocol: single bits, so the claim is
/// G's bit MLE), the column policy of the binary index map, and the catalog shape.
pub const CARRIER_BITS: usize = 128;
pub const WORD_WIDTH: usize = 1;
pub const COLUMN_POLICY: BinaryRootColumnPolicy = BinaryRootColumnPolicy::WideColumnsV1;
pub const SHAPE: &str = "binary-claim";

/// Columns of the binary index map at N = 2^log: the admitted wide-column count.
pub fn columns(log: usize) -> Result<usize> {
    check_log(log)?;
    plannable_columns(log)
}

/// The wide-column count the linked Akita admits at N = 2^log, without the pin check (a row that
/// is not pinned yet can be planned and its pins derived: [`derive_pin`]).
fn plannable_columns(log: usize) -> Result<usize> {
    if log < LOG_MIN {
        return Err(format!("N = 2^{log} is below 2^{LOG_MIN}").into());
    }
    let columns = COLUMN_POLICY.columns(log)?;
    COLUMN_POLICY.admit(log, columns)?;
    Ok(columns)
}
/// Identifier of P, the one committed polynomial (the T75 catalog was priced with it).
pub const POLYNOMIAL_ID: [u8; 32] = [29; 32];
/// Akita's binary root challenge family identity at the pinned T75 head (P1, direct tape).
pub const ROOT_CHALLENGE_MODE: &[u8] = b"\x01akita/binary-root/phi243/bounded46/direct-tape-v1";

/// The registered public-matrix seed: Akita's default SHAKE256-paged-v1 seed
/// (0xDEADBEEFCAFEBABE little-endian, then zeros), with which T75 produced its evidence. It is a
/// protocol constant: neither prover nor caller chooses it.
pub const REGISTERED_SEED: [u8; 32] = {
    let mut s = [0u8; 32];
    let w = 0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        s[i] = w[i];
        i += 1;
    }
    s
};
/// Akita's setup-seed digest of [`REGISTERED_SEED`] (what its instance descriptor absorbs).
pub const REGISTERED_SETUP_SEED_DIGEST: [u8; 32] = hex32("9ddc1cc05ec1ed5ba6fce62810fa88d54ecfabb6b2e361b6e834af136a89eb85");

/// One pinned catalog row (R5) and its verifier-setup pin. `catalog_sha256` names the catalog file
/// the row came from; `verifier_setup` is the SHA-256 of the verifier-setup artifact (key cache
/// Level 1, [`verifier_artifact`]); `None` trusts no artifact for that N.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    pub log_carriers: usize,
    pub row_digest: [u8; 32],
    pub grinding_plan_digest: [u8; 32],
    pub catalog_sha256: &'static str,
    pub verifier_setup: Option<[u8; 32]>,
}

// The pinned rows per N = 2^log (geometry `wide-c-v1`), contiguous from 2^LOG_MIN, generated by
// `tools/gen_pcs_pins.py` from the binary's own derivation (`e2e_bench --pins`, `--verifier-pins`).
// 2^18..2^23 equal the T75 pins; 2^24..2^26 are the certified base rows (2^18..2^26) (2^26: catalog
// `0fb8366e…`, T79 provenance; plan `429ccbef…`, artifacts/base/probe-wide.tsv, PLANSUM 26); 2^27 and
// 2^28 are Akita's single-block rows (catalogs `71b52d23…`, `2b7092a6…`; evidence in
// docs/security/artifacts/large-rows/, bitz.md M17); 2^29..2^32 are Akita's block rows (2, 4, 8, 16 A blocks
// of 65536 ring rows; catalogs `9923ea39…`, `45977468…`, `3b4908bc…`, `eb3fb218…`; evidence in
// docs/security/artifacts/block-rows/, bitz.md M17′). A row is added only with its SIS and Fiat–Shamir
// certification: the rows are exactly those of docs/security/artifacts/certified-rows.json, which the generator
// enforces and `tests::pins_are_the_certified_rows` checks.
include!("../pcs_pins.rs");

const _: () = {
    let mut i = 0;
    while i < PINS.len() {
        assert!(PINS[i].log_carriers == LOG_MIN + i, "PINS must be contiguous from 2^LOG_MIN");
        i += 1;
    }
};

const fn hex32(s: &str) -> [u8; 32] {
    let b = s.as_bytes();
    let mut out = [0u8; 32];
    if b.len() != 64 {
        panic!("a pin is 64 hex digits");
    }
    let mut i = 0;
    while i < 32 {
        out[i] = (nibble(b[2 * i]) << 4) | nibble(b[2 * i + 1]);
        i += 1;
    }
    out
}

const fn nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("hex digit"),
    }
}

pub fn hex(bytes: &[u8]) -> String {
    metrics::hex(bytes)
}

/// R4: the admitted trace sizes.
pub fn check_n(n: usize) -> Result<()> {
    if !(N_MIN..=N_MAX).contains(&n) {
        return Err(format!(
            "n = {n} is outside the admitted range {N_MIN}..={N_MAX} (certified PCS rows 2^{LOG_MIN}..=2^{LOG_MAX})"
        )
        .into());
    }
    Ok(())
}

/// R4 (the M extension): the admitted carrier counts N = 2^log, those with a certified row in [`PINS`].
pub fn check_log(log: usize) -> Result<()> {
    if !(LOG_MIN..=LOG_MAX).contains(&log) {
        return Err(format!("N = 2^{log} has no certified PCS row (rows 2^{LOG_MIN}..=2^{LOG_MAX})").into());
    }
    Ok(())
}

/// The carrier count of the parameters (n, ℓ) without a pair table: [`log_carriers_with`].
pub fn log_carriers(n: usize, l: usize) -> Result<usize> {
    log_carriers_with(n, l, crate::mtable::NO_TABLE)
}

/// The carrier count of the parameters (n, ℓ, ℓ′): N = 2^(n_G - 7) (rv64m.md M12, bitz.md M16), with n,
/// ℓ and ℓ′ admitted (ℓ = `mtable::NO_TABLE` for an image without M operations, else
/// L_MIN <= ℓ <= n − 1; ℓ′ = `mtable::NO_TABLE` without a pair table, else L_MIN <= ℓ′ <= n).
pub fn log_carriers_with(n: usize, l: usize, lp: usize) -> Result<usize> {
    check_n(n)?;
    let log = seam::trace_log_carriers(n, l, lp)? as usize;
    check_log(log)?;
    Ok(log)
}

/// The pinned row for N = 2^log.
pub fn pin(log: usize) -> Result<&'static Pin> {
    check_log(log)?;
    let pin = &PINS[log - LOG_MIN];
    if pin.log_carriers != log {
        return Err("pin table out of order".into());
    }
    Ok(pin)
}

/// The registered setup seed (R3).
pub fn registered_seed() -> AkitaSetupSeed {
    AkitaSetupSeed::shake256_paged_v1(REGISTERED_SEED)
}

/// R4: the one binary source the verifier admits for N = 2^log: one polynomial of N carriers of
/// 128 bits, read as 128 N words of width 1 (the bits of G), C = [`columns`]`(log)` columns.
pub fn source_descriptor(log: usize) -> Result<BinarySourceDescriptor> {
    check_log(log)?;
    plannable_source(log)
}

/// The source of [`source_descriptor`] at any N the linked Akita can plan (no pin check).
fn plannable_source(log: usize) -> Result<BinarySourceDescriptor> {
    let count = 1usize.checked_shl(log as u32).filter(|c| c.trailing_zeros() as usize == log).ok_or("carrier count overflow")?;
    let words = (CARRIER_BITS / WORD_WIDTH).checked_mul(count).ok_or("source length overflow")?;
    let index = BinaryIndexMap::new(WORD_WIDTH, words, count, plannable_columns(log)?)?;
    let profiles = BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, BinaryFieldProfile::P128)?;
    Ok(BinarySourceDescriptor::new(index, vec![POLYNOMIAL_ID], profiles)?)
}

/// The PCS protocol identity of the parameter set (R2): Akita's protocol name, its proof-stream
/// tag and the binary root challenge mode. Fails closed when the linked Akita uses another root
/// challenge family.
pub fn protocol_identity() -> Result<[u8; 32]> {
    let root = FoldChallengeDistribution::BinaryRoot.ordering_descriptor_bytes();
    if root != ROOT_CHALLENGE_MODE {
        return Err("linked Akita root challenge family is not direct-tape-v1".into());
    }
    Ok(digest_framed(
        b"magnetar/base/pcs-protocol",
        &[
            AkitaCommitmentScheme::<FullSize>::protocol_name(),
            &akita_transcript::PROTOCOL_TAG,
            ROOT_CHALLENGE_MODE,
        ],
    ))
}

/// The geometry identity (R2, R4, R5): the source shape (carriers, carrier bits, word width
/// and logical length, columns and the geometry label) and the pinned schedule row and plan.
fn geometry_identity(log: usize, pin: &Pin) -> Result<[u8; 32]> {
    let index = plannable_source(log)?.index_map().clone();
    Ok(digest_framed(
        b"magnetar/base/pcs-geometry",
        &[
            &(log as u64).to_le_bytes(),
            &(CARRIER_BITS as u64).to_le_bytes(),
            &(index.word_width() as u64).to_le_bytes(),
            &(index.logical_len() as u64).to_le_bytes(),
            &(index.columns() as u64).to_le_bytes(),
            COLUMN_POLICY.label().as_bytes(),
            &1u64.to_le_bytes(),
            &POLYNOMIAL_ID,
            b"P128",
            SHAPE.as_bytes(),
            &pin.row_digest,
            &pin.grinding_plan_digest,
        ],
    ))
}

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

/// The whole setup from `seed` alone: public matrix, ordinary prefix commitments and the typed
/// prefix are all recomputed from the seed (akita-cpu-backend setup/prover.rs with an explicit
/// seed instead of the default).
fn derive_setup(geometry: &Geometry, seed: &AkitaSetupSeed) -> Result<SeedSetup> {
    let timing = std::env::var_os("BINARY_JOLT_SETUP_TIMING").is_some();
    let started = std::time::Instant::now();
    let step = |name: &str| {
        if timing {
            eprintln!("setup_step log={} {name} at_ms={:.1}", geometry.log, started.elapsed().as_secs_f64() * 1e3);
        }
    };
    let mut capacity = akita_params::SetupMatrixCapacity::minimum();
    for row in geometry.scheme.schedules().catalog().rows() {
        capacity.num_field_elements = capacity
            .num_field_elements
            .max(akita_params::setup_matrix_capacity_for_schedule(row.schedule())?.num_field_elements);
    }
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: geometry.log.max(geometry.carrier.group.num_vars()),
        max_num_batched_polys: 1,
        num_field_elements: capacity.num_field_elements,
        setup_seed: seed.clone(),
    };
    descriptor.check().map_err(|e| format!("setup descriptor: {e}"))?;
    let matrix = akita_types::derive_public_matrix_prefix::<F>(capacity.num_field_elements, seed);
    step("matrix");
    let expanded = Arc::new(AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix));
    let mut setup = AkitaProverSetup {
        expanded: expanded.clone(),
        prefix_slots: akita_cpu_backend::SetupPrefixProverRegistry::new(seed.clone()),
    };
    let backend = Arc::new(Backend::new(expanded)?);
    step("backend");
    let prefixes =
        backend.prepare_binary_typed_prefixes(&geometry.manifest, &geometry.typed, &geometry.first, &geometry.later)?;
    step("typed_prefixes");
    setup.prefix_slots = backend.export_setup_prefixes(&geometry.later)?;
    step("export_prefixes");
    let ordinary =
        geometry.scheme.setup_verifier_for_schedule(&setup, &geometry.schedule, &geometry.carrier_layout()?)?;
    step("ordinary_verifier");
    let typed = backend.prepare_binary_typed_verifier_setup(
        &ordinary,
        &geometry.manifest,
        &geometry.typed,
        &geometry.first,
        &prefixes.get(&geometry.first).ok_or("missing typed prefix")?.public,
    )?;
    let mut verifier_setup =
        AkitaVerifierSetup::from_parts(typed.expanded().clone(), typed.prefix_slots().clone())?;
    for (id, _) in typed.prefix_slots().iter() {
        if let Some(context) = typed.prefix_context(id) {
            verifier_setup = verifier_setup.with_prefix_context(id.clone(), context.to_vec())?;
        }
    }
    step("typed_verifier");
    Ok(SeedSetup { setup, backend, prefixes, verifier_setup })
}

/// The setup derived from the registered seed for one geometry, shared in this process
/// (key cache Level 0). Only [`derive_setup`] with [`registered_seed`] fills the memo, so R3
/// is unchanged: nothing outside the process can supply an entry. Entries are weak: a setup
/// lives exactly as long as some key holds it, and a later key derives it again.
fn registered_setup(geometry: &Geometry, derive: bool) -> Result<Arc<SeedSetup>> {
    static MEMO: std::sync::OnceLock<WeakMemo<SeedSetup>> = std::sync::OnceLock::new();
    let id = &geometry.identity;
    let key = digest_framed(b"magnetar/base/registered-setup-memo", &[&id.protocol[..], &id.geometry[..], &id.setup[..]]);
    // Test builds only: a test that inspects the memo keys its own entries apart from the other tests' (tests::memo_scope).
    #[cfg(test)]
    let key = tests::memo_scope::key(key);
    memoized(MEMO.get_or_init(Default::default), key, derive, || derive_setup(geometry, &registered_seed()))
}

/// Weak entries by key: a value lives exactly as long as some holder keeps it.
type WeakMemo<T> = std::sync::Mutex<Vec<([u8; 32], std::sync::Weak<T>)>>;

/// The value of `memo` for `key`, else (with `derive`) `f()`'s, published. `f` runs outside the lock: it runs rayon
/// work, and its caller may be a worker of the prover's pool ([`crate::workers`]). A worker that held the lock while it
/// waited in a join could take another caller's job, which would then block on the lock beneath the holder's own
/// frames: a deadlock (concurrent Akita keys). Concurrent misses each derive;
/// the first to publish wins and the others return its value (and free theirs after the lock).
fn memoized<T>(memo: &WeakMemo<T>, key: [u8; 32], derive: bool, f: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
    let live = |entries: &mut Vec<([u8; 32], std::sync::Weak<T>)>| {
        entries.retain(|(_, weak)| weak.strong_count() > 0);
        entries.iter().find(|(k, _)| *k == key).and_then(|(_, weak)| weak.upgrade())
    };
    if let Some(value) = live(&mut *memo.lock().map_err(|_| "registered setup memo poisoned")?) {
        return Ok(value);
    }
    if !derive {
        return Err(NOT_MEMOIZED.into());
    }
    let value = Arc::new(f()?);
    let mut entries = memo.lock().map_err(|_| "registered setup memo poisoned")?;
    if let Some(published) = live(&mut entries) {
        return Ok(published);
    }
    entries.push((key, Arc::downgrade(&value)));
    Ok(value)
}

const NOT_MEMOIZED: &str = "no memoized registered setup";

const VERIFIER_ARTIFACT_TAG: &[u8] = b"magnetar/base/verifier-setup-cache/v1";

/// The verifier setup's prefix part in canonical bytes: everything [`VerifierKey`] keeps beyond
/// the public matrix, which is re-derived from the registered seed on load. Tag, PCS identity,
/// matrix length, the prefix registry (public prefix commitments, uncompressed) and the context
/// of every slot in registry order.
fn verifier_artifact(geometry: &Geometry, setup: &AkitaVerifierSetup<F>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(VERIFIER_ARTIFACT_TAG);
    let id = &geometry.identity;
    for part in [&id.protocol, &id.geometry, &id.setup] {
        out.extend_from_slice(part);
    }
    out.extend_from_slice(&(setup.expanded().descriptor().num_field_elements as u64).to_le_bytes());
    let mut registry = Vec::new();
    setup.prefix_slots().serialize_with_mode(&mut registry, akita_serialization::Compress::No)?;
    out.extend_from_slice(&(registry.len() as u64).to_le_bytes());
    out.extend_from_slice(&registry);
    // Akita serializes commitment rows in compact form (ring dimension 0); keep each row's
    // dimension so the loaded registry equals the derived one exactly.
    for (_, prefix) in setup.prefix_slots().iter() {
        out.extend_from_slice(&(prefix.commitment.rows.len() as u64).to_le_bytes());
        for row in &prefix.commitment.rows {
            out.extend_from_slice(&(row.ring_dim() as u64).to_le_bytes());
        }
    }
    for (slot, _) in setup.prefix_slots().iter() {
        match setup.prefix_context(slot) {
            Some(context) => {
                out.push(1);
                out.extend_from_slice(&(context.len() as u64).to_le_bytes());
                out.extend_from_slice(context);
            }
            None => out.push(0),
        }
    }
    Ok(out)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}

/// The digest to pin for N = 2^log (derives the setup from the registered seed). Like [`derive_pin`] it
/// takes the unpinned geometry, so a row can be pinned before it is admitted; for a pinned row the
/// geometry, and so the artifact, are the same.
pub fn verifier_artifact_digest(log: usize, scratch: &Path) -> Result<[u8; 32]> {
    let geometry = Geometry::unpinned(log, scratch)?;
    let setup = registered_setup(&geometry, true)?;
    Ok(sha256(&verifier_artifact(&geometry, &setup.verifier_setup)?))
}

/// Rebuild the verifier setup from authenticated artifact bytes: the matrix prefix comes from
/// the registered seed here (the descriptor of `to_verifier_setup`), the prefix part from the
/// artifact, whose digest the caller checked against the row's `verifier_setup` pin ([`PINS`]).
fn verifier_setup_from_artifact(geometry: &Geometry, bytes: &[u8]) -> Result<AkitaVerifierSetup<F>> {
    let mut reader = ArtifactReader(bytes);
    let mut take = |len: usize| reader.take(len);
    let u64_at = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().unwrap_or([0xff; 8]));
    let id = &geometry.identity;
    if take(VERIFIER_ARTIFACT_TAG.len())? != VERIFIER_ARTIFACT_TAG
        || take(32)? != id.protocol
        || take(32)? != id.geometry
        || take(32)? != id.setup
    {
        return Err("verifier setup artifact for another identity".into());
    }
    let capacity =
        akita_params::verifier_setup_matrix_capacity_for_schedule(&geometry.schedule, &geometry.carrier_layout()?)?;
    if u64_at(take(8)?) != capacity.num_field_elements as u64 {
        return Err("verifier setup artifact has another matrix length".into());
    }
    let registry_len = usize::try_from(u64_at(take(8)?))?;
    let registry = akita_types::SetupPrefixVerifierRegistry::<F>::deserialize_with_mode(
        take(registry_len)?,
        akita_serialization::Compress::No,
        akita_serialization::Validate::Yes,
        &(),
    )?;
    let mut restored = akita_types::SetupPrefixVerifierRegistry::<F>::new(registry.setup_seed().clone());
    for (_, prefix) in registry.iter() {
        let count = usize::try_from(u64_at(take(8)?))?;
        if count != prefix.commitment.rows.len() {
            return Err("verifier setup artifact row count mismatch".into());
        }
        let mut rows = Vec::with_capacity(count);
        for row in &prefix.commitment.rows {
            let ring_dim = usize::try_from(u64_at(take(8)?))?;
            rows.push(akita_types::RingVec::from_coeffs_with_ring_dim(row.coeffs().to_vec(), ring_dim)?);
        }
        restored.insert(akita_types::SetupPrefixVerifierSlot {
            id: prefix.id.clone(),
            commitment: akita_types::SetupPrefixPublicCommitment { rows },
        })?;
    }
    let registry = restored;
    let seed = registered_seed();
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: geometry.log.max(geometry.carrier.group.num_vars()),
        max_num_batched_polys: 1,
        num_field_elements: capacity.num_field_elements,
        setup_seed: seed.clone(),
    };
    descriptor.check().map_err(|e| format!("setup descriptor: {e}"))?;
    let matrix = akita_types::derive_public_matrix_prefix::<F>(capacity.num_field_elements, &seed);
    let expanded = Arc::new(AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix));
    let slots: Vec<SetupPrefixSlotId> = registry.iter().map(|(slot, _)| slot.clone()).collect();
    let mut setup = AkitaVerifierSetup::from_parts(expanded, registry)?;
    for slot in slots {
        if take(1)?[0] == 1 {
            let len = usize::try_from(u64_at(take(8)?))?;
            setup = setup.with_prefix_context(slot, take(len)?.to_vec())?;
        }
    }
    if !reader.0.is_empty() {
        return Err("trailing bytes in verifier setup artifact".into());
    }
    Ok(setup)
}

/// Bounds-checked cursor over artifact bytes.
struct ArtifactReader<'a>(&'a [u8]);

impl<'a> ArtifactReader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.0.len() < len {
            return Err("truncated verifier setup artifact".into());
        }
        let (head, tail) = self.0.split_at(len);
        self.0 = tail;
        Ok(head)
    }
}

/// The verifier's setup, in order of cost: (Level 0) the setup this process already derived from
/// the registered seed; (Level 1) `scratch/verifier-setup-n{n}.bin` when its SHA-256 equals the
/// pin for n; otherwise derived from the registered seed, after which the artifact is written
/// (atomically) for the next process. An artifact without a matching pin is never used.
fn verifier_setup(geometry: &Geometry, scratch: &Path) -> Result<AkitaVerifierSetup<F>> {
    match registered_setup(geometry, false) {
        Ok(setup) => return Ok(setup.verifier_setup.clone()),
        Err(error) if error.to_string() == NOT_MEMOIZED => {}
        Err(error) => return Err(error),
    }
    let pin = PINS[geometry.log - LOG_MIN].verifier_setup;
    let path = scratch.join(format!("verifier-setup-log{}.bin", geometry.log));
    if let (Some(pin), Ok(bytes)) = (pin, std::fs::read(&path)) {
        if sha256(&bytes) == pin {
            if let Ok(setup) = verifier_setup_from_artifact(geometry, &bytes) {
                return Ok(setup);
            }
        }
    }
    let derived = registered_setup(geometry, true)?;
    let bytes = verifier_artifact(geometry, &derived.verifier_setup)?;
    if pin == Some(sha256(&bytes)) {
        let temporary = scratch.join(format!("verifier-setup-log{}.bin.{}", geometry.log, std::process::id()));
        if std::fs::write(&temporary, &bytes).is_ok() {
            let _ = std::fs::rename(&temporary, &path);
        }
    }
    Ok(derived.verifier_setup.clone())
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
    /// Jolt-mode (J4m): the layout's precommitted slots before this one, each with its own row's key, in layout order;
    /// empty for a one-slot layout (the RV64IMAC protocol's).
    pre: Vec<ProverKey>,
    /// The layout's identity when it has several slots (J10.3's layout geometry); else the row's.
    layout_identity: Option<PcsIdentity>,
}

impl ProverKey {
    /// A key in the default mode, [`ProverMode::Repeated`].
    pub fn new(log: usize, scratch: &Path) -> Result<Self> {
        let geometry = Geometry::new(log, scratch)?;
        let seed = registered_setup(&geometry, true)?;
        let slot = trace_spec(log);
        Ok(ProverKey { geometry, seed, mode: ProverMode::default(), slot, pre: Vec::new(), layout_identity: None })
    }

    /// This key in `mode`.
    pub fn with_mode(self, mode: ProverMode) -> Self {
        let pre = self.pre.into_iter().map(|k| k.with_mode(mode)).collect();
        ProverKey { mode, pre, ..self }
    }

    /// The row key of `slot`: this one, or a precommitted slot's.
    fn row(&self, slot: SlotId) -> PcsResult<&ProverKey> {
        if self.slot.id == slot {
            return Ok(self);
        }
        self.pre.iter().find(|k| k.slot.id == slot).ok_or_else(|| PcsError::NotAdmitted(format!("no slot {} in the key's layout", slot.0)))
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

    /// The row key of `slot`: this one, or a precommitted slot's.
    fn row(&self, slot: SlotId) -> PcsResult<&VerifierKey> {
        if self.slot.id == slot {
            return Ok(self);
        }
        self.pre.iter().find(|k| k.slot.id == slot).ok_or_else(|| PcsError::NotAdmitted(format!("no slot {} in the key's layout", slot.0)))
    }
}

impl VerifierKey {
    /// Whether this key's setup equals the one derived from the registered seed (test oracle
    /// for the Level 1 artifact path; derives the full setup).
    pub fn equals_registered_derivation(&self) -> Result<bool> {
        let derived = registered_setup(&self.geometry, true)?;
        let (a, b) = (&derived.verifier_setup, &self.setup);
        if std::env::var_os("BINARY_JOLT_SETUP_TIMING").is_some() {
            eprintln!(
                "setup_compare descriptor={} matrix={} registry={} contexts={}",
                a.expanded().descriptor() == b.expanded().descriptor(),
                a.expanded().shared_matrix() == b.expanded().shared_matrix(),
                a.prefix_slots() == b.prefix_slots(),
                a.prefix_slots().iter().all(|(id, _)| a.prefix_context(id) == b.prefix_context(id)),
            );
            if a.expanded().descriptor() != b.expanded().descriptor() {
                eprintln!("derived {:?}\nloaded {:?}", a.expanded().descriptor(), b.expanded().descriptor());
            }
            for ((ia, sa), (ib, sb)) in a.prefix_slots().iter().zip(b.prefix_slots().iter()) {
                if ia != ib || sa != sb {
                    eprintln!("slot differs: {:?} vs {:?}", ia, ib);
                }
            }
        }
        Ok(*a == *b)
    }
}

/// The RV64IMAC protocol's slot: the trace of 2^log carriers (log is a pinned row's, at most [`LOG_MAX`]).
fn trace_spec(log: usize) -> SlotSpec {
    Layout::trace(u32::try_from(log).unwrap_or(u32::MAX)).slots()[0]
}

impl PcsKey for ProverKey {
    /// The precommitted slots, then this row's slot (the RV64IMAC protocol: the trace alone).
    fn layout(&self) -> Layout {
        Layout::new(self.pre.iter().map(|k| k.slot).chain([self.slot]).collect()).expect("a key's slots are distinct")
    }
    fn identity(&self) -> PcsIdentity {
        self.layout_identity.unwrap_or(self.geometry.identity)
    }
}

impl PcsKey for VerifierKey {
    fn layout(&self) -> Layout {
        Layout::new(self.pre.iter().map(|k| k.slot).chain([self.slot]).collect()).expect("a key's slots are distinct")
    }
    fn identity(&self) -> PcsIdentity {
        self.layout_identity.unwrap_or(self.geometry.identity)
    }
}

/// The canonical commitment encoding: Akita's compressed serialization, kind header (with the
/// binary manifest) included.
fn commitment_bytes(commitment: &CommittedGroup<F>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    commitment.serialize_compressed(&mut bytes)?;
    Ok(bytes)
}

/// [`prove_with_pairs`] for parameters without a pair table.
pub fn prove(key: &ProverKey, public: &Public, witness: OwnedWitness) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    prove_with_pairs(key, public, witness, None)
}

/// Commit to P, prove the frontend and open its claim, all on one transcript (R1, R2): the seam's
/// [`seam::prove`] with Akita. P moves into the commitment (Akita keeps its own kernel-order copy) and
/// is freed again after Mosaic, before the opening. `pairs` is the pair table, present iff `public.lp`
/// is not `NO_TABLE`.
pub fn prove_with_pairs(key: &ProverKey, public: &Public, witness: OwnedWitness, pairs: Option<OwnedPairs>) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    seam::prove::<Akita>(key, public, witness, pairs)
}

/// A prover that commits `committed` instead of `witness.words` and opens `open(claim)` instead
/// of the frontend's claim ([`seam::prove_dishonest`] with Akita). Only for negative tests: an honest
/// verifier must reject every proof whose opened claim is not the frontend's claim or is false for
/// the committed words.
#[doc(hidden)]
pub fn prove_dishonest(
    key: &ProverKey,
    public: &Public,
    witness: &Witness,
    committed: &[u128],
    open: impl FnOnce(&GClaim) -> GClaim,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    seam::prove_dishonest::<Akita>(key, public, witness, committed, open)
}

/// Verify an end-to-end proof of `public` (R1–R5): the seam's [`seam::verify`] with Akita. Returns
/// the authenticated claim.
pub fn verify(key: &VerifierKey, public: &Public, narg: &[u8]) -> Result<(GClaim, VerifyTimings)> {
    seam::verify::<Akita>(key, public, narg)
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

/// The challenge sets of Akita's opening sites, exactly as the T79 site model prices them
/// (`docs/security/artifacts/pcs_sites_base.py`, `large-rows/pcs_sites_large.py`).
mod sets {
    use super::super::ChallengeSet;

    /// Akita's opening field, P128 = 2^128 − 275 elements (log2 128.0 in floating point).
    pub(super) const P128: ChallengeSet = ChallengeSet::Named { name: "P128 = 2^128 - 275", log2: 128.0 };
    /// The carrier field switch's challenges (README 7.3 item 3).
    pub(super) const FIELD_SWITCH: ChallengeSet = ChallengeSet::Pow2(162);

    /// J's seven uniform rows over q = 14,253,409: q^7 values.
    pub(super) fn q7() -> ChallengeSet {
        ChallengeSet::Named { name: "q^7, q = 14253409", log2: 7.0 * 14_253_409f64.log2() }
    }

    /// The binary root's sparse fold challenges: the weight <= 46 vectors of length 162, |S46| = Σ_{j<=46} C(162, j).
    pub(super) fn s46() -> ChallengeSet {
        let (mut term, mut sum) = (1f64, 1f64);
        for j in 1..=46u32 {
            term = term * f64::from(163 - j) / f64::from(j);
            sum += term;
        }
        ChallengeSet::Named { name: "|S46| = sum_{j<=46} C(162, j)", log2: sum.log2() }
    }
}

const ROOT_SITES: &str = "T79 site model (pcs_sites_base.py): the carrier field switch and J (README 7.3, 9)";
const PLAN_SITES: &str = "Akita's grinding plan (binary_root_grinding_plan over the row's ordinary plan), T79 site model";

/// The grinding plan Akita's binary root replays for a row (akita-types opening_claims/root_schedule.rs), from the
/// row alone; the verifier recomputes it through Akita's own descriptor path.
fn root_grinding_plan(
    log: usize,
    profiles: &akita_params::CommittedGroupBatchProfile,
    schedule: &FoldSchedule,
) -> Result<akita_params::GrindingPlan> {
    let layout = profiles.opening_layout()?;
    let ordinary = akita_config::derive_transcript_grinding_plan::<FullSize>(schedule, &layout, None)?;
    let next = schedule.recursive_folds.first().ok_or("binary root requires an ordinary successor")?;
    let domain_len = akita_params::witness_commitment_domain_len(schedule.root.output_witness_len, next.params.d_a())?;
    Ok(akita_types::binary::binary_root_grinding_plan(&ordinary, BinaryFieldProfile::P128, &[plannable_columns(log)?], domain_len, 648)?)
}

/// The Fiat–Shamir sites of Akita's opening at N = 2^log under `plan`, in the T79 site model: the three root sites
/// the plan does not list (the field switch's λ and its log rounds over 2^162, J over q^7), then every run of the
/// plan in replay order; a fold's response nonce and group messages count in its work run, which is priced against
/// the fold's sparse set (|S46| at the root, 2^set_bits after), and every other run against P128. A response or group
/// run at a level without a work run would be a draw the table does not price: an error, never a skipped site.
pub fn sites_of_plan(log: usize, plan: &akita_params::GrindingPlan) -> Result<Vec<Site>> {
    use akita_params::GrindingQueryKind as Kind;
    let root = |role: &str, set, multiplicity, loss| Site {
        level: 0,
        role: role.to_string(),
        set,
        multiplicity,
        error: SiteError::Loss(loss),
        grind_bits: 0,
        reference: ROOT_SITES,
    };
    let mut sites = vec![
        root("field-switch lambda (7 coords)", sets::FIELD_SWITCH, 1, 7),
        root("field-switch sumcheck rounds", sets::FIELD_SWITCH, log as u64, 2),
        root("J: seven uniform q-valued rows", sets::q7(), 1, 1),
    ];
    let work_levels: std::collections::BTreeSet<u32> =
        plan.runs().iter().filter(|run| run.kind() == Kind::FoldChallengeWork).map(|run| run.site().level()).collect();
    for run in plan.runs() {
        let site = run.site();
        let (role, set) = match run.kind() {
            Kind::FoldResponse | Kind::FoldChallengeGroup if work_levels.contains(&site.level()) => continue,
            Kind::FoldResponse | Kind::FoldChallengeGroup => {
                return Err(format!("{site:?}: a fold's response or group run without its work run at level {}", site.level()).into())
            }
            Kind::FoldChallengeWork if site.level() == 0 => {
                ("binary fold column challenges (work check + tape, one run)".to_string(), sets::s46())
            }
            Kind::FoldChallengeWork => {
                ("suffix fold challenges (work check + group messages, one run)".to_string(), ChallengeSet::Pow2(run.challenge_set_bits()))
            }
            Kind::ProofOfWork => (format!("{site:?}"), sets::P128),
        };
        sites.push(Site {
            level: site.level(),
            role,
            set,
            multiplicity: run.multiplicity(),
            error: SiteError::Loss(run.loss_factor()),
            grind_bits: u32::from(run.grind_bits()),
            reference: PLAN_SITES,
        });
    }
    Ok(sites)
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
/// proof, last; before it, the Jolt mode's precommitted slots (J10.1: the program, made at key generation, and trusted advice,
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

    /// The RV64IMAC protocol's layout (the trace alone), the Jolt mode's (precommitted slots, then the trace: one opening per slot, J10.4), or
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
        crate::workers::install("pcs::akita::prover_key", || {
            let setup = |e: Box<dyn std::error::Error + Send + Sync>| PcsError::Setup(e.to_string());
            let row = |slot: &SlotSpec| -> PcsResult<ProverKey> {
                let key = ProverKey::new(slot.log_carriers as usize, env.scratch).map_err(setup)?;
                Ok(ProverKey { slot: *slot, ..key })
            };
            let (last, pre) = params.slots.split_last().expect("params hold a slot");
            let pre = pre.iter().map(row).collect::<PcsResult<Vec<_>>>()?;
            let layout_identity = (!pre.is_empty()).then(|| Self::identity(params)).transpose()?;
            Ok(ProverKey { pre, layout_identity, ..row(last)? })
        })
    }

    fn verifier_key(params: &AkitaParams, env: &KeyEnv) -> PcsResult<VerifierKey> {
        crate::workers::install("pcs::akita::verifier_key", || {
            let setup = |e: Box<dyn std::error::Error + Send + Sync>| PcsError::Setup(e.to_string());
            let row = |slot: &SlotSpec| -> PcsResult<VerifierKey> {
                let key = VerifierKey::new(slot.log_carriers as usize, env.scratch).map_err(setup)?;
                Ok(VerifierKey { slot: *slot, ..key })
            };
            let (last, pre) = params.slots.split_last().expect("params hold a slot");
            let pre = pre.iter().map(row).collect::<PcsResult<Vec<_>>>()?;
            let layout_identity = (!pre.is_empty()).then(|| Self::identity(params)).transpose()?;
            Ok(VerifierKey { pre, layout_identity, ..row(last)? })
        })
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
mod tests {
    use super::*;

    /// A private part of the setup memo for one test thread. The memo is process-wide, and the test runner runs tests
    /// in parallel, so any other test may hold a key at the same geometry while a test inspects the memo (that it is
    /// empty with no live key, that the Level 1 artifact is read and rewritten on a miss). Inside [`memo_scope::enter`]
    /// the calling thread's memo keys are hashed with the scope's name: the memo logic is the same, but no other test's
    /// entry is visible. Test builds only; outside a scope the key is unchanged.
    pub(super) mod memo_scope {
        use std::cell::Cell;

        thread_local! {
            static SCOPE: Cell<Option<[u8; 32]>> = const { Cell::new(None) };
        }

        /// `key`, or within a scope `key` hashed with the scope's name.
        pub(in super::super) fn key(key: [u8; 32]) -> [u8; 32] {
            match SCOPE.with(Cell::get) {
                Some(scope) => super::super::sha256(&[key, scope].concat()),
                None => key,
            }
        }

        /// The scope ends when the guard drops (also on a panic), back to the scope it was entered from. The guard
        /// stays on the thread that entered the scope (not `Send`): the scope is that thread's.
        pub(in super::super) struct Guard {
            outer: Option<[u8; 32]>,
            _thread: std::marker::PhantomData<*const ()>,
        }

        impl Drop for Guard {
            fn drop(&mut self) {
                SCOPE.with(|scope| scope.set(self.outer));
            }
        }

        /// Enter the scope `name` on this thread (names are per test).
        pub(in super::super) fn enter(name: &str) -> Guard {
            let outer = SCOPE.with(|scope| scope.replace(Some(super::super::sha256(name.as_bytes()))));
            Guard { outer, _thread: std::marker::PhantomData }
        }
    }

    /// [`memoized`] derives outside its lock. Caller A derives on a two-worker
    /// pool: its derivation joins a short half (run in place) with a long one (stolen by the other worker), and signals
    /// once the long half is queued. Caller B then enters the pool, so B's job waits in the injector until A's worker,
    /// done with its short half and waiting for the stolen one, takes it (rayon's `find_work`: own deque, steal, then the
    /// injected jobs) and runs B on top of A's frames. With the derivation under the lock, B blocked on the lock beneath
    /// A's own frames and neither returned. Here B derives and publishes, and A returns B's value. The test asserts that
    /// B did run on A's worker in at least one of five attempts, so it is not passing without the nesting.
    #[test]
    fn the_memo_derives_outside_its_lock() {
        use std::sync::mpsc::{channel, Sender};
        use std::time::Duration;
        let derive = |tag: u64, started: Option<Sender<usize>>| -> u64 {
            let (a, b) = rayon::join(
                || {
                    if let Some(s) = &started {
                        let _ = s.send(rayon::current_thread_index().unwrap());
                    }
                    std::thread::sleep(Duration::from_millis(200));
                    tag
                },
                || {
                    std::thread::sleep(Duration::from_millis(800));
                    tag + 1
                },
            );
            a * 100 + b
        };
        let mut nested = 0;
        for attempt in 0..5u8 {
            let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap());
            let memo: Arc<WeakMemo<u64>> = Arc::default();
            let (started_tx, started_rx) = channel();
            let (done_tx, done_rx) = channel();
            let caller = |tag: u64, started: Option<Sender<usize>>, done: Sender<(u64, Arc<u64>, usize)>| {
                let (pool, memo) = (pool.clone(), memo.clone());
                std::thread::spawn(move || {
                    let got = pool.install(|| {
                        let worker = rayon::current_thread_index().unwrap();
                        let value = memoized(&memo, [attempt; 32], true, || Ok(derive(tag, started))).unwrap();
                        (tag, value, worker)
                    });
                    let _ = done.send(got);
                })
            };
            caller(1, Some(started_tx), done_tx.clone());
            let deriver = started_rx.recv_timeout(Duration::from_secs(30)).expect("A started deriving");
            caller(2, None, done_tx);
            let got: Vec<(u64, Arc<u64>, usize)> = (0..2).map(|_| done_rx.recv_timeout(Duration::from_secs(60)).expect("a caller hung on the memo")).collect();
            assert!(Arc::ptr_eq(&got[0].1, &got[1].1), "attempt {attempt}: both callers return the published value");
            assert!([102, 203].contains(&*got[0].1), "attempt {attempt}: a derived value");
            let b_worker = got.iter().find(|(tag, ..)| *tag == 2).unwrap().2;
            nested += usize::from(b_worker == deriver);
        }
        assert!(nested > 0, "B never ran nested on A's worker: the test did not reach the deadlock's state");
        assert!(memoized::<u64>(&WeakMemo::default(), [9; 32], false, || unreachable!()).is_err(), "no entry without derive");
    }

    /// The same through Akita's key generation: six threads make the prover and verifier keys of one geometry at once on
    /// the prover's pool, and all return the same identity within the timeout.
    #[test]
    fn concurrent_keys_on_the_prover_pool_return() {
        let scratch = std::env::temp_dir().join(format!("binary-jolt-concurrent-keys-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let params = Arc::new(Akita::params(&Layout::trace(LOG_MIN as u32)).unwrap());
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..6 {
            let (params, scratch, tx) = (params.clone(), scratch.clone(), tx.clone());
            std::thread::spawn(move || {
                let env = KeyEnv { scratch: &scratch };
                let keys = (Akita::prover_key(&params, &env).map(|k| k.geometry.identity), Akita::verifier_key(&params, &env).map(|k| k.geometry.identity));
                let _ = tx.send(keys);
            });
        }
        for _ in 0..6 {
            let (pk, vk) = rx.recv_timeout(std::time::Duration::from_secs(900)).expect("a key generation hung");
            assert_eq!(pk.unwrap(), vk.unwrap());
        }
    }

    #[test]
    fn registered_seed_is_the_t75_seed_and_its_digest_is_pinned() {
        assert_eq!(registered_seed(), akita_types::sample_akita_setup_seed());
        assert_eq!(akita_types::setup_seed_digest(&registered_seed()).unwrap(), REGISTERED_SETUP_SEED_DIGEST);
        let mut other = REGISTERED_SEED;
        other[31] = 1;
        assert_ne!(
            akita_types::setup_seed_digest(&AkitaSetupSeed::shake256_paged_v1(other)).unwrap(),
            REGISTERED_SETUP_SEED_DIGEST
        );
    }

    /// Key-cache Levels 0 and 1: the artifact rebuilds exactly the setup derived
    /// from the registered seed; a tampered or foreign artifact is never used (the key falls back
    /// to derivation and rewrites the pinned bytes); the memo returns the same setup in-process.
    /// The test runs in its own memo scope, so a key that another test holds at 2^LOG_MIN at the same time does not
    /// hide the misses it checks; it holds such a key itself, outside the scope, for its whole run.
    #[test]
    fn verifier_setup_cache_keeps_r3() {
        let n = LOG_MIN;
        let scratch = std::env::temp_dir().join(format!("binary-jolt-key-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let geometry = Geometry::new(n, &scratch).unwrap();
        // What a test running in parallel may do: hold the 2^LOG_MIN setup in the shared memo throughout.
        let held_elsewhere = registered_setup(&geometry, true).unwrap();
        let scope = memo_scope::enter("verifier_setup_cache_keeps_r3");
        let derived = registered_setup(&geometry, true).unwrap();
        assert!(!Arc::ptr_eq(&derived, &held_elsewhere), "the scope's memo entry is its own");
        // Level 0: a second request in this process returns the same allocation.
        assert!(Arc::ptr_eq(&derived, &registered_setup(&geometry, false).unwrap()));
        let bytes = verifier_artifact(&geometry, &derived.verifier_setup).unwrap();
        assert_eq!(Some(sha256(&bytes)), PINS[n - LOG_MIN].verifier_setup, "pin for log = {n}");
        // Level 1: the pinned bytes rebuild the derived setup exactly (matrix from the seed).
        let rebuilt = verifier_setup_from_artifact(&geometry, &bytes).unwrap();
        assert!(rebuilt == derived.verifier_setup);
        // Structural rejections behind the pin: another identity, truncation, trailing bytes.
        let mut foreign = bytes.clone();
        foreign[VERIFIER_ARTIFACT_TAG.len()] ^= 1;
        assert!(verifier_setup_from_artifact(&geometry, &foreign).is_err());
        assert!(verifier_setup_from_artifact(&geometry, &bytes[..bytes.len() - 1]).is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(verifier_setup_from_artifact(&geometry, &longer).is_err());
        drop(derived);
        // With no live key the memo is empty; a tampered file fails the pin and is replaced.
        assert!(registered_setup(&geometry, false).is_err());
        let path = scratch.join(format!("verifier-setup-log{n}.bin"));
        let mut tampered = bytes.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x80;
        std::fs::write(&path, &tampered).unwrap();
        let key = VerifierKey::new(n, &scratch).unwrap();
        assert!(key.equals_registered_derivation().unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        drop(key);
        // The rewritten artifact now loads (Level 1) and equals the derivation.
        let key = VerifierKey::new(n, &scratch).unwrap();
        assert!(key.equals_registered_derivation().unwrap());
        drop((key, scope));
        // Outside the scope, the shared memo still has the entry held elsewhere.
        assert!(Arc::ptr_eq(&held_elsewhere, &registered_setup(&geometry, false).unwrap()));
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn root_challenge_mode_is_direct_tape() {
        assert_eq!(FoldChallengeDistribution::BinaryRoot.ordering_descriptor_bytes(), ROOT_CHALLENGE_MODE);
        assert!(protocol_identity().is_ok());
    }

    #[test]
    fn source_is_the_priced_source_read_as_bits_for_every_admitted_n() {
        for log in LOG_MIN..=LOG_MAX {
            let ours = source_descriptor(log).unwrap();
            // The priced catalog source has 128-bit words; ours reads the same carriers, columns,
            // commitment profiles and polynomial as 128 N one-bit words.
            let priced = claims::descriptor(log, COLUMN_POLICY).unwrap();
            let (a, b) = (ours.index_map(), priced.index_map());
            assert_eq!((b.word_width(), b.logical_len()), (CARRIER_BITS, 1 << log));
            assert_eq!((a.word_width(), a.logical_len()), (1, CARRIER_BITS << log));
            assert_eq!((a.padded_carriers(), a.columns()), (b.padded_carriers(), b.columns()));
            assert_eq!(ours.profiles(), priced.profiles());
            assert_eq!(ours.polynomials(), priced.polynomials());
            let split = a.claim_variable_split();
            assert_eq!((split.intra_carrier, split.carrier_address, split.word_bit), (7, log, 0));
            assert_eq!(a.columns(), columns(log).unwrap());
            // m = N / (4C) is the width Akita's admission check accepts (8192 up to 2^25, then 16384,
            // 32768 and 65536 at 2^26, 2^27 and 2^28).
            let admitted = COLUMN_POLICY.admit(log, columns(log).unwrap()).unwrap();
            assert_eq!(ours.index_map().padded_carriers() / (4 * columns(log).unwrap()), admitted.ring_rows);
            assert_eq!(ours.polynomials(), &[POLYNOMIAL_ID]);
            assert_eq!(pin(log).unwrap().log_carriers, log);
        }
        for log in [0, 17, LOG_MAX + 1, LOG_MAX + 4] {
            assert!(check_log(log).is_err() && source_descriptor(log).is_err() && pin(log).is_err());
        }
        // rv64m.md M12: N = 2^(n+1) for l <= n - 5, 2^(n+2) for n - 4 <= l <= n - 1; every layout of an
        // admitted n has a row (N_MAX = LOG_MAX - 2).
        for n in N_MIN..=N_MAX {
            for l in crate::mtable::L_MIN..n {
                assert_eq!(log_carriers(n, l).unwrap(), n + 1 + (l + 4 >= n) as usize, "n={n} l={l}");
                for lp in crate::mtable::L_MIN..=n {
                    assert!(log_carriers_with(n, l, lp).unwrap() <= LOG_MAX, "n={n} l={l} lp={lp}");
                }
            }
            assert_eq!(log_carriers(n, crate::mtable::NO_TABLE).unwrap(), n + 1, "n={n} without an M table");
            assert!(log_carriers(n, n).is_err() && log_carriers(n, crate::mtable::L_MIN - 1).is_err());
        }
        // n = N_MAX: the M-light layouts (bignum-mul's design C shape l = 8, l' = n - 2, and up to
        // l = n - 5 without pairs) take the row below the largest, an M-heavy one (divrem's l = n - 2)
        // the largest; n = N_MAX + 1 is not admitted, although its M-light layouts would fit 2^LOG_MAX.
        assert_eq!(log_carriers_with(N_MAX, 8, N_MAX - 2).unwrap(), LOG_MAX - 1);
        assert_eq!(log_carriers(N_MAX, N_MAX - 5).unwrap(), LOG_MAX - 1);
        assert_eq!(log_carriers(N_MAX, N_MAX - 2).unwrap(), LOG_MAX);
        assert!(log_carriers(N_MAX + 1, crate::mtable::NO_TABLE).is_err());
        assert!(check_n(N_MAX + 1).is_err() && check_n(N_MIN - 1).is_err());
    }

    #[test]
    fn pins_are_distinct() {
        for (i, a) in PINS.iter().enumerate() {
            for b in &PINS[i + 1..] {
                assert!(a.row_digest != b.row_digest && a.grinding_plan_digest != b.grinding_plan_digest);
                assert!(a.catalog_sha256 != b.catalog_sha256 && a.verifier_setup != b.verifier_setup);
            }
        }
    }

    /// The row digest and the root grinding-plan digest of a planned catalog file's native row, computed from the
    /// file with Akita's own functions rather than through `Geometry`: `schedule_row_digest`, and the binary root
    /// plan over the ordinary plan (as `Geometry::unpinned` and Akita's `OpeningClaims::root_grinding_plan` build it).
    fn catalog_row_digests(log: usize, catalog: &[u8]) -> ([u8; 32], [u8; 32]) {
        let value: serde_json::Value = serde_json::from_slice(catalog).unwrap();
        let identity = &value["identity"];
        assert_eq!(identity["log_carriers"].as_u64(), Some(log as u64));
        assert_eq!(identity["shape"].as_str(), Some(SHAPE));
        assert_eq!(identity["geometry"].as_str(), Some(COLUMN_POLICY.label().as_str()));
        let (profiles, schedule): (akita_params::CommittedGroupBatchProfile, FoldSchedule) =
            serde_json::from_value(value["native"].clone()).unwrap();
        assert!(profiles.precommitteds.is_empty(), "2^{log}: one committed group");
        let row = akita_params::schedule_row_digest(&profiles, &schedule).unwrap();
        let layout = profiles.opening_layout().unwrap();
        let ordinary = akita_config::derive_transcript_grinding_plan::<FullSize>(&schedule, &layout, None).unwrap();
        let next = schedule.recursive_folds.first().unwrap();
        let domain_len =
            akita_params::witness_commitment_domain_len(schedule.root.output_witness_len, next.params.d_a()).unwrap();
        let plan =
            akita_types::binary::binary_root_grinding_plan(&ordinary, BinaryFieldProfile::P128, &[columns(log).unwrap()], domain_len, 648)
                .unwrap();
        (*row.as_bytes(), plan.digest().unwrap())
    }

    /// The binary root's SIS instances at N = 2^log (sis.tex, Table "Induced instances"), from the code's own geometry
    /// ([`columns`], the source's padded carriers): the outer B (rank 2, width 243 C) and D (rank 2, width ⌈162 C / 64⌉)
    /// tables at ℓ∞ radius 7 and the q24 root A (rank 3, width m = N / (4 C), radius 4ΓΔ = 1,506,960). Each must have a
    /// record in `cells` (`base/sis-summary.json`'s `extra_cells`) at >= 169.07 modeled quantum bits.
    fn root_cells_certified(log: usize, cells: &serde_json::Value) -> std::result::Result<(), String> {
        let c = columns(log).map_err(|e| e.to_string())?;
        let m = source_descriptor(log).map_err(|e| e.to_string())?.index_map().padded_carriers() / (4 * c);
        let required = [
            (format!("binary B image digits C={c}"), "rank=2".to_string(), format!("width={}", 243 * c), "linf=7".to_string()),
            (format!("binary D U digits C={c}"), "rank=2".to_string(), format!("width={}", (162 * c).div_ceil(64)), "linf=7".to_string()),
            ("q24 A".to_string(), "rank=3".to_string(), format!("width={m}"), "eta=1506960".to_string()),
        ];
        let bits = |rop: &str| -> Option<f64> { rop.split("log2:").nth(1)?.split('}').next()?.trim().parse().ok() };
        for (name, rank, width, radius) in required {
            let record = cells.as_array().into_iter().flatten().find(|cell| {
                [("name", &name), ("rank", &rank), ("width", &width), ("radius", &radius)]
                    .iter()
                    .all(|(key, value)| cell[*key].as_str() == Some(value.as_str()))
            });
            let record = record.ok_or(format!("no record for {name} {rank} {width} {radius}"))?;
            let rop = record["rop"].as_str().unwrap_or_default();
            match bits(rop) {
                Some(b) if b >= 169.07 => {}
                _ => return Err(format!("{name} {rank} {width} {radius}: {rop}")),
            }
        }
        Ok(())
    }

    /// The base rows' certification checks the binary root's own SIS instances, not only the ordinary schedule's
    /// summary: every base row has its B, D and q24 A records, and the derivation refuses a row whose q24 A record is
    /// missing (it used to certify the same rows without any of the 51 extra cells).
    #[test]
    fn base_rows_need_the_roots_sis_records() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/security/artifacts/base/sis-summary.json");
        let summary: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let cells = &summary["extra_cells"];
        for log in summary["sis_summary"].as_object().unwrap().keys().map(|k| k.parse::<usize>().unwrap()) {
            assert_eq!(root_cells_certified(log, cells), Ok(()), "2^{log}");
            let c = columns(log).unwrap();
            let m = source_descriptor(log).unwrap().index_map().padded_carriers() / (4 * c);
            let without_a: Vec<serde_json::Value> = cells
                .as_array()
                .unwrap()
                .iter()
                .filter(|cell| !(cell["name"] == "q24 A" && cell["width"] == format!("width={m}").as_str()))
                .cloned()
                .collect();
            assert!(root_cells_certified(log, &serde_json::Value::Array(without_a)).is_err(), "2^{log} without its q24 A record");
            assert!(root_cells_certified(log, &serde_json::Value::Array(Vec::new())).is_err(), "2^{log} without extra cells");
        }
    }

    /// The certified rows re-derived from the SIS and Fiat–Shamir evidence, with every assertion of
    /// `docs/security/artifacts/certified_rows.py` (`derive`), in the form `certified-rows.json` lists them:
    /// - 2^18..2^26 (T79 the base protocol): `pcs_sites_base.json` has every PCS site at its target and no negative margin, and
    ///   `base/sis-summary.json` every SIS instance at >= 169.07 modeled quantum bits, none below 169; the catalog is
    ///   The base protocol's `catalog-cache-wide` (its SHA-256 list) and the plan digest the one the probe priced;
    /// - 2^26..2^28 (single-block rows): `large-rows/pcs_sites_large.json` has every site at its target, every
    ///   Fiat–Shamir run >= 128 bits per query, every SIS instance >= 169.07 quantum bits, the exact binding one
    ///   > 169 quantum and >= 128 classical bits, and the SHA-256 of the catalog in `large-rows/catalogs/`;
    /// - 2^29..2^32 (block rows): `block-rows/pcs_sites_block.json`, the same assertions, with the
    ///   catalogs in `block-rows/catalogs/`; a row has at most one of these large evidence sets;
    /// - the rows are contiguous from 2^LOG_MIN.
    fn certified_rows_from_evidence(root: &Path) -> Vec<serde_json::Value> {
        use serde_json::Value;
        const BASE_CATALOGS: &str = "tests/fixtures/catalog-cache-wide";
        // The large evidence sets: (site ledger, its catalogs).
        const LARGE: [(&str, &str); 2] = [
            ("large-rows/pcs_sites_large.json", "docs/security/artifacts/large-rows/catalogs"),
            ("block-rows/pcs_sites_block.json", "docs/security/artifacts/block-rows/catalogs"),
        ];
        let artifacts = root.join("docs/security/artifacts");
        let text = |path: &Path| std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let json = |path: &str, key: &str| -> Value {
            serde_json::from_str::<Value>(&text(&artifacts.join(path))).unwrap()[key].clone()
        };
        let (base_ref, sis32) = (json("pcs_sites_base.json", "per_log_carriers"), json("base/sis-summary.json", "sis_summary"));
        let root_cells = json("base/sis-summary.json", "extra_cells");
        let listed: std::collections::BTreeMap<String, String> = text(&root.join(format!("{BASE_CATALOGS}.sha256")))
            .lines()
            .filter_map(|line| line.split_once("  ").map(|(sha, name)| (name.to_string(), sha.to_string())))
            .collect();
        let num = |v: &Value| v.as_f64().unwrap();
        let sites_meet_target = |e: &Value| {
            e["sites"].as_array().unwrap().iter().all(|s| s["meets_target"].as_bool() == Some(true))
                && num(&e["min_margin_bits"]) >= 0.0
        };
        // log -> (the plan digest the evidence prices, the large evidence's catalogs and SHA-256, evidence files)
        let mut rows = std::collections::BTreeMap::<usize, (Value, Option<(&str, String)>, Vec<&str>)>::new();
        for (log, e) in base_ref.as_object().unwrap() {
            let s = &sis32[log.as_str()];
            assert!(sites_meet_target(e), "2^{log}: pcs_sites_base.json");
            assert!(num(&s["min_bits"]) >= 169.07 && s["below169"].as_u64() == Some(0), "2^{log}: base SIS summary");
            // `sis_summary` covers the ordinary schedule only; the binary root's instances are the extra cells.
            if let Err(why) = root_cells_certified(log.parse().unwrap(), &root_cells) {
                panic!("2^{log}: base SIS evidence of the binary root: {why}");
            }
            let evidence = vec!["pcs_sites_base.json", "base/sis-summary.json"];
            rows.insert(log.parse().unwrap(), (e["plan_digest"].clone(), None, evidence));
        }
        for (ledger, catalogs) in LARGE {
            for (log, e) in json(ledger, "per_log_carriers").as_object().unwrap() {
                let exact = &e["sis_exact_min"];
                assert!(sites_meet_target(e), "2^{log}: {ledger} sites");
                assert!(num(&e["fs_min_bits_per_query"]) >= 128.0, "2^{log}: Fiat–Shamir runs");
                assert!(num(&e["sis_min_bits"]) >= 169.07, "2^{log}: SIS instances");
                assert!(num(&exact["quantum_bits"]) > 169.0 && num(&exact["classical_bits_at_least"]) >= 128.0, "2^{log}");
                let row = rows.entry(log.parse().unwrap()).or_insert((Value::Null, None, Vec::new()));
                assert!(row.1.is_none(), "2^{log} has two large evidence sets");
                row.1 = Some((catalogs, e["catalog_sha256"].as_str().unwrap().to_string()));
                row.2.push(ledger);
            }
        }
        let logs: Vec<usize> = rows.keys().copied().collect();
        assert_eq!(logs, (LOG_MIN..LOG_MIN + logs.len()).collect::<Vec<_>>(), "certified rows contiguous from 2^18");
        rows.into_iter()
            .map(|(log, (plan_digest, large, evidence))| {
                let name = format!("native-catalog-current-{log}-binary-claim-wide-c-v1.json");
                let (catalog, expected) = match large {
                    Some((catalogs, sha)) => (format!("{catalogs}/{name}"), sha),
                    None => (format!("{BASE_CATALOGS}/{name}"), listed[&name].clone()),
                };
                let digest = hex(&sha256(&std::fs::read(root.join(&catalog)).unwrap()));
                assert_eq!(digest, expected, "2^{log}: {catalog}");
                serde_json::json!({"log_carriers": log, "catalog": catalog, "catalog_sha256": digest,
                                   "plan_digest": plan_digest, "evidence": evidence})
            })
            .collect()
    }

    /// A probe against Akita: n = 2^32 + 20 is refused at the seam, as main's `check_n` refused it, and
    /// the seam admits exactly `check_n`'s range.
    #[test]
    fn the_seam_admits_check_ns_range_and_no_wrapped_n() {
        for n in [(1usize << 32) + 20, (1 << 32) + 17, usize::MAX] {
            assert!(!seam::admits_n::<Akita>(n), "n = {n}");
            assert!(check_n(n).is_err() && log_carriers(n, crate::mtable::NO_TABLE).is_err(), "n = {n}");
        }
        for n in 0..=64 {
            assert_eq!(seam::admits_n::<Akita>(n), check_n(n).is_ok(), "n = {n}");
        }
    }

    /// J1 (design §5.1 commit 4): Akita passes the conformance suite on the trace slot alone (encodings, invariance,
    /// honest openings and every rejection, with no panic), and admits no other layout. At 2^19 carriers.
    #[test]
    fn akita_passes_the_conformance_suite() {
        use super::super::conformance::{self, Keys};
        let scratch = std::env::temp_dir().join(format!("binary-jolt-pcs-conformance-{}", std::process::id()));
        let keys = Keys::<Akita>::new(Layout::trace(LOG_MIN as u32 + 1), &scratch);
        conformance::encodings(&keys);
        conformance::invariance(&keys);
        conformance::commitments_are_absorbed(&keys);
        conformance::openings(&keys);
        for log in [LOG_MIN - 1, LOG_MAX + 1] {
            assert!(matches!(Akita::params(&Layout::trace(log as u32)), Err(PcsError::NotAdmitted(_))));
        }
        let trace = Layout::trace(LOG_MIN as u32).slots()[0];
        let advice = SlotSpec { id: SlotId(1), role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, ..trace };
        let untrusted = SlotSpec { id: SlotId(3), role: Role::UntrustedAdvice, lifetime: Lifetime::Proof, ..trace };
        let live = SlotSpec { live_carriers: Some(1000), ..trace };
        // The trace not last, a slot Akita does not commit, a length-aware slot, precommitted slots without the trace.
        for layout in [vec![trace, advice], vec![untrusted, trace], vec![live], vec![advice, SlotSpec { id: SlotId(2), role: Role::Program, lifetime: Lifetime::Preprocessed, ..trace }]] {
            assert!(matches!(Akita::params(&Layout::new(layout).unwrap()), Err(PcsError::NotAdmitted(_))));
        }
        // A precommitted slot alone is the layout its precommitment is made under (J4m, slot-local).
        assert!(Akita::params(&Layout::new(vec![advice]).unwrap()).is_ok());
        assert_eq!(Akita::identity(&Akita::params(&Layout::trace(LOG_MIN as u32 + 1)).unwrap()).unwrap(), keys.vk.geometry.identity);
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// J4m (J10.4): Akita with one opening per slot passes the conformance suite on the Jolt mode's layouts, a precommitted
    /// slot (the program; trusted advice) then the trace, every slot on its pinned row, the precommitted slot's
    /// carriers kept for its opening. At 2^19 and 2^20 carriers.
    #[test]
    fn akita_passes_the_conformance_suite_per_slot() {
        use super::super::conformance::{self, Keys};
        let scratch = std::env::temp_dir().join(format!("binary-jolt-pcs-conformance-slots-{}", std::process::id()));
        let precommitted = |id, role, lifetime, log| SlotSpec { id: SlotId(id), role, lifetime, log_carriers: log, live_carriers: None };
        for slots in [
            vec![precommitted(2, Role::Program, Lifetime::Preprocessed, 19), trace_spec(19)],
            vec![precommitted(1, Role::TrustedAdvice, Lifetime::Trusted, 19), trace_spec(20)],
        ] {
            let layout = Layout::new(slots).unwrap();
            let keys = Keys::<Akita>::new(layout.clone(), &scratch);
            conformance::encodings(&keys);
            conformance::invariance(&keys);
            conformance::commitments_are_absorbed(&keys);
            conformance::openings(&keys);
            // The layout's identity is J10.3's geometry over the rows (Akita's byte 0), not a row's.
            let params = Akita::params(&layout).unwrap();
            let rows: Vec<[u8; 32]> =
                layout.slots().iter().map(|s| geometry_identity(s.log_carriers as usize, pin(s.log_carriers as usize).unwrap()).unwrap()).collect();
            assert_eq!(Akita::identity(&params).unwrap().geometry, super::super::layout_geometry(0, &layout, &rows));
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// Pinned: a precommitment made by another backend instance (a key of the program row whose
    /// setup is derived again, not the process memo's: a precommitment's key, dropped before the proof's key exists,
    /// is such an instance) opens under the layout's key, which commits the kept carriers again under its own row.
    #[test]
    fn a_precommitment_of_another_backend_instance_opens() {
        use super::super::conformance::{self, Instance, Keys, Lie};
        use super::super::Precommitment;
        let scratch = std::env::temp_dir().join(format!("binary-jolt-pcs-precommit-instance-{}", std::process::id()));
        let program = SlotSpec { id: SlotId(2), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
        let keys = Keys::<Akita>::new(Layout::new(vec![program, trace_spec(19)]).unwrap(), &scratch);
        let geometry = Geometry::new(19, &scratch).unwrap();
        let seed = Arc::new(derive_setup(&geometry, &registered_seed()).unwrap());
        let own = ProverKey { geometry, seed, mode: ProverMode::default(), slot: program, pre: Vec::new(), layout_identity: None };
        assert!(!Arc::ptr_eq(&own.seed, &keys.pk.row(program.id).unwrap().seed), "two backend instances");
        let words = conformance::carriers(19, 0x4A3);
        let (c_p, data) = Akita::commit(&own, SlotInput::new(program.id, Carriers::Borrowed(&words))).unwrap();
        let instance = Instance::<Akita> { words: vec![(program.id, words), (TRACE, conformance::carriers(19, 0x4A4))], pre: vec![(program.id, c_p.clone())] };
        let narg = conformance::prove(&keys, &instance, vec![Precommitment { slot: program.id, commitment: c_p, data }], Lie::None)
            .expect("a precommitment of another backend instance opens");
        conformance::verify(&keys, &instance.pre, &narg).expect("verifies");
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// Mutant M13: `verify` returns an earlier slot's opening error even when the trace's opening
    /// after it verifies. The program's claim (a point of the wrong arity) fails before its opening touches the
    /// transcript, and the NARG holds the trace's opening alone, which verifies by itself on the same transcript; only
    /// the earlier slot's error rejects.
    #[test]
    fn an_earlier_slots_opening_error_is_returned() {
        use super::super::channel::Absorbed;
        use super::super::conformance;
        use crate::protocol::{ProverTr, VerifierTr};
        let scratch = std::env::temp_dir().join(format!("binary-jolt-pcs-earlier-error-{}", std::process::id()));
        let env = KeyEnv { scratch: &scratch };
        let program = SlotSpec { id: SlotId(2), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
        let (alone, both) = (Akita::params(&Layout::trace(19)).unwrap(), Akita::params(&Layout::new(vec![program, trace_spec(19)]).unwrap()).unwrap());
        let pk = Akita::prover_key(&alone, &env).unwrap();
        let (vk_alone, vk_both) = (Akita::verifier_key(&alone, &env).unwrap(), Akita::verifier_key(&both, &env).unwrap());
        let words = conformance::carriers(19, 0x5B1);
        let tag = b"magnetar-pcs-test/earlier error";
        let mut p = crate::protocol::jt::prover(tag);
        let (c_t, mut data) = Akita::commit(&pk, SlotInput::new(TRACE, Carriers::Borrowed(&words))).unwrap();
        let absorbed = Akita::send_commitment(&pk, &mut p, &c_t, &mut data, Some(&Carriers::Borrowed(&words))).unwrap();
        let point = p.challenges(7 + 19);
        let claim = BitClaim { slot: TRACE, point: point.clone(), value: conformance::bit_mle(&words, &point) };
        let opening = ProverOpening { claim: claim.clone(), commitment: &c_t, data, carriers: Some(Carriers::Borrowed(&words)), absorbed };
        Akita::open(&pk, &mut p, vec![opening]).unwrap();
        let narg = p.narg().to_vec();
        let pk_both = Akita::prover_key(&both, &env).unwrap();
        let (c_p, _) = Akita::commit(&pk_both, SlotInput::new(program.id, Carriers::Borrowed(&conformance::carriers(19, 0x5B2)))).unwrap();
        let run = |vk: &VerifierKey, earlier: Option<BitClaim>| {
            let mut v = crate::protocol::jt::verifier(tag, &narg);
            let (c_v, absorbed) = Akita::receive_commitment(vk, &mut v, TRACE)?;
            assert_eq!(v.challenges(7 + 19), point);
            let mut batch: Vec<VerifierOpening<'_, Akita>> =
                earlier.map(|claim| VerifierOpening { claim, commitment: &c_p, absorbed: Absorbed::forged_for_tests(b"unread") }).into_iter().collect();
            batch.push(VerifierOpening { claim: claim.clone(), commitment: &c_v, absorbed });
            Akita::verify(vk, v, batch)
        };
        run(&vk_alone, None).expect("the trace's opening alone verifies");
        let bad = BitClaim { slot: program.id, point: point[..3].to_vec(), value: point[0] };
        assert!(run(&vk_both, Some(bad)).is_err(), "an earlier slot's opening error is dropped");
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// `verify` takes one opening per slot of the key's layout, in layout order, before it reads a byte: a batch that
    /// names the trace twice (and the program slot not at all), or the slots in another order, is refused as such.
    #[test]
    fn openings_must_follow_the_layout() {
        use super::super::channel::Absorbed;
        let scratch = std::env::temp_dir().join(format!("binary-jolt-pcs-layout-order-{}", std::process::id()));
        let env = KeyEnv { scratch: &scratch };
        let program = SlotSpec { id: SlotId(2), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
        let params = Akita::params(&Layout::new(vec![program, trace_spec(19)]).unwrap()).unwrap();
        let (pk, vk) = (Akita::prover_key(&params, &env).unwrap(), Akita::verifier_key(&params, &env).unwrap());
        let words = super::super::conformance::carriers(19, 0x6C1);
        let (c, _) = Akita::commit(&pk, SlotInput::new(TRACE, Carriers::Borrowed(&words))).unwrap();
        let claim = |slot| BitClaim { slot, point: vec![crate::protocol::zero(); 7 + 19], value: crate::protocol::zero() };
        let opening = |slot| VerifierOpening::<Akita> { claim: claim(slot), commitment: &c, absorbed: Absorbed::forged_for_tests(b"unread") };
        for slots in [[TRACE, TRACE], [TRACE, program.id], [program.id, program.id]] {
            let v = crate::protocol::jt::verifier(b"magnetar-pcs-test/layout order", &[]);
            let got = Akita::verify(&vk, v, slots.iter().map(|&s| opening(s)).collect());
            assert!(matches!(got, Err(PcsError::Reject("openings out of layout order"))), "{slots:?}: {got:?}");
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// A plan role in T79's compact form (`pcs_sites_base.json`): `SumcheckRound { protocol: Stage1, level: 0, stage:
    /// 0, round: 3 }` is `SumcheckRound/Stage1/stage0/round3` there (the level has its own field).
    fn compact_role(role: &str) -> String {
        let Some((name, fields)) = role.split_once(" { ") else { return role.to_string() };
        let mut out = name.to_string();
        for field in fields.trim_end_matches(" }").split(", ") {
            match field.split_once(": ") {
                Some(("level", _)) => {}
                Some(("protocol", value)) => out = format!("{out}/{value}"),
                Some((key, value)) => out = format!("{out}/{key}{value}"),
                None => out = format!("{out}/{field}"),
            }
        }
        out
    }

    /// One row's exported sites against a frozen ledger entry: the same sites in the same order with the same exact
    /// integers (level, multiplicity, loss, grind bits) and target verdicts, the same cardinalities, rates and margins
    /// (to 1e-9 bits), roles equal (T79's compact form in `pcs_sites_base.json`), and the same site count, interactive
    /// error and minimum margin. The interactive error is a sum over the sites of multiplicity · loss / |set|, so equal
    /// sites over the same exact sets give the same rational, which the ledger lists.
    fn assert_sites_equal(log: usize, ledger: &str, exported: &serde_json::Value, frozen: &serde_json::Value) {
        let close = |a: &serde_json::Value, b: &serde_json::Value, what: &str| {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((a - b).abs() < 1e-9, "2^{log} {ledger}: {what} {a} against {b}");
        };
        let (ours, theirs) = (exported["sites"].as_array().unwrap(), frozen["sites"].as_array().unwrap());
        assert_eq!(ours.len(), theirs.len(), "2^{log} {ledger}: site rows");
        for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
            for key in ["level", "multiplicity", "loss", "grind_bits", "meets_target"] {
                assert_eq!(a[key], b[key], "2^{log} {ledger} site {i}: {key}");
            }
            for key in ["card_log2", "rate_log2", "margin_bits"] {
                close(&a[key], &b[key], &format!("site {i} {key}"));
            }
            let (role, frozen_role) = (a["role"].as_str().unwrap(), b["role"].as_str().unwrap());
            assert!(role == frozen_role || compact_role(role) == frozen_role, "2^{log} {ledger} site {i}: {role} against {frozen_role}");
        }
        assert_eq!(exported["site_count"], frozen["site_count"], "2^{log} {ledger}: site count");
        close(&exported["interactive_error_log2"], &frozen["interactive_error_log2"], "interactive error");
        close(&exported["min_margin_bits"], &frozen["min_margin_bits"], "minimum margin");
    }

    /// J1 (design §5.1 commit 3): the site table Akita exports equals the frozen ledger JSON for every certified row,
    /// 2^18..2^32: `pcs_sites_base.json` (2^18..2^26), `large-rows/pcs_sites_large.json` (2^26..2^28) and
    /// `block-rows/pcs_sites_block.json` (2^29..2^32), whichever the row's evidence lists. The plan is derived from the
    /// certified catalog file with the function `Geometry` uses, and is the pinned one.
    #[test]
    fn akita_sites_equal_the_frozen_ledger() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let artifacts = root.join("docs/security/artifacts");
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../../docs/security/artifacts/certified-rows.json")).unwrap();
        let mut ledgers = std::collections::BTreeMap::<String, serde_json::Value>::new();
        let mut compared = Vec::new();
        for (row, pin) in manifest["rows"].as_array().unwrap().iter().zip(PINS) {
            let log = row["log_carriers"].as_u64().unwrap() as usize;
            assert_eq!(log, pin.log_carriers);
            let catalog: serde_json::Value =
                serde_json::from_slice(&std::fs::read(root.join(row["catalog"].as_str().unwrap())).unwrap()).unwrap();
            let (profiles, schedule): (akita_params::CommittedGroupBatchProfile, FoldSchedule) =
                serde_json::from_value(catalog["native"].clone()).unwrap();
            let plan = root_grinding_plan(log, &profiles, &schedule).unwrap();
            assert_eq!(plan.digest().unwrap(), pin.grinding_plan_digest, "2^{log}: the pinned plan");
            let sites = sites_of_plan(log, &plan).unwrap();
            let exported = super::super::sites_json(&sites);
            assert_eq!(exported["meets_target"], true, "2^{log}: every site at 2^-128");
            for ledger in row["evidence"].as_array().unwrap().iter().filter_map(|e| e.as_str()).filter(|e| e.contains("pcs_sites")) {
                let json = ledgers.entry(ledger.to_string()).or_insert_with(|| {
                    serde_json::from_str(&std::fs::read_to_string(artifacts.join(ledger)).unwrap()).unwrap()
                });
                assert_sites_equal(log, ledger, &exported, &json["per_log_carriers"][log.to_string()]);
                compared.push((log, ledger.to_string()));
            }
        }
        // Every pinned row against at least one ledger; 2^26 against both T79's and the large rows' ledger.
        let logs: std::collections::BTreeSet<usize> = compared.iter().map(|(log, _)| *log).collect();
        assert_eq!(logs.into_iter().collect::<Vec<_>>(), (LOG_MIN..=LOG_MAX).collect::<Vec<_>>());
        assert_eq!(compared.iter().filter(|(log, _)| *log == 26).count(), 2);
        assert_eq!(ledgers.len(), 3);
    }

    /// The pinned plan of the certified row at 2^log, from its catalog file.
    fn certified_plan(log: usize) -> akita_params::GrindingPlan {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../../docs/security/artifacts/certified-rows.json")).unwrap();
        let row = manifest["rows"].as_array().unwrap().iter().find(|r| r["log_carriers"] == log).unwrap();
        let catalog: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join(row["catalog"].as_str().unwrap())).unwrap()).unwrap();
        let (profiles, schedule): (akita_params::CommittedGroupBatchProfile, FoldSchedule) =
            serde_json::from_value(catalog["native"].clone()).unwrap();
        root_grinding_plan(log, &profiles, &schedule).unwrap()
    }

    /// a fold's response or group run whose level has no work run is an error, not a site dropped
    /// from the table.
    #[test]
    fn sites_of_plan_refuses_an_unpriced_fold_run() {
        use akita_params::GrindingQueryKind as Kind;
        let plan = certified_plan(LOG_MIN);
        assert!(sites_of_plan(LOG_MIN, &plan).is_ok());
        let level = 1;
        let runs = plan.runs().iter().copied().filter(|r| !(r.kind() == Kind::FoldChallengeWork && r.site().level() == level));
        let runs: Vec<_> = runs.collect();
        assert!(runs.len() < plan.runs().len(), "the plan has a work run at level {level}");
        assert!(runs.iter().any(|r| r.kind() == Kind::FoldResponse && r.site().level() == level));
        let order = BinaryFieldProfile::P128.challenge_order().unwrap();
        let cut = akita_params::GrindingPlan::new(runs, order).unwrap();
        assert!(sites_of_plan(LOG_MIN, &cut).is_err());
    }

    /// R5 against the certification (bitz.md M17): the pinned rows are exactly the certified rows of
    /// docs/security/artifacts/certified-rows.json, and that file is exactly what the SIS and Fiat–Shamir
    /// evidence certifies ([`certified_rows_from_evidence`], `certified_rows.py`'s assertions). So the admitted range
    /// (`LOG_MAX`, `N_MAX`) ends at the last row the evidence certifies: a row pinned or listed without evidence
    /// (2^33, say), or a row whose evidence is removed, fails here. Every pin names the certified catalog file, its
    /// row and grinding-plan digests are that catalog's (recomputed from the file), the plan is the one the evidence
    /// prices where it names one (T79's probe at 2^18..2^26), and it has a verifier-setup pin.
    #[test]
    fn pins_are_the_certified_rows() {
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../../docs/security/artifacts/certified-rows.json")).unwrap();
        let rows = manifest["rows"].as_array().unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        assert_eq!(
            rows,
            &certified_rows_from_evidence(&root),
            "certified-rows.json is not what the evidence certifies: re-run docs/security/artifacts/certified_rows.py"
        );
        let certified: Vec<usize> = rows.iter().map(|r| r["log_carriers"].as_u64().unwrap() as usize).collect();
        let pinned: Vec<usize> = PINS.iter().map(|p| p.log_carriers).collect();
        assert_eq!(pinned, certified, "the pinned rows are the certified rows");
        let last = certified[certified.len() - 1];
        assert_eq!((LOG_MIN, LOG_MAX, N_MAX), (certified[0], last, last - 2));
        for (pin, row) in PINS.iter().zip(rows) {
            let log = pin.log_carriers;
            let catalog = std::fs::read(root.join(row["catalog"].as_str().unwrap())).unwrap();
            let catalog_sha256 = row["catalog_sha256"].as_str().unwrap();
            assert_eq!(hex(&sha256(&catalog)), catalog_sha256, "2^{log}: the certified catalog file");
            assert_eq!(pin.catalog_sha256, catalog_sha256, "2^{log}: catalog");
            let (row_digest, plan_digest) = catalog_row_digests(log, &catalog);
            assert_eq!(hex(&pin.row_digest), hex(&row_digest), "2^{log}: row");
            assert_eq!(hex(&pin.grinding_plan_digest), hex(&plan_digest), "2^{log}: grinding plan");
            if let Some(priced) = row["plan_digest"].as_str() {
                assert_eq!(hex(&plan_digest), priced, "2^{log}: the plan the evidence prices");
            }
            assert!(pin.verifier_setup.is_some(), "verifier-setup pin for 2^{log}");
        }
    }
}
