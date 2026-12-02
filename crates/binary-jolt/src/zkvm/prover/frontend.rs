//! The Jolt frontend in J13.2's order, from the committed slots to one bit claim per slot. The caller
//! ([`super::e2e`]) absorbs the statement, the precommitments and the trace commitment first, and runs the openings
//! after.
//!
//! The stages exchange claims through the [`Pool`] (production order, tagged by stage). [`stages!`] fixes the order
//! once, for the prover and the verifier. The pool must hold no virtual or address claim after Shout.
//!
//! **The M lane** (J13.1, J13.2). With an M table (ℓ ≠ `NO_TABLE`, [`has_m_lane`]) the M block runs on a transcript
//! instance of its own. The frontend's first step, the fork, labels the main transcript and squeezes σ_M; the lane
//! transcript starts from σ_M (`jt::m_lane_prover`), runs the M block unchanged, labels itself and squeezes its digest
//! δ_M. The join, after DL-A, labels the main transcript and sends δ_M on it; the verifier compares it with its own
//! lane's and requires the lane NARG consumed exactly. The M block reads only G's planes and the M witness and takes
//! only its own claims, and no stage from Spartan to DL-A takes a claim of its segments, so the lane runs beside them:
//! - [`Schedule::Concurrent`]: the lane runs from the fork on the lane's pool ([`workers::m_lane`]), and its pool is
//!   spliced into the main pool at the join ([`Pool::splice`]);
//! - [`Schedule::Inline`]: the lane runs on the calling thread at the M block's serial place (after the shift and load
//!   Routers), from the σ_M the fork saved, and pushes into the main pool.
//!
//! Both give the same bytes and the same pool at Mosaic's intake. The concurrent schedule falls back to the inline one
//! when its pool or its thread cannot be had, or when the caller is one of the lane pool's own workers (the lane would
//! wait behind it). Without an M table nothing of this happens, and neither the schedule nor the lane's pool is looked
//! at: the M stage checks Spartan's mcov claim at its place on the main transcript, and the bytes are those of the
//! serial order.

use super::params::ProofParams;
use super::stage::{
    definition_layers, memory_address_trees, mosaic, multiplication, next, ram, register, register_address_trees, routers,
    shout, spartan,
};
use super::types::{tag, Pool, PublicJ, WitnessJ};
use super::{ProverJ, VerifierJ};
use crate::pcs::BitClaim;
use crate::protocol::{jt, Error, Labeled, ProverTr, Result, K};
use crate::runtime::{measure, workers};
use crate::subprotocols::mtable::NO_TABLE;

/// The stages before Mosaic, in transcript order: `$stage!(name, prover, verifier [, release witness.columns])`, and
/// the M lane's three steps `$lane!(fork)`, `$lane!(mblock)` (the M block's serial place) and `$lane!(join)`. The
/// prover measures each stage under `frontend.<name>` and then releases the named witness columns, which no later stage
/// reads (the lane reads none of them).
macro_rules! stages {
    ($stage:ident, $lane:ident) => {
        $lane!(fork);
        $stage!("spartan", spartan::prove, spartan::verify);
        $stage!("next", next::prove, next::verify);
        $stage!("routers_shift_load", routers::prove_shift_load, routers::verify_shift_load);
        $lane!(mblock);
        $stage!("routers_store", routers::prove_store, routers::verify_store, release cpu.trace.release_routers);
        $stage!("ram", ram::prove, ram::verify);
        $stage!("trees_a", memory_address_trees::prove, memory_address_trees::verify);
        $stage!("dl_a", definition_layers::prove_memory, definition_layers::verify_memory);
        $lane!(join);
        $stage!("dl_b", definition_layers::prove_operands, definition_layers::verify_operands);
        $stage!("register", register::prove, register::verify, release cpu.trace.release_registers);
        $stage!("trees_b", register_address_trees::prove, register_address_trees::verify);
        $stage!(
            "dl_c",
            definition_layers::prove_registers_and_control,
            definition_layers::verify_registers_and_control
        );
        // Mosaic and the openings read G and the slots' carriers, not the CPU planes.
        $stage!("shout", shout::prove, shout::verify, release cpu.release);
    };
}

/// Whether a proof of `params` has an M lane: iff ℓ ≠ `NO_TABLE`, i.e. iff it has an M table and the M block runs.
pub fn has_m_lane(params: &ProofParams) -> bool {
    params.l != NO_TABLE
}

/// Where the M lane runs. The bytes and the pool at Mosaic's intake do not depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// On the calling thread at the M block's serial place, pushing into the main pool.
    Inline,
    /// From the fork, on the lane's pool beside the main chain; its pool is spliced in at the join.
    Concurrent,
}

/// The prover runs a lane inline when max(ℓ, ℓ′) is below this (its M block is too small to hide).
pub const INLINE_BELOW: usize = 12;

impl Schedule {
    /// `MAGNETAR_M_LANE` (`inline` or `concurrent`) forces a schedule on prover and verifier; unset or another value,
    /// `None` (another value is ignored, with a note on stderr the first time).
    fn forced() -> Option<Schedule> {
        let name = std::env::var("MAGNETAR_M_LANE").ok();
        let schedule = Self::named(name.as_deref());
        if let (Some(name), None) = (&name, schedule) {
            static NOTED: std::sync::Once = std::sync::Once::new();
            NOTED.call_once(|| eprintln!("MAGNETAR_M_LANE={name:?} is neither inline nor concurrent: ignored"));
        }
        schedule
    }

    fn named(name: Option<&str>) -> Option<Schedule> {
        match name? {
            "inline" => Some(Schedule::Inline),
            "concurrent" => Some(Schedule::Concurrent),
            _ => None,
        }
    }

    /// The prover's schedule: the forced one, else inline when max(ℓ, ℓ′) < [`INLINE_BELOW`], else concurrent.
    pub fn prover(params: &ProofParams) -> Schedule {
        Self::forced().unwrap_or(if params.l.max(params.lp) < INLINE_BELOW { Schedule::Inline } else { Schedule::Concurrent })
    }

    /// The verifier's schedule: the forced one, else concurrent.
    pub fn verifier() -> Schedule {
        Self::forced().unwrap_or(Schedule::Concurrent)
    }
}

/// The frontend's proof: one bit claim per slot, in layout order, and the M lane's NARG string when the parameter set
/// has one ([`has_m_lane`]); the main transcript holds the rest.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontendProof {
    pub claims: Vec<BitClaim>,
    pub m_lane: Option<Vec<u8>>,
}

/// The Jolt prover: every stage, then Mosaic and the per-slot Mosaics.
pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<FrontendProof> {
    let (pool, m_lane) = prove_before_mosaic(tr, pub_, wit)?;
    let m = measure::scope("frontend.mosaic", tr.narg_len());
    let claims = mosaic::prove(tr, pub_, wit, pool)?;
    m.end(tr.narg_len());
    Ok(FrontendProof { claims, m_lane })
}

/// [`prove`] up to Mosaic: every stage before it, the pool Mosaic takes, and the M lane's NARG string. The end-to-end
/// prover ([`super::e2e`]) runs Mosaic itself, alongside the PCS backends' preparations
/// (`crate::pcs::Pcs::prepare_open`).
pub fn prove_before_mosaic<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<(Pool, Option<Vec<u8>>)> {
    let schedule = if has_m_lane(pub_.params) { Schedule::prover(pub_.params) } else { Schedule::Inline };
    prove_scheduled(tr, pub_, wit, schedule, workers::m_lane, None)
}

/// The lane's pool under `schedule`: in the concurrent schedule `pool`'s (asked for only then), unless it has none or
/// the calling thread is one of its workers; else none, and the lane runs inline.
fn concurrent_pool<'p>(
    schedule: Schedule,
    pool: Option<impl FnOnce() -> Option<&'p rayon::ThreadPool>>,
) -> Option<&'p rayon::ThreadPool> {
    if schedule != Schedule::Concurrent {
        return None;
    }
    pool?().filter(|lanes| lanes.current_thread_index().is_none())
}

/// The M lane's proof: its NARG string, δ_M, and its pool when it did not push into the main one.
struct LaneProof {
    narg: Vec<u8>,
    digest: Vec<K>,
    pool: Option<Pool>,
}

/// The M lane from σ_M: the M block on the lane transcript, into `main` (the inline schedule) or a pool of its own,
/// then the digest label and δ_M. The M block takes and drops its read guard on the CPU planes itself.
fn prove_lane(seed: &[u8; 64], pub_: &PublicJ, wit: &WitnessJ, main: Option<&mut Pool>) -> Result<LaneProof> {
    let mut lane = jt::m_lane_prover(seed);
    let mut own = Pool::default();
    let concurrent = main.is_none();
    let pool = main.unwrap_or(&mut own);
    let m = measure::scope("frontend.mblock", Some(lane.narg().len()));
    multiplication::prove(&mut lane, pub_, wit, pool)?;
    m.end(Some(lane.narg().len()));
    lane.label(jt::M_LANE_DIGEST);
    let digest = lane.challenges(jt::M_LANE_ELEMENTS);
    Ok(LaneProof { narg: lane.narg().to_vec(), digest, pool: concurrent.then_some(own) })
}

/// [`prove_before_mosaic`] under `schedule`, the concurrent lane on `lane_pool`'s pool ([`concurrent_pool`]). With
/// `until` (tests), returns the main pool at that stage's intake (`"join"`: the join's) instead.
pub(crate) fn prove_scheduled<'p, P: ProverJ>(
    tr: &mut P,
    pub_: &PublicJ,
    wit: &WitnessJ,
    schedule: Schedule,
    lane_pool: impl FnOnce() -> Option<&'p rayon::ThreadPool>,
    until: Option<&'static str>,
) -> Result<(Pool, Option<Vec<u8>>)> {
    let lane = has_m_lane(pub_.params);
    let depth = measure::depth();
    let mut lane_pool = Some(lane_pool);
    std::thread::scope(|scope| {
        let mut pool = Pool::default();
        let mut seed: Option<[u8; 64]> = None;
        let mut running = None;
        let mut inline: Option<LaneProof> = None;
        let mut narg: Option<Vec<u8>> = None;
        macro_rules! prove_stage {
            ($name:literal, $prove:path, $verify:path $(, release $($column:ident).+)?) => {{
                if until == Some($name) {
                    return Ok((pool, None));
                }
                let m = measure::scope(concat!("frontend.", $name), tr.narg_len());
                $prove(tr, pub_, wit, &mut pool)?;
                m.end(tr.narg_len());
                $(wit.$($column).+();)?
            }};
        }
        macro_rules! prove_lane {
            (fork) => {
                if lane {
                    tr.label(jt::M_LANE_FORK);
                    let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
                    #[cfg(all(test, feature = "pcs-whir"))]
                    seeds::record(sigma);
                    running = concurrent_pool(schedule, lane_pool.take()).and_then(|lanes| {
                        let run = move || {
                            lanes.install(|| measure::with_depth(depth, || prove_lane(&sigma, pub_, wit, None)))
                        };
                        spawn_lane(scope, run).ok()
                    });
                    if running.is_none() {
                        seed = Some(sigma);
                    }
                }
            };
            (mblock) => {
                if !lane {
                    // No M table: the M stage checks Spartan's mcov claim at its serial place.
                    prove_stage!("mblock", multiplication::prove, multiplication::verify);
                } else if let Some(sigma) = seed.take() {
                    inline = Some(prove_lane(&sigma, pub_, wit, Some(&mut pool))?);
                }
            };
            (join) => {
                if lane {
                    if until == Some("join") {
                        return Ok((pool, None));
                    }
                    let m = measure::scope("frontend.join", tr.narg_len());
                    tr.label(jt::M_LANE_JOIN);
                    let out = match running.take() {
                        Some(handle) => handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                        None => inline.take().expect("the inline schedule ran the lane at the M block's place"),
                    };
                    tr.send(&out.digest);
                    if let Some(own) = out.pool {
                        pool.splice(tag::MBLOCK, own)?;
                    }
                    narg = Some(out.narg);
                    m.end(tr.narg_len());
                }
            };
        }
        stages!(prove_stage, prove_lane);
        Ok((pool, narg))
    })
}

/// The Jolt verifier, the mirror of [`prove`]: `m_lane` is the lane's NARG string, given exactly when the parameter set
/// has an M lane ([`has_m_lane`]; otherwise `Error::Decode`), and consumed exactly.
pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, m_lane: Option<&[u8]>) -> Result<Vec<BitClaim>> {
    verify_lane_section(tr, pub_, m_lane, verifier_schedule(pub_), workers::m_lane)
}

/// The verifier's schedule for `pub_`: [`Schedule::verifier`] with an M lane; without one the schedule is moot.
fn verifier_schedule(pub_: &PublicJ) -> Schedule {
    if has_m_lane(pub_.params) {
        Schedule::verifier()
    } else {
        Schedule::Inline
    }
}

/// [`verify`] under `schedule`, the concurrent lane on `lane_pool`'s pool ([`concurrent_pool`]).
pub(crate) fn verify_lane_section<'p, V: VerifierJ>(
    tr: &mut V,
    pub_: &PublicJ,
    m_lane: Option<&[u8]>,
    schedule: Schedule,
    lane_pool: impl FnOnce() -> Option<&'p rayon::ThreadPool>,
) -> Result<Vec<BitClaim>> {
    if m_lane.is_some() != has_m_lane(pub_.params) {
        return Err(Error::Decode("an M lane section exactly with an M table"));
    }
    let lane = m_lane.unwrap_or_default();
    let (claims, _) = verify_scheduled(tr, pub_, |seed| jt::m_lane_verifier(seed, lane), |lane| lane.finish(), schedule, lane_pool)?;
    Ok(claims)
}

/// [`verify`] with the lane's transcript made by `open` from σ_M, on the calling thread, and finished by `close` right
/// after δ_M (on the lane's thread in the concurrent schedule), so `close`'s error rejects at the join, before DL-B.
/// Returns the slot claims and `close`'s result (none without a lane). The census records both transcripts through it
/// (`testkit::census`).
#[cfg(any(test, feature = "testkit"))]
pub(crate) fn verify_with<V, L, R>(
    tr: &mut V,
    pub_: &PublicJ,
    open: impl FnOnce(&[u8; 64]) -> L,
    close: impl FnOnce(L) -> Result<R> + Send,
) -> Result<(Vec<BitClaim>, Option<R>)>
where
    V: VerifierJ,
    L: VerifierJ + Send,
    R: Send,
{
    verify_scheduled(tr, pub_, open, close, verifier_schedule(pub_), workers::m_lane)
}

/// The lane's verifier: the M block, the digest label and δ_M, then `close`.
fn verify_lane<L: VerifierJ, R>(
    mut lane: L,
    pub_: &PublicJ,
    pool: &mut Pool,
    close: impl FnOnce(L) -> Result<R>,
) -> Result<(Vec<K>, R)> {
    multiplication::verify(&mut lane, pub_, pool)?;
    lane.label(jt::M_LANE_DIGEST);
    let digest = lane.challenges(jt::M_LANE_ELEMENTS);
    Ok((digest, close(lane)?))
}

/// [`verify_with`] under `schedule`, the concurrent lane on `lane_pool`'s pool ([`concurrent_pool`]). A panic on the
/// concurrent lane's thread rejects at the join (`Error::Reject`); the prover re-raises its lane's.
pub(crate) fn verify_scheduled<'p, V, L, R>(
    tr: &mut V,
    pub_: &PublicJ,
    open: impl FnOnce(&[u8; 64]) -> L,
    close: impl FnOnce(L) -> Result<R> + Send,
    schedule: Schedule,
    lane_pool: impl FnOnce() -> Option<&'p rayon::ThreadPool>,
) -> Result<(Vec<BitClaim>, Option<R>)>
where
    V: VerifierJ,
    L: VerifierJ + Send,
    R: Send,
{
    let lane = has_m_lane(pub_.params);
    let mut lane_pool = Some(lane_pool);
    // The fork hands the lane's transcript and `close` to the lane's thread here, and takes them back when that thread
    // cannot be spawned.
    let handoff = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        let mut pool = Pool::default();
        let (mut open, mut close) = (Some(open), Some(close));
        let mut parked: Option<L> = None;
        let mut running = None;
        let mut inline: Option<(Vec<K>, R)> = None;
        let mut closed: Option<R> = None;
        macro_rules! verify_stage {
            ($name:literal, $prove:path, $verify:path $(, release $($column:ident).+)?) => {
                $verify(tr, pub_, &mut pool)?;
            };
        }
        macro_rules! verify_lane {
            (fork) => {
                if lane {
                    tr.label(jt::M_LANE_FORK);
                    let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
                    parked = Some((open.take().expect("one fork"))(&sigma));
                    if let Some(lanes) = concurrent_pool(schedule, lane_pool.take()) {
                        *lock(&handoff) = parked.take().zip(close.take());
                        let handoff = &handoff;
                        // A panic on the lane's thread is caught there (the thread always ends cleanly, joined or not)
                        // and rejects at the join.
                        let run = move || {
                            let (transcript, close) = lock(handoff).take().expect("the fork's transcript");
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                lanes.install(move || {
                                    let mut own = Pool::default();
                                    let (digest, closed) = verify_lane(transcript, pub_, &mut own, close)?;
                                    Ok::<_, Error>((own, digest, closed))
                                })
                            }))
                            .unwrap_or(Err(Error::Reject(LANE_PANICKED)))
                        };
                        match spawn_lane(scope, run) {
                            Ok(handle) => running = Some(handle),
                            Err(_) => {
                                let (transcript, back) = lock(handoff).take().expect("the fork's transcript");
                                (parked, close) = (Some(transcript), Some(back));
                            }
                        }
                    }
                }
            };
            (mblock) => {
                if !lane {
                    verify_stage!("mblock", multiplication::prove, multiplication::verify);
                } else if let Some(transcript) = parked.take() {
                    inline = Some(verify_lane(transcript, pub_, &mut pool, close.take().expect("one lane"))?);
                }
            };
            (join) => {
                if lane {
                    tr.label(jt::M_LANE_JOIN);
                    let sent = tr.recv(jt::M_LANE_ELEMENTS)?;
                    let (digest, result) = match running.take() {
                        Some(handle) => {
                            let (own, digest, result) = handle.join().unwrap_or(Err(Error::Reject(LANE_PANICKED)))?;
                            pool.splice(tag::MBLOCK, own)?;
                            (digest, result)
                        }
                        None => inline.take().expect("the inline schedule verified the lane at the M block's place"),
                    };
                    if sent != digest {
                        return Err(Error::Reject("the M lane's digest"));
                    }
                    closed = Some(result);
                }
            };
        }
        stages!(verify_stage, verify_lane);
        Ok((mosaic::verify(tr, pub_, pool)?, closed))
    })
}

/// The verifier's rejection when its concurrent lane panicked.
const LANE_PANICKED: &str = "the M lane's verifier panicked";

/// Spawns the lane's scoped thread; an error when the OS refuses it (and, in tests, when [`spawn_seam`] says so).
fn spawn_lane<'scope, T: Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    run: impl FnOnce() -> T + Send + 'scope,
) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, T>> {
    #[cfg(all(test, feature = "pcs-whir"))]
    if spawn_seam::take() {
        return Err(std::io::Error::other("the test seam refused the M lane's thread"));
    }
    std::thread::Builder::new().spawn_scoped(scope, run)
}

/// Test support: makes this thread's next lane spawn fail.
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) mod spawn_seam {
    use std::cell::Cell;

    thread_local! {
        static FAIL_NEXT: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn fail_next() {
        FAIL_NEXT.with(|f| f.set(true));
    }

    pub(crate) fn take() -> bool {
        FAIL_NEXT.with(Cell::take)
    }
}

/// The value behind `slot`'s lock (a poisoned lock still holds it).
fn lock<T>(slot: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    slot.lock().unwrap_or_else(|e| e.into_inner())
}

/// Test support: every σ_M the prover's fork squeezed in this process (read by the WHIR-built tests).
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) mod seeds {
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<[u8; 64]>> = Mutex::new(Vec::new());

    pub(crate) fn record(seed: [u8; 64]) {
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).push(seed);
    }

    /// Whether the prover's fork squeezed `seed`.
    pub(crate) fn seen(seed: &[u8; 64]) -> bool {
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).contains(seed)
    }
}

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;
    use crate::protocol::Claim;
    use crate::zkvm::prover::inputs::ProverInputs;
    use crate::zkvm::prover::sites::{self, Case};
    use crate::zkvm::prover::testkit::census::{self, Plan};
    use crate::zkvm::rom::MOP_ALL;
    use crate::zkvm::statement::statement_digest;
    use std::sync::OnceLock;

    /// The pinned census case of (shape, n, P, ℓ, ℓ′), 0 for no table (`tests/fixtures/ledger-pin`).
    fn case(shape: &str, n: usize, ops: u16, l: usize, lp: usize) -> &'static Case {
        static CASES: OnceLock<Vec<Case>> = OnceLock::new();
        let cases = CASES.get_or_init(|| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ledger-pin/ledger-jolt-census.json");
            sites::CensusData::parse(&std::fs::read_to_string(path).expect("the pinned census")).expect("the census data").cases
        });
        let mut it = cases.iter().filter(|c| (c.shape.as_str(), c.n, c.ops(), c.l, c.lp) == (shape, n, ops, l, lp));
        let c = it.next().unwrap_or_else(|| panic!("no census case {shape} n = {n} P = {ops:#06x} l = {l} l' = {lp}"));
        assert!(it.next().is_none(), "two census cases {shape} n = {n} P = {ops:#06x} l = {l} l' = {lp}");
        c
    }

    fn parts(plan: &Plan) -> ProverInputs {
        census::parts::<crate::pcs::hash::DefaultHash>(plan).unwrap_or_else(|e| panic!("{plan:?}: {e}"))
    }

    /// A full-set case without a pair table: the census' small case at n = 17 (P = all 13 operations, ℓ = 11).
    fn full_set() -> ProverInputs {
        parts(&Plan::of(case("small", 17, MOP_ALL, 11, 0)))
    }

    /// Design C at n = 17: the census' full-set design-C case (ℓ′ = 9, so the row merge runs) with n = 17's single
    /// table (ℓ = ℓ_g = 11).
    fn design_c() -> ProverInputs {
        let plan = Plan::of(case("point1", 20, MOP_ALL, 14, 9));
        parts(&Plan { n: 17, l: 11, l_g: 11, singles: 3 << 9, ..plan })
    }

    /// The census' small case at n = 17 without an M table (P = 0).
    fn no_table() -> ProverInputs {
        parts(&Plan::of(case("small", 17, 0, 0, 0)))
    }

    /// The frontend's transcript instance (a placeholder statement digest, as the census's).
    fn digest(parts: &ProverInputs) -> [u8; 32] {
        statement_digest(&[0; 32], &[0; 32], &parts.statement)
    }

    /// The frontend up to Mosaic's intake (or `until`'s) under `schedule`: the main NARG, the lane NARG and the pool.
    fn prove_until(
        parts: &ProverInputs,
        digest: &[u8; 32],
        schedule: Schedule,
        lanes: &rayon::ThreadPool,
        until: Option<&'static str>,
    ) -> (Vec<u8>, Option<Vec<u8>>, Pool) {
        let mut tr = jt::prover(digest);
        let (pool, lane) = prove_scheduled(&mut tr, &parts.public(), &parts.witness(), schedule, || Some(lanes), until).expect("the frontend proves");
        (tr.narg().to_vec(), lane, pool)
    }

    /// A whole frontend proof under `schedule`.
    struct Proof {
        main: Vec<u8>,
        lane: Option<Vec<u8>>,
        claims: Vec<BitClaim>,
    }

    fn prove_all(parts: &ProverInputs, digest: &[u8; 32], schedule: Schedule, lanes: &rayon::ThreadPool) -> Proof {
        let (public, witness) = (parts.public(), parts.witness());
        let mut tr = jt::prover(digest);
        let (pool, lane) = prove_scheduled(&mut tr, &public, &witness, schedule, || Some(lanes), None).expect("the frontend proves");
        let claims = mosaic::prove(&mut tr, &public, &witness, pool).expect("Mosaic proves");
        Proof { main: tr.narg().to_vec(), lane, claims }
    }

    /// The frontend verifier under `schedule`, with exact EOF on the main NARG.
    fn verify_as(
        parts: &ProverInputs,
        digest: &[u8; 32],
        main: &[u8],
        lane: Option<&[u8]>,
        schedule: Schedule,
        lanes: &rayon::ThreadPool,
    ) -> Result<Vec<BitClaim>> {
        let mut v = jt::verifier(digest, main);
        let claims = verify_lane_section(&mut v, &parts.public(), lane, schedule, || Some(lanes))?;
        v.finish()?;
        Ok(claims)
    }

    /// The M lane's pool.
    fn lanes() -> &'static rayon::ThreadPool {
        workers::m_lane().expect("the M lane's pool")
    }

    /// The pool entries the M block produced.
    fn m_entries(list: &[(&'static str, Claim)]) -> Vec<(&'static str, Claim)> {
        list.iter().filter(|(t, _)| *t == tag::MBLOCK).cloned().collect()
    }

    /// Spec test 1, and 5 on the honest proof: the inline and the concurrent schedule give the same main and lane NARGs
    /// and the same pool at Mosaic's intake, entry for entry, and both verifier schedules accept the proof with the same
    /// slot claims.
    fn schedules_agree(parts: &ProverInputs, what: &str) {
        assert!(has_m_lane(&parts.params), "{what}: an M table");
        let (d, lanes) = (digest(parts), lanes());
        let inline = prove_until(parts, &d, Schedule::Inline, lanes, None);
        let concurrent = prove_until(parts, &d, Schedule::Concurrent, lanes, None);
        assert!(inline.1.as_ref().is_some_and(|l| !l.is_empty()), "{what}: a lane NARG");
        assert!(inline.0 == concurrent.0, "{what}: the main NARGs differ");
        assert!(inline.1 == concurrent.1, "{what}: the lane NARGs differ");
        assert!(inline.2 == concurrent.2, "{what}: the pools at Mosaic's intake differ");
        let proof = prove_all(parts, &d, Schedule::Concurrent, lanes);
        assert!(proof.main.starts_with(&inline.0) && proof.lane == inline.1);
        for schedule in [Schedule::Inline, Schedule::Concurrent] {
            let claims = verify_as(parts, &d, &proof.main, proof.lane.as_deref(), schedule, lanes)
                .unwrap_or_else(|e| panic!("{what}: the {schedule:?} verifier rejects the honest proof: {e:?}"));
            assert!(claims == proof.claims, "{what}: the {schedule:?} verifier's slot claims");
        }
        // The census' entry: `close` runs once, on the finished lane transcript, and its result comes back.
        let lane = proof.lane.as_deref().unwrap();
        let mut v = jt::verifier(&d, &proof.main);
        let (claims, closed) = verify_with(&mut v, &parts.public(), |seed| jt::m_lane_verifier(seed, lane), |l| l.finish().map(|()| 7)).unwrap();
        v.finish().unwrap();
        assert!(claims == proof.claims && closed == Some(7));
        eprintln!(
            "M lane {what}: main NARG {} bytes, lane NARG {} bytes, {} committed claims at Mosaic, the same under both schedules",
            proof.main.len(),
            proof.lane.as_ref().map_or(0, Vec::len),
            inline.2.committed().len()
        );
    }

    #[test]
    fn schedules_agree_on_the_full_set() {
        schedules_agree(&full_set(), "full set n = 17");
    }

    #[test]
    fn schedules_agree_on_design_c() {
        schedules_agree(&design_c(), "design C n = 17");
    }

    /// Spec test 2: in the inline schedule, the main pool at DL-B's intake still holds every claim the lane pushed, in
    /// its order (no stage between the fork and the join took one), and splicing the lane's own pool into the concurrent
    /// schedule's pool at the join gives that pool. The lane's σ_M is the main transcript's first squeeze after the
    /// fork's label, and it is the σ_M the prover's fork squeezed.
    fn no_stage_before_the_join_takes_an_m_claim(parts: &ProverInputs, what: &str) {
        let d = digest(parts);
        let mut tr = jt::prover(&d);
        tr.label(jt::M_LANE_FORK);
        let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
        let own = prove_lane(&sigma, &parts.public(), &parts.witness(), None).expect("the lane proves").pool.expect("the lane's own pool");
        assert!(!own.committed().is_empty() && !own.virtual_claims().is_empty(), "{what}: the M block's claims");
        let (_, _, at_dl_b) = prove_until(parts, &d, Schedule::Inline, lanes(), Some("dl_b"));
        assert!(seeds::seen(&sigma), "{what}: the prover's fork squeezed another σ_M");
        assert!(m_entries(at_dl_b.committed()) == own.committed(), "{what}: committed M claims at DL-B's intake");
        assert!(m_entries(at_dl_b.virtual_claims()) == own.virtual_claims(), "{what}: virtual M claims at DL-B's intake");
        let (_, _, mut at_join) = prove_until(parts, &d, Schedule::Concurrent, lanes(), Some("join"));
        assert!(m_entries(at_join.committed()).is_empty() && m_entries(at_join.virtual_claims()).is_empty());
        at_join.splice(tag::MBLOCK, own).expect("the lane's pool splices");
        assert!(at_join == at_dl_b, "{what}: the spliced pool is the inline schedule's at DL-B's intake");
    }

    #[test]
    fn no_stage_before_the_join_takes_an_m_claim_on_the_full_set() {
        no_stage_before_the_join_takes_an_m_claim(&full_set(), "full set n = 17");
    }

    #[test]
    fn no_stage_before_the_join_takes_an_m_claim_on_design_c() {
        no_stage_before_the_join_takes_an_m_claim(&design_c(), "design C n = 17");
    }

    /// Spec test 3 at the frontend: without an M table there is no lane, the schedules are moot (the same bytes), and
    /// a lane section is refused. The bytes against the base revision: `i1_02_per_role_mixed_statement_known_answer`
    /// (a P = 0 program) and the corpus' P = 0 entries.
    #[test]
    fn no_m_table_no_lane() {
        let parts = no_table();
        assert!(!has_m_lane(&parts.params));
        let (d, lanes) = (digest(&parts), lanes());
        let proof = prove_all(&parts, &d, Schedule::Concurrent, lanes);
        assert!(proof.lane.is_none());
        assert!(prove_all(&parts, &d, Schedule::Inline, lanes).main == proof.main);
        let (mut v, mut opened) = (jt::verifier(&d, &proof.main), false);
        let open = |seed: &[u8; 64]| {
            opened = true;
            jt::m_lane_verifier(seed, &[])
        };
        let (claims, closed) = verify_with(&mut v, &parts.public(), open, |_| Ok(())).unwrap();
        assert!(claims == proof.claims && closed.is_none() && !opened, "no lane opened or closed");
        for schedule in [Schedule::Inline, Schedule::Concurrent] {
            assert!(verify_as(&parts, &d, &proof.main, None, schedule, lanes).expect("the proof verifies") == proof.claims);
            assert_eq!(
                verify_as(&parts, &d, &proof.main, Some(&[]), schedule, lanes).err(),
                Some(Error::Decode("an M lane section exactly with an M table"))
            );
        }
    }

    /// Spec tests 5 and 6 at the frontend: each rejection, under both verifier schedules, with the same error. δ_M is
    /// the main NARG's last 4 elements before DL-B. Another proof of the same statement is the frontend on a transcript
    /// with another commitment before it (so another σ_M).
    #[test]
    fn lane_rejections_agree_across_verifier_schedules() {
        let parts = full_set();
        let (d, lanes) = (digest(&parts), lanes());
        let proof = prove_all(&parts, &d, Schedule::Concurrent, lanes);
        let lane = proof.lane.clone().expect("a lane");
        let (before_dl_b, _, _) = prove_until(&parts, &d, Schedule::Concurrent, lanes, Some("dl_b"));
        assert!(proof.main.starts_with(&before_dl_b));
        let mut flipped = proof.main.clone();
        flipped[before_dl_b.len() - 16 * jt::M_LANE_ELEMENTS] ^= 1;
        let other = prove_all(&parts, &statement_digest(&[1; 32], &[0; 32], &parts.statement), Schedule::Concurrent, lanes).lane.expect("a lane");
        assert!(other != lane, "another proof's lane NARG");
        let digest_error = Some(Error::Reject("the M lane's digest"));
        let cases = [
            ("δ′_M flipped by one bit", flipped, Some(lane.clone()), digest_error),
            ("a byte appended to the lane NARG", proof.main.clone(), Some([&lane[..], &[0]].concat()), Some(Error::Decode("trailing bytes"))),
            ("a byte removed from the lane NARG", proof.main.clone(), Some(lane[..lane.len() - 1].to_vec()), None),
            ("the lane NARG of another proof of the same statement", proof.main.clone(), Some(other), None),
            ("no lane NARG with an M table", proof.main.clone(), None, Some(Error::Decode("an M lane section exactly with an M table"))),
        ];
        for (what, main, lane, want) in cases {
            let inline = verify_as(&parts, &d, &main, lane.as_deref(), Schedule::Inline, lanes).err();
            let concurrent = verify_as(&parts, &d, &main, lane.as_deref(), Schedule::Concurrent, lanes).err();
            assert!(inline.is_some(), "{what}: accepted");
            assert_eq!(inline, concurrent, "{what}: the verifier schedules disagree");
            if want.is_some() {
                assert_eq!(inline, want, "{what}");
            }
            eprintln!("M lane: {what}: rejected under both schedules: {inline:?}");
        }
    }

    /// Spec test 9: a one-thread lane pool proves and verifies beside a one-thread main pool (the join blocks the main
    /// pool's only worker; the lane queues nothing to it), with the bytes of the default pools.
    #[test]
    fn a_one_thread_lane_proves_and_verifies() {
        let parts = full_set();
        let d = digest(&parts);
        let one = |name: &'static str| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .stack_size(workers::WORKER_STACK_BYTES)
                .thread_name(move |i| format!("{name}-{i}"))
                .build()
                .unwrap()
        };
        let (main, lane) = (one("one-main"), one("one-lane"));
        let proof = main.install(|| prove_all(&parts, &d, Schedule::Concurrent, &lane));
        let reference = prove_all(&parts, &d, Schedule::Inline, lanes());
        assert!(proof.main == reference.main && proof.lane == reference.lane && proof.claims == reference.claims);
        let claims = main
            .install(|| verify_as(&parts, &d, &proof.main, proof.lane.as_deref(), Schedule::Concurrent, &lane))
            .expect("the one-thread lane verifies");
        assert!(claims == proof.claims);
    }

    /// The concurrent schedule without its pool runs the lane inline, with the inline schedule's bytes, pool and slot
    /// claims, on prover and verifier: when the pool cannot be had, and when the caller is the lane pool's own (here
    /// only) worker, which would otherwise wait for itself.
    #[test]
    fn the_concurrent_schedule_falls_back_to_inline() {
        let parts = full_set();
        let (d, public, witness) = (digest(&parts), parts.public(), parts.witness());
        let reference = prove_all(&parts, &d, Schedule::Inline, lanes());
        let mut tr = jt::prover(&d);
        let (pool, lane) = prove_scheduled(&mut tr, &public, &witness, Schedule::Concurrent, || None, None).expect("the frontend proves");
        let claims = mosaic::prove(&mut tr, &public, &witness, pool).expect("Mosaic proves");
        assert!(tr.narg() == &reference.main[..] && lane == reference.lane && claims == reference.claims, "without a pool");
        let mut v = jt::verifier(&d, &reference.main);
        let verified = verify_lane_section(&mut v, &public, reference.lane.as_deref(), Schedule::Concurrent, || None).expect("the frontend verifies");
        v.finish().expect("the verifier reads the whole NARG");
        assert!(verified == reference.claims, "without a pool: the slot claims");
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).stack_size(workers::WORKER_STACK_BYTES).build().unwrap();
        let proof = one.install(|| prove_all(&parts, &d, Schedule::Concurrent, &one));
        assert!(proof.main == reference.main && proof.lane == reference.lane && proof.claims == reference.claims, "on the lane's worker");
        let claims = one
            .install(|| verify_as(&parts, &d, &proof.main, proof.lane.as_deref(), Schedule::Concurrent, &one))
            .expect("the frontend verifies on the lane's worker");
        assert!(claims == reference.claims, "on the lane's worker: the slot claims");
    }

    /// The public entry points ask for the lane's pool only for a proof with an M table under the concurrent schedule:
    /// never without an M table.
    #[test]
    fn only_a_concurrent_lane_asks_for_the_lane_pool() {
        for (parts, what) in [(no_table(), "no M table"), (full_set(), "full set n = 17")] {
            let (d, public, witness) = (digest(&parts), parts.public(), parts.witness());
            let lane = has_m_lane(&parts.params);
            let asks = |schedule: Schedule| usize::from(lane && schedule == Schedule::Concurrent);
            let before = workers::requests::count();
            let mut tr = jt::prover(&d);
            let proof = prove(&mut tr, &public, &witness).expect("the frontend proves");
            assert_eq!(workers::requests::count() - before, asks(Schedule::prover(&parts.params)), "{what}: the prover");
            let before = workers::requests::count();
            let mut v = jt::verifier(&d, tr.narg());
            assert!(verify(&mut v, &public, proof.m_lane.as_deref()).expect("the frontend verifies") == proof.claims);
            v.finish().expect("the verifier reads the whole NARG");
            assert_eq!(workers::requests::count() - before, asks(Schedule::verifier()), "{what}: the verifier");
        }
    }

    /// When the OS refuses the lane's thread (here the test seam), prover and verifier run the lane inline, the
    /// verifier with the transcript and `close` it had handed off taken back: the inline schedule's bytes and claims.
    #[test]
    fn a_refused_lane_thread_runs_inline() {
        let parts = full_set();
        let d = digest(&parts);
        let reference = prove_all(&parts, &d, Schedule::Inline, lanes());
        spawn_seam::fail_next();
        let proof = prove_all(&parts, &d, Schedule::Concurrent, lanes());
        assert!(!spawn_seam::take(), "the prover's fork did not try to spawn");
        assert!(proof.main == reference.main && proof.lane == reference.lane && proof.claims == reference.claims, "the prover");
        let lane = reference.lane.as_deref().expect("a lane");
        let mut v = jt::verifier(&d, &reference.main);
        spawn_seam::fail_next();
        let (claims, closed) = verify_scheduled(
            &mut v,
            &parts.public(),
            |seed| jt::m_lane_verifier(seed, lane),
            |l| l.finish().map(|()| 7),
            Schedule::Concurrent,
            || Some(lanes()),
        )
        .expect("the verifier accepts");
        assert!(!spawn_seam::take(), "the verifier's fork did not try to spawn");
        v.finish().expect("the verifier reads the whole NARG");
        assert!(claims == reference.claims && closed == Some(7), "the verifier");
    }

    /// A panic on the concurrent lane's verifier thread rejects: the verifier returns an error, it does not panic.
    #[test]
    fn a_panicking_lane_verifier_rejects() {
        let parts = full_set();
        let d = digest(&parts);
        let proof = prove_all(&parts, &d, Schedule::Inline, lanes());
        let lane = proof.lane.as_deref().expect("a lane");
        let mut v = jt::verifier(&d, &proof.main);
        let out = verify_scheduled(
            &mut v,
            &parts.public(),
            |seed| jt::m_lane_verifier(seed, lane),
            |_| -> Result<()> { panic!("a lane verifier bug (expected by this test)") },
            Schedule::Concurrent,
            || Some(lanes()),
        );
        assert_eq!(out.err(), Some(Error::Reject(LANE_PANICKED)));
    }

    /// `MAGNETAR_M_LANE` names a schedule; any other value is ignored.
    #[test]
    fn schedule_names() {
        assert_eq!(Schedule::named(Some("inline")), Some(Schedule::Inline));
        assert_eq!(Schedule::named(Some("concurrent")), Some(Schedule::Concurrent));
        for other in [None, Some(""), Some("garbage"), Some("Inline"), Some(" inline")] {
            assert_eq!(Schedule::named(other), None, "{other:?}");
        }
    }

    /// The prover's default schedule: inline below max(ℓ, ℓ′) = 12, else concurrent (unless `MAGNETAR_M_LANE` forces
    /// one); the verifier's: concurrent.
    #[test]
    fn default_schedules() {
        if std::env::var_os("MAGNETAR_M_LANE").is_some() {
            return;
        }
        let base = ProverInputs::stage_fixture(17).params;
        let at = |l: usize, lp: usize| Schedule::prover(&ProofParams { l, lp, ..base });
        assert_eq!(at(8, NO_TABLE), Schedule::Inline);
        assert_eq!(at(11, 9), Schedule::Inline);
        assert_eq!(at(12, NO_TABLE), Schedule::Concurrent);
        assert_eq!(at(8, 15), Schedule::Concurrent);
        assert_eq!(Schedule::verifier(), Schedule::Concurrent);
    }
}
