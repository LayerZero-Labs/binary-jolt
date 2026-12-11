//! The Jolt frontend in J13.2's order, from the committed slots to one bit claim per slot. The caller
//! ([`super::e2e`]) absorbs the statement, the precommitments and the trace commitment first, and runs the openings
//! after.
//!
//! The stages exchange claims through the [`Pool`] (production order, tagged by stage). [`stages!`] fixes the order
//! once, for the prover and the verifier. The pool must hold no virtual or address claim after Shout.
//!
//! A compact Keccak table also has a proof lane. After the commitment, the CPU frontend and the
//! Keccak argument run concurrently by default, using the M lane worker pool for Keccak. Before
//! Mosaic, the prover sends the lane digest
//! and adds its three committed claims. The verifier replays the lane from the same seed.
//!
//! **The M lanes** (J13.1, J13.2). With an M table (ℓ ≠ `NO_TABLE`, [`has_m_lane`]) two parts of the frontend run on
//! transcript instances of their own, in series ([`Lane`]):
//! - **the M lane**: the frontend's first step, the fork, labels the main transcript and squeezes σ_M; the lane
//!   transcript starts from σ_M (`jt::m_lane_prover`), runs the M block unchanged, labels itself and squeezes its digest
//!   δ_M. The join, after DL-A, labels the main transcript and sends δ_M on it. The M block reads only G's planes and
//!   the M witness and takes only its own claims, and no stage from Spartan to DL-A takes a claim of its segments;
//! - **the Trees M lane**: right after DL-B's last site (κ_4), or after e_P with a pair table, the fork labels the main
//!   transcript and squeezes σ_TM; the lane transcript starts from σ_TM (`jt::trees_m_lane_prover`), runs Trees M and
//!   the pair table's tree unchanged on DL-B's weighted address claims ([`TreesMInput`]), labels itself and squeezes
//!   δ_TM. The join, after Shout and before Mosaic's α, labels the main transcript and sends δ_TM on it. The trees read only the M and pair planes and
//!   make only committed claims, which no stage before Mosaic takes.
//!
//! The verifier compares each lane's digest with its own and requires each lane NARG consumed exactly. Each lane runs
//! under its own [`Schedule`]:
//! - [`Schedule::Concurrent`]: the lane runs from its fork on the lanes' pool ([`workers::m_lane`], shared: the M lane
//!   has joined before the Trees M lane forks), and its pool is spliced into the main pool at its join
//!   ([`Pool::splice`]);
//! - [`Schedule::Inline`]: the lane runs at its serial place (the M block on the calling thread after the shift and
//!   load Routers, from the σ_M the fork saved; the trees at the Trees M fork, on the per-core pool
//!   [`workers::cores`]) and pushes into the main pool.
//!
//! Both give the same bytes and the same pool at Mosaic's intake. The concurrent schedule falls back to the inline one
//! when its pool or its thread cannot be had, or when the caller is one of the lanes' pool's own workers (the lane would
//! wait behind it). Without an M table nothing of this happens, and neither schedule nor the lanes' pool is looked at:
//! the M stage checks Spartan's mcov claim at its place on the main transcript, DL-B is the plain broadcast, and the
//! bytes are those of the serial order.

use super::params::ProofParams;
use super::stage::{
    definition_layers, memory_address_trees, mosaic, multiplication, next, ram, register, routers,
    shout, spartan, keccak_lookup,
};
use super::types::{tag, Pool, PublicJ, TreesMInput, WitnessJ};
use super::{ProverJ, VerifierJ};
use crate::pcs::BitClaim;
use crate::protocol::{jt, Error, Labeled, ProverTr, Result, K};
use crate::runtime::{measure, workers};
use crate::subprotocols::mtable::NO_TABLE;

fn has_input_shout(public: &PublicJ) -> bool {
    public.modules.first().is_some_and(|t| t.module == super::modules::Module::KeccakShout)
}

/// The stages before Mosaic, in transcript order: `$stage!(name, prover, verifier [, release witness.columns])`, the M
/// lane's three steps `$lane!(fork)`, `$lane!(mblock)` (the M block's serial place) and `$lane!(join)`, and the Trees M
/// lane's two, `$lane!(trees_m_fork)` (the trees' serial place) and `$lane!(trees_m_join)`. The prover measures each
/// stage under `frontend.<name>` and then releases the named witness columns, which no later stage reads (neither lane
/// reads any of them).
macro_rules! stages {
    ($stage:ident, $lane:ident, $input_shout:expr) => {
        $lane!(fork);
        $lane!(mldsa_fork);
        $stage!("spartan", spartan::prove, spartan::verify);
        $stage!("next", next::prove, next::verify);
        $stage!("routers_shift_load", routers::prove_shift_load, routers::verify_shift_load);
        $lane!(mblock);
        if $input_shout {
            $stage!("routers_store", routers::prove_store, routers::verify_store);
            $stage!("keccak_lookup", keccak_lookup::prove, keccak_lookup::verify, release cpu.trace.release_routers);
        } else {
            $stage!("routers_store", routers::prove_store, routers::verify_store, release cpu.trace.release_routers);
        }
        $stage!("ram", ram::prove, ram::verify);
        $stage!("trees_a", memory_address_trees::prove, memory_address_trees::verify);
        $stage!("dl_a", definition_layers::prove_memory, definition_layers::verify_memory);
        $lane!(join);
        $stage!("dl_b", definition_layers::prove_operands, definition_layers::verify_operands);
        $lane!(trees_m_fork);
        $stage!("register", register::prove, register::verify, release cpu.trace.release_registers);
        $stage!(
            "dl_c",
            definition_layers::prove_registers_and_control,
            definition_layers::verify_registers_and_control
        );
        // Mosaic and the openings read G and the slots' carriers, not the CPU planes.
        $stage!("shout", shout::prove, shout::verify, release cpu.release);
        $lane!(trees_m_join);
        $lane!(mldsa_join);
    };
}

/// The stages the prover runs on the per-core pool ([`workers::install_on_cores`], one worker per physical core); the
/// others run on the prover's pool, one worker per logical CPU. These are bound by memory or by rayon's work stealing:
/// on hosts with two threads per core, a worker on each SMT sibling made them slower (the workers steal and park, and
/// the siblings add no throughput). Spartan, DL-A, the register Twist and DL-C are compute-bound: one worker per core
/// made them slower, most of all on the hosts whose SMT siblings add compute throughput, so they keep the logical CPUs.
/// The openings run on the per-core pool too (`crate::pcs::seam`); the commitment and Mosaic stay on the prover's pool.
/// A concurrent lane runs on the lanes' pool; inline, the M block runs on the prover's pool and Trees M on the per-core
/// pool (`crate::runtime::workers` says why). A step moved off the calling thread keeps that thread's settings
/// ([`Caller`]).
const ON_CORES: [&str; 7] =
    ["next", "routers_shift_load", "routers_store", "ram", "trees_a", "dl_b", "shout"];

/// Whether a proof of `params` has an M lane: iff ℓ ≠ `NO_TABLE`, i.e. iff it has an M table and the M block runs.
pub fn has_m_lane(params: &ProofParams) -> bool {
    params.l != NO_TABLE
}

/// Whether a proof of `params` has a Trees M lane: the same predicate as [`has_m_lane`] (Trees M runs exactly with an
/// M table), named for the call sites that frame or parse the second lane section.
pub fn has_trees_m_lane(params: &ProofParams) -> bool {
    has_m_lane(params)
}

/// A transcript lane of the frontend (J13.1), in fork order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// The M block: forked before Spartan, joined after DL-A.
    M,
    /// Trees M and the pair table's tree: forked after DL-B, joined after Shout.
    TreesM,
}

impl Lane {
    /// The environment variable that forces the lane's schedule.
    fn knob(self) -> &'static str {
        match self {
            Lane::M => "MAGNETAR_M_LANE",
            Lane::TreesM => "MAGNETAR_TREES_M_LANE",
        }
    }
}

/// Where a lane runs. The bytes and the pool at Mosaic's intake do not depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// On the calling thread at the lane's serial place, pushing into the main pool.
    Inline,
    /// From the fork, on the lanes' pool beside the main chain; its pool is spliced in at the join.
    Concurrent,
}

/// The prover runs a lane inline when max(ℓ, ℓ′) is below this (its work is too small to hide).
pub const INLINE_BELOW: usize = 12;

impl Schedule {
    /// The lane's variable (`MAGNETAR_M_LANE`, `MAGNETAR_TREES_M_LANE`: `inline` or `concurrent`) forces its schedule
    /// on prover and verifier; unset or another value, `None` (another value is ignored, with a note on stderr the
    /// first time).
    fn forced(lane: Lane) -> Option<Schedule> {
        let name = std::env::var(lane.knob()).ok();
        let schedule = Self::named(name.as_deref());
        if let (Some(name), None) = (&name, schedule) {
            static NOTED: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
            NOTED[lane as usize].call_once(|| eprintln!("{}={name:?} is neither inline nor concurrent: ignored", lane.knob()));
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

    /// The prover's schedule of `lane`: the forced one, else inline when max(ℓ, ℓ′) < [`INLINE_BELOW`], else
    /// concurrent.
    pub fn prover(lane: Lane, params: &ProofParams) -> Schedule {
        Self::forced(lane).unwrap_or(if params.l.max(params.lp) < INLINE_BELOW { Schedule::Inline } else { Schedule::Concurrent })
    }

    /// The verifier's schedule of `lane`: the forced one, else concurrent for the M lane and inline for the Trees M
    /// lane (whose verification is a few hundred hashes).
    pub fn verifier(lane: Lane) -> Schedule {
        Self::forced(lane).unwrap_or(match lane {
            Lane::M => Schedule::Concurrent,
            Lane::TreesM => Schedule::Inline,
        })
    }
}

/// The schedule of each lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedules {
    pub m: Schedule,
    pub trees_m: Schedule,
}

impl Schedules {
    /// `schedule` for both lanes.
    pub fn both(schedule: Schedule) -> Schedules {
        Schedules { m: schedule, trees_m: schedule }
    }

    /// The prover's schedules for `params`: [`Schedule::prover`] per lane with an M table; without one they are moot.
    fn prover(params: &ProofParams) -> Schedules {
        if !has_m_lane(params) {
            return Schedules::both(Schedule::Inline);
        }
        Schedules { m: Schedule::prover(Lane::M, params), trees_m: Schedule::prover(Lane::TreesM, params) }
    }

    /// The verifier's schedules for `params`: [`Schedule::verifier`] per lane with an M table; without one they are
    /// moot.
    fn verifier(params: &ProofParams) -> Schedules {
        if !has_m_lane(params) {
            return Schedules::both(Schedule::Inline);
        }
        Schedules { m: Schedule::verifier(Lane::M), trees_m: Schedule::verifier(Lane::TreesM) }
    }
}

/// Each lane's NARG string, present exactly when the parameter set has the lane.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaneNargs {
    pub m: Option<Vec<u8>>,
    pub trees_m: Option<Vec<u8>>,
    pub keccak: Option<Vec<u8>>,
    /// The ML-DSA lane's (specs/nullstar/mldsa.md V12), exactly when the public input has it.
    pub mldsa: Option<Vec<u8>>,
}

impl LaneNargs {
    /// The sections the verifier reads.
    pub fn sections(&self) -> LaneSections<'_> {
        LaneSections { m: self.m.as_deref(), trees_m: self.trees_m.as_deref(), keccak: self.keccak.as_deref(), mldsa: self.mldsa.as_deref() }
    }
}

/// The verifier's lane NARG strings, each given exactly when the parameter set has the lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneSections<'a> {
    pub m: Option<&'a [u8]>,
    pub trees_m: Option<&'a [u8]>,
    pub keccak: Option<&'a [u8]>,
    pub mldsa: Option<&'a [u8]>,
}

/// A result per lane (the census's recordings): none for a lane the proof does not have.
#[derive(Clone, Debug, PartialEq)]
pub struct LaneResults<R> {
    pub m: Option<R>,
    pub trees_m: Option<R>,
}

impl<R> Default for LaneResults<R> {
    fn default() -> Self {
        LaneResults { m: None, trees_m: None }
    }
}

/// The frontend's proof: one bit claim per slot, in layout order, and the lanes' NARG strings when the parameter set
/// has them ([`has_m_lane`]); the main transcript holds the rest.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontendProof {
    pub claims: Vec<BitClaim>,
    pub m_lane: Option<Vec<u8>>,
    pub trees_m_lane: Option<Vec<u8>>,
    pub keccak_lane: Option<Vec<u8>>,
    pub mldsa_lane: Option<Vec<u8>>,
}

impl FrontendProof {
    /// The lane sections the verifier reads.
    pub fn lane_sections(&self) -> LaneSections<'_> {
        LaneSections { m: self.m_lane.as_deref(), trees_m: self.trees_m_lane.as_deref(), keccak: self.keccak_lane.as_deref(), mldsa: self.mldsa_lane.as_deref() }
    }
}

/// The Jolt prover: every stage, then Mosaic and the per-slot Mosaics.
pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<FrontendProof> {
    let (pool, lanes) = prove_before_mosaic(tr, pub_, wit)?;
    let m = measure::scope("frontend.mosaic", tr.narg_len());
    let claims = mosaic::prove(tr, pub_, wit, pool)?;
    m.end(tr.narg_len());
    Ok(FrontendProof { claims, m_lane: lanes.m, trees_m_lane: lanes.trees_m, keccak_lane: lanes.keccak, mldsa_lane: lanes.mldsa })
}

/// [`prove`] up to Mosaic: every stage before it, the pool Mosaic takes, and the lanes' NARG strings. The end-to-end
/// prover ([`super::e2e`]) runs Mosaic itself, alongside the PCS backends' preparations
/// (`crate::pcs::Pcs::prepare_open`).
pub fn prove_before_mosaic<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<(Pool, LaneNargs)> {
    prove_before_mosaic_with_g(tr, pub_, wit, &wit.slots.words)
}

pub(crate) fn prove_before_mosaic_with_g<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, _g: &[u128]) -> Result<(Pool, LaneNargs)> {
    let cpu = |tr: &mut P| prove_scheduled(tr, pub_, wit, Schedules::prover(pub_.params), workers::m_lane, None);
    #[cfg(feature = "pcs-flock")]
    if let Some(table) = super::keccak_shout::descriptor(pub_) {
        super::modules::validate(pub_)?;
        return super::keccak_shout::lane::prove(tr, pub_, table, _g, cpu);
    }
    cpu(tr)
}

/// A lane's pool under `schedule`: in the concurrent schedule `pool`'s (asked for only then), unless it has none or
/// the calling thread is one of its workers; else none, and the lane runs inline.
fn concurrent_pool<'p>(schedule: Schedule, pool: &impl Fn() -> Option<&'p rayon::ThreadPool>) -> Option<&'p rayon::ThreadPool> {
    if schedule != Schedule::Concurrent {
        return None;
    }
    pool().filter(|lanes| lanes.current_thread_index().is_none())
}

/// A lane's proof: its NARG string, its digest, and its pool when it did not push into the main one.
struct LaneProof {
    narg: Vec<u8>,
    digest: Vec<K>,
    pool: Option<Pool>,
}

/// The M lane from σ_M: the M block on the lane transcript, into `main` (the inline schedule) or a pool of its own,
/// then the digest label and δ_M. The M block takes and drops its read guard on the CPU planes itself.
fn prove_m_lane(seed: &[u8; 64], pub_: &PublicJ, wit: &WitnessJ, main: Option<&mut Pool>) -> Result<LaneProof> {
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

/// The Trees M lane from σ_TM: Trees M and the pair table's tree on the lane transcript, into `main` (the inline
/// schedule) or a pool of its own, then the digest label and δ_TM. The trees read the M and pair planes only.
fn prove_trees_m_lane(seed: &[u8; 64], pub_: &PublicJ, wit: &WitnessJ, input: &TreesMInput, main: Option<&mut Pool>) -> Result<LaneProof> {
    let mut lane = jt::trees_m_lane_prover(seed);
    let mut own = Pool::default();
    let concurrent = main.is_none();
    let pool = main.unwrap_or(&mut own);
    let m = measure::scope("frontend.trees_m", Some(lane.narg().len()));
    definition_layers::prove_m_trees(&mut lane, pub_, wit, input, pool)?;
    m.end(Some(lane.narg().len()));
    lane.label(jt::TREES_M_LANE_DIGEST);
    let digest = lane.challenges(jt::M_LANE_ELEMENTS);
    Ok(LaneProof { narg: lane.narg().to_vec(), digest, pool: concurrent.then_some(own) })
}

/// [`prove_before_mosaic`] under `schedules`, each concurrent lane on `lane_pool`'s pool ([`concurrent_pool`], asked
/// for once per lane that runs concurrently). With `until` (tests), returns the main pool at that stage's intake
/// (`"join"`, `"trees_m_fork"`, `"trees_m_join"`: that lane step's) instead.
pub(crate) fn prove_scheduled<'p, P: ProverJ>(
    tr: &mut P,
    pub_: &PublicJ,
    wit: &WitnessJ,
    schedules: Schedules,
    lane_pool: impl Fn() -> Option<&'p rayon::ThreadPool>,
    until: Option<&'static str>,
) -> Result<(Pool, LaneNargs)> {
    let lane = has_m_lane(pub_.params);
    let depth = measure::depth();
    let caller = Caller::here();
    // The Trees M fork hands Trees M's input to the lane's thread here, and takes it back when that thread cannot be
    // spawned (the input owns its vectors; the M lane's seed is a copy).
    let trees_handoff: std::sync::Mutex<Option<TreesMInput>> = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        let mut pool = Pool::default();
        let mut nargs = LaneNargs::default();
        let mut seed: Option<[u8; 64]> = None;
        let mut running = None;
        let mut inline: Option<LaneProof> = None;
        let mut trees_running = None;
        let mut trees_inline: Option<LaneProof> = None;
        let mut mldsa_running = None;
        let mut mldsa_inline: Option<crate::mldsa::lane::LaneProof> = None;
        macro_rules! prove_stage {
            ($name:literal, $prove:path, $verify:path $(, release $($column:ident).+)?) => {{
                if until == Some($name) {
                    return Ok((pool, LaneNargs::default()));
                }
                let m = measure::scope(concat!("frontend.", $name), tr.narg_len());
                if ON_CORES.contains(&$name) {
                    workers::install_on_cores(|| caller.run($name, || $prove(tr, pub_, wit, &mut pool)))?;
                } else {
                    $prove(tr, pub_, wit, &mut pool)?;
                }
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
                    running = concurrent_pool(schedules.m, &lane_pool).and_then(|lanes| {
                        let run = move || {
                            let prove = || caller.run("m_lane", || prove_m_lane(&sigma, pub_, wit, None));
                            lanes.install(|| measure::with_depth(depth, prove))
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
                    inline = Some(prove_m_lane(&sigma, pub_, wit, Some(&mut pool))?);
                }
            };
            (join) => {
                if lane {
                    if until == Some("join") {
                        return Ok((pool, LaneNargs::default()));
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
                    nargs.m = Some(out.narg);
                    m.end(tr.narg_len());
                }
            };
            (trees_m_fork) => {
                if lane {
                    if until == Some("trees_m_fork") {
                        return Ok((pool, LaneNargs::default()));
                    }
                    let input = pool.take_trees_m()?;
                    tr.label(jt::TREES_M_LANE_FORK);
                    let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
                    #[cfg(all(test, feature = "pcs-whir"))]
                    seeds::record(sigma);
                    let mut parked = Some(input);
                    if let Some(lanes) = concurrent_pool(schedules.trees_m, &lane_pool) {
                        *lock(&trees_handoff) = parked.take();
                        let handoff = &trees_handoff;
                        let run = move || {
                            let input = lock(handoff).take().expect("the fork's Trees M input");
                            let prove = || caller.run("trees_m", || prove_trees_m_lane(&sigma, pub_, wit, &input, None));
                            lanes.install(|| measure::with_depth(depth, prove))
                        };
                        match spawn_lane(scope, run) {
                            Ok(handle) => trees_running = Some(handle),
                            Err(_) => parked = lock(&trees_handoff).take(),
                        }
                    }
                    if let Some(input) = parked {
                        // Inline, the trees run at their serial place on the per-core pool, as Trees A does.
                        let main = Some(&mut pool);
                        let run = || caller.run("trees_m", || prove_trees_m_lane(&sigma, pub_, wit, &input, main));
                        trees_inline = Some(workers::install_on_cores(run)?);
                    }
                }
            };
            (mldsa_fork) => {
                if let Some(lp) = mldsa_lane(pub_)? {
                    let lw = wit.mldsa.ok_or(Error::Witness("the ML-DSA lane without its witness"))?;
                    let sigma = mldsa_fork(tr, lp.lane, |t| t.challenges(jt::M_LANE_ELEMENTS));
                    // The lane needs nothing of the main chain after σ_V: it runs beside the whole frontend.
                    let run = move || caller.run("mldsa_lane", || lp.prove(lw, &sigma));
                    // MAGNETAR_MLDSA_LANE=inline runs the lane on the calling thread (measurement: its phases then do
                    // not overlap the frontend's); the bytes are the same either way.
                    let inline = std::env::var("MAGNETAR_MLDSA_LANE").as_deref() == Ok("inline");
                    match if inline { Err(()) } else { spawn_lane(scope, run).map_err(|_| ()) } {
                        Ok(handle) => mldsa_running = Some(handle),
                        Err(_) => mldsa_inline = Some(lp.prove(lw, &sigma)?),
                    }
                }
            };
            (mldsa_join) => {
                if pub_.mldsa.is_some() {
                    if until == Some("mldsa_join") {
                        return Ok((pool, LaneNargs::default()));
                    }
                    let m = measure::scope("frontend.mldsa_join", tr.narg_len());
                    tr.label(jt::MLDSA_LANE_JOIN);
                    let out = match mldsa_running.take() {
                        Some(handle) => handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                        None => mldsa_inline.take().expect("the ML-DSA lane ran at its fork"),
                    };
                    tr.send(&out.digest);
                    pool.push(tag::MLDSA, mldsa_claims(pub_, &out.claims)?);
                    nargs.mldsa = Some(out.narg);
                    m.end(tr.narg_len());
                }
            };
            (trees_m_join) => {
                if lane {
                    if until == Some("trees_m_join") {
                        return Ok((pool, LaneNargs::default()));
                    }
                    let m = measure::scope("frontend.trees_m_join", tr.narg_len());
                    tr.label(jt::TREES_M_LANE_JOIN);
                    let out = match trees_running.take() {
                        Some(handle) => handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                        None => trees_inline.take().expect("the inline schedule ran the Trees M lane at its fork"),
                    };
                    tr.send(&out.digest);
                    if let Some(own) = out.pool {
                        pool.splice(tag::DL_B, own)?;
                    }
                    nargs.trees_m = Some(out.narg);
                    m.end(tr.narg_len());
                }
            };
        }
        stages!(prove_stage, prove_lane, has_input_shout(pub_));
        Ok((pool, nargs))
    })
}

/// The Jolt verifier, the mirror of [`prove`]: `lanes` are the lanes' NARG strings, each given exactly when the
/// parameter set has that lane ([`has_m_lane`]; otherwise `Error::Decode`), and each consumed exactly.
pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, lanes: LaneSections<'_>) -> Result<Vec<BitClaim>> {
    verify_lane_sections(tr, pub_, lanes, Schedules::verifier(pub_.params), workers::m_lane)
}

/// [`verify`] under `schedules`, each concurrent lane on `lane_pool`'s pool ([`concurrent_pool`]).
pub(crate) fn verify_lane_sections<'p, V: VerifierJ>(
    tr: &mut V,
    pub_: &PublicJ,
    lanes: LaneSections<'_>,
    schedules: Schedules,
    lane_pool: impl Fn() -> Option<&'p rayon::ThreadPool>,
) -> Result<Vec<BitClaim>> {
    let lane = has_m_lane(pub_.params);
    if lanes.m.is_some() != lane {
        return Err(Error::Decode("an M lane section exactly with an M table"));
    }
    if lanes.trees_m.is_some() != has_trees_m_lane(pub_.params) {
        return Err(Error::Decode("a Trees M lane section exactly with an M table"));
    }
    if lanes.mldsa.is_some() != pub_.mldsa.is_some() {
        return Err(Error::Decode("an ML-DSA lane section exactly with the ML-DSA lane"));
    }
    let open = |which: Lane, seed: &[u8; 64]| match which {
        Lane::M => jt::m_lane_verifier(seed, lanes.m.unwrap_or_default()),
        Lane::TreesM => jt::trees_m_lane_verifier(seed, lanes.trees_m.unwrap_or_default()),
    };
    let has_keccak = !pub_.modules.is_empty();
    if lanes.keccak.is_some() != has_keccak {
        return Err(Error::Decode("a Keccak lane section exactly with a compact Keccak table"));
    }
    #[cfg(feature = "pcs-flock")]
    if has_keccak {
        let (claims, _) = verify_scheduled_inner::<true, _, _, _>(tr, pub_, open, |_, lane| lane.finish(), schedules, lane_pool, lanes.keccak, lanes.mldsa)?;
        return Ok(claims);
    }
    let (claims, _) = verify_scheduled(tr, pub_, open, |_, lane| lane.finish(), schedules, lane_pool, lanes.mldsa)?;
    Ok(claims)
}

/// [`verify`] with each lane's transcript made by `open` from its seed, on the calling thread, and finished by `close`
/// right after its digest (on the lane's thread in the concurrent schedule), so `close`'s error rejects at that lane's
/// join. Returns the slot claims and `close`'s result per lane (none without a lane). The census records every
/// transcript through it (`testkit::census`).
#[cfg(any(test, feature = "testkit"))]
pub(crate) fn verify_with<V, L, R>(
    tr: &mut V,
    pub_: &PublicJ,
    open: impl FnMut(Lane, &[u8; 64]) -> L,
    close: impl Fn(Lane, L) -> Result<R> + Send + Sync,
    mldsa_section: Option<&[u8]>,
) -> Result<(Vec<BitClaim>, LaneResults<R>)>
where
    V: VerifierJ,
    L: VerifierJ + Send,
    R: Send,
{
    verify_scheduled(tr, pub_, open, close, Schedules::verifier(pub_.params), workers::m_lane, mldsa_section)
}

/// The M lane's verifier: the M block, the digest label and δ_M, then `close`.
fn verify_m_lane<L: VerifierJ, R>(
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

/// The Trees M lane's verifier: Trees M and the pair table's tree, the digest label and δ_TM, then `close`.
fn verify_trees_m_lane<L: VerifierJ, R>(
    mut lane: L,
    pub_: &PublicJ,
    input: &TreesMInput,
    pool: &mut Pool,
    close: impl FnOnce(L) -> Result<R>,
) -> Result<(Vec<K>, R)> {
    definition_layers::verify_m_trees(&mut lane, pub_, input, pool)?;
    lane.label(jt::TREES_M_LANE_DIGEST);
    let digest = lane.challenges(jt::M_LANE_ELEMENTS);
    Ok((digest, close(lane)?))
}

/// [`verify_with`] under `schedules`, each concurrent lane on `lane_pool`'s pool ([`concurrent_pool`]). Every schedule
/// accepts and rejects the same proofs; for a proof malformed on both branches the error returned first may differ (an
/// inline lane rejects at its fork, a concurrent one at its join, after the main chain's stages up to it). A panic on a
/// concurrent lane's thread rejects at that lane's join (`Error::Reject`), and also when the main chain rejects before
/// that join, in place of the main chain's error; the prover re-raises its lanes'.
pub(crate) fn verify_scheduled<'p, V, L, R>(
    tr: &mut V,
    pub_: &PublicJ,
    open: impl FnMut(Lane, &[u8; 64]) -> L,
    close: impl Fn(Lane, L) -> Result<R> + Send + Sync,
    schedules: Schedules,
    lane_pool: impl Fn() -> Option<&'p rayon::ThreadPool>,
    mldsa_section: Option<&[u8]>,
) -> Result<(Vec<BitClaim>, LaneResults<R>)>
where
    V: VerifierJ,
    L: VerifierJ + Send,
    R: Send,
{
    if !pub_.modules.is_empty() {
        return Err(Error::Decode("missing Keccak lane"));
    }
    verify_scheduled_inner::<false, _, _, _>(tr, pub_, open, close, schedules, lane_pool, None, mldsa_section)
}

fn verify_scheduled_inner<'p, const KECCAK: bool, V, L, R>(
    tr: &mut V,
    pub_: &PublicJ,
    mut open: impl FnMut(Lane, &[u8; 64]) -> L,
    close: impl Fn(Lane, L) -> Result<R> + Send + Sync,
    schedules: Schedules,
    lane_pool: impl Fn() -> Option<&'p rayon::ThreadPool>,
    keccak: Option<&[u8]>,
    mldsa_section: Option<&[u8]>,
) -> Result<(Vec<BitClaim>, LaneResults<R>)>
where
    V: VerifierJ,
    L: VerifierJ + Send,
    R: Send,
{
    #[cfg(feature = "pcs-flock")]
    let keccak = if KECCAK {
        super::keccak_shout::lane::fork_verifier(tr, pub_, keccak)?
    } else { None };
    #[cfg(not(feature = "pcs-flock"))]
    if keccak.is_some() { return Err(Error::Decode("unexpected Keccak lane")); }
    let lane = has_m_lane(pub_.params);
    let close = &close;
    // Each fork hands its lane's transcript (and the Trees M fork Trees M's input) to the lane's thread here, and takes
    // them back when that thread cannot be spawned.
    let m_handoff: std::sync::Mutex<Option<L>> = std::sync::Mutex::new(None);
    let trees_handoff: std::sync::Mutex<Option<(L, TreesMInput)>> = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        let mut running = None;
        let mut trees_running = None;
        let mut mldsa_running = None;
        let outcome = (|| -> Result<(Vec<BitClaim>, LaneResults<R>)> {
            let mut mldsa_inline: Option<Result<(crate::mldsa::lane::Claims, Vec<K>)>> = None;
            let mut pool = Pool::default();
            let mut results = LaneResults::default();
            let mut parked: Option<L> = None;
            let mut inline: Option<(Vec<K>, R)> = None;
            let mut trees_inline: Option<(Vec<K>, R)> = None;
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
                        parked = Some(open(Lane::M, &sigma));
                        if let Some(lanes) = concurrent_pool(schedules.m, &lane_pool) {
                            *lock(&m_handoff) = parked.take();
                            let handoff = &m_handoff;
                            // A panic on the lane's thread is caught there (the thread always ends cleanly, joined or not)
                            // and rejects at the join.
                            let run = move || {
                                let transcript = lock(handoff).take().expect("the fork's transcript");
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    lanes.install(move || {
                                        let mut own = Pool::default();
                                        let (digest, closed) = verify_m_lane(transcript, pub_, &mut own, |l| close(Lane::M, l))?;
                                        Ok::<_, Error>((own, digest, closed))
                                    })
                                }))
                                .unwrap_or(Err(Error::Reject(LANE_PANICKED)))
                            };
                            match spawn_lane(scope, run) {
                                Ok(handle) => running = Some(handle),
                                Err(_) => parked = lock(&m_handoff).take(),
                            }
                        }
                    }
                };
                (mblock) => {
                    if !lane {
                        verify_stage!("mblock", multiplication::prove, multiplication::verify);
                    } else if let Some(transcript) = parked.take() {
                        inline = Some(verify_m_lane(transcript, pub_, &mut pool, |l| close(Lane::M, l))?);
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
                        results.m = Some(result);
                    }
                };
                (trees_m_fork) => {
                    if lane {
                        let input = pool.take_trees_m()?;
                        tr.label(jt::TREES_M_LANE_FORK);
                        let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
                        let mut trees_parked = Some((open(Lane::TreesM, &sigma), input));
                        if let Some(lanes) = concurrent_pool(schedules.trees_m, &lane_pool) {
                            *lock(&trees_handoff) = trees_parked.take();
                            let handoff = &trees_handoff;
                            // As the M lane's: a panic is caught on the lane's thread and rejects at the join.
                            let run = move || {
                                let (transcript, input) = lock(handoff).take().expect("the fork's transcript and Trees M input");
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    lanes.install(move || {
                                        let mut own = Pool::default();
                                        let (digest, closed) = verify_trees_m_lane(transcript, pub_, &input, &mut own, |l| close(Lane::TreesM, l))?;
                                        Ok::<_, Error>((own, digest, closed))
                                    })
                                }))
                                .unwrap_or(Err(Error::Reject(TREES_M_LANE_PANICKED)))
                            };
                            match spawn_lane(scope, run) {
                                Ok(handle) => trees_running = Some(handle),
                                Err(_) => trees_parked = lock(&trees_handoff).take(),
                            }
                        }
                        if let Some((transcript, input)) = trees_parked {
                            trees_inline = Some(verify_trees_m_lane(transcript, pub_, &input, &mut pool, |l| close(Lane::TreesM, l))?);
                        }
                    }
                };
                (mldsa_fork) => {
                    if let Some(lp) = mldsa_lane(pub_)? {
                        let section = mldsa_section.ok_or(Error::Decode("an ML-DSA lane section exactly with the ML-DSA lane"))?;
                        let sigma = mldsa_fork(tr, lp.lane, |t| t.challenges(jt::M_LANE_ELEMENTS));
                        // A panic is caught on the lane's thread and rejects at the join.
                        let run = move || {
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lp.verify(&sigma, section)))
                                .unwrap_or(Err(Error::Reject(MLDSA_LANE_PANICKED)))
                        };
                        match spawn_lane(scope, run) {
                            Ok(handle) => mldsa_running = Some(handle),
                            Err(_) => mldsa_inline = Some(lp.verify(&sigma, section)),
                        }
                    }
                };
                (mldsa_join) => {
                    if pub_.mldsa.is_some() {
                        tr.label(jt::MLDSA_LANE_JOIN);
                        let sent = tr.recv(jt::M_LANE_ELEMENTS)?;
                        let (claims, digest) = match mldsa_running.take() {
                            Some(handle) => handle.join().unwrap_or(Err(Error::Reject(MLDSA_LANE_PANICKED)))?,
                            None => mldsa_inline.take().expect("the ML-DSA lane was verified at its fork")?,
                        };
                        if sent != digest {
                            return Err(Error::Reject("the ML-DSA lane's digest"));
                        }
                        pool.push(tag::MLDSA, mldsa_claims(pub_, &claims)?);
                    }
                };
                (trees_m_join) => {
                    if lane {
                        tr.label(jt::TREES_M_LANE_JOIN);
                        let sent = tr.recv(jt::M_LANE_ELEMENTS)?;
                        let (digest, result) = match trees_running.take() {
                            Some(handle) => {
                                let (own, digest, result) = handle.join().unwrap_or(Err(Error::Reject(TREES_M_LANE_PANICKED)))?;
                                pool.splice(tag::DL_B, own)?;
                                (digest, result)
                            }
                            None => trees_inline.take().expect("the inline schedule verified the Trees M lane at its fork"),
                        };
                        if sent != digest {
                            return Err(Error::Reject("the Trees M lane's digest"));
                        }
                        results.trees_m = Some(result);
                    }
                };
            }
            stages!(verify_stage, verify_lane, KECCAK && has_input_shout(pub_));
            #[cfg(feature = "pcs-flock")]
            if KECCAK { super::keccak_shout::lane::join_verifier(tr, &mut pool, keccak)?; }
            Ok((mosaic::verify(tr, pub_, pool)?, results))
        })();
        // A concurrent lane the main chain left unjoined because it rejected first: that lane's panic, if it had one
        // (caught on its thread, or the thread's own), is the rejection, as at the join, so that a lane fault never
        // hides behind a main-chain error.
        if outcome.is_err() {
            for (handle, reason) in [(running.take(), LANE_PANICKED), (trees_running.take(), TREES_M_LANE_PANICKED)] {
                let panicked = match handle.map(|h| h.join()) {
                    Some(Err(_)) => true,
                    Some(Ok(Err(Error::Reject(why)))) => why == reason,
                    _ => false,
                };
                if panicked {
                    return Err(Error::Reject(reason));
                }
            }
            // The ML-DSA lane's handle has another result type, so it is swept on its own, by the same rule.
            let panicked = match mldsa_running.take().map(|h| h.join()) {
                Some(Err(_)) => true,
                Some(Ok(Err(Error::Reject(why)))) => why == MLDSA_LANE_PANICKED,
                _ => false,
            };
            if panicked {
                return Err(Error::Reject(MLDSA_LANE_PANICKED));
            }
        }
        outcome
    })
}

/// The ML-DSA lane's claims as the main pool's (specs/nullstar/mldsa.md V12.2-12.5): t on T's slot over its n_T
/// logical variables, the verdict claim on G's component U over U's 6 + d_U − 3 (zero above the lane's coordinates),
/// and the six claims on G's component W over n_W. Refuses a public input without both advice regions or W.
fn mldsa_claims(pub_: &PublicJ, c: &crate::mldsa::lane::Claims) -> Result<super::types::Claims> {
    use super::types::{Claims, SlotClaim, SlotClaims, SlotPoly};
    use crate::protocol::{Claim, Poly};
    use crate::zkvm::columns::Component;
    pub_.advice.trusted.as_ref().ok_or(Error::Reject("the ML-DSA lane without trusted advice"))?;
    let u = pub_.advice.untrusted.as_ref().ok_or(Error::Reject("the ML-DSA lane without untrusted advice"))?;
    let n_t = pub_.slots.n_t.ok_or(Error::Reject("the ML-DSA lane without trusted advice's slot"))? as usize;
    let n_u = 6 + (u.d_u as usize).saturating_sub(3);
    let trusted = SlotClaim { poly: SlotPoly::TrustedAdvice, point: c.trusted.lifted(n_t)?, value: c.trusted.value };
    let verdicts = Claim { poly: Poly::Committed(Component::U), point: c.untrusted.lifted(n_u)?, value: c.untrusted.value };
    let g = &pub_.slots.g;
    if !g.placed.iter().any(|p| p.0 == Component::W) {
        return Err(Error::Reject("the ML-DSA lane without G's component W"));
    }
    let n_w = Component::W.log_width() + g.row_vars(Component::W);
    let lane = pub_.params.mldsa.ok_or(Error::Reject("the ML-DSA lane outside the parameter set"))?;
    if n_w != lane.set.n_w(lane.b as usize) {
        return Err(Error::Reject("G's component W is not 2^(CALL_LOG + b) bits"));
    }
    // The U claim first, then W's six (the pool's order, so Mosaic's α coefficients' order). Every W point is a point
    // of all of W: a shorter one, zero-padded, would claim only the first calls.
    let mut claims = vec![verdicts];
    for w in &c.w {
        if w.point.len() != n_w {
            return Err(Error::Reject("an ML-DSA claim on W at a point of another arity"));
        }
        claims.push(Claim { poly: Poly::Committed(Component::W), point: w.point.clone(), value: w.value });
    }
    Ok(Claims { claims, slots: SlotClaims { program: Vec::new(), trusted: vec![trusted] }, ..Claims::default() })
}

/// The ML-DSA lane of the public input, which must be the parameter set's: the set and b in `ProofParams::mldsa` (bound
/// by the parameter-set identity) are the lane's, and the lane is present exactly when the parameters have it.
fn mldsa_lane<'a>(pub_: &PublicJ<'a>) -> Result<Option<&'a crate::mldsa::lane::LanePublic>> {
    // The program's lane too: `check_proof` refuses a mismatch before the transcript (row V12), but the PIOP-level
    // entries (`verify`, `verify_with`) skip the J14 checks, and a lane-less proof must never pass for a program that
    // declares the lane.
    if pub_.key.mldsa_lane() != pub_.params.mldsa {
        return Err(Error::Reject("the ML-DSA lane is not the program's"));
    }
    match (pub_.params.mldsa, pub_.mldsa) {
        (None, None) => Ok(None),
        (Some(lane), Some(lp)) if lane == lp.lane => Ok(Some(lp)),
        _ => Err(Error::Reject("the ML-DSA lane is not the parameter set's")),
    }
}

/// The main transcript's fork of the ML-DSA lane: its label, the set's id and b, then σ_V.
fn mldsa_fork<T: Labeled + ?Sized>(tr: &mut T, lane: crate::mldsa::lane::Lane, challenges: impl FnOnce(&mut T) -> Vec<K>) -> [u8; 64] {
    tr.label(jt::MLDSA_LANE_FORK);
    tr.label(&lane.digest_bytes());
    jt::m_lane_bytes(&challenges(tr))
}

/// The verifier's rejection when its ML-DSA lane panicked.
pub(crate) const MLDSA_LANE_PANICKED: &str = "the ML-DSA lane's verifier panicked";

/// The verifier's rejection when its concurrent M lane panicked.
pub(crate) const LANE_PANICKED: &str = "the M lane's verifier panicked";

/// The verifier's rejection when its concurrent Trees M lane panicked.
pub(crate) const TREES_M_LANE_PANICKED: &str = "the Trees M lane's verifier panicked";

/// Spawns a lane's scoped thread; an error when the OS refuses it (and, in tests, when [`spawn_seam`] says so).
fn spawn_lane<'scope, T: Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    run: impl FnOnce() -> T + Send + 'scope,
) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, T>> {
    #[cfg(all(test, feature = "pcs-whir"))]
    if spawn_seam::take() {
        return Err(std::io::Error::other("the test seam refused the lane's thread"));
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

/// What a frontend step moved off its calling thread (a stage of [`ON_CORES`], a lane) takes from that thread besides
/// its measurement depth (which [`workers::install_on_cores`] and the lanes' [`measure::with_depth`] carry): the
/// padding-aware switch ([`crate::zkvm::witness::dense_passes`], which the stages read at entry) and, in tests, the
/// thread's identity for the `moved` record.
#[derive(Clone, Copy)]
struct Caller {
    dense: bool,
    #[cfg(all(test, feature = "pcs-whir"))]
    id: std::thread::ThreadId,
}

impl Caller {
    /// This thread's.
    fn here() -> Self {
        Self {
            dense: crate::zkvm::witness::dense_passes(),
            #[cfg(all(test, feature = "pcs-whir"))]
            id: std::thread::current().id(),
        }
    }

    /// Runs `f`, the frontend's step `step`, on this thread under the caller's switch.
    fn run<R>(self, step: &'static str, f: impl FnOnce() -> R) -> R {
        crate::zkvm::witness::inherit_dense_passes(self.dense, || {
            #[cfg(all(test, feature = "pcs-whir"))]
            moved::record(self.id, step);
            #[cfg(not(all(test, feature = "pcs-whir")))]
            let _ = step;
            f()
        })
    }
}

/// Test support: the settings each moved step ran under, by the thread it was moved from.
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) mod moved {
    use std::sync::Mutex;
    use std::thread::ThreadId;

    /// A moved step: its name, the padding-aware switch and the measurement depth it ran under.
    pub(crate) type Step = (&'static str, bool, usize);

    static SEEN: Mutex<Vec<(ThreadId, Step)>> = Mutex::new(Vec::new());

    pub(crate) fn record(caller: ThreadId, step: &'static str) {
        let seen = (step, crate::zkvm::witness::dense_passes(), crate::runtime::measure::depth());
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).push((caller, seen));
    }

    /// The steps moved off this thread since the last call, in the order they ran.
    pub(crate) fn take() -> Vec<Step> {
        let here = std::thread::current().id();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, others): (Vec<_>, Vec<_>) = seen.drain(..).partition(|(caller, _)| *caller == here);
        *seen = others;
        mine.into_iter().map(|(_, step)| step).collect()
    }
}

/// Test support: every lane seed (σ_M, σ_TM) the prover's forks squeezed in this process (read by the WHIR-built
/// tests).
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) mod seeds {
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<[u8; 64]>> = Mutex::new(Vec::new());

    pub(crate) fn record(seed: [u8; 64]) {
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).push(seed);
    }

    /// Whether one of the prover's forks squeezed `seed`.
    pub(crate) fn seen(seed: &[u8; 64]) -> bool {
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).contains(seed)
    }
}

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;
    use crate::protocol::{Claim, Poly};
    use crate::zkvm::columns::Component;
    use crate::zkvm::prover::inputs::ProverInputs;
    use crate::zkvm::prover::sites::{self, Case};
    use crate::zkvm::prover::testkit::census::{self, Plan};
    use crate::zkvm::rom::MOP_ALL;
    use crate::zkvm::statement::statement_digest;
    use std::sync::OnceLock;

    use super::Schedule::{Concurrent, Inline};

    /// Every stage the prover runs on the per-core pool is a stage of [`stages!`].
    #[test]
    fn on_cores_are_frontend_stages() {
        let mut names: Vec<&str> = Vec::new();
        macro_rules! stage {
            ($name:literal, $prove:path, $verify:path $(, release $($column:ident).+)?) => {
                names.push($name)
            };
        }
        macro_rules! lane {
            ($step:ident) => {};
        }
        stages!(stage, lane, true);
        assert!(ON_CORES.iter().all(|s| names.contains(s)), "{ON_CORES:?} not all in {names:?}");
    }

    /// A frontend proof run with the padding-aware passes off (`inherit_dense_passes(true)`) at measurement depth 7:
    /// every step it moves off this thread (each stage of [`ON_CORES`] on the per-core pool, Trees M there or on the
    /// lanes' pool, the concurrent M lane) runs with the passes off at depth 7, under both schedules.
    #[test]
    fn moved_steps_keep_the_callers_settings() {
        let (parts, lanes) = (full_set(), lanes());
        let d = digest(&parts);
        moved::take();
        for schedules in [Schedules::both(Inline), Schedules::both(Concurrent)] {
            let prove = || prove_until(&parts, &d, schedules, lanes, None);
            crate::zkvm::witness::inherit_dense_passes(true, || measure::with_depth(7, prove));
            let seen = moved::take();
            let mut steps = ON_CORES.to_vec();
            steps.push("trees_m");
            if schedules.m == Concurrent {
                steps.push("m_lane");
            }
            for step in steps {
                assert!(seen.iter().any(|s| s.0 == step), "{schedules:?}: {step} did not run moved: {seen:?}");
            }
            assert!(seen.iter().all(|&(_, dense, depth)| dense && depth == 7), "{schedules:?}: {seen:?}");
        }
    }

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

    /// The four combinations of the two lanes' schedules.
    const ALL_SCHEDULES: [Schedules; 4] = [
        Schedules { m: Inline, trees_m: Inline },
        Schedules { m: Inline, trees_m: Concurrent },
        Schedules { m: Concurrent, trees_m: Inline },
        Schedules { m: Concurrent, trees_m: Concurrent },
    ];

    /// The frontend up to Mosaic's intake (or `until`'s) under `schedules`: the main NARG, the lane NARGs and the pool.
    fn prove_until(
        parts: &ProverInputs,
        digest: &[u8; 32],
        schedules: Schedules,
        lanes: &rayon::ThreadPool,
        until: Option<&'static str>,
    ) -> (Vec<u8>, LaneNargs, Pool) {
        let mut tr = jt::prover(digest);
        let (pool, nargs) = prove_scheduled(&mut tr, &parts.public(), &parts.witness(), schedules, || Some(lanes), until).expect("the frontend proves");
        (tr.narg().to_vec(), nargs, pool)
    }

    /// A whole frontend proof under `schedules`.
    struct Proof {
        main: Vec<u8>,
        lanes: LaneNargs,
        claims: Vec<BitClaim>,
    }

    fn prove_all(parts: &ProverInputs, digest: &[u8; 32], schedules: Schedules, lanes: &rayon::ThreadPool) -> Proof {
        let (public, witness) = (parts.public(), parts.witness());
        let mut tr = jt::prover(digest);
        let (pool, nargs) = prove_scheduled(&mut tr, &public, &witness, schedules, || Some(lanes), None).expect("the frontend proves");
        let claims = mosaic::prove(&mut tr, &public, &witness, pool).expect("Mosaic proves");
        Proof { main: tr.narg().to_vec(), lanes: nargs, claims }
    }

    /// The frontend verifier under `schedules`, with exact EOF on the main NARG.
    fn verify_as(
        parts: &ProverInputs,
        digest: &[u8; 32],
        main: &[u8],
        sections: LaneSections<'_>,
        schedules: Schedules,
        lanes: &rayon::ThreadPool,
    ) -> Result<Vec<BitClaim>> {
        let mut v = jt::verifier(digest, main);
        let claims = verify_lane_sections(&mut v, &parts.public(), sections, schedules, || Some(lanes))?;
        v.finish()?;
        Ok(claims)
    }

    /// The lanes' pool.
    fn lanes() -> &'static rayon::ThreadPool {
        workers::m_lane().expect("the lanes' pool")
    }

    /// The pool entries the M block produced.
    fn m_entries(list: &[(&'static str, Claim)]) -> Vec<(&'static str, Claim)> {
        list.iter().filter(|(t, _)| *t == tag::MBLOCK).cloned().collect()
    }

    /// The pool entries DL-B's stage produced (DL-B, the M Router and, at their serial place, the trees).
    fn dl_b_entries(list: &[(&'static str, Claim)]) -> Vec<(&'static str, Claim)> {
        list.iter().filter(|(t, _)| *t == tag::DL_B).cloned().collect()
    }

    /// The census' recording of both lanes through `verify_with`: `close` runs once per lane, on the finished lane
    /// transcript, and its result comes back.
    fn verify_with_closes_each_lane(parts: &ProverInputs, digest: &[u8; 32], proof: &Proof) {
        let sections = proof.lanes.sections();
        let mut v = jt::verifier(digest, &proof.main);
        let open = |lane: Lane, seed: &[u8; 64]| match lane {
            Lane::M => jt::m_lane_verifier(seed, sections.m.unwrap()),
            Lane::TreesM => jt::trees_m_lane_verifier(seed, sections.trees_m.unwrap()),
        };
        let close = |lane: Lane, l: jt::V<jt::VerifierState<'_>>| l.finish().map(|()| lane);
        let (claims, closed) = verify_with(&mut v, &parts.public(), open, close, None).unwrap();
        v.finish().unwrap();
        assert!(claims == proof.claims && closed == LaneResults { m: Some(Lane::M), trees_m: Some(Lane::TreesM) });
    }

    /// Spec test 1, and 6 on the honest proof: under each of the four combinations of the lanes' schedules the main
    /// and both lane NARGs and the pool at Mosaic's intake are the same, entry for entry, and every verifier schedule
    /// accepts the proof with the same slot claims.
    fn schedules_agree(parts: &ProverInputs, what: &str) {
        assert!(has_m_lane(&parts.params) && has_trees_m_lane(&parts.params), "{what}: an M table");
        let (d, lanes) = (digest(parts), lanes());
        let reference = prove_until(parts, &d, Schedules::both(Inline), lanes, None);
        assert!(reference.1.m.as_ref().is_some_and(|l| !l.is_empty()), "{what}: an M lane NARG");
        assert!(reference.1.trees_m.as_ref().is_some_and(|l| !l.is_empty()), "{what}: a Trees M lane NARG");
        for schedules in ALL_SCHEDULES {
            let other = prove_until(parts, &d, schedules, lanes, None);
            assert!(other.0 == reference.0, "{what} {schedules:?}: the main NARGs differ");
            assert!(other.1 == reference.1, "{what} {schedules:?}: the lane NARGs differ");
            assert!(other.2 == reference.2, "{what} {schedules:?}: the pools at Mosaic's intake differ");
        }
        let proof = prove_all(parts, &d, Schedules::both(Concurrent), lanes);
        assert!(proof.main.starts_with(&reference.0) && proof.lanes == reference.1);
        for schedules in ALL_SCHEDULES {
            let claims = verify_as(parts, &d, &proof.main, proof.lanes.sections(), schedules, lanes)
                .unwrap_or_else(|e| panic!("{what}: the {schedules:?} verifier rejects the honest proof: {e:?}"));
            assert!(claims == proof.claims, "{what}: the {schedules:?} verifier's slot claims");
        }
        verify_with_closes_each_lane(parts, &d, &proof);
        eprintln!(
            "lanes {what}: main NARG {} bytes, M lane NARG {} bytes, Trees M lane NARG {} bytes, {} committed claims at Mosaic, the same under all four schedules",
            proof.main.len(),
            proof.lanes.m.as_ref().map_or(0, Vec::len),
            proof.lanes.trees_m.as_ref().map_or(0, Vec::len),
            reference.2.committed().len()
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

    /// Spec test 2 of the M lane: in the inline schedule, the main pool at DL-B's intake still holds every claim the
    /// lane pushed, in its order (no stage between the fork and the join took one), and splicing the lane's own pool
    /// into the concurrent schedule's pool at the join gives that pool. The lane's σ_M is the main transcript's first
    /// squeeze after the fork's label, and it is the σ_M the prover's fork squeezed.
    fn no_stage_before_the_join_takes_an_m_claim(parts: &ProverInputs, what: &str) {
        let d = digest(parts);
        let mut tr = jt::prover(&d);
        tr.label(jt::M_LANE_FORK);
        let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
        let own = prove_m_lane(&sigma, &parts.public(), &parts.witness(), None).expect("the lane proves").pool.expect("the lane's own pool");
        assert!(!own.committed().is_empty() && !own.virtual_claims().is_empty(), "{what}: the M block's claims");
        let (_, _, at_dl_b) = prove_until(parts, &d, Schedules::both(Inline), lanes(), Some("dl_b"));
        assert!(seeds::seen(&sigma), "{what}: the prover's fork squeezed another σ_M");
        assert!(m_entries(at_dl_b.committed()) == own.committed(), "{what}: committed M claims at DL-B's intake");
        assert!(m_entries(at_dl_b.virtual_claims()) == own.virtual_claims(), "{what}: virtual M claims at DL-B's intake");
        let (_, _, mut at_join) = prove_until(parts, &d, Schedules::both(Concurrent), lanes(), Some("join"));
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

    /// Spec tests 2, 4 and 5 of the Trees M lane. σ_TM is the main transcript's squeeze after the fork's label, the
    /// transcript replayed through DL-B (κ_4, or e_P with a pair table), and it is the σ_TM the prover's fork squeezed.
    /// The lane's own pool holds only committed claims: one per bit of Trees M's address on M.T, and with design C one
    /// per bit of the pair tree's on P.T. In the inline schedule the main pool at the Trees M join's intake holds them
    /// as DL-B's last entries, in order (no stage between the fork and the join took one); the concurrent schedule's
    /// pool there holds none of them, and splicing the lane's pool at `tag::DL_B` gives the inline one. The fork takes
    /// Trees M's input once, and a lane pool that still holds one is not spliced.
    fn no_stage_before_the_trees_m_join_takes_a_tree_claim(parts: &ProverInputs, pair: bool, what: &str) {
        let (d, public, witness) = (digest(parts), parts.public(), parts.witness());
        let mut tr = jt::prover(&d);
        let (mut at_fork, _) = prove_scheduled(&mut tr, &public, &witness, Schedules::both(Inline), || Some(lanes()), Some("trees_m_fork")).expect("the frontend proves through DL-B");
        let mut pending = Pool::default();
        pending.set_trees_m(at_fork.clone().take_trees_m().expect("DL-B left Trees M's input"));
        assert!(Pool::default().splice(tag::DL_B, pending).is_err(), "{what}: a lane pool with Trees M's input splices");
        let input = at_fork.take_trees_m().expect("DL-B left Trees M's input");
        assert!(at_fork.take_trees_m().is_err(), "{what}: Trees M's input is taken once");
        assert_eq!(input.pair_addr.is_some(), pair, "{what}: the pair table's tree runs exactly with design C");
        tr.label(jt::TREES_M_LANE_FORK);
        let sigma = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
        let own = prove_trees_m_lane(&sigma, &public, &witness, &input, None).expect("the lane proves").pool.expect("the lane's own pool");
        let on = |c: Component| own.committed().iter().filter(|(t, claim)| *t == tag::DL_B && claim.poly == Poly::Committed(c)).count();
        let pair_bits = input.pair_addr.as_ref().map_or(0, |p| p.bits.len());
        assert!(own.virtual_claims().is_empty(), "{what}: the lane makes no virtual claim");
        assert_eq!((on(Component::MT), on(Component::PT), own.committed().len()), (input.addr.bits.len(), pair_bits, input.addr.bits.len() + pair_bits), "{what}: the trees' claims");
        let (_, _, at_join) = prove_until(parts, &d, Schedules::both(Inline), lanes(), Some("trees_m_join"));
        assert!(seeds::seen(&sigma), "{what}: the prover's fork squeezed another σ_TM");
        let inline = dl_b_entries(at_join.committed());
        assert!(inline.ends_with(own.committed()), "{what}: the trees' claims are DL-B's last entries at the join's intake");
        let (_, _, mut concurrent) = prove_until(parts, &d, Schedules { m: Inline, trees_m: Concurrent }, lanes(), Some("trees_m_join"));
        assert!(dl_b_entries(concurrent.committed()) == inline[..inline.len() - own.committed().len()], "{what}: the concurrent pool holds no tree claim at the join");
        concurrent.splice(tag::DL_B, own).expect("the lane's pool splices");
        assert!(concurrent == at_join, "{what}: the spliced pool is the inline schedule's at the join's intake");
    }

    #[test]
    fn no_stage_before_the_trees_m_join_takes_a_tree_claim_on_the_full_set() {
        no_stage_before_the_trees_m_join_takes_a_tree_claim(&full_set(), false, "full set n = 17");
    }

    #[test]
    fn no_stage_before_the_trees_m_join_takes_a_tree_claim_on_design_c() {
        no_stage_before_the_trees_m_join_takes_a_tree_claim(&design_c(), true, "design C n = 17");
    }

    /// Spec test 3 at the frontend: without an M table there are no lanes, the schedules are moot (the same bytes),
    /// and a lane section of either lane is refused. The bytes against the base revision:
    /// `i1_02_per_role_mixed_statement_known_answer` (a P = 0 program) and the corpus' P = 0 entries.
    #[test]
    fn no_m_table_no_lane() {
        let parts = no_table();
        assert!(!has_m_lane(&parts.params) && !has_trees_m_lane(&parts.params));
        let (d, lanes) = (digest(&parts), lanes());
        let proof = prove_all(&parts, &d, Schedules::both(Concurrent), lanes);
        assert!(proof.lanes == LaneNargs::default());
        assert!(prove_all(&parts, &d, Schedules::both(Inline), lanes).main == proof.main);
        let (mut v, mut opened) = (jt::verifier(&d, &proof.main), false);
        let open = |_: Lane, seed: &[u8; 64]| {
            opened = true;
            jt::m_lane_verifier(seed, &[])
        };
        let (claims, closed) = verify_with(&mut v, &parts.public(), open, |_, _| Ok(()), None).unwrap();
        assert!(claims == proof.claims && closed == LaneResults::default() && !opened, "no lane opened or closed");
        for schedules in ALL_SCHEDULES {
            assert!(verify_as(&parts, &d, &proof.main, LaneSections::default(), schedules, lanes).expect("the proof verifies") == proof.claims);
            for (sections, error) in [
                (LaneSections { m: Some(&[]), trees_m: None, keccak: None, mldsa: None }, "an M lane section exactly with an M table"),
                (LaneSections { m: None, trees_m: Some(&[]), keccak: None, mldsa: None }, "a Trees M lane section exactly with an M table"),
            ] {
                assert_eq!(verify_as(&parts, &d, &proof.main, sections, schedules, lanes).err(), Some(Error::Decode(error)));
            }
        }
    }

    /// Spec tests 6 and 7 at the frontend, for both lanes: each rejection, under all four verifier schedules, with
    /// the same error. δ_M is the main NARG's last 4 elements before DL-B, δ_TM its last 4 before Mosaic. Another proof
    /// of the same statement is the frontend on a transcript with another commitment before it (so other seeds).
    fn lane_rejections_agree_across_verifier_schedules(parts: &ProverInputs, what: &str) {
        let (d, lanes) = (digest(parts), lanes());
        let proof = prove_all(parts, &d, Schedules::both(Concurrent), lanes);
        let (m, trees_m) = (proof.lanes.m.clone().expect("an M lane"), proof.lanes.trees_m.clone().expect("a Trees M lane"));
        let (before_dl_b, _, _) = prove_until(parts, &d, Schedules::both(Concurrent), lanes, Some("dl_b"));
        let (before_mosaic, _, _) = prove_until(parts, &d, Schedules::both(Concurrent), lanes, None);
        assert!(proof.main.starts_with(&before_dl_b) && proof.main.starts_with(&before_mosaic));
        let flipped_at = |at: usize| {
            let mut main = proof.main.clone();
            main[at] ^= 1;
            main
        };
        let other = prove_all(parts, &statement_digest(&[1; 32], &[0; 32], &parts.statement), Schedules::both(Concurrent), lanes).lanes;
        let (other_m, other_trees_m) = (other.m.expect("an M lane"), other.trees_m.expect("a Trees M lane"));
        assert!(other_m != m && other_trees_m != trees_m, "another proof's lane NARGs");
        let with = |m: Option<Vec<u8>>, trees_m: Option<Vec<u8>>| (m, trees_m);
        let honest = || with(Some(m.clone()), Some(trees_m.clone()));
        let tree_layer = if parts.params.lp != NO_TABLE { "Trees M pair: product tree layer" } else { "Trees M: product tree layer" };
        let flipped_lane = |at: usize| {
            let mut lane = trees_m.clone();
            lane[at] ^= 1;
            lane
        };
        // The lane NARG ends with the last tree's last layer message (two K elements), its σ grinding nonce (at most 10
        // bytes) and its n leaf values (16 bytes each, one per bit column). The last leaf value flipped fails the leaf
        // opening; the byte 16 · (n + 1) before the end is in that layer message's second element.
        let forged_leaf = flipped_lane(trees_m.len() - 16);
        let forged_layer = flipped_lane(trees_m.len() - 16 * (parts.params.n + 1));
        let cases = [
            ("δ′_M flipped by one bit", flipped_at(before_dl_b.len() - 16 * jt::M_LANE_ELEMENTS), honest(), Some(Error::Reject("the M lane's digest"))),
            ("a byte appended to the M lane NARG", proof.main.clone(), with(Some([&m[..], &[0]].concat()), Some(trees_m.clone())), Some(Error::Decode("trailing bytes"))),
            ("a byte removed from the M lane NARG", proof.main.clone(), with(Some(m[..m.len() - 1].to_vec()), Some(trees_m.clone())), None),
            ("the M lane NARG of another proof of the same statement", proof.main.clone(), with(Some(other_m.clone()), Some(trees_m.clone())), None),
            ("no M lane NARG with an M table", proof.main.clone(), with(None, Some(trees_m.clone())), Some(Error::Decode("an M lane section exactly with an M table"))),
            ("δ′_TM flipped by one bit", flipped_at(before_mosaic.len() - 16 * jt::M_LANE_ELEMENTS), honest(), Some(Error::Reject("the Trees M lane's digest"))),
            ("a byte appended to the Trees M lane NARG", proof.main.clone(), with(Some(m.clone()), Some([&trees_m[..], &[0]].concat())), Some(Error::Decode("trailing bytes"))),
            ("a byte removed from the Trees M lane NARG", proof.main.clone(), with(Some(m.clone()), Some(trees_m[..trees_m.len() - 1].to_vec())), None),
            ("the Trees M lane NARG of another proof of the same statement", proof.main.clone(), with(Some(m.clone()), Some(other_trees_m.clone())), None),
            ("no Trees M lane NARG with an M table", proof.main.clone(), with(Some(m.clone()), None), Some(Error::Decode("a Trees M lane section exactly with an M table"))),
            ("the two lane NARGs swapped", proof.main.clone(), with(Some(trees_m.clone()), Some(m.clone())), None),
            ("a forged leaf value of the last tree in the Trees M lane NARG", proof.main.clone(), with(Some(m.clone()), Some(forged_leaf)), Some(Error::Reject("product tree leaf opening"))),
            ("a forged layer message of the last tree in the Trees M lane NARG", proof.main.clone(), with(Some(m.clone()), Some(forged_layer)), Some(Error::Reject(tree_layer))),
        ];
        for (case, main, (m, trees_m), want) in cases {
            let sections = LaneSections { m: m.as_deref(), trees_m: trees_m.as_deref(), keccak: None, mldsa: None };
            let errors: Vec<Option<Error>> = ALL_SCHEDULES.iter().map(|&s| verify_as(parts, &d, &main, sections, s, lanes).err()).collect();
            assert!(errors[0].is_some(), "{what}: {case}: accepted");
            assert!(errors.iter().all(|e| *e == errors[0]), "{what}: {case}: the verifier schedules disagree: {errors:?}");
            if want.is_some() {
                assert_eq!(errors[0], want, "{what}: {case}");
            }
            eprintln!("lanes {what}: {case}: rejected under all four schedules: {:?}", errors[0]);
        }
    }

    #[test]
    fn lane_rejections_agree_across_verifier_schedules_on_the_full_set() {
        lane_rejections_agree_across_verifier_schedules(&full_set(), "full set n = 17");
    }

    #[test]
    fn lane_rejections_agree_across_verifier_schedules_on_design_c() {
        lane_rejections_agree_across_verifier_schedules(&design_c(), "design C n = 17");
    }

    /// Spec test 10: a one-thread lanes' pool proves and verifies both lanes beside a one-thread main pool (each join
    /// blocks the main pool's only worker; the lanes queue nothing to it), with the bytes of the default pools.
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
        let proof = main.install(|| prove_all(&parts, &d, Schedules::both(Concurrent), &lane));
        let reference = prove_all(&parts, &d, Schedules::both(Inline), lanes());
        assert!(proof.main == reference.main && proof.lanes == reference.lanes && proof.claims == reference.claims);
        let claims = main
            .install(|| verify_as(&parts, &d, &proof.main, proof.lanes.sections(), Schedules::both(Concurrent), &lane))
            .expect("the one-thread lanes verify");
        assert!(claims == proof.claims);
    }

    /// The concurrent schedules without their pool run both lanes inline, with the inline schedule's bytes, pool and
    /// slot claims, on prover and verifier: when the pool cannot be had, and when the caller is the lanes' pool's own
    /// (here only) worker, which would otherwise wait for itself.
    #[test]
    fn the_concurrent_schedule_falls_back_to_inline() {
        let parts = full_set();
        let (d, public, witness) = (digest(&parts), parts.public(), parts.witness());
        let reference = prove_all(&parts, &d, Schedules::both(Inline), lanes());
        let mut tr = jt::prover(&d);
        let (pool, nargs) = prove_scheduled(&mut tr, &public, &witness, Schedules::both(Concurrent), || None, None).expect("the frontend proves");
        let claims = mosaic::prove(&mut tr, &public, &witness, pool).expect("Mosaic proves");
        assert!(tr.narg() == &reference.main[..] && nargs == reference.lanes && claims == reference.claims, "without a pool");
        let mut v = jt::verifier(&d, &reference.main);
        let verified = verify_lane_sections(&mut v, &public, reference.lanes.sections(), Schedules::both(Concurrent), || None).expect("the frontend verifies");
        v.finish().expect("the verifier reads the whole NARG");
        assert!(verified == reference.claims, "without a pool: the slot claims");
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).stack_size(workers::WORKER_STACK_BYTES).build().unwrap();
        let proof = one.install(|| prove_all(&parts, &d, Schedules::both(Concurrent), &one));
        assert!(proof.main == reference.main && proof.lanes == reference.lanes && proof.claims == reference.claims, "on the lanes' worker");
        let claims = one
            .install(|| verify_as(&parts, &d, &proof.main, proof.lanes.sections(), Schedules::both(Concurrent), &one))
            .expect("the frontend verifies on the lanes' worker");
        assert!(claims == reference.claims, "on the lanes' worker: the slot claims");
    }

    /// The public entry points ask for the lanes' pool once per lane that runs concurrently: twice, once or never with
    /// an M table (by the default or forced schedules), never without one.
    #[test]
    fn only_a_concurrent_lane_asks_for_the_lane_pool() {
        for (parts, what) in [(no_table(), "no M table"), (full_set(), "full set n = 17")] {
            let (d, public, witness) = (digest(&parts), parts.public(), parts.witness());
            let lane = has_m_lane(&parts.params);
            let asks = |m: Schedule, trees_m: Schedule| if lane { usize::from(m == Concurrent) + usize::from(trees_m == Concurrent) } else { 0 };
            let before = workers::requests::count();
            let mut tr = jt::prover(&d);
            let proof = prove(&mut tr, &public, &witness).expect("the frontend proves");
            let prover = asks(Schedule::prover(Lane::M, &parts.params), Schedule::prover(Lane::TreesM, &parts.params));
            assert_eq!(workers::requests::count() - before, prover, "{what}: the prover");
            let before = workers::requests::count();
            let mut v = jt::verifier(&d, tr.narg());
            assert!(verify(&mut v, &public, proof.lane_sections()).expect("the frontend verifies") == proof.claims);
            v.finish().expect("the verifier reads the whole NARG");
            assert_eq!(workers::requests::count() - before, asks(Schedule::verifier(Lane::M), Schedule::verifier(Lane::TreesM)), "{what}: the verifier");
            for schedules in ALL_SCHEDULES {
                let before = workers::requests::count();
                let mut tr = jt::prover(&d);
                prove_scheduled(&mut tr, &public, &witness, schedules, workers::m_lane, None).expect("the frontend proves");
                assert_eq!(workers::requests::count() - before, asks(schedules.m, schedules.trees_m), "{what}: the prover under {schedules:?}");
            }
        }
    }

    /// When the OS refuses a lane's thread (here the test seam), prover and verifier run that lane inline, the verifier
    /// with the transcript (and Trees M's input) it had handed off taken back: the inline schedule's bytes and claims.
    /// The seam refuses the first spawn, so each lane's case runs that lane alone concurrently.
    #[test]
    fn a_refused_lane_thread_runs_inline() {
        let parts = full_set();
        let d = digest(&parts);
        let reference = prove_all(&parts, &d, Schedules::both(Inline), lanes());
        let sections = reference.lanes.sections();
        for (which, schedules) in [("the M lane", Schedules { m: Concurrent, trees_m: Inline }), ("the Trees M lane", Schedules { m: Inline, trees_m: Concurrent })] {
            spawn_seam::fail_next();
            let proof = prove_all(&parts, &d, schedules, lanes());
            assert!(!spawn_seam::take(), "{which}: the prover's fork did not try to spawn");
            assert!(proof.main == reference.main && proof.lanes == reference.lanes && proof.claims == reference.claims, "{which}: the prover");
            let mut v = jt::verifier(&d, &reference.main);
            spawn_seam::fail_next();
            let open = |lane: Lane, seed: &[u8; 64]| match lane {
                Lane::M => jt::m_lane_verifier(seed, sections.m.unwrap()),
                Lane::TreesM => jt::trees_m_lane_verifier(seed, sections.trees_m.unwrap()),
            };
            let (claims, closed) =
                verify_scheduled(&mut v, &parts.public(), open, |_, l| l.finish().map(|()| 7), schedules, || Some(lanes()), None).expect("the verifier accepts");
            assert!(!spawn_seam::take(), "{which}: the verifier's fork did not try to spawn");
            v.finish().expect("the verifier reads the whole NARG");
            assert!(claims == reference.claims && closed == LaneResults { m: Some(7), trees_m: Some(7) }, "{which}: the verifier");
        }
    }

    /// A panic on a concurrent lane's verifier thread rejects with that lane's reason: the verifier returns an error,
    /// it does not panic. So does a panic on a lane the main chain never joins because it rejects first: here the main
    /// NARG ends right before that lane's digest at its join.
    #[test]
    fn a_panicking_lane_verifier_rejects() {
        let parts = full_set();
        let d = digest(&parts);
        let proof = prove_all(&parts, &d, Schedules::both(Inline), lanes());
        let sections = proof.lanes.sections();
        let (before_dl_b, _, _) = prove_until(&parts, &d, Schedules::both(Inline), lanes(), Some("dl_b"));
        let (before_mosaic, _, _) = prove_until(&parts, &d, Schedules::both(Inline), lanes(), None);
        let digest_at = |joined: &[u8]| joined.len() - 16 * jt::M_LANE_ELEMENTS;
        let cases = [
            (Lane::M, LANE_PANICKED, &proof.main[..]),
            (Lane::TreesM, TREES_M_LANE_PANICKED, &proof.main[..]),
            (Lane::M, LANE_PANICKED, &proof.main[..digest_at(&before_dl_b)]),
            (Lane::TreesM, TREES_M_LANE_PANICKED, &proof.main[..digest_at(&before_mosaic)]),
        ];
        for (panicking, reason, main) in cases {
            let mut v = jt::verifier(&d, main);
            let open = |lane: Lane, seed: &[u8; 64]| match lane {
                Lane::M => jt::m_lane_verifier(seed, sections.m.unwrap()),
                Lane::TreesM => jt::trees_m_lane_verifier(seed, sections.trees_m.unwrap()),
            };
            let close = |lane: Lane, l: jt::V<jt::VerifierState<'_>>| -> Result<()> {
                if lane == panicking {
                    panic!("a lane verifier bug (expected by this test)");
                }
                l.finish()
            };
            let out = verify_scheduled(&mut v, &parts.public(), open, close, Schedules::both(Concurrent), || Some(lanes()), None);
            assert_eq!(out.err(), Some(Error::Reject(reason)), "{panicking:?}, main NARG of {} bytes", main.len());
        }
    }

    /// `MAGNETAR_M_LANE` and `MAGNETAR_TREES_M_LANE` name a schedule; any other value is ignored.
    #[test]
    fn schedule_names() {
        assert_eq!((Lane::M.knob(), Lane::TreesM.knob()), ("MAGNETAR_M_LANE", "MAGNETAR_TREES_M_LANE"));
        assert_eq!(Schedule::named(Some("inline")), Some(Inline));
        assert_eq!(Schedule::named(Some("concurrent")), Some(Concurrent));
        for other in [None, Some(""), Some("garbage"), Some("Inline"), Some(" inline")] {
            assert_eq!(Schedule::named(other), None, "{other:?}");
        }
    }

    /// The prover's default schedule of each lane: inline below max(ℓ, ℓ′) = 12, else concurrent (unless the lane's
    /// variable forces one); the verifier's: concurrent for the M lane, inline for the Trees M lane.
    #[test]
    fn default_schedules() {
        let base = ProverInputs::stage_fixture(17).params;
        let at = |lane: Lane, l: usize, lp: usize| Schedule::prover(lane, &ProofParams { l, lp, ..base });
        for lane in [Lane::M, Lane::TreesM] {
            if std::env::var_os(lane.knob()).is_some() {
                continue;
            }
            assert_eq!(at(lane, 8, NO_TABLE), Inline);
            assert_eq!(at(lane, 11, 9), Inline);
            assert_eq!(at(lane, 12, NO_TABLE), Concurrent);
            assert_eq!(at(lane, 8, 15), Concurrent);
            assert_eq!(Schedule::verifier(lane), if lane == Lane::M { Concurrent } else { Inline });
        }
    }
}
