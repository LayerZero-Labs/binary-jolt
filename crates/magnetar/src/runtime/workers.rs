//! The prover's rayon pools: worker stacks of [`WORKER_STACK_BYTES`] (rare rayon worker stack overflows at
//! n = 27, about 1 in 13 runs).
//!
//! Rayon's workers get 2 MiB stacks by default. A worker blocked in `join` runs stolen jobs on its own stack, and a
//! stolen job that blocks in turn steals again, so the chain of nested jobs on one worker stack is bounded by timing
//! only; it grows with the number of jobs, hence with the trace. Each link costs the frames between a job's entry and
//! its blocking `join`: up to about 0.5 MiB in this build (Akita's join and fold helpers measured at 256 to 512 KiB,
//! the frontend's closures at 40 to 86 KiB; `twist::register::address_mles`, which needed over 1 MiB on its own,
//! keeps its sums on the heap). Every pool has 64 MiB worker stacks: 32 times rayon's default for the same chains. A
//! thread's stack pages are committed only when touched, so the reservation costs address space (64 MiB per worker),
//! not memory. The prover's pool has rayon's default worker count (RAYON_NUM_THREADS, else the deprecated
//! RAYON_RS_NUM_CPUS, else the logical CPUs); the per-core pool and the companion have [`core_threads`] (the same
//! variables, else one per physical core on Linux, else the logical CPUs); the lanes' pool has [`m_lane_threads`].
//! Proof bytes do not depend on the pools.
//!
//! What runs on the prover's pool ([`pool`], workers `magnetar-prover-N`), each entry point through [`install`]:
//! - [`crate::zkvm::prover::e2e::prove`] and
//!   [`crate::zkvm::prover::e2e::verify_unadmitted`] (so [`crate::zkvm::prover::e2e::verify`]);
//! - the assembly before the proof: [`crate::zkvm::prover::assemble::Preprocessed`]'s `full` and `committed` (the program
//!   key) and its assembly of the parts (the honest run, the planes; `parts_from_elf*` run through it),
//!   [`crate::zkvm::prover::keygen::program_key_committed`] (C_P), [`crate::zkvm::prover::slots::precommit`] (C_T), and the backends' key
//!   generation (`Pcs::prover_key` and `verifier_key` of Akita and grouped Akita; WHIR's and flock's keys re-derive
//!   their parameters from the layout and run no rayon work);
//! - the backends' preparations beside Mosaic (`pcs::seam::alongside`), as jobs of a scope on this pool.
//!
//! A nested [`install`] runs in place.
//!
//! Liveness holds for any number of proofs at once in one process (a server, the test harness), with or without an M
//! table, and for any pool sizes. Rayon's own waits (`join`, `scope`, so `alongside`'s for its preparations, and a
//! cross-pool `install` from a worker) cannot deadlock: the waiting worker runs other jobs of its pool meanwhile
//! (rayon's `find_work`: its own deque, then the other workers', then the injected ones, another proof's whole stage
//! included), each on top of its stack, and each of them finishes. A wait outside rayon runs nothing: what it waits for
//! must finish without the workers of any pool that can be stuck, since a worker stacked with several proofs' jobs
//! holds work beneath the job on top. The rule: a thread waits outside rayon only for work on a pool below its own, in
//! the order prover's pool, then the per-core and lanes' pools, then the companion pool, whose jobs never wait outside
//! rayon. The waits outside rayon:
//! - DL-B's joint stage ([`crate::subprotocols::dl::prove_broadcast_joint`], on the per-core pool) waits for its
//!   companion's next round message, a job it queued to the companion pool ([`companion`], workers
//!   `magnetar-companion-N`). That pool runs only such jobs, and each only computes: outside rayon it waits on no other
//!   job, thread or pool (at most, briefly, on a lock of the last item), so the pool's workers are never stuck and the
//!   job runs whatever the other pools and proofs do. Without that pool (its threads refused), or on one of its
//!   workers, the stage runs its companion on its own thread between its rounds.
//! - A lane's join: a worker of the prover's pool (or the frontend's caller) joins the lane's thread, which waits in
//!   `install` for the lane on the lanes' pool; a lane waits outside rayon on nothing and queues nothing to the
//!   prover's pool.
//! - A thread outside every pool (the prover's caller, a lane's thread) waits in `install` for its job.
//! - A lock, or a value's lazy initialization, that a job of this proof or another can also ask for (proofs at once may
//!   share their inputs): it is held only around work that runs no rayon job, since a worker waiting in rayon while it
//!   holds one could take such a job and wait beneath itself. The values computed in parallel are computed first and
//!   stored after ([`crate::zkvm::witness::Planes::tail_chunks`], Akita's setup memo, the table pool's store). Shared
//!   read guards are the exception: the trace's planes and columns are read under an `RwLock` across stages, and
//!   readers never wait for each other; the lock is written only to release them, with `try_write`, which never waits.
//!
//! The frontend runs its memory-bound stages on the per-core pool ([`cores`], workers `magnetar-core-N`) through
//! [`install_on_cores`]: the stage's thread, a worker of the prover's pool, waits in rayon's cross-pool `install`, and
//! the stage queues nothing to the prover's pool, so the rule above holds. When the two
//! pools would have the same worker count (RAYON_NUM_THREADS set, no SMT, or no topology to read) there is one pool:
//! [`cores`] is [`pool`]. It is [`pool`] too when the per-core pool cannot be built (the OS or a container's limit
//! refusing its threads): the build is tried once, and the stages then run on the prover's pool. The moved work keeps
//! the calling thread's measurement depth ([`install_on_cores`]); the frontend also hands it the caller's
//! padding-aware switch. The seam ([`crate::pcs::seam::prove_slots`]) runs the openings there too when it is called on
//! the prover's pool, outside tests; called from another thread (the backends' tests), it opens on that thread.
//!
//! Which steps of a proof run on the per-core pool is [`on_cores`]'s rule, one term per [`Step`]: the memory-bound
//! stages and the openings at every trace size, and also the witness (after the honest run, which gives the size), the
//! commitment, the compute-bound stages and Mosaic for a trace of at most 2^[`SMALL_TRACE_LOG`] cycles; on AMD's cores
//! ([`amd_cores`]) the witness, the commitment and Mosaic at every size. The assembly moves the witness's steps and the
//! frontend a compute-bound stage outside tests only, and the seam moves the commitment and Mosaic (with the backends'
//! preparations beside it) only from the prover's pool and outside tests, as it does the openings: the tests' hooks on
//! the transcript and the sumchecks are thread-locals of the calling thread. The seam reads the trace's size from the
//! per-proof slots and hands it to Mosaic's step ([`with_trace_log`]).
//!
//! The M lane and the Trees M lane ([`crate::zkvm::prover::frontend`], specs/binary-jolt/jolt/J13-fs.md J13.2) run the
//! M block, and later Trees M, beside the main chain on a third pool, [`m_lane`] (workers `magnetar-m-lane-N`,
//! [`m_lane_threads`] of them), which both lanes share: the M lane joins before DL-B and the Trees M lane forks after
//! it, so they never hold the pool at once. For each, the frontend spawns a scoped thread that installs the lane there,
//! and the join blocks one worker of the prover's pool on that thread. A lane queues no work to the prover's pool, so
//! the rule above holds, with one worker too. Inside a lane `rayon::current_num_threads()` is the pool's k (the M
//! lane's proof-of-work search included, whose least nonce does not depend on the thread count). The frontend asks for
//! the pool only for a proof with an M table, once per lane under the concurrent schedule; when the pool or its thread
//! cannot be had (an unusable `MAGNETAR_M_LANE_THREADS`, the OS refusing a thread), or the caller is one of the pool's
//! own workers, the lane runs inline at its serial place, with the same bytes: the M block on the calling thread, Trees
//! M on the per-core pool.
//!
//! Trees M is memory-bound like Trees A, but its concurrent lane stays on the lanes' pool rather than the per-core
//! one. It runs beside the register Twist and DL-C (the per-core pool up to 2^[`SMALL_TRACE_LOG`] cycles, the prover's
//! pool above) and beside Shout (per-core pool): on the per-core pool it would split those workers with the stages
//! beside it, and beside the register Twist on the prover's pool it would put [`core_threads`] runnable workers next to
//! the logical CPUs' instead of k. On a pool of its own neither chain runs the other's jobs, and k (24 on 96 CPUs) was
//! tuned beside a main chain on every logical CPU, a busier neighbour than either pool is now. Inline, Trees M runs
//! right after DL-B on the per-core pool, as Trees A does.

use std::sync::OnceLock;

/// The stack of each worker of the prover's pools.
pub const WORKER_STACK_BYTES: usize = 64 << 20;

fn builder(name: &'static str) -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new().stack_size(WORKER_STACK_BYTES).thread_name(move |i| format!("{name}-{i}"))
}

fn build(name: &'static str) -> rayon::ThreadPool {
    builder(name).build().expect("a rayon pool of the prover")
}

/// The worker count of the per-core pool ([`cores`]) and of the companion: the count rayon takes for the prover's pool
/// from the environment, when there is one (`RAYON_NUM_THREADS` when it is a positive integer; unless it is 0, the
/// deprecated `RAYON_RS_NUM_CPUS` when that is), else the physical cores in the process's affinity mask (Linux, read
/// from sysfs; at most the logical CPUs that `available_parallelism` reports, so a cgroup's CPU quota still caps it),
/// else the logical CPUs.
///
/// One worker per core for the memory-bound stages: with a worker on each SMT sibling, rayon's workers spend much of
/// their time stealing from each other or parking instead of computing, and the siblings add no throughput to those
/// stages. The compute-bound stages keep a worker per logical CPU, which they use. The lanes' pool's size does not
/// follow this count ([`m_lane_threads`]).
pub fn core_threads() -> usize {
    let (knob, legacy) = (std::env::var("RAYON_NUM_THREADS").ok(), std::env::var("RAYON_RS_NUM_CPUS").ok());
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    pool_size(knob.as_deref(), legacy.as_deref(), affinity::physical_cores(), cpus)
}

/// [`core_threads`] of `RAYON_NUM_THREADS` (`knob`), `RAYON_RS_NUM_CPUS` (`legacy`), the physical cores and the logical
/// CPUs, the environment read as rayon-core reads it for a pool of its default size.
fn pool_size(knob: Option<&str>, legacy: Option<&str>, cores: Option<usize>, cpus: usize) -> usize {
    let count = |v: Option<&str>| v.and_then(|v| v.parse::<usize>().ok());
    let explicit = match count(knob) {
        Some(0) => None,
        Some(n) => Some(n),
        None => count(legacy).filter(|&n| n > 0),
    };
    explicit.unwrap_or_else(|| cores.map_or(cpus, |c| c.clamp(1, cpus)))
}

/// The prover's pool, built on first use.
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| build("magnetar-prover"))
}

/// The per-core pool, built on first use: [`core_threads`] workers `magnetar-core-N`, for the memory-bound stages
/// ([`install_on_cores`]). It is [`pool`] itself when the two would have the same worker count, and when the per-core
/// pool cannot be built (a failed build is not retried).
pub fn cores() -> &'static rayon::ThreadPool {
    static CORES: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    CORES
        .get_or_init(|| {
            own_cores(core_threads(), pool().current_num_threads(), |k| builder("magnetar-core").num_threads(k).build())
        })
        .as_ref()
        .unwrap_or_else(|| pool())
}

/// The per-core pool of `k` workers beside a prover's pool of `prover` workers: none when the counts agree or when
/// `build` fails (with a note on stderr).
fn own_cores(
    k: usize,
    prover: usize,
    build: impl FnOnce(usize) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>,
) -> Option<rayon::ThreadPool> {
    if k == prover {
        return None;
    }
    build(k)
        .map_err(|e| eprintln!("the per-core pool ({k} workers) cannot be built ({e}): those stages run on the prover's pool"))
        .ok()
}

/// The joint stages' companion pool, built on first use: the companion's work is as heavy as the stage's round work it
/// runs beside (a pass over the planes per round), and that stage (DL-B) runs on the per-core pool, so it gets the same
/// worker count, [`core_threads`]. Its jobs are the companions' rounds, which never wait outside rayon. `None` when it
/// cannot be built (the OS or a container's limit refusing its threads; with a note on stderr, not retried): the
/// companions then run on their stages' threads.
pub fn companion() -> Option<&'static rayon::ThreadPool> {
    static COMPANION: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    COMPANION
        .get_or_init(|| {
            let k = core_threads();
            builder("magnetar-companion")
                .num_threads(k)
                .build()
                .map_err(|e| eprintln!("the companion pool ({k} workers) cannot be built ({e}): the joint stages run their companions on their own threads"))
                .ok()
        })
        .as_ref()
}

/// The lanes' pool (the M lane's and the Trees M lane's), built on first use: [`m_lane_threads`] workers
/// `magnetar-m-lane-N`, unpinned unless
/// `MAGNETAR_M_LANE_PIN=1` (Linux: each worker's affinity set to the last L3 domains, cut down to the builder's
/// affinity mask, that hold k CPUs). `None` when it cannot be built (an unusable
/// `MAGNETAR_M_LANE_THREADS`, or the OS refusing its threads); a failed build is not retried.
pub fn m_lane() -> Option<&'static rayon::ThreadPool> {
    static LANE: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    #[cfg(all(test, feature = "pcs-whir"))]
    requests::record();
    LANE.get_or_init(|| {
        let k = m_lane_threads()?;
        let lane = builder("magnetar-m-lane").num_threads(k);
        let lane = match pinned_cpus(k) {
            Some(cpus) => lane.start_handler(move |_| {
                if let Err(e) = affinity::pin(&cpus) {
                    pin_note(&format!("sched_setaffinity failed ({e}): that worker runs unpinned"));
                }
            }),
            None => lane,
        };
        lane.build().ok()
    })
    .as_ref()
}

/// The M lane uses a quarter of the available CPUs, with a minimum of four. On Apple Silicon it can
/// use up to eight workers from half the CPUs to keep BitZ grinding off the main chain's critical path.
/// `MAGNETAR_M_LANE_THREADS` overrides the default. N counts logical CPUs, independently of the per-core count
/// ([`core_threads`]). `None` for a value that is not a positive integer (with a note on stderr the first time).
pub fn m_lane_threads() -> Option<usize> {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let knob = std::env::var("MAGNETAR_M_LANE_THREADS").ok();
    let k = lane_threads(knob.as_deref(), cpus);
    if let (Some(knob), None) = (&knob, k) {
        static NOTED: std::sync::Once = std::sync::Once::new();
        NOTED.call_once(|| eprintln!("MAGNETAR_M_LANE_THREADS={knob:?} is not a positive integer: the M lane runs inline"));
    }
    k
}

fn lane_threads(knob: Option<&str>, cpus: usize) -> Option<usize> {
    match knob {
        Some(v) => v.trim().parse::<usize>().ok().filter(|&k| k > 0),
        None => {
            let workers = (cpus / 4).max(4);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let workers = workers.max((cpus / 2).min(8));
            Some(workers)
        }
    }
}

/// Test support: how often this thread asked for the lanes' pool (read by the WHIR-built frontend tests).
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) mod requests {
    use std::cell::Cell;

    thread_local! {
        static ASKED: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn record() {
        ASKED.with(|n| n.set(n.get() + 1));
    }

    /// The requests for the lanes' pool on this thread so far.
    pub(crate) fn count() -> usize {
        ASKED.with(Cell::get)
    }
}

/// The CPUs the lane's workers are pinned to: none unless `MAGNETAR_M_LANE_PIN=1`. With it, the last L3 domains, each
/// cut down to the calling thread's affinity mask (`sched_getaffinity`), that together hold at least k CPUs, so the
/// workers stay inside a mask set by `taskset` or a cpuset. None, with a note on stderr, off Linux, when a call fails
/// or a domain cannot be read, or when the mask holds fewer than k CPUs.
fn pinned_cpus(k: usize) -> Option<Vec<usize>> {
    if std::env::var("MAGNETAR_M_LANE_PIN").ok().as_deref() != Some("1") {
        return None;
    }
    affinity::last_l3_domains(k).inspect_err(|why| pin_note(&format!("{why}: the M lane runs unpinned"))).ok()
}

/// Writes `MAGNETAR_M_LANE_PIN=1: {note}` on stderr, the first time pinning does not happen.
fn pin_note(note: &str) {
    static NOTED: std::sync::Once = std::sync::Once::new();
    NOTED.call_once(|| eprintln!("MAGNETAR_M_LANE_PIN=1: {note}"));
}

#[cfg(target_os = "linux")]
mod affinity {
    use std::io;

    /// A CPU list as sysfs writes it ("0-15,48-63").
    pub(super) fn parse_list(s: &str) -> Option<Vec<usize>> {
        let mut out = Vec::new();
        for part in s.trim().split(',').filter(|p| !p.is_empty()) {
            match part.split_once('-') {
                Some((a, b)) => out.extend(a.parse::<usize>().ok()?..=b.parse::<usize>().ok()?),
                None => out.push(part.parse().ok()?),
            }
        }
        Some(out)
    }

    /// The CPUs in the calling thread's affinity mask, ascending.
    pub(super) fn allowed() -> io::Result<Vec<usize>> {
        // SAFETY: a zeroed cpu_set_t is the empty set; sched_getaffinity(0, ..) writes the calling thread's mask into
        // it, within the size given, and CPU_ISSET reads it for CPUs below CPU_SETSIZE.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok((0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect())
        }
    }

    /// The physical cores that hold the CPUs in the calling thread's affinity mask: the distinct sibling sets
    /// (`cpuN/topology/core_cpus_list`, `thread_siblings_list` before Linux 5.7) of those CPUs. None when the mask or a
    /// CPU's set cannot be read.
    pub(super) fn physical_cores() -> Option<usize> {
        let mut cores = Vec::new();
        for cpu in allowed().ok()? {
            let dir = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            let siblings = ["core_cpus_list", "thread_siblings_list"]
                .iter()
                .find_map(|f| std::fs::read_to_string(format!("{dir}/{f}")).ok())
                .and_then(|s| parse_list(&s))?;
            cores.push(siblings.into_iter().min()?);
        }
        cores.sort_unstable();
        cores.dedup();
        (!cores.is_empty()).then_some(cores.len())
    }

    /// The last L3 domains (`cpuN/cache/index3/shared_cpu_list` of the CPUs in the calling thread's affinity mask),
    /// cut down to that mask, that hold at least `k` CPUs; an error says why there are none.
    pub(super) fn last_l3_domains(k: usize) -> Result<Vec<usize>, String> {
        let allowed = allowed().map_err(|e| format!("sched_getaffinity failed ({e})"))?;
        let mut domains = Vec::new();
        for cpu in &allowed {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
            let list = std::fs::read_to_string(&path).ok().and_then(|s| parse_list(&s));
            domains.push(list.ok_or_else(|| format!("{path} cannot be read"))?);
        }
        choose(domains, &allowed, k)
    }

    /// The last of `domains` (ordered by first CPU, duplicates dropped), each cut down to `allowed`, that together hold
    /// at least `k` CPUs, ascending; an error when `allowed` holds fewer than `k` of the domains' CPUs.
    pub(super) fn choose(mut domains: Vec<Vec<usize>>, allowed: &[usize], k: usize) -> Result<Vec<usize>, String> {
        domains.sort_unstable();
        domains.dedup();
        for d in &mut domains {
            d.retain(|c| allowed.contains(c));
        }
        domains.retain(|d| !d.is_empty());
        domains.sort_unstable_by_key(|d| d[0]);
        let mut out = Vec::new();
        for d in domains.iter().rev() {
            if out.len() >= k {
                break;
            }
            out.extend(d);
        }
        if out.len() < k {
            return Err(format!("the affinity mask holds {} CPUs, fewer than the lane's {k} workers", out.len()));
        }
        out.sort_unstable();
        Ok(out)
    }

    /// Sets the calling thread's affinity to `cpus`.
    pub(super) fn pin(cpus: &[usize]) -> io::Result<()> {
        // SAFETY: a zeroed cpu_set_t is the empty set; CPU_SET writes within it for CPUs below CPU_SETSIZE, and
        // sched_setaffinity(0, ..) reads the set for the calling thread only.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus.iter().filter(|&&c| c < libc::CPU_SETSIZE as usize) {
                libc::CPU_SET(c, &mut set);
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

#[cfg(not(target_os = "linux"))]
mod affinity {
    /// Off Linux the core topology is not read: the pools keep rayon's default.
    pub(super) fn physical_cores() -> Option<usize> {
        None
    }

    /// No L3 domains to pin to off Linux.
    pub(super) fn last_l3_domains(_k: usize) -> Result<Vec<usize>, String> {
        Err("pinning needs Linux".to_string())
    }

    /// Nothing is pinned off Linux.
    pub(super) fn pin(_cpus: &[usize]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// Runs `f` on the prover's pool: every rayon call inside it (the backends' included) uses the pool's workers. On one
/// of them already, `f` runs in place. `site` names the entry point (tests check every site runs on the pool).
pub fn install<R: Send>(site: &'static str, f: impl FnOnce() -> R + Send) -> R {
    pool().install(|| {
        note(site);
        f()
    })
}

/// Runs `f` on the per-core pool ([`cores`]): every rayon call inside it uses that pool's workers. Called from a worker
/// of the prover's pool, it waits there (rayon's cross-pool `install`); on [`pool`] itself it runs in place. `f` runs at
/// the calling thread's measurement depth ([`crate::runtime::measure::with_depth`]), so its scopes nest in the caller's.
pub fn install_on_cores<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let depth = crate::runtime::measure::depth();
    cores().install(move || crate::runtime::measure::with_depth(depth, f))
}

/// The largest trace, as log2 of its cycles, whose proof runs every step on the per-core pool ([`on_cores`]).
pub const SMALL_TRACE_LOG: usize = 20;

/// A step of a proof, for the pool it runs on ([`on_cores`]). Each is a term of the rule of its own, so a change to one
/// step's work can move it without the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The witness built after the honest run: the replay from its checkpoints, the M tables and G's packing
    /// (`crate::zkvm::prover::assemble`).
    Witness,
    /// The per-proof slots' commitment ([`crate::pcs::seam::prove_slots`]).
    Commit,
    /// A compute-bound frontend stage (Spartan, DL-A, the register Twist, DL-C).
    Compute,
    /// A memory-bound frontend stage (the frontend's per-core stages, and Trees M inline).
    Memory,
    /// Mosaic, with the backends' preparations beside it ([`crate::pcs::seam::alongside`]).
    Mosaic,
    /// The openings ([`crate::pcs::seam::prove_slots`]).
    Open,
}

/// Whether `step` of a proof of a trace of 2^n cycles runs on the per-core pool ([`cores`], one worker per physical
/// core); if not, it runs on the prover's pool ([`pool`], one worker per logical CPU).
///
/// The memory-bound stages and the openings run there at every size: a worker on each SMT sibling made them slower.
/// The witness, the commitment, the compute-bound stages and Mosaic use the logical CPUs, except for a trace of at most
/// 2^[`SMALL_TRACE_LOG`] cycles: their passes are then short, and the SMT siblings' workers cost more in rayon's fork,
/// steal and join than they add. Up to that size, one worker per core proved faster than one per logical CPU on each
/// host measured (AMD Zen 5 and Zen 3, Intel), the witness too; above it, the logical CPUs did on Intel.
///
/// On AMD's cores ([`amd_cores`]) the witness, the commitment and Mosaic run on the per-core pool at every size: their
/// SMT siblings add nothing to these steps (measured on Zen 5, and on Zen 3 with every step on one worker per core).
/// The compute-bound stages keep the logical CPUs above 2^[`SMALL_TRACE_LOG`] cycles there too: on one worker per core
/// they leave CPUs to the lanes running beside them ([`m_lane`]), but on the largest traces they lengthen the stages'
/// chain by more than the lanes gain (measured on Zen 5). Where the vendor cannot be read, the rule above holds.
pub fn on_cores(step: Step, n: usize) -> bool {
    step_on_cores(step, n, amd_cores())
}

fn step_on_cores(step: Step, n: usize, amd: bool) -> bool {
    let small = n <= SMALL_TRACE_LOG;
    match step {
        Step::Memory => true,
        Step::Open => true,
        Step::Witness => amd || small,
        Step::Commit => amd || small,
        Step::Compute => small,
        Step::Mosaic => amd || small,
    }
}

/// Whether this host's CPU is AMD's: CPUID leaf 0's vendor string is "AuthenticAMD", or Hygon's "HygonGenuine" (Zen
/// cores; a virtual machine reports its host's). False off x86-64.
pub fn amd_cores() -> bool {
    static AMD: OnceLock<bool> = OnceLock::new();
    *AMD.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            // Leaf 0 exists on every x86-64 CPU: the vendor string is EBX, EDX, ECX.
            #[allow(unused_unsafe)]
            let id = unsafe { std::arch::x86_64::__cpuid(0) };
            let mut vendor = [0u8; 12];
            vendor[..4].copy_from_slice(&id.ebx.to_le_bytes());
            vendor[4..8].copy_from_slice(&id.edx.to_le_bytes());
            vendor[8..].copy_from_slice(&id.ecx.to_le_bytes());
            zen_vendor(&vendor)
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    })
}

/// Whether a CPUID vendor string is one of Zen cores: AMD's or Hygon's.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn zen_vendor(vendor: &[u8; 12]) -> bool {
    vendor == b"AuthenticAMD" || vendor == b"HygonGenuine"
}

thread_local! {
    /// The trace size of the proof this thread runs ([`with_trace_log`]).
    static TRACE_LOG: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with this thread's proof marked as one of a trace of 2^n cycles ([`trace_log`]), for a step whose caller
/// does not hand it the trace (Mosaic's, in [`crate::pcs::seam::alongside`]).
pub fn with_trace_log<R>(n: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TRACE_LOG.with(|t| t.set(self.0));
        }
    }
    let _outer = Restore(TRACE_LOG.with(|t| t.replace(Some(n))));
    f()
}

/// The trace size [`with_trace_log`] set on this thread: none outside it.
pub fn trace_log() -> Option<usize> {
    TRACE_LOG.with(std::cell::Cell::get)
}

/// Records that `site` ran on this thread (tests only; nothing otherwise).
#[inline]
pub(crate) fn note(site: &'static str) {
    #[cfg(test)]
    pins::record(site);
    #[cfg(not(test))]
    let _ = site;
}

/// Test support: the threads each install site ran on.
#[cfg(test)]
pub(crate) mod pins {
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

    fn name() -> String {
        std::thread::current().name().map(str::to_string).unwrap_or_default()
    }

    pub(crate) fn record(site: &'static str) {
        let n = name();
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).push((site, n));
    }

    /// The threads `site` ran on so far.
    pub(crate) fn seen(site: &str) -> Vec<String> {
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(s, _)| *s == site).map(|(_, n)| n.clone()).collect()
    }

    /// Runs `f` on a two-worker pool with 256 KiB stacks (an eighth of rayon's default) and checks that each of `sites`
    /// ran on the prover's pool during it: each was recorded again, and only on `magnetar-prover-N` workers. Returns
    /// `f`'s result.
    pub(crate) fn on_the_pool<R: Send>(sites: &[&str], f: impl FnOnce() -> R + Send) -> R {
        let before: Vec<usize> = sites.iter().map(|s| seen(s).len()).collect();
        let small = rayon::ThreadPoolBuilder::new().num_threads(2).stack_size(256 << 10).thread_name(|i| format!("small-{i}")).build().unwrap();
        let out = small.install(f);
        for (site, before) in sites.iter().zip(before) {
            let names = seen(site);
            assert!(names.len() > before, "{site} did not run on the prover's pool");
            assert!(names.iter().all(|n| n.starts_with("magnetar-prover-")), "{site} ran on {names:?}");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The steps' pools: the memory-bound stages and the openings on the per-core pool at every size; the witness, the
    /// commitment, the compute-bound stages and Mosaic there up to 2^20 cycles, on the prover's pool above, but for the
    /// witness, the commitment and Mosaic on AMD's cores.
    #[test]
    fn step_pool_rule() {
        for n in [1, 17, 20, 21, 22, 26] {
            for amd in [false, true] {
                assert!(step_on_cores(Step::Memory, n, amd) && step_on_cores(Step::Open, n, amd), "n = {n}");
                for step in [Step::Witness, Step::Commit, Step::Compute, Step::Mosaic] {
                    let on_cores = n <= 20 || (amd && step != Step::Compute);
                    assert_eq!(step_on_cores(step, n, amd), on_cores, "{step:?} at n = {n}, AMD {amd}");
                }
            }
        }
        assert_eq!(on_cores(Step::Commit, 26), amd_cores());
    }

    /// A trace size holds inside [`with_trace_log`] only, nested ones included, and is restored when `f` unwinds.
    #[test]
    fn trace_log_scope() {
        assert_eq!(trace_log(), None);
        with_trace_log(20, || {
            assert_eq!(trace_log(), Some(20));
            with_trace_log(24, || assert_eq!(trace_log(), Some(24)));
            assert_eq!(trace_log(), Some(20));
            let unwound = std::panic::catch_unwind(|| with_trace_log(17, || panic!("unwinds")));
            assert!(unwound.is_err());
            assert_eq!(trace_log(), Some(20));
        });
        assert_eq!(trace_log(), None);
    }

    /// The default lane budget, explicit overrides, and invalid settings.
    #[test]
    fn lane_thread_rule() {
        assert_eq!(lane_threads(None, 96), Some(24));
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            assert_eq!(lane_threads(None, 16), Some(8));
            assert_eq!(lane_threads(None, 20), Some(8));
        } else {
            assert_eq!(lane_threads(None, 16), Some(4));
            assert_eq!(lane_threads(None, 20), Some(5));
        }
        assert_eq!(lane_threads(None, 8), Some(4));
        assert_eq!(lane_threads(None, 1), Some(4));
        assert_eq!(lane_threads(Some("1"), 96), Some(1));
        assert_eq!(lane_threads(Some(" 24 "), 96), Some(24));
        for bad in ["0", "-1", "x", ""] {
            assert_eq!(lane_threads(Some(bad), 96), None, "MAGNETAR_M_LANE_THREADS={bad:?} is taken");
        }
    }

    /// The pools' size: `RAYON_NUM_THREADS` when positive, else (unless it is 0) `RAYON_RS_NUM_CPUS` when positive, as
    /// rayon reads them for the prover's pool; else the physical cores capped at the logical CPUs, else the logical CPUs.
    #[test]
    fn pool_size_rule() {
        assert_eq!(pool_size(None, None, Some(48), 96), 48);
        assert_eq!(pool_size(None, None, Some(32), 64), 32);
        assert_eq!(pool_size(None, None, Some(8), 8), 8);
        assert_eq!(pool_size(None, None, Some(48), 16), 16, "a CPU quota below the cores caps the pool");
        assert_eq!(pool_size(None, None, None, 96), 96);
        assert_eq!(pool_size(Some("96"), None, Some(48), 96), 96);
        assert_eq!(pool_size(Some("7"), None, None, 96), 7);
        for unset in ["0", "x", "", " 4"] {
            assert_eq!(pool_size(Some(unset), None, Some(48), 96), 48, "RAYON_NUM_THREADS={unset:?} is taken");
        }
        // The deprecated variable, which rayon still reads when the other is unset or not a number (not when it is 0).
        assert_eq!(pool_size(None, Some("12"), Some(48), 96), 12);
        assert_eq!(pool_size(Some("x"), Some("12"), Some(48), 96), 12);
        assert_eq!(pool_size(Some("7"), Some("12"), Some(48), 96), 7);
        assert_eq!(pool_size(Some("0"), Some("12"), Some(48), 96), 48);
        assert_eq!(pool_size(None, Some("0"), Some(48), 96), 48);
    }

    /// AMD's and Hygon's vendor strings are Zen cores; Intel's is not.
    #[test]
    fn zen_vendors() {
        assert!(zen_vendor(b"AuthenticAMD"));
        assert!(zen_vendor(b"HygonGenuine"));
        assert!(!zen_vendor(b"GenuineIntel"));
    }

    /// The per-core pool and the companion have [`core_threads`] workers; the per-core pool is the prover's pool when
    /// the counts agree, a pool of its own (`magnetar-core-N`) otherwise.
    #[test]
    fn the_per_core_pools_have_core_threads_workers() {
        assert_eq!(cores().current_num_threads(), core_threads());
        assert_eq!(companion().expect("the companion pool").current_num_threads(), core_threads());
        let name = install_on_cores(|| std::thread::current().name().map(str::to_string)).unwrap_or_default();
        let own = if core_threads() == pool().current_num_threads() { "magnetar-prover-" } else { "magnetar-core-" };
        assert!(name.starts_with(own), "{name}");
        assert!(std::ptr::eq(cores(), pool()) == (own == "magnetar-prover-"));
    }

    /// A per-core pool whose threads the OS refuses is none (the stages then run on the prover's pool), as is one of
    /// the prover's pool's count; otherwise it has its k workers.
    #[test]
    fn a_per_core_pool_that_cannot_be_built_is_none() {
        let refused = |k| rayon::ThreadPoolBuilder::new().num_threads(k).spawn_handler(|_| Err(std::io::Error::other("refused"))).build();
        assert!(own_cores(2, 4, refused).is_none());
        assert!(own_cores(4, 4, |_| unreachable!("the counts agree: nothing is built")).is_none());
        let built = own_cores(2, 4, |k| rayon::ThreadPoolBuilder::new().num_threads(k).build()).expect("a pool");
        assert_eq!(built.current_num_threads(), 2);
    }

    /// Work moved to the per-core pool runs at the calling thread's measurement depth.
    #[test]
    fn moved_work_keeps_the_callers_depth() {
        let seen = crate::runtime::measure::with_depth(7, || install_on_cores(crate::runtime::measure::depth));
        assert_eq!(seen, 7);
    }

    /// On Linux the cores are read from sysfs: at least one, at most the CPUs of the affinity mask.
    #[cfg(target_os = "linux")]
    #[test]
    fn physical_cores_within_the_mask() {
        let allowed = affinity::allowed().expect("the affinity mask");
        if let Some(cores) = affinity::physical_cores() {
            assert!((1..=allowed.len()).contains(&cores), "{cores} cores for {} CPUs", allowed.len());
        }
    }

    /// The lane's pool has [`m_lane_threads`] workers, named `magnetar-m-lane-N`.
    #[test]
    fn the_lane_pool_has_k_workers() {
        let lane = m_lane().expect("the M lane's pool");
        assert_eq!(Some(lane.current_num_threads()), m_lane_threads());
        let name = lane.install(|| std::thread::current().name().map(str::to_string));
        assert!(name.is_some_and(|n| n.starts_with("magnetar-m-lane-")));
    }

    /// Pinning reads the L3 domains on Linux only: off Linux there are none and pinning does nothing.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn pinning_is_a_no_op_off_linux() {
        assert!(affinity::last_l3_domains(4).is_err());
        assert!(affinity::pin(&[0, 1]).is_err());
    }

    /// sysfs's CPU lists, and the last L3 domains, cut down to the affinity mask, that hold k CPUs.
    #[cfg(target_os = "linux")]
    #[test]
    fn l3_domains() {
        assert_eq!(affinity::parse_list("0-3,8-9,12\n"), Some(vec![0, 1, 2, 3, 8, 9, 12]));
        assert_eq!(affinity::parse_list("x"), None);
        let (low, high): (Vec<usize>, Vec<usize>) = ((0..4).collect(), (4..8).collect());
        let domains = vec![high.clone(), low.clone(), high.clone(), low.clone()];
        let all: Vec<usize> = (0..8).collect();
        assert_eq!(affinity::choose(domains.clone(), &all, 4), Ok(high.clone()));
        assert_eq!(affinity::choose(domains.clone(), &all, 5), Ok(all.clone()));
        assert!(affinity::choose(domains.clone(), &all, 9).is_err());
        let mask = [1, 2, 5, 6];
        assert_eq!(affinity::choose(domains.clone(), &mask, 2), Ok(vec![5, 6]));
        assert_eq!(affinity::choose(domains.clone(), &mask, 3), Ok(mask.to_vec()));
        assert!(affinity::choose(domains.clone(), &mask, 5).is_err());
        assert_eq!(affinity::choose(domains, &[0, 1], 2), Ok(vec![0, 1]));
        let allowed = affinity::allowed().expect("the affinity mask");
        if let Ok(cpus) = affinity::last_l3_domains(4) {
            assert!(cpus.len() >= 4 && cpus.iter().all(|c| allowed.contains(c)), "{cpus:?} outside {allowed:?}");
        }
    }
}
