//! The prover's rayon pools: worker stacks of [`WORKER_STACK_BYTES`] (rare rayon worker stack overflows at
//! n = 27, about 1 in 13 runs).
//!
//! Rayon's workers get 2 MiB stacks by default. A worker blocked in `join` runs stolen jobs on its own stack, and a
//! stolen job that blocks in turn steals again, so the chain of nested jobs on one worker stack is bounded by timing
//! only; it grows with the number of jobs, hence with the trace. Each link costs the frames between a job's entry and
//! its blocking `join`: up to about 0.5 MiB in this build (Akita's join and fold helpers measured at 256 to 512 KiB,
//! the frontend's closures at 40 to 86 KiB; `twist::register::address_mles`, which needed over 1 MiB on its own,
//! keeps its sums on the heap). Both pools have 64 MiB worker stacks: 32 times rayon's default for the same chains. A
//! thread's stack pages are committed only when touched, so the reservation costs address space (64 MiB per worker),
//! not memory. Each pool has rayon's default worker count: RAYON_NUM_THREADS, else the logical CPUs. Proof bytes do not
//! depend on the pools.
//!
//! What runs on the prover's pool ([`pool`], workers `binary-jolt-prover-N`), each entry point through [`install`]:
//! - [`crate::zkvm::prover::e2e::prove`] and
//!   [`crate::zkvm::prover::e2e::verify_unadmitted`] (so [`crate::zkvm::prover::e2e::verify`]);
//! - the assembly before the proof: [`crate::zkvm::prover::assemble::Preprocessed`]'s `full` and `committed` (the program
//!   key) and its assembly of the parts (the honest run, the planes; `parts_from_elf*` run through it),
//!   [`crate::zkvm::prover::keygen::program_key_committed`] (C_P), [`crate::zkvm::prover::slots::precommit`] (C_T), and the backends' key
//!   generation (`Pcs::prover_key` and `verifier_key` of Akita and grouped Akita; WHIR's and flock's keys copy their
//!   parameters and run no rayon work);
//! - the backends' preparations beside Mosaic (`pcs::seam::alongside`), as jobs of a scope on this pool.
//!
//! A nested [`install`] runs in place. The joint stages' companion ([`crate::subprotocols::dl::prove_broadcast_joint`]) runs on a
//! pool of its own, [`companion`] (workers `binary-jolt-companion-N`), because it and the stage wait on each other through
//! a channel: as a job of the stage's pool it could deadlock. A worker blocked in `join` also takes injected jobs
//! (rayon's `find_work`: its own deque, then the other workers', then the injected ones), so a worker of the stage
//! could take the companion's whole body and run it on top of the stage's frames, where it would wait for a round
//! message from the stage beneath it; with one worker the stage's only thread waits on a companion that never starts.
//! Neither pool's workers take the other's jobs. The same rule holds for every site: nothing on a pool waits, outside
//! rayon, on work queued to that pool (`alongside` waits for its preparations through the scope, which runs them).
//!
//! The M lane ([`crate::zkvm::prover::frontend`], specs/binary-jolt/jolt/J13-fs.md J13.2) runs the M block beside the
//! main chain on a third pool, [`m_lane`] (workers `magnetar-m-lane-N`, [`m_lane_threads`] of them): the frontend
//! spawns a scoped thread that installs the lane there, and the join blocks one worker of the prover's pool on that
//! thread. The lane queues no work to the prover's pool, so the rule above holds, with one worker too. Inside the lane
//! `rayon::current_num_threads()` is the lane's k (its proof-of-work search included, whose least nonce does not depend
//! on the thread count).

use std::sync::OnceLock;

/// The stack of each worker of the prover's pools.
pub const WORKER_STACK_BYTES: usize = 64 << 20;

fn builder(name: &'static str) -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new().stack_size(WORKER_STACK_BYTES).thread_name(move |i| format!("{name}-{i}"))
}

fn build(name: &'static str) -> rayon::ThreadPool {
    builder(name).build().expect("a rayon pool of the prover")
}

/// The prover's pool, built on first use.
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| build("binary-jolt-prover"))
}

/// The joint stages' companion pool, built on first use: the companion's work is as heavy as the stage's round work it
/// runs beside (a pass over the planes per round), so it gets the same worker count.
pub fn companion() -> &'static rayon::ThreadPool {
    static COMPANION: OnceLock<rayon::ThreadPool> = OnceLock::new();
    COMPANION.get_or_init(|| build("binary-jolt-companion"))
}

/// The M lane's pool, built on first use: [`m_lane_threads`] workers `magnetar-m-lane-N`, unpinned unless
/// `MAGNETAR_M_LANE_PIN=1` (Linux: each worker's affinity set to the last whole L3 domains that hold k CPUs).
pub fn m_lane() -> &'static rayon::ThreadPool {
    static LANE: OnceLock<rayon::ThreadPool> = OnceLock::new();
    LANE.get_or_init(|| {
        let k = m_lane_threads();
        let lane = builder("magnetar-m-lane").num_threads(k);
        let lane = match pinned_cpus(k) {
            Some(cpus) => lane.start_handler(move |_| affinity::pin(&cpus)),
            None => lane,
        };
        lane.build().expect("the M lane's pool")
    })
}

/// The M lane's worker count k: `MAGNETAR_M_LANE_THREADS` when set, else ⌊N/4⌋ with N the logical CPUs, at least 4
/// (24 on 96 vCPUs: the best mean of the lane's thread sweep, unpinned). Panics on a value that is not a positive
/// integer.
pub fn m_lane_threads() -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    lane_threads(std::env::var("MAGNETAR_M_LANE_THREADS").ok().as_deref(), cpus)
}

fn lane_threads(knob: Option<&str>, cpus: usize) -> usize {
    match knob {
        Some(v) => v.trim().parse::<usize>().ok().filter(|&k| k > 0).expect("MAGNETAR_M_LANE_THREADS: a positive integer"),
        None => (cpus / 4).max(4),
    }
}

/// The CPUs the lane's workers are pinned to: none unless `MAGNETAR_M_LANE_PIN=1`, and none off Linux or when the L3
/// domains cannot be read.
fn pinned_cpus(k: usize) -> Option<Vec<usize>> {
    if std::env::var("MAGNETAR_M_LANE_PIN").ok().as_deref() != Some("1") {
        return None;
    }
    affinity::last_l3_domains(k)
}

#[cfg(target_os = "linux")]
mod affinity {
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

    /// The L3 domains (`cpuN/cache/index3/shared_cpu_list`), ordered by first CPU, and the last of them that together
    /// hold at least `k` CPUs.
    pub(super) fn last_l3_domains(k: usize) -> Option<Vec<usize>> {
        let cpus = std::thread::available_parallelism().ok()?.get();
        let mut domains: Vec<Vec<usize>> = Vec::new();
        for cpu in 0..cpus {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
            let list = parse_list(&std::fs::read_to_string(path).ok()?)?;
            if !domains.contains(&list) {
                domains.push(list);
            }
        }
        domains.sort_by_key(|d| d.first().copied());
        let mut out = Vec::new();
        for d in domains.iter().rev() {
            if out.len() >= k {
                break;
            }
            out.extend(d);
        }
        (!out.is_empty()).then_some(out)
    }

    /// Sets the calling thread's affinity to `cpus`.
    pub(super) fn pin(cpus: &[usize]) {
        // SAFETY: a zeroed cpu_set_t is the empty set; CPU_SET writes within it for CPUs below CPU_SETSIZE, and
        // sched_setaffinity(0, ..) reads the set for the calling thread only.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus.iter().filter(|&&c| c < libc::CPU_SETSIZE as usize) {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod affinity {
    /// No L3 domains to pin to off Linux.
    pub(super) fn last_l3_domains(_k: usize) -> Option<Vec<usize>> {
        None
    }

    pub(super) fn pin(_cpus: &[usize]) {}
}

/// Runs `f` on the prover's pool: every rayon call inside it (the backends' included) uses the pool's workers. On one
/// of them already, `f` runs in place. `site` names the entry point (tests check every site runs on the pool).
pub fn install<R: Send>(site: &'static str, f: impl FnOnce() -> R + Send) -> R {
    pool().install(|| {
        note(site);
        f()
    })
}

/// Runs `f` on the companion pool; called from a thread of its own (a scoped thread), never from a worker of the pool
/// the work `f` waits on runs on.
pub fn install_companion<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    companion().install(f)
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
    /// ran on the prover's pool during it: each was recorded again, and only on `binary-jolt-prover-N` workers. Returns
    /// `f`'s result.
    pub(crate) fn on_the_pool<R: Send>(sites: &[&str], f: impl FnOnce() -> R + Send) -> R {
        let before: Vec<usize> = sites.iter().map(|s| seen(s).len()).collect();
        let small = rayon::ThreadPoolBuilder::new().num_threads(2).stack_size(256 << 10).thread_name(|i| format!("small-{i}")).build().unwrap();
        let out = small.install(f);
        for (site, before) in sites.iter().zip(before) {
            let names = seen(site);
            assert!(names.len() > before, "{site} did not run on the prover's pool");
            assert!(names.iter().all(|n| n.starts_with("binary-jolt-prover-")), "{site} ran on {names:?}");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lane's k: `MAGNETAR_M_LANE_THREADS` when set, else ⌊N/4⌋, at least 4.
    #[test]
    fn lane_thread_rule() {
        assert_eq!(lane_threads(None, 96), 24);
        assert_eq!(lane_threads(None, 20), 5);
        assert_eq!(lane_threads(None, 8), 4);
        assert_eq!(lane_threads(None, 1), 4);
        assert_eq!(lane_threads(Some("1"), 96), 1);
        assert_eq!(lane_threads(Some(" 24 "), 96), 24);
        for bad in ["0", "-1", "x", ""] {
            assert!(std::panic::catch_unwind(|| lane_threads(Some(bad), 96)).is_err(), "MAGNETAR_M_LANE_THREADS={bad:?} is taken");
        }
    }

    /// The lane's pool has [`m_lane_threads`] workers, named `magnetar-m-lane-N`.
    #[test]
    fn the_lane_pool_has_k_workers() {
        assert_eq!(m_lane().current_num_threads(), m_lane_threads());
        let name = m_lane().install(|| std::thread::current().name().map(str::to_string));
        assert!(name.is_some_and(|n| n.starts_with("magnetar-m-lane-")));
    }

    /// Pinning reads the L3 domains on Linux only: off Linux there are none and pinning does nothing.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn pinning_is_a_no_op_off_linux() {
        assert_eq!(affinity::last_l3_domains(4), None);
        affinity::pin(&[0, 1]);
    }

    /// sysfs's CPU lists, and the last L3 domains that hold k CPUs.
    #[cfg(target_os = "linux")]
    #[test]
    fn l3_domains() {
        assert_eq!(affinity::parse_list("0-3,8-9,12\n"), Some(vec![0, 1, 2, 3, 8, 9, 12]));
        assert_eq!(affinity::parse_list("x"), None);
        if let Some(cpus) = affinity::last_l3_domains(4) {
            let n = std::thread::available_parallelism().unwrap().get();
            assert!(cpus.len() >= 4.min(n) && cpus.iter().all(|&c| c < n), "{cpus:?}");
        }
    }
}
