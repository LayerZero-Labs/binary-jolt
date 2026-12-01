//! The prover's rayon pools: worker stacks of [`WORKER_STACK_BYTES`] (G5: rare rayon worker stack overflows at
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
//! - kind 1: [`crate::jolt_mode::e2e::prove_owned`] (so [`crate::jolt_mode::e2e::prove`]) and
//!   [`crate::jolt_mode::e2e::verify_unadmitted`] (so [`crate::jolt_mode::e2e::verify`]);
//! - kind 0: `pcs::seam`'s frontend prover and verifier, under [`crate::pcs::seam::prove`], `prove_on`, `verify` and
//!   `verify_on` (so `pcs::akita::prove` and `verify`);
//! - the I1 path before the proof: [`crate::jolt_mode::assemble::Preprocessed`]'s `full` and `committed` (the program
//!   key) and its assembly of the parts (the honest run, the planes; `parts_from_elf*` run through it),
//!   [`crate::jolt_mode::keygen::program_key_committed`] (C_P), [`crate::jolt_mode::slots::precommit`] (C_T), and the backends' key
//!   generation (`Pcs::prover_key` and `verifier_key` of Akita and grouped Akita; WHIR's and flock's keys copy their
//!   parameters and run no rayon work);
//! - the backends' preparations beside Mosaic (`pcs::seam::alongside`), as jobs of a scope on this pool.
//!
//! A nested [`install`] runs in place. The joint stages' companion ([`crate::dl::prove_broadcast_joint`]) runs on a
//! pool of its own, [`companion`] (workers `binary-jolt-companion-N`), because it and the stage wait on each other through
//! a channel: as a job of the stage's pool it could deadlock. A worker blocked in `join` also takes injected jobs
//! (rayon's `find_work`: its own deque, then the other workers', then the injected ones), so a worker of the stage
//! could take the companion's whole body and run it on top of the stage's frames, where it would wait for a round
//! message from the stage beneath it; with one worker the stage's only thread waits on a companion that never starts.
//! Neither pool's workers take the other's jobs. The same rule holds for every site: nothing on a pool waits, outside
//! rayon, on work queued to that pool (`alongside` waits for its preparations through the scope, which runs them).

use std::sync::OnceLock;

/// The stack of each worker of the prover's pools.
pub const WORKER_STACK_BYTES: usize = 64 << 20;

fn build(name: &'static str) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .stack_size(WORKER_STACK_BYTES)
        .thread_name(move |i| format!("{name}-{i}"))
        .build()
        .expect("a rayon pool of the prover")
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

/// Member slots of the batched stages' pools ([`members`]): more than a batch's members.
pub const MEMBER_SLOTS: usize = 6;

/// The batched stages' member pools (README 5.9.1), one per member slot, built on first use. A member of a batch
/// (`router::joint`) runs its whole body on its slot's pool and blocks between rounds on its channel. One pool per slot:
/// a worker waiting in a rayon join may steal any job queued to its pool, and on a shared pool that could be another
/// member's whole body, which would then block that worker on the other member's channel (the trap the module comment
/// describes). Each pool has 64 MiB stacks and half the machine's threads (at least two).
pub fn members(slot: usize) -> &'static rayon::ThreadPool {
    static MEMBERS: [OnceLock<rayon::ThreadPool>; MEMBER_SLOTS] = [const { OnceLock::new() }; MEMBER_SLOTS];
    MEMBERS[slot % MEMBER_SLOTS].get_or_init(|| {
        let n = (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).max(2);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .stack_size(WORKER_STACK_BYTES)
            .thread_name(move |i| format!("binary-jolt-member{}-{i}", slot % MEMBER_SLOTS))
            .build()
            .expect("a batch member pool")
    })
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
    use rayon::prelude::*;

    fn name() -> String {
        std::thread::current().name().map(str::to_string).unwrap_or_default()
    }

    /// `bytes` of stack in 1 MiB frames.
    #[inline(never)]
    fn deep(bytes: usize) -> u8 {
        let buf = [7u8; 1 << 20];
        let x = std::hint::black_box(&buf)[bytes % (1 << 20)];
        if bytes <= 1 << 20 { x } else { x ^ deep(bytes - (1 << 20)) }
    }

    /// Work inside `install` runs on the pool's workers and is recorded under its site, nested `install`s run in place,
    /// and the worker count is rayon's default.
    #[test]
    fn install_runs_on_the_prover_pool() {
        assert!(install("workers::tests", name).starts_with("binary-jolt-prover-"));
        let names: Vec<String> = install("workers::tests", || (0..64).into_par_iter().map(|_| name()).collect());
        assert!(names.iter().all(|n| n.starts_with("binary-jolt-prover-")), "{names:?}");
        assert_eq!(install("workers::tests", || install("workers::tests", rayon::current_num_threads)), pool().current_num_threads());
        assert_eq!(pool().current_num_threads(), rayon::ThreadPoolBuilder::new().build().unwrap().current_num_threads());
        pins::on_the_pool(&["workers::tests::pin"], || install("workers::tests::pin", || ()));
    }

    /// A worker stack of WORKER_STACK_BYTES: 8 MiB on the stack of one worker of each pool (four times rayon's default).
    #[test]
    fn the_workers_have_the_large_stack() {
        assert_eq!(install("workers::tests", || deep(8 << 20)), 0);
        assert_eq!(install_companion(|| deep(8 << 20)), 0);
    }

    /// The companion pool: its own named workers with the same count, also when `install_companion` is called from a
    /// scoped thread while the caller is one of the prover pool's workers.
    #[test]
    fn install_companion_runs_on_the_companion_pool() {
        let names: Vec<String> = install("workers::tests", || {
            std::thread::scope(|s| s.spawn(|| install_companion(|| (0..64).into_par_iter().map(|_| name()).collect())).join().unwrap())
        });
        assert!(names.iter().all(|n| n.starts_with("binary-jolt-companion-")), "{names:?}");
        assert_eq!(companion().current_num_threads(), pool().current_num_threads());
    }
}
