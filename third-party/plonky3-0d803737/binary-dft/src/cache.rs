// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
//! The cache budgets a transform cuts its passes to.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__cpuid, __cpuid_count};
#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicU64, Ordering};

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): a budget is one worker's share of the caches, which
// `spread` widens from one hardware thread's where a worker has its core to itself.
/// Bytes of cache one worker may fill with a single unit of work.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CacheBudget {
    /// Bytes a unit may fill in one worker's share of its core's private cache.
    ///
    /// It is half that share, since the unit's gather and scatter stream through the other half.
    pub(crate) private: usize,
    /// Bytes a unit may spill to in one worker's share of the last-level cache.
    ///
    /// It is at least the private budget.
    pub(crate) shared: usize,
    /// Bytes of the whole last-level cache this worker sits in, or zero where unknown.
    pub(crate) last_level: usize,
}

impl CacheBudget {
    /// The budget where the cache sizes are unknown.
    ///
    /// - The private budget is half of one thread's share of a 1 MiB L2 that two SMT threads share.
    /// - The shared budget is 2 MiB, a common per-core slice of L3.
    /// - Apple silicon's cluster L2 holds more than both per core.
    /// - A budget below the real cache only forgoes some fused stages, which is the safe direction.
    /// - The last-level size is unknown, so no matrix is taken to stay in cache.
    pub(crate) const DEFAULT: Self = Self {
        private: 256 * 1024,
        shared: 2 * 1024 * 1024,
        last_level: 0,
    };

    /// The fewest bytes a detected L2 share is taken at.
    ///
    /// A smaller figure is a virtual machine's placeholder, not a cache.
    #[cfg(target_arch = "x86_64")]
    const MIN_PRIVATE: usize = 128 * 1024;

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): on every target, since `spread` keeps the bound.
    /// The most private budgets a shared budget may span.
    const MAX_SPILL: usize = 8;

    /// One hardware thread's budget on the running machine, read once and then cached.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn host() -> Self {
        Self::host_reading().0
    }

    /// One hardware thread's budget on the running machine.
    ///
    /// Other targets expose no cache sizes to user code.
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) const fn host() -> Self {
        Self::DEFAULT
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the thread count `spread` reads.
    /// The hardware threads that share one L2 on the running machine, read once and then cached.
    ///
    /// It is one where the caches are unknown, so a worker is never taken to own more than one thread's share.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn host_threads_per_l2() -> usize {
        Self::host_reading().1
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the thread count `spread` reads.
    /// The hardware threads that share one L2 on the running machine.
    ///
    /// Other targets expose no cache sizes to user code, so it is one.
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) const fn host_threads_per_l2() -> usize {
        1
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the budget and the threads sharing one L2 come from
    // one read and are cached together, so they describe the same core even on a part with two kinds of core.
    /// One hardware thread's budget and the hardware threads that share one L2, read once and then cached.
    ///
    /// Where the caches are unknown it is the default budget and one thread.
    #[cfg(target_arch = "x86_64")]
    fn host_reading() -> (Self, usize) {
        // Zero means not read yet, since every budget has a non-zero private part.
        //
        // The three sizes sit in 20-bit fields of KiB, private lowest, which holds up to 1 GiB each.
        // The thread count sits in the top four bits, which holds up to 15: a larger count reads as 15, which only
        // narrows the spread.
        static CACHE: AtomicU64 = AtomicU64::new(0);
        const FIELD: u32 = 20;
        const MASK: u64 = (1 << FIELD) - 1;
        const THREADS: u32 = 3 * FIELD;
        const MAX_THREADS: u64 = (1 << (u64::BITS - THREADS)) - 1;

        let unpack = |packed: u64| {
            let field = |i: u32| (((packed >> (i * FIELD)) & MASK) as usize) << 10;
            let budget = Self {
                private: field(0),
                shared: field(1),
                last_level: field(2),
            };
            (budget, (packed >> THREADS) as usize)
        };

        let packed = CACHE.load(Ordering::Relaxed);
        if packed != 0 {
            return unpack(packed);
        }

        let (budget, threads) = Self::from_cpuid().unwrap_or((Self::DEFAULT, 1));
        let field = |bytes: usize| ((bytes >> 10) as u64).min(MASK);
        let packed = field(budget.private)
            | (field(budget.shared) << FIELD)
            | (field(budget.last_level) << (2 * FIELD))
            | ((threads as u64).clamp(1, MAX_THREADS) << THREADS);

        // Racing threads may read different kinds of core, so the first reading stored is the one every call gets.
        //
        // It is returned as the cache gives it back, so every call agrees.
        match CACHE.compare_exchange(0, packed, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => unpack(packed),
            Err(first) => unpack(first),
        }
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): a pool of one worker per core budgets each worker
    // the whole core, where one hardware thread's share left half of it unused.
    /// One worker's budget, from one hardware thread's, where `workers` run on `hardware` threads.
    ///
    /// - A pool of fewer workers than hardware threads leaves sibling threads idle.
    /// - A worker alone on its core then has the core's whole private cache and its slice of the last-level one.
    /// - So both budgets grow by the threads each worker stands for, at most the `threads_per_l2` one L2 serves.
    /// - The rounding is down, so a pool that leaves only some cores to one worker keeps the thread's budget.
    /// - An unknown thread count, zero, keeps it too.
    ///
    /// The shared budget keeps its bounds against the grown private one.
    ///
    /// It assumes no other work runs on the idle sibling threads, such as a second pool or process. Where some does,
    /// a worker overruns its share of the caches, which costs time but changes no output.
    pub(crate) fn spread(self, threads_per_l2: usize, hardware: usize, workers: usize) -> Self {
        let threads = threads_per_l2.min(hardware / workers.max(1)).max(1);
        let private = self.private * threads;
        Self {
            private,
            shared: (self.shared * threads).clamp(private, Self::MAX_SPILL * private),
            last_level: self.last_level,
        }
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): also returns the threads that share one L2.
    /// The per-thread shares of L2 and L3, and the hardware threads that share one L2, from the deterministic cache
    /// parameters leaf.
    ///
    /// Intel lists them at leaf 4, AMD and Hygon at leaf `0x8000_001D`, both in one layout.
    #[cfg(target_arch = "x86_64")]
    fn from_cpuid() -> Option<(Self, usize)> {
        // "Auth"enticAMD and "Hygo"nGenuine, as the little-endian EBX of leaf 0.
        const AMD: u32 = 0x6874_7541;
        const HYGON: u32 = 0x6f67_7948;

        let vendor = __cpuid(0).ebx;
        let leaf = if vendor == AMD || vendor == HYGON {
            0x8000_001d
        } else {
            4
        };

        // The leaf must exist in its range, basic or extended.
        if __cpuid(leaf & 0x8000_0000).eax < leaf {
            return None;
        }

        let (mut l2, mut l3) = (None, None);
        for subleaf in 0..16 {
            let r = __cpuid_count(leaf, subleaf);

            // Type 0 ends the list, and type 2 is an instruction cache.
            match r.eax & 0x1f {
                0 => break,
                2 => continue,
                _ => {}
            }

            // Bytes = ways * partitions * line size * sets, each field stored minus one.
            let ways = (r.ebx >> 22) as usize + 1;
            let partitions = ((r.ebx >> 12) & 0x3ff) as usize + 1;
            let line = (r.ebx & 0xfff) as usize + 1;
            let sets = r.ecx as usize + 1;
            let bytes = ways * partitions * line * sets;

            // Logical processors sharing the cache, stored minus one.
            let sharing = ((r.eax >> 14) & 0xfff) as usize + 1;

            match (r.eax >> 5) & 0x7 {
                2 => l2 = Some((bytes / sharing, sharing)),
                3 => l3 = Some((bytes, bytes / sharing)),
                _ => {}
            }
        }

        // Half the L2 share holds the unit, the other half the traffic streaming through it.
        let (l2_share, threads_per_l2) = l2.filter(|&(bytes, _)| bytes >= Self::MIN_PRIVATE)?;
        let private = l2_share / 2;

        // A thread's L3 share is read on one cluster, and the pool may span a smaller one.
        //
        // So the shared budget is capped at a few private ones, which every cluster holds.
        let shared = l3
            .map_or(private, |(_, share)| share)
            .clamp(private, Self::MAX_SPILL * private);
        let last_level = l3.map_or(0, |(bytes, _)| bytes);
        Some((
            Self {
                private,
                shared,
                last_level,
            },
            threads_per_l2,
        ))
    }
}

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the hardware thread count `spread` reads.
/// The hardware threads this process may run on, read once and then cached, or zero where unknown.
///
/// - Only a parallel build reads it, since only a pool of workers can leave a core's sibling threads idle.
/// - It is the process's count, whichever thread reads it first.
/// - On Linux each thread has its own affinity mask, and the standard library counts the calling thread's.
///   A worker pinned to one CPU would then cache one for the whole process.
///   So there it counts the CPUs the process's main thread may run on, from `/proc/self/status`.
/// - Elsewhere, or where that file cannot be read, it is the standard library's count.
///
/// It counts CPUs, not a CPU quota.
#[cfg(feature = "parallel")]
pub(crate) fn hardware_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(process_threads)
}

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the uncached `hardware_threads`.
/// The hardware threads this process may run on, read now, or zero where unknown.
#[cfg(feature = "parallel")]
fn process_threads() -> usize {
    #[cfg(target_os = "linux")]
    if let Some(threads) = process_cpu_list().as_deref().and_then(count_cpus) {
        return threads;
    }
    std::thread::available_parallelism().map_or(0, core::num::NonZeroUsize::get)
}

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the CPU list `process_threads` counts.
/// The CPUs the process's main thread may run on, as Linux lists them, such as `0-3,8-11`.
///
/// `/proc/self` is the main thread's directory, whichever thread reads it.
#[cfg(all(feature = "parallel", target_os = "linux"))]
fn process_cpu_list() -> Option<std::string::String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    Some(list.trim().into())
}

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the CPU list `process_threads` counts.
/// The CPUs a Linux CPU list names, such as 8 for `0-3,8-11`, or `None` where it does not parse or names none.
#[cfg(all(feature = "parallel", any(target_os = "linux", test)))]
fn count_cpus(list: &str) -> Option<usize> {
    list.split(',')
        .map(|range| {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let (first, last) = (first.parse::<usize>().ok()?, last.parse::<usize>().ok()?);
            last.checked_sub(first).map(|span| span + 1)
        })
        .sum::<Option<usize>>()
        .filter(|&cpus| cpus > 0)
}

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the hardware thread count `spread` reads.
/// The hardware threads this process may run on: unknown, zero, in a serial build.
#[cfg(not(feature = "parallel"))]
pub(crate) const fn hardware_threads() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::CacheBudget;

    #[test]
    fn the_host_budget_is_stable_and_ordered() {
        // Invariant: the cached budget is what a fresh read gives.
        //
        // The second call reads the cache, the first one fills it.
        let first = CacheBudget::host();
        assert_eq!(CacheBudget::host(), first);

        // Every schedule assumes a shared budget no smaller than the private one.
        assert!(first.private > 0);
        assert!(first.shared >= first.private);

        // The thread count is cached the same way, and a cache serves at least one thread.
        let threads = CacheBudget::host_threads_per_l2();
        assert_eq!(CacheBudget::host_threads_per_l2(), threads);
        assert!(threads >= 1);
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the budget `spread` gives a worker.
    #[test]
    fn a_worker_alone_on_its_core_gets_the_whole_core() {
        // Fixture state: one hardware thread's budget on a 1 MiB L2 that two threads share, and a 2 MiB share of L3.
        const THREAD: CacheBudget = CacheBudget {
            private: 256 * 1024,
            shared: 2 * 1024 * 1024,
            last_level: 32 * 1024 * 1024,
        };
        let core = CacheBudget {
            private: 512 * 1024,
            shared: 4 * 1024 * 1024,
            ..THREAD
        };

        //     threads per L2, hardware threads, workers -> budget
        for (threads_per_l2, hardware, workers, expected) in [
            // One worker per core: the whole core.
            (2, 32, 16, core),
            // One worker per thread: the thread's share.
            (2, 32, 32, THREAD),
            // Some cores run two workers, so every worker keeps the thread's share.
            (2, 32, 24, THREAD),
            // A lone worker has a whole core, but no more than the one L2 it runs under.
            (2, 32, 1, core),
            // No sibling thread to idle.
            (1, 32, 16, THREAD),
            (1, 32, 1, THREAD),
            // The hardware thread count is unknown.
            (2, 0, 16, THREAD),
            (4, 0, 1, THREAD),
        ] {
            assert_eq!(
                THREAD.spread(threads_per_l2, hardware, workers),
                expected,
                "threads_per_l2={threads_per_l2} hardware={hardware} workers={workers}"
            );
        }

        // Invariant: the shared budget stays between one and eight private budgets, whatever it grew from.
        for (private, shared) in [(128, 128), (128, 1024), (256, 4096), (1024, 1 << 20)] {
            for threads_per_l2 in 1..=4 {
                for workers in 1..=64 {
                    let budget = CacheBudget {
                        private: private * 1024,
                        shared: shared * 1024,
                        last_level: 0,
                    }
                    .spread(threads_per_l2, 64, workers);
                    assert!(budget.private <= budget.shared, "{budget:?}");
                    assert!(budget.shared <= 8 * budget.private, "{budget:?}");
                }
            }
        }
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the CPU lists `process_threads` counts.
    #[cfg(feature = "parallel")]
    #[test]
    fn a_cpu_list_counts_the_cpus_of_its_ranges() {
        //     Linux CPU list -> CPUs
        for (list, expected) in [
            ("0-31", Some(32)),
            ("0-3,8-11", Some(8)),
            ("5", Some(1)),
            ("0,2,4-5", Some(4)),
            ("", None),
            ("3-1", None),
            ("0-x", None),
        ] {
            assert_eq!(super::count_cpus(list), expected, "{list:?}");
        }
    }

    // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the count a pinned worker reads.
    #[cfg(all(feature = "parallel", target_os = "linux"))]
    #[test]
    fn a_pinned_thread_reads_the_process_count() {
        // Invariant: the hardware thread count is the process's, whatever the affinity of the thread that reads it.
        //
        // Fixture state: a thread pins itself to the process's first CPU with `taskset`. Where the process has one
        // CPU or `taskset` does not run, nothing is pinned and nothing is checked.
        let process = super::process_threads();
        let Some(first) = super::process_cpu_list()
            .and_then(|list| list.split([',', '-']).next().map(std::string::String::from))
        else {
            return;
        };
        if process < 2 {
            return;
        }

        let pinned = std::thread::spawn(move || {
            let tid = std::fs::read_link("/proc/thread-self").ok()?;
            let tid = tid.file_name()?.to_str()?;
            let pin = std::process::Command::new("taskset")
                .args(["-p", "-c", &first, tid])
                .output()
                .ok()?;
            pin.status.success().then(|| {
                let narrowed =
                    std::thread::available_parallelism().map_or(0, core::num::NonZeroUsize::get);
                (narrowed, super::process_threads())
            })
        })
        .join()
        .unwrap();

        if let Some((narrowed, read)) = pinned {
            // The pin took: the standard library counts the thread's one CPU.
            assert_eq!(narrowed, 1);
            assert_eq!(read, process);
        }
    }
}
