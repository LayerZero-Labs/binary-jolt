//! A reserve of pages faulted in, while the trace leaves the CPUs idle, for the large blocks the proof allocates after.
//!
//! The tracer and the first pass run as a two-thread pipeline: on a large guest most CPUs are idle for the whole trace.
//! The stages after it first-touch tens of GiB of fresh large blocks (the witness items, the commitment's words and
//! codeword, the opening's codewords), and the kernel's clearing of those pages is a large share of those stages. The
//! trace's start ([`arm`], from [`super::prefault::Prefault::new`], when the trace starts its own page helpers) takes a
//! reserve region (address space only, mapped once and reused: see below) and starts helpers that fault in its pages
//! front to back with `MADV_POPULATE_WRITE` (which writes no byte) until the trace ends ([`trace_done`]).
//! [`super::pool::RoomAllocator`] serves every fresh block of at least the pool's large size from the region's front
//! ([`take`]: 2 MiB aligned; no range is served twice before the whole region is reused), so a block's first touch finds
//! resident zero pages. A freed block's pages go back to the kernel ([`give_back`], `MADV_DONTNEED`). A helper never
//! faults in a slice of a range handed out before it starts on it, and a range handed out while a helper faults in a
//! slice of it waits for that slice before its pages go back ([`out_of_flight`]): no page stays faulted in under a
//! freed block.
//!
//! Sized from the allocator's own view: the helpers stay at most [`AHEAD`] times the bytes of the blocks of 2 MiB and
//! more allocated since the trace started ahead of the reserve's front (the bytes it handed out). The trace's own
//! blocks predict the proof's later demand: on the reference guests whose traces allocate such blocks, the blocks served
//! after the trace are 7.7 to 20 times those allocated during it. Pages faulted in and still not handed out when the
//! pool is cleared (Mosaic's start: the frontend's end) go back to the kernel ([`release_ahead`]), and so do they when
//! the proof stops before it: a proof holds a [`ReleaseAhead`] from its parts' assembly on (an error, parts dropped
//! unproved). Beyond its blocks the reserve thus holds at most that many bytes, and only until the frontend ends.
//!
//! A zeroed block may stay partly untouched: a table padded to a power of two is written in its rows only, and its
//! zero tail is never faulted in without the reserve. Such a table has more than half its rows written, so a zeroed
//! block keeps the pages faulted in ahead in its first half only; the rest go back to the kernel before it is handed out
//! ([`take`]), and read zero again. An allocation site that knows the share its owner writes says so with a
//! [`Written`] scope ([`written`], [`written_in_full`]): the zeroed blocks its thread takes meanwhile keep the pages
//! faulted in ahead over that share instead.
//!
//! Bounded by the memory left: the helpers also keep the bytes they hold ahead below half of the memory still
//! available ([`headroom`]: `MemAvailable`, and under cgroup memory limits of the process's group or an ancestor, what
//! is left below the tightest one: v2's `memory.max` and `memory.high`, v1's `memory.limit_in_bytes`), checked as they
//! go. Where that is unknown they fault in nothing. When the memory left falls below what they hold ahead (the trace,
//! or another process, took it), they give the excess back ([`give_back_excess`]), so the pages ahead never take the
//! memory the proof's own writes would need. A slice the kernel fails to fault in (`ENOMEM` at a limit) stops its
//! helper. Faulted-in pages are real memory: the kernel provides them as it would for the writes that follow, by
//! reclaim if it must. A kernel that refuses the advice (before Linux 5.14) turns the reserve off for the process: its
//! region stops serving, since without pages faulted in ahead it would only copy the blocks that grow. So does locked
//! memory (`VmLck` above 0, as under `mlockall`), checked at every arm: locked pages cannot be given back
//! (`MADV_DONTNEED` fails on them), and under `MCL_FUTURE` a new region would be faulted in and locked in whole.
//!
//! One trace at a time: a process may prove several programs at once (a server, the test harness). The first trace to
//! start owns the reserve until it ends ([`arm`] returns its [`Armed`] region, which [`trace_done`] takes back); a
//! trace that starts meanwhile runs without one, as does one that starts while [`release_ahead`] gives pages back. Only
//! the owner maps, retires or reuses a region, writes its fields and starts or stops the helpers. A region's range never
//! changes once published and stays mapped for the process's life, so a block it served is recognised as its own
//! whichever proof frees it. Every large block of the process comes from the current region, whichever proof asks.
//! Only processes whose global allocator is the pool's [`super::pool::RoomAllocator`] arm it.
//!
//! Bounded address space: a process maps at most [`REGIONS`] regions, each of twice its physical memory but at most
//! [`SPAN_MAX`], all of them together at most a quarter of `RLIMIT_AS`, and none under strict overcommit
//! (`vm.overcommit_memory` 2 charges even a mapping without reserve to the commit limit). A trace that starts reuses the
//! current region when none of the blocks it served is still allocated, after giving all its pages back (they read
//! zero again); else another region whose blocks are all freed; else it maps a new one while fewer than [`REGIONS`]
//! are; else the current region keeps serving from where its front is. A region left behind (retired) stops serving
//! and gives back its pages not handed out; it is reused once its last block is freed. The address space thus stays
//! bounded however many traces a process runs, and the reserve keeps serving after any number of them.
//!
//! Known limits, all of performance only:
//! - The trace's measure ([`TRACING`], [`TRACE_BYTES`]) is the process's: while the owner traces, the large blocks of
//!   every other proof in the process raise its ahead limit too (up to half the memory left), and once the owner's
//!   trace has ended, any proof's frontend end gives the pages ahead back, also while the owner's own frontend runs.
//! - Slices and regions are 2 MiB: the transparent huge page of x86-64 (4 KiB pages). With 16 KiB or 64 KiB pages
//!   (AArch64) the huge page is 32 MiB or 512 MiB, and a slice is several page faults instead of one; still correct.
//! - A zeroed block keeps the pages faulted in ahead in its first half, or over its [`Written`] share, for its whole
//!   life (above): a large zeroed vector its owner writes sparsely holds pages that it would never have touched, at
//!   most the bytes held ahead when it was taken. A [`Written`] scope applies to every zeroed block its thread takes,
//!   also to those of work the thread runs meanwhile for others (a rayon worker that steals a task while it waits).
//! - An arm that retires or reuses a region gives its pages back with `MADV_DONTNEED` over the region's whole range
//!   not handed out (a reuse: all of it), on the tracing thread. Its cost grows with the page tables the proofs before
//!   left there (tens of milliseconds over 100 GiB of 4 KiB pages); a mark of the highest offset ever handed out
//!   would bound it to the range used.
//!
//! Knobs, read once: `MAGNETAR_PREFAULT_RESERVE=0` (or `off`) turns the reserve off, and so does `MAGNETAR_PREFAULT=0`,
//! which turns off the trace's page helpers ([`super::prefault::enabled`]); `MAGNETAR_PREFAULT_RESERVE_AHEAD` (the
//! multiple, default [`AHEAD`]; 0 serves the blocks but faults in none), `MAGNETAR_PREFAULT_RESERVE_THREADS` (helpers,
//! default [`THREADS`]), `MAGNETAR_PREFAULT_RESERVE_RATE` (bytes per second over all helpers, `k`/`m`/`g` suffixes;
//! default unpaced: pacing leaves the tracer more of the memory bandwidth), and `MAGNETAR_ALLOC_CENSUS=<path>`
//! (measurement: the large allocations after the arm, written to the path at exit).

use super::prefault::Populated;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::OnceLock;

/// Blocks start on, and the helpers fault in, transparent huge pages: 2 MiB.
const SLICE: usize = 2 << 20;

/// Regions one process may map; a region whose blocks are all freed is reused.
const REGIONS: usize = 4;

/// The largest span of one region.
const SPAN_MAX: usize = 1 << 40;

/// The default multiple of the trace's large bytes that the helpers fault in ahead of the reserve's front: about the
/// smallest ratio of later demand to them measured on the reference guests (7.7). On those guests every page faulted
/// in ahead was handed out before the pool's clear.
const AHEAD: usize = 8;

/// The default number of helpers: clearing pages is bound by memory bandwidth, which two threads fill on a desktop.
const THREADS: usize = 2;

/// The most helpers (`MAGNETAR_PREFAULT_RESERVE_THREADS` above it is cut down to it).
const MAX_THREADS: usize = 16;

/// How long a wait for the helpers to return lasts at most ([`halt`]); they see the stop within a slice or a
/// millisecond, so it ends early but where a helper is stuck in the kernel (its step that needed it is then skipped).
const HALT_NS: u64 = 10_000_000_000;

struct Config {
    on: bool,
    ahead: usize,
    threads: usize,
    /// Bytes per second over all helpers (0: unpaced).
    rate: usize,
    census: Option<String>,
}

fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok();
        Config {
            on: switched_on(var("MAGNETAR_PREFAULT_RESERVE").as_deref()),
            ahead: var("MAGNETAR_PREFAULT_RESERVE_AHEAD").and_then(|v| v.trim().parse().ok()).unwrap_or(AHEAD),
            threads: var("MAGNETAR_PREFAULT_RESERVE_THREADS").and_then(|v| v.trim().parse().ok()).unwrap_or(THREADS).min(MAX_THREADS),
            rate: var("MAGNETAR_PREFAULT_RESERVE_RATE").as_deref().and_then(parse_bytes).unwrap_or(0),
            census: var("MAGNETAR_ALLOC_CENSUS").filter(|v| !v.is_empty()),
        }
    })
}

fn switched_on(knob: Option<&str>) -> bool {
    !knob.is_some_and(|v| v.trim() == "0" || v.trim().eq_ignore_ascii_case("off"))
}

/// `123`, `64k`, `512m`, `30g` (binary units).
fn parse_bytes(s: &str) -> Option<usize> {
    let s = s.trim().to_ascii_lowercase();
    let (num, shift) = match s.chars().last()? {
        'k' => (&s[..s.len() - 1], 10),
        'm' => (&s[..s.len() - 1], 20),
        'g' => (&s[..s.len() - 1], 30),
        _ => (&s[..], 0),
    };
    num.trim().parse::<usize>().ok()?.checked_mul(1 << shift)
}

/// The memory this process may still take: `MemAvailable`, and under cgroup memory limits what is left below the
/// tightest one of the process's group and its ancestors (v2: `memory.max` and `memory.high` over `memory.current`; v1:
/// `memory.limit_in_bytes` over `memory.usage_in_bytes`). None where unknown.
fn headroom() -> Option<usize> {
    let read = |path: &str| std::fs::read_to_string(path).ok();
    let mut room = mem_available(&read("/proc/meminfo")?)?;
    let cgroups = read("/proc/self/cgroup").unwrap_or_default();
    let mut limit = |dir: &str, limits: &[&str], used: &str| {
        let Some(used) = read(&format!("{dir}/{used}")) else { return };
        for name in limits {
            if let Some(left) = read(&format!("{dir}/{name}")).and_then(|max| cgroup_room(&max, &used)) {
                room = room.min(left);
            }
        }
    };
    if let Some(group) = cgroup_path(&cgroups) {
        for dir in group_dirs("/sys/fs/cgroup", group) {
            limit(&dir, &["memory.max", "memory.high"], "memory.current");
        }
    }
    if let Some(group) = cgroup_v1_memory_path(&cgroups) {
        for dir in group_dirs("/sys/fs/cgroup/memory", group) {
            limit(&dir, &["memory.limit_in_bytes"], "memory.usage_in_bytes");
        }
    }
    Some(room)
}

/// The directories of a cgroup `group` under the hierarchy mounted at `root` and of its ancestors, up to `root` itself
/// (in a container the group's own path may not exist under its mount, whose root is the group).
fn group_dirs(root: &str, group: &str) -> Vec<String> {
    let mut dirs = vec![root.to_string()];
    let mut dir = root.to_string();
    for part in group.split('/').filter(|p| !p.is_empty()) {
        dir = format!("{dir}/{part}");
        dirs.push(dir.clone());
    }
    dirs
}

/// `MemAvailable` of `/proc/meminfo`, in bytes.
fn mem_available(meminfo: &str) -> Option<usize> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: usize = line["MemAvailable:".len()..].trim().trim_end_matches("kB").trim().parse().ok()?;
    kib.checked_mul(1024)
}

/// The cgroup v2 group of `/proc/self/cgroup` (its `0::` line).
fn cgroup_path(cgroup: &str) -> Option<&str> {
    cgroup.lines().find_map(|l| l.strip_prefix("0::")).map(str::trim)
}

/// The cgroup v1 memory controller's group of `/proc/self/cgroup` (the line whose controllers include `memory`).
fn cgroup_v1_memory_path(cgroup: &str) -> Option<&str> {
    cgroup.lines().find_map(|l| {
        let mut fields = l.splitn(3, ':');
        let (_, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
        controllers.split(',').any(|c| c == "memory").then(|| path.trim())
    })
}

/// What is left below a cgroup's limit `max` with `current` used (None when it has no limit: `max`).
fn cgroup_room(max: &str, current: &str) -> Option<usize> {
    let max: usize = max.trim().parse().ok()?;
    Some(max.saturating_sub(current.trim().parse().ok()?))
}

/// How far past the front the helpers may fault in: `ahead` times the trace's large bytes, and below half of the
/// memory still available (nothing where that is unknown).
fn ahead_limit(ahead: usize, traced: usize, headroom: Option<usize>) -> usize {
    headroom.map_or(0, |room| ahead.saturating_mul(traced).min(room / 2))
}

/// Where the front moves when the memory left (`room`) is below the bytes faulted in ahead of it (from `bump` to
/// `populated`): past the excess, in whole slices (at most to `populated`); `bump` itself when nothing is in excess or
/// the memory left is unknown.
fn front_past_excess(bump: usize, populated: usize, room: Option<usize>) -> usize {
    let held = populated.saturating_sub(bump);
    match room {
        Some(room) if room < held => bump + (held - room).next_multiple_of(SLICE).min(held),
        _ => bump,
    }
}

/// One region's address space ([`span_of`] of this machine's; 0 where unknown: no reserve). Only the pages faulted in
/// or written take memory; a region serves each range once before it is reused, so the span bounds the bytes it serves
/// per run.
fn span() -> usize {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sysconf has no preconditions.
        let (pages, page) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
        let ram = usize::try_from(pages).unwrap_or(0).saturating_mul(usize::try_from(page).unwrap_or(0));
        let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: a valid rlimit out-parameter.
        let as_limit = (unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut limit) } == 0 && limit.rlim_cur != libc::RLIM_INFINITY)
            .then(|| usize::try_from(limit.rlim_cur).unwrap_or(usize::MAX));
        let strict = std::fs::read_to_string("/proc/sys/vm/overcommit_memory").is_ok_and(|v| v.trim() == "2");
        span_of(ram, as_limit, strict)
    }
    #[cfg(not(target_os = "linux"))]
    span_of(0, None, false)
}

/// A region's span on a machine of `ram` bytes, under an `RLIMIT_AS` of `as_limit` bytes (None: unlimited), in 2 MiB
/// units: twice the memory, at most [`SPAN_MAX`], the [`REGIONS`] regions together at most a quarter of the limit; none
/// under strict overcommit.
fn span_of(ram: usize, as_limit: Option<usize>, strict_overcommit: bool) -> usize {
    if strict_overcommit {
        return 0;
    }
    let span = ram.saturating_mul(2).min(SPAN_MAX).min(as_limit.map_or(usize::MAX, |l| l / (4 * REGIONS)));
    span / SLICE * SLICE
}

/// Whether the owner's trace runs (from [`arm`] to [`trace_done`]), and the bytes of the blocks of at least 2 MiB
/// allocated meanwhile (fresh blocks and growth): the reserve's measure of the proof.
static TRACING: AtomicBool = AtomicBool::new(false);
static TRACE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Whether the kernel refused `MADV_POPULATE_WRITE` (before Linux 5.14): the reserve is then off for the process, its
/// region no longer serving (it would only copy the blocks that grow, with no page faulted in ahead).
static UNSUPPORTED: AtomicBool = AtomicBool::new(false);

/// Whether the pool's `RoomAllocator`, the only caller of [`take`], serves this process: it has allocated a block of
/// 2 MiB or more ([`traced`]; the trace's chunk that starts the page helpers is one).
static ROOM_ALLOCATOR: AtomicBool = AtomicBool::new(false);

/// Whether a trace owns the reserve (from its [`arm`] to its [`trace_done`]), or [`release_ahead`] gives pages back.
static OWNED: AtomicBool = AtomicBool::new(false);

/// Bytes the reserve has handed out in this process (2 MiB extents), the traces that armed it, and the bytes faulted in
/// ahead that it gave back unused.
static SERVED: AtomicUsize = AtomicUsize::new(0);
static ARMS: AtomicUsize = AtomicUsize::new(0);
static RELEASED: AtomicUsize = AtomicUsize::new(0);

/// One reserve mapping: `[base, base + len)`, handed out below `bump`, faulted in below `populated` (roughly). Its
/// owner writes `base` and `len` once, before it publishes the region; a reuse restarts `bump` and `populated` only.
struct Region {
    base: AtomicUsize,
    len: AtomicUsize,
    bump: AtomicUsize,
    populated: AtomicUsize,
    /// The extents of the blocks it handed out and that are not freed yet, plus those of the takes on it in flight: a
    /// take counts its block (a resize its growth) before it moves the front, and never wraps the count ([`count_in`]).
    /// The region is reused only at 0.
    live: AtomicUsize,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Region = Region {
    base: AtomicUsize::new(0),
    len: AtomicUsize::new(0),
    bump: AtomicUsize::new(0),
    populated: AtomicUsize::new(0),
    live: AtomicUsize::new(0),
};
static REGION: [Region; REGIONS] = [EMPTY; REGIONS];
/// Regions mapped so far (their ranges stay reserved for the process's life; ownership checks scan them). Only the
/// owner raises it, after it has written the new region's range.
static MAPPED: AtomicUsize = AtomicUsize::new(0);
/// The region that serves new blocks, plus one (0: none). Only the owner sets it.
static CURRENT: AtomicUsize = AtomicUsize::new(0);

/// The helpers of the arm that owns the reserve, or of the last one. Only an owner (under [`OWNED`]) takes it over, and
/// only after the helpers before it have returned ([`halt`]); every wait for the helpers runs under [`OWNED`] too.
struct Control {
    stop: AtomicBool,
    helpers: AtomicUsize,
    armed_ns: AtomicU64,
}
static CONTROL: Control = Control { stop: AtomicBool::new(false), helpers: AtomicUsize::new(0), armed_ns: AtomicU64::new(0) };

/// The slice each helper is faulting in (its address; 0: none). A helper publishes it before it checks that the slice
/// is not handed out yet, and every move of a region's front is sequentially consistent: a range handed out (or skipped)
/// before a helper's check is never faulted in, and one handed out after waits, before its pages go back to the kernel,
/// until no helper faults in a slice of it ([`out_of_flight`]). So no page is faulted in under a range given back.
static IN_FLIGHT: [AtomicUsize; MAX_THREADS] = [const { AtomicUsize::new(0) }; MAX_THREADS];
/// The smallest block the reserve serves; `usize::MAX` until the first region is mapped, so that the allocator's
/// checks fail at one load.
static MIN: AtomicUsize = AtomicUsize::new(usize::MAX);

fn extent(size: usize) -> usize {
    size.next_multiple_of(SLICE)
}

/// The region a trace armed, which it hands back at its end ([`trace_done`]), or when dropped otherwise (an unwind).
#[must_use]
pub(crate) struct Armed(usize);

impl Drop for Armed {
    /// The owner's trace ended (its page helpers stop): the helpers stop after their current slice, and the next trace
    /// may own the reserve. The region keeps serving, its front faulted in, the rest as fresh pages.
    fn drop(&mut self) {
        let r = &REGION[self.0];
        TRACING.store(false, Relaxed);
        CONTROL.stop.store(true, Relaxed);
        note(Kind::TraceDone, r.populated.load(Relaxed).min(r.len.load(Relaxed)), r.bump.load(Relaxed), 0);
        OWNED.store(false, Release);
    }
}

/// The trace started: unless switched off, or another trace owns the reserve (this one then runs without it), take a
/// region (the current one reused or kept, another reused, or a new one) and start its helpers.
pub(crate) fn arm() -> Option<Armed> {
    let c = config();
    if !c.on || !cfg!(target_os = "linux") || !ROOM_ALLOCATOR.load(Relaxed) || UNSUPPORTED.load(Relaxed) {
        return None;
    }
    if OWNED.compare_exchange(false, true, Acquire, Relaxed).is_err() {
        return None;
    }
    let armed = arm_owned(c);
    if armed.is_none() {
        OWNED.store(false, Release);
    }
    armed
}

/// [`arm`] for the owner: no other thread maps, retires or reuses a region, moves [`CURRENT`] or touches [`CONTROL`]
/// meanwhile.
fn arm_owned(c: &Config) -> Option<Armed> {
    if memory_locked() {
        // The current region stops serving too (its blocks' pages would not go back when freed), retired: its pages
        // faulted in ahead go back, and a later arm reuses it once its blocks are freed. With helpers that do not
        // return in time it only stops serving.
        if halt(HALT_NS) {
            if let Some(i) = CURRENT.swap(0, AcqRel).checked_sub(1) {
                retire(i);
            }
        } else {
            CURRENT.store(0, Release);
        }
        return None;
    }
    // The helpers of the arm before (its trace has ended and stopped them) return within a slice; none runs while this
    // arm reuses a region or takes their control over. One that does not return in time leaves this trace without the
    // reserve.
    if !halt(HALT_NS) || UNSUPPORTED.load(Relaxed) {
        return None;
    }
    let slot = region_for_arm(CURRENT.load(Acquire).checked_sub(1))?;
    let r = &REGION[slot];
    CONTROL.armed_ns.store(now_ns(), Relaxed);
    TRACE_BYTES.store(0, Relaxed);
    TRACING.store(true, Release);
    MIN.store(super::pool::MIN_BYTES.max(SLICE), Release);
    CURRENT.store(slot + 1, Release);
    ARMS.fetch_add(1, Relaxed);
    census_start(c);
    note(Kind::Arm, r.len.load(Relaxed), r.bump.load(Relaxed), 0);
    if c.ahead == 0 {
        return Some(Armed(slot));
    }
    // Taken over after `halt` saw no helper: none of the arm before sees the stop cleared. Counted before they start;
    // each one that fails to start is taken off again, each one that returns takes itself off.
    CONTROL.stop.store(false, Relaxed);
    CONTROL.helpers.fetch_add(c.threads, AcqRel);
    // Each helper's time per slice at the paced rate (0: unpaced).
    let pace_ns = if c.rate == 0 { 0 } else { (SLICE as u128 * 1_000_000_000 * c.threads as u128 / c.rate as u128) as u64 };
    for j in 0..c.threads {
        let ahead = c.ahead;
        let spawned = std::thread::Builder::new()
            .name("magnetar-reserve".into())
            .stack_size(256 << 10)
            .spawn(move || help(slot, j, ahead, pace_ns));
        if spawned.is_err() {
            CONTROL.helpers.fetch_sub(1, AcqRel);
        }
    }
    Some(Armed(slot))
}

/// Whether this process has locked memory (`VmLck` of `/proc/self/status` above 0).
fn memory_locked() -> bool {
    std::fs::read_to_string("/proc/self/status").ok().as_deref().and_then(locked_bytes).is_some_and(|b| b > 0)
}

/// `VmLck` of `/proc/self/status`, in bytes.
fn locked_bytes(status: &str) -> Option<usize> {
    let line = status.lines().find(|l| l.starts_with("VmLck:"))?;
    line["VmLck:".len()..].trim().trim_end_matches("kB").trim().parse::<usize>().ok()?.checked_mul(1024)
}

/// The region an arm serves from, `current` the one that served before: the current one reused when none of its
/// blocks is live; else another retired one whose blocks are all freed, reused; else a new one while fewer than
/// [`REGIONS`] are mapped; else the current one kept as it is. The one left behind is retired. None when there is no
/// region to serve from.
fn region_for_arm(current: Option<usize>) -> Option<usize> {
    if let Some(i) = current {
        if REGION[i].live.load(Acquire) == 0 {
            CURRENT.store(0, Release);
            retire(i);
            if reuse(i) {
                return Some(i);
            }
            // A take on it was still in flight: it stays retired.
            return other_region(None);
        }
    }
    let other = other_region(current);
    match (other, current) {
        (Some(j), Some(i)) => {
            CURRENT.store(0, Release);
            retire(i);
            Some(j)
        }
        (None, Some(i)) => Some(i),
        (other, None) => other,
    }
}

/// A region other than `current` to serve from: a retired one whose blocks are all freed, reused, else a new one while
/// fewer than [`REGIONS`] are mapped.
fn other_region(current: Option<usize>) -> Option<usize> {
    let mapped = MAPPED.load(Acquire);
    if let Some(j) = (0..mapped).find(|&j| Some(j) != current && reuse(j)) {
        return Some(j);
    }
    if mapped == REGIONS {
        return None;
    }
    let len = span();
    if len == 0 {
        return None;
    }
    let base = map(len)?;
    let r = &REGION[mapped];
    r.base.store(base, Relaxed);
    r.len.store(len, Relaxed);
    // Published: its range is readable by every thread that sees the new count.
    MAPPED.store(mapped + 1, Release);
    Some(mapped)
}

/// The owner's trace ended: [`Armed`]'s drop.
pub(crate) fn trace_done(armed: Armed) {
    drop(armed);
}

/// A frontend ended (the pool was cleared): the pages faulted in and not handed out go back to the kernel, unless a
/// trace owns the reserve (the region and the pages ahead are its own). The front moves past them first, so no block
/// is handed out of the range given back; the region keeps serving after it.
pub(crate) fn release_ahead() {
    if OWNED.compare_exchange(false, true, Acquire, Relaxed).is_err() {
        return;
    }
    // Helpers that do not return in time leave the pages where they are.
    if let Some(i) = CURRENT.load(Acquire).checked_sub(1).filter(|_| halt(HALT_NS)) {
        let r = &REGION[i];
        let ahead = r.populated.load(Relaxed).min(r.len.load(Relaxed));
        let mut at = r.bump.load(Relaxed);
        while at < ahead {
            match r.bump.compare_exchange_weak(at, ahead, SeqCst, Relaxed) {
                Ok(_) => {
                    note(Kind::Released, ahead - at, at, 0);
                    RELEASED.fetch_add(ahead - at, Relaxed);
                    discard(r.base.load(Relaxed) + at, ahead - at);
                    break;
                }
                Err(now) => at = now,
            }
        }
    }
    OWNED.store(false, Release);
}

/// Gives the pages faulted in ahead back when dropped ([`release_ahead`]; nothing while a trace owns the reserve). A
/// proof holds one from its parts' assembly to its end (`assemble`'s parts and `e2e::prove`), so they go back on every
/// exit, not only at Mosaic's clear of the pool.
pub(crate) struct ReleaseAhead;

impl Drop for ReleaseAhead {
    fn drop(&mut self) {
        release_ahead();
    }
}

/// Stop serving from region `i` and give back its pages not handed out (the owner, its helpers halted).
fn retire(i: usize) {
    let r = &REGION[i];
    let len = r.len.load(Relaxed);
    let used = r.bump.swap(len, SeqCst).min(len);
    discard(r.base.load(Relaxed) + used, len - used);
}

/// Reuse retired region `i` (the owner, no helper running) when none of its blocks is live: every page goes back to
/// the kernel and reads zero again, then its front restarts at 0. False when a block of it is live, a take on it is in
/// flight, or the kernel refused the discard (the region is then not reused).
fn reuse(i: usize) -> bool {
    let r = &REGION[i];
    let (base, len) = (r.base.load(Relaxed), r.len.load(Relaxed));
    // Retired (a take fails on it) and empty. A take counts its block before it moves the front, and the retiring swap
    // reads every front a take moved before: a block taken before the retirement is seen here.
    if r.bump.load(Acquire) < len || r.live.load(Acquire) != 0 {
        return false;
    }
    if !discard(base, len) {
        return false;
    }
    note(Kind::Reused, len, i, 0);
    r.populated.store(0, Relaxed);
    // A read-modify-write, so that a take whose move of the front reads this value or a later one sees the discard.
    r.bump.compare_exchange(len, 0, SeqCst, Relaxed).is_ok()
}

/// Stop the helpers and wait until they return, so that no page is faulted in after its range is given back: false
/// when they have not within `ns` nanoseconds (the caller then skips what needed it). Each sees the stop within one
/// slice faulted in or one sleep of at most a millisecond.
fn halt(ns: u64) -> bool {
    CONTROL.stop.store(true, Relaxed);
    let start = now_ns();
    while CONTROL.helpers.load(Acquire) != 0 {
        if now_ns().saturating_sub(start) >= ns {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
    true
}

/// A helper's place in [`CONTROL`]'s count: taken off when the helper returns ([`Leave::now`]), or when it unwinds.
struct Leave(bool);

impl Leave {
    /// Taken off: whether this helper was the last.
    fn now(mut self) -> bool {
        self.0 = true;
        CONTROL.helpers.fetch_sub(1, AcqRel) == 1
    }
}

impl Drop for Leave {
    fn drop(&mut self) {
        if !self.0 {
            CONTROL.helpers.fetch_sub(1, AcqRel);
        }
    }
}

/// Helper `j` of region `i`: faults in the next slice not handed out yet, front to back, as far past the front as
/// [`ahead_limit`] allows (waiting while it is that far ahead), one slice per `pace_ns` at most, until it is stopped.
fn help(i: usize, j: usize, ahead: usize, pace_ns: u64) {
    let leave = Leave(false);
    let r = &REGION[i];
    let (base, len) = (r.base.load(Relaxed), r.len.load(Relaxed));
    // The memory left, read again after every CHECK slices this helper faults in or waits for.
    const CHECK: usize = 16;
    let (mut room, mut since_check, mut due) = (headroom(), 0, now_ns());
    while !CONTROL.stop.load(Relaxed) {
        if pace_ns != 0 {
            // Paced: wait for the next slice's time, a millisecond at most between looks at the stop.
            let now = now_ns();
            if now < due {
                std::thread::sleep(std::time::Duration::from_nanos((due - now).min(1_000_000)));
                continue;
            }
        }
        let off = r.populated.load(Relaxed);
        if off >= len {
            break;
        }
        let bump = r.bump.load(Relaxed);
        if off < bump {
            // Handed out: its owner faults it in. Skip ahead to the front.
            r.populated.fetch_max(bump, Relaxed);
            continue;
        }
        if since_check >= CHECK {
            (room, since_check) = (headroom(), 0);
            give_back_excess(r, room);
        }
        if off + SLICE > bump.saturating_add(ahead_limit(ahead, TRACE_BYTES.load(Relaxed), room)) {
            std::thread::sleep(std::time::Duration::from_micros(200));
            since_check += 1;
            continue;
        }
        if r.populated.compare_exchange(off, off + SLICE, AcqRel, Relaxed).is_err() {
            continue;
        }
        IN_FLIGHT[j].store(base + off, SeqCst);
        if r.bump.load(SeqCst) > off {
            // Handed out (or given back) since: its owner faults it in.
            IN_FLIGHT[j].store(0, SeqCst);
            continue;
        }
        let populated = populate_slice(base + off);
        IN_FLIGHT[j].store(0, SeqCst);
        match populated {
            Populated::Done => {}
            // A kernel without the advice: no helper faults in anything, and the region stops serving (the blocks it
            // served stay its own).
            Populated::Unsupported => {
                UNSUPPORTED.store(true, Relaxed);
                CONTROL.stop.store(true, Relaxed);
                CURRENT.store(0, Release);
                break;
            }
            // The kernel could not fault the slice in (`ENOMEM` at a memory limit, a signal): this helper stops.
            Populated::Failed => break,
        }
        since_check += 1;
        if pace_ns != 0 {
            due = due.max(now_ns().saturating_sub(pace_ns)) + pace_ns;
        }
    }
    if leave.now() {
        let ns = now_ns().saturating_sub(CONTROL.armed_ns.load(Relaxed));
        let done = r.populated.load(Relaxed).min(len);
        note(Kind::Populated, done, ns as usize, 0);
        super::measure::note(|| {
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            format!(
                "reserve: helpers done {:.3} GiB faulted in, {:.3} GiB handed out, {:.3} GiB traced, {:.3} s after arm",
                gib(done),
                gib(r.bump.load(Relaxed).min(len)),
                gib(TRACE_BYTES.load(Relaxed)),
                ns as f64 * 1e-9
            )
        });
    }
}

/// `MADV_POPULATE_WRITE` on the slice at `at` (a test may make one slice fail, or be refused).
fn populate_slice(at: usize) -> Populated {
    #[cfg(test)]
    if tests::FAILING_SLICE.load(Relaxed) == at {
        return if tests::REFUSED.load(Relaxed) { Populated::Unsupported } else { Populated::Failed };
    }
    super::prefault::populate_write(at, at + SLICE)
}

/// When the memory left (`room`) is below the bytes faulted in ahead of `r`'s front, give the excess back: the front
/// moves past it first, so no block is handed out of the range given back, then its pages go back to the kernel.
fn give_back_excess(r: &Region, room: Option<usize>) {
    let bump = r.bump.load(Relaxed);
    let to = front_past_excess(bump, r.populated.load(Relaxed).min(r.len.load(Relaxed)), room);
    if to > bump && r.bump.compare_exchange(bump, to, SeqCst, Relaxed).is_ok() {
        note(Kind::Released, to - bump, bump, 2);
        RELEASED.fetch_add(to - bump, Relaxed);
        let start = r.base.load(Relaxed) + bump;
        out_of_flight(start, to - bump);
        discard(start, to - bump);
    }
}

/// A block of `size` bytes allocated by the pool's `RoomAllocator` (or grown from `old`): a large one marks the
/// allocator as this process's, and counts while the owner's trace runs.
pub(crate) fn traced(size: usize, old: usize) {
    if size < SLICE {
        return;
    }
    if !ROOM_ALLOCATOR.load(Relaxed) {
        ROOM_ALLOCATOR.store(true, Relaxed);
    }
    if size > old && TRACING.load(Relaxed) {
        TRACE_BYTES.fetch_add(size - old, Relaxed);
    }
}

/// The traces that armed the reserve, the regions mapped, the bytes handed out and the bytes faulted in ahead and given
/// back unused so far in this process, and those faulted in ahead of the current region's front now.
pub(crate) fn served() -> [usize; 5] {
    let ahead = CURRENT.load(Acquire).checked_sub(1).map_or(0, |i| {
        let r = &REGION[i];
        r.populated.load(Relaxed).min(r.len.load(Relaxed)).saturating_sub(r.bump.load(Relaxed))
    });
    [ARMS.load(Relaxed), MAPPED.load(Acquire), SERVED.load(Relaxed), RELEASED.load(Relaxed), ahead]
}

/// The share `(num, den)` of a zeroed block, from its start, that keeps the pages faulted in ahead when no [`Written`]
/// scope says otherwise: its first half.
const HALF: (usize, usize) = (1, 2);

thread_local! {
    /// The share of the zeroed blocks this thread takes that keeps the pages faulted in ahead ([`Written`]). A constant
    /// initialiser and no destructor: read from the global allocator, it neither allocates nor registers anything.
    static WRITTEN: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new(HALF) };
}

/// While it lives, the zeroed blocks this thread takes from the reserve keep the pages faulted in ahead over the share
/// of their bytes, from the start, that their owner writes ([`written`]: `num / den`, rounded up to whole slices),
/// instead of over their first half; dropped, the share in force before comes back.
///
/// A residency hint only: the pages faulted in ahead read zero (the helpers fault them in without writing a byte), as
/// the ones given back do, so no byte any reader sees changes. It saves the owner's writes the faults on pages that the
/// helpers had already faulted in. The pages it keeps are resident from the take instead of from the owner's write:
/// earlier, by at most the pages faulted in ahead past the block's first half. A share larger than the owner writes
/// keeps untouched pages resident; the share counts whole slices of the block's extent, so even a full one keeps the
/// slack past the block's size in its last slice (one huge page with transparent huge pages, written or not).
///
/// Scopes nest: drop them in the reverse order of their creation (debug builds check it).
#[must_use]
pub(crate) struct Written {
    before: (usize, usize),
    /// The share this scope set, for the order check.
    #[cfg(debug_assertions)]
    set: (usize, usize),
    /// The scope is its thread's: not sent elsewhere.
    _thread: std::marker::PhantomData<*const ()>,
}

/// A [`Written`] scope: the zeroed blocks this thread takes meanwhile are written in their first `num / den` (a `num`
/// above `den` counts as `den`). `den` is positive (debug builds check it; a release build takes 0 as the whole block).
pub(crate) fn written(num: usize, den: usize) -> Written {
    debug_assert!(den > 0, "a written share of a zero denominator");
    let share = if den == 0 { (1, 1) } else { (num.min(den), den) };
    Written {
        before: WRITTEN.with(|w| w.replace(share)),
        #[cfg(debug_assertions)]
        set: share,
        _thread: std::marker::PhantomData,
    }
}

/// A [`Written`] scope for blocks their owner writes in full before it frees them.
pub(crate) fn written_in_full() -> Written {
    written(1, 1)
}

impl Drop for Written {
    fn drop(&mut self) {
        WRITTEN.with(|w| {
            #[cfg(debug_assertions)]
            assert_eq!(w.get(), self.set, "Written scopes dropped out of order");
            w.set(self.before);
        });
    }
}

/// The bytes from the start of a zeroed block of extent `ext` (whole slices) that keep the pages faulted in ahead under
/// the share `(num, den)`: rounded up to whole slices, at most the block.
fn kept(ext: usize, (num, den): (usize, usize)) -> usize {
    let share = (ext as u128 * num as u128).div_ceil(den.max(1) as u128);
    usize::try_from(share).unwrap_or(ext).min(ext).next_multiple_of(SLICE).min(ext)
}

/// A block of `layout` from the current reserve's front, if it serves this size and has room. A `zeroed` block keeps
/// the pages faulted in ahead in its first half only, or over the share a [`Written`] scope of this thread gives: the
/// rest go back to the kernel before it is handed out (they read zero again), so that a table padded to a power of two,
/// which its owner writes in its rows only, keeps no faulted-in zero tail.
pub(crate) fn take(layout: Layout, zeroed: bool) -> Option<*mut u8> {
    let size = layout.size();
    if size < MIN.load(Relaxed) || layout.align() > SLICE {
        return None;
    }
    let i = CURRENT.load(Acquire).checked_sub(1)?;
    let r = &REGION[i];
    let (ext, len) = (extent(size), r.len.load(Relaxed));
    // Counted before the front moves, so that the region is not reused while this take may still succeed ([`reuse`]).
    if !count_in(&r.live, ext, len) {
        return None;
    }
    let mut at = r.bump.load(Relaxed);
    loop {
        if at.checked_add(ext).is_none_or(|end| end > len) {
            r.live.fetch_sub(ext, Release);
            return None;
        }
        match r.bump.compare_exchange_weak(at, at + ext, SeqCst, Relaxed) {
            Ok(_) => break,
            Err(now) => at = now,
        }
    }
    SERVED.fetch_add(ext, Relaxed);
    let base = r.base.load(Relaxed);
    let mut ahead = r.populated.load(Relaxed).saturating_sub(at).min(ext);
    let keep = kept(ext, WRITTEN.try_with(std::cell::Cell::get).unwrap_or(HALF));
    if zeroed && ahead > keep {
        // Not handed out yet: no one reads or writes these pages.
        out_of_flight(base + at + keep, ahead - keep);
        discard(base + at + keep, ahead - keep);
        note(Kind::Released, ahead - keep, at + keep, 1);
        ahead = keep;
    }
    note(Kind::Reserve, size, ahead, 1);
    Some((base + at) as *mut u8)
}

/// Count `ext` more bytes in `live`, a region's count, before its front moves for them: false, with `live` untouched,
/// when the region (`len` bytes) cannot hold the extent or the sum would not fit a `usize`. So the count never wraps,
/// whatever the requests: an extent stays counted from here until its block is freed, or until the take or growth that
/// counted it fails, and 0 means that every extent counted was taken off again. (A take that has not counted yet may
/// still be on its way: [`reuse`] relies on the retired front for it.)
fn count_in(live: &AtomicUsize, ext: usize, len: usize) -> bool {
    ext <= len
        && live
            .fetch_update(AcqRel, Acquire, |v| v.checked_add(ext))
            .is_ok()
}

/// The region that holds `p`, for a block of `size` (only blocks of at least [`MIN`] can be the reserve's).
fn owner(p: *mut u8, size: usize) -> Option<&'static Region> {
    if size < MIN.load(Relaxed) {
        return None;
    }
    let p = p as usize;
    REGION[..MAPPED.load(Acquire)].iter().find(|r| {
        let base = r.base.load(Relaxed);
        p >= base && p < base + r.len.load(Relaxed)
    })
}

/// Free `p` (a block of `size`) if the reserve holds it: its pages go back to the kernel. False when it is not the
/// reserve's (the caller frees it).
pub(crate) fn give_back(p: *mut u8, size: usize) -> bool {
    let Some(r) = owner(p, size) else { return false };
    out_of_flight(p as usize, extent(size));
    discard(p as usize, extent(size));
    r.live.fetch_sub(extent(size), Release);
    true
}

/// Resize a block the reserve holds (None when it is not the reserve's): in place when it shrinks and stays served
/// here, or grows at the reserve's front; else moved (copied) to a fresh block, from the reserve when it serves the new
/// size, from the system allocator otherwise.
///
/// # Safety
/// As [`GlobalAlloc::realloc`].
pub(crate) unsafe fn resize(p: *mut u8, layout: Layout, new_size: usize) -> Option<*mut u8> {
    let r = owner(p, layout.size())?;
    let (old_ext, new_ext) = (extent(layout.size()), extent(new_size));
    if new_size >= MIN.load(Relaxed) {
        if new_ext <= old_ext {
            out_of_flight(p as usize + new_ext, old_ext - new_ext);
            discard(p as usize + new_ext, old_ext - new_ext);
            r.live.fetch_sub(old_ext - new_ext, Release);
            return Some(p);
        }
        let (at, len) = (p as usize - r.base.load(Relaxed), r.len.load(Relaxed));
        // The growth counted before the front moves, as a take counts its block.
        if at + new_ext <= len && count_in(&r.live, new_ext - old_ext, len) {
            if r.bump
                .compare_exchange(at + old_ext, at + new_ext, SeqCst, Relaxed)
                .is_ok()
            {
                return Some(p);
            }
            r.live.fetch_sub(new_ext - old_ext, Release);
        }
    }
    let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else { return Some(std::ptr::null_mut()) };
    let q = match take(new_layout, false) {
        Some(q) => q,
        None => {
            // SAFETY: a valid nonzero layout (realloc's contract: new_size > 0).
            let q = unsafe { System.alloc(new_layout) };
            if !q.is_null() {
                super::pool::advise_huge(q, new_size);
            }
            q
        }
    };
    if q.is_null() {
        return Some(q);
    }
    // SAFETY: both blocks hold at least the bytes copied, and they do not overlap (q is a fresh block).
    unsafe { std::ptr::copy_nonoverlapping(p, q, layout.size().min(new_size)) };
    note(Kind::Moved, new_size, layout.size(), 0);
    out_of_flight(p as usize, old_ext);
    discard(p as usize, old_ext);
    r.live.fetch_sub(old_ext, Release);
    Some(q)
}

/// Map `len` bytes on a 2 MiB boundary, without reserving swap, advised for huge pages (unless the pool's advice is
/// off).
#[cfg(target_os = "linux")]
fn map(len: usize) -> Option<usize> {
    let total = len.checked_add(SLICE)?;
    // SAFETY: a fresh private anonymous mapping; no existing memory is touched.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    let start = (p as usize).next_multiple_of(SLICE);
    // SAFETY: the unaligned head and the tail beyond `len` are parts of the mapping just made, unused.
    unsafe {
        if start > p as usize {
            libc::munmap(p, start - p as usize);
        }
        let end = start + len;
        let map_end = p as usize + total;
        if map_end > end {
            libc::munmap(end as *mut libc::c_void, map_end - end);
        }
        if super::pool::huge_pages() {
            libc::madvise(start as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
        }
    }
    Some(start)
}

#[cfg(not(target_os = "linux"))]
fn map(_: usize) -> Option<usize> {
    None
}

/// Wait until no helper faults in a slice of `[start, start + len)`, a range handed out or skipped (each faults in one
/// slice at a time; one that starts after the range was handed out sees it so and skips it). A second at most: past it,
/// the pages a helper still faults in there stay resident until the region is reused.
fn out_of_flight(start: usize, len: usize) {
    let end = start.saturating_add(len);
    let mut since = None;
    for slot in &IN_FLIGHT {
        let mut spins = 0;
        loop {
            let at = slot.load(SeqCst);
            if at == 0 || at >= end || at + SLICE <= start {
                break;
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let t0 = *since.get_or_insert_with(now_ns);
            if now_ns() - t0 > 1_000_000_000 {
                return;
            }
            std::thread::yield_now();
        }
    }
}

/// Give the pages of `[start, start + len)` back to the kernel (the range stays mapped and reads zero after): false
/// when the kernel refused.
fn discard(start: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    #[cfg(target_os = "linux")]
    // SAFETY: the range lies in a reserve mapping and holds no live block (freed, or never handed out).
    unsafe {
        libc::madvise(start as *mut libc::c_void, len, libc::MADV_DONTNEED) == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = start;
        false
    }
}

fn now_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid timespec out-parameter.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

// ---- Census (measurement): the large allocations after the arm, written at exit ----

#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Kind {
    Alloc = 0,
    AllocZeroed = 1,
    Realloc = 2,
    Free = 3,
    /// A trace armed the reserve (its region's length, its front).
    Arm = 4,
    /// The helpers returned (bytes faulted in, nanoseconds after the arm).
    Populated = 5,
    /// A block served from the reserve (size, bytes faulted in ahead at that moment).
    Reserve = 6,
    /// A reserve block moved by a resize (new size, old size).
    Moved = 7,
    /// The trace ended, the helpers stopping (faulted-in cursor, handed-out bytes).
    TraceDone = 8,
    /// Pages faulted in and given back unused (bytes, offset): at the pool's clear (flags 0), past the share a zeroed
    /// block taken keeps (its first half, or its [`Written`] share; flags 1), or past the memory left (flags 2).
    Released = 9,
    /// A retired region reused, all its pages given back (its length, its slot).
    Reused = 10,
}

const CENSUS_CAP: usize = 1 << 18;
static EVENTS: [[AtomicU64; 4]; CENSUS_CAP] = [const { [const { AtomicU64::new(0) }; 4] }; CENSUS_CAP];
static NEXT: AtomicUsize = AtomicUsize::new(0);
static CENSUS_ON: AtomicBool = AtomicBool::new(false);

fn census_start(c: &Config) {
    static ONCE: OnceLock<()> = OnceLock::new();
    if c.census.is_none() {
        return;
    }
    ONCE.get_or_init(|| {
        CENSUS_ON.store(true, Release);
        extern "C" fn dump_at_exit() {
            dump();
        }
        // SAFETY: registers a plain extern "C" function.
        unsafe { libc::atexit(dump_at_exit) };
    });
}

/// Record one large event, if the census is on (sizes below 2 MiB are not recorded).
pub(crate) fn note(kind: Kind, size: usize, old: usize, flags: u64) {
    if !CENSUS_ON.load(Relaxed) {
        return;
    }
    if size < SLICE && old < SLICE && !matches!(kind, Kind::Arm | Kind::Populated | Kind::TraceDone | Kind::Reused) {
        return;
    }
    let i = NEXT.fetch_add(1, Relaxed);
    if i >= CENSUS_CAP {
        return;
    }
    let e = &EVENTS[i];
    e[0].store(now_ns(), Relaxed);
    e[1].store(kind as u64 | flags << 8, Relaxed);
    e[2].store(size as u64, Relaxed);
    e[3].store(old as u64, Relaxed);
}

fn dump() {
    let Some(path) = config().census.as_ref() else { return };
    let n = NEXT.load(Acquire).min(CENSUS_CAP);
    let mut out = String::with_capacity(64 * n + 256);
    out.push_str("# t_ns\tkind\tsize\told\tflags\n");
    for e in &EVENTS[..n] {
        let w = e[1].load(Relaxed);
        out.push_str(&format!("{}\t{}\t{}\t{}\t{}\n", e[0].load(Relaxed), w & 0xff, e[2].load(Relaxed), e[3].load(Relaxed), w >> 8));
    }
    for (i, r) in REGION[..MAPPED.load(Acquire)].iter().enumerate() {
        out.push_str(&format!(
            "# region {i} len {} bump {} populated {} live {}\n",
            r.len.load(Relaxed),
            r.bump.load(Relaxed),
            r.populated.load(Relaxed),
            r.live.load(Relaxed)
        ));
    }
    if NEXT.load(Relaxed) > CENSUS_CAP {
        out.push_str(&format!("# dropped {}\n", NEXT.load(Relaxed) - CENSUS_CAP));
    }
    let _ = std::fs::write(path, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that arm the reserve, which is the process's: one at a time.
    fn exclusive() -> std::sync::MutexGuard<'static, ()> {
        static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
        ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// An arm, retried while another trace of this process (another test's) owns the reserve; two minutes at most.
    #[cfg(target_os = "linux")]
    fn arm_retried() -> Armed {
        ROOM_ALLOCATOR.store(true, Relaxed);
        let start = now_ns();
        loop {
            if let Some(armed) = arm() {
                return armed;
            }
            assert!(now_ns() - start < 120_000_000_000, "no arm within two minutes");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// A test that returns early says so on the test log, and why: libtest holds back what `print!` and `eprint!` write
    /// in a test that passes, but not what is written to the standard error stream itself, so a pass that checked
    /// nothing stays visible.
    #[cfg(target_os = "linux")]
    fn skipped(why: impl std::fmt::Display) {
        use std::io::Write;
        let test = std::thread::current()
            .name()
            .map(str::to_owned)
            .unwrap_or_default();
        let _ = writeln!(std::io::stderr(), "{test}: skipped: {why}");
    }

    /// Why no trace arms the reserve in this process, if none does.
    #[cfg(target_os = "linux")]
    fn unavailable() -> Option<String> {
        if !config().on {
            Some("MAGNETAR_PREFAULT_RESERVE turns the reserve off".into())
        } else if span() == 0 {
            Some("this host gives a region no address space (strict overcommit or a small RLIMIT_AS)".into())
        } else {
            None
        }
    }

    /// Why the helpers fault in nothing ahead in this process, if they do not.
    #[cfg(target_os = "linux")]
    fn nothing_ahead() -> Option<String> {
        (config().ahead == 0)
            .then(|| "MAGNETAR_PREFAULT_RESERVE_AHEAD=0: the helpers fault in nothing ahead".into())
    }

    /// Why no helper starts in this process, if none does.
    #[cfg(target_os = "linux")]
    fn no_helpers() -> Option<String> {
        (config().threads == 0)
            .then(|| "MAGNETAR_PREFAULT_RESERVE_THREADS=0: no helper starts".into())
    }

    /// Why the memory left is too little for a test whose helpers fault in pages ahead, if it is: below `gib` GiB, or
    /// unknown.
    #[cfg(target_os = "linux")]
    fn short_of_memory(gib: usize) -> Option<String> {
        match headroom() {
            None => Some("the memory left is unknown".into()),
            Some(room) if room < gib << 30 => Some(format!(
                "{} MiB of memory left, below {gib} GiB",
                room >> 20
            )),
            Some(_) => None,
        }
    }

    /// The process's address space (`VmSize`), in bytes.
    #[cfg(target_os = "linux")]
    fn vm_size() -> usize {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find(|l| l.starts_with("VmSize:")).unwrap();
        line["VmSize:".len()..].trim().trim_end_matches("kB").trim().parse::<usize>().unwrap() * 1024
    }

    #[test]
    fn a_region_spans_twice_the_memory_within_the_bounds() {
        let gib = |g: usize| g << 30;
        assert_eq!(span_of(gib(121), None, false), gib(242));
        // At most 1 TiB, ...
        assert_eq!(span_of(gib(4096), None, false), SPAN_MAX);
        // ... all regions together at most a quarter of RLIMIT_AS (a sixteenth each), ...
        assert_eq!(span_of(gib(121), Some(gib(64)), false), gib(4));
        assert_eq!(span_of(gib(121), Some(gib(1)), false), 64 << 20);
        // ... in 2 MiB units (none under a limit of 16 of them), and none under strict overcommit.
        assert_eq!(span_of(gib(121), Some(16 * SLICE), false), SLICE);
        assert_eq!(span_of(gib(121), Some(16 * SLICE - 1), false), 0);
        assert_eq!(span_of(gib(1) + 12345, None, false), gib(2));
        assert_eq!(span_of(gib(121), None, true), 0);
    }

    /// Many traces in one process (64, twice the cap on regions the reserve once had), every fifth keeping its block
    /// allocated across the next ones: at most [`REGIONS`] regions are mapped and the address space grows by at most
    /// their spans; every trace arms the reserve and is served (after the 33rd too); a zeroed block reads zero, though
    /// every block before it in its region was written (a region is reused only after all its pages were given back).
    #[cfg(target_os = "linux")]
    #[test]
    fn many_traces_reuse_a_few_regions() {
        let _one = exclusive();
        if let Some(why) = unavailable() {
            return skipped(why);
        }
        let before = vm_size();
        let size = 3 << 20;
        let layout = Layout::from_size_align(size, 64).unwrap();
        let mut kept = std::collections::VecDeque::new();
        for t in 0..64usize {
            let armed = arm_retried();
            traced(SLICE, 0);
            let p = take(layout, true).unwrap_or_else(|| panic!("trace {t}: the reserve served no block"));
            // SAFETY: a block of `size` bytes the reserve handed out to this test.
            let block = unsafe { std::slice::from_raw_parts_mut(p, size) };
            assert!(block.iter().all(|&b| b == 0), "trace {t}: a zeroed block holds a byte written before");
            block.fill(t as u8 | 1);
            if t % 5 == 0 {
                kept.push_back(p);
            } else {
                assert!(give_back(p, size), "trace {t}: a block the reserve served is not its own");
            }
            // Up to six kept at once: then no region may be free, and the current one keeps serving.
            if kept.len() > 6 || t % 11 == 0 {
                if let Some(q) = kept.pop_front() {
                    assert!(give_back(q, size), "trace {t}: a kept block is not the reserve's");
                }
            }
            trace_done(armed);
            if t % 3 == 0 {
                release_ahead();
            }
            assert!(MAPPED.load(Acquire) <= REGIONS);
        }
        for q in kept {
            assert!(give_back(q, size));
        }
        let grown = vm_size().saturating_sub(before);
        assert!(grown <= REGIONS * span() + (64 << 30), "the address space grew by {} GiB over 64 traces", grown >> 30);
    }

    #[test]
    fn helpers_stay_below_the_proof_and_half_the_memory_left() {
        // The trace's large bytes times the multiple, ...
        assert_eq!(ahead_limit(4, 3 << 30, Some(100 << 30)), 12 << 30);
        // ... capped at half of the memory left (a small cgroup limit: little or nothing faulted in) ...
        assert_eq!(ahead_limit(4, 3 << 30, Some(1 << 30)), 512 << 20);
        assert_eq!(ahead_limit(4, 3 << 30, Some(0)), 0);
        // ... and nothing where the memory left is unknown, nor with no large block traced.
        assert_eq!(ahead_limit(4, 3 << 30, None), 0);
        assert_eq!(ahead_limit(4, 0, Some(100 << 30)), 0);
    }

    #[test]
    fn memory_left_parses_meminfo_and_cgroup_limits() {
        let meminfo = "MemTotal:       118000000 kB\nMemFree:         1000 kB\nMemAvailable:   104857600 kB\n";
        assert_eq!(mem_available(meminfo), Some(100 << 30));
        assert_eq!(mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(cgroup_path("0::/user.slice/session-1.scope\n"), Some("/user.slice/session-1.scope"));
        assert_eq!(cgroup_path("12:memory:/x\n"), None);
        assert_eq!(cgroup_room("max\n", "123\n"), None);
        assert_eq!(cgroup_room("1073741824\n", "1000\n"), Some((1 << 30) - 1000));
        assert_eq!(cgroup_room("1000\n", "4096\n"), Some(0));
        // cgroup v1: the memory controller's line, alone or with others; none on a v2-only host.
        assert_eq!(cgroup_v1_memory_path("12:pids:/a\n11:memory:/user.slice/x\n0::/y\n"), Some("/user.slice/x"));
        assert_eq!(cgroup_v1_memory_path("4:cpu,memory:/docker/abc\n"), Some("/docker/abc"));
        assert_eq!(cgroup_v1_memory_path("4:cpuacct,cpu:/z\n0::/y\n"), None);
        // A v1 limit nobody set is a huge number: no limit in effect.
        assert!(cgroup_room("9223372036854771712\n", "1000\n").unwrap() > 1 << 60);
        // The group's directories, from the mount's root (a container's own group) down to the group's.
        assert_eq!(group_dirs("/r", "/a/b/"), ["/r", "/r/a", "/r/a/b"]);
        assert_eq!(group_dirs("/r", "/"), ["/r"]);
        // This host's own: MemAvailable is known on Linux, and the memory left never exceeds it.
        #[cfg(target_os = "linux")]
        {
            let room = headroom().expect("MemAvailable on Linux");
            assert!(room <= mem_available(&std::fs::read_to_string("/proc/meminfo").unwrap()).unwrap() + (1 << 30));
        }
    }

    /// Pages ahead in excess of the memory left go back, in whole slices, from the front; none while the memory left
    /// covers them or is unknown.
    #[test]
    fn the_excess_over_the_memory_left_goes_back() {
        let mib = |m: usize| m << 20;
        assert_eq!(front_past_excess(mib(100), mib(200), Some(mib(150))), mib(100));
        assert_eq!(front_past_excess(mib(100), mib(200), Some(mib(100))), mib(100));
        assert_eq!(front_past_excess(mib(100), mib(200), Some(mib(60))), mib(140));
        assert_eq!(front_past_excess(mib(100), mib(200), Some(mib(59))), mib(142));
        assert_eq!(front_past_excess(mib(100), mib(200), Some(0)), mib(200));
        assert_eq!(front_past_excess(mib(100), mib(200), None), mib(100));
        assert_eq!(front_past_excess(mib(300), mib(200), Some(0)), mib(300));
    }

    #[test]
    fn rates_parse_with_binary_suffixes() {
        assert_eq!(parse_bytes("12g"), Some(12 << 30));
        assert_eq!(parse_bytes(" 512M "), Some(512 << 20));
        assert_eq!(parse_bytes("7"), Some(7));
        assert_eq!(parse_bytes("x"), None);
    }

    /// Traces from several threads at once, each starting and ending its own while blocks are taken, written, checked
    /// and freed: one trace owns the reserve at a time, no block is handed out twice, every block served is recognised
    /// as the reserve's when freed, and every wait for the helpers ends (two minutes at most, or the test fails instead
    /// of hanging).
    #[test]
    fn concurrent_traces_own_the_reserve_one_at_a_time() {
        let _one = exclusive();
        // As under the pool's allocator (this test binary's allocator is the system's: no block of it is the reserve's).
        ROOM_ALLOCATOR.store(true, Relaxed);
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            std::thread::scope(|s| {
                for t in 0..8u8 {
                    s.spawn(move || {
                        for round in 0..12usize {
                            let armed = arm();
                            traced(SLICE, 0);
                            let size = (3 + (t as usize + round) % 4) << 20;
                            let layout = Layout::from_size_align(size, 64).unwrap();
                            let blocks: Vec<*mut u8> = (0..3).filter_map(|k| take(layout, k % 2 == 0)).collect();
                            // The owner's region serves until the owner hands it back: no one else retires it.
                            assert!(armed.is_none() || blocks.len() == 3, "thread {t}: the owner's region served no block");
                            for &p in &blocks {
                                // SAFETY: a block of `size` bytes the reserve handed out to this thread.
                                unsafe { std::ptr::write_bytes(p, t + 1, size) };
                            }
                            std::thread::yield_now();
                            for &p in &blocks {
                                // SAFETY: as above, written just before.
                                let block = unsafe { std::slice::from_raw_parts(p, size) };
                                assert!(block.iter().all(|&b| b == t + 1), "thread {t}: another thread wrote its block");
                                assert!(give_back(p, size), "thread {t}: a block the reserve served is not its own");
                            }
                            if let Some(armed) = armed {
                                trace_done(armed);
                            }
                            if round % 3 == 2 {
                                release_ahead();
                            }
                        }
                    });
                }
            });
            let _ = done.send(());
        });
        finished.recv_timeout(std::time::Duration::from_secs(120)).expect("the traces ended, within two minutes, without a panic");
    }

    /// A trace that drops its region without [`trace_done`] (an unwind, a handle dropped unused) hands the reserve back
    /// all the same: its helpers stop and the next trace owns it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_region_dropped_without_trace_done_hands_the_reserve_back() {
        let _one = exclusive();
        if let Some(why) = unavailable() {
            return skipped(why);
        }
        drop(arm_retried());
        let unwound = std::panic::catch_unwind(|| {
            let _armed = arm_retried();
            traced(SLICE, 0);
            panic!("the trace unwinds");
        });
        assert!(unwound.is_err());
        // Owned again within the bound (else a test hang), and its helpers stop with it.
        trace_done(arm_retried());
        let start = now_ns();
        while CONTROL.helpers.load(Acquire) != 0 {
            assert!(now_ns() - start < 10_000_000_000, "the helpers did not stop");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The slice whose fault-in fails (0: none), as the kernel's would at a memory limit, or is refused (`REFUSED`), as
    /// by a kernel without the advice.
    pub(super) static FAILING_SLICE: AtomicUsize = AtomicUsize::new(0);
    pub(super) static REFUSED: AtomicBool = AtomicBool::new(false);

    /// A kernel that refuses the advice turns the reserve off: its region stops serving, no trace arms it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_refused_advice_turns_the_reserve_off() {
        let _one = exclusive();
        if let Some(why) = unavailable().or_else(nothing_ahead).or_else(no_helpers) {
            return skipped(why);
        }
        let armed = arm_retried();
        let r = &REGION[armed.0];
        let next = r.populated.load(Acquire).max(r.bump.load(Acquire));
        REFUSED.store(true, Relaxed);
        FAILING_SLICE.store(r.base.load(Relaxed) + next, Relaxed);
        traced(SLICE, 0);
        let start = now_ns();
        while !UNSUPPORTED.load(Relaxed) {
            assert!(now_ns() - start < 10_000_000_000, "no helper tried the refused slice");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let layout = Layout::from_size_align(3 << 20, 64).unwrap();
        assert!(take(layout, false).is_none(), "the region serves after the kernel refused the advice");
        let slot = armed.0;
        trace_done(armed);
        assert!(arm().is_none(), "a trace armed the reserve after the kernel refused the advice");
        // The kernel takes the advice again (for the other tests): the region serves again until the next trace.
        FAILING_SLICE.store(0, Relaxed);
        REFUSED.store(false, Relaxed);
        owned(|| {
            UNSUPPORTED.store(false, Relaxed);
            CURRENT.store(slot + 1, Release);
        });
        trace_done(arm_retried());
    }

    /// Locked memory turns the reserve off: no trace arms it and the current region stops serving, until it is unlocked.
    /// The region is retired, not stranded: its pages faulted in ahead go back, and the next arm after the unlock reuses
    /// a region instead of mapping one.
    #[cfg(target_os = "linux")]
    #[test]
    fn locked_memory_turns_the_reserve_off() {
        assert_eq!(locked_bytes("VmPeak:\t 100 kB\nVmLck:\t       8 kB\n"), Some(8192));
        assert_eq!(locked_bytes("VmLck:\t       0 kB\n"), Some(0));
        assert_eq!(locked_bytes("VmSize: 1 kB\n"), None);
        let _one = exclusive();
        if let Some(why) = unavailable()
            .or_else(|| memory_locked().then(|| "this process has locked memory already".into()))
        {
            return skipped(why);
        }
        let slot = {
            let armed = arm_retried();
            let slot = armed.0;
            // The trace's large bytes, so that the helpers fault pages in ahead of the front (none on a kernel
            // without MADV_POPULATE_WRITE: the test then checks less).
            traced(32 << 20, 0);
            let r = &REGION[slot];
            let start = now_ns();
            while r.populated.load(Acquire).min(r.len.load(Relaxed)) <= r.bump.load(Acquire) + (4 << 20)
                && now_ns() - start < 10_000_000_000
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            trace_done(armed);
            slot
        };
        let page = super::super::pool::page_size();
        let mut block = vec![1u8; 2 * page];
        let start = (block.as_mut_ptr() as usize).next_multiple_of(page);
        // SAFETY: one page of a live block, locked and unlocked again below.
        if unsafe { libc::mlock(start as *const libc::c_void, page) } != 0 {
            // RLIMIT_MEMLOCK of 0: nothing can be locked here.
            return skipped("RLIMIT_MEMLOCK lets this process lock nothing");
        }
        assert!(memory_locked());
        // An arm that owns the reserve under locked memory leaves no region serving.
        let begun = now_ns();
        while CURRENT.load(Acquire) != 0 {
            assert!(arm().is_none(), "a trace armed the reserve under locked memory");
            assert!(now_ns() - begun < 120_000_000_000, "no arm within two minutes");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let layout = Layout::from_size_align(3 << 20, 64).unwrap();
        assert!(take(layout, false).is_none(), "the region serves under locked memory");
        // Read as an owner: the arm that stopped the region has finished with it, and none arms while memory is locked.
        let (mut bump, mut populated) = (0, 0);
        owned(|| (bump, populated) = (REGION[slot].bump.load(Acquire), REGION[slot].populated.load(Acquire)));
        assert!(populated <= bump, "pages ahead stayed in a region that stopped serving: {populated} > {bump}");
        // SAFETY: the page locked above.
        unsafe { libc::munlock(start as *const libc::c_void, page) };
        drop(block);
        let mapped = MAPPED.load(Acquire);
        trace_done(arm_retried());
        assert_eq!(MAPPED.load(Acquire), mapped, "the arm after the unlock mapped a region instead of reusing one");
    }

    /// `f` while this test owns the reserve, as an arm does: no arm or release runs meanwhile.
    #[cfg(target_os = "linux")]
    fn owned(f: impl FnOnce()) {
        let start = now_ns();
        while OWNED.compare_exchange(false, true, Acquire, Relaxed).is_err() {
            assert!(now_ns() - start < 120_000_000_000, "the reserve was not free within two minutes");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        f();
        OWNED.store(false, Release);
    }

    /// A slice that fails to fault in stops the helper that tried it; the others go on past it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_slice_that_fails_to_fault_in_stops_its_helper() {
        let _one = exclusive();
        if let Some(why) = unavailable()
            .or_else(nothing_ahead)
            .or_else(|| short_of_memory(4))
        {
            return skipped(why);
        }
        // No large byte traced yet: the helpers wait at the front.
        let armed = arm_retried();
        let r = &REGION[armed.0];
        let counted = CONTROL.helpers.load(Acquire);
        let base = r.base.load(Relaxed);
        let next = r.populated.load(Acquire).max(r.bump.load(Acquire));
        FAILING_SLICE.store(base + next, Relaxed);
        traced(SLICE, 0);
        let within = |ns: u64, done: &dyn Fn() -> bool| {
            let start = now_ns();
            while !done() {
                if now_ns() - start > ns {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            true
        };
        let stopped = within(10_000_000_000, &|| CONTROL.helpers.load(Acquire) < counted);
        let past = within(2_000_000_000, &|| r.populated.load(Acquire) > next + SLICE);
        FAILING_SLICE.store(0, Relaxed);
        let unsupported = CONTROL.stop.load(Relaxed);
        trace_done(armed);
        if unsupported || counted == 0 {
            // A kernel without the advice stopped every helper, or none started.
            return skipped(if unsupported {
                "the kernel refused the advice: every helper stopped"
            } else {
                "no helper started"
            });
        }
        assert!(stopped, "a helper went on after its slice failed to fault in");
        if counted > 1 {
            assert!(past, "the other helpers stopped too");
        }
    }

    /// Blocks taken and freed at once while the helpers fault in pages at the front: no page under a freed block stays
    /// resident (a helper never faults a slice in under a range given back).
    #[cfg(target_os = "linux")]
    #[test]
    fn no_page_stays_faulted_in_under_a_freed_block() {
        let _one = exclusive();
        if let Some(why) = unavailable()
            .or_else(nothing_ahead)
            .or_else(|| short_of_memory(8))
        {
            return skipped(why);
        }
        let armed = arm_retried();
        let arms = ARMS.load(Relaxed);
        let r = &REGION[armed.0];
        traced(64 << 20, 0);
        let (base, from) = (r.base.load(Relaxed), r.bump.load(SeqCst));
        let size = 3 << 20;
        let layout = Layout::from_size_align(size, 64).unwrap();
        for k in 0..((r.len.load(Relaxed) - from) / extent(size) / 2).min(4096) {
            let p = take(layout, k % 2 == 0).expect("the owner's region serves");
            assert!(give_back(p, size));
        }
        let to = r.bump.load(SeqCst);
        trace_done(armed);
        let start = now_ns();
        while CONTROL.helpers.load(Acquire) != 0 {
            assert!(now_ns() - start < 10_000_000_000, "the helpers did not stop");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if ARMS.load(Relaxed) != arms {
            // Another test's trace armed the reserve meanwhile: the region is its own now.
            return skipped(
                "another test's trace armed the reserve meanwhile: the region is its own now",
            );
        }
        assert_eq!(resident(base + from, to - from), 0, "pages faulted in under freed blocks stayed resident");
    }

    /// The resident pages of `[start, start + len)` (page-aligned).
    #[cfg(target_os = "linux")]
    fn resident(start: usize, len: usize) -> usize {
        let page = super::super::pool::page_size();
        let mut vec = vec![0u8; len.div_ceil(page)];
        // SAFETY: a range inside a reserve mapping, page-aligned; `vec` has one byte per page.
        let ok = unsafe { libc::mincore(start as *mut libc::c_void, len, vec.as_mut_ptr()) } == 0;
        assert!(ok, "mincore");
        vec.iter().filter(|&&b| b & 1 != 0).count() * page
    }

    /// The pages faulted in ahead stay while the trace that armed the region runs, whatever proof's guard drops, and go
    /// back when a guard drops after it (a proof that ends before Mosaic): none of them stays resident.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_proof_that_ends_before_mosaic_gives_the_pages_ahead_back() {
        let _one = exclusive();
        if let Some(why) = unavailable()
            .or_else(nothing_ahead)
            .or_else(|| short_of_memory(4))
        {
            return skipped(why);
        }
        let armed = arm_retried();
        let arms = ARMS.load(Relaxed);
        // The trace's large bytes: the helpers may fault in up to the multiple of them past the front.
        traced(32 << 20, 0);
        let r = &REGION[armed.0];
        let ahead = || r.populated.load(Acquire).min(r.len.load(Relaxed)).saturating_sub(r.bump.load(Acquire));
        let start = now_ns();
        while ahead() < 16 << 20 {
            if now_ns() - start > 10_000_000_000 {
                // A kernel without MADV_POPULATE_WRITE faults nothing in ahead.
                return skipped(
                    "no page faulted in ahead within 10 s (a kernel without MADV_POPULATE_WRITE)",
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(ReleaseAhead);
        assert!(ahead() >= 16 << 20, "pages ahead given back while the trace that armed the region runs");
        let (base, from) = (r.base.load(Relaxed), r.bump.load(Acquire));
        trace_done(armed);
        drop(ReleaseAhead);
        if ARMS.load(Relaxed) != arms {
            // Another test's trace armed the reserve meanwhile: the region and its pages are its own now.
            return skipped("another test's trace armed the reserve meanwhile: the region and its pages are its own now");
        }
        let to = r.bump.load(Acquire);
        assert!(to >= from + (16 << 20), "the front did not move past the pages ahead");
        assert_eq!(ahead(), 0);
        assert_eq!(resident(base + from, to - from), 0, "pages faulted in ahead stayed resident");
    }

    /// A helper that unwinds takes itself off the count, and a wait for helpers that never return gives up.
    #[test]
    fn helpers_leave_on_unwind_and_a_wait_for_them_is_bounded() {
        let _one = exclusive();
        // Owned, as every wait for the helpers is: no arm adds helpers meanwhile.
        let start = now_ns();
        while OWNED.compare_exchange(false, true, Acquire, Relaxed).is_err() {
            assert!(now_ns() - start < 120_000_000_000, "the reserve was not free within two minutes");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(halt(HALT_NS), "the helpers of the last arm did not stop");
        CONTROL.helpers.fetch_add(1, AcqRel);
        let unwound = std::thread::spawn(|| {
            let _leave = Leave(false);
            panic!("a helper unwinds");
        })
        .join();
        assert!(unwound.is_err());
        assert_eq!(CONTROL.helpers.load(Acquire), 0);
        // One that never returns: the wait gives up after its bound.
        CONTROL.helpers.fetch_add(1, AcqRel);
        let start = now_ns();
        assert!(!halt(50_000_000));
        assert!((50_000_000..5_000_000_000).contains(&(now_ns() - start)));
        CONTROL.helpers.fetch_sub(1, AcqRel);
        assert!(halt(HALT_NS));
        OWNED.store(false, Release);
    }

    #[test]
    fn the_reserve_turns_off_on_0_or_off_only() {
        assert!(switched_on(None));
        assert!(switched_on(Some("1")));
        assert!(switched_on(Some("")));
        assert!(!switched_on(Some("0")));
        assert!(!switched_on(Some(" off ")));
        assert!(!switched_on(Some("OFF")));
    }

    /// A [`Written`] share keeps whole slices from the block's start, rounded up, never past the block; scopes nest, come
    /// back on drop and are their own thread's.
    #[test]
    fn a_written_share_keeps_whole_slices_from_the_start_within_the_block() {
        let ext = 10 * SLICE;
        assert_eq!(kept(ext, HALF), 5 * SLICE);
        assert_eq!(kept(3 * SLICE, HALF), 2 * SLICE, "half of three slices rounds up to two");
        assert_eq!(kept(ext, (1, 1)), ext);
        assert_eq!(kept(ext, (3, 4)), 8 * SLICE, "7.5 slices round up to 8");
        assert_eq!(kept(ext, (1, 3)), 4 * SLICE);
        assert_eq!(kept(ext, (0, 1)), 0);
        assert_eq!(kept(0, (1, 1)), 0);
        let share = || WRITTEN.with(std::cell::Cell::get);
        assert_eq!(share(), HALF);
        {
            let _full = written_in_full();
            assert_eq!(share(), (1, 1));
            {
                let _part = written(3, 4);
                assert_eq!(share(), (3, 4));
                let elsewhere = std::thread::spawn(move || WRITTEN.with(std::cell::Cell::get)).join().unwrap();
                assert_eq!(elsewhere, HALF, "a scope reached another thread");
            }
            assert_eq!(share(), (1, 1), "the share before did not come back");
            {
                let _over = written(5, 4);
                assert_eq!(share(), (4, 4));
            }
            if !cfg!(debug_assertions) {
                // A zero denominator is a caller's bug (debug builds stop on it); a release build keeps the whole block.
                let _no_den = written(1, 0);
                assert_eq!(share(), (1, 1));
            }
        }
        assert_eq!(share(), HALF);
    }

    /// A scope dropped by an unwind restores the share before it.
    #[test]
    fn a_written_scope_unwound_restores_the_share_before() {
        let share = || WRITTEN.with(std::cell::Cell::get);
        let _outer = written(1, 4);
        let unwound = std::panic::catch_unwind(|| {
            let _full = written_in_full();
            assert_eq!(share(), (1, 1));
            panic!("unwinds through the scope");
        });
        assert!(unwound.is_err());
        assert_eq!(share(), (1, 4), "the unwound scope left its share in force");
    }

    /// Debug builds stop on scopes dropped out of order (which would leave a share in force for the thread's life).
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "Written scopes dropped out of order")]
    fn written_scopes_dropped_out_of_order_stop_a_debug_build() {
        let first = written_in_full();
        let _second = written(3, 4);
        drop(first);
    }

    /// Zeroed blocks taken over pages faulted in ahead: without a scope the first half stays resident, under
    /// [`written_in_full`] all of it, under `written(3, 4)` three quarters; the rest is given back, and every byte reads
    /// zero, the given-back ones too.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_written_scope_keeps_the_pages_ahead_over_its_share_and_gives_back_the_rest() {
        let _one = exclusive();
        if let Some(why) = unavailable()
            .or_else(nothing_ahead)
            .or_else(|| short_of_memory(4))
        {
            return skipped(why);
        }
        let armed = arm_retried();
        let r = &REGION[armed.0];
        // The trace's large bytes: the helpers may fault in up to the multiple of them past the front.
        traced(128 << 20, 0);
        let size = 16 << 20;
        let ahead = || r.populated.load(Acquire).min(r.len.load(Relaxed)).saturating_sub(r.bump.load(Acquire));
        let start = now_ns();
        // `populated` runs up to one slice per helper ahead of the slices faulted in (each claims its slice first, and
        // skips it if the front passed it meanwhile): wait for those too, so that every block lies in pages faulted in.
        while ahead() < 3 * size + config().threads * SLICE {
            if now_ns() - start > 10_000_000_000 {
                // A kernel without MADV_POPULATE_WRITE faults nothing in ahead.
                trace_done(armed);
                return skipped(
                    "no page faulted in ahead within 10 s (a kernel without MADV_POPULATE_WRITE)",
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let layout = Layout::from_size_align(size, 64).unwrap();
        let half = take(layout, true).expect("the owner's region serves");
        let full = {
            let _full = written_in_full();
            take(layout, true).expect("the owner's region serves")
        };
        let part = {
            let _part = written(3, 4);
            take(layout, true).expect("the owner's region serves")
        };
        // The slices in flight when the blocks were taken land before the helpers return (or before another test's
        // trace takes the reserve over).
        let arms = ARMS.load(Relaxed);
        trace_done(armed);
        let start = now_ns();
        while CONTROL.helpers.load(Acquire) != 0 && ARMS.load(Relaxed) == arms {
            assert!(now_ns() - start < 10_000_000_000, "the helpers did not stop");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        for (p, kept, what) in [(half, size / 2, "no scope"), (full, size, "written in full"), (part, 12 << 20, "written(3, 4)")] {
            assert_eq!(resident(p as usize, kept), kept, "{what}: a page of the share was given back");
            assert_eq!(resident(p as usize + kept, size - kept), 0, "{what}: a page past the share stayed resident");
        }
        for p in [half, full, part] {
            // SAFETY: a block of `size` bytes served above, aligned for u64, not freed yet.
            let words = unsafe { std::slice::from_raw_parts(p.cast::<u64>(), size / 8) };
            assert!(words.iter().all(|&w| w == 0), "a byte of a zeroed block reads nonzero");
            assert!(give_back(p, size));
        }
    }

    /// A [`Written`] scope over a block below the reserve's minimum changes nothing: the reserve does not serve it and
    /// its front stays. (It pins the order in `take`: the size check comes before the share is read, so this passes
    /// without scopes too.)
    #[cfg(target_os = "linux")]
    #[test]
    fn a_written_scope_on_a_block_below_the_minimum_is_a_no_op() {
        let _one = exclusive();
        if let Some(why) = unavailable() {
            return skipped(why);
        }
        let armed = arm_retried();
        let r = &REGION[armed.0];
        let front = r.bump.load(SeqCst);
        let small = MIN.load(Acquire) - 1;
        {
            let _full = written_in_full();
            assert!(take(Layout::from_size_align(small, 64).unwrap(), true).is_none(), "a block below the minimum was served");
        }
        assert_eq!(r.bump.load(SeqCst), front, "the front moved for a block below the minimum");
        trace_done(armed);
    }

    /// A resize keeps the zeroed contract. A block that shrinks stays where it is and its tail goes back to the kernel;
    /// the front does not move back, so no block is served over that tail before the region is reused (the zeroed block
    /// taken next lies past the old extent, and reads zero). The block at the front grows in place and keeps its bytes;
    /// one behind the front moves to the front, copied, and its old range goes back; one resized below the smallest block
    /// the reserve serves moves to the system allocator, copied, and its range goes back. Once every block is freed, the
    /// next arm reuses the region from its start, and a zeroed block over every range written above reads zero.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_resize_keeps_the_zeroed_contract() {
        let _one = exclusive();
        if let Some(why) = unavailable() {
            return skipped(why);
        }
        let mib = |m: usize| m << 20;
        let layout = |size: usize| Layout::from_size_align(size, 64).unwrap();
        // SAFETY (both): `p` is a block of at least `size` bytes this test holds.
        let fill =
            |p: *mut u8, size: usize, byte: u8| unsafe { std::ptr::write_bytes(p, byte, size) };
        let reads = |p: *mut u8, size: usize, byte: u8| {
            unsafe { std::slice::from_raw_parts(p, size) }
                .iter()
                .all(|&b| b == byte)
        };
        let armed = arm_retried();
        let slot = armed.0;
        let r = &REGION[slot];
        let (base, len) = (r.base.load(Relaxed), r.len.load(Relaxed));
        let inside = |p: *mut u8| (base..base + len).contains(&(p as usize));
        let live = || r.live.load(Acquire);

        // Shrink in place: 9 MiB (an extent of 10) to 3 MiB (4): the tail's 6 MiB go back.
        let a = take(layout(mib(9)), false).expect("the owner's region serves");
        fill(a, mib(9), 0xa1);
        let before = live();
        // SAFETY: a block of 9 MiB the reserve served, resized as by `realloc`.
        let shrunk = unsafe { resize(a, layout(mib(9)), mib(3)) }.expect("the reserve's own block");
        assert_eq!(shrunk, a, "a block that shrinks moved");
        assert!(reads(a, mib(3), 0xa1), "a block that shrinks lost bytes");
        assert_eq!(
            live(),
            before - mib(6),
            "the shrunk tail still counts as live"
        );
        assert_eq!(
            resident(a as usize + mib(4), mib(6)),
            0,
            "pages of the shrunk tail stayed resident"
        );
        let z = take(layout(mib(6)), true).expect("the owner's region serves");
        assert!(
            z as usize >= a as usize + mib(10),
            "a zeroed block was served over the shrunk tail"
        );
        assert!(reads(z, mib(6), 0), "a zeroed block reads nonzero");

        // Grow at the front: z is the last block served, so it grows in place and keeps its bytes.
        fill(z, mib(6), 0xb2);
        let before = live();
        // SAFETY: as above, for the 6 MiB block z.
        let grown = unsafe { resize(z, layout(mib(6)), mib(13)) }.expect("the reserve's own block");
        assert_eq!(grown, z, "the block at the front moved to grow");
        assert!(reads(z, mib(6), 0xb2), "a block grown in place lost bytes");
        assert_eq!(
            r.bump.load(SeqCst),
            z as usize - base + mib(14),
            "the front is not at the grown block's end"
        );
        assert_eq!(live(), before + mib(8));

        // Grow behind the front: `a` moves to the front, copied, and its old range goes back.
        let before = live();
        // SAFETY: as above, for the 3 MiB block `a`.
        let moved = unsafe { resize(a, layout(mib(3)), mib(5)) }.expect("the reserve's own block");
        assert!(
            moved != a && inside(moved),
            "a block behind the front grew in place, or left the region"
        );
        assert_eq!(
            moved as usize,
            z as usize + mib(14),
            "the moved block is not at the front"
        );
        assert!(reads(moved, mib(3), 0xa1), "a moved block lost bytes");
        assert_eq!(
            resident(a as usize, mib(4)),
            0,
            "pages of a moved block's old range stayed resident"
        );
        assert_eq!(live(), before + mib(6) - mib(4));

        // Below the smallest block the reserve serves: z moves to the system allocator.
        let small = MIN.load(Acquire) - 1;
        let before = live();
        // SAFETY: as above, for the 13 MiB block z.
        let out = unsafe { resize(z, layout(mib(13)), small) }.expect("the reserve's own block");
        assert!(
            !out.is_null() && !inside(out),
            "a block resized below the minimum stayed in the region"
        );
        assert!(
            reads(out, small, 0xb2),
            "a block moved to the system allocator lost bytes"
        );
        assert_eq!(
            resident(z as usize, mib(14)),
            0,
            "pages of a block moved out stayed resident"
        );
        assert_eq!(live(), before - mib(14));
        // SAFETY: the system allocator's block of `small` bytes, freed once.
        unsafe { System.dealloc(out, layout(small)) };

        // Every block freed: the next arm reuses the region from its start, and its zeroed blocks read zero over every
        // range written above.
        assert!(give_back(moved, mib(5)));
        let written = (a as usize - base)..r.bump.load(SeqCst);
        trace_done(armed);
        let again = arm_retried();
        assert_eq!(
            again.0, slot,
            "the next arm did not reuse the region whose blocks are all freed"
        );
        let all = take(layout(written.end), true).expect("the reused region serves");
        assert_eq!(
            all as usize, base,
            "the reused region's front did not restart at its start"
        );
        // SAFETY: inside the block of `written.end` bytes just taken.
        assert!(
            reads(unsafe { all.add(written.start) }, written.len(), 0),
            "a zeroed block of the reused region reads bytes written before"
        );
        assert!(give_back(all, written.end));
        trace_done(again);
    }

    /// The count a take or a growth adds to a region's live bytes ([`count_in`]): an extent past the region is refused
    /// before it is counted, and so is one the count cannot hold (two of the largest extent, 2^63 bytes on a 64-bit
    /// target, would make it 0 again); a refusal leaves the count as it was, also while it runs.
    #[test]
    fn the_live_count_refuses_an_extent_past_the_region_and_never_wraps() {
        let len = 64 * SLICE;
        let live = AtomicUsize::new(3 * SLICE);
        assert!(count_in(&live, 4 * SLICE, len));
        assert_eq!(live.load(Relaxed), 7 * SLICE);
        assert!(
            count_in(&live, len, len),
            "an extent of the whole region was refused"
        );
        assert_eq!(live.load(Relaxed), 7 * SLICE + len);

        live.store(3 * SLICE, Relaxed);
        let largest = extent(isize::MAX as usize);
        assert_eq!(largest, 1 << (usize::BITS - 1));
        for ext in [len + SLICE, largest] {
            assert!(
                !count_in(&live, ext, len),
                "an extent of {ext} bytes past the region was counted"
            );
            assert_eq!(
                live.load(Relaxed),
                3 * SLICE,
                "a refused extent changed the count"
            );
        }

        // Near the top, whatever the region's length: refused instead of wrapped.
        for (at, ext) in [(usize::MAX - (SLICE - 1), SLICE), (largest, largest)] {
            live.store(at, Relaxed);
            assert!(
                !count_in(&live, ext, usize::MAX),
                "a count of {at} took {ext} more bytes"
            );
            assert_eq!(live.load(Relaxed), at, "a refused extent changed the count");
        }

        // A refusal does not touch the count, not even for a moment: a thread that reads it meanwhile sees it unchanged
        // (an extent counted first and taken off again after a check would show it at 0 here).
        live.store(largest, Relaxed);
        let done = AtomicBool::new(false);
        let (refused, seen) = std::thread::scope(|s| {
            let reader = s.spawn(|| {
                while !done.load(Acquire) {
                    let v = live.load(Acquire);
                    if v != largest {
                        return Some(v);
                    }
                }
                None
            });
            let refused = (0..1 << 20).all(|_| {
                !count_in(&live, largest, usize::MAX) && !count_in(&live, 2 * SLICE, SLICE)
            });
            done.store(true, Release);
            (refused, reader.join().unwrap())
        });
        assert!(refused, "an extent was counted");
        assert_eq!(
            seen, None,
            "a refused extent changed the count for a moment"
        );
    }

    /// The take and the growth in place count before they act: with the region's count a slice below the top, a take
    /// that fits the region is refused, and the block at the front does not grow in place but moves to the system
    /// allocator, copied (a count added first and checked after would wrap, and serve both). The count is put back
    /// before the checks.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_count_near_the_top_refuses_a_take_and_a_growth_in_place() {
        let _one = exclusive();
        if let Some(why) = unavailable() {
            return skipped(why);
        }
        let mib = |m: usize| m << 20;
        let layout = |size: usize| Layout::from_size_align(size, 64).unwrap();
        let armed = arm_retried();
        let r = &REGION[armed.0];
        let (base, len) = (r.base.load(Relaxed), r.len.load(Relaxed));
        let b = take(layout(mib(3)), false).expect("the owner's region serves");
        // SAFETY: a block of 3 MiB the reserve served to this test.
        unsafe { std::ptr::write_bytes(b, 0xc3, mib(3)) };
        let (live, front) = (r.live.load(Acquire), r.bump.load(SeqCst));
        let top = usize::MAX - (SLICE - 1);
        r.live.fetch_add(top - live, AcqRel);
        let taken = take(layout(mib(3)), true);
        let after_take = (r.live.load(Acquire), r.bump.load(SeqCst));
        // SAFETY: the 3 MiB block b, resized as by `realloc`.
        let grown = unsafe { resize(b, layout(mib(3)), mib(5)) }.expect("the reserve's own block");
        let after_grow = (r.live.load(Acquire), r.bump.load(SeqCst));
        r.live.fetch_sub(top - live, AcqRel);

        assert!(
            taken.is_none(),
            "a take was served with the count a slice below the top"
        );
        assert_eq!(
            after_take,
            (top, front),
            "a refused take changed the count or the front"
        );
        assert!(
            grown != b && !(base..base + len).contains(&(grown as usize)),
            "the block at the front grew in place with the count a slice below the top"
        );
        // SAFETY: 3 MiB of the 5 MiB block the resize returned.
        let copied = unsafe { std::slice::from_raw_parts(grown, mib(3)) };
        assert!(
            copied.iter().all(|&x| x == 0xc3),
            "a block moved out lost bytes"
        );
        assert_eq!(
            after_grow,
            (top - mib(4), front),
            "the block moved out still counts, or the front moved"
        );
        assert_eq!(r.live.load(Acquire), live - mib(4));
        // SAFETY: the system allocator's block of 5 MiB, freed once.
        unsafe { System.dealloc(grown, layout(mib(5))) };
        trace_done(armed);
    }

    /// Takes of the largest layouts the reserve's alignments allow (an extent of 2^63 bytes on a 64-bit target) are
    /// refused on the armed region, with its count and front unchanged; the region keeps serving.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_take_of_the_largest_layout_is_refused_and_the_region_keeps_serving() {
        let _one = exclusive();
        if let Some(why) = unavailable() {
            return skipped(why);
        }
        let armed = arm_retried();
        let r = &REGION[armed.0];
        let (live, front) = (r.live.load(Acquire), r.bump.load(SeqCst));
        for align in [1, 64, SLICE] {
            let layout = Layout::from_size_align(isize::MAX as usize - (align - 1), align).unwrap();
            for zeroed in [false, true] {
                assert!(
                    take(layout, zeroed).is_none(),
                    "a block of {} bytes was served",
                    layout.size()
                );
                assert_eq!(
                    r.live.load(Acquire),
                    live,
                    "a refused take changed the region's count"
                );
                assert_eq!(r.bump.load(SeqCst), front, "a refused take moved the front");
            }
        }
        let size = 3 << 20;
        let p = take(Layout::from_size_align(size, 64).unwrap(), true)
            .expect("the region stopped serving");
        assert_eq!(
            p as usize,
            r.base.load(Relaxed) + front,
            "the block after the refusals is not at the front"
        );
        assert!(give_back(p, size));
        assert_eq!(r.live.load(Acquire), live);
        trace_done(armed);
    }
}
