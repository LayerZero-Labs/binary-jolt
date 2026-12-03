//! A reserve of pages faulted in, while the trace leaves the CPUs idle, for the large blocks the proof allocates after.
//!
//! The tracer and the first pass run as a two-thread pipeline: on a large guest most CPUs are idle for the whole trace.
//! The stages after it first-touch tens of GiB of fresh large blocks (the witness items, the commitment's words and
//! codeword, the opening's codewords), and the kernel's clearing of those pages is a large share of those stages. The
//! trace's start ([`arm`], from [`super::prefault::Prefault::new`], when the trace starts its own page helpers) maps a
//! reserve, address space only, and starts helpers that fault in its pages front to back with `MADV_POPULATE_WRITE`
//! (which writes no byte) until the trace ends ([`trace_done`]). [`super::pool::RoomAllocator`] serves every fresh block
//! of at least the pool's large size from the reserve's front ([`take`]: 2 MiB aligned, never reused), so a block's
//! first touch finds resident zero pages. A freed block's pages go back to the kernel ([`give_back`], `MADV_DONTNEED`).
//!
//! Sized from the allocator's own view: the helpers stay at most [`AHEAD`] times the bytes of the blocks of 2 MiB and
//! more allocated since the trace started ahead of the reserve's front (the bytes it handed out). The trace's own
//! blocks predict the proof's later demand: on the reference guests whose traces allocate such blocks, the blocks served
//! after the trace are 7.7 to 20 times those allocated during it. Pages faulted in and still not handed out when the
//! pool is cleared (Mosaic's start: the frontend's end) go back to the kernel ([`release_ahead`]). Beyond its blocks
//! the reserve thus holds at most that many bytes, and only until the frontend ends.
//!
//! A zeroed block may stay partly untouched: a table padded to a power of two is written in its rows only, and its
//! zero tail is never faulted in without the reserve. Such a table has more than half its rows written, so a zeroed
//! block keeps the pages faulted in ahead in its first half only; the rest go back to the kernel before it is handed out
//! ([`take`]), and read zero again.
//!
//! Bounded by the memory left: the helpers also keep the bytes they hold ahead below half of the memory still
//! available ([`headroom`]: `MemAvailable`, and under a cgroup v2 memory limit, of the process's group or an ancestor,
//! what is left below the tightest one), checked as they go. Where that is unknown they fault in nothing. Faulted-in
//! pages are real memory: the kernel provides them as it would for the writes that follow, by reclaim if it must.
//!
//! One trace at a time: a process may prove several programs at once (a server, the test harness). The first trace to
//! start owns the reserve until it ends ([`arm`] returns its [`Armed`] region, which [`trace_done`] takes back); a
//! trace that starts meanwhile runs without one. Only the owner maps a region, writes its fields and stops its helpers.
//! A region's range never changes once published and stays mapped for the process's life, so a block it served is
//! recognised as its own whichever proof frees it. Every large block of the process comes from the current region,
//! whichever proof asks. Only processes whose global allocator is the pool's [`super::pool::RoomAllocator`] arm it.
//!
//! Knobs, read once: `MAGNETAR_PREFAULT_RESERVE=0` (or `off`) turns the reserve off, and so does `MAGNETAR_PREFAULT=0`,
//! which turns off the trace's page helpers ([`super::prefault::enabled`]); `MAGNETAR_PREFAULT_RESERVE_AHEAD` (the
//! multiple, default [`AHEAD`]; 0 serves the blocks but faults in none), `MAGNETAR_PREFAULT_RESERVE_THREADS` (helpers,
//! default [`THREADS`]), `MAGNETAR_PREFAULT_RESERVE_RATE` (bytes per second over all helpers, `k`/`m`/`g` suffixes;
//! default unpaced: pacing leaves the tracer more of the memory bandwidth), and `MAGNETAR_ALLOC_CENSUS=<path>`
//! (measurement: the large allocations after the arm, written to the path at exit).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::OnceLock;

/// Blocks start on, and the helpers fault in, transparent huge pages: 2 MiB.
const SLICE: usize = 2 << 20;

/// Reserves one process may map (one per traced run); later runs get none.
const REGIONS: usize = 32;

/// The default multiple of the trace's large bytes that the helpers fault in ahead of the reserve's front: about the
/// smallest ratio of later demand to them measured on the reference guests (7.7). On those guests every page faulted
/// in ahead was handed out before the pool's clear.
const AHEAD: usize = 8;

/// The default number of helpers: clearing pages is bound by memory bandwidth, which two threads fill on a desktop.
const THREADS: usize = 2;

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
            threads: var("MAGNETAR_PREFAULT_RESERVE_THREADS").and_then(|v| v.trim().parse().ok()).unwrap_or(THREADS),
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

/// The memory this process may still take: `MemAvailable`, and under cgroup v2 memory limits what is left below the
/// tightest one of the process's group and its ancestors. None where unknown.
fn headroom() -> Option<usize> {
    let read = |path: &str| std::fs::read_to_string(path).ok();
    let mut room = mem_available(&read("/proc/meminfo")?)?;
    if let Some(group) = read("/proc/self/cgroup").as_deref().and_then(cgroup_path) {
        let mut dir = format!("/sys/fs/cgroup{}", group.trim_end_matches('/'));
        loop {
            if let (Some(max), Some(current)) = (read(&format!("{dir}/memory.max")), read(&format!("{dir}/memory.current"))) {
                if let Some(left) = cgroup_room(&max, &current) {
                    room = room.min(left);
                }
            }
            match dir.rfind('/') {
                Some(cut) if cut > "/sys/fs/cgroup".len() => dir.truncate(cut),
                _ => break,
            }
        }
    }
    Some(room)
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

/// What is left below a cgroup's `memory.max` (None when it has no limit: `max`).
fn cgroup_room(max: &str, current: &str) -> Option<usize> {
    let max: usize = max.trim().parse().ok()?;
    Some(max.saturating_sub(current.trim().parse().ok()?))
}

/// How far past the front the helpers may fault in: `ahead` times the trace's large bytes, and below half of the
/// memory still available (nothing where that is unknown).
fn ahead_limit(ahead: usize, traced: usize, headroom: Option<usize>) -> usize {
    headroom.map_or(0, |room| ahead.saturating_mul(traced).min(room / 2))
}

/// The reserve's address space: twice the machine's physical memory (0 where unknown: no reserve). Only the pages
/// faulted in or written take memory; blocks are never reused, so the span bounds the bytes it serves per run.
fn span() -> usize {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sysconf has no preconditions.
        let (pages, page) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
        usize::try_from(pages).unwrap_or(0).saturating_mul(usize::try_from(page).unwrap_or(0)).saturating_mul(2)
    }
    #[cfg(not(target_os = "linux"))]
    0
}

/// Whether the owner's trace runs (from [`arm`] to [`trace_done`]), and the bytes of the blocks of at least 2 MiB
/// allocated meanwhile (fresh blocks and growth): the reserve's measure of the proof.
static TRACING: AtomicBool = AtomicBool::new(false);
static TRACE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Whether the pool's `RoomAllocator`, the only caller of [`take`], serves this process: it has allocated a block of
/// 2 MiB or more ([`traced`]; the trace's chunk that starts the page helpers is one).
static ROOM_ALLOCATOR: AtomicBool = AtomicBool::new(false);

/// Whether a trace owns the reserve (from its [`arm`] to its [`trace_done`]).
static OWNED: AtomicBool = AtomicBool::new(false);

/// Bytes the reserve has handed out in this process (2 MiB extents).
static SERVED: AtomicUsize = AtomicUsize::new(0);

/// One reserve mapping: `[base, base + len)`, handed out below `bump`, faulted in below `populated` (roughly). Its
/// owner writes `base` and `len` once, before it publishes the region.
struct Region {
    base: AtomicUsize,
    len: AtomicUsize,
    bump: AtomicUsize,
    populated: AtomicUsize,
    stop: AtomicBool,
    /// The trace that armed it has ended ([`trace_done`]).
    ended: AtomicBool,
    helpers: AtomicUsize,
    armed_ns: AtomicU64,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Region = Region {
    base: AtomicUsize::new(0),
    len: AtomicUsize::new(0),
    bump: AtomicUsize::new(0),
    populated: AtomicUsize::new(0),
    stop: AtomicBool::new(false),
    ended: AtomicBool::new(false),
    helpers: AtomicUsize::new(0),
    armed_ns: AtomicU64::new(0),
};
static REGION: [Region; REGIONS] = [EMPTY; REGIONS];
/// Regions mapped so far (their ranges stay reserved for the process's life; ownership checks scan them). Only the
/// owner raises it, after it has written the new region's range.
static MAPPED: AtomicUsize = AtomicUsize::new(0);
/// The region that serves new blocks, plus one (0: none). Only the owner sets it.
static CURRENT: AtomicUsize = AtomicUsize::new(0);
/// The smallest block the reserve serves; `usize::MAX` until the first region is mapped, so that the allocator's
/// checks fail at one load.
static MIN: AtomicUsize = AtomicUsize::new(usize::MAX);

fn extent(size: usize) -> usize {
    size.next_multiple_of(SLICE)
}

/// The region a trace armed, which it hands back at its end ([`trace_done`]).
#[must_use]
pub(crate) struct Armed(usize);

/// The trace started: unless switched off, or another trace owns the reserve (this one then runs without it), map a
/// reserve and start its helpers. The reserve mapped before (by a trace that has ended) stops serving and gives back
/// its pages not handed out.
pub(crate) fn arm() -> Option<Armed> {
    let c = config();
    if !c.on || !cfg!(target_os = "linux") || !ROOM_ALLOCATOR.load(Relaxed) {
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

/// [`arm`] for the owner: no other thread maps a region, writes one or moves [`CURRENT`] meanwhile.
fn arm_owned(c: &Config) -> Option<Armed> {
    if let Some(prev) = CURRENT.swap(0, AcqRel).checked_sub(1) {
        // Its trace has ended: the owner before handed it back.
        retire(prev);
    }
    let slot = MAPPED.load(Acquire);
    if slot == REGIONS {
        return None;
    }
    let len = span() / SLICE * SLICE;
    if len == 0 {
        return None;
    }
    let base = map(len)?;
    let r = &REGION[slot];
    r.base.store(base, Relaxed);
    r.len.store(len, Relaxed);
    r.armed_ns.store(now_ns(), Relaxed);
    TRACE_BYTES.store(0, Relaxed);
    TRACING.store(true, Release);
    // Published: its range is readable by every thread that sees the new count.
    MAPPED.store(slot + 1, Release);
    MIN.store(super::pool::MIN_BYTES.max(SLICE), Release);
    CURRENT.store(slot + 1, Release);
    census_start(c);
    note(Kind::Arm, len, 0, 0);
    if c.ahead == 0 {
        return Some(Armed(slot));
    }
    // Counted before they start; each one that fails to start is taken off again, each one that returns takes itself off.
    r.helpers.fetch_add(c.threads, AcqRel);
    // Each helper's time per slice at the paced rate (0: unpaced).
    let pace_ns = if c.rate == 0 { 0 } else { (SLICE as u128 * 1_000_000_000 * c.threads as u128 / c.rate as u128) as u64 };
    for _ in 0..c.threads {
        let ahead = c.ahead;
        let spawned = std::thread::Builder::new()
            .name("magnetar-reserve".into())
            .stack_size(256 << 10)
            .spawn(move || help(slot, ahead, pace_ns));
        if spawned.is_err() {
            r.helpers.fetch_sub(1, AcqRel);
        }
    }
    Some(Armed(slot))
}

/// The owner's trace ended (its page helpers stop): its region's helpers stop after their current slice, and the next
/// trace may own the reserve. The region keeps serving, its front faulted in, the rest as fresh pages.
pub(crate) fn trace_done(armed: Armed) {
    let r = &REGION[armed.0];
    TRACING.store(false, Relaxed);
    r.stop.store(true, Relaxed);
    note(Kind::TraceDone, r.populated.load(Relaxed).min(r.len.load(Relaxed)), r.bump.load(Relaxed), 0);
    r.ended.store(true, Release);
    OWNED.store(false, Release);
}

/// The pool was cleared (a frontend's end): the pages faulted in and not handed out go back to the kernel, unless the
/// trace that armed the current region still runs (the region is left to it). The front moves past them first, so no
/// block is handed out of the range given back; the reserve keeps serving after it.
pub(crate) fn release_ahead() {
    let Some(i) = CURRENT.load(Acquire).checked_sub(1) else { return };
    let r = &REGION[i];
    if !r.ended.load(Acquire) {
        return;
    }
    halt(r);
    let ahead = r.populated.load(Relaxed).min(r.len.load(Relaxed));
    let mut at = r.bump.load(Relaxed);
    while at < ahead {
        match r.bump.compare_exchange_weak(at, ahead, AcqRel, Relaxed) {
            Ok(_) => {
                note(Kind::Released, ahead - at, at, 0);
                discard(r.base.load(Relaxed) + at, ahead - at);
                return;
            }
            Err(now) => at = now,
        }
    }
}

/// Stop serving from region `i` and give back its pages not handed out.
fn retire(i: usize) {
    let r = &REGION[i];
    halt(r);
    let len = r.len.load(Relaxed);
    let used = r.bump.swap(len, AcqRel).min(len);
    discard(r.base.load(Relaxed) + used, len - used);
}

/// Stop the helpers of `r` and wait until they return, so that no page is faulted in after its range is given back.
/// Each sees the stop within one slice faulted in or one sleep of at most a millisecond.
fn halt(r: &Region) {
    r.stop.store(true, Relaxed);
    let start = now_ns();
    while r.helpers.load(Acquire) != 0 {
        std::thread::sleep(std::time::Duration::from_micros(50));
        debug_assert!(now_ns() - start < 60_000_000_000, "the reserve's helpers did not stop within a minute");
    }
}

/// A helper of region `i`: faults in the next slice not handed out yet, front to back, as far past the front as
/// [`ahead_limit`] allows (waiting while it is that far ahead), one slice per `pace_ns` at most, until it is stopped.
fn help(i: usize, ahead: usize, pace_ns: u64) {
    let r = &REGION[i];
    let (base, len) = (r.base.load(Relaxed), r.len.load(Relaxed));
    // The memory left, read again after every CHECK slices this helper faults in or waits for.
    const CHECK: usize = 16;
    let (mut room, mut since_check, mut due) = (headroom(), 0, now_ns());
    while !r.stop.load(Relaxed) {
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
        }
        if off + SLICE > bump.saturating_add(ahead_limit(ahead, TRACE_BYTES.load(Relaxed), room)) {
            std::thread::sleep(std::time::Duration::from_micros(200));
            since_check += 1;
            continue;
        }
        if r.populated.compare_exchange(off, off + SLICE, AcqRel, Relaxed).is_err() {
            continue;
        }
        if !super::prefault::populate_write(base + off, base + off + SLICE) {
            r.stop.store(true, Relaxed);
            break;
        }
        since_check += 1;
        if pace_ns != 0 {
            due = due.max(now_ns().saturating_sub(pace_ns)) + pace_ns;
        }
    }
    if r.helpers.fetch_sub(1, AcqRel) == 1 {
        let ns = now_ns().saturating_sub(r.armed_ns.load(Relaxed));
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

/// The regions mapped and the bytes handed out so far in this process.
pub(crate) fn served() -> (usize, usize) {
    (MAPPED.load(Acquire), SERVED.load(Relaxed))
}

/// A block of `layout` from the current reserve's front, if it serves this size and has room. A `zeroed` block keeps
/// the pages faulted in ahead in its first half only: the rest go back to the kernel before it is handed out (they read
/// zero again), so that a table padded to a power of two, which its owner writes in its rows only, keeps no faulted-in
/// zero tail.
pub(crate) fn take(layout: Layout, zeroed: bool) -> Option<*mut u8> {
    let size = layout.size();
    if size < MIN.load(Relaxed) || layout.align() > SLICE {
        return None;
    }
    let i = CURRENT.load(Acquire).checked_sub(1)?;
    let r = &REGION[i];
    let (ext, len) = (extent(size), r.len.load(Relaxed));
    let mut at = r.bump.load(Relaxed);
    loop {
        if at.checked_add(ext)? > len {
            return None;
        }
        match r.bump.compare_exchange_weak(at, at + ext, AcqRel, Relaxed) {
            Ok(_) => break,
            Err(now) => at = now,
        }
    }
    SERVED.fetch_add(ext, Relaxed);
    let base = r.base.load(Relaxed);
    let mut ahead = r.populated.load(Relaxed).saturating_sub(at).min(ext);
    let keep = (ext / 2).next_multiple_of(SLICE);
    if zeroed && ahead > keep {
        // Not handed out yet: no one reads or writes these pages.
        discard(base + at + keep, ahead - keep);
        note(Kind::Released, ahead - keep, at + keep, 1);
        ahead = keep;
    }
    note(Kind::Reserve, size, ahead, 1);
    Some((base + at) as *mut u8)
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
    if owner(p, size).is_none() {
        return false;
    }
    discard(p as usize, extent(size));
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
            discard(p as usize + new_ext, old_ext - new_ext);
            return Some(p);
        }
        let at = p as usize - r.base.load(Relaxed);
        if at + new_ext <= r.len.load(Relaxed) && r.bump.compare_exchange(at + old_ext, at + new_ext, AcqRel, Relaxed).is_ok() {
            return Some(p);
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
    discard(p as usize, old_ext);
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

/// Give the pages of `[start, start + len)` back to the kernel (the range stays mapped and reads zero after).
fn discard(start: usize, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "linux")]
    // SAFETY: the range lies in a reserve mapping and holds no live block (freed, or never handed out).
    unsafe {
        libc::madvise(start as *mut libc::c_void, len, libc::MADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = start;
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
    /// A reserve mapped (its length).
    Arm = 4,
    /// The helpers returned (bytes faulted in, nanoseconds after the arm).
    Populated = 5,
    /// A block served from the reserve (size, bytes faulted in ahead at that moment).
    Reserve = 6,
    /// A reserve block moved by a resize (new size, old size).
    Moved = 7,
    /// The trace ended, the helpers stopping (faulted-in cursor, handed-out bytes).
    TraceDone = 8,
    /// Pages faulted in and given back unused (bytes, offset): at the pool's clear (flags 0), or past the first half of
    /// a zeroed block taken (flags 1).
    Released = 9,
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
    if size < SLICE && old < SLICE && !matches!(kind, Kind::Arm | Kind::Populated | Kind::TraceDone) {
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
        out.push_str(&format!("# region {i} len {} bump {} populated {}\n", r.len.load(Relaxed), r.bump.load(Relaxed), r.populated.load(Relaxed)));
    }
    if NEXT.load(Relaxed) > CENSUS_CAP {
        out.push_str(&format!("# dropped {}\n", NEXT.load(Relaxed) - CENSUS_CAP));
    }
    let _ = std::fs::write(path, out);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // This host's own: MemAvailable is known on Linux, and the memory left never exceeds it.
        #[cfg(target_os = "linux")]
        {
            let room = headroom().expect("MemAvailable on Linux");
            assert!(room <= mem_available(&std::fs::read_to_string("/proc/meminfo").unwrap()).unwrap() + (1 << 30));
        }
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

    #[test]
    fn the_reserve_turns_off_on_0_or_off_only() {
        assert!(switched_on(None));
        assert!(switched_on(Some("1")));
        assert!(switched_on(Some("")));
        assert!(!switched_on(Some("0")));
        assert!(!switched_on(Some(" off ")));
        assert!(!switched_on(Some("OFF")));
    }
}
