//! Measurement: [`span`], a stderr phase timer (`MAGNETAR_TIMING`), and the J8 scopes: where a proof's time, memory and bytes go. A [`Scope`] around a prover phase (a
//! Jolt frontend stage, a slot's commitment or opening) records its wall and CPU seconds, the process's peak
//! resident memory while it was open, and the NARG bytes it wrote; [`take`] hands the records over and [`json`]
//! writes them for the CLI and the corpus driver. Prover-only: nothing here reads or changes a transcript.
//!
//! Off unless enabled ([`set_enabled`], or the environment variable `MAGNETAR_MEASURE`): a disabled scope costs one
//! check. Peak memory is exact on Linux: at every scope boundary the kernel's high-water mark (`VmHWM`) is read, folded
//! into every open scope's peak, and reset (`/proc/self/clear_refs`), so nested scopes each get the peak of their own
//! interval. Elsewhere the peak is the larger resident size at the scope's two ends. Under the pool's
//! `RoomAllocator` (the benchmark binaries and the corpus driver), each scope also records the peak of the live large
//! allocations (`pool::take_live_peak`, folded the same way): the stage's own working set, which the resident size
//! overstates while the pool keeps freed tables in headroom.
//!
//! Bytes are `narg_len` differences taken by the caller (a `None` when the transcript cannot tell, as a test double):
//! a phase's bytes are what it appended to the NARG string.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether scopes record (the environment variable `MAGNETAR_MEASURE`, or [`set_enabled`]).
pub fn enabled() -> bool {
    static ENV: OnceLock<()> = OnceLock::new();
    ENV.get_or_init(|| {
        if std::env::var_os("MAGNETAR_MEASURE").is_some() {
            ENABLED.store(true, Ordering::Relaxed);
        }
    });
    ENABLED.load(Ordering::Relaxed)
}

/// Turns recording on or off for the whole process.
pub fn set_enabled(on: bool) {
    let _ = enabled();
    ENABLED.store(on, Ordering::Relaxed);
}

/// One measured phase.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// `frontend.<stage>`, `slot<id>.commit`, `slot<id>.open`, ...
    pub phase: String,
    /// Order of opening (records come out in order of closing).
    pub seq: usize,
    /// Scopes open around this one when it opened.
    pub depth: usize,
    pub secs: f64,
    pub cpu: f64,
    /// Resident bytes at the scope's start and end, and the peak while it was open.
    pub rss_start: u64,
    pub rss_peak: u64,
    pub rss_end: u64,
    /// Under the pool's `RoomAllocator`: the live large bytes at the start and the end, and their peak.
    pub large: Option<(u64, u64, u64)>,
    /// Bytes the table pool held (freed tables kept for reuse, part of the resident size) at the start and the end.
    pub pool: (u64, u64),
    /// NARG bytes the phase wrote, when the transcript could tell.
    pub bytes: Option<usize>,
}

/// Open scopes' peaks (seq, resident peak, live-large peak), and the finished records.
struct State {
    open: Vec<(usize, u64, u64)>,
    done: Vec<Record>,
}

static STATE: Mutex<State> = Mutex::new(State { open: Vec::new(), done: Vec::new() });

thread_local! {
    /// Scopes open on this thread: a record's depth is its own thread's nesting (scopes on other threads still share
    /// the process-wide peaks, since memory is the process's).
    static DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The process's highest resident bytes seen at any boundary (Linux: the kernel's high-water marks taken there).
static PROCESS_PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The state, also after a panic in another measured thread (a scope dropped while unwinding must not panic again).
fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}
static SEQ: AtomicUsize = AtomicUsize::new(0);

/// Linux: the kernel's peak resident bytes since the last reset, and a reset to the current size. `None` elsewhere
/// (or when /proc is not readable).
fn take_hwm() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb: u64 = s.lines().find(|l| l.starts_with("VmHWM:"))?.split_whitespace().nth(1)?.parse().ok()?;
        // "5" resets the peak resident size to the current one (Linux >= 4.0).
        std::fs::write("/proc/self/clear_refs", "5").ok()?;
        Some(kb * 1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// A boundary: the peaks since the last boundary (or the current sizes) folded into every open scope. Returns the
/// resident bytes and the live large bytes (when the pool's allocator serves the process) now.
fn fold(state: &mut State) -> (u64, Option<u64>) {
    let now = resident_bytes();
    let peak = take_hwm().unwrap_or(now).max(now);
    PROCESS_PEAK.fetch_max(peak, Ordering::Relaxed);
    let large = crate::runtime::pool::take_live_peak().map(|p| p as u64);
    let large_now = crate::runtime::pool::allocator_marks().map(|(live, _)| live as u64);
    for e in state.open.iter_mut() {
        e.1 = e.1.max(peak);
        e.2 = e.2.max(large.unwrap_or(0));
    }
    (now, large_now)
}

/// An open measured phase; [`Scope::end`] records it (dropping it unended records it without bytes).
#[must_use]
pub struct Scope {
    live: Option<Live>,
}

struct Live {
    phase: String,
    seq: usize,
    depth: usize,
    t0: Instant,
    cpu0: f64,
    rss0: u64,
    large0: Option<u64>,
    pool0: u64,
    bytes0: Option<usize>,
}

/// The calling thread's scope depth, for work it hands to another thread ([`with_depth`]).
pub fn depth() -> usize {
    DEPTH.with(|d| d.get())
}

/// Runs `f` with this thread's scope depth set to `depth`, then restores it: the scopes a thread opens for a phase of
/// another thread's run (the M lane beside the frontend's main chain) nest at that run's depth.
pub fn with_depth<R>(depth: usize, f: impl FnOnce() -> R) -> R {
    let saved = DEPTH.with(|d| d.replace(depth));
    let out = f();
    DEPTH.with(|d| d.set(saved));
    out
}

/// Opens a scope named `phase`; `bytes` is the NARG length now (when the transcript can tell).
pub fn scope(phase: impl Into<String>, bytes: Option<usize>) -> Scope {
    if !enabled() {
        return Scope { live: None };
    }
    let mut st = state();
    let (rss0, large0) = fold(&mut st);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let depth = DEPTH.with(|d| d.replace(d.get() + 1));
    st.open.push((seq, rss0, large0.unwrap_or(0)));
    let pool0 = crate::runtime::pool::held_bytes() as u64;
    Scope { live: Some(Live { phase: phase.into(), seq, depth, t0: Instant::now(), cpu0: cpu_secs().0, rss0, large0, pool0, bytes0: bytes }) }
}

impl Scope {
    /// Closes the scope; `bytes` is the NARG length now.
    pub fn end(mut self, bytes: Option<usize>) {
        self.close(bytes);
    }

    fn close(&mut self, bytes: Option<usize>) {
        let Some(l) = self.live.take() else { return };
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        let (secs, cpu) = (l.t0.elapsed().as_secs_f64(), cpu_secs().0 - l.cpu0);
        let mut st = state();
        let (rss_end, large_end) = fold(&mut st);
        let (peak, large_peak) = st.open.iter().position(|e| e.0 == l.seq).map_or((rss_end, 0), |i| {
            let e = st.open.remove(i);
            (e.1, e.2)
        });
        let large = l.large0.zip(large_end).map(|(a, b)| (a, large_peak.max(a).max(b), b));
        let bytes = l.bytes0.zip(bytes).map(|(a, b)| b.saturating_sub(a));
        let pool = (l.pool0, crate::runtime::pool::held_bytes() as u64);
        st.done.push(Record { phase: l.phase, seq: l.seq, depth: l.depth, secs, cpu, rss_start: l.rss0, rss_peak: peak.max(rss_end), rss_end, large, pool, bytes });
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        self.close(None);
    }
}

thread_local! {
    /// The slot opening in progress ([`open_slot`]).
    static OPENING: std::cell::RefCell<Option<Scope>> = const { std::cell::RefCell::new(None) };
}

/// A backend starts the opening of `slot` (one call per slot, in its loop): the previous slot's opening ends here.
/// `bytes` is the NARG length now. The seam ends the last one ([`openings_done`]).
pub fn open_slot(slot: u8, bytes: Option<usize>) {
    open_part(format!("slot{slot}"), bytes);
}

/// As [`open_slot`] for an opening that is not per slot (Akita's grouped opening of every slot at once): its phase is
/// `<label>.open`.
pub fn open_part(label: impl Into<String>, bytes: Option<usize>) {
    if !enabled() {
        return;
    }
    let label = label.into();
    OPENING.with(|o| {
        if let Some(prev) = o.borrow_mut().take() {
            prev.end(bytes);
        }
        *o.borrow_mut() = Some(scope(format!("{label}.open"), bytes));
    });
}

/// The seam after the backend's openings: ends the last slot's opening.
pub fn openings_done(bytes: Option<usize>) {
    if !enabled() {
        return;
    }
    OPENING.with(|o| {
        if let Some(prev) = o.borrow_mut().take() {
            prev.end(bytes);
        }
    });
}

/// The process's peak resident bytes, for the benchmarks' summaries while the hooks are on: the boundaries reset the
/// kernel's high-water mark, which `getrusage`'s `ru_maxrss` and `/usr/bin/time` read, so with the hooks on those
/// understate the peak. The maximum of the peaks folded at the boundaries and the high-water mark since the last one;
/// `fallback` (the caller's `ru_maxrss` in bytes) when the hooks are off or the platform has no `VmHWM`.
pub fn process_peak(fallback: u64) -> u64 {
    if !enabled() {
        return fallback;
    }
    #[cfg(target_os = "linux")]
    let since = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .map_or(0, |kb| kb * 1024);
    #[cfg(not(target_os = "linux"))]
    let since = 0;
    PROCESS_PEAK.load(Ordering::Relaxed).max(since).max(fallback)
}

/// The finished records, in the order the scopes opened; clears them.
pub fn take() -> Vec<Record> {
    let mut v = std::mem::take(&mut state().done);
    v.sort_by_key(|r| r.seq);
    v
}

/// The records as a JSON array of objects (phase, depth, secs, cpu, rss_start/peak/end and large_start/peak/end in
/// bytes, NARG bytes).
pub fn json(records: &[Record]) -> serde_json::Value {
    serde_json::Value::Array(
        records
            .iter()
            .map(|r| {
                serde_json::json!({
                    "phase": r.phase, "depth": r.depth, "secs": r.secs, "cpu": r.cpu,
                    "rss_start": r.rss_start, "rss_peak": r.rss_peak, "rss_end": r.rss_end,
                    "large_start": r.large.map(|l| l.0), "large_peak": r.large.map(|l| l.1), "large_end": r.large.map(|l| l.2),
                    "pool_start": r.pool.0, "pool_end": r.pool.1, "bytes": r.bytes,
                })
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------------------------
// Phase timer, independent of the scopes above: [`span`] prints `phase=<name> secs=<wall> cpu=<process cpu secs>
// busy=<cpu/wall> sys=<process system secs> faults=<minor page faults>` to stderr when MAGNETAR_TIMING is set;
// otherwise free. With MAGNETAR_RSS also set, a
// sampler thread reads the resident set size every millisecond and each span adds
// `rss_start=<GB> rss_max=<GB> rss_end=<GB>` (its high-water mark while open) and its open
// interval `t0=<ms> t1=<ms>`; when MAGNETAR_RSS names a path (anything but `1`), the samples are
// also appended there as `<ms> <rss MB> <footprint MB>` lines after a `# epoch_unix=` header (macOS: the
// footprint also counts pages held compressed or swapped out; span lines add `fp_max`, `fp_end`).
// ---------------------------------------------------------------------------------------------

fn timing_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNETAR_TIMING").is_some())
}

fn cpu_secs() -> (f64, f64, i64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    (tv(ru.ru_utime) + tv(ru.ru_stime), tv(ru.ru_stime), ru.ru_minflt as i64)
}

/// Print `line()` to stderr when MAGNETAR_TIMING is set, next to the phase lines (a fact of the
/// run, such as the padding tail found; free otherwise).
pub fn note(line: impl FnOnce() -> String) {
    if timing_enabled() {
        eprintln!("{}", line());
    }
}

/// The process's resident set size in bytes (0 where unsupported).
pub fn resident_bytes() -> u64 {
    memory_bytes().0
}

/// The process's resident set size and its physical footprint in bytes (macOS: `ri_phys_footprint`, which also
/// counts the process's pages held compressed or swapped out, so footprint − resident is what memory pressure took
/// away; elsewhere the footprint is the resident size). (0, 0) where unsupported.
pub fn memory_bytes() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: RUSAGE_INFO_V2 fills exactly a rusage_info_v2.
        let ok = unsafe {
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut info as *mut _ as *mut libc::rusage_info_t)
        };
        if ok == 0 {
            (info.ri_resident_size, info.ri_phys_footprint)
        } else {
            (0, 0)
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let r = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1).and_then(|p| p.parse::<u64>().ok()))
            .map_or(0, |pages| pages * 4096);
        (r, r)
    }
}

/// The allocator's free bytes still mapped (glibc arenas, every arena) and its mmapped bytes, for
/// the RSS span lines.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn heap() -> String {
    // mallinfo2 is glibc 2.33+: resolved at run time, so binaries still link against older glibc
    // (the counters are then left out).
    type Mallinfo2 = unsafe extern "C" fn() -> libc::mallinfo2;
    static MALLINFO2: OnceLock<Option<Mallinfo2>> = OnceLock::new();
    let f = MALLINFO2.get_or_init(|| {
        // SAFETY: dlsym with a NUL-terminated name; a non-null result is glibc's mallinfo2, whose
        // signature is Mallinfo2.
        let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"mallinfo2".as_ptr()) };
        (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut libc::c_void, Mallinfo2>(p) })
    });
    let Some(f) = f else { return String::new() };
    // SAFETY: mallinfo2 only reads the allocator's statistics.
    let m = unsafe { f() };
    format!(" heap_free={:.3} heap_mmap={:.3}", m.fordblks as f64 / 1e9, m.hblkhd as f64 / 1e9)
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn heap() -> String {
    String::new()
}

/// High-water marks of the open spans: (span id, max resident bytes, max footprint bytes).
static OPEN: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());

fn rss_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = timing_enabled() && std::env::var_os("MAGNETAR_RSS").is_some();
        if on {
            epoch_ms();
            let path = std::env::var("MAGNETAR_RSS").ok().filter(|p| p != "1");
            std::thread::spawn(move || {
                use std::io::Write;
                let mut log = path.and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
                if let Some(f) = log.as_mut() {
                    // The wall clock at the sampler's epoch, to line the samples up with system-wide counters.
                    let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
                    let _ = writeln!(f, "# epoch_unix={:.3} ms={:.1} columns: ms rss_MB footprint_MB", unix, epoch_ms());
                }
                let mut k = 0u64;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    let (r, fp) = memory_bytes();
                    for e in OPEN.lock().unwrap().iter_mut() {
                        e.1 = e.1.max(r);
                        e.2 = e.2.max(fp);
                    }
                    if let Some(f) = log.as_mut() {
                        let _ = writeln!(f, "{:.1} {} {}", epoch_ms(), r >> 20, fp >> 20);
                        k += 1;
                        if k.is_multiple_of(256) {
                            let _ = f.flush();
                        }
                    }
                }
            });
        }
        on
    })
}

/// Milliseconds since the RSS sampler started.
fn epoch_ms() -> f64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

pub struct Span {
    name: &'static str,
    start: Option<(Instant, (f64, f64, i64))>,
    rss: Option<(usize, u64, f64)>,
}

pub fn span(name: &'static str) -> Span {
    let rss = (timing_enabled() && rss_enabled()).then(|| {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (r, fp) = memory_bytes();
        OPEN.lock().unwrap().push((id, r, fp));
        (id, r, epoch_ms())
    });
    Span { name, start: timing_enabled().then(|| (Instant::now(), cpu_secs())), rss }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((s, c)) = self.start {
            let wall = s.elapsed().as_secs_f64();
            let now = cpu_secs();
            let cpu = now.0 - c.0;
            let rss = self.rss.map_or(String::new(), |(id, r0, t0)| {
                let (r1, fp1) = memory_bytes();
                let mut open = OPEN.lock().unwrap();
                let (max, fp_max) = open.iter().position(|e| e.0 == id).map_or((r1, fp1), |i| {
                    let e = open.swap_remove(i);
                    (e.1, e.2)
                });
                let gb = |b: u64| b as f64 / 1e9;
                format!(
                    " rss_start={:.3} rss_max={:.3} rss_end={:.3} fp_max={:.3} fp_end={:.3} t0={t0:.1} t1={:.1} pool={:.3}{}",
                    gb(r0),
                    gb(max.max(r1)),
                    gb(r1),
                    gb(fp_max.max(fp1)),
                    gb(fp1),
                    epoch_ms(),
                    gb(crate::runtime::pool::held_bytes() as u64),
                    heap() + &crate::runtime::pool::allocator_marks().map_or(String::new(), |(l, m)| format!(" large={:.3} mark={:.3}", gb(l as u64), gb(m as u64)))
                )
            });
            eprintln!(
                "phase={} secs={:.4} cpu={:.3} busy={:.1} sys={:.3} faults={}{rss}",
                self.name,
                wall,
                cpu,
                cpu / wall.max(1e-9),
                now.1 - c.1,
                now.2 - c.2
            );
        }
    }
}
