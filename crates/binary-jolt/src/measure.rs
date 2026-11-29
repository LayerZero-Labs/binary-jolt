//! J8 measurement hooks (I1-20): where a proof's time, memory and bytes go. A [`Scope`] around a prover phase (a
//! kind-1 frontend stage, a slot's commitment or opening) records its wall and CPU seconds, the process's peak
//! resident memory while it was open, and the NARG bytes it wrote; [`take`] hands the records over and [`json`]
//! writes them for the CLI and the I1 corpus driver. Prover-only: nothing here reads or changes a transcript.
//!
//! Off unless enabled ([`set_enabled`], or the environment variable `BINARY_JOLT_MEASURE`): a disabled scope costs one
//! check. Peak memory is exact on Linux: at every scope boundary the kernel's high-water mark (`VmHWM`) is read, folded
//! into every open scope's peak, and reset (`/proc/self/clear_refs`), so nested scopes each get the peak of their own
//! interval. Elsewhere the peak is the larger resident size at the scope's two ends. Under the pool's
//! `RoomAllocator` (the benchmark binaries and the I1 corpus driver), each scope also records the peak of the live large
//! allocations (`pool::take_live_peak`, folded the same way): the stage's own working set, which the resident size
//! overstates while the pool keeps freed tables in headroom.
//!
//! Bytes are `narg_len` differences taken by the caller (a `None` when the transcript cannot tell, as a test double):
//! a phase's bytes are what it appended to the NARG string.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether scopes record (the environment variable `BINARY_JOLT_MEASURE`, or [`set_enabled`]).
pub fn enabled() -> bool {
    static ENV: OnceLock<()> = OnceLock::new();
    ENV.get_or_init(|| {
        if std::env::var_os("BINARY_JOLT_MEASURE").is_some() {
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

/// The process's resident bytes now.
fn resident() -> u64 {
    crate::timing::resident_bytes()
}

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
    let now = resident();
    let peak = take_hwm().unwrap_or(now).max(now);
    PROCESS_PEAK.fetch_max(peak, Ordering::Relaxed);
    let large = crate::pool::take_live_peak().map(|p| p as u64);
    let large_now = crate::pool::allocator_marks().map(|(live, _)| live as u64);
    for e in state.open.iter_mut() {
        e.1 = e.1.max(peak);
        e.2 = e.2.max(large.unwrap_or(0));
    }
    (now, large_now)
}

fn cpu_secs() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: getrusage writes into the zeroed struct.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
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
    let pool0 = crate::pool::held_bytes() as u64;
    Scope { live: Some(Live { phase: phase.into(), seq, depth, t0: Instant::now(), cpu0: cpu_secs(), rss0, large0, pool0, bytes0: bytes }) }
}

impl Scope {
    /// Closes the scope; `bytes` is the NARG length now.
    pub fn end(mut self, bytes: Option<usize>) {
        self.close(bytes);
    }

    fn close(&mut self, bytes: Option<usize>) {
        let Some(l) = self.live.take() else { return };
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        let (secs, cpu) = (l.t0.elapsed().as_secs_f64(), cpu_secs() - l.cpu0);
        let mut st = state();
        let (rss_end, large_end) = fold(&mut st);
        let (peak, large_peak) = st.open.iter().position(|e| e.0 == l.seq).map_or((rss_end, 0), |i| {
            let e = st.open.remove(i);
            (e.1, e.2)
        });
        let large = l.large0.zip(large_end).map(|(a, b)| (a, large_peak.max(a).max(b), b));
        let bytes = l.bytes0.zip(bytes).map(|(a, b)| b.saturating_sub(a));
        let pool = (l.pool0, crate::pool::held_bytes() as u64);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The measure tests toggle the process-wide switch: one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Nested scopes: bytes are the differences given, the outer scope's peak covers the inner one's, the records come
    /// out in opening order with their depths, and a disabled scope records nothing. Slot openings chain. (The peaks'
    /// values against a known allocation: `tests/measure_peak.rs`.)
    #[test]
    fn scopes_record_bytes_peaks_and_order() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let outer = scope("t:outer", Some(10));
        let inner = scope("t:inner", Some(12));
        let big = vec![1u8; 64 << 20];
        std::hint::black_box(&big);
        inner.end(Some(20));
        drop(big);
        open_slot(200, Some(20));
        open_slot(202, Some(25));
        openings_done(Some(40));
        outer.end(Some(40));
        set_enabled(false);
        let off = scope("t:off", Some(0));
        off.end(Some(5));
        // Only this test's records (other tests may record while it is enabled).
        let r: Vec<Record> = take().into_iter().filter(|r| r.phase.starts_with("t:") || r.phase.starts_with("slot20")).collect();
        let names: Vec<&str> = r.iter().map(|r| r.phase.as_str()).collect();
        assert_eq!(names, ["t:outer", "t:inner", "slot200.open", "slot202.open"]);
        assert_eq!(r.iter().map(|r| r.bytes).collect::<Vec<_>>(), [Some(30), Some(8), Some(5), Some(15)]);
        assert_eq!(r.iter().map(|r| r.depth).collect::<Vec<_>>(), [0, 1, 1, 1]);
        assert!(r[0].rss_peak >= r[1].rss_peak, "the outer peak covers the inner one");
        // That a scope's peak shows the memory allocated inside it is `tests/measure_peak.rs`, in a process of its
        // own: here other tests run in parallel and the allocator may reuse pages it retains, so the process's resident
        // size need not grow by the buffer (as seen under the Akita default).
        let j = json(&r);
        assert_eq!(j[1]["phase"], "t:inner");
        assert_eq!(j[1]["bytes"], 8);
    }

    /// A scope held open on another thread does not change this thread's depths, and its own
    /// record has depth 0 (each thread nests its own scopes); its peak covers this thread's allocation (memory is the
    /// process's). The process peak covers both.
    #[test]
    fn a_concurrent_scope_keeps_each_threads_depths() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let (open_tx, open_rx) = std::sync::mpsc::channel();
        let (close_tx, close_rx) = std::sync::mpsc::channel::<()>();
        let other = std::thread::spawn(move || {
            let s = scope("c:other", None);
            open_tx.send(()).unwrap();
            close_rx.recv().unwrap();
            s.end(None);
        });
        open_rx.recv().unwrap();
        let outer = scope("c:outer", None);
        let inner = scope("c:inner", None);
        let big = vec![1u8; 64 << 20];
        std::hint::black_box(&big);
        inner.end(None);
        drop(big);
        outer.end(None);
        close_tx.send(()).unwrap();
        other.join().unwrap();
        let r: Vec<Record> = take().into_iter().filter(|r| r.phase.starts_with("c:")).collect();
        let depth = |p: &str| r.iter().find(|r| r.phase == p).map(|r| r.depth);
        assert_eq!((depth("c:other"), depth("c:outer"), depth("c:inner")), (Some(0), Some(0), Some(1)));
        let peak = |p: &str| r.iter().find(|r| r.phase == p).unwrap().rss_peak;
        assert!(peak("c:other") >= peak("c:inner"), "the other thread's scope saw the process's peak");
        assert!(process_peak(0) >= peak("c:inner"));
        set_enabled(false);
    }
}
