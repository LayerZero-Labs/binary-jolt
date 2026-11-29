//! Phase timer for profiling: prints `phase=<name> secs=<wall> cpu=<process cpu secs> busy=<cpu/wall>
//! sys=<process system secs> faults=<minor page faults>`
//! to stderr when BINARY_JOLT_TIMING is set; otherwise free. With BINARY_JOLT_RSS also set, a
//! sampler thread reads the resident set size every millisecond and each span adds
//! `rss_start=<GB> rss_max=<GB> rss_end=<GB>` (its high-water mark while open) and its open
//! interval `t0=<ms> t1=<ms>`; when BINARY_JOLT_RSS names a path (anything but `1`), the samples are
//! also appended there as `<ms> <MB>` lines.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_TIMING").is_some())
}

fn cpu_secs() -> (f64, f64, i64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    (tv(ru.ru_utime) + tv(ru.ru_stime), tv(ru.ru_stime), ru.ru_minflt as i64)
}

/// Print `line()` to stderr when BINARY_JOLT_TIMING is set, next to the phase lines (a fact of the
/// run, such as the padding tail found; free otherwise).
pub fn note(line: impl FnOnce() -> String) {
    if enabled() {
        eprintln!("{}", line());
    }
}

/// The process's resident set size in bytes (0 where unsupported).
pub fn resident_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: RUSAGE_INFO_V2 fills exactly a rusage_info_v2.
        let ok = unsafe {
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut info as *mut _ as *mut libc::rusage_info_t)
        };
        if ok == 0 {
            info.ri_resident_size
        } else {
            0
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1).and_then(|p| p.parse::<u64>().ok()))
            .map_or(0, |pages| pages * 4096)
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

/// High-water marks of the open spans: (span id, max resident bytes).
static OPEN: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

fn rss_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled() && std::env::var_os("BINARY_JOLT_RSS").is_some();
        if on {
            epoch_ms();
            let path = std::env::var("BINARY_JOLT_RSS").ok().filter(|p| p != "1");
            std::thread::spawn(move || {
                use std::io::Write;
                let mut log = path.and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
                let mut k = 0u64;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    let r = resident_bytes();
                    for e in OPEN.lock().unwrap().iter_mut() {
                        e.1 = e.1.max(r);
                    }
                    if let Some(f) = log.as_mut() {
                        let _ = writeln!(f, "{:.1} {}", epoch_ms(), r >> 20);
                        k += 1;
                        if k % 256 == 0 {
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
    let rss = (enabled() && rss_enabled()).then(|| {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let r = resident_bytes();
        OPEN.lock().unwrap().push((id, r));
        (id, r, epoch_ms())
    });
    Span { name, start: enabled().then(|| (Instant::now(), cpu_secs())), rss }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((s, c)) = self.start {
            let wall = s.elapsed().as_secs_f64();
            let now = cpu_secs();
            let cpu = now.0 - c.0;
            let rss = self.rss.map_or(String::new(), |(id, r0, t0)| {
                let r1 = resident_bytes();
                let mut open = OPEN.lock().unwrap();
                let max = open.iter().position(|e| e.0 == id).map_or(r1, |i| open.swap_remove(i).1).max(r1);
                let gb = |b: u64| b as f64 / 1e9;
                format!(
                    " rss_start={:.3} rss_max={:.3} rss_end={:.3} t0={t0:.1} t1={:.1} pool={:.3}{}",
                    gb(r0),
                    gb(max),
                    gb(r1),
                    epoch_ms(),
                    gb(crate::pool::held_bytes() as u64),
                    heap() + &crate::pool::allocator_marks().map_or(String::new(), |(l, m)| format!(" large={:.3} mark={:.3}", gb(l as u64), gb(m as u64)))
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
