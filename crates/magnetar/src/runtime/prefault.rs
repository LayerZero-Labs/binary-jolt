//! Helper threads that fault in a block's pages ahead of the one thread that writes it in order, so that the writer
//! does not take the first-touch faults itself.
//!
//! The guest trace's tracer ([`crate::zkvm::prover::guest_trace`]) writes its recorded instructions into chunks of up
//! to 56 MiB, one after the other, gigabytes for a long run. Writing a fresh page first faults it in: the kernel takes a
//! free page and zeroes it, 2 MiB at a time under transparent huge pages ([`crate::runtime::pool`]). Measured on the
//! tracer thread of a 52 M-instruction run, those faults were about an eighth of its time, while the first pass beside
//! it waited for its chunks. Here the faults move to helpers: `MADV_POPULATE_WRITE` (Linux 5.14) faults in a range as a
//! write would, without writing, so a helper never changes a byte the writer wrote, nor races its writes.
//!
//! Bounded: the helpers fault in a block only below [`WINDOW`] bytes past the writer's last reported position. A block
//! the writer leaves unfinished (the trace leaves only a run's last chunk so) therefore holds at most [`WINDOW`] plus
//! one huge page (the one the window's end falls in) of resident memory past what the writer wrote, per traced run:
//! 16 MiB + 2 MiB on x86-64 (4 KiB base pages, 2 MiB huge pages). An architecture with larger huge pages adds its size
//! instead (32 MiB on AArch64 with 16 KiB base pages). That memory is real: in a memory-limited cgroup it counts
//! against the limit, and the kernel provides it as it would for a write, by reclaim or the OOM killer, or fails the
//! advice (a helper that sees the advice fail returns). A run that cannot spare it turns the helpers off with
//! `MAGNETAR_PREFAULT=0` (or `off`, [`enabled`]). Where there is no helper (that setting, another OS, the OS refusing a
//! thread, a kernel without the advice) nothing is faulted in ahead and the writer faults in its pages itself, as
//! without this module.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;

/// Whether faulting in ahead is on: `MAGNETAR_PREFAULT` unset or anything but `0` or `off` (read once). Off, the
/// trace starts no helper.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switched_on(std::env::var("MAGNETAR_PREFAULT").ok().as_deref()))
}

fn switched_on(knob: Option<&str>) -> bool {
    !knob.is_some_and(|v| v.trim() == "0" || v.trim().eq_ignore_ascii_case("off"))
}

/// How far past the writer's reported position the helpers fault in pages.
pub const WINDOW: usize = 16 << 20;

/// The range one helper faults in at a time: a transparent huge page, aligned.
const SLICE: usize = 2 << 20;

/// The block being written and how far the helpers are in it (addresses).
#[derive(Default)]
struct State {
    /// The next byte to fault in and the block's end (page boundaries).
    next: usize,
    end: usize,
    /// The helpers fault in pages below this: the writer's reported position plus [`WINDOW`], down to a page boundary.
    limit: usize,
    /// The helpers return: the owner is done, or the kernel refused the advice.
    stop: bool,
    /// The kernel refused the advice.
    refused: bool,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

impl Shared {
    /// The state, also after a panic of a thread that held it (it holds the lock only to set or read it).
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Helpers faulting in the block given last ([`Prefault::block`]) ahead of its writer ([`Prefault::writer_at`]).
/// Dropped, it stops and joins them.
pub struct Prefault {
    shared: Arc<Shared>,
    helpers: Vec<JoinHandle<()>>,
    /// The prefaulted reserve, when this trace owns it.
    reserve: Option<super::reserve::Armed>,
}

impl Prefault {
    /// Up to `threads` helpers named `name` (none outside Linux, or those the OS refuses).
    pub fn new(name: &str, threads: usize) -> Self {
        // The trace starts: the prefaulted reserve for the proof's later large blocks (unless switched off, or another
        // trace owns it).
        let reserve = super::reserve::arm();
        let shared = Arc::new(Shared { state: Mutex::default(), wake: Condvar::new() });
        let helpers = if cfg!(target_os = "linux") {
            (0..threads)
                .map_while(|_| {
                    let shared = Arc::clone(&shared);
                    std::thread::Builder::new().name(name.into()).stack_size(256 << 10).spawn(move || help(&shared)).ok()
                })
                .collect()
        } else {
            Vec::new()
        };
        Prefault { shared, helpers, reserve }
    }

    /// Whether any helper runs: without one, [`Self::block`] and [`Self::writer_at`] do nothing.
    pub fn helps(&self) -> bool {
        !self.helpers.is_empty()
    }

    /// Whether the kernel refused the advice (the helpers then stopped).
    #[cfg(test)]
    fn refused(&self) -> bool {
        self.shared.state().refused
    }

    /// From now on, fault in the whole pages of `spare` (the spare capacity of a block its owner writes from its start
    /// on), up to [`WINDOW`] past its start until the writer reports a position. The block that was given before is
    /// left as far as it is. The owner keeps both blocks allocated until it drops this value (a helper may still be
    /// faulting in a slice of the block before); a block freed earlier would only have pages faulted in, not written.
    pub fn block<T>(&self, spare: &[std::mem::MaybeUninit<T>]) {
        if !self.helps() {
            return;
        }
        let page = page_size();
        let range = spare.as_ptr_range();
        let start = (range.start as usize).next_multiple_of(page);
        let end = (range.end as usize) / page * page;
        let mut state = self.shared.state();
        (state.next, state.end, state.limit) = (start, end.max(start), start.saturating_add(WINDOW));
        drop(state);
        self.shared.wake.notify_all();
    }

    /// The writer has written the current block below address `at`: the helpers may fault in up to [`WINDOW`] past it,
    /// and skip the pages below it, which the writer faulted in.
    pub fn writer_at<T>(&self, at: *const T) {
        if !self.helps() {
            return;
        }
        let (at, page) = (at as usize, page_size());
        let mut state = self.shared.state();
        state.next = state.next.max(at / page * page);
        state.limit = at.saturating_add(WINDOW) / page * page;
        let more = state.next < state.end.min(state.limit);
        drop(state);
        if more {
            self.shared.wake.notify_all();
        }
    }
}

impl Drop for Prefault {
    fn drop(&mut self) {
        // The trace ends: the prefaulted reserve's helpers may stop with it.
        if let Some(armed) = self.reserve.take() {
            super::reserve::trace_done(armed);
        }
        self.shared.state().stop = true;
        self.shared.wake.notify_all();
        for helper in self.helpers.drain(..) {
            let _ = helper.join();
        }
    }
}

/// A helper: takes the next slice of the block below the limit, faults it in, and waits when there is none.
fn help(shared: &Shared) {
    let mut state = shared.state();
    loop {
        if state.stop {
            return;
        }
        let below = state.end.min(state.limit);
        if state.next >= below {
            state = shared.wake.wait(state).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let from = state.next;
        let to = (from / SLICE + 1).saturating_mul(SLICE).min(below);
        state.next = to;
        drop(state);
        let populated = populate_write(from, to);
        state = shared.state();
        match populated {
            Populated::Done => {}
            Populated::Unsupported => {
                // A kernel without the advice: no helper faults in anything any more.
                (state.stop, state.refused) = (true, true);
                drop(state);
                shared.wake.notify_all();
                return;
            }
            // The kernel could not fault the range in (no memory left below a limit, a signal): this helper stops, the
            // writer faults in the rest itself.
            Populated::Failed => return,
        }
    }
}

/// What `MADV_POPULATE_WRITE` did with a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) enum Populated {
    /// Its pages are present.
    Done,
    /// The kernel does not know the advice (before Linux 5.14), or not for this range (`EINVAL`).
    Unsupported,
    /// Any other error: the kernel could not fault the range in (`ENOMEM`: no memory below a limit, or a range not
    /// mapped; `EFAULT`; `EINTR`: a fatal signal pending). Some of its pages may be present.
    Failed,
}

/// Faults in the pages [from, to) as writes would, without writing.
#[cfg(target_os = "linux")]
pub(crate) fn populate_write(from: usize, to: usize) -> Populated {
    // SAFETY: MADV_POPULATE_WRITE writes no byte: it only faults in, as a write would, the pages of [from, to) that are
    // not present (a fresh page reads zero either way) and leaves present ones as they are. A range that is not mapped
    // writable fails with ENOMEM, EFAULT or EINVAL and changes no byte.
    if unsafe { libc::madvise(from as *mut libc::c_void, to - from, libc::MADV_POPULATE_WRITE) } == 0 {
        Populated::Done
    } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
        Populated::Unsupported
    } else {
        Populated::Failed
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn populate_write(_: usize, _: usize) -> Populated {
    Populated::Unsupported
}

#[cfg(target_os = "linux")]
use super::pool::page_size;

#[cfg(not(target_os = "linux"))]
fn page_size() -> usize {
    4096
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helpers faulting in blocks ahead of their writer leave every written byte as written, and a writer without
    /// helpers writes the same.
    #[test]
    fn helpers_change_no_written_byte() {
        for threads in [0, 1, 3] {
            let pages = Prefault::new("prefault-test", threads);
            let mut blocks = Vec::new();
            for b in 0..3u64 {
                let n = (12 << 20) / 8;
                let mut block: Vec<u64> = Vec::with_capacity(n);
                pages.block(block.spare_capacity_mut());
                for i in 0..n as u64 {
                    block.push(i ^ (b << 40));
                    if i % (1 << 14) == 0 {
                        pages.writer_at(block.as_ptr_range().end);
                    }
                }
                blocks.push(block);
            }
            // A kernel before Linux 5.14 refuses the advice and the helpers stop; one that takes it never refuses ours
            // (a range not on page boundaries would be refused).
            let refused = pages.refused();
            assert!(!refused || !kernel_populates(), "the kernel refused MADV_POPULATE_WRITE ({threads} helpers)");
            drop(pages);
            for (b, block) in blocks.iter().enumerate() {
                assert!(block.iter().enumerate().all(|(i, &v)| v == i as u64 ^ ((b as u64) << 40)), "{threads} helpers");
            }
        }
    }

    /// Whether this kernel takes `MADV_POPULATE_WRITE`: one whole page of a fresh block.
    pub(crate) fn kernel_populates() -> bool {
        let page = page_size();
        let block: Vec<u8> = Vec::with_capacity(2 * page);
        let start = (block.as_ptr() as usize).next_multiple_of(page);
        populate_write(start, start + page) == Populated::Done
    }

    /// A range the kernel cannot fault in (a shared mapping past its file's end, which a write would take a SIGBUS on)
    /// fails the advice, and is not taken for a kernel without it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_range_that_cannot_be_faulted_in_fails_the_advice() {
        if !kernel_populates() {
            // Said on the test log, which libtest holds back for `eprintln!` in a test that passes.
            use std::io::Write;
            let why = "this kernel does not take MADV_POPULATE_WRITE (before Linux 5.14)";
            let _ = writeln!(
                std::io::stderr(),
                "a_range_that_cannot_be_faulted_in_fails_the_advice: skipped: {why}"
            );
            return;
        }
        let page = page_size();
        // SAFETY: an empty memory file mapped shared for one page (past its end), unmapped and closed after the advice,
        // which writes nothing.
        unsafe {
            let fd = libc::memfd_create(c"populate-test".as_ptr(), 0);
            assert!(fd >= 0, "memfd_create");
            let p = libc::mmap(std::ptr::null_mut(), page, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            assert_ne!(p, libc::MAP_FAILED);
            assert_eq!(populate_write(p as usize, p as usize + page), Populated::Failed);
            libc::munmap(p, page);
            libc::close(fd);
        }
    }

    #[test]
    fn the_switch_turns_off_on_0_or_off_only() {
        for (knob, on) in [(None, true), (Some("1"), true), (Some(""), true), (Some("on"), true)] {
            assert_eq!(switched_on(knob), on, "{knob:?}");
        }
        for knob in ["0", "off", "OFF", " off ", "0\n"] {
            assert!(!switched_on(Some(knob)), "{knob:?}");
        }
    }
}
