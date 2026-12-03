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
//! Bounded: the helpers fault in a block only up to [`WINDOW`] bytes past the writer's last reported position, so a
//! block that the writer leaves unfinished (a run's last chunk) holds at most that much more resident memory than the
//! writer touched. Where there is no helper (another OS, the OS refusing a thread, a kernel without the advice) nothing
//! is faulted in ahead and the writer faults in its pages itself, as without this module.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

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
}

impl Prefault {
    /// Up to `threads` helpers named `name` (none outside Linux, or those the OS refuses).
    pub fn new(name: &str, threads: usize) -> Self {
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
        Prefault { shared, helpers }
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
        let refused = !populate_write(from, to);
        state = shared.state();
        if refused {
            // A kernel without the advice: no helper faults in anything any more.
            (state.stop, state.refused) = (true, true);
            drop(state);
            shared.wake.notify_all();
            return;
        }
    }
}

/// Faults in the pages [from, to) as writes would, without writing: false when the kernel does not know the advice.
#[cfg(target_os = "linux")]
fn populate_write(from: usize, to: usize) -> bool {
    // SAFETY: MADV_POPULATE_WRITE writes no byte: it only faults in, as a write would, the pages of [from, to) that are
    // not present (a fresh page reads zero either way) and leaves present ones as they are. A range that is not mapped
    // writable fails with ENOMEM or EFAULT and changes nothing.
    let ok = unsafe { libc::madvise(from as *mut libc::c_void, to - from, libc::MADV_POPULATE_WRITE) } == 0;
    ok || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINVAL)
}

#[cfg(not(target_os = "linux"))]
fn populate_write(_: usize, _: usize) -> bool {
    false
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
            assert!(!pages.refused(), "the kernel refused MADV_POPULATE_WRITE ({threads} helpers)");
            drop(pages);
            for (b, block) in blocks.iter().enumerate() {
                assert!(block.iter().enumerate().all(|(i, &v)| v == i as u64 ^ ((b as u64) << 40)), "{threads} helpers");
            }
        }
    }
}
