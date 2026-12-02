//! Test-only: the operations on the PCS's transcripts while a test records them (the transcript-prefix vectors), per
//! transcript and in order. Jolt's prover and verifier run on the worker pool, so the log is process-wide: one
//! recording at a time, and the test picks its own transcripts out of it.

use crate::protocol::jt::ChannelId;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// One operation on a transcript. `end` is the prover's NARG length after it (0 on the verifier's side).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// A public absorb: its bytes.
    Absorb(Vec<u8>),
    /// A byte message sent or read: its bytes' SHA-256 and length.
    Message { sha: [u8; 32], len: usize, end: usize },
    /// Field elements sent or read: their length in bytes.
    Elements { len: usize, end: usize },
    /// `n` field elements squeezed (for positions, `n` positions): the first one.
    Draw { n: usize, first: u128 },
    /// A proof of work.
    Grind { bits: u32, end: usize },
    /// A hint written or read: the data of the token it is written or checked against, and the hint's SHA-256 and
    /// length.
    Hint { token: Vec<u8>, sha: [u8; 32], len: usize, end: usize },
}

pub(crate) fn sha(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    let mut out = [0u8; 32];
    out.copy_from_slice(&sha2::Sha256::digest(bytes));
    out
}

static ARMED: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Vec<(ChannelId, Step)>> = Mutex::new(Vec::new());
#[cfg(all_pcs)]
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

pub(super) fn push(channel: ChannelId, step: impl FnOnce() -> Step) {
    if ARMED.load(Ordering::SeqCst) {
        let step = step();
        LOG.lock().unwrap_or_else(|e| e.into_inner()).push((channel, step));
    }
}

/// Runs `f` while recording. Returns its result and the steps of each transcript that `f`, or anything running
/// meanwhile, used, in the order the transcripts first appeared.
#[cfg(all_pcs)]
pub(crate) fn during<R>(f: impl FnOnce() -> R) -> (R, Vec<Vec<Step>>) {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            ARMED.store(false, Ordering::SeqCst);
        }
    }
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    LOG.lock().unwrap_or_else(|e| e.into_inner()).clear();
    ARMED.store(true, Ordering::SeqCst);
    let result = {
        let _disarm = Disarm;
        f()
    };
    let log: Vec<(ChannelId, Step)> = LOG.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect();
    let (mut ids, mut steps): (Vec<ChannelId>, Vec<Vec<Step>>) = (Vec::new(), Vec::new());
    for (id, step) in log {
        match ids.iter().position(|&i| i == id) {
            Some(i) => steps[i].push(step),
            None => {
                ids.push(id);
                steps.push(vec![step]);
            }
        }
    }
    (result, steps)
}
