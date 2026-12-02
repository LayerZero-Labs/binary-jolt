//! The verifier on malformed proofs: every registered backend's end-to-end verifier ([`e2e::verify_unadmitted`]) must reject a
//! mutated proof with an error, never a panic. The mutations start from an honest proof of the Fibonacci guest
//! and cover each region of the proof (the M lane's section when the proof has one, then the main NARG string's
//! commitment, frontend and opening):
//!
//! - truncations, and bytes appended;
//! - one flipped bit at sampled positions, dense in the opening, whose hints are read against the absorbed data and
//!   parsed by the backend's decoders (a flipped hint byte reaches the parsers, a flipped message byte the transcript);
//! - every 8-byte word that reads as a plausible length (a `BytesMsg` prefix: a nonzero value that fits in the rest of
//!   the string) replaced by 0, its value plus or minus one, 2^40 and 2^64 - 1;
//! - an empty string, and the honest length of zeros and of 0xff bytes.
//!
//! A panic is a finding: it is reported with its position and kind.

use super::conformance::{self, Keys};
use crate::zkvm::prover::e2e;
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// One mutated proof: what was done, and the bytes.
struct Case {
    what: String,
    narg: Vec<u8>,
}

/// `count` positions spread over `range`, first and last included.
fn spread(range: std::ops::Range<usize>, count: usize) -> Vec<usize> {
    if range.is_empty() {
        return Vec::new();
    }
    let len = range.end - range.start;
    let step = (len / count.max(1)).max(1);
    let mut out: Vec<usize> = (range.start..range.end).step_by(step).collect();
    out.push(range.end - 1);
    out.dedup();
    out
}

/// The offsets in `range` of the 8-byte words that read as a plausible length: nonzero, and at most the bytes left after
/// the word (so every `BytesMsg` prefix of the region is one of them).
fn length_words(narg: &[u8], range: std::ops::Range<usize>) -> Vec<usize> {
    range
        .filter(|&i| i + 8 <= narg.len())
        .filter(|&i| {
            let v = u64::from_le_bytes(narg[i..i + 8].try_into().unwrap());
            v != 0 && v <= (narg.len() - i - 8) as u64
        })
        .collect()
}

fn cases(narg: &[u8], sizes: &Sizes) -> Vec<Case> {
    let len = narg.len();
    let m_lane = 0..sizes.m_lane;
    let commitment = sizes.m_lane..sizes.m_lane + sizes.commitment;
    let frontend = commitment.end..commitment.end + sizes.frontend;
    let opening = frontend.end..len;
    let mut out = vec![
        Case { what: "empty".into(), narg: Vec::new() },
        Case { what: "zeros".into(), narg: vec![0; len] },
        Case { what: "ones".into(), narg: vec![0xff; len] },
        Case { what: "one byte appended".into(), narg: [narg, &[0u8][..]].concat() },
        Case { what: "4 KiB appended".into(), narg: [narg, &[0x5au8; 4096][..]].concat() },
    ];
    let mut cut: Vec<usize> = spread(0..len, 48);
    cut.extend(spread(m_lane.clone(), 16));
    cut.extend(m_lane.end.saturating_sub(8)..commitment.start + 8.min(commitment.len()));
    cut.extend(opening.start..opening.start + 64.min(opening.len()));
    cut.extend(len.saturating_sub(64)..len);
    cut.sort();
    cut.dedup();
    for at in cut {
        out.push(Case { what: format!("truncated at {at}"), narg: narg[..at].to_vec() });
    }
    let mut flips = spread(m_lane.clone(), 64);
    flips.extend(spread(commitment.clone(), 64));
    flips.extend(spread(frontend, 96));
    flips.extend(spread(opening.clone(), 512));
    for (k, at) in flips.into_iter().enumerate() {
        let mut bad = narg.to_vec();
        bad[at] ^= 1 << (k % 8);
        out.push(Case { what: format!("bit {} of byte {at} flipped", k % 8), narg: bad });
    }
    let mut words = length_words(narg, m_lane.start..m_lane.start + 8.min(m_lane.len()));
    words.extend(length_words(narg, commitment.start..commitment.start + 8.min(commitment.len())));
    let in_opening = length_words(narg, opening);
    // At most 128 of the opening's words, spread over it (every BytesMsg prefix is one; the rest are rare in random bytes).
    let step = in_opening.len().div_ceil(128).max(1);
    words.extend(in_opening.into_iter().step_by(step));
    for at in words {
        let v = u64::from_le_bytes(narg[at..at + 8].try_into().unwrap());
        for (name, w) in [("0", 0), ("+1", v + 1), ("-1", v - 1), ("2^40", 1 << 40), ("2^64-1", u64::MAX)] {
            let mut bad = narg.to_vec();
            bad[at..at + 8].copy_from_slice(&w.to_le_bytes());
            out.push(Case { what: format!("length word at {at} ({v}) set to {name}"), narg: bad });
        }
    }
    out
}

/// Runs every case against `B`'s verifier; returns the cases that panicked, were accepted, or took over a minute to
/// reject.
///
/// The cases run on plain threads, not as rayon jobs: a rayon job that waits inside the verifier's own parallel work
/// runs other queued jobs meanwhile, so a timer around a case that is itself a rayon job also counts the other cases it
/// ran, and every case of a large batch would read about as long as the whole batch.
struct Fuzz<'a>(&'a std::path::Path);

impl WithBackend for Fuzz<'_> {
    type Output = (usize, Vec<String>);
    fn run<B: Pcs>(self) -> (usize, Vec<String>) {
        let mut parts = conformance::frontend_fixture::<B>();
        let keys = Keys::<B>::new(parts.slots.pcs.clone(), self.0);
        let g = parts.take_g();
        let public = parts.public();
        let (narg, sizes) = e2e::prove::<B>(&keys.pk, &public, &parts.witness(), g, vec![]).expect("an honest proof");
        e2e::verify_unadmitted::<B>(&keys.vk, &public, None, &narg).expect("the honest proof verifies");
        let all = cases(&narg, &sizes);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let check = |case: &Case| {
            let mut bad = Vec::new();
            let t = std::time::Instant::now();
            match catch_unwind(AssertUnwindSafe(|| e2e::verify_unadmitted::<B>(&keys.vk, &public, None, &case.narg))) {
                Err(panic) => {
                    let message = panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    bad.push(format!("{}: {}: panicked: {message}", B::ID, case.what));
                }
                Ok(Ok(_)) => bad.push(format!("{}: {}: accepted", B::ID, case.what)),
                Ok(Err(_)) => {}
            }
            let seconds = t.elapsed().as_secs_f64();
            if seconds > 60.0 {
                bad.push(format!("{}: {}: {seconds:.1} s to reject", B::ID, case.what));
            }
            bad
        };
        let bad: Vec<String> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        let mut bad = Vec::new();
                        while let Some(case) = all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            bad.extend(check(case));
                        }
                        bad
                    })
                })
                .collect();
            workers.into_iter().flat_map(|worker| worker.join().expect("a case worker")).collect()
        });
        (all.len(), bad)
    }
}

/// Every registered backend's verifier rejects every malformed proof of the module doc without a panic.
#[test]
fn malformed_proofs_are_rejected_without_a_panic() {
    let dir = std::env::temp_dir().join(format!("binary-jolt-pcs-robustness-{}", std::process::id()));
    let mut findings = Vec::new();
    for id in BackendId::built() {
        let (count, bad) = dispatch(id, Fuzz(&dir));
        eprintln!("{id}: {count} malformed proofs, {} findings", bad.len());
        findings.extend(bad);
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(findings.is_empty(), "{} findings:\n{}", findings.len(), findings.join("\n"));
}
