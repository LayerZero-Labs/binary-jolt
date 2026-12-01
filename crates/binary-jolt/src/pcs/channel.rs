//! Typed transcript operations for backends other than Akita, which runs on the jolt-transcript state (`ch.0`) as
//! before. Every operation goes through binary-jolt's transcript: no backend runs a Fiat–Shamir of its own.
//!
//! - **Messages** are absorbed and written to the NARG string: byte strings as `BytesMsg` (length-prefixed), K as
//!   16 bytes LE in raw coefficient order (README 8), [`K2`] as 32 bytes (c0 then c1).
//! - **Public messages** ([`ProverChannelExt::absorb_public`]) are absorbed and not written: data both sides hold, such
//!   as an instance descriptor or a library's framing, which the verifier must take from its own inputs.
//! - **Hints** are written to the NARG string and not absorbed. The rule (an amendment to the design's §1.5, which
//!   absorbed everything): a hint may only carry values the verifier checks against data already absorbed under a
//!   binding commitment, such as Merkle paths and opened leaves against an absorbed root, so the hint is determined
//!   before any challenge it could influence. A value a later challenge must depend on is a message, never a hint.
//!   The channel enforces that every hint is read against data absorbed through this proof's transcript and passes
//!   the backend's check against that data; what the check verifies is the backend's, listed and reviewed per
//!   backend. A hint is written and read only against an [`Absorbed`] token, which carries the data it stands for
//!   and the transcript it was absorbed on (a byte message sent or read through this channel, a public message, or a
//!   slot's commitment, which `send_commitment` / `receive_commitment` absorb and the seam hands to the opening). A
//!   token is neither `Copy` nor `Clone`; a token of no data, or of another transcript, authenticates nothing; and the
//!   verifier runs the backend's check of each hint against the token's data as it reads it: a failed check rejects
//!   the proof and poisons the transcript. In the crate's tests every check must also reject mutations of the hint it
//!   accepted (one flipped bit at every byte of a hint up to 4 KiB, the bit lane rotating along the hint from an
//!   offset mixed from the hint's index; a moving sample of 256 positions above), and the conformance suite fails a
//!   backend whose check does not. This detector is necessary, not sufficient: it misses a check that ignores one bit
//!   of a hint kind read only a few times, and it cannot see a check that ignores the queried position (an honest
//!   path for another leaf flips to nothing it accepts), which the suite's tamper of the prover's query positions
//!   catches when the backend draws them with `challenge_positions`. Each hash backend's merge gate also has a tamper
//!   test per hint component (each sibling, leaf field, opened column, cap, and a valid opening at another position)
//!   and the list of its hints with what each is checked against, in its security section. **The ban:** a backend
//!   never swaps, replaces or wraps a channel's transcript state (`ch.0`). A token is tied to its transcript by the
//!   channel's identity, which such a swap would carry over to another sponge; Akita's opening needs the state
//!   mutably, so the type cannot forbid it. A source scan (`no_backend_replaces_a_channels_transcript_state`) is a
//!   tripwire only: it matches the plain spellings (`mem::swap` / `replace` / `take`, any `mem::{..}` import, any
//!   `ptr::`, an assignment to any `.0`), not a macro, an alias receiver or a generic helper, so the per-backend
//!   review's hint checklist enforces the ban.
//! - **Squeezes.** m K challenges are one `challenge_vector(m)`; m K2 challenges are one `challenge_vector(2m)`, paired
//!   as (c0, c1). jolt-transcript's K codec is a bijection on 16-byte strings, so a K2 challenge is uniform on 2^256
//!   values. A query position is the low `log_len` bits of one K challenge: uniform on a power-of-two domain.
//! - **Proof of work** is jolt-transcript's `grind` (Keccak, nonce in the NARG string), at positions the backend's
//!   pinned row fixes; the ledger prices every grind the same way.
//!
//! The verifier's side never panics: a malformed message, a failed grind or a poisoned state is an error, and a
//! failed read poisons the transcript, so the final EOF check fails too.

use super::{PcsError, PcsResult, ProverChannel, VerifierChannel, K2};
use crate::protocol::jt::ChannelId;
use crate::protocol::K;
use jolt_transcript::{
    BytesMsg, FieldTranscript, NargMessage, ProverTranscript, Transcript, VerificationError, VerifierTranscript,
};

/// The largest query domain: positions are read from one 128-bit challenge.
pub const MAX_LOG_POSITIONS: u32 = 64;

/// Data that is in a transcript, what it is and which transcript: minted only by the absorption of that data through
/// this channel (a byte message sent or read, a public message), which also covers a slot's commitment
/// (`send_commitment` / `receive_commitment` absorb it and return its token). It is neither `Copy` nor `Clone`: one
/// absorption, one token. A hint is written and read only against a token with data, on the transcript that minted it,
/// and the verifier checks the hint against that data as it reads it ([`VerifierChannelExt::recv_hint`]).
pub struct Absorbed {
    data: Vec<u8>,
    /// The transcript the data was absorbed on; `None` only for a forged token (tests).
    channel: Option<ChannelId>,
}

impl Absorbed {
    fn of(data: &[u8], channel: ChannelId) -> Self {
        Absorbed { data: data.to_vec(), channel: Some(channel) }
    }

    /// The absorbed data: a commitment's encoding, a Merkle root.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Test-only: a token for data that was NOT absorbed, on no transcript, which is how a backend that never absorbs
    /// its commitment cheats. Any transcript takes it, every hint against it is counted ([`forged_hints`]), and the
    /// conformance suite fails on it.
    #[cfg(test)]
    pub(crate) fn forged_for_tests(data: &[u8]) -> Self {
        Absorbed { data: data.to_vec(), channel: None }
    }

    /// Whether the token authenticates a hint on transcript `on`: it has data and was minted there (a forged token,
    /// which exists only in tests, is taken and counted).
    fn authenticates(&self, on: ChannelId) -> bool {
        let minted_here = match self.channel {
            Some(channel) => channel == on,
            None => {
                #[cfg(test)]
                FORGED_HINTS.with(|count| count.set(count.get() + 1));
                cfg!(test)
            }
        };
        minted_here && !self.data.is_empty()
    }
}

#[cfg(test)]
thread_local! {
    static FORGED_HINTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static VACUOUS_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test-only: the hints written or read on this thread against a forged token.
#[cfg(test)]
pub(crate) fn forged_hints() -> usize {
    FORGED_HINTS.with(|count| count.get())
}

/// Test-only: the hints read on this thread whose check also accepted a mutation of the hint ([`mutations`]): a check
/// that does not bind every byte of the hint to the absorbed data.
#[cfg(test)]
pub(crate) fn vacuous_checks() -> usize {
    VACUOUS_CHECKS.with(|count| count.get())
}

/// Hints up to this many bytes are mutated at every byte; longer ones at [`SAMPLED_POSITIONS`] positions.
#[cfg(test)]
pub(crate) const EVERY_BYTE_UP_TO: usize = 4096;
/// The positions sampled in a longer hint.
#[cfg(test)]
pub(crate) const SAMPLED_POSITIONS: usize = 256;

#[cfg(test)]
thread_local! {
    /// The index of the next hint the detector mutates on this thread.
    static HINT_INDEX: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// splitmix64's output function: the detector's per-hint offset, a mix of the hint's index.
#[cfg(test)]
fn mix(index: u64) -> u64 {
    let mut z = index.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Test-only: the byte positions of a hint of `len` bytes the detector flips, each with its bit lane, from the next
/// hint's offset `o`, a mix of its index on the thread (an offset that only counted hints aliased
/// when hint kinds are read interleaved, two kinds alternating each seeing half the lanes). Every byte `i` of a hint
/// of at most [`EVERY_BYTE_UP_TO`] bytes, flipping bit `(i + o) mod 8`: a check that skips any byte (a Merkle sibling,
/// a column of an opened row) or a bit lane over a stretch of 8 bytes is caught at once; a check that skips one bit
/// of one byte is caught by a hint whose offset lands on it, so k hints of one kind, however interleaved, miss it
/// with frequency about (7/8)^k, with no kind locked out of a lane. Above that, [`SAMPLED_POSITIONS`] evenly spaced
/// positions moved by `o`, with the first and the last byte, the lanes rotating too.
#[cfg(test)]
pub(crate) fn mutations(len: usize) -> Vec<(usize, u8)> {
    let index = HINT_INDEX.with(|i| {
        let value = i.get();
        i.set(value.wrapping_add(1));
        value
    });
    let offset = (mix(index) % (1 << 30)) as usize;
    if len <= EVERY_BYTE_UP_TO {
        return (0..len).map(|i| (i, 1u8 << ((i + offset) % 8))).collect();
    }
    let stride = len / SAMPLED_POSITIONS;
    let mut positions: Vec<(usize, u8)> =
        (0..SAMPLED_POSITIONS).map(|k| ((k * stride + offset % stride) % len, 1u8 << ((k + offset) % 8))).collect();
    positions.push((0, 1 << (offset % 8)));
    positions.push((len - 1, 1 << ((offset + 3) % 8)));
    positions
}

#[cfg(test)]
thread_local! {
    /// Test switch: the prover's query positions have this bit flipped (the verifier's do not).
    static MOVE_POSITION_BIT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// The prover's position draws the switch moved, and the largest query domain (log2) drawn meanwhile.
    static MOVED_DRAWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LARGEST_DOMAIN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn moved_for_tests(drawn: Vec<u64>, log_len: u32) -> Vec<u64> {
    let Some(bit) = MOVE_POSITION_BIT.with(|m| m.get()) else {
        return drawn;
    };
    LARGEST_DOMAIN.with(|d| d.set(d.get().max(log_len)));
    if bit >= log_len || drawn.is_empty() {
        return drawn;
    }
    MOVED_DRAWS.with(|count| count.set(count.get() + 1));
    drawn.into_iter().map(|p| p ^ (1u64 << bit)).collect()
}

/// Test-only: runs `f` with bit `bit` of every query position the prover draws flipped (p ^ 2^bit, in a domain of more
/// than `bit` bits) and the verifier's untouched: the prover then answers a valid opening at other positions, which the
/// verifier must reject (the vacuity detector cannot see a check that ignores the queried position).
/// The suite runs it for every bit of the largest domain, so a check blind to any one position bit is caught (f5-n1: a
/// single mixed offset caught a check tied to bit 0 in half its draws). Returns `f`'s result, how many draws were
/// moved (none when the backend derives its positions without [`ProverChannelExt::challenge_positions`]) and the
/// largest domain drawn, in bits.
#[cfg(test)]
pub(crate) fn with_prover_position_bit_flipped<T>(bit: u32, f: impl FnOnce() -> T) -> (T, usize, u32) {
    let before = MOVED_DRAWS.with(|count| count.get());
    LARGEST_DOMAIN.with(|d| d.set(0));
    MOVE_POSITION_BIT.with(|m| m.set(Some(bit)));
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    MOVE_POSITION_BIT.with(|m| m.set(None));
    let moved = MOVED_DRAWS.with(|count| count.get()) - before;
    let largest = LARGEST_DOMAIN.with(|d| d.get());
    match out {
        Ok(out) => (out, moved, largest),
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// Test-only: restarts this thread's hint index, so a test sees the detector's offsets from the first.
#[cfg(test)]
pub(crate) fn restart_hint_index() {
    HINT_INDEX.with(|i| i.set(0));
}

/// Test-only: counts `check` if it accepts a mutation of `hint` against `absorbed`: one flipped bit per position of
/// [`mutations`], a byte appended, the last byte removed.
#[cfg(test)]
fn note_vacuous(check: &impl Fn(&[u8], &[u8]) -> bool, absorbed: &[u8], hint: &[u8]) {
    let mut mutated = hint.to_vec();
    let mut vacuous = false;
    for (at, bit) in mutations(hint.len()) {
        mutated[at] ^= bit;
        vacuous |= check(absorbed, &mutated);
        mutated[at] ^= bit;
        if vacuous {
            break;
        }
    }
    vacuous = vacuous || check(absorbed, &[hint, &[0u8]].concat());
    vacuous = vacuous || (!hint.is_empty() && check(absorbed, &hint[..hint.len() - 1]));
    // The absorbed data replaced (every byte complemented, or zeroed): a check that still accepts certifies the hint
    // by itself, for any commitment. A check that reads only part of the data (a root inside an
    // encoding) still rejects these.
    let complemented: Vec<u8> = absorbed.iter().map(|b| !b).collect();
    vacuous = vacuous || check(&complemented, hint);
    vacuous = vacuous || (absorbed.iter().any(|&b| b != 0) && check(&vec![0u8; absorbed.len()], hint));
    if vacuous {
        VACUOUS_CHECKS.with(|count| count.set(count.get() + 1));
    }
}

/// Test-only: the operations on the PCS's transcripts while a test records them (the transcript-prefix vectors), per
/// transcript and in order. Kind 1's prover and verifier run on the worker pool, so the log is process-wide: one
/// recording at a time, and the test picks its own transcripts out of it.
#[cfg(test)]
pub(crate) mod record {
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
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    pub(super) fn push(channel: ChannelId, step: impl FnOnce() -> Step) {
        if ARMED.load(Ordering::SeqCst) {
            let step = step();
            LOG.lock().unwrap_or_else(|e| e.into_inner()).push((channel, step));
        }
    }

    /// Runs `f` while recording. Returns its result and the steps of each transcript that `f`, or anything running
    /// meanwhile, used, in the order the transcripts first appeared.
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
}

/// Records a step on transcript `id` in tests; nothing otherwise.
macro_rules! record {
    ($id:expr, $step:expr) => {
        #[cfg(test)]
        record::push($id, || $step);
    };
}

/// The prover's side.
pub trait ProverChannelExt {
    /// A byte string (a commitment, a Merkle root): absorbed and in the NARG string.
    fn send_bytes(&mut self, bytes: &[u8]) -> Absorbed;
    fn send_k(&mut self, values: &[K]);
    fn send_k2(&mut self, values: &[K2]);
    /// Absorbed and not written: the verifier absorbs the same bytes from its own inputs.
    fn absorb_public(&mut self, bytes: &[u8]) -> Absorbed;
    /// Written to the NARG string, not absorbed, against `against`, which the verifier checks it with (the module
    /// doc's rule). Refused against a token of no data or of another transcript.
    fn hint_bytes(&mut self, against: &Absorbed, bytes: &[u8]) -> PcsResult<()>;
    fn challenge_k(&mut self, m: usize) -> PcsResult<Vec<K>>;
    fn challenge_k2(&mut self, m: usize) -> PcsResult<Vec<K2>>;
    /// t positions in 0..2^log_len.
    fn challenge_positions(&mut self, t: usize, log_len: u32) -> PcsResult<Vec<u64>>;
    /// A proof of work of `bits` bits; nothing for 0.
    fn grind(&mut self, bits: u32) -> PcsResult<()>;
}

/// The verifier's side: every operation is fallible.
pub trait VerifierChannelExt {
    fn recv_bytes(&mut self) -> PcsResult<(Vec<u8>, Absorbed)>;
    fn recv_k(&mut self, n: usize) -> PcsResult<Vec<K>>;
    fn recv_k2(&mut self, n: usize) -> PcsResult<Vec<K2>>;
    fn absorb_public(&mut self, bytes: &[u8]) -> Absorbed;
    /// A hint, read against `against`: the backend's `check(absorbed data, hint)` runs as the hint is read, and a failed
    /// check (or a token of no data, or of another transcript) rejects it and poisons the transcript, so the final EOF
    /// check fails too. `check` must bind the hint to the data: in the crate's tests it must also reject mutations of
    /// the hint it accepts ([`vacuous_checks`]).
    fn recv_hint(&mut self, against: &Absorbed, check: impl Fn(&[u8], &[u8]) -> bool) -> PcsResult<Vec<u8>>;
    fn challenge_k(&mut self, m: usize) -> PcsResult<Vec<K>>;
    fn challenge_k2(&mut self, m: usize) -> PcsResult<Vec<K2>>;
    fn challenge_positions(&mut self, t: usize, log_len: u32) -> PcsResult<Vec<u64>>;
    fn check_grind(&mut self, bits: u32) -> PcsResult<()>;
}

fn k_bytes(value: K) -> [u8; 16] {
    value.to_raw().to_le_bytes()
}

fn pairs(values: Vec<K>) -> Vec<K2> {
    values.chunks_exact(2).map(|pair| K2 { c0: pair[0], c1: pair[1] }).collect()
}

fn positions(values: Vec<K>, log_len: u32) -> PcsResult<Vec<u64>> {
    if log_len > MAX_LOG_POSITIONS {
        return Err(PcsError::NotAdmitted(format!("a query domain of 2^{log_len} positions")));
    }
    let mask = if log_len == 64 { u64::MAX } else { (1u64 << log_len) - 1 };
    Ok(values.into_iter().map(|value| value.to_raw() as u64 & mask).collect())
}

fn squeeze<T: FieldTranscript<K>>(transcript: &mut T, m: usize) -> PcsResult<Vec<K>> {
    if m == 0 {
        return Ok(Vec::new());
    }
    transcript.challenge_vector(m).map_err(|_| PcsError::Reject("challenge"))
}

impl ProverChannelExt for ProverChannel {
    fn send_bytes(&mut self, bytes: &[u8]) -> Absorbed {
        self.0.send(&BytesMsg(bytes));
        record!(self.id(), record::Step::Message { sha: record::sha(bytes), len: bytes.len(), end: self.narg().len() });
        Absorbed::of(bytes, self.id())
    }

    fn send_k(&mut self, values: &[K]) {
        for &value in values {
            self.0.send(&k_bytes(value));
        }
        record!(self.id(), record::Step::Elements { len: 16 * values.len(), end: self.narg().len() });
    }

    fn send_k2(&mut self, values: &[K2]) {
        for value in values {
            self.0.send(&value.to_bytes());
        }
        record!(self.id(), record::Step::Elements { len: 32 * values.len(), end: self.narg().len() });
    }

    fn absorb_public(&mut self, bytes: &[u8]) -> Absorbed {
        self.0.append_bytes(bytes);
        record!(self.id(), record::Step::Absorb(bytes.to_vec()));
        Absorbed::of(bytes, self.id())
    }

    fn hint_bytes(&mut self, against: &Absorbed, bytes: &[u8]) -> PcsResult<()> {
        if !against.authenticates(self.id()) {
            return Err(PcsError::Witness("a hint against no data absorbed on this transcript".into()));
        }
        // The NARG form of a BytesMsg, with nothing absorbed (an empty absorb leaves the sponge unchanged).
        self.0.prover_message_with(&BytesMsg(bytes), |_| [0u8; 0], |message, narg| message.write_narg(narg));
        record!(
            self.id(),
            record::Step::Hint { token: against.data.clone(), sha: record::sha(bytes), len: bytes.len(), end: self.narg().len() }
        );
        Ok(())
    }

    fn challenge_k(&mut self, m: usize) -> PcsResult<Vec<K>> {
        let drawn = squeeze(&mut self.0, m)?;
        record!(self.id(), record::Step::Draw { n: m, first: drawn.first().map_or(0, |k| k.to_raw()) });
        Ok(drawn)
    }

    fn challenge_k2(&mut self, m: usize) -> PcsResult<Vec<K2>> {
        let drawn = squeeze(&mut self.0, 2 * m)?;
        record!(self.id(), record::Step::Draw { n: 2 * m, first: drawn.first().map_or(0, |k| k.to_raw()) });
        Ok(pairs(drawn))
    }

    fn challenge_positions(&mut self, t: usize, log_len: u32) -> PcsResult<Vec<u64>> {
        let drawn = positions(squeeze(&mut self.0, t)?, log_len)?;
        #[cfg(test)]
        let drawn = moved_for_tests(drawn, log_len);
        record!(self.id(), record::Step::Draw { n: t, first: drawn.first().map_or(0, |&p| p as u128) });
        Ok(drawn)
    }

    fn grind(&mut self, bits: u32) -> PcsResult<()> {
        self.0.grind(bits).map_err(|_| PcsError::Witness(format!("a proof of work of {bits} bits")))?;
        record!(self.id(), record::Step::Grind { bits, end: self.narg().len() });
        Ok(())
    }
}

impl VerifierChannelExt for VerifierChannel<'_> {
    fn recv_bytes(&mut self) -> PcsResult<(Vec<u8>, Absorbed)> {
        let BytesMsg(bytes) = self.0.prover_message::<BytesMsg>().map_err(|_| PcsError::Decode("byte string"))?;
        record!(self.id(), record::Step::Message { sha: record::sha(&bytes), len: bytes.len(), end: 0 });
        let absorbed = Absorbed::of(&bytes, self.id());
        Ok((bytes, absorbed))
    }

    fn recv_k(&mut self, n: usize) -> PcsResult<Vec<K>> {
        let read: PcsResult<Vec<K>> = (0..n)
            .map(|_| {
                let bytes = self.0.prover_message::<[u8; 16]>().map_err(|_| PcsError::Decode("field element"))?;
                Ok(K::from_raw(u128::from_le_bytes(bytes)))
            })
            .collect();
        record!(self.id(), record::Step::Elements { len: 16 * n, end: 0 });
        read
    }

    fn recv_k2(&mut self, n: usize) -> PcsResult<Vec<K2>> {
        let read: PcsResult<Vec<K2>> = (0..n)
            .map(|_| {
                let bytes = self.0.prover_message::<[u8; 32]>().map_err(|_| PcsError::Decode("GF(2^256) element"))?;
                Ok(K2::from_bytes(bytes))
            })
            .collect();
        record!(self.id(), record::Step::Elements { len: 32 * n, end: 0 });
        read
    }

    fn absorb_public(&mut self, bytes: &[u8]) -> Absorbed {
        self.0.append_bytes(bytes);
        record!(self.id(), record::Step::Absorb(bytes.to_vec()));
        Absorbed::of(bytes, self.id())
    }

    fn recv_hint(&mut self, against: &Absorbed, check: impl Fn(&[u8], &[u8]) -> bool) -> PcsResult<Vec<u8>> {
        let authenticates = against.authenticates(self.id());
        // The check runs inside the read, so a failure poisons the reader; nothing is absorbed.
        let message = self.0.prover_message_with(
            |reader| {
                let BytesMsg(bytes) = reader.read::<BytesMsg>()?;
                if authenticates && check(against.data(), &bytes) {
                    #[cfg(test)]
                    note_vacuous(&check, against.data(), &bytes);
                    Ok(bytes)
                } else {
                    Err(VerificationError)
                }
            },
            |_| [0u8; 0],
        );
        #[cfg(test)]
        if let Ok(hint) = &message {
            record::push(self.id(), || record::Step::Hint { token: against.data.clone(), sha: record::sha(hint), len: hint.len(), end: 0 });
        }
        message.map_err(|_| PcsError::Reject("hint"))
    }

    fn challenge_k(&mut self, m: usize) -> PcsResult<Vec<K>> {
        let drawn = squeeze(&mut self.0, m)?;
        record!(self.id(), record::Step::Draw { n: m, first: drawn.first().map_or(0, |k| k.to_raw()) });
        Ok(drawn)
    }

    fn challenge_k2(&mut self, m: usize) -> PcsResult<Vec<K2>> {
        let drawn = squeeze(&mut self.0, 2 * m)?;
        record!(self.id(), record::Step::Draw { n: 2 * m, first: drawn.first().map_or(0, |k| k.to_raw()) });
        Ok(pairs(drawn))
    }

    fn challenge_positions(&mut self, t: usize, log_len: u32) -> PcsResult<Vec<u64>> {
        let drawn = positions(squeeze(&mut self.0, t)?, log_len)?;
        record!(self.id(), record::Step::Draw { n: t, first: drawn.first().map_or(0, |&p| p as u128) });
        Ok(drawn)
    }

    fn check_grind(&mut self, bits: u32) -> PcsResult<()> {
        self.0.check_grind(bits).map_err(|_| PcsError::Reject("proof of work"))?;
        record!(self.id(), record::Step::Grind { bits, end: 0 });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::jt;

    fn k(x: u128) -> K {
        K::from_raw(x)
    }

    /// Every operation, in the order a hash backend's opening would use them. Returns the challenges and where the
    /// proof of work's nonce starts in the NARG string.
    fn script(p: &mut ProverChannel) -> (Vec<K>, Vec<K2>, Vec<u64>, usize) {
        p.absorb_public(b"the backend's instance descriptor");
        let root = p.send_bytes(b"root of the first codeword");
        let alpha = p.challenge_k(3).unwrap();
        p.send_k(&[k(1), k(u128::MAX)]);
        let beta = p.challenge_k2(2).unwrap();
        p.send_k2(&[K2 { c0: k(5), c1: k(7) }]);
        let nonce = p.narg().len();
        p.grind(4).unwrap();
        let queries = p.challenge_positions(5, 10).unwrap();
        p.hint_bytes(&root, b"merkle path").unwrap();
        p.hint_bytes(&root, b"").unwrap();
        (alpha, beta, queries, nonce)
    }

    /// What [`replay`] reads: the challenges and the hints.
    type Replayed = (Vec<K>, Vec<K2>, Vec<u64>, Vec<Vec<u8>>);

    /// The verifier's replay of [`script`].
    fn replay(narg: &[u8]) -> PcsResult<Replayed> {
        let mut v = jt::verifier(b"channel test", narg);
        v.absorb_public(b"the backend's instance descriptor");
        let (root, against) = v.recv_bytes()?;
        if root != b"root of the first codeword" {
            return Err(PcsError::Reject("root"));
        }
        let alpha = v.challenge_k(3)?;
        if v.recv_k(2)? != vec![k(1), k(u128::MAX)] {
            return Err(PcsError::Reject("K message"));
        }
        let beta = v.challenge_k2(2)?;
        if v.recv_k2(1)? != vec![K2 { c0: k(5), c1: k(7) }] {
            return Err(PcsError::Reject("K2 message"));
        }
        v.check_grind(4)?;
        let queries = v.challenge_positions(5, 10)?;
        // A stand-in check against the absorbed root (a backend checks a path and its leaves against it).
        let check = |root: &[u8], hint: &[u8]| root == b"root of the first codeword" && (hint == b"merkle path" || hint.is_empty());
        let hints = vec![v.recv_hint(&against, check)?, v.recv_hint(&against, check)?];
        v.finish().map_err(|_| PcsError::Decode("trailing bytes"))?;
        Ok((alpha, beta, queries, hints))
    }

    #[test]
    fn the_verifier_replays_the_prover() {
        let mut p = jt::prover(b"channel test");
        let (alpha, beta, queries, _) = script(&mut p);
        let (a, b, q, hints) = replay(p.narg()).unwrap();
        assert_eq!((a, b, q.clone()), (alpha, beta, queries));
        assert!(q.iter().all(|&q| q < 1 << 10));
        assert_eq!(hints, vec![b"merkle path".to_vec(), Vec::new()]);
        // The public message binds: another descriptor on the verifier's side changes every challenge.
        let mut v = jt::verifier(b"channel test", p.narg());
        v.absorb_public(b"another descriptor");
        v.recv_bytes().unwrap();
        assert_ne!(v.challenge_k(3).unwrap(), a_for(b"the backend's instance descriptor"));
    }

    fn a_for(descriptor: &[u8]) -> Vec<K> {
        let mut p = jt::prover(b"channel test");
        p.absorb_public(descriptor);
        p.send_bytes(b"root of the first codeword");
        p.challenge_k(3).unwrap()
    }

    /// K2 challenges are K challenge vectors of twice the length, paired; positions are the low bits of K challenges.
    #[test]
    fn squeezes_are_k_challenge_vectors() {
        let (mut a, mut b) = (jt::prover(b"squeeze"), jt::prover(b"squeeze"));
        let pairs = a.challenge_k2(3).unwrap();
        let flat = b.challenge_k(6).unwrap();
        assert_eq!(pairs, (0..3).map(|i| K2 { c0: flat[2 * i], c1: flat[2 * i + 1] }).collect::<Vec<_>>());
        let (mut a, mut b) = (jt::prover(b"positions"), jt::prover(b"positions"));
        let low = a.challenge_positions(4, 12).unwrap();
        let full = b.challenge_k(4).unwrap();
        assert_eq!(low, full.iter().map(|x| x.to_raw() as u64 & 0xfff).collect::<Vec<_>>());
        assert!(a.challenge_positions(1, 65).is_err());
        assert_eq!(K2::from_bytes(K2 { c0: k(3), c1: k(1 << 127) }.to_bytes()), K2 { c0: k(3), c1: k(1 << 127) });
    }

    /// A hint changes no challenge, before or after a squeeze, whatever its content; a message does.
    #[test]
    fn hints_are_not_absorbed() {
        let run = |hint: Option<&[u8]>, send: bool| {
            let mut p = jt::prover(b"hint");
            let root = p.send_bytes(b"root");
            let a = p.challenge_k(2).unwrap();
            match (hint, send) {
                (Some(bytes), false) => p.hint_bytes(&root, bytes).unwrap(),
                (Some(bytes), true) => {
                    p.send_bytes(bytes);
                }
                (None, _) => {}
            }
            let b = p.challenge_k(3).unwrap();
            (a, b, p.narg().to_vec())
        };
        let (a0, b0, _) = run(None, false);
        let (a1, b1, hinted) = run(Some(b"a Merkle path".as_slice()), false);
        let (a2, b2, _) = run(Some(b"another path, longer than the first".as_slice()), false);
        let (_, b3, sent) = run(Some(b"a Merkle path".as_slice()), true);
        assert_eq!((&a0, &b0), (&a1, &b1));
        assert_eq!((&a0, &b0), (&a2, &b2));
        assert_ne!(b3, b0);
        // The hint is in the NARG string, in BytesMsg's NARG form, and the verifier replays it.
        assert_eq!(hinted, sent);
        let mut v = jt::verifier(b"hint", &hinted);
        let (_, root) = v.recv_bytes().unwrap();
        v.challenge_k(2).unwrap();
        assert_eq!(v.recv_hint(&root, |root, hint| root == b"root" && hint == b"a Merkle path").unwrap(), b"a Merkle path");
        assert_eq!(v.challenge_k(3).unwrap(), b1);
        v.finish().unwrap();
    }

    /// Truncated, extended or tampered NARG strings and failed proofs of work are errors, never panics, and leave
    /// the final EOF check failing.
    #[test]
    fn malformed_input_is_an_error() {
        let mut p = jt::prover(b"channel test");
        let (_, _, _, nonce) = script(&mut p);
        let narg = p.narg().to_vec();
        assert!(replay(&narg).is_ok());
        for cut in [0, 1, 8, narg.len() / 2, narg.len() - 1] {
            assert!(replay(&narg[..cut]).is_err(), "truncated at {cut}");
        }
        let mut longer = narg.clone();
        longer.push(0);
        assert!(replay(&longer).is_err());
        // A huge length prefix of the first message.
        let mut huge = narg.clone();
        huge[7] = 0xff;
        assert!(replay(&huge).is_err());
        // A failed proof of work: the nonce (LEB128) made one smaller, which fails because the prover sends the least
        // passing nonce, or one larger if its low byte is zero.
        let mut bad = narg.clone();
        if bad[nonce] & 0x7f != 0 {
            bad[nonce] -= 1;
        } else {
            bad[nonce] += 1;
        }
        assert!(replay(&bad).is_err());
        // A verifier that reads past a failure stays failed.
        let mut v = jt::verifier(b"channel test", &narg[..4]);
        assert!(v.recv_bytes().is_err());
        assert!(v.recv_hint(&Absorbed::forged_for_tests(b"x"), |_, _| true).is_err());
        assert!(v.finish().is_err());
    }

    /// A token carries what was absorbed and is minted only by that absorption; a token of no data authenticates no
    /// hint, on either side; a hint whose check against the token's data fails is rejected and poisons the
    /// transcript; and a hint against a forged token (tests only) is counted.
    #[test]
    fn hints_need_absorbed_data_and_pass_their_check() {
        let mut p = jt::prover(b"tokens");
        let root = p.send_bytes(b"a root");
        assert_eq!(root.data(), b"a root");
        assert_eq!(p.absorb_public(b"public").data(), b"public");
        let nothing = p.send_bytes(&[]);
        assert!(p.hint_bytes(&nothing, b"a path").is_err(), "a token of no data authenticates nothing");
        p.hint_bytes(&root, b"a path").unwrap();
        let narg = p.narg().to_vec();

        let read = |check: fn(&[u8], &[u8]) -> bool| {
            let mut v = jt::verifier(b"tokens", &narg);
            let (_, root) = v.recv_bytes().unwrap();
            v.absorb_public(b"public");
            let (_, nothing) = v.recv_bytes().unwrap();
            assert!(nothing.data().is_empty());
            let hint = v.recv_hint(&root, check);
            (hint, v.finish())
        };
        let (hint, end) = read(|root, hint| root == b"a root" && hint == b"a path");
        assert_eq!(hint.unwrap(), b"a path");
        end.unwrap();
        let (hint, end) = read(|root, _| root == b"another root");
        assert!(hint.is_err() && end.is_err(), "a failed check rejects and poisons");

        let mut v = jt::verifier(b"tokens", &narg);
        v.recv_bytes().unwrap();
        v.absorb_public(b"public");
        let (_, nothing) = v.recv_bytes().unwrap();
        assert!(v.recv_hint(&nothing, |_, _| true).is_err(), "no data, no hint");
        assert!(v.finish().is_err());

        let before = forged_hints();
        let mut p = jt::prover(b"forged");
        p.hint_bytes(&Absorbed::forged_for_tests(b"never absorbed"), b"x").unwrap();
        assert_eq!(forged_hints(), before + 1);
    }

    /// A token minted on one transcript (a scratch one, or another proof's) authenticates no hint on
    /// another, on either side, even for the same data and statement; the reading transcript is poisoned.
    #[test]
    fn a_token_from_another_transcript_is_rejected() {
        let mut scratch = jt::prover(b"same statement");
        let foreign = scratch.send_bytes(b"a root");
        let mut p = jt::prover(b"same statement");
        let root = p.send_bytes(b"a root");
        assert!(p.hint_bytes(&foreign, b"a path").is_err(), "a scratch transcript's token");
        p.hint_bytes(&root, b"a path").unwrap();
        let narg = p.narg().to_vec();

        let bound = |root: &[u8], hint: &[u8]| root == b"a root" && hint == b"a path";
        let mut v = jt::verifier(b"same statement", &narg);
        let (_, root) = v.recv_bytes().unwrap();
        assert!(v.recv_hint(&root, bound).is_ok());
        v.finish().unwrap();

        let mut other = jt::verifier(b"same statement", &narg);
        let (_, foreign) = other.recv_bytes().unwrap();
        let mut v = jt::verifier(b"same statement", &narg);
        v.recv_bytes().unwrap();
        assert!(v.recv_hint(&foreign, bound).is_err(), "another verifier transcript's token");
        assert!(v.finish().is_err(), "the rejection poisons the transcript");
        assert_ne!(jt::prover(b"x").id(), jt::prover(b"x").id());
    }

    /// A token's binding to its transcript holds unless code replaces a channel's
    /// transcript state (`ch.0`), which Akita's opening needs mutably, so the type cannot forbid it. This scan is a
    /// tripwire, not a proof: no code line under src/pcs/ calls `std::mem`'s swap, replace or take, imports from
    /// `mem::{..}` (a renamed `swap`) or renames `mem` or `ptr` (`use std::mem as ..`, f4-n3, f5-n2), uses `ptr::` at all, or
    /// assigns any `.0` (whatever the receiver, spaces or none),
    /// except the one allowed cursor below; a macro, an alias receiver or a generic helper can still hide a swap, and
    /// the per-backend review's checklist covers those. (The patterns are assembled here so this test's own text does
    /// not match them; comment lines are not scanned.)
    #[test]
    fn no_backend_replaces_a_channels_transcript_state() {
        fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    sources(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        /// Whether `line` assigns a tuple field `.0` (`x.0 = …`, `x.0=…`), not compares it (`==`).
        fn assigns_a_field_zero(line: &str) -> bool {
            let bytes = line.as_bytes();
            line.match_indices(&format!(".{}", 0)).any(|(at, _)| {
                let before = at.checked_sub(1).map(|i| bytes[i]);
                let receiver = before.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b')' || b == b']');
                let rest = line[at + 2..].trim_start();
                receiver && rest.starts_with('=') && !rest.starts_with("==")
            })
        }
        let mem = "mem";
        let banned: Vec<String> = ["swap", "replace", "take", "{"]
            .iter()
            .map(|f| format!("{mem}::{f}"))
            .chain([format!("{}::", "ptr"), format!("{mem} as "), format!("{} as ", "ptr")])
            .collect();
        // The one `.0` assignment allowed: akita.rs's cursor over a verifier setup artifact, not a channel.
        let allowed = [("akita.rs", format!("self.{} = tail;", 0))];
        let mut files = Vec::new();
        sources(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/pcs"), &mut files);
        assert!(files.len() >= 6, "the PCS sources");
        for file in files {
            let name = file.file_name().unwrap().to_string_lossy().into_owned();
            for (n, line) in std::fs::read_to_string(&file).unwrap().lines().enumerate() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for pattern in &banned {
                    assert!(!line.contains(pattern.as_str()), "{}:{}: `{pattern}`: {line}", file.display(), n + 1);
                }
                let allowed = allowed.iter().any(|(f, text)| name == *f && line.trim() == text);
                assert!(allowed || !assigns_a_field_zero(line), "{}:{}: assigns a `.0`: {line}", file.display(), n + 1);
            }
        }
        let z = 0;
        for probe in [format!("ch.{z} = other"), format!("ch.{z}=other"), format!("(*c).{z} = x"), format!("v[1].{z} = y")] {
            assert!(assigns_a_field_zero(&probe), "{probe}");
        }
        for probe in ["ch.0 == other", "let a = 1.0;", "x.0 <= y", "self.0.send(m)"] {
            assert!(!assigns_a_field_zero(probe), "{probe}");
        }
    }

    /// A 160-byte "Merkle path" (a leaf and four 32-byte siblings), as in the path probe below.
    fn path() -> Vec<u8> {
        (0..160u32).map(|i| (i * 7 + 3) as u8).collect()
    }

    /// Reads `hint` with `check` and returns how many vacuous checks the detector counted.
    fn flagged(hint: &[u8], check: fn(&[u8], &[u8]) -> bool) -> usize {
        let mut p = jt::prover(b"detector");
        let root = p.send_bytes(b"a root");
        p.hint_bytes(&root, hint).unwrap();
        let narg = p.narg().to_vec();
        let before = vacuous_checks();
        let mut v = jt::verifier(b"detector", &narg);
        let (_, root) = v.recv_bytes().unwrap();
        v.recv_hint(&root, check).unwrap();
        v.finish().unwrap();
        vacuous_checks() - before
    }

    /// The path probe, now flagged: a check of the path that skips two siblings (s0 and s2), or one that
    /// ignores the low bit of every byte, accepts a tampered path, and the detector (every byte, rotating bit lanes)
    /// counts each at every hint, where J1-f2's five fixed mutations missed them. A check that ignores one bit of one
    /// column (bit 7 of every 32nd byte) is counted by the hints whose offset lands on it. A check of the whole path is
    /// never counted.
    #[test]
    fn a_check_that_skips_part_of_a_hint_is_flagged() {
        // Each check reads the root, so only the part of the hint it skips can make it vacuous.
        let skips_two_siblings = |root: &[u8], hint: &[u8]| {
            let p = path();
            let kept = |r: std::ops::Range<usize>| hint[r.clone()] == p[r];
            root == b"a root" && hint.len() == 160 && kept(0..32) && kept(64..96) && kept(128..160)
        };
        let ignores_low_bits = |root: &[u8], hint: &[u8]| {
            root == b"a root" && hint.len() == 160 && hint.iter().zip(&path()).all(|(a, b)| a >> 1 == b >> 1)
        };
        let ignores_top_bit_of_one_column = |root: &[u8], hint: &[u8]| {
            let mask = |i: usize| if i % 32 == 9 { 0x7f } else { 0xff };
            root == b"a root"
                && hint.len() == 160
                && hint.iter().zip(&path()).enumerate().all(|(i, (a, b))| a & mask(i) == b & mask(i))
        };
        let whole = |root: &[u8], hint: &[u8]| root == b"a root" && hint == path();
        let mut tampered = path();
        tampered[40] ^= 0xff; // inside s0
        assert!(skips_two_siblings(b"a root", &tampered), "the probe's check accepts a tampered sibling");
        restart_hint_index();
        for _ in 0..8 {
            assert_eq!(flagged(&path(), skips_two_siblings), 1, "skips two siblings");
            assert_eq!(flagged(&path(), ignores_low_bits), 1, "ignores the low bit of every byte");
            assert_eq!(flagged(&path(), whole), 0, "a check of the whole path");
        }
        let column: usize = (0..64).map(|_| flagged(&path(), ignores_top_bit_of_one_column)).sum();
        assert!((1..64).contains(&column), "ignores bit 7 of one column: flagged by some of 64 hints, {column}");
    }

    /// The interleaving probe: two hint kinds read interleaved (A, B, A, B, ...), A's check ignoring one bit of its
    /// first byte. With an offset that counted hints, A saw offsets of one parity and half the bits were never flagged;
    /// with the offset mixed from the index, every one of the 8 bits is flagged within 32 A hints.
    #[test]
    fn interleaved_hint_kinds_do_not_alias_onto_some_lanes() {
        let hint_a: Vec<u8> = (0..64).collect();
        let hint_b: Vec<u8> = (100..196).collect();
        for bit in 0..8u8 {
            let mut p = jt::prover(b"interleaved");
            let root = p.send_bytes(b"a root");
            for _ in 0..32 {
                p.hint_bytes(&root, &hint_a).unwrap();
                p.hint_bytes(&root, &hint_b).unwrap();
            }
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"interleaved", &narg);
            let (_, root) = v.recv_bytes().unwrap();
            let ignores_bit = |root: &[u8], hint: &[u8]| {
                root == b"a root" && hint.len() == 64 && hint[0] & !(1 << bit) == 0 && hint[1..] == hint_a[1..]
            };
            let exact_b = |root: &[u8], hint: &[u8]| root == b"a root" && hint == hint_b;
            restart_hint_index();
            let mut on_a = 0;
            for _ in 0..32 {
                let before = vacuous_checks();
                v.recv_hint(&root, ignores_bit).unwrap();
                on_a += vacuous_checks() - before;
                let before = vacuous_checks();
                v.recv_hint(&root, exact_b).unwrap();
                assert_eq!(vacuous_checks(), before, "B's check binds its hint");
            }
            v.finish().unwrap();
            assert!(on_a >= 1, "A ignores bit {bit} of byte 0, interleaved with B: never flagged in 32 A hints");
        }
    }

    /// The detector's positions: every byte of a hint of at most EVERY_BYTE_UP_TO bytes with one bit each, every lane
    /// over any 8 consecutive bytes, and every bit of every byte over 64 hints; for a longer hint at least
    /// SAMPLED_POSITIONS positions, its first and last byte included, moving from one hint to the next.
    #[test]
    fn the_detector_covers_every_byte_or_a_moving_sample() {
        restart_hint_index();
        let mut bits = vec![0u8; EVERY_BYTE_UP_TO];
        for _ in 0..64 {
            let all = mutations(EVERY_BYTE_UP_TO);
            assert_eq!(all.len(), EVERY_BYTE_UP_TO);
            assert!(all.iter().enumerate().all(|(i, &(at, bit))| at == i && bit.count_ones() == 1));
            let lanes = |w: &[(usize, u8)]| w.iter().fold(0u8, |acc, &(_, bit)| acc | bit);
            assert!(all.windows(8).all(|w| lanes(w) == 0xff), "every lane over 8 consecutive bytes");
            for (at, bit) in all {
                bits[at] |= bit;
            }
        }
        assert!(bits.iter().all(|&b| b == 0xff), "every bit of every byte over 64 hints");
        let long = 1 << 16;
        let first = mutations(long);
        let second = mutations(long);
        assert!(first.len() > SAMPLED_POSITIONS && first.iter().all(|&(at, _)| at < long));
        assert!(first.iter().any(|&(at, _)| at == 0) && first.iter().any(|&(at, _)| at == long - 1));
        assert_ne!(first, second, "successive long hints are sampled at other positions");
        let lanes: std::collections::BTreeSet<u8> = first.iter().map(|&(_, bit)| bit).collect();
        assert_eq!(lanes.len(), 8, "every bit lane");
    }

    /// The type cannot stop a vacuous check, so the crate's tests flag one: a check that also accepts
    /// a mutation of the hint it accepted (a flipped bit, a byte more or less) is counted, and the conformance suite
    /// fails a backend that reads a hint with one. A check that binds the hint is not counted.
    #[test]
    fn a_vacuous_check_is_flagged() {
        let mut p = jt::prover(b"vacuous");
        let root = p.send_bytes(b"a root");
        p.hint_bytes(&root, b"a path").unwrap();
        p.hint_bytes(&root, b"").unwrap();
        let narg = p.narg().to_vec();
        let read = |check: fn(&[u8], &[u8]) -> bool| {
            let before = vacuous_checks();
            let mut v = jt::verifier(b"vacuous", &narg);
            let (_, root) = v.recv_bytes().unwrap();
            v.recv_hint(&root, check).unwrap();
            v.recv_hint(&root, check).unwrap();
            v.finish().unwrap();
            vacuous_checks() - before
        };
        assert_eq!(read(|root, hint| root == b"a root" && (hint == b"a path" || hint.is_empty())), 0);
        assert_eq!(read(|_, _| true), 2, "accepts anything");
        assert_eq!(read(|root, _| root == b"a root"), 2, "checks the token, not the hint");
        assert_eq!(read(|root, hint| root == b"a root" && hint.len() < 64), 2, "checks only a length");
        // A hint that certifies itself, whatever the commitment (it ignores the absorbed data), is
        // flagged too, though every mutation of the hint fails it.
        assert_eq!(read(|_, hint| hint == b"a path" || hint.is_empty()), 2, "ignores the absorbed data");
        // A check that reads only part of the absorbed data (here its first byte) is not flagged for that.
        assert_eq!(read(|root, hint| root.first() == Some(&b'a') && (hint == b"a path" || hint.is_empty())), 0);
    }
}
