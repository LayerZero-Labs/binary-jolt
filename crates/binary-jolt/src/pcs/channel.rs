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
