//! Flock's `Challenger` on binary-jolt's transcript, driven by the slot's [`schedule`](super::schedule).
//!
//! - [`ProverChallenger`]: Flock's prover calls it; each call must be the schedule's next op, and is performed on the
//!   J1 channel (public absorb, message, squeeze or grind). A call off the schedule is a bug and panics (the opening
//!   catches it and refuses to prove).
//! - [`replay`] (verifier, phase 1): walks the schedule on the channel alone, reading every message, drawing every
//!   challenge and checking every proof of work, and records what it read and drew.
//! - [`ReplayChallenger`] (verifier, phase 2): Flock's verifier calls it against the records; each call must be the
//!   schedule's next op, each observed value must equal what phase 1 absorbed, and each challenge is the recorded one.
//!   Any disagreement fails the verification; nothing here panics.
//!
//! Public absorbs are domain-tagged: a label, the slot's cap and an F1 answer can never collide.

use super::schedule::{MsgKind, Op, Public, SiteKey};
use crate::pcs::channel::{Absorbed, ProverChannelExt, VerifierChannelExt};
use crate::pcs::{PcsError, PcsResult, ProverChannel, VerifierChannel};
use crate::protocol::K;
use flock_core::challenger::Challenger;
use flock_core::field::F128;
use flock_core::merkle::Hash;

const TAG_LABEL: u8 = 1;
const TAG_CAP: u8 = 2;
const TAG_PACKED: u8 = 3;

pub fn to_flock(x: K) -> F128 {
    let raw = x.to_raw();
    F128 { lo: raw as u64, hi: (raw >> 64) as u64 }
}

pub fn from_flock(x: F128) -> K {
    K::from_raw(x.lo as u128 | ((x.hi as u128) << 64))
}

fn tagged(tag: u8, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + bytes.len());
    out.push(tag);
    out.extend_from_slice(bytes);
    out
}

fn f128_bytes(values: &[F128]) -> Vec<u8> {
    values.iter().flat_map(|v| from_flock(*v).to_raw().to_le_bytes()).collect()
}

/// What both sides hold for a slot's public absorbs.
pub struct PublicValues<'a> {
    pub cap: &'a [Hash],
    pub packed: &'a [F128],
}

impl PublicValues<'_> {
    fn bytes(&self, public: Public) -> Option<Vec<u8>> {
        Some(match public {
            Public::Label(label) => tagged(TAG_LABEL, label),
            Public::InitialCap => tagged(TAG_CAP, self.cap.as_flattened()),
            Public::PackedValue(k) => tagged(TAG_PACKED, &f128_bytes(&[*self.packed.get(k)?])),
        })
    }
}

/// The prover's side. `caps[level]` is the absorbed token of recursive level `level`'s cap (for its opening hint).
pub struct ProverChallenger<'a, 'b> {
    pub ch: &'a mut ProverChannel,
    ops: &'b [Op],
    public: PublicValues<'b>,
    pos: usize,
    pub caps: Vec<(usize, Absorbed)>,
    /// Every squeeze's site, in order (tests: the live draws against the site table).
    pub drawn: Vec<SiteKey>,
    /// Tests only ([`Self::tampering`]): the op whose message is altered before it is sent.
    tamper: Option<usize>,
    /// The first public value Flock observed other than the held one ([`Self::failure`]).
    failure: Option<String>,
}

impl<'a, 'b> ProverChallenger<'a, 'b> {
    pub fn new(ch: &'a mut ProverChannel, ops: &'b [Op], public: PublicValues<'b>) -> Self {
        ProverChallenger { ch, ops, public, pos: 0, caps: Vec::new(), drawn: Vec::new(), tamper: None, failure: None }
    }

    /// The first public value Flock observed other than the one held (its prover data not the commitment's, e.g. a
    /// precommitment paired with another commit's data): the opening returns it as an error, never a panic.
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// The recursive levels' cap tokens, consuming the challenger (and its borrow of the channel) once Flock's prover
    /// has returned.
    pub fn into_caps(self) -> Vec<(usize, Absorbed)> {
        self.caps
    }

    /// Tests: alter the message of op `at` (its first value's low bit, or a cap's first byte) before it is sent and
    /// absorbed, then go on honestly from the altered transcript (tamper-and-continue). A message some check reads
    /// makes the proof fail; one no check reads is caught by the verifier accepting.
    #[cfg(test)]
    pub fn tampering(mut self, at: Option<usize>) -> Self {
        self.tamper = at;
        self
    }

    /// The message of the op just taken, as sent: altered when it is the tampered one.
    fn sent(&self, mut values: Vec<K>) -> Vec<K> {
        if self.tamper == Some(self.pos - 1) {
            values[0] = K::from_raw(values[0].to_raw() ^ 1);
        }
        values
    }

    fn next(&mut self, call: &str) -> Op {
        let op = *self.ops.get(self.pos).unwrap_or_else(|| panic!("flock schedule: {call} past the end"));
        self.pos += 1;
        op
    }

    /// Whether Flock made exactly the scheduled calls.
    pub fn finished(&self) -> bool {
        self.pos == self.ops.len()
    }

    /// A public value: absorbed when it is the held one. Otherwise the difference is recorded ([`Self::failure`]) and
    /// the held value absorbed, so the schedule goes on and the opening returns an error instead of a panic.
    fn public(&mut self, public: Public, bytes: &[u8]) {
        match self.public.bytes(public) {
            Some(expected) if expected == bytes => {
                self.ch.absorb_public(&expected);
            }
            held => {
                self.failure.get_or_insert_with(|| format!("public value {public:?} differs from the held one"));
                self.ch.absorb_public(held.as_deref().unwrap_or(bytes));
            }
        }
    }

    fn squeeze(&mut self, n: usize, call: &str) -> Vec<F128> {
        match self.next(call) {
            Op::Squeeze { n: m, site, .. } if m == n => {
                self.drawn.push(site);
                self.ch.challenge_k(n).expect("a challenge").into_iter().map(to_flock).collect()
            }
            op => panic!("flock schedule: {call} of {n} at op {} ({op:?})", self.pos - 1),
        }
    }
}

impl Challenger for ProverChallenger<'_, '_> {
    fn observe_label(&mut self, label: &[u8]) {
        match self.next("observe_label") {
            Op::Public(public @ Public::Label(_)) => self.public(public, &tagged(TAG_LABEL, label)),
            op => panic!("flock schedule: label {:?} at {op:?}", String::from_utf8_lossy(label)),
        }
    }

    fn observe_f128(&mut self, value: F128) {
        match self.next("observe_f128") {
            Op::Message { len: 1, kind } if kind != MsgKind::ShatV => {
                let sent = self.sent(vec![from_flock(value)]);
                self.ch.send_k(&sent)
            }
            // The target: derived on both sides, not sent.
            Op::Derived { len: 1 } => {}
            Op::Public(public @ Public::PackedValue(_)) => self.public(public, &tagged(TAG_PACKED, &f128_bytes(&[value]))),
            op => panic!("flock schedule: a scalar at {op:?}"),
        }
    }

    fn observe_f128_slice(&mut self, values: &[F128]) {
        match self.next("observe_f128_slice") {
            Op::Message { len, kind } if len == values.len() && !matches!(kind, MsgKind::Cap { .. }) => {
                let sent = self.sent(values.iter().map(|&v| from_flock(v)).collect());
                self.ch.send_k(&sent)
            }
            // Flock review m5: neither sent nor absorbed.
            Op::Unsent { len } if len == values.len() => {}
            Op::Derived { len } if len == values.len() => {}
            op => panic!("flock schedule: a slice of {} at {op:?}", values.len()),
        }
    }

    fn observe_bytes(&mut self, bytes: &[u8]) {
        match self.next("observe_bytes") {
            Op::Public(Public::InitialCap) => self.public(Public::InitialCap, &tagged(TAG_CAP, bytes)),
            Op::Message { kind: MsgKind::Cap { level }, len } if len == bytes.len() => {
                let mut sent = bytes.to_vec();
                if self.tamper == Some(self.pos - 1) {
                    sent[0] ^= 1;
                }
                let token = self.ch.send_bytes(&sent);
                self.caps.push((level, token));
            }
            op => panic!("flock schedule: {} bytes at {op:?}", bytes.len()),
        }
    }

    fn sample_f128(&mut self) -> F128 {
        self.squeeze(1, "sample_f128")[0]
    }

    fn sample_f128_vec(&mut self, n: usize) -> Vec<F128> {
        self.squeeze(n, "sample_f128_vec")
    }

    fn grind_pow(&mut self, bits: u32) -> u64 {
        match self.next("grind_pow") {
            Op::Grind { bits: b } if b == bits && bits > 0 => {
                self.ch.grind(bits).expect("a proof of work");
                0
            }
            op => panic!("flock schedule: a {bits}-bit grind at {op:?}"),
        }
    }

    fn verify_pow(&mut self, _nonce: u64, _bits: u32) -> bool {
        panic!("flock schedule: the prover does not verify proofs of work")
    }

    fn fork_from_seed(&self, _seed: [F128; 2], _label: &'static [u8]) -> Self {
        panic!("flock schedule: the mixed opening never forks its transcript")
    }
}

/// What phase 1 read or drew for one op.
pub enum Record {
    Public,
    Values(Vec<F128>),
    Bytes(Vec<u8>, Absorbed),
    Drawn(Vec<F128>),
    Grind,
}

impl std::fmt::Debug for Record {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Record::Public => write!(f, "Public"),
            Record::Values(v) => write!(f, "Values({v:?})"),
            Record::Bytes(b, _) => write!(f, "Bytes({} bytes, token)", b.len()),
            Record::Drawn(v) => write!(f, "Drawn({v:?})"),
            Record::Grind => write!(f, "Grind"),
        }
    }
}

/// Phase 1 (verifier): the schedule on the channel alone.
pub fn replay(ch: &mut VerifierChannel<'_>, ops: &[Op], public: &PublicValues<'_>) -> PcsResult<Vec<Record>> {
    let mut records = Vec::with_capacity(ops.len());
    for op in ops {
        records.push(match *op {
            Op::Public(p) => {
                ch.absorb_public(&public.bytes(p).ok_or(PcsError::Reject("a public value the verifier does not hold"))?);
                Record::Public
            }
            Op::Message { kind: MsgKind::Cap { .. }, len } => {
                let (bytes, token) = ch.recv_bytes()?;
                if bytes.len() != len {
                    return Err(PcsError::Decode("a recursive cap of the wrong length"));
                }
                Record::Bytes(bytes, token)
            }
            Op::Message { len, .. } => Record::Values(ch.recv_k(len)?.into_iter().map(to_flock).collect()),
            // Not in the NARG string: the zeros Flock's verifier reads in its place (it checks nothing about them).
            Op::Unsent { len } => Record::Values(vec![F128::ZERO; len]),
            Op::Derived { .. } => Record::Public,
            Op::Squeeze { n, .. } => Record::Drawn(ch.challenge_k(n)?.into_iter().map(to_flock).collect()),
            Op::Grind { bits: 0 } => return Err(PcsError::Reject("a zero-bit proof of work in the schedule")),
            Op::Grind { bits } => {
                ch.check_grind(bits)?;
                Record::Grind
            }
        });
    }
    Ok(records)
}

/// Phase 2 (verifier): Flock's verifier against phase 1's records.
pub struct ReplayChallenger<'a> {
    ops: &'a [Op],
    records: &'a [Record],
    public: PublicValues<'a>,
    pos: usize,
    pub failed: Option<String>,
}

impl<'a> ReplayChallenger<'a> {
    pub fn new(ops: &'a [Op], records: &'a [Record], public: PublicValues<'a>) -> Self {
        ReplayChallenger { ops, records, public, pos: 0, failed: None }
    }

    /// Every scheduled op was replayed, and every call agreed.
    pub fn consistent(&self) -> PcsResult<()> {
        match &self.failed {
            Some(_) => Err(PcsError::Reject("the opening does not follow its transcript")),
            None if self.pos != self.ops.len() => Err(PcsError::Reject("the opening stopped before its transcript's end")),
            None => Ok(()),
        }
    }

    fn fail(&mut self, why: String) {
        if self.failed.is_none() {
            self.failed = Some(why);
        }
    }

    fn next(&mut self) -> Option<(Op, &'a Record)> {
        let at = self.pos;
        self.pos += 1;
        Some((*self.ops.get(at)?, self.records.get(at)?))
    }

    fn public_eq(&mut self, public: Public, bytes: Vec<u8>) {
        if self.public.bytes(public).as_ref() != Some(&bytes) {
            self.fail(format!("public value {public:?}"));
        }
    }

    fn drawn(&mut self, n: usize) -> Vec<F128> {
        match self.next() {
            Some((Op::Squeeze { n: m, .. }, Record::Drawn(values))) if m == n => values.clone(),
            _ => {
                self.fail(format!("a squeeze of {n}"));
                vec![F128::ZERO; n]
            }
        }
    }
}

impl Challenger for ReplayChallenger<'_> {
    fn observe_label(&mut self, label: &[u8]) {
        match self.next() {
            Some((Op::Public(public @ Public::Label(_)), _)) => self.public_eq(public, tagged(TAG_LABEL, label)),
            _ => self.fail("a label".into()),
        }
    }

    fn observe_f128(&mut self, value: F128) {
        match self.next() {
            Some((Op::Message { len: 1, .. }, Record::Values(values))) => {
                if values.as_slice() != [value] {
                    self.fail("a scalar message".into());
                }
            }
            Some((Op::Public(public @ Public::PackedValue(_)), _)) => {
                self.public_eq(public, tagged(TAG_PACKED, &f128_bytes(&[value])))
            }
            // The target Flock's verifier computes itself: its own value, nothing to compare.
            Some((Op::Derived { len: 1 }, Record::Public)) => {}
            _ => self.fail("a scalar".into()),
        }
    }

    fn observe_f128_slice(&mut self, values: &[F128]) {
        match self.next() {
            Some((Op::Message { len, .. } | Op::Unsent { len }, Record::Values(recorded))) if len == values.len() => {
                if recorded.as_slice() != values {
                    self.fail("a slice message".into());
                }
            }
            _ => self.fail("a slice".into()),
        }
    }

    fn observe_bytes(&mut self, bytes: &[u8]) {
        match self.next() {
            Some((Op::Public(Public::InitialCap), _)) => self.public_eq(Public::InitialCap, tagged(TAG_CAP, bytes)),
            Some((Op::Message { kind: MsgKind::Cap { .. }, .. }, Record::Bytes(recorded, _))) => {
                if recorded.as_slice() != bytes {
                    self.fail("a cap message".into());
                }
            }
            _ => self.fail("bytes".into()),
        }
    }

    fn sample_f128(&mut self) -> F128 {
        self.drawn(1)[0]
    }

    fn sample_f128_vec(&mut self, n: usize) -> Vec<F128> {
        self.drawn(n)
    }

    fn grind_pow(&mut self, _bits: u32) -> u64 {
        self.fail("the verifier does not grind".into());
        0
    }

    /// Phase 1 checked the proof of work on the transcript; Flock's proof object carries no nonce (it is 0).
    fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        let ok = matches!(self.next(), Some((Op::Grind { bits: b }, Record::Grind)) if b == bits) && nonce == 0;
        if !ok {
            self.fail(format!("a {bits}-bit proof of work"));
        }
        ok
    }

    fn fork_from_seed(&self, _seed: [F128; 2], _label: &'static [u8]) -> Self {
        panic!("flock schedule: the mixed opening never forks its transcript")
    }
}
