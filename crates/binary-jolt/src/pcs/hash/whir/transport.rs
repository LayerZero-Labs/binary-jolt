//! Plonky3's challenger traits on binary-jolt's transcript (J1 channel), and the opening's transport.
//!
//! **Prover ([`LiveProver`]).** Plonky3's WHIR prover runs on the live [`ProverChannel`]:
//! - every value it observes (a `Poly64`, or a Merkle cap of one 32-byte root) is appended to the pending *observe
//!   run*; before each draw the run is sent as one byte message (absorbed and written), as tagged items
//!   ([`encode_item`]);
//! - a `Poly64` challenge is the low 64 bits of one K challenge (`challenge_k(1)`), so a GF(2^256) challenge is four;
//! - a query index of b bits is `challenge_positions(1, b)`;
//! - a proof of work is the channel's `grind(bits)` (jt, nonce in the NARG); Plonky3's witness is 0.
//!
//! After the run, one hint, written against the last absorbed message: the Merkle decommitments of the query phases
//! alone ([`super::codec`]), each checked against an absorbed root. Every other field of Plonky3's proof object is
//! rebuilt by the verifier from the absorbed messages, so nothing absorbed is sent twice (J1's hint rule).
//!
//! **Verifier, in two passes.**
//! 1. [`read_tape`] replays the transcript on the live [`VerifierChannel`] from the parameters alone: the
//!    [`schedule`] lists, for every draw group (a maximal run of draws), that one message precedes it and which draws
//!    it holds. It reads each message (absorbing it) and parses its items, then draws exactly what the prover drew,
//!    and checks each proof of work. The result is a [`Tape`]: every observed item and every drawn value, in order.
//!    Then it reads the hint and rebuilds the proof object from the tape and the hint ([`super::codec::reconstruct`]).
//! 2. Plonky3's unmodified verifier runs on the proof object with a [`TapeVerifier`]: every value it observes must be
//!    the tape's next item (type and bits), every draw returns the tape's next drawn value of that kind and width,
//!    every PoW check consumes the tape's next PoW of that difficulty with witness 0, and at the end the tape must be
//!    fully consumed. Any deviation rejects. So the transcript Plonky3's verifier sees is exactly its native one, run
//!    on the absorbed messages.
//!
//! The schedule is the protocol's transcript order written out (`docs/notes/binary-whir-backend.md` §3); the prover
//! checks its own draw groups against it before it writes the hint, so a schedule that disagrees with Plonky3 fails
//! closed (no proof), never open.

use super::params::{Geometry, Root, EF, F};
use crate::pcs::channel::{Absorbed, ProverChannelExt, VerifierChannelExt};
use crate::pcs::{PcsError, PcsResult, ProverChannel, VerifierChannel};
use p3_challenger::{CanObserve, CanSample, CanSampleBits, CanSampleUniformBits, FieldChallenger, GrindingChallenger, ResamplingError};

/// The transport's identity (part of the protocol digest).
pub const TRANSPORT: &[u8] = b"binary-whir transport v2: each observe run is one BytesMsg of tagged items (1: Poly64 LE, 2: one 32-byte cap \
root) before its draw group; Poly64 draw = low 64 bits of one K challenge; index = challenge_positions(1, b); PoW = jt grind \
with witness 0; one hint after the run: per query phase the opened rows (8-byte F or 32-byte EF, LE) and the pruned Merkle \
siblings (u32 count, 32-byte digests); every absorbed field of the proof object rebuilt from the tape";

const TAG_WORD: u8 = 1;
const TAG_CAP: u8 = 2;

/// One observed value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Word(u64),
    Cap([u8; 32]),
}

/// One draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// A `Poly64` challenge.
    Sample,
    /// A query index of this many bits.
    Index(u32),
    /// A proof of work of this many bits.
    Pow(u32),
}

/// One step of the transport, as recorded or replayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Observe(Item),
    Sample(u64),
    Index(u32, u64),
    Pow(u32),
}

pub(crate) fn encode_item(item: &Item, out: &mut Vec<u8>) {
    match item {
        Item::Word(w) => {
            out.push(TAG_WORD);
            out.extend_from_slice(&w.to_le_bytes());
        }
        Item::Cap(root) => {
            out.push(TAG_CAP);
            out.extend_from_slice(root);
        }
    }
}

/// The most items one observe-run message may hold. The largest honest message, the ring switch's (both claims' setup
/// and tensors), holds about 1,300 at 2^32 carriers; a longer one is refused before it is expanded into the tape, so a
/// malformed opening cannot make the verifier allocate many times its own size.
pub(crate) const MAX_RUN_ITEMS: usize = 1 << 16;

/// The items of one observe-run message; at least one, at most [`MAX_RUN_ITEMS`], and only the two tags.
pub(crate) fn decode_items(mut bytes: &[u8]) -> PcsResult<Vec<Item>> {
    // No item is longer than 33 bytes (a tag and a root), so a longer message holds too many.
    if bytes.len() > 33 * MAX_RUN_ITEMS {
        return Err(PcsError::Decode("an observe run longer than any opening message"));
    }
    let mut items = Vec::new();
    while let Some((&tag, rest)) = bytes.split_first() {
        let (item, rest) = match tag {
            TAG_WORD if rest.len() >= 8 => (Item::Word(u64::from_le_bytes(rest[..8].try_into().expect("8 bytes"))), &rest[8..]),
            TAG_CAP if rest.len() >= 32 => (Item::Cap(rest[..32].try_into().expect("32 bytes")), &rest[32..]),
            _ => return Err(PcsError::Decode("an observe run's item")),
        };
        items.push(item);
        if items.len() > MAX_RUN_ITEMS {
            return Err(PcsError::Decode("an observe run longer than any opening message"));
        }
        bytes = rest;
    }
    if items.is_empty() {
        return Err(PcsError::Decode("an empty observe run"));
    }
    Ok(items)
}

fn cap_root(cap: &Root) -> Option<[u8; 32]> {
    match cap.roots() {
        [root] => Some(*root),
        _ => None,
    }
}

/// The index draws of one query phase of t queries on 2^b positions, stratified (O3): for every set bit 2^j of t,
/// highest first, 2^j draws of b − j bits, one per stratum of 2^(b−j) positions. A saturated phase (t >= 2^b) opens
/// every position and draws nothing (Plonky3's `query_draws`).
pub(crate) fn stratified(t: usize, b: u32) -> Vec<Draw> {
    if b < usize::BITS && t >= 1usize << b {
        return Vec::new();
    }
    (0..usize::BITS).rev().filter(|j| (t >> j) & 1 == 1).flat_map(|j| std::iter::repeat_n(Draw::Index(b - j), 1 << j)).collect()
}

/// The draw groups of an opening under `geometry`, in order, each preceded by exactly one observe-run message
/// (Plonky3 @ 0d803737's `open_weighted_deferred` with two weighted claims; see the module doc):
/// 1. the ring switch: r'' (8 elements of EF) and λ (one), after both claims' tensors;
/// 2. WHIR's claim batching (one EF), then the first fold's k₀ sumcheck rounds (one EF each);
/// 3. per round i >= 1: its OOD points (one EF each, after the round's root); then its query PoW, t_i stratified
///    indices of the previous codeword ([`stratified`]) and the combination γ (one EF), after the OOD answers; then
///    its k_i sumcheck rounds;
/// 4. the final phase: its PoW and indices on the last codeword, after the final polynomial; then the final
///    sumcheck's rounds.
pub fn schedule(g: &Geometry) -> Vec<Vec<Draw>> {
    let ef = |n: usize| vec![Draw::Sample; 4 * n];
    let mut groups = vec![ef(8 + 1), ef(1)];
    groups.extend((0..g.folds[0]).map(|_| ef(1)));
    let mut vars = g.words_log;
    let mut rate = g.profile.log_inv_rate;
    for (i, round) in g.rounds.iter().enumerate() {
        // The previous codeword's leaves: 2^(vars + rate) positions in cosets of 2^fold.
        let index_bits = (vars + rate - g.folds[i]) as u32;
        groups.push(ef(round.ood_samples));
        let mut phase = vec![Draw::Pow(round.pow_bits as u32)];
        phase.extend(stratified(round.queries, index_bits));
        phase.extend(ef(1));
        groups.push(phase);
        groups.extend((0..g.folds[i + 1]).map(|_| ef(1)));
        vars -= g.folds[i];
        rate = round.log_inv_rate;
    }
    let last = g.folds[g.rounds.len()];
    let index_bits = (vars + rate - last) as u32;
    let mut phase = vec![Draw::Pow(g.final_pow as u32)];
    phase.extend(stratified(g.final_queries, index_bits));
    groups.push(phase);
    groups.extend((0..g.final_vars).map(|_| ef(1)));
    groups.into_iter().map(|group| group.into_iter().filter(|d| *d != Draw::Pow(0)).collect()).collect()
}

/// A draw group, run-length encoded (diagnostics): `S36`, `G16 B20x122 S4`.
pub fn describe(group: &[Draw]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < group.len() {
        let mut j = i;
        while j < group.len() && group[j] == group[i] {
            j += 1;
        }
        out.push(match group[i] {
            Draw::Sample => format!("S{}", j - i),
            Draw::Index(b) => format!("B{b}x{}", j - i),
            Draw::Pow(b) => format!("G{b}x{}", j - i),
        });
        i = j;
    }
    out.join(" ")
}

/// Where two group lists first differ, for the prover's refusal.
pub fn first_difference(have: &[Vec<Draw>], want: &[Vec<Draw>]) -> String {
    let at = have.iter().zip(want).position(|(a, b)| a != b).unwrap_or(have.len().min(want.len()));
    format!(
        "group {at}: drew [{}], the schedule has [{}] ({} groups drawn, {} scheduled)",
        have.get(at).map(|g| describe(g)).unwrap_or_default(),
        want.get(at).map(|g| describe(g)).unwrap_or_default(),
        have.len(),
        want.len()
    )
}

/// Test-only: where each transcript element lands in the NARG string (the tamper tests mutate each one).
#[cfg(test)]
pub(crate) mod regions {
    use std::cell::RefCell;
    /// One transcript element: its kind and its byte range in the NARG string.
    pub type Region = (&'static str, usize, usize);
    thread_local! {
        static LOG: RefCell<Option<Vec<Region>>> = const { RefCell::new(None) };
    }
    pub fn start() {
        LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    }
    pub fn take() -> Vec<Region> {
        LOG.with(|l| l.borrow_mut().take()).unwrap_or_default()
    }
    pub fn mark(kind: &'static str, start: usize, end: usize) {
        LOG.with(|l| {
            if let Some(v) = l.borrow_mut().as_mut() {
                v.push((kind, start, end));
            }
        });
    }
}

/// Records a NARG region in tests; nothing otherwise.
#[inline]
#[doc(hidden)]
pub fn mark(kind: &'static str, start: usize, end: usize) {
    #[cfg(test)]
    regions::mark(kind, start, end);
    let _ = (kind, start, end);
}

/// The prover's challenger on the live channel (module doc). Channel errors are kept and reported after the run.
pub struct LiveProver<'a> {
    ch: &'a mut ProverChannel,
    pending: Vec<u8>,
    last: Option<Absorbed>,
    /// The draw groups as they happened, for the check against [`schedule`].
    pub groups: Vec<Vec<Draw>>,
    /// Every event, when recording (tests and the site-count check).
    pub events: Option<Vec<Event>>,
    error: Option<PcsError>,
    in_group: bool,
}

impl<'a> LiveProver<'a> {
    pub fn new(ch: &'a mut ProverChannel, record: bool) -> Self {
        LiveProver { ch, pending: Vec::new(), last: None, groups: Vec::new(), events: record.then(Vec::new), error: None, in_group: false }
    }

    fn observe_item(&mut self, item: Item) {
        if let Some(events) = &mut self.events {
            events.push(Event::Observe(item));
        }
        encode_item(&item, &mut self.pending);
        self.in_group = false;
    }

    /// Before a draw: send the pending observe run, and open a new draw group if the last step was an observation.
    fn before_draw(&mut self, draw: Draw) {
        if !self.in_group {
            if self.pending.is_empty() {
                self.fail(PcsError::Witness("a draw group with no message before it".into()));
            }
            let message = self.pending.split_off(0);
            let start = self.ch.narg().len();
            self.last = Some(self.ch.send_bytes(&message));
            mark("message", start, self.ch.narg().len());
            self.groups.push(Vec::new());
            self.in_group = true;
        }
        if let Some(group) = self.groups.last_mut() {
            group.push(draw);
        }
    }

    fn fail(&mut self, error: PcsError) {
        self.error.get_or_insert(error);
    }

    /// Ends the run: no observation may be left unsent (the protocol ends with a draw). Returns the token of the last
    /// message, which the hint is written against.
    pub fn finish(self) -> PcsResult<Absorbed> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if !self.pending.is_empty() {
            return Err(PcsError::Witness("observations after the last draw".into()));
        }
        self.last.ok_or(PcsError::Witness("an opening with no message".into()))
    }

    fn draw_word(&mut self) -> u64 {
        self.before_draw(Draw::Sample);
        let value = match self.ch.challenge_k(1) {
            Ok(k) => k[0].to_raw() as u64,
            Err(e) => {
                self.fail(e);
                0
            }
        };
        if let Some(events) = &mut self.events {
            events.push(Event::Sample(value));
        }
        value
    }
}

impl CanObserve<F> for LiveProver<'_> {
    fn observe(&mut self, value: F) {
        self.observe_item(Item::Word(value.to_bits()));
    }
}

impl CanObserve<Root> for LiveProver<'_> {
    fn observe(&mut self, value: Root) {
        match cap_root(&value) {
            Some(root) => self.observe_item(Item::Cap(root)),
            None => self.fail(PcsError::Witness("a Merkle cap of more than one root".into())),
        }
    }
}

impl CanSample<F> for LiveProver<'_> {
    fn sample(&mut self) -> F {
        F::new(self.draw_word())
    }
}

impl CanSampleBits<usize> for LiveProver<'_> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        let b = u32::try_from(bits).unwrap_or(u32::MAX);
        self.before_draw(Draw::Index(b));
        let value = match self.ch.challenge_positions(1, b) {
            Ok(p) => p[0],
            Err(e) => {
                self.fail(e);
                0
            }
        };
        if let Some(events) = &mut self.events {
            events.push(Event::Index(b, value));
        }
        value as usize
    }
}

impl CanSampleUniformBits<F> for LiveProver<'_> {
    fn sample_uniform_bits<const RESAMPLE: bool>(&mut self, bits: usize) -> Result<usize, ResamplingError> {
        Ok(self.sample_bits(bits))
    }
}

impl FieldChallenger<F> for LiveProver<'_> {}

impl GrindingChallenger for LiveProver<'_> {
    type Witness = F;

    fn grind(&mut self, bits: usize) -> F {
        let b = u32::try_from(bits).unwrap_or(u32::MAX);
        if b > 0 {
            self.before_draw(Draw::Pow(b));
            let start = self.ch.narg().len();
            if let Err(e) = self.ch.grind(b) {
                self.fail(e);
            }
            mark("pow", start, self.ch.narg().len());
            if let Some(events) = &mut self.events {
                events.push(Event::Pow(b));
            }
        }
        F::new(0)
    }

    fn check_witness(&mut self, _bits: usize, _witness: F) -> bool {
        self.fail(PcsError::Witness("the prover checks no proof of work".into()));
        false
    }
}

/// The transcript of one opening as the verifier replayed it on the live channel.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    pub events: Vec<Event>,
}

/// Pass 1 (module doc): replays the schedule on the live channel, returning the tape and the token of the last
/// message.
pub fn read_tape(ch: &mut VerifierChannel<'_>, groups: &[Vec<Draw>]) -> PcsResult<(Tape, Absorbed)> {
    let mut tape = Tape::default();
    let last = replay(ch, groups, &mut tape);
    #[cfg(test)]
    super::verdict::tape(&tape);
    Ok((tape, last?.ok_or(PcsError::Decode("an opening with no message"))?))
}

fn replay(ch: &mut VerifierChannel<'_>, groups: &[Vec<Draw>], tape: &mut Tape) -> PcsResult<Option<Absorbed>> {
    let mut last = None;
    for group in groups {
        let (bytes, token) = ch.recv_bytes()?;
        tape.events.extend(decode_items(&bytes)?.into_iter().map(Event::Observe));
        last = Some(token);
        for &draw in group {
            match draw {
                Draw::Sample => tape.events.push(Event::Sample(ch.challenge_k(1)?[0].to_raw() as u64)),
                Draw::Index(bits) => tape.events.push(Event::Index(bits, ch.challenge_positions(1, bits)?[0])),
                Draw::Pow(bits) => {
                    ch.check_grind(bits)?;
                    tape.events.push(Event::Pow(bits));
                }
            }
        }
    }
    Ok(last)
}

/// Pass 2's challenger (module doc): Plonky3's verifier reads its transcript from the tape. `failed` is set on the
/// first deviation; the caller also requires [`TapeVerifier::done`].
pub struct TapeVerifier {
    events: Vec<Event>,
    next: usize,
    pub failed: bool,
}

impl TapeVerifier {
    pub fn new(tape: Tape) -> Self {
        TapeVerifier { events: tape.events, next: 0, failed: false }
    }

    /// Whether every step matched and the tape is fully consumed.
    pub fn done(&self) -> bool {
        !self.failed && self.next == self.events.len()
    }

    fn take(&mut self) -> Option<Event> {
        if self.failed {
            return None;
        }
        let event = self.events.get(self.next).copied();
        if event.is_none() {
            self.failed = true;
        }
        self.next += 1;
        event
    }

    fn expect_observe(&mut self, item: Item) {
        if self.take() != Some(Event::Observe(item)) {
            self.failed = true;
        }
    }
}

impl CanObserve<F> for TapeVerifier {
    fn observe(&mut self, value: F) {
        self.expect_observe(Item::Word(value.to_bits()));
    }
}

impl CanObserve<Root> for TapeVerifier {
    fn observe(&mut self, value: Root) {
        match cap_root(&value) {
            Some(root) => self.expect_observe(Item::Cap(root)),
            None => self.failed = true,
        }
    }
}

impl CanSample<F> for TapeVerifier {
    fn sample(&mut self) -> F {
        match self.take() {
            Some(Event::Sample(v)) => F::new(v),
            _ => {
                self.failed = true;
                F::new(0)
            }
        }
    }
}

impl CanSampleBits<usize> for TapeVerifier {
    fn sample_bits(&mut self, bits: usize) -> usize {
        match self.take() {
            Some(Event::Index(b, v)) if b as usize == bits => v as usize,
            _ => {
                self.failed = true;
                0
            }
        }
    }
}

impl CanSampleUniformBits<F> for TapeVerifier {
    fn sample_uniform_bits<const RESAMPLE: bool>(&mut self, bits: usize) -> Result<usize, ResamplingError> {
        Ok(self.sample_bits(bits))
    }
}

impl FieldChallenger<F> for TapeVerifier {}

impl GrindingChallenger for TapeVerifier {
    type Witness = F;

    fn grind(&mut self, _bits: usize) -> F {
        self.failed = true;
        F::new(0)
    }

    /// Pass 1 checked the proof of work on the channel; here the step must be the tape's next one, at this
    /// difficulty, with Plonky3's witness 0 (the only value the prover writes). A zero difficulty never samples.
    fn check_witness(&mut self, bits: usize, witness: F) -> bool {
        if witness != F::new(0) {
            self.failed = true;
            return false;
        }
        if bits == 0 {
            return true;
        }
        let ok = self.take() == Some(Event::Pow(bits as u32));
        self.failed |= !ok;
        ok
    }
}

/// A challenger that is never driven: Plonky3's configuration types need one to name.
pub struct NullChallenger;

impl CanObserve<F> for NullChallenger {
    fn observe(&mut self, _: F) {}
}
impl CanObserve<Root> for NullChallenger {
    fn observe(&mut self, _: Root) {}
}
impl CanSample<F> for NullChallenger {
    fn sample(&mut self) -> F {
        F::new(0)
    }
}
impl CanSampleBits<usize> for NullChallenger {
    fn sample_bits(&mut self, _: usize) -> usize {
        0
    }
}
impl CanSampleUniformBits<F> for NullChallenger {
    fn sample_uniform_bits<const RESAMPLE: bool>(&mut self, _: usize) -> Result<usize, ResamplingError> {
        Ok(0)
    }
}
impl FieldChallenger<F> for NullChallenger {}
impl GrindingChallenger for NullChallenger {
    type Witness = F;
    fn grind(&mut self, _: usize) -> F {
        F::new(0)
    }
    fn check_witness(&mut self, _: usize, _: F) -> bool {
        false
    }
}

/// The OOD point's coordinates from 32-byte K2 squeezes, read as `Poly256` limbs (a bijection on 32-byte strings, so
/// each coordinate is uniform on EF).
#[doc(hidden)]
pub fn ef_from_32(bytes: [u8; 32]) -> EF {
    let w = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().expect("8 bytes"));
    EF::new([w(0), w(1), w(2), w(3)])
}

#[doc(hidden)]
pub fn ef_to_32(x: EF) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in x.to_u64s().iter().enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}
