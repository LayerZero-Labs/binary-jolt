use crate::grind_bits::work_v1::{WorkErrorV1, WorkPolicyV1, GATE_BYTES, NONCE_BYTES};
use shake::{ExtendableOutput, Shake256, Shake256Reader, Update, XofReader};
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

/// Bytes in `tag || LE32(role) || LE64(sequence) || LE64(payload_length)`.
pub const RECORD_HEADER_BYTES: usize = 21;
/// Bytes in `LE64(copy_id) || LE64(raw_tape_bytes) || LE64(g)`.
pub const QUERY_SHAPE_BYTES: usize = 24;

/// Canonical record tags used by the full-prefix framing grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RecordTag {
    /// Full suite identifier, caller-owned namespace in role, sequence zero.
    Namespace = 0x00,
    /// Trusted public header, with role and sequence zero.
    Header = 0x01,
    /// Full initial commitment, with role and sequence zero.
    Root = 0x02,
    /// A prover message, consuming one global sequence number.
    Prover = 0x10,
    /// An exactly eight-byte nonce, consuming one global sequence number.
    Nonce = 0x11,
    /// A terminal query, using its nonce's role and sequence.
    Query = 0xff,
}

impl TryFrom<u8> for RecordTag {
    type Error = FullPrefixError;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0x00 => Ok(Self::Namespace),
            0x01 => Ok(Self::Header),
            0x02 => Ok(Self::Root),
            0x10 => Ok(Self::Prover),
            0x11 => Ok(Self::Nonce),
            0xff => Ok(Self::Query),
            _ => Err(FullPrefixError::UnknownTag),
        }
    }
}

/// Structural, resource, nonce or work failure. Failed operations leave the
/// absorbing prefix and its sequence counter unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FullPrefixError {
    /// An input record uses an unknown tag.
    UnknownTag,
    /// A required-zero bootstrap role or sequence is nonzero.
    BootstrapFields,
    /// A record, fixed-size nonce or query payload is truncated or malformed.
    PayloadLength,
    /// An exact-record decoder was given trailing bytes.
    TrailingBytes,
    /// A length or its framed total cannot be represented.
    LengthOverflow,
    /// A payload exceeds the caller's record cap.
    PayloadCap,
    /// The full protected XOF input exceeds the caller's cap.
    InputCap,
    /// A requested challenge tape exceeds the caller's cap.
    OutputCap,
    /// The next contiguous prover sequence would overflow.
    SequenceOverflow,
    /// Copy identifiers are nonzero; selected roster membership is caller-owned.
    InvalidCopy,
    /// This in-range candidate failed its gate; no nonce was absorbed.
    GateRejected,
    /// The requested search budget is zero or exceeds the nonce space.
    SearchLimit,
    /// Every candidate in the caller's bounded search budget failed.
    SearchExhausted,
    /// A read exceeds the remaining challenge tape; the reader is unchanged.
    ReadPastEnd,
    /// Generic v1 work or nonce validation failed.
    Work(WorkErrorV1),
}

impl Display for FullPrefixError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(match self {
            Self::UnknownTag => "unknown full-prefix record tag",
            Self::BootstrapFields => "invalid fixed bootstrap role or sequence",
            Self::PayloadLength => "truncated or malformed full-prefix record payload",
            Self::TrailingBytes => "trailing bytes after an exact full-prefix record",
            Self::LengthOverflow => "full-prefix length overflow",
            Self::PayloadCap => "full-prefix record payload exceeds its cap",
            Self::InputCap => "full-prefix XOF input exceeds its cap",
            Self::OutputCap => "full-prefix challenge tape exceeds its cap",
            Self::SequenceOverflow => "full-prefix prover sequence overflow",
            Self::InvalidCopy => "copy identifier must be nonzero",
            Self::GateRejected => "full-prefix work gate rejected",
            Self::SearchLimit => "work search budget is outside the nonce space",
            Self::SearchExhausted => "bounded full-prefix work search exhausted",
            Self::ReadPastEnd => "read exceeds remaining full-prefix challenge tape",
            Self::Work(error) => return Display::fmt(error, f),
        })
    }
}
impl Error for FullPrefixError {}
impl From<WorkErrorV1> for FullPrefixError {
    fn from(error: WorkErrorV1) -> Self {
        Self::Work(error)
    }
}

/// Checked encoded size of a record, without allocating its payload.
pub fn record_bytes(payload_bytes: u64) -> Result<u64, FullPrefixError> {
    payload_bytes
        .checked_add(RECORD_HEADER_BYTES as u64)
        .ok_or(FullPrefixError::LengthOverflow)
}

/// Borrowed canonical record. This validates framing and fixed payload shapes,
/// not selected roles, semantic payloads or a complete application grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record<'a> {
    tag: RecordTag,
    role: u32,
    sequence: u64,
    payload: &'a [u8],
}
impl<'a> Record<'a> {
    /// Construct a record, checking fixed bootstrap fields and payload shapes.
    pub fn new(
        tag: RecordTag,
        role: u32,
        sequence: u64,
        payload: &'a [u8],
    ) -> Result<Self, FullPrefixError> {
        match tag {
            RecordTag::Namespace => {
                if sequence != 0 {
                    return Err(FullPrefixError::BootstrapFields);
                }
            }
            RecordTag::Header | RecordTag::Root => {
                if role != 0 || sequence != 0 {
                    return Err(FullPrefixError::BootstrapFields);
                }
            }
            RecordTag::Nonce => {
                if payload.len() != NONCE_BYTES {
                    return Err(FullPrefixError::PayloadLength);
                }
            }
            RecordTag::Query => {
                let _shape = QueryShape::decode(payload)?;
            }
            RecordTag::Prover => {}
        }
        let _encoded_bytes = record_bytes(
            u64::try_from(payload.len()).map_err(|_| FullPrefixError::LengthOverflow)?,
        )?;
        Ok(Self {
            tag,
            role,
            sequence,
            payload,
        })
    }
    /// Decode one record and return its unconsumed suffix. Oversized lengths
    /// and malformed fixed shapes reject before indexing or allocation.
    pub fn decode(input: &'a [u8], payload_cap: u64) -> Result<(Self, &'a [u8]), FullPrefixError> {
        let mut rest = input;
        let [tag] = take::<1>(&mut rest)?;
        let role = u32::from_le_bytes(take::<4>(&mut rest)?);
        let sequence = u64::from_le_bytes(take::<8>(&mut rest)?);
        let length = u64::from_le_bytes(take::<8>(&mut rest)?);
        let _encoded_bytes = record_bytes(length)?;
        if length > payload_cap {
            return Err(FullPrefixError::PayloadCap);
        }
        let length = usize::try_from(length).map_err(|_| FullPrefixError::LengthOverflow)?;
        let (payload, tail) = rest
            .split_at_checked(length)
            .ok_or(FullPrefixError::PayloadLength)?;
        Ok((
            Self::new(RecordTag::try_from(tag)?, role, sequence, payload)?,
            tail,
        ))
    }
    /// Decode exactly one record, rejecting all trailing bytes.
    pub fn decode_exact(input: &'a [u8], payload_cap: u64) -> Result<Self, FullPrefixError> {
        let (record, rest) = Self::decode(input, payload_cap)?;
        if !rest.is_empty() {
            return Err(FullPrefixError::TrailingBytes);
        }
        Ok(record)
    }
    /// Canonical tag.
    pub const fn tag(self) -> RecordTag {
        self.tag
    }
    /// Caller-bound role.
    pub const fn role(self) -> u32 {
        self.role
    }
    /// Global prover sequence, or the matching nonce sequence for queries.
    pub const fn sequence(self) -> u64 {
        self.sequence
    }
    /// Opaque payload; semantic decoding belongs to callers.
    pub const fn payload(self) -> &'a [u8] {
        self.payload
    }
    /// Fixed-width little-endian frame header.
    pub fn header(self) -> Result<[u8; RECORD_HEADER_BYTES], FullPrefixError> {
        let length =
            u64::try_from(self.payload.len()).map_err(|_| FullPrefixError::LengthOverflow)?;
        let mut header = [0; RECORD_HEADER_BYTES];
        let bytes = std::iter::once(self.tag as u8)
            .chain(self.role.to_le_bytes())
            .chain(self.sequence.to_le_bytes())
            .chain(length.to_le_bytes());
        for (out, byte) in header.iter_mut().zip(bytes) {
            *out = byte;
        }
        Ok(header)
    }
    fn absorb(self, state: &mut Shake256) -> Result<(), FullPrefixError> {
        state.update(&self.header()?);
        state.update(self.payload);
        Ok(())
    }
}

fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], FullPrefixError> {
    let (head, tail) = input
        .split_at_checked(N)
        .ok_or(FullPrefixError::PayloadLength)?;
    let value = head
        .try_into()
        .map_err(|_| FullPrefixError::PayloadLength)?;
    *input = tail;
    Ok(value)
}

/// Fixed 24-byte terminal shape. T43/T51 enforce the selected copy/role/codec
/// roster; this generic layer requires only a nonzero copy identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryShape {
    copy_id: u64,
    raw_tape_bytes: u64,
    work: WorkPolicyV1,
}
impl QueryShape {
    /// Bind copy, full raw tape length and checked generic work policy.
    pub fn new(
        copy_id: u64,
        raw_tape_bytes: u64,
        work: WorkPolicyV1,
    ) -> Result<Self, FullPrefixError> {
        if copy_id == 0 {
            return Err(FullPrefixError::InvalidCopy);
        }
        let _answer_bytes = raw_tape_bytes
            .checked_add(GATE_BYTES as u64)
            .ok_or(FullPrefixError::LengthOverflow)?;
        Ok(Self {
            copy_id,
            raw_tape_bytes,
            work,
        })
    }
    /// Decode exactly three LE64 values, validating the work representation.
    pub fn decode(payload: &[u8]) -> Result<Self, FullPrefixError> {
        if payload.len() != QUERY_SHAPE_BYTES {
            return Err(FullPrefixError::PayloadLength);
        }
        let mut rest = payload;
        let copy_id = u64::from_le_bytes(take::<8>(&mut rest)?);
        let raw_tape_bytes = u64::from_le_bytes(take::<8>(&mut rest)?);
        let bits = u32::try_from(u64::from_le_bytes(take::<8>(&mut rest)?))
            .map_err(|_| FullPrefixError::Work(WorkErrorV1::GateBitsOutOfRange))?;
        Self::new(copy_id, raw_tape_bytes, WorkPolicyV1::new(bits)?)
    }
    /// Encode `copy_id || raw_tape_bytes || g`, each as LE64.
    pub fn encode(self) -> [u8; QUERY_SHAPE_BYTES] {
        let mut bytes = [0; QUERY_SHAPE_BYTES];
        let values = self
            .copy_id
            .to_le_bytes()
            .into_iter()
            .chain(self.raw_tape_bytes.to_le_bytes())
            .chain(u64::from(self.work.gate_bits()).to_le_bytes());
        for (out, byte) in bytes.iter_mut().zip(values) {
            *out = byte;
        }
        bytes
    }
    /// Caller-bound copy identifier.
    pub const fn copy_id(self) -> u64 {
        self.copy_id
    }
    /// Exact raw tape length, excluding gate material.
    pub const fn raw_tape_bytes(self) -> u64 {
        self.raw_tape_bytes
    }
    /// Checked generic work policy.
    pub const fn work(self) -> WorkPolicyV1 {
        self.work
    }
}

/// Bounds for a generic framed SHAKE prefix, including all raw output bytes.
/// Selected values and namespace inventory checks remain caller-owned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixLimits {
    /// Maximum bytes in one record payload, including full context records.
    pub max_payload_bytes: u64,
    /// Maximum bytes in a complete framed XOF input.
    pub max_input_bytes: u64,
    /// Maximum bytes requested from one raw XOF reader.
    pub max_output_bytes: u64,
}

/// Generic absorb-only framed SHAKE256 prefix. Its sole automatic record is
/// `Rec(Namespace, namespace, 0, full_suite)`; setup callers can then absorb full
/// normative context/address records without a proof root or nonce/gate.
/// Namespace admission and semantic record ordering are caller obligations.
#[derive(Clone, Debug)]
pub struct FramedPrefix {
    state: Shake256,
    prefix_bytes: u64,
    limits: PrefixLimits,
}

impl FramedPrefix {
    /// Absorb the full suite in a caller-bound namespace. Selected callers use
    /// only their registered namespace inventory; this API grants no new roles.
    pub fn new(
        namespace: u32,
        suite: &[u8],
        limits: PrefixLimits,
    ) -> Result<Self, FullPrefixError> {
        let mut prefix = Self {
            state: Shake256::default(),
            prefix_bytes: 0,
            limits,
        };
        prefix.absorb(Record::new(RecordTag::Namespace, namespace, 0, suite)?)?;
        Ok(prefix)
    }

    /// Absorb a full framed payload with checked cumulative input/payload caps.
    /// Rejections leave the absorbing state and byte count unchanged.
    pub fn absorb(&mut self, record: Record<'_>) -> Result<(), FullPrefixError> {
        let payload =
            u64::try_from(record.payload.len()).map_err(|_| FullPrefixError::LengthOverflow)?;
        if payload > self.limits.max_payload_bytes {
            return Err(FullPrefixError::PayloadCap);
        }
        let total = self
            .prefix_bytes
            .checked_add(record_bytes(payload)?)
            .ok_or(FullPrefixError::LengthOverflow)?;
        if total > self.limits.max_input_bytes {
            return Err(FullPrefixError::InputCap);
        }
        record.absorb(&mut self.state)?;
        self.prefix_bytes = total;
        Ok(())
    }

    /// Full canonical bytes absorbed so far; no rolling digest substitutes them.
    pub const fn prefix_bytes(&self) -> u64 {
        self.prefix_bytes
    }

    /// Clone and finalize a bounded raw output stream, without mutating the
    /// absorbing prefix. Repeated lengths at this same input share prefixes.
    pub fn reader(&self, output_bytes: u64) -> Result<RawTape, FullPrefixError> {
        self.clone().into_reader(output_bytes)
    }

    fn into_reader(self, output_bytes: u64) -> Result<RawTape, FullPrefixError> {
        if output_bytes > self.limits.max_output_bytes {
            return Err(FullPrefixError::OutputCap);
        }
        Ok(RawTape {
            reader: self.state.finalize_xof(),
            remaining: output_bytes,
        })
    }
}

/// Bounded SHAKE256 output stream shared by generic context/setup and FS paths.
/// A clone retains the exact current read position.
#[derive(Clone, Debug)]
pub struct RawTape {
    reader: Shake256Reader,
    remaining: u64,
}

impl RawTape {
    /// Remaining bytes in this output request.
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Read the next bytes. Overreads reject without moving the cursor or
    /// modifying the output buffer. No seek or implicit extra tape is exposed.
    pub fn read(&mut self, output: &mut [u8]) -> Result<(), FullPrefixError> {
        let length = u64::try_from(output.len()).map_err(|_| FullPrefixError::LengthOverflow)?;
        let remaining = self
            .remaining
            .checked_sub(length)
            .ok_or(FullPrefixError::ReadPastEnd)?;
        self.reader.read(output);
        self.remaining = remaining;
        Ok(())
    }
}

/// Caller-supplied FS bounds. Selected values are compiled by T22.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranscriptLimits {
    /// Maximum bytes in any individual record payload.
    pub max_payload_bytes: u64,
    /// Maximum complete protected XOF input bytes, including nonce/query.
    pub max_input_bytes: u64,
    /// Maximum joint raw tape bytes, excluding the gate.
    pub max_raw_tape_bytes: u64,
}

/// Cloneable absorb-only SHAKE256 state. No history buffer, rolling digest or
/// externally supplied internal state replaces the full canonical prefix.
#[derive(Clone, Debug)]
pub struct FullPrefix {
    prefix: FramedPrefix,
    next_sequence: u64,
    max_raw_tape_bytes: u64,
}
impl FullPrefix {
    /// Absorb full suite, trusted header and initial commitment records.
    /// Selected payload semantics/lengths remain caller-owned.
    pub fn new(
        suite: &[u8],
        header: &[u8],
        root: &[u8],
        limits: TranscriptLimits,
    ) -> Result<Self, FullPrefixError> {
        let prefix_limits = PrefixLimits {
            max_payload_bytes: limits.max_payload_bytes,
            max_input_bytes: limits.max_input_bytes,
            max_output_bytes: limits
                .max_raw_tape_bytes
                .checked_add(GATE_BYTES as u64)
                .ok_or(FullPrefixError::LengthOverflow)?,
        };
        let mut prefix = FramedPrefix::new(0, suite, prefix_limits)?;
        for (tag, payload) in [(RecordTag::Header, header), (RecordTag::Root, root)] {
            prefix.absorb(Record::new(tag, 0, 0, payload)?)?;
        }
        Ok(Self {
            prefix,
            next_sequence: 0,
            max_raw_tape_bytes: limits.max_raw_tape_bytes,
        })
    }
    /// Absorbed bytes, excluding every query trailer and answer.
    pub const fn prefix_bytes(&self) -> u64 {
        self.prefix.prefix_bytes()
    }
    /// Next contiguous prover/nonce sequence; queries do not advance it.
    pub const fn next_sequence(&self) -> u64 {
        self.next_sequence
    }
    /// Absorb an opaque prover message at the next contiguous sequence.
    /// Cap and counter errors leave the prefix unchanged.
    pub fn absorb_message(&mut self, role: u32, payload: &[u8]) -> Result<(), FullPrefixError> {
        let next = self
            .next_sequence
            .checked_add(1)
            .ok_or(FullPrefixError::SequenceOverflow)?;
        let record = Record::new(RecordTag::Prover, role, self.next_sequence, payload)?;
        self.prefix.absorb(record)?;
        self.next_sequence = next;
        Ok(())
    }
    /// Verify a candidate, committing its nonce record only on success.
    /// Read just the gate before returning the lazy reader. Failed nonces,
    /// query trailers and challenge bytes never enter the absorbing state.
    pub fn challenge(
        &mut self,
        role: u32,
        shape: QueryShape,
        nonce: &[u8],
    ) -> Result<ChallengeTape, FullPrefixError> {
        let next = self
            .next_sequence
            .checked_add(1)
            .ok_or(FullPrefixError::SequenceOverflow)?;
        if shape.raw_tape_bytes > self.max_raw_tape_bytes {
            return Err(FullPrefixError::OutputCap);
        }
        let nonce_value = shape.work.decode_nonce(nonce)?;
        let nonce_record = Record::new(RecordTag::Nonce, role, self.next_sequence, nonce)?;
        let query_payload = shape.encode();
        let query_record = Record::new(RecordTag::Query, role, self.next_sequence, &query_payload)?;
        let mut candidate = self.prefix.clone();
        candidate.absorb(nonce_record)?;
        candidate.absorb(query_record)?;
        let output_bytes = shape
            .raw_tape_bytes
            .checked_add(GATE_BYTES as u64)
            .ok_or(FullPrefixError::LengthOverflow)?;
        let mut tape = candidate.into_reader(output_bytes)?;
        let mut gate = [0; GATE_BYTES];
        tape.read(&mut gate)?;
        if !shape.work.accepts_gate(&gate)? {
            return Err(FullPrefixError::GateRejected);
        }
        self.prefix.absorb(nonce_record)?;
        self.next_sequence = next;
        Ok(ChallengeTape {
            tape,
            gate,
            nonce: nonce_value,
        })
    }
    /// Try increasing nonce values within a caller execution budget, at most
    /// the exact nonce space. A smaller budget may abort honest search but
    /// cannot change accepted bytes. No verifier first-solution rule is added.
    pub fn search(
        &mut self,
        role: u32,
        shape: QueryShape,
        attempts: u128,
    ) -> Result<ChallengeTape, FullPrefixError> {
        if attempts == 0 || attempts > shape.work.nonce_limit() {
            return Err(FullPrefixError::SearchLimit);
        }
        for candidate in 0..attempts {
            let nonce = u64::try_from(candidate)
                .map_err(|_| FullPrefixError::LengthOverflow)?
                .to_le_bytes();
            match self.challenge(role, shape, &nonce) {
                Ok(tape) => return Ok(tape),
                Err(FullPrefixError::GateRejected) => {}
                Err(error) => return Err(error),
            }
        }
        Err(FullPrefixError::SearchExhausted)
    }
}

/// Bounded, independently owned XOF tail. Clones retain the current read
/// position and stream-prefix consistency without changing the main prefix.
#[derive(Clone, Debug)]
pub struct ChallengeTape {
    tape: RawTape,
    gate: [u8; GATE_BYTES],
    nonce: u64,
}
impl ChallengeTape {
    /// Separate gate prefix, never included in challenge reads.
    pub const fn gate_bytes(&self) -> &[u8; GATE_BYTES] {
        &self.gate
    }
    /// Accepted nonce, encoded on the wire as exactly eight LE bytes.
    pub const fn nonce(&self) -> u64 {
        self.nonce
    }
    /// Remaining bytes in the exact raw tape shape.
    pub const fn remaining(&self) -> u64 {
        self.tape.remaining()
    }
    /// Read the next bytes. An oversized read rejects before moving the
    /// cursor or changing the caller's output buffer.
    pub fn read(&mut self, output: &mut [u8]) -> Result<(), FullPrefixError> {
        self.tape.read(output)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "counter-boundary fixture")]
mod counter_tests {
    use super::*;
    #[test]
    fn counter_and_length_overflow_reject_before_state_changes() {
        let limits = TranscriptLimits {
            max_payload_bytes: 100,
            max_input_bytes: 1000,
            max_raw_tape_bytes: 100,
        };
        let mut prefix = FullPrefix::new(b"suite", b"header", b"root", limits).unwrap();
        prefix.next_sequence = u64::MAX;
        let old_bytes = prefix.prefix_bytes();
        assert_eq!(
            prefix.absorb_message(7, b"message"),
            Err(FullPrefixError::SequenceOverflow)
        );
        let shape = QueryShape::new(1, 0, WorkPolicyV1::new(0).unwrap()).unwrap();
        assert!(matches!(
            prefix.challenge(7, shape, &[0; 8]),
            Err(FullPrefixError::SequenceOverflow)
        ));
        assert_eq!(prefix.prefix_bytes(), old_bytes);
        assert_eq!(prefix.next_sequence(), u64::MAX);
        assert_eq!(record_bytes(u64::MAX), Err(FullPrefixError::LengthOverflow));
        assert_eq!(
            QueryShape::new(1, u64::MAX, WorkPolicyV1::new(0).unwrap()),
            Err(FullPrefixError::LengthOverflow)
        );
    }
}
