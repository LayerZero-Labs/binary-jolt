//! Independent byte-oracle, lifecycle and malformed-input checks.
#![expect(clippy::unwrap_used, reason = "small independent test fixtures")]

use jolt_transcript::full_prefix::{
    record_bytes, FramedPrefix, FullPrefix, FullPrefixError as E, PrefixLimits, QueryShape, Record,
    RecordTag, TranscriptLimits,
};
use jolt_transcript::grind_bits::work_v1::{WorkErrorV1, WorkPolicyV1};

struct OracleCase {
    header_len: usize,
    message_len: usize,
    copy_id: u64,
    role: u32,
    bits: u32,
    nonce: u64,
    raw_len: usize,
    output: &'static str,
}
struct PrefixOracle {
    namespace: u32,
    context_len: usize,
    output: &'static str,
    mutated: &'static str,
}
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/transcript-vectors/full_prefix_vectors.rs"
));

fn hex(value: &str) -> Vec<u8> {
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}
fn limits() -> TranscriptLimits {
    TranscriptLimits {
        max_payload_bytes: 8192,
        max_input_bytes: 32768,
        max_raw_tape_bytes: 8192,
    }
}
fn shape(copy: u64, raw: u64, bits: u32) -> QueryShape {
    QueryShape::new(copy, raw, WorkPolicyV1::new(bits).unwrap()).unwrap()
}
// Independent frame encoder: concatenate the protocol's scalar byte encodings.
fn frame(tag: u8, role: u32, sequence: u64, payload: &[u8]) -> Vec<u8> {
    let mut bytes = vec![tag];
    bytes.extend_from_slice(&role.to_le_bytes());
    bytes.extend_from_slice(&sequence.to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}
fn query_payload(copy: u64, raw: u64, bits: u64) -> Vec<u8> {
    [copy.to_le_bytes(), raw.to_le_bytes(), bits.to_le_bytes()].concat()
}
fn frozen_prefix() -> (FullPrefix, Vec<u8>) {
    let suite = b"magnetar/akita/full-prefix-shake256/v1";
    let mut header = b"REFERENCE ONLY\0\xff\x10".to_vec();
    header.extend_from_slice(&(1u64 << 22).to_le_bytes());
    header.extend_from_slice(&256u64.to_le_bytes());
    let root: Vec<u8> = (0..64).collect();
    let mut bytes = frame(0, 0, 0, suite);
    bytes.extend(frame(1, 0, 0, &header));
    bytes.extend(frame(2, 0, 0, &root));
    let mut prefix = FullPrefix::new(suite, &header, &root, limits()).unwrap();
    let message: Vec<u8> = (0..48).collect();
    prefix.absorb_message(17, &message).unwrap();
    bytes.extend(frame(0x10, 17, 0, &message));
    (prefix, bytes)
}
fn answer(tape: &mut jolt_transcript::full_prefix::ChallengeTape) -> Vec<u8> {
    let mut out = tape.gate_bytes().to_vec();
    let mut challenge = vec![0; usize::try_from(tape.remaining()).unwrap()];
    for chunk in challenge.chunks_mut(17) {
        tape.read(chunk).unwrap();
    }
    out.extend(challenge);
    out
}

#[test]
fn frozen_vectors_pin_failed_candidates_success_once_and_g0_continuation() {
    let (mut prefix, mut input) = frozen_prefix();
    let original_bytes = prefix.prefix_bytes();
    // Python independently pins every 0..73 candidate as a failed gate.
    assert!(matches!(
        prefix.search(37, shape(1, 64, 5), 74),
        Err(E::SearchExhausted)
    ));
    assert_eq!(prefix.prefix_bytes(), original_bytes);
    assert_eq!(prefix.next_sequence(), 1);
    let mut tape = prefix.search(37, shape(1, 64, 5), 75).unwrap();
    assert_eq!(tape.nonce(), 74);
    input.extend(frame(0x11, 37, 1, &74u64.to_le_bytes()));
    let mut query1 = input.clone();
    query1.extend(frame(0xff, 37, 1, &query_payload(1, 64, 5)));
    assert_eq!(query1, hex(FROZEN_INPUTS.first().unwrap()));
    assert_eq!(answer(&mut tape), hex(FROZEN_OUTPUTS.first().unwrap()));
    assert_eq!(prefix.prefix_bytes(), input.len() as u64);
    assert_eq!(prefix.next_sequence(), 2);

    prefix.absorb_message(18, b"next prover message").unwrap();
    input.extend(frame(0x10, 18, 2, b"next prover message"));
    let mut zero = prefix.challenge(38, shape(1, 17, 0), &[0; 8]).unwrap();
    input.extend(frame(0x11, 38, 3, &[0; 8]));
    let mut query2 = input.clone();
    query2.extend(frame(0xff, 38, 3, &query_payload(1, 17, 0)));
    assert_eq!(query2, hex(FROZEN_INPUTS.get(1).unwrap()));
    assert_eq!(answer(&mut zero), hex(FROZEN_OUTPUTS.get(1).unwrap()));
    assert_eq!(prefix.prefix_bytes(), input.len() as u64);
    assert_eq!(prefix.next_sequence(), 4);
}

#[test]
fn python_raw_byte_oracles_cover_rate_boundaries_and_all_integer_fields() {
    for case in ORACLE_CASES {
        let header: Vec<u8> = (0..case.header_len).map(|j| (j % 251) as u8).collect();
        let message: Vec<u8> = (0..case.message_len)
            .map(|j| ((17 * j + 3) % 256) as u8)
            .collect();
        let root: Vec<u8> = (0..31).collect();
        let mut prefix = FullPrefix::new(b"t60/raw-byte/v1", &header, &root, limits()).unwrap();
        prefix.absorb_message(17, &message).unwrap();
        let mut tape = prefix
            .challenge(
                case.role,
                shape(case.copy_id, case.raw_len as u64, case.bits),
                &case.nonce.to_le_bytes(),
            )
            .unwrap();
        let mut all_at_once = tape.clone();
        let mut whole = vec![0; case.raw_len];
        all_at_once.read(&mut whole).unwrap();
        let actual = answer(&mut tape);
        assert_eq!(actual, hex(case.output));
        assert_eq!(actual.get(32..).unwrap(), whole);
        assert_eq!(tape.remaining(), 0);
        // Clone a partially consumed stream and cross subsequent rate blocks.
        let mut start = prefix
            .clone()
            .challenge(12, shape(1, case.raw_len as u64, 0), &[0; 8])
            .unwrap();
        let mut first = vec![0; case.raw_len.min(7)];
        start.read(&mut first).unwrap();
        let mut fork = start.clone();
        let mut a = vec![0; usize::try_from(start.remaining()).unwrap()];
        let mut b = vec![0; a.len()];
        start.read(&mut a).unwrap();
        for chunk in b.chunks_mut(137) {
            fork.read(chunk).unwrap();
        }
        assert_eq!(a, b);
    }
}

#[test]
fn malformed_records_shapes_and_terminal_suffixes_reject_without_allocating() {
    let valid = frame(0x10, u32::MAX, u64::MAX, b"\0\xff\x11");
    let record = Record::decode_exact(&valid, 3).unwrap();
    assert_eq!(record.tag(), RecordTag::Prover);
    assert_eq!(record.role(), u32::MAX);
    assert_eq!(record.sequence(), u64::MAX);
    assert_eq!(
        [record.header().unwrap().as_slice(), record.payload()].concat(),
        valid
    );
    for n in 0..valid.len() {
        assert!(Record::decode_exact(valid.get(..n).unwrap(), 3).is_err());
    }
    assert_eq!(Record::decode_exact(&valid, 2), Err(E::PayloadCap));
    assert_eq!(
        Record::decode_exact(&[valid.clone(), vec![0]].concat(), 3),
        Err(E::TrailingBytes)
    );
    assert_eq!(
        Record::decode_exact(&frame(0x30, 0, 0, b""), 0),
        Err(E::UnknownTag)
    );
    for tag in [1, 2] {
        assert_eq!(
            Record::decode_exact(&frame(tag, 1, 0, b""), 0),
            Err(E::BootstrapFields)
        );
    }
    for tag in [0, 1, 2] {
        assert_eq!(
            Record::decode_exact(&frame(tag, 0, 1, b""), 0),
            Err(E::BootstrapFields)
        );
    }
    let namespace = frame(0, 1, 0, b"setup-suite");
    assert_eq!(Record::decode_exact(&namespace, 100).unwrap().role(), 1);
    for n in [0, 7, 9, 16] {
        assert_eq!(
            Record::decode_exact(&frame(0x11, 1, 0, &vec![0; n]), 100),
            Err(E::PayloadLength)
        );
    }
    for n in [0, 23, 25, 32] {
        assert_eq!(QueryShape::decode(&vec![0; n]), Err(E::PayloadLength));
    }
    assert_eq!(
        QueryShape::decode(&query_payload(0, 0, 0)),
        Err(E::InvalidCopy)
    );
    assert_eq!(
        QueryShape::decode(&query_payload(1, 0, 49)),
        Err(E::Work(WorkErrorV1::NonceCapOverflow))
    );
    assert_eq!(
        QueryShape::decode(&query_payload(1, 0, u64::MAX)),
        Err(E::Work(WorkErrorV1::GateBitsOutOfRange))
    );
    assert_eq!(
        QueryShape::decode(&query_payload(1, u64::MAX, 0)),
        Err(E::LengthOverflow)
    );
    assert_eq!(record_bytes(u64::MAX), Err(E::LengthOverflow));
    let mut overflow = frame(0x10, 0, 0, b"");
    overflow
        .get_mut(13..21)
        .unwrap()
        .copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        Record::decode_exact(&overflow, u64::MAX),
        Err(E::LengthOverflow)
    );
    let query = frame(0xff, 37, 1, &query_payload(1, 64, 5));
    assert_eq!(
        Record::decode_exact(&[query, valid].concat(), 100),
        Err(E::TrailingBytes)
    );
}

#[test]
fn rejected_nonce_and_caps_preserve_the_following_xof_answer() {
    let (mut prefix, _) = frozen_prefix();
    let mut control = prefix.clone();
    let zero = shape(1, 32, 0);
    assert!(matches!(
        prefix.challenge(37, zero, &[]),
        Err(E::Work(WorkErrorV1::InvalidNonceLength))
    ));
    assert!(matches!(
        prefix.challenge(37, zero, &1u64.to_le_bytes()),
        Err(E::Work(WorkErrorV1::NonzeroZeroWorkNonce))
    ));
    assert!(matches!(
        prefix.challenge(37, shape(1, 64, 5), &(1u64 << 21).to_le_bytes()),
        Err(E::Work(WorkErrorV1::NonceOutOfRange))
    ));
    assert!(matches!(
        prefix.challenge(37, shape(1, 8193, 0), &[0; 8]),
        Err(E::OutputCap)
    ));
    assert_eq!(prefix.absorb_message(7, &vec![0; 8193]), Err(E::PayloadCap));
    assert!(matches!(prefix.search(37, zero, 0), Err(E::SearchLimit)));
    assert!(matches!(prefix.search(37, zero, 2), Err(E::SearchLimit)));
    let a = answer(&mut prefix.challenge(38, zero, &[0; 8]).unwrap());
    let b = answer(&mut control.challenge(38, zero, &[0; 8]).unwrap());
    assert_eq!(a, b);
}

#[test]
fn exact_input_cap_counts_nonce_and_query_but_commits_only_nonce() {
    // Three empty bootstrap records = 63; nonce frame = 29; query frame = 45.
    let mut caps = limits();
    caps.max_input_bytes = 136;
    let mut rejected = FullPrefix::new(b"", b"", b"", caps).unwrap();
    assert!(matches!(
        rejected.challenge(0, shape(1, 0, 0), &[0; 8]),
        Err(E::InputCap)
    ));
    assert_eq!(rejected.prefix_bytes(), 63);
    assert_eq!(rejected.next_sequence(), 0);
    caps.max_input_bytes = 137;
    let mut accepted = FullPrefix::new(b"", b"", b"", caps).unwrap();
    drop(accepted.challenge(0, shape(1, 0, 0), &[0; 8]).unwrap());
    assert_eq!(accepted.prefix_bytes(), 92);
    assert_eq!(accepted.next_sequence(), 1);
}

#[test]
fn tape_overread_is_atomic_and_large_shapes_remain_lazy() {
    let (mut prefix, _) = frozen_prefix();
    let mut tape = prefix.challenge(38, shape(1, 17, 0), &[0; 8]).unwrap();
    let mut control = tape.clone();
    let mut oversized = [0xaa; 18];
    assert_eq!(tape.read(&mut oversized), Err(E::ReadPastEnd));
    assert_eq!(oversized, [0xaa; 18]);
    assert_eq!(tape.remaining(), 17);
    assert_eq!(answer(&mut tape), answer(&mut control));
    let mut caps = limits();
    caps.max_raw_tape_bytes = 1 << 32;
    let mut large = FullPrefix::new(b"lazy", b"", b"", caps).unwrap();
    let mut tape = large.challenge(7, shape(1, 1 << 32, 0), &[0; 8]).unwrap();
    assert_eq!(tape.remaining(), 1 << 32);
    tape.read(&mut [0; 1]).unwrap();
    assert_eq!(tape.remaining(), (1 << 32) - 1);
}

#[test]
fn prefix_clones_and_discarded_tape_do_not_absorb_challenges() {
    let (mut a, _) = frozen_prefix();
    let mut b = a.clone();
    let mut first = a
        .challenge(37, shape(1, 64, 5), &74u64.to_le_bytes())
        .unwrap();
    let discarded = b
        .challenge(37, shape(1, 64, 5), &74u64.to_le_bytes())
        .unwrap();
    first.read(&mut [0; 64]).unwrap();
    drop(discarded);
    a.absorb_message(18, b"next prover message").unwrap();
    b.absorb_message(18, b"next prover message").unwrap();
    assert_eq!(
        answer(&mut a.challenge(38, shape(1, 17, 0), &[0; 8]).unwrap()),
        answer(&mut b.challenge(38, shape(1, 17, 0), &[0; 8]).unwrap())
    );
    b.absorb_message(19, b"fork").unwrap();
    assert_ne!(
        answer(&mut a.challenge(40, shape(1, 17, 0), &[0; 8]).unwrap()),
        answer(&mut b.challenge(40, shape(1, 17, 0), &[0; 8]).unwrap())
    );
}

#[test]
fn generic_namespace_prefix_uses_python_full_context_oracle_without_fs_records() {
    let bounds = PrefixLimits {
        max_payload_bytes: 200_000,
        max_input_bytes: 400_000,
        max_output_bytes: 4096,
    };
    for case in PREFIX_ORACLES {
        let context: Vec<u8> = (0..case.context_len)
            .map(|j| ((29 * j + 7) % 251) as u8)
            .collect();
        let mut prefix =
            FramedPrefix::new(case.namespace, b"t60/framed-prefix/v1", bounds).unwrap();
        prefix
            .absorb(Record::new(RecordTag::Header, 0, 0, &context).unwrap())
            .unwrap();
        // A context snapshot is reusable for setup addresses, with no fake root,
        // proof nonce or gate. The complete context bytes are absorbed once.
        let cached_context = prefix.clone();
        prefix
            .absorb(Record::new(RecordTag::Prover, 7, 0, b"matrix/entry/page").unwrap())
            .unwrap();
        let mut bytes = [0; 257];
        let mut tape = prefix.reader(257).unwrap();
        for chunk in bytes.chunks_mut(136) {
            tape.read(chunk).unwrap();
        }
        assert_eq!(bytes.as_slice(), hex(case.output));
        let mut shorter = [0; 17];
        prefix.reader(17).unwrap().read(&mut shorter).unwrap();
        assert_eq!(shorter.as_slice(), bytes.get(..17).unwrap());
        assert_eq!(tape.remaining(), 0);
        let mut reused = cached_context;
        reused
            .absorb(Record::new(RecordTag::Prover, 7, 0, b"matrix/entry/page").unwrap())
            .unwrap();
        let mut again = [0; 257];
        reused.reader(257).unwrap().read(&mut again).unwrap();
        assert_eq!(bytes, again);
        if let Some(last) = context.len().checked_sub(1) {
            let mut changed = context;
            *changed.get_mut(last).unwrap() ^= 1;
            let mut mutant =
                FramedPrefix::new(case.namespace, b"t60/framed-prefix/v1", bounds).unwrap();
            mutant
                .absorb(Record::new(RecordTag::Header, 0, 0, &changed).unwrap())
                .unwrap();
            mutant
                .absorb(Record::new(RecordTag::Prover, 7, 0, b"matrix/entry/page").unwrap())
                .unwrap();
            let mut actual = [0; 257];
            mutant.reader(257).unwrap().read(&mut actual).unwrap();
            assert_eq!(actual.as_slice(), hex(case.mutated));
            assert_ne!(actual, bytes);
        }
    }
}

#[test]
fn framed_prefix_cap_and_reader_errors_are_atomic() {
    let bounds = PrefixLimits {
        max_payload_bytes: 3,
        max_input_bytes: 48,
        max_output_bytes: 32,
    };
    let mut prefix = FramedPrefix::new(1, b"ctx", bounds).unwrap();
    prefix
        .absorb(Record::new(RecordTag::Header, 0, 0, b"abc").unwrap())
        .unwrap();
    assert_eq!(prefix.prefix_bytes(), 48);
    let mut expected = [0; 32];
    prefix.reader(32).unwrap().read(&mut expected).unwrap();
    assert_eq!(
        prefix.absorb(Record::new(RecordTag::Prover, 7, 0, b"").unwrap()),
        Err(E::InputCap)
    );
    assert_eq!(
        prefix.absorb(Record::new(RecordTag::Header, 0, 0, b"abcd").unwrap()),
        Err(E::PayloadCap)
    );
    assert!(matches!(prefix.reader(33), Err(E::OutputCap)));
    let mut unchanged = [0; 32];
    prefix.reader(32).unwrap().read(&mut unchanged).unwrap();
    assert_eq!(unchanged, expected);
    assert_eq!(prefix.prefix_bytes(), 48);
    let mut raw = prefix.reader(8).unwrap();
    let mut too_long = [0xaa; 9];
    assert_eq!(raw.read(&mut too_long), Err(E::ReadPastEnd));
    assert_eq!(too_long, [0xaa; 9]);
    assert_eq!(raw.remaining(), 8);
    let mut valid = [0; 8];
    raw.read(&mut valid).unwrap();
    assert_eq!(valid.as_slice(), expected.get(..8).unwrap());
    let mut caps = limits();
    caps.max_raw_tape_bytes = u64::MAX;
    assert!(matches!(
        FullPrefix::new(b"", b"", b"", caps),
        Err(E::LengthOverflow)
    ));
}
