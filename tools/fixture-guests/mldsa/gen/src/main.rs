//! Writes a deterministic batch of ML-DSA-44 (default) or, with the `p87` feature, ML-DSA-87 verification cases for
//! the mldsa fixture guest.
//!
//! usage: mldsa-batch-gen <out-dir> <N>     (1 <= N <= 256)
//!
//! For i in 0..N it derives a key pair from a fixed seed (SHAKE256 of a domain string and i), signs a fixed message
//! with deterministic ML-DSA.Sign (FIPS 204 Algorithm 2, empty context) and records the external-mu verification
//! case (pk, mu, sig) with mu = SHAKE256(SHAKE256(pk, 64) || 0x00 || 0x00 || M, 64) (FIPS 204 Algorithm 3 with
//! ctx = "", computed here independently and checked against ml-dsa's compute_mu). Every case is valid unless
//! MLDSA_CASES=mixed corrupts some indices on purpose (`case_of`). The expected result of every case is the native ml-dsa `verify_mu` result, and is checked
//! against the intent of the case.
//!
//! Outputs, in <out-dir>:
//!   batch.bin      u32 LE N, then N records pk || mu (64 B) || sig: the guest's input (ML-DSA-44: pk 1312 B,
//!                  sig 2420 B; ML-DSA-87: pk 2592 B, sig 4627 B)
//!   expected.json  N, valid_count, the bitmap as max(4, N/64) u64 words (bit i of word i/64 set iff case i verifies), and
//!                  one {index, case, valid} per case
//!   messages.bin   u32 LE N, then per case u32 LE length and the message M whose mu the case's record holds (the
//!                  linked guests' message area, specs/nullstar/mldsa.md V15)
//!   tr.bin         per case tr = SHAKE256(pk, 64) of the case's pk (the linked records' tr field)
//!
//! An optional third argument L gives every message an average length of L bytes (=L: exactly L bytes, the
//! fixed-length message variant's records, V17): case i's length is L/2 plus a
//! derived value below L (so lengths vary, averaging L), the fixed prefix then derived bytes. Without it the
//! messages are the short fixed-format ones the mldsa-batch fixtures were built with.
use ml_dsa::common::array::Array;
use ml_dsa::{EncodedSignature, EncodedVerifyingKey, ExpandedSigningKey, Signature, VerifyingKey};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use std::path::PathBuf;

#[cfg(not(feature = "p87"))]
mod param {
    pub type P = ml_dsa::MlDsa44;
    pub const NAME: &str = "ML-DSA-44";
    pub const PK: usize = 1312;
    pub const SIG: usize = 2420;
    /// The hint section is ω index bytes followed by k cumulative counts.
    pub const OMEGA: usize = 80;
    pub const K: usize = 4;
    /// The length of c~ (lambda / 4 bytes), where z starts.
    pub const LAMBDA_BYTES: usize = 32;
    /// gamma1 = 2^17: z coefficients are 18-bit fields, the first is byte 0, byte 1 and the low 2 bits of byte 2.
    pub const Z_TOP_MASK: u8 = 0x03;
}
#[cfg(feature = "p87")]
mod param {
    pub type P = ml_dsa::MlDsa87;
    pub const NAME: &str = "ML-DSA-87";
    pub const PK: usize = 2592;
    pub const SIG: usize = 4627;
    pub const OMEGA: usize = 75;
    pub const K: usize = 8;
    pub const LAMBDA_BYTES: usize = 64;
    /// gamma1 = 2^19: 20-bit fields, the first is byte 0, byte 1 and the low 4 bits of byte 2.
    pub const Z_TOP_MASK: u8 = 0x0F;
}
use param::{K, LAMBDA_BYTES, NAME, OMEGA, P, PK, SIG, Z_TOP_MASK};
const MU: usize = 64;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Case {
    Valid,
    /// A flipped bit in c~: the signature decodes, the full verification runs and rejects at the final comparison.
    FlippedSigByte,
    /// mu of a different message than the one signed: full verification, rejected.
    WrongMessage,
    /// The verifying key of the next seed: full verification, rejected.
    WrongKey,
    /// The first hint count above ω: sigDecode (HintBitUnpack) rejects.
    MalformedHint,
    /// The first z coefficient encoded as gamma1 (all-zero field): ||z||∞ >= gamma1 - beta, sigDecode rejects.
    ZOutOfRange,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Case::Valid => "valid",
            Case::FlippedSigByte => "flipped-sig-byte",
            Case::WrongMessage => "wrong-message",
            Case::WrongKey => "wrong-key",
            Case::MalformedHint => "malformed-hint",
            Case::ZOutOfRange => "z-out-of-range",
        }
    }
}

/// Five of every sixteen cases are invalid, at fixed positions (N = 1 is one valid case; N = 4 has one invalid).
/// Case i: every case valid (the benchmark batches: N signatures are N valid ones), unless MLDSA_CASES=mixed asks for
/// the test mix, which makes cases 3, 6, 9, 12 and 15 of every 16 invalid, one way each.
fn case_of(i: usize) -> Case {
    if std::env::var("MLDSA_CASES").as_deref() != Ok("mixed") {
        return Case::Valid;
    }
    match i % 16 {
        3 => Case::FlippedSigByte,
        6 => Case::WrongMessage,
        9 => Case::MalformedHint,
        12 => Case::ZOutOfRange,
        15 => Case::WrongKey,
        _ => Case::Valid,
    }
}

fn shake256(parts: &[&[u8]], out: &mut [u8]) {
    let mut h = sha3::Shake256::default();
    for p in parts {
        h.update(p);
    }
    h.finalize_xof().read(out);
}

fn derive(label: &str, i: usize, out: &mut [u8]) {
    shake256(&[b"nullstar/mldsa-batch/v1/", label.as_bytes(), &(i as u32).to_le_bytes()], out);
}

fn key(i: usize) -> ExpandedSigningKey<P> {
    let mut seed = [0u8; 32];
    derive("seed", i, &mut seed);
    ExpandedSigningKey::from_seed(&Array::from(seed))
}

thread_local! {
    /// Every message exactly the given length (`=L`).
    static FIXED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn message(i: usize, avg: Option<usize>) -> Vec<u8> {
    let mut m = format!("nullstar {NAME} batch message {i}: ").into_bytes();
    let len = match avg {
        None => m.len() + 32,
        Some(l) if FIXED.with(|f| f.get()) => l,
        Some(l) => {
            let mut r = [0u8; 4];
            derive("msg-len", i, &mut r);
            (l / 2 + (u32::from_le_bytes(r) as usize % l.max(1))).max(m.len())
        }
    };
    let mut tail = vec![0u8; len - m.len()];
    derive("msg", i, &mut tail);
    m.extend_from_slice(&tail);
    m
}

/// FIPS 204 Algorithm 3 lines 6-7 with ctx = "": tr = H(pk, 64), mu = H(tr || IntegerToBytes(0,1) || IntegerToBytes(|ctx|,1) || ctx || M, 64).
fn external_mu(pk: &[u8], m: &[u8]) -> [u8; MU] {
    let mut tr = [0u8; 64];
    shake256(&[pk], &mut tr);
    let mut mu = [0u8; MU];
    shake256(&[&tr, &[0u8], &[0u8], m], &mut mu);
    mu
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 && args.len() != 4 {
        eprintln!("usage: mldsa-batch-gen <out-dir> <N> [average message bytes]");
        std::process::exit(2);
    }
    let out = PathBuf::from(&args[1]);
    let n: usize = args[2].parse().expect("N");
    let fixed = args.get(3).is_some_and(|a| a.starts_with('='));
    let avg: Option<usize> = args.get(3).map(|a| a.trim_start_matches('=').parse().expect("average message bytes"));
    FIXED.with(|f| f.set(fixed));
    let mut messages = (n as u32).to_le_bytes().to_vec();
    let mut trs = Vec::with_capacity(64 * n);
    assert!((1..=8192).contains(&n), "N must be in 1..=8192 (the mldsa-batch guest's bitmap has 256 bits, so N <= 256 there)");
    std::fs::create_dir_all(&out).expect("out dir");

    let mut batch = Vec::with_capacity(4 + n * (PK + MU + SIG));
    batch.extend_from_slice(&(n as u32).to_le_bytes());
    let mut bitmap = vec![0u64; n.div_ceil(64).max(4)];
    let mut valid_count = 0u32;
    let mut cases = Vec::new();
    for i in 0..n {
        let case = case_of(i);
        let sk = key(i);
        let vk = sk.verifying_key();
        let m = message(i, avg);
        let sig = sk.sign_deterministic(&m, b"").expect("sign");
        // The external mu, checked against ml-dsa's own construction and against the regular verification.
        let mu = external_mu(&vk.encode(), &m);
        let mu_lib = vk.compute_mu(|h| {
            ml_dsa::signature::digest::Update::update(h, &m);
            Ok(())
        }, b"").expect("compute_mu");
        assert_eq!(mu_lib.as_slice(), &mu[..], "external mu {i}");
        assert!(vk.verify_with_context(&m, b"", &sig), "the honest signature {i} must verify");

        let mut pk_bytes = vk.encode().as_slice().to_vec();
        let mut mu_bytes = mu;
        let mut record_m = m.clone();
        let mut sig_bytes = sig.encode().as_slice().to_vec();
        match case {
            Case::Valid => {}
            Case::FlippedSigByte => sig_bytes[5] ^= 0x01,
            Case::WrongMessage => {
                record_m = message(i + 1_000_000, avg);
                mu_bytes = external_mu(&pk_bytes, &record_m);
            }
            Case::WrongKey => pk_bytes = key(i + 1).verifying_key().encode().as_slice().to_vec(),
            Case::MalformedHint => sig_bytes[SIG - K] = (OMEGA + 1) as u8,
            Case::ZOutOfRange => {
                sig_bytes[LAMBDA_BYTES] = 0;
                sig_bytes[LAMBDA_BYTES + 1] = 0;
                sig_bytes[LAMBDA_BYTES + 2] &= !Z_TOP_MASK;
            }
        }
        // The expected result: ml-dsa's verify_mu on exactly the bytes the guest receives, as the guest calls it.
        let valid = {
            let vk = VerifyingKey::<P>::decode(&EncodedVerifyingKey::<P>::try_from(&pk_bytes[..]).unwrap());
            match Signature::<P>::decode(&EncodedSignature::<P>::try_from(&sig_bytes[..]).unwrap()) {
                Some(s) => vk.verify_mu(&Array::from(mu_bytes), &s),
                None => false,
            }
        };
        assert_eq!(valid, case == Case::Valid, "case {i} ({}) has the wrong result", case.name());
        if matches!(case, Case::MalformedHint | Case::ZOutOfRange) {
            assert!(Signature::<P>::try_from(&sig_bytes[..]).is_err(), "case {i} must fail sigDecode");
        }
        if valid {
            bitmap[i / 64] |= 1 << (i % 64);
            valid_count += 1;
        }
        batch.extend_from_slice(&pk_bytes);
        batch.extend_from_slice(&mu_bytes);
        batch.extend_from_slice(&sig_bytes);
        // The record's mu is its message's under its pk, except for the wrong key (mu of the signer's key).
        assert_eq!(external_mu(&pk_bytes, &record_m) == mu_bytes, case != Case::WrongKey, "case {i}: mu and message");
        let mut tr = [0u8; 64];
        shake256(&[&pk_bytes], &mut tr);
        trs.extend_from_slice(&tr);
        messages.extend_from_slice(&(record_m.len() as u32).to_le_bytes());
        messages.extend_from_slice(&record_m);
        cases.push(serde_json::json!({"index": i, "case": case.name(), "valid": valid}));
    }
    std::fs::write(out.join("batch.bin"), &batch).expect("batch.bin");
    std::fs::write(out.join("messages.bin"), &messages).expect("messages.bin");
    std::fs::write(out.join("tr.bin"), &trs).expect("tr.bin");
    let expected = serde_json::json!({
        "scheme": format!("{NAME} (FIPS 204), external mu, ctx = \"\", ml-dsa 0.1.2"),
        "n": n, "valid_count": valid_count, "bitmap": bitmap, "cases": cases,
    });
    std::fs::write(out.join("expected.json"), serde_json::to_vec_pretty(&expected).unwrap()).expect("expected.json");
    eprintln!("{n} cases ({valid_count} valid), {} bytes -> {}", batch.len(), out.display());
}
