//! Known-answer vectors, constant derivations and independent oracles for the inline semantics. The differential
//! tests against Jolt's tracer at the pin live in an external harness.

use super::secp256k1::{self as k1, Modulus, U256, N, P};
use super::*;
use std::collections::BTreeMap;

/// splitmix64: a small deterministic generator for the property tests.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn u256(&mut self) -> U256 {
        [self.next(), self.next(), self.next(), self.next()]
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A flat word-addressed RAM for driving [`execute`] (unwritten words read as zero).
#[derive(Default, Clone)]
struct Ram(BTreeMap<u64, u64>);

impl InlineMemory for Ram {
    fn load(&mut self, address: u64) -> Result<u64, InlineFault> {
        Ok(self.0.get(&address).copied().unwrap_or(0))
    }

    fn store(&mut self, address: u64, value: u64) -> Result<(), InlineFault> {
        self.0.insert(address, value);
        Ok(())
    }
}

/// Memory that refuses every access.
struct Refuse;

impl InlineMemory for Refuse {
    fn load(&mut self, address: u64) -> Result<u64, InlineFault> {
        Err(InlineFault::Memory { address })
    }

    fn store(&mut self, address: u64, _: u64) -> Result<(), InlineFault> {
        Err(InlineFault::Memory { address })
    }
}

impl Ram {
    fn put(&mut self, base: u64, words: &[u64]) {
        for (i, &w) in words.iter().enumerate() {
            self.0.insert(base + 8 * i as u64, w);
        }
    }

    fn get(&self, base: u64, n: usize) -> Vec<u64> {
        (0..n).map(|i| self.0.get(&(base + 8 * i as u64)).copied().unwrap_or(0)).collect()
    }

    /// Encode the inline with rs1 = x10, rs2 = x11, rs3 = x12, decode it as a dispatcher would, and execute it.
    fn run(&mut self, kind: InlineKind, regs: &[u64; 32]) -> Result<Effect, InlineFault> {
        let (opcode, f3, f7) = kind.key();
        let word = opcode | 12 << 7 | f3 << 12 | 10 << 15 | 11 << 20 | f7 << 25;
        assert_eq!(InlineKind::decode(word), Some(kind));
        let (r1, r2, r3) = InlineKind::operand_registers(word);
        let ops = InlineOperands { rs1: regs[r1 as usize], rs2: regs[r2 as usize], rs3: regs[r3 as usize] };
        execute(kind, ops, self)
    }
}

/// x10 = S, x11 = B, x12 = C.
fn regs(s: u64, b: u64, c: u64) -> [u64; 32] {
    let mut r = [0; 32];
    (r[10], r[11], r[12]) = (s, b, c);
    r
}

// ---------------------------------------------------------------------------------------------------------------
// Keccak

#[test]
fn keccak_constants_match_fips202_tables() {
    // FIPS 202 Table 2 (ρ offsets) as r[x][y], and the first, second and last round constants.
    let table: [[u32; 5]; 5] =
        [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]];
    for (x, column) in table.iter().enumerate() {
        for (y, &r) in column.iter().enumerate() {
            assert_eq!(keccak::RHO[x + 5 * y], r, "rho[{x}][{y}]");
        }
    }
    assert_eq!(keccak::ROUND_CONSTANTS[0], 0x0000_0000_0000_0001);
    assert_eq!(keccak::ROUND_CONSTANTS[1], 0x0000_0000_0000_8082);
    assert_eq!(keccak::ROUND_CONSTANTS[23], 0x8000_0000_8000_8008);
}

/// Keccak sponge with rate 136 bytes through the absorb inline; `pad` is 0x01 (Keccak-256) or 0x06 (SHA3-256).
fn keccak_sponge(msg: &[u8], pad: u8) -> [u8; 32] {
    let (s, b) = (0x1000, 0x2000);
    let mut ram = Ram::default();
    let mut padded = msg.to_vec();
    padded.push(pad);
    while !padded.len().is_multiple_of(136) {
        padded.push(0);
    }
    *padded.last_mut().unwrap() |= 0x80;
    for chunk in padded.chunks(136) {
        let words: Vec<u64> = chunk.chunks(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect();
        ram.put(b, &words);
        ram.run(InlineKind::Keccak256AbsorbPermute, &regs(s, b, 0)).unwrap();
    }
    let lanes = ram.get(s, 4);
    let mut out = [0u8; 32];
    for (i, lane) in lanes.iter().enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&lane.to_le_bytes());
    }
    out
}

#[test]
fn keccak256_known_answers() {
    assert_eq!(hex(&keccak_sponge(b"", 0x01)), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
    assert_eq!(hex(&keccak_sponge(b"abc", 0x01)), "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45");
    // FIPS 202 SHA3-256("abc") (domain bits 01): the same permutation under the other padding.
    assert_eq!(hex(&keccak_sponge(b"abc", 0x06)), "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532");
}

#[test]
fn keccak_permute_equals_absorb_of_zero_block() {
    let mut rng = Rng(1);
    let state: [u64; 25] = core::array::from_fn(|_| rng.next());
    let mut a = Ram::default();
    a.put(0x100, &state);
    a.put(0x400, &[0; 17]);
    let mut b = a.clone();
    a.run(InlineKind::Keccak256Permute, &regs(0x100, 0x400, 0)).unwrap();
    b.run(InlineKind::Keccak256AbsorbPermute, &regs(0x100, 0x400, 0)).unwrap();
    assert_eq!(a.get(0x100, 25), b.get(0x100, 25));
}

#[test]
fn keccak_absorb_with_aliased_block_reads_the_old_state() {
    // S = B: lanes 0..16 are XORed with themselves (pre-state reads), so they enter the permutation as zero.
    let mut rng = Rng(2);
    let state: [u64; 25] = core::array::from_fn(|_| rng.next());
    let mut ram = Ram::default();
    ram.put(0x100, &state);
    ram.run(InlineKind::Keccak256AbsorbPermute, &regs(0x100, 0x100, 0)).unwrap();
    let mut expect = state;
    expect[..17].fill(0);
    keccak::keccak_f1600(&mut expect);
    assert_eq!(ram.get(0x100, 25), expect);
}

// ---------------------------------------------------------------------------------------------------------------
// SHA-256

fn icbrt(x: u128) -> u128 {
    let (mut lo, mut hi) = (0u128, 1u128 << 43);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if mid * mid * mid <= x {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn isqrt(x: u128) -> u128 {
    let (mut lo, mut hi) = (0u128, 1u128 << 64);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if mid.checked_mul(mid).is_some_and(|m| m <= x) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn primes(n: usize) -> Vec<u128> {
    (2u128..).filter(|&p| (2..p).take_while(|d| d * d <= p).all(|d| p % d != 0)).take(n).collect()
}

#[test]
fn sha256_constants_are_the_fractional_roots_of_primes() {
    for (i, p) in primes(64).into_iter().enumerate() {
        assert_eq!(sha256::K[i], icbrt(p << 96) as u32, "K[{i}]");
    }
    for (i, p) in primes(8).into_iter().enumerate() {
        assert_eq!(sha256::IV[i], isqrt(p << 64) as u32, "IV[{i}]");
    }
}

/// SHA-256 through the inlines: SHA256_INIT for the first block, SHA256 for the rest; the block is raw bytes.
fn sha256_via_inlines(msg: &[u8]) -> [u8; 32] {
    let (s, b) = (0x1000, 0x2000);
    let mut ram = Ram::default();
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&(8 * msg.len() as u64).to_be_bytes());
    for (i, chunk) in padded.chunks(64).enumerate() {
        let words: Vec<u64> = chunk.chunks(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect();
        ram.put(b, &words);
        let inline = if i == 0 { InlineKind::Sha256InitCompress } else { InlineKind::Sha256Compress };
        ram.run(inline, &regs(s, b, 0)).unwrap();
    }
    let mut out = [0u8; 32];
    for (i, word) in ram.get(s, 4).into_iter().enumerate() {
        out[8 * i..8 * i + 4].copy_from_slice(&(word as u32).to_be_bytes());
        out[8 * i + 4..8 * i + 8].copy_from_slice(&((word >> 32) as u32).to_be_bytes());
    }
    out
}

#[test]
fn sha256_known_answers() {
    assert_eq!(hex(&sha256_via_inlines(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(hex(&sha256_via_inlines(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(
        hex(&sha256_via_inlines(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn sha256_init_ignores_the_old_state() {
    let mut a = Ram::default();
    a.put(0x2000, &[7; 8]);
    let mut b = a.clone();
    b.put(0x1000, &[u64::MAX; 4]);
    let ea = a.run(InlineKind::Sha256InitCompress, &regs(0x1000, 0x2000, 0)).unwrap();
    b.run(InlineKind::Sha256InitCompress, &regs(0x1000, 0x2000, 0)).unwrap();
    assert_eq!(a.get(0x1000, 4), b.get(0x1000, 4));
    assert!(ea.reads().all(|(addr, _)| addr >= 0x2000));
}

// ---------------------------------------------------------------------------------------------------------------
// BLAKE2b

#[test]
fn blake2b_iv_is_the_sha512_iv() {
    // IV[i] = frac(sqrt(p_i))·2^64: check s² ≤ p·2^128 < (s + 1)² for s = floor(sqrt(p))·2^64 + IV[i].
    for (i, p) in primes(8).into_iter().enumerate() {
        let s: U256 = [blake2b::IV[i], isqrt(p) as u64, 0, 0];
        let s1: U256 = [blake2b::IV[i].wrapping_add(1), isqrt(p) as u64 + (blake2b::IV[i] == u64::MAX) as u64, 0, 0];
        let target = [0, 0, p as u64, 0, 0, 0, 0, 0];
        let le = |a: &[u64; 8], b: &[u64; 8]| a.iter().rev().cmp(b.iter().rev()) != core::cmp::Ordering::Greater;
        assert!(le(&k1::mul_wide(&s, &s), &target), "IV[{i}] too large");
        assert!(!le(&k1::mul_wide(&s1, &s1), &target), "IV[{i}] too small");
    }
}

/// BLAKE2b-512 of a message of at most 128 bytes through the inline (unkeyed, one block).
fn blake2b_512_one_block(msg: &[u8]) -> [u8; 64] {
    assert!(msg.len() <= 128);
    let (s, b) = (0x1000, 0x2000);
    let mut ram = Ram::default();
    let mut h = blake2b::IV;
    h[0] ^= 0x0101_0040; // digest length 64, key length 0, fanout 1, depth 1
    ram.put(s, &h);
    let mut block = [0u8; 128];
    block[..msg.len()].copy_from_slice(msg);
    let mut words: Vec<u64> = block.chunks(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect();
    words.extend_from_slice(&[msg.len() as u64, 1]);
    ram.put(b, &words);
    ram.run(InlineKind::Blake2bCompress, &regs(s, b, 0)).unwrap();
    let mut out = [0u8; 64];
    for (i, w) in ram.get(s, 8).into_iter().enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn blake2b_known_answers() {
    // RFC 7693 Appendix A, and the empty message.
    assert_eq!(
        hex(&blake2b_512_one_block(b"abc")),
        "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1\
         7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
    );
    assert_eq!(
        hex(&blake2b_512_one_block(b"")),
        "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419\
         d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce"
    );
}

#[test]
fn blake2_flag_word_is_negated_not_tested() {
    // Jolt XORs 0 − f into v14: f = 0 and f = 1 are RFC 7693's two cases; f = 2 XORs 2^64 − 2.
    let mut rng = Rng(3);
    let h: [u64; 8] = core::array::from_fn(|_| rng.next());
    let m: [u64; 16] = core::array::from_fn(|_| rng.next());
    for f in [0u64, 1, 2, u64::MAX, 1 << 63] {
        let mut ram = Ram::default();
        ram.put(0x100, &h);
        ram.put(0x400, &m);
        ram.put(0x480, &[77, f]);
        ram.run(InlineKind::Blake2bCompress, &regs(0x100, 0x400, 0)).unwrap();
        let mut expect = h;
        blake2b::compress(&mut expect, &m, [77, 0], [f.wrapping_neg(), 0]);
        assert_eq!(ram.get(0x100, 8), expect, "f = {f}");
    }
    let (mut final_rfc, mut final_jolt) = (h, h);
    blake2b::compress(&mut final_rfc, &m, [5, 0], [u64::MAX, 0]);
    blake2b::compress(&mut final_jolt, &m, [5, 0], [1u64.wrapping_neg(), 0]);
    assert_eq!(final_rfc, final_jolt);
}

// ---------------------------------------------------------------------------------------------------------------
// BLAKE3

#[test]
fn blake3_iv_is_the_sha256_iv_and_the_message_schedule_a_permutation() {
    assert_eq!(blake3::IV, sha256::IV);
    let mut hit = [false; 16];
    for &i in &blake3::MSG_PERMUTATION {
        hit[i] = true;
    }
    assert!(hit.iter().all(|&h| h));
}

/// Little-endian 8-byte words of `bytes` (a multiple of 8 long).
fn le_words(bytes: &[u8]) -> Vec<u64> {
    bytes.chunks(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect()
}

fn cv_bytes(cv: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in cv.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// One compression through BLAKE3_INLINE: `block` holds at most 64 bytes (zero-padded), its length is the block
/// length; t is the counter.
fn blake3_inline(ram: &mut Ram, cv: &[u32; 8], block: &[u8], t: u64, flags: u32) -> [u32; 8] {
    let (s, b) = (0x1000, 0x2000);
    let mut padded = [0u8; blake3::BLOCK_LEN];
    padded[..block.len()].copy_from_slice(block);
    let mut words = le_words(&padded);
    words.extend_from_slice(&[t, block.len() as u64 | (flags as u64) << 32]);
    ram.put(s, &pairs::<4>(cv));
    ram.put(b, &words);
    ram.run(InlineKind::Blake3Compress, &regs(s, b, 0)).unwrap();
    halves(&ram.get(s, 4))
}

/// The chaining value of one chunk (spec §2.4): its blocks in order, CHUNK_START on the first, CHUNK_END (and ROOT
/// for a one-chunk input) on the last; an empty input is one empty block.
fn blake3_chunk(ram: &mut Ram, key: &[u32; 8], mode: u32, chunk: &[u8], index: u64, root: bool) -> [u32; 8] {
    let blocks: Vec<&[u8]> = if chunk.is_empty() { vec![chunk] } else { chunk.chunks(blake3::BLOCK_LEN).collect() };
    let mut cv = *key;
    for (i, block) in blocks.iter().enumerate() {
        let mut flags = mode;
        if i == 0 {
            flags |= blake3::CHUNK_START;
        }
        if i + 1 == blocks.len() {
            flags |= blake3::CHUNK_END | if root { blake3::ROOT } else { 0 };
        }
        cv = blake3_inline(ram, &cv, block, index, flags);
    }
    cv
}

/// The chaining value of a subtree (spec §2.5): the left subtree takes the largest power-of-two number of chunks
/// that leaves at least one byte for the right; a parent node compresses left ‖ right under the key.
fn blake3_subtree(ram: &mut Ram, key: &[u32; 8], mode: u32, input: &[u8], first: u64, root: bool) -> [u32; 8] {
    if input.len() <= blake3::CHUNK_LEN {
        return blake3_chunk(ram, key, mode, input, first, root);
    }
    let whole = (input.len() - 1) / blake3::CHUNK_LEN;
    let left_chunks = 1usize << (usize::BITS - 1 - whole.leading_zeros());
    let (left, right) = input.split_at(left_chunks * blake3::CHUNK_LEN);
    let mut block = cv_bytes(&blake3_subtree(ram, key, mode, left, first, false)).to_vec();
    block.extend_from_slice(&cv_bytes(&blake3_subtree(ram, key, mode, right, first + left_chunks as u64, false)));
    blake3_inline(ram, key, &block, 0, mode | blake3::PARENT | if root { blake3::ROOT } else { 0 })
}

/// BLAKE3's 32-byte hash (or keyed hash) of `input`, every compression through BLAKE3_INLINE.
fn blake3_via_inline(input: &[u8], key: Option<&[u8; 32]>) -> [u8; 32] {
    let (key, mode) = match key {
        Some(k) => (halves(&le_words(k)), blake3::KEYED_HASH),
        None => (blake3::IV, 0),
    };
    cv_bytes(&blake3_subtree(&mut Ram::default(), &key, mode, input, 0, true))
}

const BLAKE3_TEST_KEY: &[u8; 32] = b"whats the Elvish word for friend";

#[test]
fn blake3_known_answers() {
    // The BLAKE3 team's test vectors (BLAKE3 repository, test_vectors/test_vectors.json at tag 1.8.2): input byte i
    // is i mod 251; keyed_hash uses BLAKE3_TEST_KEY; the first 32 output bytes. Lengths cover one block, several
    // blocks, and trees of two, three and four chunks.
    let vectors = [
        (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"),
        (1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213", "6d7878dfff2f485635d39013278ae14f1454b8c0a3a2d34bc1ab38228a80c95b"),
        (63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b", "bb1eb5d4afa793c1ebdd9fb08def6c36d10096986ae0cfe148cd101170ce37ae"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98", "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6"),
        (65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee", "c0a4edefa2d2accb9277c371ac12fcdbb52988a86edc54f0716e1591b4326e72"),
        (1023, "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11", "c951ecdf03288d0fcc96ee3413563d8a6d3589547f2c2fb36d9786470f1b9d6e"),
        (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7", "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4"),
        (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444", "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69"),
        (2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a", "879cf1fa2ea0e79126cb1063617a05b6ad9d0b696d0d757cf053439f60a99dd1"),
        (2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030", "9f29700902f7c86e514ddc4df1e3049f258b2472b6dd5267f61bf13983b78dd5"),
        (3072, "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2", "044a0e7b172a312dc02a4c9a818c036ffa2776368d7f528268d2e6b5df191770"),
        (3073, "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3", "68dede9bef00ba89e43f31a6825f4cf433389fedae75c04ee9f0cf16a427c95a"),
    ];
    for (len, hash, keyed_hash) in vectors {
        let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        assert_eq!(hex(&blake3_via_inline(&input, None)), hash, "hash of {len} bytes");
        assert_eq!(hex(&blake3_via_inline(&input, Some(BLAKE3_TEST_KEY))), keyed_hash, "keyed_hash of {len} bytes");
    }
}

#[test]
fn blake3_full_compression_output_is_the_root_output_block() {
    // A one-block input's root compression yields the first 64 bytes of the extended output (spec §2.6); the same
    // test vectors, lengths 0 and 64.
    for (len, xof) in [
        (0usize, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262e00f03e7b69af26b7faaf09fcd333050338ddfe085b8cc869ca98b206c08243a"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98fc9cc56cb831ffe33ea8e7e1d1df09b26efd2767670066aa82d023b1dfe8ab1b"),
    ] {
        let mut block = [0u8; 64];
        block[..len].iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        let m: [u32; 16] = halves(&le_words(&block));
        let flags = blake3::CHUNK_START | blake3::CHUNK_END | blake3::ROOT;
        let out = blake3::compress(&blake3::IV, &m, 0, len as u32, flags);
        let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(hex(&bytes), xof, "{len} bytes");
    }
}

#[test]
fn blake3_keyed64_is_the_keyed_hash_of_64_bytes() {
    // The test vector of length 64 (input byte i is i), key at C, the first half at S, the second half at B.
    let input: Vec<u8> = (0..64).collect();
    let (s, b, c) = (0x1000, 0x2000, 0x3000);
    let mut ram = Ram::default();
    ram.put(c, &le_words(BLAKE3_TEST_KEY));
    ram.put(s, &le_words(&input[..32]));
    ram.put(b, &le_words(&input[32..]));
    let effect = ram.run(InlineKind::Blake3Keyed64, &regs(s, b, c)).unwrap();
    assert_eq!(hex(&cv_bytes(&halves(&ram.get(c, 4)))), "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6");
    assert_eq!((ram.get(s, 4), ram.get(b, 4)), (le_words(&input[..32]), le_words(&input[32..])));
    let read_order: Vec<u64> = effect.reads().map(|(a, _)| a).collect();
    let expect: Vec<u64> = [c, s, b].iter().flat_map(|&p| (0..4).map(move |i| p + 8 * i)).collect();
    assert_eq!(read_order, expect);

    // Random operands: one compression of the key with t = 0, block length 64 and flags 27, which is not the
    // parent-node compression (flags PARENT = 4).
    let mut rng = Rng(11);
    for _ in 0..50 {
        let words: Vec<u64> = (0..12).map(|_| rng.next()).collect();
        let mut ram = Ram::default();
        ram.put(c, &words[..4]);
        ram.put(s, &words[4..8]);
        ram.put(b, &words[8..]);
        ram.run(InlineKind::Blake3Keyed64, &regs(s, b, c)).unwrap();
        let key: [u32; 8] = halves(&words[..4]);
        let block: [u32; 16] = halves(&words[4..]);
        assert_eq!(halves::<8>(&ram.get(c, 4)), blake3::compress_cv(&key, &block, 0, 64, 27));
        assert_ne!(halves::<8>(&ram.get(c, 4)), blake3::compress_cv(&key, &block, 0, 64, blake3::PARENT));
    }
}

#[test]
fn blake3_aliased_operands_read_the_old_memory() {
    let mut rng = Rng(12);
    let words: Vec<u64> = (0..12).map(|_| rng.next()).collect();
    // BLAKE3 with S = B: the chaining value is the block's first 32 bytes; the counter and length/flags follow at S+64.
    let mut ram = Ram::default();
    ram.put(0x1000, &words);
    ram.run(InlineKind::Blake3Compress, &regs(0x1000, 0x1000, 0)).unwrap();
    let expect = blake3::compress_cv(&halves(&words[..4]), &halves(&words[..8]), words[8], words[9] as u32, (words[9] >> 32) as u32);
    assert_eq!(ram.get(0x1000, 4), pairs::<4>(&expect).to_vec());
    assert_eq!(ram.get(0x1020, 8), words[4..].to_vec());
    // BLAKE3_KEYED64 with S = C: `left` is the key.
    let mut ram = Ram::default();
    ram.put(0x1000, &words[..4]);
    ram.put(0x2000, &words[4..8]);
    ram.run(InlineKind::Blake3Keyed64, &regs(0x1000, 0x2000, 0x1000)).unwrap();
    let block: Vec<u64> = words[..4].iter().chain(&words[4..8]).copied().collect();
    let expect = blake3::compress_cv(&halves(&words[..4]), &halves(&block), 0, 64, 27);
    assert_eq!(ram.get(0x1000, 4), pairs::<4>(&expect).to_vec());
}

// ---------------------------------------------------------------------------------------------------------------
// secp256k1

fn add_c(m: &Modulus) -> [u64; 5] {
    let mut out = [0u64; 5];
    let mut carry = 0u128;
    for (i, o) in out.iter_mut().enumerate() {
        let t = m.m.get(i).copied().unwrap_or(0) as u128 + m.c.get(i).copied().unwrap_or(0) as u128 + carry;
        *o = t as u64;
        carry = t >> 64;
    }
    out
}

#[test]
fn secp256k1_moduli_are_2_256_minus_c_and_pass_fermat() {
    for md in [&P, &N] {
        assert_eq!(add_c(md), [0, 0, 0, 0, 1]);
        let mut e = md.m;
        e[0] -= 1;
        for base in [2u64, 3, 5, 7] {
            assert_eq!(k1::pow_mod(&[base, 0, 0, 0], &e, md), [1, 0, 0, 0]);
        }
    }
}

/// Bit-serial a·b mod m (double and add with one conditional subtraction per step), independent of `divrem`.
fn slow_mul_mod(a: &U256, b: &U256, md: &Modulus) -> U256 {
    let add_mod = |x: &U256, y: &U256| -> U256 {
        let mut s = [0u64; 5];
        let mut carry = 0u128;
        for i in 0..4 {
            let t = x[i] as u128 + y[i] as u128 + carry;
            s[i] = t as u64;
            carry = t >> 64;
        }
        s[4] = carry as u64;
        let m5 = [md.m[0], md.m[1], md.m[2], md.m[3], 0];
        if s.iter().rev().cmp(m5.iter().rev()) != core::cmp::Ordering::Less {
            let mut borrow = 0i128;
            for i in 0..5 {
                let t = s[i] as i128 - m5[i] as i128 + borrow;
                s[i] = t as u64;
                borrow = if t < 0 { -1 } else { 0 };
            }
        }
        [s[0], s[1], s[2], s[3]]
    };
    let (a, b) = (k1::reduce(a, md), k1::reduce(b, md));
    let mut acc = [0u64; 4];
    for bit in (0..256).rev() {
        acc = add_mod(&acc, &acc);
        if (b[bit / 64] >> (bit % 64)) & 1 == 1 {
            acc = add_mod(&acc, &a);
        }
    }
    acc
}

fn edge_values(md: &Modulus) -> Vec<U256> {
    let mut m_minus_1 = md.m;
    m_minus_1[0] -= 1;
    let mut m_plus_1 = md.m;
    m_plus_1[0] += 1;
    vec![[0; 4], [1, 0, 0, 0], [2, 0, 0, 0], m_minus_1, md.m, m_plus_1, [u64::MAX; 4], [0, 0, 0, 1 << 63], [u64::MAX, 0, 0, 0]]
}

/// a·b = w·m + c as 512-bit integers.
fn check_quotient(a: &U256, b: &U256, c: &U256, w: &U256, md: &Modulus) {
    let mut rhs = k1::mul_wide(w, &md.m);
    let mut carry = 0u128;
    for (i, r) in rhs.iter_mut().enumerate() {
        let t = *r as u128 + c.get(i).copied().unwrap_or(0) as u128 + carry;
        *r = t as u64;
        carry = t >> 64;
    }
    assert_eq!(carry, 0);
    assert_eq!(k1::mul_wide(a, b), rhs);
}

#[test]
fn secp256k1_mul_matches_the_bit_serial_oracle_and_its_quotient_is_exact() {
    let mut rng = Rng(4);
    for md in [&P, &N] {
        let mut inputs = edge_values(md);
        inputs.extend((0..40).map(|_| rng.u256()));
        for a in &inputs {
            for b in &inputs {
                match k1::mul(a, b, md) {
                    Ok((c, w)) => {
                        assert_eq!(c, slow_mul_mod(a, b, md));
                        check_quotient(a, b, &c, &w, md);
                    }
                    Err(e) => {
                        assert_eq!(e, k1::SecpFault::QuotientOverflow);
                        // floor(a·b / m) ≥ 2^256 ⇔ a·b ≥ 2^256·m.
                        let ab = k1::mul_wide(a, b);
                        let bound = [0, 0, 0, 0, md.m[0], md.m[1], md.m[2], md.m[3]];
                        assert!(ab.iter().rev().cmp(bound.iter().rev()) != core::cmp::Ordering::Less);
                    }
                }
            }
        }
        // Canonical operands never overflow.
        let mut top = md.m;
        top[0] -= 1;
        assert!(k1::mul(&top, &top, md).is_ok());
        assert_eq!(k1::mul(&[u64::MAX; 4], &[u64::MAX; 4], md), Err(k1::SecpFault::QuotientOverflow));
    }
}

#[test]
fn secp256k1_div_inverts_mul_and_rejects_bad_operands() {
    let mut rng = Rng(5);
    for md in [&P, &N] {
        let mut inputs = edge_values(md);
        inputs.extend((0..30).map(|_| rng.u256()));
        for a in &inputs {
            for b in &inputs {
                let a_canonical = k1::reduce(a, md) == *a;
                let b_zero = k1::reduce(b, md) == [0; 4];
                match k1::div(a, b, md) {
                    Ok((c, w)) => {
                        assert!(a_canonical && !b_zero);
                        assert_eq!(slow_mul_mod(&c, b, md), *a);
                        check_quotient(b, &c, a, &w, md);
                    }
                    Err(k1::SecpFault::DivisionByZero) => assert!(b_zero),
                    Err(k1::SecpFault::DividendNotCanonical) => assert!(!a_canonical && !b_zero),
                    Err(e) => panic!("unexpected {e:?}"),
                }
            }
        }
    }
}

#[test]
fn secp256k1_glv_basis_spans_the_lambda_lattice() {
    // λ is a nontrivial cube root of unity mod n.
    let l2 = k1::mul_mod(&k1::LAMBDA, &k1::LAMBDA, &N);
    assert_eq!(k1::mul_mod(&l2, &k1::LAMBDA, &N), [1, 0, 0, 0]);
    assert_ne!(k1::LAMBDA, [1, 0, 0, 0]);
    // v1 = (A1, −B1) and v2 = (A2, A1) satisfy x + y·λ ≡ 0 (mod n): B1·λ ≡ A1 and A1·λ ≡ −A2 ...
    let wide = |x: &[u64]| -> U256 { core::array::from_fn(|i| x.get(i).copied().unwrap_or(0)) };
    let (a1, b1, a2) = (wide(&k1::A1), wide(&k1::B1), wide(&k1::A2));
    assert_eq!(k1::mul_mod(&b1, &k1::LAMBDA, &N), a1);
    assert_eq!(k1::mul_mod(&a2, &[1, 0, 0, 0], &N), a2, "A2 < n");
    let minus_a2 = k1::mul_mod(&a2, &neg_one(&N), &N);
    assert_eq!(k1::mul_mod(&a1, &k1::LAMBDA, &N), minus_a2);
    // ... and det [[A1, −B1], [A2, A1]] = A1² + A2·B1 = n, so they span the whole lattice.
    let mut det = k1::mul_wide(&a1, &a1);
    let other = k1::mul_wide(&a2, &b1);
    let mut carry = 0u128;
    for i in 0..8 {
        let t = det[i] as u128 + other[i] as u128 + carry;
        det[i] = t as u64;
        carry = t >> 64;
    }
    assert_eq!(det, [N.m[0], N.m[1], N.m[2], N.m[3], 0, 0, 0, 0]);
}

/// m − 1.
fn neg_one(md: &Modulus) -> U256 {
    let mut r = md.m;
    r[0] -= 1;
    r
}

/// k1 + k2·λ mod n from the six advice words.
fn recompose(words: &[u64; 6]) -> U256 {
    let signed = |neg: u64, lo: u64, hi: u64| -> U256 {
        assert!(neg <= 1);
        let mag = k1::reduce(&[lo, hi, 0, 0], &N);
        if neg == 1 && mag != [0; 4] {
            let mut r = N.m;
            let mut borrow = false;
            for i in 0..4 {
                let (d, b1) = r[i].overflowing_sub(mag[i]);
                let (d, b2) = d.overflowing_sub(borrow as u64);
                r[i] = d;
                borrow = b1 || b2;
            }
            r
        } else {
            mag
        }
    };
    let x = signed(words[0], words[1], words[2]);
    let y = k1::mul_mod(&signed(words[3], words[4], words[5]), &k1::LAMBDA, &N);
    let mut s = [0u64; 8];
    let mut carry = 0u128;
    for i in 0..4 {
        let t = x[i] as u128 + y[i] as u128 + carry;
        s[i] = t as u64;
        carry = t >> 64;
    }
    s[4] = carry as u64;
    k1::divrem(&s, &N).1
}

#[test]
fn secp256k1_glv_decomposition_recomposes_with_short_halves() {
    let mut rng = Rng(6);
    let mut ks = edge_values(&N);
    ks.push(k1::LAMBDA);
    ks.extend((0..2000).map(|_| rng.u256()));
    // Scalars near the rounding boundaries of β1 and β2: small multiples of the basis vectors.
    for t in 1..50u64 {
        ks.push(k1::reduce(&k1::mul_mod(&[t, 0, 0, 0], &k1::LAMBDA, &N), &N));
        ks.push([t, 0, 0, 0]);
    }
    for k in &ks {
        let words = k1::glv_decompose(k);
        assert!(words[0] <= 1 && words[3] <= 1);
        // The 128-bit magnitudes recompose k exactly, so Jolt's truncation to 128 bits never drops a bit.
        assert_eq!(recompose(&words), k1::reduce(k, &N), "k = {k:x?}");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The execute API

#[test]
fn decode_round_trips_and_rejects_other_words() {
    for kind in InlineKind::ALL {
        let (opcode, f3, f7) = kind.key();
        let word = opcode | 3 << 7 | f3 << 12 | 1 << 15 | 2 << 20 | f7 << 25;
        assert_eq!(InlineKind::decode(word), Some(kind));
        assert_eq!(InlineKind::operand_registers(word), (1, 2, 3));
        assert_eq!(InlineKind::decode(word & !0x7f | 0x2B), None); // custom-1
    }
    let word = |f3: u32, f7: u32| OPCODE | f3 << 12 | f7 << 25;
    assert_eq!(InlineKind::decode(word(3, 5)), None); // reserved secp256k1 funct3
    assert_eq!(InlineKind::decode(word(2, 3)), None); // unregistered BLAKE3 funct3
    assert_eq!(InlineKind::decode(word(0, 4)), None); // BIGINT256_MUL
    assert_eq!(InlineKind::decode(word(0, 6)), None); // grumpkin
    assert_eq!(InlineKind::decode(word(0, 7)), None); // P-256
}

fn random_inputs(ram: &mut Ram, rng: &mut Rng, inline: InlineKind, s: u64, b: u64) {
    match inline {
        InlineKind::Secp256k1DivQ | InlineKind::Secp256k1DivR => {
            let md = inline.modulus();
            ram.put(s, &k1::reduce(&rng.u256(), md));
            ram.put(b, &rng.u256());
        }
        _ => {
            ram.put(s, &(0..25).map(|_| rng.next()).collect::<Vec<_>>());
            ram.put(b, &(0..18).map(|_| rng.next()).collect::<Vec<_>>());
        }
    }
}

#[test]
fn access_lists_match_the_jolt_cost_shape() {
    let mut rng = Rng(7);
    for inline in InlineKind::ALL {
        let (s, b, c) = (0x1000, 0x2000, 0x3000);
        let mut ram = Ram::default();
        random_inputs(&mut ram, &mut rng, inline, s, b);
        let effect = ram.run(inline, &regs(s, b, c)).unwrap();
        let cost = inline.jolt_cost();
        assert_eq!(effect.reads().count(), cost.reads, "{}", inline.name());
        assert_eq!(effect.writes().count(), cost.writes, "{}", inline.name());
        assert_eq!(effect.advice.len(), cost.advice, "{}", inline.name());
        let first_write = effect.accesses.iter().position(|a| matches!(a, Access::Write { .. })).unwrap();
        assert!(effect.accesses[first_write..].iter().all(|a| matches!(a, Access::Write { .. })), "{}", inline.name());
        // Every accessed address comes from a register the inline is declared to read.
        let use_ = inline.registers();
        for (addr, _) in effect.reads().chain(effect.writes()) {
            let ok = (use_.rs1 && !use_.rs1_advice_only && (s..s + 200).contains(&addr))
                || (use_.rs2 && (b..b + 200).contains(&addr))
                || (use_.rs3 && (c..c + 200).contains(&addr));
            assert!(ok, "{} touches {addr:#x}", inline.name());
        }
    }
}

#[test]
fn misaligned_and_refused_accesses_fault() {
    for inline in InlineKind::ALL {
        let use_ = inline.registers();
        let mut ram = Ram::default();
        random_inputs(&mut ram, &mut Rng(8), inline, 0x1000, 0x2000);
        let (s, b, c) = (
            if use_.rs1 { 0x1004 } else { 0x1000 },
            if use_.rs2 { 0x2004 } else { 0x2000 },
            if use_.rs3 { 0x3004 } else { 0x3000 },
        );
        let before = ram.0.clone();
        let misaligned = ram.run(inline, &regs(s, b, c));
        assert!(matches!(misaligned, Err(InlineFault::Misaligned { .. })), "{}", inline.name());
        assert_eq!(ram.0, before, "{}: a fault stores nothing", inline.name());
        let ops = InlineOperands { rs1: 0x1000, rs2: 0x2000, rs3: 0x3000 };
        let first = match inline {
            InlineKind::Sha256InitCompress => 0x2000,
            InlineKind::Blake3Keyed64 => 0x3000,
            _ => 0x1000,
        };
        assert_eq!(execute(inline, ops, &mut Refuse), Err(InlineFault::Memory { address: first }));
    }
}

#[test]
fn secp256k1_inline_results_land_at_rs3_and_alias_safely() {
    let mut rng = Rng(9);
    for inline in [InlineKind::Secp256k1MulQ, InlineKind::Secp256k1MulR, InlineKind::Secp256k1DivQ, InlineKind::Secp256k1DivR] {
        let md = inline.modulus();
        let (a, b) = (k1::reduce(&rng.u256(), md), k1::reduce(&rng.u256(), md));
        // Separate output, then the output aliasing the first operand.
        for c in [0x3000, 0x1000] {
            let mut ram = Ram::default();
            ram.put(0x1000, &a);
            ram.put(0x2000, &b);
            ram.run(inline, &regs(0x1000, 0x2000, c)).unwrap();
            let expect = match inline {
                InlineKind::Secp256k1DivQ | InlineKind::Secp256k1DivR => k1::div(&a, &b, md).unwrap().0,
                _ => k1::mul(&a, &b, md).unwrap().0,
            };
            assert_eq!(ram.get(c, 4), expect);
        }
    }
    let mut ram = Ram::default();
    ram.put(0x1000, &[0, 0, 0, 0]);
    ram.put(0x2000, &[0, 0, 0, 0]);
    assert_eq!(ram.run(InlineKind::Secp256k1DivQ, &regs(0x1000, 0x2000, 0x3000)), Err(InlineFault::Invalid(Invalid::DivisionByZero)));
    ram.put(0x1000, &P.m);
    ram.put(0x2000, &[1, 0, 0, 0]);
    assert_eq!(ram.run(InlineKind::Secp256k1DivQ, &regs(0x1000, 0x2000, 0x3000)), Err(InlineFault::Invalid(Invalid::DividendNotCanonical)));
}

#[test]
fn glv_advice_reads_k_outside_the_rows() {
    let mut ram = Ram::default();
    ram.put(0x1000, &[5, 6, 7, 8]);
    let effect = ram.run(InlineKind::Secp256k1GlvrAdv, &regs(0x1000, 0, 0x3000)).unwrap();
    assert_eq!(effect.reads().count(), 0);
    assert_eq!(effect.advice_reads.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0x1000, 0x1008, 0x1010, 0x1018]);
    assert_eq!(ram.get(0x3000, 6), k1::glv_decompose(&[5, 6, 7, 8]));
}

// ---------------------------------------------------------------------------------------------------------------
// Plain-software cost on binary-jolt's executor

/// Cycles per inline of the kernels above compiled as plain RV64IMAC software (an external cost harness),
/// on binary-jolt's executor: the cycles from each `bench_*` entry to the next. Also checks every bench's output slot
/// against the native kernels on the inputs read from the ELF. Needs the guest ELF:
/// `RV_COST_ELF=… cargo test --release --lib inlines::tests::rv_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn rv_cost() {
    use crate::exec::elf::{run, Elf, End};
    let path = std::env::var("RV_COST_ELF").expect("set RV_COST_ELF to the rv-cost guest ELF");
    let elf = Elf::parse(&std::fs::read(&path).unwrap()).unwrap();
    let image = elf.image().unwrap();
    let benches = [
        ("bench_keccak256_absorb_permute", InlineKind::Keccak256AbsorbPermute),
        ("bench_sha256_compress", InlineKind::Sha256Compress),
        ("bench_blake2b_compress", InlineKind::Blake2bCompress),
        ("bench_secp256k1_mulq", InlineKind::Secp256k1MulQ),
        ("bench_secp256k1_squareq", InlineKind::Secp256k1SquareQ),
        ("bench_secp256k1_divq", InlineKind::Secp256k1DivQ),
        ("bench_secp256k1_mulr", InlineKind::Secp256k1MulR),
        ("bench_secp256k1_squarer", InlineKind::Secp256k1SquareR),
        ("bench_secp256k1_divr", InlineKind::Secp256k1DivR),
        ("bench_secp256k1_glvr", InlineKind::Secp256k1GlvrAdv),
    ];
    let mut marks: Vec<u64> = benches.iter().map(|(n, _)| elf.symbol(n).unwrap()).collect();
    marks.push(elf.symbol("bench_end").unwrap());
    let mut entered = vec![None; marks.len()];
    let mut cycle = 0u64;
    let r = run(&image, 20, None, 1 << 32, |c, _| {
        if let Some(i) = marks.iter().position(|&m| m == c.pc as u64) {
            entered[i].get_or_insert(cycle);
        }
        cycle += 1;
    })
    .unwrap();
    assert_eq!(r.end, End::Halted);

    let words = |sym: &str, n: usize| -> Vec<u64> {
        let bytes = elf.read(elf.symbol(sym).unwrap(), 8 * n).unwrap();
        bytes.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let (state, block, a, b) = (words("STATE", 25), words("BLOCK", 18), words("A", 4), words("B", 4));
    let (a, b): (U256, U256) = (a.try_into().unwrap(), b.try_into().unwrap());
    let out_base = elf.symbol("OUT").unwrap();
    let slot = |i: usize, n: usize| r.ram_words(out_base + 8 * 25 * i as u64, n);

    let mut keccak_state: [u64; 25] = state.clone().try_into().unwrap();
    keccak::absorb_permute(&mut keccak_state, &block[..17].try_into().unwrap());
    assert_eq!(slot(0, 25), keccak_state);
    let mut h: [u32; 8] = core::array::from_fn(|i| (state[i / 2] >> (32 * (i % 2))) as u32);
    sha256::compress(&mut h, &core::array::from_fn(|i| ((block[i / 2] >> (32 * (i % 2))) as u32).swap_bytes()));
    assert_eq!(slot(1, 4), (0..4).map(|i| h[2 * i] as u64 | (h[2 * i + 1] as u64) << 32).collect::<Vec<_>>());
    let mut h2: [u64; 8] = state[..8].try_into().unwrap();
    blake2b::compress(&mut h2, &block[..16].try_into().unwrap(), [block[16], 0], [block[17].wrapping_neg(), 0]);
    assert_eq!(slot(2, 8), h2);
    assert_eq!(slot(3, 4), k1::mul(&a, &b, &P).unwrap().0);
    assert_eq!(slot(4, 4), k1::mul(&a, &a, &P).unwrap().0);
    assert_eq!(slot(5, 4), k1::div(&a, &b, &P).unwrap().0);
    assert_eq!(slot(6, 4), k1::mul(&a, &b, &N).unwrap().0);
    assert_eq!(slot(7, 4), k1::mul(&a, &a, &N).unwrap().0);
    assert_eq!(slot(8, 4), k1::div(&a, &b, &N).unwrap().0);
    assert_eq!(slot(9, 6), k1::glv_decompose(&a));

    println!("rv-cost ELF {path}: {} cycles in total", r.cycles);
    for (i, (name, kind)) in benches.iter().enumerate() {
        let cycles = entered[i + 1].unwrap() - entered[i].unwrap();
        println!("{:34} {:>9} cycles (Jolt {:>5} rows)  {name}", kind.name(), cycles, kind.jolt_cost().rows);
    }
}

// ---- Jolt's rows (template.rs) against the native semantics, and the 13 interpreted kinds -------------------

/// The pin's 27 templates parse; every row names the operands only as x10, x11, x12 (never written), Jolt's
/// instruction temporaries x40..x47 and the inline registers; the native kinds' row, LD/SD and advice counts are
/// their `jolt_cost`.
#[test]
fn the_templates_are_the_pins_rows() {
    use template::{Op, NONE};
    let t = template::templates();
    assert_eq!(t.len(), 27);
    for tpl in t {
        for r in &tpl.rows {
            for reg in [r.rs1, r.rs2] {
                assert!(matches!(reg, 0 | 10..=12 | 40..=127 | NONE), "{}: reads x{reg}", tpl.name);
            }
            assert!(matches!(r.rd, 0 | 40..=127 | NONE), "{}: writes x{}", tpl.name, r.rd);
        }
        let temps = tpl.rows.iter().any(|r| (40..48).contains(&r.rd));
        assert_eq!(temps, tpl.name == "NTT64_I32_FORWARD", "{}", tpl.name);
    }
    for kind in InlineKind::ALL {
        let (op, f3, f7) = kind.key();
        let tpl = template::find(f7 << 25 | f3 << 12 | op).unwrap();
        assert_eq!(tpl.name, kind.name());
        let c = kind.jolt_cost();
        let count = |o: Op| tpl.rows.iter().filter(|r| r.op == o).count();
        assert_eq!((tpl.rows.len(), count(Op::Ld), count(Op::Sd), tpl.advice_rows()), (c.rows, c.reads, c.writes, c.advice), "{}", tpl.name);
    }
    // NTT64_I32_FORWARD reads 64 words through the word-window rows.
    assert_eq!(template::find(8 << 25 | 0x0b).unwrap().rows.iter().filter(|r| r.op == Op::LoadW).count(), 64);
}

/// Runs the inline `key` = (f3, f7) with rs1 = x10, rs2 = x11, rs3 = x12 at pointers `s`, `b`, `c` through Jolt's
/// rows with the builder's advice; returns the final memory.
fn via_rows(ram: &Ram, key: (u32, u32), s: u64, b: u64, c: u64, temp: &mut u64) -> Result<Ram, InlineFault> {
    let word = key.1 << 25 | 11 << 20 | 10 << 15 | key.0 << 12 | 12 << 7 | 0x0b;
    let mut ram = ram.clone();
    let ops = InlineOperands { rs1: s, rs2: b, rs3: c };
    let adv = advice::for_word(word, ops, &mut ram)?;
    template::run(template::find(word).unwrap(), word, [s, b, c], temp, &adv, &mut ram)?;
    Ok(ram)
}

/// Every native kind against Jolt's rows on random and edge inputs (secp256k1 operands below, at and above the
/// modulus, aliased pointers): the same memory, or both abort.
#[test]
fn native_kinds_equal_jolts_rows() {
    let mut rng = Rng(0x5eed_1234);
    let (s, b, c) = (0x1000u64, 0x2000u64, 0x3000u64);
    for kind in InlineKind::ALL {
        let (_, f3, f7) = kind.key();
        for trial in 0..24 {
            let mut ram = Ram::default();
            for base in [s, b, c] {
                let words: Vec<u64> = (0..32).map(|_| rng.next()).collect();
                ram.put(base, &words);
            }
            let md = if f3 >= 4 { &N } else { &P };
            if f7 == 5 && trial % 3 != 2 {
                // Field operands: mostly reduced, sometimes the modulus or just below it.
                for base in [s, b] {
                    let v = if trial % 3 == 0 { k1::reduce(&rng.u256(), md) } else { md.m };
                    ram.put(base, &v);
                }
            }
            let (s2, b2, c2) = if trial == 5 { (s, s, s) } else { (s, b, c) };
            let mut native = ram.clone();
            let n = execute(kind, InlineOperands { rs1: s2, rs2: b2, rs3: c2 }, &mut native);
            let mut temp = 7;
            let r = via_rows(&ram, (f3, f7), s2, b2, c2, &mut temp);
            assert_eq!(temp, 7, "{}", kind.name());
            match (n, r) {
                (Ok(_), Ok(rows)) => assert_eq!(native.0, rows.0, "{} trial {trial}", kind.name()),
                (Err(_), Err(_)) => {}
                (n, r) => panic!("{} trial {trial}: native {:?}, rows {:?}", kind.name(), n.map(|_| ()), r.map(|_| ())),
            }
        }
    }
}

/// BIGINT256_MUL: the 512-bit product of the four-limb operands at rs1 and rs2, stored at rs3.
#[test]
fn bigint256_mul_is_the_wide_product() {
    let mut rng = Rng(42);
    for _ in 0..16 {
        let (x, y) = (rng.u256(), rng.u256());
        let mut ram = Ram::default();
        ram.put(0x100, &x);
        ram.put(0x200, &y);
        let out = via_rows(&ram, (0, 4), 0x100, 0x200, 0x300, &mut 0).unwrap();
        assert_eq!(out.get(0x300, 8), bignum::mul_wide(&x, &y).to_vec());
    }
}

/// P-256 MUL/DIV through Jolt's rows give the field results (a·b, a/b mod m) for reduced operands, and abort where
/// the rows' checks fail (a dividend that is not below m) or the builder panics (a zero divisor).
#[test]
fn p256_rows_compute_the_field_operations() {
    use advice::{P256_N, P256_P};
    let mut rng = Rng(7);
    for (f3, m) in [(0, P256_P), (4, P256_N)] {
        for _ in 0..8 {
            let (x, y) = (bignum::reduce(&rng.u256(), &m), bignum::reduce(&rng.u256(), &m));
            let mut ram = Ram::default();
            ram.put(0x100, &x);
            ram.put(0x200, &y);
            let out = via_rows(&ram, (f3, 7), 0x100, 0x200, 0x300, &mut 0).unwrap();
            assert_eq!(out.get(0x300, 4), bignum::mul_mod(&x, &y, &m).to_vec());
            let sq = via_rows(&ram, (f3 + 1, 7), 0x100, 0x200, 0x300, &mut 0).unwrap();
            assert_eq!(sq.get(0x300, 4), bignum::mul_mod(&x, &x, &m).to_vec());
            let div = via_rows(&ram, (f3 + 2, 7), 0x100, 0x200, 0x300, &mut 0).unwrap();
            let q = div.get(0x300, 4);
            assert_eq!(bignum::mul_mod(&[q[0], q[1], q[2], q[3]], &y, &m), x);
            let mut big = ram.clone();
            big.put(0x100, &m);
            assert_eq!(via_rows(&big, (f3 + 2, 7), 0x100, 0x200, 0x300, &mut 0).err(), Some(InlineFault::Invalid(Invalid::AssertionFailed)));
            big.put(0x200, &[0; 4]);
            assert_eq!(via_rows(&big, (f3 + 2, 7), 0x100, 0x200, 0x300, &mut 0).err(), Some(InlineFault::Invalid(Invalid::DivisionByZero)));
        }
    }
}

/// The advice-only kinds store their advice at rs3 and read nothing in their rows.
#[test]
fn advice_only_kinds_store_the_advice() {
    let mut ram = Ram::default();
    ram.put(0x100, &[5, 0, 0, 0]);
    ram.put(0x200, &[3, 0, 0, 0]);
    let out = via_rows(&ram, (0, 6), 0x100, 0x200, 0x300, &mut 0).unwrap();
    assert_eq!(out.get(0x300, 4), advice::grumpkin_div(&[5, 0, 0, 0], &[3, 0, 0, 0], &advice::GRUMPKIN_FQ).unwrap());
    let out = via_rows(&ram, (2, 6), 0x100, 0x200, 0x300, &mut 0).unwrap();
    assert_eq!(out.get(0x300, 6), advice::grumpkin_glvr(&[5, 0, 0, 0]).unwrap());
}

/// An rs3 field of x0 renames the template's instruction temporaries (NTT64_I32_FORWARD uses x40, x41): with rs3
/// = x12 the call leaves vr40 = the doubleword its last word-window row read, with rs3 = x0 vr40 is unchanged.
#[test]
fn ntt_forward_leaves_vr40_unless_rs3_is_x0() {
    let mut ram = Ram::default();
    let (state, params, psi, tw) = (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64);
    let words = |seed: u64| -> Vec<u64> { (0..32).map(|i| (seed + i) * 0x0000_0003_0000_0005).collect() };
    ram.put(state, &words(1));
    ram.put(psi, &words(100));
    ram.put(tw, &words(200));
    ram.put(params, &[psi, tw, 12289 | (0xC1AB_1001u64 << 32)]);
    let word_x12 = 8 << 25 | 11 << 20 | 10 << 15 | 12 << 7 | 0x0b;
    let ops = [state, params, 0x9999];
    let mut temp = 0x1111;
    let mut a = ram.clone();
    template::run(template::find(word_x12).unwrap(), word_x12, ops, &mut temp, &[], &mut a).unwrap();
    assert_ne!(temp, 0x1111);
    let mut temp0 = 0x1111;
    let mut b = ram.clone();
    template::run(template::find(word_x12).unwrap(), word_x12 & !(31 << 7), ops, &mut temp0, &[], &mut b).unwrap();
    assert_eq!(temp0, 0x1111);
    assert_eq!(a.0, b.0, "the stored state does not depend on the temporaries");
}
