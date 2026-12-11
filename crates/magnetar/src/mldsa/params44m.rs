// The ML-DSA-44 instance of the fixed-length message variant (V17): params44.rs with MSG_BYTES = 512 and its
// own labels.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! ML-DSA-44 constants (FIPS 204 Table 1), the lane's fixed stream lengths (specs/nullstar/mldsa.md V3) and the call
//! layout's sizes (V4.1, V4.2). The lane's sources read only these names, so `params87.rs` makes the ML-DSA-87 lane.

pub const Q: u32 = 8_380_417;
pub const N: usize = 256;
pub const ZETA: u32 = 1753;
/// 256⁻¹ mod q.
pub const N_INV: u32 = 8_347_681;
pub const D: u32 = 13;
pub const TAU: usize = 39;
pub const GAMMA1: u32 = 1 << 17;
pub const GAMMA2: u32 = (Q - 1) / 88;
pub const K: usize = 4;
pub const L: usize = 4;
pub const BETA: u32 = 78;
/// The parameter set's name in FIPS 204 (ML-DSA-44).
pub const SET_ID: u8 = 44;
pub const OMEGA: usize = 80;
/// (q − 1)/(2γ₂): the w1 range.
pub const W1_MOD: u32 = (Q - 1) / (2 * GAMMA2);
/// λ/4 bytes of c̃.
pub const CTILDE_BYTES: usize = 32;
/// Bits of a z field (the encoding γ₁ − z ∈ [0, 2γ₁)): 1 + log₂ γ₁.
pub const Z_BITS: usize = 18;
/// Bits of a w1Encode field: bitlen(W1_MOD − 1).
pub const W1_BITS: usize = 6;
/// Bits of Decompose's u (u ≤ W1_MOD) and of r0 + γ₂ − 1 (< 2γ₂) in the prime lane.
pub const U_BITS: usize = 6;
pub const R0_BITS: usize = 18;
pub const Z_POLY_BYTES: usize = N * Z_BITS / 8;
pub const PK_BYTES: usize = 32 + K * N * 10 / 8;
pub const SIG_BYTES: usize = CTILDE_BYTES + L * Z_POLY_BYTES + OMEGA + K;
/// SHAKE128 blocks per ExpandA entry (280 three-byte samples; V3.4).
pub const EXPANDA_BLOCKS: usize = 5;
/// SHAKE256 blocks of SampleInBall (V3.5).
pub const BALL_BLOCKS: usize = 2;

/// The call layout (`f2`): log₂ of the bits per call, of the prime lane's region, of the Keccak GKR's slot count and
/// of the statement region (one trusted-advice record).
pub const CALL_LOG: usize = 21;
pub const PRIME_LOG: usize = 19;
pub const PERMS_LOG: usize = 7;
/// The Keccak GKR's instances (first slot, log2 slots), in order: aligned blocks of the 2^PERMS_LOG slots that
/// cover [0, KECCAK_COVER), every used permutation's slot (specs/nullstar/mldsa.md V16).
pub const KECCAK_GKR: &[(usize, usize)] = &[(0, 7)];
/// The aligned slot blocks above KECCAK_COVER, which hold no permutation: proved zero in both Keccak regions (V16).
pub const KECCAK_ZERO: &[(usize, usize)] = &[];
/// 8192-byte records (2^16 bits): ML-DSA-44's 4096 bytes leave too little room for a 512-byte message (V17).
pub const STMT_LOG: usize = 16;

/// The sub-protocols' labels.
/// Bytes of the message the lane hashes into μ itself (V17): this instance is the fixed-length variant, 512-byte
/// messages; the default instance hashes nothing and leaves the message to the guest.
pub const MSG_BYTES: usize = 512;
pub const PRIME_LABEL: &[u8] = b"magnetar/mldsa44m512/prime-lane/v1";
pub const KECCAK_LABEL: &[u8] = b"magnetar/mldsa44m512/keccak-gkr/v1";
pub const BATCH_LABEL: &[u8] = b"magnetar/mldsa44m512/batch/v1";
pub const F2_LABEL: &[u8] = b"magnetar/mldsa44m512/f2-lane/v1";
pub const FILTER_LABEL: &[u8] = b"magnetar/mldsa44m512/expand-filter/v1";

/// The RustCrypto scheme the tests check the reference against, and the batch-verification guests' corpus entries.
#[cfg(test)]
pub type Scheme = ml_dsa::MlDsa44;
#[cfg(test)]
pub const GUEST_ENTRY: &str = "mldsa-guests/mldsa-batch";

const _: () = assert!(PK_BYTES == 1312 && SIG_BYTES == 2420 && W1_MOD == 44);
const _: () = assert!((1 << (Z_BITS - 1)) == GAMMA1 && (W1_MOD - 1) >> W1_BITS == 0 && (W1_MOD - 1) >> (W1_BITS - 1) == 1);
const _: () = assert!(W1_MOD >> U_BITS == 0 && (2 * GAMMA2 - 1) >> R0_BITS == 0 && (2 * GAMMA2 - 1) >> (R0_BITS - 1) == 1);
#[cfg(test)]
/// The ledger's expected draw sequence of the lane (docs/security/artifacts).
pub const CENSUS_FILE: &str = "ledger-mldsa44m-census.json";
