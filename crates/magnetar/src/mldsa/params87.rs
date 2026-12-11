// SPDX-License-Identifier: MIT OR Apache-2.0
//! ML-DSA-87 constants (FIPS 204 Table 1), the lane's fixed stream lengths (specs/nullstar/mldsa.md V3, V13) and the
//! call layout's sizes (V13.2). Same names as `params44.rs`.

pub const Q: u32 = 8_380_417;
pub const N: usize = 256;
pub const ZETA: u32 = 1753;
/// 256⁻¹ mod q.
pub const N_INV: u32 = 8_347_681;
pub const D: u32 = 13;
pub const TAU: usize = 60;
pub const GAMMA1: u32 = 1 << 19;
pub const GAMMA2: u32 = (Q - 1) / 32;
pub const K: usize = 8;
pub const L: usize = 7;
pub const BETA: u32 = 120;
/// The parameter set's name in FIPS 204 (ML-DSA-87).
pub const SET_ID: u8 = 87;
pub const OMEGA: usize = 75;
/// (q − 1)/(2γ₂): the w1 range.
pub const W1_MOD: u32 = (Q - 1) / (2 * GAMMA2);
/// λ/4 bytes of c̃.
pub const CTILDE_BYTES: usize = 64;
/// Bits of a z field (the encoding γ₁ − z ∈ [0, 2γ₁)): 1 + log₂ γ₁.
pub const Z_BITS: usize = 20;
/// Bits of a w1Encode field: bitlen(W1_MOD − 1).
pub const W1_BITS: usize = 4;
/// Bits of Decompose's u (u ≤ W1_MOD) and of r0 + γ₂ − 1 (< 2γ₂) in the prime lane.
pub const U_BITS: usize = 5;
pub const R0_BITS: usize = 19;
pub const Z_POLY_BYTES: usize = N * Z_BITS / 8;
pub const PK_BYTES: usize = 32 + K * N * 10 / 8;
pub const SIG_BYTES: usize = CTILDE_BYTES + L * Z_POLY_BYTES + OMEGA + K;
/// SHAKE128 blocks per ExpandA entry (280 three-byte samples; V3.4, V13.1).
pub const EXPANDA_BLOCKS: usize = 5;
/// SHAKE256 blocks of SampleInBall (V3.5, V13.1).
pub const BALL_BLOCKS: usize = 2;

/// The call layout (`f2`): log₂ of the bits per call, of the prime lane's region, of the Keccak GKR's slot count and
/// of the statement region (one trusted-advice record).
pub const CALL_LOG: usize = 22;
pub const PRIME_LOG: usize = 20;
pub const PERMS_LOG: usize = 9;
/// The Keccak GKR's instances (first slot, log2 slots), in order: aligned blocks of the 2^PERMS_LOG slots that
/// cover [0, KECCAK_COVER), every used permutation's slot (specs/nullstar/mldsa.md V16).
pub const KECCAK_GKR: &[(usize, usize)] = &[(0, 8), (256, 6)];
/// The aligned slot blocks above KECCAK_COVER, which hold no permutation: proved zero in both Keccak regions (V16).
pub const KECCAK_ZERO: &[(usize, usize)] = &[(320, 6), (384, 7)];
pub const STMT_LOG: usize = 16;

/// The sub-protocols' labels.
/// Bytes of the message the lane hashes into μ itself (V17): 0 here, the default variant, where the guest hashes the
/// message at its own length; nonzero in the fixed-length variant's instance.
pub const MSG_BYTES: usize = 0;
pub const PRIME_LABEL: &[u8] = b"magnetar/mldsa87/prime-lane/v1";
pub const KECCAK_LABEL: &[u8] = b"magnetar/mldsa87/keccak-gkr/v1";
pub const BATCH_LABEL: &[u8] = b"magnetar/mldsa87/batch/v1";
pub const F2_LABEL: &[u8] = b"magnetar/mldsa87/f2-lane/v1";
pub const FILTER_LABEL: &[u8] = b"magnetar/mldsa87/expand-filter/v1";

/// The RustCrypto scheme the tests check the reference against, and the batch-verification guests' corpus entries.
#[cfg(test)]
pub type Scheme = ml_dsa::MlDsa87;
#[cfg(test)]
pub const GUEST_ENTRY: &str = "mldsa87-guests/mldsa87-batch";

const _: () = assert!(PK_BYTES == 2592 && SIG_BYTES == 4627 && W1_MOD == 16);
const _: () = assert!((1 << (Z_BITS - 1)) == GAMMA1 && (W1_MOD - 1) >> W1_BITS == 0 && (W1_MOD - 1) >> (W1_BITS - 1) == 1);
const _: () = assert!(W1_MOD >> U_BITS == 0 && (2 * GAMMA2 - 1) >> R0_BITS == 0 && (2 * GAMMA2 - 1) >> (R0_BITS - 1) == 1);
#[cfg(test)]
/// The ledger's expected draw sequence of the lane (docs/security/artifacts).
pub const CENSUS_FILE: &str = "ledger-mldsa87-census.json";
