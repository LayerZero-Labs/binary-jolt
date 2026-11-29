// Modified by LayerZero Labs in 2026 (from Jolt); see MODIFICATIONS.md.
//! How many proof-of-work bits a Fiat-Shamir challenge needs.
//!
//! A cheating prover often wins a protocol step only if a verifier challenge
//! lands in a small bad set. The step's loss factor `L` is a bound on that
//! set: a challenge drawn uniformly from the challenge set `C` is bad with
//! probability at most `L / |C|`. For example, a degree-`d` univariate
//! sumcheck round has `L = d`, because two distinct polynomials of degree at
//! most `d` agree on at most `d` points.
//!
//! Under Fiat-Shamir the prover can retry, at one hash call per fresh
//! challenge. A proof of work of `b` bits right before the challenge (`grind`
//! and `check_grind`) passes on each attempt with probability `2^-b`, so in
//! the random-oracle model each hash call yields a bad challenge with
//! probability at most `L / |C| · 2^-b`. The least `b` with
//! `|C| · 2^b ≥ L · 2^λ` makes this at most `2^-λ`: λ bits of security per
//! protected challenge. [`grind_bits_for_loss`] returns that `b`, comparing
//! exact integers.
//!
//! `|C|` is the size of an ideal uniform draw. A codec's distance from
//! uniform ([`ChallengeCodec`](crate::ChallengeCodec)) is charged separately.

use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

/// The largest supported difficulty. The nonce space, all of `u64` at this
/// difficulty, still holds `2^7` times the expected number of trials.
///
/// This was 25, with a `u32` nonce. Every difficulty up to 25 keeps its
/// layout and its nonces, and [`grind_bits_for_loss`] returns the same
/// difficulty for every input it answered before; only inputs that needed
/// more than 25 bits, which were [`GrindBitsError::Unattainable`], can now
/// succeed, with a difficulty of 26 to 57.
pub const MAX_POW_BITS: u32 = 57;

/// The Fiat-Shamir security level Jolt targets: about `2^128` hash calls to
/// make any protected challenge land in its bad set.
pub const SECURITY_BITS: u32 = 128;

/// The largest security level [`grind_bits_for_loss`] accepts. With a `u64`
/// loss factor it keeps `L · 2^λ` below `2^256 − 1`, the largest size a
/// [`ChallengeSetSize`] stores exactly.
const MAX_SECURITY_BITS: u32 = 192;

/// The exact number of values a challenge can take.
///
/// Sizes of at least `2^256 − 1` are all stored as `2^256 − 1`. Every target
/// [`grind_bits_for_loss`] compares against is smaller, so its answer is exact
/// for any size; two stored sizes at that cap compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChallengeSetSize {
    // `hi` first, so the derived order is numeric.
    hi: u128,
    lo: u128,
}

impl ChallengeSetSize {
    const SATURATED: Self = Self {
        hi: u128::MAX,
        lo: u128::MAX,
    };

    /// A set of exactly `2^bits` challenges, such as challenges masked to
    /// `bits` bits. From `bits = 256` on, the stored size is `2^256 − 1`.
    pub const fn power_of_two(bits: u32) -> Self {
        match bits {
            0..=127 => Self {
                hi: 0,
                lo: 1 << bits,
            },
            128..=255 => Self {
                hi: 1 << (bits - 128),
                lo: 0,
            },
            _ => Self::SATURATED,
        }
    }

    /// The `modulus^degree` elements of a field: a prime field for
    /// `degree = 1`, or its degree-`degree` extension. Primality of `modulus`
    /// is not checked.
    ///
    /// # Errors
    /// [`GrindBitsError::InvalidFieldOrder`] if `modulus < 2` or `degree == 0`.
    pub const fn field_order(modulus: u128, degree: u32) -> Result<Self, GrindBitsError> {
        if modulus < 2 || degree == 0 {
            Err(GrindBitsError::InvalidFieldOrder)
        } else {
            Ok(Self::from_u128(modulus).pow(degree))
        }
    }

    pub(crate) const fn from_u128(value: u128) -> Self {
        Self { hi: 0, lo: value }
    }

    /// A set of the size given by little-endian 64-bit limbs, such as a field
    /// modulus.
    pub const fn from_limbs([l0, l1, l2, l3]: [u64; 4]) -> Self {
        Self {
            hi: ((l3 as u128) << 64) | (l2 as u128),
            lo: ((l1 as u128) << 64) | (l0 as u128),
        }
    }

    /// `self^exponent`, saturating.
    pub(crate) const fn pow(self, mut exponent: u32) -> Self {
        let mut base = self;
        let mut result = Self::from_u128(1);
        while exponent != 0 {
            if exponent & 1 == 1 {
                result = result.saturating_mul(base);
            }
            base = base.saturating_mul(base);
            exponent >>= 1;
        }
        result
    }

    /// `min(self · other, 2^256 − 1)`. A saturated factor stands for any value
    /// at or above the cap, and the result is still the capped product.
    const fn saturating_mul(self, other: Self) -> Self {
        // Two factors of at least 2^128 multiply to at least 2^256.
        let (wide, narrow) = if self.hi == 0 {
            (other, self.lo)
        } else if other.hi == 0 {
            (self, other.lo)
        } else {
            return Self::SATURATED;
        };
        let (carry, lo) = widening_mul(wide.lo, narrow);
        match wide.hi.checked_mul(narrow) {
            Some(high) => match high.checked_add(carry) {
                Some(hi) => Self { hi, lo },
                None => Self::SATURATED,
            },
            None => Self::SATURATED,
        }
    }
}

/// The 256-bit product `a · b` as its `(high, low)` 128-bit halves.
const fn widening_mul(a: u128, b: u128) -> (u128, u128) {
    const LOW: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & LOW);
    let (b1, b0) = (b >> 64, b & LOW);
    let low = a0 * b0;
    let cross_a = a1 * b0;
    let cross_b = a0 * b1;
    // Below 3 · 2^64.
    let middle = (low >> 64) + (cross_a & LOW) + (cross_b & LOW);
    let high = a1 * b1 + (cross_a >> 64) + (cross_b >> 64) + (middle >> 64);
    (high, (middle << 64) | (low & LOW))
}

/// `⌈loss · 2^security_bits / 2^bits⌉`, at most `2^256 − 2^192` for
/// `security_bits ≤ MAX_SECURITY_BITS`. An integer size `s` satisfies
/// `s ≥ ⌈x / 2^bits⌉` exactly when `s · 2^bits ≥ x`.
fn target(loss: u64, security_bits: u32, bits: u32) -> ChallengeSetSize {
    let loss = u128::from(loss);
    match security_bits.checked_sub(bits) {
        Some(shift) => {
            ChallengeSetSize::from_u128(loss).saturating_mul(ChallengeSetSize::power_of_two(shift))
        }
        None => ChallengeSetSize::from_u128(loss.div_ceil(1 << (bits - security_bits))),
    }
}

/// The least proof-of-work difficulty `b ≤ MAX_POW_BITS` with
/// `|C| · 2^b ≥ L · 2^λ`, for loss factor `L = loss_factor`, challenge set
/// `C` and security level `λ = security_bits`.
///
/// With that difficulty, each hash call yields a bad challenge with
/// probability at most `2^-λ` (see the module docs). The result is a valid
/// difficulty for `grind` and `check_grind`; `0` means no proof of work.
///
/// # Errors
/// [`GrindBitsError::ZeroLoss`] if `loss_factor == 0`,
/// [`GrindBitsError::SecurityBitsTooLarge`] if `security_bits > 192`, and
/// [`GrindBitsError::Unattainable`] if `MAX_POW_BITS` bits do not suffice.
pub fn grind_bits_for_loss(
    loss_factor: u64,
    challenge_set: ChallengeSetSize,
    security_bits: u32,
) -> Result<u32, GrindBitsError> {
    if loss_factor == 0 {
        return Err(GrindBitsError::ZeroLoss);
    }
    if security_bits > MAX_SECURITY_BITS {
        return Err(GrindBitsError::SecurityBitsTooLarge);
    }
    (0..=MAX_POW_BITS)
        .find(|&bits| challenge_set >= target(loss_factor, security_bits, bits))
        .ok_or(GrindBitsError::Unattainable)
}

/// Checks that a challenge drawn from `challenge_set` reaches
/// [`SECURITY_BITS`] with no proof of work, whatever its loss. A protocol
/// that carries no nonces calls this at its entry point, so pairing it with a
/// narrower challenge set fails closed instead of losing soundness.
///
/// # Errors
/// [`GrindBitsError::NeedsProofOfWork`] if a burst of loss `u64::MAX` needs
/// a positive difficulty.
pub fn require_no_pow(challenge_set: ChallengeSetSize) -> Result<(), GrindBitsError> {
    match grind_bits_for_loss(u64::MAX, challenge_set, SECURITY_BITS) {
        Ok(0) => Ok(()),
        _ => Err(GrindBitsError::NeedsProofOfWork),
    }
}

/// Why a proof-of-work difficulty or challenge-set size was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrindBitsError {
    /// The loss factor is zero.
    ZeroLoss,
    /// The security level exceeds 192 bits.
    SecurityBitsTooLarge,
    /// The modulus is below 2 or the extension degree is zero.
    InvalidFieldOrder,
    /// Even [`MAX_POW_BITS`] bits of proof of work fall short.
    Unattainable,
    /// The challenge set needs proof of work where the protocol carries none
    /// ([`require_no_pow`]).
    NeedsProofOfWork,
}

impl Display for GrindBitsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(match self {
            Self::ZeroLoss => "proof-of-work loss factor must be nonzero",
            Self::SecurityBitsTooLarge => "security level exceeds 192 bits",
            Self::InvalidFieldOrder => "field modulus must be at least 2 and degree nonzero",
            Self::Unattainable => {
                "security target needs more than MAX_POW_BITS bits of proof of work"
            }
            Self::NeedsProofOfWork => {
                "challenge set needs proof of work where the protocol carries no nonces"
            }
        })
    }
}

impl Error for GrindBitsError {}

/// Generic work primitives for the fixed-LE64/full-prefix protocol version.
///
/// This is independent of the legacy sponge work layout and its 128-bit
/// default target. T61 exposes this namespace through the parent module; no
/// selected role, security target or native Akita price is defined here.
pub mod work_v1 {
    use super::{target, ChallengeSetSize, MAX_SECURITY_BITS};
    use std::error::Error;
    use std::fmt::{Display, Formatter, Result as FmtResult};

    /// Gate material is a separate 256-bit little-endian word.
    pub const GATE_BYTES: usize = 32;
    /// Every work request carries this many nonce payload bytes, even at g=0.
    pub const NONCE_BYTES: usize = 8;
    /// The positive-work search has this many extra bits of nonce space.
    pub const NONCE_EXTRA_BITS: u32 = 16;
    /// Largest difficulty whose entire search space fits a LE64 nonce.
    pub const MAX_WORK_BITS: u32 = u64::BITS - NONCE_EXTRA_BITS;

    /// Why generic sizing, gate material or a fixed-width nonce was rejected.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WorkErrorV1 {
        /// A conditional bad-set loss must be positive.
        ZeroLoss,
        /// A challenge set must contain at least one value.
        ZeroChallengeSet,
        /// The target exceeds the exact supported 192-bit sizing range.
        TargetBitsTooLarge,
        /// No difficulty with a complete LE64 search space reaches the target.
        Unattainable,
        /// A difficulty exceeds the 256-bit gate word.
        GateBitsOutOfRange,
        /// The entire positive-work nonce search space does not fit LE64.
        NonceCapOverflow,
        /// Gate material is not exactly 32 bytes.
        InvalidGateLength,
        /// A nonce payload is not exactly eight bytes.
        InvalidNonceLength,
        /// A zero-work request supplied a nonzero nonce.
        NonzeroZeroWorkNonce,
        /// A nonce is at or above its exclusive search bound.
        NonceOutOfRange,
    }

    impl Display for WorkErrorV1 {
        fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
            f.write_str(match self {
                Self::ZeroLoss => "work loss factor must be nonzero",
                Self::ZeroChallengeSet => "work challenge set must be nonempty",
                Self::TargetBitsTooLarge => "work target exceeds the exact 192-bit sizing range",
                Self::Unattainable => "work target exceeds the fixed-LE64 nonce search space",
                Self::GateBitsOutOfRange => "gate difficulty exceeds 256 bits",
                Self::NonceCapOverflow => "work nonce cap exceeds the fixed-LE64 nonce space",
                Self::InvalidGateLength => "work gate material must be exactly 32 bytes",
                Self::InvalidNonceLength => "work nonce payload must be exactly eight bytes",
                Self::NonzeroZeroWorkNonce => "zero-work nonce must be zero",
                Self::NonceOutOfRange => "work nonce is outside its exclusive search bound",
            })
        }
    }

    impl Error for WorkErrorV1 {}

    /// Least g with `|C| * 2^g >= loss * 2^target_bits` and a representable
    /// full search space. All comparisons use exact integers, with equality
    /// accepted. Statistical codec errors and interactive/SIS errors are not
    /// inputs to this sizing rule and receive no work credit.
    pub fn work_bits_for_loss_v1(
        loss: u64,
        challenge_set: ChallengeSetSize,
        target_bits: u32,
    ) -> Result<u32, WorkErrorV1> {
        if loss == 0 {
            return Err(WorkErrorV1::ZeroLoss);
        }
        if challenge_set == ChallengeSetSize::from_u128(0) {
            return Err(WorkErrorV1::ZeroChallengeSet);
        }
        if target_bits > MAX_SECURITY_BITS {
            return Err(WorkErrorV1::TargetBitsTooLarge);
        }
        (0..=MAX_WORK_BITS)
            .find(|&bits| challenge_set >= target(loss, target_bits, bits))
            .ok_or(WorkErrorV1::Unattainable)
    }

    /// Accept iff the low g bits of exactly 32 little-endian bytes are zero.
    /// Supports all 0..=256 gate bits independently of nonce-space limits.
    /// Challenge tape bytes must not be included in `gate`.
    pub fn gate_passes_v1(bits: u32, gate: &[u8]) -> Result<bool, WorkErrorV1> {
        if bits > 256 {
            return Err(WorkErrorV1::GateBitsOutOfRange);
        }
        if gate.len() != GATE_BYTES {
            return Err(WorkErrorV1::InvalidGateLength);
        }
        let full_bytes = (bits / 8) as usize;
        let remainder = bits % 8;
        if gate.iter().take(full_bytes).any(|&byte| byte != 0) {
            return Ok(false);
        }
        Ok(remainder == 0
            || gate
                .get(full_bytes)
                .is_some_and(|&byte| byte & ((1u8 << remainder) - 1) == 0))
    }

    /// A checked full-prefix work layout. This does not hash or mutate a
    /// transcript: T60 owns absorb/clone/squeeze and successful-nonce handling.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct WorkPolicyV1 {
        bits: u32,
        nonce_limit: u128,
    }

    impl WorkPolicyV1 {
        /// Check that the *whole* positive-work space `[0, 2^(g+16))` fits
        /// LE64. The exclusive bound is u128 so g=48 represents 2^64 exactly.
        /// Zero work has the singleton nonce space `{0}`, not 2^16 choices.
        pub fn new(bits: u32) -> Result<Self, WorkErrorV1> {
            if bits > 256 {
                return Err(WorkErrorV1::GateBitsOutOfRange);
            }
            let nonce_limit = if bits == 0 {
                1
            } else {
                let cap_bits = bits
                    .checked_add(NONCE_EXTRA_BITS)
                    .filter(|&cap_bits| cap_bits <= u64::BITS)
                    .ok_or(WorkErrorV1::NonceCapOverflow)?;
                1u128
                    .checked_shl(cap_bits)
                    .ok_or(WorkErrorV1::NonceCapOverflow)?
            };
            Ok(Self { bits, nonce_limit })
        }

        /// Number of low gate bits required to be zero.
        pub const fn gate_bits(self) -> u32 {
            self.bits
        }

        /// Exclusive nonce bound, including the exactly represented 2^64 cap.
        pub const fn nonce_limit(self) -> u128 {
            self.nonce_limit
        }

        /// Check the nonce range, including the zero-only rule at g=0.
        /// Call this before querying or accepting a work candidate.
        pub fn validate_nonce(self, nonce: u64) -> Result<(), WorkErrorV1> {
            if self.bits == 0 && nonce != 0 {
                Err(WorkErrorV1::NonzeroZeroWorkNonce)
            } else if u128::from(nonce) >= self.nonce_limit {
                Err(WorkErrorV1::NonceOutOfRange)
            } else {
                Ok(())
            }
        }

        /// Canonical payload only; record tags/roles/sequences belong to T60.
        pub fn encode_nonce(self, nonce: u64) -> Result<[u8; NONCE_BYTES], WorkErrorV1> {
            self.validate_nonce(nonce)?;
            Ok(nonce.to_le_bytes())
        }

        /// Reject omitted, truncated, overlong and out-of-range nonce payloads.
        pub fn decode_nonce(self, payload: &[u8]) -> Result<u64, WorkErrorV1> {
            let bytes = payload
                .try_into()
                .map_err(|_| WorkErrorV1::InvalidNonceLength)?;
            let nonce = u64::from_le_bytes(bytes);
            self.validate_nonce(nonce)?;
            Ok(nonce)
        }

        /// Check only the XOF gate predicate on its separate 32-byte prefix.
        /// Nonce validation must separately precede a query or acceptance;
        /// this predicate alone does not validate a work candidate.
        pub fn accepts_gate(self, gate: &[u8]) -> Result<bool, WorkErrorV1> {
            gate_passes_v1(self.bits, gate)
        }
    }

    #[cfg(test)]
    #[expect(clippy::unwrap_used, reason = "independent integer/byte oracle tests")]
    mod tests {
        use super::*;
        use num_bigint::BigUint;

        #[test]
        fn sizing_matches_biguint_and_is_minimal() {
            let mut sets = vec![(
                ChallengeSetSize::from_limbs([1, 0, 0, 0]),
                BigUint::from(1u8),
            )];
            for bits in [1, 64, 80, 127, 128, 130, 192, 255, 256, 300] {
                sets.push((
                    ChallengeSetSize::power_of_two(bits),
                    BigUint::from(1u8) << bits,
                ));
            }
            for (p, degree) in [
                (3, 1),
                ((1u128 << 64) - 59, 2),
                (u128::MAX - 274, 1),
                (3, 161),
                (3, 162),
            ] {
                sets.push((
                    ChallengeSetSize::field_order(p, degree).unwrap(),
                    BigUint::from(p).pow(degree),
                ));
            }
            for (set, exact) in sets {
                for loss in [1, 2, 3, 19, 648, (1 << 48) - 1, 1 << 48, u64::MAX] {
                    for target_bits in [0, 1, 64, 128, 130, 192] {
                        let rhs = BigUint::from(loss) << target_bits;
                        let expected = (0..=48).find(|&g| (&exact << g) >= rhs);
                        let actual = work_bits_for_loss_v1(loss, set, target_bits);
                        assert_eq!(
                            actual.ok(),
                            expected,
                            "loss={loss}, size={exact}, target={target_bits}"
                        );
                        if let Ok(g) = actual {
                            assert!((&exact << g) >= rhs);
                            assert!(g == 0 || (&exact << (g - 1)) < rhs);
                        }
                    }
                }
            }
        }

        #[test]
        fn gates_match_integer_and_single_bit_oracles() {
            for bits in 0..=256 {
                assert!(gate_passes_v1(bits, &[0; 32]).unwrap());
                for position in 0..256usize {
                    let mut gate = [0u8; 32];
                    *gate.get_mut(position / 8).unwrap() = 1 << (position % 8);
                    let mask = (BigUint::from(1u8) << bits) - 1u8;
                    let integer = BigUint::from_bytes_le(&gate);
                    let expected = (integer & mask) == BigUint::from(0u8);
                    assert_eq!(gate_passes_v1(bits, &gate), Ok(expected));
                    assert_eq!(expected, position >= bits as usize);
                }
            }
        }

        #[test]
        fn nonce_caps_and_fixed_width_bytes_match_integer_oracle() {
            for bits in 1..=48 {
                let policy = WorkPolicyV1::new(bits).unwrap();
                let limit = BigUint::from(1u8) << (bits + 16);
                assert_eq!(BigUint::from(policy.nonce_limit()), limit);
                assert_eq!(policy.gate_bits(), bits);
                let last = u64::try_from(policy.nonce_limit() - 1).unwrap();
                for nonce in [0, 1, last] {
                    let encoded = policy.encode_nonce(nonce).unwrap();
                    assert_eq!(BigUint::from_bytes_le(&encoded), BigUint::from(nonce));
                    assert_eq!(policy.decode_nonce(&encoded), Ok(nonce));
                }
                if let Ok(first_invalid) = u64::try_from(policy.nonce_limit()) {
                    assert_eq!(
                        policy.encode_nonce(first_invalid),
                        Err(WorkErrorV1::NonceOutOfRange)
                    );
                    assert_eq!(
                        policy.decode_nonce(&first_invalid.to_le_bytes()),
                        Err(WorkErrorV1::NonceOutOfRange)
                    );
                }
            }
            let policy = WorkPolicyV1::new(16).unwrap();
            assert_eq!(
                policy.encode_nonce(0x0102_0304),
                Ok([4, 3, 2, 1, 0, 0, 0, 0])
            );
            assert_eq!(
                policy.decode_nonce(&[4, 3, 2, 1, 0, 0, 0, 0]),
                Ok(0x0102_0304)
            );
            assert_eq!(
                WorkPolicyV1::new(48).unwrap().encode_nonce(u64::MAX),
                Ok([255; 8])
            );
        }

        #[test]
        fn zero_work_still_requires_eight_zero_bytes() {
            let policy = WorkPolicyV1::new(0).unwrap();
            assert_eq!(policy.nonce_limit(), 1);
            assert_eq!(policy.encode_nonce(0), Ok([0; 8]));
            assert_eq!(policy.decode_nonce(&[0; 8]), Ok(0));
            assert_eq!(
                policy.encode_nonce(1),
                Err(WorkErrorV1::NonzeroZeroWorkNonce)
            );
            assert_eq!(
                policy.decode_nonce(&1u64.to_le_bytes()),
                Err(WorkErrorV1::NonzeroZeroWorkNonce)
            );
            assert_eq!(policy.accepts_gate(&[255; 32]), Ok(true));
            for len in 0..=16 {
                if len != 8 {
                    assert_eq!(
                        policy.decode_nonce(&vec![0; len]),
                        Err(WorkErrorV1::InvalidNonceLength)
                    );
                }
            }
        }

        #[test]
        fn invalid_inputs_and_unrepresentable_search_caps_reject() {
            let set = ChallengeSetSize::power_of_two(128);
            assert_eq!(
                work_bits_for_loss_v1(0, set, 130),
                Err(WorkErrorV1::ZeroLoss)
            );
            assert_eq!(
                work_bits_for_loss_v1(1, ChallengeSetSize::from_limbs([0; 4]), 130),
                Err(WorkErrorV1::ZeroChallengeSet)
            );
            assert_eq!(
                work_bits_for_loss_v1(1, set, 193),
                Err(WorkErrorV1::TargetBitsTooLarge)
            );
            assert_eq!(
                work_bits_for_loss_v1(1, ChallengeSetSize::power_of_two(80), 128),
                Ok(48)
            );
            assert_eq!(
                work_bits_for_loss_v1(1, ChallengeSetSize::power_of_two(79), 128),
                Err(WorkErrorV1::Unattainable)
            );
            for bits in [49, 57, 240, 256] {
                assert_eq!(WorkPolicyV1::new(bits), Err(WorkErrorV1::NonceCapOverflow));
            }
            for bits in [257, u32::MAX] {
                assert_eq!(
                    WorkPolicyV1::new(bits),
                    Err(WorkErrorV1::GateBitsOutOfRange)
                );
                assert_eq!(
                    gate_passes_v1(bits, &[0; 32]),
                    Err(WorkErrorV1::GateBitsOutOfRange)
                );
            }
            for len in [0, 31, 33, 64] {
                assert_eq!(
                    gate_passes_v1(0, &vec![0; len]),
                    Err(WorkErrorV1::InvalidGateLength)
                );
            }
            let policy = WorkPolicyV1::new(12).unwrap();
            assert_eq!(
                policy.decode_nonce(&(1u64 << 28).to_le_bytes()),
                Err(WorkErrorV1::NonceOutOfRange)
            );
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::{
        grind_bits_for_loss, require_no_pow, ChallengeSetSize, GrindBitsError, MAX_POW_BITS,
        MAX_SECURITY_BITS,
    };
    use num_bigint::BigUint;

    fn big(size: ChallengeSetSize) -> BigUint {
        (BigUint::from(size.hi) << 128u32) | BigUint::from(size.lo)
    }

    fn capped(value: BigUint) -> BigUint {
        value.min((BigUint::from(1u8) << 256u32) - 1u8)
    }

    /// The least `b ≤ MAX_POW_BITS` with `|C| · 2^b ≥ L · 2^λ`, in unbounded
    /// integers.
    fn oracle(loss: u64, cardinality: &BigUint, security_bits: u32) -> Option<u32> {
        let target = BigUint::from(loss) << security_bits;
        (0..=MAX_POW_BITS).find(|&bits| (cardinality << bits) >= target)
    }

    const P128: u128 = u128::MAX - 274;
    const P64: u128 = (1 << 64) - 59;

    /// `(modulus, degree)` pairs on both sides of the 256-bit cap.
    const FIELDS: [(u128, u32); 9] = [
        (2, 1),
        (P64, 2),
        (P128, 1),
        (P128, 2),
        (P128, 3),
        (u128::MAX, 2),
        (u128::MAX, 3),
        (3, 161),
        (3, 162),
    ];

    const POWERS: [u32; 12] = [0, 1, 63, 64, 102, 103, 125, 127, 128, 192, 255, 1000];

    fn sets() -> Vec<(ChallengeSetSize, BigUint)> {
        let fields = FIELDS.iter().map(|&(modulus, degree)| {
            (
                ChallengeSetSize::field_order(modulus, degree).unwrap(),
                BigUint::from(modulus).pow(degree),
            )
        });
        let powers = POWERS.iter().map(|&bits| {
            (
                ChallengeSetSize::power_of_two(bits),
                BigUint::from(1u8) << bits,
            )
        });
        fields.chain(powers).collect()
    }

    #[test]
    fn sizes_are_exact_below_the_cap_and_saturate_above() {
        for (size, exact) in sets() {
            assert_eq!(big(size), capped(exact.clone()), "{exact}");
        }
        assert!(BigUint::from(3u8).pow(161) < BigUint::from(1u8) << 256u32);
        assert!(BigUint::from(3u8).pow(162) > BigUint::from(1u8) << 256u32);
        assert_eq!(
            ChallengeSetSize::field_order(3, 162).unwrap(),
            ChallengeSetSize::power_of_two(256)
        );
    }

    #[test]
    fn grind_bits_match_the_unbounded_oracle() {
        let losses = [
            1,
            2,
            3,
            8,
            (1 << 24) - 1,
            1 << 24,
            (1 << 24) + 1,
            (1 << 25) - 1,
            1 << 25,
            (1 << 25) + 1,
            (1 << 57) - 1,
            1 << 57,
            (1 << 57) + 1,
            u64::MAX,
        ];
        for (size, exact) in sets() {
            for loss in losses {
                for security_bits in [0, 5, 64, 100, 128, MAX_SECURITY_BITS] {
                    assert_eq!(
                        grind_bits_for_loss(loss, size, security_bits).ok(),
                        oracle(loss, &exact, security_bits),
                        "size={exact}, loss={loss}, security_bits={security_bits}"
                    );
                }
            }
        }
    }

    /// Raising the cap from 25 to 57 bits changes no answer below it: every
    /// input that the 25-bit cap answered gets the same difficulty, and only
    /// inputs it called unattainable may now get one, of 26 to 57 bits. The
    /// 25-bit boundary cases from before the change are pinned here.
    #[test]
    fn raising_the_cap_only_answers_formerly_unattainable_inputs() {
        const OLD_MAX_POW_BITS: u32 = 25;
        let losses = [1, 2, 3, 8, (1 << 25) - 1, 1 << 25, 1 << 40, u64::MAX];
        let near_the_caps = [70, 71, 80, 102, 103].map(|bits| {
            (
                ChallengeSetSize::power_of_two(bits),
                BigUint::from(1u8) << bits,
            )
        });
        for (size, exact) in sets().into_iter().chain(near_the_caps) {
            for loss in losses {
                for security_bits in [0, 5, 64, 100, 128, MAX_SECURITY_BITS] {
                    let target = BigUint::from(loss) << security_bits;
                    let old = (0..=OLD_MAX_POW_BITS).find(|&bits| (&exact << bits) >= target);
                    let new = grind_bits_for_loss(loss, size, security_bits);
                    match old {
                        Some(bits) => assert_eq!(new, Ok(bits)),
                        None => assert!(
                            matches!(new, Ok(26..=57) | Err(GrindBitsError::Unattainable)),
                            "size={exact}, loss={loss}, security_bits={security_bits}"
                        ),
                    }
                }
            }
        }
        let fp128 = ChallengeSetSize::field_order(P128, 1).unwrap();
        assert_eq!(grind_bits_for_loss((1 << 25) - 1, fp128, 128), Ok(25));
        assert_eq!(grind_bits_for_loss(1 << 25, fp128, 128), Ok(26));
        let set = ChallengeSetSize::power_of_two(103);
        assert_eq!(grind_bits_for_loss(1, set, 128), Ok(25));
        assert_eq!(grind_bits_for_loss(2, set, 128), Ok(26));
        let set = ChallengeSetSize::power_of_two(102);
        assert_eq!(grind_bits_for_loss(1, set, 128), Ok(26));
    }

    #[test]
    fn the_last_supported_difficulty_is_exact() {
        assert_eq!(MAX_POW_BITS, 57);
        let fp128 = ChallengeSetSize::field_order(P128, 1).unwrap();
        assert_eq!(grind_bits_for_loss((1 << 57) - 1, fp128, 128), Ok(57));
        assert_eq!(
            grind_bits_for_loss(1 << 57, fp128, 128),
            Err(GrindBitsError::Unattainable)
        );
        // Equality reaches the target: 2^71 · 2^57 = 1 · 2^128.
        let set = ChallengeSetSize::power_of_two(71);
        assert_eq!(grind_bits_for_loss(1, set, 128), Ok(MAX_POW_BITS));
        assert_eq!(
            grind_bits_for_loss(2, set, 128),
            Err(GrindBitsError::Unattainable)
        );
        assert_eq!(
            grind_bits_for_loss(1, ChallengeSetSize::power_of_two(70), 128),
            Err(GrindBitsError::Unattainable)
        );
        // Difficulty above λ rounds the target up: 2 · 2^6 ≥ 3 · 2^5 > 2 · 2^5.
        assert_eq!(
            grind_bits_for_loss(3, ChallengeSetSize::power_of_two(1), 5),
            Ok(6)
        );
    }

    #[cfg(feature = "solinas")]
    #[test]
    fn pseudo_mersenne_codecs_count_their_fields() {
        use crate::ChallengeCodec;
        use jolt_field::{
            Ext2, FpExt4, FpExt8, Prime128Offset275, Prime24Offset3, Prime32Offset99,
            Prime64Offset59,
        };

        let order = |modulus, degree| ChallengeSetSize::field_order(modulus, degree).unwrap();
        assert_eq!(Prime128Offset275::CHALLENGE_SET_SIZE, order(P128, 1));
        assert_eq!(Prime24Offset3::CHALLENGE_SET_SIZE, order((1 << 24) - 3, 1));
        assert_eq!(
            FpExt4::<Prime32Offset99>::CHALLENGE_SET_SIZE,
            order((1 << 32) - 99, 4)
        );
        assert_eq!(
            FpExt8::<Prime24Offset3>::CHALLENGE_SET_SIZE,
            order((1 << 24) - 3, 8)
        );
        let ext2 = Ext2::<Prime64Offset59>::CHALLENGE_SET_SIZE;
        assert_eq!(ext2, order(P64, 2));
        for (d, bits) in [(1, 1), (2, 2), (3, 2), (8, 4)] {
            assert_eq!(grind_bits_for_loss(d, ext2, 128), Ok(bits), "d={d}");
        }
    }

    #[cfg(feature = "bn254")]
    #[test]
    fn bn254_codecs_count_their_fields() {
        use crate::ChallengeCodec;
        use jolt_field::{Fq, Fr};

        let r: &[u8] =
            b"21888242871839275222246405745257275088548364400416034343698204186575808495617";
        let q: &[u8] =
            b"21888242871839275222246405745257275088696311157297823662689037894645226208583";
        for (size, modulus) in [(Fr::CHALLENGE_SET_SIZE, r), (Fq::CHALLENGE_SET_SIZE, q)] {
            assert_eq!(big(size), BigUint::parse_bytes(modulus, 10).unwrap());
            for d in [2, 3, 8, u64::MAX] {
                assert_eq!(grind_bits_for_loss(d, size, 128), Ok(0), "d={d}");
            }
            // 4 · |F| < (2^64 - 1) · 2^192 ≤ 8 · |F|.
            assert_eq!(grind_bits_for_loss(u64::MAX, size, 192), Ok(3));
        }
    }

    /// fp128 challenges are priced at the full order `p = 2^128 − 275`: a
    /// loss factor that is not a power of two needs `⌈log₂ L⌉` bits.
    #[cfg(feature = "solinas")]
    #[test]
    fn fp128_codecs_use_the_full_order() {
        use crate::{ChallengeCodec, SECURITY_BITS};
        use jolt_field::{Prime128Offset275, Prime128OffsetA7F7};

        for set in [
            <Prime128Offset275 as ChallengeCodec>::CHALLENGE_SET_SIZE,
            <Prime128OffsetA7F7 as ChallengeCodec>::CHALLENGE_SET_SIZE,
        ] {
            for (loss, bits) in [(1, 1), (2, 2), (3, 2), (6, 3), (10, 4), (27, 5), (42, 6)] {
                assert_eq!(
                    grind_bits_for_loss(loss, set, SECURITY_BITS),
                    Ok(bits),
                    "L={loss}"
                );
            }
        }
    }

    #[cfg(feature = "binary")]
    #[test]
    fn binary_codecs_count_their_fields() {
        use crate::ChallengeCodec;
        use jolt_field::{F128, F192, F64, F8};

        assert_eq!(F8::CHALLENGE_SET_SIZE, ChallengeSetSize::power_of_two(8));
        assert_eq!(F64::CHALLENGE_SET_SIZE, ChallengeSetSize::power_of_two(64));
        assert_eq!(
            F128::CHALLENGE_SET_SIZE,
            ChallengeSetSize::power_of_two(128)
        );
        assert_eq!(
            F192::CHALLENGE_SET_SIZE,
            ChallengeSetSize::power_of_two(192)
        );
        assert_eq!(grind_bits_for_loss(2, F128::CHALLENGE_SET_SIZE, 128), Ok(1));
        assert_eq!(
            grind_bits_for_loss(u64::MAX, F192::CHALLENGE_SET_SIZE, 128),
            Ok(0)
        );
    }

    #[test]
    fn rejects_invalid_inputs() {
        let set = ChallengeSetSize::power_of_two(128);
        assert_eq!(
            grind_bits_for_loss(0, set, 128),
            Err(GrindBitsError::ZeroLoss)
        );
        assert_eq!(
            grind_bits_for_loss(1, set, MAX_SECURITY_BITS + 1),
            Err(GrindBitsError::SecurityBitsTooLarge)
        );
        for (modulus, degree) in [(0, 1), (1, 1), (2, 0)] {
            assert_eq!(
                ChallengeSetSize::field_order(modulus, degree),
                Err(GrindBitsError::InvalidFieldOrder)
            );
        }
    }

    /// The largest loss is below `2^64`, so `2^192` challenges need no proof
    /// of work at 128 bits and `2^191` do.
    #[test]
    fn require_no_pow_holds_only_for_wide_sets() {
        assert_eq!(require_no_pow(ChallengeSetSize::power_of_two(192)), Ok(()));
        assert_eq!(
            require_no_pow(ChallengeSetSize::power_of_two(191)),
            Err(GrindBitsError::NeedsProofOfWork)
        );
    }
}
