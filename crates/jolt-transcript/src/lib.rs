// Modified by LayerZero Labs in 2026 (from Jolt); see MODIFICATIONS.md.
//! Fiat-Shamir transcripts for Jolt, backed by spongefish.
//!
//! The prover runs spongefish's `ProverState` and the verifier its
//! `VerifierState`. [`Transcript`] and [`FieldTranscript`] are the operations
//! both sides share: public messages, field challenges through each field's
//! [`ChallengeCodec`], and proof-of-work steps whose nonce the proof carries.
//! [`ProverTranscript`] and [`VerifierTranscript`] add the NARG string.
//! [`prover_transcript`] and [`verifier_transcript`] bind the session and the
//! public statement before the first message.
//!
//! The transcript is positional and word aligned: no message carries a label,
//! and every absorb and squeeze is a whole number of eight-byte words
//! ([`PROTOCOL_ID`] lists the layout).
//!
//! The sponge is spongefish's `Keccak` (`transcript-keccak`, the default).
//! Field challenges need uniform squeezed bytes ([`UniformBytes`]). This fork
//! keeps only the Keccak sponge and the binary and Solinas fields that
//! binary-jolt and Akita use (MODIFICATIONS.md).

#![deny(missing_docs)]
// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]

mod challenge;
mod codec;
mod digest_hash;
pub mod full_prefix;
pub mod grind_bits;
mod pow;
mod prover;
#[cfg(feature = "test-utils")]
mod scripted;
mod setup;
mod shake128;
mod transcript;
mod verifier;

pub use challenge::{ChallengeCodec, UniformBytes, MAX_CHALLENGE_BYTES};
pub use codec::{protocol_tag, word_padding, BytesMsg, NargMessage, TAG_BYTES, WORD_BYTES};
pub use digest_hash::{DigestHash, DigestHasher, DIGEST_HASH};
pub use grind_bits::{
    grind_bits_for_loss, require_no_pow, ChallengeSetSize, GrindBitsError, MAX_POW_BITS,
    SECURITY_BITS,
};
#[cfg(feature = "prover-grinding")]
pub use pow::{set_pow_search, PowProbe, PowSearch};
pub use prover::{ProverInit, ProverTranscript};
#[cfg(feature = "test-utils")]
pub use scripted::{Script, ScriptedTranscript, TranscriptEvent};
pub use setup::{prover_transcript, session_id, verifier_transcript, PROTOCOL_ID};
pub use shake128::{ProverState, Shake128, Shake128Hasher};
pub use spongefish::{Encoding, VerificationError, VerifierState};
pub use transcript::{FieldTranscript, Transcript};
pub use verifier::{VerifierInit, VerifierTranscript};

/// Spongefish's Keccak-f[1600] duplex sponge.
#[cfg(feature = "transcript-keccak")]
pub use spongefish::instantiations::Keccak;
