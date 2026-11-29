//! Generic absorb-only full-prefix SHAKE256 transcript.
//!
//! Queries run on clones. Only a passing nonce record is committed to the main
//! prefix; failed nonces, query trailers and challenge answers are never absorbed.
//! [`FramedPrefix`] also supports caller-bound setup namespaces and full context
//! records without a proof root, gate or nonce ceremony. Both paths share one
//! SHAKE256 engine. Selected namespace/statement/role/copy/codec admission remains
//! with the caller; generic namespace support admits no extra oracle roles.

mod backend;

pub use backend::{
    record_bytes, ChallengeTape, FramedPrefix, FullPrefix, FullPrefixError, PrefixLimits,
    QueryShape, RawTape, Record, RecordTag, TranscriptLimits, QUERY_SHAPE_BYTES,
    RECORD_HEADER_BYTES,
};
