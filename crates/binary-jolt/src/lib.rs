//! Magnetar's bit-sliced RISC-V execution witness, binary-field proof reductions and commitment backends.
pub mod bitz;
pub mod circuit;
pub mod dl;
pub mod columns;
pub mod eq;
pub mod exec;
pub mod field;
pub mod fpcheck;
pub mod inlines;
pub mod jolt_eei;
pub mod mosaic;
pub mod mtable;
pub mod next;
pub mod pool;
pub mod pcs;
pub mod rom;
pub mod router;
pub mod simd;
pub mod spartan;
pub mod statement;
/// Public statement binding for Jolt guests.
pub mod statement_jolt;
pub mod protocol;
pub mod sumcheck;
pub mod timing;
/// J8 measurement hooks (I1-20): per-phase time, peak memory and NARG bytes.
pub mod measure;
pub mod tree;
pub mod twist;
/// Proof construction and verification for Jolt-compatible guests.
pub mod prover;
pub mod witness;
pub mod workers;
