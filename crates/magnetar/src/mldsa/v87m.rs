// SPDX-License-Identifier: MIT OR Apache-2.0
//! The fixed-length message variant for ML-DSA-87 (specs/nullstar/mldsa.md V17): the lane sources compiled with
//! [`params`] = `params87m.rs` (512-byte messages hashed into μ by the lane). Its own circuit, labels and layout.

#[path = "params87m.rs"]
pub mod params;

pub use super::keccak;

#[path = "batch.rs"]
pub mod batch;
#[path = "circuit.rs"]
pub mod circuit;
#[path = "f2.rs"]
pub mod f2;
#[path = "expand_filter.rs"]
pub mod expand_filter;
#[path = "f2lane.rs"]
pub mod f2lane;
#[path = "keccak_gkr.rs"]
pub mod keccak_gkr;
#[path = "link.rs"]
pub mod link;
#[path = "pcs.rs"]
pub mod pcs;
#[path = "prime.rs"]
pub mod prime;
#[path = "reference.rs"]
pub mod reference;
#[path = "reshape.rs"]
pub mod reshape;

#[cfg(test)]
#[path = "tests.rs"]
pub(crate) mod tests;
