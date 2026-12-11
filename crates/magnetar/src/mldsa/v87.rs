// SPDX-License-Identifier: MIT OR Apache-2.0
//! The lane for ML-DSA-87: the parameter-generic lane sources compiled with [`params`] = `params87.rs`.
//!
//! Every lane source names its parameters through `super::params`, so the same files make one instance per
//! parameter set ([`super::v44`] is the other). The instances share no circuit, label or layout.

#[path = "params87.rs"]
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
#[path = "attacks_e2e.rs"]
mod attacks_e2e;
#[cfg(test)]
#[path = "bench.rs"]
mod bench;
#[cfg(test)]
#[path = "fixture.rs"]
mod fixture;
#[cfg(test)]
#[path = "tests.rs"]
pub(crate) mod tests;
