// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
#![doc = include_str!("../README.md")]
#![no_std]

extern crate alloc;
// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): a parallel build runs on Rayon, which needs `std`
// already, and reads the hardware thread count from it.
#[cfg(feature = "parallel")]
extern crate std;

mod basis;
mod butterfly;
mod byte_lde;
mod cache;
mod domain;
mod encoder;
mod lch;
mod naive;
mod poly;
mod staging;
mod traits;

pub use basis::BasisNtt;
pub use butterfly::ButterflyField;
pub use byte_lde::RijndaelLde;
pub use domain::{domain_point, domain_point_steps, subspace_polynomial};
pub use encoder::{AdditiveRsEncoder, EncodableLevel};
pub use lch::LchNtt;
pub use naive::NaiveAdditiveNtt;
pub use poly::PolyBasisNtt;
pub use traits::AdditiveNtt;
