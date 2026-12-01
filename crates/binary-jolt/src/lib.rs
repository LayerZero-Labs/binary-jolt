//! binary-jolt packed frontend (T74): execution, witness and the frontend reductions of
//! specs/binary-jolt. Experimental and non-admitted until T85.
pub mod bitz;
pub mod circuit;
pub mod dl;
pub mod columns;
pub(crate) mod coord;
pub mod eq;
pub mod exec;
pub mod frontend;
pub mod fpcheck;
pub mod inlines;
pub mod intmul;
pub mod jolt_eei;
pub mod mosaic;
pub mod mtable;
pub mod mtable_pair;
pub mod mstages;
#[cfg(test)]
mod madv;
#[cfg(test)]
mod madv_bitz;
#[cfg(test)]
mod madv_a;
#[cfg(test)]
mod madv_c;
#[cfg(test)]
mod madv_routing;
// kind 1: invalid-witness tests, one file per part of the Jolt mode.
#[cfg(test)]
mod madv_ja;
#[cfg(test)]
mod madv_jb1;
#[cfg(test)]
mod madv_jb2;
#[cfg(test)]
mod madv_jc;
#[cfg(test)]
mod madv_jd;
#[cfg(test)]
mod madv_jg;
#[cfg(test)]
mod madv_jk;
#[cfg(test)]
mod madv_jm;
#[cfg(test)]
mod madv_js;
pub mod next;
pub mod pool;
pub mod pcs;
pub mod rom;
pub mod router;
pub mod shout;
pub mod simd;
pub mod spartan;
pub(crate) mod spartan_batch;
pub mod statement;
/// Jolt-mode statement binding (J4s; J4 skeleton).
pub mod statement_jolt;
pub mod spartan2;
pub mod prodtree;
pub mod protocol;
pub mod sumcheck;
pub mod testkit;
pub mod timing;
/// J8 measurement hooks (I1-20): per-phase time, peak memory and NARG bytes.
pub mod measure;
pub mod tree;
pub mod twist;
/// kind 1, the Jolt-compatible mode (J4; not admitted). Ownership per file: the module's documentation.
pub mod jolt_mode;
pub mod witness;
pub mod workers;
