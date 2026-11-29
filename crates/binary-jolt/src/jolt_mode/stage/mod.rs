//! The kind-1 stages, one file per stage, each owned by one lane (named in its first line). Every stage has one
//! shape (frozen by the J4 skeleton):
//!
//! ```text
//! prove(tr, &PublicJ, &WitnessJ, &mut Pool) -> Result<()>
//! verify(tr, &PublicJ, &mut Pool) -> Result<()>
//! ```
//!
//! A stage takes the claims of the segments it owns from the pool (`Pool::take`, in production order) and pushes
//! what it produces under its tag (`types::tag`, `Pool::push`). The orchestrator ([`crate::jolt_mode::frontend`], J4.0) only fixes
//! J13.2's order, so implementing a stage never edits it.

pub mod dl;
pub mod mblock;
pub mod mosaic;
pub mod next;
pub mod ram;
pub mod register;
pub mod routers;
pub mod shout;
pub mod spartan;
pub mod trees_a;
pub mod trees_b;
