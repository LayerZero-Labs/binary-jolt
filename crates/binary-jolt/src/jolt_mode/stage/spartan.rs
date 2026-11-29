//! CPU Spartan on the kind-1 circuit (README 5.1; J9.1: no `public.output` block; z within 2^10 columns).
//! Pushes its Z_b claims (committed) and its virtual-block claims (pool).
//!
//! Implemented by J4k: [`crate::spartan::prove`] and [`crate::spartan::verify_k1`] on `circuits.cpu`.

use crate::protocol::Result;
use crate::jolt_mode::types::{Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ};

/// The pool tag of this stage's claims (J4 plan §2.15 item 16).
pub const STAGE: &str = crate::jolt_mode::types::tag::SPARTAN;

/// CPU Spartan on the kind-1 circuit: its Z_b claims in ascending z base (committed blocks to Mosaic, virtual blocks
/// to their owners through the pool).
pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let out = crate::spartan::prove(tr, &pub_.circuits.cpu, &wit.cpu.planes(), pub_.params.n)?;
    pool.push(STAGE, Claims { claims: out.claims, ..Default::default() });
    Ok(())
}

/// The verifier of [`prove`]: no public block (J9.1), so no public output is read.
pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let out = crate::spartan::verify_k1(tr, &pub_.circuits.cpu, pub_.params.n)?;
    pool.push(STAGE, Claims { claims: out.claims, ..Default::default() });
    Ok(())
}
