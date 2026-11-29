//! RAM Twist kind 1 (J6.5): read checking with the region terms at ρ_z (step 1), the M0 terms (In, AdT,
//! AdU, Img through `ram::m0::M0Term`), the Val evaluation with the final-RAM term (step 2). Takes RamRv; pushes the
//! Mosaic claims (U, Inc_ram at three points), the slot claims (trusted advice, image), the DL-A claims (acc_ld,
//! acc_st) and the address claims (the merged RA, the final-RAM RA).
//!
//! The Routers' ramrv claims come only from the pool, `take_exact(RamRv, [ROUTERS, STORE])` (plan §2.15 interface
//! 18): input 0 the load Router's at (ρ1_o ‖ ρ1_t), input 1 the store Router's at (ρ2_o ‖ ρ2_t); another count, order
//! or producer is a rejection. The protocol is `crate::jolt_mode::ram::twist1`. The prover is `twist1::stage_prover()`:
//! J4a-p's fast prover (`crate::twist::kind1::Fast`), byte-identical to the dense reference
//! (`twist1::tests::assert_matches_reference`), which stays the definition of the bytes for small shapes.

use crate::columns::roles;
use crate::protocol::{Error, Result, Segment};
use crate::jolt_mode::ram::m0::{self, M0Term};
use crate::jolt_mode::ram::check::check;
use crate::jolt_mode::ram::twist1::{stage_prover, Twist1, Twist1Prove};
use crate::jolt_mode::types::{tag, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ};

/// The ramaddr bits' z columns: L of them, L the window's.
pub(crate) fn ramaddr_bits<'a>(p: &'a PublicJ) -> Option<&'a [usize]> {
    let bits = p.circuits.cpu.segments.get(roles::RAMADDR)?;
    (bits.len() == p.ram.window.l as usize).then_some(bits.as_slice())
}

/// Borrows a side's M0 terms (interface 20's boxes) as the `&dyn M0Term` slice `Twist1` and `Trace1` take.
fn refs<'a>(terms: &'a m0::Terms) -> Vec<&'a dyn M0Term> {
    terms.iter().map(|b| b.as_ref() as &dyn M0Term).collect()
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let inputs = pool.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).map_err(|_| Error::Witness("RAM Twist inputs"))?;
    let bits = ramaddr_bits(p).ok_or(Error::Witness("RAM Twist address columns"))?;
    // Interface 20 (review M2): the verifier's terms, from PublicJ alone, and the prover's sources, built by each
    // owner from its witness (J4c's AdU/AdT, J4b2's Img; a part not built yet fails closed with a witness error).
    // Twist1::prover_values checks them term by term against the verifier's.
    let (public, sources) = (m0::verifier_terms(p)?, m0::prover_terms(p, wit)?);
    let (public, sources) = (refs(&public), refs(&sources));
    // J6's obligations on the witness, before the transcript (a witness error, never a proof of a false statement).
    check(&p.ram, wit.ram).map_err(|_| Error::Witness("J4a: the RAM witness violates J6 (ram::check)"))?;
    let tw = Twist1 { bits, masks: &p.ram.masks, output: &p.ram.output, terms: &public };
    let out = stage_prover().prove(&tw, tr, &wit.ram.trace(&sources), &inputs)?;
    pool.push(tag::RAM, out);
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, p: &PublicJ, pool: &mut Pool) -> Result<()> {
    let inputs = pool.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE])?;
    let bits = ramaddr_bits(p).ok_or(Error::Reject("RAM Twist address columns"))?;
    let public = m0::verifier_terms(p)?;
    let public = refs(&public);
    let tw = Twist1 { bits, masks: &p.ram.masks, output: &p.ram.output, terms: &public };
    let out = tw.verify(tr, &inputs)?;
    pool.push(tag::RAM, out);
    Ok(())
}
