//! Guest RAM Twist reduces reads, output and write protection to address, initial-memory and increment claims.

use crate::zkvm::columns::roles;
use crate::protocol::{Error, Result, Segment};
use crate::zkvm::prover::ram::m0::{self, M0Term};
use crate::zkvm::prover::ram::check::check;
use crate::zkvm::prover::ram::twist1::{stage_prover, Twist1, Twist1Prove};
use crate::zkvm::prover::types::{tag, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, VerifierJ};

/// The ramaddr bits' z columns: L of them, L the window's.
pub(crate) fn ramaddr_bits<'a>(p: &'a PublicJ) -> Option<&'a [usize]> {
    let bits = p.circuits.cpu.segments.get(roles::RAMADDR)?;
    (bits.len() == p.ram.window.l as usize).then_some(bits.as_slice())
}

/// Borrows a side's M0 terms as the `&dyn M0Term` slice `Twist1` and `Trace1` take.
fn refs<'a>(terms: &'a m0::Terms) -> Vec<&'a dyn M0Term> {
    terms.iter().map(|b| b.as_ref() as &dyn M0Term).collect()
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let inputs = pool.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).map_err(|_| Error::Witness("RAM Twist inputs"))?;
    let bits = ramaddr_bits(p).ok_or(Error::Witness("RAM Twist address columns"))?;
    // The verifier's terms, from PublicJ alone, and the prover's sources, built by each
    // owner from its witness (AdU/AdT, Img; a part not built yet fails closed with a witness error).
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
