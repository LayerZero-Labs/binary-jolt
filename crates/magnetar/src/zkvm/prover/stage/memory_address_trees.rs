//! Trees A merges the two RAM read-address claims, then batches the address trees by layer.

use crate::protocol::{EqAddrClaim, Result};
use crate::subprotocols::tree;
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, VerifierJ};

/// At distance s from the root, every active tree uses s index variables and n cycle variables.
/// Stable sorting keeps load before store when their offset trees finish at the same depth.
fn deepest_first(mut roots: Vec<EqAddrClaim>) -> Vec<EqAddrClaim> {
    roots.sort_by_key(|c| std::cmp::Reverse(c.bits.len().next_power_of_two()));
    roots
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let all: Vec<EqAddrClaim> = pool.take_addr().into_iter().map(|(_, c)| c).collect();
    let planes = wit.cpu.planes();
    let roots = deepest_first(tree::merge_prove(tr, &planes, &all)?);
    let claims = tree::prove(tr, &planes, &p.circuits.map, &roots)?;
    pool.push(tag::TREES_A, Claims { claims, ..Claims::default() });
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, p: &PublicJ, pool: &mut Pool) -> Result<()> {
    let all: Vec<EqAddrClaim> = pool.take_addr().into_iter().map(|(_, c)| c).collect();
    let roots = deepest_first(tree::merge_verify(tr, &all)?);
    let claims = tree::verify(tr, &p.circuits.map, &roots)?;
    pool.push(tag::TREES_A, Claims { claims, ..Claims::default() });
    Ok(())
}
