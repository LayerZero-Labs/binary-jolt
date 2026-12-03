//! Trees A merges the two RAM read-address claims and opens the address bits once.

use crate::protocol::{EqAddrClaim, Result};
use crate::subprotocols::tree;
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, VerifierJ};

/// The merged claims in batches of equal D, ascending (the RV64IMAC protocol's grouping, `frontend::tree_groups`).
fn groups(all: Vec<EqAddrClaim>) -> Vec<Vec<EqAddrClaim>> {
    let mut groups: Vec<(usize, Vec<EqAddrClaim>)> = Vec::new();
    for c in all {
        let d = c.bits.len().next_power_of_two();
        match groups.iter_mut().find(|(k, _)| *k == d) {
            Some((_, g)) => g.push(c),
            None => groups.push((d, vec![c])),
        }
    }
    groups.sort_by_key(|(d, _)| *d);
    groups.into_iter().map(|(_, g)| g).collect()
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let all: Vec<EqAddrClaim> = pool.take_addr().into_iter().map(|(_, c)| c).collect();
    let merged = tree::merge_prove(tr, &wit.cpu.planes(), &all)?;
    let mut claims = Vec::new();
    for g in groups(merged) {
        claims.extend(tree::prove(tr, &wit.cpu.planes(), &p.circuits.map, &g)?);
    }
    pool.push(tag::TREES_A, Claims { claims, ..Claims::default() });
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, p: &PublicJ, pool: &mut Pool) -> Result<()> {
    let all: Vec<EqAddrClaim> = pool.take_addr().into_iter().map(|(_, c)| c).collect();
    let merged = tree::merge_verify(tr, &all)?;
    let mut claims = Vec::new();
    for g in groups(merged) {
        claims.extend(tree::verify(tr, &p.circuits.map, &g)?);
    }
    pool.push(tag::TREES_A, Claims { claims, ..Claims::default() });
    Ok(())
}
