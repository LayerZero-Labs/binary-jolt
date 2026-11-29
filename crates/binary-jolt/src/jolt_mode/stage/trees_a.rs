//! Trees A (README 5.0): every pending address claim, grouped by D (offsets D = 4, shift amount D = 8, the
//! RAM group D = 32 with two trees whose L leaf values are sent once, J13.3).
//!
//! The pool's address claims, in production order (the Routers' shift amount and load offset, the store offset, RAM
//! Twist's RA(r_t) and RA(r′) at r_k and RA(r′) at (r_f ‖ c)), go through the RV64IMAC protocol's merge (the two claims at r_k are
//! one function and merge; the final-RAM RA has another ρ and stays), then one batch of trees per D, ascending. The
//! RAM group's trees are on the same columns, so their leaf values are sent once (`tree::prove_shared`); the L
//! column claims on ramaddr enter the pool once and go to DL-A.

use super::ram::ramaddr_bits;
use crate::protocol::{EqAddrClaim, Error, Result};
use crate::tree;
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ};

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

/// Whether a batch is the RAM group: two or more trees, all on the ramaddr columns.
fn shared(g: &[EqAddrClaim], ramaddr: &[usize]) -> bool {
    g.len() > 1 && g.iter().all(|c| c.bits == ramaddr)
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let ramaddr = ramaddr_bits(p).ok_or(Error::Witness("Trees A: ramaddr columns"))?;
    let all: Vec<EqAddrClaim> = pool.take_addr().into_iter().map(|(_, c)| c).collect();
    let merged = tree::merge_prove(tr, &wit.cpu.planes(), &all)?;
    let mut claims = Vec::new();
    for g in groups(merged) {
        claims.extend(if shared(&g, ramaddr) {
            tree::prove_shared(tr, &wit.cpu.planes(), &p.circuits.map, &g)?
        } else {
            tree::prove(tr, &wit.cpu.planes(), &p.circuits.map, &g)?
        });
    }
    pool.push(tag::TREES_A, Claims { claims, ..Claims::default() });
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, p: &PublicJ, pool: &mut Pool) -> Result<()> {
    let ramaddr = ramaddr_bits(p).ok_or(Error::Reject("Trees A: ramaddr columns"))?;
    let all: Vec<EqAddrClaim> = pool.take_addr().into_iter().map(|(_, c)| c).collect();
    let merged = tree::merge_verify(tr, &all)?;
    let mut claims = Vec::new();
    for g in groups(merged) {
        claims.extend(if shared(&g, ramaddr) {
            tree::verify_shared(tr, &p.circuits.map, &g)?
        } else {
            tree::verify(tr, &p.circuits.map, &g)?
        });
    }
    pool.push(tag::TREES_A, Claims { claims, ..Claims::default() });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::K;

    fn c(bits: Vec<usize>) -> EqAddrClaim {
        let rho = vec![K::from_raw(0); bits.len()];
        EqAddrClaim { bits, rho, point: vec![], value: K::from_raw(0) }
    }

    /// Kind 1's Trees A batches: offsets (3 bits, D = 4) twice, the shift amount (6 bits, D = 8), the RAM group
    /// (L = 24 bits, D = 32, two trees, shared); D ascending.
    #[test]
    fn groups_by_d_and_the_ram_group_is_shared() {
        let ram: Vec<usize> = (100..124).collect();
        let g = groups(vec![c(vec![1, 2, 3, 4, 5, 6]), c(vec![7, 8, 9]), c(vec![10, 11, 12]), c(ram.clone()), c(ram.clone())]);
        assert_eq!(g.iter().map(|g| (g[0].bits.len(), g.len())).collect::<Vec<_>>(), vec![(3, 2), (6, 1), (24, 2)]);
        assert_eq!(g.iter().map(|g| shared(g, &ram)).collect::<Vec<_>>(), vec![false, false, true]);
        assert!(!shared(&[c(ram.clone())], &ram), "one tree: not a shared batch");
    }
}
