//! Trees B (README 5.0) on the 7-bit register addresses (D = 8): every pending address claim.
//!
//! The pending address claims at this point are the register Twist's (RA1, RA2, WA; J13.2 stages 14-15): Trees A took
//! the RAM group's and Trees M the M Router's. The RV64IMAC protocol's stage with 7 address bits (J8.4): the claims at a common point
//! are merged (`tree::merge_prove`), then one product tree group with D = 8 discharges them into Mosaic claims on the
//! address bits. Any other pending claim is refused (fail closed).

use crate::zkvm::columns::ColumnMap;
use crate::protocol::{Claim, EqAddrClaim, Error, ProverTr, Result, VerifierTr};
use crate::subprotocols::tree;
use crate::zkvm::witness::Planes;
use crate::zkvm::prover::cells::REG_BITS;
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, Side, VerifierJ};

/// Every pending address claim: all the register Twist's (its producer checked), on 7
/// register-address bits.
fn pending(pool: &mut Pool, side: Side) -> Result<Vec<EqAddrClaim>> {
    let taken = pool.take_addr();
    let wrong = taken.iter().any(|(by, c)| *by != tag::REGISTER || c.bits.len() != REG_BITS as usize);
    let claims: Vec<EqAddrClaim> = taken.into_iter().map(|(_, c)| c).collect();
    if claims.is_empty() || wrong {
        let why = "Trees B: the pending address claims are not the register Twist's 7-bit claims";
        return Err(match side {
            Side::Prover => Error::Witness(why),
            Side::Verifier => Error::Reject(why),
        });
    }
    Ok(claims)
}

/// The prover on the bit planes and their column map: merge, then one D = 8 group; the bit claims for Mosaic.
fn prove_on<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<Vec<Claim>> {
    let merged = tree::merge_prove(tr, planes, claims)?;
    tree::prove(tr, planes, map, &merged)
}

/// The verifier of [`prove_on`].
fn verify_on<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<Vec<Claim>> {
    let merged = tree::merge_verify(tr, claims)?;
    tree::verify(tr, map, &merged).map_err(|e| match e {
        Error::Reject("product tree layer") => Error::Reject("Trees B: product tree layer"),
        e => e,
    })
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let claims = prove_on(tr, &wit.cpu.planes(), &pub_.circuits.map, &pending(pool, Side::Prover)?)?;
    pool.push(tag::TREES_B, Claims { claims, ..Claims::default() });
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let claims = verify_on(tr, &pub_.circuits.map, &pending(pool, Side::Verifier)?)?;
    pool.push(tag::TREES_B, Claims { claims, ..Claims::default() });
    Ok(())
}
