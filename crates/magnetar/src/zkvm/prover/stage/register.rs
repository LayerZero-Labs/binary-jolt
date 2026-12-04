//! Register Twist Jolt (J8.4): K = 128 cells, 7 address rounds, M0 = 0. Takes Rv1, Rv2, Wv (and the store
//! Router's rv2) in production order.
//!
//! The stage is `crate::subprotocols::twist::register`'s Jolt (`prove`, `verify_k1`) on the Jolt CPU circuit's 7-bit address
//! columns. Its inputs keep the RV64IMAC protocol's order ([`inputs`]): the first claim on each of Rv1, Rv2
//! and Wv (Spartan's), then every other claim on these segments in production order (the store Router's rv2, then the
//! M Router's). It pushes the Twist's Mosaic claims (4, as the RV64IMAC protocol's; J13.3) and its address claims RA1, RA2, WA for
//! bytecode Shout.
//!
//! The prover reads the run's register ports (ra1 | ra2 << 8 | wa << 16 per cycle, 7-bit cells: J3.1's 128) and
//! Inc_reg from `TraceJ` (`ports`, `inc_reg`), the same columns the RV64IMAC protocol's `TraceColumns` gives the historical RV64IMAC protocol.

use crate::protocol::{Claim, Error, Poly, Result, Segment};
use crate::subprotocols::twist::register;
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, Side, VerifierJ};

/// The register Twist's input claims, removed from the pool in the RV64IMAC protocol's order, with their producers checked (as
/// `Pool::take_exact` does for RAM Twist): Spartan's claims on Rv1, Rv2 and Wv, one each, first;
/// then the store Router's one claim on Rv2; then only DL-B's (its sources' claims, and the M Router's with an M table, ℓ ≠ 0).
/// Any other producer, count or order is refused.
pub fn inputs(pool: &mut Pool, side: Side) -> Result<Vec<Claim>> {
    let taken = pool.take(&[Segment::Rv1, Segment::Rv2, Segment::Wv]);
    let refuse = |why: &'static str| match side {
        Side::Prover => Error::Witness(why),
        Side::Verifier => Error::Reject(why),
    };
    let spartan: Vec<&Claim> = taken.iter().take(3).filter(|(by, _)| *by == tag::SPARTAN).map(|(_, c)| c).collect();
    let segs: Vec<Poly> = spartan.iter().map(|c| c.poly).collect();
    let three = [Segment::Rv1, Segment::Rv2, Segment::Wv].iter().all(|&s| segs.iter().filter(|&&p| p == Poly::Virtual(s)).count() == 1);
    if spartan.len() != 3 || !three {
        return Err(refuse("register Twist: not Spartan's three claims on Rv1, Rv2 and Wv first"));
    }
    match taken.get(3) {
        Some((by, c)) if *by == tag::STORE && c.poly == Poly::Virtual(Segment::Rv2) => {}
        _ => return Err(refuse("register Twist: not the store Router's claim on Rv2 after Spartan's")),
    }
    if taken[4..].iter().any(|(by, _)| *by != tag::DL_B) {
        return Err(refuse("register Twist: a claim on Rv1, Rv2 or Wv from a producer other than DL-B"));
    }
    let mut rest: Vec<Claim> = taken.into_iter().map(|(_, c)| c).collect();
    let mut out = Vec::with_capacity(rest.len());
    for seg in [Segment::Rv1, Segment::Rv2, Segment::Wv] {
        let k = rest.iter().position(|c| c.poly == Poly::Virtual(seg)).expect("checked above");
        out.push(rest.remove(k));
    }
    out.extend(rest);
    Ok(out)
}

fn push(pool: &mut Pool, out: register::RegOut) {
    pool.push(tag::REGISTER, Claims { claims: out.mosaic, addr: out.addr, ..Claims::default() });
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let inputs = inputs(pool, Side::Prover)?;
    let t = &wit.cpu.trace;
    let (ports, inc_reg) = (t.ports.read(), t.inc_reg.read());
    let columns = register::RegisterColumns { ports: &ports, inc_reg: &inc_reg };
    push(pool, register::prove_columns(tr, &pub_.circuits.cpu, columns, &inputs)?);
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let inputs = inputs(pool, Side::Verifier)?;
    push(pool, register::verify(tr, &pub_.circuits.cpu, &inputs)?);
    Ok(())
}
