//! Trees B (README 5.0) on the 7-bit register addresses (D = 8): every pending address claim.
//!
//! The pending address claims at this point are the register Twist's (RA1, RA2, WA; J13.2 stages 14-15): Trees A took
//! the RAM group's and Trees M the M Router's. The RV64IMAC protocol's stage with 7 address bits (J8.4): the claims at a common point
//! are merged (`tree::merge_prove`), then one product tree group with D = 8 discharges them into Mosaic claims on the
//! address bits. Any other pending claim is refused (fail closed).

use crate::columns::ColumnMap;
use crate::protocol::{Claim, EqAddrClaim, Error, ProverTr, Result, VerifierTr};
use crate::tree;
use crate::witness::Planes;
use crate::jolt_mode::cells::REG_BITS;
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, Side, VerifierJ};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::K;

    fn addr(bits: usize) -> EqAddrClaim {
        let k = |v: u128| K::from_raw(v);
        EqAddrClaim { bits: (0..bits).collect(), rho: (0..bits as u128).map(k).collect(), point: vec![k(1)], value: k(2) }
    }

    fn pool_with(claims: Vec<EqAddrClaim>) -> Pool {
        let mut pool = Pool::default();
        pool.push(tag::REGISTER, Claims { addr: claims, ..Claims::default() });
        pool
    }

    #[test]
    fn takes_every_pending_register_address_claim() {
        let mut pool = pool_with(vec![addr(7), addr(7), addr(7)]);
        assert_eq!(pending(&mut pool, Side::Verifier).unwrap().len(), 3);
        assert!(pool.take_addr().is_empty(), "nothing is left pending");
    }

    #[test]
    fn refuses_other_address_claims_fail_closed() {
        let bad = [vec![], vec![addr(7), addr(6)], vec![addr(8)], vec![addr(32)]];
        // A 7-bit claim of another producer (a misrouted claim of another circuit) is refused too.
        let mut pool = pool_with(vec![addr(7)]);
        pool.push(tag::RAM, Claims { addr: vec![addr(7)], ..Claims::default() });
        assert!(matches!(pending(&mut pool, Side::Verifier), Err(Error::Reject(_))), "a RAM address claim");
        for claims in bad {
            let n = claims.len();
            assert!(matches!(pending(&mut pool_with(claims.clone()), Side::Verifier), Err(Error::Reject(_))), "{n} claims");
            assert!(matches!(pending(&mut pool_with(claims), Side::Prover), Err(Error::Witness(_))), "{n} claims");
        }
    }

    /// Trees B on 7-bit address claims (the RV64IMAC protocol's fixture lends the bit columns: three 7-bit windows of its RAM address,
    /// two at one point as RA1 and RA2 are, and the first again at another point, as WA is at r_t and r'): the merge
    /// and the D = 8 group prove and verify, every leaf claim is true on its column, and a wrong claim value or a
    /// flipped proof bit is rejected.
    #[test]
    fn seven_bit_trees_roundtrip_and_reject_forgeries() {
        use crate::protocol::{jt, mle, TestRng};
        let f = crate::testkit::fixture(9, 41);
        let ram = f.circuit.segments["c0.ramaddr"].clone();
        let w = REG_BITS as usize;
        assert!(ram.len() >= w + 2);
        let mut rng = TestRng(9);
        let (p1, p2) = (rng.ks(f.n), rng.ks(f.n));
        // Windows at offsets 0, 1 and the top of the address.
        let start = [0, 1, ram.len() - w];
        let claim = |k: usize, point: &[K], rng: &mut TestRng| {
            let bits = ram[start[k]..start[k] + w].to_vec();
            let rho = rng.ks(w);
            let value = tree::ra_value(&f.planes, &bits, &rho, point);
            EqAddrClaim { bits, rho, point: point.to_vec(), value }
        };
        let mut claims = vec![claim(0, &p1, &mut rng), claim(1, &p1, &mut rng), claim(2, &p2, &mut rng)];
        // The first function again at p2: merged with the first claim (one tree per function).
        let again = EqAddrClaim { point: p2.clone(), value: tree::ra_value(&f.planes, &claims[0].bits, &claims[0].rho, &p2), ..claims[0].clone() };
        claims.push(again);
        let mut p = jt::prover(b"trees_b");
        let proved = prove_on(&mut p, &f.planes, &f.map, &claims).expect("honest");
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"trees_b", &narg);
        let verified = verify_on(&mut v, &f.map, &claims).expect("verifies");
        v.finish().unwrap();
        assert_eq!(proved, verified);
        assert_eq!(verified.len(), 3 * w, "one Mosaic claim per address bit");
        for (k, c) in verified.iter().enumerate() {
            let z = claims[k / w].bits[k % w];
            let (_, _, lw) = f.map.locate(z).unwrap();
            assert_eq!(c.value, mle(&f.column_table(z), &c.point[lw..]), "leaf claim {k}");
        }
        // A wrong claim value, and each flipped byte of the first 64 of the proof, are rejected.
        let mut bad = claims.clone();
        bad[3].value += K::from_raw(1);
        let mut v = jt::verifier(b"trees_b", &narg);
        assert!(verify_on(&mut v, &f.map, &bad).and_then(|_| v.finish()).is_err(), "a wrong claim value");
        for at in 0..64.min(narg.len()) {
            let forged = crate::jolt_mode::testkit::flip(&narg, at, 0);
            let mut v = jt::verifier(b"trees_b", &forged);
            assert!(verify_on(&mut v, &f.map, &claims).and_then(|_| v.finish()).is_err(), "flipped byte {at}");
        }
    }
}
