//! DL-A checks the AND word and the RAM address. DL-B and DL-C check the operand and control definitions.

use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::ColumnMap;
use crate::subprotocols::mtable::router;
use crate::protocol::{Claim, Error, Result, Segment};
use crate::zkvm::prover::circuit::ClaimManifest;
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, TreesMInput, WitnessJ};
use crate::zkvm::prover::{ProverJ, Side, VerifierJ};

/// DL-A's broadcast segments in kind 1: the RAM address block.
const DL_A: [Segment; 1] = [Segment::RamAddr];
const DL_B: [Segment; 2] = [Segment::Xa, Segment::B];
const DL_C: [Segment; 5] = [Segment::Ra1, Segment::Ra2, Segment::Wa, Segment::ModeGuard, Segment::StaticCause];

fn fail(side: Side, why: &'static str) -> Error {
    match side {
        Side::Prover => Error::Witness(why),
        Side::Verifier => Error::Reject(why),
    }
}

/// The segment a DL-A or DL-C manifest identifier names (its one word among the layers' blocks).
fn segment_of(id: &str) -> Option<Segment> {
    id.split(' ').find_map(|w| match w {
        "ramaddr" => Some(Segment::RamAddr),
        "mode_guard" => Some(Segment::ModeGuard),
        "static_cause" => Some(Segment::StaticCause),
        "ra1" => Some(Segment::Ra1),
        "ra2" => Some(Segment::Ra2),
        "wa" => Some(Segment::Wa),
        _ => None,
    })
}

/// The claims of `consumer` taken from the pool, in production order, checked claim by claim against the manifest:
/// the producing stage and the segment (J13.3: the order is normative).
fn take_checked(pool: &mut Pool, segs: &[Segment], manifest: &ClaimManifest, consumer: &str, side: Side) -> Result<Vec<Claim>> {
    let taken = pool.take(segs);
    let want = manifest.list(consumer).ok_or_else(|| fail(side, "kind 1: no claim list for this layer"))?;
    let same = |(by, c): &(&'static str, Claim), id: &crate::zkvm::prover::circuit::ClaimId| {
        *by == id.by && matches!(c.poly, crate::protocol::Poly::Virtual(s) if Some(s) == segment_of(&id.on))
    };
    if taken.len() != want.len() || !taken.iter().zip(want).all(|(t, id)| same(t, id)) {
        return Err(fail(side, "kind 1: claims not in the manifest's production order"));
    }
    Ok(taken.into_iter().map(|(_, c)| c).collect())
}

/// The producers that leave claims on xa and b for DL-B (J13.2): Spartan's Z_b, the shift Router's X_sh, DL-A's layers.
/// Trees A's address-tree outputs on b (the offsets' and the shift amount's columns) are among them, as the RV64IMAC protocol's DL-B takes
/// them (I1 on fibonacci).
const DL_B_PRODUCERS: [&str; 4] = [
    tag::SPARTAN,
    tag::ROUTERS,
    tag::TREES_A,
    tag::DL_A,
];

/// The claims on `segs` taken from the pool, each produced by one of `allowed`, in production order (monotone along
/// `tag::ORDER`): the intake check of a layer whose list the manifest does not enumerate (DL-B, the Router's inputs).
fn take_from(pool: &mut Pool, segs: &[Segment], allowed: &[&str], side: Side) -> Result<Vec<Claim>> {
    let taken = pool.take(segs);
    let rank = |t: &str| tag::ORDER.iter().position(|x| *x == t);
    let ok = taken.iter().all(|(by, _)| allowed.contains(by)) && taken.windows(2).all(|w| rank(w[0].0) <= rank(w[1].0));
    if !ok {
        return Err(fail(side, "kind 1: a claim from an unexpected producer or out of production order"));
    }
    Ok(taken.into_iter().map(|(_, c)| c).collect())
}

/// mcov, the M Router's coverage input inside DL-B: exactly one claim, from Spartan.
fn take_mcov(pool: &mut Pool, side: Side) -> Result<Claim> {
    let mut v = take_from(pool, &[Segment::Mcov], &[tag::SPARTAN], side)?;
    match (v.pop(), v.is_empty()) {
        (Some(c), true) => Ok(c),
        _ => Err(fail(side, "kind 1: mcov claims of another count")),
    }
}

fn push(pool: &mut Pool, stage: &'static str, claims: Vec<Claim>) {
    pool.push(stage, Claims { claims, ..Default::default() });
}

/// DL-A reduces the bitwise AND followed by the memory address.
pub fn prove_memory<P: ProverJ>(tr: &mut P, public: &PublicJ, witness: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let circuits = public.circuits;
    let (c, map) = (&circuits.cpu, &circuits.map);
    let planes = &witness.cpu.planes();
    let and_claim = pool.take_one(Segment::And)?;
    let out = crate::subprotocols::dl::prove_bitwise(tr, c, planes, Segment::And, &and_claim)?;
    push(pool, tag::DL_A, out.claims);
    let claims = take_checked(pool, &DL_A, &circuits.claims, tag::DL_A, Side::Prover)?;
    let out = crate::subprotocols::dl::prove_broadcast(tr, c, map, planes, &DL_A, &claims)?;
    push(pool, tag::DL_A, out.claims);
    Ok(())
}

pub fn verify_memory<V: VerifierJ>(tr: &mut V, public: &PublicJ, pool: &mut Pool) -> Result<()> {
    let circuits = public.circuits;
    let (c, map) = (&circuits.cpu, &circuits.map);
    let and_claim = pool.take_one(Segment::And)?;
    let out = crate::subprotocols::dl::verify_bitwise(tr, c, Segment::And, &and_claim)?;
    push(pool, tag::DL_A, out.claims);
    let claims = take_checked(pool, &DL_A, &circuits.claims, tag::DL_A, Side::Verifier)?;
    let out = crate::subprotocols::dl::verify_broadcast(tr, c, map, &DL_A, &claims)?;
    push(pool, tag::DL_A, out.claims);
    Ok(())
}

/// DL-C reduces register addresses, mode guards, and static causes.
pub fn prove_registers_and_control<P: ProverJ>(tr: &mut P, public: &PublicJ, witness: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let circuits = public.circuits;
    let (c, map) = (&circuits.cpu, &circuits.map);
    let planes = &witness.cpu.planes();
    let claims = take_checked(pool, &DL_C, &circuits.claims, tag::DL_C, Side::Prover)?;
    let out = crate::subprotocols::dl::prove_broadcast(tr, c, map, planes, &DL_C, &claims)?;
    push(pool, tag::DL_C, out.claims);
    Ok(())
}

pub fn verify_registers_and_control<V: VerifierJ>(tr: &mut V, public: &PublicJ, pool: &mut Pool) -> Result<()> {
    let circuits = public.circuits;
    let (c, map) = (&circuits.cpu, &circuits.map);
    let claims = take_checked(pool, &DL_C, &circuits.claims, tag::DL_C, Side::Verifier)?;
    let out = crate::subprotocols::dl::verify_broadcast(tr, c, map, &DL_C, &claims)?;
    push(pool, tag::DL_C, out.claims);
    Ok(())
}

/// DL-B reduces operand claims on xa and b, jointly with the multiplication router when present.
pub fn prove_operands<P: ProverJ>(tr: &mut P, public: &PublicJ, witness: &WitnessJ, pool: &mut Pool) -> Result<()> {
    if public.params.l != crate::subprotocols::mtable::NO_TABLE {
        return prove_b_router(tr, public, witness, pool);
    }
    let circuits = public.circuits;
    let (c, map) = (&circuits.cpu, &circuits.map);
    let planes = &witness.cpu.planes();
    let claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Prover)?;
    let out = crate::subprotocols::dl::prove_broadcast(tr, c, map, planes, &DL_B, &claims)?;
    push(pool, tag::DL_B, out.claims);
    Ok(())
}

pub fn verify_operands<V: VerifierJ>(tr: &mut V, public: &PublicJ, pool: &mut Pool) -> Result<()> {
    if public.params.l != crate::subprotocols::mtable::NO_TABLE {
        return verify_b_router(tr, public, pool);
    }
    let circuits = public.circuits;
    let (c, map) = (&circuits.cpu, &circuits.map);
    let claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Verifier)?;
    let out = crate::subprotocols::dl::verify_broadcast(tr, c, map, &DL_B, &claims)?;
    push(pool, tag::DL_B, out.claims);
    Ok(())
}

/// DL-B with an M table (ℓ ≠ 0; rv64m.md M11's R3, bitz.md M16): the M Router's t phase inside DL-B's sumcheck, which also takes
/// Spartan's mcov claim. Its weighted address claims (and the pair table's with design C) stay in the pool as Trees M's
/// input, for the Trees M lane's fork ([`prove_m_trees`]).
fn prove_b_router<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    let cpu = wit.cpu.planes();
    let (c, map, planes) = (&k.cpu, &k.map, &*cpu);
    let b_claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Prover)?;
    let mr_in = take_from(pool, &router::ROUTED, &[tag::MBLOCK], Side::Prover)?;
    let mcov = take_mcov(pool, Side::Prover)?;
    let ptau = wit.m.pair.as_ref().map_or(&[][..], |p| p.tau);
    let tabs = router::RouterTables { tau: wit.m.tau, ptau, ls: [pub_.params.l, pub_.params.lp] };
    let (bc, mr) = router::router_with_dlb_prove(tr, c, &k.m, map, planes, tabs, pub_.params.n, (&DL_B, &b_claims), &mr_in, &mcov)?;
    push(pool, tag::DL_B, bc);
    push(pool, tag::DL_B, vec![mr.rest0]);
    push(pool, tag::DL_B, mr.pool);
    pool.set_trees_m(TreesMInput { addr: mr.addr, pair_addr: mr.pair_addr });
    Ok(())
}

/// Trees M on the M Router's weighted address claim, then the pair table's tree with design C: their committed claims
/// into `pool` under `tag::DL_B` (the Trees M lane's, or the main pool in the inline schedule).
pub fn prove_m_trees<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, input: &TreesMInput, pool: &mut Pool) -> Result<()> {
    push(pool, tag::DL_B, crate::subprotocols::tree::prove_weighted(tr, wit.m.mplanes, &pub_.circuits.mmap, &input.addr)?);
    if let (Some(pa), Some(pw)) = (&input.pair_addr, wit.m.pair.as_ref()) {
        let pmap = ColumnMap::new(&Circuit::pair_table());
        push(pool, tag::DL_B, crate::subprotocols::tree::prove_weighted(tr, pw.planes, &pmap, pa)?);
    }
    Ok(())
}

fn named_tree<T>(r: Result<T>, name: &'static str) -> Result<T> {
    r.map_err(|e| match e {
        Error::Reject("product tree layer") => Error::Reject(name),
        e => e,
    })
}

fn verify_b_router<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    let b_claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Verifier)?;
    let mr_in = take_from(pool, &router::ROUTED, &[tag::MBLOCK], Side::Verifier)?;
    let mcov = take_mcov(pool, Side::Verifier)?;
    let (n, ls) = (pub_.params.n, [pub_.params.l, pub_.params.lp]);
    let (bc, mr) = router::router_with_dlb_verify(tr, &k.cpu, &k.m, &k.map, (n, ls), (&DL_B, &b_claims), &mr_in, &mcov)?;
    push(pool, tag::DL_B, bc);
    push(pool, tag::DL_B, vec![mr.rest0]);
    push(pool, tag::DL_B, mr.pool);
    pool.set_trees_m(TreesMInput { addr: mr.addr, pair_addr: mr.pair_addr });
    Ok(())
}

/// The verifier's side of [`prove_m_trees`].
pub fn verify_m_trees<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, input: &TreesMInput, pool: &mut Pool) -> Result<()> {
    let mmap = &pub_.circuits.mmap;
    push(pool, tag::DL_B, named_tree(crate::subprotocols::tree::verify_weighted(tr, mmap, &input.addr), "Trees M: product tree layer")?);
    if let Some(pa) = &input.pair_addr {
        let pmap = ColumnMap::new(&Circuit::pair_table());
        push(pool, tag::DL_B, named_tree(crate::subprotocols::tree::verify_weighted(tr, &pmap, pa), "Trees M pair: product tree layer")?);
    }
    Ok(())
}
