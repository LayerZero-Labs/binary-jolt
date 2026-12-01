//! The kind-1 definition layers (dl.rs on the kind-1 circuit and map): DL-A (the bitwise layer on `and`,
//! then the broadcast layer on ramaddr, acc_ld, acc_st: 1 + L + 2 claims in production order), DL-B (xa with the `xr`
//! term, b; with P != 0 the M Router's t phase and Trees M, as the RV64IMAC protocol's R3), DL-C (7-bit ra1, ra2, wa, mode_guard,
//! static_cause: 26 claims).
//!
//! The layers are the RV64IMAC protocol's (`crate::dl`) on the kind-1 circuit: xa's select with the `xr` term (J11.4) is a broadcast
//! form `dl::layer` reads from the circuit, and the 7-bit addresses and the 15-column mode_guard are its blocks. The
//! one kind-1 addition is DL-A's acc_ld and acc_st (J6.3), virtual-defined columns that are no z blocks
//! (`dl::acc_blocks`). Each layer takes its claims from the pool in production order and, for DL-A and DL-C, checks
//! their producers against the kind-1 claim manifest (J13.3, J4.4: normative), so a list in another order is refused
//! before the transcript moves.

use crate::circuit::Circuit;
use crate::columns::ColumnMap;
use crate::protocol::{Claim, Error, Result, Segment};
use crate::jolt_mode::circuit::ClaimManifest;
use crate::jolt_mode::types::{Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, Side, VerifierJ};
use crate::witness::Planes;

/// The pool tags of the three layers (J4 plan §2.15 item 16; the claim manifest's producers). With P != 0 the M
/// Router and Trees M run inside DL-B and push under `dl_b`.
pub const STAGE_A: &str = crate::jolt_mode::types::tag::DL_A;
pub const STAGE_B: &str = crate::jolt_mode::types::tag::DL_B;
pub const STAGE_C: &str = crate::jolt_mode::types::tag::DL_C;

/// DL-A's broadcast segments in kind 1: ramaddr's block, then the two access kinds of J6.3.
pub const DL_A: [Segment; 3] = [Segment::RamAddr, Segment::AccLd, Segment::AccSt];
pub const DL_B: [Segment; 2] = [Segment::Xa, Segment::B];
pub const DL_C: [Segment; 5] = [Segment::Ra1, Segment::Ra2, Segment::Wa, Segment::ModeGuard, Segment::StaticCause];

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
        "acc_ld(r_t)" => Some(Segment::AccLd),
        "acc_st(r_t)" => Some(Segment::AccSt),
        "mode_guard" => Some(Segment::ModeGuard),
        "static_cause" => Some(Segment::StaticCause),
        "ra1" => Some(Segment::Ra1),
        "ra2" => Some(Segment::Ra2),
        "wa" => Some(Segment::Wa),
        _ => None,
    })
}

/// The claims of `consumer` taken from the pool, in production order, checked claim by claim against the manifest:
/// the producing stage and the segment (J13.3: the order is normative, round 3 #3).
fn take_checked(pool: &mut Pool, segs: &[Segment], manifest: &ClaimManifest, consumer: &str, side: Side) -> Result<Vec<Claim>> {
    let taken = pool.take(segs);
    let want = manifest.list(consumer).ok_or_else(|| fail(side, "kind 1: no claim list for this layer"))?;
    let same = |(by, c): &(&'static str, Claim), id: &crate::jolt_mode::circuit::ClaimId| {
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
    crate::jolt_mode::types::tag::SPARTAN,
    crate::jolt_mode::types::tag::ROUTERS,
    crate::jolt_mode::types::tag::TREES_A,
    crate::jolt_mode::types::tag::DL_A,
];

/// The claims on `segs` taken from the pool, each produced by one of `allowed`, in production order (monotone along
/// `tag::ORDER`): the intake check of a layer whose list the manifest does not enumerate (DL-B, the Router's inputs).
fn take_from(pool: &mut Pool, segs: &[Segment], allowed: &[&str], side: Side) -> Result<Vec<Claim>> {
    let taken = pool.take(segs);
    let rank = |t: &str| crate::jolt_mode::types::tag::ORDER.iter().position(|x| *x == t);
    let ok = taken.iter().all(|(by, _)| allowed.contains(by)) && taken.windows(2).all(|w| rank(w[0].0) <= rank(w[1].0));
    if !ok {
        return Err(fail(side, "kind 1: a claim from an unexpected producer or out of production order"));
    }
    Ok(taken.into_iter().map(|(_, c)| c).collect())
}

/// mcov, the M Router's coverage input inside DL-B: exactly one claim, from Spartan.
fn take_mcov(pool: &mut Pool, side: Side) -> Result<Claim> {
    let mut v = take_from(pool, &[Segment::Mcov], &[crate::jolt_mode::types::tag::SPARTAN], side)?;
    match (v.pop(), v.is_empty()) {
        (Some(c), true) => Ok(c),
        _ => Err(fail(side, "kind 1: mcov claims of another count")),
    }
}

fn push(pool: &mut Pool, stage: &'static str, claims: Vec<Claim>) {
    pool.push(stage, Claims { claims, ..Default::default() });
}

/// DL-A's blocks in kind 1: ramaddr's (from the circuit), then acc_ld and acc_st.
pub fn dl_a_blocks(c: &Circuit) -> Vec<crate::dl::Block> {
    let mut blocks = crate::dl::broadcast_blocks(c, &[Segment::RamAddr]);
    blocks.extend(crate::dl::acc_blocks(c));
    blocks
}

/// DL-A on (circuit, map, planes): the bitwise layer on `and`, then the broadcast layer on DL-A's blocks.
pub fn prove_a_on<P: ProverJ>(tr: &mut P, c: &Circuit, map: &ColumnMap, manifest: &ClaimManifest, planes: &Planes, pool: &mut Pool) -> Result<()> {
    let and_claim = pool.take_one(Segment::And)?;
    let out = crate::dl::prove_bitwise(tr, c, planes, Segment::And, &and_claim)?;
    push(pool, STAGE_A, out.claims);
    let claims = take_checked(pool, &DL_A, manifest, "dl_a", Side::Prover)?;
    let out = crate::dl::prove_broadcast_on(tr, c, map, planes, &dl_a_blocks(c), &claims, false)?;
    push(pool, STAGE_A, out.claims);
    Ok(())
}

pub fn verify_a_on<V: VerifierJ>(tr: &mut V, c: &Circuit, map: &ColumnMap, manifest: &ClaimManifest, pool: &mut Pool) -> Result<()> {
    let and_claim = pool.take_one(Segment::And)?;
    let out = crate::dl::verify_bitwise(tr, c, Segment::And, &and_claim)?;
    push(pool, STAGE_A, out.claims);
    let claims = take_checked(pool, &DL_A, manifest, "dl_a", Side::Verifier)?;
    let out = crate::dl::verify_broadcast_on(tr, c, map, &dl_a_blocks(c), &claims, false)?;
    push(pool, STAGE_A, out.claims);
    Ok(())
}

/// DL-C on (circuit, map, planes).
pub fn prove_c_on<P: ProverJ>(tr: &mut P, c: &Circuit, map: &ColumnMap, manifest: &ClaimManifest, planes: &Planes, pool: &mut Pool) -> Result<()> {
    let claims = take_checked(pool, &DL_C, manifest, "dl_c", Side::Prover)?;
    let out = crate::dl::prove_broadcast(tr, c, map, planes, &DL_C, &claims)?;
    push(pool, STAGE_C, out.claims);
    Ok(())
}

pub fn verify_c_on<V: VerifierJ>(tr: &mut V, c: &Circuit, map: &ColumnMap, manifest: &ClaimManifest, pool: &mut Pool) -> Result<()> {
    let claims = take_checked(pool, &DL_C, manifest, "dl_c", Side::Verifier)?;
    let out = crate::dl::verify_broadcast(tr, c, map, &DL_C, &claims)?;
    push(pool, STAGE_C, out.claims);
    Ok(())
}

/// DL-B without M operations (P = 0): the RV64IMAC protocol's broadcast layer on xa and b of the kind-1 circuit.
pub fn prove_b_on<P: ProverJ>(tr: &mut P, c: &Circuit, map: &ColumnMap, planes: &Planes, pool: &mut Pool) -> Result<()> {
    let claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Prover)?;
    let out = crate::dl::prove_broadcast(tr, c, map, planes, &DL_B, &claims)?;
    push(pool, STAGE_B, out.claims);
    Ok(())
}

pub fn verify_b_on<V: VerifierJ>(tr: &mut V, c: &Circuit, map: &ColumnMap, pool: &mut Pool) -> Result<()> {
    let claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Verifier)?;
    let out = crate::dl::verify_broadcast(tr, c, map, &DL_B, &claims)?;
    push(pool, STAGE_B, out.claims);
    Ok(())
}

/// The M block runs (P != 0) iff the parameter set has an M table (the RV64IMAC protocol's `m_block_skipped`, kind 1 alike).
fn m_block(pub_: &PublicJ) -> bool {
    pub_.params.l != crate::mtable::NO_TABLE
}

/// DL-B with P != 0 (rv64m.md M11's R3, bitz.md M16): the M Router's t phase inside DL-B's sumcheck, which also takes
/// Spartan's mcov claim, then Trees M on its weighted address claim (and the pair table's tree with design C).
fn prove_b_router<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    let cpu = wit.cpu.planes();
    let (c, map, planes) = (&k.cpu, &k.map, &*cpu);
    let b_claims = take_from(pool, &DL_B, &DL_B_PRODUCERS, Side::Prover)?;
    let mr_in = take_from(pool, &crate::mstages::ROUTED, &[crate::jolt_mode::types::tag::MBLOCK], Side::Prover)?;
    let mcov = take_mcov(pool, Side::Prover)?;
    let ptau = wit.m.pair.as_ref().map_or(&[][..], |p| p.tau);
    let tabs = crate::mstages::MTabs { tau: wit.m.tau, ptau, ls: [pub_.params.l, pub_.params.lp] };
    let (bc, mr) = crate::mstages::router_with_dlb_prove(tr, c, &k.m, map, planes, tabs, pub_.params.n, (&DL_B, &b_claims), &mr_in, &mcov)?;
    push(pool, STAGE_B, bc);
    push(pool, STAGE_B, vec![mr.rest0.clone()]);
    push(pool, STAGE_B, mr.pool.clone());
    push(pool, STAGE_B, crate::tree::prove_weighted(tr, wit.m.mplanes, &k.mmap, &mr.addr)?);
    if let (Some(pa), Some(pw)) = (&mr.pair_addr, wit.m.pair.as_ref()) {
        let pmap = ColumnMap::new(&Circuit::pair_table());
        push(pool, STAGE_B, crate::tree::prove_weighted(tr, pw.planes, &pmap, pa)?);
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
    let mr_in = take_from(pool, &crate::mstages::ROUTED, &[crate::jolt_mode::types::tag::MBLOCK], Side::Verifier)?;
    let mcov = take_mcov(pool, Side::Verifier)?;
    let (n, ls) = (pub_.params.n, [pub_.params.l, pub_.params.lp]);
    let (bc, mr) = crate::mstages::router_with_dlb_verify(tr, &k.cpu, &k.m, &k.map, (n, ls), (&DL_B, &b_claims), &mr_in, &mcov)?;
    push(pool, STAGE_B, bc);
    push(pool, STAGE_B, vec![mr.rest0.clone()]);
    push(pool, STAGE_B, mr.pool.clone());
    push(pool, STAGE_B, named_tree(crate::tree::verify_weighted(tr, &k.mmap, &mr.addr), "Trees M: product tree layer")?);
    if let Some(pa) = &mr.pair_addr {
        let pmap = ColumnMap::new(&Circuit::pair_table());
        push(pool, STAGE_B, named_tree(crate::tree::verify_weighted(tr, &pmap, pa), "Trees M pair: product tree layer")?);
    }
    Ok(())
}

pub fn prove_a<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    prove_a_on(tr, &k.cpu, &k.map, &k.claims, &wit.cpu.planes(), pool)
}

pub fn verify_a<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    verify_a_on(tr, &k.cpu, &k.map, &k.claims, pool)
}

pub fn prove_b<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    if m_block(pub_) {
        prove_b_router(tr, pub_, wit, pool)
    } else {
        prove_b_on(tr, &pub_.circuits.cpu, &pub_.circuits.map, &wit.cpu.planes(), pool)
    }
}

pub fn verify_b<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    if m_block(pub_) {
        verify_b_router(tr, pub_, pool)
    } else {
        verify_b_on(tr, &pub_.circuits.cpu, &pub_.circuits.map, pool)
    }
}

pub fn prove_c<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    prove_c_on(tr, &k.cpu, &k.map, &k.claims, &wit.cpu.planes(), pool)
}

pub fn verify_c<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let k = pub_.circuits;
    verify_c_on(tr, &k.cpu, &k.map, &k.claims, pool)
}
