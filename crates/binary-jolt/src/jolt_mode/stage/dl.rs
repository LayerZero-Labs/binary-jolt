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

#[cfg(test)]
mod tests {
    //! DL-A, DL-B (P = 0) and DL-C on honest kind-1 planes (`crate::spartan::kind1`), with claims of true values pushed
    //! in production order under their producers' tags; a forged value and a reordered list are rejected.
    use super::*;
    use crate::protocol::{mle, zero, Poly, TestRng, K};
    use crate::jolt_mode::circuit::ClaimManifest;
    use crate::jolt_mode::testkit::prove_verify;

    struct Fix {
        c: Circuit,
        map: ColumnMap,
        planes: Planes,
        n: usize,
        manifest: ClaimManifest,
    }

    fn fix(l: usize, w_pc: usize, n: usize) -> Fix {
        let c = Circuit::jolt(l, w_pc).expect("kind-1 circuit");
        let planes = crate::spartan::kind1::planes(&c, l, w_pc, n);
        Fix { map: ColumnMap::new(&c), planes, n, manifest: ClaimManifest::kind1(l, w_pc, false), c }
    }

    fn bit(f: &Fix, y: usize, u: usize) -> u64 {
        f.planes.word(y, u / 64) >> (u % 64) & 1
    }

    /// A claim on the virtual block of `seg` at (rho, r) with its true value.
    fn block_claim(f: &Fix, seg: Segment, rho: Vec<K>, r: &[K]) -> Claim {
        let b = f.c.blocks.iter().find(|b| crate::columns::virtual_segment(&b.name) == Some(seg)).expect("block");
        let t = 1usize << f.n;
        let mut tab = vec![zero(); b.size * t];
        for u in 0..t {
            for j in 0..b.columns.len() {
                tab[j + b.size * u] = K::from_raw(bit(f, b.base + j, u) as u128);
            }
        }
        assert_eq!(rho.len(), b.size.trailing_zeros() as usize);
        let mut point = rho;
        point.extend_from_slice(r);
        Claim { poly: Poly::Virtual(seg), value: mle(&tab, &point), point }
    }

    /// acc_ld or acc_st (memory_access times rom.ld / rom.store) at r, with its true value.
    fn acc_claim(f: &Fix, seg: Segment, r: &[K]) -> Claim {
        let rom = if seg == Segment::AccLd { "c0.rom.ld" } else { "c0.rom.store" };
        let (g, s) = (f.c.segments["c0.memory_access"][0], f.c.segments[rom][0]);
        let tab: Vec<K> = (0..1usize << f.n).map(|u| K::from_raw((bit(f, g, u) & bit(f, s, u)) as u128)).collect();
        Claim { poly: Poly::Virtual(seg), value: mle(&tab, r), point: r.to_vec() }
    }

    fn bits_point(i: usize, k: usize) -> Vec<K> {
        (0..k).map(|j| K::from_raw((i >> j & 1) as u128)).collect()
    }

    /// DL-A's input pool in production order: Spartan's Z_b on `and` and ramaddr, RAM Twist's acc_ld and acc_st,
    /// Trees A's L leaves; `edit` may change it.
    fn dl_a_pool(f: &Fix, l: usize, edit: impl Fn(&mut Vec<(&'static str, Claim)>)) -> Pool {
        let mut rng = TestRng(0xd1a);
        let lw_and = 6;
        let mut v: Vec<(&'static str, Claim)> = vec![
            ("spartan", block_claim(f, Segment::And, rng.ks(lw_and), &rng.ks(f.n))),
            ("spartan", block_claim(f, Segment::RamAddr, rng.ks(5), &rng.ks(f.n))),
        ];
        let (rt, rl) = (rng.ks(f.n), rng.ks(f.n));
        v.push(("ram", acc_claim(f, Segment::AccLd, &rt)));
        v.push(("ram", acc_claim(f, Segment::AccSt, &rt)));
        for i in 0..l {
            v.push(("trees_a", block_claim(f, Segment::RamAddr, bits_point(i, 5), &rl)));
        }
        edit(&mut v);
        let mut pool = Pool::default();
        for (by, c) in v {
            pool.push(by, Claims { claims: vec![c], ..Default::default() });
        }
        pool
    }

    fn run_a(f: &Fix, pool: Pool) -> (Result<()>, Result<()>) {
        let (mut pp, mut vp) = (pool.clone(), pool);
        let (p, v, _) = prove_verify(
            |tr| prove_a_on(tr, &f.c, &f.map, &f.manifest, &f.planes, &mut pp),
            |tr| verify_a_on(tr, &f.c, &f.map, &f.manifest, &mut vp),
        );
        (p, v)
    }

    #[test]
    fn dl_a_proves_ramaddr_acc_ld_acc_st_in_production_order() {
        for (l, w_pc) in [(17usize, 16usize), (24, 22), (32, 30)] {
            let f = fix(l, w_pc, 8);
            assert_eq!(f.manifest.list("dl_a").unwrap().len(), 1 + 2 + l);
            let (p, v) = run_a(&f, dl_a_pool(&f, l, |_| {}));
            p.expect("prover");
            v.expect("verifier");
            // A false acc_ld value is rejected by DL-A's final check.
            let (_, v) = run_a(&f, dl_a_pool(&f, l, |v| v[2].1.value += K::from_raw(1)));
            assert_eq!(v.err(), Some(Error::Reject("definition layer final check")), "L = {l}");
        }
    }

    #[test]
    fn dl_a_refuses_another_order() {
        let (l, w_pc) = (17, 16);
        let f = fix(l, w_pc, 8);
        // acc_ld and acc_st swapped (one producer, other segments); a leaf before the acc claims; a leaf dropped.
        type Edit = fn(&mut Vec<(&'static str, Claim)>);
        let edits: [(&str, Edit); 3] = [
            ("acc swapped", |v| v.swap(2, 3)),
            ("leaf first", |v| {
                let x = v.remove(4);
                v.insert(2, x);
            }),
            ("leaf dropped", |v| {
                v.pop();
            }),
        ];
        for (what, e) in edits {
            let (p, v) = run_a(&f, dl_a_pool(&f, l, e));
            assert_eq!(p.err(), Some(Error::Witness("kind 1: claims not in the manifest's production order")), "{what}");
            assert_eq!(v.err(), Some(Error::Reject("kind 1: claims not in the manifest's production order")), "{what}");
        }
    }

    #[test]
    fn dl_b_with_the_xr_term_and_dl_c() {
        let (l, w_pc) = (24, 22);
        let f = fix(l, w_pc, 8);
        // DL-B (P = 0): claims on xa and b from several producers (xa's select reads xr, J11.4).
        let r = TestRng(0xd1b).ks(f.n);
        let b_pool = |forge: bool| {
            let mut xa = block_claim(&f, Segment::Xa, TestRng(1).ks(6), &r);
            if forge {
                xa.value += K::from_raw(1);
            }
            let mut pool = Pool::default();
            pool.push("spartan", Claims { claims: vec![xa, block_claim(&f, Segment::B, TestRng(2).ks(6), &r)], ..Default::default() });
            pool.push("dl_a", Claims { claims: vec![block_claim(&f, Segment::Xa, bits_point(5, 6), &r)], ..Default::default() });
            pool
        };
        for forge in [false, true] {
            let (mut pp, mut vp) = (b_pool(forge), b_pool(forge));
            let (p, v, _) = prove_verify(|tr| prove_b_on(tr, &f.c, &f.map, &f.planes, &mut pp), |tr| verify_b_on(tr, &f.c, &f.map, &mut vp));
            p.expect("prover");
            assert_eq!(v.is_ok(), !forge, "DL-B forged = {forge}");
        }
        // DL-B's intake: a claim on xa from a stage that produces none (here the register Twist) is refused.
        let mut bad = b_pool(false);
        bad.push(crate::jolt_mode::types::tag::REGISTER, Claims { claims: vec![block_claim(&f, Segment::Xa, TestRng(5).ks(6), &r)], ..Default::default() });
        let mut vp = bad.clone();
        let (p, v, _) = prove_verify(|tr| prove_b_on(tr, &f.c, &f.map, &f.planes, &mut bad), |tr| verify_b_on(tr, &f.c, &f.map, &mut vp));
        assert_eq!(p.err(), Some(Error::Witness("kind 1: a claim from an unexpected producer or out of production order")));
        assert_eq!(v.err(), Some(Error::Reject("kind 1: a claim from an unexpected producer or out of production order")));
        // DL-B's intake order (fc-m1): honest claims from allowed producers, with a DL-A claim on xa before a Router's
        // (against production order), are refused.
        let mut swapped = b_pool(false);
        swapped.push("dl_a", Claims { claims: vec![block_claim(&f, Segment::Xa, bits_point(9, 6), &r)], ..Default::default() });
        swapped.push("routers", Claims { claims: vec![block_claim(&f, Segment::Xa, TestRng(6).ks(6), &r)], ..Default::default() });
        let mut vp = swapped.clone();
        let (p, v, _) = prove_verify(|tr| prove_b_on(tr, &f.c, &f.map, &f.planes, &mut swapped), |tr| verify_b_on(tr, &f.c, &f.map, &mut vp));
        assert_eq!(p.err(), Some(Error::Witness("kind 1: a claim from an unexpected producer or out of production order")));
        assert_eq!(v.err(), Some(Error::Reject("kind 1: a claim from an unexpected producer or out of production order")));
        // DL-C: Spartan's five Z_b claims (ascending base), then Trees B's 21 leaves (7-bit addresses, J8.4).
        let c_pool = |swap: bool| {
            let mut v: Vec<(&'static str, Claim)> = Vec::new();
            let r0 = TestRng(3).ks(f.n);
            for (seg, lw) in [(Segment::ModeGuard, 4), (Segment::Ra1, 3), (Segment::Ra2, 3), (Segment::Wa, 3), (Segment::StaticCause, 2)] {
                v.push(("spartan", block_claim(&f, seg, TestRng(4 + lw as u64).ks(lw), &r0)));
            }
            let rb = TestRng(9).ks(f.n);
            for seg in [Segment::Ra1, Segment::Ra2, Segment::Wa] {
                for i in 0..7 {
                    v.push(("trees_b", block_claim(&f, seg, bits_point(i, 3), &rb)));
                }
            }
            if swap {
                v.swap(1, 2);
            }
            let mut pool = Pool::default();
            for (by, c) in v {
                pool.push(by, Claims { claims: vec![c], ..Default::default() });
            }
            pool
        };
        assert_eq!(f.manifest.list("dl_c").unwrap().len(), 26);
        let (mut pp, mut vp) = (c_pool(false), c_pool(false));
        let (p, v, _) = prove_verify(|tr| prove_c_on(tr, &f.c, &f.map, &f.manifest, &f.planes, &mut pp), |tr| verify_c_on(tr, &f.c, &f.map, &f.manifest, &mut vp));
        p.expect("prover");
        v.expect("verifier");
        let (mut pp, mut vp) = (c_pool(true), c_pool(true));
        let (p, v, _) = prove_verify(|tr| prove_c_on(tr, &f.c, &f.map, &f.manifest, &f.planes, &mut pp), |tr| verify_c_on(tr, &f.c, &f.map, &f.manifest, &mut vp));
        assert!(p.is_err() && v.is_err(), "DL-C with ra1 and ra2 swapped");
    }

    /// A claim on the named block of (circuit, planes) at a random point, with its true value.
    fn named_claim(c: &Circuit, planes: &Planes, seg: Segment, name: &str, rng: &mut TestRng) -> Claim {
        let b = c.blocks.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("block {name}"));
        let lw = b.size.trailing_zeros() as usize;
        let rows = planes.words * 64;
        let mut tab = vec![zero(); b.size * rows];
        for j in 0..rows {
            for f in 0..b.size {
                tab[f + b.size * j] = K::from_raw(((planes.word(b.base + f, j / 64) >> (j % 64)) & 1) as u128);
            }
        }
        let point = rng.ks(lw + rows.trailing_zeros() as usize);
        Claim { poly: Poly::Virtual(seg), value: mle(&tab, &point), point }
    }

    /// I1 (fibonacci's verifier rejected at "Trees M: product tree layer"): DL-B with the M Router and Trees M on a
    /// real kind-1 run with M cycles (a random RV64IM program, J4x's generator), its M table from J4.0's
    /// `assemble::m_table`, through the stage functions, with a real Trees A output on b in DL-B's intake (a tree over
    /// b's low six bits, as the shift amount's). Independent oracle: each M row against the run at τ (x = rv2, y = rv1,
    /// w = wv, k = mop), and cc against the CPU carries read through the circuit's segments `c0.carry[1..64]` (not
    /// the blocks), which are M4's carries of y + 2^64 − 1. The run has an odd number of M cycles, so the padding rows
    /// (the last cycle's, repeated) are odd in number and the CPU's mcov is 1 at the last cycle too
    /// (`assemble::m_coverage`). Invalid witnesses: an M row with a wrong cc or y is rejected, and so is the CPU's mcov
    /// without the padding parity (`trace::mcov_bits`); Trees A's claims on b from a producer DL-B does not admit are
    /// refused.
    #[test]
    fn dl_b_with_the_m_router_on_a_kind1_run() {
        use crate::protocol::EqAddrClaim;
        use crate::jolt_mode::testkit::honest::gen::{config, program, providers, random_body};
        use crate::jolt_mode::types::tag;
        let provs = providers();
        let n = 11usize;
        // The first program (from a fixed seed) with an odd number of M cycles, at least 16.
        let (fx, cycles, m_count) = (0x11bu64..)
            .find_map(|seed| {
                let mut rng = TestRng(seed);
                let fx = crate::jolt_mode::testkit::honest::ProgramFx::new(program(&random_body(&mut rng, 400)), config(), crate::jolt_eei::machine::Device::default(), false, &provs);
                let mut host = crate::jolt_mode::advice_source::HonestHost::new(crate::jolt_mode::RAM_START, fx.image()[0].1.clone(), vec![]);
                let mut machine = crate::jolt_mode::exec::MachineJ::new(0, fx.table.w_pc(), fx.ram());
                let view = crate::jolt_mode::exec::DeviceView::default();
                let cycles = crate::jolt_mode::exec::run(&mut machine, &fx.table, &fx.regions, &mut host, view, 1 << n, |_, _, _| {}).expect("honest run").cycles;
                let m_count = cycles.iter().filter(|c| c.mop != 0).count();
                (m_count >= 16 && m_count % 2 == 1).then_some((fx, cycles, m_count))
            })
            .unwrap();
        let l = crate::mtable::L_MIN.max(m_count.next_power_of_two().trailing_zeros() as usize);
        let circuits = crate::jolt_mode::circuit::CircuitsJ::new(n, fx.l, fx.table.w_pc(), crate::rom::MOP_ALL).expect("kind-1 circuits");
        let mcov = crate::jolt_mode::assemble::m_coverage(&cycles, l).expect("coverage");
        let last = cycles.len() - 1;
        assert_eq!(mcov[last / 64] >> (last % 64) & 1, 1, "odd padding: mcov is 1 at the last cycle");
        let cpu = crate::jolt_mode::trace::planes(&circuits.cpu, &cycles, &fx.table, Some(&mcov));
        let table = crate::jolt_mode::assemble::m_table(&circuits, &cpu, &cycles, l).expect("M table");
        assert_eq!(table.mcov, mcov, "the CPU's coverage is the M table's");
        let mut parts = crate::jolt_mode::testkit::Parts::from_rv64imac(crate::testkit::fixture_m(11, 0x5eed));
        parts.circuits = circuits;
        (parts.params.n, parts.params.l, parts.params.lp) = (n, l, crate::mtable::NO_TABLE);
        parts.key.ops = crate::rom::MOP_ALL;
        *parts.cpu.planes_mut() = cpu;
        parts.pair = None;
        let with_table = |parts: &mut crate::jolt_mode::testkit::Parts, t: &crate::mtable::MTable| {
            parts.mplanes = t.planes(&parts.circuits.m);
            parts.tau = t.tau.clone();
        };
        with_table(&mut parts, &table);
        // DL-B's inputs (honest claims at random points), Trees A's output on b first proved or verified in the same
        // transcript; `trees_a_by` is the tag its claims are pushed under.
        let run = |parts: &crate::jolt_mode::testkit::Parts, trees_a_by: &'static str| -> (Result<()>, Result<()>) {
            let (pub_, wit) = (parts.public(), parts.witness());
            let (c, mc) = (&pub_.circuits.cpu, &pub_.circuits.m);
            let mut rng = TestRng(0x7e4);
            let xa = named_claim(c, &wit.cpu.planes(), Segment::Xa, "virtual.xa", &mut rng);
            let b = named_claim(c, &wit.cpu.planes(), Segment::B, "virtual.b", &mut rng);
            let mcov = named_claim(c, &wit.cpu.planes(), Segment::Mcov, "virtual.mcov", &mut rng);
            let names = [("m.x", Segment::MX), ("m.y", Segment::MY), ("m.w", Segment::MW), ("m.cc", Segment::MCc), ("m.k", Segment::MK)];
            let routed: Vec<Claim> = names.iter().map(|&(nm, s)| named_claim(mc, wit.m.mplanes, s, nm, &mut rng)).collect();
            let b_base = c.blocks.iter().find(|x| x.name == "virtual.b").expect("virtual.b").base;
            let bits: Vec<usize> = (b_base..b_base + 6).collect();
            let (rho, point) = (rng.ks(6), rng.ks(n));
            let addr = EqAddrClaim { value: crate::tree::ra_value(&wit.cpu.planes(), &bits, &rho, &point), bits, rho, point };
            let pool = || {
                let mut pool = Pool::default();
                pool.push(tag::SPARTAN, Claims { claims: vec![xa.clone(), b.clone(), mcov.clone()], ..Default::default() });
                pool.push(tag::MBLOCK, Claims { claims: routed.clone(), ..Default::default() });
                pool
            };
            let (mut pp, mut vp) = (pool(), pool());
            let (p, v, _) = prove_verify(
                |tr| {
                    let out = crate::tree::prove(tr, &wit.cpu.planes(), &pub_.circuits.map, std::slice::from_ref(&addr))?;
                    assert!(!out.is_empty() && out.iter().all(|c| c.poly == Poly::Virtual(Segment::B)), "Trees A's output is on b");
                    pp.push(trees_a_by, Claims { claims: out, ..Default::default() });
                    prove_b(tr, &pub_, &wit, &mut pp)
                },
                |tr| {
                    let out = crate::tree::verify(tr, &pub_.circuits.map, std::slice::from_ref(&addr))?;
                    vp.push(trees_a_by, Claims { claims: out, ..Default::default() });
                    verify_b(tr, &pub_, &mut vp)
                },
            );
            (p, v)
        };
        let (p, v) = run(&parts, tag::TREES_A);
        assert!(p.is_ok() && v.is_ok(), "DL-B with the M Router and Trees M on a kind-1 run: prover {p:?}, verifier {v:?}");
        // The oracle, independent of the blocks' column lists.
        {
            let cpu = parts.cpu.planes();
            let seg = |name: String| parts.circuits.cpu.segments[&name][0];
            let carries = |t: usize| (1..=64).fold(0u64, |a, i| a | ((cpu.word(seg(format!("c0.carry[{i}]")), t / 64) >> (t % 64)) & 1) << (i - 1));
            for (j, r) in table.rows.iter().enumerate().take(m_count) {
                let t = table.tau[j] as usize;
                let c = &cycles[t];
                assert_eq!((r.x, r.y, r.w, r.k as u64), (c.rv2, c.rv1, c.wv, c.mop as u64), "M row {j} (cycle {t}) against the run");
                assert_eq!(r.cc, carries(t), "M row {j}: cc against the CPU carries (cycle {t})");
                assert_eq!(carries(t), crate::mtable::carries(c.rv1, u64::MAX, false), "cycle {t}: the CPU carries are M4's of y + 2^64 - 1");
            }
        }
        // Invalid witnesses: a wrong M row (its cc, then its y) is rejected; Trees A's claims under the register tag
        // are refused at DL-B's intake.
        for (what, f) in [("cc", (|r: &mut crate::mtable::MRow| r.cc ^= 1 << 7) as fn(&mut crate::mtable::MRow)), ("y", |r| r.y ^= 1)] {
            let mut bad = crate::mtable::MTable { l: table.l, tau: table.tau.clone(), rows: table.rows.clone(), mcov: table.mcov.clone() };
            f(&mut bad.rows[m_count / 2]);
            with_table(&mut parts, &bad);
            let (_, v) = run(&parts, tag::TREES_A);
            assert!(v.is_err(), "a wrong M row ({what}) is accepted");
            eprintln!("wrong M row ({what}): {:?}", v.err());
        }
        with_table(&mut parts, &table);
        // The CPU's mcov without the padding parity (1 on the M cycles only): rejected.
        let honest_cpu = std::mem::replace(parts.cpu.planes_mut(), crate::jolt_mode::trace::planes(&parts.circuits.cpu, &cycles, &fx.table, Some(&crate::jolt_mode::trace::mcov_bits(&cycles))));
        let (_, v) = run(&parts, tag::TREES_A);
        assert!(v.is_err(), "the CPU's mcov without the padding parity is accepted");
        eprintln!("mcov without the padding parity: {:?}", v.err());
        *parts.cpu.planes_mut() = honest_cpu;
        let (p, v) = run(&parts, tag::REGISTER);
        assert_eq!((p.err(), v.err()), (Some(Error::Witness("kind 1: a claim from an unexpected producer or out of production order")), Some(Error::Reject("kind 1: a claim from an unexpected producer or out of production order"))));
    }

    /// DL-B takes Trees A's output on b: a real tree (`tree::prove` / `tree::verify`) over b's low six bits (the shift
    /// amount's columns) at an honest address claim, pushed under `trees_a` after Spartan's claims on xa and b, proves
    /// and verifies on the kind-1 circuit; the same claims under a stage DL-B does not admit (the register Twist) are
    /// refused on both sides.
    #[test]
    fn dl_b_takes_trees_a_output_on_b() {
        use crate::protocol::EqAddrClaim;
        use crate::jolt_mode::types::tag;
        let f = fix(17, 16, 8);
        let r = TestRng(0xd1c).ks(f.n);
        let b_base = f.c.blocks.iter().find(|x| x.name == "virtual.b").expect("virtual.b").base;
        let bits: Vec<usize> = (b_base..b_base + 6).collect();
        let (rho, point) = (TestRng(0x7a).ks(6), TestRng(0x7b).ks(f.n));
        let addr = EqAddrClaim { value: crate::tree::ra_value(&f.planes, &bits, &rho, &point), bits, rho, point };
        let pool = || {
            let mut pool = Pool::default();
            let (xa, b) = (block_claim(&f, Segment::Xa, TestRng(1).ks(6), &r), block_claim(&f, Segment::B, TestRng(2).ks(6), &r));
            pool.push(tag::SPARTAN, Claims { claims: vec![xa, b], ..Default::default() });
            pool
        };
        let producer = "kind 1: a claim from an unexpected producer or out of production order";
        for (by, ok) in [(tag::TREES_A, true), (tag::REGISTER, false)] {
            let (mut pp, mut vp) = (pool(), pool());
            let (p, v, _) = prove_verify(
                |tr| {
                    let out = crate::tree::prove(tr, &f.planes, &f.map, std::slice::from_ref(&addr))?;
                    assert!(!out.is_empty() && out.iter().all(|c| c.poly == Poly::Virtual(Segment::B)), "Trees A's output is on b");
                    pp.push(by, Claims { claims: out, ..Default::default() });
                    prove_b_on(tr, &f.c, &f.map, &f.planes, &mut pp)
                },
                |tr| {
                    let out = crate::tree::verify(tr, &f.map, std::slice::from_ref(&addr))?;
                    vp.push(by, Claims { claims: out, ..Default::default() });
                    verify_b_on(tr, &f.c, &f.map, &mut vp)
                },
            );
            if ok {
                assert!(p.is_ok() && v.is_ok(), "Trees A's output on b: prover {p:?}, verifier {v:?}");
            } else {
                assert_eq!((p.err(), v.err()), (Some(Error::Witness(producer)), Some(Error::Reject(producer))), "under {by}");
            }
        }
    }

    /// DL-B with P != 0 through the stage functions on `testkit::Parts` (the RV64IMAC protocol's honest M fixture: its CPU circuit and
    /// planes, M table and tau): the M Router's t phase inside DL-B, then Trees M, all under the `dl_b` tag. The input
    /// pool holds Spartan's xa, b and mcov claims and the M block's routed claims, as the earlier stages leave them; a
    /// false routed claim is rejected. (The kind-1 parts of DL-B, xa's `xr` term, are tested on the kind-1 circuit
    /// above; a kind-1 CPU witness with an M table comes with J4x at I1.)
    #[test]
    fn dl_b_with_the_m_router_through_the_stage() {
        let parts = crate::jolt_mode::testkit::Parts::from_rv64imac(crate::testkit::fixture_m(11, 0x5eed));
        let (pub_, wit) = (parts.public(), parts.witness());
        assert_ne!(pub_.params.l, crate::mtable::NO_TABLE, "the fixture has an M table");
        let (c, mc) = (&pub_.circuits.cpu, &pub_.circuits.m);
        use crate::jolt_mode::types::tag;
        // forge: a routed claim's value off by one; routed_by: the M Router's inputs' producer; mcov_by: one mcov claim
        // per entry, from that producer.
        let pool_for = |forge: bool, routed_by: &'static str, mcov_by: &[&'static str]| {
            let mut rng = TestRng(0x7e3);
            let xa = named_claim(c, &wit.cpu.planes(), Segment::Xa, "virtual.xa", &mut rng);
            let b = named_claim(c, &wit.cpu.planes(), Segment::B, "virtual.b", &mut rng);
            let mcov = named_claim(c, &wit.cpu.planes(), Segment::Mcov, "virtual.mcov", &mut rng);
            let names = [("m.x", Segment::MX), ("m.y", Segment::MY), ("m.w", Segment::MW), ("m.cc", Segment::MCc), ("m.k", Segment::MK)];
            let mut routed: Vec<Claim> = names.iter().map(|&(nm, s)| named_claim(mc, wit.m.mplanes, s, nm, &mut rng)).collect();
            if forge {
                routed[2].value += K::from_raw(1);
            }
            let mut pool = Pool::default();
            pool.push(tag::SPARTAN, Claims { claims: vec![xa, b], ..Default::default() });
            for &by in mcov_by {
                pool.push(by, Claims { claims: vec![mcov.clone()], ..Default::default() });
            }
            pool.push(routed_by, Claims { claims: routed, ..Default::default() });
            pool
        };
        for forge in [false, true] {
            let (mut pp, mut vp) = (pool_for(forge, tag::MBLOCK, &[tag::SPARTAN]), pool_for(forge, tag::MBLOCK, &[tag::SPARTAN]));
            let (p, v, _) = prove_verify(|tr| prove_b(tr, &pub_, &wit, &mut pp), |tr| verify_b(tr, &pub_, &mut vp));
            p.expect("prover");
            assert_eq!(v.is_ok(), !forge, "DL-B with the M Router, forged routed claim = {forge}");
            if !forge {
                // Every claim left is DL-B's (the Router's and Trees M's included), on Mosaic's or a later stage's
                // polynomials; none of the taken inputs is left.
                assert!(pp.committed().iter().all(|(t, _)| *t == STAGE_B));
                assert!(pp.take(&[Segment::Xa, Segment::B, Segment::Mcov]).is_empty());
                assert!(pp.take(&crate::mstages::ROUTED).is_empty());
            }
        }
        // G5 lane M1: the joint stage (DL-B with the M Router in lockstep) proves the same bytes with its batch stored
        // after 2 or 3 bound challenges (`dl::batch_depth`), and they verify.
        let narg_at = |depth: Option<usize>| {
            crate::dl::DEPTH_OVERRIDE.with(|c| c.set(depth));
            let (mut pp, mut vp) = (pool_for(false, tag::MBLOCK, &[tag::SPARTAN]), pool_for(false, tag::MBLOCK, &[tag::SPARTAN]));
            let (p, v, narg) = prove_verify(|tr| prove_b(tr, &pub_, &wit, &mut pp), |tr| verify_b(tr, &pub_, &mut vp));
            crate::dl::DEPTH_OVERRIDE.with(|c| c.set(None));
            assert!(p.is_ok() && v.is_ok(), "joint DL-B at depth {depth:?}: prover {p:?}, verifier {v:?}");
            narg
        };
        let base = narg_at(None);
        for depth in [2, 3] {
            assert!(narg_at(Some(depth)) == base, "joint DL-B at depth {depth}: the proof bytes moved");
        }
        // The intake checks (fc-m1), each on otherwise honest claims and refused on both sides: the M Router's inputs
        // from a stage other than the M block (here the Routers), mcov from a stage other than Spartan (here the M
        // block), and mcov twice.
        let producer = "kind 1: a claim from an unexpected producer or out of production order";
        let count = "kind 1: mcov claims of another count";
        for (routed_by, mcov_by, msg) in [
            (tag::ROUTERS, &[tag::SPARTAN][..], producer),
            (tag::MBLOCK, &[tag::MBLOCK][..], producer),
            (tag::MBLOCK, &[tag::SPARTAN, tag::SPARTAN][..], count),
        ] {
            let (mut pp, mut vp) = (pool_for(false, routed_by, mcov_by), pool_for(false, routed_by, mcov_by));
            let (p, v, _) = prove_verify(|tr| prove_b(tr, &pub_, &wit, &mut pp), |tr| verify_b(tr, &pub_, &mut vp));
            assert_eq!((p.err(), v.err()), (Some(Error::Witness(msg)), Some(Error::Reject(msg))), "routed by {routed_by}, mcov by {mcov_by:?}");
        }
    }
}
