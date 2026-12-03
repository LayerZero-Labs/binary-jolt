//! J4d: the Jolt Router stage (`prover::stage::routers`, J13.2 stages 5 and 9) on real Jolt witnesses: an honest
//! run of the J4x executor (inline sequences in the pool included), its planes under J4k's Jolt circuit
//! (`Circuit::jolt`), its `TraceJ`, and the J4x test kit's code table. Spartan's Rx and Ly claims are made here at
//! random points. The stage proves and verifies, both sides' pools agree, RAM Twist's two ramrv inputs come out in
//! interface 18's order (`take_exact`), and every forged input is rejected (each test also runs the honest case, so
//! the rejection is the forgery's, not the setup's).

use magnetar::zkvm::circuit::Circuit;
use magnetar::zkvm::jolt_eei::Device;
use magnetar::protocol::{jt, mle, one, zero, Claim, Poly, Segment, TestRng, K};
use magnetar::subprotocols::router::Columns;
use magnetar::zkvm::prover::advice_source::HonestHost;
use magnetar::zkvm::prover::exec::{run, CycleJ, MachineJ};
use magnetar::zkvm::prover::stage::routers::{prove_shift_load_with, prove_store_with, verify_shift_load_with, verify_store_with};
use magnetar::zkvm::prover::testkit::honest::gen::*;
use magnetar::zkvm::prover::testkit::honest::ProgramFx;
use magnetar::zkvm::prover::trace::{mcov_bits, planes, TraceJ};
use magnetar::zkvm::prover::types::{tag, Claims, Pool};
use magnetar::zkvm::prover::RAM_START;
use magnetar::zkvm::witness::Planes;

const STMT: &[u8] = b"magnetar jolt Router stage test";

fn kbit(b: bool) -> K {
    K::from_raw(b as u128)
}

/// MLE of per-cycle 64-bit words at `point` (bit variables first).
fn word_mle(words: &[u64], point: &[K]) -> K {
    let mut tab = vec![zero(); words.len() << 6];
    for (t, &w) in words.iter().enumerate() {
        for o in 0..64 {
            tab[o + (t << 6)] = kbit((w >> o) & 1 == 1);
        }
    }
    mle(&tab, point)
}

struct Witness {
    fx: ProgramFx,
    cycles: Vec<CycleJ>,
    planes: Planes,
    trace: TraceJ,
    cols: Columns,
    n: usize,
}

/// An honest Jolt witness of a mixed program with an inline call (SHA-256: xr and ROTR rows in the pool).
fn witness(seed: u64) -> Witness {
    let mut rng = TestRng(seed);
    let mut body = random_body_mixed(&mut rng, 160);
    for (k, rd) in [(0, 10), (1, 11), (2, 12)] {
        body.push(Ins::W(i(0x13, 0, rd, 6, 512 * k)));
    }
    body.push(Ins::W(0x0b | 12 << 7 | 10 << 15 | 11 << 20)); // SHA256_INLINE
    let provs = providers();
    let fx = ProgramFx::from_parcels(program_mixed(&body, false), config(), Device::default(), false, &provs);
    let t = 1 << 12;
    let mut host = HonestHost::new(RAM_START, fx.bytes(), vec![]);
    let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
    let out = run(&mut m, &fx.table, &fx.regions, &mut host, t, |_, _| {}).expect("honest run");
    let circuit = Circuit::jolt(fx.l as usize, fx.table.w_pc() as usize).expect("kind-1 circuit");
    let planes = planes(&circuit, &out.cycles, &fx.table, Some(&mcov_bits(&out.cycles)));
    let trace = TraceJ::new(&out.cycles);
    let cols = Columns::new(&circuit);
    Witness { fx, cycles: out.cycles, planes, trace, cols, n: 12 }
}

/// Spartan's Rx and Ly claims at random points (the true values of the run, or with `delta` added).
fn inputs(w: &Witness, rng: &mut TestRng, delta: [K; 2]) -> Claims {
    let rx: Vec<u64> = w.cycles.iter().map(|c| c.rx).collect();
    let ly: Vec<u64> = w.cycles.iter().map(|c| c.ly).collect();
    let p1 = rng.ks(6 + w.n);
    let p2 = [rng.ks(6), p1[6..].to_vec()].concat();
    Claims {
        claims: vec![
            Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&rx, &p1) + delta[0], point: p1 },
            Claim { poly: Poly::Virtual(Segment::Ly), value: word_mle(&ly, &p2) + delta[1], point: p2 },
        ],
        ..Claims::default()
    }
}

/// Proves stages 5 and 9 on `trace`, then verifies; returns both pools or the verifier's rejection.
fn prove_verify(w: &Witness, trace: &TraceJ, spartan: &Claims, verifier_spartan: &Claims) -> Result<(Pool, Pool), magnetar::protocol::Error> {
    let mut pp = Pool::default();
    pp.push(tag::SPARTAN, spartan.clone());
    let mut p = jt::prover(STMT);
    prove_shift_load_with(&mut p, &w.cols, &w.fx.table, trace, &w.planes, &mut pp).expect("prover");
    prove_store_with(&mut p, &w.cols, &w.fx.table, trace, &w.planes, &mut pp).expect("prover");
    let narg = p.narg().to_vec();
    let mut pv = Pool::default();
    pv.push(tag::SPARTAN, verifier_spartan.clone());
    let mut v = jt::verifier(STMT, &narg);
    verify_shift_load_with(&mut v, &w.cols, w.n, &mut pv)?;
    verify_store_with(&mut v, &w.cols, w.n, &mut pv)?;
    v.finish()?;
    Ok((pp, pv))
}

#[test]
fn honest_witnesses_prove_and_verify() {
    for seed in [1u64, 2] {
        let w = witness(0x4ab0 + seed);
        assert!(w.cycles.iter().any(|c| c.pc_f & 1 == 1), "pool rows");
        let mut rng = TestRng(seed);
        let spartan = inputs(&w, &mut rng, [zero(), zero()]);
        let (mut pp, mut pv) = prove_verify(&w, &w.trace, &spartan, &spartan).expect("honest stages 5 and 9");
        // RAM Twist's inputs 0 and 1: the load Router's ramrv, then the store Router's (interface 18).
        let rp = pp.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).unwrap();
        let rv = pv.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).unwrap();
        assert_eq!(rp, rv);
        let ramrv: Vec<u64> = w.cycles.iter().map(|c| c.ramrv).collect();
        for c in &rp {
            assert_eq!(c.value, word_mle(&ramrv, &c.point), "a true ramrv claim");
        }
        // The rest agrees on both sides, in production order: q_kind, xa, q_ld, q_st, rv2; Inc_ram, memory_access;
        // the address claims amount, load offset, store offset.
        let segs = [Segment::QKind, Segment::Xa, Segment::QLd, Segment::QSt, Segment::Rv2];
        let (a, b) = (pp.take(&segs), pv.take(&segs));
        assert_eq!(a, b);
        assert_eq!(a.iter().map(|(t, _)| *t).collect::<Vec<_>>(), vec![tag::ROUTERS, tag::ROUTERS, tag::ROUTERS, tag::STORE, tag::STORE]);
        assert_eq!(pp.committed(), pv.committed());
        let inc: Vec<u64> = w.cycles.iter().map(|c| c.inc_ram).collect();
        let (_, inc_claim) = &pp.committed()[0];
        let r = &inc_claim.point;
        assert_eq!(inc_claim.value, word_mle(&inc, r), "Inc_ram at the fresh point");
        let (aa, ab) = (pp.take_addr(), pv.take_addr());
        assert_eq!(aa, ab);
        assert_eq!(aa[0].1.point, aa[1].1.point, "shift and load end at the same cycle point");
        assert_eq!(aa.iter().map(|(t, _)| *t).collect::<Vec<_>>(), vec![tag::ROUTERS, tag::ROUTERS, tag::STORE]);
    }
}

#[test]
fn forged_inputs_are_rejected() {
    let w = witness(0x4ab7);
    let mut rng = TestRng(7);
    let honest = inputs(&w, &mut rng, [zero(), zero()]);
    assert!(prove_verify(&w, &w.trace, &honest, &honest).is_ok());
    // A forged Rx or Ly value (a wrong rotate or load result at Spartan's point): the prover's proof of the forged
    // value, and the honest proof checked against it, are both rejected.
    for delta in [[one(), zero()], [zero(), one()], [one(), one()]] {
        let mut forged = honest.clone();
        for (c, d) in forged.claims.iter_mut().zip(delta) {
            c.value += d;
        }
        assert!(prove_verify(&w, &w.trace, &forged, &forged).is_err(), "a proof of the forged value");
        assert!(prove_verify(&w, &w.trace, &honest, &forged).is_err(), "the honest proof against the forged value");
    }
    let mut different_cycle = honest.clone();
    different_cycle.claims[1].point[6] += one();
    assert!(prove_verify(&w, &w.trace, &honest, &different_cycle).is_err());
    // Inc_ram inconsistent with the store route at one storing cycle: the store Router rejects.
    let t = w.cycles.iter().position(|c| c.inc_ram != 0).expect("a storing cycle");
    let mut trace = w.trace.clone();
    trace.inc_ram.get_mut()[t] ^= 1 << 5;
    assert!(prove_verify(&w, &trace, &honest, &honest).is_err(), "forged Inc_ram");
    // ramrv changed at a loading cycle (the load Router's view of memory): rejected against the honest Ly.
    let t = w.cycles.iter().position(|c| c.memory_access && !c.store && c.wa != 0).expect("a load");
    let mut trace = w.trace.clone();
    let mut col = trace.ramrv.read().clone();
    col[t] ^= 1 << 9;
    trace.ramrv = magnetar::zkvm::prover::trace::Col::new(col);
    assert!(prove_verify(&w, &trace, &honest, &honest).is_err(), "forged ramrv");
}

/// Review R2: the store Router's inputs at a storing cycle. ramrv (the old doubleword, inside the stored bytes) changed
/// in the trace, or rv2 (the stored register, its low byte) changed in the CPU planes, each against honest Inc_ram: the store route no longer holds and
/// the verifier rejects (with an honest control on the same witness).
#[test]
fn forged_store_inputs_are_rejected() {
    let w = witness(0x4abb);
    let mut rng = TestRng(11);
    let honest = inputs(&w, &mut rng, [zero(), zero()]);
    assert!(prove_verify(&w, &w.trace, &honest, &honest).is_ok(), "honest control");
    let t = w.cycles.iter().position(|c| c.memory_access && c.store).expect("a storing cycle");
    // ramrv at the store: a bit of the lowest stored byte (byte `offset` of the doubleword, inside the store's bytes
    // whatever its width), so the store route itself, not RAM Twist, must refute it.
    let mut trace = w.trace.clone();
    let mut col = trace.ramrv.read().clone();
    col[t] ^= 1u64 << (8 * w.cycles[t].offset as u32 + 5);
    trace.ramrv = magnetar::zkvm::prover::trace::Col::new(col);
    assert!(prove_verify(&w, &trace, &honest, &honest).is_err(), "forged ramrv at a store");
    // rv2 at the store, in the planes the stage reads (the trace's own columns honest).
    let mut forged = witness(0x4abb);
    let mut cycles = forged.cycles.clone();
    cycles[t].rv2 ^= 1 << 3;
    let circuit = Circuit::jolt(forged.fx.l as usize, forged.fx.table.w_pc() as usize).expect("kind-1 circuit");
    forged.planes = planes(&circuit, &cycles, &forged.fx.table, Some(&mcov_bits(&cycles)));
    assert!(prove_verify(&forged, &forged.trace, &honest, &honest).is_err(), "forged rv2 at a store");
}

#[test]
fn ram_twist_takes_exactly_the_routers_ramrv_claims() {
    let w = witness(0x4ab9);
    let mut rng = TestRng(9);
    let spartan = inputs(&w, &mut rng, [zero(), zero()]);
    let (pp, _) = prove_verify(&w, &w.trace, &spartan, &spartan).unwrap();
    // Another order, a missing producer, or an extra claim is refused.
    assert!(pp.clone().take_exact(Segment::RamRv, &[tag::STORE, tag::ROUTERS]).is_err());
    assert!(pp.clone().take_exact(Segment::RamRv, &[tag::ROUTERS]).is_err());
    let mut extra = pp.clone();
    let c = pp.clone().take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).unwrap();
    extra.push(tag::STORE, Claims { claims: vec![c[1].clone()], ..Claims::default() });
    assert!(extra.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).is_err());
}
