//! Adversarial tests of the M routing redesigns R6 and R3 (the review of R1/R6/R3, tests
//! T1, T2, T3, T5 and T6; T4 is in `tree::tests`). They run the frontend, or the joint DL-B/M Router
//! stage with Trees M, on testkit fixtures with M operations:
//! - T1: a forgery that the joint stage and Trees M accept locally (the extra values it changes keep
//!   the weighted address claim true) and that the full frontend rejects, at the register Twist,
//!   because the κ_6-compressed wv claim is false.
//! - T2: truncations at every message and nonce boundary of [m.router, m.router.end), flips of every
//!   nonce byte there, and a trailing byte: each an error, never a panic.
//! - T3: edited claim lists through the joint stage and Trees M: dropped, duplicated and swapped
//!   routed and DL-B claims, mcov at another point.
//! - T5: completeness off the honest layout: a cycle with three M rows (parity 1) proves and verifies.
//! - T6: a τ value beyond the trace makes the prover return an error, not panic.

use crate::circuit::Circuit;
use crate::frontend::{self, StageWitness, Witness};
use crate::intmul::Labeled;
use crate::mosaic::GClaim;
use crate::protocol::*;
use crate::testkit::{self, Fixture};
use crate::witness::Planes;
use crate::{dl, exec, mstages, mtable, tree, twist};
use jolt_algebra::Field;
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

const N: usize = 11;

fn fixture() -> Fixture {
    testkit::fixture_m(N, 0x5eed)
}

/// Public memory and private window of the fixtures' (zero) inputs.
fn io() -> (Vec<(u64, u64)>, [u64; 16]) {
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    (twist::ram::public_memory(&init), twist::ram::private_window(&init))
}

/// The frontend verifier on `narg`, then the end-of-proof check. A panic fails the test.
fn verify_narg(f: &Fixture, pm: &[(u64, u64)], narg: &[u8]) -> Result<GClaim> {
    let public = f.public(pm);
    catch_unwind(AssertUnwindSafe(|| {
        let mut v = jt::verifier(b"routing", narg);
        frontend::verify(&mut v, &public).and_then(|g| v.finish().map(|_| g))
    }))
    .unwrap_or_else(|_| panic!("the frontend verifier panicked"))
}

/// The frontend prover on a stage witness: the NARG, or the prover's error. A panic fails the test.
fn prove_narg(f: &Fixture, pm: &[(u64, u64)], private: &[u64; 16], stages: StageWitness) -> Result<Vec<u8>> {
    let public = f.public(pm);
    let words = f.pack(private);
    catch_unwind(AssertUnwindSafe(|| {
        let mut p = jt::prover(b"routing");
        frontend::prove(&mut p, &public, &Witness { stages, words: &words }).map(|_| p.narg().to_vec())
    }))
    .unwrap_or_else(|_| panic!("the frontend prover panicked"))
}

/// An honest claim on the virtual block `name` (segment `seg`) of `planes` at a random point.
fn block_claim(c: &Circuit, planes: &Planes, seg: Segment, name: &str, rng: &mut TestRng) -> Claim {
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

/// T1 (review M1/m3): a cancelling forgery of two wv values.
///
/// wv is a Router source DL-B does not read, so DL-B's final value, and with it the Router's final
/// claim e_t = fin − f_B, do not depend on it. The weighted address claim Σ_u E(u)·RA(r′, u) = e_t
/// is linear in the wv values (through E's C_r), so changing two of them by δ1 = 1 and
/// δ2 = A_1/A_2 (A_f the change of the weighted sum for a unit change of column f, measured with
/// the prover's own weight) keeps it true. The joint stage and Trees M then accept; the κ_6-
/// compressed wv claim is false, and the register Twist, which consumes it, rejects. (On this
/// fixture the change also leaves E itself unchanged: the joint stage cannot see it at all.)
#[test]
fn t1_cancelling_wv_forgery_passes_the_joint_stage_and_trees_m_but_not_the_frontend() {
    let f = fixture();
    let (pm, private) = io();
    let wv = f.circuit.blocks.iter().find(|b| b.name == "virtual.wv").unwrap().base;
    // One prover run with the extra values changed by `delta` (offset in the wv block, change):
    // the weighted claim Trees M is asked to prove, and the NARG when the run is completed.
    let run = |delta: Vec<(usize, K)>, complete: bool| -> (tree::WeightedAddrClaim, Option<Vec<u8>>) {
        let seen: Rc<RefCell<Option<tree::WeightedAddrClaim>>> = Rc::new(RefCell::new(None));
        let rec = seen.clone();
        dl::JOINT_HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |_gamma, _point, extra, vals| {
                let i = extra.binary_search(&wv).expect("the Router sends wv after DL-B's values");
                for &(k, d) in &delta {
                    vals[i + k] += d;
                }
            }))
        });
        tree::WEIGHT_HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |_planes, claim| {
                *rec.borrow_mut() = Some(claim.clone());
                !complete
            }))
        });
        let narg = prove_narg(&f, &pm, &private, f.stages(&private));
        dl::JOINT_HOOK.with(|h| *h.borrow_mut() = None);
        tree::WEIGHT_HOOK.with(|h| *h.borrow_mut() = None);
        assert_eq!(narg.is_ok(), complete, "{narg:?}");
        let claim = seen.borrow().clone().expect("the weighted claim");
        (claim, narg.ok())
    };
    let (c0, _) = run(vec![], false);
    let s0 = tree::weighted_value(&f.mplanes, &c0);
    assert_eq!(s0, c0.value, "the honest weighted claim is true");
    let (c1, _) = run(vec![(0, one())], false);
    let (c2, _) = run(vec![(1, one())], false);
    assert_eq!((c1.value, c2.value), (c0.value, c0.value), "e_t does not depend on wv");
    let (a1, a2) = (tree::weighted_value(&f.mplanes, &c1) + s0, tree::weighted_value(&f.mplanes, &c2) + s0);
    assert!(a1 != zero() && a2 != zero(), "both wv columns enter the weight");
    let d2 = a1 * a2.inverse().unwrap();
    let (c3, narg) = run(vec![(0, one()), (1, d2)], true);
    // The weighted sum is unchanged. When the w claims' linear forms are proportional on these two
    // columns (one row point on w), the weight E itself is unchanged too, so the joint stage sees
    // nothing at all; otherwise E changes and stays consistent with e_t. Either way only the
    // κ_6-compressed wv claim is false.
    assert_eq!(tree::weighted_value(&f.mplanes, &c3), c3.value, "the forged weighted claim is still true");
    assert_eq!(c3.value, c0.value, "e_t unchanged");
    let err = verify_narg(&f, &pm, &narg.unwrap()).expect_err("the frontend rejects the forged wv values");
    assert_eq!(err, Error::Reject("register Twist read/write final identity"), "rejected after the joint stage and Trees M accepted");
}

/// A prover transcript that records the proof offset of every message and the proof range of every
/// nonce (grinding with at least one bit).
struct Rec {
    p: jt::P<jt::ProverState>,
    msgs: Vec<usize>,
    nonces: Vec<(usize, usize)>,
}

impl ProverTr for Rec {
    fn send(&mut self, v: &[K]) {
        self.msgs.push(self.p.narg().len());
        self.p.send(v)
    }
    fn challenge(&mut self) -> K {
        self.p.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.p.challenges(n)
    }
    fn grind(&mut self, bits: u32) {
        let at = self.p.narg().len();
        self.p.grind(bits);
        if bits > 0 {
            self.nonces.push((at, self.p.narg().len()));
        }
    }
}

impl Labeled for Rec {
    fn label(&mut self, bytes: &[u8]) {
        self.p.label(bytes)
    }
}

/// The frontend prover needs the parallel proof of work since BitZ (BitZ Round 1's seed); its nonce is recorded
/// like `grind`'s.
impl crate::bitz::ParGrind for Rec {
    fn grind_par(&mut self, bits: u32) {
        let at = self.p.narg().len();
        self.p.grind_par(bits);
        if bits > 0 {
            self.nonces.push((at, self.p.narg().len()));
        }
    }
}

/// T2 (review m3): truncations at every message and nonce boundary of the joint stage and Trees M
/// ([m.router, m.router.end)), each nonce byte there flipped in its low and high bit, and one
/// trailing byte: each is an error, and the verifier never panics.
#[test]
fn t2_truncations_and_nonce_flips_in_the_joint_stage_and_trees_m_are_rejected() {
    let f = fixture();
    let (pm, private) = io();
    let public = f.public(&pm);
    let words = f.pack(&private);
    let mut rec = Rec { p: jt::prover(b"routing"), msgs: Vec::new(), nonces: Vec::new() };
    let mut marks: Vec<usize> = Vec::new();
    let claims = frontend::prove_stages_marked(&mut rec, &public, &f.stages(&private), &mut |_, tr: &Rec| marks.push(tr.p.narg().len())).unwrap();
    frontend::prove_mosaic(&mut rec, &public, &words, &claims).unwrap();
    let narg = rec.p.narg().to_vec();
    assert_eq!(marks.len(), 4, "m.begin, m.end, m.router, m.router.end");
    let (lo, hi) = (marks[2], marks[3]);
    verify_narg(&f, &pm, &narg).expect("the honest proof verifies");
    let mut cuts: Vec<usize> = rec.msgs.iter().copied().chain(rec.nonces.iter().flat_map(|&(a, b)| [a, b])).filter(|&o| (lo..=hi).contains(&o)).collect();
    cuts.sort_unstable();
    cuts.dedup();
    assert!(cuts.len() > 2 * N, "the joint rounds and Trees M's messages");
    for &o in &cuts {
        for len in [o, o + 1] {
            assert!(verify_narg(&f, &pm, &narg[..len]).is_err(), "proof truncated to {len} bytes accepted");
        }
    }
    let nonces: Vec<(usize, usize)> = rec.nonces.iter().copied().filter(|&(a, _)| (lo..hi).contains(&a)).collect();
    // The joint rounds' (2 bits), κ_7, κ_6, κ_4, Trees M's rounds' and σ's nonces.
    assert!(nonces.len() >= N + 3, "nonces in the joint stage and Trees M: {}", nonces.len());
    for &(a, b) in &nonces {
        assert!(b > a, "a nonce has bytes");
        for pos in a..b {
            for bit in [0x01u8, 0x80] {
                let mut bad = narg.clone();
                bad[pos] ^= bit;
                assert!(verify_narg(&f, &pm, &bad).is_err(), "nonce byte {pos} flipped by {bit:#x} accepted");
            }
        }
    }
    let mut long = narg.clone();
    long.push(0);
    assert!(verify_narg(&f, &pm, &long).is_err(), "a trailing byte is accepted");
}

/// T3 (review m3): claim-list edits through the joint stage and Trees M (not the standalone Router):
/// routed claims dropped, duplicated and swapped; DL-B claims dropped and swapped; mcov at another
/// point. Each is an error, and the verifier never panics.
#[test]
fn t3_joint_claim_lists_are_bound() {
    let f = fixture();
    let (c, mc, map, mmap, n, l) = (&f.circuit, &f.mcircuit, &f.map, &f.mmap, f.n, f.l);
    let mut rng = TestRng(0x7e3);
    let dlb_segs = [Segment::Xa, Segment::B];
    let dlb = vec![block_claim(c, &f.planes, Segment::Xa, "virtual.xa", &mut rng), block_claim(c, &f.planes, Segment::B, "virtual.b", &mut rng)];
    let names = [("m.x", Segment::MX), ("m.y", Segment::MY), ("m.w", Segment::MW), ("m.cc", Segment::MCc), ("m.k", Segment::MK), ("m.y", Segment::MY)];
    let routed: Vec<Claim> = names.iter().map(|&(nm, s)| block_claim(mc, &f.mplanes, s, nm, &mut rng)).collect();
    assert!(routed.iter().chain(&dlb).all(|cl| cl.value != zero()), "nonzero blocks");
    let mcov = block_claim(c, &f.planes, Segment::Mcov, "virtual.mcov", &mut rng);
    let narg = {
        let mut p = jt::prover(b"joint");
        let (_, mr) = mstages::router_with_dlb_prove(&mut p, c, mc, map, &f.planes, mstages::MTabs::single(&f.mt.tau, l), n, (&dlb_segs, &dlb), &routed, &mcov).unwrap();
        tree::prove_weighted(&mut p, &f.mplanes, mmap, &mr.addr).unwrap();
        p.narg().to_vec()
    };
    let verify = |dl: &[Claim], cs: &[Claim], mcov: &Claim| -> Result<()> {
        catch_unwind(AssertUnwindSafe(|| {
            let mut v = jt::verifier(b"joint", &narg);
            let (_, mr) = mstages::router_with_dlb_verify(&mut v, c, mc, map, (n, [l, crate::mtable::NO_TABLE]), (&dlb_segs, dl), cs, mcov)?;
            tree::verify_weighted(&mut v, mmap, &mr.addr)?;
            v.finish()
        }))
        .unwrap_or_else(|_| panic!("the joint verifier panicked"))
    };
    verify(&dlb, &routed, &mcov).expect("the honest lists verify");
    let mut edits: Vec<(String, Vec<Claim>, Vec<Claim>, Claim)> = Vec::new();
    for i in 0..routed.len() {
        let mut v = routed.clone();
        v.remove(i);
        edits.push((format!("routed: drop {i}"), dlb.clone(), v, mcov.clone()));
        let mut v = routed.clone();
        v.push(routed[i].clone());
        edits.push((format!("routed: duplicate {i}"), dlb.clone(), v, mcov.clone()));
        if i > 0 {
            let mut v = routed.clone();
            v.swap(0, i);
            edits.push((format!("routed: swap 0 {i}"), dlb.clone(), v, mcov.clone()));
        }
    }
    for i in 0..dlb.len() {
        let mut v = dlb.clone();
        v.remove(i);
        edits.push((format!("DL-B: drop {i}"), v, routed.clone(), mcov.clone()));
    }
    edits.push(("DL-B: swap".into(), vec![dlb[1].clone(), dlb[0].clone()], routed.clone(), mcov.clone()));
    let mut moved = mcov.clone();
    moved.point[0] += one();
    edits.push(("mcov at another point".into(), dlb.clone(), routed.clone(), moved));
    for (what, dl, cs, m) in edits {
        assert!(verify(&dl, &cs, &m).is_err(), "joint stage accepted: {what}");
    }
}

/// T5 (review m3): completeness off the honest layout. Two padding rows become copies of an M row,
/// so its cycle has three rows; mcov is the parity (1, unchanged). The frontend proves and verifies:
/// Lemma C gives "an odd number of rows, at least one", and the Router binds every copy to the
/// cycle's values.
#[test]
fn t5_odd_row_multiplicity_is_accepted() {
    let mut f = fixture();
    let (pm, private) = io();
    let count = mtable::m_cycles(&f.trace, &f.rom).len();
    assert!(count >= 1 && f.mt.rows.len() >= count + 2, "an M row and two padding rows");
    let j = count / 2;
    for k in [count, count + 1] {
        f.mt.rows[k] = f.mt.rows[j].clone();
        f.mt.tau[k] = f.mt.tau[j];
    }
    f.mplanes = f.mt.planes(&f.mcircuit);
    let narg = prove_narg(&f, &pm, &private, f.stages(&private)).expect("three rows of one cycle prove");
    verify_narg(&f, &pm, &narg).expect("and verify");
}

/// T6 (review m1): a τ value beyond the trace (the rows unchanged) is a prover error, not a panic:
/// the Router's witness check fails inside the joint stage's companion.
#[test]
fn t6_tau_beyond_the_trace_is_a_prover_error() {
    let mut f = fixture();
    let (pm, private) = io();
    f.mt.tau[0] = 1 << f.n;
    let err = prove_narg(&f, &pm, &private, f.stages(&private)).expect_err("the prover refuses");
    assert_eq!(err, Error::Witness("M Router: tau beyond the trace"));
}
