//! J4b1 (Next and the kind-1 boundary): `next::{prove_k1, verify_k1}` on synthetic
//! inputs (the J4 plan's §4.1 test kit rule until J4k's circuit and J4x's executor land): RV64IMAC fixture planes, with D.pc,
//! D.cause and D.halt at their RV64IMAC columns and D.pc_hi taken from other columns of the same planes.
//!
//! - honest runs at w_hi ∈ {0, 1, 2, 4, 8, 16}: prover and verifier agree, Next's Mosaic claims are true (a brute-force
//!   MLE of the shifted columns), the boundary claims carry the statement's values;
//! - with w_hi = 0 Next's three Mosaic claims are kind 0's (`next::prove`, reviewed), so the dense prover agrees with
//!   the fast one up to the boundary;
//! - the boundary (J5.7): its D.pc(0) and D.pc_hi(0) claims are true iff the committed pc(0) is the entry's fetch
//!   coordinate (a forged entry, one bit of either half, makes them false, so Mosaic rejects); D.halt(T − 1) = 0 is false
//!   on a halted RV64IMAC trace (the kind-0 boundary's D.halt(T − 1) = 1); rom0's halt_ok claim at T − 1 has value 1;
//! - refusals without a panic: a wrong next value, a missing or extra part, parts out of μ's order, pc_hi of 32 bits.

use binary_jolt::columns::{roles, Component};
use binary_jolt::next::{self, BoundaryK1, PartK1};
use binary_jolt::protocol::{bits_point, jt, mle, one, zero, Claim, Error, Poly, Segment, TestRng, K};
use binary_jolt::testkit::{fixture, Fixture};

/// The columns of a part as a dense table over (bit ‖ cycle), at cycle `shift(u)`.
fn table(f: &Fixture, cols: &[usize], shift: impl Fn(usize) -> usize) -> Vec<K> {
    let t = 1usize << f.n;
    let mut out = vec![zero(); cols.len() * t];
    for u in 0..t {
        for (j, &z) in cols.iter().enumerate() {
            out[j + cols.len() * u] = K::from_raw(f.bit(z, shift(u)) as u128);
        }
    }
    out
}

/// The kind-1 parts on an RV64IMAC fixture: pc_hi of `w_hi` columns taken from rv1's block.
fn parts(f: &Fixture, w_hi: usize) -> Vec<PartK1> {
    let seg = |name: &str| f.circuit.segments[name].clone();
    let hi = seg(roles::RV1)[..w_hi].to_vec();
    next::parts_k1(seg(roles::PC), hi, seg(roles::CAUSE), seg(roles::HALT))
}

/// Spartan's claims on next.X at a random cycle point: the columns at succ(u) (README 5.2).
fn inputs(f: &Fixture, parts: &[PartK1], rng: &mut TestRng) -> Vec<Claim> {
    let t = 1usize << f.n;
    let r_u = rng.ks(f.n);
    parts
        .iter()
        .map(|p| {
            let tab = table(f, &p.cols, |u| if u + 1 < t { u + 1 } else { u });
            let point = [rng.ks(p.cols.len().trailing_zeros() as usize), r_u.clone()].concat();
            Claim { poly: Poly::Virtual(p.seg), point: point.clone(), value: mle(&tab, &point) }
        })
        .collect()
}

/// The fetch coordinate the fixture's trace starts at: pc(0) and pc_hi(0) as one integer.
fn pc0(f: &Fixture, parts: &[PartK1]) -> u64 {
    let pc = parts[0].cols.iter().enumerate().fold(0u64, |a, (j, &z)| a | ((f.bit(z, 0) as u64) << j));
    let hi = parts.iter().find(|p| p.seg == Segment::NextPcHi).map_or(0, |p| p.cols.iter().enumerate().fold(0u64, |a, (j, &z)| a | ((f.bit(z, 0) as u64) << (16 + j))));
    pc | hi
}

fn shape(parts: &[PartK1]) -> Vec<(Segment, Component)> {
    parts.iter().map(|p| (p.seg, p.comp)).collect()
}

/// The committed value of a Mosaic claim on one of the parts' components (brute force).
fn oracle(f: &Fixture, parts: &[PartK1], c: &Claim) -> K {
    let Poly::Committed(comp) = c.poly else { panic!("a Mosaic claim") };
    let p = parts.iter().find(|p| p.comp == comp).expect("a part's component");
    mle(&table(f, &p.cols, |u| u), &c.point)
}

#[test]
fn honest_runs_and_the_boundary() {
    for (n, seed, w_hi) in [(8usize, 51u64, 0usize), (8, 52, 1), (9, 53, 2), (8, 54, 4), (10, 55, 8), (9, 56, 16)] {
        let f = fixture(n, seed);
        let parts = parts(&f, w_hi);
        let mut rng = TestRng(seed);
        let inputs = inputs(&f, &parts, &mut rng);
        let b = BoundaryK1 { entry: pc0(&f, &parts), halt_ok_col: 59 };
        let mut p = jt::jolt_prover(b"j4b1-next");
        let pout = next::prove_k1(&mut p, &f.planes, n, &parts, &inputs, &b).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::jolt_verifier(b"j4b1-next", &narg);
        let vout = next::verify_k1(&mut v, n, &shape(&parts), &inputs, &b).unwrap();
        v.finish().unwrap();
        assert_eq!(pout, vout);
        let m = parts.len();
        // Next's claims in μ's order (pc, pc_hi, cause, halt), at one point r′, all true.
        assert_eq!(vout.claims.iter().take(m).map(|c| c.poly).collect::<Vec<_>>(), parts.iter().map(|p| Poly::Committed(p.comp)).collect::<Vec<_>>());
        for c in &vout.claims[..m] {
            assert_eq!(c.value, oracle(&f, &parts, c), "{:?} w_hi {w_hi}", c.poly);
        }
        // The boundary: D.pc(0), [D.pc_hi(0)], D.cause(0), D.halt(0), D.halt(T − 1).
        let bnd = &vout.claims[m..];
        assert_eq!(bnd.len(), 4 + usize::from(w_hi > 0));
        let (last, before) = bnd.split_last().unwrap();
        for c in before {
            assert_eq!(c.value, oracle(&f, &parts, c), "boundary {:?} w_hi {w_hi}", c.poly);
        }
        // A RV64IMAC trace halts: kind 1's D.halt(T − 1) = 0 is false there.
        assert_eq!((last.poly, last.value), (Poly::Committed(Component::Halt), zero()));
        assert_eq!(oracle(&f, &parts, last), one(), "the fixture's trace halts at T - 1");
        // rom0's halt_ok at T − 1 = 1, for Shout.
        let point = [bits_point(59, 7), vec![one(); n]].concat();
        assert_eq!(vout.halt_ok, Claim { poly: Poly::Virtual(Segment::Rom0), point, value: one() });
    }
}

#[test]
fn a_forged_entry_makes_the_boundary_false() {
    let (n, seed) = (9usize, 61u64);
    let f = fixture(n, seed);
    for w_hi in [0usize, 4, 16] {
        let parts = parts(&f, w_hi);
        let mut rng = TestRng(seed + w_hi as u64);
        let inputs = inputs(&f, &parts, &mut rng);
        let entry = pc0(&f, &parts);
        for bit in [1u32, 15].into_iter().chain((w_hi > 0).then_some(16 + w_hi as u32 - 1)) {
            let b = BoundaryK1 { entry: entry ^ (1 << bit), halt_ok_col: 59 };
            let mut p = jt::jolt_prover(b"j4b1-next");
            let out = next::prove_k1(&mut p, &f.planes, n, &parts, &inputs, &b).unwrap();
            let pc_claims: Vec<&Claim> = out.claims[parts.len()..]
                .iter()
                .filter(|c| matches!(c.poly, Poly::Committed(Component::Pc) | Poly::Committed(Component::PcHi(_))))
                .collect();
            assert!(pc_claims.iter().any(|c| c.value != oracle(&f, &parts, c)), "entry bit {bit} flipped, w_hi {w_hi}");
        }
    }
}

#[test]
fn the_dense_prover_agrees_with_kind_0_up_to_the_boundary() {
    for (n, seed) in [(8usize, 71u64), (10, 72)] {
        let f = fixture(n, seed);
        let parts = parts(&f, 0);
        let mut rng = TestRng(seed);
        let inputs = inputs(&f, &parts, &mut rng);
        let b = BoundaryK1 { entry: pc0(&f, &parts), halt_ok_col: 59 };
        let mut p1 = jt::jolt_prover(b"agree");
        let k1 = next::prove_k1(&mut p1, &f.planes, n, &parts, &inputs, &b).unwrap();
        let mut p0 = jt::jolt_prover(b"agree");
        let k0 = next::prove(&mut p0, &f.circuit, &f.planes, n, &inputs).unwrap();
        assert_eq!(k1.claims[..3], k0.claims[..3], "n = {n}");
    }
}

#[test]
fn malformed_inputs_are_rejected_without_a_panic() {
    let (n, seed) = (8usize, 81u64);
    let f = fixture(n, seed);
    let parts = parts(&f, 8);
    let mut rng = TestRng(seed);
    let good = inputs(&f, &parts, &mut rng);
    let b = BoundaryK1 { entry: pc0(&f, &parts), halt_ok_col: 59 };
    let mut p = jt::jolt_prover(b"bad");
    next::prove_k1(&mut p, &f.planes, n, &parts, &good, &b).unwrap();
    let narg = p.narg().to_vec();
    let verify = |shape: &[(Segment, Component)], inputs: &[Claim], b: &BoundaryK1| {
        let mut v = jt::jolt_verifier(b"bad", &narg);
        next::verify_k1(&mut v, n, shape, inputs, b)
    };
    assert!(verify(&shape(&parts), &good, &b).is_ok());
    // A wrong next value.
    let mut wrong = good.clone();
    wrong[1].value += one();
    assert!(verify(&shape(&parts), &wrong, &b).is_err());
    // A missing part, an extra claim, another cycle point.
    assert!(verify(&shape(&parts), &good[1..], &b).is_err());
    assert!(verify(&shape(&parts), &[good.clone(), vec![good[0].clone()]].concat(), &b).is_err());
    let mut moved = good.clone();
    let last = moved[2].point.len() - 1;
    moved[2].point[last] += one();
    assert!(verify(&shape(&parts), &moved, &b).is_err());
    // Parts out of μ's order and pc_hi of 32 bits: the caller's shape is refused before any challenge (the NARG is not
    // read); a halt_ok column outside rom0.
    let mut swapped = shape(&parts);
    swapped.swap(1, 2);
    let mut wide = shape(&parts);
    wide[1].1 = Component::PcHi(5);
    for bad in [swapped, wide] {
        assert_eq!(verify(&bad, &good, &b).unwrap_err(), Error::Reject("next parts"));
        let mut v = jt::jolt_verifier(b"bad", &[]);
        assert_eq!(next::verify_k1(&mut v, n, &bad, &good, &b).unwrap_err(), Error::Reject("next parts"));
    }
    assert!(verify(&shape(&parts), &good, &BoundaryK1 { halt_ok_col: 128, ..b }).is_err());
}
