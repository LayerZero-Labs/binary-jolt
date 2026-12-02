//! Test the successor and boundary claims against dense evaluations at all supported PC widths.

use binary_jolt::zkvm::columns::{roles, Component};
use binary_jolt::subprotocols::next::{self, Boundary, Part};
use binary_jolt::protocol::{bits_point, jt, mle, one, zero, Claim, Error, Poly, Segment, TestRng, K};
use binary_jolt::zkvm::circuit::Circuit;
use binary_jolt::zkvm::witness::Planes;

struct Fixture {
    n: usize,
    circuit: Circuit,
    planes: Planes,
}

impl Fixture {
    fn bit(&self, z: usize, cycle: usize) -> bool {
        self.planes.word(z, cycle / 64) >> (cycle % 64) & 1 != 0
    }
}

fn fixture(n: usize, seed: u64) -> Fixture {
    let circuit = Circuit::jolt(20, 16).unwrap();
    let columns = 1 << circuit.z_bits;
    let chunks = (1 << n) / 64;
    let mut rng = TestRng(seed);
    let mut data: Vec<u64> = (0..columns * chunks).map(|_| rng.next_u64()).collect();
    for role in [roles::CAUSE, roles::HALT] {
        for &z in &circuit.segments[role] {
            data[z] &= !1;
        }
    }
    data[(chunks - 1) * columns + circuit.segments[roles::HALT][0]] |= 1 << 63;
    Fixture { n, circuit, planes: Planes::dense(columns, chunks, data) }
}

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

/// The Jolt parts on an RV64IMAC fixture: pc_hi of `w_hi` columns taken from rv1's block.
fn parts(f: &Fixture, w_hi: usize) -> Vec<Part> {
    let seg = |name: &str| f.circuit.segments[name].clone();
    let hi = seg(roles::RV1)[..w_hi].to_vec();
    next::parts_for_columns(seg(roles::PC), hi, seg(roles::CAUSE), seg(roles::HALT))
}

/// Spartan's claims on next.X at a random cycle point: the columns at succ(u) (README 5.2).
fn inputs(f: &Fixture, parts: &[Part], rng: &mut TestRng) -> Vec<Claim> {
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
fn pc0(f: &Fixture, parts: &[Part]) -> u64 {
    let pc = parts[0].cols.iter().enumerate().fold(0u64, |a, (j, &z)| a | ((f.bit(z, 0) as u64) << j));
    let hi = parts.iter().find(|p| p.seg == Segment::NextPcHi).map_or(0, |p| p.cols.iter().enumerate().fold(0u64, |a, (j, &z)| a | ((f.bit(z, 0) as u64) << (16 + j))));
    pc | hi
}

fn shape(parts: &[Part]) -> Vec<(Segment, Component)> {
    parts.iter().map(|p| (p.seg, p.comp)).collect()
}

/// The committed value of a Mosaic claim on one of the parts' components (brute force).
fn oracle(f: &Fixture, parts: &[Part], c: &Claim) -> K {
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
        let b = Boundary { entry: pc0(&f, &parts), halt_ok_col: 59 };
        let mut p = jt::prover(b"j4b1-next");
        let pout = next::prove(&mut p, &f.planes, n, &parts, &inputs, &b).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"j4b1-next", &narg);
        let vout = next::verify(&mut v, n, &shape(&parts), &inputs, &b).unwrap();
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
        // A RV64IMAC trace halts: Jolt's D.halt(T − 1) = 0 is false there.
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
            let b = Boundary { entry: entry ^ (1 << bit), halt_ok_col: 59 };
            let mut p = jt::prover(b"j4b1-next");
            let out = next::prove(&mut p, &f.planes, n, &parts, &inputs, &b).unwrap();
            let pc_claims: Vec<&Claim> = out.claims[parts.len()..]
                .iter()
                .filter(|c| matches!(c.poly, Poly::Committed(Component::Pc) | Poly::Committed(Component::PcHi(_))))
                .collect();
            assert!(pc_claims.iter().any(|c| c.value != oracle(&f, &parts, c)), "entry bit {bit} flipped, w_hi {w_hi}");
        }
    }
}

#[test]
fn malformed_inputs_are_rejected_without_a_panic() {
    let (n, seed) = (8usize, 81u64);
    let f = fixture(n, seed);
    let parts = parts(&f, 8);
    let mut rng = TestRng(seed);
    let good = inputs(&f, &parts, &mut rng);
    let b = Boundary { entry: pc0(&f, &parts), halt_ok_col: 59 };
    let mut p = jt::prover(b"bad");
    next::prove(&mut p, &f.planes, n, &parts, &good, &b).unwrap();
    let narg = p.narg().to_vec();
    let verify = |shape: &[(Segment, Component)], inputs: &[Claim], b: &Boundary| {
        let mut v = jt::verifier(b"bad", &narg);
        next::verify(&mut v, n, shape, inputs, b)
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
        let mut v = jt::verifier(b"bad", &[]);
        assert_eq!(next::verify(&mut v, n, &bad, &good, &b).unwrap_err(), Error::Reject("next parts"));
    }
    assert!(verify(&shape(&parts), &good, &Boundary { halt_ok_col: 128, ..b }).is_err());
}
