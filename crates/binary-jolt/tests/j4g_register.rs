//! J4g (jolt.md J8.4): the register Twist's kind-parametric refactor (`src/twist/register.rs`), from
//! outside the crate. Both tests are ignored (evidence and benchmark):
//! - `kind0_frontend_proof_bytes_are_unchanged`: SHA-256 of whole frontend proofs (no PCS) recorded
//!   on main 20d05d737 before the refactor. Any later change to another frontend stage moves them;
//!   the register Twist's own bytes are pinned by `twist::register::tests::kind0_proof_bytes_are_pinned`.
//! - `bench_register_twist_kinds`: prover time of kind 0 (64 cells) against kind 1 (128 cells).
//!
//! cargo test --release --offline --test j4g_register -- --ignored --nocapture
//! (J4G_PIN_RECORD=1 prints the current digests; J4G_BENCH_N, J4G_BENCH_REPS set the benchmark.)

use binary_jolt::circuit::Circuit;
use binary_jolt::exec::{Cycle, Init, TraceColumns};
use binary_jolt::frontend;
use binary_jolt::protocol::{jt, zero, Claim, Poly, Segment, TestRng, K};
use binary_jolt::testkit::{fixture, fixture_m, Fixture};
use binary_jolt::twist::{self, register};
use rayon::prelude::*;

/// SHA-256 of the frontend proof of `f` (the frontend tests' statement and private input).
fn frontend_digest(f: &Fixture) -> String {
    use sha2::Digest;
    let private = [0u64; 16];
    let words = f.pack(&private);
    let pm = twist::ram::public_memory(&Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
    let public = f.public(&pm);
    let wit = frontend::Witness { stages: f.stages(&private), words: &words };
    let mut p = jt::prover(b"frontend");
    frontend::prove(&mut p, &public, &wit).expect("prove");
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(b"frontend", &narg);
    frontend::verify(&mut v, &public).expect("verify");
    v.finish().unwrap();
    sha2::Sha256::digest(&narg).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
#[ignore]
fn kind0_frontend_proof_bytes_are_unchanged() {
    const PINS: &[(&str, &str)] = &[
        ("fixture(10, 92)", "9eb22606ddc5fe457c77986a6cb9810d481be5f36c43fc581f50165b45b249af"),
        ("fixture(11, 93)", "db340bccd928a55e2b3587025aa7c1a4e6b61b2d4db6b12d2c9414708c6cc2b5"),
        ("fixture(13, 7)", "f4580ab20c374caaa5929d448117d562a1a3db27f0a139feba1e8d5c7b5615e8"),
        ("fixture_m(10, 191)", "b289a4c04b169453a1caa56edf0b51eb55a4d758625dd76ab88ce58482a960f0"),
        ("fixture_m(11, 192)", "bdf903a5ff2343b53d5dd5543486f01009107e10d9b0ff7eb11ef748ca8742f0"),
    ];
    let record = std::env::var_os("J4G_PIN_RECORD").is_some();
    let cases = [("fixture(10, 92)", 10, 92, false), ("fixture(11, 93)", 11, 93, false), ("fixture(13, 7)", 13, 7, false), ("fixture_m(10, 191)", 10, 191, true), ("fixture_m(11, 192)", 11, 192, true)];
    let got: Vec<(&str, String)> = cases
        .iter()
        .map(|&(name, n, seed, m)| (name, frontend_digest(&if m { fixture_m(n, seed) } else { fixture(n, seed) })))
        .collect();
    if record {
        for (name, d) in &got {
            println!("        (\"{name}\", \"{d}\"),");
        }
        return;
    }
    let pins: Vec<(&str, String)> = PINS.iter().map(|&(s, d)| (s, d.to_string())).collect();
    assert_eq!(got, pins, "kind-0 frontend proof bytes changed");
}

/// sum_t eq(r_t, t) fold_nu(w_t) at (nu ‖ r_t), parallel.
fn word_claim(s: Segment, words: &[u64], point: &[K]) -> Claim {
    let (nu, r) = point.split_at(6);
    let eq_nu = binary_jolt::eq::eq_table(nu);
    let eq_t = binary_jolt::eq::eq_table_par(r);
    let value = words
        .par_iter()
        .zip(eq_t.par_iter())
        .map(|(&w, &e)| e * (0..64).filter(|o| (w >> o) & 1 == 1).fold(zero(), |a, o| a + eq_nu[o]))
        .reduce(zero, |a, b| a + b);
    Claim { poly: Poly::Virtual(s), point: point.to_vec(), value }
}

/// Register Twist prover time on synthetic traces of 2^n cycles, kind 0 (ports below 64, M0 of
/// the EEI) against kind 1 (ports below 128, M0 = 0): random ports, an increment at about every
/// fourth cycle, the six-claim binary-jolt list. Median of J4G_BENCH_REPS (default 5) runs after a
/// warm-up; every proof verifies.
#[test]
#[ignore]
fn bench_register_twist_kinds() {
    let ns: Vec<usize> = std::env::var("J4G_BENCH_N")
        .unwrap_or_else(|_| "20,22".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let reps: usize = std::env::var("J4G_BENCH_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let kind0_circuit = Circuit::ram20();
    let k1_bits: [Vec<usize>; 3] = [0, 1, 2].map(|p| (7 * p..7 * p + 7).collect());
    for n in ns {
        for (kind, cells) in [(0, register::CELLS), (1, register::CELLS_K1)] {
            let mut rng = TestRng(n as u64);
            let mut regs = vec![0u64; cells];
            if kind == 0 {
                for (k, v) in register::INIT {
                    regs[k] = v;
                }
            }
            let mut cycles = vec![Cycle::default(); 1 << n];
            let mut words = [vec![], vec![], vec![]];
            for c in cycles.iter_mut() {
                let r = rng.next_u64();
                let cell = |x: u64| (x % cells as u64) as u8;
                (c.ra1, c.ra2, c.wa) = (cell(r), cell(r >> 8), cell(r >> 16));
                c.inc_reg = if (r >> 32).is_multiple_of(4) { rng.next_u64() } else { 0 };
                words[0].push(regs[c.ra1 as usize]);
                words[1].push(regs[c.ra2 as usize]);
                regs[c.wa as usize] ^= c.inc_reg;
                words[2].push(regs[c.wa as usize]);
            }
            let columns = TraceColumns::new(&cycles);
            let (p1, p2, p3) = (rng.ks(6 + n), rng.ks(6 + n), rng.ks(6 + n));
            let claims = vec![
                word_claim(Segment::Rv1, &words[0], &p1),
                word_claim(Segment::Rv2, &words[1], &p1),
                word_claim(Segment::Wv, &words[2], &p1),
                word_claim(Segment::Rv2, &words[1], &p2),
                word_claim(Segment::Rv1, &words[0], &p3),
                word_claim(Segment::Rv2, &words[1], &p3),
            ];
            let mut times = Vec::new();
            for rep in 0..=reps {
                let t0 = std::time::Instant::now();
                let mut p = jt::prover(b"bench");
                let out = if kind == 0 {
                    register::prove(&mut p, &kind0_circuit, &columns, &claims)
                } else {
                    register::prove_k1_bits(&mut p, k1_bits.clone(), &columns, &claims)
                }
                .unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let mut v = jt::verifier(b"bench", p.narg());
                let checked = if kind == 0 {
                    register::verify(&mut v, &kind0_circuit, &claims)
                } else {
                    register::verify_k1_bits(&mut v, k1_bits.clone(), &claims)
                };
                assert_eq!(checked.unwrap(), out);
                v.finish().unwrap();
                if rep > 0 {
                    times.push(dt);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "bench register-twist kind={kind} cells={cells} n={n} threads={} reps={reps} median={:.4}s min={:.4}s max={:.4}s",
                rayon::current_num_threads(),
                times[times.len() / 2],
                times[0],
                times[times.len() - 1]
            );
        }
    }
}
