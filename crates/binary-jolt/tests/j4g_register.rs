use binary_jolt::zkvm::prover::{exec::CycleJ as Cycle, trace::TraceJ};
use binary_jolt::protocol::{jt, zero, Claim, Poly, Segment, TestRng, K};
use binary_jolt::subprotocols::twist::register;
use rayon::prelude::*;

fn word_claim(s: Segment, words: &[u64], point: &[K]) -> Claim {
    let (nu, r) = point.split_at(6);
    let eq_nu = binary_jolt::field::eq::eq_table(nu);
    let eq_t = binary_jolt::field::eq::eq_table_par(r);
    let value = words
        .par_iter()
        .zip(eq_t.par_iter())
        .map(|(&w, &e)| {
            e * (0..64)
                .filter(|o| (w >> o) & 1 == 1)
                .fold(zero(), |a, o| a + eq_nu[o])
        })
        .reduce(zero, |a, b| a + b);
    Claim {
        poly: Poly::Virtual(s),
        point: point.to_vec(),
        value,
    }
}

/// Register Twist prover time on the Jolt register file.
#[test]
#[ignore]
fn bench_register_twist() {
    let ns: Vec<usize> = std::env::var("J4G_BENCH_N")
        .unwrap_or_else(|_| "20,22".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let reps: usize = std::env::var("J4G_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let cells = register::CELLS;
    let k1_bits: [Vec<usize>; 3] = [0, 1, 2].map(|p| (7 * p..7 * p + 7).collect());
    for n in ns {
        let mut rng = TestRng(n as u64);
        let mut regs = vec![0u64; cells];
        let mut cycles = vec![Cycle::default(); 1 << n];
        let mut words = [vec![], vec![], vec![]];
        for c in cycles.iter_mut() {
            let r = rng.next_u64();
            let cell = |x: u64| (x % cells as u64) as u8;
            (c.ra1, c.ra2, c.wa) = (cell(r), cell(r >> 8), cell(r >> 16));
            c.inc_reg = if (r >> 32).is_multiple_of(4) {
                rng.next_u64()
            } else {
                0
            };
            words[0].push(regs[c.ra1 as usize]);
            words[1].push(regs[c.ra2 as usize]);
            regs[c.wa as usize] ^= c.inc_reg;
            words[2].push(regs[c.wa as usize]);
        }
        let trace_columns = TraceJ::new(&cycles);
        let ports = trace_columns.ports.read();
        let inc_reg = trace_columns.inc_reg.read();
        let columns = register::RegisterColumns { ports: &ports, inc_reg: &inc_reg };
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
            let out = register::prove_bits(&mut p, k1_bits.clone(), columns, &claims).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let mut v = jt::verifier(b"bench", p.narg());
            let checked = register::verify_bits(&mut v, k1_bits.clone(), &claims);
            assert_eq!(checked.unwrap(), out);
            v.finish().unwrap();
            if rep > 0 {
                times.push(dt);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
                "bench register-twist cells={cells} n={n} threads={} reps={reps} median={:.4}s min={:.4}s max={:.4}s",
                rayon::current_num_threads(),
                times[times.len() / 2],
                times[0],
                times[times.len() - 1]
            );
    }
}
