//! Reproducer of the RAM Twist's zero-cell phase (J4a, docs/jolt-guest-plan.md §5.1). A program in
//! the RV64IMAC EEI reads Z distinct RAM words that start at zero and are never written, and the RAM
//! Twist proves and verifies its trace. Those words are the Twist's zero cells: they stay out of
//! the cycle-major matrix, and `zero_cells_ra` (src/twist/ram.rs) sums their RA for the address
//! rounds.
//!
//! Ignored (a benchmark). Environment:
//! - ZERO_CELLS: the values of Z, comma-separated (default 10000), each rounded up to a multiple of 16;
//! - ZERO_CELLS_L: the RAM has 2^L words (default 20, the ram20 circuit). Another L keeps ram20 and
//!   gives the RAM Twist L address columns, which is all the RAM Twist reads from the circuit;
//! - ZERO_CELLS_N: T = 2^n cycles (default: the smallest T that holds the run);
//! - ZERO_CELLS_PASSES: sweeps over the words (default 1); ZERO_CELLS_REPS: proofs per Z (default 1);
//! - BINARY_JOLT_TWIST_TRACE=1 prints the prover's phases; "[ram twist] address rounds" holds the
//!   zero-cell sum.
//!
//! cargo test --release --test zero_cells -- --ignored --nocapture

use binary_jolt::circuit::Circuit;
use binary_jolt::columns::roles;
use binary_jolt::exec::{self, Config, Init, TraceColumns};
use binary_jolt::protocol::{jt, zero, Claim, Poly, Segment, TestRng, K};
use binary_jolt::rom::{enc::*, Rom};
use binary_jolt::twist::ram;
use rayon::prelude::*;
use std::time::Instant;

/// The first word read, at byte 1 MiB: clear of the input windows and the public words.
const BASE: u64 = 1 << 20;

/// Loads `v` (below 2^31) into `rd`.
fn li(w: &mut Vec<u32>, rd: u32, v: u64) {
    assert!(v < 1 << 31);
    let lo = ((v as u32 & 0xfff) as i32) << 20 >> 20;
    w.push(lui(rd, (v as u32).wrapping_sub(lo as u32) >> 12));
    w.push(addi(rd, rd, lo));
}

/// `passes` sweeps over the z words from BASE, 16 LDs per iteration (18 rows), then EBREAK.
fn program(z: u64, passes: u64) -> Vec<u32> {
    assert!(z.is_multiple_of(16) && z > 0 && passes > 0);
    let ld = |rd, off, rs1| iword(0x03, 3, off, rd, rs1);
    let mut w = Vec::new();
    li(&mut w, 11, BASE + 8 * z);
    li(&mut w, 12, passes);
    let outer = w.len() as i32;
    li(&mut w, 10, BASE);
    let inner = w.len() as i32;
    for j in 0..16 {
        w.push(ld(5 + j % 4, 8 * j as i32, 10));
    }
    w.push(addi(10, 10, 128));
    let here = w.len() as i32;
    w.push(bword(6, 4 * (inner - here), 10, 11)); // BLTU a0, a1, inner
    w.push(addi(12, 12, -1));
    let here = w.len() as i32;
    w.push(bword(1, 4 * (outer - here), 12, 0)); // BNE a2, zero, outer
    w.push(EBREAK);
    w
}

/// sum_t eq(r_t, t) fold_nu(w_t), parallel: the honest claim value of a word column.
fn word_claim(words: &[u64], point: &[K]) -> K {
    let (nu, r) = point.split_at(6);
    let eq_nu = binary_jolt::eq::eq_table(nu);
    let eq_t = binary_jolt::eq::eq_table_par(r);
    words
        .par_iter()
        .zip(eq_t.par_iter())
        .map(|(&w, &e)| e * (0..64).filter(|o| (w >> o) & 1 == 1).fold(zero(), |a, o| a + eq_nu[o]))
        .reduce(zero, |a, b| a + b)
}

fn env_list(name: &str, default: &str) -> Vec<u64> {
    std::env::var(name).unwrap_or_else(|_| default.into()).split(',').map(|s| s.trim().parse().unwrap()).collect()
}

fn env_one(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| s.trim().parse().unwrap())
}

#[test]
#[ignore]
fn bench_zero_cells() {
    let l = env_one("ZERO_CELLS_L").unwrap_or(20) as u32;
    let passes = env_one("ZERO_CELLS_PASSES").unwrap_or(1);
    let reps = env_one("ZERO_CELLS_REPS").unwrap_or(1);
    let mut circuit = Circuit::ram20();
    if l != 20 {
        circuit.segments.insert(roles::RAMADDR.to_string(), (0..l as usize).collect());
    }
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let (public, private) = (ram::public_memory(&init), ram::private_window(&init));
    for z in env_list("ZERO_CELLS", "10000") {
        let z = z.div_ceil(16) * 16;
        assert!(BASE + 8 * z <= 8 << l, "Z = {z} does not fit 2^{l} words");
        let words = program(z, passes);
        // 4 rows of prologue, then per pass 2 + 18 z / 16 + 2 rows, then EBREAK and one halted row.
        let rows = 4 + passes * (4 + 18 * z / 16) + 2;
        let n = env_one("ZERO_CELLS_N").unwrap_or(rows.next_power_of_two().trailing_zeros() as u64) as usize;
        let t = 1usize << n;
        let rom = Rom::rv64imc(&words).unwrap();
        let trace = exec::run_with(&rom, t, &init, Config { log_ram_words: l, ..Config::default() }).expect("satisfiable");
        assert!(trace.cycles.last().unwrap().halt(), "the run halts before T = 2^{n}");
        // Census: the distinct words read that are zero at the start and never written.
        let mut read = vec![0u64; 1 << (l - 6)];
        let mut written = read.clone();
        for c in &trace.cycles {
            let a = c.ramaddr as usize;
            read[a / 64] |= 1 << (a % 64);
            written[a / 64] |= ((c.inc_ram != 0) as u64) << (a % 64);
        }
        for &(k, v) in init.memory.iter() {
            written[k as usize / 64] |= ((v != 0) as u64) << (k % 64);
        }
        let zero_cells: u32 = read.iter().zip(&written).map(|(r, w)| (r & !w).count_ones()).sum();
        let executed = trace.cycles.iter().position(|c| c.halt()).unwrap_or(t);
        let ramrv: Vec<u64> = trace.cycles.iter().map(|c| c.ramrv).collect();
        let columns = TraceColumns::new(&trace.cycles);
        drop(trace);
        let mut rng = TestRng(z ^ 0x5A5A);
        let claims: Vec<Claim> = (0..2)
            .map(|_| {
                let point = rng.ks(6 + n);
                Claim { poly: Poly::Virtual(Segment::RamRv), value: word_claim(&ramrv, &point), point }
            })
            .collect();
        for rep in 0..reps {
            let t0 = Instant::now();
            let mut p = jt::prover(b"zero-cells");
            let out = ram::prove(&mut p, &circuit, &columns, &public, &private, &claims).unwrap();
            let prove = t0.elapsed().as_secs_f64();
            let narg = p.narg().to_vec();
            let t1 = Instant::now();
            let mut v = jt::verifier(b"zero-cells", &narg);
            let vout = ram::verify(&mut v, &circuit, &public, &claims).unwrap();
            v.finish().unwrap();
            let verify = t1.elapsed().as_secs_f64();
            assert_eq!(out, vout);
            use sha2::Digest;
            let digest: String = sha2::Sha256::digest(&narg).iter().map(|b| format!("{b:02x}")).collect();
            println!(
                "zero-cells L={l} n={n} Z={z} passes={passes} zero_cells={zero_cells} executed={executed} rep={rep} prove={prove:.4}s verify={:.2}ms bytes={} sha256={digest}",
                verify * 1e3,
                narg.len()
            );
        }
    }
}
