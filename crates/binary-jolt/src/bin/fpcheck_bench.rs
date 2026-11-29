//! fpcheck micro-benchmark: prove and verify the fp128 zerocheck (plus the combination site) on
//! 2^log_n M rows, on the jolt-transcript Keccak transcript.
//!
//! Usage: fpcheck_bench <instance> <log_n> [reps] [--small-rounds s]   (threads: RAYON_NUM_THREADS)
//! Instances:
//! - `a`: design A (a·b = lo + 2^64 hi, parity) on random 64-bit products;
//! - `bmul`: design B for {MUL, MULHU} on the bignum pattern (MUL, MULHU pairs on one operand pair);
//! - `bfull-bignum`: design B, full RV64M set, on the same bignum stream;
//! - `bfull-mix`: design B, full set, on a uniform mix of the 13 ops (edge operands included) with
//!   1/16 padding rows: the worst case for the guard masks;
//! - `bdiv`: design B for {DIV, DIVU, REM, REMU} on a stream of those four ops (divrem-like).
//!
//! - `micro`: single-thread F_p kernel throughput (ns per multiply, per unreduced fmadd), log_n = log2 ops.
//!
//! Prints one `fpcheck_bench ...` line with the prover and verifier times (every rep, min, median),
//! the proof bytes and digest, and the peak RSS. BINARY_JOLT_TIMING=1 prints the prover's spans.
use binary_jolt::fpcheck::design_a::{DesignA, Words};
use binary_jolt::fpcheck::design_b::{honest_row, op, DesignB, MTable, Row, ALL_OPS, MUL_MULHU};
use binary_jolt::fpcheck::{self, combine_prove, combine_verify, prove_with, verify, Config, System};
use binary_jolt::protocol::jt;
use binary_jolt::timing::resident_bytes;
use rayon::prelude::*;
use sha2::Digest;
use std::time::Instant;

fn peak_rss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let ru_bytes = if cfg!(target_os = "macos") { ru.ru_maxrss as u64 } else { ru.ru_maxrss as u64 * 1024 };
    // With the measurement hooks on (BINARY_JOLT_MEASURE), ru_maxrss understates the peak (the hooks reset the
    // kernel's high-water mark at every scope boundary): take theirs (review F2, I1-20).
    binary_jolt::measure::process_peak(ru_bytes)
}

fn stats(v: &[f64]) -> (f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[0], s[s.len() / 2])
}

/// Deterministic per-row randomness (splitmix64 of the row index and a stream id).
fn mix(j: u64, stream: u64) -> u64 {
    let mut z = j.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ stream.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const EDGES: [u64; 10] = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, (1 << 63) - 1, 1 << 63, u64::MAX - 1, u64::MAX, 7];

fn table(rows: usize, f: impl Fn(usize) -> Row + Sync + Send) -> MTable {
    let rows: Vec<Row> = (0..rows).into_par_iter().map(f).collect();
    MTable::from_rows(&rows)
}

/// The bignum pattern: rows 2i and 2i+1 are MUL and MULHU on one random operand pair.
fn bignum_table(n: usize) -> MTable {
    table(n, |j| {
        let (x, y) = (mix((j / 2) as u64, 1), mix((j / 2) as u64, 2));
        honest_row(Some(if j % 2 == 0 { op::MUL } else { op::MULHU }), x, y)
    })
}

fn div_table(n: usize) -> MTable {
    table(n, |j| {
        let o = [op::DIV, op::DIVU, op::REM, op::REMU][j % 4];
        let (x, y) = (mix(j as u64, 6), mix(j as u64, 7) >> (mix(j as u64, 8) % 64));
        honest_row(Some(o), x, if j % 61 == 0 { 0 } else { y })
    })
}

fn mixed_table(n: usize) -> MTable {
    table(n, |j| {
        let s = mix(j as u64, 3);
        let o = (s % 17) as u32;
        let operand = |k: u64| {
            let v = mix(j as u64, k);
            if v.is_multiple_of(8) {
                EDGES[(v >> 8) as usize % EDGES.len()]
            } else {
                v
            }
        };
        honest_row((o < op::COUNT).then_some(o), operand(4), operand(5))
    })
}

struct Report {
    prove_ms: Vec<f64>,
    verify_ms: Vec<f64>,
    bytes: usize,
    digest: String,
}

fn bench<S: System>(sys: &S, w: &S::Witness<'_>, reps: usize, cfg: Config) -> Report {
    let log_n = sys.log_len(w);
    let statement = b"fpcheck-bench";
    let mut r = Report { prove_ms: Vec::new(), verify_ms: Vec::new(), bytes: 0, digest: String::new() };
    // One untimed warm-up proof (page faults of the first tables, rayon pool start).
    for rep in 0..=reps {
        let mut p = jt::prover(statement);
        let t = Instant::now();
        let claims = prove_with(&mut p, sys, w, cfg).expect("prove");
        let bc = combine_prove(&mut p, sys, &claims);
        let tp = t.elapsed().as_secs_f64() * 1e3;
        let narg = p.narg().to_vec();
        let t = Instant::now();
        let mut v = jt::verifier(statement, &narg);
        let vc = verify(&mut v, sys, log_n).expect("verify");
        let vbc = combine_verify(&mut v, sys, &vc).expect("combine");
        v.finish().expect("eof");
        let tv = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(vc, claims);
        assert_eq!(vbc, bc);
        r.bytes = narg.len();
        r.digest = sha2::Sha256::digest(&narg).iter().take(8).map(|b| format!("{b:02x}")).collect();
        if rep > 0 {
            r.prove_ms.push(tp);
            r.verify_ms.push(tv);
        }
    }
    r
}

/// Single-thread throughput of the field kernels: 8 independent multiply chains, and an unreduced
/// multiply-accumulate stream.
fn micro(log_ops: usize) {
    use binary_jolt::fpcheck::field::{fp_u, Acc, Fp};
    let ops = 1usize << log_ops;
    let seed: Vec<Fp> = (0..16u64).map(|i| fp_u((mix(i, 7) as u128) << 64 | mix(i, 8) as u128)).collect();
    let mut x: [Fp; 8] = std::array::from_fn(|i| seed[i]);
    let y: [Fp; 8] = std::array::from_fn(|i| seed[8 + i]);
    let t = Instant::now();
    for _ in 0..ops / 8 {
        for i in 0..8 {
            x[i] = std::hint::black_box(x[i] * y[i]);
        }
    }
    let mul_ns = t.elapsed().as_secs_f64() * 1e9 / ops as f64;
    let mut acc = [Acc::default(); 4];
    let t = Instant::now();
    for k in 0..ops / 8 {
        for i in 0..8 {
            acc[i & 3].fmadd(x[i], std::hint::black_box(y[(i + k) & 7]));
        }
    }
    let fmadd_ns = t.elapsed().as_secs_f64() * 1e9 / ops as f64;
    let sum = acc.iter().fold(x[0], |s, a| s + a.reduce());
    // Lanes: 8 independent chains of 8-lane products (ns per lane product), lane additions, and
    // the conversion of 8 scalars into lanes and back.
    use binary_jolt::fpcheck::lanes::{Lanes8, NativeF8};
    let pack = |v: &[Fp; 8]| <NativeF8 as Lanes8>::from_fps(v);
    use binary_jolt::fpcheck::Arith;
    let mut lx: [NativeF8; 8] = std::array::from_fn(|i| pack(&std::array::from_fn(|j| seed[(i + j) % 16])));
    let ly: [NativeF8; 8] = std::array::from_fn(|i| NativeF8::splat(seed[i]));
    let t = Instant::now();
    for _ in 0..ops / 64 {
        for i in 0..8 {
            lx[i] = std::hint::black_box(lx[i] * ly[i]);
        }
    }
    let lane_mul_ns = t.elapsed().as_secs_f64() * 1e9 / (ops / 64 * 64) as f64;
    let t = Instant::now();
    for _ in 0..ops / 64 {
        for i in 0..8 {
            lx[i] = std::hint::black_box(lx[i] + ly[i]);
        }
    }
    let lane_add_ns = t.elapsed().as_secs_f64() * 1e9 / (ops / 64 * 64) as f64;
    let mut buf: [Fp; 8] = std::array::from_fn(|i| seed[i]);
    let t = Instant::now();
    for k in 0..ops / 64 {
        buf[k & 7] = seed[k & 15];
        let v = std::hint::black_box(pack(std::hint::black_box(&buf)));
        let _ = std::hint::black_box(v);
    }
    let pack_ns = t.elapsed().as_secs_f64() * 1e9 / (ops / 64) as f64;
    println!(
        "fpcheck_bench instance=micro log_ops={log_ops} mul_ns={mul_ns:.3} fmadd_ns={fmadd_ns:.3} lane_mul_ns={lane_mul_ns:.3} lane_add_ns={lane_add_ns:.3} pack8_ns={pack_ns:.2} lanes={} check={}",
        binary_jolt::fpcheck::lanes::enabled(),
        sum.to_canonical_u128() & 0xffff
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("micro") {
        micro(args.get(2).map_or(26, |s| s.parse().expect("log2 ops")));
        return;
    }
    let usage = "usage: fpcheck_bench <a|bmul|bdiv|bfull-bignum|bfull-mix|micro> <log_n> [reps] [--small-rounds s]";
    let inst = args.get(1).expect(usage).clone();
    let log_n: usize = args.get(2).expect(usage).parse().expect(usage);
    let reps: usize = args.get(3).filter(|a| !a.starts_with("--")).map_or(5, |s| s.parse().expect(usage));
    let small = args.iter().position(|a| a == "--small-rounds").map(|i| args[i + 1].parse::<usize>().expect(usage));
    let n = 1usize << log_n;
    let t = Instant::now();
    let (report, cfg, inputs, degree) = match inst.as_str() {
        "a" => {
            let a: Vec<u64> = (0..n).into_par_iter().map(|j| mix(j as u64, 1)).collect();
            let b: Vec<u64> = (0..n).into_par_iter().map(|j| mix(j as u64, 2)).collect();
            let (lo, hi): (Vec<u64>, Vec<u64>) = a
                .par_iter()
                .zip(&b)
                .map(|(&x, &y)| {
                    let p = x as u128 * y as u128;
                    (p as u64, (p >> 64) as u64)
                })
                .unzip();
            let sys = DesignA::new();
            let cfg = small.map_or(Config::for_inputs(sys.inputs().len()), |s| Config { small_rounds: s });
            let w = Words { a: &a, b: &b, lo: &lo, hi: &hi };
            eprintln!("witness {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            (bench(&sys, &w, reps, cfg), cfg, sys.inputs().len(), sys.degree())
        }
        "bmul" | "bfull-bignum" | "bfull-mix" | "bdiv" => {
            let d64 = 1 << op::DIV | 1 << op::DIVU | 1 << op::REM | 1 << op::REMU;
            let ops = match inst.as_str() {
                "bmul" => MUL_MULHU,
                "bdiv" => d64,
                _ => ALL_OPS,
            };
            let tab = match inst.as_str() {
                "bfull-mix" => mixed_table(n),
                "bdiv" => div_table(n),
                _ => bignum_table(n),
            };
            let sys = DesignB::new(ops);
            let cfg = small.map_or(Config::for_inputs(sys.inputs().len()), |s| Config { small_rounds: s });
            eprintln!("witness {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            (bench(&sys, &tab.view(), reps, cfg), cfg, sys.inputs().len(), sys.degree())
        }
        _ => panic!("{usage}"),
    };
    let (pmin, pmed) = stats(&report.prove_ms);
    let (vmin, vmed) = stats(&report.verify_ms);
    let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(",");
    println!(
        "fpcheck_bench instance={inst} log_n={log_n} n={n} inputs={inputs} degree={degree} threads={} reps={reps} small_rounds={} prove_ms_min={pmin:.2} prove_ms_median={pmed:.2} prove_ms=[{}] verify_ms_min={vmin:.3} verify_ms_median={vmed:.3} verify_ms=[{}] proof_bytes={} proof_sha256={}.. peak_rss_gb={:.3} rss_gb={:.3} ns_per_row={:.2} label={}",
        rayon::current_num_threads(),
        cfg.small_rounds,
        fmt(&report.prove_ms),
        fmt(&report.verify_ms),
        report.bytes,
        report.digest,
        peak_rss_bytes() as f64 / 1e9,
        resident_bytes() as f64 / 1e9,
        pmin * 1e6 / n as f64,
        String::from_utf8_lossy(fpcheck::LABEL),
    );
}
