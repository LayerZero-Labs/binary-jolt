//! fpcheck micro-benchmark: prove and verify the fp128 zerocheck (plus the combination site) on
//! 2^log_n M rows, on the jolt-transcript Keccak transcript.
//!
//! Usage: fpcheck_bench <instance> <log_n> [reps]   (threads: RAYON_NUM_THREADS)
//! Instances:
//! - `a`: design A (a·b = lo + 2^64 hi, parity) on random 64-bit products;
//! - `micro`: single-thread F_p kernel throughput (ns per multiply, per unreduced fmadd), log_n = log2 ops.
//!
//! Prints one `fpcheck_bench ...` line with the prover and verifier times (every rep, min, median),
//! the proof bytes and digest, and the peak RSS. BINARY_JOLT_TIMING=1 prints the prover's spans.
use binary_jolt::fpcheck::design_a::{DesignA, Words};
use binary_jolt::fpcheck::{self, combine_prove, combine_verify, prove, verify, System};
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

struct Report {
    prove_ms: Vec<f64>,
    verify_ms: Vec<f64>,
    bytes: usize,
    digest: String,
}

fn bench<S: System>(sys: &S, w: &S::Witness<'_>, reps: usize) -> Report {
    let log_n = sys.log_len(w);
    let statement = b"fpcheck-bench";
    let mut r = Report { prove_ms: Vec::new(), verify_ms: Vec::new(), bytes: 0, digest: String::new() };
    // One untimed warm-up proof (page faults of the first tables, rayon pool start).
    for rep in 0..=reps {
        let mut p = jt::prover(statement);
        let t = Instant::now();
        let claims = prove(&mut p, sys, w).expect("prove");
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
    println!(
        "fpcheck_bench instance=micro log_ops={log_ops} mul_ns={mul_ns:.3} fmadd_ns={fmadd_ns:.3} check={}",
        sum.to_canonical_u128() & 0xffff
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("micro") {
        micro(args.get(2).map_or(26, |s| s.parse().expect("log2 ops")));
        return;
    }
    let usage = "usage: fpcheck_bench <a|micro> <log_n> [reps]";
    let inst = args.get(1).expect(usage).clone();
    assert_eq!(inst, "a", "{usage}");
    let log_n: usize = args.get(2).expect(usage).parse().expect(usage);
    let reps: usize = args.get(3).map_or(5, |s| s.parse().expect(usage));
    let n = 1usize << log_n;
    let t = Instant::now();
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
    let w = Words { a: &a, b: &b, lo: &lo, hi: &hi };
    eprintln!("witness {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let report = bench(&sys, &w, reps);
    let (inputs, degree) = (sys.inputs().len(), sys.degree());
    let (pmin, pmed) = stats(&report.prove_ms);
    let (vmin, vmed) = stats(&report.verify_ms);
    let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(",");
    println!(
        "fpcheck_bench instance={inst} log_n={log_n} n={n} inputs={inputs} degree={degree} threads={} reps={reps} prove_ms_min={pmin:.2} prove_ms_median={pmed:.2} prove_ms=[{}] verify_ms_min={vmin:.3} verify_ms_median={vmed:.3} verify_ms=[{}] proof_bytes={} proof_sha256={}.. peak_rss_gb={:.3} rss_gb={:.3} ns_per_row={:.2} label={}",
        rayon::current_num_threads(),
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
