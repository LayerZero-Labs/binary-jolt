//! BitZ core microbenchmark: prove and verify a random fp128 linear claim on 2^log_bits random bits
//! (2^t rows × 2^(log_bits − t) columns) on the jolt-transcript Keccak transcript.
//!
//! Usage: bitz_bench <log_bits> <t> [r1] [reps] [mat_log]   (threads: RAYON_NUM_THREADS)
//! Prints one `bitz_bench ...` line per timed rep (after one untimed warm-up) with the phase split:
//! fold (integer folds), grind (Round 1's proof of work), images (fixed-base exponentiations), gkr (all
//! layers; parts: tables, forward levels, stored layers, layers 5–4, layers 3..0), reduce (post-GKR sumcheck),
//! prove total, verify, proof bytes, the proof's SHA-256 and peak RSS; then a `bitz_bench_summary` line with medians.
//! The gate quantity "GKR plus folds" is fold + images + gkr.
//! `bitz_bench keccak <millions>` times Keccak-f[1600] (scalar and AVX-512 eight-way), for the multi-way PoW request,
//! and the proof-of-work scan of every kernel of the host (`pow::Kernel::available`) in thread CPU ns per candidate.
//! `bitz_bench grind <bits> <samples>` times the parallel proof-of-work search on distinct transcripts and prints
//! the per-hash cost and the expected time at that difficulty (one proof's search time is a single geometric draw).
//! BITZ_BENCH_LIVE=<fraction> zeroes the columns from that fraction of 2^s on (padding columns, as in the M stage).
//! BITZ_VERIFY_THREADS (a comma list, e.g. `1,16`) verifies each proof once more per listed thread count, in a pool
//! of its own (`verify_ms_<n>`).
use magnetar::subprotocols::bitz::{self, arith::Mont, fold, BitMatrix, LinearClaim, Params, Q};
use magnetar::pow::{self, keccak};
use magnetar::protocol::jt;
use std::time::Instant;

fn peak_rss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let ru_bytes = if cfg!(target_os = "macos") { ru.ru_maxrss as u64 } else { ru.ru_maxrss as u64 * 1024 };
    // With the measurement hooks on (MAGNETAR_MEASURE), ru_maxrss understates the peak (the hooks reset the
    // kernel's high-water mark at every scope boundary): take theirs.
    magnetar::runtime::measure::process_peak(ru_bytes)
}

/// The proof's SHA-256 in hex (the byte-identity check of prover-only changes).
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

/// `bitz_bench grind <bits> <samples> [oracle]`: the proof-of-work search on distinct transcripts, the fast
/// multi-way search (default) or the transcript-oracle scan on every thread.
fn grind_mode(bits: u32, samples: usize, oracle: bool) {
    let threads = rayon::current_num_threads();
    let kind = if oracle { "oracle" } else { "fast" };
    let kernel = format!("{:?}", pow::Kernel::detect());
    let runs = pow::calibrate(bits, samples, oracle);
    let (hashes, secs): (f64, f64) = runs.iter().fold((0.0, 0.0), |(h, s), &(n, t)| (h + n as f64 + 1.0, s + t));
    let per_hash = secs / hashes;
    for (i, (n, t)) in runs.iter().enumerate() {
        println!("bitz_grind search={kind} kernel={kernel} bits={bits} threads={threads} sample={i} nonce={n} ms={:.2}", t * 1e3);
    }
    let mut ms: Vec<f64> = runs.iter().map(|r| r.1 * 1e3).collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "bitz_grind_summary search={kind} kernel={kernel} bits={bits} threads={threads} samples={samples} ns_per_hash={:.3} expected_ms={:.2} median_ms={:.2} mean_ms={:.2}",
        per_hash * 1e9,
        per_hash * (1u64 << bits) as f64 * 1e3,
        ms[ms.len() / 2],
        ms.iter().sum::<f64>() / ms.len() as f64
    );
}

/// `bitz_bench keccak <millions>`: Keccak-f[1600] permutations per second on all threads, scalar and (with
/// AVX-512) eight lanes per ZMM register; the PoW cost per hash is about one permutation.
fn keccak_mode(millions: usize) {
    use rayon::prelude::*;
    use sha3::Digest;
    let _ = sha3::Sha3_256::digest(b"");
    let threads = rayon::current_num_threads();
    let n = millions * 1_000_000;
    let per = n / threads;
    let t0 = Instant::now();
    let x: u64 = (0..threads)
        .into_par_iter()
        .map(|i| {
            let mut st = [i as u64; 25];
            for _ in 0..per {
                keccak::f1600(&mut st);
            }
            st[0]
        })
        .reduce(|| 0, |a, b| a ^ b);
    let scalar = t0.elapsed().as_secs_f64() / (per * threads) as f64;
    println!("bitz_keccak scalar threads={threads} ns_per_perm={:.2} (checksum {x:x})", scalar * 1e9);
    // The proof-of-work scan of every kernel of this host (no hit at 57 bits within the range): candidates per second
    // on one thread and on all of them (wall clock), and the CPU nanoseconds per candidate on a thread (thread CPU
    // time: unaffected by other processes' load).
    let tr = pow::transcript(b"bitz-bench keccak", 1);
    let thread_cpu_ns = || {
        // SAFETY: clock_gettime fills the zeroed struct.
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        ts.tv_sec as f64 * 1e9 + ts.tv_nsec as f64
    };
    for kernel in pow::Kernel::available() {
        for th in [1usize, threads] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(th).build().unwrap();
            let per_thread = (n / threads) as u64;
            let t0 = Instant::now();
            let (hits, cpu): (usize, f64) = pool.install(|| {
                (0..th)
                    .into_par_iter()
                    .map(|i| {
                        let c0 = thread_cpu_ns();
                        let hit = pow::scan_range(&tr, kernel, 57, i as u64 * per_thread, (i as u64 + 1) * per_thread - 1).is_some() as usize;
                        (hit, thread_cpu_ns() - c0)
                    })
                    .reduce(|| (0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
            });
            let secs = t0.elapsed().as_secs_f64();
            let rate = (per_thread * th as u64) as f64 / secs;
            println!(
                "bitz_keccak scan kernel={kernel:?} threads={th} mperm_per_s={:.1} cpu_ns_per_perm={:.2} hits={hits}",
                rate / 1e6,
                cpu / (per_thread * th as u64) as f64
            );
        }
    }
    // The 8-way permutation (AVX-512F, detected at run time) agrees with the scalar one lane by lane.
    let base: [u64; 25] = std::array::from_fn(|j| 0x9e37_79b9u64.wrapping_mul(j as u64 + 1));
    let mut st = [base; 8];
    if keccak::permute_x8(&mut st, 1).is_none() {
        println!("bitz_keccak avx512x8 unavailable (no AVX-512F)");
        return;
    }
    let mut sc = base;
    keccak::f1600(&mut sc);
    assert!(st.iter().all(|s| *s == sc), "8-way Keccak");
    let t0 = Instant::now();
    let per8 = per / 8;
    let x: u64 = (0..threads)
        .into_par_iter()
        .map(|i| {
            let mut st: [[u64; 25]; 8] = std::array::from_fn(|_| std::array::from_fn(|j| (i * 25 + j) as u64));
            keccak::permute_x8(&mut st, per8).expect("AVX-512F");
            // Lane 0 of an 8-way run equals the scalar permutation of the same state.
            st[0][0]
        })
        .reduce(|| 0, |a, b| a ^ b);
    let wide = t0.elapsed().as_secs_f64() / (per8 * 8 * threads) as f64;
    println!("bitz_keccak avx512x8 threads={threads} ns_per_perm={:.2} (checksum {x:x})", wide * 1e9);
}

/// BITZ_VERIFY_THREADS: the thread counts to verify again with.
fn verify_threads() -> Vec<usize> {
    std::env::var("BITZ_VERIFY_THREADS").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()
}

fn main() {
    let arg = |i: usize| std::env::args().nth(i);
    if arg(1).as_deref() == Some("keccak") {
        keccak_mode(arg(2).map(|s| s.parse().unwrap()).unwrap_or(64));
        return;
    }
    if arg(1).as_deref() == Some("grind") {
        grind_mode(arg(2).map(|s| s.parse().unwrap()).unwrap_or(23), arg(3).map(|s| s.parse().unwrap()).unwrap_or(16), arg(4).as_deref() == Some("oracle"));
        return;
    }
    let log_bits: usize = arg(1).map(|s| s.parse().unwrap()).unwrap_or(24);
    let t: usize = arg(2).map(|s| s.parse().unwrap()).unwrap_or(14);
    assert!(arg(3).is_none_or(|m| m == "r1"), "only Round 1 (r1) is implemented");
    let reps: usize = arg(4).map(|s| s.parse().unwrap()).unwrap_or(3);
    let s = log_bits - t;
    let mut p = Params::new(t, s);
    if let Some(m) = arg(5) {
        p.mat_log = m.parse().unwrap();
    }
    // Deterministic random bits (density 1/2) and weights.
    let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ ((log_bits as u64) << 8) ^ t as u64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    // BITZ_BENCH_LIVE=<fraction>: the columns from that fraction of 2^s on are zero (a short matrix's padding, as in
    // the M stage: 80% live in the 80%-MUL run).
    let live = std::env::var("BITZ_BENCH_LIVE").ok().and_then(|v| v.parse::<f64>().ok()).map_or(1usize << s, |f| ((f * (1u64 << s) as f64).round() as usize).min(1 << s));
    let words: Vec<u64> = (0..(1usize << log_bits) / 64).map(|i| if i % (1 << s) < live { next() } else { 0 }).collect();
    let bits = BitMatrix::from_words(t, s, words);
    let mut wide = || (((next() as u128) << 64) | next() as u128) % Q;
    let rows: Vec<u128> = (0..1usize << t).map(|_| wide()).collect();
    let cols: Vec<u128> = (0..1usize << s).map(|_| wide()).collect();
    let target = fold::mu_prime(&cols, &fold::exact_folds(&bits, &rows)).rem(&Mont::new(Q));
    let claim = LinearClaim { rows, cols, target };
    let statement = format!("bitz-bench {log_bits} {t} Round1 {}", p.mat_log);
    let threads = rayon::current_num_threads();
    let mname = "r1";
    let (mut gate, mut totals, mut grinds, mut verifies) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for rep in 0..=reps {
        let mut tr = jt::prover(statement.as_bytes());
        let t0 = Instant::now();
        let (out, tm) = bitz::prove(&mut tr, &p, &claim, &bits).expect("proof");
        let total = t0.elapsed().as_secs_f64();
        let narg = tr.narg().to_vec();
        let t0 = Instant::now();
        let mut v = jt::verifier(statement.as_bytes(), &narg);
        let got = bitz::verify(&mut v, &p, &claim).expect("verifies");
        v.finish().expect("no trailing bytes");
        let vt = t0.elapsed().as_secs_f64();
        assert_eq!(got, out);
        if rep == 0 {
            continue;
        }
        let extra: Vec<String> = verify_threads()
            .into_iter()
            .map(|n| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
                let t0 = Instant::now();
                pool.install(|| {
                    let mut v = jt::verifier(statement.as_bytes(), &narg);
                    assert_eq!(bitz::verify(&mut v, &p, &claim).expect("verifies"), out);
                });
                format!(" verify_ms_{n}={:.1}", t0.elapsed().as_secs_f64() * 1e3)
            })
            .collect();
        let g = &tm.gkr_parts;
        let ms = |x: f64| x * 1e3;
        println!(
            "bitz_bench log_bits={log_bits} t={t} s={s} live={live} method={mname} mat_log={} threads={threads} rep={rep} total_ms={:.1} fold_ms={:.1} grind_ms={:.1} images_ms={:.1} gkr_ms={:.1} [tables={:.1} forward={:.1} upper={:.1} l45={:.1} l3={:.1} l2={:.1} l1={:.1} l0={:.1}] reduce_ms={:.1} gate_ms={:.1} verify_ms={:.1}{} proof_bytes={} proof_sha256={} grind_bits={} peak_rss_gb={:.2}",
            p.mat_log,
            ms(total),
            ms(tm.fold),
            ms(tm.grind),
            ms(tm.images),
            ms(tm.gkr),
            ms(g.tables),
            ms(g.forward),
            ms(g.upper),
            ms(g.level45),
            ms(g.low[3]),
            ms(g.low[2]),
            ms(g.low[1]),
            ms(g.low[0]),
            ms(tm.reduce),
            ms(tm.fold + tm.images + tm.gkr),
            ms(vt),
            extra.concat(),
            narg.len(),
            sha256_hex(&narg),
            p.round1().grind_bits,
            peak_rss_bytes() as f64 / 1e9
        );
        gate.push(ms(tm.fold + tm.images + tm.gkr));
        totals.push(ms(total));
        grinds.push(ms(tm.grind));
        verifies.push(ms(vt));
    }
    println!(
        "bitz_bench_summary log_bits={log_bits} t={t} method={mname} reps={reps} gate_med_ms={:.1} total_med_ms={:.1} grind_med_ms={:.1} verify_med_ms={:.1}",
        median(&gate),
        median(&totals),
        median(&grinds),
        median(&verifies)
    );
}
