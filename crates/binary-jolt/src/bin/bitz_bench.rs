//! BitZ core microbenchmark: prove and verify a random fp128 linear claim on 2^log_bits random bits
//! (2^t rows × 2^(log_bits − t) columns) on the jolt-transcript Keccak transcript.
//!
//! Usage: bitz_bench <log_bits> <t> <r1|m2> [reps] [mat_log]   (threads: RAYON_NUM_THREADS)
//! Prints one `bitz_bench ...` line per timed rep (after one untimed warm-up) with the phase split:
//! fold (integer folds), grind (Round 1's proof of work), images (fixed-base exponentiations), gkr (all
//! layers; parts: tables, forward levels, stored layers, layers 5–4, layers 3..0), reduce (post-GKR sumcheck),
//! prove total, verify, proof bytes, the proof's SHA-256 and peak RSS; then a `bitz_bench_summary` line with medians.
//! The gate quantity "GKR plus folds" is fold + images + gkr.
//! `bitz_bench keccak <millions>` times Keccak-f[1600] (scalar and AVX-512 eight-way), for the multi-way PoW request.
//! `bitz_bench grind <bits> <samples>` times the parallel proof-of-work search on distinct transcripts and prints
//! the per-hash cost and the expected time at that difficulty (one proof's search time is a single geometric draw).
//! `bitz_bench rowside <t> [reps]` times the verifier's work on 2^t rows of an M-stage claim, the earlier code against
//! the current one, on one thread and on all of them.
//! BITZ_VERIFY_THREADS (a comma list, e.g. `1,16`) verifies each proof once more per listed thread count, in a pool
//! of its own (`verify_ms_<n>`).
use binary_jolt::bitz::{self, arith::Mont, fold, keccak, words, BitMatrix, LinearClaim, Method, Params};
use binary_jolt::protocol::{jt, one, K};
use rayon::prelude::*;
use std::time::Instant;

fn peak_rss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let ru_bytes = if cfg!(target_os = "macos") { ru.ru_maxrss as u64 } else { ru.ru_maxrss as u64 * 1024 };
    // With the measurement hooks on (BINARY_JOLT_MEASURE), ru_maxrss understates the peak (the hooks reset the
    // kernel's high-water mark at every scope boundary): take theirs (review F2, I1-20).
    binary_jolt::measure::process_peak(ru_bytes)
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
    let kernel = format!("{:?}", bitz::grind::Kernel::detect());
    let runs = bitz::grind::calibrate(bits, samples, oracle);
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

/// The earlier row-side code (main before the t rule), the reference of `rowside`: g^e with 8-bit windows multiplied
/// in a chain.
struct OldComb(Vec<K>);

impl OldComb {
    fn new(g: K) -> Self {
        let mut t = vec![one(); 16 * 256];
        let mut base = g;
        for i in 0..16 {
            for d in 1..256 {
                t[i * 256 + d] = t[i * 256 + d - 1] * base;
            }
            base = t[i * 256 + 255] * base;
        }
        OldComb(t)
    }

    fn pow(&self, e: u128) -> K {
        let mut acc = one();
        let mut first = true;
        for i in 0..16 {
            let d = ((e >> (8 * i)) & 0xff) as usize;
            if d != 0 {
                let x = self.0[i * 256 + d];
                acc = if first { x } else { acc * x };
                first = false;
            }
        }
        acc
    }
}

/// The earlier claim rows: two Montgomery products and two remainders per row (`Mont::mul`).
fn old_bit_claim_rows(m: &Mont, el: &[u128], weights: &[[u128; 64]]) -> Vec<u128> {
    let nw = weights.len();
    (0..64 * nw * el.len())
        .into_par_iter()
        .with_min_len(1 << 10)
        .map(|b| {
            let (f, w, j) = (b % 64, (b / 64) % nw, b / (64 * nw));
            m.mul(weights[w][f], el[j])
        })
        .collect()
}

/// `bitz_bench rowside <t> [reps]`: the verifier's row side of one M-stage BitZ (Round 1) at 2^t rows: the claim rows
/// (`words::bit_claim`), the exponents mod q′, the row images and w̃(β); earlier code (stored exponents and images,
/// 8-bit comb chain, `%`, `Mont::mul`) against the current (`bit_claim`, then the images computed inside
/// `reduce::image_sum`). Asserts that both give the same rows and the same w̃(β).
fn rowside_mode(t: usize, reps: usize) {
    use binary_jolt::bitz::{arith::FP128, prime, reduce};
    let m = Mont::new(FP128);
    let s = 13;
    let mut st = 0x2545_f491_4f6c_dd1du64 ^ t as u64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut wide = || ((next() as u128) << 64 | next() as u128) % FP128;
    let r: Vec<u128> = (0..t - 8 + s).map(|_| wide()).collect();
    let weights: Vec<[u128; 64]> = (0..4).map(|_| std::array::from_fn(|_| wide())).collect();
    let r1 = prime::round1_params(t, t + s, 128);
    let qp = prime::sample_prime(wide() ^ 0x5eed, r1.a, r1.b).expect("prime").q;
    let k = |x: u128| K::from_raw(x);
    let alpha: Vec<K> = (0..t).map(|_| k(wide())).collect();
    let beta: Vec<K> = (0..t).map(|_| k(wide())).collect();
    let old_comb = OldComb::new(binary_jolt::intmul::field::generator());
    let all = rayon::current_num_threads();
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let _ = bitz::expo::Comb::generator();
            for rep in 0..=reps {
                let t0 = Instant::now();
                let el = words::eq_table_p(&m, &r[..t - 8]);
                let old_rows = old_bit_claim_rows(&m, &el, &weights);
                let claim_old = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let exps: Vec<u128> = old_rows.iter().map(|&x| x % qp).collect();
                let mod_old = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let im: Vec<K> = exps.par_iter().with_min_len(1 << 10).map(|&e| old_comb.pow(e)).collect();
                let pow_old = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let (ea, eb) = (binary_jolt::eq::eq_table_par(&alpha), binary_jolt::eq::eq_table_par(&beta));
                let wv_old = (0..1usize << t)
                    .into_par_iter()
                    .with_min_len(1 << 10)
                    .map(|b| ea[b] * eb[b] * (one() * (im[b] + one())))
                    .reduce(|| K::from_raw(0), |a, b| a + b);
                let sum_old = t0.elapsed().as_secs_f64();
                drop((exps, im, ea, eb));
                let t0 = Instant::now();
                let claim = words::bit_claim(&m, &r, &weights, 0, t);
                let claim_new = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let wv_new = reduce::image_sum(&alpha, &beta, &[one()], &bitz::LazyImages::round1(&claim.rows, qp));
                let img_new = t0.elapsed().as_secs_f64();
                assert!(claim.rows == old_rows, "claim rows differ");
                assert_eq!(wv_new, wv_old, "w(beta) differs");
                if rep == 0 {
                    continue;
                }
                let ms = |x: f64| x * 1e3;
                let ns = |x: f64| x * 1e9 / (1u64 << t) as f64;
                let (old, new) = (claim_old + mod_old + pow_old + sum_old, claim_new + img_new);
                println!(
                    "bitz_rowside t={t} q_bits={} threads={threads} rep={rep} old_ms={:.1} [rows={:.1} mod={:.1} images={:.1} sum={:.1}] new_ms={:.1} [rows={:.1} images_sum={:.1}] old_ns_row={:.1} new_ns_row={:.1} speedup={:.2}",
                    128 - qp.leading_zeros(),
                    ms(old),
                    ms(claim_old),
                    ms(mod_old),
                    ms(pow_old),
                    ms(sum_old),
                    ms(new),
                    ms(claim_new),
                    ms(img_new),
                    ns(old),
                    ns(new),
                    old / new
                );
            }
        });
    }
}

/// BITZ_VERIFY_THREADS: the thread counts to verify again with.
fn verify_threads() -> Vec<usize> {
    std::env::var("BITZ_VERIFY_THREADS").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()
}

fn main() {
    let arg = |i: usize| std::env::args().nth(i);
    if arg(1).as_deref() == Some("rowside") {
        rowside_mode(arg(2).map(|s| s.parse().unwrap()).unwrap_or(20), arg(3).map(|s| s.parse().unwrap()).unwrap_or(2));
        return;
    }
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
    let method = match arg(3).as_deref() {
        Some("m2") => Method::Method2,
        _ => Method::Round1,
    };
    let reps: usize = arg(4).map(|s| s.parse().unwrap()).unwrap_or(3);
    let s = log_bits - t;
    let mut p = Params::new(t, s, method);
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
    let words: Vec<u64> = (0..(1usize << log_bits) / 64).map(|_| next()).collect();
    let bits = BitMatrix::from_words(t, s, words);
    let mut wide = || (((next() as u128) << 64) | next() as u128) % p.q;
    let rows: Vec<u128> = (0..1usize << t).map(|_| wide()).collect();
    let cols: Vec<u128> = (0..1usize << s).map(|_| wide()).collect();
    let target = fold::mu_prime(&cols, &fold::exact_folds(&bits, &rows)).rem(&Mont::new(p.q));
    let claim = LinearClaim { rows, cols, target };
    let statement = format!("bitz-bench {log_bits} {t} {method:?} {}", p.mat_log);
    let threads = rayon::current_num_threads();
    let mname = if method == Method::Round1 { "r1" } else { "m2" };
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
            "bitz_bench log_bits={log_bits} t={t} s={s} method={mname} mat_log={} threads={threads} rep={rep} total_ms={:.1} fold_ms={:.1} grind_ms={:.1} images_ms={:.1} gkr_ms={:.1} [tables={:.1} forward={:.1} upper={:.1} l45={:.1} l3={:.1} l2={:.1} l1={:.1} l0={:.1}] reduce_ms={:.1} gate_ms={:.1} verify_ms={:.1}{} proof_bytes={} proof_sha256={} grind_bits={} peak_rss_gb={:.2}",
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
            if method == Method::Round1 { p.round1().grind_bits } else { 0 },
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
