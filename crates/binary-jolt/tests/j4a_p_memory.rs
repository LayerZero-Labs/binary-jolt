//! J4a-p (jolt.md J6.5, J6.6 "prover"): the RAM Twist prover's peak memory through step 2 (read checking, then the
//! Val evaluation) at L = 24, 28 and 32, with no table of 2^L entries: M0 sparse, the replay on O(T) tables, the
//! Val evaluation's eq(r_k, .) factored. A synthetic trace of 2^n cycles touches a 2^L-word window across its whole
//! range: idle cycles (word 0), a stack at the top of the window (word 2^L - 1 included), a heap in the middle, a
//! program image with nonzero initial words near the bottom (M0) and scattered words. The proof verifies
//! (`ram::verify_bits`) and the claims are honest.
//!
//! Ignored (a benchmark). Environment: J4AP_L (default 24), J4AP_N (default 20), J4AP_SEED (default 1);
//! BINARY_JOLT_TWIST_TRACE=1 prints the prover's phases. Linux: the peak is VmHWM after resetting it at the prover's
//! start (/proc/self/clear_refs), so it covers the prover alone plus what is live at its start (the two trace
//! columns and M0's list); macOS: the process's ru_maxrss.
//!
//! cargo test --release --test j4a_p_memory -- --ignored --nocapture

use binary_jolt::exec::{Col, TraceColumns};
use binary_jolt::protocol::{jt, zero, Claim, Poly, Segment, TestRng, K};
use binary_jolt::twist::ram;
use rayon::prelude::*;
use std::time::Instant;

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().map_or(default, |s| s.trim().parse().unwrap())
}

/// (VmRSS, VmHWM) in bytes on Linux; (0, ru_maxrss) on macOS.
fn rss() -> (u64, u64) {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        let kb = |key: &str| s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)).map_or(0, |v| v.parse::<u64>().unwrap() * 1024);
        return (kb("VmRSS:"), kb("VmHWM:"));
    }
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: getrusage writes into the zeroed struct.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    (0, ru.ru_maxrss as u64)
}

/// Resets VmHWM to the current RSS (Linux >= 4.0); false elsewhere.
fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

fn gib(b: u64) -> String {
    format!("{:.3}", b as f64 / (1u64 << 30) as f64)
}

/// sum_t eq(r, t) fold_nu(w_t) with split eq tables (no table of T entries).
fn word_claim(words: &[u64], point: &[K]) -> K {
    let (nu, r) = point.split_at(6);
    let eq_nu = binary_jolt::eq::eq_table(nu);
    let s = r.len() / 2;
    let (lo, hi) = (binary_jolt::eq::eq_table(&r[..s]), binary_jolt::eq::eq_table(&r[s..]));
    let fold = |w: u64| (0..64).filter(|o| (w >> o) & 1 == 1).fold(zero(), |a, o| a + eq_nu[o]);
    words
        .par_chunks(1 << s)
        .zip(hi.par_iter())
        .map(|(ws, &h)| h * ws.iter().zip(&lo).fold(zero(), |a, (&w, &l)| if w == 0 { a } else { a + l * fold(w) }))
        .reduce(zero, |a, b| a + b)
}

#[test]
#[ignore]
fn bench_ram_memory() {
    let l = env("J4AP_L", 24) as usize;
    let n = env("J4AP_N", 20) as usize;
    let mut rng = TestRng(0x4a4a ^ env("J4AP_SEED", 1));
    assert!((20..=32).contains(&l) && n <= 30);
    let (t, top) = (1usize << n, (1u64 << l) - 1);
    // The image: 2^17 nonzero words from word 2^10 (clear of the private window, words 528..543).
    let (img, img_len) = (1u64 << 10, 1u64 << 17);
    let public: Vec<(u64, u64)> = (img..img + img_len).map(|k| (k, rng.next_u64() | 1)).collect();
    let private: [u64; 16] = std::array::from_fn(|i| if i % 2 == 0 { 0 } else { rng.next_u64() });
    // Accesses: 40% idle (word 0), 25% stack (2^16 words at the top, a moving pointer), 15% heap (2^20 words from
    // 2^(L-1)), 10% image, 10% anywhere in the window; a third of the accesses store.
    let mut sp = top;
    let (addr, inc): (Vec<u32>, Vec<u64>) = (0..t)
        .map(|_| {
            let a = match rng.next_u64() % 20 {
                0..=7 => return (0u32, 0u64),
                8..=12 => {
                    sp = (sp + (rng.next_u64() % 9)).saturating_sub(4).clamp(top - (1 << 16) + 1, top);
                    sp
                }
                13..=15 => (1u64 << (l - 1)) + rng.next_u64() % (1 << 20),
                16..=17 => img + rng.next_u64() % img_len,
                _ => rng.next_u64() & top,
            };
            (a as u32, if rng.next_u64().is_multiple_of(3) { rng.next_u64() } else { 0 })
        })
        .unzip();
    // The read values (word before each cycle), sequentially over a map: the honest claims' source.
    let mut mem: std::collections::HashMap<u32, u64> = public.iter().map(|&(k, v)| (k as u32, v)).collect();
    for (i, &v) in private.iter().enumerate() {
        mem.insert(528 + i as u32, v);
    }
    let ramrv: Vec<u64> = addr
        .iter()
        .zip(&inc)
        .map(|(&a, &x)| {
            let w = mem.entry(a).or_insert(0);
            let p = *w;
            *w ^= x;
            p
        })
        .collect();
    let distinct = mem.len();
    drop(mem);
    let inputs: Vec<Claim> = (0..2)
        .map(|_| {
            let point = rng.ks(6 + n);
            Claim { poly: Poly::Virtual(Segment::RamRv), value: word_claim(&ramrv, &point), point }
        })
        .collect();
    drop(ramrv);
    let mut columns = TraceColumns::default();
    columns.ramaddr = Col::new(addr);
    columns.inc_ram = inc;
    // TraceColumns::len reads inc_reg (zeroed pages, never touched).
    columns.inc_reg = vec![0; t];
    let bits: Vec<usize> = (0..l).collect();
    let (rss0, hwm0) = rss();
    let reset = reset_peak();
    let t0 = Instant::now();
    let mut p = jt::prover(b"j4a-p-memory");
    let out = ram::prove_bits(&mut p, bits.clone(), &columns, &public, &private, &inputs).unwrap();
    let prove = t0.elapsed().as_secs_f64();
    let (_, hwm) = rss();
    let narg = p.narg().to_vec();
    let t1 = Instant::now();
    let mut v = jt::verifier(b"j4a-p-memory", &narg);
    let vout = ram::verify_bits(&mut v, bits, &public, &inputs).unwrap();
    v.finish().unwrap();
    let verify = t1.elapsed().as_secs_f64();
    assert_eq!(out, vout);
    use sha2::Digest;
    let digest: String = sha2::Sha256::digest(&narg).iter().map(|b| format!("{b:02x}")).collect();
    // What the RV64IMAC protocol's dense tables would take at this L: M0 and its replay copy (8 B per word each), the written and
    // live bitmaps, and the Val evaluation's eq(r_k, .) (16 B per word).
    let dense = (1u64 << l) * (8 + 8 + 16) + (1u64 << l) / 4;
    println!(
        "j4a-p memory L={l} n={n} T={t} distinct_cells={distinct} rss_at_start_gib={} hwm_before_gib={} peak_reset={reset} \
         peak_through_step2_gib={} prove={prove:.3}s verify={:.2}ms bytes={} sha256={digest} rv64imac_dense_tables_gib={}",
        gib(rss0),
        gib(hwm0),
        gib(hwm),
        verify * 1e3,
        narg.len(),
        gib(dense)
    );
}
