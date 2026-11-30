//! End-to-end frontend timing (no PCS) on a non-repetitive random program (testkit), T = 2^n:
//! execution + witness, packing, then `frontend::prove` (every stage of README 5.9 up to the
//! PCS word claim) and the verifier replay. Usage: frontend_bench <n> [reps] [--shared-cycles] [--m].
//! Set BINARY_JOLT_TIMING=1 for per-stage spans. Excludes the PCS commitment and opening.
// `binary_jolt_system_alloc` is set through RUSTFLAGS only (no manifest feature declares it).
#![allow(unexpected_cfgs)]
use binary_jolt::protocol::jt;
use binary_jolt::{exec, frontend, testkit, twist};
use std::time::Instant;

/// Large allocations outside the table pool release pooled tables first (`pool::RoomAllocator`),
/// which is part of the measured prover configuration. `--cfg binary_jolt_system_alloc` in RUSTFLAGS
/// builds the binary on the system allocator instead: the library path without the allocator's
/// high-water rule (a benchmark arm).
#[cfg(not(binary_jolt_system_alloc))]
#[global_allocator]
static ALLOCATOR: binary_jolt::pool::RoomAllocator = binary_jolt::pool::RoomAllocator;

fn main() {
    let n: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(20);
    let reps: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(3);
    let schedule = if std::env::args().any(|a| a == "--shared-cycles") {
        frontend::Schedule::SharedCycles
    } else {
        frontend::Schedule::Separate
    };
    let t0 = Instant::now();
    // --m: a random RV64IM program (about a quarter of the body M instructions), so the M block runs.
    let f = if std::env::args().any(|a| a == "--m") { testkit::fixture_m(n, 0xC0FFEE) } else { testkit::fixture(n, 0xC0FFEE) };
    let t_fix = t0.elapsed().as_secs_f64();
    let mem = f.trace.cycles.iter().filter(|c| c.memory_access()).count();
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    println!(
        "n={n} exec+witness={t_fix:.3}s program_words={} memory_accesses={mem} halted_at_end={}",
        f.words.len(),
        f.trace.cycles.last().unwrap().halt()
    );
    let public = f.public(&pm);
    for rep in 0..reps {
        let t = Instant::now();
        let words = f.pack(&private);
        let t_pack = t.elapsed().as_secs_f64();
        let wit = frontend::Witness { stages: f.stages(&private), words: &words };
        let mut p = jt::prover(b"bench");
        let t = Instant::now();
        let wp = frontend::prove_with_schedule(&mut p, &public, &wit, schedule).expect("prove");
        let t_prove = t.elapsed().as_secs_f64();
        let narg = p.narg().to_vec();
        let t = Instant::now();
        let mut v = jt::verifier(b"bench", &narg);
        let wv = frontend::verify_with_schedule(&mut v, &public, schedule).expect("verify");
        v.finish().expect("eof");
        let t_verify = t.elapsed().as_secs_f64();
        assert_eq!(wp, wv);
        use sha2::Digest;
        let digest: [u8; 32] = sha2::Sha256::digest(&narg).into();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        println!("rep={rep} pack={t_pack:.4}s frontend_prove={t_prove:.4}s verify={:.2}ms bytes={} sha256={hex}", t_verify * 1e3, narg.len());
    }
}
