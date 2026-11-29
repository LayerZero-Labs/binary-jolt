//! `pool::RoomAllocator` installed as the global allocator, as the benchmark binaries install it:
//! a Rayon stress of the pool and of large allocations around the high-water mark, allocation from
//! thread-local destructors, the planes' register words against the trace (what the Routers and
//! the pair stage read since the trace is dropped), and real proofs under the allocator: the
//! frontend of three fixtures and, with feature `pcs-akita`, an end-to-end proof that verifies.
//!
//! Run it also with `RUSTFLAGS=--cfg binary_jolt_pool_poison`: every allocation is then "large", so
//! over-mark requests take the pool's lock from every thread, and the lock's own first allocation
//! (std's lazily boxed pthread mutex on macOS) goes through the allocator.

use binary_jolt::exec::Init;
use binary_jolt::pool::{self, RoomAllocator};
use binary_jolt::protocol::K;
use binary_jolt::rom::{atomic::AOp, enc, Rom};
use binary_jolt::{frontend, mtable, testkit, twist};
use rayon::prelude::*;

#[global_allocator]
static ALLOCATOR: RoomAllocator = RoomAllocator;

#[test]
fn room_allocator_survives_a_rayon_storm() {
    for round in 0..12usize {
        pool::reset_mark();
        (0..1024usize).into_par_iter().for_each(|i| {
            let len = 1 + ((i * 7919 + round * 104_729) % (1 << 15));
            let mut v: Vec<u64> = pool::take(len);
            for (k, x) in v.iter_mut().enumerate() {
                *x = k as u64 ^ i as u64;
            }
            let mut w: Vec<u128> = Vec::with_capacity(len / 2 + 1);
            w.resize(len / 2 + 1, i as u128);
            w.reserve(4 * len); // realloc up
            w.shrink_to_fit(); // realloc down
            let mut s: Vec<K> = pool::storage(len);
            s.extend((0..len).map(|k| K::from_raw(k as u128)));
            // Nested parallel work while other threads wait on the pool's lock.
            let inner: usize = (0..32usize)
                .into_par_iter()
                .map(|j| {
                    let t: Vec<u32> = pool::take(len / 32 + j + 1);
                    let n = t.len();
                    pool::give(t);
                    n
                })
                .sum();
            assert!(inner > 0);
            assert!(v.iter().enumerate().all(|(k, &x)| x == k as u64 ^ i as u64));
            assert!(w.iter().all(|&x| x == i as u128));
            assert!(s.iter().enumerate().all(|(k, &x)| x == K::from_raw(k as u128)));
            pool::give(v);
            pool::give(s);
            drop(w);
        });
        // A large allocation outside the pool, from every thread, around the mark.
        (0..64usize).into_par_iter().for_each(|i| {
            let big = vec![i as u8; (1 << 20) + i];
            assert_eq!(big[i], i as u8);
        });
    }
    // Tables above every platform's pooling threshold (glibc 32 MiB, macOS 128 MiB + 1): pooled,
    // then released by large allocations from several threads over a restarted mark.
    const BIG: usize = (130 << 20) / 8;
    for _ in 0..2 {
        let t: Vec<u64> = pool::take(BIG);
        pool::give(t);
    }
    pool::reset_mark();
    (0..8usize).into_par_iter().for_each(|i| {
        let mut v: Vec<u64> = Vec::with_capacity(BIG);
        v.resize(BIG, i as u64);
        assert_eq!(v[BIG - 1], i as u64);
    });
    pool::clear();
    let (live, mark) = pool::allocator_marks().expect("the allocator served large allocations");
    assert!(live <= mark, "live {live} above mark {mark}");
}

struct AllocOnDrop;
impl Drop for AllocOnDrop {
    fn drop(&mut self) {
        // Runs in TLS teardown: a large allocation (the allocator's headroom) and `give` (the pool's
        // lock) from a dying thread. No Rayon here: its own thread-local latch may be gone.
        let big = vec![7u8; 3 << 20];
        assert_eq!(big[12345], 7);
        let v: Vec<u64> = vec![1; 1 << 12];
        pool::give(v);
    }
}
thread_local! {
    static ON_EXIT: AllocOnDrop = const { AllocOnDrop };
}

#[test]
fn room_allocator_from_thread_local_destructors() {
    let hs: Vec<_> = (0..32)
        .map(|_| {
            std::thread::spawn(|| {
                ON_EXIT.with(|_| ());
                pool::reset_mark();
                let t: Vec<u128> = pool::take(1 << 14);
                pool::give(t);
            })
        })
        .collect();
    for h in hs {
        h.join().expect("thread exits cleanly");
    }
}

/// The planes hold the trace's rv1, rv2 and wv on every cycle (what the store Router and the pair
/// stage read), for an M program, a program with a pair table and an A-mode-1 image that executes
/// AMOs; the frontend proves and verifies each under the allocator.
#[test]
fn planes_register_words_equal_the_trace_and_frontend_proves_under_the_allocator() {
    let n = 10;
    let t = 1usize << n;
    let pairs = testkit::random_program_pairs(11, t - t / 8 - 4, 4, &testkit::ops_of(0x9), 6);
    let a_words = vec![
        enc::addi(10, 0, 7),
        enc::aword(AOp::AmoaddD, 10, 2, 2, false, false),
        enc::aword(AOp::AmoswapW, 11, 2, 10, true, false),
        enc::aword(AOp::AmomaxuD, 12, 2, 11, false, true),
        enc::EBREAK,
    ];
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let fixtures = [
        testkit::fixture_m(n, 5),
        testkit::fixture_words_pairs(n, pairs, None, None),
        testkit::fixture_rom(9, Rom::rv64imac(&a_words).unwrap(), &init, None, None),
    ];
    let mut saw_pairs = false;
    for (k, f) in fixtures.iter().enumerate() {
        for (u, c) in f.trace.cycles.iter().enumerate() {
            assert_eq!((f.value("c0.rv1", u), f.value("c0.rv2", u), f.value("c0.wv", u)), (c.rv1, c.rv2, c.wv), "fixture {k} cycle {u}");
        }
        if f.lp != mtable::NO_TABLE {
            saw_pairs = true;
            let w = binary_jolt::mstages::pair_words(&f.circuit, &f.planes, &f.pt.tau);
            let (lo, hi) = f.pt.tau.split_at(f.pt.tau.len() / 2);
            let of = |ts: &[u32], g: fn(&binary_jolt::exec::Cycle) -> u64| ts.iter().map(|&t| g(&f.trace.cycles[t as usize])).collect::<Vec<u64>>();
            assert_eq!(w, [of(lo, |c| c.rv2), of(lo, |c| c.rv1), of(lo, |c| c.wv), of(hi, |c| c.wv)], "fixture {k} pair words");
        }
        let private = twist::ram::private_window(&init);
        let pm = twist::ram::public_memory(&init);
        let words = f.pack(&private);
        let wit = frontend::Witness { stages: f.stages(&private), words: &words };
        let public = f.public(&pm);
        let mut p = binary_jolt::protocol::jt::prover(b"room-allocator");
        frontend::prove(&mut p, &public, &wit).expect("proves under the allocator");
        let narg = p.narg().to_vec();
        let mut v = binary_jolt::protocol::jt::verifier(b"room-allocator", &narg);
        frontend::verify(&mut v, &public).expect("verifies");
        v.finish().expect("exact EOF");
    }
    assert!(saw_pairs, "no fixture had a pair table");
}

/// An end-to-end proof (commitment, frontend, opening) at the smallest admitted size, made under the
/// allocator from the owned witness as the benchmark binary makes it, verifies. Set
/// BINARY_SOURCE_CATALOG_CACHE to the `wide-c-v1` catalogs (otherwise the row is planned).
#[cfg(feature = "pcs-akita")]
#[test]
fn end_to_end_proof_under_the_allocator_verifies() {
    use binary_jolt::pcs::{self, ProverKey, VerifierKey};
    let f = testkit::fixture(pcs::N_MIN, 0xA110C);
    let log = pcs::log_carriers(f.n, f.l).unwrap();
    let scratch = std::env::temp_dir().join(format!("binary-jolt-room-allocator-{}", std::process::id()));
    let prover = ProverKey::new(log, &scratch.join("prover")).expect("prover key");
    let verifier = VerifierKey::new(log, &scratch.join("verifier")).expect("verifier key");
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = [0u64; 16];
    let public = f.public(&pm);
    for _ in 0..2 {
        let words = f.pack(&private);
        let witness = pcs::OwnedWitness { planes: f.planes.clone(), trace: f.columns.clone(), mplanes: f.mplanes.clone(), tau: f.mt.tau.clone(), words, private };
        let (narg, _, _) = pcs::prove(&prover, &public, witness).expect("honest proof under the allocator");
        pcs::verify(&verifier, &public, &narg).expect("verifies");
    }
    let _ = std::fs::remove_dir_all(&scratch);
}
