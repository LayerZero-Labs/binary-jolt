//! `pool::RoomAllocator` installed as the global allocator, as the benchmark binaries install it:
//! a Rayon stress of the pool and of large allocations around the high-water mark, allocation from
//! thread-local destructors, and reuse of pooled buffers.
//!
//! Run it also with `RUSTFLAGS=--cfg binary_jolt_pool_poison`: every allocation is then "large", so
//! over-mark requests take the pool's lock from every thread, and the lock's own first allocation
//! (std's lazily boxed pthread mutex on macOS) goes through the allocator.

use binary_jolt::runtime::pool::{self, RoomAllocator};
use binary_jolt::protocol::K;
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
