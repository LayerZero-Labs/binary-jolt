//! J4b2, J9.4's obligation: Shout Jolt's peak prover memory at w_f = 21 and at the
//! largest admitted w_f = 29 (the streamed table and the factored eq table of r_k), with its time. Ignored by default;
//! run on an otherwise idle host:
//!
//! ```text
//! J4B2_W_F=21 J4B2_N=24 target/release/deps/j4b2_memory-* --ignored --exact shout_peak_memory --nocapture
//! ```
//!
//! The table is procedural (a row's column groups are a hash of its index, a quarter of the rows zero), so the
//! measurement is Shout's prover alone: the support histograms, the value rows (dense at w_f ≤ 24, streamed above), the
//! cycle rounds and the committed V_i pass. The trace fetches about 150 thousand distinct rows (the w_f = 21 tables' range,
//! J9.4) and ends in a stall over its last eighth (J5.7's honest padding), with J13.3's 12 claims at 8 cycle points.
//! On Linux the report gives VmRSS before the prover and VmHWM after it (the peak is reset just before, through
//! /proc/self/clear_refs).

use binary_jolt::field::eq::eq_table;
use binary_jolt::protocol::{jt, one, zero, TestRng, K};
use binary_jolt::zkvm::prover::program_slot::GROUPS;
use binary_jolt::zkvm::prover::shout_sparse::{parity_support, SparseHist};
use binary_jolt::zkvm::prover::stage::shout::{prove_core, GroupRows, ShoutClaimJ};
use binary_jolt::zkvm::prover::types::ProgGroup;
use std::time::Instant;

/// A procedural table of 2^w_f rows: rows at or above 3/4 of the index space are zero (past the code and the pool).
struct HashRows {
    w_f: u32,
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl GroupRows for HashRows {
    fn w_f(&self) -> u32 {
        self.w_f
    }
    fn group(&self, g: ProgGroup, k: usize) -> u128 {
        if k >= 3 << (self.w_f - 2) {
            return 0;
        }
        let gi = GROUPS.iter().position(|x| x.0 == g).unwrap();
        let c = GROUPS[gi].1;
        let r = (mix((k as u64) << 3 | gi as u64) as u128) << 64 | mix((k as u64) << 3 | gi as u64 | 1 << 62) as u128;
        if c == 7 { r } else { r & ((1u128 << (1 << c)) - 1) }
    }
}

fn status(field: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with(field))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
#[ignore]
fn shout_peak_memory() {
    let (w_f, n) = (env("J4B2_W_F", 21) as u32, env("J4B2_N", 24));
    let committed = env("J4B2_COMMITTED", 1) == 1;
    let t = 1usize << n;
    let mut rng = TestRng(0x4b2);
    let table = HashRows { w_f };
    // ~150 thousand distinct executed rows among the live ones, visited in loops; the last eighth a stall.
    let live = 3usize << (w_f - 2);
    let s = 150_000.min(live);
    let rows: Vec<u32> = (0..s).map(|i| (mix(i as u64) % live as u64) as u32).collect();
    let mut addr: Vec<u32> = (0..t).map(|u| rows[(u.wrapping_mul(7) ^ (u >> 5)) % s]).collect();
    let stall = addr[7 * t / 8];
    addr[7 * t / 8..].fill(stall);
    // J13.3's 12 claims at 8 cycle points (Spartan, halt_ok at T − 1, the Routers, the store Router, DL-A, DL-B, the M
    // Router, DL-C), honest values from the support histograms.
    use ProgGroup::*;
    let pts: Vec<Vec<K>> = (0..8).map(|i| if i == 1 { vec![one(); n] } else { rng.ks(n) }).collect();
    let spec = [(Rom0, 0), (Rom1, 0), (Rom3, 0), (Rom0, 1), (QKind, 2), (QLd, 2), (QSt, 3), (Rom0, 4), (Rom0, 5), (Rom3, 6), (Rom0, 7), (Rom3, 7)];
    let t0 = Instant::now();
    let hs: Vec<&[K]> = pts.iter().map(|p| &p[1..]).collect();
    let sup = parity_support(&addr, &hs, t / 2);
    let f = SparseHist::combine(&sup, &pts.iter().map(|p| p[0]).collect::<Vec<_>>());
    let claims: Vec<ShoutClaimJ> = spec
        .iter()
        .map(|&(g, q)| {
            let c = GROUPS.iter().find(|x| x.0 == g).unwrap().1 as usize;
            let eta = rng.ks(c);
            let e = eq_table(&eta);
            let value = f.keys.iter().enumerate().fold(zero(), |a, (i, &k)| {
                let bits = table.group(g, k as usize);
                let x = e.iter().enumerate().filter(|(j, _)| (bits >> j) & 1 == 1).fold(zero(), |a, (_, &w)| a + w);
                a + f.vals[i * f.ng + q] * x
            });
            ShoutClaimJ { group: g, eta, point: pts[q].clone(), value }
        })
        .collect();
    drop((sup, f));
    let setup = t0.elapsed().as_secs_f64();
    let before = status("VmRSS:");
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let t1 = Instant::now();
    let mut p = jt::prover(b"j4b2-memory");
    let out = prove_core(&mut p, &table, &addr, n, &claims, committed).unwrap();
    let prove = t1.elapsed().as_secs_f64();
    let hwm = status("VmHWM:");
    println!(
        "j4b2-memory w_f={w_f} n={n} committed={committed} support={s} claims={} points=8 streamed={} setup_s={setup:.2} prove_s={prove:.2} vmrss_before_kb={} vmhwm_prove_kb={} proof_bytes={} ra={:?}",
        claims.len(),
        w_f > 24,
        before.map_or("na".into(), |v| v.to_string()),
        hwm.map_or("na".into(), |v| v.to_string()),
        p.narg().len(),
        out.ra.to_raw() & 0xffff
    );
}
