// SPDX-License-Identifier: MIT OR Apache-2.0
//! Prime-lane cost figures: witness, prover and verifier time and proof size against the batch size.
//! `MLDSA_BENCH_LOGS="0 2 4" cargo test --release --lib mldsa::bench -- --ignored --nocapture`

use super::prime::{self, Layout, Shape, Words};
use super::reference;
use super::tests::signed;
use crate::protocol::jt;
use std::time::Instant;

#[test]
#[ignore = "benchmark"]
fn prime_lane_costs() {
    let logs: Vec<usize> = std::env::var("MLDSA_BENCH_LOGS")
        .unwrap_or_else(|_| "0 2 4".into())
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    let lay = Layout::new();
    let st = b"bench: W's commitment stands here".to_vec();
    eprintln!("| calls | witness s | prove s (zerocheck / combine / reshape / BitZ: grind, GKR) | verify s | proof bytes | BitZ (t, s) | grind bits |");
    eprintln!("|---:|---:|---|---:|---:|---|---:|");
    for b in logs {
        let n = 1usize << b;
        let t0 = Instant::now();
        let calls: Vec<Words> = (0..n as u64)
            .map(|i| {
                let (pk, mu, sig) = signed(0xbe9c + i);
                prime::witness(&reference::verify(&pk, &mu, &sig).expect("streams"))
            })
            .collect();
        let tw = t0.elapsed().as_secs_f64();
        let mut tr = jt::prover(&st);
        let t0 = Instant::now();
        let r1: usize = std::env::var("MLDSA_R1").ok().and_then(|x| x.parse().ok()).unwrap_or(17);
        let shape = Shape { b, r1 };
        let (out, tm) = prime::prove_shaped(&mut tr, &st, &lay, &calls, shape).expect("honest");
        let tp = t0.elapsed().as_secs_f64();
        let narg = tr.narg().to_vec();
        let t0 = Instant::now();
        let mut v = jt::verifier(&st, &narg);
        let got = prime::verify(&mut v, &st, &lay, shape).expect("verifies");
        v.finish().expect("consumed");
        let tv = t0.elapsed().as_secs_f64();
        assert_eq!(got, out);
        let p = shape.bitz();
        eprintln!(
            "| {n} | {tw:.2} | {tp:.2} ({:.2} / {:.2} / {:.2} / {:.2}, {:.2}) | {tv:.3} | {} | ({}, {}) | {} |",
            tm.zerocheck,
            tm.combine,
            tm.reshape,
            tm.bitz.grind,
            tm.bitz.gkr,
            narg.len(),
            p.t,
            p.s,
            p.round1().grind_bits
        );
    }
}
