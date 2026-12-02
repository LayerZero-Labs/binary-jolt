//! J4d: the universal shift Router's Jolt tensor (specs/binary-jolt/jolt/J11-inlines.md J11.4 item 2:
//! kind 6 = ROTR, kind 7 = ROTRW for s < 32 and REV8W for s >= 32), against Jolt's semantics of the rows that use it
//! (`VirtualROTRI`, `VirtualROTRIW`, `VirtualXORROT*`, `VirtualXORROTW*`, `VirtualRev8W`, written out below from the
//! tracer's `exec` at pin 44a878f0), a brute-force MLE of the tensor, and a prove/verify round trip with forgeries.
//! The historical RV64IMAC protocol keeps the RV64IMAC protocol's tensor: checked entry by entry and against `route::shift_route`.

use binary_jolt::subprotocols::router::route::shift_route;
use binary_jolt::protocol::{jt, mle, one, zero, Claim, Poly, Segment, TestRng, K};
use binary_jolt::subprotocols::router::{self, tensor, Columns, ShiftRow};
use binary_jolt::zkvm::circuit::Circuit;

const STMT: &[u8] = b"magnetar jolt router test";

fn kbit(b: bool) -> K {
    K::from_raw(b as u128)
}

/// MLE of per-cycle words of `width` bits at `point` (bit variables first).
fn word_mle(words: &[u64], width: usize, point: &[K]) -> K {
    let mut tab = vec![zero(); words.len() << width];
    for (t, &w) in words.iter().enumerate() {
        for o in 0..1usize << width {
            tab[o + (t << width)] = kbit((w >> o) & 1 == 1);
        }
    }
    mle(&tab, point)
}

/// Jolt's `rev8w` (tracer/src/instruction/virtual_rev8w.rs): each 32-bit half byte-reversed.
fn rev8w(v: u64) -> u64 {
    ((v as u32).swap_bytes() as u64) | (((v >> 32) as u32).swap_bytes() as u64) << 32
}

#[test]
fn guest_rows_match_jolts_semantics() {
    let mut rng = TestRng(0x4d02);
    for _ in 0..4_000 {
        let (x, y) = (rng.next_u64(), rng.next_u64());
        for s in 0..64u64 {
            let rot = tensor::shift_apply(1 << tensor::ROTR, s, x);
            // VirtualROTRI: x.rotate_right(shift); VirtualXORROT{r}: (x ^ y).rotate_right(r).
            assert_eq!(rot, x.rotate_right(s as u32));
            assert_eq!(tensor::shift_apply(1 << tensor::ROTR, s, x ^ y), (x ^ y).rotate_right(s as u32));
            let w = tensor::shift_apply(1 << tensor::ROTRW_REV8W, s, x);
            if s < 32 {
                // VirtualROTRIW: (x as u32).rotate_right(shift) zero-extended; VirtualXORROTW{r} likewise on x ^ y.
                assert_eq!(w, (x as u32).rotate_right(s as u32) as u64);
            } else {
                // VirtualRev8W (s = 32 in J12.3; any s >= 32 is REV8W).
                assert_eq!(w, rev8w(x));
            }
            for h in 0..6 {
                assert_eq!(tensor::shift_apply(1 << h, s, x), shift_route(1 << h, s, x), "kind {h}");
            }
        }
    }
    assert_eq!(tensor::shift_apply(1 << tensor::ROTRW_REV8W, tensor::REV8W_AMOUNT, 0x0102_0304_0506_0708), 0x0403_0201_0807_0605);
}

#[test]
fn guest_tensor_mle_matches_brute_force() {
    // R_sh(o, h, s, i), index o | h << 6 | s << 9 | i << 15, from shift_apply on basis inputs (it is linear in x).
    let mut tab = vec![zero(); 1 << 21];
    for h in 0..8 {
        for s in 0..64u64 {
            for i in 0..64 {
                let y = tensor::shift_apply(1u8 << h, s, 1u64 << i);
                for o in 0..64 {
                    tab[o | h << 6 | (s as usize) << 9 | i << 15] = kbit((y >> o) & 1 == 1);
                }
            }
        }
    }
    let mut rng = TestRng(0x4d03);
    let mut points: Vec<Vec<K>> = (0..4).map(|_| rng.ks(21)).collect();
    for _ in 0..8 {
        let x = rng.next_u64();
        points.push((0..21).map(|i| kbit((x >> i) & 1 == 1)).collect());
    }
    for p in points {
        assert_eq!(router::shift_mle(&p[..6], &p[6..9], &p[9..15], &p[15..]), mle(&tab, &p), "shift tensor");
    }

}

/// Random Jolt shift rows (one-hot kinds over all eight, some idle rows), their rx words, n = 8.
fn rows_and_rx(seed: u64) -> (Vec<ShiftRow>, Vec<u64>) {
    let mut rng = TestRng(seed);
    let rows: Vec<ShiftRow> = (0..256)
        .map(|t| {
            let q_kind = if t % 9 == 0 { 0 } else { 1u8 << (rng.next_u64() % 8) };
            let amount = match t % 5 {
                0 => 32, // REV8W on kind 7
                _ => (rng.next_u64() % 64) as u8,
            };
            ShiftRow { q_kind, amount, xa: rng.next_u64() }
        })
        .collect();
    let rx = rows.iter().map(|r| tensor::shift_apply(r.q_kind, r.amount as u64, r.xa)).collect();
    (rows, rx)
}

#[test]
fn guest_round_trip_and_forgeries() {
    let circuit = Circuit::jolt(20, 16).unwrap();
    let cols = Columns::new(&circuit);
    let (rows, rx) = rows_and_rx(0x4d05);
    let mut rng = TestRng(0x4d06);
    let point = rng.ks(6 + 8);
    let input = Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&rx, 6, &point), point: point.clone() };

    let prove = |input: &Claim| {
        let mut p = jt::prover(STMT);
        let out = router::shift::prove(&mut p, &cols, &rows, input).expect("prove");
        (p.narg().to_vec(), out)
    };
    let verify = |input: &Claim, narg: &[u8]| {
        let mut v = jt::verifier(STMT, narg);
        let out = router::shift::verify(&mut v, &cols, 8, input)?;
        v.finish()?;
        Ok::<_, binary_jolt::protocol::Error>(out)
    };

    // Honest: accepted under Jolt, with true output claims.
    let (narg, pout) = prove(&input);
    let vout = verify(&input, &narg).expect("honest kind-1 shift proof");
    assert_eq!(pout, vout);
    let q: Vec<u64> = rows.iter().map(|r| r.q_kind as u64).collect();
    let xa: Vec<u64> = rows.iter().map(|r| r.xa).collect();
    assert_eq!(vout.q_kind.value, word_mle(&q, 3, &vout.q_kind.point));
    assert_eq!(vout.xa.value, word_mle(&xa, 6, &vout.xa.point));
    let e: Vec<K> = rows
        .iter()
        .map(|r| vout.amount.rho.iter().enumerate().fold(one(), |acc, (k, &rk)| acc * (one() + rk + kbit((r.amount >> k) & 1 == 1))))
        .collect();
    assert_eq!(vout.amount.value, mle(&e, &vout.amount.point));

    // One cycle's rx changed (a forged rotate, a forged REV8W): rejected.
    for t in [5usize, 10, 77] {
        let mut bad = rx.clone();
        bad[t] ^= 1 << (t % 64);
        let forged = Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&bad, 6, &point), point: point.clone() };
        let (narg, _) = prove(&forged);
        assert!(verify(&forged, &narg).is_err(), "forged rx at cycle {t} accepted");
        assert!(verify(&forged, &prove(&input).0).is_err());
    }

}
