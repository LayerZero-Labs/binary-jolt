//! J4d: the universal shift Router's kind-1 tensor (specs/binary-jolt/jolt/J11-inlines.md J11.4 item 2:
//! kind 6 = ROTR, kind 7 = ROTRW for s < 32 and REV8W for s >= 32), against Jolt's semantics of the rows that use it
//! (`VirtualROTRI`, `VirtualROTRIW`, `VirtualXORROT*`, `VirtualXORROTW*`, `VirtualRev8W`, written out below from the
//! tracer's `exec` at pin 44a878f0), a brute-force MLE of the tensor, and a prove/verify round trip with forgeries.
//! Kind 0 keeps the RV64IMAC protocol's tensor: checked entry by entry and against `exec::shift_route`.

use binary_jolt::exec::shift_route;
use binary_jolt::protocol::{jt, mle, one, zero, Claim, Poly, Segment, TestRng, K};
use binary_jolt::router::{self, tensor, Columns, ShiftKinds, ShiftRow};
use binary_jolt::testkit::fixture;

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
fn kind0_tensor_is_rv64imac() {
    for h in 0..8 {
        for s in 0..64 {
            for o in 0..64 {
                assert_eq!(tensor::shift_source_k(ShiftKinds::Rv64, o, h, s), tensor::shift_source(o, h, s), "(o, h, s) = ({o}, {h}, {s})");
            }
        }
    }
    assert_eq!(ShiftKinds::Rv64.count(), 6);
    let mut rng = TestRng(0x4d01);
    for _ in 0..20_000 {
        let (x, b, q) = (rng.next_u64(), rng.next_u64(), rng.next_u64() as u8);
        assert_eq!(tensor::shift_apply(ShiftKinds::Rv64, q, b, x), shift_route(q, b, x));
    }
}

#[test]
fn kind1_rows_match_jolts_semantics() {
    let mut rng = TestRng(0x4d02);
    for _ in 0..4_000 {
        let (x, y) = (rng.next_u64(), rng.next_u64());
        for s in 0..64u64 {
            let rot = tensor::shift_apply(ShiftKinds::Jolt, 1 << tensor::ROTR, s, x);
            // VirtualROTRI: x.rotate_right(shift); VirtualXORROT{r}: (x ^ y).rotate_right(r).
            assert_eq!(rot, x.rotate_right(s as u32));
            assert_eq!(tensor::shift_apply(ShiftKinds::Jolt, 1 << tensor::ROTR, s, x ^ y), (x ^ y).rotate_right(s as u32));
            let w = tensor::shift_apply(ShiftKinds::Jolt, 1 << tensor::ROTRW_REV8W, s, x);
            if s < 32 {
                // VirtualROTRIW: (x as u32).rotate_right(shift) zero-extended; VirtualXORROTW{r} likewise on x ^ y.
                assert_eq!(w, (x as u32).rotate_right(s as u32) as u64);
            } else {
                // VirtualRev8W (s = 32 in J12.3; any s >= 32 is REV8W).
                assert_eq!(w, rev8w(x));
            }
            for h in 0..6 {
                assert_eq!(tensor::shift_apply(ShiftKinds::Jolt, 1 << h, s, x), shift_route(1 << h, s, x), "kind {h}");
            }
        }
    }
    assert_eq!(tensor::shift_apply(ShiftKinds::Jolt, 1 << tensor::ROTRW_REV8W, tensor::REV8W_AMOUNT, 0x0102_0304_0506_0708), 0x0403_0201_0807_0605);
    assert_eq!(ShiftKinds::Jolt.count(), 8);
}

#[test]
fn kind1_tensor_mle_matches_brute_force() {
    // R_sh(o, h, s, i), index o | h << 6 | s << 9 | i << 15, from shift_apply on basis inputs (it is linear in x).
    for kinds in [ShiftKinds::Rv64, ShiftKinds::Jolt] {
        let mut tab = vec![zero(); 1 << 21];
        for h in 0..8 {
            for s in 0..64u64 {
                for i in 0..64 {
                    let y = tensor::shift_apply(kinds, 1u8 << h, s, 1u64 << i);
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
            assert_eq!(router::shift_mle_k(kinds, &p[..6], &p[6..9], &p[9..15], &p[15..]), mle(&tab, &p), "{kinds:?}");
        }
    }
    // Kind 1's tensor differs from kind 0's exactly at h = 6, 7.
    let mut rng = TestRng(0x4d04);
    let p = rng.ks(21);
    assert_ne!(router::shift_mle_k(ShiftKinds::Jolt, &p[..6], &p[6..9], &p[9..15], &p[15..]), router::shift_mle(&p[..6], &p[6..9], &p[9..15], &p[15..]));
}

/// Random kind-1 shift rows (one-hot kinds over all eight, some idle rows), their rx words, n = 8.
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
    let rx = rows.iter().map(|r| tensor::shift_apply(ShiftKinds::Jolt, r.q_kind, r.amount as u64, r.xa)).collect();
    (rows, rx)
}

#[test]
fn kind1_round_trip_and_forgeries() {
    let fx = fixture(8, 1);
    let cols = Columns::new(&fx.circuit);
    let (rows, rx) = rows_and_rx(0x4d05);
    let mut rng = TestRng(0x4d06);
    let point = rng.ks(6 + 8);
    let input = Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&rx, 6, &point), point: point.clone() };

    let prove = |kinds, input: &Claim| {
        let mut p = jt::prover(STMT);
        let out = router::shift::prove_k(&mut p, &cols, &rows, input, kinds).expect("prove");
        (p.narg().to_vec(), out)
    };
    let verify = |kinds, input: &Claim, narg: &[u8]| {
        let mut v = jt::verifier(STMT, narg);
        let out = router::shift::verify_k(&mut v, &cols, 8, input, kinds)?;
        v.finish()?;
        Ok::<_, binary_jolt::protocol::Error>(out)
    };

    // Honest: accepted under kind 1, with true output claims.
    let (narg, pout) = prove(ShiftKinds::Jolt, &input);
    let vout = verify(ShiftKinds::Jolt, &input, &narg).expect("honest kind-1 shift proof");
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

    // The same rows under kind 0's tensor: ROTR / ROTRW / REV8W rows have no kind-0 meaning, so the kind-1 proof
    // is rejected by a kind-0 verifier, and a kind-0 proof of these rx words is rejected too.
    assert!(verify(ShiftKinds::Rv64, &input, &narg).is_err(), "kind-1 proof accepted under kind 0");
    let (narg0, _) = prove(ShiftKinds::Rv64, &input);
    assert!(verify(ShiftKinds::Rv64, &input, &narg0).is_err(), "kind-0 proof of kind-1 rx accepted");

    // One cycle's rx changed (a forged rotate, a forged REV8W): rejected.
    for t in [5usize, 10, 77] {
        let mut bad = rx.clone();
        bad[t] ^= 1 << (t % 64);
        let forged = Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&bad, 6, &point), point: point.clone() };
        let (narg, _) = prove(ShiftKinds::Jolt, &forged);
        assert!(verify(ShiftKinds::Jolt, &forged, &narg).is_err(), "forged rx at cycle {t} accepted");
        assert!(verify(ShiftKinds::Jolt, &forged, &prove(ShiftKinds::Jolt, &input).0).is_err());
    }

    // Kind 0 through the RV64IMAC entry points is byte-identical to prove_k(Rv64).
    let (rv64imac_rows, rv64imac_rx): (Vec<ShiftRow>, Vec<u64>) = {
        let r: Vec<ShiftRow> = rows.iter().map(|r| ShiftRow { q_kind: r.q_kind & 0x3f, ..*r }).collect();
        let x = r.iter().map(|r| shift_route(r.q_kind, r.amount as u64, r.xa)).collect();
        (r, x)
    };
    let in0 = Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&rv64imac_rx, 6, &point), point: point.clone() };
    let mut p = jt::prover(STMT);
    router::shift::prove(&mut p, &cols, &rv64imac_rows, &in0).expect("RV64IMAC prove");
    let mut pk = jt::prover(STMT);
    router::shift::prove_k(&mut pk, &cols, &rv64imac_rows, &in0, ShiftKinds::Rv64).expect("prove_k Rv64");
    assert_eq!(p.narg(), pk.narg(), "kind 0 must be the RV64IMAC protocol's bytes");
    let mut v = jt::verifier(STMT, p.narg());
    router::shift::verify(&mut v, &cols, 8, &in0).expect("RV64IMAC verify");
    v.finish().expect("finish");
}
