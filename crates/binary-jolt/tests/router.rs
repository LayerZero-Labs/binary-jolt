use binary_jolt::subprotocols::router::route::{load_route, store_route};
use binary_jolt::protocol::{mle, zero, TestRng, K};
use binary_jolt::subprotocols::router;

fn kbit(b: bool) -> K {
    K::from_raw(b as u128)
}

fn sample_points(rng: &mut TestRng, vars: usize) -> Vec<Vec<K>> {
    let mut pts: Vec<Vec<K>> = (0..4).map(|_| rng.ks(vars)).collect();
    for _ in 0..8 {
        let x = rng.next_u64();
        pts.push((0..vars).map(|i| kbit((x >> i) & 1 == 1)).collect());
    }
    pts
}

#[test]
fn load_tensor_mle_matches_exec_route() {
    // R_ld(o, x, h, a), index o | x << 6 | h << 12 | a << 15 (h = 7 is padding).
    let mut tab = vec![zero(); 1 << 18];
    for x in 0..64 {
        for h in 0..8 {
            for a in 0..8u32 {
                let y = load_route(1u64 << x, 1u8 << h, a);
                for o in 0..64 {
                    tab[o | x << 6 | h << 12 | (a as usize) << 15] = kbit((y >> o) & 1 == 1);
                }
            }
        }
    }
    let mut rng = TestRng(0x10ad);
    for p in sample_points(&mut rng, 18) {
        assert_eq!(router::load_mle(&p[..6], &p[6..12], &p[12..15], &p[15..]), mle(&tab, &p));
    }
}

#[test]
fn store_tensor_mle_matches_exec_route() {
    // R_st(o, x, h, a), index o | x << 6 | h << 13 | a << 15; x < 64 is the old word, x >= 64 the
    // store source.
    let mut tab = vec![zero(); 1 << 18];
    for x in 0..128 {
        let (xm, xs) = if x < 64 { (1u64 << x, 0) } else { (0, 1u64 << (x - 64)) };
        for h in 0..4 {
            for a in 0..8u32 {
                let y = store_route(xm, xs, 1u8 << h, a);
                for o in 0..64 {
                    tab[o | x << 6 | h << 13 | (a as usize) << 15] = kbit((y >> o) & 1 == 1);
                }
            }
        }
    }
    let mut rng = TestRng(0x5707e);
    for p in sample_points(&mut rng, 18) {
        assert_eq!(router::store_mle(&p[..6], &p[6..13], &p[13..15], &p[15..]), mle(&tab, &p));
    }
}
