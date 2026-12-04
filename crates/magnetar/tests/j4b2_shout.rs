//! J4b2 (plan §4.4: "committed Shout and the image identity", J9.4, J9.5): the committed program slot against the
//! claims Shout and RAM Twist's image term put on it. A slot claim p̃_c(x) = v on component c is what the per-slot
//! Mosaic (J10.4) reduces to one PCS claim on Prog, so here each is checked against Prog's own multilinear extension
//! at (x ‖ the component's suffix): honest claims hold, forged ones (a V_i that passes Shout's final check, a u_q)
//! do not.

use magnetar::field::eq::eq_table;
use magnetar::protocol::{jt, one, zero, TestRng, K};
use magnetar::zkvm::prover::program_slot::{image_block, img_prime, ImageEval, ImageTerm, ProgramSlot, GROUPS};
use magnetar::zkvm::prover::ram::m0::M0Term;
use magnetar::zkvm::prover::stage::shout::{prove_core, slot_claims, verify_core, GroupRows, ShoutClaimJ};
use magnetar::zkvm::prover::types::{ProgGroup, SlotClaim, SlotPoly};

struct Rows {
    w_f: u32,
    rows: Vec<[u128; GROUPS.len()]>,
}

impl GroupRows for Rows {
    fn w_f(&self) -> u32 {
        self.w_f
    }
    fn group(&self, g: ProgGroup, k: usize) -> u128 {
        self.rows[k][GROUPS.iter().position(|x| x.0 == g).unwrap()]
    }
}

fn table(rng: &mut TestRng, w_f: u32) -> Rows {
    let rows = (0..1usize << w_f)
        .map(|k| {
            if k % 3 == 2 {
                return [0; GROUPS.len()];
            }
            std::array::from_fn(|i| {
                let r = (rng.next_u64() as u128) << 64 | rng.next_u64() as u128;
                let c = GROUPS[i].1;
                if c == 7 { r } else { r & ((1u128 << (1 << c)) - 1) }
            })
        })
        .collect();
    Rows { w_f, rows }
}

/// Prog's multilinear extension at a slot claim (brute force over the component, its suffix fixed).
fn slot_value(slot: &ProgramSlot, c: &SlotClaim) -> K {
    let comp = slot.component(c.poly).expect("a component of Prog");
    assert_eq!(c.point.len(), comp.log_size as usize);
    let e = eq_table(&c.point);
    (0..1u64 << comp.log_size).filter(|&x| slot.bit(comp.base + x)).fold(zero(), |a, x| a + e[x as usize])
}

fn row_value(t: &Rows, g: ProgGroup, eta: &[K], k: usize) -> K {
    let bits = t.group(g, k);
    eq_table(eta).iter().enumerate().filter(|(f, _)| (bits >> f) & 1 == 1).fold(zero(), |a, (_, &w)| a + w)
}

/// At w_f = 8..14 (Shout's leaves for w_f < 15, R2 #12; the full-mode bound is w_f ≤ 15): an honest committed Shout
/// proof verifies, and every V_i slot claim holds on Prog; RAM Twist's image claims u_q hold on Prog.img; a forged
/// u_q's claim does not.
#[test]
fn committed_claims_hold_on_prog() {
    let mut rng = TestRng(301);
    for w_f in 8u32..=14 {
        let n = 7usize;
        let t = table(&mut rng, w_f);
        let addr: Vec<u32> = (0..1usize << n).map(|_| (rng.next_u64() % (1 << w_f)) as u32).collect();
        let groups = [ProgGroup::Rom0, ProgGroup::Rom1, ProgGroup::Rom3, ProgGroup::QKind, ProgGroup::QLd, ProgGroup::QSt];
        let point = rng.ks(n);
        let claims: Vec<ShoutClaimJ> = groups
            .iter()
            .chain(std::iter::once(&ProgGroup::Rom0))
            .enumerate()
            .map(|(i, &g)| {
                let eta = rng.ks(GROUPS.iter().find(|x| x.0 == g).unwrap().1 as usize);
                let pt = if i < 6 { point.clone() } else { rng.ks(n) };
                let e = eq_table(&pt);
                let value = addr.iter().enumerate().fold(zero(), |a, (u, &k)| a + e[u] * row_value(&t, g, &eta, k as usize));
                ShoutClaimJ { group: g, eta, point: pt, value }
            })
            .collect();
        let mut p = jt::prover(b"j4b2");
        let out = prove_core(&mut p, &t, &addr, n, &claims, true).unwrap();
        let mut v = jt::verifier(b"j4b2", p.narg());
        let got = verify_core(&mut v, None::<&Rows>, w_f, n, &claims, true).unwrap();
        v.finish().unwrap();
        assert_eq!(got, out);
        // An image of 300 doublewords at window index ram_w = 2^9 (J9.5: M = 9, a₀ = 2^9).
        let words: Vec<u64> = (0..300).map(|i| if i % 7 == 0 { 0 } else { rng.next_u64() }).collect();
        let ram_w = 1u64 << 9;
        let (m, a0) = image_block(words.len() as u64, ram_w);
        assert_eq!((m, a0), (9, ram_w));
        let img = img_prime(&words, ram_w, m, a0);
        let slot = ProgramSlot::from_groups(w_f, |g, k| t.group(g, k), &img).unwrap();
        // One claim per Shout claim, in claim order, built here from the definition; each holds on Prog.
        let ek = eq_table(&got.r_k);
        let want: Vec<SlotClaim> = claims
            .iter()
            .map(|c| SlotClaim {
                poly: SlotPoly::Program(c.group),
                point: c.eta.iter().chain(&got.r_k).copied().collect(),
                value: (0..1usize << w_f).fold(zero(), |a, k| a + ek[k] * row_value(&t, c.group, &c.eta, k)),
            })
            .collect();
        let sc = slot_claims(&claims, &got);
        assert_eq!(sc, want, "w_f={w_f}");
        for c in &sc {
            assert_eq!(slot_value(&slot, c), c.value, "w_f={w_f} {:?}", c.poly);
        }
        assert_eq!(slot.img_prime(), img);
        let l = 12;
        let verifier = ImageTerm::new(words.len() as u64, ram_w, l, true).unwrap();
        let prover = ImageEval { term: &verifier, img: std::borrow::Cow::Borrowed(&img) };
        for _ in 0..2 {
            let (nu, r_k) = (rng.ks(6), rng.ks(l as usize));
            let sent = prover.prover_values(&nu, &r_k);
            let (_, claims) = verifier.term(&nu, &r_k, &sent).unwrap();
            assert_eq!(claims.slots.program.len(), 1, "one image claim per value point");
            let c = &claims.slots.program[0];
            assert_eq!((c.poly, c.point.clone()), (SlotPoly::ProgramImage, nu.iter().chain(&r_k[..9]).copied().collect::<Vec<K>>()));
            assert_eq!(slot_value(&slot, c), c.value, "u_q");
            let (_, forged) = verifier.term(&nu, &r_k, &[sent[0] + one()]).unwrap();
            assert_eq!(forged.slots.program.len(), 1);
            assert_ne!(slot_value(&slot, &forged.slots.program[0]), forged.slots.program[0].value, "a forged u_q is false on Prog");
        }
    }
}

/// A forged V_i that Shout's final check cannot see (two values moved so Σ γ_i eq(r_ti, r′_t) V_i is unchanged) is
/// accepted by Shout, and its slot claims are false on Prog: the program slot's reduction and opening reject it.
#[test]
fn a_forged_v_i_is_false_on_prog() {
    let mut rng = TestRng(302);
    let (w_f, n) = (10u32, 8usize);
    let t = table(&mut rng, w_f);
    let addr: Vec<u32> = (0..1usize << n).map(|_| (rng.next_u64() % (1 << w_f)) as u32).collect();
    let point = rng.ks(n);
    let claims: Vec<ShoutClaimJ> = [ProgGroup::Rom0, ProgGroup::Rom1]
        .iter()
        .map(|&g| {
            let eta = rng.ks(GROUPS.iter().find(|x| x.0 == g).unwrap().1 as usize);
            let e = eq_table(&point);
            let value = addr.iter().enumerate().fold(zero(), |a, (u, &k)| a + e[u] * row_value(&t, g, &eta, k as usize));
            ShoutClaimJ { group: g, eta, point: point.clone(), value }
        })
        .collect();
    let mut p = jt::prover(b"j4b2");
    let out = prove_core(&mut p, &t, &addr, n, &claims, true).unwrap();
    let proof = p.narg().to_vec();
    // Both claims share the cycle point, so moving V_0 by δ·γ_1 and V_1 by δ·γ_0 keeps the final check.
    let mut v = jt::verifier(b"j4b2", &proof);
    use magnetar::protocol::VerifierTr;
    v.check_grind(0).unwrap();
    let gamma = v.challenges(2);
    let delta = rng.k();
    let vals = [out.values[0] + delta * gamma[1], out.values[1] + delta * gamma[0]];
    let mut forged = proof[..proof.len() - 32].to_vec();
    for x in vals {
        forged.extend_from_slice(&x.to_raw().to_le_bytes());
    }
    let mut v = jt::verifier(b"j4b2", &forged);
    let got = verify_core(&mut v, None::<&Rows>, w_f, n, &claims, true).expect("Shout alone accepts");
    v.finish().unwrap();
    let slot = ProgramSlot::from_groups(w_f, |g, k| t.group(g, k), &[0, 0]).unwrap();
    let (forged_claims, honest) = (slot_claims(&claims, &got), slot_claims(&claims, &out));
    assert_eq!((forged_claims.len(), honest.len()), (2, 2), "one slot claim per Shout claim");
    for (c, h) in forged_claims.iter().zip(&honest) {
        assert_eq!(slot_value(&slot, h), h.value);
        assert_ne!(slot_value(&slot, c), c.value, "forged {:?}", c.poly);
    }
}
