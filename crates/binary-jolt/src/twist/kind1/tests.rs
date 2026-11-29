//! The fast prover of RAM Twist kind 1 against the dense reference prover (`Twist1::prove_reference`, which defines
//! the bytes): the same proof bytes and the same claims on random windows, masks, output blocks and traces, honest
//! or not (loads and stores anywhere, acc bits unrelated to the accesses, false input claims), with and without a
//! halted tail, n below, at and above the 4 rounds read from the bits and the trace.

use super::*;
use crate::columns::Component;
use crate::protocol::{jt, Poly, Segment, TestRng};
use crate::jolt_mode::ram::final_ram::OutputBlock;
use crate::jolt_mode::ram::m0::{InputTerm, M0Term};
use crate::jolt_mode::ram::masks::{Mask, Masks};

/// An M0 term whose prover sends its value (as AdU sends Ũ's): the words from k0 on.
struct SentTerm {
    k0: u64,
    words: Vec<u64>,
}

impl M0Term for SentTerm {
    fn sent_per_point(&self) -> usize {
        1
    }
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        let f = WordFold::at(nu);
        vec![self.words.iter().enumerate().fold(zero(), |acc, (j, &w)| acc + super::super::eq_int(r_k, self.k0 + j as u64) * f.fold(w))]
    }
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        let claim = Claim { poly: Poly::Committed(Component::U), point: [nu, r_k].concat(), value: sent[0] };
        Ok((sent[0], Claims { claims: vec![claim], ..Claims::default() }))
    }
}

/// Random sorted disjoint intervals of [0, 2^l), merged as the masks are.
fn random_mask(rng: &mut TestRng, l: usize) -> Mask {
    let top = 1u64 << l;
    let ivs: Vec<(u64, u64)> = (0..1 + rng.next_u64() % 5)
        .map(|_| {
            let a = rng.next_u64() % top;
            (a, (a + 1 + rng.next_u64() % (top / 4 + 1)).min(top))
        })
        .collect();
    Mask::merged(&ivs, top)
}

struct Case {
    l: usize,
    n: usize,
    addr: Vec<u32>,
    inc: Vec<u64>,
    acc_ld: Vec<bool>,
    acc_st: Vec<bool>,
    m0: Vec<(u64, u64)>,
    masks: Masks,
    output: OutputBlock,
    input: InputTerm,
    adv: SentTerm,
    inputs: Vec<Claim>,
}

/// A random case. `tail`: the last cycles from that one on repeat the last cycle's address with a zero increment
/// and no access (a halted trace's padding).
fn case(seed: u64, l: usize, n: usize, tail: Option<usize>, honest_claims: bool) -> Case {
    let mut rng = TestRng(seed);
    let (t, top) = (1usize << n, 1u64 << l);
    // M0: the input words [4, 8), advice words [0, 4) (sent), and some image words near the top.
    let input = InputTerm { k_in: 4 % top, words: (0..4.min(top as usize)).map(|_| rng.next_u64()).collect() };
    let adv = SentTerm { k0: 0, words: (0..4.min(top as usize)).map(|_| rng.next_u64()).collect() };
    let mut mem = std::collections::BTreeMap::new();
    for (j, &w) in adv.words.iter().enumerate() {
        mem.insert(j as u64, w);
    }
    for (j, &w) in input.words.iter().enumerate() {
        mem.insert(input.k_in + j as u64, w);
    }
    for _ in 0..4 {
        mem.insert(top - 1 - rng.next_u64() % (top / 2).max(1), rng.next_u64() | 1);
    }
    let m0: Vec<(u64, u64)> = mem.iter().map(|(&k, &w)| (k, w)).collect();
    let mut cur: std::collections::HashMap<u64, u64> = mem.clone().into_iter().collect();
    let (mut addr, mut inc, mut acc_ld, mut acc_st, mut rv) = (vec![], vec![], vec![], vec![], vec![]);
    for u in 0..t {
        let (a, ld, st, w) = match tail {
            Some(s) if u >= s && u > 0 => (addr[s - 1] as u64, false, false, None),
            _ => match rng.next_u64() % 6 {
                0 => (0, false, false, None),
                1 => (rng.next_u64() % top, true, false, None),
                2 => (top - 1, rng.next_u64() % 2 == 0, true, Some(rng.next_u64())),
                _ => (rng.next_u64() % top, rng.next_u64() % 2 == 0, rng.next_u64() % 2 == 0, Some(rng.next_u64())),
            },
        };
        let old = *cur.get(&a).unwrap_or(&0);
        let new = if st { w.unwrap_or(old) } else { old };
        cur.insert(a, new);
        addr.push(a as u32);
        inc.push(old ^ new);
        acc_ld.push(ld);
        acc_st.push(st);
        rv.push(old);
    }
    let masks = Masks { ld: random_mask(&mut rng, l), st: random_mask(&mut rng, l) };
    let v = (rng.next_u64() % (l as u64 + 1)).min(3) as u32;
    let c = rng.next_u64() % (top >> v);
    let k_out = c << v;
    let output = OutputBlock { v, c, k_out, expected: (0..(1u64 << v)).map(|_| rng.next_u64() % 3).collect() };
    let inputs = (0..2)
        .map(|_| {
            let (o, tt) = (rng.ks(WORD_VARS), rng.ks(n));
            let value = if honest_claims {
                let (e, f) = (crate::eq::eq_table(&tt), WordFold::at(&o));
                rv.iter().enumerate().fold(zero(), |acc, (u, &w)| acc + e[u] * f.fold(w))
            } else {
                rng.k()
            };
            Claim { poly: Poly::Virtual(Segment::RamRv), point: [o, tt].concat(), value }
        })
        .collect();
    Case { l, n, addr, inc, acc_ld, acc_st, m0, masks, output, input, adv, inputs }
}

/// The fast prover's bytes and claims equal the reference's.
#[test]
fn fast_prover_matches_the_reference() {
    let mut count = 0;
    for (seed, l, n) in [(1u64, 6usize, 6usize), (2, 8, 7), (3, 10, 5), (4, 5, 10), (5, 12, 4), (6, 4, 3), (7, 7, 1), (8, 3, 2), (9, 9, 8)] {
        for (tail, honest) in [(None, true), (None, false), (Some((1usize << n) / 2 + 1), true), (Some(1), false)] {
            if tail.is_some_and(|s| s >= 1 << n) {
                continue;
            }
            let c = case(seed * 31 + count, l, n, tail, honest);
            count += 1;
            let bits: Vec<usize> = (0..c.l).collect();
            let terms: Vec<&dyn M0Term> = vec![&c.input, &c.adv];
            let tw = Twist1 { bits: &bits, masks: &c.masks, output: &c.output, terms: &terms };
            let trace = Trace1 { addr: &c.addr, inc: &c.inc, acc_ld: &c.acc_ld, acc_st: &c.acc_st, m0: &c.m0, terms: &terms };
            let mut p1 = jt::jolt_prover(b"kind1-fast");
            let want = tw.prove_reference(&mut p1, &trace, &c.inputs).unwrap();
            let mut p2 = jt::jolt_prover(b"kind1-fast");
            let got = prove(&tw, &mut p2, &trace, &c.inputs).unwrap();
            let what = format!("L={l} n={} tail={tail:?} honest={honest}", c.n);
            assert_eq!(p2.narg(), p1.narg(), "{what}");
            assert_eq!(got, want, "{what}");
            // The verifier takes the honest-claim runs' proofs (the forged accesses are rejected or not, the same
            // for both provers); here only that it reads the whole proof when it accepts.
            let mut v = jt::jolt_verifier(b"kind1-fast", p2.narg());
            if let Ok(out) = tw.verify(&mut v, &c.inputs) {
                assert_eq!(out, got, "{what}");
            }
        }
    }
    assert!(count >= 30);
}
