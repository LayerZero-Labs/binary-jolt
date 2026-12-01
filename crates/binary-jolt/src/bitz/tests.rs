// SPDX-License-Identifier: MIT OR Apache-2.0
//! Protocol tests: an independent oracle of the claim and of the bits' extension, a naive GKR prover the
//! low-entropy prover must match byte for byte, honest round trips of both methods, invalid witnesses and
//! tampered transcripts, and the Fiat–Shamir census against [`super::ledger`].

use super::arith::{Mont, Nat};
use super::gkr::{layer_order, layer_plan, LevelClaim, G_BETA, G_ROUND};
use super::*;
use crate::eq::eq_table;
use crate::protocol::{eq1, gruen_coeffs, jt, one, poly_eval, prove_round, zero, ProverTr, TestRng, VerifierTr, K};
use sha3::Digest;

// ---------------------------------------------------------------------------------------------
// Oracles
// ---------------------------------------------------------------------------------------------

/// Σ_{b,c} rows[b]·cols[c]·bit(b, c) mod q, by exact naturals.
fn oracle_claim(bits: &BitMatrix, rows: &[u128], cols: &[u128], q: u128) -> u128 {
    let mut total = Nat::zero();
    for c in 0..bits.cols() {
        let mut f = Nat::zero();
        for b in 0..bits.rows() {
            if bits.bit(b, c) {
                f.add_u128(rows[b]);
            }
        }
        total.add_assign(&f.mul_u128(cols[c]));
    }
    total.rem(&Mont::new(q))
}

/// The bits' multilinear extension at `point` (flat index b + ℓ₁·c, low variable first).
fn oracle_mle(bits: &BitMatrix, point: &[K]) -> K {
    let e = eq_table(point);
    let mut acc = zero();
    for c in 0..bits.cols() {
        for b in 0..bits.rows() {
            if bits.bit(b, c) {
                acc += e[b + bits.rows() * c];
            }
        }
    }
    acc
}

fn random_bits(rng: &mut TestRng, t: usize, s: usize) -> BitMatrix {
    let words: Vec<u64> = (0..(1usize << (t + s)) / 64).map(|_| rng.next_u64() & rng.next_u64() | (rng.next_u64() & 0x0101)).collect();
    BitMatrix::from_words(t, s, words)
}

fn random_claim(rng: &mut TestRng, p: &Params, bits: &BitMatrix) -> LinearClaim {
    let wide = |rng: &mut TestRng| (((rng.next_u64() as u128) << 64) | rng.next_u64() as u128) % p.q;
    let rows: Vec<u128> = (0..1 << p.t).map(|_| wide(rng)).collect();
    let cols: Vec<u128> = (0..1 << p.s).map(|_| wide(rng)).collect();
    let target = oracle_claim(bits, &rows, &cols, p.q);
    LinearClaim { rows, cols, target }
}

/// The statement both parties bind: the parameters and the claim.
fn statement(p: &Params, claim: &LinearClaim) -> Vec<u8> {
    let mut h = sha3::Sha3_256::new();
    h.update(format!("{p:?}").as_bytes());
    for x in claim.rows.iter().chain(&claim.cols).chain([&claim.target]) {
        h.update(x.to_le_bytes());
    }
    h.finalize().to_vec()
}

fn run(p: &Params, claim: &LinearClaim, bits: &BitMatrix) -> (Vec<u8>, BitClaim) {
    let st = statement(p, claim);
    let mut tr = jt::prover(&st);
    let (out, _) = prove(&mut tr, p, claim, bits).expect("honest proof");
    (tr.narg().to_vec(), out)
}

fn check(p: &Params, claim: &LinearClaim, narg: &[u8]) -> crate::protocol::Result<BitClaim> {
    let st = statement(p, claim);
    let mut v = jt::verifier(&st, narg);
    let out = verify(&mut v, p, claim)?;
    v.finish()?;
    Ok(out)
}

/// Shapes covering the bit rounds, lookup rounds (small mat_log), stored levels (t > 6), tiny and wide column
/// counts.
fn shapes() -> Vec<(usize, usize, usize)> {
    // (6, 8, 3) and (7, 7, 3): blocks of 128 columns share one chunk group (the lookup fast path).
    vec![(6, 0, 22), (6, 2, 22), (7, 3, 22), (7, 3, 2), (8, 1, 3), (9, 4, 4), (10, 2, 22), (10, 3, 5), (6, 8, 3), (7, 7, 3)]
}

// ---------------------------------------------------------------------------------------------
// Honest proofs
// ---------------------------------------------------------------------------------------------

#[test]
fn honest_round_trips_match_the_oracle() {
    let mut rng = TestRng(0xb172);
    for method in [Method::Round1, Method::Method2] {
        for (t, s, mat) in shapes() {
            let mut p = Params::new(t, s, method);
            p.mat_log = mat;
            let bits = random_bits(&mut rng, t, s);
            let claim = random_claim(&mut rng, &p, &bits);
            let (narg, out) = run(&p, &claim, &bits);
            let got = check(&p, &claim, &narg).unwrap_or_else(|e| panic!("{method:?} t {t} s {s} mat {mat}: {e:?}"));
            assert_eq!(got, out, "{method:?} t {t} s {s}");
            assert_eq!(out.point.len(), t + s);
            assert_eq!(out.value, oracle_mle(&bits, &out.point), "{method:?} t {t} s {s}: the bit claim");
        }
    }
}

/// The post-GKR rounds' grinding is at least [`reduce::G_POST`] (their loss is 2): both parties refuse parameters
/// with less, before any message (a caller-supplied `post_grind` of 0 would price each round at 2^-127).
#[test]
fn post_grind_below_its_loss_is_refused() {
    let mut rng = TestRng(0x9057);
    let mut p = Params::new(7, 3, Method::Round1);
    let bits = random_bits(&mut rng, p.t, p.s);
    let claim = random_claim(&mut rng, &p, &bits);
    let (narg, out) = run(&p, &claim, &bits);
    assert_eq!(check(&p, &claim, &narg), Ok(out), "honest at G_POST");
    p.post_grind = reduce::G_POST - 1;
    assert_eq!(check(&p, &claim, &narg), Err(Error::Reject("bitz: unsupported parameters")));
    assert!(prove(&mut jt::prover(&statement(&p, &claim)), &p, &claim, &bits).is_err(), "prover");
}

#[test]
fn extreme_weights_and_bits() {
    // All-ones bits with weights q − 1 (the largest folds), all-zero bits, and zero weights.
    for method in [Method::Round1, Method::Method2] {
        let p = Params::new(7, 2, method);
        for (fill, w) in [(u64::MAX, p.q - 1), (0, p.q - 1), (u64::MAX, 0)] {
            let bits = BitMatrix::from_words(7, 2, vec![fill; 8]);
            let rows = vec![w; 128];
            let cols = vec![w; 4];
            let target = oracle_claim(&bits, &rows, &cols, p.q);
            let claim = LinearClaim { rows, cols, target };
            let (narg, out) = run(&p, &claim, &bits);
            assert_eq!(check(&p, &claim, &narg).unwrap(), out, "{method:?} fill {fill:x}");
            assert_eq!(out.value, oracle_mle(&bits, &out.point));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The low-entropy prover against a naive GKR prover (same transcript, same bytes)
// ---------------------------------------------------------------------------------------------

/// Every level materialized, every round summed directly over the remaining variables (canonical order kept in
/// the table bits), in the protocol's round order.
fn naive_gkr<P: ProverTr>(tr: &mut P, bits: &BitMatrix, images: &[Vec<K>], mat_log: usize, root: LevelClaim) -> LevelClaim {
    let (t, s, nsig) = (bits.log_rows(), bits.log_cols(), images.len());
    let cvars = s + (nsig == 2) as usize;
    let cc = 1usize << cvars;
    let leaves: Vec<K> = (0..(1usize << t) * cc)
        .map(|i| {
            let (b, cp) = (i % (1 << t), i >> t);
            let (sig, c) = (cp >> s, cp & ((1 << s) - 1));
            if bits.bit(b, c) {
                images[sig][b]
            } else {
                one()
            }
        })
        .collect();
    let mut levels = vec![leaves];
    for l in 0..t {
        let prev = &levels[l];
        let n = 1usize << (t - l);
        let next: Vec<K> = (0..(n / 2) * cc)
            .map(|i| {
                let (y, cp) = (i % (n / 2), i / (n / 2));
                prev[2 * y + n * cp] * prev[2 * y + 1 + n * cp]
            })
            .collect();
        levels.push(next);
    }
    let mut c = root;
    for l in (0..t).rev() {
        let plan = layer_plan(t, cvars, l, mat_log);
        let nv = plan.rounds();
        let n = 1usize << (t - l);
        let z: Vec<K> = c.point_y.iter().chain(&c.point_c).copied().collect();
        // Tables over canonical indices x = x_y + 2^(y_vars)·x_c.
        let mut lt: Vec<K> = (0..1usize << nv).map(|x| levels[l][2 * (x % (n / 2)) + n * (x / (n / 2))]).collect();
        let mut rt: Vec<K> = (0..1usize << nv).map(|x| levels[l][2 * (x % (n / 2)) + 1 + n * (x / (n / 2))]).collect();
        let mut vars: Vec<usize> = (0..nv).collect();
        let (mut claim, mut pi) = (c.value, one());
        let mut r = vec![zero(); nv];
        for v in layer_order(&plan) {
            let pos = vars.iter().position(|&x| x == v).unwrap();
            let bit = 1usize << pos;
            let (mut q0, mut q2) = (zero(), zero());
            for x in 0..lt.len() {
                if x & bit != 0 {
                    continue;
                }
                let mut e = one();
                for (j, &var) in vars.iter().enumerate() {
                    if j != pos {
                        e *= if (x >> j) & 1 == 1 { z[var] } else { one() + z[var] };
                    }
                }
                q0 += e * lt[x] * rt[x];
                q2 += e * (lt[x] + lt[x | bit]) * (rt[x] + rt[x | bit]);
            }
            let sp = gruen_coeffs(claim, pi, z[v], q0, &[q2]).unwrap();
            let ch = prove_round(tr, &sp, G_ROUND);
            claim = poly_eval(&sp, ch);
            pi *= eq1(z[v], ch);
            r[v] = ch;
            let fold = |tab: &Vec<K>| -> Vec<K> {
                (0..tab.len() / 2)
                    .map(|x2| {
                        let (lo, hi) = (x2 & (bit - 1), x2 >> pos);
                        let x = lo | (hi << (pos + 1));
                        tab[x] + ch * (tab[x] + tab[x | bit])
                    })
                    .collect()
            };
            lt = fold(&lt);
            rt = fold(&rt);
            vars.remove(pos);
        }
        let lr = [lt[0], rt[0]];
        tr.send(&lr);
        tr.grind(G_BETA);
        let beta = tr.challenge();
        let mut point_y = vec![beta];
        point_y.extend_from_slice(&r[..plan.y_vars]);
        c = LevelClaim { point_y, point_c: r[plan.y_vars..].to_vec(), value: lr[0] + beta * (lr[0] + lr[1]) };
    }
    c
}

#[test]
fn low_entropy_prover_matches_the_naive_gkr() {
    let mut rng = TestRng(0x6a7);
    // Two more shapes with many lookup rounds at every level ≤ 5 (J = 6 and 5 at levels ≤ 3).
    let more = [(10usize, 5usize, 4usize), (9, 6, 3)];
    for nsig in [1usize, 2] {
        for (t, s, mat) in shapes().into_iter().chain(more) {
            let bits = random_bits(&mut rng, t, s);
            let images: Vec<Vec<K>> = (0..nsig).map(|_| rng.ks(1 << t)).collect();
            let cvars = s + (nsig == 2) as usize;
            let point_c = rng.ks(cvars);
            let root = LevelClaim { point_y: vec![], point_c, value: rng.k() };
            let mut b = jt::prover(b"naive");
            let cb = naive_gkr(&mut b, &bits, &images, mat, root.clone());
            // Every lookup limit (passes for the first rounds, then dense rounds on the stored table) gives the naive
            // prover's bytes.
            for lookups in [[usize::MAX; 2], [0, 0], [1, 1], [2, 0], [3, 2], [5, 4], [6, 4]] {
                let mut a = jt::prover(b"naive");
                let ca = forest::Prover::new(&bits, &images, mat).with_lookups(lookups).prove(&mut a, root.clone(), &mut Default::default()).unwrap();
                assert_eq!(ca, cb, "nsig {nsig} t {t} s {s} mat {mat} lookups {lookups:?}");
                assert_eq!(a.narg(), b.narg(), "nsig {nsig} t {t} s {s} mat {mat} lookups {lookups:?}");
            }
        }
    }
}

/// The level-3 product halves multiply to the level-3 tables: T3[y3][σ][v] = lo[v mod 16]·hi[v / 16].
#[test]
fn level3_halves_multiply_to_the_tables() {
    let mut rng = TestRng(0x6a9);
    for nsig in [1usize, 2] {
        let bits = random_bits(&mut rng, 7, 2);
        let images: Vec<Vec<K>> = (0..nsig).map(|_| rng.ks(1 << 7)).collect();
        let pr = forest::Prover::new(&bits, &images, 22);
        let (t3, t3h) = (pr.t3_tables(), pr.t3_halves());
        for y3 in 0..1usize << 4 {
            for sig in 0..nsig {
                let (tab, h) = (&t3[(y3 * nsig + sig) * 256..][..256], &t3h[(y3 * nsig + sig) * 32..][..32]);
                for v in 0..256 {
                    assert_eq!(K::from_raw(tab[v]), K::from_raw(h[v & 15]) * K::from_raw(h[16 + (v >> 4)]), "y3 {y3} σ {sig} v {v}");
                }
            }
        }
    }
}

#[test]
fn forward_levels_are_the_grand_products() {
    let mut rng = TestRng(0x6a8);
    // t = 11 and 12: levels above the fused block of the forward pass; s = 8: several column tiles.
    for (t, s) in [(6usize, 2usize), (8, 3), (11, 2), (12, 1), (7, 8)] {
        let bits = random_bits(&mut rng, t, s);
        let images = vec![rng.ks(1 << t), rng.ks(1 << t)];
        let pr = forest::Prover::new(&bits, &images, 22);
        let (levels, offsets) = pr.forward(&pr.t3_tables());
        let base = t.min(6);
        for l in base..=t {
            let lv = &levels[offsets[l - base]..offsets[l - base + 1]];
            for y in 0..1usize << (t - l) {
                for cp in 0..2usize << s {
                    let (sig, c) = (cp >> s, cp & ((1 << s) - 1));
                    let rows = y << l..(y + 1) << l;
                    let want = rows.fold(one(), |a, b| if bits.bit(b, c) { a * images[sig][b] } else { a });
                    assert_eq!(K::from_raw(lv[(y << (s + 1)) + cp]), want, "t {t} level {l} row {y} column {cp}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Invalid witnesses and tampered transcripts
// ---------------------------------------------------------------------------------------------

/// A prover transcript that lets a closure rewrite each prover message (index, message, challenges so far).
struct Tamper<F: FnMut(usize, &mut Vec<K>, &[K])> {
    inner: jt::P<jt::ProverState>,
    sends: usize,
    chal: Vec<K>,
    f: F,
}

impl<F: FnMut(usize, &mut Vec<K>, &[K])> ProverTr for Tamper<F> {
    fn send(&mut self, v: &[K]) {
        let mut m = v.to_vec();
        (self.f)(self.sends, &mut m, &self.chal);
        self.sends += 1;
        self.inner.send(&m);
    }
    fn challenge(&mut self) -> K {
        let c = self.inner.challenge();
        self.chal.push(c);
        c
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        let c = self.inner.challenges(n);
        self.chal.extend_from_slice(&c);
        c
    }
    fn grind(&mut self, bits: u32) {
        self.inner.grind(bits)
    }
}

impl<F: FnMut(usize, &mut Vec<K>, &[K])> ParGrind for Tamper<F> {
    fn grind_par(&mut self, bits: u32) {
        self.inner.grind_par(bits)
    }
}

/// Prove with message tampering; the verifier's verdict.
fn tampered(p: &Params, claim: &LinearClaim, bits: &BitMatrix, f: impl FnMut(usize, &mut Vec<K>, &[K])) -> crate::protocol::Result<BitClaim> {
    let st = statement(p, claim);
    let mut tr = Tamper { inner: jt::prover(&st), sends: 0, chal: Vec::new(), f };
    let _ = prove(&mut tr, p, claim, bits);
    let narg = tr.inner.narg().to_vec();
    check(p, claim, &narg)
}

/// The message lengths of an honest proof, in order.
fn send_lengths(p: &Params, claim: &LinearClaim, bits: &BitMatrix) -> Vec<usize> {
    let lens = std::cell::RefCell::new(Vec::new());
    let _ = tampered(p, claim, bits, |_, m, _| lens.borrow_mut().push(m.len()));
    lens.into_inner()
}

/// A verdict a sound verifier gives a cheating prover: rejection, or a bit claim the committed bits refute.
fn refuted(r: crate::protocol::Result<BitClaim>, honest: &BitMatrix) -> bool {
    match r {
        Err(_) => true,
        Ok(c) => c.value != oracle_mle(honest, &c.point),
    }
}

#[test]
fn a_wrong_bit_is_caught() {
    let mut rng = TestRng(0xbad1);
    for method in [Method::Round1, Method::Method2] {
        for (t, s, mat) in [(7usize, 3usize, 22usize), (8, 2, 3)] {
            let mut p = Params::new(t, s, method);
            p.mat_log = mat;
            let bits = random_bits(&mut rng, t, s);
            let claim = random_claim(&mut rng, &p, &bits);
            for (b, c) in [(0usize, 0usize), ((1 << t) - 1, (1 << s) - 1), (37, 1), (64, 2)] {
                let mut bad = bits.clone();
                bad.flip(b, c);
                // (1) The whole proof on the flipped bits: the folds no longer match the claim.
                let st = statement(&p, &claim);
                let mut tr = jt::prover(&st);
                let _ = prove(&mut tr, &p, &claim, &bad);
                assert!(check(&p, &claim, tr.narg()).is_err(), "{method:?} flipped ({b}, {c}): folds");
                // (2) Honest folds, GKR and reduction on the flipped bits.
                let mut tr = jt::prover(&st);
                let _ = prove_split(&mut tr, &p, &claim, &bits, &bad, None);
                let r = check(&p, &claim, tr.narg());
                assert!(refuted(r, &bits), "{method:?} flipped ({b}, {c}): GKR");
            }
        }
    }
}

#[test]
fn wrong_fold_values_are_rejected() {
    let mut rng = TestRng(0xbad2);
    let (t, s) = (7usize, 3usize);
    // Round 1: messages are µ′ (#0), folds (#1).
    let p = Params::new(t, s, Method::Round1);
    let mut bits = random_bits(&mut rng, t, s);
    for b in 0..1 << t {
        bits.set(b, 0, false); // column 0 folds to 0
    }
    let claim = random_claim(&mut rng, &p, &bits);
    let r1 = p.round1();
    let qp = |chal: &[K]| prime::sample_prime(chal[0].to_raw(), r1.a, r1.b).unwrap().q;
    let cases: Vec<(&str, Box<dyn Fn(&mut Vec<K>, &[K])>)> = vec![
        (
            "µ′ + q (same residue)",
            Box::new(|m, _| {
                let mu = fold::decode_mu_prime(m);
                let mut x = mu.clone();
                x.add_u128(FP128);
                *m = fold::encode_mu_prime(&x);
            }),
        ),
        ("µ′ + 1", Box::new(|m, _| m[0] += one())),
    ];
    for (name, f) in &cases {
        assert!(
            tampered(&p, &claim, &bits, |i, m, ch| if i == 0 {
                f(m, ch)
            })
            .is_err(),
            "round 1: {name}"
        );
    }
    let fold_cases: Vec<(&str, Box<dyn Fn(&mut Vec<K>, &[K])>)> = vec![
        ("µ_c + q′ (same residue mod q′)", Box::new(move |m, ch| m[3] = K::from_raw(m[3].to_raw() + qp(ch)))),
        ("µ_c + 1", Box::new(|m, _| m[1] = K::from_raw(m[1].to_raw() + 1))),
        ("µ_0 = 2^128 − 1 (≡ 0 mod 2^128 − 1, wrong over Z)", Box::new(|m, _| m[0] = K::from_raw(u128::MAX))),
        ("µ_c above ℓ₁(q′ − 1)", Box::new(move |m, ch| m[2] = K::from_raw(((qp(ch) - 1) << t) + 1))),
        ("two folds swapped", Box::new(|m, _| m.swap(1, 2))),
    ];
    for (name, f) in &fold_cases {
        assert!(
            tampered(&p, &claim, &bits, |i, m, ch| if i == 1 {
                f(m, ch)
            })
            .is_err(),
            "round 1: {name}"
        );
    }
    // Method 2: messages are m (#0), packed ν (#1).
    let p = Params::new(t, s, Method::Method2);
    let claim = random_claim(&mut rng, &p, &bits);
    let m_cases: Vec<(&str, Box<dyn Fn(&mut Vec<K>)>)> = vec![
        ("m_0 = 2^128 − 1 (non-canonical 0)", Box::new(|m| m[0] = K::from_raw(u128::MAX))),
        ("m_c + 1", Box::new(|m| m[1] = K::from_raw(m[1].to_raw().wrapping_add(1)))),
        ("m_c + q (same residue mod q)", Box::new(|m| m[1] = K::from_raw(m[1].to_raw().wrapping_add(FP128)))),
    ];
    for (name, f) in &m_cases {
        assert!(
            tampered(&p, &claim, &bits, |i, m, _| if i == 0 {
                f(m)
            })
            .is_err(),
            "method 2: {name}"
        );
    }
    let per = fold::nu_per_elem(t);
    let nu_cases: Vec<(&str, Box<dyn Fn(&mut Vec<K>)>)> = vec![
        // a_j wrong: ν_1 + ℓ₁ keeps ν mod ℓ₁, so the CRT value and the target check are unchanged.
        ("ν_1 + ℓ₁ (wrong a_j)", Box::new(move |m| m[0] = K::from_raw(m[0].to_raw() + ((1u128 << t) << fold::nu_bits(t))))),
        ("ν_0 above ℓ₁(ℓ₁ − 1)", Box::new(move |m| m[0] = K::from_raw(m[0].to_raw() | ((1u128 << (2 * t)) - 1)))),
        ("padding bit", Box::new(move |m| m[0] = K::from_raw(m[0].to_raw() | (1u128 << (per * fold::nu_bits(t)))))),
    ];
    for (name, f) in &nu_cases {
        assert!(
            tampered(&p, &claim, &bits, |i, m, _| if i == 1 {
                f(m)
            })
            .is_err(),
            "method 2: {name}"
        );
    }
}

#[test]
fn tampered_gkr_messages_are_rejected() {
    let mut rng = TestRng(0xbad3);
    for method in [Method::Round1, Method::Method2] {
        let mut p = Params::new(8, 2, method);
        p.mat_log = 3;
        let bits = random_bits(&mut rng, 8, 2);
        let claim = random_claim(&mut rng, &p, &bits);
        let lens = send_lengths(&p, &claim, &bits);
        let first3 = lens.iter().position(|&l| l == 3).unwrap();
        let last3 = lens.iter().rposition(|&l| l == 3).unwrap();
        // The layers' (L, R) messages: the length-2 messages among the degree-3 rounds, and the one right after.
        let lr: Vec<usize> = (first3..=last3 + 1).filter(|&i| lens[i] == 2).collect();
        assert_eq!(lr.len(), p.t, "{method:?}: one (L, R) per layer");
        for &i in [lr[0], lr[p.t / 2], lr[p.t - 1]].iter() {
            // A consistent product: (L + 1, L·R/(L + 1)) passes the layer check, the next layer must fail.
            let r = tampered(&p, &claim, &bits, |j, m, _| {
                if j == i {
                    use jolt_algebra::Field;
                    let l1 = m[0] + one();
                    m[1] = m[0] * m[1] * l1.inverse().unwrap();
                    m[0] = l1;
                }
            });
            assert!(refuted(r, &bits), "{method:?}: (L, R) of message {i}");
        }
        let rounds: Vec<usize> = (first3..=last3).filter(|&i| lens[i] == 3).collect();
        for &i in [rounds[0], rounds[5], rounds[rounds.len() / 2], *rounds.last().unwrap()].iter() {
            for e in 0..3 {
                let r = tampered(&p, &claim, &bits, |j, m, _| {
                    if j == i {
                        m[e] += one()
                    }
                });
                assert!(refuted(r, &bits), "{method:?}: round message {i} element {e}");
            }
        }
        // The post-GKR rounds and the final value.
        let post: Vec<usize> = (last3 + 2..lens.len()).collect();
        for &i in [post[0], post[post.len() / 2], *post.last().unwrap()].iter() {
            assert!(
                refuted(
                    tampered(&p, &claim, &bits, |j, m, _| if j == i {
                        m[0] += one()
                    }),
                    &bits
                ),
                "{method:?}: post {i}"
            );
        }
    }
}

#[test]
fn tampered_transcripts_are_rejected() {
    let mut rng = TestRng(0xbad4);
    for method in [Method::Round1, Method::Method2] {
        let p = Params::new(7, 2, method);
        let bits = random_bits(&mut rng, 7, 2);
        let claim = random_claim(&mut rng, &p, &bits);
        let (narg, _) = run(&p, &claim, &bits);
        // Single-byte changes across the proof.
        for pos in (0..narg.len()).step_by(narg.len() / 97 + 1).chain([narg.len() - 1]) {
            let mut bad = narg.clone();
            bad[pos] ^= 0x20;
            assert!(refuted(check(&p, &claim, &bad), &bits), "{method:?}: byte {pos} of {}", narg.len());
        }
        // Truncated, extended, another statement, another claim target.
        assert!(check(&p, &claim, &narg[..narg.len() - 1]).is_err());
        let mut longer = narg.clone();
        longer.push(0);
        assert!(check(&p, &claim, &longer).is_err());
        let mut v = jt::verifier(b"another statement", &narg);
        assert!(verify(&mut v, &p, &claim).is_err());
        let mut other = claim.clone();
        other.target = (other.target + 1) % p.q;
        let mut v = jt::verifier(&statement(&p, &claim), &narg);
        assert!(verify(&mut v, &p, &other).is_err(), "{method:?}: wrong target");
    }
}

// ---------------------------------------------------------------------------------------------
// Fiat–Shamir census
// ---------------------------------------------------------------------------------------------

struct Counting<V> {
    inner: V,
    sites: Vec<(usize, u32)>,
    pending: u32,
}

impl<V: VerifierTr> VerifierTr for Counting<V> {
    fn recv(&mut self, n: usize) -> crate::protocol::Result<Vec<K>> {
        self.inner.recv(n)
    }
    fn challenge(&mut self) -> K {
        self.sites.push((1, std::mem::take(&mut self.pending)));
        self.inner.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        if n > 0 {
            self.sites.push((n, std::mem::take(&mut self.pending)));
        }
        self.inner.challenges(n)
    }
    fn check_grind(&mut self, bits: u32) -> crate::protocol::Result<()> {
        if bits > 0 {
            self.pending = bits;
        }
        self.inner.check_grind(bits)
    }
    fn observe_draw(&mut self, field: crate::protocol::DrawField, elements: usize) {
        self.inner.observe_draw(field, elements);
    }
}

#[test]
fn census_matches_the_ledger() {
    let mut rng = TestRng(0xce5);
    for method in [Method::Round1, Method::Method2] {
        for (t, s, mat) in [(7usize, 3usize, 22usize), (9, 2, 4)] {
            let mut p = Params::new(t, s, method);
            p.mat_log = mat;
            let bits = random_bits(&mut rng, t, s);
            let claim = random_claim(&mut rng, &p, &bits);
            let (narg, _) = run(&p, &claim, &bits);
            let st = statement(&p, &claim);
            let mut v = Counting { inner: jt::verifier(&st, &narg), sites: Vec::new(), pending: 0 };
            verify(&mut v, &p, &claim).unwrap();
            let want: Vec<(usize, u32)> = ledger::sites(&p).iter().map(|s| (s.elements, s.grind)).collect();
            assert_eq!(v.sites, want, "{method:?} t {t} s {s}");
        }
    }
}

#[test]
fn layer_rounds_follow_the_plan() {
    // The prover's layer order is the verifier's (any mismatch fails the round trip); the plan's early rounds
    // are the bit and lookup rounds of the low layers.
    let p = layer_plan(10, 3, 1, 4);
    assert_eq!((p.k_bit, p.j_look), (2, 5));
    assert_eq!(layer_order(&p)[..7], [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(layer_order(&p)[7], p.y_vars);
}

use super::arith::FP128;

// ---------------------------------------------------------------------------------------------
// One point for many claims (routing study R2: one row point and one bit point for the M stage)
// ---------------------------------------------------------------------------------------------

/// Σ_{b,c} rows[b]·cols[c]·bit(b, c), directly.
fn oracle_tensor(bits: &BitMatrix, rows: &[K], cols: &[K]) -> K {
    let mut acc = zero();
    for c in 0..bits.cols() {
        for b in 0..bits.rows() {
            if bits.bit(b, c) {
                acc += rows[b] * cols[c];
            }
        }
    }
    acc
}

/// Caller claims of the kinds the M stage routes: an evaluation at a random point, and a block claim (the 64-bit
/// word selected by row bits 6..8 at a bit point and a row point).
fn extra_claims(rng: &mut TestRng, bits: &BitMatrix) -> Vec<TensorClaim> {
    let (t, s) = (bits.log_rows(), bits.log_cols());
    let pt = rng.ks(t + s);
    let mut out = vec![TensorClaim::at_point(&pt, t, oracle_mle(bits, &pt))];
    let (rf, rj, rc) = (rng.ks(6), rng.ks(t - 8), rng.ks(s));
    let (ef, ej) = (eq_table(&rf), eq_table(&rj));
    let rows: Vec<K> = (0..1usize << t).map(|b| if (b >> 6) & 3 == 2 { ef[b & 63] * ej[b >> 8] } else { zero() }).collect();
    let cols = eq_table(&rc);
    let value = oracle_tensor(bits, &rows, &cols);
    out.push(TensorClaim { rows, cols, value });
    out
}

#[test]
fn batched_reduction_ends_at_one_point() {
    let mut rng = TestRng(0x0e1);
    for method in [Method::Round1, Method::Method2] {
        for (t, s, mat) in [(8usize, 0usize, 22usize), (8, 3, 22), (10, 2, 5)] {
            let mut p = Params::new(t, s, method);
            p.mat_log = mat;
            let bits = random_bits(&mut rng, t, s);
            let claim = random_claim(&mut rng, &p, &bits);
            let extra = extra_claims(&mut rng, &bits);
            let st = statement(&p, &claim);
            let mut tr = jt::prover(&st);
            let (out, _) = prove_batched(&mut tr, &p, &claim, &bits, &extra).unwrap();
            let narg = tr.narg().to_vec();
            let mut v = Counting { inner: jt::verifier(&st, &narg), sites: Vec::new(), pending: 0 };
            let got = verify_batched(&mut v, &p, &claim, &extra).unwrap_or_else(|e| panic!("{method:?} t {t} s {s}: {e:?}"));
            assert_eq!(got, out);
            assert_eq!(out.value, oracle_mle(&bits, &out.point), "{method:?} t {t} s {s}: one bit claim");
            let want: Vec<(usize, u32)> = ledger::sites_batched(&p, extra.len()).iter().map(|x| (x.elements, x.grind)).collect();
            assert_eq!(v.sites, want, "{method:?} t {t} s {s}: census");
            v.inner.finish().unwrap();
            // A wrong value of either caller claim is refuted.
            for i in 0..extra.len() {
                let mut bad = extra.clone();
                bad[i].value += one();
                let mut tr = jt::prover(&st);
                let _ = prove_batched(&mut tr, &p, &claim, &bits, &bad);
                let mut v = jt::verifier(&st, tr.narg());
                assert!(refuted(verify_batched(&mut v, &p, &claim, &bad), &bits), "{method:?} wrong extra value {i}");
            }
        }
    }
}

#[test]
fn standalone_batch_merges_points() {
    let mut rng = TestRng(0x0e2);
    for (t, s) in [(6usize, 0usize), (7, 4), (9, 1)] {
        let bits = random_bits(&mut rng, t, s);
        let claims: Vec<TensorClaim> = (0..3)
            .map(|_| {
                let pt = rng.ks(t + s);
                TensorClaim::at_point(&pt, t, oracle_mle(&bits, &pt))
            })
            .collect();
        for k in 1..=3 {
            let mut p = jt::prover(b"batch");
            let out = reduce::batch_prove(&mut p, &bits, &claims[..k], reduce::G_POST);
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"batch", &narg);
            assert_eq!(reduce::batch_verify(&mut v, t, s, &claims[..k], reduce::G_POST).unwrap(), out);
            v.finish().unwrap();
            assert_eq!(out.value, oracle_mle(&bits, &out.point));
        }
        // row_mle and column_sums against the bit walk.
        let beta = rng.ks(t);
        let g = reduce::row_mle(&bits, &beta);
        let eb = eq_table(&beta);
        for c in 0..bits.cols() {
            let want = (0..bits.rows()).fold(zero(), |a, b| if bits.bit(b, c) { a + eb[b] } else { a });
            assert_eq!(g[c], want);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The t rule's shapes (rv64imac.md M12′: t up to 23) and the verifier's row images
// ---------------------------------------------------------------------------------------------

/// A claim whose target comes from the prover's exact folds (the Nat oracle is too slow at 2^23 rows).
fn folded_claim(rng: &mut TestRng, p: &Params, bits: &BitMatrix) -> LinearClaim {
    let wide = |rng: &mut TestRng| (((rng.next_u64() as u128) << 64) | rng.next_u64() as u128) % p.q;
    let rows: Vec<u128> = (0..1 << p.t).map(|_| wide(rng)).collect();
    let cols: Vec<u128> = (0..1 << p.s).map(|_| wide(rng)).collect();
    let target = fold::mu_prime(&cols, &fold::exact_folds(bits, &rows)).rem(&Mont::new(p.q));
    LinearClaim { rows, cols, target }
}

/// The verifier's row images (computed four at a time from the claim, [`LazyImages`]) equal the prover's stored ones,
/// and w̃(β) from either equals the direct sum Σ_b eq(α, b)·eq(β, b)·Σ_σ e_σ·(A^σ_b + 1), for both methods, t from
/// MIN_T up, q′ of every window count.
#[test]
fn verifier_row_images_match_the_provers() {
    let mut rng = TestRng(0x1a2e);
    for t in [6usize, 7, 9, 12] {
        let wide = |rng: &mut TestRng| (((rng.next_u64() as u128) << 64) | rng.next_u64() as u128) % FP128;
        let rows: Vec<u128> = (0..1 << t).map(|_| wide(&mut rng)).collect();
        for log_bits in [t, 30, 36] {
            let r1 = prime::round1_params(t, log_bits, 128);
            let qp = prime::sample_prime(wide(&mut rng), r1.a, r1.b).unwrap().q;
            let mask = (1u128 << t) - 1;
            for (method, lazy, ex) in [
                (
                    Method::Round1,
                    LazyImages::round1(&rows, qp),
                    Exponents { rows: vec![(rows.iter().map(|&x| x % qp).collect(), bits_of(qp))], cols: vec![] },
                ),
                (
                    Method::Method2,
                    LazyImages { rows: &rows, kind: LazyKind::Method2 { t } },
                    Exponents { rows: vec![(rows.clone(), 128), (rows.iter().map(|&x| x & mask).collect(), t as u32)], cols: vec![] },
                ),
            ] {
                let (stored, _) = ex.images();
                let comb = expo::Comb::generator();
                for (sigma, im) in stored.iter().enumerate() {
                    let exps: Vec<u128> = ex.rows[sigma].0.clone();
                    assert_eq!(im, &exps.iter().map(|&e| crate::intmul::field::pow(crate::intmul::field::generator(), e)).collect::<Vec<_>>(), "{method:?} t {t}");
                    assert_eq!(im, &comb.pows(&exps));
                }
                assert_eq!(lazy.stored(), stored, "{method:?} t {t} q′ {qp}");
                let (alpha, beta) = (rng.ks(t), rng.ks(t));
                let eqs: Vec<K> = if method == Method::Round1 { vec![one()] } else { rng.ks(2) };
                let (ea, eb) = (eq_table(&alpha), eq_table(&beta));
                let want = (0..1usize << t).fold(zero(), |a, b| a + ea[b] * eb[b] * eqs.iter().zip(&stored).fold(zero(), |f, (&e, im)| f + e * (im[b] + one())));
                assert_eq!(reduce::image_sum(&alpha, &beta, &eqs, &lazy), want, "{method:?} t {t}");
                assert_eq!(reduce::image_sum(&alpha, &beta, &eqs, &reduce::StoredImages(&stored)), want, "{method:?} t {t}");
            }
        }
    }
}

/// The t rule's shapes (t = 18, 20, 23 with a few columns, synthetic sizes): honest proofs verify, and forged folds
/// are rejected (the same forgeries as [`wrong_fold_values_are_rejected`], at the new t).
#[test]
fn rule_shapes_verify_and_reject_forged_folds() {
    let mut rng = TestRng(0x7a23);
    for (t, s) in [(18usize, 2usize), (20, 1), (23, 1)] {
        let p = Params::new(t, s, Method::Round1);
        let mut bits = random_bits(&mut rng, t, s);
        for b in 0..1 << t {
            bits.set(b, 0, false); // column 0 folds to 0
        }
        let claim = folded_claim(&mut rng, &p, &bits);
        let (narg, out) = run(&p, &claim, &bits);
        assert_eq!(check(&p, &claim, &narg).unwrap(), out, "t {t}");
        if t <= 20 {
            assert_eq!(out.value, oracle_mle(&bits, &out.point), "t {t}: the bit claim");
        }
        let r1 = p.round1();
        let qp = move |chal: &[K]| prime::sample_prime(chal[0].to_raw(), r1.a, r1.b).unwrap().q;
        let last = (1usize << s) - 1;
        let fold_cases: Vec<(&str, Box<dyn Fn(&mut Vec<K>, &[K])>)> = vec![
            ("µ_c + q′ (same residue mod q′)", Box::new(move |m, ch| m[last] = K::from_raw(m[last].to_raw() + qp(ch)))),
            ("µ_c + 1", Box::new(move |m, _| m[last] = K::from_raw(m[last].to_raw() + 1))),
            ("µ_0 = 2^128 − 1", Box::new(|m, _| m[0] = K::from_raw(u128::MAX))),
            ("µ_c above ℓ₁(q′ − 1)", Box::new(move |m, ch| m[last] = K::from_raw(((qp(ch) - 1) << t) + 1))),
            ("two folds swapped", Box::new(move |m, _| m.swap(0, last))),
        ];
        for (name, f) in &fold_cases {
            assert!(tampered(&p, &claim, &bits, |i, m, ch| if i == 1 { f(m, ch) }).is_err(), "t {t}: {name}");
        }
    }
}

/// A prover whose GKR and post-GKR sumcheck run on forged row images that leave every column product unchanged (two
/// rows with identical bits, one image ×g and the other ×g⁻¹) passes the GKR and is refuted where the verifier's own
/// row images enter, at the post-GKR check's final product ([`reduce::image_sum`]). Row pairs straddle its blocks
/// (four rows at a time, low tables of 2^⌈t/2⌉ rows) and the last row; at t = 7 for both methods and both batches,
/// at t = 23 for Round 1.
#[test]
fn forged_row_images_are_refuted() {
    let mut rng = TestRng(0x1f0e);
    let g = crate::intmul::field::generator();
    let g_inv = crate::intmul::field::pow(g, u128::MAX - 1);
    assert_eq!(g * g_inv, one());
    for (t, s, methods) in [(7usize, 2usize, vec![Method::Round1, Method::Method2]), (23, 1, vec![Method::Round1])] {
        let h = t.div_ceil(2);
        let pairs = if t == 7 { vec![(0, 1), (3, 4), ((1 << h) - 1, 1 << h), (5, (1 << t) - 1)] } else { vec![((1 << h) - 1, 1 << h), (5, (1 << t) - 1)] };
        for method in methods {
            let p = Params::new(t, s, method);
            let mut bits = random_bits(&mut rng, t, s);
            for &(b0, b1) in &pairs {
                for c in 0..1 << s {
                    bits.set(b0, c, true);
                    bits.set(b1, c, true);
                }
            }
            let claim = if t == 7 { random_claim(&mut rng, &p, &bits) } else { folded_claim(&mut rng, &p, &bits) };
            let st = statement(&p, &claim);
            for sigma in 0..p.cvars() - p.s + 1 {
                for &(b0, b1) in &pairs {
                    forge::IMAGES.with(|c| {
                        *c.borrow_mut() = Some(Box::new(move |im: &mut [Vec<K>]| {
                            im[sigma][b0] *= g;
                            im[sigma][b1] *= g_inv;
                        }))
                    });
                    let mut tr = jt::prover(&st);
                    let proved = prove(&mut tr, &p, &claim, &bits);
                    forge::reset();
                    assert!(proved.is_ok(), "{method:?} t {t}: the forged prover completes");
                    match check(&p, &claim, tr.narg()) {
                        Err(Error::Reject("bitz reduce: final product")) => {}
                        other => panic!("{method:?} t {t}: forged images σ {sigma} rows ({b0}, {b1}): {other:?}"),
                    }
                }
            }
        }
    }
}

/// The verifier reads every claim row: an honest proof of claim C, checked against C with one row weight changed
/// (the same transcript statement, so only the verifier's row images differ), is rejected at the post-GKR check's
/// final product, for every row at t = 7 and for rows at the blocks' boundaries at t = 12 (every row has a set bit;
/// a row without one carries no weight).
#[test]
fn verifier_reads_every_row() {
    let mut rng = TestRng(0x0060_5eee);
    for (t, s, every) in [(7usize, 2usize, true), (12, 1, false)] {
        let p = Params::new(t, s, Method::Round1);
        let mut bits = random_bits(&mut rng, t, s);
        for b in 0..1 << t {
            bits.set(b, 0, true);
        }
        let claim = random_claim(&mut rng, &p, &bits);
        let st = b"bitz rows";
        let mut tr = jt::prover(st);
        let (out, _) = prove(&mut tr, &p, &claim, &bits).expect("honest proof");
        let narg = tr.narg().to_vec();
        let mut v = jt::verifier(st, &narg);
        assert_eq!(verify(&mut v, &p, &claim).unwrap(), out);
        v.finish().unwrap();
        let (h, n) = (t.div_ceil(2), 1usize << t);
        let probe: Vec<usize> = if every { (0..n).collect() } else { vec![0, 1, 2, 3, 4, 5, (1 << h) - 1, 1 << h, (1 << h) + 1, n / 2 - 1, n / 2, n - 4, n - 1] };
        for b in probe {
            let mut forged = claim.clone();
            forged.rows[b] = (forged.rows[b] + 1) % FP128;
            let mut v = jt::verifier(st, &narg);
            match verify(&mut v, &p, &forged) {
                Err(Error::Reject("bitz reduce: final product")) => {}
                other => panic!("t {t} row {b}: {other:?}"),
            }
        }
    }
}
