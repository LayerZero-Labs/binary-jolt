//! RAM Twist kind 1 (J6.5) on small windows (L = 6, n = 6): the honest dense reference prover is accepted and its
//! output claims are true (dense oracles); every forgery is rejected and is accepted once its constraint is removed
//! from both sides (the mutation check): a load of a load-forbidden word, a store to a store-forbidden word (the text,
//! the panic word with p = 0), a statement output word or panic bit that the final RAM does not hold, a false sent M0
//! value and a false ramrv claim.

use super::*;
use crate::eq::eq_table;
use crate::protocol::{jt, mle, TestRng};
use crate::twist::WordFold;
use crate::jolt_mode::ram::m0::InputTerm;
use crate::jolt_mode::ram::masks::Mask;

const L: usize = 6;
const N: usize = 6;
// A small layout in window indices (J6.1's roles): advice [0, 4), inputs [4, 8), outputs [8, 12), panic 12,
// termination 13, io_end 14, RAM_START 16, text [16, 20), image [16, 24), canary [40, 42), heap end 56.
const ADV: std::ops::Range<u64> = 0..4;
const K_IN: u64 = 4;
const K_OUT: u64 = 8;
const K_PAN: u64 = 12;
const K_TERM: u64 = 13;
const K_IOEND: u64 = 14;
const K_RAM: u64 = 16;
const TEXT: (u64, u64) = (16, 20);
const IMAGE: u64 = 16;
const CANARY: (u64, u64) = (40, 42);
const K_H: u64 = 56;

fn masks(panic: bool) -> Masks {
    let top = 1 << L;
    let pan = if panic { (0, 0) } else { (K_PAN, K_PAN + 1) };
    Masks {
        ld: Mask::merged(&[(K_PAN, K_RAM), (K_H, top)], top),
        st: Mask::merged(&[(0, K_OUT), pan, (K_IOEND, K_RAM), TEXT, CANARY, (K_H, top)], top),
    }
}

/// An M0 term whose prover sends its whole value (as AdU sends Ũ's): the words at [k0, k0 + len), one claim each
/// point (a stand-in for U's Mosaic claim, checked against the oracle).
struct SentTerm {
    k0: u64,
    words: Vec<u64>,
}

impl SentTerm {
    fn value(&self, nu: &[K], r_k: &[K]) -> K {
        let f = WordFold::at(nu);
        self.words.iter().enumerate().fold(zero(), |acc, (j, &w)| acc + crate::twist::eq_int(r_k, self.k0 + j as u64) * f.fold(w))
    }
}

impl M0Term for SentTerm {
    fn sent_per_point(&self) -> usize {
        1
    }
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        vec![self.value(nu, r_k)]
    }
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        let claim = Claim { poly: Poly::Committed(Component::U), point: [nu, r_k].concat(), value: sent[0] };
        Ok((sent[0], Claims { claims: vec![claim], ..Claims::default() }))
    }
}

/// A run's columns and memory, and the statement's expected words on W_o.
struct Run {
    addr: Vec<u32>,
    inc: Vec<u64>,
    acc_ld: Vec<bool>,
    acc_st: Vec<bool>,
    rv: Vec<u64>,
    m0: Vec<(u64, u64)>,
    adv: SentTerm,
    input: InputTerm,
    image: InputTerm,
    fin: Vec<u64>,
}

/// An honest run of 2^N cycles from M0: loads from load-allowed words, stores to store-allowed words (outputs,
/// stack and heap), the termination word set to 1 (p = 0) or the panic word set to 1 (p = 1), idle cycles at 0.
/// `forge` overrides one cycle: (cycle, address, load, store, new word).
/// A forged cycle's new word that restores the word M0 held there (a store-then-restore).
const RESTORE: u64 = u64::MAX - 0x5e;

fn run(seed: u64, panic: bool, forges: &[(usize, u64, bool, bool, u64)]) -> Run {
    let mut rng = TestRng(seed);
    let adv = SentTerm { k0: ADV.start, words: (ADV).map(|_| rng.next_u64()).collect() };
    let input = InputTerm { k_in: K_IN, words: (0..4).map(|_| rng.next_u64()).collect() };
    let image = InputTerm { k_in: IMAGE, words: (0..8).map(|_| rng.next_u64()).collect() };
    let mut mem = vec![0u64; 1 << L];
    for (j, &w) in adv.words.iter().enumerate() {
        mem[(adv.k0 + j as u64) as usize] = w;
    }
    for t in [&input, &image] {
        for (j, &w) in t.words.iter().enumerate() {
            mem[(t.k_in + j as u64) as usize] = w;
        }
    }
    let initial = mem.clone();
    let m0: Vec<(u64, u64)> = mem.iter().enumerate().filter(|(_, &w)| w != 0).map(|(k, &w)| (k as u64, w)).collect();
    let ms = masks(panic);
    let loadable: Vec<u64> = (0..1u64 << L).filter(|&k| !ms.ld.contains(k)).collect();
    let storable: Vec<u64> = (0..1u64 << L).filter(|&k| !ms.st.contains(k) && k != K_TERM && k != K_PAN).collect();
    let t_len = 1usize << N;
    let mut r = Run { addr: vec![], inc: vec![], acc_ld: vec![], acc_st: vec![], rv: vec![], m0, adv, input, image, fin: vec![] };
    for t in 0..t_len {
        let (a, ld, st, new) = match forges.iter().find(|f| f.0 == t) {
            Some(&(_, a, ld, st, w)) => (a, ld, st, Some(if w == RESTORE { initial[a as usize] } else { w })),
            _ if t == t_len - 1 => (if panic { K_PAN } else { K_TERM }, false, true, Some(1)),
            _ => match rng.next_u64() % 4 {
                0 => (0, false, false, None),
                1 => (loadable[(rng.next_u64() % loadable.len() as u64) as usize], true, false, None),
                2 => (storable[(rng.next_u64() % storable.len() as u64) as usize], false, true, Some(rng.next_u64())),
                _ => (storable[(rng.next_u64() % storable.len() as u64) as usize], true, true, Some(rng.next_u64())),
            },
        };
        let old = mem[a as usize];
        let w = if st { new.unwrap_or(old) } else { old };
        r.addr.push(a as u32);
        r.rv.push(old);
        r.inc.push(old ^ w);
        r.acc_ld.push(ld);
        r.acc_st.push(st);
        mem[a as usize] = w;
    }
    r.fin = (K_OUT..K_IOEND).map(|k| mem[k as usize]).collect();
    r
}

fn output_block(expected: Vec<u64>) -> OutputBlock {
    // W_o = [8, 14) lies in the aligned block [8, 16): v = 3, c = 1.
    OutputBlock { v: 3, c: 1, k_out: K_OUT, expected }
}

/// The ramrv claims at random points: ramrv(ρ_o ‖ ρ_t) = Σ_t eq(ρ_t, t) fold_ρ_o(rv(t)).
fn inputs(r: &Run, rng: &mut TestRng) -> Vec<Claim> {
    (0..2)
        .map(|_| {
            let (o, t) = (rng.ks(WORD_VARS), rng.ks(N));
            let (e, f) = (eq_table(&t), WordFold::at(&o));
            let value = r.rv.iter().enumerate().fold(zero(), |acc, (u, &w)| acc + e[u] * f.fold(w));
            Claim { poly: Poly::Virtual(Segment::RamRv), point: [o, t].concat(), value }
        })
        .collect()
}

/// Proves with the reference prover and verifies; Ok(claims) when accepted.
fn prove_verify(r: &Run, panic: bool, expected: Vec<u64>, ins: &[Claim], lie: Option<usize>) -> Result<Claims> {
    let bits: Vec<usize> = (0..L).collect();
    let ms = masks(panic);
    let out = output_block(expected);
    let terms: [&dyn M0Term; 3] = [&r.input, &r.image, &r.adv];
    let tw = Twist1 { bits: &bits, masks: &ms, output: &out, terms: &terms };
    let trace = Trace1 { addr: &r.addr, inc: &r.inc, acc_ld: &r.acc_ld, acc_st: &r.acc_st, m0: &r.m0, terms: &terms };
    let mut p = jt::prover(b"twist1");
    let claims = tw.prove_reference(&mut p, &trace, ins)?;
    let mut narg = p.narg().to_vec();
    if let Some(i) = lie {
        // Flip a bit of the i-th sent field element from the end (16 bytes each).
        let at = narg.len() - 16 * (i + 1);
        narg[at] ^= 1;
    }
    let mut v = jt::verifier(b"twist1", &narg);
    let got = tw.verify(&mut v, ins)?;
    if lie.is_none() {
        assert_eq!(got, claims, "the verifier's claims are the prover's");
    }
    Ok(got)
}

fn with_mutation<T>(bits: u8, f: impl FnOnce() -> T) -> T {
    super::MUTATE.with(|m| m.set(bits));
    let out = f();
    super::MUTATE.with(|m| m.set(0));
    out
}

fn bitk(b: bool) -> K {
    if b {
        K::from_raw(1)
    } else {
        zero()
    }
}

/// Every output claim of an honest proof is true (dense oracles over the run's columns).
fn check_claims(r: &Run, c: &Claims) {
    let t_len = 1usize << N;
    let incs = |nu: &[K], pt: &[K]| {
        let f = WordFold::at(nu);
        mle(&r.inc.iter().map(|&w| f.fold(w)).collect::<Vec<_>>(), pt)
    };
    let mut n_inc = 0;
    for cl in &c.claims {
        match cl.poly {
            Poly::Committed(Component::IncRam) => {
                let (nu, pt) = cl.point.split_at(WORD_VARS);
                assert_eq!(cl.value, incs(nu, pt));
                n_inc += 1;
            }
            Poly::Committed(Component::U) => {
                let (nu, r_k) = cl.point.split_at(WORD_VARS);
                assert_eq!(cl.value, r.adv.value(nu, r_k));
            }
            Poly::Virtual(Segment::AccLd) => assert_eq!(cl.value, mle(&r.acc_ld.iter().map(|&b| bitk(b)).collect::<Vec<_>>(), &cl.point)),
            Poly::Virtual(Segment::AccSt) => assert_eq!(cl.value, mle(&r.acc_st.iter().map(|&b| bitk(b)).collect::<Vec<_>>(), &cl.point)),
            _ => panic!("unexpected claim {cl:?}"),
        }
    }
    assert_eq!(n_inc, 3);
    assert_eq!(c.addr.len(), 3);
    for a in &c.addr {
        let ra: Vec<K> = (0..t_len).map(|u| crate::twist::eq_int(&a.rho, r.addr[u] as u64)).collect();
        assert_eq!(a.value, mle(&ra, &a.point));
    }
    // The merged RA claims share ρ = r_k; the final-RAM RA's ρ ends with c = 1's bits (Boolean high coordinates).
    assert_eq!(c.addr[0].rho, c.addr[1].rho);
    assert_eq!(&c.addr[2].rho[3..], &[K::from_raw(1), zero(), zero()]);
}

#[test]
fn honest_runs_are_accepted_and_their_claims_are_true() {
    for (seed, panic) in [(1u64, false), (2, true), (3, false)] {
        let r = run(seed, panic, &[]);
        let mut rng = TestRng(seed ^ 0x77);
        let ins = inputs(&r, &mut rng);
        let claims = prove_verify(&r, panic, r.fin.clone(), &ins, None).expect("honest proof");
        check_claims(&r, &claims);
        // The statement's E: the final words of W_o, with the panic word p and the termination word 1 - p.
        assert_eq!((r.fin[4], r.fin[5]), (panic as u64, !panic as u64));
    }
}

/// A forgery is rejected, and accepted when the constraints of `mask` (MUTATE bits) are removed from both sides.
fn rejected_but_not_without(mask: u8, r: &Run, panic: bool, expected: Vec<u64>, seed: u64) {
    let ins = inputs(r, &mut TestRng(seed));
    assert!(prove_verify(r, panic, expected.clone(), &ins, None).is_err(), "forgery accepted");
    with_mutation(mask, || assert!(prove_verify(r, panic, expected, &ins, None).is_ok(), "mutation not detected"));
}

#[test]
fn region_forgeries_are_rejected() {
    // J6.6's list: loads of the panic word (N1), the termination word, the gap and past the heap end; stores into
    // the text (J5.5 item 2), the canary, an input word, the advice region, the gap, above ⌈heap_end⌉₈ and the panic
    // word with p = 0 (N2); and a store-then-restore of an input word, which leaves the final RAM unchanged, so only
    // the region check sees it (review m3).
    let one = |u: usize, a: u64, ld: bool, st: bool| vec![(u, a, ld, st, 0x5eed)];
    let cases: Vec<Vec<(usize, u64, bool, bool, u64)>> = vec![
        one(5, K_PAN, true, false),
        one(6, K_TERM, true, false),
        one(8, K_IOEND + 1, true, false),
        one(9, K_H + 1, true, false),
        one(7, TEXT.0 + 1, false, true),
        one(11, CANARY.0, false, true),
        one(13, K_IN, false, true),
        one(14, ADV.start + 1, false, true),
        one(16, K_H + 3, false, true),
        one(17, K_PAN, false, true),
        vec![(13, K_IN + 1, false, true, 0x5eed), (19, K_IN + 1, false, true, RESTORE)],
    ];
    for (i, forges) in cases.iter().enumerate() {
        let r = run(40 + i as u64, false, forges);
        rejected_but_not_without(1 << 0, &r, false, r.fin.clone(), 90 + i as u64);
    }
    // A store into the gap: here the gap [k_ioend, k_ram) lies in B_o \ W_o, where J6.4's final-RAM sum also needs
    // no increment, so both checks reject it, and only removing both accepts it.
    let r = run(52, false, &[(15, K_IOEND, false, true, 0x5eed)]);
    rejected_but_not_without(0b11, &r, false, r.fin.clone(), 102);
    let ins = inputs(&r, &mut TestRng(102));
    for bit in [0u8, 1] {
        assert!(with_mutation(1 << bit, || prove_verify(&r, false, r.fin.clone(), &ins, None)).is_err(), "one check left: bit {bit}");
    }
}

#[test]
fn final_ram_forgeries_are_rejected() {
    let r = run(7, false, &[]);
    // One wrong output bit, and the panic bit claimed as 1 (with its termination word 0).
    let mut wrong = r.fin.clone();
    wrong[1] ^= 1 << 17;
    rejected_but_not_without(1 << 1, &r, false, wrong, 8);
    let mut panic = r.fin.clone();
    (panic[4], panic[5]) = (1, 0);
    rejected_but_not_without(1 << 1, &r, false, panic, 9);
}

/// An advice term whose prover adds 1 to the value it sends at ρ2_o.
struct LyingTerm(SentTerm);

impl M0Term for LyingTerm {
    fn sent_per_point(&self) -> usize {
        1
    }
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        let v = self.0.value(nu, r_k);
        vec![if nu[0] == LIE_AT.with(|x| x.get()) { v + K::from_raw(1) } else { v }]
    }
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        self.0.term(nu, r_k, sent)
    }
}

thread_local!(static LIE_AT: std::cell::Cell<K> = std::cell::Cell::new(K::from_raw(0)));

#[test]
fn false_sent_values_and_claims_are_rejected() {
    let r = run(11, false, &[]);
    let ins = inputs(&r, &mut TestRng(12));
    // Each of step 2's five sent values (the last five field elements of the proof).
    for lie in 0..5 {
        assert!(prove_verify(&r, false, r.fin.clone(), &ins, Some(lie)).is_err(), "lie at {lie}");
    }
    // A false ramrv claim.
    let mut bad = ins.clone();
    bad[1].value += K::from_raw(1);
    assert!(prove_verify(&r, false, r.fin.clone(), &bad, None).is_err());
    // A false advice value at ρ2_o: the M0 term enters step 2's claim, so the Val evaluation fails.
    let bits: Vec<usize> = (0..L).collect();
    let (ms, out) = (masks(false), output_block(r.fin.clone()));
    let lying = LyingTerm(SentTerm { k0: r.adv.k0, words: r.adv.words.clone() });
    LIE_AT.with(|x| x.set(ins[1].point[0]));
    let terms: [&dyn M0Term; 3] = [&r.input, &r.image, &lying];
    let tw = Twist1 { bits: &bits, masks: &ms, output: &out, terms: &terms };
    let trace = Trace1 { addr: &r.addr, inc: &r.inc, acc_ld: &r.acc_ld, acc_st: &r.acc_st, m0: &r.m0, terms: &terms };
    let mut p = jt::prover(b"twist1");
    tw.prove_reference(&mut p, &trace, &ins).unwrap();
    let mut v = jt::verifier(b"twist1", p.narg());
    assert!(tw.verify(&mut v, &ins).is_err());
}

/// A prover transcript that records each send and draws fixed challenges (no hashing).
struct Rec {
    sends: Vec<Vec<K>>,
    c: u128,
}

impl crate::protocol::ProverTr for Rec {
    fn send(&mut self, v: &[K]) {
        self.sends.push(v.to_vec());
    }
    fn challenge(&mut self) -> K {
        self.c += 1;
        K::from_raw(self.c.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
    }
    fn grind(&mut self, _bits: u32) {}
}

/// J6.5's round-7 pin: the M0 terms' values go point by point, every term's at ρ1_o, then at ρ2_o (U1, T1, U2, T2
/// for two sending terms), the frozen `M0Term` contract; the U and T claim lists each keep ρ1_o before ρ2_o.
#[test]
fn m0_values_are_sent_point_by_point() {
    let r = run(21, false, &[]);
    let ins = inputs(&r, &mut TestRng(22));
    let bits: Vec<usize> = (0..L).collect();
    let (ms, out) = (masks(false), output_block(r.fin.clone()));
    // Two sending terms on disjoint words of the advice region: "U" at [0, 2) and "T" at [2, 4).
    let u = SentTerm { k0: 0, words: r.adv.words[..2].to_vec() };
    let t = SentTerm { k0: 2, words: r.adv.words[2..].to_vec() };
    // and a sending image term "I" over the image words (committed mode's Img), in the stage's order In, U, T, I.
    let img = SentTerm { k0: IMAGE, words: r.image.words.clone() };
    let terms: [&dyn M0Term; 4] = [&r.input, &u, &t, &img];
    let tw = Twist1 { bits: &bits, masks: &ms, output: &out, terms: &terms };
    let trace = Trace1 { addr: &r.addr, inc: &r.inc, acc_ld: &r.acc_ld, acc_st: &r.acc_st, m0: &r.m0, terms: &terms };
    let mut rec = Rec { sends: vec![], c: 0 };
    let claims = tw.prove_reference(&mut rec, &trace, &ins).unwrap();
    // The send right after step 1's five values holds the M0 values.
    let at = rec.sends.iter().position(|s| s.len() == 5).unwrap();
    let sent = &rec.sends[at + 1];
    let r_k = &claims.claims[0].point[WORD_VARS..];
    let (nu1, nu2) = (&ins[0].point[..WORD_VARS], &ins[1].point[..WORD_VARS]);
    let want = vec![u.value(nu1, r_k), t.value(nu1, r_k), img.value(nu1, r_k), u.value(nu2, r_k), t.value(nu2, r_k), img.value(nu2, r_k)];
    assert_eq!(sent, &want, "U1, T1, I1, U2, T2, I2");
    // Claims in production order: U1, T1, I1, U2, T2, I2 (each list keeps ρ1_o first).
    let pts: Vec<&[K]> = claims.claims[..6].iter().map(|c| &c.point[..WORD_VARS]).collect();
    assert_eq!(pts, vec![nu1, nu1, nu1, nu2, nu2, nu2]);
    // And the honest proof verifies with the same terms.
    let mut p = jt::prover(b"twist1");
    tw.prove_reference(&mut p, &trace, &ins).unwrap();
    assert!(tw.verify(&mut jt::verifier(b"twist1", p.narg()), &ins).is_ok());
}

/// The byte-equality harness for any prover against [`Reference`] (the oracle): on honest runs (p = 0 and 1), forged
/// runs (a region forgery and a false output: the provers must agree on the bytes even when the verifier rejects),
/// two sending M0 terms, and a lying advice term, the proof bytes and the returned claims are the reference's.
pub(crate) fn assert_matches_reference<F: Twist1Prove>(fast: &F) {
    let bits: Vec<usize> = (0..L).collect();
    let mut cases: Vec<(Run, bool, Vec<u64>)> = Vec::new();
    for (seed, panic) in [(31u64, false), (32, true), (33, false)] {
        let r = run(seed, panic, &[]);
        let fin = r.fin.clone();
        cases.push((r, panic, fin));
    }
    let forged = run(34, false, &[(7, TEXT.0 + 1, false, true, 0x5eed)]);
    let fin = forged.fin.clone();
    cases.push((forged, false, fin));
    let r = run(35, false, &[]);
    let mut wrong = r.fin.clone();
    wrong[1] ^= 2;
    cases.push((r, false, wrong));
    for (k, (r, panic, expected)) in cases.iter().enumerate() {
        let ins = inputs(r, &mut TestRng(0x900 + k as u64));
        let (ms, out) = (masks(*panic), output_block(expected.clone()));
        let u = SentTerm { k0: 0, words: r.adv.words[..2].to_vec() };
        let t = SentTerm { k0: 2, words: r.adv.words[2..].to_vec() };
        let lying = LyingTerm(SentTerm { k0: r.adv.k0, words: r.adv.words.clone() });
        LIE_AT.with(|x| x.set(ins[1].point[0]));
        let term_sets: [Vec<&dyn M0Term>; 3] = [vec![&r.input, &r.image, &r.adv], vec![&r.input, &u, &t, &r.image], vec![&r.input, &r.image, &lying]];
        for (j, terms) in term_sets.iter().enumerate() {
            let tw = Twist1 { bits: &bits, masks: &ms, output: &out, terms };
            let trace = Trace1 { addr: &r.addr, inc: &r.inc, acc_ld: &r.acc_ld, acc_st: &r.acc_st, m0: &r.m0, terms: &terms };
            let (mut pr, mut pf) = (jt::prover(b"twist1-eq"), jt::prover(b"twist1-eq"));
            let want = Reference.prove(&tw, &mut pr, &trace, &ins).expect("reference");
            let got = fast.prove(&tw, &mut pf, &trace, &ins).expect("fast");
            assert!(pr.narg() == pf.narg(), "case {k}, terms {j}: proof bytes differ from the reference");
            assert_eq!(got, want, "case {k}, terms {j}: claims");
        }
    }
}

#[test]
fn the_reference_matches_itself_and_the_harness_detects_a_difference() {
    assert_matches_reference(&Reference);
    // A prover that differs in one sent element is caught.
    struct OffByOne;
    impl Twist1Prove for OffByOne {
        fn prove<P: crate::protocol::ProverTr + ?Sized>(&self, tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
            let out = tw.prove_reference(tr, trace, inputs)?;
            tr.send(&[K::from_raw(1)]);
            Ok(out)
        }
    }
    assert!(std::panic::catch_unwind(|| assert_matches_reference(&OffByOne)).is_err());
}

/// The drop-in check for J4a-p's fast prover: enable when `crate::twist::kind1` lands, then switch
/// `stage_prover`.
#[test]
fn fast_prover_matches_the_reference() {
    assert_matches_reference(&crate::twist::kind1::Fast);
}

/// Review m2: a forbidden load hidden behind acc_ld = 0. RAM Twist accepts it (the region term sees no load), and the
/// AccLd claim it hands DL-A is false: it is the forged column's MLE, not that of memory_access·rom.ld.
#[test]
fn a_hidden_load_leaves_a_false_acc_claim() {
    let r = run(51, false, &[(5, K_PAN, false, false, 0)]);
    let ins = inputs(&r, &mut TestRng(52));
    let claims = prove_verify(&r, false, r.fin.clone(), &ins, None).expect("RAM Twist accepts the hidden load");
    let mut true_ld = r.acc_ld.clone();
    true_ld[5] = true;
    let acc = claims.claims.iter().find(|c| c.poly == Poly::Virtual(Segment::AccLd)).unwrap();
    let col = |v: &[bool]| v.iter().map(|&b| bitk(b)).collect::<Vec<_>>();
    assert_eq!(acc.value, mle(&col(&r.acc_ld), &acc.point));
    assert_ne!(acc.value, mle(&col(&true_ld), &acc.point), "DL-A sees a false acc_ld claim");
}

/// Review m6: a compensated (Val_ρ1, Val_ρ2) pair passes step 1's final identity; step 2's Val evaluation rejects it.
#[test]
fn a_compensated_step_1_lie_is_rejected_by_step_2() {
    let r = run(61, false, &[]);
    let ins = inputs(&r, &mut TestRng(62));
    let got = with_mutation(1 << 2, || prove_verify(&r, false, r.fin.clone(), &ins, None));
    assert_eq!(got.unwrap_err(), Error::Reject("RAM Twist kind 1 Val evaluation final identity"));
}
