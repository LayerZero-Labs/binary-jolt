//! Adversarial tests of BitZ milestone A, the M product stage (the review of bitz.md M9′: tests T1–T4, and
//! M1).
//!
//! - **T1: the fpcheck → ρ → BitZ handoff and Round 1's projection.** The cheating prover sends fpcheck final
//!   values that keep C = c₀ + β₁c₁ unchanged at r. fpcheck's own final check passes, so the combined claim BitZ
//!   receives is false, and BitZ must reject it:
//!   - (a) the honest µ′, at the residue check µ′ ≡ µ (mod p);
//!   - (b) µ′ moved by δ ≡ µ − µ_Z (mod p), at the fold reconstruction modulo q′;
//!   - (c) as (b), with one fold also patched modulo q′ so that the reconstruction holds, at the GKR (its root
//!     no longer matches the honest images);
//!   - (d) a zero fold sent as 2^128 − 1, whose image g^(2^128 − 1) = 1 is the honest one: only the fold range
//!     check catches it, and without it the stage accepts the false claim.
//! - **T2: truncations and nonces of the M block** [m.begin, m.end). Every cut at a message or nonce boundary
//!   (and one byte past it) and every flip of every nonce byte, including Round 1's 25-bit seed nonce, is an
//!   error. The verifier never panics.
//! - **T3: r₁ is part of the parameter set** (review M1). A proof at r₁ = 12 does not verify at 17, at the stage
//!   and end to end. Unspecified profiles are parameter errors on both sides, never panics.
//! - **T4: the proof-of-work hook engages.** Right after a challenge, after several, after a challenge and a
//!   message, after a nonce, and at full rate, the hook answers with the oracle's least nonce, and `grind` sends
//!   it. The fallback on an in-range failing nonce needs a search of its own installed, so it is in
//!   `tests/pow_hook_fallback.rs` (a process of its own).
//! - **T5: the t rule (rv64imac.md M12′).** `bitz_params` and `pair_bitz_params` follow t = clamp(ℓ + 8 − 13, r₁, 23) for
//!   every ℓ and admitted r₁, and change no shape up to 2^(r₁ + 13) bits. The stage's label binds (t, s): a proof at a
//!   neighbouring shape of the same size is rejected by the stage verifier, at a synthetic size here and, in
//!   `t5_rule_shape_at_two_to_the_31_bits` (ignored by default: 2^31 bits), at ℓ = 23, the first M table the rule
//!   moves (t = 18, s = 13).

use crate::bitz::arith::{add_mod, Mont, Nat};
use crate::bitz::grind::{search_hook, search_nonce_oracle, HOOK_ANSWERS};
use crate::bitz::{self, LinearClaim, Method, Profile};
use crate::fpcheck::Labeled;
use crate::frontend::{self, Public, Witness};
use crate::mosaic::GClaim;
use crate::protocol::*;
use crate::testkit::{self, Fixture};
use crate::{exec, mstages, twist};
use jolt_transcript::{PowProbe, ProverTranscript};
use rayon::prelude::*;
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

/// fpcheck's modulus p = 2^128 − 2^32 + 22537.
const P: u128 = crate::fpcheck::P;

fn profile(r1: usize) -> Profile {
    Profile { r1, ..Profile::SHIPPED }
}

// ---------------------------------------------------------------------------------------------
// T1: the fpcheck → ρ → BitZ handoff
// ---------------------------------------------------------------------------------------------

/// ℓ and r₁ of the stage-level forgeries: t = 12 and s = 4, so 16 columns of 16 M rows each. The last quarter of
/// the rows is padding, so columns 12..15 fold to 0.
const L: usize = 8;
const R1: usize = 12;
const ZERO_COLUMN: usize = 15;

/// Honest word columns of 2^ℓ rows (a·b = lo + 2^64·hi), the last quarter zero padding rows. With `zero_b`,
/// b = lo = hi = 0 everywhere, so B̃ vanishes at every point.
fn product_words(seed: u64, zero_b: bool) -> [Vec<u64>; 4] {
    let mut rng = TestRng(seed);
    let n = 1usize << L;
    let mut w: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; n]);
    for j in 0..n - n / 4 {
        let (a, b) = (rng.next_u64(), if zero_b { 0 } else { rng.next_u64() });
        let p = a as u128 * b as u128;
        (w[0][j], w[1][j], w[2][j], w[3][j]) = (a, b, p as u64, (p >> 64) as u64);
    }
    w
}

/// What the cheating prover has seen of the stage's transcript.
#[derive(Default)]
struct Seen {
    /// The single challenges in order: fpcheck's point r first, one per round.
    singles: Vec<u128>,
    /// fpcheck's honest final values (A, B, L, a₀, b₀, lo₀), and the messages sent before them.
    finals: Vec<u128>,
    before_finals: usize,
    /// ρ₁..ρ₅, the first five-element squeeze after the final values (ρ₀ = 1 weights A).
    rho: Vec<u128>,
}

/// Rewrites fpcheck's final values, given what the prover has seen.
type FinalsForgery = Box<dyn Fn(&Seen, &mut [K])>;

/// The stage's prover transcript for T1: it records [`Seen`] and rewrites fpcheck's final values (the stage's first
/// six-element message). BitZ's messages are rewritten by the `bitz::forge` hooks.
struct Forge {
    p: jt::P<jt::ProverState>,
    seen: Rc<RefCell<Seen>>,
    finals: FinalsForgery,
    sends: usize,
}

impl ProverTr for Forge {
    fn send(&mut self, v: &[K]) {
        let mut m = v.to_vec();
        if v.len() == 6 && self.seen.borrow().finals.is_empty() {
            let mut seen = self.seen.borrow_mut();
            seen.finals = v.iter().map(|x| x.to_raw()).collect();
            seen.before_finals = self.sends;
            drop(seen);
            (self.finals)(&self.seen.borrow(), &mut m);
        }
        self.sends += 1;
        self.p.send(&m);
    }
    fn challenge(&mut self) -> K {
        let c = self.p.challenge();
        self.seen.borrow_mut().singles.push(c.to_raw());
        c
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        let c = self.p.challenges(n);
        let mut seen = self.seen.borrow_mut();
        if n == 5 && !seen.finals.is_empty() && seen.rho.is_empty() {
            seen.rho = c.iter().map(|x| x.to_raw()).collect();
        }
        c
    }
    fn grind(&mut self, bits: u32) {
        self.p.grind(bits);
    }
}

impl bitz::ParGrind for Forge {
    fn grind_par(&mut self, bits: u32) {
        self.p.grind_par(bits);
    }
}

impl Labeled for Forge {
    fn label(&mut self, bytes: &[u8]) {
        self.p.label(bytes);
    }
}

/// The stage's verdict (r₁ = [`R1`]) when the prover rewrites fpcheck's final values with `finals` and BitZ's
/// messages as this thread's `bitz::forge` hooks say; `no_range` drops the verifier's fold range check.
/// A verifier transcript that records the length of every message it reads, so a test can tell where the verifier
/// stopped.
struct Reads<'a> {
    v: jt::V<jt::VerifierState<'a>>,
    lens: Vec<usize>,
}

impl VerifierTr for Reads<'_> {
    fn recv(&mut self, n: usize) -> Result<Vec<K>> {
        self.lens.push(n);
        self.v.recv(n)
    }
    fn challenge(&mut self) -> K {
        self.v.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.v.challenges(n)
    }
    fn check_grind(&mut self, bits: u32) -> Result<()> {
        self.v.check_grind(bits)
    }
    fn observe_draw(&mut self, field: crate::protocol::DrawField, elements: usize) {
        self.v.observe_draw(field, elements);
    }
}

impl Labeled for Reads<'_> {
    fn label(&mut self, bytes: &[u8]) {
        self.v.label(bytes);
    }
}

/// The stage's verdict (r₁ = [`R1`]) when the prover rewrites fpcheck's final values with `finals` and BitZ's
/// messages as this thread's `bitz::forge` hooks say; `no_range` drops the verifier's fold range check. Also the
/// lengths of the messages the verifier read.
fn handoff_verdict_reads(
    words: &[Vec<u64>; 4],
    seen: &Rc<RefCell<Seen>>,
    finals: FinalsForgery,
    no_range: bool,
) -> (Result<Vec<Claim>>, Vec<usize>) {
    let mut tr = Forge { p: jt::prover(b"bitz-handoff"), seen: seen.clone(), finals, sends: 0 };
    let proved = mstages::mul_prove_words(&mut tr, [&words[0], &words[1], &words[2], &words[3]], &profile(R1));
    bitz::forge::reset();
    assert!(proved.is_ok(), "the cheating prover runs to the end");
    let narg = tr.p.narg().to_vec();
    bitz::forge::NO_FOLD_RANGE.with(|c| c.set(no_range));
    let mut v = Reads { v: jt::verifier(b"bitz-handoff", &narg), lens: Vec::new() };
    let verdict = mstages::mul_verify(&mut v, L, &profile(R1));
    let Reads { v, lens } = v;
    let verdict = verdict.and_then(|out| v.finish().map(|_| out));
    bitz::forge::reset();
    let seen = seen.borrow();
    assert_eq!(seen.before_finals, L, "fpcheck's ℓ rounds precede its final values");
    assert_eq!((seen.finals.len(), seen.rho.len()), (6, 5));
    (verdict, lens)
}

/// [`handoff_verdict_reads`]'s verdict.
fn handoff_verdict(
    words: &[Vec<u64>; 4],
    seen: &Rc<RefCell<Seen>>,
    finals: FinalsForgery,
    no_range: bool,
) -> Result<Vec<Claim>> {
    handoff_verdict_reads(words, seen, finals, no_range).0
}

/// Final values that keep C at r: A + 1 and L + B, so c₀ = A·B − L is unchanged, c₁ untouched, and fpcheck's final
/// check passes. The combined claim moves by δ = ρ₀·1 + ρ_L·B = 1 + ρ₂·B.
fn shift_a(_: &Seen, m: &mut [K]) {
    let (b, l) = (m[1].to_raw(), m[2].to_raw());
    m[0] = K::from_raw(add_mod(m[0].to_raw(), 1, P));
    m[2] = K::from_raw(add_mod(l, b, P));
}

/// δ = µ − µ_true (mod p) after [`shift_a`]: the verifier's target minus the honest one.
fn delta(seen: &Seen) -> u128 {
    add_mod(1, Mont::new(P).mul(seen.rho[1], seen.finals[1]), P)
}

/// T1 (a): the false combined claim passes fpcheck and fails Round 1's residue check.
#[test]
fn t1a_a_false_combined_claim_fails_the_residue_check() {
    let words = product_words(0x71, false);
    let seen = Rc::new(RefCell::new(Seen::default()));
    let verdict = handoff_verdict(&words, &seen, Box::new(shift_a), false);
    assert_ne!(delta(&seen.borrow()), 0, "the combined claim is false");
    assert_eq!(
        verdict.unwrap_err(),
        Error::Reject("bitz round 1: µ′ residue"),
        "past fpcheck, at BitZ's residue check"
    );
}

/// T1 (b): µ′ = µ_Z + δ is right modulo p but wrong over Z: the projection to q′ catches it at the reconstruction.
#[test]
fn t1b_a_projected_mu_prime_fails_the_reconstruction() {
    let words = product_words(0x72, false);
    let seen = Rc::new(RefCell::new(Seen::default()));
    let s = seen.clone();
    bitz::forge::MU.with(|c| {
        *c.borrow_mut() = Some(Box::new(move |_: &LinearClaim, mu: &mut Nat| mu.add_u128(delta(&s.borrow()))))
    });
    let verdict = handoff_verdict(&words, &seen, Box::new(shift_a), false);
    assert_eq!(verdict.unwrap_err(), Error::Reject("bitz round 1: fold reconstruction"));
}

/// T1 (c): as (b), with a padding column's fold set to δ·u2[c]⁻¹ (mod q′) so that the reconstruction holds: the
/// fold's image no longer matches the honest one, and the GKR's top layer rejects.
#[test]
fn t1c_a_fold_patched_mod_q_prime_fails_the_gkr() {
    let words = product_words(0x73, false);
    let seen = Rc::new(RefCell::new(Seen::default()));
    let (s1, s2) = (seen.clone(), seen.clone());
    bitz::forge::MU.with(|c| {
        *c.borrow_mut() = Some(Box::new(move |_: &LinearClaim, mu: &mut Nat| mu.add_u128(delta(&s1.borrow()))))
    });
    bitz::forge::FOLDS.with(|c| {
        *c.borrow_mut() = Some(Box::new(move |claim: &LinearClaim, qp: u128, folds: &mut [u128]| {
            let mq = Mont::new(qp);
            let u = claim.cols[ZERO_COLUMN] % qp;
            assert_eq!(folds[ZERO_COLUMN], 0, "a padding column");
            folds[ZERO_COLUMN] = mq.mul(delta(&s2.borrow()) % qp, mq.pow(u, qp - 2));
        }))
    });
    let (verdict, lens) = handoff_verdict_reads(&words, &seen, Box::new(shift_a), false);
    assert_eq!(verdict.unwrap_err(), Error::Reject("bitz gkr: layer product"), "past the reconstruction, at the GKR");
    // The top layer (level t − 1) rejects: the verifier's last read is the first (L, R) pair after the 2^s folds
    // (GKR rounds send three elements, (L, R) two).
    let folds = lens.iter().position(|&n| n == 1 << (L + 8 - R1)).expect("the fold message");
    let top = folds + lens[folds..].iter().position(|&n| n == 2).expect("an (L, R) pair");
    assert_eq!(lens.len() - 1, top, "rejected at the top GKR layer's product check");
}

/// T1 (d): with b = 0 the cheater moves A alone, so the combined claim moves by any Δ it picks before ρ. It picks
/// Δ = u2[c]·(2^128 − 1) for a padding column c, sends µ′ = µ_Z + u2[c]·(2^128 − 1) (right modulo p, and the
/// reconstruction holds for every q′) and the zero fold of column c as 2^128 − 1 (the same image, g^(2^128 − 1)
/// = 1). Only the fold range check rejects it: without it the stage accepts a false fpcheck claim.
#[test]
fn t1d_the_fold_range_check_is_load_bearing() {
    let words = product_words(0x74, true);
    let t = mstages::bitz_params(&profile(R1), L).unwrap().t;
    // u2[c] = eq_p(r_high, c) from fpcheck's point r (its round challenges), as BitZ's claim will have it.
    let u2 = move |seen: &Seen| {
        let r = &seen.singles[..L];
        crate::bitz::words::bit_claim(&Mont::new(P), r, &[[0u128; 64]; 4], 0, t).cols[ZERO_COLUMN]
    };
    let alias = |u: u128| Nat::from_u128(u).mul_u128(u128::MAX);
    for no_range in [false, true] {
        let seen = Rc::new(RefCell::new(Seen::default()));
        let finals: FinalsForgery = Box::new(move |seen: &Seen, m: &mut [K]| {
            assert_eq!(m[1].to_raw(), 0, "B̃(r) = 0");
            m[0] = K::from_raw(add_mod(m[0].to_raw(), alias(u2(seen)).rem(&Mont::new(P)), P));
        });
        let s = seen.clone();
        bitz::forge::MU.with(|c| {
            *c.borrow_mut() = Some(Box::new(move |claim: &LinearClaim, mu: &mut Nat| {
                assert_eq!(claim.cols[ZERO_COLUMN], u2(&s.borrow()), "the cheater's u2 is BitZ's");
                mu.add_assign(&alias(claim.cols[ZERO_COLUMN]));
            }))
        });
        bitz::forge::FOLDS.with(|c| {
            *c.borrow_mut() = Some(Box::new(|_: &LinearClaim, _: u128, folds: &mut [u128]| {
                assert_eq!(folds[ZERO_COLUMN], 0, "a padding column");
                folds[ZERO_COLUMN] = u128::MAX;
            }))
        });
        let verdict = handoff_verdict(&words, &seen, finals, no_range);
        if no_range {
            assert_eq!(
                verdict.expect("accepted without the fold range check").len(),
                4,
                "a false fpcheck claim passes"
            );
        } else {
            assert_eq!(verdict.unwrap_err(), Error::Reject("bitz round 1: fold out of range"));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// T2: truncations and nonces of the M block
// ---------------------------------------------------------------------------------------------

/// The frontend fixtures' n.
const N: usize = 11;

/// Public memory and private window of the fixtures' (zero) inputs.
fn io() -> (Vec<(u64, u64)>, [u64; 16]) {
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    (twist::ram::public_memory(&init), twist::ram::private_window(&init))
}

/// The frontend verifier on `narg`, then the end-of-proof check. A panic fails the test.
fn verify_narg(public: &Public, narg: &[u8]) -> Result<GClaim> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut v = jt::verifier(b"bitz-m-block", narg);
        frontend::verify(&mut v, public).and_then(|g| v.finish().map(|_| g))
    }))
    .unwrap_or_else(|_| panic!("the frontend verifier panicked"))
}

/// The frontend prover: the NARG, or the prover's error. A panic fails the test.
fn prove_narg(f: &Fixture, public: &Public, private: &[u64; 16]) -> Result<Vec<u8>> {
    let words = f.pack(private);
    catch_unwind(AssertUnwindSafe(|| {
        let mut p = jt::prover(b"bitz-m-block");
        frontend::prove(&mut p, public, &Witness { stages: f.stages(private), words: &words })
            .map(|_| p.narg().to_vec())
    }))
    .unwrap_or_else(|_| panic!("the frontend prover panicked"))
}

/// A prover transcript that records the proof offset of every message and the proof range and difficulty of every
/// nonce (grinding with at least one bit).
struct Rec {
    p: jt::P<jt::ProverState>,
    msgs: Vec<usize>,
    nonces: Vec<(usize, usize, u32)>,
}

impl Rec {
    fn record(&mut self, at: usize, bits: u32) {
        if bits > 0 {
            self.nonces.push((at, self.p.narg().len(), bits));
        }
    }
}

impl ProverTr for Rec {
    fn send(&mut self, v: &[K]) {
        self.msgs.push(self.p.narg().len());
        self.p.send(v)
    }
    fn challenge(&mut self) -> K {
        self.p.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.p.challenges(n)
    }
    fn grind(&mut self, bits: u32) {
        let at = self.p.narg().len();
        self.p.grind(bits);
        self.record(at, bits);
    }
}

impl Labeled for Rec {
    fn label(&mut self, bytes: &[u8]) {
        self.p.label(bytes)
    }
}

impl bitz::ParGrind for Rec {
    fn grind_par(&mut self, bits: u32) {
        let at = self.p.narg().len();
        self.p.grind_par(bits);
        self.record(at, bits);
    }
}

/// T2 (review m3): truncations at every message and nonce boundary of the M block [m.begin, m.end) (M-Spartan,
/// fpcheck, BitZ, the word values, DL-M1 and DL-M2), and one byte past each; every byte of every nonce there flipped
/// in its low and high bit; a trailing byte. Each is an error, and the verifier never panics. ℓ = 10 makes t = 17,
/// so Round 1's seed nonce is the 25-bit one of the shipped profile.
#[test]
fn t2_truncations_and_nonce_flips_in_the_m_block_are_rejected() {
    let f = testkit::fixture_m_l(N, 0xb172, 10);
    let (pm, private) = io();
    let public = f.public(&pm);
    let words = f.pack(&private);
    let mut rec = Rec { p: jt::prover(b"bitz-m-block"), msgs: Vec::new(), nonces: Vec::new() };
    let mut marks: Vec<usize> = Vec::new();
    let claims = frontend::prove_stages_marked(&mut rec, &public, &f.stages(&private), &mut |_, tr: &Rec| {
        marks.push(tr.p.narg().len())
    })
    .unwrap();
    frontend::prove_mosaic(&mut rec, &public, &words, &claims).unwrap();
    let narg = rec.p.narg().to_vec();
    assert_eq!(marks.len(), 4, "m.begin, m.end, m.router, m.router.end");
    let (lo, hi) = (marks[0], marks[1]);
    verify_narg(&public, &narg).expect("the honest proof verifies");
    let seed_bits = mstages::bitz_params(&Profile::SHIPPED, f.l).unwrap().round1().grind_bits;
    assert_eq!(seed_bits, 25, "t = 17");
    let nonces: Vec<(usize, usize, u32)> =
        rec.nonces.iter().copied().filter(|&(a, _, _)| (lo..hi).contains(&a)).collect();
    assert!(nonces.iter().any(|&(_, _, bits)| bits == seed_bits), "Round 1's seed nonce is in the M block");
    let mut cuts: Vec<usize> = rec
        .msgs
        .iter()
        .copied()
        .chain(nonces.iter().flat_map(|&(a, b, _)| [a, b]))
        .filter(|&o| (lo..=hi).contains(&o))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    assert!(cuts.len() > 100, "the M block's messages and nonces: {}", cuts.len());
    cuts.par_iter().for_each(|&o| {
        for len in [o, o + 1] {
            assert!(verify_narg(&public, &narg[..len]).is_err(), "proof truncated to {len} bytes accepted");
        }
    });
    let flips: Vec<(usize, u8)> =
        nonces.iter().flat_map(|&(a, b, _)| (a..b).flat_map(|pos| [(pos, 0x01u8), (pos, 0x80)])).collect();
    assert!(flips.len() >= 2 * nonces.len());
    flips.par_iter().for_each(|&(pos, bit)| {
        let mut bad = narg.clone();
        bad[pos] ^= bit;
        assert!(verify_narg(&public, &bad).is_err(), "nonce byte {pos} flipped by {bit:#x} accepted");
    });
    let mut long = narg.clone();
    long.push(0);
    assert!(verify_narg(&public, &long).is_err(), "a trailing byte is accepted");
}

// ---------------------------------------------------------------------------------------------
// T3: r₁ in the parameter set
// ---------------------------------------------------------------------------------------------

/// The stage's honest proof of `words` under `profile`, or the prover's error.
fn stage_proof(words: &[Vec<u64>; 4], profile: &Profile) -> Result<Vec<u8>> {
    let mut p = jt::prover(b"bitz-r1");
    mstages::mul_prove_words(&mut p, [&words[0], &words[1], &words[2], &words[3]], profile)?;
    Ok(p.narg().to_vec())
}

/// The stage's verifier on `narg` under `profile`.
fn stage_check(narg: &[u8], profile: &Profile) -> Result<Vec<Claim>> {
    let mut v = jt::verifier(b"bitz-r1", narg);
    let out = mstages::mul_verify(&mut v, L, profile)?;
    v.finish()?;
    Ok(out)
}

/// The profiles no parameter set admits: r₁ outside 12..=20 (11 and 21 next to it), and Method 2 (M9′ specifies
/// Round 1 only).
fn unspecified() -> Vec<Profile> {
    vec![
        profile(0),
        profile(8),
        profile(11),
        profile(21),
        profile(40),
        profile(usize::MAX),
        Profile { method: Method::Method2, ..Profile::SHIPPED },
    ]
}

/// T3 (review M1): a proof at r₁ = 12 verifies at 12 and not at 17, at the stage and end to end, and the two
/// parameter-set identities differ. Unspecified profiles are parameter errors for the prover and the verifier, never
/// panics.
#[test]
fn t3_r1_is_part_of_the_parameter_set() {
    let words = product_words(0x75, false);
    let narg = stage_proof(&words, &profile(12)).unwrap();
    stage_check(&narg, &profile(12)).expect("verified at its own r₁");
    assert!(stage_check(&narg, &Profile::SHIPPED).is_err(), "a proof at r₁ = 12 verified at 17");
    for bad in unspecified() {
        let v = catch_unwind(AssertUnwindSafe(|| stage_check(&narg, &bad))).expect("the stage verifier does not panic");
        assert!(matches!(v, Err(Error::Reject(_))), "{bad:?}: {v:?}");
        let p = catch_unwind(AssertUnwindSafe(|| stage_proof(&words, &bad))).expect("the stage prover does not panic");
        assert!(matches!(p, Err(Error::Witness(_))), "{bad:?}: {p:?}");
    }
    // End to end: the profile travels in `Public`.
    let f = testkit::fixture_m(N, 0x5eef);
    let (pm, private) = io();
    let at12 = Public { bitz: profile(12), ..f.public(&pm) };
    let at17 = f.public(&pm);
    let narg = prove_narg(&f, &at12, &private).unwrap();
    verify_narg(&at12, &narg).expect("verified at its own r₁");
    assert!(verify_narg(&at17, &narg).is_err(), "a proof at r₁ = 12 verified at 17");
    let pcs = crate::statement::PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
    let st = |p: &Public| crate::statement::Statement::new(p, pcs).unwrap().parameter_set;
    assert_ne!(st(&at12), st(&at17), "r₁ is in the parameter-set identity");
    for bad in unspecified() {
        let public = Public { bitz: bad, ..f.public(&pm) };
        assert!(verify_narg(&public, &narg).is_err(), "{bad:?}");
        let want = if bad.method == Method::Round1 {
            "BitZ profile: r₁ outside 12..=20"
        } else {
            "BitZ profile: only Round 1 is specified"
        };
        assert_eq!(
            prove_narg(&f, &public, &private),
            Err(Error::Witness(want)),
            "{bad:?}: the prover names the profile"
        );
        assert!(crate::statement::Statement::new(&public, pcs).is_err(), "{bad:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// T5: the t rule
// ---------------------------------------------------------------------------------------------

/// The rule's t for every size and admitted r₁, against its definition, its invariants, and the M stages' shapes.
#[test]
fn t5_the_t_rule() {
    for r1 in Profile::R1_RANGE {
        let pr = profile(r1);
        let mut prev = 0;
        for log_bits in 0..=48usize {
            let t = pr.t_for(log_bits);
            assert_eq!(t, log_bits.min(r1.max(Profile::T_MAX.min(log_bits.saturating_sub(Profile::S_MAX)))), "r₁ {r1} at 2^{log_bits}");
            assert!(t >= prev && t <= Profile::T_MAX, "monotone, at most T_MAX");
            prev = t;
            if log_bits <= r1 + Profile::S_MAX {
                assert_eq!(t, r1.min(log_bits), "no shape changes up to 2^(r₁ + 13) bits");
            }
            if log_bits <= Profile::S_MAX + Profile::T_MAX {
                assert!(log_bits - t <= Profile::S_MAX, "s ≤ 13 up to 2^36 bits");
            }
        }
    }
    // The RV64IMAC protocol's profile: t = 17 up to ℓ = 22, then ℓ − 5 up to 23 (ℓ = 28), then 23; the pair table at ℓ′ − 1.
    for l in 1..=40usize {
        let p = mstages::bitz_params(&Profile::SHIPPED, l).unwrap();
        let want = if l <= 22 { 17.min(l + 8) } else { (l - 5).min(23) };
        assert_eq!((p.t, p.s), (want, l + 8 - want), "ℓ {l}");
        let single = mstages::single_bitz_params(&Profile::SHIPPED, l).unwrap();
        assert_eq!(single.t, want.min(8.max(l)), "ℓ {l}: the single table with pairs");
        if l + 1 >= crate::mtable::L_MIN {
            let pair = mstages::pair_bitz_params(&Profile::SHIPPED, l + 1).unwrap();
            assert_eq!((pair.t, pair.s, pair.post_grind), (p.t, p.s, 2), "ℓ′ {}", l + 1);
        }
    }
}

/// The stage's proof of `words` at BitZ's shape `p` (any (t, s) of the table's size), and its verifier at shape `v`.
fn stage_at(words: &[Vec<u64>; 4], p: &bitz::Params) -> Vec<u8> {
    let mut tr = jt::prover(b"bitz-t-rule");
    mstages::mul_prove_words_with(&mut tr, [&words[0], &words[1], &words[2], &words[3]], p).unwrap();
    tr.narg().to_vec()
}

fn stage_verdict(narg: &[u8], l: usize, v: &bitz::Params) -> Result<Vec<Claim>> {
    let mut tr = jt::verifier(b"bitz-t-rule", narg);
    let out = mstages::mul_verify_with(&mut tr, l, v)?;
    tr.finish()?;
    Ok(out)
}

/// The label binds (t, s): proofs at the rule's shape and at its neighbours of the same size each verify at their own
/// shape only; the stage verifier (`mul_verify`, the rule's shape) accepts only the rule's.
fn check_rule_shape(words: &[Vec<u64>; 4], l: usize) {
    let rule = mstages::bitz_params(&Profile::SHIPPED, l).unwrap();
    let shapes: Vec<bitz::Params> = [rule.t - 1, rule.t, rule.t + 1]
        .into_iter()
        .filter(|&t| t >= 8 && t <= l + 8)
        .map(|t| bitz::Params::new(t, l + 8 - t, Method::Round1))
        .collect();
    for p in &shapes {
        let narg = stage_at(words, p);
        for v in &shapes {
            assert_eq!(stage_verdict(&narg, l, v).is_ok(), p == v, "ℓ {l}: proof at t {} verified at t {}", p.t, v.t);
        }
        let mut tr = jt::verifier(b"bitz-t-rule", &narg);
        let at_rule = mstages::mul_verify(&mut tr, l, &Profile::SHIPPED).and_then(|_| tr.finish());
        assert_eq!(at_rule.is_ok(), *p == rule, "ℓ {l}: the stage verifier on a proof at t {}", p.t);
    }
}

/// T5 at a synthetic size (ℓ = 8: the rule's t = 16, s = 0, and its neighbour t = 15).
#[test]
fn t5_the_label_binds_the_shape() {
    check_rule_shape(&product_words(0x7a5, false), L);
}

/// Honest word columns of 2^l rows (all live).
fn product_words_at(seed: u64, l: usize) -> [Vec<u64>; 4] {
    let mut w: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; 1 << l]);
    let (a, rest) = w.split_first_mut().unwrap();
    let (b, rest) = rest.split_first_mut().unwrap();
    let (lo, hi) = rest.split_at_mut(1);
    a.par_iter_mut().zip(b.par_iter_mut()).zip(lo[0].par_iter_mut().zip(hi[0].par_iter_mut())).enumerate().for_each(|(j, ((a, b), (lo, hi)))| {
        let mut rng = TestRng(seed ^ (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        (*a, *b) = (rng.next_u64(), rng.next_u64());
        let p = *a as u128 * *b as u128;
        (*lo, *hi) = (p as u64, (p >> 64) as u64);
    });
    w
}

/// T5 at the first M table the rule moves: ℓ = 23 (2^31 bits, divrem's n = 25 and bignum-mul's pair table at n = 26),
/// t = 18, s = 13 (min(r₁, ℓ + 8) would give 17, 14); a forged fold is rejected there too.
#[test]
#[ignore = "2^31 bits (about 1 GB, seconds on 16 threads): run with --ignored"]
fn t5_rule_shape_at_two_to_the_31_bits() {
    let l = 23;
    let rule = mstages::bitz_params(&Profile::SHIPPED, l).unwrap();
    assert_eq!((rule.t, rule.s), (18, 13));
    let words = product_words_at(0x7a6, l);
    check_rule_shape(&words, l);
    bitz::forge::FOLDS.with(|c| *c.borrow_mut() = Some(Box::new(|_, qp, f| f[f.len() - 1] += qp)));
    let narg = stage_at(&words, &rule);
    bitz::forge::reset();
    assert!(stage_verdict(&narg, l, &rule).is_err(), "a fold moved by q′ at t = 18, s = 13");
}

// ---------------------------------------------------------------------------------------------
// T4: the proof-of-work hook engages
// ---------------------------------------------------------------------------------------------

/// The canonical LEB128 bytes of a nonce, as the NARG carries it.
fn leb128(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

/// One evaluation of the transcript's real proof-of-work oracle.
fn probe(t: &jt::P<jt::ProverState>, nonce: u64) -> PowProbe {
    let oracle = t.0.verifier_message_oracle();
    let mut check = [0u8; 8];
    oracle(&nonce.to_le_bytes(), &mut check);
    PowProbe { nonce, check: u64::from_le_bytes(check) }
}

/// T4 (review m3): on states right after a challenge, after a five-element squeeze, after a challenge and a
/// message, after a nonce, and at full rate (the instance fills the 136-byte rate), the hook answers with the
/// oracle's least nonce, and `grind` engages it (one more answer on this thread) and sends that nonce.
#[test]
fn t4_the_hook_engages_after_challenges_and_at_full_rate() {
    let states: Vec<(&str, Box<dyn Fn() -> jt::P<jt::ProverState>>)> = vec![
        (
            "after a challenge",
            Box::new(|| {
                let mut t = jt::prover(b"t4");
                t.challenge();
                t
            }),
        ),
        (
            "after a five-element squeeze",
            Box::new(|| {
                let mut t = jt::prover(b"t4");
                t.challenges(5);
                t
            }),
        ),
        (
            "after a challenge and a message",
            Box::new(|| {
                let mut t = jt::prover(b"t4");
                t.challenge();
                t.send(&[K::from_raw(3), K::from_raw(5)]);
                t
            }),
        ),
        (
            "after a nonce",
            Box::new(|| {
                let mut t = jt::prover(b"t4");
                t.grind(6);
                t
            }),
        ),
        ("at full rate", Box::new(|| crate::bitz::grind::transcript(&[7u8; 56], 0))),
        (
            "after a challenge at full rate",
            Box::new(|| {
                let mut t = crate::bitz::grind::transcript(&[7u8; 56], 0);
                t.challenge();
                t
            }),
        ),
    ];
    for (name, make) in &states {
        for bits in [4u32, 9, 14, 17] {
            let mut t = make();
            let want = search_nonce_oracle(&t, bits);
            assert_eq!(
                search_hook(&t.0.duplex_sponge_state, bits, probe(&t, 0x1234)),
                Some(want),
                "{name}, {bits} bits"
            );
            let (answers, before) = (HOOK_ANSWERS.with(|c| c.get()), t.narg().len());
            t.grind(bits);
            assert_eq!(HOOK_ANSWERS.with(|c| c.get()), answers + 1, "{name}, {bits} bits: grind engaged the hook");
            assert_eq!(&t.narg()[before..], &leb128(want)[..], "{name}, {bits} bits: the least nonce");
        }
    }
}
