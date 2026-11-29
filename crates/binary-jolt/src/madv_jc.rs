//! Invalid-witness and forgery tests of kind 1 for advice (J7.5 as amended in round 3, J14 S6, S7 and Π4 with D1,
//! J10.4; the J4 plan's §4.3 J4c row), in the style of [`crate::madv_a`]: each forgery keeps the rest of the proof
//! consistent with it, and the verifier must refuse before the transcript (a typed [`AdviceError`]) or reject at the
//! named check. Each must fail without the constraint it targets.
//!
//! **The harness.** RAM Twist kind 1 (J4a) and the kind-1 G layout and per-slot Mosaic (J4m) are not built yet, so a
//! proof here is the part of a kind-1 proof the advice touches, under the build's default backend ([`HarnessPcs`]: each
//! `default-pcs-*` build runs it with its own backend and Jolt-mode byte), every slot committed at 2^19 carriers at least
//! (J10.5's size, raised past 2^18, which `verifier_setup_cache_keeps_r3` keeps to itself), the claims raised to it:
//! - the statement digest with J4.3's parts 6-8 ([`statement_parts`]) as the Jolt-mode transcript's instance;
//! - the trusted slot (slot 1), committed ahead by the provider and bound by the seam as a precommitment, checked
//!   first by [`accept_trusted`]; a stand-in for G (slot 0, a per-proof commitment): U at base 0 and a block of fixed
//!   bits above it that stands for G's other components;
//! - RAM Twist's step-1 points (r_k, ρ1_o, ρ2_o, r_t) from the transcript; the prover sends Val_q(r_k, r_t) of its run,
//!   then, for each value point in order, every advice term's values ([`M0Term::prover_values`], the order RAM Twist
//!   uses); both sides form the advice part of M̃0_q ([`M0Term::term`]) and step 2's Val evaluation runs, the real
//!   [`crate::twist::prove_val_eval`];
//! - G's claims (U's, then one standing for every other G claim) and the trusted slot's claims, each list reduced by
//!   [`reduce_prove`] (a stand-in for J4m's per-slot Mosaic: J10.4's batching, n_S rounds of degree 2) to its slot's
//!   PCS claim at [`raised_point`]; one opening per slot.
//!
//! The stages the harness does not run (step 1's read checking, Trees A, the Mosaic claims on Inc_ram) are oracles: the
//! verifier checks Val_q(r_k, r_t), WA(r_k, r′) and Inc(ρq_o, r′) against the run the guest made, whose initial advice
//! words a forgery may change. So a forgery is accepted iff the advice terms, the claims they produce and the slots'
//! openings let the run's initial memory through: the property J4c owns. The tests move onto J4a's RAM Twist and J4m's
//! slot Mosaic when those land.

use crate::eq::{eq_eval, eq_table};
use crate::jolt_eei::layout::MemConfig;
use crate::pcs::conformance::{bit_mle, Keys};
use crate::pcs::seam::{self, PiopOutput};
use crate::pcs::{
    BitClaim, Carriers, KeyEnv, Layout as PcsLayout, Lifetime, Pcs, Precommitment, Preparation, ProverChannel, Role, SlotInput,
    SlotSpec, VerifierChannel, TRACE,
};
use crate::protocol::{bits_point, jt, one, prove_round, verify_rounds, zero, Claim, ProverTr, TestRng, VerifierTr, K};
use crate::statement::digest_framed;
use crate::twist::{eq_int, lt_eval, prove_val_eval, verify_val_eval, WordFold};
use crate::jolt_mode::advice::*;
use crate::jolt_mode::types::SlotClaim;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The toy run: 2^N cycles.
const N: usize = 4;
/// The window: L = 17, the Jolt mode's smallest (J14.3).
const L: u32 = 17;
/// The harness's backend: the build's default (Akita, binary WHIR or flock).
type HarnessPcs = crate::pcs::DefaultPcs;
/// The smallest committed slot of the harness, in log2 carriers.
const HARNESS_LOG_MIN: u32 = 19;

/// The harness backend's Jolt-mode byte (J10.3), which C_T's digest binds.
fn harness_byte() -> u8 {
    crate::jolt_mode::params::Backend::of(<HarnessPcs as Pcs>::ID).expect("a Jolt-mode backend") as u8
}
/// The per-slot Mosaic's rounds: loss 2, one grinding bit (J10.4, J13.3).
const ROUND_GRIND: u32 = 1;

/// Checks the forgeries pin.
const VAL_EVAL: &str = "Twist Val evaluation final identity";
const SLOT_MOSAIC: &str = "slot Mosaic final check";
/// A rejection by the PCS opening, after the PIOP accepted (or the prover's refusal to open a claim that is false for
/// the committed carriers, from a backend that checks its claims, Akita).
const OPENING: &str = "the PCS opening";

fn config(trusted: u64, untrusted: u64) -> MemConfig {
    MemConfig {
        max_input_size: 16,
        max_trusted_advice_size: trusted,
        max_untrusted_advice_size: untrusted,
        max_output_size: 16,
        stack_size: 4096,
        heap_size: 4096,
        program_size: 4096,
    }
}

fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut rng = TestRng(seed | 1);
    (0..len).map(|_| (rng.next_u64() as u8) | 1).collect()
}

/// The guest's run as the oracle stages see it: its initial advice words (window index → word; the words its loads
/// saw) and its RAM accesses (address and increment per cycle).
#[derive(Clone, Debug)]
struct Run {
    memory: BTreeMap<u64, u64>,
    addr: Vec<u64>,
    inc: Vec<u64>,
}

impl Run {
    fn new(memory: BTreeMap<u64, u64>) -> Run {
        let mut rng = TestRng(0x4A4C_5255);
        let addr = (0..1 << N).map(|_| rng.next_u64() >> (64 - L)).collect();
        let inc = (0..1u64 << N).map(|t| if t % 2 == 0 { rng.next_u64() } else { 0 }).collect();
        Run { memory, addr, inc }
    }

    /// Val_ν(r_k, r_t) = M̃0′_ν(r_k) + Σ_t LT(t, r_t)·eq(r_k, addr_t)·fold_ν(inc_t).
    fn val(&self, r_k: &[K], nu: &[K], r_t: &[K]) -> K {
        let f = WordFold::at(nu);
        let m0 = self.memory.iter().fold(zero(), |acc, (&k, &w)| acc + eq_int(r_k, k) * f.fold(w));
        (0..1 << N).fold(m0, |acc, t| acc + lt_eval(&bits_point(t, N), r_t) * eq_int(r_k, self.addr[t]) * f.fold(self.inc[t]))
    }

    /// WA(r_k, r) = Σ_t eq(r, t)·eq(r_k, addr_t).
    fn wa(&self, r_k: &[K], r: &[K]) -> K {
        eq_table(r).iter().zip(&self.addr).fold(zero(), |acc, (&e, &a)| acc + e * eq_int(r_k, a))
    }

    /// Ĩnc(ν, r) = Σ_t eq(r, t)·fold_ν(inc_t).
    fn inc(&self, nu: &[K], r: &[K]) -> K {
        let f = WordFold::at(nu);
        eq_table(r).iter().zip(&self.inc).fold(zero(), |acc, (&e, &w)| acc + e * f.fold(w))
    }

    /// The bytes of `words` words of `region` as the run's loads saw them.
    fn region_bytes(&self, region: Region, words: usize) -> Vec<u8> {
        let first = region.first_word();
        (0..words as u64).flat_map(|j| self.memory.get(&(first + j)).copied().unwrap_or(0).to_le_bytes()).collect()
    }
}

/// What the verifier is given: the program's configuration, the statement's advice fields (C_T's digest, d_U's
/// byte), C_T's encoding from its caller, and the run (for the oracle stages only).
#[derive(Clone, Debug)]
struct Statement {
    config: MemConfig,
    d_u: u8,
    trusted: Option<[u8; 32]>,
    encoding: Option<Vec<u8>>,
    run: Run,
}

/// One proof's honest inputs and the forger's changes.
#[derive(Clone, Default)]
struct Case {
    config: Option<MemConfig>,
    untrusted: Vec<u8>,
    /// The declared length; the honest one when `None`.
    d_u: Option<Option<u8>>,
    /// The trusted string, when the statement carries C_T.
    trusted: Option<Vec<u8>>,
    // The forger's knobs.
    /// Changes to the run's initial advice words (what its loads saw) against the committed strings.
    run_edits: Vec<(u64, u64)>,
    /// Send Ũ and T̃ of the run's region words (consistent with its M0) instead of the committed U and T, and run the
    /// trusted slot's Mosaic on the run's words.
    values_from_run: bool,
    /// Send T̃ at a point other than the verifier's (r_k's coordinates rotated).
    trusted_point_moved: bool,
    /// The trusted string whose commitment the seam absorbs and the statement names (default: the witness's).
    committed_trusted: Option<Vec<u8>>,
    /// Run the trusted slot's Mosaic on the committed string (the opening then passes) instead of on the string
    /// whose values were sent (the slot's Mosaic then passes).
    reduce_committed: bool,
    /// Random bits above the trusted slot's logical slice in the provider's carriers (seed).
    trusted_junk: Option<u64>,
    /// The provider commits C_T through J4m's slot-local `slots::precommit` (as `jolt_trusted_advice` does), at J4m's
    /// `slots::committed_log` size, instead of under the harness's layout.
    via_precommit: bool,
    /// The statement's C_T digest, instead of the absorbed commitment's.
    statement_digest: Option<[u8; 32]>,
}

/// G's stand-in variables: U's half (2^(d_U + 3) bits, at least one carrier) and the other half.
fn g_vars(d_u: Option<u8>) -> usize {
    d_u.map_or(7, |d| d as usize + 3).max(7) + 1
}

/// The kind-1 PCS layout of the harness (J10.1's order): the trusted slot if C_T is present, then the trace.
fn pcs_layout(trusted_log: Option<u32>, n_g: usize) -> PcsLayout {
    let mut slots: Vec<SlotSpec> = trusted_log.map(trusted_slot_spec).into_iter().collect();
    slots.push(SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: trace_log(n_g), live_carriers: None });
    PcsLayout::new(slots).expect("a harness layout")
}

fn scratch() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("binary-jolt-madv-jc-{}", std::process::id()))
}

thread_local! {
    /// The keys of each harness layout, made once per test thread.
    static KEYS: std::cell::RefCell<Vec<(PcsLayout, std::rc::Rc<Keys<HarnessPcs>>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn keys(layout: PcsLayout) -> std::rc::Rc<Keys<HarnessPcs>> {
    KEYS.with(|cache| {
        let found = cache.borrow().iter().find(|(l, _)| *l == layout).map(|(_, k)| k.clone());
        found.unwrap_or_else(|| {
            let made = std::rc::Rc::new(Keys::new(layout.clone(), &scratch()));
            cache.borrow_mut().push((layout, made.clone()));
            made
        })
    })
}

/// A slot's committed size in the harness: J10.5's under the harness backend, at least 2^19 carriers.
fn harness_log(id: crate::pcs::SlotId, role: Role, lifetime: Lifetime, n_s: u32) -> u32 {
    crate::jolt_mode::slots::committed_log::<HarnessPcs>(id, role, lifetime, n_s).expect("a certified row").max(HARNESS_LOG_MIN)
}

/// The trusted slot's committed size.
fn trusted_log(n_t: u32) -> u32 {
    harness_log(TRUSTED_SLOT, Role::TrustedAdvice, Lifetime::Trusted, n_t)
}

/// G's stand-in's committed size.
fn trace_log(n_g: usize) -> u32 {
    harness_log(TRACE, Role::Trace, Lifetime::Proof, n_g as u32)
}

/// The statement digest of the harness (J4.3, with fixed parts 1-5).
fn statement_digest(trusted: Option<&[u8; 32]>, d_u: Option<u8>) -> [u8; 32] {
    let [flag, digest, d] = statement_parts(trusted, d_u);
    digest_framed(b"magnetar/jolt/statement", &[&[0x11; 32], &[0x22; 32], &[], &[], &[0], &flag, &digest, &d])
}

/// G's stand-in: U's words at base 0, zero to the half, then fixed bits.
fn g_carriers(n_g: usize, u: Option<&UntrustedAdvice>) -> Vec<u128> {
    let half = 1usize << (n_g - 8);
    let mut out = vec![0u128; 2 * half];
    if let Some(u) = u {
        for (c, pair) in out.iter_mut().zip(u.words().chunks(2)) {
            *c = (pair[0] as u128) | ((pair.get(1).copied().unwrap_or(0) as u128) << 64);
        }
    }
    let mut rng = TestRng(0x6E57);
    for c in &mut out[half..] {
        *c = ((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128);
    }
    out
}

/// The bits of a little-endian bit string as a dense table of 2^n entries.
fn dense(n: usize, bit: impl Fn(usize) -> bool) -> Vec<K> {
    (0..1usize << n).map(|i| if bit(i) { one() } else { zero() }).collect()
}

fn dense_words(n: usize, words: &[u64]) -> Vec<K> {
    dense(n, |i| words.get(i / 64).is_some_and(|w| (w >> (i % 64)) & 1 == 1))
}

fn dense_carriers(n: usize, carriers: &[u128]) -> Vec<K> {
    dense(n, |i| (carriers[i / 128] >> (i % 128)) & 1 == 1)
}

/// A claim on U lifted to G's stand-in: the point, then the Boolean suffix of U's base 0 (README 7.1).
fn lift(c: &Claim, n_g: usize) -> (Vec<K>, K) {
    let mut z = c.point.clone();
    z.resize(n_g, zero());
    (z, c.value)
}

fn slot_list(claims: &[SlotClaim]) -> Vec<(Vec<K>, K)> {
    claims.iter().map(|c| (c.point.clone(), c.value)).collect()
}

/// Stand-in for J4m's per-slot Mosaic (J10.4): α ∈ K^m, then n_S rounds of degree 2 proving
/// Σ_c α_c v_c = Σ_x (Σ_c α_c eq(z_c, x))·S(x), low variable first; sends v_S = S̃(r_S).
fn reduce_prove<P: ProverTr + ?Sized>(tr: &mut P, s: Vec<K>, claims: &[(Vec<K>, K)]) -> (Vec<K>, K) {
    tr.grind(0);
    let alpha = tr.challenges(claims.len());
    let mut w = vec![zero(); s.len()];
    for ((z, _), &a) in claims.iter().zip(&alpha) {
        for (x, e) in eq_table(z).into_iter().enumerate() {
            w[x] += a * e;
        }
    }
    let (mut s, mut point) = (s, Vec::new());
    while s.len() > 1 {
        let half = s.len() / 2;
        let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
        for j in 0..half {
            let (w0, s0, dw, ds) = (w[2 * j], s[2 * j], w[2 * j] + w[2 * j + 1], s[2 * j] + s[2 * j + 1]);
            c0 += w0 * s0;
            c1 += w0 * ds + dw * s0;
            c2 += dw * ds;
        }
        let r = prove_round(tr, &[c0, c1, c2], ROUND_GRIND);
        for j in 0..half {
            w[j] = w[2 * j] + r * (w[2 * j] + w[2 * j + 1]);
            s[j] = s[2 * j] + r * (s[2 * j] + s[2 * j + 1]);
        }
        w.truncate(half);
        s.truncate(half);
        point.push(r);
    }
    tr.send(&[s[0]]);
    (point, s[0])
}

fn reduce_verify<V: VerifierTr + ?Sized>(tr: &mut V, n_s: usize, claims: &[(Vec<K>, K)]) -> crate::protocol::Result<(Vec<K>, K)> {
    tr.check_grind(0)?;
    let alpha = tr.challenges(claims.len());
    let claim = claims.iter().zip(&alpha).fold(zero(), |acc, ((_, v), &a)| acc + a * *v);
    let (r, fin) = verify_rounds(tr, claim, n_s, 2, ROUND_GRIND)?;
    let v = tr.recv(1)?[0];
    let w = claims.iter().zip(&alpha).fold(zero(), |acc, ((z, _), &a)| acc + a * eq_eval(z, &r));
    if fin != w * v {
        return Err(crate::protocol::Error::Reject(SLOT_MOSAIC));
    }
    Ok((r, v))
}

fn err(e: impl std::fmt::Debug) -> crate::pcs::Error {
    format!("{e:?}").into()
}

/// The advice terms' part of RAM Twist step 1 on the verifier's side (J6.5, the `M0Term` contract): per value point,
/// every term's values in order; the advice part of M̃0 at both points, U's claims and the trusted slot's claims.
fn terms_verify<V: VerifierTr + ?Sized>(
    tr: &mut V,
    public: &AdvicePublic,
    nus: [&[K]; 2],
    r_k: &[K],
) -> crate::protocol::Result<([K; 2], Vec<Claim>, Vec<SlotClaim>)> {
    let (mut m0, mut u, mut t) = ([zero(); 2], Vec::new(), Vec::new());
    for (q, nu) in nus.into_iter().enumerate() {
        for term in public.verifier_terms() {
            let sent = tr.recv(term.sent_per_point())?;
            let (v, c) = term.term(nu, r_k, &sent)?;
            m0[q] += v;
            u.extend(c.claims);
            t.extend(c.slots.trusted);
        }
    }
    Ok((m0, u, t))
}

/// The prover. A refusal of its own (it checks what the verifier checks) is `Err`.
fn prove(case: &Case) -> std::result::Result<(Vec<u8>, Statement), AdviceError> {
    let cfg = case.config.unwrap_or_else(|| config(64, 128));
    let layout = AdviceLayout::from_config(&cfg, L)?;
    let d_u = match case.d_u {
        Some(d) => d,
        None => honest_d_u(&case.untrusted, layout.s_u())?,
    };
    let present = case.trusted.is_some();
    let witness = AdviceWitness { untrusted: case.untrusted.clone(), trusted: case.trusted.clone().unwrap_or_default() };
    let public = witness.public_of_layout(layout, d_u, present)?;

    // The run: the committed strings' words, as the forger changed them.
    let mut memory: BTreeMap<u64, u64> = witness.initial_words(&public).map_err(|e| AdviceError::Backend(format!("{e:?}")))?.into_iter().collect();
    for &(k, w) in &case.run_edits {
        if w == 0 {
            memory.remove(&k);
        } else {
            memory.insert(k, w);
        }
    }
    let run = Run::new(memory);
    // The strings whose values the prover sends: the committed ones, or the run's region words.
    let run_witness = AdviceWitness {
        untrusted: layout.untrusted.zip(d_u).map(|(r, d)| run.region_bytes(r, 1 << (d - 3))).unwrap_or_default(),
        trusted: layout.trusted.filter(|_| present).map(|r| run.region_bytes(r, 1 << r.alpha)).unwrap_or_default(),
    };
    // Interface 20: the verifier's terms from the public part, the prover's from the witness that sends.
    let vpublic = AdvicePublic::of_layout(layout, d_u_byte(d_u), present)?;
    let sender = if case.values_from_run { &run_witness } else { &witness };
    let forged_terms = sender.prover_terms(&vpublic).map_err(|e| AdviceError::Backend(format!("{e:?}")))?;
    let honest_terms = vpublic.verifier_terms();
    let flags: Vec<bool> = [vpublic.untrusted.is_some().then_some(false), vpublic.trusted.is_some().then_some(true)].into_iter().flatten().collect();

    let n_g = g_vars(d_u);
    let t_log = layout.n_t().filter(|_| present).map(trusted_log);
    let keys = keys(pcs_layout(t_log, n_g));

    // The provider's commitment (of the forger's string, with junk above the slice if asked).
    let committed = match (&case.committed_trusted, present) {
        (Some(s), true) => Some(TrustedAdvice::new(s, layout.s_t())?),
        (None, true) => Some(witness.trusted_slice(&layout)?),
        _ => None,
    };
    let mut pre = Vec::new();
    let (mut trusted, mut encoding) = (None, None);
    // The trusted slot's carriers as committed, handed back at the opening to a backend that reads them again (flock).
    let mut t_committed: Option<Vec<u128>> = None;
    if let (Some(committed), Some(log)) = (&committed, t_log) {
        let mut carriers = committed.carriers(log)?;
        if let Some(seed) = case.trusted_junk {
            let mut rng = TestRng(seed);
            let slice = 1usize << committed.n_t();
            for (i, c) in carriers.iter_mut().enumerate() {
                let kept = slice.saturating_sub(128 * i).min(128) as u32;
                let keep = if kept == 128 { u128::MAX } else { (1u128 << kept) - 1 };
                *c = (*c & keep) | ((((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128)) & !keep);
            }
        }
        t_committed = Some(carriers.clone());
        let backend = |e: crate::pcs::PcsError| AdviceError::Backend(e.to_string());
        let (c, data, enc) = if case.via_precommit {
            let c_t = crate::jolt_mode::slots::committed_log::<HarnessPcs>(TRUSTED_SLOT, Role::TrustedAdvice, Lifetime::Trusted, committed.n_t()).map_err(backend)?;
            assert!(c_t <= log, "J4m's c_T, raised to the harness's size");
            let dir = scratch();
            let env = KeyEnv { scratch: &dir };
            let (p, enc) = crate::jolt_mode::slots::precommit::<HarnessPcs>(&trusted_slot_spec(log), &carriers, &env).map_err(backend)?;
            (p.commitment, p.data, enc)
        } else {
            let (c, data) = HarnessPcs::commit(&keys.pk, SlotInput::new(TRUSTED_SLOT, Carriers::Owned(carriers))).map_err(backend)?;
            let enc = HarnessPcs::encode(&c).map_err(backend)?;
            (c, data, enc)
        };
        trusted = Some(trusted_digest(harness_byte(), &enc));
        encoding = Some(enc);
        pre.push(Precommitment { slot: TRUSTED_SLOT, commitment: c, data });
    }
    if let Some(d) = case.statement_digest {
        trusted = Some(d);
    }
    // The polynomial the trusted slot's Mosaic runs on: the committed one, or the one whose values were sent.
    let reduced = match (case.reduce_committed, case.values_from_run, present) {
        (_, _, false) => None,
        (true, _, true) => committed,
        (false, true, true) => Some(run_witness.trusted_slice(&layout)?),
        (false, false, true) => Some(witness.trusted_slice(&layout)?),
    };

    let g = g_carriers(n_g, d_u.map(|d| witness.untrusted_component(d)).transpose()?.as_ref());
    // G's stand-in as committed: its 2^(n_G - 7) carriers, zero up to the slot's size (J10.5's raise).
    let g_log = trace_log(n_g);
    let mut g_committed = g.clone();
    g_committed.resize(1 << g_log, 0);
    let ch = jt::jolt_prover(&statement_digest(trusted.as_ref(), d_u));
    let input = SlotInput::new(TRACE, Carriers::Borrowed(&g_committed));
    let piop_done = std::cell::Cell::new(false);
    let proved = seam::prove_slots::<HarnessPcs>(&keys.pk, ch, vec![input], pre, |p: &mut ProverChannel, preparations: Vec<Preparation<'_>>| {
        for job in preparations {
            job();
        }
        // RAM Twist step 1's points and its Val values; the advice terms' values per value point, in order.
        let r_k = p.challenges(L as usize);
        let (n1, n2) = (p.challenges(6), p.challenges(6));
        let r_t = p.challenges(N);
        p.send(&[run.val(&r_k, &n1, &r_t), run.val(&r_k, &n2, &r_t)]);
        let moved: Vec<K> = r_k[1..].iter().chain(&r_k[..1]).copied().collect();
        let (mut u_claims, mut t_claims) = (Vec::new(), Vec::new());
        for nu in [&n1, &n2] {
            for ((honest, forged), &is_trusted) in honest_terms.iter().zip(&forged_terms).zip(&flags) {
                let at = if case.trusted_point_moved && is_trusted { &moved } else { &r_k };
                let values = forged.prover_values(nu, at);
                p.send(&values);
                let (_, c) = honest.term(nu, &r_k, &values).map_err(err)?;
                u_claims.extend(c.claims);
                t_claims.extend(c.slots.trusted);
            }
        }
        // Step 2's Val evaluation.
        prove_val_eval(p, &r_k, &r_t, |u| run.addr[u] as usize, |u| run.inc[u], &[&n1, &n2]);
        // G: U's claims, then one claim standing for every other G claim.
        let rho = p.challenges(n_g - 1);
        let rest = bit_mle(&g, &[rho.as_slice(), &[one()]].concat());
        p.send(&[rest]);
        let mut g_claims: Vec<(Vec<K>, K)> = u_claims.iter().map(|c| lift(c, n_g)).collect();
        g_claims.push(([rho.as_slice(), &[one()]].concat(), rest));
        let (r_g, v_g) = reduce_prove(p, dense_carriers(n_g, &g), &g_claims);
        let mut claims = vec![BitClaim { slot: TRACE, point: raised_point(&r_g, g_log).ok_or("raise")?, value: v_g }];
        // The trusted slot, over its logical n_T variables, raised to its committed size.
        if let (Some(t), Some(log)) = (&reduced, t_log) {
            let (r_s, v_s) = reduce_prove(p, dense_words(t.n_t() as usize, t.words()), &slot_list(&t_claims));
            claims.push(BitClaim { slot: TRUSTED_SLOT, point: raised_point(&r_s, log).ok_or("raise")?, value: v_s });
        }
        piop_done.set(true);
        let mut carriers = vec![(TRACE, Carriers::Borrowed(g_committed.as_slice()))];
        if let Some(t) = &t_committed {
            carriers.push((TRUSTED_SLOT, Carriers::Borrowed(t.as_slice())));
        }
        Ok(PiopOutput { claims, carriers })
    });
    let (narg, _, _) = proved.map_err(|e| match piop_done.get() {
        // The backend's prover refused to open a claim (Akita checks that its claims are true).
        true => AdviceError::Backend(format!("{OPENING}: refused by the prover: {e}")),
        false => AdviceError::Backend(e.to_string()),
    })?;
    Ok((narg, Statement { config: cfg, d_u: d_u_byte(d_u), trusted, encoding, run }))
}

/// The verifier's outcome.
#[derive(Debug, PartialEq)]
enum Verdict {
    Accepted,
    /// A typed refusal before the transcript.
    Refused(AdviceError),
    /// A rejection, with the failing check.
    Rejected(String),
}

fn verify(st: &Statement, narg: &[u8]) -> Verdict {
    match catch_unwind(AssertUnwindSafe(|| verify_inner(st, narg))) {
        Ok(v) => v,
        Err(_) => panic!("the verifier panicked"),
    }
}

fn verify_inner(st: &Statement, narg: &[u8]) -> Verdict {
    // Before the transcript: Π4, S7, S6 and C_T against the statement (J14, J13.1 item 2).
    let public = match AdvicePublic::new(&st.config, L, st.d_u, st.trusted.is_some()) {
        Ok(p) => p,
        Err(e) => return Verdict::Refused(e),
    };
    let layout = match AdviceLayout::from_config(&st.config, L) {
        Ok(l) => l,
        Err(e) => return Verdict::Refused(e),
    };
    let n_g = g_vars(public.d_u);
    let n_t = layout.n_t().filter(|_| public.trusted.is_some());
    let t_log = n_t.map(trusted_log);
    let keys = keys(pcs_layout(t_log, n_g));
    let pre = match accept_trusted::<HarnessPcs>(&keys.vk, &layout, harness_byte(), st.trusted.as_ref(), st.encoding.as_deref()) {
        Ok(c) => c,
        Err(e) => return Verdict::Refused(e),
    };

    let run = &st.run;
    let ch = jt::jolt_verifier(&statement_digest(st.trusted.as_ref(), public.d_u), narg);
    let piop_done = std::cell::Cell::new(false);
    let piop = |v: &mut VerifierChannel<'_>| -> crate::pcs::Result<Vec<BitClaim>> {
        let r_k = v.challenges(L as usize);
        let (n1, n2) = (v.challenges(6), v.challenges(6));
        let r_t = v.challenges(N);
        let val = v.recv(2).map_err(err)?;
        if val != [run.val(&r_k, &n1, &r_t), run.val(&r_k, &n2, &r_t)] {
            return Err("oracle: Val (step 1's read checking)".into());
        }
        let (m0, u_claims, t_claims) = terms_verify(v, &public, [&n1, &n2], &r_k).map_err(err)?;
        let ve = verify_val_eval(v, &r_t, &[val[0] + m0[0], val[1] + m0[1]]).map_err(err)?;
        if ve.addr != run.wa(&r_k, &ve.r_val) || ve.inc != [run.inc(&n1, &ve.r_val), run.inc(&n2, &ve.r_val)] {
            return Err("oracle: WA or Inc (Trees A, Mosaic)".into());
        }
        let rho = v.challenges(n_g - 1);
        let rest = v.recv(1).map_err(err)?[0];
        let mut g_claims: Vec<(Vec<K>, K)> = u_claims.iter().map(|c| lift(c, n_g)).collect();
        g_claims.push(([rho.as_slice(), &[one()]].concat(), rest));
        let (r_g, v_g) = reduce_verify(v, n_g, &g_claims).map_err(err)?;
        let mut claims = vec![BitClaim { slot: TRACE, point: raised_point(&r_g, trace_log(n_g)).ok_or("raise")?, value: v_g }];
        if let (Some(n_t), Some(log)) = (n_t, t_log) {
            let (r_s, v_s) = reduce_verify(v, n_t as usize, &slot_list(&t_claims)).map_err(err)?;
            claims.push(BitClaim { slot: TRUSTED_SLOT, point: raised_point(&r_s, log).ok_or("raise")?, value: v_s });
        }
        piop_done.set(true);
        Ok(claims)
    };
    let pre: Vec<_> = pre.into_iter().map(|c| (TRUSTED_SLOT, c)).collect();
    match seam::verify_slots::<HarnessPcs>(&keys.vk, ch, pre, piop) {
        Ok(_) => Verdict::Accepted,
        Err(e) if piop_done.get() => Verdict::Rejected(format!("{OPENING}: {e}")),
        Err(e) => Verdict::Rejected(e.to_string()),
    }
}

/// Proves and verifies; the verdict on the prover's own statement.
fn verdict(case: &Case) -> Verdict {
    match prove(case) {
        Ok((narg, st)) => verify(&st, &narg),
        // No proof: the backend's prover refused to open a claim false for the committed carriers.
        Err(AdviceError::Backend(e)) if e.starts_with(OPENING) => Verdict::Rejected(e),
        Err(e) => panic!("the forger proves: {e:?}"),
    }
}

fn rejected_at(v: Verdict, check: &str) {
    match v {
        Verdict::Rejected(e) if e.contains(check) => {}
        v => panic!("expected a rejection at {check:?}, got {v:?}"),
    }
}

/// Window index of word j of a region.
fn word(r: Option<Region>, j: u64) -> u64 {
    r.expect("a region").first_word() + j
}

fn layout_of(cfg: &MemConfig) -> AdviceLayout {
    AdviceLayout::from_config(cfg, L).unwrap()
}

/// Doubleword j of a byte string, zero-padded.
fn le_word(s: &[u8], j: usize) -> u64 {
    (0..8).map(|b| s.get(8 * j + b).copied().unwrap_or(0) as u64).enumerate().fold(0, |a, (i, x)| a | (x << (8 * i)))
}

/// Honest proofs verify on every region shape: both regions, one of them, none; untrusted first or trusted first (and
/// the tie); D below and at s_U; the smallest regions (n_T = 6, d_U = 3).
#[test]
fn honest_advice_proofs_verify() {
    for (t, u, tlen, ulen) in [
        (64u64, 128u64, Some(20usize), 40usize),
        (256, 64, Some(256), 64),
        (64, 64, Some(1), 1),
        (0, 512, None, 300),
        (512, 0, Some(100), 0),
        (128, 128, None, 0),
        (8, 16, Some(5), 3),
        (8, 8, Some(8), 8),
        (0, 0, None, 0),
    ] {
        let case = Case {
            config: Some(config(t, u)),
            untrusted: bytes(u + 1, ulen),
            trusted: tlen.map(|n| bytes(t + 2, n)),
            ..Case::default()
        };
        assert_eq!(verdict(&case), Verdict::Accepted, "s_T {t}, s_U {u}, |T| {tlen:?}, |U| {ulen}");
    }
    // A declared length above the honest one is admitted (any D >= the string, J7.2), and C_T of an empty string.
    let case = Case { config: Some(config(64, 1024)), untrusted: bytes(3, 20), d_u: Some(Some(10)), trusted: Some(Vec::new()), ..Case::default() };
    assert_eq!(verdict(&case), Verdict::Accepted);
}

/// J2.2, J7.5 (round 3 #12): the untrusted string is existential; the statement binds only d_U. A proof with a
/// different string is another valid proof of the same statement.
#[test]
fn a_different_untrusted_string_is_another_valid_proof() {
    let u = bytes(0x31, 40);
    let mut other = u.clone();
    other[17] ^= 0x5A;
    let base = Case { config: Some(config(64, 128)), untrusted: u, trusted: Some(bytes(5, 7)), ..Case::default() };
    let (narg, st) = prove(&base).unwrap();
    let (narg2, st2) = prove(&Case { untrusted: other, ..base }).unwrap();
    assert_eq!((st.d_u, st.trusted), (st2.d_u, st2.trusted), "the same statement fields");
    assert_ne!(narg, narg2);
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    assert_eq!(verify(&st2, &narg2), Verdict::Accepted);
}

/// J7.3 through the provider's path (`jolt_trusted_advice`): C_T made by J4m's slot-local `slots::precommit` at
/// `slots::committed_log`'s size is the slot's commitment for the proof (the seam absorbs it, the verifier decodes it
/// against the layout, the opening proves the trusted claims); its statement digest is J4.3 item 7's, the same as J4s's
/// `trusted_advice_digest`. Invalid witness: the provider precommits A, the run reads B (one bit), the statement names
/// C_A: rejected at the opening (or at the slot's Mosaic on A).
#[test]
fn the_provider_precommits_c_t() {
    let a = bytes(0xC7, 40);
    let honest = Case { config: Some(config(64, 128)), untrusted: bytes(1, 30), trusted: Some(a.clone()), via_precommit: true, ..Case::default() };
    let (narg, st) = prove(&honest).unwrap();
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    // The same C_T as the harness's own commitment under its two-slot layout: slot-local (J10.3).
    let (_, direct) = prove(&Case { via_precommit: false, ..honest.clone() }).unwrap();
    assert_eq!((st.encoding.clone(), st.trusted), (direct.encoding, direct.trusted));
    // J4.3 item 7's digest of the encoding, under each Jolt-mode backend byte, is J4s's.
    let enc = st.encoding.clone().unwrap();
    for b in [crate::jolt_mode::params::Backend::Akita, crate::jolt_mode::params::Backend::Whir, crate::jolt_mode::params::Backend::Flock] {
        assert_eq!(trusted_digest(b as u8, &enc), crate::statement_jolt::trusted_advice_digest(b, &enc));
    }
    // Invalid witness: the run reads B where the provider committed A.
    let layout = layout_of(&config(64, 128));
    let edits = vec![(word(layout.trusted, 2), le_word(&a, 2) ^ 1)];
    let forged = Case { run_edits: edits, values_from_run: true, ..honest };
    rejected_at(verdict(&forged), OPENING);
    rejected_at(verdict(&Case { reduce_committed: true, ..forged }), SLOT_MOSAIC);
}

/// J7.5: a wrong C_T. The seam absorbs C_B (the statement names it) while the run used A: the trusted values of A pass
/// the Val evaluation, and either the opening against C_B rejects them (the slot's Mosaic on A) or the slot's Mosaic
/// does (on B). A proof made under C_A does not verify under C_B either (another transcript).
#[test]
fn a_wrong_trusted_commitment_is_rejected() {
    let a = bytes(0xA, 48);
    let mut b = a.clone();
    b[17] ^= 0x40;
    let honest = Case { config: Some(config(64, 128)), untrusted: bytes(1, 30), trusted: Some(a), ..Case::default() };
    let forged = Case { committed_trusted: Some(b.clone()), ..honest.clone() };
    rejected_at(verdict(&forged), OPENING);
    rejected_at(verdict(&Case { reduce_committed: true, ..forged }), SLOT_MOSAIC);
    let (narg, st) = prove(&honest).unwrap();
    let (_, st_b) = prove(&Case { trusted: Some(b), ..honest }).unwrap();
    assert!(matches!(verify(&Statement { trusted: st_b.trusted, encoding: st_b.encoding, ..st }, &narg), Verdict::Rejected(_)));
}

/// J13.1 item 2: the verifier checks C_T's digest against the statement before the transcript. A proof made honestly
/// under C_A for a statement that names C_B's digest is refused; without the check it would verify, proving the
/// statement about B with A's advice.
#[test]
fn the_statement_must_name_the_trusted_commitment() {
    let a = bytes(0xA, 48);
    let mut b = a.clone();
    b[3] ^= 1;
    let honest = Case { config: Some(config(64, 128)), untrusted: bytes(1, 30), trusted: Some(a), ..Case::default() };
    let (_, st_b) = prove(&Case { trusted: Some(b), ..honest.clone() }).unwrap();
    let (narg, st) = prove(&Case { statement_digest: st_b.trusted, ..honest }).unwrap();
    assert_eq!(verify(&st, &narg), Verdict::Refused(AdviceError::TrustedDigest));
}

/// J7.2, J7.5: a load beyond the declared length that needs a nonzero byte is unsatisfiable. The run read the whole
/// untrusted string (64 bytes) while G's U holds D = 16 bytes: AdU is zero at the words from D/8 on, so M̃0 differs from
/// the run's and the Val evaluation rejects, also when the string repeats U (which the zero factor alone excludes).
#[test]
fn a_load_beyond_the_declared_length_is_rejected() {
    let cfg = config(64, 64);
    let layout = layout_of(&cfg);
    let u = bytes(0x55, 16);
    let base = Case { config: Some(cfg), untrusted: u.clone(), d_u: Some(Some(4)), ..Case::default() };
    let tail: Vec<(u64, u64)> = (2..8).map(|j| (word(layout.untrusted, j), 0x1234_5678 ^ j)).collect();
    let periodic: Vec<(u64, u64)> = (2..8).map(|j| (word(layout.untrusted, j), le_word(&u, j as usize % 2))).collect();
    // The forgeries first (the periodic one passes exactly without the zero factor), then the honest run.
    for edits in [periodic, vec![tail[0]], tail] {
        rejected_at(verdict(&Case { run_edits: edits, ..base.clone() }), VAL_EVAL);
    }
    assert_eq!(verdict(&base), Verdict::Accepted);
}

/// S7: d_U outside {none} ∪ [3, log2 s_U] is refused before the transcript, without a panic (the NARG is never read).
#[test]
fn an_oversized_or_malformed_declared_length_is_refused() {
    let (narg, st) = prove(&Case { config: Some(config(64, 64)), untrusted: bytes(9, 30), ..Case::default() }).unwrap();
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    for d_u in [7u8, 8, 2, 0, 1, 31, 64, 200, 0xFE] {
        let v = verify(&Statement { d_u, ..st.clone() }, &narg);
        assert_eq!(v, Verdict::Refused(AdviceError::DeclaredLength { byte: d_u, s_u: 64 }), "d_U = {d_u}");
        assert_eq!(verify(&Statement { d_u, ..st.clone() }, &[]), v, "refused before reading the NARG");
    }
    // Without an untrusted region only none is admitted.
    let (narg, st) = prove(&Case { config: Some(config(64, 0)), ..Case::default() }).unwrap();
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    assert_eq!(verify(&Statement { d_u: 3, ..st }, &narg), Verdict::Refused(AdviceError::DeclaredLength { byte: 3, s_u: 0 }));
    // The prover refuses the same declarations.
    let bad = Case { config: Some(config(64, 64)), untrusted: bytes(9, 30), d_u: Some(Some(7)), ..Case::default() };
    assert_eq!(prove(&bad).err(), Some(AdviceError::DeclaredLength { byte: 7, s_u: 64 }));
}

/// J7.4: a string longer than its region is refused by the prover (Jolt's `create_emulator` refuses it too); a
/// trusted commitment of a larger slot (another n_T) does not decode as the layout's trusted slot.
#[test]
fn oversized_strings_are_refused() {
    let base = Case { config: Some(config(32, 64)), ..Case::default() };
    let too_long = |kind, len, capacity| Some(AdviceError::TooLong { kind, len, capacity });
    assert_eq!(prove(&Case { untrusted: bytes(1, 65), ..base.clone() }).err(), too_long(AdviceKind::Untrusted, 65, 64));
    assert_eq!(prove(&Case { trusted: Some(bytes(2, 33)), ..base.clone() }).err(), too_long(AdviceKind::Trusted, 33, 32));
    let short = Case { untrusted: bytes(1, 64), d_u: Some(Some(5)), ..base.clone() };
    assert_eq!(prove(&short).err(), Some(AdviceError::LongerThanDeclared { len: 64, declared: 32 }));
    // A provider's commitment to 64 bytes (a slot of n_T = 9) under a layout of s_T = 32 (n_T = 8): refused.
    let (narg, st) = prove(&Case { trusted: Some(bytes(2, 32)), ..base }).unwrap();
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    assert_eq!(verify(&Statement { trusted: None, ..st.clone() }, &narg), Verdict::Refused(AdviceError::TrustedPresence));
    let (_, big) = prove(&Case { config: Some(config(64, 64)), trusted: Some(bytes(2, 64)), ..Case::default() }).unwrap();
    let enc = big.encoding.unwrap();
    let trusted = Some(trusted_digest(harness_byte(), &enc));
    // The harness commits both slots at 2^19 carriers, so the other commitment may decode: refused at decoding or
    // rejected, never accepted (a slot of another committed size is refused at decoding: the conformance suite's
    // encodings).
    let v = verify(&Statement { trusted, encoding: Some(enc), ..st }, &narg);
    assert!(matches!(v, Verdict::Refused(AdviceError::Backend(_)) | Verdict::Rejected(_)), "{v:?}");
}

/// J7.5 (round 3): trusted advice with one bit flipped against the fixed C_T is rejected. With the edited string's
/// values (consistent with the run's M0): at the opening if the slot's Mosaic runs on the edited string, at the slot's
/// Mosaic if it runs on the committed one; with the committed values: at the Val evaluation. The trusted claims at a
/// forged point (values at another point than the verifier's): at the Val evaluation.
#[test]
fn edited_trusted_advice_is_rejected() {
    let cfg = config(64, 128);
    let layout = layout_of(&cfg);
    let t = bytes(0x7, 64);
    let base = Case { config: Some(cfg), untrusted: bytes(1, 30), trusted: Some(t.clone()), ..Case::default() };
    assert_eq!(verdict(&base), Verdict::Accepted);
    for (j, bit) in [(0u64, 0u32), (3, 37), (7, 63)] {
        let edits = vec![(word(layout.trusted, j), le_word(&t, j as usize) ^ (1 << bit))];
        let forged = Case { run_edits: edits, values_from_run: true, ..base.clone() };
        rejected_at(verdict(&forged), OPENING);
        rejected_at(verdict(&Case { reduce_committed: true, ..forged.clone() }), SLOT_MOSAIC);
        rejected_at(verdict(&Case { values_from_run: false, ..forged }), VAL_EVAL);
    }
    rejected_at(verdict(&Case { trusted_point_moved: true, ..base }), VAL_EVAL);
}

/// J7.5 (round 3): untrusted advice is existential, so the test is a changed opening against a fixed G: a run whose
/// untrusted word differs from G's U in one bit, with Ũ values of that run (consistent with its M0), is rejected by
/// G's Mosaic; the honest values are accepted.
#[test]
fn a_changed_untrusted_opening_against_a_fixed_g_is_rejected() {
    let cfg = config(64, 128);
    let layout = layout_of(&cfg);
    let u = bytes(0x9, 40);
    let base = Case { config: Some(cfg), untrusted: u.clone(), trusted: Some(bytes(3, 10)), ..Case::default() };
    assert_eq!(verdict(&base), Verdict::Accepted);
    assert_eq!(verdict(&Case { values_from_run: true, ..base.clone() }), Verdict::Accepted);
    for (j, bit) in [(0u64, 5u32), (4, 63), (5, 0)] {
        let edits = vec![(word(layout.untrusted, j), le_word(&u, j as usize) ^ (1 << bit))];
        rejected_at(verdict(&Case { run_edits: edits.clone(), values_from_run: true, ..base.clone() }), SLOT_MOSAIC);
        rejected_at(verdict(&Case { run_edits: edits, ..base.clone() }), VAL_EVAL);
    }
}

/// Π4: a raw advice maximum of 1 is rounded up to 8 bytes, as Jolt's SDK and
/// verifier round it. A string of up to 8 bytes proves (and reads as itself); a longer one is refused, by the prover's
/// capacity check, and its d_U by the verifier's S7. The same for the trusted maximum.
#[test]
fn a_raw_advice_maximum_of_1_is_rounded_up_to_8() {
    let u_cfg = MemConfig { max_untrusted_advice_size: 1, ..config(64, 0) };
    let full_u = Case { config: Some(u_cfg), untrusted: bytes(0x11, 8), ..Case::default() };
    let (narg, st) = prove(&full_u).unwrap();
    assert_eq!(st.d_u, 3);
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    assert_eq!(verdict(&Case { untrusted: bytes(0x11, 1), ..full_u.clone() }), Verdict::Accepted);
    let too_long = |kind| Some(AdviceError::TooLong { kind, len: 9, capacity: 8 });
    assert_eq!(prove(&Case { untrusted: bytes(0x11, 9), ..full_u.clone() }).err(), too_long(AdviceKind::Untrusted));
    assert_eq!(verify(&Statement { d_u: 4, ..st }, &narg), Verdict::Refused(AdviceError::DeclaredLength { byte: 4, s_u: 8 }));
    let t_cfg = MemConfig { max_trusted_advice_size: 1, ..config(0, 64) };
    let full_t = Case { config: Some(t_cfg), trusted: Some(bytes(0x12, 8)), ..Case::default() };
    assert_eq!(verdict(&full_t), Verdict::Accepted);
    assert_eq!(prove(&Case { trusted: Some(bytes(0x12, 9)), ..full_t }).err(), too_long(AdviceKind::Trusted));
}

/// J7.3, J10.4 (round-2 #16): the smallest trusted slot, s_T = 8 bytes, n_T = 6. Its Mosaic runs over 6 variables and
/// the PCS claim fixes the seventh bit coordinate (and every carrier coordinate) to 0. The provider's bits above the
/// slice change nothing; a run that uses them (the carrier's high half) as the trusted word is rejected at the opening.
#[test]
fn the_six_variable_trusted_slot() {
    let cfg = config(8, 64);
    let layout = layout_of(&cfg);
    assert_eq!(layout.n_t(), Some(6));
    let base = Case { config: Some(cfg), untrusted: bytes(1, 20), trusted: Some(bytes(0x6, 5)), ..Case::default() };
    let junk = Case { trusted_junk: Some(0x6A), ..base.clone() };
    // The forgery first (it passes exactly if the PCS claim's seventh bit coordinate is not fixed to 0). The fake word
    // is the high half of the provider's carrier (the junk's first draw, `prove`).
    let fake = TestRng(0x6A).next_u64();
    let forged = Case { run_edits: vec![(word(layout.trusted, 0), fake)], values_from_run: true, ..junk.clone() };
    rejected_at(verdict(&forged), OPENING);
    assert_eq!(verdict(&base), Verdict::Accepted);
    assert_eq!(verdict(&junk), Verdict::Accepted);
}

/// S6 and J13.1 item 2: C_T present with s_T = 0, the statement's and the caller's C_T disagreeing in presence, and an
/// encoding that does not decode as the trusted slot (with the statement's digest) are refused before the transcript;
/// the digest binds the backend byte.
#[test]
fn trusted_presence_is_checked_before_the_transcript() {
    let (narg, st) = prove(&Case { config: Some(config(64, 64)), trusted: Some(bytes(4, 64)), ..Case::default() }).unwrap();
    assert_eq!(verify(&st, &narg), Verdict::Accepted);
    assert_eq!(verify(&Statement { encoding: None, ..st.clone() }, &narg), Verdict::Refused(AdviceError::TrustedPresence));
    assert_eq!(verify(&Statement { trusted: None, ..st.clone() }, &narg), Verdict::Refused(AdviceError::TrustedPresence));
    assert_eq!(verify(&Statement { config: config(0, 64), ..st.clone() }, &narg), Verdict::Refused(AdviceError::TrustedWithoutRegion));
    let mut bad = st.encoding.clone().unwrap();
    bad.pop(); // a truncated encoding
    let trusted = Some(trusted_digest(harness_byte(), &bad));
    assert!(matches!(verify(&Statement { trusted, encoding: Some(bad), ..st.clone() }, &narg), Verdict::Refused(AdviceError::Backend(_))));
    let other = Some(trusted_digest(harness_byte() ^ 1, st.encoding.as_deref().unwrap()));
    assert_eq!(verify(&Statement { trusted: other, ..st }, &narg), Verdict::Refused(AdviceError::TrustedDigest));
}
