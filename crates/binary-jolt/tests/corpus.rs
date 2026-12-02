//! I1-18: corpus e2e, step 2 (J4 plan §3.6, §5.3 items 1 and 2, §5.4 stage 2): the Jolt examples, proved and verified
//! end to end under the default backend (`pcs::default_backend`: `BINARY_JOLT_PCS`, binary WHIR when unset).
//!
//! For one corpus entry (a guest directory with `program.elf` and `program.json`, a fixture directory or none; J4h's
//! manifest format) the driver runs
//! - J2 (`jolt_eei::Machine`, Jolt's EEI, equal to Jolt's tracer at the pin on J2's corpus): the reference outputs
//!   and panic flag;
//! - I1's path, as I1-13's end-to-end tests run it on fibonacci (`prover::e2e`'s tests): `assemble::parts_from_elf`
//!   (key generation in full mode, the honest run, the parts), C_T through J4m's `slots::precommit` when the fixture
//!   has a trusted string (the trusted slot before the trace, J10.1), the backend's keys for the parts' slot layout,
//!   `e2e::prove` and `e2e::verify_unadmitted`;
//!
//! and writes one JSON line: `proved` (the proof verifies, J2 halted, and the statement's outputs and panic flag are
//! J2's), `refused` (a typed refusal before the transcript, with its J14 row), or `failed` (the first failing step: the
//! parts, C_T, the keys, the prover, the verifier, J2 not halting, or outputs that differ from J2's; with the error),
//! and n, L, ℓ, d_U, the NARG's size and the times. A panic inside an entry is that entry's `crash`; the run goes on.
//! The driver's own tests prove a small in-tree guest and inject faults (a reference output or panic flag changed, J2
//! not halting, a NARG byte flipped), each of which must turn the verified proof into a failure (review F1, F2).
//!
//! Driving: `cargo test --release --test corpus -- --ignored --exact corpus`. Without CORPUS_MANIFEST it runs the
//! committed corpus, Jolt's examples at the Jolt pin (`tests/fixtures/jolt-guests`, one directory per entry with its
//! `fixture/`); CORPUS_MANIFEST names another (lines `name<TAB>guest dir<TAB>fixture dir or -`). CORPUS_OUT receives the
//! JSON lines, appended and flushed per entry (default `corpus/results.jsonl` in the test's tmp dir, printed at the
//! start); CORPUS_SCRATCH is the backends' key scratch (default the test's tmp dir). CORPUS_RELEASE_CPU=1 opts in to
//! G5 M2 (off by default).
//! CORPUS_CACHE_PROOFS=k (binary WHIR only): k more proofs of the entry after the first, each from the same
//! precommitments issued by a keep-mode cache (`prover::slots::PrecommitmentCache::issue`), timed
//! (`cached_prove_ms`) and verified; their NARG strings must equal the first's.
use binary_jolt::jolt_eei::inline::Pure;
use binary_jolt::jolt_eei::machine::{Fault, Machine, TraceDigest};
use binary_jolt::jolt_eei::{Fixture, Program};
use binary_jolt::pcs::{Akita, BackendId, KeyEnv, Lifetime, Pcs, Precommitment, Role, SlotSpec};
use binary_jolt::pcs::{flock::DefaultFlock, hash::DefaultHash};
use binary_jolt::prover::slots::PrecommitmentCache;
use binary_jolt::prover::advice::{d_u_byte, trusted_digest, trusted_slot_spec, AdvicePublic, TrustedAdvice};
use binary_jolt::prover::assemble::{PartsOptions, Preprocessed};
use binary_jolt::prover::e2e;
use binary_jolt::prover::program_slot::ProgramSlot;
use binary_jolt::prover::slots::{committed_log, precommit, SlotLayout, SlotWitness, PROGRAM, TRUSTED};
use binary_jolt::prover::templates::STANDARD_PROVIDERS;
use binary_jolt::prover::inputs::ProverInputs;
use binary_jolt::prover::types::{ProgGroup, PublicJ, SlotPoly, WitnessJ};
use binary_jolt::prover::RAM_START;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What the corpus needs of a backend beyond [`Pcs`]: binary WHIR's residency choice and its precommitment cache.
trait CorpusPcs: Pcs {
    type Caches;
    /// W3: CORPUS_WHIR_RESIDENCY=keep|release picks what WHIR's prover keeps between commit and opening (a prover
    /// choice; the bytes are the same in every mode). Unset: the key's default (keep).
    fn set_residency(_: &mut Self::ProverKey) -> Result<(), String> {
        Ok(())
    }
    /// Keep-mode caches of the precommitments, for CORPUS_CACHE_PROOFS.
    fn keep(pre: &[Precommitment<Self>]) -> Result<Self::Caches, String>;
    /// The precommitments again, issued by the caches.
    fn issue(caches: &Self::Caches) -> Vec<Precommitment<Self>>;
}

impl CorpusPcs for DefaultHash {
    type Caches = Vec<PrecommitmentCache<DefaultHash>>;
    fn set_residency(pk: &mut Self::ProverKey) -> Result<(), String> {
        if let Ok(mode) = std::env::var("CORPUS_WHIR_RESIDENCY") {
            pk.residency = mode.parse()?;
        }
        Ok(())
    }
    fn keep(pre: &[Precommitment<Self>]) -> Result<Self::Caches, String> {
        pre.iter().cloned().map(PrecommitmentCache::keep).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }
    fn issue(caches: &Self::Caches) -> Vec<Precommitment<Self>> {
        caches.iter().map(|c| c.issue()).collect()
    }
}

macro_rules! no_cache {
    ($($b:ty),*) => {$(
        impl CorpusPcs for $b {
            type Caches = ();
            fn keep(_: &[Precommitment<Self>]) -> Result<(), String> {
                Err("CORPUS_CACHE_PROOFS needs binary WHIR".into())
            }
            fn issue(_: &()) -> Vec<Precommitment<Self>> {
                Vec::new()
            }
        }
    )*};
}
no_cache!(Akita, DefaultFlock);

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn hex(d: &TraceDigest) -> String {
    format!("{:016x}{:016x}", d.0[0], d.0[1])
}

/// J2's trace digest as Jolt defines it: without J2F's vr40 term (Jolt's instruction temporary; Jolt has none),
/// rebuilt from J2's per-step effects as `tests/j4x_exec.rs`'s `J2View`: after each step the new PC, x1..x39 that
/// changed (x32, x33 the reservations, x34..x39 the CSRs), J2's store journal (`Machine::stores`), the tape's appended
/// bytes and read position.
struct GuestDigest {
    digest: TraceDigest,
    regs: [u64; 39],
    tape: (usize, usize),
}

impl GuestDigest {
    fn regs(m: &Machine) -> [u64; 39] {
        std::array::from_fn(|i| match i {
            0..=30 => m.x[i + 1],
            31 | 32 => m.reservation[i - 31],
            _ => m.csr[i - 33],
        })
    }

    fn new(m: &Machine) -> Self {
        GuestDigest { digest: TraceDigest::default(), regs: Self::regs(m), tape: (m.advice_tape.len(), m.tape_at) }
    }

    fn step(&mut self, m: &Machine) {
        self.digest.absorb(m.pc);
        let regs = Self::regs(m);
        for (r, (&a, &b)) in self.regs.iter().zip(&regs).enumerate() {
            if a != b {
                self.digest.absorb(TraceDigest::REGISTER | (r + 1) as u64);
                self.digest.absorb(b);
            }
        }
        self.regs = regs;
        for &(address, _, after) in &m.stores {
            self.digest.absorb(TraceDigest::MEMORY);
            self.digest.absorb(address);
            self.digest.absorb(after);
        }
        if m.advice_tape.len() > self.tape.0 {
            self.digest.absorb_tape(&m.advice_tape[self.tape.0..]);
        }
        if m.tape_at != self.tape.1 {
            self.digest.absorb(TraceDigest::READ);
            self.digest.absorb(m.tape_at as u64);
        }
        self.tape = (m.advice_tape.len(), m.tape_at);
    }
}

/// J2's run as `Machine::run(inlines, max_steps, None)` makes it (without its checkpoints), stepped here for Jolt's
/// digest: the fault `Machine::run` returns (none when J2 stalled; `Fault::Steps` at the step limit) and the digest.
fn j2_run(m: &mut Machine, max_steps: u64) -> (Option<Fault>, TraceDigest) {
    let mut inlines = Pure::default();
    let mut k1 = GuestDigest::new(m);
    while !m.stalled {
        if m.steps >= max_steps {
            return (Some(Fault::Steps { limit: max_steps }), k1.digest);
        }
        if let Err(f) = m.step(&mut inlines) {
            return (Some(f), k1.digest);
        }
        k1.step(m);
    }
    (None, k1.digest)
}

/// The J14 row of a typed refusal inside an error of I1's path (`Refusal { row: "Π7", .. }`), if there is one.
fn refusal_row(e: &str) -> Option<String> {
    let i = e.find("row: \"")? + 6;
    let j = e[i..].find('"')?;
    Some(e[i..i + j].to_string())
}

/// CORPUS_CACHE_PROOFS: 0 when it is not set. A set value must be a count: a typo is an error, not the check turned off.
fn cache_proofs() -> Result<usize, String> {
    parse_cache_proofs(std::env::var_os("CORPUS_CACHE_PROOFS"))
}

fn parse_cache_proofs(value: Option<std::ffi::OsString>) -> Result<usize, String> {
    match value {
        None => Ok(0),
        Some(v) => v.to_str().and_then(|k| k.parse().ok()).ok_or_else(|| format!("CORPUS_CACHE_PROOFS={v:?} is not a count")),
    }
}

/// The verdict of an error at `step`: `refused` with its row when the error is a typed refusal, else `failed`.
fn error(step: &str, e: String) -> Value {
    match refusal_row(&e) {
        Some(row) => json!({"verdict": "refused", "row": row, "stage": step, "why": e}),
        None => json!({"verdict": "failed", "stage": step, "why": e}),
    }
}

/// C_T of the fixture's trusted string under `B` (J4m's slot-local precommitment at J10.5's committed size), and the
/// parts of the same run with it: the statement carries C_T's digest under the parameter set's backend byte, the
/// advice part its trusted term, the slots the trusted slot (before the trace) and the witness T's carriers (as
/// I1-13's end-to-end test with trusted advice). Returns the precommitment and C_T's encoding.
fn add_trusted<B: Pcs>(parts: &mut ProverInputs, trusted: &[u8], env: &KeyEnv) -> Result<(Precommitment<B>, Vec<u8>, u128), String> {
    let t = TrustedAdvice::new(trusted, parts.key.config.max_trusted_advice_size).map_err(|e| e.to_string())?;
    let log = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, t.n_t()).map_err(|e| e.to_string())?;
    let carriers = t.carriers(log).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let (pre, encoding) = precommit::<B>(&trusted_slot_spec(log), &carriers, env).map_err(|e| e.to_string())?;
    // C_T's commitment alone (the advice provider's one-time work), not the statement and witness updates below.
    let precommit_ms = t0.elapsed().as_millis();
    parts.statement.trusted_advice = Some(trusted_digest(parts.params.backend as u8, &encoding));
    let d_u = d_u_byte(parts.statement.d_u);
    parts.advice = AdvicePublic::new(&parts.key.config, parts.params.l_ram, d_u, true).map_err(|e| e.to_string())?;
    parts.advice_w.trusted = trusted.to_vec();
    parts.slots = SlotLayout::for_program::<B>(&parts.key, &parts.params, &parts.statement).map_err(|e| format!("{e:?}"))?;
    parts.slots_w.trusted = Some(carriers);
    Ok((pre, encoding, precommit_ms))
}

/// I1-19's invalid-statement and invalid-witness checks at the entry's own shape (CORPUS_NEG, a comma list):
/// - `v`, the verifier on the honest NARG: a trailing byte, a truncated NARG, a flipped byte at each end and in the
///   middle; another statement (an input byte, the panic flag, an output byte, d_U + 1); another L and ℓ; C_T absent, a
///   C_T byte flipped, the C_T of a trusted string with one byte flipped (its digest in the statement); in committed
///   mode a C_P byte flipped and the C_P of Prog with one bit flipped (I1-02's test, at this shape);
/// - the prover with one invalid witness each, everything else honest: `g` (one bit of G's packed words), `u` (one
///   byte of the untrusted advice string), `t` (one bit of the trusted slot's carriers under the honest C_T), `prog`
///   (one bit of Prog's carriers under the honest C_P); `table` (the unfetched-row table) is in-crate only.
/// Each row is `rejected` (by the verifier), `refused` (by the prover), `skipped` (not applicable here), or `ACCEPTED`
/// (a soundness failure: the entry fails).
struct Negatives<'a, B: Pcs> {
    parts: &'a ProverInputs,
    pk: &'a <B as Pcs>::ProverKey,
    vk: &'a <B as Pcs>::VerifierKey,
    narg: &'a [u8],
    c_t: Option<&'a [u8]>,
    program: Option<&'a (ProgramSlot, u32)>,
    env: &'a KeyEnv<'a>,
}

impl<B: Pcs> Negatives<'_, B> {
    fn run(&self, which: &[&str]) -> Vec<Value> {
        let mut rows = Vec::new();
        for w in which {
            let t = Instant::now();
            match *w {
                "v" => self.verifier_side(&mut rows),
                "g" => {
                    let mut sw = self.slot_witness();
                    let i = sw.words.len() / 2;
                    sw.words[i] ^= 1 << 5;
                    rows.push(self.forged_witness("g: one bit of G's packed words", Some(&sw), None));
                }
                "u" => {
                    let mut aw = self.parts.advice_w.clone();
                    if aw.untrusted.is_empty() {
                        rows.push(skipped("u: no untrusted advice"));
                    } else {
                        let i = aw.untrusted.len() / 2;
                        aw.untrusted[i] ^= 1;
                        rows.push(self.forged_witness("u: one byte of the untrusted advice string", None, Some(&aw)));
                    }
                }
                "t" => {
                    let mut sw = self.slot_witness();
                    match sw.trusted.as_mut() {
                        Some(c) => {
                            c[0] ^= 1;
                            rows.push(self.forged_witness("t: one bit of the trusted slot's carriers (honest C_T)", Some(&sw), None));
                        }
                        None => rows.push(skipped("t: no trusted advice")),
                    }
                }
                "prog" => {
                    let mut sw = self.slot_witness();
                    match (sw.program.as_mut(), self.program) {
                        (Some(c), Some((slot, _))) => {
                            let rom0 = slot.component(SlotPoly::Program(ProgGroup::Rom0)).map_or(0, |c| c.base);
                            c[(rom0 >> 7) as usize] ^= 1;
                            rows.push(self.forged_witness("prog: one bit of Prog's carriers (honest C_P)", Some(&sw), None));
                        }
                        _ => rows.push(skipped("prog: full mode (no program slot)")),
                    }
                }
                // The unfetched-row table needs the crate's `TableJ::from_rows` (crate-private): I1-02's in-crate
                // `committed_end_to_end` runs it; the driver reports it as not run here.
                "table" => rows.push(skipped("table: in-crate only (I1-02 committed_end_to_end)")),
                other => rows.push(json!({"what": other, "result": "unknown"})),
            }
            if let Some(last) = rows.last_mut() {
                last["ms"] = json!(t.elapsed().as_millis());
            }
        }
        rows
    }

    fn slot_witness(&self) -> SlotWitness {
        let s = &self.parts.slots_w;
        SlotWitness { words: s.words.clone(), program: s.program.clone(), trusted: s.trusted.clone() }
    }

    /// The honest precommitments again (both are deterministic; a precommitment is not Clone): C_P, then C_T.
    fn pre(&self) -> Result<Vec<Precommitment<B>>, String> {
        let mut pre = Vec::new();
        if let Some((slot, log)) = self.program {
            pre.push(slot.commit::<B>(*log, self.env).map_err(|e| format!("C_P again: {e:?}"))?.0);
        }
        if let (Some(c), Some(s)) = (self.parts.slots_w.trusted.as_ref(), self.parts.slots.pcs.slot(TRUSTED)) {
            pre.push(precommit::<B>(&trusted_slot_spec(s.log_carriers), c, self.env).map_err(|e| format!("C_T again: {e:?}"))?.0);
        }
        Ok(pre)
    }

    /// The prover on one invalid witness part (everything else honest), then the verifier on its NARG.
    fn forged_witness(&self, what: &str, slots: Option<&SlotWitness>, advice: Option<&binary_jolt::prover::advice::AdviceWitness>) -> Value {
        let pre = match self.pre() {
            Ok(p) => p,
            Err(e) => return json!({"what": what, "result": "error", "why": e}),
        };
        let honest = self.parts.witness();
        let wit = WitnessJ { slots: slots.unwrap_or(honest.slots), advice: advice.unwrap_or(honest.advice), ..honest };
        let public = self.parts.public();
        match e2e::prove::<B>(self.pk, &public, &wit, pre) {
            Err(e) => json!({"what": what, "result": "refused", "why": short(&e.to_string())}),
            Ok(bad) => verdict(what, e2e::verify_unadmitted::<B>(self.vk, &public, self.c_t, &bad).map_err(|e| e.to_string())),
        }
    }

    fn verify(&self, what: &str, public: &PublicJ, c_t: Option<&[u8]>, narg: &[u8]) -> Value {
        verdict(what, e2e::verify_unadmitted::<B>(self.vk, public, c_t, narg).map_err(|e| e.to_string()))
    }

    fn verifier_side(&self, rows: &mut Vec<Value>) {
        let (parts, narg, c_t) = (self.parts, self.narg, self.c_t);
        let public = parts.public();
        // The honest NARG verifies (the control).
        let control = e2e::verify_unadmitted::<B>(self.vk, &public, c_t, narg);
        rows.push(json!({"what": "control: the honest NARG", "result": if control.is_ok() { "accepted" } else { "CONTROL REJECTED" }}));
        // Bytes.
        rows.push(self.verify("a trailing byte", &public, c_t, &[narg, &[0]].concat()));
        rows.push(self.verify("a truncated NARG", &public, c_t, &narg[..narg.len() - 1]));
        for at in [0, narg.len() / 2, narg.len() - 1] {
            let mut bad = narg.to_vec();
            bad[at] ^= 1;
            rows.push(self.verify(&format!("a flipped byte at {at} of {}", narg.len()), &public, c_t, &bad));
        }
        // Another statement.
        let mut st = parts.statement.clone();
        if st.inputs.is_empty() {
            rows.push(skipped("another statement: an input byte (no inputs)"));
        } else {
            st.inputs[0] ^= 1;
            rows.push(self.verify("another statement: an input byte", &PublicJ { statement: &st, ..parts.public() }, c_t, narg));
        }
        let mut st = parts.statement.clone();
        st.panic = !st.panic;
        rows.push(self.verify("another statement: the panic flag", &PublicJ { statement: &st, ..parts.public() }, c_t, narg));
        let mut st = parts.statement.clone();
        st.outputs.push(1);
        rows.push(self.verify("another statement: an output byte more", &PublicJ { statement: &st, ..parts.public() }, c_t, narg));
        let mut st = parts.statement.clone();
        st.d_u = Some(st.d_u.map_or(0, |d| d + 1));
        rows.push(self.verify("another statement: d_U + 1 (or declared)", &PublicJ { statement: &st, ..parts.public() }, c_t, narg));
        // Another L, ℓ.
        let mut p = parts.params;
        p.l_ram += 1;
        rows.push(self.verify("another L (L + 1)", &PublicJ { params: &p, ..parts.public() }, c_t, narg));
        let mut p = parts.params;
        p.l += 1;
        rows.push(self.verify("another ℓ (ℓ + 1)", &PublicJ { params: &p, ..parts.public() }, c_t, narg));
        // C_T.
        if let Some(enc) = c_t {
            rows.push(self.verify("C_T absent (the statement carries its digest)", &public, None, narg));
            let mut bad = enc.to_vec();
            let i = bad.len() / 2;
            bad[i] ^= 1;
            rows.push(self.verify("a C_T byte flipped", &public, Some(&bad), narg));
            let mut trusted = parts.advice_w.trusted.clone();
            trusted[0] ^= 1;
            match other_c_t::<B>(parts, &trusted, self.env) {
                Ok(other) => {
                    let mut st = parts.statement.clone();
                    st.trusted_advice = Some(trusted_digest(parts.params.backend as u8, &other));
                    rows.push(self.verify("another trusted string's C_T (its digest in the statement)", &PublicJ { statement: &st, ..parts.public() }, Some(&other), narg));
                }
                Err(e) => rows.push(json!({"what": "another trusted string's C_T", "result": "error", "why": e})),
            }
        } else {
            rows.push(skipped("C_T: no trusted advice"));
        }
        // C_P (committed mode).
        match (self.program, parts.key.program_commitment.as_ref()) {
            (Some((slot, log)), Some(enc)) => {
                let mut bad = enc.clone();
                let i = bad.len() / 2;
                bad[i] ^= 1;
                let mut key = parts.key.clone();
                key.program_commitment = Some(bad);
                rows.push(self.verify("a C_P byte flipped in the key", &PublicJ { key: &key, ..parts.public() }, c_t, narg));
                let mut flipped = slot.committed_carriers(*log);
                let rom0 = slot.component(SlotPoly::Program(ProgGroup::Rom0)).map_or(0, |c| c.base);
                flipped[(rom0 >> 7) as usize] ^= 1;
                let spec = SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: *log, live_carriers: None };
                match precommit::<B>(&spec, &flipped, self.env) {
                    Ok((_, wrong)) => {
                        let mut key = parts.key.clone();
                        key.program_commitment = Some(wrong);
                        rows.push(self.verify("the C_P of Prog with one bit flipped, in the key", &PublicJ { key: &key, ..parts.public() }, c_t, narg));
                    }
                    Err(e) => rows.push(json!({"what": "the C_P of Prog with one bit flipped", "result": "error", "why": format!("{e:?}")})),
                }
            }
            _ => rows.push(skipped("C_P: full mode")),
        }
    }
}

/// C_T of another trusted string at the same slot size.
fn other_c_t<B: Pcs>(parts: &ProverInputs, trusted: &[u8], env: &KeyEnv) -> Result<Vec<u8>, String> {
    let t = TrustedAdvice::new(trusted, parts.key.config.max_trusted_advice_size).map_err(|e| e.to_string())?;
    let log = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, t.n_t()).map_err(|e| e.to_string())?;
    let carriers = t.carriers(log).map_err(|e| e.to_string())?;
    Ok(precommit::<B>(&trusted_slot_spec(log), &carriers, env).map_err(|e| e.to_string())?.1)
}

fn verdict(what: &str, r: Result<(), String>) -> Value {
    match r {
        Ok(()) => json!({"what": what, "result": "ACCEPTED"}),
        Err(e) => json!({"what": what, "result": "rejected", "why": short(&e)}),
    }
}

fn skipped(what: &str) -> Value {
    json!({"what": what, "result": "skipped"})
}

fn short(e: &str) -> String {
    e.chars().take(240).collect()
}

/// Faults the driver's own tests inject (review F1, F2); each must turn a verified proof into a failure. The corpus
/// runs with none.
#[derive(Clone, Copy, Default)]
struct Faults {
    /// J2's first output byte flipped: the reference no longer matches the statement's outputs.
    j2_output: bool,
    /// J2's panic flag flipped.
    j2_panic: bool,
    /// J2 reported as not halted.
    j2_fault: bool,
    /// One byte of the NARG flipped before the verifier reads it.
    narg: bool,
}

/// Runs one corpus entry (see the module doc) under the default backend (`BINARY_JOLT_PCS`, binary WHIR when unset).
fn drive(name: &str, guest: &Path, fixture_dir: Option<&Path>, scratch: &Path, faults: Faults) -> Value {
    match binary_jolt::pcs::default_backend() {
        Ok(BackendId::Akita) => drive_with::<Akita>(name, guest, fixture_dir, scratch, faults),
        Ok(BackendId::BinaryWhir) => drive_with::<DefaultHash>(name, guest, fixture_dir, scratch, faults),
        Ok(BackendId::Ligerito) => drive_with::<DefaultFlock>(name, guest, fixture_dir, scratch, faults),
        Err(e) => json!({"name": name, "i1": error("backend", e.to_string())}),
    }
}

fn drive_with<B: CorpusPcs>(name: &str, guest: &Path, fixture_dir: Option<&Path>, scratch: &Path, faults: Faults) -> Value {
    let t0 = Instant::now();
    // I1-20's measurement hooks (with BINARY_JOLT_MEASURE): this entry's phases only (parts, keys, the proof).
    let _ = binary_jolt::measure::take();
    let elf = std::fs::read(guest.join("program.elf")).unwrap_or_default();
    let mut doc = json!({"schema": "i1-corpus/v2", "name": name, "guest": guest.display().to_string(),
                         "fixture": fixture_dir.map(|f| f.display().to_string()), "elf_sha256": sha(&elf),
                         "backend": format!("{:?}", B::ID)});
    let program = match Program::read(guest) {
        Ok(p) => p,
        Err(e) => {
            // Jolt refuses the ELF or its program.json (decode_elf, tohost, MemoryConfig): so does Jolt (Π1, Π4).
            doc["i1"] = json!({"verdict": "refused", "row": "Π1", "stage": "program", "why": e});
            return doc;
        }
    };
    let fixture = match fixture_dir.map(Fixture::read) {
        Some(Ok(f)) => f,
        Some(Err(e)) => {
            doc["i1"] = json!({"verdict": "failed", "stage": "fixture", "why": e.to_string()});
            return doc;
        }
        None => Fixture::default(),
    };
    doc["advice"] = json!({"trusted": fixture.trusted_advice.len(), "untrusted": fixture.untrusted_advice.len(),
                           "tape": fixture.advice_tape.as_ref().map(|t| t.len())});

    // J2's run (as `Machine::run`, without its checkpoints): the reference outputs and panic flag, whether it halted
    // (review F2: a J2 that refuses or faults is no reference), its steps, its trace digest and Jolt's (without the
    // vr40 term), which I1's run must equal. Only these facts are kept.
    let (mut j2_out, mut j2_panic, mut j2_halted, j2_trace) = match program.machine(&fixture) {
        Ok(mut m) => {
            let (end, k1) = j2_run(&mut m, 1 << 36);
            let halted = end.is_none() && m.stalled;
            doc["j2"] = json!({"steps": m.steps, "halted": halted, "fault": end.as_ref().map(|f| format!("{f:?}")), "panic": m.device.panic,
                               "outputs_sha256": sha(&m.device.outputs), "digest": hex(&m.digest), "digest_kind1": hex(&k1)});
            (m.device.outputs.clone(), m.device.panic, halted, Some((m.steps, k1)))
        }
        Err(e) => {
            doc["j2"] = json!({"refused": e, "halted": false});
            (Vec::new(), false, false, None)
        }
    };
    if faults.j2_output {
        if j2_out.is_empty() {
            j2_out.push(0);
        }
        j2_out[0] ^= 1;
    }
    j2_panic ^= faults.j2_panic;
    j2_halted &= !faults.j2_fault;

    // CORPUS_SHARED_SCRATCH=1: one key scratch for every entry, kept (the backends' verified setup artifacts, such as
    // Akita's pinned `verifier-setup-log<n>.bin`, then serve the next entry of the same slot sizes); else per entry.
    let shared = std::env::var("CORPUS_SHARED_SCRATCH").as_deref() == Ok("1");
    let dir: PathBuf = if shared { scratch.join("shared") } else { scratch.join(name.replace('/', "_")) };
    let _ = std::fs::create_dir_all(&dir);
    let env = KeyEnv { scratch: &dir };

    // I1's parts: key generation, the honest run, the parts. Full mode first (J9.3 mode 0); where full mode refuses
    // with Π7 (w_f > 15 or the image above J9.3's bound), committed mode (I1-02): the program slot's C_P
    // first in the layout (CORPUS_COMMITTED=0 keeps the full-mode verdict).
    let t = Instant::now();
    let committed_allowed = std::env::var("CORPUS_COMMITTED").as_deref() != Ok("0");
    // The J2 digest (Jolt's trace digest, `digest_match_j2`'s evidence) is on by default here;
    // CORPUS_J2_DIGEST=0 skips its absorption (a proving-path timing run, no digest evidence).
    let opts = PartsOptions { j2_digest: std::env::var("CORPUS_J2_DIGEST").as_deref() != Ok("0") };
    // The preprocessing (the program's record, key and table, with C_P in committed mode: once per program, before
    // any input) is timed apart, `program_key_ms` inside `parts_ms` (P1); the parts are reached the same way.
    let parts_in = |committed: bool| -> Result<_, String> {
        let t = Instant::now();
        let pre = if committed {
            Preprocessed::<B>::committed(&elf, program.config, STANDARD_PROVIDERS, &env)?
        } else {
            Preprocessed::<B>::full(&elf, program.config, STANDARD_PROVIDERS)?
        };
        let program_key_ms = t.elapsed().as_millis();
        pre.parts(&fixture, opts).map(|(p, h, cp)| (p, h, cp, program_key_ms))
    };
    let (mut parts, h, c_p, program_key_ms) = match parts_in(false) {
        Ok(x) => x,
        Err(e) if committed_allowed && refusal_row(&e).as_deref() == Some("Π7") => {
            match parts_in(true) {
                Ok(x) => x,
                Err(e) => {
                    doc["i1"] = error("parts (committed)", e);
                    doc["secs"] = json!(t0.elapsed().as_secs_f64());
                    return doc;
                }
            }
        }
        Err(e) => {
            doc["i1"] = error("parts", e);
            doc["secs"] = json!(t0.elapsed().as_secs_f64());
            return doc;
        }
    };
    let mode = if c_p.is_some() { "committed" } else { "full" };
    let mut i1 = json!({"mode": mode, "n": h.n, "L": h.l_ram, "l": h.l, "d_u": h.d_u, "p": h.panic,
                        "w_f": parts.table.w_f, "parts_ms": t.elapsed().as_millis(), "program_key_ms": program_key_ms});
    let mut out = j2_out.clone();
    out.resize(h.outputs.len().max(out.len()), 0);
    let outputs_match = h.outputs == out && h.panic == j2_panic;
    i1["outputs_match_j2"] = json!(outputs_match);
    // The run's steps and trace digest against J2's, Jolt's digest (the guests' outputs can be empty:
    // max_output_size 0). Recorded, not a verdict: the outputs and the panic flag are.
    i1["steps"] = json!(h.steps);
    i1["digest"] = json!(h.digest.as_ref().map(|d| hex(d)));
    if let Some((steps, digest)) = j2_trace {
        i1["steps_match_j2"] = json!(h.steps == steps);
        i1["digest_match_j2"] = json!(h.digest.map(|d| d == digest));
    }

    let result = (|| -> Result<Value, Value> {
        // Precommitments in layout order: C_P (committed mode), then C_T (J10.1).
        let mut pre: Vec<Precommitment<B>> = Vec::new();
        let program_slot = c_p.map(|cp| {
            pre.push(cp.precommitment);
            (cp.slot, cp.log_carriers)
        });
        // C_T's precommitment alone (the advice provider's work, once per trusted string); C_P's is in program_key_ms.
        let mut trusted_precommit_ms = 0;
        let c_t = if fixture.trusted_advice.is_empty() {
            None
        } else {
            let (p, enc, ms) = add_trusted::<B>(&mut parts, &fixture.trusted_advice, &env).map_err(|e| error("C_T", e))?;
            trusted_precommit_ms = ms;
            pre.push(p);
            Some(enc)
        };
        let cache_proofs = cache_proofs().map_err(|e| error("cache", e))?;
        let caches = if cache_proofs > 0 { Some(B::keep(&pre).map_err(|e| error("cache", e))?) } else { None };
        let t = Instant::now();
        let params = B::params(&parts.slots.pcs).map_err(|e| error("keys", e.to_string()))?;
        let m = binary_jolt::measure::scope("keys.prover_key", None);
        let mut pk = B::prover_key(&params, &env).map_err(|e| error("keys", e.to_string()))?;
        m.end(None);
        B::set_residency(&mut pk).map_err(|e| error("keys", e))?;
        let prover_key_ms = t.elapsed().as_millis();
        let vk = B::verifier_key(&params, &env).map_err(|e| error("keys", e.to_string()))?;
        let keys_ms = t.elapsed().as_millis();
        // M3: the proof owns G (freed at the opening) unless the negatives below prove these parts again.
        let neg = std::env::var("CORPUS_NEG").unwrap_or_default();
        let g = (neg.is_empty() && cache_proofs == 0).then(|| parts.take_g());
        // Opt-in and off by default (no memory saving may cost prover time): CORPUS_RELEASE_CPU=1 lets a driver that proves
        // once (no negatives, which prove the same parts again) free the CPU planes and trace columns after their
        // stages.
        let release_cpu = std::env::var("CORPUS_RELEASE_CPU").as_deref() == Ok("1");
        // Not with cache proofs: they prove the same parts again after the first proof.
        if neg.is_empty() && release_cpu && cache_proofs == 0 {
            parts.cpu.allow_release();
        }
        let (public, witness) = (parts.public(), parts.witness());
        let t = Instant::now();
        let mut narg = match g {
            Some(g) => e2e::prove_owned::<B>(&pk, &public, &witness, g, pre),
            None => e2e::prove::<B>(&pk, &public, &witness, pre),
        }
        .map_err(|e| error("prove", e.to_string()))?;
        let prove_ms = t.elapsed().as_millis();
        let measured = binary_jolt::measure::take();
        if faults.narg {
            let k = narg.len() / 2;
            narg[k] ^= 1;
        }
        let t = Instant::now();
        e2e::verify_unadmitted::<B>(&vk, &public, c_t.as_deref(), &narg).map_err(|e| error("verify", e.to_string()))?;
        let verify_ms = t.elapsed().as_millis();
        let mut v = json!({"verdict": "proved", "slots": parts.slots.pcs.slots().len(), "proof_bytes": narg.len(), "narg_sha256": sha(&narg),
                           "keys_ms": keys_ms, "prove_ms": prove_ms, "verify_ms": verify_ms,
                           // P1: the prover's preprocessing (the program key with C_P, then the PCS prover key), as
                           // classic Jolt's preprocessing is apart from its proving time.
                           "prover_key_ms": prover_key_ms, "preprocess_ms": program_key_ms + prover_key_ms,
                           "trusted_precommit_ms": trusted_precommit_ms});
        if let Some(caches) = &caches {
            let mut cached = Vec::new();
            for _ in 0..cache_proofs {
                let issued = B::issue(caches);
                let t = Instant::now();
                let again = e2e::prove::<B>(&pk, &public, &witness, issued).map_err(|e| error("prove (cache)", e.to_string()))?;
                cached.push(t.elapsed().as_millis());
                e2e::verify_unadmitted::<B>(&vk, &public, c_t.as_deref(), &again).map_err(|e| error("verify (cache)", e.to_string()))?;
                if again != narg {
                    return Err(error("cache", "a proof from the cache is another NARG string".into()));
                }
            }
            v["cached_prove_ms"] = json!(cached);
        }
        if !measured.is_empty() {
            v["measure"] = binary_jolt::measure::json(&measured);
            // The process's peak so far: with the hooks on, /usr/bin/time's maximum understates it (review F2).
            v["process_peak"] = json!(binary_jolt::measure::process_peak(0));
        }
        if !neg.is_empty() {
            let which: Vec<&str> = neg.split(',').map(str::trim).collect();
            let ctx = Negatives::<B> { parts: &parts, pk: &pk, vk: &vk, narg: &narg, c_t: c_t.as_deref(), program: program_slot.as_ref(), env: &env };
            let rows = ctx.run(&which);
            let accepted: Vec<&str> = rows.iter().filter(|r| r["result"] == "ACCEPTED").filter_map(|r| r["what"].as_str()).collect();
            if !accepted.is_empty() {
                v["verdict"] = json!("failed");
                v["stage"] = json!("negatives");
                v["why"] = json!(format!("accepted: {}", accepted.join("; ")));
            }
            v["negatives"] = json!(rows);
        }
        if !j2_halted {
            v["verdict"] = json!("failed");
            v["stage"] = json!("j2");
            v["why"] = json!("the proof verifies, but J2 did not halt: there is no reference for the outputs");
        } else if !outputs_match {
            v["verdict"] = json!("failed");
            v["stage"] = json!("outputs");
            v["why"] = json!("the proof verifies, but the statement's outputs or panic flag differ from J2's");
        }
        Ok(v)
    })();
    if !shared {
        let _ = std::fs::remove_dir_all(&dir);
    }
    for (k, v) in result.unwrap_or_else(|e| e).as_object().unwrap() {
        i1[k] = v.clone();
    }
    doc["i1"] = i1;
    doc["secs"] = json!(t0.elapsed().as_secs_f64());
    doc
}

/// The committed corpus: Jolt's examples at the Jolt pin, built by `tools/jolt-examples/generate.sh`.
fn committed_corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests")
}

/// The manifest's entries (name, guest directory, fixture directory or none): CORPUS_MANIFEST's lines, else every
/// entry of the committed corpus in name order.
fn manifest_entries() -> Vec<(String, PathBuf, Option<PathBuf>)> {
    if let Ok(manifest) = std::env::var("CORPUS_MANIFEST") {
        return std::fs::read_to_string(&manifest)
            .expect("manifest")
            .lines()
            .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
            .map(|line| {
                let cols: Vec<&str> = line.split('\t').collect();
                let fx = cols.get(2).copied().unwrap_or("-");
                (cols[0].to_string(), PathBuf::from(cols[1]), (fx != "-").then(|| PathBuf::from(fx)))
            })
            .collect();
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(committed_corpus())
        .expect("tests/fixtures/jolt-guests")
        .map(|e| e.unwrap().path())
        .filter(|d| d.join("program.elf").is_file())
        .collect();
    dirs.sort();
    dirs.into_iter()
        .map(|d| {
            let name = d.file_name().unwrap().to_string_lossy().into_owned();
            let fixture = Some(d.join("fixture")).filter(|f| f.is_dir());
            (name, d, fixture)
        })
        .collect()
}

/// Runs every entry of the manifest into CORPUS_OUT (see the module doc). A panic inside an entry is reported as that
/// entry's `crash` and the run goes on.
#[test]
#[ignore]
fn corpus() {
    let out = std::env::var("CORPUS_OUT").map(PathBuf::from).unwrap_or_else(|_| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("corpus");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("results.jsonl")
    });
    eprintln!("corpus results: {}", out.display());
    let scratch = std::env::var("CORPUS_SCRATCH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(env!("CARGO_TARGET_TMPDIR")).join("corpus"));
    cache_proofs().expect("CORPUS_CACHE_PROOFS");
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).expect("CORPUS_OUT");
    for (name, guest, fixture) in manifest_entries() {
        let name = name.as_str();
        let doc = std::panic::catch_unwind(|| drive(name, &guest, fixture.as_deref(), &scratch, Faults::default())).unwrap_or_else(|e| {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
            json!({"schema": "i1-corpus/v2", "name": name, "i1": {"verdict": "failed", "stage": "crash", "why": msg}})
        });
        writeln!(f, "{doc}").unwrap();
        f.flush().unwrap();
        eprintln!("{name}: {} {} ({:.1}s)", doc["i1"]["verdict"], doc["i1"]["stage"], doc["secs"].as_f64().unwrap_or(0.0));
    }
}

/// The driver refuses what Jolt refuses (here: no ELF at all) with Π1, without running I1's path and without a panic.
#[test]
fn an_entry_jolt_refuses_is_refused_with_pi1() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("corpus").join("no-elf");
    std::fs::create_dir_all(&dir).unwrap();
    let doc = drive("no-elf", &dir, None, &dir, Faults::default());
    assert_eq!(doc["i1"]["verdict"], "refused", "{doc}");
    assert_eq!(doc["i1"]["row"], "Π1", "{doc}");
}

/// CORPUS_CACHE_PROOFS defaults to 0 only when it is not set: a set value that is not a count fails the run instead of
/// turning the cached proofs and their NARG equality off.
#[test]
fn a_cache_proofs_value_that_is_not_a_count_is_an_error() {
    assert_eq!(parse_cache_proofs(None), Ok(0));
    assert_eq!(parse_cache_proofs(Some("2".into())), Ok(2));
    for bad in ["", "two", "-1", " 2"] {
        assert!(parse_cache_proofs(Some(bad.into())).is_err(), "{bad:?}");
    }
}

/// A typed refusal inside an error string of I1's path is read with its row; any other error is a failure.
#[test]
fn errors_are_refusals_only_with_a_row() {
    let r = error("parts", "program key: Refusal { row: \"Π7\", why: \"full-program mode with w_f = 17 > 15\" }".into());
    assert_eq!((r["verdict"].as_str(), r["row"].as_str()), (Some("refused"), Some("Π7")));
    let f = error("prove", "the M Router's claim does not reduce".into());
    assert_eq!((f["verdict"].as_str(), f["stage"].as_str()), (Some("failed"), Some("prove")));
}

// ---- The driver on a small in-tree guest (review F1, F2) ----

const MEM_CONF: &str = r#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
    "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 32768}}"#;

/// A minimal ELF64 RISC-V executable: one `.text` section at `RAM_START`, entry there (as `tests/j4h_corpus.rs`).
fn elf(text: &[u8]) -> Vec<u8> {
    let shstrtab = b"\0.text\0.shstrtab\0".to_vec();
    let mut out = vec![0u8; 64];
    let place = |data: &[u8], out: &mut Vec<u8>| {
        let at = out.len().next_multiple_of(8);
        out.resize(at, 0);
        out.extend(data);
        at as u64
    };
    let (t, sh) = (place(text, &mut out), place(&shstrtab, &mut out));
    let shoff = out.len().next_multiple_of(8) as u64;
    out.resize(shoff as usize, 0);
    type Header = (u32, u32, u64, u64, u64, u64);
    let headers: [Header; 3] = [(0, 0, 0, 0, 0, 0), (1, 1, 6, RAM_START, t, text.len() as u64), (7, 3, 0, 0, sh, shstrtab.len() as u64)];
    for (name, ty, flags, addr, offset, size) in headers {
        for x in [name.to_le_bytes(), ty.to_le_bytes()] {
            out.extend(x);
        }
        for x in [flags, addr, offset, size] {
            out.extend(x.to_le_bytes());
        }
        out.extend([0u8; 8]);
        out.extend(8u64.to_le_bytes());
        out.extend(0u64.to_le_bytes());
    }
    let mut h = b"\x7fELF\x02\x01\x01".to_vec();
    h.resize(16, 0);
    h.extend(2u16.to_le_bytes());
    h.extend(0xf3u16.to_le_bytes());
    h.extend(1u32.to_le_bytes());
    h.extend(RAM_START.to_le_bytes());
    h.extend(0u64.to_le_bytes());
    h.extend(shoff.to_le_bytes());
    h.extend(0u32.to_le_bytes());
    for v in [64u16, 56, 0, 64, 3, 2] {
        h.extend(v.to_le_bytes());
    }
    out[..64].copy_from_slice(&h);
    out
}

/// A guest directory: arithmetic with one MUL (x7 = 40 * 2 + 1 = 81), then the SDK's exit (x7 to the output region,
/// termination = 1, `j .`), as J4h's small-ELF test.
fn small_guest(name: &str) -> PathBuf {
    use binary_jolt::prover::testkit::honest::gen::*;
    let mut c = binary_jolt::jolt_eei::layout::MemConfig::from_program_json(MEM_CONF.as_bytes(), 0).unwrap();
    c.program_size = 0;
    let l = binary_jolt::jolt_eei::layout::Layout::new(&c).unwrap();
    let (out, term) = (l.output_start, l.termination);
    let mut w = vec![i(0x13, 0, 7, 0, 40), i(0x13, 0, 8, 0, 2), r(0x33, 0, 1, 7, 7, 8), i(0x13, 0, 7, 7, 1)];
    w.extend(load_u32(9, out as u32));
    w.extend([s(3, 9, 7, 0), i(0x13, 0, 11, 0, 1), s(3, 9, 11, (term - out) as i32), HALT]);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("corpus").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let text: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join("program.elf"), elf(&text)).unwrap();
    std::fs::write(dir.join("program.json"), MEM_CONF).unwrap();
    dir
}

fn run_small(name: &str, faults: Faults) -> Value {
    let dir = small_guest(name);
    let d = drive(name, &dir, None, &dir.join("keys"), faults);
    assert_eq!(d["j2"]["halted"], true, "{d:#}");
    d
}

/// The driver's stepped J2 ([`j2_run`]) is `Machine::run`: the same fault, as the JSON's `fault` writes it, at a step
/// limit and to the stall; the same steps, stall and J2 digest.
#[test]
fn the_stepped_j2_is_machine_run() {
    let dir = small_guest("small-j2-run");
    let program = Program::read(&dir).unwrap();
    let fixture = Fixture::default();
    for limit in [5u64, 1 << 36] {
        let mut a = program.machine(&fixture).unwrap();
        let ra = a.run(&mut Pure::default(), limit, None).err();
        let mut b = program.machine(&fixture).unwrap();
        let (rb, _) = j2_run(&mut b, limit);
        assert_eq!(ra.as_ref().map(|f| format!("{f:?}")), rb.as_ref().map(|f| format!("{f:?}")), "limit {limit}");
        assert_eq!((a.steps, a.stalled, a.digest), (b.steps, b.stalled, b.digest), "limit {limit}");
    }
    let mut m = program.machine(&fixture).unwrap();
    assert_eq!(j2_run(&mut m, 5).0.map(|f| format!("{f:?}")), Some(format!("{:?}", Fault::Steps { limit: 5 })), "the step limit's fault");
}

/// The small guest proves and verifies under the default backend, with J2's outputs (81) and panic flag.
#[test]
fn a_small_guest_proves_and_verifies() {
    let d = run_small(&format!("small-honest-{}", std::process::id()), Faults::default());
    assert_eq!(d["i1"]["verdict"], "proved", "{d:#}");
    assert_eq!(d["i1"]["outputs_match_j2"], true, "{d:#}");
    println!("verified_guest_sha256={}", d["i1"]["narg_sha256"].as_str().unwrap());
}

/// Separate processes keep the in-memory setup memo out of this comparison.
#[test]
#[ignore = "requires BINARY_JOLT_AKITA_SETUP_DIR from the setup producer"]
fn shared_akita_setup_reproduces_the_fresh_guest_proof() {
    let dir = std::env::var_os("BINARY_JOLT_AKITA_SETUP_DIR").expect("prepared setup directory");
    let proof_digest = |shared: bool| {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "a_small_guest_proves_and_verifies", "--nocapture"]);
        child.env_remove("BINARY_SOURCE_CATALOG_CACHE").env_remove("BINARY_JOLT_AKITA_SETUP_DIR");
        child.env(binary_jolt::pcs::DEFAULT_ENV, "akita");
        if shared {
            child.env("BINARY_JOLT_AKITA_SETUP_DIR", &dir);
        }
        let result = child.output().unwrap();
        let stdout = String::from_utf8(result.stdout).unwrap();
        assert!(result.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&result.stderr));
        let digest = stdout.lines().find_map(|line| line.strip_prefix("verified_guest_sha256=")).unwrap();
        assert_eq!(digest.len(), 64);
        digest.to_owned()
    };
    assert_eq!(proof_digest(false), proof_digest(true));
}

/// Mutant MO: a verified proof whose outputs or panic flag differ from J2's is not proved.
#[test]
fn a_reference_that_differs_is_not_proved() {
    for (what, f) in [("output", Faults { j2_output: true, ..Faults::default() }), ("panic", Faults { j2_panic: true, ..Faults::default() })] {
        let d = run_small(&format!("small-{what}"), f);
        assert_eq!((d["i1"]["verdict"].as_str(), d["i1"]["stage"].as_str()), (Some("failed"), Some("outputs")), "{what}: {d:#}");
        assert_eq!(d["i1"]["outputs_match_j2"], false, "{what}: {d:#}");
    }
}

/// Mutant MV: a proof the verifier rejects (one NARG byte flipped) is not proved.
#[test]
fn a_proof_the_verifier_rejects_is_not_proved() {
    let d = run_small("small-narg", Faults { narg: true, ..Faults::default() });
    assert_eq!((d["i1"]["verdict"].as_str(), d["i1"]["stage"].as_str()), (Some("failed"), Some("verify")), "{d:#}");
}

/// A proof is not proved when J2 did not halt (no reference), even with outputs that match.
#[test]
fn proved_needs_j2_to_halt() {
    let d = run_small("small-j2", Faults { j2_fault: true, ..Faults::default() });
    assert_eq!((d["i1"]["verdict"].as_str(), d["i1"]["stage"].as_str()), (Some("failed"), Some("j2")), "{d:#}");
    assert_eq!(d["i1"]["outputs_match_j2"], true, "{d:#}");
}
