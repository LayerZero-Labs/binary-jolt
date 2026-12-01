//! Kind-1 proofs end to end through J1's seam (`crate::pcs::seam::prove_slots`, `verify_slots`),
//! generic over the backend: the instance (`magnetar/jolt/1` and the 32-byte statement digest, J13.1 item 1), the
//! precommitments in layout order (program, trusted advice; each checked against the key and the statement first),
//! the trace commitment, the frontend ([`super::frontend`]) and one opening per slot (J10.4).
//!
//! Before the transcript, prover and verifier check from their own inputs that the parameter set is admissible
//! (`ProgramKey::check_proof`), that the public input's slots are the parameter set's (`SlotLayout::kind1`, with the
//! backend byte's check S9) and that the PCS key is the key of that layout. The verifier takes C_P from its program
//! key and C_T's encoding from the statement's side, checked against the statement's digest by J4c's
//! [`accept_trusted`].
//!
//! Kind 1 is not admitted ([`super::admitted`]): [`verify`] refuses it; tests use [`verify_unadmitted`].

use super::advice::{accept_trusted, d_u_byte, trusted_digest, AdviceLayout, AdvicePublic};
use super::circuit::CircuitsJ;
use super::params::ProgramMode;
use super::program_slot::{ImageTerm, ProgramPublic};
use super::ram::RamPublic;
use super::slots::{SlotLayout, PROGRAM, TRUSTED};
use super::types::{PublicJ, WitnessJ};
use super::Kind;
use crate::pcs::seam::{alongside, prove_slots, verify_slots, PiopOutput, Sizes};
use crate::pcs::{BitClaim, CarrierSource, Carriers, Pcs, PcsError, PcsKey, PcsResult, Precommitment, Result, SlotId, SlotInput, TRACE};
use std::sync::{Arc, RwLock};
use crate::protocol::jt;
use crate::statement_jolt::{program_key_digest, statement_digest, JoltParameterSet};
use std::borrow::Cow;

/// A kind-1 proof (the NARG string) of `pub_` under backend `B`, whose Jolt-mode byte the parameter set must name (S9).
/// `pre` are the slots committed before the proof (C_P from key generation in committed-program mode, C_T from its
/// provider when the statement carries trusted advice), in any order; each must be the one the program key or the
/// statement binds.
///
/// G, the trace slot's packed bits, is read from `wit.slots.words` and copied: callers that hold G only for the proof
/// move it in with [`prove_owned`] instead.
pub fn prove<B: Pcs>(key: &B::ProverKey, pub_: &PublicJ, wit: &WitnessJ, pre: Vec<Precommitment<B>>) -> Result<Vec<u8>> {
    prove_owned::<B>(key, pub_, wit, wit.slots.words.clone(), pre)
}

/// [`prove`] with G moved in (M3): `g` is the trace slot's packed bits (`Parts::take_g`; `wit.slots.words` is not
/// read). The proof commits G, runs the frontend and Mosaic on it and hands it to the opening owned, so a backend that
/// copies it at the opening (Akita's kernel-order attachment) frees it before its batched proof, and one that kept its
/// own copy at the commit frees it before the opening. The NARG is [`prove`]'s.
///
/// Runs on the prover's rayon pool ([`crate::workers`]: 64 MiB worker stacks).
pub fn prove_owned<B: Pcs>(key: &B::ProverKey, pub_: &PublicJ, wit: &WitnessJ, g: Vec<u128>, pre: Vec<Precommitment<B>>) -> Result<Vec<u8>> {
    crate::workers::install("jolt_mode::e2e::prove_owned", || {
        check_parameters(pub_)?;
        let slots = SlotLayout::kind1::<B>(pub_.key, pub_.params, pub_.statement)?;
        Ok(prove_on::<B>(key, pub_, wit, g, pre, &slots, Honest)?.0)
    })
}

/// The public verifier entry: refuses kind 1 until it is admitted.
pub fn verify<B: Pcs>(key: &B::VerifierKey, pub_: &PublicJ, c_t: Option<&[u8]>, narg: &[u8]) -> Result<()> {
    if !super::admitted() {
        return Err("kind 1 (Jolt mode) is not admitted".into());
    }
    verify_unadmitted::<B>(key, pub_, c_t, narg)
}

/// The kind-1 verifier without the admission check, for tests and the J5 gate. `c_t` is C_T's canonical encoding,
/// given exactly when the statement carries C_T's digest (J13.1 item 2).
/// Runs on the prover's rayon pool ([`crate::workers`]).
pub fn verify_unadmitted<B: Pcs>(key: &B::VerifierKey, pub_: &PublicJ, c_t: Option<&[u8]>, narg: &[u8]) -> Result<()> {
    crate::workers::install("jolt_mode::e2e::verify_unadmitted", || {
        check_parameters(pub_)?;
        let slots = SlotLayout::kind1::<B>(pub_.key, pub_.params, pub_.statement)?;
        verify_on::<B>(key, pub_, c_t, narg, &slots)
    })
}

/// J13.1 item 1: the 32-byte statement digest of J4.3 over the parameter-set identity of J4.1 (kind 1, the parameter
/// set, the circuit manifest, the PCS identity of the key's layout) and the program key digest of J4.2. Prover and
/// verifier compute it from their own inputs.
pub fn instance(pcs: &impl PcsKey, pub_: &PublicJ) -> Result<[u8; 32]> {
    let parameter_set = JoltParameterSet { kind: Kind::Jolt, params: *pub_.params, circuit_manifest: pub_.circuits.manifest, pcs: pcs.identity() };
    let identity = parameter_set.identity()?;
    let program = program_key_digest(pub_.key)?;
    Ok(statement_digest(&identity, &program, pub_.statement))
}

/// The refusals of the program key and the parameter set, before anything is derived from them: the key's own ranges
/// (J14.1), the per-proof ranges against the key (J14.2) and the M block's parameters against the key's operation set
/// (ℓ, ℓ′ and the BitZ profile, J4.1 items 3-5). The slot layout's arithmetic (`SlotLayout::kind1`, `GLayout::kind1`)
/// assumes them, so they come first: a key or parameter set outside them is a typed refusal, never a panic, and never
/// a rejection after the transcript has started.
fn check_parameters(pub_: &PublicJ) -> Result<()> {
    pub_.key.check()?;
    pub_.key.check_proof(pub_.params, pub_.statement)?;
    super::stage::mblock::check(pub_).map_err(|e| format!("the M block's parameters: {e:?}"))?;
    Ok(())
}

/// The refusals before the transcript: the parameter set is admissible ([`check_parameters`]), the public input's
/// derived parts are the key's, the parameter set's and the statement's ([`check_derived`]), its slots are the parameter
/// set's (`slots`, from the key, the parameters and the statement) and the PCS key is the key of that layout.
fn check_before_transcript(pcs: &impl PcsKey, pub_: &PublicJ, slots: &SlotLayout) -> Result<()> {
    check_parameters(pub_)?;
    check_derived(pub_)?;
    if pub_.slots != slots {
        return Err("the public input's slots are not the parameter set's".into());
    }
    if pcs.layout() != slots.pcs {
        return Err("the PCS key is not the key of the parameter set's layout".into());
    }
    Ok(())
}

/// The parts of the public input that are functions of the program key, the parameter set and the statement (J4:
/// "every field is computed by the verifier from its program key, its parameter set and the statement, never from
/// the proof"), checked against their canonical derivation before the transcript, so that the relation the stages
/// check is the one the statement digest names: the RAM window (L in [L_lo(Π), L_hi(Π)], J14 S2), the masks for the
/// statement's panic bit, the output block of its outputs and the input term of its inputs (J6); the advice terms of
/// its d_U and C_T presence (J7); the image term's block (J9.5) and, in committed mode, the whole program part; in full
/// mode a table whose header (w_f, J_G, R_pool, P) is the key's (J9.3: P is recomputed from the table), in committed
/// mode no table; and the circuit manifest of (n, L, w_pc, P) (J4.1 item 6).
///
/// Not covered (the caller's obligation, J9.3): in full mode the table's rows and Img′ are bound to the key's image
/// digest only through the ELF they are built from (`keygen::program_key`), which `PublicJ` does not carry.
fn check_derived(pub_: &PublicJ) -> Result<()> {
    let (key, params, statement) = (pub_.key, pub_.params, pub_.statement);
    // The key's own ranges first (w_f, the mode's fields, the advice capacities): the derivations below index by them.
    key.check()?;
    let refuse = |what: &str| -> Result<()> { Err(format!("the public input's {what} is not the one the key, the parameter set and the statement give").into()) };
    let layout = crate::jolt_eei::layout::Layout::new(&key.config)?;
    if *pub_.ram != RamPublic::new(&layout, (key.text_start, key.text_end), params.l_ram, statement)? {
        return refuse("RAM part (window, masks, output block or input term)");
    }
    let advice = AdvicePublic::new(&key.config, params.l_ram, d_u_byte(statement.d_u), statement.trusted_advice.is_some())
        .map_err(|e| e.to_string())?;
    if *pub_.advice != advice {
        return refuse("advice part");
    }
    let n_image = key.config.program_size.div_ceil(8);
    let ram_w = (super::RAM_START - layout.io_start()) / 8;
    match key.mode {
        ProgramMode::Full => {
            let Some(table) = pub_.table else { return refuse("table (none in full-program mode)") };
            if (table.w_f, table.j_g, table.r_pool, table.ops) != (key.w_f, key.j_g, key.r_pool, key.ops) || table.rows().len() != 1usize << key.w_f {
                return refuse("table header (w_f, J_G, R_pool, P)");
            }
            let program = pub_.program;
            let image = ImageTerm::new(n_image, ram_w, params.l_ram, false)?;
            if program.image != image || program.w_f != key.w_f || program.img.as_ref().map(Vec::len) != Some(1usize << image.m) {
                return refuse("program part (image block)");
            }
        }
        ProgramMode::Committed => {
            if pub_.table.is_some() {
                return refuse("table (committed-program mode has none)");
            }
            if *pub_.program != ProgramPublic::committed(n_image, ram_w, params.l_ram, key.w_f)? {
                return refuse("program part");
            }
        }
    }
    let circuits = CircuitsJ::new(params.n, params.l_ram, key.w_f + 1, key.ops)?;
    if pub_.circuits.manifest != circuits.manifest
        || pub_.circuits.cpu.manifest_digest != circuits.cpu.manifest_digest
        || pub_.circuits.m.manifest_digest != circuits.m.manifest_digest
    {
        return refuse("circuit manifest");
    }
    // The digests do not cover the rows a caller's `Circuit` holds, nor the n the M circuit's row m.tau_zero is
    // specialized to (`Circuit::m_table_for(n, ops)`; security review E, E-13): compare the rows themselves.
    let same = |a: &crate::circuit::Circuit, b: &crate::circuit::Circuit| {
        (a.z_bits, a.const_z) == (b.z_bits, b.const_z) && a.f2 == b.f2 && a.f128 == b.f128
    };
    if !same(&pub_.circuits.cpu, &circuits.cpu) || !same(&pub_.circuits.m, &circuits.m) {
        return refuse("circuit rows");
    }
    Ok(())
}

/// The prover's check of its precommitments (J13.1 item 2): C_P's encoding is the program key's, C_T's digest under
/// the parameter set's backend byte is the statement's. That they cover the layout's other slots is the seam's check.
fn check_precommitments<B: Pcs>(pub_: &PublicJ, pre: &[Precommitment<B>]) -> Result<()> {
    for p in pre {
        let encoding = B::encode(&p.commitment)?;
        let bound = match p.slot {
            PROGRAM => pub_.key.program_commitment.as_deref() == Some(&encoding[..]),
            TRUSTED => pub_.statement.trusted_advice == Some(trusted_digest(pub_.params.backend as u8, &encoding)),
            _ => false,
        };
        if !bound {
            return Err(format!("slot {}'s precommitment is not the one the program key or the statement binds", p.slot.0).into());
        }
    }
    Ok(())
}

/// The verifier's precommitments, from its own inputs (J13.1 item 2): C_P from the program key (committed-program
/// mode), C_T from `c_t` once its digest is the statement's ([`accept_trusted`]); each decoded as its slot of the
/// layout.
fn precommitments<B: Pcs>(key: &B::VerifierKey, pub_: &PublicJ, c_t: Option<&[u8]>) -> Result<Vec<(SlotId, B::Commitment)>> {
    let mut pre = Vec::new();
    if pub_.slots.pcs.slot(PROGRAM).is_some() {
        let c_p = pub_.key.program_commitment.as_deref().ok_or("a program slot without C_P in the program key")?;
        pre.push((PROGRAM, B::decode(key, PROGRAM, c_p)?));
    }
    let advice = AdviceLayout::from_config(&pub_.key.config, pub_.params.l_ram)?;
    let trusted = accept_trusted::<B>(key, &advice, pub_.params.backend as u8, pub_.statement.trusted_advice.as_ref(), c_t)?;
    pre.extend(trusted.map(|c| (TRUSTED, c)));
    Ok(pre)
}

/// The trace slot's carriers at its committed size: G's packed words, zero above them (J10.4, J10.5), in place.
fn trace_carriers(mut words: Vec<u128>, slots: &SlotLayout) -> Result<Vec<u128>> {
    let log = slots.pcs.slot(TRACE).ok_or("a layout without the trace slot")?.log_carriers;
    let len = 1usize << log;
    match words.len() {
        n if n <= len => {
            words.resize(len, 0);
            Ok(words)
        }
        n => Err(format!("G's {n} words exceed the trace slot's 2^{log} carriers").into()),
    }
}

/// G as the seam commits it, shared with the PIOP, which releases it after Mosaic: the seam reads it by range for the
/// commitment, the PIOP reads it for Mosaic, and then G alone owns the words and goes to the opening (M3).
struct SharedTrace(RwLock<Option<Arc<Vec<u128>>>>, usize);

impl SharedTrace {
    fn new(words: &Arc<Vec<u128>>) -> Self {
        SharedTrace(RwLock::new(Some(words.clone())), words.len())
    }

    /// Drop this source's share of G (after its commitment).
    fn release(&self) {
        if let Ok(mut words) = self.0.write() {
            words.take();
        }
    }
}

/// G for the opening, owned (M3): the source's share released, then the proof's unwrapped, so G moves without a copy.
/// A share still held elsewhere would make it a copy, a memory regression and not a wrong proof: a debug build refuses
/// it, a timed run notes it (`m3.g_copied`), and a test build counts it ([`g_copies`]).
fn owned_g(source: &SharedTrace, g: Arc<Vec<u128>>) -> Vec<u128> {
    source.release();
    Arc::try_unwrap(g).unwrap_or_else(|shared| {
        debug_assert!(false, "G still shared at the opening: copied instead of moved");
        crate::timing::note(|| format!("m3.g_copied words={}", shared.len()));
        #[cfg(test)]
        G_COPIES.with(|count| count.set(count.get() + 1));
        shared.as_ref().clone()
    })
}

#[cfg(test)]
thread_local! {
    static G_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test-only: the copies [`owned_g`] made on this thread (none, when the proof owns G alone).
#[cfg(test)]
fn g_copies() -> usize {
    G_COPIES.with(|count| count.get())
}

impl CarrierSource for SharedTrace {
    fn len(&self) -> usize {
        self.1
    }

    fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
        let words = self.0.read().map_err(|_| PcsError::Witness("the trace source is poisoned".into()))?;
        let words = words.as_ref().ok_or_else(|| PcsError::Witness("the trace source was released".into()))?;
        let range = first.checked_add(out.len()).and_then(|end| words.get(first..end));
        out.copy_from_slice(range.ok_or_else(|| PcsError::Witness("carrier range out of bounds".into()))?);
        Ok(())
    }
}

/// What the prover commits and opens: the honest trace and claims ([`Honest`]), or a forgery in the negative tests.
trait Opening {
    /// The trace carriers to commit, given the honest ones.
    fn commit<'w>(&self, honest: Cow<'w, [u128]>) -> Cow<'w, [u128]>;
    /// The claims to open, given the frontend's.
    fn open(&self, claims: Vec<BitClaim>) -> Vec<BitClaim>;
}

struct Honest;

impl Opening for Honest {
    fn commit<'w>(&self, honest: Cow<'w, [u128]>) -> Cow<'w, [u128]> {
        honest
    }
    fn open(&self, claims: Vec<BitClaim>) -> Vec<BitClaim> {
        claims
    }
}

/// The prover on the parameter set's slots: the refusals before the transcript, the instance, then J1's seam with
/// the kind-1 frontend as its PIOP: the precommitments absorbed in layout order, the trace committed (the first NARG
/// message), the frontend's stages and per-slot Mosaics, one opening per slot. Returns the NARG and its parts' sizes.
fn prove_on<B: Pcs>(
    key: &B::ProverKey,
    pub_: &PublicJ,
    wit: &WitnessJ,
    g: Vec<u128>,
    pre: Vec<Precommitment<B>>,
    slots: &SlotLayout,
    opening: impl Opening,
) -> Result<(Vec<u8>, Sizes)> {
    check_before_transcript(key, pub_, slots)?;
    check_precommitments(pub_, &pre)?;
    // The backend's own check of each precommitment (its encoding under the key, its prover data's OOD sample and
    // tree), before the transcript starts.
    for p in &pre {
        B::check_precommitment(key, p)?;
    }
    // The whole proof's scope (`crate::measure`): its peak covers every phase; the NARG starts empty.
    let total = crate::measure::scope("prove", Some(0));
    let ch = jt::jolt_prover(&instance(key, pub_)?);
    let g = trace_carriers(g, slots)?;
    // A forgery's other carriers (tests); the honest prover commits G itself.
    let other: Option<Vec<u128>> = match opening.commit(Cow::Borrowed(&g)) {
        Cow::Borrowed(words) if std::ptr::eq(words, g.as_slice()) => None,
        forged => Some(forged.into_owned()),
    };
    let g = Arc::new(g);
    let source = SharedTrace::new(&g);
    let input = match &other {
        None => SlotInput::new(TRACE, Carriers::Ranged(&source)),
        Some(words) => SlotInput::new(TRACE, Carriers::Borrowed(words.as_slice())),
    };
    let (narg, sizes, _) = prove_slots::<B>(key, ch, vec![input], pre, |p, preparations| {
        let fail = |e| format!("kind-1 frontend prove: {e:?}");
        let pool = super::frontend::prove_before_mosaic(p, pub_, wit).map_err(fail)?;
        // Mosaic and the per-slot Mosaics, while the backends prepare their openings (as the kind-0 seam does).
        let m = crate::measure::scope("frontend.mosaic", Some(p.narg().len()));
        let claims = alongside(preparations, || super::stage::mosaic::prove_with_g(p, pub_, wit, &g, pool)).map_err(fail)?;
        m.end(Some(p.narg().len()));
        // G to the opening: owned, or the forgery's carriers.
        let trace = match &other {
            None => Carriers::Owned(owned_g(&source, g)),
            Some(words) => Carriers::Borrowed(words.as_slice()),
        };
        Ok(PiopOutput { claims: opening.open(claims), carriers: piop_carriers(trace, wit, slots) })
    })?;
    total.end(Some(narg.len()));
    Ok((narg, sizes))
}

/// The carriers the PIOP still holds, for the backends that read them again at the opening (`Pcs::wants_carriers`):
/// the trace's, and each precommitted slot's from the witness (`SlotWitness::{program, trusted}`, at its committed
/// size). A backend that kept its own copy at commit time (Akita) ignores them; one that did not (flock) needs them.
fn piop_carriers<'a>(trace: Carriers<'a>, wit: &'a WitnessJ, slots: &SlotLayout) -> Vec<(SlotId, Carriers<'a>)> {
    let precommitted = [(PROGRAM, wit.slots.program.as_deref()), (TRUSTED, wit.slots.trusted.as_deref())];
    let held = precommitted.into_iter().filter_map(|(id, words)| Some((id, Carriers::Borrowed(words?))).filter(|_| slots.pcs.slot(id).is_some()));
    std::iter::once((TRACE, trace)).chain(held).collect()
}

/// The verifier on the parameter set's slots: the refusals before the transcript, its precommitments, the instance,
/// then J1's seam with the kind-1 frontend's verifier; the backend's verifier consumes the NARG with exact EOF.
fn verify_on<B: Pcs>(key: &B::VerifierKey, pub_: &PublicJ, c_t: Option<&[u8]>, narg: &[u8], slots: &SlotLayout) -> Result<()> {
    check_before_transcript(key, pub_, slots)?;
    // The verifier checks the circuits it instantiates itself, never the caller's rows: `check_derived` compares
    // only the manifest digests, which the caller's `Circuit` rows need not match.
    let circuits = CircuitsJ::new(pub_.params.n, pub_.params.l_ram, pub_.key.w_f + 1, pub_.key.ops)?;
    let pub_ = &PublicJ { circuits: &circuits, ..*pub_ };
    let pre = precommitments::<B>(key, pub_, c_t)?;
    let ch = jt::jolt_verifier(&instance(key, pub_)?, narg);
    verify_slots::<B>(key, ch, pre, |v| Ok(super::frontend::verify(v, pub_).map_err(|e| format!("kind-1 frontend verify: {e:?}"))?))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_eei::layout::MemConfig;
    use crate::jolt_eei::Fixture;
    use crate::pcs::{KeyEnv, Layout, Lifetime, Role, SlotSpec};
    use crate::statement_jolt::JoltStatement;
    use crate::jolt_mode::advice::{d_u_byte, trusted_slot_spec, AdvicePublic, TrustedAdvice};
    use crate::jolt_mode::circuit::CircuitsJ;
    use crate::jolt_mode::assemble::parts_from_elf;
    use crate::jolt_mode::params::{Backend, ProgramKey, ProofParams};
    use crate::jolt_mode::slots::{committed_log, precommit};
    use crate::jolt_mode::templates::TemplateProvider;
    use crate::jolt_mode::ram::RamPublic;
    use crate::jolt_mode::testkit::Parts;
    use std::path::PathBuf;
    use std::time::Instant;

    /// The external guest program `<name>` (with `BINARY_JOLT_EXTERNAL_GUESTS`): the ELF, its `MemoryConfig` and the fixture; `None`
    /// (the test skips) without the variable.
    fn example(name: &str) -> Option<(Vec<u8>, MemConfig, Fixture)> {
        let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
            eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipping the I1 end-to-end tests");
            return None;
        };
        let dir = std::path::Path::new(&examples).join(name);
        let elf = std::fs::read(dir.join("program.elf")).unwrap();
        let json = std::fs::read(dir.join("program.json")).unwrap();
        let image = crate::jolt_eei::image::Image::parse(&elf).unwrap();
        let config = MemConfig::from_program_json(&json, image.program_size()).unwrap();
        Some((elf, config, Fixture::read(&dir).unwrap()))
    }

    /// Every template provider (J4d's, then J4g's), as key generation uses them.
    fn providers() -> Vec<&'static dyn TemplateProvider> {
        use crate::jolt_mode::templates::{atomic::Atomics, system::System, traps::Traps};
        let mut all = crate::jolt_mode::testkit::honest::gen::providers();
        all.extend([&System as &dyn TemplateProvider, &Traps, &Atomics]);
        all
    }

    /// The backend's name in the evidence log (its type, without the crate's module path).
    fn name<B: Pcs>() -> String {
        std::any::type_name::<B>().replace("binary_jolt::pcs::", "")
    }

    fn scratch<B: Pcs>(what: &str) -> PathBuf {
        let tag: String = name::<B>().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
        std::env::temp_dir().join(format!("binary-jolt-i1-e2e-{tag}-{what}-{}", std::process::id()))
    }

    /// Backend `B`'s prover and verifier keys of `layout`.
    fn keys<B: Pcs>(layout: &Layout, env: &KeyEnv) -> (B::ProverKey, B::VerifierKey) {
        let params = B::params(layout).unwrap();
        (B::prover_key(&params, env).unwrap(), B::verifier_key(&params, env).unwrap())
    }

    /// C_T of `trusted` under `B`: J4m's slot-local precommitment of T's carriers at J10.5's committed size, with its
    /// encoding and the carriers.
    fn commit_trusted<B: Pcs>(config: &MemConfig, trusted: &[u8], env: &KeyEnv) -> (Precommitment<B>, Vec<u8>, Vec<u128>) {
        let t = TrustedAdvice::new(trusted, config.max_trusted_advice_size).unwrap();
        let log = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, t.n_t()).unwrap();
        let carriers = t.carriers(log).unwrap();
        let (pre, encoding) = precommit::<B>(&trusted_slot_spec(log), &carriers, env).unwrap();
        (pre, encoding, carriers)
    }

    /// Makes `parts` the parts of the same run with trusted advice `trusted` committed as C_T (`encoding`, `carriers`):
    /// the statement carries C_T's digest under the parameter set's backend byte, the advice part has its trusted
    /// term, the slots the trusted slot (before the trace) and the witness T's carriers. The run is the same: its
    /// fixture already held `trusted` in the trusted region.
    fn add_trusted_advice<B: Pcs>(parts: &mut Parts, trusted: &[u8], encoding: &[u8], carriers: Vec<u128>) {
        parts.statement.trusted_advice = Some(trusted_digest(parts.params.backend as u8, encoding));
        let d_u = d_u_byte(parts.statement.d_u);
        parts.advice = AdvicePublic::new(&parts.key.config, parts.params.l_ram, d_u, true).unwrap();
        parts.advice_w.trusted = trusted.to_vec();
        parts.slots = SlotLayout::kind1::<B>(&parts.key, &parts.params, &parts.statement).unwrap();
        parts.slots_w.trusted = Some(carriers);
    }

    /// The forged openings of the negative tests: a commitment to another trace (one bit of G flipped), or the
    /// opening of a claim at another point (its first carrier coordinate, point[7], moved). Neither a prover's false
    /// claim *value* nor a moved bit coordinate (point[..7]) is a forgery at this level: the opening carries neither
    /// (flock's opens at point[6..] and its verifier weights the bit coordinates itself), and the verifier checks its
    /// own claim.
    enum Forged {
        OtherTrace,
        OtherPoint(usize),
    }

    impl Opening for Forged {
        fn commit<'w>(&self, honest: Cow<'w, [u128]>) -> Cow<'w, [u128]> {
            match self {
                Forged::OtherTrace => {
                    let mut words = honest.into_owned();
                    words[0] ^= 1;
                    Cow::Owned(words)
                }
                Forged::OtherPoint(_) => honest,
            }
        }
        fn open(&self, mut claims: Vec<BitClaim>) -> Vec<BitClaim> {
            if let Forged::OtherPoint(i) = *self {
                claims[i].point[7] += crate::protocol::K::from_raw(1);
            }
            claims
        }
    }

    /// The honest proof of `public` under `B` through the public entries ([`prove`], [`verify_unadmitted`]), timed,
    /// then once more through [`prove_on`] for the sizes of the NARG's parts (commitment, frontend, opening), which the
    /// byte flips aim at; both verify. Returns the second NARG and its sizes.
    fn honest<B: Pcs>(
        keys: &(B::ProverKey, B::VerifierKey),
        parts: &Parts,
        pre: impl Fn() -> Vec<Precommitment<B>>,
        c_t: Option<&[u8]>,
        what: &str,
    ) -> (Vec<u8>, Sizes) {
        let (pk, vk) = keys;
        let (public, witness) = (parts.public(), parts.witness());
        let t = Instant::now();
        let narg = prove::<B>(pk, &public, &witness, pre()).unwrap();
        let prove_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        verify_unadmitted::<B>(vk, &public, c_t, &narg).expect("the honest proof verifies");
        let verify_s = t.elapsed().as_secs_f64();
        let (again, sizes) = prove_on::<B>(pk, &public, &witness, witness.slots.words.clone(), pre(), &parts.slots, Honest).unwrap();
        verify_unadmitted::<B>(vk, &public, c_t, &again).expect("the honest proof verifies");
        eprintln!(
            "I1 {}: {what}: PROVED AND VERIFIED, NARG {} bytes (commitment {}, frontend {}, opening {}); prove {prove_s:.2} s, verify {verify_s:.2} s",
            name::<B>(),
            again.len(),
            sizes.commitment,
            sizes.frontend,
            sizes.opening
        );
        (again, sizes)
    }

    /// The byte-level forgeries of an honest NARG: a byte more or less (exact EOF), and a flipped byte at each end of
    /// the commitment, of the frontend and of the opening, and in the opening's middle.
    fn flips_rejected(narg: &[u8], sizes: &Sizes, verify: impl Fn(&[u8]) -> Result<()>) {
        rejected("a trailing byte", verify(&[narg, &[0]].concat()));
        rejected("a truncated NARG", verify(&narg[..narg.len() - 1]));
        let (c, f) = (sizes.commitment, sizes.commitment + sizes.frontend);
        for (part, at) in [("commitment", 0), ("commitment", c - 1), ("frontend", c), ("frontend", f - 1), ("opening", f), ("opening", (f + narg.len()) / 2), ("opening", narg.len() - 1)] {
            let mut bad = narg.to_vec();
            bad[at] ^= 1;
            rejected(&format!("a flipped {part} byte at {at}"), verify(&bad));
        }
    }

    /// I1-13 on the external guest program `fibonacci` (full mode, the trace slot alone) under `B`: the instance, the trace commitment,
    /// the kind-1 frontend and the opening through J1's seam; the honest NARG verifies with exact EOF. Rejected: a NARG
    /// with a byte more or less, a flipped byte in each part, an opening of a commitment to another trace or at another
    /// point (refused by the prover, or rejected by the verifier), another proof's opening spliced in (always the
    /// verifier's), another statement, program key, circuit manifest, L or ℓ (the instance binds them all). Refused
    /// before the transcript, each by its own check: n below N_MIN (S1), a precommitment or a C_T the parameter set has
    /// no slot for, slots or a PCS key of another layout, a parameter set that names another backend byte (S9), and
    /// kind 1 before admission.
    fn fibonacci_trace_slot<B: Pcs>() {
        let Some((elf, config, fixture)) = example("fibonacci") else { return };
        let backend = Backend::of(B::ID).expect("a backend with a Jolt-mode byte");
        let dir = scratch::<B>("trace");
        let env = KeyEnv { scratch: &dir };
        let (parts, h) = parts_from_elf::<B>(&elf, config, &fixture, &providers()).unwrap();
        eprintln!("I1 {}: fibonacci n = {}, L = {}, ℓ = {}, slots {:?}", name::<B>(), h.n, h.l_ram, h.l, parts.slots.pcs.slots());
        let pair = keys::<B>(&parts.slots.pcs, &env);
        let (narg, sizes) = honest::<B>(&pair, &parts, Vec::new, None, "the trace slot");
        let (pk, vk) = &pair;
        let (public, witness) = (parts.public(), parts.witness());

        flips_rejected(&narg, &sizes, |bad| verify_unadmitted::<B>(vk, &public, None, bad));
        for (what, forged) in [("an opening of a commitment to another trace", Forged::OtherTrace), ("an opening at another point", Forged::OtherPoint(0))] {
            let proved = prove_on::<B>(pk, &public, &witness, witness.slots.words.clone(), Vec::new(), &parts.slots, forged);
            forgery_rejected(what, proved, |bad| verify_unadmitted::<B>(vk, &public, None, bad));
        }
        // A splice that reaches the verifier under every backend: this proof's commitment and frontend, then the
        // opening of a second honest proof of the same parameter set (fibonacci on another input: the same n, L, ℓ).
        let other_fixture = Fixture { input: other_fibonacci_input(&fixture.input), ..fixture.clone() };
        let (other_parts, _) = parts_from_elf::<B>(&elf, config, &other_fixture, &providers()).unwrap();
        assert_eq!((other_parts.params, &other_parts.slots), (parts.params, &parts.slots), "the same parameter set");
        assert_ne!(other_parts.statement, parts.statement, "another statement");
        let (other_public, other_witness) = (other_parts.public(), other_parts.witness());
        let (other_narg, other_sizes) = prove_on::<B>(pk, &other_public, &other_witness, other_witness.slots.words.clone(), Vec::new(), &other_parts.slots, Honest).unwrap();
        verify_unadmitted::<B>(vk, &other_public, None, &other_narg).expect("the second honest proof verifies");
        let spliced = splice(&narg, &sizes, &other_narg, &other_sizes);
        rejected("another proof's opening spliced after this proof's commitment and frontend", verify_unadmitted::<B>(vk, &public, None, &spliced));

        // The instance binds the statement and the program key: another one rejects the same NARG.
        let mut outputs = parts.statement.outputs.clone();
        outputs[0] ^= 1;
        let other_statement = JoltStatement { outputs, ..parts.statement.clone() };
        rejected("another statement (an output byte)", verify_unadmitted::<B>(vk, &PublicJ { statement: &other_statement, ..parts.public() }, None, &narg));
        let other_key = ProgramKey { n_max: parts.key.n_max - 1, ..parts.key.clone() };
        assert!(other_key.n_max as usize >= h.n, "fibonacci's n_max leaves room for another key");
        rejected("another program key (n_max - 1)", verify_unadmitted::<B>(vk, &PublicJ { key: &other_key, ..parts.public() }, None, &narg));
        // ... and the parameter set: another circuit manifest, another L or ℓ within the key's range.
        let mut other_circuits = CircuitsJ::new(parts.params.n, parts.params.l_ram, parts.table.w_pc(), parts.table.ops).unwrap();
        other_circuits.manifest[0] ^= 1;
        rejected("another circuit manifest", verify_unadmitted::<B>(vk, &PublicJ { circuits: &other_circuits, ..parts.public() }, None, &narg));
        let other_l_ram = ProofParams { l_ram: parts.params.l_ram + 1, ..parts.params };
        rejected("another L (L + 1)", verify_unadmitted::<B>(vk, &PublicJ { params: &other_l_ram, ..parts.public() }, None, &narg));
        let other_l = ProofParams { l: parts.params.l + 1, ..parts.params };
        rejected("another ℓ (ℓ + 1)", verify_unadmitted::<B>(vk, &PublicJ { params: &other_l, ..parts.public() }, None, &narg));
        // An S row refused before the transcript by the parameter set's own check: n below N_MIN (S1).
        let small = ProofParams { n: crate::pcs::N_MIN - 1, ..parts.params };
        refused("n below N_MIN", verify_unadmitted::<B>(vk, &PublicJ { params: &small, ..parts.public() }, None, &narg), "(S1)");

        // Precommitments the parameter set has no slot for: refused before the transcript, on both sides.
        let log = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, 6).unwrap();
        let (stray, encoding) = precommit::<B>(&trusted_slot_spec(log), &vec![7u128; 1 << log], &env).unwrap();
        refused("a precommitment without a slot (prover)", prove::<B>(pk, &public, &witness, vec![stray]).map(|_| ()), NOT_BOUND);
        refused("a C_T on a statement without one", verify_unadmitted::<B>(vk, &public, Some(&encoding), &narg), "C_T's presence");

        // Slots or a PCS key of another layout (the trace one carrier variable larger).
        let trace = *parts.slots.pcs.slot(TRACE).unwrap();
        let larger = Layout::new(vec![SlotSpec { log_carriers: trace.log_carriers + 1, ..trace }]).unwrap();
        let larger_slots = SlotLayout { pcs: larger.clone(), ..parts.slots.clone() };
        refused("slots of another layout", verify_unadmitted::<B>(vk, &PublicJ { slots: &larger_slots, ..parts.public() }, None, &narg), OTHER_SLOTS);
        let (_, larger_vk) = keys::<B>(&larger, &env);
        refused("a PCS key of another layout", verify_unadmitted::<B>(&larger_vk, &public, None, &narg), OTHER_KEY);

        // A parameter set that names another backend byte (S9), and kind 1 before admission.
        let other_byte = if backend == Backend::Akita { Backend::Whir } else { Backend::Akita };
        let other_params = ProofParams { backend: other_byte, ..parts.params };
        let other = PublicJ { params: &other_params, ..parts.public() };
        refused("another backend byte (prove)", prove::<B>(pk, &other, &witness, Vec::new()).map(|_| ()), "(S9)");
        refused("another backend byte (verify)", verify_unadmitted::<B>(vk, &other, None, &narg), "(S9)");
        refused("kind 1 before admission", super::verify::<B>(vk, &public, None, &narg), "not admitted");
        // G5 M2: a proof that owns the witness frees the CPU planes and the trace columns after their last stages;
        // the NARG is the same bytes, and the columns and planes are gone afterwards.
        parts.cpu.allow_release();
        let released = prove::<B>(pk, &public, &witness, Vec::new()).unwrap();
        assert_eq!(released, narg, "releasing the CPU witness changes no proof byte");
        assert!(parts.cpu.trace.ports.read().is_empty() && parts.cpu.trace.inc_ram.read().is_empty() && parts.cpu.trace.fetch.read().is_empty());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| parts.cpu.planes().words)).is_err(), "the planes are released");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// I1-13 with a precommitment, under `B`: `fibonacci` run with 24 bytes of trusted advice it does not read, C_T
    /// committed before the proof (the statement carries its digest), so the layout is [trusted advice, trace]: the
    /// seam absorbs C_T, commits the trace, runs the frontend (the trusted term in RAM's M0 and the per-slot Mosaic)
    /// and opens both slots in layout order. Rejected: a trailing byte, the openings of a proof with another C_T spliced
    /// in (by the verifier), an opening at another point on the trusted slot, C_T opened on other carriers. Refused before the transcript: no C_T or another C_T at the verifier,
    /// another C_T, none, or C_T as the program slot at the prover, and the slots in another order (with the parameter
    /// set's PCS key, or with a key of that order when `B` has one).
    fn fibonacci_with_trusted_advice<B: Pcs>() {
        let Some((elf, config, mut fixture)) = example("fibonacci") else { return };
        let trusted: Vec<u8> = (1..=24).collect();
        fixture.trusted_advice = trusted.clone();
        let dir = scratch::<B>("trusted");
        let env = KeyEnv { scratch: &dir };
        let (mut parts, _) = parts_from_elf::<B>(&elf, config, &fixture, &providers()).unwrap();
        let (_, encoding, carriers) = commit_trusted::<B>(&config, &trusted, &env);
        add_trusted_advice::<B>(&mut parts, &trusted, &encoding, carriers);
        let ids: Vec<SlotId> = parts.slots.pcs.slots().iter().map(|s| s.id).collect();
        assert_eq!(ids, [TRUSTED, TRACE], "J10.1: trusted advice, then the trace");
        eprintln!("I1 {}: fibonacci with trusted advice, slots {:?}", name::<B>(), parts.slots.pcs.slots());
        let pair = keys::<B>(&parts.slots.pcs, &env);
        let c_t = || vec![commit_trusted::<B>(&config, &trusted, &env).0];
        let (narg, sizes) = honest::<B>(&pair, &parts, c_t, Some(&encoding), "with C_T [trusted advice, trace]");
        let (pk, vk) = &pair;
        let (public, witness) = (parts.public(), parts.witness());

        // The verifier's C_T: none, or another one.
        let other_trusted: Vec<u8> = (2..=25).collect();
        let (other_c_t, other_encoding, _) = commit_trusted::<B>(&config, &other_trusted, &env);
        refused("no C_T at the verifier", verify_unadmitted::<B>(vk, &public, None, &narg), "C_T's presence");
        refused("another C_T at the verifier", verify_unadmitted::<B>(vk, &public, Some(&other_encoding), &narg), "C_T's digest");
        rejected("a trailing byte (with C_T)", verify_unadmitted::<B>(vk, &public, Some(&encoding), &[narg.as_slice(), &[0]].concat()));
        // The prover's precommitments: another C_T, none, or C_T as the program slot.
        refused("another C_T at the prover", prove::<B>(pk, &public, &witness, vec![other_c_t]).map(|_| ()), NOT_BOUND);
        refused("no C_T at the prover", prove::<B>(pk, &public, &witness, Vec::new()).map(|_| ()), "the precommitments are not");
        let as_program = Precommitment { slot: PROGRAM, ..c_t().remove(0) };
        refused("C_T as the program slot", prove::<B>(pk, &public, &witness, vec![as_program]).map(|_| ()), NOT_BOUND);
        // The slots in another order (the trace first): refused before the transcript.
        let swapped = Layout::new(parts.slots.pcs.slots().iter().rev().copied().collect()).unwrap();
        let swapped_slots = SlotLayout { pcs: swapped.clone(), ..parts.slots.clone() };
        let other = PublicJ { slots: &swapped_slots, ..parts.public() };
        refused("the slots in another order", verify_unadmitted::<B>(vk, &other, Some(&encoding), &narg), OTHER_SLOTS);
        match B::params(&swapped) {
            Ok(_) => {
                let (_, swapped_vk) = keys::<B>(&swapped, &env);
                refused("a PCS key with the slots in another order", verify_unadmitted::<B>(&swapped_vk, &public, Some(&encoding), &narg), OTHER_KEY);
            }
            Err(e) => eprintln!("I1 refused a PCS key with the slots in another order: the backend has no key for it ({e})"),
        }
        // A splice that reaches the verifier: this proof's commitment and frontend, then the openings of a second honest
        // proof whose C_T commits another trusted string (the same parameter set and layout).
        let other_fixture = Fixture { trusted_advice: other_trusted.clone(), ..fixture.clone() };
        let (mut other_parts, _) = parts_from_elf::<B>(&elf, config, &other_fixture, &providers()).unwrap();
        let (_, other_encoding, other_carriers) = commit_trusted::<B>(&config, &other_trusted, &env);
        add_trusted_advice::<B>(&mut other_parts, &other_trusted, &other_encoding, other_carriers);
        assert_eq!(other_parts.slots, parts.slots, "the same layout");
        let other_c_t = || vec![commit_trusted::<B>(&config, &other_trusted, &env).0];
        let (other_public, other_witness) = (other_parts.public(), other_parts.witness());
        let (other_narg, other_sizes) = prove_on::<B>(pk, &other_public, &other_witness, other_witness.slots.words.clone(), other_c_t(), &other_parts.slots, Honest).unwrap();
        verify_unadmitted::<B>(vk, &other_public, Some(&other_encoding), &other_narg).expect("the second honest proof verifies");
        let spliced = splice(&narg, &sizes, &other_narg, &other_sizes);
        rejected("the openings of a proof with another C_T, spliced", verify_unadmitted::<B>(vk, &public, Some(&encoding), &spliced));
        // Forged openings of the trusted slot: at another point, or on other carriers.
        let proved = prove_on::<B>(pk, &public, &witness, witness.slots.words.clone(), c_t(), &parts.slots, Forged::OtherPoint(0));
        forgery_rejected("an opening at another point on the trusted slot", proved, |bad| verify_unadmitted::<B>(vk, &public, Some(&encoding), bad));
        let other_data = commit_trusted::<B>(&config, &other_trusted, &env).0.data;
        let proved = prove_on::<B>(pk, &public, &witness, witness.slots.words.clone(), vec![Precommitment { data: other_data, ..c_t().remove(0) }], &parts.slots, Honest);
        forgery_rejected("C_T opened on other carriers", proved, |bad| verify_unadmitted::<B>(vk, &public, Some(&encoding), bad));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Security review D, V1: the parts of the public input derived from the key, the parameter set and the statement
    /// (the RAM part, the advice part, the program part, the full-mode table's header, the circuits) must be the
    /// canonical ones. Before `check_derived`, a statement claiming another output, paired with the RAM part of the
    /// run's real outputs, was proved by the honest prover and accepted by the verifier given the same pairing.
    fn derived_parts_are_the_statements<B: Pcs>() {
        let Some((elf, config, fixture)) = example("fibonacci") else { return };
        let dir = scratch::<B>("derived");
        let env = KeyEnv { scratch: &dir };
        let (parts, _) = parts_from_elf::<B>(&elf, config, &fixture, &providers()).unwrap();
        let (pk, vk) = keys::<B>(&parts.slots.pcs, &env);
        let (public, witness) = (parts.public(), parts.witness());
        let narg = prove::<B>(&pk, &public, &witness, Vec::new()).unwrap();
        verify_unadmitted::<B>(&vk, &public, None, &narg).expect("the honest proof verifies");

        // Another output in the statement, the run's own RAM part (masks, output block, input term).
        let mut outputs = parts.statement.outputs.clone();
        outputs[0] ^= 1;
        let claimed = JoltStatement { outputs, ..parts.statement.clone() };
        let forged = PublicJ { statement: &claimed, ..parts.public() };
        let proved = prove::<B>(&pk, &forged, &witness, Vec::new()).map(|narg| (narg, Sizes::default()));
        forgery_rejected("another output with the run's RAM part", proved, |bad| verify_unadmitted::<B>(&vk, &forged, None, bad));
        refused("another output with the run's RAM part (verifier)", verify_unadmitted::<B>(&vk, &forged, None, &narg), "RAM part");
        // A RAM part of another window (L + 1) under the proof's parameter set.
        let wider = RamPublic::new(&parts_layout(&parts), (parts.key.text_start, parts.key.text_end), parts.params.l_ram + 1, &parts.statement);
        if let Ok(wider) = wider {
            refused("a RAM part of another L", verify_unadmitted::<B>(&vk, &PublicJ { ram: &wider, ..parts.public() }, None, &narg), "RAM part");
        }
        // An advice part with a declared d_U the statement does not carry.
        let advice = AdvicePublic { d_u: Some(3), ..parts.advice.clone() };
        refused("another advice part", verify_unadmitted::<B>(&vk, &PublicJ { advice: &advice, ..parts.public() }, None, &narg), "advice part");
        // A full-mode table whose operation set is not the key's.
        let mut table = parts.table.clone();
        table.ops ^= 1;
        refused("a table of another operation set", verify_unadmitted::<B>(&vk, &PublicJ { table: Some(&table), ..parts.public() }, None, &narg), "table header");
        // Circuits whose rows are not the instance's under the same manifest digests: the M circuit of n + 1 (the digest
        // does not bind n; finding E-13: with it, prover and verifier accepted the honest run), refused first by the M
        // block's own check of n (`check_parameters`), and CPU rows dropped.
        let mut other_n = CircuitsJ::new(parts.params.n, parts.params.l_ram, parts.table.w_pc(), parts.table.ops).unwrap();
        other_n.m = crate::circuit::Circuit::m_table_for(parts.params.n + 1, parts.table.ops);
        other_n.mmap = crate::columns::ColumnMap::new(&other_n.m);
        assert_eq!(other_n.m.manifest_digest, parts.circuits.m.manifest_digest, "the M circuit's digest does not bind n");
        let public_n = PublicJ { circuits: &other_n, ..parts.public() };
        let proved = prove::<B>(&pk, &public_n, &witness, Vec::new()).map(|narg| (narg, Sizes::default()));
        forgery_rejected("the M circuit of n + 1", proved, |bad| verify_unadmitted::<B>(&vk, &public_n, None, bad));
        refused("the M circuit of n + 1 (verifier)", verify_unadmitted::<B>(&vk, &public_n, None, &narg), "M circuit of another n");
        let mut dropped = CircuitsJ::new(parts.params.n, parts.params.l_ram, parts.table.w_pc(), parts.table.ops).unwrap();
        dropped.cpu.f128.clear();
        refused("CPU rows dropped", verify_unadmitted::<B>(&vk, &PublicJ { circuits: &dropped, ..parts.public() }, None, &narg), "circuit rows");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Jolt's layout of the parts' program key.
    fn parts_layout(parts: &Parts) -> crate::jolt_eei::layout::Layout {
        crate::jolt_eei::layout::Layout::new(&parts.key.config).unwrap()
    }

    #[test]
    fn derived_parts_are_the_statements_under_the_default_backend() {
        derived_parts_are_the_statements::<crate::pcs::DefaultPcs>();
    }

    /// I1-13 under Akita (multi-slot Akita: one opening per slot; J4m), the trace slot alone.
    #[cfg(feature = "pcs-akita")]
    #[test]
    fn i1_fibonacci_trace_slot_under_akita() {
        fibonacci_trace_slot::<crate::pcs::Akita>();
    }

    /// I1-13 under Akita with a C_T precommitment.
    #[cfg(feature = "pcs-akita")]
    #[test]
    fn i1_fibonacci_with_trusted_advice_under_akita() {
        fibonacci_with_trusted_advice::<crate::pcs::Akita>();
    }

    /// The same under the build's default backend when it is not Akita (plan §2.15 item 17).
    #[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
    #[test]
    fn i1_fibonacci_trace_slot_under_the_default_backend() {
        fibonacci_trace_slot::<crate::pcs::DefaultPcs>();
    }

    #[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
    #[test]
    fn i1_fibonacci_with_trusted_advice_under_the_default_backend() {
        fibonacci_with_trusted_advice::<crate::pcs::DefaultPcs>();
    }

    /// fibonacci's trace-slot proof under backend `B` at the real entry points ([`prove`], [`verify_unadmitted`]):
    /// its NARG string and its statement digest ([`instance`]).
    #[cfg(feature = "pcs-whir")]
    fn trace_slot_proof<B: Pcs>(elf: &[u8], config: MemConfig, fixture: &Fixture, what: &str) -> (Vec<u8>, [u8; 32]) {
        let dir = scratch::<B>(what);
        let env = KeyEnv { scratch: &dir };
        let (parts, _) = parts_from_elf::<B>(elf, config, fixture, &providers()).unwrap();
        let (pk, vk) = keys::<B>(&parts.slots.pcs, &env);
        let (public, witness) = (parts.public(), parts.witness());
        let narg = prove::<B>(&pk, &public, &witness, Vec::new()).unwrap();
        verify_unadmitted::<B>(&vk, &public, None, &narg).expect("the trace-slot proof verifies");
        let digest = instance(&vk, &public).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (narg, digest)
    }

    /// Per-role WHIR rates leave a trace-only proof unchanged at the real entry points: fibonacci's kind-1 full-mode
    /// proof (the trace slot alone) under the per-role set has rate 1/4's statement digest and is its NARG
    /// string byte for byte, and each set's verifier accepts the other's proof. It needs Jolt's fibonacci example, so
    /// it is an explicit run, not a silent skip: `BINARY_JOLT_EXTERNAL_GUESTS=<dir> cargo test --release --lib --
    /// --ignored i1_fibonacci_trace_slot_per_role_is_rate_quarter`.
    #[cfg(feature = "pcs-whir")]
    #[test]
    #[ignore = "needs Jolt's fibonacci example under BINARY_JOLT_EXTERNAL_GUESTS"]
    fn i1_fibonacci_trace_slot_per_role_is_rate_quarter() {
        use crate::pcs::hash::whir::{BinaryWhir, PerRole, Quarter};
        let (elf, config, fixture) = example("fibonacci").expect("BINARY_JOLT_EXTERNAL_GUESTS with Jolt's fibonacci example");
        let (q_narg, q_digest) = trace_slot_proof::<BinaryWhir<Quarter>>(&elf, config, &fixture, "w2-quarter");
        let (r_narg, r_digest) = trace_slot_proof::<BinaryWhir<PerRole>>(&elf, config, &fixture, "w2-per-role");
        assert_eq!(r_digest, q_digest, "the trace slot's statement digest under per-role rates");
        assert!(r_narg == q_narg, "the trace slot's NARG string under per-role rates");
        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        use sha2::Digest;
        // The base revision's (rate 1/4 for every slot) values for Jolt's fibonacci example at 44a878f0 on the input 50:
        // a framing change common to both sets cannot leave this test green.
        assert_eq!(hex(&sha2::Sha256::digest(&elf)), "05fc85263c10f16d6c4e9f1888673ef5d3f04e9d8393f168bc8f464f02077f3b", "the pinned example's ELF");
        assert_eq!(fixture.input, [50], "the pinned example's input (a postcard u32)");
        assert_eq!(hex(&q_digest), "24d15fb7f311b53de98c1ff75a1208227ec0a4fb7893a52e1a7fb5ecee7ab09b", "the base revision's statement digest");
        assert_eq!((hex(&sha2::Sha256::digest(&q_narg)), q_narg.len()), ("0f5fb820dca906660eff07960645c72a384d533c706f4f94ffd9acdaf1ab0788".to_string(), 246403), "the base revision's NARG");
        eprintln!("I1 fibonacci trace slot: statement {} NARG sha256 {} ({} bytes), the same under both sets", hex(&r_digest), hex(&sha2::Sha256::digest(&r_narg)), r_narg.len());
    }

    /// The trusted-advice end-to-end test under the opt-in per-role WHIR set, selected explicitly: C_T committed at rate
    /// 1/16, the trace at rate 1/4. It needs Jolt's fibonacci example, so it is an explicit run, not a silent skip:
    /// `BINARY_JOLT_EXTERNAL_GUESTS=<dir> cargo test --release --lib -- --ignored
    /// i1_fibonacci_with_trusted_advice_under_whir_per_role`.
    #[cfg(feature = "pcs-whir")]
    #[test]
    #[ignore = "needs Jolt's fibonacci example under BINARY_JOLT_EXTERNAL_GUESTS"]
    fn i1_fibonacci_with_trusted_advice_under_whir_per_role() {
        example("fibonacci").expect("BINARY_JOLT_EXTERNAL_GUESTS with Jolt's fibonacci example");
        fibonacci_with_trusted_advice::<crate::pcs::hash::PerRoleHash>();
    }

    /// A forgery: the prover refuses it, or the verifier rejects the NARG it gives; the log names the side.
    fn forgery_rejected(what: &str, proved: Result<(Vec<u8>, Sizes)>, verify: impl FnOnce(&[u8]) -> Result<()>) {
        match proved {
            Err(e) => eprintln!("I1 {what}: refused by the prover: {e}"),
            Ok((narg, _)) => rejected(&format!("{what} (by the verifier)"), verify(&narg)),
        }
    }

    /// `narg`'s commitment and frontend, then `other`'s opening.
    fn splice(narg: &[u8], sizes: &Sizes, other: &[u8], other_sizes: &Sizes) -> Vec<u8> {
        let (head, tail) = (sizes.commitment + sizes.frontend, other_sizes.commitment + other_sizes.frontend);
        [&narg[..head], &other[tail..]].concat()
    }

    /// fibonacci's input (a postcard u32, the iteration count) one smaller: the same trace size, another statement.
    fn other_fibonacci_input(input: &[u8]) -> Vec<u8> {
        let (mut n, mut shift) = (0u32, 0);
        for &b in input {
            n |= u32::from(b & 0x7f) << shift;
            shift += 7;
        }
        let mut n = n - 1;
        let mut out = Vec::new();
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }

    /// F3 (review): the trace slot's carriers are G's words zero-padded to the committed 2^log_carriers
    /// (J10.4, J10.5), the same buffer when they fill it (M3: G is moved in), refused above it.
    #[test]
    fn trace_carriers_pad_with_zeros_keep_or_refuse() {
        let g = crate::columns::GLayout::kind1(17, crate::mtable::NO_TABLE, crate::mtable::NO_TABLE, None, None);
        let slots = SlotLayout { pcs: Layout::trace(3), g, n_p: None, n_t: None };
        let words: Vec<u128> = (1..=9).collect();
        let padded = trace_carriers(words[..5].to_vec(), &slots).unwrap();
        assert_eq!(&padded[..], &[1, 2, 3, 4, 5, 0, 0, 0], "zeros above G's words");
        let exact = words[..8].to_vec();
        let at = exact.as_ptr();
        let exact = trace_carriers(exact, &slots).unwrap();
        assert!(std::ptr::eq(exact.as_ptr(), at) && exact[..] == words[..8], "exactly 2^3: the same buffer, no copy");
        assert!(trace_carriers(words, &slots).is_err(), "above 2^3: refused");
    }

    /// M3 (review mutants T1, T3): G goes to the opening moved, not copied. The hand-over releases the source's
    /// share itself (a source still sharing G would make it a copy), the source then refuses reads, and the words are
    /// the committed ones in the same buffer.
    #[test]
    fn g_moves_to_the_opening_without_a_copy() {
        let words: Vec<u128> = (0..64u128).map(|i| i * 0x9e37_79b9 + 1).collect();
        let g = Arc::new(words.clone());
        let at = g.as_ptr();
        let source = SharedTrace::new(&g);
        let mut read = [0u128; 8];
        source.read(8, &mut read).unwrap();
        assert_eq!(read[..], words[8..16], "the commitment reads G");
        let copies = g_copies();
        let owned = owned_g(&source, g);
        assert!(std::ptr::eq(owned.as_ptr(), at) && owned == words, "G moved, not copied");
        assert_eq!(g_copies(), copies, "no copy");
        assert!(source.read(0, &mut read).is_err(), "the source released its share");
    }

    /// F3 (review E5): the PIOP hands back the trace's carriers, then each precommitted slot's of the layout whose
    /// words the witness holds (a backend that keeps no copy, such as flock, reads them at the opening); none for a slot
    /// the layout lacks.
    #[test]
    fn the_piop_hands_back_the_precommitted_carriers() {
        let mut parts = Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        parts.slots_w.trusted = Some(vec![5; 4]);
        parts.slots_w.program = Some(vec![6; 8]);
        let trace = vec![7u128; 16];
        let spec = |id, role, lifetime, log_carriers| SlotSpec { id, role, lifetime, log_carriers, live_carriers: None };
        let layout = Layout::new(vec![spec(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, 2), spec(TRACE, Role::Trace, Lifetime::Proof, 4)]).unwrap();
        let with_trusted = SlotLayout { pcs: layout, ..parts.slots.clone() };
        let witness = parts.witness();
        let handed: Vec<(SlotId, usize)> = piop_carriers(Carriers::Borrowed(&trace), &witness, &with_trusted).iter().map(|(id, c)| (*id, c.len())).collect();
        assert_eq!(handed, [(TRACE, 16), (TRUSTED, 4)], "the trace's, then the trusted slot's; no program slot in this layout");
        let alone = SlotLayout { pcs: Layout::trace(4), ..parts.slots.clone() };
        let handed: Vec<SlotId> = piop_carriers(Carriers::Owned(trace.clone()), &witness, &alone).iter().map(|(id, _)| *id).collect();
        assert_eq!(handed, [TRACE], "the trace slot alone");
    }

    /// A program key outside its own ranges is a typed refusal before anything is derived from it: w_f = 33 (above
    /// W_F_MAX; D.pc_hi would be 32 bits wide, which `GLayout::kind1` asserts against) is refused as Π2 by both
    /// entries, not a panic in the slot layout; an ℓ the key's operation set does not admit is refused before the
    /// transcript, not by the M stage after Spartan. Needs no external guest: the refusals precede every proof byte.
    #[test]
    fn parameters_are_refused_before_the_slot_layout() {
        type W = crate::pcs::hash::DefaultHash;
        let mut parts = Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        parts.params.backend = Backend::Whir;
        parts.key.mode = crate::jolt_mode::params::ProgramMode::Full;
        parts.key.program_commitment = None;
        parts.key.image_digest = Some([0; 32]);
        parts.key.w_f = 33;
        let dir = scratch::<W>("refusals");
        let (pk, vk) = keys::<W>(&Layout::trace(17), &KeyEnv { scratch: &dir });
        let verified = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| verify_unadmitted::<W>(&vk, &parts.public(), None, &[])));
        refused("a key with w_f above W_F_MAX (verifier)", verified.expect("a refusal, not a panic"), "(Π2)");
        let proved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prove::<W>(&pk, &parts.public(), &parts.witness(), Vec::new()).map(|_| ())));
        refused("a key with w_f above W_F_MAX (prover)", proved.expect("a refusal, not a panic"), "(Π2)");
        // ℓ out of range for the key's operation set (ℓ = n), refused before the slot layout and the transcript.
        parts.key.w_f = crate::jolt_mode::W_F_MIN;
        parts.key.n_max = 30;
        parts.params.n = 20;
        parts.params.l = 20;
        parts.key.ops = crate::rom::MOP_ALL;
        refused("ℓ = n", verify_unadmitted::<W>(&vk, &parts.public(), None, &[]), "the M block's parameters");
    }

    /// A negative case: `r` must be an error, which is printed (the evidence log lists every rejection's reason).
    fn rejected(what: &str, r: Result<()>) {
        match r {
            Ok(()) => panic!("I1: {what} is accepted"),
            Err(e) => eprintln!("I1 rejected {what}: {e}"),
        }
    }

    /// A refusal before the transcript: `r` must be an error naming `reason` (the check that refuses it, not a later
    /// one: each check is the only one a test of this kind passes through).
    fn refused(what: &str, r: Result<()>, reason: &str) {
        match r {
            Ok(()) => panic!("I1: {what} is accepted"),
            Err(e) if e.to_string().contains(reason) => eprintln!("I1 refused {what}: {e}"),
            Err(e) => panic!("I1: {what} is rejected, but not by the check that names \"{reason}\": {e}"),
        }
    }

    const NOT_BOUND: &str = "precommitment is not the one the program key or the statement binds";
    const OTHER_SLOTS: &str = "the public input's slots are not the parameter set's";
    const OTHER_KEY: &str = "the PCS key is not the key of the parameter set's layout";
}
