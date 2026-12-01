//! The seam (README 7.3, 8): everything in an end-to-end proof that is not the PCS backend's, generic over
//! [`Pcs`]. One transcript and one NARG string hold the statement, the commitments, the frontend and the opening of
//! one bit claim per slot, with exact EOF.
//!
//! The binding requirements R1 and R2 items 1–5 are enforced here; R2 item 6 and R3–R5 are the backend's (for Akita,
//! `pcs/akita.rs`). the binding map maps each to its lines.
//!
//! - **R1.** [`prove`] and [`verify`] run the opening on the live frontend transcript right after Mosaic batching, on
//!   the frontend's claim; the backend's verifier consumes the transcript and requires exact EOF.
//! - **R2.** Items 1–5 are the [`Statement`] instance, under the key's PCS identity ([`prove_on`] and [`verify_on`]
//!   take the caller's instance instead, which must bind the same); the per-proof commitments are the first NARG
//!   messages, in layout order ([`Pcs::send_commitment`]: item 6 for the trace).
//! - **R4 at the seam.** The instance's trace layout is the key's, and n is admitted: n >= [`N_MIN`] and the backend
//!   has a row for every layout of n ([`admits_n`]).

use super::channel::Absorbed;
use super::*;
use crate::exec::TraceColumns;
use crate::frontend::{self, Public, Schedule, Witness};
use crate::statement::Statement;
use crate::witness::Planes;
use std::time::Instant;

/// The prover's witness, owned by [`prove`], which frees each part once the proof no longer needs it.
pub struct OwnedWitness {
    pub planes: Planes,
    /// The trace values the planes do not hold (`TraceColumns::new` of the executed cycles).
    pub trace: TraceColumns,
    /// The M table: z_M planes and τ.
    pub mplanes: Planes,
    pub tau: Vec<u32>,
    /// P = `mosaic::pack(layout, ...)`; it moves into the backend's commit (Akita reads it in place
    /// and frees it), and Mosaic packs the same words again for itself and the opening.
    pub words: Vec<u128>,
    pub private: [u64; 16],
}

/// The pair table's witness (design C, bitz.md M16), owned by [`prove`]: τ′ and its planes.
pub struct OwnedPairs {
    pub tau: Vec<u32>,
    pub planes: Planes,
}

/// Proof bytes by part.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sizes {
    pub commitment: usize,
    pub frontend: usize,
    pub opening: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProveTimings {
    pub commit: f64,
    pub frontend: f64,
    pub opening: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyTimings {
    pub frontend: f64,
    pub opening: f64,
}

/// What the PIOP hands the seam: one bit claim per slot, and the carriers it still holds (Mosaic re-packs P), which
/// the seam passes to a backend that reads them at the opening ([`Pcs::wants_carriers`]) and frees otherwise.
pub struct PiopOutput<'a> {
    pub claims: Vec<BitClaim>,
    pub carriers: Vec<(SlotId, Carriers<'a>)>,
}

/// The largest trace size any layout can describe: N <= 2^(n+2) <= 2^[`MAX_LOG_CARRIERS`]. Every n above it is
/// refused before a layout is computed (the layout's shifts would wrap).
pub const N_LIMIT: usize = MAX_LOG_CARRIERS as usize - 2;

/// The trace slot's carrier count for (n, ℓ, ℓ′): N = 2^(n_G − 7) (rv64m.md M12, bitz.md M16), with n <= [`N_LIMIT`],
/// ℓ = `mtable::NO_TABLE` for an image without M operations, else L_MIN <= ℓ <= n − 1, and ℓ′ = `mtable::NO_TABLE`
/// without a pair table, else L_MIN <= ℓ′ <= n. Which N a backend admits is its own rows' business ([`Pcs::params`]).
pub fn trace_log_carriers(n: usize, l: usize, lp: usize) -> Result<u32> {
    use crate::mtable::{L_MIN, NO_TABLE};
    if n > N_LIMIT {
        return Err(format!("n = {n} is above every layout (n <= {N_LIMIT})").into());
    }
    if l != NO_TABLE && !(L_MIN..n).contains(&l) {
        return Err(format!("l = {l} is outside {L_MIN}..n").into());
    }
    if lp != NO_TABLE && (l == NO_TABLE || !(L_MIN..=n).contains(&lp)) {
        return Err(format!("l' = {lp} is outside {L_MIN}..=n").into());
    }
    let log = crate::columns::GLayout::with_pairs(n, l, lp).log_carriers();
    u32::try_from(log).ok().filter(|&log| log <= MAX_LOG_CARRIERS).ok_or_else(|| format!("N = 2^{log} is above every layout").into())
}

/// Whether backend `B` admits trace size n: N_MIN <= n <= [`N_LIMIT`] and `B` has a row for every carrier count of
/// n's layouts, N = 2^(n+1) and 2^(n+2) (rv64m.md M12; the pair table keeps N <= 2^(n+2)).
pub fn admits_n<B: Pcs>(n: usize) -> bool {
    (N_MIN..=N_LIMIT).contains(&n) && [n + 1, n + 2].iter().all(|&log| u32::try_from(log).is_ok_and(|log| B::params(&Layout::trace(log)).is_ok()))
}

/// R4 at the seam: the instance's trace layout is the key's, and n is admitted.
fn check_instance<B: Pcs>(public: &Public, key: &impl PcsKey) -> Result<()> {
    if !admits_n::<B>(public.n) {
        return Err(format!("n = {} is not admitted (n >= {N_MIN}, every layout with a certified PCS row)", public.n).into());
    }
    let log = trace_log_carriers(public.n, public.l, public.lp)?;
    if key.layout() != Layout::trace(log) {
        return Err("instance size differs from the key's geometry".into());
    }
    Ok(())
}

/// Commit to P, prove the frontend and open its claim, all on one transcript (R1, R2), as [`prove_dishonest`] with
/// the honest words and claim: [`prove_on`] on a transcript that has absorbed the RV64IMAC protocol's [`Statement`] of `public` under
/// the key's PCS identity. Memory: P moves into the backend's commit (Akita reads it in place and keeps no copy,
/// and in its single-proof mode releases its setup caches too), the stages before Mosaic read only the planes and the
/// trace columns, the planes and the trace columns are freed before Mosaic, Mosaic reads P packed again from them
/// (the same words) while the backend's preparation runs, and that P goes to the opening when the backend reads it
/// there ([`Pcs::wants_carriers`]: Akita attaches it and frees it), or is freed before. The measured prover
/// configuration also installs [`crate::pool::RoomAllocator`] as the binary's global allocator (see its doc). `pairs`
/// is the pair table, present iff `public.lp` is not `NO_TABLE`.
pub fn prove<B: Pcs>(
    key: &B::ProverKey,
    public: &Public,
    witness: OwnedWitness,
    pairs: Option<OwnedPairs>,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    prove_with_schedule::<B>(key, public, witness, pairs, Schedule::Separate)
}

/// Prove a raw RV64IMAC statement using the given schedule.
pub fn prove_with_schedule<B: Pcs>(
    key: &B::ProverKey,
    public: &Public,
    witness: OwnedWitness,
    pairs: Option<OwnedPairs>,
    schedule: Schedule,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    check_frontend_instance::<B>(key, public, &pairs)?;
    let statement = Statement::new_with_schedule(public, key.identity(), schedule).map_err(|e| format!("statement: {e:?}"))?;
    prove_frontend::<B>(key, statement.prover(), public, witness, pairs, schedule)
}

/// [`prove`] on the caller's transcript: the RV64IMAC frontend (the Jolt mode's kind 0) under a statement the caller binds, as
/// [`prove_slots`] takes it. `transcript` has absorbed the caller's instance, which must bind the key's PCS identity
/// ([`PcsKey::identity`]) and every public value of `public` the frontend verifier reads (R2 items 1-5; [`prove`]
/// passes the RV64IMAC protocol's [`Statement`], the Jolt mode its statement digest under `jt::JOLT_SESSION`). R4 is checked here: `public`'s
/// trace layout is the key's and n is admitted. The verifier is [`verify_on`] on the same instance.
pub fn prove_on<B: Pcs>(
    key: &B::ProverKey,
    transcript: ProverChannel,
    public: &Public,
    witness: OwnedWitness,
    pairs: Option<OwnedPairs>,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    check_frontend_instance::<B>(key, public, &pairs)?;
    prove_frontend::<B>(key, transcript, public, witness, pairs, Schedule::Separate)
}

/// The witness's pair table matches the parameters, and R4 ([`check_instance`]).
fn check_frontend_instance<B: Pcs>(key: &B::ProverKey, public: &Public, pairs: &Option<OwnedPairs>) -> Result<()> {
    if pairs.is_some() != public.has_pairs() {
        return Err("the pair-table witness does not match the parameters".into());
    }
    check_instance::<B>(public, key)
}

/// [`prove`]'s proof after the instance: the frontend on `transcript` through [`prove_slots`], on the prover's rayon
/// pool ([`crate::workers`]).
fn prove_frontend<B: Pcs>(
    key: &B::ProverKey,
    transcript: ProverChannel,
    public: &Public,
    witness: OwnedWitness,
    pairs: Option<OwnedPairs>,
    schedule: Schedule,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    crate::workers::install("pcs::seam::prove_frontend", || prove_frontend_here::<B>(key, transcript, public, witness, pairs, schedule))
}

fn prove_frontend_here<B: Pcs>(
    key: &B::ProverKey,
    transcript: ProverChannel,
    public: &Public,
    witness: OwnedWitness,
    pairs: Option<OwnedPairs>,
    schedule: Schedule,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    let OwnedWitness { planes, trace, mplanes, tau, words, private } = witness;
    let input = SlotInput::new(TRACE, Carriers::Owned(words));
    prove_slots::<B>(key, transcript, vec![input], Vec::new(), |p, preparations| {
        let fail = |e| format!("frontend prove: {e:?}");
        let pair = pairs.as_ref().map(|q| frontend::PairWitness { tau: &q.tau, planes: &q.planes });
        // The proof owns the trace columns: the stages free the RAM-phase ones after RAM Twist.
        trace.allow_release();
        let stages = frontend::StageWitness { planes: &planes, trace: &trace, mplanes: &mplanes, tau: &tau, pair, private: &private };
        let claims = frontend::prove_stages_with_schedule(p, public, &stages, schedule).map_err(fail)?;
        let span = crate::timing::span("pcs.repack");
        let words = crate::mosaic::pack_with_pairs(&public.layout(), public.circuit, &planes, &trace, public.mcircuit, &mplanes, pairs.as_ref().map(|q| &q.planes), &private);
        drop((planes, trace, mplanes, tau, pairs));
        drop(span);
        let claim = alongside(preparations, || frontend::prove_mosaic(p, public, &words, &claims)).map_err(fail)?;
        Ok(PiopOutput { claims: vec![BitClaim::trace(claim)], carriers: vec![(TRACE, Carriers::Owned(words))] })
    })
}

/// A prover that commits `committed` instead of `witness.words` and opens `open(claim)` instead of the frontend's
/// claim. Only for negative tests: an honest verifier must reject every proof whose opened claim is not the
/// frontend's claim or is false for the committed words.
#[doc(hidden)]
pub fn prove_dishonest<B: Pcs>(
    key: &B::ProverKey,
    public: &Public,
    witness: &Witness,
    committed: &[u128],
    open: impl FnOnce(&GClaim) -> GClaim,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    check_instance::<B>(public, key)?;
    if witness.words.len() != committed.len() {
        return Err("instance size differs from the key's geometry".into());
    }
    let statement = Statement::new(public, key.identity()).map_err(|e| format!("statement: {e:?}"))?;
    let input = SlotInput::new(TRACE, Carriers::Borrowed(committed));
    prove_slots::<B>(key, statement.prover(), vec![input], Vec::new(), |p, preparations| {
        let claim = alongside(preparations, || frontend::prove(p, public, witness)).map_err(|e| format!("frontend prove: {e:?}"))?;
        Ok(PiopOutput { claims: vec![BitClaim::trace(open(&claim))], carriers: vec![(TRACE, Carriers::Borrowed(committed))] })
    })
}

/// Verify an end-to-end proof of `public` (R1–R5): [`verify_on`] on a transcript over `narg` that has absorbed the RV64IMAC protocol's
/// [`Statement`] of `public` under the key's PCS identity. Returns the authenticated claim.
pub fn verify<B: Pcs>(key: &B::VerifierKey, public: &Public, narg: &[u8]) -> Result<(GClaim, VerifyTimings)> {
    verify_with_schedule::<B>(key, public, narg, Schedule::Separate)
}

/// Verify a raw RV64IMAC proof with the caller's schedule bound into the statement.
pub fn verify_with_schedule<B: Pcs>(
    key: &B::VerifierKey, public: &Public, narg: &[u8], schedule: Schedule,
) -> Result<(GClaim, VerifyTimings)> {
    check_instance::<B>(public, key)?;
    let statement = Statement::new_with_schedule(public, key.identity(), schedule).map_err(|e| format!("statement: {e:?}"))?;
    verify_frontend::<B>(key, statement.verifier(narg), public, schedule)
}

/// The verifier's side of [`prove_on`]: `transcript` is over the proof's NARG string and has absorbed the same
/// instance, computed from the verifier's own inputs. R4 is checked here. Returns the authenticated claim.
pub fn verify_on<'a, B: Pcs>(
    key: &B::VerifierKey,
    transcript: VerifierChannel<'a>,
    public: &Public,
) -> Result<(GClaim, VerifyTimings)> {
    check_instance::<B>(public, key)?;
    verify_frontend::<B>(key, transcript, public, Schedule::Separate)
}

/// [`verify`]'s check after the instance: the frontend's verifier and the opening through [`verify_slots`], on the
/// prover's rayon pool ([`crate::workers`]).
fn verify_frontend<'a, B: Pcs>(
    key: &B::VerifierKey,
    transcript: VerifierChannel<'a>,
    public: &Public,
    schedule: Schedule,
) -> Result<(GClaim, VerifyTimings)> {
    crate::workers::install("pcs::seam::verify_frontend", || {
        let (claims, timings) = verify_slots::<B>(key, transcript, Vec::new(), |v| {
            let claim = frontend::verify_with_schedule(v, public, schedule).map_err(|e| format!("frontend verify: {e:?}"))?;
            Ok(vec![BitClaim::trace(claim)])
        })?;
        let [claim] = <[BitClaim; 1]>::try_from(claims).map_err(|_| "one claim on the trace slot")?;
        Ok((claim.into_gclaim(), timings))
    })
}

/// The slots `inputs` (made in the proof) and `pre` (made before it) must cover: every slot of the layout once, the
/// per-proof ones as inputs in layout order.
fn check_slots(layout: &Layout, inputs: impl Iterator<Item = SlotId>, pre: impl Iterator<Item = SlotId>) -> Result<()> {
    let proof: Vec<SlotId> = layout.slots().iter().filter(|s| s.lifetime == Lifetime::Proof).map(|s| s.id).collect();
    if inputs.collect::<Vec<_>>() != proof {
        return Err("the commitments made in the proof are not the layout's per-proof slots, in layout order".into());
    }
    let mut before: Vec<SlotId> = layout.slots().iter().filter(|s| s.lifetime != Lifetime::Proof).map(|s| s.id).collect();
    let mut given: Vec<SlotId> = pre.collect();
    before.sort();
    given.sort();
    if before != given {
        return Err("the precommitments are not the layout's other slots".into());
    }
    Ok(())
}

/// The PIOP's claims in layout order: exactly one per slot, each with the slot's point length.
fn claims_in_layout_order(layout: &Layout, mut claims: Vec<BitClaim>) -> Result<Vec<BitClaim>> {
    if claims.len() != layout.slots().len() {
        return Err("the PIOP must give exactly one claim per slot".into());
    }
    let mut ordered = Vec::with_capacity(claims.len());
    for spec in layout.slots() {
        let i = claims.iter().position(|c| c.slot == spec.id).ok_or("the PIOP gave no claim on a slot")?;
        let claim = claims.swap_remove(i);
        if claim.point.len() != 7 + spec.log_carriers as usize {
            return Err("a claim's point does not have the slot's 7 + log2 N coordinates".into());
        }
        ordered.push(claim);
    }
    Ok(ordered)
}

/// Runs `f` on this thread while the backends' preparations run as jobs of a scope on the prover's pool
/// ([`crate::workers`]), and returns `f`'s result: a preparation only fills caches, so its outcome (even a panic) is
/// ignored and `f` (Mosaic) decides. With no preparation this is `f()`. The scope waits for the preparations by
/// running them, so no thread waits outside rayon on a worker of the pool it occupies: with one worker, `f` runs
/// first and the preparations after it (scoped threads that each waited on an `install` hung there).
pub fn alongside<T>(preparations: Vec<Preparation<'_>>, f: impl FnOnce() -> T) -> T {
    alongside_on(crate::workers::pool(), "pcs::seam::alongside", preparations, f)
}

/// [`alongside`] on `pool`, each preparation recorded under `site` in test builds (tests use one-worker pools).
fn alongside_on<T>(pool: &rayon::ThreadPool, site: &'static str, preparations: Vec<Preparation<'_>>, f: impl FnOnce() -> T) -> T {
    if preparations.is_empty() {
        return f();
    }
    pool.in_place_scope(|scope| {
        for job in preparations {
            scope.spawn(move |_| {
                crate::workers::note(site);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            });
        }
        f()
    })
}

/// Binds a slot committed before the proof: two public messages, a tag with the slot id, then the commitment's
/// encoding, whose token the opening's hints are checked against.
fn absorb_precommitment<B: Pcs>(ch: &mut impl ChannelAbsorb, slot: SlotId, commitment: &B::Commitment) -> PcsResult<Absorbed> {
    let mut tag = b"magnetar-pcs/precommitment".to_vec();
    tag.push(slot.0);
    ch.absorb(&tag);
    Ok(ch.absorb(&B::encode(commitment)?))
}

/// A public absorb on either side of the transcript (for [`absorb_precommitment`]).
trait ChannelAbsorb {
    fn absorb(&mut self, bytes: &[u8]) -> Absorbed;
}

impl ChannelAbsorb for ProverChannel {
    fn absorb(&mut self, bytes: &[u8]) -> Absorbed {
        super::channel::ProverChannelExt::absorb_public(self, bytes)
    }
}

impl ChannelAbsorb for VerifierChannel<'_> {
    fn absorb(&mut self, bytes: &[u8]) -> Absorbed {
        super::channel::VerifierChannelExt::absorb_public(self, bytes)
    }
}

/// One slot of a proof in the seam: its id, its commitment, the token of the absorbed commitment and the prover's data
/// for its opening.
struct Slot<B: Pcs> {
    id: SlotId,
    commitment: B::Commitment,
    absorbed: Absorbed,
    data: B::ProverData,
}

/// The prover's side of the seam on a transcript bound to the statement, generic over the PIOP:
/// 1. bind the slots committed before the proof (`pre`): their encodings, absorbed as public messages in layout order;
/// 2. commit every per-proof slot (`inputs`, in layout order) and send its commitment right away, the first NARG
///    messages ([`Pcs::send_commitment`], which gets the slot's carriers again when they are lent or ranged);
/// 3. run the PIOP, which gets the backends' [`Pcs::prepare_open`] work to run alongside its last stage and returns
///    one bit claim per slot of the layout;
/// 4. open them all at once, on the same transcript.
pub fn prove_slots<'a, B: Pcs>(
    key: &B::ProverKey,
    mut ch: ProverChannel,
    inputs: Vec<SlotInput<'a>>,
    mut pre: Vec<Precommitment<B>>,
    piop: impl FnOnce(&mut ProverChannel, Vec<Preparation<'_>>) -> Result<PiopOutput<'a>>,
) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
    let layout = key.layout();
    check_slots(&layout, inputs.iter().map(|i| i.slot), pre.iter().map(|p| p.slot))?;
    for input in &inputs {
        let spec = layout.slot(input.slot).ok_or("a slot outside the layout")?;
        if input.carriers.len() != 1usize << spec.log_carriers {
            return Err("instance size differs from the key's geometry".into());
        }
    }
    let order = |id: SlotId| layout.slots().iter().position(|s| s.id == id);
    let mut slots: Vec<Slot<B>> = Vec::with_capacity(layout.slots().len());

    // The commitments made before the proof, bound before anything depends on them.
    pre.sort_by_key(|p| order(p.slot));
    for p in &pre {
        B::check_precommitment(key, p)?;
    }
    for p in pre {
        let m = crate::measure::scope(format!("slot{}.precommitment", p.slot.0), Some(ch.narg().len()));
        let absorbed = absorb_precommitment::<B>(&mut ch, p.slot, &p.commitment)?;
        m.end(Some(ch.narg().len()));
        slots.push(Slot { id: p.slot, commitment: p.commitment, absorbed, data: p.data });
    }

    // Item 6 (R2): each per-proof slot committed, then its commitment sent, in layout order.
    let mut t_commit = 0.0;
    for input in inputs {
        let (id, carriers) = (input.slot, input.carriers.lend());
        let t = Instant::now();
        let m = crate::measure::scope(format!("slot{}.commit", id.0), Some(ch.narg().len()));
        let span = crate::timing::span("pcs.commit");
        let (commitment, mut data) = B::commit(key, input)?;
        drop(span);
        t_commit += t.elapsed().as_secs_f64();
        let absorbed = B::send_commitment(key, &mut ch, &commitment, &mut data, carriers.as_ref())?;
        m.end(Some(ch.narg().len()));
        slots.push(Slot { id, commitment, absorbed, data });
    }
    let after_commitment = ch.narg().len();
    slots.sort_by_key(|slot| order(slot.id));

    let t = Instant::now();
    let output = {
        let preparations: Vec<Preparation<'_>> = slots.iter().filter_map(|s| B::prepare_open(key, &s.data)).collect();
        piop(&mut ch, preparations)?
    };
    let claims = claims_in_layout_order(&layout, output.claims)?;
    // The PIOP's carriers go to the backends that read them at the opening; the others are freed now.
    let mut carriers: Vec<Option<Carriers<'a>>> = slots.iter().map(|_| None).collect();
    for (id, words) in output.carriers {
        let i = slots.iter().position(|s| s.id == id).ok_or("the PIOP returned carriers of a slot outside the layout")?;
        if B::wants_carriers(&slots[i].data) {
            carriers[i] = Some(words);
        }
    }
    let t_frontend = t.elapsed().as_secs_f64();
    let after_frontend = ch.narg().len();

    let t = Instant::now();
    let span = crate::timing::span("pcs.open");
    let mut commitments = Vec::with_capacity(slots.len());
    let mut owned = Vec::with_capacity(slots.len());
    for slot in slots {
        commitments.push(slot.commitment);
        owned.push((slot.absorbed, slot.data));
    }
    let batch: Vec<ProverOpening<'_, B>> = claims
        .into_iter()
        .zip(&commitments)
        .zip(owned)
        .zip(carriers)
        .map(|(((claim, commitment), (absorbed, data)), carriers)| ProverOpening { claim, commitment, data, carriers, absorbed })
        .collect();
    // The backends mark each slot's opening (`crate::measure::open_slot`); the last one ends here.
    B::open(key, &mut ch, batch)?;
    crate::measure::openings_done(Some(ch.narg().len()));
    drop(span);
    let t_open = t.elapsed().as_secs_f64();
    let narg = ch.narg().to_vec();
    let sizes = Sizes { commitment: after_commitment, frontend: after_frontend - after_commitment, opening: narg.len() - after_frontend };
    Ok((narg, sizes, ProveTimings { commit: t_commit, frontend: t_frontend, opening: t_open }))
}

/// The verifier's side of [`prove_slots`]: absorb the precommitments it holds (`pre`, from its key or the statement)
/// in layout order, read the per-proof commitments in layout order, run the PIOP verifier (one bit claim per slot),
/// then the backend's verifier, which consumes the transcript and requires exact EOF. Returns the claims in layout
/// order.
pub fn verify_slots<'a, B: Pcs>(
    key: &B::VerifierKey,
    mut ch: VerifierChannel<'a>,
    mut pre: Vec<(SlotId, B::Commitment)>,
    piop: impl FnOnce(&mut VerifierChannel<'a>) -> Result<Vec<BitClaim>>,
) -> Result<(Vec<BitClaim>, VerifyTimings)> {
    let layout = key.layout();
    let proof = layout.slots().iter().filter(|s| s.lifetime == Lifetime::Proof).map(|s| s.id);
    check_slots(&layout, proof.clone(), pre.iter().map(|(slot, _)| *slot))?;
    let order = |id: SlotId| layout.slots().iter().position(|s| s.id == id);
    pre.sort_by_key(|(id, _)| order(*id));
    let mut slots: Vec<(SlotId, B::Commitment, Absorbed)> = Vec::with_capacity(layout.slots().len());
    for (id, commitment) in pre {
        let absorbed = absorb_precommitment::<B>(&mut ch, id, &commitment)?;
        slots.push((id, commitment, absorbed));
    }
    // R2 item 6: the commitments made in the proof, decoded against the verifier's own layout.
    for slot in proof {
        let (commitment, absorbed) = B::receive_commitment(key, &mut ch, slot)?;
        slots.push((slot, commitment, absorbed));
    }
    slots.sort_by_key(|(id, _, _)| order(*id));
    let mut commitments = Vec::with_capacity(slots.len());
    let mut tokens = Vec::with_capacity(slots.len());
    for (_, commitment, absorbed) in slots {
        commitments.push(commitment);
        tokens.push(absorbed);
    }

    let t = Instant::now();
    let claims = claims_in_layout_order(&layout, piop(&mut ch)?)?;
    let t_frontend = t.elapsed().as_secs_f64();

    // R1: the opening, on the same transcript, of the PIOP's claims.
    let t = Instant::now();
    let batch: Vec<VerifierOpening<'_, B>> = claims
        .iter()
        .zip(&commitments)
        .zip(tokens)
        .map(|((claim, commitment), absorbed)| VerifierOpening { claim: claim.clone(), commitment, absorbed })
        .collect();
    B::verify(key, ch, batch)?;
    let t_open = t.elapsed().as_secs_f64();
    Ok((claims, VerifyTimings { frontend: t_frontend, opening: t_open }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtable::NO_TABLE;

    /// A probe: a trace size of 2^32 + 20, or any n above N_LIMIT, is refused, never read as n mod 2^32;
    /// in range, n is admitted exactly when the backend has rows for 2^(n+1) and 2^(n+2) carriers: every registered
    /// backend, against its certified rows (Akita 2^18..2^32, binary WHIR 2^15..2^32, flock 2^15..2^31).
    #[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
    #[test]
    fn trace_sizes_above_every_layout_are_refused() {
        struct Admits;
        impl WithBackend for Admits {
            type Output = ();
            fn run<B: Pcs>(self) {
                for n in [(1usize << 32) + 20, (1 << 32) + 17, usize::MAX, usize::MAX - 1, N_LIMIT + 1] {
                    assert!(!admits_n::<B>(n), "{}: n = {n}", B::ID);
                }
                let (lo, hi) = match B::ID {
                    BackendId::Akita => (18, 32),
                    BackendId::BinaryWhir => (15, 32),
                    BackendId::Ligerito => (15, 31),
                };
                for n in 0..=N_LIMIT + 1 {
                    let expected = n >= N_MIN && n + 1 >= lo && n + 2 <= hi;
                    assert_eq!(admits_n::<B>(n), expected, "{}: n = {n}", B::ID);
                }
            }
        }
        for n in [(1usize << 32) + 20, (1 << 32) + 17, usize::MAX, usize::MAX - 1, N_LIMIT + 1] {
            assert!(trace_log_carriers(n, NO_TABLE, NO_TABLE).is_err(), "n = {n}");
        }
        assert_eq!(trace_log_carriers(20, NO_TABLE, NO_TABLE).unwrap(), 21);
        assert_eq!(trace_log_carriers(N_LIMIT, NO_TABLE, NO_TABLE).unwrap(), N_LIMIT as u32 + 1);
        assert!(!registered().is_empty());
        for id in registered() {
            dispatch(id, Admits).unwrap();
        }
    }

    /// A precommitment is absorbed with its slot id (mutant M17; J4m's slot binding rests on it):
    /// one commitment bound for two slots leaves two transcript states, and for one slot twice, one. The default
    /// backend's commitment of a program slot of 2^19 carriers.
    #[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
    #[test]
    fn a_precommitment_is_absorbed_with_its_slot_id() {
        use crate::protocol::ProverTr;
        let spec = |id, role, lifetime| SlotSpec { id: SlotId(id), role, lifetime, log_carriers: 19, live_carriers: None };
        let layout = Layout::new(vec![spec(2, Role::Program, Lifetime::Preprocessed), spec(0, Role::Trace, Lifetime::Proof)]).unwrap();
        let scratch = std::env::temp_dir().join(format!("binary-jolt-seam-slot-id-{}", std::process::id()));
        let env = KeyEnv { scratch: &scratch };
        let pk = DefaultPcs::prover_key(&DefaultPcs::params(&layout).unwrap(), &env).unwrap();
        let words: Vec<u128> = (0..1u128 << 19).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 5).collect();
        let (c, _) = DefaultPcs::commit(&pk, SlotInput::new(SlotId(2), Carriers::Borrowed(&words))).unwrap();
        let next = |slot: SlotId| {
            let mut ch = crate::protocol::jt::prover(b"magnetar-seam-test/slot id");
            let _ = absorb_precommitment::<DefaultPcs>(&mut ch, slot, &c).unwrap();
            ch.challenges(2)
        };
        assert_ne!(next(SlotId(2)), next(SlotId(1)), "the slot id is not absorbed with the precommitment");
        assert_eq!(next(SlotId(2)), next(SlotId(2)));
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// `alongside` runs the preparations as jobs of the prover's pool, ignores their outcome (a panic included), and
    /// returns `f`'s value: called from a worker of another pool and from one of the prover pool's own.
    #[test]
    fn alongside_runs_the_preparations_on_the_prover_pool() {
        let ran = std::sync::atomic::AtomicUsize::new(0);
        let preparations = || -> Vec<Preparation<'_>> {
            vec![
                Box::new(|| {
                    ran.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }),
                Box::new(|| panic!("a preparation's panic is ignored")),
            ]
        };
        let value = crate::workers::pins::on_the_pool(&["pcs::seam::alongside"], || alongside(preparations(), || 7));
        assert_eq!(value, 7);
        let value = crate::workers::install("pcs::seam::tests", || crate::workers::pins::on_the_pool(&["pcs::seam::alongside"], || alongside(preparations(), || 8)));
        assert_eq!(value, 8);
        assert_eq!(ran.load(std::sync::atomic::Ordering::Relaxed), 2, "each preparation ran once");
    }

    /// `alongside` inside a one-worker pool with a preparation returns (the preparations run after `f`
    /// on the same worker). Scoped threads that each waited on an `install` of that pool hung: the pool's only worker
    /// waited for them.
    #[test]
    fn alongside_on_a_one_worker_pool_returns() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let ran = std::sync::atomic::AtomicUsize::new(0);
            let value = one.install(|| {
                let job = || -> Preparation<'_> {
                    Box::new(|| {
                        ran.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    })
                };
                alongside_on(&one, "pcs::seam::tests::one_worker", vec![job(), job()], || 5)
            });
            let _ = tx.send((value, ran.load(std::sync::atomic::Ordering::Relaxed)));
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(120)).expect("alongside hung on a one-worker pool");
        assert_eq!(got, (5, 2));
    }
}
