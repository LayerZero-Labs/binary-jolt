//! Bind per-slot commitments, run the execution proof and open each slot on the same transcript.

use super::channel::Absorbed;
use super::*;
use std::time::Instant;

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
