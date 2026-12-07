//! Flock's binary Ligerito as a magnetar PCS backend (J7f; experimental, not admitted). The vendored fork
//! (`third-party/flock-d5050a6b`, upstream succinctlabs/flock @ d5050a6b plus F2b and D4) commits a slot's carriers
//! and opens its bit claim through the ring switch and the split-GF(2^256) Ligerito recursion, entirely on magnetar's
//! transcript.
//!
//! **Field and bit order** need no conversion: Flock's `F128 { lo, hi }` is K in the GHASH polynomial basis, and its
//! packing (bit r of word i is bit 128 i + r) is P's. A bit claim G~(r) = v maps to Flock's ring-switched claim at
//! `x_outer = r[6..]` with claim-check weights `eq(r[0..6], ·)`.
//!
//! **Commitment** ([`FlockCommitment`]): the Merkle cap of the L0 tree (SHA-256, 2^c hashes) at the row's cap depth,
//! encoded as `[slot id, log2 N] ‖ cap`. With **F1** (slim, fast): right after the cap, two points z_a, z_b ∈ K^log N
//! are drawn in one squeeze and the prover sends y = P̂(z_a), P̂(z_b) (the packed multilinear, `p_hat`), before the
//! PIOP's first challenge; the opening proves them as two packed-direct claims. This binds the commitment to one
//! member of its Johnson list before the frontend runs (review M2/G1).
//!
//! **Opening** (`schedule.rs`, `challenger.rs`): Flock's prover runs against a challenger that follows the slot's
//! schedule op by op (public absorbs, messages, squeezes, grinds). The level openings (queried rows and capped Merkle
//! paths) are then written as hints, one per level, each against the absorbed cap that authenticates it. The
//! verifier replays the schedule on the transcript (phase 1), reads the hints, rebuilds Flock's proof object and runs
//! Flock's verifier against the replay (phase 2), then requires exact EOF.
//!
//! **Hints and what checks them:** level l's opened rows (Q_l × 2^k_l words) against its cap by the leaf hashes, and
//! the capped paths (Q_l × (log2 n_l − c_l) hashes) against the same cap; L0's cap is the slot's commitment, level
//! l >= 1's is a message of the opening. Every hint byte is checked; their lengths are fixed by the row.
//!
//! **Profiles** (`params.rs`): `FlockSlim`, `FlockFast` (Johnson, F1 + F2b) and `FlockUd` (P-UD, unique decoding),
//! all with the flock review's D1-D6 as they apply and derived at 129 (`docs/flock-backend.md`). Precommitted slots are admitted
//! under every profile: F1 binds per-proof slots, and under slim and fast a precommitment is bound when it is committed
//! (W-C1, [`precommitment_points_of`]); P-UD's list has one member. The round message after the final fold, which Flock's verifier never
//! checks (flock review m5), is not sent ([`schedule::Op::Unsent`]).

pub mod challenger;
pub mod params;
pub mod schedule;
pub mod sites;
#[cfg(test)]
mod tests;

use self::challenger::{from_flock, to_flock, ProverChallenger, PublicValues, ReplayChallenger};
use self::params::{ProfileKind, SlotRow, LOG_PACKING};
use self::schedule::{LevelShape, MsgKind, Op};
use super::channel::{Absorbed, ProverChannelExt, VerifierChannelExt};
use super::*;
use crate::protocol::{zero, K};
use crate::zkvm::statement::digest_framed;
use flock_core::field::{F128, F256};
use flock_core::merkle::{cap_layer, hash_leaf, verify_merkle_proof_capped, Hash, HashKind};
use flock_core::pcs::ligerito::{FinalProof, LigeritoProof, RecursiveProof, SumcheckMessage256};
use flock_core::pcs::ring_switch::RingSwitchProof;
use flock_core::pcs::{
    commit as flock_commit, open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding,
    verify_opening_batch_ligerito_mixed_with_grinding, BatchOpeningProofLigerito, DirectEqInd, PackedDirectClaim,
    PackedDirectClaimRef,
};
use flock_core::zerocheck::PaddingSpec;
use rayon::prelude::*;
use std::marker::PhantomData;
use std::panic::{catch_unwind, AssertUnwindSafe};

// The verifier turns Flock's panics on malformed proofs into rejections with `catch_unwind` (flock review m7); under
// `panic = "abort"` they would abort the process instead (the flock review, Phase 2).
#[cfg(panic = "abort")]
compile_error!("pcs::flock needs panic = \"unwind\": its verifier catches Flock's panics on malformed proofs");

/// The fork the backend links: upstream pin and magnetar's changes (third-party/flock-d5050a6b/FORK.md).
pub const FORK: &[u8] = b"succinctlabs/flock d5050a6baaccec3270c0609dd74c9f8d75dd5f24 + magnetar fork: F2b (D2), D4, factored EqPoint combine";
/// The transcript mapping (schedule.rs, challenger.rs): its version enters the protocol identity.
pub const TRANSCRIPT: &[u8] =
    b"magnetar-flock-schedule-v5: public labels/cap/F1 answers, K messages, cap byte strings, jt grinds, level hints, final round message unsent, target derived (not sent); precommitments: points from their own transcript over the slot (backend, profile, role, size, row) and the cap, answers in the encoding";
/// The analysis the rows are certified under (the identity pins the analysis, not the TOML's target).
pub const ANALYSIS: &[u8] = b"derive 129 / certify 128 per round with grinding; sites: docs/flock-backend.md; precommitments at slot-local points; per-squeeze-run check, transport PoW 8; MCA: BCGM25 Thm 5 (Johnson), BCIKS20 Thm 4.1 (UD); list L = 1/(2 eta sqrt(rho))";

/// A profile of the backend, as a type (the verifier picks it from its parameter set).
pub trait Profile: Send + Sync + 'static {
    const KIND: ProfileKind;
}

pub struct Slim;
pub struct Fast;
pub struct Ud;

impl Profile for Slim {
    const KIND: ProfileKind = ProfileKind::Slim;
}
impl Profile for Fast {
    const KIND: ProfileKind = ProfileKind::Fast;
}
impl Profile for Ud {
    const KIND: ProfileKind = ProfileKind::Ud;
}

/// The backend under profile `P`.
pub struct Flock<P: Profile>(PhantomData<P>);
pub type FlockSlim = Flock<Slim>;
pub type FlockFast = Flock<Fast>;
pub type FlockUd = Flock<Ud>;
/// The flock profile the backend selection runs (`pcs::select`: backend byte 2, and the default under
/// `MAGNETAR_PCS=flock`): slim, the profile with the smallest proofs (L0 rate 1/4, as WHIR's default rate). Fast and P-UD (the
/// conservative-assumptions option) are proved and verified by naming their types (`e2e_bench --pcs flock-fast|flock-ud`).
pub type DefaultFlock = FlockSlim;

/// The certified rows of one layout.
#[derive(Clone, Debug)]
pub struct FlockParams {
    pub kind: ProfileKind,
    pub layout: Layout,
    /// One row per slot, in layout order.
    pub rows: Vec<(SlotId, SlotRow)>,
}

impl FlockParams {
    pub fn row(&self, slot: SlotId) -> PcsResult<&SlotRow> {
        self.rows.iter().find(|(id, _)| *id == slot).map(|(_, row)| row).ok_or(PcsError::Reject("a slot outside the layout"))
    }
}

/// Both keys: the parameters and the identity they name (Flock is transparent).
#[derive(Clone, Debug)]
pub struct FlockKey {
    pub params: FlockParams,
    identity: PcsIdentity,
}

impl PcsKey for FlockKey {
    fn layout(&self) -> Layout {
        self.params.layout.clone()
    }
    fn identity(&self) -> PcsIdentity {
        self.identity
    }
}

/// F1's points and answers for one slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ood {
    pub points: [Vec<K>; 2],
    pub values: [K; 2],
}

/// A slot's commitment: its L0 cap; under the Johnson profiles also two out-of-domain points and answers. For a
/// per-proof slot (F1 = D1) they are exchanged on the proof's transcript right after the cap and are not part of the
/// encoding; for a precommitted slot (W-C1, option (a)) the points come from a transcript of their own over the slot
/// and the cap ([`precommitment_points`]) and the answers are part of the encoding, which the seam absorbs before any
/// challenge of a proof that uses it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlockCommitment {
    pub slot: SlotId,
    pub log_carriers: u32,
    pub cap: Vec<Hash>,
    pub ood: Option<Ood>,
    /// Committed before the proof (any profile): the encoding names the slot's role, not its slot id, so one
    /// precommitment serves every layout with a slot of that role and size; under a Johnson profile its answers follow.
    pub precommitted: bool,
    pub role: Role,
}

/// What the opening needs: Flock's codeword and Merkle tree; the carriers until F1's answers are computed when the
/// commitment took them; F1's points and answers.
pub struct FlockData {
    slot: SlotId,
    flock: flock_core::pcs::ProverData,
    carriers: Option<Vec<u128>>,
    ood: Option<Ood>,
}

/// P's words as Flock's F128, in place.
fn as_flock(words: &[u128]) -> &[F128] {
    const _: () = {
        assert!(std::mem::size_of::<u128>() == std::mem::size_of::<F128>());
        assert!(std::mem::align_of::<u128>() == std::mem::align_of::<F128>());
        assert!(cfg!(target_endian = "little"));
    };
    // SAFETY: u128 and F128 {lo: u64, hi: u64} (repr(C), align 16) have the same size and alignment, every bit pattern
    // is valid for both, and on a little-endian target the low half of a u128 comes first, as `lo`.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const F128, words.len()) }
}

/// `words` as a Vec of F128, without a copy (same layout as [`as_flock`]).
fn into_flock(words: Vec<u128>) -> Vec<F128> {
    let mut words = std::mem::ManuallyDrop::new(words);
    // SAFETY: as `as_flock`; the allocation's layout (size 16 n, align 16) is the same for both element types.
    unsafe { Vec::from_raw_parts(words.as_mut_ptr() as *mut F128, words.len(), words.capacity()) }
}

/// P̂(z) = Σ_w eq(z, w) P[w] for two points at once (P[w] read as K, w little-endian in z), from the carriers in place
/// or read by range in blocks: the eq table of z factors into a low and a high half.
pub fn p_hat(carriers: &Carriers<'_>, za: &[K], zb: &[K]) -> PcsResult<[K; 2]> {
    let log = za.len();
    if zb.len() != log || carriers.len() != 1usize << log {
        return Err(PcsError::Witness("F1 points do not match the slot".into()));
    }
    let low = log.min(12);
    let group_bits = low.min(4);
    let eq = crate::field::eq::eq_table;
    let (la, lb) = (eq(&za[..low]), eq(&zb[..low]));
    let (ga, gb) = (eq(&za[group_bits..low]), eq(&zb[group_bits..low]));
    let (ha, hb) = (eq(&za[low..]), eq(&zb[low..]));
    let block = 1usize << low;
    let group = 1usize << group_bits;
    let evaluate = |hi: usize, words: &[u128]| {
        use crate::field::simd::{V, Wide};
        let (mut a, mut b) = (Wide::zero(), Wide::zero());
        for (j, chunk) in words.chunks_exact(group).enumerate() {
            // Summing the low eq weights of a complete group gives one.
            if chunk[1..].iter().all(|&w| w == chunk[0]) {
                if chunk[0] != 0 {
                    let x = V::of(K::from_raw(chunk[0]));
                    a.madd2(x, V::of(ga[j]));
                    b.madd2(x, V::of(gb[j]));
                }
            } else {
                let start = j * group;
                for ((&word, &wa), &wb) in chunk.iter().zip(&la[start..]).zip(&lb[start..]) {
                    let x = V::of(K::from_raw(word));
                    a.madd2(x, V::of(wa));
                    b.madd2(x, V::of(wb));
                }
            }
        }
        [a.get() * ha[hi], b.get() * hb[hi]]
    };
    let add = |a: [K; 2], b: [K; 2]| [a[0] + b[0], a[1] + b[1]];
    let words: &[u128] = match carriers {
        Carriers::Borrowed(words) => words,
        Carriers::Owned(words) => words,
        Carriers::Ranged(source) => {
            return (0..ha.len()).into_par_iter().map_init(
                || vec![0; block],
                |words, hi| {
                    source.read(hi * block, words)?;
                    Ok(evaluate(hi, words))
                },
            ).try_reduce(|| [zero(); 2], |a, b| Ok(add(a, b)));
        }
    };
    Ok(words.par_chunks_exact(block).enumerate().map(|(hi, chunk)| evaluate(hi, chunk)).reduce(|| [zero(); 2], add))
}

fn layout_bytes(layout: &Layout) -> Vec<u8> {
    let mut out = Vec::new();
    for s in layout.slots() {
        out.push(s.id.0);
        out.extend_from_slice(&s.log_carriers.to_le_bytes());
        out.push(lifetime_code(s.lifetime));
        out.extend_from_slice(format!("{:?}", s.role).as_bytes());
        out.push(0);
    }
    out
}

/// The first byte of a precommitment's encoding `[PRE_HEADER, role, log2 N] ‖ cap (‖ y_a ‖ y_b)`; a per-proof
/// commitment's is `[slot id, log2 N] ‖ cap`. Which one a slot uses comes from the key's layout, never from the bytes.
const PRE_HEADER: u8 = 0xF7;

/// A commitment's header ([`crate::pcs::commitment_header`]): `[slot, log2 N]`, or `[PRE_HEADER, role, log2 N]`.
fn header(spec: (SlotId, Role, bool), log_carriers: u32) -> Vec<u8> {
    crate::pcs::commitment_header(spec, (None, PRE_HEADER), &[log_carriers as u8])
}

/// The transcript a precommitted slot's out-of-domain points are squeezed from (W-C1).
const PRECOMMITMENT_OOD: &[u8] = b"magnetar/pcs/flock/precommitment-ood";

/// Whether `slot` is precommitted under a Johnson profile (its binding answers are part of its commitment).
fn bound_at_commit(params: &FlockParams, slot: SlotId) -> PcsResult<bool> {
    let spec = params.layout.slot(slot).ok_or(PcsError::Reject("a slot outside the layout"))?;
    Ok(params.row(slot)?.f1 && spec.lifetime != Lifetime::Proof)
}

/// W-C1, option (a): a precommitted slot's two out-of-domain points, z_a ‖ z_b = one `challenge_k(2 log N)` of a
/// transcript of their own over the slot alone ([`precommitment_points_of`]). A random oracle on (slot, cap), fixed when
/// the slot is committed, before any proof that uses it, as F1's points are fixed before the PIOP's first challenge;
/// the site is F1's (`sites::precommitment_site`).
pub fn precommitment_points(key: &FlockKey, slot: SlotId, cap: &[Hash]) -> PcsResult<[Vec<K>; 2]> {
    let spec = key.params.layout.slot(slot).ok_or(PcsError::Reject("a slot outside the layout"))?;
    precommitment_points_of(key.params.kind, spec.role, key.params.row(slot)?, cap)
}

/// The points of a precommitted slot from slot-local data only (J10.3): the backend id, the profile, the
/// slot's role, its size and row descriptor, and its whole cap; never the layout (the trace's size, the other slots),
/// so one precommitment serves every layout with a slot of that role and size.
pub fn precommitment_points_of(kind: ProfileKind, role: Role, row: &SlotRow, cap: &[Hash]) -> PcsResult<[Vec<K>; 2]> {
    let descriptor = row.descriptor().map_err(PcsError::Setup)?;
    let slot = digest_framed(
        b"magnetar/pcs/flock/precommitted-slot-v2",
        &[
            &[BackendId::Ligerito as u8],
            kind.name().as_bytes(),
            format!("{role:?}").as_bytes(),
            &row.log_carriers.to_le_bytes(),
            &descriptor,
        ],
    );
    // Reached by the verifier too (its `decode` and its opening).
    let mut ch = crate::protocol::jt::precommitment(PRECOMMITMENT_OOD);
    ch.absorb_public(&slot);
    ch.absorb_public(cap.as_flattened());
    let log = row.log_carriers as usize;
    let z = ch.challenge_k(2 * log)?;
    Ok([z[..log].to_vec(), z[log..].to_vec()])
}

/// A binding answer (F1 or W-C1) as Flock's packed-direct claim. Its eq basis rides factored (the fork's EqPoint in the
/// general combine: two √L tables instead of a 2^L-word table per claim, 2 × 4 GiB at 2^28 carriers); with
/// MAGNETAR_FLOCK_DENSE_F1 set (benchmarks only, the A/B knob, as Flock's FLOCK_NO_VIRTUAL_B) the dense table as
/// before. The proof bytes are the same either way.
fn packed_direct_claim(point: Vec<F128>, value: F128) -> PackedDirectClaim {
    let eq_ind = if std::env::var_os("MAGNETAR_FLOCK_DENSE_F1").is_some() {
        DirectEqInd::Dense(flock_multilinear::eq_table(&point, F128::ONE, flock_multilinear::IndexOrder::LowToHigh))
    } else {
        DirectEqInd::EqPoint(point.clone())
    };
    PackedDirectClaim { point, value, eq_ind }
}

/// The squeeze runs of [`Pcs::sites`], row by row: the runs (indices into the second vector) each site row's rounds
/// belong to, and each run's proof of work. A binding site (F1 or W-C1) is a run of its own, on the slot's
/// commitment; the opening's runs follow per slot. Rows sharing a run add their errors in it (J3's per-run check).
pub fn site_runs(params: &FlockParams) -> PcsResult<(Vec<Vec<usize>>, Vec<u32>)> {
    let (mut rows, mut grinds) = (Vec::new(), Vec::new());
    for (slot, row) in &params.rows {
        if row.f1 || bound_at_commit(params, *slot)? {
            rows.push(vec![grinds.len()]);
            grinds.push(0);
        }
        let (site_rows, run_grinds) = sites::opening_runs(&slot_schedule(row, row.f1));
        let base = grinds.len();
        rows.extend(site_rows.into_iter().map(|runs| runs.into_iter().map(|r| base + r).collect::<Vec<_>>()));
        grinds.extend(run_grinds);
    }
    Ok((rows, grinds))
}

/// The schedule of `row`'s opening, with the F1 claims the commitment carries.
fn slot_schedule(row: &SlotRow, ood: bool) -> Vec<Op> {
    schedule::opening(row, if ood { 2 } else { 0 })
}

/// Hint bytes of one level opening: the rows, then the paths, fixed width.
fn encode_level(shape: &LevelShape, rows: &[Vec<F128>], paths: &[Hash]) -> PcsResult<Vec<u8>> {
    if rows.len() != shape.queries || rows.iter().any(|r| r.len() != shape.lanes) || paths.len() != shape.queries * shape.path_len() {
        return Err(PcsError::Witness("a level opening of the wrong shape".into()));
    }
    let mut out = Vec::with_capacity(shape.hint_len());
    for row in rows {
        for v in row {
            out.extend_from_slice(&from_flock(*v).to_raw().to_le_bytes());
        }
    }
    out.extend_from_slice(paths.as_flattened());
    Ok(out)
}

fn decode_level(shape: &LevelShape, bytes: &[u8]) -> PcsResult<(Vec<Vec<F128>>, Vec<Hash>)> {
    if bytes.len() != shape.hint_len() {
        return Err(PcsError::Decode("a level opening of the wrong length"));
    }
    let (rows, paths) = bytes.split_at(16 * shape.lanes * shape.queries);
    let word = |c: &[u8]| to_flock(K::from_raw(u128::from_le_bytes(c.try_into().expect("16 bytes"))));
    let rows = rows.chunks_exact(16 * shape.lanes).map(|r| r.chunks_exact(16).map(word).collect()).collect();
    let paths = paths.chunks_exact(32).map(|c| c.try_into().expect("32 bytes")).collect();
    Ok((rows, paths))
}

/// The query positions of level `level` from its drawn words, as Flock's verifier derives them (stratified sampling,
/// `ligerito.rs` `queries_from_words`): query j's top c_j bits are its stratum, its low d − c_j bits the word's.
fn level_positions(row: &SlotRow, shape: &LevelShape, level: usize, words: &[F128]) -> PcsResult<Vec<usize>> {
    let sched = row.verifier.stratified.get(level).ok_or(PcsError::Reject("a level without its query schedule"))?;
    let d = shape.log_block;
    if sched.log_block_len != d || sched.queries() != shape.queries || words.len() != shape.queries {
        return Err(PcsError::Reject("a level's queries of the wrong shape"));
    }
    Ok(sched
        .query_strata()
        .zip(words)
        .map(|((c, stratum), w)| {
            let low = d - c;
            (stratum << low) | ((w.lo as usize) & ((1usize << low) - 1))
        })
        .collect())
}

/// The check a level's hint passes against the data that authenticates it (J1-f2's hint rule), run as the hint is
/// read: the hint has the row's fixed length, and every opened row hashes (SHA-256, the row's 2^k words) to a leaf
/// whose capped path reaches the absorbed cap at the query's position. `cap_at` is where the cap starts in the absorbed
/// data: after `[slot, log2 N]` (or a precommitment's `[PRE_HEADER, role, log2 N]`) in L0's commitment, at 0 in a recursive level's cap message. Any changed byte of a
/// row or a path, or a byte more or less, fails it.
fn level_check(shape: LevelShape, positions: Vec<usize>, cap_at: usize) -> impl Fn(&[u8], &[u8]) -> bool {
    move |absorbed: &[u8], hint: &[u8]| {
        let cap_len = 32usize << shape.cap_depth;
        if hint.len() != shape.hint_len() || absorbed.len() < cap_at + cap_len || positions.len() != shape.queries {
            return false;
        }
        let hash = |c: &[u8]| -> Hash { c.try_into().expect("32 bytes") };
        let cap: Vec<Hash> = absorbed[cap_at..cap_at + cap_len].chunks_exact(32).map(hash).collect();
        let (row_len, path_len) = (16 * shape.lanes, 32 * shape.path_len());
        let (rows, paths) = hint.split_at(row_len * shape.queries);
        positions.iter().enumerate().all(|(j, &position)| {
            let leaf = hash_leaf(&rows[j * row_len..(j + 1) * row_len], HashKind::Sha256);
            let path: Vec<Hash> = paths[j * path_len..(j + 1) * path_len].chunks_exact(32).map(hash).collect();
            verify_merkle_proof_capped(&cap, 1usize << shape.log_block, &leaf, position, &path, HashKind::Sha256)
        })
    }
}

/// Flock's proof object of one slot from phase 1's records and the level hints.
fn rebuild(ops: &[Op], records: &[challenger::Record], cap: &[Hash], levels: Vec<(Vec<Vec<F128>>, Vec<Hash>)>) -> PcsResult<BatchOpeningProofLigerito> {
    use challenger::Record;
    use schedule::SiteKey;
    let mut s_hat_v = Vec::new();
    let (mut ood_values, mut caps, mut yr, mut halves) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut queries, mut consistency, mut claim_batch, mut transport) = (0usize, 0usize, 0usize, 0usize);
    for (i, (op, record)) in ops.iter().zip(records).enumerate() {
        match (op, record) {
            (Op::Message { kind, .. }, Record::Values(values)) => match kind {
                MsgKind::ShatV => s_hat_v = values.clone(),
                MsgKind::OodValue => ood_values.push(values[0]),
                MsgKind::SumcheckHalf => halves.push(F256::new(values[0], values[1])),
                MsgKind::Yr => yr.push(values[0]),
                MsgKind::Cap { .. } => return Err(PcsError::Decode("a cap as values")),
            },
            // Flock review m5: the final round message, not sent; Flock's verifier reads the replay's zeros and checks nothing.
            (Op::Unsent { len: 2 }, Record::Values(values)) => halves.push(F256::new(values[0], values[1])),
            (Op::Message { kind: MsgKind::Cap { .. }, .. }, Record::Bytes(bytes, _)) => {
                caps.push(bytes.chunks_exact(32).map(|c| c.try_into().expect("32 bytes")).collect::<Vec<Hash>>())
            }
            (Op::Grind { .. }, Record::Grind) => match ops.get(i + 1) {
                Some(Op::Squeeze { site: SiteKey::Queries { .. }, .. }) => queries += 1,
                Some(Op::Squeeze { site: SiteKey::Alpha { .. }, .. }) => consistency += 1,
                Some(Op::Squeeze { site: SiteKey::Transport, .. }) => transport += 1,
                Some(Op::Squeeze { site: SiteKey::RingSwitch, .. }) => {}
                Some(Op::Squeeze { .. }) => claim_batch += 1,
                _ => return Err(PcsError::Decode("a proof of work before no squeeze")),
            },
            (Op::Public(_) | Op::Derived { .. }, Record::Public) | (Op::Squeeze { .. }, Record::Drawn(_)) => {}
            _ => return Err(PcsError::Decode("a record of the wrong kind")),
        }
    }
    if halves.len() % 2 != 0 || levels.len() < 2 {
        return Err(PcsError::Decode("an opening of the wrong shape"));
    }
    let sumcheck_transcript_f256 = halves.chunks_exact(2).map(|h| SumcheckMessage256 { u_0: h[0], u_2: h[1] }).collect();
    let mut levels = levels.into_iter();
    let (rows0, paths0) = levels.next().expect("L0");
    let mut rest: Vec<(Vec<Vec<F128>>, Vec<Hash>)> = levels.collect();
    let (rows_r, paths_r) = rest.pop().expect("the final level");
    let ligerito = LigeritoProof {
        initial_cap: cap.to_vec(),
        initial_proof: RecursiveProof { opened_rows: rows0, merkle_proof: paths0 },
        recursive_caps: caps,
        recursive_proofs: rest.into_iter().map(|(opened_rows, merkle_proof)| RecursiveProof { opened_rows, merkle_proof }).collect(),
        final_proof: FinalProof { yr, opened_rows: rows_r, merkle_proof: paths_r },
        sumcheck_transcript: Vec::new(),
        sumcheck_transcript_f256,
        grinding_nonces: vec![0; queries],
        ood_values,
        fold_grinding_nonces: Vec::new(),
        claim_batch_grinding_nonces: vec![0; claim_batch],
        consistency_batch_grinding_nonces: vec![0; consistency],
    };
    Ok(BatchOpeningProofLigerito {
        ring_switches: vec![RingSwitchProof { s_hat_v, grinding_nonce: 0 }],
        batching_nonces: vec![0; transport],
        ligerito,
    })
}

fn carriers_vec(carriers: Carriers<'_>) -> PcsResult<Vec<F128>> {
    Ok(into_flock(carriers.into_vec()?))
}

impl<P: Profile> Flock<P> {
    /// The level shapes of `row`, checked against the schedule's needs (at least L0 and one recursive level).
    fn shapes(row: &SlotRow) -> Vec<LevelShape> {
        schedule::level_shapes(row)
    }

    /// One slot's opening on the prover's side.
    fn open_slot(key: &FlockKey, ch: &mut ProverChannel, opening: ProverOpening<'_, Self>) -> PcsResult<()> {
        Self::open_slot_with(key, ch, opening, &|ops| ops, None)
    }

    /// [`Self::open_slot`] with the slot's schedule passed through `edit`, and the message of op `tamper` altered
    /// (tests only: the as-run transcript, tamper-and-continue; production passes the identity and `None`).
    fn open_slot_with(
        key: &FlockKey,
        ch: &mut ProverChannel,
        opening: ProverOpening<'_, Self>,
        edit: &dyn Fn(Vec<Op>) -> Vec<Op>,
        tamper: Option<usize>,
    ) -> PcsResult<()> {
        let ProverOpening { claim, commitment, data, carriers, absorbed } = opening;
        let row = key.params.row(claim.slot)?;
        if data.slot != claim.slot || commitment.slot != claim.slot {
            return Err(PcsError::Witness("the opening's slot, commitment and data disagree".into()));
        }
        if claim.point.len() != LOG_PACKING + row.log_carriers as usize {
            return Err(PcsError::Witness("a claim point of the wrong length".into()));
        }
        let words = carriers_vec(carriers.ok_or_else(|| PcsError::Witness("the opening reads the carriers again".into()))?)?;
        if words.len() != 1usize << row.log_carriers {
            return Err(PcsError::Witness("carriers of the wrong length".into()));
        }
        if row.f1 != data.ood.is_some() {
            return Err(PcsError::Witness("F1's answers are missing (send_commitment) or unexpected".into()));
        }
        // The prover data must be the commitment's: Flock's prover observes its own data's cap, so the data of other
        // carriers (a precommitment paired with another commit's data) would leave the schedule; refused here instead.
        if cap_layer(&data.flock.merkle_tree, row.pcs.n_leaves(), row.cap_depth) != commitment.cap.as_slice() {
            return Err(PcsError::Witness("the opening's prover data are not the commitment's (other carriers)".into()));
        }
        let point: Vec<F128> = claim.point.iter().copied().map(to_flock).collect();
        let packed: Vec<PackedDirectClaim> = data
            .ood
            .iter()
            .flat_map(|ood| {
                ood.points.iter().zip(ood.values).map(|(z, y)| packed_direct_claim(z.iter().copied().map(to_flock).collect(), to_flock(y)))
            })
            .collect();
        let packed_values: Vec<F128> = packed.iter().map(|c| c.value).collect();
        let ops = edit(slot_schedule(row, data.ood.is_some()));
        let flock_commitment = flock_core::pcs::Commitment { cap: commitment.cap.clone(), params: row.pcs.clone() };
        let public = PublicValues { cap: &commitment.cap, packed: &packed_values };
        let challenger = ProverChallenger::new(ch, &ops, public);
        #[cfg(test)]
        let challenger = challenger.tampering(tamper);
        #[cfg(not(test))]
        let _ = tamper;
        let mut challenger = challenger;
        let proof = catch_unwind(AssertUnwindSafe(|| {
            open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding(
                words,
                &data.flock,
                &flock_commitment,
                &[&point[6..]],
                &[],
                &packed,
                &PaddingSpec::dense(row.m),
                &row.prover,
                row.grinding,
                &mut challenger,
            )
        }))
        .map_err(|_| PcsError::Witness("Flock's prover left the schedule".into()))?;
        if let Some(why) = challenger.failure() {
            return Err(PcsError::Witness(format!("Flock's prover observed a value other than the commitment's: {why}")));
        }
        if !challenger.finished() {
            return Err(PcsError::Witness("Flock's prover stopped before the schedule's end".into()));
        }
        drop((packed, data));
        // The level openings, each against the cap that authenticates it.
        let caps = challenger.into_caps();
        let shapes = Self::shapes(row);
        let lig = proof.ligerito;
        let mut levels = vec![(lig.initial_proof.opened_rows, lig.initial_proof.merkle_proof)];
        levels.extend(lig.recursive_proofs.into_iter().map(|p| (p.opened_rows, p.merkle_proof)));
        levels.push((lig.final_proof.opened_rows, lig.final_proof.merkle_proof));
        if levels.len() != shapes.len() {
            return Err(PcsError::Witness("Flock's opening has another number of levels".into()));
        }
        for (level, ((rows, paths), shape)) in levels.iter().zip(&shapes).enumerate() {
            let token = if level == 0 {
                &absorbed
            } else {
                caps.iter().find(|(l, _)| *l == level).map(|(_, t)| t).ok_or_else(|| PcsError::Witness("a level without its cap".into()))?
            };
            ch.hint_bytes(token, &encode_level(shape, rows, paths)?)?;
        }
        Ok(())
    }

    /// One slot's opening on the verifier's side, on the live transcript.
    fn verify_slot(key: &FlockKey, ch: &mut VerifierChannel<'_>, opening: VerifierOpening<'_, Self>) -> PcsResult<()> {
        Self::verify_slot_with(key, ch, opening, &|ops| ops)
    }

    /// [`Self::verify_slot`] with the slot's schedule passed through `edit` (tests only; production passes the
    /// identity).
    fn verify_slot_with(
        key: &FlockKey,
        ch: &mut VerifierChannel<'_>,
        opening: VerifierOpening<'_, Self>,
        edit: &dyn Fn(Vec<Op>) -> Vec<Op>,
    ) -> PcsResult<()> {
        let VerifierOpening { claim, commitment, absorbed } = opening;
        let row = key.params.row(claim.slot)?;
        if commitment.slot != claim.slot || claim.point.len() != LOG_PACKING + row.log_carriers as usize {
            return Err(PcsError::Reject("a claim or commitment of another slot"));
        }
        // A commitment handed over as a typed object (a precommitment the caller holds) is the slot's: its role, lifetime
        // and shape are the layout's, as `decode` requires of bytes (the seam absorbed its encoding, which names them).
        let spec = key.params.layout.slot(claim.slot).ok_or(PcsError::Reject("a slot outside the layout"))?;
        if commitment.role != spec.role
            || commitment.precommitted != (spec.lifetime != Lifetime::Proof)
            || commitment.log_carriers != row.log_carriers
            || commitment.cap.len() != 1usize << row.cap_depth
            || (!row.f1 && commitment.ood.is_some())
        {
            return Err(PcsError::Reject("a commitment of another role, lifetime or shape than the slot's"));
        }
        if row.f1 && commitment.ood.is_none() {
            return Err(PcsError::Reject("a Johnson slot without its binding answers"));
        }
        // W-C1: a precommitment's points are the verifier's own, from the slot and the cap.
        if bound_at_commit(&key.params, claim.slot)? {
            let points = precommitment_points(key, claim.slot, &commitment.cap)?;
            if !commitment.precommitted || commitment.ood.as_ref().map(|o| &o.points) != Some(&points) {
                return Err(PcsError::Reject("a precommitment's points are not its cap's"));
            }
        }
        let packed: Vec<(Vec<F128>, F128)> = commitment
            .ood
            .iter()
            .flat_map(|ood| ood.points.iter().zip(ood.values).map(|(z, y)| (z.iter().copied().map(to_flock).collect(), to_flock(y))))
            .collect();
        let packed_values: Vec<F128> = packed.iter().map(|(_, y)| *y).collect();
        let ops = edit(slot_schedule(row, commitment.ood.is_some()));
        let public = PublicValues { cap: &commitment.cap, packed: &packed_values };

        // Phase 1: the transcript.
        let records = challenger::replay(ch, &ops, &public)?;
        let shapes = Self::shapes(row);
        let mut levels = Vec::with_capacity(shapes.len());
        for (level, shape) in shapes.iter().enumerate() {
            // The level's cap: L0's is the slot's commitment (`[slot, log2 N] ‖ cap`, or a precommitment's
            // `[PRE_HEADER, role, log2 N] ‖ cap ‖ answers`), a recursive level's its cap
            // message. The hint is read with the check that binds it to that cap (J1-f2): every opened row hashes to a
            // leaf whose capped path reaches the cap at the query's position.
            let (token, cap_at) = if level == 0 {
                (&absorbed, if commitment.precommitted { 3 } else { 2 })
            } else {
                let token = records
                    .iter()
                    .zip(&ops)
                    .find_map(|(r, op)| match (op, r) {
                        (Op::Message { kind: MsgKind::Cap { level: l }, .. }, challenger::Record::Bytes(_, t)) if *l == level => Some(t),
                        _ => None,
                    })
                    .ok_or(PcsError::Reject("a level without its cap"))?;
                (token, 0)
            };
            let words = records
                .iter()
                .zip(&ops)
                .find_map(|(r, op)| match (op, r) {
                    (Op::Squeeze { site: schedule::SiteKey::Queries { level: l }, .. }, challenger::Record::Drawn(w)) if *l == level => Some(w),
                    _ => None,
                })
                .ok_or(PcsError::Reject("a level without its queries"))?;
            let positions = level_positions(row, shape, level, words)?;
            levels.push(decode_level(shape, &ch.recv_hint(token, level_check(*shape, positions, cap_at))?)?);
        }
        let proof = rebuild(&ops, &records, &commitment.cap, levels)?;

        // Phase 2: Flock's verifier against the replay.
        let flock_commitment = flock_core::pcs::Commitment { cap: commitment.cap.clone(), params: row.pcs.clone() };
        let weights: Vec<F128> = crate::field::eq::eq_table(&claim.point[..6]).into_iter().map(to_flock).collect();
        let point: Vec<F128> = claim.point.iter().copied().map(to_flock).collect();
        let refs: Vec<PackedDirectClaimRef<'_>> = packed.iter().map(|(z, y)| PackedDirectClaimRef { point: z, value: *y }).collect();
        let mut replay = ReplayChallenger::new(&ops, &records, public);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            verify_opening_batch_ligerito_mixed_with_grinding(
                &flock_commitment,
                &[to_flock(claim.value)],
                &[&weights],
                &[&point[6..]],
                &refs,
                &proof,
                &row.verifier,
                row.grinding,
                &mut replay,
            )
        }));
        match outcome {
            Ok(Ok(())) => replay.consistent(),
            Ok(Err(_)) => Err(PcsError::Reject("Flock's verifier rejected the opening")),
            Err(_) => Err(PcsError::Reject("Flock's verifier refused a malformed opening")),
        }
    }
}

impl<P: Profile> Pcs for Flock<P> {
    const ID: BackendId = BackendId::Ligerito;
    type Params = FlockParams;
    type ProverKey = FlockKey;
    type VerifierKey = FlockKey;
    type Commitment = FlockCommitment;
    type ProverData = FlockData;

    fn params(layout: &Layout) -> PcsResult<FlockParams> {
        let kind = P::KIND;
        let mut rows = Vec::new();
        for slot in layout.slots() {
            if slot.live_carriers.is_some() {
                return Err(PcsError::NotAdmitted("length-aware slots are not admitted".into()));
            }
            rows.push((slot.id, SlotRow::new(kind, slot.log_carriers).map_err(PcsError::NotAdmitted)?));
        }
        Ok(FlockParams { kind, layout: layout.clone(), rows })
    }

    fn identity(params: &FlockParams) -> PcsResult<PcsIdentity> {
        let mut geometry = vec![layout_bytes(&params.layout)];
        for (_, row) in &params.rows {
            geometry.push(row.descriptor().map_err(PcsError::Setup)?);
        }
        let parts: Vec<&[u8]> = geometry.iter().map(|g| g.as_slice()).collect();
        Ok(PcsIdentity {
            protocol: digest_framed(b"magnetar/pcs/flock/protocol", &[FORK, TRANSCRIPT, ANALYSIS, params.kind.name().as_bytes(), b"merkle sha256"]),
            geometry: digest_framed(b"magnetar/pcs/flock/geometry", &parts),
            setup: digest_framed(
                b"magnetar/pcs/flock/setup",
                &[b"transparent: additive NTT on the GF(2)-span of {1, x, x^2, ...} in GF(2^128); no public matrix"],
            ),
        })
    }

    /// Both keys re-derive every row from the layout under this profile, as binary WHIR's keys do: the identity hashes
    /// each row's descriptor (its Ligerito security configuration), while the opening reads the row's derived fields
    /// (the verifier's and prover's ladders, the commitment parameters), which a caller's `params` could set apart
    /// from the descriptor (one query fewer at a level under the same identity). The key's rows are then exactly the
    /// certified rows its identity names.
    fn prover_key(params: &FlockParams, _env: &KeyEnv) -> PcsResult<FlockKey> {
        let fresh = Self::params(&params.layout)?;
        Ok(FlockKey { identity: Self::identity(&fresh)?, params: fresh })
    }

    fn verifier_key(params: &FlockParams, env: &KeyEnv) -> PcsResult<FlockKey> {
        Self::prover_key(params, env)
    }

    fn sites(params: &FlockParams, _env: &KeyEnv) -> PcsResult<Vec<Site>> {
        let multi = params.rows.len() > 1;
        let mut out = Vec::new();
        for (slot, row) in &params.rows {
            let prefix = if multi { format!("slot {}: ", slot.0) } else { String::new() };
            if bound_at_commit(params, *slot)? {
                out.push(sites::precommitment_site(row, &prefix));
            } else if row.f1 {
                out.push(sites::f1_site(row, &prefix));
            }
            out.extend(sites::opening_sites(row, &slot_schedule(row, row.f1), &prefix));
        }
        Ok(out)
    }

    fn commit(pk: &FlockKey, input: SlotInput<'_>) -> PcsResult<(FlockCommitment, FlockData)> {
        let row = pk.params.row(input.slot)?;
        if input.carriers.len() != 1usize << row.log_carriers {
            return Err(PcsError::Witness("carriers of the wrong length for the slot".into()));
        }
        let spec = *pk.params.layout.slot(input.slot).ok_or(PcsError::Reject("a slot outside the layout"))?;
        let pre = bound_at_commit(&pk.params, input.slot)?;
        let trace = input.slot == TRACE && spec.role == Role::Trace && spec.lifetime == Lifetime::Proof;
        let mode = std::env::var("MAGNETAR_FLOCK_DEFER_L0").ok();
        let should_defer = |words: &[F128]| {
            trace && match mode.as_deref() {
                Some("0") => false,
                Some("1") => true,
                // Sample the original message while it is in memory. Small L0 trees stay resident.
                _ => row.pcs.codeword_len_f128() >= (1 << 25) && flock_core::pcs::ligerito::likely_indexed_l0(words, row.pcs.num_ntts()),
            }
        };
        let dense = |words: &[u128]| {
            let words = as_flock(words);
            let defer = should_defer(words);
            (flock_commit(words, &row.pcs).1, defer)
        };
        let (mut flock, defer) = match &input.carriers {
            Carriers::Owned(words) => dense(words),
            Carriers::Borrowed(words) => dense(words),
            Carriers::Ranged(source) => {
                let mut defer = false;
                let (_, flock) = flock_core::pcs::commit_from_reader(&row.pcs, |msg| {
                    // SAFETY: the layout and validity equivalence from as_flock applies
                    // in either direction. The encoder lends this slice exclusively.
                    let dst = unsafe { std::slice::from_raw_parts_mut(msg.as_mut_ptr().cast::<u128>(), msg.len()) };
                    let block = 1 << 13;
                    dst.par_chunks_mut(block).enumerate().try_for_each(|(i, words)| source.read(i * block, words))?;
                    defer = should_defer(msg);
                    Ok::<_, PcsError>(())
                })?;
                (flock, defer)
            }
        };
        // Keep the authenticated paths. The opening reconstructs the sampled rows from the original carriers.
        if defer {
            drop(std::mem::take(&mut flock.codeword));
        }
        let cap = cap_layer(&flock.merkle_tree, row.pcs.n_leaves(), row.cap_depth).to_vec();
        // W-C1: a precommitment's points from its cap, and the answers, now.
        let ood = if pre {
            let points = precommitment_points(pk, input.slot, &cap)?;
            let values = p_hat(&input.carriers, &points[0], &points[1])?;
            Some(Ood { points, values })
        } else {
            None
        };
        // F1 on a per-proof slot reads the carriers at `send_commitment`: kept when the commitment owns them.
        let kept = match input.carriers {
            Carriers::Owned(words) if row.f1 && !pre => Some(words),
            _ => None,
        };
        let commitment = FlockCommitment {
            slot: input.slot,
            log_carriers: row.log_carriers,
            cap,
            ood: ood.clone(),
            precommitted: spec.lifetime != Lifetime::Proof,
            role: spec.role,
        };
        Ok((commitment, FlockData { slot: input.slot, flock, carriers: kept, ood }))
    }

    fn encode(commitment: &FlockCommitment) -> PcsResult<Vec<u8>> {
        let mut out = header((commitment.slot, commitment.role, commitment.precommitted), commitment.log_carriers);
        out.extend_from_slice(commitment.cap.as_flattened());
        // A precommitment's answers (Johnson profiles); a per-proof slot's are exchanged on the proof's transcript.
        if commitment.precommitted {
            if let Some(ood) = &commitment.ood {
                for y in ood.values {
                    out.extend_from_slice(&y.to_raw().to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    fn decode(vk: &FlockKey, slot: SlotId, bytes: &[u8]) -> PcsResult<FlockCommitment> {
        let outside = |_| PcsError::Decode("a commitment of a slot outside the layout");
        let row = vk.params.row(slot).map_err(outside)?;
        let spec = *vk.params.layout.slot(slot).ok_or(PcsError::Decode("a commitment of a slot outside the layout"))?;
        let bound = bound_at_commit(&vk.params, slot).map_err(outside)?;
        let precommitted = spec.lifetime != Lifetime::Proof;
        let header = header((slot, spec.role, precommitted), row.log_carriers);
        let cap_len = 32usize << row.cap_depth;
        let answers = if bound { 32 } else { 0 };
        if bytes.len() != header.len() + cap_len + answers || bytes[..header.len()] != header[..] {
            return Err(PcsError::Decode("not the slot's commitment"));
        }
        let body = &bytes[header.len()..];
        let cap: Vec<Hash> = body[..cap_len].chunks_exact(32).map(|c| c.try_into().expect("32 bytes")).collect();
        // A precommitment's points are derived again from its cap, never read.
        let ood = if bound {
            let word = |c: &[u8]| K::from_raw(u128::from_le_bytes(c.try_into().expect("16 bytes")));
            let values = [word(&body[cap_len..cap_len + 16]), word(&body[cap_len + 16..])];
            let points = precommitment_points(vk, slot, &cap).map_err(|_| PcsError::Decode("a precommitment's points"))?;
            Some(Ood { points, values })
        } else {
            None
        };
        Ok(FlockCommitment { slot, log_carriers: row.log_carriers, cap, ood, precommitted, role: spec.role })
    }

    fn send_commitment(
        pk: &FlockKey,
        ch: &mut ProverChannel,
        commitment: &FlockCommitment,
        data: &mut FlockData,
        carriers: Option<&Carriers<'_>>,
    ) -> PcsResult<Absorbed> {
        if commitment.precommitted || pk.params.layout.slot(commitment.slot).is_some_and(|s| s.lifetime != Lifetime::Proof) {
            return Err(PcsError::Witness("a precommitted slot is the seam's to absorb, not sent".into()));
        }
        let token = ch.send_bytes(&Self::encode(commitment)?);
        let row = pk.params.row(commitment.slot)?;
        if row.f1 {
            // F1: two points from one squeeze, then the answers, before anything else draws a challenge.
            let log = row.log_carriers as usize;
            let z = ch.challenge_k(2 * log)?;
            let (za, zb) = z.split_at(log);
            let kept = data.carriers.take();
            let values = match (carriers, kept) {
                (Some(lent), _) => p_hat(lent, za, zb)?,
                (None, Some(words)) => p_hat(&Carriers::Owned(words), za, zb)?,
                (None, None) => return Err(PcsError::Witness("F1 needs the carriers".into())),
            };
            ch.send_k(&values);
            data.ood = Some(Ood { points: [za.to_vec(), zb.to_vec()], values });
        }
        data.carriers = None;
        Ok(token)
    }

    fn receive_commitment(vk: &FlockKey, ch: &mut VerifierChannel<'_>, slot: SlotId) -> PcsResult<(FlockCommitment, Absorbed)> {
        if vk.params.layout.slot(slot).is_some_and(|s| s.lifetime != Lifetime::Proof) {
            return Err(PcsError::Reject("a precommitted slot is absorbed by the seam, not received"));
        }
        let (bytes, token) = ch.recv_bytes()?;
        let mut commitment = Self::decode(vk, slot, &bytes)?;
        let row = vk.params.row(slot)?;
        if row.f1 {
            let log = row.log_carriers as usize;
            let z = ch.challenge_k(2 * log)?;
            let values = ch.recv_k(2)?;
            commitment.ood = Some(Ood { points: [z[..log].to_vec(), z[log..].to_vec()], values: [values[0], values[1]] });
        }
        Ok((commitment, token))
    }

    fn wants_carriers(_data: &FlockData) -> bool {
        true
    }

    fn open(pk: &FlockKey, ch: &mut ProverChannel, batch: Vec<ProverOpening<'_, Self>>) -> PcsResult<()> {
        if batch.len() != pk.params.rows.len() {
            return Err(PcsError::Witness("one opening per slot".into()));
        }
        for (opening, (slot, _)) in batch.into_iter().zip(&pk.params.rows) {
            if opening.claim.slot != *slot {
                return Err(PcsError::Witness("openings out of layout order".into()));
            }
            crate::runtime::measure::open_slot(slot.0, Some(ch.narg().len()));
            Self::open_slot(pk, ch, opening)?;
        }
        // Flock's process-global scratch pool keeps up to 48 of the prove's buffers for the next prove (the L0
        // codeword, b_combined, ...; GiB-scale at 2^28 carriers). Between magnetar's proofs they would sit idle under
        // the next proof's PIOP and add to its peak: release them once the opening is done (the flock review's Phase 2 memory
        // follow-up). Proof bytes are unchanged; the next prove faults its pages in again.
        flock_core::scratch::clear();
        Ok(())
    }

    fn verify(vk: &FlockKey, mut ch: VerifierChannel<'_>, batch: Vec<VerifierOpening<'_, Self>>) -> PcsResult<()> {
        if batch.len() != vk.params.rows.len() {
            return Err(PcsError::Reject("one opening per slot"));
        }
        for (opening, (slot, _)) in batch.into_iter().zip(&vk.params.rows) {
            if opening.claim.slot != *slot {
                return Err(PcsError::Reject("openings out of layout order"));
            }
            Self::verify_slot(vk, &mut ch, opening)?;
        }
        ch.finish().map_err(|_| PcsError::Decode("trailing bytes after the opening"))
    }
}
