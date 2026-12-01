//! Binary WHIR behind J1's [`Pcs`] trait (J7w; experimental, non-admitted): Plonky3's additive-domain WHIR
//! with the deferred bit ring switch, vendored at `third-party/plonky3-0d803737` (MIT OR Apache-2.0, a four-change
//! local diff), on binary-jolt's transcript. The design note is `docs/notes/binary-whir-backend.md`; the soundness
//! argument is the WHIR adaptation note (`docs/notes/binary-whir-adaptation.md`), the protocol as implemented
//! covered by Lemma A and Lemma O4″.
//!
//! - **Commitment.** The trace slot's 2^L carriers of 128 bits are 2^(L+1) words of Plonky3's `Poly64` (GF(2^64),
//!   x^64 + x^4 + x^3 + x + 1; carrier w is words 2w (low half) and 2w + 1). The words, as a 2^(L+1−k₀) × 2^k₀ matrix
//!   (suffix stacking), are Reed–Solomon encoded column by column on Plonky3's Cantor subspace at the profile's rate,
//!   and the rows hashed into a Keccak-256 Merkle tree (cap height 0). The commitment is a 3-byte shape header and the
//!   32-byte root.
//! - **Commitment-time OOD (O6).** [`BinaryWhir::send_commitment`] sends the root, draws z uniform in
//!   GF(2^256)^(L+1) and sends t~(z), all before the PIOP's first challenge; the opening proves it as the second
//!   weighted claim of the ring switch (c = 2: Mosaic's claim and the OOD's; review m2, Lemma O4″).
//! - **Opening.** Plonky3's `open_weighted_deferred` on the two claims, through the transport of [`transport`].
//! - **Parameters.** Rate 1/4 ([`params::Quarter`], binary-jolt's default hash backend, `super::DefaultHash`), rate 1/16
//!   ([`params::Sixteenth`], the optional smallest-proof profile for multi-GPU nodes) and, opt-in, per-role rates
//!   ([`params::PerRole`], `super::PerRoleHash`: the precommitted slots at rate 1/16, the trace at rate 1/4, each slot on
//!   its own row), derived at 129 bits, query phases pinned, every Fiat–Shamir site certified at 128 bits by [`sites`]
//!   from the live configuration.
//!
//! Hints: one per slot, after the opening's last message: the Merkle decommitments alone, fixed width ([`codec`]). The
//! verifier rebuilds the rest of Plonky3's proof object from the messages it absorbed.

pub mod codec;
pub mod field;
pub mod params;
pub mod sites;
pub mod transport;

pub use codec::{encode_hint, max_hint_bytes, reconstruct};
pub use field::{GhashEmbedding, Poly256};
pub use params::{protocol_r, validate_slots, Geometry, PerRole, Profile, Quarter, Sixteenth, WhirProfile};

use crate::pcs::channel::{Absorbed, ProverChannelExt, VerifierChannelExt};
use crate::pcs::{
    BackendId, Carriers, KeyEnv, Layout, Lifetime, Pcs, PcsError, PcsIdentity, PcsKey, PcsResult, ProverChannel, ProverOpening,
    Role, Site, SlotId, SlotInput, SlotSpec, VerifierChannel, VerifierOpening,
};
use crate::statement::digest_framed;
use crate::protocol::K;
use p3_binary_field::Poly64;
use p3_binary_pcs::whir::{BooleanWhirData, BooleanWhirPcs, BooleanWhirProver, WeightedClaim, WeightedOpening};
use p3_binary_pcs::PackedWords;
use p3_field::{Algebra, PrimeCharacteristicRing};
use p3_multilinear_util::point::Point;
use params::{Domain, Mmcs, Root, EF, F, LOG_WORD};
use rayon::prelude::*;
use std::marker::PhantomData;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::OnceLock;

// The verifier turns a panic of Plonky3's verifier on a malformed opening into a rejection with `catch_unwind`
// (`verify_slot`); under `panic = "abort"` it would abort the process instead, as for flock (`pcs::flock`).
#[cfg(panic = "abort")]
compile_error!("pcs::hash::whir needs panic = \"unwind\": its verifier catches Plonky3's panics on malformed openings");

/// A ceiling on any hint; each geometry's own bound, [`max_hint_bytes`], is far smaller (under 1 MiB at 2^32).
pub const MAX_HINT_BYTES: usize = 16 << 20;

/// Binary WHIR under the parameter set `P` (by default rate 1/4 for every slot).
pub struct BinaryWhir<P: WhirProfile = Quarter>(PhantomData<P>);

/// One slot of a layout under binary WHIR: its spec and its geometry. Every slot is opened on its own (WHIR review W-C3).
#[derive(Clone, Debug)]
pub struct SlotGeometry {
    pub spec: SlotSpec,
    pub geometry: Geometry,
}

impl SlotGeometry {
    /// Committed before the proof (the program at key generation, trusted advice by its provider): its OOD point comes
    /// from its root, and its answer is part of its commitment (W-C1, [`precommitment_point`]).
    pub fn precommitted(&self) -> bool {
        self.spec.lifetime != Lifetime::Proof
    }

    /// What a precommitment's OOD point is drawn from besides its root (W-C1; slot-local): the
    /// backend id, the profile (rate, folds, PoW budget, derivation target, pinned phases), the row descriptor, the
    /// slot's carrier count and its role. Not the slot id, the layout, the trace size or any other slot, so one
    /// commitment of the program (or of trusted advice) serves every proof that uses it.
    pub fn precommitment_domain(&self) -> [u8; 32] {
        let profile = self.geometry.profile;
        digest_framed(
            PRECOMMITMENT_OOD,
            &[
                &[BackendId::BinaryWhir as u8],
                profile.tag.as_bytes(),
                format!("{:?}", profile.pinned).as_bytes(),
                ROWS,
                &(self.geometry.log as u64).to_le_bytes(),
                &[role_byte(self.spec.role)],
            ],
        )
    }
}

/// A slot role's byte (identities and the precommitment encoding).
fn role_byte(role: Role) -> u8 {
    match role {
        Role::Trace => 0,
        Role::UntrustedAdvice => 1,
        Role::TrustedAdvice => 2,
        Role::Program => 3,
        Role::Precompile(i) => 0x80 | i,
    }
}

/// The row descriptor of every slot: how carriers become committed rows.
const ROWS: &[u8] = b"carriers of 128 bits as two Poly64 words (bits 0..63 first); 2^6-word rows (suffix stacking)";

/// The parameters of one layout: every slot's geometry, in layout order.
#[derive(Clone, Debug)]
pub struct WhirParams {
    pub layout: Layout,
    pub slots: Vec<SlotGeometry>,
}

/// The prover's and the verifier's key: transparent, the geometries alone (and the prover's [`Residency`], which no
/// byte depends on and the verifier ignores).
#[derive(Clone, Debug)]
pub struct WhirKey {
    pub layout: Layout,
    pub slots: Vec<SlotGeometry>,
    identity: PcsIdentity,
    /// The prover's choice between memory and time (W3); not part of the identity.
    pub residency: Residency,
}

/// What the prover keeps of a slot between its commit-time exchange and its opening (W3), a prover choice: the bytes
/// are the same in every mode.
///
/// Kept (the default), the codeword (the tree's leaves, 2^R times the words) and the words stay resident through the
/// PIOP. Released, only the tree's digest layers, the root and the OOD sample stay; the opening re-creates the rest
/// bit for bit from the carriers the seam hands back (`Pcs::wants_carriers`, [`restore`]), at the cost of one encode.
/// On a large trace, release lowers the peak memory for more prove time, so it is an
/// explicit opt-in (prover time first; large traces run on a high-memory machine).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Residency {
    /// Keep every slot's codeword and words.
    #[default]
    Keep,
    /// Release every slot's codeword and words.
    Release,
}

impl Residency {
    /// Whether the prover releases its slots (every slot alike).
    pub fn releases(self) -> bool {
        self == Residency::Release
    }
}

impl std::str::FromStr for Residency {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "keep" => Ok(Residency::Keep),
            "release" => Ok(Residency::Release),
            _ => Err(format!("WHIR residency {s:?}: keep or release")),
        }
    }
}

impl WhirKey {
    fn slot(&self, id: SlotId) -> PcsResult<&SlotGeometry> {
        self.slots.iter().find(|s| s.spec.id == id).ok_or_else(|| PcsError::NotAdmitted(format!("the layout has no slot {}", id.0)))
    }
}

impl WhirKey {
    /// Whether every slot is under `P`'s parameter set, at its role's profile ([`WhirProfile::profile_for`]):
    /// `BinaryWhir<Quarter>`, `BinaryWhir<Sixteenth>` and `BinaryWhir<PerRole>` share this key type, so a key of one set
    /// must not run under another's type. [`check_key`] checks it first, then every row and the identity.
    fn is_of<P: WhirProfile>(&self) -> bool {
        self.slots.iter().all(|s| s.geometry.profile == P::profile_for(&s.spec))
    }
}

impl PcsKey for WhirKey {
    fn layout(&self) -> Layout {
        self.layout.clone()
    }
    fn identity(&self) -> PcsIdentity {
        self.identity
    }
}

/// The commitment's OOD sample: z ∈ EF^(L+1) and t~(z).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ood {
    pub z: Vec<EF>,
    pub answer: EF,
}

/// A commitment: the root under its slot and shape, and the OOD sample: for a precommitment fixed at commit time (z
/// from the root, the answer in the encoding), for a per-proof commitment once sent or received on the transcript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirCommitment {
    pub slot: SlotId,
    pub role: Role,
    pub log: u8,
    pub log_inv_rate: u8,
    pub root: [u8; 32],
    pub precommitted: bool,
    pub ood: Option<Ood>,
}

/// The prover's data: Plonky3's (the words, the codeword, the tree) and the OOD sample once sent.
///
/// Between the commit-time exchange and the opening (the whole PIOP) a released slot ([`Residency`]) keeps only the
/// tree's digest layers: the codeword and the words are released ([`release`]) and re-created bit for bit at the
/// opening ([`restore`]). Prover-only: no byte of the proof depends on it.
///
/// A clone is shallow: it shares the codeword, the tree and the words with the original (Plonky3's prover data shares
/// its Merkle data and its tables), so a kept precommitment can be handed to many proofs without encoding it again
/// (`jolt_mode::slots::PrecommitmentCache`). A released slot's clone shares its digest layers, and [`restore`] needs
/// them exclusively, so only a kept slot is issued that way.
#[derive(Clone)]
pub struct WhirData {
    #[doc(hidden)]
    pub data: BooleanWhirData<F, EF, Mmcs>,
    #[doc(hidden)]
    pub ood: Option<Ood>,
    /// Whether the codeword and the words are released until the opening.
    #[doc(hidden)]
    pub released: bool,
}

/// A stand-in for the released words (one row of zeros): the layout's shape, none of its data.
fn placeholder_layout(folding: usize) -> p3_sumcheck::layout::SuffixProver<F, EF> {
    use p3_sumcheck::layout::{Layout, SuffixProver, Table};
    let row = 1usize << folding;
    let table = Table::new(p3_matrix::dense::RowMajorMatrix::new(vec![F::new(0); row], row));
    <SuffixProver<F, EF> as Layout<F, EF>>::from_witness(<SuffixProver<F, EF> as Layout<F, EF>>::new_witness(vec![table], folding))
}

/// W3: releases the codeword (the tree's leaves) and the words (the layout's table) once the commit-time exchange
/// has read them; the digest layers, the root and the OOD sample stay.
fn release(data: &mut WhirData, g: &Geometry) -> PcsResult<()> {
    let _span = crate::timing::span("whir.release");
    let tree = std::sync::Arc::get_mut(&mut data.data.merkle_data).ok_or(PcsError::Witness("the WHIR tree is shared at commit time".into()))?;
    drop(tree.take_leaves());
    data.data.layout = placeholder_layout(g.folds[0]);
    data.released = true;
    Ok(())
}

/// W3: re-creates what [`release`] released, from the slot's carriers: the words, the layout built exactly as the
/// commit built it, and the codeword encoded exactly as the commit encoded it (Plonky3's encoder on the same
/// message), put back as the tree's leaves. Rows are spot-checked against the committed root.
fn restore(data: &mut WhirData, g: &Geometry, carriers: Carriers<'_>, root: &[u8; 32]) -> PcsResult<()> {
    use p3_commit::{Encoder, Mmcs as _};
    use p3_sumcheck::layout::{Layout, SuffixProver, Table};
    let _span = crate::timing::span("whir.restore");
    let words = words64(carriers, 1 << g.log)?;
    let elements = PackedWords::<F>::from_word_vec(words).ok_or(PcsError::Witness("packed words".into()))?.into_elements();
    let folding = g.folds[0];
    let codeword = {
        let _span = crate::timing::span("whir.restore.encode");
        Domain::default().encode_batch_borrowed(p3_matrix::dense::RowMajorMatrixView::new(&elements, 1 << folding), g.profile.log_inv_rate)
    };
    let len = elements.len();
    let table = Table::new(p3_matrix::dense::RowMajorMatrix::new(elements, len));
    data.data.layout = <SuffixProver<F, EF> as Layout<F, EF>>::from_witness(<SuffixProver<F, EF> as Layout<F, EF>>::new_witness(vec![table], folding));
    let rows = p3_matrix::Matrix::height(&codeword);
    let width = p3_matrix::Matrix::width(&codeword);
    let tree = std::sync::Arc::get_mut(&mut data.data.merkle_data).ok_or(PcsError::Witness("the WHIR tree is shared at the opening".into()))?;
    tree.put_leaves(vec![codeword]);
    let mmcs = mmcs();
    let commitment = Root::new(vec![*root]);
    let dims = [p3_matrix::Dimensions { width, height: rows }];
    for index in [0, rows / 3, rows / 2, rows - 1] {
        let opening = mmcs.open_batch(index, &*data.data.merkle_data);
        if mmcs.verify_batch(&commitment, &dims, index, (&opening).into()).is_err() {
            return Err(PcsError::Witness("the re-encoded WHIR codeword is not the committed one".into()));
        }
    }
    data.released = false;
    Ok(())
}

/// The first byte of a per-proof commitment (`[0x57, slot, L, R] ‖ root`) and of a precommitment
/// (`[0x58, role, L, R] ‖ root ‖ t~(z)`: its role, not its slot id, so the bytes serve every layout).
const HEADER: u8 = 0x57;
const PRE_HEADER: u8 = 0x58;

/// The transcript a precommitment's OOD point is squeezed from (W-C1).
const PRECOMMITMENT_OOD: &[u8] = b"magnetar/pcs/binary-whir/precommitment-ood";

/// Test-only dishonest provers: what `send_commitment` and `open` skip or falsify, so the verifier is shown proofs an
/// honest prover refuses to write.
#[cfg(test)]
pub(crate) mod lie {
    use std::cell::Cell;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Lie {
        None,
        /// Open a claim whose value is false for the committed words.
        FalseClaim,
        /// Send t~(z) + 1 as a per-proof slot's OOD answer and open that false OOD claim.
        OodAnswer,
        /// Put t~(z) + 1 into a precommitment (a lying provider) and open that false OOD claim.
        PreOodAnswer,
        /// Pass every precommitment through `check_precommitment`: what a prover without that check writes, for the
        /// verifier's tests.
        UncheckedPrecommitment,
    }
    thread_local! {
        static LIE: Cell<Lie> = const { Cell::new(Lie::None) };
    }
    pub fn set(lie: Lie) {
        LIE.with(|l| l.set(lie));
    }
    pub fn get() -> Lie {
        LIE.with(|l| l.get())
    }
}

/// Where a prover consults [`lie`]: false in every build but the tests'.
#[derive(Clone, Copy, Debug)]
enum Hook {
    /// `open` skips its check of the claim's value.
    Claim,
    /// `send_commitment` adds one to a per-proof slot's OOD answer.
    PerProofOod,
    /// `commit` adds one to a precommitment's OOD answer.
    PreOod,
    /// `open` skips its check of the OOD answer.
    OodCheck,
    /// `check_precommitment` passes every precommitment.
    PreCheck,
}

#[inline]
fn lying(_hook: Hook) -> bool {
    #[cfg(test)]
    return match _hook {
        Hook::Claim => lie::get() == lie::Lie::FalseClaim,
        Hook::PerProofOod => lie::get() == lie::Lie::OodAnswer,
        Hook::PreOod => lie::get() == lie::Lie::PreOodAnswer,
        Hook::OodCheck => matches!(lie::get(), lie::Lie::OodAnswer | lie::Lie::PreOodAnswer),
        Hook::PreCheck => lie::get() == lie::Lie::UncheckedPrecommitment,
    };
    #[cfg(not(test))]
    false
}

fn embedding() -> &'static GhashEmbedding {
    static E: OnceLock<GhashEmbedding> = OnceLock::new();
    E.get_or_init(GhashEmbedding::new)
}

/// binary-jolt's claim as Plonky3's weighted opening: the point is little-endian with the 7 bit coordinates first;
/// Plonky3's is big-endian with the 6 absorbed bit coordinates last, so it is the point reversed, embedded in
/// GF(2^256) (G is GF(2)-valued, so embedding commutes with G~).
#[doc(hidden)]
pub fn mosaic_claim(point: &[K], value: K) -> WeightedClaim<EF> {
    let e = embedding();
    let point: Vec<EF> = point.iter().rev().map(|k| e.apply(k.to_raw())).collect();
    WeightedClaim { opening: WeightedOpening::at_point(&Point::new(point), LOG_WORD), value: e.apply(value.to_raw()) }
}

/// The OOD claim: Σ_w eq(z, w)·t(w) with t(w) read as Σ_v bit_v(w)·x^v, so the low weights are x^v.
#[doc(hidden)]
pub fn ood_opening(z: &[EF]) -> WeightedOpening<EF> {
    WeightedOpening { high: Point::new(z.to_vec()), low_weights: (0..1u64 << LOG_WORD).map(|v| EF::from(Poly64::new(1 << v))).collect() }
}

/// The eq table of `coords`, big-endian (coords[0] is the index's most significant bit).
#[doc(hidden)]
pub fn eq_table_be(coords: &[EF]) -> Vec<EF> {
    let mut t = vec![EF::ONE];
    for &c in coords {
        let mut next = Vec::with_capacity(2 * t.len());
        for &x in &t {
            let hi = x * c;
            next.push(x - hi);
            next.push(hi);
        }
        t = next;
    }
    t
}

/// t~(z) of the committed words: split eq tables, a mixed dot product per high index.
#[doc(hidden)]
pub fn words_value(words: &[F], z: &[EF]) -> EF {
    assert_eq!(words.len(), 1usize << z.len());
    let lo_vars = z.len() / 2;
    let (hi, lo) = z.split_at(z.len() - lo_vars);
    let (e_hi, e_lo) = (eq_table_be(hi), eq_table_be(lo));
    words
        .par_chunks(e_lo.len())
        .zip(e_hi.par_iter())
        .map(|(chunk, &eh)| <EF as Algebra<F>>::batched_linear_combination(&e_lo, chunk) * eh)
        .reduce(|| EF::ZERO, |a, b| a + b)
}

/// P's carriers as 64-bit words, low half first, read from any [`Carriers`] form in chunks.
fn words64(carriers: Carriers<'_>, count: usize) -> PcsResult<Vec<u64>> {
    if carriers.len() != count {
        return Err(PcsError::Witness("the slot's carrier count differs from the key's geometry".into()));
    }
    let mut out = vec![0u64; 2 * count];
    const CHUNK: usize = 1 << 16;
    let split = |o: &mut [u64], w: &[u128]| {
        for (pair, &c) in o.chunks_exact_mut(2).zip(w) {
            pair[0] = c as u64;
            pair[1] = (c >> 64) as u64;
        }
    };
    match carriers {
        Carriers::Owned(words) => out.par_chunks_mut(2 * CHUNK).zip(words.par_chunks(CHUNK)).for_each(|(o, w)| split(o, w)),
        Carriers::Borrowed(words) => out.par_chunks_mut(2 * CHUNK).zip(words.par_chunks(CHUNK)).for_each(|(o, w)| split(o, w)),
        Carriers::Ranged(source) => {
            out.par_chunks_mut(2 * CHUNK).enumerate().try_for_each(|(i, o)| {
                let mut buf = vec![0u128; o.len() / 2];
                source.read(i * CHUNK, &mut buf)?;
                split(o, &buf);
                Ok::<_, PcsError>(())
            })?;
        }
    }
    Ok(out)
}

/// Plonky3's PCS object for a geometry and a challenger type.
#[doc(hidden)]
pub fn whir_pcs<C>(g: &Geometry) -> PcsResult<BooleanWhirPcs<F, EF, Domain, Mmcs, C>>
where
    C: p3_challenger::FieldChallenger<F>
        + p3_challenger::GrindingChallenger<Witness = F>
        + p3_challenger::CanSampleUniformBits<F>
        + p3_challenger::CanObserve<Root>,
{
    pcs_of(params::derive::<C>(g.log, g.profile)?, g.log)
}

/// The Merkle commitment scheme: Keccak-256 of each row's bytes, Keccak-256 of two children, the bare root.
#[doc(hidden)]
pub fn mmcs() -> Mmcs {
    Mmcs::new(params::Hash::new(p3_keccak::Keccak256Hash), params::Compress::new(p3_keccak::Keccak256Hash), 0)
}

#[doc(hidden)]
pub fn pcs_of<C>(config: p3_whir::WhirConfig<EF, F, C>, log: usize) -> PcsResult<BooleanWhirPcs<F, EF, Domain, Mmcs, C>>
where
    C: p3_challenger::FieldChallenger<F>
        + p3_challenger::GrindingChallenger<Witness = F>
        + p3_challenger::CanSampleUniformBits<F>
        + p3_challenger::CanObserve<Root>,
{
    BooleanWhirPcs::new(BooleanWhirProver::new(config, Domain::default(), mmcs()), log + 7)
        .map_err(|e| PcsError::Setup(format!("WHIR adapter: {e:?}")))
}

/// W-C1: a precommitted slot's OOD point. z = the first μ₀ K2 squeezes, read as EF, of a transcript of its own over
/// the slot-local domain ([`SlotGeometry::precommitment_domain`]) and the root: a random oracle on (domain, root),
/// fixed before any proof that uses the commitment, as the per-proof commitment's z is fixed before the PIOP's first
/// challenge (WHIR review Lemma 3.2).
#[doc(hidden)]
pub fn precommitment_point(slot: &SlotGeometry, root: &[u8; 32]) -> PcsResult<Vec<EF>> {
    let mut ch = crate::protocol::jt::prover(PRECOMMITMENT_OOD);
    ch.absorb_public(&[&slot.precommitment_domain()[..], &root[..]].concat());
    Ok(ch.challenge_k2(slot.geometry.words_log)?.into_iter().map(|k2| transport::ef_from_32(k2.to_bytes())).collect())
}

#[doc(hidden)]
pub fn encode_commitment(c: &WhirCommitment) -> PcsResult<Vec<u8>> {
    let mut out = if c.precommitted { vec![PRE_HEADER, role_byte(c.role), c.log, c.log_inv_rate] } else { vec![HEADER, c.slot.0, c.log, c.log_inv_rate] };
    out.extend_from_slice(&c.root);
    if c.precommitted {
        let ood = c.ood.as_ref().ok_or(PcsError::Witness("a precommitment without its OOD answer".into()))?;
        out.extend_from_slice(&transport::ef_to_32(ood.answer));
    }
    Ok(out)
}

/// Reviewed for reuse: a clone of [`WhirData`] shares the tree and the tables (Plonky3's `Arc`s; table writes copy on
/// write), no opening mutates them, and [`release`] / [`restore`] need exclusive ownership (`Arc::get_mut`), so a
/// shared released slot fails closed. A precommitment is committed at the default residency, kept. Evidence:
/// `per_role_two_proofs_from_one_precommitment_cache`.
impl<P: WhirProfile> crate::pcs::ReusablePrecommitment for BinaryWhir<P> {
    fn issuable(data: &WhirData) -> bool {
        !data.released
    }
}

/// The key is the one parameter set `P` derives for the key's layout: the layout is `P`'s (validated), every slot's
/// geometry is its certified row's at `P`'s profile for its role, field for field (the folds, the rounds and the final
/// phase the openings read, not only the digest that names them), and the identity is the one those rows give.
/// `WhirKey` is one type for every set and its fields are public, so a key made under another set, or altered, is
/// refused at the entry points instead of being used. A certified row is derived once per process
/// ([`certified_geometry`]).
fn check_key<P: WhirProfile>(key: &WhirKey) -> PcsResult<()> {
    if !key.is_of::<P>() {
        return Err(PcsError::NotAdmitted(format!("a binary WHIR key of another profile than {}'s", P::PROFILE.tag)));
    }
    let rows = check_rows::<P>(&key.layout, &key.slots)?;
    let identity = PcsIdentity {
        protocol: P::protocol(&key.layout),
        geometry: crate::pcs::layout_geometry(BackendId::BinaryWhir as u8, &key.layout, &rows),
        setup: key.slots[0].geometry.identity().setup,
    };
    if identity != key.identity {
        return Err(PcsError::NotAdmitted("a WHIR key of another parameter set: its identity is not this set's".into()));
    }
    Ok(())
}

/// The layout is `P`'s (validated) and every slot's geometry is its certified row's at `P`'s profile for its role,
/// field for field; returns the rows' digests in layout order. Keys and parameter objects are one type for every set,
/// so both are checked this way before use.
fn check_rows<P: WhirProfile>(layout: &Layout, slots: &[SlotGeometry]) -> PcsResult<Vec<[u8; 32]>> {
    let refused = || PcsError::NotAdmitted("WHIR parameters of another parameter set: their rows are not this set's".into());
    P::validate(layout)?;
    if slots.len() != layout.slots().len() || slots.is_empty() {
        return Err(refused());
    }
    let mut rows = Vec::with_capacity(slots.len());
    for (slot, spec) in slots.iter().zip(layout.slots()) {
        let profile = P::profile_for(spec);
        if slot.spec != *spec || spec.live_carriers.is_some() || slot.geometry.profile != profile {
            return Err(refused());
        }
        let geometry = certified_geometry(spec.log_carriers as usize, profile)?;
        if slot.geometry != geometry {
            return Err(refused());
        }
        rows.push(geometry.identity().geometry);
    }
    Ok(rows)
}

/// The certified row of 2^log carriers under `profile` ([`Geometry::new`], which re-derives the schedule and checks the
/// pin), derived once per process and kept.
fn certified_geometry(log: usize, profile: Profile) -> PcsResult<Geometry> {
    // Keyed by the whole profile (tag, rate, folds, PoW budget, pins), not its tag: a profile that reuses a tag with
    // other pins is derived (and refused) on its own.
    static ROWS: OnceLock<std::sync::Mutex<std::collections::HashMap<(Profile, usize), Geometry>>> = OnceLock::new();
    let rows = ROWS.get_or_init(Default::default);
    if let Some(row) = rows.lock().map_err(|_| PcsError::Setup("the certified-row cache".into()))?.get(&(profile, log)) {
        return Ok(row.clone());
    }
    let row = Geometry::new(log, profile)?;
    rows.lock().map_err(|_| PcsError::Setup("the certified-row cache".into()))?.insert((profile, log), row.clone());
    Ok(row)
}

/// The committed codeword's shape under `g`: rows and width of the matrix the tree commits (the 2^(log+1) words as
/// 2^(folds[0]) columns, each column encoded at the profile's rate), and the tree's digest layers (binary, one per
/// level from the leaves to the root).
fn codeword_shape(g: &Geometry) -> (usize, usize, usize) {
    let fold = g.folds[0];
    let rows_log = g.words_log - fold + g.profile.log_inv_rate;
    (1 << rows_log, 1 << fold, rows_log + 1)
}

impl<P: WhirProfile> Pcs for BinaryWhir<P> {
    const ID: BackendId = BackendId::BinaryWhir;
    type Params = WhirParams;
    type ProverKey = WhirKey;
    type VerifierKey = WhirKey;
    type Commitment = WhirCommitment;
    type ProverData = WhirData;

    /// Every slot whole, each with a certified row of its profile (W-I3; [`WhirProfile::profile_for`], chosen only
    /// after [`WhirProfile::validate`] has checked the layout); any lifetime: a precommitted slot carries its OOD answer
    /// in its commitment (W-C1).
    fn params(layout: &Layout) -> PcsResult<WhirParams> {
        if layout.slots().is_empty() {
            return Err(PcsError::NotAdmitted("an empty layout".into()));
        }
        P::validate(layout)?;
        let slots = layout
            .slots()
            .iter()
            .map(|spec| {
                if spec.live_carriers.is_some() {
                    return Err(PcsError::NotAdmitted(format!("slot {}: binary WHIR commits whole slots", spec.id.0)));
                }
                Ok(SlotGeometry { spec: *spec, geometry: Geometry::new(spec.log_carriers as usize, P::profile_for(spec))? })
            })
            .collect::<PcsResult<Vec<_>>>()?;
        Ok(WhirParams { layout: layout.clone(), slots })
    }

    /// J10.3's PCS identity: the parameter set's protocol digest for the layout ([`WhirProfile::protocol`]: WHIR's,
    /// or [`protocol_r`] for a per-role layout with a precommitted slot), WHIR's setup digest, and the layout geometry
    /// of J10.3 (byte 1, [`crate::pcs::layout_geometry`]) over every slot's row digest at its own profile
    /// ([`Self::row_digest`]), for one slot as for several. Derived again from the layout, as the keys are, whatever
    /// the `slots` field of `params` holds.
    fn identity(params: &WhirParams) -> PcsResult<PcsIdentity> {
        let params = &Self::params(&params.layout)?;
        let setup = params.slots.first().ok_or(PcsError::NotAdmitted("an empty layout".into()))?.geometry.identity().setup;
        let rows = check_rows::<P>(&params.layout, &params.slots)?;
        let geometry = crate::pcs::layout_geometry(BackendId::BinaryWhir as u8, &params.layout, &rows);
        Ok(PcsIdentity { protocol: P::protocol(&params.layout), geometry, setup })
    }

    /// The slot's certified row at its profile: its log carriers, the profile (tag and pinned phases) and the derived
    /// schedule ([`Geometry::identity`]'s geometry digest). The slot is checked as a layout of its own first.
    fn row_digest(spec: &SlotSpec) -> PcsResult<[u8; 32]> {
        P::validate(&Layout::new(vec![*spec])?)?;
        Ok(Geometry::new(spec.log_carriers as usize, P::profile_for(spec))?.identity().geometry)
    }

    /// Re-derives every geometry (and so re-checks every pin) from the layout.
    fn prover_key(params: &WhirParams, _env: &KeyEnv) -> PcsResult<WhirKey> {
        let fresh = Self::params(&params.layout)?;
        Ok(WhirKey { identity: Self::identity(&fresh)?, layout: fresh.layout, slots: fresh.slots, residency: Residency::default() })
    }

    fn verifier_key(params: &WhirParams, env: &KeyEnv) -> PcsResult<WhirKey> {
        Self::prover_key(params, env)
    }

    /// Every slot's sites in layout order (one opening each), prefixed by the slot when there are several. Derived again
    /// from the layout, as the keys are, so the ledger is the keys' whatever the `slots` field of `params` holds.
    fn sites(params: &WhirParams, _env: &KeyEnv) -> PcsResult<Vec<Site>> {
        let params = &Self::params(&params.layout)?;
        let many = params.slots.len() > 1;
        let mut out = Vec::new();
        for slot in &params.slots {
            for mut site in sites::slot_sites(&slot.geometry, slot.precommitted())? {
                if many {
                    site.role = format!("slot {}: {}", slot.spec.id.0, site.role);
                }
                out.push(site);
            }
        }
        Ok(out)
    }

    /// The encode and the tree; for a precommitted slot also its OOD point from the root and the answer. The
    /// commitment depends only on the carriers (no hint or shard plan changes a byte).
    fn commit(pk: &WhirKey, input: SlotInput<'_>) -> PcsResult<(WhirCommitment, WhirData)> {
        check_key::<P>(pk)?;
        let slot = pk.slot(input.slot)?;
        let g = &slot.geometry;
        let words = {
            let _span = crate::timing::span("whir.commit.words");
            words64(input.carriers, 1 << g.log)?
        };
        let packed = PackedWords::<F>::from_word_vec(words).ok_or(PcsError::Witness("packed words".into()))?;
        let pcs = whir_pcs::<transport::NullChallenger>(g)?;
        let span = crate::timing::span("whir.commit.encode_tree");
        let (root, data) = p3_binary_pcs::BooleanMultilinearPcs::commit_packed(&pcs, packed, &mut transport::NullChallenger)
            .map_err(|e| PcsError::Backend(format!("WHIR commit: {e:?}").into()))?;
        drop(span);
        let [root] = root.roots() else {
            return Err(PcsError::Backend("the WHIR commitment is not one root".into()));
        };
        let ood = if slot.precommitted() {
            let _span = crate::timing::span("whir.commit.precommitment_ood");
            let z = precommitment_point(slot, root)?;
            let mut answer = words_value(data.table(0).poly(0).into_slice(), &z);
            if lying(Hook::PreOod) {
                answer += EF::ONE;
            }
            Some(Ood { z, answer })
        } else {
            None
        };
        let mut data = WhirData { data, ood: ood.clone(), released: false };
        if slot.precommitted() && pk.residency.releases() {
            release(&mut data, g)?;
        }
        let commitment = WhirCommitment {
            slot: slot.spec.id,
            role: slot.spec.role,
            log: g.log as u8,
            log_inv_rate: g.profile.log_inv_rate as u8,
            root: *root,
            precommitted: slot.precommitted(),
            ood,
        };
        Ok((commitment, data))
    }

    fn encode(commitment: &WhirCommitment) -> PcsResult<Vec<u8>> {
        encode_commitment(commitment)
    }

    /// The commitment of `slot`: its header, slot and shape checked against the key; a precommitment's OOD point
    /// derived again from its root. A precommitment of the right role and size at another rate (one made under
    /// rate 1/4 for every slot, read by the per-role set) is refused with its own message.
    fn decode(vk: &WhirKey, slot: SlotId, bytes: &[u8]) -> PcsResult<WhirCommitment> {
        check_key::<P>(vk)?;
        let spec = vk.slot(slot).map_err(|_| PcsError::Decode("a WHIR commitment of no slot of the layout"))?;
        let g = &spec.geometry;
        let pre = spec.precommitted();
        // A precommitment names its role, a per-proof commitment its slot.
        let (header, len, owner) = if pre { (PRE_HEADER, 68, role_byte(spec.spec.role)) } else { (HEADER, 36, slot.0) };
        if bytes.len() == len && bytes[0] == header && bytes[1] == owner && bytes[2] as usize == g.log && bytes[3] as usize != g.profile.log_inv_rate {
            // The expected rate is the receiving slot's row's: the two certified rates are 1/4 (log 2) and 1/16 (log 4).
            return Err(PcsError::Decode(match (pre, g.profile.log_inv_rate) {
                (true, 4) => "a WHIR precommitment at another rate than this parameter set commits its role at (rate 1/16): \
                              commit the program key or the trusted advice again under this set",
                (true, _) => "a WHIR precommitment at another rate than this parameter set commits its role at (rate 1/4): \
                              commit the program key or the trusted advice again under this set",
                (false, _) => "a WHIR commitment at another rate than its slot's certified row",
            }));
        }
        if bytes.len() != len || bytes[0] != header || bytes[1] != owner || bytes[2] as usize != g.log || bytes[3] as usize != g.profile.log_inv_rate {
            return Err(PcsError::Decode("a WHIR commitment of another slot or shape"));
        }
        let root: [u8; 32] = bytes[4..36].try_into().map_err(|_| PcsError::Decode("a WHIR commitment's root"))?;
        let ood = if pre {
            let answer: [u8; 32] = bytes[36..].try_into().map_err(|_| PcsError::Decode("a precommitment's OOD answer"))?;
            Some(Ood { z: precommitment_point(spec, &root).map_err(|_| PcsError::Decode("a precommitment's OOD point"))?, answer: transport::ef_from_32(answer) })
        } else {
            None
        };
        Ok(WhirCommitment { slot, role: spec.spec.role, log: bytes[2], log_inv_rate: bytes[3], root, precommitted: pre, ood })
    }

    /// A per-proof slot: the root (absorbed), then z ∈ EF^(L+1) from K2 squeezes and the answer t~(z) as the next
    /// message (O6), all before the PIOP's first challenge. A precommitment is the seam's to absorb. Returns the token
    /// of the commitment message (its root is what the opening's hint is checked against).
    fn send_commitment(
        pk: &WhirKey,
        ch: &mut ProverChannel,
        commitment: &WhirCommitment,
        data: &mut WhirData,
        _carriers: Option<&Carriers<'_>>,
    ) -> PcsResult<Absorbed> {
        check_key::<P>(pk)?;
        let slot = pk.slot(commitment.slot)?;
        if slot.precommitted() || commitment.precommitted {
            return Err(PcsError::Witness("a precommitted slot is absorbed by the seam, not sent".into()));
        }
        let start = ch.narg().len();
        let absorbed = ch.send_bytes(&encode_commitment(commitment)?);
        transport::mark("commitment", start, ch.narg().len());
        let z: Vec<EF> = ch.challenge_k2(slot.geometry.words_log)?.into_iter().map(|k2| transport::ef_from_32(k2.to_bytes())).collect();
        let _span = crate::timing::span("whir.commit.ood_answer");
        let mut answer = words_value(data.data.table(0).poly(0).into_slice(), &z);
        if lying(Hook::PerProofOod) {
            answer += EF::ONE;
        }
        let start = ch.narg().len();
        ch.send_bytes(&transport::ef_to_32(answer));
        transport::mark("ood-answer", start, ch.narg().len());
        data.ood = Some(Ood { z, answer });
        if pk.residency.releases() {
            release(data, &slot.geometry)?;
        }
        Ok(absorbed)
    }

    fn receive_commitment(vk: &WhirKey, ch: &mut VerifierChannel<'_>, slot: SlotId) -> PcsResult<(WhirCommitment, Absorbed)> {
        check_key::<P>(vk)?;
        let spec = vk.slot(slot).map_err(|_| PcsError::Decode("a commitment of no slot of the layout"))?;
        if spec.precommitted() {
            return Err(PcsError::Decode("a precommitted slot is not in the NARG"));
        }
        let (bytes, absorbed) = ch.recv_bytes()?;
        let mut commitment = Self::decode(vk, slot, &bytes)?;
        let z: Vec<EF> = ch.challenge_k2(spec.geometry.words_log)?.into_iter().map(|k2| transport::ef_from_32(k2.to_bytes())).collect();
        let (answer, _) = ch.recv_bytes()?;
        let answer: [u8; 32] = answer.as_slice().try_into().map_err(|_| PcsError::Decode("the OOD answer"))?;
        commitment.ood = Some(Ood { z, answer: transport::ef_from_32(answer) });
        Ok((commitment, absorbed))
    }

    /// A released slot (W3) reads its carriers again at the opening, to re-create its words and codeword.
    fn wants_carriers(data: &WhirData) -> bool {
        data.released
    }

    /// A precommitment this key opens: its encoding decodes under the key (header, size, rate, role; the OOD point
    /// derived again from the root) to the same commitment, and its prover data holds that OOD sample and that tree.
    fn check_precommitment(pk: &WhirKey, pre: &crate::pcs::Precommitment<Self>) -> PcsResult<()> {
        if lying(Hook::PreCheck) {
            return Ok(());
        }
        let slot = pk.slot(pre.slot)?;
        if !slot.precommitted() || pre.commitment.slot != pre.slot || !pre.commitment.precommitted {
            return Err(PcsError::Witness(format!("slot {}: not a precommitment of this slot", pre.slot.0)));
        }
        let decoded = Self::decode(pk, pre.slot, &encode_commitment(&pre.commitment)?)?;
        if decoded != pre.commitment || pre.data.ood != pre.commitment.ood {
            return Err(PcsError::Witness(format!("slot {}: the precommitment's OOD sample is not its root's", pre.slot.0)));
        }
        // The prover data is the commitment's and its row's at its rate: the tree's layers, its root, the committed
        // matrix (rows and width) and the source words (one polynomial of 2^(log+1) words) for a kept slot, no leaves
        // for a released one, and the tree spot-checked against the root. Checked here, before the transcript, under a
        // panic guard (a malformed handle is refused, not a panic inside the opening's Merkle queries).
        let refused = |why: &str| PcsError::Witness(format!("slot {}: the precommitment's {why}", pre.slot.0));
        let g = &slot.geometry;
        let (rows, width, layers) = codeword_shape(g);
        let shape = catch_unwind(AssertUnwindSafe(|| -> Result<(), &'static str> {
            use p3_commit::Mmcs as _;
            let tree = &*pre.data.data.merkle_data;
            if tree.num_layers() != layers {
                return Err("tree is not its row's shape at its rate");
            }
            if <[u8; 32]>::from(tree.root()) != pre.commitment.root {
                return Err("prover data is another commitment's");
            }
            let mmcs = mmcs();
            let leaves = mmcs.get_matrices(tree);
            if pre.data.released {
                return if leaves.is_empty() { Ok(()) } else { Err("released data still holds its codeword") };
            }
            if leaves.len() != 1 || p3_matrix::Matrix::height(leaves[0]) != rows || p3_matrix::Matrix::width(leaves[0]) != width {
                return Err("tree is not its row's shape at its rate");
            }
            let table = pre.data.data.table(0);
            if table.num_polys() != 1 || table.num_variables() != g.words_log {
                return Err("source words are not its row's size");
            }
            let commitment = Root::new(vec![pre.commitment.root]);
            let dims = [p3_matrix::Dimensions { width, height: rows }];
            for index in [0, rows / 3, rows / 2, rows - 1] {
                let opening = mmcs.open_batch(index, tree);
                if mmcs.verify_batch(&commitment, &dims, index, (&opening).into()).is_err() {
                    return Err("tree does not open to its root");
                }
            }
            Ok(())
        }));
        match shape {
            Ok(Ok(())) => {}
            Ok(Err(why)) => return Err(refused(why)),
            Err(_) => return Err(refused("tree is malformed")),
        }
        Ok(())
    }

    /// One independent opening per slot, in layout order (W-C3), each followed by its hint.
    fn open(pk: &WhirKey, ch: &mut ProverChannel, batch: Vec<ProverOpening<'_, Self>>) -> PcsResult<()> {
        check_key::<P>(pk)?;
        if batch.len() != pk.slots.len() {
            return Err(PcsError::Witness("one opening per slot of the layout".into()));
        }
        for (opening, slot) in batch.into_iter().zip(&pk.slots) {
            if opening.claim.slot != slot.spec.id || opening.commitment.slot != slot.spec.id {
                return Err(PcsError::Witness("the openings are not in layout order".into()));
            }
            crate::measure::open_slot(slot.spec.id.0, Some(ch.narg().len()));
            open_slot(&slot.geometry, ch, opening)?;
        }
        Ok(())
    }

    fn verify(vk: &WhirKey, mut ch: VerifierChannel<'_>, batch: Vec<VerifierOpening<'_, Self>>) -> PcsResult<()> {
        check_key::<P>(vk)?;
        if batch.len() != vk.slots.len() {
            return Err(PcsError::Reject("one opening per slot of the layout"));
        }
        for (opening, slot) in batch.into_iter().zip(&vk.slots) {
            if opening.claim.slot != slot.spec.id || opening.commitment.slot != slot.spec.id {
                return Err(PcsError::Reject("the openings are not in layout order"));
            }
            // A precommitment is read from the bytes the seam absorbed, decoded under this key (its OOD point derived
            // from its root), never from the caller's typed object.
            let decoded;
            let opening = if slot.precommitted() {
                decoded = Self::decode(vk, slot.spec.id, opening.absorbed.data())?;
                VerifierOpening { commitment: &decoded, ..opening }
            } else {
                opening
            };
            verify_slot(slot, &mut ch, opening)?;
        }
        ch.finish().map_err(|_| PcsError::Decode("trailing bytes"))
    }
}

/// One slot's opening: Plonky3's `open_weighted_deferred` on its two claims (the PIOP's and the commitment's OOD) on the
/// live channel, the draws checked against the schedule, then the hint (the Merkle decommitments) against the slot's
/// absorbed commitment.
fn open_slot(g: &Geometry, ch: &mut ProverChannel, opening: ProverOpening<'_, BinaryWhir<impl WhirProfile>>) -> PcsResult<()> {
    if opening.claim.point.len() != g.bits_log() {
        return Err(PcsError::Witness("the claim's point does not have the slot's 7 + L coordinates".into()));
    }
    let ood = opening.data.ood.clone().ok_or(PcsError::Witness("the commitment's OOD sample was never drawn".into()))?;
    let mut data = opening.data;
    if data.released {
        let carriers = opening.carriers.ok_or(PcsError::Witness("a released WHIR slot needs its carriers at the opening".into()))?;
        restore(&mut data, g, carriers, &opening.commitment.root)?;
    }
    let mosaic = mosaic_claim(&opening.claim.point, opening.claim.value);
    let openings = [mosaic.opening.clone(), ood_opening(&ood.z)];
    let pcs = whir_pcs::<transport::LiveProver<'_>>(g)?;
    let mut live = transport::LiveProver::new(ch, true);
    let span = crate::timing::span("whir.open.plonky3");
    let result = pcs.open_weighted_deferred(data.data, &openings, &[], &mut live);
    drop(span);
    let groups: Vec<Vec<transport::Draw>> = live.groups.drain(..).collect();
    let events = live.events.take().unwrap_or_default();
    live.finish()?;
    let (values, proof) = result.map_err(|e| PcsError::Backend(format!("WHIR open: {e:?}").into()))?;
    if values.len() != 2 || (values[1] != ood.answer && !lying(Hook::OodCheck)) {
        return Err(PcsError::Witness("the OOD answer differs from the committed words".into()));
    }
    if values[0] != mosaic.value && !lying(Hook::Claim) {
        return Err(PcsError::Witness("the claim is false for the committed words".into()));
    }
    let want = transport::schedule(g);
    if groups != want {
        return Err(PcsError::Witness(format!("the opening's draws differ from the schedule: {}", transport::first_difference(&groups, &want))));
    }
    // The hint: the Merkle data alone. The verifier rebuilds the rest from its tape; so does this check, from the
    // prover's own events (the same tape), and the prover refuses a hint that does not rebuild its proof.
    let _span = crate::timing::span("whir.open.hint");
    let hint = encode_hint(g, &proof)?;
    if !codec::rebuilds(&proof, &reconstruct(g, &transport::Tape { events }, &hint)?) {
        return Err(PcsError::Witness("the WHIR hint does not rebuild the proof object from the absorbed messages".into()));
    }
    let start = ch.narg().len();
    ch.hint_bytes(&opening.absorbed, &hint)?;
    transport::mark("hint", start, ch.narg().len());
    Ok(())
}

/// The root in an absorbed commitment's data: a per-proof commitment message or a precommitment's encoding, both
/// `[header, slot or role, L, R] ‖ root ‖ …`.
fn absorbed_root(absorbed: &[u8]) -> Option<[u8; 32]> {
    absorbed.get(4..36).and_then(|r| r.try_into().ok())
}

/// One slot's verification, in two passes (module doc of [`transport`]): the tape, then the hint, read against the slot's
/// absorbed commitment with a check that runs the whole opening (J1-f2's `recv_hint`). The check rebuilds the proof
/// object from the tape and the hint, takes the root from the token's data (the absorbed commitment) and runs Plonky3's
/// verifier on the tape: every decommitment is checked against an absorbed root and every other field against its
/// absorbed message, so any change to the hint fails it.
fn verify_slot(slot: &SlotGeometry, ch: &mut VerifierChannel<'_>, opening: VerifierOpening<'_, BinaryWhir<impl WhirProfile>>) -> PcsResult<()> {
    let g = &slot.geometry;
    if opening.claim.point.len() != g.bits_log() {
        return Err(PcsError::Reject("the claim's point does not have the slot's 7 + L coordinates"));
    }
    let ood = opening.commitment.ood.as_ref().ok_or(PcsError::Reject("a commitment without its OOD sample"))?;
    if absorbed_root(opening.absorbed.data()) != Some(opening.commitment.root) {
        return Err(PcsError::Reject("the opening's token is not its commitment"));
    }
    // W-C1: a precommitment's OOD sample is its encoding's, whatever object the caller hands over: the point derived
    // again from the root, the answer the one the seam absorbed (bytes 36..68 of the encoding).
    if slot.precommitted() != opening.commitment.precommitted {
        return Err(PcsError::Reject("a commitment of another lifetime"));
    }
    if slot.precommitted() {
        let z = precommitment_point(slot, &opening.commitment.root).map_err(|_| PcsError::Reject("a precommitment's OOD point"))?;
        let answer = opening.absorbed.data().get(36..68);
        if z != ood.z || answer != Some(&transport::ef_to_32(ood.answer)[..]) {
            return Err(PcsError::Reject("a precommitment's OOD sample is not the one its encoding fixes"));
        }
    }
    let (tape, _) = transport::read_tape(ch, &transport::schedule(g))?;
    let claims = [mosaic_claim(&opening.claim.point, opening.claim.value), WeightedClaim { opening: ood_opening(&ood.z), value: ood.answer }];
    let pcs = whir_pcs::<transport::TapeVerifier>(g)?;
    #[cfg(test)]
    let first = std::cell::Cell::new(true);
    let check = |absorbed: &[u8], hint: &[u8]| -> bool {
        let Some(root) = absorbed_root(absorbed) else { return false };
        if hint.len() > max_hint_bytes(g) {
            return false;
        }
        let Ok(proof) = reconstruct(g, &tape, hint) else { return false };
        let mut replay = transport::TapeVerifier::new(tape.clone());
        let outcome = catch_unwind(AssertUnwindSafe(|| pcs.verify_weighted_deferred(&Root::new(vec![root]), &claims, &proof, &mut replay)));
        let accepted = matches!(outcome, Ok(Ok(()))) && replay.done();
        // The first call is the verification; later ones (tests only) are the channel's mutation probe.
        #[cfg(test)]
        if first.replace(false) {
            verdict::set(match &outcome {
                _ if replay.failed => verdict::Verdict::TapeMismatch,
                Ok(Ok(())) if replay.done() => verdict::Verdict::Accepted,
                Ok(Ok(())) => verdict::Verdict::TapeLeft,
                Ok(Err(_)) => verdict::Verdict::Library,
                Err(_) => verdict::Verdict::Panic,
            });
        }
        accepted
    };
    ch.recv_hint(&opening.absorbed, check).map(|_| ())
}

/// Test-only: how the last slot verification ended, and the tape it read (the T1 port classifies each tampering).
#[cfg(test)]
pub(crate) mod verdict {
    use std::cell::RefCell;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Verdict {
        /// An observation of the proof object differs from its absorbed message (or the draws ran out of order).
        TapeMismatch,
        /// Plonky3's verifier refused with the tape consistent so far (a Merkle path, an opened row, a final check).
        Library,
        Panic,
        /// Accepted by Plonky3 with tape left over.
        TapeLeft,
        Accepted,
    }
    /// What the thread's verifications recorded since the last [`take`].
    struct Record {
        verdict: Option<Verdict>,
        tapes: Vec<super::transport::Tape>,
    }
    thread_local! {
        static LAST: RefCell<Record> = const { RefCell::new(Record { verdict: None, tapes: Vec::new() }) };
    }
    pub fn set(v: Verdict) {
        LAST.with(|l| l.borrow_mut().verdict = Some(v));
    }
    pub fn tape(t: &super::transport::Tape) {
        LAST.with(|l| l.borrow_mut().tapes.push(t.clone()));
    }
    /// The last verdict and every tape read since the last take (a tape cut short where its replay failed).
    pub fn take() -> (Option<Verdict>, Vec<super::transport::Tape>) {
        let record = LAST.with(|l| l.replace(Record { verdict: None, tapes: Vec::new() }));
        (record.verdict, record.tapes)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod oracles;
