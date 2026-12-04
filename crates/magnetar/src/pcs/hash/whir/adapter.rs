//! The adapter to Plonky3's binary WHIR: magnetar's claims and carriers in Plonky3's form, the PCS object and
//! the Merkle scheme, and a precommitment's OOD point.

use super::*;

pub(super) fn embedding() -> &'static GhashEmbedding {
    static E: OnceLock<GhashEmbedding> = OnceLock::new();
    E.get_or_init(GhashEmbedding::new)
}

/// magnetar's claim as Plonky3's weighted opening: the point is little-endian with the 7 bit coordinates first;
/// Plonky3's is big-endian with the 6 absorbed bit coordinates last, so it is the point reversed, embedded in
/// GF(2^256) (G is GF(2)-valued, so embedding commutes with G~).
pub(super) fn mosaic_claim(point: &[K], value: K) -> WeightedClaim<EF> {
    let e = embedding();
    let point: Vec<EF> = point.iter().rev().map(|k| e.apply(k.to_raw())).collect();
    WeightedClaim { opening: WeightedOpening::at_point(&Point::new(point), LOG_WORD), value: e.apply(value.to_raw()) }
}

/// The OOD claim: Σ_w eq(z, w)·t(w) with t(w) read as Σ_v bit_v(w)·x^v, so the low weights are x^v.
pub(super) fn ood_opening(z: &[EF]) -> WeightedOpening<EF> {
    WeightedOpening { high: Point::new(z.to_vec()), low_weights: (0..1u64 << LOG_WORD).map(|v| EF::from(Poly64::new(1 << v))).collect() }
}

/// The eq table of `coords`, big-endian (coords[0] is the index's most significant bit).
pub(super) fn eq_table_be(coords: &[EF]) -> Vec<EF> {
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
pub(super) fn words_value(words: &[F], z: &[EF]) -> EF {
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
pub(super) fn words64(carriers: Carriers<'_>, count: usize) -> PcsResult<Vec<u64>> {
    if carriers.len() != count {
        return Err(PcsError::Witness("the slot's carrier count differs from the key's geometry".into()));
    }
    // `read_words` writes every word.
    let written = crate::runtime::reserve::written_in_full();
    let mut out = vec![0u64; 2 * count];
    drop(written);
    read_words(&carriers, &mut out)?;
    Ok(out)
}

/// Fill `out` with the carriers' words, two per carrier, low half first.
///
/// On a little-endian target a carrier's bytes are its two words, low half first, so where `out` is aligned for
/// carriers (a fresh vector is: the allocator aligns to 16 bytes) each chunk of carriers is read straight into it, one
/// copy with no staging buffer and no split pass. Otherwise each chunk is read into a buffer and split.
pub(super) fn read_words(carriers: &Carriers<'_>, out: &mut [u64]) -> PcsResult<()> {
    const CHUNK: usize = 1 << 16;
    // SAFETY: every bit pattern is a u64 and a u128, so the view creates no invalid value.
    let (head, view, tail) = unsafe { out.align_to_mut::<u128>() };
    if cfg!(target_endian = "little") && head.is_empty() && tail.is_empty() {
        return view.par_chunks_mut(CHUNK).enumerate().try_for_each(|(i, o)| carriers.read(i * CHUNK, o));
    }
    out.par_chunks_mut(2 * CHUNK).enumerate().try_for_each(|(i, o)| {
        let mut buf = vec![0u128; o.len() / 2];
        carriers.read(i * CHUNK, &mut buf)?;
        for (pair, &c) in o.chunks_exact_mut(2).zip(&buf) {
            pair[0] = c as u64;
            pair[1] = (c >> 64) as u64;
        }
        Ok(())
    })
}

/// Plonky3's PCS object for a geometry and a challenger type.
pub(super) fn whir_pcs<C>(g: &Geometry) -> PcsResult<BooleanWhirPcs<F, EF, Domain, Mmcs, C>>
where
    C: p3_challenger::FieldChallenger<F>
        + p3_challenger::GrindingChallenger<Witness = F>
        + p3_challenger::CanSampleUniformBits<F>
        + p3_challenger::CanObserve<Root>,
{
    pcs_of(params::derive::<C>(g.log, g.profile)?, g.log)
}

/// The Merkle commitment scheme: Keccak-256 of each row's bytes, Keccak-256 of two children, the bare root.
pub(super) fn mmcs() -> Mmcs {
    Mmcs::new(params::Hash::new(p3_keccak::Keccak256Hash), params::Compress::new(p3_keccak::Keccak256Hash), 0)
}

pub(super) fn pcs_of<C>(config: p3_whir::WhirConfig<EF, F, C>, log: usize) -> PcsResult<BooleanWhirPcs<F, EF, Domain, Mmcs, C>>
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
pub(super) fn precommitment_point(slot: &SlotGeometry, root: &[u8; 32]) -> PcsResult<Vec<EF>> {
    let mut ch = crate::protocol::jt::precommitment(PRECOMMITMENT_OOD);
    ch.absorb_public(&[&slot.precommitment_domain()[..], &root[..]].concat());
    Ok(ch.challenge_k2(slot.geometry.words_log)?.into_iter().map(|k2| transport::ef_from_32(k2.to_bytes())).collect())
}
