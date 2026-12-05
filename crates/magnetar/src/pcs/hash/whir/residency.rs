//! What the prover keeps of a slot between its commit-time exchange and its opening (W3): [`Residency`], and the
//! release and bit-for-bit restore of the words and the opened rows of the codeword.

use super::*;

/// What the prover keeps of a slot between its commit-time exchange and its opening (W3), a prover choice: the bytes
/// are the same in every mode.
///
/// Kept, the codeword (the tree's leaves, 2^R times the words) and the words stay resident through the PIOP.
/// Released, the commit streams the codeword into the tree one coset at a time ([`super::stream`]) and only the tree's
/// digest layers, the root and the OOD sample stay; the opening re-creates the words, and the codeword rows its first
/// query phase reads, bit for bit from the carriers the seam hands back (`Pcs::wants_carriers`, [`restore_words`],
/// [`initial_rows`]), at the cost of one encode and never more than one coset of the codeword resident.
/// Releasing costs that encode at the opening and saves the codeword's memory through the whole PIOP. The default
/// ([`Residency::Keep`]) keeps every slot: wherever the proof fits in memory that is the fastest, and the slot's share
/// of the memory does not tell whether it fits (the rest of the prover's peak decides as much). [`Residency::Auto`]
/// releases the per-proof slots whose words and codeword take a large share of the machine's memory, for a machine
/// where keeping them would put every later phase under memory pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Residency {
    /// Keep every slot's codeword and words.
    #[default]
    Keep,
    /// Release every slot's codeword and words.
    Release,
    /// Release the per-proof slots whose words and codeword take at least [`AUTO_SHARE`] of the physical memory; keep
    /// the rest. A precommitment is kept, so one commitment can be issued to many proofs
    /// (`prover::slots::PrecommitmentCache`).
    Auto,
}

/// [`Residency::Auto`]'s threshold, a fraction of the physical memory: 1/4. On a 64 GiB machine a trace slot of 2^28
/// carriers (21.5 GB of words and rate-1/4 codeword) is released and one of 2^27 (10.7 GB) is kept.
pub const AUTO_SHARE: (u64, u64) = (1, 4);

/// The bytes a kept slot holds between its commitment and its opening: its words and its codeword.
pub fn resident_bytes(g: &Geometry) -> u64 {
    ((1u64 << g.profile.log_inv_rate) + 1) << (g.words_log + 3)
}

/// The machine's physical memory in bytes (`None` where the OS does not say).
fn physical_memory() -> Option<u64> {
    // SAFETY: sysconf reads two system constants and has no other effect.
    let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    (pages > 0 && size > 0).then(|| pages as u64 * size as u64)
}

impl Residency {
    /// Whether the prover releases `slot`.
    pub fn releases(self, slot: &SlotGeometry) -> bool {
        match self {
            Residency::Keep => false,
            Residency::Release => true,
            Residency::Auto => !slot.precommitted() && Self::large(resident_bytes(&slot.geometry), physical_memory()),
        }
    }

    /// [`Residency::Auto`]'s rule: `bytes` at least [`AUTO_SHARE`] of `memory` (kept where the memory is unknown).
    pub fn large(bytes: u64, memory: Option<u64>) -> bool {
        memory.is_some_and(|m| bytes.saturating_mul(AUTO_SHARE.1) >= m.saturating_mul(AUTO_SHARE.0))
    }
}

impl std::str::FromStr for Residency {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "keep" => Ok(Residency::Keep),
            "release" => Ok(Residency::Release),
            "auto" => Ok(Residency::Auto),
            _ => Err(format!("WHIR residency {s:?}: keep, release or auto")),
        }
    }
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
pub(super) fn release(data: &mut WhirData, g: &Geometry) -> PcsResult<()> {
    let _span = crate::runtime::measure::span("whir.release");
    let tree = std::sync::Arc::get_mut(&mut data.data.merkle_data).ok_or(PcsError::Witness("the WHIR tree is shared at commit time".into()))?;
    drop(tree.take_leaves());
    data.data.layout = placeholder_layout(g.folds[0]);
    data.released = true;
    Ok(())
}

/// W3: re-creates the words [`release`] released, from the slot's carriers: the layout built exactly as the commit
/// built it. The codeword is not re-created whole: the opening puts back the rows its first query phase reads
/// ([`initial_rows`]), which needs the tree exclusively.
pub(super) fn restore_words(data: &mut WhirData, g: &Geometry, carriers: &Carriers<'_>) -> PcsResult<()> {
    use p3_sumcheck::layout::{Layout, SuffixProver, Table};
    let _span = crate::runtime::measure::span("whir.restore.words");
    if std::sync::Arc::get_mut(&mut data.data.merkle_data).is_none() {
        return Err(PcsError::Witness("the WHIR tree is shared at the opening".into()));
    }
    let words = words64(carriers, 1 << g.log)?;
    let elements = PackedWords::<F>::from_word_vec(words).ok_or(PcsError::Witness("packed words".into()))?.into_elements();
    let len = elements.len();
    let table = Table::new(p3_matrix::dense::RowMajorMatrix::new(elements, len));
    data.data.layout = <SuffixProver<F, EF> as Layout<F, EF>>::from_witness(<SuffixProver<F, EF> as Layout<F, EF>>::new_witness(vec![table], g.folds[0]));
    data.released = false;
    Ok(())
}

/// The initial commitment's prover data (its Merkle tree).
type Tree = <Mmcs as p3_commit::Mmcs<F>>::ProverData<p3_matrix::dense::DenseMatrix<F>>;

/// W3: the rows of a released slot's codeword that the opening's first query phase reads, put back as the tree's
/// leaves when their indices are drawn (Plonky3's `InitialRows`, prover only): each coset holding one of them is
/// re-encoded from the carriers ([`super::stream::codeword_rows`]; the encode the commit ran, so the same rows), over a
/// leaf matrix of zero pages elsewhere that nothing reads. Every row put back is checked against the committed root;
/// a row that is not the committed one sets `failed`, and the opening refuses.
pub(super) fn initial_rows<'a>(g: &'a Geometry, carriers: Carriers<'a>, root: [u8; 32], failed: &'a std::cell::Cell<bool>) -> p3_whir::InitialRows<'a, Tree> {
    Box::new(move |indices: &[usize], tree: &mut Tree| {
        use p3_commit::Mmcs as _;
        let _span = crate::runtime::measure::span("whir.open.initial_rows");
        let (len, width, rate) = (1usize << g.words_log, 1usize << g.folds[0], g.profile.log_inv_rate);
        let message = |columns: std::ops::Range<usize>, out: &mut [F]| {
            if fill_word_columns(&carriers, width, columns, out).is_err() {
                failed.set(true);
            }
        };
        let leaves = super::stream::codeword_rows(message, len, width, rate, indices);
        drop(carriers);
        tree.put_leaves(vec![leaves]);
        let mmcs = mmcs();
        let commitment = Root::new(vec![root]);
        let dims = [p3_matrix::Dimensions { width, height: (len / width) << rate }];
        for &index in indices {
            let opening = mmcs.open_batch(index, &*tree);
            if mmcs.verify_batch(&commitment, &dims, index, (&opening).into()).is_err() {
                failed.set(true);
            }
        }
    })
}
