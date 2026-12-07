//! What the prover keeps of a slot between its commit-time exchange and its opening (W3): [`Residency`], and the
//! release and bit-for-bit restore of the codeword and the words.

use super::*;

/// What the prover keeps of a slot between its commit-time exchange and its opening (W3), a prover choice: the bytes
/// are the same in every mode.
///
/// Kept (the default), the codeword and the words stay available through the PIOP. Repeated coefficient vectors
/// share storage and RS evaluations in the indexed representation. The dense codeword is 2^R times the words. Released, only the tree's digest layers, the root and the OOD sample stay; the opening re-creates the rest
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

/// A stand-in for the released words (one row of zeros): the layout's shape, none of its data.
pub(super) fn placeholder_layout(folding: usize) -> p3_sumcheck::layout::SuffixProver<F, EF> {
    words_layout(vec![F::new(0); 1 << folding], folding)
}

pub(super) fn words_layout(elements: Vec<F>, folding: usize) -> p3_sumcheck::layout::SuffixProver<F, EF> {
    use p3_sumcheck::layout::{Layout, SuffixProver, Table};
    let len = elements.len();
    let table = Table::new(p3_matrix::dense::RowMajorMatrix::new(elements, len));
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

/// W3: re-creates what [`release`] released, from the slot's carriers: the words, the layout built exactly as the
/// commit built it, and the codeword encoded exactly as the commit encoded it (Plonky3's encoder on the same
/// message), put back as the tree's leaves. Rows are spot-checked against the committed root.
pub(super) fn restore(data: &mut WhirData, g: &Geometry, carriers: Carriers<'_>, root: &[u8; 32]) -> PcsResult<()> {
    use p3_commit::{Encoder, Mmcs as _};
    let _span = crate::runtime::measure::span("whir.restore");
    let words = words64(carriers, 1 << g.log)?;
    let elements = PackedWords::<F>::from_word_vec(words).ok_or(PcsError::Witness("packed words".into()))?.into_elements();
    let folding = g.folds[0];
    let codeword = {
        let _span = crate::runtime::measure::span("whir.restore.encode");
        let width = 1 << folding;
        let rate = g.profile.log_inv_rate;
        match p3_binary_pcs::whir::IndexedCodeword::encode(&elements, width, rate) {
            Some(indexed) => super::codeword::InitialRows::Indexed(indexed),
            None => super::codeword::InitialRows::Dense(Domain::default().encode_batch_borrowed(
                p3_matrix::dense::RowMajorMatrixView::new(&elements, width), rate,
            )),
        }
    };
    data.data.layout = words_layout(elements, folding);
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
