// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
use alloc::vec::Vec;

use p3_commit::{ExtensionMmcs, Mmcs};
use p3_field::{ExtensionField, Field, PackedFieldExtension, PackedValue};
use p3_matrix::dense::{DenseMatrix, RowMajorMatrix, RowMajorMatrixView, RowMajorMatrixViewMut};
use p3_matrix::extension::FlatMatrixView;
use p3_matrix::{Dimensions, Matrix};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::poly::{PolyMaybePacked, PolyMaybePackedView};
use p3_sumcheck::strategy::VariableOrder;
use tracing::info_span;

/// A vector of `len` zeros, written by every worker.
///
/// A recycled allocation is not zero already, and one thread clearing it would serialise the commit.
fn zeroed<EF: Field>(len: usize) -> Vec<EF> {
    let mut values = Vec::with_capacity(len);
    let chunk = min_task_len(len, size_of::<EF>());
    values.spare_capacity_mut()[..len]
        .par_chunks_mut(chunk)
        .for_each(|slots| {
            for slot in slots {
                slot.write(EF::ZERO);
            }
        });
    // SAFETY: the sweep above initialised every one of the first `len` slots.
    unsafe { values.set_len(len) };
    values
}

use crate::domain::WhirDomain;

/// Encodes and commits a folded extension-field polynomial.
///
/// Runs after each non-final WHIR folding round.
/// The layout mirrors the base-field path, with two differences:
/// - the DFT runs over extension-field values;
/// - the extension MMCS views each extension row as base-field data for the Merkle tree.
///
/// `poly` is borrowed as a [`PolyMaybePackedView`] over the live sumcheck buffer.
/// No intermediate scalar copy is materialized.
#[allow(clippy::type_complexity)]
pub(crate) fn commit_extension<F, EF, Dft, MT>(
    order: VariableOrder,
    dft: &Dft,
    extension_mmcs: &ExtensionMmcs<F, EF, MT>,
    poly: PolyMaybePackedView<'_, F, EF>,
    folding: usize,
    log_inv_rate: usize,
) -> (
    MT::Commitment,
    <MT as Mmcs<F>>::ProverData<FlatMatrixView<F, EF, DenseMatrix<EF>>>,
)
where
    F: Field,
    EF: ExtensionField<F>,
    Dft: WhirDomain<F, EF>,
    MT: Mmcs<F>,
{
    let num_variables = poly.num_variables();
    let height = (1 << log_inv_rate) * (1 << (num_variables - folding));
    let width = 1 << folding;

    let encoded = match order {
        VariableOrder::Prefix => {
            let padded = info_span!("transpose & pad").in_scope(|| {
                // Allocate the zero-padded codeword buffer once.
                // Trailing rows stay zero and become the Reed-Solomon expansion.
                let mut values = zeroed(height * width);
                let leading = &mut values[..1 << num_variables];
                let src_width = 1 << (num_variables - folding);

                // Transpose the folding blocks straight into the leading rows.
                match poly {
                    // Packed source: fuse the lane unpacking with the transpose; no scalar staging.
                    PolyMaybePacked::Packed(packed) => {
                        EF::ExtensionPacking::unpack_transpose_into(
                            packed.as_slice(),
                            leading,
                            src_width,
                        );
                    }
                    // Scalar source: reuse the cache-blocked transpose directly.
                    PolyMaybePacked::Scalar(scalar) => {
                        RowMajorMatrixView::new(scalar.as_slice(), src_width)
                            .transpose_packable_into(&mut RowMajorMatrixViewMut::new(
                                leading, width,
                            ));
                    }
                }

                RowMajorMatrix::new(values, width)
            });
            info_span!("dft", height = padded.height(), width = padded.width())
                .in_scope(|| dft.encode_extension_batch_padded(padded, log_inv_rate))
        }
        VariableOrder::Suffix => {
            // The folding blocks are already rows, so the message is the live evaluations.
            let (scalar, unpacked) = match poly {
                PolyMaybePacked::Scalar(scalar) => (scalar.into_slice(), None),
                PolyMaybePacked::Packed(packed) => {
                    let unpacked = info_span!("unpack").in_scope(|| {
                        // Each worker unpacks its own run of packed elements.
                        let lanes = F::Packing::WIDTH;
                        let chunk = min_task_len(packed.num_evals(), size_of::<EF>() * lanes);
                        let mut values = EF::zero_vec(packed.num_evals() * lanes);
                        values
                            .par_chunks_mut(chunk * lanes)
                            .zip(packed.as_slice().par_chunks(chunk))
                            .for_each(|(out, packed)| {
                                for (out, value) in out
                                    .iter_mut()
                                    .zip(EF::ExtensionPacking::to_ext_iter(packed.iter().copied()))
                                {
                                    *out = value;
                                }
                            });
                        values
                    });
                    (&[][..], Some(unpacked))
                }
            };
            // BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): where the domain streams its rows, the tree
            // hashes each codeword row as the encoder finishes it, so the codeword is not read again to commit it (a
            // domain on the trait's default hands the rows over once the codeword is done). The same rows in the same
            // order give the same tree. An unpacked message belongs to the encode, which frees it as soon as it returns:
            // only the leaf digests, which take the rows during the encode, are held beside it, not the layers above.
            let dimensions = Dimensions { width, height };
            return info_span!("dft and commit_matrix", height, width).in_scope(|| {
                extension_mmcs.commit_matrix_streamed_flat(dimensions, move |sink| {
                    let codeword = dft.encode_extension_batch_borrowed_with(
                        RowMajorMatrixView::new(unpacked.as_deref().unwrap_or(scalar), width),
                        log_inv_rate,
                        sink,
                    );
                    drop(unpacked);
                    codeword
                })
            });
        }
    };

    info_span!("commit_matrix").in_scope(|| extension_mmcs.commit_matrix(encoded))
}

// BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): a suffix round, committed as its codeword is encoded,
// against the commitment to its whole codeword.
#[cfg(test)]
mod tests {
    use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
    use p3_commit::{ExtensionMmcs, Mmcs};
    use p3_dft::Radix2DFTSmallBatch;
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{Field, PackedValue};
    use p3_matrix::Matrix;
    use p3_matrix::dense::RowMajorMatrixView;
    use p3_merkle_tree::MerkleTreeMmcs;
    use p3_multilinear_util::poly::{Poly, PolyMaybePacked};
    use p3_sumcheck::strategy::VariableOrder;
    use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
    use p3_util::log2_strict_usize;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    use super::commit_extension;
    use crate::domain::WhirDomain;

    type F = BabyBear;
    type EF = BinomialExtensionField<F, 4>;
    type Perm = Poseidon2BabyBear<16>;
    type Packing = <F as Field>::Packing;
    type Inner = MerkleTreeMmcs<
        Packing,
        Packing,
        PaddingFreeSponge<Perm, 16, 8, 8>,
        TruncatedPermutation<Perm, 2, 8, 16>,
        2,
        8,
    >;

    #[test]
    fn a_suffix_round_commits_as_its_whole_codeword() {
        let perm = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(1));
        let mmcs = ExtensionMmcs::<F, EF, _>::new(Inner::new(
            PaddingFreeSponge::new(perm.clone()),
            TruncatedPermutation::new(perm),
            0,
        ));
        let dft = Radix2DFTSmallBatch::<F>::default();
        let mut rng = SmallRng::seed_from_u64(2);
        let k_pack = log2_strict_usize(Packing::WIDTH);
        for (extra, folding, log_inv_rate) in
            [(0, 0, 1), (1, 1, 1), (2, 2, 3), (4, 3, 2), (5, 4, 5)]
        {
            let num_variables = k_pack + extra;
            let folding = folding.min(num_variables);
            let poly = Poly::<EF>::rand(&mut rng, num_variables);
            let packed = poly.pack::<F, EF>();
            let width = 1 << folding;
            let codeword = WhirDomain::<F, EF>::encode_extension_batch_borrowed(
                &dft,
                RowMajorMatrixView::new(poly.as_slice(), width),
                log_inv_rate,
            );
            let (committed, committed_data) = mmcs.commit_matrix(codeword.clone());
            for view in [
                PolyMaybePacked::Scalar(poly.as_view()),
                PolyMaybePacked::Packed(packed.as_view()),
            ] {
                let (root, data) = commit_extension(
                    VariableOrder::Suffix,
                    &dft,
                    &mmcs,
                    view,
                    folding,
                    log_inv_rate,
                );
                let shape = alloc::format!(
                    "{num_variables} variables, folding {folding}, rate 2^-{log_inv_rate}"
                );
                assert_eq!(root, committed, "{shape}");
                assert_eq!(
                    mmcs.get_matrices(&data)[0].values,
                    codeword.values,
                    "{shape}"
                );
                let height = codeword.height();
                for index in [0, height / 2, height - 1] {
                    let (streamed, whole) = (
                        mmcs.open_batch(index, &data),
                        mmcs.open_batch(index, &committed_data),
                    );
                    assert_eq!(streamed.opened_values, whole.opened_values, "{shape}");
                    assert_eq!(streamed.opening_proof, whole.opening_proof, "{shape}");
                }
            }
        }
    }
}
