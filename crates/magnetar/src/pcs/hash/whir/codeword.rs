//! Storage for the first WHIR codeword. A repeated high-coordinate polynomial is encoded
//! once. The prover hashes the low-dimensional cosets in parallel and retains their indices.
use super::*;
use p3_binary_pcs::whir::IndexedCodeword;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use p3_merkle_tree::MerkleTree;
use p3_sumcheck::layout::{Layout as P3Layout, SuffixProver, Table};
use p3_symmetric::CryptographicHasher;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum InitialRows {
    Dense(RowMajorMatrix<F>),
    Indexed(IndexedCodeword),
}

impl Matrix<F> for InitialRows {
    fn width(&self) -> usize {
        match self {
            Self::Dense(rows) => rows.width(),
            Self::Indexed(rows) => rows.width(),
        }
    }

    fn height(&self) -> usize {
        match self {
            Self::Dense(rows) => rows.height(),
            Self::Indexed(rows) => rows.height(),
        }
    }

    unsafe fn row_unchecked(&self, index: usize) -> impl IntoIterator<Item = F, IntoIter = impl Iterator<Item = F> + Send + Sync> {
        match self {
            Self::Dense(rows) => rows.values[index * rows.width..(index + 1) * rows.width].to_vec(),
            Self::Indexed(rows) => rows.row(index).unwrap().into_iter().collect(),
        }
    }
}

type Layout = SuffixProver<F, EF>;
type Data = BooleanWhirData<F, EF, Mmcs, InitialRows>;

pub(super) fn indexed(data: &Data) -> Option<&IndexedCodeword> {
    use p3_commit::Mmcs as _;
    match mmcs().get_matrices(&*data.merkle_data).as_slice() {
        [InitialRows::Indexed(codeword)] => Some(codeword),
        _ => None,
    }
}

pub(super) fn commit(elements: Vec<F>, g: &Geometry) -> (Root, Data) {
    let folding = g.folds[0];
    let rate = g.profile.log_inv_rate;
    let width = 1 << folding;
    let source_len = elements.len();
    let indexed = IndexedCodeword::encode(&elements, width, rate);
    let table = Table::new(RowMajorMatrix::new(elements, source_len));
    let witness = <Layout as P3Layout<F, EF>>::new_witness(vec![table], folding);
    let Some(indexed) = indexed else {
        let (layout, root, tree) = <Layout as P3Layout<F, EF>>::commit(&Domain::default(), &mmcs(), witness, folding, rate);
        return (root, Data::from_parts(layout, Arc::new(tree.map_leaves(InitialRows::Dense))));
    };

    let hash = params::Hash::new(p3_keccak::Keccak256Hash);
    let compress = params::Compress::new(p3_keccak::Keccak256Hash);
    let coset = indexed.coset_rows();
    let mut digests = vec![[0u8; 32]; indexed.height()];
    digests.par_chunks_mut(coset).enumerate().for_each_init(
        || vec![F::ZERO; coset * width],
        |scratch, (q, out)| {
            indexed.write_coset(q, scratch);
            hash.hash_many(scratch, out);
        },
    );
    let tree = MerkleTree::new_over_leaf_digests::<F, u8, _, _>(&hash, &compress, InitialRows::Indexed(indexed), digests);
    let root = tree.cap(0);
    let layout = <Layout as P3Layout<F, EF>>::from_witness(witness);
    (root, Data::from_parts(layout, Arc::new(tree)))
}
