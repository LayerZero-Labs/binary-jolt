//! W3, prover only: the commitment of a slot whose codeword is released ([`super::Residency::Release`]) without ever
//! holding that codeword whole. The encoder hands the Merkle tree the codeword one coset at a time: each of the 2^R
//! cosets (`domain_point(c · 2^m) + S_m`, m the message's row bits) is the message transformed over that coset, the
//! same transform and the same rows the whole-codeword encoder writes, so the leaf digests, the tree and the root are
//! the same bytes. Only one coset (the message's size) is resident at a time, instead of 2^R of them.
//!
//! What it gives the tree as the leaf matrix is a placeholder of the codeword's shape over zero pages nothing reads
//! (the allocator's lazily zeroed mapping, so it costs no memory): the commit drops it right away, and the opening
//! puts back the rows it reads, re-encoded the same way ([`codeword_rows`], a few columns at a time, each row checked
//! against the root), before any row is read.

use super::params::{Domain, EF, F};
use p3_binary_dft::{domain_point, LchNtt};
use p3_commit::{Encoder, RowSink};
use p3_field::PrimeCharacteristicRing;
use p3_matrix::dense::{RowMajorMatrix, RowMajorMatrixView};
use p3_whir::{SecurityAssumption, WhirDomain, WhirQueryPoint};

/// [`Domain`] whose borrowed, streamed encode (the commitment's) goes coset by coset; every other use is
/// [`Domain`]'s own.
#[derive(Clone, Debug, Default)]
pub struct StreamedCommit(Domain);

impl Encoder<F> for StreamedCommit {
    fn encode_batch(&self, message: RowMajorMatrix<F>, log_inv_rate: usize) -> RowMajorMatrix<F> {
        self.0.encode_batch(message, log_inv_rate)
    }

    fn encode_batch_padded(&self, message: RowMajorMatrix<F>, log_inv_rate: usize) -> RowMajorMatrix<F> {
        self.0.encode_batch_padded(message, log_inv_rate)
    }

    fn encode_batch_borrowed(&self, message: RowMajorMatrixView<'_, F>, log_inv_rate: usize) -> RowMajorMatrix<F> {
        self.0.encode_batch_borrowed(message, log_inv_rate)
    }

    /// The codeword's rows to `sink`, coset by coset through one message-sized buffer (each coset transformed from the
    /// message where it lies, its rows handed over while still in cache: `LchNtt::coset_ntt_borrowed_with`); returns
    /// the zero placeholder.
    fn encode_batch_borrowed_with(&self, message: RowMajorMatrixView<'_, F>, log_inv_rate: usize, sink: &RowSink<'_, F>) -> RowMajorMatrix<F> {
        let width = message.width;
        let len = message.values.len();
        assert!(width > 0 && len.is_multiple_of(width) && (len / width).is_power_of_two(), "a message of 2^m rows");
        let mut buffer = F::zero_vec(len);
        for coset in 0..1usize << log_inv_rate {
            LchNtt::<F>::default().coset_ntt_borrowed_with(&mut buffer, message, coset, sink);
        }
        drop(buffer);
        RowMajorMatrix::new(F::zero_vec(len << log_inv_rate), width)
    }
}

impl WhirDomain<F, EF> for StreamedCommit {
    fn protocol_id(&self) -> &'static [u8] {
        <Domain as WhirDomain<F, EF>>::protocol_id(&self.0)
    }

    fn supports_security_assumption(&self, assumption: SecurityAssumption) -> bool {
        <Domain as WhirDomain<F, EF>>::supports_security_assumption(&self.0, assumption)
    }

    fn stratified_queries(&self) -> bool {
        <Domain as WhirDomain<F, EF>>::stratified_queries(&self.0)
    }

    fn max_log_domain_size(&self) -> usize {
        <Domain as WhirDomain<F, EF>>::max_log_domain_size(&self.0)
    }

    fn encode_extension_batch_padded(&self, message: RowMajorMatrix<EF>, log_inv_rate: usize) -> RowMajorMatrix<EF> {
        <Domain as WhirDomain<F, EF>>::encode_extension_batch_padded(&self.0, message, log_inv_rate)
    }

    fn encode_extension_batch_borrowed(&self, message: RowMajorMatrixView<'_, EF>, log_inv_rate: usize) -> RowMajorMatrix<EF> {
        <Domain as WhirDomain<F, EF>>::encode_extension_batch_borrowed(&self.0, message, log_inv_rate)
    }

    fn query_point(&self, log_domain_size: usize, num_variables: usize, index: usize) -> WhirQueryPoint<F> {
        <Domain as WhirDomain<F, EF>>::query_point(&self.0, log_domain_size, num_variables, index)
    }
}

/// Message columns one re-encode of [`codeword_rows`] transforms at a time (each column is its own transform).
const GROUP: usize = 16;

/// The codeword matrix (2^R · `len` elements, rows of `width`) over zero pages, with the rows at `indices` written:
/// each coset holding one of them is re-encoded [`GROUP`] message columns at a time (the transform is column by
/// column, so these are the same values), only as far as those rows need (`LchNtt::shifted_ntt_batch_rows`: the
/// stages above its contiguous tiles, then the tiles holding a wanted row), through one buffer of the message's
/// height and `GROUP` columns, which
/// `message(columns, buffer)` fills with those columns of the committed message, row by row. The other rows stay
/// unwritten zero pages, so the matrix costs the written rows' pages, and the buffer 1/4 of the message (rows of 64).
pub fn codeword_rows(message: impl Fn(std::ops::Range<usize>, &mut [F]), len: usize, width: usize, log_inv_rate: usize, indices: &[usize]) -> RowMajorMatrix<F> {
    assert!(width > 0 && len.is_multiple_of(width) && (len / width).is_power_of_two(), "a message of 2^m rows");
    let height = len / width;
    let log_message = height.trailing_zeros() as usize;
    let group = if width.is_multiple_of(GROUP) { GROUP } else { width };
    let mut leaves = F::zero_vec(len << log_inv_rate);
    let mut buffer: Option<Vec<F>> = None;
    for coset in 0..1usize << log_inv_rate {
        let rows = coset << log_message..(coset + 1) << log_message;
        let hit: Vec<usize> = indices.iter().copied().filter(|i| rows.contains(i)).collect();
        if hit.is_empty() {
            continue;
        }
        for first in (0..width).step_by(group) {
            let mut values = buffer.take().unwrap_or_else(|| F::zero_vec(height * group));
            message(first..first + group, &mut values);
            let wanted: Vec<usize> = hit.iter().map(|i| i - rows.start).collect();
            let encoded = LchNtt::<F>::default().shifted_ntt_batch_rows(RowMajorMatrix::new(values, group), domain_point::<F>(rows.start), &wanted);
            for &i in &hit {
                let at = (i - rows.start) * group;
                leaves[i * width + first..i * width + first + group].copy_from_slice(&encoded.values[at..at + group]);
            }
            buffer = Some(encoded.values);
        }
    }
    RowMajorMatrix::new(leaves, width)
}

#[cfg(test)]
mod tests {
    use super::*;
    use p3_binary_dft::AdditiveNtt;

    fn message(len: usize) -> Vec<F> {
        (0..len as u64).map(|i| F::new(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i >> 7))).collect()
    }

    /// The selective transform's wanted rows are the whole transform's, over a matrix of many tiles, on every coset; the
    /// other rows are left part-way.
    #[test]
    fn selective_rows_are_the_transforms() {
        let (width, log_n) = (8usize, 16usize);
        let values = message(width << log_n);
        let wanted = [0usize, 1, 777, 4096, 4097, 30000, (1 << log_n) - 1];
        for coset in 0..4usize {
            let shift = domain_point::<F>(coset << log_n);
            let full = LchNtt::<F>::default().shifted_ntt_batch(RowMajorMatrix::new(values.clone(), width), shift);
            let some = LchNtt::<F>::default().shifted_ntt_batch_rows(RowMajorMatrix::new(values.clone(), width), shift, &wanted);
            for &r in &wanted {
                assert_eq!(full.values[r * width..(r + 1) * width], some.values[r * width..(r + 1) * width], "row {r}, coset {coset}");
            }
            assert_ne!(full.values, some.values, "the other rows are left part-way");
        }
    }

    /// The streamed commit hands the sink every row of the whole-codeword encoder's codeword, once, under its row number.
    #[test]
    fn streamed_rows_are_the_encoders() {
        for (width, log_rows) in [(64usize, 12usize), (4, 6)] {
            let (len, rate) = (width << log_rows, 2usize);
            let values = message(len);
            let full = Domain::default().encode_batch_borrowed(RowMajorMatrixView::new(&values, width), rate);
            let seen = std::sync::Mutex::new(vec![None; len << rate]);
            let sink = |first: usize, rows: &[F]| {
                let mut seen = seen.lock().unwrap();
                for (i, &v) in rows.iter().enumerate() {
                    assert!(seen[first * width + i].replace(v).is_none(), "row {} handed over twice", first + i / width);
                }
            };
            StreamedCommit::default().encode_batch_borrowed_with(RowMajorMatrixView::new(&values, width), rate, &sink);
            let seen: Vec<F> = seen.into_inner().unwrap().into_iter().map(|v| v.expect("every row handed over")).collect();
            assert!(seen == full.values, "width {width}");
        }
    }

    /// [`codeword_rows`]' rows (a few columns at a time, selectively) are the whole-codeword encoder's.
    #[test]
    fn codeword_rows_are_the_encoders() {
        let (width, log_rows, rate) = (64usize, 12usize, 2usize);
        let len = width << log_rows;
        let values = message(len);
        let full = Domain::default().encode_batch_borrowed(RowMajorMatrixView::new(&values, width), rate);
        let indices = [3usize, 1000, 4095, 4096, 9999, 12288, (1 << (log_rows + rate)) - 1];
        let fill = |columns: std::ops::Range<usize>, out: &mut [F]| {
            for (o, row) in out.chunks_exact_mut(columns.len()).zip(values.chunks_exact(width)) {
                o.copy_from_slice(&row[columns.clone()]);
            }
        };
        let rows = codeword_rows(fill, len, width, rate, &indices);
        for &i in &indices {
            assert_eq!(rows.values[i * width..(i + 1) * width], full.values[i * width..(i + 1) * width], "row {i}");
        }
    }
}
