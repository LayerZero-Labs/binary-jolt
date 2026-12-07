//! First-fold tensors of a sparse packed witness. Before binding, every set bit contributes
//! its row's equality weight directly to a column of its bank.
use super::{eq_table_be, WeightedOpening, EF, F};
use p3_field::PrimeCharacteristicRing;
use p3_sumcheck::ring_switch::bits::{BitTensor, SuffixTensors};
use rayon::prelude::*;

/// Return both claims' tensors for low-density inputs. A sample only selects the algorithm.
/// Every selected input, including unsampled dense words, is evaluated exactly.
pub(super) fn suffix_banks(words: &[F], openings: &[WeightedOpening<EF>; 2], depth: usize) -> Option<[SuffixTensors<EF, F>; 2]> {
    let width = 1usize << depth;
    let rows = words.len() / width;
    let samples = rows.min(32);
    let set_bits: usize = (0..samples)
        .map(|i| {
            let start = (i * (rows / samples) + (rows / samples) / 2) * width;
            words[start..start + width]
                .iter()
                .map(|w| w.to_bits().count_ones() as usize)
                .sum::<usize>()
        })
        .sum();
    // The GFNI kernel already computes dense products eight rows at a time.
    let max_density = if cfg!(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    )) {
        1
    } else {
        16
    };
    if set_bits > max_density * samples * width {
        return None;
    }

    let weights = openings.each_ref().map(|o| {
        let head = &o.high.as_slice()[..o.high.num_variables() - depth];
        let split = head.len() / 2;
        (eq_table_be(&head[..split]), eq_table_be(&head[split..]))
    });
    // Each task owns eight adjacent bank words (one cache line). The equality tables need
    // O(sqrt(rows)) space. No per-row extension-field polynomial or copy of the witness is held.
    const BANKS: usize = 8;
    let mut columns = vec![[[EF::ZERO; 64]; 2]; width];
    columns.par_chunks_mut(BANKS).enumerate().for_each(|(group, columns)| {
        let start = BANKS * group;
        let block = weights[0].1.len();
        for (hi, chunk) in words.chunks_exact(block * width).enumerate() {
            for (lo, row) in chunk.chunks_exact(width).enumerate() {
                let run = &row[start..start + columns.len()];
                if run.iter().all(|v| v.to_bits() == 0) {
                    continue;
                }
                let [a, b] = weights.each_ref().map(|(outer, inner)| outer[hi] * inner[lo]);
                for (bank, word) in columns.iter_mut().zip(run) {
                    let mut bits = word.to_bits();
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bank[0][bit] += a;
                        bank[1][bit] += b;
                        bits &= bits - 1;
                    }
                }
            }
        }
    });
    Some([0, 1].map(|claim| {
        let banks = columns.par_iter().map(|columns| BitTensor::from_columns(&columns[claim])).collect();
        SuffixTensors::new(banks).expect("power-of-two bank count")
    }))
}

/// Sample a few banks before sorting their full low-position lists. Repeated entries across
/// different banks alone do not reduce this sweep.
fn repeats_within_banks(indices: &[usize], banks: usize) -> bool {
    let rows = indices.len() / banks;
    const SAMPLE: usize = 128;
    if rows < SAMPLE {
        return false;
    }
    let probes = banks.min(8);
    let mut duplicates = 0;
    for p in 0..probes {
        let bank = p * banks / probes;
        let mut ids: [usize; SAMPLE] = std::array::from_fn(|j| {
            let row = ((j as u64).wrapping_mul(0x9e3779b97f4a7c15) >> (64 - rows.trailing_zeros())) as usize;
            indices[row * banks + bank]
        });
        ids.sort_unstable();
        duplicates += ids.windows(2).filter(|id| id[0] == id[1]).count();
    }
    duplicates * 4 >= probes * SAMPLE
}

/// Bind low equality weights that select the same high polynomial in this bank first.
/// For each high coordinate only distinct entries contribute, and its equality weight
/// multiplies the completed 64 bit-lane sums once.
fn grouped_bank(
    bank: usize, banks: usize, indices: &[usize], words: &[F], entries: usize,
    low_weights: &[Vec<EF>], high_weights: &[Vec<EF>],
) -> [BitTensor<EF, F>; 2] {
    let mut order: Vec<_> = indices[bank..].iter().step_by(banks).copied().enumerate()
        .map(|(j, id)| (id, j)).collect();
    order.sort_unstable_by_key(|&(id, _)| id);
    let groups: Vec<_> = order.chunk_by(|a, b| a.0 == b.0).map(|rows| {
        let mut weights = [EF::ZERO; 2];
        for &(_, j) in rows {
            weights[0] += low_weights[0][j];
            weights[1] += low_weights[1][j];
        }
        (rows[0].0, weights)
    }).collect();
    drop(order);
    let mut columns = [[EF::ZERO; 64]; 2];
    for (h, row) in words.chunks_exact(entries).enumerate() {
        let mut partial = [[EF::ZERO; 64]; 2];
        let mut used = 0;
        for &(id, weights) in &groups {
            let mut bits = row[id].to_bits();
            used |= bits;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                partial[0][bit] += weights[0];
                partial[1][bit] += weights[1];
                bits &= bits - 1;
            }
        }
        while used != 0 {
            let bit = used.trailing_zeros() as usize;
            columns[0][bit] += high_weights[0][h] * partial[0][bit];
            columns[1][bit] += high_weights[1][h] * partial[1][bit];
            used &= used - 1;
        }
    }
    columns.map(|column| BitTensor::from_columns(&column))
}

/// Bind the high coordinates once per dictionary entry. Within a suffix bank, all low
/// positions that point at one entry share its partial evaluation.
pub(super) fn indexed_banks(
    indexed: &p3_binary_pcs::whir::IndexedCodeword,
    openings: &[WeightedOpening<EF>; 2],
    depth: usize,
) -> Option<[SuffixTensors<EF, F>; 2]> {
    let (indices, words, entries) = indexed.source();
    let banks = 1 << depth;
    let low = indices.len() / banks;
    let high = words.len() / entries;
    // Small alphabets hold two bit-column tables per entry, at most 8 MiB. For larger
    // alphabets, group repeated low positions within each bank using bounded worker scratch.
    let group_low = entries > 2048;
    if low > 1 << 18 || (group_low && (high > 128 || !repeats_within_banks(indices, banks))) {
        return None;
    }
    let high_vars = high.trailing_zeros() as usize;
    let (high_weights, low_weights): (Vec<_>, Vec<_>) = openings
        .iter()
        .map(|o| {
            let head = &o.high.as_slice()[..o.high.num_variables() - depth];
            let (high, low) = head.split_at(high_vars);
            (eq_table_be(high), eq_table_be(low))
        })
        .unzip();
    let tensors: Vec<_> = if group_low {
        (0..banks).into_par_iter().map(|bank| {
            grouped_bank(bank, banks, indices, words, entries, &low_weights, &high_weights)
        }).collect()
    } else {
        let partials: Vec<_> = (0..entries)
            .into_par_iter()
            .map(|id| {
                let mut partial = [[EF::ZERO; 64]; 2];
                let mut mask = 0;
                for (h, word) in words[id..].iter().step_by(entries).enumerate() {
                    let mut set = word.to_bits();
                    mask |= set;
                    while set != 0 {
                        let b = set.trailing_zeros() as usize;
                        partial[0][b] += high_weights[0][h];
                        partial[1][b] += high_weights[1][h];
                        set &= set - 1;
                    }
                }
                (mask, partial)
            })
            .collect();
        (0..banks)
            .into_par_iter()
            .map(|bank| {
                let mut weights = vec![[EF::ZERO; 2]; entries];
                for (j, &id) in indices[bank..].iter().step_by(banks).enumerate() {
                    weights[id][0] += low_weights[0][j];
                    weights[id][1] += low_weights[1][j];
                }
                let mut columns = [[EF::ZERO; 64]; 2];
                for ((mask, entry), [a, b]) in partials.iter().zip(weights) {
                    if a == EF::ZERO && b == EF::ZERO {
                        continue;
                    }
                    let mut bits = *mask;
                    while bits != 0 {
                        let v = bits.trailing_zeros() as usize;
                        columns[0][v] += a * entry[0][v];
                        columns[1][v] += b * entry[1][v];
                        bits &= bits - 1;
                    }
                }
                columns.map(|c| BitTensor::from_columns(&c))
            })
            .collect()
    };
    let (first, second) = tensors.into_iter().map(|[a, b]| (a, b)).unzip();
    Some([first, second].map(|v| SuffixTensors::new(v).expect("power-of-two bank count")))
}
