//! Small independent opening for the WHIR closing-weight regression.

use super::params::{derive_any, Profile, EF, F};
use super::transport::{Event, LiveProver, Tape, TapeVerifier};
use super::*;
use crate::protocol::jt;
use p3_sumcheck::ring_switch::bits::{BitRingSwitch, BitRingSwitchClaims, BitTensor, SuffixTensors};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

fn random_carriers(seed: u64, log: usize) -> Vec<u128> {
    let mut r = rng(seed);
    (0..1usize << log).map(|_| r.random()).collect()
}

fn split(words: &[u128]) -> Vec<u64> {
    words.iter().flat_map(|&w| [w as u64, (w >> 64) as u64]).collect()
}

/// Plonky3's PCS at any size (the oracles run below the certified rows) with the prover's channel challenger.
fn small_pcs<C>(log: usize, profile: Profile) -> p3_binary_pcs::whir::BooleanWhirPcs<F, EF, params::Domain, params::Mmcs, C>
where
    C: p3_challenger::FieldChallenger<F>
        + p3_challenger::GrindingChallenger<Witness = F>
        + p3_challenger::CanSampleUniformBits<F>
        + p3_challenger::CanObserve<params::Root>,
{
    pcs_of(derive_any::<C>(log, profile), log).unwrap()
}

fn commit_small(log: usize, words: &[u64]) -> p3_binary_pcs::whir::BooleanWhirData<F, EF, params::Mmcs> {
    use p3_binary_pcs::BooleanMultilinearPcs;
    let pcs = small_pcs::<transport::NullChallenger>(log, Profile::QUARTER);
    pcs.commit_packed(PackedWords::<F>::from_word_vec(words.to_vec()).unwrap(), &mut transport::NullChallenger).unwrap().1
}

/// For W-I1 (`tests::w_i1_the_closing_weight_fails_closed`): the deferred ring switch's closing weight, from an honest
/// opening's reduction, evaluates at a point of the packing's μ variables and refuses one of μ + 1 or μ − 1.
pub(super) fn closing_weight_refuses_a_point_of_another_length() {
    let log = 8;
    let mu = log + 1;
    let words = split(&random_carriers(21, log));
    let mut r = rng(22);
    let z: Vec<EF> = (0..mu).map(|_| r.random()).collect();
    let openings = [ood_opening(&z)];
    let data = commit_small(log, &words);
    let pcs = small_pcs::<LiveProver<'_>>(log, Profile::QUARTER);
    let mut ch = jt::prover(b"oracle W-I1");
    let mut live = LiveProver::new(&mut ch, true);
    let (values, proof) = pcs.open_weighted_deferred(data, &openings, &[], &mut live).unwrap();
    let events = live.events.take().unwrap();
    live.finish().unwrap();
    let reductions = openings.iter().map(|o| BitRingSwitch::with_low_weights(&o.high, &o.low_weights).unwrap()).collect();
    let claims = BitRingSwitchClaims::new(reductions).unwrap();
    let mut tape = TapeVerifier::new(Tape { events });
    let closing = claims.verify_deferred(&proof.reduction, &values, &mut tape).unwrap();
    assert!(closing.weight_at(&Point::new(vec![EF::ONE; mu])).is_ok());
    for len in [mu - 1, mu + 1] {
        assert!(closing.weight_at(&Point::new(vec![EF::ONE; len])).is_err(), "a point of {len} variables");
    }
}

/// The deferred ring switch's suffix banks, `bank_b = sum_x eq(head, x) ⊗ t'(x, b)`, formed term by term from the
/// big-endian equality table of the claim's leading coordinates (as Plonky3's own `suffix_tensors` forms them).
fn dense_banks(words: &[u64], high: &[EF], depth: usize) -> SuffixTensors<EF, F> {
    let head = eq_table_be(&high[..high.len() - depth]);
    let banks = (0..1usize << depth)
        .map(|bank| {
            let mut columns = vec![EF::ZERO; 1 << LOG_WORD];
            for (x, &weight) in head.iter().enumerate() {
                let mut word = words[(x << depth) | bank];
                while word != 0 {
                    columns[word.trailing_zeros() as usize] += weight;
                    word &= word - 1;
                }
            }
            BitTensor::from_columns(&columns)
        })
        .collect();
    SuffixTensors::new(banks).expect("a power of two banks")
}

/// For the ring-switch bank kernels (`p3-sumcheck`'s `suffix_bank_tensors_many` and its bit-block path): an opening of
/// two claims (an OOD claim and a point claim, as a slot's) that computes the suffix banks records the transcript of the
/// same opening with the banks held, formed here term by term; a held bank with one coordinate flipped does not.
/// Sizes: below one group of rows (the sweep), one tile, several tiles, and several outer blocks of the factored table;
/// a zero tail (a stacked trace past its last column) and a zero bank; both claims computed, both held, and one held
/// with the other computed. Each opening checks the path it took at the prover's bank pass: the kernel on a build that
/// has it (from 2^9 carriers), the sweep otherwise, none with every bank held; exactly, one test at a time. The totals
/// are printed ("suffix bank passes: kernel K sweep S") for a check that does not trust the build's own cfg.
pub(super) fn computed_suffix_banks_are_the_dense_sums() {
    let passes = p3_sumcheck::ring_switch::bits::bank_passes;
    let one_at_a_time = std::env::var("RUST_TEST_THREADS").is_ok_and(|v| v == "1");
    let start = passes();
    for (log, seed) in [(6usize, 31u64), (9, 32), (14, 33), (21, 34)] {
        let mu = log + 1;
        let mut words = split(&random_carriers(seed, log));
        let depth = small_pcs::<transport::NullChallenger>(log, Profile::QUARTER).first_folding();
        let len = words.len();
        words[len - len / 4..].fill(0);
        for row in 0..len >> depth {
            words[row << depth] = 0;
        }
        let mut r = rng(seed + 100);
        let z: Vec<EF> = (0..mu).map(|_| r.random()).collect();
        let point: Vec<EF> = (0..mu + LOG_WORD).map(|_| r.random()).collect();
        let openings = [ood_opening(&z), WeightedOpening::at_point(&Point::new(point), LOG_WORD)];
        let held: Vec<SuffixTensors<EF, F>> =
            openings.iter().map(|o| dense_banks(&words, o.high.as_slice(), depth)).collect();
        assert!(held.iter().all(|h| h.depth() == depth), "the depth the deferred prover splits at");
        // The path each opening takes, observed at the prover's own bank pass as (kernel, sweep) pass counts: a
        // computing opening takes the bit-block kernel wherever the build has it and a group of rows exists, and the
        // sweep otherwise; an opening with every bank held runs no pass. One test at a time (RUST_TEST_THREADS=1, as
        // the gates run it) the counts move by exactly that; with tests alongside, theirs may add to the counts, so
        // only the path this opening must take is checked to have moved.
        let kernel_build = cfg!(all(
            target_arch = "x86_64",
            target_feature = "gfni",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ));
        let kernel = kernel_build && (len >> depth) >= 8;
        let record = |splits: &[Option<&SuffixTensors<EF, F>>]| -> Vec<Event> {
            let data = commit_small(log, &words);
            let pcs = small_pcs::<LiveProver<'_>>(log, Profile::QUARTER);
            let mut ch = jt::prover(b"oracle suffix banks");
            let mut live = LiveProver::new(&mut ch, true);
            pcs.open_weighted_deferred(data, &openings, splits, &mut live).unwrap();
            let events = live.events.take().unwrap();
            live.finish().unwrap();
            events
        };
        let observed = |splits: &[Option<&SuffixTensors<EF, F>>], what: &str| -> Vec<Event> {
            let computes = splits.len() < openings.len() || splits.iter().any(Option::is_none);
            let expected = match (computes, kernel) {
                (false, _) => (0, 0),
                (true, true) => (1, 0),
                (true, false) => (0, 1),
            };
            let before = passes();
            let events = record(splits);
            let after = passes();
            let moved = (after.0 - before.0, after.1 - before.1);
            if one_at_a_time {
                assert_eq!(moved, expected, "2^{log} carriers, {what}: (kernel, sweep) passes");
            } else {
                assert!(moved.0 >= expected.0 && moved.1 >= expected.1, "2^{log} carriers, {what}: the path taken");
            }
            if !kernel_build {
                assert_eq!(after.0, 0, "2^{log} carriers, {what}: no kernel on this build");
            }
            events
        };
        let computed = observed(&[], "both claims computed");
        let held_both = observed(&[Some(&held[0]), Some(&held[1])], "both claims held");
        assert_eq!(computed, held_both, "2^{log} carriers: computed against held banks");
        // One claim held and the other computed: the computed claim passes alone through the same bank pass.
        let point_alone = observed(&[Some(&held[0]), None], "the point claim computed alone");
        assert_eq!(computed, point_alone, "2^{log} carriers: the point claim's banks computed alone");
        let ood_alone = observed(&[None, Some(&held[1])], "the OOD claim computed alone");
        assert_eq!(computed, ood_alone, "2^{log} carriers: the OOD claim's banks computed alone");
        let mut flipped = held[1].banks().to_vec();
        flipped[1] += BitTensor::exterior_product(EF::ONE, F::ONE);
        let flipped = SuffixTensors::new(flipped).unwrap();
        // The prover's own debug cross-check of the first fold's sum may refuse the wrong banks; otherwise the
        // transcript differs. Every bank is held, so no pass runs, whether the prover finishes or panics.
        let before = passes();
        let wrong = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| record(&[Some(&held[0]), Some(&flipped)])));
        let after = passes();
        if one_at_a_time {
            assert_eq!(after, before, "2^{log} carriers, a flipped held bank: (kernel, sweep) passes");
        }
        assert!(wrong.map_or(true, |events| events != computed), "2^{log} carriers: the held banks are read");
    }
    let end = passes();
    println!("suffix bank passes: kernel {} sweep {}", end.0 - start.0, end.1 - start.1);
}


#[test]
fn sparse_suffix_banks_equal_the_dense_oracle() {
    let mut r = rng(307);
    for (depth, head) in [(0usize, 0usize), (2, 3), (6, 11)] {
        let n = depth + head;
        let openings = [0, 1].map(|_| ood_opening(&(0..n).map(|_| r.random()).collect::<Vec<_>>()));
        let mut words = vec![0u64; 1 << n];
        for (i, word) in words.iter_mut().enumerate() {
            if i % 3 != 0 {
                *word = 1u64 << (r.random::<u32>() % 64);
            }
        }
        // A dense outlier in an unsampled row must keep every set bit.
        if head > 6 {
            words[5] = u64::MAX;
        }
        let packed: Vec<_> = words.iter().copied().map(F::new).collect();
        let banks = super::sparse::suffix_banks(&packed, &openings, depth).unwrap();
        for i in 0..2 {
            assert_eq!(banks[i], dense_banks(&words, openings[i].high.as_slice(), depth));
        }
        let dense = vec![F::new(u64::MAX); words.len()];
        assert!(super::sparse::suffix_banks(&dense, &openings, depth).is_none());
    }
}

#[test]
fn sparse_commitment_rows_match_the_full_encoder_and_hash() {
    use p3_commit::Encoder;
    use p3_matrix::dense::RowMajorMatrix;
    use p3_symmetric::{CryptographicHasher, SerializingHasher};
    use std::sync::Mutex;

    let mut r = rng(509);
    const WIDTH: usize = 8;
    for live in [0, 1, 67, 128, 129, 256] {
        let mut words = vec![F::ZERO; 256 * WIDTH];
        for value in &mut words[..live * WIDTH] {
            *value = F::new(1 << (r.random::<u32>() % 64));
        }
        let input = RowMajorMatrix::new(words, WIDTH);
        let domain = Domain::default();
        let expected = domain.encode_batch(input.clone(), 2);
        assert_eq!(domain.encode_batch_borrowed(input.as_view(), 2), expected);
        let seen = Mutex::new(vec![false; expected.values.len() / WIDTH]);
        let actual = domain.encode_batch_borrowed_with(input.as_view(), 2, &|start, words| {
            let end = start + words.len() / WIDTH;
            assert_eq!(&expected.values[start * WIDTH..end * WIDTH], words);
            for row in &mut seen.lock().unwrap()[start..end] {
                assert!(!std::mem::replace(row, true));
            }
        });
        assert_eq!(actual, expected);
        assert!(seen.into_inner().unwrap().into_iter().all(|v| v));
        let hasher = params::Hash::new(p3_keccak::Keccak256Hash);
        let mut digests = vec![[0u8; 32]; actual.values.len() / WIDTH];
        hasher.hash_many(&actual.values, &mut digests);
        let dense = SerializingHasher::new(p3_keccak::Keccak256Hash);
        for (digest, row) in digests.iter().zip(actual.values.chunks_exact(WIDTH)) {
            let single: [u8; 32] = dense.hash_slice(row);
            assert_eq!(*digest, single);
        }
    }
}

#[test]
fn sparse_rs_columns_match_the_full_transform() {
    use p3_binary_pcs::whir::IndexedCodeword;
    use p3_matrix::Matrix;
    use p3_commit::Encoder;
    use p3_matrix::dense::RowMajorMatrix;

    let mut r = rng(613);
    const WIDTH: usize = 64;
    const HIGH: usize = 256;
    const STRIDE: usize = 1024;
    for alphabet in [9, 512] {
        let indices: Vec<_> = (0..STRIDE).map(|_| r.random::<u32>() as usize % alphabet).collect();
        let mut values = Vec::with_capacity(HIGH * STRIDE);
        for _ in 0..HIGH {
            let row: Vec<_> = (0..alphabet).map(|_| F::new(1 << (r.random::<u32>() % 64))).collect();
            values.extend(indices.iter().map(|&i| row[i]));
        }
        let message = RowMajorMatrix::new(values, WIDTH);
        let domain = Domain::default();
        for rate in [1, 2] {
            let expected = domain.encode_batch(message.clone(), rate);
            let indexed = IndexedCodeword::encode(&message.values, WIDTH, rate);
            if alphabet == 512 {
                assert!(indexed.is_none());
                continue;
            }
            let indexed = indexed.expect("repeated upper polynomials");
            assert_eq!(indexed.dimensions(), expected.dimensions());
            assert_eq!(indexed.source_words(), message.values);
            if rate == 1 {
                let depth = WIDTH.trailing_zeros() as usize;
                let n = message.values.len().trailing_zeros() as usize;
                let openings = [0, 1].map(|_| ood_opening(&(0..n).map(|_| r.random()).collect::<Vec<_>>()));
                let indexed_banks = super::sparse::indexed_banks(&indexed, &openings, depth).unwrap();
                let direct = super::sparse::suffix_banks(&message.values, &openings, depth).unwrap();
                assert_eq!(indexed_banks, direct);
            }
            let coset = indexed.coset_rows();
            let mut scratch = vec![F::ZERO; coset * WIDTH];
            for (q, rows) in expected.values.chunks_exact(coset * WIDTH).enumerate() {
                indexed.write_coset(q, &mut scratch);
                assert_eq!(scratch.iter().zip(rows).position(|(a,b)| a != b), None);
                for index in [q * coset, (q + 1) * coset - 1] {
                    assert_eq!(indexed.row(index).unwrap().into_iter().collect::<Vec<_>>(), expected.values[index*WIDTH..(index+1)*WIDTH]);
                }
            }
        }
    }
}

#[test]
fn sparse_rs_checks_dictionary_matches_and_declines_random_columns() {
    use p3_binary_pcs::whir::IndexedCodeword;
    const WIDTH: usize = 64;
    const ROWS: usize = 1024;
    // At the first split (7 high variables), column 0 and the zero column have the
    // same rolling fingerprint. Their actual coefficient vectors differ.
    let mut words = vec![F::ZERO; WIDTH * ROWS];
    let high = 128;
    let stride = words.len() / high;
    words[0] = F::ONE;
    words[(high - 1) * stride] = F::new(0x9e3779b97f4a7c15u64.wrapping_pow(127));
    if let Some(indexed) = IndexedCodeword::encode(&words, WIDTH, 2) {
        assert_eq!(indexed.source_words(), words);
    }
    let mut r = rng(701);
    for word in &mut words {
        *word = F::new(1 << (r.random::<u32>() % 64));
    }
    assert!(IndexedCodeword::encode(&words, WIDTH, 2).is_none());
}

#[test]
fn large_sparse_dictionary_binds_repeated_positions_within_banks() {
    use p3_binary_pcs::whir::IndexedCodeword;
    let mut r = rng(713);
    const BANKS: usize = 64;
    const ENTRIES: usize = 4096;
    const STRIDE: usize = 32_768;
    const HIGH: usize = 16;
    let mut words = Vec::with_capacity(HIGH * STRIDE);
    for h in 0..HIGH {
        // Every entry occurs in the first low rows. The remaining positions repeat four
        // entries per bank. Unique low words give the complete vectors distinct fingerprints.
        words.extend((0..STRIDE).map(|i| {
            let id = if i < ENTRIES { i } else { i % (4 * BANKS) };
            let bits = match h {
                0 => id as u64,
                1..=4 => 1 << (7 * h),
                _ => 0,
            };
            F::new(bits)
        }));
    }
    let indexed = IndexedCodeword::encode(&words, BANKS, 1).unwrap();
    assert_eq!(indexed.source().2, ENTRIES);
    let openings = [0, 1].map(|_| ood_opening(&(0..words.len().trailing_zeros()).map(|_| r.random()).collect::<Vec<_>>()));
    let depth = BANKS.trailing_zeros() as usize;
    let grouped = super::sparse::indexed_banks(&indexed, &openings, depth).unwrap();
    let direct = super::sparse::suffix_banks(&words, &openings, depth).unwrap();
    assert_eq!(grouped, direct);
}

#[test]
fn sparse_cosets_match_dense_with_shared_radix8_tails() {
    use p3_binary_pcs::whir::IndexedCodeword;
    use p3_commit::Encoder;
    use p3_matrix::{dense::RowMajorMatrix, Matrix};
    const WIDTH: usize = 64;
    const STRIDE: usize = 1 << 16;
    const HIGH: usize = 16;
    let mut words = Vec::with_capacity(HIGH * STRIDE);
    for h in 0..HIGH {
        words.extend((0..STRIDE).map(|i| {
            // The first eighth has independent constants. The other seven eighths
            // repeat the same 64 tail tuples even when the constants differ.
            let id = if i < STRIDE / 8 { i } else { 64 * (i / (STRIDE / 8)) + i % 64 };
            F::new(if h == 0 { id as u64 } else { 1 << ((h + id % 8) % 64) })
        }));
    }
    let indexed = IndexedCodeword::encode(&words, WIDTH, 2).unwrap();
    assert_eq!(indexed.source().2, STRIDE / 8);
    let expected = Domain::default().encode_batch(RowMajorMatrix::new(words, WIDTH), 2);
    let mut out = vec![F::ZERO; STRIDE];
    for q in [0, 3, 29, 63] {
        indexed.write_coset(q, &mut out);
        assert_eq!(out, expected.values[q * STRIDE..(q + 1) * STRIDE]);
        let rows = STRIDE / WIDTH;
        for r in [0, 1, rows / 3, rows - 1] {
            let i = q * rows + r;
            assert_eq!(indexed.row(i).unwrap().into_iter().collect::<Vec<_>>(), expected.values[i * WIDTH..(i + 1) * WIDTH]);
        }
    }
}

#[test]
fn packed_suffix_fold_reuses_only_equal_rows() {
    use p3_multilinear_util::{point::Point, poly::PolyView, split_eq::SplitEq};
    let mut rng = rng(0xd07);
    let point = Point::new((0..6).map(|_| rng.random::<EF>()).collect());
    let scale = rng.random::<EF>();
    let scalar = SplitEq::<F, EF>::new_unpacked(&point, scale);
    let packed = SplitEq::<F, EF>::new_packed(&point, scale);
    let mut words = vec![F::ZERO; 8192 * 64];
    for (i, row) in words.chunks_exact_mut(64).enumerate() {
        // Most rows come in equal runs, except for short runs and a differing final word.
        let label = i / 5;
        row[1] = F::new(label as u64);
        row[63] = F::new((label + usize::from(i % 19 == 0)) as u64);
    }
    let mut expected = vec![EF::ZERO; 8192];
    let mut actual = vec![EF::ZERO; 8192];
    scalar.compress_suffix_into(&mut expected, PolyView::new(&words));
    packed.compress_suffix_into(&mut actual, PolyView::new(&words));
    assert_eq!(expected, actual);
}
