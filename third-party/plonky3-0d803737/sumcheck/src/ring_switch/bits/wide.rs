// Added by LayerZero Labs in 2026 (not from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
//! BINARY-JOLT FORK (perf, prover-only; `local-prover.diff`): the deferred ring switch's suffix banks over 64-bit
//! words, as `8 x 8` bit-block products, parallel over tiles of rows.
//!
//! Bank `b` of claim `c` is `sum_x eq(head_c, x) ⊗ t'(x, b)`, the bit matrix
//!
//! ```text
//!     m[u][v]  =  sum_x bit_u(eq(head_c, x)) * bit_v(t'(x, b))
//! ```
//!
//! [`super::reduction`]'s sweep forms the same sums one outer block at a time: `sum_j inner_j ⊗ t'` against the
//! inner table, then one scaling by the block's outer weight. Here each entry is formed as `outer * inner` (the
//! factored table's own product, so the same field element) and every tile of rows is summed directly. The scaling
//! is `F_2`-linear in the first leg, so both are `sum_x (outer_i * inner_j) ⊗ t'(x, b)`, and every sum is over `F_2`:
//! any split and any order give the same matrix, bit for bit. The banks are the sweep's.
//!
//! The sweep splits over outer blocks only (`2^(n - depth - 14)` of them, two at `n = 21`), and its products take
//! the buckets, since the bit-block kernel of [`super::products`] is shaped for a 128-bit right leg. Here the split
//! is over tiles of at most 512 rows and the right leg is one 64-bit word.

use alloc::vec;
use alloc::vec::Vec;
use core::arch::x86_64::*;

use p3_binary_field::BitCoordinates;
use p3_field::Field;
use p3_maybe_rayon::prelude::*;

use super::basis::Coefficients;
use super::equality::FactoredEquality;
use super::tensor::BitTensor;

/// Terms one bit block spans, one per bit of a byte.
const GROUP: usize = 8;
/// Quadword whose byte `i` is `1 << i`, the input that transposes a matrix operand.
const UNIT: u64 = 0x8040_2010_0804_0201;
/// Quadword whose byte `i` is `1 << (7 - i)`, the transpose with its bytes reversed.
const REVERSED: u64 = 0x0102_0408_1020_4080;
/// Rows of a tile at most: a tile's words then stay in the core's L2 while every bank reads them.
const MAX_TILE: usize = 512;
/// Rows of a tile at least.
const MIN_TILE: usize = 64;
/// Runs of tiles per thread, each summed into its own accumulator.
const RUNS_PER_THREAD: usize = 4;
/// Left blocks one pass over a bank's columns sums, its partial sums held in registers.
const PASS: usize = 8;

/// Whether this path serves the shape: a first leg of 128, 192 or 256 coordinates, one per bit of its little-endian
/// bytes; 64-bit words; at least one group of rows.
pub(super) fn serves<F: BitCoordinates, EF: BitCoordinates>(banks: usize, rows: usize) -> bool {
    matches!(EF::NUM_BYTES, 16 | 24 | 32)
        && Coefficients::<EF>::DIMENSION == 8 * EF::NUM_BYTES
        && Coefficients::<F>::DIMENSION == 64
        && F::NUM_BYTES == 8
        && banks > 0
        && rows.is_power_of_two()
        && rows >= GROUP
}

/// The banks of every claim: `heads[c]` is claim `c`'s factored head table, `source` the packing (`banks` words per
/// row, one row per head entry). `None` when [`serves`] does not admit the shape or the words do not lend their
/// serialized bytes ([`p3_field::RawDataSerializable::as_serialized_bytes`]), which by [`BitCoordinates`] are their coordinates,
/// eight bytes a word, lowest first.
pub(super) fn suffix_banks<F, EF>(
    heads: &[FactoredEquality<EF>],
    source: &[F],
    banks: usize,
) -> Option<Vec<Vec<BitTensor<EF, F>>>>
where
    F: BitCoordinates + Send + Sync,
    EF: BitCoordinates + Field + Send + Sync,
{
    if !serves::<F, EF>(banks, heads.first()?.num_evals()) {
        return None;
    }
    let bytes = F::as_serialized_bytes(source)?;
    assert_eq!(bytes.len(), 8 * source.len(), "eight serialized bytes a word");
    Some(match EF::NUM_BYTES {
        16 => banks_of::<F, EF, 16>(heads, bytes, banks),
        24 => banks_of::<F, EF, 24>(heads, bytes, banks),
        32 => banks_of::<F, EF, 32>(heads, bytes, banks),
        width => unreachable!("`serves` admits a first leg of 16, 24 or 32 bytes, not {width}"),
    })
}

/// [`suffix_banks`] for a first leg of `L` bytes, one bit block per byte; `bytes` holds the words, eight bytes each.
fn banks_of<F, EF, const L: usize>(
    heads: &[FactoredEquality<EF>],
    bytes: &[u8],
    banks: usize,
) -> Vec<Vec<BitTensor<EF, F>>>
where
    F: BitCoordinates + Send + Sync,
    EF: BitCoordinates + Field + Send + Sync,
{
    let claims = heads.len();
    let rows = heads[0].num_evals();
    assert!(
        heads.iter().all(|h| h.num_evals() == rows),
        "one head table size"
    );
    assert!(
        rows.is_power_of_two() && rows >= GROUP,
        "a power of two rows, at least one group"
    );
    assert_eq!(bytes.len(), 8 * rows * banks, "one row of banks per head entry");
    let threads = current_num_threads().max(1);
    // A power of two in `[MIN_TILE, MAX_TILE]`, at most `rows`: a whole number of groups that divides `rows`.
    let tile = (rows / (4 * threads))
        .next_power_of_two()
        .clamp(MIN_TILE, MAX_TILE)
        .min(rows);
    let tiles = rows / tile;
    // Runs of consecutive tiles, a few per thread so that a run of zero tiles cannot leave a thread idle; run `i`
    // starts at tile `i * short + min(i, long)`. Each run sums into its own accumulator (`claims * banks * L * 64`
    // bytes), allocated and written only by the thread that takes the run; a run of zero tiles allocates none.
    let runs = tiles.min(RUNS_PER_THREAD * threads);
    let (short, long) = (tiles / runs, tiles % runs);
    let start = |run: usize| run * short + run.min(long);
    let partials: Vec<Vec<[[u64; 8]; L]>> = (0..runs)
        .into_par_iter()
        .filter_map(|run| {
            let mut acc: Option<Vec<[[u64; 8]; L]>> = None;
            for index in start(run)..start(run + 1) {
                let first = index * tile;
                let block = &bytes[8 * first * banks..8 * (first + tile) * banks];
                if block.chunks(64).all(|line| line.iter().fold(0, |a, &b| a | b) == 0) {
                    continue;
                }
                let lefts: Vec<Vec<[u64; L]>> = heads
                    .iter()
                    // SAFETY: this module is compiled only where the build enables every feature the kernel names.
                    .map(|head| unsafe { left_blocks::<EF, L>(head, first, tile) })
                    .collect();
                let acc = acc.get_or_insert_with(|| vec![[[0u64; 8]; L]; claims * banks]);
                // SAFETY: as above.
                unsafe { tile_sums::<L>(&lefts, block, banks, acc) };
            }
            acc
        })
        .collect();
    // One pass per (claim, bank) pair over its block of every partial sum, the pairs split over the threads.
    // Addition over `F_2` is associative and commutative, so any grouping gives the same bits.
    let tensors: Vec<BitTensor<EF, F>> = (0..claims * banks)
        .into_par_iter()
        .map(|index| {
            let mut sum = [[0u64; 8]; L];
            for partial in &partials {
                for (x, y) in sum.as_flattened_mut().iter_mut().zip(partial[index].as_flattened()) {
                    *x ^= *y;
                }
            }
            tensor::<EF, F, L>(&sum)
        })
        .collect();
    let mut tensors = tensors.into_iter();
    (0..claims).map(|_| tensors.by_ref().take(banks).collect()).collect()
}

/// Word `index` of `bytes`, eight bytes, lowest first.
#[inline(always)]
fn word(bytes: &[u8], index: usize) -> u64 {
    let at = 8 * index;
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

/// The bit blocks of a claim's eq entries for rows `first..first + len`: per group of eight rows, one quadword per
/// byte position `p`, holding byte `p` of the eight entries transposed (byte `i` collects coordinate `8p + i` of
/// every entry, one bit per entry, the last entry lowest).
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn left_blocks<EF: BitCoordinates + Field, const L: usize>(
    head: &FactoredEquality<EF>,
    first: usize,
    len: usize,
) -> Vec<[u64; L]> {
    let block_len = head.block_len();
    let (outer, inner) = (head.outer(), head.inner());
    let unit = _mm512_set1_epi64(UNIT as i64);
    (0..len / GROUP)
        .map(|g| {
            // Byte `t` of `gathered[j]` is byte `j` of entry `t`.
            let mut gathered = [0u64; L];
            for t in 0..GROUP {
                let row = first + GROUP * g + t;
                let entry = outer[row / block_len] * inner[row % block_len];
                for (slot, byte) in gathered.iter_mut().zip(entry.into_bytes()) {
                    *slot |= u64::from(byte) << (8 * t);
                }
            }
            let mut blocks = [0u64; L];
            for (gathered, blocks) in gathered
                .as_chunks::<8>()
                .0
                .iter()
                .zip(blocks.as_chunks_mut::<8>().0)
            {
                // SAFETY: eight quadwords each side, unaligned loads and stores.
                unsafe {
                    let transposed = _mm512_gf2p8affine_epi64_epi8::<0>(
                        unit,
                        _mm512_loadu_si512(gathered.as_ptr().cast()),
                    );
                    _mm512_storeu_si512(blocks.as_mut_ptr().cast(), transposed);
                }
            }
            blocks
        })
        .collect()
}

/// The byte permutation transposing eight quadwords: byte `q` of quadword `t` becomes byte `t` of quadword `q`.
const fn transpose_index() -> [u8; 64] {
    let mut index = [0u8; 64];
    let mut q = 0;
    while q < 8 {
        let mut t = 0;
        while t < 8 {
            index[8 * q + t] = (8 * t + q) as u8;
            t += 1;
        }
        q += 1;
    }
    index
}

/// See [`transpose_index`].
static TRANSPOSE: [u8; 64] = transpose_index();

/// Adds one tile's sums into `acc` (claim-major, bank-minor), `lefts[c]` holding claim `c`'s left blocks and `block`
/// the tile's words, eight bytes each.
///
/// # Algorithm
///
/// A bank's eight words of a group, byte-transposed and bit-transposed by one affine instruction against
/// [`REVERSED`], are the group's right columns (byte position `q` of the word in quadword `q`). With both sides of a
/// group transposed, bit `t` of a byte is term `7 - t`, so the affine instruction's parity of a column byte against
/// a left block byte is the group's sum over its eight terms:
///
/// ```text
///     byte i, bit k of quadword q of product p  =  sum_t left_t[8p + i] * right_t[8q + k]
/// ```
///
/// One instruction per left block covers a byte row of the matrix. A pass holds [`PASS`] partial sums in registers
/// over all the groups of the tile.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
fn tile_sums<const L: usize>(
    lefts: &[Vec<[u64; L]>],
    block: &[u8],
    banks: usize,
    acc: &mut [[[u64; 8]; L]],
) {
    let groups = lefts[0].len();
    let reversed = _mm512_set1_epi64(REVERSED as i64);
    // SAFETY: 64 bytes.
    let transpose = unsafe { _mm512_loadu_si512(TRANSPOSE.as_ptr().cast()) };
    let mut columns: Vec<__m512i> = vec![_mm512_setzero_si512(); groups];
    for b in 0..banks {
        let mut any = 0u64;
        for (g, column) in columns.iter_mut().enumerate() {
            let w: [u64; GROUP] = core::array::from_fn(|t| word(block, (GROUP * g + t) * banks + b));
            any |= w.iter().fold(0, |a, &x| a | x);
            let v = _mm512_set_epi64(
                w[7] as i64,
                w[6] as i64,
                w[5] as i64,
                w[4] as i64,
                w[3] as i64,
                w[2] as i64,
                w[1] as i64,
                w[0] as i64,
            );
            *column = _mm512_gf2p8affine_epi64_epi8::<0>(
                reversed,
                _mm512_permutexvar_epi8(transpose, v),
            );
        }
        if any == 0 {
            continue;
        }
        for (claim, left) in lefts.iter().enumerate() {
            let out = &mut acc[claim * banks + b];
            for pass in 0..L / PASS {
                let mut sums = [_mm512_setzero_si512(); PASS];
                for (&column, blocks) in columns.iter().zip(left) {
                    for (sum, &block) in sums.iter_mut().zip(&blocks[PASS * pass..]) {
                        let product =
                            _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_set1_epi64(block as i64), column);
                        *sum = _mm512_xor_si512(*sum, product);
                    }
                }
                for (sum, out) in sums.iter().zip(&mut out[PASS * pass..]) {
                    // SAFETY: eight quadwords each side, unaligned loads and stores.
                    unsafe {
                        let old = _mm512_loadu_si512(out.as_ptr().cast());
                        _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_xor_si512(old, *sum));
                    }
                }
            }
        }
    }
}

/// The tensor of one bank's sums: quadword `q` of product `p` holds byte `q` of rows `8p .. 8p + 8`, byte `i` of
/// the quadword in row `8p + i`.
fn tensor<EF: BitCoordinates, F: BitCoordinates, const L: usize>(sums: &[[u64; 8]; L]) -> BitTensor<EF, F> {
    let mut rows = vec![0u64; 8 * L];
    for (p, product) in sums.iter().enumerate() {
        for (q, &word) in product.iter().enumerate() {
            for i in 0..8 {
                rows[8 * p + i] |= ((word >> (8 * i)) & 0xFF) << (8 * q);
            }
        }
    }
    BitTensor::try_from(
        rows.into_iter()
            .map(|row| F::from_coordinate_bytes(row.to_le_bytes().into_iter()))
            .collect::<Vec<_>>(),
    )
    .expect("one row per coordinate of the first leg")
}


#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use p3_binary_field::{BinaryField16, BinaryField64, BinaryField128, Poly64, Poly192};
    use rand::distr::{Distribution, StandardUniform};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    /// Bank `b` of one claim, term by term: `sum_x eq(point, x) ⊗ word(x, b)`, each equality entry formed directly from
    /// the point (its first coordinate the most significant bit of `x`), each word through its coordinate bytes.
    fn dense<F: BitCoordinates, EF: BitCoordinates + Field>(
        point: &[EF],
        words: &[u64],
        banks: usize,
    ) -> Vec<BitTensor<EF, F>> {
        let k = point.len();
        let eq: Vec<EF> = (0..1usize << k)
            .map(|x| {
                point
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| if (x >> (k - 1 - i)) & 1 == 1 { p } else { EF::ONE + p })
                    .product()
            })
            .collect();
        (0..banks)
            .map(|b| {
                let mut bank = BitTensor::zero();
                for (x, &entry) in eq.iter().enumerate() {
                    let word = words[x * banks + b];
                    if word != 0 {
                        bank += BitTensor::exterior_product(
                            entry,
                            F::from_coordinate_bytes(word.to_le_bytes().into_iter()),
                        );
                    }
                }
                bank
            })
            .collect()
    }

    /// The kernel's banks against [`dense`] for one word field and one first leg, over shapes that cover one group,
    /// one tile, tiles that straddle eq blocks (`log_block` 1) and tiles inside one block (`log_block` 14), one to
    /// three claims, a zero top quarter (whole zero tiles), a zero bank, and an all-zero packing.
    fn check<F, EF>(seed: u64)
    where
        F: BitCoordinates + Send + Sync,
        EF: BitCoordinates + Field + Send + Sync,
        StandardUniform: Distribution<EF>,
    {
        let mut rng = SmallRng::seed_from_u64(seed);
        for (log_rows, banks, log_block) in [
            (3, 1, 1),
            (3, 64, 14),
            (6, 3, 1),
            (7, 64, 1),
            (9, 64, 14),
            (10, 8, 1),
            (12, 2, 14),
        ] {
            let rows = 1usize << log_rows;
            for zero in [false, true] {
                let mut words: Vec<u64> = (0..rows * banks).map(|_| if zero { 0 } else { rng.random::<u64>() }).collect();
                let len = words.len();
                words[len - len / 4..].fill(0);
                // A zero bank where another bank keeps the data.
                if banks > 1 {
                    for row in 0..rows {
                        words[row * banks] = 0;
                    }
                }
                let source: Vec<F> =
                    words.iter().map(|w| F::from_coordinate_bytes(w.to_le_bytes().into_iter())).collect();
                for claims in 1..=3 {
                    let points: Vec<Vec<EF>> =
                        (0..claims).map(|_| (0..log_rows).map(|_| rng.random::<EF>()).collect()).collect();
                    let heads: Vec<FactoredEquality<EF>> =
                        points.iter().map(|p| FactoredEquality::new(p, log_block)).collect();
                    let got = suffix_banks::<F, EF>(&heads, &source, banks).expect("the kernel serves 64-bit words");
                    assert_eq!(got.len(), claims);
                    for (c, point) in points.iter().enumerate() {
                        assert_eq!(
                            got[c],
                            dense::<F, EF>(point, &words, banks),
                            "2^{log_rows} rows, {banks} banks, blocks of 2^{log_block}, claim {c} of {claims}, zero {zero}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_banks_of_a_128_bit_first_leg_are_the_dense_sums() {
        check::<BinaryField64, BinaryField128>(1);
    }

    #[test]
    fn the_banks_of_a_192_bit_first_leg_are_the_dense_sums() {
        check::<Poly64, Poly192>(2);
    }

    #[test]
    fn other_shapes_take_the_sweep() {
        assert!(serves::<Poly64, Poly192>(64, 8));
        assert!(!serves::<Poly64, Poly192>(64, 4), "fewer rows than a group");
        assert!(!serves::<Poly64, Poly192>(0, 8), "no bank");
        assert!(!serves::<BinaryField16, BinaryField128>(64, 8), "16-bit words");
        assert!(!serves::<BinaryField64, BinaryField64>(64, 8), "a 64-bit first leg");
    }
}
