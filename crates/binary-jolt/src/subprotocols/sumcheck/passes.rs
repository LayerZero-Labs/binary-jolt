//! Split-eq accumulation over independent blocks or dependency-ordered waves.

use crate::field::eq::eq_table_par;
use crate::protocol::{zero, K};
use rayon::prelude::*;

/// Maximum number of adjacent pairs passed to a producer in one call.
pub const BLOCK: usize = 128;

/// Default minimum pairs per parallel task of an eq pass.
pub(crate) const TASK_PAIRS: usize = 1 << 12;

/// inner[i * comps + c] += sum_k lo[i][lo0 + k] vals[k * ni * comps + i * comps + c] over the
/// block's pairs (vals.len() / (ni * comps) of them): per instance, its components' sums stay in
/// registers over the block, one reduction each.
#[inline]
fn weigh_block(inner: &mut [K], vals: &[K], lo: &[Vec<K>], lo0: usize, comps: usize) {
    let width = lo.len() * comps;
    let cnt = vals.len() / width;
    for (i, (l, acc)) in lo.iter().zip(inner.chunks_exact_mut(comps)).enumerate() {
        let (w, v) = (&l[lo0..lo0 + cnt], &vals[i * comps..]);
        match comps {
            1 => crate::field::simd::weigh::<1>(w, v, width, acc),
            2 => crate::field::simd::weigh::<2>(w, v, width, acc),
            4 => crate::field::simd::weigh::<4>(w, v, width, acc),
            // x86-64: one pass over the weights for all components (the weights' lanes shared).
            #[cfg(zmm)]
            3 => crate::field::simd::weigh::<3>(w, v, width, acc),
            #[cfg(zmm)]
            6 => crate::field::simd::weigh::<6>(w, v, width, acc),
            #[cfg(zmm)]
            8 => crate::field::simd::weigh::<8>(w, v, width, acc),
            _ => {
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += crate::field::simd::dot_strided(w, &v[c..], width);
                }
            }
        }
    }
}

/// The constant tail of a padding-aware pass: every pair in `pairs` has the values `vals`
/// (v_{i,c} at vals[i * comps + c]), e.g. the pairs of a trace's halted padding.
#[derive(Clone, Debug)]
pub struct PassTail<'a> {
    pub pairs: std::ops::Range<usize>,
    pub vals: &'a [K],
}

/// The blocks of an eq pass over `pairs` pairs (2^(m/2) pairs, m = log2 `pairs`, sharing one high
/// eq weight) and those of them a pass with tail pairs `tail` skips (holding only tail pairs): the
/// one rule for [`eq_pass_tail`], [`eq_pass_waves_tail_grain`], the Routers' fused passes and the tables
/// that leave those pairs unstored (`ProductBatch::messages`, the Routers' cycle rounds). Returns
/// (pairs per block, the skipped blocks).
pub(crate) fn pass_blocks(pairs: usize, tail: Option<&std::ops::Range<usize>>) -> (usize, std::ops::Range<usize>) {
    let lo_len = 1usize << (pairs.trailing_zeros() / 2);
    (lo_len, tail.map_or(0..0, |t| crate::subprotocols::sumcheck::tail::hole_blocks(pairs / lo_len, lo_len, t)))
}

/// out[i * comps + c] += (the eq mass of the blocks of `hole`) * tail value: the skipped pairs'
/// share of a pass (the low eq weights of a block sum to 1).
fn add_tail(out: &mut [K], hi: &[Vec<K>], comps: usize, hole: &std::ops::Range<usize>, tail: Option<&PassTail>) {
    if let Some(t) = tail.filter(|_| !hole.is_empty()) {
        assert_eq!(t.vals.len(), out.len(), "tail values per instance and component");
        for (i, h) in hi.iter().enumerate() {
            let mass = crate::subprotocols::sumcheck::tail::hole_mass(h, hole.clone());
            for c in 0..comps {
                out[i * comps + c] += mass * t.vals[i * comps + c];
            }
        }
    }
}

/// For instances i with eq points `rests[i]` (all of length log2 `pairs`) and components c < comps:
///   out[i * comps + c] = sum_j eq(rests[i], j) v_{i,c}(j).
/// `fill(j0, dst, vals)` produces pairs j0 .. j0 + cnt into vals[(j - j0) * ni * comps + i * comps + c]
/// (cnt = vals.len() / (ni * comps), at most BLOCK) and may write `per_pair` raw values per pair into
/// `dst`, the matching slice of the caller's table (empty when `per_pair` is 0).
///
/// Padding-aware with a tail: `fill` produces only the blocks of pairs
/// (`2^(m/2)` pairs sharing one high eq weight) that hold a pair outside `tail.pairs`, and the
/// blocks it skips add `tail.vals` times their eq mass. Returns the sums and the pairs skipped (a
/// whole number of blocks; `dst` is written everywhere else).
pub fn eq_pass_tail<F>(rests: &[&[K]], comps: usize, pairs: usize, dst: &mut [u128], per_pair: usize, tail: Option<PassTail>, fill: F) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [u128], &mut [K]) + Sync,
{
    run_pass(rests, comps, pairs, dst, per_pair, tail, BlockOrder::Independent, TASK_PAIRS, fill)
}

/// [`eq_pass_tail`] whose parallel split stops at `min_pairs` pairs (rounded up to whole blocks of 2^(m/2) pairs, at
/// least one block): a splitting floor, not a task size (the tail's skipped blocks can leave a task fewer active
/// pairs). The sums do not depend on the partition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eq_pass_tail_grain<F>(rests: &[&[K]], comps: usize, pairs: usize, dst: &mut [u128], per_pair: usize, tail: Option<PassTail>, min_pairs: usize, fill: F) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [u128], &mut [K]) + Sync,
{
    run_pass(rests, comps, pairs, dst, per_pair, tail, BlockOrder::Independent, min_pairs, fill)
}

/// [`eq_pass_waves_tail_grain`] at the default splitting floor (`TASK_PAIRS`), which the tests compare with
/// [`eq_pass_tail`].
#[cfg(test)]
pub(crate) fn eq_pass_waves_tail<F>(rests: &[&[K]], comps: usize, pairs: usize, tail: Option<PassTail>, fill: F) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [K]) + Sync,
{
    run_pass(rests, comps, pairs, &mut [], 0, tail, BlockOrder::Waves, TASK_PAIRS, |j, _, values| fill(j, values))
}

/// [`eq_pass_tail_grain`] without a table output, its blocks of pairs (the `2^split` pairs sharing one `hi`
/// weight) run in dependency waves: block h only after block h/2 (wave k holds blocks 2^(k-1) ..
/// 2^k), so a `fill` that writes the outputs of block h where block h/2 read its inputs (an
/// in-place fold) never overwrites a value before it is read. The splitting floor applies within each wave (a wave
/// shorter than the floor is one task). The sums are exact field sums, so they equal `eq_pass_tail`'s in any order.
pub(crate) fn eq_pass_waves_tail_grain<F>(rests: &[&[K]], comps: usize, pairs: usize, tail: Option<PassTail>, min_pairs: usize, fill: F) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [K]) + Sync,
{
    run_pass(rests, comps, pairs, &mut [], 0, tail, BlockOrder::Waves, min_pairs, |j, _, values| fill(j, values))
}

enum BlockOrder {
    Independent,
    Waves,
}

struct BlockSums {
    total: Vec<K>,
    inner: Vec<K>,
    values: Vec<K>,
}

// Once a worker finishes its blocks, only its accumulated sums enter the reduction.
fn sum_blocks(workers: impl ParallelIterator<Item = BlockSums>, width: usize) -> Vec<K> {
    workers.map(|worker| worker.total).reduce_with(|mut left, right| {
        for (x, y) in left.iter_mut().zip(right) {
            *x += y;
        }
        left
    }).unwrap_or_else(|| vec![zero(); width])
}

fn run_pass<F>(
    rests: &[&[K]],
    comps: usize,
    pairs: usize,
    dst: &mut [u128],
    per_pair: usize,
    tail: Option<PassTail>,
    order: BlockOrder,
    min_pairs: usize,
    fill: F,
) -> (Vec<K>, std::ops::Range<usize>)
where
    F: Fn(usize, &mut [u128], &mut [K]) + Sync,
{
    let ni = rests.len();
    let m = pairs.trailing_zeros() as usize;
    assert_eq!(1usize << m, pairs);
    assert!(rests.iter().all(|r| r.len() == m), "eq_pass: rest length");
    assert_eq!(dst.len(), pairs * per_pair);
    let (lo_len, hole) = pass_blocks(pairs, tail.as_ref().map(|t| &t.pairs));
    let split = lo_len.trailing_zeros() as usize;
    let lo: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[..split])).collect();
    let hi: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[split..])).collect();
    let width = ni * comps;
    let init = || BlockSums {
        total: vec![zero(); width],
        inner: vec![zero(); width],
        values: vec![zero(); BLOCK.min(lo_len) * width],
    };
    let body = |mut state: BlockSums, (h, dst_h): (usize, &mut [u128])| {
        let BlockSums { total, inner, values } = &mut state;
        inner.fill(zero());
        let mut lo0 = 0;
        while lo0 < lo_len {
            let cnt = BLOCK.min(lo_len - lo0);
            let v = &mut values[..cnt * width];
            fill(h * lo_len + lo0, &mut dst_h[lo0 * per_pair..(lo0 + cnt) * per_pair], v);
            weigh_block(inner, v, &lo, lo0, comps);
            lo0 += cnt;
        }
        for i in 0..ni {
            for c in 0..comps {
                total[i * comps + c] += hi[i][h] * inner[i * comps + c];
            }
        }
        state
    };
    let min_h = min_pairs.max(1).div_ceil(lo_len).max(1);
    let blocks = pairs / lo_len;
    let mut out = match order {
        BlockOrder::Independent if per_pair > 0 => sum_blocks(dst
            .par_chunks_mut(lo_len * per_pair)
            .enumerate()
            .with_min_len(min_h)
            .filter(|(h, _)| !hole.contains(h))
            .fold(init, body), width),
        BlockOrder::Independent => {
            let active: Vec<_> = crate::subprotocols::sumcheck::tail::outside(blocks, &hole).collect();
            let sums = active.into_par_iter().with_min_len(min_h).map(|h| (h, &mut [][..])).fold(init, body);
            sum_blocks(sums, width)
        }
        BlockOrder::Waves => {
            let mut total = vec![zero(); width];
            let mut start = 0;
            while start < blocks {
                let end = (2 * start).clamp(1, blocks);
                let wave = (start..end).into_par_iter().with_min_len(min_h)
                    .filter(|h| !hole.contains(h))
                    .fold(init, |state, h| body(state, (h, &mut [])));
                for (sum, x) in total.iter_mut().zip(sum_blocks(wave, width)) {
                    *sum += x;
                }
                start = end;
            }
            total
        }
    };
    add_tail(&mut out, &hi, comps, &hole, tail.as_ref());
    (out, hole.start * lo_len..hole.end * lo_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::eq::eq_table;

    #[test]
    fn split_eq_schedules_match_dense_sum_with_partial_padding_blocks() {
        let points: [Vec<_>; 2] = std::array::from_fn(|i| (0..10).map(|j| K::from_raw((7 * i + j + 2) as u128)).collect());
        let rests = points.each_ref().map(Vec::as_slice);
        let weights = points.each_ref().map(|point| eq_table(point));
        let pairs = weights[0].len();
        let padding = 35..183;
        let skipped = 64..160;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for components in [1, 2, 3, 4, 6, 8] {
            let width = rests.len() * components;
            let values = |j: usize, k: usize| {
                let row = if padding.contains(&j) { 0 } else { j + 1 };
                K::from_raw((row * width + k + 11) as u128)
            };
            let expected: Vec<_> = (0..width).map(|k| {
                (0..pairs).fold(zero(), |sum, j| sum + weights[k / components][j] * values(j, k))
            }).collect();
            let constant: Vec<_> = (0..width).map(|k| values(padding.start, k)).collect();
            let fill = |start: usize, out: &mut [K]| {
                for (j, row) in out.chunks_exact_mut(width).enumerate() {
                    for (k, x) in row.iter_mut().enumerate() {
                        *x = values(start + j, k);
                    }
                }
            };
            let store = |j: usize, dst: &mut [u128], v: &mut [K]| {
                fill(j, v);
                for (k, x) in dst.iter_mut().enumerate() {
                    *x = (j + k + 1) as u128;
                }
            };
            // With the padding as a tail (its whole blocks skipped) and without one (every pair filled).
            for tail in [Some(PassTail { pairs: padding.clone(), vals: &constant }), None] {
                let skip = if tail.is_some() { skipped.clone() } else { 0..0 };
                let expected = (expected.clone(), skip.clone());
                assert_eq!(eq_pass_waves_tail(&rests, components, pairs, tail.clone(), fill), expected);
                assert_eq!(eq_pass_tail(&rests, components, pairs, &mut [], 0, tail.clone(), |j, _, v| fill(j, v)), expected);
                let mut written = vec![0; pairs];
                assert_eq!(eq_pass_tail(&rests, components, pairs, &mut written, 1, tail.clone(), store), expected);
                for (j, &x) in written.iter().enumerate() {
                    assert_eq!(x, if skip.contains(&j) { 0 } else { (j + 1) as u128 });
                }
                // Any splitting floor gives the same sums, skipped pairs and table: below and at one block (32 pairs),
                // two and three blocks, the default and the whole pass.
                pool.install(|| {
                    for min_pairs in [1, 5, 32, 33, 65, TASK_PAIRS, pairs] {
                        assert_eq!(eq_pass_waves_tail_grain(&rests, components, pairs, tail.clone(), min_pairs, fill), expected, "waves, floor {min_pairs}");
                        assert_eq!(eq_pass_tail_grain(&rests, components, pairs, &mut [], 0, tail.clone(), min_pairs, |j, _, v| fill(j, v)), expected, "floor {min_pairs}");
                        let mut stored = vec![0; pairs];
                        assert_eq!(eq_pass_tail_grain(&rests, components, pairs, &mut stored, 1, tail.clone(), min_pairs, store), expected, "stored, floor {min_pairs}");
                        assert_eq!(stored, written, "stored table, floor {min_pairs}");
                    }
                });
            }
        }
    }
}
