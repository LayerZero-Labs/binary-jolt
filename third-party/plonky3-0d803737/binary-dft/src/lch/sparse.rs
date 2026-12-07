// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
// NULLSTAR FORK (prover only): identical high-coordinate coefficient vectors share the
// top stages of the additive NTT. All vector matches are checked on the actual input.
use alloc::vec;
use alloc::vec::Vec;

use p3_binary_field::Poly64;
use p3_field::PrimeCharacteristicRing;
use p3_matrix::Matrix;
use p3_maybe_rayon::prelude::*;

use crate::domain_point;
use crate::staging::zeroed;

/// A dictionary of high-coordinate polynomials and the polynomial at each low index.
/// The fingerprints find candidates. A collision rejects the dictionary before use.
fn columns(source: &[Poly64], high: usize) -> Option<(Vec<usize>, Vec<Poly64>)> {
    let stride = source.len() / high;
    // Independent sparse columns have few set bits but share no high polynomials.
    // Test a bounded sample before allocating and sorting a full index array.
    let samples = stride.min(256);
    let mut preview = [0u64; 256];
    let sample_index =
        |i: usize, log: u32| ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> (64 - log)) as usize;
    for j in 0..high.min(16) {
        let start = sample_index(j, high.trailing_zeros()) * stride;
        for (i, tag) in preview[..samples].iter_mut().enumerate() {
            let word = source[start + sample_index(i, stride.trailing_zeros())];
            *tag = (*tag ^ word.to_bits()).wrapping_mul(0x9e3779b97f4a7c15);
        }
    }
    preview[..samples].sort_unstable();
    if preview[..samples]
        .windows(2)
        .filter(|pair| pair[0] == pair[1])
        .count()
        < samples / 16
    {
        return None;
    }
    let mut tags = vec![0u64; stride];
    tags.par_chunks_mut(256)
        .enumerate()
        .for_each(|(tile, tags)| {
            let start = tile * 256;
            for row in source.chunks_exact(stride) {
                for (tag, word) in tags.iter_mut().zip(&row[start..]) {
                    *tag = (*tag ^ word.to_bits()).wrapping_mul(0x9e3779b97f4a7c15);
                }
            }
        });
    // The table stays below half full. A long probe rejects the fast path, bounding
    // the work even on deliberately colliding input. Entries use exact representatives.
    let mut slots = vec![usize::MAX; stride / 2];
    let mask = slots.len() - 1;
    let mut indices = Vec::with_capacity(stride);
    let mut representatives = Vec::<usize>::new();
    for (i, &tag) in tags.iter().enumerate() {
        let mixed = (tag ^ (tag >> 32)).wrapping_mul(0xd6e8feb86659fd93);
        let start = (mixed ^ (mixed >> 32)) as usize;
        let position = (0..32)
            .map(|delta| start.wrapping_add(delta) & mask)
            .find(|&p| {
                let id = slots[p];
                id == usize::MAX || tags[representatives[id]] == tag
            })?;
        let id = &mut slots[position];
        if *id == usize::MAX {
            if representatives.len() == stride / 4 {
                return None;
            }
            *id = representatives.len();
            representatives.push(i);
        }
        indices.push(*id);
    }
    let width = representatives.len();
    let mut compact = zeroed(width * high, Poly64::ZERO);
    let exact = compact
        .par_chunks_mut(width)
        .zip(source.par_chunks(stride))
        .all(|(out, row)| {
            for (slot, &i) in out.iter_mut().zip(&representatives) {
                *slot = row[i];
            }
            row.iter().zip(&indices).all(|(&v, &id)| v == out[id])
        });
    exact.then_some((indices, compact))
}

/// Across the first three lower transform stages, a position holds eight coefficients.
/// The constant coefficient adds unchanged to every output. When the remaining seven
/// coefficient IDs repeat, their eight transformed contributions can be shared.
#[derive(Clone, Debug)]
struct CosetPlan {
    tails: Vec<[u32; 7]>,
    positions: Vec<u32>,
}

impl CosetPlan {
    fn new(indices: &[usize], entries: usize) -> Option<Self> {
        let span = indices.len() / 8;
        if span < 8192 || u32::try_from(entries).is_err() || u32::try_from(span).is_err() {
            return None;
        }
        // Stop early if too few tails repeat. Bounded probing also limits work on
        // colliding hashes; equality always checks all seven original dictionary IDs.
        let limit = span / 8;
        let mut slots = vec![u32::MAX; 2 * limit];
        let mask = slots.len() - 1;
        let mut tails = Vec::new();
        let mut positions = Vec::with_capacity(span);
        for i in 0..span {
            let tail = core::array::from_fn(|b| indices[(b + 1) * span + i] as u32);
            let hash = tail.iter().fold(0u64, |h, &id| {
                (h ^ u64::from(id)).wrapping_mul(0x9e3779b97f4a7c15)
            });
            let start = (hash ^ (hash >> 32)) as usize;
            let slot = (0..32)
                .map(|j| start.wrapping_add(j) & mask)
                .find(|&s| slots[s] == u32::MAX || tails[slots[s] as usize] == tail)?;
            if slots[slot] == u32::MAX {
                if tails.len() == limit {
                    return None;
                }
                slots[slot] = tails.len() as u32;
                tails.push(tail);
            }
            positions.push(slots[slot]);
        }
        Some(Self { tails, positions })
    }

    fn write(
        &self,
        q: usize,
        width: usize,
        high: &[Poly64],
        indices: &[usize],
        out: &mut [Poly64],
    ) {
        let entries = self.tails.len();
        let mut offsets = vec![Poly64::ZERO; 8 * entries];
        for (b, row) in offsets.chunks_exact_mut(entries).skip(1).enumerate() {
            for (value, tail) in row.iter_mut().zip(&self.tails) {
                *value = high[tail[b] as usize];
            }
        }
        // The Cantor subspace map drops the remaining low bits, leaving the eight
        // upper points at 8*q .. 8*q+7. The constant-coefficient row is zero here.
        super::transform::<_, false>(&mut offsets, entries, domain_point(q * 8));
        let span = self.positions.len();
        let rows = span / width;
        for (b, (block, offsets)) in out
            .chunks_exact_mut(span)
            .zip(offsets.chunks_exact(entries))
            .enumerate()
        {
            for ((value, &base), &tail) in block.iter_mut().zip(indices).zip(&self.positions) {
                *value = high[base] + offsets[tail as usize];
            }
            super::transform::<_, false>(block, width, domain_point((q * 8 + b) * rows));
        }
    }
}

/// Novel-basis coefficients evaluated at a Cantor-domain point.
fn weights(index: usize, rows: usize) -> Vec<Poly64> {
    let mut weights = Vec::with_capacity(rows);
    weights.push(Poly64::ONE);
    let mut x = domain_point::<Poly64>(index);
    while weights.len() < rows {
        for k in 0..weights.len() {
            weights.push(weights[k] * x);
        }
        x = x.square() + x;
    }
    weights
}

/// An additive RS codeword stored as a dictionary of high-coordinate transforms and
/// one index per low-coordinate coefficient. The low transforms are run where needed.
#[derive(Clone, Debug)]
pub struct IndexedCodeword {
    indices: Vec<usize>,
    high: Vec<Poly64>,
    coefficients: Vec<Poly64>,
    high_width: usize,
    width: usize,
    coset_plan: Option<CosetPlan>,
}

impl IndexedCodeword {
    /// Try to encode the high polynomials once each. Dense inputs use the regular encoder.
    pub fn encode(source: &[Poly64], width: usize, log_rate: usize) -> Option<Self> {
        if width != 64 || source.len() % width != 0 {
            return None;
        }
        let height = source.len() / width;
        if !height.is_power_of_two() || height < 1 << 10 {
            return None;
        }
        let expansion = 1usize.checked_shl(u32::try_from(log_rate).ok()?)?;
        source.len().checked_mul(expansion)?;
        let log_message = height.trailing_zeros() as usize;
        let samples = 64;
        let bits: u32 = (0..samples)
            .map(|i| {
                source[i * (source.len() / samples) + i]
                    .to_bits()
                    .count_ones()
            })
            .sum();
        if bits > 16 * samples as u32 {
            return None;
        }
        let upper = (log_message / 2 + 2).min(12);
        for h in [upper, upper / 2] {
            let high = 1 << h;
            let Some((indices, compact)) = columns(source, high) else {
                continue;
            };
            let high_width = compact.len() / high;
            let mut encoded = zeroed(compact.len() * expansion, Poly64::ZERO);
            super::transform_cosets_from(&mut encoded, Some(&compact), high_width, h, None);
            let coset_plan = if high * expansion >= 64 {
                CosetPlan::new(&indices, high_width)
            } else {
                None
            };
            return Some(Self {
                coset_plan,
                indices,
                high: encoded,
                coefficients: compact,
                high_width,
                width,
            });
        }
        None
    }

    /// Low positions' dictionary indices, followed by the dictionary in high-coordinate row order.
    pub fn source(&self) -> (&[usize], &[Poly64], usize) {
        (&self.indices, &self.coefficients, self.high_width)
    }

    /// Rebuild the base-field witness when the dense sumcheck first needs it.
    pub fn source_words(&self) -> Vec<Poly64> {
        let mut words = zeroed(
            self.coefficients.len() / self.high_width * self.indices.len(),
            Poly64::ZERO,
        );
        words
            .par_chunks_mut(self.indices.len())
            .zip(self.coefficients.par_chunks(self.high_width))
            .for_each(|(out, row)| {
                for (word, &id) in out.iter_mut().zip(&self.indices) {
                    *word = row[id];
                }
            });
        words
    }

    /// Number of rows in one lower-dimensional coset.
    pub fn coset_rows(&self) -> usize {
        self.indices.len() / self.width
    }

    /// Expand and finish one coset in worker-local memory. At index q * low + r the upper
    /// variables evaluate at q, since the Cantor subspace map lowers each basis index by one.
    pub fn write_coset(&self, q: usize, out: &mut [Poly64]) {
        let row = &self.high[q * self.high_width..(q + 1) * self.high_width];
        assert_eq!(out.len(), self.indices.len());
        if let Some(plan) = &self.coset_plan {
            plan.write(q, self.width, row, &self.indices, out);
            return;
        }
        for (value, &id) in out.iter_mut().zip(&self.indices) {
            *value = row[id];
        }
        super::transform::<_, false>(out, self.width, domain_point(q * self.coset_rows()));
    }
}

impl Matrix<Poly64> for IndexedCodeword {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.high.len() / self.high_width * self.coset_rows()
    }

    /// Evaluate only the requested row. The weights are the products of the lower Cantor
    /// subspace polynomials for the set index bits in each novel-basis coefficient.
    unsafe fn row_unchecked(
        &self,
        index: usize,
    ) -> impl IntoIterator<Item = Poly64, IntoIter = impl Iterator<Item = Poly64> + Send + Sync>
    {
        let low = self.coset_rows();
        let q = index / low;
        let high = &self.high[q * self.high_width..(q + 1) * self.high_width];
        let mut row = vec![Poly64::ZERO; self.width];
        if let Some(plan) = &self.coset_plan {
            // The upper three basis coordinates are shared by every low position.
            // Evaluate their seven-term tail once per tuple for this query.
            let rows = low / 8;
            let upper = weights(index / rows, 8);
            let offsets: Vec<_> = plan
                .tails
                .iter()
                .map(|tail| {
                    tail.iter()
                        .zip(&upper[1..])
                        .map(|(&id, &w)| w * high[id as usize])
                        .sum::<Poly64>()
                })
                .collect();
            for ((weight, ids), tails) in weights(index, rows)
                .into_iter()
                .zip(self.indices.chunks_exact(self.width))
                .zip(plan.positions.chunks_exact(self.width))
            {
                if weight != Poly64::ZERO {
                    for ((out, &id), &tail) in row.iter_mut().zip(ids).zip(tails) {
                        *out += weight * (high[id] + offsets[tail as usize]);
                    }
                }
            }
            return row;
        }
        for (weight, ids) in weights(index, low)
            .into_iter()
            .zip(self.indices.chunks_exact(self.width))
        {
            if weight != Poly64::ZERO {
                for (out, &id) in row.iter_mut().zip(ids) {
                    *out += weight * high[id];
                }
            }
        }
        row
    }
}
