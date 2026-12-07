// Modified by LayerZero Labs in 2026 (from Flock); see third-party/flock-d5050a6b/MODIFICATIONS.md.
//! NULLSTAR FORK: prover-only storage for L0 queries. Equal upper-coordinate coefficient vectors have
//! the same partial NTT for every lower position and every lane.
use std::{borrow::Cow, collections::HashMap};

use rayon::prelude::*;

use crate::{field::F128, ntt::AdditiveNttF128};

pub(super) enum Rows<'a> {
    Dense(Cow<'a, [F128]>),
    Indexed(Indexed),
}

/// The constant coefficient adds unchanged to each of four transform outputs.
/// Equal triples of the remaining coefficients contribute identical offsets.
struct Cosets {
    tails: Vec<[u32; 3]>,
    positions: Vec<u32>,
}

impl Cosets {
    fn new(ids: &[usize], entries: usize) -> Option<Self> {
        let span = ids.len() / 4;
        if span < 8192
            || entries > u32::MAX as usize
            || span > u32::MAX as usize
            || std::env::var_os("MAGNETAR_FLOCK_NO_COSET").is_some()
        {
            return None;
        }
        let mut classes = HashMap::new();
        let mut tails = Vec::new();
        let mut positions = Vec::with_capacity(span);
        for i in 0..span {
            let triple = std::array::from_fn(|j| ids[(j + 1) * span + i] as u32);
            let id = *classes.entry(triple).or_insert_with(|| {
                tails.push(triple);
                (tails.len() - 1) as u32
            });
            if tails.len() > span / 8 {
                return None;
            }
            positions.push(id);
        }
        Some(Self { tails, positions })
    }
}

pub(in crate::pcs) struct Indexed {
    ids: Vec<usize>,
    high: Vec<F128>,
    entries: usize,
    ntt: AdditiveNttF128,
    cosets: Option<Cosets>,
}

impl Indexed {
    /// Only try a full commitment expansion on large position-major inputs with repeated columns.
    pub(in crate::pcs) fn for_commit(
        message: &[F128],
        lanes: usize,
        log_rate: usize,
    ) -> Option<Self> {
        if message.len() << log_rate < 1 << 23
            || std::env::var_os("MAGNETAR_FLOCK_NO_COSET").is_some()
            || !likely_indexed_l0(message, lanes)
        {
            return None;
        }
        Self::new(message, lanes, log_rate, true)
    }

    fn new(message: &[F128], lanes: usize, log_rate: usize, require_cosets: bool) -> Option<Self> {
        let log_rows = (message.len() / lanes).ilog2() as usize;
        let upper = upper_layers(log_rows);
        let high_rows = 1 << upper;
        let low_width = message.len() / high_rows;
        let (ids, representatives) = dictionary(message, low_width)?;
        let cosets = (low_width / lanes >= 4)
            .then(|| Cosets::new(&ids, representatives.len()))
            .flatten();
        if require_cosets && cosets.is_none() {
            return None;
        }
        let ntt = AdditiveNttF128::standard(log_rows + log_rate);
        let entries = representatives.len();
        let mut high: Vec<_> = (0..high_rows << log_rate)
            .into_par_iter()
            .flat_map_iter(|i| {
                let row = &message[(i % high_rows) * low_width..][..low_width];
                representatives.iter().map(move |&column| row[column])
            })
            .collect();
        // Same upper butterflies and global twiddles as the full transform. Only one lane
        // per exact representative is needed. The rate padding has already been replicated.
        for layer in log_rate..log_rate + upper {
            let block_words = high.len() >> layer;
            high.par_chunks_mut(block_words)
                .enumerate()
                .for_each(|(block, words)| {
                    let twiddle = ntt.twiddle(layer, block);
                    let (top, bottom) = words.split_at_mut(block_words / 2);
                    top.par_iter_mut()
                        .zip(bottom.par_iter_mut())
                        .with_min_len(4096)
                        .for_each(|(a, b)| {
                            *a += *b * twiddle;
                            *b += *a;
                        });
                });
        }
        Some(Self {
            ids,
            high,
            entries,
            ntt,
            cosets,
        })
    }

    fn factor(&self, q: usize, bit: usize) -> F128 {
        self.ntt
            .twiddle(self.ntt.log_domain_size() - 1 - bit, q >> (bit + 1))
            + F128::new(((q >> bit) & 1) as u64, 0)
    }

    fn query(&self, q: usize, lanes: usize) -> Vec<F128> {
        let low = self.ids.len() / lanes;
        let upper = &self.high[q / low * self.entries..][..self.entries];
        let rows = if self.cosets.is_some() { low / 4 } else { low };
        let bits = rows.ilog2() as usize;
        let mut weights = Vec::with_capacity(rows);
        weights.push(F128::ONE);
        for bit in 0..bits {
            let factor = self.factor(q, bit);
            for i in 0..weights.len() {
                weights.push(weights[i] * factor);
            }
        }
        let mut row = vec![F128::ZERO; lanes];
        if let Some(cosets) = &self.cosets {
            let a = self.factor(q, bits);
            let b = self.factor(q, bits + 1);
            let ab = a * b;
            let offsets: Vec<_> = cosets
                .tails
                .iter()
                .map(|&[x, y, z]| {
                    a * upper[x as usize] + b * upper[y as usize] + ab * upper[z as usize]
                })
                .collect();
            for ((scale, columns), tails) in weights
                .into_iter()
                .zip(self.ids.chunks_exact(lanes))
                .zip(cosets.positions.chunks_exact(lanes))
            {
                if scale != F128::ZERO {
                    for ((out, &id), &tail) in row.iter_mut().zip(columns).zip(tails) {
                        *out += (upper[id] + offsets[tail as usize]) * scale;
                    }
                }
            }
        } else {
            for (scale, columns) in weights.into_iter().zip(self.ids.chunks_exact(lanes)) {
                if scale != F128::ZERO {
                    for (out, &id) in row.iter_mut().zip(columns) {
                        *out += upper[id] * scale;
                    }
                }
            }
        }
        row
    }

    /// Initialize every output word through the two stages covered by the triple dictionary.
    /// Return the first remaining layer of the regular interleaved NTT.
    pub(in crate::pcs) fn write_prefix(&self, dst: &mut [std::mem::MaybeUninit<F128>]) -> usize {
        let cosets = self.cosets.as_ref().expect("indexed commitment has cosets");
        let span = cosets.positions.len();
        let count = self.high.len() / self.entries;
        assert_eq!(dst.len(), count * self.ids.len());
        let level = count.ilog2() as usize;
        dst.par_chunks_mut(self.ids.len())
            .enumerate()
            .for_each(|(q, dest)| {
                let upper = &self.high[q * self.entries..][..self.entries];
                let t0 = self.ntt.twiddle(level, q);
                let t1 = self.ntt.twiddle(level + 1, 2 * q);
                let t2 = self.ntt.twiddle(level + 1, 2 * q + 1);
                let offsets: Vec<_> = cosets
                    .tails
                    .iter()
                    .map(|&[b, c, d]| {
                        let (b, c, d) = (upper[b as usize], upper[c as usize], upper[d as usize]);
                        let x = c * t0;
                        let y = b + d * t0;
                        let z = x + c;
                        let w = y + d;
                        let lo = x + y * t1;
                        let hi = z + w * t2;
                        [lo, lo + y, hi, hi + w]
                    })
                    .collect();
                let mut blocks = dest.chunks_exact_mut(span);
                let mut blocks: [&mut [_]; 4] = std::array::from_fn(|_| blocks.next().unwrap());
                for (i, (&id, &tail)) in self.ids.iter().zip(&cosets.positions).enumerate() {
                    let base = upper[id];
                    for (block, &off) in blocks.iter_mut().zip(&offsets[tail as usize]) {
                        block[i].write(base + off);
                    }
                }
            });
        level + 2
    }
}

impl<'a> Rows<'a> {
    pub(super) fn new(
        encoded: &'a [F128],
        message: &[F128],
        lanes: usize,
        log_rate: usize,
        lane_major: bool,
    ) -> Self {
        if !encoded.is_empty() {
            return Self::Dense(Cow::Borrowed(encoded));
        }
        assert!(
            !lane_major,
            "deferred L0 requires position-major coefficients"
        );
        if let Some(index) = Indexed::new(message, lanes, log_rate, false) {
            return Self::Indexed(index);
        }
        let mut codeword = vec![F128::ZERO; message.len() << log_rate];
        codeword
            .par_chunks_mut(message.len())
            .for_each(|copy| copy.copy_from_slice(message));
        let log_rows = (message.len() / lanes).ilog2() as usize;
        AdditiveNttF128::standard(log_rows + log_rate).forward_transform_interleaved_from_layer(
            &mut codeword,
            lanes,
            log_rate,
        );
        Self::Dense(Cow::Owned(codeword))
    }

    pub(super) fn open(&self, queries: &[usize], lanes: usize) -> Vec<Vec<F128>> {
        match self {
            Self::Dense(words) => queries
                .iter()
                .map(|&q| words[q * lanes..(q + 1) * lanes].to_vec())
                .collect(),
            Self::Indexed(index) => queries.par_iter().map(|&q| index.query(q, lanes)).collect(),
        }
    }
}

fn upper_layers(log_rows: usize) -> usize {
    (log_rows / 4).clamp(1, 6).min(log_rows)
}

fn fingerprint(tag: u64, word: F128) -> u64 {
    const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
    ((tag ^ word.lo).wrapping_mul(MIX) ^ word.hi).wrapping_mul(MIX)
}

/// Estimate whether the upper-coordinate vectors fit the opening's dictionary.
/// Sample contiguous groups across the whole input so locally repeated trace
/// values and isolated high-entropy regions are both represented. The exact
/// dictionary check at opening remains authoritative.
pub fn likely_indexed_l0(source: &[F128], lanes: usize) -> bool {
    if !source.len().is_power_of_two() || !lanes.is_power_of_two() || lanes > source.len() {
        return false;
    }
    let log_rows = (source.len() / lanes).ilog2() as usize;
    let width = source.len() >> upper_layers(log_rows);
    let group = width.min(64);
    let windows = (width / group).min(256);
    let stride = width / windows;
    let mut tags = vec![0; windows * group];
    tags.par_chunks_mut(group)
        .enumerate()
        .for_each(|(window, group_tags)| {
            let start = window * stride + (window * 73 % (stride / group)) * group;
            for row in source.chunks_exact(width) {
                for (tag, &word) in group_tags.iter_mut().zip(&row[start..]) {
                    *tag = fingerprint(*tag, word);
                }
            }
        });
    let limit = tags.len() / 4;
    tags.sort_unstable();
    tags.dedup();
    tags.len() <= limit
}

/// Fingerprints identify candidates; the complete comparison below is authoritative.
fn dictionary(source: &[F128], width: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut tags = vec![0u64; width];
    tags.par_chunks_mut(512)
        .enumerate()
        .for_each(|(chunk, tags)| {
            for row in source.chunks_exact(width) {
                for (tag, &word) in tags.iter_mut().zip(&row[chunk * 512..]) {
                    *tag = fingerprint(*tag, word);
                }
            }
        });
    let mut classes = HashMap::new();
    let mut representatives = Vec::new();
    let mut ids = Vec::with_capacity(width);
    for (i, tag) in tags.into_iter().enumerate() {
        let id = *classes.entry(tag).or_insert_with(|| {
            representatives.push(i);
            representatives.len() - 1
        });
        if representatives.len() > width / 4 {
            return None;
        }
        ids.push(id);
    }
    drop(classes);
    let exact = source.par_chunks(width).all(|row| {
        row.iter()
            .zip(&ids)
            .all(|(&v, &id)| v == row[representatives[id]])
    });
    exact.then_some((ids, representatives))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_cosets_match_native_codeword_and_queries() {
        let log_rows = 14;
        let lanes = 16;
        let len = lanes << log_rows;
        let width = len >> upper_layers(log_rows);
        let span = width / 4;
        let source: Vec<_> = (0..len)
            .map(|i| {
                let row = i / width;
                let part = (i % width) / span;
                let pos = i % span;
                let v = if part == 0 {
                    pos % 1024
                } else {
                    (pos % 17) * 3 + part
                };
                F128::new(
                    (v as u64 + 1).wrapping_pow(5),
                    (row * (v + 17) + part) as u64,
                )
            })
            .collect();
        for log_rate in [1, 2] {
            let ntt = AdditiveNttF128::standard(log_rows + log_rate);
            let mut dense = source.clone();
            dense.resize(len << log_rate, F128::ZERO);
            ntt.forward_transform_interleaved(&mut dense, lanes);
            let index = Indexed::new(&source, lanes, log_rate, true).expect("repeated triples");
            let mut initialized = vec![std::mem::MaybeUninit::new(F128::ZERO); dense.len()];
            let level = index.write_prefix(&mut initialized);
            // Every slot was already initialized to zero before the prefix fill.
            let mut actual: Vec<_> = initialized
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            ntt.forward_transform_interleaved_from_layer(&mut actual, lanes, level);
            assert_eq!(actual, dense);
            for q in [
                0,
                1,
                span / lanes - 1,
                span / lanes,
                11_257,
                dense.len() / lanes - 1,
            ] {
                assert_eq!(index.query(q, lanes), dense[q * lanes..(q + 1) * lanes]);
            }
        }
        let distinct: Vec<_> = (0..width).collect();
        assert!(Cosets::new(&distinct, width).is_none());
    }

    #[test]
    fn preflight_checks_beyond_a_repeated_prefix() {
        let lanes = 16;
        let count = 1usize << 18;
        let width = count >> upper_layers((count / lanes).ilog2() as usize);
        let mut source = vec![F128::ZERO; count];
        assert!(likely_indexed_l0(&source, lanes));
        for (i, word) in source.iter_mut().enumerate() {
            if i % width >= width / 2 {
                *word = F128::new(i as u64, 1);
            }
        }
        assert!(!likely_indexed_l0(&source, lanes));
        assert!(dictionary(&source, width).is_none());
    }

    #[test]
    fn indexed_and_dense_fallback_match_full_ntt() {
        for log_rate in [1usize, 2] {
            for lanes in [2usize, 8] {
                let rows = 256;
                let count = rows * lanes;
                for repeated in [false, true] {
                    let source: Vec<_> = (0..count)
                        .map(|i| {
                            let v = if repeated {
                                (i / (count / 4)) * 7 + i % 3
                            } else {
                                i
                            };
                            F128::new((v as u64).wrapping_pow(5), (v + 19) as u64)
                        })
                        .collect();
                    assert_eq!(likely_indexed_l0(&source, lanes), repeated);
                    let mut expected = source.clone();
                    expected.resize(count << log_rate, F128::ZERO);
                    AdditiveNttF128::standard(rows.ilog2() as usize + log_rate)
                        .forward_transform_interleaved(&mut expected, lanes);
                    let encoded = Rows::new(&[], &source, lanes, log_rate, false);
                    assert_eq!(matches!(encoded, Rows::Indexed(_)), repeated);
                    let queries = [0, 1, 77, rows - 1, rows, (rows << log_rate) - 1, 77];
                    for (values, q) in encoded.open(&queries, lanes).iter().zip(queries) {
                        assert_eq!(values, &expected[q * lanes..(q + 1) * lanes]);
                    }
                }
            }
        }
    }
}
