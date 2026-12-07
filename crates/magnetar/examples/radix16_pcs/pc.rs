//! For a physical N-variable bit polynomial H, split coordinates as (b, a, p):
//! one low bit, k-1 middle bits within the PC component, and N-k prefix bits.
//! Two adjacent PC bits form a radix-4 index. H stores selectors 0,1 in the
//! original PC prefix and selectors 2,3 in a spare prefix of equal size.
//! At Mosaic's fixed a, each Q[p,b] is an evaluation of H. Checking the public
//! linear projection links G to Q. After absorbing Q, opening at fresh (b,p)
//! binds Q to H by a multilinear identity of total degree at most 1+N-k.
use super::*;
use magnetar::field::eq::{eq_at, ByteTables};
use magnetar::protocol::one;
use magnetar::zkvm::{columns::Component, prover::slots::SlotLayout};

#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub k: usize,
    pub pc: usize,
    pub spare: usize,
    pub prefix_vars: usize,
}

impl Placement {
    pub fn new(slots: &SlotLayout) -> Result<Self> {
        let (base, k) = slots.g.of(Component::Pc);
        let n = slots
            .pcs
            .slot(TRACE)
            .ok_or("missing trace slot")?
            .log_carriers as usize
            + 7;
        Self::place(base, k, slots.g.used_bits, n)
    }

    fn place(base: usize, k: usize, used_bits: usize, n: usize) -> Result<Self> {
        if k < 7 || k > n || n >= usize::BITS as usize - 1 {
            return Err("unsupported PC or trace bit dimension".into());
        }
        let size = 1usize << k;
        if base % size != 0
            || base.checked_add(size).is_none_or(|end| end > used_bits)
            || used_bits > 1 << n
        {
            return Err("invalid PC placement".into());
        }
        let spare = used_bits.div_ceil(size);
        let physical_n = n + usize::from(spare >= 1 << (n - k));
        let prefix_vars = physical_n - k;
        if prefix_vars > 8 {
            return Err("PC projection supports at most 256 trace prefixes".into());
        }
        Ok(Self {
            k,
            pc: base / size,
            spare,
            prefix_vars,
        })
    }

    pub fn log_carriers(self) -> u32 {
        (self.k + self.prefix_vars - 7) as u32
    }
    pub fn fields(self) -> usize {
        2 << self.prefix_vars
    }
    fn block_words(self) -> usize {
        1 << (self.k - 7)
    }

    /// Convert the PC and its unused companion block in place for the opening.
    pub fn encode_in_place(self, words: &mut Vec<u128>) {
        words.resize(1 << self.log_carriers(), 0);
        let width = self.block_words();
        let (original, spare) = words.split_at_mut(self.spare * width);
        original[self.pc * width..(self.pc + 1) * width]
            .par_iter_mut().zip(&mut spare[..width]).for_each(|(v, high)| {
                *high = selector_pair(*v, true);
                *v = selector_pair(*v, false);
            });
    }

    /// In little-endian order Q contains two adjacent fields for each prefix.
    /// Marginalize the six pair coordinates in a carrier with byte subset sums,
    /// then stream the remaining equality weights in groups of at most 1024 words.
    pub fn evaluate(self, words: &[u128], t: &[K]) -> Vec<K> {
        let tabs = ByteTables::new(&eq_table(&t[1..7]));
        let split = self.k.min(17);
        let low = eq_table(&t[7..split]);
        let sums: Vec<_> = words
            .par_chunks(self.block_words())
            .enumerate()
            .map(|(prefix, block)| {
                block
                    .par_chunks(low.len())
                    .enumerate()
                    .map(|(i, chunk)| {
                        let mut partial = [zero(); 3];
                        let mut add = |word: u128, weight: K| {
                            if word == 0 {
                                return;
                            }
                            let x = even_bits(word);
                            let y = even_bits(word >> 1);
                            partial[0] += weight * tabs.sum_bits(&[x]);
                            partial[1] += weight * tabs.sum_bits(&[y]);
                            if prefix == self.pc {
                                partial[2] += weight * tabs.sum_bits(&[x & y]);
                            }
                        };
                        // PC and other row fields recur in loops. Equal words
                        // have identical subset sums, so combine their weights.
                        // Sample the block to keep high-entropy words on the direct path.
                        let mut seen = [0u128; 32];
                        let repeated = chunk
                            .iter()
                            .take(32)
                            .copied()
                            .filter(|&v| v != 0)
                            .any(|v| std::mem::replace(&mut seen[bucket(v)], v) == v);
                        if repeated {
                            let mut entries = [(0u128, zero()); 32];
                            for (&word, &weight) in chunk.iter().zip(&low) {
                                if word == 0 {
                                    continue;
                                }
                                let entry = &mut entries[bucket(word)];
                                if entry.0 == word {
                                    entry.1 += weight;
                                } else {
                                    add(entry.0, entry.1);
                                    *entry = (word, weight);
                                }
                            }
                            for (word, weight) in entries {
                                add(word, weight);
                            }
                        } else {
                            for (&word, &weight) in chunk.iter().zip(&low) {
                                add(word, weight);
                            }
                        }
                        let high = eq_at(&t[split..self.k], i);
                        partial.map(|v| v * high)
                    })
                    .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|i| a[i] + b[i]))
            })
            .collect();
        let mut q = vec![zero(); self.fields()];
        for (p, &[x, y, _]) in sums.iter().enumerate() {
            q[2 * p..2 * p + 2].copy_from_slice(&[x, y]);
        }
        let [x, y, xy] = sums[self.pc];
        q[2 * self.pc..2 * self.pc + 2].copy_from_slice(&[one() + x + y + xy, x + xy]);
        q[2 * self.spare..2 * self.spare + 2].copy_from_slice(&[y + xy, xy]);
        q
    }

    pub fn check(self, t: &BitClaim, q: &[K]) -> Result<()> {
        // Extension coordinates are zero, so added high prefixes have zero weight.
        let mut value = zero();
        for (p, w) in eq_table(&t.point[self.k..]).into_iter().enumerate() {
            if p == self.spare {
                continue;
            }
            let [a, b] = if p == self.pc {
                let both = q[2 * self.spare + 1];
                [q[2 * self.pc + 1] + both, q[2 * self.spare] + both]
            } else {
                [q[2 * p], q[2 * p + 1]]
            };
            value += w * (a + t.point[0] * (a + b));
        }
        if value != t.value {
            return Err("PC selectors do not project to the guest trace claim".into());
        }
        Ok(())
    }

    pub fn claim(self, t: &BitClaim, mut q: Vec<K>, r: &[K]) -> BitClaim {
        // Bind the low bit first, then the prefix bits in little-endian order.
        let mut pairs = q.len() / 2;
        for &coordinate in r {
            for i in 0..pairs {
                let (a, b) = (q[2 * i], q[2 * i + 1]);
                q[i] = a + coordinate * (a + b);
            }
            pairs /= 2;
        }
        let value = q[0];
        let point = [&r[..1], &t.point[1..self.k], &r[1..]].concat();
        BitClaim {
            slot: TRACE,
            point,
            value,
        }
    }
}

/// A collision flushes the previous word and its accumulated weight.
fn bucket(word: u128) -> usize {
    let mixed = (word as u64).rotate_left(19) ^ (word >> 64) as u64;
    (mixed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59) as usize
}

/// Gather the even bit of each radix-4 pair into one u64.
fn even_bits(x: u128) -> u64 {
    fn half(mut x: u64) -> u64 {
        x &= 0x5555_5555_5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
        x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
        x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
        x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
        (x | (x >> 16)) & 0xffff_ffff
    }
    half(x as u64) | half((x >> 64) as u64) << 32
}

fn selector_pair(word: u128, high: bool) -> u128 {
    const EVEN: u128 = u128::MAX / 3;
    let x = word & EVEN;
    let y = (word >> 1) & EVEN;
    let enabled = if high { y } else { EVEN ^ y };
    (enabled & !x) | ((enabled & x) << 1)
}

pub(super) struct Source<'a> {
    pub layout: Placement,
    pub words: &'a [u128],
}

impl CarrierSource for Source<'_> {
    fn len(&self) -> usize {
        1 << self.layout.log_carriers()
    }

    fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
        let end = first
            .checked_add(out.len())
            .filter(|&e| e <= self.len())
            .ok_or_else(|| PcsError::Witness("PC carrier out of bounds".into()))?;
        let p = self.layout;
        let width = p.block_words();
        let mut cursor = first;
        while cursor < end {
            let prefix = cursor / width;
            let stop = end.min((prefix + 1) * width);
            let dst = &mut out[cursor - first..stop - first];
            if prefix == p.pc || prefix == p.spare {
                let start = p.pc * width + cursor % width;
                for (o, &v) in dst
                    .iter_mut()
                    .zip(&self.words[start..start + stop - cursor])
                {
                    *o = selector_pair(v, prefix == p.spare);
                }
            } else {
                let live = stop.min(self.words.len()).saturating_sub(cursor);
                if live != 0 {
                    dst[..live].copy_from_slice(&self.words[cursor..cursor + live]);
                }
                dst[live..].fill(0);
            }
            cursor = stop;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(words: &[u128], point: &[K]) -> K {
        eq_table(point)
            .into_iter()
            .enumerate()
            .filter(|(i, _)| words[i / 128] >> (i % 128) & 1 != 0)
            .fold(zero(), |a, (_, w)| a + w)
    }

    #[test]
    fn ranged_pc_selectors_and_projections_match_dense_with_or_without_extra_prefix_bit() {
        for used in [513, 1024] {
            let p = Placement::place(256, 8, used, 10).unwrap();
            let mut words = vec![0u128; 8];
            for i in 0..used {
                if (i * 13 ^ (i >> 2) ^ (i >> 5)) % 7 < 3 {
                    words[i / 128] |= 1 << (i % 128);
                }
            }
            let source = Source {
                layout: p,
                words: &words,
            };
            let mut actual = vec![0; source.len()];
            for (i, dst) in actual.chunks_mut(3).enumerate() {
                source.read(3 * i, dst).unwrap();
            }
            let mut expected = vec![0; source.len()];
            expected[..words.len()].copy_from_slice(&words);
            let width = p.block_words();
            for block in [p.pc, p.spare] {
                expected[block * width..(block + 1) * width].fill(0);
            }
            for i in 0..128 {
                let pc_offset = 256 + 2 * i;
                let d = (words[pc_offset / 128] >> (pc_offset % 128)) as usize & 3;
                let position = ([p.pc, p.spare][d / 2] << p.k) + 2 * i + d % 2;
                expected[position / 128] |= 1 << (position % 128);
            }
            assert_eq!(actual, expected);
            let mut owned = words.clone();
            p.encode_in_place(&mut owned);
            assert_eq!(owned, expected);
            assert!(source.read(source.len(), &mut [0]).is_err());
            let point: Vec<_> = (0..10)
                .map(|i| K::from_raw(17u128.rotate_left(7 * i)))
                .collect();
            let t = BitClaim {
                slot: TRACE,
                value: dense(&words, &point),
                point,
            };
            let q = p.evaluate(&words, &t.point);
            p.check(&t, &q).unwrap();
            for (i, &v) in q.iter().enumerate() {
                let prefix: Vec<_> = (0..p.prefix_vars)
                    .map(|j| K::from_raw(((i >> (j + 1)) & 1) as u128))
                    .collect();
                let point = [
                    &[K::from_raw((i & 1) as u128)][..],
                    &t.point[1..p.k],
                    &prefix,
                ]
                .concat();
                assert_eq!(v, dense(&expected, &point));
            }
            let r: Vec<_> = (0..1 + p.prefix_vars)
                .map(|i| K::from_raw(45u128.rotate_left(5 * i as u32)))
                .collect();
            let claim = p.claim(&t, q, &r);
            assert_eq!(claim.value, dense(&expected, &claim.point));
        }
        assert!(Placement::place(0, 7, 1 << 18, 18).is_err());
    }

    #[test]
    fn repeated_words_with_bucket_collisions_match_the_index_histogram() {
        let p = Placement::place(0, 13, 1 << 13, 14).unwrap();
        let first = 0x1234_8765_eeff_9812u128;
        let second = (first + 1..).find(|&w| bucket(w) == bucket(first)).unwrap();
        let pattern = [first, first, 0, second, second, first, second, 0];
        let words: Vec<_> = (0..p.block_words())
            .map(|i| pattern[i % pattern.len()])
            .collect();
        let t: Vec<_> = (0..14)
            .map(|i| K::from_raw(29u128.rotate_left(i * 9)))
            .collect();
        let q = p.evaluate(&words, &t);
        let mut expected = [zero(); 4];
        for (i, weight) in eq_table(&t[1..p.k]).into_iter().enumerate() {
            let digit = (words[i / 64] >> (2 * (i % 64))) & 3;
            expected[digit as usize] += weight;
        }
        assert_eq!(q, expected);
    }

    #[test]
    fn split_equality_weights_include_high_word_coordinates() {
        let p = Placement::place(0, 18, (1 << 18) + 128, 20).unwrap();
        let mut words = vec![0u128; (1 << 18) / 128 + 1];
        words[1057] = 1 << 93;
        words[2048] = 1 << 34;
        let t: Vec<_> = (0..20)
            .map(|i| K::from_raw(13u128.rotate_left(i * 9)))
            .collect();
        let q = p.evaluate(&words, &t);
        let hi = eq_at(&t[1..18], (1057 * 128 + 93) / 2);
        let other = eq_at(&t[1..18], 17);
        assert_eq!(&q[0..2], &[one() + hi, zero()]);
        assert_eq!(&q[2 * p.spare..2 * p.spare + 2], &[hi, zero()]);
        assert_eq!(&q[2..4], &[other, zero()]);
        let value = eq_at(&t, 1057 * 128 + 93) + eq_at(&t, (1 << 18) + 34);
        p.check(
            &BitClaim {
                slot: TRACE,
                point: t,
                value,
            },
            &q,
        )
        .unwrap();
    }
}
