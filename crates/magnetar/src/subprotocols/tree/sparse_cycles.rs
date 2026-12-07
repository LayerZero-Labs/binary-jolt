//! A repeating address block plus the rows whose one-hot index differs.
//! A sum over the repeating block marginalizes the high equality variables to one.
//! Each exceptional pair subtracts its background contribution and adds its own.
use super::*;
use std::collections::BTreeMap;

pub(super) struct SparseCycles {
    block: Vec<u32>,
    changes: Vec<(usize, u32)>,
}

impl SparseCycles {
    pub(super) fn from_planes(planes: &Planes, cols: &[usize]) -> Option<Self> {
        if planes.words < 16 || crate::zkvm::witness::dense_passes() {
            return None;
        }
        if let Some(masks) = cols
            .iter()
            .map(|&z| planes.repeated_mask(z))
            .collect::<Option<Vec<_>>>()
        {
            return Some(Self {
                block: Self::addresses(&masks).to_vec(),
                changes: Vec::new(),
            });
        }
        let mut bits = cols.to_vec();
        let rd = planes.reader(&mut [&mut bits]);
        let mut buf = rd.buf();
        let middle = planes.words / 2;
        let max_period = 64.min(planes.words / 8);
        // Sample interior chunks to choose a candidate only. The full pass checks every bit.
        let period = std::iter::successors(Some(1), |p| Some(p * 2))
            .take_while(|&p| p <= max_period)
            .find(|&p| {
                let mut other = rd.buf();
                (0..16).all(|i| {
                    let w = (i * (planes.words / 16) + i) & (planes.words - 1);
                    if w < max_period || w >= planes.words - max_period {
                        return true;
                    }
                    let a = rd.chunk(w, &mut buf);
                    let b = rd.chunk(middle + w % p, &mut other);
                    bits.iter().all(|&k| a[k] == b[k])
                })
            })?;
        let patterns: Vec<Vec<_>> = (middle..middle + period)
            .map(|w| {
                let c = rd.chunk(w, &mut buf);
                bits.iter().map(|&z| c[z]).collect()
            })
            .collect();
        let block = patterns
            .iter()
            .flat_map(|masks| Self::addresses(masks))
            .collect();
        let limit = (planes.words / 4).clamp(16, 256);
        let parts: Option<Vec<_>> = (0..planes.words.div_ceil(1024))
            .into_par_iter()
            .map(|part| {
                let mut buf = rd.buf();
                let mut diff = Vec::new();
                for w in part * 1024..((part + 1) * 1024).min(planes.words) {
                    let row = rd.chunk(w, &mut buf);
                    let mut delta = bits
                        .iter()
                        .zip(&patterns[w % period])
                        .fold(0, |d, (&z, &p)| d | (row[z] ^ p));
                    if diff.len() + delta.count_ones() as usize > limit {
                        return None;
                    }
                    while delta != 0 {
                        let lane = delta.trailing_zeros() as usize;
                        let addr = bits
                            .iter()
                            .enumerate()
                            .fold(0, |a, (i, &z)| a | (((row[z] >> lane) & 1) as u32) << i);
                        diff.push((64 * w + lane, addr));
                        delta &= delta - 1;
                    }
                }
                Some(diff)
            })
            .collect();
        let parts = parts?;
        if parts.iter().map(Vec::len).sum::<usize>() > limit {
            return None;
        }
        let changes = parts.into_iter().flatten().collect();
        Some(Self { block, changes })
    }

    fn addresses(masks: &[u64]) -> [u32; 64] {
        debug_assert!(masks.len() <= 32);
        let mut words = [0; 64];
        words[..masks.len()].copy_from_slice(masks);
        crate::zkvm::witness::transpose64(&mut words);
        words.map(|v| v as u32)
    }

    pub(super) fn histogram(&self, tau: &[K]) -> AddrHist {
        let mut entries = BTreeMap::new();
        for (&a, w) in self
            .block
            .iter()
            .zip(eq_table(&tau[..self.block.len().trailing_zeros() as usize]))
        {
            *entries.entry(a).or_insert(zero()) += w;
        }
        for &(i, a) in &self.changes {
            let w = crate::field::eq::eq_at(tau, i);
            *entries
                .entry(self.block[i % self.block.len()])
                .or_insert(zero()) += w;
            *entries.entry(a).or_insert(zero()) += w;
        }
        let (addrs, single) = entries.into_iter().unzip();
        AddrHist {
            addrs: Some(std::sync::Arc::new(addrs)),
            single,
            pair: None,
        }
    }

    pub(super) fn map(&self, at: impl Fn(u32) -> Children) -> FoldedRows {
        FoldedRows {
            block: self.block.iter().map(|&a| at(a)).collect(),
            changes: self.changes.iter().map(|&(i, a)| (i, at(a))).collect(),
        }
    }
}

type Children = [K; 2];

pub(super) struct FoldedRows {
    block: Vec<Children>,
    changes: Vec<(usize, Children)>,
}

impl FoldedRows {
    fn pair(&self, index: usize) -> [Children; 2] {
        let mask = self.block.len() - 1;
        [
            self.block[(2 * index) & mask],
            self.block[(2 * index + 1) & mask],
        ]
    }

    fn exceptions(&self) -> impl Iterator<Item = (usize, [Children; 2])> + '_ {
        self.changes
            .chunk_by(|a, b| a.0 / 2 == b.0 / 2)
            .map(|entries| {
                let i = entries[0].0 / 2;
                let mut pair = self.pair(i);
                for &(u, value) in entries {
                    pair[u % 2] = value;
                }
                (i, pair)
            })
    }

    pub(super) fn message(&self, rest: &[K]) -> Children {
        let product = |[[l0, r0], [l1, r1]]: [Children; 2]| [l0 * r0, (l0 + l1) * (r0 + r1)];
        let n = (self.block.len() / 2).max(1).trailing_zeros() as usize;
        let mut out = [zero(); 2];
        for (i, w) in eq_table(&rest[..n]).into_iter().enumerate() {
            let base = product(self.pair(i));
            for j in 0..2 {
                out[j] += w * base[j];
            }
        }
        for (i, pair) in self.exceptions() {
            let w = crate::field::eq::eq_at(rest, i);
            let (actual, base) = (product(pair), product(self.pair(i)));
            for j in 0..2 {
                out[j] += w * (actual[j] + base[j]);
            }
        }
        out
    }

    pub(super) fn bind(&mut self, r: K) {
        let fold = |[a, b]: [Children; 2]| std::array::from_fn(|i| a[i] + r * (a[i] + b[i]));
        let block: Vec<_> = (0..(self.block.len() / 2).max(1))
            .map(|i| fold(self.pair(i)))
            .collect();
        self.changes = self
            .exceptions()
            .filter_map(|(i, p)| {
                let v = fold(p);
                (v != block[i % block.len()]).then_some((i, v))
            })
            .collect();
        self.block = block;
    }

    pub(super) fn final_value(&self) -> Children {
        self.changes.first().map_or(self.block[0], |entry| entry.1)
    }
}

/// Bind indexed and dense trees to the same challenges. Only dense trees allocate
/// a field table, after the first round consumes their compact address pairs.
#[allow(clippy::too_many_arguments)]
pub(super) fn rounds<P: ProverTr>(
    tr: &mut P,
    trees: &[TreeLayer],
    rows: &[Option<SparseCycles>],
    hists: &[AddrHist],
    vals: &[ChildValues],
    mut insts: Vec<crate::subprotocols::sumcheck::ProductInst>,
    point: &mut Vec<K>,
    bufs: &mut (Vec<u128>, Vec<u128>),
    tail: &std::ops::Range<usize>,
) -> Result<Vec<K>> {
    use crate::subprotocols::sumcheck::ProductBatch;
    let first = point.len();
    let end = insts[0].tau.len();
    let mut folded: Vec<_> = rows
        .iter()
        .zip(vals)
        .map(|(s, v)| s.as_ref().map(|s| s.map(|a| v.at(a).into())))
        .collect();
    let mut q = Vec::with_capacity(2 * trees.len());
    for (t, tl) in trees.iter().enumerate() {
        let rest = &insts[t].tau[first + 1..];
        if let Some(f) = &folded[t] {
            q.extend(f.message(rest));
        } else if let Some(pairs) = tl.pairs.as_ref() {
            let values: Vec<_> = (0..pairs.slot_count())
                .map(|s| vals[t].at(pairs.addr_of(s)))
                .collect();
            let mut msg = [zero(); 2];
            for (k, &w) in hists[t]
                .pair
                .as_ref()
                .expect("address pair histogram")
                .iter()
                .enumerate()
            {
                let (a, b) = pairs.slots(k);
                let ((l0, v0), (l1, v1)) = (values[a], values[b]);
                msg[0] += w * l0 * v0;
                msg[1] += w * (l0 + l1) * (v0 + v1);
            }
            q.extend(msg);
        } else {
            q.extend(tail_eq_pass(
                &[rest],
                2,
                tl.addr.len() / 2,
                tail,
                |start, _, out| {
                    for (j, dst) in out.chunks_exact_mut(2).enumerate() {
                        let u = 2 * (start + j);
                        let (l0, v0) = vals[t].at(tl.addr[u]);
                        let (l1, v1) = vals[t].at(tl.addr[u + 1]);
                        dst.copy_from_slice(&[l0 * v0, (l0 + l1) * (v0 + v1)]);
                    }
                },
            ));
        }
    }
    let r0 = gruen_round(tr, &mut insts, first, &q, G_ROUND)?;
    point.push(r0);
    for f in folded.iter_mut().flatten() {
        f.bind(r0);
    }
    let dense: Vec<_> = (0..trees.len()).filter(|&i| folded[i].is_none()).collect();
    let mut batch = (!dense.is_empty()).then(|| {
        let insts_dense = dense
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut inst = insts[t].clone();
                inst.prods = vec![(2 * i, 2 * i + 1)];
                inst
            })
            .collect();
        let bind = |(l0, v0): (K, K), (l1, v1): (K, K)| {
            [
                (l0 + r0 * (l0 + l1)).to_raw(),
                (v0 + r0 * (v0 + v1)).to_raw(),
            ]
        };
        let tables: Vec<_> = dense
            .iter()
            .map(|&t| {
                trees[t].pairs.as_ref().map(|pairs| {
                    let values: Vec<_> = (0..pairs.slot_count())
                        .map(|s| vals[t].at(pairs.addr_of(s)))
                        .collect();
                    (0..pairs.count())
                        .map(|k| {
                            let (a, b) = pairs.slots(k);
                            bind(values[a], values[b])
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let width = 2 * dense.len();
        ProductBatch::produce(
            width,
            end - first - 1,
            insts_dense,
            first + 1,
            std::mem::take(bufs),
            |p0, rows| {
                for (j, row) in rows.chunks_exact_mut(width).enumerate() {
                    let p = p0 + j;
                    for ((dst, &t), tab) in row.chunks_exact_mut(2).zip(&dense).zip(&tables) {
                        let v = tab.as_ref().map_or_else(
                            || {
                                bind(
                                    vals[t].at(trees[t].addr[2 * p]),
                                    vals[t].at(trees[t].addr[2 * p + 1]),
                                )
                            },
                            |tab| tab[trees[t].pair(p)],
                        );
                        dst.copy_from_slice(&v);
                    }
                }
            },
            tail.clone(),
        )
    });
    for k in first + 1..end {
        let mut dense_q = batch.as_mut().into_iter().flat_map(|b| b.messages());
        q.clear();
        for (f, i) in folded.iter().zip(&insts) {
            q.extend(f.as_ref().map_or_else(
                || dense_q.next().expect("dense tree message").into(),
                |f| f.message(&i.tau[k + 1..]),
            ));
        }
        let r = gruen_round(tr, &mut insts, k, &q, G_ROUND)?;
        point.push(r);
        if let Some(b) = &mut batch {
            b.bind_challenge(r);
        }
        for f in folded.iter_mut().flatten() {
            f.bind(r);
        }
    }
    let mut finals = Vec::new();
    if let Some(mut b) = batch {
        finals = b.finals();
        *bufs = b.into_buffers();
    }
    let mut dense_values = finals.chunks_exact(2);
    Ok(folded
        .into_iter()
        .flat_map(|f| {
            f.map_or_else(
                || {
                    dense_values
                        .next()
                        .expect("dense tree values")
                        .try_into()
                        .unwrap()
                },
                |f| f.final_value(),
            )
        })
        .collect())
}
