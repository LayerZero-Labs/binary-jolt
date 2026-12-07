//! Sum register virtual rounds by identical blocks of one-hot address selections.
//! A schedule fixes every low-cycle address column. Its value columns enter the
//! product linearly, so the high equality weights can be summed before binding
//! any low challenge. The stored rounds still use the original register trace.
use super::trace::{mask_of, Trace, PORTS, SNAP_BITS, WRITE};
use super::CELLS;
use crate::field::eq::eq_table;
use crate::protocol::{zero, K};
use crate::subprotocols::twist::{sparse::MultiFold, WordFold};
use rayon::prelude::*;

struct Schedule<'a> {
    ports: &'a [u32],
    // A representative block's increments. Only differences need folding on other blocks.
    increments: &'a [u64],
    cells: Vec<usize>,
}

pub(super) struct Grouped<const N: usize> {
    // Little-endian low cycle coordinates of each term's equality polynomial.
    points: [Vec<K>; N],
    // High-weighted additive write terms per low cycle and term.
    increments: Vec<[K; N]>,
    templates: Vec<Vec<u64>>,
    ids: Vec<u8>,
    // One low-cycle table per (schedule, touched cell), each entry address and value per term.
    cells: Vec<Vec<([K; N], [K; N])>>,
}

impl<const N: usize> Grouped<N> {
    pub fn new<const Q: usize>(
        tr: &Trace,
        depth: usize,
        comb: &[[K; 8]; N],
        mf: &MultiFold,
        terms: &[(usize, usize, usize)],
        cycle: &[&[K]],
    ) -> Option<Self> {
        let width = 1 << depth;
        if tr.len() / width < 32 || tr.tail < tr.len() / 8 || crate::zkvm::witness::dense_passes() {
            return None;
        }
        let mut schedules: Vec<Schedule<'_>> = Vec::new();
        let mut ids = Vec::with_capacity(tr.len() / width);
        for (b, ports) in tr.addr.chunks_exact(width).enumerate() {
            let index = if let Some(i) = schedules.iter().position(|s| s.ports == ports) {
                i
            } else {
                // Bound both search and temporary storage on varied traces.
                if schedules.len() == 8 {
                    return None;
                }
                let mut cells = Vec::new();
                for i in 0..width {
                    cells.extend(tr.ports(b * width + i));
                }
                cells.sort_unstable();
                cells.dedup();
                schedules.push(Schedule {
                    ports,
                    increments: &tr.inc[b * width..(b + 1) * width],
                    cells,
                });
                schedules.len() - 1
            };
            ids.push(index as u8);
        }
        let high: Vec<_> = cycle.iter().map(|t| eq_table(&t[depth..])).collect();
        // Per schedule: total mass, weighted starting value per cell, weighted increment per cycle.
        let stride = 1 + CELLS + width;
        let empty = || vec![[zero(); N]; stride * schedules.len()];
        let sums = ids
            .par_chunks(1 << (SNAP_BITS - depth))
            .enumerate()
            .fold(empty, |mut sums, (snapshot, ids)| {
                let first = snapshot << SNAP_BITS;
                let mut regs = tr.regs_at(first);
                for (local, &id) in ids.iter().enumerate() {
                    let b = first / width + local;
                    let group = &schedules[id as usize];
                    let offset = id as usize * stride;
                    let totals = &mut sums[offset..offset + stride];
                    let weight: [K; N] = std::array::from_fn(|j| high[terms[j].0][b]);
                    for j in 0..N {
                        totals[0][j] += weight[j];
                    }
                    let add = |acc: &mut [K; N], word: u64| {
                        if word != 0 {
                            let folded = mf.fold::<Q>(word);
                            for j in 0..N {
                                acc[j] += weight[j] * folded[terms[j].2];
                            }
                        }
                    };
                    for &cell in &group.cells {
                        add(&mut totals[1 + cell], regs[cell]);
                    }
                    for (i, (&word, &template)) in tr.inc[b * width..(b + 1) * width]
                        .iter()
                        .zip(group.increments)
                        .enumerate()
                    {
                        add(&mut totals[1 + CELLS + i], word ^ template);
                        regs[(group.ports[i] >> 16) as usize] ^= word;
                    }
                }
                sums
            })
            .reduce(empty, |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b) {
                    for j in 0..N {
                        dst[j] += src[j];
                    }
                }
                a
            });

        let mut cells = Vec::new();
        let mut increments = vec![[zero(); N]; width];
        let templates = schedules.iter().map(|s| s.increments.to_vec()).collect();
        for (group, sums) in schedules.into_iter().zip(sums.chunks_exact(stride)) {
            let deltas: Vec<[K; N]> = group
                .increments
                .iter()
                .enumerate()
                .map(|(i, &template)| {
                    let folded = mf.fold::<Q>(template);
                    std::array::from_fn(|j| {
                        sums[1 + CELLS + i][j] + sums[0][j] * folded[terms[j].2]
                    })
                })
                .collect();
            for (sum, delta) in increments.iter_mut().zip(&deltas) {
                for j in 0..N {
                    sum[j] += comb[j][1 << WRITE] * delta[j];
                }
            }
            for cell in group.cells {
                let mut value = sums[1 + cell];
                let rows = group
                    .ports
                    .iter()
                    .zip(&deltas)
                    .map(|(&p, delta)| {
                        let ports: [usize; PORTS] = [
                            (p & 255) as usize,
                            (p >> 8 & 255) as usize,
                            (p >> 16) as usize,
                        ];
                        let mask = mask_of(&ports, cell);
                        let row = (std::array::from_fn(|j| comb[j][mask]), value);
                        if ports[WRITE] == cell {
                            for j in 0..N {
                                value[j] += delta[j];
                            }
                        }
                        row
                    })
                    .collect();
                cells.push(rows);
            }
        }
        Some(Self {
            points: std::array::from_fn(|j| cycle[terms[j].0][..depth].to_vec()),
            cells,
            increments,
            templates,
            ids,
        })
    }

    pub fn message(&self, bound: &[K], s1: bool) -> Vec<[K; 3]> {
        let round = bound.len().ilog2() as usize;
        let suffix: [_; N] = std::array::from_fn(|j| eq_table(&self.points[j][round + 1..]));
        let mut sums = [[zero(); 3]; N];
        for table in &self.cells {
            for (pair, rows) in table.chunks_exact(2 * bound.len()).enumerate() {
                let bind = |half: &[([K; N], [K; N])]| {
                    if bound.len() == 1 {
                        return half[0];
                    }
                    let (mut a, mut v) = ([zero(); N], [zero(); N]);
                    for (&(addr, val), &w) in half.iter().zip(bound) {
                        for j in 0..N {
                            a[j] += addr[j] * w;
                            v[j] += val[j] * w;
                        }
                    }
                    (a, v)
                };
                let (even, odd) = rows.split_at(bound.len());
                let ((a, v), (b, w)) = (bind(even), bind(odd));
                for j in 0..N {
                    let e = suffix[j][pair];
                    sums[j][0] += e * a[j] * v[j];
                    if s1 {
                        sums[j][1] += e * b[j] * w[j];
                    }
                    sums[j][2] += e * (a[j] + b[j]) * (v[j] + w[j]);
                }
            }
        }
        // An additive increment has no quadratic coefficient.
        for (pair, block) in self.increments.chunks_exact(2 * bound.len()).enumerate() {
            for (side, half) in block.chunks_exact(bound.len()).enumerate() {
                if side == 1 && !s1 {
                    continue;
                }
                let mut value = [zero(); N];
                for (x, &w) in half.iter().zip(bound) {
                    for j in 0..N {
                        value[j] += w * x[j];
                    }
                }
                for j in 0..N {
                    sums[j][side] += suffix[j][pair] * value[j];
                }
            }
        }
        sums.to_vec()
    }

    /// The first stored round needs one increment value per high row. Bind
    /// each group's template once, then apply only the differing increments.
    pub fn bind_extras(
        &self,
        r: &[K],
        inc: &[u64],
        folds: &[(usize, WordFold)],
    ) -> Vec<(usize, Vec<K>)> {
        let weights = eq_table(r);
        folds
            .iter()
            .map(|(j, fold)| {
                let base: Vec<_> = self
                    .templates
                    .iter()
                    .map(|template| {
                        template
                            .iter()
                            .zip(&weights)
                            .fold(zero(), |acc, (&x, &w)| acc + w * fold.fold(x))
                    })
                    .collect();
                let values = inc
                    .par_chunks_exact(weights.len())
                    .zip(&self.ids)
                    .map(|(block, &id)| {
                        let id = id as usize;
                        let mut sum = base[id];
                        for ((&word, &template), &w) in
                            block.iter().zip(&self.templates[id]).zip(&weights)
                        {
                            let delta = word ^ template;
                            if delta != 0 {
                                sum += w * fold.fold(delta);
                            }
                        }
                        sum
                    })
                    .collect();
                (*j, values)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;
    use crate::subprotocols::twist::{
        register::{rows::Rows, RegisterColumns},
        sparse::{Level, Source},
        WordFold,
    };

    #[test]
    fn exact_schedules_match_virtual_walks_and_varied_traces_fall_back() {
        let mut rng = TestRng(8711);
        let (n, depth) = (12, 5);
        let width = 1 << depth;
        let mut ports = vec![0u32; 1 << n];
        let mut inc = vec![0u64; ports.len()];
        for (i, (p, delta)) in ports.iter_mut().zip(&mut inc).enumerate() {
            let low = i % width;
            let select = if i / width % 3 == 0 {
                low % 4
            } else {
                (low + 3) % 9
            };
            *p = (select | (low % 4) << 8 | select << 16) as u32;
            *delta = rng.next_u64();
            if i >= (1 << n) - 52 {
                *p = 0;
                *delta = 0;
            }
        }
        let trace = Trace::of(RegisterColumns {
            ports: &ports,
            inc_reg: &inc,
        })
        .unwrap();
        let tau: Vec<Vec<_>> = (0..3).map(|_| (0..n).map(|_| rng.k()).collect()).collect();
        let cycle: Vec<_> = tau.iter().map(Vec::as_slice).collect();
        let folds: Vec<_> = (0..3)
            .map(|_| WordFold::at(&(0..6).map(|_| rng.k()).collect::<Vec<_>>()))
            .collect();
        let mf = MultiFold::new(&folds.iter().collect::<Vec<_>>());
        let comb = std::array::from_fn(|_| {
            let weights = [rng.k(), rng.k(), rng.k()];
            std::array::from_fn(|m| {
                (0..PORTS)
                    .filter(|i| m >> i & 1 != 0)
                    .fold(zero(), |a, i| a + weights[i])
            })
        });
        let terms = [(2, 0, 1), (0, 1, 2), (1, 2, 0)];
        let groups = Grouped::<3>::new::<3>(&trace, depth, &comb, &mf, &terms, &cycle).unwrap();
        let reference = Rows::<3, 3> {
            trace: &trace,
            comb,
            mf: &mf,
            grouped: None,
        };
        let r: Vec<_> = (0..depth).map(|_| rng.k()).collect();
        for i in 0..depth {
            let high: Vec<_> = tau.iter().map(|t| eq_table(&t[i + 1..])).collect();
            for s1 in [false, true] {
                let low = eq_table(&r[..i]);
                let mut plain = reference.level(&r[..i]).message(&terms, &high, s1);
                for (pair, chunk) in inc.chunks_exact(2 * low.len()).enumerate() {
                    for (side, half) in chunk.chunks_exact(low.len()).enumerate() {
                        if side == 1 && !s1 {
                            continue;
                        }
                        for (t, &(j, _, q)) in terms.iter().enumerate() {
                            let x = half
                                .iter()
                                .zip(&low)
                                .fold(zero(), |a, (&x, &w)| a + w * folds[q].fold(x));
                            plain[t][side] += high[j][pair] * comb[t][1 << WRITE] * x;
                        }
                    }
                }
                assert_eq!(groups.message(&low, s1), plain);
            }
        }
        for (b, p) in ports.chunks_exact_mut(width).enumerate() {
            p[0] = (b % CELLS) as u32;
        }
        let varied = Trace::of(RegisterColumns {
            ports: &ports,
            inc_reg: &inc,
        })
        .unwrap();
        assert!(Grouped::<3>::new::<3>(&varied, depth, &comb, &mf, &terms, &cycle).is_none());
    }
}
