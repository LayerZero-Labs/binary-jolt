//! A 64-node univariate zerocheck for the lane bits, followed by the
//! equality-weighted sumcheck over lane words and independent hashes.
use super::{circuit::{LOCAL_BITS, SLACK_CHECKS}, module::ChiRows, Packing};
use crate::field::eq::{eq_eval, eq_table, ByteTables};
use crate::field::simd::{Mul, Wide, V};
use crate::pcs::flock::challenger::{from_flock, to_flock};
use crate::protocol::*;
use crate::runtime::measure::span;
use crate::subprotocols::spartan::kernels::small_round;
use crate::subprotocols::sumcheck::GruenClaim;
use flock_core::field::F8;
use flock_core::ntt::{AdditiveNttGf8, InvNttTableByteSingleGf8};
use flock_core::zerocheck::multilinear::{interpolate_at_z_combined, lagrange_weights_naive};
use flock_core::zerocheck::univariate_skip_optimized::{
    medium_challenges_ghash, try_round1_lane_products, small_challenges_ghash,
};
use rayon::prelude::*;
use std::sync::OnceLock;

const SKIP: usize = 6;
const LANES: usize = 1 << SKIP;
// The interpolant has degree at most 127 over the two 64-node cosets.
const SKIP_GRIND_LOSS: u64 = 2 * LANES as u64 - 1;
type Sides = [K; 3];
// Switch to a streamed first fold above 4 GiB of dense field rows.
const DIRECT_ENTRIES: usize = ((4u64 << 30) / std::mem::size_of::<Sides>() as u64) as usize;

pub(super) struct RowWeights {
    pub lane: Vec<K>,
    pub suffix: Vec<K>,
}

// The first seven equality coordinates encode a basis of the binary field.
// A nonzero Boolean residual in these 128 rows cannot cancel. The rest of
// the equality point is sampled after the commitment.
fn equality_point(random: Vec<K>) -> Vec<K> {
    small_challenges_ghash()
        .into_iter()
        .chain(medium_challenges_ghash())
        .map(from_flock)
        .chain(random)
        .collect()
}

fn skip_weights(u: K) -> Vec<K> {
    lagrange_weights_naive(SKIP, to_flock(u))
        .into_iter()
        .map(from_flock)
        .collect()
}

fn skip_claim(message: &[K], u: K) -> K {
    let evaluations: Vec<_> = message.iter().copied().map(to_flock).collect();
    from_flock(interpolate_at_z_combined(&evaluations, SKIP, to_flock(u)))
}

fn skip_message(rows: &ChiRows, tau: &[K], batch: &[K]) -> Result<Vec<K>> {
    static TABLE: OnceLock<InvNttTableByteSingleGf8> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        InvNttTableByteSingleGf8::new(
            &AdditiveNttGf8::new(SKIP, F8::ZERO),
            &AdditiveNttGf8::new(SKIP, F8(LANES as u8)),
        )
    });
    let windows: Vec<_> = eq_table(&tau[7..LOCAL_BITS - SKIP])
        .into_iter()
        .map(to_flock)
        .collect();
    let weights: Vec<_> = batch.iter().copied().map(to_flock).collect();
    let sum = try_round1_lane_products(SLACK_CHECKS, &weights, &windows, table, |i, block| rows.fill(i, block, true))?;
    Ok(sum.into_iter().map(from_flock).collect())
}
fn moments(l: Sides, h: Sides) -> (K, K) {
    (l[0] * l[1] + l[2], (l[0] + h[0]) * (l[1] + h[1]))
}

fn add((a, b): (K, K), (c, d): (K, K)) -> (K, K) {
    (a + c, b + d)
}

fn lane_grid(block: &[[u64; 2]], bits: &ByteTables, weights: &[Mul]) -> [K; 9] {
    let mut sum = [Wide::zero(); 9];
    for (four, w) in block.chunks(4).zip(weights) {
        let [p, q, r, s] = std::array::from_fn(|i| {
            four.get(i)
                .map_or([zero(); 3], |row| lane_values(row, bits))
        });
        let mut sample = |i: usize, a: K, b: K, c: K| sum[i].madd(w, V::of(a * b + c));
        for (i, [a, b, c]) in [(0, p), (1, q), (3, r), (4, s)] {
            sample(i, a, b, c);
        }
        for (i, l, h) in [(2, p, q), (5, r, s), (6, p, r), (7, q, s)] {
            sample(i, l[0] + h[0], l[1] + h[1], zero());
        }
        sample(
            8,
            p[0] + q[0] + r[0] + s[0],
            p[1] + q[1] + r[1] + s[1],
            zero(),
        );
    }
    sum.map(Wide::get)
}

#[inline]
fn lane_values(row: &[u64; 2], bits: &ByteTables) -> Sides {
    [row[0], row[1], row[0] & row[1]].map(|w| {
        (0..8)
            .fold(V::zero(), |s, i| {
                s.add(V::at(&bits.tables[i], ((w >> (8 * i)) & 255) as usize))
            })
            .get()
    })
}

/// Bind one axis of a block-diagonal table. Fold each pair while accumulating
/// the next round's message from the newly folded values in registers.
fn bind_axis(
    tr: &mut impl ProverTr,
    g: &mut GruenClaim,
    point: &mut Vec<K>,
    tau: &[K],
    high: &[K],
    mut data: Vec<Sides>,
    mut stride: usize,
) -> Result<Vec<Sides>> {
    let pitch = stride;
    let mut previous = None;
    let zeros = [zero(); 3];
    for (k, &t) in tau.iter().enumerate() {
        let low: Vec<_> = eq_table(&tau[k + 1..]).into_iter().map(Mul::new).collect();
        let width = if previous.is_some() {
            stride.div_ceil(2)
        } else {
            stride
        };
        let (q0, qi) = data
            .par_chunks_mut(pitch)
            .zip(high)
            .map(|(block, &weight)| {
                let mut sums = [Wide::zero(); 2];
                for (pair, w) in low.iter().take(width.div_ceil(2)).enumerate() {
                    let left = 2 * pair;
                    let (l, h) = if let Some(r) = previous {
                        let mut fold = |i: usize| {
                            let a = block[2 * i];
                            let b = if 2 * i + 1 < stride {
                                block[2 * i + 1]
                            } else {
                                zeros
                            };
                            let value = std::array::from_fn(|j| a[j] + r * (a[j] + b[j]));
                            block[i] = value;
                            value
                        };
                        (
                            fold(left),
                            if left + 1 < width {
                                fold(left + 1)
                            } else {
                                zeros
                            },
                        )
                    } else {
                        (
                            block[left],
                            if left + 1 < width {
                                block[left + 1]
                            } else {
                                zeros
                            },
                        )
                    };
                    let (a, b) = moments(l, h);
                    sums[0].madd(w, V::of(a));
                    sums[1].madd(w, V::of(b));
                }
                (weight * sums[0].get(), weight * sums[1].get())
            })
            .reduce(|| (zero(), zero()), add);
        stride = width;
        let r = g.round(tr, t, q0, &[qi], 2)?;
        point.push(r);
        previous = Some(r);
    }
    Ok(data
        .par_chunks(pitch)
        .map(|block| match previous {
            Some(r) => {
                let h = if stride == 2 { block[1] } else { zeros };
                std::array::from_fn(|i| block[0][i] + r * (block[0][i] + h[i]))
            }
            None => block[0],
        })
        .collect())
}

pub(super) fn prove(
    tr: &mut impl ProverTr,
    rows: ChiRows,
    packing: Packing,
) -> Result<(RowWeights, Sides)> {
    let stride = SLACK_CHECKS;
    let n = LOCAL_BITS + packing.batch_bits();
    tr.grind(grind_bits(n as u64));
    let tau = equality_point(tr.challenges(n - SKIP - 7));
    let phase = span("keccak.chi.skip");
    let batch = packing.block_weights(&tau[LOCAL_BITS - SKIP..], rows.blocks);
    let message = skip_message(&rows, &tau, &batch)?;
    tr.send(&message);
    tr.grind(grind_bits(SKIP_GRIND_LOSS));
    let u = tr.challenge();
    let lane = skip_weights(u);
    let mut g = GruenClaim {
        claim: skip_claim(&message, u),
        pi: one(),
    };
    let mut point = Vec::with_capacity(n - SKIP);

    drop(phase);
    let phase = span("keccak.chi.fold");
    let bits = ByteTables::new(&lane);
    let word_tau = &tau[..LOCAL_BITS - SKIP];
    let (data, groups, bound) = if rows.blocks * stride <= DIRECT_ENTRIES / 2 {
        (
            (0..rows.blocks).into_par_iter().flat_map_iter(|i| rows.block(i).into_iter().map(|row| lane_values(&row, &bits))).collect(),
            stride,
            0,
        )
    } else {
        // Reduce the initial field table before materializing it. Two folds
        // keep the largest workload inside the previous prover's memory bound.
        let bound = if rows.blocks * stride <= DIRECT_ENTRIES {
            1
        } else {
            2
        };
        let weights: Vec<_> = eq_table(&word_tau[bound..])
            .into_iter()
            .map(Mul::new)
            .collect();
        if bound == 1 {
            let (a, b) = (0..rows.blocks)
                .into_par_iter()
                .zip(&batch)
                .map(|(i, &e)| {
                    let block = rows.block(i);
                    let mut sums = [Wide::zero(); 2];
                    for (pair, w) in block.chunks(2).zip(&weights) {
                        let l = lane_values(&pair[0], &bits);
                        let h = pair
                            .get(1)
                            .map_or([zero(); 3], |row| lane_values(row, &bits));
                        let (p, q) = moments(l, h);
                        sums[0].madd(w, V::of(p));
                        sums[1].madd(w, V::of(q));
                    }
                    (e * sums[0].get(), e * sums[1].get())
                })
                .reduce(|| (zero(), zero()), add);
            point.push(g.round(tr, word_tau[0], a, &[b], 2)?);
        } else {
            let grid = (0..rows.blocks)
                .into_par_iter()
                .zip(&batch)
                .map(|(i, &e)| lane_grid(&rows.block(i), &bits, &weights).map(|v| v * e))
                .reduce(|| [zero(); 9], |a, b| std::array::from_fn(|i| a[i] + b[i]));
            for k in 0..bound {
                let (a, b) = small_round(&grid, &point, &word_tau[k + 1..bound]);
                point.push(g.round(tr, word_tau[k], a, &[b], 2)?);
            }
        }
        let tables: Vec<_> = eq_table(&point)
            .into_iter()
            .map(|e| ByteTables::new(&lane.iter().map(|&x| e * x).collect::<Vec<_>>()))
            .collect();
        let width = tables.len();
        let groups = stride.div_ceil(width);
        let len = groups * (rows.blocks);
        let mut data = Vec::<Sides>::with_capacity(len);
        data.spare_capacity_mut()[..len]
            .par_chunks_mut(groups)
            .enumerate()
            .for_each(|(i, out)| {
                let block = rows.block(i);
                for (dst, lanes) in out.iter_mut().zip(block.chunks(width)) {
                    let mut value = [zero(); 3];
                    for (row, table) in lanes.iter().zip(&tables) {
                        let v = lane_values(row, table);
                        for (x, y) in value.iter_mut().zip(v) {
                            *x += y;
                        }
                    }
                    dst.write(value);
                }
            });
        // SAFETY: every block wrote exactly ceil(stride / width) entries.
        unsafe { data.set_len(len) };
        (data, groups, bound)
    };
    let data = bind_axis(
        tr,
        &mut g,
        &mut point,
        &word_tau[bound..],
        &batch,
        data,
        groups,
    )?;
    let data = if packing.copies == 1 {
        data
    } else {
        let mut padded = vec![[zero(); 3]; packing.block_index(data.len() - 1) + 1];
        for (i, v) in data.into_iter().enumerate() {
            padded[packing.block_index(i)] = v;
        }
        padded
    };
    let count = data.len();
    let data = bind_axis(
        tr,
        &mut g,
        &mut point,
        &tau[LOCAL_BITS - SKIP..],
        &[one()],
        data,
        count,
    )?;
    drop(phase);
    let v = data[0];
    if g.claim != g.pi * (v[0] * v[1] + v[2]) {
        return Err(Error::Witness("Keccak outer sumcheck"));
    }
    tr.send(&v);
    Ok((
        RowWeights {
            lane,
            suffix: point,
        },
        v,
    ))
}

pub(super) fn verify(tr: &mut impl VerifierTr, hash_bits: usize) -> Result<(RowWeights, Sides)> {
    let n = LOCAL_BITS + hash_bits;
    tr.check_grind(grind_bits(n as u64))?;
    let tau = equality_point(tr.challenges(n - SKIP - 7));
    let message = tr.recv(LANES)?;
    tr.check_grind(grind_bits(SKIP_GRIND_LOSS))?;
    let u = tr.challenge();
    let (suffix, claim) = verify_rounds(tr, skip_claim(&message, u), tau.len(), 3, 2)?;
    let v: Sides = tr.recv(3)?.try_into().expect("three elements");
    if claim != eq_eval(&tau, &suffix) * (v[0] * v[1] + v[2]) {
        return Err(Error::Reject("Keccak outer sumcheck"));
    }
    Ok((
        RowWeights {
            lane: skip_weights(u),
            suffix,
        },
        v,
    ))
}
