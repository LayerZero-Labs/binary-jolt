//! First broadcast rounds from one pass over the low-variable grid.

use super::{batch_depth, Chunk, Layout, Pack, Source, G_ROUND};
use crate::field::eq::eq_table;
use crate::protocol::*;
use crate::field::simd::{Mul, Wide, V};
use crate::zkvm::witness::Planes;
use rayon::prelude::*;

/// The grid pass's byte tables up to this size beat nibble tables (measured on the M4 at 2^22: the DL select stage's
/// 512 KiB of byte tables against 64 KiB of nibbles, 33 against 41 ms).
const GRID_BYTE_TABLES_MAX: usize = 1 << 20;

/// The deepest small-value grid of a broadcast stage (3^l moments per point; the guard patterns of a block are u32 keys).
const GRID_MAX: usize = 5;

/// The default grid depth, the deepest. Each extra level binds one more challenge before the storing pass: the stored
/// tables hold 2^(n-l) positions, so the storing pass writes less and every batch round after it is shorter. Beside the
/// M Router (DL-B, [`super::prove_broadcast_joint`]) the grid's rounds 1 ..= l - 1 also cost nothing: in the lockstep
/// the stage waits there for the Router's folds of its 64-cycle blocks. On a 16-core desktop, l = 5 against l = 3
/// shortened DL-B and DL-C most on the largest traces (2^26 cycles) and changed nothing measurable on the smallest
/// (2^17 to 2^19). (An earlier M4 measurement at 2^24 had the three broadcast stages at 400 ms with l = 3 against
/// 432 ms with l = 4.)
const GRID_DEFAULT: usize = GRID_MAX;

/// The low cycle variables whose rounds come from one small-value grid pass ([`grid_rounds`]), or `None` for round 0
/// from the guard-masked words. [`GRID_DEFAULT`], or MAGNETAR_DL_GRID=l (0: off; clamped to 2 ..= 5). The tables are then stored after l - 1 more challenges, at least [`batch_depth`]'s. The proof
/// bytes are the same either way.
pub(super) fn grid_depth(n: usize, width: usize) -> Option<usize> {
    static ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let l = *ENV.get_or_init(|| std::env::var("MAGNETAR_DL_GRID").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(GRID_DEFAULT));
    if l == 0 || n < 8 {
        return None;
    }
    let l = l.clamp(2, GRID_MAX).max((batch_depth(width, n - 1) + 1).min(GRID_MAX));
    (n > l + 1).then_some(l)
}

/// Guard pattern -> 2^l unreduced sums (open addressing; key 0 is empty, and a key's pattern is never 0).
struct PatternSums {
    width: usize,
    keys: Vec<u64>,
    slots: Vec<u32>,
    patterns: Vec<u64>,
    sums: Vec<Wide>,
}

impl PatternSums {
    fn new(width: usize) -> Self {
        PatternSums { width, keys: vec![0; 64], slots: vec![0; 64], patterns: Vec::new(), sums: Vec::new() }
    }

    #[inline]
    fn hash(p: u64, mask: usize) -> usize {
        (p.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & mask
    }

    #[inline]
    fn get(&mut self, p: u64) -> &mut [Wide] {
        let mask = self.keys.len() - 1;
        let mut i = Self::hash(p, mask);
        loop {
            if self.keys[i] == p {
                let s = self.slots[i] as usize * self.width;
                return &mut self.sums[s..s + self.width];
            }
            if self.keys[i] == 0 {
                if 2 * (self.patterns.len() + 1) > self.keys.len() {
                    self.grow();
                    return self.get(p);
                }
                self.keys[i] = p;
                self.slots[i] = self.patterns.len() as u32;
                self.patterns.push(p);
                self.sums.resize(self.sums.len() + self.width, Wide::zero());
                let s = self.sums.len() - self.width;
                return &mut self.sums[s..];
            }
            i = (i + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let size = 2 * self.keys.len();
        self.keys = vec![0; size];
        self.slots = vec![0; size];
        for (s, &p) in self.patterns.iter().enumerate() {
            let mut i = Self::hash(p, size - 1);
            while self.keys[i] != 0 {
                i = (i + 1) & (size - 1);
            }
            self.keys[i] = p;
            self.slots[i] = s as u32;
        }
    }
}

/// Small-value grid moments of a broadcast stage over the low l cycle variables: for every point p and grid point
/// w in {0,1,inf}^l (base 3, digit k for variable k, 2 = inf),
///   M_p(w) = sum_beta eq(r_p[l..], beta) [ sum_g G_g(w, beta) L_{p,g}(w, beta) + [w Boolean] O_p(w, beta) ],
/// beta indexing blocks of 2^l cycles. Over F2 the extension of a bit column to the grid is bit valued (the inf
/// value is a XOR), and L_{p,g}, O_p are F2-linear in the source bits, so L_{p,g}(w) is the XOR (field sum) of its
/// values at the cycles w covers. G_g on the whole grid is a function of the block's 2^l guard bits only: per task,
/// blocks are summed per (value slot, guard pattern) with their eq weight (2^l unreduced products per block and
/// slot), and the grid is expanded once per distinct pattern. O_p has no inf coordinate (it is linear), so it adds
/// to the Boolean points only. Padding-aware: the tasks inside the tail chunks are the tail row, whose blocks add
/// its value times their eq mass at each Boolean point and nothing elsewhere (a XOR of equal cycles is 0).
#[allow(clippy::too_many_arguments)]
fn grid_moments(
    planes: &Planes,
    layout: &Layout,
    sources: &[Source],
    slot_info: &[(usize, Option<usize>)],
    ng: usize,
    points: &[Vec<K>],
    grid: &crate::subprotocols::spartan::kernels::Grid,
    tail: &std::ops::Range<usize>,
) -> Vec<K> {
    let (np, l, size) = (points.len(), grid.l, grid.points());
    let bw = 1usize << l;
    let n = points[0].len();
    let task = n.min(crate::subprotocols::spartan::kernels::TASK_BITS);
    let lo: Vec<Vec<K>> = points.iter().map(|r| eq_table(&r[l..task])).collect();
    let hi: Vec<Vec<K>> = points.iter().map(|r| crate::field::eq::eq_table_par(&r[task..])).collect();
    let chunks = 1usize << (task - 6);
    let per_chunk = 64 >> l;
    let bmask = (1u64 << bw) - 1;
    let hole = crate::subprotocols::sumcheck::tail::hole_blocks(hi[0].len(), chunks, tail);
    let items: Vec<_> = sources.iter().map(|(sl, outs)| (sl.used, outs.clone())).collect();
    // Byte tables up to GRID_BYTE_TABLES_MAX: this loop reads one table set per source and cycle, and bytes (half
    // the lookups of nibbles) win there past `Pack::build`'s limit.
    let packs = Pack::build_with(&items, false);
    let packs = if packs.iter().map(|p| p.tables.bytes()).sum::<usize>() > GRID_BYTE_TABLES_MAX { Pack::build_with(&items, true) } else { packs };
    let nv = slot_info.len() - ng;
    // Each source's guard (all its output slots share it; None for a linear part).
    let source_guard: Vec<Option<usize>> = sources.iter().map(|(_, outs)| slot_info[outs[0].0].1).collect();
    // The value slots' values at the cycles of one block (slot-major, 2^l per slot). A source whose guard is 0 on
    // the whole block adds to no grid point (every grid value of its guard is a XOR of zeros), so it is not read.
    let block_values = |ch: &Chunk, u0: usize, vals: &mut [K]| {
        vals.iter_mut().for_each(|v| *v = zero());
        let live: u64 = source_guard.iter().enumerate().fold(0, |m, (i, g)| {
            let on = g.is_none_or(|g| (ch.guards[g] >> u0) & bmask != 0);
            m | (on as u64) << (i % 64)
        });
        let live = |i: usize| sources.len() > 64 || (live >> i) & 1 == 1;
        // Eight cycles per pass of the column sums.
        for pk in &packs {
            for b0 in (0..bw).step_by(8) {
                let n = (bw - b0).min(8);
                let words: [u64; 8] = std::array::from_fn(|k| if k < n { pk.word(|i| if live(i) { ch.word(sources[i].0, u0 + b0 + k) } else { 0 }) } else { 0 });
                if words == [0; 8] {
                    continue;
                }
                let v = pk.tables.sums8(&words);
                for (cc, &s) in pk.outs.iter().enumerate() {
                    for (x, &y) in vals[(s - ng) * bw + b0..][..n].iter_mut().zip(&v[cc]) {
                        *x += y;
                    }
                }
            }
        }
    };
    let blocks: Vec<usize> = crate::subprotocols::sumcheck::tail::outside(hi[0].len(), &hole).collect();
    let mut moments = blocks
        .into_par_iter()
        .map(|h| {
            let mut ch = Chunk::new(layout);
            let mut vals = vec![zero(); nv * 64];
            let mut buckets = PatternSums::new(bw);
            let mut lin = vec![Wide::zero(); np * bw];
            let mut ws = vec![Mul::new(zero()); np];
            for c in 0..chunks {
                ch.load(layout, planes, h * chunks + c);
                for blk in 0..per_chunk {
                    block_values(&ch, blk << l, &mut vals[blk * nv * bw..(blk + 1) * nv * bw]);
                }
                for blk in 0..per_chunk {
                    let vals = &vals[blk * nv * bw..(blk + 1) * nv * bw];
                    for (w, lo) in ws.iter_mut().zip(&lo) {
                        *w = Mul::new(lo[c * per_chunk + blk]);
                    }
                    for (j, &(p, g)) in slot_info[ng..].iter().enumerate() {
                        let v = &vals[j * bw..(j + 1) * bw];
                        let sums = match g {
                            Some(g) => {
                                // Every grid value of G_g is a XOR of the block's guard bits.
                                let pattern = (ch.guards[g] >> (blk << l)) & bmask;
                                if pattern == 0 {
                                    continue;
                                }
                                buckets.get(((j as u64) << 32) | pattern)
                            }
                            None => &mut lin[p * bw..(p + 1) * bw],
                        };
                        for (s, &x) in sums.iter_mut().zip(v) {
                            if x != zero() {
                                s.madd(&ws[p], V::of(x));
                            }
                        }
                    }
                }
            }
            // One grid expansion per distinct (slot, pattern), on reduced values.
            let mut acc = vec![V::zero(); np * size];
            let (mut pv, mut gb) = (vec![V::zero(); size], vec![0u8; size]);
            for (k, &key) in buckets.patterns.iter().enumerate() {
                let (j, pattern) = ((key >> 32) as usize, key & 0xFFFF_FFFF);
                let acc = &mut acc[slot_info[ng + j].0 * size..][..size];
                for (b, &i) in grid.binary.iter().enumerate() {
                    let x = buckets.sums[k * bw + b].reduced();
                    let bit = ((pattern >> b) & 1) as u8;
                    (pv[i], gb[i]) = (x, bit);
                    if bit == 1 {
                        acc[i] = acc[i].add(x);
                    }
                }
                for &(d, s0, s1) in &grid.steps {
                    let (x, bit) = (pv[s0].add(pv[s1]), gb[s0] ^ gb[s1]);
                    (pv[d], gb[d]) = (x, bit);
                    if bit == 1 {
                        acc[d] = acc[d].add(x);
                    }
                }
            }
            for p in 0..np {
                for (b, &i) in grid.binary.iter().enumerate() {
                    acc[p * size + i] = acc[p * size + i].add(lin[p * bw + b].reduced());
                }
            }
            (0..np * size).map(|i| hi[i / size][h] * acc[i].get()).collect::<Vec<K>>()
        })
        .reduce(
            || vec![zero(); np * size],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    if !hole.is_empty() {
        // The tail row's value per point: sum_g G_g L_{p,g} + O_p at a tail cycle.
        let mut ch = Chunk::new(layout);
        ch.load(layout, planes, tail.end - 1);
        let mut vals = vec![zero(); nv * bw];
        block_values(&ch, 0, &mut vals);
        let mut value = vec![zero(); np];
        for (j, &(p, g)) in slot_info[ng..].iter().enumerate() {
            if g.is_none_or(|g| ch.guard(g, 0) == 1) {
                value[p] += vals[j * bw];
            }
        }
        for p in 0..np {
            let v = crate::subprotocols::sumcheck::tail::hole_mass(&hi[p], hole.clone()) * value[p];
            for &i in &grid.binary {
                moments[p * size + i] += v;
            }
        }
    }
    moments
}

/// (q(0), q_inf) of round `round` < l of one point from its grid moments: the bound variables k < round weigh the
/// digits (0, 1, inf) by (1 + r_k, r_k, r_k + r_k^2) (a product of two multilinear factors at r_k), the free ones
/// k > round by eq (1 + tau_k, tau_k, 0); the round's own digit 0 gives q(0) and inf gives q_inf.
fn grid_message(moments: &[K], l: usize, round: usize, rs: &[K], tau: &[K]) -> (K, K) {
    let (mut q0, mut qi) = (zero(), zero());
    let weights: Vec<[K; 3]> = (0..l)
        .map(|k| match k.cmp(&round) {
            std::cmp::Ordering::Less => [one() + rs[k], rs[k], rs[k] + rs[k] * rs[k]],
            std::cmp::Ordering::Greater => [one() + tau[k], tau[k], zero()],
            std::cmp::Ordering::Equal => [one(); 3],
        })
        .collect();
    for (at, &m) in moments.iter().enumerate() {
        if m == zero() {
            continue;
        }
        let (mut term, mut x, mut own) = (m, at, 0);
        for (k, w) in weights.iter().enumerate() {
            let d = x % 3;
            x /= 3;
            if k == round {
                own = d;
            } else {
                term *= w[d];
            }
        }
        match own {
            0 => q0 += term,
            2 => qi += term,
            _ => {}
        }
    }
    (q0, qi)
}

/// Rounds 0 .. l of a broadcast stage from one small-value grid pass ([`grid_moments`]): the same round polynomials
/// as round 0 from the guard-masked words followed by the batch's rounds (exact field arithmetic), so the same proof
/// bytes. Returns the l challenges and every point's claim and eq prefix after them.
#[allow(clippy::too_many_arguments)]
pub(super) fn grid_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    planes: &Planes,
    layout: &Layout,
    sources: &[Source],
    slot_l: &[Vec<Option<usize>>],
    slot_o: &[Option<usize>],
    width: usize,
    points: &[Vec<K>],
    claim_p: &[K],
    l: usize,
    tail: &std::ops::Range<usize>,
) -> Result<(Vec<K>, Vec<K>, Vec<K>)> {
    let ng = slot_l[0].len();
    // Table slot -> (point, guard), None for a point's linear part.
    let mut slot_info = vec![(usize::MAX, None); width];
    for (p, gs) in slot_l.iter().enumerate() {
        for (g, s) in gs.iter().enumerate() {
            if let Some(s) = *s {
                slot_info[s] = (p, Some(g));
            }
        }
        if let Some(s) = slot_o[p] {
            slot_info[s] = (p, None);
        }
    }
    let grid = crate::subprotocols::spartan::kernels::Grid::new(l);
    let size = grid.points();
    let moments = grid_moments(planes, layout, sources, &slot_info, ng, points, &grid, tail);
    let (mut claims, mut pis) = (claim_p.to_vec(), vec![one(); points.len()]);
    let mut rs = Vec::with_capacity(l);
    for k in 0..l {
        let polys: Vec<Vec<K>> = points
            .iter()
            .enumerate()
            .map(|(p, r)| {
                let (q0, qi) = grid_message(&moments[p * size..(p + 1) * size], l, k, &rs, r);
                gruen_coeffs(claims[p], pis[p], r[k], q0, &[qi])
            })
            .collect::<Result<_>>()?;
        let mut total = [zero(); 4];
        for s in &polys {
            for (t, &c) in total.iter_mut().zip(s) {
                *t += c;
            }
        }
        let r = prove_round(tr, &total, G_ROUND);
        for (p, s) in polys.iter().enumerate() {
            claims[p] = poly_eval(s, r);
            pis[p] *= eq1(points[p][k], r);
        }
        rs.push(r);
    }
    Ok((rs, claims, pis))
}
