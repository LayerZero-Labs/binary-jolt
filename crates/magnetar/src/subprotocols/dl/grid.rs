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

/// The default grid depth: on the M4 at 2^24 the frontend's three broadcast stages take 400 ms at l = 3 against 514 ms
/// with round 0 from the guard-masked words and 432 ms at l = 4 (the select stage reads every case's word wherever its
/// guard is set in the block, so wider blocks read more).
const GRID_DEFAULT: usize = 3;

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
    let singletons: Vec<Vec<_>> = packs.iter().map(|pk| {
        let bits: usize = pk.parts.iter().map(|&(i, _)| sources[i].0.used).sum();
        (0..bits).map(|bit| pk.tables.sums(1 << bit)).collect()
    }).collect();
    let nv = slot_info.len() - ng;
    // Each source's guard (all its output slots share it; None for a linear part).
    let source_guard: Vec<Option<usize>> = sources.iter().map(|(_, outs)| slot_info[outs[0].0].1).collect();
    // The value slots' values at the cycles of one block (slot-major, 2^l per slot). A source whose guard is 0 on
    // the whole block adds to no grid point (every grid value of its guard is a XOR of zeros), so it is not read.
    let block_values = |ch: &Chunk, u0: usize, vals: &mut [K]| {
        vals.iter_mut().for_each(|v| *v = zero());
        for (pk, singletons) in packs.iter().zip(&singletons) {
            let active = |i: usize| source_guard[i].is_none_or(|g| (ch.guards[g] >> u0) & bmask != 0);
            if !pk.parts.iter().any(|&(i, _)| active(i)) {
                continue;
            }
            for b0 in (0..bw).step_by(8) {
                let n = (bw - b0).min(8);
                let t = u0 + b0;
                let mut words = [0; 8];
                if pk.parts.len() == 1 && sources[pk.parts[0].0].0.used == 64 {
                    // A full-width source fills its lane and pack at offset zero.
                    let lane = sources[pk.parts[0].0].0.lane;
                    words[..n].copy_from_slice(&ch.lanes[lane][t..t + n]);
                } else {
                    for &(i, offset) in &pk.parts {
                        if active(i) {
                            for (k, word) in words[..n].iter_mut().enumerate() {
                                *word |= ch.word(sources[i].0, t + k) << offset;
                            }
                        }
                    }
                }
                if words == [0; 8] {
                    continue;
                }
                // A repeated one-hot word selects one weight per output.
                let first = words[0];
                if first.is_power_of_two() && words[1..n].iter().all(|&w| w == first) {
                    for (&s, &weight) in pk.outs.iter().zip(&singletons[first.trailing_zeros() as usize]) {
                        for x in &mut vals[(s - ng) * bw + b0..][..n] {
                            *x += weight;
                        }
                    }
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
            let mut constant = vec![Wide::zero(); np];
            let mut ws = vec![Mul::new(zero()); np];
            for c in 0..chunks {
                ch.load_grid(layout, planes, h * chunks + c);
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
                        let pattern = g.map_or(bmask, |g| (ch.guards[g] >> (blk << l)) & bmask);
                        if pattern == 0 {
                            continue;
                        }
                        // Constant factors give the same value at every Boolean point and zero
                        // at any infinity digit. Weight this block once for all Boolean points.
                        if pattern == bmask && v.iter().all(|&x| x == v[0]) {
                            if v[0] != zero() {
                                constant[p].madd(&ws[p], V::of(v[0]));
                            }
                            continue;
                        }
                        let sums = match g {
                            Some(_) => buckets.get(((j as u64) << 32) | pattern),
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
                let fixed = constant[p].reduced();
                for (b, &i) in grid.binary.iter().enumerate() {
                    acc[p * size + i] = acc[p * size + i].add3(lin[p * bw + b].reduced(), fixed);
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
        ch.load_grid(layout, planes, tail.end - 1);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subprotocols::spartan::kernels::Grid;

    #[test]
    fn sparse_grid_matches_dense_extension() {
        const N: usize = 8;
        let word = |t: usize| match (t / 32) % 4 {
            0 => 0,
            1 => 1u64 << 61,
            2 => 1,
            _ => (t as u64 + 3).wrapping_pow(13),
        };
        let small = |t: usize| ((t / 16 + t / 32) & 7) as u64;
        let guard = |t: usize| match (t / 32) % 3 {
            0 => true,
            1 => false,
            _ => t % 7 > 2,
        };
        let mut columns = vec![0; 68 * (1 << N) / 64];
        for t in 0..1 << N {
            let chunk = &mut columns[t / 64 * 68..][..68];
            for (j, col) in chunk[..64].iter_mut().enumerate() {
                *col |= (word(t) >> j & 1) << (t % 64);
            }
            for j in 0..3 {
                chunk[64 + j] |= (small(t) >> j & 1) << (t % 64);
            }
            chunk[67] |= u64::from(guard(t)) << (t % 64);
        }
        let planes = Planes::dense(68, (1 << N) / 64, columns);
        let mut layout = Layout::default();
        layout.guards.push(vec![67]);
        let wide = layout.place(&(0..64).map(|j| vec![j]).collect::<Vec<_>>());
        let narrow = layout.place(&[vec![64], vec![65], vec![66]]);
        let weights: Vec<_> = (0..64u128).map(|j| K::from_raw((j + 13).pow(11))).collect();
        let small_weights = [K::from_raw(5), K::from_raw(7), K::from_raw(11)];
        let sources: Vec<Source> = vec![
            (wide, vec![(1, &weights)]),
            (narrow, vec![(1, &small_weights)]),
            (narrow, vec![(2, &small_weights)]),
        ];
        let info = [(usize::MAX, None), (0, Some(0)), (0, None)];
        let point: Vec<_> = (0..N).map(|k| K::from_raw((k as u128 + 3).pow(9))).collect();
        let sum = |v: u64, ws: &[K]| ws.iter().enumerate().filter(|(i, _)| v >> i & 1 != 0).fold(zero(), |s, (_, &w)| s + w);
        for l in 2..=5 {
            let grid = Grid::new(l);
            let got = grid_moments(&planes, &layout, &sources, &info, 1, std::slice::from_ref(&point), &grid, &(0..0));
            let mut expected = vec![zero(); grid.points()];
            let bw = 1 << l;
            for (block, eq) in eq_table(&point[l..]).into_iter().enumerate() {
                for (i, dst) in expected.iter_mut().enumerate() {
                    let mut bits = 0;
                    let mut free = 0;
                    let mut digits = i;
                    for k in 0..l {
                        match digits % 3 {
                            1 => bits |= 1 << k,
                            2 => free |= 1 << k,
                            _ => {}
                        }
                        digits /= 3;
                    }
                    let (mut g, mut w, mut v) = (false, 0, 0);
                    for b in (0..bw).filter(|b| b & !free == bits) {
                        let t = block * bw + b;
                        g ^= guard(t);
                        w ^= word(t);
                        v ^= small(t);
                    }
                    let linear = sum(v, &small_weights);
                    let guarded = if g { sum(w, &weights) + linear } else { zero() };
                    *dst += eq * (guarded + if free == 0 { linear } else { zero() });
                }
            }
            assert_eq!(got, expected);
        }
    }
}
