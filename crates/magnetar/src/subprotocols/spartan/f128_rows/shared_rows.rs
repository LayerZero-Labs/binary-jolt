//! Witness passes for the joint binary and packed row sumcheck.
use super::*;
use crate::field::simd::V;
use crate::subprotocols::spartan::kernels;
pub(in crate::subprotocols::spartan) fn cycle_cache_fill<'a>(
    c: &'a Circuit,
    rows: &'a F128Rows,
    planes: &'a Planes,
    weights: &'a [K],
    lambda: K,
) -> impl Fn(usize, &mut [u128]) + Sync + 'a {
    let tabs = ByteTables::new(&weights[..c.f2.len()]);
    let mixed: Vec<_> = weights[..c.f2.len()].iter().map(|&w| lambda * w).collect();
    let mixed = ByteTables::new(&mixed);
    assert!(rows.rows() <= 32);
    let mut cols = rows.columns();
    cols.extend(c.f2.iter().flat_map(|r| r[..2].iter().flatten().copied()));
    let plan = planes.plan(&cols);
    move |mut pos, mut dst| {
        assert_eq!(pos % 4, 0);
        assert_eq!(dst.len() % 17, 0);
        let mut buf = planes.buf();
        let mut words = vec![[0; 64]; rows.slots.len()];
        while !dst.is_empty() {
            let cw = planes.chunk_plan(pos / 64, plan.as_ref(), &mut buf);
            let mut gu = [0; 64];
            rows.chunk(cw, &mut words, &mut gu);
            let bits = [0, 1].map(|side| {
                let mut w = [0; kernels::MAX_ROWS];
                kernels::row_words(&c.f2, side, cw, &mut w);
                kernels::row_vectors(&w, c.f2.len())
            });
            let offset = pos % 64;
            let len = (dst.len() / 17 * 4).min(64 - offset);
            let (part, rest) = dst.split_at_mut(17 * (len / 4));
            for (group, raw) in part.chunks_exact_mut(17).enumerate() {
                let mut guard_word = 0u128;
                for (j, out) in raw[..16].chunks_exact_mut(4).enumerate() {
                    let t = offset + 4 * group + j;
                    guard_word |= (gu[t] as u128) << (32 * j);
                    let mut pb = WordAcc::default();
                    let mut pc = WordAcc::default();
                    for (lane, &w) in rows.b.iter().zip(weights) {
                        let v = lane.get(&words, t);
                        if v != 0 {
                            pb.fmadd_word(w, v);
                        }
                    }
                    for &(i, lane) in &rows.c {
                        let v = lane.get(&words, t);
                        if v != 0 {
                            pc.fmadd_word(weights[i], v);
                        }
                    }
                    let [a, b] = [bits[0][t], bits[1][t]];
                    // Honest binary rows satisfy C_i = A_i & B_i at Boolean cycles.
                    let binary_c = [a[0] & b[0], a[1] & b[1]];
                    out.copy_from_slice(&[
                        tabs.sum_bits(&a).to_raw(),
                        mixed.sum_bits(&b).to_raw(),
                        pb.reduce().to_raw(),
                        (pc.reduce() + mixed.sum_bits(&binary_c)).to_raw(),
                    ]);
                }
                raw[16] = guard_word;
            }
            pos += len;
            dst = rest;
        }
    }
}

/// A ternary grid for one tile of consecutive binary rows. Padding rows are zero.
struct TileGrid {
    live: usize,
    steps: Vec<(usize, usize, usize)>,
    aliases: Vec<(usize, usize)>,
}

impl TileGrid {
    fn new(grid: &kernels::Grid, live: usize) -> Self {
        let mut source = vec![None; grid.points()];
        for &i in &grid.binary[..live] {
            source[i] = Some(i);
        }
        let mut steps = Vec::new();
        let mut aliases = Vec::new();
        for &(dst, lo, hi) in &grid.steps {
            source[dst] = match (source[lo], source[hi]) {
                (Some(a), Some(b)) => {
                    steps.push((dst, a, b));
                    Some(dst)
                }
                (Some(i), None) | (None, Some(i)) => {
                    // At infinity the operand is the XOR of its endpoints.
                    // One zero endpoint leaves the other endpoint's product.
                    aliases.push((dst, i));
                    Some(i)
                }
                (None, None) => None,
            };
        }
        Self {
            live,
            steps,
            aliases,
        }
    }
}

// Accumulate the bit-sliced binary interpolation grid and the packed moments
// while the same 64-cycle block of witness columns is in cache.
pub(in crate::subprotocols::spartan) fn row_moments(
    c: &Circuit,
    packed: &F128Rows,
    planes: &Planes,
    tu: &[K],
    grid: &kernels::Grid,
    local: usize,
    tail: &Range<usize>,
) -> (Vec<K>, Vec<Vec<K>>, Vec<K>) {
    let mut cols = packed.columns();
    cols.extend(c.f2.iter().flat_map(|r| r[..2].iter().flatten().copied()));
    let plan = planes.plan(&cols);
    let little = kernels::Grid::new(local);
    let width = 1 << local;
    let tiles = c.f2.len().div_ceil(width);
    let size = little.points();
    let tile_grids: Vec<_> = c
        .f2
        .chunks(width)
        .map(|rows| TileGrid::new(&little, rows.len()))
        .collect();
    let split = tu.len().min(12);
    let lo = eq_table(&tu[..split]);
    let hi = eq_table_par(&tu[split..]);
    let tabs = ByteTables::new(&eq_table(&tu[..6]));
    let chunk_weights = eq_table(&tu[6..split]);
    let per = chunk_weights.len();
    let hole = hole_blocks(hi.len(), per, tail);
    let rows = packed.rows();
    let block = |start: usize, len: usize, eh: K, constant: bool| {
        let mut buf = planes.buf();
        let mut words = vec![[0; 64]; packed.slots.len()];
        let mut buckets = Buckets::new(rows);
        let mut acc = vec![Wide::zero(); tiles * size];
        let mut a = vec![0u64; size];
        let mut b = vec![0u64; size];
        for i in 0..len {
            let cw = planes.chunk_plan(start + i, plan.as_ref(), &mut buf);
            let mut guards = [0; 64];
            packed.chunk(cw, &mut words, &mut guards);
            for t in 0..if constant { 1 } else { 64 } {
                if guards[t] == 0 {
                    continue;
                }
                let e = if constant { one() } else { lo[i * 64 + t] };
                for (dst, lane) in buckets.get(guards[t]).iter_mut().zip(&packed.b) {
                    let word = lane.get(&words, t);
                    if word != 0 {
                        dst.fmadd_word(e, word);
                    }
                }
            }
            let mut aw = [0u64; kernels::MAX_ROWS];
            let mut bw = [0u64; kernels::MAX_ROWS];
            kernels::row_words(&c.f2, 0, cw, &mut aw);
            kernels::row_words(&c.f2, 1, cw, &mut bw);
            let ew = Mul::new(if constant { one() } else { chunk_weights[i] });
            for (tile, part) in acc.chunks_mut(size).enumerate() {
                let tile_grid = &tile_grids[tile];
                for (j, &idx) in little.binary[..tile_grid.live].iter().enumerate() {
                    a[idx] = aw[tile * width + j];
                    b[idx] = bw[tile * width + j];
                    let xy = a[idx] & b[idx];
                    if xy != 0 {
                        part[idx].madd(&ew, V::of(tabs.sum_bits(&[xy])));
                    }
                }
                for &(d, x, y) in &tile_grid.steps {
                    a[d] = a[x] ^ a[y];
                    b[d] = b[x] ^ b[y];
                    let xy = a[d] & b[d];
                    if xy != 0 {
                        part[d].madd(&ew, V::of(tabs.sum_bits(&[xy])));
                    }
                }
            }
        }
        let mut sums = vec![zero(); rows * rows + tiles * size];
        for (s, &g) in buckets.patterns.iter().enumerate() {
            let v: Vec<_> = buckets.acc[s * rows..(s + 1) * rows]
                .iter()
                .map(|&a| eh * a.reduce())
                .collect();
            for i in (0..rows).filter(|&i| g >> i & 1 != 0) {
                for (dst, &x) in sums[i * rows..(i + 1) * rows].iter_mut().zip(&v) {
                    *dst += x;
                }
            }
        }
        for (dst, a) in sums[rows * rows..].iter_mut().zip(acc) {
            *dst = eh * a.get();
        }
        sums
    };
    let add = |mut a: Vec<K>, b: Vec<K>| {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
        a
    };
    let mut sums = hi
        .par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        .map(|(h, &eh)| block(h * per, per, eh, false))
        .reduce(|| vec![zero(); rows * rows + tiles * size], add);
    if !hole.is_empty() {
        sums = add(sums, block(tail.start, 1, hole_mass(&hi, hole), true));
    }
    let mut q = vec![zero(); grid.points()];
    for (t, v) in sums[rows * rows..].chunks(size).enumerate() {
        let base = grid.binary[t * width];
        let values = &mut q[base..base + size];
        values.copy_from_slice(v);
        for &(dst, src) in &tile_grids[t].aliases {
            values[dst] = values[src];
        }
    }
    let m = sums[..rows * rows]
        .chunks(rows)
        .map(|r| r.to_vec())
        .collect();
    // For honest packed rows the C moments are the diagonal of M.
    let l = (0..rows).map(|i| sums[i * rows + i]).collect();
    (q, m, l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_tiles_preserve_all_grid_products() {
        let grid = kernels::Grid::new(5);
        for live in 1..=grid.binary.len() {
            let tile = TileGrid::new(&grid, live);
            // Each set bit identifies one independent row. The operand at an
            // infinity coordinate is the XOR of its two endpoint masks.
            let mut dense = vec![0u32; grid.points()];
            for (row, &index) in grid.binary[..live].iter().enumerate() {
                dense[index] = 1 << row;
            }
            let mut pruned = dense.clone();
            for &(dst, a, b) in &grid.steps {
                dense[dst] = dense[a] ^ dense[b];
            }
            for &(dst, a, b) in &tile.steps {
                pruned[dst] = pruned[a] ^ pruned[b];
            }
            for &(dst, src) in &tile.aliases {
                pruned[dst] = pruned[src];
            }
            assert_eq!(pruned, dense, "live rows: {live}");
        }
    }
}
