use super::Packing;
use crate::{field::eq::eq_table, protocol::*, zkvm::witness::transpose64};
use rayon::prelude::*;
pub(super) fn fold_blocks(witness: &[u128], point: &[K], packing: Packing) -> Vec<K> {
    use crate::field::bit_sums::BitSums;
    const TILE: usize = 16;
    let split = point.len().min(6);
    let low = BitSums::new(&eq_table(&point[..split]));
    let high = eq_table(&point[split..]);
    let group = 1 << split;
    let mut z = vec![zero(); packing.tile_words * 64];
    let used = packing.used_words * packing.copies;
    // Read consecutive lane words from each state before moving to the next
    // state. One transpose feeds eight calls to the packed bit-sum kernel.
    z[..used * 64]
        .par_chunks_mut(TILE * 64)
        .enumerate()
        .for_each(|(tile, out)| {
            let width = out.len() / 64;
            let mut lanes = [[0u64; 64]; TILE];
            for (g, &e) in high.iter().enumerate() {
                for j in 0..group {
                    let start = (g * group + j) * (packing.tile_words / 2) + tile * (TILE / 2);
                    for (i, lane) in lanes[..width].iter_mut().enumerate() {
                        lane[j] = (witness[start + i / 2] >> (64 * (i % 2))) as u64;
                    }
                }
                for (dest, lane) in out.chunks_exact_mut(64).zip(&mut lanes) {
                    transpose64(lane);
                    for (dst, words) in dest.chunks_exact_mut(8).zip(lane.chunks_exact(8)) {
                        for (v, x) in dst
                            .iter_mut()
                            .zip(low.sums_at(0, words.try_into().unwrap()))
                        {
                            *v += e * x;
                        }
                    }
                }
            }
        });
    z
}
