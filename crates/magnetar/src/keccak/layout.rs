//! Geometry of a batch of committed Keccak states.
use crate::field::eq::eq_table;
use crate::protocol::K;

#[derive(Clone, Copy)]
pub(super) struct Packing {
    pub copies: usize,
    pub copy_bits: usize,
    pub tiles_log: usize,
    pub tile_words: usize,
    pub used_words: usize,
}

impl Packing {
    pub fn batch_bits(self) -> usize {
        self.copy_bits + self.tiles_log
    }
    /// Index of a real block on the outer Boolean hypercube. Each tile has
    /// 2^copy_bits positions, including its implicit zero rows.
    pub fn block_index(self, i: usize) -> usize {
        ((i / self.copies) << self.copy_bits) + i % self.copies
    }
    pub fn block_weights(self, point: &[K], count: usize) -> Vec<K> {
        let weights = eq_table(point);
        if self.copies == 1 {
            return weights;
        }
        (0..count).map(|i| weights[self.block_index(i)]).collect()
    }
}
