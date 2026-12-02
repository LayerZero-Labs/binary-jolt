//! Padding-aware passes: a trace's halted tail is one constant row, which tables leave unstored ([`Hole`]) and
//! passes weigh by its eq mass ([`hole_mass`]) instead of reading it.

use jolt_algebra::F128;
use rayon::prelude::*;

/// sum_{h in blocks} e[h]: with e the high half of a split eq table, the eq mass of those blocks
/// (the low half sums to 1), i.e. the weight of a constant tail that fills them (padding-aware
/// passes, `Planes::tail_chunks`). The blocks must be blocks of `e` (a block size that does not
/// match the table's split would otherwise lose a term).
pub fn hole_mass(e: &[F128], blocks: std::ops::Range<usize>) -> F128 {
    assert!(blocks.start <= blocks.end && blocks.end <= e.len(), "hole blocks {blocks:?} of {} eq weights", e.len());
    e[blocks].iter().fold(F128::from_raw(0), |a, &x| a + x)
}

/// The blocks of `per_block` units (of `blocks`) that hold only units of `tail`: a pass reads the
/// others and weighs the tail by these blocks' eq mass ([`hole_mass`]). Empty when the tail fills no
/// whole block.
pub fn hole_blocks(blocks: usize, per_block: usize, tail: &std::ops::Range<usize>) -> std::ops::Range<usize> {
    let a = tail.start.div_ceil(per_block).min(blocks);
    let b = (tail.end / per_block).min(blocks).max(a);
    a..b
}

/// The unstored positions of a padding-aware table: a range of positions that all hold the
/// table's tail row. A pass skips the blocks inside the hole (they add the tail row times their eq
/// mass, [`hole_mass`]); before it reads any other position of the hole, the table stores the tail
/// row there ([`Hole::keep`]). A fold of two hole positions is the tail row, so the new hole of a
/// fold is the image of the blocks it skipped. Each table keeps its own storage; this holds the
/// bookkeeping.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Hole(std::ops::Range<usize>);

impl Hole {
    /// The hole `positions` (every position stored when empty).
    pub fn new(positions: std::ops::Range<usize>) -> Self {
        Hole(positions)
    }

    pub fn range(&self) -> std::ops::Range<usize> {
        self.0.clone()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Keep only the hole's part inside `keep` (the positions a pass is about to skip); returns the
    /// positions that leave the hole, where the caller stores the tail row before the pass reads
    /// them.
    #[must_use]
    pub fn keep(&mut self, keep: std::ops::Range<usize>) -> [std::ops::Range<usize>; 2] {
        let (hl, hh) = (self.0.start, self.0.end);
        let (kl, kh) = (keep.start.max(hl), keep.end.min(hh));
        let (kl, kh) = if kl < kh { (kl, kh) } else { (hl, hl) };
        self.0 = kl..kh;
        [hl..kl, kh..hh]
    }

    /// The blocks of `per_block` positions (of `blocks`) inside the hole, which a pass skips: keeps
    /// only them in the hole and returns them with the positions that leave it ([`Hole::keep`]).
    #[must_use]
    pub fn skip_blocks(&mut self, blocks: usize, per_block: usize) -> (std::ops::Range<usize>, [std::ops::Range<usize>; 2]) {
        let hb = hole_blocks(blocks, per_block, &self.0);
        let fill = self.keep(per_block * hb.start..per_block * hb.end);
        (hb, fill)
    }
}

/// The start of the run of positions in [0, len) where `inside` holds that ends at len - 1 (len
/// when it does not hold there): a padding-aware data check on a halted tail. Found from the end in
/// parallel blocks whose size doubles, so the work is at most about twice the run plus one block
/// and the passes are logarithmic in it (a fixed block size made a long run, such as a mostly-zero
/// region, cost one parallel pass per block).
pub fn run_start(len: usize, inside: impl Fn(usize) -> bool + Sync) -> usize {
    if len == 0 || !inside(len - 1) {
        return len;
    }
    let (mut end, mut block) = (len - 1, 1usize << 14);
    while end > 0 {
        let start = end.saturating_sub(block);
        if let Some(i) = (start..end).into_par_iter().with_min_len(1 << 12).filter(|&i| !inside(i)).max() {
            return i + 1;
        }
        end = start;
        block *= 2;
    }
    0
}

/// The blocks outside `hole`, ascending.
pub fn outside(blocks: usize, hole: &std::ops::Range<usize>) -> impl Iterator<Item = usize> + Clone {
    (0..hole.start).chain(hole.end.max(hole.start)..blocks)
}
