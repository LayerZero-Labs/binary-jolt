// SPDX-License-Identifier: MIT OR Apache-2.0
//! The pair table of design C (specs/binary-jolt/bitz.md M16): MUL/MULHU pairs on equal
//! operands, each proved by one unsigned product.
//!
//! **Slots.** 2^ℓ′ slots in two halves of 2^(ℓ′−1): slot j of the low half is the MUL of pair j and
//! slot j + 2^(ℓ′−1) its MULHU (the pair bit is the top row bit). Slot j points at its cycle τ′(j);
//! τ′ is the only committed data (P.T, 32 bits per slot). The Router reads x, y, w and k at τ′(j).
//!
//! **Honest pairing.** A MUL and a MULHU with the same (rv1, rv2) values are paired (greedily, in
//! cycle order: each operation takes the earliest unmatched partner of the other kind). The live
//! pairs are made even (the last one is dropped back to the single table), and the remaining rows
//! of each half are copies of pair 0. Their number is even, so every cycle keeps the coverage parity
//! of its one real slot. The single table holds every other M cycle.

use crate::exec::{Cycle, Trace};
use crate::mtable::{L_MIN, NO_TABLE};
use crate::rom::{MOp, Rom};
use crate::witness::{transpose64, Planes};
use rayon::prelude::*;

/// Fewest live pairs worth a pair table: below this, the table's fixed costs (its Router row point
/// over every cycle, its tree, BitZ at 2^(L_MIN+7) bits) exceed what it saves.
pub const MIN_PAIRS: usize = 64;

/// The pair table: τ′ of every slot, the number of live pairs and the table's coverage parity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairTable {
    /// log2 of the slots, [`NO_TABLE`] without a pair table.
    pub lp: usize,
    /// Live pairs (the rest of each half is copies of pair 0).
    pub m: usize,
    /// τ′(j) for every slot: the MULs of the pairs, then their MULHUs.
    pub tau: Vec<u32>,
    /// mcov of this table alone: parity of #{j : τ′(j) = t}, one bit per cycle.
    pub mcov: Vec<u64>,
}

/// The kind of an M cycle (`mtable::m_cycles`' predicate): MUL (0), MULHU (1) or another M operation (2), with
/// its operands; `None` for any other cycle.
fn kind(rom: &Rom, c: &Cycle) -> Option<(u8, u64, u64)> {
    if !c.normal() {
        return None;
    }
    let mop = rom.row(c.fetch as usize).mop;
    if mop == 0 {
        None
    } else if mop == 1 << MOp::Mul.mop_bit() {
        Some((0, c.rv1, c.rv2))
    } else if mop == 1 << MOp::Mulhu.mop_bit() {
        Some((1, c.rv1, c.rv2))
    } else {
        Some((2, c.rv1, c.rv2))
    }
}

/// An M operation: (cycle, kind, rv1, rv2), kind 0 for MUL, 1 for MULHU (2: another M operation).
type Op = (u32, u8, u64, u64);

/// Pairs (MUL cycle, MULHU cycle) and the unmatched operations of a matching.
type Matched = (Vec<(u32, u32)>, Vec<Op>);

/// Greedy matching of an ordered list of ops: each entry takes the earliest unmatched entry of the
/// other kind with the same operands. Returns the pairs (MUL, MULHU) and the unmatched entries in order.
fn match_ops(ops: &[Op]) -> Matched {
    // Group by operands (a sort, no hashing), in cycle order inside a group; then within each group the
    // greedy queue matching: an entry takes the oldest unmatched entry of the other kind, else waits.
    let mut idx: Vec<u32> = (0..ops.len() as u32).collect();
    idx.sort_unstable_by_key(|&i| {
        let o = &ops[i as usize];
        (o.2, o.3, o.0)
    });
    let mut pairs = Vec::new();
    let mut rest = Vec::new();
    let mut queue: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut g = 0;
    while g < idx.len() {
        let key = |i: u32| (ops[i as usize].2, ops[i as usize].3);
        let k0 = key(idx[g]);
        let e = g + idx[g..].iter().position(|&i| key(i) != k0).unwrap_or(idx.len() - g);
        queue.iter_mut().for_each(Vec::clear);
        let mut head = [0usize; 2];
        for &i in &idx[g..e] {
            let (t, k, ..) = ops[i as usize];
            let o = 1 - k as usize;
            if head[o] < queue[o].len() {
                let u = queue[o][head[o]];
                head[o] += 1;
                pairs.push(if k == 0 { (t, u) } else { (u, t) });
            } else {
                queue[k as usize].push(t);
            }
        }
        for (k, q) in queue.iter().enumerate() {
            rest.extend(q[head[k]..].iter().map(|&t| (t, k as u8, k0.0, k0.1)));
        }
        g = e;
    }
    rest.sort_unstable_by_key(|e| e.0);
    (pairs, rest)
}

/// The honest prover's (MUL cycle, MULHU cycle) pairs, ordered by the MUL's cycle, an even number of
/// them.
pub fn find_pairs(trace: &Trace, rom: &Rom) -> Vec<(u32, u32)> {
    Pairing::new(trace, rom).pairs
}

/// One pass over the trace: every M cycle and the honest pairs among them.
pub struct Pairing {
    /// [`find_pairs`].
    pub pairs: Vec<(u32, u32)>,
    /// Every M cycle, ascending (`mtable::m_cycles`).
    pub m_cycles: Vec<u32>,
}

impl Pairing {
    pub fn new(trace: &Trace, rom: &Rom) -> Self {
        let _s = crate::timing::span("m.pairs.find");
        // Per chunk of cycles in parallel (pairs are local in practice): its M cycles and its matching, the pairs
        // sorted by the MUL's cycle (so the chunks' pairs concatenate in order); then the leftovers in one pass.
        const CH: usize = 1 << 16;
        let parts: Vec<(Vec<u32>, Matched)> = trace
            .cycles
            .par_chunks(CH)
            .enumerate()
            .map(|(k, cy)| {
                let (mut m, mut ops) = (Vec::new(), Vec::new());
                for (i, c) in cy.iter().enumerate() {
                    if let Some((kd, a, b)) = kind(rom, c) {
                        let t = (k * CH + i) as u32;
                        m.push(t);
                        if kd < 2 {
                            ops.push((t, kd, a, b));
                        }
                    }
                }
                let (mut pairs, rest) = match_ops(&ops);
                pairs.sort_unstable();
                (m, (pairs, rest))
            })
            .collect();
        let m_cycles: Vec<u32> = parts.par_iter().flat_map_iter(|p| p.0.iter().copied()).collect();
        let mut pairs: Vec<(u32, u32)> = parts.par_iter().flat_map_iter(|p| p.1 .0.iter().copied()).collect();
        let rest: Vec<Op> = parts.iter().flat_map(|p| p.1 .1.iter().copied()).collect();
        let (mut cross, _) = match_ops(&rest);
        if !cross.is_empty() {
            cross.sort_unstable();
            pairs.extend(cross);
            pairs.par_sort_unstable();
        }
        if pairs.len() % 2 == 1 {
            pairs.pop();
        }
        Pairing { pairs, m_cycles }
    }

    /// The single table's cycles: every M cycle outside the live pairs of `table` (ascending).
    pub fn singles(&self, table: &PairTable, t_len: usize) -> Vec<u32> {
        let paired = table.paired(t_len);
        self.m_cycles.par_iter().copied().filter(|&t| (paired[t as usize / 64] >> (t % 64)) & 1 == 0).collect()
    }
}

/// The prover's ℓ′ for `pairs` live pairs among `count` M cycles: [`NO_TABLE`] when pairing does not
/// pay (fewer than [`MIN_PAIRS`] pairs, or pairs covering under half of the M cycles), else the least
/// ℓ′ >= L_MIN with 2^(ℓ′−1) >= pairs, if ℓ′ <= n.
pub fn choose_lp(n: usize, count: usize, pairs: usize) -> usize {
    if pairs < MIN_PAIRS || 4 * pairs < count {
        return NO_TABLE;
    }
    let lp = L_MIN.max(1 + pairs.next_power_of_two().trailing_zeros() as usize);
    if lp <= n {
        lp
    } else {
        NO_TABLE
    }
}

impl PairTable {
    /// No pair table, for T = 2^n cycles.
    pub fn none(t_len: usize) -> Self {
        PairTable { lp: NO_TABLE, m: 0, tau: Vec::new(), mcov: vec![0; t_len.div_ceil(64)] }
    }

    /// The honest pair table of `pairs` (an even number, at most 2^(lp−1)) with 2^lp slots.
    pub fn honest(pairs: &[(u32, u32)], lp: usize, t_len: usize) -> Self {
        if lp == NO_TABLE {
            return Self::none(t_len);
        }
        let half = 1usize << (lp - 1);
        let m = pairs.len();
        assert!(m >= 2 && m.is_multiple_of(2) && m <= half, "pair table: {m} pairs for {half} rows");
        let mut tau = vec![0u32; 2 * half];
        let (lo, hi) = tau.split_at_mut(half);
        lo.par_iter_mut().zip(hi.par_iter_mut()).enumerate().for_each(|(j, (a, b))| {
            let p = if j < m { pairs[j] } else { pairs[0] };
            (*a, *b) = p;
        });
        // Coverage parity: every paired cycle once (the copies of pair 0 come in an even number).
        let mut mcov = vec![0u64; t_len.div_ceil(64)];
        for &(a, b) in pairs {
            for t in [a, b] {
                mcov[t as usize / 64] ^= 1 << (t % 64);
            }
        }
        debug_assert_eq!(mcov, crate::mtable::mcov_of(&tau, t_len));
        PairTable { lp, m, tau, mcov }
    }

    /// The cycles of the live pairs as a bit set (the single table leaves them out).
    pub fn paired(&self, t_len: usize) -> Vec<u64> {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let half = if self.lp == NO_TABLE { 0 } else { 1usize << (self.lp - 1) };
        let bits: Vec<AtomicU64> = (0..t_len.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        (0..self.m).into_par_iter().with_min_len(1 << 12).for_each(|j| {
            for t in [self.tau[j], self.tau[half + j]] {
                bits[t as usize / 64].fetch_or(1 << (t % 64), Relaxed);
            }
        });
        bits.into_iter().map(AtomicU64::into_inner).collect()
    }

    /// The pair circuit's planes ([`crate::circuit::Circuit::pair_table`]): bit f of τ′(j) in column f.
    pub fn planes(&self) -> Planes {
        planes_of(&self.tau)
    }
}

/// The pair circuit's planes of any τ′ (2^ℓ′ >= 64 slots): bit f of τ′(j) in column f.
pub fn planes_of(tau: &[u32]) -> Planes {
    let words = tau.len() / 64;
    let mut chunk = vec![0u64; words * 32];
    chunk.par_chunks_mut(32).enumerate().for_each(|(w, out)| {
        let mut m = [0u64; 64];
        for (i, mi) in m.iter_mut().enumerate() {
            *mi = tau[64 * w + i] as u64;
        }
        transpose64(&mut m);
        out.copy_from_slice(&m[..32]);
    });
    Planes::dense(32, words, chunk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_pairs_each_operation_once_with_equal_operands() {
        // (cycle, kind, rv1, rv2): MULs and MULHUs interleaved, one MULHU before its MUL, one unmatched.
        let ops = vec![(1, 0, 5, 7), (2, 0, 5, 8), (3, 1, 5, 7), (4, 1, 9, 9), (5, 1, 5, 8), (6, 0, 9, 9), (7, 0, 1, 1)];
        let (pairs, rest) = match_ops(&ops);
        let mut pairs = pairs;
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(1, 3), (2, 5), (6, 4)]);
        assert_eq!(rest, vec![(7, 0, 1, 1)]);
    }

    #[test]
    fn honest_table_layout_and_parity() {
        let pairs: Vec<(u32, u32)> = (0..6).map(|i| (10 * i, 10 * i + 3)).collect();
        let t = PairTable::honest(&pairs, L_MIN, 1 << 10);
        let half = 1 << (L_MIN - 1);
        assert_eq!(t.tau.len(), 2 * half);
        assert_eq!((t.tau[0], t.tau[half], t.tau[5], t.tau[half + 5]), (0, 3, 50, 53));
        // Padding rows copy pair 0, an even number of times: every paired cycle has parity 1.
        assert!(t.tau[6..half].iter().all(|&x| x == 0));
        let mcov = crate::mtable::mcov_of(&t.tau, 1 << 10);
        for &(a, b) in &pairs {
            assert_eq!((mcov[a as usize / 64] >> (a % 64)) & 1, 1);
            assert_eq!((mcov[b as usize / 64] >> (b % 64)) & 1, 1);
        }
        assert_eq!(mcov.iter().map(|w| w.count_ones()).sum::<u32>(), 12);
        // The planes hold τ′ bit by bit.
        let p = t.planes();
        for j in [0usize, 5, half + 5, 2 * half - 1] {
            let v = (0..32).fold(0u32, |acc, f| acc | ((((p.word(f, j / 64) >> (j % 64)) & 1) as u32) << f));
            assert_eq!(v, t.tau[j]);
        }
    }

    #[test]
    fn lp_choice() {
        assert_eq!(choose_lp(24, 3_680_016, 1_840_000), 22);
        assert_eq!(choose_lp(24, 3_680_016, 10), NO_TABLE);
        assert_eq!(choose_lp(12, 300, 100), L_MIN);
        assert_eq!(choose_lp(12, 400, 200), L_MIN + 1);
        assert_eq!(choose_lp(12, 4000, 100), NO_TABLE);
    }
}
