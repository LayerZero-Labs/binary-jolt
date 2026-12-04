//! Words folded at value points, and eq weights at integer addresses.

use super::sparse::MultiFold;
use super::WORD_VARS;
use crate::field::eq::{eq_table, eq_table_par};
use crate::protocol::{zero, K};
use crate::field::simd::{Mul, Wide, V};
use rayon::prelude::*;

/// Byte tables folding a 64-bit word against 64 weights: fold(w) = sum_o weight_o bit_o(w).
pub(crate) struct WordFold {
    pub(super) tables: Vec<[K; 256]>,
}

impl WordFold {
    pub fn new(weights: &[K]) -> Self {
        assert_eq!(weights.len(), 64);
        let tables = (0..8)
            .map(|g| {
                let mut t = [zero(); 256];
                for bit in 0..8 {
                    let step = 1usize << bit;
                    for m in 0..step {
                        t[m + step] = t[m] + weights[8 * g + bit];
                    }
                }
                t
            })
            .collect();
        WordFold { tables }
    }

    /// Folding by eq(nu, .) for a value point nu in K^6.
    pub fn at(nu: &[K]) -> Self {
        assert_eq!(nu.len(), WORD_VARS);
        Self::new(&eq_table(nu))
    }

    /// Folding by sum_p beta_p eq(nu_p, .).
    pub fn combined(nus: &[&[K]], betas: &[K]) -> Self {
        assert_eq!(nus.len(), betas.len());
        let mut w = vec![zero(); 64];
        for (nu, &b) in nus.iter().zip(betas) {
            for (x, e) in w.iter_mut().zip(eq_table(nu)) {
                *x += b * e;
            }
        }
        Self::new(&w)
    }

    #[inline(always)]
    pub fn fold(&self, w: u64) -> K {
        // Zero words (no access, idle values) read only the zero entries.
        if w == 0 {
            return zero();
        }
        let t = &self.tables;
        (t[0][(w & 0xff) as usize] + t[1][((w >> 8) & 0xff) as usize])
            + (t[2][((w >> 16) & 0xff) as usize] + t[3][((w >> 24) & 0xff) as usize])
            + ((t[4][((w >> 32) & 0xff) as usize] + t[5][((w >> 40) & 0xff) as usize])
                + (t[6][((w >> 48) & 0xff) as usize] + t[7][(w >> 56) as usize]))
    }
}

/// eq(r, a) for every integer a < 2^len(r) (bit i of a against r_i), without a table of 2^len(r)
/// entries above [`EqSplit::DENSE_VARS`] variables: eq(r, a) = eq(r_lo, a_lo) eq(r_hi, a_hi) from
/// two tables of about 2^(len(r)/2) entries (jolt.md J6.5: the Val evaluation's dense eq(r_k, .) is
/// 64 GiB at L = 32). Field products are exact, so every value is the dense table's. For a point
/// whose high coordinates are Boolean (the prover's final-RAM point (r_f ‖ c)) the high table is the
/// indicator of c.
pub(crate) struct EqSplit {
    /// Low variables (all of them when `hi` is empty).
    s: usize,
    lo: Vec<K>,
    /// Empty: `lo` is the dense table.
    hi: Vec<K>,
}

impl EqSplit {
    /// Up to this many variables the table is dense (64 KiB).
    pub const DENSE_VARS: usize = 12;

    pub fn new(r: &[K]) -> Self {
        if r.len() <= Self::DENSE_VARS {
            return EqSplit { s: r.len(), lo: eq_table(r), hi: Vec::new() };
        }
        let s = r.len() / 2;
        EqSplit { s, lo: eq_table(&r[..s]), hi: eq_table(&r[s..]) }
    }

    #[inline(always)]
    pub fn at(&self, a: usize) -> K {
        if self.hi.is_empty() {
            self.lo[a]
        } else {
            self.lo[a & ((1 << self.s) - 1)] * self.hi[a >> self.s]
        }
    }
}

/// Split a claim point into (word point, cycle point).
pub(crate) fn split_point(point: &[K]) -> (&[K], &[K]) {
    point.split_at(WORD_VARS)
}

/// sum_t eq(r, t) fold_q(word(t)) over t in {0,1}^len(r), for every value slot of `mf` (one
/// combined lookup per word).
///
/// Padding-aware: the words are 0 from `live` on (a halted tail's increments; `live` = 2^len(r)
/// without one), and the blocks from there on are not read.
pub(crate) fn word_mle_multi(r: &[K], word: impl Fn(usize) -> u64 + Sync, mf: &MultiFold, live: usize) -> Vec<K> {
    fn run<const NQ: usize>(r: &[K], word: &(impl Fn(usize) -> u64 + Sync), mf: &MultiFold, live: usize) -> Vec<K> {
        let lo_vars = r.len() / 2;
        let lo = eq_table(&r[..lo_vars]);
        let hi = eq_table_par(&r[lo_vars..]);
        let width = lo.len();
        let sum = hi[..live.div_ceil(width)]
            .par_iter()
            .enumerate()
            .map(|(h, &eh)| {
                // Unreduced in registers over the block, one reduction per slot.
                let mut acc = [Wide::zero(); NQ];
                for (l, &el) in lo.iter().enumerate() {
                    let w = word(h * width + l);
                    if w != 0 {
                        let f = mf.fold::<NQ>(w);
                        let m = Mul::new(el);
                        for q in 0..NQ {
                            acc[q].madd(&m, V::of(f[q]));
                        }
                    }
                }
                acc.map(|a| eh * a.get())
            })
            .reduce(|| [zero(); NQ], |a, b| std::array::from_fn(|q| a[q] + b[q]));
        sum.to_vec()
    }
    match mf.slots() {
        1 => run::<1>(r, &word, mf, live),
        2 => run::<2>(r, &word, mf, live),
        3 => run::<3>(r, &word, mf, live),
        4 => run::<4>(r, &word, mf, live),
        _ => {
            let folds: Vec<WordFold> = (0..mf.slots()).map(|q| mf.slot(q)).collect();
            word_mle(r, word, &folds.iter().collect::<Vec<_>>())
        }
    }
}

/// [`word_mle_multi`] from the cycles whose words are nonzero (`at`, ascending; every other word is 0): sum over u in
/// `at` of eq(r, u) fold_q(word(u)), for every value slot of `mf`. The same values (field sums are exact).
pub(crate) fn word_mle_sparse(r: &[K], at: &[u32], word: impl Fn(usize) -> u64 + Sync, mf: &MultiFold) -> Vec<K> {
    fn run<const NQ: usize>(r: &[K], at: &[u32], word: &(impl Fn(usize) -> u64 + Sync), mf: &MultiFold) -> Vec<K> {
        let eq = EqSplit::new(r);
        at.par_chunks(1 << 12)
            .map(|ch| {
                let mut acc = [Wide::zero(); NQ];
                for &u in ch {
                    let f = mf.fold::<NQ>(word(u as usize));
                    let m = Mul::new(eq.at(u as usize));
                    for q in 0..NQ {
                        acc[q].madd(&m, V::of(f[q]));
                    }
                }
                acc.map(Wide::get)
            })
            .reduce(|| [zero(); NQ], |a, b| std::array::from_fn(|q| a[q] + b[q]))
            .to_vec()
    }
    match mf.slots() {
        1 => run::<1>(r, at, &word, mf),
        2 => run::<2>(r, at, &word, mf),
        3 => run::<3>(r, at, &word, mf),
        4 => run::<4>(r, at, &word, mf),
        q => panic!("{q} value slots (at most 4)"),
    }
}

/// sum_t eq(r, t) fold_j(word(t)) over t in {0,1}^len(r), for every fold j.
pub(crate) fn word_mle(r: &[K], word: impl Fn(usize) -> u64 + Sync, folds: &[&WordFold]) -> Vec<K> {
    let lo_vars = r.len() / 2;
    let lo = eq_table(&r[..lo_vars]);
    let hi = eq_table_par(&r[lo_vars..]);
    let width = lo.len();
    let nf = folds.len();
    hi.par_iter()
        .enumerate()
        .map(|(h, &eh)| {
            let mut acc = vec![zero(); nf];
            for (l, &el) in lo.iter().enumerate() {
                let w = word(h * width + l);
                for (a, f) in acc.iter_mut().zip(folds) {
                    *a += el * f.fold(w);
                }
            }
            acc.into_iter().map(|a| eh * a).collect::<Vec<K>>()
        })
        .reduce(|| vec![zero(); nf], |a, b| a.iter().zip(&b).map(|(&x, &y)| x + y).collect())
}
