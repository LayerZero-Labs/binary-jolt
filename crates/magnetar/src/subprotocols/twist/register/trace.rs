//! The register trace in compact form, and walks over it that keep every register's folds current.

use super::CELLS;
use crate::protocol::K;
use crate::subprotocols::twist::sparse::MultiFold;
use rayon::prelude::*;

/// Address ports, in slot order: RA1 (rv1), RA2 (rv2), WA (wv).
pub(super) const PORTS: usize = 3;
pub(super) const WRITE: usize = 2;

/// Cycles per register-file snapshot of the compact trace.
pub(super) const SNAP_BITS: usize = 12;

/// A set of the 128 cells, bit k for cell k.
#[derive(Clone, Copy, Default)]
pub(super) struct CellSet(u128);

impl CellSet {
    #[inline(always)]
    pub fn has(self, k: usize) -> bool {
        self.0 >> k & 1 != 0
    }

    #[inline(always)]
    pub fn insert(&mut self, k: usize) {
        self.0 |= 1 << k;
    }

    #[inline(always)]
    pub fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    #[inline(always)]
    pub fn union(self, o: CellSet) -> CellSet {
        CellSet(self.0 | o.0)
    }

    #[inline(always)]
    pub fn intersection(self, o: CellSet) -> CellSet {
        CellSet(self.0 & o.0)
    }

    #[inline(always)]
    pub fn complement(self) -> CellSet {
        CellSet(!self.0)
    }

    /// Remove and return the lowest cell.
    #[inline(always)]
    pub fn pop(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let k = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(k)
    }
}

/// Access mask of cell c in a cycle's ports: bit s set when port s addresses c.
#[inline(always)]
pub(super) fn mask_of(a: &[usize; PORTS], c: usize) -> usize {
    (a[0] == c) as usize | ((a[1] == c) as usize) << 1 | ((a[2] == c) as usize) << 2
}

/// The trace columns the register Twist reads: per cycle the ports ra1 | ra2 << 8 | wa << 16 and the committed
/// Inc_reg word from the guest trace.
#[derive(Clone, Copy, Debug)]
pub struct RegisterColumns<'a> {
    pub ports: &'a [u32],
    pub inc_reg: &'a [u64],
}

impl RegisterColumns<'_> {
    pub fn len(&self) -> usize {
        self.inc_reg.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inc_reg.is_empty()
    }
}

/// The register trace, read in place from the guest trace's columns: per cycle the ports (ra1, ra2, wa; 8-bit fields
/// of one u32, each checked below 128) and the increment written at wa, plus the register file before every
/// 2^SNAP_BITS-th cycle. Every cell starts at 0 and Val(k, t) = sum_{t' < t, wa(t') = k} Inc(t'), so the words before
/// any cycle follow by replaying the increments from the snapshot below it.
pub(super) struct Trace<'a> {
    ports: &'a [u32],
    pub inc: &'a [u64],
    snaps: Vec<[u64; CELLS]>,
    /// Padding-aware: every cycle from `tail` on has the last cycle's ports and a zero increment
    /// (a halted trace's padding; a data check). `len()` without such a run, or with the padding-aware
    /// passes off (`witness::dense_passes`).
    pub tail: usize,
    /// The cells no cycle writes a nonzero increment to: their value is 0 at every cycle (M0 = 0), so every
    /// product of one of their values is zero and the cycle rounds leave them out (x0 at least).
    pub zero: CellSet,
}

impl<'a> Trace<'a> {
    /// The trace, or None when some port address is not below 128 (checked in the same pass that sums each
    /// snapshot chunk's writes). The columns have equal lengths (the caller checked).
    pub fn of(columns: RegisterColumns<'a>) -> Option<Self> {
        let (t, snap) = (columns.len(), 1usize << SNAP_BITS);
        // Per chunk: its write delta, the cells it writes nonzero increments to, and its last run of equal ports
        // with zero increments (start within the chunk, ports; NO_RUN when the last cycle writes).
        const NO_RUN: u32 = u32::MAX;
        type ChunkSummary = Option<([u64; CELLS], CellSet, (usize, u32))>;
        let chunks: Vec<ChunkSummary> = columns
            .ports
            .par_chunks(snap)
            .zip(columns.inc_reg.par_chunks(snap))
            .map(|(p, x)| {
                let mut d = [0u64; CELLS];
                let mut written = CellSet::default();
                let mut ports = 0u32;
                let (mut start, mut key) = (0, NO_RUN);
                for (k, (&p, &x)) in p.iter().zip(x).enumerate() {
                    let (ra1, ra2, wa) = (p & 0xff, (p >> 8) & 0xff, p >> 16);
                    ports |= ra1 | ra2 | wa;
                    d[wa as usize % CELLS] ^= x;
                    if x != 0 {
                        written.insert(wa as usize % CELLS);
                        (start, key) = (k + 1, NO_RUN);
                    } else if p != key {
                        (start, key) = (k, p);
                    }
                }
                ((ports as usize) < CELLS).then_some((d, written, (start, key)))
            })
            .collect();
        let chunks: Vec<([u64; CELLS], CellSet, (usize, u32))> = chunks.into_iter().collect::<Option<_>>()?;
        // The tail: from the last chunk back, the chunks wholly in the last run, then where it
        // starts in the chunk before them.
        let mut tail = t;
        if let Some(&(_, _, (_, last))) = chunks.last().filter(|_| !crate::zkvm::witness::dense_passes()) {
            for (c, &(_, _, (start, key))) in chunks.iter().enumerate().rev() {
                if key != last || last == NO_RUN {
                    break;
                }
                tail = c * snap + start;
                if start > 0 {
                    break;
                }
            }
        }
        let mut snaps = Vec::with_capacity(chunks.len());
        let mut s = [0u64; CELLS];
        let mut written = CellSet::default();
        for (d, w, _) in &chunks {
            snaps.push(s);
            for k in 0..CELLS {
                s[k] ^= d[k];
            }
            written = written.union(*w);
        }
        Some(Trace { ports: columns.ports, inc: columns.inc_reg, snaps, tail, zero: written.complement() })
    }

    pub fn len(&self) -> usize {
        self.inc.len()
    }

    /// (ra1, ra2, wa) of cycle u.
    #[inline(always)]
    pub fn ports(&self, u: usize) -> [usize; PORTS] {
        let a = self.ports[u] as usize;
        [a & 0xff, (a >> 8) & 0xff, a >> 16]
    }

    #[inline(always)]
    pub fn wa(&self, u: usize) -> usize {
        (self.ports[u] >> 16) as usize
    }

    /// The register file before cycle u.
    pub fn regs_at(&self, u: usize) -> [u64; CELLS] {
        let s = u >> SNAP_BITS;
        let mut r = self.snaps[s];
        for v in s << SNAP_BITS..u {
            r[self.wa(v)] ^= self.inc[v];
        }
        r
    }
}

/// A walk over consecutive cycles: the register words and their folds at every value slot.
pub(super) struct Walk<const NQ: usize> {
    pub regs: [u64; CELLS],
    pub folded: [[K; NQ]; CELLS],
}

impl<const NQ: usize> Walk<NQ> {
    /// The walk before cycle u.
    pub fn at(tr: &Trace, mf: &MultiFold, u: usize) -> Self {
        let regs = tr.regs_at(u);
        Walk { regs, folded: regs.map(|v| mf.fold::<NQ>(v)) }
    }

    /// Apply the write of increment `inc` (nonzero, folds `f`) to cell `col`.
    #[inline(always)]
    pub fn write(&mut self, col: usize, inc: u64, f: &[K; NQ]) {
        self.regs[col] ^= inc;
        for (a, &x) in self.folded[col].iter_mut().zip(f) {
            *a += x;
        }
    }
}
