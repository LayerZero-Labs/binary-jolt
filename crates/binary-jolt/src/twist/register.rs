//! Register Twist (README 5.6) over any list of read/write claims (the base protocol), for the register file of
//! either frontend kind (jolt.md J8.4):
//! - kind 0 (the RV64IMAC protocol, unchanged: the same proof bytes for every input): K = 64 cells (the guest
//!   registers x0..x31 and the A sequences' virtual registers x32..x63; 32 in BitZ), 6-bit
//!   addresses and 6 address rounds, M0 with x2 = 8192, x10 = 4096 and every other cell 0
//!   ([`prove`], [`verify`], [`m0_eval`]);
//! - kind 1 (jolt.md J8.4): K = 128 cells, 7-bit addresses and 7 address rounds, M0 = 0 on every
//!   cell ([`prove_k1`], [`verify_k1`], [`m0_eval_k1`]; [`prove_k1_bits`] and [`verify_k1_bits`]
//!   take the address columns directly instead of a circuit).
//!
//! One implementation serves both kinds: the cell count is a const generic C (arrays [T; C]; the
//! cell-set bitmask is u64 for 64 cells and u128 for 128, see `CellCount`), and M0 is a parameter
//! (`RegFile`). Addresses ra1, ra2 (reads) and wa (write) have log K bits, RA_s(k, t) =
//! eq(k, ra_s(t)); Val comes from M0 and Inc_reg.
//!
//! Inputs: a nonempty list of claims in the caller's order, each on `Segment::Rv1`, `Rv2` or `Wv`
//! at a point (o_i ‖ t_i) of 6 word variables then n cycle variables; points may repeat. Claim i
//! states
//!   Rv1: sum_t eq(t_i, t) sum_k RA1(k, t) Val_{o_i}(k, t)        (Rv2 likewise with RA2),
//!   Wv:  sum_t eq(t_i, t) sum_k WA(k, t) (Val_{o_i}(k, t) + Inc_{o_i}(t)).
//! Distinct cycle points t, value points o, write points (the o of Wv claims) and terms (distinct
//! (t, o) pairs) are numbered in order of first appearance in the list.
//!
//! Proof layout:
//! 1. gamma_i for every claim, in list order; n cycle rounds (degree 3) and log K address rounds
//!    (degree 2). The prover sends Val_o(r_k, r_t) for every value point, Inc_reg(o, r_t) for
//!    every write point, then RA1, RA2, WA at (r_k, r_t), each only if some claim reads it.
//! 2. beta per value point; n Val-evaluation rounds (degree 3); the prover sends WA(r_k, r') and
//!    Inc_reg(o, r') for every value point.
//!
//! For the binary-jolt list [rv1, rv2, wv at Spartan's point; rv2 at the store point] this is exactly the
//! README 5.6 proof.

use super::sparse::{cycle_rounds, cycle_rounds_from, CycleMajor, Layout, Level, Meta, MultiFold, Segment as RowSegment, Sink, Source, TailRow};
use super::{
    eq_int, prove_val_eval_tail, split_point, verify_val_eval, word_mle_multi, Phases, Quadratic, TwistOutput, ValEval, WordFold,
    ADDRESS_LOSS, CYCLE_LOSS, GAMMA_LOSS, WORD_VARS,
};
use crate::circuit::Circuit;
use crate::columns::{roles, Component};
use crate::eq::{eq_eval, eq_table, eq_table_par};
use crate::exec::TraceColumns;
#[cfg(test)]
use crate::exec::Cycle;
use crate::protocol::{
    grind_bits, one, verify_rounds, zero, Claim, EqAddrClaim, Error, Poly, ProverTr, Result, Segment, VerifierTr, K,
};
use crate::simd::{mul, Mul, Wide, V};
use rayon::prelude::*;

/// Kind 0 (the RV64IMAC protocol): 64 cells, 6-bit addresses.
pub const LOG_CELLS: usize = 6;
pub const CELLS: usize = 1 << LOG_CELLS;
/// The nonzero initial registers of the binary-jolt EEI (eei.md): sp = x2 = 8192, a0 = x10 = 4096.
pub const INIT: [(usize, u64); 2] = [(2, 8192), (10, 4096)];

/// Kind 1 (jolt.md J8.4): 128 cells, 7-bit addresses; every cell starts at 0.
pub const LOG_CELLS_K1: usize = 7;
pub const CELLS_K1: usize = 1 << LOG_CELLS_K1;

/// Output: Mosaic claims [Inc_reg(o_w ‖ r_t) per write point, then Inc_reg(o_q ‖ r') per value
/// point] and address claims [RA1(r_t), RA2(r_t), WA(r_t) (each if read), WA(r')], rho = r_k.
pub type RegOut = TwistOutput;

/// A register file of C = 2^log cells: the Twist's address space and its initial values M0.
struct RegFile<const C: usize> {
    /// The nonzero cells of M0, (cell, word).
    init: &'static [(usize, u64)],
    /// The witness error of a trace address outside the C cells.
    outside: &'static str,
}

/// Kind 0's register file.
const KIND0: RegFile<CELLS> = RegFile { init: &INIT, outside: "register address outside the 64 cells" };
/// Kind 1's register file (J8.4): M0 = 0.
const KIND1: RegFile<CELLS_K1> = RegFile { init: &[], outside: "register address outside the 128 cells" };

impl<const C: usize> RegFile<C> {
    /// Address bits, and address rounds.
    const LOG: usize = {
        assert!(C.is_power_of_two());
        C.trailing_zeros() as usize
    };

    /// M0_nu(r_k), O(1) per nonzero cell: sum_k eq(r_k, k) fold_nu(M0(k)).
    fn m0_eval(&self, r_k: &[K], nu: &[K]) -> K {
        self.init.iter().fold(zero(), |acc, &(k, v)| acc + eq_int(r_k, k as u64) * fold_word(nu, v))
    }

    /// The register file before the first cycle.
    fn regs(&self) -> [u64; C] {
        let mut r = [0u64; C];
        for &(k, v) in self.init {
            r[k] = v;
        }
        r
    }
}

/// A set of cells, bit k for cell k.
trait CellSet: Copy + Default + Send + Sync {
    fn has(self, k: usize) -> bool;
    fn insert(&mut self, k: usize);
    fn len(self) -> usize;
    /// Remove and return the lowest cell.
    fn pop(&mut self) -> Option<usize>;
}

macro_rules! cell_set {
    ($($t:ty),*) => {$(
        impl CellSet for $t {
            #[inline(always)]
            fn has(self, k: usize) -> bool {
                self >> k & 1 != 0
            }

            #[inline(always)]
            fn insert(&mut self, k: usize) {
                *self |= 1 << k;
            }

            #[inline(always)]
            fn len(self) -> usize {
                self.count_ones() as usize
            }

            #[inline(always)]
            fn pop(&mut self) -> Option<usize> {
                if *self == 0 {
                    return None;
                }
                let k = self.trailing_zeros() as usize;
                *self &= *self - 1;
                Some(k)
            }
        }
    )*};
}
cell_set!(u64, u128);

/// A cell count C, for its cell-set type: u64 for kind 0's 64 cells, u128 for kind 1's 128.
struct Cells<const C: usize>;

trait CellCount {
    type Set: CellSet;
}

impl CellCount for Cells<CELLS> {
    type Set = u64;
}

impl CellCount for Cells<CELLS_K1> {
    type Set = u128;
}

type CellSetOf<const C: usize> = <Cells<C> as CellCount>::Set;

/// Address ports, in slot order: RA1 (rv1), RA2 (rv2), WA (wv).
const PORTS: usize = 3;
const WRITE: usize = 2;

/// z columns of the committed address bits ra1, ra2, wa, low bit first.
struct Bits([Vec<usize>; PORTS]);

impl Bits {
    /// The circuit's ra1, ra2, wa segments, `log` bits each.
    fn new(c: &Circuit, log: usize) -> Result<Self> {
        let seg = |name: &str| match c.segments.get(name) {
            Some(v) if v.len() == log => Ok(v.clone()),
            _ => Err(Error::Reject("register address columns")),
        };
        Ok(Bits([seg(roles::RA1)?, seg(roles::RA2)?, seg(roles::WA)?]))
    }

    /// The columns given directly, `log` bits per port.
    fn of(bits: [Vec<usize>; PORTS], log: usize) -> Result<Self> {
        if bits.iter().all(|b| b.len() == log) {
            Ok(Bits(bits))
        } else {
            Err(Error::Reject("register address columns"))
        }
    }
}

/// The input list, numbered: distinct points in order of first appearance.
struct Plan<'a> {
    /// Distinct cycle points t.
    cycle: Vec<&'a [K]>,
    /// Distinct value points o.
    value: Vec<&'a [K]>,
    /// Value-point indices of the distinct write points.
    write: Vec<usize>,
    /// Distinct (cycle, value) index pairs.
    terms: Vec<(usize, usize)>,
    /// Per claim: (port, cycle index, value index, term index).
    claims: Vec<(usize, usize, usize, usize)>,
    values: Vec<K>,
    /// Ports some claim reads.
    used: [bool; PORTS],
}

fn index_of<T: PartialEq + Copy>(list: &mut Vec<T>, x: T) -> usize {
    list.iter().position(|&y| y == x).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

impl<'a> Plan<'a> {
    fn new(inputs: &'a [Claim]) -> Result<Self> {
        let len = inputs.first().map_or(0, |c| c.point.len());
        if len <= WORD_VARS {
            return Err(Error::Reject("register Twist input claims"));
        }
        let mut p = Plan {
            cycle: vec![],
            value: vec![],
            write: vec![],
            terms: vec![],
            claims: vec![],
            values: vec![],
            used: [false; PORTS],
        };
        for c in inputs {
            let port = match c.poly {
                Poly::Virtual(Segment::Rv1) => 0,
                Poly::Virtual(Segment::Rv2) => 1,
                Poly::Virtual(Segment::Wv) => WRITE,
                _ => return Err(Error::Reject("register Twist input claims")),
            };
            if c.point.len() != len {
                return Err(Error::Reject("register Twist input claims"));
            }
            let (o, t) = split_point(&c.point);
            let (j, q) = (index_of(&mut p.cycle, t), index_of(&mut p.value, o));
            if port == WRITE {
                index_of(&mut p.write, q);
            }
            let term = index_of(&mut p.terms, (j, q));
            p.claims.push((port, j, q, term));
            p.values.push(c.value);
            p.used[port] = true;
        }
        Ok(p)
    }

    /// Per term, the gamma weight of each port in its address coefficient.
    fn weights(&self, g: &[K]) -> Vec<[K; PORTS]> {
        let mut w = vec![[zero(); PORTS]; self.terms.len()];
        for (&(port, _, _, term), &gi) in self.claims.iter().zip(g) {
            w[term][port] += gi;
        }
        w
    }

    /// Position of value point q among the write points.
    fn write_index(&self, q: usize) -> usize {
        self.write.iter().position(|&w| w == q).expect("write point")
    }
}

/// sum_o eq(nu, o) bit_o(v), from the set bits of v.
fn fold_word(nu: &[K], v: u64) -> K {
    (0..64).filter(|o| (v >> o) & 1 == 1).fold(zero(), |acc, o| acc + eq_int(nu, o))
}

/// M0_nu(r_k) of kind 0's register file, O(1): eq(r_k, 2) fold_nu(8192) + eq(r_k, 10) fold_nu(4096).
pub fn m0_eval(r_k: &[K], nu: &[K]) -> K {
    KIND0.m0_eval(r_k, nu)
}

/// M0_nu(r_k) of kind 1's register file: zero (every cell starts at 0).
pub fn m0_eval_k1(r_k: &[K], nu: &[K]) -> K {
    KIND1.m0_eval(r_k, nu)
}

/// Kind 0's register file before the first cycle.
#[cfg(test)]
fn init_regs() -> [u64; CELLS] {
    KIND0.regs()
}

/// Cycles per register-file snapshot of the compact trace.
const SNAP_BITS: usize = 12;

/// The register trace of a file of C cells, compact: per cycle the packed port addresses (ra1,
/// ra2, wa; log C bits each) and the increment written at wa, plus the register file before every
/// 2^SNAP_BITS-th cycle. Val(k, t) = M0(k) + sum_{t' < t, wa(t') = k} Inc(t'), so the words before
/// any cycle follow by replaying the increments from the snapshot below it.
struct Trace<const C: usize> {
    addr: Vec<u32>,
    inc: Vec<u64>,
    snaps: Vec<[u64; C]>,
    /// Padding-aware: every cycle from `tail` on has the last cycle's ports and a zero increment
    /// (a halted trace's padding; a data check). `len()` without such a run, or with the padding-aware
    /// passes off (`witness::dense_passes`).
    tail: usize,
}

/// The prover's refusal of register columns whose ports and Inc_reg differ in length (checked before the trace is built).
const PORTS_AND_INC_LENGTHS: &str = "register Twist: ports and Inc_reg of different lengths";

/// The trace columns the register Twist reads: per cycle the ports ra1 | ra2 << 8 | wa << 16 and the committed
/// Inc_reg word. The RV64IMAC protocol's [`TraceColumns`] and the Jolt mode's `TraceJ` (J4x) both carry them.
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

impl<'a> From<&'a TraceColumns> for RegisterColumns<'a> {
    fn from(c: &'a TraceColumns) -> Self {
        RegisterColumns { ports: &c.ports, inc_reg: &c.inc_reg }
    }
}

/// Kind 0's trace.
#[cfg(test)]
impl Trace<CELLS> {
    fn new(columns: &TraceColumns) -> Option<Self> {
        Self::of(columns.into(), &KIND0)
    }
}

impl<const C: usize> Trace<C> {
    /// Bits per packed port address.
    const FIELD: usize = RegFile::<C>::LOG;

    /// The trace of `file`, or None when some port address is not below C (checked in the same
    /// pass over the trace columns).
    fn of(columns: RegisterColumns<'_>, file: &RegFile<C>) -> Option<Self> {
        if columns.ports.len() != columns.len() {
            return None;
        }
        // One pass over the ports and increments: the compact columns and each snapshot chunk's
        // write delta.
        let (t, snap) = (columns.len(), 1usize << SNAP_BITS);
        let (mut addr, mut inc): (Vec<u32>, Vec<u64>) = (Vec::with_capacity(t), crate::pool::storage(t));
        // Per chunk: its write delta, and its last run of equal packed ports with zero increments
        // (start within the chunk, ports; NO_RUN when the last cycle writes).
        const NO_RUN: u32 = u32::MAX;
        type ChunkSummary<const C: usize> = Option<([u64; C], (usize, u32))>;
        let chunks: Vec<ChunkSummary<C>> = addr.spare_capacity_mut()[..t]
            .par_chunks_mut(snap)
            .zip(inc.spare_capacity_mut()[..t].par_chunks_mut(snap))
            .zip(columns.ports.par_chunks(snap).zip(columns.inc_reg.par_chunks(snap)))
            .map(|((a, i), (p, x))| {
                let mut d = [0u64; C];
                let mut ports = 0u32;
                let (mut start, mut key) = (0, NO_RUN);
                for (k, ((a, i), (&p, &x))) in a.iter_mut().zip(i.iter_mut()).zip(p.iter().zip(x)).enumerate() {
                    let (ra1, ra2, wa) = (p & 0xff, (p >> 8) & 0xff, p >> 16);
                    ports |= ra1 | ra2 | wa;
                    let packed = ra1 | ra2 << Self::FIELD | wa << (2 * Self::FIELD);
                    a.write(packed);
                    i.write(x);
                    d[wa as usize % C] ^= x;
                    if x != 0 {
                        (start, key) = (k + 1, NO_RUN);
                    } else if packed != key {
                        (start, key) = (k, packed);
                    }
                }
                ((ports as usize) < C).then_some((d, (start, key)))
            })
            .collect();
        let chunks: Vec<([u64; C], (usize, u32))> = chunks.into_iter().collect::<Option<_>>()?;
        // The tail: from the last chunk back, the chunks wholly in the last run, then where it
        // starts in the chunk before them.
        let mut tail = t;
        if let Some(&(_, (_, last))) = chunks.last().filter(|_| !crate::witness::dense_passes()) {
            for (c, &(_, (start, key))) in chunks.iter().enumerate().rev() {
                if key != last || last == NO_RUN {
                    break;
                }
                tail = c * snap + start;
                if start > 0 {
                    break;
                }
            }
        }
        let deltas: Vec<[u64; C]> = chunks.into_iter().map(|(d, _)| d).collect();
        // SAFETY: the chunks partition the first t slots and every slot was written.
        unsafe {
            addr.set_len(t);
            inc.set_len(t);
        }
        let mut snaps = Vec::with_capacity(deltas.len());
        let mut s = file.regs();
        for d in &deltas {
            snaps.push(s);
            for k in 0..C {
                s[k] ^= d[k];
            }
        }
        Some(Trace { addr, inc, snaps, tail })
    }

    fn len(&self) -> usize {
        self.inc.len()
    }

    /// (ra1, ra2, wa) of cycle u.
    #[inline(always)]
    fn ports(&self, u: usize) -> [usize; PORTS] {
        let a = self.addr[u] as usize;
        [a & (C - 1), (a >> Self::FIELD) & (C - 1), a >> (2 * Self::FIELD)]
    }

    #[inline(always)]
    fn wa(&self, u: usize) -> usize {
        (self.addr[u] >> (2 * Self::FIELD)) as usize
    }

    /// The register file before cycle u.
    fn regs_at(&self, u: usize) -> [u64; C] {
        let s = u >> SNAP_BITS;
        let mut r = self.snaps[s];
        for v in s << SNAP_BITS..u {
            r[self.wa(v)] ^= self.inc[v];
        }
        r
    }
}

/// A walk over consecutive cycles: the register words and their folds at every value slot.
struct Walk<const C: usize, const NQ: usize> {
    regs: [u64; C],
    folded: [[K; NQ]; C],
}

impl<const C: usize, const NQ: usize> Walk<C, NQ> {
    /// The walk before cycle u.
    fn at(tr: &Trace<C>, mf: &MultiFold, u: usize) -> Self {
        let regs = tr.regs_at(u);
        Walk { regs, folded: regs.map(|v| mf.fold::<NQ>(v)) }
    }

    /// Apply the write of increment `inc` (nonzero, folds `f`) to cell `col`.
    #[inline(always)]
    fn write(&mut self, col: usize, inc: u64, f: &[K; NQ]) {
        self.regs[col] ^= inc;
        for q in 0..NQ {
            self.folded[col][q] += f[q];
        }
    }
}

/// Cycle rounds whose rows are built from the trace instead of stored: the matrix is first
/// materialized at this level. A virtual round costs a pass over the compact trace; the
/// materialized level halves with every extra one (measured on the M4: 6 at 2^21..2^22, 7 from
/// 2^23 on; on Zen 5, 7 from 2^22 on, which shortens bignum-mul's cycle rounds at n = 22,
/// while 6, 7 and 8 are within noise at n = 24).
fn virtual_rounds(n: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    let seven = 22;
    #[cfg(not(target_arch = "x86_64"))]
    let seven = 23;
    match n {
        n if n >= seven => 7,
        21.. => 6,
        _ => 5,
    }
}

/// The rows of any level, built from the trace (`sparse::Source`) for NT terms and NQ value
/// points. A row of level i is a block of B = 2^i cycles bound at r with weights w_c = eq(r, c):
///   ra_tau(k) = sum_c w_c comb_tau[ports of cycle c at k],
///   Val_q(k) = fold_q(k's word at the block start) + sum_{writes to k at c} S_c fold_q(inc_c),
/// with S_c = sum_{c' > c} w_c' (fold_q is F2-linear and Val changes only at writes). Passes walk
/// the trace in order and keep every register's fold current (one fold per write), so a cell's
/// value at a block start is read, not folded.
struct Rows<'a, const C: usize, const NT: usize, const NQ: usize> {
    trace: &'a Trace<C>,
    comb: [[K; 8]; NT],
    mf: &'a MultiFold,
}

struct RowsLevel<'a, const C: usize, const NT: usize, const NQ: usize> {
    src: &'a Rows<'a, C, NT, NQ>,
    block: usize,
    /// w_c comb_tau[mask] at (c 8 + mask).
    wcomb: Vec<[K; NT]>,
    /// S_c = sum_{c' > c} w_c'.
    suffix: Vec<K>,
}

impl<const C: usize, const NT: usize, const NQ: usize> Source for Rows<'_, C, NT, NQ>
where
    Cells<C>: CellCount,
{
    type Level<'s>
        = RowsLevel<'s, C, NT, NQ>
    where
        Self: 's;

    fn level(&self, r: &[K]) -> RowsLevel<'_, C, NT, NQ> {
        let w = eq_table(r);
        let block = w.len();
        let mut suffix = vec![zero(); block];
        let mut acc = zero();
        for c in (0..block).rev() {
            suffix[c] = acc;
            acc += w[c];
        }
        let wcomb = (0..block * 8).map(|i| std::array::from_fn(|t| w[i / 8] * self.comb[t][i % 8])).collect();
        RowsLevel { src: self, block, wcomb, suffix }
    }
}

/// Access mask of cell c in a cycle's ports: bit s set when port s addresses c.
#[inline(always)]
fn mask_of(a: &[usize; PORTS], c: usize) -> usize {
    (a[0] == c) as usize | ((a[1] == c) as usize) << 1 | ((a[2] == c) as usize) << 2
}

/// Parallel tasks over `items` units of `unit` cycles each: (first unit, end unit) ranges.
fn tasks(items: usize, unit: usize) -> impl IndexedParallelIterator<Item = (usize, usize)> {
    // Whole snapshot chunks per task when they fit, so walks start at a snapshot.
    let ch = super::chunk_len(items).next_multiple_of(((1usize << SNAP_BITS) / unit).max(1));
    (0..items.div_ceil(ch)).into_par_iter().map(move |k| (k * ch, ((k + 1) * ch).min(items)))
}

impl<const C: usize, const NT: usize, const NQ: usize> RowsLevel<'_, C, NT, NQ>
where
    Cells<C>: CellCount,
{
    /// Push row `row`'s entries, with `walk` at the row's first cycle (advanced past it).
    fn row_walk<W: Sink>(&self, walk: &mut Walk<C, NQ>, row: usize, w: &mut W) {
        use std::mem::MaybeUninit;
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        // Per-cell accumulators, initialized on a cell's first touch in this row.
        let mut ra: [MaybeUninit<[K; NT]>; C] = [const { MaybeUninit::uninit() }; C];
        let mut val: [MaybeUninit<[K; NQ]>; C] = [const { MaybeUninit::uninit() }; C];
        let mut first: [MaybeUninit<u64>; C] = [const { MaybeUninit::uninit() }; C];
        let mut touched: CellSetOf<C> = Default::default();
        for c in 0..b {
            let u = row * b + c;
            let a = tr.ports(u);
            for p in 0..PORTS {
                let col = a[p];
                if !touched.has(col) {
                    touched.insert(col);
                    first[col].write(walk.regs[col]);
                    ra[col].write([zero(); NT]);
                    val[col].write(walk.folded[col]);
                }
                if (p > 0 && a[0] == a[p]) || (p > 1 && a[1] == a[p]) {
                    continue;
                }
                let wc = &self.wcomb[c * 8 + mask_of(&a, col)];
                // SAFETY: cell `col` was initialized above (touched).
                let acc = unsafe { ra[col].assume_init_mut() };
                for t in 0..NT {
                    acc[t] += wc[t];
                }
            }
            let inc = tr.inc[u];
            if inc != 0 {
                let col = a[WRITE];
                let f = mf.fold::<NQ>(inc);
                let sw = self.suffix[c];
                if sw != zero() {
                    // SAFETY: the written cell is one of this cycle's (touched) cells.
                    let acc = unsafe { val[col].assume_init_mut() };
                    for q in 0..NQ {
                        acc[q] += sw * f[q];
                    }
                }
                walk.write(col, inc, &f);
            }
        }
        while let Some(col) = touched.pop() {
            // SAFETY: every cell of `touched` is initialized.
            let (ra, val, first) = unsafe { (ra[col].assume_init_ref(), val[col].assume_init_ref(), first[col].assume_init()) };
            w.push(Meta { prev: first, next: walk.regs[col], col: col as u32 }, ra, val);
        }
    }
}

impl<const C: usize, const NT: usize, const NQ: usize> RowsLevel<'_, C, NT, NQ>
where
    Cells<C>: CellCount,
{
    /// Padding-aware: the halted tail's cells (its ports' distinct cells, ascending) with their
    /// words, ra (comb of the cell's access mask: a row's eq weights sum to 1) and folded values.
    fn tail_cells(&self) -> Vec<(usize, u64, [K; NT], [K; NQ])> {
        let tr = self.src.trace;
        let (a, regs) = (tr.ports(tr.len() - 1), tr.regs_at(tr.tail));
        let mut cells: Vec<usize> = a.to_vec();
        cells.sort_unstable();
        cells.dedup();
        cells.into_iter().map(|c| (c, regs[c], std::array::from_fn(|t| self.src.comb[t][mask_of(&a, c)]), self.src.mf.fold::<NQ>(regs[c]))).collect()
    }

    /// The tail's pairs of rows of this level (pairs from the first one holding only tail cycles):
    /// each is two equal rows, so it adds its eq weight times (X, X, 0) per term, X = sum over the
    /// tail's cells of ra Val (q(1) left zero without `s1`).
    fn tail_message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]> {
        let tr = self.src.trace;
        let (live, pairs) = (tr.tail.div_ceil(2 * self.block), tr.len() / (2 * self.block));
        if live >= pairs {
            return vec![[zero(); 3]; terms.len()];
        }
        let cells = self.tail_cells();
        terms
            .iter()
            .enumerate()
            .map(|(t, &(j, _, q))| {
                let x = cells.iter().fold(zero(), |acc, (_, _, ra, val)| acc + ra[t] * val[q]);
                let v = crate::eq::hole_mass(&e[j], live..pairs) * x;
                [v, if s1 { v } else { zero() }, zero()]
            })
            .collect()
    }
}

impl<const C: usize, const NT: usize, const NQ: usize> Level for RowsLevel<'_, C, NT, NQ>
where
    Cells<C>: CellCount,
{
    fn tail(&self) -> Option<TailRow> {
        let tr = self.src.trace;
        let from = tr.tail.div_ceil(self.block);
        (from < tr.len() / self.block).then(|| {
            let cells = self.tail_cells();
            let ks = cells.iter().flat_map(|(_, _, ra, val)| ra.iter().chain(val).copied()).collect();
            let meta = cells.iter().map(|&(c, w, _, _)| Meta { prev: w, next: w, col: c as u32 }).collect();
            TailRow { from, ks, meta }
        })
    }

    fn count(&self, row: usize) -> usize {
        let b = self.block;
        let mut cells: CellSetOf<C> = Default::default();
        for u in row * b..(row + 1) * b {
            for a in self.src.trace.ports(u) {
                cells.insert(a);
            }
        }
        cells.len()
    }

    fn row<W: Sink>(&self, row: usize, w: &mut W) {
        let mut walk = Walk::at(self.src.trace, self.src.mf, row * self.block);
        self.row_walk(&mut walk, row, w);
    }

    /// Segments walk their rows in order from one register snapshot.
    fn materialize(&self, rows: usize, stride: usize) -> CycleMajor {
        self.materialize_then(rows, stride, |_, _| ()).0
    }

    fn materialize_then<B: Send>(&self, rows: usize, stride: usize, after: impl Fn(usize, &RowSegment) -> B + Sync) -> (CycleMajor, Vec<B>) {
        let (tr, mf, b) = (self.src.trace, self.src.mf, self.block);
        CycleMajor::build_with_then(rows, stride, |row| self.count(row), |row| Walk::<C, NQ>::at(tr, mf, row * b), |walk, row, w| self.row_walk(walk, row, w), after, self.tail())
    }

    /// The pair messages directly from the trace. In the block of rows 2m, 2m+1, a cell's even
    /// value is fold(start) + its even write terms, its odd value fold(start) + sum of the even
    /// writes' fold(inc) + its odd write terms; a cell absent from a half has ra = 0 there and
    /// the same formula gives its constant value. Equal, value for value, to the stored rows.
    ///
    /// Padding-aware: the passes read the pairs up to the tail's and add the tail's pairs in closed
    /// form (`tail_message`).
    fn message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]> {
        let mut q = if s1 { self.message_impl::<true>(terms, e) } else { self.message_impl::<false>(terms, e) };
        for (a, b) in q.iter_mut().zip(self.tail_message(terms, e, s1)) {
            for x in 0..3 {
                a[x] += b[x];
            }
        }
        q
    }
}

/// A block's pair sum, as unreduced products reduced once per block (register virtual rounds
/// 1.08x on the M4 at 2^24).
#[derive(Clone, Copy, Default)]
struct PairSum(crate::eq::Acc);

impl PairSum {
    #[inline(always)]
    fn madd(&mut self, a: K, b: K) {
        jolt_algebra::Accumulator::fmadd(&mut self.0, a, b);
    }

    #[inline(always)]
    fn get(self) -> K {
        jolt_algebra::Accumulator::reduce(self.0)
    }
}

/// Lane l of group g is f(4g + l) for 4g + l < NT, zero beyond.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline(always)]
fn lanes<const NT: usize>(g: usize, f: impl Fn(usize) -> K) -> crate::simd::V4 {
    crate::simd::V4::from_lanes(std::array::from_fn(|l| if 4 * g + l < NT { V::of(f(4 * g + l)) } else { V::zero() }))
}

/// `products` with term t in lane t mod 4 of group t / 4 (LG groups): S0 += ra_e ve, S1 += ra_o
/// vo, S_inf += (ra_e + ra_o)(ve + vo) lane by lane, `qs[t]` the value slot of term t.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline(always)]
fn products4<const C: usize, const NT: usize, const NQ: usize, const S1: bool, const LG: usize>(
    s: &mut [[crate::simd::Wide4; LG]; 3],
    qs: &[usize; NT],
    ra: &[[std::mem::MaybeUninit<[K; NT]>; C]; 2],
    in_h: [CellSetOf<C>; 2],
    col: usize,
    ve: &[K; NQ],
    vo: &[K; NQ],
) where
    Cells<C>: CellCount,
{
    let (ie, io) = (in_h[0].has(col), in_h[1].has(col));
    // SAFETY: ra[h][col] is set exactly when cell `col` is in in_h[h].
    let (re, ro) = unsafe { (ie.then(|| ra[0][col].assume_init_ref()), io.then(|| ra[1][col].assume_init_ref())) };
    for g in 0..LG {
        let (ve4, vo4) = (lanes::<NT>(g, |t| ve[qs[t]]), lanes::<NT>(g, |t| vo[qs[t]]));
        let vs4 = ve4.add(vo4);
        match (re, ro) {
            (Some(re), Some(ro)) => {
                let (re4, ro4) = (lanes::<NT>(g, |t| re[t]), lanes::<NT>(g, |t| ro[t]));
                s[0][g].madd2(re4, ve4);
                if S1 {
                    s[1][g].madd2(ro4, vo4);
                }
                s[2][g].madd2(re4.add(ro4), vs4);
            }
            (Some(re), None) => {
                let re4 = lanes::<NT>(g, |t| re[t]);
                s[0][g].madd2(re4, ve4);
                s[2][g].madd2(re4, vs4);
            }
            (None, Some(ro)) => {
                let ro4 = lanes::<NT>(g, |t| ro[t]);
                if S1 {
                    s[1][g].madd2(ro4, vo4);
                }
                s[2][g].madd2(ro4, vs4);
            }
            (None, None) => unreachable!(),
        }
    }
}

/// Add one cell's products to the pair sums: S0 += ra_e ve, S1 += ra_o vo, S_inf += (ra_e + ra_o)
/// (ve + vo), with ra = 0 in a half the cell is absent from (those products are skipped).
#[inline(always)]
fn products<const C: usize, const NT: usize, const NQ: usize, const S1: bool>(
    s: &mut [[PairSum; 3]; NT],
    terms: &[(usize, usize, usize); NT],
    ra: &[[std::mem::MaybeUninit<[K; NT]>; C]; 2],
    in_h: [CellSetOf<C>; 2],
    col: usize,
    ve: &[K; NQ],
    vo: &[K; NQ],
) where
    Cells<C>: CellCount,
{
    let (ie, io) = (in_h[0].has(col), in_h[1].has(col));
    // SAFETY: ra[h][col] is set exactly when cell `col` is in in_h[h].
    let (re, ro) = unsafe { (ie.then(|| ra[0][col].assume_init_ref()), io.then(|| ra[1][col].assume_init_ref())) };
    for t in 0..NT {
        let q = terms[t].2;
        let vs = ve[q] + vo[q];
        match (re, ro) {
            (Some(re), Some(ro)) => {
                s[t][0].madd(re[t], ve[q]);
                if S1 {
                    s[t][1].madd(ro[t], vo[q]);
                }
                s[t][2].madd(re[t] + ro[t], vs);
            }
            (Some(re), None) => {
                s[t][0].madd(re[t], ve[q]);
                s[t][2].madd(re[t], vs);
            }
            (None, Some(ro)) => {
                if S1 {
                    s[t][1].madd(ro[t], vo[q]);
                }
                s[t][2].madd(ro[t], vs);
            }
            (None, None) => unreachable!(),
        }
    }
}

/// Sum per-task message parts.
fn sum_parts<const NT: usize>(parts: Vec<[[K; 3]; NT]>) -> Vec<[K; 3]> {
    let mut total = [[zero(); 3]; NT];
    for g in parts {
        for t in 0..NT {
            for x in 0..3 {
                total[t][x] += g[t][x];
            }
        }
    }
    total.to_vec()
}

impl<const C: usize, const NT: usize, const NQ: usize> RowsLevel<'_, C, NT, NQ>
where
    Cells<C>: CellCount,
{
    /// The first round's message (level 0, one cycle per row) in closed form. With w_t(p) the
    /// weight of port p in term t's address slot (comb[t][1 << p]) and F_q the fold of value
    /// slot q, a cycle's cells contribute sum_p w_t(p) F_q(prev_p) (ports on one cell share its
    /// value, and comb adds their weights), so for the pair (2m, 2m+1):
    ///   S0 = sum_p w_t(p) F_q(prev_p(2m)),   S1 = sum_p w_t(p) F_q(prev_p(2m + 1)),
    /// and in S_inf = sum_cells (ra_e + ra_o)(v_e + v_o) only the cell written at 2m changes
    /// value (v_e + v_o = F_q(inc(2m))), with ra_e + ra_o = comb[t][ports on it at 2m] +
    /// comb[t][ports on it at 2m + 1]. Equal to the general pair messages, value for value.
    #[allow(clippy::needless_range_loop)]
    fn message_cycles<const S1: bool>(&self, terms: &[(usize, usize, usize); NT], e: &[Vec<K>]) -> Vec<[K; 3]> {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        if NT <= 4 {
            return self.message_cycles4::<S1, 1>(terms, e);
        } else if NT <= 8 {
            return self.message_cycles4::<S1, 2>(terms, e);
        }
        let (tr, comb, mf) = (self.src.trace, &self.src.comb, self.src.mf);
        let pw: [[Mul; PORTS]; NT] = std::array::from_fn(|t| [1, 2, 4].map(|mask| Mul::new(comb[t][mask])));
        // sum_p w_t(p) F_q(prev_p) at a cycle with ports `a`, one reduction.
        let ports_sum = |fr: &[[K; NQ]; C], a: &[usize; PORTS], t: usize| -> V {
            let q = terms[t].2;
            let mut s = Wide::zero();
            for p in 0..PORTS {
                s.madd(&pw[t][p], V::of(fr[a[p]][q]));
            }
            s.reduced()
        };
        let parts: Vec<[[K; 3]; NT]> = tasks(tr.tail.div_ceil(2), 2)
            .map(|(lo, hi)| {
                let mut walk = Walk::<C, NQ>::at(tr, mf, 2 * lo);
                // The task's eq-weighted sums stay unreduced (one reduction each at the end).
                let mut g = [[Wide::zero(); 3]; NT];
                for m in lo..hi {
                    let (a0, a1) = (tr.ports(2 * m), tr.ports(2 * m + 1));
                    let w: [Mul; NT] = std::array::from_fn(|t| Mul::new(e[terms[t].0][m]));
                    for t in 0..NT {
                        g[t][0].madd(&w[t], ports_sum(&walk.folded, &a0, t));
                    }
                    let inc0 = tr.inc[2 * m];
                    if inc0 != 0 {
                        let c = a0[WRITE];
                        let f = mf.fold::<NQ>(inc0);
                        let (m0, m1) = (mask_of(&a0, c), mask_of(&a1, c));
                        for t in 0..NT {
                            let q = terms[t].2;
                            g[t][2].madd(&w[t], mul(V::of(comb[t][m0]).add(V::of(comb[t][m1])), V::of(f[q])));
                        }
                        walk.write(c, inc0, &f);
                    }
                    if S1 {
                        for t in 0..NT {
                            g[t][1].madd(&w[t], ports_sum(&walk.folded, &a1, t));
                        }
                    }
                    let inc1 = tr.inc[2 * m + 1];
                    if inc1 != 0 {
                        walk.write(a1[WRITE], inc1, &mf.fold::<NQ>(inc1));
                    }
                }
                g.map(|x| x.map(Wide::get))
            })
            .collect();
        sum_parts(parts)
    }

    /// `message_cycles` with the terms in the lanes of LG ZMM registers (at most 4 LG terms).
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    fn message_cycles4<const S1: bool, const LG: usize>(&self, terms: &[(usize, usize, usize); NT], e: &[Vec<K>]) -> Vec<[K; 3]> {
        use crate::simd::{mul4, Mul4, Wide4, V4};
        let (tr, comb, mf) = (self.src.trace, &self.src.comb, self.src.mf);
        let qs: [usize; NT] = std::array::from_fn(|t| terms[t].2);
        let pw: [[Mul4; LG]; PORTS] = std::array::from_fn(|p| std::array::from_fn(|g| Mul4::of(lanes::<NT>(g, |t| comb[t][1 << p]))));
        // sum_p w_t(p) F_q(prev_p) at a cycle with ports `a`, term lanes of group g, one reduction.
        let ports_sum = |fr: &[[K; NQ]; C], a: &[usize; PORTS], g: usize| -> V4 {
            let mut s = Wide4::zero();
            for p in 0..PORTS {
                s.madd(&pw[p][g], lanes::<NT>(g, |t| fr[a[p]][qs[t]]));
            }
            s.reduced()
        };
        let parts: Vec<[[K; 3]; NT]> = tasks(tr.tail.div_ceil(2), 2)
            .map(|(lo, hi)| {
                let mut walk = Walk::<C, NQ>::at(tr, mf, 2 * lo);
                let mut acc = [[Wide4::zero(); LG]; 3];
                for m in lo..hi {
                    let (a0, a1) = (tr.ports(2 * m), tr.ports(2 * m + 1));
                    let w: [Mul4; LG] = std::array::from_fn(|g| Mul4::of(lanes::<NT>(g, |t| e[terms[t].0][m])));
                    for g in 0..LG {
                        acc[0][g].madd(&w[g], ports_sum(&walk.folded, &a0, g));
                    }
                    let inc0 = tr.inc[2 * m];
                    if inc0 != 0 {
                        let c = a0[WRITE];
                        let f = mf.fold::<NQ>(inc0);
                        let (m0, m1) = (mask_of(&a0, c), mask_of(&a1, c));
                        for g in 0..LG {
                            acc[2][g].madd(&w[g], mul4(lanes::<NT>(g, |t| comb[t][m0] + comb[t][m1]), lanes::<NT>(g, |t| f[qs[t]])));
                        }
                        walk.write(c, inc0, &f);
                    }
                    if S1 {
                        for g in 0..LG {
                            acc[1][g].madd(&w[g], ports_sum(&walk.folded, &a1, g));
                        }
                    }
                    let inc1 = tr.inc[2 * m + 1];
                    if inc1 != 0 {
                        walk.write(a1[WRITE], inc1, &mf.fold::<NQ>(inc1));
                    }
                }
                let r = acc.map(|x| x.map(|y| y.reduced().lanes()));
                std::array::from_fn(|t| std::array::from_fn(|x| r[x][t / 4][t % 4].get()))
            })
            .collect();
        sum_parts(parts)
    }

    fn message_impl<const S1: bool>(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>]) -> Vec<[K; 3]> {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        if NT <= 4 {
            return self.message_impl4::<S1, 1>(terms, e);
        } else if NT <= 8 {
            return self.message_impl4::<S1, 2>(terms, e);
        }
        use std::mem::MaybeUninit;
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        let terms: [(usize, usize, usize); NT] = terms.try_into().expect("term count");
        assert!(terms.iter().enumerate().all(|(t, &(_, a, q))| a == t && q < NQ), "register layout");
        if b == 1 {
            return self.message_cycles::<S1>(&terms, e);
        }
        let parts: Vec<[[K; 3]; NT]> = tasks(tr.tail.div_ceil(2 * b), 2 * b)
            .map(|(lo, hi)| {
                let mut walk = Walk::<C, NQ>::at(tr, mf, 2 * lo * b);
                let mut g = [[zero(); 3]; NT];
                for m in lo..hi {
                    // Per cell and half: ra and write terms, set on first use (masks `in_h`,
                    // `wr_h`); the sum of the even writes' fold(inc) (set with `wr_0`); the
                    // folded word at the block start.
                    let mut ra: [[MaybeUninit<[K; NT]>; C]; 2] = [[const { MaybeUninit::uninit() }; C]; 2];
                    let mut wv: [[MaybeUninit<[K; NQ]>; C]; 2] = [[const { MaybeUninit::uninit() }; C]; 2];
                    let mut finc: [MaybeUninit<[K; NQ]>; C] = [const { MaybeUninit::uninit() }; C];
                    let mut start: [MaybeUninit<[K; NQ]>; C] = [const { MaybeUninit::uninit() }; C];
                    let (mut touched, mut in_h, mut wr_h): (CellSetOf<C>, [CellSetOf<C>; 2], [CellSetOf<C>; 2]) = Default::default();
                    for c in 0..2 * b {
                        let u = 2 * m * b + c;
                        let (half, cc) = (c / b, c % b);
                        let a = tr.ports(u);
                        for p in 0..PORTS {
                            let col = a[p];
                            if !touched.has(col) {
                                touched.insert(col);
                                start[col].write(walk.folded[col]);
                            }
                            if (p > 0 && a[0] == a[p]) || (p > 1 && a[1] == a[p]) {
                                continue;
                            }
                            let wc = &self.wcomb[cc * 8 + mask_of(&a, col)];
                            if !in_h[half].has(col) {
                                in_h[half].insert(col);
                                ra[half][col].write(*wc);
                            } else {
                                // SAFETY: set on this half's first use of the cell (in_h).
                                let acc = unsafe { ra[half][col].assume_init_mut() };
                                for t in 0..NT {
                                    acc[t] += wc[t];
                                }
                            }
                        }
                        let inc = tr.inc[u];
                        if inc != 0 {
                            let col = a[WRITE];
                            let sw = self.suffix[cc];
                            let f = mf.fold::<NQ>(inc);
                            if half == 0 || sw != zero() {
                                let term: [K; NQ] = std::array::from_fn(|q| sw * f[q]);
                                if !wr_h[half].has(col) {
                                    wr_h[half].insert(col);
                                    wv[half][col].write(term);
                                    if half == 0 {
                                        finc[col].write(f);
                                    }
                                } else {
                                    // SAFETY: set on this half's first write to the cell (wr_h).
                                    let acc = unsafe { wv[half][col].assume_init_mut() };
                                    for q in 0..NQ {
                                        acc[q] += term[q];
                                    }
                                    if half == 0 {
                                        let fi = unsafe { finc[col].assume_init_mut() };
                                        for q in 0..NQ {
                                            fi[q] += f[q];
                                        }
                                    }
                                }
                            }
                            walk.write(col, inc, &f);
                        }
                    }
                    let mut s = [[PairSum::default(); 3]; NT];
                    while let Some(col) = touched.pop() {
                        // SAFETY: each read below is guarded by the mask that records its write.
                        let fs = unsafe { start[col].assume_init() };
                        let mut ve = fs;
                        let mut vo = fs;
                        if wr_h[0].has(col) {
                            let (w0, fi) = unsafe { (wv[0][col].assume_init_ref(), finc[col].assume_init_ref()) };
                            for q in 0..NQ {
                                ve[q] += w0[q];
                                vo[q] += fi[q];
                            }
                        }
                        if wr_h[1].has(col) {
                            let w1 = unsafe { wv[1][col].assume_init_ref() };
                            for q in 0..NQ {
                                vo[q] += w1[q];
                            }
                        }
                        products::<C, NT, NQ, S1>(&mut s, &terms, &ra, in_h, col, &ve, &vo);
                    }
                    for t in 0..NT {
                        let w = e[terms[t].0][m];
                        for x in 0..3 {
                            if x != 1 || S1 {
                                g[t][x] += w * s[t][x].get();
                            }
                        }
                    }
                }
                g
            })
            .collect();
        sum_parts(parts)
    }


    /// `message_impl` with the terms in the lanes of LG ZMM registers (at most 4 LG terms): each
    /// cell's products and each block's weighting are one ZMM product per sum and group instead
    /// of one per term.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    fn message_impl4<const S1: bool, const LG: usize>(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>]) -> Vec<[K; 3]> {
        use crate::simd::{Mul4, Wide4};
        use std::mem::MaybeUninit;
        let (b, tr, mf) = (self.block, self.src.trace, self.src.mf);
        let terms: [(usize, usize, usize); NT] = terms.try_into().expect("term count");
        assert!(terms.iter().enumerate().all(|(t, &(_, a, q))| a == t && q < NQ), "register layout");
        if b == 1 {
            return self.message_cycles::<S1>(&terms, e);
        }
        let qs: [usize; NT] = std::array::from_fn(|t| terms[t].2);
        let parts: Vec<[[K; 3]; NT]> = tasks(tr.tail.div_ceil(2 * b), 2 * b)
            .map(|(lo, hi)| {
                let mut walk = Walk::<C, NQ>::at(tr, mf, 2 * lo * b);
                let mut g4 = [[Wide4::zero(); LG]; 3];
                for m in lo..hi {
                    // Per cell and half: ra and write terms, set on first use (masks `in_h`,
                    // `wr_h`); the sum of the even writes' fold(inc) (set with `wr_0`); the
                    // folded word at the block start.
                    let mut ra: [[MaybeUninit<[K; NT]>; C]; 2] = [[const { MaybeUninit::uninit() }; C]; 2];
                    let mut wv: [[MaybeUninit<[K; NQ]>; C]; 2] = [[const { MaybeUninit::uninit() }; C]; 2];
                    let mut finc: [MaybeUninit<[K; NQ]>; C] = [const { MaybeUninit::uninit() }; C];
                    let mut start: [MaybeUninit<[K; NQ]>; C] = [const { MaybeUninit::uninit() }; C];
                    let (mut touched, mut in_h, mut wr_h): (CellSetOf<C>, [CellSetOf<C>; 2], [CellSetOf<C>; 2]) = Default::default();
                    for c in 0..2 * b {
                        let u = 2 * m * b + c;
                        let (half, cc) = (c / b, c % b);
                        let a = tr.ports(u);
                        for p in 0..PORTS {
                            let col = a[p];
                            if !touched.has(col) {
                                touched.insert(col);
                                start[col].write(walk.folded[col]);
                            }
                            if (p > 0 && a[0] == a[p]) || (p > 1 && a[1] == a[p]) {
                                continue;
                            }
                            let wc = &self.wcomb[cc * 8 + mask_of(&a, col)];
                            if !in_h[half].has(col) {
                                in_h[half].insert(col);
                                ra[half][col].write(*wc);
                            } else {
                                // SAFETY: set on this half's first use of the cell (in_h).
                                let acc = unsafe { ra[half][col].assume_init_mut() };
                                for t in 0..NT {
                                    acc[t] += wc[t];
                                }
                            }
                        }
                        let inc = tr.inc[u];
                        if inc != 0 {
                            let col = a[WRITE];
                            let sw = self.suffix[cc];
                            let f = mf.fold::<NQ>(inc);
                            if half == 0 || sw != zero() {
                                let term: [K; NQ] = std::array::from_fn(|q| sw * f[q]);
                                if !wr_h[half].has(col) {
                                    wr_h[half].insert(col);
                                    wv[half][col].write(term);
                                    if half == 0 {
                                        finc[col].write(f);
                                    }
                                } else {
                                    // SAFETY: set on this half's first write to the cell (wr_h).
                                    let acc = unsafe { wv[half][col].assume_init_mut() };
                                    for q in 0..NQ {
                                        acc[q] += term[q];
                                    }
                                    if half == 0 {
                                        let fi = unsafe { finc[col].assume_init_mut() };
                                        for q in 0..NQ {
                                            fi[q] += f[q];
                                        }
                                    }
                                }
                            }
                            walk.write(col, inc, &f);
                        }
                    }
                    let mut s = [[Wide4::zero(); LG]; 3];
                    while let Some(col) = touched.pop() {
                        // SAFETY: each read below is guarded by the mask that records its write.
                        let fs = unsafe { start[col].assume_init() };
                        let mut ve = fs;
                        let mut vo = fs;
                        if wr_h[0].has(col) {
                            let (w0, fi) = unsafe { (wv[0][col].assume_init_ref(), finc[col].assume_init_ref()) };
                            for q in 0..NQ {
                                ve[q] += w0[q];
                                vo[q] += fi[q];
                            }
                        }
                        if wr_h[1].has(col) {
                            let w1 = unsafe { wv[1][col].assume_init_ref() };
                            for q in 0..NQ {
                                vo[q] += w1[q];
                            }
                        }
                        products4::<C, NT, NQ, S1, LG>(&mut s, &qs, &ra, in_h, col, &ve, &vo);
                    }
                    for g in 0..LG {
                        let w = Mul4::of(lanes::<NT>(g, |t| e[terms[t].0][m]));
                        for x in 0..3 {
                            if x != 1 || S1 {
                                g4[x][g].madd(&w, s[x][g].reduced());
                            }
                        }
                    }
                }
                let r = g4.map(|a| a.map(|y| y.reduced().lanes()));
                std::array::from_fn(|t| std::array::from_fn(|x| r[x][t / 4][t % 4].get()))
            })
            .collect();
        sum_parts(parts)
    }
}

/// Dense extra terms: (cycle point, x(t) for every cycle).
type Extras = Vec<(usize, Vec<K>)>;

/// A dense extra term x(t) = f(inc_t) over the cycles, with the first cycle round's pair sums
/// (sum_p eq(tau[1..], p) x(2p), sum_p eq(tau[1..], p) x(2p + 1)) from the same pass: eq(tau[1..], p)
/// splits as lo(p_lo) hi(p_hi), so each block of pairs sharing p_hi sums its lo-weighted entries
/// and is scaled once. Padding-aware: x is 0 from `live` on (zero increments), and is stored up to
/// there in whole blocks and [`sparse::EXTRA_CHUNK`]s (the cycle rounds read it so).
fn extra_with_sums(f: &WordFold, inc: &[u64], tau: &[K], live: usize) -> (Vec<K>, (K, K)) {
    let t = inc.len();
    assert!(t == 1 << tau.len() && !tau.is_empty());
    let rest = &tau[1..];
    let split = rest.len() / 2;
    let (lo, hi) = (eq_table(&rest[..split]), eq_table(&rest[split..]));
    let blk = 2 * lo.len();
    let chunk = blk.max(super::sparse::EXTRA_CHUNK);
    let stored = live.next_multiple_of(chunk).max(chunk).min(t);
    let mut x: Vec<K> = crate::pool::storage(stored);
    let sums = x.spare_capacity_mut()[..stored]
        .par_chunks_mut(blk)
        .zip(hi.par_iter())
        .enumerate()
        .map(|(h, (o, &eh))| {
            let (mut a, mut b) = (Wide::zero(), Wide::zero());
            for (l, (pair, &el)) in o.chunks_exact_mut(2).zip(&lo).enumerate() {
                let u = h * blk + 2 * l;
                let (x0, x1) = (f.fold(inc[u]), f.fold(inc[u + 1]));
                pair[0].write(x0);
                pair[1].write(x1);
                a.madd2(V::of(el), V::of(x0));
                b.madd2(V::of(el), V::of(x1));
            }
            (eh * a.get(), eh * b.get())
        })
        .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1));
    // SAFETY: the blocks cover the stored entries, each written once above.
    unsafe { x.set_len(stored) };
    (x, sums)
}

/// Run the cycle rounds with the first `virt` built from the trace, for the shapes with a
/// specialized row builder; `None` otherwise.
#[allow(clippy::too_many_arguments)]
fn rounds_from_trace<P: ProverTr + ?Sized, const C: usize>(
    tr: &mut P,
    trace: &Trace<C>,
    comb: &[[K; 8]],
    mf: &MultiFold,
    lay: &Layout,
    cycle: &[&[K]],
    scale: &[K],
    extras: &mut Option<Vec<(usize, Vec<K>)>>,
    first: &mut Option<Vec<(K, K)>>,
    claims: &Option<Vec<K>>,
    virt: usize,
) -> Option<(Vec<K>, CycleMajor)>
where
    Cells<C>: CellCount,
{
    macro_rules! shapes {
        ($(($nt:literal, $nq:literal)),*) => {
            match (comb.len(), lay.folds.len()) {
                $(($nt, $nq) => {
                    let rows = Rows::<C, $nt, $nq> { trace, comb: comb.try_into().unwrap(), mf };
                    Some(cycle_rounds_from(tr, &rows, virt, lay.stride(), lay, cycle, scale, extras.take().unwrap(), first.take(), claims.clone(), grind_bits(CYCLE_LOSS)))
                })*
                _ => None,
            }
        };
    }
    shapes!((1, 1), (2, 2), (3, 3), (4, 4), (4, 3), (6, 6))
}

/// [RA1, RA2, WA](k, r) for every cell k: bucketed sums of eq(r, t). Padding-aware: the blocks of
/// cycles inside the halted tail are not read; their eq mass goes to the tail's ports.
fn address_mles<const C: usize>(trace: &Trace<C>, r: &[K]) -> [Vec<K>; 3] {
    let lo_vars = r.len() / 2;
    let lo = eq_table(&r[..lo_vars]);
    let hi = eq_table_par(&r[lo_vars..]);
    let w = lo.len();
    let live = trace.tail.div_ceil(w);
    // Per task a heap accumulator of the 3 C sums and a heap row of one block's bucket sums: no C-sized value crosses
    // rayon's split recursion. The map/reduce over [[K; C]; 3] values it replaces put several such values in every
    // recursion frame (the folder inlined there): over 1 MiB of worker stack at n = 20, C = 128, and an overflow of
    // the 2 MiB rayon worker stack at n = 26 (G5). The sums are the same field values (exact addition).
    let add = |mut a: Vec<K>, b: Vec<K>| {
        for (x, y) in a.iter_mut().zip(&b) {
            *x += *y;
        }
        a
    };
    let acc = hi[..live]
        .par_iter()
        .enumerate()
        .fold(
            || (vec![zero(); PORTS * C], vec![zero(); PORTS * C]),
            |(mut acc, mut b), (h, &eh)| {
                b.fill(zero());
                for (l, &el) in lo.iter().enumerate() {
                    let a = trace.ports(h * w + l);
                    for s in 0..PORTS {
                        b[s * C + a[s]] += el;
                    }
                }
                for (x, y) in acc.iter_mut().zip(&b) {
                    *x += eh * *y;
                }
                (acc, b)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(|| vec![zero(); PORTS * C], add);
    let mut sums: [Vec<K>; 3] = std::array::from_fn(|s| acc[s * C..(s + 1) * C].to_vec());
    if live < hi.len() {
        let (mass, a) = (crate::eq::hole_mass(&hi, live..hi.len()), trace.ports(trace.len() - 1));
        for s in 0..PORTS {
            sums[s][a[s]] += mass;
        }
    }
    sums
}

/// Read/write-checking values sent at (r_k, r_t).
struct Opened {
    /// Val_o(r_k, r_t) per value point.
    val: Vec<K>,
    /// Inc_reg(o, r_t) per write point.
    inc: Vec<K>,
    /// RA1, RA2, WA at (r_k, r_t), for the ports some claim reads.
    addr: [Option<K>; PORTS],
}

fn output(bits: &Bits, plan: &Plan, r_t: Vec<K>, r_k: Vec<K>, o: Opened, ve: ValEval) -> RegOut {
    let inc = |nu: &[K], r: &[K], value: K| Claim { poly: Poly::Committed(Component::IncReg), point: [nu, r].concat(), value };
    let addr = |b: &Vec<usize>, point: &[K], value: K| EqAddrClaim { bits: b.clone(), rho: r_k.clone(), point: point.to_vec(), value };
    let mut mosaic: Vec<Claim> = plan.write.iter().zip(&o.inc).map(|(&q, &v)| inc(plan.value[q], &r_t, v)).collect();
    mosaic.extend(plan.value.iter().zip(&ve.inc).map(|(nu, &v)| inc(nu, &ve.r_val, v)));
    let mut addrs: Vec<EqAddrClaim> =
        bits.0.iter().zip(o.addr).filter_map(|(b, v)| v.map(|v| addr(b, &r_t, v))).collect();
    addrs.push(addr(&bits.0[WRITE], &ve.r_val, ve.addr));
    TwistOutput { mosaic, addr: addrs, val: o.val, r_t, r_k, r_val: ve.r_val }
}

/// Prover of kind 0 (64 cells). `trace` supplies ra1, ra2, wa and inc_reg (T = 2^n cycles); Val
/// comes from M0 and the increments alone, never from the read values. `circuit` names the
/// address columns (6 bits each).
pub fn prove<P: ProverTr + ?Sized>(tr: &mut P, circuit: &Circuit, trace: &TraceColumns, inputs: &[Claim]) -> Result<RegOut> {
    let n = trace.len().trailing_zeros() as usize;
    prove_with(tr, circuit, trace, inputs, Some(virtual_rounds(n)), true)
}

/// Prover of kind 1 (128 cells, M0 = 0; J8.4): [`prove`] with 7-bit address columns.
pub fn prove_k1<P: ProverTr + ?Sized>(tr: &mut P, circuit: &Circuit, trace: &TraceColumns, inputs: &[Claim]) -> Result<RegOut> {
    prove_k1_columns(tr, circuit, trace.into(), inputs)
}

/// [`prove_k1`] on any trace's register columns (the Jolt mode's `TraceJ`: the stage, J4g).
pub fn prove_k1_columns<P: ProverTr + ?Sized>(tr: &mut P, circuit: &Circuit, trace: RegisterColumns<'_>, inputs: &[Claim]) -> Result<RegOut> {
    let n = trace.len().trailing_zeros() as usize;
    prove_file(tr, &KIND1, Bits::new(circuit, LOG_CELLS_K1)?, trace, inputs, Some(virtual_rounds(n)), true)
}

/// [`prove_k1`] with the z columns of the address bits [ra1, ra2, wa] (7 each, low bit first)
/// given directly instead of a circuit's segments: a test entry point until the kind-1 CPU circuit's register
/// segments are wired (J4k), then dropped.
#[doc(hidden)]
pub fn prove_k1_bits<P: ProverTr + ?Sized>(tr: &mut P, bits: [Vec<usize>; 3], trace: &TraceColumns, inputs: &[Claim]) -> Result<RegOut> {
    let n = trace.len().trailing_zeros() as usize;
    prove_file(tr, &KIND1, Bits::of(bits, LOG_CELLS_K1)?, trace.into(), inputs, Some(virtual_rounds(n)), true)
}

/// Kind 0's prover with `virt` virtual cycle rounds (see `prove_file`).
fn prove_with<P: ProverTr + ?Sized>(
    tr: &mut P,
    circuit: &Circuit,
    columns: &TraceColumns,
    inputs: &[Claim],
    virt: Option<usize>,
    track: bool,
) -> Result<RegOut> {
    prove_file(tr, &KIND0, Bits::new(circuit, LOG_CELLS)?, columns.into(), inputs, virt, track)
}

/// The prover over `file`'s C cells with `virt` virtual cycle rounds, or the generic stored path
/// for `None`; with `track`, round messages take q(1) from the per-point claims. Every choice
/// gives the same proof.
fn prove_file<P: ProverTr + ?Sized, const C: usize>(
    tr: &mut P,
    file: &RegFile<C>,
    bits: Bits,
    columns: RegisterColumns<'_>,
    inputs: &[Claim],
    virt: Option<usize>,
    track: bool,
) -> Result<RegOut>
where
    Cells<C>: CellCount,
{
    if columns.ports.len() != columns.len() {
        return Err(Error::Witness(PORTS_AND_INC_LENGTHS));
    }
    let plan = Plan::new(inputs)?;
    let n = plan.cycle[0].len();
    if columns.len() != 1 << n {
        return Err(Error::Witness("register Twist trace length"));
    }
    let mut ph = Phases::new("register twist");
    tr.grind(grind_bits(GAMMA_LOSS));
    let g = tr.challenges(inputs.len());
    let weights = plan.weights(&g);
    let (nt, nq) = (plan.terms.len(), plan.value.len());
    if std::env::var_os("BINARY_JOLT_TWIST_TRACE").is_some() {
        eprintln!("[register twist] shape: terms={nt} values={nq} points={} claims={}", plan.cycle.len(), inputs.len());
    }
    let folds: Vec<WordFold> = plan.value.iter().map(|o| WordFold::at(o)).collect();
    // Term tau = (j, q) has address slot tau: sum_ports weight * indicator, and value slot q.
    let lay = Layout {
        ra: nt,
        folds: folds.iter().collect(),
        terms: plan.terms.iter().enumerate().map(|(tau, &(j, q))| (j, tau, q)).collect(),
    };
    // comb[tau][mask]: the slot value for an access pattern (bit s: the cell is port s's address).
    let comb: Vec<[K; 8]> = weights
        .iter()
        .map(|w| std::array::from_fn(|mask| (0..PORTS).filter(|s| mask >> s & 1 == 1).fold(zero(), |a, s| a + w[s])))
        .collect();

    let trace = Trace::of(columns, file).ok_or(Error::Witness(file.outside))?;
    ph.mark("trace");
    let mf = MultiFold::new(&lay.folds);
    // Dense increment terms: per cycle point with writes, sum_{Wv claims there} gamma_i Inc_{o_i}(t)
    // (sum_k WA(k, t) = 1).
    // The first-round sums are computed here for every path; the stored path below (`cycle_rounds`)
    // ignores them and recomputes its round 0.
    let (extras, first): (Extras, Vec<(K, K)>) = (0..plan.cycle.len())
        .filter_map(|j| {
            let mut wsum = vec![zero(); 64];
            let mut any = false;
            for (&(port, cj, q, _), &gi) in plan.claims.iter().zip(&g) {
                if port == WRITE && cj == j {
                    any = true;
                    for (x, e) in wsum.iter_mut().zip(eq_table(plan.value[q])) {
                        *x += gi * e;
                    }
                }
            }
            any.then(|| {
                let (x, sums) = extra_with_sums(&WordFold::new(&wsum), &trace.inc, plan.cycle[j], trace.tail);
                ((j, x), sums)
            })
        })
        .unzip();
    ph.mark("level 0");
    let scale = vec![one(); nt];
    let mut extras = Some(extras);
    // Per cycle point, the batched claim of its part (the honest inputs' sums).
    let mut claims = vec![zero(); plan.cycle.len()];
    for (&(_, j, _, _), (&gi, &v)) in plan.claims.iter().zip(g.iter().zip(&plan.values)) {
        claims[j] += gi * v;
    }
    let claims = track.then_some(claims);
    let mut first = Some(first);
    let fast = virt.and_then(|v| rounds_from_trace(tr, &trace, &comb, &mf, &lay, &plan.cycle, &scale, &mut extras, &mut first, &claims, v));
    let (r_t, m) = if let Some(out) = fast {
        out
    } else {
        // Other shapes: store level 0, one entry per distinct cell of {ra1, ra2, wa}.
        let count = |u: usize| {
            let a = trace.ports(u);
            1 + (a[1] != a[0]) as usize + (a[2] != a[0] && a[2] != a[1]) as usize
        };
        let m = CycleMajor::build_with(trace.len(), lay.stride(), count, |u| trace.regs_at(u), |regs, u, w| {
            let (a, inc) = (trace.ports(u), trace.inc[u]);
            let mut cols = [(a[0], regs[a[0]]), (a[1], regs[a[1]]), (a[2], regs[a[2]])];
            cols.sort_unstable_by_key(|x| x.0);
            for j in 0..PORTS {
                let (col, prev) = cols[j];
                if j > 0 && cols[j - 1].0 == col {
                    continue;
                }
                let mask = mask_of(&a, col);
                let next = if col == a[WRITE] { prev ^ inc } else { prev };
                w.push(Meta { prev, next, col: col as u32 }, |s| if s < nt { comb[s][mask] } else { folds[s - nt].fold(prev) });
            }
            regs[a[WRITE]] ^= inc;
        });
        cycle_rounds(tr, m, &lay, &plan.cycle, &scale, extras.take().unwrap(), claims, grind_bits(CYCLE_LOSS))
    };
    ph.mark("cycle rounds");

    // Address rounds over the C cells.
    let ports = address_mles(&trace, &r_t);
    let write_folds: Vec<&WordFold> = plan.write.iter().map(|&q| &folds[q]).collect();
    let inc_rt = if write_folds.is_empty() { vec![] } else { word_mle_multi(&r_t, |u| trace.inc[u], &MultiFold::new(&write_folds), trace.tail) };
    let coeff: Vec<Vec<K>> = weights
        .iter()
        .map(|w| (0..C).map(|k| (0..PORTS).fold(zero(), |a, s| a + w[s] * ports[s][k])).collect())
        .collect();
    let mut vals = vec![vec![zero(); C]; nq];
    for (q, f) in folds.iter().enumerate() {
        for &(k, v) in file.init {
            vals[q][k] = f.fold(v);
        }
    }
    let (ks, metas) = m.into_row();
    for (e, meta) in ks.chunks(lay.stride()).zip(&metas) {
        let k = meta.col as usize;
        debug_assert!((0..nt).all(|tau| e[tau] == coeff[tau][k]));
        for q in 0..nq {
            vals[q][k] = e[nt + q];
        }
    }
    let e_r: Vec<K> = plan.cycle.iter().map(|t| eq_eval(t, &r_t)).collect();
    let lin = plan
        .claims
        .iter()
        .zip(&g)
        .filter(|((port, ..), _)| *port == WRITE)
        .fold(zero(), |a, (&(_, j, q, _), &gi)| a + gi * e_r[j] * inc_rt[plan.write_index(q)]);
    let quad = Quadratic {
        vecs: [ports.to_vec(), coeff, vals].concat(),
        prods: plan.terms.iter().enumerate().map(|(tau, &(j, q))| (e_r[j], PORTS + tau, PORTS + nt + q)).collect(),
        lins: if plan.used[WRITE] { vec![(lin, WRITE)] } else { vec![] },
    };
    let (r_k, fin) = quad.prove(tr, grind_bits(ADDRESS_LOSS));
    let opened = Opened {
        val: fin[PORTS + nt..].to_vec(),
        inc: inc_rt,
        addr: std::array::from_fn(|s| plan.used[s].then_some(fin[s])),
    };
    tr.send(&opened.val);
    tr.send(&opened.inc);
    tr.send(&opened.addr.iter().flatten().copied().collect::<Vec<K>>());
    ph.mark("address rounds");

    // Val evaluation over every value point.
    let ve = prove_val_eval_tail(tr, &r_k, &r_t, |u| trace.wa(u), |u| trace.inc[u], &plan.value, trace.tail);
    crate::pool::give(trace.inc);
    ph.mark("val evaluation");
    Ok(output(&bits, &plan, r_t, r_k, opened, ve))
}

/// Verifier of kind 0 (64 cells): O(#claims n) beyond reading the proof (M0 in O(1) per value
/// point, LT in O(n)).
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, circuit: &Circuit, inputs: &[Claim]) -> Result<RegOut> {
    verify_file(tr, &KIND0, Bits::new(circuit, LOG_CELLS)?, inputs)
}

/// Verifier of kind 1 (128 cells, M0 = 0; J8.4): [`verify`] with 7-bit address columns and 7
/// address rounds.
pub fn verify_k1<V: VerifierTr + ?Sized>(tr: &mut V, circuit: &Circuit, inputs: &[Claim]) -> Result<RegOut> {
    verify_file(tr, &KIND1, Bits::new(circuit, LOG_CELLS_K1)?, inputs)
}

/// [`verify_k1`] with the address columns given directly (as [`prove_k1_bits`]).
#[doc(hidden)]
pub fn verify_k1_bits<V: VerifierTr + ?Sized>(tr: &mut V, bits: [Vec<usize>; 3], inputs: &[Claim]) -> Result<RegOut> {
    verify_file(tr, &KIND1, Bits::of(bits, LOG_CELLS_K1)?, inputs)
}

/// The verifier over `file`'s C cells: log C address rounds, M0 from `file`.
fn verify_file<V: VerifierTr + ?Sized, const C: usize>(tr: &mut V, file: &RegFile<C>, bits: Bits, inputs: &[Claim]) -> Result<RegOut> {
    let plan = Plan::new(inputs)?;
    let n = plan.cycle[0].len();
    tr.check_grind(grind_bits(GAMMA_LOSS))?;
    let g = tr.challenges(inputs.len());
    let claim = g.iter().zip(&plan.values).fold(zero(), |acc, (&gi, &v)| acc + gi * v);
    let (r_t, c) = verify_rounds(tr, claim, n, 3, grind_bits(CYCLE_LOSS))?;
    let (r_k, c) = verify_rounds(tr, c, RegFile::<C>::LOG, 2, grind_bits(ADDRESS_LOSS))?;
    let val = tr.recv(plan.value.len())?;
    let inc = tr.recv(plan.write.len())?;
    let mut addr = [None; PORTS];
    for (s, a) in addr.iter_mut().enumerate() {
        if plan.used[s] {
            *a = Some(tr.recv(1)?[0]);
        }
    }
    let e_r: Vec<K> = plan.cycle.iter().map(|t| eq_eval(t, &r_t)).collect();
    let want = plan.claims.iter().zip(&g).fold(zero(), |acc, (&(port, j, q, _), &gi)| {
        let a = addr[port].expect("read port");
        let v = if port == WRITE { val[q] + inc[plan.write_index(q)] } else { val[q] };
        acc + gi * e_r[j] * a * v
    });
    if c != want {
        return Err(Error::Reject("register Twist read/write final identity"));
    }
    let v: Vec<K> = val.iter().zip(&plan.value).map(|(&x, nu)| x + file.m0_eval(&r_k, nu)).collect();
    let ve = verify_val_eval(tr, &r_t, &v)?;
    Ok(output(&bits, &plan, r_t, r_k, Opened { val, inc, addr }, ve))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trace pass rejects a port address outside the 64 cells (any port, any cycle) and
    /// replays the register file of valid traces.
    #[test]
    fn trace_rejects_addresses_outside_the_cells() {
        let mut cycles = vec![Cycle::default(); 3 << SNAP_BITS];
        for (u, c) in cycles.iter_mut().enumerate() {
            (c.ra1, c.ra2, c.wa, c.inc_reg) = ((u % 64) as u8, (u * 7 % 64) as u8, (u * 5 % 64) as u8, u as u64);
        }
        let tr = Trace::new(&TraceColumns::new(&cycles)).expect("valid trace");
        let u = (2 << SNAP_BITS) + 17;
        let mut regs = init_regs();
        for c in &cycles[..u] {
            regs[c.wa as usize] ^= c.inc_reg;
        }
        assert_eq!(tr.regs_at(u), regs);
        for port in 0..3 {
            let mut bad = cycles.clone();
            let c = &mut bad[(1 << SNAP_BITS) + 5];
            *[&mut c.ra1, &mut c.ra2, &mut c.wa][port] = 64;
            assert!(Trace::new(&TraceColumns::new(&bad)).is_none(), "port {port}");
        }
    }

    /// Every split between virtual and stored rounds, and the generic stored path, give the
    /// same proof bytes.
    #[test]
    fn virtual_and_stored_rounds_give_identical_proofs() {
        use crate::protocol::{jt, mle, TestRng};
        let n = 10;
        let f = crate::testkit::fixture(n, 71);
        let cyc = &f.trace.cycles;
        let words = |g: fn(&Cycle) -> u64| -> Vec<u64> { cyc.iter().map(g).collect() };
        let (rv1, rv2, wv) = (words(|c| c.rv1), words(|c| c.rv2), words(|c| c.wv));
        let claim = |s, w: &[u64], p: &Vec<K>| {
            let table: Vec<K> = w.iter().flat_map(|&x| (0..64).map(move |o| K::from_raw(((x >> o) & 1) as u128))).collect();
            Claim { poly: Poly::Virtual(s), point: p.clone(), value: mle(&table, p) }
        };
        let mut rng = TestRng(71);
        let (p1, p2, p3) = (rng.ks(6 + n), rng.ks(6 + n), rng.ks(6 + n));
        let three = vec![
            claim(Segment::Rv1, &rv1, &p1),
            claim(Segment::Rv2, &rv2, &p1),
            claim(Segment::Wv, &wv, &p1),
            claim(Segment::Rv2, &rv2, &p2),
            claim(Segment::Rv1, &rv1, &p3),
            claim(Segment::Rv2, &rv2, &p3),
        ];
        for inputs in [three.clone(), three[..4].to_vec(), vec![three[2].clone()]] {
            let mut proofs = Vec::new();
            for virt in [Some(0), Some(1), Some(3), Some(5), Some(6), Some(7), Some(n), None] {
                for track in [true, false] {
                    let mut tr = jt::prover(b"virtual");
                    let out = prove_with(&mut tr, &f.circuit, &TraceColumns::new(cyc), &inputs, virt, track).unwrap();
                    proofs.push((tr.narg().to_vec(), out));
                }
            }
            assert!(proofs.iter().all(|p| *p == proofs[0]), "{} claims", inputs.len());
        }
    }

    /// Padding-aware: every path (virtual splits, the stored path, with and without claim
    /// tracking) gives the dense passes' bytes on traces that halt early, on forged tails (from
    /// cycle 0, i.e. the whole trace, from cycle 1, mid-snapshot, the last cycle alone), without a
    /// tail (the last cycle writes), and on runs with one poisoned cycle (a write or a port inside
    /// the run, at or before a snapshot edge, at the second last cycle: the review's cases).
    /// `Trace::new` finds the whole trace's tail from cycle 0, and each forged run.
    #[test]
    fn padding_aware_matches_dense() {
        use crate::protocol::{jt, mle, TestRng};
        for (n, seed) in [(10usize, 81u64), (13, 82)] {
            let t = 1usize << n;
            let f = crate::testkit::fixture_words(n, crate::testkit::random_program(seed, t / 2));
            let forge = |from: usize, last_writes: bool| {
                let mut c = f.trace.cycles.clone();
                let (ra1, ra2, wa) = (c[t - 1].ra1, c[t - 1].ra2, c[t - 1].wa);
                for x in &mut c[from..] {
                    (x.ra1, x.ra2, x.wa, x.inc_reg) = (ra1, ra2, wa, 0);
                }
                if last_writes {
                    c[t - 1].inc_reg = 1;
                }
                c
            };
            let poison = |from: usize, at: usize, f: fn(&mut Cycle)| {
                let mut c = forge(from, false);
                f(&mut c[at]);
                c
            };
            let snap = (1usize << SNAP_BITS).min(t / 2);
            let tail_of = |c: &[Cycle]| Trace::new(&TraceColumns::new(c)).expect("valid trace").tail;
            assert_eq!(tail_of(&forge(0, false)), 0, "n={n}: the whole trace is the tail");
            for from in [1, snap + 77, t - 1] {
                assert!(tail_of(&forge(from, false)) <= from, "n={n}: forged from {from}");
            }
            let cases = [
                ("honest", f.trace.cycles.clone()),
                ("from cycle 0", forge(0, false)),
                ("from cycle 1", forge(1, false)),
                ("mid snapshot", forge(snap + 77, false)),
                ("last cycle", forge(t - 1, false)),
                ("no tail", forge(t / 4, true)),
                ("a write inside the run", poison(t / 4, t / 2, |c| c.inc_reg = 5)),
                ("a port inside the run", poison(t / 4, t / 2 + 1, |c| c.ra1 ^= 1)),
                ("poison at a snapshot edge", poison(3, snap, |c| c.wa ^= 2)),
                ("poison before a snapshot edge", poison(3, snap - 1, |c| c.inc_reg = 1)),
                ("poison at the second last cycle", poison(t / 4, t - 2, |c| c.ra2 ^= 4)),
            ];
            let mut rng = TestRng(seed);
            let (p1, p2) = (rng.ks(6 + n), rng.ks(6 + n));
            for (what, cyc) in cases {
                let words = |g: fn(&Cycle) -> u64| -> Vec<u64> { cyc.iter().map(g).collect() };
                let claim = |s, w: &[u64], p: &Vec<K>| {
                    let table: Vec<K> = w.iter().flat_map(|&x| (0..64).map(move |o| K::from_raw(((x >> o) & 1) as u128))).collect();
                    Claim { poly: Poly::Virtual(s), point: p.clone(), value: mle(&table, p) }
                };
                let (rv1, rv2, wv) = (words(|c| c.rv1), words(|c| c.rv2), words(|c| c.wv));
                let inputs = vec![claim(Segment::Rv1, &rv1, &p1), claim(Segment::Rv2, &rv2, &p1), claim(Segment::Wv, &wv, &p1), claim(Segment::Rv2, &rv2, &p2)];
                let cols = TraceColumns::new(&cyc);
                for virt in [Some(0), Some(3), Some(7), Some(n), None] {
                    for track in [true, false] {
                        let run = |dense: bool| {
                            crate::witness::DENSE_PASSES.with(|d| d.set(dense));
                            let mut tr = jt::prover(b"reg-padding");
                            let out = prove_with(&mut tr, &f.circuit, &cols, &inputs, virt, track);
                            crate::witness::DENSE_PASSES.with(|d| d.set(false));
                            (tr.narg().to_vec(), out.unwrap())
                        };
                        assert!(run(false) == run(true), "n={n} {what} virt={virt:?} track={track}");
                    }
                }
            }
        }
    }

    #[test]
    fn init_matches_the_eei() {
        let eei = crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let regs = init_regs();
        assert_eq!(eei.registers[..], regs[..32]);
        assert!(regs[32..].iter().all(|&v| v == 0), "the virtual registers start at 0");
    }

    use crate::protocol::{jt, TestRng};

    /// Hex SHA-256 of proof bytes.
    fn sha256(bytes: &[u8]) -> String {
        use sha2::Digest;
        sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The claim on word segment `s` at point (o ‖ t): the MLE of the words' bits.
    fn word_claim(s: Segment, words: &[u64], point: &[K]) -> Claim {
        let table: Vec<K> = words.iter().flat_map(|&x| (0..64).map(move |o| K::from_raw(((x >> o) & 1) as u128))).collect();
        Claim { poly: Poly::Virtual(s), point: point.to_vec(), value: crate::protocol::mle(&table, point) }
    }

    /// Claim lists by name over the words [rv1, rv2, wv] of 2^n cycles, at points drawn from
    /// TestRng(seed): the six-claim list of `virtual_and_stored_rounds_give_identical_proofs`
    /// (3 terms), its first four (2 terms), its write claim alone (1 term), and six and five
    /// claims at distinct points (6 terms; 5 terms, a shape without a trace row builder: the
    /// generic stored path).
    fn claim_lists(n: usize, words: &[Vec<u64>; 3], seed: u64) -> Vec<(&'static str, Vec<Claim>)> {
        let segs = [Segment::Rv1, Segment::Rv2, Segment::Wv];
        let claim = |port: usize, p: &[K]| word_claim(segs[port], &words[port], p);
        let mut rng = TestRng(seed);
        let (p1, p2, p3) = (rng.ks(6 + n), rng.ks(6 + n), rng.ks(6 + n));
        let six = vec![claim(0, &p1), claim(1, &p1), claim(2, &p1), claim(1, &p2), claim(0, &p3), claim(1, &p3)];
        let distinct: Vec<Claim> = (0..6).map(|i| claim(i % 3, &rng.ks(6 + n))).collect();
        vec![
            ("six", six.clone()),
            ("four", six[..4].to_vec()),
            ("write", vec![six[2].clone()]),
            ("distinct6", distinct.clone()),
            ("distinct5", distinct[..5].to_vec()),
        ]
    }

    /// The claim lists on testkit::fixture(n, 71), points from TestRng(71).
    fn kind0_lists(n: usize) -> (crate::testkit::Fixture, Vec<(&'static str, Vec<Claim>)>) {
        let f = crate::testkit::fixture(n, 71);
        let cyc = &f.trace.cycles;
        let words = [cyc.iter().map(|c| c.rv1).collect(), cyc.iter().map(|c| c.rv2).collect(), cyc.iter().map(|c| c.wv).collect()];
        let lists = claim_lists(n, &words, 71);
        (f, lists)
    }

    /// Kind-0 byte identity (J4g): SHA-256 of the register Twist proof bytes of `prove` on the
    /// `kind0_lists` inputs at n = 10, 12, 14, recorded on main 20d05d737 before the register file
    /// became kind-parametric; the stored path and other virtual splits give the same bytes, and
    /// every proof verifies. J4G_PIN_RECORD=1 prints the current digests.
    #[test]
    fn kind0_proof_bytes_are_pinned() {
        const PINS: &[(usize, &str, &str)] = &[
            (10, "six", "625f410114e17617ecdc356d02ae0e65d5c84d89dd0d8502642f20203a95a17f"),
            (10, "four", "364adaafe56dbc5d866d2737fb44f68216a2d8bd1864134a0804801c8dc9053c"),
            (10, "write", "977f3dbd470c26a3ef148089eadd1988a82955f4e62f7717ed4e9fa0e1ab4c67"),
            (10, "distinct6", "0cacff5e9bfff3f3bbd620774fe77922f9b1380bcb4115889a9a0ba8ab652727"),
            (10, "distinct5", "dba6b24948b296e4246ea69f9ab70c9868604dfb4b52836a87720f5946a38791"),
            (12, "six", "75c3185ab68cb90d13aebbf8edf530d573b42f55c374dad44698f4720425a097"),
            (12, "four", "a899dd151151f28ac592880ce053c3d6d3e838e7f18d136317e1fa9da222b224"),
            (12, "write", "a7bd007c886511c7e701ac8bdf7fad7efd30ae681e36628566fc580c4c2bbee6"),
            (12, "distinct6", "4b98fa6e7b3a1924d9ffbce3a86a66259d33689efbda3af67436c17fdc1999a7"),
            (12, "distinct5", "91f61bc73babd915ea473291e434bfc3d41974a57077a2532fe9aac7850bf0a3"),
            (14, "six", "075ecc0e59957fd398d3dc0f5e04b982ddcba9f87ee9e49d118797efd6ef982d"),
            (14, "four", "1b4ea88557432b21b82aa8eac2f1a6c36b78bd3fdb85a89a3cd2fff3d21c2a27"),
            (14, "write", "c2881688a40f6310943f248820bb1d37bd2a4569015ddd6faf375e79d5bcd1df"),
            (14, "distinct6", "786daa230ebff55ed9e8bea6d56c14ebd9a53e5eab79fd25d4b8a70ba5bdb8be"),
            (14, "distinct5", "ebc4ec4a5cb61f82f134e0042db621a3e92b6f44bbc5dc559eda7f07984303ad"),
        ];
        let record = std::env::var_os("J4G_PIN_RECORD").is_some();
        let mut got = Vec::new();
        for n in [10, 12, 14] {
            let (f, lists) = kind0_lists(n);
            let columns = TraceColumns::new(&f.trace.cycles);
            for (name, inputs) in &lists {
                let mut tr = jt::prover(b"j4g kind 0");
                let out = prove(&mut tr, &f.circuit, &columns, inputs).unwrap();
                let digest = sha256(tr.narg());
                let mut v = jt::verifier(b"j4g kind 0", tr.narg());
                assert_eq!(verify(&mut v, &f.circuit, inputs).unwrap(), out, "n={n} {name}");
                v.finish().unwrap();
                for (virt, track) in [(None, true), (Some(0), false), (Some(n), true)] {
                    let mut tr = jt::prover(b"j4g kind 0");
                    prove_with(&mut tr, &f.circuit, &columns, inputs, virt, track).unwrap();
                    assert_eq!(sha256(tr.narg()), digest, "n={n} {name} virt={virt:?} track={track}");
                }
                got.push((n, *name, digest));
            }
        }
        if record {
            for (n, name, d) in &got {
                println!("            ({n}, \"{name}\", \"{d}\"),");
            }
            return;
        }
        let pins: Vec<(usize, &str, String)> = PINS.iter().map(|&(n, s, d)| (n, s, d.to_string())).collect();
        assert_eq!(got, pins, "kind-0 register Twist proof bytes changed");
    }

    /// [rv1, rv2, wv] of `cycles` from the register file `regs` before the first cycle: reads see
    /// Val, a write stores Val + Inc.
    fn replay<const C: usize>(cycles: &[Cycle], mut regs: [u64; C]) -> [Vec<u64>; 3] {
        let mut words: [Vec<u64>; 3] = Default::default();
        for c in cycles {
            words[0].push(regs[c.ra1 as usize]);
            words[1].push(regs[c.ra2 as usize]);
            regs[c.wa as usize] ^= c.inc_reg;
            words[2].push(regs[c.wa as usize]);
        }
        words
    }

    /// The register file before cycle u, from `regs` before the first.
    fn regs_before<const C: usize>(cycles: &[Cycle], mut regs: [u64; C], u: usize) -> [u64; C] {
        for c in &cycles[..u] {
            regs[c.wa as usize] ^= c.inc_reg;
        }
        regs
    }

    /// A kind-1 trace of 2^n >= 256 cycles over all 128 cells: the first 256 cycles write every
    /// cell twice (wa = u mod 128, nonzero increments) and read two others; then random ports,
    /// with an increment at about every fourth cycle.
    fn kind1_cycles(n: usize, seed: u64) -> Vec<Cycle> {
        let mut rng = TestRng(seed);
        let cell = |x: u64| (x % CELLS_K1 as u64) as u8;
        let mut cycles = vec![Cycle::default(); 1 << n];
        for (u, c) in cycles.iter_mut().enumerate() {
            let (r, x) = (rng.next_u64(), u as u64);
            let sweep = u < 2 * CELLS_K1;
            (c.ra1, c.ra2, c.wa) = if sweep { (cell(x + 1), cell(x + 77), cell(x)) } else { (cell(r), cell(r >> 7), cell(r >> 14)) };
            c.inc_reg = if sweep || (r >> 32) % 4 == 0 { rng.next_u64() | 1 } else { 0 };
        }
        cycles
    }

    /// The z columns of kind 1's address bits in these tests (no kind-1 circuit yet): ra1 = 0..7,
    /// ra2 = 7..14, wa = 14..21.
    /// I1-10 m1: register columns whose ports and Inc_reg differ in length are refused with their own
    /// witness error, before any message, whichever is shorter (not as an address outside the cells, and no panic).
    #[test]
    fn mismatched_register_columns_are_refused() {
        let n = 10;
        let columns = TraceColumns::new(&kind1_cycles(n, 3));
        let t = columns.len();
        for (ports, inc) in [(&columns.ports[..t - 1], &columns.inc_reg[..]), (&columns.ports[..], &columns.inc_reg[..t - 1])] {
            let mut tr = jt::prover(b"j4g mismatched columns");
            let cols = RegisterColumns { ports, inc_reg: inc };
            let bits = Bits::of(k1_bits(), LOG_CELLS_K1).unwrap();
            let err = prove_file(&mut tr, &KIND1, bits, cols, &[], Some(virtual_rounds(n)), true).err();
            assert_eq!(err, Some(Error::Witness(PORTS_AND_INC_LENGTHS)), "ports {} against Inc_reg {}", ports.len(), inc.len());
            assert!(tr.narg().is_empty(), "refused before any message");
            assert!(Trace::of(cols, &KIND1).is_none(), "Trace::of refuses them too");
        }
    }

    fn k1_bits() -> [Vec<usize>; 3] {
        [0, 1, 2].map(|p| (7 * p..7 * p + 7).collect())
    }

    /// Every output claim of a kind-1 proof against dense oracles over the 128 cells: Val by
    /// replaying the increments from M0 = 0 at every cycle, RA1, RA2, WA from the ports, Inc_reg
    /// from the increments.
    fn kind1_outputs_hold(cycles: &[Cycle], inputs: &[Claim], out: &RegOut) -> bool {
        let (et, ek) = (eq_table(&out.r_t), eq_table(&out.r_k));
        let mut values: Vec<&[K]> = Vec::new();
        for c in inputs {
            if !values.contains(&&c.point[..WORD_VARS]) {
                values.push(&c.point[..WORD_VARS]);
            }
        }
        let folds: Vec<WordFold> = values.iter().map(|nu| WordFold::at(nu)).collect();
        let mut val = vec![zero(); values.len()];
        let mut regs = KIND1.regs();
        for (c, &e) in cycles.iter().zip(&et) {
            for (v, f) in val.iter_mut().zip(&folds) {
                *v += e * regs.iter().zip(&ek).fold(zero(), |a, (&w, &k)| a + k * f.fold(w));
            }
            regs[c.wa as usize] ^= c.inc_reg;
        }
        let addr_ok = out.addr.iter().all(|a| {
            let port = k1_bits().iter().position(|b| *b == a.bits).expect("an address column");
            let e = eq_table(&a.point);
            let want = cycles.iter().zip(&e).fold(zero(), |acc, (c, &w)| acc + w * eq_int(&a.rho, [c.ra1, c.ra2, c.wa][port] as u64));
            a.rho == out.r_k && a.value == want
        });
        let inc_ok = out.mosaic.iter().all(|c| {
            let (nu, r) = split_point(&c.point);
            let f = WordFold::at(nu);
            let want = cycles.iter().zip(eq_table(r)).fold(zero(), |acc, (cy, w)| acc + w * f.fold(cy.inc_reg));
            c.poly == Poly::Committed(Component::IncReg) && c.value == want
        });
        out.r_k.len() == LOG_CELLS_K1 && out.val == val && addr_ok && inc_ok
    }

    /// Kind 1 (J8.4): honest claims over traces that use all 128 cells prove, verify on a fresh
    /// transcript (7 address rounds), and every output claim holds against the dense oracles
    /// (M0 = 0), for every claim shape; 2^13 cycles span two register-file snapshots.
    #[test]
    fn kind1_round_trips_against_dense_oracles() {
        for (n, seed) in [(10, 3u64), (13, 4)] {
            let cycles = kind1_cycles(n, seed);
            let columns = TraceColumns::new(&cycles);
            for (name, inputs) in claim_lists(n, &replay(&cycles, KIND1.regs()), seed) {
                let mut tr = jt::prover(b"j4g kind 1");
                let out = prove_k1_bits(&mut tr, k1_bits(), &columns, &inputs).unwrap();
                let mut v = jt::verifier(b"j4g kind 1", tr.narg());
                assert_eq!(verify_k1_bits(&mut v, k1_bits(), &inputs).unwrap(), out, "n={n} {name}");
                v.finish().unwrap();
                assert!(kind1_outputs_hold(&cycles, &inputs, &out), "n={n} {name}: output claims");
            }
        }
    }

    /// G5's stack overflow (a rayon worker overflowed its 2 MiB stack in the register stage at
    /// n = 26): kind-1 proofs at n = 18 run on a pool of 16 workers with 256 KiB of stack each. Before `address_mles`
    /// kept its sums on the heap, its map/reduce over [[K; 128]; 3] values needed over 1 MiB of worker stack at
    /// n = 20 (`probe_kind1_stack`); after, 64 KiB for it and 128 KiB for whole proofs. An overflow aborts the test
    /// binary.
    #[test]
    fn kind1_proofs_run_on_small_worker_stacks() {
        let n = 18;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(16).stack_size(256 << 10).build().unwrap();
        let cycles = kind1_cycles(n, 9);
        let columns = TraceColumns::new(&cycles);
        let trace = Trace::of((&columns).into(), &KIND1).unwrap();
        let r = TestRng(11).ks(n);
        let sums = pool.install(|| address_mles(&trace, &r));
        assert_eq!(sums, address_mles(&trace, &r), "the same sums on any pool");
        for (name, inputs) in claim_lists(n, &replay(&cycles, KIND1.regs()), 9).into_iter().take(2) {
            let narg = pool.install(|| {
                let mut tr = jt::prover(b"small stacks");
                prove_k1_bits(&mut tr, k1_bits(), &columns, &inputs).unwrap();
                tr.narg().to_vec()
            });
            let mut tr = jt::prover(b"small stacks");
            prove_k1_bits(&mut tr, k1_bits(), &columns, &inputs).unwrap();
            assert!(narg == tr.narg(), "{name}: the same proof bytes on the small-stack pool");
        }
    }

    /// Stack probe (G5's stack overflow in the register stage): the kind-1 address MLEs, then whole kind-1 proofs,
    /// on a pool of 32 workers with BINARY_JOLT_PROBE_STACK_KIB of stack each, at n = BINARY_JOLT_PROBE_N (default 20).
    /// Ignored: run one process per stack size (an overflow aborts the process).
    #[test]
    #[ignore]
    fn probe_kind1_stack() {
        let kib: usize = std::env::var("BINARY_JOLT_PROBE_STACK_KIB").expect("BINARY_JOLT_PROBE_STACK_KIB").parse().unwrap();
        let n: usize = std::env::var("BINARY_JOLT_PROBE_N").map(|v| v.parse().unwrap()).unwrap_or(20);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(32).stack_size(kib << 10).build().unwrap();
        let cycles = kind1_cycles(n, 5);
        let columns = TraceColumns::new(&cycles);
        let trace = Trace::of((&columns).into(), &KIND1).unwrap();
        let r = TestRng(7).ks(n);
        for _ in 0..50 {
            pool.install(|| address_mles(&trace, &r));
        }
        eprintln!("probe address_mles ok n={n} stack={kib}KiB");
        for (name, inputs) in claim_lists(n, &replay(&cycles, KIND1.regs()), 5) {
            pool.install(|| {
                let mut tr = jt::prover(b"probe");
                prove_k1_bits(&mut tr, k1_bits(), &columns, &inputs).unwrap();
            });
            eprintln!("probe prove ok n={n} stack={kib}KiB {name}");
        }
    }


    /// Kind 1: every split between virtual and stored rounds, and the generic stored path, give
    /// the same proof bytes (as `virtual_and_stored_rounds_give_identical_proofs` for kind 0).
    #[test]
    fn kind1_virtual_and_stored_rounds_give_identical_proofs() {
        let n = 10;
        let cycles = kind1_cycles(n, 7);
        let columns = TraceColumns::new(&cycles);
        for (name, inputs) in claim_lists(n, &replay(&cycles, KIND1.regs()), 7) {
            let mut proofs = Vec::new();
            for virt in [Some(0), Some(1), Some(3), Some(5), Some(6), Some(7), Some(n), None] {
                for track in [true, false] {
                    let mut tr = jt::prover(b"virtual");
                    let bits = Bits::of(k1_bits(), LOG_CELLS_K1).unwrap();
                    let out = prove_file(&mut tr, &KIND1, bits, (&columns).into(), &inputs, virt, track).unwrap();
                    proofs.push((tr.narg().to_vec(), out));
                }
            }
            assert!(proofs.iter().all(|p| *p == proofs[0]), "{name}");
        }
    }

    /// Kind 1's trace pass takes all 128 cells (7-bit fields) and replays the register file from
    /// M0 = 0; it refuses a port address >= 128 on any port, while kind 0's refuses >= 64. The
    /// kind-1 prover reports the witness error, and kind 1 refuses 6-bit address columns.
    #[test]
    fn kind1_trace_takes_the_128_cells_only() {
        let mut cycles = vec![Cycle::default(); 3 << SNAP_BITS];
        for (u, c) in cycles.iter_mut().enumerate() {
            (c.ra1, c.ra2, c.wa, c.inc_reg) = ((u % 128) as u8, (u * 7 % 128) as u8, (u * 5 % 128) as u8, u as u64);
        }
        let columns = TraceColumns::new(&cycles);
        let tr = Trace::of((&columns).into(), &KIND1).expect("valid kind-1 trace");
        let u = (2 << SNAP_BITS) + 17;
        assert_eq!(tr.regs_at(u), regs_before(&cycles, [0; CELLS_K1], u));
        for v in [0, 127, u] {
            let c = &cycles[v];
            assert_eq!(tr.ports(v), [c.ra1, c.ra2, c.wa].map(usize::from));
        }
        assert!(Trace::of((&columns).into(), &KIND0).is_none(), "cells 64..127 are outside kind 0's file");
        let low: Vec<Cycle> = cycles
            .iter()
            .map(|&c| {
                let mut c = c;
                (c.ra1, c.ra2, c.wa) = (c.ra1 % 64, c.ra2 % 64, c.wa % 64);
                c
            })
            .collect();
        for port in 0..3 {
            for (addr, kind0, kind1) in [(63u8, true, true), (64, false, true), (127, false, true), (128, false, false), (255, false, false)] {
                let mut bad = low.clone();
                let c = &mut bad[(1 << SNAP_BITS) + 5];
                *[&mut c.ra1, &mut c.ra2, &mut c.wa][port] = addr;
                let columns = TraceColumns::new(&bad);
                assert_eq!(Trace::of((&columns).into(), &KIND0).is_some(), kind0, "kind 0, port {port}, address {addr}");
                assert_eq!(Trace::of((&columns).into(), &KIND1).is_some(), kind1, "kind 1, port {port}, address {addr}");
            }
        }
        let n = 10;
        let mut cycles = kind1_cycles(n, 2);
        let inputs = claim_lists(n, &replay(&cycles, KIND1.regs()), 2).swap_remove(0).1;
        cycles[300].ra2 = 128;
        let columns = TraceColumns::new(&cycles);
        let err = prove_k1_bits(&mut jt::prover(b"j4g kind 1"), k1_bits(), &columns, &inputs).unwrap_err();
        assert_eq!(err, Error::Witness("register address outside the 128 cells"));
        let six_bit = Circuit::ram20();
        assert_eq!(six_bit.segments[roles::RA1].len(), LOG_CELLS);
        let err = prove_k1(&mut jt::prover(b"j4g kind 1"), &six_bit, &columns, &inputs).unwrap_err();
        assert_eq!(err, Error::Reject("register address columns"));
        let err = verify_k1(&mut jt::verifier(b"j4g kind 1", &[]), &six_bit, &inputs).unwrap_err();
        assert_eq!(err, Error::Reject("register address columns"));
        let [ra1, _, wa] = k1_bits();
        let err = verify_k1_bits(&mut jt::verifier(b"j4g kind 1", &[]), [ra1, (0..6).collect(), wa], &inputs).unwrap_err();
        assert_eq!(err, Error::Reject("register address columns"));
    }

    /// Kind-1 forgeries (J8.4), each a claim-level change: one claimed column differs from the
    /// replayed register file at one cycle, the claims are its MLEs at the honest list's points,
    /// and the prover runs honestly on the trace (ports and increments) with those claims.
    /// verify_k1 rejects every one:
    /// (a) a read of cell 40 claimed with cell 41's value;
    /// (b) a read of a cell >= 32 after a write to it, claimed with the value before that write;
    /// (c) the reads of x2 (rv1) and x10 (rv2) at cycle 0 claimed as kind 0's 8192 and 4096; and
    ///     by a prover whose M0 is kind 0's, with every read consistent with it: that proof
    ///     verifies against a 128-cell file with kind 0's M0, so only kind 1's M0 = 0 rejects it;
    /// (d) a write whose Wv claim is Val, not Val + Inc.
    /// Kind 1's halted tail (after the padding-aware phase 2): the padding-aware passes give the
    /// dense passes' bytes on kind-1 traces (all 128 cells in use) with a tail from cycle 0, mid-trace and at the last
    /// cycle, without a tail, and with a write poisoning the run; `Trace::of` finds the forged tails, and each honest
    /// proof verifies.
    #[test]
    fn kind1_padding_aware_matches_dense() {
        let n = 10;
        let t = 1usize << n;
        let base = kind1_cycles(n, 23);
        let forge = |from: usize| {
            let mut c = base.clone();
            let (ra1, ra2, wa) = (c[t - 1].ra1, c[t - 1].ra2, c[t - 1].wa);
            for x in &mut c[from..] {
                (x.ra1, x.ra2, x.wa, x.inc_reg) = (ra1, ra2, wa, 0);
            }
            c
        };
        let tail_of = |c: &[Cycle]| Trace::of((&TraceColumns::new(c)).into(), &KIND1).expect("a kind-1 trace").tail;
        assert_eq!(tail_of(&forge(0)), 0, "the whole trace is the tail");
        assert!(tail_of(&forge(t / 2 + 3)) <= t / 2 + 3);
        let mut poisoned = forge(t / 4);
        poisoned[t / 2].inc_reg = 9;
        let cases = [("honest", base.clone()), ("from cycle 0", forge(0)), ("mid trace", forge(t / 2 + 3)), ("last cycle", forge(t - 1)), ("poisoned run", poisoned)];
        for (what, cyc) in cases {
            let words = replay(&cyc, KIND1.regs());
            let inputs = claim_lists(n, &words, 29).swap_remove(0).1;
            let cols = TraceColumns::new(&cyc);
            for virt in [Some(0), Some(virtual_rounds(n)), None] {
                for track in [true, false] {
                    let run = |dense: bool| {
                        crate::witness::DENSE_PASSES.with(|d| d.set(dense));
                        let mut tr = jt::prover(b"j4g k1 padding");
                        let out = prove_file(&mut tr, &KIND1, Bits::of(k1_bits(), LOG_CELLS_K1).unwrap(), (&cols).into(), &inputs, virt, track);
                        crate::witness::DENSE_PASSES.with(|d| d.set(false));
                        (tr.narg().to_vec(), out.unwrap())
                    };
                    let (sparse, dense) = (run(false), run(true));
                    assert!(sparse == dense, "{what} virt={virt:?} track={track}");
                    let mut v = jt::verifier(b"j4g k1 padding", &sparse.0);
                    assert!(verify_k1_bits(&mut v, k1_bits(), &inputs).is_ok() && v.finish().is_ok(), "{what}: verifies");
                }
            }
        }
    }

    #[test]
    fn kind1_forged_claims_are_rejected() {
        let n = 10;
        let mut cycles = kind1_cycles(n, 11);
        (cycles[0].ra1, cycles[0].ra2) = (2, 10);
        let cycles = cycles;
        let columns = TraceColumns::new(&cycles);
        let honest = replay(&cycles, KIND1.regs());
        let regs = |u: usize| regs_before(&cycles, KIND1.regs(), u);
        // The six-claim list of `words`, at the same points for every forgery.
        let claims = |words: &[Vec<u64>; 3]| claim_lists(n, words, 17).swap_remove(0).1;
        let bits = || Bits::of(k1_bits(), LOG_CELLS_K1).unwrap();
        let proof = |file: &RegFile<CELLS_K1>, inputs: &[Claim]| {
            let mut tr = jt::prover(b"j4g forgery");
            prove_file(&mut tr, file, bits(), (&columns).into(), inputs, Some(virtual_rounds(n)), true).unwrap();
            tr.narg().to_vec()
        };
        let accepted_by = |file: &RegFile<CELLS_K1>, inputs: &[Claim], narg: &[u8]| {
            let mut v = jt::verifier(b"j4g forgery", narg);
            verify_file(&mut v, file, bits(), inputs).is_ok() && v.finish().is_ok()
        };
        let k1_accepts = |inputs: &[Claim], narg: &[u8]| {
            let mut v = jt::verifier(b"j4g forgery", narg);
            verify_k1_bits(&mut v, k1_bits(), inputs).is_ok() && v.finish().is_ok()
        };
        let honest_claims = claims(&honest);
        let honest_ok = k1_accepts(&honest_claims, &proof(&KIND1, &honest_claims));

        let mut forged: Vec<(&str, [Vec<u64>; 3])> = Vec::new();
        let mut forge = |name, port: usize, u: usize, value: u64| {
            let mut words = honest.clone();
            assert_ne!(words[port][u], value, "{name}: a change");
            words[port][u] = value;
            forged.push((name, words));
        };
        let a = (0..1 << n).find(|&u| cycles[u].ra1 == 40 && regs(u)[40] != regs(u)[41]).expect("a read of cell 40");
        forge("(a) a read of cell 40 with cell 41's value", 0, a, regs(a)[41]);
        let b = (2 * CELLS_K1..1 << n).find(|&u| cycles[u].ra1 >= 32).expect("a read of a cell >= 32");
        let k = cycles[b].ra1 as usize;
        let last = (0..b).rev().find(|&u| cycles[u].wa as usize == k && cycles[u].inc_reg != 0).expect("the sweep wrote every cell");
        forge("(b) a stale read of a cell >= 32", 0, b, regs(last)[k]);
        forge("(c) x2 read at cycle 0 as 8192", 0, 0, 8192);
        forge("(c) x10 read at cycle 0 as 4096", 1, 0, 4096);
        let d = (2 * CELLS_K1..1 << n).find(|&u| cycles[u].inc_reg != 0).expect("a write");
        forge("(d) a write claimed as Val, not Val + Inc", 2, d, regs(d)[cycles[d].wa as usize]);
        // (e) a forged CSR value at a boundary (plan §4.3): a read of a CSR cell (34..39, J3.1)
        // claimed with the cell's value before its last write, as a stale mepc at an MRET or mtvec at an ECALL's exit.
        let e = (2 * CELLS_K1..1 << n)
            .find(|&u| {
                let c = cycles[u].ra2 as usize;
                (34..40).contains(&c) && (0..u).any(|v| cycles[v].wa as usize == c && cycles[v].inc_reg != 0)
            })
            .expect("a read of a CSR cell after its write");
        let c = cycles[e].ra2 as usize;
        let last = (0..e).rev().find(|&u| cycles[u].wa as usize == c && cycles[u].inc_reg != 0).unwrap();
        forge("(e) a CSR cell read with its value before its last write", 1, e, regs(last)[c]);

        let mut accepted = Vec::new();
        for (name, words) in &forged {
            let inputs = claims(words);
            assert!(inputs.iter().zip(&honest_claims).any(|(f, h)| f.value != h.value), "{name}: a claim-level change");
            if k1_accepts(&inputs, &proof(&KIND1, &inputs)) {
                accepted.push(*name);
            }
        }
        let kind0_m0 = RegFile::<CELLS_K1> { init: &INIT, outside: KIND1.outside };
        let world = replay(&cycles, kind0_m0.regs());
        assert_eq!((world[0][0], world[1][0]), (8192, 4096));
        let inputs = claims(&world);
        let narg = proof(&kind0_m0, &inputs);
        assert!(accepted_by(&kind0_m0, &inputs, &narg), "the forgery is consistent under kind 0's M0");
        if k1_accepts(&inputs, &narg) {
            accepted.push("(c) x2, x10 read as kind 0's M0 by a prover with that M0");
        }
        assert!(honest_ok && accepted.is_empty(), "honest accepted: {honest_ok}; forgeries accepted: {accepted:?}");
    }
}
