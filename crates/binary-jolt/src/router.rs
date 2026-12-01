//! Router reductions (specs/binary-jolt README 5.3-5.5): the universal shift Router, the load
//! Router, and the fresh Inc_ram point with the store Router.
//!
//! Each Router proves a claim on its output port as a sum over the cycles t and the small
//! variables (kind h, then amount s / source x, then input i / offset a'). The small variables are
//! bound first. For Boolean t the summand is supported on a single amount or offset (E is one-hot),
//! on the set kind bits (zero or one) and on the set bits of the source word, so the small phase is
//! a dense 2^15 (shift) or 2^12 (load, store) degree-2 sumcheck of the contracted public tensor
//! R(r_o, .) against W(h, s, i) = sum_t eq(r_t, t) Q(t, h) XA(t, i) [s = s(t)], which the prover
//! scatters in O(T * popcount). Since W~ is multilinear and equals the cycle sum at every point,
//! the cycle rounds then prove sum_t eq(r_t, t) * c * prod_j f_j(t) with c = R~(r_o, .) and
//! per-cycle tables f_j, using Gruen's split-eq factorization.
//!
//! The verifier evaluates R~_sh, R~_ld and R~_st directly from the sparse public tensors
//! ([`shift_mle`], [`load_mle`], [`store_mle`]).

use crate::circuit::Circuit;
use crate::columns::{roles, ColumnMap, Component};
use crate::eq::{eq_eval, eq_table, Acc};
use crate::twist::WordFold;
use crate::exec::TraceColumns;
use crate::protocol::{
    eq1, gruen_coeffs, grind_bits, one, poly_eval, prove_round, verify_rounds, zero, Claim, EqAddrClaim, Error, Poly,
    ProverTr, Result, Segment, VerifierTr, K,
};
use crate::pool::PooledRows;
use crate::rom::Rom;
use crate::simd::{mul, Mul, Wide, V};
use crate::witness::{transpose64, Planes, Reader};
use jolt_algebra::Accumulator;
use rayon::prelude::*;
use std::mem::MaybeUninit;

pub(crate) mod joint;

/// Interactive loss of the small-variable rounds of every Router (fiat-shamir.md).
const SMALL_ROUND_LOSS: u64 = 2;
/// Interactive loss of the cycle rounds: the round degree.
const SHIFT_CYCLE_LOSS: u64 = 4;
const LOAD_CYCLE_LOSS: u64 = 4;
const STORE_CYCLE_LOSS: u64 = 5;

/// Router output bit variables (o), for all three Routers.
pub const OUTPUT_VARS: usize = 6;

/// Committed z columns read by the Routers (emitted circuit roles).
pub struct Columns {
    /// c0.xa, 64 bits: the D.xa component in bit order.
    pub xa: Vec<usize>,
    /// c0.b bits 0..5: the shift amount.
    pub amount: Vec<usize>,
    /// c0.offset, 3 bits.
    pub offset: Vec<usize>,
    /// c0.memory_access (g).
    pub memory_access: usize,
    /// c0.rv2: the store rows' rv2, read from the planes by the prover only (the verifier never
    /// reads it, and the row builders check its width).
    pub rv2: Vec<usize>,
    map: ColumnMap,
}

impl Columns {
    pub fn new(c: &Circuit) -> Self {
        let seg = |r: &str| c.segments.get(r).unwrap_or_else(|| panic!("circuit role {r}")).clone();
        let xa = seg(roles::XA);
        let amount = seg(roles::B)[..6].to_vec();
        let offset = seg(roles::OFFSET);
        let memory_access = seg(roles::MEMORY_ACCESS);
        assert_eq!((xa.len(), offset.len(), memory_access.len()), (64, 3, 1), "Router role widths");
        let rv2 = c.segments.get(roles::RV2).cloned().unwrap_or_default();
        let map = ColumnMap::new(c);
        for (i, &z) in xa.iter().enumerate() {
            assert_eq!(map.locate(z), Some((Poly::Virtual(Segment::Xa), i, 6)), "c0.xa is virtual.xa in bit order");
        }
        for &z in amount.iter().chain(&offset).chain(&memory_access) {
            assert!(map.locate(z).is_some(), "Router bit column {z} has no owner");
        }
        Columns { xa, amount, offset, memory_access: memory_access[0], rv2, map }
    }
}

/// The committed z columns the Routers read and name: the row builders read them from the planes, and the outputs
/// claim on them. The RV64IMAC protocol's [`Columns`] gives them from its circuit's roles; kind 1 (the Jolt mode) codes against this trait until
/// J4k's kind-1 roles land, and tests use fixture columns over synthetic planes.
pub trait RouterColumns: Sync {
    /// c0.xa: 64 columns in bit order.
    fn xa(&self) -> &[usize];
    /// c0.b bits 0..5: the shift amount.
    fn amount(&self) -> &[usize];
    /// c0.offset: 3 columns.
    fn offset(&self) -> &[usize];
    /// c0.memory_access (g).
    fn memory_access(&self) -> usize;
    /// c0.rv2: 64 columns, read by the store rows' builder only.
    fn rv2(&self) -> &[usize];
    /// The claim on committed column `z` at the cycle point `r_u` (the store Router's g output).
    fn column_claim(&self, z: usize, r_u: &[K], value: K) -> Claim;
}

impl RouterColumns for Columns {
    fn xa(&self) -> &[usize] {
        &self.xa
    }
    fn amount(&self) -> &[usize] {
        &self.amount
    }
    fn offset(&self) -> &[usize] {
        &self.offset
    }
    fn memory_access(&self) -> usize {
        self.memory_access
    }
    fn rv2(&self) -> &[usize] {
        &self.rv2
    }
    fn column_claim(&self, z: usize, r_u: &[K], value: K) -> Claim {
        self.map.column_claim(z, r_u, value)
    }
}

// ---------------------------------------------------------------------------------------------
// Public tensors (T72; exec.rs shift_route / load_route / store_route)
// ---------------------------------------------------------------------------------------------

/// The universal shift Router's kind set. Kind 0 (the RV64IMAC protocol's EEI) has the six RISC-V kinds, and kinds 6 and 7 are
/// padding. Kind 1 (Jolt mode, specs/binary-jolt/jolt/J11-inlines.md J11.4) adds kind 6 = ROTR (64-bit
/// rotate right by s) and kind 7 = ROTRW (s < 32: the 32-bit rotation of the low word, zero-extended) / REV8W
/// (s >= 32: each 32-bit half byte-reversed). Kind 0 takes the RV64IMAC protocol's tensor and code path bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftKinds {
    /// the RV64IMAC protocol and kind 0: SLL64 SRL64 SRA64 SLLW SRLW SRAW.
    Rv64,
    /// kind 1: the six, then ROTR and ROTRW/REV8W.
    Jolt,
}

impl ShiftKinds {
    /// Number of kinds the tensor supports (3 kind bits either way).
    pub const fn count(self) -> usize {
        match self {
            ShiftKinds::Rv64 => tensor::SHIFT_KINDS,
            ShiftKinds::Jolt => tensor::SHIFT_KINDS_JOLT,
        }
    }
}

/// Sources of every Router output bit. Each tensor is 0/1; these list its support.
pub mod tensor {
    use super::ShiftKinds;

    /// Universal shift kinds SLL64 SRL64 SRA64 SLLW SRLW SRAW (3 kind bits; 6, 7 are padding).
    pub const SHIFT_KINDS: usize = 6;
    /// Kind 1's shift kinds: the six, then 6 = ROTR and 7 = ROTRW/REV8W (J11.4).
    pub const SHIFT_KINDS_JOLT: usize = 8;
    /// Kind 6 (ROTR).
    pub const ROTR: usize = 6;
    /// Kind 7 (ROTRW for s < 32, REV8W for s >= 32).
    pub const ROTRW_REV8W: usize = 7;
    /// The amount at which kind 7 is REV8W (J12.3; any s >= 32 is).
    pub const REV8W_AMOUNT: u64 = 32;

    /// R_sh(o, h, s, i) for the kind set `kinds`: the RV64IMAC protocol's [`shift_source`] for h < 6; for kind 1 also
    /// R_sh(o, 6, s, i) = [i = (o + s) mod 64], R_sh(o, 7, s, i) = [o < 32]·[i = (o + s) mod 32] for s < 32 and
    /// [i = 32·floor(o/32) + 8·(3 - floor((o mod 32)/8)) + o mod 8] for s >= 32 (J11.4 item 2).
    pub fn shift_source_k(kinds: ShiftKinds, o: usize, h: usize, s: usize) -> Option<usize> {
        match (kinds, h) {
            (ShiftKinds::Jolt, ROTR) => Some((o + s) % 64),
            (ShiftKinds::Jolt, ROTRW_REV8W) if s < 32 => (o < 32).then_some((o + s) % 32),
            (ShiftKinds::Jolt, ROTRW_REV8W) => Some(32 * (o / 32) + 8 * (3 - (o % 32) / 8) + o % 8),
            _ => shift_source(o, h, s),
        }
    }

    /// rx for one cycle: the XOR over the set bits of `q_kind` of each kind's route of `x` by s = b & 63, i.e.
    /// rx_o = XOR_h q_h · x[shift_source_k(kinds, o, h, s)]. For kind 0 it equals `exec::shift_route`; the kind-1
    /// executor uses it for ROTR, ROTRW and REV8W rows.
    pub fn shift_apply(kinds: ShiftKinds, q_kind: u8, b: u64, x: u64) -> u64 {
        let s = (b & 63) as usize;
        let mut y = 0u64;
        let mut q = q_kind;
        while q != 0 {
            let h = q.trailing_zeros() as usize;
            for o in 0..64 {
                if let Some(i) = shift_source_k(kinds, o, h, s) {
                    y ^= ((x >> i) & 1) << o;
                }
            }
            q &= q - 1;
        }
        y
    }

    /// Load kinds LB LH LW LD LBU LHU LWU (3 kind bits; 7 is padding).
    pub const LOAD_KINDS: usize = 7;
    /// Store kinds SB SH SW SD (2 kind bits).
    pub const STORE_KINDS: usize = 4;

    /// R_sh(o, h, s, i) = 1 exactly at i = shift_source(o, h, s) (onecycle_router.source).
    pub fn shift_source(o: usize, h: usize, s: usize) -> Option<usize> {
        if h >= SHIFT_KINDS {
            return None;
        }
        let width = if h < 3 { 64 } else { 32 };
        let a = s % width;
        let out = if h < 3 { o } else { o.min(31) };
        match h % 3 {
            0 => (out >= a).then(|| out - a),
            1 => (out + a < width).then_some(out + a),
            _ => Some((out + a).min(width - 1)),
        }
    }

    /// R_ld(o, x, h, a) = 1 exactly at x = load_source(o, h, a) (datapath.load_sources): bit o < w
    /// reads 8a + o, LB/LH/LW fill o >= w from 8a + w - 1, and sources >= 64 are absent.
    pub fn load_source(o: usize, h: usize, a: usize) -> Option<usize> {
        const BYTES: [usize; LOAD_KINDS] = [1, 2, 4, 8, 1, 2, 4];
        if h >= LOAD_KINDS {
            return None;
        }
        let (w, base) = (8 * BYTES[h], 8 * a);
        let x = if o < w {
            base + o
        } else if h < 3 {
            base + w - 1
        } else {
            return None;
        };
        (x < 64).then_some(x)
    }

    /// R_st(o, x, h, a) = 1 exactly at x = o (old word) and x = 64 + o - 8a (store source) for o in
    /// the window [8a, min(8a + w, 64)) (datapath.store_sources).
    pub fn store_sources(o: usize, h: usize, a: usize) -> Option<[usize; 2]> {
        const BYTES: [usize; STORE_KINDS] = [1, 2, 4, 8];
        let (lo, w) = (8 * a, 8 * BYTES[h]);
        (lo <= o && o < (lo + w).min(64)).then(|| [o, 64 + o - lo])
    }
}

/// Verifier: R~_sh(r_o, eta, sigma, iota) in O(64 * 6 * 64) from the sparse tensor.
pub fn shift_mle(r_o: &[K], eta: &[K], sigma: &[K], iota: &[K]) -> K {
    shift_mle_k(ShiftKinds::Rv64, r_o, eta, sigma, iota)
}

/// R~_sh of the kind set `kinds` (kind 0: the RV64IMAC protocol's; kind 1: with ROTR and ROTRW/REV8W).
pub fn shift_mle_k(kinds: ShiftKinds, r_o: &[K], eta: &[K], sigma: &[K], iota: &[K]) -> K {
    assert_eq!((r_o.len(), eta.len(), sigma.len(), iota.len()), (6, 3, 6, 6), "R_sh point arity");
    let (eo, eh, es, ei) = (eq_table(r_o), eq_table(eta), eq_table(sigma), eq_table(iota));
    let mut total = Acc::default();
    for (h, &e_h) in eh.iter().enumerate().take(kinds.count()) {
        let mut by_kind = Acc::default();
        for (s, &e_s) in es.iter().enumerate() {
            let mut inner = Acc::default();
            for (o, &e_o) in eo.iter().enumerate() {
                if let Some(i) = tensor::shift_source_k(kinds, o, h, s) {
                    inner.fmadd(e_o, ei[i]);
                }
            }
            by_kind.fmadd(e_s, inner.reduce());
        }
        total.fmadd(e_h, by_kind.reduce());
    }
    total.reduce()
}

/// Verifier: R~_ld(r_o, xi, eta, alpha) in O(64 * 7 * 8) from the sparse tensor.
pub fn load_mle(r_o: &[K], xi: &[K], eta: &[K], alpha: &[K]) -> K {
    assert_eq!((r_o.len(), xi.len(), eta.len(), alpha.len()), (6, 6, 3, 3), "R_ld point arity");
    let (eo, ex, eh, ea) = (eq_table(r_o), eq_table(xi), eq_table(eta), eq_table(alpha));
    let mut total = Acc::default();
    for (h, &e_h) in eh.iter().enumerate().take(tensor::LOAD_KINDS) {
        let mut by_kind = Acc::default();
        for (a, &e_a) in ea.iter().enumerate() {
            let mut inner = Acc::default();
            for (o, &e_o) in eo.iter().enumerate() {
                if let Some(x) = tensor::load_source(o, h, a) {
                    inner.fmadd(e_o, ex[x]);
                }
            }
            by_kind.fmadd(e_a, inner.reduce());
        }
        total.fmadd(e_h, by_kind.reduce());
    }
    total.reduce()
}

/// Verifier: R~_st(r_o, xi, eta, alpha) in O(64 * 4 * 8) from the sparse tensor; xi has 7
/// coordinates (x_6 = 0: old word, x_6 = 1: store source).
pub fn store_mle(r_o: &[K], xi: &[K], eta: &[K], alpha: &[K]) -> K {
    assert_eq!((r_o.len(), xi.len(), eta.len(), alpha.len()), (6, 7, 2, 3), "R_st point arity");
    let (eo, ex, eh, ea) = (eq_table(r_o), eq_table(xi), eq_table(eta), eq_table(alpha));
    let mut total = Acc::default();
    for (h, &e_h) in eh.iter().enumerate().take(tensor::STORE_KINDS) {
        let mut by_kind = Acc::default();
        for (a, &e_a) in ea.iter().enumerate() {
            let mut inner = Acc::default();
            for (o, &e_o) in eo.iter().enumerate() {
                if let Some([old, src]) = tensor::store_sources(o, h, a) {
                    inner.fmadd(e_o, ex[old] + ex[src]);
                }
            }
            by_kind.fmadd(e_a, inner.reduce());
        }
        total.fmadd(e_h, by_kind.reduce());
    }
    total.reduce()
}

/// Prover: R(r_o, .) contracted over o as a dense table in binding order (low variable first).
fn contract(r_o: &[K], size: usize, support: impl Fn(&mut dyn FnMut(usize, usize))) -> Vec<K> {
    let eo = eq_table(r_o);
    let mut t = vec![zero(); size];
    support(&mut |o, idx| t[idx] += eo[o]);
    t
}

/// Shift: index h | s << 3 | i << 9.
fn shift_contract(r_o: &[K], kinds: ShiftKinds) -> Vec<K> {
    contract(r_o, 1 << 15, |add| {
        for h in 0..kinds.count() {
            for s in 0..64 {
                for o in 0..64 {
                    if let Some(i) = tensor::shift_source_k(kinds, o, h, s) {
                        add(o, h | s << 3 | i << 9);
                    }
                }
            }
        }
    })
}

/// Load: index h | x << 3 | a << 9.
fn load_contract(r_o: &[K]) -> Vec<K> {
    contract(r_o, 1 << 12, |add| {
        for h in 0..tensor::LOAD_KINDS {
            for a in 0..8 {
                for o in 0..64 {
                    if let Some(x) = tensor::load_source(o, h, a) {
                        add(o, h | x << 3 | a << 9);
                    }
                }
            }
        }
    })
}

/// Store: index h | x << 2 | a << 9.
fn store_contract(r_o: &[K]) -> Vec<K> {
    contract(r_o, 1 << 12, |add| {
        for h in 0..tensor::STORE_KINDS {
            for a in 0..8 {
                for o in 0..64 {
                    if let Some(xs) = tensor::store_sources(o, h, a) {
                        for x in xs {
                            add(o, h | x << 2 | a << 9);
                        }
                    }
                }
            }
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Prover witness: compact per-cycle rows
// ---------------------------------------------------------------------------------------------

/// Shift Router witness of one cycle: Q_kind (Shout), the amount c0.b[0..6] and XA (committed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShiftRow {
    pub q_kind: u8,
    pub amount: u8,
    pub xa: u64,
}

/// Load Router witness of one cycle: Q_ld (Shout), the committed offset and ramrv (RAM Twist).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadRow {
    pub q_ld: u8,
    pub offset: u8,
    pub ramrv: u64,
}

/// Store Router witness of one cycle: g = memory_access and the offset (committed), Q_st
/// (Shout), ramrv (RAM Twist), rv2 (register Twist) and the committed Inc_ram word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreRow {
    pub memory_access: bool,
    pub q_st: u8,
    pub offset: u8,
    pub ramrv: u64,
    pub rv2: u64,
    pub inc_ram: u64,
}

/// A Router's per-cycle rows, read by cycle: stored rows (a slice) or rows assembled from
/// narrower columns ([`ShiftCols`], [`LoadCols`], [`StoreCols`]).
pub trait Rows<R>: Sync {
    fn len(&self) -> usize;
    fn get(&self, t: usize) -> R;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<R: Copy + Sync> Rows<R> for [R] {
    fn len(&self) -> usize {
        <[R]>::len(self)
    }
    #[inline]
    fn get(&self, t: usize) -> R {
        self[t]
    }
}

impl<R: Copy + Sync> Rows<R> for Vec<R> {
    fn len(&self) -> usize {
        <[R]>::len(self)
    }
    #[inline]
    fn get(&self, t: usize) -> R {
        self[t]
    }
}

impl<R: Copy + Sync> Rows<R> for PooledRows<R> {
    fn len(&self) -> usize {
        <[R]>::len(self)
    }
    #[inline]
    fn get(&self, t: usize) -> R {
        self[t]
    }
}

impl<R, T: Rows<R> + ?Sized> Rows<R> for &T {
    fn len(&self) -> usize {
        (**self).len()
    }
    #[inline]
    fn get(&self, t: usize) -> R {
        (**self).get(t)
    }
}

/// Shift rows as columns: q_kind | amount << 8 per cycle, and xa (pooled).
pub struct ShiftCols {
    small: Vec<u16>,
    xa: Vec<u64>,
}

/// Load rows as columns: q_ld | offset << 8 per cycle; ramrv is the trace column (held while the
/// rows live).
pub struct LoadCols<'a> {
    small: Vec<u16>,
    ramrv: std::sync::RwLockReadGuard<'a, Vec<u64>>,
}

/// Store rows as columns: memory_access | offset << 1 | q_st << 4 per cycle, and rv2 (pooled);
/// ramrv and Inc_ram are the trace columns.
pub struct StoreCols<'a> {
    small: Vec<u8>,
    rv2: Vec<u64>,
    ramrv: std::sync::RwLockReadGuard<'a, Vec<u64>>,
    inc_ram: &'a [u64],
}

impl Rows<ShiftRow> for ShiftCols {
    fn len(&self) -> usize {
        self.small.len()
    }
    #[inline]
    fn get(&self, t: usize) -> ShiftRow {
        let s = self.small[t];
        ShiftRow { q_kind: s as u8, amount: (s >> 8) as u8, xa: self.xa[t] }
    }
}

impl Rows<LoadRow> for LoadCols<'_> {
    fn len(&self) -> usize {
        self.small.len()
    }
    #[inline]
    fn get(&self, t: usize) -> LoadRow {
        let s = self.small[t];
        LoadRow { q_ld: s as u8, offset: (s >> 8) as u8, ramrv: self.ramrv[t] }
    }
}

impl Rows<StoreRow> for StoreCols<'_> {
    fn len(&self) -> usize {
        self.small.len()
    }
    #[inline]
    fn get(&self, t: usize) -> StoreRow {
        let s = self.small[t];
        StoreRow { memory_access: s & 1 == 1, q_st: s >> 4, offset: (s >> 1) & 7, ramrv: self.ramrv[t], rv2: self.rv2[t], inc_ram: self.inc_ram[t] }
    }
}

impl Drop for ShiftCols {
    fn drop(&mut self) {
        crate::pool::give(std::mem::take(&mut self.xa));
    }
}

impl Drop for StoreCols<'_> {
    fn drop(&mut self) {
        crate::pool::give(std::mem::take(&mut self.rv2));
    }
}

/// Per-cycle values (<= 64 bits) of the given columns (indices into the chunk words `cw`, see
/// [`Planes::reader`]) over the chunk's 64 cycles, bit j = column j.
fn chunk_bits(cw: &[u64], cols: &[usize]) -> [u64; 64] {
    assert!(cols.len() <= 64);
    let mut m = [0u64; 64];
    for (mi, &z) in m.iter_mut().zip(cols) {
        *mi = cw[z];
    }
    transpose64(&mut m);
    m
}

/// The store rows read rv2 from the planes: the circuit's c0.rv2 must be 64 columns.
fn check_rv2(cols: &Columns) {
    assert_eq!(cols.rv2.len(), 64, "circuit role c0.rv2: 64 columns");
}

fn check_trace(trace: &TraceColumns, planes: &Planes) {
    let t = trace.len();
    assert!(t.is_power_of_two() && t >= 64 && planes.words * 64 == t, "trace and witness of 2^n >= 64 cycles");
}

/// One row per cycle, built per 64-cycle plane word by `fill(w, chunk words, rows)` into
/// uninitialized storage (the chunk words of reader `rd`).
fn build_rows<R: Send>(t: usize, rd: &Reader, fill: impl Fn(usize, &[u64], &mut [MaybeUninit<R>]) + Sync) -> Vec<R> {
    let mut out: Vec<R> = Vec::with_capacity(t);
    out.spare_capacity_mut()[..t].par_chunks_mut(64).enumerate().for_each_init(|| rd.buf(), |buf, (w, chunk)| fill(w, rd.chunk(w, buf), chunk));
    // SAFETY: every 64-cycle chunk was written in full by `fill` (it writes each slot once).
    unsafe { out.set_len(t) };
    out
}

pub fn shift_rows(cols: &Columns, rom: &Rom, trace: &TraceColumns, planes: &Planes) -> Vec<ShiftRow> {
    let _ph = crate::timing::span("router.rows.shift");
    check_trace(trace, planes);
    let (mut xa, mut am) = (cols.xa.clone(), cols.amount.clone());
    let rd = planes.reader(&mut [&mut xa, &mut am]);
    let fetch = trace.fetch.read();
    build_rows(trace.len(), &rd, |w, cw, rows| {
        let (xa, b) = (chunk_bits(cw, &xa), chunk_bits(cw, &am));
        for (u, row) in rows.iter_mut().enumerate() {
            let fetch = fetch[64 * w + u];
            row.write(ShiftRow { q_kind: rom.row(fetch as usize).q_kind, amount: b[u] as u8, xa: xa[u] });
        }
    })
}

pub fn load_rows(cols: &Columns, rom: &Rom, trace: &TraceColumns, planes: &Planes) -> Vec<LoadRow> {
    let _ph = crate::timing::span("router.rows.load");
    check_trace(trace, planes);
    let mut off = cols.offset.clone();
    let rd = planes.reader(&mut [&mut off]);
    let (fetch, ramrv) = (trace.fetch.read(), trace.ramrv.read());
    build_rows(trace.len(), &rd, |w, cw, rows| {
        let offset = chunk_bits(cw, &off);
        for (u, row) in rows.iter_mut().enumerate() {
            let t = 64 * w + u;
            row.write(LoadRow { q_ld: rom.row(fetch[t] as usize).q_ld, offset: offset[u] as u8, ramrv: ramrv[t] });
        }
    })
}

pub fn store_rows(cols: &Columns, rom: &Rom, trace: &TraceColumns, planes: &Planes) -> Vec<StoreRow> {
    let _ph = crate::timing::span("router.rows.store");
    check_trace(trace, planes);
    check_rv2(cols);
    // Bits 0..3: offset, bit 3: memory_access.
    let (mut bits, mut rv2c): (Vec<usize>, Vec<usize>) = (cols.offset.iter().copied().chain([cols.memory_access]).collect(), cols.rv2.clone());
    let rd = planes.reader(&mut [&mut bits, &mut rv2c]);
    let (fetch, ramrv) = (trace.fetch.read(), trace.ramrv.read());
    build_rows(trace.len(), &rd, |w, cw, rows| {
        let (v, rv2) = (chunk_bits(cw, &bits), chunk_bits(cw, &rv2c));
        for (u, row) in rows.iter_mut().enumerate() {
            let t = 64 * w + u;
            row.write(StoreRow {
                memory_access: v[u] >> 3 & 1 == 1,
                q_st: rom.row(fetch[t] as usize).q_st,
                offset: (v[u] & 7) as u8,
                ramrv: ramrv[t],
                rv2: rv2[u],
                inc_ram: trace.inc_ram[t],
            });
        }
    })
}

/// The shift and load rows (as `shift_rows` and `load_rows`) from one pass over the trace columns
/// and the planes, as columns ([`ShiftCols`], [`LoadCols`]): each cycle's columns and its ROM row
/// are read once for both, and the rows keep only what the trace columns do not hold.
pub fn shift_load_rows<'a>(cols: &Columns, rom: &Rom, trace: &'a TraceColumns, planes: &Planes) -> (ShiftCols, LoadCols<'a>) {
    let _ph = crate::timing::span("router.rows");
    check_trace(trace, planes);
    let t = trace.len();
    let (mut sh_small, mut ld_small, mut xa_col) = (Vec::<u16>::with_capacity(t), Vec::<u16>::with_capacity(t), crate::pool::storage::<u64>(t));
    let (mut xc, mut am, mut oc) = (cols.xa.clone(), cols.amount.clone(), cols.offset.clone());
    let rd = planes.reader(&mut [&mut xc, &mut am, &mut oc]);
    let fetch_col = trace.fetch.read();
    sh_small.spare_capacity_mut()[..t]
        .par_chunks_mut(64)
        .zip(ld_small.spare_capacity_mut()[..t].par_chunks_mut(64))
        .zip(xa_col.spare_capacity_mut()[..t].par_chunks_mut(64))
        .enumerate()
        .for_each_init(|| rd.buf(), |buf, (w, ((ss, ls), xs))| {
            let cw = rd.chunk(w, buf);
            let (xa, b, off) = (chunk_bits(cw, &xc), chunk_bits(cw, &am), chunk_bits(cw, &oc));
            let fetch = &fetch_col[64 * w..64 * w + ss.len()];
            for u in 0..ss.len() {
                let row = rom.row(fetch[u] as usize);
                ss[u].write(row.q_kind as u16 | ((b[u] as u8 as u16) << 8));
                ls[u].write(row.q_ld as u16 | ((off[u] as u8 as u16) << 8));
                xs[u].write(xa[u]);
            }
        });
    // SAFETY: every 64-cycle chunk of the three columns was written in full above.
    unsafe {
        sh_small.set_len(t);
        ld_small.set_len(t);
        xa_col.set_len(t);
    }
    (ShiftCols { small: sh_small, xa: xa_col }, LoadCols { small: ld_small, ramrv: trace.ramrv.read() })
}

/// The store rows (as `store_rows`) as columns ([`StoreCols`]), built when the store Router runs
/// (after the M block) rather than with the shift and load rows, so they are not held across the
/// stages between.
pub fn store_rows_pooled<'a>(cols: &Columns, rom: &Rom, trace: &'a TraceColumns, planes: &Planes) -> StoreCols<'a> {
    let _ph = crate::timing::span("router.rows.store");
    check_trace(trace, planes);
    check_rv2(cols);
    let t = trace.len();
    let (mut bits, mut rv2c): (Vec<usize>, Vec<usize>) = (cols.offset.iter().copied().chain([cols.memory_access]).collect(), cols.rv2.clone());
    let rd = planes.reader(&mut [&mut bits, &mut rv2c]);
    let (mut small, mut rv2_col) = (Vec::<u8>::with_capacity(t), crate::pool::storage::<u64>(t));
    let fetch_col = trace.fetch.read();
    small.spare_capacity_mut()[..t].par_chunks_mut(64).zip(rv2_col.spare_capacity_mut()[..t].par_chunks_mut(64)).enumerate().for_each_init(
        || rd.buf(),
        |buf, (w, (ss, rs))| {
            let cw = rd.chunk(w, buf);
            let (v, rv2) = (chunk_bits(cw, &bits), chunk_bits(cw, &rv2c));
            let fetch = &fetch_col[64 * w..64 * w + ss.len()];
            for u in 0..ss.len() {
                let q_st = rom.row(fetch[u] as usize).q_st;
                assert!(q_st < 16, "q_st: 4 bits");
                ss[u].write((v[u] >> 3 & 1) as u8 | ((v[u] & 7) as u8) << 1 | q_st << 4);
                rs[u].write(rv2[u]);
            }
        },
    );
    // SAFETY: every 64-cycle chunk of both columns was written in full above.
    unsafe {
        small.set_len(t);
        rv2_col.set_len(t);
    }
    StoreCols { small, rv2: rv2_col, ramrv: trace.ramrv.read(), inc_ram: &trace.inc_ram }
}

// ---------------------------------------------------------------------------------------------
// Kind 1 (the Jolt mode): rows over the code table
// ---------------------------------------------------------------------------------------------

/// The Routers' rows in kind 1 (specs/binary-jolt/jolt/J9-program.md J9.1, J11-inlines.md J11.4): as the RV64IMAC protocol's
/// [`shift_load_rows`] and [`store_rows_pooled`], with the selectors q_kind, q_ld, q_st of the code-table row each
/// cycle fetches (the table's column groups) in place of the RV64IMAC protocol's ROM row, and the columns behind [`RouterColumns`].
/// The rows are the RV64IMAC protocol's structs, so the Routers' sumchecks are unchanged; the shift Router runs with
/// [`ShiftKinds::Jolt`]. The kind-1 trace (J4x) supplies the per-cycle fetch coordinate pc_F and the ramrv and
/// Inc_ram columns.
pub mod kind1 {
    use super::*;
    use crate::jolt_mode::table::wvec::RowJ;
    use crate::jolt_mode::table::TableJ;
    use std::sync::RwLockReadGuard;

    /// What the Routers read from the kind-1 code table: the row the fetch coordinate pc_F selects (J9.1).
    pub trait FetchTable: Sync {
        fn row_at(&self, pc_f: u64) -> &RowJ;
    }

    impl FetchTable for TableJ {
        fn row_at(&self, pc_f: u64) -> &RowJ {
            self.fetch(pc_f)
        }
    }

    fn check_lengths(t: usize, planes: &Planes) {
        assert!(t.is_power_of_two() && t >= 64 && planes.words * 64 == t, "trace and witness of 2^n >= 64 cycles");
    }

    /// The shift and load rows of every cycle t, as columns: q_kind and q_ld of the table row at `pc_f(t)`; xa, the
    /// amount bits and the offset bits from the planes; ramrv from the trace column (held while the rows live).
    pub fn shift_load_rows<'a, C: RouterColumns + ?Sized, T: FetchTable + ?Sized>(
        cols: &C,
        table: &T,
        pc_f: impl Fn(usize) -> u64 + Sync,
        ramrv: RwLockReadGuard<'a, Vec<u64>>,
        planes: &Planes,
    ) -> (ShiftCols, LoadCols<'a>) {
        let _ph = crate::timing::span("router.rows.kind1");
        let t = ramrv.len();
        check_lengths(t, planes);
        let (mut sh_small, mut ld_small, mut xa_col) = (Vec::<u16>::with_capacity(t), Vec::<u16>::with_capacity(t), crate::pool::storage::<u64>(t));
        let (mut xc, mut am, mut oc) = (cols.xa().to_vec(), cols.amount().to_vec(), cols.offset().to_vec());
        let rd = planes.reader(&mut [&mut xc, &mut am, &mut oc]);
        sh_small.spare_capacity_mut()[..t]
            .par_chunks_mut(64)
            .zip(ld_small.spare_capacity_mut()[..t].par_chunks_mut(64))
            .zip(xa_col.spare_capacity_mut()[..t].par_chunks_mut(64))
            .enumerate()
            .for_each_init(|| rd.buf(), |buf, (w, ((ss, ls), xs))| {
                let cw = rd.chunk(w, buf);
                let (xa, b, off) = (chunk_bits(cw, &xc), chunk_bits(cw, &am), chunk_bits(cw, &oc));
                for u in 0..ss.len() {
                    let row = table.row_at(pc_f(64 * w + u));
                    ss[u].write(row.q_kind as u16 | ((b[u] as u8 as u16) << 8));
                    ls[u].write(row.q_ld as u16 | ((off[u] as u8 as u16) << 8));
                    xs[u].write(xa[u]);
                }
            });
        // SAFETY: every 64-cycle chunk of the three columns was written in full above.
        unsafe {
            sh_small.set_len(t);
            ld_small.set_len(t);
            xa_col.set_len(t);
        }
        (ShiftCols { small: sh_small, xa: xa_col }, LoadCols { small: ld_small, ramrv })
    }

    /// The store rows of every cycle t, as columns: q_st of the table row at `pc_f(t)` (P2′: below 16); g and the
    /// offset bits and rv2 from the planes; ramrv and Inc_ram from the trace columns.
    pub fn store_rows<'a, C: RouterColumns + ?Sized, T: FetchTable + ?Sized>(
        cols: &C,
        table: &T,
        pc_f: impl Fn(usize) -> u64 + Sync,
        ramrv: RwLockReadGuard<'a, Vec<u64>>,
        inc_ram: &'a [u64],
        planes: &Planes,
    ) -> StoreCols<'a> {
        let _ph = crate::timing::span("router.rows.store.kind1");
        let t = ramrv.len();
        check_lengths(t, planes);
        assert_eq!(inc_ram.len(), t, "Inc_ram: one word per cycle");
        assert_eq!(cols.rv2().len(), 64, "c0.rv2: 64 columns");
        // Bits 0..3: offset, bit 3: memory_access.
        let (mut bits, mut rv2c): (Vec<usize>, Vec<usize>) = (cols.offset().iter().copied().chain([cols.memory_access()]).collect(), cols.rv2().to_vec());
        let rd = planes.reader(&mut [&mut bits, &mut rv2c]);
        let (mut small, mut rv2_col) = (Vec::<u8>::with_capacity(t), crate::pool::storage::<u64>(t));
        small.spare_capacity_mut()[..t].par_chunks_mut(64).zip(rv2_col.spare_capacity_mut()[..t].par_chunks_mut(64)).enumerate().for_each_init(
            || rd.buf(),
            |buf, (w, (ss, rs))| {
                let cw = rd.chunk(w, buf);
                let (v, rv2) = (chunk_bits(cw, &bits), chunk_bits(cw, &rv2c));
                for u in 0..ss.len() {
                    let q_st = table.row_at(pc_f(64 * w + u)).q_st;
                    assert!(q_st < 16, "q_st: 4 bits (P2′)");
                    ss[u].write((v[u] >> 3 & 1) as u8 | ((v[u] & 7) as u8) << 1 | q_st << 4);
                    rs[u].write(rv2[u]);
                }
            },
        );
        // SAFETY: every 64-cycle chunk of both columns was written in full above.
        unsafe {
            small.set_len(t);
            rv2_col.set_len(t);
        }
        StoreCols { small, rv2: rv2_col, ramrv, inc_ram }
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

fn log2_len(t: usize) -> usize {
    assert!(t.is_power_of_two() && t >= 2, "2^n cycles");
    t.trailing_zeros() as usize
}

/// The rows' constant tail: the longest run of rows equal to the last one, ending there (a trace's
/// halted padding). Found from the end, in parallel blocks, so the work follows the tail. The
/// padding-aware passes skip the split-eq blocks inside it and weigh its one row by their eq mass,
/// which gives the dense passes' field elements for any rows (only this data property is used).
fn rows_tail<R: Copy + PartialEq + Send + Sync, T: Rows<R> + ?Sized>(rows: &T) -> std::ops::Range<usize> {
    let n = rows.len();
    if crate::witness::dense_passes() {
        return n..n;
    }
    if n == 0 {
        return 0..0;
    }
    let last = rows.get(n - 1);
    crate::eq::run_start(n, |i| rows.get(i) == last)..n
}

/// The pairs (2j, 2j + 1), or groups of `per` consecutive entries, that lie in `tail`.
fn tail_groups(tail: &std::ops::Range<usize>, per: usize) -> std::ops::Range<usize> {
    let (a, b) = (tail.start.div_ceil(per), tail.end / per);
    a..b.max(a)
}

/// (q0, q2..qM) of one pair of equal entries `a` (the tail's): the product's constant term only.
fn tail_coeffs<const M: usize>(a: &[K], coeffs: &(impl Fn(&[V; M], &[V; M]) -> [V; M] + Sync)) -> [K; M] {
    let av: [V; M] = std::array::from_fn(|i| V::of(a[i]));
    coeffs(&av, &[V::zero(); M]).map(V::get)
}

/// t[m] = sum of the weights selected by the bits of m.
fn subset_sums(w: &[K]) -> Vec<K> {
    let mut t = vec![zero(); 1 << w.len()];
    for (i, &wi) in w.iter().enumerate() {
        let step = 1usize << i;
        for m in 0..step {
            t[m + step] = t[m] + wi;
        }
    }
    t
}

/// W = sum_t eq(p, t) * (per-cycle sparse contribution), as a dense table of `size` entries.
/// `visit(row, e_lo, e_hi, w)` adds the cycle's contribution scaled by e = e_lo * e_hi into w;
/// it multiplies only for the cycles that contribute. `visit` writes a layout with the source bit
/// fastest, so one cycle's writes are adjacent; `binding(k)` maps that index to the binding-order
/// index. A few contiguous chunks per thread each fill one private table, and the tables are
/// summed in parallel.
fn scatter<R>(
    rows: &(impl Rows<R> + ?Sized),
    p: &[K],
    size: usize,
    visit: impl Fn(&R, K, K, &mut [K]) + Sync,
    binding: impl Fn(usize) -> usize,
    tail: &std::ops::Range<usize>,
) -> Vec<K> {
    let split = p.len() / 2;
    let (e_lo, e_hi) = (eq_table(&p[..split]), eq_table(&p[split..]));
    let lo_len = e_lo.len();
    // Padding-aware: the blocks of rows inside the tail are not visited; the tail row's
    // contribution takes their eq mass.
    let hole = crate::eq::hole_blocks(e_hi.len(), lo_len, tail);
    let per = e_hi.len().div_ceil(2 * rayon::current_num_threads()).max(1);
    let parts: Vec<Vec<K>> = e_hi
        .par_chunks(per)
        .enumerate()
        .map(|(c, ehs)| {
            let mut w = vec![zero(); size];
            for (k, &eh) in ehs.iter().enumerate() {
                let hi = c * per + k;
                if hole.contains(&hi) {
                    continue;
                }
                for (j, &el) in e_lo.iter().enumerate() {
                    visit(&rows.get(hi * lo_len + j), el, eh, &mut w);
                }
            }
            w
        })
        .collect();
    let mut tail_w = Vec::new();
    if !hole.is_empty() {
        tail_w = vec![zero(); size];
        visit(&rows.get(tail.start), crate::eq::hole_mass(&e_hi, hole.clone()), one(), &mut tail_w);
    }
    let summed: Vec<K> = (0..size)
        .into_par_iter()
        .with_min_len(1 << 10)
        .map(|k| parts.iter().fold(if tail_w.is_empty() { zero() } else { tail_w[k] }, |acc, w| acc + w[k]))
        .collect();
    let mut out = vec![zero(); size];
    for (k, v) in summed.into_iter().enumerate() {
        out[binding(k)] = v;
    }
    out
}

/// Degree-2 rounds of sum_y a(y) b(y) over log2(len) variables, low first. Returns the point and
/// the folded a~(point), b~(point).
fn dense_rounds<P: ProverTr + ?Sized>(tr: &mut P, mut a: Vec<K>, mut b: Vec<K>, grind: u32) -> (Vec<K>, K, K) {
    let vars = log2_len(a.len());
    let mut point = Vec::with_capacity(vars);
    for _ in 0..vars {
        let half = a.len() / 2;
        let (mut c0, mut c2, mut at1) = (zero(), zero(), zero());
        for j in 0..half {
            let (a0, a1, b0, b1) = (a[2 * j], a[2 * j + 1], b[2 * j], b[2 * j + 1]);
            c0 += a0 * b0;
            at1 += a1 * b1;
            c2 += (a0 + a1) * (b0 + b1);
        }
        // s(1) = c0 + c1 + c2 in characteristic 2.
        let coeffs = [c0, at1 + c0 + c2, c2];
        let r = prove_round(tr, &coeffs, grind);
        for v in [&mut a, &mut b] {
            for j in 0..half {
                v[j] = v[2 * j] + r * (v[2 * j] + v[2 * j + 1]);
            }
            v.truncate(half);
        }
        point.push(r);
    }
    (point, a[0], b[0])
}

/// (q0, q2, q3) of prod_{j<3} (a_j + s_j X), in vector registers (sums of two products are
/// reduced once).
#[inline(always)]
fn coeffs3(a: &[V; 3], s: &[V; 3]) -> [V; 3] {
    let p0 = mul(a[0], a[1]);
    let p2 = mul(s[0], s[1]);
    let p1 = mul(a[0].add(s[0]), a[1].add(s[1])).add3(p0, p2);
    let mut c2 = Wide::zero();
    c2.madd2(p1, s[2]);
    c2.madd2(p2, a[2]);
    [mul(p0, a[2]), c2.reduced(), mul(p2, s[2])]
}

/// (q0, q2, q3, q4) of prod_{j<4} (a_j + s_j X), in vector registers.
#[inline(always)]
fn coeffs4(a: &[V; 4], s: &[V; 4]) -> [V; 4] {
    let (a0, a2) = (mul(a[0], a[1]), mul(s[0], s[1]));
    let a1 = mul(a[0].add(s[0]), a[1].add(s[1])).add3(a0, a2);
    let (b0, b2) = (mul(a[2], a[3]), mul(s[2], s[3]));
    let b1 = mul(a[2].add(s[2]), a[3].add(s[3])).add3(b0, b2);
    // q2 = a0 b2 + a1 b1 + a2 b0 and q3 = (a1 + a2)(b1 + b2) + a1 b1 + a2 b2, each reduced once.
    let (mut q2, mut q3, mut m22) = (Wide::zero(), Wide::zero(), Wide::zero());
    q2.madd2(a0, b2);
    q2.madd2(a1, b1);
    q2.madd2(a2, b0);
    m22.madd2(a2, b2);
    q3.madd2(a1.add(a2), b1.add(b2));
    q3.madd2(a1, b1);
    q3.merge(m22);
    [mul(a0, b0), q2.reduced(), q3.reduced(), m22.reduced()]
}

/// N tables of `len` entries, stored back to back in one buffer (table i at [i len, (i + 1) len)),
/// filled in parallel chunks: `fill(start, chunks)` writes every entry start.. of every table, into
/// storage that is not initialized first. One buffer of N tables is large enough for the table
/// pool, so its pages are reused across stages instead of faulted in again.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"), allow(dead_code))]
fn fill_tables<const N: usize>(len: usize, fill: impl Fn(usize, &mut [&mut [MaybeUninit<K>]; N]) + Sync) -> Vec<K> {
    const CHUNK: usize = 1 << 12;
    let mut buf: Vec<K> = crate::pool::storage(N * len);
    let mut parts: Vec<Vec<&mut [MaybeUninit<K>]>> = (0..len.div_ceil(CHUNK)).map(|_| Vec::with_capacity(N)).collect();
    for table in buf.spare_capacity_mut()[..N * len].chunks_mut(len) {
        for (part, c) in parts.iter_mut().zip(table.chunks_mut(CHUNK)) {
            part.push(c);
        }
    }
    parts.into_par_iter().enumerate().for_each(|(k, part)| {
        let mut chunks: [&mut [MaybeUninit<K>]; N] = part.try_into().expect("one chunk per table");
        fill(k * CHUNK, &mut chunks);
    });
    // SAFETY: `fill` wrote every entry of every chunk, and the chunks cover the N tables.
    unsafe { buf.set_len(N * len) };
    buf
}

/// One cycle round over pairs (2m, 2m+1), m = hi * |e_lo| + lo, of
/// q(X) = sum_m eq(rest, m) prod_{j<M} (a_j(m) + s_j(m) X): returns (q0, q2..qM). `pair(m)` gives
/// (a, s), or None when f_0 vanishes on both entries.
/// Padding-aware: the blocks of pairs inside `tail` (pairs whose two entries are the tail value
/// `tail_q`'s, given as one pair's unweighted coefficients) are skipped and add `tail_q` times their
/// eq mass.
fn round_coeffs<const M: usize>(
    rest: &[K],
    pair: impl Fn(usize) -> Option<([V; M], [V; M])> + Sync,
    coeffs: &(impl Fn(&[V; M], &[V; M]) -> [V; M] + Sync),
    tail: &std::ops::Range<usize>,
    tail_q: Option<[K; M]>,
) -> [K; M] {
    let (lo_len, hole) = crate::sumcheck::pass_blocks(1 << rest.len(), tail_q.is_some().then_some(tail));
    let split = lo_len.trailing_zeros() as usize;
    let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table(&rest[split..]));
    // The eq-weighted coefficients of a block stay unreduced in registers (one reduction each).
    let mut q = e_hi
        .par_iter()
        .enumerate()
        .filter(|(hi, _)| !hole.contains(hi))
        .fold(
            || [zero(); M],
            |mut out, (hi, &eh)| {
                let mut inner = [Wide::zero(); M];
                for (lo, &el) in e_lo.iter().enumerate() {
                    if let Some((a, s)) = pair(hi * lo_len + lo) {
                        let w = Mul::new(el);
                        for (acc, c) in inner.iter_mut().zip(coeffs(&a, &s)) {
                            acc.madd(&w, c);
                        }
                    }
                }
                for (o, i) in out.iter_mut().zip(inner) {
                    *o += eh * i.get();
                }
                out
            },
        )
        .reduce(|| [zero(); M], |x, y| std::array::from_fn(|i| x[i] + y[i]));
    if let Some(tq) = tail_q.filter(|_| !hole.is_empty()) {
        let mass = crate::eq::hole_mass(&e_hi, hole);
        for (o, c) in q.iter_mut().zip(tq) {
            *o += mass * c;
        }
    }
    q
}

/// dst <- src(r, .): bind the low variable into a buffer of half the length.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"), allow(dead_code))]
fn fold_into(src: &[K], dst: &mut [K], r: K) {
    let m = Mul::new(r);
    dst.par_chunks_mut(1 << 12).zip(src.par_chunks(1 << 13)).for_each(|(d, p)| {
        for j in 0..d.len() {
            m.fold_at(p, 2 * j).put(d, j);
        }
    });
}

/// Cycle rounds of claim = sum_t eq(p, t) * scale * prod_{j<M} f_j(t), low variable first, degree
/// M + 1, with Gruen's factorization s(X) = pi * eq(p_j, X) * q(X).
///
/// `vals(row)` gives the per-cycle values of N >= M tables: the first M are the factors f_j and
/// the others are only folded alongside. `live(row)` may be false only where f_0(row) = 0; pairs
/// with f_0 = 0 on both entries are skipped, so the sparsest factor goes first. Round 0 runs on
/// the rows and the tables are materialized already bound to r_0 (T/2 entries each); later
/// rounds fold between two buffers per table allocated once. `coeffs` gives (q0, q2..qM) of one
/// pair's product. Returns the point and every table at it.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[allow(clippy::too_many_arguments)]
fn cycle_rounds<P: ProverTr + ?Sized, R, const N: usize, const M: usize>(
    tr: &mut P,
    p: &[K],
    scale: K,
    owned_rows: impl Rows<R>,
    vals: impl Fn(&R) -> [K; N] + Sync,
    live: impl Fn(&R) -> bool + Sync,
    mut claim: K,
    grind: u32,
    coeffs: impl Fn(&[V; M], &[V; M]) -> [V; M] + Sync,
    tail: std::ops::Range<usize>,
) -> Result<(Vec<K>, [K; N])> {
    let rows = &owned_rows;
    assert!(M <= N && rows.len() == 1 << p.len() && !p.is_empty());
    // Padding-aware: the rows `tail` are one row; its pairs add its product times their eq mass,
    // and its table entries are that row's values (written here without reading the rows).
    let tv: Option<[K; N]> = (!tail.is_empty()).then(|| vals(&rows.get(tail.start)));
    let tq = tv.map(|v| tail_coeffs::<M>(&v[..M], &coeffs));
    let mut te = tail_groups(&tail, 2);
    let mut pi = one();
    let mut point = Vec::with_capacity(p.len());
    let mut round = |q: [K; M], pj: K| -> Result<K> {
        let q = q.map(|c| c * scale);
        let s = gruen_coeffs(claim, pi, pj, q[0], &q[1..])?;
        let r = prove_round(tr, &s, grind);
        claim = poly_eval(&s, r);
        pi *= eq1(pj, r);
        Ok(r)
    };
    let q = round_coeffs(
        &p[1..],
        |m| {
            let (r0, r1) = (rows.get(2 * m), rows.get(2 * m + 1));
            if !live(&r0) && !live(&r1) {
                return None;
            }
            let (v0, v1) = (vals(&r0), vals(&r1));
            Some((std::array::from_fn(|i| V::of(v0[i])), std::array::from_fn(|i| V::of(v0[i]).add(V::of(v1[i])))))
        },
        &coeffs,
        &te,
        tq,
    );
    let r0 = round(q, p[0])?;
    point.push(r0);
    let half = rows.len() / 2;
    let m0 = Mul::new(r0);
    let mut tabs = fill_tables::<N>(half, |start, out| {
        for k in 0..out[0].len() {
            if let Some(v) = tv.filter(|_| te.contains(&(start + k))) {
                for (i, t) in out.iter_mut().enumerate() {
                    t[k].write(v[i]);
                }
                continue;
            }
            let (v0, v1) = (vals(&rows.get(2 * (start + k))), vals(&rows.get(2 * (start + k) + 1)));
            for (i, t) in out.iter_mut().enumerate() {
                t[k].write(m0.fold(V::of(v0[i]), V::of(v1[i])).get());
            }
        }
    });
    // The rows are read only for round 0 and these tables.
    drop(owned_rows);
    // Tables of one buffer sit `ts` (resp. `ss`) apart; every fold writes the entries the next
    // round reads, so stale pooled storage is fine.
    let (mut ts, mut ss) = (half, (half / 2).max(1));
    let mut spare: Vec<K> = crate::pool::take(N * ss);
    let mut len = half;
    for (j, &pj) in p.iter().enumerate().skip(1) {
        let t: [&[K]; N] = std::array::from_fn(|i| &tabs[i * ts..i * ts + len]);
        // The tables hold every entry; entries `te` are the tail row's, so their pairs are skipped.
        let tp = tail_groups(&te, 2);
        let q = round_coeffs(
            &p[j + 1..],
            |m| {
                let (x0, x1) = (t[0][2 * m], t[0][2 * m + 1]);
                if x0 == zero() && x1 == zero() {
                    return None;
                }
                let v0: [V; M] = std::array::from_fn(|i| V::at(t[i], 2 * m));
                Some((v0, std::array::from_fn(|i| v0[i].add(V::at(t[i], 2 * m + 1)))))
            },
            &coeffs,
            &tp,
            tq,
        );
        te = tp;
        let r = round(q, pj)?;
        for i in 0..N {
            fold_into(&tabs[i * ts..i * ts + len], &mut spare[i * ss..i * ss + len / 2], r);
        }
        std::mem::swap(&mut tabs, &mut spare);
        std::mem::swap(&mut ts, &mut ss);
        len /= 2;
        point.push(r);
    }
    let finals = std::array::from_fn(|i| tabs[i * ts]);
    crate::pool::give(tabs);
    crate::pool::give(spare);
    Ok((point, finals))
}

/// N tables of field values in one buffer, written by the tasks of a fused pass.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[derive(Clone, Copy)]
struct SharedTables<const N: usize>([*mut K; N]);
// SAFETY: the tasks of a fused pass write disjoint entries (their own pairs).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
unsafe impl<const N: usize> Send for SharedTables<N> {}
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
unsafe impl<const N: usize> Sync for SharedTables<N> {}

/// `round_coeffs` over the pairs (2m, 2m+1) of new tables whose entries `src(m)` computes, which
/// the pass also writes: entry e of table i goes to dst[i] + e, with non-temporal stores
/// when `nt`. One pass both folds the tables and computes the next round's coefficients, instead
/// of a fold pass and a coefficient pass that read the tables twice.
///
/// # Safety
/// dst[i] + e is writable for i < N and e < 2^(len(rest) + 1), and no one else accesses it during
/// the pass.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
///
/// Padding-aware: the blocks of pairs inside `tail` (pairs of tail entries, whose one pair has the
/// unweighted coefficients `tail_q`) are neither computed nor written, and add `tail_q` times their
/// eq mass; returns the coefficients and the pairs skipped.
unsafe fn fused_coeffs<const N: usize, const M: usize>(
    rest: &[K],
    dst: SharedTables<N>,
    nt: bool,
    src: impl Fn(usize) -> ([V; N], [V; N]) + Sync,
    coeffs: &(impl Fn(&[V; M], &[V; M]) -> [V; M] + Sync),
    tail: &std::ops::Range<usize>,
    tail_q: Option<[K; M]>,
) -> ([K; M], std::ops::Range<usize>) {
    let (lo_len, hole) = crate::sumcheck::pass_blocks(1 << rest.len(), tail_q.is_some().then_some(tail));
    let split = lo_len.trailing_zeros() as usize;
    let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table(&rest[split..]));
    // Pairs per block: the block's entries of every table are written together (with `nt`,
    // whole lines non-temporally, see `simd::stream_copy`).
    const B: usize = 32;
    let mut q = e_hi
        .par_iter()
        .enumerate()
        .filter(|(hi, _)| !hole.contains(hi))
        .fold(
            || [zero(); M],
            |mut out, (hi, &eh)| {
                let dst = dst;
                let mut inner = [Wide::zero(); M];
                let mut buf = [[K::from_raw(0); 2 * B]; N];
                for lo0 in (0..lo_len).step_by(B) {
                    let cnt = B.min(lo_len - lo0);
                    for (k, &el) in e_lo[lo0..lo0 + cnt].iter().enumerate() {
                        let (x0, x1) = src(hi * lo_len + lo0 + k);
                        for i in 0..N {
                            x0[i].put(&mut buf[i], 2 * k);
                            x1[i].put(&mut buf[i], 2 * k + 1);
                        }
                        if x0[0].get() == zero() && x1[0].get() == zero() {
                            continue;
                        }
                        let a: [V; M] = std::array::from_fn(|i| x0[i]);
                        let s: [V; M] = std::array::from_fn(|i| x0[i].add(x1[i]));
                        let w = Mul::new(el);
                        for (acc, c) in inner.iter_mut().zip(coeffs(&a, &s)) {
                            acc.madd(&w, c);
                        }
                    }
                    let m0 = hi * lo_len + lo0;
                    for (i, b) in buf.iter().enumerate() {
                        // SAFETY: entries 2 m0 .. 2 (m0 + cnt) of table i belong to this task
                        // (caller); K is a 16-byte u128 wrapper.
                        let (d, s) = (dst.0[i].add(2 * m0) as *mut u128, b.as_ptr() as *const u128);
                        if nt {
                            crate::simd::stream_copy(d, s, 2 * cnt);
                        } else {
                            std::ptr::copy_nonoverlapping(s, d, 2 * cnt);
                        }
                    }
                }
                if nt {
                    crate::simd::stream_fence();
                }
                for (o, i) in out.iter_mut().zip(inner) {
                    *o += eh * i.get();
                }
                out
            },
        )
        .reduce(|| [zero(); M], |x, y| std::array::from_fn(|i| x[i] + y[i]));
    if let Some(tq) = tail_q.filter(|_| !hole.is_empty()) {
        let mass = crate::eq::hole_mass(&e_hi, hole.clone());
        for (o, c) in q.iter_mut().zip(tq) {
            *o += mass * c;
        }
    }
    (q, hole.start * lo_len..hole.end * lo_len)
}

/// Store `v` (one value per table) in entries `range` of the tables of `t` (the tail's values
/// where a pass is about to read).
///
/// # Safety
/// Every entry of `range` is in bounds of every table of `t`, and no one else accesses them.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
unsafe fn pad_tables<const N: usize>(t: SharedTables<N>, range: std::ops::Range<usize>, v: &[K; N]) {
    for (i, &x) in v.iter().enumerate() {
        for e in range.clone() {
            t.0[i].add(e).write(x);
        }
    }
}

/// `cycle_rounds` with every fold fused into the next round's coefficient pass (`fused_coeffs`):
/// the tables bound at r_0 are materialized together with round 1's coefficients, and each later
/// pass folds them and computes the following round's. Large tables are written with
/// non-temporal stores. Same rounds, point and values.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[allow(clippy::too_many_arguments)]
fn cycle_rounds<P: ProverTr + ?Sized, R, const N: usize, const M: usize>(
    tr: &mut P,
    p: &[K],
    scale: K,
    owned_rows: impl Rows<R>,
    vals: impl Fn(&R) -> [K; N] + Sync,
    live: impl Fn(&R) -> bool + Sync,
    mut claim: K,
    grind: u32,
    coeffs: impl Fn(&[V; M], &[V; M]) -> [V; M] + Sync,
    tail: std::ops::Range<usize>,
) -> Result<(Vec<K>, [K; N])> {
    let rows = &owned_rows;
    assert!(M <= N && rows.len() == 1 << p.len() && !p.is_empty());
    let n = p.len();
    // Padding-aware: the rows `tail` are one row. Its pairs add its product times their eq mass,
    // and the tables leave a hole of unstored tail entries (`hole`), stored with the tail's
    // values only where a pass reads them; a fold of two tail entries is the tail again.
    let tv: Option<[K; N]> = (!tail.is_empty()).then(|| vals(&rows.get(tail.start)));
    let tq = tv.map(|v| tail_coeffs::<M>(&v[..M], &coeffs));
    let mut pi = one();
    let mut point = Vec::with_capacity(n);
    let mut round = |q: [K; M], pj: K| -> Result<K> {
        let q = q.map(|c| c * scale);
        let s = gruen_coeffs(claim, pi, pj, q[0], &q[1..])?;
        let r = prove_round(tr, &s, grind);
        claim = poly_eval(&s, r);
        pi *= eq1(pj, r);
        Ok(r)
    };
    let q = round_coeffs(
        &p[1..],
        |m| {
            let (r0, r1) = (rows.get(2 * m), rows.get(2 * m + 1));
            if !live(&r0) && !live(&r1) {
                return None;
            }
            let (v0, v1) = (vals(&r0), vals(&r1));
            Some((std::array::from_fn(|i| V::of(v0[i])), std::array::from_fn(|i| V::of(v0[i]).add(V::of(v1[i])))))
        },
        &coeffs,
        &tail_groups(&tail, 2),
        tq,
    );
    let r0 = round(q, p[0])?;
    point.push(r0);
    let m0 = Mul::new(r0);
    // Entry e of the tables bound at r_0.
    let bound = |e: usize| -> [V; N] {
        let (v0, v1) = (vals(&rows.get(2 * e)), vals(&rows.get(2 * e + 1)));
        std::array::from_fn(|i| m0.fold(V::of(v0[i]), V::of(v1[i])))
    };
    if n == 1 {
        return Ok((point, bound(0).map(V::get)));
    }
    // The bound tables' tail entries (entry e from rows 2e, 2e + 1).
    let bound_tail = tail_groups(&tail, 2);
    let half = rows.len() / 2;
    // Two sets of N tables (half and half / 2 entries), each its own pooled table (requests of one
    // table's size find pooled storage more often than one buffer of N); every pass writes the
    // entries the next round reads, so stale pooled storage is fine. The tables are their storage
    // (capacity, length 0), written and read only through `SharedTables` pointers: no pass over
    // the tail's unwritten entries (a zero fill of fresh tables cost the Routers 6% at fill 0.9).
    let mut tabs: [Vec<K>; N] = std::array::from_fn(|_| crate::pool::storage(half));
    let mut tp = SharedTables(tabs.each_mut().map(|v| v.as_mut_ptr()));
    // SAFETY: each table of tp holds half entries; pass entries 2m, 2m + 1 of each table belong to
    // the task of pair m.
    let (mut q, skip) = unsafe { fused_coeffs::<N, M>(&p[2..], tp, crate::sumcheck::streams(half), |m| (bound(2 * m), bound(2 * m + 1)), &coeffs, &tail_groups(&bound_tail, 2), tq) };
    // The entries of the current tables (tp) that were not written.
    let mut hole = crate::eq::Hole::new(2 * skip.start..2 * skip.end);
    // The rows are read only through the first pass: an owned table goes back to the pool before
    // the second set of tables is taken.
    drop(owned_rows);
    let mut spare: [Vec<K>; N] = std::array::from_fn(|_| crate::pool::storage(half / 2));
    let mut sp = SharedTables(spare.each_mut().map(|v| v.as_mut_ptr()));
    let mut len = half;
    let mut finals = [zero(); N];
    for j in 1..n {
        let r = round(q, p[j])?;
        point.push(r);
        let mr = Mul::new(r);
        let t = tp;
        // The pairs of the next pass whose four source entries are all in the hole are skipped;
        // the rest of the hole is stored with the tail's values first.
        let next = if j + 1 == n { 0..0 } else { tail_groups(&tail_groups(&hole.range(), 2), 2) };
        // The entries the next pass skips (its pairs' four source entries each; `fused_coeffs`'s
        // blocks).
        let skipped = if tv.is_some() && j + 1 < n {
            let (lo_len, hb) = crate::sumcheck::pass_blocks(len / 4, Some(&next));
            4 * lo_len * hb.start..4 * lo_len * hb.end
        } else {
            0..0
        };
        if let Some(v) = tv.filter(|_| !hole.is_empty()) {
            for range in hole.keep(skipped) {
                // SAFETY: the hole lies within the current tables' len entries, which this thread
                // alone accesses between passes.
                unsafe { pad_tables(t, range, &v) };
            }
        }
        // Entry e of the tables folded at r: from entries 2e, 2e + 1 of the current ones.
        // SAFETY: e < len / 2, so 2e + 1 < len entries of each table (written by the last pass).
        let folded = |e: usize| -> [V; N] {
            let t = t;
            std::array::from_fn(|i| unsafe { mr.fold(V::load(t.0[i].add(2 * e) as *const u128), V::load(t.0[i].add(2 * e + 1) as *const u128)) })
        };
        if j + 1 == n {
            finals = folded(0).map(V::get);
            break;
        }
        // SAFETY: every spare table holds >= len / 2 entries (half / 2 or half).
        let (q2, skip) = unsafe { fused_coeffs::<N, M>(&p[j + 2..], sp, crate::sumcheck::streams(len / 2), |m| (folded(2 * m), folded(2 * m + 1)), &coeffs, &next, tq) };
        q = q2;
        hole = crate::eq::Hole::new(2 * skip.start..2 * skip.end);
        std::mem::swap(&mut tp, &mut sp);
        len /= 2;
    }
    tabs.into_iter().chain(spare).for_each(crate::pool::give);
    Ok((point, finals))
}

fn check_point(input: &Claim, seg: Segment, n: usize) -> Result<(&[K], &[K])> {
    if input.poly != Poly::Virtual(seg) || input.point.len() != OUTPUT_VARS + n {
        return Err(Error::Reject("Router input claim shape"));
    }
    Ok(input.point.split_at(OUTPUT_VARS))
}

fn cat(a: &[K], b: &[K]) -> Vec<K> {
    a.iter().chain(b).copied().collect()
}

// ---------------------------------------------------------------------------------------------
// 5.3 Universal shift Router
// ---------------------------------------------------------------------------------------------

/// Outputs of the shift Router (README 5.3).
#[derive(Clone, Debug, PartialEq)]
pub struct ShiftOut {
    /// Q~_kind at (eta, r'_t), owned by Shout.
    pub q_kind: Claim,
    /// XA~ at (iota, r'_t): Mosaic claim on D.xa.
    pub xa: Claim,
    /// E~_sigma(r'_t) on the amount bits c0.b[0..6], discharged by a product tree.
    pub amount: EqAddrClaim,
}

struct CyclePrefix {
    small: Vec<K>,
    scale: K,
    claim: K,
    tail: std::ops::Range<usize>,
}

pub mod shift {
    use super::*;

    /// Small variables h (3), s (6), i (6), bound in this order.
    pub const SMALL_VARS: usize = 15;

    /// Proves rx~(r_o, r_t) = sum_{t,h,s,i} eq(r_t, t) R_sh(r_o, h, s, i) Q_kind(t, h) XA(t, i) E_s(t).
    /// Sends the 15 small rounds (degree 2), the n cycle rounds (degree 4), then Q, XA, E at the
    /// final point.
    pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<ShiftRow>, input: &Claim) -> Result<ShiftOut> {
        prove_k(tr, cols, owned_rows, input, ShiftKinds::Rv64)
    }

    pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, input: &Claim) -> Result<ShiftOut> {
        verify_k(tr, cols, n, input, ShiftKinds::Rv64)
    }

    /// [`prove`] over the kind set `kinds`: only the public tensor differs (kind 1: ROTR, ROTRW/REV8W, J11.4); the
    /// rounds, degrees, sites and outputs are the RV64IMAC protocol's.
    pub fn prove_k<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(
        tr: &mut P,
        cols: &C,
        owned_rows: impl Rows<ShiftRow>,
        input: &Claim,
        kinds: ShiftKinds,
    ) -> Result<ShiftOut> {
        let n = log2_len(owned_rows.len());
        let (r_o, r_t) = check_point(input, Segment::Rx, n).map_err(|_| Error::Witness("shift input claim shape"))?;
        let prefix = prove_prefix(tr, &owned_rows, r_o, r_t, kinds);
        let (rt, vals) = prove_cycles(tr, owned_rows, r_t, &prefix)?;
        tr.send(&vals);
        Ok(out(cols, &prefix.small, rt, vals))
    }

    pub(super) fn prove_prefix<P: ProverTr + ?Sized>(tr: &mut P, rows: &impl Rows<ShiftRow>, r_o: &[K], r_t: &[K], kinds: ShiftKinds) -> CyclePrefix {
        let mut _ph = crate::timing::span("router.shift.scatter");
        let tail = rows_tail(rows);
        let w = scatter(
            rows,
            r_t,
            1 << SMALL_VARS,
            |row, el, eh, w| {
                if row.q_kind == 0 || row.xa == 0 {
                    return;
                }
                let e = el * eh;
                let s = (row.amount & 63) as usize;
                let mut q = row.q_kind;
                while q != 0 {
                    let base = s << 6 | (q.trailing_zeros() as usize) << 12;
                    let mut x = row.xa;
                    while x != 0 {
                        w[base | x.trailing_zeros() as usize] += e;
                        x &= x - 1;
                    }
                    q &= q - 1;
                }
            },
            // natural i | s << 6 | h << 12 -> h | s << 3 | i << 9
            |k| k >> 12 | (k >> 6 & 63) << 3 | (k & 63) << 9,
            &tail,
        );
        _ph = crate::timing::span("router.shift.small");
        let (small, c, w_final) = dense_rounds(tr, shift_contract(r_o, kinds), w, grind_bits(SMALL_ROUND_LOSS));
        CyclePrefix { small, scale: c, claim: c * w_final, tail }
    }

    pub(super) fn prove_cycles<P: ProverTr + ?Sized>(
        tr: &mut P, owned_rows: impl Rows<ShiftRow>, r_t: &[K], prefix: &CyclePrefix,
    ) -> Result<(Vec<K>, [K; 3])> {
        let _ph = crate::timing::span("router.shift.cycle");
        let small = &prefix.small;
        let (eta, sigma, iota) = (&small[..3], &small[3..9], &small[9..]);
        let q_of = subset_sums(&eq_table(eta));
        let x_of = WordFold::new(&eq_table(iota));
        let e_of = eq_table(sigma);
        let (rt, [q, xa, e]) = cycle_rounds(
            tr,
            r_t,
            prefix.scale,
            owned_rows,
            |r: &ShiftRow| [q_of[r.q_kind as usize], x_of.fold(r.xa), e_of[(r.amount & 63) as usize]],
            |r| r.q_kind != 0,
            prefix.claim,
            grind_bits(SHIFT_CYCLE_LOSS),
            coeffs3,
            prefix.tail.clone(),
        )?;
        Ok((rt, [q, xa, e]))
    }

    /// [`verify`] over the kind set `kinds`.
    pub fn verify_k<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(
        tr: &mut V,
        cols: &C,
        n: usize,
        input: &Claim,
        kinds: ShiftKinds,
    ) -> Result<ShiftOut> {
        let (r_o, r_t) = check_point(input, Segment::Rx, n)?;
        let (small, claim) = verify_rounds(tr, input.value, SMALL_VARS, 2, grind_bits(SMALL_ROUND_LOSS))?;
        let (rt, fin) = verify_rounds(tr, claim, n, 4, grind_bits(SHIFT_CYCLE_LOSS))?;
        let v = tr.recv(3)?;
        if fin != terminal(kinds, r_o, r_t, &small, &rt, &v) {
            return Err(Error::Reject("shift Router final identity"));
        }
        Ok(out(cols, &small, rt, [v[0], v[1], v[2]]))
    }

    pub(super) fn terminal(kinds: ShiftKinds, r_o: &[K], r_t: &[K], small: &[K], rt: &[K], v: &[K]) -> K {
        let (eta, sigma, iota) = (&small[..3], &small[3..9], &small[9..]);
        eq_eval(r_t, rt) * shift_mle_k(kinds, r_o, eta, sigma, iota) * v[0] * v[1] * v[2]
    }

    pub(super) fn out<C: RouterColumns + ?Sized>(cols: &C, small: &[K], rt: Vec<K>, [q, xa, e]: [K; 3]) -> ShiftOut {
        let (eta, sigma, iota) = (&small[..3], &small[3..9], &small[9..]);
        ShiftOut {
            q_kind: Claim { poly: Poly::Virtual(Segment::QKind), point: cat(eta, &rt), value: q },
            xa: Claim { poly: Poly::Virtual(Segment::Xa), point: cat(iota, &rt), value: xa },
            amount: EqAddrClaim { bits: cols.amount().to_vec(), rho: sigma.to_vec(), point: rt, value: e },
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5.4 Load Router
// ---------------------------------------------------------------------------------------------

/// Outputs of the load Router (README 5.4).
#[derive(Clone, Debug, PartialEq)]
pub struct LoadOut {
    /// Q~_ld at (eta, r'_t), owned by Shout.
    pub q_ld: Claim,
    /// ramrv~ at (xi, r'_t), owned by RAM Twist (point 1).
    pub ramrv: Claim,
    /// E~_alpha(r'_t) on the offset bits, discharged by a product tree.
    pub offset: EqAddrClaim,
}

pub mod load {
    use super::*;

    /// Small variables h (3), x (6), a' (3), bound in this order.
    pub const SMALL_VARS: usize = 12;

    /// Proves ly~(r_o, r_t) = sum_{t,h,x,a'} eq(r_t, t) R_ld(r_o, x, h, a') Q_ld(t, h) ramrv(t, x) E_a'(t).
    /// Sends the 12 small rounds (degree 2), the n cycle rounds (degree 4), then Q_ld, ramrv, E.
    pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<LoadRow>, input: &Claim) -> Result<LoadOut> {
        let n = log2_len(owned_rows.len());
        let (r_o, r_t) = check_point(input, Segment::Ly, n).map_err(|_| Error::Witness("load input claim shape"))?;
        let prefix = prove_prefix(tr, &owned_rows, r_o, r_t);
        let (rt, vals) = prove_cycles(tr, owned_rows, r_t, &prefix)?;
        tr.send(&vals);
        Ok(out(cols, &prefix.small, rt, vals))
    }

    pub(super) fn prove_prefix<P: ProverTr + ?Sized>(tr: &mut P, rows: &impl Rows<LoadRow>, r_o: &[K], r_t: &[K]) -> CyclePrefix {
        let mut _ph = crate::timing::span("router.load.scatter");
        let tail = rows_tail(rows);
        let w = scatter(
            rows,
            r_t,
            1 << SMALL_VARS,
            |row, el, eh, w| {
                let mut q = row.q_ld & 0x7f;
                if q == 0 || row.ramrv == 0 {
                    return;
                }
                let e = el * eh;
                let a = (row.offset & 7) as usize;
                while q != 0 {
                    let base = (q.trailing_zeros() as usize) << 6 | a << 9;
                    let mut x = row.ramrv;
                    while x != 0 {
                        w[base | x.trailing_zeros() as usize] += e;
                        x &= x - 1;
                    }
                    q &= q - 1;
                }
            },
            // natural x | h << 6 | a << 9 -> h | x << 3 | a << 9
            |k| (k >> 6 & 7) | (k & 63) << 3 | (k >> 9) << 9,
            &tail,
        );
        _ph = crate::timing::span("router.load.small");
        let (small, c, w_final) = dense_rounds(tr, load_contract(r_o), w, grind_bits(SMALL_ROUND_LOSS));
        CyclePrefix { small, scale: c, claim: c * w_final, tail }
    }

    pub(super) fn prove_cycles<P: ProverTr + ?Sized>(
        tr: &mut P, owned_rows: impl Rows<LoadRow>, r_t: &[K], prefix: &CyclePrefix,
    ) -> Result<(Vec<K>, [K; 3])> {
        let _ph = crate::timing::span("router.load.cycle");
        let small = &prefix.small;
        let (eta, xi, alpha) = (&small[..3], &small[3..9], &small[9..]);
        let q_of = subset_sums(&eq_table(eta));
        let x_of = WordFold::new(&eq_table(xi));
        let e_of = eq_table(alpha);
        let (rt, [q, x, e]) = cycle_rounds(
            tr,
            r_t,
            prefix.scale,
            owned_rows,
            |r: &LoadRow| [q_of[(r.q_ld & 0x7f) as usize], x_of.fold(r.ramrv), e_of[(r.offset & 7) as usize]],
            |r| r.q_ld & 0x7f != 0,
            prefix.claim,
            grind_bits(LOAD_CYCLE_LOSS),
            coeffs3,
            prefix.tail.clone(),
        )?;
        Ok((rt, [q, x, e]))
    }

    pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, input: &Claim) -> Result<LoadOut> {
        let (r_o, r_t) = check_point(input, Segment::Ly, n)?;
        let (small, claim) = verify_rounds(tr, input.value, SMALL_VARS, 2, grind_bits(SMALL_ROUND_LOSS))?;
        let (rt, fin) = verify_rounds(tr, claim, n, 4, grind_bits(LOAD_CYCLE_LOSS))?;
        let v = tr.recv(3)?;
        if fin != terminal(r_o, r_t, &small, &rt, &v) {
            return Err(Error::Reject("load Router final identity"));
        }
        Ok(out(cols, &small, rt, [v[0], v[1], v[2]]))
    }

    pub(super) fn terminal(r_o: &[K], r_t: &[K], small: &[K], rt: &[K], v: &[K]) -> K {
        let (eta, xi, alpha) = (&small[..3], &small[3..9], &small[9..]);
        eq_eval(r_t, rt) * load_mle(r_o, xi, eta, alpha) * v[0] * v[1] * v[2]
    }

    pub(super) fn out<C: RouterColumns + ?Sized>(cols: &C, small: &[K], rt: Vec<K>, [q, x, e]: [K; 3]) -> LoadOut {
        let (eta, xi, alpha) = (&small[..3], &small[3..9], &small[9..]);
        LoadOut {
            q_ld: Claim { poly: Poly::Virtual(Segment::QLd), point: cat(eta, &rt), value: q },
            ramrv: Claim { poly: Poly::Virtual(Segment::RamRv), point: cat(xi, &rt), value: x },
            offset: EqAddrClaim { bits: cols.offset().to_vec(), rho: alpha.to_vec(), point: rt, value: e },
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5.5 Fresh increment point and store Router
// ---------------------------------------------------------------------------------------------

/// Outputs of the fresh Inc_ram point and the store Router (README 5.5).
#[derive(Clone, Debug, PartialEq)]
pub struct StoreOut {
    /// Inc~_ram(nu_t, nu_o), sent by the prover: Mosaic claim on Inc_ram at (nu_o, nu_t).
    pub inc_ram: Claim,
    /// g~(r'_t): Mosaic claim on the committed memory_access column.
    pub memory_access: Claim,
    /// Q~_st at (eta, r'_t), owned by Shout.
    pub q_st: Claim,
    /// ramrv~ at (xi_0..5, r'_t), owned by RAM Twist (point 2).
    pub ramrv: Claim,
    /// rv2~ at (xi_0..5, r'_t), owned by register Twist (point 2).
    pub rv2: Claim,
    /// E~_alpha(r'_t) on the offset bits, discharged by a product tree.
    pub offset: EqAddrClaim,
}

pub mod store {
    use super::*;

    /// Small variables h (2), x (7), a' (3), bound in this order.
    pub const SMALL_VARS: usize = 12;

    /// Samples (nu_t, nu_o) after grinding for loss n + 6, sends Inc~_ram(nu_t, nu_o), then proves
    /// Inc_ram(nu_t, nu_o) = sum_{t,h,x,a'} eq(nu_t, t) g(t) R_st(nu_o, x, h, a') Q_st(t, h) X_st(t, x) E_a'(t):
    /// 12 small rounds (degree 2), n cycle rounds (degree 5), then g, Q_st, ramrv, rv2, E.
    pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<StoreRow>) -> Result<StoreOut> {
        let (nu, inc, prefix) = prove_prefix(tr, &owned_rows);
        let (rt, vals) = prove_cycles(tr, owned_rows, &nu, &prefix)?;
        tr.send(&vals);
        Ok(out(cols, &nu, &prefix.small, rt, inc, vals))
    }

    pub(super) fn prove_prefix<P: ProverTr + ?Sized>(tr: &mut P, rows: &impl Rows<StoreRow>) -> (Vec<K>, K, CyclePrefix) {
        let n = log2_len(rows.len());
        tr.grind(grind_bits(n as u64 + 6));
        let nu = tr.challenges(n + 6);
        let (nu_t, nu_o) = nu.split_at(n);
        let mut _ph = crate::timing::span("router.store.inc");
        let tail = rows_tail(rows);
        let inc = inc_eval(rows, nu_t, nu_o, &tail);
        _ph = crate::timing::span("router.store.scatter");
        tr.send(&[inc]);
        let w = scatter(
            rows,
            nu_t,
            1 << SMALL_VARS,
            |row, el, eh, w| {
                let mut q = row.q_st & 0xf;
                if !row.memory_access || q == 0 || (row.ramrv | row.rv2) == 0 {
                    return;
                }
                let e = el * eh;
                let a = (row.offset & 7) as usize;
                while q != 0 {
                    let base = (q.trailing_zeros() as usize) << 7 | a << 9;
                    for (word, half) in [(row.ramrv, 0), (row.rv2, 64)] {
                        let mut x = word;
                        while x != 0 {
                            w[base | half | x.trailing_zeros() as usize] += e;
                            x &= x - 1;
                        }
                    }
                    q &= q - 1;
                }
            },
            // natural x | h << 7 | a << 9 (x < 64: ramrv, x >= 64: rv2) -> h | x << 2 | a << 9
            |k| (k >> 7 & 3) | (k & 127) << 2 | (k >> 9) << 9,
            &tail,
        );
        _ph = crate::timing::span("router.store.small");
        let (small, c, w_final) = dense_rounds(tr, store_contract(nu_o), w, grind_bits(SMALL_ROUND_LOSS));
        (nu, inc, CyclePrefix { small, scale: c, claim: c * w_final, tail })
    }

    pub(super) fn prove_cycles<P: ProverTr + ?Sized>(
        tr: &mut P, owned_rows: impl Rows<StoreRow>, nu: &[K], prefix: &CyclePrefix,
    ) -> Result<(Vec<K>, [K; 5])> {
        let (nu_t, _) = nu.split_at(log2_len(owned_rows.len()));
        let _ph = crate::timing::span("router.store.cycle");
        let small = &prefix.small;
        let (eta, xi, alpha) = (&small[..2], &small[2..9], &small[9..]);
        let q_of = subset_sums(&eq_table(eta));
        let x_of = WordFold::new(&eq_table(&xi[..6]));
        let e_of = eq_table(alpha);
        let (old, src) = (one() + xi[6], xi[6]);
        // Factors g, Q_st, X_st, E; ramrv at xi_0..5 is folded alongside. rv2 is not: X_st =
        // old ramrv + src rv2 at every cycle, so at r_t (multilinear extensions are linear)
        // rv2 = (X_st + old ramrv) / src, one table less to fold (src = xi_6 is zero only with
        // probability 2^-128, as for Gruen's tau).
        // xi_6 is a challenge: it is zero with probability 2^-128, and then the prover stops (there is
        // no internal-error variant; the witness is not at fault).
        let src_inv = jolt_algebra::Field::inverse(&src).ok_or(Error::Witness("store Router: zero xi_6"))?;
        let (rt, [g, q, x, e, rv]) = cycle_rounds(
            tr,
            nu_t,
            prefix.scale,
            owned_rows,
            |r: &StoreRow| {
                let (vr, v2) = (x_of.fold(r.ramrv), x_of.fold(r.rv2));
                [K::from_raw(r.memory_access as u128), q_of[(r.q_st & 0xf) as usize], old * vr + src * v2, e_of[(r.offset & 7) as usize], vr]
            },
            |r| r.memory_access,
            prefix.claim,
            grind_bits(STORE_CYCLE_LOSS),
            coeffs4,
            prefix.tail.clone(),
        )?;
        let r2 = (x + old * rv) * src_inv;
        let v = [g, q, rv, r2, e];
        Ok((rt, v))
    }

    pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize) -> Result<StoreOut> {
        tr.check_grind(grind_bits(n as u64 + 6))?;
        let nu = tr.challenges(n + 6);
        let (nu_t, nu_o) = nu.split_at(n);
        let inc = tr.recv(1)?[0];
        let (small, claim) = verify_rounds(tr, inc, SMALL_VARS, 2, grind_bits(SMALL_ROUND_LOSS))?;
        let (rt, fin) = verify_rounds(tr, claim, n, 5, grind_bits(STORE_CYCLE_LOSS))?;
        let v = tr.recv(5)?;
        if fin != terminal(nu_o, nu_t, &small, &rt, &v) {
            return Err(Error::Reject("store Router final identity"));
        }
        Ok(out(cols, &nu, &small, rt, inc, [v[0], v[1], v[2], v[3], v[4]]))
    }

    /// Inc~_ram(nu_t, nu_o) = sum_t eq(nu_t, t) sum_o eq(nu_o, o) Inc_ram(o, t).
    fn inc_eval(rows: &impl Rows<StoreRow>, nu_t: &[K], nu_o: &[K], tail: &std::ops::Range<usize>) -> K {
        let split = nu_t.len() / 2;
        let (e_lo, e_hi) = (eq_table(&nu_t[..split]), eq_table(&nu_t[split..]));
        let bytes = WordFold::new(&eq_table(nu_o));
        let lo_len = e_lo.len();
        // Padding-aware: the tail blocks add the tail row's Inc_ram times their eq mass.
        let hole = crate::eq::hole_blocks(e_hi.len(), lo_len, tail);
        let tail_inc = if hole.is_empty() { zero() } else { crate::eq::hole_mass(&e_hi, hole.clone()) * bytes.fold(rows.get(tail.start).inc_ram) };
        tail_inc
            + e_hi
                .par_iter()
                .enumerate()
                .filter(|(hi, _)| !hole.contains(hi))
                .map(|(hi, &eh)| {
                let mut acc = zero();
                for (j, &el) in e_lo.iter().enumerate() {
                    let row = rows.get(hi * lo_len + j);
                    if row.inc_ram != 0 {
                        acc += el * bytes.fold(row.inc_ram);
                    }
                }
                eh * acc
            })
            .reduce(zero, |a, b| a + b)
    }

    pub(super) fn terminal(nu_o: &[K], nu_t: &[K], small: &[K], rt: &[K], v: &[K]) -> K {
        let (eta, xi, alpha) = (&small[..2], &small[2..9], &small[9..]);
        // X~_st(r'_t, xi) = (1 + xi_6) ramrv~ + xi_6 rv2~.
        let x = (one() + xi[6]) * v[2] + xi[6] * v[3];
        eq_eval(nu_t, rt) * store_mle(nu_o, xi, eta, alpha) * v[0] * v[1] * x * v[4]
    }

    pub(super) fn out<C: RouterColumns + ?Sized>(cols: &C, nu: &[K], small: &[K], rt: Vec<K>, inc: K, [g, q, rv, r2, e]: [K; 5]) -> StoreOut {
        let n = rt.len();
        let (nu_t, nu_o) = nu.split_at(n);
        let (eta, xi, alpha) = (&small[..2], &small[2..9], &small[9..]);
        StoreOut {
            inc_ram: Claim { poly: Poly::Committed(Component::IncRam), point: cat(nu_o, nu_t), value: inc },
            memory_access: cols.column_claim(cols.memory_access(), &rt, g),
            q_st: Claim { poly: Poly::Virtual(Segment::QSt), point: cat(eta, &rt), value: q },
            ramrv: Claim { poly: Poly::Virtual(Segment::RamRv), point: cat(&xi[..6], &rt), value: rv },
            rv2: Claim { poly: Poly::Virtual(Segment::Rv2), point: cat(&xi[..6], &rt), value: r2 },
            offset: EqAddrClaim { bits: cols.offset().to_vec(), rho: alpha.to_vec(), point: rt, value: e },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    /// Review test (adopted from a review harness as a
    /// self-checking test): the shift, load and store provers on honest rows and on forged rows whose
    /// constant tail is a live row (nonzero factors and Inc_ram, so the tail's eq-mass terms are
    /// nonzero), from even and odd rows and from row 1, each also with a poison row inside the tail,
    /// all rows live, a one-row tail: the padding-aware bytes equal the dense passes' bytes.
    #[test]
    fn forged_live_tails_match_dense() {
        use crate::protocol::{jt, Claim, Poly, Segment};
        fn variants<R: Copy + PartialEq>(rows: &[R], live: R, poison: impl Fn(&mut R)) -> Vec<(String, Vec<R>)> {
            let n = rows.len();
            let mut out = vec![("honest".to_string(), rows.to_vec())];
            for k in [(n / 3) & !1, (n / 3) | 1, n / 2 + 1, 1] {
                let mut r = rows.to_vec();
                r[k..].fill(live);
                out.push((format!("live tail from {k}"), r.clone()));
                let mut p = r.clone();
                poison(&mut p[k + (n - k) / 2]);
                out.push((format!("live tail from {k}, poison at {}", k + (n - k) / 2), p));
            }
            out.push(("all rows live".to_string(), vec![live; n]));
            let mut one = rows.to_vec();
            one[n - 1] = live;
            out.push(("one-row tail".to_string(), one));
            out
        }
        // Both modes on the calling thread (the Routers find their tail there).
        fn both<T: PartialEq + std::fmt::Debug>(run: impl Fn() -> (T, Vec<u8>)) -> ((T, Vec<u8>), (T, Vec<u8>)) {
            let pa = run();
            crate::witness::DENSE_PASSES.with(|d| d.set(true));
            let dense = run();
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            (pa, dense)
        }
        for (n, seed) in [(10usize, 3u64), (12, 5)] {
            let fx = crate::testkit::fixture(n, seed);
            let cols = Columns::new(&fx.circuit);
            let mut rng = TestRng(0x1212 ^ seed);
            let claim = |seg: Segment, rng: &mut TestRng| Claim { poly: Poly::Virtual(seg), point: rng.ks(6 + n), value: rng.k() };
            let shift = shift_rows(&cols, &fx.rom, &fx.columns, &fx.planes);
            let live = *shift.iter().find(|r| r.q_kind != 0 && r.xa != 0).expect("a live shift row");
            for (what, rows) in variants(&shift, live, |r: &mut ShiftRow| r.xa ^= 1 << 5) {
                let input = claim(Segment::Rx, &mut rng);
                let (pa, dense) = both(|| {
                    let mut p = jt::prover(b"p2-router");
                    let ok = shift::prove(&mut p, &cols, &rows[..], &input).is_ok();
                    (ok, p.narg().to_vec())
                });
                assert!(pa == dense, "n={n} shift {what}");
            }
            let load = load_rows(&cols, &fx.rom, &fx.columns, &fx.planes);
            let live = *load.iter().find(|r| r.q_ld != 0 && r.ramrv != 0).expect("a live load row");
            for (what, rows) in variants(&load, live, |r: &mut LoadRow| r.ramrv ^= 1 << 9) {
                let input = claim(Segment::Ly, &mut rng);
                let (pa, dense) = both(|| {
                    let mut p = jt::prover(b"p2-router");
                    let ok = load::prove(&mut p, &cols, &rows[..], &input).is_ok();
                    (ok, p.narg().to_vec())
                });
                assert!(pa == dense, "n={n} load {what}");
            }
            let store = store_rows(&cols, &fx.rom, &fx.columns, &fx.planes);
            let mut live = *store.iter().find(|r| r.memory_access && r.q_st != 0 && (r.ramrv | r.rv2) != 0).expect("a live store row");
            live.inc_ram |= 0x0102_0304_0506_0708;
            for (what, rows) in variants(&store, live, |r: &mut StoreRow| r.inc_ram ^= 1 << 17) {
                let (pa, dense) = both(|| {
                    let mut p = jt::prover(b"p2-router");
                    let ok = store::prove(&mut p, &cols, &rows[..]).is_ok();
                    (ok, p.narg().to_vec())
                });
                assert!(pa == dense, "n={n} store {what}");
            }
        }
    }

    /// Coefficients of prod_j (a_j + s_j X), schoolbook.
    fn product_poly(a: &[K], s: &[K]) -> Vec<K> {
        let mut p = vec![one()];
        for (&aj, &sj) in a.iter().zip(s) {
            let mut q = vec![zero(); p.len() + 1];
            for (k, &c) in p.iter().enumerate() {
                q[k] += c * aj;
                q[k + 1] += c * sj;
            }
            p = q;
        }
        p
    }

    #[test]
    fn pair_coefficients_match_the_product_polynomial() {
        let mut rng = TestRng(0x7c3);
        for trial in 0..64 {
            let (mut a, s) = (rng.ks(4), rng.ks(4));
            if trial % 8 == 0 {
                a[trial % 4] = zero();
            }
            let (va, vs): ([V; 4], [V; 4]) = (std::array::from_fn(|i| V::of(a[i])), std::array::from_fn(|i| V::of(s[i])));
            let want3 = product_poly(&a[..3], &s[..3]);
            let got3 = coeffs3(&[va[0], va[1], va[2]], &[vs[0], vs[1], vs[2]]);
            assert_eq!(got3.map(V::get), [want3[0], want3[2], want3[3]]);
            let want4 = product_poly(&a, &s);
            assert_eq!(coeffs4(&va, &vs).map(V::get), [want4[0], want4[2], want4[3], want4[4]]);
        }
    }

    #[test]
    fn fold_into_matches_field_arithmetic() {
        let mut rng = TestRng(0x7c4);
        for len in [2usize, 6, 1 << 14] {
            let src = rng.ks(2 * len);
            let r = rng.k();
            let mut dst = vec![zero(); len];
            fold_into(&src, &mut dst, r);
            for j in 0..len {
                assert_eq!(dst[j], src[2 * j] + r * (src[2 * j] + src[2 * j + 1]));
            }
        }
    }
}
