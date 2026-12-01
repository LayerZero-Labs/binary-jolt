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
use crate::protocol::{
    eq1, gruen_coeffs, grind_bits, one, poly_eval, prove_round, verify_rounds, zero, Claim, EqAddrClaim, Error, Poly,
    ProverTr, Result, Segment, VerifierTr, K,
};
use crate::pool::PooledRows;
use crate::simd::{mul, Mul, Wide, V};
use crate::witness::{transpose64, Planes};
use jolt_algebra::Accumulator;
use rayon::prelude::*;
use std::mem::MaybeUninit;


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
/// claim on them. The RV64IMAC protocol's [`Columns`] gives them from its circuit's roles; Jolt codes against this trait until
/// J4k's Jolt roles land, and tests use fixture columns over synthetic planes.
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

/// Sources of every Router output bit. Each tensor is 0/1; these list its support.
pub mod tensor;

/// Verifier: R~_sh(r_o, eta, sigma, iota) in O(64 * 6 * 64) from the sparse tensor.
pub fn shift_mle(r_o: &[K], eta: &[K], sigma: &[K], iota: &[K]) -> K {
    assert_eq!((r_o.len(), eta.len(), sigma.len(), iota.len()), (6, 3, 6, 6), "R_sh point arity");
    let (eo, eh, es, ei) = (eq_table(r_o), eq_table(eta), eq_table(sigma), eq_table(iota));
    let mut total = Acc::default();
    for (h, &e_h) in eh.iter().enumerate().take(tensor::SHIFT_KINDS_JOLT) {
        let mut by_kind = Acc::default();
        for (s, &e_s) in es.iter().enumerate() {
            let mut inner = Acc::default();
            for (o, &e_o) in eo.iter().enumerate() {
                if let Some(i) = tensor::shift_source_k(o, h, s) {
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
fn shift_contract(r_o: &[K]) -> Vec<K> {
    contract(r_o, 1 << 15, |add| {
        for h in 0..tensor::SHIFT_KINDS_JOLT {
            for s in 0..64 {
                for o in 0..64 {
                    if let Some(i) = tensor::shift_source_k(o, h, s) {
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

/// Build router rows from the guest code table and trace columns.
pub mod rows;

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

mod kernels;
use kernels::{coeffs3, coeffs4, cycle_rounds, dense_rounds, log2_len, rows_tail, scatter, subset_sums};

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

pub mod shift;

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

pub mod load;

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

pub mod store;
