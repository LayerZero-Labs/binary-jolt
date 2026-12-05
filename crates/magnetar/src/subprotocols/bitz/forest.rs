// SPDX-License-Identifier: MIT OR Apache-2.0
// Adapted from albert-garreta/BitZ-pcs `src/bitz/forest.rs`, `src/bitz/gkr.rs` and `src/bitz/kernels.rs`
// @ 318ea393d124a933e64b69a8bea0c0c4d91add0a (MIT, "Copyright (c) 2026 The BitZ authors"; licence text in
// `prime.rs`): the low-entropy batched grand-product prover of BitZ §6 — levels below 4 never materialized, their
// first rounds read off bit patterns through per-position value tables (bit rounds from pair-byte buckets, the
// cross sums of all of a level's bit rounds from one bucket pass, then table rounds), level 4 and up built as
// products of level-3 table values. Rewritten for magnetar (2026): the tree pairs on the low in-tree
// bit with row-low bit storage (a 16-row chunk is a quarter of a storage word, so no regrouping pass), magnetar's
// compressed rounds and transcript, lookup rounds before materializing, and magnetar's `ProductBatch` / `eq_pass`
// for the dense rounds. Unit-major lookup passes, the lookup limit with dense row rounds, compact tables and the
// fused forward pass (2026).

//! The GKR prover (schedule and verifier in [`super::gkr`]).
//!
//! **Values.** Level ℓ at (y, c′) is T_ℓ[y][pattern], the product of the row images A over the set bits of the
//! 2^ℓ rows [y·2^ℓ, (y + 1)·2^ℓ) of column c. The level-3 values (T3[y3][v], 256 per level-3 position) are kept
//! as product halves (2 × 16 entries, T3[y3][v] = lo[v mod 16]·hi[v / 16]): the forward pass multiplies the two
//! halves per value, the layers read them; levels 4 and 5 are products of 2 and 4 level-3 values, levels 6 and up
//! are stored (built bottom-up by one pass, [`Prover::forward`]).
//!
//! **Layers ℓ ≤ 3.** A 16-row chunk of a column holds 2^K = 2^(3−ℓ) "corners" of the first K in-tree variables
//! for each of E (left children) and O (right children). One pass scatters eq(z_c, c) into four 256-entry
//! buckets per chunk, indexed by the pair bytes of [`super::bits::pair_bytes`]; contracting them with the corner
//! tables gives the cross sums Ĉ[α][β] = Σ_{chunk,c} eq·E_α·O_β, from which every one of the K bit rounds' sums
//! follows by the challenges drawn so far (the small-value accumulators of Bagad, Dao, Domb and Thaler, as in
//! BitZ-pcs). Below level 2 a bucket's per-corner-pair marginals come from its superset sums (one transform per
//! bucket instead of one 256-entry scatter per corner pair). After them, each chunk's E and O values are one table
//! lookup each (the corner tables folded with the bit challenges, kept as two nibble halves).
//!
//! **Lookup rounds** (layers ℓ ≤ 5; at 4 and 5 a child is a product of level-3 values). The protocol binds the
//! first J chunk bits (in-tree bits at 4 and 5) before the columns, J = log₂ bits − 25 at ℓ ≤ 3 for the default
//! dense size: one more per doubling of the matrix. The first min(J, limit) rounds are unit-major passes over the
//! bits ([`super::passes`]: a value is the sum of 2^j units, the eq factors applied to per-unit table copies in L1).
//! Then the folded layer is stored over the remaining chunk bits and columns, the protocol's remaining lookup rounds
//! run on it as dense row rounds, and `ProductBatch` takes the columns and the rest. The limit ([`lookup_limits`])
//! bounds the passes per layer, so each layer costs O(bits) at every size.
//!
//! **Layers 6 and up** are dense from the stored levels.
//!
//! **Zero columns.** The columns from [`Prover::live`] on are zero in every row ([`BitMatrix::live_cols`]: an M
//! table's padding rows at the end of its word columns): every value of such a column is 1, an empty product. The
//! forward pass stores only the live columns and the stored layers read 1 for the others; the lookup passes compute
//! one zero column for all of them ([`super::passes`]); the bucket pass adds their eq weights to pattern 0 at once.
//! The messages are the same field elements, so the proof bytes do not change; MAGNETAR_BITZ_ZERO_SKIP=0 turns it
//! off.

use super::bits::{pair_bytes, BitMatrix, PAIR_HALVES};
use super::gkr::{layer_order, layer_plan, LayerPlan, LevelClaim, G_BETA, G_ROUND};
use super::kernels;
use super::passes::{self, with_scratch, Chunks, Products, Shared, Units};
use crate::field::eq::eq_table;
use crate::protocol::{eq1, gruen_coeffs, one, poly_eval, prove_round, zero, ProverTr, Result, K};
use crate::subprotocols::sumcheck::{ProductBatch, ProductInst};
use rayon::prelude::*;

/// With BITZ_TRACE set, print a sub-phase's wall time to stderr (profiling only).
fn trace(label: &str, t0: std::time::Instant) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("BITZ_TRACE").is_some()) {
        eprintln!("bitz_trace {label} ms={:.2}", t0.elapsed().as_secs_f64() * 1e3);
    }
}

/// Phase timings of one GKR proof (seconds), for the benchmark.
#[derive(Clone, Debug, Default)]
pub struct GkrTimes {
    pub tables: f64,
    pub forward: f64,
    pub upper: f64,
    pub level45: f64,
    pub low: [f64; 4],
}

/// The GKR prover's inputs: the bits, the row images A_b and the shape.
pub struct Prover<'a> {
    bits: &'a BitMatrix,
    images: &'a [K],
    t: usize,
    s: usize,
    mat_log: usize,
    /// Most lookup passes a layer runs before it stores its folded table ([`lookup_limits`]): levels ≤ 3, levels 4 and 5.
    lookups: [usize; 2],
    /// The columns before the trailing zero ones ([`BitMatrix::live_cols`], at least 1; 2^s without the skip): every
    /// value of a zero column is 1, which the passes, the bucket pass and the forward pass use instead of reading them.
    live: usize,
}

impl<'a> Prover<'a> {
    /// `images[b]` = A_b.
    pub fn new(bits: &'a BitMatrix, images: &'a [K], mat_log: usize) -> Self {
        assert_eq!(images.len(), bits.rows());
        let (t, s) = (bits.log_rows(), bits.log_cols());
        let live = if zero_skip() { bits.live_cols().max(1) } else { 1 << s };
        crate::runtime::measure::note(|| format!("note=bitz_live_cols live={live} cols={}", 1usize << s));
        Prover { bits, images, t, s, mat_log, lookups: lookup_limits(), live }
    }

    /// The same prover with the zero columns read like the others (`skip` false) or skipped; prover only, the proof
    /// bytes are the same.
    pub fn with_zero_skip(mut self, skip: bool) -> Self {
        self.live = if skip { self.bits.live_cols().max(1) } else { self.ccols() };
        self
    }

    /// The columns before the trailing zero ones ([`BitMatrix::live_cols`], at least 1; 2^s with
    /// MAGNETAR_BITZ_ZERO_SKIP=0).
    pub fn live(&self) -> usize {
        self.live
    }

    fn ccols(&self) -> usize {
        1 << self.s
    }

    /// The level-3 tables as product halves (the passes' compact form, [`Chunks`] at ℓ = 3 and [`Products`]): at
    /// (y3·32 ..) lo[f] = Π_{i ∈ f} A_(8·y3 + i) for f < 16, then hi[g] = Π_{i ∈ g} A_(8·y3 + 4 + i), so
    /// that T3[y3][v] = lo[v mod 16]·hi[v / 16].
    pub fn t3_halves(&self) -> Vec<u128> {
        let n3 = 1usize << (self.t - 3);
        // Pooled storage (every entry is written below): no fresh pages per proof.
        let mut out: Vec<u128> = crate::runtime::pool::take(n3 * 32);
        out.par_chunks_mut(16).enumerate().for_each(|(i, tab)| {
            let (y3, h) = (i / 2, i % 2);
            let a = &self.images[8 * y3 + 4 * h..8 * y3 + 4 * h + 4];
            tab[0] = 1;
            for v in 1..16usize {
                tab[v] = (K::from_raw(tab[v & (v - 1)]) * a[v.trailing_zeros() as usize]).to_raw();
            }
        });
        out
    }

    /// The lowest stored level (levels 4 .. base − 1 are filled from T3 products; [`layer_plan`] gives lookup rounds
    /// to levels 4 and 5 only). Measured at 2^30 bits: storing level 6 beats filling layer 6 from 16 table values.
    fn base(&self) -> usize {
        self.t.min(6)
    }

    /// Levels base ..= t in one buffer (level ℓ at offsets[ℓ − base] .. offsets[ℓ − base + 1], laid out [y][c′]:
    /// 2^(t−ℓ) rows of [`Self::live`] values; a zero column's values are all 1 and not stored). The base level is the
    /// product of 2^(base−3) level-3 values per entry, each from the product halves `t3h` of [`Self::t3_halves`]
    /// ([`Self::t3_row`]); the levels above are products of pairs.
    /// One pooled buffer: no fresh pages per level and proof. Private: `t3h` is the halves, not a full T3 table.
    ///
    /// A task takes 2^k base rows (k = min([`FUSED`], t − base)) and a tile of columns: it builds their base rows and
    /// the k levels above them in scratch and writes each once (streamed: the levels exceed the cache, and the layers
    /// read them much later), so the large levels are never read back here. The levels above base + k are small.
    fn forward(&self, t3h: &[u128]) -> (Vec<u128>, Vec<usize>) {
        let t0 = std::time::Instant::now();
        let cc = self.live;
        let base = self.base();
        let per = 1usize << (base - 3);
        let mut offsets = vec![0usize];
        for l in base..=self.t {
            offsets.push(offsets.last().unwrap() + (cc << (self.t - l)));
        }
        let mut buf: Vec<u128> = crate::runtime::pool::take(*offsets.last().unwrap());
        let k = (self.t - base).min(FUSED);
        let tile = cc.min(256);
        let tiles = cc.div_ceil(tile);
        let out = Shared(buf.as_mut_ptr());
        let offs = &offsets;
        (0..(1usize << (self.t - base - k)) * tiles).into_par_iter().for_each(|task| {
            let (g, c0) = (task / tiles, (task % tiles) * tile);
            let n = tile.min(cc - c0);
            // Scratch rows of n values: the factor rows, then level base + l's 2^(k − l) rows for l = 0 ..= k.
            with_scratch((per + (2 << k)) * n, |sc| {
                let (fac, lv) = sc.split_at_mut(per * n);
                for i in 0..1usize << k {
                    let y = (g << k) + i;
                    // One factor row at a time (one level-3 table per row): the row, its table and the tile's
                    // words stay in L1.
                    for (f, row) in fac.chunks_exact_mut(n).take(per).enumerate() {
                        self.t3_row(t3h, per * y + f, c0, row);
                    }
                    product_tree(fac, n, 0, per);
                    lv[i * n..(i + 1) * n].copy_from_slice(&fac[..n]);
                }
                // Level base + l: its rows after level base + l − 1's rows in `lv`.
                let mut at = 0;
                for (l, &off) in offs.iter().enumerate().take(k + 1) {
                    let rows = 1usize << (k - l);
                    if l > 0 {
                        let (prev, cur) = lv.split_at_mut(at);
                        let prev = &prev[at - 2 * rows * n..];
                        for i in 0..rows {
                            kernels::mul_elems(&prev[2 * i * n..(2 * i + 1) * n], &prev[(2 * i + 1) * n..(2 * i + 2) * n], &mut cur[i * n..(i + 1) * n]);
                        }
                    }
                    for i in 0..rows {
                        let y = (g << (k - l)) + i;
                        // SAFETY: row y of level base + l, columns c0 .. c0 + n, lies in `buf` and belongs to this task.
                        unsafe { kernels::stream_into(out.ptr().add(off + y * cc + c0), &lv[at + i * n..at + (i + 1) * n]) };
                    }
                    at += rows * n;
                }
            });
            // The task's streamed rows, before the levels above and the layers read them on other threads.
            crate::field::simd::stream_fence();
        });
        trace("forward base", t0);
        for i in k + 1..offsets.len() - 1 {
            let (lo, hi) = buf.split_at_mut(offsets[i]);
            let prev = &lo[offsets[i - 1]..];
            hi[..offsets[i + 1] - offsets[i]].par_chunks_mut(cc).enumerate().for_each(|(y, out)| {
                kernels::mul_elems(&prev[2 * y * cc..(2 * y + 1) * cc], &prev[(2 * y + 1) * cc..(2 * y + 2) * cc], out);
            });
        }
        (buf, offsets)
    }

    /// row[k] = T3[y3][v] for the byte v of column c0 + k at level-3 position y3, from the product halves:
    /// lo[v mod 16]·hi[v / 16]. One product per value instead of a read of a full 2^(t+5)-entry T3 table, whose
    /// fresh 2^(t+9)-byte allocation per proof (64 MiB at t = 17, all first-touch page faults) cost more than the
    /// products at every measured shape.
    #[inline(always)]
    fn t3_row(&self, t3h: &[u128], y3: usize, c0: usize, row: &mut [u128]) {
        let shift = 8 * (y3 & 7);
        let tab = &t3h[y3 << 5..(y3 << 5) + 32];
        let mut hi = [0u128; 256];
        let n = row.len();
        assert!(n <= 256);
        for k in 0..n {
            let byte = ((self.bits.word(y3 >> 3, c0 + k) >> shift) & 0xff) as usize;
            row[k] = tab[byte & 15];
            hi[k] = tab[16 + (byte >> 4)];
        }
        kernels::mul_assign_elems(row, &hi[..n]);
    }

    /// Every layer from the root claim (point_y empty) down to the claim on the leaves.
    pub fn prove<P: ProverTr + ?Sized>(&self, tr: &mut P, root: LevelClaim, times: &mut GkrTimes) -> Result<LevelClaim> {
        let t0 = std::time::Instant::now();
        let t3h = self.t3_halves();
        trace("t3 tables", t0);
        times.tables = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let (levels, offsets) = self.forward(&t3h);
        trace("forward", t0);
        times.forward = t0.elapsed().as_secs_f64();
        debug_assert_eq!(offsets[offsets.len() - 1] - offsets[offsets.len() - 2], self.live);
        let mut claim = root;
        let t0 = std::time::Instant::now();
        let base = self.base();
        for level in (base..self.t).rev() {
            claim = self.layer_stored(tr, level, claim, &levels[offsets[level - base]..offsets[level - base + 1]])?;
        }
        crate::runtime::pool::give(levels);
        times.upper = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        for level in (4..base).rev() {
            claim = self.layer_t3(tr, level, claim, &t3h)?;
        }
        times.level45 = t0.elapsed().as_secs_f64();
        let mut tabs = Vec::new();
        for level in (0..4).rev() {
            let t0 = std::time::Instant::now();
            claim = self.layer_low(tr, level, claim, &t3h, &mut tabs)?;
            times.low[level] = t0.elapsed().as_secs_f64();
        }
        crate::runtime::pool::give(t3h);
        Ok(claim)
    }

    /// The dense rounds of a layer through `ProductBatch` (positions in [`layer_order`] after the plan's early rounds),
    /// then the closing (L, R) message and β. `r` holds the early challenges (canonical indices).
    #[allow(clippy::too_many_arguments)]
    fn finish_layer<P, F>(&self, tr: &mut P, plan: &LayerPlan, z: &[K], mut r: Vec<K>, claim: K, pi: K, fill: F) -> Result<LevelClaim>
    where
        P: ProverTr + ?Sized,
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let t0 = std::time::Instant::now();
        let order = layer_order(plan);
        let e = plan.early();
        let tau: Vec<K> = order.iter().map(|&v| z[v]).collect();
        let inst = ProductInst { tau, coef: one(), claim, pi, prods: vec![(0, 1)], lin: vec![] };
        let m = plan.rounds() - e;
        // Small tables are filled once and stored whole; large ones (memory bound) through `prove_produced`, which on
        // x86-64 fills twice and stores them already bound to the first challenge. Same proof bytes either way.
        let (mut batch, rs) = if m <= direct_log() {
            let mut b = ProductBatch::produce(2, m, vec![inst], e, (Vec::new(), Vec::new()), fill, 0..0);
            let rs = b.prove_rounds(tr, G_ROUND)?;
            (b, rs)
        } else {
            ProductBatch::prove_produced(2, m, vec![inst], e, (Vec::new(), Vec::new()), fill, tr, G_ROUND)?
        };
        let lr = batch.finals();
        for (&var, &x) in order[e..].iter().zip(&rs) {
            r[var] = x;
        }
        drop(batch);
        trace(&format!("dense m={m}"), t0);
        tr.send(&lr);
        tr.grind(G_BETA);
        let beta = tr.challenge();
        let mut point_y = Vec::with_capacity(plan.y_vars + 1);
        point_y.push(beta);
        point_y.extend_from_slice(&r[..plan.y_vars]);
        Ok(LevelClaim { point_y, point_c: r[plan.y_vars..].to_vec(), value: lr[0] + beta * (lr[0] + lr[1]) })
    }

    /// The rounds after the lookup rounds of a layer ℓ ≤ 5, from a folded table `tab` (rows of 2^s positions of
    /// (L, R), row q over the in-tree variables not yet bound): the columns, then the remaining rows, through
    /// `ProductBatch`, which reads position p = c′ + 2^s·q from row q, or, with a pending challenge x, from rows 2q and
    /// 2q + 1 bound at x.
    #[allow(clippy::too_many_arguments)]
    fn finish_stored<P: ProverTr + ?Sized>(
        &self,
        tr: &mut P,
        plan: &LayerPlan,
        z: &[K],
        r: Vec<K>,
        claim: K,
        pi: K,
        tab: &[u128],
        pending: Option<K>,
    ) -> Result<LevelClaim> {
        let (cv, cc) = (self.s, self.ccols());
        assert_eq!(tab.len(), (2usize << plan.dense_vars()) << pending.is_some() as usize);
        let fill = |p0: usize, rows: &mut [u128]| match pending {
            None => rows.copy_from_slice(&tab[2 * p0..2 * p0 + rows.len()]),
            Some(x) => {
                let end = p0 + rows.len() / 2;
                let mut p = p0;
                while p < end {
                    let (q, c) = (p >> cv, p & (cc - 1));
                    let run = (cc - c).min(end - p);
                    let at = |row: usize| &tab[2 * ((row << cv) + c)..2 * ((row << cv) + c + run)];
                    kernels::fold_into(at(2 * q), at(2 * q + 1), x, &mut rows[2 * (p - p0)..2 * (p + run - p0)]);
                    p += run;
                }
            }
        };
        self.finish_layer(tr, plan, z, r, claim, pi, fill)
    }

    /// The lookup rounds of a layer ℓ ≤ 5 and the rest of it, from its units (2^units_log of them, the in-tree
    /// variables first .. first + units_log; `first` = the layer's bit rounds). The first min(J, limit) lookup rounds
    /// are unit passes ([`passes::message`]). Then the folded layer is stored over the unbound units
    /// ([`passes::store`]), the protocol's remaining lookup rounds run on it as dense row rounds (the first in the
    /// store pass, [`passes::store_message`], then [`passes::fold_message`]), and `ProductBatch` takes the columns and
    /// the remaining rows.
    #[allow(clippy::too_many_arguments)]
    fn lookup_layer<U: Units, P: ProverTr + ?Sized>(
        &self,
        tr: &mut P,
        level: usize,
        plan: &LayerPlan,
        z: &[K],
        mut r: Vec<K>,
        mut claim: K,
        mut pi: K,
        units: &U,
        units_log: usize,
        limit: usize,
    ) -> Result<LevelClaim> {
        let (first, s, y) = (plan.k_bit, self.s, plan.y_vars);
        assert_eq!(first + units_log, y);
        let eq_c = eq_table(&z[y..]);
        let jm = plan.j_look.min(limit);
        let bind = |tr: &mut P, var: usize, q: [K; 2], claim: &mut K, pi: &mut K| -> Result<K> {
            let sp = gruen_coeffs(*claim, *pi, z[var], q[0], &[q[1]])?;
            let x = prove_round(tr, &sp, G_ROUND);
            *claim = poly_eval(&sp, x);
            *pi *= eq1(z[var], x);
            Ok(x)
        };
        for j in 0..jm {
            let t0 = std::time::Instant::now();
            let var = first + j;
            let q = passes::message(units, units_log, j, s, &eq_table(&r[first..var]), &eq_table(&z[var + 1..y]), &eq_c);
            r[var] = bind(tr, var, q, &mut claim, &mut pi)?;
            trace(&format!("L{level} lookup round {j}"), t0);
        }
        let t0 = std::time::Instant::now();
        let f = eq_table(&r[first..first + jm]);
        if jm == plan.j_look {
            let tab = passes::store(units, units_log, jm, s, &f);
            trace(&format!("L{level} store after {jm}"), t0);
            let out = self.finish_stored(tr, plan, z, r, claim, pi, &tab, None);
            crate::runtime::pool::give(tab);
            return out;
        }
        let mut var = first + jm;
        let (mut q, mut tab) = passes::store_message(units, units_log, jm, s, &f, &eq_table(&z[var + 1..y]), &eq_c);
        trace(&format!("L{level} store after {jm} and round {jm}"), t0);
        loop {
            let x = bind(tr, var, q, &mut claim, &mut pi)?;
            r[var] = x;
            var += 1;
            if var == first + plan.j_look {
                let out = self.finish_stored(tr, plan, z, r, claim, pi, &tab, Some(x));
                crate::runtime::pool::give(tab);
                return out;
            }
            let t0 = std::time::Instant::now();
            let (sums, next) = passes::fold_message(&tab, x, s, &eq_table(&z[var + 1..y]), &eq_c);
            q = sums;
            crate::runtime::pool::give(std::mem::replace(&mut tab, next));
            trace(&format!("L{level} row round {}", var - first), t0);
        }
    }

    /// A layer ℓ ≥ 6 from the stored level (positions c′ + 2^s·y over the next level's index; a zero column's values
    /// are 1, [`Self::forward`]).
    fn layer_stored<P: ProverTr + ?Sized>(&self, tr: &mut P, level: usize, c: LevelClaim, v: &[u128]) -> Result<LevelClaim> {
        let plan = layer_plan(self.t, self.s, level, self.mat_log);
        assert_eq!(plan.early(), 0, "stored layers have no lookup rounds");
        let z = claim_point(&c);
        let (cc, cv, live) = (self.ccols(), self.s, self.live);
        let fill = |p0: usize, rows: &mut [u128]| {
            for (k, pair) in rows.chunks_exact_mut(2).enumerate() {
                let p = p0 + k;
                let (cp, y) = (p & (cc - 1), p >> cv);
                if cp < live {
                    pair[0] = v[2 * y * live + cp];
                    pair[1] = v[(2 * y + 1) * live + cp];
                } else {
                    pair[0] = 1;
                    pair[1] = 1;
                }
            }
        };
        self.finish_layer(tr, &plan, &z, vec![zero(); z.len()], c.value, one(), fill)
    }

    /// Layers 4 .. base − 1: each child is the product of per = 2^(ℓ−3) level-3 table values (`t3h`, the halves of
    /// [`Self::t3_halves`]). The first J in-tree variables are bound by lookup rounds ([`Self::lookup_layer`]): a folded
    /// child is Σ_w eq(ρ, w)·Π_i T3[…], the eq factor applied to the first factor's table (a scaled copy per unit, made
    /// by the pass).
    fn layer_t3<P: ProverTr + ?Sized>(&self, tr: &mut P, level: usize, c: LevelClaim, t3h: &[u128]) -> Result<LevelClaim> {
        let plan = layer_plan(self.t, self.s, level, self.mat_log);
        let z = claim_point(&c);
        let r = vec![zero(); z.len()];
        let (words, s, y, limit, live) = (self.bits.words(), self.s, plan.y_vars, self.lookups[1], self.live);
        if level == 4 {
            self.lookup_layer(tr, level, &plan, &z, r, c.value, one(), &Products::<2> { words, t3h, s, live }, y, limit)
        } else {
            self.lookup_layer(tr, level, &plan, &z, r, c.value, one(), &Products::<4> { words, t3h, s, live }, y, limit)
        }
    }

    /// The tables of a layer ℓ ≤ 2 after its bit rounds (into `buf`, layout [chunk][side][32]): entry e8 of a side
    /// is Σ_α eq(r, α)·T_ℓ[corner α][bits of corner α in e8], r the bit-round challenges. The corners split between
    /// the byte's nibbles, so it is lo[e8 mod 16] + hi[e8 / 16] for two 16-entry tables (lo at 0 .. 16, hi at 16 .. 32),
    /// an eighth of a byte table's memory; the passes expand them where they read a chunk's words ([`Chunks`]).
    fn fill_low_tables(&self, level: usize, buf: &mut Vec<u128>, r: &[K]) {
        let kk = 3 - level;
        let chunks = 1usize << (self.t - 4);
        buf.resize(chunks * 2 * 32, 0);
        let eq_r = eq_table(r);
        let width = 1usize << level;
        let pats = 1usize << width;
        // Corners per nibble.
        let half = (1usize << kk) / 2;
        let a = self.images;
        buf.par_chunks_mut(2 * 32).enumerate().for_each(|(chunk, tabs)| {
            for side in 0..2 {
                // Scaled corner tables sc[α][e] = eq_r[α]·Π_{m ∈ e} A[row of corner α, m].
                let mut sc = [[zero(); 16]; 8];
                for alpha in 0..1usize << kk {
                    let base = 16 * chunk + (2 * alpha + side) * width;
                    sc[alpha][0] = eq_r[alpha];
                    for e in 1..pats {
                        sc[alpha][e] = sc[alpha][e & (e - 1)] * a[base + e.trailing_zeros() as usize];
                    }
                }
                let tab = &mut tabs[side * 32..(side + 1) * 32];
                for (h, nib) in tab.chunks_exact_mut(16).enumerate() {
                    for (f, out) in nib.iter_mut().enumerate() {
                        let sum = (0..half).fold(zero(), |acc, i| acc + sc[h * half + i][(f >> (i * width)) & (pats - 1)]);
                        *out = sum.to_raw();
                    }
                }
            }
        });
    }

    /// A layer ℓ ≤ 3: bit rounds (ℓ ≤ 2), then the lookup rounds and the rest ([`Self::lookup_layer`]) on the chunks:
    /// their tables are the level-3 halves `t3h` at ℓ = 3, below it the folded nibble tables, written into `tabs`. The
    /// passes read the level's E/O patterns off the raw words ([`Chunks`]).
    fn layer_low<P: ProverTr + ?Sized>(&self, tr: &mut P, level: usize, c: LevelClaim, t3h: &[u128], tabs: &mut Vec<u128>) -> Result<LevelClaim> {
        let plan = layer_plan(self.t, self.s, level, self.mat_log);
        let z = claim_point(&c);
        let mut r = vec![zero(); z.len()];
        let (mut claim, mut pi) = (c.value, one());
        if level < 3 {
            let t0 = std::time::Instant::now();
            let rb = self.bit_rounds(tr, level, &z, &mut claim, &mut pi)?;
            trace(&format!("L{level} bit rounds"), t0);
            r[..rb.len()].copy_from_slice(&rb);
            let t0 = std::time::Instant::now();
            self.fill_low_tables(level, tabs, &rb);
            trace(&format!("L{level} tables"), t0);
        }
        let g: &[u128] = if level == 3 { t3h } else { tabs };
        let (words, s, limit, live) = (self.bits.words(), self.s, self.lookups[0], self.live);
        match level {
            0 => self.lookup_layer(tr, level, &plan, &z, r, claim, pi, &Chunks::<0> { words, g, s, live }, self.t - 4, limit),
            1 => self.lookup_layer(tr, level, &plan, &z, r, claim, pi, &Chunks::<1> { words, g, s, live }, self.t - 4, limit),
            2 => self.lookup_layer(tr, level, &plan, &z, r, claim, pi, &Chunks::<2> { words, g, s, live }, self.t - 4, limit),
            _ => self.lookup_layer(tr, level, &plan, &z, r, claim, pi, &Chunks::<3> { words, g, s, live }, self.t - 4, limit),
        }
    }

    /// The K = 3 − ℓ bit rounds of a layer ℓ ≤ 2 from one bucket pass. Returns their challenges.
    fn bit_rounds<P: ProverTr + ?Sized>(&self, tr: &mut P, level: usize, z: &[K], claim: &mut K, pi: &mut K) -> Result<Vec<K>> {
        let kk = 3 - level;
        let nc = 1usize << kk;
        let cross = if cross_direct(self.s) { self.cross_sums_direct(level, z) } else { self.cross_sums(level, z) };
        let mut r: Vec<K> = Vec::with_capacity(kk);
        for k in 0..kk {
            let eq_mid = eq_table(&z[k + 1..kk]);
            let eq_r = eq_table(&r);
            let (mut q0, mut q2) = (zero(), zero());
            for (tail, &em) in eq_mid.iter().enumerate() {
                for (a, &ea) in eq_r.iter().enumerate() {
                    for (b, &eb) in eq_r.iter().enumerate() {
                        let w = em * ea * eb;
                        for u in 0..2 {
                            for v in 0..2 {
                                let alpha = a | (u << k) | (tail << (k + 1));
                                let beta = b | (v << k) | (tail << (k + 1));
                                let term = w * cross[alpha * nc + beta];
                                q2 += term;
                                if u == 0 && v == 0 {
                                    q0 += term;
                                }
                            }
                        }
                    }
                }
            }
            let s = gruen_coeffs(*claim, *pi, z[k], q0, &[q2])?;
            let x = prove_round(tr, &s, G_ROUND);
            *claim = poly_eval(&s, x);
            *pi *= eq1(z[k], x);
            r.push(x);
        }
        Ok(r)
    }

    /// [`Self::cross_sums`] column by column, for few columns (2^s at most a few hundred per chunk, where the
    /// 4 × 256-entry buckets and their transforms cost more than the columns). Level 0: E_α = 1 + a_α·e_α with a_α =
    /// A + 1 and e_α a bit, so Ĉ is S + a_α·S_α + b_β·S_β + a_α·b_β·S_αβ from XOR sums of eq(z_c′, c′) over the
    /// columns with the bits set. Level 1: per corner pair a 16-cell histogram of the joint (E, O) pattern. Level
    /// 2: the products themselves. Exact field sums: the same values as the bucket pass.
    fn cross_sums_direct(&self, level: usize, z: &[K]) -> Vec<K> {
        let kk = 3 - level;
        let nc = 1usize << kk;
        let y_vars = self.t - level - 1;
        let eq_ch = eq_table(&z[kk..y_vars]);
        let eq_c = eq_table(&z[y_vars..y_vars + self.s]);
        let width = 1usize << level;
        let pats = 1usize << width;
        let mask = (pats - 1) as u16;
        let a = self.images;
        let body = |acc: &mut Vec<K>, wr: usize| {
            let words = self.bits.word_row(wr);
            for j in 0..4 {
                let chunk = 4 * wr + j;
                // Corner tables te[α][e], to[β][o].
                let mut te = [[zero(); 16]; 8];
                let mut to = [[zero(); 16]; 8];
                for corner in 0..nc {
                    for (side, tabs) in [(0usize, &mut te), (1, &mut to)] {
                        let base = 16 * chunk + (2 * corner + side) * width;
                        let t = &mut tabs[corner];
                        t[0] = one();
                        for e in 1..pats {
                            t[e] = t[e & (e - 1)] * a[base + e.trailing_zeros() as usize];
                        }
                    }
                }
                let mut local = [zero(); 64];
                match level {
                    0 => {
                        let (mut s_all, mut se, mut so, mut seo) = (0u128, [0u128; 8], [0u128; 8], [0u128; 64]);
                        for (&x, e) in words.iter().zip(&eq_c) {
                            let x = (x >> (16 * j)) as u16 as u64;
                            let e = e.to_raw();
                            s_all ^= e;
                            let (eb, ob) = (super::bits::e8_lanes(x, 0) & 0xff, super::bits::o8_lanes(x, 0) & 0xff);
                            let mut m = eb;
                            while m != 0 {
                                let al = m.trailing_zeros() as usize;
                                se[al] ^= e;
                                let mut n = ob;
                                while n != 0 {
                                    seo[al * 8 + n.trailing_zeros() as usize] ^= e;
                                    n &= n - 1;
                                }
                                m &= m - 1;
                            }
                            let mut n = ob;
                            while n != 0 {
                                so[n.trailing_zeros() as usize] ^= e;
                                n &= n - 1;
                            }
                        }
                        let s_all = K::from_raw(s_all);
                        let av: [K; 8] = std::array::from_fn(|al| te[al][1] + one());
                        let bv: [K; 8] = std::array::from_fn(|be| to[be][1] + one());
                        let ase: [K; 8] = std::array::from_fn(|al| av[al] * K::from_raw(se[al]));
                        let bso: [K; 8] = std::array::from_fn(|be| bv[be] * K::from_raw(so[be]));
                        for al in 0..8 {
                            for be in 0..8 {
                                local[al * 8 + be] = s_all + ase[al] + bso[be] + av[al] * (bv[be] * K::from_raw(seo[al * 8 + be]));
                            }
                        }
                    }
                    1 => {
                        // h[(α·4 + β)·16 + e + 4·o].
                        let mut h = [0u128; 256];
                        for (&x, e) in words.iter().zip(&eq_c) {
                            let x = (x >> (16 * j)) as u16;
                            let e = e.to_raw();
                            let ev: [usize; 4] = std::array::from_fn(|al| ((x >> (2 * al * width)) & mask) as usize);
                            let ov: [usize; 4] = std::array::from_fn(|be| ((x >> ((2 * be + 1) * width)) & mask) as usize);
                            for al in 0..4 {
                                for be in 0..4 {
                                    h[(al * 4 + be) * 16 + ev[al] + 4 * ov[be]] ^= e;
                                }
                            }
                        }
                        for al in 0..4 {
                            for be in 0..4 {
                                let cell = &h[(al * 4 + be) * 16..(al * 4 + be + 1) * 16];
                                let mut v = zero();
                                for ee in 0..4 {
                                    let mut inner = K::from_raw(cell[ee]);
                                    for oo in 1..4 {
                                        inner += to[be][oo] * K::from_raw(cell[ee + 4 * oo]);
                                    }
                                    v += if ee == 0 { inner } else { te[al][ee] * inner };
                                }
                                local[al * 4 + be] = v;
                            }
                        }
                    }
                    _ => {
                        let mut wide = [crate::field::simd::Wide::zero(); 4];
                        for (&x, &e) in words.iter().zip(&eq_c) {
                            let x = (x >> (16 * j)) as u16;
                            let ev: [usize; 2] = std::array::from_fn(|al| ((x >> (2 * al * width)) & mask) as usize);
                            let ov: [usize; 2] = std::array::from_fn(|be| ((x >> ((2 * be + 1) * width)) & mask) as usize);
                            let w: [K; 2] = std::array::from_fn(|al| e * te[al][ev[al]]);
                            for al in 0..2 {
                                for be in 0..2 {
                                    wide[al * 2 + be].madd2(crate::field::simd::V::of(w[al]), crate::field::simd::V::of(to[be][ov[be]]));
                                }
                            }
                        }
                        for (l, w) in local.iter_mut().zip(wide) {
                            *l = w.get();
                        }
                    }
                }
                let w = eq_ch[chunk];
                for (acc, &l) in acc.iter_mut().zip(&local[..nc * nc]) {
                    *acc += w * l;
                }
            }
        };
        (0..self.bits.word_rows())
            .into_par_iter()
            .fold(
                || vec![zero(); nc * nc],
                |mut acc, wr| {
                    body(&mut acc, wr);
                    acc
                },
            )
            .reduce(
                || vec![zero(); nc * nc],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            )
    }

    /// Ĉ[α·2^K + β] = Σ_{chunk, c′} eq(z_rest, chunk)·eq(z_c′, c′)·E_α·O_β over the corners of a layer ℓ ≤ 2.
    fn cross_sums(&self, level: usize, z: &[K]) -> Vec<K> {
        let kk = 3 - level;
        let nc = 1usize << kk;
        let half = nc / 2;
        let y_vars = self.t - level - 1;
        let eq_ch = eq_table(&z[kk..y_vars]);
        let eq_c = eq_table(&z[y_vars..y_vars + self.s]);
        let width = 1usize << level;
        let pats = 1usize << width;
        let maps = marginal_maps(level);
        let word_rows = self.bits.word_rows();
        // The zero columns all fall in the buckets of pattern 0, with their eq_c values' sum.
        let live = self.live.min(eq_c.len());
        let zero_w = eq_c[live..].iter().fold(0u128, |a, e| a ^ e.to_raw());
        let zero_pb = pair_bytes(0, level);
        let body = |acc: &mut Vec<K>, buckets: &mut Vec<u128>, wr: usize| {
            let words = &self.bits.word_row(wr)[..live];
            for j in 0..4 {
                let chunk = 4 * wr + j;
                buckets.iter_mut().for_each(|x| *x = 0);
                for (&x, e) in words.iter().zip(&eq_c) {
                    let pb = pair_bytes((x >> (16 * j)) as u16, level);
                    let e = e.to_raw();
                    for (k, &b) in pb.iter().enumerate() {
                        buckets[k * 256 + b as usize] ^= e;
                    }
                }
                for (k, &b) in zero_pb.iter().enumerate() {
                    buckets[k * 256 + b as usize] ^= zero_w;
                }
                // Corner tables te[α][e], to[β][o].
                let mut te = vec![[zero(); 16]; nc];
                let mut to = vec![[zero(); 16]; nc];
                let a = self.images;
                for corner in 0..nc {
                    for (side, tabs) in [(0usize, &mut te), (1, &mut to)] {
                        let base = 16 * chunk + (2 * corner + side) * width;
                        let t = &mut tabs[corner];
                        t[0] = one();
                        for e in 1..pats {
                            t[e] = t[e & (e - 1)] * a[base + e.trailing_zeros() as usize];
                        }
                    }
                }
                let mut local = [zero(); 64];
                let mut mbuf = [zero(); 256];
                let mut inner = [zero(); 16];
                let mut sup = [0u128; 256];
                for (k, &(eh, oh)) in PAIR_HALVES.iter().enumerate() {
                    let bucket = &buckets[k * 256..(k + 1) * 256];
                    if level < 2 {
                        sup.copy_from_slice(bucket);
                        superset_sums(&mut sup);
                    }
                    for ap in 0..half.max(1) {
                        for bp in 0..half.max(1) {
                            let mi = ap * half.max(1) + bp;
                            // The joint (E, O) pattern of the pair has 2·2^ℓ bits: 4, 16 or 256 entries.
                            let m = &mut mbuf[..pats * pats];
                            if level < 2 {
                                // Below level 2 a map keeps 2·2^ℓ of the byte's 8 bits: its marginal is the Möbius
                                // inverse of the superset sums on those bits (exact sums, so the same values).
                                for (x, &mask) in m.iter_mut().zip(&subcube_masks(level)[mi]) {
                                    *x = K::from_raw(sup[mask as usize]);
                                }
                                superset_inverse(m);
                            } else {
                                m.fill(zero());
                                for (&slot, &x) in maps[mi].iter().zip(bucket) {
                                    m[slot as usize] += K::from_raw(x);
                                }
                            }
                            let (alpha, beta) = (ap + eh * half, bp + oh * half);
                            let (te_a, to_b) = (&te[alpha], &to[beta]);
                            // Σ_e te[e]·Σ_o to[o]·m[e + 2^width·o], vectorized dot products.
                            for (e, x) in inner[..pats].iter_mut().enumerate() {
                                *x = crate::field::simd::dot_strided(&to_b[..pats], &m[e..], pats);
                            }
                            local[alpha * nc + beta] += crate::field::simd::dot_strided(&te_a[..pats], &inner[..pats], 1);
                        }
                    }
                }
                let w = eq_ch[chunk];
                for (a, &l) in acc.iter_mut().zip(&local[..nc * nc]) {
                    *a += w * l;
                }
            }
        };
        (0..word_rows)
            .into_par_iter()
            .fold(
                || (vec![zero(); nc * nc], vec![0u128; 4 * 256]),
                |(mut acc, mut buckets), wr| {
                    body(&mut acc, &mut buckets, wr);
                    (acc, buckets)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![zero(); nc * nc],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            )
    }
}

/// Levels the forward pass builds per block of base rows ([`Prover::forward`]).
const FUSED: usize = 4;

/// Whether the prover sums the trailing zero columns in closed form ([`Prover::live`]); MAGNETAR_BITZ_ZERO_SKIP=0 reads
/// them like the others (prover only: the proof bytes are the same either way).
fn zero_skip() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("MAGNETAR_BITZ_ZERO_SKIP").map_or(true, |v| v != "0"))
}

/// Whether the bit rounds' cross sums go column by column ([`Prover::cross_sums_direct`]): for s ≤ 6, where 2^s
/// columns per chunk cost less than the bucket pass's four 256-entry buckets and their transforms (measured on a
/// 96-thread host: −0.5..−0.8 ms per proof at s ≤ 5, neutral at s = 6..8; more on hosts with fewer threads).
/// BITZ_CROSS_DIRECT_MAX_S overrides the bound for tuning (prover only: the proof bytes are the same either way;
/// negative turns the direct path off).
fn cross_direct(s: usize) -> bool {
    static D: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    (s as i64) <= *D.get_or_init(|| std::env::var("BITZ_CROSS_DIRECT_MAX_S").ok().and_then(|v| v.parse().ok()).unwrap_or(6))
}

/// Dense tables of at most 2^DIRECT_LOG positions are filled once and stored whole ([`Prover::finish_layer`]);
/// larger ones go through the fused first round. 16: at the pair stage's 2^27..2^29 bits (t = 17) the fused round
/// is faster from 2^17 positions on (measured with a BITZ_DIRECT_LOG sweep over 16..23).
/// BITZ_DIRECT_LOG overrides it for tuning (prover only: the proof bytes are the same either way).
fn direct_log() -> usize {
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("BITZ_DIRECT_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}

/// The most lookup passes a layer runs before it stores its folded table (levels ≤ 3, levels 4 and 5); the protocol's
/// further lookup rounds then run as dense rounds on that table. The protocol has J = log₂ bits − 25 lookup rounds at
/// levels ≤ 3 (one more per doubling, each a full pass over the patterns); the limit bounds the passes per layer, so
/// the layer stays linear in the matrix. BITZ_LOOKUPS=<low>,<l45> overrides it for tuning (prover only: the proof
/// bytes are the same either way); any other value (not two comma-separated integers) gives the default, silently.
///
/// **Memory.** For a matrix of 2^lb bits (2^(lb − 3) bytes) the table stored
/// after `limit` passes has 2^(lb + 1 − limit) bytes at a layer ℓ ≤ 3, 2^(lb − limit) at level 4 and 2^(lb − 1 − limit)
/// at level 5, and a dense row round holds 1.5 times its table (the table and its folded half). The default's largest
/// is a layer ℓ ≤ 3's, 2^(lb − 2) bytes (1 GiB at 2^32 bits); up to 2^35 bits it stays below the prover's other
/// buffers, so the peak RSS is the same as with limits (6, 4). A low limit costs memory: with `BITZ_LOOKUPS=0,0` a layer
/// ℓ ≤ 3 stores 2^(lb + 1) bytes, sixteen times the matrix (a peak RSS of 26.5 GB at 2^33 bits against 7.4 GB at the
/// default; 128 GiB for the table alone at 2^36).
fn lookup_limits() -> [usize; 2] {
    static D: std::sync::OnceLock<[usize; 2]> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let v: Option<Vec<usize>> = std::env::var("BITZ_LOOKUPS").ok().and_then(|v| v.split(',').map(|x| x.trim().parse().ok()).collect());
        match v.as_deref() {
            Some(&[low, l45]) => [low, l45],
            _ => LOOKUP_LIMITS,
        }
    })
}

/// The default of [`lookup_limits`]: the best of a sweep from 2^29 to 2^35 bits on an Apple M4 Max and an AMD
/// Ryzen 9 9950X (`bitz_bench`, rounds of interleaved runs). Against the earlier (6, 4), (3, 3) takes 8–23% off the
/// GKR at 2^30 … 2^33 bits on both, is neutral at 2^29 (J = 4) and at 2^34 … 2^35, and leaves the peak RSS
/// unchanged; it has no effect below 2^29, where J ≤ 3.
/// A pass reads the 2^(lb − 3)-byte bit matrix and the table stored after `limit` passes has 2^(lb + 1 − limit) bytes
/// at levels ≤ 3, so a pass and the dense rounds it replaces both scale with the matrix, and the best limit does not
/// depend much on its size.
const LOOKUP_LIMITS: [usize; 2] = [3, 3];

/// sc holds factor rows of n values (row i at i·n); multiply rows base .. base + m (m a power of two) into row base.
fn product_tree(sc: &mut [u128], n: usize, base: usize, m: usize) {
    let mut stride = 1;
    while stride < m {
        for i in (0..m).step_by(2 * stride) {
            let (x, y) = sc.split_at_mut((base + i + stride) * n);
            kernels::mul_assign_elems(&mut x[(base + i) * n..(base + i + 1) * n], &y[..n]);
        }
        stride *= 2;
    }
}

/// The claim's point in canonical order (in-tree coordinates, then column coordinates).
fn claim_point(c: &LevelClaim) -> Vec<K> {
    c.point_y.iter().chain(&c.point_c).copied().collect()
}

/// z[S] ← Σ_{v ⊇ S} z[v] over the 8 bits of a byte (sums in characteristic 2: XOR).
#[inline(always)]
fn superset_sums(z: &mut [u128; 256]) {
    for bit in 0..8 {
        let step = 1usize << bit;
        for v in 0..256usize {
            if v & step == 0 {
                z[v] ^= z[v | step];
            }
        }
    }
}

/// The inverse of [`superset_sums`] on a cube of m.len() = 2^d entries (in characteristic 2 the same transform):
/// from the superset sums of a pattern's bits, the sums of the bytes whose bits there are exactly the pattern.
#[inline(always)]
fn superset_inverse(m: &mut [K]) {
    let n = m.len();
    let mut step = 1;
    while step < n {
        for v in 0..n {
            if v & step == 0 {
                let hi = m[v | step];
                m[v] += hi;
            }
        }
        step <<= 1;
    }
}

/// For a layer ℓ < 2 and each map of [`marginal_maps`]: per joint pattern slot s (e | o << 2^ℓ), the byte mask
/// of its set bits (corner a′'s E bits at 2a′·2^ℓ.., corner b′'s O bits at (2b′ + 1)·2^ℓ..).
fn subcube_masks(level: usize) -> &'static [Vec<u8>] {
    static M: std::sync::OnceLock<[Vec<Vec<u8>>; 2]> = std::sync::OnceLock::new();
    &M.get_or_init(|| {
        std::array::from_fn(|lv| {
            let width = 1usize << lv;
            let half = (1usize << (3 - lv)) / 2;
            let mut out = Vec::new();
            for ap in 0..half {
                for bp in 0..half {
                    out.push(
                        (0..1usize << (2 * width))
                            .map(|slot| {
                                let (e, o) = (slot & ((1 << width) - 1), slot >> width);
                                ((e << (2 * ap * width)) | (o << ((2 * bp + 1) * width))) as u8
                            })
                            .collect(),
                    );
                }
            }
            out
        })
    })[level]
}

/// For a layer ℓ ≤ 2, per (E slot a′, O slot b′) of a pair byte (index a′·half + b′), the map from the byte to
/// the joint pattern e | o << 2^ℓ of corner a′'s E rows and corner b′'s O rows.
fn marginal_maps(level: usize) -> &'static [Vec<u8>] {
    static M: std::sync::OnceLock<[Vec<Vec<u8>>; 3]> = std::sync::OnceLock::new();
    &M.get_or_init(|| {
        std::array::from_fn(|lv| {
            let width = 1usize << lv;
            let half = (1usize << (3 - lv)) / 2;
            let mask = (1usize << width) - 1;
            let mut maps = Vec::new();
            for ap in 0..half.max(1) {
                for bp in 0..half.max(1) {
                    maps.push(
                        (0..256usize)
                            .map(|byte| {
                                let e = (byte >> (2 * ap * width)) & mask;
                                let o = (byte >> ((2 * bp + 1) * width)) & mask;
                                (e | (o << width)) as u8
                            })
                            .collect(),
                    );
                }
            }
            maps
        })
    })[level]
}

#[cfg(test)]
mod path_tests {
    use super::super::gkr::MAT_LOG;
    use super::*;
    use crate::protocol::TestRng;

    fn setup(rng: &mut TestRng, t: usize, s: usize) -> (BitMatrix, Vec<K>) {
        // Sparse and dense words, and the all-zero / all-one patterns, so every bucket and corner is hit.
        let words: Vec<u64> = (0..(1usize << (t + s)) / 64)
            .map(|i| match i % 7 {
                0 => 0,
                1 => !0,
                2 => rng.next_u64() & rng.next_u64(),
                _ => rng.next_u64(),
            })
            .collect();
        (BitMatrix::from_words(t, s, words), rng.ks(1 << t))
    }

    /// The column-by-column cross sums equal the bucket pass at every level ≤ 2, for every shape the switch can pick.
    #[test]
    fn direct_cross_sums_equal_the_bucket_pass() {
        let mut rng = TestRng(0xb172_c055);
        for (t, s) in [(6, 0), (7, 1), (8, 0), (8, 3), (10, 6), (12, 2), (13, 8), (16, 0), (17, 5)] {
            let (bits, images) = setup(&mut rng, t, s);
            let p = Prover::new(&bits, &images, MAT_LOG);
            for level in 0..3 {
                let z = rng.ks(t - level - 1 + s);
                assert_eq!(p.cross_sums_direct(level, &z), p.cross_sums(level, &z), "t={t} s={s} level={level}");
            }
        }
    }

    /// The forward pass's stored levels (from the halves) against the definition: level ℓ at (y, c′) is the
    /// product of the images A_b over the set bits b of rows [y·2^ℓ, (y + 1)·2^ℓ) of column c′, by the previous
    /// prover's path (full T3 tables of 256 products per level-3 position, then products of pairs).
    #[test]
    fn forward_from_halves_equals_the_t3_tables() {
        let mut rng = TestRng(0x7_3ab1e5);
        // Every column live, then the columns from `live` on zero (only the live ones are stored: tiles of fewer
        // columns, a short last tile).
        for (t, s, live) in [(6, 0, 1), (8, 0, 1), (8, 4, 16), (10, 6, 64), (12, 9, 512), (16, 0, 1), (17, 3, 8), (8, 4, 5), (7, 9, 300), (10, 8, 100)] {
            let (bits, images) = setup(&mut rng, t, s);
            let bits = BitMatrix::from_words(t, s, bits.words().iter().enumerate().map(|(i, &w)| if i % (1 << s) < live { w } else { 0 }).collect());
            let p = Prover::new(&bits, &images, MAT_LOG).with_zero_skip(true);
            assert!(p.live() <= live && p.live() == bits.live_cols().max(1));
            let (levels, offsets) = p.forward(&p.t3_halves());
            // Oracle: T3[y3][v] = Π_{i ∈ v} A_(8·y3 + i), then level 3 at (y3, c′) = T3[y3][byte], then pairs.
            let cc = 1usize << s;
            let mut level: Vec<K> = (0..(1usize << (t - 3)) * cc)
                .map(|i| {
                    let (y3, c) = (i / cc, i % cc);
                    let byte = (bits.word(y3 >> 3, c) >> (8 * (y3 & 7))) & 0xff;
                    (0..8).filter(|f| byte >> f & 1 == 1).fold(one(), |acc, f| acc * images[8 * y3 + f])
                })
                .collect();
            for l in 3..=t {
                if l >= p.base() {
                    // Rows of the live columns.
                    let (at, lv) = (offsets[l - p.base()], p.live());
                    assert_eq!(offsets[l - p.base() + 1] - at, (level.len() / cc) * lv);
                    let got: Vec<K> = levels[at..at + (level.len() / cc) * lv].iter().map(|&x| K::from_raw(x)).collect();
                    let want: Vec<K> = level.chunks(cc).flat_map(|row| row[..lv].iter().copied()).collect();
                    assert_eq!(got, want, "t={t} s={s} live={live} level={l}");
                    assert!(level.chunks(cc).all(|row| row[lv..].iter().all(|&x| x == one())), "zero columns are 1");
                }
                if l < t {
                    level = (0..level.len() / 2).map(|i| level[2 * (i / cc) * cc + i % cc] * level[(2 * (i / cc) + 1) * cc + i % cc]).collect();
                }
            }
        }
    }

    /// The zero-column skip changes no byte: on matrices whose columns from `live` on are zero, at shapes with lookup
    /// passes, stored lookup tables and dense row rounds at every level ≤ 5 (small mat_log), several column tiles and
    /// tiles wholly in the zero columns, the proof with the skip is the proof without it, and the verifier accepts it.
    #[test]
    fn zero_skip_keeps_the_proof_bytes() {
        use super::super::gkr;
        use crate::protocol::jt;
        let mut rng = TestRng(0x2e70_5c1d);
        for (t, s, mat, live) in [(8, 4, MAT_LOG, 5), (9, 7, 4, 100), (10, 5, 4, 17), (12, 9, 12, 300), (11, 8, 6, 1), (13, 4, 8, 16), (10, 8, 6, 0), (9, 9, 7, 511)] {
            let (bits, images) = setup(&mut rng, t, s);
            let bits = BitMatrix::from_words(t, s, bits.words().iter().enumerate().map(|(i, &w)| if i % (1 << s) < live { w } else { 0 }).collect());
            let zeta = rng.ks(s);
            let ez = eq_table(&zeta);
            let value = (0..1usize << s).fold(zero(), |a, c| a + ez[c] * (0..1usize << t).filter(|&b| bits.bit(b, c)).fold(one(), |p, b| p * images[b]));
            let root = LevelClaim { point_y: Vec::new(), point_c: zeta, value };
            let run = |skip: bool| {
                let p = Prover::new(&bits, &images, mat).with_zero_skip(skip);
                assert_eq!(p.live(), if skip { bits.live_cols().max(1) } else { 1 << s });
                let mut tr = jt::prover(b"zero skip");
                let leaf = p.prove(&mut tr, root.clone(), &mut Default::default()).unwrap();
                (leaf, tr.narg().to_vec())
            };
            let (dense, skipped) = (run(false), run(true));
            assert_eq!(dense, skipped, "t={t} s={s} mat={mat} live={live}");
            let mut v = jt::verifier(b"zero skip", &skipped.1);
            assert_eq!(gkr::verify(&mut v, t, mat, root.clone()), Ok(skipped.0), "t={t} s={s} mat={mat} live={live}");
        }
    }

    /// `t3_row` against the definition for every byte value at every byte position, on whole and partial tiles:
    /// row[k] = Π_{i ∈ byte} A_(8·y3 + i). The stored levels multiply 8 level-3 values, which would hide a factor
    /// placed at the wrong position; this checks each value on its own.
    #[test]
    fn t3_row_is_the_product_over_the_byte() {
        let mut rng = TestRng(0x73a0_b17e);
        let (t, s) = (6, 8);
        // Column c holds byte (c + 37·j) mod 256 at byte position j: every value at every position.
        let byte = |c: usize, j: usize| (c + 37 * j) & 0xff;
        let words: Vec<u64> = (0..1usize << s).map(|c| (0..8).fold(0u64, |w, j| w | (byte(c, j) as u64) << (8 * j))).collect();
        let bits = BitMatrix::from_words(t, s, words);
        let images = rng.ks(1 << t);
        let p = Prover::new(&bits, &images, MAT_LOG);
        let t3h = p.t3_halves();
        for y3 in 0..8 {
            for (c0, n) in [(0, 256), (0, 100), (100, 156)] {
                let mut row = vec![0u128; n];
                p.t3_row(&t3h, y3, c0, &mut row);
                for (k, &got) in row.iter().enumerate() {
                    let v = byte(c0 + k, y3);
                    let want = (0..8).filter(|f| v >> f & 1 == 1).fold(one(), |acc, f| acc * images[8 * y3 + f]);
                    assert_eq!(K::from_raw(got), want, "y3={y3} c0={c0} k={k} byte={v}");
                }
            }
        }
    }
}
