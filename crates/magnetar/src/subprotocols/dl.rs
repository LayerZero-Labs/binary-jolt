//! base definition layers (prototype): owners of the virtual-defined z blocks.
//!
//! A virtual-defined word V (block of width 2^lw, bits k < used) has, per bit,
//!   V_k(u) = sum_t G_t(u) S_{t,k}(u) + O_k(u),
//! with G_t a broadcast guard (an F2-linear form of z columns, the same for every k) and S_{t,k},
//! O_k F2-linear forms (taken from dag.json; a select whose guards sum to 1 is rewritten with its
//! last case as the linear part). A claim on V at (rho, r) is sum_u eq(r,u) sum_k eq(rho,k) V_k(u).
//!
//! Broadcast stage: all claims of the stage share one sumcheck over u (n rounds, degree 3):
//!   sum_u sum_i gamma_i eq(r_i, u) [ sum_t G_t(u) L_{i,t}(u) + O_i(u) ],
//! where L_{i,t}(u) = sum_k W_i(k) S_{t,k}(u) and O_i likewise (W_i the merged weights of the
//! claims on one block at one cycle point). At the final point r' the prover sends the MLEs at r'
//! of the source columns: committed columns individually, virtual source blocks whole. The
//! verifier recomputes G, L and O and checks the final identity. After all source values, it
//! samples one kappa per distinct virtual source block width lw (ceil(log2 lw) grinding bits,
//! widths ordered by their first block in ascending z); every virtual source block of width lw
//! becomes a point claim at (kappa_lw, r'). Committed columns become Mosaic column claims.
//!
//! Bitwise stage (V_k = xa_k b_k): a claim on V at (rho, r) is reduced bit variables first
//! (lw rounds, degree 3, Gruen on rho), then u (n rounds), to xa and b at (rho', r').

mod bitwise;
mod grid;
mod joint;
mod layer;
mod physical;

pub use bitwise::{prove_bitwise, verify_bitwise};
pub use joint::{prove_broadcast_joint, verify_broadcast_joint, ChannelTr, JointOut};
pub use layer::{layer, Bitwise, Block, Layer};

use grid::{grid_depth, grid_rounds};
use layer::Form;
use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::ColumnMap;
use crate::field::bit_sums::ColumnSums;
use crate::field::eq::{eq_eval, eq_table, MAX_COLS};
use crate::protocol::*;
use crate::zkvm::witness::Planes;
use std::collections::BTreeSet;

const G_ROUND: u32 = 2; // degree 3: loss 3

/// Weighted claim group: claims on one block at one cycle point, merged.
struct Group {
    block: usize,
    r: Vec<K>,
    weights: Vec<K>,
    /// sum of gamma_i v_i over the merged claims.
    value: K,
}

/// Claim (rho, r) on a block of log width lw -> eq weights over the 2^lw bits.
fn weights_of(c: &Claim, lw: usize) -> (Vec<K>, Vec<K>) {
    let (rho, r) = c.point.split_at(lw);
    (eq_table(rho), r.to_vec())
}

fn merge(claims: &[Claim], blocks: &[Block], gamma: &[K]) -> Result<(Vec<Group>, K)> {
    let mut groups: Vec<Group> = Vec::new();
    let mut total = zero();
    for (c, &g) in claims.iter().zip(gamma) {
        let Poly::Virtual(seg) = c.poly else { return Err(Error::Reject("dl claim not virtual")) };
        let bi = blocks.iter().position(|b| b.seg == seg).ok_or(Error::Reject("dl claim block"))?;
        if c.point.len() < blocks[bi].lw {
            return Err(Error::Reject("dl claim arity"));
        }
        let (w, r) = weights_of(c, blocks[bi].lw);
        total += g * c.value;
        match groups.iter_mut().find(|x| x.block == bi && x.r == r) {
            Some(gr) => {
                for (a, b) in gr.weights.iter_mut().zip(&w) {
                    *a += g * *b;
                }
                gr.value += g * c.value;
            }
            None => groups.push(Group { block: bi, r, weights: w.iter().map(|&x| g * x).collect(), value: g * c.value }),
        }
    }
    let Some(n) = groups.first().map(|g| g.r.len()) else { return Err(Error::Reject("dl claim list empty")) };
    if groups.iter().any(|g| g.r.len() != n) {
        return Err(Error::Reject("dl cycle arity"));
    }
    Ok((groups, total))
}

/// Source columns sent at r' (ascending): committed columns individually (or, with `compress`,
/// whole committed blocks: rv64m.md M10 item 2), virtual source blocks whole (all columns of the
/// block), the constant column excluded.
fn source_columns(blocks: &[Block], c: &Circuit, map: &ColumnMap, compress: bool) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for b in blocks {
        for (g, src) in &b.terms {
            set.extend(g.iter().copied());
            for f in src {
                set.extend(f.iter().copied());
            }
        }
        for f in &b.linear {
            set.extend(f.iter().copied());
        }
    }
    set.remove(&c.const_z);
    let mut out = BTreeSet::new();
    for z in set {
        let (owner, offset, lw) = map.locate(z).unwrap_or_else(|| panic!("source column {z} without owner"));
        if compress || matches!(owner, Poly::Virtual(_)) {
            let base = z - offset;
            out.extend(base..base + (1 << lw));
        } else {
            out.insert(z);
        }
    }
    out.into_iter().collect()
}

/// The widths (log2) of the compressed source blocks in κ order (ascending z of their first
/// block); the last κ site opens a squeeze run with the next stage's γ (loss 1), so it grinds
/// ceil(log2(lw + 1)) bits, the others ceil(log2 lw) (fiat-shamir.md, rv64m.md M10 item 3).
fn kappa_grinds(map: &ColumnMap, cols: &[usize], compress: bool, extra: &[usize]) -> Vec<(usize, u32)> {
    let mut widths = Vec::new();
    for (columns, compress_committed) in [(cols, compress), (extra, true)] {
        let mut i = 0;
        while i < columns.len() {
            let (owner, offset, lw) = map.locate(columns[i]).expect("column owner");
            if compress_committed || matches!(owner, Poly::Virtual(_)) {
                debug_assert_eq!(offset, 0, "compressed columns form whole blocks");
                if !widths.contains(&lw) {
                    widths.push(lw);
                }
                i += 1 << lw;
            } else {
                i += 1;
            }
        }
    }
    let last = widths.len().saturating_sub(1);
    widths.iter().enumerate().map(|(k, &lw)| (lw, grind_bits((lw.max(1) + (k == last) as usize) as u64))).collect()
}

pub struct StageOut {
    pub claims: Vec<Claim>,
}

/// Bits [off, off + used) of a per-cycle lane word hold the word of one term (bit k = form k).
#[derive(Clone, Copy, Debug)]
struct Slot {
    lane: usize,
    off: usize,
    used: usize,
}

/// The F2 forms a stage reads per cycle: source words packed into 64-bit lanes (first fit) and
/// guard planes. Lane words are rebuilt per 64-cycle chunk from the chunk-major z words.
#[derive(Default)]
struct Layout {
    lanes: Vec<Vec<Form>>,
    guards: Vec<Form>,
    /// The plan that rebuilds the forms' columns of compact planes, made on the first load from the
    /// planes it loads (a layout serves one planes: `chunk_plan` refuses the plan on any other).
    plan: std::sync::OnceLock<Option<crate::zkvm::witness::Plan>>,
    physical: Option<physical::Reads>,
}

impl Layout {
    fn guard_count(&self) -> usize {
        self.physical.as_ref().map_or(self.guards.len(), |reads| reads.guard_count())
    }

    fn place(&mut self, forms: &[Form]) -> Slot {
        let used = forms.len();
        assert!(used <= 64);
        let lane = match self.lanes.iter().position(|l| l.len() + used <= 64) {
            Some(l) => l,
            None => {
                self.lanes.push(Vec::new());
                self.lanes.len() - 1
            }
        };
        let off = self.lanes[lane].len();
        self.lanes[lane].extend_from_slice(forms);
        Slot { lane, off, used }
    }
}

/// Lane words (per cycle) and guard words (per chunk) of one 64-cycle chunk.
struct Chunk {
    index: usize,
    lanes: Vec<[u64; 64]>,
    guards: Vec<u64>,
    grid_only: bool,
    /// The planes' chunk buffer (made on the first load).
    buf: Option<crate::zkvm::witness::ChunkBuf>,
}

impl Chunk {
    fn new(layout: &Layout) -> Self {
        let lanes = layout.physical.as_ref().map_or_else(
            || vec![[0; 64]; layout.lanes.len()], |reads| reads.initial_rows(),
        );
        Chunk { index: usize::MAX, lanes, guards: vec![0; layout.guard_count()], grid_only: false, buf: None }
    }

    /// Make chunk `w` current.
    #[inline]
    fn load(&mut self, layout: &Layout, planes: &Planes, w: usize) {
        if self.index != w || self.grid_only {
            self.reload(layout, planes, w, false);
        }
    }

    #[inline]
    fn load_grid(&mut self, layout: &Layout, planes: &Planes, w: usize) {
        if self.index != w {
            self.reload(layout, planes, w, true);
        }
    }

    #[inline(never)]
    fn reload(&mut self, layout: &Layout, planes: &Planes, w: usize, grid: bool) {
        self.index = w;
        self.grid_only = grid;
        if let Some(reads) = &layout.physical {
            reads.load(planes.stored_chunk(w), self, grid);
            return;
        }
        let plan = layout.plan.get_or_init(|| {
            let cols: Vec<usize> = layout.lanes.iter().flatten().chain(&layout.guards).flatten().copied().collect();
            planes.plan(&cols)
        });
        let cw = planes.chunk_plan(w, plan.as_ref(), self.buf.get_or_insert_with(|| planes.buf()));
        for (m, forms) in self.lanes.iter_mut().zip(&layout.lanes) {
            *m = [0; 64];
            for (k, f) in forms.iter().enumerate() {
                m[k] = form_word(cw, f);
            }
            crate::zkvm::witness::transpose64(m);
        }
        for (g, f) in self.guards.iter_mut().zip(&layout.guards) {
            *g = form_word(cw, f);
        }
    }

    #[inline]
    fn word(&self, s: Slot, u: usize) -> u64 {
        let w = self.lanes[s.lane][u] >> s.off;
        if s.used == 64 {
            w
        } else {
            w & ((1u64 << s.used) - 1)
        }
    }

    #[inline]
    fn guard(&self, g: usize, u: usize) -> u64 {
        (self.guards[g] >> u) & 1
    }
}

/// A chunk's word of an F2 form, from the chunk's column words (chunk-major: the forms of one
/// chunk read one contiguous run instead of one page per column).
#[inline]
fn form_word(cw: &[u64], f: &[usize]) -> u64 {
    f.iter().fold(0u64, |acc, &z| acc ^ cw[z])
}

/// All-ones mask when `bit` is 1.
#[inline]
fn mask(bit: u64) -> u64 {
    bit.wrapping_neg()
}

/// Weighted bit sums of several narrow words with one table set: each part sits at a fixed offset
/// of one 64-bit word, and the tables' columns are the outputs the parts contribute to.
struct Pack {
    /// (item, bit offset) of every part.
    parts: Vec<(usize, u32)>,
    /// Output index of every table column.
    outs: Vec<usize>,
    tables: ColumnSums,
}

impl Pack {
    /// Pack items (width, [(output, weights over the width)]) first fit into 64-bit words with at
    /// most MAX_COLS outputs each. The tables are bytes, or nibbles when the byte tables of all
    /// packs (`copies` sets of them read in one loop) reach `BYTE_TABLES_MAX`.
    fn build(items: &[(usize, Vec<(usize, &[K])>)], copies: usize) -> Vec<Pack> {
        let bytes = Self::build_with(items, false);
        let size: usize = bytes.iter().map(|p| p.tables.bytes()).sum();
        if copies * size >= BYTE_TABLES_MAX {
            Self::build_with(items, true)
        } else {
            bytes
        }
    }

    fn build_with(items: &[(usize, Vec<(usize, &[K])>)], nibbles: bool) -> Vec<Pack> {
        let mut groups: Vec<(Vec<(usize, u32)>, usize, Vec<usize>)> = Vec::new();
        for (i, (width, contrib)) in items.iter().enumerate() {
            let fits = |g: &(Vec<(usize, u32)>, usize, Vec<usize>)| {
                let extra = contrib.iter().filter(|(o, _)| !g.2.contains(o)).map(|(o, _)| *o).collect::<BTreeSet<_>>().len();
                g.1 + width <= 64 && g.2.len() + extra <= MAX_COLS
            };
            let gi = match groups.iter().position(fits) {
                Some(gi) => gi,
                None => {
                    groups.push((Vec::new(), 0, Vec::new()));
                    groups.len() - 1
                }
            };
            let g = &mut groups[gi];
            g.0.push((i, g.1 as u32));
            g.1 += width;
            for (o, _) in contrib {
                if !g.2.contains(o) {
                    g.2.push(*o);
                }
            }
        }
        groups
            .into_iter()
            .map(|(parts, bits, outs)| {
                let mut cols = vec![vec![zero(); bits]; outs.len()];
                for &(i, off) in &parts {
                    for (o, w) in &items[i].1 {
                        let c = outs.iter().position(|x| x == o).unwrap();
                        for (k, &x) in w.iter().enumerate() {
                            cols[c][off as usize + k] += x;
                        }
                    }
                }
                let refs: Vec<&[K]> = cols.iter().map(|c| &c[..]).collect();
                Pack { parts, outs, tables: ColumnSums::new(&refs, nibbles) }
            })
            .collect()
    }

    /// The packed word from per-item words.
    #[inline]
    fn word(&self, item: impl Fn(usize) -> u64) -> u64 {
        self.parts.iter().fold(0, |a, &(i, off)| a | item(i) << off)
    }
}

/// Byte tables read by one loop up to this size beat nibble tables (twice the lookups, a
/// sixteenth of the space); from here on the nibbles' L1 hits win (measured on the M4 at 2^24:
/// DL-B's 256 KiB and 1 MiB sets, against DL-C's 143 and 286 KiB, where bytes win narrowly).
/// (A 32 KiB threshold helped round 0 of bignum-mul and cost arithmetic's
/// produce 15 ms, so the M4 value stays.)
const BYTE_TABLES_MAX: usize = 256 << 10;

/// A table source: its word's slot and the output slots it adds to, with their weights.
type Source<'a> = (Slot, Vec<(usize, &'a [K])>);

/// One source term of a block: its word and its guard.
struct Term {
    slot: Slot,
    guard: usize,
}

/// A block with claims at one or more cycle points: L_{p,g} = W_p . S_t over its terms t with
/// guard g, and O_p = W_p . linear.
struct Member {
    terms: Vec<Term>,
    linear: Option<Slot>,
    used: usize,
    /// (point, merged weights) per claim group on the block.
    groups: Vec<(usize, Vec<K>)>,
}

/// Prove a broadcast definition-layer stage for the given blocks and claims.
///
/// Round 0 streams from the bits: with guards Boolean, sum_g G_g L_{p,g} + O_p at a cycle (and the
/// q_inf part) is one weighted bit sum of the member's guard-masked word (F2-linearity); members
/// are packed into 64-bit words so narrow blocks share lookups. The tables G_g, L_{p,g}, O_p are
/// then produced already bound to r_0 together with round 1's messages, and the remaining rounds
/// run batched (one fold + message pass per round). Per-point claims come from the input claims.
pub fn prove_broadcast<P: ProverTr>(tr: &mut P, c: &Circuit, map: &ColumnMap, planes: &Planes, segs: &[Segment], claims: &[Claim]) -> Result<StageOut> {
    prove_broadcast_with(tr, c, map, planes, segs, claims, false)
}

/// [`prove_broadcast`] with committed sources compressed (`compress`, the M layers of the M extension).
pub fn prove_broadcast_with<P: ProverTr>(
    tr: &mut P,
    c: &Circuit,
    map: &ColumnMap,
    planes: &Planes,
    segs: &[Segment],
    claims: &[Claim],
    compress: bool,
) -> Result<StageOut> {
    prove_broadcast_on(tr, c, map, planes, &broadcast_blocks(c, segs), claims, compress)
}

/// [`prove_broadcast_with`] on explicit blocks: the circuit's blocks of a segment list ([`broadcast_blocks`]) and, in
/// Jolt, the virtual-defined columns that are no z blocks ([`acc_blocks`]). The RV64IMAC protocol's stages call it through
/// [`prove_broadcast_with`] with their segments' blocks, unchanged.
pub fn prove_broadcast_on<P: ProverTr>(
    tr: &mut P,
    c: &Circuit,
    map: &ColumnMap,
    planes: &Planes,
    blocks: &[Block],
    claims: &[Claim],
    compress: bool,
) -> Result<StageOut> {
    let _sp = crate::runtime::measure::span("dl.broadcast");
    tr.grind(0);
    let gamma = tr.challenges(claims.len());
    let rr = broadcast_rounds(tr, planes, blocks, claims, &gamma)?;
    let _sp3 = crate::runtime::measure::span("dl.broadcast.send");
    // Send the source columns at r'.
    let cols = source_columns(blocks, c, map, compress);
    let vals = crate::subprotocols::spartan::kernels::columns_at(planes, &cols, &rr);
    tr.send(&vals);
    let grinds = kappa_grinds(map, &cols, compress, &[]);
    let kappas = draw_kappas(tr, grinds);
    let out = finish_claims(&kappas, map, &cols, &vals, &rr, compress);
    Ok(StageOut { claims: out })
}

/// The broadcast blocks of `segs`.
pub fn broadcast_blocks(c: &Circuit, segs: &[Segment]) -> Vec<Block> {
    segs.iter()
        .map(|&s| match layer(c, s) {
            Layer::Broadcast(b) => b,
            Layer::Bitwise(_) => panic!("bitwise block in a broadcast stage"),
        })
        .collect()
}

/// The source columns a broadcast stage on `segs` sends at its end point (compress off): the
/// columns a companion of the stage need not send again (R3).
pub fn broadcast_source_columns(c: &Circuit, map: &ColumnMap, segs: &[Segment]) -> Vec<usize> {
    source_columns(&broadcast_blocks(c, segs), c, map, false)
}

/// The broadcast batch's tables (`width` values at 2^m positions after round 0) are stored after this many bound
/// challenges ([`crate::subprotocols::sumcheck::ProductBatch::produce_with_bound`]): 1 (2^(m-1) positions, half the
/// positions) unless they would then exceed [`DEEP_TABLE_BYTES`], one more per halving needed, at most [`DEEP_MAX`].
/// Each extra challenge costs one more pass over the planes; the proof bytes do not depend on it. Benchmarks can set it
/// with MAGNETAR_DL_BATCH_DEPTH (clamped to the valid range).
fn batch_depth(width: usize, m: usize) -> usize {
    let max = (m - 1).max(1);
    if let Some(d) = depth_override() {
        return d.clamp(1, max);
    }
    let mut d = 1;
    while d < DEEP_MAX.min(max) && (width << (m - d)) * 16 > DEEP_TABLE_BYTES {
        d += 1;
    }
    d
}

/// MAGNETAR_TWIST_TRACE (the batches' trace): the broadcast batch's depth and stored size on stderr.
fn batch_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNETAR_TWIST_TRACE").is_some())
}

/// The broadcast batch's stored tables beyond this size go one challenge deeper ([`batch_depth`]). Each extra depth is
/// one more streamed `rows` pass over the planes, so a larger limit spends memory to save prove time; the proof bytes
/// are the same at every depth.
const DEEP_TABLE_BYTES: usize = 8 << 30;
/// The deepest store of a broadcast batch ([`batch_depth`]).
const DEEP_MAX: usize = 4;

fn depth_override() -> Option<usize> {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("MAGNETAR_DL_BATCH_DEPTH").ok().and_then(|v| v.trim().parse().ok()))
}

/// Remove zero sources and fold an always-enabled source into the linear term.
/// A repeated mask is established from every chunk of this witness.
fn specialize(block: &Block, planes: &Planes) -> Block {
    let prune = |f: &Form| {
        f.iter()
            .copied()
            .filter(|&z| planes.repeated_mask(z) != Some(0))
            .collect::<Form>()
    };
    let mut linear: Vec<Form> = block.linear.iter().map(prune).collect();
    let mut terms = Vec::new();
    for (guard, source) in &block.terms {
        let mask = guard
            .iter()
            .try_fold(0, |m, &z| planes.repeated_mask(z).map(|v| m ^ v));
        if mask == Some(0) {
            continue;
        }
        let source: Vec<_> = source.iter().map(prune).collect();
        if source.iter().all(Vec::is_empty) {
            continue;
        }
        if mask == Some(u64::MAX) {
            for (f, s) in linear.iter_mut().zip(source) {
                *f = layer::xor_forms(f, &s);
            }
        } else {
            terms.push((prune(guard), source));
        }
    }
    Block {
        seg: block.seg,
        lw: block.lw,
        used: block.used,
        terms,
        linear,
    }
}

/// The n rounds of a broadcast stage for `claims` batched by `gamma`; returns the end point r'.
fn broadcast_rounds<P: ProverTr + ?Sized>(tr: &mut P, planes: &Planes, blocks: &[Block], claims: &[Claim], gamma: &[K]) -> Result<Vec<K>> {
    let (groups, claim0) = merge(claims, blocks, gamma)?;
    let n = groups[0].r.len();
    // Points: distinct cycle points of the merged groups (one eq factor each), with their claims.
    let mut points: Vec<Vec<K>> = Vec::new();
    let mut claim_p: Vec<K> = Vec::new();
    for g in &groups {
        match points.iter().position(|r| *r == g.r) {
            Some(p) => claim_p[p] += g.value,
            None => {
                points.push(g.r.clone());
                claim_p.push(g.value);
            }
        }
    }
    debug_assert_eq!(claim_p.iter().fold(zero(), |a, &x| a + x), claim0);
    let np = points.len();
    // Layout, guards and members (one per block with claims).
    let mut layout = Layout::default();
    let mut members: Vec<Member> = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        let b = specialize(block, planes);
        let gs: Vec<(usize, Vec<K>)> =
            groups.iter().filter(|g| g.block == bi).map(|g| (points.iter().position(|r| *r == g.r).unwrap(), g.weights[..b.used].to_vec())).collect();
        if gs.is_empty() {
            continue;
        }
        let terms = b
            .terms
            .iter()
            .map(|(gf, src)| {
                let guard = match layout.guards.iter().position(|f| f == gf) {
                    Some(i) => i,
                    None => {
                        layout.guards.push(gf.clone());
                        layout.guards.len() - 1
                    }
                };
                Term { slot: layout.place(src), guard }
            })
            .collect();
        let linear = b.linear.iter().any(|f| !f.is_empty()).then(|| layout.place(&b.linear));
        members.push(Member { terms, linear, used: b.used, groups: gs });
    }
    let t = planes.words * 64;
    debug_assert_eq!(t, 1 << n);
    // Padding-aware: the planes' constant tail chunks (a trace's halted padding); every pass reads
    // the other pairs and weighs the tail pair by its eq mass.
    let tail = planes.tail_chunks();
    // Tables: one per guard, one per (point, guard used at the point), one per point with a linear
    // part; one batch instance per point.
    if !planes.is_dense() && std::env::var_os("MAGNETAR_DL_LOGICAL").is_none() {
        layout.physical = physical::Reads::prepare(planes, &layout, &mut members);
    }
    let ng = layout.guard_count();
    let mut width = ng;
    let mut slot_l: Vec<Vec<Option<usize>>> = vec![vec![None; ng]; np];
    let mut slot_o: Vec<Option<usize>> = vec![None; np];
    // Sources (terms, then linear parts) with their output slots.
    let mut sources: Vec<Source> = Vec::new();
    for m in &members {
        let srcs = m.terms.iter().map(|tm| (tm.slot, Some(tm.guard))).chain(m.linear.map(|sl| (sl, None)));
        for (sl, guard) in srcs {
            let mut outs = Vec::new();
            for (p, w) in &m.groups {
                let s = match guard {
                    Some(g) => &mut slot_l[*p][g],
                    None => &mut slot_o[*p],
                };
                let s = *s.get_or_insert_with(|| {
                    width += 1;
                    width - 1
                });
                outs.push((s, &w[..]));
            }
            sources.push((sl, outs));
        }
    }
    if width == 0 {
        if claim_p.iter().any(|&claim| claim != zero()) {
            return Err(Error::Witness("nonzero claim on a zero broadcast"));
        }
        return Ok((0..n)
            .map(|_| prove_round(tr, &[zero(); 4], G_ROUND))
            .collect());
    }
    // Rounds 0 .. j: from a small-value grid over the low l cycle variables (one pass, [`grid_rounds`]), or round 0
    // from the guard-masked words. Either way every point's running claim and eq prefix after them.
    let (rs0, claim_after, pi_after): (Vec<K>, Vec<K>, Vec<K>) = match grid_depth(n, width) {
        Some(l) => {
            let _sp = crate::runtime::measure::span("dl.broadcast.grid");
            grid_rounds(tr, planes, &layout, &sources, &slot_l, &slot_o, width, &points, &claim_p, l, &tail)?
        }
        None => {
            let pc = crate::runtime::measure::span("dl.broadcast.r0");
            // Round 0: per point (q(0), q_inf) of v_p = sum_g G_g L_{p,g} + O_p, from guard-masked words.
            let r0_items: Vec<(usize, Vec<(usize, &[K])>)> = members.iter().map(|m| (m.used, m.groups.iter().map(|(p, w)| (*p, &w[..])).collect())).collect();
            let r0_packs = Pack::build(&r0_items, 1);
            let rests: Vec<&[K]> = points.iter().map(|r| &r[1..]).collect();
            let r0_fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
                let mut ch = Chunk::new(&layout);
                let mut mw = vec![(0u64, 0u64); members.len()];
                out.iter_mut().for_each(|o| *o = zero());
                for (k, row) in out.chunks_exact_mut(2 * np).enumerate() {
                    let u0 = 2 * (j0 + k);
                    ch.load(&layout, planes, u0 / 64);
                    let (i0, i1) = (u0 % 64, u0 % 64 + 1);
                    for (m, x) in members.iter().zip(mw.iter_mut()) {
                        let (mut m0, mut mi) = match m.linear {
                            Some(sl) => (ch.word(sl, i0), 0),
                            None => (0, 0),
                        };
                        for tm in &m.terms {
                            let (g0, g1) = (ch.guard(tm.guard, i0), ch.guard(tm.guard, i1));
                            let (w0, w1) = (ch.word(tm.slot, i0), ch.word(tm.slot, i1));
                            m0 ^= mask(g0) & w0;
                            mi ^= mask(g0 ^ g1) & (w0 ^ w1);
                        }
                        *x = (m0, mi);
                    }
                    for pk in &r0_packs {
                        let (v0, vi) = (pk.tables.sums(pk.word(|i| mw[i].0)), pk.tables.sums(pk.word(|i| mw[i].1)));
                        for (cc, &p) in pk.outs.iter().enumerate() {
                            row[2 * p] += v0[cc];
                            row[2 * p + 1] += vi[cc];
                        }
                    }
                }
            };
            // The tail pair's values (the tail's first two cycles).
            let tail0 = if tail.is_empty() {
                Vec::new()
            } else {
                let mut out = vec![zero(); 2 * np];
                r0_fill(32 * tail.start, &mut [], &mut out);
                out
            };
            let r0_tail = (!tail.is_empty()).then(|| crate::subprotocols::sumcheck::PassTail { pairs: 32 * tail.start..32 * tail.end, vals: &tail0 });
            let (q, _) = crate::subprotocols::sumcheck::eq_pass_tail(&rests, 2, t / 2, &mut [], 0, r0_tail, r0_fill);
            let polys: Vec<Vec<K>> = (0..np).map(|p| gruen_coeffs(claim_p[p], one(), points[p][0], q[2 * p], &[q[2 * p + 1]])).collect::<Result<_>>()?;
            let mut total = [zero(); 4];
            for s in &polys {
                for k in 0..4 {
                    total[k] += s[k];
                }
            }
            let r0 = prove_round(tr, &total, G_ROUND);
            drop(pc);
            let claims = polys.iter().map(|s| poly_eval(s, r0)).collect();
            (vec![r0], claims, points.iter().map(|r| eq1(r[0], r0)).collect())
        }
    };
    let r0 = rs0[0];
    let pr = crate::runtime::measure::span("dl.broadcast.rounds");
    // Tables bound at r0: L(r0) = W . S(u0) + r0 W . (S(u0) + S(u1)) = ((1 + r0) W) . S(u0) +
    // (r0 W) . S(u1), so one paired lookup per source gives the bound value without a product.
    let scaled = |f: K| -> Vec<Vec<Vec<K>>> { sources.iter().map(|(_, outs)| outs.iter().map(|(_, w)| w.iter().map(|&x| f * x).collect()).collect()).collect() };
    let (w_even, w_odd) = (scaled(one() + r0), scaled(r0));
    let items = |ws: &[Vec<Vec<K>>]| -> Vec<Pack> {
        let items: Vec<(usize, Vec<(usize, &[K])>)> =
            sources.iter().zip(ws).map(|((sl, outs), w)| (sl.used, outs.iter().zip(w).map(|((o, _), w)| (*o, &w[..])).collect())).collect();
        Pack::build(&items, 2)
    };
    let (packs_even, packs_odd) = (items(&w_even), items(&w_odd));
    let insts: Vec<crate::subprotocols::sumcheck::ProductInst> = (0..np)
        .map(|p| crate::subprotocols::sumcheck::ProductInst {
            tau: points[p].clone(),
            coef: one(),
            claim: claim_after[p],
            pi: pi_after[p],
            prods: (0..ng).filter_map(|g| slot_l[p][g].map(|s| (g, s))).collect(),
            lin: slot_o[p].into_iter().collect(),
        })
        .collect();
    let mut rr = rs0.clone();
    if n > 1 {
        let (r0_raw, one_r0) = (r0.to_raw(), (one() + r0).to_raw());
        let _prod = crate::runtime::measure::span("dl.broadcast.produce");
        // The rows of the positions p0 .. p0 + rows.len() / width (position p: cycles 2p, 2p + 1),
        // eight positions per pass of the column sums; bits[k] = the guard bits (a, a + b) of
        // position p0 + k, a and b the guards at its two cycles.
        let rows_at = |ch: &mut Chunk, p0: usize, rows: &mut [u128], bits: &mut [(u64, u64)]| {
            let mut words = vec![[[0u64; 8]; 2]; packs_even.len()];
            for (j, (rows, bits)) in rows.chunks_mut(8 * width).zip(bits.chunks_mut(8)).enumerate() {
                for (k, (row, bits)) in rows.chunks_exact_mut(width).zip(bits.iter_mut()).enumerate() {
                    let u0 = 2 * (p0 + 8 * j + k);
                    ch.load(&layout, planes, u0 / 64);
                    let (i0, i1) = (u0 % 64, u0 % 64 + 1);
                    let (mut am, mut dm) = (0u64, 0u64);
                    // G(r0) = a + r0 (a + b) for Boolean guards.
                    for (g, o) in row[..ng].iter_mut().enumerate() {
                        let (a, b) = (ch.guard(g, i0), ch.guard(g, i1));
                        am |= a << g;
                        dm |= (a ^ b) << g;
                        *o = match (a, b) {
                            (0, 0) => 0,
                            (1, 1) => 1,
                            (0, _) => r0_raw,
                            _ => one_r0,
                        };
                    }
                    row[ng..].iter_mut().for_each(|x| *x = 0);
                    *bits = (am, dm);
                    for (w, pe) in words.iter_mut().zip(&packs_even) {
                        w[0][k] = pe.word(|i| ch.word(sources[i].0, i0));
                        w[1][k] = pe.word(|i| ch.word(sources[i].0, i1));
                    }
                }
                let n = rows.len() / width;
                for ((w, pe), po) in words.iter_mut().zip(&packs_even).zip(&packs_odd) {
                    // Positions past the end read zero words.
                    w.iter_mut().for_each(|w| w[n..].fill(0));
                    if w[0] == [0; 8] && w[1] == [0; 8] {
                        continue;
                    }
                    let v = pe.tables.sums_pair8(&w[0], Some((&po.tables, &w[1])));
                    for (cc, &s) in pe.outs.iter().enumerate() {
                        for (row, x) in rows.chunks_exact_mut(width).zip(&v[cc]) {
                            row[s] ^= x.to_raw();
                        }
                    }
                }
            }
        };
        // With several guards per point, round 1 comes from the guard bits instead of products:
        // with G(r0) = a + r0 d at a position (d = a + b), for a pair of positions (P0, P1)
        //   q(0) = sum_{a(P0)} L(P0) + O(P0) + r0 sum_{d(P0)} L(P0),
        //   q_inf = sum_{a(P0)+a(P1)} D + r0 sum_{d(P0)+d(P1)} D,   D = L(P0) + L(P1),
        // four eq-weighted sums per point instead of two plus two products per guard.
        let products: usize = insts.iter().map(|i| i.prods.len()).sum();
        let rows = |p0: usize, rows: &mut [u128]| {
            let mut bits = vec![(0, 0); rows.len() / width];
            rows_at(&mut Chunk::new(&layout), p0, rows, &mut bits);
        };
        let terms: Vec<_> = insts.iter().map(|i| (i.prods.clone(), i.lin.clone())).collect();
        let fill = |p0: usize, rows: &mut [u128], out: &mut [K]| {
            let pairs = (rows.len() / (2 * width)).min(out.len() / (4 * np));
            let rows = &mut rows[..2 * width * pairs];
            let mut bits = vec![(0, 0); 2 * pairs];
            rows_at(&mut Chunk::new(&layout), p0, rows, &mut bits);
            for ((pair, o), b) in rows.chunks_exact(2 * width).zip(out.chunks_exact_mut(4 * np)).zip(bits.chunks_exact(2)) {
                let (v0, v1) = pair.split_at(width);
                let ((a0, d0), (a1, d1)) = (b[0], b[1]);
                let m = |bits: u64, g: usize| 0u128.wrapping_sub(((bits >> g) & 1) as u128);
                for (p, (prods, lin)) in terms.iter().enumerate() {
                    let (mut q0a, mut q0b, mut qia, mut qib) = (0u128, 0u128, 0u128, 0u128);
                    for &(g, s) in prods {
                        let (l0, dl) = (v0[s], v0[s] ^ v1[s]);
                        q0a ^= l0 & m(a0, g);
                        q0b ^= l0 & m(d0, g);
                        qia ^= dl & m(a0 ^ a1, g);
                        qib ^= dl & m(d0 ^ d1, g);
                    }
                    for &c in lin {
                        q0a ^= v0[c];
                    }
                    o[4 * p..4 * p + 4].copy_from_slice(&[K::from_raw(q0a), K::from_raw(q0b), K::from_raw(qia), K::from_raw(qib)]);
                }
            }
        };
        let finish = |q: &[K]| (q[0] + r0 * q[1], q[2] + r0 * q[3]);
        let bufs = (Vec::new(), Vec::new());
        use crate::subprotocols::sumcheck::ProductBatch;
        // The tables are stored only bound to round 1's challenge (half the positions): the rows
        // are filled twice instead of stored at 2^(n-1) positions, the largest table of the stage.
        // Positions are cycle pairs: 32 per tail chunk.
        // Large batches are stored deeper (G5 lane M1: DL-B's batch was the frontend's working-set peak, about 146 B per
        // cycle at n = 27): `batch_depth` challenges bound before the store, one more `rows` pass per extra one.
        let mut batch = if rs0.len() > 1 {
            // The grid drew r_1 .. r_{l-1}: store the tables bound to them in one pass.
            ProductBatch::produce_bound_after(width, n - 1, insts, 1, bufs, rows, &rs0[1..], 32 * tail.start..32 * tail.end)
        } else if n > 2 {
            let depth = batch_depth(width, n - 1);
            if batch_trace_on() {
                eprintln!("[dl-batch] width={width} m={} depth={depth} stored_mib={}", n - 1, (width << (n - 1 - depth)) * 16 >> 20);
            }
            let (b, rs) = if products > np {
                ProductBatch::produce_with_bound(width, n - 1, insts, 1, bufs, 4, fill, finish, rows, tr, G_ROUND, 32 * tail.start..32 * tail.end, depth)?
            } else {
                ProductBatch::produce_bound(width, n - 1, insts, 1, bufs, rows, tr, G_ROUND, 32 * tail.start..32 * tail.end, depth)?
            };
            rr.extend(rs);
            b
        } else if products > np {
            ProductBatch::produce_with(width, n - 1, insts, 1, bufs, 4, fill, finish)
        } else {
            ProductBatch::produce(width, n - 1, insts, 1, bufs, rows, 0..0)
        };
        drop(_prod);
        rr.extend(batch.prove_rounds(tr, G_ROUND)?);
    }
    drop(pr);
    Ok(rr)
}

/// The broadcast stage's final value at r' from the sent source values (the verifier's identity).
fn stage_final(blocks: &[Block], groups: &[Group], c: &Circuit, cols: &[usize], vals: &[K], rr: &[K]) -> K {
    let zeta = |z: usize| -> K {
        if z == c.const_z {
            one()
        } else {
            vals[cols.binary_search(&z).expect("sent column")]
        }
    };
    let form = |f: &Form| f.iter().fold(zero(), |a, &z| a + zeta(z));
    let mut expect = zero();
    for g in groups {
        let b = &blocks[g.block];
        let mut v = (0..b.used).fold(zero(), |a, k| a + g.weights[k] * form(&b.linear[k]));
        for (gd, src) in &b.terms {
            let l = (0..b.used).fold(zero(), |a, k| a + g.weights[k] * form(&src[k]));
            v += form(gd) * l;
        }
        expect += eq_eval(&g.r, rr) * v;
    }
    expect
}

/// One challenge vector per distinct block width, drawn after all source values.
fn draw_kappas<P: ProverTr>(tr: &mut P, grinds: Vec<(usize, u32)>) -> Vec<(usize, Vec<K>)> {
    grinds.into_iter().map(|(lw, bits)| {
        tr.grind(bits);
        (lw, tr.challenges(lw))
    }).collect()
}

fn read_kappas<V: VerifierTr>(tr: &mut V, grinds: Vec<(usize, u32)>) -> Result<Vec<(usize, Vec<K>)>> {
    grinds.into_iter().map(|(lw, bits)| {
        tr.check_grind(bits)?;
        Ok((lw, tr.challenges(lw)))
    }).collect()
}

fn finish_claims(kappas: &[(usize, Vec<K>)], map: &ColumnMap, cols: &[usize], vals: &[K], rr: &[K], compress: bool) -> Vec<Claim> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < cols.len() {
        let z = cols[i];
        match map.locate(z).expect("owner") {
            (poly, off, lw) if matches!(poly, Poly::Virtual(_)) || compress => {
                debug_assert_eq!(off, 0);
                let w = 1usize << lw;
                let (_, kap) = kappas.iter().find(|(width, _)| *width == lw).expect("kappa width");
                let e = eq_table(kap);
                let value = (0..w).fold(zero(), |a, k| a + e[k] * vals[i + k]);
                let mut point = kap.clone();
                point.extend_from_slice(rr);
                out.push(Claim { poly, point, value });
                i += w;
            }
            _ => {
                out.push(map.column_claim(z, rr, vals[i]));
                i += 1;
            }
        }
    }
    out
}

pub fn verify_broadcast<V: VerifierTr>(tr: &mut V, c: &Circuit, map: &ColumnMap, segs: &[Segment], claims: &[Claim]) -> Result<StageOut> {
    verify_broadcast_with(tr, c, map, segs, claims, false)
}

pub fn verify_broadcast_with<V: VerifierTr>(
    tr: &mut V,
    c: &Circuit,
    map: &ColumnMap,
    segs: &[Segment],
    claims: &[Claim],
    compress: bool,
) -> Result<StageOut> {
    verify_broadcast_on(tr, c, map, &broadcast_blocks(c, segs), claims, compress)
}

/// The verifier of [`prove_broadcast_on`].
pub fn verify_broadcast_on<V: VerifierTr>(
    tr: &mut V,
    c: &Circuit,
    map: &ColumnMap,
    blocks: &[Block],
    claims: &[Claim],
    compress: bool,
) -> Result<StageOut> {
    tr.check_grind(0)?;
    let gamma = tr.challenges(claims.len());
    let (groups, claim0) = merge(claims, blocks, &gamma)?;
    let n = groups[0].r.len();
    let (rr, fin) = verify_rounds(tr, claim0, n, 3, G_ROUND)?;
    let cols = source_columns(blocks, c, map, compress);
    let vals = tr.recv(cols.len())?;
    if fin != stage_final(blocks, &groups, c, &cols, &vals, &rr) {
        return Err(Error::Reject("definition layer final check"));
    }
    let grinds = kappa_grinds(map, &cols, compress, &[]);
    let kappas = read_kappas(tr, grinds)?;
    let out = finish_claims(&kappas, map, &cols, &vals, &rr, compress);
    Ok(StageOut { claims: out })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`batch_depth`]'s automatic choice at the [`DEEP_TABLE_BYTES`] threshold (without an environment override): a 5 GiB table (width 40 at 2^23 positions) is stored at depth 1, a 10 GiB one (width 80) one
    /// challenge deeper at 5 GiB, and the depth stops at [`DEEP_MAX`] (width 32 at m = 29: 16 GiB stored).
    #[test]
    fn enabled_broadcast_source_cancels_repeated_columns() {
        assert_eq!(layer::xor_forms(&[1, 1, 2], &[3, 2, 4, 4]), vec![3]);
    }

    #[test]
    fn batch_depth_follows_the_table_threshold() {
        if depth_override().is_some() {
            eprintln!("MAGNETAR_DL_BATCH_DEPTH set: skipping the automatic depth test");
            return;
        }
        assert_eq!(batch_depth(40, 24), 1);
        assert_eq!(batch_depth(80, 24), 2);
        assert_eq!(batch_depth(32, 29), DEEP_MAX);
    }
}
