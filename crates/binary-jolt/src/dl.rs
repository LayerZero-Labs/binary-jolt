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

use crate::circuit::{Circuit, Def};
use crate::columns::ColumnMap;
use crate::eq::{eq_eval, eq_table, ByteTables, MultiByteTables, MAX_COLS};
use crate::protocol::*;
use crate::simd::{Mul, Wide, V};
use crate::witness::Planes;
use rayon::prelude::*;
use std::collections::BTreeSet;

const G_ROUND: u32 = 2; // degree 3: loss 3

/// A set of z columns whose XOR is the form's value.
type Form = Vec<usize>;

fn xor_forms(a: &[usize], b: &[usize]) -> Form {
    let s: BTreeSet<usize> = a.iter().copied().collect();
    let t: BTreeSet<usize> = b.iter().copied().collect();
    s.symmetric_difference(&t).copied().collect()
}

/// A broadcast-type virtual-defined block.
#[derive(Clone, Debug)]
pub struct Block {
    pub seg: Segment,
    pub base: usize,
    pub lw: usize,
    pub used: usize,
    /// (guard, source form per k)
    pub terms: Vec<(Form, Vec<Form>)>,
    /// linear form per k
    pub linear: Vec<Form>,
}

/// Bitwise block: V_k = x_k y_k with x, y given as the z columns of two words.
#[derive(Clone, Debug)]
pub struct Bitwise {
    pub seg: Segment,
    pub base: usize,
    pub lw: usize,
    pub x: Vec<usize>,
    pub y: Vec<usize>,
    pub x_seg: Segment,
    pub y_seg: Segment,
}

pub enum Layer {
    Broadcast(Block),
    Bitwise(Bitwise),
}

/// Parse the definition layer of a virtual block from the circuit's definitions.
pub fn layer(c: &Circuit, seg: Segment) -> Layer {
    let blk = c
        .blocks
        .iter()
        .find(|b| crate::columns::virtual_segment(&b.name) == Some(seg))
        .unwrap_or_else(|| panic!("block for {seg:?}"));
    let lw = blk.size.trailing_zeros() as usize;
    let used = blk.columns.len();
    let def_of = |z: usize| -> &Def {
        c.defs
            .iter()
            .find(|d| match d {
                Def::Product { col, .. } | Def::Select { col, .. } => *col == z,
            })
            .unwrap_or_else(|| panic!("definition of z {z}"))
    };
    let defs: Vec<&Def> = (0..used).map(|k| def_of(blk.base + k)).collect();
    match defs[0] {
        Def::Product { .. } => {
            let parts: Vec<(Form, Form, Form)> = defs
                .iter()
                .map(|d| match d {
                    Def::Product { a, b, offset, .. } => (sorted(a), sorted(b), sorted(offset)),
                    _ => panic!("mixed definitions in {seg:?}"),
                })
                .collect();
            let a_same = parts.iter().all(|p| p.0 == parts[0].0);
            let b_same = parts.iter().all(|p| p.1 == parts[0].1);
            if a_same || b_same {
                let (guard, src): (Form, Vec<Form>) =
                    if a_same { (parts[0].0.clone(), parts.iter().map(|p| p.1.clone()).collect()) } else { (parts[0].1.clone(), parts.iter().map(|p| p.0.clone()).collect()) };
                Layer::Broadcast(Block { seg, base: blk.base, lw, used, terms: vec![(guard, src)], linear: parts.iter().map(|p| p.2.clone()).collect() })
            } else {
                // Bitwise product of two words: identify the words by the single columns.
                assert!(parts.iter().all(|p| p.0.len() == 1 && p.1.len() == 1 && p.2.is_empty()), "bitwise product of single columns");
                let x: Vec<usize> = parts.iter().map(|p| p.0[0]).collect();
                let y: Vec<usize> = parts.iter().map(|p| p.1[0]).collect();
                let map = ColumnMap::new(c);
                let seg_of = |z: usize| match map.locate(z) {
                    Some((Poly::Virtual(s), _, _)) => s,
                    other => panic!("bitwise source {other:?}"),
                };
                let (x_seg, y_seg) = (seg_of(x[0]), seg_of(y[0]));
                // The layer proves V(k, u) = x_seg(k, u) y_seg(k, u) over all 2^lw bits k, so every
                // product bit k must read bit k of both words, which are full blocks of width 2^lw.
                assert_eq!(used, 1 << lw, "bitwise block {seg:?} is full width");
                for k in 0..used {
                    assert_eq!(map.locate(x[k]), Some((Poly::Virtual(x_seg), k, lw)), "bitwise {seg:?} bit {k}: x column");
                    assert_eq!(map.locate(y[k]), Some((Poly::Virtual(y_seg), k, lw)), "bitwise {seg:?} bit {k}: y column");
                }
                Layer::Bitwise(Bitwise { seg, base: blk.base, lw, x_seg, y_seg, x, y })
            }
        }
        Def::Select { .. } => {
            let cases: Vec<Vec<(Form, Form)>> = defs
                .iter()
                .map(|d| match d {
                    Def::Select { cases, .. } => cases.iter().map(|(g, s)| (sorted(g), sorted(s))).collect(),
                    _ => panic!("mixed definitions in {seg:?}"),
                })
                .collect();
            let m = cases[0].len();
            let guards: Vec<Form> = (0..m).map(|j| cases[0][j].0.clone()).collect();
            assert!(cases.iter().all(|cs| cs.iter().map(|x| &x.0).eq(guards.iter())), "select guards broadcast");
            let gsum = guards.iter().fold(Vec::new(), |acc, g| xor_forms(&acc, g));
            if gsum == vec![c.const_z] {
                // sum_j g_j s_j = s_last + sum_{j<last} g_j (s_j + s_last)
                let last = m - 1;
                let terms = (0..last).map(|j| (guards[j].clone(), cases.iter().map(|cs| xor_forms(&cs[j].1, &cs[last].1)).collect())).collect();
                let linear = cases.iter().map(|cs| cs[last].1.clone()).collect();
                Layer::Broadcast(Block { seg, base: blk.base, lw, used, terms, linear })
            } else {
                let terms = (0..m).map(|j| (guards[j].clone(), cases.iter().map(|cs| cs[j].1.clone()).collect())).collect();
                Layer::Broadcast(Block { seg, base: blk.base, lw, used, terms, linear: vec![Vec::new(); used] })
            }
        }
    }
}

fn sorted(v: &[usize]) -> Form {
    let mut x = v.to_vec();
    x.sort_unstable();
    x
}

// ---------------------------------------------------------------------------------------------
// Per-cycle evaluation helpers
// ---------------------------------------------------------------------------------------------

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
        match map.locate(z) {
            Some((Poly::Virtual(_), off, lw)) => {
                let base = z - off;
                out.extend(base..base + (1 << lw));
            }
            Some((Poly::Committed(_), off, lw)) if compress => {
                let base = z - off;
                out.extend(base..base + (1 << lw));
            }
            Some(_) => {
                out.insert(z);
            }
            None => panic!("source column {z} without owner"),
        }
    }
    out.into_iter().collect()
}

/// The widths (log2) of the compressed source blocks in κ order (ascending z of their first
/// block); the last κ site opens a squeeze run with the next stage's γ (loss 1), so it grinds
/// ceil(log2(lw + 1)) bits, the others ceil(log2 lw) (fiat-shamir.md, rv64m.md M10 item 3).
fn kappa_grinds(map: &ColumnMap, cols: &[usize], compress: bool) -> Vec<(usize, u32)> {
    let mut widths: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < cols.len() {
        match map.locate(cols[i]).expect("owner") {
            (Poly::Virtual(_), _, lw) => {
                if !widths.contains(&lw) {
                    widths.push(lw);
                }
                i += 1 << lw;
            }
            (Poly::Committed(_), _, lw) if compress => {
                if !widths.contains(&lw) {
                    widths.push(lw);
                }
                i += 1 << lw;
            }
            _ => i += 1,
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
    plan: std::sync::OnceLock<Option<crate::witness::Plan>>,
}

impl Layout {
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
    /// The planes' chunk buffer (made on the first load).
    buf: Option<crate::witness::ChunkBuf>,
}

impl Chunk {
    fn new(layout: &Layout) -> Self {
        Chunk { index: usize::MAX, lanes: vec![[0; 64]; layout.lanes.len()], guards: vec![0; layout.guards.len()], buf: None }
    }

    /// Make chunk `w` current.
    #[inline]
    fn load(&mut self, layout: &Layout, planes: &Planes, w: usize) {
        if self.index != w {
            self.reload(layout, planes, w);
        }
    }

    #[inline(never)]
    fn reload(&mut self, layout: &Layout, planes: &Planes, w: usize) {
        self.index = w;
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
            crate::witness::transpose64(m);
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

/// 64 x 64 bit transpose (row i bit j -> row j bit i, as `witness::transpose64`) with constant
/// strides (test oracle of the NEON transpose the stage uses).
#[cfg(test)]
fn transpose64_unrolled(a: &mut [u64; 64]) {
    macro_rules! stage {
        ($j:expr, $m:expr) => {
            for k0 in (0..64).step_by(2 * $j) {
                for k in k0..k0 + $j {
                    let t = ((a[k] >> $j) ^ a[k + $j]) & $m;
                    a[k + $j] ^= t;
                    a[k] ^= t << $j;
                }
            }
        };
    }
    stage!(32, 0x0000_0000_FFFF_FFFFu64);
    stage!(16, 0x0000_FFFF_0000_FFFFu64);
    stage!(8, 0x00FF_00FF_00FF_00FFu64);
    stage!(4, 0x0F0F_0F0F_0F0F_0F0Fu64);
    stage!(2, 0x3333_3333_3333_3333u64);
    stage!(1, 0x5555_5555_5555_5555u64);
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
    tables: MultiByteTables,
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
                Pack { parts, outs, tables: MultiByteTables::new(&refs, nibbles) }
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
/// kind 1, the virtual-defined columns that are no z blocks ([`acc_blocks`]). The RV64IMAC protocol's stages call it through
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
    let _sp = crate::timing::span("dl.broadcast");
    let blocks = blocks.to_vec();
    tr.grind(0);
    let gamma = tr.challenges(claims.len());
    let rr = broadcast_rounds(tr, planes, &blocks, claims, &gamma)?;
    let _sp3 = crate::timing::span("dl.broadcast.send");
    // Send the source columns at r'.
    let cols = source_columns(&blocks, c, map, compress);
    let vals = crate::spartan2::columns_at(planes, &cols, &rr);
    tr.send(&vals);
    let grinds = kappa_grinds(map, &cols, compress);
    let out = finish_claims(tr_kappa_p(tr, &grinds), map, &cols, &vals, &rr, compress);
    Ok(StageOut { claims: out })
}

/// A broadcast layer split for a batch (README 5.9.1): its γ draw ([`broadcast_prefix`]), its rounds on any transcript
/// ([`broadcast_cycles`], a member of a shared batch), then its source values and κ draws ([`BroadcastRun::finish`]).
pub(crate) struct BroadcastRun<'a> {
    c: &'a Circuit,
    map: &'a ColumnMap,
    planes: &'a Planes,
    blocks: Vec<Block>,
    claims: Vec<Claim>,
    gamma: Vec<K>,
    claim0: K,
    n: usize,
    compress: bool,
}

/// The γ draw of the broadcast layer on `segs` (step 1 of 5.10.2), after a `gate`-bit grinding check: 0 for γ alone
/// (loss 1), more when γ heads a longer squeeze run (README 5.9.1: DL-M1's γ and the shared batching coefficients).
#[allow(clippy::too_many_arguments)]
pub(crate) fn broadcast_prefix<'a, P: ProverTr + ?Sized>(tr: &mut P, c: &'a Circuit, map: &'a ColumnMap, planes: &'a Planes, segs: &[Segment], claims: &[Claim], compress: bool, gate: u32) -> Result<BroadcastRun<'a>> {
    let blocks = broadcast_blocks(c, segs);
    tr.grind(gate);
    let gamma = tr.challenges(claims.len());
    let (groups, claim0) = merge(claims, &blocks, &gamma)?;
    let n = groups[0].r.len();
    Ok(BroadcastRun { c, map, planes, blocks, claims: claims.to_vec(), gamma, claim0, n, compress })
}

/// The rounds of the layer (n of its own variables) on `tr`; returns its end point.
pub(crate) fn broadcast_cycles<P: ProverTr + ?Sized>(tr: &mut P, run: &BroadcastRun) -> Result<Vec<K>> {
    broadcast_rounds(tr, run.planes, &run.blocks, &run.claims, &run.gamma)
}

impl BroadcastRun<'_> {
    pub(crate) fn claim(&self) -> K {
        self.claim0
    }

    pub(crate) fn vars(&self) -> usize {
        self.n
    }

    /// The source values at the end point `rr` (step 3), to send.
    pub(crate) fn values(&self, rr: &[K]) -> Vec<K> {
        crate::spartan2::columns_at(self.planes, &source_columns(&self.blocks, self.c, self.map, self.compress), rr)
    }

    /// The κ draws and output claims (steps 5 and 6) after `vals` were sent.
    pub(crate) fn finish<P: ProverTr>(&self, tr: &mut P, rr: &[K], vals: &[K]) -> StageOut {
        let cols = source_columns(&self.blocks, self.c, self.map, self.compress);
        let grinds = kappa_grinds(self.map, &cols, self.compress);
        StageOut { claims: finish_claims(tr_kappa_p(tr, &grinds), self.map, &cols, vals, rr, self.compress) }
    }
}

/// The verifier's broadcast layer split as [`BroadcastRun`].
pub(crate) struct BroadcastCheck<'a> {
    c: &'a Circuit,
    map: &'a ColumnMap,
    blocks: Vec<Block>,
    groups: Vec<Group>,
    claim0: K,
    n: usize,
    compress: bool,
}

/// The verifier of [`broadcast_prefix`].
pub(crate) fn verify_broadcast_prefix<'a, V: VerifierTr + ?Sized>(tr: &mut V, c: &'a Circuit, map: &'a ColumnMap, segs: &[Segment], claims: &[Claim], compress: bool, gate: u32) -> Result<BroadcastCheck<'a>> {
    let blocks = broadcast_blocks(c, segs);
    tr.check_grind(gate)?;
    let gamma = tr.challenges(claims.len());
    let (groups, claim0) = merge(claims, &blocks, &gamma)?;
    let n = groups[0].r.len();
    Ok(BroadcastCheck { c, map, blocks, groups, claim0, n, compress })
}

impl BroadcastCheck<'_> {
    pub(crate) fn claim(&self) -> K {
        self.claim0
    }

    pub(crate) fn vars(&self) -> usize {
        self.n
    }

    /// The number of source values the prover sends.
    pub(crate) fn values_len(&self) -> usize {
        source_columns(&self.blocks, self.c, self.map, self.compress).len()
    }

    /// The final value of the layer's sumcheck at `rr` with the sent source values (step 4).
    pub(crate) fn terminal(&self, rr: &[K], vals: &[K]) -> K {
        let cols = source_columns(&self.blocks, self.c, self.map, self.compress);
        stage_final(&self.blocks, &self.groups, self.c, &cols, vals, rr)
    }

    /// The κ draws and output claims (steps 5 and 6).
    pub(crate) fn finish<V: VerifierTr + ?Sized>(&self, tr: &mut V, rr: &[K], vals: &[K]) -> Result<StageOut> {
        let cols = source_columns(&self.blocks, self.c, self.map, self.compress);
        let grinds = kappa_grinds(self.map, &cols, self.compress);
        let mut out = Vec::new();
        let mut cache: Vec<(usize, Vec<K>)> = Vec::new();
        let mut i = 0;
        while i < cols.len() {
            let z = cols[i];
            match self.map.locate(z).expect("owner") {
                (poly, _off, lw) if matches!(poly, Poly::Virtual(_)) || self.compress => {
                    let w = 1usize << lw;
                    let kap = match cache.iter().find(|(x, _)| *x == lw) {
                        Some((_, k)) => k.clone(),
                        None => {
                            tr.check_grind(grinds.iter().find(|x| x.0 == lw).expect("kappa width").1)?;
                            let k = tr.challenges(lw);
                            cache.push((lw, k.clone()));
                            k
                        }
                    };
                    let e = eq_table(&kap);
                    let value = (0..w).fold(zero(), |a, k| a + e[k] * vals[i + k]);
                    let mut point = kap;
                    point.extend_from_slice(rr);
                    out.push(Claim { poly, point, value });
                    i += w;
                }
                _ => {
                    out.push(self.map.column_claim(z, rr, vals[i]));
                    i += 1;
                }
            }
        }
        Ok(StageOut { claims: out })
    }
}

/// kind 1 (specs/binary-jolt/jolt/J6-ram.md J6.3): DL-A's two virtual-defined columns that are **not** z
/// blocks, acc_ld = memory_access·rom.ld and acc_st = memory_access·rom.store, as width-1 broadcast blocks (guard
/// memory_access, source the ROM bit). Their sources are already DL-A's (memory_access is ramaddr's guard, rom0 a
/// source of the adder bits), so no source column and no κ site is added (J13.3). `base` is unused (no z block).
pub fn acc_blocks(c: &Circuit) -> Vec<Block> {
    let z = |name: &str| -> usize {
        let v = c.segments.get(name).unwrap_or_else(|| panic!("kind-1 circuit segment {name}"));
        assert_eq!(v.len(), 1, "{name} is one column");
        v[0]
    };
    let g = vec![z("c0.memory_access")];
    [(Segment::AccLd, "c0.rom.ld"), (Segment::AccSt, "c0.rom.store")]
        .into_iter()
        .map(|(seg, rom)| Block { seg, base: usize::MAX, lw: 0, used: 1, terms: vec![(g.clone(), vec![vec![z(rom)]])], linear: vec![Vec::new()] })
        .collect()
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
/// challenges ([`crate::sumcheck::ProductBatch::produce_with_bound_deep_live`]): 1 (2^(m-1) positions, half the
/// positions) unless they would then exceed [`DEEP_TABLE_BYTES`], one more per halving needed, at most [`DEEP_MAX`].
/// Each extra challenge costs one more pass over the planes; the proof bytes do not depend on it. Benchmarks can set it
/// with BINARY_JOLT_DL_BATCH_DEPTH (clamped to the valid range).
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

/// BINARY_JOLT_TWIST_TRACE (the batches' trace): the broadcast batch's depth and stored size on stderr.
fn batch_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_TWIST_TRACE").is_some())
}

/// The broadcast batch's stored tables beyond this size go one challenge deeper ([`batch_depth`]). Each extra depth is
/// one more streamed `rows` pass over the planes, so a larger limit spends memory to save prove time; the proof bytes
/// are the same at every depth.
const DEEP_TABLE_BYTES: usize = 8 << 30;
/// The deepest store of a broadcast batch ([`batch_depth`]).
const DEEP_MAX: usize = 4;

/// A test's batch depth for the broadcast stages run on its thread (`None`: [`batch_depth`]'s choice).
#[cfg(test)]
thread_local!(pub(crate) static DEPTH_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) });

/// BINARY_JOLT_DL_BATCH_DEPTH (benchmarks), or a test's [`DEPTH_OVERRIDE`].
fn depth_override() -> Option<usize> {
    #[cfg(test)]
    if let Some(d) = DEPTH_OVERRIDE.with(|c| c.get()) {
        return Some(d);
    }
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BINARY_JOLT_DL_BATCH_DEPTH").ok().and_then(|v| v.trim().parse().ok()))
}

/// A test's grid depth for the broadcast stages run on its thread (`Some(0)`: off; `None`: [`grid_depth`]'s choice).
#[cfg(test)]
thread_local!(pub(crate) static GRID_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) });

/// The grid pass's byte tables up to this size beat nibble tables (measured on the M4 at 2^22: the DL select stage's
/// 512 KiB of byte tables against 64 KiB of nibbles, 33 against 41 ms).
const GRID_BYTE_TABLES_MAX: usize = 1 << 20;

/// The deepest small-value grid of a broadcast stage (3^l moments per point; the guard patterns of a block are u32 keys).
const GRID_MAX: usize = 5;

/// The default grid depth: on the M4 at 2^24 the frontend's three broadcast stages take 400 ms at l = 3 against 514 ms
/// with round 0 from the guard-masked words and 432 ms at l = 4 (the select stage reads every case's word wherever its
/// guard is set in the block, so wider blocks read more).
const GRID_DEFAULT: usize = 3;

/// The low cycle variables whose rounds come from one small-value grid pass ([`grid_rounds`]), or `None` for round 0
/// from the guard-masked words. [`GRID_DEFAULT`], or BINARY_JOLT_DL_GRID=l (0: off; clamped to 2 ..= 5), or a test's
/// [`GRID_OVERRIDE`]. The tables are then stored after l - 1 more challenges, at least [`batch_depth`]'s. The proof
/// bytes are the same either way.
fn grid_depth(n: usize, width: usize) -> Option<usize> {
    static ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let env = || *ENV.get_or_init(|| std::env::var("BINARY_JOLT_DL_GRID").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(GRID_DEFAULT));
    #[cfg(test)]
    let l = GRID_OVERRIDE.with(|c| c.get()).unwrap_or_else(env);
    #[cfg(not(test))]
    let l = env();
    if l == 0 || n < 8 {
        return None;
    }
    let l = l.clamp(2, GRID_MAX).max((batch_depth(width, n - 1) + 1).min(GRID_MAX));
    (n > l + 1).then_some(l)
}

/// Guard pattern -> 2^l unreduced sums (open addressing; key 0 is empty, and a key's pattern is never 0).
struct PatternSums {
    width: usize,
    keys: Vec<u64>,
    slots: Vec<u32>,
    patterns: Vec<u64>,
    sums: Vec<Wide>,
}

impl PatternSums {
    fn new(width: usize) -> Self {
        PatternSums { width, keys: vec![0; 64], slots: vec![0; 64], patterns: Vec::new(), sums: Vec::new() }
    }

    #[inline]
    fn hash(p: u64, mask: usize) -> usize {
        (p.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & mask
    }

    #[inline]
    fn get(&mut self, p: u64) -> &mut [Wide] {
        let mask = self.keys.len() - 1;
        let mut i = Self::hash(p, mask);
        loop {
            if self.keys[i] == p {
                let s = self.slots[i] as usize * self.width;
                return &mut self.sums[s..s + self.width];
            }
            if self.keys[i] == 0 {
                if 2 * (self.patterns.len() + 1) > self.keys.len() {
                    self.grow();
                    return self.get(p);
                }
                self.keys[i] = p;
                self.slots[i] = self.patterns.len() as u32;
                self.patterns.push(p);
                self.sums.resize(self.sums.len() + self.width, Wide::zero());
                let s = self.sums.len() - self.width;
                return &mut self.sums[s..];
            }
            i = (i + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let size = 2 * self.keys.len();
        self.keys = vec![0; size];
        self.slots = vec![0; size];
        for (s, &p) in self.patterns.iter().enumerate() {
            let mut i = Self::hash(p, size - 1);
            while self.keys[i] != 0 {
                i = (i + 1) & (size - 1);
            }
            self.keys[i] = p;
            self.slots[i] = s as u32;
        }
    }
}

/// Nanosecond counters of the grid pass's parts (chunk loads, value lookups, weighted bucket sums, expansion), summed
/// over threads; on with BINARY_JOLT_GRID_PROF (profiling only, printed per pass).
mod grid_prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static NS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_GRID_PROF").is_some())
    }
    #[inline]
    pub fn t(on: bool) -> u64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        if on {
            START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
        } else {
            0
        }
    }
    pub fn add(on: bool, d: [u64; 4]) {
        if on {
            for (a, x) in NS.iter().zip(d) {
                a.fetch_add(x, Ordering::Relaxed);
            }
        }
    }
    pub fn dump() {
        if on() {
            let v: Vec<f64> = NS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / 1e6).collect();
            eprintln!("[grid-prof] thread-ms load={:.1} values={:.1} weigh={:.1} expand={:.1}", v[0], v[1], v[2], v[3]);
        }
    }
}

/// Small-value grid moments of a broadcast stage over the low l cycle variables: for every point p and grid point
/// w in {0,1,inf}^l (base 3, digit k for variable k, 2 = inf),
///   M_p(w) = sum_beta eq(r_p[l..], beta) [ sum_g G_g(w, beta) L_{p,g}(w, beta) + [w Boolean] O_p(w, beta) ],
/// beta indexing blocks of 2^l cycles. Over F2 the extension of a bit column to the grid is bit valued (the inf
/// value is a XOR), and L_{p,g}, O_p are F2-linear in the source bits, so L_{p,g}(w) is the XOR (field sum) of its
/// values at the cycles w covers. G_g on the whole grid is a function of the block's 2^l guard bits only: per task,
/// blocks are summed per (value slot, guard pattern) with their eq weight (2^l unreduced products per block and
/// slot), and the grid is expanded once per distinct pattern. O_p has no inf coordinate (it is linear), so it adds
/// to the Boolean points only. Padding-aware: the tasks inside the tail chunks are the tail row, whose blocks add
/// its value times their eq mass at each Boolean point and nothing elsewhere (a XOR of equal cycles is 0).
#[allow(clippy::too_many_arguments)]
fn grid_moments(
    planes: &Planes,
    layout: &Layout,
    sources: &[Source],
    slot_info: &[(usize, Option<usize>)],
    ng: usize,
    points: &[Vec<K>],
    grid: &crate::spartan2::Grid,
    tail: &std::ops::Range<usize>,
) -> Vec<K> {
    let (np, l, size) = (points.len(), grid.l, grid.points());
    let bw = 1usize << l;
    let n = points[0].len();
    let task = n.min(crate::spartan2::TASK_BITS);
    let lo: Vec<Vec<K>> = points.iter().map(|r| eq_table(&r[l..task])).collect();
    let hi: Vec<Vec<K>> = points.iter().map(|r| crate::eq::eq_table_par(&r[task..])).collect();
    let chunks = 1usize << (task - 6);
    let per_chunk = 64 >> l;
    let bmask = (1u64 << bw) - 1;
    let hole = crate::eq::hole_blocks(hi[0].len(), chunks, tail);
    let items: Vec<_> = sources.iter().map(|(sl, outs)| (sl.used, outs.clone())).collect();
    // Byte tables up to GRID_BYTE_TABLES_MAX: this loop reads one table set per source and cycle, and bytes (half
    // the lookups of nibbles) win there past `Pack::build`'s limit.
    let packs = Pack::build_with(&items, false);
    let packs = if packs.iter().map(|p| p.tables.bytes()).sum::<usize>() > GRID_BYTE_TABLES_MAX { Pack::build_with(&items, true) } else { packs };
    let nv = slot_info.len() - ng;
    // Each source's guard (all its output slots share it; None for a linear part).
    let source_guard: Vec<Option<usize>> = sources.iter().map(|(_, outs)| slot_info[outs[0].0].1).collect();
    // The value slots' values at the cycles of one block (slot-major, 2^l per slot). A source whose guard is 0 on
    // the whole block adds to no grid point (every grid value of its guard is a XOR of zeros), so it is not read.
    let block_values = |ch: &Chunk, u0: usize, vals: &mut [K]| {
        vals.iter_mut().for_each(|v| *v = zero());
        let live: u64 = source_guard.iter().enumerate().fold(0, |m, (i, g)| {
            let on = g.is_none_or(|g| (ch.guards[g] >> u0) & bmask != 0);
            m | (on as u64) << (i % 64)
        });
        let live = |i: usize| sources.len() > 64 || (live >> i) & 1 == 1;
        for b in 0..bw {
            for pk in &packs {
                let word = pk.word(|i| if live(i) { ch.word(sources[i].0, u0 + b) } else { 0 });
                if word == 0 {
                    continue;
                }
                let v = pk.tables.sums(word);
                for (cc, &s) in pk.outs.iter().enumerate() {
                    vals[(s - ng) * bw + b] += v[cc];
                }
            }
        }
    };
    let blocks: Vec<usize> = crate::eq::outside(hi[0].len(), &hole).collect();
    let mut moments = blocks
        .into_par_iter()
        .map(|h| {
            let mut ch = Chunk::new(layout);
            let mut vals = vec![zero(); nv * 64];
            let mut buckets = PatternSums::new(bw);
            let mut lin = vec![Wide::zero(); np * bw];
            let mut ws = vec![Mul::new(zero()); np];
            let prof = grid_prof::on();
            for c in 0..chunks {
                let t0 = grid_prof::t(prof);
                ch.load(layout, planes, h * chunks + c);
                let t1 = grid_prof::t(prof);
                for blk in 0..per_chunk {
                    block_values(&ch, blk << l, &mut vals[blk * nv * bw..(blk + 1) * nv * bw]);
                }
                let t2 = grid_prof::t(prof);
                for blk in 0..per_chunk {
                    let vals = &vals[blk * nv * bw..(blk + 1) * nv * bw];
                    for (w, lo) in ws.iter_mut().zip(&lo) {
                        *w = Mul::new(lo[c * per_chunk + blk]);
                    }
                    for (j, &(p, g)) in slot_info[ng..].iter().enumerate() {
                        let v = &vals[j * bw..(j + 1) * bw];
                        let sums = match g {
                            Some(g) => {
                                // Every grid value of G_g is a XOR of the block's guard bits.
                                let pattern = (ch.guards[g] >> (blk << l)) & bmask;
                                if pattern == 0 {
                                    continue;
                                }
                                buckets.get(((j as u64) << 32) | pattern)
                            }
                            None => &mut lin[p * bw..(p + 1) * bw],
                        };
                        for (s, &x) in sums.iter_mut().zip(v) {
                            if x != zero() {
                                s.madd(&ws[p], V::of(x));
                            }
                        }
                    }
                }
                let t3 = grid_prof::t(prof);
                grid_prof::add(prof, [t1 - t0, t2 - t1, t3 - t2, 0]);
            }
            let te = grid_prof::t(prof);
            // One grid expansion per distinct (slot, pattern), on reduced values.
            let mut acc = vec![V::zero(); np * size];
            let (mut pv, mut gb) = (vec![V::zero(); size], vec![0u8; size]);
            for (k, &key) in buckets.patterns.iter().enumerate() {
                let (j, pattern) = ((key >> 32) as usize, key & 0xFFFF_FFFF);
                let acc = &mut acc[slot_info[ng + j].0 * size..][..size];
                for (b, &i) in grid.binary.iter().enumerate() {
                    let x = buckets.sums[k * bw + b].reduced();
                    let bit = ((pattern >> b) & 1) as u8;
                    (pv[i], gb[i]) = (x, bit);
                    if bit == 1 {
                        acc[i] = acc[i].add(x);
                    }
                }
                for &(d, s0, s1) in &grid.steps {
                    let (x, bit) = (pv[s0].add(pv[s1]), gb[s0] ^ gb[s1]);
                    (pv[d], gb[d]) = (x, bit);
                    if bit == 1 {
                        acc[d] = acc[d].add(x);
                    }
                }
            }
            for p in 0..np {
                for (b, &i) in grid.binary.iter().enumerate() {
                    acc[p * size + i] = acc[p * size + i].add(lin[p * bw + b].reduced());
                }
            }
            grid_prof::add(prof, [0, 0, 0, grid_prof::t(prof) - te]);
            (0..np * size).map(|i| hi[i / size][h] * acc[i].get()).collect::<Vec<K>>()
        })
        .reduce(
            || vec![zero(); np * size],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    if !hole.is_empty() {
        // The tail row's value per point: sum_g G_g L_{p,g} + O_p at a tail cycle.
        let mut ch = Chunk::new(layout);
        ch.load(layout, planes, tail.end - 1);
        let mut vals = vec![zero(); nv * bw];
        block_values(&ch, 0, &mut vals);
        let mut value = vec![zero(); np];
        for (j, &(p, g)) in slot_info[ng..].iter().enumerate() {
            if g.is_none_or(|g| ch.guard(g, 0) == 1) {
                value[p] += vals[j * bw];
            }
        }
        for p in 0..np {
            let v = crate::eq::hole_mass(&hi[p], hole.clone()) * value[p];
            for &i in &grid.binary {
                moments[p * size + i] += v;
            }
        }
    }
    moments
}

/// (q(0), q_inf) of round `round` < l of one point from its grid moments: the bound variables k < round weigh the
/// digits (0, 1, inf) by (1 + r_k, r_k, r_k + r_k^2) (a product of two multilinear factors at r_k), the free ones
/// k > round by eq (1 + tau_k, tau_k, 0); the round's own digit 0 gives q(0) and inf gives q_inf.
fn grid_message(moments: &[K], l: usize, round: usize, rs: &[K], tau: &[K]) -> (K, K) {
    let (mut q0, mut qi) = (zero(), zero());
    let weights: Vec<[K; 3]> = (0..l)
        .map(|k| match k.cmp(&round) {
            std::cmp::Ordering::Less => [one() + rs[k], rs[k], rs[k] + rs[k] * rs[k]],
            std::cmp::Ordering::Greater => [one() + tau[k], tau[k], zero()],
            std::cmp::Ordering::Equal => [one(); 3],
        })
        .collect();
    for (at, &m) in moments.iter().enumerate() {
        if m == zero() {
            continue;
        }
        let (mut term, mut x, mut own) = (m, at, 0);
        for (k, w) in weights.iter().enumerate() {
            let d = x % 3;
            x /= 3;
            if k == round {
                own = d;
            } else {
                term *= w[d];
            }
        }
        match own {
            0 => q0 += term,
            2 => qi += term,
            _ => {}
        }
    }
    (q0, qi)
}

/// Rounds 0 .. l of a broadcast stage from one small-value grid pass ([`grid_moments`]): the same round polynomials
/// as round 0 from the guard-masked words followed by the batch's rounds (exact field arithmetic), so the same proof
/// bytes. Returns the l challenges and every point's claim and eq prefix after them.
#[allow(clippy::too_many_arguments)]
fn grid_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    planes: &Planes,
    layout: &Layout,
    sources: &[Source],
    slot_l: &[Vec<Option<usize>>],
    slot_o: &[Option<usize>],
    width: usize,
    points: &[Vec<K>],
    claim_p: &[K],
    l: usize,
    tail: &std::ops::Range<usize>,
) -> Result<(Vec<K>, Vec<K>, Vec<K>)> {
    let ng = slot_l[0].len();
    // Table slot -> (point, guard), None for a point's linear part.
    let mut slot_info = vec![(usize::MAX, None); width];
    for (p, gs) in slot_l.iter().enumerate() {
        for (g, s) in gs.iter().enumerate() {
            if let Some(s) = *s {
                slot_info[s] = (p, Some(g));
            }
        }
        if let Some(s) = slot_o[p] {
            slot_info[s] = (p, None);
        }
    }
    let grid = crate::spartan2::Grid::new(l);
    let size = grid.points();
    let moments = grid_moments(planes, layout, sources, &slot_info, ng, points, &grid, tail);
    grid_prof::dump();
    let (mut claims, mut pis) = (claim_p.to_vec(), vec![one(); points.len()]);
    let mut rs = Vec::with_capacity(l);
    for k in 0..l {
        let polys: Vec<Vec<K>> = points
            .iter()
            .enumerate()
            .map(|(p, r)| {
                let (q0, qi) = grid_message(&moments[p * size..(p + 1) * size], l, k, &rs, r);
                gruen_coeffs(claims[p], pis[p], r[k], q0, &[qi])
            })
            .collect::<Result<_>>()?;
        let mut total = [zero(); 4];
        for s in &polys {
            for (t, &c) in total.iter_mut().zip(s) {
                *t += c;
            }
        }
        let r = prove_round(tr, &total, G_ROUND);
        for (p, s) in polys.iter().enumerate() {
            claims[p] = poly_eval(s, r);
            pis[p] *= eq1(points[p][k], r);
        }
        rs.push(r);
    }
    Ok((rs, claims, pis))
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
    for (bi, b) in blocks.iter().enumerate() {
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
    let ng = layout.guards.len();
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
    // Rounds 0 .. j: from a small-value grid over the low l cycle variables (one pass, [`grid_rounds`]), or round 0
    // from the guard-masked words. Either way every point's running claim and eq prefix after them.
    let (rs0, claim_after, pi_after): (Vec<K>, Vec<K>, Vec<K>) = match grid_depth(n, width) {
        Some(l) => {
            let _sp = crate::timing::span("dl.broadcast.grid");
            grid_rounds(tr, planes, &layout, &sources, &slot_l, &slot_o, width, &points, &claim_p, l, &tail)?
        }
        None => {
            let pc = crate::timing::span("dl.broadcast.r0");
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
            let r0_tail = (!tail.is_empty()).then(|| crate::sumcheck::PassTail { pairs: 32 * tail.start..32 * tail.end, vals: &tail0 });
            let (q, _) = crate::sumcheck::eq_pass_tail(&rests, 2, t / 2, &mut [], 0, r0_tail, r0_fill);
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
    let pr = crate::timing::span("dl.broadcast.rounds");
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
    let insts: Vec<crate::sumcheck::ProductInst> = (0..np)
        .map(|p| crate::sumcheck::ProductInst {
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
        let _prod = crate::timing::span("dl.broadcast.produce");
        // The row of one position (cycles u0, u0 + 1 of the current chunk); returns the guard
        // bits (a, a + b) of the position, a and b the guards at u0 and u0 + 1.
        let row_at = |ch: &mut Chunk, u0: usize, row: &mut [u128]| -> (u64, u64) {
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
            for (pe, po) in packs_even.iter().zip(&packs_odd) {
                let w0 = pe.word(|i| ch.word(sources[i].0, i0));
                let w1 = pe.word(|i| ch.word(sources[i].0, i1));
                let v = pe.tables.sums_pair(w0, &po.tables, w1);
                for (cc, &s) in pe.outs.iter().enumerate() {
                    row[s] ^= v[cc].to_raw();
                }
            }
            (am, dm)
        };
        // With several guards per point, round 1 comes from the guard bits instead of products:
        // with G(r0) = a + r0 d at a position (d = a + b), for a pair of positions (P0, P1)
        //   q(0) = sum_{a(P0)} L(P0) + O(P0) + r0 sum_{d(P0)} L(P0),
        //   q_inf = sum_{a(P0)+a(P1)} D + r0 sum_{d(P0)+d(P1)} D,   D = L(P0) + L(P1),
        // four eq-weighted sums per point instead of two plus two products per guard.
        let products: usize = insts.iter().map(|i| i.prods.len()).sum();
        let rows = |p0: usize, rows: &mut [u128]| {
            let mut ch = Chunk::new(&layout);
            for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                row_at(&mut ch, 2 * (p0 + k), row);
            }
        };
        let terms: Vec<_> = insts.iter().map(|i| (i.prods.clone(), i.lin.clone())).collect();
        let fill = |p0: usize, rows: &mut [u128], out: &mut [K]| {
            let mut ch = Chunk::new(&layout);
            for (k, (pair, o)) in rows.chunks_exact_mut(2 * width).zip(out.chunks_exact_mut(4 * np)).enumerate() {
                let (v0, v1) = pair.split_at_mut(width);
                let (a0, d0) = row_at(&mut ch, 2 * (p0 + 2 * k), v0);
                let (a1, d1) = row_at(&mut ch, 2 * (p0 + 2 * k + 1), v1);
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
        use crate::sumcheck::ProductBatch;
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
                ProductBatch::produce_with_bound_deep_live(width, n - 1, insts, 1, bufs, 4, fill, finish, rows, tr, G_ROUND, 32 * tail.start..32 * tail.end, depth)?
            } else {
                ProductBatch::produce_bound_deep_live(width, n - 1, insts, 1, bufs, rows, tr, G_ROUND, 32 * tail.start..32 * tail.end, depth)?
            };
            rr.extend(rs);
            b
        } else if products > np {
            ProductBatch::produce_with(width, n - 1, insts, 1, bufs, 4, fill, finish)
        } else {
            ProductBatch::produce(width, n - 1, insts, 1, bufs, rows)
        };
        drop(_prod);
        rr.extend(batch.prove_rounds(tr, G_ROUND)?);
    }
    drop(pr);
    Ok(rr)
}

// ---------------------------------------------------------------------------------------------
// A broadcast stage with a companion sumcheck in lockstep (R3: the M Router's t phase in DL-B)
// ---------------------------------------------------------------------------------------------

/// The companion's transcript: its round messages go to the stage, which adds them to its own
/// (one batched round polynomial), and the stage's challenges come back. Grinding is the stage's:
/// a companion round may not ask for more bits than the stage's rounds grind (`G_ROUND`).
///
/// If the stage has stopped (an error in its rounds), the channel is closed: messages are dropped
/// and every challenge is zero, so the companion runs to its end without panicking; the stage's
/// error is the one returned.
pub struct ChannelTr {
    tx: std::sync::mpsc::Sender<Vec<K>>,
    rx: std::sync::mpsc::Receiver<K>,
    closed: bool,
}

impl ProverTr for ChannelTr {
    fn send(&mut self, v: &[K]) {
        if !self.closed && self.tx.send(v.to_vec()).is_err() {
            self.closed = true;
        }
    }
    fn challenge(&mut self) -> K {
        if !self.closed {
            if let Ok(r) = self.rx.recv() {
                return r;
            }
            self.closed = true;
        }
        zero()
    }
    fn grind(&mut self, bits: u32) {
        assert!(bits <= G_ROUND, "joint stage: the companion grinds {bits} bits, more than the stage's {G_ROUND}");
    }
}

/// The stage's transcript while the companion runs: each round message (compressed: c0, c2, c3)
/// gets the companion's coefficients added term by term (c1 follows from the batched claim on
/// both sides), and every challenge is passed back. The joint window draws one challenge per
/// round, never a vector.
///
/// If the companion has stopped (it returned an error, for example on a witness check), its
/// channel is closed: the stage's messages go out alone and the stage runs to its end, and the
/// companion's error is the one returned (no proof is produced).
struct JointTr<'a, P: ?Sized> {
    tr: &'a mut P,
    rx: std::sync::mpsc::Receiver<Vec<K>>,
    tx: std::sync::mpsc::Sender<K>,
    gone: bool,
}

impl<P: ProverTr + ?Sized> ProverTr for JointTr<'_, P> {
    fn send(&mut self, v: &[K]) {
        let mut w = v.to_vec();
        if !self.gone {
            match self.rx.recv() {
                Ok(m) => {
                    assert!(m.len() <= v.len(), "companion degree above the stage's");
                    for (a, b) in w.iter_mut().zip(m) {
                        *a += b;
                    }
                }
                Err(_) => self.gone = true,
            }
        }
        self.tr.send(&w);
    }
    fn challenge(&mut self) -> K {
        let r = self.tr.challenge();
        if !self.gone && self.tx.send(r).is_err() {
            self.gone = true;
        }
        r
    }
    fn challenges(&mut self, _n: usize) -> Vec<K> {
        // A vector draw would split into one-element draws here (and differ from the plain
        // transcript's `challenge_vector`), and reach the companion as round challenges.
        panic!("joint stage: the rounds draw one challenge per round, never a vector");
    }
    fn grind(&mut self, bits: u32) {
        self.tr.grind(bits)
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook (madv_routing T1): called by [`prove_broadcast_joint`] with the companion's γ, the
    /// end point, the extra columns and their values, after the values are computed and before
    /// they are sent; it may change the values.
    #[allow(clippy::type_complexity)]
    pub(crate) static JOINT_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(&[K], &[K], &[usize], &mut Vec<K>)>>> = const { std::cell::RefCell::new(None) };
}

/// κ sites of a joint stage: the stage's widths in its order (compress off), then the new widths
/// of the companion's `extra` columns (every extra block compressed whole), in ascending z; the
/// last site grinds ⌈log2(lw + 1)⌉ (its run holds the next γ), the others ⌈log2 lw⌉.
fn joint_kappa_grinds(map: &ColumnMap, cols: &[usize], extra: &[usize]) -> Vec<(usize, u32)> {
    let mut widths: Vec<usize> = kappa_grinds(map, cols, false).into_iter().map(|(lw, _)| lw).collect();
    let mut i = 0;
    while i < extra.len() {
        let (_, off, lw) = map.locate(extra[i]).expect("owner");
        debug_assert_eq!(off, 0, "extra columns are whole blocks");
        if !widths.contains(&lw) {
            widths.push(lw);
        }
        i += 1 << lw;
    }
    let last = widths.len().saturating_sub(1);
    widths.iter().enumerate().map(|(k, &lw)| (lw, grind_bits((lw.max(1) + (k == last) as usize) as u64))).collect()
}

/// Output of a joint stage (both sides): the stage's claims, the end point, the stage's sent
/// columns and values, the companion's extra values, every κ (width, κ) and the companion's γ.
///
/// On the verifier side `companion` is the companion's final claim, fin minus the stage's own final
/// value: **nothing has checked it yet**. It is sound only once the companion's own reduction proves
/// it (for the M Router: its weighted address claim, proved by `tree::verify_weighted`, R6), and
/// the stage's final identity is checked only through it.
#[must_use = "the companion's final claim must be proved (tree::verify_weighted for the M Router)"]
pub struct JointOut<R> {
    pub claims: Vec<Claim>,
    pub point: Vec<K>,
    pub cols: Vec<usize>,
    pub vals: Vec<K>,
    pub extra_vals: Vec<K>,
    pub kappas: Vec<(usize, Vec<K>)>,
    pub gamma: Vec<K>,
    /// Prover: the companion's result; verifier: the companion's final claim, fin − the stage's.
    pub companion: R,
}

impl<R> JointOut<R> {
    /// The κ of width 2^lw.
    pub fn kappa(&self, lw: usize) -> &[K] {
        &self.kappas.iter().find(|(w, _)| *w == lw).expect("kappa width").1
    }
}

/// The stage's claims of a joint stage from its κ sites (drawn after both value messages).
fn joint_claims(kappas: &[(usize, Vec<K>)], map: &ColumnMap, cols: &[usize], vals: &[K], rr: &[K]) -> Vec<Claim> {
    finish_claims(|lw| kappas.iter().find(|(w, _)| *w == lw).expect("kappa width").1.clone(), map, cols, vals, rr, false)
}

/// [`prove_broadcast`] (compress off) with a companion sumcheck over the same n variables in
/// lockstep (R3). One γ site draws the stage's coefficients, then `extra_gamma` for the companion;
/// `companion(γ, tr)` runs its n rounds (degree ≤ 3) on `tr` in its own thread; every round
/// message is the sum of both. At the end point the prover sends the stage's source values, then
/// the `extra` columns (the companion's sources the stage does not send, whole blocks ascending),
/// then the κ sites of [`joint_kappa_grinds`] follow.
///
/// Errors: the stage's own error first, then the companion's (for example a witness check that
/// fails before its first round); a companion panic is reported as such. Threads: the calling
/// thread blocks on the companion's channel and the companion on the stage's, so the companion runs
/// on the companion pool ([`crate::workers::companion`], from a scoped thread), never as a job of
/// the caller's pool, where a worker of the stage could take it and wait under it.
#[allow(clippy::too_many_arguments)]
pub fn prove_broadcast_joint<P, R, F>(tr: &mut P, c: &Circuit, map: &ColumnMap, planes: &Planes, segs: &[Segment], claims: &[Claim], extra: &[usize], extra_gamma: usize, companion: F) -> Result<JointOut<R>>
where
    P: ProverTr,
    R: Send,
    F: FnOnce(&[K], &mut ChannelTr) -> Result<R> + Send,
{
    let _sp = crate::timing::span("dl.broadcast");
    let blocks = broadcast_blocks(c, segs);
    tr.grind(0);
    let all = tr.challenges(claims.len() + extra_gamma);
    let (gamma, gamma_c) = all.split_at(claims.len());
    let (rr, result) = std::thread::scope(|s| -> Result<(Vec<K>, R)> {
        let (to_stage, from_comp) = std::sync::mpsc::channel();
        let (to_comp, from_stage) = std::sync::mpsc::channel();
        // The companion takes the stage's padding-aware switch (tests set it per thread).
        let dense = crate::witness::dense_passes();
        let comp = s.spawn(move || crate::workers::install_companion(move || crate::witness::inherit_dense_passes(dense, || companion(gamma_c, &mut ChannelTr { tx: to_stage, rx: from_stage, closed: false }))));
        let rr = {
            let mut jt = JointTr { tr: &mut *tr, rx: from_comp, tx: to_comp, gone: false };
            broadcast_rounds(&mut jt, planes, &blocks, claims, gamma)
        };
        let joined = comp.join();
        // The stage's error first (the companion then ran on a closed channel), then the
        // companion's own result.
        let rr = rr?;
        let result = joined.map_err(|_| Error::Witness("joint stage: companion panicked"))??;
        Ok((rr, result))
    })?;
    let _sp3 = crate::timing::span("dl.broadcast.send");
    let cols = source_columns(&blocks, c, map, false);
    // Both column sets at r in one walk over the planes.
    let mut both = crate::spartan2::columns_at_many(planes, &[(&cols, &rr), (extra, &rr)]);
    #[allow(unused_mut)]
    let mut extra_vals = both.pop().expect("extra columns");
    let vals = both.pop().expect("source columns");
    tr.send(&vals);
    #[cfg(test)]
    JOINT_HOOK.with(|h| {
        if let Some(f) = h.borrow_mut().as_mut() {
            f(gamma_c, &rr, extra, &mut extra_vals)
        }
    });
    tr.send(&extra_vals);
    let mut kappas = Vec::new();
    for (lw, g) in joint_kappa_grinds(map, &cols, extra) {
        tr.grind(g);
        kappas.push((lw, tr.challenges(lw)));
    }
    let claims = joint_claims(&kappas, map, &cols, &vals, &rr);
    Ok(JointOut { claims, point: rr, cols, vals, extra_vals, kappas, gamma: gamma_c.to_vec(), companion: result })
}

/// Verify [`prove_broadcast_joint`]: `companion_claim(γ)` is the companion's claim; the joint
/// rounds check the sum, and the companion's final claim is fin minus the stage's final value
/// (`JointOut::companion`). That value is unchecked here: the caller must prove it (the M Router:
/// `tree::verify_weighted` on its weighted address claim), which is also the only check of the
/// stage's final identity (security delta, Lemma "DL-B with the M Router").
#[allow(clippy::too_many_arguments)]
pub fn verify_broadcast_joint<V: VerifierTr>(
    tr: &mut V,
    c: &Circuit,
    map: &ColumnMap,
    segs: &[Segment],
    claims: &[Claim],
    extra: &[usize],
    extra_gamma: usize,
    companion_claim: impl FnOnce(&[K]) -> Result<K>,
) -> Result<JointOut<K>> {
    let blocks = broadcast_blocks(c, segs);
    tr.check_grind(0)?;
    let all = tr.challenges(claims.len() + extra_gamma);
    let (gamma, gamma_c) = all.split_at(claims.len());
    let (groups, claim0) = merge(claims, &blocks, gamma)?;
    let n = groups[0].r.len();
    let claim_c = companion_claim(gamma_c)?;
    let (rr, fin) = verify_rounds(tr, claim0 + claim_c, n, 3, G_ROUND)?;
    let cols = source_columns(&blocks, c, map, false);
    let vals = tr.recv(cols.len())?;
    let extra_vals = tr.recv(extra.len())?;
    let e_c = fin + stage_final(&blocks, &groups, c, &cols, &vals, &rr);
    let mut kappas = Vec::new();
    for (lw, g) in joint_kappa_grinds(map, &cols, extra) {
        tr.check_grind(g)?;
        kappas.push((lw, tr.challenges(lw)));
    }
    let claims = joint_claims(&kappas, map, &cols, &vals, &rr);
    Ok(JointOut { claims, point: rr, cols, vals, extra_vals, kappas, gamma: gamma_c.to_vec(), companion: e_c })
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


/// The prover's kappa site for one block width (after all source values are sent).
fn tr_kappa_p<'a, P: ProverTr>(tr: &'a mut P, grinds: &'a [(usize, u32)]) -> impl FnMut(usize) -> Vec<K> + 'a {
    move |lw| {
        let g = grinds.iter().find(|x| x.0 == lw).expect("kappa width").1;
        tr.grind(g);
        tr.challenges(lw)
    }
}

fn finish_claims(mut kappa_raw: impl FnMut(usize) -> Vec<K>, map: &ColumnMap, cols: &[usize], vals: &[K], rr: &[K], compress: bool) -> Vec<Claim> {
    // One kappa per distinct block width, shared by all virtual source blocks of that width.
    let mut cache: Vec<(usize, Vec<K>)> = Vec::new();
    let mut kappa = |lw: usize| -> Vec<K> {
        if let Some((_, k)) = cache.iter().find(|(w, _)| *w == lw) {
            return k.clone();
        }
        let k = kappa_raw(lw);
        cache.push((lw, k.clone()));
        k
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < cols.len() {
        let z = cols[i];
        match map.locate(z).expect("owner") {
            (poly, off, lw) if matches!(poly, Poly::Virtual(_)) || compress => {
                debug_assert_eq!(off, 0);
                let w = 1usize << lw;
                let kap = kappa(lw);
                let e = eq_table(&kap);
                let value = (0..w).fold(zero(), |a, k| a + e[k] * vals[i + k]);
                let mut point = kap;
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
    let blocks = blocks.to_vec();
    tr.check_grind(0)?;
    let gamma = tr.challenges(claims.len());
    let (groups, claim0) = merge(claims, &blocks, &gamma)?;
    let n = groups[0].r.len();
    let (rr, fin) = verify_rounds(tr, claim0, n, 3, G_ROUND)?;
    let cols = source_columns(&blocks, c, map, compress);
    let vals = tr.recv(cols.len())?;
    if fin != stage_final(&blocks, &groups, c, &cols, &vals, &rr) {
        return Err(Error::Reject("definition layer final check"));
    }
    let grinds = kappa_grinds(map, &cols, compress);
    let mut out = Vec::new();
    let mut cache: Vec<(usize, Vec<K>)> = Vec::new();
    let mut i = 0;
    while i < cols.len() {
        let z = cols[i];
        match map.locate(z).expect("owner") {
            (poly, _off, lw) if matches!(poly, Poly::Virtual(_)) || compress => {
                let w = 1usize << lw;
                let kap = match cache.iter().find(|(x, _)| *x == lw) {
                    Some((_, k)) => k.clone(),
                    None => {
                        tr.check_grind(grinds.iter().find(|x| x.0 == lw).expect("kappa width").1)?;
                        let k = tr.challenges(lw);
                        cache.push((lw, k.clone()));
                        k
                    }
                };
                let e = eq_table(&kap);
                let value = (0..w).fold(zero(), |a, k| a + e[k] * vals[i + k]);
                let mut point = kap;
                point.extend_from_slice(&rr);
                out.push(Claim { poly, point, value });
                i += w;
            }
            _ => {
                out.push(map.column_claim(z, &rr, vals[i]));
                i += 1;
            }
        }
    }
    Ok(StageOut { claims: out })
}

// ---------------------------------------------------------------------------------------------
// Bitwise layer (and = xa AND b): bit variables first, then cycles.
// ---------------------------------------------------------------------------------------------

/// Per-cycle 64-bit words of the given single columns (bit k = column k), of two column lists.
/// The x and y words (bit k = column k of the side) of the cycles outside the tail chunks `tail`
/// (the tail's entries are not written).
fn words_of(planes: &Planes, x: &[usize], y: &[usize], tail: &std::ops::Range<usize>) -> (Vec<u64>, Vec<u64>) {
    let t = planes.words * 64;
    let (mut xo, mut yo): (Vec<u64>, Vec<u64>) = (crate::pool::take(t), crate::pool::take(t));
    let (mut xi, mut yi) = (x.to_vec(), y.to_vec());
    // One reader for both sides: a chunk is read (or rebuilt) once.
    let rd = planes.reader(&mut [&mut xi, &mut yi]);
    xo.par_chunks_mut(64).zip(yo.par_chunks_mut(64)).enumerate().filter(|(w, _)| !tail.contains(w)).for_each_init(|| rd.buf(), |buf, (w, (xc, yc))| {
        let cw = rd.chunk(w, buf);
        for (idx, out) in [(&xi, xc), (&yi, yc)] {
            let mut m = [0u64; 64];
            for (k, &z) in idx.iter().enumerate() {
                m[k] = cw[z];
            }
            crate::witness::transpose64(&mut m);
            out.copy_from_slice(&m);
        }
    });
    (xo, yo)
}

/// The x and y words of cycle 64 w (chunk w's first cycle).
fn words_at(planes: &Planes, x: &[usize], y: &[usize], w: usize) -> [u64; 2] {
    let mut buf = planes.buf();
    let cw = planes.chunk_into(w, &mut buf);
    let word = |cols: &[usize]| cols.iter().enumerate().fold(0u64, |a, (k, &z)| a | (cw[z] & 1) << k);
    [word(x), word(y)]
}

/// Compact the even bits of a 64-bit word into the low 32 bits.
#[inline]
fn even_bits(mut x: u64) -> u64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
}

/// Subset sums of `w` over the bits of an index (table[m] = sum_{b in m} w[b]).
fn subset_sums(w: &[K]) -> Vec<K> {
    let mut t = vec![zero(); 1 << w.len()];
    for (b, &x) in w.iter().enumerate() {
        let step = 1usize << b;
        for m in 0..step {
            t[m + step] = t[m] + x;
        }
    }
    t
}

/// One bit round j of the bitwise layer, per cycle: with g = 2^j bits per position, positions
/// 2q and 2q+1 form the pair of the round variable and
///   q0 = sum_q eq_rest[q] X(2q) Y(2q),   q_inf = sum_q eq_rest[q] (X(2q) + X(2q+1)) (Y(2q) + Y(2q+1)),
/// X(p) = sum_{b<g} e[b] x_{gp+b} (e = eq over the bound bit variables). X(2q) + X(2q+1) is X of
/// the XOR of the two positions, so both parts use the same kernel on (x, y) and (x ^ x >> g, ...).
///
/// Every kernel reads 16-bit tables (2^16 entries, 1 MiB, L2-resident): half the lookups of byte
/// tables, which wins on the M4 although byte tables stay in L1.
enum BitRound {
    /// g = 1: q0 = sum eq_rest[q] x_{2q} y_{2q}, one weighted sum of the compacted AND.
    Bits(Vec<Tab16>),
    /// 2g <= 8: each position's (x field, y field) is one 2g-bit index; one lookup per 16 bits of
    /// the interleaved word gives sum eq_rest X Y for their pairs.
    Packed { tabs: Vec<Tab16>, mask: u64, g: u32 },
    /// g = 8: eq_rest[q] X(2q) Y(2q) from one table per q, indexed by the x and y bytes (no
    /// products).
    Bytes { tabs: Vec<Vec<K>> },
    /// g >= 16: X(2q) and eq_rest[q] Y(2q) per 16-bit chunk of a field (x[c], and y[q][c] scaled
    /// by eq_rest[q]), one product per pair.
    Product { x: Vec<Tab16>, y: Vec<Vec<Tab16>>, g: usize },
}

/// A table over 16-bit indices, t[m] = f (a[m & 0xff] + b[m >> 8]) for byte tables a, b: one
/// lookup in a 1 MiB table, or on x86-64 two in the scaled byte tables (8 KiB, L1 resident; the
/// big tables miss Zen 5's 1 MiB L2, the M4's shared L2 holds them).
struct Tab16 {
    #[cfg(not(target_arch = "x86_64"))]
    t: Vec<K>,
    #[cfg(target_arch = "x86_64")]
    ab: Box<[[K; 256]; 2]>,
}

impl Tab16 {
    /// t[m] = a[m & 0xff] + b[m >> 8] for m < 2^16, scaled by f.
    #[cfg(not(target_arch = "x86_64"))]
    fn new(a: &[K], b: &[K], f: K) -> Self {
        Tab16 { t: (0..1usize << 16).into_par_iter().map(|m| f * (a[m & 0xff] + b[m >> 8])).collect() }
    }

    #[cfg(target_arch = "x86_64")]
    fn new(a: &[K], b: &[K], f: K) -> Self {
        Tab16 { ab: Box::new([std::array::from_fn(|m| f * a[m]), std::array::from_fn(|m| f * b[m])]) }
    }

    #[inline(always)]
    fn at(&self, m: usize) -> V {
        #[cfg(not(target_arch = "x86_64"))]
        return V::at(&self.t, m);
        #[cfg(target_arch = "x86_64")]
        V::at(&self.ab[0], m & 0xff).add(V::at(&self.ab[1], m >> 8))
    }
}

/// The 16-bit tables of byte tables: t[c][m] = bytes[2c][m & 0xff] + bytes[2c + 1][m >> 8].
fn tables16(bytes: &ByteTables) -> Vec<Tab16> {
    let z = [zero(); 256];
    (0..bytes.tables.len().div_ceil(2)).map(|c| Tab16::new(&bytes.tables[2 * c], bytes.tables.get(2 * c + 1).unwrap_or(&z), one())).collect()
}

/// sum_c t[c][16-bit chunk c of w].
#[inline]
fn sum16(t: &[Tab16], w: u64) -> K {
    if w == 0 {
        return zero();
    }
    t.iter().enumerate().fold(V::zero(), |a, (c, tc)| a.add(tc.at(((w >> (16 * c)) & 0xffff) as usize))).get()
}

impl BitRound {
    fn new(j: usize, e: &[K], eq_rest: &[K]) -> Self {
        let g = 1usize << j;
        if g == 1 {
            return BitRound::Bits(tables16(&ByteTables::new(eq_rest)));
        }
        if 2 * g <= 8 {
            let fe = subset_sums(e);
            let per = 8 / (2 * g);
            let fm = (1usize << g) - 1;
            let tables = (0..8)
                .map(|k| {
                    let mut t = [zero(); 256];
                    for (byte, o) in t.iter_mut().enumerate() {
                        for s in 0..per {
                            let f = byte >> (2 * g * s);
                            *o += eq_rest[k * per + s] * fe[f & fm] * fe[(f >> g) & fm];
                        }
                    }
                    t
                })
                .collect();
            let mask = match g {
                2 => 0x3333_3333_3333_3333,
                _ => 0x0F0F_0F0F_0F0F_0F0F,
            };
            return BitRound::Packed { tabs: tables16(&ByteTables { tables }), mask, g: g as u32 };
        }
        let tx: Vec<Vec<K>> = (0..g / 8).map(|c| subset_sums(&e[8 * c..8 * c + 8])).collect();
        if g == 8 {
            let t = &tx[0];
            let tabs = (0..4).map(|q| (0..1usize << 16).into_par_iter().map(|m| eq_rest[q] * (t[m & 0xff] * t[m >> 8])).collect()).collect();
            return BitRound::Bytes { tabs };
        }
        let x: Vec<Tab16> = (0..g / 16).map(|c| Tab16::new(&tx[2 * c], &tx[2 * c + 1], one())).collect();
        let y = (0..32 / g).map(|q| (0..g / 16).map(|c| Tab16::new(&tx[2 * c], &tx[2 * c + 1], eq_rest[q])).collect()).collect();
        BitRound::Product { x, y, g }
    }

    /// (q0, q_inf) contributions of one cycle.
    #[inline]
    fn eval(&self, x: u64, y: u64) -> (K, K) {
        match self {
            BitRound::Bits(tabs) => (sum16(tabs, even_bits(x & y)), sum16(tabs, even_bits((x ^ (x >> 1)) & (y ^ (y >> 1))))),
            BitRound::Packed { tabs, mask, g } => {
                let w = |x: u64, y: u64| (x & mask) | ((y & mask) << g);
                (sum16(tabs, w(x, y)), sum16(tabs, w(x ^ (x >> g), y ^ (y >> g))))
            }
            BitRound::Bytes { tabs } => {
                let (xi, yi) = (x ^ (x >> 8), y ^ (y >> 8));
                let (mut s0, mut si) = (zero(), zero());
                for (q, t) in tabs.iter().enumerate() {
                    let at = |a: u64, b: u64| t[((a >> (16 * q)) & 0xff | ((b >> (16 * q)) & 0xff) << 8) as usize];
                    s0 += at(x, y);
                    si += at(xi, yi);
                }
                (s0, si)
            }
            BitRound::Product { x: tx, y: ty, g } => {
                // Lookups summed in vector registers, products added unreduced (one reduction each).
                let (xi, yi) = (x ^ (x >> g), y ^ (y >> g));
                let (mut s0, mut si) = (Wide::zero(), Wide::zero());
                for (q, tq) in ty.iter().enumerate() {
                    let sh = 2 * q * g;
                    let side = |w: u64, t: &[Tab16]| t.iter().enumerate().fold(V::zero(), |a, (c, tc)| a.add(tc.at(((w >> (sh + 16 * c)) & 0xffff) as usize)));
                    s0.madd2(side(x, tx), side(y, tq));
                    si.madd2(side(xi, tx), side(yi, tq));
                }
                (s0.get(), si.get())
            }
        }
    }
}

pub fn prove_bitwise<P: ProverTr>(tr: &mut P, c: &Circuit, planes: &Planes, seg: Segment, claim: &Claim) -> Result<StageOut> {
    let _sp = crate::timing::span("dl.bitwise");
    let b = bitwise_prefix(tr, c, planes, seg, claim)?;
    let (rr, vals) = bitwise_cycles(tr, &b)?;
    tr.send(&vals);
    Ok(b.out(&rr, vals))
}

/// The bitwise layer after its lw bit rounds: the words, the running claim and eq prefix, and the bound bit
/// challenges; its n cycle rounds ([`bitwise_cycles`]) are the rest of the sumcheck.
pub(crate) struct BitwiseRun {
    x_seg: Segment,
    y_seg: Segment,
    r: Vec<K>,
    xw: Vec<u64>,
    yw: Vec<u64>,
    tail: Option<[u64; 2]>,
    cycles: std::ops::Range<usize>,
    cl: K,
    pi: K,
    pre: Vec<K>,
}

impl BitwiseRun {
    /// The claims on x and y at (bit challenges ‖ cycle point `rr`) with the values `vals`.
    pub(crate) fn out(self, rr: &[K], vals: [K; 2]) -> StageOut {
        let mut p1 = self.pre.clone();
        p1.extend_from_slice(rr);
        crate::pool::give(self.xw);
        crate::pool::give(self.yw);
        StageOut { claims: vec![Claim { poly: Poly::Virtual(self.x_seg), point: p1.clone(), value: vals[0] }, Claim { poly: Poly::Virtual(self.y_seg), point: p1, value: vals[1] }] }
    }
}

/// The bit rounds of the bitwise layer (lw rounds, degree 3): the sumcheck of [`prove_bitwise`] up to its cycle rounds.
pub(crate) fn bitwise_prefix<P: ProverTr + ?Sized>(tr: &mut P, c: &Circuit, planes: &Planes, seg: Segment, claim: &Claim) -> Result<BitwiseRun> {
    let Layer::Bitwise(bw) = layer(c, seg) else { panic!("not bitwise") };
    let lw = bw.lw;
    assert_eq!(lw, 6, "bitwise layer over 64-bit words");
    if claim.poly != Poly::Virtual(seg) || claim.point.len() < lw {
        return Err(Error::Reject("bitwise claim shape"));
    }
    let (rho, r) = claim.point.split_at(lw);
    let n = r.len();
    // Padding-aware: the words of the cycles outside the planes' constant tail are built, the tail's
    // cycles read its one word pair (`word`), and every pass weighs the tail by its eq mass.
    let chunks = planes.tail_chunks();
    let (xw, yw) = words_of(planes, &bw.x, &bw.y, &chunks);
    let tail = (!chunks.is_empty()).then(|| words_at(planes, &bw.x, &bw.y, chunks.start));
    let cycles = 64 * chunks.start..64 * chunks.end;
    let word = |v: &[u64], side: usize, u: usize| if cycles.contains(&u) { tail.map_or(0, |t| t[side]) } else { v[u] };
    let mut cl = claim.value;
    let mut pi = one();
    let mut pre: Vec<K> = Vec::new();
    let spb = crate::timing::span("dl.bitwise.bits");
    for j in 0..lw {
        let round = BitRound::new(j, &eq_table(&pre), &eq_table(&rho[j + 1..]));
        let tv = tail.map_or(Vec::new(), |t| {
            let (a, b) = round.eval(t[0], t[1]);
            vec![a, b]
        });
        let pt = tail.map(|_| crate::sumcheck::PassTail { pairs: cycles.clone(), vals: &tv });
        let (q, _) = crate::sumcheck::eq_pass_tail(&[r], 2, 1 << n, &mut [], 0, pt, |u0, _, out| {
            for (k, o) in out.chunks_exact_mut(2).enumerate() {
                let (a, b) = round.eval(word(&xw, 0, u0 + k), word(&yw, 1, u0 + k));
                o[0] = a;
                o[1] = b;
            }
        });
        let s = gruen_coeffs(cl, pi, rho[j], q[0], &[q[1]])?;
        let ch = prove_round(tr, &s, G_ROUND);
        cl = poly_eval(&s, ch);
        pi *= eq1(rho[j], ch);
        pre.push(ch);
    }
    drop(spb);
    Ok(BitwiseRun { x_seg: bw.x_seg, y_seg: bw.y_seg, r: r.to_vec(), xw, yw, tail, cycles, cl, pi, pre })
}

/// The n cycle rounds of the bitwise layer on `tr` (degree 3), from [`bitwise_prefix`]; returns the cycle point and
/// the values of x and y there (not sent).
pub(crate) fn bitwise_cycles<P: ProverTr + ?Sized>(tr: &mut P, b: &BitwiseRun) -> Result<(Vec<K>, [K; 2])> {
    let (r, xw, yw, tail, cycles, cl, pi, pre) = (&b.r[..], &b.xw, &b.yw, b.tail, b.cycles.clone(), b.cl, b.pi, &b.pre);
    let n = r.len();
    let word = |v: &[u64], side: usize, u: usize| if cycles.contains(&u) { tail.map_or(0, |t| t[side]) } else { v[u] };
    let _spc = crate::timing::span("dl.bitwise.cyc");
    // Cycle rounds on x(rho'', u) y(rho'', u), with x(rho'', u) a weighted sum of the word's bits:
    // round 0 streamed from the words, then tables produced already bound to its challenge.
    let bt = tables16(&ByteTables::new(&eq_table(pre)));
    let tv = tail.map_or(Vec::new(), |t| vec![sum16(&bt, t[0]) * sum16(&bt, t[1]), zero()]);
    let pt = tail.map(|_| crate::sumcheck::PassTail { pairs: cycles.start / 2..cycles.end / 2, vals: &tv });
    let (q, _) = crate::sumcheck::eq_pass_tail(&[&r[1..]], 2, 1 << (n - 1), &mut [], 0, pt, |j0, _, out| {
        for (k, o) in out.chunks_exact_mut(2).enumerate() {
            let u = 2 * (j0 + k);
            let (x0, y0, x1, y1) = (word(xw, 0, u), word(yw, 1, u), word(xw, 0, u + 1), word(yw, 1, u + 1));
            let (xs, ys) = (sum16(&bt, x0), sum16(&bt, y0));
            let (xd, yd) = (sum16(&bt, x0 ^ x1), sum16(&bt, y0 ^ y1));
            o[0] = xs * ys;
            o[1] = xd * yd;
        }
    });
    let s = gruen_coeffs(cl, pi, r[0], q[0], &[q[1]])?;
    let r0 = prove_round(tr, &s, G_ROUND);
    let inst = crate::sumcheck::ProductInst { tau: r.to_vec(), coef: one(), claim: poly_eval(&s, r0), pi: pi * eq1(r[0], r0), prods: vec![(0, 1)], lin: vec![] };
    let rows = |p0: usize, rows: &mut [u128]| {
        for (k, row) in rows.chunks_exact_mut(2).enumerate() {
            let u = 2 * (p0 + k);
            for (side, (o, w)) in row.iter_mut().zip([xw, yw]).enumerate() {
                let (w0, w1) = (word(w, side, u), word(w, side, u + 1));
                *o = (sum16(&bt, w0) + r0 * sum16(&bt, w0 ^ w1)).to_raw();
            }
        }
    };
    let mut rr = vec![r0];
    // Positions are cycle pairs bound at r0 (32 per tail chunk); `produce_bound_live` gives `produce` +
    // `prove_rounds`' bytes (n - 1 >= 2) without the tail's positions.
    let mut batch = if n >= 3 {
        let (b, r1) = crate::sumcheck::ProductBatch::produce_bound_live(2, n - 1, vec![inst], 1, (Vec::new(), Vec::new()), rows, tr, G_ROUND, cycles.start / 2..cycles.end / 2)?;
        rr.push(r1);
        b
    } else {
        crate::sumcheck::ProductBatch::produce(2, n - 1, vec![inst], 1, (Vec::new(), Vec::new()), rows)
    };
    rr.extend(batch.prove_rounds(tr, G_ROUND)?);
    let f = batch.finals();
    Ok((rr, [f[0], f[1]]))
}

/// The verifier's bitwise layer after its lw bit rounds: the input point, the bit challenges and the running claim.
pub(crate) struct BitwiseCheck {
    x_seg: Segment,
    y_seg: Segment,
    point: Vec<K>,
    pre: Vec<K>,
    claim: K,
}

impl BitwiseCheck {
    pub(crate) fn claim(&self) -> K {
        self.claim
    }

    /// The final value of the bitwise sumcheck at cycle point `rr` with the sent values x, y.
    pub(crate) fn terminal(&self, rr: &[K], v: &[K]) -> K {
        let mut pt = self.pre.clone();
        pt.extend_from_slice(rr);
        eq_eval(&self.point, &pt) * v[0] * v[1]
    }

    pub(crate) fn out(&self, rr: &[K], v: [K; 2]) -> StageOut {
        let mut pt = self.pre.clone();
        pt.extend_from_slice(rr);
        StageOut { claims: vec![Claim { poly: Poly::Virtual(self.x_seg), point: pt.clone(), value: v[0] }, Claim { poly: Poly::Virtual(self.y_seg), point: pt, value: v[1] }] }
    }
}

/// The verifier's lw bit rounds of the bitwise layer ([`bitwise_prefix`]).
pub(crate) fn verify_bitwise_prefix<V: VerifierTr + ?Sized>(tr: &mut V, c: &Circuit, seg: Segment, claim: &Claim) -> Result<BitwiseCheck> {
    let Layer::Bitwise(bw) = layer(c, seg) else { panic!("not bitwise") };
    if claim.poly != Poly::Virtual(seg) || claim.point.len() < bw.lw {
        return Err(Error::Reject("bitwise claim shape"));
    }
    let (pre, cl) = verify_rounds(tr, claim.value, bw.lw, 3, G_ROUND)?;
    Ok(BitwiseCheck { x_seg: bw.x_seg, y_seg: bw.y_seg, point: claim.point.clone(), pre, claim: cl })
}

pub fn verify_bitwise<V: VerifierTr>(tr: &mut V, c: &Circuit, seg: Segment, claim: &Claim) -> Result<StageOut> {
    let Layer::Bitwise(bw) = layer(c, seg) else { panic!("not bitwise") };
    let lw = bw.lw;
    if claim.poly != Poly::Virtual(seg) || claim.point.len() < lw {
        return Err(Error::Reject("bitwise claim shape"));
    }
    let n = claim.point.len() - lw;
    let (pt, fin) = verify_rounds(tr, claim.value, lw + n, 3, G_ROUND)?;
    let v = tr.recv(2)?;
    if fin != eq_eval(&claim.point, &pt) * v[0] * v[1] {
        return Err(Error::Reject("bitwise layer final check"));
    }
    Ok(StageOut {
        claims: vec![Claim { poly: Poly::Virtual(bw.x_seg), point: pt.clone(), value: v[0] }, Claim { poly: Poly::Virtual(bw.y_seg), point: pt, value: v[1] }],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{fixture, Fixture};

    fn block_mle(f: &Fixture, seg: Segment, point: &[K]) -> K {
        let b = f.circuit.blocks.iter().find(|b| crate::columns::virtual_segment(&b.name) == Some(seg)).unwrap();
        let t = 1usize << f.n;
        let mut tab = vec![zero(); b.size * t];
        for u in 0..t {
            for j in 0..b.size {
                tab[j + b.size * u] = K::from_raw(f.bit(b.base + j, u) as u128);
            }
        }
        mle(&tab, point)
    }

    fn claim_true(f: &Fixture, map: &ColumnMap, c: &Claim) -> bool {
        match c.poly {
            Poly::Virtual(seg) => block_mle(f, seg, &c.point) == c.value,
            Poly::Committed(comp) => {
                let k = comp.log_width();
                let (bits, u) = c.point.split_at(k);
                // column claims only (Boolean bit point)
                let off = bits.iter().enumerate().fold(0usize, |a, (i, &x)| a | ((x == one()) as usize) << i);
                let z = (0..1024).find(|&z| map.of(z) == Some((comp, off))).unwrap();
                mle(&f.column_table(z), u) == c.value
            }
        }
    }

    #[test]
    fn unrolled_transpose_matches_witness_transpose() {
        let mut rng = TestRng(55);
        for _ in 0..20 {
            let mut a = [0u64; 64];
            a.iter_mut().for_each(|x| *x = rng.next_u64());
            let mut b = a;
            crate::witness::transpose64(&mut a);
            transpose64_unrolled(&mut b);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn layers_parse() {
        let c = Circuit::ram20();
        for s in [Segment::Xa, Segment::B, Segment::RamAddr, Segment::Ra1, Segment::Ra2, Segment::Wa, Segment::ModeGuard, Segment::StaticCause] {
            assert!(matches!(layer(&c, s), Layer::Broadcast(_)), "{s:?}");
        }
        assert!(matches!(layer(&c, Segment::And), Layer::Bitwise(_)));
    }

    #[test]
    #[should_panic(expected = "x column")]
    fn bitwise_parse_rejects_a_permuted_product() {
        // and[0] = xa[1] b[0]: not the bitwise product the layer proves.
        let mut c = Circuit::ram20();
        let base = c.blocks.iter().find(|b| b.name == "virtual.and").unwrap().base;
        let xa1 = c.segments["c0.xa"][1];
        for d in c.defs.iter_mut() {
            if let Def::Product { col, a, .. } = d {
                if *col == base {
                    *a = vec![xa1];
                }
            }
        }
        layer(&c, Segment::And);
    }

    #[test]
    fn broadcast_stage_roundtrip_and_outputs_true() {
        let f = fixture(9, 101);
        let mut rng = TestRng(101);
        let segs = [Segment::Xa, Segment::B, Segment::Ra1, Segment::Wa, Segment::RamAddr];
        // Two point claims per block at two cycle points, plus a column claim.
        let r1 = rng.ks(f.n);
        let r2 = rng.ks(f.n);
        let mut claims = Vec::new();
        for &s in &segs {
            let b = f.circuit.blocks.iter().find(|b| crate::columns::virtual_segment(&b.name) == Some(s)).unwrap();
            let lw = b.size.trailing_zeros() as usize;
            for r in [&r1, &r2] {
                let mut pt = rng.ks(lw);
                pt.extend_from_slice(r);
                claims.push(Claim { poly: Poly::Virtual(s), point: pt.clone(), value: block_mle(&f, s, &pt) });
            }
            let mut pt = bits_point(1, lw);
            pt.extend_from_slice(&r1);
            claims.push(Claim { poly: Poly::Virtual(s), point: pt.clone(), value: block_mle(&f, s, &pt) });
        }
        let mut p = jt::prover(b"dl");
        let po = prove_broadcast(&mut p, &f.circuit, &f.map, &f.planes, &segs, &claims).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"dl", &narg);
        let vo = verify_broadcast(&mut v, &f.circuit, &f.map, &segs, &claims).unwrap();
        v.finish().unwrap();
        assert_eq!(po.claims, vo.claims);
        for c in &vo.claims {
            assert!(claim_true(&f, &f.map, c), "false output claim {:?}", c.poly);
        }
        // Wrong input value is rejected.
        let mut bad = claims.clone();
        bad[3].value += one();
        let mut v = jt::verifier(b"dl", &narg);
        assert!(verify_broadcast(&mut v, &f.circuit, &f.map, &segs, &bad).is_err());
    }

    /// [`batch_depth`]'s automatic choice at the [`DEEP_TABLE_BYTES`] threshold (no override on this thread or in the
    /// environment): a 5 GiB table (width 40 at 2^23 positions) is stored at depth 1, a 10 GiB one (width 80) one
    /// challenge deeper at 5 GiB, and the depth stops at [`DEEP_MAX`] (width 32 at m = 29: 16 GiB stored).
    #[test]
    fn batch_depth_follows_the_table_threshold() {
        if depth_override().is_some() {
            eprintln!("BINARY_JOLT_DL_BATCH_DEPTH set: skipping the automatic depth test");
            return;
        }
        assert_eq!(batch_depth(40, 24), 1);
        assert_eq!(batch_depth(80, 24), 2);
        assert_eq!(batch_depth(32, 29), DEEP_MAX);
    }

    /// The broadcast batch stored deeper (G5 lane M1, [`batch_depth`]): DL-B's and DL-C's blocks with claims at two
    /// cycle points, proved with the batch stored after 1 .. 4 bound challenges, give the same proof bytes and output
    /// claims, and the verifier accepts them; the depth the sizes pick is 1 at this n.
    #[test]
    fn broadcast_batch_depth_keeps_the_bytes() {
        let f = fixture(10, 103);
        let mut rng = TestRng(103);
        let segs = [Segment::Xa, Segment::B, Segment::Ra1, Segment::Ra2, Segment::Wa];
        let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
        let mut claims = Vec::new();
        for &s in &segs {
            let b = f.circuit.blocks.iter().find(|b| crate::columns::virtual_segment(&b.name) == Some(s)).unwrap();
            let lw = b.size.trailing_zeros() as usize;
            for r in [&r1, &r2] {
                let mut pt = rng.ks(lw);
                pt.extend_from_slice(r);
                claims.push(Claim { poly: Poly::Virtual(s), point: pt.clone(), value: block_mle(&f, s, &pt) });
            }
        }
        assert_eq!(batch_depth(40, f.n - 1), 1, "small batches keep depth 1");
        let prove = |depth: Option<usize>| {
            DEPTH_OVERRIDE.with(|c| c.set(depth));
            let mut p = jt::prover(b"dl-depth");
            let po = prove_broadcast(&mut p, &f.circuit, &f.map, &f.planes, &segs, &claims).unwrap();
            DEPTH_OVERRIDE.with(|c| c.set(None));
            (p.narg().to_vec(), po.claims)
        };
        let (narg, out) = prove(None);
        let mut v = jt::verifier(b"dl-depth", &narg);
        assert_eq!(verify_broadcast(&mut v, &f.circuit, &f.map, &segs, &claims).unwrap().claims, out);
        v.finish().unwrap();
        for depth in 1..=4 {
            let (narg_d, out_d) = prove(Some(depth));
            assert!(narg_d == narg, "depth {depth}: the proof bytes moved");
            assert_eq!(out_d, out, "depth {depth}: output claims");
        }
    }

    /// Rounds 0 .. l from the small-value grid ([`grid_rounds`], the tables stored after l - 1 more challenges by
    /// `ProductBatch::produce_bound_after`): DL-B's and DL-C's blocks with claims at two cycle points give the same proof
    /// bytes and output claims as round 0 from the guard-masked words, for l = 2 .. 5, at sizes with and without halted
    /// padding and with deeper stores asked for; the verifier accepts them.
    #[test]
    fn broadcast_grid_keeps_the_bytes() {
        // The last case halts after about a quarter of its cycles: whole grid tasks lie in the tail.
        for (n, seed, short) in [(10, 103, false), (12, 7, false), (13, 11, false), (14, 5, true)] {
            let f = if short { crate::testkit::fixture_words(n, crate::testkit::random_program(seed, 1 << (n - 2))) } else { fixture(n, seed) };
            if short {
                let tail = f.planes.tail_chunks();
                assert!(!crate::eq::hole_blocks(1 << (n - crate::spartan2::TASK_BITS), 1 << (crate::spartan2::TASK_BITS - 6), &tail).is_empty(), "tail {tail:?} holds a whole task");
            }
            let mut rng = TestRng(seed);
            let segs = [Segment::Xa, Segment::B, Segment::Ra1, Segment::Ra2, Segment::Wa];
            let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
            let mut claims = Vec::new();
            for &s in &segs {
                let b = f.circuit.blocks.iter().find(|b| crate::columns::virtual_segment(&b.name) == Some(s)).unwrap();
                let lw = b.size.trailing_zeros() as usize;
                for r in [&r1, &r2] {
                    let mut pt = rng.ks(lw);
                    pt.extend_from_slice(r);
                    claims.push(Claim { poly: Poly::Virtual(s), point: pt.clone(), value: block_mle(&f, s, &pt) });
                }
            }
            let prove = |grid: usize, depth: Option<usize>| {
                GRID_OVERRIDE.with(|c| c.set(Some(grid)));
                DEPTH_OVERRIDE.with(|c| c.set(depth));
                let mut p = jt::prover(b"dl-grid");
                let po = prove_broadcast(&mut p, &f.circuit, &f.map, &f.planes, &segs, &claims).unwrap();
                GRID_OVERRIDE.with(|c| c.set(None));
                DEPTH_OVERRIDE.with(|c| c.set(None));
                (p.narg().to_vec(), po.claims)
            };
            let (narg, out) = prove(0, None);
            let tail = f.planes.tail_chunks();
            for l in 2..=GRID_MAX {
                for depth in [None, Some(3)] {
                    let (narg_g, out_g) = prove(l, depth);
                    assert!(narg_g == narg, "n {n} (tail chunks {tail:?}) grid l = {l}, depth {depth:?}: the proof bytes moved");
                    assert_eq!(out_g, out, "n {n} grid l = {l}: output claims");
                }
            }
            let (narg_g, _) = prove(4, None);
            let mut v = jt::verifier(b"dl-grid", &narg_g);
            assert_eq!(verify_broadcast(&mut v, &f.circuit, &f.map, &segs, &claims).unwrap().claims, out);
            v.finish().unwrap();
        }
    }

    /// The joint stage's companion runs on the companion pool ([`crate::workers::companion`]), and so does its rayon
    /// work, whether the stage runs on the test's thread, on a worker of the prover's pool, or on the only worker of a
    /// one-thread pool (refused before: the companion's rayon work shared the stage's pool). The companion follows the
    /// stage's rounds in lockstep and adds nothing to them; the proof bytes are the same in all three.
    #[test]
    fn the_joint_companion_runs_on_the_companion_pool() {
        let f = fixture(9, 104);
        let mut rng = TestRng(104);
        let segs = [Segment::Xa, Segment::B, Segment::Ra1, Segment::Wa];
        let (r1, r2) = (rng.ks(f.n), rng.ks(f.n));
        let mut claims = Vec::new();
        for &s in &segs {
            let b = f.circuit.blocks.iter().find(|b| crate::columns::virtual_segment(&b.name) == Some(s)).unwrap();
            let lw = b.size.trailing_zeros() as usize;
            for r in [&r1, &r2] {
                let mut pt = rng.ks(lw);
                pt.extend_from_slice(r);
                claims.push(Claim { poly: Poly::Virtual(s), point: pt.clone(), value: block_mle(&f, s, &pt) });
            }
        }
        let name = || std::thread::current().name().map(str::to_string).unwrap_or_default();
        // The companion's thread and its rayon workers, and the round challenges it was passed.
        let prove = || {
            let mut p = jt::prover(b"dl-joint-companion");
            let out = prove_broadcast_joint(&mut p, &f.circuit, &f.map, &f.planes, &segs, &claims, &[], 1, |_gamma, ch| {
                let mut names = vec![name()];
                names.extend((0..64).into_par_iter().map(|_| name()).collect::<Vec<_>>());
                let mut seen = Vec::new();
                while !ch.closed {
                    ch.send(&[]);
                    let r = ch.challenge();
                    if !ch.closed {
                        seen.push(r);
                    }
                }
                Ok((names, seen))
            })
            .unwrap();
            let (names, seen) = out.companion;
            assert_eq!(seen, out.point, "the companion follows the stage's rounds");
            (p.narg().to_vec(), names)
        };
        let one_thread = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let runs = [("the test's thread", prove()), ("the prover's pool", crate::workers::install("dl::tests", prove)), ("a one-thread pool", one_thread.install(prove))];
        for (caller, (narg, names)) in &runs {
            assert!(names.iter().all(|n| n.starts_with("binary-jolt-companion-")), "stage on {caller}: the companion ran on {names:?}");
            assert!(*narg == runs[0].1 .0, "stage on {caller}: the proof bytes moved");
        }
    }

    #[test]
    fn bit_rounds_match_the_definition() {
        let mut rng = TestRng(0xb17);
        for j in 0..6 {
            let g = 1usize << j;
            // Round 0 has no bound bit variable: e = eq over none = [1].
            let (e, eq_rest) = (if j == 0 { vec![one()] } else { rng.ks(g) }, rng.ks(32 / g));
            let round = BitRound::new(j, &e, &eq_rest);
            // X(p) = sum_{b < g} e[b] bit_{g p + b}(x); positions 2q, 2q + 1 pair up.
            let field = |w: u64, p: usize| (0..g).filter(|&b| (w >> (g * p + b)) & 1 == 1).fold(zero(), |a, b| a + e[b]);
            for _ in 0..20 {
                let (x, y) = (rng.next_u64(), rng.next_u64());
                let (mut q0, mut qi) = (zero(), zero());
                for (q, &w) in eq_rest.iter().enumerate() {
                    q0 += w * field(x, 2 * q) * field(y, 2 * q);
                    qi += w * (field(x, 2 * q) + field(x, 2 * q + 1)) * (field(y, 2 * q) + field(y, 2 * q + 1));
                }
                assert_eq!(round.eval(x, y), (q0, qi), "j={j}");
            }
        }
    }

    #[test]
    fn bitwise_roundtrip_and_outputs_true() {
        let f = fixture(9, 102);
        let mut rng = TestRng(102);
        let mut pt = rng.ks(6 + f.n);
        let c = Claim { poly: Poly::Virtual(Segment::And), point: pt.clone(), value: block_mle(&f, Segment::And, &pt) };
        let mut p = jt::prover(b"and");
        let po = prove_bitwise(&mut p, &f.circuit, &f.planes, Segment::And, &c).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"and", &narg);
        let vo = verify_bitwise(&mut v, &f.circuit, Segment::And, &c).unwrap();
        v.finish().unwrap();
        assert_eq!(po.claims, vo.claims);
        for cl in &vo.claims {
            assert!(claim_true(&f, &f.map, cl));
        }
        pt[0] += one();
        let bad = Claim { point: pt, ..c };
        let mut v = jt::verifier(b"and", &narg);
        assert!(verify_bitwise(&mut v, &f.circuit, Segment::And, &bad).is_err());
    }
}
