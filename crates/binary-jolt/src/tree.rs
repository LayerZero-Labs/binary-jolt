//! Product trees for bit-decomposed addresses (README 5.0).
//!
//! For bits a_0..a_{d-1} and rho in K^d, RA_rho(u) = prod_t eq(rho_t, a_t(u)), with leaves
//! f_t(u) = 1 + rho_t + a_t(u) (padded to D = 2^ceil(log2 d) with 1). Layer 0 holds the leaves
//! V_0(t, u); V_l(i, u) = V_{l-1}(2i, u) V_{l-1}(2i+1, u) with i in {0,1}^(log D - l).
//!
//! A claim V~_l(r_i, r_u) = c is reduced by a degree-3 sumcheck over (i, u) (i variables first,
//! (log D - l) + n rounds); the prover sends the children left/right at (r'_i, r'_u), the
//! verifier samples sigma and continues at (sigma || r'_i, r'_u). Layer 1 ends at (r_idx, rho'');
//! the prover sends a~_t(rho'') for t < d and the verifier checks the padded leaf sum. Trees with
//! equal (D, n) are batched per layer with independent coefficients; each keeps its own sigma.

use crate::columns::ColumnMap;
use crate::eq::{eq_eval, eq_table, eq_table_par};
use crate::protocol::*;
use crate::witness::Planes;
use rayon::prelude::*;

const G_ROUND: u32 = 2; // loss 3
/// σ_l and the next layer's γ are squeezed back to back with nothing absorbed between them, so
/// they form one oracle query of loss 2 (fiat-shamir.md, squeeze runs): 1 grinding bit. The last
/// layer's σ is followed by the leaf values; it keeps the same site for uniformity.
const G_SIGMA: u32 = 1; // σ loss 1; with the following γ, run loss 2

fn log_d(d: usize) -> usize {
    d.next_power_of_two().trailing_zeros() as usize
}

/// Output of a tree group: Mosaic claims on the address bits.
pub type TreeOut = Vec<Claim>;

/// The address of the cycles of the planes' tail chunks (their bits are uniform), from the tail's
/// first chunk read through `rd` (whose column indices are `bits`).
fn tail_address(rd: &crate::witness::Reader, tail: &std::ops::Range<usize>, bits: &[usize]) -> u32 {
    let cw = rd.chunk(tail.start, &mut rd.buf()).to_vec();
    bits.iter().enumerate().fold(0u32, |a, (k, &z)| a | ((cw[z] & 1) as u32) << k)
}

/// Per-cycle packed addresses of a tree (bit t of addr[u] = a_t(u)). Padding-aware: the tail
/// chunks of the planes ([`Planes::tail_chunks`]) get their one address without a read.
pub(crate) fn addresses(planes: &Planes, bits: &[usize]) -> Vec<u32> {
    assert!(bits.len() <= 32);
    let t = planes.words * 64;
    let mut out = crate::pool::take(t);
    let mut idx = bits.to_vec();
    let rd = planes.reader(&mut [&mut idx]);
    let tail = planes.tail_chunks();
    let ta = (!tail.is_empty()).then(|| tail_address(&rd, &tail, &idx));
    out.par_chunks_mut(64).enumerate().for_each_init(|| rd.buf(), |buf, (w, chunk)| {
        if let Some(a) = ta.filter(|_| tail.contains(&w)) {
            chunk.fill(a);
            return;
        }
        let mut m = [0u64; 64];
        let cw = rd.chunk(w, buf);
        for (mi, &z) in m.iter_mut().zip(&idx) {
            *mi = cw[z];
        }
        crate::witness::transpose64(&mut m);
        for (o, &x) in chunk.iter_mut().zip(&m) {
            *o = x as u32;
        }
    });
    out
}

/// [`addresses`] of several bit lists in one walk over the planes (one chunk read or rebuild for
/// all of them).
pub(crate) fn addresses_all(planes: &Planes, lists: &[&[usize]]) -> Vec<Vec<u32>> {
    let t = planes.words * 64;
    let mut idx: Vec<Vec<usize>> = lists.iter().map(|b| b.to_vec()).collect();
    assert!(idx.iter().all(|b| b.len() <= 32));
    let rd = planes.reader(&mut idx.iter_mut().collect::<Vec<_>>());
    let tail = planes.tail_chunks();
    let ta: Vec<u32> = if tail.is_empty() { Vec::new() } else { idx.iter().map(|b| tail_address(&rd, &tail, b)).collect() };
    let mut outs: Vec<Vec<u32>> = lists.iter().map(|_| crate::pool::storage(t)).collect();
    struct Out(*mut u32);
    // SAFETY (Send/Sync): every task writes only its own chunk's 64 entries of each output.
    unsafe impl Send for Out {}
    unsafe impl Sync for Out {}
    let ptrs: Vec<Out> = outs.iter_mut().map(|o| Out(o.as_mut_ptr())).collect();
    (0..planes.words).into_par_iter().for_each_init(
        || rd.buf(),
        |buf, w| {
            if tail.contains(&w) {
                for (&a, p) in ta.iter().zip(&ptrs) {
                    for u in 0..64 {
                        // SAFETY: as below.
                        unsafe { p.0.add(64 * w + u).write(a) };
                    }
                }
                return;
            }
            let cw = rd.chunk(w, buf);
            for (bits, p) in idx.iter().zip(&ptrs) {
                let mut m = [0u64; 64];
                for (mi, &z) in m.iter_mut().zip(bits) {
                    *mi = cw[z];
                }
                crate::witness::transpose64(&mut m);
                for (u, &x) in m.iter().enumerate() {
                    // SAFETY: entry 64 w + u < t of a buffer of t entries, written by this task only.
                    unsafe { p.0.add(64 * w + u).write(x as u32) };
                }
            }
        },
    );
    for o in &mut outs {
        // SAFETY: every chunk's 64 entries were written above.
        unsafe { o.set_len(t) };
    }
    outs
}

/// Gate values of layer `l` as tables: gate j covers leaves [j 2^l, (j+1) 2^l) and depends on
/// those 2^l address bits: table[j][m] = prod_k f_{j 2^l + k}(bit k of m).
fn gate_tables(rho: &[K], d: usize, l: usize, scale: Option<&[K]>) -> Vec<Vec<K>> {
    let dd = 1usize << log_d(d);
    let w = 1usize << l;
    let gates = dd >> l;
    (0..gates)
        .map(|j| {
            let mut tab = vec![one(); 1 << w];
            for k in 0..w {
                let t = j * w + k;
                let (f0, f1) = if t < d { (one() + rho[t], rho[t]) } else { (one(), one()) };
                let step = 1usize << k;
                for m in 0..(1usize << w) {
                    tab[m] *= if m & step == 0 { f0 } else { f1 };
                }
            }
            if let Some(s) = scale {
                for v in tab.iter_mut() {
                    *v *= s[j];
                }
            }
            tab
        })
        .collect()
}

/// One tree's state inside a layer.
struct TreeLayer {
    addr: Vec<u32>,
    /// Small alphabets: the address pairs of the cycle pairs (see [`Pairs`]).
    pairs: Option<Pairs>,
    rho: Vec<K>,
    d: usize,
    /// eq point (r_i || r_u) and running claim of this tree.
    point: Vec<K>,
    claim: K,
    pi: K,
}

/// The address pairs of a small-alphabet tree. Cycle pair j (cycles 2j and 2j + 1) has pair index
/// `TreeLayer::pair(j)`; pair p holds the address slots `slots(p)` of its two cycles and slot s
/// stands for address `addr_of(s)`. The pair histograms, the first u round and the u tables bound
/// to r0 are then sums and lookups over the pairs instead of passes over the cycles; every sum is
/// the same as over the raw addresses.
enum Pairs {
    /// At most 2^PAIR_HIST_BITS addresses: every pair of addresses, pair index a(2j) | a(2j+1) << d,
    /// and the slots are the addresses.
    All { d: usize },
    /// A wide alphabet with few distinct addresses and pairs (the program counters of a program of
    /// up to 2^NUMBERED_SLOT_BITS words): only the pairs that occur, numbered once per tree.
    Numbered {
        /// Pair index of every cycle pair.
        id: Vec<u32>,
        /// The slots of each pair, in increasing order of (slot0 + na slot1).
        slots: Vec<[u32; 2]>,
        /// The distinct addresses, ascending (slot s is addrs[s]).
        addrs: std::sync::Arc<Vec<u32>>,
    },
}

/// Numbered pairs: at most this many distinct addresses (slot pairs are bits of a 2^(2 bits) map).
const NUMBERED_SLOT_BITS: usize = 10;
/// Numbered pairs: addresses of at most this many bits (the distinct addresses are found with a
/// 2^d bitmap). 16 covers the RV64IMAC fetch index pc[0:16] (Shout's tree), so a program of up to
/// 2^NUMBERED_SLOT_BITS executed PCs keeps the pair path it had with BitZ's 14-bit pc[2:16]
/// instead of the radix-sorted groups of wide alphabets.
const NUMBERED_BITS: usize = 16;
/// Numbered pairs: at most this many distinct pairs. The per-layer pair tables (histogram, the
/// (L, R) values bound to r0 and their two scalings) then stay within 1 MiB, one core's L2.
const NUMBERED_PAIRS_MAX: usize = 1 << 14;

impl Pairs {
    /// The pairs of a tree with addresses `addr` (values below 2^d), if its alphabet is small.
    fn new(addr: &[u32], d: usize) -> Option<Self> {
        if d <= PAIR_HIST_BITS {
            Some(Pairs::All { d })
        } else {
            Self::numbered(addr, d)
        }
    }

    /// The pairs that occur, if `addr` (at most NUMBERED_BITS wide) has at most
    /// 2^NUMBERED_SLOT_BITS distinct addresses and NUMBERED_PAIRS_MAX distinct pairs.
    fn numbered(addr: &[u32], d: usize) -> Option<Self> {
        if d > NUMBERED_BITS || addr.len() < 2 {
            return None;
        }
        // Distinct addresses: a bitmap over 2^d.
        let seen = or_bitmaps(addr.par_chunks(1 << 14), 1 << d, |m, c| {
            for &a in c {
                m[a as usize / 64] |= 1 << (a % 64);
            }
        });
        if seen.iter().map(|w| w.count_ones() as usize).sum::<usize>() > 1 << NUMBERED_SLOT_BITS {
            return None;
        }
        let addrs: Vec<u32> = (0..1u32 << d).filter(|&a| seen[a as usize / 64] >> (a % 64) & 1 == 1).collect();
        let na = addrs.len();
        let mut slot = vec![0u32; 1 << d];
        for (s, &a) in addrs.iter().enumerate() {
            slot[a as usize] = s as u32;
        }
        let key = |p: &[u32]| slot[p[0] as usize] as usize + na * slot[p[1] as usize] as usize;
        // Distinct pairs: a bitmap over the na^2 slot pairs, ranked by prefix popcounts.
        let pseen = or_bitmaps(addr.par_chunks(1 << 15), na * na, |m, c| {
            for p in c.chunks_exact(2) {
                let k = key(p);
                m[k / 64] |= 1 << (k % 64);
            }
        });
        let mut rank = Vec::with_capacity(pseen.len());
        let mut np = 0u32;
        for &w in &pseen {
            rank.push(np);
            np += w.count_ones();
        }
        if np as usize > NUMBERED_PAIRS_MAX {
            return None;
        }
        let mut slots = Vec::with_capacity(np as usize);
        for (wi, &w) in pseen.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let k = 64 * wi + w.trailing_zeros() as usize;
                slots.push([(k % na) as u32, (k / na) as u32]);
                w &= w - 1;
            }
        }
        let id = crate::pool::collect(addr.len() / 2, |j| {
            let k = key(&addr[2 * j..2 * j + 2]);
            rank[k / 64] + (pseen[k / 64] & ((1u64 << (k % 64)) - 1)).count_ones()
        });
        Some(Pairs::Numbered { id, slots, addrs: std::sync::Arc::new(addrs) })
    }

    /// Number of pairs (pair indices are below it).
    fn count(&self) -> usize {
        match self {
            Pairs::All { d } => 1 << (2 * d),
            Pairs::Numbered { slots, .. } => slots.len(),
        }
    }

    /// Number of address slots.
    fn slot_count(&self) -> usize {
        match self {
            Pairs::All { d } => 1 << d,
            Pairs::Numbered { addrs, .. } => addrs.len(),
        }
    }

    /// The address slots of the two cycles of pair p.
    #[inline]
    fn slots(&self, p: usize) -> (usize, usize) {
        match self {
            Pairs::All { d } => (p & ((1 << d) - 1), p >> d),
            Pairs::Numbered { slots, .. } => (slots[p][0] as usize, slots[p][1] as usize),
        }
    }

    /// The address of slot s.
    fn addr_of(&self, s: usize) -> u32 {
        match self {
            Pairs::All { .. } => s as u32,
            Pairs::Numbered { addrs, .. } => addrs[s],
        }
    }
}

/// OR of the bitmaps (`bits` bits) that `mark` sets over each chunk.
fn or_bitmaps<'a, I, F>(chunks: I, bits: usize, mark: F) -> Vec<u64>
where
    I: IndexedParallelIterator<Item = &'a [u32]>,
    F: Fn(&mut [u64], &[u32]) + Sync + Send,
{
    let words = bits.div_ceil(64);
    chunks
        .with_min_len(8)
        .fold(
            || vec![0u64; words],
            |mut m, c| {
                mark(&mut m, c);
                m
            },
        )
        .reduce(|| vec![0u64; words], |a, b| a.iter().zip(&b).map(|(x, y)| x | y).collect())
}

impl TreeLayer {
    /// Pair index of cycle pair j (small alphabets).
    #[inline]
    fn pair(&self, j: usize) -> usize {
        match self.pairs.as_ref().expect("small alphabet") {
            Pairs::All { d } => (self.addr[2 * j] | self.addr[2 * j + 1] << d) as usize,
            Pairs::Numbered { id, .. } => id[j] as usize,
        }
    }

    /// Small alphabet: pair histograms and two streamed u rounds.
    fn small(&self) -> bool {
        self.pairs.is_some()
    }
}

/// The u-round tables of a layer as a `ProductBatch` (degree 3) from `fill`. On x86-64 (memory
/// bandwidth bound) with m >= 2 the first round runs here on the transcript, its challenge
/// appended to `r_pre`, and the tables are stored only bound to it (`produce_bound`: the fills
/// are lookups, cheaper than writing and rereading the full tables); elsewhere `produce`.
/// Padding-aware: the positions `tail` hold the planes' tail row (their tables are not stored, and
/// a tail always takes the bound path, which proves the same bytes).
#[allow(clippy::too_many_arguments)]
fn produce_rows<P: ProverTr, F>(tr: &mut P, r_pre: &mut Vec<K>, width: usize, m: usize, insts: Vec<crate::sumcheck::ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tail: std::ops::Range<usize>) -> Result<crate::sumcheck::ProductBatch>
where
    F: Fn(usize, &mut [u128]) + Sync,
{
    if m >= 2 && (cfg!(target_arch = "x86_64") || !tail.is_empty()) {
        let (b, r) = crate::sumcheck::ProductBatch::produce_bound_live(width, m, insts, round, bufs, fill, tr, G_ROUND, tail)?;
        r_pre.push(r);
        return Ok(b);
    }
    Ok(crate::sumcheck::ProductBatch::produce_live(width, m, insts, round, bufs, fill, tail))
}

/// Prove a batch of trees with equal D and n. Returns per-tree Mosaic claims on the bits.
pub fn prove<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<TreeOut> {
    prove_with(tr, planes, map, claims, None, None, Pairs::new)
}

/// A general row weight of a tree's root layer (R6): W(u) = Σ_k s_k eq(p_k, u) + c on u ∈ {0,1}^n,
/// `terms` = (p_k, s_k), all p_k of length n. Its multilinear extension is the same formula, which
/// the verifier evaluates at the root layer's end point.
#[derive(Clone, Debug, PartialEq)]
pub struct RootWeight {
    pub terms: Vec<(Vec<K>, K)>,
    pub constant: K,
}

impl RootWeight {
    /// W̃(r).
    pub fn eval(&self, r: &[K]) -> K {
        self.terms.iter().fold(self.constant, |a, (p, s)| a + *s * eq_eval(p, r))
    }

    /// γ W(u) for u < 2^n, each term as a split eq (its scale folded into the high factor).
    fn table(&self, n: usize, gamma: K) -> Vec<K> {
        let split = n / 2;
        let mask = (1usize << split) - 1;
        let parts: Vec<(Vec<K>, Vec<K>)> = self
            .terms
            .iter()
            .map(|(p, s)| {
                assert_eq!(p.len(), n, "root weight arity");
                let hi = eq_table(&p[split..]).into_iter().map(|h| gamma * *s * h).collect();
                (eq_table(&p[..split]), hi)
            })
            .collect();
        let c = gamma * self.constant;
        crate::pool::collect(1 << n, |u| parts.iter().fold(c, |a, (lo, hi)| a + lo[u & mask] * hi[u >> split]))
    }
}

/// An address claim whose root layer has a general row weight: Σ_u W(u) RA_rho(u) = value over
/// u ∈ {0,1}^n, RA_rho(u) = prod_t eq(rho_t, a_t(u)) (the M Router's address claim, R6).
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedAddrClaim {
    pub bits: Vec<usize>,
    pub rho: Vec<K>,
    pub weight: RootWeight,
    /// Cycle (row) variables.
    pub n: usize,
    pub value: K,
}

impl WeightedAddrClaim {
    /// The tree claim with a placeholder cycle point (the root layer uses `weight` instead).
    fn as_tree_claim(&self) -> EqAddrClaim {
        EqAddrClaim { bits: self.bits.clone(), rho: self.rho.clone(), point: vec![zero(); self.n], value: self.value }
    }
}

/// Prove one tree whose root claim has a general row weight (R6). The root layer is a degree-3
/// sumcheck of Σ_u γ W(u) V(0, u) V(1, u) over the n row variables; the layers below are as in
/// [`prove`].
pub fn prove_weighted<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claim: &WeightedAddrClaim) -> Result<TreeOut> {
    #[cfg(test)]
    if WEIGHT_HOOK.with(|h| h.borrow_mut().as_mut().is_some_and(|f| f(planes, claim))) {
        return Err(Error::Witness("test: stopped at the weighted tree"));
    }
    prove_with(tr, planes, map, &[claim.as_tree_claim()], None, Some(&claim.weight), Pairs::new)
}

#[cfg(test)]
thread_local! {
    /// Test hook (madv_routing T1): sees every weighted claim [`prove_weighted`] is asked to prove
    /// (with the planes of its bits); returning true stops the prover with an error.
    #[allow(clippy::type_complexity)]
    pub(crate) static WEIGHT_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(&Planes, &WeightedAddrClaim) -> bool>>> = const { std::cell::RefCell::new(None) };
}

/// Σ_u W(u) RA_rho(u) of a weighted claim on the given planes (test oracle).
#[cfg(test)]
pub(crate) fn weighted_value(planes: &Planes, c: &WeightedAddrClaim) -> K {
    let ra = RaTables::new(&c.rho);
    let w = c.weight.table(c.n, one());
    addresses(planes, &c.bits).iter().zip(&w).fold(zero(), |a, (&x, &wu)| a + wu * ra.at(x))
}

/// Verify [`prove_weighted`].
pub fn verify_weighted<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claim: &WeightedAddrClaim) -> Result<TreeOut> {
    if claim.weight.terms.iter().any(|(p, _)| p.len() != claim.n) {
        return Err(Error::Reject("product tree root weight arity"));
    }
    verify_with(tr, map, &[claim.as_tree_claim()], Some(&claim.weight))
}

/// [`prove`] with the trees' per-cycle addresses already gathered by the caller: `addrs[i]` must be
/// `addresses(planes, &claims[i].bits)` (Shout's fetch pass gathers its tree's program counters).
pub fn prove_at<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim], addrs: Vec<Vec<u32>>) -> Result<TreeOut> {
    assert_eq!(addrs.len(), claims.len(), "one address vector per tree");
    debug_assert!(addrs.iter().zip(claims).all(|(a, c)| *a == addresses(planes, &c.bits)), "addresses of the claims' bits");
    prove_with(tr, planes, map, claims, Some(addrs), None, Pairs::new)
}

/// Prove a batch of trees on the same ordered bit columns whose leaf values are sent once (kind 1, J13.3's
/// Trees A RAM group: RAM Twist's merged RA and the final-RAM RA). After the last layer every tree's leaf point
/// ends with the same cycle point ρ″, so the leaf values ã_t(ρ″) are one list: the prover sends it once, the
/// verifier checks each tree's leaf with it ([`verify_shared`]), and the column claims enter the pool once.
pub fn prove_shared<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<TreeOut> {
    if claims.iter().any(|c| c.bits != claims[0].bits) {
        return Err(Error::Witness("shared tree leaves need the same bit columns"));
    }
    prove_with_leaves(tr, planes, map, claims, None, None, Pairs::new, true, &[])
}

/// [`prove`] with the addresses given (else gathered from the planes), a general root weight for
/// a single tree (`root`, else eq at the claim's point), and the small-alphabet pairs of each tree
/// from `pairs` (None: the streamed paths). Every choice of `addrs` and `pairs` proves the same bytes.
fn prove_with<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim], addrs: Option<Vec<Vec<u32>>>, root: Option<&RootWeight>, pairs: fn(&[u32], usize) -> Option<Pairs>) -> Result<TreeOut> {
    prove_with_leaves(tr, planes, map, claims, addrs, root, pairs, false, &[])
}

/// One more eq point of a tree's root weight: the root layer proves Σ_u (eq(point_0, u) + Σ_k scale_k eq(point_k, u))
/// V(0, u) V(1, u), each term an instance of its own (`value` the claim at that point) over the tree's tables.
pub(crate) struct ExtraRoot {
    pub tree: usize,
    pub point: Vec<K>,
    pub scale: K,
    pub value: K,
}

/// [`prove_weighted`] for a weight that is a sum of scaled eq terms, the first with scale 1, whose values at the
/// claim's address function are known (`values[k]` = Σ_u eq(p_k, u) RA_ρ(u)): the root layer runs as one instance per
/// term over the same tables (split eq, no weight table), proving the same bytes as [`prove_weighted`].
pub fn prove_weighted_points<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claim: &WeightedAddrClaim, values: &[K]) -> Result<TreeOut> {
    let w = &claim.weight;
    assert!(w.constant == zero() && !w.terms.is_empty() && w.terms[0].1 == one() && values.len() == w.terms.len(), "eq-term root weight");
    debug_assert_eq!(w.terms.iter().zip(values).fold(zero(), |a, ((_, s), &v)| a + *s * v), claim.value, "term values");
    let base = EqAddrClaim { bits: claim.bits.clone(), rho: claim.rho.clone(), point: w.terms[0].0.clone(), value: values[0] };
    let extra: Vec<ExtraRoot> = w.terms[1..].iter().zip(&values[1..]).map(|((p, s), &v)| ExtraRoot { tree: 0, point: p.clone(), scale: *s, value: v }).collect();
    prove_with_leaves(tr, planes, map, &[base], None, None, Pairs::new, false, &extra)
}

/// [`prove_with`], with the leaf values sent once for the whole batch when `shared` ([`prove_shared`]).
#[allow(clippy::too_many_arguments)]
fn prove_with_leaves<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim], addrs: Option<Vec<Vec<u32>>>, root: Option<&RootWeight>, pairs: fn(&[u32], usize) -> Option<Pairs>, shared: bool, extra: &[ExtraRoot]) -> Result<TreeOut> {
    // Lockstep (README 5.9.1): trees of different depths, deepest first; equal depths are one tree group.
    let (dds, n) = check_lockstep(claims)?;
    let dd_log = dds[0];
    assert!(root.is_none() || claims.len() == 1, "a general root weight is for one tree");
    let _group = crate::timing::span(match dd_log { 1 => "treegroup.D2", 2 => "treegroup.D4", 3 => "treegroup.D8", 4 => "treegroup.D16", _ => "treegroup.D32" });
    let t = 1usize << n;
    assert_eq!(planes.words * 64, t);
    // Padding-aware: the planes' tail chunks hold one address per tree. In cycle pairs (the first
    // u round, the r0-bound tables) and in cycle quadruples (the small alphabets' second round and
    // their (r0, r1)-bound tables).
    let tail = planes.tail_chunks();
    let (tail2, tail4) = (32 * tail.start..32 * tail.end, 16 * tail.start..16 * tail.end);
    let sp0 = crate::timing::span("tree.addresses");
    let addrs: Vec<Vec<u32>> = addrs.unwrap_or_else(|| addresses_all(planes, &claims.iter().map(|c| &c.bits[..]).collect::<Vec<_>>()));
    let mut trees: Vec<TreeLayer> = claims
        .iter()
        .zip(addrs)
        .map(|(c, addr)| TreeLayer { addr, pairs: None, rho: c.rho.clone(), d: c.bits.len(), point: c.point.clone(), claim: c.value, pi: one() })
        .collect();
    drop(sp0);
    let sp0 = crate::timing::span("tree.pairs");
    for tl in trees.iter_mut() {
        tl.pairs = pairs(&tl.addr, tl.d);
    }
    assert!(extra.iter().all(|e| e.tree < trees.len() && e.point.len() == n) && (extra.is_empty() || root.is_none()), "extra root points");
    drop(sp0);
    let mut bufs: (Vec<u128>, Vec<u128>) = (Vec::new(), Vec::new());
    // Large alphabets: cycles grouped by address once, for the i rounds of every layer below the
    // root; trees on the same bits share their groups.
    let _sg = crate::timing::span("tree.groups");
    // Only the large alphabets are grouped (a lockstep batch mixes alphabets; the others take address histograms).
    let grouped: Vec<Option<std::sync::Arc<AddrGroups>>> = {
        let mut g: Vec<Option<std::sync::Arc<AddrGroups>>> = Vec::with_capacity(trees.len());
        for (i, tl) in trees.iter().enumerate() {
            let large = dds[i] > 1 && tl.pairs.is_none() && tl.d > HIST_BITS;
            let same = (0..i).find(|&k| g[k].is_some() && claims[k].bits == claims[i].bits);
            g.push(large.then(|| same.map_or_else(|| std::sync::Arc::new(AddrGroups::new(&tl.addr)), |k| g[k].clone().unwrap())));
        }
        g
    };
    drop(_sg);
    let mut out = Vec::new();
    for s_step in 0..dd_log {
        // The trees that finished at the previous step open their leaves first (right after their last σ).
        let k_prev = dds.iter().take_while(|&&d| d + 1 > s_step).count();
        let k = dds.iter().take_while(|&&d| d > s_step).count();
        if s_step > 0 && k < k_prev {
            open_leaves(tr, planes, map, &trees[k..k_prev], &claims[k..k_prev], &dds[k..k_prev], shared, &mut out);
        }
        // Every active tree (a prefix) is s_step layers below its root: s_step index variables, n cycle variables.
        let trees = &mut trees[..k];
        let lw: Vec<usize> = dds[..k].iter().map(|&d| d - s_step).collect();
        let l = dd_log - s_step;
        tr.grind(0);
        let gamma = tr.challenges(k);
        let ivars = s_step;
        let cw = |ti: usize| 1usize << (lw[ti] - 1);
        for tl in trees.iter_mut() {
            tl.pi = one();
        }
        let mut r_pre: Vec<K> = Vec::with_capacity(ivars + n);
        // Gate tables of the children (layer l - 1); the 16-bit children of a 32-leaf root are
        // handled as byte factors instead.
        let child_tabs: Vec<Vec<Vec<K>>> = trees.iter().enumerate().map(|(ti, tl)| if cw(ti) <= 8 { gate_tables(&tl.rho, tl.d, lw[ti] - 1, None) } else { vec![Vec::new(); 2 << ivars] }).collect();
        if let (Some(w), true) = (root, l == dd_log) {
            // R6: the root layer with the general row weight (one tree, no i rounds).
            let _sp = crate::timing::span("tree.wroot");
            let tl = &mut trees[0];
            let vals = ChildValues::new(&tl.rho, tl.d, &child_tabs[0], &[one()], cw(0));
            let (r_u, lr) = weighted_root(tr, &tl.addr, &vals, &w.table(n, gamma[0]), gamma[0] * tl.claim)?;
            tr.send(&lr);
            tr.grind(G_SIGMA);
            let sigma = tr.challenges(1)[0];
            tl.claim = (one() + sigma) * lr[0] + sigma * lr[1];
            tl.point = std::iter::once(sigma).chain(r_u).collect();
            continue;
        }
        let sp = crate::timing::span("tree.irounds");
        // Eq-weighted address histograms at the layer's cycle point: every i round and, for small
        // alphabets, the first u round are then sums over addresses instead of passes over cycles.
        // The root layer with extra eq points takes the streamed paths (every path proves the same bytes).
        let small = trees.iter().all(|tl| tl.small()) && (l != dd_log || extra.is_empty());
        let sph = crate::timing::span("tree.ihist");
        // Per tree: the grouped (large) alphabets' histograms from their groups, the others' from address passes (one
        // per run of consecutive trees).
        let hists: Option<Vec<AddrHist>> = (small || ivars > 0).then(|| {
            let mut hs: Vec<Option<AddrHist>> = (0..trees.len()).map(|ti| grouped[ti].as_ref().filter(|_| ivars > 0).map(|g| g.hist(&trees[ti].point[ivars..]))).collect();
            let mut ti = 0;
            while ti < trees.len() {
                if hs[ti].is_some() {
                    ti += 1;
                    continue;
                }
                let start = ti;
                while ti < trees.len() && hs[ti].is_none() {
                    ti += 1;
                }
                for (h, v) in hs[start..ti].iter_mut().zip(addr_hists(&trees[start..ti], ivars, small, &tail2)) {
                    *h = Some(v);
                }
            }
            hs.into_iter().map(|h| h.expect("a histogram per tree")).collect()
        });
        drop(sph);
        for j in 0..ivars {
            let mut total = vec![zero(); 4];
            let mut ss: Vec<Vec<K>> = Vec::with_capacity(trees.len());
            for (ti, tl) in trees.iter().enumerate() {
                let bs = i_round_slots(tl, &child_tabs[ti], &r_pre, j, ivars, cw(ti));
                let nrest = 1usize << (ivars - 1 - j);
                let _sps = crate::timing::span("tree.isum");
                #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                let (q0, qi) = hists.as_ref().expect("histograms for the i rounds")[ti].sum2(|a| i_round_value(&bs, a, nrest));
                #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                let (q0, qi) = hists.as_ref().expect("histograms for the i rounds")[ti].isum(&bs, nrest);
                let s = gruen_coeffs(tl.claim, tl.pi, tl.point[j], q0, &[qi])?;
                for (k, c) in s.iter().enumerate() {
                    total[k] += gamma[ti] * *c;
                }
                ss.push(s);
            }
            let r = prove_round(tr, &total, G_ROUND);
            for (tl, s) in trees.iter_mut().zip(ss) {
                tl.claim = poly_eval(&s, r);
                tl.pi *= eq1(tl.point[j], r);
            }
            r_pre.push(r);
        }
        drop(sp);
        let sp = crate::timing::span("tree.uround0");
        // --- bind i: L(u) = sum_i eq(r'_i, i) V(2i, u) and R alike, as lookups on the address.
        let vals: Vec<ChildValues> = trees.iter().enumerate().map(|(ti, tl)| ChildValues::new(&tl.rho, tl.d, &child_tabs[ti], &eq_table(&r_pre), cw(ti))).collect();
        let nt = trees.len();
        let mut insts: Vec<crate::sumcheck::ProductInst> = trees
            .iter()
            .enumerate()
            .map(|(ti, tl)| crate::sumcheck::ProductInst { tau: tl.point[ivars..].to_vec(), coef: gamma[ti], claim: tl.claim, pi: tl.pi, prods: vec![(2 * ti, 2 * ti + 1)], lin: vec![] })
            .collect();
        // The root layer's extra eq points: one instance each over its tree's tables (after the trees' instances).
        let extra_now: &[ExtraRoot] = if l == dd_log { extra } else { &[] };
        insts.extend(extra_now.iter().map(|e| crate::sumcheck::ProductInst { tau: e.point.clone(), coef: gamma[e.tree] * e.scale, claim: e.value, pi: one(), prods: vec![(2 * e.tree, 2 * e.tree + 1)], lin: vec![] }));
        let ni = insts.len();
        // First u round: from the pair histograms, or streamed from the addresses.
        let q: Vec<K> = match (&hists, small) {
            (Some(h), true) => trees
                .iter()
                .zip(h)
                .zip(&vals)
                .flat_map(|((tl, hh), v)| {
                    let pr = tl.pairs.as_ref().unwrap();
                    let lr: Vec<(K, K)> = (0..pr.slot_count()).map(|s| v.at(pr.addr_of(s))).collect();
                    let pair = hh.pair.as_ref().unwrap();
                    let (mut q0, mut qi) = (zero(), zero());
                    for (p, &w) in pair.iter().enumerate() {
                        let (s0, s1) = pr.slots(p);
                        let ((l0, r0), (l1, r1)) = (lr[s0], lr[s1]);
                        q0 += w * (l0 * r0);
                        qi += w * ((l0 + l1) * (r0 + r1));
                    }
                    [q0, qi]
                })
                .collect(),
            _ => {
                let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[1..]).collect();
                // L R at address 0 (every cycle without a memory access), per tree.
                let at0: Vec<K> = vals.iter().map(|v| v.at(0)).map(|(l, r)| l * r).collect();
                let fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
                    for (k, row) in out.chunks_exact_mut(2 * ni).enumerate() {
                        let j = j0 + k;
                        for (ti, (tl, v)) in trees.iter().zip(&vals).enumerate() {
                            // Equal addresses: one lookup (none at address 0), and the pair's
                            // differences vanish.
                            let (a0, a1) = (tl.addr[2 * j], tl.addr[2 * j + 1]);
                            if a0 == a1 {
                                row[2 * ti] = if a0 == 0 {
                                    at0[ti]
                                } else {
                                    let (l, r) = v.at(a0);
                                    l * r
                                };
                                row[2 * ti + 1] = zero();
                            } else {
                                let ((l0, rr0), (l1, rr1)) = (v.at(a0), v.at(a1));
                                row[2 * ti] = l0 * rr0;
                                row[2 * ti + 1] = (l0 + l1) * (rr0 + rr1);
                            }
                        }
                        for (e, x) in extra_now.iter().enumerate() {
                            let (a, b) = (row[2 * x.tree], row[2 * x.tree + 1]);
                            row[2 * (nt + e)] = a;
                            row[2 * (nt + e) + 1] = b;
                        }
                    }
                };
                let tv = tail_values(&tail2, 2 * ni, &fill);
                crate::sumcheck::eq_pass_tail(&rests, 2, t / 2, &mut [], 0, (!tv.is_empty()).then(|| crate::sumcheck::PassTail { pairs: tail2.clone(), vals: &tv }), fill).0
            }
        };
        let polys: Vec<Vec<K>> = insts.iter().enumerate().map(|(ti, i)| gruen_coeffs(i.claim, i.pi, i.tau[0], q[2 * ti], &[q[2 * ti + 1]])).collect::<Result<_>>()?;
        let mut total = vec![zero(); 4];
        for (inst, s) in insts.iter().zip(&polys) {
            for (k, &c) in s.iter().enumerate() {
                total[k] += inst.coef * c;
            }
        }
        let r0 = prove_round(tr, &total, G_ROUND);
        r_pre.push(r0);
        debug_assert!(extra_now.is_empty() || !small, "extra root points take the streamed paths");
        for (inst, s) in insts.iter_mut().zip(&polys) {
            inst.claim = poly_eval(s, r0);
            inst.pi *= eq1(inst.tau[0], r0);
        }
        // Small alphabets: (L, R) bound to r0 as one table over the pairs.
        let folded: Vec<Vec<[u128; 2]>> = if small {
            trees
                .iter()
                .zip(&vals)
                .map(|(tl, v)| {
                    let pr = tl.pairs.as_ref().unwrap();
                    let lr: Vec<(K, K)> = (0..pr.slot_count()).map(|s| v.at(pr.addr_of(s))).collect();
                    (0..pr.count())
                        .map(|p| {
                            let (s0, s1) = pr.slots(p);
                            let ((l0, rr0), (l1, rr1)) = (lr[s0], lr[s1]);
                            [(l0 + r0 * (l0 + l1)).to_raw(), (rr0 + r0 * (rr0 + rr1)).to_raw()]
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        drop(sp);
        // Remaining u rounds: L, R produced already bound to r0, batched over the trees:
        // L(r0) = ((1 + r0) L)(a0) + (r0 L)(a1) from scaled tables, without products.
        let bound: Vec<(ChildValues, ChildValues)> = if small { Vec::new() } else { vals.iter().map(|v| (v.scaled(one() + r0), v.scaled(r0))).collect() };
        let sp = crate::timing::span("tree.urounds");
        let mut batch = if small && n >= 3 {
            // Small alphabets: the second u round streams from the addresses as well (one pair
            // lookup per position), and the tables are stored bound at (r0, r1), a quarter of the
            // cycles: half the writes and one fold pass fewer. (For wide alphabets the extra
            // lookup pass costs more than it saves.)
            let at_r0 = |tl: &TreeLayer, f: &[[u128; 2]], i: usize| -> (K, K) {
                let [l, r] = f[tl.pair(i)];
                (K::from_raw(l), K::from_raw(r))
            };
            let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[2..]).collect();
            let fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
                for (k, row) in out.chunks_exact_mut(2 * nt).enumerate() {
                    let j = j0 + k;
                    for (ti, (tl, f)) in trees.iter().zip(&folded).enumerate() {
                        let ((l0, rr0), (l1, rr1)) = (at_r0(tl, f, 2 * j), at_r0(tl, f, 2 * j + 1));
                        row[2 * ti] = l0 * rr0;
                        row[2 * ti + 1] = (l0 + l1) * (rr0 + rr1);
                    }
                }
            };
            let tv = tail_values(&tail4, 2 * nt, &fill);
            let (q, _) = crate::sumcheck::eq_pass_tail(&rests, 2, t / 4, &mut [], 0, (!tv.is_empty()).then(|| crate::sumcheck::PassTail { pairs: tail4.clone(), vals: &tv }), fill);
            let polys: Vec<Vec<K>> = insts.iter().enumerate().map(|(ti, i)| gruen_coeffs(i.claim, i.pi, i.tau[1], q[2 * ti], &[q[2 * ti + 1]])).collect::<Result<_>>()?;
            let mut total = vec![zero(); 4];
            for (inst, s) in insts.iter().zip(&polys) {
                for (k, &c) in s.iter().enumerate() {
                    total[k] += inst.coef * c;
                }
            }
            let r1 = prove_round(tr, &total, G_ROUND);
            r_pre.push(r1);
            for (inst, s) in insts.iter_mut().zip(&polys) {
                inst.claim = poly_eval(s, r1);
                inst.pi *= eq1(inst.tau[1], r1);
            }
            // L(r0, r1) = (1 + r1) L(r0)(2p) + r1 L(r0)(2p + 1): the pair tables scaled by both
            // weights, one lookup in each per position.
            let scaled: Vec<[Vec<[u128; 2]>; 2]> =
                folded.iter().map(|f| [one() + r1, r1].map(|s| f.iter().map(|&[l, r]| [(s * K::from_raw(l)).to_raw(), (s * K::from_raw(r)).to_raw()]).collect())).collect();
            produce_rows(tr, &mut r_pre, 2 * nt, n - 2, insts, 2, std::mem::take(&mut bufs), |p0, rows| {
                for (k, row) in rows.chunks_exact_mut(2 * nt).enumerate() {
                    let p = p0 + k;
                    for (ti, (tl, [s0, s1])) in trees.iter().zip(&scaled).enumerate() {
                        let (x, y) = (s0[tl.pair(2 * p)], s1[tl.pair(2 * p + 1)]);
                        row[2 * ti] = x[0] ^ y[0];
                        row[2 * ti + 1] = x[1] ^ y[1];
                    }
                }
            }, tail4.clone())?
        } else {
            // (L, R) at address 0, raw.
            let at0: Vec<[u128; 2]> = vals.iter().map(|v| v.at(0)).map(|(l, r)| [l.to_raw(), r.to_raw()]).collect();
            produce_rows(tr, &mut r_pre, 2 * nt, n - 1, insts, 1, std::mem::take(&mut bufs), |p0, rows| {
                for (k, row) in rows.chunks_exact_mut(2 * nt).enumerate() {
                    let i = p0 + k;
                    for (ti, tl) in trees.iter().enumerate() {
                        let (a0, a1) = (tl.addr[2 * i], tl.addr[2 * i + 1]);
                        if small {
                            row[2 * ti..2 * ti + 2].copy_from_slice(&folded[ti][tl.pair(i)]);
                        } else if a0 == a1 {
                            // (1 + r0) V(a) + r0 V(a) = V(a): one unscaled lookup (none at 0).
                            if a0 == 0 {
                                row[2 * ti..2 * ti + 2].copy_from_slice(&at0[ti]);
                            } else {
                                let (l, r) = vals[ti].at(a0);
                                row[2 * ti] = l.to_raw();
                                row[2 * ti + 1] = r.to_raw();
                            }
                        } else {
                            let (ve, vo) = &bound[ti];
                            let ((le, re), (lo, ro)) = (ve.at(a0), vo.at(a1));
                            row[2 * ti] = (le + lo).to_raw();
                            row[2 * ti + 1] = (re + ro).to_raw();
                        }
                    }
                }
            }, tail2.clone())?
        };
        r_pre.extend(batch.prove_rounds(tr, G_ROUND)?);
        let msg = batch.finals();
        for (tl, inst) in trees.iter_mut().zip(&batch.insts) {
            tl.claim = inst.claim;
            tl.pi = inst.pi;
        }
        bufs = batch.into_buffers();
        drop(sp);
        // Children values: left/right at (r'_i, r'_u).
        for (ti, tl) in trees.iter().enumerate() {
            debug_assert_eq!(tl.claim, tl.pi * msg[2 * ti] * msg[2 * ti + 1]);
        }
        tr.send(&msg);
        tr.grind(G_SIGMA);
        let sigma = tr.challenges(trees.len());
        let (ri, ru) = r_pre.split_at(ivars);
        for (j, tl) in trees.iter_mut().enumerate() {
            tl.claim = (one() + sigma[j]) * msg[2 * j] + sigma[j] * msg[2 * j + 1];
            let mut p = vec![sigma[j]];
            p.extend_from_slice(ri);
            p.extend_from_slice(ru);
            tl.point = p;
        }
    }
    // The deepest trees finish at the last step.
    let k_last = dds.iter().take_while(|&&d| d == dd_log).count();
    open_leaves(tr, planes, map, &trees[..k_last], &claims[..k_last], &dds[..k_last], shared, &mut out);
    for tl in trees {
        crate::pool::give(tl.addr);
        if let Some(Pairs::Numbered { id, .. }) = tl.pairs {
            crate::pool::give(id);
        }
    }
    Ok(out)
}

/// Leaf opening of finished trees: every tree's bit columns at its leaf cycle point (after its `dd` index variables),
/// in one walk over the planes; with `shared`, one list for the trees (every tree's columns and point are the first's).
#[allow(clippy::too_many_arguments)]
fn open_leaves<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, trees: &[TreeLayer], claims: &[EqAddrClaim], dds: &[usize], shared: bool, out: &mut TreeOut) {
    let mut items: Vec<(&[usize], &[K])> = trees.iter().zip(claims).zip(dds).map(|((tl, c), &d)| (&c.bits[..], &tl.point[d..])).collect();
    if shared {
        debug_assert!(items.iter().all(|it| *it == items[0]));
        items.truncate(1);
    }
    let all_vals = crate::spartan2::columns_at_many(planes, &items);
    for (((tl, c), &d), vals) in trees.iter().zip(claims).zip(dds).zip(all_vals) {
        let rho2 = &tl.point[d..];
        tr.send(&vals);
        for (&z, &v) in c.bits.iter().zip(&vals) {
            out.push(map.column_claim(z, rho2, v));
        }
    }
}

/// A lockstep batch of trees on their own cycle-variable counts (README 5.9.1 paragraph 7): depths (log2 D)
/// non-increasing (deepest first), each claim's point its n_j cycle variables; returns the depths, the n_j and their max.
fn check_lockstep_multi(claims: &[EqAddrClaim]) -> Result<(Vec<usize>, Vec<usize>, usize)> {
    if claims.is_empty() {
        return Err(Error::Reject("product tree group empty"));
    }
    let dds: Vec<usize> = claims.iter().map(|c| log_d(c.bits.len())).collect();
    if claims.iter().any(|c| c.bits.is_empty()) || dds.iter().any(|&d| d < 1) || dds.windows(2).any(|w| w[1] > w[0]) {
        return Err(Error::Reject("product tree group width"));
    }
    if claims.iter().any(|c| c.point.is_empty() || c.rho.len() != c.bits.len()) {
        return Err(Error::Reject("product tree claim arity"));
    }
    let ns: Vec<usize> = claims.iter().map(|c| c.point.len()).collect();
    let n = *ns.iter().max().expect("a claim");
    Ok((dds, ns, n))
}

/// A lockstep batch of trees: every claim on n cycle variables, depths (log2 D) non-increasing (deepest first).
fn check_lockstep(claims: &[EqAddrClaim]) -> Result<(Vec<usize>, usize)> {
    let first = claims.first().ok_or(Error::Reject("product tree group empty"))?;
    let n = first.point.len();
    let dds: Vec<usize> = claims.iter().map(|c| log_d(c.bits.len())).collect();
    if claims.iter().any(|c| c.bits.is_empty()) || dds.iter().any(|&d| d < 1) || dds.windows(2).any(|w| w[1] > w[0]) {
        return Err(Error::Reject("product tree group width"));
    }
    if claims.iter().any(|c| c.point.len() != n || c.rho.len() != c.bits.len()) {
        return Err(Error::Reject("product tree claim arity"));
    }
    Ok((dds, n))
}

/// A pass's values at one pair of the tail `pairs` (`comps` per pair, from `fill` there; empty
/// without a tail).
fn tail_values<F>(pairs: &std::ops::Range<usize>, comps: usize, fill: &F) -> Vec<K>
where
    F: Fn(usize, &mut [u128], &mut [K]),
{
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut out = vec![zero(); comps];
    fill(pairs.start, &mut [], &mut out);
    out
}

/// (c0, c2, c3) of s(X) = W(X) L(X) R(X) on one pair, each factor linear: f(X) = f0 + X (f0 + f1).
#[inline]
fn cubic([w0, w1]: [K; 2], [l0, l1]: [K; 2], [r0, r1]: [K; 2]) -> [K; 3] {
    let (dw, dl, dr) = (w0 + w1, l0 + l1, r0 + r1);
    let dlr = dl * dr;
    [w0 * l0 * r0, w0 * dlr + dw * (l0 * dr + dl * r0), dw * dlr]
}

fn add3(a: [K; 3], b: [K; 3]) -> [K; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Send the degree-3 round (c0, c2, c3; c1 from the claim: s(0) + s(1) = c1 + c2 + c3 in
/// characteristic 2), update the claim, return the challenge.
fn cubic_round<P: ProverTr>(tr: &mut P, claim: &mut K, [c0, c2, c3]: [K; 3]) -> K {
    let s = [c0, *claim + c2 + c3, c2, c3];
    let r = prove_round(tr, &s, G_ROUND);
    *claim = poly_eval(&s, r);
    r
}

/// Σ over the pairs (2i, 2i + 1) of (c0, c2, c3) of W(X) L(X) R(X) (`cubic`), from tables holding the
/// pairs consecutively; four pairs per ZMM product on x86-64.
fn cubic_sum(w: &[K], l: &[K], r: &[K]) -> [K; 3] {
    debug_assert!(w.len() == l.len() && l.len() == r.len() && w.len().is_multiple_of(2));
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let (mut acc, done) = {
        use crate::simd::{mul4, Wide4, V4};
        let n8 = w.len() & !7;
        let pairs = |t: &[K], i: usize| -> (V4, V4) {
            // SAFETY: i + 8 <= n8 <= t.len(); K is a 16-byte u128 wrapper.
            let (x, y) = unsafe { (V4::load(t.as_ptr().add(i) as *const u128), V4::load(t.as_ptr().add(i + 4) as *const u128)) };
            (V4::evens(x, y), V4::odds(x, y))
        };
        let (mut a0, mut a2, mut a3) = (Wide4::zero(), Wide4::zero(), Wide4::zero());
        for i in (0..n8).step_by(8) {
            let ((w0, w1), (l0, l1), (r0, r1)) = (pairs(w, i), pairs(l, i), pairs(r, i));
            let (dw, dl, dr) = (w0.add(w1), l0.add(l1), r0.add(r1));
            let dlr = mul4(dl, dr);
            a0.madd2(w0, mul4(l0, r0));
            a2.madd2(w0, dlr);
            a2.madd2(dw, mul4(l0, dr).add(mul4(dl, r0)));
            a3.madd2(dw, dlr);
        }
        ([a0.sum().get(), a2.sum().get(), a3.sum().get()], n8)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    let (mut acc, done) = ([zero(); 3], 0);
    for i in (done..w.len()).step_by(2) {
        acc = add3(acc, cubic([w[i], w[i + 1]], [l[i], l[i + 1]], [r[i], r[i + 1]]));
    }
    acc
}

/// Bind three tables at r into `dst` (dst[t][i] = src[t][2i] + r (src[t][2i] + src[t][2i + 1])) and,
/// with `msg`, return the next round's (c0, c2, c3) over the pairs of the outputs, in one pass:
/// on x86-64 sixteen inputs give eight outputs per table and the four pairs' products, all on ZMM
/// registers (streamed past the caches when `nt`).
fn fold3_cubic(src: [&[K]; 3], dst: [&mut [K]; 3], r: K, nt: bool, msg: bool) -> [K; 3] {
    let len = dst[0].len();
    debug_assert!(src.iter().all(|s| s.len() == 2 * len) && dst.iter().all(|d| d.len() == len));
    let [dw, dl, dr] = dst;
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let (mut acc, done) = {
        use crate::simd::{mul4, Mul, Mul4, Wide4, V4};
        let m4 = Mul4::splat(&Mul::new(r));
        let n8 = len & !7;
        // Outputs i .. i + 8 of one table, stored; returns the pairs' (even, odd) entries.
        let fold8 = |t: &[K], o: &mut [K], i: usize| -> (V4, V4) {
            // SAFETY: 2i + 16 <= t.len() and i + 8 <= o.len(); K is a 16-byte u128 wrapper.
            unsafe {
                let p = t.as_ptr().add(2 * i) as *const u128;
                let (x0, x1, x2, x3) = (V4::load(p), V4::load(p.add(4)), V4::load(p.add(8)), V4::load(p.add(12)));
                let y1 = m4.fold(V4::evens(x0, x1), V4::odds(x0, x1));
                let y2 = m4.fold(V4::evens(x2, x3), V4::odds(x2, x3));
                let q = o.as_mut_ptr().add(i) as *mut u128;
                if nt {
                    y1.stream(q);
                    y2.stream(q.add(4));
                } else {
                    y1.store(q);
                    y2.store(q.add(4));
                }
                (V4::evens(y1, y2), V4::odds(y1, y2))
            }
        };
        let (mut a0, mut a2, mut a3) = (Wide4::zero(), Wide4::zero(), Wide4::zero());
        for i in (0..n8).step_by(8) {
            let ((w0, w1), (l0, l1), (r0, r1)) = (fold8(src[0], dw, i), fold8(src[1], dl, i), fold8(src[2], dr, i));
            if msg {
                let (dwv, dlv, drv) = (w0.add(w1), l0.add(l1), r0.add(r1));
                let dlr = mul4(dlv, drv);
                a0.madd2(w0, mul4(l0, r0));
                a2.madd2(w0, dlr);
                a2.madd2(dwv, mul4(l0, drv).add(mul4(dlv, r0)));
                a3.madd2(dwv, dlr);
            }
        }
        if nt {
            crate::simd::stream_fence();
        }
        ([a0.sum().get(), a2.sum().get(), a3.sum().get()], n8)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    let (mut acc, done, _) = ([zero(); 3], 0, nt);
    let bind = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
    for i in done..len {
        (dw[i], dl[i], dr[i]) = (bind(src[0], i), bind(src[1], i), bind(src[2], i));
    }
    if msg {
        for i in (done..len - len % 2).step_by(2) {
            acc = add3(acc, cubic([dw[i], dw[i + 1]], [dl[i], dl[i + 1]], [dr[i], dr[i + 1]]));
        }
    }
    acc
}

/// The root layer with a general row weight (R6): Σ_u W(u) L(u) R(u) = claim over n row rounds,
/// `w` = γ W as a table, L and R the children values (`vals`) at the addresses. Round 0 streams
/// L, R from the addresses; the tables bound to r_0 are then folded with the next round's message
/// in one pass per round (the message on the chunk just written, in cache). Returns the point and
/// (L, R) at it.
fn weighted_root<P: ProverTr>(tr: &mut P, addr: &[u32], vals: &ChildValues, w: &[K], mut claim: K) -> Result<(Vec<K>, [K; 2])> {
    const CH: usize = 1 << 12;
    let n = w.len().trailing_zeros() as usize;
    assert!(n >= 1 && addr.len() == w.len());
    let half = w.len() / 2;
    // (L, R) at the positions of pairs j0 .. j0 + len, laid out as pairs.
    let fill = |j0: usize, l: &mut [K], r: &mut [K]| {
        for (i, (l, r)) in l.chunks_exact_mut(2).zip(r.chunks_exact_mut(2)).enumerate() {
            let (a0, a1) = (addr[2 * (j0 + i)], addr[2 * (j0 + i) + 1]);
            let (l0, r0) = vals.at(a0);
            // Equal addresses (padding rows): one lookup.
            let (l1, r1) = if a1 == a0 { (l0, r0) } else { vals.at(a1) };
            (l[0], l[1], r[0], r[1]) = (l0, l1, r0, r1);
        }
    };
    let c = (0..half.div_ceil(CH))
        .into_par_iter()
        .map(|k| {
            let (j0, len) = (k * CH, CH.min(half - k * CH));
            let (mut l, mut r) = (vec![zero(); 2 * len], vec![zero(); 2 * len]);
            fill(j0, &mut l, &mut r);
            cubic_sum(&w[2 * j0..2 * (j0 + len)], &l, &r)
        })
        .reduce(|| [zero(); 3], add3);
    let mut point = Vec::with_capacity(n);
    let r0 = cubic_round(tr, &mut claim, c);
    point.push(r0);
    // Tables bound at r0 (W, L, R), with the next round's message over their pairs.
    let nt = crate::sumcheck::streams(half) && n > 1;
    let mut t: [Vec<K>; 3] = [crate::pool::take(half), crate::pool::take(half), crate::pool::take(half)];
    let [tw, tl, tr_] = &mut t;
    let mut c = tw
        .par_chunks_mut(CH)
        .zip(tl.par_chunks_mut(CH))
        .zip(tr_.par_chunks_mut(CH))
        .enumerate()
        .map(|(k, ((ow, ol), or))| {
            let (j0, len) = (k * CH, ow.len());
            let (mut l, mut r) = (vec![zero(); 2 * len], vec![zero(); 2 * len]);
            fill(j0, &mut l, &mut r);
            fold3_cubic([&w[2 * j0..2 * (j0 + len)], &l, &r], [ow, ol, or], r0, nt, n > 1)
        })
        .reduce(|| [zero(); 3], add3);
    // Rounds 1 .. n-1: send, then fold every table by the challenge with the next message.
    for round in 1..n {
        let r = cubic_round(tr, &mut claim, c);
        point.push(r);
        let len = t[0].len() / 2;
        let mut next: [Vec<K>; 3] = [crate::pool::take(len), crate::pool::take(len), crate::pool::take(len)];
        let last = round + 1 == n;
        let nt = crate::sumcheck::streams(len) && !last;
        {
            let [sw, sl, sr] = &t;
            let [nw, nl, nr] = &mut next;
            c = nw
                .par_chunks_mut(CH)
                .zip(nl.par_chunks_mut(CH))
                .zip(nr.par_chunks_mut(CH))
                .enumerate()
                .map(|(k, ((ow, ol), or))| {
                    let (j0, l) = (k * CH, ow.len());
                    let src = [&sw[2 * j0..2 * (j0 + l)], &sl[2 * j0..2 * (j0 + l)], &sr[2 * j0..2 * (j0 + l)]];
                    fold3_cubic(src, [ow, ol, or], r, nt, !last)
                })
                .reduce(|| [zero(); 3], add3);
        }
        for (old, new) in t.iter_mut().zip(next) {
            crate::pool::give(std::mem::replace(old, new));
        }
    }
    let (wf, lf, rf) = (t[0][0], t[1][0], t[2][0]);
    debug_assert_eq!(claim, wf * lf * rf, "weighted root final");
    for x in t {
        crate::pool::give(x);
    }
    Ok((point, [lf, rf]))
}

/// Byte tables over the raw address: child c covers address bits [c w, (c+1) w) (w <= 8, so every
/// byte holds whole children) and adds weight(c) V_c(bits) into one output slot; one lookup per
/// address byte returns the byte's contributions to its few slots.
struct ByteSlots {
    /// Per address byte: the byte's slots as runs of consecutive slots ((first, count) each) and
    /// its table [256][total count].
    bytes: Vec<(Vec<(usize, usize)>, usize, Vec<K>)>,
}

impl ByteSlots {
    fn new<'a>(children: usize, w: usize, tab: impl Fn(usize) -> &'a [K], target: impl Fn(usize) -> (usize, K)) -> Self {
        assert!(w <= 8);
        let nb = (children * w).div_ceil(8);
        let bytes = (0..nb)
            .map(|b| {
                let cs: Vec<usize> = (0..children).filter(|c| c * w >= 8 * b && c * w < 8 * b + 8).collect();
                let mut slots: Vec<usize> = cs.iter().map(|&c| target(c).0).collect();
                slots.sort_unstable();
                slots.dedup();
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for &x in &slots {
                    match runs.last_mut() {
                        Some((f, cnt)) if *f + *cnt == x => *cnt += 1,
                        _ => runs.push((x, 1)),
                    }
                }
                let total = slots.len();
                let mut t = vec![zero(); 256 * total];
                for m in 0..256usize {
                    for &c in &cs {
                        let (slot, weight) = target(c);
                        let k = slots.iter().position(|&x| x == slot).unwrap();
                        t[m * total + k] += weight * tab(c)[(m >> (c * w - 8 * b)) & ((1usize << w) - 1)];
                    }
                }
                (runs, total, t)
            })
            .collect();
        ByteSlots { bytes }
    }

    #[inline]
    fn add(&self, a: u32, out: &mut [K]) {
        for b in 0..self.bytes.len() {
            self.add_byte(b, ((a >> (8 * b)) & 0xff) as usize, out);
        }
    }

    /// Contributions of address byte b with value m.
    #[inline]
    fn add_byte(&self, b: usize, m: usize, out: &mut [K]) {
        let (runs, total, t) = &self.bytes[b];
        let mut row = &t[m * total..(m + 1) * total];
        for &(first, count) in runs {
            for (o, &v) in out[first..first + count].iter_mut().zip(&row[..count]) {
                *o += v;
            }
            row = &row[count..];
        }
    }
}

/// Children values of the bound gate index at a Boolean cycle: L(u) = sum_i e[i] V(2i, u) and
/// R(u) = sum_i e[i] V(2i+1, u), as lookups on the address. Children of at most 8 bits: byte
/// tables (slot 0 = L, 1 = R). Wider children (16 bits, the root of a 32-leaf tree): the product
/// of the child's two byte-factor tables.
enum ChildValues {
    /// Per address byte: (L, R) contribution of the byte's children.
    Bytes(Vec<[[K; 2]; 256]>),
    Wide { e: Vec<K>, factors: Vec<[Vec<K>; 2]> },
}

impl ChildValues {
    fn new(rho: &[K], d: usize, child_tabs: &[Vec<K>], e: &[K], w: usize) -> Self {
        if w <= 8 {
            // Only the bytes holding address bits; the constant rest (padded leaves) folds into
            // byte 0.
            let bs = ByteSlots::new(child_tabs.len(), w, |c| &child_tabs[c], |c| (c & 1, e[c / 2]));
            let nb = d.div_ceil(8).max(1);
            let mut tabs = vec![[[zero(); 2]; 256]; nb];
            for (b, t) in tabs.iter_mut().enumerate() {
                for (m, o) in t.iter_mut().enumerate() {
                    let mut v = [zero(); 2];
                    bs.add_byte(b, m, &mut v);
                    *o = v;
                }
            }
            let mut rest = [zero(); 2];
            for b in nb..bs.bytes.len() {
                bs.add_byte(b, 0, &mut rest);
            }
            for o in tabs[0].iter_mut() {
                o[0] += rest[0];
                o[1] += rest[1];
            }
            return ChildValues::Bytes(tabs);
        }
        assert_eq!(w, 16);
        // Child c's value is the product over its two bytes of prod_k f_{16c + 8h + k}(bit k).
        let factors = (0..child_tabs.len()).map(|c| [0, 1].map(|h| gate_tables_at(rho, d, 16 * c + 8 * h, 8))).collect();
        ChildValues::Wide { e: e.to_vec(), factors }
    }

    /// The values times f (both are linear in the tables).
    fn scaled(&self, f: K) -> Self {
        match self {
            ChildValues::Bytes(tabs) => ChildValues::Bytes(tabs.iter().map(|t| t.map(|[x, y]| [f * x, f * y])).collect()),
            ChildValues::Wide { e, factors } => ChildValues::Wide { e: e.iter().map(|&x| f * x).collect(), factors: factors.clone() },
        }
    }

    #[inline]
    fn at(&self, a: u32) -> (K, K) {
        match self {
            ChildValues::Bytes(tabs) => {
                let (mut l, mut r) = (zero(), zero());
                for (b, t) in tabs.iter().enumerate() {
                    let [x, y] = t[((a >> (8 * b)) & 0xff) as usize];
                    l += x;
                    r += y;
                }
                (l, r)
            }
            ChildValues::Wide { e, factors } => {
                let v = |c: usize| {
                    let x = (a >> (16 * c)) as usize;
                    factors[c][0][x & 0xff] * factors[c][1][(x >> 8) & 0xff]
                };
                let (mut l, mut r) = (zero(), zero());
                for (i, &ei) in e.iter().enumerate() {
                    l += ei * v(2 * i);
                    r += ei * v(2 * i + 1);
                }
                (l, r)
            }
        }
    }
}

/// prod_{k < w} f_{t0 + k}(bit k of m) for m < 2^w (padded leaves are 1).
fn gate_tables_at(rho: &[K], d: usize, t0: usize, w: usize) -> Vec<K> {
    let mut tab = vec![one(); 1 << w];
    for k in 0..w {
        let t = t0 + k;
        let (f0, f1) = if t < d { (one() + rho[t], rho[t]) } else { (one(), one()) };
        for (m, v) in tab.iter_mut().enumerate() {
            *v *= if (m >> k) & 1 == 0 { f0 } else { f1 };
        }
    }
    tab
}

/// Byte-slot tables of i-round j (children of w <= 8 bits): with gate i = pre + npre (x + 2 rest),
/// slots hold L_{x,rest} = sum_pre e_pre[pre] V(2i) (slot x + 2 rest) and R_{x,rest} alike scaled
/// by eq_rest[rest] (slot 2 nrest + x + 2 rest), as byte-table sums over the address.
fn i_round_slots(tl: &TreeLayer, child_tabs: &[Vec<K>], r_pre: &[K], j: usize, ivars: usize, w: usize) -> ByteSlots {
    let npre = 1usize << j;
    let ns = 2usize << (ivars - 1 - j);
    let e_pre = eq_table(r_pre);
    let eq_rest = eq_table(&tl.point[j + 1..ivars]);
    ByteSlots::new(child_tabs.len(), w, |c| &child_tabs[c], |c| {
        let (i, side) = (c / 2, c & 1);
        let weight = if side == 0 { e_pre[i % npre] } else { e_pre[i % npre] * eq_rest[i / (2 * npre)] };
        (i / npre + side * ns, weight)
    })
}

/// (s0, s_inf) of an i round at one address: sum_rest L_{0,rest} R_{0,rest} and
/// sum_rest (L_0 + L_1)(R_0 + R_1).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
fn i_round_value(bs: &ByteSlots, a: u32, nrest: usize) -> (K, K) {
    let mut buf = [zero(); 32];
    let v = &mut buf[..4 * nrest];
    bs.add(a, v);
    let (l, r) = v.split_at(2 * nrest);
    let (mut s0, mut si) = (zero(), zero());
    for rest in 0..nrest {
        s0 += l[2 * rest] * r[2 * rest];
        si += (l[2 * rest] + l[2 * rest + 1]) * (r[2 * rest] + r[2 * rest + 1]);
    }
    (s0, si)
}

/// Address alphabets small enough for pair histograms (2^(2d) bins).
const PAIR_HIST_BITS: usize = 6;
/// Address alphabets small enough for single histograms (2^d bins per thread).
const HIST_BITS: usize = 14;

/// Eq-weighted address histograms of one tree at the cycle point tau of its layer claim:
///   single[a] = sum_u eq(tau, u) [a(u) = a],
///   pair[a0 + 2^d a1] = sum_j eq(tau[1..], j) [a(2j) = a0, a(2j+1) = a1] (small alphabets).
struct AddrHist {
    single: Vec<K>,
    pair: Option<Vec<K>>,
    /// Address of each `single` entry when sparse (dense: the entry index).
    addrs: Option<std::sync::Arc<Vec<u32>>>,
}

impl AddrHist {
    /// sum_a single[a] f(a) over the histogram's addresses (in parallel).
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    fn sum2(&self, f: impl Fn(u32) -> (K, K) + Sync) -> (K, K) {
        let addr = |k: usize| self.addrs.as_ref().map_or(k as u32, |a| a[k]);
        self.single
            .par_iter()
            .enumerate()
            .with_min_len(1 << 10)
            .map(|(k, &w)| {
                let (x, y) = f(addr(k));
                (w * x, w * y)
            })
            .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1))
    }
}

impl AddrHist {
    /// `sum2(|a| i_round_value(bs, a, nrest))` with four addresses in the lanes of ZMM registers:
    /// their rest products and their histogram weights are one ZMM product per sum.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    fn isum(&self, bs: &ByteSlots, nrest: usize) -> (K, K) {
        use crate::simd::{Mul4, Wide4, V, V4};
        assert!(4 * nrest <= 32);
        let addr = |k: usize| self.addrs.as_ref().map_or(k as u32, |a| a[k]);
        let n = self.single.len();
        (0..n.div_ceil(4))
            .into_par_iter()
            .with_min_len(1 << 8)
            .fold(
                || (Wide4::zero(), Wide4::zero()),
                |(mut a, mut b), q| {
                    let (k0, cnt) = (4 * q, 4.min(n - 4 * q));
                    let mut bufs = [[zero(); 32]; 4];
                    for (i, buf) in bufs.iter_mut().enumerate().take(cnt) {
                        bs.add(addr(k0 + i), &mut buf[..4 * nrest]);
                    }
                    let lane = |off: usize| V4::from_lanes(std::array::from_fn(|i| V::at(&bufs[i], off)));
                    let (mut s0, mut si) = (Wide4::zero(), Wide4::zero());
                    for rest in 0..nrest {
                        let (l0, l1, r0, r1) = (lane(2 * rest), lane(2 * rest + 1), lane(2 * nrest + 2 * rest), lane(2 * nrest + 2 * rest + 1));
                        s0.madd2(l0, r0);
                        si.madd2(l0.add(l1), r0.add(r1));
                    }
                    let w = Mul4::of(V4::from_lanes(std::array::from_fn(|i| if i < cnt { V::at(&self.single, k0 + i) } else { V::zero() })));
                    a.madd(&w, s0.reduced());
                    b.madd(&w, si.reduced());
                    (a, b)
                },
            )
            .map(|(a, b)| (a.sum().get(), b.sum().get()))
            .reduce(|| (zero(), zero()), |x, y| (x.0 + y.0, x.1 + y.1))
    }
}

/// Cycles grouped by address, once per tree, or per set of trees on the same bits (addresses do
/// not change across layers): `order` lists the cycles sorted by address and `groups` holds
/// (address, end offset in `order`) per distinct address. Eq-weighted address histograms of large
/// alphabets are then one sequential pass, which skips one group, `big`, as eq(tau, .) sums to 1
/// over all cycles: address 0 (every cycle without a memory access), whose cycles are not even
/// sorted, or else the largest group.
struct AddrGroups {
    order: Vec<u32>,
    groups: Vec<(u32, u32)>,
    big: usize,
    /// The groups' addresses (shared by every histogram).
    addrs: std::sync::Arc<Vec<u32>>,
}

impl AddrGroups {
    /// Cycles sorted by address, cycles ascending within an address; address 0 is an implicit
    /// first group (empty in `order`). Addresses that are already non-decreasing over the nonzero
    /// cycles (the honest τ map of Trees M: ascending M cycles, then padding rows at T - 1) keep
    /// their cycle order; any other order is radix-sorted.
    fn new(addr: &[u32]) -> Self {
        // Cycle positions are u32 (T = 2^n <= 2^31; the protocol's 32-bit τ caps n at 32): fail loudly
        // rather than wrap if a larger trace ever reaches here.
        assert!(u32::try_from(addr.len()).is_ok(), "AddrGroups: {} positions exceed u32 indices", addr.len());
        let zeros = addr.par_iter().any(|&a| a == 0);
        if !nonzero_sorted(addr) {
            return Self::by_radix_sort(addr, zeros);
        }
        let order: Vec<u32> = if zeros {
            (0..addr.len() as u32).into_par_iter().filter(|&u| addr[u as usize] != 0).collect()
        } else {
            (0..addr.len() as u32).into_par_iter().collect()
        };
        let at = |i: usize| addr[order[i] as usize];
        let groups = Self::groups_of(order.len(), zeros, at);
        Self::with_groups(order, groups, zeros)
    }

    /// [`AddrGroups::new`] by radix sort, whatever the order of the addresses.
    fn by_radix_sort(addr: &[u32], zeros: bool) -> Self {
        // Keys (address << 32 | cycle) of the nonzero addresses sorted by address, then cycle.
        let bits = 32 - addr.par_iter().copied().reduce(|| 0, |a, b| a | b).leading_zeros() as usize;
        let keys = if zeros {
            let keys = addr.par_iter().enumerate().filter(|&(_, &a)| a != 0).map(|(u, &a)| (a as u64) << 32 | u as u64).collect();
            radix_sort_keys(keys, bits)
        } else {
            radix_sort_by_address(addr, bits)
        };
        let groups = Self::groups_of(keys.len(), zeros, |i| (keys[i] >> 32) as u32);
        let order = keys.par_iter().map(|&k| k as u32).collect();
        crate::pool::give(keys);
        Self::with_groups(order, groups, zeros)
    }

    /// (address, end offset) of every group of `len` sorted positions, position i at address
    /// `at(i)`, after the implicit address-0 group when there are zeros.
    fn groups_of(len: usize, zeros: bool, at: impl Fn(usize) -> u32 + Sync + Send) -> Vec<(u32, u32)> {
        // Group ends: the positions whose address differs from the next one's.
        let ends = (0..len).into_par_iter().filter(|&i| i + 1 == len || at(i) != at(i + 1)).map(|i| (at(i), i as u32 + 1));
        zeros.then_some((0, 0)).into_par_iter().chain(ends).collect()
    }

    fn with_groups(order: Vec<u32>, groups: Vec<(u32, u32)>, zeros: bool) -> Self {
        let size = |k: usize| groups[k].1 - if k == 0 { 0 } else { groups[k - 1].1 };
        // The last largest group (rayon keeps the later of equal maxima, as std does).
        let big = if zeros { 0 } else { (0..groups.len()).into_par_iter().max_by_key(|&k| size(k)).unwrap_or(0) };
        let addrs = std::sync::Arc::new(groups.par_iter().map(|&(a, _)| a).collect());
        AddrGroups { order, groups, big, addrs }
    }

    /// single[k] = sum over the cycles u of group k of eq(tau, u).
    fn hist(&self, tau: &[K]) -> AddrHist {
        let split = tau.len() / 2;
        let (lo, hi) = (eq_table(&tau[..split]), eq_table(&tau[split..]));
        let mask = (1usize << split) - 1;
        let w = |u: u32| lo[u as usize & mask] * hi[u as usize >> split];
        // Segmented sums over fixed chunks of `order` (groups may be very unequal), outside the
        // largest group.
        const CHUNK: usize = 1 << 14;
        let (b0, b1) = (if self.big == 0 { 0 } else { self.groups[self.big - 1].1 as usize }, self.groups[self.big].1 as usize);
        let chunks: Vec<(usize, usize)> =
            [(0, b0), (b1, self.order.len())].into_iter().flat_map(|(lo, hi)| (lo..hi).step_by(CHUNK).map(move |s| (s, (s + CHUNK).min(hi)))).collect();
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        let single = {
            let parts: Vec<Vec<(usize, K)>> = chunks
                .into_par_iter()
                .map(|(s, e)| {
                    let mut g = self.groups.partition_point(|&(_, end)| end as usize <= s);
                    let (mut out, mut acc) = (Vec::new(), zero());
                    for i in s..e {
                        while self.groups[g].1 as usize <= i {
                            out.push((g, acc));
                            acc = zero();
                            g += 1;
                        }
                        acc += w(self.order[i]);
                    }
                    out.push((g, acc));
                    out
                })
                .collect();
            let mut single = vec![zero(); self.groups.len()];
            for (g, v) in parts.into_iter().flatten() {
                single[g] += v;
            }
            single[self.big] = single.iter().fold(one(), |a, &x| a + x);
            single
        };
        // x86-64: each chunk writes the sums of the groups that start in it straight into `single`
        // (four cycles' eq products per ZMM product), and returns only the partial sum of the group
        // it starts inside of; no per-group list and no serial pass over the groups.
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        let single = {
            use crate::simd::{mul4, V4, V};
            #[derive(Clone, Copy)]
            struct Out(*mut K);
            // SAFETY: each group's entry is written by the one chunk where the group starts.
            unsafe impl Send for Out {}
            unsafe impl Sync for Out {}
            let mut single: Vec<K> = crate::pool::take(self.groups.len());
            let out = Out(single.as_mut_ptr());
            let start = |g: usize| if g == 0 { 0 } else { self.groups[g - 1].1 as usize };
            let heads: Vec<(usize, K)> = chunks
                .into_par_iter()
                .filter_map(|(s, e)| {
                    let out = out;
                    let mut g = self.groups.partition_point(|&(_, end)| end as usize <= s);
                    let first = (g, start(g) < s);
                    let mut head = None;
                    let mut acc = zero();
                    let close = |g: usize, acc: K, head: &mut Option<(usize, K)>| {
                        if g == first.0 && first.1 {
                            *head = Some((g, acc));
                        } else {
                            // SAFETY: group g starts in this chunk (see `Out`), g < groups.len().
                            unsafe { *out.0.add(g) = acc };
                        }
                    };
                    let mut i = s;
                    while i < e {
                        let n = (e - i).min(4);
                        let p: [V; 4] = if n == 4 {
                            let us: [usize; 4] = std::array::from_fn(|k| self.order[i + k] as usize);
                            mul4(V4::from_lanes(us.map(|u| V::at(&lo, u & mask))), V4::from_lanes(us.map(|u| V::at(&hi, u >> split)))).lanes()
                        } else {
                            std::array::from_fn(|k| if k < n { V::of(w(self.order[i + k])) } else { V::zero() })
                        };
                        for (k, pk) in p.into_iter().enumerate().take(n) {
                            while self.groups[g].1 as usize <= i + k {
                                close(g, acc, &mut head);
                                acc = zero();
                                g += 1;
                            }
                            acc += pk.get();
                        }
                        i += n;
                    }
                    close(g, acc, &mut head);
                    head
                })
                .collect();
            for (g, v) in heads {
                single[g] += v;
            }
            // eq(tau, .) sums to 1 over all cycles: the big group (no chunk visits it; its entry is
            // stale pooled storage) gets the rest.
            single[self.big] = zero();
            single[self.big] = one() + single.par_iter().copied().reduce(zero, |a, b| a + b);
            single
        };
        AddrHist { single, pair: None, addrs: Some(self.addrs.clone()) }
    }
}

/// Whether the nonzero entries of `addr` are non-decreasing (zeros anywhere): per chunk its first
/// and last nonzero entry, then the chunks in order.
fn nonzero_sorted(addr: &[u32]) -> bool {
    let ends: Option<Vec<(u32, u32)>> = addr
        .par_chunks(1 << 16)
        .map(|c| {
            let (mut first, mut last) = (0u32, 0u32);
            for &a in c.iter().filter(|&&a| a != 0) {
                if a < last {
                    return None;
                }
                if first == 0 {
                    first = a;
                }
                last = a;
            }
            Some((first, last))
        })
        .collect();
    ends.is_some_and(|ends| ends.iter().filter(|&&(first, _)| first != 0).try_fold(0u32, |prev, &(first, last)| (first >= prev).then_some(last)).is_some())
}

/// Keys (a << 32 | u) for u = 0 .. len(addr) - 1, a = addr[u] < 2^bits, sorted (by address, then
/// cycle): stable least-significant-digit radix passes over the address.
fn radix_sort_by_address(addr: &[u32], bits: usize) -> Vec<u64> {
    radix_sort_keys(crate::pool::collect(addr.len(), |u| (addr[u] as u64) << 32 | u as u64), bits)
}

/// Sort keys (a << 32 | u), u ascending and a < 2^bits, by address, stably.
fn radix_sort_keys(mut keys: Vec<u64>, bits: usize) -> Vec<u64> {
    const DIGIT: usize = 11;
    let n = keys.len();
    if bits == 0 || n < 2 {
        return keys;
    }
    let passes = bits.div_ceil(DIGIT);
    let digit = bits.div_ceil(passes);
    let buckets = 1usize << digit;
    let parts = (rayon::current_num_threads() * 4).min(n);
    let part_len = n.div_ceil(parts);
    // Every pass writes all n slots (stale pooled storage is fine).
    let mut tmp: Vec<u64> = crate::pool::take(n);
    for p in 0..passes {
        let shift = 32 + p * digit;
        let mask = (buckets - 1) as u64;
        let counts: Vec<Vec<u32>> = keys
            .par_chunks(part_len)
            .map(|c| {
                let mut h = vec![0u32; buckets];
                for &k in c {
                    h[((k >> shift) & mask) as usize] += 1;
                }
                h
            })
            .collect();
        // Start of every (part, bucket) run: bucket-major, part-minor (stable).
        let mut starts = vec![vec![0usize; buckets]; counts.len()];
        let mut at = 0usize;
        for b in 0..buckets {
            for (st, h) in starts.iter_mut().zip(&counts) {
                st[b] = at;
                at += h[b] as usize;
            }
        }
        let dst = SyncU64(tmp.as_mut_ptr());
        keys.par_chunks(part_len).zip(starts.into_par_iter()).for_each(|(c, mut st)| {
            let dst = dst;
            for &k in c {
                let b = ((k >> shift) & mask) as usize;
                // SAFETY: the (part, bucket) runs partition 0..n and each part writes only its runs.
                unsafe { *dst.0.add(st[b]) = k };
                st[b] += 1;
            }
        });
        std::mem::swap(&mut keys, &mut tmp);
    }
    crate::pool::give(tmp);
    keys
}

/// A pointer for disjoint parallel writes.
#[derive(Clone, Copy)]
struct SyncU64(*mut u64);
// SAFETY: only used for disjoint writes (see `radix_sort_by_address`).
unsafe impl Send for SyncU64 {}
unsafe impl Sync for SyncU64 {}

/// One pass over the cycle pairs for all trees of a layer. Padding-aware: the blocks of cycle pairs
/// within `tail` (cycle pairs of the planes' tail) are skipped, and the tail pair's bin takes their
/// eq mass.
fn addr_hists(trees: &[TreeLayer], ivars: usize, pairs: bool, tail: &std::ops::Range<usize>) -> Vec<AddrHist> {
    let n = trees[0].addr.len().trailing_zeros() as usize;
    let rests: Vec<&[K]> = trees.iter().map(|tl| &tl.point[ivars + 1..]).collect();
    let split = (n - 1) / 2;
    let lo: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[..split])).collect();
    let hi: Vec<Vec<K>> = rests.iter().map(|r| eq_table_par(&r[split..])).collect();
    let lo_len = 1usize << split;
    // Per tree: pair bins (one per pair), or even and odd single bins (2 x 2^d).
    let bins: Vec<usize> = trees.iter().map(|tl| if pairs { tl.pairs.as_ref().expect("small alphabet").count() } else { 2 << tl.d }).collect();
    let init = || -> Vec<Vec<K>> { bins.iter().map(|&b| vec![zero(); b]).collect() };
    let hole = crate::eq::hole_blocks(hi[0].len(), lo_len, tail);
    let mut hs = (0..hi[0].len())
        .into_par_iter()
        .with_min_len((1usize << 12).div_ceil(lo_len).max(1))
        .filter(|h| !hole.contains(h))
        .fold(init, |mut hs, h| {
            for (ti, tl) in trees.iter().enumerate() {
                let (eh, el, hst) = (hi[ti][h], &lo[ti], &mut hs[ti]);
                let j0 = h * lo_len;
                match (pairs, &tl.pairs) {
                    (true, Some(Pairs::Numbered { id, .. })) => {
                        for (&e, &p) in el.iter().zip(&id[j0..j0 + lo_len]) {
                            hst[p as usize] += e * eh;
                        }
                    }
                    (true, None) => unreachable!("pair histograms of a wide alphabet"),
                    (true, Some(Pairs::All { d })) => {
                        let d = *d;
                        for (k, &e) in el.iter().enumerate() {
                            let j = j0 + k;
                            hst[(tl.addr[2 * j] | tl.addr[2 * j + 1] << d) as usize] += e * eh;
                        }
                    }
                    (false, _) => {
                        for (k, &e) in el.iter().enumerate() {
                            let j = j0 + k;
                            let w = e * eh;
                            hst[tl.addr[2 * j] as usize] += w;
                            hst[(1 << tl.d) + tl.addr[2 * j + 1] as usize] += w;
                        }
                    }
                }
            }
            hs
        })
        .reduce(init, |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                for (p, q) in x.iter_mut().zip(y) {
                    *p += q;
                }
            }
            a
        });
    if !hole.is_empty() {
        let j = tail.start;
        for (ti, tl) in trees.iter().enumerate() {
            let mass = crate::eq::hole_mass(&hi[ti], hole.clone());
            let hst = &mut hs[ti];
            match (pairs, &tl.pairs) {
                (true, Some(Pairs::Numbered { id, .. })) => hst[id[j] as usize] += mass,
                (true, None) => unreachable!("pair histograms of a wide alphabet"),
                (true, Some(Pairs::All { d })) => hst[(tl.addr[2 * j] | tl.addr[2 * j + 1] << d) as usize] += mass,
                (false, _) => {
                    hst[tl.addr[2 * j] as usize] += mass;
                    hst[(1 << tl.d) + tl.addr[2 * j + 1] as usize] += mass;
                }
            }
        }
    }
    trees
        .iter()
        .zip(hs)
        .map(|(tl, h)| {
            let t0 = tl.point[ivars];
            // Even and odd single bins per address slot (pairs) or address.
            let (even, odd, addrs): (Vec<K>, Vec<K>, _) = if pairs {
                let pr = tl.pairs.as_ref().unwrap();
                let mut e = vec![zero(); pr.slot_count()];
                let mut o = vec![zero(); pr.slot_count()];
                for (p, &w) in h.iter().enumerate() {
                    let (s0, s1) = pr.slots(p);
                    e[s0] += w;
                    o[s1] += w;
                }
                (e, o, if let Pairs::Numbered { addrs, .. } = pr { Some(addrs.clone()) } else { None })
            } else {
                let size = 1usize << tl.d;
                (h[..size].to_vec(), h[size..].to_vec(), None)
            };
            // eq(tau, 2j + x) = eq(tau_0, x) eq(tau[1..], j).
            let single = even.iter().zip(&odd).map(|(&e, &o)| (one() + t0) * e + t0 * o).collect();
            AddrHist { single, pair: pairs.then_some(h), addrs }
        })
        .collect()
}

/// Verify a batch of trees; returns the Mosaic claims on the bits.
pub fn verify<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<TreeOut> {
    verify_with(tr, map, claims, None)
}

/// Verify [`prove_shared`]: one list of leaf values for the batch, each tree's leaf checked with it.
pub fn verify_shared<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<TreeOut> {
    if claims.iter().any(|c| c.bits != claims[0].bits) {
        return Err(Error::Reject("shared tree leaves need the same bit columns"));
    }
    verify_with_leaves(tr, map, claims, None, true)
}

/// [`verify`] with a general root weight for a single tree (`root`, else eq at the claim's point).
fn verify_with<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], root: Option<&RootWeight>) -> Result<TreeOut> {
    verify_with_leaves(tr, map, claims, root, false)
}

/// [`verify_with`], with one list of leaf values for the whole batch when `shared`.
fn verify_with_leaves<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], root: Option<&RootWeight>, shared: bool) -> Result<TreeOut> {
    if root.is_some() && claims.len() != 1 {
        return Err(Error::Reject("product tree root weight"));
    }
    // One column map: every tree on the same n cycle variables (only the multi-planes lockstep mixes them).
    check_lockstep(claims)?;
    let roots: Vec<(usize, &RootWeight)> = root.map(|w| (0, w)).into_iter().collect();
    verify_steps(tr, &vec![map; claims.len()], claims, &roots, shared)
}

/// Prove a lockstep batch of trees (README 5.9.1): trees of different depths, deepest first, share one sumcheck per
/// step (at step s every active tree has s index variables and n cycle variables); a tree opens its leaves after its
/// last layer. `extra` adds eq points to trees' root weights ([`prove_weighted_points`]).
pub(crate) fn prove_lockstep<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim], extra: &[ExtraRoot]) -> Result<TreeOut> {
    prove_with_leaves(tr, planes, map, claims, None, None, Pairs::new, false, extra)
}

/// Verify [`prove_lockstep`]; `roots` are the trees with a general root weight (their claims' points unused).
pub(crate) fn verify_lockstep<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], roots: &[(usize, &RootWeight)]) -> Result<TreeOut> {
    check_lockstep(claims)?;
    verify_steps(tr, &vec![map; claims.len()], claims, roots, false)
}

/// Verify [`prove_lockstep_multi`] (README 5.9.1 paragraph 7): trees on their own column maps and cycle-variable counts
/// n_j (each claim's point length), deepest first; at step s the sumcheck has s + max n_j rounds (max over the active
/// trees) and tree j is zero-extended by the max n_j − n_j cycle variables right after the s index variables (its padding factor
/// Π(1 + r_k) over them multiplies its term of the final identity, never divided by).
pub(crate) fn verify_lockstep_multi<V: VerifierTr>(tr: &mut V, maps: &[&ColumnMap], claims: &[EqAddrClaim], roots: &[(usize, &RootWeight)]) -> Result<TreeOut> {
    if maps.len() != claims.len() {
        return Err(Error::Reject("product tree group width"));
    }
    verify_steps(tr, maps, claims, roots, false)
}

/// The verifier's lockstep layers and leaf openings; tree j has the column map `maps[j]` and n_j = its claim's point
/// length cycle variables (zero-extended to the batch's max, README 5.9.1 paragraph 7; with equal n_j, the lockstep of
/// paragraph 3).
fn verify_steps<V: VerifierTr>(tr: &mut V, maps: &[&ColumnMap], claims: &[EqAddrClaim], roots: &[(usize, &RootWeight)], shared: bool) -> Result<TreeOut> {
    let (dds, ns, n) = check_lockstep_multi(claims)?;
    let dd_log = dds[0];
    if roots.iter().any(|(j, w)| *j >= claims.len() || w.terms.iter().any(|(p, _)| p.len() != ns[*j])) {
        return Err(Error::Reject("product tree root weight arity"));
    }
    let mut points: Vec<Vec<K>> = claims.iter().map(|c| c.point.clone()).collect();
    let mut vals: Vec<K> = claims.iter().map(|c| c.value).collect();
    let mut out = Vec::new();
    let mut once: Option<Vec<K>> = None;
    for s in 0..dd_log {
        let k_prev = dds.iter().take_while(|&&d| d + 1 > s).count();
        let k = dds.iter().take_while(|&&d| d > s).count();
        if s > 0 && k < k_prev {
            verify_leaves(tr, &maps[k..k_prev], &claims[k..k_prev], &points[k..k_prev], &vals[k..k_prev], &dds[k..k_prev], shared, &mut once, &mut out)?;
        }
        tr.check_grind(0)?;
        let gamma = tr.challenges(k);
        let claim = gamma.iter().zip(&vals).fold(zero(), |a, (&g, &v)| a + g * v);
        // The step's cycle rounds: the most of its active trees (with equal n_j, n).
        let n_s = ns[..k].iter().copied().max().unwrap_or(n);
        let (r, fin) = verify_rounds(tr, claim, s + n_s, 3, G_ROUND)?;
        let msg = tr.recv(2 * k)?;
        // Tree j's own point (its s index variables, then its last n_j cycle variables) and its padding factor.
        let own: Vec<(K, Vec<K>)> = (0..k).map(|j| crate::coord::member_point(&r, s, s + ns[j])).collect();
        let weight = |j: usize| match roots.iter().find(|(t, _)| *t == j) {
            Some((_, w)) if s == 0 => w.eval(&own[j].1),
            _ => eq_eval(&points[j], &own[j].1),
        };
        let expect = (0..k).fold(zero(), |a, j| a + gamma[j] * own[j].0 * weight(j) * msg[2 * j] * msg[2 * j + 1]);
        if fin != expect {
            return Err(Error::Reject("product tree layer"));
        }
        tr.check_grind(G_SIGMA)?;
        let sigma = tr.challenges(k);
        for j in 0..k {
            vals[j] = (one() + sigma[j]) * msg[2 * j] + sigma[j] * msg[2 * j + 1];
            let mut p = vec![sigma[j]];
            p.extend_from_slice(&own[j].1);
            points[j] = p;
        }
    }
    let k_last = dds.iter().take_while(|&&d| d == dd_log).count();
    verify_leaves(tr, &maps[..k_last], &claims[..k_last], &points[..k_last], &vals[..k_last], &dds[..k_last], shared, &mut once, &mut out)?;
    Ok(out)
}

/// The leaf openings of finished trees (README 5.0): each tree's leaf values, checked against its last claim.
#[allow(clippy::too_many_arguments)]
fn verify_leaves<V: VerifierTr>(tr: &mut V, maps: &[&ColumnMap], claims: &[EqAddrClaim], points: &[Vec<K>], vals: &[K], dds: &[usize], shared: bool, once: &mut Option<Vec<K>>, out: &mut TreeOut) -> Result<()> {
    for ((((c, point), &val), &dd), map) in claims.iter().zip(points).zip(vals).zip(dds).zip(maps) {
        let d = c.bits.len();
        let fresh = once.is_none();
        let a = match once.as_ref() {
            Some(a) => a.clone(),
            None => tr.recv(d)?,
        };
        let (r_idx, rho2) = point.split_at(dd);
        let e = eq_table(r_idx);
        let mut leaf = zero();
        for (t, &et) in e.iter().enumerate() {
            leaf += et * if t < d { one() + c.rho[t] + a[t] } else { one() };
        }
        if leaf != val {
            return Err(Error::Reject("product tree leaf opening"));
        }
        if fresh {
            for (&z, &v) in c.bits.iter().zip(&a) {
                out.push(map.column_claim(z, rho2, v));
            }
            if shared {
                *once = Some(a);
            }
        }
    }
    Ok(())
}

/// One member of a multi-planes lockstep batch ([`prove_lockstep_multi`]): trees of equal depth on one planes and column
/// map, all on the same n_m cycle variables (their claims' point length), or one tree with a general root weight.
pub(crate) struct LockMember<'a> {
    pub planes: &'a Planes,
    pub map: &'a ColumnMap,
    pub claims: Vec<EqAddrClaim>,
    pub root: Option<RootWeight>,
}

impl<'a> LockMember<'a> {
    /// A weighted address claim as a member (its root layer uses the claim's weight).
    pub(crate) fn weighted(planes: &'a Planes, map: &'a ColumnMap, claim: &WeightedAddrClaim) -> Self {
        LockMember { planes, map, claims: vec![claim.as_tree_claim()], root: Some(claim.weight.clone()) }
    }

    fn depth(&self) -> usize {
        log_d(self.claims[0].bits.len())
    }

    fn vars(&self) -> usize {
        self.claims[0].point.len()
    }
}

/// The members' trees as the verifier's flat list (members in order, each member's trees in order), their maps and
/// their root weights: the arguments of [`verify_lockstep_multi`] (tests; the frontend builds the same list).
#[cfg(test)]
pub(crate) fn lockstep_list<'a>(members: &'a [LockMember<'a>]) -> (Vec<EqAddrClaim>, Vec<&'a ColumnMap>, Vec<(usize, &'a RootWeight)>) {
    let (mut claims, mut maps, mut roots) = (Vec::new(), Vec::new(), Vec::new());
    for m in members {
        if let Some(w) = &m.root {
            roots.push((claims.len(), w));
        }
        for c in &m.claims {
            claims.push(c.clone());
            maps.push(m.map);
        }
    }
    (claims, maps, roots)
}

/// Prove a lockstep batch of trees on several planes with their own cycle-variable counts (README 5.9.1 paragraph 7).
/// Members are ordered deepest first (stable); each runs its own unchanged prover ([`prove_with`]: a group of equal-depth
/// trees, or one weighted tree) on a worker thread ([`crate::coord`]). Per step s: the trees that finished at the
/// previous step open their leaves (members in order); one γ site for every active tree (members in order, each
/// member's trees in order); one sumcheck of s + max n_m rounds (degree 3; the max over the active members), member m
/// zero-extended by its max n − n_m cycle variables right after the s index variables; the child pairs (members in order); one σ site.
/// The deepest open their leaves after the last step. Returns the leaf claims in opening order, as the verifier.
pub(crate) fn prove_lockstep_multi<P: ProverTr>(tr: &mut P, members: &[LockMember]) -> Result<TreeOut> {
    let bad = members.is_empty()
        || members.iter().any(|m| m.claims.is_empty() || m.claims.iter().any(|c| log_d(c.bits.len()) != m.depth() || c.point.len() != m.vars()) || (m.root.is_some() && m.claims.len() != 1))
        || members.windows(2).any(|w| w[1].depth() > w[0].depth());
    if bad {
        return Err(Error::Witness("multi-planes lockstep members"));
    }
    std::thread::scope(|scope| {
        let mut pipes = Vec::with_capacity(members.len());
        let mut handles = Vec::with_capacity(members.len());
        // The member with the most cycle variables and trees on a full-size pool, the others on half-size ones.
        let big = (0..members.len()).max_by_key(|&i| (members[i].vars(), members[i].claims.len())).expect("a member");
        for (i, m) in members.iter().enumerate() {
            let pool = if i == big { crate::coord::Pool::Companion } else { crate::coord::Pool::Member };
            let (pipe, h) = crate::coord::spawn(scope, pool, move |w| prove_with(w, m.planes, m.map, &m.claims, None, m.root.as_ref(), Pairs::new));
            pipes.push(pipe);
            handles.push(h);
        }
        // `drive_lockstep` consumes the pipes, so a worker blocked on a draw is released when it returns.
        let order = drive_lockstep(tr, pipes, members);
        let outs: Vec<Result<TreeOut>> = handles.into_iter().map(crate::coord::join).collect();
        let mut outs: Vec<TreeOut> = outs.into_iter().collect::<Result<_>>()?;
        let mut all = Vec::new();
        for m in order? {
            all.append(&mut outs[m]);
        }
        Ok(all)
    })
}

/// Test forgeries of a cheating coordinator: member m's first leaf value + 1, or its first child value at step s + 1.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LockForge {
    None,
    Leaf(usize),
    Child(usize, usize),
}

#[cfg(test)]
thread_local! {
    pub(crate) static LOCK_FORGE: std::cell::Cell<LockForge> = const { std::cell::Cell::new(LockForge::None) };
}

/// The coordinator of [`prove_lockstep_multi`]; returns the members in leaf-opening order.
fn drive_lockstep<P: ProverTr>(tr: &mut P, pipes: Vec<crate::coord::Pipe>, members: &[LockMember]) -> Result<Vec<usize>> {
    use crate::coord::{phase, Member, OFF_SCRIPT};
    let depth = members[0].depth();
    let mut claims: Vec<Vec<K>> = members.iter().map(|m| m.claims.iter().map(|c| c.value).collect()).collect();
    let mut order = Vec::with_capacity(members.len());
    let leaves = |tr: &mut P, order: &mut Vec<usize>, s: usize| -> Result<()> {
        for (i, m) in members.iter().enumerate().filter(|(_, m)| m.depth() == s) {
            for c in &m.claims {
                #[allow(unused_mut)]
                let mut v = pipes[i].sent()?;
                if v.len() != c.bits.len() {
                    return Err(OFF_SCRIPT);
                }
                #[cfg(test)]
                if LOCK_FORGE.with(|f| f.get()) == LockForge::Leaf(i) {
                    v[0] += one();
                }
                tr.send(&v);
            }
            order.push(i);
        }
        Ok(())
    };
    for s in 0..depth {
        if s > 0 {
            leaves(tr, &mut order, s)?;
        }
        let active: Vec<usize> = (0..members.len()).filter(|&i| members[i].depth() > s).collect();
        let k: Vec<usize> = active.iter().map(|&i| members[i].claims.len()).collect();
        for &i in &active {
            if pipes[i].draw(members[i].claims.len())? != 0 {
                return Err(OFF_SCRIPT);
            }
        }
        tr.grind(0);
        let gamma = tr.challenges(k.iter().sum());
        let mut ms = Vec::with_capacity(active.len());
        let mut at = 0;
        for (&i, &ki) in active.iter().zip(&k) {
            let g = &gamma[at..at + ki];
            pipes[i].answer(g.to_vec());
            let claim = g.iter().zip(&claims[i]).fold(zero(), |a, (&x, &c)| a + x * c);
            ms.push(Member { pipe: &pipes[i], rounds: s + members[i].vars(), pad_at: s, weight: one(), claim });
            at += ki;
        }
        phase(tr, &mut ms, 3, G_ROUND)?;
        // The child pairs of every active tree, as one message (members in order).
        let mut msgs = Vec::with_capacity(active.len());
        for (&i, &ki) in active.iter().zip(&k) {
            let v = pipes[i].sent()?;
            if v.len() != 2 * ki {
                return Err(OFF_SCRIPT);
            }
            msgs.push(v);
        }
        #[cfg(test)]
        if let LockForge::Child(i, step) = LOCK_FORGE.with(|f| f.get()) {
            if step == s {
                if let Some(a) = active.iter().position(|&x| x == i) {
                    msgs[a][0] += one();
                }
            }
        }
        tr.send(&msgs.concat());
        for &i in &active {
            if pipes[i].draw(members[i].claims.len())? != G_SIGMA {
                return Err(OFF_SCRIPT);
            }
        }
        tr.grind(G_SIGMA);
        let sigma = tr.challenges(k.iter().sum());
        let mut at = 0;
        for ((&i, &ki), v) in active.iter().zip(&k).zip(&msgs) {
            let sg = &sigma[at..at + ki];
            pipes[i].answer(sg.to_vec());
            for (j, &x) in sg.iter().enumerate() {
                claims[i][j] = (one() + x) * v[2 * j] + x * v[2 * j + 1];
            }
            at += ki;
        }
    }
    leaves(tr, &mut order, depth)?;
    Ok(order)
}

/// Honest RA claim value (oracle helper): sum_u eq(point, u) prod_t eq(rho_t, a_t(u)), with the
/// leaf product taken over 8-bit chunks of the address.
pub fn ra_value(planes: &Planes, bits: &[usize], rho: &[K], point: &[K]) -> K {
    let addr = addresses(planes, bits);
    let eq_u = eq_table_par(point);
    let ra = RaTables::new(rho);
    addr.par_iter().zip(eq_u.par_iter()).map(|(&a, &e)| e * ra.at(a)).reduce(zero, |a, b| a + b)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testkit::fixture;

    fn claim(f: &crate::testkit::Fixture, seg: &str, rng: &mut TestRng) -> EqAddrClaim {
        let bits = f.circuit.segments[seg].clone();
        let rho = rng.ks(bits.len());
        let point = rng.ks(f.n);
        let value = ra_value(&f.planes, &bits, &rho, &point);
        EqAddrClaim { bits, rho, point, value }
    }

    fn oracle_bit(f: &crate::testkit::Fixture, z: usize, pt: &[K]) -> K {
        mle(&f.column_table(z), pt)
    }

    #[test]
    fn batched_trees_roundtrip_and_leaf_claims_match_oracle() {
        let f = fixture(8, 31);
        let mut rng = TestRng(5);
        for segs in [vec!["c0.ra1", "c0.ra2", "c0.wa"], vec!["c0.offset", "c0.offset"], vec!["c0.ramaddr"]] {
            let cs: Vec<EqAddrClaim> = segs.iter().map(|s| claim(&f, s, &mut rng)).collect();
            let mut p = jt::prover(b"tree");
            let pout = prove(&mut p, &f.planes, &f.map, &cs).expect("honest");
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"tree", &narg);
            let vout = verify(&mut v, &f.map, &cs).expect("verifies");
            v.finish().unwrap();
            assert_eq!(pout, vout);
            // Each leaf claim is a true claim on the bit column (committed or virtual block).
            let mut k = 0;
            for c in &cs {
                for &z in &c.bits {
                    let cl = &vout[k];
                    let (_, _, lw) = f.map.locate(z).unwrap();
                    assert_eq!(cl.value, oracle_bit(&f, z, &cl.point[lw..]));
                    k += 1;
                }
            }
        }
    }

    /// kind 1 (J13.3, Trees A's RAM group): two trees on the ramaddr bits at different ρ, the second with
    /// Boolean high coordinates (the final-RAM RA at (r_f ‖ c)), leaf values sent once. The proof is the batched
    /// proof minus one list (d field elements), its column claims are true and appear once, a false value of either
    /// tree is rejected, and the batched verifier (two lists) rejects it.
    #[test]
    fn shared_leaves_roundtrip_once_and_reject_forgeries() {
        let f = fixture(8, 31);
        let mut rng = TestRng(9);
        let a = claim(&f, "c0.ramaddr", &mut rng);
        let mut b = claim(&f, "c0.ramaddr", &mut rng);
        let d = b.bits.len();
        for (i, x) in b.rho[d / 2..].iter_mut().enumerate() {
            *x = K::from_raw((i % 2) as u128);
        }
        b.value = ra_value(&f.planes, &b.bits, &b.rho, &b.point);
        let cs = vec![a, b];
        let mut p = jt::prover(b"tree-shared");
        let pout = prove_shared(&mut p, &f.planes, &f.map, &cs).expect("honest");
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"tree-shared", &narg);
        let vout = verify_shared(&mut v, &f.map, &cs).expect("verifies");
        v.finish().unwrap();
        assert_eq!(pout, vout);
        assert_eq!(vout.len(), d, "the column claims once");
        for (cl, &z) in vout.iter().zip(&cs[0].bits) {
            let (_, _, lw) = f.map.locate(z).unwrap();
            assert_eq!(cl.value, oracle_bit(&f, z, &cl.point[lw..]));
        }
        let mut q = jt::prover(b"tree-shared");
        prove(&mut q, &f.planes, &f.map, &cs).unwrap();
        assert_eq!(q.narg().len(), narg.len() + 16 * d, "one list of d values fewer than the batched proof");
        assert!(verify(&mut jt::verifier(b"tree-shared", &narg), &f.map, &cs).is_err());
        for j in 0..2 {
            let mut bad = cs.clone();
            bad[j].value += K::from_raw(1);
            assert!(verify_shared(&mut jt::verifier(b"tree-shared", &narg), &f.map, &bad).is_err(), "tree {j}");
        }
        let mut other = cs.clone();
        other[1].bits.swap(0, 1);
        assert!(verify_shared(&mut jt::verifier(b"tree-shared", &narg), &f.map, &other).is_err(), "other columns");
        // ρ enters only at the leaf check: each tree's leaf is checked against the shared values (review J4a M1; the
        // mutant that skips the second tree's leaf check turns the first case red).
        for j in [1, 0] {
            let mut moved = cs.clone();
            moved[j].rho[0] += K::from_raw(1);
            assert!(verify_shared(&mut jt::verifier(b"tree-shared", &narg), &f.map, &moved).is_err(), "tree {j}'s ρ");
        }
    }

    /// The histogram paths not covered above: numbered pair histograms (d <= 16, here the program
    /// counter pc[0:16], Shout's tree, and 12 of its bits) and address groups (the 20-bit RAM
    /// address with a 17-bit address), each batched with another tree of the same D.
    #[test]
    fn histogram_paths_roundtrip_and_leaf_claims_match_oracle() {
        let f = fixture(9, 34);
        let mut rng = TestRng(12);
        let pc: Vec<usize> = f.circuit.segments["c0.state.pc"][0..16].to_vec();
        let mk = |bits: Vec<usize>, rng: &mut TestRng| {
            let rho = rng.ks(bits.len());
            let point = rng.ks(f.n);
            let value = ra_value(&f.planes, &bits, &rho, &point);
            EqAddrClaim { bits, rho, point, value }
        };
        let groups = [vec![mk(pc.clone(), &mut rng), mk(pc[..12].to_vec(), &mut rng)], vec![mk(f.circuit.segments["c0.ramaddr"].clone(), &mut rng), mk(f.circuit.segments["c0.rom.pc4"].clone(), &mut rng)]];
        for cs in groups {
            let mut p = jt::prover(b"tree");
            let pout = prove(&mut p, &f.planes, &f.map, &cs).expect("honest");
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"tree", &narg);
            let vout = verify(&mut v, &f.map, &cs).expect("verifies");
            v.finish().unwrap();
            assert_eq!(pout, vout);
            let mut k = 0;
            for c in &cs {
                for &z in &c.bits {
                    let (_, _, lw) = f.map.locate(z).unwrap();
                    assert_eq!(vout[k].value, oracle_bit(&f, z, &vout[k].point[lw..]));
                    k += 1;
                }
            }
        }
    }

    /// A multi-planes lockstep batch (README 5.9.1 paragraph 7) on an M fixture: a weighted tree on the M table's τ bits
    /// (ℓ row variables, D = 16) and a group of two trees on CPU register-address bits (n cycle variables, D = 8).
    fn multi_fixture(seed: u64) -> (crate::testkit::Fixture, WeightedAddrClaim, Vec<EqAddrClaim>) {
        let f = crate::testkit::fixture_m_l(11, seed, 9);
        let mut rng = TestRng(seed);
        let tb = crate::mstages::tau_bits(&f.mcircuit, f.n);
        let weight = RootWeight { terms: vec![(rng.ks(f.l), one()), (rng.ks(f.l), rng.ks(1)[0])], constant: zero() };
        let mut wc = WeightedAddrClaim { rho: rng.ks(tb.len()), bits: tb, weight, n: f.l, value: zero() };
        wc.value = weighted_value(&f.mplanes, &wc);
        let group = [crate::columns::roles::RA1, crate::columns::roles::RA2]
            .map(|seg| {
                let b: Vec<usize> = f.circuit.segments[seg].to_vec();
                let (rho, point) = (rng.ks(b.len()), rng.ks(f.n));
                EqAddrClaim { value: ra_value(&f.planes, &b, &rho, &point), bits: b, rho, point }
            })
            .to_vec();
        (f, wc, group)
    }

    fn multi_prove(f: &crate::testkit::Fixture, wc: &WeightedAddrClaim, group: &[EqAddrClaim]) -> (Result<TreeOut>, Vec<u8>) {
        let members = [LockMember::weighted(&f.mplanes, &f.mmap, wc), LockMember { planes: &f.planes, map: &f.map, claims: group.to_vec(), root: None }];
        let mut p = jt::prover(b"multi-lockstep");
        let out = prove_lockstep_multi(&mut p, &members);
        (out, p.narg().to_vec())
    }

    fn multi_verify(f: &crate::testkit::Fixture, wc: &WeightedAddrClaim, group: &[EqAddrClaim], narg: &[u8]) -> Result<TreeOut> {
        let members = [LockMember::weighted(&f.mplanes, &f.mmap, wc), LockMember { planes: &f.planes, map: &f.map, claims: group.to_vec(), root: None }];
        let (claims, maps, roots) = lockstep_list(&members);
        let mut v = jt::verifier(b"multi-lockstep", narg);
        let out = verify_lockstep_multi(&mut v, &maps, &claims, &roots)?;
        v.finish()?;
        Ok(out)
    }

    /// Completeness: the batch verifies, its leaf claims are the prover's and true (each equals the dense MLE of its
    /// column at its point), the shallow group's leaves open first, the dense passes give the same bytes, and a batch of
    /// one member proves the bytes of that member's own prover.
    #[test]
    fn multi_planes_lockstep_roundtrip_and_true_leaves() {
        for seed in [311u64, 312, 313] {
            let (f, wc, group) = multi_fixture(seed);
            assert!(f.l < f.n && log_d(wc.bits.len()) > log_d(group[0].bits.len()));
            let (out, narg) = multi_prove(&f, &wc, &group);
            let out = out.expect("proves");
            assert_eq!(multi_verify(&f, &wc, &group, &narg).expect("verifies"), out);
            let cpu_leaves: usize = group.iter().map(|c| c.bits.len()).sum();
            assert!(out[..cpu_leaves].iter().all(|c| matches!(c.poly, Poly::Virtual(_))), "Trees B's leaves first");
            assert!(out[cpu_leaves..].iter().all(|c| matches!(c.poly, Poly::Committed(_))), "then the M table's");
            for c in &out {
                let (planes, map) = if matches!(c.poly, Poly::Committed(_)) { (&f.mplanes, &f.mmap) } else { (&f.planes, &f.map) };
                let vars = c.point.len() - planes.words.trailing_zeros() as usize - 6;
                let col = (0..planes.z_cols).find(|&z| map.locate(z).is_some_and(|(p, off, lw)| p == c.poly && bits_point(off, lw)[..] == c.point[..vars])).expect("the claim's column");
                let table: Vec<K> = (0..planes.words * 64).map(|u| K::from_raw((planes.word(col, u >> 6) >> (u & 63)) as u128 & 1)).collect();
                assert_eq!(c.value, mle(&table, &c.point[vars..]), "leaf claim");
            }
            crate::witness::DENSE_PASSES.with(|d| d.set(true));
            let (_, dense) = multi_prove(&f, &wc, &group);
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            assert!(dense == narg, "dense passes");
        }
        // One member: the member's own prover's bytes.
        let (f, _, group) = multi_fixture(311);
        let mut p = jt::prover(b"one");
        let mine = prove_lockstep_multi(&mut p, &[LockMember { planes: &f.planes, map: &f.map, claims: group.clone(), root: None }]).unwrap();
        let mut q = jt::prover(b"one");
        let theirs = prove(&mut q, &f.planes, &f.map, &group).unwrap();
        assert_eq!(mine, theirs);
        assert_eq!(p.narg(), q.narg());
    }

    /// Equal cycle-variable counts: a multi-member batch (two members on the same planes, deepest first) proves the bytes
    /// of the single-planes lockstep on the same list, and the generalized verifier accepts it as the old lockstep.
    #[test]
    fn multi_planes_lockstep_with_equal_n_is_the_lockstep() {
        let f = crate::testkit::fixture(10, 94);
        let mut rng = TestRng(5);
        let mk = |seg: &str, rng: &mut TestRng| {
            let b: Vec<usize> = f.circuit.segments[seg].to_vec();
            let (rho, point) = (rng.ks(b.len()), rng.ks(f.n));
            EqAddrClaim { value: ra_value(&f.planes, &b, &rho, &point), bits: b, rho, point }
        };
        let pc: Vec<usize> = f.circuit.segments["c0.state.pc"][..16].to_vec();
        let (rho, point) = (rng.ks(16), rng.ks(f.n));
        let deep = EqAddrClaim { value: ra_value(&f.planes, &pc, &rho, &point), bits: pc, rho, point };
        let shallow = [mk(crate::columns::roles::RA1, &mut rng), mk(crate::columns::roles::RA2, &mut rng)];
        let all: Vec<EqAddrClaim> = std::iter::once(deep.clone()).chain(shallow.iter().cloned()).collect();
        let mut p = jt::prover(b"eq-n");
        let old = prove_lockstep(&mut p, &f.planes, &f.map, &all, &[]).unwrap();
        let members = [LockMember { planes: &f.planes, map: &f.map, claims: vec![deep], root: None }, LockMember { planes: &f.planes, map: &f.map, claims: shallow.to_vec(), root: None }];
        let mut q = jt::prover(b"eq-n");
        let new = prove_lockstep_multi(&mut q, &members).unwrap();
        assert_eq!(p.narg(), q.narg(), "bytes");
        assert_eq!(old, new);
        let mut v = jt::verifier(b"eq-n", q.narg());
        assert_eq!(verify_lockstep(&mut v, &f.map, &all, &[]).unwrap().len(), new.len());
    }

    /// Soundness: cheating coordinators (a wrong leaf of the shallow group or of the deep weighted tree, a wrong child
    /// value of either member at its first and last step, padding messages without the padding factor) and false input
    /// claims of either member (the honest algorithm on them) are rejected; a proof does not verify with the members'
    /// order swapped.
    #[test]
    fn multi_planes_lockstep_rejects_forgeries() {
        let (f, wc, group) = multi_fixture(314);
        let forged = |forge: LockForge| {
            LOCK_FORGE.with(|c| c.set(forge));
            let (out, narg) = multi_prove(&f, &wc, &group);
            LOCK_FORGE.with(|c| c.set(LockForge::None));
            out.expect("a cheating coordinator still proves");
            multi_verify(&f, &wc, &group, &narg)
        };
        assert_eq!(forged(LockForge::Leaf(1)).err(), Some(Error::Reject("product tree leaf opening")), "shallow leaf");
        assert_eq!(forged(LockForge::Leaf(0)).err(), Some(Error::Reject("product tree leaf opening")), "deep leaf");
        let deep = log_d(wc.bits.len());
        for (m, s) in [(0, 0), (0, deep - 1), (1, 0), (1, 2)] {
            assert!(forged(LockForge::Child(m, s)).is_err(), "child value of member {m} at step {s}");
        }
        for pad in [crate::coord::PadForge::InWindow, crate::coord::PadForge::AfterWindow] {
            crate::coord::PAD_FORGE.with(|c| c.set(pad));
            let (out, narg) = multi_prove(&f, &wc, &group);
            crate::coord::PAD_FORGE.with(|c| c.set(crate::coord::PadForge::Off));
            out.unwrap();
            assert!(multi_verify(&f, &wc, &group, &narg).is_err(), "{pad:?}: messages without the padding factor");
        }
        // False input claims, honest algorithm.
        let mut bad_w = wc.clone();
        bad_w.value += one();
        let (r, narg) = multi_prove(&f, &bad_w, &group);
        assert!(r.is_err() || multi_verify(&f, &bad_w, &group, &narg).is_err(), "false weighted claim");
        let mut bad_g = group.clone();
        bad_g[1].value += one();
        let (r, narg) = multi_prove(&f, &wc, &bad_g);
        assert!(r.is_err() || multi_verify(&f, &wc, &bad_g, &narg).is_err(), "false group claim");
        // The honest proof against the members in the other order (not deepest first: refused) and against a group whose
        // two trees are swapped.
        let (_, narg) = multi_prove(&f, &wc, &group);
        let members = [LockMember { planes: &f.planes, map: &f.map, claims: group.clone(), root: None }, LockMember::weighted(&f.mplanes, &f.mmap, &wc)];
        let (claims, maps, roots) = lockstep_list(&members);
        let mut v = jt::verifier(b"multi-lockstep", &narg);
        assert_eq!(verify_lockstep_multi(&mut v, &maps, &claims, &roots).err(), Some(Error::Reject("product tree group width")), "not deepest first");
        let swapped = vec![group[1].clone(), group[0].clone()];
        assert!(multi_verify(&f, &wc, &swapped, &narg).is_err());
        // A root weight over the wrong number of row variables is refused.
        let mut wide = wc.clone();
        wide.weight.terms[0].0.push(one());
        let members = [LockMember::weighted(&f.mplanes, &f.mmap, &wide), LockMember { planes: &f.planes, map: &f.map, claims: group.clone(), root: None }];
        let (claims, maps, roots) = lockstep_list(&members);
        let mut v = jt::verifier(b"multi-lockstep", &narg);
        assert_eq!(verify_lockstep_multi(&mut v, &maps, &claims, &roots).err(), Some(Error::Reject("product tree root weight arity")));
    }

    /// A program whose run visits body + 4 program counters: a straight line of `body` ADDIs run
    /// `iters` times (an odd body flips the cycle-pair parity every iteration), then EBREAK.
    fn straight_line(body: usize, iters: i32) -> Vec<u32> {
        use crate::rom::enc::{addi, bword, EBREAK};
        let mut w = vec![addi(5, 0, iters)];
        let top = w.len() as i32;
        w.extend((0..body).map(|k| {
            let r = 7 + (k % 20) as u32;
            addi(r, r, 1)
        }));
        w.push(addi(5, 5, -1));
        let here = w.len() as i32;
        w.push(bword(1, 4 * (top - here), 5, 0));
        w.push(EBREAK);
        w
    }

    /// Review test: trees over forged tails, padding-aware against
    /// `DENSE_PASSES` (the trees run on the calling thread): the honest halted tail, a nonzero
    /// constant tail address, a poison cycle inside it, a tail from chunk 0 and one that stops a
    /// chunk early; alphabets of 4, 8 and 16 bits (pair histograms, numbered or streamed pairs) and
    /// two trees batched. Same bytes, and every padding-aware proof verifies (its claims are those
    /// of the forged planes).
    #[test]
    fn review_w12_p2_trees_forged_tails() {
        let f = crate::testkit::fixture_words(11, crate::testkit::random_program(1217, (1 << 11) * 3 / 8));
        let pc: Vec<usize> = f.circuit.segments["c0.state.pc"].to_vec();
        assert!(pc.len() >= 16);
        let words = f.planes.words;
        let tail = f.planes.tail_chunks();
        assert!(tail.len() > 4 && tail.end == words);
        let mut cases: Vec<(&str, Planes)> = vec![("honest", f.planes.clone())];
        let mut g = f.planes.clone();
        for w in tail.clone() {
            for (k, &z) in pc.iter().enumerate() {
                *g.dense_word_mut(z, w) = if k % 3 != 1 { !0 } else { 0 };
            }
        }
        cases.push(("nonzero tail address", g.clone()));
        let mut h = g.clone();
        *h.dense_word_mut(pc[1], tail.start + tail.len() / 2) ^= 1 << 33;
        cases.push(("poison inside the tail", h));
        let mut a = g.clone();
        let last: Vec<u64> = a.dense_words()[(words - 1) * a.z_cols..].to_vec();
        for w in 0..words {
            for (y, &v) in last.iter().enumerate() {
                *a.dense_word_mut(y, w) = v;
            }
        }
        cases.push(("tail from chunk 0", a));
        let mut e = g.clone();
        *e.dense_word_mut(pc[0], words - 1) ^= 1 << 63;
        cases.push(("one chunk early", e));
        let mut rng = TestRng(1217);
        let mut proofs = 0;
        for (what, planes) in &cases {
            for bits in [&pc[0..4], &pc[2..10], &pc[0..16]] {
                let mk = |b: &[usize], rng: &mut TestRng| {
                    let (rho, point) = (rng.ks(b.len()), rng.ks(f.n));
                    EqAddrClaim { value: ra_value(planes, b, &rho, &point), bits: b.to_vec(), rho, point }
                };
                let w = bits.len();
                // A second tree of the same width (for 4 and 8 bits).
                let two = [mk(bits, &mut rng), mk(&pc[pc.len() - w.min(8)..], &mut rng)];
                for claims in if w <= 8 { vec![&two[..1], &two[..]] } else { vec![&two[..1]] } {
                    let run = |dense: bool| {
                        crate::witness::DENSE_PASSES.with(|d| d.set(dense));
                        let mut p = jt::prover(b"w12-p2-tree");
                        let out = prove_with(&mut p, planes, &f.map, claims, None, None, Pairs::new);
                        crate::witness::DENSE_PASSES.with(|d| d.set(false));
                        (out.map_err(|e| format!("{e:?}")), p.narg().to_vec())
                    };
                    let (pa, npa) = run(false);
                    let (de, nde) = run(true);
                    assert_eq!(pa.is_ok(), de.is_ok(), "{what}, {w} bits, {} trees", claims.len());
                    assert!(npa == nde, "{what}, {w} bits, {} trees: proof bytes", claims.len());
                    let out = pa.expect("proves");
                    let mut v = jt::verifier(b"w12-p2-tree", &npa);
                    assert_eq!(verify(&mut v, &f.map, claims).expect("verifies"), out, "{what}, {w} bits");
                    v.finish().unwrap();
                    proofs += 1;
                }
            }
            eprintln!("review_w12_p2 trees {what}: tail {:?} of {words}", planes.tail_chunks());
        }
        eprintln!("review_w12_p2_trees_forged_tails: {proofs} proofs, padding-aware = dense, all verify");
    }

    /// Wide alphabets of program counters: a 305-word loop (numbered pairs) and a 1503-word
    /// straight line (more than 2^NUMBERED_SLOT_BITS addresses: streamed). Each proof equals the
    /// streamed proof byte for byte, verifies, and its leaf claims match the oracle; a wrong claim
    /// is rejected.
    #[test]
    fn numbered_pairs_prove_the_streamed_bytes() {
        for (words, numbered) in [(straight_line(301, 3), true), (straight_line(1499, 1), false)] {
            let f = crate::testkit::fixture_words(11, words);
            let mut rng = TestRng(21);
            let pc: Vec<usize> = f.circuit.segments["c0.state.pc"][0..16].to_vec();
            assert_eq!(Pairs::numbered(&addresses(&f.planes, &pc), pc.len()).is_some(), numbered);
            let rho = rng.ks(pc.len());
            let point = rng.ks(f.n);
            let mut c = EqAddrClaim { value: ra_value(&f.planes, &pc, &rho, &point), bits: pc, rho, point };
            let run = |pairs: fn(&[u32], usize) -> Option<Pairs>, c: &EqAddrClaim| {
                let mut p = jt::prover(b"tree");
                let out = prove_with(&mut p, &f.planes, &f.map, std::slice::from_ref(c), None, None, pairs).expect("honest");
                (out, p.narg().to_vec())
            };
            let (out, narg) = run(Pairs::new, &c);
            let (out_s, narg_s) = run(|_, _| None, &c);
            assert_eq!((&out, &narg), (&out_s, &narg_s));
            let mut v = jt::verifier(b"tree", &narg);
            assert_eq!(verify(&mut v, &f.map, std::slice::from_ref(&c)).expect("verifies"), out);
            v.finish().unwrap();
            for (cl, &z) in out.iter().zip(&c.bits) {
                let (_, _, lw) = f.map.locate(z).unwrap();
                assert_eq!(cl.value, oracle_bit(&f, z, &cl.point[lw..]));
            }
            c.value += one();
            let mut v = jt::verifier(b"tree", &narg);
            assert!(verify(&mut v, &f.map, std::slice::from_ref(&c)).is_err());
        }
    }

    /// R6: a tree whose root claim has a general row weight (two scaled eq terms and a constant),
    /// on a 20-bit address (D = 32, 16-bit children as byte factors) and a 5-bit one (D = 8, byte
    /// tables): it verifies, its leaf claims match the oracle, and a wrong value, weight, address
    /// point or tampered proof is rejected.
    #[test]
    fn weighted_root_spans_two_chunks() {
        // n = 14: round 0 and the bind pass run over two CH = 4096-pair chunks. Review m3.
        let f = fixture(14, 43);
        let mut rng = TestRng(43);
        for seg in ["c0.ramaddr", "c0.ra1"] {
            let bits = f.circuit.segments[seg].clone();
            let rho = rng.ks(bits.len());
            let weight = RootWeight { terms: vec![(rng.ks(f.n), rng.k()), (rng.ks(f.n), rng.k())], constant: rng.k() };
            let ra = RaTables::new(&rho);
            let w = weight.table(f.n, one());
            let value = addresses(&f.planes, &bits).iter().zip(&w).fold(zero(), |a, (&x, &wu)| a + wu * ra.at(x));
            let c = WeightedAddrClaim { bits, rho, weight, n: f.n, value };
            let mut p = jt::prover(b"wroot");
            let pout = prove_weighted(&mut p, &f.planes, &f.map, &c).expect("honest");
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"wroot", &narg);
            let o = verify_weighted(&mut v, &f.map, &c).and_then(|o| v.finish().map(|_| o)).expect("verifies");
            assert_eq!(o, pout);
            for (cl, &z) in pout.iter().zip(&c.bits) {
                let (_, _, lw) = f.map.locate(z).unwrap();
                assert_eq!(cl.value, oracle_bit(&f, z, &cl.point[lw..]), "{seg}");
            }
        }
    }

    /// `cubic_sum` and `fold3_cubic` against `cubic` and the scalar bind, at lengths around the
    /// eight-wide x86 body (run on x86-64 with AVX-512 + VPCLMULQDQ to test the vector kernels), with
    /// and without the message and non-temporal stores.
    #[test]
    fn cubic_kernels_match_the_scalar_definitions() {
        let mut rng = TestRng(47);
        for len in [1usize, 2, 3, 7, 8, 9, 16, 4100] {
            let src: [Vec<K>; 3] = std::array::from_fn(|_| rng.ks(2 * len));
            let r = rng.k();
            let bound: [Vec<K>; 3] = std::array::from_fn(|t| (0..len).map(|i| src[t][2 * i] + r * (src[t][2 * i] + src[t][2 * i + 1])).collect());
            let pairs = |t: &[Vec<K>; 3], m: usize| (0..m / 2).fold([zero(); 3], |a, p| add3(a, cubic([t[0][2 * p], t[0][2 * p + 1]], [t[1][2 * p], t[1][2 * p + 1]], [t[2][2 * p], t[2][2 * p + 1]])));
            assert_eq!(cubic_sum(&src[0], &src[1], &src[2]), pairs(&src, 2 * len), "cubic_sum len {len}");
            for (msg, nt) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut dst: [Vec<K>; 3] = std::array::from_fn(|_| rng.ks(len));
                let [a, b, c] = &mut dst;
                let got = fold3_cubic([&src[0], &src[1], &src[2]], [a, b, c], r, nt, msg);
                assert_eq!(dst, bound, "fold3_cubic outputs len {len} msg {msg} nt {nt}");
                assert_eq!(got, if msg { pairs(&bound, len) } else { [zero(); 3] }, "fold3_cubic message len {len} msg {msg} nt {nt}");
            }
        }
    }

    #[test]
    fn weighted_root_matches_the_oracle_and_rejects_forgeries() {
        let f = fixture(9, 41);
        let mut rng = TestRng(41);
        for seg in ["c0.ramaddr", "c0.ra1"] {
            let bits = f.circuit.segments[seg].clone();
            let rho = rng.ks(bits.len());
            let weight = RootWeight { terms: vec![(rng.ks(f.n), rng.k()), (rng.ks(f.n), rng.k())], constant: rng.k() };
            let ra = RaTables::new(&rho);
            let w = weight.table(f.n, one());
            assert_eq!(w[5], weight.eval(&(0..f.n).map(|i| K::from_raw((5 >> i) & 1)).collect::<Vec<_>>()));
            let value = addresses(&f.planes, &bits).iter().zip(&w).fold(zero(), |a, (&x, &wu)| a + wu * ra.at(x));
            let c = WeightedAddrClaim { bits, rho, weight, n: f.n, value };
            let mut p = jt::prover(b"wroot");
            let pout = prove_weighted(&mut p, &f.planes, &f.map, &c).expect("honest");
            let narg = p.narg().to_vec();
            let run = |c: &WeightedAddrClaim, narg: &[u8]| {
                let mut v = jt::verifier(b"wroot", narg);
                verify_weighted(&mut v, &f.map, c).and_then(|o| v.finish().map(|_| o))
            };
            assert_eq!(run(&c, &narg).expect("verifies"), pout);
            for (cl, &z) in pout.iter().zip(&c.bits) {
                let (_, _, lw) = f.map.locate(z).unwrap();
                assert_eq!(cl.value, oracle_bit(&f, z, &cl.point[lw..]), "{seg}");
            }
            let mut forged: Vec<(&str, WeightedAddrClaim)> = Vec::new();
            let mut e = c.clone();
            e.value += one();
            forged.push(("value", e));
            let mut e = c.clone();
            e.weight.constant += one();
            forged.push(("constant", e));
            let mut e = c.clone();
            e.weight.terms[1].1 += one();
            forged.push(("scale", e));
            let mut e = c.clone();
            e.weight.terms[0].0[3] += one();
            forged.push(("term point", e));
            let mut e = c.clone();
            e.rho[1] += one();
            forged.push(("rho", e));
            for (what, e) in forged {
                assert!(run(&e, &narg).is_err(), "{seg}: forged {what} accepted");
            }
            for pos in (0..narg.len()).step_by(97) {
                let mut bad = narg.clone();
                bad[pos] ^= 2;
                if let Ok(o) = run(&c, &bad) {
                    assert_ne!(o, pout, "{seg}: tampered byte {pos} kept the leaf claims");
                }
            }
            // Review T4: weights that are not the claimed one, in shapes the verifier must refuse
            // without panicking: a duplicated term, an extra term, the constant moved into a term
            // (scale c on a fresh point), and a term of the wrong arity.
            let mut shaped: Vec<(&str, WeightedAddrClaim)> = Vec::new();
            let mut e = c.clone();
            e.weight.terms.push(e.weight.terms[0].clone());
            shaped.push(("duplicated term", e));
            let mut e = c.clone();
            e.weight.terms.push((rng.ks(f.n), rng.k()));
            shaped.push(("extra term", e));
            let mut e = c.clone();
            let k = e.weight.constant;
            e.weight.constant = zero();
            e.weight.terms.push((rng.ks(f.n), k));
            shaped.push(("constant moved into a term", e));
            let mut e = c.clone();
            e.weight.terms[1].0.pop();
            shaped.push(("term of the wrong arity", e));
            for (what, e) in shaped {
                let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&e, &narg)));
                assert!(matches!(got, Ok(Err(_))), "{seg}: {what} not rejected with an error");
            }
        }
    }

    #[test]
    fn numbered_pairs_index_every_cycle_pair() {
        let mut rng = TestRng(3);
        let mut draw = |k: usize| rng.next_u64() as usize % k;
        // 600 addresses below 2^14; 2^16 cycle pairs drawn from 3000 address pairs.
        let alphabet: Vec<u32> = (0..600).map(|_| draw(1 << 14) as u32).collect();
        let pairs: Vec<[u32; 2]> = (0..3000).map(|_| [alphabet[draw(600)], alphabet[draw(600)]]).collect();
        let addr: Vec<u32> = (0..1 << 16).flat_map(|_| pairs[draw(3000)]).collect();
        let pr = Pairs::numbered(&addr, 14).expect("few addresses and pairs");
        let Pairs::Numbered { id, addrs, .. } = &pr else { panic!("numbered") };
        let distinct: std::collections::BTreeSet<(u32, u32)> = addr.chunks(2).map(|p| (p[0], p[1])).collect();
        assert_eq!(pr.count(), distinct.len());
        let want: std::collections::BTreeSet<u32> = addr.iter().copied().collect();
        assert_eq!(**addrs, want.into_iter().collect::<Vec<_>>());
        for (j, &p) in id.iter().enumerate() {
            let (s0, s1) = pr.slots(p as usize);
            assert_eq!([pr.addr_of(s0), pr.addr_of(s1)], [addr[2 * j], addr[2 * j + 1]], "pair {j}");
        }
        // Too many addresses (2^11), or too many pairs (2^17 random pairs of 1000 addresses).
        let wide: Vec<u32> = (0..2 << NUMBERED_SLOT_BITS).collect();
        assert!(Pairs::numbered(&wide, 14).is_none());
        let many: Vec<u32> = (0..2 << 17).map(|_| draw(1000) as u32).collect();
        assert!(Pairs::numbered(&many, 14).is_none());
    }

    /// The honest τ map (ascending, padding at the maximum), the same with zeros anywhere, and two
    /// unsorted variants (a decrease inside a check chunk and across chunks): the sortedness check
    /// and the groups agree with the radix sort.
    #[test]
    fn sorted_addresses_group_like_the_radix_sort() {
        let mut rng = TestRng(8);
        let n = 1usize << 18;
        let mut a = 1u32;
        let sorted: Vec<u32> = (0..n)
            .map(|u| {
                if rng.next_u64() % 4 == 0 {
                    a += 1 + (rng.next_u64() % 3) as u32;
                }
                if u < n - n / 8 { a } else { 1 << 20 }
            })
            .collect();
        let mut zeros = sorted.clone();
        for u in (0..n).step_by(7) {
            zeros[u] = 0;
        }
        let mut inside = zeros.clone();
        inside[1002] = inside[1003] + 5;
        let mut across = sorted.clone();
        across[1 << 16] = 1;
        for (x, want) in [(&sorted, true), (&zeros, true), (&inside, false), (&across, false), (&vec![0u32; 100], true)] {
            assert_eq!(nonzero_sorted(x), want);
            let (g, r) = (AddrGroups::new(x), AddrGroups::by_radix_sort(x, x.contains(&0)));
            assert_eq!((&g.order, &g.groups, g.big, &*g.addrs), (&r.order, &r.groups, r.big, &*r.addrs));
        }
    }

    #[test]
    fn radix_sort_matches_a_comparison_sort() {
        let mut rng = TestRng(77);
        for (n, bits) in [(1usize, 0usize), (1000, 1), (5000, 13), (70000, 20), (4096, 32)] {
            let addr: Vec<u32> = (0..n).map(|_| (rng.next_u64() & ((1u64 << bits) - 1)) as u32).collect();
            let mut want: Vec<u64> = addr.iter().enumerate().map(|(u, &a)| (a as u64) << 32 | u as u64).collect();
            want.sort_unstable();
            let b = 32 - addr.iter().fold(0, |a, &x| a | x).leading_zeros() as usize;
            assert_eq!(radix_sort_by_address(&addr, b), want, "n={n} bits={bits}");
        }
    }

    #[test]
    fn wrong_claim_or_tampered_proof_is_rejected() {
        let f = fixture(8, 32);
        let mut rng = TestRng(9);
        let mut cs = vec![claim(&f, "c0.ra1", &mut rng), claim(&f, "c0.wa", &mut rng)];
        let mut p = jt::prover(b"tree");
        prove(&mut p, &f.planes, &f.map, &cs).unwrap();
        let narg = p.narg().to_vec();
        // Wrong input value.
        cs[1].value += one();
        let mut v = jt::verifier(b"tree", &narg);
        assert!(verify(&mut v, &f.map, &cs).is_err());
        cs[1].value += one();
        // Tampered bytes: rejected, or the leaf claims change (caught by Mosaic).
        let honest = {
            let mut v = jt::verifier(b"tree", &narg);
            verify(&mut v, &f.map, &cs).unwrap()
        };
        for pos in (0..narg.len()).step_by(5) {
            let mut bad = narg.clone();
            bad[pos] ^= 4;
            let mut v = jt::verifier(b"tree", &bad);
            if let Ok(o) = verify(&mut v, &f.map, &cs) {
                assert_ne!(o, honest);
            }
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
    fn false_ra_claim_cannot_produce_true_leaf_claims() {
        // A prover asserting a false RA value must either be rejected or end in a false leaf claim.
        let f = fixture(8, 33);
        let mut rng = TestRng(10);
        let mut c = claim(&f, "c0.ramaddr", &mut rng);
        c.value += K::from_raw(5);
        let mut p = jt::prover(b"tree");
        // The honest prover cannot prove a false claim (gruen derives q(1) from the claim).
        let res = prove(&mut p, &f.planes, &f.map, std::slice::from_ref(&c));
        if res.is_ok() {
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"tree", &narg);
            match verify(&mut v, &f.map, std::slice::from_ref(&c)) {
                Err(_) => {}
                Ok(o) => {
                    let any_false = o.iter().zip(&c.bits).any(|(cl, &z)| {
                        let (_, _, k) = f.map.locate(z).unwrap();
                        cl.value != oracle_bit(&f, z, &cl.point[k..])
                    });
                    assert!(any_false);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the base protocol: merge claims on the same RA function (same bits and rho) at different cycle points into
// one claim before the trees: one degree-2 sumcheck over u of W(u) RA(u), W = sum_c g_c eq(r_c, u)
// (g_0 = 1), ending at r*; the prover sends RA~(r*).
// ---------------------------------------------------------------------------------------------

fn same_function(a: &EqAddrClaim, b: &EqAddrClaim) -> bool {
    a.bits == b.bits && a.rho == b.rho
}

/// Group indices of claims on the same function, first-occurrence order. Rejects an empty list,
/// rho not as long as the bits, and a group whose cycle points differ in length.
fn merge_groups(claims: &[EqAddrClaim]) -> Result<Vec<Vec<usize>>> {
    if claims.is_empty() {
        return Err(Error::Reject("tree merge claim list empty"));
    }
    if claims.iter().any(|c| c.rho.len() != c.bits.len()) {
        return Err(Error::Reject("tree merge claim arity"));
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, c) in claims.iter().enumerate() {
        match groups.iter_mut().find(|g| same_function(&claims[g[0]], c)) {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    if groups.iter().any(|g| g.iter().any(|&i| claims[i].point.len() != claims[g[0]].point.len())) {
        return Err(Error::Reject("tree merge cycle arity"));
    }
    Ok(groups)
}

/// RA_rho(a) = prod_t eq(rho_t, a_t) via 8-bit chunk product tables.
struct RaTables {
    chunks: Vec<Vec<K>>,
}

impl RaTables {
    fn new(rho: &[K]) -> Self {
        let d = rho.len();
        let chunks = (0..d.div_ceil(8))
            .map(|c| {
                let lo = 8 * c;
                let w = (d - lo).min(8);
                (0..1usize << w).map(|m| (0..w).fold(one(), |acc, k| acc * if (m >> k) & 1 == 1 { rho[lo + k] } else { one() + rho[lo + k] })).collect()
            })
            .collect();
        RaTables { chunks }
    }

    #[inline]
    fn at(&self, a: u32) -> K {
        let v = |c: usize| self.chunks[c][((a >> (8 * c)) as usize) & (self.chunks[c].len() - 1)];
        match self.chunks.len() {
            0 => one(),
            len => (1..len).fold(v(0), |p, c| p * v(c)),
        }
    }
}

const G_MERGE: u32 = 1; // degree 2: loss 2


/// Merge sumcheck per group: sum_c g_c eq(r_c, u) RA(u) (degree 2), one batch instance per claim
/// sharing the single table RA; the first round streams RA from the addresses.
pub fn merge_prove<P: ProverTr>(tr: &mut P, planes: &Planes, claims: &[EqAddrClaim]) -> Result<Vec<EqAddrClaim>> {
    let mut out = Vec::new();
    for g in merge_groups(claims)? {
        if g.len() == 1 {
            out.push(claims[g[0]].clone());
            continue;
        }
        let _sp = crate::timing::span("tree.merge");
        tr.grind(0);
        let gm = tr.challenges(g.len() - 1);
        let n = claims[g[0]].point.len();
        let first = &claims[g[0]];
        let addr = addresses(planes, &first.bits);
        let ra = RaTables::new(&first.rho);
        // RA at address 0 (every cycle without a memory access), computed once.
        let ra0 = ra.at(0);
        let ra_at = |a: u32| if a == 0 { ra0 } else { ra.at(a) };
        let mut insts: Vec<crate::sumcheck::ProductInst> = g
            .iter()
            .enumerate()
            .map(|(c, &i)| crate::sumcheck::ProductInst { tau: claims[i].point.clone(), coef: if c == 0 { one() } else { gm[c - 1] }, claim: claims[i].value, pi: one(), prods: vec![], lin: vec![0] })
            .collect();
        let ni = insts.len();
        let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[1..]).collect();
        // Padding-aware: the cycle pairs of the planes' tail chunks.
        let tail = planes.tail_chunks();
        let tail2 = 32 * tail.start..32 * tail.end;
        let fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
            for (k, row) in out.chunks_exact_mut(ni).enumerate() {
                row.fill(ra_at(addr[2 * (j0 + k)]));
            }
        };
        let tv = tail_values(&tail2, ni, &fill);
        let (q, _) = crate::sumcheck::eq_pass_tail(&rests, 1, 1 << (n - 1), &mut [], 0, (!tv.is_empty()).then(|| crate::sumcheck::PassTail { pairs: tail2.clone(), vals: &tv }), fill);
        let polys: Vec<Vec<K>> = insts.iter().zip(&q).map(|(i, &q0)| gruen_coeffs(i.claim, i.pi, i.tau[0], q0, &[])).collect::<Result<_>>()?;
        let mut total = vec![zero(); 3];
        for (inst, s) in insts.iter().zip(&polys) {
            for (k, &c) in s.iter().enumerate() {
                total[k] += inst.coef * c;
            }
        }
        let r0 = prove_round(tr, &total, G_MERGE);
        for (inst, s) in insts.iter_mut().zip(&polys) {
            inst.claim = poly_eval(s, r0);
            inst.pi *= eq1(inst.tau[0], r0);
        }
        let mut batch = crate::sumcheck::ProductBatch::produce_live(
            1,
            n - 1,
            insts,
            1,
            (Vec::new(), Vec::new()),
            |p0, rows| {
                for (k, o) in rows.iter_mut().enumerate() {
                    let i = p0 + k;
                    // Equal addresses bind to their common value.
                    let a0 = ra_at(addr[2 * i]);
                    *o = if addr[2 * i] == addr[2 * i + 1] { a0 } else { a0 + r0 * (a0 + ra_at(addr[2 * i + 1])) }.to_raw();
                }
            },
            tail2,
        )
        .with_degree(2);
        let mut pt = vec![r0];
        pt.extend(batch.prove_rounds(tr, G_MERGE)?);
        let raf = batch.finals()[0];
        tr.send(&[raf]);
        out.push(EqAddrClaim { bits: first.bits.clone(), rho: first.rho.clone(), point: pt, value: raf });
        crate::pool::give(addr);
    }
    Ok(out)
}

pub fn merge_verify<V: VerifierTr>(tr: &mut V, claims: &[EqAddrClaim]) -> Result<Vec<EqAddrClaim>> {
    let mut out = Vec::new();
    for g in merge_groups(claims)? {
        if g.len() == 1 {
            out.push(claims[g[0]].clone());
            continue;
        }
        let n = claims[g[0]].point.len();
        tr.check_grind(0)?;
        let gm = tr.challenges(g.len() - 1);
        let claim = g.iter().enumerate().fold(zero(), |a, (c, &i)| a + if c == 0 { claims[i].value } else { gm[c - 1] * claims[i].value });
        let (pt, fin) = verify_rounds(tr, claim, n, 2, G_MERGE)?;
        let raf = tr.recv(1)?[0];
        let w = g.iter().enumerate().fold(zero(), |a, (c, &i)| a + if c == 0 { eq_eval(&claims[i].point, &pt) } else { gm[c - 1] * eq_eval(&claims[i].point, &pt) });
        if fin != w * raf {
            return Err(Error::Reject("tree merge final check"));
        }
        let first = &claims[g[0]];
        out.push(EqAddrClaim { bits: first.bits.clone(), rho: first.rho.clone(), point: pt, value: raf });
    }
    Ok(out)
}

#[cfg(test)]
mod merge_tests {
    use super::*;
    use crate::testkit::fixture;

    /// A two-point root weight proved with one instance per eq term (`prove_weighted_points`) gives the bytes of the
    /// weight-table root (`prove_weighted`), and the verifier accepts it; with and without a padding tail.
    #[test]
    fn weighted_points_match_the_weighted_root() {
        for (f, seed) in [(fixture(10, 112), 112u64), (crate::testkit::fixture_words(12, crate::testkit::random_program(9, 1 << 10)), 9)] {
            let mut rng = TestRng(seed);
            let bits = f.circuit.segments["c0.ramaddr"].clone();
            let rho = rng.ks(bits.len());
            let (p0, p1, gamma) = (rng.ks(f.n), rng.ks(f.n), rng.k());
            let (v0, v1) = (ra_value(&f.planes, &bits, &rho, &p0), ra_value(&f.planes, &bits, &rho, &p1));
            let claim = WeightedAddrClaim { bits: bits.clone(), rho, weight: RootWeight { terms: vec![(p0, one()), (p1, gamma)], constant: zero() }, n: f.n, value: v0 + gamma * v1 };
            let mut a = jt::prover(b"wpoints");
            let oa = prove_weighted(&mut a, &f.planes, &f.map, &claim).unwrap();
            let mut b = jt::prover(b"wpoints");
            let ob = prove_weighted_points(&mut b, &f.planes, &f.map, &claim, &[v0, v1]).unwrap();
            assert!(a.narg() == b.narg(), "the bytes of the weighted root");
            assert_eq!(oa, ob);
            let mut v = jt::verifier(b"wpoints", b.narg());
            assert_eq!(verify_weighted(&mut v, &f.map, &claim).unwrap(), ob);
            v.finish().unwrap();
        }
    }

    #[test]
    fn merge_two_points_roundtrip_and_true() {
        let f = fixture(9, 111);
        let mut rng = TestRng(111);
        let bits = f.circuit.segments["c0.ramaddr"].clone();
        let rho = rng.ks(bits.len());
        let mk = |pt: Vec<K>| EqAddrClaim { bits: bits.clone(), rho: rho.clone(), value: ra_value(&f.planes, &bits, &rho, &pt), point: pt };
        let claims = vec![mk(rng.ks(f.n)), mk(rng.ks(f.n))];
        let mut p = jt::prover(b"merge");
        let po = merge_prove(&mut p, &f.planes, &claims).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"merge", &narg);
        let vo = merge_verify(&mut v, &claims).unwrap();
        v.finish().unwrap();
        assert_eq!(po, vo);
        assert_eq!(vo.len(), 1);
        assert_eq!(vo[0].value, ra_value(&f.planes, &bits, &rho, &vo[0].point));
        let mut bad = claims.clone();
        bad[1].value += one();
        let mut v = jt::verifier(b"merge", &narg);
        assert!(merge_verify(&mut v, &bad).is_err());
    }
}
