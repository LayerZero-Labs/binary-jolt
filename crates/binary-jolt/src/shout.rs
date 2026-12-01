//! Shout over the public micro-ROM (README 5.8).
//!
//! ROM_b(k, f): k in {0,1}^16 (the RV64IMAC protocol: row k = the halfword table's row at byte PC k, [`Rom::rv64imac`];
//! odd rows are zero outside the A sequences), f a column of ROM block b. The RV64IMAC protocol splits the 212 W bits,
//! in schema order, into the unpadded blocks virtual.rom0 (W bits 0..127), rom1 (128..191), rom2
//! (192..195) and rom3 (`mop`, 196..211); their widths come from the layout. Selector groups q_kind
//! (8), q_ld (8) and q_st (4). Address a(t) = D.pc(t, bits 0..15), RA(k, t) = eq(k, a(t)).
//! Claims i, in the caller's (pool) order: a nonempty list of claims on rom0..rom3, Q_kind, Q_ld,
//! Q_st, each at (eta_i, r_ti). With W(k, t) = sum_i gamma_i eq(r_ti, t) Val_i(k),
//! Val_i(k) = sum_f eq(eta_i, f) ROM_i(k, f), the sumcheck sum_{k,t} RA(k, t) W(k, t) runs over k
//! (16 rounds, degree 2; 14 in BitZ) then t (n rounds, degree 2). The prover sends RA(r_k, r'_t),
//! discharged by a product tree on pc bits 0..15. The prover groups claims that share a cycle point
//! (one eq table each); the proof bytes are those of the per-claim sum.

use crate::circuit::Circuit;
use crate::eq::{eq_eval, eq_table, eq_table_par, ByteTables};
use crate::protocol::*;
use crate::rom::{Rom, RomRow, W_FIELDS};
use crate::witness::Planes;
use rayon::prelude::*;

/// Address rounds: the fetch index pc[0:16] (the RV64IMAC protocol; pc[2:16] in BitZ).
pub const ADDR_BITS: usize = 16;
const G_ROUND: u32 = 1; // loss 2

/// Which table a claim reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Table {
    /// ROM block b (0: 128 columns, 1: 64, 2: 4, 3: 16).
    Rom(usize),
    Kind,
    Ld,
    St,
}

impl Table {
    fn of(seg: Segment) -> Option<Table> {
        Some(match seg {
            Segment::Rom0 => Table::Rom(0),
            Segment::Rom1 => Table::Rom(1),
            Segment::Rom2 => Table::Rom(2),
            Segment::Rom3 => Table::Rom(3),
            Segment::QKind => Table::Kind,
            Segment::QLd => Table::Ld,
            Segment::QSt => Table::St,
            _ => return None,
        })
    }
    /// Log width of the claim's word: the ROM block's from the layout, 3 or 2 for the selectors.
    fn vars(self, cols: &RomColumns) -> usize {
        match self {
            Table::Rom(b) => cols.block_vars[b],
            Table::Kind | Table::Ld => 3,
            Table::St => 2,
        }
    }
}

/// Column map of the virtual.rom0..rom3 blocks: (field, bit) -> (block, f), in W_FIELDS order.
pub struct RomColumns {
    /// (field index into W_FIELDS, bit, block, f)
    cols: Vec<(usize, u32, usize, usize)>,
    /// log2 of each ROM block's size (its claims' word variables).
    block_vars: [usize; 4],
}

/// M-extension (M2): rom3 holds the 16 mop columns (W bits 196..211 in the RV64IMAC protocol).
const ROM_BLOCKS: [&str; 4] = ["virtual.rom0", "virtual.rom1", "virtual.rom2", "virtual.rom3"];

impl RomColumns {
    /// Panics unless the W bits fill the ROM blocks exactly: every block is a power of two of at
    /// most 256 columns, its used columns are W bits at offsets 0..used, and no offset repeats.
    pub fn new(c: &Circuit) -> Self {
        let blks: Vec<_> = ROM_BLOCKS.iter().map(|n| c.blocks.iter().find(|b| b.name == *n).expect("rom block")).collect();
        let mut cols = Vec::new();
        for (fi, (_, name, width)) in W_FIELDS.iter().enumerate() {
            let zs = &c.segments[&format!("c0.rom.{name}")];
            assert_eq!(zs.len() as u32, *width, "rom field {name}");
            for (b, &z) in zs.iter().enumerate() {
                let (bi, blk) = blks.iter().enumerate().find(|(_, blk)| z >= blk.base && z < blk.base + blk.size).expect("rom column in a rom block");
                cols.push((fi, b as u32, bi, z - blk.base));
            }
        }
        let block_vars = std::array::from_fn(|bi| {
            let blk = blks[bi];
            assert!(blk.size.is_power_of_two() && blk.size <= 256, "{}: size {}", blk.name, blk.size);
            let mut offsets: Vec<usize> = cols.iter().filter(|x| x.2 == bi).map(|x| x.3).collect();
            offsets.sort_unstable();
            assert!(offsets.iter().copied().eq(0..blk.columns.len()), "{}: W bits fill offsets 0..{}", blk.name, blk.columns.len());
            blk.size.trailing_zeros() as usize
        });
        RomColumns { cols, block_vars }
    }

    /// The bit vector of ROM block `block` for a row: bit f set iff ROM_block(k, f) = 1.
    pub fn row_bits(&self, row: &RomRow, block: usize) -> [u64; 4] {
        let vals = row.w_fields();
        let mut out = [0u64; 4];
        for &(fi, b, bi, f) in &self.cols {
            if bi == block && (vals[fi] >> b) & 1 == 1 {
                out[f / 64] |= 1 << (f % 64);
            }
        }
        out
    }
}

/// The bit vectors of every ROM row for each ROM block and selector group, computed once for all
/// claims of a table (prover; `val_table` per claim gives the same values).
struct RowBits {
    /// Per row: the bit vectors of ROM blocks 0..3 (`RomColumns::row_bits`); zero for the odd rows
    /// outside the A sequences, which `ByteTables::sum_bits` skips.
    rom: Vec<[[u64; 4]; 4]>,
    /// Per row: the q_kind, q_ld and q_st selector bits.
    sel: Vec<[u8; 3]>,
}

impl RowBits {
    fn new(rom: &Rom, cols: &RomColumns) -> Self {
        let (bits, sel) = rom
            .rows()
            .par_iter()
            .map(|row| {
                let mut out = [[0u64; 4]; 4];
                if *row == RomRow::default() {
                    // The odd rows outside the A sequences (half the table): zero bits and selectors.
                    return (out, [0; 3]);
                }
                let vals = row.w_fields();
                for &(fi, b, bi, f) in &cols.cols {
                    if (vals[fi] >> b) & 1 == 1 {
                        out[bi][f / 64] |= 1 << (f % 64);
                    }
                }
                let (kind, st, ld) = row.selectors();
                (out, [kind, ld, st])
            })
            .unzip();
        RowBits { rom: bits, sel }
    }

    fn val_table(&self, tab: Table, eta: &[K]) -> Vec<K> {
        let bt = ByteTables::new(&eq_table(eta));
        let sel = |i: usize| self.sel.par_iter().map(|s| bt.sum_bits(&[s[i] as u64])).collect();
        match tab {
            Table::Rom(b) => self.rom.par_iter().map(|w| bt.sum_bits(&w[b])).collect(),
            Table::Kind => sel(0),
            Table::Ld => sel(1),
            Table::St => sel(2),
        }
    }
}

struct Parsed {
    tabs: Vec<Table>,
    etas: Vec<Vec<K>>,
    points: Vec<Vec<K>>,
    values: Vec<K>,
}

fn parse(inputs: &[Claim], n: usize, cols: &RomColumns) -> Result<Parsed> {
    if inputs.is_empty() {
        return Err(Error::Reject("shout claim list empty"));
    }
    let mut p = Parsed { tabs: vec![], etas: vec![], points: vec![], values: vec![] };
    for c in inputs {
        let Poly::Virtual(seg) = c.poly else { return Err(Error::Reject("shout input not virtual")) };
        let tab = Table::of(seg).ok_or(Error::Reject("shout input segment"))?;
        let vars = tab.vars(cols);
        if c.point.len() != vars + n {
            return Err(Error::Reject("shout claim arity"));
        }
        let (eta, t) = c.point.split_at(vars);
        p.tabs.push(tab);
        p.etas.push(eta.to_vec());
        p.points.push(t.to_vec());
        p.values.push(c.value);
    }
    Ok(p)
}

/// The z columns of the fetch index pc[0:16] (the RV64IMAC protocol), low bit first.
fn fetch_bits(c: &Circuit) -> Vec<usize> {
    let pc = &c.segments[crate::columns::roles::PC];
    assert_eq!(pc.len(), ADDR_BITS, "the fetch index is the whole 16-bit PC");
    pc.clone()
}

/// Packed fetch addresses a(t) = pc[0:16] from the committed pc columns (`tree::addresses`: the
/// planes' tail chunks get their one address without a read).
fn fetch_addresses(c: &Circuit, planes: &Planes) -> (Vec<usize>, Vec<u32>) {
    let bits = fetch_bits(c);
    let out = crate::tree::addresses(planes, &bits);
    (bits, out)
}

/// Address histograms of the cycle pairs by parity, for several eq points h_g at once: per point,
/// [F_even, F_odd] with F_even(k) = sum_j eq(h_g, j) [a(2j) = k] and F_odd(k) = sum_j eq(h_g, j)
/// [a(2j + 1) = k], over the 2^len(h) pairs j. eq is split at 10 variables: within a block of
/// pairs (one high coordinate) the low eq values of every point are summed into local buckets of
/// the cells touched (first-touch slots), then each touched bucket is scaled once per point.
/// Each part's buckets start as zeroed pages and it records the buckets it touched, so only those
/// are summed: a program reaches few of the 2^17 (parity, PC) buckets. Padding-aware: the pairs
/// from `tail` on have both cycles at the last cycle's address (a halted tail; `tail` = the pair
/// count without one); the blocks of them are not read, and their eq mass goes to both of that
/// address's buckets.
fn parity_histograms(addr: &[u32], hs: &[&[K]], tail: usize) -> Vec<[Vec<K>; 2]> {
    // Zeroed pages from the allocator (faulted only where written).
    let zeroed = |len: usize| -> Vec<K> { <K as crate::pool::Pooled>::from_raw(vec![0u128; len]) };
    let (kk, ng) = (1usize << ADDR_BITS, hs.len());
    let vars = hs[0].len();
    assert!(addr.len() == 2 << vars && hs.iter().all(|h| h.len() == vars));
    let s = vars.min(10);
    let los: Vec<Vec<K>> = hs.iter().map(|h| eq_table(&h[..s])).collect();
    let his: Vec<Vec<K>> = hs.iter().map(|h| eq_table_par(&h[s..])).collect();
    let (all, blk) = (his[0].len(), 2 << s);
    // The blocks with a pair before the tail's.
    let nblk = tail.div_ceil(blk / 2).min(all);
    let parts = nblk.clamp(1, rayon::current_num_threads());
    let per = nblk.div_ceil(parts).max(1);
    // Per part: buckets (parity kk + cell) x point, and the touched buckets as a bit set.
    let tables: Vec<(Vec<K>, Vec<u64>)> = (0..nblk.div_ceil(per))
        .into_par_iter()
        .map(|part| {
            let mut f = zeroed(2 * kk * ng);
            let mut seen = vec![0u64; 2 * kk / 64];
            let mut local = vec![zero(); blk * ng];
            // `mark[k]`: the block that last touched bucket k, plus one; `slot[k]`: its local slot.
            let (mut mark, mut slot) = (vec![0u32; 2 * kk], vec![0u32; 2 * kk]);
            let mut touched: Vec<u32> = Vec::with_capacity(blk);
            for b in part * per..((part + 1) * per).min(nblk) {
                let tag = b as u32 + 1;
                touched.clear();
                for (l, pair) in addr[b * blk..(b + 1) * blk].chunks_exact(2).enumerate() {
                    for (par, &a) in pair.iter().enumerate() {
                        let k = par * kk + a as usize;
                        let sl = if mark[k] == tag {
                            slot[k] as usize
                        } else {
                            mark[k] = tag;
                            slot[k] = touched.len() as u32;
                            touched.push(k as u32);
                            local[(touched.len() - 1) * ng..touched.len() * ng].fill(zero());
                            touched.len() - 1
                        };
                        for (x, lo) in local[sl * ng..(sl + 1) * ng].iter_mut().zip(&los) {
                            *x += lo[l];
                        }
                    }
                }
                for (sl, &k) in touched.iter().enumerate() {
                    seen[k as usize / 64] |= 1 << (k % 64);
                    for g in 0..ng {
                        f[k as usize * ng + g] += his[g][b] * local[sl * ng + g];
                    }
                }
            }
            (f, seen)
        })
        .collect();
    let mut seen = vec![0u64; 2 * kk / 64];
    for (_, s) in &tables {
        seen.iter_mut().zip(s).for_each(|(a, &b)| *a |= b);
    }
    let buckets: Vec<usize> = seen.iter().enumerate().flat_map(|(w, &m)| (0..64).filter(move |i| m >> i & 1 == 1).map(move |i| 64 * w + i)).collect();
    let tables = &tables;
    let sums: Vec<K> = buckets.par_iter().with_min_len(1 << 6).flat_map_iter(|&k| (0..ng).map(move |g| tables.iter().fold(zero(), |a, t| a + t.0[k * ng + g]))).collect();
    let mut out: Vec<[Vec<K>; 2]> = (0..ng).map(|_| [zeroed(kk), zeroed(kk)]).collect();
    for (i, &k) in buckets.iter().enumerate() {
        for (g, o) in out.iter_mut().enumerate() {
            o[k / kk][k % kk] = sums[i * ng + g];
        }
    }
    if nblk < all {
        let a = addr[addr.len() - 1] as usize;
        for (o, hi) in out.iter_mut().zip(&his) {
            let mass = crate::eq::hole_mass(hi, nblk..all);
            o[0][a] += mass;
            o[1][a] += mass;
        }
    }
    out
}

pub struct ShoutOut {
    pub ra: EqAddrClaim,
}

pub fn prove<P: ProverTr>(tr: &mut P, c: &Circuit, rom: &Rom, planes: &Planes, n: usize, inputs: &[Claim]) -> Result<ShoutOut> {
    Ok(prove_keeping_addresses(tr, c, rom, planes, n, inputs)?.0)
}

/// [`prove`], also returning the per-cycle program-counter addresses of the RA claim's bits (the
/// `ra.bits` of every cycle, packed as `tree::prove_at` takes them), which the fetch pass gathered.
pub fn prove_keeping_addresses<P: ProverTr>(tr: &mut P, c: &Circuit, rom: &Rom, planes: &Planes, n: usize, inputs: &[Claim]) -> Result<(ShoutOut, Vec<u32>)> {
    let cols = RomColumns::new(c);
    let p = parse(inputs, n, &cols)?;
    if rom.rows().len() != 1 << ADDR_BITS {
        return Err(Error::Witness("shout table size"));
    }
    tr.grind(0);
    let gamma = tr.challenges(p.tabs.len());
    let mut _ph = crate::timing::span("shout.fetch");
    let (pc_bits, addr) = fetch_addresses(c, planes);
    // Padding-aware: the cycle pairs from `tail` on are the planes' constant tail (one fetch
    // address), when it runs to the end of the trace (else none: an M image's last chunk differs).
    let tail = {
        let t = planes.tail_chunks();
        if !t.is_empty() && t.end == planes.words { 32 * t.start } else { 1 << (n - 1) }
    };
    let kk = 1usize << ADDR_BITS;
    // Claims sharing a cycle point share F: group them, with Val_g(k) = sum_{i in g} gamma_i Val_i(k)
    // (same polynomial as the per-claim sum).
    let mut groups: Vec<(Vec<K>, Vec<usize>)> = Vec::new();
    for (i, pt) in p.points.iter().enumerate() {
        match groups.iter_mut().find(|(q, _)| q == pt) {
            Some((_, v)) => v.push(i),
            None => groups.push((pt.clone(), vec![i])),
        }
    }
    _ph = crate::timing::span("shout.histograms");
    // F_g(k) = sum_t eq(r_g, t) [a(t) = k] = (1 + r_g,0) F_even(k) + r_g,0 F_odd(k). With the sparse switch
    // (`jolt_mode::shout_sparse`, prover-only) the histograms stay on the executed rows and the address rounds visit
    // only them; the rounds and round 0 below are the same field elements.
    let hs: Vec<&[K]> = groups.iter().map(|(pt, _)| &pt[1..]).collect();
    let sparse = crate::jolt_mode::shout_sparse::enabled().then(|| crate::jolt_mode::shout_sparse::parity_support(&addr, &hs, tail));
    let hist: Vec<[Vec<K>; 2]> = if sparse.is_some() { Vec::new() } else { parity_histograms(&addr, &hs, tail) };
    let mut fs: Vec<Vec<K>> = groups
        .iter()
        .zip(&hist)
        .map(|((pt, _), [fe, fo])| fe.iter().zip(fo).map(|(&e, &o)| (one() + pt[0]) * e + pt[0] * o).collect())
        .collect();
    _ph = crate::timing::span("shout.values");
    let row_bits = RowBits::new(rom, &cols);
    let mut vs: Vec<Vec<K>> = groups
        .iter()
        .map(|(_, members)| {
            let mut acc = vec![zero(); kk];
            for &i in members {
                let v = row_bits.val_table(p.tabs[i], &p.etas[i]);
                for (a, x) in acc.iter_mut().zip(&v) {
                    *a += gamma[i] * *x;
                }
            }
            acc
        })
        .collect();
    _ph = crate::timing::span("shout.address");
    // Address rounds: sum_k sum_g F_g(k) Val_g(k).
    let mut claim = p.values.iter().zip(&gamma).fold(zero(), |a, (&v, &g)| a + g * v);
    let mut r_k = Vec::with_capacity(ADDR_BITS);
    if let Some(sup) = &sparse {
        let r0s: Vec<K> = groups.iter().map(|(pt, _)| pt[0]).collect();
        let mut f = crate::jolt_mode::shout_sparse::SparseHist::combine(sup, &r0s);
        (r_k, claim) = crate::jolt_mode::shout_sparse::address_rounds(tr, &mut f, &mut vs, claim, G_ROUND);
    }
    for _ in r_k.len()..ADDR_BITS {
        let [c0, c1, c2] = fs
            .par_iter()
            .zip(vs.par_iter())
            .map(|(fi, vi)| {
                let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
                for j in 0..fi.len() / 2 {
                    let (a0, a1, b0, b1) = (fi[2 * j], fi[2 * j + 1], vi[2 * j], vi[2 * j + 1]);
                    c0 += a0 * b0;
                    c2 += (a0 + a1) * (b0 + b1);
                    c1 += a0 * (b0 + b1) + (a0 + a1) * b0;
                }
                [c0, c1, c2]
            })
            .reduce(|| [zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        debug_assert_eq!(c1 + c2, claim);
        let r = prove_round(tr, &[c0, c1, c2], G_ROUND);
        claim = poly_eval(&[c0, c1, c2], r);
        fs.par_iter_mut().chain(vs.par_iter_mut()).for_each(|v| crate::sumcheck::fold_in_place(v, r));
        r_k.push(r);
    }
    // Cycle rounds: sum_t RA(r_k, t) E(t), RA(r_k, t) = ek[a(t)], E(t) = sum_g Val_g(r_k) eq(r_g, t).
    // Round 0 from the histograms: c0 = sum_g Val_g (1 + r_g,0) <ek, F_even>,
    // c2 = sum_g Val_g <ek, F_even + F_odd> (E(2j) + E(2j+1) = sum_g Val_g eq(r_g[1..], j)).
    let ek = eq_table(&r_k);
    let coef: Vec<K> = vs.iter().map(|v| v[0]).collect();
    let dot = |f: &[K]| f.iter().zip(&ek).fold(zero(), |a, (&x, &y)| a + x * y);
    let dots: Vec<[K; 2]> = match &sparse {
        Some(sup) => sup.dots(|k| ek[k as usize]),
        None => hist.iter().map(|[fe, fo]| [dot(fe), dot(fo)]).collect(),
    };
    let (mut c0, mut c2) = (zero(), zero());
    for ((&cg, (pt, _)), [de, dd]) in coef.iter().zip(&groups).zip(dots) {
        c0 += cg * (one() + pt[0]) * de;
        c2 += cg * (de + dd);
    }
    drop(hist);
    drop(sparse);
    let mut r_t = Vec::with_capacity(n);
    let c1 = claim + c2;
    let r0 = prove_round(tr, &[c0, c1, c2], G_ROUND);
    let claim = c0 + r0 * (c1 + r0 * c2);
    r_t.push(r0);
    // Bound at r0 (T/2 entries): RA'(j) = (1 + r0) ek[a(2j)] + r0 ek[a(2j+1)],
    // E'(j) = sum_g Val_g eq(r_g,0, r0) eq(r_g[1..], j), with eq split at s variables.
    _ph = crate::timing::span("shout.bind");
    let (ek0, ek1): (Vec<K>, Vec<K>) = ek.iter().map(|&e| ((one() + r0) * e, r0 * e)).unzip();
    let half = 1usize << (n - 1);
    let s = (n - 1).min(10);
    let los: Vec<Vec<K>> = groups.iter().map(|(pt, _)| eq_table(&pt[1..1 + s])).collect();
    let his: Vec<Vec<K>> = groups.iter().map(|(pt, _)| eq_table_par(&pt[1 + s..])).collect();
    let scale: Vec<K> = coef.iter().zip(&groups).map(|(&cg, (pt, _))| cg * eq1(pt[0], r0)).collect();
    let blk = 1usize << s;
    // Padding-aware: the entries up to the tail's pairs are stored (whole blocks); from there on
    // RA' = ek[the tail's address] and E' = sum_g scale_g eq(r_g[1..], j), in closed form.
    let stored = crate::mosaic::tail_stored(tail.next_multiple_of(blk).max(blk), half);
    let (mut ra, mut e): (Vec<K>, Vec<K>) = (crate::pool::storage(stored), crate::pool::storage(stored));
    let (s0, s2) = ra.spare_capacity_mut()[..stored]
        .par_chunks_mut(blk)
        .zip(e.spare_capacity_mut()[..stored].par_chunks_mut(blk))
        .enumerate()
        .map(|(b, (oa, oe))| {
            let w: Vec<K> = scale.iter().zip(&his).map(|(&sc, h)| sc * h[b]).collect();
            let mut acc = (zero(), zero());
            for i in (0..blk).step_by(2) {
                let (mut x, mut y) = ([zero(); 2], [zero(); 2]);
                for d in 0..2 {
                    let j = b * blk + i + d;
                    x[d] = ek0[addr[2 * j] as usize] + ek1[addr[2 * j + 1] as usize];
                    y[d] = w.iter().zip(&los).fold(zero(), |a, (&wg, lo)| a + wg * lo[i + d]);
                    oa[i + d].write(x[d]);
                    oe[i + d].write(y[d]);
                }
                acc.0 += x[0] * y[0];
                acc.1 += (x[0] + x[1]) * (y[0] + y[1]);
            }
            acc
        })
        .reduce(|| (zero(), zero()), |(a, b), (c, d)| (a + c, b + d));
    // SAFETY: the chunks partition the first `stored` slots and each wrote all of its slots.
    unsafe {
        ra.set_len(stored);
        e.set_len(stored);
    }
    let terms = scale.iter().zip(&groups).map(|(&sc, (pt, _))| (sc, pt[1..].to_vec())).collect();
    let pt = crate::mosaic::ProductTail { constant: ek[addr[addr.len() - 1] as usize], other: crate::mosaic::EqSum(terms), constant_is_a: true };
    let s0 = s0 + pt.c0(stored / 2);
    _ph = crate::timing::span("shout.rounds");
    let (raf, _ef, _fin) = crate::mosaic::product_rounds_tail(tr, ra, e, (s0, s2), claim, G_ROUND, &mut r_t, pt, half);
    tr.send(&[raf]);
    Ok((ShoutOut { ra: EqAddrClaim { bits: pc_bits, rho: r_k, point: r_t, value: raf } }, addr))
}

/// Every table's columns weighted by eq(r_k, k) and summed over the rows k: `cols[tab][f]` =
/// sum_k ek[k] TABLE(k, f), with the ROM blocks at 0..3 and q_kind, q_ld, q_st at 4, 5, 6. Then
/// Val_i(r_k) = sum_f eq(eta_i, f) cols[tab_i][f] for every claim, from one pass over the nonzero rows.
fn column_sums(rom: &Rom, cols: &RomColumns, ek: &[K]) -> [Vec<K>; 7] {
    const SELECTORS: [Table; 3] = [Table::Kind, Table::Ld, Table::St];
    let widths: [usize; 7] = std::array::from_fn(|i| 1 << if i < 4 { cols.block_vars[i] } else { SELECTORS[i - 4].vars(cols) });
    let empty = || widths.map(|w| vec![zero(); w]);
    let zero_row = RomRow::default();
    rom.rows()
        .par_iter()
        .zip(ek.par_iter())
        .with_min_len(1 << 10)
        .fold(empty, |mut acc, (row, &e)| {
            if *row == zero_row {
                return acc;
            }
            let vals = row.w_fields();
            for &(fi, b, bi, f) in &cols.cols {
                if (vals[fi] >> b) & 1 == 1 {
                    acc[bi][f] += e;
                }
            }
            // A selector bit at or above its claim width is outside the table (the ROM premises
            // refuse such rows: `Rom::halfword`), so only the claim's columns are read.
            let (kind, st, ld) = row.selectors();
            for (t, m) in [(4, kind), (5, ld), (6, st)] {
                (0..widths[t]).filter(|h| m >> h & 1 == 1).for_each(|h| acc[t][h] += e);
            }
            acc
        })
        .reduce(empty, |mut a, b| {
            for (x, y) in a.iter_mut().zip(&b) {
                x.iter_mut().zip(y).for_each(|(p, &q)| *p += q);
            }
            a
        })
}

pub fn verify<V: VerifierTr>(tr: &mut V, c: &Circuit, rom: &Rom, n: usize, inputs: &[Claim]) -> Result<ShoutOut> {
    let cols = RomColumns::new(c);
    let p = parse(inputs, n, &cols)?;
    tr.check_grind(0)?;
    let gamma = tr.challenges(p.tabs.len());
    let claim = p.values.iter().zip(&gamma).fold(zero(), |a, (&v, &g)| a + g * v);
    let (r_k, cl) = verify_rounds(tr, claim, ADDR_BITS, 2, G_ROUND)?;
    let (r_t, fin) = verify_rounds(tr, cl, n, 2, G_ROUND)?;
    let ra = tr.recv(1)?[0];
    // E(r'_t) = sum_i gamma_i Val_i(r_k) eq(r_ti, r'_t), with Val_i(r_k) from the public program.
    if rom.rows().len() != 1 << ADDR_BITS {
        return Err(Error::Reject("shout table size"));
    }
    let sums = column_sums(rom, &cols, &eq_table(&r_k));
    let mut e = zero();
    for (((tab, eta), point), &g) in p.tabs.iter().zip(&p.etas).zip(&p.points).zip(&gamma) {
        let t = match *tab {
            Table::Rom(b) => b,
            Table::Kind => 4,
            Table::Ld => 5,
            Table::St => 6,
        };
        let v = eq_table(eta).iter().zip(&sums[t]).fold(zero(), |a, (&x, &y)| a + x * y);
        e += g * v * eq_eval(point, &r_t);
    }
    if fin != ra * e {
        return Err(Error::Reject("shout final check"));
    }
    Ok(ShoutOut { ra: EqAddrClaim { bits: fetch_bits(c), rho: r_k, point: r_t, value: ra } })
}
