//! Shout kind 1 (specs/binary-jolt/jolt/J9-program.md J9.4): w_f address rounds over the kind-1
//! table; takes Rom0, Rom1, Rom3, QKind, QLd, QSt and the boundary's halt_ok claim (on rom0) in production order (11
//! or 12 claims); in committed mode sends the V_i and pushes them as program-slot claims; then the Shout tree (D_S).
//!
//! Protocol (J9.4; the RV64IMAC protocol's README 5.8 with a table of 2^w_f rows): γ ∈ K^m (one site, 0 grinding bits); one sumcheck
//! Σ_i γ_i v_i = Σ_{k,t} RA(k, t)·W(k, t), W(k, t) = Σ_i γ_i·eq(r_ti, t)·X̃_i(η_i, k), over k (w_f rounds, degree 2)
//! then t (n rounds, degree 2), ending at (r_k, r′_t); the prover sends RA(r_k, r′_t), then in committed mode
//! V_i = X̃_i(η_i, r_k) in claim order; the verifier checks e = RA·Σ_i γ_i·eq(r_ti, r′_t)·V_i, computing the V_i
//! itself in full-program mode (one pass over the rows with the eq table of r_k).
//!
//! The prover's address rounds are [`crate::jolt_mode::shout_sparse`]'s (histograms on the executed rows, values dense).
//! Above w_f = 24 the table is streamed through the first w_f − 24 address rounds, and the eq table of r_k is factored
//! (J9.4, round-4 #10). The halted tail (J5.7: the stall repeated to T cycles) enters the histograms and the cycle
//! rounds in closed form (J4f's padding-aware passes; `BINARY_JOLT_DENSE_PASSES` turns them off).

use crate::eq::{eq_eval, eq_table, eq_table_par, ByteTables};
use crate::protocol::*;
use crate::jolt_mode::params::ProgramMode;
use crate::jolt_mode::program_slot::{group_vars, GROUPS};
use crate::jolt_mode::shout_sparse::{address_rounds, address_rounds_streamed, parity_support, SparseHist, STREAM_ABOVE};
use crate::jolt_mode::table::TableJ;
use crate::jolt_mode::types::{tag, Claims, Pool, ProgGroup, PublicJ, SlotClaim, SlotClaims, SlotPoly, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ};
use rayon::prelude::*;

/// Grinding bits of each round (degree 2: loss 2), as the RV64IMAC protocol's Shout.
const G_ROUND: u32 = 1;

/// The segments Shout takes from the pool (kind 1 has no rom2 block, J9.1).
pub const SEGMENTS: [Segment; 6] = [Segment::Rom0, Segment::Rom1, Segment::Rom3, Segment::QKind, Segment::QLd, Segment::QSt];

/// The column group a segment's claims read.
pub fn group_of(seg: Segment) -> Option<ProgGroup> {
    Some(match seg {
        Segment::Rom0 => ProgGroup::Rom0,
        Segment::Rom1 => ProgGroup::Rom1,
        Segment::Rom3 => ProgGroup::Rom3,
        Segment::QKind => ProgGroup::QKind,
        Segment::QLd => ProgGroup::QLd,
        Segment::QSt => ProgGroup::QSt,
        _ => return None,
    })
}

/// A kind-1 Shout table: 2^w_f rows, read per column group (column f at bit f).
pub trait GroupRows: Sync {
    fn w_f(&self) -> u32;
    fn group(&self, g: ProgGroup, k: usize) -> u128;
}

impl GroupRows for TableJ {
    fn w_f(&self) -> u32 {
        self.w_f
    }
    fn group(&self, g: ProgGroup, k: usize) -> u128 {
        TableJ::group(self, g, k)
    }
}

/// A Shout claim X̃(η ‖ r_t) = v on column group X.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoutClaimJ {
    pub group: ProgGroup,
    pub eta: Vec<K>,
    pub point: Vec<K>,
    pub value: K,
}

/// The pool's claims as Shout claims, in their order; rejects an empty list, another segment or a wrong arity.
pub fn parse(claims: &[Claim], n: usize) -> Result<Vec<ShoutClaimJ>> {
    if claims.is_empty() {
        return Err(Error::Reject("shout claim list empty"));
    }
    claims
        .iter()
        .map(|c| {
            let Poly::Virtual(seg) = c.poly else { return Err(Error::Reject("shout input not virtual")) };
            let group = group_of(seg).ok_or(Error::Reject("shout input segment"))?;
            let vars = group_vars(group) as usize;
            if c.point.len() != vars + n {
                return Err(Error::Reject("shout claim arity"));
            }
            Ok(ShoutClaimJ { group, eta: c.point[..vars].to_vec(), point: c.point[vars..].to_vec(), value: c.value })
        })
        .collect()
}

/// The z columns of the fetch address a(t) = pc[1 : w_f + 1] (J9.4): D.pc bits 1..min(15, w_f), then, when
/// w_f ≥ 16, D.pc_hi bits 0..w_f − 16, low first (the Shout tree's leaves).
pub fn fetch_columns(pc: &[usize], pc_hi: &[usize], w_f: u32) -> Result<Vec<usize>> {
    let w_f = w_f as usize;
    if pc.len() != 16 || !(1..=29).contains(&w_f) {
        return Err(Error::Witness("fetch columns"));
    }
    let lo = &pc[1..=w_f.min(15)];
    let hi = w_f.saturating_sub(15);
    if pc_hi.len() < hi {
        return Err(Error::Witness("D.pc_hi narrower than the table"));
    }
    Ok(lo.iter().chain(&pc_hi[..hi]).copied().collect())
}

/// Claims grouped by cycle point (one histogram and one eq table each): (point, members).
fn point_groups(claims: &[ShoutClaimJ]) -> Vec<(Vec<K>, Vec<usize>)> {
    let mut groups: Vec<(Vec<K>, Vec<usize>)> = Vec::new();
    for (i, c) in claims.iter().enumerate() {
        match groups.iter_mut().find(|(q, _)| *q == c.point) {
            Some((_, v)) => v.push(i),
            None => groups.push((c.point.clone(), vec![i])),
        }
    }
    groups
}

/// The value rows of each point group, V_g(k) = Σ_{i in g} γ_i X̃_i(η_i, k): per point group and column group one byte
/// table of the summed weights Σ_i γ_i eq(η_i, f), then one lookup set per row and column group.
struct ValueRows {
    tabs: Vec<Vec<(ProgGroup, ByteTables)>>,
}

impl ValueRows {
    fn new(claims: &[ShoutClaimJ], gamma: &[K], groups: &[(Vec<K>, Vec<usize>)]) -> Self {
        let tabs = groups
            .iter()
            .map(|(_, members)| {
                GROUPS
                    .iter()
                    .filter_map(|&(x, c)| {
                        let mut w = vec![zero(); 1 << c];
                        let mut any = false;
                        for &i in members.iter().filter(|&&i| claims[i].group == x) {
                            any = true;
                            for (a, e) in w.iter_mut().zip(eq_table(&claims[i].eta)) {
                                *a += gamma[i] * e;
                            }
                        }
                        any.then(|| (x, ByteTables::new(&w)))
                    })
                    .collect()
            })
            .collect();
        ValueRows { tabs }
    }

    /// V_g at rows start..start + len.
    fn rows(&self, table: &impl GroupRows, g: usize, start: usize, len: usize) -> Vec<K> {
        let tabs = &self.tabs[g];
        (start..start + len)
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|k| {
                tabs.iter().fold(zero(), |a, (x, bt)| {
                    let bits = table.group(*x, k);
                    a + bt.sum_bits(&[bits as u64, (bits >> 64) as u64])
                })
            })
            .collect()
    }
}

/// eq(r_k, k) factored (J9.4): eq(r_lo, k_lo)·eq(r_hi, k_hi) from two tables of 2^⌈w/2⌉ and 2^⌊w/2⌋ entries, one
/// product per read; the same field elements as the dense table.
pub struct FactoredEq {
    lo: Vec<K>,
    hi: Vec<K>,
    bits: usize,
}

impl FactoredEq {
    pub fn new(r: &[K]) -> Self {
        let bits = r.len().div_ceil(2);
        FactoredEq { lo: eq_table(&r[..bits]), hi: eq_table(&r[bits..]), bits }
    }

    #[inline]
    pub fn at(&self, k: usize) -> K {
        self.lo[k & ((1 << self.bits) - 1)] * self.hi[k >> self.bits]
    }
}

/// Each column group's columns weighted by eq(r_k, k) and summed over the rows: S_X[f] = Σ_k ek[k]·X(k, f); then
/// V_i = Σ_f eq(η_i, f)·S_{X_i}[f] (the RV64IMAC protocol's `shout::column_sums`; the full-mode verifier's pass, the committed prover's
/// values).
fn column_values(table: &impl GroupRows, claims: &[ShoutClaimJ], ek: &FactoredEq) -> Vec<K> {
    let used: Vec<(ProgGroup, u32)> = GROUPS.iter().copied().filter(|(x, _)| claims.iter().any(|c| c.group == *x)).collect();
    let empty = || used.iter().map(|&(_, c)| vec![zero(); 1 << c]).collect::<Vec<_>>();
    let sums = (0..1usize << table.w_f())
        .into_par_iter()
        .with_min_len(1 << 10)
        .fold(empty, |mut acc, k| {
            let e = ek.at(k);
            for (s, &(x, _)) in acc.iter_mut().zip(&used) {
                let mut bits = table.group(x, k);
                while bits != 0 {
                    s[bits.trailing_zeros() as usize] += e;
                    bits &= bits - 1;
                }
            }
            acc
        })
        .reduce(empty, |mut a, b| {
            for (x, y) in a.iter_mut().zip(&b) {
                x.iter_mut().zip(y).for_each(|(p, &q)| *p += q);
            }
            a
        });
    claims
        .iter()
        .map(|c| {
            let s = &sums[used.iter().position(|u| u.0 == c.group).unwrap()];
            eq_table(&c.eta).iter().zip(s).fold(zero(), |a, (&x, &y)| a + x * y)
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// Tests: stream the table above this many address variables instead of [`STREAM_ABOVE`].
    static STREAM_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(STREAM_ABOVE) };
}

fn stream_above() -> usize {
    #[cfg(test)]
    return STREAM_AT.with(|c| c.get());
    #[cfg(not(test))]
    STREAM_ABOVE
}

/// The streamed blocks' least log size (2^12 rows; at most the table).
const STREAM_BLOCK: usize = 12;

#[cfg(test)]
thread_local! {
    /// Tests: the streamed blocks' least log size instead of [`STREAM_BLOCK`].
    static BLOCK_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(STREAM_BLOCK) };
}

fn stream_block() -> usize {
    #[cfg(test)]
    return BLOCK_AT.with(|c| c.get());
    #[cfg(not(test))]
    STREAM_BLOCK
}

/// Shout's claim count (J9.4, J13.3): 11 without M operations, 12 with (the M Router's rom3 claim).
pub fn expected_claims(ops: u16) -> usize {
    11 + (ops != 0) as usize
}

/// What Shout ends with: the RA claim's point and value, and V_i(r_k) per claim.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreOut {
    pub r_k: Vec<K>,
    pub r_t: Vec<K>,
    pub ra: K,
    pub values: Vec<K>,
}

/// The prover over a table and the per-cycle fetch addresses `addr` (2^n of them, each < 2^w_f).
pub fn prove_core<P: ProverTr + ?Sized>(tr: &mut P, table: &impl GroupRows, addr: &[u32], n: usize, claims: &[ShoutClaimJ], committed: bool) -> Result<CoreOut> {
    let w_f = table.w_f() as usize;
    if n < 2 || addr.len() != 1 << n || claims.iter().any(|c| c.point.len() != n) {
        return Err(Error::Witness("shout: cycle count"));
    }
    if addr.iter().any(|&a| (a as u64) >> w_f != 0) {
        return Err(Error::Witness("shout: fetch address outside the table"));
    }
    tr.grind(0);
    let gamma = tr.challenges(claims.len());
    let groups = point_groups(claims);
    let mut _ph = crate::timing::span("shout.k1.histograms");
    let hs: Vec<&[K]> = groups.iter().map(|(pt, _)| &pt[1..]).collect();
    // The halted tail (J5.7's honest trace repeats the stall instruction X until T cycles): from pair `tail` on both
    // cycles fetch the last cycle's address, found by a data check (`crate::eq::run_start`); `tail` = the pair count
    // without one, or with the dense passes (`BINARY_JOLT_DENSE_PASSES`). Its pairs enter the histograms and the cycle
    // rounds in closed form: the same field elements as the dense passes.
    let pairs = 1usize << (n - 1);
    let last = addr[addr.len() - 1];
    let tail = if crate::witness::dense_passes() { pairs } else { crate::eq::run_start(pairs, |j| addr[2 * j] == last && addr[2 * j + 1] == last) };
    let sup = parity_support(addr, &hs, tail);
    let r0: Vec<K> = groups.iter().map(|(pt, _)| pt[0]).collect();
    let mut f = SparseHist::combine(&sup, &r0);
    let vr = ValueRows::new(claims, &gamma, &groups);
    let claim = claims.iter().zip(&gamma).fold(zero(), |a, (c, &g)| a + g * c.value);
    let above = stream_above();
    let (r_k, claim, coef) = if w_f > above {
        // Streamed (J9.4): s passes over the table in blocks of 2^b rows, then a stored table of 2^above entries per
        // point.
        _ph = crate::timing::span("shout.k1.address_streamed");
        let s = w_f - above;
        address_rounds_streamed(tr, &mut f, w_f, s, s.max(stream_block()).min(w_f), |g, start, len| vr.rows(table, g, start, len), claim, G_ROUND)
    } else {
        _ph = crate::timing::span("shout.k1.values");
        let mut vs: Vec<Vec<K>> = (0..groups.len()).map(|g| vr.rows(table, g, 0, 1 << w_f)).collect();
        _ph = crate::timing::span("shout.k1.address");
        let (r_k, claim) = address_rounds(tr, &mut f, &mut vs, claim, G_ROUND);
        (r_k, claim, vs.iter().map(|v| v[0]).collect())
    };
    drop(f);
    // Cycle rounds: sum_t RA(r_k, t) E(t), RA(r_k, t) = eq(r_k, a(t)), E(t) = sum_g V_g(r_k) eq(r_g, t), as the RV64IMAC protocol's
    // prover: round 0 from the histograms (c0 = sum_g V_g (1 + r_g,0) <ek, F_even>, c2 = sum_g V_g <ek, F_even +
    // F_odd>), then both factors bound at r_0 (2^(n−1) entries) with each point's eq split at s variables, never a
    // table of 2^n per point.
    _ph = crate::timing::span("shout.k1.cycle");
    let ek = FactoredEq::new(&r_k);
    let dots = sup.dots(|k| ek.at(k as usize));
    drop(sup);
    let (mut c0, mut c2) = (zero(), zero());
    for ((&cg, (pt, _)), [de, dd]) in coef.iter().zip(&groups).zip(dots) {
        c0 += cg * (one() + pt[0]) * de;
        c2 += cg * (de + dd);
    }
    let mut r_t = Vec::with_capacity(n);
    let c1 = claim + c2;
    let r_0 = prove_round(tr, &[c0, c1, c2], G_ROUND);
    let claim = c0 + r_0 * (c1 + r_0 * c2);
    r_t.push(r_0);
    let half = 1usize << (n - 1);
    let s = (n - 1).min(10);
    let blk = 1usize << s;
    let los: Vec<Vec<K>> = groups.iter().map(|(pt, _)| eq_table(&pt[1..1 + s])).collect();
    let his: Vec<Vec<K>> = groups.iter().map(|(pt, _)| eq_table_par(&pt[1 + s..])).collect();
    let scale: Vec<K> = coef.iter().zip(&groups).map(|(&cg, (pt, _))| cg * eq1(pt[0], r_0)).collect();
    // The entries up to the tail's pairs are stored (whole blocks); from there on RA' = eq(r_k, last) and
    // E' = Σ_g scale_g eq(r_g[1..], j), in closed form (`mosaic::product_rounds_tail`).
    let stored = crate::mosaic::tail_stored(tail.next_multiple_of(blk).max(blk), half);
    let (mut ra, mut e): (Vec<K>, Vec<K>) = (crate::pool::storage(stored), crate::pool::storage(stored));
    let (s0, s2) = ra.spare_capacity_mut()[..stored]
        .par_chunks_mut(blk)
        .zip(e.spare_capacity_mut()[..stored].par_chunks_mut(blk))
        .enumerate()
        .map(|(b, (oa, oe))| {
            let w: Vec<K> = scale.iter().zip(&his).map(|(&sc, h)| sc * h[b]).collect();
            let mut acc = (zero(), zero());
            for i in (0..oa.len()).step_by(2) {
                let (mut x, mut y) = ([zero(); 2], [zero(); 2]);
                for d in 0..2 {
                    let j = b * blk + i + d;
                    x[d] = (one() + r_0) * ek.at(addr[2 * j] as usize) + r_0 * ek.at(addr[2 * j + 1] as usize);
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
    let pt = crate::mosaic::ProductTail { constant: ek.at(last as usize), other: crate::mosaic::EqSum(terms), constant_is_a: true };
    let s0 = s0 + pt.c0(stored / 2);
    let (raf, _ef, _fin) = crate::mosaic::product_rounds_tail(tr, ra, e, (s0, s2), claim, G_ROUND, &mut r_t, pt, half);
    tr.send(&[raf]);
    let values = if committed {
        let v = column_values(table, claims, &ek);
        tr.send(&v);
        v
    } else {
        Vec::new()
    };
    Ok(CoreOut { r_k, r_t, ra: raf, values })
}

/// The verifier: `table` is its own in full-program mode (it computes the V_i), `None` in committed mode (it reads
/// them, J9.4).
pub fn verify_core<V: VerifierTr + ?Sized, T: GroupRows>(tr: &mut V, table: Option<&T>, w_f: u32, n: usize, claims: &[ShoutClaimJ], committed: bool) -> Result<CoreOut> {
    if claims.iter().any(|c| c.point.len() != n) {
        return Err(Error::Reject("shout claim arity"));
    }
    tr.check_grind(0)?;
    let gamma = tr.challenges(claims.len());
    let claim = claims.iter().zip(&gamma).fold(zero(), |a, (c, &g)| a + g * c.value);
    let (r_k, cl) = verify_rounds(tr, claim, w_f as usize, 2, G_ROUND)?;
    let (r_t, fin) = verify_rounds(tr, cl, n, 2, G_ROUND)?;
    let ra = tr.recv(1)?[0];
    let values = match (committed, table) {
        (true, _) => tr.recv(claims.len())?,
        (false, Some(t)) => {
            if t.w_f() != w_f {
                return Err(Error::Reject("shout table size"));
            }
            column_values(t, claims, &FactoredEq::new(&r_k))
        }
        (false, None) => return Err(Error::Reject("shout: full mode without a table")),
    };
    let e = claims.iter().zip(&gamma).zip(&values).fold(zero(), |a, ((c, &g), &v)| a + g * v * eq_eval(&c.point, &r_t));
    if fin != ra * e {
        return Err(Error::Reject("shout final check"));
    }
    Ok(CoreOut { r_k, r_t, ra, values: if committed { values } else { Vec::new() } })
}

/// The program-slot claims of committed mode: Prog.X_i(η_i ‖ r_k) = V_i in claim order (J10.4).
pub fn slot_claims(claims: &[ShoutClaimJ], out: &CoreOut) -> Vec<SlotClaim> {
    claims
        .iter()
        .zip(&out.values)
        .map(|(c, &v)| SlotClaim { poly: SlotPoly::Program(c.group), point: c.eta.iter().chain(&out.r_k).copied().collect(), value: v })
        .collect()
}

/// The fetch columns of the kind-1 CPU circuit (`c0.state.pc`, and `c0.state.pc_hi` when w_pc > 16).
/// TODO(J4k): the kind-1 segment name of D.pc_hi once the circuit instance lands.
fn circuit_fetch_columns(p: &PublicJ, w_f: u32) -> Result<Vec<usize>> {
    let segs = &p.circuits.cpu.segments;
    let pc = segs.get(crate::columns::roles::PC).ok_or(Error::Reject("no pc segment"))?;
    let none = Vec::new();
    let pc_hi = segs.get("c0.state.pc_hi").unwrap_or(&none);
    fetch_columns(pc, pc_hi, w_f)
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let n = p.params.n;
    let claims: Vec<Claim> = pool.take(&SEGMENTS).into_iter().map(|(_, c)| c).collect();
    let claims = parse(&claims, n).map_err(|_| Error::Witness("shout claims"))?;
    if claims.len() != expected_claims(p.key.ops) {
        return Err(Error::Witness("shout: claim count (11, or 12 with M operations)"));
    }
    let w_f = wit.table.w_f;
    if w_f != p.key.w_f {
        return Err(Error::Witness("shout: table and key differ"));
    }
    let committed = p.key.mode == ProgramMode::Committed;
    let bits = circuit_fetch_columns(p, w_f).map_err(|_| Error::Witness("shout: fetch columns"))?;
    let addr = crate::tree::addresses(&wit.cpu.planes(), &bits);
    let out = prove_core(tr, wit.table, &addr, n, &claims, committed)?;
    let ra = EqAddrClaim { bits, rho: out.r_k.clone(), point: out.r_t.clone(), value: out.ra };
    let slots = SlotClaims { program: if committed { slot_claims(&claims, &out) } else { Vec::new() }, trusted: Vec::new() };
    pool.push(tag::SHOUT, Claims { slots, ..Claims::default() });
    let leaves = crate::tree::prove_at(tr, &wit.cpu.planes(), &p.circuits.map, std::slice::from_ref(&ra), vec![addr])?;
    pool.push(tag::SHOUT, Claims { claims: leaves, ..Claims::default() });
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, p: &PublicJ, pool: &mut Pool) -> Result<()> {
    let n = p.params.n;
    let claims: Vec<Claim> = pool.take(&SEGMENTS).into_iter().map(|(_, c)| c).collect();
    let claims = parse(&claims, n)?;
    if claims.len() != expected_claims(p.key.ops) {
        return Err(Error::Reject("shout: claim count (11, or 12 with M operations)"));
    }
    let w_f = p.key.w_f;
    let committed = p.key.mode == ProgramMode::Committed;
    let table = if committed { None } else { Some(p.table.ok_or(Error::Reject("shout: full mode without a table"))?) };
    let out = verify_core(tr, table, w_f, n, &claims, committed)?;
    let bits = circuit_fetch_columns(p, w_f)?;
    let ra = EqAddrClaim { bits, rho: out.r_k.clone(), point: out.r_t.clone(), value: out.ra };
    let slots = SlotClaims { program: if committed { slot_claims(&claims, &out) } else { Vec::new() }, trusted: Vec::new() };
    pool.push(tag::SHOUT, Claims { slots, ..Claims::default() });
    let leaves = crate::tree::verify(tr, &p.circuits.map, std::slice::from_ref(&ra))?;
    pool.push(tag::SHOUT, Claims { claims: leaves, ..Claims::default() });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_mode::program_slot::ProgramSlot;
    use jolt_algebra::Field;

    /// A synthetic kind-1 table: random rows, zero rows (not live) at a quarter of the indices, every group within
    /// its columns.
    struct TestTable {
        w_f: u32,
        rows: Vec<[u128; 6]>,
    }

    impl TestTable {
        fn new(rng: &mut TestRng, w_f: u32) -> Self {
            let rows = (0..1usize << w_f)
                .map(|k| {
                    if k % 4 == 3 {
                        return [0; 6];
                    }
                    std::array::from_fn(|i| {
                        let r = (rng.next_u64() as u128) << 64 | rng.next_u64() as u128;
                        let c = GROUPS[i].1;
                        if c == 7 { r } else { r & ((1u128 << (1 << c)) - 1) }
                    })
                })
                .collect();
            TestTable { w_f, rows }
        }
    }

    impl GroupRows for TestTable {
        fn w_f(&self) -> u32 {
            self.w_f
        }
        fn group(&self, g: ProgGroup, k: usize) -> u128 {
            self.rows[k][GROUPS.iter().position(|x| x.0 == g).unwrap()]
        }
    }

    /// X̃(η, k) for a row k (brute force).
    fn row_value(t: &TestTable, g: ProgGroup, eta: &[K], k: usize) -> K {
        let bits = t.group(g, k);
        eq_table(eta).iter().enumerate().filter(|(f, _)| (bits >> f) & 1 == 1).fold(zero(), |a, (_, &w)| a + w)
    }

    /// The fetch addresses: a hot loop, a sweep and random rows; never a zero row unless `zero_rows`.
    fn addresses(rng: &mut TestRng, n: usize, w_f: u32) -> Vec<u32> {
        let rows = 1u64 << w_f;
        let live = |a: u64| if a % 4 == 3 { a - 1 } else { a };
        let hot: Vec<u64> = (0..6).map(|_| live(rng.next_u64() % rows)).collect();
        (0..1usize << n)
            .map(|t| {
                live(match rng.next_u64() % 3 {
                    0 => hot[t % hot.len()],
                    1 => (t as u64 * 5) % rows,
                    _ => rng.next_u64() % rows,
                }) as u32
            })
            .collect()
    }

    /// The claim list in J13.3's production order, honest values: Spartan's rom0, rom1, rom3 (one point); the
    /// boundary's halt_ok (rom0 at a boolean column, cycle T − 1); Q_kind, Q_ld (the Routers' point); Q_st (the store
    /// Router's); rom0 from DL-A; rom0 from DL-B, then (with M operations) rom3 from the M Router; rom0, then rom3,
    /// from DL-C.
    fn honest_claims(rng: &mut TestRng, t: &TestTable, addr: &[u32], n: usize, with_m: bool) -> Vec<ShoutClaimJ> {
        use ProgGroup::*;
        let (sp, ro, st, da, db, dc, mr) = (rng.ks(n), rng.ks(n), rng.ks(n), rng.ks(n), rng.ks(n), rng.ks(n), rng.ks(n));
        let last: Vec<K> = (0..n).map(|_| one()).collect();
        let halt_col: Vec<K> = (0..7).map(|i| K::from_raw(((61 >> i) & 1) as u128)).collect();
        let mut spec: Vec<(ProgGroup, Vec<K>, Vec<K>)> = vec![
            (Rom0, rng.ks(7), sp.clone()),
            (Rom1, rng.ks(6), sp.clone()),
            (Rom3, rng.ks(4), sp),
            (Rom0, halt_col, last),
            (QKind, rng.ks(3), ro.clone()),
            (QLd, rng.ks(3), ro),
            (QSt, rng.ks(2), st),
            (Rom0, rng.ks(7), da),
            (Rom0, rng.ks(7), db),
        ];
        if with_m {
            spec.push((Rom3, rng.ks(4), mr));
        }
        spec.push((Rom0, rng.ks(7), dc.clone()));
        spec.push((Rom3, rng.ks(4), dc));
        spec.into_iter()
            .map(|(group, eta, point)| {
                let e = eq_table(&point);
                let value = addr.iter().enumerate().fold(zero(), |a, (u, &k)| a + e[u] * row_value(t, group, &eta, k as usize));
                ShoutClaimJ { group, eta, point, value }
            })
            .collect()
    }

    fn run(table: &TestTable, addr: &[u32], n: usize, claims: &[ShoutClaimJ], committed: bool) -> (Vec<u8>, CoreOut) {
        let mut p = jt::prover(b"shout-k1");
        let out = prove_core(&mut p, table, addr, n, claims, committed).unwrap();
        (p.narg().to_vec(), out)
    }

    fn check(proof: &[u8], table: &TestTable, n: usize, claims: &[ShoutClaimJ], committed: bool) -> Result<CoreOut> {
        let mut v = jt::verifier(b"shout-k1", proof);
        let t = if committed { None } else { Some(table) };
        let out = verify_core(&mut v, t, table.w_f, n, claims, committed)?;
        v.finish()?;
        Ok(out)
    }

    /// Honest proofs in both modes at w_f = 8..10 with 11 and 12 claims: accepted; the RA claim and the committed V_i
    /// are true; a committed proof is the full-mode proof plus the V_i; and the V_i are Prog's values at the slot's
    /// components (Prog.X_i(η_i ‖ r_k)).
    #[test]
    fn honest_proofs_verify_in_both_modes() {
        let mut rng = TestRng(201);
        for (w_f, n, with_m) in [(8u32, 7usize, false), (9, 9, true), (10, 6, true)] {
            let table = TestTable::new(&mut rng, w_f);
            let addr = addresses(&mut rng, n, w_f);
            let claims = honest_claims(&mut rng, &table, &addr, n, with_m);
            assert_eq!(claims.len(), 11 + with_m as usize);
            let (full, out_f) = run(&table, &addr, n, &claims, false);
            let (comm, out_c) = run(&table, &addr, n, &claims, true);
            assert_eq!(check(&full, &table, n, &claims, false).unwrap(), out_f);
            assert_eq!(check(&comm, &table, n, &claims, true).unwrap(), out_c);
            assert!(comm.starts_with(&full) && comm.len() == full.len() + 16 * claims.len(), "committed = full + V_i");
            // The RA claim: Σ_t eq(r′_t, t) eq(r_k, a(t)).
            let (ek, et) = (eq_table(&out_c.r_k), eq_table(&out_c.r_t));
            assert_eq!(out_c.ra, addr.iter().zip(&et).fold(zero(), |a, (&k, &e)| a + e * ek[k as usize]));
            // The slot claims: one per claim, in claim order, Prog.X_i(η_i ‖ r_k) = X̃_i(η_i, r_k), built here from the
            // definition; and each holds on Prog's component.
            let want: Vec<SlotClaim> = claims
                .iter()
                .map(|c| SlotClaim {
                    poly: SlotPoly::Program(c.group),
                    point: c.eta.iter().chain(&out_c.r_k).copied().collect(),
                    value: (0..1usize << w_f).fold(zero(), |a, k| a + ek[k] * row_value(&table, c.group, &c.eta, k)),
                })
                .collect();
            let got = slot_claims(&claims, &out_c);
            assert_eq!(got, want);
            assert!(slot_claims(&claims, &out_f).is_empty(), "full mode sends no V_i");
            let img: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
            let slot = ProgramSlot::from_groups(w_f, |g, k| table.group(g, k), &img).unwrap();
            assert_eq!(got.len(), claims.len());
            for (c, sc) in claims.iter().zip(got) {
                let comp = slot.component(sc.poly).unwrap();
                let e = eq_table(&sc.point);
                let at = (0..1u64 << comp.log_size).filter(|&x| slot.bit(comp.base + x)).fold(zero(), |a, x| a + e[x as usize]);
                assert_eq!(at, sc.value, "Prog.{:?}(η ‖ r_k)", c.group);
            }
        }
    }

    /// Invalid witnesses, each rejected: a wrong claim value (any position, both modes), the boundary's halt_ok claim
    /// forged to the other bit, a claim at a wrong column point η, the list in another order (round 3 #3), and a
    /// committed V_i the verifier reads: altered, it fails the final check; recomputed to pass the final check, its
    /// program-slot claim is false (rejected at the slot's opening, J10.4).
    #[test]
    fn invalid_witnesses_are_rejected() {
        let mut rng = TestRng(202);
        let (w_f, n) = (9u32, 8usize);
        let table = TestTable::new(&mut rng, w_f);
        let addr = addresses(&mut rng, n, w_f);
        let claims = honest_claims(&mut rng, &table, &addr, n, true);
        for committed in [false, true] {
            for i in 0..claims.len() {
                let mut bad = claims.clone();
                bad[i].value += one();
                let (proof, _) = run(&table, &addr, n, &bad, committed);
                assert!(check(&proof, &table, n, &bad, committed).is_err(), "value {i} committed={committed}");
            }
            // halt_ok forged to the other bit (the honest value is the row's bit at cycle T − 1).
            let mut bad = claims.clone();
            assert_eq!(bad[3].point, vec![one(); n]);
            bad[3].value = one() + claims[3].value;
            let (proof, _) = run(&table, &addr, n, &bad, committed);
            assert!(check(&proof, &table, n, &bad, committed).is_err(), "halt_ok");
            // A claim at a wrong η with the honest value of another column.
            let mut bad = claims.clone();
            bad[0].eta[2] += one();
            let (proof, _) = run(&table, &addr, n, &bad, committed);
            assert!(check(&proof, &table, n, &bad, committed).is_err(), "wrong eta");
            // Another order: the prover's list swapped, the verifier's in production order.
            let mut swapped = claims.clone();
            swapped.swap(7, 9);
            let (proof, _) = run(&table, &addr, n, &swapped, committed);
            assert!(check(&proof, &table, n, &claims, committed).is_err(), "order");
            assert!(check(&proof, &table, n, &swapped, committed).is_ok());
        }
        // A committed V_i: altered alone, the final check fails.
        let (proof, out) = run(&table, &addr, n, &claims, true);
        let m = claims.len();
        let mut forged = proof.clone();
        let at = proof.len() - 16 * (m - 3);
        forged[at] ^= 1;
        assert!(check(&forged, &table, n, &claims, true).is_err(), "altered V_i");
        // Recomputed so the final check passes: V_3 + δ with V_4 compensating (γ_3 δ = γ_4 δ′): accepted by Shout,
        // and the slot claims it produces are false, so the program slot's opening rejects it.
        let mut v = jt::verifier(b"shout-k1", &proof);
        v.check_grind(0).unwrap();
        let gamma = v.challenges(m);
        let e = |i: usize| gamma[i] * eq_eval(&claims[i].point, &out.r_t);
        let delta = rng.k();
        let delta2 = e(3) * delta * e(4).inverse().unwrap();
        let mut vals = out.values.clone();
        vals[3] += delta;
        vals[4] += delta2;
        let mut forged = proof[..proof.len() - 16 * m].to_vec();
        for x in &vals {
            forged.extend_from_slice(&x.to_raw().to_le_bytes());
        }
        let got = check(&forged, &table, n, &claims, true).expect("the final check alone cannot see it");
        let honest = slot_claims(&claims, &out);
        let forged_claims = slot_claims(&claims, &got);
        assert_eq!((honest.len(), forged_claims.len()), (m, m));
        let moved: Vec<usize> = (0..m).filter(|&i| forged_claims[i] != honest[i]).collect();
        assert_eq!(moved, vec![3, 4], "exactly the two forged values' claims differ");
        // P = 0 against P ≠ 0 (plan §4.3): a proof made with the M Router's rom3 claim (12 claims) fails against the
        // 11-claim list, and the reverse; the stage refuses a list of the wrong count before the transcript.
        let mi = claims.iter().position(|c| c.group == ProgGroup::Rom3 && c.point != claims[2].point && c.point != claims[claims.len() - 1].point).unwrap();
        let mut eleven = claims.clone();
        eleven.remove(mi);
        for committed in [false, true] {
            let (p12, _) = run(&table, &addr, n, &claims, committed);
            assert!(check(&p12, &table, n, &eleven, committed).is_err(), "12-claim proof, 11-claim list");
            let (p11, _) = run(&table, &addr, n, &eleven, committed);
            assert!(check(&p11, &table, n, &claims, committed).is_err(), "11-claim proof, 12-claim list");
        }
        assert_eq!((expected_claims(0), expected_claims(1 << 3)), (11, 12));
    }

    /// The streamed table (forced at small w_f) gives the materialized table's proof bytes in both modes.
    #[test]
    fn streaming_gives_the_same_proofs() {
        let mut rng = TestRng(203);
        // (w_f, n, stream above, least block): one block (b = w_f), and several (w_f = 13 with s = 6 and b = 12: two
        // blocks, the stage's own choice; b = 4 at w_f = 10: 64 blocks).
        for (w_f, n, at, blk) in [(9u32, 7usize, 6usize, 12usize), (10, 8, 3, 4), (8, 6, 7, 12), (13, 7, 7, 12)] {
            let table = TestTable::new(&mut rng, w_f);
            let addr = addresses(&mut rng, n, w_f);
            let claims = honest_claims(&mut rng, &table, &addr, n, true);
            for committed in [false, true] {
                let plain = run(&table, &addr, n, &claims, committed);
                STREAM_AT.with(|c| c.set(at));
                BLOCK_AT.with(|c| c.set(blk));
                let streamed = run(&table, &addr, n, &claims, committed);
                STREAM_AT.with(|c| c.set(STREAM_ABOVE));
                BLOCK_AT.with(|c| c.set(STREAM_BLOCK));
                assert_eq!(streamed, plain, "w_f={w_f} above={at} block={blk} committed={committed}");
            }
        }
    }

    /// The cycle rounds (round 0 from the histograms, both factors bound at r_0 from split eq tables) send the bytes
    /// of the plain dense rounds over RA(r_k, t) and E(t) = Σ_g V_g(r_k) eq(r_g, t).
    #[test]
    fn cycle_rounds_match_the_dense_reference() {
        let mut rng = TestRng(204);
        for (w_f, n) in [(8u32, 2usize), (9, 7), (10, 12)] {
            let table = TestTable::new(&mut rng, w_f);
            let addr = addresses(&mut rng, n, w_f);
            let claims = honest_claims(&mut rng, &table, &addr, n, n > 2);
            for committed in [false, true] {
                let (proof, out) = run(&table, &addr, n, &claims, committed);
                let mut p = jt::prover(b"shout-k1");
                let want = prove_reference(&mut p, &table, &addr, n, &claims, committed);
                assert_eq!((proof, out), (p.narg().to_vec(), want), "w_f={w_f} n={n} committed={committed}");
            }
        }
    }

    /// Fetch addresses that end in J5.7's honest stall: the run's addresses up to cycle `from`, then the stall row
    /// `stall` repeated to T cycles.
    fn stalled(addr: &[u32], from: usize, stall: u32) -> Vec<u32> {
        let mut a = addr.to_vec();
        a[from..].fill(stall);
        a
    }

    /// The halted tail (padding-aware, J4f): proofs over stall tails give the dense passes' bytes and the reference's,
    /// in both modes, and verify: tails from cycle 0 (the whole trace), from cycle 1, an odd cycle (its pair is
    /// mixed), a block edge, mid-block, the last pair alone; a run with one cycle of another row inside, the second
    /// last cycle poisoned (no tail), and no stall at all. The cases meant to have a tail do (the data check finds it).
    #[test]
    fn halted_tails_give_the_dense_bytes() {
        let mut rng = TestRng(206);
        for (w_f, n) in [(9u32, 9usize), (10, 12)] {
            let table = TestTable::new(&mut rng, w_f);
            let base = addresses(&mut rng, n, w_f);
            let t = 1usize << n;
            let blk = 2usize << (n - 1).min(10);
            let stall = base[t / 3];
            let other = if stall == 0 { 2 } else { stall - 1 };
            let poison = |from: usize, at: usize| {
                let mut a = stalled(&base, from, stall);
                a[at] = other;
                a
            };
            let cases: Vec<(&str, Vec<u32>, bool)> = vec![
                ("from cycle 0", stalled(&base, 0, stall), true),
                ("from cycle 1", stalled(&base, 1, stall), true),
                ("from an odd cycle", stalled(&base, t / 2 + 3, stall), true),
                ("at a block edge", stalled(&base, t - blk, stall), true),
                ("mid-block", stalled(&base, t - blk / 2 - 6, stall), true),
                ("the last pair", stalled(&base, t - 2, stall), true),
                ("another row inside the run", poison(t / 4, t / 2 + 1), true),
                ("the second last cycle poisoned", poison(t / 4, t - 2), false),
                ("no stall", { let mut a = base.clone(); a[t - 1] = base[t - 2] ^ 1; a }, false),
            ];
            for (what, addr, has_tail) in cases {
                let pairs = t / 2;
                let last = addr[t - 1];
                let tail = crate::eq::run_start(pairs, |j| addr[2 * j] == last && addr[2 * j + 1] == last);
                assert_eq!(tail < pairs, has_tail, "{what}: the data check");
                let claims = honest_claims(&mut rng, &table, &addr, n, true);
                for committed in [false, true] {
                    let padded = run(&table, &addr, n, &claims, committed);
                    crate::witness::DENSE_PASSES.with(|d| d.set(true));
                    let dense = run(&table, &addr, n, &claims, committed);
                    crate::witness::DENSE_PASSES.with(|d| d.set(false));
                    let mut p = jt::prover(b"shout-k1");
                    let reference = prove_reference(&mut p, &table, &addr, n, &claims, committed);
                    assert_eq!(padded, dense, "n={n} {what} committed={committed}: padding-aware against dense");
                    assert_eq!(padded, (p.narg().to_vec(), reference), "n={n} {what} committed={committed}: reference");
                    assert_eq!(check(&padded.0, &table, n, &claims, committed).unwrap(), padded.1);
                }
            }
        }
    }

    /// Invalid witnesses with a wrong tail: claims made from one stall while the trace (the addresses the prover
    /// commits to, read by RA) has another, a shorter one, or none; and a trace whose stall is cut short by one cycle of
    /// another row. Each is rejected; the closed forms read the trace's own tail, never the claims'.
    #[test]
    fn wrong_tails_are_rejected() {
        let mut rng = TestRng(207);
        let (w_f, n) = (9u32, 10usize);
        let table = TestTable::new(&mut rng, w_f);
        let base = addresses(&mut rng, n, w_f);
        let t = 1usize << n;
        let a = base[5];
        let b = a ^ 1;
        let honest = stalled(&base, t / 2, a);
        let claims = honest_claims(&mut rng, &table, &honest, n, true);
        let mut cut = honest.clone();
        cut[t - 3] = b;
        let forgeries: Vec<(&str, Vec<u32>)> = vec![
            ("another stall row", stalled(&base, t / 2, b)),
            ("a shorter stall", stalled(&base, 3 * t / 4, a)),
            ("a longer stall", stalled(&base, t / 4, a)),
            ("no stall", { let mut x = base.clone(); x[t - 1] = base[t - 2] ^ 1; x }),
            ("the stall cut by one cycle", cut),
        ];
        for committed in [false, true] {
            let (proof, _) = run(&table, &honest, n, &claims, committed);
            assert!(check(&proof, &table, n, &claims, committed).is_ok(), "honest");
            for (what, addr) in &forgeries {
                let (proof, _) = run(&table, addr, n, &claims, committed);
                assert!(check(&proof, &table, n, &claims, committed).is_err(), "{what} committed={committed}");
            }
        }
    }

    /// The prover with materialized value tables and dense cycle rounds (test oracle).    /// The prover with materialized value tables and dense cycle rounds (test oracle).
    fn prove_reference<P: ProverTr>(tr: &mut P, table: &TestTable, addr: &[u32], n: usize, claims: &[ShoutClaimJ], committed: bool) -> CoreOut {
        let w_f = table.w_f as usize;
        tr.grind(0);
        let gamma = tr.challenges(claims.len());
        let groups = point_groups(claims);
        let ek_of = |r: &[K]| eq_table(r);
        let mut fs: Vec<Vec<K>> = groups
            .iter()
            .map(|(pt, _)| {
                let e = eq_table(pt);
                let mut f = vec![zero(); 1 << w_f];
                for (u, &a) in addr.iter().enumerate() {
                    f[a as usize] += e[u];
                }
                f
            })
            .collect();
        let mut vs: Vec<Vec<K>> = groups
            .iter()
            .map(|(_, members)| (0..1usize << w_f).map(|k| members.iter().fold(zero(), |a, &i| a + gamma[i] * row_value(table, claims[i].group, &claims[i].eta, k))).collect())
            .collect();
        let mut claim = claims.iter().zip(&gamma).fold(zero(), |a, (c, &g)| a + g * c.value);
        let mut r_k = Vec::new();
        for _ in 0..w_f {
            let mut m = [zero(); 3];
            for (fi, vi) in fs.iter().zip(&vs) {
                for j in 0..fi.len() / 2 {
                    let (a0, a1, b0, b1) = (fi[2 * j], fi[2 * j + 1], vi[2 * j], vi[2 * j + 1]);
                    m[0] += a0 * b0;
                    m[2] += (a0 + a1) * (b0 + b1);
                    m[1] += a0 * (b0 + b1) + (a0 + a1) * b0;
                }
            }
            let r = prove_round(tr, &m, G_ROUND);
            claim = poly_eval(&m, r);
            for v in fs.iter_mut().chain(vs.iter_mut()) {
                crate::sumcheck::fold_in_place(v, r);
            }
            r_k.push(r);
        }
        let ek = ek_of(&r_k);
        let eqs: Vec<Vec<K>> = groups.iter().map(|(pt, _)| eq_table(pt)).collect();
        let ra: Vec<K> = addr.iter().map(|&a| ek[a as usize]).collect();
        let e: Vec<K> = (0..1usize << n).map(|u| vs.iter().zip(&eqs).fold(zero(), |a, (v, q)| a + v[0] * q[u])).collect();
        let (r_t, raf, _, _) = crate::sumcheck::dense_product_rounds(tr, ra, e, claim, n, G_ROUND);
        tr.send(&[raf]);
        let values = if committed {
            let v: Vec<K> = claims.iter().map(|c| (0..1usize << w_f).fold(zero(), |a, k| a + ek[k] * row_value(table, c.group, &c.eta, k))).collect();
            tr.send(&v);
            v
        } else {
            Vec::new()
        };
        CoreOut { r_k, r_t, ra: raf, values }
    }

    /// R2 #12, Shout's tree for w_f < 15 (D_S = 8 at w_f = 8, 16 at 9..14): over an RV64IMAC fixture's planes, Shout's RA
    /// claim on the fetch columns pc[1..=w_f] is true (`tree::ra_value`), and the tree with w_f leaves proves and
    /// verifies after Shout on one transcript, with one leaf claim per address bit.
    #[test]
    fn shout_tree_runs_with_w_f_leaves() {
        let mut rng = TestRng(205);
        let f = crate::testkit::fixture(8, 61);
        let n = f.n;
        let pc = f.circuit.segments[crate::columns::roles::PC].clone();
        for w_f in 8u32..=14 {
            let bits = fetch_columns(&pc, &[], w_f).unwrap();
            let addr = crate::tree::addresses(&f.planes, &bits);
            let table = TestTable::new(&mut rng, w_f);
            let claims = honest_claims(&mut rng, &table, &addr, n, false);
            let mut p = jt::prover(b"shout-tree");
            let out = prove_core(&mut p, &table, &addr, n, &claims, true).unwrap();
            let ra = EqAddrClaim { bits: bits.clone(), rho: out.r_k.clone(), point: out.r_t.clone(), value: out.ra };
            assert_eq!(crate::tree::ra_value(&f.planes, &bits, &ra.rho, &ra.point), ra.value, "w_f={w_f}");
            let leaves = crate::tree::prove_at(&mut p, &f.planes, &f.map, std::slice::from_ref(&ra), vec![addr]).unwrap();
            let proof = p.narg().to_vec();
            let mut v = jt::verifier(b"shout-tree", &proof);
            let got = verify_core(&mut v, None::<&TestTable>, w_f, n, &claims, true).unwrap();
            assert_eq!(got, out);
            let ra_v = EqAddrClaim { bits: bits.clone(), rho: got.r_k, point: got.r_t, value: got.ra };
            let vl = crate::tree::verify(&mut v, &f.map, std::slice::from_ref(&ra_v)).unwrap();
            v.finish().unwrap();
            assert_eq!(vl, leaves);
            assert_eq!(leaves.len(), w_f as usize, "one leaf claim per address bit");
        }
    }

    /// The fetch columns: pc bits 1..min(15, w_f), then pc_hi bits 0..w_f − 16.
    #[test]
    fn fetch_columns_take_pc_then_pc_hi() {
        let pc: Vec<usize> = (100..116).collect();
        let hi: Vec<usize> = (200..208).collect();
        assert_eq!(fetch_columns(&pc, &[], 8).unwrap(), (101..109).collect::<Vec<_>>());
        assert_eq!(fetch_columns(&pc, &[], 15).unwrap(), (101..116).collect::<Vec<_>>());
        assert_eq!(fetch_columns(&pc, &hi, 21).unwrap(), (101..116).chain(200..206).collect::<Vec<_>>());
        assert!(fetch_columns(&pc, &hi[..2], 21).is_err());
        assert!(fetch_columns(&pc, &hi, 30).is_err());
    }
}
