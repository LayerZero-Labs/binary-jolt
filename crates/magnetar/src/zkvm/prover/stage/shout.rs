//! Bytecode Shout batches 11 or 12 decoded-field openings and four register
//! selector openings. In committed mode it authenticates the terminal row
//! values against the program slot. The fetch tree binds the selected row to the PC.
//!
//! Protocol (J9.4; the RV64IMAC protocol's README 5.8 with a table of 2^w_f rows): γ ∈ K^m (one site, 0 grinding bits); one sumcheck
//! Σ_i γ_i v_i = Σ_{k,t} RA(k, t)·W(k, t), W(k, t) = Σ_i γ_i·eq(r_ti, t)·X̃_i(η_i, k), over k (w_f rounds, degree 2)
//! then t (n rounds, degree 2), ending at (r_k, r′_t); the prover sends RA(r_k, r′_t), then in committed mode
//! V_i = X̃_i(η_i, r_k) in claim order; the verifier checks e = RA·Σ_i γ_i·eq(r_ti, r′_t)·V_i, computing the V_i
//! itself in full-program mode (one pass over the rows with the eq table of r_k).
//!
//! The prover's address rounds are [`crate::zkvm::prover::shout_sparse`]'s (histograms on the executed rows, values dense).
//! Above w_f = 24 the table is streamed through the first w_f − 24 address rounds, and the eq table of r_k is factored
//! (J9.4). The halted tail (J5.7: the stall repeated to T cycles) enters the histograms and the cycle
//! rounds in closed form (padding-aware passes; `MAGNETAR_DENSE_PASSES` turns them off).

use crate::field::eq::{eq_eval, eq_table, eq_table_par, ByteTables};
use crate::protocol::*;
use crate::subprotocols::mtable::NO_TABLE;
use crate::zkvm::prover::params::ProgramMode;
use crate::zkvm::prover::program_slot::{group_vars, GROUPS};
use crate::zkvm::prover::shout_sparse::{address_rounds, address_rounds_streamed, parity_support, SparseHist, STREAM_ABOVE};
use crate::zkvm::prover::table::TableJ;
use crate::zkvm::prover::types::{tag, Claims, Pool, ProgGroup, PublicJ, SlotClaim, SlotClaims, SlotPoly, WitnessJ};
use crate::zkvm::prover::{ProverJ, VerifierJ};
use rayon::prelude::*;

mod registers;

/// Grinding bits of each round (degree 2: loss 2), as the RV64IMAC protocol's Shout.
const G_ROUND: u32 = 1;

/// The segments Shout takes from the pool (Jolt has no rom2 block, J9.1).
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

/// A Jolt Shout table: 2^w_f rows, read per column group (column f at bit f).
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
                registers::row_groups()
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
    let used: Vec<(ProgGroup, u32)> = registers::row_groups().copied().filter(|(x, _)| claims.iter().any(|c| c.group == *x)).collect();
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

/// Shout's ordinary ROM claim count (J9.4, J13.3): 11 without an M table, 12 with one (the M Router's rom3 claim, which DL-B pushes
/// only with an M table).
pub fn expected_claims(m_table: bool) -> usize {
    11 + m_table as usize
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
    let mut _ph = crate::runtime::measure::span("shout.k1.histograms");
    let hs: Vec<&[K]> = groups.iter().map(|(pt, _)| &pt[1..]).collect();
    // The halted tail (J5.7's honest trace repeats the stall instruction X until T cycles): from pair `tail` on both
    // cycles fetch the last cycle's address, found by a data check (`crate::subprotocols::sumcheck::tail::run_start`); `tail` = the pair count
    // without one, or with the dense passes (`MAGNETAR_DENSE_PASSES`). Its pairs enter the histograms and the cycle
    // rounds in closed form: the same field elements as the dense passes.
    let pairs = 1usize << (n - 1);
    let last = addr[addr.len() - 1];
    let tail = if crate::zkvm::witness::dense_passes() { pairs } else { crate::subprotocols::sumcheck::tail::run_start(pairs, |j| addr[2 * j] == last && addr[2 * j + 1] == last) };
    let sup = parity_support(addr, &hs, tail);
    let r0: Vec<K> = groups.iter().map(|(pt, _)| pt[0]).collect();
    let mut f = SparseHist::combine(&sup, &r0);
    let vr = ValueRows::new(claims, &gamma, &groups);
    let claim = claims.iter().zip(&gamma).fold(zero(), |a, (c, &g)| a + g * c.value);
    let above = stream_above();
    let (r_k, claim, coef) = if w_f > above {
        // Streamed (J9.4): s passes over the table in blocks of 2^b rows, then a stored table of 2^above entries per
        // point.
        _ph = crate::runtime::measure::span("shout.k1.address_streamed");
        let s = w_f - above;
        address_rounds_streamed(tr, &mut f, w_f, s, s.max(stream_block()).min(w_f), |g, start, len| vr.rows(table, g, start, len), claim, G_ROUND)
    } else {
        _ph = crate::runtime::measure::span("shout.k1.values");
        let mut vs: Vec<Vec<K>> = (0..groups.len()).map(|g| vr.rows(table, g, 0, 1 << w_f)).collect();
        _ph = crate::runtime::measure::span("shout.k1.address");
        let (r_k, claim) = address_rounds(tr, &mut f, &mut vs, claim, G_ROUND);
        (r_k, claim, vs.iter().map(|v| v[0]).collect())
    };
    drop(f);
    // Cycle rounds: sum_t RA(r_k, t) E(t), RA(r_k, t) = eq(r_k, a(t)), E(t) = sum_g V_g(r_k) eq(r_g, t), as the RV64IMAC protocol's
    // prover: round 0 from the histograms (c0 = sum_g V_g (1 + r_g,0) <ek, F_even>, c2 = sum_g V_g <ek, F_even +
    // F_odd>), then both factors bound at r_0 (2^(n−1) entries) with each point's eq split at s variables, never a
    // table of 2^n per point.
    _ph = crate::runtime::measure::span("shout.k1.cycle");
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
    // E' = Σ_g scale_g eq(r_g[1..], j), in closed form (`sumcheck::product::product_rounds_tail`).
    let stored = crate::subprotocols::sumcheck::product::tail_stored(tail.next_multiple_of(blk).max(blk), half);
    let (mut ra, mut e): (Vec<K>, Vec<K>) = (crate::runtime::pool::storage(stored), crate::runtime::pool::storage(stored));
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
    let pt = crate::subprotocols::sumcheck::product::ProductTail { constant: ek.at(last as usize), other: crate::subprotocols::sumcheck::product::EqSum(terms), constant_is_a: true };
    let s0 = s0 + pt.c0(stored / 2);
    let (raf, _ef, _fin) = crate::subprotocols::sumcheck::product::product_rounds_tail(tr, ra, e, (s0, s2), claim, G_ROUND, &mut r_t, pt, half);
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
        .filter(|(c, _)| !registers::is_selector(c.group))
        .map(|(c, &v)| SlotClaim { poly: SlotPoly::Program(c.group), point: c.eta.iter().chain(&out.r_k).copied().collect(), value: v })
        .collect()
}

/// The fetch columns of the Jolt CPU circuit (`c0.state.pc`, and `c0.state.pc_hi` when w_pc > 16).
/// TODO(J4k): the Jolt segment name of D.pc_hi once the circuit instance lands.
pub(crate) fn circuit_fetch_columns(p: &PublicJ, w_f: u32) -> Result<Vec<usize>> {
    let segs = &p.circuits.cpu.segments;
    let pc = segs.get(crate::zkvm::columns::roles::PC).ok_or(Error::Reject("no pc segment"))?;
    let none = Vec::new();
    let pc_hi = segs.get("c0.state.pc_hi").unwrap_or(&none);
    fetch_columns(pc, pc_hi, w_f)
}

fn take_claims(p: &PublicJ, pool: &mut Pool) -> Result<Vec<ShoutClaimJ>> {
    let fields = pool.take(&SEGMENTS);
    if fields.len() != expected_claims(p.params.l != NO_TABLE) {
        return Err(Error::Reject("shout: decoded-field claim count"));
    }
    // Register Twist precedes DL-C in transcript production order.
    let pos = fields.iter().position(|(by, _)| *by == tag::DL_C).unwrap_or(fields.len());
    let fields: Vec<_> = fields.into_iter().map(|(_, claim)| claim).collect();
    let mut claims = parse(&fields, p.params.n)?;
    claims.splice(pos..pos, registers::take(pool, p)?);
    Ok(claims)
}

pub fn prove<P: ProverJ>(tr: &mut P, p: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let n = p.params.n;
    let claims = take_claims(p, pool)?;
    let w_f = wit.table.w_f;
    if w_f != p.key.w_f {
        return Err(Error::Witness("shout: table and key differ"));
    }
    let committed = p.key.mode == ProgramMode::Committed;
    let bits = circuit_fetch_columns(p, w_f).map_err(|_| Error::Witness("shout: fetch columns"))?;
    let addr = crate::subprotocols::tree::addresses(&wit.cpu.planes(), &bits);
    let out = prove_core(tr, wit.table, &addr, n, &claims, committed)?;
    let ra = EqAddrClaim { bits, rho: out.r_k.clone(), point: out.r_t.clone(), value: out.ra };
    let program = if committed { registers::prove_slots(tr, wit.table, &claims, &out)? } else { Vec::new() };
    let slots = SlotClaims { program, trusted: Vec::new() };
    pool.push(tag::SHOUT, Claims { slots, ..Claims::default() });
    let leaves = crate::subprotocols::tree::prove_at(tr, &wit.cpu.planes(), &p.circuits.map, std::slice::from_ref(&ra), vec![addr])?;
    pool.push(tag::SHOUT, Claims { claims: leaves, ..Claims::default() });
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, p: &PublicJ, pool: &mut Pool) -> Result<()> {
    let n = p.params.n;
    let claims = take_claims(p, pool)?;
    let w_f = p.key.w_f;
    let committed = p.key.mode == ProgramMode::Committed;
    let table = if committed { None } else { Some(p.table.ok_or(Error::Reject("shout: full mode without a table"))?) };
    let out = verify_core(tr, table, w_f, n, &claims, committed)?;
    let bits = circuit_fetch_columns(p, w_f)?;
    let ra = EqAddrClaim { bits, rho: out.r_k.clone(), point: out.r_t.clone(), value: out.ra };
    let program = if committed { registers::verify_slots(tr, &claims, &out)? } else { Vec::new() };
    let slots = SlotClaims { program, trusted: Vec::new() };
    pool.push(tag::SHOUT, Claims { slots, ..Claims::default() });
    let leaves = crate::subprotocols::tree::verify(tr, &p.circuits.map, std::slice::from_ref(&ra))?;
    pool.push(tag::SHOUT, Claims { claims: leaves, ..Claims::default() });
    Ok(())
}
