//! Cycle-major sparse read/write matrix for the Twist cycle rounds (after jolt-kernels'
//! `rw_matrix`, over GF(2^128) with word-valued memory folded at several value points).
//!
//! Row r covers the cycle range [r 2^i, (r+1) 2^i) after i cycle variables are bound; its entries
//! are the addresses accessed in that range, sorted. An entry carries `ra` bound address
//! coefficients, one bound folded value Val_q(col, row) per value point q, and the raw word of
//! its cell before the range (`prev`) and after it (`next`). A cell with no entry in a row has
//! ra = 0 and a value constant over the range, which the neighbouring entry's checkpoint supplies:
//! after an even-row entry, the odd row holds `even.next`; before an odd-row entry, the even row
//! holds `odd.prev`. Binding merges rows 2m and 2m+1 into row m, so the entry count never grows.
//!
//! The field elements of an entry are stored contiguously (`ra` slots, then value slots) with a
//! runtime stride, so the layout follows the number of claims. Rows live in segments that are
//! bound in place. The per-round kernels are specialized to the layouts in use (`Fixed`). A `Source`
//! supplies the first rounds' messages and the first stored level directly from the trace.

mod extras;
mod kernels;
mod lanes;
mod matrix;

pub(crate) use extras::RamProducts;
pub(crate) use lanes::{LaneAcc, LaneFold, LaneMul, Lanes};
pub(crate) use matrix::{CycleMajor, Segment};
#[cfg(zmm)]
use extras::fold_extra;

use super::WordFold;
use crate::protocol::{zero, K};
use crate::field::simd::{Mul, Wide, V};
use extras::EXTRA_CHUNK;
use kernels::{kernels, reduce_terms, Msg};
use rayon::prelude::*;

/// The raw words and the column of an entry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Meta {
    pub prev: u64,
    pub next: u64,
    pub col: u32,
}

/// How entries enter the cycle polynomial
///   sum_terms scale eq(tau_j, t) sum_k ra_a(k, t) Val_q(k, t)
/// for terms (j, a, q): j indexes the eq points, a the address slots and q the value slots.
pub(crate) struct Layout<'a> {
    /// Address-coefficient slots per entry.
    pub ra: usize,
    /// One fold per value slot; implicit values of slot q are folds[q] of raw words.
    pub folds: Vec<&'a WordFold>,
    pub terms: Vec<(usize, usize, usize)>,
}

impl Layout<'_> {
    pub fn stride(&self) -> usize {
        self.ra + self.folds.len()
    }
}

/// The folds of one word at every value slot at once: 8 byte tables whose rows hold one folded
/// value per slot (row (g, b) at ((256 g + b) nq)).
pub(crate) struct MultiFold {
    nq: usize,
    rows: Vec<K>,
}

impl MultiFold {
    pub fn new(folds: &[&WordFold]) -> Self {
        let nq = folds.len();
        let mut rows = vec![zero(); 8 * 256 * nq];
        for g in 0..8 {
            for b in 0..256 {
                for (q, f) in folds.iter().enumerate() {
                    rows[(g * 256 + b) * nq + q] = f.tables[g][b];
                }
            }
        }
        MultiFold { nq, rows }
    }

    pub fn slots(&self) -> usize {
        self.nq
    }

    /// The single fold of value slot q.
    pub fn slot(&self, q: usize) -> WordFold {
        let tables = (0..8).map(|g| std::array::from_fn(|b| self.rows[(g * 256 + b) * self.nq + q])).collect();
        WordFold { tables }
    }

    /// fold_q(w) for every value slot, with the slot count known at compile time.
    #[inline(always)]
    pub fn fold<const NQ: usize>(&self, w: u64) -> [K; NQ] {
        debug_assert_eq!(self.nq, NQ);
        let mut out = [zero(); NQ];
        for g in 0..8 {
            let b = ((w >> (8 * g)) & 0xff) as usize;
            let row: &[K; NQ] = self.rows[(g * 256 + b) * NQ..(g * 256 + b + 1) * NQ].try_into().unwrap();
            for q in 0..NQ {
                out[q] += row[q];
            }
        }
        out
    }
}

/// Where row entries go: a matrix row being built, or a scratch pair of rows. An entry's slots
/// are given in two parts (address slots, then value slots).
pub(crate) trait Sink {
    fn push(&mut self, meta: Meta, ra: &[K], val: &[K]);
}

/// A trace that can produce the rows of any level directly, without binding level by level:
/// `level(r)` binds the low len(r) cycle variables at r. The cycle rounds below the stored
/// level take their messages from the levels; the first stored level is built from `row`.
pub(crate) trait Source: Sync {
    type Level<'s>: Level
    where
        Self: 's;
    fn level(&self, r: &[K]) -> Self::Level<'_>;
    /// Whether the virtual rounds take their eq weights split ([`Level::message_split`]): the full tables then
    /// start at the first stored round.
    fn split_eq(&self) -> bool {
        false
    }
}

/// eq(t, m) for every m < 2^len(t), as lo[m mod 2^s] hi[m >> s] from two tables of about 2^(len(t)/2) entries
/// (bit i of m against t_i). Field products are exact, so every weight is the full table's.
pub(crate) struct SplitEq {
    pub s: usize,
    pub lo: Vec<K>,
    pub hi: Vec<K>,
}

impl SplitEq {
    pub fn new(t: &[K]) -> Self {
        let s = t.len() / 2;
        SplitEq { s, lo: crate::field::eq::eq_table(&t[..s]), hi: crate::field::eq::eq_table(&t[s..]) }
    }

    /// The number of weights, 2^len(t).
    pub fn len(&self) -> usize {
        self.lo.len() * self.hi.len()
    }

    /// The full table.
    pub fn table(&self) -> Vec<K> {
        (0..self.len()).into_par_iter().map(|m| self.lo[m & (self.lo.len() - 1)] * self.hi[m >> self.s]).collect()
    }

    /// sum_{m >= a} eq(t, m): the low weights sum to 1, so it is hi[a_hi] sum_{l >= a_lo} lo[l] plus the high
    /// weights above a_hi.
    pub fn suffix_mass(&self, a: usize) -> K {
        let (h, l) = (a >> self.s, a & (self.lo.len() - 1));
        if h >= self.hi.len() {
            return zero();
        }
        let sum = |x: &[K]| x.iter().fold(zero(), |acc, &y| acc + y);
        self.hi[h] * sum(&self.lo[l..]) + sum(&self.hi[h + 1..])
    }
}

/// The rows of one level: row `row` has `count(row)` entries, pushed in column order by `row`.
pub(crate) trait Level: Sync {
    fn count(&self, row: usize) -> usize;
    fn row<W: Sink>(&self, row: usize, w: &mut W);
    /// The round message over this level's row pairs, as `Rounds::message` computes it from
    /// stored rows (with `s1` false the q(1) values may be left zero).
    fn message(&self, terms: &[(usize, usize, usize)], e: &[Vec<K>], s1: bool) -> Vec<[K; 3]>;
    /// `message` with the weights split ([`Source::split_eq`]); by default from the full tables.
    fn message_split(&self, terms: &[(usize, usize, usize)], e: &[SplitEq], s1: bool) -> Vec<[K; 3]> {
        let full: Vec<Vec<K>> = e.iter().map(SplitEq::table).collect();
        self.message(terms, &full, s1)
    }
    /// This round's message (split weights `e`, every q(1) computed) and the next round's (weights `e_next`) in
    /// one pass, the next one as a polynomial in this round's challenge: per term (q(0), q(1), q(inf)), each the
    /// coefficients (c0, c1, c2) of c0 + c1 r + c2 r^2. None when the level does not fuse rounds (the default).
    fn message_fused(&self, _terms: &[(usize, usize, usize)], _e: &[SplitEq], _e_next: &[SplitEq]) -> Option<(Vec<[K; 3]>, NextMessage)> {
        None
    }
    /// The stored matrix of this level (`rows` rows of `stride` slots).
    fn materialize(&self, rows: usize, stride: usize) -> CycleMajor {
        self.materialize_then(rows, stride, |_, _| ()).0
    }
    /// `materialize`, with `after(index, segment)` run on each segment right after it is built.
    fn materialize_then<B: Send>(&self, rows: usize, stride: usize, after: impl Fn(usize, &Segment) -> B + Sync) -> (CycleMajor, Vec<B>) {
        CycleMajor::build_with_then(rows, stride, |row| self.count(row), |_| (), |_, row, w| self.row(row, w), after, self.tail())
    }
    /// Padding-aware: the rows of a halted tail, from the first one on all equal to one row (a
    /// constant access with no write): (that first row, the row's entries). `None` without one.
    fn tail(&self) -> Option<TailRow> {
        None
    }
    /// The dense extras this source's messages have included so far, for the rounds from this level on (the
    /// first stored one): per extra its cycle point j, its table x bound at this level's point (one entry per
    /// row), and its pair sums with the next round's weights `e` (sum_p e[j][p] x(2p), sum_p e[j][p] x(2p + 1)).
    /// None by default.
    fn extras(&self, _e: &[Vec<K>]) -> Vec<Extra> {
        Vec::new()
    }
    /// The dense products' sums of this round ([`RamProducts::sums`] over the products' rows bound at this level),
    /// which the source's `message_split` computed in its pass; None for a source without products.
    fn product_sums(&self) -> Option<[K; 6]> {
        None
    }
    /// The dense products' rows at this level (the first stored one), bound at its point, and the padding row of
    /// the rows after them; None for a source without products.
    fn product_rows(&self) -> Option<(Vec<[K; 3]>, [K; 3])> {
        None
    }
}

/// A dense extra of the cycle rounds as a [`Level`] hands it over: (cycle point j, table x), and its next
/// round's pair sums.
pub(crate) type Extra = ((usize, Vec<K>), (K, K));

/// The next round's message as a polynomial in this round's challenge ([`Level::message_fused`]): per term
/// (q(0), q(1), q(inf)), each the coefficients (c0, c1, c2) of c0 + c1 r + c2 r^2.
pub(crate) type NextMessage = Vec<[[K; 3]; 3]>;

/// A row that repeats to the end of the matrix (`CycleMajor` stores it once): from row `from` on,
/// every row has these entries (`ks`, `stride` slots each, and `meta`, sorted by column).
pub(crate) struct TailRow {
    pub from: usize,
    pub ks: Vec<K>,
    pub meta: Vec<Meta>,
}

/// The n cycle rounds of a read/write-checking sumcheck whose cycle polynomial is
///   sum_terms scale_term eq(tau_j, t) sum_k ra_a(k, t) Val_q(k, t) + sum_extras eq(tau_j, t) x(t)
/// with dense extras (j, x). Each round sends s(X) = sum_j pi_j eq(tau_j,i, X) Q_j(X) in full,
/// with pi_j the bound eq prefix of point j. The first `virtual_rounds` (at least one) rounds'
/// rows are built on the fly from `src` and the matrix is materialized directly at that level (no
/// lower level is ever stored). The source's messages include the extras in those rounds, and its first stored
/// level hands them over bound ([`Level::extras`]). Returns the point and the bound matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cycle_rounds_from<P: crate::protocol::ProverTr + ?Sized, L: Source>(
    tr: &mut P,
    src: &L,
    virtual_rounds: usize,
    stride: usize,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    claims: Option<Vec<K>>,
    grind: u32,
) -> (Vec<K>, CycleMajor) {
    run_rounds(tr, src, virtual_rounds, stride, lay, tau, scale, claims, grind, None)
}

/// [`cycle_rounds_from`] with dense [`Products`] (Jolt's region terms) and no per-point claims (their round
/// messages come from the tables, as the dense reference's). The products end bound at the returned point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cycle_rounds_with_products<P: crate::protocol::ProverTr + ?Sized, L: Source>(
    tr: &mut P,
    src: &L,
    virtual_rounds: usize,
    stride: usize,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    prods: &mut RamProducts,
    grind: u32,
) -> (Vec<K>, CycleMajor) {
    run_rounds(tr, src, virtual_rounds, stride, lay, tau, scale, None, grind, Some(prods))
}

#[allow(clippy::too_many_arguments)]
fn run_rounds<P: crate::protocol::ProverTr + ?Sized, L: Source>(
    tr: &mut P,
    src: &L,
    virtual_rounds: usize,
    stride: usize,
    lay: &Layout,
    tau: &[&[K]],
    scale: &[K],
    mut claims: Option<Vec<K>>,
    grind: u32,
    mut prods: Option<&mut RamProducts>,
) -> (Vec<K>, CycleMajor) {
    use jolt_algebra::Field;
    let kern = kernels(lay);
    use crate::protocol::{eq1, one, prove_round};
    let n = tau[0].len();
    let virt = virtual_rounds.min(n);
    let mut m: Option<CycleMajor> = None;
    assert!(virt >= 1 && stride == lay.stride() && n >= 1 && tau.iter().all(|t| t.len() == n) && scale.len() == lay.terms.len());
    // e[j][m] = eq(tau_j[i+1..], m) over the unbound variables above the current one, from round `full` on (the
    // first stored round for a source that splits the virtual rounds' weights, empty before).
    let full = if src.split_eq() { virt } else { 0 };
    let mut e: Vec<Vec<K>> = if full == 0 { tau.iter().map(|t| crate::field::eq::eq_table_par(&t[1..])).collect() } else { vec![Vec::new(); tau.len()] };
    let mut pi = vec![one(); tau.len()];
    let mut point = Vec::with_capacity(n);
    let trace = std::env::var_os("MAGNETAR_TWIST_TRACE").is_some();
    if let Some(c) = &claims {
        assert_eq!(c.len(), tau.len());
    }
    // The message of the next stored round when the bind computed it.
    let mut pending: Option<Msg> = None;
    // The dense extras from the first stored level on (the source's messages include them before), and their
    // next-round sums when their fold (or, at that level, the source) computed them.
    let mut extras: Vec<(usize, Vec<K>)> = Vec::new();
    let mut extras_msg: Option<Vec<(K, K)>> = None;
    let mut handed: Vec<Extra> = Vec::new();
    // A virtual round's message that the previous round's pass computed, as a polynomial in that round's challenge.
    let mut fused_next: Option<NextMessage> = None;
    for i in 0..n {
        let start = std::time::Instant::now();
        // With per-point claims, Q_j(1) follows from claim_j = s_j(0) + s_j(1) (Gruen), so the
        // kernels skip it; without them (or when pi_j tau_j,i = 0) they compute it.
        let inv: Option<Vec<K>> = claims.as_ref().and_then(|_| pi.iter().zip(tau).map(|(&p, t)| (p * t[i]).inverse()).collect());
        let s1 = inv.is_none();
        // The dense products' sums of a virtual round, from the source's pass.
        let mut psums: Option<[K; 6]> = None;
        let (mut q, counts) = if let Some(poly) = fused_next.take() {
            // The previous round's pass computed this one as a polynomial in its challenge.
            let r = point[i - 1];
            (poly.iter().map(|c| c.map(|[c0, c1, c2]| c0 + r * (c1 + r * c2))).collect(), None)
        } else if i < full {
            let split: Vec<SplitEq> = tau.iter().map(|t| SplitEq::new(&t[i + 1..])).collect();
            let level = src.level(&point);
            let fused = if i + 1 < full {
                let next: Vec<SplitEq> = tau.iter().map(|t| SplitEq::new(&t[i + 2..])).collect();
                level.message_fused(&lay.terms, &split, &next)
            } else {
                None
            };
            match fused {
                Some((q, poly)) => {
                    fused_next = Some(poly);
                    (q, None)
                }
                None => {
                    let q = level.message_split(&lay.terms, &split, s1);
                    psums = level.product_sums();
                    (q, None)
                }
            }
        } else if i < virt {
            (src.level(&point).message(&lay.terms, &e, s1), None)
        } else if let Some((q, counts)) = pending.take() {
            (q, Some(counts))
        } else {
            let (q, counts) = kern.message(m.as_ref().unwrap(), &e, s1);
            (q, Some(counts))
        };
        // The stored rounds' kernels read the stored rows; a repeated tail row adds its pairs here.
        if let Some(tq) = m.as_ref().filter(|_| i >= virt).and_then(|m| kern.tail_message(m, &e, s1)) {
            for (a, b) in q.iter_mut().zip(tq) {
                for x in 0..3 {
                    a[x] += b[x];
                }
            }
        }
        let t_msg = start.elapsed().as_secs_f64();
        // Q_j as (Q(0), Q(1), Q(inf)).
        let mut big_q = vec![[zero(); 3]; tau.len()];
        for ((qt, &(j, _, _)), &sc) in q.iter().zip(&lay.terms).zip(scale) {
            for x in 0..3 {
                big_q[j][x] += sc * qt[x];
            }
        }
        let fused = extras_msg.take();
        for (k, (j, x)) in extras.iter().enumerate() {
            if let Some(f) = &fused {
                big_q[*j][0] += f[k].0;
                big_q[*j][1] += f[k].1;
                continue;
            }
            // Unreduced per task (one reduction each).
            let (x0, x1) = x
                .par_chunks(EXTRA_CHUNK)
                .zip(e[*j].par_chunks(EXTRA_CHUNK / 2))
                .map(|(xs, ej)| {
                    let (mut a, mut b) = (Wide::zero(), Wide::zero());
                    for (p, &w) in ej[..xs.len() / 2].iter().enumerate() {
                        let w = Mul::new(w);
                        a.madd(&w, V::at(xs, 2 * p));
                        b.madd(&w, V::at(xs, 2 * p + 1));
                    }
                    (a.get(), b.get())
                })
                .reduce(|| (zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1));
            big_q[*j][0] += x0;
            big_q[*j][1] += x1;
        }
        let output = match prods.as_deref() {
            None => [zero(); 3],
            Some(pr) if i < virt => pr.apply(psums.take().expect("a source with products sums them in its virtual rounds"), &mut big_q[2]),
            Some(pr) => pr.message(&e[2], &mut big_q[2]),
        };
        if let (Some(inv), Some(cl)) = (&inv, &claims) {
            for j in 0..tau.len() {
                // pi_j (a_j Q_j(0) + tau_j,i Q_j(1)) = claim_j, with a_j = 1 + tau_j,i.
                big_q[j][1] = (cl[j] + pi[j] * (one() + tau[j][i]) * big_q[j][0]) * inv[j];
            }
        }
        // s(X) = sum_j pi_j ((1 + tau_j,i) + X) Q_j(X), Q_j = c0 + c1 X + c2 X^2.
        let [q0, q1, qi] = output;
        let mut s = [q0, q1 + q0 + qi, qi, zero()];
        for (j, &[q0, q1, qi]) in big_q.iter().enumerate() {
            let c = [q0, q1 + q0 + qi, qi];
            let a = one() + tau[j][i];
            for (d, &cd) in c.iter().enumerate() {
                s[d] += pi[j] * a * cd;
                s[d + 1] += pi[j] * cd;
            }
        }
        let r = prove_round(tr, &s, grind);
        point.push(r);
        if let Some(cl) = &mut claims {
            for (j, &[q0, q1, qi]) in big_q.iter().enumerate() {
                let qr = q0 + r * ((q1 + q0 + qi) + r * qi);
                cl[j] = pi[j] * (one() + tau[j][i] + r) * qr;
            }
        }
        for (p, t) in pi.iter_mut().zip(tau) {
            *p *= eq1(t[i], r);
        }
        if let Some(pr) = prods.as_deref_mut() {
            pr.bind(r);
        }
        if i + 1 == full && i + 1 < n {
            e = tau.iter().map(|t| crate::field::eq::eq_table_par(&t[i + 2..])).collect();
        } else if i + 1 > full && i + 1 < n {
            #[cfg(not(zmm))]
            for ej in e.iter_mut() {
                let next = crate::runtime::pool::collect(ej.len() / 2, |j| ej[2 * j] + ej[2 * j + 1]);
                crate::runtime::pool::give(std::mem::replace(ej, next));
            }
            // e[j] summed over its low variable is eq(tau_j[i + 2..], .): computed afresh (one
            // product per entry, written once) instead of a pass reading the old table.
            #[cfg(zmm)]
            for (ej, t) in e.iter_mut().zip(tau) {
                let next = crate::field::eq::eq_table_par(&t[i + 2..]);
                crate::runtime::pool::give(std::mem::replace(ej, next));
            }
        }
        let t_b = std::time::Instant::now();
        // The next round's s1, as the next iteration derives it.
        let s1_next = || claims.is_none() || pi.iter().zip(tau).any(|(&p, t)| p == zero() || t[i + 1] == zero());
        if i + 1 == virt && i + 1 < n {
            // Materialize the first stored level directly, with its round's message per segment.
            let s1n = s1_next();
            let level = src.level(&point);
            let (mm, parts) = level.materialize_then(1 << (n - virt), lay.stride(), |sg, seg| {
                let half = (seg.offsets.len() - 1) / 2;
                kern.segment_message(seg, sg * half, &e, s1n)
            });
            handed = level.extras(&e);
            if let Some(pr) = prods.as_deref_mut() {
                let (rows, padding) = level.product_rows().expect("a source with products hands over their rows");
                pr.set_rows(rows, padding);
            }
            let (gs, cs): (Vec<Vec<[K; 3]>>, Vec<Vec<u32>>) = parts.into_iter().unzip();
            pending = Some((reduce_terms(gs, lay.terms.len()), cs));
            m = Some(mm);
        } else if i + 1 == virt {
            let level = src.level(&point);
            if let Some(pr) = prods.as_deref_mut() {
                let (rows, padding) = level.product_rows().expect("a source with products hands over their rows");
                pr.set_rows(rows, padding);
            }
            m = Some(level.materialize(1 << (n - virt), lay.stride()));
        } else if i >= virt && i + 1 < n {
            // Bind, with the next round's message.
            let (bound, msg) = kern.bind_message(m.take().unwrap(), r, counts.unwrap(), &e, s1_next());
            m = Some(bound);
            pending = msg;
        } else if i >= virt {
            m = Some(kern.bind(m.take().unwrap(), r, counts.unwrap()));
        }
        let t_bind = t_b.elapsed().as_secs_f64();
        #[cfg(zmm)]
        if i + 1 < n {
            // Fold each extra and sum the next round's pairs (weights e, already updated) in the
            // same pass, instead of a fold pass and a message pass reading the folded table.
            extras_msg = Some(
                extras
                    .iter_mut()
                    .map(|(j, x)| fold_extra(x, r, &e[*j]))
                    .collect(),
            );
        } else {
            for (_, x) in extras.iter_mut() {
                super::fold_table(x, r);
            }
        }
        #[cfg(not(zmm))]
        for (_, x) in extras.iter_mut() {
            super::fold_table(x, r);
        }
        // The extras handed over at the first stored level are bound there already: they join after the fold.
        if !handed.is_empty() {
            let (xs, sums): (Vec<_>, Vec<_>) = std::mem::take(&mut handed).into_iter().unzip();
            extras.extend(xs);
            // Without the fused fold (no ZMM) the next round sums every extra itself.
            if let Some(f) = &mut extras_msg {
                f.extend(sums);
            }
        }
        if trace && (i < 7 || i + 1 == n) {
            let entries = m.as_ref().map_or(0, |m| m.len());
            let kind = if i < virt { "virtual" } else { "stored" };
            eprintln!("  cycle round {i} ({kind}): -> {entries} entries, {:.4}s (message {t_msg:.4}s, bind {t_bind:.4}s)", start.elapsed().as_secs_f64());
        }
    }
    (point, m.unwrap())
}
