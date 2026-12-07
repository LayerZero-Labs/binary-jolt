//! Register read and write checks over 128 initially zero cells (J8.4).

mod grouped;
mod rows;
mod trace;

use super::ram::{address_rounds, AddressTerms};
use super::sparse::{cycle_rounds_from, CycleMajor, ExtraInput, Layout, MultiFold};
use super::{
    prove_val_eval_tail, split_point, verify_val_eval, word_mle_multi, Phases, TwistOutput, ValEval, WordFold,
    ADDRESS_LOSS, CYCLE_LOSS, GAMMA_LOSS, WORD_VARS,
};
use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::{roles, Component};
use crate::field::eq::{eq_eval, eq_table, eq_table_par};
use crate::protocol::{
    grind_bits, one, verify_rounds, zero, Claim, EqAddrClaim, Error, Poly, ProverTr, Result, Segment, VerifierTr, K,
};
use crate::field::simd::{Wide, V};
use rayon::prelude::*;
use rows::{virtual_rounds, Rows};
use trace::{Trace, PORTS, WRITE};
pub use trace::RegisterColumns;

/// Jolt (jolt.md J8.4): 128 cells, 7-bit addresses; every cell starts at 0 (M0 = 0).
pub const LOG_CELLS: usize = 7;
pub const CELLS: usize = 1 << LOG_CELLS;

/// Output: Mosaic claims [Inc_reg(o_w ‖ r_t) per write point, then Inc_reg(o_q ‖ r') per value
/// point] and address claims [RA1(r_t), RA2(r_t), WA(r_t) (each if read), WA(r')], rho = r_k.
pub type RegOut = TwistOutput;

/// z columns of the committed address bits ra1, ra2, wa, low bit first.
struct Bits([Vec<usize>; PORTS]);

impl Bits {
    /// The circuit's ra1, ra2, wa segments, 7 bits each.
    fn new(c: &Circuit) -> Result<Self> {
        let seg = |name: &str| match c.segments.get(name) {
            Some(v) if v.len() == LOG_CELLS => Ok(v.clone()),
            _ => Err(Error::Reject("register address columns")),
        };
        Ok(Bits([seg(roles::RA1)?, seg(roles::RA2)?, seg(roles::WA)?]))
    }

    /// The columns given directly, 7 bits per port.
    fn of(bits: [Vec<usize>; PORTS]) -> Result<Self> {
        if bits.iter().all(|b| b.len() == LOG_CELLS) {
            Ok(Bits(bits))
        } else {
            Err(Error::Reject("register address columns"))
        }
    }
}

/// The input list, numbered: distinct points in order of first appearance.
struct Plan<'a> {
    /// Distinct cycle points t.
    cycle: Vec<&'a [K]>,
    /// Distinct value points o.
    value: Vec<&'a [K]>,
    /// Value-point indices of the distinct write points.
    write: Vec<usize>,
    /// Distinct (cycle, value) index pairs.
    terms: Vec<(usize, usize)>,
    /// Per claim: (port, cycle index, value index, term index).
    claims: Vec<(usize, usize, usize, usize)>,
    values: Vec<K>,
    /// Ports some claim reads.
    used: [bool; PORTS],
}

fn index_of<T: PartialEq + Copy>(list: &mut Vec<T>, x: T) -> usize {
    list.iter().position(|&y| y == x).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

impl<'a> Plan<'a> {
    fn new(inputs: &'a [Claim]) -> Result<Self> {
        let len = inputs.first().map_or(0, |c| c.point.len());
        if len <= WORD_VARS {
            return Err(Error::Reject("register Twist input claims"));
        }
        let mut p = Plan {
            cycle: vec![],
            value: vec![],
            write: vec![],
            terms: vec![],
            claims: vec![],
            values: vec![],
            used: [false; PORTS],
        };
        for c in inputs {
            let port = match c.poly {
                Poly::Virtual(Segment::Rv1) => 0,
                Poly::Virtual(Segment::Rv2) => 1,
                Poly::Virtual(Segment::Wv) => WRITE,
                _ => return Err(Error::Reject("register Twist input claims")),
            };
            if c.point.len() != len {
                return Err(Error::Reject("register Twist input claims"));
            }
            let (o, t) = split_point(&c.point);
            let (j, q) = (index_of(&mut p.cycle, t), index_of(&mut p.value, o));
            if port == WRITE {
                index_of(&mut p.write, q);
            }
            let term = index_of(&mut p.terms, (j, q));
            p.claims.push((port, j, q, term));
            p.values.push(c.value);
            p.used[port] = true;
        }
        // The stage's shapes: Spartan's claims and the store Router's, and the M Router's when the image has M
        // instructions; each at its own (value, cycle) point.
        if !matches!((p.terms.len(), p.value.len()), (2, 2) | (3, 3)) {
            return Err(Error::Reject("register Twist claim shape"));
        }
        Ok(p)
    }

    /// Per term, the gamma weight of each port in its address coefficient.
    fn weights(&self, g: &[K]) -> Vec<[K; PORTS]> {
        let mut w = vec![[zero(); PORTS]; self.terms.len()];
        for (&(port, _, _, term), &gi) in self.claims.iter().zip(g) {
            w[term][port] += gi;
        }
        w
    }

    /// Position of value point q among the write points.
    fn write_index(&self, q: usize) -> usize {
        self.write.iter().position(|&w| w == q).expect("write point")
    }
}

/// Dense extra terms: (cycle point, x(t) for every cycle).
type Extras = Vec<(usize, Vec<K>)>;

/// A dense extra term x(t) = f(inc_t) over the cycles, with the first cycle round's pair sums
/// (sum_p eq(tau[1..], p) x(2p), sum_p eq(tau[1..], p) x(2p + 1)) from the same pass: eq(tau[1..], p)
/// splits as lo(p_lo) hi(p_hi), so each block of pairs sharing p_hi sums its lo-weighted entries
/// and is scaled once. Padding-aware: x is 0 from `live` on (zero increments), and is stored up to
/// there in whole blocks and [`sparse::EXTRA_CHUNK`]s (the cycle rounds read it so).
fn extra_with_sums(f: &WordFold, inc: &[u64], tau: &[K], live: usize) -> (Vec<K>, (K, K)) {
    let t = inc.len();
    assert!(t == 1 << tau.len() && !tau.is_empty());
    let rest = &tau[1..];
    let split = rest.len() / 2;
    let (lo, hi) = (eq_table(&rest[..split]), eq_table(&rest[split..]));
    let blk = 2 * lo.len();
    let chunk = blk.max(super::sparse::EXTRA_CHUNK);
    let stored = live.next_multiple_of(chunk).max(chunk).min(t);
    let mut x: Vec<K> = crate::runtime::pool::storage(stored);
    let sums = x.spare_capacity_mut()[..stored]
        .par_chunks_mut(blk)
        .zip(hi.par_iter())
        .enumerate()
        .map(|(h, (o, &eh))| {
            let (mut a, mut b) = (Wide::zero(), Wide::zero());
            for (l, (pair, &el)) in o.chunks_exact_mut(2).zip(&lo).enumerate() {
                let u = h * blk + 2 * l;
                let (x0, x1) = (f.fold(inc[u]), f.fold(inc[u + 1]));
                pair[0].write(x0);
                pair[1].write(x1);
                a.madd2(V::of(el), V::of(x0));
                b.madd2(V::of(el), V::of(x1));
            }
            (eh * a.get(), eh * b.get())
        })
        .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1));
    // SAFETY: the blocks cover the stored entries, each written once above.
    unsafe { x.set_len(stored) };
    (x, sums)
}

/// Run the cycle rounds with the first `virt` built from the trace.
#[allow(clippy::too_many_arguments)]
fn rounds_from_trace<P: ProverTr + ?Sized>(
    tr: &mut P,
    trace: &Trace,
    comb: &[[K; 8]],
    mf: &MultiFold,
    lay: &Layout,
    cycle: &[&[K]],
    scale: &[K],
    extra_folds: &[(usize, WordFold)],
    claims: Vec<K>,
    virt: usize,
) -> (Vec<K>, CycleMajor) {
    macro_rules! shapes {
        ($($n:literal),*) => {
            match comb.len() {
                $($n => {
                    let comb = comb.try_into().unwrap();
                    let grouped = grouped::Grouped::<$n>::new::<$n>(trace, virt, &comb, mf, &lay.terms, cycle);
                    let rows = Rows::<$n, $n> { trace, comb, mf, grouped };
                    let bind = |r: &[K]| rows.grouped.as_ref().unwrap().bind_extras(r, trace.inc, extra_folds);
                    let extras = if rows.grouped.is_some() {
                        ExtraInput::AfterVirtual(&bind)
                    } else {
                        let (dense, first): (Extras, Vec<_>) = extra_folds.iter().map(|(j, fold)| {
                            let (x, sums) = extra_with_sums(fold, trace.inc, cycle[*j], trace.tail);
                            ((*j, x), sums)
                        }).unzip();
                        ExtraInput::Dense { rows: dense, first: Some(first) }
                    };
                    cycle_rounds_from(tr, &rows, virt, lay.stride(), lay, cycle, scale, extras, Some(claims), grind_bits(CYCLE_LOSS))
                })*
                _ => unreachable!("Plan admits two shapes"),
            }
        };
    }
    shapes!(2, 3)
}

/// [RA1, RA2, WA](k, r) for every cell k: bucketed sums of eq(r, t). Padding-aware: the blocks of
/// cycles inside the halted tail are not read; their eq mass goes to the tail's ports.
fn address_mles(trace: &Trace, r: &[K]) -> [Vec<K>; 3] {
    let lo_vars = r.len() / 2;
    let lo = eq_table(&r[..lo_vars]);
    let hi = eq_table_par(&r[lo_vars..]);
    let w = lo.len();
    let live = trace.tail.div_ceil(w);
    // Per task a heap accumulator of the 3 C sums (C = 128 cells) and a heap row of one block's bucket sums: no
    // C-sized value crosses rayon's split recursion (a map/reduce over [[K; C]; 3] values puts several in every
    // recursion frame and overflowed the 2 MiB rayon worker stack at n = 26).
    let add = |mut a: Vec<K>, b: Vec<K>| {
        for (x, y) in a.iter_mut().zip(&b) {
            *x += *y;
        }
        a
    };
    let acc = hi[..live]
        .par_iter()
        .enumerate()
        .fold(
            || (vec![zero(); PORTS * CELLS], vec![zero(); PORTS * CELLS]),
            |(mut acc, mut b), (h, &eh)| {
                b.fill(zero());
                for (l, &el) in lo.iter().enumerate() {
                    let a = trace.ports(h * w + l);
                    for s in 0..PORTS {
                        b[s * CELLS + a[s]] += el;
                    }
                }
                for (x, y) in acc.iter_mut().zip(&b) {
                    *x += eh * *y;
                }
                (acc, b)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(|| vec![zero(); PORTS * CELLS], add);
    let mut sums: [Vec<K>; 3] = std::array::from_fn(|s| acc[s * CELLS..(s + 1) * CELLS].to_vec());
    if live < hi.len() {
        let (mass, a) = (crate::subprotocols::sumcheck::tail::hole_mass(&hi, live..hi.len()), trace.ports(trace.len() - 1));
        for s in 0..PORTS {
            sums[s][a[s]] += mass;
        }
    }
    sums
}

/// Read/write-checking values sent at (r_k, r_t).
struct Opened {
    /// Val_o(r_k, r_t) per value point.
    val: Vec<K>,
    /// Inc_reg(o, r_t) per write point.
    inc: Vec<K>,
    /// RA1, RA2, WA at (r_k, r_t), for the ports some claim reads.
    addr: [Option<K>; PORTS],
}

fn output(bits: &Bits, plan: &Plan, r_t: Vec<K>, r_k: Vec<K>, o: Opened, ve: ValEval) -> RegOut {
    let inc = |nu: &[K], r: &[K], value: K| Claim { poly: Poly::Committed(Component::IncReg), point: [nu, r].concat(), value };
    let addr = |b: &Vec<usize>, point: &[K], value: K| EqAddrClaim { bits: b.clone(), rho: r_k.clone(), point: point.to_vec(), value };
    let mut mosaic: Vec<Claim> = plan.write.iter().zip(&o.inc).map(|(&q, &v)| inc(plan.value[q], &r_t, v)).collect();
    mosaic.extend(plan.value.iter().zip(&ve.inc).map(|(nu, &v)| inc(nu, &ve.r_val, v)));
    let mut addrs: Vec<EqAddrClaim> =
        bits.0.iter().zip(o.addr).filter_map(|(b, v)| v.map(|v| addr(b, &r_t, v))).collect();
    addrs.push(addr(&bits.0[WRITE], &ve.r_val, ve.addr));
    TwistOutput { mosaic, addr: addrs, val: o.val, r_t, r_k, r_val: ve.r_val }
}

/// Prove the guest trace's register claims.
pub fn prove_columns<P: ProverTr + ?Sized>(tr: &mut P, circuit: &Circuit, trace: RegisterColumns<'_>, inputs: &[Claim]) -> Result<RegOut> {
    prove_file(tr, Bits::new(circuit)?, trace, inputs)
}

/// [`prove_columns`] with the z columns of the address bits [ra1, ra2, wa] (7 each, low bit first)
/// supplied directly by the caller.
#[doc(hidden)]
pub fn prove_bits<P: ProverTr + ?Sized>(tr: &mut P, bits: [Vec<usize>; 3], trace: RegisterColumns<'_>, inputs: &[Claim]) -> Result<RegOut> {
    prove_file(tr, Bits::of(bits)?, trace, inputs)
}

/// The address rounds over the 128 cells of the S slot tables `slots`; returns r_k and the slots there.
fn cell_rounds<P: ProverTr + ?Sized, const S: usize>(tr: &mut P, slots: &[Vec<K>], terms: &AddressTerms) -> (Vec<K>, Vec<K>) {
    let entries = (0..CELLS).map(|k| (k as u64, std::array::from_fn(|s| slots[s][k]))).collect();
    let (r_k, fin) = address_rounds::<P, S>(tr, entries, LOG_CELLS, terms, grind_bits(ADDRESS_LOSS));
    (r_k, fin.to_vec())
}

fn prove_file<P: ProverTr + ?Sized>(tr: &mut P, bits: Bits, columns: RegisterColumns<'_>, inputs: &[Claim]) -> Result<RegOut> {
    if columns.ports.len() != columns.len() {
        return Err(Error::Witness("register Twist: ports and Inc_reg of different lengths"));
    }
    let plan = Plan::new(inputs)?;
    let n = plan.cycle[0].len();
    if columns.len() != 1 << n {
        return Err(Error::Witness("register Twist trace length"));
    }
    let mut ph = Phases::new("register twist");
    tr.grind(grind_bits(GAMMA_LOSS));
    let g = tr.challenges(inputs.len());
    let weights = plan.weights(&g);
    let (nt, nq) = (plan.terms.len(), plan.value.len());
    if std::env::var_os("MAGNETAR_TWIST_TRACE").is_some() {
        eprintln!("[register twist] shape: terms={nt} values={nq} points={} claims={}", plan.cycle.len(), inputs.len());
    }
    let folds: Vec<WordFold> = plan.value.iter().map(|o| WordFold::at(o)).collect();
    // Term tau = (j, q) has address slot tau: sum_ports weight * indicator, and value slot q.
    let lay = Layout {
        ra: nt,
        folds: folds.iter().collect(),
        terms: plan.terms.iter().enumerate().map(|(tau, &(j, q))| (j, tau, q)).collect(),
    };
    // comb[tau][mask]: the slot value for an access pattern (bit s: the cell is port s's address).
    let comb: Vec<[K; 8]> = weights
        .iter()
        .map(|w| std::array::from_fn(|mask| (0..PORTS).filter(|s| mask >> s & 1 == 1).fold(zero(), |a, s| a + w[s])))
        .collect();

    let trace = Trace::of(columns).ok_or(Error::Witness("register address outside the 128 cells"))?;
    ph.mark("trace");
    let mf = MultiFold::new(&lay.folds);
    // Per cycle point with writes, fold the word at sum_i gamma_i eq(o_i, .).
    // The grouped rounds bind the write term before materializing these values.
    let extra_folds: Vec<_> = (0..plan.cycle.len())
        .filter_map(|j| {
            let mut wsum = vec![zero(); 64];
            let mut any = false;
            for (&(port, cj, q, _), &gi) in plan.claims.iter().zip(&g) {
                if port == WRITE && cj == j {
                    any = true;
                    for (x, e) in wsum.iter_mut().zip(eq_table(plan.value[q])) {
                        *x += gi * e;
                    }
                }
            }
            any.then(|| (j, WordFold::new(&wsum)))
        })
        .collect();
    ph.mark("increment fold tables");
    let scale = vec![one(); nt];
    // Per cycle point, the batched claim of its part (the honest inputs' sums).
    let mut claims = vec![zero(); plan.cycle.len()];
    for (&(_, j, _, _), (&gi, &v)) in plan.claims.iter().zip(g.iter().zip(&plan.values)) {
        claims[j] += gi * v;
    }
    let (r_t, m) = rounds_from_trace(tr, &trace, &comb, &mf, &lay, &plan.cycle, &scale, &extra_folds, claims, virtual_rounds(n));
    ph.mark("cycle rounds");

    // Address rounds over the 128 cells.
    let ports = address_mles(&trace, &r_t);
    let write_folds: Vec<&WordFold> = plan.write.iter().map(|&q| &folds[q]).collect();
    let inc_rt = if write_folds.is_empty() { vec![] } else { word_mle_multi(&r_t, |u| trace.inc[u], &MultiFold::new(&write_folds), trace.tail) };
    // Slots [RA1, RA2, WA, Val_q..] over the 128 cells; cells no cycle touches keep M0 = 0.
    let mut vals = vec![vec![zero(); CELLS]; nq];
    let (ks, metas) = m.into_row();
    for (e, meta) in ks.chunks(lay.stride()).zip(&metas) {
        for q in 0..nq {
            vals[q][meta.col as usize] = e[nt + q];
        }
    }
    let e_r: Vec<K> = plan.cycle.iter().map(|t| eq_eval(t, &r_t)).collect();
    let lin = plan
        .claims
        .iter()
        .zip(&g)
        .filter(|((port, ..), _)| *port == WRITE)
        .fold(zero(), |a, (&(_, j, q, _), &gi)| a + gi * e_r[j] * inc_rt[plan.write_index(q)]);
    // Term tau = (j, q): e_r[j] (sum_ports w_tau,s RA_s) Val_q, one product per port it reads.
    let terms = AddressTerms {
        prods: plan
            .terms
            .iter()
            .zip(&weights)
            .flat_map(|(&(j, q), w)| { let e = e_r[j]; (0..PORTS).filter(|&s| w[s] != zero()).map(move |s| (e * w[s], s, PORTS + q)) })
            .collect(),
        lins: if plan.used[WRITE] { vec![(lin, WRITE)] } else { vec![] },
        masks: vec![],
    };
    let slots = [ports.to_vec(), vals].concat();
    let (r_k, fin) = match nq {
        2 => cell_rounds::<P, 5>(tr, &slots, &terms),
        _ => cell_rounds::<P, 6>(tr, &slots, &terms),
    };
    let opened = Opened {
        val: fin[PORTS..].to_vec(),
        inc: inc_rt,
        addr: std::array::from_fn(|s| plan.used[s].then_some(fin[s])),
    };
    tr.send(&opened.val);
    tr.send(&opened.inc);
    tr.send(&opened.addr.iter().flatten().copied().collect::<Vec<K>>());
    ph.mark("address rounds");

    // Val evaluation over every value point.
    let ve = prove_val_eval_tail(tr, &r_k, &r_t, |u| trace.wa(u), |u| trace.inc[u], &plan.value, trace.tail);
    ph.mark("val evaluation");
    Ok(output(&bits, &plan, r_t, r_k, opened, ve))
}

/// Verify the guest register file using seven address rounds for its 128 cells.
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, circuit: &Circuit, inputs: &[Claim]) -> Result<RegOut> {
    verify_file(tr, Bits::new(circuit)?, inputs)
}

/// [`verify`] with the address columns given directly (as [`prove_bits`]).
#[doc(hidden)]
pub fn verify_bits<V: VerifierTr + ?Sized>(tr: &mut V, bits: [Vec<usize>; 3], inputs: &[Claim]) -> Result<RegOut> {
    verify_file(tr, Bits::of(bits)?, inputs)
}

fn verify_file<V: VerifierTr + ?Sized>(tr: &mut V, bits: Bits, inputs: &[Claim]) -> Result<RegOut> {
    let plan = Plan::new(inputs)?;
    let n = plan.cycle[0].len();
    tr.check_grind(grind_bits(GAMMA_LOSS))?;
    let g = tr.challenges(inputs.len());
    let claim = g.iter().zip(&plan.values).fold(zero(), |acc, (&gi, &v)| acc + gi * v);
    let (r_t, c) = verify_rounds(tr, claim, n, 3, grind_bits(CYCLE_LOSS))?;
    let (r_k, c) = verify_rounds(tr, c, LOG_CELLS, 2, grind_bits(ADDRESS_LOSS))?;
    let val = tr.recv(plan.value.len())?;
    let inc = tr.recv(plan.write.len())?;
    let mut addr = [None; PORTS];
    for (s, a) in addr.iter_mut().enumerate() {
        if plan.used[s] {
            *a = Some(tr.recv(1)?[0]);
        }
    }
    let e_r: Vec<K> = plan.cycle.iter().map(|t| eq_eval(t, &r_t)).collect();
    let want = plan.claims.iter().zip(&g).fold(zero(), |acc, (&(port, j, q, _), &gi)| {
        let a = addr[port].expect("read port");
        let v = if port == WRITE { val[q] + inc[plan.write_index(q)] } else { val[q] };
        acc + gi * e_r[j] * a * v
    });
    if c != want {
        return Err(Error::Reject("register Twist read/write final identity"));
    }
    // Val - M0 = Val: every cell starts at 0.
    let ve = verify_val_eval(tr, &r_t, &val)?;
    Ok(output(&bits, &plan, r_t, r_k, Opened { val, inc, addr }, ve))
}
