//! The register Twist's fast prover against a dense reference. The fast prover builds its first cycle rounds and its
//! first stored level from the trace (`rows`, `trace`) with per-cell accumulators that are read only where a cell set
//! records their first write: a broken rule there reads memory never written, so these tests pin the values those
//! passes produce. The reference tabulates the cycle polynomial over every (cycle, cell) and binds it round by round,
//! with no trace pass, no sparse matrix and no lane arithmetic; the transcript steps around the cycle rounds are the
//! prover's. Equal NARG bytes mean equal round messages, claims and values sent.
//!
//! The lane back end is the build's: four-lane ZMM kernels where the build has AVX-512F and VPCLMULQDQ (`cfg(zmm)`),
//! arrays elsewhere. Run these tests in both builds to cover both.

use super::*;
use crate::field::eq::eq_table;
use crate::protocol::{jt, prove_round, TestRng};
use crate::subprotocols::twist::sparse::Meta;

/// The lane back end of this build, for the test log.
fn lanes() -> &'static str {
    if cfg!(zmm) {
        "four-lane ZMM (AVX-512F and VPCLMULQDQ)"
    } else {
        "arrays (no ZMM)"
    }
}

/// The z columns of the address bits as the tests give them: ra1, ra2, wa, 7 bits each.
fn bits() -> [Vec<usize>; PORTS] {
    std::array::from_fn(|p| (LOG_CELLS * p..LOG_CELLS * (p + 1)).collect())
}

/// Folding a word at a value point o: the sum of eq(o, b) over the word's set bits b, from byte tables built here from
/// eq(o, .) alone.
struct Fold([[K; 256]; 8]);

impl Fold {
    fn at(o: &[K]) -> Self {
        let e = eq_table(o);
        Fold(std::array::from_fn(|g| {
            std::array::from_fn(|b| {
                (0..8)
                    .filter(|i| b >> i & 1 == 1)
                    .fold(zero(), |a, i| a + e[8 * g + i])
            })
        }))
    }

    fn of(&self, w: u64) -> K {
        (0..8).fold(zero(), |a, g| a + self.0[g][(w >> (8 * g)) as usize & 0xff])
    }
}

/// A register trace: per cycle the ports (ra1 | ra2 << 8 | wa << 16) and the increment written at wa.
struct Run {
    ports: Vec<u32>,
    inc: Vec<u64>,
}

/// How a trace uses the register file.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// A few cells: cell 0 read and written with zero increments, cells 9 and 10 read and never written, cell 77
    /// written once, cells 1 to 4 read and written, some writes of a zero increment; the other cells never accessed.
    Sparse,
    /// Every port on a random cell of the 128, and a nonzero increment written, every cycle.
    EveryPort,
    /// Ports on four cells, so that two or three ports of a cycle often share one.
    SharedPorts,
}

impl Run {
    /// A trace of 2^n cycles of `kind` up to `tail`; from there on the halted tail (the last cycle's ports, no write).
    fn new(kind: Kind, n: usize, tail: usize, rng: &mut TestRng) -> Self {
        let t = 1usize << n;
        let pack = |a: [usize; PORTS]| (a[0] | a[1] << 8 | a[2] << 16) as u32;
        let (mut ports, mut inc) = (vec![0u32; t], vec![0u64; t]);
        let once = rng.next_u64() as usize % tail.max(1);
        for u in 0..tail {
            let r = rng.next_u64();
            let (a, x) = match kind {
                Kind::Sparse => {
                    let read = |b: u64| [0, 1, 2, 3, 4, 9, 10][(b % 7) as usize];
                    if u == once {
                        ([read(r), read(r >> 8), 77], rng.next_u64() | 1)
                    } else {
                        let w = (r >> 16) as usize % 5;
                        let x = if w == 0 || (r >> 32).is_multiple_of(4) {
                            0
                        } else {
                            rng.next_u64() >> ((r >> 40) % 64)
                        };
                        ([read(r), read(r >> 8), w], x)
                    }
                }
                Kind::EveryPort => (
                    [
                        r as usize % CELLS,
                        (r >> 8) as usize % CELLS,
                        (r >> 16) as usize % CELLS,
                    ],
                    rng.next_u64() | 1,
                ),
                Kind::SharedPorts => (
                    [
                        r as usize % 4,
                        (r >> 8) as usize % 4,
                        (r >> 16) as usize % 4,
                    ],
                    if (r >> 32).is_multiple_of(3) {
                        0
                    } else {
                        rng.next_u64()
                    },
                ),
            };
            ports[u] = pack(a);
            inc[u] = x;
        }
        let r = rng.next_u64();
        ports[tail..].fill(pack([
            r as usize % CELLS,
            (r >> 8) as usize % CELLS,
            (r >> 16) as usize % CELLS,
        ]));
        Run { ports, inc }
    }

    fn len(&self) -> usize {
        self.inc.len()
    }

    fn columns(&self) -> RegisterColumns<'_> {
        RegisterColumns {
            ports: &self.ports,
            inc_reg: &self.inc,
        }
    }

    /// (ra1, ra2, wa) of cycle u.
    fn port(&self, u: usize) -> [usize; PORTS] {
        let p = self.ports[u] as usize;
        [p & 0xff, (p >> 8) & 0xff, p >> 16]
    }

    /// The words each port reads or writes, per cycle: Rv1 and Rv2 before the cycle's write, Wv after it.
    fn words(&self) -> [Vec<u64>; PORTS] {
        let mut regs = [0u64; CELLS];
        let mut w = [vec![], vec![], vec![]];
        for u in 0..self.len() {
            let a = self.port(u);
            w[0].push(regs[a[0]]);
            w[1].push(regs[a[1]]);
            regs[a[WRITE]] ^= self.inc[u];
            w[2].push(regs[a[WRITE]]);
        }
        w
    }
}

/// The honest claim on `seg` at `point` (value point, then cycle point): sum_t eq(r, t) fold_o(word(t)).
fn claim(seg: Segment, words: &[u64], point: &[K]) -> Claim {
    let (o, r) = point.split_at(WORD_VARS);
    let (f, e) = (Fold::at(o), eq_table(r));
    let value = words
        .par_iter()
        .zip(e.par_iter())
        .map(|(&w, &e)| e * f.of(w))
        .reduce(zero, |a, b| a + b);
    Claim {
        poly: Poly::Virtual(seg),
        point: point.to_vec(),
        value,
    }
}

/// Which claims the Twist takes, as the stage's producers give them.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Spartan's Rv1, Rv2 and Wv at one point, the store Router's Rv2 at another.
    Two,
    /// And DL-B's Rv1 and Rv2 at a third.
    Three,
    /// As `Three` with a Wv claim at the third point too (two write points).
    TwoWrites,
    /// As `Two` with the second claim at the first one's cycle point (one cycle point, two value points).
    SharedCycle,
}

/// The input claims of `shape` on `run`, at random points; with `zeros`, the first cycle point has zero coordinates
/// (rounds 0, n/2 and n-1), where the prover computes q(1) instead of taking it from the claims.
fn inputs(shape: Shape, run: &Run, n: usize, zeros: bool, rng: &mut TestRng) -> Vec<Claim> {
    let words = run.words();
    let mut p1 = rng.ks(WORD_VARS + n);
    if zeros {
        for i in [0, n / 2, n - 1] {
            p1[WORD_VARS + i] = zero();
        }
    }
    let p2 = match shape {
        Shape::SharedCycle => [rng.ks(WORD_VARS), p1[WORD_VARS..].to_vec()].concat(),
        _ => rng.ks(WORD_VARS + n),
    };
    let p3 = rng.ks(WORD_VARS + n);
    let c = |s: Segment, p: &[K]| {
        let port = match s {
            Segment::Rv1 => 0,
            Segment::Rv2 => 1,
            _ => WRITE,
        };
        claim(s, &words[port], p)
    };
    let mut claims = vec![
        c(Segment::Rv1, &p1),
        c(Segment::Rv2, &p1),
        c(Segment::Wv, &p1),
        c(Segment::Rv2, &p2),
    ];
    match shape {
        Shape::Two | Shape::SharedCycle => {}
        Shape::Three => claims.extend([c(Segment::Rv1, &p3), c(Segment::Rv2, &p3)]),
        Shape::TwoWrites => claims.extend([c(Segment::Wv, &p3), c(Segment::Rv1, &p3)]),
    }
    claims
}

/// The cycle polynomial in dense tables over every (cycle, cell), bound round by round: per term tau = (j, q),
/// eq(tau_j, t) (sum_k ra_tau(k, t) Val_q(k, t) + xw_tau Inc_q(t)), with ra_tau(k, t) = sum_s w_tau,s [a_s(t) = k],
/// Val_q(k, t) the fold at value point q of cell k's word before cycle t and Inc_q(t) the fold of cycle t's increment.
struct Dense {
    /// eq(tau_j, t) per cycle point j.
    eq: Vec<Vec<K>>,
    /// Per term, ra_tau at t CELLS + k.
    ra: Vec<Vec<K>>,
    /// Per value point, Val_q at t CELLS + k.
    val: Vec<Vec<K>>,
    /// Per value point, Inc_q(t).
    inc: Vec<Vec<K>>,
}

impl Dense {
    fn new(run: &Run, plan: &Plan, weights: &[[K; PORTS]]) -> Self {
        let t = run.len();
        let folds: Vec<Fold> = plan.value.iter().map(|o| Fold::at(o)).collect();
        let mut ra = vec![vec![zero(); t * CELLS]; weights.len()];
        let mut val = vec![vec![zero(); t * CELLS]; folds.len()];
        let (mut regs, mut now) = ([0u64; CELLS], vec![[zero(); CELLS]; folds.len()]);
        for u in 0..t {
            let a = run.port(u);
            for (ra, w) in ra.iter_mut().zip(weights) {
                for s in 0..PORTS {
                    ra[u * CELLS + a[s]] += w[s];
                }
            }
            for (val, now) in val.iter_mut().zip(&now) {
                val[u * CELLS..(u + 1) * CELLS].copy_from_slice(now);
            }
            regs[a[WRITE]] ^= run.inc[u];
            for (now, f) in now.iter_mut().zip(&folds) {
                now[a[WRITE]] = f.of(regs[a[WRITE]]);
            }
        }
        Dense {
            eq: plan.cycle.iter().map(|tau| eq_table(tau)).collect(),
            ra,
            val,
            inc: folds
                .iter()
                .map(|f| run.inc.iter().map(|&x| f.of(x)).collect())
                .collect(),
        }
    }

    /// One cycle round: s(X) by its coefficients from the tables (each linear in the round's variable), sent; then
    /// every table bound at the challenge.
    fn round<P: ProverTr + ?Sized>(&mut self, tr: &mut P, plan: &Plan, xw: &[K]) -> K {
        let add = |a: [K; 4], b: [K; 4]| std::array::from_fn(|i| a[i] + b[i]);
        let mut s = [zero(); 4];
        for (tau, &(j, q)) in plan.terms.iter().enumerate() {
            let (e, ra, val, inc) = (&self.eq[j], &self.ra[tau], &self.val[q], &self.inc[q]);
            let part = (0..e.len() / 2)
                .into_par_iter()
                .map(|m| {
                    let (lo, hi) = (2 * m * CELLS, (2 * m + 1) * CELLS);
                    // sum_k ra(X) val(X) + xw inc(X), degree 2 in X.
                    let mut d = [zero(); 3];
                    for k in 0..CELLS {
                        let (a0, a1) = (ra[lo + k], ra[lo + k] + ra[hi + k]);
                        let (v0, v1) = (val[lo + k], val[lo + k] + val[hi + k]);
                        d[0] += a0 * v0;
                        d[1] += a1 * v0 + a0 * v1;
                        d[2] += a1 * v1;
                    }
                    d[0] += xw[tau] * inc[2 * m];
                    d[1] += xw[tau] * (inc[2 * m] + inc[2 * m + 1]);
                    let (e0, e1) = (e[2 * m], e[2 * m] + e[2 * m + 1]);
                    [
                        e0 * d[0],
                        e1 * d[0] + e0 * d[1],
                        e1 * d[1] + e0 * d[2],
                        e1 * d[2],
                    ]
                })
                .reduce(|| [zero(); 4], add);
            s = add(s, part);
        }
        let r = prove_round(tr, &s, grind_bits(CYCLE_LOSS));
        let bind = |t: &mut Vec<K>, w: usize| {
            let next: Vec<K> = (0..t.len() / 2)
                .into_par_iter()
                .map(|i| (i / w, i % w))
                .map(|(m, k)| {
                    let (x0, x1) = (t[2 * m * w + k], t[(2 * m + 1) * w + k]);
                    x0 + r * (x0 + x1)
                })
                .collect();
            *t = next;
        };
        self.eq.iter_mut().for_each(|t| bind(t, 1));
        self.inc.iter_mut().for_each(|t| bind(t, 1));
        self.ra
            .iter_mut()
            .chain(&mut self.val)
            .for_each(|t| bind(t, CELLS));
        r
    }
}

/// The reference's transcript up to the end of the cycle rounds (as `prove_file`'s): the plan, the gamma challenges,
/// the point r_t and the tables bound there.
fn reference_cycle_rounds<'a, P: ProverTr + ?Sized>(
    tr: &mut P,
    run: &Run,
    inputs: &'a [Claim],
) -> (Plan<'a>, Vec<K>, Vec<K>, Dense) {
    let plan = Plan::new(inputs).expect("the stage's claim shapes");
    let n = plan.cycle[0].len();
    tr.grind(grind_bits(GAMMA_LOSS));
    let g = tr.challenges(inputs.len());
    let weights = plan.weights(&g);
    let xw: Vec<K> = weights.iter().map(|w| w[WRITE]).collect();
    let mut dense = Dense::new(run, &plan, &weights);
    let r_t = (0..n).map(|_| dense.round(tr, &plan, &xw)).collect();
    (plan, g, r_t, dense)
}

/// The reference prover: the dense cycle rounds; then the address rounds and the Val evaluation (the prover's own
/// functions, which the RAM Twist's and the Val evaluation's tests check) on inputs computed here from the bound tables,
/// eq(r_t, .) and the raw columns, with no halted tail.
fn prove_reference<P: ProverTr + ?Sized>(tr: &mut P, run: &Run, inputs: &[Claim]) -> RegOut {
    let (plan, g, r_t, dense) = reference_cycle_rounds(tr, run, inputs);
    let weights = plan.weights(&g);
    let e_t = eq_table(&r_t);
    let mut ports = vec![vec![zero(); CELLS]; PORTS];
    for (u, &e) in e_t.iter().enumerate() {
        for (s, &k) in run.port(u).iter().enumerate() {
            ports[s][k] += e;
        }
    }
    let inc_rt: Vec<K> = plan.write.iter().map(|&q| dense.inc[q][0]).collect();
    let e_r: Vec<K> = dense.eq.iter().map(|e| e[0]).collect();
    // The address terms as `prove_file` states them.
    let lin = plan
        .claims
        .iter()
        .zip(&g)
        .filter(|((port, ..), _)| *port == WRITE)
        .fold(zero(), |a, (&(_, j, q, _), &gi)| {
            a + gi * e_r[j] * inc_rt[plan.write_index(q)]
        });
    let terms = AddressTerms {
        prods: plan
            .terms
            .iter()
            .zip(&weights)
            .flat_map(|(&(j, q), w)| {
                let e = e_r[j];
                (0..PORTS)
                    .filter(|&s| w[s] != zero())
                    .map(move |s| (e * w[s], s, PORTS + q))
            })
            .collect(),
        lins: if plan.used[WRITE] {
            vec![(lin, WRITE)]
        } else {
            vec![]
        },
        masks: vec![],
    };
    let slots = [ports, dense.val].concat();
    let (r_k, fin) = match plan.value.len() {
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
    let ve = prove_val_eval_tail(
        tr,
        &r_k,
        &r_t,
        |u| run.port(u)[WRITE],
        |u| run.inc[u],
        &plan.value,
        run.len(),
    );
    output(&Bits::of(bits()).unwrap(), &plan, r_t, r_k, opened, ve)
}

/// The fast prover's cycle rounds with `virt` virtual rounds (rows from the trace up to that level, stored rounds
/// after), after the transcript steps `prove_file` takes before them: the point r_t and the bound matrix's one row.
fn fast_cycle_rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    run: &Run,
    inputs: &[Claim],
    virt: usize,
) -> (Vec<K>, Vec<K>, Vec<Meta>) {
    let plan = Plan::new(inputs).expect("the stage's claim shapes");
    tr.grind(grind_bits(GAMMA_LOSS));
    let g = tr.challenges(inputs.len());
    let weights = plan.weights(&g);
    let nt = plan.terms.len();
    let folds: Vec<WordFold> = plan.value.iter().map(|o| WordFold::at(o)).collect();
    let lay = Layout {
        ra: nt,
        folds: plan.terms.iter().map(|&(_, q)| &folds[q]).collect(),
        terms: (0..nt).map(|tau| (plan.terms[tau].0, tau, tau)).collect(),
    };
    let comb: Vec<[K; 8]> = weights
        .iter()
        .map(|w| {
            std::array::from_fn(|mask| {
                (0..PORTS)
                    .filter(|s| mask >> s & 1 == 1)
                    .fold(zero(), |a, s| a + w[s])
            })
        })
        .collect();
    let trace = Trace::of(run.columns()).expect("cells below 128");
    let mf = MultiFold::new(&lay.folds);
    let xw: Vec<K> = weights.iter().map(|w| w[WRITE]).collect();
    let xpoints: Vec<usize> = (0..plan.cycle.len())
        .filter(|&j| {
            plan.claims
                .iter()
                .any(|&(port, cj, _, _)| port == WRITE && cj == j)
        })
        .collect();
    let mut claims = vec![zero(); plan.cycle.len()];
    for (&(_, j, _, _), (&gi, &v)) in plan.claims.iter().zip(g.iter().zip(&plan.values)) {
        claims[j] += gi * v;
    }
    let (r_t, m) = rounds_from_trace(
        tr,
        &trace,
        &comb,
        &mf,
        &lay,
        &plan.cycle,
        &vec![one(); nt],
        &xw,
        xpoints,
        claims,
        virt,
    );
    let (ks, metas) = m.into_row();
    (r_t, ks, metas)
}

/// The fast prover's bound row against the reference's tables at r_t: one entry per cell some port accesses and some
/// cycle writes a nonzero increment to, ascending, with its words before and after the trace (0, and its last word) and
/// its address and value slots equal to the reference's; every cell left out has value zero in every value slot.
fn check_row(plan: &Plan, dense: &Dense, run: &Run, ks: &[K], metas: &[Meta], at: &str) {
    let (mut accessed, mut written, mut regs) = ([false; CELLS], [false; CELLS], [0u64; CELLS]);
    for u in 0..run.len() {
        let a = run.port(u);
        a.iter().for_each(|&k| accessed[k] = true);
        written[a[WRITE]] |= run.inc[u] != 0;
        regs[a[WRITE]] ^= run.inc[u];
    }
    let cells: Vec<usize> = (0..CELLS).filter(|&k| accessed[k] && written[k]).collect();
    assert_eq!(
        metas.iter().map(|m| m.col as usize).collect::<Vec<_>>(),
        cells,
        "the bound row's cells: {at}"
    );
    let nt = plan.terms.len();
    for (e, m) in ks.chunks(2 * nt).zip(metas) {
        let k = m.col as usize;
        assert_eq!((m.prev, m.next), (0, regs[k]), "cell {k}'s words: {at}");
        for (tau, &(_, q)) in plan.terms.iter().enumerate() {
            assert!(
                e[tau] == dense.ra[tau][k],
                "cell {k}, term {tau}: address slot: {at}"
            );
            assert!(
                e[nt + tau] == dense.val[q][k],
                "cell {k}, term {tau}: value slot: {at}"
            );
        }
    }
    for k in (0..CELLS).filter(|k| !cells.contains(k)) {
        assert!(
            dense.val.iter().all(|v| v[k] == zero()),
            "cell {k} left out of the row with a nonzero value: {at}"
        );
    }
}

/// The values the prover hands on, recomputed from the raw columns at its points: Val(r_k, r_t) per value point, every
/// Inc_reg claim and every address claim. With honest input claims and the verifier accepting, a wrong round message
/// would leave these equal only with negligible probability (the sumcheck's soundness), so this also checks the
/// messages where no dense reference fits (the large levels).
fn check_evaluations(run: &Run, inputs: &[Claim], out: &RegOut, at: &str) {
    let plan = Plan::new(inputs).unwrap();
    let (e_t, e_k) = (eq_table(&out.r_t), eq_table(&out.r_k));
    for (q, o) in plan.value.iter().enumerate() {
        // sum_t eq(r_t, t) S(t), S(t) = sum_k eq(r_k, k) fold(word of k before t), which a write of x to k moves by
        // eq(r_k, k) fold(x) (folds are linear over the word's bits).
        let f = Fold::at(o);
        let (mut s, mut acc) = (zero(), zero());
        for u in 0..run.len() {
            acc += e_t[u] * s;
            if run.inc[u] != 0 {
                s += e_k[run.port(u)[WRITE]] * f.of(run.inc[u]);
            }
        }
        assert!(out.val[q] == acc, "Val at value point {q}: {at}");
    }
    for c in &out.mosaic {
        assert_eq!(c.poly, Poly::Committed(Component::IncReg), "{at}");
        let (o, r) = split_point(&c.point);
        let (f, e) = (Fold::at(o), eq_table(r));
        let want = e
            .par_iter()
            .zip(&run.inc)
            .map(|(&e, &x)| e * f.of(x))
            .reduce(zero, |a, b| a + b);
        assert!(c.value == want, "an Inc_reg claim: {at}");
    }
    let bits = bits();
    for c in &out.addr {
        let s = bits
            .iter()
            .position(|b| *b == c.bits)
            .expect("an address claim on a port's bits");
        let (e, ek) = (eq_table(&c.point), eq_table(&c.rho));
        let want = e
            .par_iter()
            .enumerate()
            .map(|(u, &e)| e * ek[run.port(u)[s]])
            .reduce(zero, |a, b| a + b);
        assert!(c.value == want, "an address claim on port {s}: {at}");
    }
}

/// The fast prover sends the reference's bytes and hands on its claims, which the verifier accepts and which equal
/// the values recomputed from the trace: at every size up to two snapshot chunks of the compact trace (the virtual
/// rounds the prover picks there: all of them up to 5, then 5), on traces that use few cells, every port every cycle,
/// or shared ports, with and without a halted tail (also one that takes the whole trace, or all but one cycle), in each
/// claim shape, also with zero coordinates in a cycle point.
#[test]
fn fast_prover_matches_the_dense_reference() {
    eprintln!("register Twist lanes: {}", lanes());
    let mut rng = TestRng(0x7e9_15ce_5eed);
    let kinds = [Kind::Sparse, Kind::EveryPort, Kind::SharedPorts];
    let shapes = [
        Shape::Two,
        Shape::Three,
        Shape::TwoWrites,
        Shape::SharedCycle,
    ];
    for n in [1, 2, 3, 4, 5, 6, 7, 9, 13] {
        let t = 1usize << n;
        for (i, &kind) in kinds.iter().enumerate() {
            let tails = [
                t,
                1 + rng.next_u64() as usize % t,
                [0, t - 1, t / 2][(n + i) % 3],
            ];
            for (v, &tail) in tails.iter().enumerate() {
                let (shape, zeros) = (shapes[(n + i + v) % 4], (n + i + v).is_multiple_of(3));
                let at = format!(
                    "n = {n}, {kind:?}, tail at {tail}, {shape:?}, zero coordinates {zeros}"
                );
                let run = Run::new(kind, n, tail, &mut rng);
                let inputs = inputs(shape, &run, n, zeros, &mut rng);
                let mut reference = jt::prover(b"register reference");
                let want = prove_reference(&mut reference, &run, &inputs);
                let mut fast = jt::prover(b"register reference");
                let got = prove_bits(&mut fast, bits(), run.columns(), &inputs)
                    .unwrap_or_else(|e| panic!("{at}: {e:?}"));
                assert!(fast.narg() == reference.narg(), "bytes differ: {at}");
                assert_eq!(got, want, "claims differ: {at}");
                let mut v = jt::verifier(b"register reference", fast.narg());
                assert_eq!(
                    verify_bits(&mut v, bits(), &inputs).unwrap_or_else(|e| panic!("{at}: {e:?}")),
                    got,
                    "{at}"
                );
                v.finish().unwrap();
                check_evaluations(&run, &inputs, &got, &at);
            }
        }
    }
}

/// The cycle rounds with every virtual round count from 1 to n (each level the rows may be built from: the pair
/// passes, the fused two-round passes over block quads, the first stored level, then the stored rounds) send the dense
/// reference's messages and end at its tables: the bound row's address and value slots, cells and words. Sizes up to
/// two snapshot chunks, halted tails inside a chunk, at a chunk boundary and over a whole chunk.
#[test]
fn cycle_rounds_match_the_reference_at_every_virtual_round_count() {
    eprintln!("register Twist lanes: {}", lanes());
    let mut rng = TestRng(0x71b7_0a11);
    let cases = [
        (2, Kind::SharedPorts, Shape::Two, 3, false),
        (7, Kind::SharedPorts, Shape::Three, 100, false),
        (9, Kind::Sparse, Shape::Two, 1 << 9, true),
        (9, Kind::EveryPort, Shape::TwoWrites, 300, false),
        (10, Kind::Sparse, Shape::SharedCycle, 517, true),
        (13, Kind::EveryPort, Shape::Three, 1 << 12, false),
        (13, Kind::Sparse, Shape::TwoWrites, 2049, false),
        (13, Kind::SharedPorts, Shape::Two, (1 << 13) - 5, true),
    ];
    for (n, kind, shape, tail, zeros) in cases {
        let run = Run::new(kind, n, tail, &mut rng);
        let inputs = inputs(shape, &run, n, zeros, &mut rng);
        let mut reference = jt::prover(b"register rounds");
        let (plan, _, r_ref, dense) = reference_cycle_rounds(&mut reference, &run, &inputs);
        for virt in 1..=n {
            let at = format!("n = {n}, {kind:?}, tail at {tail}, {shape:?}, zero coordinates {zeros}, {virt} virtual rounds");
            let mut fast = jt::prover(b"register rounds");
            let (r_t, ks, metas) = fast_cycle_rounds(&mut fast, &run, &inputs, virt);
            assert!(
                fast.narg() == reference.narg(),
                "cycle round messages differ: {at}"
            );
            assert!(r_t == r_ref, "{at}");
            check_row(&plan, &dense, &run, &ks, &metas, &at);
        }
    }
}

/// The virtual round counts the prover picks on large traces, each where it starts: 6 at 2^21 cycles; 7 at 2^22 on
/// x86-64 (2^23 elsewhere) when the level of 2^7-cycle rows is sparse; 9 there when it is large and dense. Each proof
/// verifies, hands on the values recomputed from the trace, and its cycle rounds send the same bytes and end at the
/// same bound row with the other counts. Too large for a dense reference: the checked final values and the verifier
/// stand in for it (`check_evaluations`).
#[test]
#[ignore = "2^21 to 2^23 cycles, over a GiB of memory: run with --ignored"]
fn fast_prover_at_the_large_levels() {
    eprintln!("register Twist lanes: {}", lanes());
    let seven = if cfg!(target_arch = "x86_64") { 22 } else { 23 };
    let mut rng = TestRng(0x1a26_e1e7);
    for (n, kind, want) in [
        (21, Kind::Sparse, 6),
        (seven, Kind::Sparse, 7),
        (seven, Kind::EveryPort, 9),
    ] {
        let at = format!("n = {n}, {kind:?}");
        let run = Run::new(kind, n, (1 << n) - 777, &mut rng);
        assert_eq!(
            virtual_rounds(n, &Trace::of(run.columns()).unwrap()),
            want,
            "the prover's virtual rounds: {at}"
        );
        let inputs = inputs(Shape::Three, &run, n, false, &mut rng);
        let mut p = jt::prover(b"register large");
        let out = prove_bits(&mut p, bits(), run.columns(), &inputs)
            .unwrap_or_else(|e| panic!("{at}: {e:?}"));
        let mut v = jt::verifier(b"register large", p.narg());
        assert_eq!(
            verify_bits(&mut v, bits(), &inputs).unwrap_or_else(|e| panic!("{at}: {e:?}")),
            out,
            "{at}"
        );
        v.finish().unwrap();
        check_evaluations(&run, &inputs, &out, &at);
        let rounds = |virt: usize| {
            let mut tr = jt::prover(b"register large rounds");
            let row = fast_cycle_rounds(&mut tr, &run, &inputs, virt);
            (tr.narg().to_vec(), row)
        };
        let (bytes, (r_t, ks, metas)) = rounds(want);
        for virt in [5, 7].into_iter().filter(|&v| v != want) {
            let (b, (r, k, m)) = rounds(virt);
            assert!(
                b == bytes && r == r_t,
                "cycle round messages with {virt} and {want} virtual rounds differ: {at}"
            );
            assert!(
                k == ks,
                "bound slots with {virt} and {want} virtual rounds differ: {at}"
            );
            assert!(
                m.iter()
                    .map(|m| (m.col, m.prev, m.next))
                    .eq(metas.iter().map(|m| (m.col, m.prev, m.next))),
                "{at}"
            );
        }
    }
}
