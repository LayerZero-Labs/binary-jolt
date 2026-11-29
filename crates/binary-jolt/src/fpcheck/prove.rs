// SPDX-License-Identifier: MIT OR Apache-2.0
//! The zerocheck prover.
//!
//! Round v binds variable v (low first). Its message needs q_v(t) = Σ_y eq(τ_{>v}, y)·C(in(r_{<v}, t, y))
//! at t = 0, 2, …, d. Three kinds of rounds produce it:
//! - **small rounds** (v < s): straight from the integer rows. Pair y is the group of 2^(v+1) rows
//!   y·2^(v+1) + (0..2^(v+1)), whose two bound rows are in(r_{<v}, b, y) = Σ_x eq(r_{<v}, x)·row(x, b, y).
//!   Rounds 0 and 1 bind directly (round 0 has nothing to bind; round 1 folds once). From round 2
//!   on, the sum is accumulated unreduced from the integers with the 2^v weights eq(r_{<v}, ·):
//!   a bit costs a masked add, a 64-bit word one 64×128 multiply, and each bound value one
//!   reduction. No table is written.
//! - **the materializing round** (v = s): the same, and the two bound rows of every pair are
//!   written into the table T (2^(ℓ−s) rows of m values, row-major), with their guard masks.
//! - **table rounds** (v > s): each pair's rows are bound from four rows of the previous table with
//!   r_{v−1} on the fly, written into the next table (fold fused with the round) and evaluated.
//!
//! eq is split (Gruen, Dao–Thaler): q_v(t) = Σ_{y_hi} E_hi[y_hi]·Σ_{y_lo} E_lo[y_lo]·C(…), with two
//! tables of about 2^((ℓ−v−1)/2) entries; the inner sums are unreduced ([`Acc`]). The work is split
//! into tasks of whole y_hi blocks, run on rayon. A pair whose guard mask is 0 contributes nothing
//! and is not evaluated.
//!
//! Round 0 does not evaluate t = 0: on a satisfying witness every row has C = 0, so q_0(0) = 0 (and
//! q_0(1) = 0 follows from the claim). The prover is complete for satisfying witnesses; on any
//! other witness its proof is rejected like any proof of a false statement.
//!
//! Per pair, only the inputs the live guards read ([`System::reads`]) are prepared. The points
//! are evaluated one at a time in scalar F_p (`ScalarSink`) or, on x86-64 with AVX-512 IFMA and
//! for degree ≥ [`lanes::LANE_MIN_DEGREE`], batched into the eight lanes of an F8: the points of
//! ⌊8/P⌋ pairs per constraint evaluation (`LaneSink`). Both give the same proof bytes.

use super::field::{self, eq1, eq_table, fp_u, inv, one, zero, Acc, Fp, FpProver};
use super::lanes::{self, Lanes8, Mode, NativeF8, PortableF8};
use super::{header, Claims, Labeled, System};
use crate::protocol::{Error, ProverTr, Result};
use crate::timing::span;
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::Mutex;

/// Prover tuning; it never changes the proof bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Rounds computed straight from the integer rows before the bound table is written.
    pub small_rounds: usize,
}

impl Config {
    /// The default: three small rounds, so the first table has 2^(ℓ−3) rows (ℓ = 22:
    /// within noise of two for design A, the best for design B).
    pub fn for_inputs(_inputs: usize) -> Self {
        Config { small_rounds: 3 }
    }
}

/// Grinding bits of the β ‖ τ site.
pub(crate) fn g_tau(log_n: usize, constraints: usize) -> u32 {
    field::grind_bits_fp(log_n as u64 + (constraints > 1) as u64)
}

/// Grinding bits of a round of a degree-d system (s_v has degree d + 1).
pub(crate) fn g_round(degree: usize) -> u32 {
    field::grind_bits_fp(degree as u64 + 1)
}

/// How an input's integer values are accumulated in the small rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// One bit: a masked add of the weight.
    Bit,
    /// Below 2^64: a 64×128 multiply.
    Word,
    /// Below 2^128.
    Wide,
}

fn kinds<S: System>(sys: &S) -> Vec<Kind> {
    sys.inputs()
        .iter()
        .map(|input| {
            assert!(input.terms.iter().all(|t| !t.negative), "fpcheck inputs are nonnegative integer forms");
            let top = input.terms.iter().map(|t| t.log2).max().unwrap_or(0);
            if input.terms.len() == 1 && top == 0 {
                Kind::Bit
            } else if top < 64 && input.terms.len() <= 64 {
                Kind::Word
            } else {
                Kind::Wide
            }
        })
        .collect()
}

/// Prove that `sys` vanishes on every row of `w`, with the default [`Config`].
pub fn prove<S, T>(tr: &mut T, sys: &S, w: &S::Witness<'_>) -> Result<Claims>
where
    S: System,
    T: ProverTr + Labeled + ?Sized,
{
    prove_with(tr, sys, w, Config::for_inputs(sys.inputs().len()))
}

/// [`prove`] with an explicit configuration.
pub fn prove_with<S, T>(tr: &mut T, sys: &S, w: &S::Witness<'_>, cfg: Config) -> Result<Claims>
where
    S: System,
    T: ProverTr + Labeled + ?Sized,
{
    let _sp = span("fpcheck.prove");
    let l = sys.log_len(w);
    assert!(l >= 1, "fpcheck needs at least two rows");
    let m = sys.inputs().len();
    let d = sys.degree();
    let nc = sys.num_constraints();
    assert!(d >= 1 && nc >= 1 && m >= 1);
    tr.label(&header(&sys.label(), l));
    tr.grind(g_tau(l, nc));
    let ch = tr.challenges_fp(nc - 1 + l);
    let mut beta = vec![one()];
    beta.extend_from_slice(&ch[..nc - 1]);
    let tau = ch[nc - 1..].to_vec();

    let eng = Engine { sys, w, m, d, beta, kinds: kinds(sys), guarded: sys.guarded() };
    let s = cfg.small_rounds.min(l);
    let lag = lagrange(d);
    let g = g_round(d);
    let (mut claim, mut pi) = (zero(), one());
    let mut r: Vec<Fp> = Vec::with_capacity(l);
    // Ping-pong tables (reused storage) and their guard masks (empty for unguarded systems).
    let (mut cur, mut spare): (Vec<u128>, Vec<u128>) = (Vec::new(), Vec::new());
    let (mut cur_mask, mut spare_mask): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let mask_rows = |rows: usize| if eng.guarded { vec![0u32; rows] } else { Vec::new() };
    for v in 0..l {
        let q = if v < s {
            let _sp = span("fpcheck.small_round");
            eng.small_round(v, &r, &tau[v + 1..], None, None)
        } else if v == s {
            let _sp = span("fpcheck.materialize");
            let rows = 1usize << (l - s);
            cur = storage(rows * m);
            cur_mask = mask_rows(rows);
            if l - s >= 2 {
                spare = storage((rows / 2) * m);
                spare_mask = mask_rows(rows / 2);
            }
            let out = uninit(&mut cur, rows * m);
            let q = eng.small_round(v, &r, &tau[v + 1..], Some(out), eng.guarded.then_some(&mut cur_mask[..]));
            // SAFETY: the round wrote every one of the rows·m entries (two rows per pair).
            unsafe { cur.set_len(rows * m) };
            q
        } else {
            let _sp = span("fpcheck.table_round");
            let rows = 1usize << (l - v);
            spare.clear();
            let out = uninit(&mut spare, rows * m);
            let q = eng.table_round(
                r[v - 1],
                as_fp(&cur[..2 * rows * m]),
                if eng.guarded { &cur_mask[..2 * rows] } else { &[] },
                &tau[v + 1..],
                out,
                eng.guarded.then(|| &mut spare_mask[..rows]),
            );
            // SAFETY: as above.
            unsafe { spare.set_len(rows * m) };
            std::mem::swap(&mut cur, &mut spare);
            std::mem::swap(&mut cur_mask, &mut spare_mask);
            q
        };
        let coeffs = round_poly(claim, pi, tau[v], &q, &lag)?;
        let mut msg = Vec::with_capacity(d + 1);
        msg.push(coeffs[0]);
        msg.extend_from_slice(&coeffs[2..]);
        tr.send_fp(&msg);
        tr.grind(g);
        let rv = tr.challenge_fp();
        claim = poly_eval(&coeffs, rv);
        pi *= eq1(tau[v], rv);
        r.push(rv);
    }
    let evals = if s < l {
        // The last round wrote its pair (2 rows) into `cur`.
        let t = as_fp(&cur[..2 * m]);
        let rl = r[l - 1];
        (0..m).map(|k| t[k] + rl * (t[m + k] - t[k])).collect()
    } else {
        eng.fold_all(&r)
    };
    release(cur);
    release(spare);
    tr.send_fp(&evals);
    Ok(Claims { point: r, evals })
}

/// Table storage kept across proofs: a table is written in full before it is read, so reused
/// storage needs neither zeroing nor fresh pages.
static TABLES: Mutex<Vec<Vec<u128>>> = Mutex::new(Vec::new());

/// Empty storage for at least `len` words.
fn storage(len: usize) -> Vec<u128> {
    let mut cache = TABLES.lock().unwrap();
    let fit = cache.iter().enumerate().filter(|(_, v)| v.capacity() >= len).min_by_key(|(_, v)| v.capacity()).map(|(i, _)| i);
    match fit {
        Some(i) => {
            let mut v = cache.swap_remove(i);
            v.clear();
            v
        }
        None => Vec::with_capacity(len),
    }
}

/// Keep a table's storage for the next proof (the two largest are kept).
fn release(v: Vec<u128>) {
    if v.capacity() == 0 {
        return;
    }
    let mut cache = TABLES.lock().unwrap();
    cache.push(v);
    cache.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    cache.truncate(2);
}

/// Free the storage kept by [`prove`] between proofs.
pub fn clear_tables() {
    TABLES.lock().unwrap().clear();
}

/// The first `len` entries of an empty table's capacity, as field-element slots.
fn uninit(v: &mut Vec<u128>, len: usize) -> &mut [MaybeUninit<Fp>] {
    assert!(v.is_empty() && v.capacity() >= len);
    let spare = &mut v.spare_capacity_mut()[..len];
    // SAFETY: MaybeUninit<Fp> has Fp's size (16) and alignment (8), which divides u128's; the
    // slots are written as Fp values, which are valid u128 words.
    unsafe { std::slice::from_raw_parts_mut(spare.as_mut_ptr() as *mut MaybeUninit<Fp>, len) }
}

/// View table words as field elements.
fn as_fp(v: &[u128]) -> &[Fp] {
    const _: () = assert!(std::mem::size_of::<Fp>() == 16 && std::mem::align_of::<Fp>() <= 16);
    // SAFETY: Fp is a transparent [u64; 2] (16 bytes, alignment 8 ≤ 16), and every word read
    // through this view was written as a canonical Fp.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const Fp, v.len()) }
}

/// Per-task scratch.
struct Scratch {
    /// A group of rows (rounds 0 and 1); its first two rows hold the pair after folding.
    grp: Vec<Fp>,
    ints: Vec<u128>,
    accs: Vec<Acc>,
}

struct Engine<'a, 'w, S: System> {
    sys: &'a S,
    w: &'a S::Witness<'w>,
    m: usize,
    d: usize,
    beta: Vec<Fp>,
    kinds: Vec<Kind>,
    guarded: bool,
}

type Out<'o> = Option<&'o mut [MaybeUninit<Fp>]>;
type OutMask<'o> = Option<&'o mut [u32]>;

impl<'a, 'w, S: System> Engine<'a, 'w, S> {
    fn scratch(&self, group: usize) -> Scratch {
        Scratch {
            grp: vec![zero(); group.max(2) * self.m],
            ints: vec![0; 4 * self.m],
            accs: vec![Acc::default(); 2 * self.m],
        }
    }

    /// The round sum over 2^|tau_rest| pairs. `pair(scratch, y)` leaves pair y's two bound rows in
    /// `scratch.grp[..2m]` and returns their guard masks; with `out`, they are also written to the
    /// pair's two output rows (and the masks to `out_mask`). Returns q at t = 0, 2..d (q(0) is left
    /// 0 when `skip0`).
    fn round_sum<F>(&self, tau_rest: &[Fp], out: Out<'_>, out_mask: OutMask<'_>, group: usize, skip0: bool, pair: F) -> Vec<Fp>
    where
        F: Fn(&mut Scratch, usize) -> (u32, u32) + Sync,
    {
        let (m, d) = (self.m, self.d);
        let lr = tau_rest.len();
        let h = lr / 2;
        let threads = rayon::current_num_threads().max(1);
        let block = 1usize << h;
        let nblocks = 1usize << (lr - h);
        let per_task = nblocks.div_ceil(4 * threads).max(256usize.div_ceil(block)).min(nblocks);
        let geo = Geo { e_lo: eq_table(&tau_rest[..h]), e_hi: eq_table(&tau_rest[h..]), block, nblocks, per_task, task_pairs: per_task * block };
        let ntask = nblocks.div_ceil(per_task);
        let outs: Vec<Out<'_>> = match out {
            Some(o) => o.chunks_mut(geo.task_pairs * 2 * m).map(Some).collect(),
            None => (0..ntask).map(|_| None).collect(),
        };
        let masks: Vec<OutMask<'_>> = match out_mask {
            Some(o) => o.chunks_mut(geo.task_pairs * 2).map(Some).collect(),
            None => (0..ntask).map(|_| None).collect(),
        };
        // Read on the calling thread (tests override it per thread).
        let mode = if d <= 8 { lanes::mode(d) } else { Mode::Scalar };
        let run = |task: usize, o: Out<'_>, mk: OutMask<'_>| match mode {
            Mode::Scalar => self.task(&geo, task, o, mk, group, &pair, ScalarSink::new(self, skip0)),
            Mode::Native => self.task(&geo, task, o, mk, group, &pair, LaneSink::<NativeF8, S>::new(self, skip0)),
            Mode::Portable => self.task(&geo, task, o, mk, group, &pair, LaneSink::<PortableF8, S>::new(self, skip0)),
        };
        let accs = outs.into_par_iter().zip(masks).enumerate().map(|(t, (o, mk))| run(t, o, mk)).reduce(
            || vec![Acc::default(); d],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    x.merge(y);
                }
                a
            },
        );
        accs.iter().map(Acc::reduce).collect()
    }

    /// One task: its y_hi blocks, each pair through `sink`, each block's sums times E_hi.
    #[allow(clippy::too_many_arguments)]
    fn task<F, K>(&self, geo: &Geo, task: usize, mut out: Out<'_>, mut out_mask: OutMask<'_>, group: usize, pair: &F, mut sink: K) -> Vec<Acc>
    where
        F: Fn(&mut Scratch, usize) -> (u32, u32) + Sync,
        K: PairSink,
    {
        let m = self.m;
        let mut sc = self.scratch(group);
        let mut outer = vec![Acc::default(); self.d];
        let b0 = task * geo.per_task;
        for b in b0..(b0 + geo.per_task).min(geo.nblocks) {
            for (lo, &e) in geo.e_lo.iter().enumerate() {
                let y = b * geo.block + lo;
                let (m0, m1) = pair(&mut sc, y);
                let local = y - task * geo.task_pairs;
                if let Some(rows) = out.as_mut() {
                    for (slot, &v) in rows[2 * m * local..2 * m * (local + 1)].iter_mut().zip(&sc.grp[..2 * m]) {
                        slot.write(v);
                    }
                }
                if let Some(mk) = out_mask.as_mut() {
                    mk[2 * local] = m0;
                    mk[2 * local + 1] = m1;
                }
                sink.push(&sc.grp[..2 * m], m0 | m1, e);
            }
            for (o, v) in outer.iter_mut().zip(sink.finish()) {
                o.fmadd(geo.e_hi[b], v);
            }
        }
        outer
    }

    /// Load row j into `out` as field elements; returns its guard mask (1 when unguarded).
    #[inline(always)]
    fn load_fp(&self, j: usize, ints: &mut [u128], out: &mut [Fp]) -> u32 {
        let mk = self.sys.load(self.w, j, ints);
        for (o, &v) in out.iter_mut().zip(ints.iter()) {
            *o = fp_u(v);
        }
        if self.guarded {
            mk
        } else {
            1
        }
    }

    /// acc[k] += w·ints[k] for every input, by kind.
    #[inline(always)]
    fn accumulate(&self, acc: &mut [Acc], ints: &[u128], w: Fp) {
        for ((a, &v), &kind) in acc.iter_mut().zip(ints).zip(&self.kinds) {
            match kind {
                Kind::Bit => a.add_bit(w, v as u64),
                Kind::Word => a.fmadd_u64(w, v as u64),
                Kind::Wide => a.fmadd_u128(w, v),
            }
        }
    }

    /// A small round (v < s) or the materializing round (v = s, `out` = the first table).
    fn small_round(&self, v: usize, r: &[Fp], tau_rest: &[Fp], out: Out<'_>, out_mask: OutMask<'_>) -> Vec<Fp> {
        let m = self.m;
        let g = 1usize << (v + 1);
        let half = g / 2;
        let weights = if v >= 2 { eq_table(&r[..v]) } else { Vec::new() };
        // A bit bound with r_0: (0, 0) → 0, (1, 0) → 1 − r_0, (0, 1) → r_0, (1, 1) → 1.
        let bit_table = if v == 1 { [zero(), one() - r[0], r[0], one()] } else { [zero(); 4] };
        self.round_sum(tau_rest, out, out_mask, 2, v == 0, |sc, y| {
            let base = y << (v + 1);
            let (mut m0, mut m1) = (0u32, 0u32);
            if v == 0 {
                let Scratch { grp, ints, .. } = &mut *sc;
                m0 = self.load_fp(base, ints, &mut grp[..m]);
                m1 = self.load_fp(base + 1, ints, &mut grp[m..2 * m]);
            } else if v == 1 {
                // Bind the two row pairs with r_0 straight from the integers.
                let Scratch { grp, ints, .. } = &mut *sc;
                for i in 0..4 {
                    let mk = self.sys.load(self.w, base + i, &mut ints[i * m..(i + 1) * m]);
                    if i < 2 {
                        m0 |= mk;
                    } else {
                        m1 |= mk;
                    }
                }
                for side in 0..2 {
                    let (a, b) = (&ints[2 * side * m..(2 * side + 1) * m], &ints[(2 * side + 1) * m..(2 * side + 2) * m]);
                    for k in 0..m {
                        grp[side * m + k] = bind_int(self.kinds[k], a[k], b[k], r[0], &bit_table);
                    }
                }
                if !self.guarded {
                    (m0, m1) = (1, 1);
                }
            } else {
                let Scratch { grp, ints, accs, .. } = &mut *sc;
                accs.iter_mut().for_each(|a| *a = Acc::default());
                for i in 0..g {
                    let mk = self.sys.load(self.w, base + i, ints);
                    let (side, x) = (i / half, i % half);
                    if side == 0 {
                        m0 |= mk;
                    } else {
                        m1 |= mk;
                    }
                    self.accumulate(&mut accs[side * m..(side + 1) * m], ints, weights[x]);
                }
                for (o, a) in grp[..2 * m].iter_mut().zip(accs.iter()) {
                    *o = a.reduce();
                }
                if !self.guarded {
                    (m0, m1) = (1, 1);
                }
            }
            (m0, m1)
        })
    }

    /// A table round (v > s): bind `src` with r_{v−1} into `dst` and evaluate.
    fn table_round(&self, rp: Fp, src: &[Fp], src_mask: &[u32], tau_rest: &[Fp], dst: &mut [MaybeUninit<Fp>], dst_mask: OutMask<'_>) -> Vec<Fp> {
        let m = self.m;
        let guarded = self.guarded;
        self.round_sum(tau_rest, Some(dst), dst_mask, 2, false, |sc, y| {
            let a = &src[4 * y * m..(4 * y + 4) * m];
            let (lo, hi) = sc.grp.split_at_mut(m);
            for k in 0..m {
                lo[k] = a[k] + rp * (a[m + k] - a[k]);
                hi[k] = a[2 * m + k] + rp * (a[3 * m + k] - a[2 * m + k]);
            }
            if guarded {
                (src_mask[4 * y] | src_mask[4 * y + 1], src_mask[4 * y + 2] | src_mask[4 * y + 3])
            } else {
                (1, 1)
            }
        })
    }

    /// in~(r) straight from the rows (when every round was a small round).
    fn fold_all(&self, r: &[Fp]) -> Vec<Fp> {
        let (m, n) = (self.m, 1usize << r.len());
        let mut t = vec![zero(); n * m];
        let mut ints = vec![0u128; m];
        for j in 0..n {
            self.load_fp(j, &mut ints, &mut t[j * m..(j + 1) * m]);
        }
        fold_group(&mut t, m, n, r);
        t.truncate(m);
        t
    }
}

/// The split eq tables and the task partition of one round.
struct Geo {
    e_lo: Vec<Fp>,
    e_hi: Vec<Fp>,
    block: usize,
    nblocks: usize,
    per_task: usize,
    task_pairs: usize,
}

/// Where a task sends its pairs: Σ_pairs e·C(x_t) per point t of the round, per y_hi block.
trait PairSink {
    /// One pair: x = [x0 | x1] (its rows at X = 0 and 1), its guard mask and its E_lo weight.
    fn push(&mut self, x: &[Fp], mask: u32, e: Fp);
    /// The block's sums at t = 0, 2..d (index 0, then t − 1), and a reset.
    fn finish(&mut self) -> Vec<Fp>;
}

/// One pair and one point at a time, in scalar F_p.
struct ScalarSink<'e, 'a, 'w, S: System> {
    eng: &'e Engine<'a, 'w, S>,
    skip0: bool,
    dx: Vec<Fp>,
    xt: Vec<Fp>,
    acc: Vec<Acc>,
}

impl<'e, 'a, 'w, S: System> ScalarSink<'e, 'a, 'w, S> {
    fn new(eng: &'e Engine<'a, 'w, S>, skip0: bool) -> Self {
        ScalarSink { eng, skip0, dx: vec![zero(); eng.m], xt: vec![zero(); eng.m], acc: vec![Acc::default(); eng.d] }
    }
}

impl<S: System> PairSink for ScalarSink<'_, '_, '_, S> {
    /// acc[0] += e·C(x0) (unless `skip0`), acc[t−1] += e·C(x0 + t·(x1 − x0)) for t = 2..d.
    #[inline(always)]
    fn push(&mut self, x: &[Fp], mask: u32, e: Fp) {
        if mask == 0 {
            return;
        }
        let (m, d, sys, beta) = (self.eng.m, self.eng.d, self.eng.sys, &self.eng.beta);
        let (x0, x1) = (&x[..m], &x[m..2 * m]);
        if !self.skip0 {
            self.acc[0].fmadd(e, sys.eval(x0, beta, mask));
        }
        if d < 2 {
            return;
        }
        let (dx, xt) = (&mut self.dx, &mut self.xt);
        let need = Need::of(sys, mask, m);
        need.each(|k| {
            dx[k] = x1[k] - x0[k];
            xt[k] = x1[k] + dx[k];
        });
        self.acc[1].fmadd(e, sys.eval(xt, beta, mask));
        for a in self.acc.iter_mut().take(d).skip(2) {
            need.each(|k| xt[k] += dx[k]);
            a.fmadd(e, sys.eval(xt, beta, mask));
        }
    }

    fn finish(&mut self) -> Vec<Fp> {
        let v = self.acc.iter().map(Acc::reduce).collect();
        self.acc.iter_mut().for_each(|a| *a = Acc::default());
        v
    }
}

/// The inputs a pair's evaluation reads ([`System::reads`]): all of them, or a bit set.
#[derive(Clone, Copy)]
enum Need {
    All(usize),
    Some(u64),
}

impl Need {
    #[inline(always)]
    fn of<S: System>(sys: &S, mask: u32, m: usize) -> Need {
        let r = sys.reads(mask);
        if m > 64 || (m == 64 && r == u64::MAX) || (m < 64 && r & ((1u64 << m) - 1) == (1u64 << m) - 1) {
            Need::All(m)
        } else {
            Need::Some(r & if m == 64 { u64::MAX } else { (1u64 << m) - 1 })
        }
    }

    #[inline(always)]
    fn each(self, mut f: impl FnMut(usize)) {
        match self {
            Need::All(m) => (0..m).for_each(f),
            Need::Some(mut bits) => {
                while bits != 0 {
                    f(bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
        }
    }
}

/// The round's points of several pairs in the eight lanes of `L`: pair j's point p is lane
/// j·P + p (P points per pair, ⌊8/P⌋ pairs per batch). One lane evaluation of the constraints
/// serves a whole batch; unused lanes carry weight 0. The pairs are kept until the batch is full,
/// so that every input the batch's evaluation reads is filled for every lane.
struct LaneSink<'e, 'a, 'w, L: Lanes8, S: System> {
    eng: &'e Engine<'a, 'w, S>,
    /// The points t of the round (0 unless skipped, then 2..d).
    pts: Vec<usize>,
    per_batch: usize,
    /// The batch: its pairs' rows ([x0 | x1] each), weights, the union of their masks.
    rows: Vec<Fp>,
    weights: Vec<Fp>,
    mask: u32,
    fill: usize,
    /// Lane values of every input and the lane weights.
    x: Vec<[Fp; 8]>,
    e: [Fp; 8],
    beta: Vec<L>,
    xl: Vec<L>,
    acc: L::Acc,
    adds: usize,
    sums: Vec<Fp>,
}

impl<'e, 'a, 'w, L: Lanes8, S: System> LaneSink<'e, 'a, 'w, L, S> {
    fn new(eng: &'e Engine<'a, 'w, S>, skip0: bool) -> Self {
        let pts: Vec<usize> = (if skip0 { 2 } else { 0 }..=eng.d).filter(|&t| t != 1).collect();
        let per_batch = 8 / pts.len();
        LaneSink {
            per_batch,
            pts,
            rows: vec![zero(); per_batch * 2 * eng.m],
            weights: vec![zero(); per_batch],
            mask: 0,
            fill: 0,
            x: vec![[zero(); 8]; eng.m],
            e: [zero(); 8],
            beta: eng.beta.iter().map(|&b| L::splat(b)).collect(),
            xl: vec![L::zero(); eng.m],
            acc: L::Acc::default(),
            adds: 0,
            sums: vec![zero(); eng.d],
            eng,
        }
    }

    #[inline(always)]
    fn flush(&mut self) {
        if self.fill == 0 {
            return;
        }
        let (m, np) = (self.eng.m, self.pts.len());
        let need = Need::of(self.eng.sys, self.mask, m);
        let (rows, pts, x, xl) = (&self.rows, &self.pts, &mut self.x, &mut self.xl);
        need.each(|k| {
            for j in 0..self.fill {
                let (x0, x1) = (rows[2 * m * j + k], rows[2 * m * j + m + k]);
                let dx = x1 - x0;
                let mut cur = x1 + dx;
                for (p, &t) in pts.iter().enumerate() {
                    x[k][j * np + p] = if t == 0 {
                        x0
                    } else {
                        let v = cur;
                        cur += dx;
                        v
                    };
                }
            }
            xl[k] = L::from_fps(&x[k]);
        });
        self.e = [zero(); 8];
        for j in 0..self.fill {
            for p in 0..np {
                self.e[j * np + p] = self.weights[j];
            }
        }
        let c = self.eng.sys.eval(&self.xl, &self.beta, self.mask);
        L::acc_add(&mut self.acc, c * L::from_fps(&self.e));
        self.mask = 0;
        self.fill = 0;
        self.adds += 1;
        if self.adds == L::ACC_CAPACITY {
            self.spill();
        }
    }

    /// Move the lane sums into the per-point sums.
    fn spill(&mut self) {
        let lanes = L::acc_lanes(&self.acc);
        let p = self.pts.len();
        for (i, &v) in lanes.iter().enumerate().take(self.per_batch * p) {
            let t = self.pts[i % p];
            self.sums[if t == 0 { 0 } else { t - 1 }] += v;
        }
        self.acc = L::Acc::default();
        self.adds = 0;
    }
}

impl<L: Lanes8, S: System> PairSink for LaneSink<'_, '_, '_, L, S> {
    #[inline(always)]
    fn push(&mut self, x: &[Fp], mask: u32, e: Fp) {
        if mask == 0 {
            return;
        }
        let m2 = 2 * self.eng.m;
        self.rows[self.fill * m2..(self.fill + 1) * m2].copy_from_slice(&x[..m2]);
        self.weights[self.fill] = e;
        self.mask |= mask;
        self.fill += 1;
        if self.fill == self.per_batch {
            self.flush();
        }
    }

    fn finish(&mut self) -> Vec<Fp> {
        self.flush();
        self.spill();
        std::mem::replace(&mut self.sums, vec![zero(); self.eng.d])
    }
}

/// a + r·(b − a) for two integer values of one input, by kind: a table lookup for bits, a 64×128
/// product for words.
#[inline(always)]
fn bind_int(kind: Kind, a: u128, b: u128, r: Fp, bits: &[Fp; 4]) -> Fp {
    match kind {
        Kind::Bit => bits[(a as usize & 1) | ((b as usize & 1) << 1)],
        Kind::Word => {
            let (a, b) = (a as u64, b as u64);
            let neg = b < a;
            let step = field::mul_u64(r, if neg { a - b } else { b - a });
            field::fp(a) + if neg { -step } else { step }
        }
        Kind::Wide => {
            let (fa, fb) = (fp_u(a), fp_u(b));
            fa + r * (fb - fa)
        }
    }
}

/// Fold a group of `g` rows of m values with the challenges `r` (low variable first), in place:
/// rows 0 .. g / 2^|r| hold the result.
#[inline(always)]
fn fold_group(grp: &mut [Fp], m: usize, g: usize, r: &[Fp]) {
    let mut len = g;
    for &ru in r {
        len /= 2;
        for i in 0..len {
            for k in 0..m {
                let a = grp[2 * i * m + k];
                let b = grp[(2 * i + 1) * m + k];
                grp[i * m + k] = a + ru * (b - a);
            }
        }
    }
}

/// Coefficients of the Lagrange basis on the nodes 0..=d: lag[i][k] = [X^k] L_i(X).
pub(crate) fn lagrange(d: usize) -> Vec<Vec<Fp>> {
    let node = |i: usize| field::fp(i as u64);
    (0..=d)
        .map(|i| {
            let mut poly = vec![one()];
            let mut denom = one();
            for j in (0..=d).filter(|&j| j != i) {
                // poly *= (X − j)
                let mut next = vec![zero(); poly.len() + 1];
                for (k, &c) in poly.iter().enumerate() {
                    next[k + 1] += c;
                    next[k] -= c * node(j);
                }
                poly = next;
                denom *= node(i) - node(j);
            }
            let di = inv(denom).expect("distinct nodes");
            poly.into_iter().map(|c| c * di).collect()
        })
        .collect()
}

/// s_v's coefficients from q_v at 0, 2..d (`q`), the running claim, π_v and τ_v (Gruen):
/// q(1) = (claim/π − (1 − τ)·q(0))/τ, q from its values at 0..=d, s = π·((1 − τ) + (2τ − 1)X)·q.
pub(crate) fn round_poly(claim: Fp, pi: Fp, tau: Fp, q: &[Fp], lag: &[Vec<Fp>]) -> Result<Vec<Fp>> {
    let d = q.len();
    let pi_inv = inv(pi).ok_or(Error::Witness("zero eq prefix"))?;
    let tau_inv = inv(tau).ok_or(Error::Witness("zero tau"))?;
    let q1 = (claim * pi_inv - (one() - tau) * q[0]) * tau_inv;
    let mut vals = Vec::with_capacity(d + 1);
    vals.push(q[0]);
    vals.push(q1);
    vals.extend_from_slice(&q[1..]);
    let mut qc = vec![zero(); d + 1];
    for (i, &yv) in vals.iter().enumerate() {
        for (k, &c) in lag[i].iter().enumerate() {
            qc[k] += yv * c;
        }
    }
    let a = pi * (one() - tau);
    let b = pi * (tau + tau - one());
    let mut s = vec![zero(); d + 2];
    for (k, &c) in qc.iter().enumerate() {
        s[k] += a * c;
        s[k + 1] += b * c;
    }
    Ok(s)
}

/// Horner evaluation of a coefficient vector.
pub(crate) fn poly_eval(coeffs: &[Fp], x: Fp) -> Fp {
    coeffs.iter().rev().fold(zero(), |acc, &c| acc * x + c)
}

/// s(x) from the compressed message (s_0, s_2, …, s_{d+1}) and the running claim:
/// s(0) + s(1) = 2 s_0 + s_1 + Σ_{i≥2} s_i = claim.
pub(crate) fn compressed_eval(msg: &[Fp], claim: Fp, x: Fp) -> Fp {
    let s1 = msg[1..].iter().fold(claim - msg[0] - msg[0], |acc, &c| acc - c);
    let mut acc = zero();
    for &c in msg[1..].iter().rev() {
        acc = acc * x + c;
    }
    (acc * x + s1) * x + msg[0]
}
