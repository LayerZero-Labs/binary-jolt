//! Batched product sumchecks sharing interleaved witness tables.

use super::passes::{self, eq_pass_tail_grain, eq_pass_waves_tail_grain, pass_blocks, PassTail};
use super::rows::{fold_chain, fold_rows, fold_rows_in_place, streamed, streams, with_scratch};
use crate::subprotocols::sumcheck::tail::Hole;
use crate::protocol::{eq1, gruen_coeffs, poly_eval, prove_round, zero, ProverTr, K};
use crate::field::simd::{Wide, V};

/// Splitting floors of ProductBatch's passes (`run_pass`'s `min_pairs`, in pairs, rounded up to whole blocks of
/// 2^(m/2) pairs). Rayon's adaptive splitting stops there, so tasks may be larger; a short wave or the tail's skipped
/// blocks can leave a task with fewer active pairs. Proof bytes do not depend on them: every producer call,
/// destination range and block weight is the same under any partition, and a pass's sums are exact (binary field).
///
/// A pass's work is estimated on its active pairs, those outside the tail blocks it skips (`active_pairs`): a small
/// trace pads most of its tables with the tail. A pass estimated under `SERIAL_NS` is one task, since waking workers
/// costs more than such a pass. Otherwise the floor aims at `TASK_NS` of estimated work (`pair_cost`), at least
/// `MIN_TASK_PAIRS` pairs. Fold and read passes cost ~15 ns per pair. Fill passes (first, deep, stream) call the
/// caller's producer, whose cost the batch does not know (from a copy to microseconds per position for DL rows):
/// their estimate takes a filled position at half a fold pair, and their floor is the active pairs of
/// `FILL_TASKS_PER_THREAD` tasks per thread, between a fold's `TASK_NS` and a target of `FILL_MAX_POSITIONS` filled
/// positions (the 32-pair minimum can exceed that target at depth >= 8).
const TASK_NS: usize = 16_000;
const SERIAL_NS: usize = 100_000;
const MIN_TASK_PAIRS: usize = 32;
const FILL_TASKS_PER_THREAD: usize = 8;
const FILL_MAX_POSITIONS: usize = 1 << 13;

/// Tables of at most this many bytes are allocated with half again their size, so that their first fold goes out
/// of place (`messages`' alternating branch) instead of in place by dependency waves. Larger tables fold in place,
/// which saves the memory. Small in tests, so that both branches run.
const SPLIT_ROOM_BYTES: usize = if cfg!(test) { 64 << 10 } else { 256 << 20 };

/// Estimated ns per pair of a fold pass (`fold`: fold 2 positions of `width` values) or a read pass (read them),
/// then every instance's products and linear terms. Calibrated on x86-64: a w=2 fold with one product measures
/// ~15 ns per pair.
fn pair_cost(width: usize, insts: &[ProductInst], fold: bool) -> usize {
    let prods: usize = insts.iter().map(|i| i.prods.len()).sum();
    let lin: usize = insts.iter().map(|i| i.lin.len()).sum();
    (if fold { 5 * width } else { width }) + 3 * prods + lin + 4
}

/// The pairs a pass over `pairs` pairs computes: those outside the tail blocks it skips ([`skipped_pairs`]).
fn active_pairs(pairs: usize, tail: Option<&PassTail>) -> usize {
    pairs - tail.map_or(0, |t| skipped_pairs(pairs, &t.pairs).len())
}

/// Minimum pairs per task of a fold (`fold`) or read pass over `pairs` pairs, `active` of them computed.
fn fold_task_pairs(pairs: usize, active: usize, width: usize, insts: &[ProductInst], fold: bool) -> usize {
    if fixed_schedule() {
        return passes::TASK_PAIRS;
    }
    let cost = pair_cost(width, insts, fold);
    if active.saturating_mul(cost) < SERIAL_NS {
        return pairs;
    }
    (TASK_NS / cost).clamp(MIN_TASK_PAIRS, passes::TASK_PAIRS)
}

/// Minimum pairs per task of a fill pass over `pairs` pairs, `active` of them computed, `per` filled positions per
/// pair.
fn fill_task_pairs(pairs: usize, active: usize, per: usize, width: usize, insts: &[ProductInst]) -> usize {
    if fixed_schedule() {
        return passes::TASK_PAIRS;
    }
    let cost = pair_cost(width, insts, true);
    if active.saturating_mul(per * cost / 2) < SERIAL_NS {
        return pairs;
    }
    let floor = (TASK_NS / cost * 2 / per).max(MIN_TASK_PAIRS);
    let ceil = (FILL_MAX_POSITIONS / per).max(floor);
    (active / (FILL_TASKS_PER_THREAD * rayon::current_num_threads())).clamp(floor, ceil)
}

#[cfg(test)]
thread_local!(static FIXED_SCHEDULE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
/// Tests: the previous schedule (`TASK_PAIRS`-pair tasks everywhere, no split room), to compare proof bytes against.
#[inline]
fn fixed_schedule() -> bool {
    #[cfg(test)]
    return FIXED_SCHEDULE.with(|c| c.get());
    #[cfg(not(test))]
    false
}

/// A pointer shared by the tasks of an in-place fold (see `ProductBatch::messages`).
#[derive(Clone, Copy)]
struct SharedRows(*mut u128);
// SAFETY: only used by eq-pass fills, whose blocks touch disjoint or already-read rows.
unsafe impl Send for SharedRows {}
unsafe impl Sync for SharedRows {}

/// One instance of a batched product sumcheck:
///   coef * sum_u eq(tau, u) [ sum_{(a,b) in prods} T_a(u) T_b(u) + sum_{c in lin} T_c(u) ]
/// over shared tables T. `claim` and `pi` are the running claim and eq prefix of the instance.
#[derive(Clone, Debug)]
pub struct ProductInst {
    pub tau: Vec<K>,
    pub coef: K,
    pub claim: K,
    pub pi: K,
    pub prods: Vec<(usize, usize)>,
    pub lin: Vec<usize>,
}

impl ProductInst {
    /// (q(0), q_inf) contributions of one pair, from the tables' values at 2j (v0) and 2j+1 (v1).
    #[inline]
    fn pair(&self, v0: &[u128], v1: &[u128]) -> (K, K) {
        // The products are added unreduced (one reduction per sum).
        let (mut q0, mut qi) = (Wide::zero(), Wide::zero());
        for &(x, y) in &self.prods {
            let (a, b) = (V::at_raw(v0, x), V::at_raw(v0, y));
            q0.madd2(a, b);
            qi.madd2(a.add(V::at_raw(v1, x)), b.add(V::at_raw(v1, y)));
        }
        let lin = self.lin.iter().fold(V::zero(), |s, &c| s.add(V::at_raw(v0, c)));
        (q0.get() + lin.get(), qi.get())
    }
}

/// One batched Gruen round: from every instance's eq-stripped message q_i (`q` holds `q.len() / insts.len()`
/// coefficients per instance: q(0), then q_inf when the round has degree 3) sends sum_i coef_i s_i(X) with
/// s_i(X) = pi_i eq(tau_i[k], X) q_i(X), and binds every instance's variable k to the challenge, which it returns.
pub fn gruen_round<P: ProverTr + ?Sized>(tr: &mut P, insts: &mut [ProductInst], k: usize, q: &[K], grind: u32) -> crate::protocol::Result<K> {
    let comps = q.len() / insts.len();
    let polys: Vec<Vec<K>> = insts.iter().zip(q.chunks_exact(comps)).map(|(i, q)| gruen_coeffs(i.claim, i.pi, i.tau[k], q[0], &q[1..])).collect::<crate::protocol::Result<_>>()?;
    let mut total = vec![zero(); comps + 2];
    for (inst, s) in insts.iter().zip(&polys) {
        for (t, &c) in total.iter_mut().zip(s) {
            *t += inst.coef * c;
        }
    }
    let r = prove_round(tr, &total, grind);
    for (inst, s) in insts.iter_mut().zip(&polys) {
        inst.claim = poly_eval(s, r);
        inst.pi *= eq1(inst.tau[k], r);
    }
    Ok(r)
}

/// Every instance's (q(0), q_inf) contributions of every pair of `rows` (pair k: positions 2k and
/// 2k + 1, `width` values each): out[(k ni + i) 2 ..][..2] for instance i of ni.
#[inline(always)]
fn pair_values(insts: &[ProductInst], rows: &[u128], width: usize, out: &mut [K]) {
    let ni = insts.len();
    #[cfg(zmm)]
    let done = pair_values_x4(insts, rows, width, out);
    #[cfg(not(zmm))]
    let done = 0;
    for (k, rows) in rows.chunks_exact(2 * width).enumerate().skip(done) {
        let (v0, v1) = rows.split_at(width);
        for (i, inst) in insts.iter().enumerate() {
            let (a, c) = inst.pair(v0, v1);
            out[(k * ni + i) * 2] = a;
            out[(k * ni + i) * 2 + 1] = c;
        }
    }
}

/// `pair_values` on four pairs per ZMM product, for the pairs in groups of four; returns how many
/// pairs it did.
#[cfg(zmm)]
#[inline]
fn pair_values_x4(insts: &[ProductInst], rows: &[u128], width: usize, out: &mut [K]) -> usize {
    use crate::field::simd::{Wide4, V4};
    let ni = insts.len();
    let pairs = rows.len() / (2 * width);
    let p4 = pairs & !3;
    assert!(out.len() >= 2 * ni * pairs && insts.iter().all(|i| i.prods.iter().all(|&(x, y)| x.max(y) < width) && i.lin.iter().all(|&c| c < width)));
    let st = 2 * width;
    let o = out.as_mut_ptr() as *mut u128;
    for k in (0..p4).step_by(4) {
        // SAFETY: pairs k .. k + 4 lie in `rows` (stride 2 width, every index below 2 width,
        // asserted) and their outputs in `out` (asserted); K is a 16-byte u128 wrapper.
        unsafe {
            let base = rows.as_ptr().add(k * st);
            for (i, inst) in insts.iter().enumerate() {
                let (mut q0, mut qi) = (Wide4::zero(), Wide4::zero());
                for &(x, y) in &inst.prods {
                    let (a, b, a1, b1) = if y == x + 1 {
                        // Adjacent factors: one 32-byte load per pair and side.
                        let pairs = |o: usize| {
                            let (u, v) = (V4::load2(base.add(o), base.add(st + o)), V4::load2(base.add(2 * st + o), base.add(3 * st + o)));
                            (V4::evens(u, v), V4::odds(u, v))
                        };
                        let ((a, b), (a1, b1)) = (pairs(x), pairs(width + x));
                        (a, b, a1, b1)
                    } else {
                        (V4::gather(base.add(x), st), V4::gather(base.add(y), st), V4::gather(base.add(width + x), st), V4::gather(base.add(width + y), st))
                    };
                    q0.madd2(a, b);
                    qi.madd2(a.add(a1), b.add(b1));
                }
                let lin = inst.lin.iter().fold(V4::zero(), |s, &c| s.add(V4::gather(base.add(c), st)));
                V4::store_pairs(q0.reduced().add(lin), qi.reduced(), o.add((k * ni + i) * 2), 2 * ni);
            }
        }
    }
    p4
}

/// With MAGNETAR_TWIST_TRACE set: one line per batch (shape and table size), for profiling.
fn batch_trace(kind: &str, width: usize, m: usize, insts: &[ProductInst]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("MAGNETAR_TWIST_TRACE").is_some()) {
        let prods: usize = insts.iter().map(|i| i.prods.len()).sum();
        let lin: usize = insts.iter().map(|i| i.lin.len()).sum();
        eprintln!("[batch] {kind} width={width} m={m} insts={} prods={prods} lin={lin} mib={}", insts.len(), (width << m) * 16 >> 20);
    }
}

/// Per instance (q(0), q_inf) from a pass's two components per instance.
fn pair_msgs(q: &[K]) -> Vec<(K, K)> {
    q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
}

/// The constant row of the positions `tail` of a table, from `fill` at two of them (empty when the
/// tail holds no pair of positions).
fn tail_row<F>(width: usize, tail: &std::ops::Range<usize>, fill: &F) -> Vec<u128>
where
    F: Fn(usize, &mut [u128]) + Sync,
{
    let p = tail.start.next_multiple_of(2);
    if p + 2 > tail.end {
        return Vec::new();
    }
    let mut rows = vec![0u128; 2 * width];
    fill(p, &mut rows);
    rows.truncate(width);
    rows
}

/// The pairs whose `per` positions all lie in `tail` (pair j covers positions per j .. per (j + 1)).
fn tail_pairs(tail: &std::ops::Range<usize>, per: usize) -> std::ops::Range<usize> {
    let (a, b) = (tail.start.div_ceil(per), tail.end / per);
    a..b.max(a)
}

/// The pairs a pass over `pairs` pairs skips when `tail` are tail pairs (`eq_pass_tail`'s blocks,
/// [`pass_blocks`]).
fn skipped_pairs(pairs: usize, tail: &std::ops::Range<usize>) -> std::ops::Range<usize> {
    let (lo_len, h) = pass_blocks(pairs, Some(tail));
    h.start * lo_len..h.end * lo_len
}

/// Batched Gruen rounds over interleaved tables (position-major, `width` values per position), low
/// variable first. Each round is one pass that folds the previous challenge into the tables and
/// computes every instance's message.
///
/// One buffer holds the tables. Folds alternate between its low part and the part right after the
/// current tables. A table of at most `SPLIT_ROOM_BYTES` is allocated with half again its size, so
/// that its first fold goes out of place too; a larger table's first fold runs in place, so that
/// batch never holds more than its produced tables.
pub struct ProductBatch {
    width: usize,
    vals: Vec<u128>,
    /// The current tables are vals[cur .. cur + len].
    cur: usize,
    len: usize,
    spare: Vec<u128>,
    pub insts: Vec<ProductInst>,
    /// Variables of every tau bound so far.
    round: usize,
    msg: Option<Vec<(K, K)>>,
    pending: Option<K>,
    /// Degree of the round polynomials: 3, or 2 when no instance has a product.
    degree: usize,
    /// Padding-aware batches (`produce`, `produce_bound`, `produce_with_bound`): the positions
    /// `hole` of the current tables are the constant row `tail` (`width` raw values) and are not
    /// stored; a pass stores the tail where it reads ([`ProductBatch::shrink_hole`]); a fold of two
    /// tail positions is the tail again, and a pass adds the skipped pairs' messages times their eq
    /// mass. Without a tail (`tail` empty) the hole is empty.
    hole: Hole,
    tail: Vec<u128>,
}

impl ProductBatch {
    /// Adopt evaluated rows after the producer has already sent its first round.
    pub(crate) fn from_evaluated(
        width: usize,
        vals: Vec<u128>,
        inst: ProductInst,
        round: usize,
        hole: std::ops::Range<usize>,
        tail: Vec<u128>,
    ) -> Self {
        let len = width << (inst.tau.len() - round);
        assert!(len <= vals.len());
        Self {
            width,
            vals,
            cur: 0,
            len,
            spare: Vec::new(),
            insts: vec![inst],
            round,
            msg: None,
            pending: None,
            degree: 3,
            hole: Hole::new(hole),
            tail,
        }
    }

    /// A batch whose tables are the first `len` raw values of `bufs.0` (stale contents: every producer writes the
    /// entries it reads), with tail row `tail`; small tables get room after them for their first fold
    /// (`SPLIT_ROOM_BYTES`).
    fn new(width: usize, len: usize, bufs: (Vec<u128>, Vec<u128>), insts: Vec<ProductInst>, round: usize, tail: Vec<u128>) -> Self {
        let (mut vals, spare) = bufs;
        let room = if !fixed_schedule() && len >= 4 * width && len * 16 <= SPLIT_ROOM_BYTES { len / 2 } else { 0 };
        crate::runtime::pool::fit(&mut vals, len + room);
        ProductBatch { width, vals, cur: 0, len, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail }
    }

    /// Degree-2 rounds (every instance linear in the tables).
    pub fn with_degree(mut self, degree: usize) -> Self {
        assert!(degree == 3 || (degree == 2 && self.insts.iter().all(|i| i.prods.is_empty())));
        self.degree = degree;
        self
    }

    /// Tables of 2^m positions produced by `fill(p0, rows)` (rows for positions p0 .. p0 +
    /// rows.len() / width), with the first round's messages computed in the same pass. The first
    /// `round` coordinates of every tau are already bound; `bufs` are recycled table buffers.
    /// Padding-aware: the positions `tail` (empty for none) are one constant row, which `fill`
    /// gives there; only the blocks of pairs holding another position are filled and stored, and
    /// the skipped pairs add their messages times their eq mass (as [`ProductBatch::produce_bound`],
    /// with the tables stored at full size).
    pub fn produce<F>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tail: std::ops::Range<usize>) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        assert!(insts.iter().all(|i| i.tau.len() == round + m), "produce: tau length");
        batch_trace("produce", width, m, &insts);
        let row = if m == 0 { Vec::new() } else { tail_row(width, &tail, &fill) };
        let mut b = Self::new(width, width << m, bufs, insts, round, row);
        if m == 0 {
            fill(0, &mut b.vals[..width]);
            return b;
        }
        let tv = b.tail_values();
        let (q, skip) = b.first_pass(m, 2, true, &tail, &tv, |p0, rows, insts, out| {
            fill(p0, rows);
            pair_values(insts, rows, width, out);
        });
        b.hole = Hole::new(2 * skip.start..2 * skip.end);
        b.msg = Some(pair_msgs(&q));
        b
    }

    /// [`ProductBatch::produce`] without storing the tables at 2^m positions (m >= 2): the first round's messages come
    /// from `fill`, the round goes on the transcript (as `prove_rounds` sends it), and the tables are stored after
    /// `depth` bound challenges (1 <= depth < m), at 2^(m - depth) positions. Fills `depth + 1` times but writes the
    /// tables once at a 2^depth-th of the size and never reads them at full size: the cheaper trade where memory
    /// bandwidth bounds the passes and `fill` is lookups. Padding-aware as [`ProductBatch::produce`]. Each further
    /// round before the store takes its messages from `fill`'s rows folded on the fly by the
    /// challenges so far ([`ProductBatch::stream_pass`], nothing stored); the last pass stores the tables bound to every
    /// challenge with the next round's messages ([`ProductBatch::deep_bound_pass`]). Every message is the one the
    /// stored tables would give (field arithmetic is exact), so the proof bytes do not depend on `depth`. Returns the
    /// batch and the `depth` challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound<F, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        fill: F,
        tr: &mut P,
        grind: u32,
        tail: std::ops::Range<usize>,
        depth: usize,
    ) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_bound_degree(width, m, insts, round, bufs, fill, tr, grind, tail, depth, 3)
    }

    /// [`ProductBatch::produce_bound`] with round polynomials of `degree` (as [`ProductBatch::with_degree`] sets it for
    /// [`ProductBatch::produce`]'s batch): its rounds before the store are proved at that degree too.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_degree<F, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        fill: F,
        tr: &mut P,
        grind: u32,
        tail: std::ops::Range<usize>,
        depth: usize,
        degree: usize,
    ) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_bound: tau length");
        assert!((1..m).contains(&depth), "produce_bound: depth {depth} with {m} variables");
        batch_trace("produce_bound", width, m, &insts);
        let row = tail_row(width, &tail, &fill);
        let mut b = Self::new(width, width << (m - depth), bufs, insts, round, row).with_degree(degree);
        let tv = b.tail_values();
        let (q, _) = b.first_pass(m, 2, false, &tail, &tv, |p0, rows, insts, out| {
            fill(p0, rows);
            pair_values(insts, rows, width, out);
        });
        b.msg = Some(pair_msgs(&q));
        let rs = b.deep_rounds(m, depth, &fill, &tail, tr, grind)?;
        Ok((b, rs))
    }

    /// The first round's pass of every producer: each instance's eq-weighted `comps` components over the 2^(m-1) pairs,
    /// from `fill(p0, rows, insts, out)` (the rows of positions p0 .., two per pair, and the pairs' components). With
    /// `store` the rows are the tables at 2^m positions (written past the caches when large), otherwise scratch. With
    /// a tail the pairs whose positions all lie in `tail` are skipped and add `tail_vals` times their eq mass. Returns
    /// the sums and the skipped pairs.
    fn first_pass<F>(&mut self, m: usize, comps: usize, store: bool, tail: &std::ops::Range<usize>, tail_vals: &[K], fill: F) -> (Vec<K>, std::ops::Range<usize>)
    where
        F: Fn(usize, &mut [u128], &[ProductInst], &mut [K]) + Sync,
    {
        let (width, ni, pairs) = (self.width, self.insts.len(), 1usize << (m - 1));
        let pt = self.pass_tail(tail_pairs(tail, 2), tail_vals);
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let grain = fill_task_pairs(pairs, active_pairs(pairs, pt.as_ref()), 2, width, &self.insts);
        let insts = &self.insts;
        if !store {
            return eq_pass_tail_grain(&rests, comps, pairs, &mut [], 0, pt, grain, |j0, _, out| {
                with_scratch(2 * width * (out.len() / (comps * ni)), |rows| fill(2 * j0, rows, insts, out))
            });
        }
        if !streams(width << m) {
            return eq_pass_tail_grain(&rests, comps, pairs, &mut self.vals[..width << m], 2 * width, pt, grain, |j0, dst, out| fill(2 * j0, dst, insts, out));
        }
        let tab = SharedRows(self.vals.as_mut_ptr());
        eq_pass_tail_grain(&rests, comps, pairs, &mut [], 0, pt, grain, |j0, _, out| {
            let tab = tab;
            let len = 2 * width * (out.len() / (comps * ni));
            // SAFETY: the pairs of this call own positions 2 j0 .. of the table, which holds 2^m positions.
            unsafe { streamed(tab.0.add(2 * j0 * width), len, |rows| fill(2 * j0, rows, insts, out)) }
        })
    }

    /// The rounds of a deep producer from round 1's messages (in `msg`) on: round 1 and the `depth - 1` streamed rounds
    /// on the transcript, then the storing pass with the next round's messages. Returns the `depth` challenges.
    fn deep_rounds<F, P>(&mut self, m: usize, depth: usize, fill: &F, tail: &std::ops::Range<usize>, tr: &mut P, grind: u32) -> crate::protocol::Result<Vec<K>>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        let mut rs = Vec::with_capacity(depth);
        loop {
            let r = self.round(tr, grind)?;
            // The tables are not stored yet: the next pass folds every challenge itself.
            self.pending = None;
            rs.push(r);
            if rs.len() == depth {
                break;
            }
            self.msg = Some(self.stream_pass(m, &rs, fill, tail));
        }
        self.msg = Some(self.deep_bound_pass(m, &rs, fill, tail));
        Ok(rs)
    }

    /// `produce` then every round (`prove_rounds`): on x86-64 with m >= 2 through `produce_bound`,
    /// so the tables are never stored at full size (memory bandwidth bounds these passes there).
    /// Same proof bytes either way. Returns the batch (for `finals`) and the challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_produced<F, P>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tr: &mut P, grind: u32) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        if cfg!(target_arch = "x86_64") && m >= 2 {
            let (mut b, mut rs) = Self::produce_bound(width, m, insts, round, bufs, fill, tr, grind, 0..0, 1)?;
            rs.extend(b.prove_rounds(tr, grind)?);
            return Ok((b, rs));
        }
        let mut b = Self::produce(width, m, insts, round, bufs, fill, 0..0);
        let rs = b.prove_rounds(tr, grind)?;
        Ok((b, rs))
    }

    /// `produce` with the first round's messages computed by the caller in the same pass:
    /// `fill(p0, rows, out)` fills the rows of positions p0 .. (two per pair) and writes `comps`
    /// values per pair and instance into `out` (pair-major); `finish` maps an instance's
    /// eq-weighted component sums to its (q(0), q_inf).
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with<F, G>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), comps: usize, fill: F, finish: G) -> Self
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
    {
        assert!(m >= 1 && insts.iter().all(|i| i.tau.len() == round + m), "produce_with: tau length");
        batch_trace("produce_with", width, m, &insts);
        let mut b = Self::new(width, width << m, bufs, insts, round, Vec::new());
        let (q, _) = b.first_pass(m, comps, true, &(0..0), &[], |p0, rows, _, out| fill(p0, rows, out));
        b.msg = Some(q.chunks_exact(comps).map(finish).collect());
        b
    }

    /// [`ProductBatch::produce_with`] stored after `depth` bound challenges, as [`ProductBatch::produce_bound`] is
    /// [`ProductBatch::produce`]'s: round 1 from `fill`'s components (into scratch rows, with `finish`), `depth - 1`
    /// streamed rounds from `rows` (the same rows without the components), the store at 2^(m - depth) positions. Same
    /// proof bytes for every depth. Returns the batch and the `depth` challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with_bound<F, G, R, P>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        comps: usize,
        fill: F,
        finish: G,
        rows: R,
        tr: &mut P,
        grind: u32,
        tail: std::ops::Range<usize>,
        depth: usize,
    ) -> crate::protocol::Result<(Self, Vec<K>)>
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
        R: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_with_bound: tau length");
        assert!((1..m).contains(&depth), "produce_with_bound: depth {depth} with {m} variables");
        batch_trace("produce_with_bound", width, m, &insts);
        let row = tail_row(width, &tail, &rows);
        let mut b = Self::new(width, width << (m - depth), bufs, insts, round, row);
        // The tail pair's components (both positions the tail row).
        let tc: Vec<K> = if b.tail.is_empty() {
            Vec::new()
        } else {
            let (mut scratch, mut out) = (vec![0u128; 2 * width], vec![zero(); comps * b.insts.len()]);
            fill(tail.start.next_multiple_of(2), &mut scratch, &mut out);
            out
        };
        let (q, _) = b.first_pass(m, comps, false, &tail, &tc, |p0, scratch, _, out| fill(p0, scratch, out));
        b.msg = Some(q.chunks_exact(comps).map(finish).collect());
        let rs = b.deep_rounds(m, depth, &rows, &tail, tr, grind)?;
        Ok((b, rs))
    }

    /// The tables of a bound producer stored after challenges drawn elsewhere: the first `round` coordinates of every
    /// tau are bound in `fill`'s rows, and `rs` (1 <= j < m) more were drawn by the caller, whose rounds (from a
    /// small-value grid, for example) left every instance's claim and eq prefix at `insts`. One storing pass
    /// ([`ProductBatch::deep_bound_pass`]) writes the tables at 2^(m - j) positions bound to `rs`, with the next round's
    /// messages: the batch is where [`ProductBatch::produce_bound`] at depth j would be after its rounds.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_after<F>(
        width: usize,
        m: usize,
        insts: Vec<ProductInst>,
        round: usize,
        bufs: (Vec<u128>, Vec<u128>),
        fill: F,
        rs: &[K],
        tail: std::ops::Range<usize>,
    ) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let depth = rs.len();
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_bound_after: tau length");
        assert!((1..m).contains(&depth), "produce_bound_after: {depth} challenges with {m} variables");
        batch_trace("produce_bound_after", width, m, &insts);
        let len = width << (m - depth);
        let row = tail_row(width, &tail, &fill);
        let mut b = Self::new(width, len, bufs, insts, round + depth, row);
        b.msg = Some(b.deep_bound_pass(m, rs, &fill, &tail));
        b
    }

    /// Per instance (q(0), q_inf) of a pair of tail positions (empty without a tail).
    fn tail_values(&self) -> Vec<K> {
        if self.tail.is_empty() {
            return Vec::new();
        }
        let mut out = vec![zero(); 2 * self.insts.len()];
        let pair: Vec<u128> = self.tail.iter().chain(&self.tail).copied().collect();
        pair_values(&self.insts, &pair, self.width, &mut out);
        out
    }

    /// The pass tail on pairs `pairs` with values `vals` (`None` without a tail).
    fn pass_tail<'a>(&self, pairs: std::ops::Range<usize>, vals: &'a [K]) -> Option<PassTail<'a>> {
        (!self.tail.is_empty()).then_some(PassTail { pairs, vals })
    }

    /// Store the tail in the positions of the hole outside `keep`, which a pass is about to read;
    /// the hole becomes its part inside `keep`.
    fn shrink_hole(&mut self, keep: std::ops::Range<usize>) {
        let w = self.width;
        for range in self.hole.keep(keep) {
            for row in self.vals[self.cur + range.start * w..self.cur + range.end * w].chunks_exact_mut(w) {
                row.copy_from_slice(&self.tail);
            }
        }
    }

    /// The storing pass of the bound producers (`produce_bound`, `produce_with_bound`, `produce_bound_after`), after `rs` (j >= 1) bound
    /// challenges: the tables at 2^(m-j) positions bound to every one of them, from `fill`'s rows at 2^m positions (each
    /// pair of the stored tables from 2^(j+1) filled positions, filled into scratch, folded j times, stored), with the
    /// next round's messages. j = 1 is `produce_bound`'s second pass.
    fn deep_bound_pass<F>(&mut self, m: usize, rs: &[K], fill: &F, tail: &std::ops::Range<usize>) -> Vec<(K, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let (width, half, ni) = (self.width, self.len, self.insts.len());
        let per = 2usize << rs.len();
        debug_assert_eq!(half, width << (m - rs.len()));
        // Pairs j of the bound tables from positions per j .. per (j + 1) of the filled ones; with a tail, the pairs
        // whose positions are all tail positions are tail pairs (the bound tail is the tail row).
        let tv = self.tail_values();
        let tail = self.pass_tail(tail_pairs(tail, per), &tv);
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let pairs = 1usize << (m - 1 - rs.len());
        let grain = fill_task_pairs(pairs, active_pairs(pairs, tail.as_ref()), per, width, &self.insts);
        let insts = &self.insts;
        let (q, read) = if streams(half) {
            let tab = SharedRows(self.vals.as_mut_ptr());
            eq_pass_tail_grain(&rests, 2, pairs, &mut [], 0, tail, grain, |j0, _, out| {
                let tab = tab;
                let cnt = out.len() / (2 * ni);
                let filled_len = per * cnt * width;
                with_scratch(filled_len + filled_len / 2 + 2 * cnt * width, |s| {
                    let (filled, rest) = s.split_at_mut(filled_len);
                    let (tmp, bound) = rest.split_at_mut(filled_len / 2);
                    fill(per * j0, filled);
                    fold_chain(filled, tmp, bound, width, rs);
                    pair_values(insts, bound, width, out);
                    // SAFETY: the pairs of this call own positions 2 j0 .. 2 (j0 + cnt) of the
                    // bound tables (2^(m-j) positions).
                    unsafe {
                        #[cfg(zmm)]
                        {
                            crate::field::simd::stream_copy(tab.0.add(2 * j0 * width), bound.as_ptr(), bound.len());
                            crate::field::simd::stream_fence();
                        }
                        #[cfg(not(zmm))]
                        std::ptr::copy_nonoverlapping(bound.as_ptr(), tab.0.add(2 * j0 * width), bound.len());
                    }
                })
            })
        } else {
            eq_pass_tail_grain(&rests, 2, pairs, &mut self.vals[..half], 2 * width, tail, grain, |j0, d, out| {
                let filled_len = per / 2 * d.len();
                with_scratch(filled_len + filled_len / 2, |s| {
                    let (filled, tmp) = s.split_at_mut(filled_len);
                    fill(per * j0, filled);
                    fold_chain(filled, tmp, d, width, rs);
                });
                pair_values(insts, d, width, out);
            })
        };
        self.hole = Hole::new(2 * read.start..2 * read.end);
        pair_msgs(&q)
    }

    /// A streamed round of the deep producers after `rs` (j >= 1) bound challenges: the round's messages from
    /// `fill`'s rows at 2^m positions folded by every challenge (2^(j+1) filled positions per pair), nothing stored.
    fn stream_pass<F>(&self, m: usize, rs: &[K], fill: &F, tail: &std::ops::Range<usize>) -> Vec<(K, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        let (width, ni) = (self.width, self.insts.len());
        let per = 2usize << rs.len();
        let tv = self.tail_values();
        let tail = self.pass_tail(tail_pairs(tail, per), &tv);
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let pairs = 1usize << (m - 1 - rs.len());
        let grain = fill_task_pairs(pairs, active_pairs(pairs, tail.as_ref()), per, width, &self.insts);
        let insts = &self.insts;
        let (q, _) = eq_pass_tail_grain(&rests, 2, pairs, &mut [], 0, tail, grain, |j0, _, out| {
            let cnt = out.len() / (2 * ni);
            let filled_len = per * cnt * width;
            with_scratch(filled_len + filled_len / 2 + 2 * cnt * width, |s| {
                let (filled, rest) = s.split_at_mut(filled_len);
                let (tmp, bound) = rest.split_at_mut(filled_len / 2);
                fill(per * j0, filled);
                fold_chain(filled, tmp, bound, width, rs);
                pair_values(insts, bound, width, out);
            })
        });
        pair_msgs(&q)
    }

    /// Remaining variables (log2 of the table positions after folding the pending challenge).
    pub fn vars(&self) -> usize {
        let p = (self.len / self.width).trailing_zeros() as usize;
        p - self.pending.is_some() as usize
    }

    /// Per instance (q(0), q_inf) of the current round.
    pub(crate) fn messages(&mut self) -> Vec<(K, K)> {
        if let Some(m) = self.msg.take() {
            return m;
        }
        let w = self.width;
        let m = self.vars();
        let pairs = 1usize << (m - 1);
        // Padding-aware: the pairs whose positions all lie in the hole are tail pairs, and the
        // positions a pass reads are stored first (the tail row outside the pairs it skips).
        let per = if self.pending.is_some() { 4 } else { 2 };
        let tp = tail_pairs(&self.hole.range(), per);
        let tv = self.tail_values();
        if !self.tail.is_empty() {
            let skip = skipped_pairs(pairs, &tp);
            self.shrink_hole(per * skip.start..per * skip.end);
        }
        let tail = self.pass_tail(tp, &tv);
        let active = active_pairs(pairs, tail.as_ref());
        let rests: Vec<&[K]> = self.insts.iter().map(|i| &i.tau[self.round + 1..]).collect();
        let insts = &self.insts;
        let ni = insts.len();
        let (q, read) = match self.pending.take() {
            Some(r) if self.cur != 0 || self.len + (w << m) <= self.vals.len() => {
                // The tables fill part of the buffer: fold into the other part (from the low
                // part to right after it, from a high part to the start of the buffer).
                let (src_at, dst_at) = if self.cur == 0 { (0, self.len) } else { (self.cur, 0) };
                let (low, high) = self.vals.split_at_mut(src_at.max(dst_at));
                let (src, dst) = if self.cur == 0 { (&low[..self.len], &mut high[..w << m]) } else { (&high[..self.len], &mut low[..w << m]) };
                let grain = fold_task_pairs(pairs, active, w, insts, true);
                let q = if streams(w << m) {
                    let tab = SharedRows(dst.as_mut_ptr());
                    eq_pass_tail_grain(&rests, 2, pairs, &mut [], 0, tail, grain, |j0, _, out| {
                        let tab = tab;
                        // SAFETY: the pairs of this call own positions 2 j0 .. of the table.
                        unsafe {
                            streamed(tab.0.add(2 * j0 * w), 2 * w * (out.len() / (2 * ni)), |d| {
                                fold_rows(src, d, 2 * j0, w, r);
                                pair_values(insts, d, w, out);
                            })
                        }
                    })
                } else {
                    eq_pass_tail_grain(&rests, 2, pairs, dst, 2 * w, tail, grain, |j0, d, out| {
                        fold_rows(src, d, 2 * j0, w, r);
                        pair_values(insts, d, w, out);
                    })
                };
                (self.cur, self.len) = (dst_at, w << m);
                (q.0, Some(q.1))
            }
            Some(r) => {
                // The tables fill the buffer (the first fold): fold in place. The pairs j0 ..
                // j0 + cnt of a fill write positions 2 j0 .. 2 (j0 + cnt) from positions 4 j0 ..
                // 4 (j0 + cnt), so the block of pairs h writes where block h/2 read, and
                // `eq_pass_waves_tail_grain` runs block h after block h/2; within a fill the positions go
                // up, behind the reads.
                assert!(self.cur == 0 && self.len == 2 * (w << m));
                let base = SharedRows(self.vals.as_mut_ptr());
                let stream = streams(self.len);
                let grain = fold_task_pairs(pairs, active, w, insts, true);
                let q = eq_pass_waves_tail_grain(&rests, 2, pairs, tail, grain, |j0, out| {
                    let cnt = out.len() / (2 * ni);
                    let base = base;
                    if stream {
                        // Folded into scratch, then written: every read of the call precedes its
                        // writes.
                        // SAFETY: as above; the call reads positions 4 j0 .. 4 (j0 + cnt), which
                        // no concurrent call writes, and writes 2 j0 .. 2 (j0 + cnt).
                        unsafe {
                            let src = std::slice::from_raw_parts(base.0.add(4 * j0 * w), 4 * cnt * w);
                            streamed(base.0.add(2 * j0 * w), 2 * cnt * w, |d| {
                                fold_rows(src, d, 0, w, r);
                                pair_values(insts, d, w, out);
                            })
                        }
                        return;
                    }
                    // SAFETY: as above; the buffer holds 2^(m+1) positions and outlives the pass.
                    let d = unsafe {
                        fold_rows_in_place(base.0, 2 * j0..2 * (j0 + cnt), w, r);
                        std::slice::from_raw_parts(base.0.add(2 * j0 * w), 2 * cnt * w)
                    };
                    pair_values(insts, d, w, out);
                });
                self.len = w << m;
                (q.0, Some(q.1))
            }
            None => {
                let src = &self.vals[self.cur..self.cur + self.len];
                let grain = fold_task_pairs(pairs, active, w, insts, false);
                let (q, _) = eq_pass_tail_grain(&rests, 2, pairs, &mut [], 0, tail, grain, |j0, _, out| {
                    let cnt = out.len() / (2 * ni);
                    pair_values(insts, &src[2 * j0 * w..2 * (j0 + cnt) * w], w, out);
                });
                (q, None)
            }
        };
        // A fold pass stores the bound positions of the pairs it read.
        if let Some(skip) = read {
            self.hole = Hole::new(2 * skip.start..2 * skip.end);
        }
        pair_msgs(&q)
    }

    /// The challenge of a shared round whose transcript owner holds the claims.
    pub(crate) fn bind_challenge(&mut self, r: K) {
        self.round += 1;
        self.pending = Some(r);
    }

    /// Prove the current round on the transcript and bind its variable (the fold happens in the next pass).
    fn round<P: ProverTr + ?Sized>(&mut self, tr: &mut P, grind: u32) -> crate::protocol::Result<K> {
        let msgs = self.messages();
        let q: Vec<K> = if self.degree == 3 { msgs.iter().flat_map(|&(q0, qi)| [q0, qi]).collect() } else { msgs.iter().map(|m| m.0).collect() };
        let r = gruen_round(tr, &mut self.insts, self.round, &q, grind)?;
        self.bind_challenge(r);
        Ok(r)
    }

    /// Continue one already-mixed product relation in factored cubic form.
    pub(crate) fn prove_factored<P: ProverTr>(
        &mut self,
        tr: &mut P,
        grind: u32,
    ) -> crate::protocol::Result<Vec<K>> {
        assert_eq!(self.insts.len(), 1);
        assert_eq!(self.insts[0].coef, crate::protocol::one());
        assert_eq!(self.degree, 3);
        let mut point = Vec::with_capacity(self.vars());
        while self.vars() > 0 {
            let (q0, qi) = self.messages()[0];
            let inst = &mut self.insts[0];
            let mut g = super::GruenClaim {
                pi: inst.pi,
                claim: inst.claim,
            };
            let r = g.send_factored(tr, inst.tau[self.round], q0, qi, grind)?;
            inst.pi = g.pi;
            inst.claim = g.claim;
            self.round += 1;
            self.pending = Some(r);
            point.push(r);
        }
        Ok(point)
    }

    /// Prove every remaining round on the transcript (batched messages), returning the challenges.
    pub fn prove_rounds<P: ProverTr + ?Sized>(&mut self, tr: &mut P, grind: u32) -> crate::protocol::Result<Vec<K>> {
        let mut out = Vec::new();
        while self.vars() > 0 {
            out.push(self.round(tr, grind)?);
        }
        Ok(out)
    }

    /// The tables' values at the bound point (all variables bound).
    pub fn finals(&mut self) -> Vec<K> {
        let w = self.width;
        self.shrink_hole(0..0);
        if let Some(r) = self.pending.take() {
            assert_eq!(self.len, 2 * w, "finals before the last round");
            // SAFETY: the two positions at `cur` lie inside the buffer, which `self` holds mutably.
            unsafe { fold_rows_in_place(self.vals.as_mut_ptr().add(self.cur), 0..1, w, r) };
            self.len = w;
        }
        assert_eq!(self.len, w, "finals before the last round");
        self.vals[self.cur..self.cur + w].iter().map(|&x| K::from_raw(x)).collect()
    }

    /// Release the table buffers for reuse.
    pub fn into_buffers(mut self) -> (Vec<u128>, Vec<u128>) {
        (std::mem::take(&mut self.vals), std::mem::take(&mut self.spare))
    }
}

impl Drop for ProductBatch {
    fn drop(&mut self) {
        crate::runtime::pool::give(std::mem::take(&mut self.vals));
        crate::runtime::pool::give(std::mem::take(&mut self.spare));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{jt, TestRng};

    type Tr = jt::P<jt::ProverState>;
    type Bufs = (Vec<u128>, Vec<u128>);
    /// A batch's `produce*` call on a transcript, from recycled buffers: the batch and the challenges it drew.
    type Start<'a> = dyn Fn(Bufs, &mut Tr) -> (ProductBatch, Vec<K>) + Sync + 'a;
    /// A `Start` given the tail of the table's positions.
    type TailStart<'a> = dyn Fn(std::ops::Range<usize>, Bufs, &mut Tr) -> (ProductBatch, Vec<K>) + Sync + 'a;
    /// An instance's products and linear terms.
    type Terms<'a> = (&'a [(usize, usize)], &'a [usize]);

    /// One product of two columns (BitZ's dense layers), w = 2.
    const ONE_PRODUCT: &[Terms] = &[(&[(0, 1)], &[])];
    /// Two instances, w = 4.
    const TWO: &[Terms] = &[(&[(0, 1), (2, 3)], &[0]), (&[(1, 3)], &[2])];
    /// Three instances of three products and one linear term (adjacent and gathered factors), w = 12.
    const THREE: &[Terms] = &[(&[(0, 1), (2, 3), (0, 2)], &[3]), (&[(4, 5), (6, 7), (5, 7)], &[11]), (&[(8, 9), (10, 11), (8, 11)], &[1])];
    /// Two instances, w = 10 (DL's component producers).
    const COMPONENTS: &[Terms] = &[(&[(0, 1), (2, 3), (4, 6)], &[5]), (&[(6, 7), (8, 9), (1, 8)], &[9])];
    /// Every product of two columns and a linear term, w = 2.
    const EVERY_PRODUCT: Terms = (&[(0, 1), (0, 0), (1, 1), (1, 0)], &[0]);
    /// Sixteen such instances, whose fold pair is estimated at 222 ns: a table small enough for split room (64 KiB in
    /// tests) has passes estimated above the serial cost.
    const SIXTEEN: &[Terms] = &[EVERY_PRODUCT; 16];

    /// Sets this thread's schedule for one arm and restores the previous one on drop, so a panicking arm does not
    /// leak it.
    struct Schedule(bool);

    impl Schedule {
        fn fixed(on: bool) -> Self {
            Schedule(FIXED_SCHEDULE.with(|c| c.replace(on)))
        }
    }

    impl Drop for Schedule {
        fn drop(&mut self) {
            FIXED_SCHEDULE.with(|c| c.set(self.0));
        }
    }

    /// What a proof through a batch shows: its NARG bytes, every challenge and the tables' final values.
    #[derive(Debug, PartialEq)]
    struct Outcome {
        narg: Vec<u8>,
        rs: Vec<K>,
        finals: Vec<K>,
    }

    fn fresh() -> Bufs {
        (Vec::new(), Vec::new())
    }

    /// `start` on a fresh transcript from `bufs`, then every remaining round and the finals. Right after the call
    /// the buffer holds the tables plus, with `room`, half again their size; when the next round's message is cached
    /// and no fold is pending, the read pass gives that message again.
    fn run(start: &Start, room: Option<bool>, bufs: Bufs) -> (Outcome, Bufs) {
        let mut tr = jt::prover(b"product-batch/schedule");
        let (mut b, mut rs) = start(bufs, &mut tr);
        if let Some(room) = room {
            assert_eq!(b.vals.len(), b.len + if room { b.len / 2 } else { 0 }, "table buffer");
        }
        if b.pending.is_none() {
            if let Some(msg) = b.msg.take() {
                assert_eq!(b.messages(), msg, "read pass");
                b.msg = Some(msg);
            }
        }
        rs.extend(b.prove_rounds(&mut tr, 0).unwrap());
        let finals = b.finals();
        (Outcome { narg: tr.narg().to_vec(), rs, finals }, b.into_buffers())
    }

    /// `start` proves the same in every arm: the fixed and the cost-aware schedule in pools of 1, 3 and 8 threads,
    /// each from `bufs` and again from its own recycled buffers. Every arm's outcome (its NARG bytes, which hold every
    /// round's message, its challenges and its tables' final values) equals the first one's (the fixed schedule on one
    /// thread from `bufs`), which it returns. `room`: whether the cost-aware schedule gives the table split room (None:
    /// not checked).
    fn check(name: &str, room: Option<bool>, bufs: &(dyn Fn() -> Bufs + Sync), start: &Start) -> Outcome {
        let mut reference: Option<Outcome> = None;
        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for fixed in [true, false] {
                let runs = pool.install(|| {
                    let _arm = Schedule::fixed(fixed);
                    let room = room.map(|r| r && !fixed);
                    let (first, used) = run(start, room, bufs());
                    [first, run(start, room, used).0]
                });
                for (outcome, buffers) in runs.into_iter().zip(["given", "recycled"]) {
                    if let Some(reference) = &reference {
                        assert_eq!(&outcome, reference, "{name}: {threads} threads, fixed schedule {fixed}, {buffers} buffers");
                    } else {
                        reference = Some(outcome);
                    }
                }
            }
        }
        reference.unwrap()
    }

    /// Asserts that the cost-aware schedule splits each pass of a case into two tasks or more, in a pool of 3 threads
    /// (8 threads give fill passes smaller floors): its fill passes (pairs, active pairs, filled positions per pair)
    /// and fold passes (pairs, active pairs) on tables of `width` values with instances `insts`. Keeps the cases that
    /// test split passes above the serial cost.
    fn assert_splits(name: &str, width: usize, insts: &[ProductInst], fills: &[(usize, usize, usize)], folds: &[(usize, usize)]) {
        // As `run_pass`: the floor rounded up to whole blocks.
        let splits = |pairs: usize, floor: usize| {
            let lo_len = pass_blocks(pairs, None).0;
            2 * floor.div_ceil(lo_len).max(1) * lo_len <= pairs
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        pool.install(|| {
            for &(pairs, active, per) in fills {
                assert!(splits(pairs, fill_task_pairs(pairs, active, per, width, insts)), "{name}: fill pass over {pairs} pairs");
            }
            for &(pairs, active) in folds {
                assert!(splits(pairs, fold_task_pairs(pairs, active, width, insts, true)), "{name}: fold over {pairs} pairs");
            }
        });
    }

    /// Instances over `vars` variables with random eq points, coefficients, claims and eq prefixes.
    fn insts(seed: u64, vars: usize, terms: &[Terms]) -> Vec<ProductInst> {
        let mut rng = TestRng(seed);
        terms
            .iter()
            .map(|&(prods, lin)| ProductInst { tau: rng.ks(vars), coef: rng.k(), claim: rng.k(), pi: rng.k(), prods: prods.to_vec(), lin: lin.to_vec() })
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum Rows {
        /// Copies of a stored table's rows (BitZ's producers).
        Stored,
        /// Values computed with a few field products each, by position (DL's).
        Computed,
    }

    const PRODUCERS: [Rows; 2] = [Rows::Stored, Rows::Computed];

    /// A producer of 2^m positions of `width` values whose positions `tail` all hold the row of `tail.start`.
    struct Table {
        width: usize,
        tail: std::ops::Range<usize>,
        kind: Rows,
        stored: Vec<u128>,
    }

    impl Table {
        fn new(kind: Rows, width: usize, m: usize, tail: std::ops::Range<usize>, seed: u64) -> Self {
            let mut t = Table { width, tail, kind, stored: Vec::new() };
            if let Rows::Stored = kind {
                let mut rng = TestRng(seed);
                let random: Vec<u128> = (0..width << m).map(|_| rng.k().to_raw()).collect();
                t.stored = (0..width << m).map(|i| random[t.position(i / width) * width + i % width]).collect();
            }
            t
        }

        /// The position whose row position `p` holds.
        fn position(&self, p: usize) -> usize {
            if self.tail.contains(&p) { self.tail.start } else { p }
        }

        fn fill(&self, p0: usize, rows: &mut [u128]) {
            let w = self.width;
            if let Rows::Stored = self.kind {
                rows.copy_from_slice(&self.stored[p0 * w..p0 * w + rows.len()]);
                return;
            }
            for (k, row) in rows.chunks_exact_mut(w).enumerate() {
                let p = self.position(p0 + k) as u128;
                for (c, x) in row.iter_mut().enumerate() {
                    let (a, b) = (K::from_raw((p << 64) | (c as u128 + 1)), K::from_raw(p.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((c as u128) << 32)));
                    *x = (a * b + a * a * b + b * b).to_raw();
                }
            }
        }
    }

    /// The last 3/8 of 2^m positions, from `offset` positions further on.
    fn last_three_eighths(m: usize, offset: usize) -> std::ops::Range<usize> {
        (5 << m) / 8 + offset..1 << m
    }

    /// A component producer as DL's: the rows of positions p0 .. (two per pair) and four components per pair and
    /// instance, (q(0) + r0 y, y, q_inf + r0 z, z) for values y and z of the pair, which `finish` maps to the
    /// instance's (q(0), q_inf) of the pair.
    fn components<'a>(t: &'a Table, insts: &'a [ProductInst], r0: K) -> impl Fn(usize, &mut [u128], &mut [K]) + Sync + 'a {
        move |p0, rows, out| {
            t.fill(p0, rows);
            let w = t.width;
            for (pair, out) in rows.chunks_exact(2 * w).zip(out.chunks_exact_mut(4 * insts.len())) {
                let (v0, v1) = pair.split_at(w);
                let (y, z) = (K::from_raw(v0[0]) * K::from_raw(v1[w - 1]), K::from_raw(v1[0]) + K::from_raw(v0[1]));
                for (inst, o) in insts.iter().zip(out.chunks_exact_mut(4)) {
                    let (q0, qi) = inst.pair(v0, v1);
                    o.copy_from_slice(&[q0 + r0 * y, y, qi + r0 * z, z]);
                }
            }
        }
    }

    /// `produce` then every round, and the read pass right after it: w = 2 with one product at m = 3, 9, 11 (64 KiB,
    /// the largest table with room in tests: the alternating first fold) and 12 (128 KiB, no room: the waves fold);
    /// w = 4 with two instances and a tail at m = 11 (no room) and at m = 9 (32 KiB with room, so its first fold has
    /// room and a hole; streamed on `cfg(zmm)`).
    #[test]
    fn produce_proves_the_same_under_every_schedule() {
        for kind in PRODUCERS {
            for (m, room) in [(3, true), (9, true), (11, true), (12, false)] {
                let t = Table::new(kind, 2, m, 0..0, m as u64);
                let is = insts(m as u64, m, ONE_PRODUCT);
                check(&format!("produce w=2 m={m} {kind:?}"), Some(room), &fresh, &|bufs, _| {
                    (ProductBatch::produce(2, m, is.clone(), 0, bufs, |p, r| t.fill(p, r), 0..0), Vec::new())
                });
            }
            for (m, tail, room) in [(11, last_three_eighths(11, 0), false), (9, last_three_eighths(9, 3), true)] {
                let t = Table::new(kind, 4, m, tail.clone(), m as u64);
                let is = insts(m as u64, m, TWO);
                check(&format!("produce w=4 m={m} tail {tail:?} {kind:?}"), Some(room), &fresh, &|bufs, _| {
                    (ProductBatch::produce(4, m, is.clone(), 0, bufs, |p, r| t.fill(p, r), tail.clone()), Vec::new())
                });
            }
        }
    }

    /// The deep producers: `produce_bound` at depths 1 and 2 (w = 4, two instances, m = 12; stored 128 and 64 KiB),
    /// `produce_bound_after` at depth 2 (w = 12, three instances, m = 11; 96 KiB), with and without a tail, and the
    /// tables with room and a hole: `produce_bound` w = 2, m = 7, depth 2 (1 KiB stored, not streamed even on
    /// `cfg(zmm)`; a tail in `stream_pass`) and `produce_bound_after` w = 12, m = 10, depth 2 (48 KiB, streamed on
    /// `cfg(zmm)`), with tails that do not start on a block boundary.
    #[test]
    fn deep_producers_prove_the_same_under_every_schedule() {
        for kind in PRODUCERS {
            for tail in [0..0, last_three_eighths(12, 0)] {
                for (depth, room) in [(1, false), (2, true)] {
                    let t = Table::new(kind, 4, 12, tail.clone(), 12);
                    let is = insts(12, 12, TWO);
                    check(&format!("produce_bound w=4 m=12 depth {depth} tail {tail:?} {kind:?}"), Some(room), &fresh, &|bufs, tr| {
                        ProductBatch::produce_bound(4, 12, is.clone(), 0, bufs, |p, r| t.fill(p, r), tr, 0, tail.clone(), depth).unwrap()
                    });
                }
            }
            let tail = 77..128;
            let t = Table::new(kind, 2, 7, tail.clone(), 7);
            let is = insts(7, 7, ONE_PRODUCT);
            check(&format!("produce_bound w=2 m=7 depth 2 tail {tail:?} {kind:?}"), Some(true), &fresh, &|bufs, tr| {
                ProductBatch::produce_bound(2, 7, is.clone(), 0, bufs, |p, r| t.fill(p, r), tr, 0, tail.clone(), 2).unwrap()
            });
            for (m, tail, room) in [(11, 0..0, false), (11, last_three_eighths(11, 0), false), (10, last_three_eighths(10, 5), true)] {
                let t = Table::new(kind, 12, m, tail.clone(), m as u64);
                let is = insts(m as u64, 1 + m, THREE);
                check(&format!("produce_bound_after w=12 m={m} depth 2 tail {tail:?} {kind:?}"), Some(room), &fresh, &|bufs, tr| {
                    let rs = tr.challenges(2);
                    (ProductBatch::produce_bound_after(12, m, is.clone(), 1, bufs, |p, r| t.fill(p, r), &rs, tail.clone()), rs)
                });
            }
        }
    }

    /// The component producers, as DL calls them (w = 10, two instances, four components, m = 11): `produce_with`
    /// (320 KiB, no room) and `produce_with_bound` at depths 1 (160 KiB) and 3 (40 KiB, room), with and without a
    /// tail.
    #[test]
    fn component_producers_prove_the_same_under_every_schedule() {
        let r0 = TestRng(3).k();
        let finish = |q: &[K]| (q[0] + r0 * q[1], q[2] + r0 * q[3]);
        for kind in PRODUCERS {
            let t = Table::new(kind, 10, 11, 0..0, 11);
            let is = insts(11, 1 + 11, COMPONENTS);
            check(&format!("produce_with w=10 m=11 {kind:?}"), Some(false), &fresh, &|bufs, _| {
                (ProductBatch::produce_with(10, 11, is.clone(), 1, bufs, 4, components(&t, &is, r0), finish), Vec::new())
            });
            for tail in [0..0, last_three_eighths(11, 1)] {
                let t = Table::new(kind, 10, 11, tail.clone(), 11);
                for (depth, room) in [(1, false), (3, true)] {
                    check(&format!("produce_with_bound w=10 m=11 depth {depth} tail {tail:?} {kind:?}"), Some(room), &fresh, &|bufs, tr| {
                        let rows = |p: usize, r: &mut [u128]| t.fill(p, r);
                        ProductBatch::produce_with_bound(10, 11, is.clone(), 1, bufs, 4, components(&t, &is, r0), finish, rows, tr, 0, tail.clone(), depth).unwrap()
                    });
                }
            }
        }
    }

    /// `prove_produced` (w = 2, m = 13): in tests `STREAM_BYTES` is 1 KiB, so on `cfg(zmm)` the streamed branches of
    /// the first, deep and fold passes run.
    #[test]
    fn prove_produced_proves_the_same_under_every_schedule() {
        for kind in PRODUCERS {
            let t = Table::new(kind, 2, 13, 0..0, 13);
            let is = insts(13, 13, ONE_PRODUCT);
            check(&format!("prove_produced w=2 m=13 {kind:?}"), None, &fresh, &|bufs, tr| {
                ProductBatch::prove_produced(2, 13, is.clone(), 0, bufs, |p, r| t.fill(p, r), tr, 0).unwrap()
            });
        }
    }

    /// Tables of one and two positions (no room) through `produce`, on the buffers of a larger batch (stale contents,
    /// a longer Vec).
    #[test]
    fn one_and_two_position_tables_on_recycled_buffers() {
        let larger = || {
            let t = Table::new(Rows::Stored, 2, 9, 0..0, 9);
            let mut b = ProductBatch::produce(2, 9, insts(9, 9, ONE_PRODUCT), 0, fresh(), |p, r| t.fill(p, r), 0..0);
            b.prove_rounds(&mut jt::prover(b"product-batch/larger"), 0).unwrap();
            b.into_buffers()
        };
        for kind in PRODUCERS {
            for m in [0, 1] {
                let t = Table::new(kind, 2, m, 0..0, m as u64 + 1);
                let is = insts(m as u64 + 1, m, ONE_PRODUCT);
                check(&format!("produce w=2 m={m} {kind:?}"), Some(false), &larger, &|bufs, _| {
                    (ProductBatch::produce(2, m, is.clone(), 0, bufs, |p, r| t.fill(p, r), 0..0), Vec::new())
                });
            }
        }
    }

    /// Tables whose passes are estimated above the serial cost, so that the cost-aware schedule splits them
    /// (`assert_splits`; the fixed one splits passes of 8192 pairs or more), on both producers:
    /// - `produce` w = 2, one product, m = 16 (2 MiB), dense and with a tail: the first pass, the first fold (in place,
    ///   by waves) and, dense, the second fold (alternating);
    /// - `produce` w = 2, sixteen instances, m = 11 (64 KiB with room): the first pass and the first fold, out of place
    ///   into the room;
    /// - `produce_bound` w = 2, one product, m = 16, depth 2: the first pass, the streamed round and the deep store;
    /// - `produce_with_bound` w = 10 (DL's components), m = 14, depth 1: the first pass, the deep store and the first
    ///   fold (in place, a width of 2 mod 4);
    /// - `produce_bound_after` w = 12, three instances, m = 15, depth 2: the deep store and the first fold (in place).
    ///
    /// The stored tables are above 1 KiB, so on `cfg(zmm)` these passes write through the streamed branches.
    #[test]
    fn split_passes_prove_the_same_under_every_schedule() {
        let r0 = TestRng(3).k();
        let finish = |q: &[K]| (q[0] + r0 * q[1], q[2] + r0 * q[3]);
        let one = insts(16, 16, ONE_PRODUCT);
        assert_splits("produce w=2 m=16", 2, &one, &[(1 << 15, 1 << 15, 2)], &[(1 << 14, 1 << 14), (1 << 13, 1 << 13)]);
        // With the last 3/8 as a tail, 5/8 of the first pass's and the first fold's pairs are active.
        assert_splits("produce w=2 m=16 tail", 2, &one, &[(1 << 15, 5 << 12, 2)], &[(1 << 14, 5 << 11)]);
        let sixteen = insts(11, 11, SIXTEEN);
        assert_splits("produce w=2 m=11 sixteen instances", 2, &sixteen, &[(1 << 10, 1 << 10, 2)], &[(1 << 9, 1 << 9)]);
        assert_splits("produce_bound w=2 m=16 depth 2", 2, &one, &[(1 << 15, 1 << 15, 2), (1 << 14, 1 << 14, 4), (1 << 13, 1 << 13, 8)], &[]);
        let comps = insts(14, 1 + 14, COMPONENTS);
        assert_splits("produce_with_bound w=10 m=14 depth 1", 10, &comps, &[(1 << 13, 1 << 13, 2), (1 << 12, 1 << 12, 4)], &[(1 << 11, 1 << 11)]);
        let three = insts(15, 1 + 15, THREE);
        assert_splits("produce_bound_after w=12 m=15 depth 2", 12, &three, &[(1 << 12, 1 << 12, 8)], &[(1 << 11, 1 << 11)]);
        for kind in PRODUCERS {
            for tail in [0..0, last_three_eighths(16, 0)] {
                let t = Table::new(kind, 2, 16, tail.clone(), 16);
                check(&format!("produce w=2 m=16 tail {tail:?} {kind:?}"), Some(false), &fresh, &|bufs, _| {
                    (ProductBatch::produce(2, 16, one.clone(), 0, bufs, |p, r| t.fill(p, r), tail.clone()), Vec::new())
                });
            }
            let t = Table::new(kind, 2, 11, 0..0, 11);
            check(&format!("produce w=2 m=11 sixteen instances {kind:?}"), Some(true), &fresh, &|bufs, _| {
                (ProductBatch::produce(2, 11, sixteen.clone(), 0, bufs, |p, r| t.fill(p, r), 0..0), Vec::new())
            });
            let t = Table::new(kind, 2, 16, 0..0, 16);
            check(&format!("produce_bound w=2 m=16 depth 2 {kind:?}"), Some(false), &fresh, &|bufs, tr| {
                ProductBatch::produce_bound(2, 16, one.clone(), 0, bufs, |p, r| t.fill(p, r), tr, 0, 0..0, 2).unwrap()
            });
            let t = Table::new(kind, 10, 14, 0..0, 14);
            check(&format!("produce_with_bound w=10 m=14 depth 1 {kind:?}"), Some(false), &fresh, &|bufs, tr| {
                let rows = |p: usize, r: &mut [u128]| t.fill(p, r);
                ProductBatch::produce_with_bound(10, 14, comps.clone(), 1, bufs, 4, components(&t, &comps, r0), finish, rows, tr, 0, 0..0, 1).unwrap()
            });
            let t = Table::new(kind, 12, 15, 0..0, 15);
            check(&format!("produce_bound_after w=12 m=15 depth 2 {kind:?}"), Some(false), &fresh, &|bufs, tr| {
                let rs = tr.challenges(2);
                (ProductBatch::produce_bound_after(12, 15, three.clone(), 1, bufs, |p, r| t.fill(p, r), &rs, 0..0), rs)
            });
        }
    }

    /// `start(tail)` with the tail `0..2^m` (every position) proves the same as with none, in every arm of `check`.
    fn check_all_tail(name: &str, m: usize, room: bool, start: &TailStart) {
        let [dense, tail] = [0..0, 0..1 << m].map(|tail| check(&format!("{name} tail {tail:?}"), Some(room), &fresh, &|bufs, tr| start(tail.clone(), bufs, tr)));
        assert_eq!(tail, dense, "{name}: all tail");
    }

    /// Tables whose positions are all tail, so that every pass skips every block and nothing is stored before
    /// `finals`, prove as their dense tables (the same constant row everywhere, without a tail): the same messages,
    /// challenges and final values in every arm, from poisoned (test mode) and recycled buffers. `produce` w = 4, m = 9
    /// (room) and w = 2, m = 12 (no room: the waves fold), `produce_bound` w = 4, m = 12, depth 2 (room),
    /// `produce_with_bound` w = 10, m = 11, depth 3 (room) and `produce_bound_after` w = 12, m = 10, depth 2 (room).
    #[test]
    fn all_tail_tables_prove_as_their_dense_tables() {
        let r0 = TestRng(3).k();
        let finish = |q: &[K]| (q[0] + r0 * q[1], q[2] + r0 * q[3]);
        for kind in PRODUCERS {
            for (w, m, terms, room) in [(4, 9, TWO, true), (2, 12, ONE_PRODUCT, false)] {
                let t = Table::new(kind, w, m, 0..1 << m, m as u64);
                let is = insts(m as u64, m, terms);
                check_all_tail(&format!("produce w={w} m={m} {kind:?}"), m, room, &|tail, bufs, _| {
                    (ProductBatch::produce(w, m, is.clone(), 0, bufs, |p, r| t.fill(p, r), tail), Vec::new())
                });
            }
            let t = Table::new(kind, 4, 12, 0..1 << 12, 12);
            let is = insts(12, 12, TWO);
            check_all_tail(&format!("produce_bound w=4 m=12 depth 2 {kind:?}"), 12, true, &|tail, bufs, tr| {
                ProductBatch::produce_bound(4, 12, is.clone(), 0, bufs, |p, r| t.fill(p, r), tr, 0, tail, 2).unwrap()
            });
            let t = Table::new(kind, 10, 11, 0..1 << 11, 11);
            let is = insts(11, 1 + 11, COMPONENTS);
            check_all_tail(&format!("produce_with_bound w=10 m=11 depth 3 {kind:?}"), 11, true, &|tail, bufs, tr| {
                let rows = |p: usize, r: &mut [u128]| t.fill(p, r);
                ProductBatch::produce_with_bound(10, 11, is.clone(), 1, bufs, 4, components(&t, &is, r0), finish, rows, tr, 0, tail, 3).unwrap()
            });
            let t = Table::new(kind, 12, 10, 0..1 << 10, 10);
            let is = insts(10, 1 + 10, THREE);
            check_all_tail(&format!("produce_bound_after w=12 m=10 depth 2 {kind:?}"), 10, true, &|tail, bufs, tr| {
                let rs = tr.challenges(2);
                (ProductBatch::produce_bound_after(12, 10, is.clone(), 1, bufs, |p, r| t.fill(p, r), &rs, tail), rs)
            });
        }
    }

    #[test]
    fn passes_estimated_under_the_serial_cost_are_one_task() {
        let insts = insts(5, 17, ONE_PRODUCT);
        let pairs = 1 << 16;
        // A padded table: all but its first block of 2^8 pairs is skipped tail.
        let vals = [zero(); 2];
        let tail = PassTail { pairs: 1 << 8..pairs, vals: &vals };
        let active = active_pairs(pairs, Some(&tail));
        assert_eq!(active, 1 << 8);
        assert_eq!(active_pairs(pairs, None), pairs);
        assert_eq!(fill_task_pairs(pairs, active, 2, 2, &insts), pairs);
        assert_eq!(fold_task_pairs(pairs, active, 2, &insts, true), pairs);
        assert_eq!(fold_task_pairs(pairs, active, 2, &insts, false), pairs);
        // The same table without the tail is split.
        assert!(fill_task_pairs(pairs, pairs, 2, 2, &insts) < pairs);
        assert!(fold_task_pairs(pairs, pairs, 2, &insts, true) < pairs);
        // Deep fills estimate per filled position: 8 positions per pair cross the serial cost at fewer pairs.
        let few = SERIAL_NS / (2 * pair_cost(2, &insts, true));
        assert_eq!(fill_task_pairs(pairs, few, 2, 2, &insts), pairs);
        assert!(fill_task_pairs(pairs, few, 8, 2, &insts) < pairs);
    }
}
