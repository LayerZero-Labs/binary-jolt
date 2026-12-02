//! Batched product sumchecks sharing interleaved witness tables.

use super::passes::{eq_pass, eq_pass_tail, eq_pass_waves_tail, pass_blocks, PassTail};
use super::prof;
use super::rows::{fold_chain, fold_rows, fold_rows_in_place, streamed, streams, with_scratch};
use crate::eq::Hole;
use crate::protocol::{prove_round, zero, ProverTr, K};
use crate::simd::{Wide, V};

/// A pointer shared by the tasks of an in-place fold (see `ProductBatch::messages`).
#[derive(Clone, Copy)]
struct SharedRows(*mut u128);
// SAFETY: only used by `eq_pass_waves` fills, whose blocks touch disjoint or already-read rows.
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

/// Every instance's (q(0), q_inf) contributions of every pair of `rows` (pair k: positions 2k and
/// 2k + 1, `width` values each): out[(k ni + i) 2 ..][..2] for instance i of ni.
#[inline(always)]
fn pair_values(insts: &[ProductInst], rows: &[u128], width: usize, out: &mut [K]) {
    let ni = insts.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let done = pair_values_x4(insts, rows, width, out);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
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
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
fn pair_values_x4(insts: &[ProductInst], rows: &[u128], width: usize, out: &mut [K]) -> usize {
    use crate::simd::{Wide4, V4};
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

/// With BINARY_JOLT_TWIST_TRACE set: one line per batch (shape and table size), for profiling.
fn batch_trace(kind: &str, width: usize, m: usize, insts: &[ProductInst]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_TWIST_TRACE").is_some()) {
        let prods: usize = insts.iter().map(|i| i.prods.len()).sum();
        let lin: usize = insts.iter().map(|i| i.lin.len()).sum();
        eprintln!("[batch] {kind} width={width} m={m} insts={} prods={prods} lin={lin} mib={}", insts.len(), (width << m) * 16 >> 20);
    }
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

/// Resize a raw table without serial writes, taking storage from the table pool when it grows
/// (every caller writes the entries it reads).
fn set_len(v: &mut Vec<u128>, n: usize) {
    crate::pool::fit(v, n);
}

/// Batched Gruen rounds over interleaved tables (position-major, `width` values per position), low
/// variable first. Each round is one pass that folds the previous challenge into the tables and
/// computes every instance's message.
///
/// One buffer holds the tables: the first fold runs in place, and later folds alternate between
/// its low part and the part right after the current tables, so the batch never holds more than
/// its produced tables.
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
    /// Padding-aware batches (`produce_bound_live`, `produce_with_bound_live`): the positions
    /// `hole` of the current tables are the constant row `tail` (`width` raw values) and are not
    /// stored; a pass stores the tail where it reads ([`ProductBatch::shrink_hole`]); a fold of two
    /// tail positions is the tail again, and a pass adds the skipped pairs' messages times their eq
    /// mass. Without a tail (`tail` empty) the hole is empty.
    hole: Hole,
    tail: Vec<u128>,
}

impl ProductBatch {
    /// Degree-2 rounds (every instance linear in the tables).
    pub fn with_degree(mut self, degree: usize) -> Self {
        assert!(degree == 3 || (degree == 2 && self.insts.iter().all(|i| i.prods.is_empty())));
        self.degree = degree;
        self
    }

    /// Tables of 2^m positions produced by `fill(p0, rows)` (rows for positions p0 .. p0 +
    /// rows.len() / width), with the first round's messages computed in the same pass. The first
    /// `round` coordinates of every tau are already bound; `bufs` are recycled table buffers.
    pub fn produce<F>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        Self::produce_live(width, m, insts, round, bufs, fill, 0..0)
    }

    /// [`ProductBatch::produce`], padding-aware: the positions `tail` are one constant row, which
    /// `fill` gives there; only the blocks of pairs holding another position are filled and
    /// stored, and the skipped pairs add their messages times their eq mass (as
    /// [`ProductBatch::produce_bound_live`], with the tables stored at full size).
    pub fn produce_live<F>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tail: std::ops::Range<usize>) -> Self
    where
        F: Fn(usize, &mut [u128]) + Sync,
    {
        assert!(insts.iter().all(|i| i.tau.len() == round + m), "produce: tau length");
        batch_trace("produce", width, m, &insts);
        let (mut vals, spare) = bufs;
        set_len(&mut vals, width << m);
        let row = if m == 0 { Vec::new() } else { tail_row(width, &tail, &fill) };
        let mut b = ProductBatch { width, vals, cur: 0, len: width << m, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        if m == 0 {
            fill(0, &mut b.vals);
            return b;
        }
        let tv = b.tail_values();
        let pt = (!b.tail.is_empty()).then(|| PassTail { pairs: tail_pairs(&tail, 2), vals: &tv });
        let rests: Vec<&[K]> = b.insts.iter().map(|i| &i.tau[round + 1..]).collect();
        let (q, skip) = if streams(width << m) {
            let (tab, insts, ni) = (SharedRows(b.vals.as_mut_ptr()), &b.insts, b.insts.len());
            eq_pass_tail(&rests, 2, 1 << (m - 1), &mut [], 0, pt, |j0, _, out| {
                let tab = tab;
                let len = 2 * width * (out.len() / (2 * ni));
                // SAFETY: the pairs of this call own positions 2 j0 .. of the table, which holds
                // 2^m positions.
                unsafe {
                    streamed(tab.0.add(2 * j0 * width), len, |rows| {
                        let t0 = prof::t();
                        fill(2 * j0, rows);
                        prof::add(&prof::FILL, t0);
                        let t0 = prof::t();
                        pair_values(insts, rows, width, out);
                        prof::add(&prof::PAIR, t0);
                    })
                }
            })
        } else {
            let insts = &b.insts;
            eq_pass_tail(&rests, 2, 1 << (m - 1), &mut b.vals, 2 * width, pt, |j0, dst, out| {
                fill(2 * j0, dst);
                pair_values(insts, dst, width, out);
            })
        };
        b.hole = Hole::new(2 * skip.start..2 * skip.end);
        b.msg = Some(q.chunks_exact(2).map(|x| (x[0], x[1])).collect());
        b
    }

    /// `produce` without storing the tables at 2^m positions (m >= 2): the first round's messages
    /// come from `fill`, the round goes on the transcript (as `prove_rounds` sends it), and a
    /// second `fill` pass stores the tables already bound to its challenge (2^(m-1) positions)
    /// with the second round's messages. Fills twice but writes the tables once at half size and
    /// never reads them at full size: the cheaper trade where memory bandwidth bounds the passes
    /// and `fill` is lookups. Returns the batch (first round done) and the first challenge.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound<F, P>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tr: &mut P, grind: u32) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_bound_live(width, m, insts, round, bufs, fill, tr, grind, 0..0)
    }

    /// [`ProductBatch::produce_bound`], padding-aware: the positions `tail` are one constant row (a
    /// trace's halted padding), which `fill` gives there. Only the blocks of pairs holding another
    /// position are filled and stored; the skipped pairs add their messages times their eq mass.
    /// Same messages and challenges as the dense batch.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_live<F, P>(width: usize, m: usize, insts: Vec<ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tr: &mut P, grind: u32, tail: std::ops::Range<usize>) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_bound_deep_live(width, m, insts, round, bufs, fill, tr, grind, tail, 1).map(|(b, rs)| (b, rs[0]))
    }

    /// [`ProductBatch::produce_bound_live`] with the tables stored after `depth` bound challenges (1 <= depth < m), at
    /// 2^(m - depth) positions: a 2^(depth - 1)-th of the memory, for `depth - 1` more `fill` passes. Round 1 as there;
    /// then each further round before the store takes its messages from `fill`'s rows folded on the fly by the
    /// challenges so far ([`ProductBatch::stream_pass`], nothing stored); the last pass stores the tables bound to every
    /// challenge with the next round's messages ([`ProductBatch::deep_bound_pass`]). Every message is the one the
    /// stored tables would give (field arithmetic is exact), so the proof bytes do not depend on `depth`. Returns the
    /// batch and the `depth` challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_bound_deep_live<F, P>(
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
        assert!(m >= 2 && insts.iter().all(|i| i.tau.len() == round + m), "produce_bound: tau length");
        assert!((1..m).contains(&depth), "produce_bound: depth {depth} with {m} variables");
        batch_trace("produce_bound", width, m, &insts);
        let (mut vals, spare) = bufs;
        let half = width << (m - depth);
        set_len(&mut vals, half);
        let row = tail_row(width, &tail, &fill);
        let mut b = ProductBatch { width, vals, cur: 0, len: half, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        let ni = b.insts.len();
        let tv = b.tail_values();
        // Round 1 from filled scratch rows.
        let (q, _) = {
            let (rests, insts): (Vec<&[K]>, _) = (b.insts.iter().map(|i| &i.tau[round + 1..]).collect(), &b.insts);
            eq_pass_tail(&rests, 2, 1 << (m - 1), &mut [], 0, b.pass_tail(tail_pairs(&tail, 2), &tv), |j0, _, out| {
                with_scratch(2 * width * (out.len() / (2 * ni)), |rows| {
                    let t0 = prof::t();
                    fill(2 * j0, rows);
                    prof::add(&prof::FILL, t0);
                    let t0 = prof::t();
                    pair_values(insts, rows, width, out);
                    prof::add(&prof::PAIR, t0);
                })
            })
        };
        b.msg = Some(q.chunks_exact(2).map(|x| (x[0], x[1])).collect());
        let rs = b.deep_rounds(m, depth, &fill, &tail, tr, grind)?;
        Ok((b, rs))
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
            let polys = self.round_polys()?;
            let r = prove_round(tr, &self.combine(&polys), grind);
            self.bind(&polys, r);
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
            let (mut b, r) = Self::produce_bound(width, m, insts, round, bufs, fill, tr, grind)?;
            let mut rs = vec![r];
            rs.extend(b.prove_rounds(tr, grind)?);
            return Ok((b, rs));
        }
        let mut b = Self::produce(width, m, insts, round, bufs, fill);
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
        let (mut vals, spare) = bufs;
        set_len(&mut vals, width << m);
        let mut b = ProductBatch { width, vals, cur: 0, len: width << m, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: Vec::new() };
        let rests: Vec<&[K]> = b.insts.iter().map(|i| &i.tau[round + 1..]).collect();
        let q = if streams(width << m) {
            let (tab, ni) = (SharedRows(b.vals.as_mut_ptr()), b.insts.len());
            eq_pass(&rests, comps, 1 << (m - 1), &mut [], 0, |j0, _, out| {
                let tab = tab;
                let len = 2 * width * (out.len() / (comps * ni));
                // SAFETY: as in `produce`.
                unsafe {
                    streamed(tab.0.add(2 * j0 * width), len, |rows| {
                        let t0 = prof::t();
                        fill(2 * j0, rows, out);
                        prof::add(&prof::FILL, t0);
                    })
                }
            })
        } else {
            eq_pass(&rests, comps, 1 << (m - 1), &mut b.vals, 2 * width, |j0, dst, out| fill(2 * j0, dst, out))
        };
        b.msg = Some(q.chunks_exact(comps).map(finish).collect());
        b
    }

    /// `produce_with` without storing the tables at 2^m positions (m >= 2), as `produce_bound` is
    /// `produce`'s: the first round's messages come from `fill` into scratch rows (with the
    /// caller's components and `finish`), the round goes on the transcript, and a second pass of
    /// `rows` (the same rows, without the components) stores the tables bound to its challenge
    /// at 2^(m-1) positions with the second round's messages. The tables take half the memory of
    /// `produce_with`'s. Returns the batch (first round done) and the first challenge.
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
    ) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
        R: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_with_bound_live(width, m, insts, round, bufs, comps, fill, finish, rows, tr, grind, 0..0)
    }

    /// [`ProductBatch::produce_with_bound`], padding-aware as [`ProductBatch::produce_bound_live`]
    /// (the tail's components from `fill` at a pair of tail positions).
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with_bound_live<F, G, R, P>(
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
    ) -> crate::protocol::Result<(Self, K)>
    where
        F: Fn(usize, &mut [u128], &mut [K]) + Sync,
        G: Fn(&[K]) -> (K, K),
        R: Fn(usize, &mut [u128]) + Sync,
        P: ProverTr + ?Sized,
    {
        Self::produce_with_bound_deep_live(width, m, insts, round, bufs, comps, fill, finish, rows, tr, grind, tail, 1).map(|(b, rs)| (b, rs[0]))
    }

    /// [`ProductBatch::produce_with_bound_live`] with the tables stored after `depth` bound challenges, as
    /// [`ProductBatch::produce_bound_deep_live`] is [`ProductBatch::produce_bound_live`]'s: round 1 from `fill`'s
    /// components, `depth - 1` streamed rounds from `rows`, the store at 2^(m - depth) positions. Same proof bytes for
    /// every depth. Returns the batch and the `depth` challenges.
    #[allow(clippy::too_many_arguments)]
    pub fn produce_with_bound_deep_live<F, G, R, P>(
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
        let (mut vals, spare) = bufs;
        let half = width << (m - depth);
        set_len(&mut vals, half);
        let row = tail_row(width, &tail, &rows);
        let mut b = ProductBatch { width, vals, cur: 0, len: half, spare, insts, round, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
        let ni = b.insts.len();
        // The tail pair's components (both positions the tail row).
        let tc: Vec<K> = if b.tail.is_empty() {
            Vec::new()
        } else {
            let (mut scratch, mut out) = (vec![0u128; 2 * width], vec![zero(); comps * ni]);
            fill(tail.start.next_multiple_of(2), &mut scratch, &mut out);
            out
        };
        // Round 1 from filled scratch rows.
        let (q, _) = {
            let rests: Vec<&[K]> = b.insts.iter().map(|i| &i.tau[round + 1..]).collect();
            eq_pass_tail(&rests, comps, 1 << (m - 1), &mut [], 0, b.pass_tail(tail_pairs(&tail, 2), &tc), |j0, _, out| {
                with_scratch(2 * width * (out.len() / (comps * ni)), |scratch| {
                    let t0 = prof::t();
                    fill(2 * j0, scratch, out);
                    prof::add(&prof::FILL, t0);
                })
            })
        };
        b.msg = Some(q.chunks_exact(comps).map(finish).collect());
        let rs = b.deep_rounds(m, depth, &rows, &tail, tr, grind)?;
        Ok((b, rs))
    }

    /// The tables of a bound producer stored after challenges drawn elsewhere: the first `round` coordinates of every
    /// tau are bound in `fill`'s rows, and `rs` (1 <= j < m) more were drawn by the caller, whose rounds (from a
    /// small-value grid, for example) left every instance's claim and eq prefix at `insts`. One storing pass
    /// ([`ProductBatch::deep_bound_pass`]) writes the tables at 2^(m - j) positions bound to `rs`, with the next round's
    /// messages: the batch is where [`ProductBatch::produce_bound_deep_live`] at depth j would be after its rounds.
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
        let (mut vals, spare) = bufs;
        let len = width << (m - depth);
        set_len(&mut vals, len);
        let row = tail_row(width, &tail, &fill);
        let mut b = ProductBatch { width, vals, cur: 0, len, spare, insts, round: round + depth, msg: None, pending: None, degree: 3, hole: Hole::default(), tail: row };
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

    /// The storing pass of the bound producers (`produce_bound*`, `produce_with_bound*`), after `rs` (j >= 1) bound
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
        let insts = &self.insts;
        let (q, read) = if streams(half) {
            let tab = SharedRows(self.vals.as_mut_ptr());
            eq_pass_tail(&rests, 2, 1 << (m - 1 - rs.len()), &mut [], 0, tail, |j0, _, out| {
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
                        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                        {
                            crate::simd::stream_copy(tab.0.add(2 * j0 * width), bound.as_ptr(), bound.len());
                            crate::simd::stream_fence();
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                        std::ptr::copy_nonoverlapping(bound.as_ptr(), tab.0.add(2 * j0 * width), bound.len());
                    }
                })
            })
        } else {
            eq_pass_tail(&rests, 2, 1 << (m - 1 - rs.len()), &mut self.vals[..half], 2 * width, tail, |j0, d, out| {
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
        q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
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
        let insts = &self.insts;
        let (q, _) = eq_pass_tail(&rests, 2, 1 << (m - 1 - rs.len()), &mut [], 0, tail, |j0, _, out| {
            let cnt = out.len() / (2 * ni);
            let filled_len = per * cnt * width;
            with_scratch(filled_len + filled_len / 2 + 2 * cnt * width, |s| {
                let (filled, rest) = s.split_at_mut(filled_len);
                let (tmp, bound) = rest.split_at_mut(filled_len / 2);
                let t0 = prof::t();
                fill(per * j0, filled);
                prof::add(&prof::FILL, t0);
                fold_chain(filled, tmp, bound, width, rs);
                pair_values(insts, bound, width, out);
            })
        });
        q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
    }

    /// Remaining variables (log2 of the table positions after folding the pending challenge).
    pub fn vars(&self) -> usize {
        let p = (self.len / self.width).trailing_zeros() as usize;
        p - self.pending.is_some() as usize
    }

    /// Per instance (q(0), q_inf) of the current round.
    fn messages(&mut self) -> Vec<(K, K)> {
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
                let q = if streams(w << m) {
                    let tab = SharedRows(dst.as_mut_ptr());
                    eq_pass_tail(&rests, 2, pairs, &mut [], 0, tail, |j0, _, out| {
                        let tab = tab;
                        // SAFETY: the pairs of this call own positions 2 j0 .. of the table.
                        unsafe {
                            streamed(tab.0.add(2 * j0 * w), 2 * w * (out.len() / (2 * ni)), |d| {
                                let t0 = prof::t();
                                fold_rows(src, d, 2 * j0, w, r);
                                prof::add(&prof::FOLD, t0);
                                let t0 = prof::t();
                                pair_values(insts, d, w, out);
                                prof::add(&prof::PAIR, t0);
                            })
                        }
                    })
                } else {
                    eq_pass_tail(&rests, 2, pairs, dst, 2 * w, tail, |j0, d, out| {
                        let t0 = prof::t();
                        fold_rows(src, d, 2 * j0, w, r);
                        prof::add(&prof::FOLD, t0);
                        let t0 = prof::t();
                        pair_values(insts, d, w, out);
                        prof::add(&prof::PAIR, t0);
                    })
                };
                (self.cur, self.len) = (dst_at, w << m);
                (q.0, Some(q.1))
            }
            Some(r) => {
                // The tables fill the buffer (the first fold): fold in place. The pairs j0 ..
                // j0 + cnt of a fill write positions 2 j0 .. 2 (j0 + cnt) from positions 4 j0 ..
                // 4 (j0 + cnt), so the block of pairs h writes where block h/2 read, and
                // `eq_pass_waves` runs block h after block h/2; within a fill the positions go
                // up, behind the reads.
                assert!(self.cur == 0 && self.len == 2 * (w << m));
                let base = SharedRows(self.vals.as_mut_ptr());
                let stream = streams(self.len);
                let q = eq_pass_waves_tail(&rests, 2, pairs, tail, |j0, out| {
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
                                let t0 = prof::t();
                                fold_rows(src, d, 0, w, r);
                                prof::add(&prof::FOLD, t0);
                                let t0 = prof::t();
                                pair_values(insts, d, w, out);
                                prof::add(&prof::PAIR, t0);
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
                let (q, _) = eq_pass_tail(&rests, 2, pairs, &mut [], 0, tail, |j0, _, out| {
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
        q.chunks_exact(2).map(|x| (x[0], x[1])).collect()
    }

    /// Every instance's round polynomial s_i(X) = pi_i eq(tau_i, X) q_i(X) (degree 3).
    pub fn round_polys(&mut self) -> crate::protocol::Result<Vec<Vec<K>>> {
        let msgs = self.messages();
        self.insts
            .iter()
            .zip(msgs)
            .map(|(inst, (q0, qi))| {
                let hi: &[K] = if self.degree == 3 { &[qi] } else { &[] };
                crate::protocol::gruen_coeffs(inst.claim, inst.pi, inst.tau[self.round], q0, hi)
            })
            .collect()
    }

    /// sum_i coef_i s_i.
    pub fn combine(&self, polys: &[Vec<K>]) -> Vec<K> {
        let mut total = vec![zero(); self.degree + 1];
        for (inst, s) in self.insts.iter().zip(polys) {
            for (t, &c) in total.iter_mut().zip(s) {
                *t += inst.coef * c;
            }
        }
        total
    }

    /// Bind the current variable to `ch` (the fold happens in the next pass).
    pub fn bind(&mut self, polys: &[Vec<K>], ch: K) {
        for (inst, s) in self.insts.iter_mut().zip(polys) {
            inst.claim = crate::protocol::poly_eval(s, ch);
            inst.pi *= crate::protocol::eq1(inst.tau[self.round], ch);
        }
        self.round += 1;
        self.pending = Some(ch);
    }

    /// Prove every remaining round on the transcript (batched messages), returning the challenges.
    pub fn prove_rounds<P: ProverTr + ?Sized>(&mut self, tr: &mut P, grind: u32) -> crate::protocol::Result<Vec<K>> {
        prof::dump("produce");
        let mut out = Vec::new();
        while self.vars() > 0 {
            let polys = self.round_polys()?;
            let ch = prove_round(tr, &self.combine(&polys), grind);
            self.bind(&polys, ch);
            out.push(ch);
        }
        prof::dump("rounds");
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
        crate::pool::give(std::mem::take(&mut self.vals));
        crate::pool::give(std::mem::take(&mut self.spare));
    }
}
