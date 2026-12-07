//! Scatter, dense rounds and cycle-variable folding shared by the three routers.
use super::*;

pub(super) fn log2_len(t: usize) -> usize {
    assert!(t.is_power_of_two() && t >= 2, "2^n cycles");
    t.trailing_zeros() as usize
}

/// The rows' constant tail: the longest run of rows equal to the last one, ending there (a trace's
/// halted padding). Found from the end, in parallel blocks, so the work follows the tail. The
/// padding-aware passes skip the split-eq blocks inside it and weigh its one row by their eq mass,
/// which gives the dense passes' field elements for any rows (only this data property is used).
pub(super) fn rows_tail<R: Copy + PartialEq + Send + Sync, T: Rows<R> + ?Sized>(rows: &T) -> std::ops::Range<usize> {
    let n = rows.len();
    if crate::zkvm::witness::dense_passes() {
        return n..n;
    }
    if n == 0 {
        return 0..0;
    }
    let last = rows.get(n - 1);
    crate::subprotocols::sumcheck::tail::run_start(n, |i| rows.get(i) == last)..n
}

/// The pairs (2j, 2j + 1), or groups of `per` consecutive entries, that lie in `tail`.
fn tail_groups(tail: &std::ops::Range<usize>, per: usize) -> std::ops::Range<usize> {
    let (a, b) = (tail.start.div_ceil(per), tail.end / per);
    a..b.max(a)
}

/// (q0, q2..qM) of one pair of equal entries `a` (the tail's): the product's constant term only.
fn tail_coeffs<const N: usize, const M: usize>(a: &[K; N], coeffs: &(impl Fn(&[V; N], &[V; N]) -> [V; M] + Sync)) -> [K; M] {
    let av = a.map(V::of);
    coeffs(&av, &[V::zero(); N]).map(V::get)
}
/// One bucket per (kind, middle value, source-word half). Allocate its 64 bit
/// weights only when a trace row contributes to that bucket.
pub(super) struct Scatter(Vec<Option<Box<[K; 64]>>>);

impl Scatter {
    fn new(size: usize) -> Self {
        Self((0..size / 64).map(|_| None).collect())
    }

    #[inline]
    pub fn word(&mut self, base: usize, mut bits: u64, weight: K) {
        if bits == 0 {
            return;
        }
        debug_assert_eq!(base % 64, 0);
        let bucket = self.0[base / 64].get_or_insert_with(|| Box::new([zero(); 64]));
        while bits != 0 {
            bucket[bits.trailing_zeros() as usize] += weight;
            bits &= bits - 1;
        }
    }
}

/// W = sum_t eq(p,t) * contribution(t). Each worker scatters into sparse
/// word buckets in source-bit order. Merge only the occupied buckets, then
/// permute their entries once into the small sumcheck's binding order.
pub(super) fn scatter<R>(
    rows: &(impl Rows<R> + ?Sized),
    p: &[K],
    size: usize,
    visit: impl Fn(&R, K, K, &mut Scatter) + Sync,
    binding: impl Fn(usize) -> usize,
    tail: &std::ops::Range<usize>,
) -> Vec<K> {
    let split = p.len() / 2;
    let (e_lo, e_hi) = (eq_table(&p[..split]), eq_table(&p[split..]));
    let lo_len = e_lo.len();
    let hole = crate::subprotocols::sumcheck::tail::hole_blocks(e_hi.len(), lo_len, tail);
    let per = e_hi.len().div_ceil(2 * rayon::current_num_threads()).max(1);
    let parts = e_hi
        .par_chunks(per)
        .enumerate()
        .map(|(c, ehs)| {
            let mut w = Scatter::new(size);
            for (k, &eh) in ehs.iter().enumerate() {
                let hi = c * per + k;
                if hole.contains(&hi) {
                    continue;
                }
                for (j, &el) in e_lo.iter().enumerate() {
                    visit(&rows.get(hi * lo_len + j), el, eh, &mut w);
                }
            }
            w
        })
        .reduce_with(|mut a, b| {
            for (dst, src) in a.0.iter_mut().zip(b.0) {
                if let Some(src) = src {
                    if let Some(dst) = dst {
                        for (x, y) in dst.iter_mut().zip(src.iter()) {
                            *x += *y;
                        }
                    } else {
                        *dst = Some(src);
                    }
                }
            }
            a
        });
    let mut sums = parts.expect("nonempty equality table");
    if !hole.is_empty() {
        visit(&rows.get(tail.start), crate::subprotocols::sumcheck::tail::hole_mass(&e_hi, hole), one(), &mut sums);
    }
    let mut out = vec![zero(); size];
    for (i, bucket) in sums.0.into_iter().enumerate() {
        if let Some(bucket) = bucket {
            for (bit, value) in bucket.iter().copied().enumerate() {
                out[binding(64 * i + bit)] = value;
            }
        }
    }
    out
}

/// The two multilinears in a small-variable sumcheck, kept in binding order.
pub(super) struct DenseProduct(pub Vec<K>, pub Vec<K>);

impl DenseProduct {
    pub fn message(&self) -> [K; 2] {
        let (c0, c2) = crate::subprotocols::sumcheck::plain_msg(&self.0, &self.1);
        [c0, c2]
    }

    pub fn bind(&mut self, r: K) {
        for v in [&mut self.0, &mut self.1] {
            crate::subprotocols::sumcheck::fold_in_place(v, r);
        }
    }

    pub fn finals(&self) -> (K, K) {
        debug_assert_eq!((self.0.len(), self.1.len()), (1, 1));
        (self.0[0], self.1[0])
    }
}

/// Degree-2 rounds of sum_y a(y) b(y), low variable first.
pub(super) fn dense_rounds<P: ProverTr + ?Sized>(tr: &mut P, a: Vec<K>, b: Vec<K>, grind: u32) -> (Vec<K>, K, K) {
    let vars = log2_len(a.len());
    let mut state = DenseProduct(a, b);
    let mut point = Vec::with_capacity(vars);
    for _ in 0..vars {
        let r = crate::protocol::prove_compressed_round(tr, &state.message(), grind);
        state.bind(r);
        point.push(r);
    }
    let (a, b) = state.finals();
    (point, a, b)
}

/// (q0, q2, q3) of prod_{j<3} (a_j + s_j X), in vector registers (sums of two products are
/// reduced once).
#[inline(always)]
pub(super) fn coeffs3(a: &[V; 3], s: &[V; 3]) -> [V; 3] {
    let p0 = mul(a[0], a[1]);
    let p2 = mul(s[0], s[1]);
    let p1 = mul(a[0].add(s[0]), a[1].add(s[1])).add3(p0, p2);
    let mut c2 = Wide::zero();
    c2.madd2(p1, s[2]);
    c2.madd2(p2, a[2]);
    [mul(p0, a[2]), c2.reduced(), mul(p2, s[2])]
}

/// (q0, q2, q3, q4) of prod_{j<4} (a_j + s_j X), in vector registers.
#[inline(always)]
pub(super) fn coeffs4(a: &[V; 5], s: &[V; 5]) -> [V; 4] {
    let (a0, a2) = (mul(a[0], a[1]), mul(s[0], s[1]));
    let a1 = mul(a[0].add(s[0]), a[1].add(s[1])).add3(a0, a2);
    let (b0, b2) = (mul(a[2], a[3]), mul(s[2], s[3]));
    let b1 = mul(a[2].add(s[2]), a[3].add(s[3])).add3(b0, b2);
    // q2 = a0 b2 + a1 b1 + a2 b0 and q3 = (a1 + a2)(b1 + b2) + a1 b1 + a2 b2, each reduced once.
    let (mut q2, mut q3, mut m22) = (Wide::zero(), Wide::zero(), Wide::zero());
    q2.madd2(a0, b2);
    q2.madd2(a1, b1);
    q2.madd2(a2, b0);
    m22.madd2(a2, b2);
    q3.madd2(a1.add(a2), b1.add(b2));
    q3.madd2(a1, b1);
    q3.merge(m22);
    [mul(a0, b0), q2.reduced(), q3.reduced(), m22.reduced()]
}

/// N tables of `len` entries, stored back to back in one buffer (table i at [i len, (i + 1) len)),
/// filled in parallel chunks: `fill(start, chunks)` writes every entry start.. of every table, into
/// storage that is not initialized first. One buffer of N tables is large enough for the table
/// pool, so its pages are reused across stages instead of faulted in again.
#[cfg_attr(zmm, allow(dead_code))]
fn fill_tables<const N: usize>(len: usize, fill: impl Fn(usize, &mut [&mut [MaybeUninit<K>]; N]) + Sync) -> Vec<K> {
    const CHUNK: usize = 1 << 12;
    let mut buf: Vec<K> = crate::runtime::pool::storage(N * len);
    let mut parts: Vec<Vec<&mut [MaybeUninit<K>]>> = (0..len.div_ceil(CHUNK)).map(|_| Vec::with_capacity(N)).collect();
    for table in buf.spare_capacity_mut()[..N * len].chunks_mut(len) {
        for (part, c) in parts.iter_mut().zip(table.chunks_mut(CHUNK)) {
            part.push(c);
        }
    }
    parts.into_par_iter().enumerate().for_each(|(k, part)| {
        let mut chunks: [&mut [MaybeUninit<K>]; N] = part.try_into().expect("one chunk per table");
        fill(k * CHUNK, &mut chunks);
    });
    // SAFETY: `fill` wrote every entry of every chunk, and the chunks cover the N tables.
    unsafe { buf.set_len(N * len) };
    buf
}

/// One cycle round over pairs (2m, 2m+1), m = hi * |e_lo| + lo, of
/// q(X) = sum_m eq(rest, m) f(a(m) + s(m) X), returning (q0, q2..qM). The degree-M expression
/// f is supplied by `coeffs`. A pair may be skipped when its entire expression vanishes.
/// Padding-aware: the blocks of pairs inside `tail` (pairs whose two entries are the tail value
/// `tail_q`'s, given as one pair's unweighted coefficients) are skipped and add `tail_q` times their
/// eq mass.
fn round_coeffs<const N: usize, const M: usize>(
    rest: &[K],
    pair: impl Fn(usize) -> Option<([V; N], [V; N])> + Sync,
    coeffs: &(impl Fn(&[V; N], &[V; N]) -> [V; M] + Sync),
    tail: &std::ops::Range<usize>,
    tail_q: Option<[K; M]>,
) -> [K; M] {
    let (lo_len, hole) = crate::subprotocols::sumcheck::pass_blocks(1 << rest.len(), tail_q.is_some().then_some(tail));
    let split = lo_len.trailing_zeros() as usize;
    let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table(&rest[split..]));
    // The eq-weighted coefficients of a block stay unreduced in registers (one reduction each).
    let mut q = e_hi
        .par_iter()
        .enumerate()
        .filter(|(hi, _)| !hole.contains(hi))
        .fold(
            || [zero(); M],
            |mut out, (hi, &eh)| {
                let mut inner = [Wide::zero(); M];
                for (lo, &el) in e_lo.iter().enumerate() {
                    if let Some((a, s)) = pair(hi * lo_len + lo) {
                        let w = Mul::new(el);
                        for (acc, c) in inner.iter_mut().zip(coeffs(&a, &s)) {
                            acc.madd(&w, c);
                        }
                    }
                }
                for (o, i) in out.iter_mut().zip(inner) {
                    *o += eh * i.get();
                }
                out
            },
        )
        .reduce(|| [zero(); M], |x, y| std::array::from_fn(|i| x[i] + y[i]));
    if let Some(tq) = tail_q.filter(|_| !hole.is_empty()) {
        let mass = crate::subprotocols::sumcheck::tail::hole_mass(&e_hi, hole);
        for (o, c) in q.iter_mut().zip(tq) {
            *o += mass * c;
        }
    }
    q
}

/// dst <- src(r, .): bind the low variable into a buffer of half the length.
#[cfg_attr(zmm, allow(dead_code))]
fn fold_into(src: &[K], dst: &mut [K], r: K) {
    let m = Mul::new(r);
    dst.par_chunks_mut(1 << 12).zip(src.par_chunks(1 << 13)).for_each(|(d, p)| {
        for j in 0..d.len() {
            m.fold_at(p, 2 * j).put(d, j);
        }
    });
}

/// The low cycle variables whose rounds `cycle_rounds` reads from the rows before it stores the
/// tables, already bound to those challenges (2^-ROW_ROUNDS of the cycles each, instead of the half
/// stored after one challenge). A row round is one more pass over the rows (their values are table
/// lookups, summed under the eq weights of the bound challenges). Measured on the M4 at 2^26 cycles
/// (Jolt guests sha2-chain and collatz-range): the process's peak resident memory drops by about
/// 2.8 GB for the frontend alone and by 0.9-2.9 GB end to end, at no measurable prover-time cost.
/// The proof bytes are the same for every count.
const ROW_ROUNDS: usize = 3;

/// The rounds read from the rows (at least 1, at most `n`): [`ROW_ROUNDS`], or
/// MAGNETAR_ROUTER_ROW_ROUNDS=k (a benchmark and test arm, clamped to 1 ..= ROW_ROUNDS, read once;
/// k = 1 stores the tables after one challenge). The proof bytes are the same either way.
fn row_rounds(n: usize) -> usize {
    static ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let k = *ENV.get_or_init(|| std::env::var("MAGNETAR_ROUTER_ROW_ROUNDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(ROW_ROUNDS));
    k.clamp(1, ROW_ROUNDS).min(n)
}

/// Entry `e` of the N tables bound at challenges r_0..r_{j-1} (j <= [`ROW_ROUNDS`], low variable
/// first), given their eq table `ws` (2^j weights): sum_b eq(r, b) vals(row e 2^j + b), each table's
/// sum unreduced in registers (one reduction).
#[inline(always)]
fn rows_bound<R, const N: usize>(rows: &(impl Rows<R> + ?Sized), vals: &impl Fn(&R) -> [K; N], ws: &[Mul], e: usize) -> [V; N] {
    if ws.len() == 1 {
        return vals(&rows.get(e)).map(V::of);
    }
    let base = e * ws.len();
    let mut acc = [Wide::zero(); N];
    for (b, w) in ws.iter().enumerate() {
        for (a, v) in acc.iter_mut().zip(vals(&rows.get(base + b))) {
            a.madd(w, V::of(v));
        }
    }
    acc.map(Wide::reduced)
}

/// The eq table of `point` as multipliers (the weights of [`rows_bound`]).
fn row_weights(point: &[K]) -> Vec<Mul> {
    eq_table(point).into_iter().map(Mul::new).collect()
}

/// Rounds 0..k of `cycle_rounds` (`round` proves one from its (q0, q2..qM) and p_j), each read
/// from the rows: round j's pair m is entries 2m, 2m + 1 of the tables bound at r_0..r_{j-1}
/// ([`rows_bound`]), skipped when f_0 vanishes on all its rows (`live`). The pairs of round j
/// inside `tail` (the rows' constant tail, whose one pair has the unweighted coefficients
/// `tail_q`) add `tail_q` times their eq mass. Returns r_0..r_{k-1}.
#[allow(clippy::too_many_arguments)]
fn rounds_from_rows<R, const N: usize, const M: usize>(
    rows: &(impl Rows<R> + ?Sized),
    p: &[K],
    k: usize,
    vals: &(impl Fn(&R) -> [K; N] + Sync),
    live: &(impl Fn(&R) -> bool + Sync),
    coeffs: &(impl Fn(&[V; N], &[V; N]) -> [V; M] + Sync),
    tail: &std::ops::Range<usize>,
    tail_q: Option<[K; M]>,
    round: &mut impl FnMut([K; M], K) -> Result<K>,
) -> Result<Vec<K>> {
    assert!(k <= ROW_ROUNDS && k <= p.len());
    let mut point = Vec::with_capacity(k);
    for j in 0..k {
        let ws = row_weights(&point);
        let q = round_coeffs(
            &p[j + 1..],
            |m| {
                let base = m << (j + 1);
                if !(0..2 << j).any(|b| live(&rows.get(base + b))) {
                    return None;
                }
                let (v0, v1) = (rows_bound(rows, vals, &ws, 2 * m), rows_bound(rows, vals, &ws, 2 * m + 1));
                Some((v0, std::array::from_fn(|i| v0[i].add(v1[i]))))
            },
            coeffs,
            &tail_groups(tail, 2 << j),
            tail_q,
        );
        point.push(round(q, p[j])?);
    }
    Ok(point)
}

/// If every selector is zero, the cycle polynomials vanish at all points.
/// Send the usual rounds, then evaluate the other factors directly at their
/// final point. No cycle folding tables are needed.
fn idle_cycles<R, const N: usize, const M: usize>(
    p: &[K],
    rows: &impl Rows<R>,
    vals: &(impl Fn(&R) -> [K; N] + Sync),
    live: &(impl Fn(&R) -> bool + Sync),
    tail: &std::ops::Range<usize>,
    round: &mut impl FnMut([K; M], K) -> Result<K>,
) -> Result<Option<(Vec<K>, [K; N])>> {
    if (!tail.is_empty() && live(&rows.get(tail.start)))
        || (0..tail.start).into_par_iter().with_min_len(1024).any(|i| live(&rows.get(i)))
        || (tail.end..rows.len()).into_par_iter().with_min_len(1024).any(|i| live(&rows.get(i)))
    {
        return Ok(None);
    }
    let point: Vec<K> = p.iter().map(|&pj| round([zero(); M], pj)).collect::<Result<_>>()?;
    let split = p.len().min(8);
    let lo = row_weights(&point[..split]);
    let hi = eq_table(&point[split..]);
    let hole = crate::subprotocols::sumcheck::tail::hole_blocks(hi.len(), lo.len(), tail);
    let mut finals = hi.par_iter().enumerate().filter(|(b, _)| !hole.contains(b)).map(|(b, &w)| {
        rows_bound(rows, vals, &lo, b).map(|v| w * v.get())
    }).reduce(|| [zero(); N], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    if !hole.is_empty() {
        let mass = crate::subprotocols::sumcheck::tail::hole_mass(&hi, hole);
        for (a, v) in finals.iter_mut().zip(vals(&rows.get(tail.start))) {
            *a += mass * v;
        }
    }
    Ok(Some((point, finals)))
}

/// Cycle rounds of claim = sum_t eq(p, t) * scale * f(t), low variable first, degree
/// M + 1, with Gruen's factorization s(X) = pi * eq(p_j, X) * q(X).
///
/// `vals(row)` gives the N per-cycle tables and `coeffs` evaluates the degree-M product expression
/// on a pair. A pair may be skipped when columns 0 and `second_gate` vanish on both endpoints.
/// Single products use their first factor for both gates. Rounds
/// 0..k ([`row_rounds`]) run on the rows and the tables are materialized already bound to
/// r_0..r_{k-1} (T/2^k entries each); later rounds fold between two buffers per table allocated
/// once. `coeffs` gives (q0, q2..qM) of one pair's product. Returns the point and every table at
/// it.
#[cfg(not(zmm))]
#[allow(clippy::too_many_arguments)]
pub(super) fn cycle_rounds<P: ProverTr + ?Sized, R, const N: usize, const M: usize>(
    tr: &mut P,
    p: &[K],
    scale: K,
    owned_rows: impl Rows<R>,
    vals: impl Fn(&R) -> [K; N] + Sync,
    live: impl Fn(&R) -> bool + Sync,
    mut claim: K,
    grind: u32,
    second_gate: usize,
    coeffs: impl Fn(&[V; N], &[V; N]) -> [V; M] + Sync,
    tail: std::ops::Range<usize>,
) -> Result<(Vec<K>, [K; N])> {
    let rows = &owned_rows;
    assert!(M <= N && rows.len() == 1 << p.len() && !p.is_empty());
    // Padding-aware: the rows `tail` are one row; its pairs add its product times their eq mass,
    // and its table entries are that row's values (written here without reading the rows).
    let tv: Option<[K; N]> = (!tail.is_empty()).then(|| vals(&rows.get(tail.start)));
    let tq = tv.map(|v| tail_coeffs(&v, &coeffs));
    let k = row_rounds(p.len());
    let mut pi = one();
    let mut point = Vec::with_capacity(p.len());
    let check_idle = claim == zero() && p.len() >= 8;
    let mut round = |q: [K; M], pj: K| -> Result<K> {
        let q = q.map(|c| c * scale);
        let s = gruen_coeffs(claim, pi, pj, q[0], &q[1..])?;
        let r = prove_round(tr, &s, grind);
        claim = poly_eval(&s, r);
        pi *= eq1(pj, r);
        Ok(r)
    };
    if check_idle {
        if let Some(out) = idle_cycles(p, rows, &vals, &live, &tail, &mut round)? {
            return Ok(out);
        }
    }
    point.extend(rounds_from_rows(rows, p, k, &vals, &live, &coeffs, &tail, tq, &mut round)?);
    let ws = row_weights(&point);
    if k == p.len() {
        return Ok((point, rows_bound(rows, &vals, &ws, 0).map(V::get)));
    }
    // The tables' entries of the tail (entry e from rows e 2^k .. (e + 1) 2^k).
    let mut te = tail_groups(&tail, 1 << k);
    let half = rows.len() >> k;
    let mut tabs = fill_tables::<N>(half, |start, out| {
        for e in 0..out[0].len() {
            if let Some(v) = tv.filter(|_| te.contains(&(start + e))) {
                for (i, t) in out.iter_mut().enumerate() {
                    t[e].write(v[i]);
                }
                continue;
            }
            let b = rows_bound(rows, &vals, &ws, start + e);
            for (i, t) in out.iter_mut().enumerate() {
                t[e].write(b[i].get());
            }
        }
    });
    // The rows are read only for rounds 0..k and these tables.
    drop(owned_rows);
    // Tables of one buffer sit `ts` (resp. `ss`) apart; every fold writes the entries the next
    // round reads, so stale pooled storage is fine.
    let (mut ts, mut ss) = (half, (half / 2).max(1));
    let mut spare: Vec<K> = crate::runtime::pool::take(N * ss);
    let mut len = half;
    for (j, &pj) in p.iter().enumerate().skip(k) {
        let t: [&[K]; N] = std::array::from_fn(|i| &tabs[i * ts..i * ts + len]);
        // The tables hold every entry; entries `te` are the tail row's, so their pairs are skipped.
        let tp = tail_groups(&te, 2);
        let q = round_coeffs(
            &p[j + 1..],
            |m| {
                let (x0, x1) = (t[0][2 * m], t[0][2 * m + 1]);
                if x0 == zero() && x1 == zero() && t[second_gate][2 * m] == zero() && t[second_gate][2 * m + 1] == zero() {
                    return None;
                }
                let v0: [V; N] = std::array::from_fn(|i| V::at(t[i], 2 * m));
                Some((v0, std::array::from_fn(|i| v0[i].add(V::at(t[i], 2 * m + 1)))))
            },
            &coeffs,
            &tp,
            tq,
        );
        te = tp;
        let r = round(q, pj)?;
        for i in 0..N {
            fold_into(&tabs[i * ts..i * ts + len], &mut spare[i * ss..i * ss + len / 2], r);
        }
        std::mem::swap(&mut tabs, &mut spare);
        std::mem::swap(&mut ts, &mut ss);
        len /= 2;
        point.push(r);
    }
    let finals = std::array::from_fn(|i| tabs[i * ts]);
    crate::runtime::pool::give(tabs);
    crate::runtime::pool::give(spare);
    Ok((point, finals))
}

/// N tables of field values in one buffer, written by the tasks of a fused pass.
#[cfg(zmm)]
#[derive(Clone, Copy)]
struct SharedTables<const N: usize>([*mut K; N]);
// SAFETY: the tasks of a fused pass write disjoint entries (their own pairs).
#[cfg(zmm)]
unsafe impl<const N: usize> Send for SharedTables<N> {}
#[cfg(zmm)]
unsafe impl<const N: usize> Sync for SharedTables<N> {}

/// `round_coeffs` over the pairs (2m, 2m+1) of new tables whose entries `src(m)` computes, which
/// the pass also writes: entry e of table i goes to dst[i] + e, with non-temporal stores
/// when `nt`. One pass both folds the tables and computes the next round's coefficients, instead
/// of a fold pass and a coefficient pass that read the tables twice.
///
/// # Safety
/// dst[i] + e is writable for i < N and e < 2^(len(rest) + 1), and no one else accesses it during
/// the pass.
#[cfg(zmm)]
///
/// Padding-aware: the blocks of pairs inside `tail` (pairs of tail entries, whose one pair has the
/// unweighted coefficients `tail_q`) are neither computed nor written, and add `tail_q` times their
/// eq mass; returns the coefficients and the pairs skipped.
unsafe fn fused_coeffs<const N: usize, const M: usize>(
    rest: &[K],
    dst: SharedTables<N>,
    nt: bool,
    src: impl Fn(usize) -> ([V; N], [V; N]) + Sync,
    second_gate: usize,
    coeffs: &(impl Fn(&[V; N], &[V; N]) -> [V; M] + Sync),
    tail: &std::ops::Range<usize>,
    tail_q: Option<[K; M]>,
) -> ([K; M], std::ops::Range<usize>) {
    let (lo_len, hole) = crate::subprotocols::sumcheck::pass_blocks(1 << rest.len(), tail_q.is_some().then_some(tail));
    let split = lo_len.trailing_zeros() as usize;
    let (e_lo, e_hi) = (eq_table(&rest[..split]), eq_table(&rest[split..]));
    // Pairs per block: the block's entries of every table are written together (with `nt`,
    // whole lines non-temporally, see `simd::stream_copy`).
    const B: usize = 32;
    let mut q = e_hi
        .par_iter()
        .enumerate()
        .filter(|(hi, _)| !hole.contains(hi))
        .fold(
            || [zero(); M],
            |mut out, (hi, &eh)| {
                let dst = dst;
                let mut inner = [Wide::zero(); M];
                let mut buf = [[K::from_raw(0); 2 * B]; N];
                for lo0 in (0..lo_len).step_by(B) {
                    let cnt = B.min(lo_len - lo0);
                    for (k, &el) in e_lo[lo0..lo0 + cnt].iter().enumerate() {
                        let (x0, x1) = src(hi * lo_len + lo0 + k);
                        for i in 0..N {
                            x0[i].put(&mut buf[i], 2 * k);
                            x1[i].put(&mut buf[i], 2 * k + 1);
                        }
                        if x0[0].get() == zero() && x1[0].get() == zero() && x0[second_gate].get() == zero() && x1[second_gate].get() == zero() {
                            continue;
                        }
                        let a = x0;
                        let s = std::array::from_fn(|i| x0[i].add(x1[i]));
                        let w = Mul::new(el);
                        for (acc, c) in inner.iter_mut().zip(coeffs(&a, &s)) {
                            acc.madd(&w, c);
                        }
                    }
                    let m0 = hi * lo_len + lo0;
                    for (i, b) in buf.iter().enumerate() {
                        // SAFETY: entries 2 m0 .. 2 (m0 + cnt) of table i belong to this task
                        // (caller); K is a 16-byte u128 wrapper.
                        let (d, s) = (dst.0[i].add(2 * m0) as *mut u128, b.as_ptr() as *const u128);
                        if nt {
                            crate::field::simd::stream_copy(d, s, 2 * cnt);
                        } else {
                            std::ptr::copy_nonoverlapping(s, d, 2 * cnt);
                        }
                    }
                }
                if nt {
                    crate::field::simd::stream_fence();
                }
                for (o, i) in out.iter_mut().zip(inner) {
                    *o += eh * i.get();
                }
                out
            },
        )
        .reduce(|| [zero(); M], |x, y| std::array::from_fn(|i| x[i] + y[i]));
    if let Some(tq) = tail_q.filter(|_| !hole.is_empty()) {
        let mass = crate::subprotocols::sumcheck::tail::hole_mass(&e_hi, hole.clone());
        for (o, c) in q.iter_mut().zip(tq) {
            *o += mass * c;
        }
    }
    (q, hole.start * lo_len..hole.end * lo_len)
}

/// Store `v` (one value per table) in entries `range` of the tables of `t` (the tail's values
/// where a pass is about to read).
///
/// # Safety
/// Every entry of `range` is in bounds of every table of `t`, and no one else accesses them.
#[cfg(zmm)]
unsafe fn pad_tables<const N: usize>(t: SharedTables<N>, range: std::ops::Range<usize>, v: &[K; N]) {
    for (i, &x) in v.iter().enumerate() {
        for e in range.clone() {
            t.0[i].add(e).write(x);
        }
    }
}

/// `cycle_rounds` with every fold fused into the next round's coefficient pass (`fused_coeffs`):
/// rounds 0..k ([`row_rounds`]) run on the rows, the tables bound at r_0..r_{k-1} are
/// materialized together with round k's coefficients, and each later
/// pass folds them and computes the following round's. Large tables are written with
/// non-temporal stores. Same rounds, point and values.
#[cfg(zmm)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cycle_rounds<P: ProverTr + ?Sized, R, const N: usize, const M: usize>(
    tr: &mut P,
    p: &[K],
    scale: K,
    owned_rows: impl Rows<R>,
    vals: impl Fn(&R) -> [K; N] + Sync,
    live: impl Fn(&R) -> bool + Sync,
    mut claim: K,
    grind: u32,
    second_gate: usize,
    coeffs: impl Fn(&[V; N], &[V; N]) -> [V; M] + Sync,
    tail: std::ops::Range<usize>,
) -> Result<(Vec<K>, [K; N])> {
    let rows = &owned_rows;
    assert!(M <= N && rows.len() == 1 << p.len() && !p.is_empty());
    let n = p.len();
    // Padding-aware: the rows `tail` are one row. Its pairs add its product times their eq mass,
    // and the tables leave a hole of unstored tail entries (`hole`), stored with the tail's
    // values only where a pass reads them; a fold of two tail entries is the tail again.
    let tv: Option<[K; N]> = (!tail.is_empty()).then(|| vals(&rows.get(tail.start)));
    let tq = tv.map(|v| tail_coeffs(&v, &coeffs));
    let mut pi = one();
    let mut point = Vec::with_capacity(n);
    let check_idle = claim == zero() && p.len() >= 8;
    let mut round = |q: [K; M], pj: K| -> Result<K> {
        let q = q.map(|c| c * scale);
        let s = gruen_coeffs(claim, pi, pj, q[0], &q[1..])?;
        let r = prove_round(tr, &s, grind);
        claim = poly_eval(&s, r);
        pi *= eq1(pj, r);
        Ok(r)
    };
    let k = row_rounds(n);
    if check_idle {
        if let Some(out) = idle_cycles(p, rows, &vals, &live, &tail, &mut round)? {
            return Ok(out);
        }
    }
    point.extend(rounds_from_rows(rows, p, k, &vals, &live, &coeffs, &tail, tq, &mut round)?);
    let ws = row_weights(&point);
    // Entry e of the tables bound at r_0..r_{k-1}.
    let bound = |e: usize| -> [V; N] { rows_bound(rows, &vals, &ws, e) };
    if k == n {
        return Ok((point, bound(0).map(V::get)));
    }
    // The bound tables' tail entries (entry e from rows e 2^k .. (e + 1) 2^k).
    let bound_tail = tail_groups(&tail, 1 << k);
    let half = rows.len() >> k;
    // Two sets of N tables (half and half / 2 entries), each its own pooled table (requests of one
    // table's size find pooled storage more often than one buffer of N); every pass writes the
    // entries the next round reads, so stale pooled storage is fine. The tables are their storage
    // (capacity, length 0), written and read only through `SharedTables` pointers: no pass over
    // the tail's unwritten entries (a zero fill of fresh tables cost the Routers 6% at fill 0.9).
    let mut tabs: [Vec<K>; N] = std::array::from_fn(|_| crate::runtime::pool::storage(half));
    let mut tp = SharedTables(tabs.each_mut().map(|v| v.as_mut_ptr()));
    // SAFETY: each table of tp holds half entries; pass entries 2m, 2m + 1 of each table belong to
    // the task of pair m.
    let (mut q, skip) = unsafe { fused_coeffs::<N, M>(&p[k + 1..], tp, crate::subprotocols::sumcheck::streams(half), |m| (bound(2 * m), bound(2 * m + 1)), second_gate, &coeffs, &tail_groups(&bound_tail, 2), tq) };
    // The entries of the current tables (tp) that were not written.
    let mut hole = crate::subprotocols::sumcheck::tail::Hole::new(2 * skip.start..2 * skip.end);
    // The rows are read only through the first pass: an owned table goes back to the pool before
    // the second set of tables is taken.
    drop(owned_rows);
    let mut spare: [Vec<K>; N] = std::array::from_fn(|_| crate::runtime::pool::storage(half / 2));
    let mut sp = SharedTables(spare.each_mut().map(|v| v.as_mut_ptr()));
    let mut len = half;
    let mut finals = [zero(); N];
    for j in k..n {
        let r = round(q, p[j])?;
        point.push(r);
        let mr = Mul::new(r);
        let t = tp;
        // The pairs of the next pass whose four source entries are all in the hole are skipped;
        // the rest of the hole is stored with the tail's values first.
        let next = if j + 1 == n { 0..0 } else { tail_groups(&tail_groups(&hole.range(), 2), 2) };
        // The entries the next pass skips (its pairs' four source entries each; `fused_coeffs`'s
        // blocks).
        let skipped = if tv.is_some() && j + 1 < n {
            let (lo_len, hb) = crate::subprotocols::sumcheck::pass_blocks(len / 4, Some(&next));
            4 * lo_len * hb.start..4 * lo_len * hb.end
        } else {
            0..0
        };
        if let Some(v) = tv.filter(|_| !hole.is_empty()) {
            for range in hole.keep(skipped) {
                // SAFETY: the hole lies within the current tables' len entries, which this thread
                // alone accesses between passes.
                unsafe { pad_tables(t, range, &v) };
            }
        }
        // Entry e of the tables folded at r: from entries 2e, 2e + 1 of the current ones.
        // SAFETY: e < len / 2, so 2e + 1 < len entries of each table (written by the last pass).
        let folded = |e: usize| -> [V; N] {
            let t = t;
            std::array::from_fn(|i| unsafe { mr.fold(V::load(t.0[i].add(2 * e) as *const u128), V::load(t.0[i].add(2 * e + 1) as *const u128)) })
        };
        if j + 1 == n {
            finals = folded(0).map(V::get);
            break;
        }
        // SAFETY: every spare table holds >= len / 2 entries (half / 2 or half).
        let (q2, skip) = unsafe { fused_coeffs::<N, M>(&p[j + 2..], sp, crate::subprotocols::sumcheck::streams(len / 2), |m| (folded(2 * m), folded(2 * m + 1)), second_gate, &coeffs, &next, tq) };
        q = q2;
        hole = crate::subprotocols::sumcheck::tail::Hole::new(2 * skip.start..2 * skip.end);
        std::mem::swap(&mut tp, &mut sp);
        len /= 2;
    }
    tabs.into_iter().chain(spare).for_each(crate::runtime::pool::give);
    Ok((point, finals))
}
