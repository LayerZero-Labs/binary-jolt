//! Next and boundary (README 5.2).
//!
//! succ(u) = u + 1 for u < T - 1 and succ(T - 1) = T - 1; next_X(u, b) = D.X(succ(u), b) for
//! X in {pc (16 bits), cause (4), halt (1)}. The three Spartan claims next_X(r_u, r_b) are batched
//! with mu and reduced by one degree-2 sumcheck over u' (n rounds) of
//! sum_{u'} K~(r_u, u') sum_X mu_X D~.X(u', r_bX), K(r, u') = sum_u eq(r, u) [succ(u) = u'].
//! The prover then sends D~.X(r', r_bX) (pc, cause, halt). Boundary: the verifier samples bit
//! points and adds Mosaic claims D.pc(0, b) = 0, D.cause(0, b) = 0, D.halt(0) = 0,
//! D.halt(T - 1) = 1 and D.cause(T - 1, b) = 3~(b).

use crate::circuit::Circuit;
use crate::columns::Component;
use crate::eq::{eq_table, eq_table_par, ByteTables};
use crate::protocol::*;
#[cfg(test)]
use crate::spartan2::CycleWeights;
use crate::witness::{transpose64, Planes};
use rayon::prelude::*;

const G_ROUND: u32 = 1; // loss 2
pub(crate) const G_BOUNDARY: u32 = 2; // loss 4 (pc bit point, 4 coordinates)

const PARTS: [(Segment, Component, &str); 3] =
    [(Segment::NextPc, Component::Pc, "c0.state.pc"), (Segment::NextCause, Component::Cause, "c0.state.cause"), (Segment::NextHalt, Component::Halt, "c0.state.halt")];

/// K~(r, r') = sum_{u < T-1} eq(r, u) eq(r', u+1) + eq(r, T-1) eq(r', T-1), in O(n).
/// u+1 for u with lowest zero bit j flips bits 0..j: the first sum is
/// sum_j [prod_{i<j} r_i (1 + r'_i)] (1 + r_j) r'_j prod_{i>j} eq(r_i, r'_i).
pub fn succ_mle(r: &[K], rp: &[K]) -> K {
    let n = r.len();
    let mut suffix = vec![one(); n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] * eq1(r[i], rp[i]);
    }
    let mut prefix = one();
    let mut acc = zero();
    for j in 0..n {
        acc += prefix * (one() + r[j]) * rp[j] * suffix[j + 1];
        prefix *= r[j] * (one() + rp[j]);
    }
    // prefix is now prod_i r_i (1 + r'_i); the wrap term T-1 -> T-1:
    let all_ones = r.iter().zip(rp).fold(one(), |a, (&x, &y)| a * x * y);
    acc + all_ones
}

/// Table K~(r_u, u') for all u' in {0,1}^n (test oracle).
#[cfg(test)]
fn succ_table(r_u: &[K]) -> Vec<K> {
    let e = eq_table_par(r_u);
    let t = e.len();
    let mut k = vec![zero(); t];
    k.par_iter_mut().enumerate().for_each(|(up, v)| {
        if up >= 1 {
            *v = e[up - 1];
        }
    });
    k[t - 1] += e[t - 1];
    k
}

pub struct NextOut {
    pub claims: Vec<Claim>,
}

/// Per-cycle rows of up to 32 bit columns: bit i of row u is column `cols[i]` at cycle u (pooled
/// storage), for the cycles of the first `chunks` chunks (the later rows are not written).
fn bit_rows(planes: &Planes, cols: &[usize], chunks: usize) -> Vec<u32> {
    assert!(cols.len() <= 32);
    let mut out: Vec<u32> = crate::pool::take(planes.words * 64);
    let mut idx = cols.to_vec();
    let rd = planes.reader(&mut [&mut idx]);
    out[..64 * chunks].par_chunks_mut(64).enumerate().for_each_init(|| rd.buf(), |buf, (w, chunk)| {
        let mut m = [0u64; 64];
        let cw = rd.chunk(w, buf);
        for (mi, &z) in m.iter_mut().zip(&idx) {
            *mi = cw[z];
        }
        transpose64(&mut m);
        for (o, &x) in chunk.iter_mut().zip(&m) {
            *o = x as u32;
        }
    });
    out
}

/// `inputs` are Spartan's three virtual claims (any order); returns Mosaic claims on pc/cause/halt.
pub fn prove<P: ProverTr>(tr: &mut P, circ: &Circuit, planes: &Planes, n: usize, inputs: &[Claim]) -> Result<NextOut> {
    let check = prepare(tr, n, inputs)?;
    let (rp, vals) = prove_cycles(tr, circ, planes, &check);
    Ok(finish_prove(tr, &check, &rp, &vals, G_BOUNDARY))
}

pub(crate) struct NextCheck {
    r_u: Vec<K>,
    parts: Vec<(Vec<K>, K)>,
    mu: Vec<K>,
}

impl NextCheck {
    pub(crate) fn claim(&self) -> K {
        self.parts.iter().zip(&self.mu).map(|(part, &mu)| part.1 * mu).fold(zero(), |sum, value| sum + value)
    }

    pub(crate) fn terminal(&self, point: &[K], vals: &[K]) -> K {
        let value = vals.iter().zip(&self.mu).map(|(&v, &mu)| v * mu).fold(zero(), |sum, value| sum + value);
        succ_mle(&self.r_u, point) * value
    }
}

pub(crate) fn prepare<P: ProverTr + ?Sized>(tr: &mut P, n: usize, inputs: &[Claim]) -> Result<NextCheck> {
    let (r_u, parts) = split_inputs(inputs, n)?;
    tr.grind(0);
    Ok(NextCheck { r_u, parts, mu: tr.challenges(3) })
}

pub(crate) fn verify_prepare<V: VerifierTr>(tr: &mut V, n: usize, inputs: &[Claim]) -> Result<NextCheck> {
    let (r_u, parts) = split_inputs(inputs, n)?;
    tr.check_grind(0)?;
    Ok(NextCheck { r_u, parts, mu: tr.challenges(3) })
}

pub(crate) fn prove_cycles<P: ProverTr + ?Sized>(tr: &mut P, circ: &Circuit, planes: &Planes, check: &NextCheck) -> (Vec<K>, Vec<K>) {
    let NextCheck { r_u, parts, mu } = check;
    let n = r_u.len();
    // D(u') = sum_X mu_X sum_b eq(r_bX, b) bit_X,b(u'): byte tables of the column weights, read
    // through per-cycle rows of the pc, cause and halt bits.
    let (mut cols, mut weights) = (Vec::new(), Vec::new());
    for (x, (_, _, seg)) in PARTS.iter().enumerate() {
        let e = eq_table(&parts[x].0);
        for (b, &z) in circ.segments[*seg].iter().enumerate() {
            cols.push(z);
            weights.push(mu[x] * e[b]);
        }
    }
    // Padding-aware: the cycles from `live` on are the planes' constant tail (pc, cause and halt
    // constant), when it runs to the end of the trace: D is one value there and K~ has closed
    // forms (`mosaic::ShiftedEq`), so neither is read; `live` is a multiple of the virtual round's
    // 256-cycle chunks (or the whole trace without such a tail).
    let t = 1usize << n;
    let live = {
        let tail = planes.tail_chunks();
        if !tail.is_empty() && tail.end == planes.words { (64 * tail.start).next_multiple_of(256).min(t) } else { t }
    };
    let rows = bit_rows(planes, &cols, (live / 64 + 1).min(planes.words));
    let dt = ByteTables::new(&weights);
    // K~(r_u, u') = eq(r_u, u' - 1) for u' >= 1, plus eq(r_u, T - 1) at u' = T - 1 (succ_table).
    let s = n / 2;
    let (lo, hi) = (eq_table(&r_u[..s]), eq_table_par(&r_u[s..]));
    let eq_at = |v: usize| lo[v & ((1 << s) - 1)] * hi[v >> s];
    let last = eq_at(t - 1);
    let fill = |start: usize, k: &mut [K], d: &mut [K]| {
        for (i, (kv, dv)) in k.iter_mut().zip(d.iter_mut()).enumerate() {
            let u = start + i;
            *kv = if u == 0 { zero() } else { eq_at(u - 1) };
            *dv = dt.sum_bits(&[rows[u] as u64]);
        }
        if start + k.len() == t {
            *k.last_mut().unwrap() += last;
        }
    };
    let claim = check.claim();
    let tail = (live < t).then(|| {
        let other = crate::mosaic::ShiftedEq { alpha: zero(), beta: one(), gamma: last, tau: r_u.clone() };
        (live, crate::mosaic::ProductTail { constant: dt.sum_bits(&[rows[live] as u64]), other, constant_is_a: false })
    });
    let (rp, _, _, _) = crate::mosaic::product_rounds_virtual_tail(tr, n, claim, G_ROUND, fill, tail);
    crate::pool::give(rows);
    // D~.X(r', r_bX) for each X, from the column values at r'.
    let all: Vec<usize> = PARTS.iter().flat_map(|(_, _, seg)| circ.segments[*seg].iter().copied()).collect();
    let at = crate::spartan2::columns_at(planes, &all, &rp);
    let mut vals = Vec::with_capacity(3);
    let mut i = 0;
    for (x, (_, _, seg)) in PARTS.iter().enumerate() {
        let zs = &circ.segments[*seg];
        let e = eq_table(&parts[x].0);
        vals.push((0..zs.len()).fold(zero(), |a, b| a + e[b] * at[i + b]));
        i += zs.len();
    }
    (rp, vals)
}

/// The terminal values and the boundary points, whose site grinds `gate` bits: [`G_BOUNDARY`], or more when the
/// boundary points head a longer squeeze run (README 5.9.1).
pub(crate) fn finish_prove<P: ProverTr + ?Sized>(tr: &mut P, check: &NextCheck, point: &[K], vals: &[K], gate: u32) -> NextOut {
    tr.send(vals);
    let mut claims = mosaic_claims(&check.parts, point, vals);
    tr.grind(gate);
    claims.extend(boundary(tr.challenges(4 + 2), point.len()));
    NextOut { claims }
}

/// The prover before the bit-row tables and the virtual first round (test oracle: same bytes).
#[cfg(test)]
fn prove_reference<P: ProverTr>(tr: &mut P, circ: &Circuit, planes: &Planes, n: usize, inputs: &[Claim]) -> Result<NextOut> {
    let (r_u, parts) = split_inputs(inputs, n)?;
    tr.grind(0);
    let mu = tr.challenges(3);
    // D(u') = sum_X mu_X sum_b eq(r_bX, b) bit_X,b(u'), from planes.
    let t = 1usize << n;
    let mut terms: Vec<(usize, K)> = Vec::new();
    for (x, (_, _, seg)) in PARTS.iter().enumerate() {
        let zs = &circ.segments[*seg];
        let e = eq_table(&parts[x].0);
        terms.extend(zs.iter().enumerate().map(|(b, &z)| (z, mu[x] * e[b])));
    }
    // One pass over the chunks, every column of a chunk from its contiguous words.
    let mut d = vec![zero(); t];
    let mut zs: Vec<usize> = terms.iter().map(|&(z, _)| z).collect();
    let rd = planes.reader(&mut [&mut zs]);
    let terms: Vec<(usize, K)> = zs.into_iter().zip(terms.iter().map(|&(_, c)| c)).collect();
    d.par_chunks_mut(64).enumerate().for_each_init(|| rd.buf(), |buf, (w, chunk)| {
        let cw = rd.chunk(w, buf);
        for &(z, c) in &terms {
            let bits = cw[z];
            for (u, v) in chunk.iter_mut().enumerate() {
                if (bits >> u) & 1 == 1 {
                    *v += c;
                }
            }
        }
    });
    let kt = succ_table(&r_u);
    let claim = (0..3).fold(zero(), |a, x| a + mu[x] * parts[x].1);
    let (rp, _, _, _) = crate::sumcheck::dense_product_rounds(tr, kt, d, claim, n, G_ROUND);
    // D~.X(r', r_bX) for each X.
    let cw = CycleWeights::new(&rp);
    let mut vals = Vec::with_capacity(3);
    for (x, (_, _, seg)) in PARTS.iter().enumerate() {
        let zs = &circ.segments[*seg];
        let e = eq_table(&parts[x].0);
        let v = zs.iter().enumerate().fold(zero(), |a, (b, &z)| a + e[b] * cw.sum(planes.words, |w| planes.word(z, w)));
        vals.push(v);
    }
    tr.send(&vals);
    let mut claims = mosaic_claims(&parts, &rp, &vals);
    tr.grind(G_BOUNDARY);
    claims.extend(boundary(tr.challenges(4 + 2), n));
    Ok(NextOut { claims })
}

/// Exactly one claim on each of next.pc, next.cause and next.halt, at one cycle point.
fn split_inputs(inputs: &[Claim], n: usize) -> Result<(Vec<K>, Vec<(Vec<K>, K)>)> {
    if inputs.len() != PARTS.len() {
        return Err(Error::Reject("next claim count"));
    }
    let mut parts = Vec::with_capacity(3);
    let mut r_u: Option<Vec<K>> = None;
    for (seg, comp, _) in PARTS {
        let mut on = inputs.iter().filter(|c| c.poly == Poly::Virtual(seg));
        let (Some(c), None) = (on.next(), on.next()) else { return Err(Error::Reject("next claim per part")) };
        let k = comp.log_width();
        if c.point.len() != k + n {
            return Err(Error::Reject("next claim arity"));
        }
        let (b, u) = c.point.split_at(k);
        match &r_u {
            None => r_u = Some(u.to_vec()),
            Some(prev) if prev.as_slice() != u => return Err(Error::Reject("next claims at different cycle points")),
            _ => {}
        }
        parts.push((b.to_vec(), c.value));
    }
    Ok((r_u.expect("three parts"), parts))
}

fn mosaic_claims(parts: &[(Vec<K>, K)], rp: &[K], vals: &[K]) -> Vec<Claim> {
    PARTS
        .iter()
        .zip(parts)
        .zip(vals)
        .map(|(((_, comp, _), (b, _)), &v)| {
            let mut point = b.clone();
            point.extend_from_slice(rp);
            Claim { poly: Poly::Committed(*comp), point, value: v }
        })
        .collect()
}

/// Boundary Mosaic claims from bit points beta = (beta_pc[4], beta_cause[2..]) (README 5.2).
/// The cause bit point has 2 coordinates (cause is 4 bits = 2 variables).
fn boundary(beta: Vec<K>, n: usize) -> Vec<Claim> {
    let (b_pc, b_cause) = beta.split_at(4);
    let first = vec![zero(); n];
    let last = vec![one(); n];
    let with = |b: &[K], u: &[K]| {
        let mut p = b.to_vec();
        p.extend_from_slice(u);
        p
    };
    // 3~(b) for the 4-bit cause encoded in 2 variables: value 3 = bits (1,1,0,0) of the 4 cause
    // columns; the cause component has 4 columns indexed by b in {0,1}^2: column j holds bit j.
    let three: Vec<K> = (0..4).map(|j| K::from_raw(((3u32 >> j) & 1) as u128)).collect();
    vec![
        Claim { poly: Poly::Committed(Component::Pc), point: with(b_pc, &first), value: zero() },
        Claim { poly: Poly::Committed(Component::Cause), point: with(b_cause, &first), value: zero() },
        Claim { poly: Poly::Committed(Component::Halt), point: first.clone(), value: zero() },
        Claim { poly: Poly::Committed(Component::Halt), point: last.clone(), value: one() },
        Claim { poly: Poly::Committed(Component::Cause), point: with(b_cause, &last), value: mle(&three, b_cause) },
    ]
}

pub fn verify<V: VerifierTr>(tr: &mut V, n: usize, inputs: &[Claim]) -> Result<NextOut> {
    let check = verify_prepare(tr, n, inputs)?;
    let (rp, fin) = verify_rounds(tr, check.claim(), n, 2, G_ROUND)?;
    let vals = tr.recv(3)?;
    if fin != check.terminal(&rp, &vals) {
        return Err(Error::Reject("next final check"));
    }
    finish_verify(tr, &check, &rp, &vals, G_BOUNDARY)
}

pub(crate) fn finish_verify<V: VerifierTr>(tr: &mut V, check: &NextCheck, point: &[K], vals: &[K], gate: u32) -> Result<NextOut> {
    let mut claims = mosaic_claims(&check.parts, point, vals);
    tr.check_grind(gate)?;
    claims.extend(boundary(tr.challenges(4 + 2), point.len()));
    Ok(NextOut { claims })
}

// ---------------------------------------------------------------------------------------------
// kind 1 (specs/binary-jolt/jolt: J9.1, J5.7, J13.3Next). Kind 0 keeps the code
// above, byte for byte.
// ---------------------------------------------------------------------------------------------

/// One part of kind 1's Next batch: the virtual segment Spartan claims (next.X), the committed component it shifts
/// (D.X) and that component's z columns, low bit first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartK1 {
    pub seg: Segment,
    pub comp: Component,
    pub cols: Vec<usize>,
}

/// The kind-1 parts in μ's order (J9.1, J13.3): (pc, pc_hi, cause, halt), without pc_hi when w_hi = 0.
pub fn parts_k1(pc: Vec<usize>, pc_hi: Vec<usize>, cause: Vec<usize>, halt: Vec<usize>) -> Vec<PartK1> {
    let mut parts = vec![PartK1 { seg: Segment::NextPc, comp: Component::Pc, cols: pc }];
    if !pc_hi.is_empty() {
        let lw = pc_hi.len().trailing_zeros() as u8;
        parts.push(PartK1 { seg: Segment::NextPcHi, comp: Component::PcHi(lw), cols: pc_hi });
    }
    parts.push(PartK1 { seg: Segment::NextCause, comp: Component::Cause, cols: cause });
    parts.push(PartK1 { seg: Segment::NextHalt, comp: Component::Halt, cols: halt });
    parts
}

/// The kind-1 boundary's public data (J5.7): the entry's fetch coordinate pc_F = e_entry − code_base (P_entry holds:
/// even, in the text, a sweep start, a live guest row; refused at key generation otherwise) and halt_ok's rom0 column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryK1 {
    pub entry: u64,
    pub halt_ok_col: usize,
}

/// rom0's width: 128 W columns (J9.1), so 7 column variables.
const ROM0_VARS: usize = 7;

/// Kind 1's Next output: the Mosaic claims (Next's, in μ's order, then the boundary's, J13.3) and the boundary's
/// known-value claim rom.halt_ok(T − 1) = 1, for Shout (J5.7 item 3).
#[derive(Clone, Debug, PartialEq)]
pub struct NextOutK1 {
    pub claims: Vec<Claim>,
    pub halt_ok: Claim,
}

/// The cycle point r_u and, per part, its bit point and claimed value.
type InputsK1 = (Vec<K>, Vec<(Vec<K>, K)>);

/// Exactly one claim on each part's segment, at one cycle point; the bit points in part order.
fn split_inputs_k1(inputs: &[Claim], n: usize, parts: &[(Segment, Component)]) -> Result<InputsK1> {
    if inputs.len() != parts.len() || inputs.iter().any(|c| !parts.iter().any(|p| c.poly == Poly::Virtual(p.0))) {
        return Err(Error::Reject("next claim count"));
    }
    let mut out = Vec::with_capacity(parts.len());
    let mut r_u: Option<Vec<K>> = None;
    for &(seg, comp) in parts {
        let mut on = inputs.iter().filter(|c| c.poly == Poly::Virtual(seg));
        let (Some(c), None) = (on.next(), on.next()) else { return Err(Error::Reject("next claim per part")) };
        let k = comp.log_width();
        if c.point.len() != k + n {
            return Err(Error::Reject("next claim arity"));
        }
        let (b, u) = c.point.split_at(k);
        match &r_u {
            None => r_u = Some(u.to_vec()),
            Some(prev) if prev.as_slice() != u => return Err(Error::Reject("next claims at different cycle points")),
            _ => {}
        }
        out.push((b.to_vec(), c.value));
    }
    Ok((r_u.ok_or(Error::Reject("next claim count"))?, out))
}

/// The shape of the parts: (segment, component), μ's order.
fn shape(parts: &[PartK1]) -> Vec<(Segment, Component)> {
    parts.iter().map(|p| (p.seg, p.comp)).collect()
}

/// A part's shape is kind 1's: pc (16 bits), then pc_hi of w_hi ∈ {1, 2, 4, 8, 16} bits if present, cause (4), halt
/// (1), in μ's order.
fn check_shape(parts: &[(Segment, Component)]) -> Result<()> {
    let ok = match parts {
        [(Segment::NextPc, Component::Pc), (Segment::NextCause, Component::Cause), (Segment::NextHalt, Component::Halt)] => true,
        [(Segment::NextPc, Component::Pc), (Segment::NextPcHi, Component::PcHi(lw)), (Segment::NextCause, Component::Cause), (Segment::NextHalt, Component::Halt)] => *lw <= 4,
        _ => false,
    };
    if ok { Ok(()) } else { Err(Error::Reject("next parts")) }
}

fn mosaic_claims_k1(parts: &[(Segment, Component)], bits: &[(Vec<K>, K)], rp: &[K], vals: &[K]) -> Vec<Claim> {
    parts
        .iter()
        .zip(bits)
        .zip(vals)
        .map(|((&(_, comp), (b, _)), &v)| Claim { poly: Poly::Committed(comp), point: [b.as_slice(), rp].concat(), value: v })
        .collect()
}

/// Kind 1's boundary (J5.7, J13.3) from the bit points β = (β_pc[4], β_pc_hi[log2 w_hi], β_cause[2]): Mosaic claims
/// D.pc(0, β_pc) = pc_F[0..16]~(β_pc), D.pc_hi(0, β_pc_hi) = pc_F[16..16 + w_hi]~(β_pc_hi), D.cause(0, β_cause) = 0,
/// D.halt(0) = 0, D.halt(T − 1) = 0; and the claim rom0(halt_ok, T − 1) = 1 for Shout.
fn boundary_k1(beta: &[K], n: usize, lw_hi: Option<u8>, b: &BoundaryK1) -> Result<(Vec<Claim>, Claim)> {
    let hi_vars = lw_hi.map_or(0, |lw| lw as usize);
    if beta.len() != 4 + hi_vars + 2 || b.halt_ok_col >> ROM0_VARS != 0 {
        return Err(Error::Reject("next boundary shape"));
    }
    let (b_pc, rest) = beta.split_at(4);
    let (b_hi, b_cause) = rest.split_at(hi_vars);
    let (first, last) = (vec![zero(); n], vec![one(); n]);
    let bits = |from: usize, count: usize| -> Vec<K> { (0..count).map(|j| K::from_raw(((b.entry >> (from + j)) & 1) as u128)).collect() };
    let mut claims = vec![Claim { poly: Poly::Committed(Component::Pc), point: [b_pc, &first].concat(), value: mle(&bits(0, 16), b_pc) }];
    if let Some(lw) = lw_hi {
        let w_hi = 1usize << lw;
        claims.push(Claim { poly: Poly::Committed(Component::PcHi(lw)), point: [b_hi, &first].concat(), value: mle(&bits(16, w_hi), b_hi) });
    }
    claims.push(Claim { poly: Poly::Committed(Component::Cause), point: [b_cause, &first].concat(), value: zero() });
    claims.push(Claim { poly: Poly::Committed(Component::Halt), point: first, value: zero() });
    claims.push(Claim { poly: Poly::Committed(Component::Halt), point: last.clone(), value: zero() });
    let halt_ok = Claim { poly: Poly::Virtual(Segment::Rom0), point: [bits_point(b.halt_ok_col, ROM0_VARS), last].concat(), value: one() };
    Ok((claims, halt_ok))
}

/// The pc_hi part's log2 width, if present.
fn pc_hi_lw(parts: &[(Segment, Component)]) -> Option<u8> {
    parts.iter().find_map(|p| if let Component::PcHi(lw) = p.1 { Some(lw) } else { None })
}

/// Kind 1's prover (README 5.2 with J9.1's pc_hi): μ ∈ K^m over the parts in μ's order, one degree-2 sumcheck over u′
/// (n rounds) of Σ_{u′} K~(r_u, u′) Σ_X μ_X D~.X(u′, r_bX), then D~.X(r′, r_bX) in μ's order; the boundary bit points
/// (one site, 2 grinding bits) and the boundary claims. A dense pass over the trace (the fast prover of kind 0, with
/// its bit rows and padding-aware tail, is a later, byte-identical optimization).
pub fn prove_k1<P: ProverTr + ?Sized>(tr: &mut P, planes: &Planes, n: usize, parts: &[PartK1], inputs: &[Claim], b: &BoundaryK1) -> Result<NextOutK1> {
    let sh = shape(parts);
    check_shape(&sh)?;
    if parts.iter().any(|p| p.cols.len() != 1 << p.comp.log_width()) {
        return Err(Error::Witness("next part columns"));
    }
    let (r_u, bits) = split_inputs_k1(inputs, n, &sh)?;
    tr.grind(0);
    let mu = tr.challenges(parts.len());
    let t = 1usize << n;
    let mut terms: Vec<(usize, K)> = Vec::new();
    for (x, part) in parts.iter().enumerate() {
        let e = eq_table(&bits[x].0);
        terms.extend(part.cols.iter().enumerate().map(|(j, &z)| (z, mu[x] * e[j])));
    }
    let mut d = vec![zero(); t];
    let mut zs: Vec<usize> = terms.iter().map(|&(z, _)| z).collect();
    let rd = planes.reader(&mut [&mut zs]);
    let terms: Vec<(usize, K)> = zs.into_iter().zip(terms.iter().map(|&(_, c)| c)).collect();
    d.par_chunks_mut(64).enumerate().for_each_init(|| rd.buf(), |buf, (w, chunk)| {
        let cw = rd.chunk(w, buf);
        for &(z, c) in &terms {
            let word = cw[z];
            for (u, v) in chunk.iter_mut().enumerate() {
                if (word >> u) & 1 == 1 {
                    *v += c;
                }
            }
        }
    });
    let kt = succ_table_k1(&r_u);
    let claim = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * bits[x].1);
    let (rp, _, _, _) = crate::sumcheck::dense_product_rounds(tr, kt, d, claim, n, G_ROUND);
    let all: Vec<usize> = parts.iter().flat_map(|p| p.cols.iter().copied()).collect();
    let at = crate::spartan2::columns_at(planes, &all, &rp);
    let mut vals = Vec::with_capacity(parts.len());
    let mut i = 0;
    for (x, part) in parts.iter().enumerate() {
        let e = eq_table(&bits[x].0);
        vals.push((0..part.cols.len()).fold(zero(), |a, j| a + e[j] * at[i + j]));
        i += part.cols.len();
    }
    tr.send(&vals);
    let mut claims = mosaic_claims_k1(&sh, &bits, &rp, &vals);
    tr.grind(G_BOUNDARY);
    let lw = pc_hi_lw(&sh);
    let beta = tr.challenges(4 + lw.map_or(0, |l| l as usize) + 2);
    let (boundary, halt_ok) = boundary_k1(&beta, n, lw, b)?;
    claims.extend(boundary);
    Ok(NextOutK1 { claims, halt_ok })
}

/// K~(r_u, u′) for every u′ (README 5.2's succ, with succ(T − 1) = T − 1).
fn succ_table_k1(r_u: &[K]) -> Vec<K> {
    let e = eq_table_par(r_u);
    let t = e.len();
    let mut k = vec![zero(); t];
    k[1..].copy_from_slice(&e[..t - 1]);
    k[t - 1] += e[t - 1];
    k
}

/// Kind 1's verifier: the mirror of [`prove_k1`]; `parts` is the parts' shape in μ's order (segment, component).
pub fn verify_k1<V: VerifierTr + ?Sized>(tr: &mut V, n: usize, parts: &[(Segment, Component)], inputs: &[Claim], b: &BoundaryK1) -> Result<NextOutK1> {
    check_shape(parts)?;
    let (r_u, bits) = split_inputs_k1(inputs, n, parts)?;
    tr.check_grind(0)?;
    let mu = tr.challenges(parts.len());
    let claim = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * bits[x].1);
    let (rp, fin) = verify_rounds(tr, claim, n, 2, G_ROUND)?;
    let vals = tr.recv(parts.len())?;
    let comb = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * vals[x]);
    if fin != succ_mle(&r_u, &rp) * comb {
        return Err(Error::Reject("next final check"));
    }
    let mut claims = mosaic_claims_k1(parts, &bits, &rp, &vals);
    tr.check_grind(G_BOUNDARY)?;
    let lw = pc_hi_lw(parts);
    let beta = tr.challenges(4 + lw.map_or(0, |l| l as usize) + 2);
    let (boundary, halt_ok) = boundary_k1(&beta, n, lw, b)?;
    claims.extend(boundary);
    Ok(NextOutK1 { claims, halt_ok })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{fixture, Fixture};

    fn comp_oracle(f: &Fixture, comp: Component, seg: &str, point: &[K]) -> K {
        let k = comp.log_width();
        let zs = &f.circuit.segments[seg];
        assert_eq!(zs.len(), 1 << k);
        let t = 1usize << f.n;
        let mut table = vec![zero(); zs.len() * t];
        for u in 0..t {
            for (j, &z) in zs.iter().enumerate() {
                table[j + zs.len() * u] = K::from_raw(f.bit(z, u) as u128);
            }
        }
        mle(&table, point)
    }

    fn next_inputs(f: &Fixture, rng: &mut TestRng) -> Vec<Claim> {
        let r_u = rng.ks(f.n);
        let t = 1usize << f.n;
        PARTS
            .iter()
            .map(|&(seg, comp, name)| {
                let k = comp.log_width();
                let zs = &f.circuit.segments[name];
                let mut table = vec![zero(); zs.len() * t];
                for u in 0..t {
                    let su = if u + 1 < t { u + 1 } else { u };
                    for (j, &z) in zs.iter().enumerate() {
                        table[j + zs.len() * u] = K::from_raw(f.bit(z, su) as u128);
                    }
                }
                let mut point = rng.ks(k);
                point.extend_from_slice(&r_u);
                let value = mle(&table, &point);
                Claim { poly: Poly::Virtual(seg), point, value }
            })
            .collect()
    }

    #[test]
    fn succ_mle_matches_table() {
        let mut rng = TestRng(4);
        for n in 1..7 {
            let r = rng.ks(n);
            let rp = rng.ks(n);
            assert_eq!(succ_mle(&r, &rp), mle(&succ_table(&r), &rp), "n={n}");
        }
    }

    #[test]
    fn honest_roundtrip_and_all_claims_true() {
        for (n, seed) in [(8usize, 41u64), (10, 42)] {
            let f = fixture(n, seed);
            let mut rng = TestRng(seed);
            let inputs = next_inputs(&f, &mut rng);
            let mut p = jt::prover(b"next");
            let pout = prove(&mut p, &f.circuit, &f.planes, n, &inputs).unwrap();
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"next", &narg);
            let vout = verify(&mut v, n, &inputs).unwrap();
            v.finish().unwrap();
            assert_eq!(pout.claims, vout.claims);
            for c in &vout.claims {
                let Poly::Committed(comp) = c.poly else { unreachable!() };
                let seg = PARTS.iter().find(|p| p.1 == comp).unwrap().2;
                assert_eq!(c.value, comp_oracle(&f, comp, seg, &c.point), "{comp:?}");
            }
        }
    }

    #[test]
    fn prover_matches_the_reference_bytes() {
        for (n, seed) in [(8usize, 44u64), (9, 45), (11, 46)] {
            let f = fixture(n, seed);
            let mut rng = TestRng(seed);
            let inputs = next_inputs(&f, &mut rng);
            let run = |fast: bool| {
                let mut p = jt::prover(b"next-reference");
                let out = if fast { prove(&mut p, &f.circuit, &f.planes, n, &inputs) } else { prove_reference(&mut p, &f.circuit, &f.planes, n, &inputs) };
                (p.narg().to_vec(), out.unwrap().claims)
            };
            assert_eq!(run(true), run(false), "n={n}");
        }
    }

    #[test]
    fn rejects_wrong_next_value() {
        let f = fixture(8, 43);
        let mut rng = TestRng(43);
        let mut inputs = next_inputs(&f, &mut rng);
        let mut p = jt::prover(b"next");
        prove(&mut p, &f.circuit, &f.planes, 8, &inputs).unwrap();
        let narg = p.narg().to_vec();
        inputs[0].value += one();
        let mut v = jt::verifier(b"next", &narg);
        assert!(verify(&mut v, 8, &inputs).is_err());
    }
}
