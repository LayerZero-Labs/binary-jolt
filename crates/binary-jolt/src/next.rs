//! Successor reduction and guest entry and halt checks (J5.7, J9.1).

use crate::columns::Component;
use crate::eq::{eq_table, eq_table_par};
use crate::protocol::*;
use crate::witness::Planes;
use rayon::prelude::*;

const G_ROUND: u32 = 1; // loss 2
pub(crate) const G_BOUNDARY: u32 = 2; // loss 4 (pc bit point, 4 coordinates)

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

/// One part of Jolt's Next batch: the virtual segment Spartan claims (next.X), the committed component it shifts
/// (D.X) and that component's z columns, low bit first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub seg: Segment,
    pub comp: Component,
    pub cols: Vec<usize>,
}

/// The Jolt parts in μ's order (J9.1, J13.3): (pc, pc_hi, cause, halt), without pc_hi when w_hi = 0.
pub fn parts_for_columns(pc: Vec<usize>, pc_hi: Vec<usize>, cause: Vec<usize>, halt: Vec<usize>) -> Vec<Part> {
    let mut parts = vec![Part { seg: Segment::NextPc, comp: Component::Pc, cols: pc }];
    if !pc_hi.is_empty() {
        let lw = pc_hi.len().trailing_zeros() as u8;
        parts.push(Part { seg: Segment::NextPcHi, comp: Component::PcHi(lw), cols: pc_hi });
    }
    parts.push(Part { seg: Segment::NextCause, comp: Component::Cause, cols: cause });
    parts.push(Part { seg: Segment::NextHalt, comp: Component::Halt, cols: halt });
    parts
}

/// The Jolt boundary's public data (J5.7): the entry's fetch coordinate pc_F = e_entry − code_base (P_entry holds:
/// even, in the text, a sweep start, a live guest row; refused at key generation otherwise) and halt_ok's rom0 column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundary {
    pub entry: u64,
    pub halt_ok_col: usize,
}

/// rom0's width: 128 W columns (J9.1), so 7 column variables.
const ROM0_VARS: usize = 7;

/// Jolt's Next output: the Mosaic claims (Next's, in μ's order, then the boundary's, J13.3) and the boundary's
/// known-value claim rom.halt_ok(T − 1) = 1, for Shout (J5.7 item 3).
#[derive(Clone, Debug, PartialEq)]
pub struct NextOut {
    pub claims: Vec<Claim>,
    pub halt_ok: Claim,
}

/// The cycle point r_u and, per part, its bit point and claimed value.
type NextInputs = (Vec<K>, Vec<(Vec<K>, K)>);

/// Exactly one claim on each part's segment, at one cycle point; the bit points in part order.
fn split_inputs(inputs: &[Claim], n: usize, parts: &[(Segment, Component)]) -> Result<NextInputs> {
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
fn shape(parts: &[Part]) -> Vec<(Segment, Component)> {
    parts.iter().map(|p| (p.seg, p.comp)).collect()
}

/// A part's shape is Jolt's: pc (16 bits), then pc_hi of w_hi ∈ {1, 2, 4, 8, 16} bits if present, cause (4), halt
/// (1), in μ's order.
fn check_shape(parts: &[(Segment, Component)]) -> Result<()> {
    let ok = match parts {
        [(Segment::NextPc, Component::Pc), (Segment::NextCause, Component::Cause), (Segment::NextHalt, Component::Halt)] => true,
        [(Segment::NextPc, Component::Pc), (Segment::NextPcHi, Component::PcHi(lw)), (Segment::NextCause, Component::Cause), (Segment::NextHalt, Component::Halt)] => *lw <= 4,
        _ => false,
    };
    if ok { Ok(()) } else { Err(Error::Reject("next parts")) }
}

fn mosaic_claims(parts: &[(Segment, Component)], bits: &[(Vec<K>, K)], rp: &[K], vals: &[K]) -> Vec<Claim> {
    parts
        .iter()
        .zip(bits)
        .zip(vals)
        .map(|((&(_, comp), (b, _)), &v)| Claim { poly: Poly::Committed(comp), point: [b.as_slice(), rp].concat(), value: v })
        .collect()
}

/// Jolt's boundary (J5.7, J13.3) from the bit points β = (β_pc[4], β_pc_hi[log2 w_hi], β_cause[2]): Mosaic claims
/// D.pc(0, β_pc) = pc_F[0..16]~(β_pc), D.pc_hi(0, β_pc_hi) = pc_F[16..16 + w_hi]~(β_pc_hi), D.cause(0, β_cause) = 0,
/// D.halt(0) = 0, D.halt(T − 1) = 0; and the claim rom0(halt_ok, T − 1) = 1 for Shout.
fn boundary(beta: &[K], n: usize, lw_hi: Option<u8>, b: &Boundary) -> Result<(Vec<Claim>, Claim)> {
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

/// Jolt's prover (README 5.2 with J9.1's pc_hi): μ ∈ K^m over the parts in μ's order, one degree-2 sumcheck over u′
/// (n rounds) of Σ_{u′} K~(r_u, u′) Σ_X μ_X D~.X(u′, r_bX), then D~.X(r′, r_bX) in μ's order; the boundary bit points
/// (one site, 2 grinding bits) and the boundary claims. A dense pass over the trace (the fast prover of the historical RV64IMAC protocol, with
/// its bit rows and padding-aware tail, is a later, byte-identical optimization).
pub fn prove<P: ProverTr + ?Sized>(tr: &mut P, planes: &Planes, n: usize, parts: &[Part], inputs: &[Claim], b: &Boundary) -> Result<NextOut> {
    let sh = shape(parts);
    check_shape(&sh)?;
    if parts.iter().any(|p| p.cols.len() != 1 << p.comp.log_width()) {
        return Err(Error::Witness("next part columns"));
    }
    let (r_u, bits) = split_inputs(inputs, n, &sh)?;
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
    let kt = successors(&r_u);
    let claim = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * bits[x].1);
    let (rp, _, _, _) = crate::sumcheck::dense_product_rounds(tr, kt, d, claim, n, G_ROUND);
    let all: Vec<usize> = parts.iter().flat_map(|p| p.cols.iter().copied()).collect();
    let at = crate::spartan::kernels::columns_at(planes, &all, &rp);
    let mut vals = Vec::with_capacity(parts.len());
    let mut i = 0;
    for (x, part) in parts.iter().enumerate() {
        let e = eq_table(&bits[x].0);
        vals.push((0..part.cols.len()).fold(zero(), |a, j| a + e[j] * at[i + j]));
        i += part.cols.len();
    }
    tr.send(&vals);
    let mut claims = mosaic_claims(&sh, &bits, &rp, &vals);
    tr.grind(G_BOUNDARY);
    let lw = pc_hi_lw(&sh);
    let beta = tr.challenges(4 + lw.map_or(0, |l| l as usize) + 2);
    let (boundary, halt_ok) = boundary(&beta, n, lw, b)?;
    claims.extend(boundary);
    Ok(NextOut { claims, halt_ok })
}

/// K~(r_u, u′) for every u′ (README 5.2's succ, with succ(T − 1) = T − 1).
fn successors(r_u: &[K]) -> Vec<K> {
    let e = eq_table_par(r_u);
    let t = e.len();
    let mut k = vec![zero(); t];
    k[1..].copy_from_slice(&e[..t - 1]);
    k[t - 1] += e[t - 1];
    k
}

/// Jolt's verifier: the mirror of [`prove`]; `parts` is the parts' shape in μ's order (segment, component).
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, n: usize, parts: &[(Segment, Component)], inputs: &[Claim], b: &Boundary) -> Result<NextOut> {
    check_shape(parts)?;
    let (r_u, bits) = split_inputs(inputs, n, parts)?;
    tr.check_grind(0)?;
    let mu = tr.challenges(parts.len());
    let claim = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * bits[x].1);
    let (rp, fin) = verify_rounds(tr, claim, n, 2, G_ROUND)?;
    let vals = tr.recv(parts.len())?;
    let comb = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * vals[x]);
    if fin != succ_mle(&r_u, &rp) * comb {
        return Err(Error::Reject("next final check"));
    }
    let mut claims = mosaic_claims(parts, &bits, &rp, &vals);
    tr.check_grind(G_BOUNDARY)?;
    let lw = pc_hi_lw(parts);
    let beta = tr.challenges(4 + lw.map_or(0, |l| l as usize) + 2);
    let (boundary, halt_ok) = boundary(&beta, n, lw, b)?;
    claims.extend(boundary);
    Ok(NextOut { claims, halt_ok })
}
