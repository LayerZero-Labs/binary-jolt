//! Successor reduction and guest entry and halt checks (J5.7, J9.1).

use crate::zkvm::columns::Component;
use crate::field::eq::eq_table;
use crate::protocol::*;
use crate::zkvm::witness::Planes;

mod stream;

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
/// (one site, 2 grinding bits) and the boundary claims.
///
/// The rounds (`stream`) read the planes twice and keep no T-entry table: the first three messages come from 16
/// eq-weighted residue sums of d, the rest from d and K bound at the first three challenges (T/8 entries, up to
/// Next's halted tail, which enters in closed form). The messages are those of the dense rounds.
pub fn prove<P: ProverTr + ?Sized>(
    tr: &mut P,
    planes: &Planes,
    n: usize,
    parts: &[Part],
    inputs: &[Claim],
    b: &Boundary,
) -> Result<NextOut> {
    prove_lv(tr, planes, n, parts, inputs, b, stream::lo_vars(n))
}

/// [`prove`] with the split eq tables' low variables `lv` (3 ..= n − 3).
fn prove_lv<P: ProverTr + ?Sized>(
    tr: &mut P,
    planes: &Planes,
    n: usize,
    parts: &[Part],
    inputs: &[Claim],
    b: &Boundary,
    lv: usize,
) -> Result<NextOut> {
    let sh = shape(parts);
    check_shape(&sh)?;
    if parts
        .iter()
        .any(|p| p.cols.len() != 1 << p.comp.log_width())
    {
        return Err(Error::Witness("next part columns"));
    }
    if n < 6 || planes.words << 6 != 1usize << n {
        return Err(Error::Witness("next cycle count"));
    }
    let (r_u, bits) = split_inputs(inputs, n, &sh)?;
    tr.grind(0);
    let mu = tr.challenges(parts.len());
    let _sp = crate::runtime::measure::span("next.sumcheck");
    // d = Σ_c w_c z_c with w = μ_X eq(r_bX, j) on column j of part X.
    let (cols, w): (Vec<usize>, Vec<K>) = parts
        .iter()
        .zip(&bits)
        .zip(&mu)
        .flat_map(|((part, (b, _)), &m)| {
            part.cols
                .iter()
                .copied()
                .zip(eq_table(b))
                .map(move |(z, e)| (z, m * e))
        })
        .unzip();
    let claim = (0..parts.len()).fold(zero(), |a, x| a + mu[x] * bits[x].1);
    let rp = stream::rounds(tr, planes, n, &cols, &w, &r_u, claim, G_ROUND, lv);
    drop(_sp);
    let _sp = crate::runtime::measure::span("next.values");
    let at = crate::subprotocols::spartan::kernels::columns_at(planes, &cols, &rp);
    drop(_sp);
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

/// The dense prover the streaming rounds replace: a T-entry d and K~(r_u, ·), `dense_product_rounds`.
#[cfg(test)]
fn prove_reference<P: ProverTr + ?Sized>(tr: &mut P, planes: &Planes, n: usize, parts: &[Part], inputs: &[Claim], b: &Boundary) -> Result<NextOut> {
    use rayon::prelude::*;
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
    let (rp, _, _, _) = crate::subprotocols::sumcheck::dense_product_rounds(tr, kt, d, claim, n, G_ROUND);
    let all: Vec<usize> = parts.iter().flat_map(|p| p.cols.iter().copied()).collect();
    let at = crate::subprotocols::spartan::kernels::columns_at(planes, &all, &rp);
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
#[cfg(test)]
fn successors(r_u: &[K]) -> Vec<K> {
    let e = crate::field::eq::eq_table_par(r_u);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::witness::inherit_dense_passes;

    /// Columns of the fixture planes and the parts' columns among them.
    const Z: usize = 64;

    fn parts(w_hi: usize) -> Vec<Part> {
        parts_for_columns(
            (0..16).collect(),
            (16..16 + w_hi).collect(),
            (40..44).collect(),
            vec![50],
        )
    }

    fn next_cols(parts: &[Part]) -> Vec<usize> {
        parts.iter().flat_map(|p| p.cols.iter().copied()).collect()
    }

    /// The trace shapes of the A/B: random words, then a halted tail of Next's columns from chunk `from` (each column
    /// a constant 0 or all-ones word), optionally changed in the last chunk.
    #[derive(Clone, Copy, Debug)]
    enum Shape {
        Random,
        Tail(usize),
        /// The tail, and the last chunk's Next words changed to other random words (no Next tail).
        TailLastMixed(usize),
        /// The tail, and the last chunk's Next words other uniform words (the Next tail is the last chunk only).
        TailLastOther(usize),
        /// The tail, and the last chunk changed in a column Next does not read (its tail is unchanged).
        TailLastUnrelated(usize),
        /// The tail, with the chunk before it half halted (its high 32 cycles hold the tail's bits).
        TailHalfChunk(usize),
    }

    fn planes(n: usize, seed: u64, shape: Shape, cols: &[usize]) -> Planes {
        let words = (1usize << n) / 64;
        let mut rng = TestRng(seed);
        let mut data: Vec<u64> = (0..Z * words).map(|_| rng.next_u64()).collect();
        let uniform: Vec<u64> = cols
            .iter()
            .map(|_| if rng.next_u64() & 1 == 1 { u64::MAX } else { 0 })
            .collect();
        let from = match shape {
            Shape::Random => return Planes::dense(Z, words, data),
            Shape::Tail(f)
            | Shape::TailLastMixed(f)
            | Shape::TailLastOther(f)
            | Shape::TailLastUnrelated(f)
            | Shape::TailHalfChunk(f) => f.min(words),
        };
        for w in from..words {
            for (&y, &u) in cols.iter().zip(&uniform) {
                data[w * Z + y] = u;
            }
        }
        let last = (words - 1) * Z;
        match shape {
            Shape::TailLastMixed(_) => cols.iter().for_each(|&y| data[last + y] = rng.next_u64()),
            Shape::TailLastOther(_) => cols
                .iter()
                .for_each(|&y| data[last + y] = if rng.next_u64() & 1 == 1 { u64::MAX } else { 0 }),
            Shape::TailLastUnrelated(_) => data[last + 63] ^= 1 << 17,
            Shape::TailHalfChunk(f) if f >= 1 && f <= words => {
                for (&y, &u) in cols.iter().zip(&uniform) {
                    let x = &mut data[(f - 1) * Z + y];
                    *x = (*x & 0xffff_ffff) | (u & !0xffff_ffff);
                }
            }
            _ => {}
        }
        Planes::dense(Z, words, data)
    }

    fn inputs(parts: &[Part], r_u: &[K], rng: &mut TestRng) -> Vec<Claim> {
        parts
            .iter()
            .map(|p| Claim {
                poly: Poly::Virtual(p.seg),
                point: [rng.ks(p.cols.len().trailing_zeros() as usize), r_u.to_vec()].concat(),
                value: rng.k(),
            })
            .collect()
    }

    /// The streaming prover against the dense one: the same NARG bytes and the same claims.
    fn check(planes: &Planes, n: usize, w_hi: usize, lv: usize, r_u: Option<Vec<K>>, seed: u64) {
        let parts = parts(w_hi);
        let mut rng = TestRng(seed);
        let r_u = r_u.unwrap_or_else(|| rng.ks(n));
        let inputs = inputs(&parts, &r_u, &mut rng);
        let b = Boundary {
            entry: 0x1234,
            halt_ok_col: 59,
        };
        let mut pr = jt::prover(b"next-ab");
        let want = prove_reference(&mut pr, planes, n, &parts, &inputs, &b).unwrap();
        let mut pn = jt::prover(b"next-ab");
        let got = prove_lv(&mut pn, planes, n, &parts, &inputs, &b, lv).unwrap();
        assert_eq!(pn.narg(), pr.narg(), "n {n} w_hi {w_hi} lv {lv}");
        assert_eq!(got, want, "n {n} w_hi {w_hi} lv {lv}");
    }

    #[test]
    fn streaming_rounds_send_the_dense_rounds_bytes() {
        for n in 6..=12 {
            let words = (1usize << n) / 64;
            let mut froms = vec![0, 1, words / 2, words.saturating_sub(2), words - 1, words];
            froms.dedup();
            for (s, w_hi) in [0usize, 1, 4, 16].into_iter().enumerate() {
                let cols = next_cols(&parts(w_hi));
                let seed = 1000 * n as u64 + s as u64;
                let mut shapes = vec![Shape::Random];
                for &f in &froms {
                    shapes.extend([
                        Shape::Tail(f),
                        Shape::TailLastMixed(f),
                        Shape::TailLastOther(f),
                        Shape::TailLastUnrelated(f),
                        Shape::TailHalfChunk(f),
                    ]);
                }
                for (k, &shape) in shapes.iter().enumerate() {
                    let pl = planes(n, seed + 17 * k as u64, shape, &cols);
                    let lvs: Vec<usize> = [3, 4, stream::lo_vars(n), n - 3]
                        .into_iter()
                        .filter(|&l| l <= n - 3)
                        .collect();
                    for lv in lvs {
                        check(&pl, n, w_hi, lv, None, seed + k as u64);
                    }
                }
            }
        }
    }

    #[test]
    fn streaming_rounds_at_larger_traces_and_without_padding_awareness() {
        for (n, w_hi) in [(14usize, 2usize), (15, 8)] {
            let cols = next_cols(&parts(w_hi));
            let words = (1usize << n) / 64;
            for (k, shape) in [
                Shape::Random,
                Shape::Tail(words / 3),
                Shape::Tail(1),
                Shape::TailHalfChunk(words - 5),
            ]
            .into_iter()
            .enumerate()
            {
                let pl = planes(n, 77 + k as u64, shape, &cols);
                check(&pl, n, w_hi, stream::lo_vars(n), None, 5 + k as u64);
                check(&pl, n, w_hi, 4, None, 6 + k as u64);
                inherit_dense_passes(true, || {
                    check(&pl, n, w_hi, stream::lo_vars(n), None, 7 + k as u64)
                });
            }
        }
    }

    /// Single bits where the split tables meet: the last cycle's wrap (r_u all ones, a bit at T − 2: the dense kernel
    /// is supported at T − 1 only), the first group of the second chunk and of the second block, a block's last group.
    #[test]
    fn single_bits_at_the_seams() {
        for n in [6usize, 9, 11] {
            let words = (1usize << n) / 64;
            let t = 1usize << n;
            let parts = parts(4);
            let cols = next_cols(&parts);
            for lv in [3usize, 4].into_iter().filter(|&l| l <= n - 3) {
                let block = 8usize << lv;
                for cycle in [
                    t - 2,
                    t - 1,
                    t - 8,
                    64,
                    block,
                    block - 8,
                    block + 7,
                    8 * 9 + 3,
                ] {
                    if cycle >= t {
                        continue;
                    }
                    for &col in &[cols[0], cols[17], cols[cols.len() - 1]] {
                        for tail_from in [words, words - 1] {
                            let mut data = vec![0u64; Z * words];
                            data[(cycle / 64) * Z + col] |= 1 << (cycle % 64);
                            if tail_from < words && cycle / 64 >= tail_from {
                                continue;
                            }
                            let pl = Planes::dense(Z, words, data);
                            check(&pl, n, 4, lv, Some(vec![one(); n]), cycle as u64);
                            check(&pl, n, 4, lv, None, cycle as u64 + 1);
                        }
                    }
                }
            }
        }
    }

    /// Honest inputs: the verifier accepts the streaming prover's proof (the A/B above covers the bytes).
    #[test]
    fn the_verifier_accepts_the_streaming_proof() {
        let (n, w_hi) = (10usize, 4usize);
        let parts = parts(w_hi);
        let cols = next_cols(&parts);
        let words = (1usize << n) / 64;
        let pl = planes(n, 3, Shape::Tail(words / 2), &cols);
        let t = 1usize << n;
        let mut rng = TestRng(9);
        let r_u = rng.ks(n);
        let inputs: Vec<Claim> = parts
            .iter()
            .map(|p| {
                let tab: Vec<K> = (0..t)
                    .flat_map(|u| {
                        let s = if u + 1 < t { u + 1 } else { u };
                        p.cols.iter().map(move |&z| (z, s)).collect::<Vec<_>>()
                    })
                    .map(|(z, s)| K::from_raw((pl.word(z, s / 64) >> (s % 64) & 1) as u128))
                    .collect();
                let point = [rng.ks(p.cols.len().trailing_zeros() as usize), r_u.clone()].concat();
                Claim {
                    poly: Poly::Virtual(p.seg),
                    point: point.clone(),
                    value: mle(&tab, &point),
                }
            })
            .collect();
        let b = Boundary {
            entry: 0x1234,
            halt_ok_col: 59,
        };
        let mut p = jt::prover(b"next-honest");
        let pout = prove(&mut p, &pl, n, &parts, &inputs, &b).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"next-honest", &narg);
        let vout = verify(&mut v, n, &shape(&parts), &inputs, &b).unwrap();
        v.finish().unwrap();
        assert_eq!(pout, vout);
    }
}
