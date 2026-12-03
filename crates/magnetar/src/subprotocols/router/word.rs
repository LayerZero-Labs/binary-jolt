//! The shift and load Routers' common driver (README 5.3, 5.4): an output claim
//!   y~(r_o, r_t) = sum_{t,h,m,x} eq(r_t, t) R(r_o, h, m, x) Q(t, h) W(t, x) E_m(t)
//! with Q the row's kind bits, W its source word and E the one-hot middle value (shift amount or
//! offset). The prover sends the small rounds (degree 2, h, m and x in the tensor's binding order),
//! the n cycle rounds (degree 4), then Q, W, E at the final point.

use super::tensor::Tensor;
use super::*;

/// A Router of this shape: its rows, tensor, output segment and outputs.
pub(super) trait WordRouter {
    type Row: Copy + PartialEq + Send + Sync;
    type Out;
    const OUTPUT: Segment;
    const TENSOR: Tensor;
    /// Timing spans: scatter, small rounds, cycle rounds.
    const SPANS: [&'static str; 3];
    /// The prover's refusal of a malformed input claim, and the verifier's final-identity rejection.
    const ERRORS: [&'static str; 2];
    /// A row's kind bits Q(t, .), middle value m and source word W(t, .).
    fn parts(row: &Self::Row) -> (u8, usize, u64);
    /// The outputs at the small point (eta, mu, xi: h, m, x) and r'_t, given Q, W, E there.
    fn out<C: RouterColumns + ?Sized>(cols: &C, eta: &[K], mu: &[K], xi: &[K], rt: Vec<K>, vals: [K; 3]) -> Self::Out;
}

pub(super) fn small_tables<R: WordRouter>(
    rows: &impl Rows<R::Row>, r_o: &[K], r_t: &[K], tail: &std::ops::Range<usize>,
) -> kernels::DenseProduct {
    let t = &R::TENSOR;
    let [_, vm, vx] = t.vars;
    let _ph = crate::runtime::measure::span(R::SPANS[0]);
    // Scattered in the layout x | m << vx | h << (vx + vm) (one cycle's writes adjacent).
    let w = scatter(
        rows,
        r_t,
        1 << t.small_vars(),
        |row, el, eh, w| {
            let (mut q, m, word) = R::parts(row);
            if q == 0 || word == 0 {
                return;
            }
            let e = el * eh;
            while q != 0 {
                let base = ((q.trailing_zeros() as usize) << vm | m) << vx;
                let mut x = word;
                while x != 0 {
                    w[base | x.trailing_zeros() as usize] += e;
                    x &= x - 1;
                }
                q &= q - 1;
            }
        },
        |k| t.index(k >> (vx + vm), (k >> vx) & ((1 << vm) - 1), k & ((1 << vx) - 1)),
        tail,
    );
    kernels::DenseProduct(t.contract(r_o), w)
}

/// Lookup tables evaluating the three multilinear factors of one row after the small rounds.
pub(super) fn factors<R: WordRouter>(small: &[K], selector_scale: K) -> impl Fn(&R::Row) -> [K; 3] {
    let (eta, mu, xi) = R::TENSOR.split(small);
    let mut kind = eq_table(eta);
    for v in &mut kind {
        *v *= selector_scale;
    }
    let (q, w, e) = (subset_sums(&kind), WordFold::at(xi), eq_table(mu));
    move |row| {
        let (kind, middle, word) = R::parts(row);
        [q[kind as usize], w.fold(word), e[middle]]
    }
}

pub(super) fn prove<R: WordRouter, P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(
    tr: &mut P,
    cols: &C,
    owned_rows: impl Rows<R::Row>,
    input: &Claim,
) -> Result<R::Out> {
    let n = log2_len(owned_rows.len());
    let (r_o, r_t) = check_point(input, R::OUTPUT, n).map_err(|_| Error::Witness(R::ERRORS[0]))?;
    let t = &R::TENSOR;
    let tail = rows_tail(&owned_rows);
    let kernels::DenseProduct(a, b) = small_tables::<R>(&owned_rows, r_o, r_t, &tail);
    let mut _ph = crate::runtime::measure::span(R::SPANS[1]);
    let (small, scale, w_final) = dense_rounds(tr, a, b, grind_bits(SMALL_ROUND_LOSS));
    _ph = crate::runtime::measure::span(R::SPANS[2]);
    let (eta, mu, xi) = t.split(&small);
    let (rt, vals) = cycle_rounds(
        tr,
        r_t,
        scale,
        owned_rows,
        factors::<R>(&small, one()),
        |r| R::parts(r).0 != 0,
        scale * w_final,
        grind_bits(WORD_CYCLE_LOSS),
        0,
        coeffs3,
        tail,
    )?;
    tr.send(&vals);
    Ok(R::out(cols, eta, mu, xi, rt, vals))
}

pub(super) fn verify<R: WordRouter, V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, input: &Claim) -> Result<R::Out> {
    let (r_o, r_t) = check_point(input, R::OUTPUT, n)?;
    let t = &R::TENSOR;
    let (small, claim) = verify_rounds(tr, input.value, t.small_vars(), 2, grind_bits(SMALL_ROUND_LOSS))?;
    let (rt, fin) = verify_rounds(tr, claim, n, 4, grind_bits(WORD_CYCLE_LOSS))?;
    let v = tr.recv(3)?;
    let (eta, mu, xi) = t.split(&small);
    if fin != eq_eval(r_t, &rt) * t.mle(r_o, eta, mu, xi) * v[0] * v[1] * v[2] {
        return Err(Error::Reject(R::ERRORS[1]));
    }
    Ok(R::out(cols, eta, mu, xi, rt, [v[0], v[1], v[2]]))
}
