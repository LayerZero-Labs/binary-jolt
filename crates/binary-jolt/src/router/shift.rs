use super::*;

/// Small variables h (3), s (6), i (6), bound in this order.
pub const SMALL_VARS: usize = 15;

/// Proves rx~(r_o, r_t) = sum_{t,h,s,i} eq(r_t, t) R_sh(r_o, h, s, i) Q_kind(t, h) XA(t, i) E_s(t).
/// Sends the 15 small rounds (degree 2), the n cycle rounds (degree 4), then Q, XA, E at the
/// final point.
pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(
    tr: &mut P,
    cols: &C,
    owned_rows: impl Rows<ShiftRow>,
    input: &Claim,
) -> Result<ShiftOut> {
    let n = log2_len(owned_rows.len());
    let (r_o, r_t) = check_point(input, Segment::Rx, n).map_err(|_| Error::Witness("shift input claim shape"))?;
    let prefix = prove_prefix(tr, &owned_rows, r_o, r_t);
    let (rt, vals) = prove_cycles(tr, owned_rows, r_t, &prefix)?;
    tr.send(&vals);
    Ok(out(cols, &prefix.small, rt, vals))
}

pub(super) fn prove_prefix<P: ProverTr + ?Sized>(tr: &mut P, rows: &impl Rows<ShiftRow>, r_o: &[K], r_t: &[K]) -> CyclePrefix {
    let mut _ph = crate::timing::span("router.shift.scatter");
    let tail = rows_tail(rows);
    let w = scatter(
        rows,
        r_t,
        1 << SMALL_VARS,
        |row, el, eh, w| {
            if row.q_kind == 0 || row.xa == 0 {
                return;
            }
            let e = el * eh;
            let s = (row.amount & 63) as usize;
            let mut q = row.q_kind;
            while q != 0 {
                let base = s << 6 | (q.trailing_zeros() as usize) << 12;
                let mut x = row.xa;
                while x != 0 {
                    w[base | x.trailing_zeros() as usize] += e;
                    x &= x - 1;
                }
                q &= q - 1;
            }
        },
        // natural i | s << 6 | h << 12 -> h | s << 3 | i << 9
        |k| k >> 12 | (k >> 6 & 63) << 3 | (k & 63) << 9,
        &tail,
    );
    _ph = crate::timing::span("router.shift.small");
    let (small, c, w_final) = dense_rounds(tr, tensor::SHIFT.contract(r_o), w, grind_bits(SMALL_ROUND_LOSS));
    CyclePrefix { small, scale: c, claim: c * w_final, tail }
}

pub(super) fn prove_cycles<P: ProverTr + ?Sized>(
    tr: &mut P, owned_rows: impl Rows<ShiftRow>, r_t: &[K], prefix: &CyclePrefix,
) -> Result<(Vec<K>, [K; 3])> {
    let _ph = crate::timing::span("router.shift.cycle");
    let small = &prefix.small;
    let (eta, sigma, iota) = (&small[..3], &small[3..9], &small[9..]);
    let q_of = subset_sums(&eq_table(eta));
    let x_of = WordFold::new(&eq_table(iota));
    let e_of = eq_table(sigma);
    let (rt, [q, xa, e]) = cycle_rounds(
        tr,
        r_t,
        prefix.scale,
        owned_rows,
        |r: &ShiftRow| [q_of[r.q_kind as usize], x_of.fold(r.xa), e_of[(r.amount & 63) as usize]],
        |r| r.q_kind != 0,
        prefix.claim,
        grind_bits(SHIFT_CYCLE_LOSS),
        coeffs3,
        prefix.tail.clone(),
    )?;
    Ok((rt, [q, xa, e]))
}

/// [`verify`] over the kind set `kinds`.
pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(
    tr: &mut V,
    cols: &C,
    n: usize,
    input: &Claim,
) -> Result<ShiftOut> {
    let (r_o, r_t) = check_point(input, Segment::Rx, n)?;
    let (small, claim) = verify_rounds(tr, input.value, SMALL_VARS, 2, grind_bits(SMALL_ROUND_LOSS))?;
    let (rt, fin) = verify_rounds(tr, claim, n, 4, grind_bits(SHIFT_CYCLE_LOSS))?;
    let v = tr.recv(3)?;
    if fin != terminal(r_o, r_t, &small, &rt, &v) {
        return Err(Error::Reject("shift Router final identity"));
    }
    Ok(out(cols, &small, rt, [v[0], v[1], v[2]]))
}

pub(super) fn terminal(r_o: &[K], r_t: &[K], small: &[K], rt: &[K], v: &[K]) -> K {
    let (eta, sigma, iota) = (&small[..3], &small[3..9], &small[9..]);
    eq_eval(r_t, rt) * shift_mle(r_o, eta, sigma, iota) * v[0] * v[1] * v[2]
}

pub(super) fn out<C: RouterColumns + ?Sized>(cols: &C, small: &[K], rt: Vec<K>, [q, xa, e]: [K; 3]) -> ShiftOut {
    let (eta, sigma, iota) = (&small[..3], &small[3..9], &small[9..]);
    ShiftOut {
        q_kind: Claim { poly: Poly::Virtual(Segment::QKind), point: cat(eta, &rt), value: q },
        xa: Claim { poly: Poly::Virtual(Segment::Xa), point: cat(iota, &rt), value: xa },
        amount: EqAddrClaim { bits: cols.amount().to_vec(), rho: sigma.to_vec(), point: rt, value: e },
    }
}
