use super::*;

/// Small variables h (3), x (6), a' (3), bound in this order.
pub const SMALL_VARS: usize = 12;

/// Proves ly~(r_o, r_t) = sum_{t,h,x,a'} eq(r_t, t) R_ld(r_o, x, h, a') Q_ld(t, h) ramrv(t, x) E_a'(t).
/// Sends the 12 small rounds (degree 2), the n cycle rounds (degree 4), then Q_ld, ramrv, E.
pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<LoadRow>, input: &Claim) -> Result<LoadOut> {
    let n = log2_len(owned_rows.len());
    let (r_o, r_t) = check_point(input, Segment::Ly, n).map_err(|_| Error::Witness("load input claim shape"))?;
    let prefix = prove_prefix(tr, &owned_rows, r_o, r_t);
    let (rt, vals) = prove_cycles(tr, owned_rows, r_t, &prefix)?;
    tr.send(&vals);
    Ok(out(cols, &prefix.small, rt, vals))
}

pub(super) fn prove_prefix<P: ProverTr + ?Sized>(tr: &mut P, rows: &impl Rows<LoadRow>, r_o: &[K], r_t: &[K]) -> CyclePrefix {
    let mut _ph = crate::timing::span("router.load.scatter");
    let tail = rows_tail(rows);
    let w = scatter(
        rows,
        r_t,
        1 << SMALL_VARS,
        |row, el, eh, w| {
            let mut q = row.q_ld & 0x7f;
            if q == 0 || row.ramrv == 0 {
                return;
            }
            let e = el * eh;
            let a = (row.offset & 7) as usize;
            while q != 0 {
                let base = (q.trailing_zeros() as usize) << 6 | a << 9;
                let mut x = row.ramrv;
                while x != 0 {
                    w[base | x.trailing_zeros() as usize] += e;
                    x &= x - 1;
                }
                q &= q - 1;
            }
        },
        // natural x | h << 6 | a << 9 -> h | x << 3 | a << 9
        |k| (k >> 6 & 7) | (k & 63) << 3 | (k >> 9) << 9,
        &tail,
    );
    _ph = crate::timing::span("router.load.small");
    let (small, c, w_final) = dense_rounds(tr, tensor::LOAD.contract(r_o), w, grind_bits(SMALL_ROUND_LOSS));
    CyclePrefix { small, scale: c, claim: c * w_final, tail }
}

pub(super) fn prove_cycles<P: ProverTr + ?Sized>(
    tr: &mut P, owned_rows: impl Rows<LoadRow>, r_t: &[K], prefix: &CyclePrefix,
) -> Result<(Vec<K>, [K; 3])> {
    let _ph = crate::timing::span("router.load.cycle");
    let small = &prefix.small;
    let (eta, xi, alpha) = (&small[..3], &small[3..9], &small[9..]);
    let q_of = subset_sums(&eq_table(eta));
    let x_of = WordFold::new(&eq_table(xi));
    let e_of = eq_table(alpha);
    let (rt, [q, x, e]) = cycle_rounds(
        tr,
        r_t,
        prefix.scale,
        owned_rows,
        |r: &LoadRow| [q_of[(r.q_ld & 0x7f) as usize], x_of.fold(r.ramrv), e_of[(r.offset & 7) as usize]],
        |r| r.q_ld & 0x7f != 0,
        prefix.claim,
        grind_bits(LOAD_CYCLE_LOSS),
        coeffs3,
        prefix.tail.clone(),
    )?;
    Ok((rt, [q, x, e]))
}

pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, input: &Claim) -> Result<LoadOut> {
    let (r_o, r_t) = check_point(input, Segment::Ly, n)?;
    let (small, claim) = verify_rounds(tr, input.value, SMALL_VARS, 2, grind_bits(SMALL_ROUND_LOSS))?;
    let (rt, fin) = verify_rounds(tr, claim, n, 4, grind_bits(LOAD_CYCLE_LOSS))?;
    let v = tr.recv(3)?;
    if fin != terminal(r_o, r_t, &small, &rt, &v) {
        return Err(Error::Reject("load Router final identity"));
    }
    Ok(out(cols, &small, rt, [v[0], v[1], v[2]]))
}

pub(super) fn terminal(r_o: &[K], r_t: &[K], small: &[K], rt: &[K], v: &[K]) -> K {
    let (eta, xi, alpha) = (&small[..3], &small[3..9], &small[9..]);
    eq_eval(r_t, rt) * load_mle(r_o, xi, eta, alpha) * v[0] * v[1] * v[2]
}

pub(super) fn out<C: RouterColumns + ?Sized>(cols: &C, small: &[K], rt: Vec<K>, [q, x, e]: [K; 3]) -> LoadOut {
    let (eta, xi, alpha) = (&small[..3], &small[3..9], &small[9..]);
    LoadOut {
        q_ld: Claim { poly: Poly::Virtual(Segment::QLd), point: cat(eta, &rt), value: q },
        ramrv: Claim { poly: Poly::Virtual(Segment::RamRv), point: cat(xi, &rt), value: x },
        offset: EqAddrClaim { bits: cols.offset().to_vec(), rho: alpha.to_vec(), point: rt, value: e },
    }
}
