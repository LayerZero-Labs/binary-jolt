use super::*;

/// Small variables h (2), x (7), a' (3), bound in this order.
pub const SMALL_VARS: usize = 12;

/// Samples (nu_t, nu_o) after grinding for loss n + 6, sends Inc~_ram(nu_t, nu_o), then proves
/// Inc_ram(nu_t, nu_o) = sum_{t,h,x,a'} eq(nu_t, t) g(t) R_st(nu_o, x, h, a') Q_st(t, h) X_st(t, x) E_a'(t):
/// 12 small rounds (degree 2), n cycle rounds (degree 5), then g, Q_st, ramrv, rv2, E.
pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<StoreRow>) -> Result<StoreOut> {
    let (nu, inc, prefix) = prove_prefix(tr, &owned_rows);
    let (rt, vals) = prove_cycles(tr, owned_rows, &nu, &prefix)?;
    tr.send(&vals);
    Ok(out(cols, &nu, &prefix.small, rt, inc, vals))
}

pub(super) fn prove_prefix<P: ProverTr + ?Sized>(tr: &mut P, rows: &impl Rows<StoreRow>) -> (Vec<K>, K, CyclePrefix) {
    let n = log2_len(rows.len());
    tr.grind(grind_bits(n as u64 + 6));
    let nu = tr.challenges(n + 6);
    let (nu_t, nu_o) = nu.split_at(n);
    let mut _ph = crate::runtime::measure::span("router.store.inc");
    let tail = rows_tail(rows);
    let inc = inc_eval(rows, nu_t, nu_o, &tail);
    _ph = crate::runtime::measure::span("router.store.scatter");
    tr.send(&[inc]);
    let w = scatter(
        rows,
        nu_t,
        1 << SMALL_VARS,
        |row, el, eh, w| {
            let mut q = row.q_st & 0xf;
            if !row.memory_access || q == 0 || (row.ramrv | row.rv2) == 0 {
                return;
            }
            let e = el * eh;
            let a = (row.offset & 7) as usize;
            while q != 0 {
                let base = (q.trailing_zeros() as usize) << 7 | a << 9;
                for (word, half) in [(row.ramrv, 0), (row.rv2, 64)] {
                    let mut x = word;
                    while x != 0 {
                        w[base | half | x.trailing_zeros() as usize] += e;
                        x &= x - 1;
                    }
                }
                q &= q - 1;
            }
        },
        // natural x | h << 7 | a << 9 (x < 64: ramrv, x >= 64: rv2) -> h | x << 2 | a << 9
        |k| (k >> 7 & 3) | (k & 127) << 2 | (k >> 9) << 9,
        &tail,
    );
    _ph = crate::runtime::measure::span("router.store.small");
    let (small, c, w_final) = dense_rounds(tr, tensor::STORE.contract(nu_o), w, grind_bits(SMALL_ROUND_LOSS));
    (nu, inc, CyclePrefix { small, scale: c, claim: c * w_final, tail })
}

pub(super) fn prove_cycles<P: ProverTr + ?Sized>(
    tr: &mut P, owned_rows: impl Rows<StoreRow>, nu: &[K], prefix: &CyclePrefix,
) -> Result<(Vec<K>, [K; 5])> {
    let (nu_t, _) = nu.split_at(log2_len(owned_rows.len()));
    let _ph = crate::runtime::measure::span("router.store.cycle");
    let small = &prefix.small;
    let (eta, xi, alpha) = (&small[..2], &small[2..9], &small[9..]);
    let q_of = subset_sums(&eq_table(eta));
    let x_of = WordFold::new(&eq_table(&xi[..6]));
    let e_of = eq_table(alpha);
    let (old, src) = (one() + xi[6], xi[6]);
    // Factors g, Q_st, X_st, E; ramrv at xi_0..5 is folded alongside. rv2 is not: X_st =
    // old ramrv + src rv2 at every cycle, so at r_t (multilinear extensions are linear)
    // rv2 = (X_st + old ramrv) / src, one table less to fold (src = xi_6 is zero only with
    // probability 2^-128, as for Gruen's tau).
    // xi_6 is a challenge: it is zero with probability 2^-128, and then the prover stops (there is
    // no internal-error variant; the witness is not at fault).
    let src_inv = jolt_algebra::Field::inverse(&src).ok_or(Error::Witness("store Router: zero xi_6"))?;
    let (rt, [g, q, x, e, rv]) = cycle_rounds(
        tr,
        nu_t,
        prefix.scale,
        owned_rows,
        |r: &StoreRow| {
            let (vr, v2) = (x_of.fold(r.ramrv), x_of.fold(r.rv2));
            [K::from_raw(r.memory_access as u128), q_of[(r.q_st & 0xf) as usize], old * vr + src * v2, e_of[(r.offset & 7) as usize], vr]
        },
        |r| r.memory_access,
        prefix.claim,
        grind_bits(STORE_CYCLE_LOSS),
        0,
        coeffs4,
        prefix.tail.clone(),
    )?;
    let r2 = (x + old * rv) * src_inv;
    let v = [g, q, rv, r2, e];
    Ok((rt, v))
}

pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize) -> Result<StoreOut> {
    tr.check_grind(grind_bits(n as u64 + 6))?;
    let nu = tr.challenges(n + 6);
    let (nu_t, nu_o) = nu.split_at(n);
    let inc = tr.recv(1)?[0];
    let (small, claim) = verify_rounds(tr, inc, SMALL_VARS, 2, grind_bits(SMALL_ROUND_LOSS))?;
    let (rt, fin) = verify_rounds(tr, claim, n, 5, grind_bits(STORE_CYCLE_LOSS))?;
    let v = tr.recv(5)?;
    if fin != terminal(nu_o, nu_t, &small, &rt, &v) {
        return Err(Error::Reject("store Router final identity"));
    }
    Ok(out(cols, &nu, &small, rt, inc, [v[0], v[1], v[2], v[3], v[4]]))
}

/// Inc~_ram(nu_t, nu_o) = sum_t eq(nu_t, t) sum_o eq(nu_o, o) Inc_ram(o, t).
fn inc_eval(rows: &impl Rows<StoreRow>, nu_t: &[K], nu_o: &[K], tail: &std::ops::Range<usize>) -> K {
    let split = nu_t.len() / 2;
    let (e_lo, e_hi) = (eq_table(&nu_t[..split]), eq_table(&nu_t[split..]));
    let bytes = WordFold::new(&eq_table(nu_o));
    let lo_len = e_lo.len();
    // Padding-aware: the tail blocks add the tail row's Inc_ram times their eq mass.
    let hole = crate::subprotocols::sumcheck::tail::hole_blocks(e_hi.len(), lo_len, tail);
    let tail_inc = if hole.is_empty() { zero() } else { crate::subprotocols::sumcheck::tail::hole_mass(&e_hi, hole.clone()) * bytes.fold(rows.get(tail.start).inc_ram) };
    tail_inc
        + e_hi
            .par_iter()
            .enumerate()
            .filter(|(hi, _)| !hole.contains(hi))
            .map(|(hi, &eh)| {
            let mut acc = zero();
            for (j, &el) in e_lo.iter().enumerate() {
                let row = rows.get(hi * lo_len + j);
                if row.inc_ram != 0 {
                    acc += el * bytes.fold(row.inc_ram);
                }
            }
            eh * acc
        })
        .reduce(zero, |a, b| a + b)
}

pub(super) fn terminal(nu_o: &[K], nu_t: &[K], small: &[K], rt: &[K], v: &[K]) -> K {
    let (eta, xi, alpha) = (&small[..2], &small[2..9], &small[9..]);
    // X~_st(r'_t, xi) = (1 + xi_6) ramrv~ + xi_6 rv2~.
    let x = (one() + xi[6]) * v[2] + xi[6] * v[3];
    eq_eval(nu_t, rt) * store_mle(nu_o, xi, eta, alpha) * v[0] * v[1] * x * v[4]
}

pub(super) fn out<C: RouterColumns + ?Sized>(cols: &C, nu: &[K], small: &[K], rt: Vec<K>, inc: K, [g, q, rv, r2, e]: [K; 5]) -> StoreOut {
    let n = rt.len();
    let (nu_t, nu_o) = nu.split_at(n);
    let (eta, xi, alpha) = (&small[..2], &small[2..9], &small[9..]);
    StoreOut {
        inc_ram: Claim { poly: Poly::Committed(Component::IncRam), point: cat(nu_o, nu_t), value: inc },
        memory_access: cols.column_claim(cols.memory_access(), &rt, g),
        q_st: Claim { poly: Poly::Virtual(Segment::QSt), point: cat(eta, &rt), value: q },
        ramrv: Claim { poly: Poly::Virtual(Segment::RamRv), point: cat(&xi[..6], &rt), value: rv },
        rv2: Claim { poly: Poly::Virtual(Segment::Rv2), point: cat(&xi[..6], &rt), value: r2 },
        offset: EqAddrClaim { bits: cols.offset().to_vec(), rho: alpha.to_vec(), point: rt, value: e },
    }
}
