//! The verifier of a lockstep batch of trees.

use super::*;

/// Verify the layers and leaf openings of trees sharing the same cycle variables.
pub(super) fn verify_steps<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], root: Option<&RootWeight>, shared: bool) -> Result<Vec<Claim>> {
    let (dds, n) = check_lockstep(claims)?;
    if n == 0 {
        return Err(Error::Reject("product tree claim arity"));
    }
    let dd_log = dds[0];
    let mut points: Vec<Vec<K>> = claims.iter().map(|c| c.point.clone()).collect();
    let mut vals: Vec<K> = claims.iter().map(|c| c.value).collect();
    let mut out = Vec::new();
    let mut once: Option<Vec<K>> = None;
    for s in 0..dd_log {
        let done = finished(&dds, s);
        if !done.is_empty() {
            verify_leaves(tr, map, &claims[done.clone()], &points[done.clone()], &vals[done.clone()], &dds[done.clone()], shared, &mut once, &mut out)?;
        }
        let k = done.start;
        tr.check_grind(0)?;
        let gamma = tr.challenges(k);
        let claim = gamma.iter().zip(&vals).fold(zero(), |a, (&g, &v)| a + g * v);
        let (r, fin) = verify_rounds(tr, claim, s + n, 3, G_ROUND)?;
        let msg = tr.recv(2 * k)?;
        let weight = |j: usize| match root {
            Some(w) if s == 0 => w.eval(&r),
            _ => eq_eval(&points[j], &r),
        };
        let expect = (0..k).fold(zero(), |a, j| a + gamma[j] * weight(j) * msg[2 * j] * msg[2 * j + 1]);
        if fin != expect {
            return Err(Error::Reject("product tree layer"));
        }
        tr.check_grind(G_SIGMA)?;
        let sigma = tr.challenges(k);
        for j in 0..k {
            vals[j] = (one() + sigma[j]) * msg[2 * j] + sigma[j] * msg[2 * j + 1];
            let mut p = vec![sigma[j]];
            p.extend_from_slice(&r);
            points[j] = p;
        }
    }
    let done = finished(&dds, dd_log);
    verify_leaves(tr, map, &claims[done.clone()], &points[done.clone()], &vals[done.clone()], &dds[done], shared, &mut once, &mut out)?;
    Ok(out)
}

/// The leaf openings of finished trees (README 5.0): each tree's leaf values, checked against its last claim.
#[allow(clippy::too_many_arguments)]
fn verify_leaves<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], points: &[Vec<K>], vals: &[K], dds: &[usize], shared: bool, once: &mut Option<Vec<K>>, out: &mut Vec<Claim>) -> Result<()> {
    for (((c, point), &val), &dd) in claims.iter().zip(points).zip(vals).zip(dds) {
        let d = c.bits.len();
        let fresh = once.is_none();
        let a = match once.as_ref() {
            Some(a) => a.clone(),
            None => tr.recv(d)?,
        };
        let (r_idx, rho2) = point.split_at(dd);
        let e = eq_table(r_idx);
        let mut leaf = zero();
        for (t, &et) in e.iter().enumerate() {
            leaf += et * if t < d { one() + c.rho[t] + a[t] } else { one() };
        }
        if leaf != val {
            return Err(Error::Reject("product tree leaf opening"));
        }
        if fresh {
            for (&z, &v) in c.bits.iter().zip(&a) {
                out.push(map.column_claim(z, rho2, v));
            }
            if shared {
                *once = Some(a);
            }
        }
    }
    Ok(())
}
