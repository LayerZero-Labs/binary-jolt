//! The verifier of a lockstep batch of trees.

use super::*;

/// Verify the layers and leaf openings of trees sharing the same cycle variables.
pub(super) fn verify_steps<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], root: Option<&RootWeight>) -> Result<Vec<Claim>> {
    let (dds, n) = check_lockstep(claims)?;
    if n == 0 {
        return Err(Error::Reject("product tree claim arity"));
    }
    let dd_log = dds[0];
    let mut points: Vec<Vec<K>> = claims.iter().map(|c| c.point.clone()).collect();
    let mut vals: Vec<K> = claims.iter().map(|c| c.value).collect();
    let mut out = Vec::new();
    for s in 0..dd_log {
        let done = finished(&dds, s);
        if !done.is_empty() {
            verify_leaves(tr, map, &claims[done.clone()], &points[done.clone()], &vals[done.clone()], s, &mut out)?;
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
    verify_leaves(tr, map, &claims[done.clone()], &points[done.clone()], &vals[done.clone()], dd_log, &mut out)?;
    Ok(out)
}

/// Authenticate every finished root against its own leaf equation, reusing openings only at this depth.
fn verify_leaves<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim], points: &[Vec<K>], vals: &[K], depth: usize, out: &mut Vec<Claim>) -> Result<()> {
    let cycle = &points[0][depth..];
    debug_assert!(points.iter().all(|p| &p[depth..] == cycle));
    for group in leaf_groups(claims) {
        let bits = &claims[group[0]].bits;
        let a = tr.recv(bits.len())?;
        for i in group {
            let c = &claims[i];
            let mut leaf = zero();
            for (t, e) in eq_table(&points[i][..depth]).into_iter().enumerate() {
                leaf += e * if t < bits.len() { one() + c.rho[t] + a[t] } else { one() };
            }
            if leaf != vals[i] {
                return Err(Error::Reject("product tree leaf opening"));
            }
        }
        out.extend(bits.iter().zip(a).map(|(&z, v)| map.column_claim(z, cycle, v)));
    }
    Ok(())
}
