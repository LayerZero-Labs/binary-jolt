//! Merge claims on the same RA function (same bits and rho) at different cycle points into one claim before the
//! trees: one degree-2 sumcheck over u of W(u) RA(u), W = sum_c g_c eq(r_c, u) (g_0 = 1), ending at r*; the prover
//! sends RA~(r*).

use super::*;

fn same_function(a: &EqAddrClaim, b: &EqAddrClaim) -> bool {
    a.bits == b.bits && a.rho == b.rho
}

/// Group indices of claims on the same function, first-occurrence order. Rejects an empty list,
/// rho not as long as the bits, and a group whose cycle points differ in length.
fn merge_groups(claims: &[EqAddrClaim]) -> Result<Vec<Vec<usize>>> {
    if claims.is_empty() {
        return Err(Error::Reject("tree merge claim list empty"));
    }
    if claims.iter().any(|c| c.rho.len() != c.bits.len()) {
        return Err(Error::Reject("tree merge claim arity"));
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, c) in claims.iter().enumerate() {
        match groups.iter_mut().find(|g| same_function(&claims[g[0]], c)) {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    if groups.iter().any(|g| g.iter().any(|&i| claims[i].point.len() != claims[g[0]].point.len())) {
        return Err(Error::Reject("tree merge cycle arity"));
    }
    Ok(groups)
}

/// RA_rho(a) = prod_t eq(rho_t, a_t) via 8-bit chunk product tables.
struct RaTables {
    chunks: Vec<Vec<K>>,
}

impl RaTables {
    pub(super) fn new(rho: &[K]) -> Self {
        let d = rho.len();
        RaTables { chunks: (0..d.div_ceil(8)).map(|c| gate_tables_at(rho, d, 8 * c, (d - 8 * c).min(8))).collect() }
    }

    #[inline]
    pub(super) fn at(&self, a: u32) -> K {
        let v = |c: usize| self.chunks[c][((a >> (8 * c)) as usize) & (self.chunks[c].len() - 1)];
        match self.chunks.len() {
            0 => one(),
            len => (1..len).fold(v(0), |p, c| p * v(c)),
        }
    }
}

const G_MERGE: u32 = 1; // degree 2: loss 2

/// Merge sumcheck per group: sum_c g_c eq(r_c, u) RA(u) (degree 2), one batch instance per claim
/// sharing the single table RA; the first round streams RA from the addresses.
pub fn merge_prove<P: ProverTr>(tr: &mut P, planes: &Planes, claims: &[EqAddrClaim]) -> Result<Vec<EqAddrClaim>> {
    let mut out = Vec::new();
    for g in merge_groups(claims)? {
        if g.len() == 1 {
            out.push(claims[g[0]].clone());
            continue;
        }
        let _sp = crate::runtime::measure::span("tree.merge");
        tr.grind(0);
        let gm = tr.challenges(g.len() - 1);
        let n = claims[g[0]].point.len();
        let first = &claims[g[0]];
        let addr = addresses(planes, &first.bits);
        let ra = RaTables::new(&first.rho);
        // RA at address 0 (every cycle without a memory access), computed once.
        let ra0 = ra.at(0);
        let ra_at = |a: u32| if a == 0 { ra0 } else { ra.at(a) };
        let mut insts: Vec<crate::subprotocols::sumcheck::ProductInst> = g
            .iter()
            .enumerate()
            .map(|(c, &i)| crate::subprotocols::sumcheck::ProductInst { tau: claims[i].point.clone(), coef: if c == 0 { one() } else { gm[c - 1] }, claim: claims[i].value, pi: one(), prods: vec![], lin: vec![0] })
            .collect();
        let ni = insts.len();
        let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[1..]).collect();
        // Padding-aware: the cycle pairs of the planes' tail chunks.
        let tail = planes.tail_chunks();
        let tail2 = 32 * tail.start..32 * tail.end;
        let fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
            for (k, row) in out.chunks_exact_mut(ni).enumerate() {
                row.fill(ra_at(addr[2 * (j0 + k)]));
            }
        };
        let q = tail_eq_pass(&rests, 1, 1 << (n - 1), &tail2, fill);
        let r0 = gruen_round(tr, &mut insts, 0, &q, G_MERGE)?;
        let mut batch = crate::subprotocols::sumcheck::ProductBatch::produce(
            1,
            n - 1,
            insts,
            1,
            (Vec::new(), Vec::new()),
            |p0, rows| {
                for (k, o) in rows.iter_mut().enumerate() {
                    let i = p0 + k;
                    // Equal addresses bind to their common value.
                    let a0 = ra_at(addr[2 * i]);
                    *o = if addr[2 * i] == addr[2 * i + 1] { a0 } else { a0 + r0 * (a0 + ra_at(addr[2 * i + 1])) }.to_raw();
                }
            },
            tail2,
        )
        .with_degree(2);
        let mut pt = vec![r0];
        pt.extend(batch.prove_rounds(tr, G_MERGE)?);
        let raf = batch.finals()[0];
        tr.send(&[raf]);
        out.push(EqAddrClaim { bits: first.bits.clone(), rho: first.rho.clone(), point: pt, value: raf });
        crate::runtime::pool::give(addr);
    }
    Ok(out)
}

pub fn merge_verify<V: VerifierTr>(tr: &mut V, claims: &[EqAddrClaim]) -> Result<Vec<EqAddrClaim>> {
    let mut out = Vec::new();
    for g in merge_groups(claims)? {
        if g.len() == 1 {
            out.push(claims[g[0]].clone());
            continue;
        }
        let n = claims[g[0]].point.len();
        tr.check_grind(0)?;
        let gm = tr.challenges(g.len() - 1);
        let claim = g.iter().enumerate().fold(zero(), |a, (c, &i)| a + if c == 0 { claims[i].value } else { gm[c - 1] * claims[i].value });
        let (pt, fin) = verify_rounds(tr, claim, n, 2, G_MERGE)?;
        let raf = tr.recv(1)?[0];
        let w = g.iter().enumerate().fold(zero(), |a, (c, &i)| a + if c == 0 { eq_eval(&claims[i].point, &pt) } else { gm[c - 1] * eq_eval(&claims[i].point, &pt) });
        if fin != w * raf {
            return Err(Error::Reject("tree merge final check"));
        }
        let first = &claims[g[0]];
        out.push(EqAddrClaim { bits: first.bits.clone(), rho: first.rho.clone(), point: pt, value: raf });
    }
    Ok(out)
}
