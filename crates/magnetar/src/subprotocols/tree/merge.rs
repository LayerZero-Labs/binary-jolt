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
/// sharing the single table RA; the first round streams RA from the addresses, or for alphabets of at most
/// RAW_PAIR_BITS bits from every cycle pair's raw key ([`pair_keys_all`]) without the addresses.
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
        let ra = RaTables::new(&first.rho);
        let mut insts: Vec<crate::subprotocols::sumcheck::ProductInst> = g
            .iter()
            .enumerate()
            .map(|(c, &i)| crate::subprotocols::sumcheck::ProductInst { tau: claims[i].point.clone(), coef: if c == 0 { one() } else { gm[c - 1] }, claim: claims[i].value, pi: one(), prods: vec![], lin: vec![0] })
            .collect();
        let ni = insts.len();
        // Padding-aware: the cycle pairs of the planes' tail chunks.
        let tail = planes.tail_chunks();
        let tail2 = 32 * tail.start..32 * tail.end;
        let d = first.bits.len();
        let mut pt = Vec::with_capacity(n);
        if let Some(index) = super::sparse_cycles::SparseCycles::from_planes(planes, &first.bits) {
            let mut values = index.map(|a| [ra.at(a), one()]);
            for k in 0..n {
                let q: Vec<_> = insts
                    .iter()
                    .map(|i| values.message(&i.tau[k + 1..])[0])
                    .collect();
                let r = gruen_round(tr, &mut insts, k, &q, G_MERGE)?;
                values.bind(r);
                pt.push(r);
            }
            let v = values.final_value()[0];
            tr.send(&[v]);
            out.push(EqAddrClaim {
                bits: first.bits.clone(),
                rho: first.rho.clone(),
                point: pt,
                value: v,
            });
            continue;
        }
        let mut batch = if d <= RAW_PAIR_BITS {
            let keys = pair_keys_all(planes, &[&first.bits[..]]).pop().expect("one bit list");
            let ras: Vec<K> = (0..1u32 << d).map(|a| ra.at(a)).collect();
            let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[1..]).collect();
            let q = tail_eq_pass(&rests, 1, 1 << (n - 1), &tail2, |j0, _, out| {
                for (row, &k) in out.chunks_exact_mut(ni).zip(&keys[j0..]) {
                    row.fill(ras[k as usize & ((1 << d) - 1)]);
                }
            });
            let r0 = gruen_round(tr, &mut insts, 0, &q, G_MERGE)?;
            pt.push(r0);
            // RA bound at r0 per raw key (equal addresses bind to their common value).
            let bound: Vec<u128> = (0..1usize << (2 * d))
                .map(|k| {
                    let (a0, a1) = (ras[k & ((1 << d) - 1)], ras[k >> d]);
                    (a0 + r0 * (a0 + a1)).to_raw()
                })
                .collect();
            let b = ra_table(tr, insts, n, tail2, &mut pt, |p0, rows| {
                for (o, &k) in rows.iter_mut().zip(&keys[p0..]) {
                    *o = bound[k as usize];
                }
            })?;
            crate::runtime::pool::drop_in_background(keys);
            b
        } else {
            let addr = addresses(planes, &first.bits);
            // RA at address 0 (every cycle without a memory access), computed once.
            let ra0 = ra.at(0);
            let ra_at = |a: u32| if a == 0 { ra0 } else { ra.at(a) };
            let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[1..]).collect();
            let q = tail_eq_pass(&rests, 1, 1 << (n - 1), &tail2, |j0, _, out| {
                for (k, row) in out.chunks_exact_mut(ni).enumerate() {
                    row.fill(ra_at(addr[2 * (j0 + k)]));
                }
            });
            let r0 = gruen_round(tr, &mut insts, 0, &q, G_MERGE)?;
            pt.push(r0);
            let b = ra_table(tr, insts, n, tail2, &mut pt, |p0, rows| {
                for (k, o) in rows.iter_mut().enumerate() {
                    let i = p0 + k;
                    // Equal addresses bind to their common value.
                    let a0 = ra_at(addr[2 * i]);
                    *o = if addr[2 * i] == addr[2 * i + 1] { a0 } else { a0 + r0 * (a0 + ra_at(addr[2 * i + 1])) }.to_raw();
                }
            })?;
            crate::runtime::pool::give(addr);
            b
        };
        pt.extend(batch.prove_rounds(tr, G_MERGE)?);
        let raf = batch.finals()[0];
        tr.send(&[raf]);
        out.push(EqAddrClaim { bits: first.bits.clone(), rho: first.rho.clone(), point: pt, value: raf });
    }
    Ok(out)
}

/// The merge's batch over the RA table bound at r0 (`rows`, one row per cycle pair; `pt` holds r0): as the tree
/// layers' tables (`produce_rows`), on x86-64 the table is stored only after bound challenges, which join `pt`.
fn ra_table<P, F>(tr: &mut P, insts: Vec<crate::subprotocols::sumcheck::ProductInst>, n: usize, tail2: std::ops::Range<usize>, pt: &mut Vec<K>, rows: F) -> Result<crate::subprotocols::sumcheck::ProductBatch>
where
    P: ProverTr,
    F: Fn(usize, &mut [u128]) + Sync,
{
    use crate::subprotocols::sumcheck::ProductBatch;
    if n >= 3 && cfg!(target_arch = "x86_64") {
        let (b, rs) = ProductBatch::produce_bound_degree(1, n - 1, insts, 1, (Vec::new(), Vec::new()), rows, tr, G_MERGE, tail2, stored_depth(n - 1, Tables::Merge), 2)?;
        pt.extend(rs);
        return Ok(b);
    }
    Ok(ProductBatch::produce(1, n - 1, insts, 1, (Vec::new(), Vec::new()), rows, tail2).with_degree(2))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{jt, mle, TestRng};

    /// The merge proves and verifies on planes with a constant tail, for an alphabet of pair keys (7 bits) and one of
    /// addresses (12 bits), and the merged claim is RA's value at the merged point.
    #[test]
    fn merged_claims_verify_on_both_alphabet_paths() {
        let (z_cols, words, live, n) = (32, 1 << 9, 450, 15);
        let mut rng = TestRng(23);
        let mut chunk: Vec<u64> = (0..z_cols * live).map(|_| rng.next_u64()).collect();
        let tail: Vec<u64> = (0..z_cols).map(|y| if y % 5 == 1 { u64::MAX } else { 0 }).collect();
        for _ in live..words {
            chunk.extend(&tail);
        }
        let planes = Planes::dense(z_cols, words, chunk);
        assert_eq!(planes.tail_chunks(), live..words);
        for bits in [(0..7).map(|t| 3 + 2 * t).collect::<Vec<usize>>(), (10..22).collect()] {
            let d = bits.len();
            let rho = rng.ks(d);
            let ra = |a: u32| (0..d).fold(one(), |p, t| p * if a >> t & 1 == 1 { rho[t] } else { one() + rho[t] });
            let tab: Vec<K> = addresses(&planes, &bits).iter().map(|&a| ra(a)).collect();
            let claims: Vec<EqAddrClaim> = (0..2)
                .map(|_| {
                    let point = rng.ks(n);
                    EqAddrClaim { bits: bits.clone(), rho: rho.clone(), value: mle(&tab, &point), point }
                })
                .collect();
            let mut p = jt::prover(b"tree-merge");
            let merged = merge_prove(&mut p, &planes, &claims).unwrap();
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"tree-merge", &narg);
            let checked = merge_verify(&mut v, &claims).unwrap();
            v.finish().unwrap();
            assert_eq!((merged.len(), checked.len()), (1, 1));
            assert_eq!((&merged[0].point, merged[0].value), (&checked[0].point, checked[0].value), "{d} bits");
            assert_eq!(merged[0].value, mle(&tab, &merged[0].point), "{d} bits");
        }
    }
}
