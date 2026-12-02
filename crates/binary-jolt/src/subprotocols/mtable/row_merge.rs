//! Batch single-table router claims at one row point before routing to the CPU trace.

use super::router::{cycle_sumcheck::product_rounds, parse_claim, source_blocks};
use crate::zkvm::circuit::Circuit;
use crate::field::eq::{eq_eval, eq_table};
use crate::protocol::*;
use crate::zkvm::witness::Planes;
use rayon::prelude::*;

/// Grinding of the single table's row-merge rounds (degree 2, loss 2).
pub const G_MERGE: u32 = 1;

/// Whether the single table's Router claims are merged to one row point (bitz.md M16.3): with a pair table, and while
/// ℓ ≤ n − 3. The merge costs about 65 ns per single-table row and saves two of the Router's row points, about 8 ns
/// per cycle (`madv::row_merge_cost_on_a_large_single_table`): it pays from ℓ ≤ n − 3 on (break-even at
/// n − ℓ = 3, 15 ms gained at n = 22, n − ℓ = 4; 36 ms lost at n − ℓ = 2). A function of (n, ℓ, ℓ′), all in the
/// parameter-set identity.
pub fn should_merge(n: usize, l: usize, lp: usize) -> bool {
    lp != crate::subprotocols::mtable::NO_TABLE && l + 3 <= n
}

/// The single table's Router blocks.
pub const ROUTED_SINGLE: [Segment; 5] = [Segment::MX, Segment::MY, Segment::MW, Segment::MCc, Segment::MK];

/// Design C (bitz.md M16.3): the single table's Router claims, at the row points of M-Spartan, DL-M1 and DL-M2, become
/// claims at ONE row point r*, so the M Router has one row point per table. One γ ∈ K^k batches the k claims
/// B̃_i(ρ_i, r_i) = v_i; ℓ rounds of degree 2 prove Σ_j Σ_i γ_i eq(r_i, j)·g_i(j) = Σ_i γ_i v_i over the table's rows,
/// with g_i(j) = B̃_i(ρ_i, j) = Σ_f eq(ρ_i, f)·B_i,f(τ(j)); the prover then sends v*_i = g̃_i(r*), and the verifier
/// checks Σ_i γ_i eq(r_i, r*)·v*_i against the last round. Returns the claims B̃_i(ρ_i, r*) = v*_i, in order.
pub fn merge_rows_prove<P: ProverTr>(tr: &mut P, c: &Circuit, planes: &Planes, tau: &[u32], l: usize, claims: &[Claim]) -> Result<Vec<Claim>> {
    let _s = crate::runtime::measure::span("m.merge");
    // The source blocks are stored columns (compact CPU planes keep virtual.rom3): read in place.
    let blocks: Vec<(usize, usize)> = source_blocks(c).into_iter().map(|(b, w)| (planes.stored_range(b, w), w)).collect();
    let parsed = merge_inputs(c, l, claims)?;
    if tau.len() != 1 << l || planes.words * 64 <= tau.iter().copied().max().unwrap_or(0) as usize {
        return Err(Error::Witness("single table size"));
    }
    let gamma = tr.challenges(claims.len());
    // The source words of every row (bit f of block s at cycle τ(j)), read once from the planes.
    let words: Vec<[u64; 5]> = {
        let _s = crate::runtime::measure::span("m.merge.words");
        tau.par_iter()
            .with_min_len(1 << 10)
            .map(|&t| {
                let (cw, sh) = (planes.stored_chunk(t as usize / 64), t % 64);
                std::array::from_fn(|s| {
                    let (b, w) = blocks[s];
                    (0..w).fold(0u64, |v, f| v | (((cw[b + f] >> sh) & 1) << f))
                })
            })
            .collect()
    };
    // Per row point p: G_p(j) = Σ_{i at p} γ_i·g_i(j), with g_i(j) = Σ_f eq(ρ_i, f)·bit_f(word_{s_i}(j)), by byte tables
    // of each source's combined weights Σ_{i at p, s_i = s} γ_i·eq(ρ_i, ·).
    let (points, members) = merge_points(&parsed);
    let pairs: Vec<(Vec<K>, Vec<K>)> = points
        .iter()
        .zip(&members)
        .map(|(r, ms)| {
            let mut weight: Vec<Vec<K>> = blocks.iter().map(|&(_, w)| vec![zero(); w]).collect();
            for &i in ms {
                let (s, rho, _) = parsed[i];
                weight[s].iter_mut().zip(eq_table(rho)).for_each(|(a, e)| *a += gamma[i] * e);
            }
            let tables: Vec<Vec<[K; 256]>> = weight.iter().map(|w| w.chunks(8).map(byte_table).collect()).collect();
            let gp: Vec<K> = words
                .par_iter()
                .with_min_len(1 << 10)
                .map(|ws| tables.iter().zip(ws).fold(zero(), |acc, (tb, &v)| tb.iter().enumerate().fold(acc, |a, (q, t)| a + t[((v >> (8 * q)) & 0xff) as usize])))
                .collect();
            (eq_table(r), gp)
        })
        .collect();
    let claim = claims.iter().zip(&gamma).fold(zero(), |a, (c, &y)| a + y * c.value);
    let (rstar, _, _) = product_rounds(tr, pairs, claim, l, G_MERGE);
    // Each source bit's row extension at r*: m_{s,f} = Σ_j eq(r*, j)·bit_f(word_s(j)); then g̃_i(r*) = Σ_f eq(ρ_i, f)·m_{s_i,f}.
    let er = eq_table(&rstar);
    let m: Vec<Vec<K>> = words
        .par_iter()
        .zip(er.par_iter())
        .with_min_len(1 << 10)
        .fold(
            || blocks.iter().map(|&(_, w)| vec![zero(); w]).collect::<Vec<Vec<K>>>(),
            |mut acc, (ws, &e)| {
                for (a, &v) in acc.iter_mut().zip(ws) {
                    let mut v = v;
                    while v != 0 {
                        a[v.trailing_zeros() as usize] += e;
                        v &= v - 1;
                    }
                }
                acc
            },
        )
        .reduce(
            || blocks.iter().map(|&(_, w)| vec![zero(); w]).collect(),
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(u, v)| *u += v));
                a
            },
        );
    let vals: Vec<K> = parsed.iter().map(|&(s, rho, _)| eq_table(rho).iter().zip(&m[s]).fold(zero(), |a, (&e, &x)| a + e * x)).collect();
    tr.send(&vals);
    Ok(merged_claims(claims, &parsed, &rstar, &vals))
}

/// The 256 sums Σ_{b < 8} [v >> b & 1]·w[b] of up to 8 weights (one byte of a source word).
fn byte_table(w: &[K]) -> [K; 256] {
    let mut t = [zero(); 256];
    for v in 1..256usize {
        let b = v.trailing_zeros() as usize;
        t[v] = t[v & (v - 1)] + w.get(b).copied().unwrap_or(zero());
    }
    t
}

/// Verifier of [`merge_rows_prove`].
pub fn merge_rows_verify<V: VerifierTr>(tr: &mut V, c: &Circuit, l: usize, claims: &[Claim]) -> Result<Vec<Claim>> {
    let parsed = merge_inputs(c, l, claims)?;
    let gamma = tr.challenges(claims.len());
    let claim = claims.iter().zip(&gamma).fold(zero(), |a, (c, &y)| a + y * c.value);
    let (rstar, last) = verify_rounds(tr, claim, l, 2, G_MERGE)?;
    let vals = tr.recv(claims.len())?;
    let want = parsed.iter().zip(&gamma).zip(&vals).fold(zero(), |a, (((_, _, r), &y), &v)| a + y * eq_eval(r, &rstar) * v);
    if want != last {
        return Err(Error::Reject("single-table row merge final check"));
    }
    Ok(merged_claims(claims, &parsed, &rstar, &vals))
}

/// A single-table Router claim's (source, ρ, r).
type MergeInput<'a> = (usize, &'a [K], &'a [K]);

/// (source, ρ, r) of each single-table Router claim (ℓ row variables).
fn merge_inputs<'a>(c: &Circuit, l: usize, claims: &'a [Claim]) -> Result<Vec<MergeInput<'a>>> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    if claims.is_empty() {
        return Err(Error::Reject("single-table row merge without claims"));
    }
    claims
        .iter()
        .map(|cl| match parse_claim(cl, [l, crate::subprotocols::mtable::NO_TABLE], &widths)? {
            (0, s, rho, r) => Ok((s, rho, r)),
            _ => Err(Error::Reject("single-table row merge: a pair-table claim")),
        })
        .collect()
}

/// The distinct row points of the claims and the claims at each.
fn merge_points<'a>(parsed: &[MergeInput<'a>]) -> (Vec<&'a [K]>, Vec<Vec<usize>>) {
    let mut points: Vec<&[K]> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, (_, _, r)) in parsed.iter().enumerate() {
        match points.iter().position(|p| p == r) {
            Some(p) => members[p].push(i),
            None => {
                points.push(r);
                members.push(vec![i]);
            }
        }
    }
    (points, members)
}

fn merged_claims(claims: &[Claim], parsed: &[MergeInput], rstar: &[K], vals: &[K]) -> Vec<Claim> {
    claims
        .iter()
        .zip(parsed)
        .zip(vals)
        .map(|((cl, (_, rho, _)), &v)| Claim { poly: cl.poly, point: rho.iter().chain(rstar).copied().collect(), value: v })
        .collect()
}
