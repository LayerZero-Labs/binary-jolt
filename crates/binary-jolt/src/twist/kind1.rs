//! The fast prover of RAM Twist kind 1 (jolt.md J6.5; the protocol, its verifier and the dense reference prover that
//! defines the bytes are `crate::jolt_mode::ram::twist1`). The stage calls it through
//! `jolt_mode::stage::ram` (J4a).
//!
//! It sends the reference's bytes with the RV64IMAC protocol's sparse machinery and no table of 2^L or 2^(L + n) entries:
//! - step 1's cycle rounds: the RV64IMAC protocol's virtual first round and cycle-major matrix for the two read terms at ρ1_t, ρ2_t,
//!   and the region terms γ_3 eq(ρ_z, t) acc_ld(t) φ_ld(t) + γ_4 eq(ρ_z, t) acc_st(t) φ_st(t) (φ_F(t) =
//!   F(ramaddr(t)), Σ_k RA(k, t) F(k) on the hypercube) as [`sparse::Products`] of bit columns, read from the bits
//!   for the first rounds and stored from round 4 on. No per-point claims: every message comes from the tables, as
//!   the reference's, so a false input claim gives the reference's bytes too;
//! - step 1's address rounds: [`ram::address_rounds`] on the support of RA, Val_1, Val_2 with the masks F_ld, F_st
//!   (coefficients γ_3 eq(ρ_z, r_t) acc_ld(r_t), γ_4 eq(ρ_z, r_t) acc_st(r_t)), evaluated at both siblings;
//! - step 2: the RV64IMAC protocol's Val-evaluation rounds ([`super::val_rounds`]) with the final-RAM term
//!   β_f RA((r_f ‖ c), t′) Inc_r_o(t′) ([`super::FinalRam`], read from the trace for 4 rounds, then stored).

use super::ram::{address_rounds, replay, zero_cells_ra, LiveCycles, PartialMle, Trace};
use super::sparse::{cycle_rounds_with_products, BitProduct, Layout, MultiFold, Products};
use super::{halted_tail, val_rounds, word_mle_multi, FinalRam, Phases, WordFold, WORD_VARS};
use crate::eq::eq_eval;
use crate::protocol::{grind_bits, zero, Claim, Error, ProverTr, Result, K};
use crate::jolt_mode::ram::twist1::{knobs, parse, Step1, Trace1, Twist1, Twist1Prove, ADDRESS_LOSS, CYCLE_LOSS};
use crate::jolt_mode::types::Claims;
use rayon::prelude::*;

/// Rounds read from the bit columns (region terms) and from the trace (final-RAM term) before their tables are
/// stored (at T / 16 entries each).
const VIRTUAL_ROUNDS: usize = 4;

/// A bitmap over the cycles: bit u = f(u).
fn bitmap(t: usize, f: impl Fn(usize) -> bool + Sync) -> Vec<u64> {
    (0..t.div_ceil(64)).into_par_iter().map(|w| (0..64.min(t - 64 * w)).fold(0u64, |x, b| x | (f(64 * w + b) as u64) << b)).collect()
}

/// The fast prover, for `jolt_mode::stage::ram` through [`Twist1Prove`]: the same bytes and claims as the reference
/// (`twist1::Reference`, which `twist1::tests::assert_matches_reference` checks it against).
pub struct Fast;

impl Twist1Prove for Fast {
    fn prove<P: ProverTr + ?Sized>(&self, tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
        prove(tw, tr, trace, inputs)
    }
}

/// The fast prover: the same bytes and claims as [`Twist1::prove_reference`].
pub(crate) fn prove<P: ProverTr + ?Sized>(tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
    let (pts, _) = parse(inputs)?;
    let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
    let (n, l, v) = (rho1_t.len(), tw.bits.len(), tw.output.v as usize);
    let t = 1usize << n;
    let (addr, inc) = (trace.addr, trace.inc);
    let ok = tw.check_shape()
        && [addr.len(), inc.len(), trace.acc_ld.len(), trace.acc_st.len()] == [t; 4]
        && addr.par_iter().all(|&a| (a as u64) >> l == 0)
        && trace.m0.iter().all(|&(k, _)| k >> l == 0)
        && trace.m0.windows(2).all(|w| w[0].0 < w[1].0);
    if !ok {
        return Err(Error::Witness("RAM Twist kind 1: shapes"));
    }
    let mut ph = Phases::new("ram twist kind 1");
    // M0's nonzero words, ascending.
    let m0: Vec<(u64, u64)> = trace.m0.iter().copied().filter(|w| w.1 != 0).collect();

    // Step 1.
    tr.grind(grind_bits(n as u64 + 1));
    let rho_z = tr.challenges(n);
    let (g, _) = knobs(tr.challenges(4), vec![zero(); 3]);
    let (f1, f2) = (WordFold::at(rho1_o), WordFold::at(rho2_o));
    let lay = Layout { ra: 1, folds: vec![&f1, &f2], terms: vec![(0, 0, 0), (1, 0, 1)] };
    // The replay up to the halted tail's first cycle (the RV64IMAC protocol's, `twist::ram::prove_bits`).
    let last = t - 1;
    let tail = halted_tail(t, |u| inc[u] == 0 && addr[u] == addr[last]);
    let end = (tail + 1).min(t);
    let (prev, live_bits) = replay(&m0, &addr[..end], &inc[..end]);
    let tail_word = if tail < t { prev[tail] } else { 0 };
    let live = LiveCycles::new(live_bits, end);
    ph.mark("replay");
    let mf = MultiFold::new(&lay.folds);
    let src = Trace::new(addr, &prev, inc, &mf, &live, tail, tail_word);
    let (masks, acc) = (tw.masks, [trace.acc_ld, trace.acc_st]);
    let mut prods = Products::new(
        [(&masks.ld, acc[0], g[2]), (&masks.st, acc[1], g[3])]
            .into_iter()
            .map(|(m, a, coef)| BitProduct { j: 2, coef, a: bitmap(t, |u| a[u]), b: bitmap(t, |u| m.contains(addr[u] as u64)) })
            .collect(),
        n,
        VIRTUAL_ROUNDS,
    );
    ph.mark("region bits");
    let (r_t, mat) = cycle_rounds_with_products(tr, &src, 1, lay.stride(), &lay, &[rho1_t, rho2_t, &rho_z], &g[..2], &mut prods, grind_bits(CYCLE_LOSS));
    crate::pool::give(prev);
    let acc_r: Vec<K> = prods.finals().into_iter().map(|(a, _)| a).collect();
    drop(prods);
    ph.mark("cycle rounds");

    // Address rounds on the support of RA, Val_1, Val_2 (the RV64IMAC protocol's), with the masks at both siblings.
    let (ks, metas) = mat.into_row();
    let mut cells: Vec<(u64, [K; 3])> = m0
        .iter()
        .filter(|&&(k, _)| metas.binary_search_by_key(&(k as u32), |m| m.col).is_err())
        .map(|&(k, w)| (k, [zero(), f1.fold(w), f2.fold(w)]))
        .collect();
    cells.extend(zero_cells_ra(addr, &live, &r_t, tail).into_iter().map(|(k, ra)| (k, [ra, zero(), zero()])));
    cells.extend(ks.chunks(lay.stride()).zip(&metas).map(|(e, meta)| (meta.col as u64, [e[0], e[1], e[2]])));
    cells.par_sort_unstable_by_key(|c| c.0);
    drop((ks, metas));
    let (e1, e2, ez) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t), eq_eval(&rho_z, &r_t));
    let region: [(K, &dyn PartialMle); 2] = [(g[2] * ez * acc_r[0], &masks.ld), (g[3] * ez * acc_r[1], &masks.st)];
    let (r_k, fin) = address_rounds(tr, cells, l, [g[0] * e1, g[1] * e2], &region, grind_bits(ADDRESS_LOSS));
    let m = vec![fin[1], fin[2], fin[0], acc_r[0], acc_r[1]];
    tr.send(&m);
    // The M0 terms' values, point by point (J6.5's round-7 pin), from the trace's prover-side sources.
    let mut sent = Vec::with_capacity(tw.sent_terms());
    for nu in [rho1_o, rho2_o] {
        sent.extend(tw.prover_values(trace, nu, &r_k)?);
    }
    tr.send(&sent);
    let (_, claims) = tw.m0_terms([rho1_o, rho2_o], &r_k, &sent).map_err(|_| Error::Witness("M0 terms"))?;
    let s1 = Step1 { r_t, r_k, sent: m };
    ph.mark("address rounds");

    // Step 2.
    tr.grind(grind_bits(v as u64 + 7));
    let pt = tr.challenges(v + WORD_VARS);
    let (r_f, r_o) = pt.split_at(v);
    let (_, b) = knobs(vec![zero(); 4], tr.challenges(3));
    let fold = WordFold::combined(&[rho1_o, rho2_o], &b[..2]);
    let fp = tw.final_point(r_f);
    let (addr_at, inc_at) = (|u: usize| addr[u] as usize, |u: usize| inc[u]);
    let mut fin_ram = FinalRam::new(b[2], &fp, r_o, &addr_at, &inc_at, n, VIRTUAL_ROUNDS);
    let (r_val, wa_r) = val_rounds(tr, &s1.r_k, &s1.r_t, &addr_at, &inc_at, &fold, Some(&mut fin_ram), tail, &mut ph);
    let ra_f = fin_ram.ra_value();
    let folds = [WordFold::at(rho1_o), WordFold::at(rho2_o), WordFold::at(r_o)];
    let incs = word_mle_multi(&r_val, inc_at, &MultiFold::new(&folds.iter().collect::<Vec<_>>()), tail);
    let s2 = vec![wa_r, ra_f, incs[0], incs[1], incs[2]];
    tr.send(&s2);
    ph.mark("val evaluation");
    Ok(tw.output(pts, &s1, claims, r_f, r_o, &r_val, &s2))
}

#[cfg(test)]
mod tests;
