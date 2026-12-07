//! Sparse guest RAM read, write-protection, output and value sumchecks.

use super::ram::{address_rounds, replay, zero_cells_ra, AddressTerms, LiveCycles, Trace};
use super::sparse::{cycle_rounds_with_products, Layout, MultiFold, RamProducts};
use super::{halted_tail, val_rounds, word_mle_multi, Phases, WordFold, WORD_VARS};
use crate::field::eq::eq_eval;
use crate::protocol::{grind_bits, prove_round, zero, Claim, Error, ProverTr, Result, K};
use crate::zkvm::prover::ram::twist1::{parse, Step1, Trace1, Twist1, Twist1Prove, ADDRESS_LOSS, CYCLE_LOSS};
use crate::zkvm::prover::types::Claims;
use rayon::prelude::*;

/// The fast prover, for `prover::stage::ram` through [`Twist1Prove`]: the same bytes and claims as the reference
/// (`twist1::Reference`).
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
        && [addr.len(), inc.len()] == [t; 2]
        && addr.par_iter().all(|&a| (a as u64) >> l == 0 && !tw.masks.outside.contains(u64::from(a)))
        && trace.m0.iter().all(|&(k, _)| k >> l == 0)
        && trace.m0.windows(2).all(|w| w[0].0 < w[1].0);
    if !ok {
        return Err(Error::Witness("RAM Twist: shapes"));
    }
    let mut ph = Phases::new("guest RAM Twist");
    // M0's nonzero words, ascending.
    let m0: Vec<(u64, u64)> = trace.m0.iter().copied().filter(|w| w.1 != 0).collect();

    // Step 1.
    tr.grind(grind_bits((n + v + WORD_VARS + 1) as u64));
    let pt = tr.challenges(n + v + WORD_VARS);
    let (rho_z, pt) = pt.split_at(n);
    let (r_f, r_o) = pt.split_at(v);
    let io = tw.output.weight(r_f);
    let g = tr.challenges(5);
    let (f1, f2) = (WordFold::at(rho1_o), WordFold::at(rho2_o));
    let lay = Layout { ra: 1, folds: vec![&f1, &f2], terms: vec![(0, 0, 0), (1, 0, 1)] };
    // The replay up to the halted tail's first cycle.
    let last = t - 1;
    let tail = halted_tail(t, |u| inc[u] == 0 && addr[u] == addr[last]);
    let end = (tail + 1).min(t);
    let (prev, live_bits) = replay(&m0, &addr[..end], &inc[..end]);
    let tail_word = if tail < t { prev[tail] } else { 0 };
    let empty = live_bits.iter().all(|&bits| bits == 0);
    let live = LiveCycles::new(live_bits, end);
    ph.mark("replay");
    let (r_t, ks, metas, inc_r) = if empty {
        // Every selected address holds zero throughout the trace and every increment is zero.
        // All cycle products then vanish, including those for protection and output.
        // Keep each round's ordinary message, grind and challenge.
        let r_t = (0..n).map(|_| prove_round(tr, &[zero(); 4], grind_bits(CYCLE_LOSS))).collect();
        (r_t, Vec::new(), Vec::new(), zero())
    } else {
        let mf = MultiFold::new(&lay.folds);
        let src = Trace::new(addr, &prev, inc, &mf, &live, tail, tail_word);
        let fold = WordFold::at(r_o);
        let weights = crate::zkvm::prover::ram::eq_run(r_f, tw.output.k_out - (tw.output.c << v), tw.output.expected.len());
        let row = |k: u32, word: u64| {
            let k = u64::from(k);
            let weight = k.checked_sub(tw.output.k_out).and_then(|i| weights.get(i as usize)).copied().unwrap_or_else(zero);
            [fold.fold(word), K::from_raw(tw.masks.protected.contains(k) as u128), weight]
        };
        let rows = (0..end).into_par_iter().map(|t| row(addr[t], inc[t])).collect();
        let mut prods = RamProducts::new(rows, row(addr[last], 0), g[2], g[3]);
        let (r_t, mat) = cycle_rounds_with_products(tr, &src, 1, lay.stride(), &lay, &[rho1_t, rho2_t, &rho_z], &g[..2], &mut prods, grind_bits(CYCLE_LOSS));
        let (ks, metas) = mat.into_row();
        (r_t, ks, metas, prods.inc())
    };
    crate::runtime::pool::give(prev);
    ph.mark("cycle rounds");

    // Address rounds on the support of RA, Val_1, Val_2, with the masks at both siblings.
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
    let terms = AddressTerms {
        prods: vec![(g[0] * e1, 0, 1), (g[1] * e2, 0, 2)],
        lins: vec![],
        masks: vec![(g[2] * ez * inc_r, 0, &tw.masks.protected), (g[3] * inc_r, 0, &io), (g[4] * ez, 0, &tw.masks.outside)],
    };
    let (r_k, fin) = address_rounds(tr, cells, l, &terms, grind_bits(ADDRESS_LOSS));
    let m = vec![fin[1], fin[2], fin[0], inc_r];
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
    tr.grind(grind_bits(1));
    let b = tr.challenges(2);
    let fold = WordFold::combined(&[rho1_o, rho2_o], &b[..2]);
    let (addr_at, inc_at) = (|u: usize| addr[u] as usize, |u: usize| inc[u]);
    let (r_val, wa_r) = val_rounds(tr, &s1.r_k, &s1.r_t, &addr_at, &inc_at, &fold, tail, &mut ph);
    let folds = [WordFold::at(rho1_o), WordFold::at(rho2_o)];
    let incs = word_mle_multi(&r_val, inc_at, &MultiFold::new(&folds.iter().collect::<Vec<_>>()), tail);
    let s2 = vec![wa_r, incs[0], incs[1]];
    tr.send(&s2);
    ph.mark("val evaluation");
    Ok(tw.output(pts, &s1, claims, r_o, &r_val, &s2))
}
