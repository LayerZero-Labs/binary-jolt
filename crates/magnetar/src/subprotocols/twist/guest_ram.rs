//! Sparse guest RAM read, write-protection, output and value sumchecks.

use super::ram::{address_rounds, replay, virtual_rounds, zero_cells_ra, AddressTerms, CellFns, LiveCycles, Replay, Rows};
use super::sparse::{cycle_rounds_with_products, Layout, MultiFold, RamProducts};
use super::{halted_tail, val_rounds, val_rounds_sparse, word_mle_multi, word_mle_sparse, Phases, WordFold, SPARSE_DENSE_LEN, WORD_VARS};
use crate::field::eq::eq_eval;
use crate::protocol::{grind_bits, zero, Claim, Error, ProverTr, Result, K};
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
    prove_with(tw, tr, trace, inputs, Choices::default())
}

/// The prover's free choices, none of which changes the bytes (the tests run every one).
#[derive(Clone, Copy, Default)]
struct Choices {
    /// Virtual cycle rounds ([`virtual_rounds`] when None).
    virt: Option<usize>,
    /// The Val evaluation: dense ([`val_rounds`]) or on the pairs with a store ([`val_rounds_sparse`], storing a
    /// level of at most this many entries); when None, sparse if at most 1/[`SPARSE_STORES`] of the cycles store.
    /// A trace of two cycles takes the dense rounds whatever the choice (the sparse ones need two cycle variables).
    sparse_val: Option<Option<usize>>,
}

/// The Val evaluation runs on the pairs with a store when at most 1/this of the cycles store.
const SPARSE_STORES: usize = 16;

/// [`prove`] with the choices `ch`.
fn prove_with<P: ProverTr + ?Sized>(tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim], ch: Choices) -> Result<Claims> {
    let (pts, _) = parse(inputs)?;
    let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
    let (n, l, v) = (rho1_t.len(), tw.bits.len(), tw.output.v as usize);
    let t = 1usize << n;
    let (addr, inc) = (trace.addr, trace.inc);
    let mut ph = Phases::new("guest RAM Twist");
    let ok = tw.check_shape()
        && [addr.len(), inc.len()] == [t; 2]
        && addr.par_chunks(1 << 14).all(|ch| {
            // A run of one address is checked once.
            let mut last = None;
            ch.iter().all(|&a| last == Some(a) || {
                last = Some(a);
                (a as u64) >> l == 0 && !tw.masks.outside.contains(u64::from(a))
            })
        })
        && trace.m0.iter().all(|&(k, _)| k >> l == 0)
        && trace.m0.windows(2).all(|w| w[0].0 < w[1].0);
    if !ok {
        return Err(Error::Witness("RAM Twist: shapes"));
    }
    ph.mark("shapes");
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
    let Replay { prev, rank, live: live_bits, stores } = replay(&m0, &addr[..end], &inc[..end]);
    let tail_word = if tail < t { prev[tail] } else { 0 };
    let live = LiveCycles::new(live_bits, end);
    ph.mark("replay");
    // The rows from the trace up to the first stored level; the dense products (the increment folded at r_o
    // times the protected mask and times the output weight) are rows of the same blocks.
    let fold = WordFold::at(r_o);
    let (values, writes) = (MultiFold::new(&lay.folds), MultiFold::new(&[&f1, &f2, &fold]));
    let weights = crate::zkvm::prover::ram::eq_run(r_f, tw.output.k_out - (tw.output.c << v), tw.output.expected.len());
    let fns = CellFns { protected: &tw.masks.protected.0, k_out: tw.output.k_out, weights: &weights };
    let virt = ch.virt.unwrap_or_else(|| virtual_rounds(n));
    let src = Rows::new(addr, inc, &prev, &rank, &live, tail, tail_word, &values, &writes, &fns, !stores.is_empty(), virt);
    let mut prods = RamProducts::from_source(g[2], g[3]);
    let (r_t, mat) = cycle_rounds_with_products(tr, &src, virt, lay.stride(), &lay, &[rho1_t, rho2_t, &rho_z], &g[..2], &mut prods, grind_bits(CYCLE_LOSS));
    drop(src);
    crate::runtime::pool::give(prev);
    drop(rank);
    let inc_r = prods.inc();
    drop(prods);
    ph.mark("cycle rounds");

    // Address rounds on the support of RA, Val_1, Val_2, with the masks at both siblings.
    // Three disjoint lists ascending by cell (M0's words off the matrix, the zero cells read, the matrix's cells),
    // merged.
    let (ks, metas) = mat.into_row();
    let words: Vec<(u64, [K; 3])> = m0
        .par_iter()
        .filter(|&&(k, _)| metas.binary_search_by_key(&(k as u32), |m| m.col).is_err())
        .map(|&(k, w)| (k, [zero(), f1.fold(w), f2.fold(w)]))
        .collect();
    let zeros: Vec<(u64, [K; 3])> = zero_cells_ra(addr, &live, &r_t, tail).into_iter().map(|(k, ra)| (k, [ra, zero(), zero()])).collect();
    let matrix: Vec<(u64, [K; 3])> = ks.chunks(lay.stride()).zip(&metas).map(|(e, meta)| (meta.col as u64, [e[0], e[1], e[2]])).collect();
    drop((ks, metas));
    let cells = merge_cells(merge_cells(words, zeros), matrix);
    ph.mark("address cells");
    let (e1, e2, ez) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t), eq_eval(&rho_z, &r_t));
    let terms = AddressTerms {
        prods: vec![(g[0] * e1, 0, 1), (g[1] * e2, 0, 2)],
        lins: vec![],
        masks: vec![(g[2] * ez * inc_r, 0, &tw.masks.protected), (g[3] * inc_r, 0, &io), (g[4] * ez, 0, &tw.masks.outside)],
    };
    let (r_k, fin) = address_rounds(tr, cells, l, &terms, grind_bits(ADDRESS_LOSS));
    ph.mark("address rounds");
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
    ph.mark("M0 terms");

    // Step 2.
    tr.grind(grind_bits(1));
    let b = tr.challenges(2);
    let fold = WordFold::combined(&[rho1_o, rho2_o], &b[..2]);
    let (addr_at, inc_at) = (|u: usize| addr[u] as usize, |u: usize| inc[u]);
    let sparse = ch.sparse_val.unwrap_or((stores.len() * SPARSE_STORES <= t).then_some(SPARSE_DENSE_LEN)).filter(|_| n >= 2);
    let (r_val, wa_r) = match sparse {
        Some(dense_len) => val_rounds_sparse(tr, &s1.r_k, &s1.r_t, &addr_at, &inc_at, &fold, tail, &stores, dense_len, &mut ph),
        None => val_rounds(tr, &s1.r_k, &s1.r_t, &addr_at, &inc_at, &fold, tail, &mut ph),
    };
    let folds = [WordFold::at(rho1_o), WordFold::at(rho2_o)];
    let mf = MultiFold::new(&folds.iter().collect::<Vec<_>>());
    let incs = match sparse {
        Some(_) => word_mle_sparse(&r_val, &stores, inc_at, &mf),
        None => word_mle_multi(&r_val, inc_at, &mf, tail),
    };
    let s2 = vec![wa_r, incs[0], incs[1]];
    tr.send(&s2);
    ph.mark("val evaluation");
    Ok(tw.output(pts, &s1, claims, r_o, &r_val, &s2))
}

/// Two lists ascending by cell, with no cell in both, as one ascending list.
fn merge_cells(a: Vec<(u64, [K; 3])>, b: Vec<(u64, [K; 3])>) -> Vec<(u64, [K; 3])> {
    debug_assert!(a.windows(2).all(|w| w[0].0 < w[1].0) && b.windows(2).all(|w| w[0].0 < w[1].0));
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut a, mut b) = (a.into_iter().peekable(), b.into_iter().peekable());
    loop {
        let next = match (a.peek(), b.peek()) {
            (Some(x), Some(y)) => {
                debug_assert_ne!(x.0, y.0, "a cell in two lists");
                if x.0 < y.0 { a.next() } else { b.next() }
            }
            (Some(_), None) => a.next(),
            (None, Some(_)) => b.next(),
            (None, None) => break,
        };
        out.extend(next);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{jt, TestRng};
    use crate::zkvm::prover::ram::final_ram::OutputBlock;
    use crate::zkvm::prover::ram::masks::{Mask, Masks};

    /// The fast prover sends the reference's bytes and returns its claims on random honest traces, at every virtual
    /// round count and with the dense and the sparse Val evaluation (stored at once or as late as it can be): reads,
    /// writes (into the output block too; many or few), cycles without an access (cell 0, protected), zero cells, M0
    /// words and halted tails of every length.
    #[test]
    fn fast_prover_matches_the_reference_at_every_virtual_round_count() {
        let bits = [4, 5, 6, 7, 8];
        let masks = Masks { outside: Mask(vec![(28, 32)]), protected: Mask(vec![(0, 4), (16, 18)]) };
        let output = OutputBlock { k_out: 4, expected: vec![0; 4], v: 2, c: 1 };
        let stage = Twist1 { bits: &bits, masks: &masks, output: &output, terms: &[] };
        let writable: Vec<u32> = (4..16).chain(18..28).collect();
        let mut rng = TestRng(0x5eed_ca5e);
        for case in 0..36 {
            let n = 2 + case % 7;
            let t = 1usize << n;
            let tail = match case % 3 {
                0 => t,
                1 => (rng.next_u64() as usize) % t,
                _ => t - 1 - (rng.next_u64() as usize) % (t / 2),
            };
            let (mut addr, mut inc) = (vec![0u32; t], vec![0u64; t]);
            for u in 0..tail {
                match rng.next_u64() % 10 {
                    0..=3 => {}
                    4..=6 => addr[u] = (rng.next_u64() % 28) as u32,
                    _ => {
                        addr[u] = writable[(rng.next_u64() as usize) % writable.len()];
                        // Even cases: few stores (one in eight of these accesses).
                        if case % 2 == 1 || rng.next_u64().is_multiple_of(8) {
                            inc[u] = if rng.next_u64().is_multiple_of(5) { 0 } else { rng.next_u64() >> (rng.next_u64() % 64) };
                        }
                    }
                }
            }
            let last = if tail < t { (rng.next_u64() % 28) as u32 } else { addr[t - 1] };
            addr[tail..].fill(last);
            let mut m0: Vec<(u64, u64)> = Vec::new();
            for k in 0..28 {
                if rng.next_u64().is_multiple_of(3) {
                    m0.push((k, rng.next_u64()));
                }
            }
            let trace = Trace1 { addr: &addr, inc: &inc, m0: &m0, terms: &[] };
            let reads: Vec<Claim> =
                (0..2).map(|_| Claim { poly: crate::protocol::Poly::Virtual(crate::protocol::Segment::RamRv), point: rng.ks(WORD_VARS + n), value: rng.k() }).collect();
            let mut dense = jt::prover(b"RAM rows");
            let want = stage.prove_reference(&mut dense, &trace, &reads).unwrap();
            for virt in 1..=n {
                for sparse_val in [None, Some(2), Some(8)] {
                    let mut fast = jt::prover(b"RAM rows");
                    let ch = Choices { virt: Some(virt), sparse_val: Some(sparse_val) };
                    let got = prove_with(&stage, &mut fast, &trace, &reads, ch).unwrap();
                    let at = format!("n = {n}, tail = {tail}, {virt} virtual rounds, sparse Val {sparse_val:?}");
                    assert!(fast.narg() == dense.narg(), "bytes differ: {at}");
                    assert_eq!(got, want, "claims differ: {at}");
                }
            }
        }
    }

    /// As above on longer traces of long runs at one zero cell (cycles without a RAM access) with few reads and
    /// stores: the replay, check and zero-cell passes' run shortcuts and the sparse Val evaluation over many levels.
    #[test]
    fn fast_prover_matches_the_reference_on_long_runs() {
        let bits = [4, 5, 6, 7, 8];
        let masks = Masks { outside: Mask(vec![(28, 32)]), protected: Mask(vec![(0, 4), (16, 18)]) };
        let output = OutputBlock { k_out: 4, expected: vec![0; 4], v: 2, c: 1 };
        let stage = Twist1 { bits: &bits, masks: &masks, output: &output, terms: &[] };
        let writable: Vec<u32> = (4..16).chain(18..20).collect();
        // Cell 20: never written and not in M0, a zero cell.
        let idle = 20u32;
        let mut rng = TestRng(0x10_1d1e);
        for case in 0..4 {
            let n = 12 + case % 2;
            let t = 1usize << n;
            let tail = if case < 2 { t } else { t - 1 - (rng.next_u64() as usize) % (t / 3) };
            let (mut addr, mut inc) = (vec![idle; t], vec![0u64; t]);
            for u in 0..tail {
                match rng.next_u64() % 100 {
                    0..=5 => addr[u] = (rng.next_u64() % 28) as u32,
                    // The last case without a store: every product vanishes.
                    6..=7 if case < 3 => {
                        addr[u] = writable[(rng.next_u64() as usize) % writable.len()];
                        inc[u] = rng.next_u64() >> (rng.next_u64() % 64);
                    }
                    _ => {}
                }
                if addr[u] == idle {
                    inc[u] = 0;
                }
            }
            let last = addr[tail.min(t - 1)];
            addr[tail..].fill(last);
            inc[tail..].fill(0);
            let m0: Vec<(u64, u64)> = (0..28).filter(|&k| k != idle as u64 && k % 3 == 0).map(|k| (k, k * 0x9e37 + 1)).collect();
            let trace = Trace1 { addr: &addr, inc: &inc, m0: &m0, terms: &[] };
            let reads: Vec<Claim> =
                (0..2).map(|_| Claim { poly: crate::protocol::Poly::Virtual(crate::protocol::Segment::RamRv), point: rng.ks(WORD_VARS + n), value: rng.k() }).collect();
            let mut dense = jt::prover(b"RAM runs");
            let want = stage.prove_reference(&mut dense, &trace, &reads).unwrap();
            for virt in [None, Some(1), Some(n)] {
                for sparse_val in [None, Some(None), Some(Some(2)), Some(Some(64))] {
                    let mut fast = jt::prover(b"RAM runs");
                    let got = prove_with(&stage, &mut fast, &trace, &reads, Choices { virt, sparse_val }).unwrap();
                    let at = format!("n = {n}, tail = {tail}, virtual rounds {virt:?}, sparse Val {sparse_val:?}");
                    assert!(fast.narg() == dense.narg(), "bytes differ: {at}");
                    assert_eq!(got, want, "claims differ: {at}");
                }
            }
        }
    }

    /// Traces of two cycles (without a store, a store first, a store last) take the dense Val rounds whatever the
    /// choice, and four cycles without a store the sparse ones at their shortest: the bytes and claims are the
    /// reference's, with a halted tail or without.
    #[test]
    fn fast_prover_matches_the_reference_on_the_shortest_traces() {
        let bits = [4, 5, 6, 7, 8];
        let masks = Masks { outside: Mask(vec![(28, 32)]), protected: Mask(vec![(0, 4), (16, 18)]) };
        let output = OutputBlock { k_out: 4, expected: vec![0; 4], v: 2, c: 1 };
        let stage = Twist1 { bits: &bits, masks: &masks, output: &output, terms: &[] };
        let m0: Vec<(u64, u64)> = vec![(5, 0x0123_4567_89ab_cdef), (9, 7)];
        let mut rng = TestRng(0x5407_7ace);
        for (n, store) in [(1, None), (1, Some(0)), (1, Some(1)), (2, None)] {
            let t = 1usize << n;
            // Reads of M0's cells 5 and 9 and a cycle without an access (cell 0), and the store into cell 6.
            let mut addr: Vec<u32> = (0..t).map(|u| [5, 0, 9, 9][u % 4]).collect();
            let mut inc = vec![0u64; t];
            if let Some(u) = store {
                (addr[u], inc[u]) = (6, 0xfeed_f00d_0000_0001);
            }
            let trace = Trace1 { addr: &addr, inc: &inc, m0: &m0, terms: &[] };
            let reads: Vec<Claim> = (0..2)
                .map(|_| Claim { poly: crate::protocol::Poly::Virtual(crate::protocol::Segment::RamRv), point: rng.ks(WORD_VARS + n), value: rng.k() })
                .collect();
            let mut dense = jt::prover(b"RAM short");
            let want = stage.prove_reference(&mut dense, &trace, &reads).unwrap();
            for virt in [None, Some(1), Some(n)] {
                for sparse_val in [None, Some(None), Some(Some(2)), Some(Some(64))] {
                    let mut fast = jt::prover(b"RAM short");
                    let got = prove_with(&stage, &mut fast, &trace, &reads, Choices { virt, sparse_val }).unwrap();
                    let at = format!("n = {n}, store {store:?}, virtual rounds {virt:?}, sparse Val {sparse_val:?}");
                    assert!(fast.narg() == dense.narg(), "bytes differ: {at}");
                    assert_eq!(got, want, "claims differ: {at}");
                }
            }
        }
    }
}
