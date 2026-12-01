//! The M stages that are not instances of an existing reduction (specs/binary-jolt/rv64m.md,
//! amended by specs/binary-jolt/bitz.md):
//! - the product relation of the M table, stage 5b ([`mul_prove`] / [`mul_verify`]; bitz.md M9′):
//!   fpcheck design A over F_p, then BitZ Round 1 on the 256 bits of every row, ending in word claims on
//!   a, b, lo (DL-M2) and hi (DL-M1) at one bit point and one row point; it replaced IntMul and κ_I;
//! - the M Router (M7), which also certifies CPU Spartan's mcov claim (coverage, M8, is folded into it:
//!   R1). Its t phase runs inside DL-B's sumcheck ([`router_with_dlb_prove`] / [`router_with_dlb_verify`]
//!   with `dl`, R3), and its j phase is Trees M's root-layer row weight (`tree`, R6). [`router_prove`] /
//!   [`router_verify`] keep the standalone Router (t phase on its own) for tests and the oracle.
//!
//! M-Spartan, DL-M1/DL-M2 and Trees M reuse `spartan`, `dl` and `tree` on the M table.

use crate::bitz::{self, arith::Mont, ParGrind};
use crate::circuit::Circuit;
use crate::columns::{ColumnMap, Component};
use crate::eq::{eq_eval, eq_table, ByteTables};
use crate::fpcheck::{self, design_a::DesignA, Labeled};
use crate::protocol::*;
use crate::rom::MOp;
use crate::tree::{RootWeight, WeightedAddrClaim};
use crate::witness::{transpose64, Planes};
use rayon::prelude::*;
use std::mem::MaybeUninit;

// ---------------------------------------------------------------------------------------------
// The product relation of the M table: fpcheck (design A), then BitZ (bitz.md M9′)
// ---------------------------------------------------------------------------------------------

/// BitZ's shape for 2^ℓ M rows under the parameter set's `profile`: the 256·2^ℓ bits of (a, b, lo, hi) as 2^t rows ×
/// 2^s columns with t = the profile's t rule at 2^(ℓ + 8) bits ([`bitz::Profile::t_for`]: min(r₁, ℓ + 8) up to
/// ℓ = r₁ + 5, then s = 13 while t ≤ 23; every column holds at least one row of each word,
/// [`bitz::words::word_matrix`]) and s = ℓ + 8 − t. A profile outside the specified ones is a parameter error.
pub fn bitz_params(profile: &bitz::Profile, l: usize) -> Result<bitz::Params> {
    profile.check()?;
    let t = profile.t_for(l + 8);
    Ok(bitz::Params::new(t, l + 8 - t, profile.method))
}

/// Design C (bitz.md M16.2): BitZ's shape for the single table when there is a pair table: t = min(t_rule, max(8, ℓ))
/// (t_rule: [`bitz_params`]' t, min(r₁, ℓ + 8) up to ℓ = r₁ + 5), s = ℓ + 8 − t. The single table is then small
/// (bignum: the setup MULs at ℓ = L_MIN), and at least 8 column variables keep the seed's grinding ⌈128 + log₂ κ₀⌉
/// near t + 8 bits (16 at ℓ = 8, against 24 at t = ℓ + 8) for 2^8 folds; from ℓ = r₁ on it is [`bitz_params`]' shape.
pub fn single_bitz_params(profile: &bitz::Profile, l: usize) -> Result<bitz::Params> {
    let p = bitz_params(profile, l)?;
    let t = p.t.min(8.max(l));
    Ok(bitz::Params::new(t, l + 8 - t, p.method))
}

/// The single table's BitZ shape for the parameters: [`single_bitz_params`] with a pair table, else [`bitz_params`].
pub fn table_bitz_params(profile: &bitz::Profile, l: usize, pairs: bool) -> Result<bitz::Params> {
    if pairs {
        single_bitz_params(profile, l)
    } else {
        bitz_params(profile, l)
    }
}

/// The stage's domain separator: label ‖ t (u64 LE) ‖ s (u64 LE) ‖ method (Round 1 = 1).
fn mul_label(p: &bitz::Params) -> Vec<u8> {
    let mut v = b"magnetar/m-mul/fpcheck-bitz/v1".to_vec();
    v.extend_from_slice(&(p.t as u64).to_le_bytes());
    v.extend_from_slice(&(p.s as u64).to_le_bytes());
    v.push((p.method == bitz::Method::Round1) as u8);
    v
}

/// The 2^ℓ words of a 64-column z_M block (row j's word).
pub fn block_words(mc: &Circuit, planes: &Planes, name: &str) -> Vec<u64> {
    let b = mc.blocks.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("block {name}"));
    assert_eq!(b.size, 64);
    let mut out = vec![0u64; planes.words * 64];
    out.par_chunks_mut(64).enumerate().for_each_init(|| planes.buf(), |buf, (w, chunk)| {
        let cw = planes.chunk_into(w, buf);
        let mut m = [0u64; 64];
        m.copy_from_slice(&cw[b.base..b.base + 64]);
        transpose64(&mut m);
        chunk.copy_from_slice(&m);
    });
    out
}

/// Tests: a forgery of the four word values sent at BitZ's output point (values, point).
#[cfg(test)]
pub(crate) type WordForgery = fn(&mut [K; 4], &[K]);

/// Tests: a forgery of the values sent at the single table's merged row point.
#[cfg(test)]
pub(crate) type MergeForgery = fn(&mut [K]);

#[cfg(test)]
thread_local! {
    /// Tests: run the M Router's t phase on materialized H tables even for a non-decreasing τ.
    /// Thread-local: it reaches the standalone `router_prove` on the test's thread only, never the
    /// joint stage, whose t phase runs in a thread of its own (R3); frontend proofs ignore it.
    pub(crate) static ROUTER_TABLES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: both parties use design A without its parity constraint (accepts the alias L = A·B + p).
    pub(crate) static NO_PARITY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: the prover sends these per-word values instead of the true ones (forged word claims).
    pub(crate) static FORGE_WORDS: std::cell::Cell<Option<WordForgery>> = const { std::cell::Cell::new(None) };
    /// Tests: the prover sends these values at the single table's merged row point instead of the true ones.
    pub(crate) static FORGE_MERGE: std::cell::Cell<Option<MergeForgery>> = const { std::cell::Cell::new(None) };
    /// Tests: the prover sends e_p + 1 (the pair table's part of the Router's final value).
    pub(crate) static FORGE_EP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: both parties merge the single table's rows (`Some(true)`) or not (`Some(false)`) whatever the size rule
    /// (cost measurements only).
    pub(crate) static MERGE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Design A: c_0 = A·B − (LO + 2^64·HI), c_1 = a_0·b_0 − lo_0 (parity, which excludes the alias h = −p).
fn design_a() -> DesignA {
    #[cfg(test)]
    if NO_PARITY.with(|c| c.get()) {
        return DesignA::without_parity();
    }
    DesignA::new()
}

/// [`block_words`] of four blocks in one pass over the chunks.
fn block_words4(mc: &Circuit, planes: &Planes, names: [&str; 4]) -> [Vec<u64>; 4] {
    let bases = names.map(|name| {
        let b = mc.blocks.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("block {name}"));
        assert_eq!(b.size, 64);
        b.base
    });
    let mut out: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; planes.words * 64]);
    let [o0, o1, o2, o3] = &mut out;
    o0.par_chunks_mut(64).zip(o1.par_chunks_mut(64)).zip(o2.par_chunks_mut(64)).zip(o3.par_chunks_mut(64)).enumerate().for_each_init(|| planes.buf(), |buf, (w, (((c0, c1), c2), c3))| {
        let cw = planes.chunk_into(w, buf);
        for (chunk, &base) in [c0, c1, c2, c3].into_iter().zip(&bases) {
            let mut m = [0u64; 64];
            m.copy_from_slice(&cw[base..base + 64]);
            transpose64(&mut m);
            chunk.copy_from_slice(&m);
        }
    });
    out
}

/// fpcheck's combined claim Σ_{w,f} weight[w][f]·bit~_{w,f}(r) = µ (over F_p) as BitZ's linear claim on
/// [`bitz::words::word_matrix`]`([a, b, lo, hi], t)`.
fn bitz_claim(bc: &fpcheck::BitClaim, t: usize) -> bitz::LinearClaim {
    let m = Mont::new(fpcheck::P);
    let r: Vec<u128> = bc.point.iter().map(|&x| fpcheck::field::canon(x)).collect();
    let weights: Vec<[u128; 64]> = bc.weights.iter().map(|w| std::array::from_fn(|f| fpcheck::field::canon(w[f]))).collect();
    bitz::words::bit_claim(&m, &r, &weights, fpcheck::field::canon(bc.value), t)
}

/// W̃_w(f ‖ r) for each word column w: Σ_j eq(r, j)·Σ_f eq(f, bit)·bit_f(word_w[j]), with the bit point and the
/// M-row point of BitZ's output ([`bitz::words::split_point`]).
fn word_values(words: &[&[u64]; 4], bit_point: &[K], row_point: &[K]) -> [K; 4] {
    let bt = ByteTables::new(&eq_table(bit_point));
    let s = row_point.len() / 2;
    let (lo, hi) = (eq_table(&row_point[..s]), eq_table(&row_point[s..]));
    words.map(|w| {
        hi.par_iter()
            .enumerate()
            .map(|(h, &eh)| {
                let base = h << s;
                eh * lo.iter().enumerate().fold(zero(), |a, (l, &el)| a + el * bt.sum_bits(&[w[base + l]]))
            })
            .reduce(zero, |a, b| a + b)
    })
}

/// The four word claims at BitZ's output point (f ‖ r): ã, b̃, lõ (DL-M2) and h̃i (DL-M1), from the per-word
/// values.
fn word_claims(out: &bitz::BitClaim, values: &[K]) -> Vec<Claim> {
    let (fp, _, rp) = bitz::words::split_point(&out.point, 2);
    let mut point = fp.to_vec();
    point.extend_from_slice(rp);
    [Segment::MA, Segment::MB, Segment::MLo, Segment::MHi]
        .into_iter()
        .zip(values)
        .map(|(seg, &value)| Claim { poly: Poly::Virtual(seg), point: point.clone(), value })
        .collect()
}

/// The verifier's split of BitZ's bit claim at (f ‖ σ ‖ r) (σ: the word selector): Σ_w eq(σ, w)·values[w] must
/// equal it. A false bit claim then leaves some word claim false (no challenge, no loss).
fn split_check(out: &bitz::BitClaim, values: &[K]) -> Result<()> {
    let (_, sp, _) = bitz::words::split_point(&out.point, 2);
    let es = eq_table(sp);
    if values.len() != 4 || es.iter().zip(values).fold(zero(), |a, (&e, &v)| a + e * v) != out.value {
        return Err(Error::Reject("M product: word values against BitZ's bit claim"));
    }
    Ok(())
}

/// Emit BitZ's internal phases in the timing format (`BINARY_JOLT_TIMING`).
fn report_bitz_times(t: &bitz::ProveTimes) {
    if std::env::var_os("BINARY_JOLT_TIMING").is_some() {
        for (name, secs) in [("mul.bitz.fold", t.fold), ("mul.bitz.grind", t.grind), ("mul.bitz.images", t.images), ("mul.bitz.gkr", t.gkr), ("mul.bitz.reduce", t.reduce)] {
            eprintln!("phase={name} secs={secs:.4}");
        }
    }
}

/// The product relation a·b = lo + 2^64·hi (and the parity row) on every M row: fpcheck design A over F_p, its
/// claims combined into one linear claim on the 256 bits per row, BitZ (Round 1) on those bits, then the four
/// word values at BitZ's output point. Returns the word claims on (a, b, lo, hi) for DL-M2 and DL-M1.
pub fn mul_prove<P: ParGrind + Labeled>(tr: &mut P, mc: &Circuit, planes: &Planes, l: usize, profile: &bitz::Profile) -> Result<Vec<Claim>> {
    let p = bitz_params(profile, l).map_err(|_| Error::Witness("BitZ profile"))?;
    mul_prove_with(tr, mc, planes, &p)
}

/// [`mul_prove`] with BitZ's shape `p` (2^(t+s−8) rows; [`table_bitz_params`]).
pub fn mul_prove_with<P: ParGrind + Labeled>(tr: &mut P, mc: &Circuit, planes: &Planes, p: &bitz::Params) -> Result<Vec<Claim>> {
    let [a, b, lo, hi] = block_words4(mc, planes, ["m.a", "m.b", "m.lo", "m.hi"]);
    if a.len() != 1 << (p.t + p.s - 8) {
        return Err(Error::Witness("M table size differs from 2^l"));
    }
    mul_prove_words_with(tr, [&a, &b, &lo, &hi], p)
}

/// [`mul_prove`] on the word columns [a, b, lo, hi] (2^ℓ words each).
pub fn mul_prove_words<P: ParGrind + Labeled>(tr: &mut P, words: [&[u64]; 4], profile: &bitz::Profile) -> Result<Vec<Claim>> {
    let l = words[0].len().trailing_zeros() as usize;
    let p = bitz_params(profile, l).map_err(|_| Error::Witness("BitZ profile"))?;
    mul_prove_words_with(tr, words, &p)
}

/// [`mul_prove_words`] with BitZ's shape `p`.
pub fn mul_prove_words_with<P: ParGrind + Labeled>(tr: &mut P, words: [&[u64]; 4], p: &bitz::Params) -> Result<Vec<Claim>> {
    let p = *p;
    if words[0].len() != 1 << (p.t + p.s - 8) {
        return Err(Error::Witness("word columns differ from BitZ's shape"));
    }
    tr.label(&mul_label(&p));
    let (out, values) = product_core_prove(tr, words, &p)?;
    Ok(word_claims(&out, &values))
}

/// The product relation's core on four word columns [a, b, lo, hi] (fpcheck design A, ρ, BitZ with `p`, the four
/// word values at BitZ's point, sent): BitZ's output claim and the values. Shared by the single table (M9′) and the
/// pair table (M16).
fn product_core_prove<P: ParGrind + Labeled>(tr: &mut P, words: [&[u64]; 4], p: &bitz::Params) -> Result<(bitz::BitClaim, [K; 4])> {
    let sys = design_a();
    let claims = {
        let _s = crate::timing::span("mul.fpcheck");
        fpcheck::prove(tr, &sys, &fpcheck::design_a::Words { a: words[0], b: words[1], lo: words[2], hi: words[3] })?
    };
    let bc = fpcheck::combine_prove(tr, &sys, &claims);
    let (out, times) = {
        let _s = crate::timing::span("mul.bitz");
        let claim = bitz_claim(&bc, p.t);
        let bits = bitz::words::word_matrix(&words, p.t);
        bitz::prove(tr, p, &claim, &bits)?
    };
    report_bitz_times(&times);
    let _s = crate::timing::span("mul.words");
    let (fp, _, rp) = bitz::words::split_point(&out.point, 2);
    #[allow(unused_mut)]
    let mut values = word_values(&words, fp, rp);
    #[cfg(test)]
    if let Some(forge) = FORGE_WORDS.with(|c| c.get()) {
        forge(&mut values, &out.point);
    }
    tr.send(&values);
    Ok((out, values))
}

/// Verifier of [`product_core_prove`] on 2^l rows: BitZ's output claim and the checked word values.
fn product_core_verify<V: VerifierTr + Labeled>(tr: &mut V, l: usize, p: &bitz::Params) -> Result<(bitz::BitClaim, Vec<K>)> {
    let sys = design_a();
    let claims = fpcheck::verify(tr, &sys, l)?;
    let bc = fpcheck::combine_verify(tr, &sys, &claims)?;
    let out = bitz::verify(tr, p, &bitz_claim(&bc, p.t))?;
    let values = tr.recv(4)?;
    split_check(&out, &values)?;
    Ok((out, values))
}

// ---------------------------------------------------------------------------------------------
// The pair table of design C (bitz.md M16)
// ---------------------------------------------------------------------------------------------

/// Grinding of the pair stage's 2-to-1 challenge β (loss 1): DL-M1's γ follows it with no message between, one
/// squeeze run of loss 2.
pub const G_PAIR_BETA: u32 = 1;

/// BitZ's shape for the pair table's 2^(ℓ′−1) pair rows (4 words each): t by the t rule at 2^(ℓ′ + 7) bits
/// ([`bitz_params`] at ℓ′ − 1), s = ℓ′ + 7 − t, with
/// the post-GKR rounds ground 2 bits: the operand and kind checks are evaluated at BitZ's point, so each post-GKR
/// round's challenge carries loss 2 + 1 (the layer-0 column rounds that draw the column point carry 3 + 1, within
/// their 2 bits).
pub fn pair_bitz_params(profile: &bitz::Profile, lp: usize) -> Result<bitz::Params> {
    if lp < crate::mtable::L_MIN {
        return Err(Error::Reject("pair table size"));
    }
    let mut p = bitz_params(profile, lp - 1)?;
    p.post_grind = 2;
    Ok(p)
}

/// The pair stage's domain separator: label ‖ ℓ′ ‖ t ‖ s (u64 LE) ‖ method.
fn pair_label(lp: usize, p: &bitz::Params) -> Vec<u8> {
    let mut v = b"magnetar/m-pair/fpcheck-bitz/v1".to_vec();
    for x in [lp, p.t, p.s] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    v.push((p.method == bitz::Method::Round1) as u8);
    v
}

/// The pair table's four Router claims at one row point (r ‖ β), from BitZ's point (f, σ, r), the word values
/// (x, y, w_lo, w_hi) at (f, r) and the 2-to-1 challenge β (bitz.md M16):
/// - the operands of both halves equal: x at (f, r‖0) and (f, r‖1) are v_x, so x(f, r‖β) = v_x; y likewise;
/// - w at (f, r‖0) = v_lo (the MUL's rd) and (f, r‖1) = v_hi (the MULHU's): w(f, r‖β) = (1 + β)v_lo + β·v_hi;
/// - the kinds: k = e_MUL on the low half, e_MULHU on the high half, at ρ = f[..4]:
///   k(ρ, r‖β) = (1 + β)·eq(ρ, MUL) + β·eq(ρ, MULHU).
fn pair_claims(point: &[K], values: &[K], beta: K) -> Vec<Claim> {
    let (fp, _, rp) = bitz::words::split_point(point, 2);
    let row: Vec<K> = rp.iter().copied().chain([beta]).collect();
    let at = |rho: &[K]| -> Vec<K> { rho.iter().chain(&row).copied().collect() };
    let one_b = one() + beta;
    let rho_k = &fp[..4];
    let kind = |op: MOp| eq_eval(rho_k, &bits_point(op.mop_bit() as usize, 4));
    vec![
        Claim { poly: Poly::Virtual(Segment::PX), point: at(fp), value: values[0] },
        Claim { poly: Poly::Virtual(Segment::PY), point: at(fp), value: values[1] },
        Claim { poly: Poly::Virtual(Segment::PW), point: at(fp), value: one_b * values[2] + beta * values[3] },
        Claim { poly: Poly::Virtual(Segment::PK), point: at(rho_k), value: one_b * kind(MOp::Mul) + beta * kind(MOp::Mulhu) },
    ]
}

/// The pair table's words: x, y and the MUL's w at the low half's cycles, and the MULHU's w at the high half's,
/// read from the CPU planes (the rv1, rv2 and wv columns of `circuit`). A task transposes a 64-cycle chunk's
/// three words once for the consecutive slots in it (τ′ is ascending in each half on the honest table).
pub fn pair_words(circuit: &crate::circuit::Circuit, planes: &crate::witness::Planes, ptau: &[u32]) -> [Vec<u64>; 4] {
    use crate::columns::roles;
    let seg = |r: &str| circuit.segments.get(r).filter(|v| v.len() == 64).expect("64-bit register column").clone();
    let (rv1, rv2, wv) = (seg(roles::RV1), seg(roles::RV2), seg(roles::WV));
    let half = ptau.len() / 2;
    let (lo, hi) = ptau.split_at(half);
    // The values of `cols` at cycle t, through a per-task cache of the last chunk's transpose.
    let values = |tau: &[u32], cols: &[&[usize]]| -> Vec<Vec<u64>> {
        let parts: Vec<Vec<Vec<u64>>> = tau
            .par_chunks(1 << 12)
            .map(|ts| {
                let mut out: Vec<Vec<u64>> = cols.iter().map(|_| Vec::with_capacity(ts.len())).collect();
                let mut cache: Vec<[u64; 64]> = vec![[0; 64]; cols.len()];
                let mut at = usize::MAX;
                // The register words are stored columns (also in compact planes).
                let slots: Vec<Vec<usize>> = cols.iter().map(|c| planes.slots(c)).collect();
                for &t in ts {
                    let w = t as usize / 64;
                    if w != at {
                        let cw = planes.stored_chunk(w);
                        for (m, c) in cache.iter_mut().zip(&slots) {
                            for (x, &z) in m.iter_mut().zip(c.iter()) {
                                *x = cw[z];
                            }
                            crate::witness::transpose64(m);
                        }
                        at = w;
                    }
                    for (o, m) in out.iter_mut().zip(&cache) {
                        o.push(m[t as usize % 64]);
                    }
                }
                out
            })
            .collect();
        (0..cols.len()).map(|k| parts.iter().flat_map(|p| p[k].iter().copied()).collect()).collect()
    };
    // Ports swapped on M rows (M2): x = rv2, y = rv1.
    let [x, y, w_lo]: [Vec<u64>; 3] = values(lo, &[&rv2, &rv1, &wv]).try_into().expect("three columns");
    let [w_hi]: [Vec<u64>; 1] = values(hi, &[&wv]).try_into().expect("one column");
    [x, y, w_lo, w_hi]
}

/// The pair stage (bitz.md M16): the product X·Y = W_lo + 2^64·W_hi (and the parity row) on every pair row by fpcheck
/// and BitZ, then β; returns the pair table's four Router claims at one row point. The words come from the CPU
/// planes (`circuit`'s register columns).
pub fn pair_prove<P: ParGrind + Labeled>(tr: &mut P, circuit: &crate::circuit::Circuit, planes: &crate::witness::Planes, ptau: &[u32], lp: usize, profile: &bitz::Profile) -> Result<Vec<Claim>> {
    if lp == crate::mtable::NO_TABLE || ptau.len() != 1 << lp || ptau.iter().any(|&t| t as usize >= planes.words * 64) {
        return Err(Error::Witness("pair table size"));
    }
    let p = pair_bitz_params(profile, lp).map_err(|_| Error::Witness("BitZ profile"))?;
    tr.label(&pair_label(lp, &p));
    let words = {
        let _s = crate::timing::span("pair.words");
        pair_words(circuit, planes, ptau)
    };
    let (out, values) = product_core_prove(tr, [&words[0], &words[1], &words[2], &words[3]], &p)?;
    tr.grind(G_PAIR_BETA);
    let beta = tr.challenge();
    Ok(pair_claims(&out.point, &values, beta))
}

/// Verifier of [`pair_prove`].
pub fn pair_verify<V: VerifierTr + Labeled>(tr: &mut V, lp: usize, profile: &bitz::Profile) -> Result<Vec<Claim>> {
    let p = pair_bitz_params(profile, lp)?;
    tr.label(&pair_label(lp, &p));
    let (out, values) = product_core_verify(tr, lp - 1, &p)?;
    tr.check_grind(G_PAIR_BETA)?;
    let beta = tr.challenge();
    Ok(pair_claims(&out.point, &values, beta))
}

/// Grinding of the single table's row-merge rounds (degree 2, loss 2).
pub const G_MERGE: u32 = 1;

/// Whether the single table's Router claims are merged to one row point (bitz.md M16.3): with a pair table, and while
/// ℓ ≤ n − 3. The merge costs about 65 ns per single-table row and saves two of the Router's row points, about 8 ns
/// per cycle (`madv::row_merge_cost_on_a_large_single_table`): it pays from ℓ ≤ n − 3 on (break-even at
/// n − ℓ = 3, 15 ms gained at n = 22, n − ℓ = 4; 36 ms lost at n − ℓ = 2). A function of (n, ℓ, ℓ′), all in the
/// parameter-set identity.
pub fn row_merge(n: usize, l: usize, lp: usize) -> bool {
    #[cfg(test)]
    if let Some(m) = MERGE_OVERRIDE.with(|c| c.get()) {
        return m;
    }
    lp != crate::mtable::NO_TABLE && l + 3 <= n
}

/// The single table's Router blocks.
pub const ROUTED_SINGLE: [Segment; 5] = [Segment::MX, Segment::MY, Segment::MW, Segment::MCc, Segment::MK];

/// Design C (bitz.md M16.3): the single table's Router claims, at the row points of M-Spartan, DL-M1 and DL-M2, become
/// claims at ONE row point r*, so the M Router has one row point per table. One γ ∈ K^k batches the k claims
/// B̃_i(ρ_i, r_i) = v_i; ℓ rounds of degree 2 prove Σ_j Σ_i γ_i eq(r_i, j)·g_i(j) = Σ_i γ_i v_i over the table's rows,
/// with g_i(j) = B̃_i(ρ_i, j) = Σ_f eq(ρ_i, f)·B_i,f(τ(j)); the prover then sends v*_i = g̃_i(r*), and the verifier
/// checks Σ_i γ_i eq(r_i, r*)·v*_i against the last round. Returns the claims B̃_i(ρ_i, r*) = v*_i, in order.
pub fn merge_rows_prove<P: ProverTr>(tr: &mut P, c: &Circuit, planes: &Planes, tau: &[u32], l: usize, claims: &[Claim]) -> Result<Vec<Claim>> {
    let _s = crate::timing::span("m.merge");
    // The source blocks are stored columns (compact CPU planes keep virtual.rom3): read in place.
    let blocks: Vec<(usize, usize)> = source_blocks(c).into_iter().map(|(b, w)| (planes.stored_range(b, w), w)).collect();
    let parsed = merge_inputs(c, l, claims)?;
    if tau.len() != 1 << l || planes.words * 64 <= tau.iter().copied().max().unwrap_or(0) as usize {
        return Err(Error::Witness("single table size"));
    }
    let gamma = tr.challenges(claims.len());
    // The source words of every row (bit f of block s at cycle τ(j)), read once from the planes.
    let words: Vec<[u64; 5]> = {
        let _s = crate::timing::span("m.merge.words");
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
    #[allow(unused_mut)]
    let mut vals: Vec<K> = parsed.iter().map(|&(s, rho, _)| eq_table(rho).iter().zip(&m[s]).fold(zero(), |a, (&e, &x)| a + e * x)).collect();
    #[cfg(test)]
    if let Some(forge) = FORGE_MERGE.with(|c| c.get()) {
        forge(&mut vals);
    }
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
        .map(|cl| match parse_claim(cl, [l, crate::mtable::NO_TABLE], &widths)? {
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

/// Verifier of [`mul_prove`].
pub fn mul_verify<V: VerifierTr + Labeled>(tr: &mut V, l: usize, profile: &bitz::Profile) -> Result<Vec<Claim>> {
    mul_verify_with(tr, l, &bitz_params(profile, l)?)
}

/// [`mul_verify`] with BitZ's shape `p` ([`table_bitz_params`]).
pub fn mul_verify_with<V: VerifierTr + Labeled>(tr: &mut V, l: usize, p: &bitz::Params) -> Result<Vec<Claim>> {
    if p.t + p.s != l + 8 {
        return Err(Error::Reject("BitZ's shape differs from the M table"));
    }
    tr.label(&mul_label(p));
    let (out, values) = product_core_verify(tr, l, p)?;
    Ok(word_claims(&out, &values))
}

// ---------------------------------------------------------------------------------------------
// The M Router (M7)
// ---------------------------------------------------------------------------------------------

const G_T: u32 = 1; // degree 2: loss 2
const G_KAPPA6: u32 = 3; // loss 6
const G_KAPPA4: u32 = 3; // loss 4; its run holds Trees M's first γ (loss 1): 5

/// The CPU source blocks of the M Router in ascending CPU z (M7 step 2): D.rest0, rv1, rv2, wv,
/// rom3; and the M block each one feeds.
const SOURCES: [(&str, Segment); 5] = [
    ("direct.rest0", Segment::MCc),
    ("virtual.rv1", Segment::MY),
    ("virtual.rv2", Segment::MX),
    ("virtual.wv", Segment::MW),
    ("virtual.rom3", Segment::MK),
];

/// The CPU blocks compact planes store besides the inputs and the direct blocks
/// ([`crate::witness::generate_compact`]): the M Router's source blocks (it reads them at the cycles
/// τ(j), in place) and the RAM address (every product tree pass over it would otherwise rebuild the
/// adder's operands).
pub fn stored_cpu_blocks() -> Vec<&'static str> {
    SOURCES.iter().map(|(name, _)| *name).chain(["virtual.ramaddr"]).collect()
}

/// The `SOURCES` index of the single table's block `seg` (compile-time).
const fn source_of(seg: Segment) -> usize {
    let mut i = 0;
    while i < SOURCES.len() {
        if SOURCES[i].1 as usize == seg as usize {
            return i;
        }
        i += 1;
    }
    panic!("not a Router block");
}

/// The pair table's Router blocks (bitz.md M16): each reads the source its single-table counterpart reads (PX as MX:
/// rv2, PY as MY: rv1, PW as MW: wv, PK as MK: rom3; no cc).
const PAIR_SOURCES: [(usize, Segment); 4] = [
    (source_of(Segment::MY), Segment::PY),
    (source_of(Segment::MX), Segment::PX),
    (source_of(Segment::MW), Segment::PW),
    (source_of(Segment::MK), Segment::PK),
];

pub const ROUTED: [Segment; 9] = [Segment::MX, Segment::MY, Segment::MW, Segment::MCc, Segment::MK, Segment::PX, Segment::PY, Segment::PW, Segment::PK];

/// The row variables of the Router's tables: [ℓ, ℓ′] (ℓ′ = `NO_TABLE` without a pair table).
pub type RowVars = [usize; 2];

/// The M tables the Router reads (prover): the single table's τ, the pair table's τ′ (empty without one),
/// and their row variables.
#[derive(Clone, Copy)]
pub struct MTabs<'a> {
    pub tau: &'a [u32],
    pub ptau: &'a [u32],
    pub ls: RowVars,
}

impl<'a> MTabs<'a> {
    /// The single table alone (no pair table).
    pub fn single(tau: &'a [u32], l: usize) -> Self {
        MTabs { tau, ptau: &[], ls: [l, crate::mtable::NO_TABLE] }
    }

    fn taus(&self) -> [&'a [u32]; 2] {
        [self.tau, self.ptau]
    }
}

/// Whether the parameters have a pair table.
fn has_pairs(ls: RowVars) -> bool {
    ls[1] != crate::mtable::NO_TABLE
}

/// (z base, width) of each source block in the CPU circuit, in `SOURCES` order.
fn source_blocks(c: &Circuit) -> Vec<(usize, usize)> {
    let v: Vec<(usize, usize)> = SOURCES
        .iter()
        .map(|(name, _)| {
            let b = c.blocks.iter().find(|b| b.name == *name).unwrap_or_else(|| panic!("block {name}"));
            (b.base, b.size)
        })
        .collect();
    assert!(v.windows(2).all(|p| p[0].0 < p[1].0), "sources in ascending z");
    v
}

/// The table (0: single, 1: pair) and source index of an M Router claim, with the claim's (ρ, r) split.
fn parse_claim<'a>(c: &'a Claim, ls: RowVars, widths: &[usize]) -> Result<(usize, usize, &'a [K], &'a [K])> {
    let Poly::Virtual(seg) = c.poly else { return Err(Error::Reject("M Router claim")) };
    let (table, s) = match SOURCES.iter().position(|(_, m)| *m == seg) {
        Some(s) => (0, s),
        None => match PAIR_SOURCES.iter().find(|(_, m)| *m == seg) {
            Some(&(s, _)) if has_pairs(ls) => (1, s),
            _ => return Err(Error::Reject("M Router claim block")),
        },
    };
    let lw = widths[s].trailing_zeros() as usize;
    if c.point.len() != lw + ls[table] {
        return Err(Error::Reject("M Router claim arity"));
    }
    let (rho, r) = c.point.split_at(lw);
    Ok((table, s, rho, r))
}

/// Output of the M Router: the Mosaic claim on D.rest0, the pool claims (rv1, rv2, wv, rom3)
/// and the weighted address claim Σ_j E(j) RA_{r_t}(j) on the bits τ_0..τ_{n−1} of M.T,
/// which Trees M proves with E as its root layer's row weight (R6). With a pair table (bitz.md M16)
/// the t phase's final value e_t splits into the single table's part (`addr`) and the pair table's
/// (`pair_addr`, on the bits of P.T), which the prover sends; each table's tree proves its part.
#[must_use = "the weighted address claims must be proved (tree::prove_weighted / tree::verify_weighted)"]
pub struct MRouterOut {
    pub rest0: Claim,
    pub pool: Vec<Claim>,
    pub addr: WeightedAddrClaim,
    pub pair_addr: Option<WeightedAddrClaim>,
}

/// The pair table's τ′ columns in its circuit ([`Circuit::pair_table`]): bits 0..n of p.T.
pub fn pair_tau_bits(n: usize) -> Vec<usize> {
    let bits = &Circuit::pair_table().segments["p.T"];
    assert!(n <= bits.len(), "τ′ has {} bits", bits.len());
    bits[..n].to_vec()
}

/// The κ draws and outputs (M7 steps 4, 5), shared by prover and verifier. `e_t` is the t phase's final
/// value; with a pair table, `e_p` is the pair table's part of it (sent by the prover).
#[allow(clippy::too_many_arguments)]
fn router_outputs(kappa6: &[K], kappa4: &[K], zeta: &[K], widths: &[usize], r_t: &[K], (mc, n): (&Circuit, usize), [weight, pweight]: [RootWeight; 2], ls: RowVars, e_t: K, e_p: Option<K>) -> MRouterOut {
    let mut out = Vec::new();
    let mut at = 0;
    for (s, &w) in widths.iter().enumerate() {
        let kap = if w == 64 { kappa6 } else { kappa4 };
        let e = eq_table(kap);
        let value = (0..w).fold(zero(), |acc, f| acc + e[f] * zeta[at + f]);
        let mut point = kap.to_vec();
        point.extend_from_slice(r_t);
        let poly = match s {
            0 => Poly::Committed(Component::Rest0),
            1 => Poly::Virtual(Segment::Rv1),
            2 => Poly::Virtual(Segment::Rv2),
            3 => Poly::Virtual(Segment::Wv),
            _ => Poly::Virtual(Segment::Rom3),
        };
        out.push(Claim { poly, point, value });
        at += w;
    }
    let rest0 = out.remove(0);
    let e_s = e_t - e_p.unwrap_or(zero());
    let addr = WeightedAddrClaim { bits: tau_bits(mc, n), rho: r_t.to_vec(), weight, n: ls[0], value: e_s };
    let pair_addr = e_p.map(|value| WeightedAddrClaim { bits: pair_tau_bits(n), rho: r_t.to_vec(), weight: pweight, n: ls[1], value });
    MRouterOut { rest0, pool: out, addr, pair_addr }
}

/// z_M columns of τ_0..τ_{n−1}.
pub fn tau_bits(mc: &Circuit, n: usize) -> Vec<usize> {
    mc.segments["m.T"][..n].to_vec()
}

/// The row weights of the Router's address claims (M7 step 4, R6; bitz.md M16), one per table: after
/// the t phase, e_t = Σ_tables Σ_j RA(r_t, j) E(j) with E(j) = Σ_r C_r eq(r, j) + γ_c eq(r_u, r_t),
/// one term per distinct row point r of the table's claims (first-occurrence order),
/// C_r = Σ_{i: r_i = r} γ_i Σ_f eq(ρ_i, f) ζ_{S(B_i), f}; the constant is the coverage pair's (its row
/// weight is 1 on every row of both tables). Shared by prover and verifier: both compute it from ζ.
fn router_weight(claims: &[Claim], gamma: &[K], ls: RowVars, widths: &[usize], zeta: &[K], (gamma_c, r_u): (K, &[K]), r_t: &[K]) -> Result<[RootWeight; 2]> {
    let offs: Vec<usize> = widths.iter().scan(0, |a, &w| {
        let o = *a;
        *a += w;
        Some(o)
    }).collect();
    let mut terms: [Vec<(Vec<K>, K)>; 2] = [Vec::new(), Vec::new()];
    for (c, &g) in claims.iter().zip(gamma) {
        let (table, s, rho, r) = parse_claim(c, ls, widths)?;
        let e = eq_table(rho);
        let v = g * (0..widths[s]).fold(zero(), |a, f| a + e[f] * zeta[offs[s] + f]);
        match terms[table].iter_mut().find(|(p, _)| p == r) {
            Some(t) => t.1 += v,
            None => terms[table].push((r.to_vec(), v)),
        }
    }
    let constant = gamma_c * eq_eval(r_u, r_t);
    Ok(terms.map(|terms| RootWeight { terms, constant }))
}

/// The pair table's part of the t phase's final value (prover, bitz.md M16): Σ_j E′(j)·eq(r_t, τ′(j)) with the pair
/// table's row weight E′.
fn pair_part(weight: &RootWeight, r_t: &[K], ptau: &[u32]) -> K {
    let et = SplitEq::new(r_t);
    let ws: Vec<SplitEq> = weight.terms.iter().map(|(r, _)| SplitEq::new(r)).collect();
    ptau.par_iter()
        .enumerate()
        .with_min_len(1 << 12)
        .map(|(j, &t)| ws.iter().zip(&weight.terms).fold(weight.constant, |a, (e, (_, c))| a + *c * e.at(j)) * et.at(t as usize))
        .reduce(zero, |a, b| a + b)
}

/// eq(r, x) for x < 2^len(r) as lo[x mod 2^s] · hi[x >> s] (s = len(r) / 2): the factors of an
/// `eq_table_par` entry, without its 2^len(r) table.
struct SplitEq {
    lo: Vec<K>,
    hi: Vec<K>,
    s: usize,
}

impl SplitEq {
    fn new(r: &[K]) -> Self {
        let s = r.len() / 2;
        SplitEq { lo: eq_table(&r[..s]), hi: eq_table(&r[s..]), s }
    }

    #[inline(always)]
    fn at(&self, x: usize) -> K {
        self.lo[x & ((1 << self.s) - 1)] * self.hi[x >> self.s]
    }
}

/// The row weight of one t-phase pair: H(t) = Σ_j weight(j)·[τ(j) = t]. A routed row point r has
/// weight eq(r, j); the coverage pair (M8, folded into the Router) has weight 1, so its H is
/// mcov(t) = Σ_j [τ(j) = t] (a parity in characteristic 2).
enum RowWeight {
    Eq(SplitEq),
    One,
}

impl RowWeight {
    #[inline(always)]
    fn at(&self, j: usize) -> K {
        match self {
            RowWeight::Eq(e) => e.at(j),
            RowWeight::One => one(),
        }
    }
}

/// The coverage pair's U with its first k = ρ.len() variables bound to ρ:
/// γ_c·eq(r_u[..k], ρ)·eq(r_u[k..], t), as a split eq with the scalar folded into its high factor.
fn cov_eq(gamma_c: K, r_u: &[K], rho: &[K]) -> SplitEq {
    let k = rho.len();
    let scale = gamma_c * eq_eval(&r_u[..k], rho);
    let mut e = SplitEq::new(&r_u[k..]);
    e.hi.iter_mut().for_each(|h| *h *= scale);
    e
}

/// The coverage pair of the fused t phase after round k = ρ.len() ≥ 1, without tables: H_c^(k)(t')
/// = Σ_{j: τ(j) >> k = t'} eq(ρ, τ(j) mod 2^k) comes from the rows, U_c^(k) from its split eq.
struct CovRound {
    eq_k: Vec<K>,
    u: SplitEq,
    k: usize,
}

impl CovRound {
    fn new(gamma_c: K, r_u: &[K], rho: &[K]) -> Self {
        CovRound { eq_k: eq_table(rho), u: cov_eq(gamma_c, r_u, rho), k: rho.len() }
    }

    /// H_c^(k) at 64-cycle block w's 64 >> k positions, from the block's rows in every table
    /// (`rows[i]` the block's positions in `views[i]`).
    #[inline]
    fn h(&self, views: &[RowView], rows: &[(usize, usize)], out: &mut [K]) {
        let mask = (1usize << self.k) - 1;
        out.fill(zero());
        for (v, &(j0, j1)) in views.iter().zip(rows) {
            for &t in &v.tau[j0..j1] {
                let t = t as usize & 63;
                out[t >> self.k] += self.eq_k[t & mask];
            }
        }
    }

    /// Block w's part of the next round's message (k ≤ 5: its pairs lie inside the block).
    fn msg(&self, views: &[RowView], rows: &[(usize, usize)], w: usize) -> (K, K) {
        let (mut x0, mut x2) = (zero(), zero());
        if rows.iter().all(|r| r.0 == r.1) {
            return (x0, x2);
        }
        let seg = 64 >> self.k;
        let mut h = [zero(); 32];
        self.h(views, rows, &mut h[..seg]);
        for i in 0..seg / 2 {
            let (u0, u1) = (self.u.at(seg * w + 2 * i), self.u.at(seg * w + 2 * i + 1));
            x0 += h[2 * i] * u0;
            x2 += (h[2 * i] + h[2 * i + 1]) * (u0 + u1);
        }
        (x0, x2)
    }
}

/// Points per group of the U tables: one row of a byte table holds a group's 4 sums (64 bytes).
const UG: usize = 4;

/// Byte subset-sum tables of one group of up to UG points: row (s, q, v) holds, for every point
/// of the group, Σ_{bit k of v} w_p(lane s, bit 8q + k) (zero for absent points).
struct UTables {
    rows: Vec<[u128; UG]>,
}

impl UTables {
    fn new(lane_w: &[&[Vec<K>]]) -> Self {
        let lanes = lane_w[0].len();
        let mut rows = vec![[0u128; UG]; lanes * 8 * 256];
        for s in 0..lanes {
            for q in 0..8 {
                let t = &mut rows[(s * 8 + q) * 256..(s * 8 + q + 1) * 256];
                for k in 0..8 {
                    let step = 1usize << k;
                    for v in 0..step {
                        for (p, w) in lane_w.iter().enumerate() {
                            t[v + step][p] = t[v][p] ^ w[s][8 * q + k].to_raw();
                        }
                    }
                }
            }
        }
        UTables { rows }
    }

    /// The group's sums for word `w` of lane s.
    #[inline(always)]
    fn add(&self, acc: &mut [u128; UG], s: usize, w: u64) {
        let base = s * 8 * 256;
        for q in 0..8 {
            let row = &self.rows[base + q * 256 + ((w >> (8 * q)) & 0xff) as usize];
            for (a, x) in acc.iter_mut().zip(row) {
                *a ^= x;
            }
        }
    }
}

/// U_r(t) = Σ_s Σ_f w_r(s, f) S_{s,f}(t) for every point r (weights over the source columns,
/// lanes `blocks` padded to 64 bits): per 64-cycle chunk the lanes are transposed and each
/// cycle's sums are byte-table lookups, UG points per table row. Every entry is written once
/// (no zero pass).
fn u_tables(planes: &Planes, blocks: &[(usize, usize)], weights: &[Vec<K>], t_len: usize) -> Vec<Vec<K>> {
    let gen = UGen::new(planes, blocks, weights);
    let mut u: Vec<Vec<K>> = weights.iter().map(|_| crate::pool::storage::<K>(t_len)).collect();
    let outs: Vec<Out> = u.iter_mut().map(|v| Out(v.spare_capacity_mut()[..t_len].as_mut_ptr() as *mut K)).collect();
    (0..t_len / 64).into_par_iter().for_each(|w| {
        gen.chunk(w, |p, t, x| {
            // SAFETY: entry 64 w + t < t_len of table p, written by this chunk only.
            unsafe { outs[p].0.add(64 * w + t).write(x) };
        });
    });
    for v in u.iter_mut() {
        // SAFETY: the pass above wrote all t_len entries (t_len is a multiple of 64).
        unsafe { v.set_len(t_len) };
    }
    u
}

/// A table's storage, written by disjoint parts in parallel tasks.
#[derive(Clone, Copy)]
struct Out(*mut K);
// SAFETY: every user writes disjoint entries from its tasks (see each use).
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The pointer (a method, so closures capture the Sync wrapper, not its field).
    #[inline(always)]
    fn ptr(self) -> *mut K {
        self.0
    }
}

/// Store x at p, bypassing the caches on x86-64: for tables far larger than the last-level cache,
/// whose lines a regular store would first read. The store is weakly ordered: the writing task
/// calls [`stream_fence`] before its data is read elsewhere.
///
/// # Safety
/// `p` is valid for a 16-byte write and 16-byte aligned (as every `K` in a table).
#[inline(always)]
unsafe fn stream(p: *mut K, x: K) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_stream_si128};
        _mm_stream_si128(p as *mut __m128i, std::mem::transmute::<u128, __m128i>(x.to_raw()));
    }
    #[cfg(not(target_arch = "x86_64"))]
    p.write(x);
}

/// Order this thread's [`stream`] stores before its later stores (the end of a parallel task).
#[inline(always)]
fn stream_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is baseline on x86-64.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
}

/// Tables at least this long (entries) are written with [`stream`] stores.
const STREAM_MIN: usize = 1 << 20;

/// The U_r values of a 64-cycle chunk (see [`u_tables`]).
struct UGen<'a> {
    planes: &'a Planes,
    /// (stored slot, width) of each source block.
    blocks: Vec<(usize, usize)>,
    groups: Vec<std::ops::Range<usize>>,
    tabs: Vec<UTables>,
}

impl<'a> UGen<'a> {
    fn new(planes: &'a Planes, blocks: &'a [(usize, usize)], weights: &[Vec<K>]) -> Self {
        let lane_w: Vec<Vec<Vec<K>>> = weights
            .iter()
            .map(|w| {
                let mut at = 0;
                blocks
                    .iter()
                    .map(|&(_, wd)| {
                        let mut v = vec![zero(); 64];
                        v[..wd].copy_from_slice(&w[at..at + wd]);
                        at += wd;
                        v
                    })
                    .collect()
            })
            .collect();
        let groups: Vec<std::ops::Range<usize>> = (0..weights.len().div_ceil(UG)).map(|g| g * UG..((g + 1) * UG).min(weights.len())).collect();
        let tabs = groups.iter().map(|g| UTables::new(&lane_w[g.clone()].iter().map(|w| &w[..]).collect::<Vec<_>>())).collect();
        // Stored slots of the blocks (compact CPU planes keep every source block).
        let blocks = blocks.iter().map(|&(b, w)| (planes.stored_range(b, w), w)).collect();
        UGen { planes, blocks, groups, tabs }
    }

    /// Evaluate each U on the six low coordinates directly from bit planes.
    /// A column's 64-bit mask selects equality weights shared by every routed point.
    fn folded_chunk(&self, w: usize, eq: &ByteTables, weights: &[Vec<K>], sums: &mut [crate::simd::Wide]) {
        sums.fill(crate::simd::Wide::zero());
        let chunk = self.planes.stored_chunk(w);
        let mut offset = 0;
        for &(start, width) in &self.blocks {
            for (i, &mask) in chunk[start..start + width].iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                let mass = crate::simd::Mul::new(eq.sum_bits(&[mask]));
                for (sum, row) in sums.iter_mut().zip(weights) {
                    let weight = row[offset + i];
                    if weight != zero() {
                        sum.madd(&mass, crate::simd::V::of(weight));
                    }
                }
            }
            offset += width;
        }
    }

    /// f(p, t, U_p(64 w + t)) for every point p and t < 64.
    #[inline]
    fn chunk(&self, w: usize, mut f: impl FnMut(usize, usize, K)) {
        let cw = self.planes.stored_chunk(w);
        let mut lanes = [[0u64; 64]; 5];
        for (lane, &(base, wd)) in lanes.iter_mut().zip(&self.blocks) {
            lane[..wd].copy_from_slice(&cw[base..base + wd]);
            transpose64(lane);
        }
        for t in 0..64 {
            for (g, tb) in self.groups.iter().zip(&self.tabs) {
                let mut acc = [0u128; UG];
                for (s, lane) in lanes.iter().enumerate() {
                    if lane[t] != 0 {
                        tb.add(&mut acc, s, lane[t]);
                    }
                }
                for (k, p) in g.clone().enumerate() {
                    f(p, t, K::from_raw(acc[k]));
                }
            }
        }
    }
}

/// The rows j0 .. j1 with τ(j) in t0 .. t0 + len, for a non-decreasing τ.
#[inline]
fn rows_of(tau: &[u32], t0: usize, len: usize) -> (usize, usize) {
    let j0 = tau.partition_point(|&t| (t as usize) < t0);
    (j0, j0 + tau[j0..].partition_point(|&t| (t as usize) < t0 + len))
}

/// One table's rows in cycle order for the fused t phase: τ ascending, with each position's row in
/// the table (`idx`; `None` when the table's own order is ascending, as the honest single table's).
/// The pair table's τ′ is not ascending (its halves interleave MULs and MULHUs), so the prover walks
/// it through this index (prover-only: the messages are those of the tables in row order).
struct RowView<'a> {
    tau: std::borrow::Cow<'a, [u32]>,
    idx: Option<Vec<u32>>,
}

impl<'a> RowView<'a> {
    fn new(tau: &'a [u32]) -> Self {
        if sorted(tau) {
            return RowView { tau: std::borrow::Cow::Borrowed(tau), idx: None };
        }
        let mut keyed: Vec<u64> = tau.par_iter().enumerate().map(|(j, &t)| ((t as u64) << 32) | j as u64).collect();
        keyed.par_sort_unstable();
        RowView { tau: std::borrow::Cow::Owned(keyed.par_iter().map(|&k| (k >> 32) as u32).collect()), idx: Some(keyed.par_iter().map(|&k| k as u32).collect()) }
    }

    /// The table row at position k.
    #[inline(always)]
    fn row(&self, k: usize) -> usize {
        self.idx.as_ref().map_or(k, |i| i[k] as usize)
    }
}

/// H_r(t0 + i) for i < out.len() into `out`, from positions j0 .. j1 of a view ([`rows_of`]).
#[inline]
fn h_chunk(e: &RowWeight, v: &RowView, (j0, j1): (usize, usize), t0: usize, out: &mut [K]) {
    out.fill(zero());
    for k in j0..j1 {
        out[v.tau[k] as usize - t0] += e.at(v.row(k));
    }
}

/// The t phase Σ_t Σ_r H_r(t) U_r(t) for a non-decreasing τ. The first six rounds only fold
/// 64-cycle blocks containing a routed row. At that point, the bit planes give the folded U in
/// each empty block. The remaining rounds run on the compact tables for all blocks.
/// The coverage pair has no table until then. Its U is an eq and its H comes from the rows
/// ([`CovRound`]). Messages and challenges agree with [`product_rounds`] on the full tables.
#[allow(clippy::too_many_arguments)]
fn t_phase_sorted<P: ProverTr>(tr: &mut P, planes: &Planes, blocks: &[(usize, usize)], weights: &[Vec<K>], points: &[(usize, &[K])], (gamma_c, r_u): (K, &[K]), views: &[RowView], n: usize, mut claim: K, grind: u32) -> (Vec<K>, K) {
    let t_len = 1usize << n;
    // The routed row points (each in its table), then the coverage pair (row weight 1 on every row of
    // every table, U = γ_c eq(r_u, ·)).
    let nr = points.len();
    let eqs: Vec<RowWeight> = points.iter().map(|(_, r)| RowWeight::Eq(SplitEq::new(r))).chain([RowWeight::One]).collect();
    let np = eqs.len();
    let table_of: Vec<usize> = points.iter().map(|p| p.0).collect();
    let cov = cov_eq(gamma_c, r_u, &[]);
    let gen = UGen::new(planes, blocks, weights);
    let add = |p: (K, K), q: (K, K)| (p.0 + q.0, p.1 + q.1);
    // Padding-aware: the blocks of the planes' tail chunks hold no M row (checked), so H is zero
    // there and they add nothing to any message, and U is one value per point there (from the
    // tail's words): they are neither generated nor folded, and enter the compact tables as
    // (0, U(tail)).
    //
    // The M table's unused rows point at cycle T - 1. With an odd count of them the CPU tail stops
    // one chunk early and holds no M row; with an even count it runs to the end, so the last chunk
    // (T - 1's) is left out of this phase's tail instead of losing the whole tail (review p2-n1).
    let tail = {
        let t = planes.tail_chunks();
        let empty = |r: &std::ops::Range<usize>| {
            views.iter().all(|v| {
                let (a, b) = rows_of(&v.tau, 64 * r.start, 64 * r.len());
                a == b
            })
        };
        if t.is_empty() {
            0..0
        } else if empty(&t) {
            t
        } else if t.len() > 1 && empty(&(t.start..t.end - 1)) {
            t.start..t.end - 1
        } else {
            0..0
        }
    };
    #[cfg(test)]
    t_phase_probe::record(planes, !tail.is_empty());
    let ut: Vec<K> = if tail.is_empty() {
        Vec::new()
    } else {
        let mut ut = vec![zero(); nr];
        gen.chunk(tail.start, |p, t, x| {
            if t == 0 {
                ut[p] = x;
            }
        });
        ut
    };
    let blocks = t_len / 64;
    // Block w's positions in view i are starts[i][w] .. starts[i][w + 1].
    let starts: Vec<Vec<usize>> = views.iter().map(|v| (0..=blocks).into_par_iter().map(|w| v.tau.partition_point(|&t| (t as usize) < 64 * w)).collect()).collect();
    // At most two tables (single and pair); unused entries are empty.
    let rows = |w: usize| -> [(usize, usize); 2] {
        let mut out = [(0usize, 0usize); 2];
        for (o, s) in out.iter_mut().zip(&starts) {
            *o = (s[w], s[w + 1]);
        }
        out
    };
    // Until six low variables are bound, H is identically zero on each block
    // containing no routed row. Its U is still needed at the compact level.
    // Generate that value once, after those six challenges are known.
    let mut occupied = Vec::new();
    let slots: Vec<_> = (0..blocks).map(|w| {
        if rows(w).iter().any(|&(a, b)| a < b) {
            occupied.push(w);
            Some(occupied.len() - 1)
        } else {
            None
        }
    }).collect();
    let stored_len = 64 * occupied.len();
    let mut u: Vec<Vec<K>> = (0..nr).map(|_| crate::pool::storage::<K>(stored_len)).collect();
    let (c0, c2) = {
        let _s = crate::timing::span("m.router.u");
        let outs: Vec<Out> = u.iter_mut().map(|v| Out(v.spare_capacity_mut()[..stored_len].as_mut_ptr() as *mut K)).collect();
        let m = occupied.par_iter().enumerate()
            .fold(
                || (zero(), zero(), vec![[zero(); 64]; np]),
                |(mut x0, mut x2, mut uv), (slot, &w)| {
                    gen.chunk(w, |p, t, x| {
                        uv[p][t] = x;
                    });
                    for (out, uv) in outs.iter().zip(&uv) {
                        for (t, &x) in uv.iter().enumerate() {
                            // SAFETY: entry 64 slot + t < stored_len of the table (16-byte aligned), written
                            // by this chunk only; the task fences before returning.
                            unsafe { stream(out.0.add(64 * slot + t), x) };
                        }
                    }
                    stream_fence();
                    let rows = rows(w);
                    for (t, o) in uv[nr].iter_mut().enumerate() {
                        *o = cov.at(64 * w + t);
                    }
                    let mut h = [zero(); 64];
                    let mut part = [zero(); 64];
                    for (p, (e, uv)) in eqs.iter().zip(&uv).enumerate() {
                        if p < nr {
                            h_chunk(e, &views[table_of[p]], rows[table_of[p]], 64 * w, &mut h);
                        } else {
                            // Coverage: every table's rows.
                            h.fill(zero());
                            for (v, &rr) in views.iter().zip(&rows) {
                                h_chunk(e, v, rr, 64 * w, &mut part);
                                h.iter_mut().zip(&part).for_each(|(a, &b)| *a += b);
                            }
                        }
                        for j in 0..32 {
                            let (h0, h1) = (h[2 * j], h[2 * j + 1]);
                            if h0 != zero() || h1 != zero() {
                                x0 += h0 * uv[2 * j];
                                x2 += (h0 + h1) * (uv[2 * j] + uv[2 * j + 1]);
                            }
                        }
                    }
                    (x0, x2, uv)
                },
            )
            .map(|(x0, x2, _)| (x0, x2))
            .reduce(|| (zero(), zero()), add);
        m
    };
    let _s = crate::timing::span("m.router.t");
    let c1 = claim + c2;
    let mut r = prove_round(tr, &[c0, c1, c2], grind);
    claim = c0 + r * (c1 + r * c2);
    // The first rounds fold in place, block by block: block w of U_r (entries 64 w .. 64 w + 63)
    // holds after round k ≥ 1 the 32 >> (k − 1) values of H_r^(k) then those of U_r^(k) at
    // positions (32 >> (k − 1)) w .. — so no table is allocated and every write lands on lines the
    // task has just read. Round 1 regenerates H from its rows. A message pair lies inside a block
    // up to round 5; then the blocks' values move to compact tables for the remaining rounds. The
    // coverage pair's message comes from [`CovRound`] each round, and its compact tables from it too.
    let span_b = crate::timing::span("m.router.t1");
    const IN_PLACE: usize = 5;
    let outs: Vec<Out> = u.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
    let mut msg;
    // Fold a block's two segments (h then u, `seg` values each) by r into its first seg values,
    // returning the message of the new pairs (seg / 4 of them).
    let fold_block = |blk: *mut K, h: &[K], us: &[K], seg: usize, r: K| -> (K, K) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        if seg >= 16 {
            // SAFETY: blk holds seg (>= 16) writable, 16-byte aligned entries; h and us are copies.
            return unsafe { crate::intmul::fold_pair_chunk(h, us, blk, blk.add(seg / 2), seg / 2, r, false) };
        }
        let (mut x0, mut x2) = (zero(), zero());
        let half = seg / 2;
        let f = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
        for j in 0..half / 2 {
            let (a0, a1, b0, b1) = (f(h, 2 * j), f(h, 2 * j + 1), f(us, 2 * j), f(us, 2 * j + 1));
            // SAFETY: entries below seg of the block, written by this task only.
            unsafe {
                blk.add(2 * j).write(a0);
                blk.add(2 * j + 1).write(a1);
                blk.add(half + 2 * j).write(b0);
                blk.add(half + 2 * j + 1).write(b1);
            }
            x0 += a0 * b0;
            x2 += (a0 + a1) * (b0 + b1);
        }
        (x0, x2)
    };
    {
        // Round 1: H from its rows, U from the block.
        let cov = CovRound::new(gamma_c, r_u, &[r]);
        msg = occupied.par_iter().enumerate()
            .fold(
                || (zero(), zero()),
                |(mut x0, mut x2), (slot, &w)| {
                    let mut h = [zero(); 64];
                    let rows = rows(w);
                    let (y0, y2) = cov.msg(views, &rows[..views.len()], w);
                    x0 += y0;
                    x2 += y2;
                    for p in 0..nr {
                        h_chunk(&eqs[p], &views[table_of[p]], rows[table_of[p]], 64 * w, &mut h);
                        // SAFETY: block w of table p, read then written by this task only.
                        let blk = unsafe { outs[p].ptr().add(64 * slot) };
                        let us: [K; 64] = std::array::from_fn(|i| unsafe { *blk.add(i) });
                        let (y0, y2) = fold_block(blk, &h, &us, 64, r);
                        x0 += y0;
                        x2 += y2;
                    }
                    (x0, x2)
                },
            )
            .reduce(|| (zero(), zero()), add);
    }
    let mut point = vec![r];
    for k in 2..=IN_PLACE {
        let c1 = claim + msg.1;
        r = prove_round(tr, &[msg.0, c1, msg.1], grind);
        claim = msg.0 + r * (c1 + r * msg.1);
        point.push(r);
        let seg = 64 >> (k - 1); // values per segment before this fold
        let cov = CovRound::new(gamma_c, r_u, &point);
        msg = occupied.par_iter().enumerate()
            .with_min_len(64)
            .fold(
                || (zero(), zero()),
                |(mut x0, mut x2), (slot, &w)| {
                    let (y0, y2) = cov.msg(views, &rows(w)[..views.len()], w);
                    x0 += y0;
                    x2 += y2;
                    for out in &outs {
                        // SAFETY: block w of the table, read then written by this task only.
                        let blk = unsafe { out.ptr().add(64 * slot) };
                        let src: [K; 64] = std::array::from_fn(|i| if i < 2 * seg { unsafe { *blk.add(i) } } else { zero() });
                        let (y0, y2) = fold_block(blk, &src[..seg], &src[seg..2 * seg], seg, r);
                        x0 += y0;
                        x2 += y2;
                    }
                    (x0, x2)
                },
            )
            .reduce(|| (zero(), zero()), add);
    }
    // Round IN_PLACE + 1: fold the blocks' last pairs (2 values per segment) into compact tables.
    let c1 = claim + msg.1;
    r = prove_round(tr, &[msg.0, c1, msg.1], grind);
    claim = msg.0 + r * (c1 + r * msg.1);
    point.push(r);
    let seg = 64 >> IN_PLACE;
    assert_eq!(seg, 2);
    let mut compact = Tables::new(2 * np, blocks);
    let low_weights = ByteTables::new(&eq_table(&point));
    let destinations: Vec<_> = (0..2 * nr).map(|p| compact.out(p)).collect();
    (0..blocks).into_par_iter().for_each_init(|| vec![crate::simd::Wide::zero(); nr], |sums, w| {
        if slots[w].is_none() && !tail.contains(&w) {
            gen.folded_chunk(w, &low_weights, weights, sums);
        }
        for (p, out) in outs.iter().enumerate() {
            let (h, u) = if let Some(slot) = slots[w] {
                // SAFETY: this occupied slot holds two H values followed by two U values after round five.
                let block = unsafe { std::slice::from_raw_parts(out.ptr().add(64 * slot), 4) };
                (block[0] + r * (block[0] + block[1]), block[2] + r * (block[2] + block[3]))
            } else if tail.contains(&w) {
                (zero(), ut[p])
            } else {
                (zero(), sums[p].get())
            };
            // SAFETY: each worker owns index w in all destination tables.
            unsafe {
                destinations[2 * p].ptr().add(w).write(h);
                destinations[2 * p + 1].ptr().add(w).write(u);
            }
        }
    });
    let cov = CovRound::new(gamma_c, r_u, &point);
    compact.fill(2 * nr, |w| {
        let mut h = [zero()];
        cov.h(views, &rows(w)[..views.len()], &mut h);
        h[0]
    });
    compact.fill(2 * nr + 1, |w| cov.u.at(w));
    // SAFETY: every table was filled above.
    unsafe { compact.written() };
    for v in u {
        crate::pool::give(v);
    }
    drop(span_b);
    let _span_r = crate::timing::span("m.router.trest");
    let first = (0..np).map(|p| pair_msg(compact.table(2 * p), compact.table(2 * p + 1), blocks)).fold((zero(), zero()), add);
    let (rest, claim, _) = rounds_from(tr, vec![compact], claim, first, n - 1 - IN_PLACE, grind);
    point.extend(rest);
    (point, claim)
}

/// Whether τ is non-decreasing (the honest table: M cycles ascending, then padding at T − 1).
fn sorted(tau: &[u32]) -> bool {
    tau.par_windows(2).all(|w| w[0] <= w[1])
}

/// H(t) = Σ_j weight(j) [τ(j) = t] for t < t_len. For a non-decreasing τ, ranges of t are
/// filled in parallel from their (contiguous) rows; otherwise the rows are scattered in order.
fn h_table(e: &RowWeight, tau: &[u32], t_len: usize, tau_sorted: bool) -> Result<Vec<K>> {
    if tau.par_iter().any(|&t| t as usize >= t_len) {
        return Err(Error::Witness("M Router: tau beyond the trace"));
    }
    let mut h = crate::pool::storage::<K>(t_len);
    let spare = &mut h.spare_capacity_mut()[..t_len];
    if tau_sorted {
        const CH: usize = 1 << 14;
        spare.par_chunks_mut(CH).enumerate().for_each(|(c, out)| {
            out.iter_mut().for_each(|o| {
                o.write(zero());
            });
            // SAFETY: every entry of the chunk was just written.
            let out = unsafe { &mut *(out as *mut [std::mem::MaybeUninit<K>] as *mut [K]) };
            let t0 = c * CH;
            let j0 = tau.partition_point(|&t| (t as usize) < t0);
            let j1 = tau.partition_point(|&t| (t as usize) < t0 + out.len());
            for (j, &t) in tau.iter().enumerate().take(j1).skip(j0) {
                out[t as usize - t0] += e.at(j);
            }
        });
        // SAFETY: the chunks wrote all t_len entries.
        unsafe { h.set_len(t_len) };
    } else {
        spare.par_iter_mut().for_each(|o| {
            o.write(zero());
        });
        // SAFETY: every entry was just written.
        unsafe { h.set_len(t_len) };
        for (j, &t) in tau.iter().enumerate() {
            h[t as usize] += e.at(j);
        }
    }
    Ok(h)
}

/// (Σ_j a(2j) b(2j), Σ_j (a(2j) + a(2j+1))(b(2j) + b(2j+1))) over the first `len` positions.
fn pair_msg(a: &[K], b: &[K], len: usize) -> (K, K) {
    a[..len]
        .par_chunks(2)
        .zip(b[..len].par_chunks(2))
        .with_min_len(1 << 12)
        .fold(
            || (zero(), zero()),
            |(x0, x2), (a, b)| (x0 + a[0] * b[0], x2 + (a[0] + a[1]) * (b[0] + b[1])),
        )
        .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1))
}

/// Fold positions 0 .. 2 len' of a, b by r into positions 0 .. len' of da, db (len' = da.len()),
/// returning the next round's message (zero when len' = 1).
// The portable chunk loop accumulates into the fold state; the x86-64 path returns before it.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"), allow(unused_mut))]
fn fold_pair_msg(a: &[K], b: &[K], da: &mut [MaybeUninit<K>], db: &mut [MaybeUninit<K>], r: K) -> (K, K) {
    let half = da.len();
    if half == 1 {
        da[0].write(a[0] + r * (a[0] + a[1]));
        db[0].write(b[0] + r * (b[0] + b[1]));
        return (zero(), zero());
    }
    const CH: usize = 1 << 12;
    let nt = half >= STREAM_MIN;
    da.par_chunks_mut(CH)
        .zip(db.par_chunks_mut(CH))
        .enumerate()
        .fold(
            || (zero(), zero()),
            |(mut x0, mut x2), (c, (oa, ob))| {
                let (sa, sb) = (&a[2 * c * CH..], &b[2 * c * CH..]);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
                {
                    // SAFETY: oa, ob are this chunk of the destinations (16-byte aligned K), sa, sb
                    // hold 2 oa.len() elements; the task fences below.
                    let (y0, y2) = unsafe { crate::intmul::fold_pair_chunk(sa, sb, oa.as_mut_ptr() as *mut K, ob.as_mut_ptr() as *mut K, oa.len(), r, nt) };
                    if nt {
                        stream_fence();
                    }
                    return (x0 + y0, x2 + y2);
                }
                #[allow(unreachable_code)]
                for j in 0..oa.len() / 2 {
                    let i = 4 * j;
                    let a0 = sa[i] + r * (sa[i] + sa[i + 1]);
                    let a1 = sa[i + 2] + r * (sa[i + 2] + sa[i + 3]);
                    let b0 = sb[i] + r * (sb[i] + sb[i + 1]);
                    let b1 = sb[i + 2] + r * (sb[i + 2] + sb[i + 3]);
                    if nt {
                        // SAFETY: the four entries lie in this chunk of the destinations (16-byte
                        // aligned K); the task fences below.
                        unsafe {
                            stream(oa.as_mut_ptr().add(2 * j) as *mut K, a0);
                            stream(oa.as_mut_ptr().add(2 * j + 1) as *mut K, a1);
                            stream(ob.as_mut_ptr().add(2 * j) as *mut K, b0);
                            stream(ob.as_mut_ptr().add(2 * j + 1) as *mut K, b1);
                        }
                    } else {
                        oa[2 * j].write(a0);
                        oa[2 * j + 1].write(a1);
                        ob[2 * j].write(b0);
                        ob[2 * j + 1].write(b1);
                    }
                    x0 += a0 * b0;
                    x2 += (a0 + a1) * (b0 + b1);
                }
                if nt {
                    stream_fence();
                }
                (x0, x2)
            },
        )
        .reduce(|| (zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1))
}

/// Dense multi-product degree-2 rounds Σ_x Σ_p a_p(x) b_p(x) = claim, low variable first, sent as
/// (c0, c1, c2) (the messages of `sumcheck::dense_product_rounds`, batched over the products). Each
/// round folds and computes the next message in one pass per product, between two buffers per
/// table (the second half as long), so no table is allocated after the first round. Returns the
/// challenges, the final claim and every table's value at the point.
fn product_rounds<P: ProverTr>(tr: &mut P, pairs: Vec<(Vec<K>, Vec<K>)>, claim: K, rounds: usize, grind: u32) -> (Vec<K>, K, Vec<(K, K)>) {
    let n = 1usize << rounds;
    assert!(rounds >= 1 && pairs.iter().all(|(a, b)| a.len() == n && b.len() == n));
    let mut t = Tables::new(2 * pairs.len(), n);
    for (p, (a, b)) in pairs.into_iter().enumerate() {
        t.fill(2 * p, |i| a[i]);
        t.fill(2 * p + 1, |i| b[i]);
        crate::pool::give(a);
        crate::pool::give(b);
    }
    // SAFETY: every table was filled above.
    unsafe { t.written() };
    let first = (0..t.count / 2).map(|p| pair_msg(t.table(2 * p), t.table(2 * p + 1), n)).fold((zero(), zero()), |p, q| (p.0 + q.0, p.1 + q.1));
    rounds_from(tr, vec![t], claim, first, rounds, grind)
}

/// `count` tables of `len` entries in one pooled buffer (table i at i len): one large allocation,
/// which the table pool keeps between proofs, instead of many fresh ones.
struct Tables {
    buf: Vec<K>,
    count: usize,
    len: usize,
}

impl Tables {
    /// Storage for the tables (written through [`Tables::out`] / [`Tables::fill`], then marked
    /// with [`Tables::written`]).
    fn new(count: usize, len: usize) -> Self {
        let mut buf = crate::pool::storage::<K>(count * len);
        buf.clear();
        Tables { buf, count, len }
    }

    /// Table i's storage.
    fn out(&mut self, i: usize) -> Out {
        Out(self.buf.spare_capacity_mut()[i * self.len..(i + 1) * self.len].as_mut_ptr() as *mut K)
    }

    /// Table i := [f(0), .., f(len − 1)], in parallel.
    fn fill(&mut self, i: usize, f: impl Fn(usize) -> K + Sync) {
        let len = self.len;
        self.buf.spare_capacity_mut()[i * len..(i + 1) * len].par_iter_mut().with_min_len(1 << 12).enumerate().for_each(|(k, o)| {
            o.write(f(k));
        });
    }

    /// Mark every table written.
    ///
    /// # Safety
    /// Every entry of every table was written.
    unsafe fn written(&mut self) {
        self.buf.set_len(self.count * self.len);
    }

    fn table(&self, i: usize) -> &[K] {
        &self.buf[i * self.len..(i + 1) * self.len]
    }
}

impl Drop for Tables {
    fn drop(&mut self) {
        crate::pool::give(std::mem::take(&mut self.buf));
    }
}

/// [`product_rounds`] from groups of tables (pairs 2p, 2p + 1 of each group) of 2^rounds positions
/// whose first message (c0, c2) is known. Each round folds every pair into one new buffer (half
/// as long), and the folded buffers go back to the table pool for the next round's buffer.
fn rounds_from<P: ProverTr>(tr: &mut P, mut cur: Vec<Tables>, mut claim: K, first: (K, K), rounds: usize, grind: u32) -> (Vec<K>, K, Vec<(K, K)>) {
    assert!(cur.iter().all(|t| t.len == 1usize << rounds && t.count % 2 == 0));
    let count: usize = cur.iter().map(|t| t.count).sum();
    let add = |p: (K, K), q: (K, K)| (p.0 + q.0, p.1 + q.1);
    let (mut c0, mut c2) = first;
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        let half = cur[0].len / 2;
        let mut next = Tables::new(count, half);
        let pairs: Vec<(&[K], &[K])> = cur.iter().flat_map(|t| (0..t.count / 2).map(move |p| (t.table(2 * p), t.table(2 * p + 1)))).collect();
        (c0, c2) = pairs
            .iter()
            .enumerate()
            .map(|(p, (a, b))| {
                let (da, db) = (next.out(2 * p), next.out(2 * p + 1));
                // SAFETY: tables 2p and 2p + 1 of the new buffer (half entries each, inside its
                // capacity), written only here.
                let (da, db) = unsafe { (std::slice::from_raw_parts_mut(da.ptr() as *mut MaybeUninit<K>, half), std::slice::from_raw_parts_mut(db.ptr() as *mut MaybeUninit<K>, half)) };
                fold_pair_msg(a, b, da, db, r)
            })
            .fold((zero(), zero()), add);
        drop(pairs);
        // SAFETY: every table of the new buffer was folded into above.
        unsafe { next.written() };
        cur = vec![next];
    }
    let t = &cur[0];
    let finals = (0..count / 2).map(|p| (t.table(2 * p)[0], t.table(2 * p + 1)[0])).collect();
    (point, claim, finals)
}

/// The M Router's batched claim Σ_i γ_i v_i + γ_c v_c (M7 step 1; γ = (γ_1..γ_m, γ_c)).
fn router_claim(claims: &[Claim], mcov: &Claim, gamma_all: &[K]) -> K {
    let (gamma, gamma_c) = (&gamma_all[..claims.len()], gamma_all[claims.len()]);
    claims.iter().zip(gamma).fold(gamma_c * mcov.value, |a, (c, &g)| a + g * c.value)
}

/// Checks of the Router's inputs shared by prover and verifier; returns r_u.
fn router_inputs<'a>(c: &Circuit, n: usize, ls: RowVars, claims: &[Claim], mcov: &'a Claim) -> Result<&'a [K]> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    if claims.is_empty() {
        return Err(Error::Reject("M Router inputs"));
    }
    for cl in claims {
        parse_claim(cl, ls, &widths)?;
    }
    coverage_point(mcov, n)
}

/// The Router's t phase (M7 step 2) for the batching coefficients `gamma_all`: its n rounds on
/// `tr` (alone, or in lockstep inside DL-B through a channel transcript, R3). Returns (r_t, e_t).
/// With a pair table (bitz.md M16) each row point belongs to one table and H reads that table's τ;
/// the coverage pair's H counts the slots of both tables.
#[allow(clippy::too_many_arguments)]
fn router_t_phase<P: ProverTr>(tr: &mut P, c: &Circuit, planes: &Planes, tabs: MTabs, n: usize, claims: &[Claim], mcov: &Claim, gamma_all: &[K]) -> Result<(Vec<K>, K)> {
    let blocks = source_blocks(c);
    let widths: Vec<usize> = blocks.iter().map(|b| b.1).collect();
    let ls = tabs.ls;
    let taus = tabs.taus();
    if tabs.tau.len() != 1 << ls[0] || (has_pairs(ls) && tabs.ptau.len() != 1 << ls[1]) || planes.words * 64 != 1 << n {
        return Err(Error::Reject("M Router inputs"));
    }
    let r_u = coverage_point(mcov, n)?;
    let (gamma, gamma_c) = (&gamma_all[..claims.len()], gamma_all[claims.len()]);
    let claim0 = router_claim(claims, mcov, gamma_all);
    // Group the claims by (table, row point r): H_r(t) = Σ_j eq(r, j)[τ(j) = t] over the table's
    // rows, and U_r(t) = Σ_{i: r_i = r} γ_i Σ_f eq(ρ_i, f) S_{i,f}(t) over the 272 source columns.
    let ncols: usize = widths.iter().sum();
    let mut points: Vec<(usize, &[K])> = Vec::new();
    let mut weights: Vec<Vec<K>> = Vec::new();
    for (cl, &g) in claims.iter().zip(gamma) {
        let (table, s, rho, r) = parse_claim(cl, ls, &widths)?;
        let p = match points.iter().position(|q| *q == (table, r)) {
            Some(p) => p,
            None => {
                points.push((table, r));
                weights.push(vec![zero(); ncols]);
                points.len() - 1
            }
        };
        let off: usize = widths[..s].iter().sum();
        for (f, e) in eq_table(rho).into_iter().enumerate() {
            weights[p][off + f] += g * e;
        }
    }
    let t_len = 1usize << n;
    if taus.iter().any(|tau| tau.par_iter().any(|&t| t as usize >= t_len)) {
        return Err(Error::Witness("M Router: tau beyond the trace"));
    }
    let tables = if has_pairs(ls) { 2 } else { 1 };
    let fused = n >= 7;
    #[cfg(test)]
    let fused = fused && !ROUTER_TABLES.with(|g| g.get());
    Ok(if fused {
        let views: Vec<RowView> = {
            let _s = crate::timing::span("m.router.views");
            taus[..tables].iter().map(|tau| RowView::new(tau)).collect()
        };
        t_phase_sorted(tr, planes, &blocks, &weights, &points, (gamma_c, r_u), &views, n, claim0, G_T)
    } else {
        let mut u = {
            let _s = crate::timing::span("m.router.u");
            u_tables(planes, &blocks, &weights, t_len)
        };
        let span_h = crate::timing::span("m.router.h");
        let mut pairs: Vec<(Vec<K>, Vec<K>)> = Vec::with_capacity(points.len() + 1);
        for (p, &(table, r)) in points.iter().enumerate() {
            pairs.push((h_table(&RowWeight::Eq(SplitEq::new(r)), taus[table], t_len, sorted(taus[table]))?, std::mem::take(&mut u[p])));
        }
        // The coverage pair: H = mcov over both tables (row weight 1), U = γ_c eq(r_u, ·).
        let mut hc = h_table(&RowWeight::One, taus[0], t_len, sorted(taus[0]))?;
        if tables == 2 {
            let hp = h_table(&RowWeight::One, taus[1], t_len, sorted(taus[1]))?;
            hc.par_iter_mut().zip(hp.par_iter()).for_each(|(a, &b)| *a += b);
        }
        let cov = cov_eq(gamma_c, r_u, &[]);
        pairs.push((hc, crate::pool::collect(t_len, |t| cov.at(t))));
        drop(span_h);
        let _s = crate::timing::span("m.router.t");
        let (r_t, e_t, _) = product_rounds(tr, pairs, claim0, n, G_T);
        (r_t, e_t)
    })
}

/// Every source column of the Router (D.rest0, rv1, rv2, wv, rom3), ascending CPU z.
fn router_columns(c: &Circuit) -> Vec<usize> {
    source_blocks(c).iter().flat_map(|&(b, w)| b..b + w).collect()
}

/// Prove the M Router alone (M7 with R6): `claims` are every pool claim on x, y, w, cc, k in pool
/// order; `tau` is τ(j) of every M row; `planes` the CPU witness. (The frontend runs it inside
/// DL-B: [`router_with_dlb_prove`]; this standalone form is for tests.) The returned `addr` is the
/// t phase's unchecked final claim: it must be proved by `tree::prove_weighted`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn router_prove<P: ProverTr>(tr: &mut P, c: &Circuit, mc: &Circuit, planes: &Planes, tau: &[u32], n: usize, l: usize, claims: &[Claim], mcov: &Claim) -> Result<MRouterOut> {
    let _sp = crate::timing::span("m.router");
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    let tabs = MTabs::single(tau, l);
    let r_u = router_inputs(c, n, tabs.ls, claims, mcov)?;
    tr.grind(0);
    // γ: one coefficient per routed claim (pool order), then the coverage claim's γ_c.
    let gamma_all = tr.challenges(claims.len() + 1);
    let (r_t, e_t) = router_t_phase(tr, c, planes, tabs, n, claims, mcov, &gamma_all)?;
    // ζ: every source column at r_t, ascending CPU z.
    let span_z = crate::timing::span("m.router.zeta");
    let zeta = crate::spartan2::columns_at(planes, &router_columns(c), &r_t);
    drop(span_z);
    tr.send(&zeta);
    // R6: no j phase. The address claim Σ_j E(j) RA_{r_t}(j) = e_t goes to Trees M, whose root layer
    // runs with E as its row weight.
    let weights = router_weight(claims, &gamma_all[..claims.len()], tabs.ls, &widths, &zeta, (gamma_all[claims.len()], r_u), &r_t)?;
    tr.grind(G_KAPPA6);
    let kappa6 = tr.challenges(6);
    tr.grind(G_KAPPA4);
    let kappa4 = tr.challenges(4);
    Ok(router_outputs(&kappa6, &kappa4, &zeta, &widths, &r_t, (mc, n), weights, tabs.ls, e_t, None))
}

/// Verify [`router_prove`]. The returned `addr` carries the t phase's final claim e_t, which
/// nothing has checked yet: it is sound only after `tree::verify_weighted` on it (R6).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn router_verify<V: VerifierTr>(tr: &mut V, c: &Circuit, mc: &Circuit, n: usize, l: usize, claims: &[Claim], mcov: &Claim) -> Result<MRouterOut> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    let ls = [l, crate::mtable::NO_TABLE];
    let r_u = router_inputs(c, n, ls, claims, mcov)?;
    tr.check_grind(0)?;
    let gamma_all = tr.challenges(claims.len() + 1);
    let (r_t, e_t) = verify_rounds(tr, router_claim(claims, mcov, &gamma_all), n, 2, G_T)?;
    let zeta = tr.recv(widths.iter().sum())?;
    // The t phase's final claim e_t = Σ_j RA(r_t, j) E(j) is Trees M's root claim (R6); its final
    // check there evaluates Ẽ (the coverage pair's row weight is the constant γ_c eq(r_u, r_t)).
    let weights = router_weight(claims, &gamma_all[..claims.len()], ls, &widths, &zeta, (gamma_all[claims.len()], r_u), &r_t)?;
    tr.check_grind(G_KAPPA6)?;
    let kappa6 = tr.challenges(6);
    tr.check_grind(G_KAPPA4)?;
    let kappa4 = tr.challenges(4);
    Ok(router_outputs(&kappa6, &kappa4, &zeta, &widths, &r_t, (mc, n), weights, ls, e_t, None))
}

/// The Router's columns DL-B does not send (R3): whole blocks, ascending.
pub(crate) fn router_extra(c: &Circuit, map: &ColumnMap, dlb: &[Segment]) -> Vec<usize> {
    let sent = crate::dl::broadcast_source_columns(c, map, dlb);
    let blocks = source_blocks(c);
    let mut extra = Vec::new();
    for &(b, w) in &blocks {
        // A block DL-B sends whole is shared; otherwise the Router sends all of it.
        if !(b..b + w).all(|z| sent.binary_search(&z).is_ok()) {
            extra.extend(b..b + w);
        }
    }
    extra
}

/// The Router's ζ (272 values, ascending CPU z) from a joint stage's sent values.
fn joint_zeta(c: &Circuit, cols: &[usize], vals: &[K], extra: &[usize], extra_vals: &[K]) -> Vec<K> {
    router_columns(c)
        .into_iter()
        .map(|z| match extra.binary_search(&z) {
            Ok(i) => extra_vals[i],
            Err(_) => vals[cols.binary_search(&z).expect("router column sent by DL-B")],
        })
        .collect()
}

/// The Router's outputs after a joint stage: κ_6 and κ_4 are the stage's; claims the stage itself
/// outputs (rv1, rv2 at (κ_6 ‖ r′_B), same point and value) are not repeated.
/// The Router's ζ and row weights after a joint stage (shared by prover and verifier).
fn joint_weights<R>(out: &crate::dl::JointOut<R>, c: &Circuit, n: usize, ls: RowVars, claims: &[Claim], mcov: &Claim, extra: &[usize]) -> Result<(Vec<K>, [RootWeight; 2])> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    let r_u = coverage_point(mcov, n)?;
    let zeta = joint_zeta(c, &out.cols, &out.vals, extra, &out.extra_vals);
    let weights = router_weight(claims, &out.gamma[..claims.len()], ls, &widths, &zeta, (out.gamma[claims.len()], r_u), &out.point)?;
    Ok((zeta, weights))
}

#[allow(clippy::too_many_arguments)]
fn joint_router_outputs<R>(out: &crate::dl::JointOut<R>, mc: &Circuit, c: &Circuit, n: usize, ls: RowVars, (zeta, weights): (Vec<K>, [RootWeight; 2]), extra: &[usize], e_t: K, e_p: Option<K>) -> Result<MRouterOut> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    let mut mr = router_outputs(out.kappa(6), out.kappa(4), &zeta, &widths, &out.point, (mc, n), weights, ls, e_t, e_p);
    // The Router's claims on the blocks DL-B sends whole (rv1, rv2) are DL-B's own claims there
    // (same point, κ_6, values): drop them by block, not by comparing claims. The pool holds the
    // source blocks 1.. in order (D.rest0, block 0, is the Mosaic claim).
    let shared: Vec<bool> = source_blocks(c).iter().map(|&(b, _)| extra.binary_search(&b).is_err()).collect();
    let mut s = 0;
    mr.pool.retain(|cl| {
        s += 1;
        debug_assert!(!shared[s] || out.claims.contains(cl), "a shared Router claim is one of DL-B's");
        !shared[s]
    });
    Ok(mr)
}

/// R3: DL-B (on `dlb`, its `dlb_claims`) and the M Router's t phase in one sumcheck over the
/// cycles: one γ site (DL-B's coefficients, then the Router's m + 1), n rounds of degree 3 whose
/// polynomial is the sum of both, then DL-B's source values, the Router's columns DL-B does not
/// send (D.rest0, wv, rom3), and the κ sites κ_7, κ_6 (DL-B's) and κ_4. Returns DL-B's claims and
/// the Router's outputs (D.rest0, wv, rom3 and the weighted address claim; rv1 and rv2 are DL-B's
/// own outputs at the same point).
#[allow(clippy::too_many_arguments)]
pub fn router_with_dlb_prove<P: ProverTr>(
    tr: &mut P,
    c: &Circuit,
    mc: &Circuit,
    map: &ColumnMap,
    planes: &Planes,
    tabs: MTabs,
    n: usize,
    (dlb, dlb_claims): (&[Segment], &[Claim]),
    claims: &[Claim],
    mcov: &Claim,
) -> Result<(Vec<Claim>, MRouterOut)> {
    let _sp = crate::timing::span("m.router");
    router_inputs(c, n, tabs.ls, claims, mcov)?;
    let extra = router_extra(c, map, dlb);
    let out = crate::dl::prove_broadcast_joint(tr, c, map, planes, dlb, dlb_claims, &extra, claims.len() + 1, |gamma_all, ch| router_t_phase(ch, c, planes, tabs, n, claims, mcov, gamma_all))?;
    let (r_t, e_t) = &out.companion;
    debug_assert_eq!(*r_t, out.point);
    let w = joint_weights(&out, c, n, tabs.ls, claims, mcov, &extra)?;
    // bitz.md M16: the pair table's part of e_t, for its own tree (the single table's is the rest).
    let e_p = has_pairs(tabs.ls).then(|| {
        #[allow(unused_mut)]
        let mut e_p = pair_part(&w.1[1], r_t, tabs.ptau);
        #[cfg(test)]
        if FORGE_EP.with(|c| c.get()) {
            e_p += one();
        }
        tr.send(&[e_p]);
        e_p
    });
    let mr = joint_router_outputs(&out, mc, c, n, tabs.ls, w, &extra, *e_t, e_p)?;
    Ok((out.claims, mr))
}

/// Verify [`router_with_dlb_prove`]: the Router's t-phase final claim is the joint rounds' final
/// claim minus DL-B's own final value; Trees M's root checks it (R6).
#[allow(clippy::too_many_arguments)]
pub fn router_with_dlb_verify<V: VerifierTr>(
    tr: &mut V,
    c: &Circuit,
    mc: &Circuit,
    map: &ColumnMap,
    (n, ls): (usize, RowVars),
    (dlb, dlb_claims): (&[Segment], &[Claim]),
    claims: &[Claim],
    mcov: &Claim,
) -> Result<(Vec<Claim>, MRouterOut)> {
    router_inputs(c, n, ls, claims, mcov)?;
    let extra = router_extra(c, map, dlb);
    let out = crate::dl::verify_broadcast_joint(tr, c, map, dlb, dlb_claims, &extra, claims.len() + 1, |gamma_all| Ok(router_claim(claims, mcov, gamma_all)))?;
    let w = joint_weights(&out, c, n, ls, claims, mcov, &extra)?;
    let e_p = if has_pairs(ls) { Some(tr.recv(1)?[0]) } else { None };
    let mr = joint_router_outputs(&out, mc, c, n, ls, w, &extra, out.companion, e_p)?;
    Ok((out.claims, mr))
}

// ---------------------------------------------------------------------------------------------
// Coverage (M8), folded into the M Router
// ---------------------------------------------------------------------------------------------

/// The point r_u of the one claim on virtual.mcov (Spartan's Z_b, width 1): m̃cov(r_u) = v. The
/// claim is one more M Router input (M7, M8): since mcov(t) = Σ_j RA(t, j) on Boolean t (a parity,
/// in characteristic 2), v = Σ_{t,j} RA(t, j)·eq(r_u, t), a Router term with source eq(r_u, ·)
/// and row weight 1.
fn coverage_point(claim: &Claim, n: usize) -> Result<&[K]> {
    if claim.poly != Poly::Virtual(Segment::Mcov) || claim.point.len() != n {
        return Err(Error::Reject("coverage claim"));
    }
    Ok(&claim.point)
}

/// The M-table column map (z_M blocks to their owners).
pub fn m_map(mc: &Circuit) -> ColumnMap {
    ColumnMap::new(mc)
}

/// Tests: which t phases ran on armed planes, and whether they used the tail (review fc-n1: the M
/// Router runs on the joint stage's companion thread, which must take the caller's switch).
#[cfg(test)]
pub(crate) mod t_phase_probe {
    use crate::witness::Planes;
    static ARMED: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Count the t phases on `planes` from now on.
    pub fn arm(planes: &Planes) {
        ARMED.lock().unwrap().push((planes as *const Planes as usize, 0, 0));
    }

    /// (t phases run, t phases that used the tail) on `planes` since `arm`; disarms.
    pub fn take(planes: &Planes) -> (usize, usize) {
        let mut a = ARMED.lock().unwrap();
        let key = planes as *const Planes as usize;
        let i = a.iter().position(|e| e.0 == key).expect("armed planes");
        let (_, runs, tails) = a.swap_remove(i);
        (runs, tails)
    }

    pub(super) fn record(planes: &Planes, tail: bool) {
        let key = planes as *const Planes as usize;
        if let Some(e) = ARMED.lock().unwrap().iter_mut().find(|e| e.0 == key) {
            e.1 += 1;
            e.2 += tail as usize;
        }
    }
}
