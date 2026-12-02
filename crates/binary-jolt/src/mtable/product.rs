//! Product relations for single and paired M-extension rows using fpcheck and BitZ.

use crate::bitz::{self, arith::Mont, ParGrind};
use crate::circuit::Circuit;
use crate::eq::{eq_eval, eq_table, ByteTables};
use crate::fpcheck::{self, design_a::DesignA, Labeled};
use crate::protocol::*;
use crate::rom::MOp;
use crate::witness::{transpose64, Planes};
use rayon::prelude::*;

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

/// Transpose four witness blocks into word columns in one pass.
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
    let sys = DesignA::new();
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
    let values = word_values(&words, fp, rp);
    tr.send(&values);
    Ok((out, values))
}

/// Verifier of [`product_core_prove`] on 2^l rows: BitZ's output claim and the checked word values.
fn product_core_verify<V: VerifierTr + Labeled>(tr: &mut V, l: usize, p: &bitz::Params) -> Result<(bitz::BitClaim, Vec<K>)> {
    let sys = DesignA::new();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prover::advice_source::HonestHost;
    use crate::prover::exec::{run, DeviceView, MachineJ};
    use crate::prover::testkit::{honest::{gen, ProgramFx}, prove_verify};
    use crate::prover::{trace, RAM_START};

    #[test]
    fn paired_products_from_guest_cycles_roundtrip() {
        let lp = crate::mtable::L_MIN;
        let mut words = vec![gen::i(0x13, 0, 1, 0, -1)];
        for operand in 1..=1 << (lp - 1) {
            words.push(gen::i(0x13, 0, 2, 0, operand));
            words.push(gen::r(0x33, 0, 1, 3, 1, 2)); // MUL x3, x1, x2
            words.push(gen::r(0x33, 3, 1, 4, 1, 2)); // MULHU x4, x1, x2
        }
        words.push(gen::HALT);
        let guest = ProgramFx::new(words, gen::config(), Default::default(), false, &gen::providers());
        let mut machine = MachineJ::new(0, guest.table.w_pc(), guest.ram());
        let mut host = HonestHost::new(RAM_START, guest.bytes(), Vec::new());
        let exec = run(&mut machine, &guest.table, &guest.regions, &mut host, DeviceView::default(), 1 << 9, |_, _, _| {}).unwrap();
        let cpu = Circuit::jolt(guest.l as usize, guest.table.w_pc() as usize).unwrap();
        let planes = trace::planes(&cpu, &exec.cycles, &guest.table, None);
        let tau: Vec<_> = [MOp::Mul, MOp::Mulhu].into_iter().flat_map(|op| {
            exec.cycles.iter().enumerate().filter_map(move |(i, cycle)| {
                (MOp::from_mop(cycle.mop) == Some(op)).then_some(i as u32)
            })
        }).collect();

        assert_eq!(tau.len(), 1 << lp);
        let (proved, verified, _) = prove_verify(
            |tr| pair_prove(tr, &cpu, &planes, &tau, lp, &bitz::Profile::SHIPPED),
            |tr| pair_verify(tr, lp, &bitz::Profile::SHIPPED),
        );
        assert_eq!(proved.unwrap(), verified.unwrap());
    }
}
