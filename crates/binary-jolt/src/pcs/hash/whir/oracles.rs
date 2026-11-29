//! Independent oracles for the implementation obligations of the WHIR adaptation note (§6 O1–O6, §8.3) and
//! its review ( M1, m2, m3, and the implementation delta's
//! admission items). Every expected value is computed here from the definitions (naive sums over the bits, the
//! Cantor-basis subspace polynomials, our own GF(2^64) product), never with Plonky3's ring-switch, encoding or
//! schedule code; Plonky3 only produces the values under test. The design note's §5 maps each obligation to its test.

use super::params::{derive_any, Profile, EF, F};
use super::transport::{Event, LiveProver, Tape, TapeVerifier};
use super::*;
use crate::protocol::jt;
use p3_binary_field::TowerLevel;
use p3_commit::Mmcs as _;
use p3_sumcheck::ring_switch::bits::{BitRingSwitch, BitRingSwitchClaims};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// eq(c, w) with c[0] the most significant bit of w (Plonky3's point order).
fn eq_be(c: &[EF], w: usize) -> EF {
    let m = c.len();
    c.iter().enumerate().fold(EF::ONE, |acc, (i, &ci)| acc * if (w >> (m - 1 - i)) & 1 == 1 { ci } else { EF::ONE + ci })
}

fn eq_be_f(c: &[F], w: usize) -> F {
    let m = c.len();
    c.iter().enumerate().fold(F::ONE, |acc, (i, &ci)| acc * if (w >> (m - 1 - i)) & 1 == 1 { ci } else { F::ONE + ci })
}

/// Coordinate u of an EF element over GF(2) (bit u % 64 of limb u / 64, the order Plonky3 reads).
fn coord(e: EF, u: usize) -> bool {
    (e.to_u64s()[u / 64] >> (u % 64)) & 1 == 1
}

fn random_carriers(seed: u64, log: usize) -> Vec<u128> {
    let mut r = rng(seed);
    (0..1usize << log).map(|_| r.random()).collect()
}

fn split(words: &[u128]) -> Vec<u64> {
    words.iter().flat_map(|&w| [w as u64, (w >> 64) as u64]).collect()
}

/// G~(r) over GHASH, r little-endian over the bit index 128 w + j (the definition, in K).
fn g_tilde_ghash(words: &[u128], r: &[K]) -> K {
    use crate::protocol::{one, zero};
    let mut acc = zero();
    for (w, &word) in words.iter().enumerate() {
        for j in 0..128 {
            if (word >> j) & 1 == 1 {
                let idx = 128 * w + j;
                acc += r.iter().enumerate().fold(one(), |a, (i, &x)| a * if (idx >> i) & 1 == 1 { x } else { one() + x });
            }
        }
    }
    acc
}

/// Plonky3's PCS at any size (the oracles run below the certified rows) with the prover's channel challenger.
fn small_pcs<C>(log: usize, profile: Profile) -> p3_binary_pcs::whir::BooleanWhirPcs<F, EF, params::Domain, params::Mmcs, C>
where
    C: p3_challenger::FieldChallenger<F>
        + p3_challenger::GrindingChallenger<Witness = F>
        + p3_challenger::CanSampleUniformBits<F>
        + p3_challenger::CanObserve<params::Root>,
{
    pcs_of(derive_any::<C>(log, profile), log).unwrap()
}

fn commit_small(log: usize, words: &[u64]) -> p3_binary_pcs::whir::BooleanWhirData<F, EF, params::Mmcs> {
    use p3_binary_pcs::BooleanMultilinearPcs;
    let pcs = small_pcs::<transport::NullChallenger>(log, Profile::QUARTER);
    pcs.commit_packed(PackedWords::<F>::from_word_vec(words.to_vec()).unwrap(), &mut transport::NullChallenger).unwrap().1
}

/// Embedding and variable order: ψ(G~(r)) over GHASH is the claim handed to Plonky3 (the point reversed to big-endian,
/// the 6 bit coordinates as eq low weights), evaluated here on the 64-bit words by a naive sum.
#[test]
fn obligation_embedding_and_reversed_order_carry_g_tilde() {
    let log = 4;
    let words = random_carriers(11, log);
    let mut r = rng(12);
    let point: Vec<K> = (0..log + 7).map(|_| K::from_raw(r.random::<u128>())).collect();
    let claim = mosaic_claim(&point, g_tilde_ghash(&words, &point));
    let w64 = split(&words);
    let p: Vec<EF> = claim.opening.high.as_slice().to_vec();
    let oracle: EF = (0..w64.len())
        .map(|w| (0..64).filter(|&j| (w64[w] >> j) & 1 == 1).map(|j| claim.opening.low_weights[j]).sum::<EF>() * eq_be(&p, w))
        .sum();
    assert_eq!(claim.value, oracle);
    let e = embedding();
    let low: Vec<EF> = point[..6].iter().rev().map(|k| e.apply(k.to_raw())).collect();
    for j in 0..64 {
        assert_eq!(claim.opening.low_weights[j], eq_be(&low, j));
    }
}

/// O4 and Lemma O4″: the deferred ring switch with the backend's two claims (Mosaic's point claim and the
/// commitment OOD's x^v weights). Each tensor's 256 rows are Σ_w [eq(h, w)]_u·t(w) and its 64 columns
/// Σ_w eq(h, w)·bit_v(t(w)); each reading is Σ_v L(v)·column_v (G~ for Mosaic's, t~(z) = `words_value` for the OOD's,
/// the recommended column oracle for the OOD claim); r″ (8 elements) and λ are drawn after both tensors; the closing
/// sum is Σ_u eq(r″, u)·(ŝ′₁ + λ ŝ′₂)_u with r″ big-endian over u, and the closing weight is the multilinear extension
/// of Σ_i λ^(i−1) A_i(w).
#[test]
fn obligation_o4_ring_switch_two_claims_match_the_oracle() {
    let log = 8;
    let mu = log + 1;
    let words = split(&random_carriers(1, log));
    let t: Vec<F> = words.iter().map(|&w| F::new(w)).collect();
    let mut r = rng(2);
    let e = embedding();
    let point: Vec<EF> = (0..mu + 6).map(|_| e.apply(r.random::<u128>())).collect();
    let z: Vec<EF> = (0..mu).map(|_| r.random()).collect();
    let openings = [WeightedOpening::at_point(&Point::new(point.clone()), LOG_WORD), ood_opening(&z)];
    let highs: Vec<Vec<EF>> = openings.iter().map(|o| (0..1usize << mu).map(|w| eq_be(o.high.as_slice(), w)).collect()).collect();
    let readings: Vec<EF> = openings
        .iter()
        .zip(&highs)
        .map(|(o, eqh)| (0..1usize << mu).map(|w| (0..64).filter(|&j| (words[w] >> j) & 1 == 1).map(|j| o.low_weights[j]).sum::<EF>() * eqh[w]).sum())
        .collect();
    assert_eq!(readings[1], words_value(&t, &z), "the OOD reading is t~(z)");

    let data = commit_small(log, &words);
    let pcs = small_pcs::<LiveProver<'_>>(log, Profile::QUARTER);
    let mut ch = jt::prover(b"oracle O4");
    let mut live = LiveProver::new(&mut ch, true);
    let (values, proof) = pcs.open_weighted_deferred(data, &openings, &[], &mut live).unwrap();
    let events = live.events.take().unwrap();
    live.finish().unwrap();
    assert_eq!(values, readings, "both readings");

    for (i, claim) in proof.reduction.claims.iter().enumerate() {
        let tensor = &claim.tensor;
        let rows = tensor.rows();
        assert_eq!(rows.len(), 256);
        for (u, row) in rows.iter().enumerate() {
            let want = (0..1usize << mu).filter(|&w| coord(highs[i][w], u)).fold(0u64, |a, w| a ^ words[w]);
            assert_eq!(row.to_bits(), want, "claim {i}: tensor row {u}");
        }
        let cols = tensor.columns();
        for (v, col) in cols.iter().enumerate() {
            let want: EF = (0..1usize << mu).filter(|&w| (words[w] >> v) & 1 == 1).map(|w| highs[i][w]).sum();
            assert_eq!(*col, want, "claim {i}: tensor column {v}");
        }
        assert_eq!((0..64).map(|v| openings[i].low_weights[v] * cols[v]).sum::<EF>(), readings[i], "claim {i}: the column check");
    }

    // r'' and lambda: the first 36 draws, after every observation of both tensors.
    let first_draw = events.iter().position(|e| matches!(e, Event::Sample(_))).unwrap();
    let samples: Vec<u64> = events[first_draw..].iter().take(36).map(|e| if let Event::Sample(x) = e { *x } else { panic!("36 draws in a row") }).collect();
    let rpp: Vec<EF> = samples[..32].chunks(4).map(|c| EF::new([c[0], c[1], c[2], c[3]])).collect();
    let lambda = EF::new([samples[32], samples[33], samples[34], samples[35]]);
    let eq8: Vec<EF> = (0..256usize).map(|u| (0..8).fold(EF::ONE, |a, i| a * if (u >> (7 - i)) & 1 == 1 { rpp[i] } else { EF::ONE + rpp[i] })).collect();
    let a: Vec<EF> = (0..1usize << mu)
        .map(|w| {
            (0..2)
                .map(|i| {
                    let scale = if i == 0 { EF::ONE } else { lambda };
                    scale * (0..256).filter(|&u| coord(highs[i][w], u)).map(|u| eq8[u]).sum::<EF>()
                })
                .sum()
        })
        .collect();
    let s0: EF = (0..1usize << mu).map(|w| a[w] * EF::from(t[w])).sum();

    // The verifier's side on the prover's tape: the claimed sum and the closing weight.
    let reductions = openings.iter().map(|o| BitRingSwitch::with_low_weights(&o.high, &o.low_weights).unwrap()).collect();
    let claims = BitRingSwitchClaims::new(reductions).unwrap();
    let mut tape = TapeVerifier::new(Tape { events });
    let closing = claims.verify_deferred(&proof.reduction, &readings, &mut tape).unwrap();
    assert!(!tape.failed);
    assert_eq!(closing.claimed_sum(), s0, "s0 = Σ_w t(w) (A_1 + λ A_2)(w), r'' big-endian over u");
    for seed in 0..3 {
        let mut r = rng(100 + seed);
        let rho: Vec<EF> = (0..mu).map(|_| r.random()).collect();
        let want: EF = (0..1usize << mu).map(|w| a[w] * eq_be(&rho, w)).sum();
        assert_eq!(closing.weight_at(&Point::new(rho)).unwrap(), want, "the closing weight's extension");
    }
}

/// O2 and Lemma 2′ (the review's M1): leaf j of the committed codeword holds, for each column b, the polynomial
/// c_b(y) = Σ_w′ t(w′·2^k₀ + b)·Π_i W_i(y)^(w′_i) at y = Σ_r j_r v_r (the Cantor basis, natural order): suffix
/// stacking and the novel basis with the words as coefficients; exactly one of 32 conventions reproduces every leaf.
/// The leaf fold in eq form is the encoding of the eq-folded words (the T-fold).
#[test]
fn obligation_o2_stacked_leaves_are_the_columns_encodings() {
    let log = 10;
    let mu = log + 1;
    let words = split(&random_carriers(3, log));
    let config = derive_any::<transport::NullChallenger>(log, Profile::QUARTER);
    let k0 = config.folding_schedule()[0];
    let rate = Profile::QUARTER.log_inv_rate;
    let m = mu - k0;
    let data = commit_small(log, &words);
    let mats = mmcs().get_matrices(&*data.merkle_data);
    assert_eq!(mats.len(), 1);
    let mat = mats[0];
    let height = mat.values.len() / mat.width;
    assert_eq!((mat.width, height), (1 << k0, 1 << (m + rate)));
    let w_coords = |y: F| -> Vec<F> {
        let mut c = vec![F::ZERO; m];
        let mut v = y;
        for i in (0..m).rev() {
            c[i] = v;
            v = v.square() + v;
        }
        c
    };
    let point = |j: usize| -> F { (0..m + rate).filter(|r| (j >> r) & 1 == 1).map(F::cantor_basis).sum() };
    let rev = |x: usize, bits: usize| if bits == 0 { 0 } else { x.reverse_bits() >> (usize::BITS as usize - bits) };
    #[derive(Clone, Copy, Debug)]
    struct Conv {
        suffix: bool,
        w_le: bool,
        mono: bool,
        row_rev: bool,
        col_rev: bool,
    }
    let column_value = |c: Conv, b: usize, y: F| -> F {
        let mut coords = w_coords(y);
        if c.w_le {
            coords.reverse();
        }
        (0..1usize << m)
            .map(|w| {
                let word = if c.suffix { words[(w << k0) | b] } else { words[(b << m) | w] };
                let weight = if c.mono { coords.iter().enumerate().filter(|(i, _)| (w >> (m - 1 - i)) & 1 == 1).map(|(_, &x)| x).product() } else { eq_be_f(&coords, w) };
                F::new(word) * weight
            })
            .sum()
    };
    let holds = |c: Conv| -> bool {
        (0..height).all(|j| {
            let y = point(if c.row_rev { rev(j, m + rate) } else { j });
            (0..1usize << k0).all(|b| mat.values[j * mat.width + b] == column_value(c, if c.col_rev { rev(b, k0) } else { b }, y))
        })
    };
    let found: Vec<Conv> = (0..32u32)
        .map(|bits| Conv { suffix: bits & 1 != 0, w_le: bits & 2 != 0, mono: bits & 4 != 0, row_rev: bits & 8 != 0, col_rev: bits & 16 != 0 })
        .filter(|&c| holds(c))
        .collect();
    assert_eq!(found.len(), 1, "exactly one convention reproduces the committed leaves: {found:?}");
    let c = found[0];
    assert!(c.suffix && !c.w_le && c.mono && !c.row_rev && !c.col_rev, "the convention changed: {c:?}");
    let mut r = rng(4);
    let alpha: Vec<EF> = (0..k0).map(|_| r.random()).collect();
    for j in [0, 1, height / 2, height - 1] {
        let leaf_fold: EF = (0..1usize << k0).map(|b| eq_be(&alpha, b) * EF::from(mat.values[j * mat.width + b])).sum();
        let coords: Vec<EF> = w_coords(point(j)).into_iter().map(EF::from).collect();
        let folded: EF = (0..1usize << mu)
            .map(|w| {
                let (fixed, kept) = (w & ((1 << k0) - 1), w >> k0);
                let kernel: EF = coords.iter().enumerate().filter(|(i, _)| (kept >> (m - 1 - i)) & 1 == 1).map(|(_, &x)| x).product();
                EF::from(F::new(words[w])) * eq_be(&alpha, fixed) * kernel
            })
            .sum();
        assert_eq!(leaf_fold, folded, "leaf {j}");
    }
}

/// O1 and Lemma A's hypothesis (the review's recommended oracle): Plonky3's `Poly64` Cantor basis satisfies v₀ = 1 and
/// v_i² + v_i = v_(i−1) for every i < 64 ≥ d₀, with the product computed here (carry-less, reduced by
/// x^64 + x^4 + x^3 + x + 1), and has rank 64.
#[test]
fn obligation_o1_the_cantor_basis_satisfies_its_recurrence() {
    fn mul(a: u64, b: u64) -> u64 {
        let mut acc = 0u128;
        for i in 0..64 {
            if (a >> i) & 1 == 1 {
                acc ^= (b as u128) << i;
            }
        }
        while acc >> 64 != 0 {
            let hi = acc >> 64;
            acc = (acc & u64::MAX as u128) ^ hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4);
        }
        acc as u64
    }
    let v: Vec<u64> = (0..64).map(|i| F::cantor_basis(i).to_bits()).collect();
    assert_eq!(v[0], 1);
    for i in 1..64 {
        assert_eq!(mul(v[i], v[i]) ^ v[i], v[i - 1], "v_{i}^2 + v_{i} = v_{}", i - 1);
    }
    let mut rows: Vec<u64> = Vec::new();
    for &x in &v {
        let reduced = rows.iter().fold(x, |x, &r| x.min(x ^ r));
        assert_ne!(reduced, 0, "rank 64");
        rows.push(reduced);
    }
    // Every certified row's first code needs d₀ = L + 1 + R <= 64.
    for profile in [Profile::QUARTER, Profile::SIXTEENTH] {
        assert!(*params::CERTIFIED_LOGS.end() + 1 + profile.log_inv_rate <= 64);
    }
}

/// m3 and §8.3 "pin the schedule": a derivation that drifts from the pin (another security level) is refused by the
/// key constructors of the prover and the verifier alike, and every certified row's live query phases are the pin.
#[test]
fn obligation_m3_the_pin_is_enforced() {
    for profile in [Profile::QUARTER, Profile::SIXTEENTH] {
        for log in params::CERTIFIED_LOGS {
            let g = Geometry::new(log, profile).unwrap();
            let live: Vec<(usize, usize)> = g.rounds.iter().map(|r| (r.queries, r.pow_bits)).chain([(g.final_queries, g.final_pow)]).collect();
            assert_eq!(live[..], profile.pinned[..live.len()], "{} 2^{log}", profile.tag);
        }
        let drifted = Profile { query_pow: 15, ..profile };
        assert!(Geometry::new(26, drifted).is_err(), "{}: a drifted derivation is refused", profile.tag);
    }
    assert!(Geometry::new(14, Profile::QUARTER).is_err(), "no row below the certified range");
    assert!(Geometry::new(33, Profile::QUARTER).is_err(), "no row above it");
}

/// The review's admission item 1 and m2: the live claim structure the site rows assume, at every certified row: Plonky3's
/// own commitment OOD is off, the commitment's OOD point has L + 1 coordinates, one OOD point per later round, no
/// folding PoW, and the opening batches exactly c = 2 claims (Mosaic's and the OOD's).
#[test]
fn obligation_m2_the_live_claim_structure() {
    for profile in [Profile::QUARTER, Profile::SIXTEENTH] {
        for log in params::CERTIFIED_LOGS {
            let config = params::derive::<transport::NullChallenger>(log, profile).unwrap();
            assert_eq!(config.commitment_ood_samples(), 0);
            let g = Geometry::new(log, profile).unwrap();
            assert_eq!(g.words_log, log + 1);
            assert!(g.rounds.iter().all(|r| r.ood_samples == 1));
            assert_eq!(g.folding_pow, 0);
            let sites = sites::sites(&g).unwrap();
            assert!(sites[1].role.contains("2 weighted claims") && sites[2].role.contains("c = 2 claims"));
        }
    }
}

/// O3, stratified queries (review §3; Plonky3's `query_summand_depths` and `stratified_index`): a query phase of t
/// draws is, for each set bit 2^j of t (highest first), 2^j draws of b − j bits, the s-th landing in stratum s
/// (position s·2^(b−j) + low), so each summand samples each of its 2^j equal subtrees once. Checked against the
/// openings themselves: each phase's opened rows verify against the root they query, as a matrix of 2^b rows, at
/// exactly these positions, and not at the draws read as positions unstratified.
#[test]
fn obligation_o3_queries_are_stratified() {
    use p3_binary_pcs::BooleanMultilinearPcs;
    use p3_commit::ExtensionMmcs;
    use p3_matrix::Dimensions;
    use p3_whir::QueryOpenings;

    let log = 12;
    let words = split(&random_carriers(5, log));
    let committer = small_pcs::<transport::NullChallenger>(log, Profile::QUARTER);
    let packed = PackedWords::<F>::from_word_vec(words).unwrap();
    let (root, data) = committer.commit_packed(packed, &mut transport::NullChallenger).unwrap();
    let mut r = rng(6);
    let z: Vec<EF> = (0..log + 1).map(|_| r.random()).collect();
    let pcs = small_pcs::<LiveProver<'_>>(log, Profile::QUARTER);
    let mut ch = jt::prover(b"oracle O3");
    let mut live = LiveProver::new(&mut ch, true);
    let (_, proof) = pcs.open_weighted_deferred(data, &[ood_opening(&z)], &[], &mut live).unwrap();
    let events = live.events.take().unwrap();
    live.finish().unwrap();

    // The query phases: maximal runs of index draws.
    let mut phases: Vec<Vec<(u32, u64)>> = Vec::new();
    let mut in_run = false;
    for event in &events {
        match *event {
            Event::Index(bits, low) => {
                if !in_run {
                    phases.push(Vec::new());
                }
                phases.last_mut().unwrap().push((bits, low));
                in_run = true;
            }
            _ => in_run = false,
        }
    }
    let mut roots = vec![root];
    roots.extend(proof.opening.rounds.iter().map(|round| round.commitment.clone().expect("every round commits")));
    let mut openings: Vec<&QueryOpenings<F, EF, _>> = proof.opening.rounds.iter().map(|round| &round.openings).collect();
    openings.push(&proof.opening.final_openings);
    assert_eq!(phases.len(), openings.len(), "one query phase per opened oracle");
    assert!(phases.len() >= 2);

    let mmcs = mmcs();
    for (p, phase) in phases.iter().enumerate() {
        let t = phase.len();
        let depths: Vec<usize> = (0..usize::BITS as usize).rev().filter(|j| (t >> j) & 1 == 1).collect();
        assert!(depths.len() >= 2 || depths[0] >= 1, "phase {p}: t = {t} has a stratified summand");
        let b = phase[0].0 as usize + depths[0];
        let mut positions = Vec::with_capacity(t);
        for &j in &depths {
            let from = positions.len();
            for s in 0..1usize << j {
                let (bits, low) = phase[positions.len()];
                assert_eq!(bits as usize, b - j, "phase {p}: the summand 2^{j} draws b − j bits");
                assert!(low >> (b - j) == 0);
                positions.push((s << (b - j)) | low as usize);
            }
            let strata: std::collections::BTreeSet<usize> = positions[from..].iter().map(|&i| i >> (b - j)).collect();
            assert_eq!(strata.len(), 1 << j, "phase {p}: the summand 2^{j} visits each stratum once");
        }
        let unstratified: Vec<usize> = phase.iter().map(|&(_, low)| low as usize).collect();
        let opens_at = |indices: &[usize]| match openings[p] {
            QueryOpenings::Base(o) => {
                let dims = [Dimensions { width: o.rows[0].len(), height: 1 << b }];
                let rows: Vec<Vec<&[F]>> = o.rows.iter().map(|row| vec![row.as_slice()]).collect();
                mmcs.verify_multi_batch(&roots[p], &dims, indices, &rows, &o.proof).is_ok()
            }
            QueryOpenings::Extension(o) => {
                let ext = ExtensionMmcs::<F, EF, _>::new(mmcs.clone());
                let dims = [Dimensions { width: o.rows[0].len(), height: 1 << b }];
                let rows: Vec<Vec<&[EF]>> = o.rows.iter().map(|row| vec![row.as_slice()]).collect();
                ext.verify_multi_batch(&roots[p], &dims, indices, &rows, &o.proof).is_ok()
            }
        };
        assert!(opens_at(&positions), "phase {p}: the openings are at the stratified positions (b = {b})");
        assert!(!opens_at(&unstratified), "phase {p}: not at the unstratified draws");
    }
}

/// For W-I1 (`tests::w_i1_the_closing_weight_fails_closed`): the deferred ring switch's closing weight, from an honest
/// opening's reduction, evaluates at a point of the packing's μ variables and refuses one of μ + 1 or μ − 1.
pub(super) fn closing_weight_refuses_a_point_of_another_length() {
    let log = 8;
    let mu = log + 1;
    let words = split(&random_carriers(21, log));
    let mut r = rng(22);
    let z: Vec<EF> = (0..mu).map(|_| r.random()).collect();
    let openings = [ood_opening(&z)];
    let data = commit_small(log, &words);
    let pcs = small_pcs::<LiveProver<'_>>(log, Profile::QUARTER);
    let mut ch = jt::prover(b"oracle W-I1");
    let mut live = LiveProver::new(&mut ch, true);
    let (values, proof) = pcs.open_weighted_deferred(data, &openings, &[], &mut live).unwrap();
    let events = live.events.take().unwrap();
    live.finish().unwrap();
    let reductions = openings.iter().map(|o| BitRingSwitch::with_low_weights(&o.high, &o.low_weights).unwrap()).collect();
    let claims = BitRingSwitchClaims::new(reductions).unwrap();
    let mut tape = TapeVerifier::new(Tape { events });
    let closing = claims.verify_deferred(&proof.reduction, &values, &mut tape).unwrap();
    assert!(closing.weight_at(&Point::new(vec![EF::ONE; mu])).is_ok());
    for len in [mu - 1, mu + 1] {
        assert!(closing.weight_at(&Point::new(vec![EF::ONE; len])).is_err(), "a point of {len} variables");
    }
}
