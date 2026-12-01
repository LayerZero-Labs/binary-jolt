//! The backend's tests: J1's conformance suite for every profile, the rows and the ledger, the schedule against
//! Flock's live calls, F1 and F2b (each with the attack it closes), one mutation per transcript field, level hint and
//! query, and determinism across thread counts.

use super::params::{ProfileKind, SlotRow, LOG_MAX, LOG_MIN};
use super::schedule::{self, MsgKind, Op, SiteKey};
use super::*;
use crate::pcs::conformance::{self, bit_mle, carriers, Keys};
use crate::protocol::{jt, ProverTr, VerifierTr};

/// The smallest rows: tests run at 2^15 and 2^16 carriers (m = 22, 23).
const LOG: u32 = 15;

fn scratch(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("binary-jolt-flock-{}-{name}", std::process::id()))
}

fn trace_keys<B: Pcs>(log: u32) -> Keys<B> {
    Keys::new(Layout::trace(log), &scratch("keys"))
}

fn two_slots() -> Layout {
    Layout::new(vec![
        SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: LOG, live_carriers: None },
        SlotSpec { id: SlotId(1), role: Role::UntrustedAdvice, lifetime: Lifetime::Proof, log_carriers: LOG, live_carriers: None },
        SlotSpec { id: SlotId(2), role: Role::Precompile(0), lifetime: Lifetime::Proof, log_carriers: LOG + 1, live_carriers: None },
    ])
    .unwrap()
}

fn conformance_suite<B: Pcs>() {
    let keys = trace_keys::<B>(LOG);
    conformance::encodings(&keys);
    conformance::invariance(&keys);
    conformance::commitments_are_absorbed(&keys);
    conformance::openings(&keys);
    let keys = Keys::<B>::new(two_slots(), &scratch("two"));
    conformance::encodings(&keys);
    conformance::openings(&keys);
    conformance::swapped_commitments(&keys);
}

/// A program slot (preprocessed) and a trusted-advice slot committed before the proof, beside the trace.
fn precommitted_layout() -> Layout {
    Layout::new(vec![
        SlotSpec { id: SlotId(4), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: LOG, live_carriers: None },
        SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: LOG + 1, live_carriers: None },
        SlotSpec { id: SlotId(3), role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: LOG, live_carriers: None },
    ])
    .unwrap()
}

/// The suite on the trace, on three per-proof slots, and on precommitted slots beside the trace (every profile admits
/// them: the Johnson profiles bind them at commit time, W-C1; P-UD's list has one member).
fn conformance_with_precommitments<B: Pcs>() {
    conformance_suite::<B>();
    let keys = Keys::<B>::new(precommitted_layout(), &scratch("pre"));
    conformance::encodings(&keys);
    conformance::openings(&keys);
}

#[test]
fn conformance_slim() {
    conformance_with_precommitments::<FlockSlim>();
}

#[test]
fn conformance_fast() {
    conformance_with_precommitments::<FlockFast>();
}

#[test]
fn conformance_ud() {
    conformance_with_precommitments::<FlockUd>();
}

/// W-C1 (WHIR's review, applied to flock; option (a), the flock review's obligations): a precommitted slot under a Johnson profile
/// is bound when it is committed. Its two K points are one RO output (2 log N K elements) of a transcript of their
/// own over the backend identity with the slot's row, the slot and its whole cap; its two answers are part of its
/// encoding (which the seam absorbs before any challenge of a proof), and every opening proves them as packed-direct
/// claims. Here: the points are the cap's (recomputed by the decoder from the cap, never read from the bytes) and
/// change with any byte of the cap; they do not depend on the proof's transcript; the answers equal the independent
/// oracle; the slot is never sent on a proof's transcript; a precommitment with answers of P′ ≠ P (equivocation) or
/// with a false answer gets no accepting proof; the site table carries the slot's binding site, per RO query.
#[test]
fn wc1_precommitted_slots_are_bound_at_commit_time() {
    let keys = Keys::<FlockSlim>::new(precommitted_layout(), &scratch("wc1"));
    let program = SlotId(4);
    let row = keys.pk.params.row(program).unwrap().clone();
    let words = carriers(LOG, 0x1C1);
    let (commitment, mut data) = FlockSlim::commit(&keys.pk, SlotInput::new(program, Carriers::Borrowed(&words))).unwrap();
    assert!(commitment.precommitted);
    let ood = commitment.ood.clone().unwrap();
    assert_eq!(ood.points, precommitment_points(&keys.vk, program, &commitment.cap).unwrap());
    let naive = |z: &[K]| {
        let eq = crate::eq::eq_table(z);
        words.iter().zip(&eq).fold(zero(), |acc, (&w, &e)| acc + e * K::from_raw(w))
    };
    assert_eq!(ood.values, [naive(&ood.points[0]), naive(&ood.points[1])]);
    let bytes = FlockSlim::encode(&commitment).unwrap();
    assert_eq!(bytes.len(), 3 + (32 << row.cap_depth) + 32, "the answers are in the encoding");
    assert_eq!(bytes[..3], [0xF7, 3, LOG as u8], "a precommitment names its role (the program), not its slot id");
    assert_eq!(FlockSlim::decode(&keys.vk, program, &bytes).unwrap(), commitment);
    // Any byte of the cap moves the points (the whole cap is hashed); the answers are carried, the points never.
    for at in [3, 3 + (32 << row.cap_depth) - 1] {
        let mut moved = bytes.clone();
        moved[at] ^= 1;
        let decoded = FlockSlim::decode(&keys.vk, program, &moved).unwrap();
        assert_ne!(decoded.ood.unwrap().points, ood.points, "cap byte {at}");
    }
    // The points are not the proof's: the same under two statements, and none of either statement's challenges.
    for statement in [&b"one statement"[..], b"another statement"] {
        let mut ch = jt::prover(statement);
        ch.absorb_public(&bytes);
        let per_proof = ch.challenge_k(2 * LOG as usize).unwrap();
        assert_ne!(per_proof[..LOG as usize], ood.points[0][..]);
        assert_eq!(precommitment_points(&keys.vk, program, &commitment.cap).unwrap(), ood.points);
    }
    let mut other = words.clone();
    other[7] ^= 1;
    let (moved, _) = FlockSlim::commit(&keys.pk, SlotInput::new(program, Carriers::Owned(other))).unwrap();
    assert_ne!(moved.ood.unwrap().points, ood.points, "another cap, other points");
    // The seam absorbs a precommitment; it is never sent or received on a proof's transcript.
    let mut ch = jt::prover(b"wc1");
    assert!(FlockSlim::send_commitment(&keys.pk, &mut ch, &commitment, &mut data, None).is_err());
    let narg = ch.narg().to_vec();
    assert!(FlockSlim::receive_commitment(&keys.vk, &mut jt::verifier(b"wc1", &narg), program).is_err());

    // A lying provider: y_a + 1 in the precommitment's answers (its encoding and its prover data).
    let (mut instance, mut pre) = conformance::instance(&keys, 0x1C2);
    let i = pre.iter().position(|p| p.slot == program).unwrap();
    let lie = |c: &mut Ood| c.values[0] += crate::protocol::one();
    lie(pre[i].commitment.ood.as_mut().unwrap());
    lie(pre[i].data.ood.as_mut().unwrap());
    let j = instance.pre.iter().position(|(slot, _)| *slot == program).unwrap();
    lie(instance.pre[j].1.ood.as_mut().unwrap());
    if let Ok(narg) = conformance::prove(&keys, &instance, pre, conformance::Lie::None) {
        assert!(conformance::verify(&keys, &instance.pre, &narg).is_err(), "a false precommitted answer accepted");
    }
    // Equivocation: the cap of P, the answers of P′ (P′ ≠ P in one carrier), then P opened honestly.
    let (mut instance, mut pre) = conformance::instance(&keys, 0x1C4);
    let i = pre.iter().position(|p| p.slot == program).unwrap();
    let mut other = instance.words.iter().find(|(id, _)| *id == program).unwrap().1.clone();
    other[3] ^= 0x8000_0000_0000_0001;
    let points = pre[i].commitment.ood.as_ref().unwrap().points.clone();
    let values = p_hat(&Carriers::Borrowed(&other), &points[0], &points[1]).unwrap();
    assert_ne!(values, pre[i].commitment.ood.as_ref().unwrap().values);
    pre[i].commitment.ood.as_mut().unwrap().values = values;
    pre[i].data.ood.as_mut().unwrap().values = values;
    let j = instance.pre.iter().position(|(slot, _)| *slot == program).unwrap();
    instance.pre[j].1.ood.as_mut().unwrap().values = values;
    if let Ok(narg) = conformance::prove(&keys, &instance, pre, conformance::Lie::None) {
        assert!(conformance::verify(&keys, &instance.pre, &narg).is_err(), "answers of P' accepted");
    }
    // Points that are not the cap's are refused by the verifier.
    let (instance2, pre2) = conformance::instance(&keys, 0x1C3);
    let narg = conformance::prove(&keys, &instance2, pre2, conformance::Lie::None).unwrap();
    assert!(conformance::verify(&keys, &instance2.pre, &narg).is_ok());
    let mut moved_points = instance2.pre.clone();
    let k = moved_points.iter().position(|(slot, _)| *slot == program).unwrap();
    moved_points[k].1.ood.as_mut().unwrap().points[0][0] += crate::protocol::one();
    assert!(conformance::verify(&keys, &moved_points, &narg).is_err());

    // Sites: the precommitted slots' binding rounds, F1 on the trace, every round derived at 129.
    let sites = FlockSlim::sites(&keys.pk.params, &KeyEnv { scratch: &scratch("wc1s") }).unwrap();
    for slot in [4u8, 3] {
        assert!(sites.iter().any(|s| s.role == format!("slot {slot}: precommitment binding: two K points from one RO output over the cap (per RO query)")));
    }
    assert!(sites.iter().any(|s| s.role == "slot 0: F1 commitment binding (two points, one squeeze)"));
    assert!(sites.iter().all(|s| s.margin_bits() >= 1.0));
}

fn schedule_sites(row: &SlotRow) -> Vec<Site> {
    sites::opening_sites(row, &schedule::opening(row, if row.f1 { 2 } else { 0 }), "")
}

/// D6 (the flock review): every row of every profile derives and validates in Flock, and every site of its commitment and opening
/// clears 129 bits with its grinding counted (derive at 129; the ledger certifies 128).
#[test]
fn d6_every_site_of_every_row_is_derived_at_129() {
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in LOG_MIN..=LOG_MAX {
            let row = SlotRow::new(kind, log).unwrap_or_else(|e| panic!("{kind:?} 2^{log}: {e}"));
            let mut sites = schedule_sites(&row);
            if row.f1 {
                sites.push(sites::f1_site(&row, ""));
            }
            let json = sites_json(&sites);
            assert_eq!(json["meets_target"], true, "{kind:?} 2^{log}");
            let min = json["min_margin_bits"].as_f64().unwrap();
            assert!(min >= 1.0, "{kind:?} 2^{log}: derived at 129, min margin {min}");
        }
        assert!(SlotRow::new(kind, LOG_MIN - 1).is_err() && SlotRow::new(kind, LOG_MAX + 1).is_err());
    }
}

/// D3 (flock review m2): the ring switch's PoW is 4 bits in every row, so its round is 7/2^128 behind 4 bits = 2^-129.19.
#[test]
fn d3_the_ring_switch_grinds_four_bits() {
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in LOG_MIN..=LOG_MAX {
            let row = SlotRow::new(kind, log).unwrap();
            assert_eq!(row.grinding.ring_switch_bits, 4, "{kind:?} 2^{log}");
            let ops = schedule::opening(&row, if row.f1 { 2 } else { 0 });
            let at = ops.iter().position(|op| matches!(op, Op::Squeeze { site: SiteKey::RingSwitch, .. })).unwrap();
            assert_eq!(ops[at - 1], Op::Grind { bits: 4 });
            let site = schedule_sites(&row).into_iter().find(|s| s.role == "ring switch r''").unwrap();
            assert!((site.margin_bits() - (4.0 - 7f64.log2())).abs() < 1e-9, "{kind:?} 2^{log}");
        }
    }
}

/// The ladders match the reviews' re-derivations at 129 bits: slim's and fast's query counts at n = 22 (2^23 carriers)
/// and n = 30 (2^31) are the r129 recomputation's (`recompute_flock_sites.py`), P-UD's are the flock review's fixed ud2 (`ledger.json`),
/// with its PoWs (ring switch 4, claim 1, consistency 4).
#[test]
fn rows_are_the_reviews_r129() {
    let queries = |kind, log| SlotRow::new(kind, log).unwrap().verifier.queries;
    assert_eq!(queries(ProfileKind::Slim, 23), vec![120, 60, 41, 32, 27]);
    assert_eq!(queries(ProfileKind::Fast, 23), vec![246, 120, 80, 60, 49]);
    assert_eq!(queries(ProfileKind::Slim, 31), vec![120, 60, 41, 32, 27, 24, 22, 21]);
    assert_eq!(queries(ProfileKind::Fast, 31), vec![246, 120, 80, 60, 49, 41, 36, 32]);
    assert_eq!(queries(ProfileKind::Ud, 23), vec![167, 137, 124, 119, 117]);
    assert_eq!(queries(ProfileKind::Ud, 31), vec![167, 137, 124, 119, 116, 115, 114, 114]);
    let slim = SlotRow::new(ProfileKind::Slim, 23).unwrap();
    assert_eq!((slim.grinding.ring_switch_bits, slim.grinding.claim_batch_bits), (4, 8));
    assert_eq!(slim.verifier.claim_batch_grinding_bits, vec![7, 8, 9, 10, 11]);
    let ud = SlotRow::new(ProfileKind::Ud, 23).unwrap();
    assert_eq!(ud.verifier.claim_batch_grinding_bits, vec![1; 5]);
    assert_eq!(ud.verifier.consistency_batch_grinding_bits, vec![4; 5]);
}

/// D5 (flock review m3): every fold round's bound is a proven MCA bound, BCGM25 Thm 5 under Johnson and BCIKS20 Thm 4.1 under
/// unique decoding (never BCHKS25 Thm 4.6), recomputed here from the theorem statements: the round's error is
/// (2^(ℓ−1)·a + 2L)/2^256 with a = (m+½)^7 n²/(3ρ^(3/2)), m = max(⌈√ρ/(2η)⌉, 3), resp. a = n.
#[test]
fn d5_fold_rounds_use_proven_mca_bounds() {
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in [LOG_MIN, 23, 28, LOG_MAX] {
            let row = SlotRow::new(kind, log).unwrap();
            let shapes = schedule::level_shapes(&row);
            for site in schedule_sites(&row).iter().filter(|s| s.role.starts_with("fold rounds")) {
                let level = site.level as usize;
                let rate = row.verifier.log_inv_rates[level];
                let lanes = shapes[level].lanes as f64;
                let n = (shapes[level].log_block as f64).exp2();
                let rho = (-(rate as f64)).exp2();
                let (a, list) = if row.f1 {
                    assert!(site.reference.starts_with("BCGM25 Thm 5"), "{}", site.reference);
                    let m = (rho.sqrt() / (2.0 * params::ETA)).ceil().max(3.0);
                    assert!(1.0 - rho.sqrt() - params::ETA <= 1.0 - (1.0 + 1.0 / (2.0 * m)) * rho.sqrt(), "BCGM25's radius");
                    ((m + 0.5).powi(7) * n * n / (3.0 * rho.powf(1.5)), 1.0 / (2.0 * params::ETA * rho.sqrt()))
                } else {
                    assert!(site.reference.starts_with("BCIKS20 Thm 4.1"), "{}", site.reference);
                    (n, 1.0)
                };
                assert!(!site.reference.contains("BCHKS25"));
                let want = ((lanes / 2.0) * a + 2.0 * list).log2() - 256.0;
                assert!((site.error_log2() - want).abs() < 1e-6, "{kind:?} 2^{log} level {level}: {} vs {want}", site.error_log2());
                assert!(site.margin_bits() > 30.0, "{kind:?} 2^{log}: fold rounds far above the target");
            }
        }
    }
}

/// D4 (flock review m1, the fork): a single claim draws no batching coefficient. P-UD's schedule has no transport squeeze, its
/// live draws (Flock's real calls) none either, and its ring-switch round is 7/2^128; with F1's two extra claims the
/// three coefficients are drawn behind the transport's 8-bit PoW.
#[test]
fn d4_a_single_claim_draws_no_batching_coefficient() {
    let key = key_of::<FlockUd>(LOG);
    let row = key.params.row(TRACE).unwrap();
    let ops = schedule::opening(row, 0);
    assert!(!ops.iter().any(|op| matches!(op, Op::Squeeze { site: SiteKey::Transport, .. })));
    let words = carriers(LOG, 0xD4);
    let live = record_draws::<FlockUd>(&key, &words);
    assert!(!live.contains(&SiteKey::Transport));
    let ring = schedule_sites(row).into_iter().find(|s| s.role == "ring switch r''").unwrap();
    assert!(matches!(ring.error, SiteError::Loss(7)));
    let (narg, claim) = prove_once::<FlockUd>(&key, &words, b"d4");
    assert_eq!(verify_once::<FlockUd>(&key, &narg, b"d4").unwrap(), claim);
    let slim = SlotRow::new(ProfileKind::Slim, LOG).unwrap();
    let ops = schedule::opening(&slim, 2);
    let at = ops.iter().position(|op| matches!(op, Op::Squeeze { site: SiteKey::Transport, n: 3, .. })).unwrap();
    assert_eq!(ops[at - 1], Op::Grind { bits: 8 });
}

/// The commitment of `words` and one opening of a random point on a fresh transcript, as the seam runs them.
fn prove_once<B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>>(
    key: &FlockKey,
    words: &[u128],
    statement: &[u8],
) -> (Vec<u8>, BitClaim) {
    let mut ch = jt::prover(statement);
    let (commitment, mut data) = B::commit(key, SlotInput::new(TRACE, Carriers::Owned(words.to_vec()))).unwrap();
    let token = B::send_commitment(key, &mut ch, &commitment, &mut data, None).unwrap();
    let log = words.len().trailing_zeros() as usize;
    let point = ch.challenges(7 + log);
    let value = bit_mle(words, &point);
    ch.send(&[value]);
    let claim = BitClaim { slot: TRACE, point, value };
    let opening = ProverOpening { claim: claim.clone(), commitment: &commitment, data, carriers: Some(Carriers::Borrowed(words)), absorbed: token };
    B::open(key, &mut ch, vec![opening]).unwrap();
    (ch.narg().to_vec(), claim)
}

fn verify_once<B: Pcs<Commitment = FlockCommitment, VerifierKey = FlockKey>>(key: &FlockKey, narg: &[u8], statement: &[u8]) -> PcsResult<BitClaim> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut ch = jt::verifier(statement, narg);
        let (commitment, token) = B::receive_commitment(key, &mut ch, TRACE)?;
        let log = key.params.row(TRACE)?.log_carriers as usize;
        let point = ch.challenges(7 + log);
        let value = ch.recv(1).map_err(|_| PcsError::Decode("value"))?[0];
        let claim = BitClaim { slot: TRACE, point, value };
        B::verify(key, ch, vec![VerifierOpening { claim: claim.clone(), commitment: &commitment, absorbed: token }])?;
        Ok(claim)
    }))
    .unwrap_or_else(|_| panic!("the verifier panicked"))
}

fn key_of<B: Pcs<ProverKey = FlockKey, Params = FlockParams>>(log: u32) -> FlockKey {
    let params = B::params(&Layout::trace(log)).unwrap();
    B::prover_key(&params, &KeyEnv { scratch: &scratch("k") }).unwrap()
}

/// Flock's prover and verifier make exactly the schedule's calls (the prover's challenger and the verifier's replay
/// refuse anything else), at several sizes; the live draws are the site table's rounds.
#[test]
fn the_schedule_is_flocks_transcript_and_the_draws_are_the_site_table() {
    for log in [LOG, LOG + 1, LOG + 3] {
        check_schedule::<FlockSlim>(log);
        check_schedule::<FlockFast>(log);
        check_schedule::<FlockUd>(log);
    }
}

fn check_schedule<B>(log: u32)
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey, VerifierKey = FlockKey, Params = FlockParams>,
{
    let key = key_of::<B>(log);
    let words = carriers(log, 0x5C4E + u64::from(log));
    let (narg, claim) = prove_once::<B>(&key, &words, b"schedule");
    assert_eq!(verify_once::<B>(&key, &narg, b"schedule").unwrap(), claim);
    assert_eq!(bit_mle(&words, &claim.point), claim.value);
    // The table's rounds and squeezes are the schedule's; the live run drew exactly those (it followed the schedule).
    let row = key.params.row(TRACE).unwrap();
    let ops = schedule::opening(row, if row.f1 { 2 } else { 0 });
    let sites = sites::opening_sites(row, &ops, "");
    let rounds: u64 = schedule::site_counts(&ops).iter().map(|(_, r, _)| r).sum();
    assert_eq!(sites.iter().map(|s| s.multiplicity).sum::<u64>(), rounds);
    let live = record_draws::<B>(&key, &words);
    let expected: Vec<SiteKey> = ops.iter().filter_map(|op| match op { Op::Squeeze { site, .. } => Some(*site), _ => None }).collect();
    assert_eq!(live, expected, "2^{log}: live draws");
}

/// The sites of the squeezes a live opening makes, in order.
fn record_draws<B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>>(key: &FlockKey, words: &[u128]) -> Vec<SiteKey> {
    direct_open::<B>(key, words, false).1
}

/// Flock's opening called directly on a fresh transcript, F1's claims dense or factored: (NARG, the squeezes' sites).
fn direct_open<B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>>(
    key: &FlockKey,
    words: &[u128],
    dense: bool,
) -> (Vec<u8>, Vec<SiteKey>) {
    let row = key.params.row(TRACE).unwrap();
    let mut ch = jt::prover(b"draws");
    let (commitment, mut data) = B::commit(key, SlotInput::new(TRACE, Carriers::Borrowed(words))).unwrap();
    B::send_commitment(key, &mut ch, &commitment, &mut data, Some(&Carriers::Borrowed(words))).unwrap();
    let point: Vec<F128> = ch.challenges(7 + row.log_carriers as usize).into_iter().map(to_flock).collect();
    let packed: Vec<PackedDirectClaim> = data
        .ood
        .iter()
        .flat_map(|ood| {
            ood.points.iter().zip(ood.values).map(|(z, y)| {
                let z: Vec<F128> = z.iter().copied().map(to_flock).collect();
                let eq_ind = if dense {
                    DirectEqInd::Dense(flock_multilinear::eq_table(&z, F128::ONE, flock_multilinear::IndexOrder::LowToHigh))
                } else {
                    DirectEqInd::EqPoint(z.clone())
                };
                PackedDirectClaim { point: z, value: to_flock(y), eq_ind }
            })
        })
        .collect();
    let values: Vec<F128> = packed.iter().map(|c| c.value).collect();
    let ops = schedule::opening(row, packed.len());
    let flock_commitment = flock_core::pcs::Commitment { cap: commitment.cap.clone(), params: row.pcs.clone() };
    let mut challenger = ProverChallenger::new(&mut ch, &ops, PublicValues { cap: &commitment.cap, packed: &values });
    open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding(
        as_flock(words).to_vec(),
        &data.flock,
        &flock_commitment,
        &[&point[6..]],
        &[],
        &packed,
        &PaddingSpec::dense(row.m),
        &row.prover,
        row.grinding,
        &mut challenger,
    );
    assert!(challenger.finished());
    let drawn = challenger.drawn;
    (ch.narg().to_vec(), drawn)
}

/// F1's (and W-C1's) packed-direct claims ride factored (the fork's EqPoint in the general combine, no 2^L-word eq
/// table per claim): the opening's bytes equal those with the dense tables, for slim and fast, over several sizes.
#[test]
fn factored_binding_claims_prove_the_same_bytes() {
    for log in [LOG, LOG + 1, LOG + 3] {
        for (name, key) in [("slim", key_of::<FlockSlim>(log)), ("fast", key_of::<FlockFast>(log))] {
            let words = carriers(log, 0xFAC7 + u64::from(log));
            let (dense, _) = direct_open::<FlockSlim>(&key, &words, true);
            let (factored, _) = direct_open::<FlockSlim>(&key, &words, false);
            assert_eq!(dense, factored, "{name} 2^{log}");
        }
    }
}

/// The byte range of every op and hint in an honest NARG: (what, start, end).
fn narg_map<B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>>(key: &FlockKey, words: &[u128]) -> (Vec<u8>, Vec<(String, usize, usize)>) {
    let row = key.params.row(TRACE).unwrap();
    let mut ch = jt::prover(b"mutations");
    let (commitment, mut data) = B::commit(key, SlotInput::new(TRACE, Carriers::Borrowed(words))).unwrap();
    let mut map = Vec::new();
    let at = ch.narg().len();
    let token = B::send_commitment(key, &mut ch, &commitment, &mut data, Some(&Carriers::Borrowed(words))).unwrap();
    map.push(("commitment and F1".to_string(), at, ch.narg().len()));
    let point = ch.challenges(7 + row.log_carriers as usize);
    let value = bit_mle(words, &point);
    ch.send(&[value]);
    let start = ch.narg().len();
    let claim = BitClaim { slot: TRACE, point, value };
    let opening = ProverOpening { claim, commitment: &commitment, data, carriers: Some(Carriers::Borrowed(words)), absorbed: token };
    B::open(key, &mut ch, vec![opening]).unwrap();
    let narg = ch.narg().to_vec();
    // Every op's range from the schedule's NARG forms (K messages 16 bytes, byte strings length-prefixed, nonces
    // LEB128), then the level hints (length-prefixed).
    let ops = schedule::opening(row, if row.f1 { 2 } else { 0 });
    let mut pos = start;
    for (i, op) in ops.iter().enumerate() {
        let len = match *op {
            Op::Message { kind: MsgKind::Cap { .. }, len } => 8 + len,
            Op::Message { len, .. } => 16 * len,
            Op::Grind { bits } if bits > 0 => leb128_len(&narg[pos..]),
            _ => 0,
        };
        if len > 0 {
            map.push((format!("op {i} {op:?}"), pos, pos + len));
        }
        pos += len;
    }
    for (level, shape) in schedule::level_shapes(row).iter().enumerate() {
        let rows = 16 * shape.lanes * shape.queries;
        map.push((format!("level {level} rows"), pos + 8, pos + 8 + rows));
        // A level whose cap is its whole tree has empty paths.
        if shape.path_len() > 0 {
            map.push((format!("level {level} paths"), pos + 8 + rows, pos + 8 + shape.hint_len()));
        }
        pos += 8 + shape.hint_len();
    }
    assert_eq!(pos, narg.len(), "the map covers the NARG string");
    (narg, map)
}

fn leb128_len(bytes: &[u8]) -> usize {
    bytes.iter().position(|b| b & 0x80 == 0).expect("a LEB128 nonce") + 1
}

/// One mutation per transcript field (every message, every proof-of-work nonce, the commitment and F1's answers) and
/// per query of every level hint (its opened row and its Merkle path): all rejected. A message byte is flipped (first,
/// middle and last byte). A nonce is replaced by the nonce one smaller, which fails its proof of work because the prover
/// sends the least passing nonce (a nonce of 0 has no smaller one; any other passing nonce is an equally valid proof of
/// work, the nonce binds nothing else). Hints enter no challenge, so a flipped byte there is already tamper-and-continue.
#[test]
fn every_field_hint_and_query_is_bound() {
    mutations::<FlockSlim>();
    mutations::<FlockFast>();
    mutations::<FlockUd>();
}

fn leb128(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn mutations<B>()
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey, VerifierKey = FlockKey, Params = FlockParams>,
{
    let key = key_of::<B>(LOG);
    let words = carriers(LOG, 0x3017);
    let (narg, map) = narg_map::<B>(&key, &words);
    assert!(verify_once::<B>(&key, &narg, b"mutations").is_ok());
    let row = key.params.row(TRACE).unwrap();
    let shapes = schedule::level_shapes(row);
    let (mut checked, mut least) = (0, 0);
    for (what, start, end) in &map {
        if what.contains("Grind") {
            let nonce = narg[*start..*end].iter().rev().fold(0u64, |acc, b| (acc << 7) | u64::from(b & 0x7f));
            if nonce == 0 {
                least += 1;
                continue;
            }
            let bad: Vec<u8> = [&narg[..*start], &leb128(nonce - 1)[..], &narg[*end..]].concat();
            assert!(verify_once::<B>(&key, &bad, b"mutations").is_err(), "{what}: nonce {nonce} - 1 accepted");
            checked += 1;
            continue;
        }
        let mut cuts = vec![*start, (start + end) / 2, end - 1];
        if let Some(level) = what.strip_prefix("level ").and_then(|w| w.split(' ').next()).and_then(|l| l.parse::<usize>().ok()) {
            let shape = shapes[level];
            let per = if what.ends_with("rows") { 16 * shape.lanes } else { 32 * shape.path_len() };
            cuts = (0..shape.queries).map(|q| start + q * per).collect();
        }
        for at in cuts {
            let mut bad = narg.clone();
            bad[at] ^= 0x01;
            assert!(verify_once::<B>(&key, &bad, b"mutations").is_err(), "{what}: byte {at} flipped");
            checked += 1;
        }
    }
    assert!(checked > 300 && least < 20, "{checked} mutations, {least} least nonces");
}

/// The proof is the same bytes under 1, 3 and 8 threads.
#[test]
fn proofs_do_not_depend_on_the_thread_count() {
    let key = key_of::<FlockSlim>(LOG + 1);
    let words = carriers(LOG + 1, 0x7EAD);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| prove_once::<FlockSlim>(&key, &words, b"threads").0)
    };
    let one = run(1);
    assert_eq!(run(3), one);
    assert_eq!(run(8), one);
    assert!(verify_once::<FlockSlim>(&key, &one, b"threads").is_ok());
}

/// D1 = F1 (flock review G1; review M2/G1): the commitment's two out-of-domain points are one challenge right
/// after its cap, so the commitment is bound to one member of its Johnson list before the PIOP draws anything. The
/// attack it closes: commit to a word with several list members and choose which one to open after the frontend's
/// challenges. Here (1) the PIOP's first challenge depends on the answers, so they are fixed before
/// the frontend; (2) answers that are not P's (a prover equivocating to another polynomial P′) are rejected by the
/// opening, which proves them as claims on the committed word.
#[test]
fn d1_commit_time_points_bind_the_commitment_before_the_frontend() {
    let key = key_of::<FlockSlim>(LOG);
    let row = key.params.row(TRACE).unwrap().clone();
    let words = carriers(LOG, 0xF1);
    let (narg, _) = prove_once::<FlockSlim>(&key, &words, b"f1");
    // The answers are the two K messages right after the commitment message.
    let commitment_len = 8 + 2 + (32 << row.cap_depth);
    let first_challenge = |narg: &[u8]| {
        let mut v = jt::verifier(b"f1", narg);
        FlockSlim::receive_commitment(&key, &mut v, TRACE).unwrap();
        v.challenges(1)[0]
    };
    let mut flipped = narg.clone();
    flipped[commitment_len] ^= 1;
    assert_ne!(first_challenge(&narg), first_challenge(&flipped), "the frontend's first challenge depends on F1's answers");
    assert!(verify_once::<FlockSlim>(&key, &flipped, b"f1").is_err());

    // An equivocating prover: commits to P, answers F1 with P′'s values (P′ differs from P in one carrier), then opens
    // P honestly at the PIOP's point. The opening's packed-direct claims are false for the committed word.
    let mut other = words.clone();
    other[words.len() / 2] ^= 0x8000_0000_0000_0001;
    let mut ch = jt::prover(b"f1-equivocation");
    let (commitment, mut data) = FlockSlim::commit(&key, SlotInput::new(TRACE, Carriers::Borrowed(&words))).unwrap();
    let token = FlockSlim::send_commitment(&key, &mut ch, &commitment, &mut data, Some(&Carriers::Borrowed(&other))).unwrap();
    let ood = data.ood.clone().unwrap();
    assert_ne!(p_hat(&Carriers::Borrowed(&words), &ood.points[0], &ood.points[1]).unwrap(), ood.values, "P′'s answers differ from P's");
    let point = ch.challenges(7 + LOG as usize);
    let value = bit_mle(&words, &point);
    ch.send(&[value]);
    let claim = BitClaim { slot: TRACE, point, value };
    let opening = ProverOpening { claim, commitment: &commitment, data, carriers: Some(Carriers::Borrowed(&words)), absorbed: token };
    let narg = match FlockSlim::open(&key, &mut ch, vec![opening]) {
        Ok(()) => ch.narg().to_vec(),
        Err(_) => return, // Flock's prover refused the false claims: no proof at all.
    };
    assert!(verify_once::<FlockSlim>(&key, &narg, b"f1-equivocation").is_err(), "F1 answers of another polynomial accepted");
}

/// D2 = F2b (flock review G2; review M1/G2): every out-of-domain point of a recursive level is drawn before any
/// answer of the level is absorbed. The attack it closes: answer the first point, then see the second point depend on that answer
/// (the second point and the first glue were one round). Here (1) in the schedule (which Flock's live calls follow,
/// test above) the level's points are consecutive squeezes before its first answer; (2) changing the first answer
/// in the NARG leaves both points unchanged (they were drawn before it), and the proof is rejected.
#[test]
fn d2_every_point_of_a_level_is_drawn_before_its_answers() {
    for kind in [ProfileKind::Slim, ProfileKind::Fast] {
        let row = SlotRow::new(kind, LOG + 2).unwrap();
        let ops = schedule::opening(&row, 2);
        let mut seen = 0;
        for (i, op) in ops.iter().enumerate() {
            if let Op::Squeeze { site: SiteKey::OodBinding { level }, joins: false, .. } = op {
                assert_eq!(row.verifier.ood_samples[*level], 2);
                assert!(matches!(ops[i + 1], Op::Squeeze { site: SiteKey::OodBinding { level: l }, joins: true, .. } if l == *level));
                assert!(matches!(ops[i + 2], Op::Message { kind: MsgKind::OodValue, .. }));
                seen += 1;
            }
        }
        assert_eq!(seen, row.verifier.recursive_steps, "{kind:?}: one F2b round per recursive level");
    }
    let key = key_of::<FlockSlim>(LOG);
    let row = key.params.row(TRACE).unwrap().clone();
    let words = carriers(LOG, 0xF2B);
    let (narg, map) = narg_map::<FlockSlim>(&key, &words);
    let ops = schedule::opening(&row, 2);
    let first_answer = ops
        .iter()
        .enumerate()
        .position(|(i, op)| i > 0 && matches!(op, Op::Message { kind: MsgKind::OodValue, .. }) && matches!(ops[i - 1], Op::Squeeze { site: SiteKey::OodBinding { level: 1 }, .. }))
        .unwrap();
    let points_of_level_1 = |narg: &[u8]| -> Vec<Vec<F128>> {
        let mut v = jt::verifier(b"mutations", narg);
        let (commitment, _) = FlockSlim::receive_commitment(&key, &mut v, TRACE).unwrap();
        v.challenges(7 + LOG as usize);
        v.recv(1).unwrap();
        let ood = commitment.ood.unwrap();
        let values: Vec<F128> = ood.values.iter().copied().map(to_flock).collect();
        let public = PublicValues { cap: &commitment.cap, packed: &values };
        let records = challenger::replay(&mut v, &ops[..=first_answer], &public).unwrap();
        records
            .iter()
            .zip(&ops)
            .filter_map(|(r, op)| match (op, r) {
                (Op::Squeeze { site: SiteKey::OodBinding { level: 1 }, .. }, challenger::Record::Drawn(x)) => Some(x.clone()),
                _ => None,
            })
            .collect()
    };
    let (_, start, _) = map.iter().find(|(w, _, _)| w.starts_with(&format!("op {first_answer} "))).unwrap().clone();
    let mut flipped = narg.clone();
    flipped[start] ^= 1;
    let (a, b) = (points_of_level_1(&narg), points_of_level_1(&flipped));
    assert_eq!(a.len(), 2);
    assert_eq!(a, b, "the level's points are drawn before its first answer");
    assert!(verify_once::<FlockSlim>(&key, &flipped, b"mutations").is_err());
}

/// The values against independent oracles: F1's answers are P̂ at their points (a naive sum), and every honest
/// opening's value is G~(r) of the committed carriers (`bit_mle`, the conformance suite's evaluator).
#[test]
fn the_values_are_the_independent_oracles() {
    let words = carriers(10, 0x0AC1E);
    let za: Vec<K> = (0..10).map(|i| K::from_raw(0x1234_5678 + i * 977)).collect();
    let zb: Vec<K> = (0..10).map(|i| K::from_raw(0x9ABC_DEF0 ^ (i << 70))).collect();
    let naive = |z: &[K]| {
        let eq = crate::eq::eq_table(z);
        words.iter().zip(&eq).fold(zero(), |acc, (&w, &e)| acc + e * K::from_raw(w))
    };
    assert_eq!(p_hat(&Carriers::Borrowed(&words), &za, &zb).unwrap(), [naive(&za), naive(&zb)]);
    let key = key_of::<FlockFast>(LOG);
    let words = carriers(LOG, 0xACE);
    let (narg, claim) = prove_once::<FlockFast>(&key, &words, b"oracle");
    let verified = verify_once::<FlockFast>(&key, &narg, b"oracle").unwrap();
    assert_eq!(verified.value, bit_mle(&words, &verified.point));
    assert_eq!(verified, claim);
}

/// A proof of one slot with the schedule passed through `edit` and the message of op `tamper` altered, the prover
/// going on honestly from the altered transcript (tamper-and-continue); `None` when Flock's prover refuses.
fn prove_with<P: Profile>(key: &FlockKey, words: &[u128], edit: &dyn Fn(Vec<Op>) -> Vec<Op>, tamper: Option<usize>) -> Option<Vec<u8>> {
    let mut ch = jt::prover(b"tamper");
    let (commitment, mut data) = Flock::<P>::commit(key, SlotInput::new(TRACE, Carriers::Owned(words.to_vec()))).unwrap();
    let token = Flock::<P>::send_commitment(key, &mut ch, &commitment, &mut data, None).unwrap();
    let point = ch.challenges(7 + words.len().trailing_zeros() as usize);
    let value = bit_mle(words, &point);
    ch.send(&[value]);
    let claim = BitClaim { slot: TRACE, point, value };
    let opening = ProverOpening { claim, commitment: &commitment, data, carriers: Some(Carriers::Borrowed(words)), absorbed: token };
    Flock::<P>::open_slot_with(key, &mut ch, opening, edit, tamper).ok()?;
    Some(ch.narg().to_vec())
}

fn verify_with<P: Profile>(key: &FlockKey, narg: &[u8], edit: &dyn Fn(Vec<Op>) -> Vec<Op>) -> PcsResult<()> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut ch = jt::verifier(b"tamper", narg);
        let (commitment, token) = Flock::<P>::receive_commitment(key, &mut ch, TRACE)?;
        let point = ch.challenges(7 + key.params.row(TRACE)?.log_carriers as usize);
        let value = ch.recv(1).map_err(|_| PcsError::Decode("value"))?[0];
        let claim = BitClaim { slot: TRACE, point, value };
        Flock::<P>::verify_slot_with(key, &mut ch, VerifierOpening { claim, commitment: &commitment, absorbed: token }, edit)?;
        ch.finish().map_err(|_| PcsError::Decode("trailing bytes"))
    }))
    .unwrap_or_else(|_| panic!("the verifier panicked"))
}

/// The ops whose message a tampering prover can alter and still get accepted: every prover message of the
/// transcript, altered one at a time with tamper-and-continue (the prover answers honestly from the altered
/// transcript, so later challenges follow the altered message, unlike a flipped byte in a finished proof, which any
/// later challenge already exposes).
fn unchecked_messages<P: Profile>(key: &FlockKey, words: &[u128], edit: &dyn Fn(Vec<Op>) -> Vec<Op>) -> (usize, Vec<usize>) {
    let row = key.params.row(TRACE).unwrap();
    let ops = edit(schedule::opening(row, if row.f1 { 2 } else { 0 }));
    let honest = prove_with::<P>(key, words, edit, None).unwrap();
    assert!(verify_with::<P>(key, &honest, edit).is_ok());
    let messages: Vec<usize> = ops.iter().enumerate().filter(|(_, op)| matches!(op, Op::Message { .. })).map(|(i, _)| i).collect();
    let accepted = messages
        .iter()
        .copied()
        .filter(|&i| {
            let narg = prove_with::<P>(key, words, edit, Some(i));
            narg.is_some_and(|narg| {
                assert_ne!(narg, honest, "op {i}: the tampered message is in the proof");
                verify_with::<P>(key, &narg, edit).is_ok()
            })
        })
        .collect();
    (messages.len(), accepted)
}

/// The as-run transcript: the final round message sent and absorbed, as Flock does.
fn as_run(ops: Vec<Op>) -> Vec<Op> {
    ops.into_iter().map(|op| match op { Op::Unsent { len } => Op::Message { kind: MsgKind::SumcheckHalf, len }, op => op }).collect()
}

/// The flock review's new finding (m5): Flock's verifier never checks the round message after the final level's last fold. The
/// detector (tamper-and-continue over every prover message) finds exactly that message, both of its halves, in the
/// as-run transcript, and nothing else; the backend does not send it (`Op::Unsent`).
#[test]
fn m5_the_detector_finds_flocks_unchecked_final_message() {
    let key = key_of::<FlockSlim>(LOG);
    let words = carriers(LOG, 0x3A5);
    let ops = as_run(schedule::opening(key.params.row(TRACE).unwrap(), 2));
    let (count, accepted) = unchecked_messages::<Slim>(&key, &words, &as_run);
    let unsent: Vec<usize> = schedule::opening(key.params.row(TRACE).unwrap(), 2)
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op, Op::Unsent { .. }))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(unsent.len(), 2);
    assert!(unsent.iter().all(|&i| matches!(ops[i], Op::Message { kind: MsgKind::SumcheckHalf, len: 2 })));
    assert_eq!(accepted, unsent, "of {count} messages, the unchecked ones are the final round message's halves");
}

/// Every prover message is checked (flock review m5, generalised): altering any one of them with tamper-and-continue makes the
/// verifier reject, for every profile. The other NARG bytes are checked as well: proof-of-work nonces by the grind
/// check, level hints (rows, paths) through the Merkle caps, and neither enters a later challenge, so a flipped byte
/// is already a tamper-and-continue there (`every_field_hint_and_query_is_bound`). The unsent final message is the
/// verifier's own zeros.
#[test]
fn every_prover_message_is_checked() {
    fn check<P: Profile>(log: u32) {
        let key = key_of::<Flock<P>>(log);
        let words = carriers(log, 0xC4EC + u64::from(log));
        let (count, accepted) = unchecked_messages::<P>(&key, &words, &|ops| ops);
        assert!(count > 40, "{count} messages");
        assert!(accepted.is_empty(), "{:?} 2^{log}: unchecked messages at ops {accepted:?}", P::KIND);
    }
    check::<Slim>(LOG);
    check::<Fast>(LOG);
    check::<Ud>(LOG);
    check::<Slim>(LOG + 3);
}

/// The certified rows are pinned (J3's small program and advice slots down to 2^15 carriers, up to 2^31): every
/// profile's row descriptor (the Ligerito TOML the prover and verifier are built from, plus binary-jolt's line) hashes to
/// its line in `rows.pins`, which an external site checker certifies against the
/// independent re-derivation (every round >= 129 bits, as the trace and as a precommitted slot).
#[test]
fn rows_equal_the_pins() {
    use sha2::Digest;
    let pins: Vec<(&str, u32, &str)> = include_str!("rows.pins")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f[0], f[1].parse().unwrap(), f[2])
        })
        .collect();
    let mut seen = 0;
    for (kind, name) in [(ProfileKind::Slim, "slim"), (ProfileKind::Fast, "fast"), (ProfileKind::Ud, "ud")] {
        for log in LOG_MIN..=LOG_MAX {
            let descriptor = SlotRow::new(kind, log).unwrap().descriptor().unwrap();
            let digest: String = sha2::Sha256::digest(&descriptor).iter().map(|b| format!("{b:02x}")).collect();
            let pin = pins.iter().find(|(p, l, _)| *p == name && *l == log).unwrap_or_else(|| panic!("{name} 2^{log}: no pin"));
            assert_eq!(pin.2, digest, "{name} 2^{log}: the row moved");
            seen += 1;
        }
    }
    assert_eq!(seen, pins.len(), "a pin without a row");
}

/// The Jolt-mode backend ids (the same enum as J7w's 9c4fcf744): 0 Akita, 1 binary WHIR, 2 flock's
/// Ligerito, and no other (J10.3); every flock profile is 2.
#[test]
fn backend_ids_are_jolt_mode() {
    assert_eq!(BackendId::Akita as u8, 0);
    assert_eq!(BackendId::BinaryWhir as u8, 1);
    assert_eq!(BackendId::Ligerito as u8, 2);
    assert_eq!(BackendId::ALL, [BackendId::Akita, BackendId::BinaryWhir, BackendId::Ligerito]);
    assert_eq!([FlockSlim::ID, FlockFast::ID, FlockUd::ID], [BackendId::Ligerito; 3]);
}

/// J3's per-run accounting (spec review round 3 #6): the sites that share a squeeze run add their errors in it, and every run
/// is derived at 129 with its PoW: every profile, every size 2^15..2^31, as the trace and as a precommitted slot. Two kinds
/// of run hold two sites: the transport's also holds L0's z₀ (Johnson; with 8 bits it stays >= 129 even if z₀ were
/// charged as much as the batching; slim at 7 bits: 2^-128.36), and each consistency glue also holds the next level's
/// first fold round (nothing is absorbed between them). A site's PoW is the least of its runs' (a fold site's first round
/// has the glue's PoW, its other rounds none). The fold round is at most 2^-40 of the glue's error (2^-90 under P-UD),
/// so a P-UD glue run, whose glue alone is 2^-129 with its bit, is at most 2^-129 (1 + 2^-90): less than 10^-26 bits
/// below 129 (the f64 sum rounds to the glue's term).
#[test]
fn every_squeeze_run_is_derived_at_129() {
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in LOG_MIN..=LOG_MAX {
            let program = SlotSpec { id: SlotId(4), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: log, live_carriers: None };
            for layout in [Layout::trace(log), Layout::new(vec![program]).unwrap()] {
                let params = match kind {
                    ProfileKind::Slim => FlockSlim::params(&layout),
                    ProfileKind::Fast => FlockFast::params(&layout),
                    ProfileKind::Ud => FlockUd::params(&layout),
                }
                .unwrap();
                let sites = FlockSlim::sites(&params, &KeyEnv { scratch: &scratch("runs") }).unwrap();
                let (rows, grinds) = site_runs(&params).unwrap();
                assert_eq!(rows.len(), sites.len());
                let mut error = vec![0f64; grinds.len()];
                let mut members: Vec<Vec<usize>> = vec![Vec::new(); grinds.len()];
                for (i, (site, runs)) in sites.iter().zip(&rows).enumerate() {
                    assert_eq!(runs.len() as u64, site.multiplicity, "{kind:?} 2^{log} {}", site.role);
                    let least = runs.iter().map(|&r| grinds[r]).min().expect("a site has a run");
                    assert_eq!(site.grind_bits, least, "{kind:?} 2^{log} {}: the least of its runs' PoW", site.role);
                    for &r in runs {
                        error[r] += site.error_log2().exp2();
                        members[r].push(i);
                    }
                }
                let (mut transport, mut glue) = (0, 0);
                for (r, (e, g)) in error.iter().zip(&grinds).enumerate() {
                    let bits = -e.log2() + f64::from(*g);
                    assert!(bits >= 129.0, "{kind:?} 2^{log} run {r}: {bits:.3} bits");
                    if members[r].len() < 2 {
                        continue;
                    }
                    let roles: Vec<&str> = members[r].iter().map(|&i| sites[i].role.as_str()).collect();
                    if roles.iter().any(|role| role.ends_with("transport batching")) {
                        transport += 1;
                        // The transport's run with z0: still >= 129 with z0 charged as the batching.
                        assert!(-(2.0 * e).log2() + f64::from(*g) >= 129.0, "{kind:?} 2^{log} run {r}");
                    } else {
                        glue += 1;
                        assert!(
                            roles.len() == 2 && roles[0].contains("consistency glue into level") && roles[1].contains("fold rounds of level"),
                            "{kind:?} 2^{log} run {r}: {roles:?}"
                        );
                        let (glue, fold) = (sites[members[r][0]].error_log2(), sites[members[r][1]].error_log2());
                        let below = if kind == ProfileKind::Ud { 90.0 } else { 40.0 };
                        assert!(fold <= glue - below, "{kind:?} 2^{log} run {r}: a fold round of 2^{fold:.1} beside 2^{glue:.1}");
                    }
                }
                let levels = params.rows[0].1.verifier.recursive_steps;
                assert_eq!((transport, glue), (usize::from(kind.f1()), levels), "{kind:?} 2^{log}: the runs two sites share");
            }
        }
    }
}

/// The export's squeeze runs are the transcript's: walking a slot's schedule, a squeeze starts a run exactly when the prover
/// has sent something since the squeeze before it (a message, or a proof-of-work nonce); public absorbs (labels, the cap,
/// the binding answers already in the NARG), the derived target and the unsent final message are nothing the prover
/// chooses. Every profile and row, with and without binding claims. Before the fix the schedule split every consistency
/// glue from the next level's first fold, which follows it with nothing in between.
#[test]
fn the_exported_runs_are_the_transcripts_squeeze_runs() {
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in LOG_MIN..=LOG_MAX {
            let row = SlotRow::new(kind, log).unwrap();
            // The combination the backend runs first (binding claims exactly under the Johnson profiles), then the other.
            for packed in [if row.f1 { 2 } else { 0 }, if row.f1 { 0 } else { 2 }] {
                let ops = schedule::opening(&row, packed);
                let (mut expected, mut sent, mut next) = (Vec::new(), true, 0usize);
                for op in &ops {
                    match op {
                        Op::Message { .. } | Op::Grind { .. } => sent = true,
                        Op::Squeeze { .. } => {
                            if sent {
                                next += 1;
                            }
                            expected.push(next - 1);
                            sent = false;
                        }
                        Op::Public(_) | Op::Derived { .. } | Op::Unsent { .. } => {}
                    }
                }
                let (mut exported, mut next) = (Vec::new(), 0usize);
                for op in &ops {
                    if let Op::Squeeze { joins, .. } = *op {
                        if !joins {
                            next += 1;
                        }
                        exported.push(next - 1);
                    }
                }
                assert_eq!(exported, expected, "{kind:?} 2^{log} with {packed} binding claims");
            }
        }
    }
}

/// Spec review round 3 #5 and J3 round 5 (O2): a precommitment is slot-local. One program commitment (one encoding, which names
/// the program's role and size, not a slot id; its points derived again from its cap) verifies in proofs of two layouts
/// that differ in n (the trace's size), in their other slots and in the program's slot id: A has the program as slot 3
/// beside a 2^16 trace, B as slot 5 beside 2^15 trusted advice and a 2^17 trace. Negative cases: the same bytes are not
/// the trusted-advice slot of B (another role, same size), and a commitment of another program in their place fails
/// B's proof.
#[test]
fn wc1_one_program_commitment_serves_any_n_layout_and_slot_id() {
    let program = |id: u8| SlotSpec { id: SlotId(id), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: LOG, live_carriers: None };
    let trace = |log| SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: log, live_carriers: None };
    let advice = SlotSpec { id: SlotId(2), role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: LOG, live_carriers: None };
    let a = Keys::<FlockSlim>::new(Layout::new(vec![program(3), trace(LOG + 1)]).unwrap(), &scratch("reuse-a"));
    let b = Keys::<FlockSlim>::new(Layout::new(vec![program(5), advice, trace(LOG + 2)]).unwrap(), &scratch("reuse-b"));
    assert_ne!(a.pk.identity(), b.pk.identity(), "two layouts");
    let code = carriers(LOG, 0x5EED);
    let commit = |k: &Keys<FlockSlim>, id: u8| FlockSlim::commit(&k.pk, SlotInput::new(SlotId(id), Carriers::Borrowed(&code))).unwrap();
    let bytes = FlockSlim::encode(&commit(&a, 3).0).unwrap();
    assert_eq!(FlockSlim::encode(&commit(&b, 5).0).unwrap(), bytes, "one program commitment for both layouts and slot ids");

    let proof = |k: &Keys<FlockSlim>, program_id: u8, seed: u64| {
        let (mut words, mut pre, mut precommitments) = (Vec::new(), Vec::new(), Vec::new());
        for (i, spec) in k.layout.slots().iter().enumerate() {
            let w = if spec.id == SlotId(program_id) { code.clone() } else { carriers(spec.log_carriers, seed + 31 * i as u64) };
            if spec.lifetime != Lifetime::Proof {
                let (commitment, data) = FlockSlim::commit(&k.pk, SlotInput::new(spec.id, Carriers::Borrowed(&w))).unwrap();
                pre.push((spec.id, commitment.clone()));
                precommitments.push(Precommitment { slot: spec.id, commitment, data });
            }
            words.push((spec.id, w));
        }
        let instance = conformance::Instance { words, pre: pre.clone() };
        (conformance::prove(k, &instance, precommitments, conformance::Lie::None).unwrap(), pre)
    };
    for (k, program_id, seed) in [(&a, 3u8, 0xA1u64), (&b, 5, 0xB2)] {
        let (narg, pre) = proof(k, program_id, seed);
        // The verifier's precommitments: the program from the shared bytes, decoded by this key at this slot id.
        let shared = FlockSlim::decode(&k.vk, SlotId(program_id), &bytes).unwrap();
        let pre: Vec<_> = pre.into_iter().map(|(id, c)| if id == SlotId(program_id) { (id, shared.clone()) } else { (id, c) }).collect();
        assert!(conformance::verify(k, &pre, &narg).is_ok(), "the shared program commitment as slot {program_id}");
    }

    // Negative: the bytes are a program's, not B's trusted advice of the same size; another program's commitment in
    // their place fails B's proof.
    assert!(FlockSlim::decode(&b.vk, SlotId(2), &bytes).is_err(), "a program commitment as trusted advice");
    let (narg, pre) = proof(&b, 5, 0xB2);
    let other = FlockSlim::encode(&FlockSlim::commit(&b.pk, SlotInput::new(SlotId(5), Carriers::Owned(carriers(LOG, 0x0BAD)))).unwrap().0).unwrap();
    let wrong = FlockSlim::decode(&b.vk, SlotId(5), &other).unwrap();
    let pre: Vec<_> = pre.into_iter().map(|(id, c)| if id == SlotId(5) { (id, wrong.clone()) } else { (id, c) }).collect();
    assert!(conformance::verify(&b, &pre, &narg).is_err(), "another program's commitment");
}

// ---------------------------------------------------------------------------------------------------------------
// Position and token binding of the level openings (flock review follow-up m1: its probes, adopted). J1-f2's vacuity
// detector flips hint bytes, so it cannot see a Merkle check that ignores the queried position (J1-f3: a path for
// leaf 3 accepted when leaf 0 was asked) or the token's data (the cap taken from the commitment instead); these can.
// ---------------------------------------------------------------------------------------------------------------

/// The level hint check alone (`level_check`, the check J1-f2's `recv_hint` runs): on a small capped tree, for every
/// asked position q and every other position q', the opening of q' (its row and its capped path) in q's slot is refused,
/// and the honest opening of q is accepted. So the check is bound to the position the verifier derived.
#[test]
fn level_check_refuses_an_opening_at_another_position() {
    use flock_core::merkle::{cap_layer, merkle_proof_capped, merkle_tree, HashKind};
    for (lanes, log_block, cap_depth) in [(1usize, 3usize, 0usize), (2, 4, 1), (4, 5, 2), (2, 4, 4)] {
        let n = 1usize << log_block;
        let row_len = 16 * lanes;
        let data: Vec<u8> = (0..n * row_len).map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17) as u8 ^ (i >> 3) as u8).collect();
        let tree = merkle_tree(&data, n, HashKind::Sha256);
        let cap: Vec<u8> = cap_layer(&tree, n, cap_depth).iter().flat_map(|h| h.iter().copied()).collect();
        let shape = schedule::LevelShape { lanes, log_block, cap_depth, queries: 1 };
        let opening = |q: usize| -> Vec<u8> {
            let path: Vec<u8> = merkle_proof_capped(&tree, n, q, cap_depth).iter().flat_map(|h| h.iter().copied()).collect();
            [&data[q * row_len..(q + 1) * row_len], &path[..]].concat()
        };
        let mut refused = 0;
        for asked in 0..n {
            assert!(level_check(shape, vec![asked], 0)(&cap, &opening(asked)), "honest opening of {asked} refused");
            for given in (0..n).filter(|&g| g != asked) {
                assert!(!level_check(shape, vec![asked], 0)(&cap, &opening(given)), "opening of {given} accepted at {asked}");
                refused += 1;
            }
        }
        assert_eq!(refused, n * (n - 1));
    }
}

/// End to end, every profile: a level's query j answered with query k's valid opening (row and path of another
/// position, swapped between j and k, or k's copied into j) is rejected by the verifier, for every level.
#[test]
fn an_opening_at_another_position_is_rejected() {
    position_swaps::<FlockSlim>();
    position_swaps::<FlockFast>();
    position_swaps::<FlockUd>();
}

fn position_swaps<B>()
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey, VerifierKey = FlockKey, Params = FlockParams>,
{
    let key = key_of::<B>(LOG);
    let words = carriers(LOG, 0x3017);
    let (narg, map) = narg_map::<B>(&key, &words);
    assert!(verify_once::<B>(&key, &narg, b"mutations").is_ok());
    let row = key.params.row(TRACE).unwrap();
    let range = |name: String| map.iter().find(|(w, _, _)| *w == name).map(|&(_, s, e)| (s, e));
    let mut probes = 0;
    for (level, shape) in schedule::level_shapes(row).iter().enumerate() {
        let (rs, _) = range(format!("level {level} rows")).expect("a level's rows");
        let ps = range(format!("level {level} paths")).map(|r| r.0);
        let (rl, pl) = (16 * shape.lanes, 32 * shape.path_len());
        let opening = |nb: &[u8], j: usize| -> Vec<u8> {
            let mut o = nb[rs + j * rl..rs + (j + 1) * rl].to_vec();
            if let Some(p) = ps {
                o.extend_from_slice(&nb[p + j * pl..p + (j + 1) * pl]);
            }
            o
        };
        let put = |nb: &mut Vec<u8>, j: usize, o: &[u8]| {
            nb[rs + j * rl..rs + (j + 1) * rl].copy_from_slice(&o[..rl]);
            if let Some(p) = ps {
                nb[p + j * pl..p + (j + 1) * pl].copy_from_slice(&o[rl..]);
            }
        };
        let mut done = 0;
        for j in 0..shape.queries {
            let k = (j + 1) % shape.queries;
            let (oj, ok) = (opening(&narg, j), opening(&narg, k));
            if oj == ok {
                continue; // the same position drawn twice: the same opening
            }
            let mut swapped = narg.clone();
            put(&mut swapped, j, &ok);
            put(&mut swapped, k, &oj);
            assert!(verify_once::<B>(&key, &swapped, b"mutations").is_err(), "level {level}: queries {j} and {k} swapped");
            let mut copied = narg.clone();
            put(&mut copied, j, &ok);
            assert!(verify_once::<B>(&key, &copied, b"mutations").is_err(), "level {level}: query {j} answered with {k}'s opening");
            done += 1;
            if done == 4 {
                break;
            }
        }
        assert!(done > 0, "level {level}: no two distinct openings");
        probes += 2 * done;
    }
    println!("position probes ({}): {probes} rejected", std::any::type_name::<B>());
}

/// As WHIR's token test (adopted from the flock review's follow-up): the seam's verifier replayed with chosen tokens, on a layout
/// with a precommitted program slot and two per-proof slots of one size. The true tokens, and forged ones carrying the
/// true data, are accepted; two slots' tokens swapped, or a token whose cap is one bit off, rejected. The header bytes
/// of a token's data (slot / role, log2 N) are reported, not asserted: the check reads only the cap from them, and the
/// header is bound where the verifier decodes the commitment against its own layout (flock review follow-up n1).
#[test]
fn each_opening_is_bound_to_its_own_token() {
    tokens_bound::<FlockSlim>();
    tokens_bound::<FlockFast>();
    tokens_bound::<FlockUd>();
}

#[derive(Clone, Copy, Debug)]
enum Tok {
    True,
    Forged,
    Swap(usize, usize),
    FlipCap(usize),
    FlipHeader(usize),
}

fn tokens_bound<B>()
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey, VerifierKey = FlockKey, Params = FlockParams>,
{
    let layout = Layout::new(vec![
        SlotSpec { id: SlotId(4), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: LOG, live_carriers: None },
        SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: LOG, live_carriers: None },
        SlotSpec { id: SlotId(1), role: Role::UntrustedAdvice, lifetime: Lifetime::Proof, log_carriers: LOG, live_carriers: None },
    ])
    .unwrap();
    let keys = Keys::<B>::new(layout, &scratch("tok"));
    let slots = [SlotId(4), SlotId(0), SlotId(1)];
    let words: Vec<Vec<u128>> = (0..3).map(|i| carriers(LOG, 0x70C0 + i)).collect();
    let mut ch = jt::prover(b"tokens");
    let (mut comms, mut datas, mut toks) = (Vec::new(), Vec::new(), Vec::new());
    let mut pre = Vec::new();
    for (i, &s) in slots.iter().enumerate() {
        let (c, mut d) = B::commit(&keys.pk, SlotInput::new(s, Carriers::Borrowed(&words[i]))).unwrap();
        let t = if i == 0 {
            pre = B::encode(&c).unwrap();
            ch.absorb_public(&pre)
        } else {
            B::send_commitment(&keys.pk, &mut ch, &c, &mut d, Some(&Carriers::Borrowed(&words[i]))).unwrap()
        };
        comms.push(c);
        datas.push(d);
        toks.push(t);
    }
    let mut claims = Vec::new();
    for (i, &s) in slots.iter().enumerate() {
        let log = keys.pk.params.row(s).unwrap().log_carriers as usize;
        let point = ch.challenges(7 + log);
        let value = bit_mle(&words[i], &point);
        ch.send(&[value]);
        claims.push(BitClaim { slot: s, point, value });
    }
    let openings: Vec<ProverOpening<'_, B>> = claims
        .into_iter()
        .zip(&comms)
        .zip(datas)
        .zip(toks)
        .zip(&words)
        .map(|((((claim, commitment), data), absorbed), w)| ProverOpening { claim, commitment, data, carriers: Some(Carriers::Borrowed(w)), absorbed })
        .collect();
    B::open(&keys.pk, &mut ch, openings).unwrap();
    let narg = ch.narg().to_vec();
    let header = |i: usize| if i == 0 { 3 } else { 2 };
    let run = |tok: Tok| -> bool {
        catch_unwind(AssertUnwindSafe(|| -> PcsResult<()> {
            let mut ch = jt::verifier(b"tokens", &narg);
            let mut comms = vec![B::decode(&keys.vk, slots[0], &pre)?];
            let mut toks = vec![ch.absorb_public(&pre)];
            for &s in &slots[1..] {
                let (c, t) = B::receive_commitment(&keys.vk, &mut ch, s)?;
                comms.push(c);
                toks.push(t);
            }
            let mut claims = Vec::new();
            for &s in &slots {
                let log = keys.vk.params.row(s)?.log_carriers as usize;
                let point = ch.challenges(7 + log);
                let value = ch.recv(1).map_err(|_| PcsError::Decode("value"))?[0];
                claims.push(BitClaim { slot: s, point, value });
            }
            let data: Vec<Vec<u8>> = toks.iter().map(|t| t.data().to_vec()).collect();
            let flipped = |i: usize, at: usize| {
                let mut d = data[i].clone();
                d[at] ^= 1;
                d
            };
            let mut chosen: Vec<Absorbed> = toks;
            match tok {
                Tok::True => {}
                Tok::Forged => chosen = data.iter().map(|d| Absorbed::forged_for_tests(d)).collect(),
                Tok::Swap(a, b) => chosen.swap(a, b),
                Tok::FlipCap(i) => chosen[i] = Absorbed::forged_for_tests(&flipped(i, header(i))),
                Tok::FlipHeader(i) => chosen[i] = Absorbed::forged_for_tests(&flipped(i, 0)),
            }
            let openings: Vec<VerifierOpening<'_, B>> =
                claims.into_iter().zip(&comms).zip(chosen).map(|((claim, commitment), absorbed)| VerifierOpening { claim, commitment, absorbed }).collect();
            B::verify(&keys.vk, ch, openings)
        }))
        .map(|r| r.is_ok())
        .unwrap_or(false)
    };
    assert!(run(Tok::True), "the true tokens");
    assert!(run(Tok::Forged), "forged tokens carrying the true data");
    for bad in [Tok::Swap(1, 2), Tok::Swap(0, 1), Tok::FlipCap(0), Tok::FlipCap(1), Tok::FlipCap(2)] {
        assert!(!run(bad), "{bad:?} accepted");
    }
    let headers: Vec<bool> = (0..3).map(|i| run(Tok::FlipHeader(i))).collect();
    println!("tokens ({}): true/forged accepted; swaps and cap bit-flips rejected; header bit-flip accepted per slot {headers:?}", std::any::type_name::<B>());
}

/// As WHIR's splice probe (adopted from the flock review's follow-up): a second honest proof of the same words under another
/// statement opens the same committed tree at other positions, with paths valid for its cap; spliced into the first
/// proof in place of level 0's hint it is rejected; the first proof's own hint spliced back is accepted.
#[test]
fn an_honest_opening_at_other_positions_is_rejected() {
    splice_other_positions::<FlockSlim>();
    splice_other_positions::<FlockFast>();
    splice_other_positions::<FlockUd>();
}

fn level0_hint<B>(key: &FlockKey, words: &[u128], statement: &[u8]) -> (Vec<u8>, usize, usize)
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>,
{
    let row = key.params.row(TRACE).unwrap();
    let mut ch = jt::prover(statement);
    let (commitment, mut data) = B::commit(key, SlotInput::new(TRACE, Carriers::Borrowed(words))).unwrap();
    let token = B::send_commitment(key, &mut ch, &commitment, &mut data, Some(&Carriers::Borrowed(words))).unwrap();
    let point = ch.challenges(7 + row.log_carriers as usize);
    let value = bit_mle(words, &point);
    ch.send(&[value]);
    let start = ch.narg().len();
    let claim = BitClaim { slot: TRACE, point, value };
    B::open(key, &mut ch, vec![ProverOpening { claim, commitment: &commitment, data, carriers: Some(Carriers::Borrowed(words)), absorbed: token }]).unwrap();
    let narg = ch.narg().to_vec();
    let ops = schedule::opening(row, if row.f1 { 2 } else { 0 });
    let mut pos = start;
    for op in &ops {
        pos += match *op {
            Op::Message { kind: MsgKind::Cap { .. }, len } => 8 + len,
            Op::Message { len, .. } => 16 * len,
            Op::Grind { bits } if bits > 0 => leb128_len(&narg[pos..]),
            _ => 0,
        };
    }
    let shape = schedule::level_shapes(row)[0];
    (narg, pos + 8, pos + 8 + shape.hint_len())
}

fn splice_other_positions<B>()
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey, VerifierKey = FlockKey, Params = FlockParams>,
{
    let key = key_of::<B>(LOG);
    let words = carriers(LOG, 0x5A1C);
    let (one, s1, e1) = level0_hint::<B>(&key, &words, b"statement one");
    let (two, s2, e2) = level0_hint::<B>(&key, &words, b"statement two");
    assert_eq!(e1 - s1, e2 - s2);
    assert!(verify_once::<B>(&key, &one, b"statement one").is_ok());
    assert!(verify_once::<B>(&key, &two, b"statement two").is_ok());
    assert_ne!(one[s1..e1], two[s2..e2], "other positions");
    let spliced: Vec<u8> = [&one[..s1], &two[s2..e2], &one[e1..]].concat();
    assert!(verify_once::<B>(&key, &spliced, b"statement one").is_err(), "an honest level-0 opening at other positions accepted");
    let back: Vec<u8> = [&one[..s1], &one[s1..e1], &one[e1..]].concat();
    assert!(verify_once::<B>(&key, &back, b"statement one").is_ok());
    println!("splice ({}): other positions rejected, own hint accepted", std::any::type_name::<B>());
}

// ---------------------------------------------------------------------------------------------------------------
// Precommitted slots under J1's carrier contract (I1-14): the PIOP hands back every slot's carriers, the
// precommitted ones included (flock's `wants_carriers`). A precommitment opened on other carriers is refused with an
// error, never a panic.
// ---------------------------------------------------------------------------------------------------------------

/// The statement of [`prove_handing_back`] and [`verify_handed_back`].
const HAND_BACK_STATEMENT: &[u8] = b"magnetar-pcs-test/flock precommitted opening";

/// One proof through the seam: the per-proof slots committed from `words`, a PIOP that squeezes each slot's point and
/// sends the value of `words` there, and hands back `handed` as every slot's carriers (J1's contract: `words`).
fn prove_handing_back<B: Pcs>(
    keys: &Keys<B>,
    words: &[(SlotId, Vec<u128>)],
    handed: &[(SlotId, Vec<u128>)],
    pre: Vec<Precommitment<B>>,
) -> PcsResult<Vec<u8>> {
    let of = |set: &'_ [(SlotId, Vec<u128>)], id: SlotId| -> Vec<u128> { set.iter().find(|(w, _)| *w == id).map(|(_, w)| w.clone()).expect("a slot's carriers") };
    let inputs: Vec<SlotInput<'_>> =
        keys.layout.slots().iter().filter(|s| s.lifetime == Lifetime::Proof).map(|s| SlotInput::new(s.id, Carriers::Owned(of(words, s.id)))).collect();
    crate::pcs::seam::prove_slots::<B>(&keys.pk, jt::prover(HAND_BACK_STATEMENT), inputs, pre, |p, preparations| {
        for job in preparations {
            job();
        }
        let mut claims = Vec::new();
        for spec in keys.layout.slots() {
            let point = p.challenges(7 + spec.log_carriers as usize);
            let value = bit_mle(&of(handed, spec.id), &point);
            p.send(&[value]);
            claims.push(BitClaim { slot: spec.id, point, value });
        }
        let carriers = keys.layout.slots().iter().map(|s| (s.id, Carriers::Owned(of(handed, s.id)))).collect();
        Ok(crate::pcs::seam::PiopOutput { claims, carriers })
    })
    .map(|(narg, _, _)| narg)
    .map_err(|e| PcsError::Witness(e.to_string()))
}

/// The verifier of [`prove_handing_back`].
fn verify_handed_back<B: Pcs>(keys: &Keys<B>, pre: &[(SlotId, B::Commitment)], narg: &[u8]) -> bool {
    let piop = |v: &mut crate::pcs::VerifierChannel<'_>| -> crate::pcs::Result<Vec<BitClaim>> {
        let mut claims = Vec::new();
        for spec in keys.layout.slots() {
            let point = v.challenges(7 + spec.log_carriers as usize);
            let value = v.recv(1).map_err(|e| format!("{e:?}"))?[0];
            claims.push(BitClaim { slot: spec.id, point, value });
        }
        Ok(claims)
    };
    crate::pcs::seam::verify_slots::<B>(&keys.vk, jt::verifier(HAND_BACK_STATEMENT, narg), pre.to_vec(), piop).is_ok()
}

/// Every profile, a program slot and a trusted-advice slot precommitted beside the trace:
/// - they open with the carriers handed back, and verify, also with the program precommitted under another layout's
///   key (as at key generation);
/// - the trusted advice's precommitment opened on the prover data of other carriers is refused by the prover with an
///   error (the opening checks its data's cap against the commitment), not Flock's prover leaving the schedule;
/// - its precommitment with honest data but other carriers handed back fails without a panic: refused by the prover,
///   or rejected by the verifier.
#[test]
fn a_precommitted_slot_opens_and_other_carriers_are_refused_without_a_panic() {
    precommitted_opening::<FlockSlim>();
    precommitted_opening::<FlockFast>();
    precommitted_opening::<FlockUd>();
}

fn precommitted_opening<B>()
where
    B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey, VerifierKey = FlockKey, Params = FlockParams>,
{
    let name = std::any::type_name::<B>();
    let keys = Keys::<B>::new(precommitted_layout(), &scratch("pre-open"));
    let (instance, pre) = conformance::instance(&keys, 0x1114);
    let narg = prove_handing_back(&keys, &instance.words, &instance.words, pre).expect("a precommitted slot opens");
    assert!(verify_handed_back(&keys, &instance.pre, &narg), "{name}: verifies");

    let precommit = |k: &Keys<B>, id: SlotId, w: &[u128]| B::commit(&k.pk, SlotInput::new(id, Carriers::Borrowed(w))).unwrap();
    let words_of = |id: SlotId| instance.words.iter().find(|(w, _)| *w == id).unwrap().1.clone();
    let honest = || -> Vec<Precommitment<B>> {
        keys.layout
            .slots()
            .iter()
            .filter(|s| s.lifetime != Lifetime::Proof)
            .map(|s| {
                let (commitment, data) = precommit(&keys, s.id, &words_of(s.id));
                Precommitment { slot: s.id, commitment, data }
            })
            .collect()
    };

    // The program precommitted under another key (another layout with the same program slot).
    let program = keys.layout.slots()[0];
    let trace = SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: LOG + 2, live_carriers: None };
    let other = Keys::<B>::new(Layout::new(vec![program, trace]).unwrap(), &scratch("pre-open-other"));
    let (c_p, d_p) = precommit(&other, program.id, &words_of(program.id));
    assert_eq!(B::encode(&c_p).unwrap(), B::encode(&instance.pre[0].1).unwrap(), "{name}: one program commitment for both keys");
    let mut pre = honest();
    pre[0] = Precommitment { slot: program.id, commitment: c_p, data: d_p };
    let narg = prove_handing_back(&keys, &instance.words, &instance.words, pre).expect("a precommitment of another key opens");
    assert!(verify_handed_back(&keys, &instance.pre, &narg), "{name}: verifies");

    // The trusted advice opened on the prover data of other carriers: an error, not a panic caught at the schedule.
    let advice = keys.layout.slots().iter().find(|s| s.role == Role::TrustedAdvice).copied().unwrap();
    let others = carriers(advice.log_carriers, 0x0BAD);
    let mut pre = honest();
    let at = pre.iter().position(|p| p.slot == advice.id).unwrap();
    pre[at].data = precommit(&keys, advice.id, &others).1;
    let refused = prove_handing_back(&keys, &instance.words, &instance.words, pre).expect_err("another commit's data");
    let why = format!("{refused:?}");
    assert!(why.contains("not the commitment's") && !why.contains("left the schedule"), "{name}: {why}");

    // Honest data, other carriers handed back for the trusted advice: no panic, and no accepted proof.
    let handed: Vec<(SlotId, Vec<u128>)> =
        instance.words.iter().map(|(id, w)| (*id, if *id == advice.id { others.clone() } else { w.clone() })).collect();
    match prove_handing_back(&keys, &instance.words, &handed, honest()) {
        Err(e) => assert!(!format!("{e:?}").contains("left the schedule"), "{name}: {e:?}"),
        Ok(narg) => assert!(!verify_handed_back(&keys, &instance.pre, &narg), "{name}: other carriers accepted"),
    }
    println!("precommitted opening ({name}): opens, verifies, other carriers refused without a panic");
}

/// The prover's challenger records a public value Flock observes other than the held one instead of panicking, and
/// keeps absorbing the held value (the opening then returns the recorded failure as an error).
#[test]
fn the_prover_challenger_records_another_public_value() {
    use super::challenger::{ProverChallenger, PublicValues};
    use flock_core::challenger::Challenger;
    let held: Vec<flock_core::merkle::Hash> = vec![[7u8; 32]];
    let ops = [schedule::Op::Public(schedule::Public::InitialCap)];
    let run = |observed: &[u8]| {
        let mut ch = jt::prover(b"magnetar-pcs-test/challenger failure");
        let mut challenger = ProverChallenger::new(&mut ch, &ops, PublicValues { cap: &held, packed: &[] });
        challenger.observe_bytes(observed);
        let failure = challenger.failure().map(str::to_owned);
        let done = challenger.finished();
        drop(challenger);
        (failure, done, ch.challenges(2))
    };
    let (ok, done, after_ok) = run(held.as_flattened());
    assert_eq!((ok, done), (None, true));
    let (bad, done, after_bad) = run(&[8u8; 32]);
    assert!(bad.is_some_and(|w| w.contains("InitialCap")) && done);
    assert_eq!(after_bad, after_ok, "the held value is absorbed");
}

/// The keys re-derive their rows from the layout: params whose verifier ladder was edited (one query fewer at level 0)
/// keep the identity (it hashes each row's security configuration, not the ladder derived from it), and before
/// re-derivation the key took the edited ladder, so its verifier drew fewer queries than the certified row under the
/// certified row's identity. Now both keys hold the certified rows.
#[test]
fn keys_rederive_their_rows_from_the_layout() {
    let layout = crate::pcs::Layout::trace(15);
    let honest = FlockSlim::params(&layout).unwrap();
    let mut edited = honest.clone();
    edited.rows[0].1.verifier.queries[0] -= 1;
    assert_eq!(FlockSlim::identity(&edited).unwrap(), FlockSlim::identity(&honest).unwrap(), "the identity does not see the ladder");
    let env = KeyEnv { scratch: &scratch("rederive") };
    for key in [FlockSlim::verifier_key(&edited, &env).unwrap(), FlockSlim::prover_key(&edited, &env).unwrap()] {
        assert_eq!(key.params.rows[0].1.verifier.queries, honest.rows[0].1.verifier.queries);
        assert_eq!(key.identity(), FlockSlim::identity(&honest).unwrap());
    }
}

/// A precommitment's points (W-C1) come from a verifier transcript over an empty NARG string, so the verifier's `decode`
/// and opening never build a prover transcript (whose private RNG seeds itself from the OS and panics without entropy);
/// the points are exactly those of the prover transcript they were first derived on, so no commitment or proof byte
/// moves: every profile, two sizes, two roles, two caps.
#[test]
fn precommitment_points_are_the_prover_transcripts() {
    let reference = |kind: ProfileKind, role: Role, row: &SlotRow, cap: &[flock_core::merkle::Hash]| -> [Vec<crate::protocol::K>; 2] {
        let descriptor = row.descriptor().unwrap();
        let slot = crate::statement::digest_framed(
            b"magnetar/pcs/flock/precommitted-slot-v2",
            &[&[BackendId::Ligerito as u8], kind.name().as_bytes(), format!("{role:?}").as_bytes(), &row.log_carriers.to_le_bytes(), &descriptor],
        );
        let mut ch = jt::prover(PRECOMMITMENT_OOD);
        crate::pcs::channel::ProverChannelExt::absorb_public(&mut ch, &slot);
        crate::pcs::channel::ProverChannelExt::absorb_public(&mut ch, cap.as_flattened());
        let log = row.log_carriers as usize;
        let z = crate::pcs::channel::ProverChannelExt::challenge_k(&mut ch, 2 * log).unwrap();
        [z[..log].to_vec(), z[log..].to_vec()]
    };
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in [LOG, LOG + 3] {
            let row = SlotRow::new(kind, log).unwrap();
            for role in [Role::Program, Role::TrustedAdvice] {
                for byte in [0u8, 0xA5] {
                    let cap = vec![[byte; 32]; 1usize << row.cap_depth];
                    let points = precommitment_points_of(kind, role, &row, &cap).unwrap();
                    assert_eq!(points, reference(kind, role, &row, &cap), "{kind:?} 2^{log} {role:?}");
                    assert_eq!((points[0].len(), points[1].len()), (log as usize, log as usize));
                }
            }
        }
    }
}

/// A precommitment the caller hands to `verify_slots` as a typed object is checked against the slot it is opened in, as
/// `decode` checks bytes: under P-UD (no binding answers to recompute), a program commitment of the same carriers, slot id
/// and size, handed to a layout's trusted-advice slot, verified before; it is rejected now. The honest case verifies.
#[test]
fn a_typed_precommitment_of_another_role_is_rejected() {
    use crate::pcs::conformance::{Instance, Lie};
    let advice = SlotSpec { id: SlotId(3), role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: LOG, live_carriers: None };
    let program = SlotSpec { role: Role::Program, lifetime: Lifetime::Preprocessed, ..advice };
    let trace = SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: LOG, live_carriers: None };
    let keys = Keys::<FlockUd>::new(Layout::new(vec![advice, trace]).unwrap(), &scratch("typed-role"));
    let other = Keys::<FlockUd>::new(Layout::new(vec![program, trace]).unwrap(), &scratch("typed-role-other"));
    let words = carriers(LOG, 0x7E1);
    let all = vec![(advice.id, words.clone()), (trace.id, carriers(LOG, 0x7E2))];
    let run = |pk: &FlockKey| {
        let (commitment, data) = FlockUd::commit(pk, SlotInput::new(advice.id, Carriers::Borrowed(&words))).unwrap();
        let role = commitment.role;
        let instance = Instance::<FlockUd> { words: all.clone(), pre: vec![(advice.id, commitment.clone())] };
        let proved = conformance::prove(&keys, &instance, vec![Precommitment { slot: advice.id, commitment, data }], Lie::None);
        (role, proved.map(|narg| conformance::verify(&keys, &instance.pre, &narg).is_ok()))
    };
    let (role, honest) = run(&keys.pk);
    assert_eq!((role, honest.ok()), (Role::TrustedAdvice, Some(true)), "the slot's own precommitment verifies");
    let (role, forged) = run(&other.pk);
    assert_eq!(role, Role::Program);
    assert!(!forged.unwrap_or(false), "a program commitment verified as the trusted-advice slot's");
}

/// Key construction admits certified rows only (the `Pcs` contract: both keys check the pinned rows): `SlotRow::new`, which
/// `Pcs::params` builds every row with, requires the row's descriptor to hash to its line of `rows.pins`, and
/// `check_row_pin` refuses a descriptor one byte off, another profile's line and a size without a line.
#[test]
fn a_row_is_admitted_only_with_its_pin() {
    use super::params::check_row_pin;
    for kind in [ProfileKind::Slim, ProfileKind::Fast, ProfileKind::Ud] {
        for log in [LOG_MIN, 21, 22, LOG_MAX] {
            let descriptor = SlotRow::new(kind, log).unwrap().descriptor().unwrap();
            assert!(check_row_pin(kind, log, &descriptor).is_ok(), "{kind:?} 2^{log}");
            let mut moved = descriptor.clone();
            moved.push(b'\n');
            assert!(check_row_pin(kind, log, &moved).is_err(), "{kind:?} 2^{log}: a moved row");
            assert!(check_row_pin(kind, log + 1, &descriptor).is_err() || log == LOG_MAX, "{kind:?} 2^{log}: another size's line");
            let other = if kind == ProfileKind::Ud { ProfileKind::Slim } else { ProfileKind::Ud };
            assert!(check_row_pin(other, log, &descriptor).is_err(), "{kind:?} 2^{log}: another profile's line");
        }
        assert!(check_row_pin(kind, LOG_MAX + 1, b"").is_err() && check_row_pin(kind, LOG_MIN - 1, b"").is_err());
    }
}
