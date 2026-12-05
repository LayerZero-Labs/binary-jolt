//! The backend's tests: the conformance suite, the ledger checks against the live configuration, the transport's
//! schedule against the prover's draws, tampered proofs, determinism, and independent oracles (`oracles.rs`).

use super::*;
use crate::pcs::conformance::{self, Keys};
use crate::pcs::sites_json;

/// The trace's smallest certified row: 2^23 carriers (n = 22).
const LOG: u32 = 23;

fn scratch() -> std::path::PathBuf {
    std::env::temp_dir()
}

fn keys<P: WhirProfile>() -> Keys<BinaryWhir<P>> {
    Keys::new(Layout::trace(LOG), &scratch())
}

/// W-I3: anything without a certified, pinned row is refused at runtime: sizes outside 2^15..=2^32, a profile other
/// than the two, and a profile whose pin differs from Plonky3's derivation.
#[test]
fn uncertified_geometries_are_refused() {
    for log in [0, 14, 33, 40] {
        assert!(matches!(Geometry::new(log, Profile::QUARTER), Err(PcsError::NotAdmitted(_))), "2^{log}");
        assert!(BinaryWhir::<Quarter>::params(&Layout::trace(log as u32)).is_err(), "params 2^{log}");
    }
    let custom = Profile { tag: "r3-custom", log_inv_rate: 3, ..Profile::QUARTER };
    assert!(matches!(Geometry::new(LOG as usize, custom), Err(PcsError::NotAdmitted(_))));
    let drifted = Profile { pinned: &[(121, 16), (59, 16), (33, 16), (23, 16), (18, 14), (15, 11), (12, 16)], ..Profile::QUARTER };
    assert!(Geometry::new(LOG as usize, drifted).is_err());
    // The comparison itself: a certified profile whose derivation drifts (a 128-bit target, or a 15-bit PoW budget)
    // reaches it and is refused as a pin mismatch; the certified derivation passes.
    for profile in Profile::CERTIFIED {
        let drift = [
            params::BinaryWhirProfile::proven_list_decoding(128, profile.log_inv_rate, profile.fold)
                .with_first_round(profile.first_fold, profile.first_reduction)
                .with_query_grinding(profile.query_pow),
            params::BinaryWhirProfile::proven_list_decoding(params::DERIVATION_BITS, profile.log_inv_rate, profile.fold)
                .with_first_round(profile.first_fold, profile.first_reduction)
                .with_query_grinding(profile.query_pow - 1),
        ];
        for derivation in drift {
            match params::derive_from::<transport::NullChallenger>(32, profile, derivation) {
                Err(PcsError::Setup(e)) => assert!(e.contains("differ from the pin"), "{}: {e}", profile.tag),
                other => panic!("{}: a drifted derivation gave {:?}", profile.tag, other.map(|_| ())),
            }
        }
        assert!(params::derive::<transport::NullChallenger>(32, profile).is_ok());
    }
    for log in params::CERTIFIED_LOGS {
        assert!(BinaryWhir::<Sixteenth>::params(&Layout::trace(log as u32)).is_ok(), "2^{log}");
    }
}

/// Both certified sets: every site at most 2^-128 per query at every certified size, and the least margin over all
/// rows is a query phase's, by the pin: 1.155 bits at rate 1/4 (the seventh phase, reached at 2^32 carriers; 1.177
/// below 2^32) and 1.085 bits at rate 1/16 (its sixth phase, from 2^28).
#[test]
fn every_certified_row_meets_128_bits() {
    for (profile, worst) in [(Profile::QUARTER, 1.155328), (Profile::SIXTEENTH, 1.084939)] {
        let mut least = f64::INFINITY;
        for log in params::CERTIFIED_LOGS {
            let g = Geometry::new(log, profile).unwrap();
            let s = sites::sites(&g).unwrap();
            let row = s.iter().map(Site::margin_bits).fold(f64::INFINITY, f64::min);
            assert!(row >= 1.0, "{} 2^{log}: least margin {row}", profile.tag);
            least = least.min(row);
        }
        assert!((least - worst).abs() < 1e-5, "{}: least margin {least}, not {worst}", profile.tag);
    }
}

/// An honest proof at `LOG` with the NARG regions its transcript elements landed in, and the verifier's tape.
/// An honest proof: the precommitments, the NARG string, where each transcript element landed, and the verifier's tape.
type Honest = (Vec<(SlotId, WhirCommitment)>, Vec<u8>, Vec<transport::regions::Region>, transport::Tape);

fn honest_with_regions<P: WhirProfile>(k: &Keys<BinaryWhir<P>>, seed: u64) -> Honest {
    let (instance, pre) = conformance::instance(k, seed);
    transport::regions::start();
    let narg = conformance::prove(k, &instance, pre, conformance::Lie::None);
    let regions = transport::regions::take();
    let narg = narg.expect("an honest proof");
    verdict::take();
    conformance::verify(k, &instance.pre, &narg).expect("the honest proof verifies");
    let (v, mut tapes) = verdict::take();
    assert_eq!((v, tapes.len()), (Some(verdict::Verdict::Accepted), 1));
    (instance.pre, narg, regions, tapes.remove(0))
}

/// The byte ranges of each query phase's parts in a hint: rows, the sibling count, the siblings.
fn hint_parts(g: &Geometry, hint: &[u8]) -> Vec<(std::ops::Range<usize>, usize, std::ops::Range<usize>)> {
    let mut at = 0;
    let mut out = Vec::new();
    for shape in codec::phase_shapes(g) {
        let rows = at..at + shape.rows * shape.width * if shape.base { 8 } else { 32 };
        let count = rows.end;
        let n = u32::from_le_bytes(hint[count..count + 4].try_into().unwrap()) as usize;
        let siblings = count + 4..count + 4 + 32 * n;
        at = siblings.end;
        out.push((rows, count, siblings));
    }
    assert_eq!(at, hint.len(), "the hint is the phases' rows and paths, nothing else");
    out
}

/// The hint (WHIR review W-C2, T1's second half on J1's channel, with the compact codec): it holds the Merkle decommitments
/// alone, at fixed width, and nothing absorbed (the verifier rebuilds every absorbed field from its own tape, so a
/// copy cannot be sent at all). Every change to it, spliced into the honest NARG string, leaves the absorb stream (the
/// tape) as it was and is rejected:
/// - a byte of the first or last opened row, or of a sibling digest, by Plonky3's Merkle check (`Library`);
/// - a sibling missing or added (with the count), by the Merkle check (exact sibling count);
/// - a sibling count beyond unpruned paths, a truncated hint or a trailing byte, by the decoder, before Plonky3 runs.
#[test]
fn every_hint_field_is_checked() {
    use verdict::Verdict;
    fn check<P: WhirProfile>() {
        let k = keys::<P>();
        let g = Geometry::new(LOG as usize, P::PROFILE).unwrap();
        let (pre, narg, regions, honest_tape) = honest_with_regions(&k, 0x41E);
        let &(_, hs, he) = regions.iter().find(|r| r.0 == "hint").unwrap();
        let hint = narg[hs + 8..he].to_vec();
        let parts = hint_parts(&g, &hint);
        assert!(reconstruct(&g, &honest_tape, &hint).is_ok());
        let splice = |h: &[u8]| {
            let mut out = narg[..hs].to_vec();
            out.extend_from_slice(&(h.len() as u64).to_le_bytes());
            out.extend_from_slice(h);
            out.extend_from_slice(&narg[he..]);
            out
        };
        assert!(splice(&hint) == narg);

        let mut cases: Vec<(String, Option<Verdict>, Vec<u8>)> = Vec::new();
        for (p, (rows, count, siblings)) in parts.iter().enumerate() {
            let flip = |at: usize| {
                let mut h = hint.clone();
                h[at] ^= 0x01;
                h
            };
            cases.push((format!("phase {p}: the first row"), Some(Verdict::Library), flip(rows.start)));
            cases.push((format!("phase {p}: the last row"), Some(Verdict::Library), flip(rows.end - 1)));
            assert!(!siblings.is_empty(), "phase {p} has siblings");
            cases.push((format!("phase {p}: a sibling"), Some(Verdict::Library), flip(siblings.start + 5)));
            let n = (siblings.len() / 32) as u32;
            let with_count = |n: u32, body: &[u8]| {
                let mut h = hint[..*count].to_vec();
                h.extend_from_slice(&n.to_le_bytes());
                h.extend_from_slice(body);
                h.extend_from_slice(&hint[siblings.end..]);
                h
            };
            cases.push((format!("phase {p}: a sibling missing"), Some(Verdict::Library), with_count(n - 1, &hint[siblings.start..siblings.end - 32])));
            let mut extra = hint[siblings.clone()].to_vec();
            extra.extend_from_slice(&[7u8; 32]);
            cases.push((format!("phase {p}: a sibling added"), Some(Verdict::Library), with_count(n + 1, &extra)));
            cases.push((format!("phase {p}: a count beyond unpruned paths"), None, with_count(u32::MAX, &hint[siblings.clone()])));
        }
        cases.push(("a truncated hint".into(), None, hint[..hint.len() - 1].to_vec()));
        let mut longer = hint.clone();
        longer.push(0);
        cases.push(("a trailing byte".into(), None, longer));

        for (name, want, h) in &cases {
            verdict::take();
            assert!(conformance::verify(&k, &pre, &splice(h)).is_err(), "{}: {name}: accepted", P::PROFILE.tag);
            let (v, tapes) = verdict::take();
            let what = format!("{}: {name}: {v:?}", P::PROFILE.tag);
            assert_eq!(tapes.len(), 1, "{what}: the absorb stream is read");
            assert_eq!(tapes[0].events, honest_tape.events, "{what}: the absorb stream moved");
            assert_eq!(v, *want, "{what}");
        }
    }
    check::<Quarter>();
    check::<Sixteenth>();
}

fn slot(id: u8, role: Role, lifetime: Lifetime) -> SlotSpec {
    SlotSpec { id: SlotId(id), role, lifetime, log_carriers: LOG, live_carriers: None }
}

/// W-I1: the deferred closing weight fails closed. A refused point is an error of the vendored
/// `verify_weighted_deferred` (the local patch), never a zero weight, and `weight_at` refuses a point of another
/// length. The propagation is checked here on the source and the patch (no proof reaches a refused point: the
/// verifier fixes the point's length); `every_hint_field_is_checked` mutates the hint's rows, siblings, counts and
/// framing, not the sumcheck rounds.
#[test]
fn w_i1_the_closing_weight_fails_closed() {
    let src = include_str!("../../../../../../../third-party/plonky3-0d803737/binary-pcs/src/whir/boolean.rs");
    assert!(!src.contains("weight_at(point).unwrap_or(EF::ZERO)"));
    assert!(src.contains("return Err(BooleanWhirError::Reduction(error));"));
    let diff = include_str!("../../../../../../../third-party/plonky3-0d803737/local.diff");
    assert!(diff.contains("+            return Err(BooleanWhirError::Reduction(error));"), "the patch is in local.diff");
    oracles::closing_weight_refuses_a_point_of_another_length();
}

/// The deferred ring switch's suffix banks, as the prover computes them (`p3-sumcheck`'s bank pass, the bit-block path
/// where the target has GFNI, AVX-512BW and VBMI), are the dense sums: the opening's transcript is the one with the banks
/// held, at sizes from below one group of rows to several outer blocks of the factored table.
#[test]
fn the_deferred_suffix_banks_are_the_dense_sums() {
    oracles::computed_suffix_banks_are_the_dense_sums();
}

/// Robustness: an observe-run message is refused above `MAX_RUN_ITEMS` items, before it is expanded into the tape (a
/// malformed opening could otherwise make the verifier hold many copies of a message of any length), and every message
/// of an honest opening stays far below the cap, at this size and, by the claims' setup growing 8 words per carrier
/// bit, at 2^32 carriers.
#[test]
fn oversized_observe_runs_are_refused() {
    use transport::{decode_items, Event, MAX_RUN_ITEMS};
    let words = |n: usize| (0..n as u64).flat_map(|i| [&[1u8][..], &i.to_le_bytes()[..]].concat()).collect::<Vec<u8>>();
    let roots = |n: usize| (0..n).flat_map(|_| [&[2u8][..], &[7u8; 32][..]].concat()).collect::<Vec<u8>>();
    assert_eq!(decode_items(&words(MAX_RUN_ITEMS)).unwrap().len(), MAX_RUN_ITEMS);
    assert!(decode_items(&words(MAX_RUN_ITEMS + 1)).is_err());
    assert_eq!(decode_items(&roots(MAX_RUN_ITEMS)).unwrap().len(), MAX_RUN_ITEMS);
    assert!(decode_items(&[roots(MAX_RUN_ITEMS), words(1)].concat()).is_err());
    assert!(decode_items(&words(4 * MAX_RUN_ITEMS)).is_err());

    let k = keys::<Quarter>();
    let (_, _, _, tape) = honest_with_regions(&k, 11);
    let mut largest = 0;
    let mut run = 0;
    for event in &tape.events {
        run = if matches!(event, Event::Observe(_)) { run + 1 } else { 0 };
        largest = largest.max(run);
    }
    assert!(largest > 2 * 256, "the ring switch's message holds both tensors: {largest}");
    assert!(16 * (largest + 8 * (32 - LOG as usize)) < MAX_RUN_ITEMS, "the largest honest message: {largest} items");
}

/// W-C1 at the verifier: a precommitment's OOD sample is the one its encoding fixes (the point derived from the root,
/// the answer in the absorbed bytes), whatever commitment object the caller hands the verifier. An object with another
/// point under the same root and answer (an all-zero advice slot answers 0 at every point, so the absorbed bytes are
/// the same), opened honestly at that point by the prover, is refused.
#[test]
fn a_precommitment_object_with_another_ood_point_is_refused() {
    let advice = SlotSpec { log_carriers: 15, ..slot(1, Role::TrustedAdvice, Lifetime::Trusted) };
    let layout = Layout::new(vec![advice, slot(0, Role::Trace, Lifetime::Proof)]).unwrap();
    let k: Keys<BinaryWhir<Quarter>> = Keys::new(layout, &scratch());
    let zero = vec![0u128; 1 << advice.log_carriers];
    let (c, data) = BinaryWhir::<Quarter>::commit(&k.pk, SlotInput::new(advice.id, Carriers::Borrowed(&zero))).unwrap();
    let words = vec![(advice.id, zero.clone()), (SlotId(0), conformance::carriers(LOG, 0xB2))];
    let honest = conformance::prove(&k, &conformance::Instance { words: words.clone(), pre: vec![(advice.id, c.clone())] }, vec![crate::pcs::Precommitment { slot: advice.id, commitment: c.clone(), data }], conformance::Lie::None).unwrap();
    assert!(conformance::verify(&k, &[(advice.id, c.clone())], &honest).is_ok());

    let (mut moved, mut data) = BinaryWhir::<Quarter>::commit(&k.pk, SlotInput::new(advice.id, Carriers::Borrowed(&zero))).unwrap();
    let z: Vec<EF> = moved.ood.as_ref().unwrap().z.iter().map(|&x| x + EF::ONE).collect();
    moved.ood.as_mut().unwrap().z = z.clone();
    data.ood.as_mut().unwrap().z = z;
    assert_eq!(BinaryWhir::<Quarter>::encode(&moved).unwrap(), BinaryWhir::<Quarter>::encode(&c).unwrap(), "the same absorbed bytes");
    // The prover refuses such an object before its transcript (`check_precommitment`); a prover without that check
    // opens the point it is given, and the verifier refuses what it writes.
    let instance = conformance::Instance { words, pre: vec![(advice.id, moved.clone())] };
    let pre = || vec![crate::pcs::Precommitment { slot: advice.id, commitment: moved.clone(), data: data.clone() }];
    assert!(conformance::prove(&k, &instance, pre(), conformance::Lie::None).is_err(), "the prover refuses an OOD point that is not the root's");
    lie::set(lie::Lie::UncheckedPrecommitment);
    let narg = conformance::prove(&k, &instance, pre(), conformance::Lie::None);
    lie::set(lie::Lie::None);
    let narg = narg.expect("a prover without the check opens the point it is given");
    // The verifier reads a precommitment from the absorbed bytes, so the rejection above comes from the replay at the
    // root's point. The W-C1 comparison itself, on the object as handed over with its encoding's token, refuses it by
    // name before any tape is read.
    let spec = k.vk.slot(advice.id).unwrap();
    let mut ch = crate::protocol::jt::verifier(b"W-C1", &[]);
    let absorbed = crate::pcs::channel::VerifierChannelExt::absorb_public(&mut ch, &BinaryWhir::<Quarter>::encode(&moved).unwrap());
    let claim = crate::pcs::BitClaim { slot: advice.id, point: vec![crate::protocol::K::from_raw(0); spec.geometry.bits_log()], value: crate::protocol::K::from_raw(0) };
    let opening: crate::pcs::VerifierOpening<'_, BinaryWhir<Quarter>> = crate::pcs::VerifierOpening { claim, commitment: &moved, absorbed };
    assert!(
        matches!(verify_slot(spec, &mut ch, opening), Err(PcsError::Reject("a precommitment's OOD sample is not the one its encoding fixes"))),
        "W-C1: the moved OOD point, refused by the comparison"
    );
    assert!(conformance::verify(&k, &[(advice.id, moved)], &narg).is_err(), "an OOD point that is not the root's");
}

/// A key runs only under the parameter set it was made for: `BinaryWhir<Quarter>` and `BinaryWhir<Sixteenth>` share the
/// key type, and a rate-1/4 key handed to the rate-1/16 type is refused (verify, commit) instead of running rate 1/4.
#[test]
fn a_key_of_another_profile_is_refused() {
    let quarter = keys::<Quarter>();
    let (instance, pre) = conformance::instance(&quarter, 5);
    let narg = conformance::prove(&quarter, &instance, pre, conformance::Lie::None).unwrap();
    assert!(conformance::verify(&quarter, &instance.pre, &narg).is_ok());
    let crossed: Keys<BinaryWhir<Sixteenth>> = Keys { layout: quarter.layout.clone(), pk: quarter.pk.clone(), vk: quarter.vk.clone() };
    assert!(conformance::verify(&crossed, &instance.pre, &narg).is_err(), "a rate-1/4 key under the rate-1/16 type");
    let words = &instance.words[0].1;
    assert!(BinaryWhir::<Sixteenth>::commit(&quarter.pk, SlotInput::new(SlotId(0), Carriers::Borrowed(words))).is_err());
}

/// Every role a layout admits has its own code (J10.3's `role_code`, which the layout digest binds, and the byte a
/// precommitment's encoding and OOD domain carry): a precompile index of more than seven bits, whose code `0x80 | i`
/// would be precompile i - 128's, is refused by the layout.
#[test]
fn every_admitted_role_has_its_own_code() {
    let spec = |role| SlotSpec { role, ..slot(1, Role::Trace, Lifetime::Proof) };
    let mut roles = vec![Role::Trace, Role::UntrustedAdvice, Role::TrustedAdvice, Role::Program];
    roles.extend((0..0x80).map(Role::Precompile));
    let codes = roles.into_iter().map(role_code);
    assert!(codes.eq((0..4).chain(0x80..=0xff)));
    assert!(Layout::new(vec![spec(Role::Precompile(0x7f))]).is_ok());
    for index in [0x80, 0x81, 0xff] {
        assert!(Layout::new(vec![spec(Role::Precompile(index))]).is_err(), "precompile {index}");
    }
}

/// Key construction checks the whole derived schedule and its sites, not only the pinned query phases: a derivation
/// that kept the phases but folded differently (the last fold 3 instead of 4, one more variable in the clear, at
/// 2^26), moved a round's rate, or priced a site above 2^-128 is refused by the check every
/// `Geometry::new` ends with. Every certified row passes it.
#[test]
fn key_construction_checks_the_whole_schedule() {
    for profile in Profile::CERTIFIED {
        for log in params::CERTIFIED_LOGS {
            assert!(Geometry::new(log, profile).is_ok(), "{} 2^{log}", profile.tag);
        }
    }
    let g = Geometry::new(26, Profile::QUARTER).unwrap();
    assert!(g.clone().admitted().is_ok());
    let mut refolded = g.clone();
    *refolded.folds.last_mut().unwrap() -= 1;
    refolded.final_vars += 1;
    assert!(refolded.admitted().is_err(), "a last fold of 3");
    let mut rerated = g.clone();
    rerated.rounds[1].log_inv_rate += 1;
    assert!(rerated.admitted().is_err(), "a round at another rate");
    let mut fewer = g.clone();
    fewer.rounds[0].queries -= 2;
    assert!(fewer.admitted().is_err(), "a query phase below 2^-128");
    let mut lost = g;
    lost.final_vars -= 1;
    assert!(lost.admitted().is_err(), "a variable lost between the folds and the final polynomial");
}

/// The ledger and the identity are the keys': `Pcs::sites` and `Pcs::identity` derive the geometries from the layout,
/// as the key constructors do, so a parameter object whose public `slots` no longer match its `layout` cannot report
/// another row's sites or identity than the key it builds.
#[test]
fn sites_and_identity_follow_the_layout() {
    let env = KeyEnv { scratch: &scratch() };
    let large = BinaryWhir::<Quarter>::params(&Layout::trace(32)).unwrap();
    let mut stale = BinaryWhir::<Quarter>::params(&Layout::trace(15)).unwrap();
    stale.layout = large.layout.clone();
    let count = |p: &WhirParams| BinaryWhir::<Quarter>::sites(p, &env).unwrap().len();
    assert_eq!(count(&stale), count(&large), "the sites of the 2^32 row the key would use");
    assert_eq!(BinaryWhir::<Quarter>::identity(&stale).unwrap(), BinaryWhir::<Quarter>::identity(&large).unwrap());
    assert_eq!(BinaryWhir::<Quarter>::verifier_key(&stale, &env).unwrap().identity(), BinaryWhir::<Quarter>::identity(&stale).unwrap());
}

/// The Johnson list size is priced only where its formula is defined: the constant code (dimension 1, ρ₋ = 0) is
/// refused instead of read as an infinite list cast to `u64::MAX`; the round-0 code at rate 1/4 has ℓ₀ = 39.
#[test]
fn the_list_formula_refuses_the_constant_code() {
    assert!(sites::code(2, 0).is_err());
    assert_eq!(sites::code(18, 16).unwrap().list, 39);
}

/// W3: releasing the codeword and the words between the commit-time exchange and the opening changes no byte: the
/// streamed commit gives the kept commit's root and the lazily re-encoded rows the kept rows. The same instances prove
/// to the same NARG strings kept, released and at `auto`, on the trace layout and on one with a precommitted
/// slot.
#[test]
fn w3_releasing_the_codeword_changes_no_byte() {
    const SMALL: u32 = 16;
    let advice = slot(1, Role::TrustedAdvice, Lifetime::Trusted);
    let trace = SlotSpec { log_carriers: SMALL, ..slot(0, Role::Trace, Lifetime::Proof) };
    for layout in [Layout::trace(SMALL), Layout::new(vec![SlotSpec { log_carriers: SMALL, ..advice }, trace]).unwrap()] {
        let mut k: Keys<BinaryWhir<Quarter>> = Keys::new(layout, &scratch());
        let mut prove = |residency: Residency| {
            k.pk.residency = residency;
            let (instance, pre) = conformance::instance(&k, 0x3E);
            assert!(pre.iter().all(|p| p.data.released == (residency == Residency::Release)), "{residency:?}: precommitments");
            let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).expect("an honest proof");
            assert!(conformance::verify(&k, &instance.pre, &narg).is_ok());
            narg
        };
        let kept = prove(Residency::Keep);
        assert!(kept == prove(Residency::Release), "the released run's NARG string");
        assert!(kept == prove(Residency::Auto), "the auto run's NARG string");
    }
}

/// W3: the default keeps every slot. [`Residency::Auto`] releases a per-proof slot exactly when its words and codeword
/// take at least a quarter of the physical memory: on a 64 GiB machine the 2^28-carrier trace slot (21.5 GB), not the
/// 2^27 one (10.7 GB); an unknown memory keeps, and so does a precommitment (it may be issued to many proofs). `keep`
/// and `release` force either.
#[test]
fn w3_auto_releases_large_slots_only() {
    use super::residency::resident_bytes;
    assert_eq!(keys::<Quarter>().pk.residency, Residency::Keep);
    assert_eq!(Residency::default(), Residency::Keep);
    let bytes = |log: usize| resident_bytes(&Geometry::new(log, Profile::QUARTER).unwrap());
    assert_eq!((bytes(27), bytes(28)), (5 << 31, 5 << 32), "words and rate-1/4 codeword, 8 bytes a word");
    let gib64 = Some(64u64 << 30);
    assert!(Residency::large(bytes(28), gib64) && !Residency::large(bytes(27), gib64) && !Residency::large(bytes(28), None));
    assert!(!Residency::large(bytes(28), Some(128 << 30)), "a larger machine keeps it");
    let small = SlotGeometry { spec: slot(0, Role::Trace, Lifetime::Proof), geometry: Geometry::new(LOG as usize, Profile::QUARTER).unwrap() };
    assert!(!Residency::Keep.releases(&small) && Residency::Release.releases(&small) && !Residency::Auto.releases(&small));
    let pre = SlotGeometry { spec: slot(1, Role::TrustedAdvice, Lifetime::Trusted), geometry: Geometry::new(32, Profile::QUARTER).unwrap() };
    assert!(!Residency::Auto.releases(&pre) && Residency::Release.releases(&pre), "a precommitment, however large");
    let parsed = ["keep", "release", "auto"].map(|s| s.parse::<Residency>().unwrap());
    assert_eq!(parsed, [Residency::Keep, Residency::Release, Residency::Auto]);
    assert!("kept".parse::<Residency>().is_err());
}

/// W3: a released slot re-creates its words and its codeword's opened rows at the opening only from its own carriers:
/// other carriers fail the check of the rows against the committed root (the prover refuses), its own carriers open.
#[test]
fn w3_restore_needs_the_committed_carriers() {
    const SMALL: u32 = 16;
    let mut k: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::trace(SMALL), &scratch());
    k.pk.residency = Residency::Release;
    let words = conformance::carriers(SMALL, 0x51);
    let mut other = words.clone();
    other[12345] ^= 1;
    let open = |carriers: &[u128]| {
        let (commitment, mut data) = BinaryWhir::<Quarter>::commit(&k.pk, SlotInput::new(crate::pcs::TRACE, Carriers::Borrowed(&words))).unwrap();
        let leaves = std::sync::Arc::get_mut(&mut data.data.merkle_data).unwrap().take_leaves();
        assert!(data.released && leaves.is_empty(), "the streamed commit keeps no codeword");
        let mut ch = crate::protocol::jt::prover(b"w3 restore");
        let absorbed = BinaryWhir::<Quarter>::send_commitment(&k.pk, &mut ch, &commitment, &mut data, None).unwrap();
        assert!(data.released && BinaryWhir::<Quarter>::wants_carriers(&data));
        let point = crate::protocol::ProverTr::challenges(&mut ch, 7 + SMALL as usize);
        let value = conformance::bit_mle(&words, &point);
        let claim = crate::pcs::BitClaim { slot: crate::pcs::TRACE, point, value };
        let opening = ProverOpening { claim, commitment: &commitment, data, carriers: Some(Carriers::Borrowed(carriers)), absorbed };
        BinaryWhir::<Quarter>::open(&k.pk, &mut ch, vec![opening])
    };
    let refused = open(&other).expect_err("other carriers");
    assert!(format!("{refused:?}").contains("codeword rows are not the committed ones"), "{refused:?}");
    open(&words).expect("the committed carriers");
}

/// Timing probe (ignored; run with MAGNETAR_TIMING=1 and `--ignored --nocapture`): one trace slot of
/// 2^WHIR_PROBE_LOG carriers (default 23) proved kept and released, the phase lines printed by the spans.
#[test]
#[ignore]
fn whir_phase_probe() {
    let log: u32 = std::env::var("WHIR_PROBE_LOG").ok().and_then(|s| s.parse().ok()).unwrap_or(LOG);
    let mut k: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::trace(log), &scratch());
    let (instance, _) = conformance::instance(&k, 0x3E);
    let modes: Vec<Residency> = std::env::var("WHIR_PROBE_MODES").unwrap_or("keep,release".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let mut nargs = Vec::new();
    for mode in modes {
        k.pk.residency = mode;
        let t = std::time::Instant::now();
        let narg = conformance::prove(&k, &instance, Vec::new(), conformance::Lie::None).expect("an honest proof");
        eprintln!("probe log={log} mode={mode:?} prove={:.3}s narg={}", t.elapsed().as_secs_f64(), narg.len());
        nargs.push(narg);
    }
    assert!(nargs.windows(2).all(|w| w[0] == w[1]), "every mode's NARG string");
}

mod per_role;
