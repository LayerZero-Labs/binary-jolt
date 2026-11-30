//! The backend's tests: J1's conformance suite, the ledger checks against the live configuration, the transport's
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

#[test]
fn conformance_quarter() {
    let k = keys::<Quarter>();
    conformance::encodings(&k);
    conformance::invariance(&k);
    conformance::commitments_are_absorbed(&k);
    conformance::openings(&k);
}

#[test]
fn conformance_sixteenth() {
    let k = keys::<Sixteenth>();
    conformance::encodings(&k);
    conformance::commitments_are_absorbed(&k);
    conformance::openings(&k);
}

/// The implementation ledger (`impl_sites_ae1f1c054.json`), rate 1/4, n = 22..30: the sites
/// computed from the live configuration are its rows, in order (role, grind bits, rate within 1e-9), except that the
/// folds are priced by BCGM26's line-MCA count (WHIR review W-P2; checked against the WHIR review's table below), not DKT26's.
#[test]
fn quarter_sites_equal_the_implementation_ledger() {
    let ledger: serde_json::Value = serde_json::from_str(include_str!("../../../../../../docs/security/artifacts/binary-whir/impl_sites_ae1f1c054.json")).unwrap();
    for n in 22..=30usize {
        let g = Geometry::new(n + 1, Profile::QUARTER).unwrap();
        let row = &ledger["per_n"][n.to_string()];
        assert_eq!(row["packed_variables"].as_u64().unwrap() as usize, g.words_log);
        let sched: Vec<usize> = row["schedule"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        assert_eq!(sched, g.folds, "n = {n}: folds");
        let rates: Vec<usize> = row["rates_log_inv"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        assert_eq!(rates, g.rates(), "n = {n}: rates");
        let mine = sites::sites(&g).unwrap();
        let theirs = row["sites"].as_array().unwrap();
        assert_eq!(mine.len(), theirs.len(), "n = {n}: site count");
        for (a, b) in mine.iter().zip(theirs) {
            let role = b["role"].as_str().unwrap();
            if role.starts_with("fold ") {
                let step = role.split(' ').nth(1).unwrap();
                assert!(a.role.starts_with(&format!("fold {step} (BCGM26")), "n = {n}: {} against {role}", a.role);
                assert!(a.rate_log2() > b["rate_log2"].as_f64().unwrap(), "n = {n}: BCGM26's count is the larger");
                continue;
            }
            assert_eq!(a.role, role, "n = {n}");
            assert_eq!(a.grind_bits as u64, b["grind_bits"].as_u64().unwrap(), "n = {n}: {}", a.role);
            let rate = b["rate_log2"].as_f64().unwrap();
            assert!((a.rate_log2() - rate).abs() < 1e-9, "n = {n}: {} rate {} against {}", a.role, a.rate_log2(), rate);
        }
        let json = sites_json(&mine);
        assert_eq!(json["meets_target"], true);
        assert!((json["min_margin_bits"].as_f64().unwrap() - row["summary"]["min_margin_bits"].as_f64().unwrap()).abs() < 1e-9);
    }
}

/// The WHIR review's independent site tables (`whir_sites_dr.py` with `--mca bcgm26 --mca-m 20`; rate 1/4
/// with `--pins`, rate 1/16 derived; `dr_w_sites_b2ebe6c2a_r{2,4}_bcgm26_m20.json`), μ = 16..33, i.e. every certified
/// row of both sets: the live geometry (folds, final variables, rates, query phases) is theirs, and every fold and
/// query site has their rate to the table's four decimals (W-P1, W-P2, W-P3). Their other sites use Lemma 2.2's sharper
/// list bound and one site for r″ and λ, so those are compared with the implementation ledger above.
#[test]
fn sites_equal_the_deep_review_tables() {
    let tables = [
        (Profile::QUARTER, include_str!("../../../../../../docs/security/artifacts/binary-whir/dr_w_sites_b2ebe6c2a_r2_bcgm26_m20.json")),
        (Profile::SIXTEENTH, include_str!("../../../../../../docs/security/artifacts/binary-whir/dr_w_sites_b2ebe6c2a_r4_bcgm26_m20.json")),
    ];
    for (profile, text) in tables {
        let table: serde_json::Value = serde_json::from_str(text).unwrap();
        for log in params::CERTIFIED_LOGS {
            let g = Geometry::new(log, profile).unwrap();
            let row = &table[(log + 1).to_string()];
            let at = |what: &str| format!("{} 2^{log}: {what}", profile.tag);
            let nums = |key: &str| -> Vec<usize> { row[key].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect() };
            assert_eq!(nums("schedule"), g.folds, "{}", at("folds"));
            assert_eq!(row["final_variables"].as_u64().unwrap() as usize, g.final_vars, "{}", at("final variables"));
            assert_eq!(nums("rates_log_inv"), g.rates(), "{}", at("rates"));
            let queries: Vec<(usize, usize)> = row["queries"].as_array().unwrap().iter().map(|q| (q[0].as_u64().unwrap() as usize, q[1].as_u64().unwrap() as usize)).collect();
            let live: Vec<(usize, usize)> = g.rounds.iter().map(|r| (r.queries, r.pow_bits)).chain([(g.final_queries, g.final_pow)]).collect();
            assert_eq!(queries, live, "{}", at("query phases"));

            let mine = sites::sites(&g).unwrap();
            let theirs = row["sites"].as_array().unwrap();
            let pick_theirs = |prefix: &str| -> Vec<(u32, f64)> {
                theirs.iter().filter(|s| s["role"].as_str().unwrap().starts_with(prefix)).map(|s| (s["grind_bits"].as_u64().unwrap() as u32, s["rate_log2"].as_f64().unwrap())).collect()
            };
            let pick_mine = |is: &dyn Fn(&str) -> bool| -> Vec<(u32, f64)> { mine.iter().filter(|s| is(&s.role)).map(|s| (s.grind_bits, s.rate_log2())).collect() };
            for (kind, a, b) in [
                ("folds", pick_mine(&|r| r.starts_with("fold ")), pick_theirs("fold ")),
                ("query phases", pick_mine(&|r| r.contains("query phase")), pick_theirs("query ")),
            ] {
                assert_eq!(a.len(), b.len(), "{}", at(kind));
                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                    assert_eq!(x.0, y.0, "{}: {i}: grinding", at(kind));
                    assert!((x.1 - y.1).abs() < 6e-5, "{}: {i}: rate {} against {}", at(kind), x.1, y.1);
                }
            }
            let least = mine.iter().map(Site::margin_bits).fold(f64::INFINITY, f64::min);
            assert!((least - row["summary"]["min_margin_bits"].as_f64().unwrap()).abs() < 1e-3, "{}", at("least margin"));
        }
    }
}

/// The site export (`docs/security/artifacts/binary-whir/j7w_sites_{tag}.json`: J1's `sites_json` per certified row,
/// 2^15..2^32, both sets) is what the live configuration computes now. `J7W_WRITE_SITES=1` rewrites it.
#[test]
fn the_site_export_is_the_live_configuration() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/security/artifacts/binary-whir");
    for profile in Profile::CERTIFIED {
        let mut rows = serde_json::Map::new();
        for log in params::CERTIFIED_LOGS {
            let g = Geometry::new(log, profile).unwrap();
            let mut row = sites_json(&sites::sites(&g).unwrap());
            row["carriers_log2"] = log.into();
            row["packed_variables"] = g.words_log.into();
            row["schedule"] = g.schedule.clone().into();
            row["pinned"] = format!("{:?}", profile.pinned).into();
            rows.insert(format!("log{log}"), row);
        }
        let export = serde_json::json!({
            "backend": "binary WHIR (J7w), crates/binary-jolt/src/pcs/hash/whir",
            "profile": profile.tag,
            "convention": "rows by carrier count 2^log (J1's admits_n(n) needs log = n + 1 and n + 2); FS >= 128 bits per site with grinding counted; derived at 129, certified at 128",
            "rows": rows,
        });
        let text = serde_json::to_string_pretty(&export).unwrap() + "\n";
        let path = root.join(format!("j7w_sites_{}.json", profile.tag));
        if std::env::var("J7W_WRITE_SITES").as_deref() == Ok("1") {
            std::fs::write(&path, &text).unwrap();
        }
        let committed = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e} (J7W_WRITE_SITES=1 writes it)", path.display()));
        assert!(committed == text, "{} differs from the live configuration", path.display());
    }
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

/// The draws of an honest opening are the schedule's, group by group (the prover also refuses to emit a proof whose
/// draws differ).
#[test]
fn the_transport_schedule_is_the_provers() {
    fn check<P: WhirProfile>() {
        let k: Keys<BinaryWhir<P>> = Keys::new(Layout::trace(LOG), &scratch());
        let (instance, pre) = conformance::instance(&k, 7);
        if let Err(e) = conformance::prove(&k, &instance, pre, conformance::Lie::None) {
            let g = Geometry::new(LOG as usize, P::PROFILE).unwrap();
            let want: Vec<String> = transport::schedule(&g).iter().map(|g| transport::describe(g)).collect();
            panic!("{}: {e}\nschedule: {}", P::PROFILE.tag, want.join(" | "));
        }
    }
    check::<Quarter>();
    check::<Sixteenth>();
}

/// An honest proof at `LOG` with the NARG regions its transcript elements landed in, and the verifier's tape.
fn honest_with_regions<P: WhirProfile>(k: &Keys<BinaryWhir<P>>, seed: u64) -> (Vec<(SlotId, WhirCommitment)>, Vec<u8>, Vec<(&'static str, usize, usize)>, transport::Tape) {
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

/// The draws of a tape, group by group (`schedule`'s groups; a proof of work has no value and is skipped). A tape cut
/// short gives fewer groups, the last one possibly partial.
fn draws_by_group(tape: &transport::Tape, schedule: &[Vec<transport::Draw>]) -> Vec<Vec<transport::Event>> {
    let mut draws = tape.events.iter().filter(|e| !matches!(e, transport::Event::Observe(_))).peekable();
    let mut out = Vec::new();
    for group in schedule {
        if draws.peek().is_none() {
            break;
        }
        out.push(group.iter().filter_map(|_| draws.next().copied()).filter(|e| !matches!(e, transport::Event::Pow(_))).collect());
    }
    out
}

/// Tampered transcripts (WHIR review W-C2, T1's first half on J1's channel): one byte of every element the prover writes
/// (the commitment message, the OOD answer, every observe-run message of the opening, every PoW nonce, the hint), each
/// flipped on its own, is rejected; a message is hit in its length prefix and its first, middle and last byte, a nonce
/// in every byte. And every message is absorbed before the next draw: with the last byte of the k-th opening message
/// changed (an item's value: the items still parse), the verifier's draws of groups < k are the honest ones and those
/// of group k differ, or, when group k starts with a proof of work, that check fails (it squeezes after the message).
#[test]
fn every_transcript_element_is_bound() {
    fn check<P: WhirProfile>() {
        let k = keys::<P>();
        let (pre, narg, regions, honest_tape) = honest_with_regions(&k, 0x7A4);
        let count = |kind: &str| regions.iter().filter(|r| r.0 == kind).count();
        let g = Geometry::new(LOG as usize, P::PROFILE).unwrap();
        let schedule = transport::schedule(&g);
        let honest = draws_by_group(&honest_tape, &schedule);
        assert_eq!((count("commitment"), count("ood-answer"), count("hint")), (1, 1, 1));
        assert_eq!(count("message"), schedule.len(), "one observe-run message per draw group");
        let pows = schedule.iter().flatten().filter(|d| matches!(d, transport::Draw::Pow(_))).count();
        assert_eq!(count("pow"), pows, "one nonce per proof of work");
        let mut flips = 0;
        for &(kind, start, end) in &regions {
            let positions: Vec<usize> = if kind == "pow" {
                (start..end).collect()
            } else {
                let len = u64::from_le_bytes(narg[start..start + 8].try_into().unwrap()) as usize;
                assert_eq!(len, end - start - 8, "{kind} at {start}: a length-prefixed byte string");
                let body = start + 8;
                vec![start, body, body + (end - body) / 2, end - 1]
            };
            for at in positions {
                let mut bad = narg.clone();
                bad[at] ^= 0x01;
                assert!(conformance::verify(&k, &pre, &bad).is_err(), "{}: {kind} [{start}, {end}), byte {at} flipped: accepted", P::PROFILE.tag);
                flips += 1;
            }
        }
        assert!(flips > 4 * schedule.len());

        // Absorbed before the next draw.
        let messages: Vec<(usize, usize)> = regions.iter().filter(|r| r.0 == "message").map(|r| (r.1, r.2)).collect();
        for (group, &(_, end)) in messages.iter().enumerate() {
            let mut bad = narg.clone();
            bad[end - 1] ^= 0x01;
            verdict::take();
            assert!(conformance::verify(&k, &pre, &bad).is_err());
            let (_, tapes) = verdict::take();
            let draws = draws_by_group(tapes.first().expect("the tape as far as it was read"), &schedule);
            assert!(draws.len() >= group && draws[..group] == honest[..group], "message {group}: an earlier draw moved");
            match draws.get(group).filter(|d| !d.is_empty()) {
                Some(next) => assert_ne!(*next, honest[group], "message {group}: the next draws do not depend on it"),
                None => assert!(matches!(schedule[group][0], transport::Draw::Pow(_)), "message {group}: no draw after it, and no proof of work to fail"),
            }
        }
    }
    check::<Quarter>();
    check::<Sixteenth>();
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

/// Invalid witnesses: a prover that opens a claim false for the committed words, or sends a false OOD answer at
/// commit time, writes a proof (the honest prover refuses both) that the verifier rejects.
#[test]
fn false_claims_and_ood_answers_are_rejected() {
    fn check<P: WhirProfile>() {
        let k = keys::<P>();
        let cases = [
            (lie::Lie::FalseClaim, conformance::Lie::Value),
            (lie::Lie::OodAnswer, conformance::Lie::None),
        ];
        for (lie, piop) in cases {
            let (instance, pre) = conformance::instance(&k, 0xBAD);
            lie::set(lie::Lie::None);
            if piop != conformance::Lie::None {
                assert!(conformance::prove(&k, &instance, pre, piop).is_err(), "the honest prover opens {piop:?}");
            }
            let (instance, pre) = conformance::instance(&k, 0xBAD);
            lie::set(lie);
            let narg = conformance::prove(&k, &instance, pre, piop);
            lie::set(lie::Lie::None);
            let narg = narg.unwrap_or_else(|e| panic!("{lie:?}/{piop:?}: the lying prover writes no proof: {e}"));
            assert!(conformance::verify(&k, &instance.pre, &narg).is_err(), "{}: {lie:?}/{piop:?} accepted", P::PROFILE.tag);
        }
        // The same instance, proven honestly, verifies.
        let (instance, pre) = conformance::instance(&k, 0xBAD);
        let honest = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
        assert!(conformance::verify(&k, &instance.pre, &honest).is_ok());
    }
    check::<Quarter>();
    check::<Sixteenth>();
}

/// The NARG string does not depend on the thread count (rayon pools of 1, 2 and 8 threads, commit and open).
#[test]
fn proofs_are_identical_across_thread_counts() {
    let k = keys::<Quarter>();
    let prove_on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let (instance, pre) = conformance::instance(&k, 0xDE7);
            conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap()
        })
    };
    let one = prove_on(1);
    for threads in [2, 8] {
        assert!(prove_on(threads) == one, "{threads} threads: another NARG string");
    }
}

fn slot(id: u8, role: Role, lifetime: Lifetime) -> SlotSpec {
    SlotSpec { id: SlotId(id), role, lifetime, log_carriers: LOG, live_carriers: None }
}

/// W-C1 and W-C3: J1's conformance suite on layouts with precommitted slots (trusted advice committed by its
/// provider, the program at key generation) before and after the trace, each slot opened on its own in layout order;
/// and J3's small slots: a 2^15 program and a 2^16 advice slot next to the trace.
#[test]
fn conformance_with_precommitted_slots() {
    let advice = slot(1, Role::TrustedAdvice, Lifetime::Trusted);
    let program = slot(3, Role::Program, Lifetime::Preprocessed);
    let trace = slot(0, Role::Trace, Lifetime::Proof);
    let small_program = SlotSpec { log_carriers: 15, ..program };
    let small_advice = SlotSpec { log_carriers: 16, ..advice };
    for slots in [vec![advice, trace], vec![trace, program], vec![small_program, small_advice, trace]] {
        let k: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(slots).unwrap(), &scratch());
        conformance::encodings(&k);
        conformance::invariance(&k);
        conformance::commitments_are_absorbed(&k);
        conformance::openings(&k);
    }
}

/// W-C3: two per-proof slots of one size; swapping their commitment messages is rejected.
#[test]
fn swapped_commitments_are_rejected() {
    let layout = Layout::new(vec![slot(0, Role::Trace, Lifetime::Proof), slot(2, Role::UntrustedAdvice, Lifetime::Proof)]).unwrap();
    let k: Keys<BinaryWhir<Quarter>> = Keys::new(layout, &scratch());
    conformance::commitments_are_absorbed(&k);
    conformance::openings(&k);
    conformance::swapped_commitments(&k);
}

/// W-C1: a precommitment binds its OOD sample before the PIOP. Its point is a function of the slot-local domain and
/// the root alone (decoding derives it again; another role gets another point, another slot id of the same role the
/// same one); its answer is in the encoding the seam absorbs, so another answer under the same root fails the honest
/// proof; and a provider that commits a false answer, opened by a prover that skips its check, is rejected. Its site
/// is in the export.
#[test]
fn w_c1_precommitments_bind_their_ood_sample() {
    let layout = Layout::new(vec![slot(1, Role::TrustedAdvice, Lifetime::Trusted), slot(0, Role::Trace, Lifetime::Proof)]).unwrap();
    let k: Keys<BinaryWhir<Quarter>> = Keys::new(layout.clone(), &scratch());
    let (instance, pre) = conformance::instance(&k, 0xC1);
    let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
    assert!(conformance::verify(&k, &instance.pre, &narg).is_ok());

    let (id, c) = instance.pre[0].clone();
    let bytes = BinaryWhir::<Quarter>::encode(&c).unwrap();
    assert_eq!((bytes.len(), bytes[0], bytes[1]), (68, 0x58, 2), "the precommitment names its role (trusted advice)");
    let decoded = BinaryWhir::<Quarter>::decode(&k.vk, id, &bytes).unwrap();
    assert_eq!(decoded.ood, c.ood, "the point is derived again from the root");
    let advice = k.pk.slot(id).unwrap();
    let z = |spec: SlotSpec| precommitment_point(&SlotGeometry { spec, geometry: advice.geometry.clone() }, &c.root).unwrap();
    assert_eq!(z(SlotSpec { id: SlotId(5), ..advice.spec }), c.ood.as_ref().unwrap().z, "another slot id of the same role: the same point");
    assert_ne!(z(SlotSpec { role: Role::Program, lifetime: Lifetime::Preprocessed, ..advice.spec }), c.ood.as_ref().unwrap().z, "another role, another point");

    let mut other = c.clone();
    other.ood.as_mut().unwrap().answer += EF::ONE;
    assert!(conformance::verify(&k, &[(id, other)], &narg).is_err(), "another answer under the same root");

    lie::set(lie::Lie::PreOodAnswer);
    let (instance, pre) = conformance::instance(&k, 0xC1);
    let lying = conformance::prove(&k, &instance, pre, conformance::Lie::None);
    lie::set(lie::Lie::None);
    let lying = lying.expect("the lying prover writes a proof");
    assert!(conformance::verify(&k, &instance.pre, &lying).is_err(), "a false precommitted answer");

    let params = BinaryWhir::<Quarter>::params(&layout).unwrap();
    let sites = BinaryWhir::<Quarter>::sites(&params, &KeyEnv { scratch: &scratch() }).unwrap();
    assert!(sites[0].role.starts_with("slot 1: precommitment OOD"), "{}", sites[0].role);
    assert!(sites.iter().any(|s| s.role.starts_with("slot 0: commitment OOD")));
    assert!(sites.iter().all(Site::meets_target));
}

/// W-C1 (J3 spec review round 3 #5): one commitment of the program serves proofs of any trace size and layout. A 2^15
/// program committed once gives the same bytes under two keys: layout A (program as slot 3, a 2^23 trace: n = 22) and
/// layout B (program as slot 2, 2^16 trusted advice, a 2^24 trace: n = 23). Both proofs verify with those same bytes,
/// decoded by each verifier key.
#[test]
fn w_c1_a_precommitment_serves_every_trace_size_and_layout() {
    let program = |id: u8| SlotSpec { id: SlotId(id), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 15, live_carriers: None };
    let trace = |log: u32| SlotSpec { id: SlotId(0), role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: log, live_carriers: None };
    let advice = SlotSpec { id: SlotId(1), role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: 16, live_carriers: None };
    let a: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![program(3), trace(23)]).unwrap(), &scratch());
    let b: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![program(2), advice, trace(24)]).unwrap(), &scratch());
    let code = conformance::carriers(15, 0xC0DE);
    let commit = |k: &Keys<BinaryWhir<Quarter>>, id: u8| BinaryWhir::<Quarter>::commit(&k.pk, SlotInput::new(SlotId(id), Carriers::Borrowed(&code))).unwrap();
    let bytes = BinaryWhir::<Quarter>::encode(&commit(&a, 3).0).unwrap();
    assert_eq!(BinaryWhir::<Quarter>::encode(&commit(&b, 2).0).unwrap(), bytes, "the same program commitment under both keys");

    for (k, program_id, seed) in [(&a, 3u8, 0xA1u64), (&b, 2, 0xB2)] {
        let mut words = Vec::new();
        let mut pre = Vec::new();
        let mut precommitments = Vec::new();
        for (i, spec) in k.layout.slots().iter().enumerate() {
            let w = if spec.id == SlotId(program_id) { code.clone() } else { conformance::carriers(spec.log_carriers, seed + 31 * i as u64) };
            if spec.lifetime != Lifetime::Proof {
                let (commitment, data) = BinaryWhir::<Quarter>::commit(&k.pk, SlotInput::new(spec.id, Carriers::Borrowed(&w))).unwrap();
                pre.push((spec.id, commitment.clone()));
                precommitments.push(crate::pcs::Precommitment { slot: spec.id, commitment, data });
            }
            words.push((spec.id, w));
        }
        let instance = conformance::Instance { words, pre: pre.clone() };
        let narg = conformance::prove(k, &instance, precommitments, conformance::Lie::None).unwrap();
        // The verifier's precommitments: the program from the shared bytes, decoded by this key.
        let shared = BinaryWhir::<Quarter>::decode(&k.vk, SlotId(program_id), &bytes).unwrap();
        let pre: Vec<_> = pre.into_iter().map(|(id, c)| if id == SlotId(program_id) { (id, shared.clone()) } else { (id, c) }).collect();
        assert!(conformance::verify(k, &pre, &narg).is_ok(), "the shared program commitment, layout with slot {program_id}");
    }
}

/// W-C4: the representations the protocol identity names, against fixed vectors. A K2 squeeze (c0 then c1, 16 bytes
/// LE each) is read as EF limbs c0..c3 (8 bytes LE each) and back; F = GF(2^64) sits in EF as limb c0 and the
/// inclusion is a ring map; the ring switch's bit basis x^v is limb c0 = 2^v. (ψ, the GHASH embedding, has its own
/// known-answer test against Sage: `field::tests::the_ghash_embedding_is_a_ring_map_and_matches_sage`.)
#[test]
fn w_c4_field_representations_are_fixed() {
    let bytes: [u8; 32] = std::array::from_fn(|i| i as u8);
    let e = transport::ef_from_32(bytes);
    assert_eq!(e.to_u64s(), [0x0706050403020100, 0x0f0e0d0c0b0a0908, 0x1716151413121110, 0x1f1e1d1c1b1a1918]);
    assert_eq!(transport::ef_to_32(e), bytes);
    let k2 = crate::pcs::K2 { c0: K::from_raw(0x0f0e0d0c0b0a09080706050403020100), c1: K::from_raw(0x1f1e1d1c1b1a19181716151413121110) };
    assert_eq!(k2.to_bytes(), bytes);
    assert_eq!(transport::ef_from_32(k2.to_bytes()), e);

    let mut x = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..64 {
        let (a, b) = (F::new(next()), F::new(next()));
        assert_eq!(EF::from(a).to_u64s(), [a.to_bits(), 0, 0, 0]);
        assert_eq!(EF::from(a * b), EF::from(a) * EF::from(b));
        assert_eq!(EF::from(a + b), EF::from(a) + EF::from(b));
    }
    let weights = ood_opening(&[EF::ONE]).low_weights;
    for (v, w) in weights.iter().enumerate() {
        assert_eq!(w.to_u64s(), [1u64 << v, 0, 0, 0]);
    }
    assert_eq!(BinaryWhir::<Quarter>::identity(&BinaryWhir::<Quarter>::params(&Layout::trace(LOG)).unwrap()).unwrap().protocol, params::protocol_identity());
}

/// W-I1: the deferred closing weight fails closed. A refused point is an error of the vendored
/// `verify_weighted_deferred` (the local patch), never a zero weight, and `weight_at` refuses a point of another
/// length. The propagation is checked here on the source and the patch (no proof reaches a refused point: the
/// verifier fixes the point's length); `every_hint_field_is_checked` mutates the hint's rows, siblings, counts and
/// framing, not the sumcheck rounds.
#[test]
fn w_i1_the_closing_weight_fails_closed() {
    let src = include_str!("../../../../../../third-party/plonky3-0d803737/binary-pcs/src/whir/boolean.rs");
    assert!(!src.contains("weight_at(point).unwrap_or(EF::ZERO)"));
    assert!(src.contains("return Err(BooleanWhirError::Reduction(error));"));
    let diff = include_str!("../../../../../../third-party/plonky3-0d803737/local.diff");
    assert!(diff.contains("+            return Err(BooleanWhirError::Reduction(error));"), "the patch is in local.diff");
    oracles::closing_weight_refuses_a_point_of_another_length();
}

/// W-I2: no Merkle leaf is as long as a node's input (64 bytes), so leaves and nodes are told apart by length: the
/// first codeword's leaves are 2^6 words of 8 bytes, every later one's 2^4 elements of 32 bytes (512 bytes each), at
/// every certified row of both sets, and the opened rows of an honest proof have exactly these widths.
#[test]
fn w_i2_leaves_are_not_node_sized() {
    for profile in Profile::CERTIFIED {
        for log in params::CERTIFIED_LOGS {
            let g = Geometry::new(log, profile).unwrap();
            let widths: Vec<usize> = codec::phase_shapes(&g).iter().map(|s| s.width * if s.base { 8 } else { 32 }).collect();
            assert!(widths.iter().all(|&w| w == 512), "{} 2^{log}: {widths:?}", profile.tag);
        }
    }
    let k = keys::<Quarter>();
    let g = Geometry::new(LOG as usize, Profile::QUARTER).unwrap();
    let (_, narg, regions, tape) = honest_with_regions(&k, 0x12);
    let &(_, hs, he) = regions.iter().find(|r| r.0 == "hint").unwrap();
    let proof = reconstruct(&g, &tape, &narg[hs + 8..he]).unwrap();
    let bytes = |q: &p3_whir::QueryOpenings<F, EF, _>| match q {
        p3_whir::QueryOpenings::Base(o) => o.rows.iter().map(|r| 8 * r.len()).collect::<Vec<_>>(),
        p3_whir::QueryOpenings::Extension(o) => o.rows.iter().map(|r| 32 * r.len()).collect(),
    };
    for q in proof.opening.rounds.iter().map(|r| &r.openings).chain([&proof.opening.final_openings]) {
        assert!(bytes(q).iter().all(|&b| b == 512));
    }
}

/// The Jolt-mode backend ids and the binary-WHIR protocol identity, pinned: any change to the
/// vendored library's diff, the transport or hint codec, the field representations or the protocol text moves the
/// digest.
#[test]
fn backend_ids_and_the_protocol_identity_are_pinned() {
    use crate::pcs::BackendId;
    assert_eq!([BackendId::Akita as u8, BackendId::BinaryWhir as u8, BackendId::Ligerito as u8], [0, 1, 2]);
    assert_eq!(BackendId::ALL.len(), 3, "J10.3's three backend ids, no other");
    assert_eq!(BinaryWhir::<Quarter>::ID, BackendId::BinaryWhir);
    let hex: String = params::protocol_identity().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, PROTOCOL_IDENTITY, "the binary-WHIR protocol identity moved");
}

const PROTOCOL_IDENTITY: &str = "dbe34005c2167a3f204781f38447e418c773b0db8fd22b825b6088f8017731e6";

/// The hint's bound (WHIR review, phase 2): every certified geometry's bound (rows and unpruned paths) is below the 16 MiB
/// ceiling, an honest hint fits it, and a hint one byte longer than the bound is refused before it is decoded (the tape is read, Plonky3
/// never runs).
#[test]
fn the_hint_is_bounded_by_the_geometry() {
    for profile in Profile::CERTIFIED {
        for log in params::CERTIFIED_LOGS {
            let g = Geometry::new(log, profile).unwrap();
            assert!(max_hint_bytes(&g) < MAX_HINT_BYTES, "{} 2^{log}", profile.tag);
        }
    }
    let k = keys::<Quarter>();
    let (pre, narg, regions, _) = honest_with_regions(&k, 0xB0);
    let &(_, hs, he) = regions.iter().find(|r| r.0 == "hint").unwrap();
    let bound = max_hint_bytes(&Geometry::new(LOG as usize, Profile::QUARTER).unwrap());
    let honest = he - hs - 8;
    assert!(honest <= bound && bound < 4 * honest, "honest {honest} bytes, bound {bound}");
    let mut long = narg[..hs].to_vec();
    long.extend_from_slice(&((bound + 1) as u64).to_le_bytes());
    long.extend(std::iter::repeat_n(0u8, bound + 1));
    verdict::take();
    assert!(matches!(conformance::verify(&k, &pre, &long), Err(_)));
    let (v, tapes) = verdict::take();
    assert_eq!((v, tapes.len()), (None, 1), "refused after the tape, before Plonky3");
}

/// `sites::code` refuses a code outside the Johnson regime with an error, not a panic: rate 1 or more (agreement
/// 1.05·√ρ ≥ 1 leaves no radius) and rate above 1/1.1025.
#[test]
fn a_code_outside_the_johnson_regime_is_an_error() {
    for (d, mu) in [(10, 10), (10, 11), (40, 40)] {
        assert!(matches!(sites::code(d, mu), Err(PcsError::NotAdmitted(_))), "RS[2^{d}, 2^{mu}]");
    }
    assert!(sites::code(12, 10).is_ok() && sites::code(11, 10).is_ok());
}

/// W3: releasing the codeword and the words between the commit-time exchange and the opening changes no byte. The
/// same instances prove to the same NARG strings kept and released, on the trace layout and on one with a precommitted
/// slot.
#[test]
fn w3_releasing_the_codeword_changes_no_byte() {
    let advice = slot(1, Role::TrustedAdvice, Lifetime::Trusted);
    let trace = slot(0, Role::Trace, Lifetime::Proof);
    for layout in [Layout::trace(LOG), Layout::new(vec![SlotSpec { log_carriers: 16, ..advice }, trace]).unwrap()] {
        let mut k: Keys<BinaryWhir<Quarter>> = Keys::new(layout, &scratch());
        let mut prove = |residency: Residency| {
            k.pk.residency = residency;
            let (instance, pre) = conformance::instance(&k, 0x3E);
            let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).expect("an honest proof");
            assert!(conformance::verify(&k, &instance.pre, &narg).is_ok());
            narg
        };
        let kept = prove(Residency::Keep);
        let released = prove(Residency::Release);
        assert!(kept == released, "the released run's NARG string");
    }
}

/// W3: the default keeps every slot's codeword at every size (prover time first); `release` is an explicit choice.
#[test]
fn w3_the_default_keeps_and_release_is_opt_in() {
    assert_eq!(keys::<Quarter>().pk.residency, Residency::Keep);
    assert!(!Residency::default().releases() && Residency::Release.releases());
    assert_eq!(["keep", "release"].map(|s| s.parse::<Residency>().unwrap()), [Residency::Keep, Residency::Release]);
    assert!("auto".parse::<Residency>().is_err() && "kept".parse::<Residency>().is_err());
}

/// W3: a released slot re-creates its words and codeword at the opening only from its own carriers: other carriers
/// fail the spot check against the committed root (the prover refuses), its own restore the data.
#[test]
fn w3_restore_needs_the_committed_carriers() {
    let mut k = keys::<Quarter>();
    k.pk.residency = Residency::Release;
    let g = Geometry::new(LOG as usize, Profile::QUARTER).unwrap();
    let words = conformance::carriers(LOG, 0x51);
    let (commitment, mut data) = BinaryWhir::<Quarter>::commit(&k.pk, SlotInput::new(crate::pcs::TRACE, Carriers::Borrowed(&words))).unwrap();
    let mut ch = crate::protocol::jt::prover(b"w3 restore");
    BinaryWhir::<Quarter>::send_commitment(&k.pk, &mut ch, &commitment, &mut data, None).unwrap();
    assert!(data.released && BinaryWhir::<Quarter>::wants_carriers(&data));
    let mut other = words.clone();
    other[12345] ^= 1;
    assert!(super::restore(&mut data, &g, Carriers::Borrowed(&other), &commitment.root).is_err());
    super::restore(&mut data, &g, Carriers::Borrowed(&words), &commitment.root).unwrap();
    assert!(!data.released);
}

/// J10.3: WHIR's identity is the layout geometry of J10.3 (byte 1) over its slots' row digests, for one slot and for
/// the three slots of a committed program with trusted advice, at both rates. The known answer pins the three real
/// rows at rate 1/4 and their layout digest, which `specs/binary-jolt/kat/pcs_layout_kat.py` (an implementation
/// independent of this code) computes from the same rows.
#[test]
fn identity_is_j10_3s_layout_geometry() {
    let spec = |id, role, lifetime, log| SlotSpec { id: SlotId(id), role, lifetime, log_carriers: log, live_carriers: None };
    let three = [
        spec(2, Role::Program, Lifetime::Preprocessed, 22),
        spec(1, Role::TrustedAdvice, Lifetime::Trusted, 15),
        spec(0, Role::Trace, Lifetime::Proof, 25),
    ];
    fn check<P: WhirProfile>(slots: &[SlotSpec]) -> ([u8; 32], Vec<[u8; 32]>) {
        let layout = Layout::new(slots.to_vec()).unwrap();
        let identity = BinaryWhir::<P>::identity(&BinaryWhir::<P>::params(&layout).unwrap()).unwrap();
        let rows: Vec<[u8; 32]> = slots.iter().map(|s| BinaryWhir::<P>::row_digest(s).unwrap()).collect();
        assert_eq!(identity.geometry, crate::pcs::layout_geometry(BackendId::BinaryWhir as u8, &layout, &rows));
        assert_eq!(identity.protocol, params::protocol_identity());
        (identity.geometry, rows)
    }
    for slots in [&three[2..], &three[..]] {
        check::<Quarter>(slots);
        check::<Sixteenth>(slots);
    }
    assert_ne!(check::<Quarter>(&three).0, check::<Sixteenth>(&three).0, "the rate is in every row");
    assert_ne!(check::<Quarter>(&three[2..]).0, check::<Quarter>(&three).0, "the layout, not the trace's row alone");
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let (geometry, rows) = check::<Quarter>(&three);
    assert_eq!(
        rows.iter().map(hex).collect::<Vec<_>>(),
        [
            "50a465989aa22d16a07767182717c256c7af28483b140612bccb4f28eac096a3",
            "de2f99782ec78f2b63c70ea5c12d4150fd694c3184c85dd71ea9626282c8ec7f",
            "1f984afe6f9243c553f70d5f370983333e39ecfe1711239bf2fa40cbcc61e19f",
        ],
        "the rows of the program (2^22), trusted advice (2^15) and the trace (2^25) at rate 1/4"
    );
    assert_eq!(hex(&geometry), "31c37c538b14c4fdaecb53ad467bd869962081b112ff44fba679de4d5db74399");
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
    let narg = conformance::prove(&k, &conformance::Instance { words, pre: vec![(advice.id, moved.clone())] }, vec![crate::pcs::Precommitment { slot: advice.id, commitment: moved.clone(), data }], conformance::Lie::None)
        .expect("the prover opens the point it is given");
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
    let codes: std::collections::BTreeSet<u8> = roles.iter().map(|&r| crate::pcs::role_code(r)).collect();
    assert_eq!(codes.len(), roles.len());
    assert!(roles.iter().all(|&r| role_byte(r) == crate::pcs::role_code(r)));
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
