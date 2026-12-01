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

/// J10.1's slots at the given sizes: the program (id 2), trusted advice (id 1) and the trace (id 0).
fn j10_1(p: u32, t: u32, g: u32) -> [SlotSpec; 3] {
    let spec = |id, role, lifetime, log| SlotSpec { id: SlotId(id), role, lifetime, log_carriers: log, live_carriers: None };
    [
        spec(2, Role::Program, Lifetime::Preprocessed, p),
        spec(1, Role::TrustedAdvice, Lifetime::Trusted, t),
        spec(0, Role::Trace, Lifetime::Proof, g),
    ]
}

/// Per-role rates: the program and trusted advice at rate 1/16, the trace at
/// rate 1/4, each slot's row the uniform set's row of its rate, and the protocol digest [`protocol_r`] exactly when a
/// precommitted slot is present: the one-slot layouts a precommitment is made under, [T, G], [P, G] and [P, T, G].
#[test]
fn per_role_rates_follow_the_role() {
    let [p, t, g] = j10_1(15, 15, 25);
    let params = BinaryWhir::<PerRole>::params(&Layout::new(vec![p, t, g]).unwrap()).unwrap();
    let rates: Vec<usize> = params.slots.iter().map(|s| s.geometry.profile.log_inv_rate).collect();
    assert_eq!(rates, [4, 4, 2], "the program and trusted advice at 1/16, the trace at 1/4");
    for s in [p, t] {
        assert_eq!(BinaryWhir::<PerRole>::row_digest(&s).unwrap(), BinaryWhir::<Sixteenth>::row_digest(&s).unwrap());
    }
    assert_eq!(BinaryWhir::<PerRole>::row_digest(&g).unwrap(), BinaryWhir::<Quarter>::row_digest(&g).unwrap());
    let identity = BinaryWhir::<PerRole>::identity(&params).unwrap();
    let rows = [p, t, g].map(|s| BinaryWhir::<PerRole>::row_digest(&s).unwrap());
    assert_eq!(identity.geometry, crate::pcs::layout_geometry(BackendId::BinaryWhir as u8, &params.layout, &rows));
    assert_eq!(identity.setup, BinaryWhir::<Quarter>::identity(&BinaryWhir::<Quarter>::params(&params.layout).unwrap()).unwrap().setup);
    for slots in [vec![p], vec![t], vec![t, g], vec![p, g], vec![p, t, g]] {
        let params = BinaryWhir::<PerRole>::params(&Layout::new(slots.clone()).unwrap()).unwrap();
        assert_eq!(BinaryWhir::<PerRole>::identity(&params).unwrap().protocol, protocol_r(), "{slots:?}");
        for s in &params.slots {
            let want = if s.precommitted() { Profile::SIXTEENTH } else { Profile::QUARTER };
            assert_eq!(s.geometry.profile, want, "{slots:?}");
        }
    }
    assert_ne!(protocol_r(), params::protocol_identity());
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(hex(&protocol_r()), PROTOCOL_R_HEX, "protocol_R's known answer");
}

/// protocol_R's digest (the spec and the design notes quote it).
const PROTOCOL_R_HEX: &str = "af259b23a7c837f9ee43b1b9eca840294bb57c6e6b729b006cdbc476de82417d";

/// A layout with no precommitted slot, the trace alone, is rate 1/4's under per-role
/// rates: the same rows, the same protocol digest (so the same statement digest), and byte for byte the same proof,
/// which each set's verifier accepts.
#[test]
fn per_role_trace_alone_is_rate_quarter_byte_for_byte() {
    for log in [15, 23, 25, 28, 32] {
        let layout = Layout::trace(log);
        assert_eq!(
            BinaryWhir::<PerRole>::identity(&BinaryWhir::<PerRole>::params(&layout).unwrap()).unwrap(),
            BinaryWhir::<Quarter>::identity(&BinaryWhir::<Quarter>::params(&layout).unwrap()).unwrap(),
            "2^{log}"
        );
    }
    let (quarter, per_role) = (keys::<Quarter>(), keys::<PerRole>());
    let (a_instance, a_pre) = conformance::instance(&quarter, 0x52);
    let (b_instance, b_pre) = conformance::instance(&per_role, 0x52);
    let a = conformance::prove(&quarter, &a_instance, a_pre, conformance::Lie::None).unwrap();
    let b = conformance::prove(&per_role, &b_instance, b_pre, conformance::Lie::None).unwrap();
    assert!(a == b, "the trace alone: another NARG string under per-role rates");
    assert!(conformance::verify(&quarter, &b_instance.pre, &b).is_ok());
    assert!(conformance::verify(&per_role, &a_instance.pre, &a).is_ok());
}

/// Per-role rates read the roles, so the layout is J10.1's or refused, before any rate is chosen: a forged
/// (role, lifetime) pair, the precommitted lifetimes swapped, a precommitted trace (a trace at rate 1/16), a slot under
/// another id, slots out of order, precommitments without the trace, and a role J10.1 has no slot for. The uniform
/// sets choose no rate from the role and keep admitting such layouts.
#[test]
fn per_role_refuses_what_j10_1_does_not_name() {
    let [p, t, g] = j10_1(15, 15, 23);
    let refused: Vec<(Vec<SlotSpec>, &str)> = vec![
        (vec![SlotSpec { lifetime: Lifetime::Trusted, ..p }, g], "the program committed as trusted advice"),
        (vec![SlotSpec { lifetime: Lifetime::Preprocessed, ..t }, g], "trusted advice committed at key generation"),
        (vec![SlotSpec { lifetime: Lifetime::Trusted, ..p }, SlotSpec { lifetime: Lifetime::Preprocessed, ..t }, g], "the precommitted lifetimes swapped"),
        (vec![SlotSpec { lifetime: Lifetime::Preprocessed, ..g }], "a precommitted trace (rate 1/16)"),
        (vec![p, SlotSpec { lifetime: Lifetime::Trusted, ..g }], "a trace committed by an advice provider"),
        (vec![SlotSpec { lifetime: Lifetime::Proof, ..t }, g], "trusted advice committed in the proof"),
        (vec![SlotSpec { id: SlotId(3), ..p }, g], "the program under another slot id"),
        (vec![SlotSpec { id: SlotId(2), ..t }, g], "trusted advice under the program's id"),
        (vec![SlotSpec { id: SlotId(1), ..g }], "the trace under another id"),
        (vec![g, p], "the trace before the program"),
        (vec![t, p, g], "trusted advice before the program"),
        (vec![p, t], "precommitments without the trace"),
        (vec![SlotSpec { id: SlotId(3), role: Role::UntrustedAdvice, ..g }, g], "untrusted advice as a slot (J10.1: a component of G)"),
    ];
    for (slots, what) in refused {
        let layout = Layout::new(slots).unwrap();
        assert!(BinaryWhir::<PerRole>::params(&layout).is_err(), "{what}: admitted");
        assert!(BinaryWhir::<Quarter>::params(&layout).is_ok(), "{what}: the uniform set refuses it too");
    }
    assert!(BinaryWhir::<PerRole>::row_digest(&SlotSpec { lifetime: Lifetime::Preprocessed, ..g }).is_err(), "a precommitted trace's row");
    for slots in [vec![g], vec![p], vec![t], vec![t, g], vec![p, g], vec![p, t, g]] {
        assert!(BinaryWhir::<PerRole>::params(&Layout::new(slots.clone()).unwrap()).is_ok(), "{slots:?}: refused");
    }
}

/// A precommitment names its rate (the header's rate byte, and the slot-local domain of its OOD point names the
/// profile), so under per-role rates a genuine rate-1/4 C_P or C_T (committed under rate 1/4's one-slot layout, with its
/// prover data) is refused at both endpoints with the rate message: at the verifier's decoding and at the prover's
/// check before the transcript. A C_P or C_T made under the one-slot per-role layout (key generation, the advice
/// provider) is at rate 1/16 and decodes, byte for byte, under the proof's key.
#[test]
fn per_role_refuses_a_rate_quarter_precommitment() {
    let [p, t, g] = j10_1(15, 15, 23);
    let proof: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    let rate_refusal = |what: &str, result: PcsResult<()>| match result {
        Err(PcsError::Decode(why)) => assert!(why.contains("another rate") && why.contains("(rate 1/16)") && why.contains("again"), "{what}: {why}"),
        other => panic!("{what}: not the rate refusal: {other:?}"),
    };
    for spec in [p, t] {
        let words = conformance::carriers(15, 0x7A + spec.id.0 as u64);
        let input = || SlotInput::new(spec.id, Carriers::Borrowed(&words));
        let quarter: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![spec]).unwrap(), &scratch());
        let (commitment, data) = BinaryWhir::<Quarter>::commit(&quarter.pk, input()).unwrap();
        let bytes = BinaryWhir::<Quarter>::encode(&commitment).unwrap();
        assert_eq!((bytes[0], bytes[1], bytes[3]), (0x58, role_byte(spec.role), 2), "slot {}: a rate-1/4 precommitment", spec.id.0);
        rate_refusal("at the per-role verifier", BinaryWhir::<PerRole>::decode(&proof.vk, spec.id, &bytes).map(|_| ()));
        let pre = crate::pcs::Precommitment::<BinaryWhir<PerRole>> { slot: spec.id, commitment, data };
        rate_refusal("at the per-role prover", BinaryWhir::<PerRole>::check_precommitment(&proof.pk, &pre));

        let alone: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![spec]).unwrap(), &scratch());
        let sixteenth = BinaryWhir::<PerRole>::encode(&BinaryWhir::<PerRole>::commit(&alone.pk, input()).unwrap().0).unwrap();
        assert_eq!(sixteenth[3], 4, "slot {}: the one-slot per-role layout commits at rate 1/16", spec.id.0);
        assert_eq!(BinaryWhir::<PerRole>::encode(&BinaryWhir::<PerRole>::commit(&proof.pk, input()).unwrap().0).unwrap(), sixteenth, "slot-local");
        let decoded = BinaryWhir::<PerRole>::decode(&proof.vk, spec.id, &sixteenth).unwrap();
        assert_eq!(BinaryWhir::<PerRole>::encode(&decoded).unwrap(), sixteenth);
        // The other direction: the per-role (rate-1/16) precommitment at a rate-1/4 key names rate 1/4.
        let quarter_proof: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
        match BinaryWhir::<Quarter>::decode(&quarter_proof.vk, spec.id, &sixteenth) {
            Err(PcsError::Decode(why)) => assert!(why.contains("another rate") && why.contains("(rate 1/4)"), "{why}"),
            other => panic!("a rate-1/16 precommitment at a rate-1/4 key: {:?}", other.map(|c| c.log_inv_rate)),
        }
    }
}

/// J1's conformance suite under per-role rates on J10.1's layouts: the trace alone, [T, G], [P, G] and [P, T, G] with
/// the 2^15 program and trusted advice of the public programs (each slot opened alone, at its own rate).
#[test]
fn conformance_per_role() {
    let [p, t, g] = j10_1(15, 15, LOG);
    for slots in [vec![g], vec![t, g], vec![p, g], vec![p, t, g]] {
        let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(slots).unwrap(), &scratch());
        conformance::encodings(&k);
        conformance::invariance(&k);
        conformance::commitments_are_absorbed(&k);
        conformance::openings(&k);
    }
}

/// Every slot's commitment, role and claim are bound before its own opening: under per-role rates a proof of
/// [P, T, G] is rejected with the precommitments swapped between the program and trusted advice, with one of them
/// dropped, or with one presented twice; one slot's encoding is not decoded as the other's; and the same
/// precommitments listed in another order are the same input (the seam absorbs them in the layout's order).
#[test]
fn per_role_swapped_dropped_or_replayed_precommitments_are_rejected() {
    let [p, t, g] = j10_1(15, 15, LOG);
    let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    let (instance, pre) = conformance::instance(&k, 0x5A);
    let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
    assert!(conformance::verify(&k, &instance.pre, &narg).is_ok());
    let [(pid, cp), (tid, ct)] = [instance.pre[0].clone(), instance.pre[1].clone()];
    assert_eq!((pid, tid), (p.id, t.id));
    let cases: Vec<(Vec<(SlotId, WhirCommitment)>, &str)> = vec![
        (vec![(pid, ct.clone()), (tid, cp.clone())], "C_P and C_T swapped"),
        (vec![(pid, cp.clone())], "C_T dropped"),
        (vec![(tid, ct.clone())], "C_P dropped"),
        (vec![(pid, cp.clone()), (tid, cp.clone())], "C_P presented as C_T"),
        (vec![(pid, ct.clone()), (tid, ct.clone())], "C_T presented as C_P"),
    ];
    for (pre, what) in cases {
        let verdict = catch_unwind(AssertUnwindSafe(|| conformance::verify(&k, &pre, &narg)));
        assert!(matches!(verdict, Ok(Err(_))), "{what}: not rejected cleanly");
    }
    // The seam absorbs the precommitments in the key's layout order, whatever order the caller lists them in.
    assert!(conformance::verify(&k, &[(tid, ct.clone()), (pid, cp.clone())], &narg).is_ok(), "the same precommitments listed in another order");
    let bytes = |c: &WhirCommitment| BinaryWhir::<PerRole>::encode(c).unwrap();
    assert!(BinaryWhir::<PerRole>::decode(&k.vk, pid, &bytes(&ct)).is_err(), "C_T's encoding decoded as the program's");
    assert!(BinaryWhir::<PerRole>::decode(&k.vk, tid, &bytes(&cp)).is_err(), "C_P's encoding decoded as trusted advice's");
}

/// The per-role site table is the two rates' rows: at [P 2^15, T 2^15, G 2^28] the program's and trusted advice's
/// sites are rate 1/16's precommitted rows and the trace's rate 1/4's (94 sites, the ledger's per-role
/// entry `whir-R`), every site at most 2^-128 per query after grinding; the trace alone has rate 1/4's 48 sites.
#[test]
fn per_role_sites_are_the_two_rates_rows() {
    let env = KeyEnv { scratch: &scratch() };
    let [p, t, g] = j10_1(15, 15, 28);
    let sites_of = |layout: &Layout| BinaryWhir::<PerRole>::sites(&BinaryWhir::<PerRole>::params(layout).unwrap(), &env).unwrap();
    let sites = sites_of(&Layout::new(vec![p, t, g]).unwrap());
    let mut want = Vec::new();
    for (spec, profile) in [(p, Profile::SIXTEENTH), (t, Profile::SIXTEENTH), (g, Profile::QUARTER)] {
        let geometry = Geometry::new(spec.log_carriers as usize, profile).unwrap();
        for mut site in sites::slot_sites(&geometry, spec.lifetime != Lifetime::Proof).unwrap() {
            site.role = format!("slot {}: {}", spec.id.0, site.role);
            want.push(site);
        }
    }
    assert_eq!(sites.len(), 94);
    assert!(sites == want, "the per-role table is not the two rates' rows");
    assert!(sites.iter().all(Site::meets_target));
    let alone = sites_of(&Layout::trace(28));
    assert_eq!(alone.len(), 48);
    assert!(alone == BinaryWhir::<Quarter>::sites(&BinaryWhir::<Quarter>::params(&Layout::trace(28)).unwrap(), &env).unwrap());
}

/// Writes the per-role site table of [P 2^15, T 2^15, G 2^28] (the ledger's mixed-profile entry reproduces from it) to
/// `$WHIR_PER_ROLE_SITES_OUT`: `cargo test --release --lib -- --ignored export_per_role_sites`.
#[test]
#[ignore]
fn export_per_role_sites() {
    let out = std::env::var("WHIR_PER_ROLE_SITES_OUT").expect("WHIR_PER_ROLE_SITES_OUT");
    let env = KeyEnv { scratch: &scratch() };
    let [p, t, g] = j10_1(15, 15, 28);
    let params = BinaryWhir::<PerRole>::params(&Layout::new(vec![p, t, g]).unwrap()).unwrap();
    let mut doc = sites_json(&BinaryWhir::<PerRole>::sites(&params, &env).unwrap());
    doc["layout"] = serde_json::json!("[P 2^15 (rate 1/16), T 2^15 (rate 1/16), G 2^28 (rate 1/4)]");
    doc["protocol"] = serde_json::json!(protocol_r().iter().map(|b| format!("{b:02x}")).collect::<String>());
    std::fs::write(&out, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
}

/// The keep-mode cache: the program and trusted advice committed once ([`crate::jolt_mode::slots::PrecommitmentCache`],
/// under their one-slot layouts, as key generation and the advice provider make them), then proofs of [P, T, G] from
/// them. Each proof gets its own handle (a shallow copy). The second proof has another trace (one carrier changed)
/// under the same C_P, C_T and caches: both verify against the cached commitments, and each carries its own trace
/// root. A third proof of the first instance from the same caches is the first byte for byte, and the cached encodings
/// are what the proof's key commits.
#[test]
fn per_role_two_proofs_from_one_precommitment_cache() {
    use crate::jolt_mode::slots::PrecommitmentCache;
    let [p, t, g] = j10_1(15, 15, LOG);
    let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    let env = KeyEnv { scratch: &scratch() };
    let words: Vec<(SlotId, Vec<u128>)> =
        [p, t, g].iter().enumerate().map(|(i, s)| (s.id, conformance::carriers(s.log_carriers, 0xCA + 31 * i as u64))).collect();
    let caches: Vec<PrecommitmentCache<BinaryWhir<PerRole>>> =
        [p, t].iter().zip(&words).map(|(s, (_, w))| PrecommitmentCache::new(s, w, &env).unwrap()).collect();
    for (cache, (id, w)) in caches.iter().zip(&words) {
        let (direct, _) = BinaryWhir::<PerRole>::commit(&k.pk, SlotInput::new(*id, Carriers::Borrowed(w))).unwrap();
        assert_eq!(BinaryWhir::<PerRole>::encode(&direct).unwrap(), cache.encoding(), "slot {}: the cached precommitment", id.0);
    }
    let pre: Vec<(SlotId, WhirCommitment)> = caches.iter().map(|c| (c.issue().slot, c.commitment().clone())).collect();
    let mut other_trace = words.clone();
    other_trace[2].1[0] ^= 1;
    let trace_root = |w: &[(SlotId, Vec<u128>)]| {
        BinaryWhir::<PerRole>::commit(&k.pk, SlotInput::new(g.id, Carriers::Borrowed(&w[2].1))).unwrap().0.root
    };
    let roots = [trace_root(&words), trace_root(&other_trace)];
    assert_ne!(roots[0], roots[1], "the second instance's trace commitment is another one");
    let instances = [
        conformance::Instance { words, pre: pre.clone() },
        conformance::Instance { words: other_trace, pre: pre.clone() },
    ];
    let issue = || caches.iter().map(|c| c.issue()).collect::<Vec<_>>();
    let first = conformance::prove(&k, &instances[0], issue(), conformance::Lie::None).unwrap();
    let second = conformance::prove(&k, &instances[1], issue(), conformance::Lie::None).unwrap();
    let has = |narg: &[u8], root: &[u8; 32]| narg.windows(32).any(|w| w == root);
    for (i, (narg, root)) in [(&first, &roots[0]), (&second, &roots[1])].into_iter().enumerate() {
        assert!(conformance::verify(&k, &pre, narg).is_ok(), "proof {} from the cache", i + 1);
        assert!(has(narg, root), "proof {} sends its own trace's root", i + 1);
        assert!(!has(narg, &roots[1 - i]), "proof {} does not send the other trace's root", i + 1);
    }
    let again = conformance::prove(&k, &instances[0], issue(), conformance::Lie::None).unwrap();
    assert!(again == first, "the first instance proved again from the same caches is another NARG string");
}

/// Known answers of the per-role transcript: the conformance proof (a fixed witness, every message and draw of the
/// seam's absorbs, the commitments, the PIOP stand-in and the openings) of the trace alone (the same bytes as rate
/// 1/4's) and of [P 2^15 at 1/16, T 2^15 at 1/16, G 2^23 at 1/4], as SHA-256 of the NARG string, with the two
/// precommitments' encodings.
#[test]
fn per_role_known_answer_transcripts() {
    use sha2::Digest;
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let [p, t, g] = j10_1(15, 15, LOG);
    let mut got = Vec::new();
    for slots in [vec![g], vec![p, t, g]] {
        let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(slots).unwrap(), &scratch());
        let (instance, pre) = conformance::instance(&k, 0x4B41);
        for (_, c) in &instance.pre {
            got.push(hex(&sha2::Sha256::digest(BinaryWhir::<PerRole>::encode(c).unwrap())));
        }
        let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
        got.push(format!("{} ({} bytes)", hex(&sha2::Sha256::digest(&narg)), narg.len()));
    }
    assert_eq!(got, PER_ROLE_TRANSCRIPTS, "the per-role known answers");
}

/// [G]'s NARG, then C_P's and C_T's encodings and [P, T, G]'s NARG (SHA-256).
const PER_ROLE_TRANSCRIPTS: [&str; 4] = [
    "64cd6131151211dabea746fc15326341fcbb55e411c193ff9e133b370e07ed29 (229821 bytes)",
    "1ffbebd5d648fda5448317dfa90a9b7d869bce2f4042a380efc1491953c04deb",
    "f6d9bf4c0dce8d3394f602bfd20198217c3ed6d908ee4957849e25097c5736f9",
    "c0f0509bacc8d11ad4aee625ade51ccbd1e11e15a32d50363d36d8a4e863fa4b (404191 bytes)",
];

/// The opening regions of a proof of [P, T, G] (layout order): each slot's opening runs from its first message to the
/// end of its hint; the first opening message is the first message after the trace's OOD answer (the PIOP stand-in's
/// values are not marked).
fn opening_regions(regions: &[(&'static str, usize, usize)], narg_len: usize) -> [(usize, usize); 3] {
    let ood = regions.iter().position(|r| r.0 == "ood-answer").expect("the trace's OOD answer");
    let start = regions[ood + 1..].iter().find(|r| r.0 == "message").expect("an opening message").1;
    let hints: Vec<usize> = regions.iter().filter(|r| r.0 == "hint").map(|r| r.2).collect();
    assert_eq!(hints.len(), 3, "one hint per slot");
    assert_eq!(hints[2], narg_len, "the trace's hint ends the NARG");
    [(start, hints[0]), (hints[0], hints[1]), (hints[1], hints[2])]
}

/// The proof's opening regions themselves, with C_P and C_T fixed: a proof of [P 2^15, T 2^15, G] under per-role rates
/// whose program and trusted-advice openings (the same row, so the same shape) are swapped, whose trusted-advice
/// opening is dropped, or whose program opening is repeated in its place, is rejected; so are a genuine rate-1/4
/// precommitment and a genuine rate-1/16 trace presented to the per-role endpoints (refused by the prover before the
/// transcript, refused at decoding by the verifier).
#[test]
fn per_role_opening_regions_cannot_be_swapped_dropped_or_repeated() {
    let [p, t, g] = j10_1(15, 15, LOG);
    let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    let (instance, pre_data) = conformance::instance(&k, 0x0E);
    transport::regions::start();
    let narg = conformance::prove(&k, &instance, pre_data, conformance::Lie::None);
    let regions = transport::regions::take();
    let narg = narg.expect("an honest proof");
    let pre = instance.pre;
    assert!(conformance::verify(&k, &pre, &narg).is_ok(), "the honest proof");
    let [rp, rt, rg] = opening_regions(&regions, narg.len());
    let (head, op, ot, og) = (&narg[..rp.0], &narg[rp.0..rp.1], &narg[rt.0..rt.1], &narg[rg.0..rg.1]);
    for (bad, what) in [
        ([head, ot, op, og].concat(), "the program's and trusted advice's openings swapped"),
        ([head, op, og].concat(), "trusted advice's opening dropped"),
        ([head, ot, og].concat(), "the program's opening dropped"),
        ([head, op, op, og].concat(), "the program's opening repeated in trusted advice's place"),
        ([head, ot, ot, og].concat(), "trusted advice's opening repeated in the program's place"),
        ([head, op, ot].concat(), "the trace's opening dropped"),
        ([head, op, ot, og, og].concat(), "the trace's opening repeated"),
    ] {
        assert!(conformance::verify(&k, &pre, &bad).is_err(), "{what}: accepted");
    }

    // A genuine rate-1/4 precommitment of trusted advice, with its prover data, at the per-role prover and verifier.
    let quarter: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    let (q_instance, q_pre) = conformance::instance(&quarter, 0x0E);
    let mut mixed: Vec<crate::pcs::Precommitment<BinaryWhir<PerRole>>> = Vec::new();
    for (q, (id, c)) in q_pre.into_iter().zip(&pre) {
        mixed.push(if q.slot == t.id { crate::pcs::Precommitment { slot: q.slot, commitment: q.commitment, data: q.data } } else {
            let w = conformance::carriers(p.log_carriers, 0x0E);
            let (commitment, data) = BinaryWhir::<PerRole>::commit(&k.pk, SlotInput::new(*id, Carriers::Owned(w))).unwrap();
            assert_eq!(&commitment, c);
            crate::pcs::Precommitment { slot: *id, commitment, data }
        });
    }
    let words = q_instance.words.clone();
    let instance = conformance::Instance { words, pre: pre.clone() };
    match conformance::prove(&k, &instance, mixed, conformance::Lie::None) {
        Err(e) => assert!(e.to_string().contains("another rate"), "a rate-1/4 C_T at the per-role prover: {e}"),
        Ok(_) => panic!("a rate-1/4 C_T at the per-role prover: a proof was written"),
    }
    let quarter_ct = q_instance.pre.iter().find(|(id, _)| *id == t.id).unwrap().1.clone();
    let swapped_pre: Vec<_> = pre.iter().map(|(id, c)| if *id == t.id { (*id, quarter_ct.clone()) } else { (*id, c.clone()) }).collect();
    assert!(conformance::verify(&k, &swapped_pre, &narg).is_err(), "a rate-1/4 C_T at the per-role verifier");

    // A genuine rate-1/16 trace: a proof of the trace alone under rate 1/16 for every slot, at the per-role verifier.
    let sixteenth: Keys<BinaryWhir<Sixteenth>> = Keys::new(Layout::trace(LOG), &scratch());
    let (s_instance, s_pre) = conformance::instance(&sixteenth, 0x16);
    let s_narg = conformance::prove(&sixteenth, &s_instance, s_pre, conformance::Lie::None).unwrap();
    assert!(conformance::verify(&sixteenth, &[], &s_narg).is_ok());
    let refused = conformance::verify(&keys::<PerRole>(), &[], &s_narg).expect_err("a rate-1/16 trace at the per-role verifier");
    assert!(refused.to_string().contains("another rate than its slot's certified row"), "a rate-1/16 trace: {refused}");
}

/// The PIOP's claim vector as the seam hands it to the backend, malformed, at both endpoints of a per-role [P, T, G]
/// proof: a claim missing, one repeated, the program's claim presented as trusted advice's, or a claim of another
/// size; the prover writes no proof and the verifier rejects the honest NARG, without a panic.
#[test]
fn per_role_malformed_claim_vectors_are_refused_at_both_endpoints() {
    use crate::pcs::BitClaim;
    use crate::protocol::{ProverTr, VerifierTr};
    let [p, t, g] = j10_1(15, 15, LOG);
    let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    type Mutate = fn(Vec<BitClaim>) -> Vec<BitClaim>;
    let cases: [(&str, Mutate); 4] = [
        ("trusted advice's claim missing", |mut c| {
            c.retain(|x| x.slot != SlotId(1));
            c
        }),
        ("a claim repeated", |mut c| {
            let x = c[0].clone();
            c.push(x);
            c
        }),
        ("the program's claim presented as trusted advice's", |mut c| {
            let program = c.iter().find(|x| x.slot == SlotId(2)).unwrap().clone();
            c.retain(|x| x.slot != SlotId(1));
            c.push(BitClaim { slot: SlotId(1), ..program });
            c
        }),
        ("trusted advice's point on the trace", |mut c| {
            let advice = c.iter().find(|x| x.slot == SlotId(1)).unwrap().clone();
            c.retain(|x| x.slot != SlotId(0));
            c.push(BitClaim { slot: SlotId(0), ..advice });
            c
        }),
    ];
    let (instance, pre) = conformance::instance(&k, 0x3A);
    let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
    for (what, mutate) in cases {
        let (instance, pre) = conformance::instance(&k, 0x3A);
        let inputs: Vec<SlotInput<'_>> = k
            .layout
            .slots()
            .iter()
            .filter(|s| s.lifetime == Lifetime::Proof)
            .map(|s| SlotInput::new(s.id, Carriers::Borrowed(&instance.words.iter().find(|(id, _)| *id == s.id).unwrap().1)))
            .collect();
        let ch = crate::protocol::jt::prover(b"magnetar-pcs/conformance");
        let proved = crate::pcs::seam::prove_slots::<BinaryWhir<PerRole>>(&k.pk, ch, inputs, pre, |p, preparations| {
            for job in preparations {
                job();
            }
            let mut claims = Vec::new();
            for spec in k.layout.slots() {
                let words = &instance.words.iter().find(|(id, _)| *id == spec.id).unwrap().1;
                let point = p.challenges(7 + spec.log_carriers as usize);
                let value = conformance::bit_mle(words, &point);
                p.send(&[value]);
                claims.push(BitClaim { slot: spec.id, point, value });
            }
            let carriers = instance.words.iter().map(|(id, w)| (*id, Carriers::Borrowed(w.as_slice()))).collect();
            Ok(crate::pcs::seam::PiopOutput { claims: mutate(claims), carriers })
        });
        assert!(proved.is_err(), "{what}: the prover wrote a proof");
        let run = || {
            let ch = crate::protocol::jt::verifier(b"magnetar-pcs/conformance", &narg);
            let piop = |v: &mut VerifierChannel<'_>| -> crate::pcs::Result<Vec<BitClaim>> {
                let mut claims = Vec::new();
                for spec in k.layout.slots() {
                    let point = v.challenges(7 + spec.log_carriers as usize);
                    let value = v.recv(1).map_err(|e| format!("{e:?}"))?[0];
                    claims.push(BitClaim { slot: spec.id, point, value });
                }
                Ok(mutate(claims))
            };
            crate::pcs::seam::verify_slots::<BinaryWhir<PerRole>>(&k.vk, ch, instance.pre.clone(), piop).map(|_| ())
        };
        let verdict = catch_unwind(AssertUnwindSafe(run));
        assert!(matches!(verdict, Ok(Err(_))), "{what}: the verifier did not reject cleanly");
    }
}

/// `WhirKey` is one type for every parameter set: a key of another set (rate 1/16 for every slot, or rate 1/4 for a
/// layout with precommitted slots) is refused by the per-role endpoints, not used at its own rates; and the verifier
/// reads a precommitment from the bytes the seam absorbed, so a caller's typed commitment with another OOD point
/// changes nothing.
#[test]
fn per_role_endpoints_refuse_another_sets_key_and_ignore_a_typed_ood_point() {
    let [p, t, g] = j10_1(15, 15, LOG);
    let layout = Layout::new(vec![p, t, g]).unwrap();
    let k: Keys<BinaryWhir<PerRole>> = Keys::new(layout.clone(), &scratch());
    let (instance, pre) = conformance::instance(&k, 0x1E);
    let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
    for other in [
        BinaryWhir::<Sixteenth>::verifier_key(&BinaryWhir::<Sixteenth>::params(&layout).unwrap(), &KeyEnv { scratch: &scratch() }).unwrap(),
        BinaryWhir::<Quarter>::verifier_key(&BinaryWhir::<Quarter>::params(&layout).unwrap(), &KeyEnv { scratch: &scratch() }).unwrap(),
    ] {
        let with_other: Keys<BinaryWhir<PerRole>> = Keys { vk: other.clone(), pk: other, layout: layout.clone() };
        assert!(conformance::verify(&with_other, &instance.pre, &narg).is_err(), "another set's key at the per-role verifier");
        assert!(matches!(BinaryWhir::<PerRole>::decode(&with_other.vk, p.id, &BinaryWhir::<PerRole>::encode(&instance.pre[0].1).unwrap()), Err(PcsError::NotAdmitted(_))));
    }
    let mut typed = instance.pre.clone();
    typed[0].1.ood.as_mut().unwrap().z[0] += EF::ONE;
    assert!(conformance::verify(&k, &typed, &narg).is_ok(), "a typed OOD point is not what the verifier reads");
}

/// Reuse is for kept data only: a released precommitment (committed under a key that releases) is refused by the
/// cache, and `precommit` commits the spec it is given (a length-aware slot, which no backend admits, is refused, not
/// committed whole).
#[test]
fn per_role_cache_refuses_released_data_and_precommit_keeps_the_spec() {
    use crate::jolt_mode::slots::{precommit, PrecommitmentCache};
    let [_, t, _] = j10_1(15, 15, LOG);
    let words = conformance::carriers(15, 0x7E);
    let params = BinaryWhir::<PerRole>::params(&Layout::new(vec![t]).unwrap()).unwrap();
    let mut pk = BinaryWhir::<PerRole>::prover_key(&params, &KeyEnv { scratch: &scratch() }).unwrap();
    pk.residency = Residency::Release;
    let (commitment, data) = BinaryWhir::<PerRole>::commit(&pk, SlotInput::new(t.id, Carriers::Borrowed(&words))).unwrap();
    assert!(data.released);
    assert!(PrecommitmentCache::<BinaryWhir<PerRole>>::keep(crate::pcs::Precommitment { slot: t.id, commitment, data }).is_err(), "a released precommitment issued to several proofs");
    let env = KeyEnv { scratch: &scratch() };
    assert!(PrecommitmentCache::<BinaryWhir<PerRole>>::new(&t, &words, &env).is_ok());
    let length_aware = SlotSpec { live_carriers: Some(100), ..t };
    assert!(precommit::<BinaryWhir<PerRole>>(&length_aware, &words, &env).is_err(), "a length-aware slot committed whole");
}

/// The live per-role site table against the two imported exports, field by field: at [P 2^15, T 2^15, G 2^28] the
/// program's and trusted advice's sites are the rate-1/16 export's `log15` row and the trace's the rate-1/4 export's
/// `log28` row (level, set, its size, multiplicity, grinding, loss or error bound, rate, reference), except the first
/// site of a precommitted slot: the same loss and set, with the precommitment's role and reference (its point from
/// the root, W-C1).
#[test]
fn per_role_sites_match_the_imported_exports_field_by_field() {
    // The ledger's inputs (`backends/whir/`), which are the site exports of `binary-whir/` byte for byte.
    let artifacts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/security/artifacts");
    let root = artifacts.join("backends/whir");
    for profile in [Profile::QUARTER, Profile::SIXTEENTH] {
        let name = format!("j7w_sites_{}.json", profile.tag);
        assert!(std::fs::read(root.join(&name)).unwrap() == std::fs::read(artifacts.join("binary-whir").join(&name)).unwrap(), "{name}: the ledger's copy");
    }
    let export = |profile: Profile, log: u32| -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(root.join(format!("j7w_sites_{}.json", profile.tag))).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        doc["rows"][format!("log{log}")]["sites"].as_array().unwrap().clone()
    };
    let env = KeyEnv { scratch: &scratch() };
    let [p, t, g] = j10_1(15, 15, 28);
    let params = BinaryWhir::<PerRole>::params(&Layout::new(vec![p, t, g]).unwrap()).unwrap();
    let live = sites_json(&BinaryWhir::<PerRole>::sites(&params, &env).unwrap());
    let live = live["sites"].as_array().unwrap();
    let mut at = 0;
    for (spec, profile) in [(p, Profile::SIXTEENTH), (t, Profile::SIXTEENTH), (g, Profile::QUARTER)] {
        let rows = export(profile, spec.log_carriers);
        for (i, want) in rows.iter().enumerate() {
            let got = &live[at];
            at += 1;
            let prefix = format!("slot {}: ", spec.id.0);
            let role = got["role"].as_str().unwrap().strip_prefix(&prefix).unwrap_or_else(|| panic!("{got}"));
            for field in ["level", "set", "card_log2", "multiplicity", "grind_bits", "loss"] {
                assert_eq!(got[field], want[field], "slot {}, site {i} ({role}): {field}", spec.id.0);
            }
            // The rate and an error bound are computed in floating point: equal to within 1e-9 bits.
            for field in ["rate_log2", "error_log2"] {
                match (got[field].as_f64(), want[field].as_f64()) {
                    (Some(a), Some(b)) => assert!((a - b).abs() < 1e-9, "slot {}, site {i} ({role}): {field} {a} against {b}", spec.id.0),
                    (a, b) => assert_eq!(a, b, "slot {}, site {i} ({role}): {field}", spec.id.0),
                }
            }
            if i == 0 && spec.lifetime != Lifetime::Proof {
                // The first sites the ledger publishes for a precommitted slot and for the export's per-proof row,
                // from the fixture `ledger_jolt.py` reads too (one source for both sides).
                let fixture: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(root.join("whir-r-first-sites.json")).expect("the first-site fixture"),
                )
                .unwrap();
                assert_eq!(role, fixture["precommitted"]["role"], "the precommitted first site's role");
                assert_eq!(got["reference"], fixture["precommitted"]["reference"], "the precommitted first site's reference");
                assert_eq!(want["role"], fixture["per_proof"]["role"], "the export's first site's role");
                assert_eq!(want["reference"], fixture["per_proof"]["reference"], "the export's first site's reference");
            } else {
                assert_eq!(role, want["role"].as_str().unwrap(), "slot {}, site {i}", spec.id.0);
                assert_eq!(got["reference"], want["reference"], "slot {}, site {i}: reference", spec.id.0);
            }
        }
    }
    assert_eq!(at, live.len(), "no site beyond the three rows");
}

/// A WHIR key altered in a field the openings read (the trace's folds emptied, a round's query count or the final
/// phase's changed) is refused cleanly at the per-role endpoints, by the verifier and by the prover, as another set's
/// key: its geometry is compared with the certified row's field for field, not only through the digest that names it.
#[test]
fn per_role_endpoints_refuse_an_altered_key() {
    let [p, t, g] = j10_1(15, 15, LOG);
    let k: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![p, t, g]).unwrap(), &scratch());
    let (instance, pre) = conformance::instance(&k, 0xA1);
    let narg = conformance::prove(&k, &instance, pre, conformance::Lie::None).unwrap();
    let alter: [(&str, fn(&mut WhirKey)); 3] = [
        ("the trace's folds emptied", |key| key.slots[2].geometry.folds.clear()),
        ("the program's first round's query count", |key| key.slots[0].geometry.rounds[0].queries -= 1),
        ("the trace's final query count", |key| key.slots[2].geometry.final_queries += 1),
    ];
    for (what, f) in alter {
        let mut key = k.vk.clone();
        f(&mut key);
        let altered: Keys<BinaryWhir<PerRole>> = Keys { pk: key.clone(), vk: key.clone(), layout: k.layout.clone() };
        let verdict = catch_unwind(AssertUnwindSafe(|| conformance::verify(&altered, &instance.pre, &narg)));
        assert!(matches!(verdict, Ok(Err(_))), "{what}: the verifier did not refuse cleanly");
        let bytes = BinaryWhir::<PerRole>::encode(&instance.pre[0].1).unwrap();
        assert!(matches!(BinaryWhir::<PerRole>::decode(&key, p.id, &bytes), Err(PcsError::NotAdmitted(_))), "{what}: decoded");
        let (again, pre) = conformance::instance(&k, 0xA1);
        let proved = catch_unwind(AssertUnwindSafe(|| conformance::prove(&altered, &again, pre, conformance::Lie::None)));
        assert!(matches!(proved, Ok(Err(_))), "{what}: the prover did not refuse cleanly");
    }
}

/// A precommitment whose prover data is a tree of another rate under a relabelled commitment (a rate-1/4 tree of
/// trusted advice presented as a rate-1/16 commitment, with its root and an OOD sample recomputed for that root under
/// the rate-1/16 domain) is consistent in its bytes, so it decodes; the prover's check before the transcript refuses it
/// on the tree's shape, not the opening's Merkle queries.
#[test]
fn per_role_refuses_relabelled_precommitment_data() {
    let [_, t, g] = j10_1(15, 15, LOG);
    let proof: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![t, g]).unwrap(), &scratch());
    let quarter: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![t]).unwrap(), &scratch());
    let words = conformance::carriers(15, 0x5E);
    let (q_commitment, mut q_data) = BinaryWhir::<Quarter>::commit(&quarter.pk, SlotInput::new(t.id, Carriers::Borrowed(&words))).unwrap();
    let slot = proof.pk.slot(t.id).unwrap();
    let z = precommitment_point(slot, &q_commitment.root).unwrap();
    let answer = words_value(q_data.data.table(0).poly(0).into_slice(), &z);
    let ood = Some(Ood { z, answer });
    q_data.ood = ood.clone();
    let relabelled = WhirCommitment { log_inv_rate: slot.geometry.profile.log_inv_rate as u8, ood, ..q_commitment };
    let bytes = BinaryWhir::<PerRole>::encode(&relabelled).unwrap();
    assert_eq!(BinaryWhir::<PerRole>::decode(&proof.vk, t.id, &bytes).unwrap(), relabelled, "the relabelled bytes are consistent");
    let pre = crate::pcs::Precommitment::<BinaryWhir<PerRole>> { slot: t.id, commitment: relabelled, data: q_data };
    match BinaryWhir::<PerRole>::check_precommitment(&proof.pk, &pre) {
        Err(PcsError::Witness(why)) => assert!(why.contains("tree is not its row's shape"), "{why}"),
        other => panic!("relabelled rate-1/4 data at the per-role prover: {:?}", other.map(|_| ())),
    }
}


/// The certified-row cache is keyed by the whole profile: a parameter set that reuses rate 1/4's tag with other pins
/// is refused, its keys included, whether the cache already holds rate 1/4's row (warm) or not (cold).
#[test]
fn per_role_row_cache_is_keyed_by_the_whole_profile() {
    struct Drifted;
    impl WhirProfile for Drifted {
        const PROFILE: Profile = Profile { pinned: &[(121, 16), (59, 16), (33, 16), (23, 16), (18, 14), (15, 11), (12, 16)], ..Profile::QUARTER };
    }
    // An odd size no other test uses, so the first check runs on a cold cache.
    let layout = Layout::trace(31);
    let quarter = BinaryWhir::<Quarter>::verifier_key(&BinaryWhir::<Quarter>::params(&layout).unwrap(), &KeyEnv { scratch: &scratch() }).unwrap();
    assert!(check_key::<Drifted>(&quarter).is_err(), "cold: rate 1/4's key under a same-tag profile");
    check_key::<Quarter>(&quarter).unwrap();
    assert!(check_key::<Drifted>(&quarter).is_err(), "warm: rate 1/4's key under a same-tag profile");
    assert!(BinaryWhir::<Drifted>::params(&layout).is_err());
}

/// The precommitment check reads the prover data's source words as well as the tree: rate 1/4 at 2^17 carriers and
/// rate 1/16 at 2^15 commit matrices of the same shape (2^14 rows of 64 words, 15 layers), so rate-1/4 data of a 2^17
/// slot relabelled as a 2^15 rate-1/16 commitment is refused on its word count, not inside the opening.
#[test]
fn per_role_refuses_relabelled_data_of_an_equal_shape() {
    let [_, t, g] = j10_1(15, 15, LOG);
    let proof: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![t, g]).unwrap(), &scratch());
    let big = SlotSpec { log_carriers: 17, ..t };
    let quarter: Keys<BinaryWhir<Quarter>> = Keys::new(Layout::new(vec![big]).unwrap(), &scratch());
    let words = conformance::carriers(17, 0x17);
    let (q_commitment, mut q_data) = BinaryWhir::<Quarter>::commit(&quarter.pk, SlotInput::new(t.id, Carriers::Borrowed(&words))).unwrap();
    let slot = proof.pk.slot(t.id).unwrap();
    assert_eq!(codeword_shape(&slot.geometry), codeword_shape(&quarter.pk.slot(t.id).unwrap().geometry), "the same committed shape");
    let ood = Some(Ood { z: precommitment_point(slot, &q_commitment.root).unwrap(), answer: EF::ONE });
    q_data.ood = ood.clone();
    let relabelled = WhirCommitment { log: 15, log_inv_rate: slot.geometry.profile.log_inv_rate as u8, ood, ..q_commitment };
    let bytes = BinaryWhir::<PerRole>::encode(&relabelled).unwrap();
    assert_eq!(BinaryWhir::<PerRole>::decode(&proof.vk, t.id, &bytes).unwrap(), relabelled, "the relabelled bytes are consistent");
    let pre = crate::pcs::Precommitment::<BinaryWhir<PerRole>> { slot: t.id, commitment: relabelled, data: q_data };
    match BinaryWhir::<PerRole>::check_precommitment(&proof.pk, &pre) {
        Err(PcsError::Witness(why)) => assert!(why.contains("source words are not its row's size"), "{why}"),
        other => panic!("equal-shape relabelled data at the per-role prover: {:?}", other.map(|_| ())),
    }
}

/// Malformed precommitment handles are refused by the check before the transcript, not inside the opening: a kept
/// handle whose codeword was taken out of its tree, and a released handle that still holds its codeword.
#[test]
fn per_role_refuses_malformed_precommitment_handles() {
    let [_, t, g] = j10_1(15, 15, LOG);
    let proof: Keys<BinaryWhir<PerRole>> = Keys::new(Layout::new(vec![t, g]).unwrap(), &scratch());
    let words = conformance::carriers(15, 0x4D);
    let commit = || BinaryWhir::<PerRole>::commit(&proof.pk, SlotInput::new(t.id, Carriers::Borrowed(&words))).unwrap();
    let check = |commitment: WhirCommitment, data: WhirData| {
        BinaryWhir::<PerRole>::check_precommitment(&proof.pk, &crate::pcs::Precommitment { slot: t.id, commitment, data })
    };
    let (commitment, data) = commit();
    check(commitment, data).expect("the honest precommitment");
    let (commitment, mut data) = commit();
    let _ = std::sync::Arc::get_mut(&mut data.data.merkle_data).unwrap().take_leaves();
    assert!(matches!(check(commitment, data), Err(PcsError::Witness(_))), "a kept handle without its codeword");
    let (commitment, mut data) = commit();
    data.released = true;
    assert!(matches!(check(commitment, data), Err(PcsError::Witness(_))), "a released handle that still holds its codeword");
}

/// On a layout with no precommitted slot the prover checks its key too: under per-role rates, a rate-1/16 key and a key
/// whose trace row was altered (its word count) are refused at the commitment, before any transcript byte. A parameter
/// object of another set cannot make the identity or the site table another set's: both are derived again from the
/// layout (`sites_and_identity_follow_the_layout`), so rate 1/4's parameters give the per-role set's.
#[test]
fn per_role_trace_only_prover_and_params_refuse_another_sets_rows() {
    let layout = Layout::trace(LOG);
    let k = keys::<PerRole>();
    let sixteenth = BinaryWhir::<Sixteenth>::verifier_key(&BinaryWhir::<Sixteenth>::params(&layout).unwrap(), &KeyEnv { scratch: &scratch() }).unwrap();
    let mut altered = k.pk.clone();
    altered.slots[0].geometry.words_log += 1;
    for (what, key) in [("a rate-1/16 key", sixteenth), ("an altered words_log", altered)] {
        let bad: Keys<BinaryWhir<PerRole>> = Keys { pk: key.clone(), vk: key, layout: layout.clone() };
        let (instance, pre) = conformance::instance(&k, 0x6E);
        let proved = catch_unwind(AssertUnwindSafe(|| conformance::prove(&bad, &instance, pre, conformance::Lie::None)));
        assert!(matches!(proved, Ok(Err(_))), "{what}: the trace-only prover did not refuse cleanly");
        let words = conformance::carriers(LOG, 1);
        assert!(matches!(BinaryWhir::<PerRole>::commit(&bad.pk, SlotInput::new(crate::pcs::TRACE, Carriers::Borrowed(&words))), Err(PcsError::NotAdmitted(_))), "{what}");
    }
    let [_, t, g] = j10_1(15, 15, LOG);
    let quarter_params = BinaryWhir::<Quarter>::params(&Layout::new(vec![t, g]).unwrap()).unwrap();
    let per_role_params = BinaryWhir::<PerRole>::params(&quarter_params.layout).unwrap();
    let env = KeyEnv { scratch: &scratch() };
    let identity = BinaryWhir::<PerRole>::identity(&quarter_params).unwrap();
    assert_eq!(identity, BinaryWhir::<PerRole>::identity(&per_role_params).unwrap(), "rate 1/4's parameters under per-role rates: identity");
    assert_ne!(identity, BinaryWhir::<Quarter>::identity(&quarter_params).unwrap(), "not rate 1/4's identity");
    assert!(
        BinaryWhir::<PerRole>::sites(&quarter_params, &env).unwrap() == BinaryWhir::<PerRole>::sites(&per_role_params, &env).unwrap(),
        "rate 1/4's parameters under per-role rates: sites"
    );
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
