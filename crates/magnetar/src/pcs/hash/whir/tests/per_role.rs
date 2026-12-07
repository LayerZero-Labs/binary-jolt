//! WHIR's per-role parameter set (`BinaryWhir<PerRole>`): rates by role, the precommitments it accepts and refuses,
//! its sites, known-answer transcripts and the opening regions of a multi-slot proof.

use super::*;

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
        assert_eq!((bytes[0], bytes[1], bytes[3]), (0x58, role_code(spec.role), 2), "slot {}: a rate-1/4 precommitment", spec.id.0);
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
        conformance::suite(&k);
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

/// The keep-mode cache: the program and trusted advice committed once ([`crate::zkvm::prover::slots::PrecommitmentCache`],
/// under their one-slot layouts, as key generation and the advice provider make them), then proofs of [P, T, G] from
/// them. Each proof gets its own handle (a shallow copy). The second proof has another trace (one carrier changed)
/// under the same C_P, C_T and caches: both verify against the cached commitments, and each carries its own trace
/// root. A third proof of the first instance from the same caches is the first byte for byte, and the cached encodings
/// are what the proof's key commits.
#[test]
fn per_role_two_proofs_from_one_precommitment_cache() {
    use crate::zkvm::prover::slots::PrecommitmentCache;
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
        conformance::verify(&k, &instance.pre, &narg).expect("the known-answer proof verifies");
        got.push(format!("{} ({} bytes)", hex(&sha2::Sha256::digest(&narg)), narg.len()));
    }
    assert_eq!(got, PER_ROLE_TRANSCRIPTS, "the per-role known answers");
}

/// [G]'s NARG, then C_P's and C_T's encodings and [P, T, G]'s NARG (SHA-256).
const PER_ROLE_TRANSCRIPTS: [&str; 4] = [
    "8850794f7872d1ab710ef338a2622c2e401c9a68b6ae635574287a277042cf4c (230268 bytes)",
    "1d8acd56412ffe7efd91904e98e0edaf55213c8d029ef04b62c35f8bc224c45f",
    "669bfde983eae0de158c33e37793570754139fe4303a3bb44fe882357ee225f1",
    "219dfbf09ae02584473129bdaeaf364966010066dce544273cfcecd87ca5f23f (404544 bytes)",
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
    use crate::zkvm::prover::slots::{precommit, PrecommitmentCache};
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
    type Alter = (&'static str, fn(&mut WhirKey));
    let alter: [Alter; 3] = [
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

/// All three slots take the indexed path, including the rate-1/16 precommitments. Releasing
/// and restoring the slots must produce exactly the proof obtained with the kept dictionaries.
#[test]
fn indexed_precommitments_and_trace_survive_release() {
    type Backend = BinaryWhir<PerRole>;
    let specs = j10_1(15, 15, 15);
    let mut keys: Keys<Backend> = Keys::new(Layout::new(specs.to_vec()).unwrap(), &scratch());
    let mut reference = None;
    for residency in [Residency::Keep, Residency::Release] {
        keys.pk.residency = residency;
        let mut instance = conformance::Instance { words: Vec::new(), pre: Vec::new() };
        let mut pre = Vec::new();
        for spec in &specs {
            let words = (0..1usize << spec.log_carriers).map(|i| {
                (1u128 << ((i + spec.id.0 as usize) % 17)) | (1u128 << (64 + i % 4))
            }).collect::<Vec<_>>();
            let (commitment, mut data) = Backend::commit(&keys.pk, SlotInput::new(spec.id, Carriers::Borrowed(&words))).unwrap();
            if residency == Residency::Keep {
                assert!(codeword::indexed(&data.data).is_some());
            }
            if spec.lifetime == Lifetime::Proof && residency == Residency::Keep {
                let mut first = crate::protocol::jt::prover(b"indexed word reuse");
                let mut second = crate::protocol::jt::prover(b"indexed word reuse");
                Backend::send_commitment(&keys.pk, &mut first, &commitment, &mut data, None).unwrap();
                assert!(data.indexed_words);
                Backend::send_commitment(&keys.pk, &mut second, &commitment, &mut data, None).unwrap();
                assert_eq!(first.narg(), second.narg());
            }
            if spec.lifetime != Lifetime::Proof {
                instance.pre.push((spec.id, commitment.clone()));
                pre.push(crate::pcs::Precommitment { slot: spec.id, commitment, data });
            }
            instance.words.push((spec.id, words));
        }
        let proof = conformance::prove(&keys, &instance, pre, conformance::Lie::None).unwrap();
        assert!(conformance::verify(&keys, &instance.pre, &proof).is_ok());
        if let Some(kept) = &reference {
            assert_eq!(kept, &proof);
        } else {
            reference = Some(proof);
        }
    }
}
