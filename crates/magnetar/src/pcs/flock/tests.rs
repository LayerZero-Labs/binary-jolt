//! Flock proof verification with altered openings and precommitted slots.

use super::params::{LOG_MAX, LOG_MIN};
use super::schedule::{self, MsgKind, Op};
use super::*;
use crate::pcs::conformance::{self, bit_mle, carriers, Keys};
use crate::protocol::{jt, ProverTr, VerifierTr};

/// The smallest rows: tests run at 2^15 and 2^16 carriers (m = 22, 23).
const LOG: u32 = 15;

#[test]
fn binding_evaluations_match_dense_for_constant_and_sparse_groups() {
    let words: Vec<_> = (0..8192).map(|i| match (i / 16) % 4 {
        0 => 0,
        1 => u128::MAX,
        2 => 1 << (i % 128),
        _ => (i as u128 + 1).pow(5),
    }).collect();
    let point = |shift: u32| (0..13).map(|i| K::from_raw((i as u128 + 99).rotate_left(shift * i))).collect::<Vec<_>>();
    let (a, b) = (point(2), point(3));
    let eval = |p: &[K]| crate::field::eq::eq_table(p).iter().zip(&words).fold(zero(), |v, (&w, &x)| v + w * K::from_raw(x));
    assert_eq!(p_hat(&Carriers::Borrowed(&words), &a, &b).unwrap(), [eval(&a), eval(&b)]);
}

fn scratch(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("magnetar-flock-{}-{name}", std::process::id()))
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

/// The byte range of every op and hint in an honest NARG: (what, start, end).
fn narg_map<B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>>(key: &FlockKey, words: &[u128]) -> (Vec<u8>, Vec<(String, usize, usize)>) {
    narg_map_with_l0::<B>(key, words, false)
}

fn narg_map_with_l0<B: Pcs<Commitment = FlockCommitment, ProverData = FlockData, ProverKey = FlockKey>>(key: &FlockKey, words: &[u128], defer: bool) -> (Vec<u8>, Vec<(String, usize, usize)>) {
    let row = key.params.row(TRACE).unwrap();
    let mut ch = jt::prover(b"mutations");
    let (commitment, mut data) = B::commit(key, SlotInput::new(TRACE, Carriers::Borrowed(words))).unwrap();
    if defer {
        drop(std::mem::take(&mut data.flock.codeword));
    }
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

#[test]
fn deferred_l0_proof_matches_the_retained_codeword() {
    let key = key_of::<FlockSlim>(LOG);
    let count = 1usize << LOG;
    let pattern = |i: usize| (i as u128 + 7).pow(5);
    for words in [(0..count).map(|i| pattern((i >> 9) ^ (i % 7))).collect::<Vec<_>>(), carriers(LOG, 1033)] {
        let dense = narg_map_with_l0::<FlockSlim>(&key, &words, false).0;
        let delayed = narg_map_with_l0::<FlockSlim>(&key, &words, true).0;
        assert_eq!(dense, delayed);
        verify_once::<FlockSlim>(&key, &delayed, b"mutations").unwrap();
    }
}

fn leb128_len(bytes: &[u8]) -> usize {
    bytes.iter().position(|b| b & 0x80 == 0).expect("a LEB128 nonce") + 1
}

// ---------------------------------------------------------------------------------------------------------------
// Position and token binding of the level openings (flock review follow-up m1: its probes, adopted). J1-f2's vacuity
// detector flips hint bytes, so it cannot see a Merkle check that ignores the queried position (J1-f3: a path for
// leaf 3 accepted when leaf 0 was asked) or the token's data (the cap taken from the commitment instead); these can.
// ---------------------------------------------------------------------------------------------------------------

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

/// The certified rows are pinned (J3's small program and advice slots down to 2^15 carriers, up to 2^31): every
/// profile's row descriptor (the Ligerito TOML the prover and verifier are built from, plus magnetar's line) hashes to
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

/// J3's per-run accounting: the sites that share a squeeze run add their errors in it, and every run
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
        let slot = crate::zkvm::statement::digest_framed(
            b"magnetar/pcs/flock/precommitted-slot-v2",
            &[&[BackendId::Ligerito as u8], kind.name().as_bytes(), format!("{role:?}").as_bytes(), &row.log_carriers.to_le_bytes(), &descriptor],
        );
        let mut ch = jt::P::new(jolt_transcript::prover_transcript::<jolt_transcript::Keccak>(
            &jt::PRECOMMITMENT_SESSION,
            &jolt_transcript::BytesMsg(PRECOMMITMENT_OOD),
        ));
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
