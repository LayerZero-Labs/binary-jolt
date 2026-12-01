//! Flock proof verification with altered openings and precommitted slots.

use super::schedule::{self, MsgKind, Op};
use super::*;
use crate::pcs::conformance::{self, bit_mle, carriers, Keys};
use crate::protocol::{jt, ProverTr, VerifierTr};

/// The smallest rows: tests run at 2^15 and 2^16 carriers (m = 22, 23).
const LOG: u32 = 15;

fn scratch(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("binary-jolt-flock-{}-{name}", std::process::id()))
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
