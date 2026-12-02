//! The conformance suite every PCS backend passes, generic over [`Pcs`]
//! and independent of the backend's own tests. It drives the backend through the seam ([`seam::prove_slots`],
//! [`seam::verify_slots`]) with a test PIOP whose claims are checked against an independent evaluator of G~
//! ([`bit_mle`]), and checks:
//!
//! - **encodings:** `decode(encode(c))` encodes to the same bytes; a truncated or extended encoding, or one for
//!   another slot, is rejected;
//! - **invariance:** on every slot, the commitment of the same carriers is the same, owned, lent or read by range in
//!   chunks of any size, under any [`ShardPlan`] and with or without [`ConstantRun`] hints;
//! - **absorption:** `send_commitment` absorbs the commitment: two different commitments sent on identical fresh
//!   transcripts give different next challenges (a commitment sent as a hint would not);
//! - **openings:** an honest proof verifies and returns the PIOP's claims, in layout order, with no hint against a
//!   forged token (data never absorbed; such a token exists only in tests) and no hint read with a check that also
//!   accepts a mutation of the hint (`channel::vacuous_checks`);
//! - **rejections**, all without a panic: a false value, a moved point, a valid opening at other positions (the
//!   prover's `challenge_positions` with one bit flipped, once per bit of the domain, the prover required to answer
//!   them; a backend that derives its positions otherwise tests this itself),
//!   another precommitment (under the true statement too: the seam binds precommitments itself), a truncated or
//!   extended NARG (exact EOF), flipped bytes anywhere in the NARG, and (with two per-proof slots of one size) the
//!   commitments swapped;
//! - **site table:** non-empty, every site at 2^-128 per query.

use super::seam::{self, PiopOutput};
use super::*;
use crate::field::eq::eq_table;
use crate::protocol::{zero, ProverTr, VerifierTr};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Deterministic pseudo-random carriers (xorshift), with a constant tail from 3/4 of the slot on: the halted rows'
/// shape, which [`ConstantRun`] describes.
pub(crate) fn carriers(log: u32, seed: u64) -> Vec<u128> {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let len = 1usize << log;
    let live = len - len / 4;
    let tail = (u128::from(next()) << 64) | u128::from(next());
    (0..len).map(|i| if i < live { (u128::from(next()) << 64) | u128::from(next()) } else { tail }).collect()
}

/// The constant tail of [`carriers`].
fn tail_runs(words: &[u128]) -> Vec<ConstantRun> {
    let live = words.len() - words.len() / 4;
    vec![ConstantRun { first: live, len: words.len() - live, value: words[live] }]
}

/// G~(point) for the bits of `words` (bit j of carrier w at G index 128 w + j), from the definition: the eq table of
/// the 7 bit coordinates summed over each carrier's set bits, weighted by the eq table of the carrier coordinates.
pub(crate) fn bit_mle(words: &[u128], point: &[K]) -> K {
    assert_eq!(1usize << (point.len() - 7), words.len(), "a point of 7 + log2 N coordinates");
    let (low, high) = (eq_table(&point[..7]), eq_table(&point[7..]));
    words.iter().zip(&high).fold(zero(), |acc, (&w, &e)| {
        let mut bits = zero();
        let mut rest = w;
        while rest != 0 {
            bits += low[rest.trailing_zeros() as usize];
            rest &= rest - 1;
        }
        acc + e * bits
    })
}

/// A source that packs on demand: every read is served in pieces of `chunk` carriers, as a packer would.
struct Chunked<'a> {
    words: &'a [u128],
    chunk: usize,
}

impl CarrierSource for Chunked<'_> {
    fn len(&self) -> usize {
        self.words.len()
    }
    fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
        let end = first.checked_add(out.len()).filter(|&end| end <= self.words.len());
        let end = end.ok_or(PcsError::Witness("read past the source".into()))?;
        for (i, piece) in out.chunks_mut(self.chunk).enumerate() {
            let at = first + i * self.chunk;
            piece.copy_from_slice(&self.words[at..(at + piece.len()).min(end)]);
        }
        Ok(())
    }
}

/// [`Carriers::into_vec`] gives the carriers in order however they come, at every length around its read chunk of
/// 2^16 carriers, on a pool of one worker and of several; it reads an empty source not at all, and passes a source's
/// error on.
#[test]
fn into_vec_gives_the_carriers_in_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const CHUNK: usize = 1 << 16;
    /// Counts its reads.
    struct Counted<'a>(Chunked<'a>, AtomicUsize);
    impl CarrierSource for Counted<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.read(first, out)
        }
    }
    /// Fails on the read that ends the source, an in-bounds read.
    struct FailsAtTheEnd(usize);
    impl CarrierSource for FailsAtTheEnd {
        fn len(&self) -> usize {
            self.0
        }
        fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
            if first + out.len() == self.0 {
                return Err(PcsError::Witness("the last read".into()));
            }
            out.fill(0);
            Ok(())
        }
    }
    // Every carrier distinct and naming its index, so a misplaced one shows.
    let all: Vec<u128> = (0..4 * CHUNK as u128).map(|i| (i << 64) | (i * 0x9E37_79B9 + 1)).collect();
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        pool.install(|| {
            for len in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 4 * CHUNK - 5] {
                let words = &all[..len];
                let at = format!("{len} carriers, {workers} workers");
                assert_eq!(Carriers::Owned(words.to_vec()).into_vec().unwrap(), words, "owned, {at}");
                assert_eq!(Carriers::Borrowed(words).into_vec().unwrap(), words, "lent, {at}");
                for piece in [7, 1 << 9, 1 << 17] {
                    let source = Counted(Chunked { words, chunk: piece }, AtomicUsize::new(0));
                    assert_eq!(Carriers::Ranged(&source).into_vec().unwrap(), words, "ranged in pieces of {piece}, {at}");
                    assert_eq!(source.1.load(Ordering::Relaxed), len.div_ceil(CHUNK), "reads, {at}");
                }
                if len > 0 {
                    let err = Carriers::Ranged(&FailsAtTheEnd(len)).into_vec().unwrap_err();
                    assert!(matches!(&err, PcsError::Witness(m) if m == "the last read"), "{err:?}, {at}");
                }
            }
        });
    }
}

/// A backend's keys for one layout.
pub(crate) struct Keys<B: Pcs> {
    pub layout: Layout,
    pub pk: B::ProverKey,
    pub vk: B::VerifierKey,
}

impl<B: Pcs> Keys<B> {
    pub fn new(layout: Layout, scratch: &std::path::Path) -> Self {
        let params = B::params(&layout).expect("the layout is admitted");
        let env = KeyEnv { scratch };
        // The Akita family's key generation runs on the prover's pool (crate::runtime::workers; the others run no rayon work).
        let sites: &[&str] = if B::ID == BackendId::Akita { &["pcs::akita::prover_key", "pcs::akita::verifier_key"] } else { &[] };
        let (pk, vk) = crate::runtime::workers::pins::on_the_pool(sites, || (B::prover_key(&params, &env).unwrap(), B::verifier_key(&params, &env).unwrap()));
        let identity = B::identity(&params).unwrap();
        let sites = sites_json(&B::sites(&params, &env).expect("a site table"));
        assert!(sites["site_count"].as_u64().unwrap() > 0, "a site table with sites");
        assert!(sites["meets_target"] == true, "every site at 2^-128 per query");
        assert_eq!((pk.layout(), vk.layout()), (layout.clone(), layout.clone()), "the keys' layout");
        assert_eq!((pk.identity(), vk.identity()), (identity, identity), "the keys bind the parameters' identity");
        Keys { layout, pk, vk }
    }
}

/// A Jolt guest that fits every registered backend's trace slot.
pub(crate) fn frontend_fixture<B: Pcs>() -> crate::zkvm::prover::inputs::ProverInputs {
    let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests/fibonacci");
    crate::zkvm::prover::inputs::guest_parts::<B>(&guest, None).expect("assemble fibonacci")
}

/// The suite on one layout: everything but [`swapped_commitments`], which needs two per-proof slots of one size.
pub(crate) fn suite<B: Pcs>(keys: &Keys<B>) {
    encodings(keys);
    invariance(keys);
    commitments_are_absorbed(keys);
    openings(keys);
}

/// Every registered backend passes the suite on its smallest certified trace-only layout.
#[test]
fn every_registered_backend_passes_the_suite() {
    struct Suite;
    impl WithBackend for Suite {
        type Output = ();
        fn run<B: Pcs>(self) {
            let log = (1..=MAX_LOG_CARRIERS).find(|&log| B::params(&Layout::trace(log)).is_ok()).expect("a trace row");
            suite(&Keys::<B>::new(Layout::trace(log), &std::env::temp_dir()));
        }
    }
    for id in BackendId::built() {
        dispatch(id, Suite);
    }
}

/// Encode, decode and the rejection of non-canonical bytes, on every slot.
pub(crate) fn encodings<B: Pcs>(keys: &Keys<B>) {
    for (i, spec) in keys.layout.slots().iter().enumerate() {
        let words = carriers(spec.log_carriers, 0xE1 + i as u64);
        let (commitment, _) = B::commit(&keys.pk, SlotInput::new(spec.id, Carriers::Borrowed(&words))).unwrap();
        let bytes = B::encode(&commitment).unwrap();
        let decoded = B::decode(&keys.vk, spec.id, &bytes).expect("decodes");
        assert_eq!(B::encode(&decoded).unwrap(), bytes, "slot {}: round trip", spec.id.0);
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(B::decode(&keys.vk, spec.id, &longer).is_err(), "slot {}: a trailing byte", spec.id.0);
        assert!(B::decode(&keys.vk, spec.id, &bytes[..bytes.len() - 1]).is_err(), "slot {}: truncated", spec.id.0);
        assert!(B::decode(&keys.vk, spec.id, &[]).is_err(), "slot {}: empty", spec.id.0);
        let absent = SlotId(0xfe);
        assert!(keys.layout.slot(absent).is_none() && B::decode(&keys.vk, absent, &bytes).is_err());
        for other in keys.layout.slots().iter().filter(|o| o.log_carriers != spec.log_carriers) {
            assert!(B::decode(&keys.vk, other.id, &bytes).is_err(), "slot {}'s commitment as slot {}", spec.id.0, other.id.0);
        }
    }
}

/// The commitment depends only on the carriers: not on their form, the read chunking, the shard plan or the hints.
pub(crate) fn invariance<B: Pcs>(keys: &Keys<B>) {
    for spec in keys.layout.slots() {
        invariance_of_slot(keys, *spec);
    }
}

fn invariance_of_slot<B: Pcs>(keys: &Keys<B>, spec: SlotSpec) {
    let words = carriers(spec.log_carriers, 0x1A7 + u64::from(spec.id.0));
    let encode = |input: SlotInput<'_>| B::encode(&B::commit(&keys.pk, input).unwrap().0).unwrap();
    let reference = encode(SlotInput::new(spec.id, Carriers::Owned(words.clone())));
    assert_eq!(encode(SlotInput::new(spec.id, Carriers::Borrowed(&words))), reference, "lent");
    for chunk in [1, 7, 1 << 9] {
        let source = Chunked { words: &words, chunk };
        for log_shards in [0, 1, 3] {
            let input = SlotInput { slot: spec.id, carriers: Carriers::Ranged(&source), runs: Vec::new(), shards: ShardPlan { log_shards } };
            assert_eq!(encode(input), reference, "chunk {chunk}, 2^{log_shards} shards");
        }
    }
    let hinted = SlotInput { slot: spec.id, carriers: Carriers::Borrowed(&words), runs: tail_runs(&words), shards: ShardPlan { log_shards: 1 } };
    assert_eq!(encode(hinted), reference, "constant-run hints");
    let mut other = words.clone();
    other[words.len() / 3] ^= 1 << 77;
    assert_ne!(encode(SlotInput::new(spec.id, Carriers::Owned(other))), reference, "one bit of another carrier");
    // A source of the wrong length is the prover's error, never a commitment.
    let short = &words[..words.len() / 2];
    assert!(B::commit(&keys.pk, SlotInput::new(spec.id, Carriers::Borrowed(short))).is_err());
}

/// `send_commitment` absorbs the commitment, on every per-proof slot: the commitments of two carrier sets, sent on
/// identical fresh transcripts (with the carriers lent, as the seam passes them), give different next challenges.
pub(crate) fn commitments_are_absorbed<B: Pcs>(keys: &Keys<B>) {
    for spec in keys.layout.slots().iter().filter(|s| s.lifetime == Lifetime::Proof) {
        let next_challenge = |seed: u64| {
            let words = carriers(spec.log_carriers, seed);
            let lent = Carriers::Borrowed(&words);
            let (commitment, mut data) = B::commit(&keys.pk, SlotInput::new(spec.id, Carriers::Borrowed(&words))).unwrap();
            let mut ch = crate::protocol::jt::prover(b"magnetar-pcs/conformance/absorption");
            B::send_commitment(&keys.pk, &mut ch, &commitment, &mut data, Some(&lent)).unwrap();
            ch.challenges(2)
        };
        assert_ne!(next_challenge(0xAB5), next_challenge(0xAB6), "slot {}: the commitment is not absorbed", spec.id.0);
    }
}

/// How the test PIOP's prover lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Lie {
    None,
    /// v + 1 on the first slot.
    Value,
    /// On the last slot, the value at a point with one coordinate moved, sent for the squeezed point and opened at
    /// the moved one: true where the prover opens it, false where the verifier checks it.
    Point,
}

/// The data of one proof: per slot its carriers; the precommitted slots committed ahead.
pub(crate) struct Instance<B: Pcs> {
    pub words: Vec<(SlotId, Vec<u128>)>,
    pub pre: Vec<(SlotId, B::Commitment)>,
}

/// Commit the slots made before the proof (Trusted, Preprocessed) and choose every slot's carriers.
pub(crate) fn instance<B: Pcs>(keys: &Keys<B>, seed: u64) -> (Instance<B>, Vec<Precommitment<B>>) {
    let mut words = Vec::new();
    let (mut pre, mut data) = (Vec::new(), Vec::new());
    for (i, spec) in keys.layout.slots().iter().enumerate() {
        let w = carriers(spec.log_carriers, seed + 31 * i as u64);
        if spec.lifetime != Lifetime::Proof {
            let (commitment, prover_data) = B::commit(&keys.pk, SlotInput::new(spec.id, Carriers::Borrowed(&w))).unwrap();
            pre.push((spec.id, commitment.clone()));
            data.push(Precommitment { slot: spec.id, commitment, data: prover_data });
        }
        words.push((spec.id, w));
    }
    (Instance { words, pre }, data)
}

/// The statement of the test proofs. It does not name the precommitments: the seam binds them itself.
const STATEMENT: &[u8] = b"magnetar-pcs/conformance";

/// One proof: commit the per-proof slots, then a PIOP that squeezes each slot's point and sends its value, then the
/// opening. Lies as told. Returns the NARG string or the prover's refusal.
pub(crate) fn prove<B: Pcs>(keys: &Keys<B>, instance: &Instance<B>, pre: Vec<Precommitment<B>>, lie: Lie) -> PcsResult<Vec<u8>> {
    let ch = crate::protocol::jt::prover(STATEMENT);
    let inputs: Vec<SlotInput<'_>> = keys
        .layout
        .slots()
        .iter()
        .filter(|s| s.lifetime == Lifetime::Proof)
        .map(|s| {
            let words = &instance.words.iter().find(|(id, _)| *id == s.id).unwrap().1;
            SlotInput::new(s.id, Carriers::Borrowed(words))
        })
        .collect();
    let last = keys.layout.slots().len() - 1;
    let result = seam::prove_slots::<B>(&keys.pk, ch, inputs, pre, |p, preparations| {
        for job in preparations {
            job();
        }
        let mut claims = Vec::new();
        for (i, spec) in keys.layout.slots().iter().enumerate() {
            let words = &instance.words.iter().find(|(id, _)| *id == spec.id).unwrap().1;
            let mut point = p.challenges(7 + spec.log_carriers as usize);
            if lie == Lie::Point && i == last {
                point[3] += crate::protocol::one();
            }
            let mut value = bit_mle(words, &point);
            if lie == Lie::Value && i == 0 {
                value += crate::protocol::one();
            }
            p.send(&[value]);
            claims.push(BitClaim { slot: spec.id, point, value });
        }
        claims.reverse(); // the seam orders them
        let carriers = instance.words.iter().map(|(id, w)| (*id, Carriers::Borrowed(w.as_slice()))).collect();
        Ok(PiopOutput { claims, carriers })
    });
    result.map(|(narg, _, _)| narg).map_err(|e| PcsError::Witness(e.to_string()))
}

/// The verifier of [`prove`]: Ok with the claims in layout order, or the rejection. A panic fails the test.
pub(crate) fn verify<B: Pcs>(keys: &Keys<B>, pre: &[(SlotId, B::Commitment)], narg: &[u8]) -> Result<Vec<BitClaim>> {
    let run = || {
        let ch = crate::protocol::jt::verifier(STATEMENT, narg);
        let piop = |v: &mut VerifierChannel<'_>| -> Result<Vec<BitClaim>> {
            let mut claims = Vec::new();
            for spec in keys.layout.slots() {
                let point = v.challenges(7 + spec.log_carriers as usize);
                let value = v.recv(1).map_err(|e| format!("{e:?}"))?[0];
                claims.push(BitClaim { slot: spec.id, point, value });
            }
            Ok(claims)
        };
        seam::verify_slots::<B>(&keys.vk, ch, pre.to_vec(), piop).map(|(claims, _)| claims)
    };
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(result) => result,
        Err(_) => panic!("the verifier panicked on a NARG of {} bytes", narg.len()),
    }
}

/// Honest proofs verify; every lie and every malformed NARG is rejected without a panic.
pub(crate) fn openings<B: Pcs>(keys: &Keys<B>) {
    let (instance, pre) = instance(keys, 0x0BE);
    let (forged, vacuous) = (super::channel::forged_hints(), super::channel::vacuous_checks());
    let narg = prove(keys, &instance, pre, Lie::None).expect("an honest proof");
    let claims = verify(keys, &instance.pre, &narg).expect("the honest proof verifies");
    assert_eq!(super::channel::forged_hints(), forged, "hints against a forged token (data never absorbed)");
    assert_eq!(super::channel::vacuous_checks(), vacuous, "a hint check that also accepts a mutated hint");
    let order: Vec<SlotId> = keys.layout.slots().iter().map(|s| s.id).collect();
    assert_eq!(claims.iter().map(|c| c.slot).collect::<Vec<_>>(), order, "claims in layout order");
    for claim in &claims {
        let words = &instance.words.iter().find(|(id, _)| *id == claim.slot).unwrap().1;
        assert_eq!(bit_mle(words, &claim.point), claim.value, "slot {}: the claim is true", claim.slot.0);
    }

    // Lies: the prover refuses, or the verifier rejects.
    for lie in [Lie::Value, Lie::Point] {
        let (instance, pre) = self::instance(keys, 0x0BE);
        if let Ok(bad) = prove(keys, &instance, pre, lie) {
            assert!(verify(keys, &instance.pre, &bad).is_err(), "{lie:?} accepted");
        }
    }

    // A valid opening at other positions: the prover answers its queries at positions with one bit flipped, the
    // verifier's positions unchanged. A backend that draws its positions with `challenge_positions` must reject it (a
    // check that ignores the queried position, which the vacuity detector cannot see); one that derives them
    // otherwise has its own position tamper test in its merge gate.
    // One run per bit of the largest query domain, that bit of every position flipped.
    let mut bit = 0;
    loop {
        let (instance, pre) = self::instance(keys, 0x0BE);
        let (moved, draws, largest) =
            super::channel::with_prover_position_bit_flipped(bit, || prove(keys, &instance, pre, Lie::None));
        if draws > 0 {
            // The prover must answer the moved positions (f4-n2): a refusal would leave the verifier untested.
            let bad = moved.expect("the prover answers its moved positions, so the tamper reaches the verifier");
            assert!(verify(keys, &instance.pre, &bad).is_err(), "a valid opening at positions with bit {bit} flipped accepted");
        }
        bit += 1;
        if bit >= largest {
            break;
        }
    }

    // Exact EOF and flipped bytes anywhere.
    let mut longer = narg.clone();
    longer.push(0);
    assert!(verify(keys, &instance.pre, &longer).is_err(), "a trailing byte");
    for cut in [0, 1, narg.len() / 3, narg.len() / 2, narg.len() - 1] {
        assert!(verify(keys, &instance.pre, &narg[..cut]).is_err(), "truncated at {cut}");
    }
    let step = (narg.len() / 97).max(1);
    for at in (0..narg.len()).step_by(step).chain([narg.len() - 1]) {
        let mut bad = narg.clone();
        bad[at] ^= 0x41;
        assert!(verify(keys, &instance.pre, &bad).is_err(), "byte {at} of {} flipped", narg.len());
    }

    // Another precommitment of the same slot.
    for (i, (slot, _)) in instance.pre.iter().enumerate() {
        let spec = keys.layout.slot(*slot).unwrap();
        let other = carriers(spec.log_carriers, 0xD1FF);
        let (commitment, _) = B::commit(&keys.pk, SlotInput::new(*slot, Carriers::Owned(other))).unwrap();
        let mut pre = instance.pre.clone();
        pre[i].1 = commitment;
        // The statement does not name the precommitments: the seam binds them, and the opening checks them.
        assert!(verify(keys, &pre, &narg).is_err(), "slot {}: another precommitment", slot.0);
    }
}

/// With two per-proof slots of one size, the commitment messages swapped in the NARG string are rejected.
#[cfg(feature = "pcs-akita")]
pub(crate) fn swapped_commitments<B: Pcs>(keys: &Keys<B>) {
    let proof: Vec<&SlotSpec> = keys.layout.slots().iter().filter(|s| s.lifetime == Lifetime::Proof).collect();
    assert!(proof.len() >= 2 && proof[0].log_carriers == proof[1].log_carriers, "a layout with two equal per-proof slots");
    let (instance, pre) = instance(keys, 0x5A7);
    let narg = prove(keys, &instance, pre, Lie::None).unwrap();
    assert!(verify(keys, &instance.pre, &narg).is_ok());
    // The commitment messages are the NARG's prefix; find their lengths by sending them on a fresh transcript.
    let lengths: Vec<usize> = proof
        .iter()
        .map(|spec| {
            let words = &instance.words.iter().find(|(id, _)| *id == spec.id).unwrap().1;
            let (commitment, mut data) = B::commit(&keys.pk, SlotInput::new(spec.id, Carriers::Borrowed(words))).unwrap();
            let mut ch = crate::protocol::jt::prover(b"length");
            B::send_commitment(&keys.pk, &mut ch, &commitment, &mut data, Some(&Carriers::Borrowed(words))).unwrap();
            ch.narg().len()
        })
        .collect();
    let (a, b) = (lengths[0], lengths[1]);
    let mut swapped = narg[a..a + b].to_vec();
    swapped.extend_from_slice(&narg[..a]);
    swapped.extend_from_slice(&narg[a + b..]);
    assert_ne!(swapped, narg);
    assert!(verify(keys, &instance.pre, &swapped).is_err(), "swapped commitments accepted");
}
