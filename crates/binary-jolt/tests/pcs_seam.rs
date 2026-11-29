//! The base seam: the frontend's last claim G~(r_G) = v_G is Akita's width-1 word claim on the
//! committed carriers of P, read through Akita's binary-source types: same GF(2^128)
//! (x^128 + x^7 + x^2 + x + 1, bit i = coefficient of x^i), same 16-byte little-endian encoding,
//! same variable order (7 bit coordinates within a carrier, then the n+1 carrier coordinates,
//! lowest first). Evaluated with Akita's field, independently of the frontend's `mle`, and with
//! Akita's own field-switch reconstruction (the opening's public check on the carrier partials).
use akita_algebra::binary::field_switch::partial_evaluations;
use akita_algebra::binary::BinaryField128 as H;
use akita_types::binary_source::BinaryWordClaim;
use binary_jolt::protocol::{jt, K};
use binary_jolt::{exec, frontend, pcs, testkit, twist};

fn host(value: u128) -> H {
    H::from_words([value as u64, (value >> 64) as u64])
}

fn raw(value: H) -> u128 {
    let [low, high] = value.to_words();
    u128::from(low) | (u128::from(high) << 64)
}

/// Pairwise folding, low axis first, of a table of H values.
fn fold(mut values: Vec<H>, point: &[K]) -> H {
    for coordinate in point {
        let r = host(coordinate.to_raw());
        let half = values.len() / 2;
        for i in 0..half {
            values[i] = values[2 * i] + r * (values[2 * i] + values[2 * i + 1]);
        }
        values.truncate(half);
    }
    assert_eq!(values.len(), 1);
    values[0]
}

/// The bit MLE of the packed words (bit j of word w at index 128 w + j) at `point`: the 7 low
/// coordinates fold each word's bits, the rest fold the words.
fn akita_bit_mle(words: &[u128], point: &[K]) -> u128 {
    let (low, high) = point.split_at(7);
    let per_word: Vec<H> = words.iter().map(|&w| fold((0..128).map(|j| host((w >> j) & 1)).collect(), low)).collect();
    raw(fold(per_word, high))
}

#[test]
fn field_encodings_agree() {
    // Products and the reduction of x^127 * x agree between the two types.
    for (a, b) in [(1u128 << 127, 2u128), (0x87, 1 << 121), (u128::MAX, u128::MAX - 5)] {
        let product = (K::from_raw(a) * K::from_raw(b)).to_raw();
        assert_eq!(product, raw(host(a) * host(b)));
    }
    assert_eq!((K::from_raw(1 << 127) * K::from_raw(2)).to_raw(), 0x87);
}

#[test]
fn frontend_claim_is_the_akita_bit_claim_of_packed_p() {
    let n = pcs::N_MIN;
    let f = testkit::fixture(n, 0xC0FFEE);
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let public = f.public(&pm);
    let words = f.pack(&private);
    let log = pcs::log_carriers(n, f.l).unwrap();
    let count = 1usize << log;
    assert_eq!((words.len(), log), (count, n + 1));
    let wit = frontend::Witness { stages: f.stages(&private), words: &words };
    let mut p = jt::prover(b"seam");
    let claim = frontend::prove(&mut p, &public, &wit).unwrap();
    assert_eq!(claim.r_g.len(), log + 7);
    assert_eq!(akita_bit_mle(&words, &claim.r_g), claim.v_g.to_raw());
    // The reversed variable order, the carrier coordinates first, and a changed bit all disagree.
    let reversed: Vec<K> = claim.r_g.iter().rev().copied().collect();
    assert_ne!(akita_bit_mle(&words, &reversed), claim.v_g.to_raw());
    let rotated: Vec<K> = claim.r_g[7..].iter().chain(&claim.r_g[..7]).copied().collect();
    assert_ne!(akita_bit_mle(&words, &rotated), claim.v_g.to_raw());
    let mut changed = words.clone();
    changed[count - 1] ^= 1 << 77;
    assert_ne!(akita_bit_mle(&changed, &claim.r_g), claim.v_g.to_raw());

    // The admitted descriptor reads the carriers as 128 N one-bit words; Akita accepts exactly
    // this point dimension (7 + log) for it, and only for P's identifier.
    let descriptor = pcs::source_descriptor(log).unwrap();
    let index = descriptor.index_map();
    assert_eq!((index.word_width(), index.logical_len(), index.padded_carriers()), (1, 128 * count, count));
    let point: Vec<[u8; 16]> = claim.r_g.iter().map(|r| r.to_raw().to_le_bytes()).collect();
    let value = claim.v_g.to_raw().to_le_bytes();
    let word = BinaryWordClaim::new(&descriptor, pcs::POLYNOMIAL_ID, point.clone(), value).unwrap();
    assert!(BinaryWordClaim::new(&descriptor, pcs::POLYNOMIAL_ID, point[7..].to_vec(), value).is_err());
    assert!(BinaryWordClaim::new(&descriptor, pcs::POLYNOMIAL_ID, point[..log + 6].to_vec(), value).is_err());
    assert!(BinaryWordClaim::new(&descriptor, [30; 32], point, value).is_err());

    // Akita's field switch: the carrier partials at the carrier point, mapped through the public
    // F2-linear L of width 1, reconstruct v_G exactly; for a changed carrier they do not.
    let carrier_point = word.carrier_point(&descriptor).unwrap();
    assert_eq!(carrier_point.len(), log);
    let partials = partial_evaluations(&words, &carrier_point, &mut Vec::new()).unwrap();
    assert_eq!(raw(word.reconstructed_value(&descriptor, &partials).unwrap()), claim.v_g.to_raw());
    let partials = partial_evaluations(&changed, &carrier_point, &mut Vec::new()).unwrap();
    assert_ne!(raw(word.reconstructed_value(&descriptor, &partials).unwrap()), claim.v_g.to_raw());
}
