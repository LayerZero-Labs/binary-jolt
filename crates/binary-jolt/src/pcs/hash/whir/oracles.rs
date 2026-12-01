//! Small independent opening for the WHIR closing-weight regression.

use super::params::{derive_any, Profile, EF, F};
use super::transport::{LiveProver, Tape, TapeVerifier};
use super::*;
use crate::protocol::jt;
use p3_sumcheck::ring_switch::bits::{BitRingSwitch, BitRingSwitchClaims};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

fn random_carriers(seed: u64, log: usize) -> Vec<u128> {
    let mut r = rng(seed);
    (0..1usize << log).map(|_| r.random()).collect()
}

fn split(words: &[u128]) -> Vec<u64> {
    words.iter().flat_map(|&w| [w as u64, (w >> 64) as u64]).collect()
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
