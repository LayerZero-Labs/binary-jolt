//! One GF(2) multiplication per output bit of χ. θ, ρ, π, and ι are affine.
use super::State;

pub(super) const LAST_ROUND: usize = 23 * 25;
pub(super) const SLACK_CHECKS: usize = 24 * 25;
pub(super) const DIGEST_LANES: usize = 4;
pub(super) const CHAINED_ROWS: usize = SLACK_CHECKS + (25 - DIGEST_LANES);
pub(super) const WORDS: usize = 1024;
pub(super) const LOCAL_BITS: usize = 16; // 64 bits per lane, 1024 lane slots
pub(super) use crate::pow::keccak::{PI, RC, ROT as RHO};

pub(super) fn neighbor(i: usize, dx: usize) -> usize {
    i / 5 * 5 + (i % 5 + dx) % 5
}

pub(super) fn linear(state: &State) -> State {
    let parity: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |v, y| v ^ state[x + 5 * y]));
    let mut b = [0; 25];
    for (i, &s) in state.iter().enumerate() {
        let theta = s ^ parity[(i + 4) % 5] ^ parity[(i + 1) % 5].rotate_left(1);
        b[PI[i]] = theta.rotate_left(RHO[i]);
    }
    b
}

pub(super) fn round(b: &State, rc: u64) -> State {
    let mut state = std::array::from_fn(|j| b[j] ^ (!b[neighbor(j, 1)] & b[neighbor(j, 2)]));
    state[0] ^= rc;
    state
}
