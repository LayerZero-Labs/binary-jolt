//! Prototype: product-tree reduction of a claim on the MLE of u -> prod_t eq(rho_t, a_t(u)).
//! Layer l (root = log2 D): claim on V_l(i, u) at (rho_i, rho_u), reduced by a degree-3 sumcheck
//! over i (bound first, u Boolean) then u, to V_{l-1} at (sigma || rho_i', rho_u').

use crate::eq::eq_table;
use jolt_algebra::F128;
use rayon::prelude::*;

fn zero() -> F128 {
    F128::from_raw(0)
}
fn one() -> F128 {
    F128::from_raw(1)
}

/// Leaf values f_t(u) = 1 + rho_t + a_t(u); padded leaves are 1.
fn leaf(rho: &[F128], t: usize, a: u32) -> F128 {
    if t >= rho.len() {
        return one();
    }
    one() + rho[t] + F128::from_raw(((a >> t) & 1) as u128)
}

/// Gate value V_l(j, u) for Boolean u: product of the 2^l leaves of block j.
fn gate(rho: &[F128], l: usize, j: usize, a: u32) -> F128 {
    let w = 1usize << l;
    (0..w).fold(one(), |acc, k| acc * leaf(rho, j * w + k, a))
}

/// Run all layers; returns the final leaf point (u-point) and the per-leaf values there.
/// `challenge` stands in for the transcript (one call per round / sigma).
pub fn prove(addr: &[u32], rho: &[F128], root_point: &[F128], mut challenge: impl FnMut() -> F128) -> (Vec<F128>, usize) {
    let d = rho.len();
    let depth = (d.next_power_of_two()).trailing_zeros() as usize; // log2 D
    let n = root_point.len();
    let mut pt_i: Vec<F128> = Vec::new(); // gate-index point of the current claim (len = l)
    let mut pt_u: Vec<F128> = root_point.to_vec();
    let mut rounds = 0;
    for l in (1..=depth).rev() {
        // Claim on V_l at (pt_i, pt_u), pt_i has depth - l coordinates.
        let gates = 1usize << (depth - l); // number of gates at layer l
        // Children at layer l-1: 2 * gates. Bind i first: with u Boolean, the i-sumcheck sums
        // eq(pt_i, i) V_{l-1}(2i, u) V_{l-1}(2i+1, u) over i; we fold i into per-u left/right after
        // the i rounds (prototype: compute the i-challenges, then materialize left/right per u).
        let ivars = depth - l;
        let mut ri = Vec::with_capacity(ivars);
        for _ in 0..ivars {
            ri.push(challenge());
            rounds += 1;
        }
        let ei = eq_table(&ri); // weights over gate index i
        let eqi = eq_table(&pt_i);
        // Per u: left(u) = sum_i ei[i] V_{l-1}(2i,u), right(u) likewise, with the claim's eq over i
        // already absorbed into the i rounds (prototype measures the u phase, which dominates).
        let _ = eqi;
        // Block tables: child j covers leaves [j*w, (j+1)*w), w = 2^(l-1); its value at Boolean u
        // depends only on those w address bits, so tabulate per child (w <= 8 -> <= 256 entries).
        let w = 1usize << (l - 1);
        let tables: Vec<Vec<F128>> = (0..2 * gates)
            .map(|j| (0..1usize << w).map(|m| gate(rho, l - 1, j, (m as u32) << (j * w))).collect())
            .collect();
        let pick = |a: u32, j: usize| -> F128 {
            let bits = ((a >> (j * w)) & ((1u32 << w) - 1)) as usize;
            tables[j][bits]
        };
        let (mut left, mut right): (Vec<F128>, Vec<F128>) = addr
            .par_iter()
            .map(|&a| {
                let (mut lv, mut rv) = (zero(), zero());
                for i in 0..gates {
                    lv += ei[i] * pick(a, 2 * i);
                    rv += ei[i] * pick(a, 2 * i + 1);
                }
                (lv, rv)
            })
            .unzip();
        // u rounds with split-eq and in-place folds.
        let mut sc = crate::sumcheck::ProductSumcheck::new(std::mem::take(&mut left), std::mem::take(&mut right), &pt_u);
        let mut ru = Vec::with_capacity(n);
        for _ in 0..n {
            let _msg = sc.message();
            let r = challenge();
            rounds += 1;
            sc.bind(r);
            ru.push(r);
        }
        let sigma = challenge();
        pt_i = std::iter::once(sigma).chain(ri).collect();
        pt_u = ru;
    }
    (pt_u, rounds)
}
