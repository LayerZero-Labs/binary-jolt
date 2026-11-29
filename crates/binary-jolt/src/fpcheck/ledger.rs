// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fiat–Shamir ledger of fpcheck v1 and its combination site, in transcript order (the method of
//! specs/binary-jolt/fiat-shamir.md, with the challenge set F_p).
//!
//! Every challenge is uniform on F_p (K challenges rejection-sampled into [0, p)). A site of loss L
//! has interactive error L/p. Challenges squeezed with no prover message absorbed between them
//! form one squeeze run of loss L_run = Σ L, gated by the grinding b of its first site; the run
//! meets the target when L_run/(p·2^b) ≤ 2^-128, which [`field::grind_bits_fp`] guarantees for its
//! own loss. Labels are constants and ℓ, so they never split a run.
//!
//! Losses (2^ℓ rows, k constraints of degree ≤ d, m inputs):
//! - β ‖ τ (k − 1 + ℓ elements, one site): ℓ + [k > 1]. τ: Σ_j eq(τ, j)·C(j) is multilinear in τ
//!   of total degree ℓ and nonzero when C ≠ 0 on the cube (Schwartz–Zippel). β: independent
//!   coefficients with β_0 = 1; for a fixed row j* where some c_i(j*) ≠ 0, Σ β_i c_i(j*) is a
//!   nonzero affine function of β (or the nonzero constant c_0(j*)): loss 1.
//! - round v (ℓ sites): s_v has degree d + 1 (eq·C): loss d + 1.
//! - ρ (m − 1 elements, after the final values): loss 1, independent coefficients.
//!
//! The caller owns the seam: a prover message must be absorbed between its last challenge and the
//! β ‖ τ site (`fresh` below), as for IntMul's r0.

use super::field::grind_bits_fp;
use super::prove::{g_round, g_tau};

/// One challenge site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    pub name: String,
    /// F_p elements drawn.
    pub elements: usize,
    /// Interactive loss (bad-set size).
    pub loss: u64,
    /// Grinding bits checked immediately before this site.
    pub grind: u32,
    /// A prover message or nonce is absorbed between the previous site and this one.
    pub fresh: bool,
}

/// The shape of an instance: what the ledger depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub constraints: usize,
    pub degree: usize,
    pub inputs: usize,
}

impl Shape {
    pub fn of<S: super::System>(sys: &S) -> Self {
        Shape { constraints: sys.num_constraints(), degree: sys.degree(), inputs: sys.inputs().len() }
    }
}

/// Every site for 2^log_n rows, in transcript order; `combine` adds the ρ site.
pub fn sites(shape: Shape, log_n: usize, combine: bool) -> Vec<Site> {
    let mut out = vec![Site {
        name: "fpcheck beta-tau".into(),
        elements: shape.constraints - 1 + log_n,
        loss: log_n as u64 + (shape.constraints > 1) as u64,
        grind: g_tau(log_n, shape.constraints),
        fresh: true,
    }];
    for v in 0..log_n {
        out.push(Site {
            name: format!("fpcheck round {v}"),
            elements: 1,
            loss: shape.degree as u64 + 1,
            grind: g_round(shape.degree),
            fresh: true,
        });
    }
    if combine {
        out.push(Site {
            name: "fpcheck rho".into(),
            elements: shape.inputs - 1,
            loss: 1,
            grind: grind_bits_fp(1),
            fresh: true,
        });
    }
    out
}

/// Squeeze runs: (index of the first site, number of sites, total loss, gate bits).
pub fn runs(sites: &[Site]) -> Vec<(usize, usize, u64, u32)> {
    let mut out: Vec<(usize, usize, u64, u32)> = Vec::new();
    for (i, s) in sites.iter().enumerate() {
        match out.last_mut() {
            Some(run) if !s.fresh => {
                run.1 += 1;
                run.2 += s.loss;
            }
            _ => out.push((i, 1, s.loss, s.grind)),
        }
    }
    out
}

/// ΣL: the single-copy interactive error is ΣL/p.
pub fn total_loss(shape: Shape, log_n: usize, combine: bool) -> u64 {
    sites(shape, log_n, combine).iter().map(|s| s.loss).sum()
}

/// Closed forms: (ΣL, F_p elements sent, grinding nonces).
/// ΣL = ℓ + [k > 1] + ℓ(d + 1) + [combine]; elements = ℓ(d + 1) + m; nonces = ℓ + 1 + [combine]
/// (every site grinds at least one bit over F_p).
pub fn closed_forms(shape: Shape, log_n: usize, combine: bool) -> (u64, usize, usize) {
    let (l, d) = (log_n as u64, shape.degree as u64);
    (
        l + (shape.constraints > 1) as u64 + l * (d + 1) + combine as u64,
        log_n * (shape.degree + 1) + shape.inputs,
        log_n + 1 + combine as usize,
    )
}

#[cfg(test)]
mod tests {
    use super::super::field::P;
    use super::*;

    /// L_run · 2^128 <= p · 2^b, exactly (b < 128).
    fn meets(loss: u64, b: u32) -> bool {
        (loss as u128) >> b == 0 && (loss as u128) << (128 - b) <= P
    }

    #[test]
    fn every_run_meets_the_per_query_target() {
        let shapes = [
            Shape { constraints: 2, degree: 2, inputs: 6 },
            Shape { constraints: 1, degree: 2, inputs: 3 },
            Shape { constraints: 4, degree: 3, inputs: 10 },
            Shape { constraints: 40, degree: 4, inputs: 41 },
        ];
        for shape in shapes {
            for l in 1..=40 {
                let s = sites(shape, l, true);
                let rs = runs(&s);
                assert_eq!(rs.len(), s.len(), "every site is alone in its run");
                for &(i, _, loss, gate) in &rs {
                    assert!(meets(loss, gate), "{shape:?} l={l} {} loss {loss} gate {gate}", s[i].name);
                }
                let (sum, elements, nonces) = closed_forms(shape, l, true);
                assert_eq!(total_loss(shape, l, true), sum);
                assert_eq!(s.iter().filter(|x| x.grind > 0).count(), nonces);
                assert_eq!(elements, l * (shape.degree + 1) + shape.inputs);
            }
        }
    }

    #[test]
    fn study_figures_at_l22() {
        // β ‖ τ at ℓ = 22 with batching: loss 23, 5 bits. Rounds: degree 3 → 2 bits; 4 and 5 → 3 bits.
        let a = Shape { constraints: 2, degree: 2, inputs: 6 };
        assert_eq!(sites(a, 22, false)[0].loss, 23);
        assert_eq!(sites(a, 22, false)[0].grind, 5);
        assert_eq!(g_round(2), 2);
        assert_eq!(g_round(3), 3);
        assert_eq!(g_round(4), 3);
        assert_eq!(total_loss(a, 22, true), 23 + 22 * 3 + 1);
    }
}
