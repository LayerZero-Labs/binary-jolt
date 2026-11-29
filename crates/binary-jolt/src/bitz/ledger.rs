// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Fiat–Shamir sites of a BitZ proof, in transcript order, with the soundness term each one prices
//! (policy: every site's rate, its loss over |K| = 2^128 times 2^(−grind), is at most 2^(−128); study §4.4).
//!
//! | site | elements | loss | grind | term |
//! | --- | --- | --- | --- | --- |
//! | `bitz.r1.seed` (Round 1 only) | 1 | 2^128·κ₀ | ⌈128 + log₂ κ₀⌉ | the projection prime q′ hides a wrong µ′ (Lemma 4.3) |
//! | `bitz.zeta` | s′ | s′ | ⌈log₂ s′⌉ | the batched root claim (Schwartz–Zippel on a multilinear polynomial in ζ) |
//! | `bitz.gkr.round` × (t − ℓ − 1 + s′) per layer ℓ | 1 | 3 | 2 | a degree-3 round (Lemma 6.3) |
//! | `bitz.gkr.beta` per layer | 1 | 1 | 0 | the line through the two children (Lemma 6.3) |
//! | `bitz.post.round` × t | 1 | 2 | 1 | a degree-2 round of the post-GKR sumcheck |
//! | batched only: `bitz.batch.lambda` | k | 1 | 0 | the combination of the leaf claim and k caller claims (a linear form in λ); it continues layer 0's β squeeze run, so that β site carries the run's loss 2 and grinds 1 bit |
//! | batched only: `bitz.post.round` × (t + s) | 1 | 2 | 1 | rows, then columns, to one point |
//!
//! Every site but the batched λ is preceded by a prover message (or the grinding nonce) since the previous one,
//! so each is its own squeeze run. The total single-copy loss is reported, not gated (M13).

use super::gkr::{layer_plan, G_BETA, G_BETA_BATCHED, G_ROUND};
use super::reduce::G_LAMBDA;
use super::{Method, Params};

/// One challenge site.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    pub role: &'static str,
    pub elements: usize,
    /// log₂ of the interactive loss L (bad challenges: L per 2^128).
    pub log2_loss: f64,
    pub grind: u32,
}

impl Site {
    /// log₂ of the site's soundness error per oracle query, after grinding.
    pub fn log2_rate(&self) -> f64 {
        self.log2_loss - 128.0 - self.grind as f64
    }
}

/// The sites of a proof with these parameters, in transcript order.
pub fn sites(p: &Params) -> Vec<Site> {
    sites_with(p, None)
}

/// The sites of [`super::prove_batched`] with `extra` caller claims: λ ∈ K^extra (loss 1), then t + s rounds.
pub fn sites_batched(p: &Params, extra: usize) -> Vec<Site> {
    sites_with(p, Some(extra))
}

fn sites_with(p: &Params, extra: Option<usize>) -> Vec<Site> {
    let mut out = Vec::new();
    if p.method == Method::Round1 {
        let r1 = p.round1();
        out.push(Site { role: "bitz.r1.seed", elements: 1, log2_loss: 128.0 + r1.log2_kappa0, grind: r1.grind_bits });
    }
    let cv = p.cvars();
    if cv > 0 {
        out.push(Site { role: "bitz.zeta", elements: cv, log2_loss: (cv as f64).log2(), grind: p.zeta_grind() });
    }
    for level in (0..p.t).rev() {
        let plan = layer_plan(p.t, cv, level, p.mat_log);
        for _ in 0..plan.rounds() {
            out.push(Site { role: "bitz.gkr.round", elements: 1, log2_loss: 3f64.log2(), grind: G_ROUND });
        }
        if level == 0 && extra.is_some_and(|k| k > 0) {
            // β and the batching λ are one squeeze run: loss 1 + 1.
            out.push(Site { role: "bitz.gkr.beta", elements: 1, log2_loss: 1.0, grind: G_BETA_BATCHED });
        } else {
            out.push(Site { role: "bitz.gkr.beta", elements: 1, log2_loss: 0.0, grind: G_BETA });
        }
    }
    let post = match extra {
        None => p.t,
        Some(k) => {
            if k > 0 {
                out.push(Site { role: "bitz.batch.lambda", elements: k, log2_loss: 0.0, grind: G_LAMBDA });
            }
            p.t + p.s
        }
    };
    for _ in 0..post {
        out.push(Site { role: "bitz.post.round", elements: 1, log2_loss: 1.0, grind: p.post_grind });
    }
    out
}

/// The single-copy loss Σ L over the sites (reported).
pub fn total_loss(p: &Params) -> f64 {
    sites(p).iter().filter(|s| s.role != "bitz.r1.seed").map(|s| 2f64.powf(s.log2_loss)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_site_meets_the_target() {
        for method in [Method::Round1, Method::Method2] {
            for (t, s) in [(6usize, 0usize), (8, 3), (15, 15), (17, 13), (19, 11), (20, 12)] {
                let p = Params::new(t, s, method);
                for site in sites(&p).into_iter().chain(sites_batched(&p, 3)) {
                    assert!(site.log2_rate() <= -128.0 + 1e-9, "{method:?} t {t} s {s}: {site:?}");
                }
                // With caller claims, layer 0's β carries the (β, λ) run and grinds one bit.
                let b = sites_batched(&p, 2);
                let at = b.iter().position(|x| x.role == "bitz.batch.lambda").unwrap();
                assert_eq!((b[at - 1].role, b[at - 1].grind), ("bitz.gkr.beta", G_BETA_BATCHED));
            }
        }
        // Study §4.4 counts at r₁ = 17, r₂ = 13: 357 degree-3 rounds (Round 1) and 17 β's.
        let p = Params::new(17, 13, Method::Round1);
        let ss = sites(&p);
        assert_eq!(ss.iter().filter(|s| s.role == "bitz.gkr.round").count(), 136 + 17 * 13);
        assert_eq!(ss.iter().filter(|s| s.role == "bitz.gkr.beta").count(), 17);
        assert_eq!(ss[0].grind, 25);
    }
}
