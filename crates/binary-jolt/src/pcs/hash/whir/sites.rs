//! The Fiat–Shamir sites of a binary-WHIR proof, computed from the live configuration ([`Geometry`]) with the formulas
//! of the binary-WHIR soundness analysis (`docs/notes/binary-whir-adaptation.md` §7, for the protocol as implemented,
//! §10), with the folds priced by the line-MCA bound of its Theorem 3 (§3):
//!
//! - Reed–Solomon codes RS[2^d, 2^μ] at agreement 1.05·√ρ (η = √ρ/20); Johnson list size ℓ = ⌊1 / (2√ρ₋·η)⌋ with
//!   ρ₋ = (2^μ − 1)/2^d and η = 1.05√ρ − √ρ₋ (≈ 10/ρ, a valid upper bound; the analysis's Theorem 4);
//! - commitment OOD at a uniform point of EF^μ₀: C(ℓ₀, 2)·μ₀ / |EF| (§10.2; a precommitted slot's, §10.5);
//! - ring switch r″ (8 coordinates): 8ℓ₀ / |EF|; its λ over c = 2 claims: ℓ₀ / |EF| (Lemma O4″, §10.3);
//! - fold s of a round (one variable, a line): (2ℓ_prev + E) / |EF| with BCGM26's line-MCA count (Thm 5, the line
//!   case; Haböck ePrint 2025/2110) E = (m + ½)^7·n²/(3ρ^(3/2)) on the folded code (n = 2^(d−s), rate ρ), at
//!   m = 20 (BCGM26's distance condition δ ≤ 1 − (1 + 1/(2m))√ρ holds at m = 20; m = 10, the least m the agreement
//!   admits, gives a smaller E). DKT26's
//!   sharper count is not used;
//! - round i's OOD: C(ℓ_i, 2)·(2^μ_i − 1) / |EF|; its combination γ: ℓ_i·(t_i + 1) / |EF|;
//! - a query phase on a codeword of rate 2^-R: (1.05·2^(-R/2))^t, after g bits of PoW (stratified, Lemma O3);
//! - each final sumcheck round: 2 / |EF|.
//!
//! |EF| = 2^256. Every site must be at most 2^-128 per query after grinding; [`sites`] refuses a geometry with one that
//! is not. The interactive sum (Σ ε before grinding, 2^-112.6 .. 2^-111.0 at rate 1/4 and 2^-113.0 .. 2^-112.3 at rate
//! 1/16 over the certified rows) is reported, not a gate.

use super::params::Geometry;
use crate::pcs::{ChallengeSet, PcsError, PcsResult, Site, SiteError};

const EF_BITS: u32 = 256;
const SLACK: f64 = 1.05;

/// The Johnson list size of RS[2^d, 2^μ].
#[derive(Clone, Copy, Debug)]
pub struct Code {
    pub list: u64,
}

pub fn code(d: usize, mu: usize) -> PcsResult<Code> {
    // The formula divides by √ρ₋, which is 0 for the constant code (2^μ = 1); no certified schedule prices one.
    if mu == 0 {
        return Err(PcsError::NotAdmitted(format!("RS[2^{d}, 1]: the Johnson list formula needs a dimension above 1")));
    }
    let n = (d as f64).exp2();
    let k = (mu as f64).exp2();
    let rho = k / n;
    let rho_m = (k - 1.0) / n;
    let sr = rho_m.sqrt();
    let eta = SLACK * rho.sqrt() - sr;
    // The Johnson regime: agreement 1.05·√ρ strictly between √ρ₋ and 1 (a positive radius δ = 1 − 1.05·√ρ).
    if !(eta > 0.0 && SLACK * rho.sqrt() < 1.0) {
        return Err(PcsError::NotAdmitted(format!("RS[2^{d}, 2^{mu}]: agreement 1.05 sqrt(rho) is not inside the Johnson regime")));
    }
    Ok(Code { list: (1.0 / (2.0 * sr * eta)).floor() as u64 })
}

/// The MCA parameter of the fold sites (module doc).
pub const MCA_M: f64 = 20.0;

/// log2 of BCGM26's line-MCA count (m + ½)^7·n²/(3ρ^(3/2)) for RS on 2^d points of rate 2^-(d − μ).
pub fn line_mca_log2(d: usize, mu: usize) -> f64 {
    7.0 * (MCA_M + 0.5).log2() + 2.0 * d as f64 - 3f64.log2() + 1.5 * (d - mu) as f64
}

fn comb2(x: u64) -> u64 {
    x * (x - 1) / 2
}

/// log2 of a query phase's error before grinding: t·log2(1.05·2^(−R/2)).
pub fn query_error_log2(t: usize, log_inv_rate: usize) -> f64 {
    t as f64 * (SLACK.log2() - log_inv_rate as f64 / 2.0)
}

const REF_RING: &str = "binary-whir-adaptation §10.3, Lemma O4'' (c = 2 claims), per list member";
const REF_OOD0: &str = "binary-whir-adaptation §10.2, Lemma 9's remark: a uniform point of EF^mu0";
const REF_PRE: &str = "binary-whir-adaptation §10.5: z from a random oracle on (backend id, profile, rows, carrier count, role, root), fixed at commit time; per query";
const REF_FOLD: &str = "binary-whir-adaptation §3 Theorem 3 and §5.2 (fold): degree-2 sumcheck over the list, BCGM26 Thm 5 line MCA at m = 20";
const REF_OOD: &str = "binary-whir-adaptation §7, Lemma 9: C(L, 2) (2^mu - 1)";
const REF_GAMMA: &str = "binary-whir-adaptation §7, combination gamma: L (t + 1)";
const REF_QUERY: &str = "binary-whir-adaptation §7 and O3, (1 - delta)^t with 1 - delta = 1.05 sqrt(rho)";
const REF_FINAL: &str = "binary-whir-adaptation §7, final sumcheck: degree 2";

fn ef_site(level: u32, role: String, loss: u64, reference: &'static str) -> Site {
    Site { level, role, set: ChallengeSet::Pow2(EF_BITS), multiplicity: 1, error: SiteError::Loss(loss), grind_bits: 0, reference }
}

fn fold_site(level: u32, role: String, loss_log2: f64) -> Site {
    Site {
        level,
        role,
        set: ChallengeSet::Pow2(EF_BITS),
        multiplicity: 1,
        error: SiteError::Log2(loss_log2 - f64::from(EF_BITS)),
        grind_bits: 0,
        reference: REF_FOLD,
    }
}

fn query_site(level: u32, role: String, t: usize, g: usize, rate: usize) -> Site {
    Site {
        level,
        role,
        set: ChallengeSet::Named { name: "query positions", log2: 0.0 },
        multiplicity: 1,
        error: SiteError::Log2(query_error_log2(t, rate)),
        grind_bits: g as u32,
        reference: REF_QUERY,
    }
}

/// Every site of one per-proof slot's commitment and opening under `g` (module doc).
pub fn sites(g: &Geometry) -> PcsResult<Vec<Site>> {
    slot_sites(g, false)
}

/// Every site of one slot under `g`, in protocol order (the order of `impl_sites_ae1f1c054.json`): the commitment's
/// OOD (for a precommitted slot, its point from the root, W-C1), round 0 (ring switch, first-fold rounds), each later
/// round (OOD, queries, γ, folds), the final phase.
pub fn slot_sites(g: &Geometry, precommitted: bool) -> PcsResult<Vec<Site>> {
    let mu0 = g.words_log;
    let rates = g.rates();
    let c0 = code(mu0 + rates[0], mu0)?;
    let l0 = c0.list;
    let mut out = vec![
        if precommitted {
            ef_site(0, "precommitment OOD, point from the root (random oracle), uniform in EF^mu0".into(), comb2(l0) * mu0 as u64, REF_PRE)
        } else {
            ef_site(0, "commitment OOD, uniform point of EF^mu0".into(), comb2(l0) * mu0 as u64, REF_OOD0)
        },
        ef_site(0, "ring switch r'' (8 coordinates, 2 weighted claims)".into(), 8 * l0, REF_RING),
        ef_site(0, "ring switch lambda (c = 2 claims: G, commitment OOD)".into(), l0, REF_RING),
    ];
    let (mut d, mut mu) = (mu0 + rates[0], mu0);
    for (i, &k) in g.folds.iter().enumerate() {
        let level = i as u32;
        if i > 0 {
            let round = g.rounds[i - 1];
            mu -= g.folds[i - 1];
            d = mu + round.log_inv_rate;
            let ci = code(d, mu)?;
            if round.ood_samples != 1 {
                return Err(PcsError::Setup("binary WHIR's rows draw one OOD point per round".into()));
            }
            out.push(ef_site(level, format!("OOD (list {})", ci.list), comb2(ci.list) * ((1u64 << mu) - 1), REF_OOD));
            out.push(query_site(level, format!("query phase (t = {}, rho = 2^-{})", round.queries, rates[i - 1]), round.queries, round.pow_bits, rates[i - 1]));
            out.push(ef_site(level, "combination gamma".into(), ci.list * (round.queries as u64 + 1), REF_GAMMA));
        }
        for s in 1..=k {
            let prev = code(d - s + 1, mu - s + 1)?;
            let loss_log2 = (2.0 * prev.list as f64 + line_mca_log2(d - s, mu - s).exp2()).log2();
            out.push(fold_site(level, format!("fold {s}/{k} (BCGM26 line MCA, m = {MCA_M})"), loss_log2));
        }
    }
    let level = g.folds.len() as u32;
    let last = *rates.last().expect("a rate per codeword");
    out.push(query_site(level, format!("final query phase (t = {}, rho = 2^-{last})", g.final_queries), g.final_queries, g.final_pow, last));
    for s in 1..=g.final_vars {
        out.push(ef_site(level, format!("final sumcheck {s}"), 2, REF_FINAL));
    }
    if let Some(bad) = out.iter().find(|s| !s.meets_target()) {
        return Err(PcsError::NotAdmitted(format!("binary WHIR 2^{}: site {:?} is above 2^-128 per query", g.log, bad.role)));
    }
    Ok(out)
}
