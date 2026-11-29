//! The site table: one row per Fiat–Shamir round of a slot's commitment (F1) and opening, with its bound, from the
//! row's live configuration and the round-by-round argument of the flock review (§3.1) and the flock
//! soundness review (§3), under Flock's list bound L = 1/(2η√ρ). Every bound is proven: the Johnson MCA term is BCGM25 Thm 5
//! (the flock review's D5; not BCHKS25 Thm 4.6, a proof sketch), the unique-decoding one BCIKS20 Thm 4.1 with the flock review's Lemma A. The
//! rounds are the schedule's squeeze runs ([`schedule::site_runs`]), so the table and the draws the backend makes cannot drift
//! apart (a test counts the live draws).
//!
//! | site | bad event | bound (before grinding) |
//! |---|---|---|
//! | F1 binding (two points, one squeeze) | two members of Λ₀ agree at both points | C(L₀,2)(log_n/2^128)² |
//! | ring switch r″ | the bound member's switched claim holds though its bit claim fails | 7/2^128 (one claim: no γ, D4) |
//! | transport γ (three claims) | a member fails a claim but passes the combination | L₀/2^128 |
//! | L0's z₀ (Johnson) | none: the state is bound by F1 or W-C1 | 0 (loss 0) |
//! | fold round of level i (k_i rounds) | sumcheck over the list plus MCA with the row union | (2^(ℓ_i − 1)a_i + 2L_i)/2^256 (j = 1, the worst round); a_i = (m+½)^7 n²/(3ρ^(3/2)) (BCGM25 Thm 5, m = max(⌈√ρ/(2η)⌉, 3)), UD: a_i = n (BCIKS20 Thm 4.1, Lemma A) |
//! | F2b OOD points of level i | two members of Λ_i agree at both points | C(L_i,2)(μ_i/2^128)² |
//! | OOD glue at level i | batching over Λ_i | L_i/2^128 |
//! | queries on level i | Enc(u*) far from the code yet passes every query | (1 − γ_i)^Q |
//! | α of level i | the bound member fails a consistency equation but passes the combination | ⌈log2 Q⌉/2^128 |
//! | consistency glue into level i + 1 | batching over Λ_{i+1} | L_{i+1}/2^128 |
//! | final glue (y_r explicit) | batching | 1/2^128 |
//!
//! P-UD has list size 1 at every level (L = 1, no OOD).

use super::params::{johnson_list_log2, SlotRow, ETA};
use super::schedule::{self, run_grinds, site_runs, Op, SiteKey};
use crate::pcs::{ChallengeSet, Site, SiteError};

const REVIEW: &str = "the flock site analysis (DR-F §3.1; soundness review §3)";
const MCA_JOHNSON: &str = "BCGM25 Thm 5 (MCA, RS, affine line, Johnson; peer reviewed) x row union; DR-F D5";
const MCA_UD: &str = "BCIKS20 Thm 4.1 (CA, UD; peer reviewed) + DR-F Lemma A (CA => MCA) x row union";

/// One level's quantities: rate, columns, lanes (2^ilv), and the derived agreement and list size.
#[derive(Clone, Copy, Debug)]
pub struct LevelQuantities {
    pub log_inv_rate: usize,
    pub log_cols: usize,
    pub log_lanes: usize,
    pub johnson: bool,
}

impl LevelQuantities {
    fn n(&self) -> f64 {
        ((self.log_cols + self.log_inv_rate) as f64).exp2()
    }
    fn k(&self) -> f64 {
        (self.log_cols as f64).exp2()
    }
    /// The agreement threshold: √ρ + η (Johnson) or 1 − (δ/2 − 3/(δn)) (unique decoding).
    pub fn agreement(&self) -> f64 {
        let rho = self.k() / self.n();
        if self.johnson {
            rho.sqrt() + ETA
        } else {
            let delta = 1.0 - rho;
            1.0 - (delta / 2.0 - 3.0 / (delta * self.n()))
        }
    }
    /// Per-query bits: −log2(agreement).
    pub fn per_query_bits(&self) -> f64 {
        -self.agreement().log2()
    }
    /// log2 of Flock's list bound (0 under unique decoding).
    pub fn list_log2(&self) -> f64 {
        if self.johnson {
            johnson_list_log2(self.log_inv_rate)
        } else {
            0.0
        }
    }
    fn list(&self) -> f64 {
        self.list_log2().exp2()
    }
    /// log2 of the unordered pairs of the list, C(L, 2).
    fn pairs_log2(&self) -> f64 {
        let l = self.list();
        (l * (l - 1.0) / 2.0).log2()
    }
    /// μ: variables of the level's committed (split) polynomial.
    pub fn mu(&self) -> f64 {
        (self.log_cols + self.log_lanes) as f64
    }
    /// log2 of the MCA exception count a of one row pair at the level's radius: Johnson, BCGM25 Thm 5 (affine line):
    /// a = (m+½)^7 n² / (3ρ^(3/2)), m = max(⌈√ρ/(2η)⌉, 3), valid for γ <= 1 − (1 + 1/(2m))√ρ, which γ = 1 − √ρ − η
    /// meets since m >= √ρ/(2η); unique decoding, BCIKS20 Thm 4.1 with the flock review's Lemma A: a = n.
    pub fn exception_log2(&self) -> f64 {
        let n = self.n();
        if !self.johnson {
            return n.log2();
        }
        let rho = self.k() / n;
        let m = (rho.sqrt() / (2.0 * ETA)).ceil().max(3.0);
        7.0 * (m + 0.5).log2() + 2.0 * n.log2() - 3f64.log2() - 1.5 * rho.log2()
    }
}

/// Every level's quantities (L0, then 1..R), as the verifier walks the ladder ([`schedule::level_shapes`]).
pub fn levels(row: &SlotRow) -> Vec<LevelQuantities> {
    let johnson = row.f1;
    let shapes = schedule::level_shapes(row);
    let cfg = &row.verifier;
    shapes
        .iter()
        .enumerate()
        .map(|(l, s)| LevelQuantities {
            log_inv_rate: cfg.log_inv_rates[l],
            log_cols: s.log_block - cfg.log_inv_rates[l],
            log_lanes: s.lanes.trailing_zeros() as usize,
            johnson,
        })
        .collect()
}

fn site(level: usize, role: String, set_bits: u32, multiplicity: u64, error: SiteError, grind_bits: u32, reference: &'static str) -> Site {
    Site { level: level as u32, role, set: ChallengeSet::Pow2(set_bits), multiplicity, error, grind_bits, reference }
}

/// F1's site: the two out-of-domain points of a slot of 2^log_n carriers, drawn in one squeeze after its cap.
pub fn f1_site(row: &SlotRow, prefix: &str) -> Site {
    let l0 = levels(row)[0];
    let log_n = row.log_n() as f64;
    let bound = l0.pairs_log2() + 2.0 * (log_n.log2() - 128.0);
    site(0, format!("{prefix}F1 commitment binding (two points, one squeeze)"), 256, 1, SiteError::Log2(bound), 0, REVIEW)
}

/// W-C1: a precommitted slot's site. Its two points are one squeeze of a transcript of their own over the slot and its
/// cap (a random oracle on (slot, cap), fixed before any proof uses the slot), so the bad event and the bound are
/// F1's: two members of the slot's Johnson list agree at both points, C(L₀,2)(log_n/2^128)², per oracle query.
pub fn precommitment_site(row: &SlotRow, prefix: &str) -> Site {
    let Site { error, .. } = f1_site(row, prefix);
    site(
        0,
        format!("{prefix}precommitment binding: two K points from one RO output over the cap (per RO query)"),
        256,
        1,
        error,
        0,
        "W-C1 option (a) (WHIR's review, applied to flock); bound as F1, DR-F §3.1",
    )
}

/// The squeeze runs of the opening's sites, aligned with [`opening_sites`]: per site row, the runs (local indices) its
/// rounds belong to, and per run its proof of work. Rows that share a run add their errors in it (the per-run check).
pub fn opening_runs(ops: &[Op]) -> (Vec<Vec<usize>>, Vec<u32>) {
    (site_runs(ops).into_iter().map(|(_, runs, _)| runs).collect(), run_grinds(ops))
}

/// The opening's sites, one per round of the schedule.
pub fn opening_sites(row: &SlotRow, ops: &[Op], prefix: &str) -> Vec<Site> {
    let lv = levels(row);
    let grinds = run_grinds(ops);
    let mut out = Vec::new();
    for (key, runs, squeezes) in site_runs(ops) {
        let rounds = runs.len() as u64;
        // A site's PoW is its runs' (all equal in every row; the least is the conservative choice).
        let grind = runs.iter().map(|&r| grinds[r]).min().expect("a counted site has a run");
        let (level, role, set, error) = match key {
            SiteKey::F1Binding => unreachable!("the commitment's site is not in the opening's schedule"),
            SiteKey::RingSwitch => {
                // A squeeze joined to r'' would share its round; none is (D4: one claim draws no coefficient).
                let loss = if squeezes > rounds { 8 } else { 7 };
                (0, "ring switch r''".to_string(), 128, SiteError::Loss(loss))
            }
            SiteKey::Transport => (0, "transport batching".to_string(), 128, SiteError::Log2(lv[0].list_log2() - 128.0)),
            // The commitment is already bound to one member of its list (F1, or W-C1 for a precommitment): z₀'s round
            // has no bad event (the flock review, Phase 2); its answer's glue is the next site.
            // In the transport's squeeze run (nothing the prover chooses in between); its own row, run shared.
            SiteKey::L0Ood => (0, "L0 out-of-domain point (no bad event: bound by F1 or W-C1)".to_string(), 128, SiteError::Loss(0)),
            SiteKey::Fold { level } => {
                let q = lv[level];
                let mca = q.exception_log2() + q.log_lanes as f64 - 1.0;
                let sumcheck = (2.0 * q.list()).log2();
                let hi = mca.max(sumcheck);
                let j1 = hi + ((mca - hi).exp2() + (sumcheck - hi).exp2()).log2() - 256.0;
                let role = format!("fold rounds of level {level} (MCA + sumcheck, j = 1)");
                out.push(site(level, format!("{prefix}{role}"), 256, rounds, SiteError::Log2(j1), grind, if q.johnson { MCA_JOHNSON } else { MCA_UD }));
                continue;
            }
            SiteKey::OodBinding { level } => {
                let q = lv[level];
                let bound = q.pairs_log2() + 2.0 * (q.mu().log2() - 128.0);
                (level, format!("F2b out-of-domain points of level {level}"), 256, SiteError::Log2(bound))
            }
            SiteKey::OodGlue { level } => {
                (level, format!("out-of-domain glue at level {level}"), 128, SiteError::Log2(lv[level].list_log2() - 128.0))
            }
            SiteKey::Queries { level } => {
                let q = &lv[level];
                let count = row.verifier.queries[level] as f64;
                (level, format!("queries on level {level}"), 128, SiteError::Log2(-count * q.per_query_bits()))
            }
            SiteKey::Alpha { level } => {
                let degree = schedule::ceil_log2_flock(row.verifier.queries[level]).max(1) as u64;
                (level, format!("consistency alpha of level {level}"), 128, SiteError::Loss(degree))
            }
            SiteKey::ConsistencyGlue { level } => (
                level,
                format!("consistency glue into level {}", level + 1),
                128,
                SiteError::Log2(lv[level + 1].list_log2() - 128.0),
            ),
            SiteKey::FinalGlue => (lv.len() - 1, "final glue (y_r explicit)".to_string(), 128, SiteError::Loss(1)),
        };
        out.push(site(level, format!("{prefix}{role}"), set, rounds, error, grind, REVIEW));
    }
    out
}
