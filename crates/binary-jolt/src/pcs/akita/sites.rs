//! The Fiat–Shamir sites of Akita's opening, in the T79 site model.

use super::*;

/// The challenge sets of Akita's opening sites, exactly as the T79 site model prices them
/// (`docs/security/artifacts/pcs_sites_base.py`, `large-rows/pcs_sites_large.py`).
mod sets {
    use super::super::super::ChallengeSet;

    /// Akita's opening field, P128 = 2^128 − 275 elements (log2 128.0 in floating point).
    pub(super) const P128: ChallengeSet = ChallengeSet::Named { name: "P128 = 2^128 - 275", log2: 128.0 };
    /// The carrier field switch's challenges (README 7.3 item 3).
    pub(super) const FIELD_SWITCH: ChallengeSet = ChallengeSet::Pow2(162);

    /// J's seven uniform rows over q = 14,253,409: q^7 values.
    pub(super) fn q7() -> ChallengeSet {
        ChallengeSet::Named { name: "q^7, q = 14253409", log2: 7.0 * 14_253_409f64.log2() }
    }

    /// The binary root's sparse fold challenges: the weight <= 46 vectors of length 162, |S46| = Σ_{j<=46} C(162, j).
    pub(super) fn s46() -> ChallengeSet {
        let (mut term, mut sum) = (1f64, 1f64);
        for j in 1..=46u32 {
            term = term * f64::from(163 - j) / f64::from(j);
            sum += term;
        }
        ChallengeSet::Named { name: "|S46| = sum_{j<=46} C(162, j)", log2: sum.log2() }
    }
}

const ROOT_SITES: &str = "T79 site model (pcs_sites_base.py): the carrier field switch and J (README 7.3, 9)";
const PLAN_SITES: &str = "Akita's grinding plan (binary_root_grinding_plan over the row's ordinary plan), T79 site model";

/// The grinding plan Akita's binary root replays for a row (akita-types opening_claims/root_schedule.rs), from the
/// row alone; the verifier recomputes it through Akita's own descriptor path.
pub(super) fn root_grinding_plan(
    log: usize,
    profiles: &akita_params::CommittedGroupBatchProfile,
    schedule: &FoldSchedule,
) -> Result<akita_params::GrindingPlan> {
    let layout = profiles.opening_layout()?;
    let ordinary = akita_config::derive_transcript_grinding_plan::<FullSize>(schedule, &layout, None)?;
    let next = schedule.recursive_folds.first().ok_or("binary root requires an ordinary successor")?;
    let domain_len = akita_params::witness_commitment_domain_len(schedule.root.output_witness_len, next.params.d_a())?;
    Ok(akita_types::binary::binary_root_grinding_plan(&ordinary, BinaryFieldProfile::P128, &[plannable_columns(log)?], domain_len, 648)?)
}

/// The Fiat–Shamir sites of Akita's opening at N = 2^log under `plan`, in the T79 site model: the three root sites
/// the plan does not list (the field switch's λ and its log rounds over 2^162, J over q^7), then every run of the
/// plan in replay order; a fold's response nonce and group messages count in its work run, which is priced against
/// the fold's sparse set (|S46| at the root, 2^set_bits after), and every other run against P128. A response or group
/// run at a level without a work run would be a draw the table does not price: an error, never a skipped site.
pub fn sites_of_plan(log: usize, plan: &akita_params::GrindingPlan) -> Result<Vec<Site>> {
    let mut sites = root_sites("", log as u64).to_vec();
    sites.extend(plan_sites(plan)?);
    Ok(sites)
}

/// The three root sites of one slot of 2^log carriers that the plan does not list; `label` prefixes their roles.
pub(super) fn root_sites(label: &str, log: u64) -> [Site; 3] {
    let root = |role: &str, set, multiplicity, loss| Site {
        level: 0,
        role: format!("{label}{role}"),
        set,
        multiplicity,
        error: SiteError::Loss(loss),
        grind_bits: 0,
        reference: ROOT_SITES,
    };
    [
        root("field-switch lambda (7 coords)", sets::FIELD_SWITCH, 1, 7),
        root("field-switch sumcheck rounds", sets::FIELD_SWITCH, log, 2),
        root("J: seven uniform q-valued rows", sets::q7(), 1, 1),
    ]
}

/// Every run of `plan`, in replay order.
pub(super) fn plan_sites(plan: &akita_params::GrindingPlan) -> Result<Vec<Site>> {
    use akita_params::GrindingQueryKind as Kind;
    let mut sites = Vec::new();
    let work_levels: std::collections::BTreeSet<u32> =
        plan.runs().iter().filter(|run| run.kind() == Kind::FoldChallengeWork).map(|run| run.site().level()).collect();
    for run in plan.runs() {
        let site = run.site();
        let (role, set) = match run.kind() {
            Kind::FoldResponse | Kind::FoldChallengeGroup if work_levels.contains(&site.level()) => continue,
            Kind::FoldResponse | Kind::FoldChallengeGroup => {
                return Err(format!("{site:?}: a fold's response or group run without its work run at level {}", site.level()).into())
            }
            Kind::FoldChallengeWork if site.level() == 0 => {
                ("binary fold column challenges (work check + tape, one run)".to_string(), sets::s46())
            }
            Kind::FoldChallengeWork => {
                ("suffix fold challenges (work check + group messages, one run)".to_string(), ChallengeSet::Pow2(run.challenge_set_bits()))
            }
            Kind::ProofOfWork => (format!("{site:?}"), sets::P128),
        };
        sites.push(Site {
            level: site.level(),
            role,
            set,
            multiplicity: run.multiplicity(),
            error: SiteError::Loss(run.loss_factor()),
            grind_bits: u32::from(run.grind_bits()),
            reference: PLAN_SITES,
        });
    }
    Ok(sites)
}
