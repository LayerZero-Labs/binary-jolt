//! J4l: the Fiat–Shamir census of Jolt (specs/binary-jolt/jolt/J13-fs.md J13.3, J13.4) against the
//! ledger's generated data: `ledger-jolt.json` and `ledger-jolt-census.json`, both written by
//! `docs/security/artifacts/ledger_jolt.py`. Until the spec's artifacts are on this branch they are pinned in
//! `tests/fixtures/ledger-pin/` (`PIN`: the spec commit and both sha256s; `refresh-ledger.sh` re-pins); once
//! `docs/security/artifacts/` has them, those are read and the pin must be byte-identical (a moved ledger fails
//! here until re-pinned). No number below is copied from the ledger: every expectation is read from the data or is a
//! closed form of the spec (J13.3) evaluated on the data's own parameters.
//!
//! Now (the expectations, plan §2.13): the data's integrity; every case's squeeze runs re-formed from its sites and
//! each within 2^-128 per query, exactly; the claim lists in production order along the pool tags (J13.2) with
//! J13.3's counts, tied to the census sites that batch them, and equal, identifier by identifier, to the claim
//! manifest the verifier checks DL-A's and DL-C's intake against (`zkvm::circuit::jolt::claim_lists`); the recorder,
//! the comparison and the per-run check on a replay of every case, with forgeries detected. The implemented verifier,
//! recorded on an honest proof of a case's configuration (`prover::testkit::census`), runs through the same
//! `prover::sites::{compare, check_runs}` against every case with n ≥ 17 (no proof exists at n = 12; the n = 22 and 24
//! tests are ignored by default); a test checks that the `live!` list names each of them once.
//!
//! With an M table the frontend draws on two transcript instances (J13.1): the main transcript and the M lane (the M
//! block and its digest δ_M). Every check below takes one instance at a time (`Case::sites_of`): its runs, its replay,
//! its recording; the data's runs are indexed globally, the main instance's first.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use magnetar::protocol::{FpVerifier, Labeled};
use magnetar::protocol::{Result, VerifierTr, K};
use magnetar::zkvm::prover::sites::{self, Case, CensusData, Draw, Recorder, Run, Site, Transcript};
use magnetar::zkvm::prover::testkit::census;
use magnetar::zkvm::prover::types::tag;
use serde_json::Value;
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------------------------------------------------
// The data
// ---------------------------------------------------------------------------------------------------------------------

const FILES: [&str; 2] = ["ledger-jolt.json", "ledger-jolt-census.json"];

struct Data {
    ledger: Value,
    census: CensusData,
    census_sha256: String,
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// The pinned files after checking `PIN`, or the spec's own once they are on this branch (then the pin must equal
/// them).
fn data() -> &'static Data {
    static DATA: OnceLock<Data> = OnceLock::new();
    DATA.get_or_init(|| {
        let pinned = repo().join("tests/fixtures/ledger-pin");
        let pin = std::fs::read_to_string(pinned.join("PIN")).expect("tests/fixtures/ledger-pin/PIN");
        let spec = repo().join("docs/security/artifacts");
        let mut text = Vec::new();
        for f in FILES {
            let bytes = std::fs::read(pinned.join(f)).unwrap_or_else(|e| panic!("pinned {f}: {e}"));
            let digest = sha256_hex(&bytes);
            assert!(pin.lines().any(|l| l == format!("sha256 {digest} {f}")), "{f}: sha256 {digest} is not the PIN's");
            if let Ok(theirs) = std::fs::read(spec.join(f)) {
                assert!(theirs == bytes, "{f}: the spec's artifact moved; regenerate it with docs/security/artifacts/ledger_jolt.py and re-pin tests/fixtures/ledger-pin");
            }
            text.push(String::from_utf8(bytes).expect("utf-8"));
        }
        let ledger: Value = serde_json::from_str(&text[0]).expect("ledger-jolt.json");
        let census_sha256 = sha256_hex(text[1].as_bytes());
        let census = CensusData::parse(&text[1]).unwrap();
        Data { ledger, census, census_sha256 }
    })
}

/// The draws of one instance's sites as the data states them (the words a site fixes received before it).
fn draws_of(sites: &[Site]) -> Vec<Draw> {
    sites::expand(sites)
        .map(|(s, round)| Draw { elements: s.elements, field: s.field, grind_bits: s.grind_bits, fresh: s.fresh, received: if round == 0 { s.message_words.unwrap_or(0) } else { 0 } })
        .collect()
}

/// The instances a case draws on, each with its sites and its runs (the data's runs of that instance, in order) and
/// the global index of its first run.
fn instances(c: &Case) -> Vec<(Transcript, Vec<Site>, Vec<&Run>, usize)> {
    let mut out = Vec::new();
    for t in Transcript::ALL {
        let sites = c.sites_of(t);
        if sites.is_empty() {
            continue;
        }
        let first = c.runs.iter().position(|r| r.transcript == t).expect("an instance with sites has runs");
        let runs: Vec<&Run> = c.runs.iter().filter(|r| r.transcript == t).collect();
        assert!(c.runs[first..first + runs.len()].iter().all(|r| r.transcript == t), "{} n = {}: {t:?}'s runs are contiguous", c.shape, c.n);
        out.push((t, sites, runs, first));
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// Integrity and runs
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn the_census_data_is_the_ledgers() {
    let d = data();
    let summary = &d.ledger["census"];
    assert_eq!(summary["file"], "ledger-jolt-census.json");
    assert_eq!(summary["sha256"].as_str(), Some(d.census_sha256.as_str()), "the census file is the one the ledger hashed");
    let listed = summary["cases"].as_array().expect("census cases");
    assert_eq!(listed.len(), d.census.cases.len());
    for (s, c) in listed.iter().zip(&d.census.cases) {
        let got = (c.shape.as_str(), c.n as u64, c.l as u64, c.l_g as u64, c.ops.as_str(), c.program_mode.as_str(), c.trusted_advice);
        let want = (
            s["shape"].as_str().unwrap(),
            s["n"].as_u64().unwrap(),
            s["l"].as_u64().unwrap(),
            s["l_g"].as_u64().unwrap(),
            s["P"].as_str().unwrap(),
            s["program_mode"].as_str().unwrap(),
            s["trusted_advice"].as_bool().unwrap(),
        );
        assert_eq!(got, want);
        let counts = (c.sigma_l, c.site_count as u64, c.run_count as u64);
        assert_eq!(counts, (s["sigma_L"].as_u64().unwrap(), s["site_count"].as_u64().unwrap(), s["run_count"].as_u64().unwrap()));
        assert_eq!((c.sites.len(), c.runs.len()), (c.site_count, c.run_count), "{} n = {}", c.shape, c.n);
        assert!(c.sites.iter().enumerate().all(|(i, s)| s.index == i), "sites in transcript order");
    }
    // J13.3's rules for every case: P = 0 without U or the M table, or at l = max(L_MIN, n - 6) the full set or (design
    // C) the paired guests' classes' sets 0009 and 0049, or the full set without U or the M table (l = l' = 0, a run
    // without M cycles, J2.3); a pair table only for a set with MUL and MULHU; the slot sizes exactly when the slots
    // exist; no two cases alike. The general-row prefix: ℓ_g = ℓ (the full table), except the census pair of the split
    // layout, the small full-program shape at n = 17 with an explicit ℓ = 14 and ℓ_g in {L_G_MIN, ℓ}, whose n_G differ
    // (25 and 26).
    use magnetar::subprotocols::mtable::{L_G_MIN, L_MIN};
    let split_pair = |c: &Case| (c.shape.as_str(), c.n, c.ops(), c.l, c.lp, c.program_mode.as_str(), c.trusted_advice) == ("small", 17, FULL, 14, 0, "full", false);
    let mut keys = std::collections::BTreeSet::new();
    let mut above = std::collections::BTreeSet::new();
    let mut pair_n_g = Vec::new();
    for c in &d.census.cases {
        let what = format!("{} n = {} P = {} l = {} l_g = {}", c.shape, c.n, c.ops, c.l, c.l_g);
        match c.ops() {
            0 => assert!(c.l == 0 && c.l_g == 0 && c.u_log_bits.is_none(), "{what}"),
            0x1fff if c.l == 0 => assert!(c.lp == 0 && c.l_g == 0 && c.u_log_bits.is_none(), "{what}"),
            0x1fff | 0x0009 | 0x0049 if split_pair(c) => {
                assert!(c.l_g == L_G_MIN || c.l_g == c.l, "{what}");
                pair_n_g.push((c.l_g, c.n_g));
            }
            0x1fff | 0x0009 | 0x0049 => {
                assert_eq!(c.l, L_MIN.max(c.n - 6), "{what}");
                assert_eq!(c.l_g, c.l, "{what}: the full table");
            }
            other => panic!("{what}: P = {other:#x}"),
        }
        assert!(c.lp == 0 || c.ops() & PAIR == PAIR, "{what}: a pair table without MUL and MULHU");
        assert!(matches!(c.program_mode.as_str(), "committed" | "full"), "{what}");
        assert_eq!(c.n_p_logical.is_some(), c.program_mode == "committed", "{what}");
        assert_eq!(c.n_t_logical.is_some(), c.trusted_advice, "{what}");
        let key = (c.shape.clone(), c.n, c.ops.clone(), c.l, c.lp, c.l_g, c.program_mode.clone(), c.trusted_advice);
        assert!(keys.insert(key), "{what}: twice");
        // The BitZ rule is the crate's default profile (BitZ's t rule: r1 = 17, S_MAX, T_MAX).
        let p = magnetar::subprotocols::bitz::Profile::SHIPPED;
        let rule = (p.r1, magnetar::subprotocols::bitz::Profile::S_MAX, magnetar::subprotocols::bitz::Profile::T_MAX);
        assert_eq!((c.bitz_rule.r1, c.bitz_rule.s_max, c.bitz_rule.t_max), rule, "{what}: the BitZ rule");
        // A round's loss is at least its degree (Schwartz-Zippel per round), more where the role folds further checks
        // into the round (design C's "+1" rounds); the round message the census checks fixes the degree.
        for s in c.sites.iter().filter(|s| s.degree.is_some()) {
            let d = u64::from(s.degree.unwrap());
            assert!(s.loss >= d, "{what}: {}: {}: loss {} below degree {d}", s.stage, s.role, s.loss);
            if s.loss > d {
                above.insert((s.stage.clone(), s.role.clone(), s.loss - d));
            }
        }
    }
    pair_n_g.sort_unstable();
    assert_eq!(pair_n_g, [(L_G_MIN, 25), (14, 26)], "the split layout's census pair");
    eprintln!("J4l: {} census cases, as the ledger lists them; round sites with loss above their degree: {above:?}", d.census.cases.len());
}

/// Every case's runs, re-formed here from its sites, per instance (a fresh draw, and an instance's first, start a run
/// gated by its grinding; a non-fresh draw joins the run before it): equal to the data's runs, the main instance's
/// first, and to each site's run range in global indices; every run within 2^-128 per query exactly for its challenge
/// set, its rate null exactly at loss 0; and ΣL the sites' losses without the seed.
#[test]
fn every_squeeze_run_is_re_formed_and_within_target() {
    let (mut runs, mut at_the_target, mut zero) = (0, 0, 0);
    for c in &data().census.cases {
        let what = format!("{} n = {} P = {}", c.shape, c.n, c.ops);
        assert!(c.runs.windows(2).all(|w| w[0].transcript <= w[1].transcript), "{what}: the main instance's runs first");
        let mut total = 0;
        for (t, inst, data_runs, offset) in instances(c) {
            assert_eq!(offset, total, "{what}: {t:?}'s runs follow the instances before it");
            let formed = sites::runs_of(sites::expand(&inst).map(|(s, _)| (s.fresh, s.grind_bits, s.loss, s.field))).unwrap();
            assert_eq!(formed.len(), data_runs.len(), "{what}: {t:?}");
            for (f, r) in formed.iter().zip(&data_runs) {
                assert_eq!((f.gate_bits, f.loss, f.field), (r.gate_bits, r.loss, r.field), "{what}: {t:?} run from draw {}", f.first);
                assert!(r.within_target && sites::within_target(f.loss, f.gate_bits, f.field), "{what}: {t:?} run from draw {}", f.first);
                match r.rate_log2 {
                    None => {
                        assert_eq!(f.loss, 0, "{what}: {t:?}: a null rate on a run of loss {}", f.loss);
                        zero += 1;
                    }
                    Some(rate) => {
                        assert!(f.loss > 0 && (sites::rate_log2(f.loss, f.gate_bits) - rate).abs() < 1e-9, "{what}: {t:?}");
                        at_the_target += (sites::rate_log2(f.loss, f.gate_bits) == -128.0) as usize;
                    }
                }
            }
            // Each site's [first, last] runs: a fresh site's round k is run first + k, a non-fresh one joins run first.
            let mut draw = 0;
            for s in &inst {
                let run_of = |k: usize| offset + formed.iter().rposition(|r| r.first <= k).unwrap();
                assert_eq!(s.runs, [run_of(draw), run_of(draw + s.multiplicity - 1)], "{what}: {}: {}", s.stage, s.role);
                assert!(s.multiplicity == 1 || s.fresh, "{what}: every round of a multi-round site is fresh");
                draw += s.multiplicity;
            }
            total += formed.len();
        }
        assert_eq!(total, c.runs.len(), "{what}: the runs are the instances' runs");
        let sigma: u64 = c.sites.iter().filter(|s| s.kind == "site").map(|s| s.loss * s.multiplicity as u64).sum();
        assert_eq!(sigma, c.sigma_l, "{what}");
        runs += total;
    }
    let cases = data().census.cases.len();
    eprintln!("J4l: {runs} squeeze runs re-formed and within target in {cases} cases ({at_the_target} at exactly 2^-128, {zero} of loss 0)");
}

/// J13.1–J13.3's M lane in the data: a case has one exactly when it has an M table; then σ_M is the main instance's
/// first site (loss 0, not fresh, 4 elements), the lane holds exactly the M block's sites at their serial place
/// (between the load Router and the store), then δ_M (loss 0, 4 elements, fresh exactly after the row merge's final
/// values), and DL-B's first γ, fresh, is the first of the two sites that fix the words before them: δ_M's 4 (the
/// other is Mosaic's α, after the Trees M lane's join). Without an M table every site and run is on the main instance
/// and none fixes its words.
#[test]
fn the_m_lane_sites_follow_j13_3() {
    let m_block = ["M-Spartan", "M product", "M pairs", "DL-M1", "DL-M2", "M16 single-table row merge"];
    let mut lanes = 0;
    for c in &data().census.cases {
        let what = format!("{} n = {} P = {} l = {} l' = {}", c.shape, c.n, c.ops, c.l, c.lp);
        assert_eq!(c.has_m_lane(), c.l != 0, "{what}: an M lane exactly with an M table");
        let worded: Vec<&Site> = c.sites.iter().filter(|s| s.message_words.is_some()).collect();
        if !c.has_m_lane() {
            assert!(worded.is_empty() && c.runs.iter().all(|r| r.transcript == Transcript::Main), "{what}");
            continue;
        }
        lanes += 1;
        let fork = &c.sites[0];
        assert_eq!((fork.stage.as_str(), fork.role.as_str(), fork.transcript), ("M lane fork", "sigma_M (4)", Transcript::Main), "{what}");
        assert_eq!((fork.elements, fork.multiplicity, fork.loss, fork.grind_bits, fork.fresh, fork.runs), (4, 1, 0, 0, false, [0, 0]), "{what}: σ_M");
        let lane: Vec<usize> = (0..c.sites.len()).filter(|&i| c.sites[i].transcript == Transcript::MLane).collect();
        let (first, last) = (lane[0], *lane.last().unwrap());
        assert_eq!(last + 1 - first, lane.len(), "{what}: the lane's sites are contiguous");
        assert!(lane[..lane.len() - 1].iter().all(|&i| m_block.iter().any(|m| c.sites[i].stage.starts_with(m))), "{what}: the lane holds the M block");
        assert!(c.sites.iter().filter(|s| m_block.iter().any(|m| s.stage.starts_with(m))).all(|s| s.transcript == Transcript::MLane), "{what}: the whole M block");
        assert_eq!((c.sites[first - 1].stage.as_str(), c.sites[last + 1].stage.as_str()), ("shift/load Routers", "5.5 store"), "{what}: the M block's serial place");
        let digest = &c.sites[last];
        assert_eq!((digest.stage.as_str(), digest.role.as_str()), ("M lane digest", "delta_M (4)"), "{what}");
        assert_eq!((digest.elements, digest.multiplicity, digest.loss, digest.grind_bits), (4, 1, 0, 0), "{what}: δ_M");
        let merged = c.sites[last - 1].stage.starts_with("M16");
        assert_eq!(merged, c.lp > 0 && c.l + 3 <= c.n, "{what}: the row merge runs with a pair table while l <= n - 3");
        assert_eq!(digest.fresh, merged, "{what}: δ_M follows a message exactly after the row merge");
        let dl_b = c.sites.iter().find(|s| s.stage.starts_with("DL-B")).unwrap();
        assert!(dl_b.role.starts_with("gamma") && dl_b.fresh && dl_b.transcript == Transcript::Main, "{what}: DL-B's first γ follows δ_M");
        assert_eq!(worded.len(), 2, "{what}: two sites fix their words");
        assert!(std::ptr::eq(worded[0], dl_b) && dl_b.message_words == Some(4), "{what}: δ_M's 4 words before DL-B's γ");
    }
    assert!(lanes > 0);
    eprintln!("J4l: {lanes} census cases with an M lane");
}

/// J13.1–J13.3's Trees M lane in the data: a case has one exactly when it has an M table; then σ_TM is the main
/// instance's site right after DL-B's last (loss 0, 4 elements, no grinding, fresh exactly with a pair table, whose e_p
/// is received after DL-B's last κ), the lane holds exactly the Trees M sites (Trees M, and the pair table's tree with
/// a pair table) in their serial order, then δ_TM (loss 0, 4 elements, fresh: after the last tree's leaf values);
/// the trees' first γ opens the lane, not fresh; the register Twist's γ follows σ_TM on the main instance, not fresh;
/// and the two sites that fix their words are DL-B's first γ (δ_M's 4) and Mosaic's α (the Shout tree's w_f leaf
/// values, then δ_TM's 4). Every run stays within its instance. Without a pair table the fork label separates two
/// physical addresses, which the census's runs (formed without labels) group into one: κ_4 alone, and σ_TM with
/// register's γ; each is within 2^-128 per query at its own gate, as the ledger's grid states for every configuration.
/// Without an M table no site is on the lane.
#[test]
fn the_trees_m_lane_sites_follow_j13_3() {
    let (mut lanes, mut paired) = (0, 0);
    for c in &data().census.cases {
        let what = format!("{} n = {} P = {} l = {} l' = {}", c.shape, c.n, c.ops, c.l, c.lp);
        assert_eq!(c.has_trees_m_lane(), c.l != 0, "{what}: a Trees M lane exactly with an M table");
        let trees = |s: &Site| s.stage == "Trees M" || s.stage == "Trees M pair";
        if !c.has_trees_m_lane() {
            assert!(c.sites.iter().all(|s| !s.stage.starts_with("Trees M lane") && !trees(s)), "{what}: no Trees M site without an M table");
            continue;
        }
        lanes += 1;
        let fork_at = c.sites.iter().position(|s| (s.stage.as_str(), s.role.as_str()) == ("Trees M lane fork", "sigma_TM (4)")).expect("the fork");
        let fork = &c.sites[fork_at];
        assert!(c.sites[fork_at - 1].stage.starts_with("DL-B") && !c.sites[fork_at + 1].stage.starts_with("DL-B"), "{what}: σ_TM right after DL-B's last site");
        assert!(c.sites[..fork_at].iter().filter(|s| s.stage.starts_with("DL-B")).count() > 0 && c.sites[fork_at + 1..].iter().all(|s| !s.stage.starts_with("DL-B")), "{what}");
        assert_eq!((fork.elements, fork.multiplicity, fork.loss, fork.grind_bits, fork.transcript), (4, 1, 0, 0, Transcript::Main), "{what}: σ_TM");
        assert_eq!(fork.fresh, c.lp != 0, "{what}: σ_TM is fresh exactly after e_p (a pair table)");
        let lane: Vec<usize> = (0..c.sites.len()).filter(|&i| c.sites[i].transcript == Transcript::TreesMLane).collect();
        let (first, last) = (lane[0], *lane.last().unwrap());
        assert_eq!((first, last + 1 - first), (fork_at + 1, lane.len()), "{what}: the lane's sites are contiguous, right after the fork");
        assert!(lane[..lane.len() - 1].iter().all(|&i| trees(&c.sites[i])), "{what}: the lane holds the trees");
        assert!(c.sites.iter().filter(|s| trees(s)).all(|s| s.transcript == Transcript::TreesMLane), "{what}: every tree site is on the lane");
        let pair = c.sites.iter().any(|s| s.stage == "Trees M pair");
        assert_eq!(pair, c.lp != 0, "{what}: the pair table's tree exactly with a pair table");
        paired += usize::from(pair);
        let opening = &c.sites[first];
        assert!(opening.stage == "Trees M" && opening.role.ends_with("batching gamma") && !opening.fresh, "{what}: the trees' first γ opens the lane, not fresh");
        let digest = &c.sites[last];
        assert_eq!((digest.stage.as_str(), digest.role.as_str()), ("Trees M lane digest", "delta_TM (4)"), "{what}");
        assert_eq!((digest.elements, digest.multiplicity, digest.loss, digest.grind_bits, digest.fresh), (4, 1, 0, 0, true), "{what}: δ_TM");
        let register = &c.sites[last + 1];
        assert!(register.stage == "5.6 register Twist" && register.role.starts_with("read/write batching gamma"), "{what}: register's γ after the lane");
        assert_eq!((register.fresh, register.loss, register.grind_bits, register.transcript), (false, 1, 0, Transcript::Main), "{what}: register's γ follows σ_TM");
        let kappa_4 = &c.sites[fork_at - 1];
        assert!(kappa_4.role.starts_with("kappa_4") && kappa_4.multiplicity == 1 && fork.multiplicity == 1, "{what}: DL-B's last site is κ_4");
        if c.lp == 0 {
            assert!(sites::within_target(kappa_4.loss, kappa_4.grind_bits, kappa_4.field), "{what}: κ_4's address above 2^-128");
            assert!(sites::within_target(fork.loss + register.loss, fork.grind_bits, register.field), "{what}: the fork address above 2^-128");
        }
        let worded: Vec<&Site> = c.sites.iter().filter(|s| s.message_words.is_some()).collect();
        assert_eq!(worded.len(), 2, "{what}: two sites fix their words");
        let alpha = worded[1];
        assert_eq!((alpha.stage.as_str(), alpha.role.as_str(), alpha.transcript, alpha.fresh), ("7.2 Mosaic", "alpha", Transcript::Main, true), "{what}");
        assert_eq!(alpha.message_words, Some(c.w_f as usize + 4), "{what}: the Shout tree's w_f leaf values, then δ_TM's 4, before Mosaic's α");
        for (t, _, runs, _) in instances(c) {
            assert!(runs.iter().all(|r| r.transcript == t), "{what}: {t:?}'s runs");
        }
        assert!(c.sites.iter().all(|s| c.runs[s.runs[0]].transcript == s.transcript && c.runs[s.runs[1]].transcript == s.transcript), "{what}: a run never crosses instances");
    }
    assert!(lanes > 0 && paired > 0);
    let grid = &data().ledger["grid"];
    let pair_free = &grid["trees_m_fork_without_pair_table"];
    assert!(pair_free["configurations"].as_u64().unwrap() > 0, "the grid's pair-free Trees M forks");
    for rate in [&pair_free["kappa_4_rate_log2"], &pair_free["fork_address_rate_log2"], &grid["worst_physical_address_rate_log2"]] {
        assert!(rate.as_f64().unwrap() <= -128.0, "the grid's physical addresses within 2^-128");
    }
    assert!(grid["physical_addresses_checked"].as_u64().unwrap() >= grid["runs_checked"].as_u64().unwrap(), "labels only split runs");
    eprintln!("J4l: {lanes} census cases with a Trees M lane, {paired} of them with the pair table's tree");
}

/// The run check is per squeeze run: on every run at exactly 2^-128 with grinding, one grinding bit fewer is above the
/// target; joining any run to the run before it (its absorb boundary lost) is reported by the comparison always, and
/// by the run check exactly when the merged run is above the target for the earlier run's gate.
#[test]
fn a_weaker_gate_or_a_lost_boundary_is_caught_per_run() {
    let (mut gates, mut joins, mut over) = (0, 0, 0);
    for c in &data().census.cases {
        for (t, inst, _, _) in instances(c) {
            let what = format!("{} n = {} P = {} ({t:?})", c.shape, c.n, c.ops);
            let draws = draws_of(&inst);
            let runs = sites::check_runs(&draws, &inst).expect("the data's own runs");
            for r in runs.iter().filter(|r| r.gate_bits > 0 && sites::rate_log2(r.loss, r.gate_bits) == -128.0) {
                let mut weaker = draws.clone();
                weaker[r.first].grind_bits -= 1;
                assert!(sites::check_runs(&weaker, &inst).is_err(), "{what}: one grinding bit fewer at draw {}", r.first);
                assert!(sites::compare(&weaker, &inst).is_err());
                gates += 1;
            }
            // Only within the instance: its first run starts it whatever its boundary.
            for (i, r) in runs.iter().enumerate().skip(1) {
                let prev = &runs[i - 1];
                let mut joined = draws.clone();
                joined[r.first] = Draw { fresh: false, grind_bits: 0, ..joined[r.first] };
                let merged_ok = prev.field == r.field && sites::within_target(prev.loss + r.loss, prev.gate_bits, prev.field);
                assert_eq!(sites::check_runs(&joined, &inst).is_ok(), merged_ok, "{what}: run {i} joined to run {}", i - 1);
                assert!(sites::compare(&joined, &inst).is_err(), "{what}: run {i} joined");
                joins += 1;
                over += !merged_ok as usize;
            }
        }
    }
    assert!(gates > 0 && over > 0);
    eprintln!("J4l: {gates} weakened gates caught; {joins} lost boundaries caught by the comparison, {over} of them over the target");
}

// ---------------------------------------------------------------------------------------------------------------------
// The recorder on a replay
// ---------------------------------------------------------------------------------------------------------------------

/// A verifier transcript that accepts everything: the replay drives the recorder with the data's own structure.
struct Replay;

impl VerifierTr for Replay {
    fn recv(&mut self, n: usize) -> Result<Vec<K>> {
        Ok(vec![K::from_raw(0); n])
    }
    fn challenge(&mut self) -> K {
        K::from_raw(1)
    }
    fn check_grind(&mut self, _bits: u32) -> Result<()> {
        Ok(())
    }
}

impl Labeled for Replay {
    fn label(&mut self, _bytes: &[u8]) {}
}

/// How the replay deviates from the data at one draw.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    NoMessage(usize),
    OneMore(usize),
    OtherGrind(usize),
    Stop(usize),
    /// The round message at a draw `delta` words longer (or shorter): another degree, or the other challenge set's
    /// message format.
    RoundWords(usize, isize),
    /// The draw over the other challenge set (an F_p site drawn over K, or a K site through the F_p codec).
    OtherField(usize),
}

/// Drives `Recorder<Replay>` through one instance's draws as a verifier would: before a fresh draw a round message
/// (`sites::round_words`: d words over K, d + 1 over F_p), the words the site fixes (`message_words`: δ_M's 4 before
/// DL-B's γ, the Shout tree's leaf values and δ_TM's 4 before Mosaic's α), or one element before any other fresh draw, and the grinding check when the site grinds; then the
/// challenges (single draws through `challenge`, others through `challenges`; an F_p site's through the F_p codec,
/// `challenge_fp` / `challenges_fp`, which announces them; labels between stages).
fn replay(sites: &[Site], fault: Fault) -> Vec<Draw> {
    let mut tr = Recorder::new(Replay);
    let mut stage = "";
    for (k, (s, round)) in sites::expand(sites).enumerate() {
        if fault == Fault::Stop(k) {
            break;
        }
        if s.stage != stage {
            tr.label(s.stage.as_bytes());
            stage = &s.stage;
        }
        if s.fresh && fault != Fault::NoMessage(k) {
            let fixed = if round == 0 { s.message_words } else { None };
            let words = fixed.or(sites::round_words(s)).unwrap_or(1);
            let words = match fault {
                Fault::RoundWords(at, delta) if at == k => words.checked_add_signed(delta).unwrap(),
                _ => words,
            };
            tr.recv(words).unwrap();
        }
        let grind = if fault == Fault::OtherGrind(k) { s.grind_bits + 1 } else { s.grind_bits };
        tr.check_grind(grind).unwrap();
        let m = if fault == Fault::OneMore(k) { s.elements + 1 } else { s.elements };
        let fp = (s.field == sites::Field::Fp) != (fault == Fault::OtherField(k));
        match (fp, m) {
            (false, 1) => {
                tr.challenge();
            }
            (false, _) => {
                tr.challenges(m);
            }
            (true, 1) => {
                tr.challenge_fp();
            }
            (true, _) => {
                tr.challenges_fp(m);
            }
        }
    }
    tr.into_parts().1
}

/// J4.0's observer hook (skeleton ea8377454): the F_p codec announces its draws, the recorder takes each
/// announcement at the next draw and forwards it to the transcript it wraps; K draws are not announced.
#[test]
fn the_recorder_takes_the_f_p_codecs_announcements() {
    let mut tr = Recorder::new(Recorder::new(Replay));
    tr.challenges_fp(3);
    tr.challenge();
    tr.challenge_fp();
    tr.challenges(2);
    let (inner, outer) = tr.into_parts();
    let fields = |d: &[Draw]| d.iter().map(|d| (d.field, d.elements)).collect::<Vec<_>>();
    let want = vec![(sites::Field::Fp, 3), (sites::Field::K, 1), (sites::Field::Fp, 1), (sites::Field::K, 2)];
    assert_eq!(fields(&outer), want);
    assert_eq!(fields(inner.draws()), want, "forwarded to the wrapped recorder");
}

#[test]
fn the_recorder_and_the_comparison_on_a_replay_of_every_case() {
    let mut fixed = 0;
    for c in &data().census.cases {
        for (t, inst, data_runs, _) in instances(c) {
            let what = format!("{} n = {} P = {} ({t:?})", c.shape, c.n, c.ops);
            let draws = replay(&inst, Fault::None);
            sites::compare(&draws, &inst).unwrap_or_else(|e| panic!("{what}: {e}"));
            let runs = sites::check_runs(&draws, &inst).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(runs.len(), data_runs.len(), "{what}");
            // Every deviation at a draw is reported at that draw: a missing message on a fresh draw, an extra element,
            // other grinding, the other challenge set, a truncated transcript.
            let total = draws.len();
            for k in [0, 1, total / 3, total / 2, total - 1] {
                let fresh_with_no_grind = {
                    let (s, _) = sites::expand(&inst).nth(k).unwrap();
                    s.fresh && s.grind_bits == 0
                };
                let mut faults = vec![Fault::OneMore(k), Fault::OtherGrind(k), Fault::OtherField(k), Fault::Stop(k)];
                if fresh_with_no_grind && k > 0 {
                    faults.push(Fault::NoMessage(k));
                }
                for f in faults {
                    let err = sites::compare(&replay(&inst, f), &inst).expect_err("a deviation is detected");
                    if !matches!(f, Fault::Stop(_)) {
                        assert!(err.starts_with(&format!("draw {k} ")), "{what}: {err}");
                    }
                }
            }
            // A round of another degree, from a site's second round on: one word more, or one fewer, is reported at
            // that draw; an F_p round sent in K's compressed format (d words) is reported too.
            let expanded: Vec<(&Site, usize)> = sites::expand(&inst).collect();
            let mut rounds = 0;
            for (k, &(s, round)) in expanded.iter().enumerate().filter(|(_, (s, r))| s.degree.is_some() && *r == 1) {
                for delta in [1isize, -1] {
                    let err = sites::compare(&replay(&inst, Fault::RoundWords(k, delta)), &inst).expect_err("another degree");
                    assert!(err.starts_with(&format!("draw {k} ")), "{what}: {}: {err}", s.role);
                }
                if s.field == sites::Field::Fp {
                    assert_eq!(round, 1);
                    assert!(sites::compare(&replay(&inst, Fault::RoundWords(k, -1)), &inst).is_err(), "{what}: an F_p round as K");
                }
                rounds += 1;
            }
            assert!(rounds > 0);
            // The words a site fixes (δ_M's 4 before DL-B's γ; w_f + 4 before Mosaic's α): one word more, or one fewer, is
            // reported at that draw.
            for (k, &(s, _)) in expanded.iter().enumerate().filter(|(_, (s, r))| s.message_words.is_some() && *r == 0) {
                for delta in [1isize, -1] {
                    let err = sites::compare(&replay(&inst, Fault::RoundWords(k, delta)), &inst).expect_err("other words");
                    assert!(err.starts_with(&format!("draw {k} ")), "{what}: {}: {err}", s.role);
                }
                fixed += 1;
            }
        }
    }
    assert_eq!(fixed, 2 * data().census.cases.iter().filter(|c| c.has_m_lane()).count(), "two sites fix their words per lane case");
}

// ---------------------------------------------------------------------------------------------------------------------
// The implemented verifier, recorded (J16)
// ---------------------------------------------------------------------------------------------------------------------

/// A census case by its parameters: the shape, n, P, ℓ and ℓ′ (0: no table), U (log2 bits), the trusted-advice flag
/// and ℓ_g (none: ℓ_g = ℓ, the full table).
#[derive(Clone, Copy, Debug)]
struct Key {
    shape: &'static str,
    n: usize,
    ops: u16,
    l: usize,
    lp: usize,
    u: Option<u32>,
    ta: bool,
    l_g: Option<usize>,
}

impl Key {
    /// The case with the general-row prefix ℓ_g.
    const fn prefix(self, l_g: usize) -> Key {
        Key { l_g: Some(l_g), ..self }
    }
}

/// The one census case of `k`.
fn case_of(k: Key) -> &'static Case {
    let l_g = k.l_g.unwrap_or(k.l);
    let mut it = data().census.cases.iter().filter(|c| {
        (c.shape.as_str(), c.n, c.ops(), c.l, c.lp, c.l_g, c.u_log_bits, c.trusted_advice) == (k.shape, k.n, k.ops, k.l, k.lp, l_g, k.u, k.ta)
    });
    let c = it.next().unwrap_or_else(|| panic!("no census case {k:?}"));
    assert!(it.next().is_none(), "two census cases {k:?}");
    c
}

/// Whether `rec` matches case `c` on every instance as a pair: each instance the recording has is the case's draw for
/// draw (`sites::compare`), and the case has sites on exactly the instances recorded (lane presence included).
fn matches(rec: &census::Recording, c: &Case) -> bool {
    Transcript::ALL.iter().all(|&t| {
        let sites = c.sites_of(t);
        match rec.of(t) {
            None => sites.is_empty(),
            Some(draws) => !sites.is_empty() && sites::compare(draws, &sites).is_ok(),
        }
    })
}

/// J16 on one census case: an honest frontend proof of exactly its configuration (`testkit::census`: every dimension
/// the case fixes checked against it), the implemented verifier (`frontend::verify_with`) recorded on it per transcript
/// instance, each instance's draws equal to the case's sites of that instance (`sites::compare`) and its own squeeze
/// runs within 2^-128 per query (`sites::check_runs`), the instances' runs the case's in number.
fn live(k: Key) {
    let c = case_of(k);
    let what = format!("{} n = {} P = {} l = {} l' = {} l_g = {}", c.shape, c.n, c.ops, c.l, c.lp, c.l_g);
    let start = std::time::Instant::now();
    let plan = census::Plan::of(c);
    let parts = census::parts::<magnetar::pcs::hash::DefaultHash>(&plan).unwrap_or_else(|e| panic!("{what}: {e}"));
    census::check_shape(&parts, c).unwrap_or_else(|e| panic!("{what}: {e}"));
    let built = start.elapsed().as_secs_f64();
    let rec = census::record(&parts).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(rec.m_lane.is_some(), c.has_m_lane(), "{what}: the recording's M lane");
    assert_eq!(rec.trees_m_lane.is_some(), c.has_trees_m_lane(), "{what}: the recording's Trees M lane");
    let (mut draws, mut runs) = (0, 0);
    for t in Transcript::ALL {
        let sites = c.sites_of(t);
        let Some(got) = rec.of(t) else {
            assert!(sites.is_empty(), "{what}: no {t:?} recording, {} census sites on it", sites.len());
            continue;
        };
        sites::compare(got, &sites).unwrap_or_else(|e| panic!("{what}: {t:?}: the live verifier differs from the census: {e}"));
        if t == Transcript::Main {
            let mut children = Vec::new();
            let mut leaves = Vec::new();
            for ((site, _), draw) in sites::expand(&sites).zip(got).filter(|((site, _), _)| site.stage == "Trees A") {
                match site.role.as_str() {
                    "layer 2 batching gamma" | "layer 3 batching gamma" => leaves.push(draw.received),
                    role if role.ends_with(" sigma") => children.push(draw.received),
                    _ => {}
                }
            }
            assert_eq!(children, [8, 8, 4, 2, 2], "{what}: each active tree opens two children before its fold");
            assert_eq!(leaves, [3, 6], "{what}: the load/store offset opening is shared, then the shift bits open");
        }
        runs += sites::check_runs(got, &sites).unwrap_or_else(|e| panic!("{what}: {t:?}: {e}")).len();
        draws += got.len();
    }
    assert_eq!(runs, c.run_count, "{what}");
    // The recording identifies its case: as a triple of instances it matches no other census case except the twin of a
    // case without an M table, which differs from it only in P (J13.2: at ℓ = 0 the sites are P = 0's, P is data).
    for o in data().census.cases.iter().filter(|o| !std::ptr::eq(*o, c)) {
        let twin = c.l == 0
            && o.l == 0
            && (o.shape.as_str(), o.n, o.lp, o.u_log_bits, o.trusted_advice, o.w_f, o.l_ram, o.program_mode.as_str())
                == (c.shape.as_str(), c.n, c.lp, c.u_log_bits, c.trusted_advice, c.w_f, c.l_ram, c.program_mode.as_str());
        assert_eq!(matches(&rec, o), twin, "{what}: against {} n = {} P = {} l = {} l' = {} l_g = {}", o.shape, o.n, o.ops, o.l, o.lp, o.l_g);
    }
    eprintln!(
        "J16: {what}: the live verifier's {draws} draws ({} on the M lane, {} on the Trees M lane) and {runs} squeeze runs are the census case's (parts {built:.1} s, prove and record {:.1} s)",
        rec.m_lane.as_ref().map_or(0, |d| d.len()),
        rec.trees_m_lane.as_ref().map_or(0, |d| d.len()),
        start.elapsed().as_secs_f64() - built
    );
}

/// The census cases recorded live, one test each (attributes pass through: `#[ignore]` for the heavy ones), and the
/// list of their keys, [`LIVE`].
macro_rules! live {
    ($($(#[$attr:meta])* $name:ident: $key:expr;)*) => {
        /// Every census case the `live!` list records.
        const LIVE: &[Key] = &[$($key),*];
        $(
            #[test]
            $(#[$attr])*
            fn $name() {
                live($key);
            }
        )*
    };
}

const FULL: u16 = 0x1fff;
/// DIVU's `mop` bit (rv64m.md M2).
const DIVU: u16 = 1 << 6;

const fn key(shape: &'static str, n: usize, ops: u16, l: usize, lp: usize, u: Option<u32>, ta: bool) -> Key {
    Key { shape, n, ops, l, lp, u, ta, l_g: None }
}

live! {
    live_small_n17_p0: key("small", 17, 0, 0, 0, None, false);
    live_small_n20_p0: key("small", 20, 0, 0, 0, None, false);
    live_small_n17_full: key("small", 17, FULL, 11, 0, None, false);
    live_small_n20_full: key("small", 20, FULL, 14, 0, None, false);
    live_small_n17_full_split_prefix: key("small", 17, FULL, 14, 0, None, false).prefix(6);
    live_small_n17_full_whole_prefix: key("small", 17, FULL, 14, 0, None, false).prefix(14);
    live_point1_n17_p0: key("point1", 17, 0, 0, 0, None, true);
    live_point1_n17_full: key("point1", 17, FULL, 11, 0, Some(25), true);
    live_point1_n20_p0: key("point1", 20, 0, 0, 0, None, true);
    live_point1_n20_full: key("point1", 20, FULL, 14, 0, Some(25), true);
    live_point1_n20_p0_no_trusted_advice: key("point1", 20, 0, 0, 0, None, false);
    live_point1_n20_full_no_trusted_advice: key("point1", 20, FULL, 14, 0, Some(25), false);
    live_point1_n20_full_design_c: key("point1", 20, FULL, 14, 9, Some(25), true);
    live_point1_n20_mul_mulhu_design_c: key("point1", 20, PAIR, 14, 9, Some(25), true);
    live_point1_n20_mul_mulhu_divu_design_c: key("point1", 20, PAIR | DIVU, 14, 9, Some(25), true);
    live_point1_n17_full_without_m_table: key("point1", 17, FULL, 0, 0, None, true);
    live_point1_n20_full_without_m_table: key("point1", 20, FULL, 0, 0, None, true);
    live_point2_n17_p0: key("point2", 17, 0, 0, 0, None, true);
    live_point2_n17_full: key("point2", 17, FULL, 11, 0, Some(16), true);
    live_point2_n20_p0: key("point2", 20, 0, 0, 0, None, true);
    live_point2_n20_full: key("point2", 20, FULL, 14, 0, Some(16), true);
    #[ignore = "heavy: T = 2^22"]
    live_point1_n22_p0: key("point1", 22, 0, 0, 0, None, true);
    #[ignore = "heavy: T = 2^22"]
    live_point1_n22_full: key("point1", 22, FULL, 16, 0, Some(25), true);
    #[ignore = "heavy: T = 2^24"]
    live_point1_n24_p0: key("point1", 24, 0, 0, 0, None, true);
    #[ignore = "heavy: T = 2^24"]
    live_point1_n24_full: key("point1", 24, FULL, 18, 0, Some(25), true);
    #[ignore = "heavy: T = 2^22"]
    live_point2_n22_p0: key("point2", 22, 0, 0, 0, None, true);
    #[ignore = "heavy: T = 2^22"]
    live_point2_n22_full: key("point2", 22, FULL, 16, 0, Some(16), true);
    #[ignore = "heavy: T = 2^24"]
    live_point2_n24_p0: key("point2", 24, 0, 0, 0, None, true);
    #[ignore = "heavy: T = 2^24"]
    live_point2_n24_full: key("point2", 24, FULL, 18, 0, Some(16), true);
}

/// The `live!` list names every census case a proof exists for (n ≥ `pcs::N_MIN`), each once, and no other: a case
/// added to the census at n ≥ 17 fails here until it is recorded live.
#[test]
fn the_live_list_names_every_census_case_with_a_proof() {
    use magnetar::zkvm::rom::MOp;
    assert_eq!(DIVU, 1 << MOp::Divu.mop_bit());
    let cases = &data().census.cases;
    let mut named = vec![false; cases.len()];
    for &k in LIVE {
        let c = case_of(k);
        let i = cases.iter().position(|o| std::ptr::eq(o, c)).unwrap();
        assert!(!named[i], "{k:?}: named twice in the live! list");
        named[i] = true;
    }
    for (c, named) in cases.iter().zip(named) {
        let proof = c.n >= magnetar::pcs::N_MIN;
        assert_eq!(
            named, proof,
            "{} n = {} P = {} l = {} l' = {} l_g = {}: {}",
            c.shape, c.n, c.ops, c.l, c.lp, c.l_g,
            if proof { "a census case with a proof missing from the live! list" } else { "no proof exists below N_MIN" }
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Claim lists
// ---------------------------------------------------------------------------------------------------------------------

/// J13.2's stage number of the claim behind a list entry: the last "(stage N" annotation, else its producer's name.
fn producer_stage(entry: &str) -> u32 {
    if let Some(at) = entry.rfind("(stage ") {
        let digits: String = entry[at + 7..].chars().take_while(char::is_ascii_digit).collect();
        return digits.parse().unwrap_or_else(|_| panic!("{entry}"));
    }
    let names: [(&str, u32); 16] = [
        ("Spartan", 3),
        ("Next", 4),
        ("boundary", 4),
        ("shift Router", 5),
        ("load Router", 5),
        ("store", 9),
        ("RAM Twist", 10),
        ("Prog.img", 10),
        ("T(", 10),
        ("Trees A", 11),
        ("DL-A", 12),
        ("DL-B", 13),
        ("M Router", 13),
        ("register Twist", 14),
        ("DL-C", 16),
        ("Shout", 17),
    ];
    names.iter().find(|(p, _)| entry.starts_with(p)).unwrap_or_else(|| panic!("no producer for {entry:?}")).1
}

/// The pool tag (`types::tag`) of J13.2's stage `stage`.
fn stage_tag(stage: u32) -> &'static str {
    match stage {
        3 => tag::SPARTAN,
        4 => tag::NEXT,
        5 => tag::ROUTERS,
        6..=8 => tag::MBLOCK,
        9 => tag::STORE,
        10 => tag::RAM,
        11 => tag::TREES_A,
        12 => tag::DL_A,
        13 => tag::DL_B,
        14 => tag::REGISTER,
        16 => tag::DL_C,
        17 => tag::SHOUT,
        s => panic!("stage {s} produces no pool claim"),
    }
}

/// The first entry of `list` whose producer comes before the previous entry's in production order (tag::ORDER).
fn out_of_order(list: &[String]) -> Option<usize> {
    let pos = |e: &String| tag::ORDER.iter().position(|&t| t == stage_tag(producer_stage(e))).unwrap();
    (1..list.len()).find(|&i| pos(&list[i]) < pos(&list[i - 1]))
}

fn list(shape: &Value, name: &str) -> Vec<String> {
    let v = shape[name].as_array().unwrap_or_else(|| panic!("claim list {name}"));
    v.iter().map(|e| e.as_str().expect("an identifier").to_string()).collect()
}

const LISTS: [&str; 9] = [
    "mosaic_cpu_without_U",
    "mosaic_cpu_with_U",
    "dl_a",
    "dl_c",
    "trusted_advice_slot",
    "shout_P0",
    "program_slot_P0",
    "shout_Pfull",
    "program_slot_Pfull",
];

/// J13.3's ordered claim lists ("claim_lists", normative by J4.4): every list in production order along the pool tags,
/// and J13.3's counts on the shape's own L and w_f: Mosaic's CPU part 26 + L + w_f + 2[U] (w_hi > 0), DL-A 1 + L,
/// DL-C five, Shout 15 without M operations and 16 with, the program slot two image claims, 21 register bits and the decoded field
/// V_i, the trusted-advice slot 2.
#[test]
fn claim_lists_are_in_production_order_with_j13_3s_counts() {
    let d = data();
    let shapes = d.ledger["claim_lists"].as_object().expect("claim_lists");
    assert!(!shapes.is_empty());
    for (name, s) in shapes {
        let (l_ram, w_f, w_hi) = (s["L"].as_u64().unwrap() as usize, s["w_f"].as_u64().unwrap() as usize, s["w_hi"].as_u64().unwrap());
        assert!(w_hi > 0, "the fixture shapes have w_pc > 16");
        for l in LISTS {
            let entries = list(s, l);
            assert_eq!(out_of_order(&entries), None, "{name} {l}: production order");
        }
        let count = |l: &str| list(s, l).len();
        assert_eq!(count("mosaic_cpu_without_U"), 26 + l_ram + w_f, "{name}");
        assert_eq!(count("mosaic_cpu_with_U"), 26 + l_ram + w_f + 2, "{name}");
        assert_eq!(count("dl_a"), 1 + l_ram, "{name}");
        assert_eq!(count("dl_c") as u64, d.ledger["a_registry"]["dl_c_claims"].as_u64().unwrap(), "{name}");
        assert_eq!((count("shout_P0"), count("shout_Pfull")), (15, 16), "{name}");
        assert_eq!((count("program_slot_P0"), count("program_slot_Pfull")), (2 + 11 + 21, 2 + 12 + 21), "{name}");
        assert_eq!(count("trusted_advice_slot"), 2, "{name}");
    }
}

/// The claim manifest the verifier checks DL-A's and DL-C's intake against (`zkvm::circuit::jolt::claim_lists`, read by
/// `take_checked`) is ledger-jolt.json's "claim_lists" at every shape it lists: the same lists, each identifier for
/// identifier in the same order, and each entry's pool tag the one of the stage its identifier names.
#[test]
fn the_verifiers_claim_manifest_is_the_ledgers_claim_lists() {
    let d = data();
    let shapes = d.ledger["claim_lists"].as_object().expect("claim_lists");
    assert!(!shapes.is_empty());
    for (name, s) in shapes {
        let (l_ram, w_f) = (s["L"].as_u64().unwrap() as usize, s["w_f"].as_u64().unwrap() as usize);
        let code = magnetar::zkvm::circuit::jolt::claim_lists(l_ram, w_f + 1);
        let mut names: Vec<&str> = code.keys().map(String::as_str).collect();
        let mut want = LISTS.to_vec();
        names.sort_unstable();
        want.sort_unstable();
        assert_eq!(names, want, "{name}: the manifest's lists");
        for l in LISTS {
            let ours = &code[l];
            let ids: Vec<&str> = ours.iter().map(|(id, _)| id.as_str()).collect();
            assert_eq!(ids, list(s, l), "{name} {l}: the manifest against ledger-jolt.json");
            for (id, by) in ours {
                assert_eq!(*by, stage_tag(producer_stage(id)), "{name} {l}: {id}'s pool tag");
            }
        }
    }
}

/// The order check catches two claims of different producers swapped (the data-level form of plan §4.3's forgery
/// "two claims of the pool swapped"; the pool-level one runs at I1).
#[test]
fn a_swap_of_two_producers_breaks_production_order() {
    let d = data();
    for (name, s) in d.ledger["claim_lists"].as_object().unwrap() {
        for l in LISTS {
            let entries = list(s, l);
            let (first, last) = (producer_stage(&entries[0]), producer_stage(entries.last().unwrap()));
            if stage_tag(first) == stage_tag(last) {
                continue; // one producer (the trusted-advice slot): nothing to swap
            }
            let mut swapped = entries.clone();
            let k = entries.len() - 1;
            swapped.swap(0, k);
            assert!(out_of_order(&swapped).is_some(), "{name} {l}");
        }
    }
}

/// The census sites batch exactly the claims J13.3 counts: Mosaic's α (its CPU part 26 + L + w_f + 2[U] with w_hi > 0,
/// 23 + L + w_f + 2[U] without, plus the RV64IMAC protocol's M claims of P's class ([`m_claims`]: 15 + n for the full
/// set), n more with a pair table), DL-A's γ (1 + L), DL-C's γ (five), Shout's γ (15, or 16 with M
/// operations), the program slot's α (34 or 35, in committed mode only) and the trusted-advice slot's (2, with
/// trusted advice only); at the shapes with "claim_lists" these are also the lists' lengths.
#[test]
fn the_census_sites_batch_the_listed_claims() {
    let d = data();
    let dl_c = d.ledger["a_registry"]["dl_c_claims"].as_u64().unwrap() as usize;
    for c in &d.census.cases {
        let what = format!("{} n = {} P = {} {} {}", c.shape, c.n, c.ops, c.program_mode, if c.trusted_advice { "with T" } else { "without T" });
        // Shout's M Router claim, the claim lists and Mosaic's M claims follow the M table (ℓ ≠ 0), not P.
        let (l_ram, w_f, full) = (c.l_ram as usize, c.w_f as usize, c.l != 0);
        let w_pc = w_f + 1;
        let w_hi = if w_pc <= 16 { 0 } else { (w_pc - 16).next_power_of_two() };
        let u = c.u_log_bits.is_some();
        let mosaic_cpu = if w_hi > 0 { 26 } else { 23 } + l_ram + w_f + 2 * u as usize;
        let shout = if full { 16 } else { 15 };
        let at = |stage: &str, role: &str| c.site(stage, role).elements;
        // The RV64IMAC protocol's M claims of P's class, and n more with a pair table (design C, l' > 0).
        let m_claims = if full { m_claims(c.ops(), c.n) + if c.lp > 0 { c.n } else { 0 } } else { 0 };
        assert_eq!(at("7.2 Mosaic", "alpha"), mosaic_cpu + m_claims, "{what}: Mosaic");
        assert_eq!(at("DL-A broadcast", "gamma"), 1 + l_ram, "{what}: DL-A");
        assert_eq!(at("DL-C broadcast", "gamma"), dl_c, "{what}: DL-C");
        assert_eq!(at("5.8 Shout", "gamma"), shout, "{what}: Shout");
        let has = |stage: &str| c.sites.iter().any(|s| s.stage == stage);
        assert_eq!(has("7.4 program slot Mosaic"), c.program_mode == "committed", "{what}: the program slot");
        if c.program_mode == "committed" {
            assert_eq!(at("7.4 program slot Mosaic", "alpha"), 2 + shout - 4 + 21, "{what}: program slot");
        }
        assert_eq!(has("7.4 trusted-advice slot Mosaic"), c.trusted_advice, "{what}: the trusted-advice slot");
        if c.trusted_advice {
            assert_eq!(at("7.4 trusted-advice slot Mosaic", "alpha"), 2, "{what}: trusted advice");
        }
        // The lists, where the ledger has them for the shape.
        let s = &d.ledger["claim_lists"][c.shape.as_str()];
        if s.is_object() {
            assert_eq!((s["L"].as_u64(), s["w_f"].as_u64()), (Some(l_ram as u64), Some(w_f as u64)), "{what}");
            assert_eq!(list(s, if u { "mosaic_cpu_with_U" } else { "mosaic_cpu_without_U" }).len(), mosaic_cpu, "{what}");
            assert_eq!(list(s, "dl_a").len(), 1 + l_ram, "{what}");
            assert_eq!(list(s, "dl_c").len(), dl_c, "{what}");
            let (sl, pl) = if full { ("shout_Pfull", "program_slot_Pfull") } else { ("shout_P0", "program_slot_P0") };
            assert_eq!((list(s, sl).len(), list(s, pl).len()), (shout, 2 + shout - 4 + 21), "{what}");
            assert_eq!(list(s, "trusted_advice_slot").len(), 2, "{what}");
        }
    }
}

/// A case without an M table under a nonzero P (the full set at ℓ = 0: a run without M cycles, J2.3) has the sites,
/// the runs and the layout of the P = 0 case at the same shape, n, slots and U, site for site: P is data (the program
/// key, the statement digest), not a site (J13.2).
#[test]
fn a_case_without_an_m_table_has_the_sites_of_p_0() {
    let cases = &data().census.cases;
    let without: Vec<&Case> = cases.iter().filter(|c| c.l == 0 && c.ops() != 0).collect();
    let at: Vec<_> = without.iter().map(|c| (c.shape.as_str(), c.n, c.ops(), c.trusted_advice)).collect();
    assert_eq!(at, [("point1", 17, 0x1fff, true), ("point1", 20, 0x1fff, true)], "the full set without an M table");
    for c in without {
        let twin = |o: &&Case| {
            o.ops() == 0
                && (o.shape.as_str(), o.n, o.lp, o.u_log_bits, o.program_mode.as_str(), o.trusted_advice, o.n_p_logical, o.n_t_logical)
                    == (c.shape.as_str(), c.n, c.lp, c.u_log_bits, c.program_mode.as_str(), c.trusted_advice, c.n_p_logical, c.n_t_logical)
        };
        let mut controls = cases.iter().filter(twin);
        let control = controls.next().unwrap_or_else(|| panic!("{} n = {}: no P = 0 control", c.shape, c.n));
        assert!(controls.next().is_none());
        let what = format!("{} n = {}", c.shape, c.n);
        assert_eq!(c.sites, control.sites, "{what}: the sites");
        assert_eq!(c.runs, control.runs, "{what}: the runs");
        assert_eq!((c.n_g, c.sigma_l, c.site_count, c.run_count), (control.n_g, control.sigma_l, control.site_count, control.run_count), "{what}");
        sites::compare(&replay(&c.sites, Fault::None), &control.sites).unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}

/// MUL and MULHU (`mop` bits, rv64m.md M2): the operations a pair table needs.
const PAIR: u16 = 1 << 0 | 1 << 3;

/// The RV64IMAC protocol's M claims in Mosaic's α for an operation set P != 0 (rv64m.md M15: the transcript depends on P
/// only through whether it contains a multiplication, a division and a signed division; Mosaic 87 + n, 86 + n, 84 + n
/// over the protocol's 72 CPU claims): 15 + n with a signed division (DIV, REM, DIVW, REMW), 14 + n with unsigned
/// divisions only, 12 + n without a division (a multiplication only).
fn m_claims(ops: u16, n: usize) -> usize {
    use magnetar::zkvm::rom::MOp;
    let bits = |o: &[MOp]| o.iter().fold(0u16, |m, op| m | 1 << op.mop_bit());
    let division = bits(&[MOp::Div, MOp::Divu, MOp::Rem, MOp::Remu, MOp::Divw, MOp::Divuw, MOp::Remw, MOp::Remuw]);
    let signed = bits(&[MOp::Div, MOp::Rem, MOp::Divw, MOp::Remw]);
    assert_eq!(PAIR, bits(&[MOp::Mul, MOp::Mulhu]));
    n + if ops & signed != 0 {
        15
    } else if ops & division != 0 {
        14
    } else {
        12
    }
}

/// The stage segments J4's lanes check their stage's verifier against (`Case::segment`) exist and are contiguous in
/// every case, each starting at an absorb boundary or joining the run before. The register-selector tree over the
/// program rows (J9.4) runs in committed mode only, between Shout and its fetch tree.
#[test]
fn every_stage_segment_is_contiguous() {
    const SELECTORS: &str = "Program register selectors";
    let stages = [
        "5.1 Spartan",
        "5.2 Next",
        "shift/load Routers",
        "5.7 RAM Twist",
        "Trees A",
        "DL-A",
        "5.6 register Twist",
        "DL-C",
        "5.8 Shout",
        SELECTORS,
        "Shout tree",
        "7.2 Mosaic",
    ];
    for c in &data().census.cases {
        let committed = c.program_mode == "committed";
        let mut last = 0;
        for st in stages {
            if st == SELECTORS && !committed {
                let what = format!("{} n = {}", c.shape, c.n);
                let absent = c.sites.iter().all(|s| s.stage != st);
                assert!(absent, "{what}: {st} in full-program mode");
                continue;
            }
            let seg: &[Site] = c.segment(st);
            assert!(seg[0].index >= last, "{} n = {}: {st} after the stage before it (J13.2)", c.shape, c.n);
            last = seg[0].index;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Rows per slot and backend (J10.5) and the combined error
// ---------------------------------------------------------------------------------------------------------------------

fn f64_of(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("a number: {v}"))
}

/// J10.5 at the ledger's fixture shapes: each slot's PCS row is c_S = max(n_S − 7, c_min(B)) (n_S: G's n_G for the
/// trace, the logical n_P and n_T for the program and trusted-advice slots), and a layout is admitted iff every slot
/// has a row of the backend (c_S <= its largest certified row); then the combined interactive error is the frontend's
/// plus one opening per slot at its row (Akita's per-row figure; a hash backend's trace row, or its precommitted row
/// for the precommitted slots). The row bounds are read from the ledger's imported tables.
#[test]
fn slot_rows_and_the_combined_error_follow_j10_5() {
    let d = data();
    let akita_rows = d.ledger["akita_rows"].as_object().expect("akita_rows");
    let akita_bounds = d.ledger["backend_summary"]["akita"]["rows"].as_array().expect("Akita's rows");
    let (mut checked, mut refused) = (0, 0);
    for s in d.ledger["shapes"].as_array().expect("shapes") {
        let backends = s["backends"].as_object().expect("backends");
        if backends.is_empty() {
            continue;
        }
        let what = format!("{} n = {} P = {}", s["shape"], s["n"], s["P"]);
        let n_s = [("trace", s["layout"]["n_G"].as_u64().unwrap()), ("program", s["n_P"].as_u64().unwrap()), ("trusted_advice", s["n_T"].as_u64().unwrap())];
        // The frontend's interactive error: ΣL 2^-128, plus BitZ's κ₀ when the M block is there.
        let sum = &s["summary"];
        let mut frontend = sum["sigma_L"].as_u64().unwrap() as f64 * 2f64.powi(-128);
        if let Some(k0) = sum["kappa0_log2"].as_f64() {
            frontend += 2f64.powf(k0);
        }
        assert!((frontend.log2() - f64_of(&sum["interactive_error_log2"])).abs() < 1e-9, "{what}: the frontend's error");
        for (name, b) in backends {
            let (c_min, c_max) = if name == "akita" {
                (akita_bounds[0].as_u64().unwrap(), akita_bounds[1].as_u64().unwrap())
            } else {
                let t = &d.ledger["backends"][name.as_str()];
                (t["min_log_carriers"].as_u64().unwrap(), t["max_log_carriers"].as_u64().unwrap())
            };
            let rows: Vec<(&str, u64)> = n_s.iter().map(|&(slot, n)| (slot, n.saturating_sub(7).max(c_min))).collect();
            let admitted = rows.iter().all(|&(_, r)| r <= c_max);
            assert_eq!(b["admitted"].as_bool(), Some(admitted), "{what} {name}: admission");
            checked += 1;
            if !admitted {
                refused += 1;
                continue;
            }
            let mut total = frontend;
            for &(slot, row) in &rows {
                assert_eq!(b["rows"][slot].as_u64(), Some(row), "{what} {name}: the {slot} slot's row");
                let entry = if name == "akita" {
                    &akita_rows[&row.to_string()]
                } else {
                    let table = &d.ledger["backends"][name.as_str()]["rows"];
                    let role = if slot == "trace" { "trace" } else { "precommitted" };
                    &table[role][row.to_string().as_str()]
                };
                total += 2f64.powf(f64_of(&entry["interactive_error_log2"]));
            }
            assert!((total.log2() - f64_of(&b["combined_interactive_log2"])).abs() < 1e-9, "{what} {name}: the combined error");
        }
    }
    assert!(checked > 0);
    eprintln!("J4l: {checked} (shape, backend) layouts: rows per J10.5 and the combined error; {refused} NotAdmitted");
}

/// J10.5 on the census cases' own layouts (one, two or three slots: the trace alone in full-program mode without
/// trusted advice, with the program slot in committed mode, with the trusted-advice slot): each slot's row
/// c_S = max(n_S − 7, c_min(B)) is a certified row of every backend, present in its imported table (Akita's per-row
/// figures; a hash backend's trace rows for the trace and its precommitted rows for the other slots).
#[test]
fn every_census_layout_has_certified_rows_per_j10_5() {
    let d = data();
    let akita_rows = d.ledger["akita_rows"].as_object().expect("akita_rows");
    let summary = d.ledger["backend_summary"].as_object().expect("backend_summary");
    let mut checked = 0;
    for c in &d.census.cases {
        let what = format!("{} n = {} P = {} {} {}", c.shape, c.n, c.ops, c.program_mode, c.trusted_advice);
        let mut slots = vec![("trace", c.n_g)];
        slots.extend(c.n_p_logical.map(|n| ("program", n)));
        slots.extend(c.n_t_logical.map(|n| ("trusted_advice", n)));
        assert_eq!(slots.len(), 1 + (c.program_mode == "committed") as usize + c.trusted_advice as usize, "{what}");
        for (name, s) in summary {
            let bounds = &s["rows"];
            let (c_min, c_max) = (bounds[0].as_u64().unwrap() as usize, bounds[1].as_u64().unwrap() as usize);
            for &(slot, n_s) in &slots {
                let row = n_s.saturating_sub(7).max(c_min);
                assert!(row <= c_max, "{what} {name}: the {slot} slot's row 2^{row} is not certified");
                let present = if name == "akita" {
                    akita_rows.contains_key(&row.to_string())
                } else {
                    let role = if slot == "trace" { "trace" } else { "precommitted" };
                    d.ledger["backends"][name.as_str()]["rows"][role].get(row.to_string()).is_some()
                };
                assert!(present, "{what} {name}: no imported row 2^{row} for the {slot} slot");
                checked += 1;
            }
        }
    }
    eprintln!("J4l: {checked} (census case, backend, slot) rows certified per J10.5");
}
