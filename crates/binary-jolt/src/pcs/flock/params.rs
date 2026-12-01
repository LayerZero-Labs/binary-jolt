//! The backend's profiles and the rows they certify: one Ligerito configuration per slot size, derived from the
//! vendored Flock fork and checked by Flock's own validator.
//!
//! - **slim**, **fast** (the review's `r129`): Flock's `derive_profile` ladder for (m, profile) (Johnson
//!   regime, η = 0.02, two OOD points per recursive level, F256 folds), with every query count re-derived at 129 bits
//!   (Flock's strict count `floor((129 − 16) / per-query bits) + 1` behind the 16-bit query PoW), every claim-batching
//!   PoW raised by one bit, the ring-switch PoW 4 bits and the transport-batching PoW 8 bits (its run holds z₀). With F1 (the
//!   commitment's two out-of-domain answers, `mod.rs`) and F2b (the fork), every site is at least 129.10 bits
//!   (derive at 129); the ledger certifies 128.
//! - **ud** (P-UD, unique decoding; the flock review's D3, D4, D6, derived at 129): Flock's UDR ladder at L0 rate 1/4
//!   (`derive_paper_compatible`), 16-bit query PoW and the least query count whose query term reaches 113 bits, every
//!   batching PoW at least the bits that bring its site to 129, no OOD, no F1 (list size 1), ring-switch PoW 4 and no
//!   batching coefficient for its single claim (D4, the fork). As run in the prototype (ring switch 3, 112-bit queries)
//!   it certified 128 only.
//!
//! The Merkle hash is SHA-256 in every profile (the GPU path's tree, and the faster one on x86 with SHA-NI).

use flock_core::merkle::HashKind;
use flock_core::pcs::ligerito::{LigeritoProfile, LigeritoSecurityConfig, ProverConfig, SoundnessRegime, VerifierConfig};
use flock_core::pcs::{OpeningGrinding, PcsParams};

/// Bits per carrier: 2^7, the packing of Flock's commitment.
pub const LOG_PACKING: usize = 7;
/// The query proof of work at every level.
pub const QUERY_POW_BITS: usize = 16;
/// The derivation target of slim and fast (the ledger certifies 128).
pub const DERIVE_BITS: f64 = 129.0;
/// Johnson slack of Flock's profiles.
pub const ETA: f64 = 0.02;
/// The smallest and largest slot sizes (log2 carriers) with a row: m = log + 7 from 22 (Flock's smallest config) to
/// 38 (n = 30 at N = 2^(n+1)).
pub const LOG_MIN: u32 = 15;
pub const LOG_MAX: u32 = 31;

/// A profile of the backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProfileKind {
    Slim,
    Fast,
    Ud,
}

impl ProfileKind {
    pub fn name(self) -> &'static str {
        match self {
            ProfileKind::Slim => "slim-r129",
            ProfileKind::Fast => "fast-r129",
            ProfileKind::Ud => "ud2-r129",
        }
    }

    /// F1: the commitment's two out-of-domain points and answers, opened as packed-direct claims. Johnson profiles
    /// only: P-UD's list has one member, so the commitment binds P by itself.
    pub fn f1(self) -> bool {
        matches!(self, ProfileKind::Slim | ProfileKind::Fast)
    }

    /// The transport's grinding: ring switch (degree 7, 4 bits: the flock review's D3) and the batching of the claims (three with
    /// F1; P-UD's single claim has no coefficient, D4). The batching's squeeze run also holds L0's z₀ (the target is
    /// derived): 8 bits keep that run at 129 even when z₀ is charged as much as the batching (J3's per-run accounting,
    /// review), 7 bits did not (2^-128.36 for slim).
    pub fn opening_grinding(self) -> OpeningGrinding {
        let (ring_switch_bits, claim_batch_bits) = match self {
            ProfileKind::Slim | ProfileKind::Fast => (4, 8),
            ProfileKind::Ud => (4, 0),
        };
        OpeningGrinding { ring_switch_bits, claim_batch_bits, ..OpeningGrinding::per_challenge_128() }
    }

    fn flock_profile(self) -> LigeritoProfile {
        match self {
            ProfileKind::Slim => LigeritoProfile::Slim,
            ProfileKind::Fast => LigeritoProfile::Fast,
            // P-UD's ladder is derived, never Secure's embedded table; Secure is only the commitment's profile slot.
            ProfileKind::Ud => LigeritoProfile::Secure,
        }
    }
}

/// log2 of Flock's Johnson list bound L = 1/(2η√ρ) at rate 2^-rate (`johnson_interleaved_list_log2`).
pub fn johnson_list_log2(log_inv_rate: usize) -> f64 {
    let rho = (-(log_inv_rate as f64)).exp2();
    (1.0 / (2.0 * ETA * rho.sqrt())).log2()
}

/// Least λ >= 0 with 2^(log2_numerator − λ) < 1 (Flock's `strict_grinding_bits`).
pub fn strict_bits(log2_numerator: f64) -> usize {
    if log2_numerator < 0.0 {
        0
    } else {
        log2_numerator.floor() as usize + 1
    }
}

/// Least λ >= 0 with 2^(log2_numerator − 128 − λ) <= 2^-129: the PoW that derives a site of numerator
/// 2^log2_numerator over K at 129 bits.
pub fn derive_bits(log2_numerator: f64) -> usize {
    (log2_numerator + DERIVE_BITS - 128.0).ceil().max(0.0) as usize
}

/// ceil(log2 n) for n >= 1.
pub fn ceil_log2(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}

/// The per-query bits of a level, from Flock's own formula (`paper_predicted_bits` with one query).
fn per_query_bits(level: &flock_core::pcs::ligerito::LigeritoLevelConfig) -> f64 {
    let mut one = level.clone();
    one.queries = 1;
    one.paper_predicted_bits().1
}

/// The Ligerito configuration of `kind` for 2^m committed bits.
pub fn security_config(kind: ProfileKind, m: usize) -> Result<LigeritoSecurityConfig, String> {
    let mut sec = match kind {
        ProfileKind::Slim | ProfileKind::Fast => {
            let mut sec = LigeritoSecurityConfig::derive_profile(m, kind.flock_profile())?;
            for (i, level) in sec.levels.iter_mut().enumerate() {
                let per_query = per_query_bits(level);
                level.queries = ((DERIVE_BITS - QUERY_POW_BITS as f64) / per_query).floor() as usize + 1;
                level.claim_batch_grinding_bits += 1;
                // Flock derives the consistency PoW from its own count; the new count may need one bit more.
                let degree = ceil_log2(level.queries);
                let log2_degree = if degree <= 1 { 0.0 } else { (degree as f64).log2() };
                let required = strict_bits(johnson_list_log2(level.log_inv_rate) + log2_degree);
                level.consistency_batch_grinding_bits = level.consistency_batch_grinding_bits.max(required);
                level.refresh_diagnostics(i == 0);
            }
            sec
        }
        ProfileKind::Ud => {
            let mut sec = LigeritoSecurityConfig::derive_paper_compatible(m, 2, 128)?;
            let target = DERIVE_BITS - QUERY_POW_BITS as f64;
            for (i, level) in sec.levels.iter_mut().enumerate() {
                let per_query = per_query_bits(level);
                level.queries = (target / per_query).ceil() as usize;
                level.grinding_bits = QUERY_POW_BITS;
                // List size 1: a glue's numerator is 1, α's is ⌈log2 Q⌉ (the bound member only).
                let degree = ceil_log2(level.queries).max(1);
                level.consistency_batch_grinding_bits = derive_bits((degree as f64).log2());
                level.claim_batch_grinding_bits = level.claim_batch_grinding_bits.max(derive_bits(0.0));
                level.refresh_diagnostics(i == 0);
            }
            sec
        }
    };
    sec.hash = HashKind::Sha256.as_str().to_string();
    sec.validate()?;
    Ok(sec)
}

/// The certified rows: per line the profile (`slim`, `fast`, `ud`), log2 carriers and the SHA-256 of the row's
/// descriptor ([`SlotRow::descriptor`]), as the site checker certified them (`rows.pins`).
const ROW_PINS: &str = include_str!("rows.pins");

/// The row of `kind` at 2^log carriers is a certified one: `descriptor` hashes to its line of `rows.pins`.
pub fn check_row_pin(kind: ProfileKind, log: u32, descriptor: &[u8]) -> Result<(), String> {
    use sha2::Digest;
    let name = match kind {
        ProfileKind::Slim => "slim",
        ProfileKind::Fast => "fast",
        ProfileKind::Ud => "ud",
    };
    let digest: String = sha2::Sha256::digest(descriptor).iter().map(|b| format!("{b:02x}")).collect();
    let pin = ROW_PINS.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).find_map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        (f.len() == 3 && f[0] == name && f[1].parse::<u32>().ok() == Some(log)).then_some(f[2])
    });
    match pin {
        Some(pin) if pin == digest => Ok(()),
        Some(_) => Err(format!("the {} row for 2^{log} carriers is not its certified (pinned) row", kind.name())),
        None => Err(format!("no certified {} row for 2^{log} carriers", kind.name())),
    }
}

/// One slot's certified row: Flock's commitment parameters, the Ligerito ladder for the prover and the verifier, the
/// L0 cap depth and the transport's grinding.
#[derive(Clone, Debug)]
pub struct SlotRow {
    pub log_carriers: u32,
    /// 2^m committed bits, m = log_carriers + 7.
    pub m: usize,
    pub security: LigeritoSecurityConfig,
    pub pcs: PcsParams,
    pub prover: ProverConfig,
    pub verifier: VerifierConfig,
    pub cap_depth: usize,
    pub grinding: OpeningGrinding,
    pub f1: bool,
}

impl SlotRow {
    pub fn new(kind: ProfileKind, log_carriers: u32) -> Result<Self, String> {
        if !(LOG_MIN..=LOG_MAX).contains(&log_carriers) {
            return Err(format!("no {} row for 2^{log_carriers} carriers ({LOG_MIN}..={LOG_MAX})", kind.name()));
        }
        let m = log_carriers as usize + LOG_PACKING;
        let security = security_config(kind, m)?;
        let regime = security.levels[0].regime;
        if (regime == SoundnessRegime::JohnsonOod) != kind.f1() {
            return Err("profile and regime disagree".into());
        }
        let pcs = PcsParams {
            m,
            log_inv_rate: security.levels[0].log_inv_rate,
            log_batch_size: security.initial_k,
            profile: kind.flock_profile(),
            num_lanes: None,
            merkle_hash: HashKind::Sha256,
        };
        let (mut prover, mut verifier) = security.to_prover_verifier_configs()?;
        prover.merkle_hash = HashKind::Sha256;
        verifier.merkle_hash = HashKind::Sha256;
        let cap_depth = prover.level_zero_cap_depth();
        if verifier.level_zero_cap_depth() != cap_depth || prover.initial_k != pcs.log_batch_size {
            return Err("prover and verifier ladders disagree".into());
        }
        let row = SlotRow { log_carriers, m, security, pcs, prover, verifier, cap_depth, grinding: kind.opening_grinding(), f1: kind.f1() };
        if !super::schedule::every_grind_has_bits(&super::schedule::opening(&row, if row.f1 { 2 } else { 0 })) {
            return Err("a zero-bit proof of work in the schedule".into());
        }
        // The certified row, not merely the derived one: both keys are built from rows that pass this check (the `Pcs`
        // contract), so a drift of the derivation fails here instead of yielding a new identity.
        check_row_pin(kind, log_carriers, &row.descriptor()?)?;
        Ok(row)
    }

    /// log2 of the packed polynomial's length: the carrier coordinates.
    pub fn log_n(&self) -> usize {
        self.m - LOG_PACKING
    }

    /// The canonical description of the row, for the identity: the Ligerito TOML, the cap depth, the transport's
    /// grinding and F1.
    pub fn descriptor(&self) -> Result<Vec<u8>, String> {
        let mut out = self.security.to_toml_string()?.into_bytes();
        out.extend_from_slice(
            format!(
                "\n# magnetar: log_carriers={} cap_depth={} ring_switch_bits={} transport_batch_bits={} f1={}\n",
                self.log_carriers, self.cap_depth, self.grinding.ring_switch_bits, self.grinding.claim_batch_bits, self.f1
            )
            .as_bytes(),
        );
        Ok(out)
    }
}
