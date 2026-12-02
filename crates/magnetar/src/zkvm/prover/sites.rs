//! The Fiat–Shamir census of the implemented Jolt verifier (specs/binary-jolt/jolt/J13-fs.md J13.3
//! "Census (implementation)", J13.4): the ledger's census data as typed cases, a recorder of the implemented
//! verifier's transcript, the draw-by-draw comparison, and the per-squeeze-run check.
//!
//! The census data is `ledger-jolt-census.json`, written by `docs/security/artifacts/ledger_jolt.py` (J3-B's; its
//! sha256 is in `ledger-jolt.json` "census"): per case (J13.3's coverage: fixture shapes, program modes, with and
//! without trusted advice, P = 0 and the full set) every site in transcript order, then every squeeze run. A site of
//! multiplicity m is m
//! **draws** (rounds), each fresh; a non-fresh site's draw joins the run of the draw before it.
//!
//! The recorder ([`Recorder`]) wraps a verifier transcript and records each draw: its element count, the grinding
//! checked just before it, whether a prover message or a PoW nonce was absorbed since the previous draw (the absorb
//! boundary), and how many field elements were received since then. [`compare`] checks a recording against the census
//! data draw by draw: elements, grinding, freshness, the challenge set (K, or F_p when the F_p codec announced the draw
//! through `VerifierTr::observe_draw`), and the round message of every sumcheck round ([`round_words`]),
//! which fixes each round's degree, hence a lower bound on its loss (a round's loss is at least its degree; a role that
//! folds further checks into the round adds to it); both fields send d words (the compressed polynomial). [`check_runs`] forms the squeeze runs from the recording's own boundaries and
//! grinding with the ledger's losses, and checks every run within 2^-128 per query, exactly, per challenge set (the live
//! check, per run rather than per role).
//!
//! The challenge set of every draw is observed, rounds and the others alike (fpcheck's β ‖ τ and ρ are K draws mapped
//! to F_p by `protocol::FpVerifier`, a blanket impl over every verifier transcript): the F_p codec announces each F_p draw
//! with its element count through J4.0's no-op hook `VerifierTr::observe_draw` (skeleton ea8377454), the recorder
//! takes the announcement at the next draw, and a draw without one is over K. A rejection redraw of the codec
//! (probability below 2^-96 per element) is a draw of its own and would show as one the ledger does not list.
//!
//! With an M table the frontend draws on three transcript instances (J13.1): the main transcript, the M lane (the M
//! block and its digest δ_M), seeded by the main transcript's σ_M, and the Trees M lane (Trees M, the pair table's tree
//! and its digest δ_TM), seeded by the main transcript's σ_TM. Each site names its instance ([`Transcript`]); the
//! comparison and the run check take one instance's draws against that instance's sites ([`Case::sites_of`]), so a run
//! never crosses instances. The data's runs are indexed globally: the main instance's first, then the M lane's, then
//! the Trees M lane's.

use serde::Deserialize;

use crate::protocol::Labeled;
use crate::protocol::{DrawField, Result, VerifierTr, K};

/// The challenge set of a site: K = GF(2^128) (|C| = 2^128), or F_p with p = 2^128 − 2^32 + 22537 (fpcheck).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum Field {
    #[default]
    K,
    Fp,
}

/// The transcript instance a site is drawn on (J13.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
pub enum Transcript {
    /// The main transcript: the statement, the commitment, every stage but the M block, Mosaic and the openings.
    #[default]
    #[serde(rename = "main")]
    Main,
    /// The M lane: the M block on an instance of its own, seeded by σ_M after the commitment, ending with δ_M, which
    /// the main transcript receives before DL-B.
    #[serde(rename = "m lane")]
    MLane,
    /// The Trees M lane: Trees M and the pair table's tree on an instance of their own, seeded by σ_TM after DL-B,
    /// ending with δ_TM, which the main transcript receives before Mosaic's α.
    #[serde(rename = "trees m lane")]
    TreesMLane,
}

impl Transcript {
    /// The instances in the order of the data's runs.
    pub const ALL: [Transcript; 3] = [Transcript::Main, Transcript::MLane, Transcript::TreesMLane];
}

/// p of F_p (fpcheck's field).
pub const P_FP: u128 = u128::MAX - (1u128 << 32) + 22_538;

/// One site of the census data: `multiplicity` draws of `elements` challenges each.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Site {
    pub index: usize,
    pub stage: String,
    pub role: String,
    pub field: Field,
    /// "site", or "seed" (BitZ's Round 1 seed: its loss is the bound ⌈2^128 κ₀⌉, reported apart from ΣL).
    pub kind: String,
    pub elements: usize,
    pub multiplicity: usize,
    /// Loss per draw.
    pub loss: u64,
    pub degree: Option<u32>,
    pub grind_bits: u32,
    pub fresh: bool,
    /// The instance the site is drawn on.
    #[serde(default)]
    pub transcript: Transcript,
    /// The words received before the site's first draw, where the ledger fixes them for a site that is not a round,
    /// with an M table: 4 on DL-B's first γ (δ_M, the M lane's join) and w_f + 4 on Mosaic's α (the Shout tree's w_f
    /// leaf values, then δ_TM, the Trees M lane's join). [`compare`] checks them exactly.
    #[serde(default)]
    pub message_words: Option<usize>,
    /// The runs of the site's first and last draws (indices into [`Case::runs`]).
    pub runs: [usize; 2],
}

/// One squeeze run of the census data.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Run {
    pub gate_bits: u32,
    pub loss: u64,
    pub field: Field,
    #[serde(default)]
    pub transcript: Transcript,
    /// log2(loss) − 128 − gate; none for a run of loss 0 (no bad event).
    pub rate_log2: Option<f64>,
    pub within_target: bool,
}

/// One census case.
#[derive(Clone, Debug, Deserialize)]
pub struct Case {
    pub shape: String,
    pub n: usize,
    pub l: usize,
    /// ℓ_g, the single table's general-row prefix (MR, MC1..MC4 on 2^ℓ_g rows; ℓ_g = ℓ is the full table, 0 without
    /// an M table).
    pub l_g: usize,
    /// The operation set P, hex ("0000" or "1fff").
    #[serde(rename = "P")]
    pub ops: String,
    pub lp: usize,
    pub w_f: u32,
    #[serde(rename = "L")]
    pub l_ram: u32,
    pub u_log_bits: Option<u32>,
    /// "committed" (the program slot) or "full" (mode 0: the verifier rebuilds the table, no program slot).
    pub program_mode: String,
    pub trusted_advice: bool,
    /// The program slot's logical size (committed mode).
    #[serde(rename = "n_P_logical")]
    pub n_p_logical: Option<usize>,
    /// The trusted-advice slot's logical size (with trusted advice).
    #[serde(rename = "n_T_logical")]
    pub n_t_logical: Option<usize>,
    pub window_log: u32,
    /// The BitZ rule of the case (the t rule's r1 and its S_MAX, T_MAX).
    pub bitz_rule: BitzRule,
    #[serde(rename = "n_G")]
    pub n_g: usize,
    #[serde(rename = "sigma_L")]
    pub sigma_l: u64,
    pub site_count: usize,
    /// The runs of every instance.
    pub run_count: usize,
    /// Every site in serial stage order, each with its instance.
    pub sites: Vec<Site>,
    /// The runs, the main instance's first, then the M lane's, then the Trees M lane's.
    pub runs: Vec<Run>,
}

/// A census case's BitZ rule (`bitz::Profile`: r1, S_MAX, T_MAX).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct BitzRule {
    pub r1: usize,
    pub s_max: usize,
    pub t_max: usize,
}

/// `ledger-jolt-census.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct CensusData {
    pub schema: String,
    pub cases: Vec<Case>,
}

impl CensusData {
    pub fn parse(json: &str) -> std::result::Result<CensusData, String> {
        serde_json::from_str(json).map_err(|e| format!("ledger-jolt-census.json: {e}"))
    }
}

impl Case {
    /// The operation set P.
    pub fn ops(&self) -> u16 {
        u16::from_str_radix(&self.ops, 16).expect("P is hex")
    }

    /// The sites of instance `t`, in transcript order.
    pub fn sites_of(&self, t: Transcript) -> Vec<Site> {
        self.sites.iter().filter(|s| s.transcript == t).cloned().collect()
    }

    /// Whether the case has an M lane: a site drawn on it.
    pub fn has_m_lane(&self) -> bool {
        self.sites.iter().any(|s| s.transcript == Transcript::MLane)
    }

    /// Whether the case has a Trees M lane: a site drawn on it.
    pub fn has_trees_m_lane(&self) -> bool {
        self.sites.iter().any(|s| s.transcript == Transcript::TreesMLane)
    }

    /// The contiguous sites of the stages whose name starts with `stage` (e.g. "5.6 register Twist", "Trees B").
    /// Panics when there is none or they are not contiguous.
    pub fn segment(&self, stage: &str) -> &[Site] {
        let at: Vec<usize> = (0..self.sites.len()).filter(|&i| self.sites[i].stage.starts_with(stage)).collect();
        let (first, last) = (*at.first().unwrap_or_else(|| panic!("no stage {stage:?}")), *at.last().unwrap());
        assert_eq!(last + 1 - first, at.len(), "stage {stage:?} is not contiguous");
        &self.sites[first..=last]
    }

    /// The single site of `stage` whose role starts with `role`.
    pub fn site(&self, stage: &str, role: &str) -> &Site {
        let mut it = self.sites.iter().filter(|s| s.stage == stage && s.role.starts_with(role));
        let s = it.next().unwrap_or_else(|| panic!("no site {stage:?} / {role:?}"));
        assert!(it.next().is_none(), "two sites {stage:?} / {role:?}");
        s
    }
}

/// The words of a sumcheck round's message before its draw: the compressed round polynomial, `degree` words, over K
/// (`protocol::verify_round`: c0, c2, …, cd) and over F_p alike (`fpcheck::verify` reads `design_a::DEGREE + 1` words for a
/// round of degree `sys.degree() + 1`: the eq factor raises the constraint's degree by one, and `compressed_eval`
/// recovers c1); `None` for a site that is not a round.
pub fn round_words(s: &Site) -> Option<usize> {
    s.degree.map(|d| d as usize)
}

/// Every draw of `sites` in transcript order: each site `multiplicity` times, with its round number.
pub fn expand(sites: &[Site]) -> impl Iterator<Item = (&Site, usize)> + '_ {
    sites.iter().flat_map(|s| (0..s.multiplicity).map(move |k| (s, k)))
}

/// L_run / (|C| 2^gate) <= 2^-128, exactly: loss 2^128 <= |C| 2^gate, i.e. loss <= ⌊|C| 2^gate / 2^128⌋.
pub fn within_target(loss: u64, gate: u32, field: Field) -> bool {
    let bound: u128 = match field {
        Field::K if gate >= 64 => return true,
        Field::K => 1u128 << gate,
        Field::Fp if gate == 0 => 0,
        Field::Fp if gate >= 128 => return true,
        Field::Fp => P_FP >> (128 - gate),
    };
    loss as u128 <= bound
}

/// The ledger's rate of a run, log2(loss) − 128 − gate (`ledger_bitz.runs`).
pub fn rate_log2(loss: u64, gate: u32) -> f64 {
    (loss as f64).log2() - 128.0 - gate as f64
}

/// A squeeze run formed from draws: its first draw, its draw count, the gate (the grinding before its first draw),
/// its loss and its challenge set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunOf {
    pub first: usize,
    pub draws: usize,
    pub gate_bits: u32,
    pub loss: u64,
    pub field: Field,
}

/// The squeeze runs of draws given as (fresh, grind bits, loss, field) in transcript order (`ledger_bitz.runs`): a
/// fresh draw, and the first, start a run gated by their grinding; a non-fresh draw joins the run before it, which
/// must be over the same challenge set.
pub fn runs_of(draws: impl IntoIterator<Item = (bool, u32, u64, Field)>) -> std::result::Result<Vec<RunOf>, String> {
    let mut out: Vec<RunOf> = Vec::new();
    for (k, (fresh, grind, loss, field)) in draws.into_iter().enumerate() {
        match out.last_mut() {
            Some(r) if !fresh => {
                if r.field != field {
                    return Err(format!("draw {k} joins a run over another challenge set"));
                }
                r.draws += 1;
                r.loss += loss;
            }
            _ => out.push(RunOf { first: k, draws: 1, gate_bits: grind, loss, field }),
        }
    }
    Ok(out)
}

/// One challenge draw of the implemented verifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Draw {
    pub elements: usize,
    /// The challenge set: F_p when the F_p codec announced the draw (`VerifierTr::observe_draw`), else K.
    pub field: Field,
    /// The grinding checked since the previous draw (0 if none).
    pub grind_bits: u32,
    /// A prover message or a PoW nonce was absorbed since the previous draw.
    pub fresh: bool,
    /// Field elements received since the previous draw.
    pub received: usize,
}

/// A verifier transcript that records every draw (J13.3's census of the implemented verifier). Labels are constants
/// of the protocol: they never split a squeeze run.
pub struct Recorder<V> {
    inner: V,
    draws: Vec<Draw>,
    next: Draw,
    /// The F_p codec's announcement of the next draw (`VerifierTr::observe_draw`): its challenge set and element count.
    announced: Option<(DrawField, usize)>,
}

impl<V> Recorder<V> {
    pub fn new(inner: V) -> Recorder<V> {
        Recorder { inner, draws: Vec::new(), next: Draw::default(), announced: None }
    }

    pub fn draws(&self) -> &[Draw] {
        &self.draws
    }

    pub fn inner(&mut self) -> &mut V {
        &mut self.inner
    }

    pub fn into_parts(self) -> (V, Vec<Draw>) {
        (self.inner, self.draws)
    }

    /// Records a draw of `elements` challenges, over the announced set if the F_p codec announced it. An announcement
    /// of another element count is a bug of the codec, not of a proof: it panics.
    fn draw(&mut self, elements: usize) {
        let field = match self.announced.take() {
            None | Some((DrawField::K, _)) => Field::K,
            Some((DrawField::Fp, announced)) => {
                assert_eq!(announced, elements, "an F_p draw announced with {announced} elements draws {elements}");
                Field::Fp
            }
        };
        self.draws.push(Draw { elements, field, ..self.next });
        self.next = Draw::default();
    }
}

impl<V: VerifierTr> VerifierTr for Recorder<V> {
    fn recv(&mut self, n: usize) -> Result<Vec<K>> {
        if n > 0 {
            self.next.fresh = true;
            self.next.received += n;
        }
        self.inner.recv(n)
    }

    fn challenge(&mut self) -> K {
        self.draw(1);
        self.inner.challenge()
    }

    fn challenges(&mut self, n: usize) -> Vec<K> {
        if n > 0 {
            self.draw(n);
        }
        self.inner.challenges(n)
    }

    fn check_grind(&mut self, bits: u32) -> Result<()> {
        if bits > 0 {
            self.next.fresh = true;
            self.next.grind_bits = bits;
        }
        self.inner.check_grind(bits)
    }

    /// Takes the announcement for the next draw and forwards it (a recorder may wrap another observer).
    fn observe_draw(&mut self, field: DrawField, elements: usize) {
        assert!(self.announced.is_none(), "two announcements without a draw between them");
        self.announced = Some((field, elements));
        self.inner.observe_draw(field, elements);
    }
}

impl<V: Labeled> Labeled for Recorder<V> {
    fn label(&mut self, bytes: &[u8]) {
        self.inner.label(bytes);
    }
}

/// The first difference between `draws` (recorded) and the draws of `sites` (the census data, one instance's), field by
/// field: elements, grind bits, freshness, challenge set, on a sumcheck round the message before it ([`round_words`]:
/// exactly, from the second round of a site on; at least, on its first, which other messages may precede), and the words
/// received before a site that fixes them (`message_words`, exactly); or Ok when they are equal and equally many.
pub fn compare(draws: &[Draw], sites: &[Site]) -> std::result::Result<(), String> {
    let expected: Vec<(&Site, usize)> = expand(sites).collect();
    for (k, (d, &(s, round))) in draws.iter().zip(&expected).enumerate() {
        let want = (s.elements, s.grind_bits, s.fresh, s.field);
        let got = (d.elements, d.grind_bits, d.fresh, d.field);
        let at = || format!("{}: {}, round {} of {}", s.stage, s.role, round + 1, s.multiplicity);
        if got != want {
            return Err(format!("draw {k} ({}): implemented (elements, grind, fresh, field) = {got:?}, ledger {want:?}", at()));
        }
        if let Some(words) = round_words(s) {
            let ok = if round == 0 { d.received >= words } else { d.received == words };
            if !ok {
                return Err(format!("draw {k} ({}): a round message of {} words, the ledger's degree {:?} over {:?} gives {words}", at(), d.received, s.degree, s.field));
            }
        }
        if let Some(words) = s.message_words.filter(|_| round == 0) {
            if d.received != words {
                return Err(format!("draw {k} ({}): {} words received before it, the ledger fixes {words}", at(), d.received));
            }
        }
    }
    if draws.len() != expected.len() {
        let next = expected.get(draws.len()).map_or("none".to_string(), |(s, _)| format!("{}: {}", s.stage, s.role));
        return Err(format!("{} draws implemented, {} in the ledger (the first missing: {next})", draws.len(), expected.len()));
    }
    Ok(())
}

/// The live check: the squeeze runs formed from the implemented draws' own freshness and grinding, with
/// the ledger's loss and challenge set per draw, each within 2^-128 per query. The draws must be as many as the
/// sites' (one instance's: a run never crosses instances).
pub fn check_runs(draws: &[Draw], sites: &[Site]) -> std::result::Result<Vec<RunOf>, String> {
    let expected: Vec<(&Site, usize)> = expand(sites).collect();
    if draws.len() != expected.len() {
        return Err(format!("{} draws implemented, {} in the ledger", draws.len(), expected.len()));
    }
    let runs = runs_of(draws.iter().zip(&expected).map(|(d, (s, _))| (d.fresh, d.grind_bits, s.loss, s.field)))?;
    for r in &runs {
        if !within_target(r.loss, r.gate_bits, r.field) {
            let (s, _) = expected[r.first];
            return Err(format!(
                "the squeeze run from draw {} ({}: {}): loss {} over {} draws with {} grind bits is above 2^-128 per query",
                r.first, s.stage, s.role, r.loss, r.draws, r.gate_bits
            ));
        }
    }
    Ok(runs)
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The census's round message is the one the implemented verifier reads: fpcheck's design A (constraint degree 2,
    /// rounds of degree 3 with eq) recorded on a transcript of zeros reads 3 words before each round draw (c0, c2, c3;
    /// `compressed_eval` recovers c1), which `round_words` gives for its degree-3 F_p site. The census took 4 (the
    /// full polynomial), so a live recording of the M block would have failed the comparison its replay passed.
    #[test]
    fn round_words_are_what_the_fpcheck_verifier_reads() {
        struct Zeros;
        impl VerifierTr for Zeros {
            fn recv(&mut self, n: usize) -> crate::protocol::Result<Vec<K>> {
                Ok(vec![K::from_raw(0); n])
            }
            fn challenge(&mut self) -> K {
                K::from_raw(5)
            }
            fn check_grind(&mut self, _: u32) -> crate::protocol::Result<()> {
                Ok(())
            }
        }
        impl Labeled for Zeros {
            fn label(&mut self, _: &[u8]) {}
        }
        let log_n = 4;
        let mut tr = Recorder::new(Zeros);
        let _ = crate::subprotocols::fpcheck::verify(&mut tr, log_n);
        let (_, draws) = tr.into_parts();
        let round = Site {
            index: 0,
            stage: "M product: fpcheck".into(),
            role: "rounds".into(),
            field: Field::Fp,
            kind: "site".into(),
            elements: 1,
            multiplicity: log_n,
            loss: 3,
            degree: Some(3),
            grind_bits: 2,
            fresh: true,
            transcript: Transcript::Main,
            message_words: None,
            runs: [0, 0],
        };
        let rounds: Vec<usize> = draws[1..=log_n].iter().map(|d| d.received).collect();
        assert_eq!(rounds, vec![round_words(&round).unwrap(); log_n]);
        assert!(draws[1..=log_n].iter().all(|d| d.field == Field::Fp && d.elements == 1));
    }
}
