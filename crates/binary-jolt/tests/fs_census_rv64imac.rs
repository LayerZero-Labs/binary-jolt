//! Fiat–Shamir census of the RV64IMAC frontend verifier as implemented (specs/binary-jolt/rv64m.md
//! M13, M14; rv64imac.md C7): every challenge site the verifier draws, with its element count, the grinding bits
//! checked immediately before it and whether a prover message or nonce was absorbed since the
//! previous site, recorded by wrapping the verifier transcript, and compared site by site with a
//! transcription of `docs/security/artifacts/ledger_rv64imac.py` (`frontend_sites(n, l)`: BitZ's
//! `ledger_bitz.py`, itself the M extension's `ledger_rv64m.py` with stage 5b replaced by the product relation of bitz.md M9′,
//! with the RV64IMAC CPU shape: Shout's 16 address rounds, the register Twist's 6, DL-C's 23 claims and Mosaic's 72 CPU
//! claims). The squeeze runs are recomputed and checked against the per-query target.
//!
//! ROM specialization: the M circuit is the image's op set P, and the ledger depends on P
//! (`frontend_sites(n, l, P)`): DL-M1's κ_4 exists iff P has a division, the M Router's γ has
//! 9 + [multiplication] + 3 [division] elements, Mosaic's α drops the DL-M2 claims on M.R, M.C3
//! (no division) and M.C2 (no signed division); P = 0 has no M block (ℓ = 0).
//!
//! The product relation (bitz.md M9′, BitZ milestone A): fpcheck's sites draw from F_p (a site of loss L
//! grinds the least b with p·2^b >= L·2^128), and BitZ's Round 1 seed carries the loss bound ⌈2^128·κ₀⌉,
//! reported apart from ΣL.
//!
//! Design C (bitz.md M16): with a pair table of 2^ℓ′ slots (`frontend_sites(n, l, P, lp)`) the pair stage follows the
//! product relation (fpcheck on ℓ′ − 1 row variables, BitZ with its post-GKR rounds and layer 0's column rounds
//! one loss higher, then β, whose run holds DL-M1's γ), the single table's row merge follows DL-M2 (γ over the
//! single table's Router claims, ℓ rounds of degree 2), the Router's γ has 4 more elements, e_p makes Trees M's
//! first γ fresh, the pair table's tree follows Trees M, Mosaic's α has n more elements and its rounds follow the
//! layout with P.T.
//!
//! Default configurations (n, ℓ, P): the full set at (12, 8) and (12, 11); {MUL}, {MUL, MULHU} at
//! (12, 8) and (12, 11); divrem's set 0x1ff6 at (12, 11); {DIVU} at (12, 8) and (12, 11); {DIV} at
//! (12, 11); RV64I at (12, 0) and (13, 0); with pairs, {MUL, MULHU} at (12, 8, ℓ′ = 10) and the full set at
//! (12, 11, ℓ′ = 9). With FS_CENSUS_NL="17:15,20:18[:P[:lp]]" further sizes are checked (P hex, default the full
//! set; lp, default none). `the_census_matches_ledger_rv64imac_json` checks every (n, ℓ, P, ℓ′) of the ledger's own
//! `census` list (`ledger-rv64imac.json`) against the recorded verifier, and `the_t_rule_transcription_matches_ledger_rv64imac_json`
//! the transcription at the t rule's shapes against the file's `t_rule` section (so not only against `t_for`).
//!
//! Shared-cycle schedule (README 5.9.1, fiat-shamir.md "Shared-cycle schedule"): the same recording under
//! `Schedule::SharedCycles` against `ledger_in(Schedule::SharedCycles, ..)`, a transcription of
//! `docs/security/artifacts/ledger_rv64imac_shared.py` (`shared_cycles_census_matches_the_ledger`: RV64I at n = 12, 13,
//! RV64IM op sets, design C), every run on the grinding rule (b = ⌈log2 L_run⌉ at its head) and ΣL the separate
//! schedule's minus 32n + 22 (32n + 6ℓ + 1 with M operations); `the_shared_ledger_meets_the_delta_and_the_grinding_rule`
//! checks the transcription for n = 9..32 and `the_shared_census_matches_ledger_rv64imac_shared_json` the recorded
//! verifier against `ledger-rv64imac-shared.json`'s `census` list.
use binary_jolt::fpcheck::field::grind_bits_fp;
use binary_jolt::fpcheck::Labeled;
use binary_jolt::mtable::NO_TABLE;
use binary_jolt::protocol::{grind_bits, jt, Result, VerifierTr, K};
use binary_jolt::rom::{MOP_ALL, Rom};
use binary_jolt::frontend::Schedule;
use binary_jolt::{exec, frontend, testkit, twist};

/// Op-set classes the specialized ledger depends on (`mop` bit order).
const MUL_OPS: u16 = 0x001f;
const DIV_OPS: u16 = 0x1fe0;
const SIGNED_DIV_OPS: u16 = (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11);

/// The challenge set of a site: K (|C| = 2^128), F_p (fpcheck, |C| = p), or BitZ's Round 1 seed (a K
/// challenge whose loss is the integer bound ⌈2^128·κ₀⌉, reported apart from ΣL).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Field {
    #[default]
    K,
    Fp,
    Seed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Site {
    role: String,
    elements: usize,
    grind: u32,
    fresh: bool,
    loss: u64,
    field: Field,
}

#[derive(Default)]
struct Census {
    sites: Vec<Site>,
    elements: usize,
    pending_grind: u32,
    fresh: bool,
}

struct Counting<V>(V, Census);

impl<V> Counting<V> {
    fn site(&mut self, m: usize) {
        let c = &mut self.1;
        c.sites.push(Site { role: String::new(), elements: m, grind: c.pending_grind, fresh: c.fresh, loss: 0, field: Field::K });
        c.pending_grind = 0;
        c.fresh = false;
    }
}

impl<V: VerifierTr> VerifierTr for Counting<V> {
    fn recv(&mut self, n: usize) -> Result<Vec<K>> {
        if n > 0 {
            self.1.fresh = true;
            self.1.elements += n;
        }
        self.0.recv(n)
    }
    fn challenge(&mut self) -> K {
        self.site(1);
        self.0.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        if n > 0 {
            self.site(n);
        }
        self.0.challenges(n)
    }
    fn check_grind(&mut self, bits: u32) -> Result<()> {
        if bits > 0 {
            self.1.fresh = true;
            self.1.pending_grind = bits;
        }
        self.0.check_grind(bits)
    }
    fn observe_draw(&mut self, field: binary_jolt::protocol::DrawField, elements: usize) {
        self.0.observe_draw(field, elements);
    }
}

impl<V: Labeled> Labeled for Counting<V> {
    fn label(&mut self, bytes: &[u8]) {
        // Domain-separation labels are constants (and ℓ): they never split a squeeze run.
        self.0.label(bytes);
    }
}

fn ceil_log2(x: u64) -> u32 {
    if x <= 1 {
        0
    } else {
        64 - (x - 1).leading_zeros()
    }
}

/// `ledger_m_ext.Ledger.add`, expanded: `rounds` sites (each fresh), or one site with `fresh`.
struct Ledger(Vec<Site>);

impl Ledger {
    fn add(&mut self, role: &str, loss: u64, m: usize, rounds: usize, b: Option<u32>, fresh: bool) {
        self.add_in(Field::K, role, loss, m, rounds, b, fresh);
    }
    #[allow(clippy::too_many_arguments)]
    fn add_in(&mut self, field: Field, role: &str, loss: u64, m: usize, rounds: usize, b: Option<u32>, fresh: bool) {
        let b = b.unwrap_or(if field == Field::Fp { grind_bits_fp(loss) } else { ceil_log2(loss) });
        for _ in 0..rounds {
            self.0.push(Site { role: role.into(), elements: m, grind: b, fresh: if rounds == 1 { fresh } else { true }, loss, field });
        }
    }
    fn one(&mut self, role: &str, loss: u64, m: usize) {
        self.add(role, loss, m, 1, None, true);
    }
    fn rounds(&mut self, role: &str, loss: u64, rounds: usize) {
        self.add(role, loss, 1, rounds, None, true);
    }
    fn tree_group(&mut self, stage: &str, d: usize, trees: usize, row_vars: usize) {
        self.tree_group_after(stage, d, trees, row_vars, true);
    }
    /// A tree group whose first γ is fresh or not (Trees M: it follows κ_4^R with no message).
    fn tree_group_after(&mut self, stage: &str, d: usize, trees: usize, row_vars: usize, first_fresh: bool) {
        let dl = d.trailing_zeros() as usize;
        for l in (1..=dl).rev() {
            self.add(&format!("{stage} D={d} layer {l} gamma"), 1, trees, 1, Some(0), l == dl && first_fresh);
            self.rounds(&format!("{stage} D={d} layer {l} rounds"), 3, (dl - l) + row_vars);
            self.add(&format!("{stage} D={d} layer {l} sigma"), 1, trees, 1, Some(1), true);
        }
    }
    fn merge(&mut self, what: &str, claims: usize, row_vars: usize) {
        self.add(&format!("tree-merge {what} gamma"), 1, claims - 1, 1, Some(0), true);
        self.rounds(&format!("tree-merge {what} rounds"), 2, row_vars);
    }
}

/// `ledger_bitz.mul_sites(lg, l)`: fpcheck design A over F_p (β ‖ τ, ℓ rounds of degree 3, ρ), then BitZ
/// Round 1 on the 256·2^ℓ bits (t by the t rule at 2^(ℓ + 8) bits with r₁ = 17: min(17, ℓ + 8) up to ℓ = 22, s = ℓ + 8 − t): the seed (κ₀), ζ, the GKR
/// layers t − 1 .. 0 (t − level − 1 + s rounds of loss 3, then β), the post-GKR rounds. The seed's κ₀ and grinding
/// come from the implementation's own `prime::round1_params`; the independent check of them is the JSON test
/// against `ledger_bitz.py`, which recomputes them in Python. With a pair table the single table keeps at least 8
/// column variables (bitz.md M16.2): t = min(t_rule, max(8, ℓ)).
fn mul_sites(lg: &mut Ledger, l: usize, pairs: bool) {
    lg.add_in(Field::Fp, "fpcheck beta-tau", l as u64 + 1, l + 1, 1, None, true);
    lg.add_in(Field::Fp, "fpcheck rounds", 3, 1, l, None, true);
    lg.add_in(Field::Fp, "fpcheck rho", 1, 5, 1, None, true);
    let rule = binary_jolt::bitz::Profile::SHIPPED.t_for(l + 8);
    let t = if pairs { rule.min(8.max(l)) } else { rule };
    let s = l + 8 - t;
    let r1 = binary_jolt::bitz::prime::round1_params(t, t + s, 128);
    lg.add_in(Field::Seed, "BitZ Round 1 seed", 2f64.powf(128.0 + r1.log2_kappa0).ceil() as u64, 1, 1, Some(r1.grind_bits), true);
    if s > 0 {
        lg.add("BitZ zeta", s as u64, s, 1, None, true);
    }
    for level in (0..t).rev() {
        lg.add(&format!("BitZ GKR layer {level} rounds"), 3, 1, t - level - 1 + s, Some(2), true);
        lg.add(&format!("BitZ GKR layer {level} beta"), 1, 1, 1, Some(0), true);
    }
    lg.add("BitZ post-GKR rounds", 2, 1, t, Some(1), true);
}

/// `ledger_bitz.pair_sites(lg, lp)`: design C's pair stage on 2^(ℓ′−1) pair rows: fpcheck (β ‖ τ of loss ℓ′, ℓ′ − 1
/// rounds, ρ), BitZ Round 1 on 256·2^(ℓ′−1) bits (t by the t rule at 2^(ℓ′ + 7) bits, s = ℓ′ + 7 − t) whose post-GKR rounds (loss
/// 3, 2 bits) and layer 0's column rounds (loss 4) carry the operand and kind checks, then β (1 bit).
fn pair_sites(lg: &mut Ledger, lp: usize) {
    lg.add_in(Field::Fp, "pairs fpcheck beta-tau", lp as u64, lp, 1, None, true);
    lg.add_in(Field::Fp, "pairs fpcheck rounds", 3, 1, lp - 1, None, true);
    lg.add_in(Field::Fp, "pairs fpcheck rho", 1, 5, 1, None, true);
    let t = binary_jolt::bitz::Profile::SHIPPED.t_for(lp + 7);
    let s = lp + 7 - t;
    let r1 = binary_jolt::bitz::prime::round1_params(t, t + s, 128);
    lg.add_in(Field::Seed, "pairs BitZ Round 1 seed", 2f64.powf(128.0 + r1.log2_kappa0).ceil() as u64, 1, 1, Some(r1.grind_bits), true);
    if s > 0 {
        lg.add("pairs BitZ zeta", s as u64, s, 1, None, true);
    }
    for level in (0..t).rev() {
        if level == 0 && s > 0 {
            // bitz::gkr::layer_order: 3 + J early row rounds, the column rounds, the rest.
            let early = 3 + (t - 4 + s).saturating_sub(binary_jolt::bitz::gkr::MAT_LOG).min(t - 4);
            lg.add("pairs BitZ GKR layer 0 rows", 3, 1, early, Some(2), true);
            lg.add("pairs BitZ GKR layer 0 columns (+1)", 4, 1, s, Some(2), true);
            lg.add("pairs BitZ GKR layer 0 rows (rest)", 3, 1, t - 1 - early, Some(2), true);
        } else {
            lg.add(&format!("pairs BitZ GKR layer {level} rounds"), 3, 1, t - level - 1 + s, Some(2), true);
        }
        lg.add(&format!("pairs BitZ GKR layer {level} beta"), 1, 1, 1, Some(0), true);
    }
    lg.add("pairs BitZ post-GKR rounds (+1)", 3, 1, t, Some(2), true);
    lg.add("pairs beta (2-to-1)", 1, 1, 1, Some(1), true);
}

/// `ledger_rv64imac.frontend_sites(n, l)` with L_RAM = 20, specialized to the op set `ops` (ℓ = 0 iff
/// `ops` = 0).
fn ledger(n: usize, l: usize, ops: u16) -> Vec<Site> {
    ledger_pairs(n, l, ops, NO_TABLE)
}

/// `ledger_rv64imac.frontend_sites(n, l, P, lp)`: [`ledger`] with a pair table of 2^ℓ′ slots (`lp != NO_TABLE`).
fn ledger_pairs(n: usize, l: usize, ops: u16, lp: usize) -> Vec<Site> {
    ledger_in(Schedule::Separate, n, l, ops, lp)
}

/// [`ledger_pairs`] under `schedule`. `Schedule::SharedCycles` is `ledger_rv64imac_shared.frontend_sites(n, l, P, lp)`
/// (README 5.9.1, fiat-shamir.md "Shared-cycle schedule"): the M stages' input-free part right after CPU Spartan; Next's
/// μ, the shift, load and store Routers' local rounds (with ν), the bitwise layer's 6 bit rounds, DL-M1's γ (1 bit: it
/// heads the run with the coefficients), the batching coefficients (5, or 6 with M operations) and n shared rounds of
/// loss 5; Next's boundary points (3 bits without M operations: RAM Twist's γ joins their run), DL-M1's κ's; DL-M2's γ,
/// its coefficient β (1 bit: it heads the run with RAM Twist's γ), RAM Twist with its address rounds at degree 3 and
/// DL-M2's κ's after Val evaluation, then the row merge; Trees A as the RAM root γ (1 bit: it heads the run with the
/// lockstep's first γ) and one lockstep batch (5 steps, leaves opened between steps); no bitwise layer in DL-A; Trees B
/// without merge (four trees at D = 8, so DL-C's γ has 6 more claims: the second WA tree's leaves).
fn ledger_in(schedule: Schedule, n: usize, l: usize, ops: u16, lp: usize) -> Vec<Site> {
    assert_eq!(ops == 0, l == NO_TABLE);
    let shared = schedule == Schedule::SharedCycles;
    let pairs = lp != NO_TABLE;
    let (m, div, sdiv) = (ops & MUL_OPS != 0, ops & DIV_OPS != 0, ops & SIGNED_DIV_OPS != 0);
    let l_ram = 20usize;
    let mut lg = Ledger(Vec::new());
    if shared && ops != 0 {
        // README 5.9.1 paragraph 6: CPU Spartan and M-Spartan batched. τ_CPU, τ_M; 5 F2^128 row rounds (c_M absorbed
        // after them); (λ_CPU, λ_M, β_cyc), one site of loss 2; n cycle rounds; β_F2; 8 F2 row rounds; ρ_CPU ‖ ρ_M (12);
        // 11 inner rounds.
        lg.one("5.1 Spartan tau", (n + 12) as u64, n + 12);
        lg.one("M-Spartan tau_M", (l + 12) as u64, l + 12);
        lg.rounds("batched Spartan F128 rows", 3, 5);
        lg.add("batched Spartan (lambda, lambda_M, beta_cyc)", 2, 3, 1, Some(1), true);
        lg.rounds("batched Spartan cycle", 3, n);
        lg.add("batched Spartan beta_F2", 1, 1, 1, Some(0), true);
        lg.rounds("batched Spartan F2 rows", 3, 8);
        lg.add("batched Spartan rho (12)", 1, 12, 1, Some(0), true);
        lg.rounds("batched Spartan inner", 2, 11);
    } else {
        lg.one("5.1 Spartan tau", (n + 12) as u64, n + 12);
        lg.rounds("5.1 Spartan F128 rows", 3, 5);
        lg.add("5.1 Spartan lambda", 1, 1, 1, Some(0), false);
        lg.rounds("5.1 Spartan cycle", 3, n);
        lg.rounds("5.1 Spartan F2 rows", 3, 7);
        lg.add("5.1 Spartan rho", 1, 6, 1, Some(0), true);
        lg.rounds("5.1 Spartan inner", 2, 10);
    }
    // 5a M-Spartan, 5b the product relation (bitz.md M9′): fpcheck + BitZ, design C's pair stage.
    let m_stages = |lg: &mut Ledger| {
        if shared {
            // M-Spartan is the batched Spartan's second instance (above).
            mul_sites(lg, l, pairs);
            if pairs {
                pair_sites(lg, lp);
            }
            return;
        }
        lg.one("M-Spartan tau_M", (l + 12) as u64, l + 12);
        lg.rounds("M-Spartan K rows", 3, 4);
        lg.add("M-Spartan lambda_M", 1, 1, 1, Some(0), false);
        lg.rounds("M-Spartan rows", 3, l);
        lg.rounds("M-Spartan F2 rows", 3, 8);
        lg.add("M-Spartan rho_M", 1, 6, 1, Some(0), true);
        lg.rounds("M-Spartan inner", 2, 11);
        mul_sites(lg, l, pairs);
        if pairs {
            pair_sites(lg, lp);
        }
    };
    let dl_m1_kappas = |lg: &mut Ledger| {
        lg.add("DL-M1 kappa_6", 6, 6, 1, Some(3), true);
        if div {
            // k is a DL-M1 source only through yn's d64 and dW cases.
            lg.add("DL-M1 kappa_4", 4, 4, 1, Some(2), true);
        }
        lg.add("DL-M1 kappa_3", 3, 3, 1, Some(2), true);
    };
    // Design C (M16.3): the single table's Router claims (as many as the Router's γ counts for them) at one row point,
    // while ℓ ≤ n − 3; γ runs with DL-M2's last κ (no message between; that κ grinds for its loss + 1).
    let row_merge = |lg: &mut Ledger| {
        if pairs && l + 3 <= n {
            lg.add("M16 row merge gamma", 1, 9 + m as usize + 3 * div as usize, 1, Some(0), false);
            lg.add("M16 row merge rounds", 2, 1, l, Some(1), true);
        }
    };
    if shared {
        if ops != 0 {
            m_stages(&mut lg);
        }
        // The pair stage's β (no message after it) runs with μ.
        lg.add("5.2 Next mu", 1, 3, 1, Some(0), !pairs);
        lg.rounds("5.3 shift h,s,i", 2, 15);
        lg.rounds("5.4 load h,x,a'", 2, 12);
        lg.one("5.5 store fresh point", (n + 6) as u64, n + 6);
        lg.rounds("5.5 store h,x,a'", 2, 12);
        lg.rounds("5.10.3 bitwise bit rounds", 3, 6);
        if ops != 0 {
            lg.add("DL-M1 gamma (heads the coefficients' run)", 1, 5, 1, Some(1), true);
        }
        lg.add("shared batching coefficients", 1, 5 + (ops != 0) as usize, 1, Some(0), false);
        lg.rounds("shared cycle rounds", 5, n);
        // Without M operations RAM Twist's γ joins the boundary points' run (4 + 1).
        lg.add("5.2 Next boundary points", 4, 6, 1, Some(if ops != 0 { 2 } else { 3 }), true);
        if ops != 0 {
            dl_m1_kappas(&mut lg);
            // DL-M2's γ runs with DL-M1's κ_3 (3 + 1); β heads the run with RAM Twist's γ (1 + 1).
            lg.add("DL-M2 gamma", 1, 12, 1, Some(0), false);
            lg.add("DL-M2 beta (member coefficient)", 1, 1, 1, Some(1), true);
        }
        lg.add("5.7 RAM gamma", 1, 2, 1, Some(0), false);
        lg.rounds("5.7 RAM cycle", 3, n);
        // With DL-M2 as a member the address rounds have degree 3.
        lg.rounds("5.7 RAM address", if ops != 0 { 3 } else { 2 }, l_ram);
        lg.add("5.7 RAM beta", 1, 2, 1, Some(0), true);
        lg.rounds("5.7 RAM val", 3, n);
        if ops != 0 {
            lg.add("DL-M2 kappa_6", 6, 6, 1, Some(3), true);
            lg.add("DL-M2 kappa_4", 4, 4, 1, Some(3), true);
            row_merge(&mut lg);
        }
        // The RAM root coefficient (1 bit: it heads the run with the lockstep's first γ).
        lg.add("Trees A RAM root gamma", 1, 1, 1, Some(1), true);
        // The lockstep batch, deepest first: RAM (D = 32), the shift amount (8), the load and store offsets (4).
        let dds = [l_ram.next_power_of_two().trailing_zeros() as usize, 3, 2, 2];
        for s in 0..dds[0] {
            let k = dds.iter().filter(|&&d| d > s).count();
            let k_prev = dds.iter().filter(|&&d| d + 1 > s).count();
            // Step 0's γ runs with the root γ; a later step's with the previous σ unless a tree opened its leaves.
            lg.add(&format!("Trees A lockstep step {s} gamma"), 1, k, 1, Some(0), s > 0 && k < k_prev);
            lg.rounds(&format!("Trees A lockstep step {s} rounds"), 3, s + n);
            lg.add(&format!("Trees A lockstep step {s} sigma"), 1, k, 1, Some(1), true);
        }
    } else {
        lg.add("5.2 Next mu", 1, 3, 1, Some(0), true);
        lg.rounds("5.2 Next rounds", 2, n);
        lg.one("5.2 Next boundary points", 4, 6);
        lg.rounds("5.3 shift h,s,i", 2, 15);
        lg.rounds("5.3 shift t", 4, n);
        lg.rounds("5.4 load h,x,a'", 2, 12);
        lg.rounds("5.4 load t", 4, n);
        if ops != 0 {
            m_stages(&mut lg);
            // 5c, 5d DL-M1, DL-M2; design C: the pair stage's β's run holds DL-M1's γ.
            lg.add("DL-M1 gamma", 1, 5, 1, Some(0), !pairs);
            lg.rounds("DL-M1 rounds", 3, l);
            dl_m1_kappas(&mut lg);
            lg.add("DL-M2 gamma", 1, 12, 1, Some(0), false);
            lg.rounds("DL-M2 rounds", 3, l);
            lg.add("DL-M2 kappa_6", 6, 6, 1, Some(3), true);
            lg.add("DL-M2 kappa_4", 4, 4, 1, Some(3), true);
            row_merge(&mut lg);
            // R3: the M Router (and Trees M) run with DL-B, after DL-A.
        }
        lg.one("5.5 store fresh point", (n + 6) as u64, n + 6);
        lg.rounds("5.5 store h,x,a'", 2, 12);
        lg.rounds("5.5 store t", 5, n);
        lg.add("5.7 RAM gamma", 1, 2, 1, Some(0), true);
        lg.rounds("5.7 RAM cycle", 3, n);
        lg.rounds("5.7 RAM address", 2, l_ram);
        lg.add("5.7 RAM beta", 1, 2, 1, Some(0), true);
        lg.rounds("5.7 RAM val", 3, n);
        lg.merge("RAM RA", 2, n);
        lg.tree_group("Trees A", 4, 2, n);
        lg.tree_group("Trees A", 8, 1, n);
        lg.tree_group("Trees A", l_ram.next_power_of_two(), 1, n);
        lg.rounds("DL-A bitwise", 3, 6 + n);
    }
    // base stages 6..16
    lg.add("DL-A gamma", 1, 1 + l_ram, 1, Some(0), true);
    lg.rounds("DL-A rounds", 3, n);
    lg.add("DL-A kappa_7", 7, 7, 1, Some(3), true);
    lg.add("DL-A kappa_6", 6, 6, 1, Some(3), true);
    if ops != 0 {
        // R3: DL-B with the M Router's t phase (coverage folded in, M7, M8): one γ (DL-B's 13, then
        // the Router's M-Spartan x, y, w, cc, k; DL-M1's cc, and y, k with a division; DL-M2's x, y, k,
        // and w with a multiplication, cc with a division; then Spartan's mcov), n joint rounds,
        // κ_7, κ_6 and κ_4 (rom3; last, its run holds Trees M's first γ), then Trees M (one tree,
        // its root layer with the Router's row weight, R6). Trees M's leaf values precede the
        // register Twist's γ, which is fresh.
        // Design C: the pair table's PX, PY, PW, PK join the γ; e_p (sent after κ_4) makes Trees M's first γ
        // fresh, and the pair table's tree follows Trees M.
        lg.add("DL-B + M Router gamma", 1, 13 + 9 + m as usize + 3 * div as usize + 1 + 4 * pairs as usize, 1, Some(0), false);
        lg.rounds("DL-B + M Router rounds", 3, n);
        lg.add("DL-B kappa_7", 7, 7, 1, Some(3), true);
        lg.add("DL-B kappa_6", 6, 6, 1, Some(3), true);
        lg.add("DL-B kappa_4", 4, 4, 1, Some(3), true);
        if shared {
            // README 5.9.1 paragraph 7: Trees M (and the pair tree) run in lockstep with Trees B, after register Twist,
            // whose γ then runs with κ_4 unless e_p is sent between.
            lg.add("register gamma", 1, 7, 1, Some(0), pairs);
        } else {
            lg.tree_group_after("Trees M", n.next_power_of_two(), 1, l, pairs);
            if pairs {
                lg.tree_group_after("Trees M pair", n.next_power_of_two(), 1, lp, true);
            }
            // Spartan's rv1, rv2, wv, the store's rv2, DL-B's rv1, rv2 and the Router's wv.
            lg.add("register gamma", 1, 7, 1, Some(0), true);
        }
    } else {
        lg.add("DL-B gamma", 1, 13, 1, Some(0), false);
        lg.rounds("DL-B rounds", 3, n);
        lg.add("DL-B kappa_7", 7, 7, 1, Some(3), true);
        lg.add("DL-B kappa_6", 6, 6, 1, Some(3), true);
        lg.add("register gamma", 1, 6, 1, Some(0), false);
    }
    lg.rounds("register cycle", 3, n);
    // rv64imac.md C6: K = 64 cells.
    lg.rounds("register address", 2, 6);
    // Value points: Spartan's, the store's and DL-B's κ_6 (the Router's wv shares it since R3).
    lg.add("register beta", 1, 3, 1, Some(0), true);
    lg.rounds("register val", 3, n);
    if shared && ops != 0 {
        // The Trees B + M lockstep, deepest first: Trees M (ℓ), the pair tree (ℓ′), Trees B's four D = 8 trees (n).
        let d = n.next_power_of_two().trailing_zeros() as usize;
        let mut trees = vec![(d, l)];
        if pairs {
            trees.push((d, lp));
        }
        trees.extend([(3, n); 4]);
        for s in 0..d {
            let active: Vec<&(usize, usize)> = trees.iter().filter(|t| t.0 > s).collect();
            let (k, k_prev) = (active.len(), trees.iter().filter(|t| t.0 + 1 > s).count());
            let n_s = active.iter().map(|t| t.1).max().unwrap();
            // Step 0's γ follows register Twist's values; step 3's follows Trees B's leaves; the others run with σ.
            lg.add(&format!("Trees B+M lockstep step {s} gamma"), 1, k, 1, Some(0), s == 0 || k < k_prev);
            lg.rounds(&format!("Trees B+M lockstep step {s} rounds"), 3, s + n_s);
            lg.add(&format!("Trees B+M lockstep step {s} sigma"), 1, k, 1, Some(1), true);
        }
    } else if shared {
        lg.tree_group("Trees B", 8, 4, n);
    } else {
        lg.merge("WA", 2, n);
        lg.tree_group("Trees B", 8, 3, n);
    }
    // rv64imac.md C6: 5 Z_b claims and the 6 leaves of each register address tree (4 trees under the shared schedule).
    lg.add("DL-C gamma", 1, if shared { 29 } else { 23 }, 1, Some(0), true);
    lg.rounds("DL-C rounds", 3, n);
    lg.add("DL-C kappa_7", 7, 7, 1, Some(3), true);
    lg.add("DL-C kappa_4", 4, 4, 1, Some(3), true);
    lg.add("Shout gamma", 1, if ops != 0 { 12 } else { 11 }, 1, Some(0), false);
    // rv64imac.md C6: 2^16 rows, address pc[0:16].
    lg.rounds("Shout address", 2, 16);
    lg.rounds("Shout cycle", 2, n);
    lg.tree_group("Shout tree", 16, 1, n);
    let n_g = binary_jolt::columns::GLayout::with_pairs(n, l, lp).n_g;
    // rv64imac.md C6: 72 CPU claims (BitZ: 73).
    let mosaic = if ops != 0 { 87 + n - 2 * (!div as usize) - (!sdiv as usize) + n * pairs as usize } else { 72 };
    lg.add("Mosaic alpha", 1, mosaic, 1, Some(0), true);
    lg.rounds("Mosaic rounds", 2, n_g);
    lg.0
}

/// Squeeze runs (first site index, sites, loss, gate) of a site list.
fn runs(sites: &[Site]) -> Vec<(usize, usize, u64, u32)> {
    let mut out: Vec<(usize, usize, u64, u32)> = Vec::new();
    for (i, s) in sites.iter().enumerate() {
        match out.last_mut() {
            Some(r) if !s.fresh => {
                assert_eq!(sites[r.0].field, s.field, "a squeeze run mixes challenge sets at {}", s.role);
                r.1 += 1;
                r.2 += s.loss;
            }
            _ => out.push((i, 1, s.loss, s.grind)),
        }
    }
    out
}

/// L_run/(|C|·2^gate) <= 2^-128: over K, L_run <= 2^gate; over F_p (|C| = p = 2^128 − 2^32 + 22537),
/// L_run·2^128 <= p·2^gate, i.e. L_run < 2^gate for the gates used here (gate < 96).
fn within_target(field: Field, loss: u64, gate: u32) -> bool {
    match field {
        Field::Fp => {
            assert!(gate < 96);
            loss < 1u64 << gate
        }
        Field::K | Field::Seed => loss <= 1u64 << gate,
    }
}

/// ΣL without BitZ's κ₀ (reported apart).
fn sigma_l(sites: &[Site]) -> u64 {
    sites.iter().filter(|s| s.field != Field::Seed).map(|s| s.loss).sum()
}

/// The census of an image with op set `ops` and ℓ = `l`: at ℓ = L_MIN an RV64I program with one
/// dead-code word of every operation of `ops` (an all-padding M table), at larger ℓ an RV64IM
/// program executing operations of `ops` (all of them present, in the body or in dead code).
fn census(n: usize, l: usize, ops: u16, lp: usize) -> (Vec<Site>, usize, usize) {
    census_in(Schedule::Separate, n, l, ops, lp)
}

/// [`census`] with the proof and its verification under `schedule`.
fn census_in(schedule: Schedule, n: usize, l: usize, ops: u16, lp: usize) -> (Vec<Site>, usize, usize) {
    let set = testkit::ops_of(ops);
    let target = (1 << n) - (1 << n) / 8 - 4;
    let words = if lp != NO_TABLE {
        // MUL/MULHU pairs in the body (1 slot in 16), single operations of `ops` only above L_MIN.
        testkit::random_program_pairs(0xC0FFEE, target, if l <= binary_jolt::mtable::L_MIN { 0 } else { 4 }, &set, 1)
    } else if l <= binary_jolt::mtable::L_MIN || set.is_empty() {
        testkit::random_program(0xC0FFEE, target)
    } else {
        testkit::random_program_ops(0xC0FFEE, target, 4, &set)
    };
    let words = if set.is_empty() { words } else { testkit::with_dead_code(words, &set) };
    assert_eq!(Rom::rv64imc(&words).unwrap().m_ops(), ops);
    let f = testkit::fixture_words_pairs(n, words, Some(l), Some(lp));
    assert_eq!((f.l, f.lp, f.mcircuit.m_ops), (l, lp, Some(ops)));
    assert!(lp == NO_TABLE || f.pt.m >= 2, "census with pairs: {} live pairs", f.pt.m);
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let public = f.public(&pm);
    let words = f.pack(&private);
    let wit = frontend::Witness { stages: f.stages(&private), words: &words };
    let mut p = jt::prover(b"census");
    let claimed = frontend::prove_with_schedule(&mut p, &public, &wit, schedule).unwrap();
    let narg = p.narg().to_vec();
    let mut v = Counting(jt::verifier(b"census", &narg), Census::default());
    assert_eq!(frontend::verify_with_schedule(&mut v, &public, schedule).unwrap(), claimed);
    v.0.finish().unwrap();
    (v.1.sites, v.1.elements, narg.len())
}

/// BitZ's ΣL at shape (t, s): ζ's s, the GKR's 3·(t(t − 1)/2 + t·s) and the post-GKR rounds' 2t, the β's t.
fn bitz_loss(t: u64, s: u64) -> u64 {
    s + 3 * (t * (t - 1) / 2 + t * s) + 3 * t
}

/// The t rule's shape (t, s) at 2^log_bits bits (rv64imac.md M12′, `bitz::Profile::t_for` at r₁ = 17).
fn rule_shape(log_bits: usize) -> (u64, u64) {
    let t = binary_jolt::bitz::Profile::SHIPPED.t_for(log_bits);
    (t as u64, (log_bits - t) as u64)
}

/// ΣL (without BitZ's κ₀) of the specialized ledger, n >= 17: with IntMul and κ_I (41ℓ + 113) it was
/// 103n + 66ℓ + 676 + 2[ℓ >= n − 4] − 4[no division] (R1, R6, R3 folded in); the product stage of BitZ
/// M9′ adds fpcheck's 4ℓ + 2 and BitZ's s + 3(t(t − 1)/2 + t·s) + 3t (the t rule's (t, s) at 2^(ℓ + 8) bits):
/// 103n + 29ℓ + 565 + Λ(t, s) + 2[ℓ >= n − 4], i.e. 103n + 81ℓ + 556 at 9 <= ℓ <= 22 (t = 17) and
/// 103n + 29ℓ + 565 + 3t(t + 1)/2 at ℓ <= 9 (t = ℓ + 8). Without M operations the base sum plus DL-C's κ_4:
/// 103n + 422. RV64IMAC (C7) adds 6 (2 Shout and 1 register address rounds of loss 2) everywhere.
fn closed_form(n: usize, l: usize, ops: u16) -> u64 {
    let (nu, lu) = (n as u64, l as u64);
    if ops == 0 {
        103 * nu + 428
    } else {
        let (t, s) = rule_shape(l + 8);
        103 * nu + 29 * lu + 571 + bitz_loss(t, s) + 2 * (l + 4 >= n) as u64 - 4 * (ops & DIV_OPS == 0) as u64
    }
}

fn check(n: usize, l: usize, ops: u16) {
    check_pairs(n, l, ops, NO_TABLE)
}

/// ΣL (without the κ₀'s) with a pair table, 17 <= n <= 32 and ℓ′ >= 10 (`ledger_rv64imac.closed_form_pairs`): the
/// closed form above with its crossing term replaced by 2(n_G − n − 8) of the layout with P.T and the single table's
/// BitZ at its shape (t = min(t_rule, max(8, ℓ)), s = ℓ + 8 − t), plus the pair stage's fpcheck 4ℓ′ − 2, BitZ
/// 2s + 3(t(t − 1)/2 + t·s) + 4t at the rule's shape at 2^(ℓ′ + 7) bits and β's 1 (57ℓ′ − 55 at t = 17), the pair
/// tree's 40 + 15ℓ′ and the single table's row merge 1 + 2ℓ.
fn closed_form_pairs(n: usize, l: usize, ops: u16, lp: usize) -> u64 {
    let n_g = binary_jolt::columns::GLayout::with_pairs(n, l, lp).n_g as u64;
    let lu = l as u64;
    let (t0, s0) = rule_shape(l + 8);
    let t1 = t0.min(8.max(lu));
    let base = closed_form(n, l, ops) - 2 * (l + 4 >= n) as u64 + 2 * (n_g - n as u64 - 8) - bitz_loss(t0, s0) + bitz_loss(t1, lu + 8 - t1);
    let (tp, sp) = rule_shape(lp + 7);
    let pair = 4 * lp as u64 - 2 + 2 * sp + 3 * (tp * (tp - 1) / 2 + tp * sp) + 4 * tp + 1;
    if tp == 17 {
        assert_eq!(pair, 57 * lp as u64 - 55);
    }
    base + pair + 40 + 15 * lp as u64 + (2 * lu + 1) * (l + 3 <= n) as u64
}

fn check_pairs(n: usize, l: usize, ops: u16, lp: usize) {
    let pairs = lp != NO_TABLE;
    let (got, elements, bytes) = census(n, l, ops, lp);
    let want = ledger_pairs(n, l, ops, lp);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            (g.elements, g.grind, g.fresh),
            (w.elements, w.grind, w.fresh),
            "n={n} l={l} ops={ops:#06x}: site {i} ({}) differs from the ledger",
            w.role
        );
    }
    assert_eq!(got.len(), want.len(), "n={n} l={l} ops={ops:#06x}: site count");
    // Every run meets the per-query target L_run / (|C|·2^gate) <= 2^-128.
    let rs = runs(&want);
    for &(i, k, loss, gate) in &rs {
        assert!(within_target(want[i].field, loss, gate), "run at {} ({k} sites) loss {loss} gate {gate}", want[i].role);
    }
    for s in want.iter().filter(|s| s.fresh) {
        let need = if s.field == Field::Fp { grind_bits_fp(s.loss) } else { grind_bits(s.loss) };
        assert!(s.grind >= need, "{}", s.role);
    }
    let multi = rs.iter().filter(|r| r.1 > 1).count();
    let sigma = sigma_l(&want);
    if pairs {
        // −1 (κ_4 and Trees M's γ: e_p between), +1 (β, DL-M1's γ), +1 (DL-M2's last κ, the row merge's γ, while
        // ℓ ≤ n − 3), + the pair tree's d − 1.
        let d = n.next_power_of_two().trailing_zeros() as usize;
        assert_eq!(multi, if n >= 17 { 22 } else { 21 } + d - 1 + (l + 3 <= n) as usize, "n={n} l={l} lp={lp}");
        if n >= 17 && lp >= 10 {
            assert_eq!(sigma, closed_form_pairs(n, l, ops, lp), "closed form with pairs");
        }
    } else if ops == 0 {
        // The base runs (DL-C's last κ, now κ_4 of rom3, still runs with Shout's γ).
        assert_eq!((multi, sigma), (16, closed_form(n, l, ops)), "n={n} RV64I");
    } else if n >= 17 {
        // 22 runs: R3's 28 without IntMul's five (σ_j, next coefficients) and (κ_I, DL-M1 γ); the product
        // stage's sites are each fresh.
        assert_eq!(multi, 22, "n={n} l={l}");
        assert_eq!(sigma, closed_form(n, l, ops), "closed form (17 <= n)");
    } else {
        // Review finding 6: at n = 12 Trees M has D = 16 (4 layers): one run fewer, 21.
        assert_eq!(multi, 21, "n={n} l={l}");
    }
    let nonces = want.iter().filter(|s| s.grind > 0).count();
    let work: u64 = want.iter().filter(|s| s.grind > 0).map(|s| 1u64 << s.grind).sum();
    let kappa0 = want.iter().filter(|s| s.field == Field::Seed).map(|s| (s.loss as f64) * 2f64.powi(-128)).sum::<f64>().log2();
    println!(
        "census n={n} l={l} lp={lp} ops={ops:#06x} narg_bytes={bytes} k_elements={elements} sites={} sigma_L={sigma} sigma_L_log2={:.2} kappa0_log2={kappa0:.2} interactive_log2={:.2} nonce_sites={nonces} grind_work={work} multi_site_runs={multi}",
        got.len(),
        (sigma as f64).log2() - 128.0,
        ((sigma as f64) * 2f64.powi(-128) + 2f64.powf(kappa0)).log2()
    );
}

#[test]
fn m_ext_frontend_census_matches_the_ledger() {
    for (n, l, ops) in [
        (12, 8, MOP_ALL),
        (12, 11, MOP_ALL),
        (12, 8, 0x0001),
        (12, 11, 0x0001),
        (12, 8, 0x0009),
        (12, 11, 0x0009),
        (12, 11, 0x1ff6),
        (12, 8, 0x0040),
        (12, 11, 0x0040),
        (12, 11, 0x0020),
        (12, NO_TABLE, 0),
        (13, NO_TABLE, 0),
    ] {
        check(n, l, ops);
    }
    for (n, l, ops, lp) in [(12, 8, 0x0009, 10), (12, 11, MOP_ALL, 9)] {
        check_pairs(n, l, ops, lp);
    }
    if let Ok(v) = std::env::var("FS_CENSUS_NL") {
        for item in v.split(',') {
            let f: Vec<&str> = item.trim().split(':').collect();
            let ops = f.get(2).map_or(MOP_ALL, |p| u16::from_str_radix(p.trim_start_matches("0x"), 16).unwrap());
            let lp = f.get(3).map_or(NO_TABLE, |p| p.parse().unwrap());
            check_pairs(f[0].parse().unwrap(), f[1].parse().unwrap(), ops, lp);
        }
    }
}

/// The transcription reproduces ledger_rv64imac.py for the full set: at n = 12 its own enumeration (21
/// runs, ΣL without κ₀ 1954 at l = 1 and 2644 at l = 11; BitZ: 1948 and 2638; with IntMul (R3) 1961 and 2593, before R3 1992
/// and 2624, before R6 1994 and 2646, M-extension without R1: 1995 and 2657, review finding 6), and for
/// n = 17..32 (ledger_rv64imac.py's checked range, beyond the admitted one, bitz.md M17; the t rule moves BitZ's shape from
/// 2^31 bits on: ℓ ≥ 23, ℓ′ ≥ 24) the closed form and the 22 runs; the specialized lists meet the closed forms above
/// for every op set class, and every run of every list is within the per-query target.
#[test]
fn the_transcribed_ledger_reproduces_ledger_rv64imac() {
    let sigma = |n, l, ops| sigma_l(&ledger(n, l, ops));
    assert_eq!((sigma(12, 1, MOP_ALL), sigma(12, 11, MOP_ALL)), (1954, 2644));
    for n in 17..=32usize {
        for (l, ops) in (1..n).flat_map(|l| [MOP_ALL, 0x0001, 0x0009, 0x0040, 0x1ff6, 0x0020].map(|o| (l, o))).chain([(NO_TABLE, 0)]) {
            let lg = ledger(n, l, ops);
            let rs = runs(&lg);
            assert_eq!(rs.iter().filter(|r| r.1 > 1).count(), if ops == 0 { 16 } else { 22 });
            assert_eq!(sigma_l(&lg), closed_form(n, l, ops), "n={n} l={l} ops={ops:#06x}");
            assert!(rs.iter().all(|&(i, _, loss, gate)| within_target(lg[i].field, loss, gate)), "n={n} l={l} ops={ops:#06x}");
        }
        // Design C: bignum-mul's op set and the full set, ℓ = L_MIN .. n − 1, ℓ′ = 10 .. n.
        for (l, ops, lp) in (8..n).flat_map(|l| [0x0009u16, MOP_ALL].map(move |o| (l, o))).flat_map(|(l, o)| (10..=n).map(move |lp| (l, o, lp))) {
            let lg = ledger_pairs(n, l, ops, lp);
            let rs = runs(&lg);
            assert_eq!(rs.iter().filter(|r| r.1 > 1).count(), 26 + (l + 3 <= n) as usize, "n={n} l={l} lp={lp}");
            assert_eq!(sigma_l(&lg), closed_form_pairs(n, l, ops, lp), "n={n} l={l} ops={ops:#06x} lp={lp}");
            assert!(rs.iter().all(|&(i, _, loss, gate)| within_target(lg[i].field, loss, gate)), "n={n} l={l} lp={lp}");
        }
    }
}

/// The recorded verifier against the ledger file itself: every (n, ℓ, P) of `census` in
/// docs/security/artifacts/ledger-rv64imac.json (written by ledger_rv64imac.py), site by site after
/// expanding multiplicities: elements, grinding bits and freshness as recorded, loss as transcribed.
#[test]
fn the_census_matches_ledger_rv64imac_json() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/security/artifacts/ledger-rv64imac.json");
    let text = std::fs::read_to_string(path).expect("ledger-rv64imac.json");
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let entries = json["census"].as_array().expect("census list");
    assert!(entries.len() >= 10);
    for e in entries {
        let (n, l) = (e["n"].as_u64().unwrap() as usize, e["l"].as_u64().unwrap() as usize);
        let ops = u16::from_str_radix(e["P"].as_str().unwrap(), 16).unwrap();
        let lp = e["lp"].as_u64().map_or(NO_TABLE, |x| x as usize);
        let mut want: Vec<(usize, u32, bool, u64)> = Vec::new();
        for s in e["sites"].as_array().unwrap() {
            let k = s["multiplicity"].as_u64().unwrap();
            let site = (s["elements"].as_u64().unwrap() as usize, s["grind_bits"].as_u64().unwrap() as u32, s["fresh"].as_bool().unwrap(), s["loss"].as_u64().unwrap());
            want.extend((0..k).map(|_| site));
        }
        let (got, _, _) = census(n, l, ops, lp);
        let ours = ledger_pairs(n, l, ops, lp);
        assert_eq!((got.len(), ours.len()), (want.len(), want.len()), "n={n} l={l} P={ops:#06x} lp={lp}: site count");
        for (i, ((g, o), w)) in got.iter().zip(&ours).zip(&want).enumerate() {
            assert_eq!((g.elements, g.grind, g.fresh), (w.0, w.1, w.2), "n={n} l={l} P={ops:#06x}: recorded site {i} ({})", o.role);
            // κ₀'s bound ⌈2^(128 + log2 κ₀)⌉ is computed in f64 on both sides (Python, Rust): within one.
            let close = if o.field == Field::Seed { o.loss.abs_diff(w.3) <= 1 } else { o.loss == w.3 };
            assert!(close, "n={n} l={l} P={ops:#06x}: loss of site {i} ({}): {} vs {}", o.role, o.loss, w.3);
        }
        let seed = |i: usize| ours[i].field == Field::Seed;
        assert_eq!(want.iter().enumerate().filter(|(i, _)| !seed(*i)).map(|(_, w)| w.3).sum::<u64>(), e["summary"]["sigma_L"].as_u64().unwrap());
        println!("ledger-rv64imac.json census n={n} l={l} P={ops:#06x} lp={lp}: {} sites identical", want.len());
    }
}

/// The transcription at the t rule's shapes against ledger_rv64imac.py's own figures, not against `bitz::Profile::t_for`
/// (which the transcription takes its shapes from): the 48 entries of `t_rule` in ledger-rv64imac.json (bignum-mul's
/// pair table, divrem's table and the full set's largest table, n = 17..32) give the site count, ΣL, the challenge
/// elements, the grinding sites and work, the multi-site runs, κ₀ and each seed's grinding bits, and every run is
/// within the per-query target.
#[test]
fn the_t_rule_transcription_matches_ledger_rv64imac_json() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/security/artifacts/ledger-rv64imac.json");
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).expect("ledger-rv64imac.json")).unwrap();
    let mut count = 0;
    for key in ["bignum_mul", "divrem", "largest"] {
        for (nk, e) in json["t_rule"][key].as_object().expect("t_rule entries") {
            let n: usize = nk.parse().unwrap();
            let l = e["l"].as_u64().unwrap() as usize;
            let ops = u16::from_str_radix(e["P"].as_str().unwrap(), 16).unwrap();
            let lp = match e["lp"].as_u64().unwrap() as usize {
                0 => NO_TABLE,
                lp => lp,
            };
            let lg = ledger_pairs(n, l, ops, lp);
            let s = &e["summary"];
            let tag = format!("{key} n={n} l={l} lp={lp} P={ops:#06x}");
            assert_eq!(lg.len() as u64, s["site_count"].as_u64().unwrap(), "{tag}: site count");
            assert_eq!(sigma_l(&lg), s["sigma_L"].as_u64().unwrap(), "{tag}: ΣL");
            assert_eq!(lg.iter().map(|x| x.elements as u64).sum::<u64>(), s["challenge_elements"].as_u64().unwrap(), "{tag}: elements");
            assert_eq!(lg.iter().filter(|x| x.grind >= 1).count() as u64, s["sites_with_grinding"].as_u64().unwrap(), "{tag}: grinding sites");
            assert_eq!(lg.iter().filter(|x| x.grind >= 1).map(|x| 1u64 << x.grind).sum::<u64>(), s["grinding_work_sum_2b"].as_u64().unwrap(), "{tag}: grinding work");
            let rs = runs(&lg);
            assert_eq!(rs.iter().filter(|r| r.1 > 1).count() as u64, s["multi_site_runs"].as_u64().unwrap(), "{tag}: runs");
            assert!(rs.iter().all(|&(i, _, loss, gate)| within_target(lg[i].field, loss, gate)), "{tag}: per query");
            let seeds: Vec<&Site> = lg.iter().filter(|x| x.field == Field::Seed).collect();
            let k0 = seeds.iter().map(|x| x.loss as f64 * 2f64.powi(-128)).sum::<f64>().log2();
            assert!((k0 - s["kappa0_log2"].as_f64().unwrap()).abs() < 1e-6, "{tag}: κ₀ 2^{k0}");
            let mut want = vec![e["product"]["seed_grind_bits"].as_u64().unwrap() as u32];
            if lp != NO_TABLE {
                want.push(e["pairs"]["seed_grind_bits"].as_u64().unwrap() as u32);
            }
            assert_eq!(seeds.iter().map(|x| x.grind).collect::<Vec<_>>(), want, "{tag}: seed grinding");
            count += 1;
        }
    }
    assert_eq!(count, 48);
}

/// The shared schedule's ΣL against the separate one's (fiat-shamir.md "Shared-cycle schedule"), D_max = 32: lower by
/// 32n + 22 (the cycle rounds of Next, the Routers' t phases and the bitwise layer, 18n; two merges, 2(2n + 1); the three
/// Trees A groups, 30n + 62; against n shared rounds of loss 5 and their coefficients, 5n + 1; the RAM root γ, 1; the
/// lockstep batch, 15n + 40) and, with M operations, by 6ℓ − 21 more (DL-M1's and DL-M2's 3ℓ rounds removed; RAM
/// Twist's L = 20 address rounds at loss 3, +20; β, +1).
fn shared_delta(n: usize, l: usize, ops: u16, lp: usize) -> u64 {
    // With M operations the batched Spartan (README 5.9.1 paragraph 6) removes 3ℓ + 53 more: the smaller instance's
    // 4 + ℓ + 7 rounds of loss 3 and 10 of loss 2 and one ρ site, against β_F2's 1; Trees M in lockstep with Trees B
    // (paragraph 7) removes Trees M's γ, σ and s + ℓ rounds of Trees B's 3 steps (9ℓ + 15) and, with a pair tree, its γ
    // and σ at every step, its s + ℓ′ rounds in Trees B's steps and min(s + ℓ, s + ℓ′) in the later ones.
    if ops == 0 {
        return 32 * n as u64 + 22;
    }
    let (n, l) = (n as u64, l as u64);
    let d = n.next_power_of_two().trailing_zeros() as u64;
    let pair = if lp != NO_TABLE {
        let lp = lp as u64;
        2 * d + (0..3).map(|s| 3 * (s + lp)).sum::<u64>() + (3..d).map(|s| 3 * (s + l.min(lp))).sum::<u64>()
    } else {
        0
    };
    32 * n + 22 + 6 * l - 21 + 3 * l + 53 + 9 * l + 15 + pair
}

/// The grinding rule at the head of every squeeze run over K: b = ⌈log2 L_run⌉ (so b = ⌈log2 L⌉ for a site alone in its
/// run), but a product-tree σ grinds 1 bit whether or not the next layer's γ joins its run and a definition layer's last
/// κ_lw grinds ⌈log2(lw + 1)⌉ whether or not the next stage's γ joins it (README 5.0, 5.10.2 step 5).
fn check_grinding_rule(sites: &[Site], tag: &str) {
    for (i, k, loss, gate) in runs(sites) {
        let s = &sites[i];
        if s.field != Field::K {
            continue;
        }
        let rule = ceil_log2(loss);
        let fixed = (s.role.contains("sigma") && gate == 1) || (s.role.contains("kappa") && gate == ceil_log2(s.loss + 1));
        assert!(gate == rule || (fixed && gate >= rule), "{tag}: run at {} ({k} sites, loss {loss}) grinds {gate}, rule {rule}", s.role);
    }
}

/// The recorded verifier under `Schedule::SharedCycles` against the shared ledger, site by site (elements, grinding,
/// freshness), every run within the per-query target and on the grinding rule, and ΣL the separate ledger's minus
/// [`shared_delta`].
fn check_shared(n: usize, l: usize, ops: u16, lp: usize) {
    let (got, elements, bytes) = census_in(Schedule::SharedCycles, n, l, ops, lp);
    let want = ledger_in(Schedule::SharedCycles, n, l, ops, lp);
    let tag = format!("shared n={n} l={l} ops={ops:#06x} lp={lp}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!((g.elements, g.grind, g.fresh), (w.elements, w.grind, w.fresh), "{tag}: site {i} ({}) differs from the ledger", w.role);
    }
    assert_eq!(got.len(), want.len(), "{tag}: site count");
    let rs = runs(&want);
    for &(i, k, loss, gate) in &rs {
        assert!(within_target(want[i].field, loss, gate), "{tag}: run at {} ({k} sites) loss {loss} gate {gate}", want[i].role);
    }
    check_grinding_rule(&want, &tag);
    let sigma = sigma_l(&want);
    assert_eq!(sigma + shared_delta(n, l, ops, lp), sigma_l(&ledger_pairs(n, l, ops, lp)), "{tag}: ΣL against the separate schedule");
    let multi = rs.iter().filter(|r| r.1 > 1).count();
    assert_eq!(multi, shared_runs(n, ops, lp, l), "{tag}: multi-site runs");
    let nonces = want.iter().filter(|s| s.grind > 0).count();
    let work: u64 = want.iter().filter(|s| s.grind > 0).map(|s| 1u64 << s.grind).sum();
    println!(
        "census shared n={n} l={l} lp={lp} ops={ops:#06x} narg_bytes={bytes} k_elements={elements} sites={} sigma_L={sigma} separate_sigma_L={} nonce_sites={nonces} grind_work={work} multi_site_runs={multi}",
        got.len(),
        sigma + shared_delta(n, l, ops, lp)
    );
}

/// The shared schedule's multi-site squeeze runs. Without M operations 14: Spartan's λ; the bitwise layer's last bit round
/// with the coefficients; the boundary points with RAM Twist's γ; the RAM root γ with the lockstep's first γ; the
/// lockstep's σ–γ runs into steps 1 and 4 (leaves open before steps 2 and 3); DL-A's and DL-B's κ_6 with the next γ;
/// Trees B 2, the Shout tree 3; DL-C's κ_4 with Shout's γ. With M operations 16 + (d − 1), d = log2 of Trees M's D: the
/// first two of those runs go (DL-M1's 1-bit γ and DL-M1's κ's between) and so does DL-B's κ_6 run (the register γ
/// follows Trees M's leaves); M-Spartan's λ_M, DL-M1's γ with the coefficients, κ_3 with DL-M2's γ, β with RAM Twist's
/// γ, DL-B's κ_4 with Trees M's first γ and Trees M's d − 1 σ–γ runs come. A pair table moves DL-B's κ_4 run (e_p
/// between) to the pair stage's β with μ and adds the pair tree's d − 1 and, while ℓ ≤ n − 3, DL-M2's κ_4 with the row
/// merge's γ.
fn shared_runs(n: usize, ops: u16, lp: usize, l: usize) -> usize {
    if ops == 0 {
        return 14;
    }
    let d = n.next_power_of_two().trailing_zeros() as usize;
    // The batched Spartan has no run of the last F2^128 row challenge with λ (c_M is absorbed between): CPU Spartan's
    // and M-Spartan's runs are gone. The Trees B + M lockstep has σ–γ runs into every step but step 3 (Trees B's leaves
    // open there), d − 2, replacing Trees B's 2 and Trees M's (and the pair tree's) d − 1; DL-B's κ_4 runs with register
    // Twist's γ instead of Trees M's first (with a pair table e_p comes between, as before).
    10 + d + if lp != NO_TABLE { (l + 3 <= n) as usize } else { 0 }
}

#[test]
fn shared_cycles_census_matches_the_ledger() {
    for (n, l, ops, lp) in [
        (12, NO_TABLE, 0, NO_TABLE),
        (13, NO_TABLE, 0, NO_TABLE),
        (12, 8, MOP_ALL, NO_TABLE),
        (12, 11, MOP_ALL, NO_TABLE),
        (12, 8, 0x0009, NO_TABLE),
        (12, 11, 0x0040, NO_TABLE),
        (12, 11, 0x0020, NO_TABLE),
        (12, 8, 0x0009, 10),
        (12, 11, MOP_ALL, 9),
    ] {
        check_shared(n, l, ops, lp);
    }
    if let Ok(v) = std::env::var("FS_CENSUS_NL") {
        for item in v.split(',') {
            let f: Vec<&str> = item.trim().split(':').collect();
            let ops = f.get(2).map_or(MOP_ALL, |p| u16::from_str_radix(p.trim_start_matches("0x"), 16).unwrap());
            let lp = f.get(3).map_or(NO_TABLE, |p| p.parse().unwrap());
            check_shared(f[0].parse().unwrap(), f[1].parse().unwrap(), ops, lp);
        }
    }
}

/// The shared ledger's transcription over n = 9..32, every ℓ and op-set class, and design C (bignum-mul's set and the
/// full set, ℓ = L_MIN .. n − 1, ℓ′ = L_MIN .. n): every run within the per-query target and on the grinding rule, ΣL
/// the separate ledger's minus [`shared_delta`], and the run count of [`shared_runs`]; the separate ledger is on the
/// grinding rule too.
#[test]
fn the_shared_ledger_meets_the_delta_and_the_grinding_rule() {
    let l_min = binary_jolt::mtable::L_MIN;
    for n in 9..=32usize {
        let single = (1..n).flat_map(|l| [MOP_ALL, 0x0001, 0x0009, 0x0040, 0x1ff6, 0x0020].map(|o| (l, o, NO_TABLE))).chain([(NO_TABLE, 0, NO_TABLE)]);
        let pairs = (l_min..n).flat_map(|l| [0x0009u16, MOP_ALL].map(move |o| (l, o))).flat_map(|(l, o)| (l_min..=n).map(move |lp| (l, o, lp)));
        for (l, ops, lp) in single.chain(pairs) {
            let tag = format!("n={n} l={l} ops={ops:#06x} lp={lp}");
            let sep = ledger_pairs(n, l, ops, lp);
            check_grinding_rule(&sep, &tag);
            let lg = ledger_in(Schedule::SharedCycles, n, l, ops, lp);
            let rs = runs(&lg);
            assert!(rs.iter().all(|&(i, _, loss, gate)| within_target(lg[i].field, loss, gate)), "{tag}");
            check_grinding_rule(&lg, &tag);
            assert_eq!(sigma_l(&lg) + shared_delta(n, l, ops, lp), sigma_l(&sep), "{tag}");
            assert_eq!(rs.iter().filter(|r| r.1 > 1).count(), shared_runs(n, ops, lp, l), "{tag}");
        }
    }
}

/// The recorded verifier under `Schedule::SharedCycles` against the shared ledger file itself: every (n, ℓ, P, ℓ′) of
/// `census` in docs/security/artifacts/ledger-rv64imac-shared.json (written by ledger_rv64imac_shared.py), site by
/// site after expanding multiplicities: elements, grinding bits and freshness as recorded, loss as transcribed, and ΣL
/// and the separate schedule's ΣL as the file states.
#[test]
fn the_shared_census_matches_ledger_rv64imac_shared_json() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/security/artifacts/ledger-rv64imac-shared.json");
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).expect("ledger-rv64imac-shared.json")).unwrap();
    let entries = json["census"].as_array().expect("census list");
    assert!(entries.len() >= 9);
    for e in entries {
        let (n, l) = (e["n"].as_u64().unwrap() as usize, e["l"].as_u64().unwrap() as usize);
        let ops = u16::from_str_radix(e["P"].as_str().unwrap(), 16).unwrap();
        let lp = e["lp"].as_u64().map_or(NO_TABLE, |x| x as usize);
        let mut want: Vec<(usize, u32, bool, u64)> = Vec::new();
        for s in e["sites"].as_array().unwrap() {
            let k = s["multiplicity"].as_u64().unwrap();
            let site = (s["elements"].as_u64().unwrap() as usize, s["grind_bits"].as_u64().unwrap() as u32, s["fresh"].as_bool().unwrap(), s["loss"].as_u64().unwrap());
            want.extend((0..k).map(|_| site));
        }
        let (got, _, _) = census_in(Schedule::SharedCycles, n, l, ops, lp);
        let ours = ledger_in(Schedule::SharedCycles, n, l, ops, lp);
        let tag = format!("shared n={n} l={l} P={ops:#06x} lp={lp}");
        assert_eq!((got.len(), ours.len()), (want.len(), want.len()), "{tag}: site count");
        for (i, ((g, o), w)) in got.iter().zip(&ours).zip(&want).enumerate() {
            assert_eq!((g.elements, g.grind, g.fresh), (w.0, w.1, w.2), "{tag}: recorded site {i} ({})", o.role);
            let close = if o.field == Field::Seed { o.loss.abs_diff(w.3) <= 1 } else { o.loss == w.3 };
            assert!(close, "{tag}: loss of site {i} ({}): {} vs {}", o.role, o.loss, w.3);
        }
        assert_eq!(sigma_l(&ours), e["summary"]["sigma_L"].as_u64().unwrap(), "{tag}: ΣL");
        assert_eq!(sigma_l(&ledger_pairs(n, l, ops, lp)), e["separate"]["sigma_L"].as_u64().unwrap(), "{tag}: separate ΣL");
        println!("ledger-rv64imac-shared.json census {tag}: {} sites identical", want.len());
    }
}
