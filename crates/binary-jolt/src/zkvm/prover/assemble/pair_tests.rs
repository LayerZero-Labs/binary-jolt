//! Design C in the honest Magnetar prover (`mtable::pairs`): the paired witness is the same from the stored and the
//! streamed run, paired proofs verify on both sides of the row merge (ℓ + 3 <= n and not), and forged pair witnesses,
//! committed consistently and proved by the honest prover's code, are rejected. The single table's general-row prefix
//! (`mtable::prefix`) on the same runs: the general rows first, in both producers, with and without a pair table, and
//! a general row forged beyond the prefix is rejected.

use super::*;
use crate::pcs::{hash::DefaultHash, KeyEnv, Pcs, PcsKey};
use crate::pcs::Result;
use crate::subprotocols::mtable::pairs::{count_pairs, find_pairs, planes_of, records, records_of, MIN_PAIRS};
use crate::subprotocols::mtable::prefix::is_general_mop;
use crate::subprotocols::mtable::{complete_row, mcov_of, row_merge, L_G_MIN, L_MIN, NO_TABLE};
use crate::zkvm::jolt_eei::reference::minimal_elf;
use crate::zkvm::jolt_eei::Program;
use crate::zkvm::prover::e2e;
use crate::zkvm::prover::templates::STANDARD_PROVIDERS;
use crate::zkvm::prover::testkit::honest::gen::{b, i, load_u32, r, s, HALT};
use crate::zkvm::prover::types::{MWitness, PairWitness, PublicJ, WitnessJ};
use std::panic::{catch_unwind, AssertUnwindSafe};

type B = DefaultHash;

const MEM_CONF: &[u8] = br#"{"mem_conf": {"max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
    "max_untrusted_advice_size": 0, "stack_size": 4096, "heap_size": 32768}}"#;

/// An ELF of `body` (one `.text` section) with the SDK's exit: x7 stored as the first output doubleword, then the
/// termination word; and its memory configuration.
fn guest(body: &[u32]) -> (Vec<u8>, MemConfig) {
    let probe = Program::new(&minimal_elf(&[0x13, 0, 0, 0]), MEM_CONF).unwrap();
    let (out, term) = (probe.layout.output_start, probe.layout.termination);
    let mut w = body.to_vec();
    w.extend(load_u32(9, out as u32));
    w.extend([s(3, 9, 7, 0), i(0x13, 0, 11, 0, 1), s(3, 9, 11, (term - out) as i32), HALT]);
    let elf = minimal_elf(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let p = Program::new(&elf, MEM_CONF).unwrap();
    assert_eq!((p.layout.output_start, p.layout.termination), (out, term), "the I/O block does not move with the text");
    (elf, p.config)
}

fn mul(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r(0x33, 0, 1, rd, rs1, rs2)
}

fn mulhu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r(0x33, 3, 1, rd, rs1, rs2)
}

/// 127 MUL/MULHU pairs on equal registers (x1 = −1, x2 = k) and 5 other M cycles (DIVU, REMU, MULH, MULW, DIV): 259 M
/// cycles, 126 live pairs (the odd one dropped) at ℓ′ = 8 (two copies of pair 0 per half), 7 singles at ℓ = 8 (249
/// padding rows); n = N_MIN = 17, so the row merge runs. x4 (the MULHUs' rd) is never read.
fn pair_body() -> Vec<u32> {
    let mut w = vec![i(0x13, 0, 1, 0, -1)];
    for k in 1..=127 {
        w.extend([i(0x13, 0, 2, 0, k), mul(3, 1, 2), mulhu(4, 1, 2)]);
    }
    w.extend([r(0x33, 5, 1, 5, 1, 2), r(0x33, 7, 1, 6, 1, 2), r(0x33, 1, 1, 5, 1, 2), r(0x3b, 0, 1, 6, 1, 2), r(0x33, 4, 1, 5, 1, 2)]);
    w.push(r(0x33, 0, 0, 7, 3, 0)); // x7 = x3
    w
}

/// The other side of ℓ + 3 <= n at n = 17: 8,500 loop iterations with a MUL/MULHU pair (x1 = −1, x2 = k) and two
/// single MULs (x2·x1, x2·x2: other operands), then 500 iterations with a pair on other operands (x9 = −3): 9,000
/// pairs and 17,000 singles among 35,000 M cycles (ℓ0 = 16; 4·pairs exceeds the count by 1,000): ℓ′ = 15, ℓ = 15 >
/// n − 3, no row merge. The shape holds for 8,193 to 16,384 pairs with 16,385 singles up to twice the pairs.
fn merge_off_body() -> Vec<u32> {
    let mut w = vec![i(0x13, 0, 1, 0, -1), i(0x13, 0, 9, 0, -3), i(0x13, 0, 2, 0, 0)];
    w.extend(load_u32(8, 8_500));
    w.extend([i(0x13, 0, 2, 2, 1), mul(3, 1, 2), mulhu(4, 1, 2), mul(5, 2, 1), mul(6, 2, 2), b(1, 2, 8, -20)]);
    w.extend([i(0x13, 0, 2, 0, 0), i(0x13, 0, 8, 0, 500)]);
    w.extend([i(0x13, 0, 2, 2, 1), mul(3, 9, 2), mulhu(4, 9, 2), b(1, 2, 8, -12)]);
    w.push(r(0x33, 0, 0, 7, 3, 0));
    w
}

fn none() -> Fixture {
    Fixture::default()
}

/// The parts, facts and (stored) run of a body.
fn assembled(body: &[u32], stored: bool) -> (ProverInputs, RunFacts, Option<RunJ>) {
    let (elf, config) = guest(body);
    let (parts, facts, run, _) = Preprocessed::<B>::full(&elf, config, STANDARD_PROVIDERS).unwrap().assemble(&none(), stored).unwrap();
    (parts, facts, run)
}

/// Every word of a set of planes, chunk by chunk.
fn words(p: &Planes) -> Vec<u64> {
    (0..p.words).flat_map(|w| (0..p.z_cols).map(move |y| p.word(y, w))).collect()
}

/// The CPU planes' mcov column, one bit per cycle.
fn mcov_column(parts: &ProverInputs) -> Vec<bool> {
    let block = parts.circuits.cpu.blocks.iter().find(|b| b.name == "virtual.mcov").expect("the mcov block");
    let planes = parts.cpu.planes();
    (0..planes.words * 64).map(|t| (planes.word(block.base, t / 64) >> (t % 64)) & 1 == 1).collect()
}

struct Keys {
    pk: <B as Pcs>::ProverKey,
    vk: <B as Pcs>::VerifierKey,
    dir: std::path::PathBuf,
}

impl Keys {
    fn of(parts: &ProverInputs, tag: &str) -> Keys {
        let dir = std::env::temp_dir().join(format!("bj-pair-tests-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let env = KeyEnv { scratch: &dir };
        let params = B::params(&parts.slots.pcs).unwrap();
        Keys { pk: B::prover_key(&params, &env).unwrap(), vk: B::verifier_key(&params, &env).unwrap(), dir }
    }
}

impl Drop for Keys {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn prove_verify(parts: &ProverInputs, keys: &Keys) -> Vec<u8> {
    let (public, witness) = (parts.public(), parts.witness());
    let narg = e2e::prove::<B>(&keys.pk, &public, &witness, witness.slots.words.clone(), Vec::new()).expect("the paired proof").0;
    e2e::verify_unadmitted::<B>(&keys.vk, &public, None, &narg).expect("the paired proof verifies");
    narg
}

#[test]
fn paired_witness_is_the_same_stored_and_streamed() {
    let (streamed, f1, _) = assembled(&pair_body(), false);
    let (stored, f2, run) = assembled(&pair_body(), true);
    let run = run.unwrap();
    assert_eq!(f1, f2);
    assert_eq!((f1.n, f1.l, f1.lp, f1.l_g), (17, L_MIN, 8, L_G_MIN));
    let t_len = 1usize << f1.n;
    let recs = records_of(&run.cycles);
    let pairs = find_pairs(&recs);
    assert_eq!((recs.len(), pairs.len()), (259, 126));
    // The single table: 7 singles (the dropped pair and the 5 other M cycles), then 249 padding rows at T − 1.
    assert_eq!(streamed.tau, stored.tau);
    assert_eq!(streamed.tau.len(), 256);
    assert_eq!(streamed.tau.iter().filter(|&&t| t as usize == t_len - 1).count(), 249);
    // In the general-row order: DIVU, REMU, MULH, DIV, then the dropped pair's MUL and MULHU and the MULW, which run
    // before them (an inversion of the cycle order).
    assert_rows_in_prefix_order(&streamed.tau[..7], &run.cycles, 4);
    assert!(streamed.tau[..7].windows(2).any(|w| w[0] > w[1]), "the general rows are moved before earlier simple ones");
    // τ′: the MULs, then the MULHUs, each half ending with two copies of pair 0.
    let (sp, tp) = (streamed.pair.as_ref().unwrap(), stored.pair.as_ref().unwrap());
    assert_eq!(sp.0, tp.0);
    let half = 128;
    for j in 0..half {
        let (lo, hi) = if j < 126 { pairs[j] } else { pairs[0] };
        assert_eq!((sp.0[j], sp.0[half + j]), (lo, hi), "slot {j}");
    }
    assert_eq!(words(&sp.1), words(&tp.1), "P.T planes");
    assert_eq!(words(&sp.1), words(&planes_of(&sp.0)));
    assert_eq!(words(&streamed.mplanes), words(&stored.mplanes), "M planes");
    assert_eq!(words(&streamed.cpu.planes()), words(&stored.cpu.planes()), "CPU planes");
    // mcov: 1 on every M cycle (each covered once by one of the two tables), and at T − 1 the parity of the padding,
    // (2^8 − 7) mod 2 = (2^9 − 259) mod 2 = 1, as without the pair table.
    let mcov = mcov_column(&streamed);
    assert_eq!(mcov, mcov_column(&stored));
    let m_cycles: std::collections::BTreeSet<usize> = recs.iter().map(|r| r.t as usize).collect();
    for (t, &bit) in mcov.iter().enumerate() {
        assert_eq!(bit, m_cycles.contains(&t) || t == t_len - 1, "mcov at {t}");
    }
    assert_eq!(streamed.slots_w.words, stored.slots_w.words, "G");
}

/// Full proofs (WHIR, prove and verify) with a pair table on both sides of the row merge's condition ℓ + 3 <= n.
#[test]
fn paired_proofs_verify_on_both_sides_of_the_row_merge() {
    for (tag, body, l, lp, merged) in [("merge", pair_body(), L_MIN, 8, true), ("no-merge", merge_off_body(), 15, 15, false)] {
        let (parts, facts, _) = assembled(&body, false);
        // The shape on the assembled public parameters, before proving: a pair table, and the row merge on or off.
        let p = &parts.params;
        assert_eq!((facts.n, facts.l, facts.lp), (17, l, lp), "{tag}");
        assert_eq!((p.n, p.l, p.lp), (17, l, lp), "{tag}");
        assert_eq!(row_merge::should_merge(p.n, p.l, p.lp), merged, "{tag}");
        let keys = Keys::of(&parts, tag);
        prove_verify(&parts, &keys);
    }
}

/// A witness built from the run's cycles with the given single τ (padded) and τ′, committed consistently: mcov the
/// parity of the multiset τ ∪ τ′ (as the honest coverage is), the CPU planes, the single table's rows at τ, P.T from
/// τ′, and G packed from them.
struct Forged {
    cpu: CpuWitness,
    mplanes: Planes,
    tau: Vec<u32>,
    ptau: Vec<u32>,
    pplanes: Planes,
    slots: SlotWitness,
}

impl Forged {
    fn new(parts: &ProverInputs, cycles: &[CycleJ], tau: Vec<u32>, ptau: Vec<u32>) -> Forged {
        Self::edited(parts, cycles, tau, ptau, parts.params.l_g, |_| {})
    }

    /// [`Forged::new`] with the single table's rows edited once built (built under a prefix of 2^`l_g` rows).
    fn edited(parts: &ProverInputs, cycles: &[CycleJ], tau: Vec<u32>, ptau: Vec<u32>, l_g: usize, edit: impl FnOnce(&mut MTable)) -> Forged {
        let t_len = cycles.len();
        let mut mcov = mcov_of(&tau, t_len);
        mcov.iter_mut().zip(mcov_of(&ptau, t_len)).for_each(|(a, b)| *a ^= b);
        let cpu = CpuWitness::new(planes(&parts.circuits.cpu, cycles, &parts.table, Some(&mcov)), TraceJ::new(cycles));
        let mut m = m_table_of(&parts.circuits, &cpu.planes(), tau, l_g, |_, t| cycles[t]).unwrap();
        edit(&mut m);
        let mplanes = m.planes(&parts.circuits.m);
        let pplanes = planes_of(&ptau);
        let mw = MWitness { mplanes: &mplanes, tau: &m.tau, pair: Some(PairWitness { tau: &ptau, planes: &pplanes }) };
        let slots = SlotWitness::for_program(&parts.slots.g, &parts.circuits, &cpu, &mw, None);
        Forged { cpu, mplanes, tau: m.tau, ptau, pplanes, slots }
    }

    /// The honest prover's code on this witness: its NARG, or its refusal (an error or a panic).
    fn prove(&self, parts: &ProverInputs, keys: &Keys) -> Result<Vec<u8>> {
        let m = MWitness { mplanes: &self.mplanes, tau: &self.tau, pair: Some(PairWitness { tau: &self.ptau, planes: &self.pplanes }) };
        let wit = WitnessJ { cpu: &self.cpu, table: &parts.table, m, ram: &parts.ram_w, advice: &parts.advice_w, program: &parts.program_w, slots: &self.slots };
        match catch_unwind(AssertUnwindSafe(|| e2e::prove::<B>(&keys.pk, &parts.public(), &wit, self.slots.words.clone(), Vec::new()))) {
            Ok(proved) => proved.map(|(narg, _)| narg),
            Err(_) => Err("the prover panicked".into()),
        }
    }
}

/// Rejected: the prover refuses the forgery or the verifier rejects its proof.
fn rejected(what: &str, parts: &ProverInputs, keys: &Keys, forged: &Forged) {
    assert_ne!(forged.slots.words, parts.slots_w.words, "{what}: the forgery changes the committed witness");
    match forged.prove(parts, keys) {
        Err(e) => eprintln!("pair forgery {what}: refused by the prover: {e}"),
        Ok(narg) => {
            let v = e2e::verify_unadmitted::<B>(&keys.vk, &parts.public(), None, &narg);
            assert!(v.is_err(), "pair forgery {what}: ACCEPTED");
            eprintln!("pair forgery {what}: rejected by the verifier: {}", v.unwrap_err());
        }
    }
}

#[test]
fn forged_pair_witnesses_are_rejected() {
    let (parts, facts, run) = assembled(&pair_body(), true);
    let cycles = run.unwrap().cycles;
    let t_len = cycles.len();
    let keys = Keys::of(&parts, "forged");
    let narg = prove_verify(&parts, &keys);
    let pairs = find_pairs(&records_of(&cycles));
    let (tau, ptau) = (parts.tau.clone(), parts.pair.as_ref().unwrap().0.clone());
    let half = ptau.len() / 2;
    // Control: the honest τ and τ′ rebuilt here are the parts' witness, and prove the same bytes.
    let honest = Forged::new(&parts, &cycles, tau.clone(), ptau.clone());
    assert_eq!(honest.slots.words, parts.slots_w.words);
    assert_eq!(honest.prove(&parts, &keys).unwrap(), narg);

    // (a) A MULHU slot pointing at a MULHU with other operands (pairs 1 and 2 swap their MULHUs: coverage unchanged).
    let mut p = ptau.clone();
    p.swap(half + 1, half + 2);
    rejected("(a) MULHU of other operands", &parts, &keys, &Forged::new(&parts, &cycles, tau.clone(), p));
    // (b) A low-half slot pointing at a MULHU (pair 1's halves swapped).
    let mut p = ptau.clone();
    p.swap(1, half + 1);
    rejected("(b) MULHU in the low half", &parts, &keys, &Forged::new(&parts, &cycles, tau.clone(), p));
    // (c) W_hi off by one bit: pair 1's MULHU writes hi ^ 1 to x4 (Inc_reg there and at x4's next write follow; x4 is
    // never read), so the CPU trace is consistent and only the pair's product relation fails.
    let mut forged_cycles = cycles.clone();
    let (t_hi, t_next) = (pairs[1].1 as usize, pairs[2].1 as usize);
    assert_eq!((forged_cycles[t_hi].wa, forged_cycles[t_next].wa), (4, 4));
    forged_cycles[t_hi].wv ^= 1;
    forged_cycles[t_hi].inc_reg ^= 1;
    forged_cycles[t_next].inc_reg ^= 1;
    rejected("(c) W_hi off by one bit", &parts, &keys, &Forged::new(&parts, &forged_cycles, tau.clone(), ptau.clone()));
    // (d) A paired cycle also left in the single table (pair 1's MUL replaces a padding row): parity 0 there.
    let mut t2: Vec<u32> = tau.iter().copied().filter(|&t| t as usize != t_len - 1).chain([pairs[1].0]).collect();
    t2.sort_unstable();
    t2.resize(tau.len(), (t_len - 1) as u32);
    rejected("(d) a paired cycle in the single table", &parts, &keys, &Forged::new(&parts, &cycles, t2, ptau.clone()));
    // (e) A pair slot moved to a non-M cycle (pair 1's MUL slot to the ADDI before it).
    let mut p = ptau.clone();
    assert_eq!(cycles[pairs[1].0 as usize - 1].mop, 0);
    p[1] = pairs[1].0 - 1;
    rejected("(e) a slot at a non-M cycle", &parts, &keys, &Forged::new(&parts, &cycles, tau.clone(), p));
    // (f) ℓ′ changed in the public parameters after proving, with the slots of that parameter set (same PCS layout).
    for lp in [facts.lp + 1, NO_TABLE] {
        let params = ProofParams { lp, ..parts.params };
        let slots = SlotLayout::for_program::<B>(&parts.key, &params, &parts.statement).unwrap();
        let public = PublicJ { params: &params, slots: &slots, ..parts.public() };
        let same_layout = keys.vk.layout() == slots.pcs;
        let v = e2e::verify_unadmitted::<B>(&keys.vk, &public, None, &narg);
        assert!(v.is_err(), "(f) ℓ′ = {lp}: ACCEPTED");
        eprintln!("pair forgery (f) ℓ′ = {lp} (same PCS layout: {same_layout}): {}", v.unwrap_err());
    }
}

/// On the corpus guests with M operations, the pair count `pairs::choose` takes (without matching) is the matcher's,
/// and the ECDSA verifiers pair.
#[test]
fn the_pair_count_is_the_matchers_on_the_guests() {
    use crate::zkvm::prover::params::ProgramMode;
    use crate::zkvm::prover::testkit::{self, honest::IntervalRegions};
    use crate::zkvm::prover::{honest, keygen, ram::window::Window, table::TableJ};
    let guests = [("secp256k1-ecdsa-verify", true), ("p256-ecdsa-verify", true), ("recover-ecdsa", true), ("muldiv", false), ("modinv", false)];
    for (name, ecdsa) in guests {
        let (elf, config, fixture) = testkit::corpus_guest(name);
        let options = keygen::KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None };
        let record = keygen::program_record_with(&elf, config, &options).unwrap();
        let table = TableJ::build(&record, STANDARD_PROVIDERS).unwrap();
        let text = (record.image.text_start, record.image.text_end);
        let l_range = Window::bounds(&record.layout, text).unwrap();
        let regions = |panic| IntervalRegions::from_layout(&record.layout, text, l_range.1, panic);
        let setup = honest::Setup {
            entry: record.image.entry,
            loaded: &record.image.loaded,
            text,
            layout: &record.layout,
            w_pc: table.w_pc(),
            ops: table.ops,
            n_range: (8, 24),
            l_range,
        };
        let h = honest::run_with(&setup, &table, regions, &fixture).unwrap();
        let recs = records(&h.run);
        let p = count_pairs(&recs);
        assert_eq!(p, find_pairs(&recs).len(), "{name}");
        if ecdsa {
            assert!(p >= MIN_PAIRS && h.lp != NO_TABLE, "{name}: {p} pairs, lp {}", h.lp);
        }
    }
}

/// The M rows `tau` (unpadded) in the general-row order: `general` general cycles ascending, then the simple ones
/// ascending.
fn assert_rows_in_prefix_order(tau: &[u32], cycles: &[CycleJ], general: usize) {
    let is_general = |t: &u32| is_general_mop(cycles[*t as usize].mop);
    assert!(tau[..general].iter().all(is_general) && !tau[general..].iter().any(is_general), "general rows first: {tau:?}");
    assert!(tau[..general].is_sorted() && tau[general..].is_sorted(), "each part in cycle order: {tau:?}");
}

/// No pair table, and general cycles after simple ones: 40 MULs on distinct operands (no MULHU: nothing pairs), then
/// DIVU, MULH, REM, then 40 more MULs. ℓ = L_MIN, ℓ_g = L_G_MIN.
fn split_body() -> Vec<u32> {
    let mut w = vec![i(0x13, 0, 1, 0, 7), i(0x13, 0, 2, 0, 0)];
    let muls = |w: &mut Vec<u32>| {
        for _ in 0..40 {
            w.extend([i(0x13, 0, 2, 2, 3), mul(3, 1, 2)]);
        }
    };
    muls(&mut w);
    w.extend([r(0x33, 5, 1, 5, 2, 1), r(0x33, 1, 1, 6, 2, 1), r(0x33, 6, 1, 5, 2, 1)]);
    muls(&mut w);
    w.push(r(0x33, 0, 0, 7, 3, 0)); // x7 = x3
    w
}

/// §6.3 of the split-table design: on a run with a genuine inversion (general cycles after simple ones) and no pair
/// table, the stored and the streamed producers give the same τ (general rows first, each part in cycle order), the
/// same M rows and the same planes and G; the proof verifies.
#[test]
fn split_witness_is_the_same_stored_and_streamed() {
    let (streamed, f1, _) = assembled(&split_body(), false);
    let (stored, f2, run) = assembled(&split_body(), true);
    let run = run.unwrap();
    assert_eq!(f1, f2);
    assert_eq!((f1.l, f1.lp, f1.l_g), (L_MIN, NO_TABLE, L_G_MIN));
    let m_count = run.cycles.iter().filter(|c| c.mop != 0).count();
    assert_eq!(m_count, 83);
    assert_eq!(streamed.tau, stored.tau);
    assert_rows_in_prefix_order(&streamed.tau[..m_count], &run.cycles, 3);
    assert!(streamed.tau[..m_count].windows(2).any(|w| w[0] > w[1]), "an inversion");
    assert_eq!(words(&streamed.mplanes), words(&stored.mplanes), "M planes");
    assert_eq!(words(&streamed.cpu.planes()), words(&stored.cpu.planes()), "CPU planes");
    assert_eq!(mcov_column(&streamed), mcov_column(&stored));
    assert_eq!(streamed.slots_w.words, stored.slots_w.words, "G");
    let keys = Keys::of(&streamed, "split");
    prove_verify(&streamed, &keys);
}

/// `k` DIVU cycles on distinct dividends (general singles), then a MUL.
fn divu_body(k: usize) -> Vec<u32> {
    let mut w = vec![i(0x13, 0, 1, 0, 100), i(0x13, 0, 2, 0, 3)];
    for _ in 0..k {
        w.extend([i(0x13, 0, 1, 1, 1), r(0x33, 5, 1, 5, 1, 2)]);
    }
    w.push(mul(7, 5, 2));
    w
}

/// §6.3 of the split-table design: the boundary of L_G_MIN end to end. 64 general singles take ℓ_g = 6 and 65 take
/// ℓ_g = 7 (ℓ = L_MIN); the stored and the streamed producers agree on G, and both proofs verify.
#[test]
fn the_prefix_grows_past_64_general_rows() {
    for (k, l_g, tag) in [(64, L_G_MIN, "boundary-64"), (65, L_G_MIN + 1, "boundary-65")] {
        let (streamed, f1, _) = assembled(&divu_body(k), false);
        let (stored, f2, _) = assembled(&divu_body(k), true);
        assert_eq!(f1, f2);
        assert_eq!((f1.l, f1.lp, f1.l_g), (L_MIN, NO_TABLE, l_g), "{k} general rows");
        assert_eq!(streamed.slots_w.words, stored.slots_w.words, "G");
        prove_verify(&streamed, &Keys::of(&streamed, tag));
    }
}

/// §6.4(a) of the split-table design, end to end: the DIVU row (R ≠ 0) moved beyond the prefix of 2^ℓ_g rows (swapped
/// with a padding row), with R and the carry chains zeroed and the definitions recomputed, committed consistently. The
/// honest assembly refuses that order (`prefix::check_prefix`); the forgery, proved by the honest prover's code, is
/// rejected (the M6 rows still hold, the product relation fails: `prefix` tests it row by row).
#[test]
fn a_general_row_beyond_the_prefix_is_rejected() {
    let (parts, facts, run) = assembled(&pair_body(), true);
    let cycles = run.unwrap().cycles;
    assert_eq!((facts.l, facts.l_g), (L_MIN, L_G_MIN));
    let keys = Keys::of(&parts, "prefix");
    prove_verify(&parts, &keys);
    let divu = 1u16 << MOp::Divu.mop_bit();
    let at = parts.tau.iter().position(|&t| cycles[t as usize].mop == divu).expect("the DIVU row");
    let beyond = 1usize << L_G_MIN;
    assert!(at < beyond && cycles[parts.tau[beyond] as usize].mop == 0, "a padding row beyond the prefix");
    let mut tau = parts.tau.clone();
    tau.swap(at, beyond);
    let refused = m_table_of(&parts.circuits, &parts.cpu.planes(), tau.clone(), facts.l_g, |_, t| cycles[t])
        .err()
        .expect("the honest assembly refuses a general row beyond the prefix");
    assert!(refused.contains(&format!("M row {beyond}")), "{refused}");
    // The forged table: the honest rows of that order (built under the whole table), the DIVU row zeroed.
    let ptau = parts.pair.as_ref().unwrap().0.clone();
    let forged = Forged::edited(&parts, &cycles, tau, ptau, facts.l, |m| {
        let h = m.rows[beyond];
        assert!(h.r != 0, "the DIVU row needs R");
        m.rows[beyond] = complete_row(MOp::Divu, h.x, h.y, h.w, h.cc, h.q, 0, false, false, h.t);
        let z = m.rows[beyond];
        assert_eq!((z.r, z.c1, z.c2, z.c3, z.c4), (0, 0, 0, 0, 0));
    });
    rejected("a DIVU row beyond the prefix, R and the chains zeroed", &parts, &keys, &forged);
}
