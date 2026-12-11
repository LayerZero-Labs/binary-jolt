//! Runs without M cycles in the honest Magnetar prover (`mtable::pairs::choose`'s empty-run rule): no M table (ℓ = 0)
//! whatever the image's operation set P, and the verifier takes mcov as the public zero column. Checked here: the
//! assembly refuses ℓ = 0 for a run with M cycles; forged ℓ = 0 proofs of such a run are rejected by the verifier's
//! named checks; the proofs with and without an M table of a run without M cycles do not verify under each other's
//! parameters; Shout's claim count follows ℓ, not P.

use super::*;
use crate::pcs::{hash::DefaultHash, KeyEnv, Pcs};
use crate::protocol::{jt, zero, Claim, Error, Poly, Segment};
use crate::subprotocols::mtable::{L_MIN, NO_TABLE};
use crate::zkvm::circuit::Circuit;
use crate::zkvm::prover::program_slot::group_vars;
use crate::zkvm::prover::stage::shout;
use crate::zkvm::prover::templates::STANDARD_PROVIDERS;
use crate::zkvm::prover::testkit::corpus_guest;
use crate::zkvm::prover::types::{tag, Claims, MWitness, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{e2e, frontend};
use std::collections::BTreeSet;

type B = DefaultHash;

struct Keys {
    pk: <B as Pcs>::ProverKey,
    vk: <B as Pcs>::VerifierKey,
    dir: std::path::PathBuf,
}

impl Keys {
    /// The PCS keys of the parts' own slot layout.
    fn of(parts: &ProverInputs, what: &str) -> Keys {
        let dir = std::env::temp_dir().join(format!("bj-no-table-tests-{what}-{}", std::process::id()));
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
    let narg = e2e::prove::<B>(&keys.pk, &public, &witness, witness.slots.words.clone(), Vec::new()).expect("the honest proof").0;
    e2e::verify_unadmitted::<B>(&keys.vk, &public, None, &narg).expect("the honest proof verifies");
    narg
}

/// The honest assembly of a run with M cycles at ℓ = 0 (no M table): refused, from the streamed and the stored run.
#[test]
fn a_run_with_m_cycles_has_no_assembly_without_an_m_table() {
    let (elf, config, fixture) = corpus_guest("muldiv");
    let (_, facts) = parts_from_elf::<B>(&elf, config, &fixture, STANDARD_PROVIDERS).unwrap();
    assert_ne!(facts.l, NO_TABLE, "muldiv executes M instructions");
    for stored in [false, true] {
        match parts_from_elf_with_l::<B>(&elf, config, &fixture, STANDARD_PROVIDERS, NO_TABLE, stored) {
            Ok(_) => panic!("muldiv assembled without an M table (stored: {stored})"),
            Err(e) => {
                assert!(e.contains("M cycles without an M table"), "stored {stored}: {e}");
                eprintln!("no-table: muldiv at ℓ = 0 (stored: {stored}): refused by the assembly: {e}");
            }
        }
    }
}

/// The violated F2 rows of a witness (row indices of `c.f2`, over every cycle).
fn violated_f2_rows(c: &Circuit, p: &Planes) -> BTreeSet<usize> {
    let mut rows = BTreeSet::new();
    let mut buf = p.buf();
    for w in 0..p.words {
        let cw = p.chunk_into(w, &mut buf);
        for (i, [a, b, cc]) in c.f2.iter().enumerate() {
            let ev = |v: &Vec<usize>| v.iter().fold(0u64, |acc, &y| acc ^ cw[y]);
            if (ev(a) & ev(b)) ^ ev(cc) != 0 {
                rows.insert(i);
            }
        }
    }
    rows
}

/// The CPU circuit's row m.cover, g_m·(1 ⊕ mcov) = 0 (rv64m.md M3): the one F2 row with an empty C side whose B side is
/// 1 ⊕ mcov (the constant and the mcov column).
fn m_cover_row(c: &Circuit) -> usize {
    let mcov = c.blocks.iter().find(|b| b.name == "virtual.mcov").expect("the mcov block").base;
    let one_plus_mcov: BTreeSet<usize> = [c.const_z, mcov].into();
    let rows: Vec<usize> = c
        .f2
        .iter()
        .enumerate()
        .filter(|(_, [a, b, cc])| cc.is_empty() && (b.iter().copied().collect::<BTreeSet<_>>() == one_plus_mcov || a.iter().copied().collect::<BTreeSet<_>>() == one_plus_mcov))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(rows.len(), 1, "one m.cover row: {rows:?}");
    rows[0]
}

/// A run with M cycles proved by the honest frontend at ℓ = 0 (stage level: `frontend::prove` on parts built here, with
/// the M table removed and the parameter set's ℓ forced to 0), its CPU planes with the given mcov column; then the
/// verifier on the proof. Returns the verifier's verdict and the violated CPU F2 rows of the witness.
fn forged_without_m_table(parts: &ProverInputs, cycles: &[CycleJ], mcov: Option<&[u64]>) -> (crate::protocol::Result<()>, BTreeSet<usize>) {
    let params = ProofParams { l: NO_TABLE, lp: NO_TABLE, l_g: NO_TABLE, ..parts.params };
    let circuits = CircuitsJ::new(params.n, params.l_ram, parts.table.w_pc(), parts.table.ops, false).unwrap();
    let slots = SlotLayout::for_program::<B>(&parts.key, &params, &parts.statement).unwrap();
    let cpu = CpuWitness::new(planes(&circuits.cpu, cycles, &parts.table, mcov), TraceJ::new(cycles));
    let violated = violated_f2_rows(&circuits.cpu, &cpu.planes());
    assert_eq!(crate::zkvm::prover::trace::check_f128(&circuits.cpu, &cpu.planes()), 0, "the F128 rows hold");
    let table = m_table_of(&circuits, &cpu.planes(), Vec::new(), NO_TABLE, |_, t| cycles[t]).unwrap();
    let mplanes = table.planes(&circuits.m);
    let m = MWitness { mplanes: &mplanes, tau: &[], pair: None };
    let slots_w = SlotWitness::for_program(&slots.g, &circuits, &cpu, &m, None, None);
    let public = PublicJ { circuits: &circuits, params: &params, slots: &slots, ..parts.public() };
    let wit = WitnessJ { cpu: &cpu, table: &parts.table, m, ram: &parts.ram_w, advice: &parts.advice_w, program: &parts.program_w, slots: &slots_w, mldsa: None };
    let digest = crate::zkvm::statement::statement_digest(&[0; 32], &[0; 32], &parts.statement);
    let mut tr = jt::prover(&digest);
    frontend::prove(&mut tr, &public, &wit).expect("the honest frontend proves the forged witness");
    let mut v = jt::verifier(&digest, tr.narg());
    (frontend::verify(&mut v, &public, frontend::LaneSections::default()).map(|_| ()), violated)
}

/// A run with M cycles (muldiv) proved with ℓ = 0 is rejected by the verifier's named checks: with mcov zeroed (the M
/// cycles uncovered) the witness violates the CPU row m.cover only, and CPU Spartan's final check rejects; with the
/// honest mcov column the CPU rows hold, and the M block's mcov-claim check rejects (no M table: mcov is the public
/// zero column).
#[test]
fn m_cycles_proved_without_an_m_table_are_rejected() {
    let (elf, config, fixture) = corpus_guest("muldiv");
    let (parts, facts, run) = parts_and_run_from_elf::<B>(&elf, config, &fixture, STANDARD_PROVIDERS).unwrap();
    assert_ne!(facts.l, NO_TABLE);
    let cycles = run.cycles;
    let cover = m_cover_row(&parts.circuits.cpu);

    let (verdict, violated) = forged_without_m_table(&parts, &cycles, None);
    assert_eq!(violated, BTreeSet::from([cover]), "zero mcov violates m.cover alone");
    match verdict {
        Err(Error::Reject(why @ "batched row and cycle final claim")) => {
            eprintln!("no-table: muldiv at ℓ = 0 with mcov zeroed (row m.cover violated): rejected: {why}")
        }
        other => panic!("muldiv at ℓ = 0 with mcov zeroed: {other:?}, not Spartan's final check"),
    }

    let honest_mcov = m_coverage(&cycles, facts.l).unwrap();
    let (verdict, violated) = forged_without_m_table(&parts, &cycles, Some(&honest_mcov));
    assert!(violated.is_empty(), "the honest mcov column satisfies the CPU rows: {violated:?}");
    match verdict {
        Err(Error::Reject("mcov claim without an M table")) => eprintln!("no-table: muldiv at ℓ = 0 with the honest mcov: rejected by the mcov-claim check"),
        other => panic!("muldiv at ℓ = 0 with the honest mcov: {other:?}, not the mcov-claim check"),
    }
}

/// fibonacci (P ≠ 0, no M cycle) proved with an M table of 2^8 padding rows (ℓ = 8, selected) and without one (ℓ = 0,
/// the honest choice): both verify, and neither verifies under the other's parameter set, each arm's slots, circuits
/// and PCS key derived from its own parameters (so the rejection is the transcript's, not a stale layout's).
#[test]
fn proofs_with_and_without_an_m_table_do_not_cross_verify() {
    let (elf, config, fixture) = corpus_guest("fibonacci");
    let (with, f8) = parts_from_elf_with_l::<B>(&elf, config, &fixture, STANDARD_PROVIDERS, L_MIN, false).unwrap();
    let (without, f0) = parts_from_elf::<B>(&elf, config, &fixture, STANDARD_PROVIDERS).unwrap();
    assert_ne!(without.key.ops, 0, "fibonacci's image has M operations");
    assert_eq!((f8.l, f0.l, f8.lp, f0.lp), (L_MIN, NO_TABLE, NO_TABLE, NO_TABLE));
    // The general-row prefix follows the table: the least prefix beside the padding rows, none without a table.
    assert_eq!((f8.l_g, f0.l_g), (crate::subprotocols::mtable::L_G_MIN, NO_TABLE));
    assert_eq!((with.circuits.claims.list("shout").unwrap().len(), without.circuits.claims.list("shout").unwrap().len()), (16, 15));
    let (k8, k0) = (Keys::of(&with, "with"), Keys::of(&without, "without"));
    let (n8, n0) = (prove_verify(&with, &k8), prove_verify(&without, &k0));
    eprintln!(
        "no-table: fibonacci n = {}: with the M table n_G = {}, NARG {} bytes; without n_G = {}, NARG {} bytes",
        f0.n,
        with.slots.g.n_g,
        n8.len(),
        without.slots.g.n_g,
        n0.len()
    );
    for (what, narg, parts, keys) in [("the ℓ = 8 proof under ℓ = 0", &n8, &without, &k0), ("the ℓ = 0 proof under ℓ = 8", &n0, &with, &k8)] {
        let v = e2e::verify_unadmitted::<B>(&keys.vk, &parts.public(), None, narg);
        let e = v.expect_err(what).to_string();
        assert!(!e.contains("slots are not the parameter set's") && !e.contains("PCS key is not the key"), "{what}: refused by a stale layout: {e}");
        eprintln!("no-table: {what}: rejected: {e}");
    }
}

/// Shout takes four register selectors in either mode and 11 decoded fields without an M table or 12 with one for the same P ≠ 0
/// (fibonacci's). A pool of 12 Shout claims under ℓ = 0 is rejected by the claim-count check, fed to the Shout
/// verifier directly; 11 claims pass it (and fail later on the empty proof), and under ℓ = 8 the reverse.
#[test]
fn shout_claim_count_follows_the_m_table() {
    let (elf, config, fixture) = corpus_guest("fibonacci");
    let (without, _) = parts_from_elf::<B>(&elf, config, &fixture, STANDARD_PROVIDERS).unwrap();
    let (with, _) = parts_from_elf_with_l::<B>(&elf, config, &fixture, STANDARD_PROVIDERS, L_MIN, false).unwrap();
    assert_eq!(without.key.ops, with.key.ops);
    assert_ne!(without.key.ops, 0);
    let n = without.params.n;
    // Spartan's rom0, rom1, rom3, the boundary's rom0, the three selectors, DL-A's and DL-B's rom0, [the M Router's
    // rom3,] DL-C's rom0 and rom3: the claims' segments in production order.
    let segments = |m_table: bool| {
        let mut s = vec![Segment::Rom0, Segment::Rom1, Segment::Rom3, Segment::Rom0, Segment::QKind, Segment::QLd, Segment::QSt, Segment::Rom0, Segment::Rom0];
        if m_table {
            s.push(Segment::Rom3);
        }
        s.extend([Segment::Rom0, Segment::Rom3]);
        s
    };
    let verify = |public: &PublicJ, segs: &[Segment]| {
        let claims = segs
            .iter()
            .map(|&seg| {
                let vars = group_vars(shout::group_of(seg).unwrap()) as usize;
                Claim { poly: Poly::Virtual(seg), point: vec![zero(); vars + n], value: zero() }
            })
            .collect();
        let mut pool = Pool::default();
        pool.push(tag::SPARTAN, Claims { claims, ..Claims::default() });
        use crate::zkvm::columns::roles;
        let addr = [roles::RA1, roles::RA2, roles::WA, roles::WA].iter().map(|name| {
            let bits = public.circuits.cpu.segments[*name].clone();
            crate::protocol::EqAddrClaim { rho: vec![zero(); bits.len()], bits, point: vec![zero(); n], value: zero() }
        }).collect();
        pool.push(tag::REGISTER, Claims { addr, ..Claims::default() });
        let mut v = jt::verifier(&[0; 32], &[]);
        shout::verify(&mut v, public, &mut pool)
    };
    for (what, public, m_table, refused) in [
        ("12 claims, ℓ = 0", without.public(), true, true),
        ("11 claims, ℓ = 0", without.public(), false, false),
        ("12 claims, ℓ = 8", with.public(), true, false),
        ("11 claims, ℓ = 8", with.public(), false, true),
    ] {
        let segs = segments(m_table);
        assert_eq!(segs.len(), 11 + m_table as usize);
        match verify(&public, &segs) {
            Err(Error::Reject("shout: decoded-field claim count")) => assert!(refused, "{what}: refused by the claim count"),
            Err(e) => assert!(!refused, "{what}: {e:?}, not the claim count"),
            Ok(()) => panic!("{what}: accepted on an empty proof"),
        }
    }
    assert_eq!((shout::expected_claims(false), shout::expected_claims(true)), (11, 12));
}
