//! J4x: the honest prover's parameter choice (J2.3, J14.2 S1, S2, S7; plan §4.3's refinement column): the chosen n,
//! L and d_U are the least admitted, and a run with more than T/2 M cycles takes the next n (R1 #13).

use binary_jolt::subprotocols::mtable;
use binary_jolt::subprotocols::mtable::pairs;
use binary_jolt::zkvm::prover::testkit::honest::IntervalRegions;
use binary_jolt::zkvm::prover::exec::{CycleJ, RunJ};
use binary_jolt::zkvm::prover::honest::{choose_d_u, choose_l_ram, choose_n, run_stats};

#[test]
fn n_is_the_least_admitted() {
    // The halting step at cycle h needs T > h.
    for (h, want) in [(0u64, 1usize), (1, 1), (2, 2), (1023, 10), (1024, 11), ((1 << 20) - 1, 20)] {
        assert_eq!(choose_n(h, 0, 0, 1, 30).unwrap(), want, "halt at {h}");
    }
    // n_min holds.
    assert_eq!(choose_n(5, 0, 0, 12, 30).unwrap(), 12);
    // M cycles: at most T/2 (2^ℓ rows, ℓ < n, ℓ >= the M table's minimum).
    let ops = 1u16; // MUL
    assert_eq!(choose_n(100, 512, ops, 1, 30).unwrap(), 10);
    assert_eq!(choose_n(100, 513, ops, 1, 30).unwrap(), 11, "more than T/2 M cycles takes the next n");
    assert_eq!(choose_n(100, 1, ops, 1, 30).unwrap(), mtable::L_MIN + 1, "the M table's least size");
    // Least: n − 1 fails one of the two conditions.
    for (h, m) in [(3000u64, 0usize), (3000, 2049), (70_000, 40_000), (10, 300)] {
        let n = choose_n(h, m, ops, 1, 30).unwrap();
        let fits = |n: usize| (h < 1u64 << n) && mtable::choose_l(n, ops, m).is_some();
        assert!(fits(n) && !fits(n - 1), "h {h}, m {m}: n {n}");
    }
    // Refused above n_max.
    assert!(choose_n(1 << 20, 0, 0, 1, 20).is_err());
    assert_eq!(choose_n(1 << 20, 0, 0, 1, 21).unwrap(), 21);
}

#[test]
fn l_and_d_u_are_the_least_admitted() {
    assert_eq!(choose_l_ram(None, 17, 32).unwrap(), 17);
    assert_eq!(choose_l_ram(Some((1 << 17) - 1), 17, 32).unwrap(), 17);
    assert_eq!(choose_l_ram(Some(1 << 17), 17, 32).unwrap(), 18);
    assert_eq!(choose_l_ram(Some((1 << 24) + 5), 20, 32).unwrap(), 25);
    assert_eq!(choose_l_ram(Some(5), 20, 32).unwrap(), 20);
    assert!(choose_l_ram(Some(1 << 28), 17, 28).is_err(), "an access outside the largest window (N6)");

    assert_eq!(choose_d_u(0, 1 << 20).unwrap(), None);
    for (len, want) in [(1usize, 3u32), (8, 3), (9, 4), (16, 4), (17, 5), (4096, 12), (4097, 13)] {
        assert_eq!(choose_d_u(len, 1 << 20).unwrap(), Some(want), "len {len}");
    }
    assert_eq!(choose_d_u(4096, 4096).unwrap(), Some(12), "d_U = log2 s_U fills the region");
    assert!(choose_d_u(4097, 4096).is_err());
}

#[test]
fn run_stats_count_m_cycles_and_the_largest_access() {
    let c = |mop: u16, mem: Option<u64>| CycleJ { mop, memory_access: mem.is_some(), ramaddr: mem.unwrap_or(0), ..CycleJ::default() };
    let cycles = vec![c(1, None), c(0, Some(7)), c(1 << 4, None), c(0, Some(300)), c(0, None), c(0, None)];
    let r = RunJ { cycles, halt_cycle: 4, steps: 5 };
    assert_eq!(run_stats(&r), (2, Some(300)));
}

#[test]
fn untrusted_component_is_the_zero_padded_string() {
    use binary_jolt::zkvm::prover::honest::choose_d_u;
    use binary_jolt::zkvm::prover::trace::untrusted_words;
    let s: Vec<u8> = (1..=13u8).collect();
    let d_u = choose_d_u(s.len(), 1 << 10).unwrap().unwrap();
    let w = untrusted_words(&s, d_u);
    assert_eq!((d_u, w.len()), (4, 2));
    assert_eq!(w[0], u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]));
    assert_eq!(w[1], u64::from_le_bytes([9, 10, 11, 12, 13, 0, 0, 0]));
    assert_eq!(untrusted_words(&[], 3), vec![0]);
}

#[test]
fn run_with_is_the_least_honest_trace() {
    use binary_jolt::zkvm::jolt_eei::Device;
    use binary_jolt::zkvm::jolt_eei::Fixture;
    use binary_jolt::protocol::TestRng;
    use binary_jolt::subprotocols::router::rows::FetchTable;
    use binary_jolt::zkvm::prover::advice_source::HonestHost;
    use binary_jolt::zkvm::prover::exec::{run, MachineJ};
    use binary_jolt::zkvm::prover::honest::{run_with, Setup};
    use binary_jolt::zkvm::prover::testkit::honest::gen::*;
    use binary_jolt::zkvm::prover::testkit::honest::ProgramFx;
    use binary_jolt::zkvm::prover::RAM_START;
    let provs = providers();
    for seed in 0..4u64 {
        let mut rng = TestRng(0x4ac0 + seed);
        let mut body = random_body_mixed(&mut rng, 120 + 40 * seed as usize);
        // Write two output words (the statement's outputs) and, for seed 3, an M-heavy tail.
        let l = {
            let mut c = config();
            c.program_size = 0;
            binary_jolt::zkvm::jolt_eei::layout::Layout::new(&c).unwrap()
        };
        body.extend(load_u32(9, l.output_start as u32).into_iter().map(Ins::W));
        body.push(Ins::W(s(3, 9, 7, 0)));
        body.push(Ins::W(s(3, 9, 10, 8)));
        // The SDK's exit: the termination word = 1.
        body.push(Ins::W(i(0x13, 0, 11, 0, 1)));
        body.push(Ins::W(s(3, 9, 11, (l.termination - l.output_start) as i32)));
        if seed == 3 {
            for _ in 0..300 {
                body.push(Ins::W(r(0x33, 0, 1, 7, 7, 10)));
            }
        }
        let fx = ProgramFx::from_parcels(program_mixed(&body, seed % 2 == 0), config(), Device::default(), false, &provs);
        let ops = (0..1u64 << fx.table.w_f).fold(0u16, |o, j| o | fx.table.row_at(2 * j).mop);
        let image = fx.image();
        let setup = Setup { entry: RAM_START, loaded: &image, text: fx.text, layout: &fx.layout, w_pc: fx.table.w_pc(), ops, n_range: (8, 22), l_range: (17, 32) };
        let fixture = Fixture { input: vec![], trusted_advice: vec![], untrusted_advice: vec![], advice_tape: None };
        let h = run_with(&setup, &fx.table, |p| IntervalRegions::from_layout(&fx.layout, fx.text, fx.l, p), &fixture).expect("honest");
        // T = 2^n is the least n admitted for the halting cycle and the M cycles; the stall fills the rest.
        assert_eq!(h.run.cycles.len(), 1 << h.n);
        let (m, k) = run_stats(&h.run);
        assert_eq!(choose_n(h.run.halt_cycle as u64, m, ops, 8, 22).unwrap(), h.n);
        assert_eq!(choose_l_ram(k, 17, 32).unwrap(), h.l_ram);
        // (ℓ, ℓ′): the pairing rule on the run's M cycles: no M table without an M cycle (whatever P), else the least
        // table that holds them (the unpaired ℓ) and no pair table where nothing pairs.
        let recs = pairs::records(&h.run);
        let c = pairs::choose(h.n, ops, &recs);
        assert_eq!((h.l, h.lp), (c.l, c.lp));
        // ℓ_g: the least prefix of the single table holding its general rows (every general M cycle is a single).
        let general = recs.iter().filter(|r| mtable::prefix::is_general_mop(r.mop)).count();
        assert_eq!(h.l_g, mtable::prefix::l_g_for(h.l, general));
        if m == 0 {
            assert_eq!((h.l, h.lp, h.l_g), (mtable::NO_TABLE, mtable::NO_TABLE, mtable::NO_TABLE), "seed {seed}: no M cycle, no M table (P = {ops:#x})");
        } else if c.lp == mtable::NO_TABLE {
            assert_eq!(mtable::choose_l(h.n, ops, m).unwrap(), h.l);
        }
        if seed == 3 {
            assert!(m >= 300 && (h.l == mtable::L_MIN.max(64 - (m as u64 - 1).leading_zeros() as usize)), "M table holds {m} cycles");
        }
        // The same cycles as the executor's own run at that T.
        let mut host = HonestHost::new(RAM_START, fx.bytes(), vec![]);
        let mut mj = MachineJ::new(0, fx.table.w_pc(), fx.ram());
        let direct = run(&mut mj, &fx.table, &fx.regions, &mut host, None, 1 << h.n, |_, _| {}).unwrap();
        assert_eq!(direct.cycles, h.run.cycles);
        assert_eq!(direct.halt_cycle, h.run.halt_cycle);
        // The outputs are the two stored doublewords; no panic; no untrusted string.
        let k_out = (l.output_start - fx.layout.io_start()) / 8;
        let stored = |k: u64| direct.cycles[..=direct.halt_cycle].iter().rev().find(|c| c.memory_access && c.store && c.ramaddr == k).map(|c| c.rv2).unwrap();
        assert_eq!(h.outputs.len() as u64, l.output_end - l.output_start);
        assert_eq!(u64::from_le_bytes(h.outputs[..8].try_into().unwrap()), stored(k_out));
        assert_eq!(u64::from_le_bytes(h.outputs[8..16].try_into().unwrap()), stored(k_out + 1));
        assert!(!h.panic);
        assert_eq!(h.d_u, None);
    }
}

/// p is the device's flag (any store into the panic doubleword); the final panic and termination words must be J6.4's
/// E = (p, 1 - p), or the run is unprovable (S5).
#[test]
fn run_with_reads_p_from_the_device_flag() {
    use binary_jolt::zkvm::jolt_eei::Device;
    use binary_jolt::zkvm::jolt_eei::Fixture;
    use binary_jolt::subprotocols::router::rows::FetchTable;
    use binary_jolt::zkvm::prover::honest::{run_with, Setup};
    use binary_jolt::zkvm::prover::testkit::honest::gen::*;
    use binary_jolt::zkvm::prover::testkit::honest::ProgramFx;
    use binary_jolt::zkvm::prover::RAM_START;
    let provs = providers();
    let l = {
        let mut c = config();
        c.program_size = 0;
        binary_jolt::zkvm::jolt_eei::layout::Layout::new(&c).unwrap()
    };
    let (pan, term) = ((l.panic - l.output_start) as i32, (l.termination - l.output_start) as i32);
    // (panic word value, termination word value; None: no store) -> the expected p, or a refusal.
    let cases: [(Option<i32>, Option<i32>, Result<bool, &str>); 6] = [
        (None, Some(1), Ok(false)),
        (Some(1), None, Ok(true)),
        (None, None, Err("S5")),
        (Some(2), None, Err("S5")),
        (Some(1), Some(1), Err("S5")),
        (Some(0), Some(1), Err("S5")),
    ];
    for (k, (w_pan, w_term, want)) in cases.into_iter().enumerate() {
        let mut body = load_u32(9, l.output_start as u32);
        for (v, off) in [(w_pan, pan), (w_term, term)] {
            if let Some(v) = v {
                body.push(i(0x13, 0, 11, 0, v));
                body.push(s(3, 9, 11, off));
            }
        }
        let fx = ProgramFx::new(program(&body), config(), Device::default(), false, &provs);
        let ops = (0..1u64 << fx.table.w_f).fold(0u16, |o, j| o | fx.table.row_at(2 * j).mop);
        let image = fx.image();
        let setup = Setup { entry: RAM_START, loaded: &image, text: fx.text, layout: &fx.layout, w_pc: fx.table.w_pc(), ops, n_range: (8, 22), l_range: (17, 32) };
        let fixture = Fixture { input: vec![], trusted_advice: vec![], untrusted_advice: vec![], advice_tape: None };
        let got = run_with(&setup, &fx.table, |p| IntervalRegions::from_layout(&fx.layout, fx.text, fx.l, p), &fixture);
        match (got, want) {
            (Ok(h), Ok(p)) => assert_eq!(h.panic, p, "case {k}"),
            (Err(e), Err(row)) => assert_eq!(e.row, row, "case {k}: {}", e.why),
            (got, want) => panic!("case {k}: {:?} against {want:?}", got.map(|h| h.panic)),
        }
    }
}
