//! J4x: the kind-1 planes (`jolt_mode::trace::planes`) under J4k's kind-1 CPU circuit (`Circuit::jolt(L, w_pc)`, the
//! interface @ 5ff346de1). An honest kind-1 run's witness satisfies every F2 and packed F128 row
//! of the circuit on every cycle (`witness::check_f2`, `trace::check_f128`), across L and w_pc, with inline sequences in the pool and M rows; and each
//! forged per-cycle value below breaks a row (the planes carry the executor's values, not a completion the circuit
//! makes itself).

use binary_jolt::circuit::Circuit;
use binary_jolt::jolt_eei::machine::Device;
use binary_jolt::protocol::TestRng;
use binary_jolt::jolt_mode::advice_source::HonestHost;
use binary_jolt::jolt_mode::exec::{run, CycleJ, DeviceView, MachineJ};
use binary_jolt::jolt_mode::testkit::honest::gen::*;
use binary_jolt::jolt_mode::testkit::honest::ProgramFx;
use binary_jolt::jolt_mode::trace::{check_f128, mcov_bits, planes};
use binary_jolt::jolt_mode::RAM_START;
use binary_jolt::witness::check_f2;

/// An honest padded run of `words` and its program fixture.
fn honest(words: Vec<u32>, t: usize) -> (ProgramFx, Vec<CycleJ>) {
    let provs = providers();
    let fx = ProgramFx::new(words, config(), Device::default(), false, &provs);
    let mut host = HonestHost::new(RAM_START, fx.image()[0].1.clone(), vec![]);
    let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
    let out = run(&mut m, &fx.table, &fx.regions, &mut host, DeviceView::default(), t, |_, _, _| {}).expect("honest run");
    (fx, out.cycles)
}

fn violations(fx: &ProgramFx, cycles: &[CycleJ]) -> usize {
    let c = Circuit::jolt(fx.l as usize, fx.table.w_pc() as usize).expect("kind-1 circuit");
    let mcov = mcov_bits(cycles);
    let p = planes(&c, cycles, &fx.table, Some(&mcov));
    check_f2(&c, &p) + check_f128(&c, &p)
}

#[test]
fn honest_runs_satisfy_every_row() {
    let mut rng = TestRng(0x4a80);
    for seed in 0..4 {
        let words = program(&random_body(&mut rng, 200 + 50 * seed));
        let (fx, cycles) = honest(words, 1 << 10);
        assert_eq!(violations(&fx, &cycles), 0, "random program {seed}");
    }
    // Inline sequences in the pool (pool rows at odd coordinates, xr / ROTR rows, strict blocks, the GLV check).
    let word = |f3: u32, f7: u32| 0x0b | 12 << 7 | f3 << 12 | 10 << 15 | 11 << 20 | f7 << 25;
    for call in [word(0, 0), word(0, 1), word(0, 2), word(0, 3), word(0, 5), word(2, 5), word(7, 5)] {
        let (fx, cycles) = honest(inline_program(&mut rng, &[call]), 1 << 13);
        assert!(cycles.iter().any(|c| c.pc_f & 1 == 1));
        assert_eq!(violations(&fx, &cycles), 0, "inline {call:#010x}");
    }
}

#[test]
fn forged_cycle_values_break_a_row() {
    let mut rng = TestRng(0x4a81);
    let (fx, cycles) = honest(program(&random_body(&mut rng, 200)), 1 << 10);
    assert_eq!(violations(&fx, &cycles), 0);
    // A register-register ADD/SUB writing a register: rv1, rv2 and wv all enter its rows.
    let is_add = |c: &CycleJ| {
        use binary_jolt::router::kind1::FetchTable;
        use binary_jolt::jolt_mode::table::wvec::{kflag, kmode};
        let r = fx.table.row_at(c.pc_f);
        c.wa != 0 && r.mode == 1 << kmode::ADD && r.flags & kflag::USE_IMM == 0
    };
    let t = cycles.iter().position(|c| is_add(c)).expect("an ADD cycle");
    let m = cycles.iter().position(|c| c.mop != 0).expect("an M cycle");
    let mem = cycles.iter().position(|c| c.memory_access).expect("a memory cycle");
    let forge = |f: &dyn Fn(&mut CycleJ)| {
        let mut bad = cycles.clone();
        f(&mut bad[t]);
        violations(&fx, &bad)
    };
    assert!(forge(&|c| c.wv ^= 1 << 7) > 0, "wv");
    assert!(forge(&|c| c.rv1 ^= 1) > 0, "rv1");
    assert!(forge(&|c| c.rv2 ^= 1 << 9) > 0, "rv2");
    assert!(forge(&|c| c.next_pc_f ^= 2) > 0, "next pc");
    // The M row's value is the M table's (no CPU row), but its coverage bit is the circuit's.
    let mut bad = cycles.clone();
    bad[m].mop = 0;
    let c = Circuit::jolt(fx.l as usize, fx.table.w_pc() as usize).unwrap();
    let p = planes(&c, &cycles, &fx.table, Some(&mcov_bits(&bad)));
    assert!(check_f2(&c, &p) + check_f128(&c, &p) > 0, "mcov off an M cycle");
    let mut bad = cycles.clone();
    bad[mem].ly ^= 1 << 3;
    let loads_write = (bad[mem].wa != 0) as usize;
    assert!(violations(&fx, &bad) >= loads_write, "ly on a load");
    let mut bad = cycles.clone();
    bad[t].pc_f ^= 1; // a guest row fetched at an odd coordinate: fetch.parity
    assert!(violations(&fx, &bad) > 0, "fetch.parity");
}
