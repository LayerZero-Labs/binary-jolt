//! Invalid witnesses of RV64A on the RV64IMAC table under A mode 1 (specs/binary-jolt/rv64imac.md
//! C5, C9; docs/rv64imac-plan.md §6.5), in the style of [`crate::madv_c`]: each forged witness keeps
//! every other owner consistent with the forgery, the honest prover runs on it and the verifier must
//! reject at the pinned check. The honest runs of every A kind prove and verify.
//!
//! The forgeries: rd other than the old value on a swap row; a forged new value in the RAM increment;
//! SC success without a reservation; a forged reservation (LR.D's granule tag moved to the next
//! granule, where the SC is); leaving a sequence early; guest code jumping into an odd (sequence) row;
//! a guest row writing x32+; a forged misaligned-AMO cause (cause 4 instead of 6, and no trap at all);
//! and across the A modes (review M1 m-2, spec C9): an A mode 1 execution claimed for the image's
//! A mode 0 table, and an A mode 0 execution (the A word traps) claimed for its A mode 1 table.

use crate::exec::{Cycle, Machine};
use crate::madv_c::{rejected, rejected_against, CRun, Forge, SHOUT, SPARTAN};
use crate::rom::atomic::{AOp, TAG, VRES};
use crate::rom::{enc, flag, Rom, RomRow};

/// The checks the forgeries pin, besides Spartan's.
/// The Routers run in the shared cycle rounds (README 5.9): one final identity for Next, the Routers and the bitwise
/// layer; the register address trees are Trees B's lockstep (no merge).
const SHARED_CYCLES: &str = "shared cycle final identity";
const TREES_B: &str = "Trees B: product tree layer";

/// x6 = 0x2000 (a doubleword in RAM), x7 = rs2, x8 = the initial memory word stored there, then
/// `body`, a0 = x9 ^ the word now in memory, EBREAK.
fn program(body: &[u32]) -> Vec<u32> {
    let mut w = vec![
        enc::lui(6, 2),             // x6 = 0x2000
        enc::addi(7, 0, 0x55),      // rs2
        enc::addi(8, 0, 0x123),     // old
        enc::sword(3, 0, 6, 8),     // sd x8, 0(x6)
    ];
    w.extend(body);
    w.extend([
        enc::iword(0x03, 3, 0, 11, 6),        // ld x11, 0(x6)
        enc::rword(4, 0, false, 10, 9, 11),   // xor a0, x9, x11
        enc::EBREAK,
    ]);
    w
}

fn amo(op: AOp, rd: u32, rs1: u32, rs2: u32) -> u32 {
    enc::aword(op, rd, rs1, rs2, false, false)
}

/// The A mode 1 table of `words`, run with the forged row of `forged` and the hook.
fn run(words: &[u32], forged: Option<(usize, Forge)>, hook: &mut dyn FnMut(usize, &RomRow, &mut Cycle, &mut Machine)) -> CRun {
    CRun::with(Rom::rv64imac(words).expect("in the A mode 1 domain"), forged, hook)
}

fn honest(words: &[u32]) -> CRun {
    run(words, None, &mut |_, _, _, _| {})
}

/// The first cycle at `pc`.
fn cycle_at(r: &CRun, pc: u16) -> usize {
    r.trace.cycles.iter().position(|c| c.pc == pc && !c.halt()).unwrap_or_else(|| panic!("pc {pc:#x} not reached"))
}

/// Rewrite cycle `c`'s register write to `w` at `wa` (the register file follows).
fn write(c: &mut Cycle, m: &mut Machine, wa: u8, w: u64) {
    // Undo the honest write (inc_reg = wv ^ the cell before the cycle), then write.
    m.regs[c.wa as usize] = c.wv ^ c.inc_reg;
    let before = m.regs[wa as usize];
    c.wa = wa;
    c.wv = w;
    c.inc_reg = w ^ before;
    m.regs[wa as usize] = w;
}

/// The honest runs of every A instruction kind prove and verify under A mode 1, the SC pairs of the
/// granule rule included (LR.W then SC.D at the same address succeeds, SC.D in the next granule fails).
#[test]
fn honest_a_runs_are_accepted() {
    let next = enc::addi(13, 6, 8); // x13 = 0x2008: the next granule
    for (body, x9) in [
        (vec![amo(AOp::AmoswapD, 9, 6, 7)], 0x123),
        (vec![amo(AOp::AmoaddW, 9, 6, 7)], 0x123),
        (vec![amo(AOp::AmomaxuD, 9, 6, 7)], 0x123),
        (vec![amo(AOp::AmominW, 9, 6, 7)], 0x123),
        (vec![amo(AOp::LrD, 9, 6, 0), amo(AOp::ScD, 9, 6, 7)], 0),
        (vec![amo(AOp::LrW, 9, 6, 0), amo(AOp::ScW, 9, 6, 7)], 0),
        (vec![amo(AOp::LrW, 9, 6, 0), amo(AOp::ScD, 9, 6, 7)], 0),
        (vec![next, amo(AOp::LrD, 9, 6, 0), amo(AOp::ScD, 9, 13, 7)], 1),
        (vec![amo(AOp::ScD, 9, 6, 7)], 1),
    ] {
        let r = honest(&program(&body));
        assert_eq!(r.trace.machine.regs[9], x9, "{body:x?}");
        assert_eq!(r.r1cs_violations(), 0);
        assert_eq!(r.verdict(), Ok(()), "{body:x?}");
    }
}

/// rd other than the old value on an AMOSWAP row (the register file follows).
#[test]
fn a_swap_row_writing_another_rd_is_rejected() {
    let words = program(&[amo(AOp::AmoswapD, 9, 6, 7)]);
    let at = cycle_at(&honest(&words), 16);
    let r = run(&words, None, &mut |u, _, c, m| {
        if u == at {
            assert_eq!(c.wv, 0x123);
            write(c, m, 9, 0x124);
        }
    });
    rejected(&r, "AMOSWAP rd = old + 1", SPARTAN, true);
}

/// A forged new value in the RAM increment of a swap row (the RAM follows).
#[test]
fn a_forged_ram_increment_is_rejected() {
    for (op, name) in [(AOp::AmoswapD, "AMOSWAP.D"), (AOp::AmoaddW, "AMOADD.W")] {
        let words = program(&[amo(op, 9, 6, 7)]);
        let h = honest(&words);
        // The swap row: the sequence's last memory cycle.
        let at = (0..h.trace.cycles.len()).filter(|&u| h.trace.cycles[u].inc_ram != 0).nth(1).expect("the AMO's store");
        let r = run(&words, None, &mut |u, _, c, m| {
            if u == at {
                c.inc_ram ^= 1 << 8;
                m.ram[c.ramaddr as usize] ^= 1 << 8;
            }
        });
        rejected(&r, &format!("{name}: new value + 2^8"), SHARED_CYCLES, false);
    }
}

/// SC.D without a reservation claims success: its compare row writes 1 (the rest of the sequence
/// follows: the store of rs2 and rd = 0).
#[test]
fn sc_success_without_a_reservation_is_rejected() {
    let words = program(&[amo(AOp::ScD, 9, 6, 7)]);
    let h = honest(&words);
    let at = cycle_at(&h, 16) + 3; // entry, ORI, XOR, SLTIU: the success row
    let row = *h.rom.row(h.trace.cycles[at].fetch as usize);
    assert_eq!((h.trace.cycles[at].wv, row.wd), (0, crate::rom::atomic::V1));
    let r = run(&words, None, &mut |u, _, c, m| {
        if u == at {
            write(c, m, c.wa, 1);
        }
    });
    assert_eq!(r.trace.machine.regs[9], 0, "the forged SC succeeds");
    assert_eq!(r.trace.public_output, 0x55, "rd = 0 and memory = rs2");
    rejected(&r, "SC.D success without a reservation", SPARTAN, true);
}

/// LR.D's reservation tag at 0x2000 forged to the next granule's ((0x2008) | 7), so that a later
/// SC.D at 0x2008 succeeds.
#[test]
fn a_forged_reservation_is_rejected() {
    let words = program(&[enc::addi(13, 6, 8), amo(AOp::LrD, 9, 6, 0), amo(AOp::ScD, 9, 13, 7)]);
    let h = honest(&words);
    let at = cycle_at(&h, 20) + 1; // the ORI x63 row of the LR.D
    assert_eq!((h.trace.cycles[at].wa, h.trace.cycles[at].wv), (VRES, 0x2000 | TAG as u64));
    assert_eq!(h.trace.machine.regs[9], 1, "SC.D fails in the next granule");
    let r = run(&words, None, &mut |u, _, c, m| {
        if u == at {
            write(c, m, VRES, 0x2008 | TAG as u64);
        }
    });
    assert_eq!(r.trace.machine.regs[9], 0, "the forged SC.D succeeds");
    rejected(&r, "LR.D tag moved to the next granule", SPARTAN, true);
}

/// A sequence row continuing at the entry + 4 (the swap row of AMOADD skipped).
#[test]
fn leaving_a_sequence_early_is_rejected() {
    let words = program(&[amo(AOp::AmoaddD, 9, 6, 7)]);
    let h = honest(&words);
    let at = cycle_at(&h, 16) + 1; // the ADD row (odd)
    assert_eq!(h.trace.cycles[at].pc % 2, 1);
    let forge = |pc: u16, rom: &Rom| (RomRow { pc4: 20, ..*rom.row(pc as usize) }, pc as usize);
    rejected(&run(&words, Some((at, &forge)), &mut |_, _, _, _| {}), "AMOADD leaves after its ADD row", SPARTAN, true);
}

/// A guest row jumping into an odd row: the store row of an SC.D sequence, skipping its checks.
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn guest_code_jumping_into_an_odd_row_is_rejected() {
    // An SC.D after the EBREAK (never run), whose store row the forged NOP at 16 jumps to.
    let mut words = program(&[enc::NOP]);
    words.push(amo(AOp::ScD, 9, 6, 7));
    let h = honest(&words);
    let entry = 4 * (words.len() - 1);
    let store = {
        let mut pc = h.rom.row(entry).pc4 as usize;
        while !h.rom.row(pc).has(flag::MEM) {
            pc = h.rom.row(pc).pc4 as usize;
        }
        pc
    };
    assert_eq!(store % 2, 1);
    let at = cycle_at(&h, 16);
    let forge = move |pc: u16, rom: &Rom| (RomRow { pc4: store as u32, ..*rom.row(pc as usize) }, pc as usize);
    rejected(&run(&words, Some((at, &forge)), &mut |_, _, _, _| {}), "NOP jumps into SC.D's store row", SPARTAN, true);
}

/// A guest row writing its value to a virtual register (x32, x63) instead of its rd: every R1CS row
/// holds (wa is defined, not an input), and the register Twist's write address (from the trace)
/// disagrees with the committed wa = we·rom.wd, which Trees B's merge sees.
#[test]
fn a_guest_row_writing_x32_or_above_is_rejected() {
    let words = program(&[amo(AOp::LrD, 9, 6, 0), enc::addi(12, 0, 7), amo(AOp::ScD, 9, 6, 7)]);
    let h = honest(&words);
    let at = cycle_at(&h, 20); // addi x12, x0, 7
    for v in [32u8, VRES] {
        let r = run(&words, None, &mut |u, _, c, m| {
            if u == at {
                let w = c.wv;
                write(c, m, v, w);
            }
        });
        rejected(&r, &format!("addi writes x{v}"), TREES_B, false);
    }
}

/// An AMO at a misaligned address traps with cause 6 at its entry: forged as cause 4, and as no trap
/// (the access proceeds).
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn a_forged_misaligned_amo_cause_is_rejected() {
    let mut words = program(&[amo(AOp::AmoaddD, 9, 13, 7)]);
    words.insert(4, enc::addi(13, 6, 4)); // x13 = 0x2004: misaligned for .D
    let h = honest(&words);
    let at = cycle_at(&h, 20);
    assert_eq!((h.trace.machine.cause, h.trace.cycles[at].next_cause()), (6, 6));
    let r = run(&words, None, &mut |u, _, c, m| {
        if u == at {
            c.causes = (c.causes & 15) | 4 << 4;
            m.cause = 4;
        }
    });
    rejected(&r, "misaligned AMOADD.D with cause 4", SPARTAN, true);
    let forge = |pc: u16, rom: &Rom| {
        let r = *rom.row(pc as usize);
        (RomRow { flags: r.flags & !(flag::M1 | flag::M2 | flag::M3), ..r }, pc as usize)
    };
    rejected(&run(&words, Some((at, &forge)), &mut |_, _, _, _| {}), "misaligned AMOADD.D without a trap", SPARTAN, true);
}

/// An A mode 1 execution claimed for the image's A mode 0 table (review M1 m-2, spec C9): the honest
/// run executes the AMOADD.D sequence (odd rows, x32+) with every R1CS row holding; under A mode 0 the
/// AMO is the illegal row. The honest prover's Routers read the public table's selectors (the illegal
/// row's: no access), so the load Router's identity fails before Shout sees the rows.
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn an_a_mode_1_execution_under_the_a_mode_0_table_is_rejected() {
    let words = program(&[amo(AOp::AmoaddD, 9, 6, 7)]);
    let r = honest(&words);
    assert_eq!(r.trace.public_output, 0x123 ^ (0x123 + 0x55));
    assert!(r.trace.cycles.iter().any(|c| c.pc % 2 == 1 && !c.halt()), "the run executes odd rows");
    assert!(r.trace.cycles.iter().any(|c| c.wa >= 32), "and writes virtual registers");
    let a0 = Rom::rv64imc(&words).unwrap();
    assert!(a0.row(16).has(flag::STRAP) && a0.row(16).scause == 2, "A mode 0: the AMO is the illegal row");
    rejected_against(&r, &a0, "A mode 1 run, A mode 0 table", SHARED_CYCLES, false);
}

/// The mirror case: the A mode 0 execution of the same image (the AMO traps with cause 2, every R1CS
/// row holds) claimed for its A mode 1 table, where the AMO is a sequence entry. The run never reaches
/// EBREAK, so the boundary (cause 3 at T − 1) would reject it whatever the table; Shout rejects the
/// claim first (the illegal row executed at 16 is not the table's entry row).
#[test]
#[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
fn an_a_mode_0_execution_under_the_a_mode_1_table_is_rejected() {
    let words = program(&[amo(AOp::AmoaddD, 9, 6, 7)]);
    let r = CRun::with(Rom::rv64imc(&words).unwrap(), None, &mut |_, _, _, _| {});
    assert_eq!((r.trace.machine.cause, r.trace.machine.pc), (2, 16), "A mode 0: the AMO traps");
    let a1 = Rom::rv64imac(&words).unwrap();
    assert!(a1.row(16).has(flag::MEM) && a1.row(16).pc4 & 1 == 1, "A mode 1: a sequence entry");
    rejected_against(&r, &a1, "A mode 0 run, A mode 1 table", SHOUT, false);
}
