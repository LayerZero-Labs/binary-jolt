//! The review tests for J2 (`jolt_eei`), written against Jolt's tracer at 44a878f0 (read from its source:
//! crates/jolt-program/src/expand/memory/{lrw,lrd,scw,scd,shared}.rs, specs/m-mode-trap-csr-semantics.md "LR/SC",
//! tracer/src/emulator/{mmu,memory}.rs, common/src/jolt_device.rs, tracer/src/emulator/host_io.rs).
//!
//! 1. The LR/SC reservation follows Jolt's width-aware policy (reservation registers v32 word / v33 doubleword),
//!    not the RV64IMAC protocol's aligned 8-byte granule (rom/atomic.rs): the cases where the two rules disagree are pinned.
//! 2. Review findings, pinned at review time as the behaviour of d435d50f3 and inverted in the fix round
//!    to the tracer's behaviour:
//!    - m1: a heap end that is not 8-aligned (program_size not 8-aligned): Jolt's RAM has ceil(size / 8) words and
//!      serves the last doubleword below the heap end (was a Rust index panic);
//!    - m4: a store to data that shares the code image's last doubleword rewrites the doubleword (was a fault), and
//!      the next fetch reads memory as it is;
//!    - n1: an advice write of the byte at io_end appends a 0 (Jolt's host-read check is `ea > io_end`; was ignored).

use binary_jolt::jolt_eei::inline::Unavailable;
use binary_jolt::jolt_eei::layout::{Layout, MemConfig, MemError, RAM_START};
use binary_jolt::jolt_eei::machine::{Device, Fault, Machine};
use binary_jolt::rom::atomic::AOp::{self, *};
use binary_jolt::rom::{enc, Rom};

const J_SELF: u32 = 0x0000_006f;

fn config(program_size: u64) -> MemConfig {
    MemConfig {
        max_input_size: 64,
        max_trusted_advice_size: 64,
        max_untrusted_advice_size: 0,
        max_output_size: 64,
        stack_size: 4096,
        heap_size: 4096,
        program_size,
    }
}

/// Runs `words` (code at RAM_START) with the given program size, plus `extra` initial bytes after the code.
fn run_with(words: &[u32], program_size: u64, extra: &[(u64, Vec<u8>)]) -> (Machine<'static>, Result<(), Fault>) {
    let rom: &'static Rom = Box::leak(Box::new(Rom::jolt(words).unwrap()));
    let layout = Layout::new(&config(program_size)).unwrap();
    let n = rom.words().len() as u64;
    let mut image = vec![(RAM_START, rom.words().iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())];
    image.extend(extra.iter().cloned());
    let mut m = Machine::new(layout, (RAM_START, RAM_START + 4 * n), rom.rows(), rom.words(), &image, RAM_START, Device::default())
        .unwrap();
    let r = m.run(&mut Unavailable, 1 << 20, None);
    (m, r)
}

fn run(words: &[u32]) -> (Machine<'static>, Result<(), Fault>) {
    run_with(words, 4096, &[])
}

/// rd := the 32-bit `v` zero-extended.
fn li(rd: u32, v: u64) -> [u32; 4] {
    let v = v as u32;
    let lo = ((v & 0xfff) as i32) << 20 >> 20;
    let hi = v.wrapping_sub(lo as u32) >> 12;
    [enc::lui(rd, hi), enc::addi(rd, rd, lo), enc::iword(0x13, 1, 32, rd, rd), enc::iword(0x13, 5, 32, rd, rd)]
}

fn a(op: AOp, rd: u32, rs1: u32, rs2: u32) -> u32 {
    enc::aword(op, rd, rs1, rs2, false, false)
}

fn csrrw(rd: u32, csr: u32, rs1: u32) -> u32 {
    (csr << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x73
}

fn csrrs(rd: u32, csr: u32, rs1: u32) -> u32 {
    (csr << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x73
}

const X_A: u32 = 7; // A, an 8-aligned heap doubleword
const X_A4: u32 = 8; // A + 4
const X_A8: u32 = 9; // A + 8
const X_NEW: u32 = 5; // the value SC stores
const X_SC: u32 = 12; // the SC result (0 success, 1 failure)

/// One LR/SC scenario: x7 = A, x8 = A + 4, x9 = A + 8, memory at A and A + 8 preset to OLD, then `body`; returns the
/// SC result register and the two doublewords at A and A + 8 afterwards.
fn scenario(body: &[u32]) -> (u64, u64, u64) {
    const OLD: u64 = 0x1111_2222_3333_4444;
    let heap = Layout::new(&config(4096)).unwrap().heap_start();
    let mut w = Vec::new();
    w.extend(li(X_A, heap));
    w.push(enc::addi(X_A4, X_A, 4));
    w.push(enc::addi(X_A8, X_A, 8));
    w.extend(li(6, OLD & 0xffff_ffff));
    w.extend(li(10, OLD >> 32));
    w.push(enc::iword(0x13, 1, 32, 10, 10)); // slli x10, 32
    w.push(enc::rword(6, 0, false, 6, 6, 10)); // or x6, x6, x10
    w.push(enc::sword(3, 0, X_A, 6));
    w.push(enc::sword(3, 8, X_A, 6));
    w.push(enc::addi(X_NEW, 0, -1));
    w.push(enc::addi(X_SC, 0, 77));
    w.extend_from_slice(body);
    w.push(J_SELF);
    let (m, r) = run(&w);
    assert_eq!(r, Ok(()), "{body:x?}");
    let word = |addr: u64| m.ram[((addr - RAM_START) / 8) as usize];
    (m.x[X_SC as usize], word(heap), word(heap + 8))
}

const OLD: u64 = 0x1111_2222_3333_4444;

/// Jolt's LR/SC policy at the pin (specs/m-mode-trap-csr-semantics.md "4. The reservation policy: exact address and
/// width", and its eight guest tests). The comments give the RV64IMAC protocol's 8-byte-granule result where it differs.
#[test]
fn lr_sc_follow_jolts_width_aware_reservation() {
    // lr_sc_word_succeeds
    assert_eq!(scenario(&[a(LrW, 0, X_A, 0), a(ScW, X_SC, X_A, X_NEW)]), (0, OLD | 0xffff_ffff, OLD));
    // sc_without_reservation_fails_and_leaves_memory
    assert_eq!(scenario(&[a(ScW, X_SC, X_A, X_NEW)]), (1, OLD, OLD));
    // second_sc_fails_because_sc_invalidates_the_reservation
    assert_eq!(scenario(&[a(LrW, 0, X_A, 0), a(ScW, 0, X_A, 0), a(ScW, X_SC, X_A, X_NEW)]).0, 1);
    // doubleword_reservation_covers_word_sc_at_same_address
    assert_eq!(scenario(&[a(LrD, 0, X_A, 0), a(ScW, X_SC, X_A, X_NEW)]).0, 0);
    // sc_elsewhere_in_reservation_set_fails_legally: LR.D A, SC.W A+4 fails (the RV64IMAC protocol's granule rule: succeeds).
    assert_eq!(scenario(&[a(LrD, 0, X_A, 0), a(ScW, X_SC, X_A4, X_NEW)]), (1, OLD, OLD));
    // word_reservation_does_not_cover_doubleword_sc: LR.W A, SC.D A fails (the RV64IMAC protocol: succeeds).
    assert_eq!(scenario(&[a(LrW, 0, X_A, 0), a(ScD, X_SC, X_A, X_NEW)]), (1, OLD, OLD));
    // LR.W A+4, SC.W A fails (the RV64IMAC protocol: succeeds, same granule); LR.W A+4, SC.W A+4 writes the upper word only.
    assert_eq!(scenario(&[a(LrW, 0, X_A4, 0), a(ScW, X_SC, X_A, X_NEW)]).0, 1);
    assert_eq!(scenario(&[a(LrW, 0, X_A4, 0), a(ScW, X_SC, X_A4, X_NEW)]), (0, OLD | 0xffff_ffff << 32, OLD));
    // sc_pairs_with_most_recent_lr
    assert_eq!(scenario(&[a(LrD, 0, X_A, 0), a(LrD, 0, X_A8, 0), a(ScD, X_SC, X_A, X_NEW)]).0, 1);
    assert_eq!(scenario(&[a(LrD, 0, X_A, 0), a(LrD, 0, X_A8, 0), a(ScD, X_SC, X_A8, X_NEW)]), (0, OLD, u64::MAX));
    // A plain store and an AMO between LR and SC keep the reservation (only SC clears it).
    assert_eq!(scenario(&[a(LrW, 0, X_A, 0), enc::sword(2, 0, X_A, 0), a(AmoaddW, 0, X_A, X_NEW), a(ScW, X_SC, X_A, X_NEW)]).0, 0);
    // rd = x0 on both: the SC still stores.
    assert_eq!(scenario(&[a(LrD, 0, X_A, 0), a(ScD, 0, X_A, X_NEW), enc::iword(0x03, 3, 0, X_SC, X_A)]).0, u64::MAX);
}

/// reservation_survives_trap_and_mret: an ECALL into a handler that returns with MRET keeps the reservation.
#[test]
fn lr_sc_reservation_survives_ecall_and_mret() {
    // handler at word 40: mepc += 4; mret.
    let handler = 40usize;
    let mut w = Vec::new();
    w.extend(li(20, RAM_START + 4 * handler as u64));
    w.push(csrrw(0, 0x305, 20));
    let heap = Layout::new(&config(4096)).unwrap().heap_start();
    w.extend(li(X_A, heap));
    w.push(enc::addi(X_NEW, 0, -1));
    w.push(a(LrW, 0, X_A, 0));
    w.push(0x0000_0073); // ecall
    w.push(a(ScW, X_SC, X_A, X_NEW));
    w.push(J_SELF);
    w.resize(handler, J_SELF);
    w.push(csrrs(21, 0x341, 0));
    w.push(enc::addi(21, 21, 4));
    w.push(csrrw(0, 0x341, 21));
    w.push(0x3020_0073); // mret
    let (m, r) = run(&w);
    assert_eq!((r, m.x[X_SC as usize], m.csr[3]), (Ok(()), 0, 11));
}

/// A failing SC still stores (the old value), so a failing SC.W into the stack canary faults, as Jolt's tracer
/// panics on the SW of its sequence.
#[test]
fn failing_sc_into_the_canary_faults() {
    let l = Layout::new(&config(4096)).unwrap();
    let mut w = li(X_A, l.stack_end + 16).to_vec();
    w.push(a(ScW, X_SC, X_A, 0));
    w.push(J_SELF);
    let (m, r) = run(&w);
    assert!(matches!(r, Err(Fault::Memory { error: MemError::StackCanary, .. })), "{r:?}");
    assert_eq!(m.x[X_SC as usize], 0, "the SC did not complete");
}

/// Finding m1 (fixed): with a program size of 4 mod 8 (an ELF whose last section ends at 4 mod 8), the doubleword at
/// heap_end - 4 starts below the heap end. Jolt's tracer sizes its RAM with `capacity.div_ceil(8)`
/// (emulator/memory.rs) and serves the access; so does `Machine::new` now (it panicked on the RAM index).
#[test]
fn heap_end_not_8_aligned_serves_the_last_doubleword() {
    let l = Layout::new(&config(4100)).unwrap();
    assert_eq!(l.heap_end % 8, 4);
    let mut w = li(X_A, l.heap_end - 4).to_vec();
    w.push(enc::iword(0x03, 2, 0, 6, X_A)); // lw x6, 0(heap_end - 4): word-aligned, below the heap end
    w.push(J_SELF);
    let (m, r) = run_with(&w, 4100, &[]);
    assert_eq!((r, m.x[6], m.steps), (Ok(()), 0, 6));
}

/// Finding m4 (fixed): a word store to data placed right after code that ends at 4 mod 8 is Jolt's floor-addressed
/// SW, which rewrites the doubleword (the code bytes unchanged) and continues; it faulted at the store. Here the
/// program then runs into the data word, now 0, which the tracer fetches from memory: the parcel 0 is reserved, so
/// both stop with a decode failure at RAM_START + 20 after 5 steps.
#[test]
fn store_to_data_sharing_the_last_code_doubleword_runs() {
    // 5 instructions (20 bytes): the code ends at RAM_START + 20 (4 mod 8); data word at RAM_START + 20.
    let mut w = li(X_A, RAM_START + 20).to_vec(); // 4 words
    w.push(enc::sword(2, 0, X_A, 0)); // sw x0, 0(RAM_START + 20)
    assert_eq!(w.len(), 5);
    let (m, r) = run_with(&w, 24, &[(RAM_START + 20, vec![0x55, 0, 0, 0])]);
    assert!(matches!(r, Err(Fault::Decode { pc, word: 0, .. }) if pc == RAM_START + 20), "{r:?}");
    assert_eq!((m.steps, m.ram[2] >> 32), (5, 0));
}

/// Finding n1 (fixed): VirtualHostIO advice write of the single byte at io_end. Jolt: `address_fault` tests
/// `ea > io_end`, the byte's doubleword is device-readable (<= RAM_START - 8), so the byte (0) goes on the tape and
/// the following AdviceLB reads it (binary-jolt's `advice_write` rejected the range, and the AdviceLB underflowed).
#[test]
fn advice_write_of_the_byte_at_io_end() {
    let l = Layout::new(&config(4096)).unwrap();
    assert!(l.io_end + 8 <= RAM_START - 8);
    let mut w = li(10, 0xADBABE).to_vec();
    w.extend(li(11, l.io_end));
    w.push(enc::addi(12, 0, 1));
    w.push(2 << 12 | 0x5b); // VirtualHostIO
    w.push(0x5b | 13 << 7); // AdviceLB x13
    w.push(J_SELF);
    let (m, r) = run(&w);
    assert_eq!((r, m.x[13], m.advice_tape.len()), (Ok(()), 0, 1));
}
