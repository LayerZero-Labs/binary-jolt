//! The tracer path's per-group layer (`jolt_mode::tracer_group`, `tracer_host`, `tracer_layer`) against the sequential
//! executor: the records the tracer would give for each guest instruction are taken here from the executor's own run
//! (the doublewords its rows access, before and after; the cells 1..39 it writes; for an advice write, the doublewords
//! it reads), and the layer, started at any instruction boundary from that boundary's state, must reproduce the
//! executor's cycles word for word to the halt. A record the layer cannot reproduce (a changed value, a missing
//! doubleword, another next instruction, a shifted tape, another appended byte) is refused. The tracer's own rows
//! (Jolt's lowerings) are the J4h oracle's part.

use binary_jolt::jolt_eei::machine::{advice_write_range, Device, ADVICE_WRITE_CALL_ID};
use binary_jolt::protocol::TestRng;
use binary_jolt::jolt_mode::advice_source::HonestHost;
use binary_jolt::jolt_mode::tracer_group::{halt_rule, run_records, GroupRecords, TracerMemory, DIVERGENCE};
use binary_jolt::jolt_mode::tracer_layer::{chunk_machine, chunk_machine_reusing, take_ram, ChunkStart, TracerHost};
use binary_jolt::jolt_mode::exec::{run, CycleJ, DeviceView, MachineJ, WindowRam, CODE_BASE};
use binary_jolt::jolt_mode::testkit::honest::gen::*;
use binary_jolt::jolt_mode::testkit::honest::ProgramFx;
use binary_jolt::jolt_mode::RAM_START;
use std::sync::Arc;

/// AdviceL{B,H,W,D} (f7 = log2 of the width) into rd.
fn adv(f7: u32, rd: u32) -> u32 {
    0x5b | rd << 7 | f7 << 25
}

const HOST_IO: u32 = 0x5b | 2 << 12;

/// The state before one instruction: its first cycle, its records, the cells, pc_F and RAM, the tape position and
/// length.
#[derive(Clone)]
struct Before {
    first: usize,
    g: GroupRecords,
    x: [u64; 128],
    pc_f: u64,
    /// The RAM before the instruction (the tracer's memory a test may hand the layer).
    ram: WindowRam,
    tape_at: usize,
    tape_len: usize,
}

/// The executor's run of a program, cut into instructions.
struct Reference {
    fx: ProgramFx,
    tape: Arc<Vec<u8>>,
    cycles: Vec<CycleJ>,
    groups: Vec<Before>,
}

fn device_view(fx: &ProgramFx) -> DeviceView {
    let io = fx.layout.io_start();
    DeviceView { panic_k: Some((fx.layout.panic - io) / 8), term_k: Some((fx.layout.termination - io) / 8) }
}

/// The executor's run with `tape` as the honest tape (its advice writes append nothing here: the tape holds the bytes
/// they append, where the reads find them); `tape_len0` is the tape's length before the run's first append.
fn reference(words: Vec<u32>, tape: Vec<u8>, tape_len0: usize) -> Reference {
    let parcels = words.iter().flat_map(|&w| [w as u16, (w >> 16) as u16]).collect();
    let fx = ProgramFx::from_parcels(parcels, config(), Device::default(), false, &providers());
    let io = fx.layout.io_start();
    let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
    let mut host = HonestHost::new(RAM_START, fx.bytes(), tape.clone());
    let mut states = vec![(m.x, m.pc_f, m.ram.clone())];
    let mut bounds = Vec::new();
    let out = run(&mut m, &fx.table, &fx.regions, &mut host, device_view(&fx), 1 << 12, |mj, bd, _| {
        states.push((mj.x, mj.pc_f, mj.ram.clone()));
        bounds.push((bd.pc_f, bd.first, bd.rows));
    })
    .expect("the executor's run halts");
    let mut groups = Vec::new();
    let (mut tape_at, mut tape_len) = (0usize, tape_len0);
    for (i, &(pc_f, first, rows)) in bounds.iter().enumerate() {
        let mut g = GroupRecords { pc_a: CODE_BASE + pc_f, ..GroupRecords::default() };
        for c in &out.cycles[first..first + rows] {
            if c.memory_access {
                g.access(io + 8 * c.ramaddr, c.ramrv, c.ramrv ^ c.inc_ram);
            }
            g.write(c.wa, c.wv);
        }
        let (x, pc_before, ram) = &states[i];
        let w = fx.words[(pc_f / 4) as usize];
        let appended = if w == HOST_IO && x[10] as u32 == ADVICE_WRITE_CALL_ID { advice_write_range(&fx.layout, x[11], x[12]) } else { None };
        if let Some(r) = &appended {
            for a in (r.start & !7..r.end).step_by(8) {
                g.access(a, ram.get(ram.index(a).unwrap()), ram.get(ram.index(a).unwrap()));
            }
        }
        groups.push(Before { first, g, x: *x, pc_f: *pc_before, ram: ram.clone(), tape_at, tape_len });
        if w & 0x7f == 0x5b && (w >> 12) & 7 == 0 && w >> 25 <= 3 {
            tape_at += 1 << (w >> 25);
        }
        tape_len += appended.map_or(0, |r| (r.end - r.start) as usize);
    }
    Reference { fx, tape: Arc::new(tape), cycles: out.cycles[..=out.halt_cycle].to_vec(), groups }
}

/// The layer from instruction `s` to the halt, with `edit` applied to the records first: its cycles and the host's
/// final tape length, or the refusal.
fn layer_from(r: &Reference, s: usize, edit: impl Fn(usize, &mut GroupRecords)) -> Result<(Vec<CycleJ>, usize), (String, String)> {
    layer_with(r, s, None, edit)
}

/// The tracer's memory as the reference has it: instruction `i`'s RAM before it.
fn reference_memory(r: &Reference, i: usize, a: u64) -> Option<u64> {
    let ram = &r.groups[i].ram;
    ram.index(a).map(|k| ram.get(k))
}

/// [`layer_from`] with a tracer memory `memory(i, a)` for instruction `i`.
fn layer_with(
    r: &Reference,
    s: usize,
    memory: Option<&dyn Fn(usize, u64) -> Option<u64>>,
    edit: impl Fn(usize, &mut GroupRecords),
) -> Result<(Vec<CycleJ>, usize), (String, String)> {
    let fx = &r.fx;
    let b = &r.groups[s];
    let start = ChunkStart { pc_f: b.pc_f, cells: b.x, word0: fx.ram().get(0), tape_at: b.tape_at, tape_len: b.tape_len, cycle: b.first as u64, pending_self_jump: None };
    let mut m = chunk_machine(&start, fx.table.w_pc(), fx.layout.io_start(), fx.l).map_err(|e| (e.row.to_string(), e.why))?;
    let mut host = TracerHost::new(RAM_START, Arc::new(fx.bytes()), r.tape.clone(), start.tape_at)
        .with_device(device_view(fx).panic_k)
        .with_host_io(fx.layout, start.tape_len);
    let mut out = Vec::new();
    let mut pending = start.pending_self_jump;
    for i in s..r.groups.len() {
        let mut g = r.groups[i].g.clone();
        edit(i, &mut g);
        let next = r.groups.get(i + 1).map(|n| n.g.pc_a);
        let read = |a: u64| memory.and_then(|f| f(i, a));
        let mem: Option<TracerMemory<'_>> = memory.map(|_| &read as TracerMemory<'_>);
        let o = run_records(&mut m, &mut host, &fx.table, &fx.regions, &g, mem, next, |c| out.push(c)).map_err(|e| (e.row.to_string(), e.why))?;
        if halt_rule(&o, g.pc_a, &mut pending).map_err(|e| (e.row.to_string(), e.why))? {
            assert_eq!(i + 1, r.groups.len(), "the layer halts at the last instruction");
        }
    }
    Ok((out, host.tape_len))
}

fn body(rng: &mut TestRng) -> Vec<u32> {
    let mut b = vec![adv(3, 7), adv(0, 8), adv(2, 9), adv(1, 0)];
    b.extend(random_body(rng, 200));
    b
}

fn tape() -> Vec<u8> {
    (0..64u8).map(|b| b.wrapping_mul(151).wrapping_add(0x9d)).collect()
}

#[test]
fn the_layer_reproduces_the_executor_from_every_boundary() {
    for seed in 0..8u64 {
        let mut rng = TestRng(0xb1a7 + seed);
        let r = reference(program(&body(&mut rng)), tape(), 64);
        assert!(r.groups.len() > 50);
        for s in (0..r.groups.len()).step_by(7).chain([r.groups.len() - 1]) {
            let (out, _) = layer_from(&r, s, |_, _| {}).unwrap_or_else(|e| panic!("seed {seed}, start {s}: refused {e:?}"));
            assert_eq!(out, r.cycles[r.groups[s].first..], "seed {seed}, start {s}");
        }
    }
}

/// RAM Twist's relation on a stream from the program's entry RAM: every access (and window word 0 on rows without
/// one) reads the last value written there.
fn ram_consistent(r: &Reference, cycles: &[CycleJ]) -> bool {
    let entry = r.fx.ram();
    let mut written = std::collections::HashMap::new();
    for c in cycles {
        let k = c.ramaddr;
        if c.ramrv != *written.get(&k).unwrap_or(&entry.get(k)) {
            return false;
        }
        if c.memory_access && c.inc_ram != 0 {
            written.insert(k, c.ramrv ^ c.inc_ram);
        }
    }
    true
}

/// The first instruction at or after `from` whose records satisfy `p`.
fn find(r: &Reference, from: usize, p: impl Fn(&GroupRecords) -> bool) -> usize {
    (from..r.groups.len()).find(|&i| p(&r.groups[i].g)).expect("such an instruction")
}

#[test]
fn records_the_layer_cannot_reproduce_are_refused() {
    let mut rng = TestRng(0xb1a7);
    let r = reference(program(&body(&mut rng)), tape(), 64);
    let refused = |s: usize, edit: &dyn Fn(usize, &mut GroupRecords)| layer_from(&r, s, edit).expect_err("refused");
    // A load's doubleword with another value: the loaded register differs from the tracer's.
    let i = find(&r, 4, |g| !g.words.is_empty() && !g.cells.is_empty());
    let (row, why) = refused(0, &|j, g| {
        if j == i {
            g.words[0].before ^= 1 << 7;
            g.words[0].after ^= 1 << 7;
        }
    });
    assert_eq!(row, DIVERGENCE, "{why}");
    // A doubleword the rows access, missing from the records: strict RAM.
    let (row, why) = refused(0, &|j, g| {
        if j == i {
            g.words.clear();
        }
    });
    assert!(row == DIVERGENCE && why.contains("do not hold"), "{why}");
    // The same with the tracer's memory: the doubleword comes from it and the group runs again, the same cycles.
    let memory = |j: usize, a: u64| reference_memory(&r, j, a);
    let (out, _) = layer_with(&r, 0, Some(&memory), |j, g| {
        if j == i {
            g.words.clear();
        }
    })
    .unwrap_or_else(|e| panic!("refused {e:?}"));
    assert_eq!(out, r.cycles);
    // A tracer memory with a WRONG value for it: never a silent different run. Either the cross-check refuses (the value
    // reaches a register the tracer recorded), or the stream differs from the executor's and breaks RAM consistency
    // (RAM Twist's relation: every access reads the last value written), so its proof fails.
    for bit in [0, 7, 31, 63] {
        let wrong = |j: usize, a: u64| reference_memory(&r, j, a).map(|v| if j == i { v ^ 1 << bit } else { v });
        match layer_with(&r, 0, Some(&wrong), |j, g| {
            if j == i {
                g.words.clear();
            }
        }) {
            Err((row, why)) => assert_eq!(row, DIVERGENCE, "bit {bit}: {why}"),
            Ok((out, _)) => {
                assert_ne!(out, r.cycles, "bit {bit}");
                assert!(!ram_consistent(&r, &out), "bit {bit}: a wrong value must break RAM consistency");
            }
        }
    }
    assert!(ram_consistent(&r, &r.cycles));
    // A tracer memory that does not have the doubleword: refused.
    let (row, why) = layer_with(&r, 0, Some(&|_, _| None), |j, g| {
        if j == i {
            g.words.clear();
        }
    })
    .expect_err("refused");
    assert!(row == DIVERGENCE && why.contains("do not hold"), "{why}");
    // A store's doubleword with another value after the group.
    let k = find(&r, 4, |g| g.words.iter().any(|w| w.before != w.after));
    let (row, why) = refused(0, &|j, g| {
        if j == k {
            g.words.iter_mut().for_each(|w| w.after ^= 1);
        }
    });
    assert!(row == DIVERGENCE && why.contains("doubleword"), "{why}");
    // A register the tracer wrote with another value (one kind 1 does not write: the cross-check's other side).
    let (row, why) = refused(0, &|j, g| {
        if j == 10 {
            g.cells.push((31, 0x5eed));
        }
    });
    assert!(row == DIVERGENCE && why.contains("x31"), "{why}");
    // The tracer continuing elsewhere.
    let (row, why) = refused(5, &|j, g| {
        if j == 5 {
            g.pc_a += 4;
        }
    });
    assert!(row == DIVERGENCE && why.contains("pc_F"), "{why}");
    // Advice words for an inline call where the instruction makes none are dropped (Jolt's own, as DIV's).
    assert!(layer_from(&r, 0, |j, g| {
        if j == 3 {
            g.advice.push(7);
        }
    })
    .is_ok());
}

#[test]
fn the_tape_position_is_part_of_the_state() {
    let mut rng = TestRng(0xb1a8);
    let mut r = reference(program(&body(&mut rng)), tape(), 64);
    // Starting at the second AdviceL with the position one byte off: the loaded value differs from the tracer's.
    let s = (0..r.groups.len()).find(|&i| r.groups[i].tape_at > 0).expect("an AdviceL after the first");
    r.groups[s].tape_at += 1;
    let (row, why) = layer_from(&r, s, |_, _| {}).expect_err("refused");
    assert_eq!(row, DIVERGENCE, "{why}");
}

/// Two words stored at the scratch doubleword, appended by an advice write (aligned) and again from byte 3 (unaligned),
/// then read back.
fn host_io_program() -> Vec<u32> {
    let mut b = load_u32(13, 0x8899_AABB);
    b.push(s(2, 6, 13, 0));
    b.extend(load_u32(13, 0xCCDD_EEFF));
    b.push(s(2, 6, 13, 4));
    b.extend(load_u32(10, ADVICE_WRITE_CALL_ID));
    b.extend([i(0x13, 0, 11, 6, 0), i(0x13, 0, 12, 0, 8), HOST_IO]);
    b.extend([i(0x13, 0, 11, 6, 3), i(0x13, 0, 12, 0, 5), HOST_IO]);
    b.extend([adv(3, 7), adv(2, 8), adv(0, 9)]);
    program(&b)
}

const APPENDED: [u8; 13] = [0xBB, 0xAA, 0x99, 0x88, 0xFF, 0xEE, 0xDD, 0xCC, 0x88, 0xFF, 0xEE, 0xDD, 0xCC];

#[test]
fn advice_writes_are_recomputed_and_checked_against_the_tape() {
    // The tracer's tape: 3 bytes before the run's appends (unread), then the 13 appended bytes.
    let mut tape = vec![1, 2, 3];
    tape.extend(APPENDED);
    // The executor reads from position 0 in this reference, so give it the appended bytes first and a tape position
    // of 3 to the layer: the reads see the same bytes either way.
    let r = {
        let mut r = reference(host_io_program(), APPENDED.to_vec(), 3);
        r.tape = Arc::new(tape.clone());
        for b in &mut r.groups {
            b.tape_at += 3;
        }
        r
    };
    for s in [0, 5, r.groups.len() - 4] {
        let (out, tape_len) = layer_from(&r, s, |_, _| {}).unwrap_or_else(|e| panic!("start {s}: refused {e:?}"));
        assert_eq!(out, r.cycles[r.groups[s].first..], "start {s}");
        assert_eq!(tape_len, tape.len(), "the appends end at the tape's end");
    }
    // Another byte in the tracer's tape where the second write appends: refused at that write.
    let mut bad = tape.clone();
    bad[3 + 9] ^= 0x40;
    let r2 = Reference { fx: r.fx, tape: Arc::new(bad), cycles: r.cycles.clone(), groups: r.groups.clone() };
    let (row, why) = layer_from(&r2, 0, |_, _| {}).expect_err("refused");
    assert!(row == DIVERGENCE && why.contains("appends"), "{why}");
    // The written doubleword missing from the advice write's records: strict RAM for the host's reads.
    let w = find(&r2, 0, |g| g.words.len() == 1 && g.cells.is_empty() && g.words[0].before == g.words[0].after);
    let (row, why) = layer_from(&r2, 0, |j, g| {
        if j == w {
            g.words.clear();
        }
    })
    .expect_err("refused");
    assert!(row == DIVERGENCE && why.contains("do not hold"), "{why}");
    // With the tracer's memory, the host's read comes from it.
    let memory = |j: usize, a: u64| reference_memory(&r2, j, a);
    assert!(layer_with(&r2, 0, Some(&memory), |j, g| {
        if j == w {
            g.words.clear();
        }
    })
    .is_err_and(|(_, why)| why.contains("appends")));
}

#[test]
fn chunk_starts_are_validated() {
    let mut rng = TestRng(0xb1a9);
    let r = reference(program(&body(&mut rng)), tape(), 64);
    let fx = &r.fx;
    let b = &r.groups[3];
    let ok = ChunkStart { pc_f: b.pc_f, cells: b.x, word0: 0, tape_at: 0, tape_len: 0, cycle: 0, pending_self_jump: None };
    assert!(chunk_machine(&ok, fx.table.w_pc(), fx.layout.io_start(), fx.l).is_ok());
    let odd = ChunkStart { pc_f: b.pc_f | 1, ..ok.clone() };
    assert!(chunk_machine(&odd, fx.table.w_pc(), fx.layout.io_start(), fx.l).is_err());
    let mut cells = b.x;
    cells[0] = 1;
    assert!(chunk_machine(&ChunkStart { cells, ..ok.clone() }, fx.table.w_pc(), fx.layout.io_start(), fx.l).is_err());
    assert!(chunk_machine(&ok, fx.table.w_pc(), fx.layout.io_start() + 4, fx.l).is_err());
}

#[test]
fn a_record_that_contradicts_the_chunk_is_refused() {
    // host_io_program stores two words into one doubleword (two groups), so the second store's record of it must agree
    // with what the first left. Its high word changed in both before and after values (a word store does not show it,
    // and the after check alone would pass): refused at the seed (the within-chunk consistency check).
    let r = reference(host_io_program(), APPENDED.to_vec(), 0);
    let seen_before = |j: usize, addr: u64| r.groups[..j].iter().any(|e| e.g.words.iter().any(|v| v.addr == addr));
    let later = (1..r.groups.len()).find(|&j| r.groups[j].g.words.iter().any(|w| seen_before(j, w.addr))).expect("a doubleword accessed twice");
    let addr = r.groups[later].g.words.iter().find(|w| seen_before(later, w.addr)).unwrap().addr;
    assert!(layer_from(&r, 0, |_, _| {}).is_ok());
    let (row, why) = layer_from(&r, 0, |j, g| {
        if j == later {
            for w in g.words.iter_mut().filter(|w| w.addr == addr) {
                w.before ^= 1 << 63;
                w.after ^= 1 << 63;
            }
        }
    })
    .expect_err("refused");
    assert!(row == DIVERGENCE && why.contains("the chunk holds"), "{why}");
}

#[test]
fn a_fetched_doubleword_written_in_its_group_is_refused() {
    // The condition on the tracer memory: a doubleword the callback supplies must not be written in its group
    // (the callback may read before or after the tick). A store's doubleword dropped from its records and fetched
    // instead, with the value before the store or after it: refused either way, never another stream.
    let mut rng = TestRng(0xb1a7);
    let r = reference(program(&body(&mut rng)), tape(), 64);
    let k = find(&r, 4, |g| g.words.iter().any(|w| w.before != w.after));
    let after = |j: usize, a: u64| match r.groups[j].g.words.iter().find(|w| w.addr == a) {
        Some(w) if j == k => Some(w.after),
        _ => reference_memory(&r, j, a),
    };
    let before = |j: usize, a: u64| reference_memory(&r, j, a);
    for (name, mem) in [("before", &before as &dyn Fn(usize, u64) -> Option<u64>), ("after", &after)] {
        let (row, why) = layer_with(&r, 0, Some(mem), |j, g| {
            if j == k {
                g.words.clear();
            }
        })
        .expect_err("refused");
        assert!(row == DIVERGENCE && why.contains("stores into"), "{name}: {why}");
    }
}

#[test]
fn more_than_64_fetched_doublewords_are_refused() {
    // An advice write of 1024 bytes (128 doublewords of the zeroed scratch area): with its records the layer runs it;
    // with the records dropped and a tracer memory, the host's 128 reads would be fetched: refused past 64.
    let mut b = load_u32(10, ADVICE_WRITE_CALL_ID);
    b.extend([i(0x13, 0, 11, 6, 0), i(0x13, 0, 12, 0, 1024), HOST_IO]);
    let r = reference(program(&b), vec![0; 1024], 0);
    let (out, tape_len) = layer_from(&r, 0, |_, _| {}).unwrap_or_else(|e| panic!("refused {e:?}"));
    assert_eq!((out, tape_len), (r.cycles.clone(), 1024));
    let w = find(&r, 0, |g| g.words.len() == 128);
    let memory = |j: usize, a: u64| reference_memory(&r, j, a);
    let (row, why) = layer_with(&r, 0, Some(&memory), |j, g| {
        if j == w {
            g.words.clear();
        }
    })
    .expect_err("refused");
    assert!(row == DIVERGENCE && why.contains("more than 64"), "{why}");
}

#[test]
fn a_worker_reusing_its_ram_and_host_gives_the_same_cycles() {
    // One worker's state across chunks (chunk_machine_reusing, TracerHost::reset): a RAM full of other values and a
    // host that ran another chunk. The layer reads only what each group seeds, so every chunk gives the executor's
    // cycles.
    let mut rng = TestRng(0xb1aa);
    let r = reference(program(&body(&mut rng)), tape(), 64);
    let fx = &r.fx;
    let mut ram = WindowRam::new(fx.layout.io_start(), fx.l);
    for k in (0..1u64 << fx.l).step_by(97) {
        ram.set(k, k.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    }
    let mut host = TracerHost::new(RAM_START, Arc::new(fx.bytes()), r.tape.clone(), 0).with_device(device_view(fx).panic_k).with_host_io(fx.layout, 0);
    let cuts = [0, r.groups.len() / 3, 2 * r.groups.len() / 3, r.groups.len()];
    let mut out = Vec::new();
    let mut pending = None;
    for w in cuts.windows(2) {
        let b = &r.groups[w[0]];
        let start = ChunkStart { pc_f: b.pc_f, cells: b.x, word0: fx.ram().get(0), tape_at: b.tape_at, tape_len: b.tape_len, cycle: b.first as u64, pending_self_jump: None };
        let mut m = chunk_machine_reusing(&start, fx.table.w_pc(), ram).expect("machine");
        host.reset(RAM_START, Arc::new(fx.bytes()), r.tape.clone(), start.tape_at, start.tape_len);
        for i in w[0]..w[1] {
            let g = &r.groups[i].g;
            let next = r.groups.get(i + 1).map(|n| n.g.pc_a);
            let o = run_records(&mut m, &mut host, &fx.table, &fx.regions, g, None, next, |c| out.push(c)).unwrap_or_else(|e| panic!("group {i}: {e:?}"));
            halt_rule(&o, g.pc_a, &mut pending).expect("halt rule");
        }
        ram = take_ram(&mut m);
    }
    assert_eq!(out, r.cycles);
}
