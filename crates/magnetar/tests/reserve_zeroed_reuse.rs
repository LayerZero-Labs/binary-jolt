//! The prefaulted reserve's zeroed contract through the global allocator (`runtime::reserve`, on by default under the
//! pool's `RoomAllocator`): blocks the reserve served are written and resized (grown in place at the front, grown by a
//! move, shrunk in place, shrunk below the reserve's size and moved to the system allocator) and freed; once a later
//! trace has reused their region, a zeroed vector of 64 MiB handed out over their range reads zero. A trace of 2^16
//! steps and more arms the reserve, so the traces here are a guest's parts, dropped unproved. A binary of its own: the
//! reserve is the process's.
#![cfg(all(feature = "pcs-whir", target_os = "linux"))]

use magnetar::pcs::hash::DefaultHash;
use magnetar::runtime::pool::{self, RoomAllocator};
use magnetar::zkvm::jolt_eei::{Fixture, Program};
use magnetar::zkvm::prover::assemble::parts_from_elf;
use magnetar::zkvm::prover::templates::STANDARD_PROVIDERS;
use std::hint::black_box;
use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

#[global_allocator]
static ALLOCATOR: RoomAllocator = RoomAllocator;

const MIB: usize = 1 << 20;
/// The zeroed vectors' size.
const ZEROED: usize = 64 * MIB;
/// Zeroed vectors per trace at most, and traces at most.
const ZEROED_MAX: usize = 32;
const ROUNDS: usize = 6;

/// A test that returns early says so on the test log, and why: libtest holds back what `print!` and `eprint!` write in
/// a test that passes, but not what is written to the standard error stream itself.
fn skipped(why: &str) {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr(),
        "a_reused_region_hands_out_zeroed_blocks_that_read_zero: skipped: {why}"
    );
}

fn range(v: &[u8]) -> Range<usize> {
    let p = v.as_ptr() as usize;
    p..p + v.len()
}

/// Blocks of at least the reserve's size (32 MiB under glibc), written and resized every way the reserve resizes one;
/// their ranges as written are added to `written`. All freed on return. Whether the reserve served each fresh block.
fn write_and_resize(written: &mut Vec<Range<usize>>) -> bool {
    let before = pool::reserve_served().served;
    // Taken at the front, written, then grown in place there.
    let mut a: Vec<u8> = Vec::with_capacity(40 * MIB);
    a.resize(40 * MIB, 0xa1);
    written.push(range(black_box(&a)));
    a.reserve_exact(32 * MIB);
    a.resize(72 * MIB, 0xa2);
    written.push(range(black_box(&a)));
    // A block after it, so that it grows by a move.
    let mut b = vec![0xb1u8; 48 * MIB];
    written.push(range(black_box(&b)));
    a.reserve_exact(32 * MIB);
    a.resize(104 * MIB, 0xa3);
    written.push(range(black_box(&a)));
    // Shrunk in place: its tail goes back.
    b.truncate(34 * MIB);
    b.shrink_to_fit();
    black_box(&b);
    // Shrunk below the reserve's size: moved to the system allocator.
    let mut c = vec![0xc1u8; 40 * MIB];
    written.push(range(black_box(&c)));
    c.truncate(8 * MIB);
    c.shrink_to_fit();
    black_box(&c);
    // The fresh blocks: a, b, a moved, c.
    pool::reserve_served().served - before >= (40 + 48 + 104 + 40) * MIB
}

/// Zeroed vectors of [`ZEROED`] bytes, each checked to read zero, until one starts past every written range (or
/// [`ZEROED_MAX`]): the bytes of them that lie over a written range.
fn zeroed_over(written: &[Range<usize>], round: usize) -> usize {
    let end = written.iter().map(|r| r.end).max().unwrap_or(0);
    let mut kept = Vec::new();
    let mut over = 0;
    for i in 0..ZEROED_MAX {
        // Opaque: the reads below are of the block as handed out, not of what the compiler knows a zeroed one holds.
        let v = black_box(vec![0u8; ZEROED]);
        let r = range(&v);
        if let Some(at) = v.iter().position(|&x| x != 0) {
            panic!(
                "trace {round}: zeroed vector {i} at {:#x} reads {:#x} at byte {at}",
                r.start, v[at]
            );
        }
        over += written
            .iter()
            .map(|w| w.end.min(r.end).saturating_sub(w.start.max(r.start)))
            .sum::<usize>();
        kept.push(v);
        if r.start >= end {
            break;
        }
    }
    over
}

/// Empty the pool and wait (5 s at most) until no large block is live, so that the next trace finds the region's
/// blocks all freed.
fn settle() {
    pool::clear();
    let start = Instant::now();
    while pool::allocator_marks().is_some_and(|(live, _)| live > 0)
        && start.elapsed() < Duration::from_secs(5)
    {
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_reused_region_hands_out_zeroed_blocks_that_read_zero() {
    if std::env::var_os("MAGNETAR_PREFAULT_RESERVE").is_some()
        || std::env::var_os("MAGNETAR_PREFAULT").is_some()
    {
        return skipped("MAGNETAR_PREFAULT_RESERVE or MAGNETAR_PREFAULT is set");
    }
    // A trace of 798k steps (n = 20): its chunks start the reserve.
    let guest = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests/collatz-range");
    let program = Program::read(&guest).unwrap();
    let fixture = Fixture::read(&guest.join("fixture")).unwrap();
    let parts = || {
        parts_from_elf::<DefaultHash>(&program.elf, program.config, &fixture, STANDARD_PROVIDERS)
            .unwrap()
            .0
    };
    let first = parts();
    if pool::reserve_served().arms == 0 {
        return skipped(
            "no trace armed the reserve (a host that gives it no address space proves without it)",
        );
    }
    // Written while the trace's parts are live: from the region's front past their blocks, where the next trace's
    // parts end too once the region is reused.
    let mut written = Vec::new();
    assert!(
        write_and_resize(&mut written),
        "the reserve did not serve the written blocks: {:?}",
        pool::reserve_served()
    );
    drop(first);
    for round in 1..=ROUNDS {
        settle();
        let arms = pool::reserve_served().arms;
        // Its arm reuses the region when every block of it is freed (all its pages given back), its front at 0.
        let parts = parts();
        let rearmed = pool::reserve_served().arms > arms;
        let over = zeroed_over(&written, round);
        if over > 0 {
            eprintln!(
                "trace {round}: {} MiB of zeroed vectors over written ranges read zero",
                over / MIB
            );
            return;
        }
        // Not yet over them (another region served, or the front passed them): more written ranges, from this front.
        eprintln!("trace {round}: no zeroed vector over a written range (armed again: {rearmed})");
        write_and_resize(&mut written);
        drop(parts);
    }
    panic!(
        "in {ROUNDS} traces no zeroed vector was handed out over a written range: {:?}",
        pool::reserve_served()
    );
}
