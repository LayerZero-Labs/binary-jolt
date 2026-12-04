//! The prefaulted reserve's bounds in one process (`runtime::reserve`, on by default under the pool's `RoomAllocator`):
//! many traces that start it, each in a proof that ends before Mosaic (its parts dropped unproved, a proof refused at
//! its start), keep its address space bounded, arm it after any number of them (more than the 32 regions it once
//! mapped at most), and give its pages faulted in ahead back. A binary of its own: the reserve is the process's.
#![cfg(all(feature = "pcs-whir", target_os = "linux"))]

use magnetar::pcs::hash::DefaultHash;
use magnetar::pcs::{KeyEnv, Pcs};
use magnetar::runtime::pool::{self, RoomAllocator};
use magnetar::zkvm::jolt_eei::{Fixture, Program};
use magnetar::zkvm::prover::assemble::parts_from_elf;
use magnetar::zkvm::prover::e2e;
use magnetar::zkvm::prover::templates::STANDARD_PROVIDERS;
use std::path::Path;

#[global_allocator]
static ALLOCATOR: RoomAllocator = RoomAllocator;

/// The traces (more than 32), and the regions the reserve may map.
const TRACES: usize = 36;
const REGIONS: usize = 4;

/// A field of `/proc/self/status` or `/proc/meminfo` in bytes.
fn kib_field(file: &str, key: &str) -> usize {
    let text = std::fs::read_to_string(file).unwrap();
    let line = text.lines().find(|l| l.starts_with(key)).unwrap_or_else(|| panic!("{key} in {file}"));
    line[key.len()..].trim().trim_end_matches("kB").trim().parse::<usize>().unwrap() * 1024
}

/// A test that returns early says so on the test log, and why: libtest holds back what `print!` and `eprint!` write in
/// a test that passes, but not what is written to the standard error stream itself.
fn skipped(why: &str) {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr(),
        "proofs_that_end_before_mosaic_keep_the_reserve_bounded: skipped: {why}"
    );
}

#[test]
fn proofs_that_end_before_mosaic_keep_the_reserve_bounded() {
    if std::env::var_os("MAGNETAR_PREFAULT_RESERVE").is_some() || std::env::var_os("MAGNETAR_PREFAULT").is_some() {
        return skipped("MAGNETAR_PREFAULT_RESERVE or MAGNETAR_PREFAULT is set");
    }
    // A larger multiple than the default, so that the pages ahead outlast the witness's blocks: a guard that did not
    // give them back would leave them resident.
    std::env::set_var("MAGNETAR_PREFAULT_RESERVE_AHEAD", "64");
    // A trace of 798k steps (n = 20): its chunks start the reserve; full mode.
    let guest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests/collatz-range");
    let program = Program::read(&guest).unwrap();
    let fixture = Fixture::read(&guest.join("fixture")).unwrap();
    let parts = || parts_from_elf::<DefaultHash>(&program.elf, program.config, &fixture, STANDARD_PROVIDERS).unwrap().0;
    drop(parts());
    let first = pool::reserve_served();
    if first.arms == 0 {
        return skipped(
            "no trace armed the reserve (a host that gives it no address space proves without it)",
        );
    }
    let (vm, rss) = (kib_field("/proc/self/status", "VmSize:"), kib_field("/proc/self/status", "VmRSS:"));
    for t in 0..TRACES {
        drop(parts());
        let now = pool::reserve_served();
        assert_eq!(now.ahead, 0, "trace {t}: pages faulted in ahead stayed after the parts were dropped unproved ({now:?})");
        assert!(now.regions <= REGIONS, "trace {t}: {now:?}");
    }
    let last = pool::reserve_served();
    eprintln!("reserve: {first:?} after the first trace, {last:?} after {TRACES} more");
    assert!(last.arms >= first.arms + TRACES, "the reserve stopped arming: {last:?}");
    assert!(last.released > first.released, "no page faulted in ahead was ever given back: {last:?}");
    let ram = kib_field("/proc/meminfo", "MemTotal:");
    let grown = kib_field("/proc/self/status", "VmSize:").saturating_sub(vm);
    assert!(grown <= REGIONS * 2 * ram + (16 << 30), "the address space grew by {} GiB", grown >> 30);
    let rss_now = kib_field("/proc/self/status", "VmRSS:");
    assert!(rss_now <= rss + (512 << 20), "the resident set grew from {} to {} MiB", rss >> 20, rss_now >> 20);

    // A proof refused at its start (an A mode the key does not admit) gives the pages ahead back before it returns.
    // The key first, from parts of its own dropped before the next trace, so that its blocks do not take the pages that
    // trace leaves ahead. Its parts hold their own guard to the end: only the proof's guard can give those pages back.
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let env = KeyEnv { scratch: scratch.path() };
    let pk = {
        let keyed = parts();
        let params = DefaultHash::params(&keyed.slots.pcs).unwrap();
        DefaultHash::prover_key(&params, &env).unwrap()
    };
    let mut parts = parts();
    parts.params.a_mode += 1;
    let g = parts.take_g();
    let before = pool::reserve_served();
    eprintln!("reserve: {before:?} before the refused proof");
    assert!(before.ahead > 0, "no page ahead before the refused proof, so its guard goes untested: {before:?}");
    let refused = e2e::prove::<DefaultHash>(&pk, &parts.public(), &parts.witness(), g, Vec::new());
    assert!(refused.is_err(), "a proof of an unadmitted A mode");
    assert_eq!(pool::reserve_served().ahead, 0, "pages faulted in ahead stayed after a refused proof");
}
