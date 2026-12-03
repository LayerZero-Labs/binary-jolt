//! The prefaulted reserve (`runtime::reserve`, on by default under the pool's `RoomAllocator`) with several proofs in
//! one process, as a server or the test harness runs them: in-tree guests proved one after the other, then from six
//! threads at once in two rounds (mixed sizes; the traces of 2^16 steps and more start the reserve, the smaller ones do
//! not). Every NARG string equals the one proved alone, and the whole run ends within a time bound: a wait in the
//! reserve that never ends fails the test instead of hanging it. A binary of its own: the reserve is the process's.
#![cfg(feature = "pcs-whir")]

use magnetar::pcs::hash::DefaultHash;
use magnetar::pcs::{KeyEnv, Pcs};
use magnetar::runtime::pool::{self, RoomAllocator};
use magnetar::zkvm::jolt_eei::{Fixture, Program};
use magnetar::zkvm::prover::assemble::parts_from_elf;
use magnetar::zkvm::prover::e2e;
use magnetar::zkvm::prover::templates::STANDARD_PROVIDERS;
use std::path::Path;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: RoomAllocator = RoomAllocator;

/// Jolt's examples at the pin (`tests/fixtures/jolt-guests`), none with trusted advice: three whose traces start the
/// reserve (258k, 798k and 157k steps) and two below 2^16 steps.
const GUESTS: [&str; 5] = ["backtrace-std", "collatz-range", "p256-ecdsa-verify", "fibonacci", "btreemap"];

/// The guest's NARG string under binary WHIR, its keys' scratch a directory of its own under `scratch`; verified when
/// `verify`.
fn prove(name: &str, scratch: &Path, tag: &str, verify: bool) -> Vec<u8> {
    let scratch = scratch.join(format!("{name}-{tag}"));
    std::fs::create_dir_all(&scratch).unwrap_or_else(|e| panic!("{name}: scratch: {e}"));
    let guest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests").join(name);
    let program = Program::read(&guest).unwrap_or_else(|e| panic!("{name}: {e}"));
    let fixture = Fixture::read(&guest.join("fixture")).unwrap_or_else(|e| panic!("{name}: {e}"));
    let (mut parts, _) = parts_from_elf::<DefaultHash>(&program.elf, program.config, &fixture, STANDARD_PROVIDERS)
        .unwrap_or_else(|e| panic!("{name}: parts: {e}"));
    let env = KeyEnv { scratch: &scratch };
    let params = DefaultHash::params(&parts.slots.pcs).unwrap_or_else(|e| panic!("{name}: params: {e}"));
    let pk = DefaultHash::prover_key(&params, &env).unwrap_or_else(|e| panic!("{name}: prover key: {e}"));
    let g = parts.take_g();
    let (public, witness) = (parts.public(), parts.witness());
    let narg = e2e::prove::<DefaultHash>(&pk, &public, &witness, g, Vec::new()).unwrap_or_else(|e| panic!("{name}: prove: {e}")).0;
    if verify {
        let vk = DefaultHash::verifier_key(&params, &env).unwrap_or_else(|e| panic!("{name}: verifier key: {e}"));
        e2e::verify_unadmitted::<DefaultHash>(&vk, &public, None, &narg).unwrap_or_else(|e| panic!("{name}: verify: {e}"));
    }
    narg
}

#[test]
fn proofs_side_by_side_equal_the_proofs_alone() {
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let dir = scratch.path().to_path_buf();
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // One after the other: each trace that starts the reserve retires the region of the one before.
        let alone: Vec<Vec<u8>> = GUESTS.iter().map(|g| prove(g, &dir, "alone", true)).collect();
        let (regions, served) = pool::reserve_served();
        // Side by side, mixed sizes: at most one trace owns the reserve, the others run without one.
        for round in 0..2 {
            std::thread::scope(|s| {
                let proofs: Vec<_> = (0..6)
                    .map(|t| {
                        let (guest, dir) = (GUESTS[(t + round) % GUESTS.len()], &dir);
                        s.spawn(move || (guest, prove(guest, dir, &format!("r{round}t{t}"), false)))
                    })
                    .collect();
                for proof in proofs {
                    let (guest, narg) = proof.join().expect("a proof side by side");
                    let i = GUESTS.iter().position(|g| *g == guest).unwrap();
                    assert!(narg == alone[i], "round {round}: {guest}'s NARG side by side differs from its NARG alone");
                }
            });
        }
        let _ = done.send(((regions, served), pool::reserve_served()));
    });
    let ((regions, served), after) =
        finished.recv_timeout(Duration::from_secs(900)).expect("the proofs ended, within 15 minutes, without a panic");
    eprintln!("reserve: {regions} regions mapped and {served} bytes served after the proofs alone; {after:?} after all");
    // Under the default settings on Linux the larger traces started the reserve, and it served their proofs' large
    // blocks (a host that refuses its address space proves without it).
    if cfg!(target_os = "linux") && std::env::var_os("MAGNETAR_PREFAULT_RESERVE").is_none() && regions > 0 {
        assert!(served > 0, "{regions} reserve regions mapped, no block served");
    }
}
