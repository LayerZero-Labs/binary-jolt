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
use magnetar::zkvm::prover::assemble::{parts_from_elf, parts_from_elf_committed};
use magnetar::zkvm::prover::e2e;
use magnetar::zkvm::prover::templates::STANDARD_PROVIDERS;
use std::path::Path;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: RoomAllocator = RoomAllocator;

/// Jolt's examples at the pin (`tests/fixtures/jolt-guests`), none with trusted advice, each with the program mode the
/// corpus proves it in (committed where full mode refuses it, Π7): three whose traces start the reserve (258k, 798k
/// and 157k steps) and two below 2^16 steps.
const GUESTS: [(&str, Mode); 5] = [
    ("backtrace-std", Mode::Committed),
    ("collatz-range", Mode::Full),
    ("p256-ecdsa-verify", Mode::Committed),
    ("fibonacci", Mode::Full),
    ("btreemap", Mode::Full),
];

#[derive(Clone, Copy)]
enum Mode {
    Full,
    Committed,
}

/// The guest's NARG string under binary WHIR in `mode` (committed: C_P precommitted first), its keys' scratch a
/// directory of its own under `scratch`; verified when `verify`.
fn prove((name, mode): (&str, Mode), scratch: &Path, tag: &str, verify: bool) -> Vec<u8> {
    let scratch = scratch.join(format!("{name}-{tag}"));
    std::fs::create_dir_all(&scratch).unwrap_or_else(|e| panic!("{name}: scratch: {e}"));
    let guest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests").join(name);
    let program = Program::read(&guest).unwrap_or_else(|e| panic!("{name}: {e}"));
    let fixture = Fixture::read(&guest.join("fixture")).unwrap_or_else(|e| panic!("{name}: {e}"));
    let env = KeyEnv { scratch: &scratch };
    let (parts, pre) = match mode {
        Mode::Full => (parts_from_elf::<DefaultHash>(&program.elf, program.config, &fixture, STANDARD_PROVIDERS).map(|p| p.0), None),
        Mode::Committed => {
            match parts_from_elf_committed::<DefaultHash>(&program.elf, program.config, &fixture, STANDARD_PROVIDERS, &env) {
                Ok((parts, _, c_p)) => (Ok(parts), Some(c_p.precommitment)),
                Err(e) => (Err(e), None),
            }
        }
    };
    let mut parts = parts.unwrap_or_else(|e| panic!("{name}: parts: {e}"));
    let params = DefaultHash::params(&parts.slots.pcs).unwrap_or_else(|e| panic!("{name}: params: {e}"));
    let pk = DefaultHash::prover_key(&params, &env).unwrap_or_else(|e| panic!("{name}: prover key: {e}"));
    let g = parts.take_g();
    let (public, witness) = (parts.public(), parts.witness());
    let narg = e2e::prove::<DefaultHash>(&pk, &public, &witness, g, pre.into_iter().collect())
        .unwrap_or_else(|e| panic!("{name}: prove: {e}"))
        .0;
    if verify {
        let vk = DefaultHash::verifier_key(&params, &env).unwrap_or_else(|e| panic!("{name}: verifier key: {e}"));
        e2e::verify_unadmitted::<DefaultHash>(&vk, &public, None, &narg).unwrap_or_else(|e| panic!("{name}: verify: {e}"));
    }
    narg
}

/// A panic's message: a refused guest's or a differing NARG's names the guest.
fn message(panic: &(dyn std::any::Any + Send)) -> String {
    match (panic.downcast_ref::<String>(), panic.downcast_ref::<&str>()) {
        (Some(s), _) => s.clone(),
        (None, Some(s)) => s.to_string(),
        (None, None) => "a panic without a message".into(),
    }
}

#[test]
fn proofs_side_by_side_equal_the_proofs_alone() {
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let dir = scratch.path().to_path_buf();
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            // One after the other: each trace that starts the reserve retires the region of the one before.
            let alone: Vec<Vec<u8>> = GUESTS.iter().map(|&g| prove(g, &dir, "alone", true)).collect();
            let before = pool::reserve_served();
            // Side by side, mixed sizes: six proofs per round, four of them of the three guests whose traces start
            // the reserve. The first of those to start owns it; the others run without it.
            for round in 0..2 {
                std::thread::scope(|s| {
                    let proofs: Vec<_> = (0..6)
                        .map(|t| {
                            let (guest, dir) = (GUESTS[(t + round) % GUESTS.len()], &dir);
                            s.spawn(move || (guest.0, prove(guest, dir, &format!("r{round}t{t}"), false)))
                        })
                        .collect();
                    for proof in proofs {
                        let (guest, narg) = proof.join().unwrap_or_else(|e| panic!("round {round}: {}", message(&*e)));
                        let i = GUESTS.iter().position(|g| g.0 == guest).unwrap();
                        assert!(narg == alone[i], "round {round}: {guest}'s NARG side by side differs from its NARG alone");
                    }
                });
            }
            (before, pool::reserve_served())
        }));
        let _ = done.send(run.map_err(|e| message(&*e)));
    });
    let (before, after) = match finished.recv_timeout(Duration::from_secs(900)) {
        Ok(Ok(counts)) => counts,
        Ok(Err(why)) => panic!("{why}"),
        Err(e) => panic!("the proofs did not end within 15 minutes ({e:?}): a wait that never ends?"),
    };
    eprintln!("reserve: {before:?} after the proofs alone, {after:?} after the proofs side by side");
    // Under the default settings on Linux the larger traces started the reserve, which served their proofs' large
    // blocks, and side by side a trace owned it again (a host that refuses its address space proves without it).
    if cfg!(target_os = "linux") && std::env::var_os("MAGNETAR_PREFAULT_RESERVE").is_none() && before.arms > 0 {
        assert!(before.served > 0, "{before:?}: the reserve armed, no block served");
        assert!(after.arms > before.arms, "{after:?}: no trace side by side started the reserve");
    } else {
        // Said on the test log, which libtest holds back for `eprintln!` in a test that passes.
        use std::io::Write;
        let why = if !cfg!(target_os = "linux") {
            "the reserve serves on Linux only"
        } else if std::env::var_os("MAGNETAR_PREFAULT_RESERVE").is_some() {
            "MAGNETAR_PREFAULT_RESERVE is set"
        } else {
            "no trace armed the reserve (a host that gives it no address space proves without it)"
        };
        let _ = writeln!(
            std::io::stderr(),
            "proofs_side_by_side_equal_the_proofs_alone: the reserve's checks skipped: {why}"
        );
    }
}
