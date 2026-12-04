//! Several proofs at once in one process, on small pools: DL-B's joint stage and its companion
//! (`subprotocols::dl::prove_broadcast_joint`) never wait on each other across proofs, nor on another proof's lanes or
//! caches (`runtime::workers` has the argument). Threads prove the census' small case at n = 17 up to Mosaic, most with
//! every M operation (an M table, l = 11) and some without one, all starting each round together. The prover's pools
//! have two workers (`RAYON_NUM_THREADS=2`: the per-core pool is then the prover's, and the companion pool has two
//! workers), so more joint stages run at once than there are companion workers; both M lanes run beside the main chain
//! on a lanes' pool of two workers. Half the threads run the frontend in `runtime::workers::install`, a whole proof on
//! a worker of the prover's pool as `e2e::prove` runs it, the others call it from their own thread. The threads of a
//! case share its inputs, built afresh for them, so their first round also starts on cold caches (the padding-aware
//! passes on). Every proof's NARG strings equal the ones proved alone. Each proof ends within a time bound of the one
//! before it, and the proofs alone within one too: a stall fails the test instead of hanging it. A binary of its own:
//! the pools are the process's, sized when first used.
#![cfg(feature = "pcs-whir")]

use magnetar::pcs::hash::DefaultHash;
use magnetar::protocol::jt;
use magnetar::runtime::workers;
use magnetar::zkvm::prover::frontend;
use magnetar::zkvm::prover::inputs::ProverInputs;
use magnetar::zkvm::prover::sites::CensusData;
use magnetar::zkvm::prover::testkit::census::{self, Plan};
use magnetar::zkvm::rom::MOP_ALL;
use magnetar::zkvm::statement::statement_digest;
use std::sync::{mpsc, Arc, Barrier};
use std::time::Duration;

/// Proofs at once: six with an M table (the companion pool's two workers and one more joint stage, and some) and two
/// without.
const THREADS: usize = 8;
/// Rounds of `THREADS` proofs. Without the fix only some rounds stall, so a run has many.
const ROUNDS: usize = 48;
/// The bound on a proof's end after the one before it, far above a round's time on a slow runner.
const BOUND: Duration = Duration::from_secs(300);

/// The case thread `t` proves: 0 with an M table, 1 (every fourth thread) without.
fn case_of(t: usize) -> usize {
    usize::from(t % 4 == 3)
}

/// Runs `f` on a thread of its own and waits for it at most [`BOUND`]: a stall fails the test instead of hanging it,
/// and a panic in `f` fails it as its own.
fn bounded<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = done.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)));
    });
    match finished.recv_timeout(BOUND).expect("the proofs alone end within the bound") {
        Ok(out) => out,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// The frontend's NARG string up to Mosaic, and the lanes' (none without an M table).
fn prove(parts: &ProverInputs) -> (Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>) {
    let digest = statement_digest(&[0; 32], &[0; 32], &parts.statement);
    let (public, witness) = (parts.public(), parts.witness());
    let mut p = jt::prover(&digest);
    let (_, lanes) = frontend::prove_before_mosaic(&mut p, &public, &witness).expect("the frontend proves");
    (p.narg().to_vec(), lanes.m, lanes.trees_m)
}

#[test]
fn concurrent_m_table_proofs_do_not_stall() {
    std::env::set_var("RAYON_NUM_THREADS", "2");
    std::env::set_var("MAGNETAR_M_LANE", "concurrent");
    std::env::set_var("MAGNETAR_TREES_M_LANE", "concurrent");
    std::env::set_var("MAGNETAR_M_LANE_THREADS", "2");
    std::env::remove_var("MAGNETAR_DENSE_PASSES");
    assert_eq!((workers::pool().current_num_threads(), workers::core_threads()), (2, 2), "the pools at two workers");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ledger-pin/ledger-jolt-census.json");
    let data = CensusData::parse(&std::fs::read_to_string(path).expect("the pinned census")).expect("the census data");
    let plan = |ops: Option<u16>, l: usize| {
        let case = data
            .cases
            .iter()
            .find(|c| (c.shape.as_str(), c.n, c.l, c.lp) == ("small", 17, l, 0) && ops.is_none_or(|ops| c.ops() == ops))
            .expect("the census' small case at n = 17");
        Plan::of(case)
    };
    let plans = [plan(Some(MOP_ALL), 11), plan(None, 0)];
    let built = |plan: &Plan| census::parts::<DefaultHash>(plan).expect("the case's parts");
    let alone = bounded({
        let plans = plans.clone();
        move || plans.iter().map(|plan| prove(&built(plan))).collect::<Vec<_>>()
    });
    assert!(alone[0].1.is_some() && alone[1].1.is_none(), "one case with an M table, one without");
    let shared: Vec<Arc<ProverInputs>> = plans.iter().map(|plan| Arc::new(built(plan))).collect();

    let start = Arc::new(Barrier::new(THREADS));
    let (done, finished) = mpsc::channel();
    for t in 0..THREADS {
        let (parts, start, done) = (Arc::clone(&shared[case_of(t)]), Arc::clone(&start), done.clone());
        std::thread::Builder::new()
            .name(format!("proof-{t}"))
            .spawn(move || {
                for round in 0..ROUNDS {
                    start.wait();
                    let run = || if t % 2 == 1 { workers::install("tests::joint_stage_concurrent", || prove(&parts)) } else { prove(&parts) };
                    let narg = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).map_err(|_| format!("proof {t} panicked in round {round}"));
                    if done.send((t, round, narg)).is_err() {
                        return;
                    }
                }
            })
            .expect("a proof thread");
    }
    drop(done);
    for round in 0..ROUNDS {
        for _ in 0..THREADS {
            let (t, r, narg) = finished
                .recv_timeout(BOUND)
                .unwrap_or_else(|_| panic!("round {round}: a proof stalled ({THREADS} at once, the pools at two workers)"));
            let narg = narg.unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(r, round);
            assert!(narg == alone[case_of(t)], "round {round}: proof {t}'s NARG strings differ from the ones proved alone");
        }
    }
}
