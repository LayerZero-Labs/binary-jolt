//! Shared sumcheck rounds for a broadcast layer and its companion.

use super::{broadcast_blocks, broadcast_rounds, draw_kappas, finish_claims, kappa_grinds, merge, read_kappas, source_columns, stage_final, G_ROUND};
use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::ColumnMap;
use crate::protocol::*;
use crate::zkvm::witness::Planes;

/// A joint stage's companion sumcheck ([`prove_broadcast_joint`]), one round at a time: n rounds over the stage's
/// variables, low variable first, of degree at most the stage's. The stage adds each round's message to its own (one
/// batched round polynomial) and hands the companion the round's challenge. Binding it computes the companion's next
/// message, the round's work, which runs beside the stage's next round. Grinding is the stage's.
pub trait Companion: Send {
    /// The companion's result after its last round.
    type Out: Send;
    /// The grinding its rounds would ask for alone: at most the stage's rounds' ([`G_ROUND`]), which protect the joint
    /// rounds.
    const GRIND: u32;
    /// The current round's message, compressed as [`prove_round`] sends it (c0, c2, ..., cd; c1 follows from the claim).
    /// It only reads what binding computed, on the stage's thread.
    fn message(&self) -> Vec<K>;
    /// Binds the current round's challenge and computes the next round's message.
    fn bind(&mut self, r: K);
    /// The result, once every round is bound (on the stage's thread, like [`Companion::message`]).
    fn finish(self) -> Self::Out;
}

/// A companion that panicked: its error.
const PANICKED: &str = "joint stage: companion panicked";

/// The companion as the stage sees it.
enum Side<C> {
    /// Between rounds.
    Here(C),
    /// Being built, or binding a challenge, in a job of the companion pool; it comes back on the channel.
    Away(std::sync::mpsc::Receiver<Result<C>>),
    /// Stopped by its error (a witness check while it is built, or a panic).
    Stopped(Error),
}

impl<C> Side<C> {
    /// Waits for the companion's job, if one is running.
    fn back(&mut self) {
        if let Side::Away(rx) = self {
            *self = match rx.recv() {
                Ok(Ok(c)) => Side::Here(c),
                Ok(Err(e)) => Side::Stopped(e),
                Err(_) => Side::Stopped(Error::Witness(PANICKED)),
            };
        }
    }

    /// The companion between rounds; none once it has stopped.
    fn here(&mut self) -> Option<&mut C> {
        self.back();
        match self {
            Side::Here(c) => Some(c),
            _ => None,
        }
    }

    /// The companion, taken out to bind a challenge; none once it has stopped.
    fn take(&mut self) -> Option<C> {
        self.back();
        match std::mem::replace(self, Side::Stopped(Error::Witness(PANICKED))) {
            Side::Here(c) => Some(c),
            stopped => {
                *self = stopped;
                None
            }
        }
    }

    /// The companion after the stage's rounds, or its error.
    fn finish(mut self) -> Result<C> {
        self.back();
        match self {
            Side::Here(c) => Ok(c),
            Side::Stopped(e) => Err(e),
            Side::Away(_) => unreachable!("the companion's job came back"),
        }
    }
}

/// The stage's transcript while the companion runs: each round message (compressed: c0, c2, c3)
/// gets the companion's coefficients added term by term (c1 follows from the batched claim on
/// both sides), and every challenge goes to the companion. The joint window draws one challenge per
/// round, never a vector.
///
/// The companion's work (built first, then each challenge bound) runs as a job of the companion pool's scope (`jobs`),
/// beside the stage's next round, or without one on this thread between the stage's rounds; a job runs under the
/// stage's padding-aware switch (`dense`; tests set it per thread). If the companion has stopped (an error, for
/// example a witness check while it is built, or a panic), the stage's messages go out alone and the stage runs to its
/// end, and the companion's error is the one returned (no proof is produced).
struct JointTr<'t, 's, 'scope, P: ?Sized, C> {
    tr: &'t mut P,
    jobs: Option<&'s rayon::Scope<'scope>>,
    dense: bool,
    side: Side<C>,
}

impl<'scope, P: ?Sized, C: Companion + 'scope> JointTr<'_, '_, 'scope, P, C> {
    /// Runs `work` (building the companion or binding a challenge) as a job of the scope, or here without one.
    fn run(&mut self, work: impl FnOnce() -> Result<C> + Send + 'scope) {
        let dense = self.dense;
        let work = move || {
            crate::zkvm::witness::inherit_dense_passes(dense, || std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or(Err(Error::Witness(PANICKED))))
        };
        self.side = match self.jobs {
            Some(jobs) => {
                let (tx, rx) = std::sync::mpsc::channel();
                jobs.spawn(move |_| {
                    let _ = tx.send(work());
                });
                Side::Away(rx)
            }
            None => match work() {
                Ok(c) => Side::Here(c),
                Err(e) => Side::Stopped(e),
            },
        };
    }
}

impl<'scope, P: ProverTr + ?Sized, C: Companion + 'scope> ProverTr for JointTr<'_, '_, 'scope, P, C> {
    fn send(&mut self, v: &[K]) {
        let mut w = v.to_vec();
        if let Some(c) = self.side.here() {
            let m = c.message();
            assert!(m.len() <= v.len(), "companion degree above the stage's");
            for (a, b) in w.iter_mut().zip(m) {
                *a += b;
            }
        }
        self.tr.send(&w);
    }
    fn challenge(&mut self) -> K {
        let r = self.tr.challenge();
        if let Some(mut c) = self.side.take() {
            self.run(move || {
                c.bind(r);
                Ok(c)
            });
        }
        r
    }
    fn challenges(&mut self, _n: usize) -> Vec<K> {
        // A vector draw would split into one-element draws here (and differ from the plain
        // transcript's `challenge_vector`), and reach the companion as round challenges.
        panic!("joint stage: the rounds draw one challenge per round, never a vector");
    }
    fn grind(&mut self, bits: u32) {
        self.tr.grind(bits)
    }
}

/// Output of a joint stage (both sides): the stage's claims, the end point, the stage's sent
/// columns and values, the companion's extra values, every κ (width, κ) and the companion's γ.
///
/// On the verifier side `companion` is the companion's final claim, fin minus the stage's own final
/// value: **nothing has checked it yet**. It is sound only once the companion's own reduction proves
/// it (for the M Router: its weighted address claim, proved by `tree::verify_weighted`, R6), and
/// the stage's final identity is checked only through it.
#[must_use = "the companion's final claim must be proved (tree::verify_weighted for the M Router)"]
pub struct JointOut<R> {
    pub claims: Vec<Claim>,
    pub point: Vec<K>,
    pub cols: Vec<usize>,
    pub vals: Vec<K>,
    pub extra_vals: Vec<K>,
    pub kappas: Vec<(usize, Vec<K>)>,
    pub gamma: Vec<K>,
    /// Prover: the companion's result; verifier: the companion's final claim, fin − the stage's.
    pub companion: R,
}

impl<R> JointOut<R> {
    /// The κ of width 2^lw.
    pub fn kappa(&self, lw: usize) -> &[K] {
        &self.kappas.iter().find(|(w, _)| *w == lw).expect("kappa width").1
    }
}

/// [`prove_broadcast`] (compress off) with a companion sumcheck over the same n variables in
/// lockstep (R3). One γ site draws the stage's coefficients, then `extra_gamma` for the companion;
/// `companion(γ)` builds the companion, whose n rounds (degree ≤ 3) the stage drives ([`Companion`]); every round
/// message is the sum of both. At the end point the prover sends the stage's source values, then
/// the `extra` columns (the companion's sources the stage does not send, whole blocks ascending),
/// then the κ sites of [`kappa_grinds`] follow.
///
/// Errors: the stage's own error first, then the companion's (for example a witness check that
/// fails before its first round); a companion that panics while it is built or binds a challenge is reported as such.
///
/// Threads: the companion's work (its building, then each round's binding) runs as jobs of the companion pool
/// ([`crate::runtime::workers::companion`]), spawned from an in-place scope on the calling thread, each beside the
/// stage's next round; the stage waits for a job's result before it sends that round's message. A job waits on
/// nothing outside rayon, so the pool's workers never block and a queued job always runs, whatever the other pools
/// and other proofs in the process do: the stage's wait ends ([`crate::runtime::workers`] has the argument). Without
/// the pool (its threads refused), or on one of its workers, the companion's work runs on the calling thread between
/// the stage's rounds: the same messages, no thread, no wait.
#[allow(clippy::too_many_arguments)]
pub fn prove_broadcast_joint<P, C, F>(tr: &mut P, c: &Circuit, map: &ColumnMap, planes: &Planes, segs: &[Segment], claims: &[Claim], extra: &[usize], extra_gamma: usize, companion: F) -> Result<JointOut<C::Out>>
where
    P: ProverTr,
    C: Companion,
    F: FnOnce(&[K]) -> Result<C> + Send,
{
    assert!(C::GRIND <= G_ROUND, "joint stage: the companion grinds {} bits, more than the stage's {G_ROUND}", C::GRIND);
    let _sp = crate::runtime::measure::span("dl.broadcast");
    let blocks = broadcast_blocks(c, segs);
    tr.grind(0);
    let all = tr.challenges(claims.len() + extra_gamma);
    let (gamma, gamma_c) = all.split_at(claims.len());
    // The companion's jobs take the stage's padding-aware switch (tests set it per thread).
    let dense = crate::zkvm::witness::dense_passes();
    let pool = crate::runtime::workers::companion();
    #[cfg(test)]
    let pool = pool.filter(|_| !tests::INLINE.load(std::sync::atomic::Ordering::Relaxed));
    let (rr, comp) = joint_rounds(tr, pool, dense, || companion(gamma_c), |jt| broadcast_rounds(jt, planes, &blocks, claims, gamma));
    // The stage's error first (the companion's rounds then stopped with the stage's), then the companion's own.
    let rr = rr?;
    let result = comp?.finish();
    let _sp3 = crate::runtime::measure::span("dl.broadcast.send");
    let cols = source_columns(&blocks, c, map, false);
    // Both column sets at r in one walk over the planes.
    let mut both = crate::subprotocols::spartan::kernels::columns_at_many(planes, &[(&cols, &rr), (extra, &rr)]);
    let extra_vals = both.pop().expect("extra columns");
    let vals = both.pop().expect("source columns");
    tr.send(&vals);
    tr.send(&extra_vals);
    let kappas = draw_kappas(tr, kappa_grinds(map, &cols, false, extra));
    let claims = finish_claims(&kappas, map, &cols, &vals, &rr, false);
    Ok(JointOut { claims, point: rr, cols, vals, extra_vals, kappas, gamma: gamma_c.to_vec(), companion: result })
}

/// The joint rounds: `stage` runs its rounds on [`JointTr`] over `tr`, which drives the companion built by `build`, its
/// work as jobs of `pool`, or on this thread without one or on one of its workers (a job queued from there could wait
/// for this thread). Returns the stage's result and the companion (or its error).
fn joint_rounds<P: ProverTr + ?Sized, C: Companion, S>(
    tr: &mut P,
    pool: Option<&rayon::ThreadPool>,
    dense: bool,
    build: impl FnOnce() -> Result<C> + Send,
    stage: impl FnOnce(&mut dyn ProverTr) -> S,
) -> (S, Result<C>) {
    match pool.filter(|pool| pool.current_thread_index().is_none()) {
        Some(pool) => pool.in_place_scope(|s| rounds_in(tr, Some(s), dense, build, stage)),
        None => rounds_in(tr, None, dense, build, stage),
    }
}

/// [`joint_rounds`] with the companion's work as jobs of `jobs`, or on this thread.
fn rounds_in<'scope, P: ProverTr + ?Sized, C: Companion + 'scope, S>(
    tr: &mut P,
    jobs: Option<&rayon::Scope<'scope>>,
    dense: bool,
    build: impl FnOnce() -> Result<C> + Send + 'scope,
    stage: impl FnOnce(&mut dyn ProverTr) -> S,
) -> (S, Result<C>) {
    let mut jt = JointTr { tr, jobs, dense, side: Side::Stopped(Error::Witness(PANICKED)) };
    jt.run(build);
    let out = stage(&mut jt);
    (out, jt.side.finish())
}

/// Verify [`prove_broadcast_joint`]: `companion_claim(γ)` is the companion's claim; the joint
/// rounds check the sum, and the companion's final claim is fin minus the stage's final value
/// (`JointOut::companion`). That value is unchecked here: the caller must prove it (the M Router:
/// `tree::verify_weighted` on its weighted address claim), which is also the only check of the
/// stage's final identity (security delta, Lemma "DL-B with the M Router").
#[allow(clippy::too_many_arguments)]
pub fn verify_broadcast_joint<V: VerifierTr>(
    tr: &mut V,
    c: &Circuit,
    map: &ColumnMap,
    segs: &[Segment],
    claims: &[Claim],
    extra: &[usize],
    extra_gamma: usize,
    companion_claim: impl FnOnce(&[K]) -> Result<K>,
) -> Result<JointOut<K>> {
    let blocks = broadcast_blocks(c, segs);
    tr.check_grind(0)?;
    let all = tr.challenges(claims.len() + extra_gamma);
    let (gamma, gamma_c) = all.split_at(claims.len());
    let (groups, claim0) = merge(claims, &blocks, gamma)?;
    let n = groups[0].r.len();
    let claim_c = companion_claim(gamma_c)?;
    let (rr, fin) = verify_rounds(tr, claim0 + claim_c, n, 3, G_ROUND)?;
    let cols = source_columns(&blocks, c, map, false);
    let vals = tr.recv(cols.len())?;
    let extra_vals = tr.recv(extra.len())?;
    let e_c = fin + stage_final(&blocks, &groups, c, &cols, &vals, &rr);
    let kappas = read_kappas(tr, kappa_grinds(map, &cols, false, extra))?;
    let claims = finish_claims(&kappas, map, &cols, &vals, &rr, false);
    Ok(JointOut { claims, point: rr, cols, vals, extra_vals, kappas, gamma: gamma_c.to_vec(), companion: e_c })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    /// Tests: every joint stage runs its companion on its stage's thread, as without the companion pool (the same
    /// bytes). The switch is the process's: while a test sets it, the joint stages of tests running beside it take that
    /// path too. Their bytes are the same, so none fails; they only cover the jobs path less for that while.
    pub(crate) static INLINE: AtomicBool = AtomicBool::new(false);

    /// Runs `f` on a thread of its own and waits for it at most `bound`: a stall fails the test instead of hanging it,
    /// and a panic in `f` fails it as its own.
    fn bounded<R: Send + 'static>(bound: Duration, f: impl FnOnce() -> R + Send + 'static) -> R {
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)));
        });
        match finished.recv_timeout(bound).expect("the test ends within its bound") {
            Ok(out) => out,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }

    /// Records the messages; its challenges come from a fixed stream, whatever is sent.
    struct Recorder {
        sent: Vec<Vec<K>>,
        rng: TestRng,
    }

    impl Recorder {
        fn new(seed: u64) -> Self {
            Recorder { sent: Vec::new(), rng: TestRng(seed | 1) }
        }
    }

    impl ProverTr for Recorder {
        fn send(&mut self, v: &[K]) {
            self.sent.push(v.to_vec());
        }
        fn challenge(&mut self) -> K {
            self.rng.k()
        }
        fn grind(&mut self, _bits: u32) {}
    }

    /// A sum of 2^12 terms in parallel, on the calling thread's pool.
    fn par_sum(x: K) -> K {
        (0..1usize << 12).into_par_iter().map(|i| K::from_raw(i as u128 + 1) * x + x).reduce(zero, |a, b| a + b)
    }

    /// A companion of degree 2 whose message after each challenge depends on every challenge so far (a parallel sum
    /// on the pool its binding runs on); it panics binding round `panic_at`.
    struct Sum {
        acc: K,
        msg: Vec<K>,
        bound: Vec<K>,
        panic_at: Option<usize>,
    }

    impl Sum {
        fn new() -> Self {
            Sum { acc: K::from_raw(7), msg: vec![K::from_raw(1), K::from_raw(2)], bound: Vec::new(), panic_at: None }
        }
    }

    impl Companion for Sum {
        type Out = (Vec<K>, K);
        const GRIND: u32 = 0;
        fn message(&self) -> Vec<K> {
            self.msg.clone()
        }
        fn bind(&mut self, r: K) {
            assert!(self.panic_at != Some(self.bound.len()), "the test companion panics");
            self.bound.push(r);
            self.acc = par_sum(self.acc + r);
            self.msg = vec![self.acc, self.acc * r];
        }
        fn finish(self) -> (Vec<K>, K) {
            (self.bound, self.acc)
        }
    }

    /// A stage of `n` rounds of degree 3, each message from a parallel sum (joins on the calling thread's pool).
    fn stage(tr: &mut dyn ProverTr, n: usize) -> Vec<K> {
        let (mut x, mut point) = (K::from_raw(3), Vec::new());
        for _ in 0..n {
            let s = par_sum(x);
            tr.send(&[s, s + x, s * x]);
            tr.grind(0);
            let r = tr.challenge();
            x = x * r + s;
            point.push(r);
        }
        point
    }

    fn two_workers() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(2).build().expect("a pool")
    }

    /// Each joint message is the stage's plus the companion's, term by term, and the companion's work gives the same
    /// messages and result as jobs of a pool and on the stage's thread (without a pool, or on one of its workers).
    #[test]
    fn jobs_and_the_stages_thread_agree() {
        bounded(Duration::from_secs(120), jobs_and_the_stages_thread_agree_within);
    }

    fn jobs_and_the_stages_thread_agree_within() {
        let pool = two_workers();
        let run = |pool: Option<&rayon::ThreadPool>| {
            let mut tr = Recorder::new(0x5eed);
            let (point, comp) = joint_rounds(&mut tr, pool, false, || Ok(Sum::new()), |jt| stage(jt, 9));
            (tr.sent, point, comp.expect("the companion").finish())
        };
        let inline = run(None);
        assert!(run(Some(&pool)) == inline, "as jobs of a pool");
        assert!(pool.install(|| run(Some(&pool))) == inline, "on a worker of the pool");
        let mut alone = Recorder::new(0x5eed);
        assert!(stage(&mut alone, 9) == inline.1, "the stage's challenges");
        let mut sum = Sum::new();
        for (k, (joint, own)) in inline.0.iter().zip(&alone.sent).enumerate() {
            let mut expected = own.clone();
            expected.iter_mut().zip(sum.message()).for_each(|(a, b)| *a += b);
            assert!(*joint == expected, "round {k}: the stage's message plus the companion's");
            sum.bind(inline.1[k]);
        }
        assert!(sum.finish() == inline.2, "the companion's result");
    }

    /// A companion that fails while it is built, or panics binding a challenge, stops: the stage's rounds go on alone
    /// (its own messages from then on) and the companion's error comes back, on the stage's thread and as jobs.
    #[test]
    fn a_stopped_companion_leaves_the_stage_alone() {
        bounded(Duration::from_secs(120), a_stopped_companion_leaves_the_stage_alone_within);
    }

    fn a_stopped_companion_leaves_the_stage_alone_within() {
        let pool = two_workers();
        let mut alone = Recorder::new(0xa1);
        let point = stage(&mut alone, 6);
        for pool in [None, Some(&pool)] {
            let mut tr = Recorder::new(0xa1);
            let (p, comp) = joint_rounds(&mut tr, pool, false, || Err::<Sum, _>(Error::Witness("refused")), |jt| stage(jt, 6));
            assert!(matches!(comp, Err(Error::Witness("refused"))), "the build's error");
            assert!(tr.sent == alone.sent && p == point, "the stage alone");
            let mut tr = Recorder::new(0xa1);
            let panics = || Ok(Sum { panic_at: Some(3), ..Sum::new() });
            let (p, comp) = joint_rounds(&mut tr, pool, false, panics, |jt| stage(jt, 6));
            assert!(matches!(comp, Err(Error::Witness(PANICKED))), "the panic as an error");
            assert!((0..4).all(|k| tr.sent[k] != alone.sent[k]), "the companion's messages up to its panic");
            assert!(tr.sent[4..] == alone.sent[4..] && p == point, "alone after the panic");
        }
    }

    /// Joint stages of many threads at once on two shared pools of two workers, as several proofs' DL-B on the
    /// per-core pool with their companions on the companion pool: a stage's worker that waits in a join runs other
    /// stages on top of it (rayon takes injected jobs there), and every stage still ends, since a stage waits only for
    /// its companion's job, which needs nothing but the companion pool, whose workers never block.
    #[test]
    fn stacked_joint_stages_on_small_pools_end() {
        const THREADS: usize = 8;
        const RUNS: usize = 40;
        let stages: &'static rayon::ThreadPool = Box::leak(Box::new(two_workers()));
        let companions: &'static rayon::ThreadPool = Box::leak(Box::new(two_workers()));
        let (done, finished) = std::sync::mpsc::channel();
        for t in 0..THREADS {
            let done = done.clone();
            std::thread::spawn(move || {
                for run in 0..RUNS {
                    let mut tr = Recorder::new((t * RUNS + run) as u64);
                    let (_, comp) = stages.install(|| joint_rounds(&mut tr, Some(companions), false, || Ok(Sum::new()), |jt| stage(jt, 12)));
                    if done.send(comp.map(|c| c.finish().0.len())).is_err() {
                        return;
                    }
                }
            });
        }
        drop(done);
        for _ in 0..THREADS * RUNS {
            let rounds = finished.recv_timeout(Duration::from_secs(120)).expect("every joint stage ends");
            assert!(matches!(rounds, Ok(12)), "the companion bound every round");
        }
    }

    /// A frontend proof with an M table has the same bytes with every companion on its stage's thread (the fallback
    /// without the companion pool) as with its work on the companion pool.
    #[cfg(feature = "pcs-whir")]
    #[test]
    fn a_proof_without_the_companion_pool_has_the_same_bytes() {
        use crate::zkvm::prover::testkit::census::{self, Plan};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ledger-pin/ledger-jolt-census.json");
        let data = crate::zkvm::prover::sites::CensusData::parse(&std::fs::read_to_string(path).expect("the pinned census")).expect("the census data");
        let case = data
            .cases
            .iter()
            .find(|c| (c.shape.as_str(), c.n, c.ops(), c.l, c.lp) == ("small", 17, crate::zkvm::rom::MOP_ALL, 11, 0))
            .expect("the census' small case at n = 17 with every M operation");
        let parts = census::parts::<crate::pcs::hash::DefaultHash>(&Plan::of(case)).expect("the case's parts");
        let digest = crate::zkvm::statement::statement_digest(&[0; 32], &[0; 32], &parts.statement);
        let prove = || {
            let mut p = crate::protocol::jt::prover(&digest);
            let (pool, lanes) = crate::zkvm::prover::frontend::prove_before_mosaic(&mut p, &parts.public(), &parts.witness()).expect("the frontend proves");
            (p.narg().to_vec(), lanes, pool)
        };
        assert!(crate::runtime::workers::companion().is_some(), "the companion pool, for the jobs");
        let jobs = prove();
        INLINE.store(true, std::sync::atomic::Ordering::Relaxed);
        let inline = std::panic::catch_unwind(std::panic::AssertUnwindSafe(prove));
        INLINE.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(inline.expect("the frontend proves") == jobs, "the same NARG strings and pool");
    }
}
