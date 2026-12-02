//! Shared sumcheck rounds for a broadcast layer and its companion.

use super::{broadcast_blocks, broadcast_rounds, draw_kappas, finish_claims, kappa_grinds, merge, read_kappas, source_columns, stage_final, G_ROUND};
use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::ColumnMap;
use crate::protocol::*;
use crate::zkvm::witness::Planes;

/// The companion's transcript: its round messages go to the stage, which adds them to its own
/// (one batched round polynomial), and the stage's challenges come back. Grinding is the stage's:
/// a companion round may not ask for more bits than the stage's rounds grind (`G_ROUND`).
///
/// If the stage has stopped (an error in its rounds), the channel is closed: messages are dropped
/// and every challenge is zero, so the companion runs to its end without panicking; the stage's
/// error is the one returned.
pub struct ChannelTr {
    tx: std::sync::mpsc::Sender<Vec<K>>,
    rx: std::sync::mpsc::Receiver<K>,
    closed: bool,
}

impl ProverTr for ChannelTr {
    fn send(&mut self, v: &[K]) {
        if !self.closed && self.tx.send(v.to_vec()).is_err() {
            self.closed = true;
        }
    }
    fn challenge(&mut self) -> K {
        if !self.closed {
            if let Ok(r) = self.rx.recv() {
                return r;
            }
            self.closed = true;
        }
        zero()
    }
    fn grind(&mut self, bits: u32) {
        assert!(bits <= G_ROUND, "joint stage: the companion grinds {bits} bits, more than the stage's {G_ROUND}");
    }
}

/// The stage's transcript while the companion runs: each round message (compressed: c0, c2, c3)
/// gets the companion's coefficients added term by term (c1 follows from the batched claim on
/// both sides), and every challenge is passed back. The joint window draws one challenge per
/// round, never a vector.
///
/// If the companion has stopped (it returned an error, for example on a witness check), its
/// channel is closed: the stage's messages go out alone and the stage runs to its end, and the
/// companion's error is the one returned (no proof is produced).
struct JointTr<'a, P: ?Sized> {
    tr: &'a mut P,
    rx: std::sync::mpsc::Receiver<Vec<K>>,
    tx: std::sync::mpsc::Sender<K>,
    gone: bool,
}

impl<P: ProverTr + ?Sized> ProverTr for JointTr<'_, P> {
    fn send(&mut self, v: &[K]) {
        let mut w = v.to_vec();
        if !self.gone {
            match self.rx.recv() {
                Ok(m) => {
                    assert!(m.len() <= v.len(), "companion degree above the stage's");
                    for (a, b) in w.iter_mut().zip(m) {
                        *a += b;
                    }
                }
                Err(_) => self.gone = true,
            }
        }
        self.tr.send(&w);
    }
    fn challenge(&mut self) -> K {
        let r = self.tr.challenge();
        if !self.gone && self.tx.send(r).is_err() {
            self.gone = true;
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
/// `companion(γ, tr)` runs its n rounds (degree ≤ 3) on `tr` in its own thread; every round
/// message is the sum of both. At the end point the prover sends the stage's source values, then
/// the `extra` columns (the companion's sources the stage does not send, whole blocks ascending),
/// then the κ sites of [`kappa_grinds`] follow.
///
/// Errors: the stage's own error first, then the companion's (for example a witness check that
/// fails before its first round); a companion panic is reported as such. Threads: the calling
/// thread blocks on the companion's channel and the companion on the stage's, so the companion runs
/// on the companion pool ([`crate::runtime::workers::companion`], from a scoped thread), never as a job of
/// the caller's pool, where a worker of the stage could take it and wait under it.
#[allow(clippy::too_many_arguments)]
pub fn prove_broadcast_joint<P, R, F>(tr: &mut P, c: &Circuit, map: &ColumnMap, planes: &Planes, segs: &[Segment], claims: &[Claim], extra: &[usize], extra_gamma: usize, companion: F) -> Result<JointOut<R>>
where
    P: ProverTr,
    R: Send,
    F: FnOnce(&[K], &mut ChannelTr) -> Result<R> + Send,
{
    let _sp = crate::runtime::measure::span("dl.broadcast");
    let blocks = broadcast_blocks(c, segs);
    tr.grind(0);
    let all = tr.challenges(claims.len() + extra_gamma);
    let (gamma, gamma_c) = all.split_at(claims.len());
    let (rr, result) = std::thread::scope(|s| -> Result<(Vec<K>, R)> {
        let (to_stage, from_comp) = std::sync::mpsc::channel();
        let (to_comp, from_stage) = std::sync::mpsc::channel();
        // The companion takes the stage's padding-aware switch (tests set it per thread).
        let dense = crate::zkvm::witness::dense_passes();
        let comp = s.spawn(move || crate::runtime::workers::install_companion(move || crate::zkvm::witness::inherit_dense_passes(dense, || companion(gamma_c, &mut ChannelTr { tx: to_stage, rx: from_stage, closed: false }))));
        let rr = {
            let mut jt = JointTr { tr: &mut *tr, rx: from_comp, tx: to_comp, gone: false };
            broadcast_rounds(&mut jt, planes, &blocks, claims, gamma)
        };
        let joined = comp.join();
        // The stage's error first (the companion then ran on a closed channel), then the
        // companion's own result.
        let rr = rr?;
        let result = joined.map_err(|_| Error::Witness("joint stage: companion panicked"))??;
        Ok((rr, result))
    })?;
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
