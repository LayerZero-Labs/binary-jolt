//! The raw RV64IMAC shared-cycle schedule. Each Router, and the bitwise layer, binds its local variables first.
//! Next, the three Routers, the bitwise layer and (with M operations) DL-M1 then prove a random linear combination of
//! their cycle sums. DL-M1 sums over the M table's ℓ < n row variables: it is zero-extended to n variables,
//! Π_{j<n-ℓ}(1 + y_j)·g(x), with the padding variables bound first (README 5.9.1).
use super::*;
use crate::next::{self, NextOut};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::{Scope, ScopedJoinHandle};

const DEGREE: usize = STORE_CYCLE_LOSS as usize;

pub(crate) struct Outputs {
    pub next: NextOut,
    pub shift: ShiftOut,
    pub load: LoadOut,
    pub store: StoreOut,
    /// The bitwise layer's claims on xa and b (README 5.10.3).
    pub bitwise: crate::dl::StageOut,
    /// DL-M1's output claims (with M operations).
    pub dl_m1: Option<crate::dl::StageOut>,
}

/// DL-M1's inputs for the shared stage: the M circuit, its column map, the M table's planes, its segments and claims.
pub(crate) struct MLayer<'a> {
    pub circuit: &'a Circuit,
    pub map: &'a crate::columns::ColumnMap,
    pub planes: &'a Planes,
    pub segs: &'a [Segment],
    pub claims: Vec<Claim>,
}

/// Π_{j<k}(1 + r_j): the zero-extension factor of a member padded by k variables at the point r.
pub(crate) fn pad_factor(r: &[K], k: usize) -> K {
    r[..k].iter().fold(one(), |a, &x| a * (one() + x))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove(
    tr: &mut impl ProverTr,
    circuit: &Circuit,
    planes: &Planes,
    cols: &Columns,
    (shift_rows, load_rows, store_rows): (
        impl Rows<ShiftRow>,
        impl Rows<LoadRow>,
        impl Rows<StoreRow>,
    ),
    next_claims: &[Claim],
    rx: &Claim,
    ly: &Claim,
    and: &Claim,
    m1: Option<MLayer>,
) -> Result<Outputs> {
    let n = log2_len(shift_rows.len());
    let next_check = next::prepare(tr, n, next_claims)?;
    let (shift_bit, shift_cycle) = check_point(rx, Segment::Rx, n)?;
    let (load_bit, load_cycle) = check_point(ly, Segment::Ly, n)?;
    let sh = shift::prove_prefix(tr, &shift_rows, shift_bit, shift_cycle, ShiftKinds::Rv64);
    let ld = load::prove_prefix(tr, &load_rows, load_bit, load_cycle);
    let (nu, inc, st) = store::prove_prefix(tr, &store_rows);
    let bw = crate::dl::bitwise_prefix(tr, circuit, planes, Segment::And, and)?;
    let m1 = m1.map(|m| crate::dl::broadcast_prefix(tr, m.circuit, m.map, m.planes, m.segs, &m.claims, true, G_M1_GAMMA)).transpose()?;
    if m1.as_ref().is_some_and(|m| m.vars() > n) {
        return Err(Error::Witness("DL-M1 has more variables than the cycles"));
    }
    tr.grind(0);
    let weights = tr.challenges(5 + m1.is_some() as usize);

    // The existing cycle kernels each receive the shared challenge and keep their own running
    // claim. Scoped threads wait on the channels outside Rayon, leaving its workers available
    // to run the kernels even when using a one-worker pool.
    let (point, next_vals, shift_vals, load_vals, store_vals, bw_vals, m1_point) = std::thread::scope(|scope| {
        let (sh_pipe, sh_worker) = spawn(scope, |tr| {
            shift::prove_cycles(tr, &shift_rows, shift_cycle, &sh)
        });
        let (ld_pipe, ld_worker) = spawn(scope, |tr| {
            load::prove_cycles(tr, &load_rows, load_cycle, &ld)
        });
        let (st_pipe, st_worker) =
            spawn(scope, |tr| store::prove_cycles(tr, &store_rows, &nu, &st));
        let (bw_pipe, bw_worker) = spawn(scope, |tr| crate::dl::bitwise_cycles(tr, &bw));
        let mut peers: Vec<Peer> = [sh_pipe, ld_pipe, st_pipe, bw_pipe].into_iter().map(Peer::full).collect();
        let m1_worker = m1.as_ref().map(|run| {
            let (pipe, worker) = spawn(scope, move |tr| crate::dl::broadcast_cycles(tr, run));
            peers.push(Peer { pipe, offset: n - run.vars(), claim: run.claim(), scale: one() });
            worker
        });
        let (point, next_vals) = {
            let mut joint = JointRounds::new(tr, &weights, peers, DEGREE, n, grind_bits(DEGREE as u64));
            next::prove_cycles(&mut joint, circuit, planes, &next_check)
        };
        let shift = join(sh_worker);
        let load = join(ld_worker);
        let store = join(st_worker);
        let bitwise = join(bw_worker);
        let m1_point = m1_worker.map(join).transpose()?;
        let (shift_point, shift_vals) = shift?;
        let (load_point, load_vals) = load?;
        let (store_point, store_vals) = store?;
        let (bw_point, bw_vals) = bitwise?;
        let m1_ok = m1_point.as_ref().is_none_or(|p| p[..] == point[n - p.len()..]);
        if shift_point != point || load_point != point || store_point != point || bw_point != point || !m1_ok {
            return Err(Error::Witness(
                "shared cycle workers used different challenge points",
            ));
        }
        Ok((point, next_vals, shift_vals, load_vals, store_vals, bw_vals, m1_point))
    })?;

    tr.send(&shift_vals);
    tr.send(&load_vals);
    tr.send(&store_vals);
    tr.send(&bw_vals);
    // DL-M1's source values at its end point (the last ℓ shared challenges).
    let m1_vals = m1.as_ref().zip(m1_point.as_ref()).map(|(run, rr)| run.values(rr));
    if let Some(v) = &m1_vals {
        tr.send(v);
    }
    let next = next::finish_prove(tr, &next_check, &point, &next_vals, boundary_gate(m1.is_some()));
    // DL-M1's κ draws after every terminal value and Next's boundary points.
    let dl_m1 = m1.as_ref().zip(m1_point.as_ref()).zip(m1_vals.as_ref()).map(|((run, rr), v)| run.finish(tr, rr, v));
    Ok(Outputs {
        bitwise: bw.out(&point, bw_vals),
        dl_m1,
        next,
        shift: shift::out(cols, &sh.small, point.clone(), shift_vals),
        load: load::out(cols, &ld.small, point.clone(), load_vals),
        store: store::out(cols, &nu, &st.small, point, inc, store_vals),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify(
    tr: &mut impl VerifierTr,
    circuit: &Circuit,
    cols: &Columns,
    n: usize,
    next_claims: &[Claim],
    rx: &Claim,
    ly: &Claim,
    and: &Claim,
    m1: Option<(&Circuit, &crate::columns::ColumnMap, &[Segment], &[Claim])>,
) -> Result<Outputs> {
    let next_check = next::verify_prepare(tr, n, next_claims)?;
    let (shift_bit, shift_cycle) = check_point(rx, Segment::Rx, n)?;
    let (load_bit, load_cycle) = check_point(ly, Segment::Ly, n)?;
    let grind = grind_bits(SMALL_ROUND_LOSS);
    let (sh, shift_claim) = verify_rounds(tr, rx.value, shift::SMALL_VARS, 2, grind)?;
    let (ld, load_claim) = verify_rounds(tr, ly.value, load::SMALL_VARS, 2, grind)?;
    tr.check_grind(grind_bits(n as u64 + 6))?;
    let nu = tr.challenges(n + 6);
    let (nu_t, nu_o) = nu.split_at(n);
    let inc = tr.recv(1)?[0];
    let (st, store_claim) = verify_rounds(tr, inc, store::SMALL_VARS, 2, grind)?;
    let bw = crate::dl::verify_bitwise_prefix(tr, circuit, Segment::And, and)?;
    let m1 = m1.map(|(c, map, segs, claims)| crate::dl::verify_broadcast_prefix(tr, c, map, segs, claims, true, G_M1_GAMMA)).transpose()?;
    if m1.as_ref().is_some_and(|m| m.vars() > n) {
        return Err(Error::Reject("DL-M1 has more variables than the cycles"));
    }

    tr.check_grind(0)?;
    let weights = tr.challenges(5 + m1.is_some() as usize);
    let mut starts = vec![next_check.claim(), shift_claim, load_claim, store_claim, bw.claim()];
    starts.extend(m1.as_ref().map(|m| m.claim()));
    let claim = combine(&weights, &starts);
    let (point, final_claim) = verify_rounds(tr, claim, n, DEGREE, grind_bits(DEGREE as u64))?;
    let shift_vals: [K; 3] = tr
        .recv(3)?
        .try_into()
        .map_err(|_| Error::Reject("shared shift terminal length"))?;
    let load_vals: [K; 3] = tr
        .recv(3)?
        .try_into()
        .map_err(|_| Error::Reject("shared load terminal length"))?;
    let store_vals: [K; 5] = tr
        .recv(5)?
        .try_into()
        .map_err(|_| Error::Reject("shared store terminal length"))?;
    let bw_vals: [K; 2] = tr
        .recv(2)?
        .try_into()
        .map_err(|_| Error::Reject("shared bitwise terminal length"))?;
    let m1_vals = m1.as_ref().map(|m| tr.recv(m.values_len())).transpose()?;
    let next_vals = tr.recv(3)?;
    let terminal = [
        next_check.terminal(&point, &next_vals),
        shift::terminal(
            ShiftKinds::Rv64,
            shift_bit,
            shift_cycle,
            &sh,
            &point,
            &shift_vals,
        ),
        load::terminal(load_bit, load_cycle, &ld, &point, &load_vals),
        store::terminal(nu_o, nu_t, &st, &point, &store_vals),
        bw.terminal(&point, &bw_vals),
    ];
    let mut terminal = terminal.to_vec();
    if let (Some(m), Some(v)) = (&m1, &m1_vals) {
        // Zero-extended: the factor of the n - ℓ padding variables (bound first) times DL-M1's own final value.
        let k = n - m.vars();
        terminal.push(pad_factor(&point, k) * m.terminal(&point[k..], v));
    }
    if final_claim != combine(&weights, &terminal) {
        return Err(Error::Reject("shared cycle final identity"));
    }
    let next = next::finish_verify(tr, &next_check, &point, &next_vals, boundary_gate(m1.is_some()))?;
    let dl_m1 = match (&m1, &m1_vals) {
        (Some(m), Some(v)) => Some(m.finish(tr, &point[n - m.vars()..], v)?),
        _ => None,
    };
    Ok(Outputs {
        bitwise: bw.out(&point, bw_vals),
        dl_m1,
        next,
        shift: shift::out(cols, &sh, point.clone(), shift_vals),
        load: load::out(cols, &ld, point.clone(), load_vals),
        store: store::out(cols, &nu, &st, point, inc, store_vals),
    })
}

/// Grinding of DL-M1's γ (README 5.9.1, fiat-shamir.md "Shared-cycle schedule"): nothing is absorbed between the
/// bitwise layer's last bit round, DL-M1's γ and the batching coefficients, so γ heads the squeeze run {γ,
/// coefficients} of loss 2 (1 bit); the bit round's own run keeps its loss 3 under its 2 bits.
const G_M1_GAMMA: u32 = 1;

/// Grinding of Next's boundary points (README 5.9.1): with M operations DL-M1's κ_6 (3 bits) follows them; without,
/// RAM Twist's γ follows with no absorption between, so the boundary points head the run {points, γ} of loss 4 + 1.
fn boundary_gate(m1: bool) -> u32 {
    if m1 {
        next::G_BOUNDARY
    } else {
        grind_bits(5)
    }
}

fn combine(weights: &[K], values: &[K]) -> K {
    assert_eq!(weights.len(), values.len());
    weights
        .iter()
        .zip(values.iter().copied())
        .fold(zero(), |sum, (&weight, value)| sum + weight * value)
}

pub(crate) struct RoundPipe {
    messages: Receiver<Vec<K>>,
    challenges: Sender<K>,
}

pub(crate) struct RoundWorker {
    messages: Sender<Vec<K>>,
    challenges: Receiver<K>,
}

impl ProverTr for RoundWorker {
    fn send(&mut self, message: &[K]) {
        let _ = self.messages.send(message.to_vec());
    }

    fn challenge(&mut self) -> K {
        self.challenges.recv().unwrap_or_else(|_| zero())
    }

    fn grind(&mut self, bits: u32) {
        debug_assert!(bits <= grind_bits(DEGREE as u64));
    }
}

pub(crate) fn spawn<'scope, R: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    run: impl FnOnce(&mut RoundWorker) -> Result<R> + Send + 'scope,
) -> (RoundPipe, ScopedJoinHandle<'scope, Result<R>>) {
    let (send_message, messages) = channel();
    let (challenges, receive_challenge) = channel();
    let dense = crate::witness::dense_passes();
    #[cfg(test)]
    let overrides = (crate::dl::GRID_OVERRIDE.with(|c| c.get()), crate::dl::DEPTH_OVERRIDE.with(|c| c.get()));
    // A thread of its own (64 MiB stack) that runs the member's body on a rayon pool built for this member alone: its
    // rayon work stays off rayon's global pool, and its waits on the channels block no worker any other job needs. A
    // shared pool is not enough: a worker waiting in a join may steal any job queued to its pool, and that could be
    // another member's blocking body (also of another proof running in the same process).
    let handle = std::thread::Builder::new()
        .name("binary-jolt-batch-member".into())
        .stack_size(crate::workers::WORKER_STACK_BYTES)
        .spawn_scoped(scope, move || {
            let mut worker = RoundWorker {
                messages: send_message,
                challenges: receive_challenge,
            };
            let threads = (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).max(2);
            let own = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(crate::workers::WORKER_STACK_BYTES)
                .thread_name(|i| format!("binary-jolt-member-{i}"))
                .build()
                .map_err(|_| Error::Witness("a batch member pool"))?;
            own.install(move || {
                #[cfg(test)]
                {
                    crate::dl::GRID_OVERRIDE.with(|c| c.set(overrides.0));
                    crate::dl::DEPTH_OVERRIDE.with(|c| c.set(overrides.1));
                }
                crate::witness::inherit_dense_passes(dense, || run(&mut worker))
            })
        })
        .expect("a batch member thread");
    (
        RoundPipe {
            messages,
            challenges,
        },
        handle,
    )
}

pub(crate) fn join<R>(worker: ScopedJoinHandle<'_, Result<R>>) -> Result<R> {
    worker
        .join()
        .map_err(|_| Error::Witness("shared cycle worker panicked"))?
}

/// A member of the shared batch beyond the driver (Next): its message pipe, and its zero-extension (README 5.9.1):
/// a member over n - `offset` variables is Π_{j<offset}(1 + y_j)·g, so for the first `offset` rounds its round
/// polynomial is scale·claim·(1 + X) (compressed: c0 = scale·claim, nothing else) and every later message is scaled by
/// scale = Π_{j<offset}(1 + r_j).
pub(crate) struct Peer {
    pub pipe: RoundPipe,
    pub offset: usize,
    pub claim: K,
    pub scale: K,
}

impl Peer {
    pub(crate) fn full(pipe: RoundPipe) -> Self {
        Peer { pipe, offset: 0, claim: zero(), scale: one() }
    }
}

/// A batched sumcheck driven by one prover (the driver, weight `weights[0]`) on its own transcript calls, with the
/// peers' messages added (README 5.9.1). All these messages contain only c0, c2, ..., cd. Compression is linear in the
/// round polynomial and running claim, so the weighted sum can be taken directly on the messages. The first `total`
/// sends of the driver are its round messages (each followed by its grind and challenge); its other transcript calls,
/// before and after, pass through unchanged. Every round grinds at least `grind_floor` bits (the batch's degree).
pub(crate) struct JointRounds<'a, P: ?Sized> {
    tr: &'a mut P,
    weights: &'a [K],
    peers: Vec<Peer>,
    slots: usize,
    total: usize,
    grind_floor: u32,
    round: usize,
    pending: bool,
}

impl<'a, P: ProverTr + ?Sized> JointRounds<'a, P> {
    pub(crate) fn new(tr: &'a mut P, weights: &'a [K], peers: Vec<Peer>, slots: usize, total: usize, grind_floor: u32) -> Self {
        assert_eq!(weights.len(), peers.len() + 1, "one weight for the driver and one per peer");
        JointRounds { tr, weights, peers, slots, total, grind_floor, round: 0, pending: false }
    }
}

impl<P: ProverTr + ?Sized> ProverTr for JointRounds<'_, P> {
    fn send(&mut self, message: &[K]) {
        if self.round >= self.total {
            self.tr.send(message);
            return;
        }
        assert!(message.len() <= self.slots, "batch driver above the batch degree");
        let mut combined = vec![zero(); self.slots];
        for (slot, &coefficient) in combined.iter_mut().zip(message) {
            *slot = self.weights[0] * coefficient;
        }
        for (peer, &weight) in self.peers.iter().zip(&self.weights[1..]) {
            if self.round < peer.offset {
                combined[0] += weight * peer.scale * peer.claim;
                continue;
            }
            // A failed kernel closes its channel. The scope joins it and returns its error.
            if let Ok(message) = peer.pipe.messages.recv() {
                assert!(message.len() <= self.slots, "batch member above the batch degree");
                let w = weight * peer.scale;
                for (slot, coefficient) in combined.iter_mut().zip(message) {
                    *slot += w * coefficient;
                }
            }
        }
        self.tr.send(&combined);
        self.pending = true;
    }

    fn challenge(&mut self) -> K {
        let r = self.tr.challenge();
        if !std::mem::take(&mut self.pending) {
            return r;
        }
        for peer in &mut self.peers {
            if self.round < peer.offset {
                peer.scale *= one() + r;
            } else {
                let _ = peer.pipe.challenges.send(r);
            }
        }
        self.round += 1;
        r
    }

    fn challenges(&mut self, n: usize) -> Vec<K> {
        assert!(!self.pending, "a vector draw inside a batch round");
        self.tr.challenges(n)
    }

    fn grind(&mut self, bits: u32) {
        self.tr.grind(if self.pending { bits.max(self.grind_floor) } else { bits });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::jt;

    struct RecordSends {
        transcript: jt::P<jt::ProverState>,
        offsets: Vec<usize>,
    }

    impl ProverTr for RecordSends {
        fn send(&mut self, message: &[K]) {
            self.offsets.push(self.transcript.narg().len());
            self.transcript.send(message);
        }

        fn challenge(&mut self) -> K {
            self.transcript.challenge()
        }

        fn challenges(&mut self, n: usize) -> Vec<K> {
            self.transcript.challenges(n)
        }

        fn grind(&mut self, bits: u32) {
            self.transcript.grind(bits);
        }
    }

    /// A batch member's rayon work runs on its own member pool (64 MiB stacks), not on rayon's global
    /// pool, and its thread has the prover's worker stack.
    #[test]
    fn batch_members_run_on_the_member_pool() {
        use rayon::prelude::*;
        let names = std::thread::scope(|scope| {
            let (_pipe, worker) = spawn(scope, |_tr| Ok((0..256).into_par_iter().map(|_| std::thread::current().name().unwrap_or_default().to_string()).collect::<Vec<_>>()));
            join(worker).unwrap()
        });
        assert!(names.iter().all(|n| n.starts_with("binary-jolt-member")), "member work off the member pools: {names:?}");
    }

    #[test]
    fn shared_cycles_reject_a_forged_terminal_value() {
        let f = crate::testkit::fixture(10, 94);
        let mut spartan_tr = jt::prover(b"joint-cycle-inputs");
        let sp = crate::spartan::prove(&mut spartan_tr, &f.circuit, &f.planes, f.n).unwrap();
        let claim = |seg| {
            sp.claims
                .iter()
                .find(|c| c.poly == Poly::Virtual(seg))
                .unwrap()
        };
        let nexts =
            [Segment::NextPc, Segment::NextCause, Segment::NextHalt].map(|seg| claim(seg).clone());
        let cols = Columns::new(&f.circuit);
        let (sr, lr) = shift_load_rows(&cols, &f.rom, &f.columns, &f.planes);
        let st = store_rows_pooled(&cols, &f.rom, &f.columns, &f.planes);

        let mut tr = RecordSends {
            transcript: jt::prover(b"joint-cycle-test"),
            offsets: Vec::new(),
        };
        prove(
            &mut tr,
            &f.circuit,
            &f.planes,
            &cols,
            (sr, lr, st),
            &nexts,
            claim(Segment::Rx),
            claim(Segment::Ly),
            claim(Segment::And),
            None,
        )
        .unwrap();
        // 39 Router local rounds, inc, 6 bitwise bit rounds, n shared rounds, 5 terminal sends.
        assert_eq!(tr.offsets.len(), 39 + 1 + 6 + f.n + 5);

        let check = |bytes| {
            let mut v = jt::verifier(b"joint-cycle-test", bytes);
            verify(
                &mut v,
                &f.circuit,
                &cols,
                f.n,
                &nexts,
                claim(Segment::Rx),
                claim(Segment::Ly),
                claim(Segment::And),
                None,
            )?;
            v.finish()
        };
        check(tr.transcript.narg()).unwrap();
        let mut forged = tr.transcript.narg().to_vec();
        forged[*tr.offsets.last().unwrap()] ^= 1;
        assert_eq!(
            check(&forged),
            Err(Error::Reject("shared cycle final identity"))
        );
    }
}
