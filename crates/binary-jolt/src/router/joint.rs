//! The raw RV64IMAC shared-cycle schedule. Each Router, and the bitwise layer, binds its local variables first.
//! Next, the three Routers and the bitwise layer then prove a random linear combination of their five cycle sums.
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
}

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
) -> Result<Outputs> {
    let n = log2_len(shift_rows.len());
    let next_check = next::prepare(tr, n, next_claims)?;
    let (shift_bit, shift_cycle) = check_point(rx, Segment::Rx, n)?;
    let (load_bit, load_cycle) = check_point(ly, Segment::Ly, n)?;
    let sh = shift::prove_prefix(tr, &shift_rows, shift_bit, shift_cycle, ShiftKinds::Rv64);
    let ld = load::prove_prefix(tr, &load_rows, load_bit, load_cycle);
    let (nu, inc, st) = store::prove_prefix(tr, &store_rows);
    let bw = crate::dl::bitwise_prefix(tr, circuit, planes, Segment::And, and)?;
    tr.grind(0);
    let weights = tr.challenges(5);

    // The existing cycle kernels each receive the shared challenge and keep their own running
    // claim. Scoped threads wait on the channels outside Rayon, leaving its workers available
    // to run the kernels even when using a one-worker pool.
    let (point, next_vals, shift_vals, load_vals, store_vals, bw_vals) = std::thread::scope(|scope| {
        let (sh_pipe, sh_worker) = spawn(scope, |tr| {
            shift::prove_cycles(tr, &shift_rows, shift_cycle, &sh)
        });
        let (ld_pipe, ld_worker) = spawn(scope, |tr| {
            load::prove_cycles(tr, &load_rows, load_cycle, &ld)
        });
        let (st_pipe, st_worker) =
            spawn(scope, |tr| store::prove_cycles(tr, &store_rows, &nu, &st));
        let (bw_pipe, bw_worker) = spawn(scope, |tr| crate::dl::bitwise_cycles(tr, &bw));
        let (point, next_vals) = {
            let mut joint = JointRounds {
                tr,
                weights: &weights,
                peers: [sh_pipe, ld_pipe, st_pipe, bw_pipe],
            };
            next::prove_cycles(&mut joint, circuit, planes, &next_check)
        };
        let shift = join(sh_worker);
        let load = join(ld_worker);
        let store = join(st_worker);
        let bitwise = join(bw_worker);
        let (shift_point, shift_vals) = shift?;
        let (load_point, load_vals) = load?;
        let (store_point, store_vals) = store?;
        let (bw_point, bw_vals) = bitwise?;
        if shift_point != point || load_point != point || store_point != point || bw_point != point {
            return Err(Error::Witness(
                "shared cycle workers used different challenge points",
            ));
        }
        Ok((point, next_vals, shift_vals, load_vals, store_vals, bw_vals))
    })?;

    tr.send(&shift_vals);
    tr.send(&load_vals);
    tr.send(&store_vals);
    tr.send(&bw_vals);
    Ok(Outputs {
        bitwise: bw.out(&point, bw_vals),
        next: next::finish_prove(tr, &next_check, &point, &next_vals),
        shift: shift::out(cols, &sh.small, point.clone(), shift_vals),
        load: load::out(cols, &ld.small, point.clone(), load_vals),
        store: store::out(cols, &nu, &st.small, point, inc, store_vals),
    })
}

pub(crate) fn verify(
    tr: &mut impl VerifierTr,
    circuit: &Circuit,
    cols: &Columns,
    n: usize,
    next_claims: &[Claim],
    rx: &Claim,
    ly: &Claim,
    and: &Claim,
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

    tr.check_grind(0)?;
    let weights = tr.challenges(5);
    let claim = combine(
        &weights,
        &[next_check.claim(), shift_claim, load_claim, store_claim, bw.claim()],
    );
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
    if final_claim != combine(&weights, &terminal) {
        return Err(Error::Reject("shared cycle final identity"));
    }
    Ok(Outputs {
        bitwise: bw.out(&point, bw_vals),
        next: next::finish_verify(tr, &next_check, &point, &next_vals)?,
        shift: shift::out(cols, &sh, point.clone(), shift_vals),
        load: load::out(cols, &ld, point.clone(), load_vals),
        store: store::out(cols, &nu, &st, point, inc, store_vals),
    })
}

fn combine(weights: &[K], values: &[K]) -> K {
    assert_eq!(weights.len(), values.len());
    weights
        .iter()
        .zip(values.iter().copied())
        .fold(zero(), |sum, (&weight, value)| sum + weight * value)
}

struct RoundPipe {
    messages: Receiver<Vec<K>>,
    challenges: Sender<K>,
}

struct RoundWorker {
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

fn spawn<'scope, R: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    run: impl FnOnce(&mut RoundWorker) -> Result<R> + Send + 'scope,
) -> (RoundPipe, ScopedJoinHandle<'scope, Result<R>>) {
    let (send_message, messages) = channel();
    let (challenges, receive_challenge) = channel();
    let dense = crate::witness::dense_passes();
    let handle = scope.spawn(move || {
        let mut worker = RoundWorker {
            messages: send_message,
            challenges: receive_challenge,
        };
        crate::witness::inherit_dense_passes(dense, || run(&mut worker))
    });
    (
        RoundPipe {
            messages,
            challenges,
        },
        handle,
    )
}

fn join<R>(worker: ScopedJoinHandle<'_, Result<R>>) -> Result<R> {
    worker
        .join()
        .map_err(|_| Error::Witness("shared cycle worker panicked"))?
}

/// All these messages contain only c0, c2, ..., cd. Compression is linear in the round
/// polynomial and running claim, so the weighted sum can be taken directly on the messages.
struct JointRounds<'a, P> {
    tr: &'a mut P,
    weights: &'a [K],
    peers: [RoundPipe; 4],
}

impl<P: ProverTr> ProverTr for JointRounds<'_, P> {
    fn send(&mut self, message: &[K]) {
        let mut combined = [zero(); DEGREE];
        for (slot, &coefficient) in combined.iter_mut().zip(message) {
            *slot = self.weights[0] * coefficient;
        }
        for (peer, &weight) in self.peers.iter().zip(&self.weights[1..]) {
            // A failed kernel closes its channel. The scope joins it and returns its error.
            if let Ok(message) = peer.messages.recv() {
                assert!(message.len() <= DEGREE, "shared cycle member above degree {DEGREE}");
                for (slot, coefficient) in combined.iter_mut().zip(message) {
                    *slot += weight * coefficient;
                }
            }
        }
        self.tr.send(&combined);
    }

    fn challenge(&mut self) -> K {
        let r = self.tr.challenge();
        for peer in &self.peers {
            let _ = peer.challenges.send(r);
        }
        r
    }

    fn grind(&mut self, bits: u32) {
        debug_assert!(bits <= grind_bits(DEGREE as u64));
        self.tr.grind(grind_bits(DEGREE as u64));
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
