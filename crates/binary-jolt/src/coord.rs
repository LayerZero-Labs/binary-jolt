//! Batch coordination of unchanged provers (README 5.9.1 paragraphs 6 and 7). Each member prover runs on a worker
//! thread whose transcript is a channel: its sends, grinds and draws become events, and its draws wait for the
//! coordinator's answer. The coordinator owns the real transcript: it adds the members' compressed round messages
//! (linear in the round polynomial and the running claim, README 5.0), zero-extends a member over a window of padding
//! variables, tracks each member's running claim, forwards the members' other sends and hands each its challenges.

use crate::protocol::*;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::{Scope, ScopedJoinHandle};

pub(crate) enum Event {
    Send(Vec<K>),
    Grind(u32),
    Draw(usize),
}

/// A member's transcript: every call becomes an event; draws wait for the coordinator's answer.
pub(crate) struct Worker {
    events: Sender<Event>,
    answers: Receiver<Vec<K>>,
}

impl ProverTr for Worker {
    fn send(&mut self, v: &[K]) {
        let _ = self.events.send(Event::Send(v.to_vec()));
    }

    fn challenge(&mut self) -> K {
        self.challenges(1)[0]
    }

    fn challenges(&mut self, n: usize) -> Vec<K> {
        let _ = self.events.send(Event::Draw(n));
        // A failed coordinator drops the pipe; the worker then finishes on zeros and its result is discarded.
        self.answers.recv().unwrap_or_else(|_| vec![zero(); n])
    }

    fn grind(&mut self, bits: u32) {
        let _ = self.events.send(Event::Grind(bits));
    }
}

/// The coordinator's end of a member's transcript.
pub(crate) struct Pipe {
    events: Receiver<Event>,
    answers: Sender<Vec<K>>,
}

pub(crate) const OFF_SCRIPT: Error = Error::Witness("batch: a member left the schedule");

impl Pipe {
    /// The member's next send.
    pub(crate) fn sent(&self) -> Result<Vec<K>> {
        match self.events.recv() {
            Ok(Event::Send(v)) => Ok(v),
            _ => Err(OFF_SCRIPT),
        }
    }

    /// A grind then a draw of `len` elements; returns the member's grinding bits.
    pub(crate) fn draw(&self, len: usize) -> Result<u32> {
        let bits = match self.events.recv() {
            Ok(Event::Grind(b)) => b,
            _ => return Err(OFF_SCRIPT),
        };
        match self.events.recv() {
            Ok(Event::Draw(m)) if m == len => Ok(bits),
            _ => Err(OFF_SCRIPT),
        }
    }

    pub(crate) fn answer(&self, v: Vec<K>) {
        let _ = self.answers.send(v);
    }
}

/// The size of a member's own rayon pool: the largest member of a batch gets the machine's worker count, every other
/// member half of it (at least two).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pool {
    Companion,
    Member,
}

/// Run `run` on a thread of its own (the prover's worker stack) whose body runs on a rayon pool built for this member
/// alone (64 MiB stacks; dropped when the body returns). A member blocks between rounds on its channel, and a worker
/// waiting in a rayon join may take any job of its pool: on a pool shared with another member, or with a batch of
/// another prover in the same process (parallel tests), it could take that member's whole body and block on its
/// channel beneath its own frames. A pool per member and batch has no other blocking job, so no wait cycle forms
/// (`workers` module rule). Building it costs a few thread spawns per member and batch. The worker takes the caller's
/// dense-pass switch (and, in tests, the definition layers' overrides).
pub(crate) fn spawn<'scope, R: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>, pool: Pool, run: impl FnOnce(&mut Worker) -> Result<R> + Send + 'scope,
) -> (Pipe, ScopedJoinHandle<'scope, Result<R>>) {
    let (events, er) = channel();
    let (answers, ar) = channel();
    let dense = crate::witness::dense_passes();
    let all = std::thread::available_parallelism().map_or(4, |n| n.get());
    let (threads, name) = match pool {
        Pool::Companion => (all, "binary-jolt-batch-big"),
        Pool::Member => ((all / 2).max(2), "binary-jolt-batch-member"),
    };
    #[cfg(test)]
    let overrides = (crate::dl::GRID_OVERRIDE.with(|c| c.get()), crate::dl::DEPTH_OVERRIDE.with(|c| c.get()));
    let handle = std::thread::Builder::new()
        .name(name.into())
        .stack_size(crate::workers::WORKER_STACK_BYTES)
        .spawn_scoped(scope, move || {
            let mut w = Worker { events, answers: ar };
            let body = move || {
                #[cfg(test)]
                {
                    crate::dl::GRID_OVERRIDE.with(|c| c.set(overrides.0));
                    crate::dl::DEPTH_OVERRIDE.with(|c| c.set(overrides.1));
                }
                crate::witness::inherit_dense_passes(dense, || run(&mut w))
            };
            let own = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(crate::workers::WORKER_STACK_BYTES)
                .thread_name(move |i| format!("{name}-{i}"))
                .build()
                .map_err(|_| Error::Witness("a batch member pool"))?;
            own.install(body)
        })
        .expect("a batch member thread");
    (Pipe { events: er, answers }, handle)
}

/// Join a worker; a panic becomes an error.
pub(crate) fn join<R>(h: ScopedJoinHandle<'_, Result<R>>) -> Result<R> {
    h.join().map_err(|_| Error::Witness("batch worker panicked"))?
}

#[cfg(test)]
thread_local! {
    /// Test forgery: the member's padding factor omitted from its padding-round messages, or from its messages after
    /// the padding window.
    pub(crate) static PAD_FORGE: std::cell::Cell<PadForge> = const { std::cell::Cell::new(PadForge::Off) };
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PadForge {
    Off,
    InWindow,
    AfterWindow,
}

/// One member of a batched phase: its own rounds, the position of its padding window among the batch's rounds (it
/// has `rounds` of its own, then the batch has `total` = max rounds; its padding variables are batch rounds
/// `pad_at .. pad_at + total − rounds`), its coefficient and its running claim.
pub(crate) struct Member<'a> {
    pub pipe: &'a Pipe,
    pub rounds: usize,
    pub pad_at: usize,
    pub weight: K,
    pub claim: K,
}

/// A member's outcome of a phase: its running claim at the end (its own, unscaled) and its padding factor
/// P = Π(1 + r_j) over its padding challenges.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct Ended {
    pub claim: K,
    pub scale: K,
}

/// One batched sumcheck phase. A member over fewer variables is zero-extended: Π_{j∈pad}(1 + y_j)·g, whose sum is g's;
/// during its padding rounds its round polynomial is P·c·(1 + X) (compressed: c0 = P·c, c1 omitted, nothing above), and
/// every later message is scaled by P. No member's message is ever divided by P. Every member's message must have
/// `degree` entries (c0, c2, ..., cd); each member grinds and draws once per own round, answered with the batch's
/// challenge. Returns the point and each member's outcome.
pub(crate) fn phase<P: ProverTr + ?Sized>(tr: &mut P, members: &mut [Member], degree: usize, grind: u32) -> Result<(Vec<K>, Vec<Ended>)> {
    let total = members.iter().map(|m| m.rounds).max().unwrap_or(0);
    if members.iter().any(|m| m.pad_at + total - m.rounds > total) {
        return Err(OFF_SCRIPT);
    }
    let mut scale = vec![one(); members.len()];
    let mut point = Vec::with_capacity(total);
    for j in 0..total {
        let mut combined = vec![zero(); degree];
        let mut msgs: Vec<Option<Vec<K>>> = vec![None; members.len()];
        for (i, m) in members.iter().enumerate() {
            if (m.pad_at..m.pad_at + total - m.rounds).contains(&j) {
                #[cfg(test)]
                if PAD_FORGE.with(|c| c.get()) == PadForge::InWindow {
                    // A cheating coordinator: the padding message without the padding factor.
                    combined[0] += m.weight * m.claim;
                    continue;
                }
                combined[0] += m.weight * scale[i] * m.claim;
                continue;
            }
            let msg = m.pipe.sent()?;
            if msg.len() != degree {
                return Err(OFF_SCRIPT);
            }
            m.pipe.draw(1)?;
            #[allow(unused_mut)]
            let mut w = m.weight * scale[i];
            #[cfg(test)]
            if PAD_FORGE.with(|c| c.get()) == PadForge::AfterWindow {
                w = m.weight;
            }
            for (c, &x) in combined.iter_mut().zip(&msg) {
                *c += w * x;
            }
            msgs[i] = Some(msg);
        }
        tr.send(&combined);
        tr.grind(grind);
        let r = tr.challenge();
        for (i, m) in members.iter_mut().enumerate() {
            match &msgs[i] {
                Some(msg) => {
                    m.claim = compressed_eval(msg[0], &msg[1..], m.claim, r);
                    m.pipe.answer(vec![r]);
                }
                None => scale[i] *= one() + r,
            }
        }
        point.push(r);
    }
    Ok((point, members.iter().zip(scale).map(|(m, scale)| Ended { claim: m.claim, scale }).collect()))
}

/// The padding factor Π_{j∈window}(1 + r_j) and a member's own point (r without its window).
pub(crate) fn member_point(r: &[K], pad_at: usize, vars: usize) -> (K, Vec<K>) {
    let k = r.len() - vars;
    let p = r[pad_at..pad_at + k].iter().fold(one(), |a, &x| a * (one() + x));
    let mut own = r[..pad_at].to_vec();
    own.extend_from_slice(&r[pad_at + k..]);
    (p, own)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A member's rayon work runs on its own pool (never rayon's global pool or another member's).
    #[test]
    fn members_run_on_their_pools() {
        use rayon::prelude::*;
        for (pool, prefix) in [(Pool::Companion, "binary-jolt-batch-big-"), (Pool::Member, "binary-jolt-batch-member-")] {
            let names = std::thread::scope(|scope| {
                let (_pipe, h) = spawn(scope, pool, |_w| Ok((0..256).into_par_iter().map(|_| std::thread::current().name().unwrap_or_default().to_string()).collect::<Vec<_>>()));
                join(h).unwrap()
            });
            assert!(names.iter().all(|n| n.starts_with(prefix)), "{pool:?}: {names:?}");
        }
    }

    /// A member that leaves the schedule (sends where a draw is due) is an error of the coordinator, not a hang, and a
    /// worker blocked on a draw is released when the pipe drops.
    #[test]
    fn an_off_script_member_is_an_error() {
        let r = std::thread::scope(|scope| {
            let (pipe, h) = spawn(scope, Pool::Member, |w| {
                w.send(&[one()]);
                let _ = w.challenges(2);
                Ok(())
            });
            let got = pipe.draw(2);
            drop(pipe);
            (got, join(h))
        });
        assert_eq!(r.0, Err(OFF_SCRIPT));
        assert!(r.1.is_ok());
    }
}
