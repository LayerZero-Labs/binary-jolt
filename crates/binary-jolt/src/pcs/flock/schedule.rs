//! The transcript of one slot's opening, op by op: the protocol-to-code map of the backend.
//!
//! Flock's prover and verifier talk to a `Challenger` (observe, sample, grind). This module writes down, from a slot's
//! row alone, the exact sequence of calls Flock's mixed opening makes (`pcs.rs` `open_batch_mixed_ligerito_*` and
//! `verify_opening_batch_ligerito_mixed_with_grinding`, `ring_switch.rs` `verify_succinct_with_grinding`, and the
//! split-GF(2^256) Ligerito prover and verifier of `ligerito/extension.rs`, with the fork's F2b order), and how each
//! call lands on binary-jolt's transcript:
//!
//! - [`Op::Public`]: a value both sides hold (a protocol label, the slot's commitment cap, an F1 answer), absorbed as
//!   a public message, never written;
//! - [`Op::Message`]: a prover message, absorbed and written to the NARG string (K values, or a recursive cap as a
//!   byte string);
//! - [`Op::Squeeze`]: K challenges (a GF(2^256) challenge is two), each tagged with the Fiat–Shamir site it belongs to
//!   ([`SiteKey`]), for the ledger;
//! - [`Op::Grind`]: a proof of work right before the squeeze it protects (nonce in the NARG string);
//! - [`Op::Unsent`]: a message Flock's prover produces and Flock's verifier reads but never checks (flock review m5): neither
//!   sent nor absorbed; the verifier hands Flock zeros in its place;
//! - [`Op::Derived`]: a value both sides compute from the transcript (the Ligerito target): neither sent nor absorbed.
//!
//! Both sides drive Flock through this list: the prover's challenger refuses any call that is not the next op, the
//! verifier replays the list on the transcript first and then runs Flock's verifier against the replay. Tests record
//! Flock's real calls and check them against the list for every profile.

use super::params::{ceil_log2, SlotRow};

pub const LABEL_OPEN_BATCH: &[u8] = b"flock-pcs-open-batch-v0";
pub const LABEL_RING_SWITCH: &[u8] = b"flock-ring-switch-v0";
pub const LABEL_PACKED_DIRECT: &[u8] = b"flock-pcs-packed-direct-v0";
pub const LABEL_LIGERITO: &[u8] = b"flock-ligerito-basis-f256-split-v0";

/// A value both sides hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Public {
    Label(&'static [u8]),
    /// The slot's commitment cap (Flock absorbs its L0 cap again when the Ligerito opening starts).
    InitialCap,
    /// The k-th F1 answer, sent with the commitment (Flock binds packed-direct claim values here).
    PackedValue(usize),
}

/// What a prover message is, for rebuilding Flock's proof object on the verifier's side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsgKind {
    /// The ring switch's 128 slice evaluations ŝ.
    ShatV,
    /// An out-of-domain answer.
    OodValue,
    /// Half of a GF(2^256) sumcheck message: (u0 or u2) as two K coordinates.
    SumcheckHalf,
    /// The cap of recursive level `level` (>= 1), as a byte string.
    Cap { level: usize },
    /// One K of the final block y_r (sent in clear).
    Yr,
}

/// A Fiat–Shamir site of the opening (or of the commitment: [`SiteKey::F1Binding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SiteKey {
    /// F1: the commitment's two out-of-domain points, one squeeze right after the cap.
    F1Binding,
    /// The ring switch's seven-coordinate point r″.
    RingSwitch,
    /// The coefficients batching the opening's claims (bit claim, then the F1 claims).
    Transport,
    /// L0's own out-of-domain point z₀ (Johnson profiles).
    L0Ood,
    /// The fold challenges of level `level`'s codeword (level 0: the initial rounds).
    Fold { level: usize },
    /// F2b: the out-of-domain points of the codeword committed at `level` (>= 1), one round.
    OodBinding { level: usize },
    /// The coefficient gluing one out-of-domain claim at `level`.
    OodGlue { level: usize },
    /// The query positions on level `level`'s codeword.
    Queries { level: usize },
    /// The point batching the queried consistency equations of `level`.
    Alpha { level: usize },
    /// The coefficient gluing level `level`'s consistency claim into level + 1.
    ConsistencyGlue { level: usize },
    /// The last level's consistency coefficient (y_r explicit).
    FinalGlue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Public(Public),
    /// `len` K values, or `len` bytes for a cap.
    Message { kind: MsgKind, len: usize },
    /// `n` K challenges. `joins` is set when the squeeze belongs to the round of the previous one (no absorb in
    /// between): F2b's second point.
    Squeeze { n: usize, site: SiteKey, joins: bool },
    Grind { bits: u32 },
    /// `len` K values Flock's prover observes and Flock's verifier observes but whose value no check reads: the round
    /// message after the final level's last fold (the final check uses the claim before it; flock review m5). Not sent, not
    /// absorbed, so the prover cannot put anything there; the verifier's replay supplies zeros.
    Unsent { len: usize },
    /// `len` K values Flock's prover and verifier each compute from the transcript and observe: the Ligerito target,
    /// the batched claim Σ γ_k·claim_k. Neither sent nor absorbed (the flock review Phase 2: 16 redundant bytes): absorbing a
    /// function of the transcript binds nothing, and the verifier uses its own value.
    Derived { len: usize },
}

/// The shape of one level of the ladder, as the verifier walks it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelShape {
    /// Rows (lanes) per Merkle leaf: 2^log_num_interleaved.
    pub lanes: usize,
    /// log2 of the codeword length (positions).
    pub log_block: usize,
    pub cap_depth: usize,
    pub queries: usize,
}

impl LevelShape {
    /// Siblings per capped path.
    pub fn path_len(&self) -> usize {
        self.log_block - self.cap_depth
    }
    /// Bytes of the level's opening hint: the opened rows, then the capped paths.
    pub fn hint_len(&self) -> usize {
        self.queries * (16 * self.lanes + 32 * self.path_len())
    }
}

/// Every level's shape (L0, then levels 1..R), as Flock's verifier walks the ladder: L0 has 2^initial_k lanes and
/// log_n − initial_k columns; level l >= 1 has 2^k lanes (k = recursive_ks[l − 1]) and split_dim − k columns, where
/// split_dim starts at log_n − initial_k + 1 and each level's folds leave split_dim − k + 1 for the next.
pub fn level_shapes(row: &SlotRow) -> Vec<LevelShape> {
    let cfg = &row.verifier;
    let log_n = row.log_n();
    let mut shapes = vec![LevelShape {
        lanes: 1usize << cfg.initial_k,
        log_block: log_n - cfg.initial_k + cfg.log_inv_rates[0],
        cap_depth: cfg.stratified[0].cap_depth(),
        queries: cfg.queries[0],
    }];
    let mut split_dim = log_n - cfg.initial_k + 1;
    for level in 1..=cfg.recursive_steps {
        let k = cfg.recursive_ks[level - 1];
        shapes.push(LevelShape {
            lanes: 1usize << k,
            log_block: split_dim - k + cfg.log_inv_rates[level],
            cap_depth: cfg.stratified[level].cap_depth(),
            queries: cfg.queries[level],
        });
        split_dim = split_dim - k + 1;
    }
    shapes
}

/// The ops of one slot's opening with `packed_direct` F1 claims (0 or 2).
pub fn opening(row: &SlotRow, packed_direct: usize) -> Vec<Op> {
    let cfg = &row.verifier;
    let shapes = level_shapes(row);
    let mut ops = Vec::new();
    let msg = |kind, len| Op::Message { kind, len };
    let sq = |n, site| Op::Squeeze { n, site, joins: false };
    let sumcheck = |ops: &mut Vec<Op>| {
        ops.push(Op::Message { kind: MsgKind::SumcheckHalf, len: 2 });
        ops.push(Op::Message { kind: MsgKind::SumcheckHalf, len: 2 });
    };

    // Transport (pcs.rs): the ring switch, the packed-direct values, the batching coefficients.
    ops.push(Op::Public(Public::Label(LABEL_OPEN_BATCH)));
    ops.push(Op::Public(Public::Label(LABEL_RING_SWITCH)));
    ops.push(msg(MsgKind::ShatV, 128));
    if row.grinding.ring_switch_bits != 0 {
        ops.push(Op::Grind { bits: row.grinding.ring_switch_bits });
    }
    ops.push(sq(7, SiteKey::RingSwitch));
    for k in 0..packed_direct {
        ops.push(Op::Public(Public::Label(LABEL_PACKED_DIRECT)));
        ops.push(Op::Public(Public::PackedValue(k)));
    }
    // D4 (the fork): one claim has no batching coefficient; several are batched behind the transport's PoW.
    let claims = 1 + packed_direct;
    if claims > 1 {
        if row.grinding.claim_batch_bits != 0 {
            ops.push(Op::Grind { bits: row.grinding.claim_batch_bits });
        }
        // Without a batching PoW only public values come between r'' and the coefficients: one run (no row does this).
        ops.push(Op::Squeeze { n: claims, site: SiteKey::Transport, joins: row.grinding.claim_batch_bits == 0 });
    }

    // Ligerito (extension.rs, recursive_verifier_with_basis_succinct).
    let log_n = row.log_n();
    let initial_k = cfg.initial_k;
    let claim_bits = |l: usize| cfg.claim_batch_grinding_bits[l] as u32;
    let consistency_bits = |l: usize| cfg.consistency_batch_grinding_bits[l] as u32;
    ops.push(Op::Public(Public::Label(LABEL_LIGERITO)));
    ops.push(Op::Derived { len: 1 });
    ops.push(Op::Public(Public::InitialCap));
    // Nothing the prover chooses enters between the transport's coefficients and L0's point z₀ (the target is derived,
    // the label and the cap are public): one round. Without the transport squeeze the round before is r'', and a
    // second point would follow the first one's glue: every z₀ joins the squeeze before it.
    for _ in 0..cfg.ood_samples[0] {
        ops.push(Op::Squeeze { n: log_n, site: SiteKey::L0Ood, joins: true });
        ops.push(msg(MsgKind::OodValue, 1));
        ops.push(Op::Grind { bits: claim_bits(0) });
        ops.push(sq(1, SiteKey::OodGlue { level: 0 }));
    }
    sumcheck(&mut ops);
    for _ in 0..initial_k {
        ops.push(sq(2, SiteKey::Fold { level: 0 }));
        sumcheck(&mut ops);
    }
    let ood_level = |ops: &mut Vec<Op>, level: usize, dim: usize| {
        let count = cfg.ood_samples[level];
        // F2b: every point of the level first, one round.
        for j in 0..count {
            ops.push(Op::Squeeze { n: dim, site: SiteKey::OodBinding { level }, joins: j > 0 });
        }
        for _ in 0..count {
            ops.push(Op::Message { kind: MsgKind::OodValue, len: 1 });
            ops.push(Op::Message { kind: MsgKind::SumcheckHalf, len: 2 });
            ops.push(Op::Message { kind: MsgKind::SumcheckHalf, len: 2 });
            ops.push(Op::Grind { bits: claim_bits(level) });
            ops.push(Op::Squeeze { n: 1, site: SiteKey::OodGlue { level }, joins: false });
        }
    };
    let query_phase = |ops: &mut Vec<Op>, level: usize| {
        ops.push(Op::Grind { bits: cfg.grinding_bits[level] as u32 });
        ops.push(Op::Squeeze { n: cfg.queries[level], site: SiteKey::Queries { level }, joins: false });
        ops.push(Op::Grind { bits: consistency_bits(level) });
        ops.push(Op::Squeeze { n: ceil_log2_flock(cfg.queries[level]), site: SiteKey::Alpha { level }, joins: false });
    };

    let mut split_dim = log_n - initial_k + 1;
    ops.push(msg(MsgKind::Cap { level: 1 }, 32 << shapes[1].cap_depth));
    ood_level(&mut ops, 1, split_dim);
    query_phase(&mut ops, 0);
    sumcheck(&mut ops);
    ops.push(Op::Grind { bits: claim_bits(1) });
    ops.push(sq(1, SiteKey::ConsistencyGlue { level: 0 }));

    let rounds = cfg.recursive_steps;
    for i in 0..rounds {
        let k = cfg.recursive_ks[i];
        let level = i + 1;
        for j in 0..k {
            // The level's first fold challenge follows the consistency glue's coefficient with nothing absorbed between
            // them (Flock's verifier draws beta, then the loop's first `sample_f256`): one squeeze run.
            ops.push(Op::Squeeze { n: 2, site: SiteKey::Fold { level }, joins: j == 0 });
            if level == rounds && j + 1 == k {
                // Flock review m5: the round message after the final fold is checked by nothing; it is not sent.
                ops.push(Op::Unsent { len: 2 });
                ops.push(Op::Unsent { len: 2 });
            } else {
                sumcheck(&mut ops);
            }
        }
        let extension_dim = split_dim - k;
        if level == rounds {
            for _ in 0..(2usize << extension_dim) {
                ops.push(msg(MsgKind::Yr, 1));
            }
            query_phase(&mut ops, level);
            ops.push(Op::Grind { bits: claim_bits(level) });
            ops.push(sq(1, SiteKey::FinalGlue));
            break;
        }
        split_dim = extension_dim + 1;
        ops.push(msg(MsgKind::Cap { level: level + 1 }, 32 << shapes[level + 1].cap_depth));
        ood_level(&mut ops, level + 1, split_dim);
        query_phase(&mut ops, level);
        sumcheck(&mut ops);
        ops.push(Op::Grind { bits: claim_bits(level + 1) });
        ops.push(sq(1, SiteKey::ConsistencyGlue { level }));
    }
    ops
}

/// Whether every proof of work of `ops` has at least one bit. A zero-bit grind absorbs nothing, so the squeezes on
/// either side of it would be one Fiat–Shamir round while the site table counts two (the flock review, Phase 2); rows with one are
/// refused (`SlotRow::new`) and the verifier's replay rejects one.
pub fn every_grind_has_bits(ops: &[Op]) -> bool {
    ops.iter().all(|op| !matches!(op, Op::Grind { bits: 0 }))
}

/// Flock's `ceil_log2` (0 for n <= 1): the length of the consistency point α.
pub fn ceil_log2_flock(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        ceil_log2(n)
    }
}

/// The squeeze runs of a schedule: every squeeze starts a run, except a joined one, which belongs to the run of the
/// squeeze before it (nothing the prover chooses comes between). Per site, in order of first appearance: the runs its
/// squeezes belong to (each once, in order) and its number of squeezes. Two sites can share a run (L0's z₀ in the
/// transport's; a recursive level's first fold round in the consistency glue's run before it); a site's two squeezes
/// in one run (F2b's points) are one round of that site.
pub fn site_runs(ops: &[Op]) -> Vec<(SiteKey, Vec<usize>, u64)> {
    let mut out: Vec<(SiteKey, Vec<usize>, u64)> = Vec::new();
    let (mut run, mut next) = (None::<usize>, 0usize);
    for op in ops {
        if let Op::Squeeze { site, joins, .. } = *op {
            let r = if joins {
                run.expect("a joined squeeze follows another")
            } else {
                next += 1;
                run = Some(next - 1);
                next - 1
            };
            match out.iter_mut().find(|(s, _, _)| *s == site) {
                Some((_, runs, squeezes)) => {
                    if runs.last() != Some(&r) {
                        runs.push(r);
                    }
                    *squeezes += 1;
                }
                None => out.push((site, vec![r], 1)),
            }
        }
    }
    out
}

/// Rounds per site (the runs it takes part in) and squeezes per site: (site, rounds, squeezes).
pub fn site_counts(ops: &[Op]) -> Vec<(SiteKey, u64, u64)> {
    site_runs(ops).into_iter().map(|(site, runs, squeezes)| (site, runs.len() as u64, squeezes)).collect()
}

/// The proof of work of each squeeze run (the grind right before its first squeeze, 0 if none), by run index.
pub fn run_grinds(ops: &[Op]) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if let Op::Squeeze { joins: false, .. } = *op {
            out.push(match i.checked_sub(1).map(|j| ops[j]) {
                Some(Op::Grind { bits }) => bits,
                _ => 0,
            });
        }
    }
    out
}

/// The proof of work protecting each round's first squeeze: the grind right before it, 0 otherwise.
pub fn round_grinds(ops: &[Op]) -> Vec<(SiteKey, u32)> {
    let mut out = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if let Op::Squeeze { site, joins: false, .. } = *op {
            let bits = match i.checked_sub(1).map(|j| ops[j]) {
                Some(Op::Grind { bits }) => bits,
                _ => 0,
            };
            out.push((site, bits));
        }
    }
    out
}
