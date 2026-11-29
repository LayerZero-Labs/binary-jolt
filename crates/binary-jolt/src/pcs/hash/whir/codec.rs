//! The hint codec. The hint carries only what the transcript does not: each query phase's Merkle decommitment (the
//! opened rows and the pruned sibling digests), at fixed width. Every other field of Plonky3's proof object (both
//! ring-switch tensors, every sumcheck polynomial, the round roots, the OOD answers, the final polynomial) was absorbed
//! as a message, and the verifier takes it from its own tape ([`reconstruct`]); PoW witnesses are Plonky3's 0 and
//! are not sent. So the verifier never reads a second copy of an absorbed value: it rebuilds the proof object from the
//! absorbed data and the Merkle data alone, and Plonky3's verifier then checks every observation against the tape
//! (`TapeVerifier`) and every decommitment against its absorbed root.
//!
//! **Layout** (`encode_hint`; all integers little-endian), per query phase in protocol order (rounds 1.., then the
//! final phase), with r rows of w = 2^fold elements each ([`phase_shapes`]):
//! 1. the r opened rows, row-major: 8 bytes per `F` element (the first phase, the committed words) or 32 bytes per
//!    `EF` element (limbs c₀..c₃, 8 bytes each; every later phase);
//! 2. the number s of sibling digests (u32), then the s digests of 32 bytes (Plonky3's pruned multiproof order).
//!
//! The hint must be consumed exactly. Row counts and widths come from the geometry, so the only length in the hint is
//! each phase's sibling count, which Plonky3's Merkle check fixes (an extra or missing digest is rejected).
//!
//! **Where the absorbed fields are** ([`reconstruct`]): each field is the trailing part of its message, in the order
//! of [`super::transport::schedule`]'s groups: message 0 holds both claims' setup (point and weights, as framing) and
//! tensor rows (256 words each); message 1 only framing; then one message per sumcheck round (its [h(0), h(∞)], 8
//! words), per round one message with its root and one with its OOD answers (4 words each), the final polynomial
//! (4·2^v words), and the final sumcheck's rounds. A layout error is a completeness bug: the honest prover checks its
//! own proof against [`reconstruct`] and refuses to send a hint that does not rebuild it.

use super::params::{Geometry, Proof, Root, EF, F, LOG_WORD};
use super::transport::{ef_from_32, ef_to_32, Event, Item, Tape};
use crate::pcs::{PcsError, PcsResult};
use p3_binary_pcs::whir::BooleanWhirDeferredProof;
use p3_merkle_tree::PrunedMerklePaths;
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::ring_switch::bits::{BitRingSwitchDeferredProof, ClaimElements};
use p3_sumcheck::SumcheckData;
use p3_whir::{QueryOpenings, SharedProofOpening, WhirProof, WhirRoundProof};

const DIGEST: usize = 32;
/// Rows of a ring-switch tensor (one `F` per coordinate of EF over GF(2)).
const TENSOR_ROWS: usize = 256;
/// Words of one sumcheck round's [h(0), h(∞)].
const ROUND_WORDS: usize = 8;

/// One query phase's decommitment shape: rows opened, elements per row, base-field rows (the committed codeword) or
/// extension-field rows, and the tree's depth (log2 of the positions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseShape {
    pub rows: usize,
    pub width: usize,
    pub base: bool,
    pub bits: usize,
}

impl PhaseShape {
    fn element_bytes(&self) -> usize {
        if self.base {
            8
        } else {
            32
        }
    }

    fn row_bytes(&self) -> usize {
        self.rows * self.width * self.element_bytes()
    }

    /// The longest encoding: unpruned paths (rows · bits digests).
    fn max_bytes(&self) -> usize {
        self.row_bytes() + 4 + self.rows * self.bits * DIGEST
    }
}

/// The query phases of `g`: round i's phase reads codeword i (folded by `folds[i]`), the final phase the last one. A
/// saturated phase (t >= 2^b) opens every position.
pub fn phase_shapes(g: &Geometry) -> Vec<PhaseShape> {
    let (mut vars, mut rate) = (g.words_log, g.profile.log_inv_rate);
    let mut out = Vec::with_capacity(g.rounds.len() + 1);
    for i in 0..=g.rounds.len() {
        let fold = g.folds[i];
        let bits = vars + rate - fold;
        let t = g.rounds.get(i).map_or(g.final_queries, |r| r.queries);
        let rows = if bits < usize::BITS as usize && t >= 1 << bits { 1 << bits } else { t };
        out.push(PhaseShape { rows, width: 1 << fold, base: i == 0, bits });
        if let Some(round) = g.rounds.get(i) {
            vars -= fold;
            rate = round.log_inv_rate;
        }
    }
    out
}

/// An upper bound on the hint under `g`: every phase's rows and unpruned Merkle paths.
pub fn max_hint_bytes(g: &Geometry) -> usize {
    phase_shapes(g).iter().map(PhaseShape::max_bytes).sum()
}

fn openings(proof: &Proof) -> impl Iterator<Item = &QueryOpenings<F, EF, PrunedMerklePaths<u8, DIGEST>>> {
    proof.opening.rounds.iter().map(|r| &r.openings).chain(std::iter::once(&proof.opening.final_openings))
}

/// The hint of `proof` under `g` (module doc). Fails on a proof of another shape.
#[doc(hidden)]
pub fn encode_hint(g: &Geometry, proof: &Proof) -> PcsResult<Vec<u8>> {
    let shapes = phase_shapes(g);
    if proof.opening.rounds.len() + 1 != shapes.len() {
        return Err(PcsError::Witness("a WHIR proof with another number of rounds".into()));
    }
    let mut out = Vec::with_capacity(max_hint_bytes(g));
    for (shape, opening) in shapes.iter().zip(openings(proof)) {
        let bad = || PcsError::Witness("a WHIR decommitment of another shape".into());
        let siblings = match (opening, shape.base) {
            (QueryOpenings::Base(o), true) => {
                if o.rows.len() != shape.rows || o.rows.iter().any(|r| r.len() != shape.width) {
                    return Err(bad());
                }
                o.rows.iter().flatten().for_each(|x| out.extend_from_slice(&x.to_bits().to_le_bytes()));
                &o.proof.sibling_hashes
            }
            (QueryOpenings::Extension(o), false) => {
                if o.rows.len() != shape.rows || o.rows.iter().any(|r| r.len() != shape.width) {
                    return Err(bad());
                }
                o.rows.iter().flatten().for_each(|&x| out.extend_from_slice(&ef_to_32(x)));
                &o.proof.sibling_hashes
            }
            _ => return Err(bad()),
        };
        out.extend_from_slice(&u32::try_from(siblings.len()).map_err(|_| bad())?.to_le_bytes());
        siblings.iter().for_each(|d| out.extend_from_slice(d));
    }
    Ok(out)
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> PcsResult<&'a [u8]> {
        if n > self.bytes.len() {
            return Err(PcsError::Decode("a truncated WHIR hint"));
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Ok(head)
    }

    fn u64(&mut self) -> PcsResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
}

/// The decommitments the hint encodes, phase by phase.
fn decode_openings(g: &Geometry, hint: &[u8]) -> PcsResult<Vec<QueryOpenings<F, EF, PrunedMerklePaths<u8, DIGEST>>>> {
    let mut r = Reader { bytes: hint };
    let mut out = Vec::new();
    for shape in phase_shapes(g) {
        let mut base_rows = Vec::new();
        let mut ext_rows = Vec::new();
        for _ in 0..shape.rows {
            if shape.base {
                base_rows.push((0..shape.width).map(|_| r.u64().map(F::new)).collect::<PcsResult<Vec<F>>>()?);
            } else {
                ext_rows.push((0..shape.width).map(|_| r.take(32).map(|b| ef_from_32(b.try_into().expect("32 bytes")))).collect::<PcsResult<Vec<EF>>>()?);
            }
        }
        let count = u32::from_le_bytes(r.take(4)?.try_into().expect("4 bytes")) as usize;
        if count > shape.rows * shape.bits {
            return Err(PcsError::Decode("more sibling digests than unpruned paths hold"));
        }
        let sibling_hashes = (0..count).map(|_| r.take(DIGEST).map(|d| d.try_into().expect("32 bytes"))).collect::<PcsResult<Vec<[u8; DIGEST]>>>()?;
        let proof = PrunedMerklePaths { sibling_hashes };
        out.push(if shape.base {
            QueryOpenings::Base(SharedProofOpening { rows: base_rows, proof })
        } else {
            QueryOpenings::Extension(SharedProofOpening { rows: ext_rows, proof })
        });
    }
    if !r.bytes.is_empty() {
        return Err(PcsError::Decode("trailing bytes in the WHIR hint"));
    }
    Ok(out)
}

/// The observe run of each message of a tape, in order.
fn messages(tape: &Tape) -> Vec<Vec<Item>> {
    let mut out: Vec<Vec<Item>> = Vec::new();
    let mut in_run = false;
    for event in &tape.events {
        match event {
            Event::Observe(item) => {
                if !in_run {
                    out.push(Vec::new());
                    in_run = true;
                }
                out.last_mut().expect("a run").push(*item);
            }
            _ => in_run = false,
        }
    }
    out
}

fn words(items: &[Item]) -> PcsResult<Vec<u64>> {
    items.iter().map(|i| if let Item::Word(w) = i { Ok(*w) } else { Err(PcsError::Decode("a root where a WHIR message has a word")) }).collect()
}

/// The last `n` items of a message.
fn trailing(items: &[Item], n: usize) -> PcsResult<&[Item]> {
    items.len().checked_sub(n).map(|start| &items[start..]).ok_or(PcsError::Decode("a WHIR message shorter than its fields"))
}

fn ef_of(w: &[u64]) -> EF {
    EF::new([w[0], w[1], w[2], w[3]])
}

/// One sumcheck round's [h(0), h(∞)] from the trailing 8 words of its message.
fn round_of(items: &[Item]) -> PcsResult<[EF; 2]> {
    let w = words(trailing(items, ROUND_WORDS)?)?;
    Ok([ef_of(&w[..4]), ef_of(&w[4..])])
}

/// Plonky3's proof object under `g`, rebuilt from the absorbed messages (`tape`, as read on the channel) and the
/// hint's Merkle data (module doc). The absorbed fields are taken from the tape, never from the hint.
pub fn reconstruct(g: &Geometry, tape: &Tape, hint: &[u8]) -> PcsResult<Proof> {
    let msgs = messages(tape);
    if msgs.len() != super::transport::schedule(g).len() {
        return Err(PcsError::Decode("a WHIR opening with another number of messages"));
    }
    let mut next = msgs.iter();
    let mut message = || next.next().ok_or(PcsError::Decode("a WHIR opening with too few messages"));

    // Message 0: claim 0's setup and tensor, then claim 1's setup (its point and 64 low weights, 4 words each) and
    // tensor.
    let first = message()?;
    let claim_setup = 4 * (g.words_log + (1 << LOG_WORD));
    let tensor1 = words(trailing(first, TENSOR_ROWS)?)?;
    let before = first.len().checked_sub(TENSOR_ROWS + claim_setup).ok_or(PcsError::Decode("a short ring-switch message"))?;
    let tensor0 = words(trailing(&first[..before], TENSOR_ROWS)?)?;
    let tensor = |rows: Vec<u64>| -> PcsResult<ClaimElements<F, EF>> {
        let rows: Vec<F> = rows.into_iter().map(F::new).collect();
        Ok(ClaimElements { tensor: rows.try_into().map_err(|_| PcsError::Decode("a ring-switch tensor"))?, successor: None })
    };
    let reduction = BitRingSwitchDeferredProof { claims: vec![tensor(tensor0)?, tensor(tensor1)?] };

    message()?; // WHIR's batching: framing only.
    let initial = SumcheckData { polynomial_evaluations: (0..g.folds[0]).map(|_| round_of(message()?)).collect::<PcsResult<_>>()?, pow_witnesses: Vec::new() };

    let mut decommitments = decode_openings(g, hint)?.into_iter();
    let mut rounds = Vec::with_capacity(g.rounds.len());
    for (i, round) in g.rounds.iter().enumerate() {
        let root = match trailing(message()?, 1)? {
            [Item::Cap(root)] => Root::new(vec![*root]),
            _ => return Err(PcsError::Decode("a WHIR round without its root")),
        };
        let ood = words(trailing(message()?, 4 * round.ood_samples)?)?.chunks(4).map(ef_of).collect();
        let sumcheck = SumcheckData { polynomial_evaluations: (0..g.folds[i + 1]).map(|_| round_of(message()?)).collect::<PcsResult<_>>()?, pow_witnesses: Vec::new() };
        let openings = decommitments.next().ok_or(PcsError::Decode("a WHIR hint without a round's decommitment"))?;
        rounds.push(WhirRoundProof { commitment: Some(root), ood_answers: ood, pow_witness: F::new(0), openings, sumcheck });
    }
    let final_poly: Vec<EF> = words(trailing(message()?, 4 << g.final_vars)?)?.chunks(4).map(ef_of).collect();
    let final_openings = decommitments.next().ok_or(PcsError::Decode("a WHIR hint without the final decommitment"))?;
    let final_sumcheck = (g.final_vars > 0)
        .then(|| -> PcsResult<_> { Ok(SumcheckData { polynomial_evaluations: (0..g.final_vars).map(|_| round_of(message()?)).collect::<PcsResult<_>>()?, pow_witnesses: Vec::new() }) })
        .transpose()?;
    let opening = WhirProof {
        initial_ood_answers: Vec::new(),
        initial_sumcheck: initial,
        rounds,
        final_poly: Some(Poly::new(final_poly)),
        final_pow_witness: F::new(0),
        final_openings,
        final_sumcheck,
    };
    Ok(BooleanWhirDeferredProof { reduction, opening })
}

/// Whether `rebuilt` (from [`reconstruct`]) has `proof`'s absorbed fields: both tensors, every sumcheck polynomial
/// and PoW witness, the round roots, the OOD answers, the final polynomial and the empty initial OOD answers. The
/// decommitments are not compared: `rebuilt` takes them from the hint `encode_hint` wrote from `proof`. The prover
/// refuses a hint whose absorbed fields do not rebuild exactly.
pub(crate) fn rebuilds(proof: &Proof, rebuilt: &Proof) -> bool {
    let tensors = |p: &Proof| p.reduction.claims.iter().map(|c| (Vec::<F>::from(c.tensor.clone()), c.successor.is_none())).collect::<Vec<_>>();
    let rounds = |p: &Proof| {
        p.opening
            .rounds
            .iter()
            .map(|r| (r.commitment.as_ref().map(|c| c.roots().to_vec()), r.ood_answers.clone(), r.pow_witness, r.sumcheck.polynomial_evaluations.clone(), r.sumcheck.pow_witnesses.clone()))
            .collect::<Vec<_>>()
    };
    let sumchecks = |p: &Proof| {
        (
            p.opening.initial_sumcheck.polynomial_evaluations.clone(),
            p.opening.initial_sumcheck.pow_witnesses.clone(),
            p.opening.final_sumcheck.as_ref().map(|s| (s.polynomial_evaluations.clone(), s.pow_witnesses.clone())),
        )
    };
    let rest = |p: &Proof| (p.opening.initial_ood_answers.clone(), p.opening.final_poly.as_ref().map(|f| f.as_slice().to_vec()), p.opening.final_pow_witness);
    tensors(proof) == tensors(rebuilt) && rounds(proof) == rounds(rebuilt) && sumchecks(proof) == sumchecks(rebuilt) && rest(proof) == rest(rebuilt)
}
