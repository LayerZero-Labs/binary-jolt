// SPDX-License-Identifier: MIT OR Apache-2.0
//! W's commitment and its openings for the ML-DSA batch lane (specs/nullstar/mldsa.md V5, V7 steps 1 and 4): one bit
//! vector W of 2^n bits committed with one of the repository's PCS backends ([`Pcs`]), and any number of claims
//! W~(p_k) = v_k over K = GF(2^128) proved against that commitment, on the lane's own transcript. Experimental and
//! non-admitted, as every backend behind the seam is (`docs/third-party-provenance.md`).
//!
//! - **Slot.** W is one per-proof slot, [`W_SLOT`] with [`Role::Precompile`]\([`W_PRECOMPILE`]\), of 2^L carriers of
//!   128 bits: bit i of W is bit i mod 128 of carrier ⌊i/128⌋, the seam's packing (`pcs::conformance::bit_mle`), so a
//!   point's coordinate i is bit i of the flat index (7 bit coordinates, then the carrier coordinates, low first). L is
//!   the smallest carrier count ≥ 2^(n−7) the backend has a certified row for (2^15 for binary WHIR and flock): a
//!   smaller W is committed zero-padded, and a claim on W is a claim on the slot with the high coordinates at 0
//!   (W~(p) = C~(p, 0) for the committed C whose restriction to the high coordinates 0 is W).
//! - **Transcript.** Everything runs on the lane's `jt` transcript: [`ProverChannel`] is `jt::P<jt::ProverState>`, the
//!   type `jt::prover(&statement)` returns, so there is no second channel and nothing to bind by digest. [`commit`]
//!   sends the commitment as the next NARG message (with the backend's commit-time exchange, WHIR's and flock's
//!   out-of-domain answer), which must precede every challenge the lane draws on W. [`open`] / [`verify_open`] end the
//!   proof: the backend's verifier requires exact EOF after its opening (`Pcs::verify`), so W's opening is the lane's
//!   last step (V7 step 4).
//! - **Batching.** The claims are reduced to one opening by a degree-2 sumcheck over d = max(n, 7) variables: the
//!   points and values are absorbed as public messages, γ is drawn (grinding ⌈log2(m − 1)⌉ bits, the loss of the
//!   degree-(m−1) combination; none for one claim), then Σ_x E(x)·W(x) = Σ_k γ^k v_k with E(x) = Σ_k γ^k eq(p_k, x),
//!   each round sending (c0, c2), grinding 1 bit (loss 2) and drawing r_j ∈ K, low variable first. The prover sends
//!   w = W~(r); the verifier checks the last round against E(r)·w and the backend opens C~(r, 0) = w.
//! - **Prover.** The first 7 rounds (the bit coordinates inside a carrier) come from m tables of 128 sums
//!   Z_k[b] = Σ_c eq(p_k[7..], c)·bit_b(c), one pass over the carriers with byte buckets; W stays packed. At round 7 W
//!   is bound to r[..7] (byte subset-sum tables, one K element per carrier) and E is materialised at the carrier level,
//!   2^(d−7) elements each; the remaining rounds are a dense sumcheck on those two tables.

use crate::field::eq::{eq_eval, eq_table, ByteTables};
use crate::pcs::channel::Absorbed;
use crate::pcs::{
    BitClaim, Carriers, KeyEnv, Layout, Lifetime, Pcs, ProverChannel, ProverOpening, Result, Role, SlotId, SlotInput, SlotSpec,
    VerifierChannel, VerifierOpening, MAX_LOG_CARRIERS,
};
use crate::protocol::{grind_bits, one, prove_round, verify_rounds, zero, Labeled, ProverTr, VerifierTr, K};
use rayon::prelude::*;

/// W's slot id in its one-slot layout.
pub const W_SLOT: SlotId = SlotId(0);
/// W's precompile index (J12's first precompile, `MLDSA_VERIFY`; its role code is 0x80).
pub const W_PRECOMPILE: u8 = 0;
/// The largest n: 2^(n−7) carriers must fit the seam's largest slot. A backend's certified rows end lower (binary WHIR
/// 2^32 carriers, n ≤ 39; flock 2^31, n ≤ 38), and [`WCommitter::new`] refuses what its backend does not certify.
pub const MAX_N: usize = MAX_LOG_CARRIERS as usize + 7;
/// Bits per carrier, log2.
pub(crate) const LOG_PACK: usize = 7;
/// The label the openings' public messages start with.
const LABEL: &[u8] = b"magnetar/mldsa/w-open/1";

/// The keys of W's slot for 2^n bits under backend `B`.
pub struct WCommitter<B: Pcs> {
    n: usize,
    /// log2 of the slot's carriers (≥ n − 7, the backend's smallest certified row at least).
    log_carriers: u32,
    layout: Layout,
    pk: B::ProverKey,
    vk: B::VerifierKey,
}

/// The binary-WHIR committer (the repository's default backend, rate 1/4).
#[cfg(feature = "pcs-whir")]
pub type WhirCommitter = WCommitter<crate::pcs::hash::DefaultHash>;

impl<B: Pcs> WCommitter<B> {
    /// The keys for W of 2^n bits: the smallest carrier count ≥ 2^(n−7) with a certified row of `B`.
    pub fn new(n: usize) -> Result<Self> {
        if n == 0 || n > MAX_N {
            return Err(format!("W of 2^{n} bits: n must be in 1..={MAX_N}").into());
        }
        let least = n.saturating_sub(LOG_PACK) as u32;
        let spec = |log_carriers| SlotSpec {
            id: W_SLOT,
            role: Role::Precompile(W_PRECOMPILE),
            lifetime: Lifetime::Proof,
            log_carriers,
            live_carriers: None,
        };
        let (log_carriers, layout, params) = (least..=MAX_LOG_CARRIERS)
            .find_map(|log| {
                let layout = Layout::new(vec![spec(log)]).ok()?;
                B::params(&layout).ok().map(|params| (log, layout, params))
            })
            .ok_or_else(|| format!("backend {} has no certified row for W of 2^{n} bits", B::ID))?;
        let scratch = std::env::temp_dir();
        let env = KeyEnv { scratch: &scratch };
        let pk = B::prover_key(&params, &env)?;
        let vk = B::verifier_key(&params, &env)?;
        Ok(WCommitter { n, log_carriers, layout, pk, vk })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// log2 of the committed slot's carriers (the padded size is 2^(7 + this) bits).
    pub fn log_carriers(&self) -> u32 {
        self.log_carriers
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The sumcheck's variables: max(n, 7) (a W of fewer than 128 bits is one zero-padded carrier).
    fn d(&self) -> usize {
        self.n.max(LOG_PACK)
    }
}

/// What the prover keeps from [`commit`] to [`open`]: W's carriers (the sumcheck reads them, and a backend that keeps
/// no copy reads them again at the opening), the backend's data and the token of the absorbed commitment.
pub struct WProverData<B: Pcs> {
    pub(crate) carriers: Vec<u128>,
    commitment: B::Commitment,
    data: B::ProverData,
    absorbed: Absorbed,
}

/// What the verifier keeps from [`receive`] to [`verify_open`].
pub struct WVerifierCommitment<B: Pcs> {
    pub commitment: B::Commitment,
    absorbed: Absorbed,
}

impl<B: Pcs> WVerifierCommitment<B> {
    /// The commitment's canonical bytes (`Pcs::encode`).
    pub fn bytes(&self) -> Result<Vec<u8>> {
        Ok(B::encode(&self.commitment)?)
    }
}

/// W's bits (bit i at `words[i / 64] >> (i % 64)`, exactly ⌈2^n / 64⌉ words, no bit set at or above 2^n) as the slot's
/// 2^L carriers, zero-padded.
fn carriers_of(n: usize, log_carriers: u32, words: &[u64]) -> Result<Vec<u128>> {
    let bits = 1usize << n;
    if words.len() != bits.div_ceil(64) {
        return Err(format!("W of 2^{n} bits is {} words, not {}", bits.div_ceil(64), words.len()).into());
    }
    if bits < 64 && words[0] >> bits != 0 {
        return Err("a bit of W set at or above 2^n".into());
    }
    let mut carriers = vec![0u128; 1usize << log_carriers];
    carriers[..words.len().div_ceil(2)].par_iter_mut().enumerate().for_each(|(c, out)| {
        let lo = words[2 * c] as u128;
        let hi = words.get(2 * c + 1).map_or(0, |&w| w as u128);
        *out = lo | (hi << 64);
    });
    Ok(carriers)
}

/// Commits W and sends the commitment on the lane's transcript (the backend's `send_commitment`: the commitment as a
/// NARG message, absorbed, and any commit-time exchange). Returns the commitment's canonical bytes and the prover's data.
pub fn commit<B: Pcs>(c: &WCommitter<B>, tr: &mut ProverChannel, bits: &[u64]) -> Result<(Vec<u8>, WProverData<B>)> {
    let carriers = carriers_of(c.n, c.log_carriers, bits)?;
    let (commitment, mut data) = B::commit(&c.pk, SlotInput::new(W_SLOT, Carriers::Borrowed(&carriers)))?;
    let absorbed = B::send_commitment(&c.pk, tr, &commitment, &mut data, Some(&Carriers::Borrowed(&carriers)))?;
    let bytes = B::encode(&commitment)?;
    Ok((bytes, WProverData { carriers, commitment, data, absorbed }))
}

/// The verifier's side of [`commit`]: reads and absorbs the commitment (and the commit-time exchange).
pub fn receive<B: Pcs>(c: &WCommitter<B>, tr: &mut VerifierChannel<'_>) -> Result<WVerifierCommitment<B>> {
    let (commitment, absorbed) = B::receive_commitment(&c.vk, tr, W_SLOT)?;
    Ok(WVerifierCommitment { commitment, absorbed })
}

/// The claims' shape: m ≥ 1 points of n coordinates and m values.
fn check_claims(n: usize, points: &[Vec<K>], values: &[K]) -> Result<()> {
    if points.is_empty() || points.len() != values.len() {
        return Err("one value per point, at least one claim".into());
    }
    if points.iter().any(|p| p.len() != n) {
        return Err("a point of another length than n".into());
    }
    Ok(())
}

/// The public messages both sides absorb before γ: the label, n, m, every point and every value.
fn bind<T: Labeled + ?Sized>(tr: &mut T, n: usize, points: &[Vec<K>], values: &[K]) {
    let mut bytes = LABEL.to_vec();
    bytes.extend_from_slice(&(n as u64).to_le_bytes());
    bytes.extend_from_slice(&(points.len() as u64).to_le_bytes());
    for x in points.iter().flatten().chain(values) {
        bytes.extend_from_slice(&x.to_raw().to_le_bytes());
    }
    tr.label(&bytes);
}

/// γ's grinding: loss m − 1 (Σ_k γ^k·(v_k − W~(p_k)) has degree m − 1 in γ).
fn gamma_grind(m: usize) -> u32 {
    grind_bits((m as u64 - 1).max(1))
}

/// A round's grinding: loss 2 (degree 2).
fn round_grind() -> u32 {
    grind_bits(2)
}

/// 1, γ, γ^2, …
fn powers(gamma: K, m: usize) -> Vec<K> {
    std::iter::successors(Some(one()), |&g| Some(g * gamma)).take(m).collect()
}

/// The points zero-padded to d coordinates.
fn padded(points: &[Vec<K>], d: usize) -> Vec<Vec<K>> {
    points.iter().map(|p| p.iter().copied().chain(std::iter::repeat(zero())).take(d).collect()).collect()
}

/// eq(q, ·) over 2^len(q) as two half tables: eq(q, c) = lo[c & (2^h1 − 1)]·hi[c >> h1].
struct SplitEq {
    h1: usize,
    lo: Vec<K>,
    hi: Vec<K>,
}

impl SplitEq {
    fn new(q: &[K]) -> Self {
        let h1 = q.len() / 2;
        SplitEq { h1, lo: eq_table(&q[..h1]), hi: eq_table(&q[h1..]) }
    }

    #[inline]
    fn at(&self, c: usize) -> K {
        self.lo[c & ((1 << self.h1) - 1)] * self.hi[c >> self.h1]
    }
}

/// Z_k[b] = Σ_c eq(q_k, c)·bit_b(carrier c) for b < 128, every k at once: per carrier and k one weight, added to one
/// of 256 buckets per byte position; the buckets' subset sums give the 128 entries.
fn bit_sums(carriers: &[u128], q: &[SplitEq]) -> Vec<[K; 128]> {
    const CHUNK: usize = 1 << 12;
    let m = q.len();
    let buckets = carriers
        .par_chunks(CHUNK)
        .enumerate()
        .fold(
            || vec![zero(); m * 16 * 256],
            |mut acc, (i, chunk)| {
                for (t, &word) in chunk.iter().enumerate() {
                    if word == 0 {
                        continue;
                    }
                    let c = i * CHUNK + t;
                    for (k, eq) in q.iter().enumerate() {
                        let w = eq.at(c);
                        let row = &mut acc[k * 16 * 256..(k + 1) * 16 * 256];
                        for pos in 0..16 {
                            let byte = (word >> (8 * pos)) as u8;
                            if byte != 0 {
                                row[pos * 256 + byte as usize] += w;
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![zero(); m * 16 * 256],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    (0..m)
        .map(|k| {
            let mut z = [zero(); 128];
            for pos in 0..16 {
                let row = &buckets[(k * 16 + pos) * 256..(k * 16 + pos + 1) * 256];
                for (v, &x) in row.iter().enumerate() {
                    for (i, entry) in z[8 * pos..8 * pos + 8].iter_mut().enumerate() {
                        if v >> i & 1 == 1 {
                            *entry += x;
                        }
                    }
                }
            }
            z
        })
        .collect()
}

/// Proves W~(points[k]) = values[k] for every k against W's commitment, on the lane's transcript, and ends the proof's
/// NARG messages with the backend's opening (nothing may follow it: the verifier requires exact EOF). Refuses
/// (an error, no opening) a false claim or carriers that are not the committed ones.
pub fn open<B: Pcs>(c: &WCommitter<B>, tr: &mut ProverChannel, data: WProverData<B>, points: &[Vec<K>], values: &[K]) -> Result<()> {
    let (n, d, m) = (c.n, c.d(), points.len());
    check_claims(n, points, values)?;
    bind(tr, n, points, values);
    let gamma = if m > 1 {
        tr.grind(gamma_grind(m));
        tr.challenge()
    } else {
        one()
    };
    let g = powers(gamma, m);
    let mut claim = g.iter().zip(values).fold(zero(), |acc, (&gk, &v)| acc + gk * v);
    let pts = padded(points, d);
    let h = d - LOG_PACK;
    let carriers = &data.carriers[..1usize << h];
    let false_claim = || -> crate::pcs::Error { "a claimed value of W~ is false for the committed bits".into() };

    // Rounds 0..7: the bit coordinates, from the 128 sums of each point.
    let high: Vec<SplitEq> = pts.iter().map(|p| SplitEq::new(&p[LOG_PACK..])).collect();
    let z = bit_sums(carriers, &high);
    let mut r: Vec<K> = Vec::with_capacity(d);
    for j in 0..LOG_PACK {
        let er = eq_table(&r);
        let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
        for k in 0..m {
            let tail = eq_table(&pts[k][j + 1..LOG_PACK]);
            let mut s = [zero(); 2];
            for (x, sx) in s.iter_mut().enumerate() {
                for (hi, &t) in tail.iter().enumerate() {
                    let base = (x << j) + (hi << (j + 1));
                    let inner = er.iter().enumerate().fold(zero(), |acc, (b, &e)| acc + e * z[k][base + b]);
                    *sx += t * inner;
                }
            }
            let beta = g[k] * eq_eval(&pts[k][..j], &r);
            let p = pts[k][j];
            // E(X, ·) = Σ_k β_k·(1 + p_kj + X)·e_k and W(X, ·) = W0 + X·(W0 + W1), summed against e_k.
            c0 += beta * (one() + p) * s[0];
            c1 += beta * ((one() + p) * (s[0] + s[1]) + s[0]);
            c2 += beta * (s[0] + s[1]);
        }
        if c1 + c2 != claim {
            return Err(false_claim());
        }
        let rj = prove_round(tr, &[c0, c1, c2], round_grind());
        claim = c0 + rj * (c1 + rj * c2);
        r.push(rj);
    }

    // Round 7 on: W bound to r[..7] and E, one element per carrier, then a dense sumcheck.
    let bytes = ByteTables::new(&eq_table(&r));
    let mut w: Vec<K> = carriers.par_iter().map(|&word| bytes.sum_bits(&[word as u64, (word >> 64) as u64])).collect();
    let scaled: Vec<SplitEq> = high
        .into_iter()
        .enumerate()
        .map(|(k, mut eq)| {
            let beta = g[k] * eq_eval(&pts[k][..LOG_PACK], &r);
            eq.lo.iter_mut().for_each(|x| *x *= beta);
            eq
        })
        .collect();
    let mut e: Vec<K> = (0..1usize << h).into_par_iter().map(|c| scaled.iter().fold(zero(), |acc, eq| acc + eq.at(c))).collect();
    drop(scaled);
    for _ in LOG_PACK..d {
        let half = w.len() / 2;
        let (c0, c1, c2) = (0..half)
            .into_par_iter()
            .map(|t| {
                let (e0, e1, w0, w1) = (e[2 * t], e[2 * t + 1], w[2 * t], w[2 * t + 1]);
                let (de, dw) = (e0 + e1, w0 + w1);
                (e0 * w0, e0 * dw + de * w0, de * dw)
            })
            .reduce(|| (zero(), zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        if c1 + c2 != claim {
            return Err(false_claim());
        }
        let rj = prove_round(tr, &[c0, c1, c2], round_grind());
        claim = c0 + rj * (c1 + rj * c2);
        r.push(rj);
        let fold = |t: &[K]| -> Vec<K> { (0..half).into_par_iter().map(|i| t[2 * i] + rj * (t[2 * i] + t[2 * i + 1])).collect() };
        w = fold(&w);
        e = fold(&e);
    }
    let (wr, er) = (w[0], e[0]);
    if er * wr != claim {
        return Err(false_claim());
    }
    tr.send(&[wr]);

    // The backend's opening of C~(r, 0) = w.
    let mut point = r;
    point.resize(LOG_PACK + c.log_carriers as usize, zero());
    let WProverData { carriers, commitment, data, absorbed } = data;
    let lent = B::wants_carriers(&data).then_some(Carriers::Borrowed(&carriers));
    let opening = ProverOpening { claim: BitClaim { slot: W_SLOT, point, value: wr }, commitment: &commitment, data, carriers: lent, absorbed };
    B::open(&c.pk, tr, vec![opening])?;
    Ok(())
}

/// The verifier's side of [`open`]: consumes the transcript, which must end exactly after the backend's opening.
pub fn verify_open<B: Pcs>(
    c: &WCommitter<B>,
    mut tr: VerifierChannel<'_>,
    vc: WVerifierCommitment<B>,
    points: &[Vec<K>],
    values: &[K],
) -> Result<()> {
    let (r, wr) = verify_batch(&mut tr, c.n, c.d(), points, values)?;
    verify_backend(c, tr, vc, r, wr)
}

/// The batching part of [`verify_open`] on any transcript: the label, γ, the d rounds and W̃(r). Returns (r, W̃(r)),
/// the claim the backend's opening then certifies ([`verify_backend`]).
pub fn verify_batch<T: VerifierTr + Labeled + ?Sized>(tr: &mut T, n: usize, d: usize, points: &[Vec<K>], values: &[K]) -> Result<(Vec<K>, K)> {
    let m = points.len();
    check_claims(n, points, values)?;
    bind(tr, n, points, values);
    let gamma = if m > 1 {
        tr.check_grind(gamma_grind(m)).map_err(|e| format!("{e:?}"))?;
        tr.challenge()
    } else {
        one()
    };
    let g = powers(gamma, m);
    let claim = g.iter().zip(values).fold(zero(), |acc, (&gk, &v)| acc + gk * v);
    let (r, last) = verify_rounds(tr, claim, d, 2, round_grind()).map_err(|e| format!("{e:?}"))?;
    let wr = tr.recv(1).map_err(|e| format!("{e:?}"))?[0];
    let er = padded(points, d).iter().zip(&g).fold(zero(), |acc, (p, &gk)| acc + gk * eq_eval(p, &r));
    if er * wr != last {
        return Err("the batched sumcheck's last round is not E(r)·W~(r)".into());
    }
    Ok((r, wr))
}

/// The backend's opening of W at (r, 0…) to `wr`, after [`verify_batch`]: consumes the transcript, which must end
/// exactly there.
pub fn verify_backend<B: Pcs>(c: &WCommitter<B>, tr: VerifierChannel<'_>, vc: WVerifierCommitment<B>, r: Vec<K>, wr: K) -> Result<()> {
    let mut point = r;
    point.resize(LOG_PACK + c.log_carriers as usize, zero());
    let WVerifierCommitment { commitment, absorbed } = vc;
    let opening = VerifierOpening { claim: BitClaim { slot: W_SLOT, point, value: wr }, commitment: &commitment, absorbed };
    B::verify(&c.vk, tr, vec![opening])?;
    Ok(())
}

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;
    use crate::protocol::{jt, mle, TestRng};
    use std::time::Instant;

    type B = crate::pcs::hash::DefaultHash;

    const STATEMENT: &[u8] = b"magnetar/mldsa/w-open/test";

    fn random_bits(n: usize, seed: u64) -> Vec<u64> {
        let mut rng = TestRng(seed | 1);
        let mut words: Vec<u64> = (0..(1usize << n).div_ceil(64)).map(|_| rng.next_u64()).collect();
        if n < 6 {
            words[0] &= (1u64 << (1 << n)) - 1;
        }
        words
    }

    /// W~(p) from the definition, through the seam's oracle on the padded carriers (independent of the sumcheck).
    fn w_at(c: &WCommitter<B>, bits: &[u64], p: &[K]) -> K {
        let carriers = carriers_of(c.n, c.log_carriers, bits).unwrap();
        let mut point = p.to_vec();
        point.resize(LOG_PACK + c.log_carriers as usize, zero());
        crate::pcs::conformance::bit_mle(&carriers, &point)
    }

    struct Run {
        narg: Vec<u8>,
        commit_bytes: usize,
        t_commit: f64,
        t_open: f64,
    }

    fn prove(c: &WCommitter<B>, committed: &[u64], opened: Option<&[u64]>, points: &[Vec<K>], values: &[K]) -> Result<Run> {
        let mut tr = jt::prover(STATEMENT);
        let t = Instant::now();
        let (_, mut data) = commit(c, &mut tr, committed)?;
        let t_commit = t.elapsed().as_secs_f64();
        let commit_bytes = tr.narg().len();
        if let Some(other) = opened {
            data.carriers = carriers_of(c.n, c.log_carriers, other)?;
        }
        let t = Instant::now();
        open(c, &mut tr, data, points, values)?;
        Ok(Run { narg: tr.narg().to_vec(), commit_bytes, t_commit, t_open: t.elapsed().as_secs_f64() })
    }

    fn verify(c: &WCommitter<B>, narg: &[u8], points: &[Vec<K>], values: &[K]) -> Result<()> {
        let mut tr = jt::verifier(STATEMENT, narg);
        let vc = receive(c, &mut tr)?;
        verify_open(c, tr, vc, points, values)
    }

    fn random_points(n: usize, m: usize, seed: u64) -> Vec<Vec<K>> {
        let mut rng = TestRng(seed);
        (0..m).map(|_| rng.ks(n)).collect()
    }

    /// The honest proof verifies; a wrong value, a moved point, other bits at the opening and a flipped NARG byte are
    /// rejected; sub-cube points (coordinates fixed to 0/1) work. Prints the timings and the proof size.
    fn suite(n: usize) {
        let c = WCommitter::<B>::new(n).unwrap();
        let bits = random_bits(n, 0x5EED + n as u64);
        let mut points = random_points(n, 3, 0xA11CE + n as u64);
        // The third claim on a sub-cube: low coordinates fixed to bits, one high one to 1.
        for (i, x) in points[2].iter_mut().enumerate().take(9) {
            *x = K::from_raw((i as u128 * 5) & 1);
        }
        points[2][n - 1] = one();
        let values: Vec<K> = points.iter().map(|p| w_at(&c, &bits, p)).collect();

        let run = prove(&c, &bits, None, &points, &values).expect("honest proof");
        let t = Instant::now();
        verify(&c, &run.narg, &points, &values).expect("honest proof verifies");
        let t_verify = t.elapsed().as_secs_f64();
        eprintln!(
            "mldsa::pcs n={n} (slot 2^{} carriers): commit {:.3}s, open {:.3}s, verify {:.3}s, proof {} bytes (commitment {})",
            c.log_carriers,
            run.t_commit,
            run.t_open,
            t_verify,
            run.narg.len(),
            run.commit_bytes
        );

        // A wrong value: the prover refuses, and the honest proof does not verify it.
        let mut wrong = values.clone();
        wrong[1] += one();
        assert!(prove(&c, &bits, None, &points, &wrong).is_err(), "the prover refuses a false value");
        assert!(verify(&c, &run.narg, &points, &wrong).is_err(), "a false value is rejected");
        let mut moved = points.clone();
        moved[0][n / 2] += one();
        assert!(verify(&c, &run.narg, &moved, &values).is_err(), "a moved point is rejected");

        // Bits changed after the commitment: with the original values the sumcheck refuses; with the new bits' values
        // the backend refuses the claim on the committed words.
        let mut other = bits.clone();
        let at = other.len() / 3;
        other[at] ^= 1 << 17;
        assert!(prove(&c, &bits, Some(&other), &points, &values).is_err());
        let other_values: Vec<K> = points.iter().map(|p| w_at(&c, &other, p)).collect();
        assert_ne!(other_values, values);
        assert!(prove(&c, &bits, Some(&other), &points, &other_values).is_err(), "the opening refuses bits other than the committed ones");

        // Flipped bytes: in the commitment, the sumcheck, the value and the backend's opening; truncated and extended.
        for at in [5, run.commit_bytes + 3, run.commit_bytes + 40, run.narg.len() / 2, run.narg.len() - 1] {
            let mut bad = run.narg.clone();
            bad[at] ^= 0x10;
            assert!(verify(&c, &bad, &points, &values).is_err(), "a flipped byte at {at}");
        }
        assert!(verify(&c, &run.narg[..run.narg.len() - 1], &points, &values).is_err());
        let mut longer = run.narg.clone();
        longer.push(0);
        assert!(verify(&c, &longer, &points, &values).is_err());
    }

    #[test]
    fn opens_three_claims_2_20() {
        suite(20);
    }

    #[test]
    fn opens_three_claims_2_24() {
        suite(24);
    }

    /// One claim (no γ), a whole-cube Boolean point (a single bit of W), and a W smaller than one carrier.
    #[test]
    fn single_claims_and_tiny_w() {
        for n in [3, 7, 12] {
            let c = WCommitter::<B>::new(n).unwrap();
            let bits = random_bits(n, 77 + n as u64);
            let index = (1usize << n) - 2;
            let point = crate::protocol::bits_point(index, n);
            let bit = K::from_raw(u128::from((bits[index / 64] >> (index % 64)) & 1 == 1));
            assert_eq!(w_at(&c, &bits, &point), bit);
            let run = prove(&c, &bits, None, std::slice::from_ref(&point), &[bit]).unwrap();
            verify(&c, &run.narg, std::slice::from_ref(&point), &[bit]).unwrap();
            assert!(verify(&c, &run.narg, &[point], &[bit + one()]).is_err());
        }
    }

    /// The sumcheck's prover tables agree with a dense evaluation of W~ (the oracle `mle`) at a small n.
    #[test]
    fn oracle_agrees_with_dense_mle() {
        let n = 10;
        let c = WCommitter::<B>::new(n).unwrap();
        let bits = random_bits(n, 9);
        let table: Vec<K> = (0..1usize << n).map(|i| K::from_raw(u128::from((bits[i / 64] >> (i % 64)) & 1 == 1))).collect();
        let p = TestRng(3).ks(n);
        assert_eq!(w_at(&c, &bits, &p), mle(&table, &p));
    }

    /// Commit and open at 2^27 bits (benchmark).
    #[test]
    #[ignore]
    fn bench_2_27() {
        let n = 27;
        let c = WCommitter::<B>::new(n).unwrap();
        let bits = random_bits(n, 27);
        let points = random_points(n, 3, 27);
        let values: Vec<K> = points.iter().map(|p| w_at(&c, &bits, p)).collect();
        let run = prove(&c, &bits, None, &points, &values).unwrap();
        let t = Instant::now();
        verify(&c, &run.narg, &points, &values).unwrap();
        eprintln!(
            "mldsa::pcs n={n} (slot 2^{} carriers): commit {:.3}s, open {:.3}s, verify {:.3}s, proof {} bytes (commitment {})",
            c.log_carriers,
            run.t_commit,
            run.t_open,
            t.elapsed().as_secs_f64(),
            run.narg.len(),
            run.commit_bytes
        );
    }
}
