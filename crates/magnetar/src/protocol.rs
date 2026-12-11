//! Shared protocol plumbing for the magnetar reductions (specs/nullstar sections 5.0 and 8).
//!
//! Every reduction is a pair of functions with the same shape:
//!   prove(tr: &mut impl ProverTr, witness..., inputs) -> outputs (claims)
//!   verify(tr: &mut impl VerifierTr, public..., inputs) -> Result<outputs>
//! Prover messages are written to the transcript, whose NARG string IS the proof (section 8).
//! Output claims are on committed components (Mosaic), on virtual segments owned by a later
//! stage, or are checked by the verifier directly.

use jolt_algebra::F128;
use jolt_transcript::ChallengeCodec;

pub type K = F128;

#[inline]
pub fn zero() -> K {
    K::from_raw(0)
}
#[inline]
pub fn one() -> K {
    K::from_raw(1)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A round sum, final evaluation or identity failed: the proof is rejected.
    Reject(&'static str),
    /// Malformed or truncated proof bytes.
    Decode(&'static str),
    /// The prover's own witness violates a relation (honest prover bug or bad input).
    Witness(&'static str),
}
pub type Result<T> = std::result::Result<T, Error>;

/// What a claim talks about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Poly {
    /// A committed Mosaic component (README 4.1).
    Committed(crate::zkvm::columns::Component),
    /// A virtual polynomial owned by a later stage (README 5.1 step 5).
    Virtual(Segment),
}

/// Virtual polynomials whose claims are discharged by a later stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Segment {
    /// virtual.rom0 / rom1 blocks (128, 64 columns), owned by Shout.
    Rom0,
    Rom1,
    Rv1,
    Rv2,
    Wv,
    Rx,
    Ly,
    /// RAM read value (64 wide), owned by RAM Twist.
    RamRv,
    NextPc,
    /// Router selector columns, owned by Shout (README 5.8).
    QKind,
    QLd,
    QSt,
    /// base virtual-defined words, owned by definition layers.
    Xa,
    B,
    And,
    RamAddr,
    Ra1,
    Ra2,
    Wa,
    ModeGuard,
    StaticCause,
    /// the M extension: virtual.rom3 (the 16 mop columns, Shout) and virtual.mcov (coverage).
    Rom3,
    Mcov,
    /// M-extension M-table blocks of z_M: Router blocks (M Router) ...
    MX,
    MY,
    MW,
    MCc,
    MK,
    /// ... DL-M2 blocks ...
    MA,
    MB,
    MLo,
    ME,
    MSg,
    /// ... and DL-M1 blocks.
    MP,
    MPp,
    MHi,
    MYn,
    /// BitZ design C (M16): the pair table's Router blocks x, y, w, k (rv2, rv1, wv, rom3 at τ′).
    PX,
    PY,
    PW,
    PK,
    /// Jolt (specs/nullstar/jolt/J9-program.md J9.1): the next state's high PC
    /// bits (virtual block `next.pc_hi`), owned by Next.
    NextPcHi,
    /// Jolt (J9.4): the program's effective write-address columns, whose bits the
    /// register-selector tree opens on the program slot.
    WriteAddress,

}

/// p~(point) = value, where point lists the polynomial's variables low first:
/// within-cycle (bit/offset) variables, then cycle variables.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub poly: Poly,
    pub point: Vec<K>,
    pub value: K,
}

/// A claim on the MLE of u -> prod_t eq(rho_t, a_t(u)) for committed address bits a_t
/// (README 5.0): RA_rho~(point) = value. Discharged by a product tree (stage 9) into Mosaic claims
/// on the bits. Used for E_s / E_a' (Routers) and RA / WA (Twists, Shout).
#[derive(Clone, Debug, PartialEq)]
pub struct EqAddrClaim {
    /// z columns of the address bits a_0 .. a_{d-1}, low bit first.
    pub bits: Vec<usize>,
    /// The address point rho, one coordinate per bit.
    pub rho: Vec<K>,
    /// Cycle point.
    pub point: Vec<K>,
    pub value: K,
}

/// Prover side of the Fiat-Shamir transcript.
pub trait ProverTr {
    fn send(&mut self, v: &[K]);
    fn challenge(&mut self) -> K;
    fn challenges(&mut self, n: usize) -> Vec<K> {
        (0..n).map(|_| self.challenge()).collect()
    }
    /// Proof of work of `bits` immediately before the challenge(s) it protects (fiat-shamir.md).
    fn grind(&mut self, bits: u32);
}

/// The challenge set of a draw, as a transcript observer sees it ([`VerifierTr::observe_draw`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawField {
    /// K = GF(2^128): the transcript's own `challenge`/`challenges`.
    K,
    /// F_p (fpcheck's field), drawn by [`FpVerifier`] from K challenges.
    Fp,
}

/// Verifier side: reads exactly what the prover sent, in order.
pub trait VerifierTr {
    fn recv(&mut self, n: usize) -> Result<Vec<K>>;
    fn challenge(&mut self) -> K;
    fn challenges(&mut self, n: usize) -> Vec<K> {
        (0..n).map(|_| self.challenge()).collect()
    }
    fn check_grind(&mut self, bits: u32) -> Result<()>;

    /// Observer hook for J13.3's Fiat-Shamir census (a recording transcript wrapper). The F_p codec
    /// (`FpVerifier`) calls it with (`DrawField::Fp`, n) immediately before the K draw(s) of every F_p draw of n
    /// elements, a rejection redraw included (probability below 2^-96 per element). A K draw needs no call: it is this
    /// trait's own `challenge`/`challenges`, which a recording wrapper sees directly, so a draw not announced here is
    /// over K. The default does nothing and touches no transcript state: production behaviour and bytes are unchanged,
    /// and only a recording wrapper overrides it (a wrapper around another transcript forwards it).
    #[inline(always)]
    fn observe_draw(&mut self, _field: DrawField, _elements: usize) {}
}

/// Grinding bits for a challenge site of interactive loss `loss` over K:
/// `grind_bits_for_loss(L, |K| = 2^128, 128)` = ceil(log2 L) (fiat-shamir.md).
pub fn grind_bits(loss: u64) -> u32 {
    jolt_transcript::grind_bits_for_loss(loss, <K as ChallengeCodec>::CHALLENGE_SET_SIZE, 128)
        .expect("attainable grinding")
}

// ---------------------------------------------------------------------------------------------
// Sumcheck rounds (README 5.0): per round the prover sends (c0, c2, ..., cd), the coefficients of
// s(X) without the linear one; c1 follows from s(0) + s(1) = claim. In characteristic 2,
// s(0) + s(1) = c1 + c2 + ... + cd.
// ---------------------------------------------------------------------------------------------

/// s(x) from (c0, c2..cd) and the running claim.
pub fn compressed_eval(c0: K, rest: &[K], claim: K, x: K) -> K {
    let c1 = rest.iter().fold(claim, |acc, &c| acc + c);
    let mut acc = zero();
    for &c in rest.iter().rev() {
        acc = acc * x + c;
    }
    acc = acc * x + c1;
    acc * x + c0
}

/// Evaluate a polynomial in coefficient form.
pub fn poly_eval(coeffs: &[K], x: K) -> K {
    coeffs.iter().rev().fold(zero(), |acc, &c| acc * x + c)
}

/// Prover: send round polynomial `coeffs` = (c0, c1, ..., cd) in compressed form, grind, and
/// return the round challenge. `coeffs.len()` must be degree + 1 (pad with zeros).
pub fn prove_round<P: ProverTr + ?Sized>(tr: &mut P, coeffs: &[K], grind: u32) -> K {
    debug_assert!(coeffs.len() >= 2);
    let mut msg = Vec::with_capacity(coeffs.len() - 1);
    msg.push(coeffs[0]);
    msg.extend_from_slice(&coeffs[2..]);
    prove_compressed_round(tr, &msg, grind)
}

/// Send the coefficients c0, c2, …, cd when the prover computes the compressed message directly.
pub(crate) fn prove_compressed_round<P: ProverTr + ?Sized>(tr: &mut P, msg: &[K], grind: u32) -> K {
    tr.send(msg);
    tr.grind(grind);
    tr.challenge()
}

/// Verifier: read one compressed round of `degree`, check grinding, sample the challenge, and
/// return (challenge, new claim).
pub fn verify_round<V: VerifierTr + ?Sized>(tr: &mut V, claim: K, degree: usize, grind: u32) -> Result<(K, K)> {
    let msg = tr.recv(degree)?;
    tr.check_grind(grind)?;
    let r = tr.challenge();
    Ok((r, compressed_eval(msg[0], &msg[1..], claim, r)))
}

/// Verifier: `rounds` rounds of a degree-`degree` sumcheck. Returns (point, final claim).
pub fn verify_rounds<V: VerifierTr + ?Sized>(
    tr: &mut V,
    mut claim: K,
    rounds: usize,
    degree: usize,
    grind: u32,
) -> Result<(Vec<K>, K)> {
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let (r, c) = verify_round(tr, claim, degree, grind)?;
        point.push(r);
        claim = c;
    }
    Ok((point, claim))
}

/// Gruen / Dao-Thaler split-eq round: s(X) = pi * eq(tau, X) * q(X) with eq(tau, X) = (1 + tau) + X.
/// Given the running claim, pi, tau and q's coefficients except q1 (`q0`, then `q_hi` = q2..),
/// returns s's full coefficients (degree deg q + 1). Prover-only: divides by pi and tau, which are
/// nonzero except with probability ~2^-128 per factor; the prover reports `Error::Witness` then.
pub fn gruen_coeffs(claim: K, pi: K, tau: K, q0: K, q_hi: &[K]) -> Result<Vec<K>> {
    use jolt_algebra::Field;
    if pi == zero() {
        return Err(Error::Witness("zero eq prefix"));
    }
    let at_one_inv = (pi * tau).inverse().ok_or(Error::Witness("zero tau"))?;
    let at_zero = pi * (one() + tau);
    // claim = at_zero * q(0) + pi * tau * q(1).
    let q_at_one = (claim + at_zero * q0) * at_one_inv;
    let q1 = q_hi.iter().fold(q_at_one + q0, |acc, &c| acc + c);
    let mut s = Vec::with_capacity(q_hi.len() + 3);
    let mut carry = zero();
    for qi in [q0, q1].into_iter().chain(q_hi.iter().copied()) {
        s.push(carry + at_zero * qi);
        carry = pi * qi;
    }
    s.push(carry);
    Ok(s)
}

/// eq(tau, r) for one variable: 1 + tau + r in characteristic 2.
#[inline]
pub fn eq1(tau: K, r: K) -> K {
    one() + tau + r
}

/// Dense multilinear evaluation (test oracle): table indexed low variable first.
pub fn mle(table: &[K], point: &[K]) -> K {
    assert_eq!(table.len(), 1 << point.len());
    let mut t = table.to_vec();
    for &r in point {
        let half = t.len() / 2;
        for j in 0..half {
            t[j] = t[2 * j] + r * (t[2 * j] + t[2 * j + 1]);
        }
        t.truncate(half);
    }
    t[0]
}

/// The Boolean point of index `x` over `bits` variables, low bit first.
pub fn bits_point(x: usize, bits: usize) -> Vec<K> {
    (0..bits).map(|i| K::from_raw(((x >> i) & 1) as u128)).collect()
}

/// Deterministic test randomness (xorshift), for oracles and mutation tests only.
pub struct TestRng(pub u64);
impl TestRng {
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }
    pub fn k(&mut self) -> K {
        K::from_raw(((self.next_u64() as u128) << 64) | self.next_u64() as u128)
    }
    pub fn ks(&mut self, n: usize) -> Vec<K> {
        (0..n).map(|_| self.k()).collect()
    }
}

/// jolt-transcript adapters (README 8): K elements travel as 16-byte LE raw coefficient words.
/// Domain-separation labels: public constants absorbed by both sides (not part of the NARG string).
pub trait Labeled {
    fn label(&mut self, bytes: &[u8]);
}

impl<T: jolt_transcript::Transcript> Labeled for jt::P<T> {
    fn label(&mut self, bytes: &[u8]) {
        self.0.append_bytes(bytes);
    }
}

impl<T: jolt_transcript::Transcript> Labeled for jt::V<T> {
    fn label(&mut self, bytes: &[u8]) {
        self.0.append_bytes(bytes);
    }
}

// The F_p codec: F_p (fpcheck's zerocheck field) messages travel as K words holding the canonical residue (the
// verifier rejects a word >= p), and F_p challenges are K challenges rejection-sampled into [0, p).
use crate::subprotocols::fpcheck::field::Fp;

#[inline]
fn to_k(v: Fp) -> K {
    K::from_raw(crate::subprotocols::fpcheck::field::canon(v))
}

#[inline]
fn from_k(k: K) -> Option<Fp> {
    let raw = k.to_raw();
    (raw < crate::subprotocols::fpcheck::field::P).then(|| crate::subprotocols::fpcheck::field::fp_u(raw))
}

/// Prover side of the F_p codec, on any K transcript.
pub trait FpProver {
    /// Send F_p elements: one 16-byte word each, the canonical residue.
    fn send_fp(&mut self, v: &[Fp]);
    /// One uniform F_p challenge: K challenges until one is below p (each K challenge is a uniform
    /// 128-bit word, so the result is exactly uniform on F_p; a draw is rejected with probability
    /// C/2^128 < 2^-96).
    fn challenge_fp(&mut self) -> Fp;
    /// n uniform F_p challenges from one squeeze of n K challenges, each rejected entry redrawn
    /// alone, in order.
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp>;
}

impl<T: ProverTr + ?Sized> FpProver for T {
    fn send_fp(&mut self, v: &[Fp]) {
        let ks: Vec<K> = v.iter().map(|&x| to_k(x)).collect();
        self.send(&ks);
    }
    fn challenge_fp(&mut self) -> Fp {
        loop {
            if let Some(v) = from_k(self.challenge()) {
                return v;
            }
        }
    }
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp> {
        let ks = self.challenges(n);
        ks.into_iter().map(|k| from_k(k).unwrap_or_else(|| self.challenge_fp())).collect()
    }
}

/// Verifier side of the F_p codec.
pub trait FpVerifier {
    /// Read n F_p elements; a word ≥ p is a malformed proof.
    fn recv_fp(&mut self, n: usize) -> Result<Vec<Fp>>;
    fn challenge_fp(&mut self) -> Fp;
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp>;
}

impl<T: VerifierTr + ?Sized> FpVerifier for T {
    fn recv_fp(&mut self, n: usize) -> Result<Vec<Fp>> {
        self.recv(n)?.into_iter().map(|k| from_k(k).ok_or(Error::Decode("non-canonical F_p element"))).collect()
    }
    fn challenge_fp(&mut self) -> Fp {
        loop {
            self.observe_draw(DrawField::Fp, 1);
            if let Some(v) = from_k(self.challenge()) {
                return v;
            }
        }
    }
    fn challenges_fp(&mut self, n: usize) -> Vec<Fp> {
        if n > 0 {
            self.observe_draw(DrawField::Fp, n);
        }
        let ks = self.challenges(n);
        ks.into_iter().map(|k| from_k(k).unwrap_or_else(|| self.challenge_fp())).collect()
    }
}

pub mod jt {
    use super::{Error, ProverTr, Result, VerifierTr, K};
    use jolt_transcript::{FieldTranscript, ProverTranscript, VerifierTranscript};

    /// A transcript's identity in this process (a counter), so that data authenticated on one transcript is not
    /// taken on another (`pcs::channel::Absorbed`). It is not part of the transcript: nothing absorbs or writes it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ChannelId(u64);

    impl ChannelId {
        fn fresh() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            ChannelId(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
        }
    }

    /// The prover's transcript and its identity.
    pub struct P<T>(pub T, ChannelId);
    /// The verifier's transcript and its identity.
    pub struct V<T>(pub T, ChannelId);

    impl<T> P<T> {
        /// `transcript` with a fresh identity.
        pub fn new(transcript: T) -> Self {
            P(transcript, ChannelId::fresh())
        }
        pub fn id(&self) -> ChannelId {
            self.1
        }
    }

    impl<T> V<T> {
        /// `transcript` with a fresh identity.
        pub fn new(transcript: T) -> Self {
            V(transcript, ChannelId::fresh())
        }
        pub fn id(&self) -> ChannelId {
            self.1
        }
    }

    impl<T: ProverTranscript + FieldTranscript<K>> ProverTr for P<T> {
        fn send(&mut self, v: &[K]) {
            for x in v {
                self.0.send(&x.to_raw().to_le_bytes());
            }
        }
        fn challenge(&mut self) -> K {
            FieldTranscript::<K>::challenge(&mut self.0).expect("challenge")
        }
        fn challenges(&mut self, n: usize) -> Vec<K> {
            if n == 0 {
                return Vec::new();
            }
            self.0.challenge_vector(n).expect("challenge vector")
        }
        fn grind(&mut self, bits: u32) {
            self.0.grind(bits).expect("grind");
        }
    }

    impl<T: VerifierTranscript + FieldTranscript<K>> VerifierTr for V<T> {
        fn recv(&mut self, n: usize) -> Result<Vec<K>> {
            (0..n)
                .map(|_| {
                    self.0
                        .prover_message::<[u8; 16]>()
                        .map(|b| K::from_raw(u128::from_le_bytes(b)))
                        .map_err(|_| Error::Decode("field element"))
                })
                .collect()
        }
        fn challenge(&mut self) -> K {
            FieldTranscript::<K>::challenge(&mut self.0).expect("challenge")
        }
        fn challenges(&mut self, n: usize) -> Vec<K> {
            if n == 0 {
                return Vec::new();
            }
            self.0.challenge_vector(n).expect("challenge vector")
        }
        fn check_grind(&mut self, bits: u32) -> Result<()> {
            self.0.check_grind(bits).map_err(|_| Error::Reject("grind"))
        }
    }

    /// The proof transcript's session tag (J13.1 item 1).
    pub const SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/jolt/3");

    /// The session tag of the precommitments' own OOD transcripts (WHIR's and flock's precommitted slots), distinct
    /// from [`SESSION`] so that a precommitment's OOD points never coincide with a proof transcript's challenges.
    pub const PRECOMMITMENT_SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/jolt/precommitment/1");

    /// The session tag of the M lane (J13.1): the M block's own transcript instance, seeded by σ_M from the main
    /// transcript after the trace commitment and joined back by its digest δ_M before DL-B.
    pub const M_LANE_SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/piop/m-lane");

    /// The main transcript's label before σ_M (the fork, the frontend's first step).
    pub const M_LANE_FORK: &[u8] = b"magnetar/piop/m-lane/fork";
    /// The lane's label before δ_M, after the M block's last message.
    pub const M_LANE_DIGEST: &[u8] = b"magnetar/piop/m-lane/digest";
    /// The main transcript's label before δ_M is sent (the join, after DL-A).
    pub const M_LANE_JOIN: &[u8] = b"magnetar/piop/m-lane/join";

    /// The session tag of the Trees M lane (J13.1): Trees M and the pair table's tree on a transcript instance of their
    /// own, seeded by σ_TM from the main transcript after DL-B and joined back by its digest δ_TM before Mosaic.
    pub const TREES_M_LANE_SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/piop/trees-m-lane");

    /// The main transcript's label before σ_TM (the fork: right after DL-B's last site, κ_4, or after e_P with a pair
    /// table).
    pub const TREES_M_LANE_FORK: &[u8] = b"magnetar/piop/trees-m-lane/fork";
    /// The Trees M lane's label before δ_TM, after the last tree's leaf values.
    pub const TREES_M_LANE_DIGEST: &[u8] = b"magnetar/piop/trees-m-lane/digest";
    /// The main transcript's label before δ_TM is sent (the join, after Shout, before Mosaic's α).
    pub const TREES_M_LANE_JOIN: &[u8] = b"magnetar/piop/trees-m-lane/join";

    /// The session tag of the ML-DSA lane (specs/nullstar/mldsa.md V12.5): the linked ML-DSA batch on a transcript
    /// instance of its own, seeded by σ_V from the main transcript at the frontend's start and joined back by its
    /// digest δ_V before Mosaic.
    pub const MLDSA_LANE_SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/piop/mldsa-lane");
    /// The main transcript's label before σ_V, followed by the lane's b as one byte.
    pub const MLDSA_LANE_FORK: &[u8] = b"magnetar/piop/mldsa-lane/fork";
    /// The lane's label before δ_V, after the values t and o and before W's opening.
    pub const MLDSA_LANE_DIGEST: &[u8] = b"magnetar/piop/mldsa-lane/digest";
    /// The main transcript's label before δ_V is sent (the join, after Shout, before Mosaic's α).
    pub const MLDSA_LANE_JOIN: &[u8] = b"magnetar/piop/mldsa-lane/join";

    /// The K elements of each lane's seed and digest: σ_M, δ_M, σ_TM, δ_TM.
    pub const M_LANE_ELEMENTS: usize = 4;

    /// A lane's seed or digest as bytes: element i at bytes 16i..16i + 15, little-endian raw coefficients (as in the
    /// NARG). Both lanes encode theirs so.
    pub fn m_lane_bytes(elements: &[K]) -> [u8; 64] {
        assert_eq!(elements.len(), M_LANE_ELEMENTS, "a lane's seed and digest have four elements");
        let mut out = [0u8; 64];
        for (chunk, x) in out.chunks_exact_mut(16).zip(elements) {
            chunk.copy_from_slice(&x.to_raw().to_le_bytes());
        }
        out
    }

    /// A lane's prover transcript: its session tag, then its seed (64 bytes) as the instance, framed once, as
    /// [`prover`] frames the statement.
    pub(crate) fn lane_prover(session: &[u8; 32], seed: &[u8; 64]) -> P<ProverState> {
        crate::pow::install();
        P::new(jolt_transcript::prover_transcript::<jolt_transcript::Keccak>(session, &Unframed(seed)))
    }

    /// The verifier's side of [`lane_prover`], over the lane's NARG string.
    pub(crate) fn lane_verifier<'a>(session: &[u8; 32], seed: &[u8; 64], narg: &'a [u8]) -> V<VerifierState<'a>> {
        V::new(jolt_transcript::verifier_transcript::<jolt_transcript::Keccak>(session, &Unframed(seed), narg))
    }

    /// The M lane's prover transcript: [`M_LANE_SESSION`], then σ_M.
    pub fn m_lane_prover(seed: &[u8; 64]) -> P<ProverState> {
        lane_prover(&M_LANE_SESSION, seed)
    }

    /// The verifier's side of [`m_lane_prover`], over the lane's NARG string.
    pub fn m_lane_verifier<'a>(seed: &[u8; 64], narg: &'a [u8]) -> V<VerifierState<'a>> {
        lane_verifier(&M_LANE_SESSION, seed, narg)
    }

    /// The Trees M lane's prover transcript: [`TREES_M_LANE_SESSION`], then σ_TM.
    pub fn trees_m_lane_prover(seed: &[u8; 64]) -> P<ProverState> {
        lane_prover(&TREES_M_LANE_SESSION, seed)
    }

    /// The verifier's side of [`trees_m_lane_prover`], over the lane's NARG string.
    pub fn trees_m_lane_verifier<'a>(seed: &[u8; 64], narg: &'a [u8]) -> V<VerifierState<'a>> {
        lane_verifier(&TREES_M_LANE_SESSION, seed, narg)
    }

    /// The ML-DSA lane's prover transcript: [`MLDSA_LANE_SESSION`], then σ_V.
    pub fn mldsa_lane_prover(seed: &[u8; 64]) -> P<ProverState> {
        lane_prover(&MLDSA_LANE_SESSION, seed)
    }

    /// The verifier's side of [`mldsa_lane_prover`], over the lane's NARG string.
    pub fn mldsa_lane_verifier<'a>(seed: &[u8; 64], narg: &'a [u8]) -> V<VerifierState<'a>> {
        lane_verifier(&MLDSA_LANE_SESSION, seed, narg)
    }

    pub type ProverState = jolt_transcript::ProverState<jolt_transcript::Keccak>;
    pub type VerifierState<'a> = jolt_transcript::VerifierState<'a, jolt_transcript::Keccak>;

    /// The statement bytes as they are: the instance encoding (`jolt_transcript`'s `Instance`) frames them once, as
    /// J13.1 item 1 specifies.
    struct Unframed<'a>(&'a [u8]);

    impl jolt_transcript::Encoding for Unframed<'_> {
        fn encode(&self) -> impl AsRef<[u8]> {
            self.0
        }
    }

    /// A prover transcript: [`SESSION`], then the statement framed once (a u64 LE length and its bytes, J13.1 item 1).
    /// A proof's instance is the 32-byte statement digest (J4.3).
    pub fn prover(statement: &[u8]) -> P<ProverState> {
        // Every prover-side proof of work of this process uses BitZ's fast nonce search (same bytes).
        crate::pow::install();
        P::new(jolt_transcript::prover_transcript::<jolt_transcript::Keccak>(&SESSION, &Unframed(statement)))
    }
    /// The verifier's side of [`prover`].
    pub fn verifier<'a>(statement: &[u8], narg: &'a [u8]) -> V<VerifierState<'a>> {
        V::new(jolt_transcript::verifier_transcript::<jolt_transcript::Keccak>(&SESSION, &Unframed(statement), narg))
    }

    /// A precommitment's OOD transcript over `domain` ([`PRECOMMITMENT_SESSION`]; the domain framed twice, by
    /// `BytesMsg` and by the instance). A verifier transcript over an empty NARG string squeezes the same points as a
    /// prover's, without the prover's OS-seeded RNG.
    pub fn precommitment(domain: &[u8]) -> V<VerifierState<'static>> {
        V::new(jolt_transcript::verifier_transcript::<jolt_transcript::Keccak>(
            &PRECOMMITMENT_SESSION,
            &jolt_transcript::BytesMsg(domain),
            &[],
        ))
    }
    impl P<ProverState> {
        pub fn narg(&self) -> &[u8] {
            ProverTranscript::narg_string(&self.0)
        }
    }
    impl<'a> V<VerifierState<'a>> {
        pub fn finish(self) -> Result<()> {
            self.0.check_eof().map_err(|_| Error::Decode("trailing bytes"))
        }
    }
}
