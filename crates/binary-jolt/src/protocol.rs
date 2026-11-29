//! Shared protocol plumbing for the binary-jolt reductions (specs/binary-jolt sections 5.0 and 8).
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
    Committed(crate::columns::Component),
    /// A virtual polynomial owned by a later stage (README 5.1 step 5).
    Virtual(Segment),
}

/// Virtual polynomials whose claims are discharged by a later stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Segment {
    /// virtual.rom0 / rom1 / rom2 blocks (128, 64, 2 columns), owned by Shout.
    Rom0,
    Rom1,
    Rom2,
    Rv1,
    Rv2,
    Wv,
    Rx,
    Ly,
    /// RAM read value (64 wide), owned by RAM Twist.
    RamRv,
    NextPc,
    NextCause,
    NextHalt,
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
    /// kind 1 (J4 skeleton, J4.0; specs/binary-jolt/jolt/J9-program.md J9.1): the next state's high PC
    /// bits (virtual block `next.pc_hi`), owned by Next.
    NextPcHi,
    /// kind 1 (J6.3): the virtual-defined access kinds acc_ld = memory_access·rom.ld and
    /// acc_st = memory_access·rom.store, owned by DL-A. Not z blocks: only RAM Twist's step 1 claims them.
    AccLd,
    AccSt,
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
    /// F_p (fpcheck's field), drawn by `fpcheck::field::FpVerifier` from K challenges.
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

    /// Observer hook for J13.3's census (J4l's recorder; J4 plan Appendix A, J4l review M1). The F_p codec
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
    tr.send(&msg);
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
    let pi_inv = pi.inverse().ok_or(Error::Witness("zero eq prefix"))?;
    let tau_inv = tau.inverse().ok_or(Error::Witness("zero tau"))?;
    // claim = pi * ((1+tau) q(0) + tau q(1))  =>  q(1) = (claim/pi + (1+tau) q0) / tau.
    let q1_val = (claim * pi_inv + (one() + tau) * q0) * tau_inv;
    let q1 = q_hi.iter().fold(q1_val + q0, |acc, &c| acc + c);
    let mut q = Vec::with_capacity(q_hi.len() + 2);
    q.push(q0);
    q.push(q1);
    q.extend_from_slice(q_hi);
    // s = pi * ((1+tau) + X) * q
    let a = one() + tau;
    let mut s = vec![zero(); q.len() + 1];
    for (i, &qi) in q.iter().enumerate() {
        s[i] += pi * a * qi;
        s[i + 1] += pi * qi;
    }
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

    /// The session tag (README 8 item 1): the RV64IMAC separator (rv64m.md M12, bumped by bitz.md M12′ with stage 5b's new
    /// transcript and by the RV64IMAC protocol with the RV64IMAC shape: the halfword table, Shout's 16 address rounds and the
    /// register Twist's 6).
    pub const SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/rv64imac/1");

    /// The Jolt mode's session tag (specs/binary-jolt/jolt/J13-fs.md J13.1 item 1; J4 skeleton): kind 0 and
    /// kind 1 alike. The instance after it is the 32-byte statement digest (kind 1, J4.3) or the RV64IMAC protocol's statement under
    /// the Jolt-mode identity (kind 0).
    pub const JOLT_SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"magnetar/jolt/1");

    pub type ProverState = jolt_transcript::ProverState<jolt_transcript::Keccak>;
    pub type VerifierState<'a> = jolt_transcript::VerifierState<'a, jolt_transcript::Keccak>;

    pub fn prover(statement: &[u8]) -> P<ProverState> {
        // Every prover-side proof of work of this process uses BitZ's fast nonce search (same bytes).
        crate::bitz::grind::install();
        P::new(jolt_transcript::prover_transcript::<jolt_transcript::Keccak>(
            &SESSION,
            &jolt_transcript::BytesMsg(statement),
        ))
    }
    pub fn verifier<'a>(statement: &[u8], narg: &'a [u8]) -> V<VerifierState<'a>> {
        V::new(jolt_transcript::verifier_transcript::<jolt_transcript::Keccak>(
            &SESSION,
            &jolt_transcript::BytesMsg(statement),
            narg,
        ))
    }
    /// The statement bytes as they are: the instance encoding (`jolt_transcript`'s `Instance`) frames them once, as
    /// J13.1 item 1 specifies (J4s review: the RV64IMAC protocol's `BytesMsg` statement is framed twice, once by `BytesMsg`
    /// and again by the instance; the RV64IMAC protocol keeps that, the Jolt mode does not).
    struct Unframed<'a>(&'a [u8]);

    impl jolt_transcript::Encoding for Unframed<'_> {
        fn encode(&self) -> impl AsRef<[u8]> {
            self.0
        }
    }

    /// A Jolt-mode prover transcript: [`JOLT_SESSION`], then the statement framed once (a u64 LE length and its bytes, J13.1
    /// item 1): the 32-byte statement digest in kind 1 (J4.3), the RV64IMAC protocol's statement under the Jolt-mode identity in kind 0.
    pub fn jolt_prover(statement: &[u8]) -> P<ProverState> {
        crate::bitz::grind::install();
        P::new(jolt_transcript::prover_transcript::<jolt_transcript::Keccak>(&JOLT_SESSION, &Unframed(statement)))
    }
    /// The verifier's side of [`jolt_prover`].
    pub fn jolt_verifier<'a>(statement: &[u8], narg: &'a [u8]) -> V<VerifierState<'a>> {
        V::new(jolt_transcript::verifier_transcript::<jolt_transcript::Keccak>(&JOLT_SESSION, &Unframed(statement), narg))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gruen_matches_direct_product() {
        let mut rng = TestRng(7);
        let (pi, tau) = (rng.k(), rng.k());
        let q = rng.ks(3);
        let claim = pi * (eq1(tau, zero()) * poly_eval(&q, zero()) + eq1(tau, one()) * poly_eval(&q, one()));
        let coeffs = gruen_coeffs(claim, pi, tau, q[0], &q[2..]).unwrap();
        for _ in 0..4 {
            let x = rng.k();
            assert_eq!(poly_eval(&coeffs, x), pi * eq1(tau, x) * poly_eval(&q, x));
        }
        assert_eq!(poly_eval(&coeffs, zero()) + poly_eval(&coeffs, one()), claim);
    }

    #[test]
    fn grind_bits_match_ledger() {
        assert_eq!(grind_bits(1), 0);
        assert_eq!(grind_bits(2), 1);
        assert_eq!(grind_bits(3), 2);
        assert_eq!(grind_bits(5), 3);
        assert_eq!(grind_bits(22 + 13), 6);
    }

    #[test]
    fn rounds_roundtrip_and_reject_tamper() {
        // A degree-2 sumcheck of sum_x f(x) g(x) over 3 variables, against a dense oracle.
        let mut rng = TestRng(11);
        let f = rng.ks(8);
        let g = rng.ks(8);
        let claim0: K = f.iter().zip(&g).fold(zero(), |a, (&x, &y)| a + x * y);
        let mut p = jt::prover(b"test");
        let (mut ff, mut gg) = (f.clone(), g.clone());
        let mut rs = Vec::new();
        for _ in 0..3 {
            let h = ff.len() / 2;
            let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
            for j in 0..h {
                let (a0, a1, b0, b1) = (ff[2 * j], ff[2 * j + 1], gg[2 * j], gg[2 * j + 1]);
                c0 += a0 * b0;
                c2 += (a0 + a1) * (b0 + b1);
                c1 += a0 * (b0 + b1) + (a0 + a1) * b0;
            }
            let r = prove_round(&mut p, &[c0, c1, c2], 1);
            rs.push(r);
            for j in 0..h {
                ff[j] = ff[2 * j] + r * (ff[2 * j] + ff[2 * j + 1]);
                gg[j] = gg[2 * j] + r * (gg[2 * j] + gg[2 * j + 1]);
            }
            ff.truncate(h);
            gg.truncate(h);
        }
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"test", &narg);
        let (pt, fin) = verify_rounds(&mut v, claim0, 3, 2, 1).unwrap();
        assert_eq!(pt, rs);
        assert_eq!(fin, mle(&f, &pt) * mle(&g, &pt));
        v.finish().unwrap();
        // Flip one byte of the first message: the final check must fail.
        let mut bad = narg.clone();
        bad[0] ^= 1;
        let mut v = jt::verifier(b"test", &bad);
        let ok = match verify_rounds(&mut v, claim0, 3, 2, 1) {
            Ok((pt, fin)) => fin == mle(&f, &pt) * mle(&g, &pt),
            Err(_) => false,
        };
        assert!(!ok);
        // A different statement gives different challenges.
        let mut v = jt::verifier(b"other", &narg);
        let ok = match verify_rounds(&mut v, claim0, 3, 2, 1) {
            Ok((pt, fin)) => fin == mle(&f, &pt) * mle(&g, &pt),
            Err(_) => false,
        };
        assert!(!ok);
    }
}
