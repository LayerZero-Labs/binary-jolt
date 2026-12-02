//! RAM Twist Jolt (J6.5): the transcript, the verifier and a dense reference prover. The reference
//! prover defines the bytes; the sparse prover (J6.5's obligations, `crate::subprotocols::twist::ram`) must send the same.
//!
//! Inputs, in this order (`Pool::take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE])`): ramrv at the load
//! Router's point (ρ1_o ‖ ρ1_t) and at the store Router's (ρ2_o ‖ ρ2_t); points are (6 word variables, n cycle
//! variables). K = 2^L words, RA(k, t) = eq(k, ramaddr(t)), Val(k, o, t) = M0(k, o) + Σ_{t′<t} RA(k, t′)·Inc(o, t′).
//!
//! Step 1, read checking and regions (J6.3). Grinding of ⌈log2(n + 1)⌉ bits, then ρ_z ∈ K^n and γ ∈ K^4 (one run of
//! loss n + 1). One sumcheck proves γ_1 v_1 + γ_2 v_2 = Σ_{k,t} RA(k, t)·[γ_1 eq(ρ1_t, t) Val_ρ1(k, t) +
//! γ_2 eq(ρ2_t, t) Val_ρ2(k, t) + eq(ρ_z, t)·(γ_3 acc_ld(t) F_ld(k) + γ_4 acc_st(t) F_st(k))]: n cycle rounds
//! (degree 3), then L address rounds (degree 2), ending at (r_t, r_k). The prover sends Val_ρ1(r_k, r_t),
//! Val_ρ2(r_k, r_t), RA(r_k, r_t), acc_ld(r_t), acc_st(r_t), then the M0 terms' values point by point: at ρ1_o every
//! term's (AdU, AdT, Img; In sends nothing), then at ρ2_o (U1, T1, I1, U2, T2, I2: the round-7 pin of J6.5, the frozen
//! `M0Term` contract).
//!
//! Step 2, Val evaluation and final RAM (J6.4). Grinding of ⌈log2(v + 7)⌉ bits, then (r_f, r_o) ∈ K^(v+6) and
//! β ∈ K^3 (one run of loss v + 7). One sumcheck over t′ (n rounds, degree 3) proves
//! Σ_q β_q (Val_q(r_k, r_t) - M̃0_q(r_k)) + β_f D̃(r_f, r_o) = Σ_{t′} [LT(t′, r_t)·RA(r_k, t′)·Σ_q β_q Inc_ν_q(t′) +
//! β_f·RA((r_f ‖ c), t′)·Inc_r_o(t′)], ending at r′. The prover sends RA(r_k, r′), RA((r_f ‖ c), r′), then
//! Inc(ρ1_o ‖ r′), Inc(ρ2_o ‖ r′), Inc(r_o ‖ r′).
//!
//! Outputs ([`Claims`], in production order): the M0 terms' claims (U's two Mosaic claims, the trusted-advice and
//! image slot claims), Inc_ram at (ρ1_o ‖ r′), (ρ2_o ‖ r′), (r_o ‖ r′), the DL-A claims acc_ld(r_t), acc_st(r_t),
//! and the address claims on the ramaddr bits: RA(r_t) and RA(r′) at ρ = r_k (merged), RA(r′) at ρ = (r_f ‖ c).

use super::final_ram::OutputBlock;
use super::m0::M0Term;
use super::masks::Masks;
use crate::zkvm::columns::Component;
use crate::field::eq::eq_eval;
use crate::protocol::{
    grind_bits, prove_round, verify_rounds, zero, Claim, EqAddrClaim, Error, Poly, ProverTr, Result, Segment,
    VerifierTr, K,
};
use crate::subprotocols::twist::{lt_eval, WORD_VARS};
use crate::zkvm::prover::types::Claims;

/// Losses of the rounds (the RV64IMAC protocol's, fiat-shamir.md 5.7): cycle rounds 3, address rounds 2, Val rounds 3.
pub(crate) const CYCLE_LOSS: u64 = 3;
pub(crate) const ADDRESS_LOSS: u64 = 2;
pub(crate) const VAL_LOSS: u64 = 3;

// Test-only mutations (a forgery test must fail when its constraint is removed from both sides): bit 0 drops the
// region terms (γ_3 = γ_4 = 0), bit 1 the final-RAM term (β_f = 0); bit 2 makes the reference prover send a
// compensated (Val_ρ1, Val_ρ2) pair (review m6).
#[cfg(test)]
thread_local!(static MUTATE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) });
#[cfg(test)]
fn mutated(bit: u8) -> bool {
    MUTATE.with(|m| m.get() >> bit & 1 == 1)
}
#[cfg(not(test))]
fn mutated(_bit: u8) -> bool {
    false
}
/// The batching coefficients after the test-only mutations: (γ, β).
pub(crate) fn knobs(mut g: Vec<K>, mut b: Vec<K>) -> (Vec<K>, Vec<K>) {
    if mutated(0) {
        (g[2], g[3]) = (zero(), zero());
    }
    if mutated(1) {
        b[2] = zero();
    }
    (g, b)
}

/// The public part both sides use: the ramaddr bits' z columns (L of them), the masks, the output block and the M0
/// terms (In first; then AdU, AdT, Img when present).
pub struct Twist1<'a> {
    pub bits: &'a [usize],
    pub masks: &'a Masks,
    pub output: &'a OutputBlock,
    pub terms: &'a [&'a dyn M0Term],
}

/// The prover's per-cycle columns: ramaddr (window index, below 2^L <= 2^32, as `TraceColumns::ramaddr`), Inc_ram (the XOR increment), acc_ld and acc_st; and M0's
/// nonzero words (window index, value), the whole initial memory.
pub struct Trace1<'a> {
    pub addr: &'a [u32],
    pub inc: &'a [u64],
    pub acc_ld: &'a [bool],
    pub acc_st: &'a [bool],
    pub m0: &'a [(u64, u64)],
    /// The prover's M0 term sources, one per public term of [`Twist1::terms`] in the same order (review M2: the
    /// public terms are the verifier's and cannot produce the values a sending term sends). A term that sends
    /// nothing may be its public term itself; its `prover_values` is never called.
    pub terms: &'a [&'a dyn M0Term],
}

/// The input claims' points (ρ1_o, ρ1_t, ρ2_o, ρ2_t) and values.
pub(crate) fn parse(inputs: &[Claim]) -> Result<([&[K]; 4], [K; 2])> {
    let ok = inputs.len() == 2
        && inputs.iter().all(|c| c.poly == Poly::Virtual(Segment::RamRv))
        && inputs[0].point.len() > WORD_VARS
        && inputs[1].point.len() == inputs[0].point.len();
    if !ok {
        return Err(Error::Reject("guest RAM Twist input claims"));
    }
    let (o1, t1) = inputs[0].point.split_at(WORD_VARS);
    let (o2, t2) = inputs[1].point.split_at(WORD_VARS);
    Ok(([o1, t1, o2, t2], [inputs[0].value, inputs[1].value]))
}

impl Twist1<'_> {
    fn l(&self) -> usize {
        self.bits.len()
    }

    /// The final-RAM claim's address point (r_f ‖ c).
    pub(crate) fn final_point(&self, r_f: &[K]) -> Vec<K> {
        self.output.point(r_f, self.l() as u32)
    }

    /// Shapes both sides check before the transcript: L in [1, 32], the output block inside 2^L words.
    pub(crate) fn check_shape(&self) -> bool {
        let (l, v) = (self.l(), self.output.v as usize);
        (1..=32).contains(&l) && v <= l && (self.output.c + 1) << v <= 1u64 << l
    }

    /// The claims of the step-1 values, the step-2 values and the M0 terms, in production order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn output(&self, pts: [&[K]; 4], s1: &Step1, terms: Claims, r_f: &[K], r_o: &[K], r_val: &[K], s2: &[K]) -> Claims {
        let [rho1_o, _, rho2_o, _] = pts;
        let inc = |nu: &[K], value: K| Claim { poly: Poly::Committed(Component::IncRam), point: [nu, r_val].concat(), value };
        let acc = |seg: Segment, value: K| Claim { poly: Poly::Virtual(seg), point: s1.r_t.clone(), value };
        let addr = |rho: &[K], point: &[K], value: K| EqAddrClaim {
            bits: self.bits.to_vec(),
            rho: rho.to_vec(),
            point: point.to_vec(),
            value,
        };
        let mut out = terms;
        out.claims.extend([
            inc(rho1_o, s2[2]),
            inc(rho2_o, s2[3]),
            inc(r_o, s2[4]),
            acc(Segment::AccLd, s1.sent[3]),
            acc(Segment::AccSt, s1.sent[4]),
        ]);
        out.addr.extend([
            addr(&s1.r_k, &s1.r_t, s1.sent[2]),
            addr(&s1.r_k, r_val, s2[0]),
            addr(&self.final_point(r_f), r_val, s2[1]),
        ]);
        out
    }

    /// Both sides: M̃0 at (ν_1, r_k) and (ν_2, r_k) from the terms and their sent values (point by point: every
    /// term's values at ν_1, then at ν_2), and the terms' claims in that order (each claim list keeps ν_1 before ν_2).
    pub(crate) fn m0_terms(&self, nus: [&[K]; 2], r_k: &[K], sent: &[K]) -> Result<([K; 2], Claims)> {
        let (mut m0, mut claims, mut at) = ([zero(); 2], Claims::default(), 0);
        for (q, nu) in nus.iter().enumerate() {
            for term in self.terms {
                let w = term.sent_per_point();
                let s = sent.get(at..at + w).ok_or(Error::Reject("M0 term values"))?;
                at += w;
                let (v, c) = term.term(nu, r_k, s)?;
                m0[q] += v;
                claims.claims.extend(c.claims);
                claims.addr.extend(c.addr);
                claims.slots.program.extend(c.slots.program);
                claims.slots.trusted.extend(c.slots.trusted);
            }
        }
        if at != sent.len() {
            return Err(Error::Reject("M0 term values"));
        }
        Ok((m0, claims))
    }

    /// The prover's values at (ν, r_k), term by term, from the trace's prover-side sources: each must send what its
    /// public term sends, and only a sending term is asked for values.
    pub(crate) fn prover_values(&self, trace: &Trace1, nu: &[K], r_k: &[K]) -> Result<Vec<K>> {
        if trace.terms.len() != self.terms.len() {
            return Err(Error::Witness("M0 terms: one prover source per public term"));
        }
        let mut out = Vec::new();
        for (public, source) in self.terms.iter().zip(trace.terms) {
            let w = public.sent_per_point();
            if source.sent_per_point() != w {
                return Err(Error::Witness("M0 terms: a prover source sends another count than its public term"));
            }
            if w > 0 {
                let s = source.prover_values(nu, r_k);
                if s.len() != w {
                    return Err(Error::Witness("M0 term values"));
                }
                out.extend(s);
            }
        }
        Ok(out)
    }

    pub(crate) fn sent_terms(&self) -> usize {
        self.terms.iter().map(|t| 2 * t.sent_per_point()).sum()
    }

    /// Verifier.
    pub fn verify<V: VerifierTr + ?Sized>(&self, tr: &mut V, inputs: &[Claim]) -> Result<Claims> {
        let (pts, values) = parse(inputs)?;
        let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
        let (n, l, v) = (rho1_t.len(), self.l(), self.output.v as usize);
        if !self.check_shape() {
            return Err(Error::Reject("guest RAM Twist shape"));
        }
        // Step 1.
        tr.check_grind(grind_bits(n as u64 + 1))?;
        let rho_z = tr.challenges(n);
        let (g, _) = knobs(tr.challenges(4), vec![zero(); 3]);
        let (r_t, c) = verify_rounds(tr, g[0] * values[0] + g[1] * values[1], n, 3, grind_bits(CYCLE_LOSS))?;
        let (r_k, c) = verify_rounds(tr, c, l, 2, grind_bits(ADDRESS_LOSS))?;
        let m = tr.recv(5)?;
        let (e1, e2, ez) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t), eq_eval(&rho_z, &r_t));
        let (f_ld, f_st) = (self.masks.ld.mle(&r_k), self.masks.st.mle(&r_k));
        if c != m[2] * (g[0] * e1 * m[0] + g[1] * e2 * m[1] + ez * (g[2] * m[3] * f_ld + g[3] * m[4] * f_st)) {
            return Err(Error::Reject("guest RAM Twist read-checking final identity"));
        }
        let sent = tr.recv(self.sent_terms())?;
        let (m0, terms) = self.m0_terms([rho1_o, rho2_o], &r_k, &sent)?;
        let s1 = Step1 { r_t, r_k, sent: m };
        // Step 2.
        tr.check_grind(grind_bits(v as u64 + 7))?;
        let pt = tr.challenges(v + WORD_VARS);
        let (r_f, r_o) = pt.split_at(v);
        let (_, b) = knobs(vec![zero(); 4], tr.challenges(3));
        let d = self.output.d_mle(r_f, r_o);
        let claim = b[0] * (s1.sent[0] + m0[0]) + b[1] * (s1.sent[1] + m0[1]) + b[2] * d;
        let (r_val, fin) = verify_rounds(tr, claim, n, 3, grind_bits(VAL_LOSS))?;
        let s2 = tr.recv(5)?;
        if fin != lt_eval(&r_val, &s1.r_t) * s2[0] * (b[0] * s2[2] + b[1] * s2[3]) + b[2] * s2[1] * s2[4] {
            return Err(Error::Reject("guest RAM Twist Val evaluation final identity"));
        }
        Ok(self.output(pts, &s1, terms, r_f, r_o, &r_val, &s2))
    }

    /// Dense reference prover: O(2^(L + n)) memory and time, for tests and as the definition of the bytes. The fast
    /// prover (`crate::subprotocols::twist::guest_ram`) sends the same bytes; it uses the pub(crate) pieces above
    /// ([`parse`], [`knobs`], [`Step1`], [`Twist1::output`], ...), so both take the transcript from here.
    pub fn prove_reference<P: ProverTr + ?Sized>(&self, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
        let (pts, _) = parse(inputs)?;
        let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
        let (n, l, v) = (rho1_t.len(), self.l(), self.output.v as usize);
        let (t_len, k_len) = (1usize << n, 1usize << l);
        let ok = self.check_shape()
            && l + n <= 24
            && [trace.addr.len(), trace.inc.len(), trace.acc_ld.len(), trace.acc_st.len()] == [t_len; 4]
            && trace.addr.iter().map(|&a| a as u64).chain(trace.m0.iter().map(|&(k, _)| k)).all(|k| k >> l == 0);
        if !ok {
            return Err(Error::Witness("guest RAM Twist reference: shapes"));
        }
        // Val(k, t) before cycle t, every k: the memory replayed from M0 and the increments.
        let mut mem = vec![0u64; k_len];
        for &(k, w) in trace.m0 {
            mem[k as usize] = w;
        }
        let mut val = vec![0u64; k_len << n];
        for t in 0..t_len {
            for k in 0..k_len {
                val[t + (k << n)] = mem[k];
            }
            mem[trace.addr[t] as usize] ^= trace.inc[t];
        }
        // Step 1: tables over x = t + 2^n k (t low).
        tr.grind(grind_bits(n as u64 + 1));
        let rho_z = tr.challenges(n);
        let (g, _) = knobs(tr.challenges(4), vec![zero(); 3]);
        let all = |f: &dyn Fn(usize, usize) -> K| -> Vec<K> { (0..k_len << n).map(|x| f(x & (t_len - 1), x >> n)).collect() };
        let bit = |b: bool| if b { K::from_raw(1) } else { zero() };
        let (eq1, eq2, eqz) = (crate::field::eq::eq_table(rho1_t), crate::field::eq::eq_table(rho2_t), crate::field::eq::eq_table(&rho_z));
        let (fo1, fo2) = (crate::subprotocols::twist::WordFold::at(rho1_o), crate::subprotocols::twist::WordFold::at(rho2_o));
        let ra = all(&|t, k| bit(trace.addr[t] as usize == k));
        let v1 = all(&|t, k| fo1.fold(val[t + (k << n)]));
        let v2 = all(&|t, k| fo2.fold(val[t + (k << n)]));
        let contains = |m: &super::masks::Mask, k: usize| m.contains(k as u64);
        let terms = vec![
            (g[0], vec![all(&|t, _| eq1[t]), ra.clone(), v1]),
            (g[1], vec![all(&|t, _| eq2[t]), ra.clone(), v2]),
            (g[2], vec![all(&|t, _| eqz[t]), all(&|t, _| bit(trace.acc_ld[t])), ra.clone(), all(&|_, k| bit(contains(&self.masks.ld, k)))]),
            (g[3], vec![all(&|t, _| eqz[t]), all(&|t, _| bit(trace.acc_st[t])), ra, all(&|_, k| bit(contains(&self.masks.st, k)))]),
        ];
        let (r_t, terms) = dense_rounds(tr, terms, n, 3, grind_bits(CYCLE_LOSS));
        let (r_k, terms) = dense_rounds(tr, terms, l, 2, grind_bits(ADDRESS_LOSS));
        let fin = |i: usize, j: usize| terms[i].1[j][0];
        let mut m = vec![fin(0, 2), fin(1, 2), fin(0, 1), fin(2, 1), fin(3, 1)];
        if mutated(2) {
            // Test-only lie (review m6): a compensated pair (Val_ρ1, Val_ρ2) that leaves step 1's final identity true.
            let (e1, e2) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t));
            m[0] += g[1] * e2;
            m[1] += g[0] * e1;
        }
        tr.send(&m);
        let mut sent = Vec::with_capacity(self.sent_terms());
        for nu in [rho1_o, rho2_o] {
            sent.extend(self.prover_values(trace, nu, &r_k)?);
        }
        tr.send(&sent);
        let (_, claims) = self.m0_terms([rho1_o, rho2_o], &r_k, &sent).map_err(|_| Error::Witness("M0 terms"))?;
        let s1 = Step1 { r_t, r_k, sent: m };
        // Step 2: tables over t′.
        tr.grind(grind_bits(v as u64 + 7));
        let pt = tr.challenges(v + WORD_VARS);
        let (r_f, r_o) = pt.split_at(v);
        let (_, b) = knobs(vec![zero(); 4], tr.challenges(3));
        let eq_t = crate::field::eq::eq_table(&s1.r_t);
        let mut lt = vec![zero(); t_len];
        for t in (0..t_len.saturating_sub(1)).rev() {
            lt[t] = lt[t + 1] + eq_t[t + 1];
        }
        let fp = self.final_point(r_f);
        let ra_k: Vec<K> = trace.addr.iter().map(|&a| crate::field::eq::eq_at(&s1.r_k, a as usize)).collect();
        let ra_f: Vec<K> = trace.addr.iter().map(|&a| crate::field::eq::eq_at(&fp, a as usize)).collect();
        let inc_at = |nu: &[K]| -> Vec<K> {
            let f = crate::subprotocols::twist::WordFold::at(nu);
            trace.inc.iter().map(|&w| f.fold(w)).collect()
        };
        let (i1, i2, io) = (inc_at(rho1_o), inc_at(rho2_o), inc_at(r_o));
        let incb: Vec<K> = i1.iter().zip(&i2).map(|(&x, &y)| b[0] * x + b[1] * y).collect();
        let terms = vec![(K::from_raw(1), vec![lt, ra_k.clone(), incb]), (b[2], vec![ra_f.clone(), io.clone()])];
        let (r_val, _) = dense_rounds(tr, terms, n, 3, grind_bits(VAL_LOSS));
        let at = |table: &[K]| crate::protocol::mle(table, &r_val);
        let s2 = vec![at(&ra_k), at(&ra_f), at(&i1), at(&i2), at(&io)];
        tr.send(&s2);
        Ok(self.output(pts, &s1, claims, r_f, r_o, &r_val, &s2))
    }
}

/// A RAM Twist Jolt prover. Every implementation must send the bytes of [`Reference`] (the oracle) and return
/// its claims. The stage
/// (`crate::zkvm::prover::stage::ram`) proves with [`stage_prover`].
pub trait Twist1Prove {
    fn prove<P: ProverTr + ?Sized>(&self, tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims>;
}

/// The dense reference prover ([`Twist1::prove_reference`]): the definition of the bytes, O(2^(L + n)).
pub struct Reference;

impl Twist1Prove for Reference {
    fn prove<P: ProverTr + ?Sized>(&self, tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
        tw.prove_reference(tr, trace, inputs)
    }
}

/// The prover the RAM stage uses: fast prover (`crate::subprotocols::twist::guest_ram::Fast`, reviewed),
/// byte-identical to [`Reference`] (`twist1/tests.rs`, `fast_prover_matches_the_reference`). The reference stays the
/// definition of the bytes and is limited to small shapes (l + n <= 24).
pub fn stage_prover() -> impl Twist1Prove {
    crate::subprotocols::twist::guest_ram::Fast
}

/// Step 1's end: its points and the values sent (Val_ρ1, Val_ρ2, RA, acc_ld, acc_st), for [`Twist1::output`].
pub(crate) struct Step1 {
    pub(crate) r_t: Vec<K>,
    pub(crate) r_k: Vec<K>,
    pub(crate) sent: Vec<K>,
}

type Terms = Vec<(K, Vec<Vec<K>>)>;

/// `rounds` rounds of a dense sumcheck of Σ_x Σ_i coef_i Π_j f_ij(x), low variable first, each round polynomial of
/// `degree` sent by `prove_round`; returns the point and the folded tables.
fn dense_rounds<P: ProverTr + ?Sized>(tr: &mut P, mut terms: Terms, rounds: usize, degree: usize, grind: u32) -> (Vec<K>, Terms) {
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let mut s = vec![zero(); degree + 2 + terms.iter().map(|t| t.1.len()).max().unwrap_or(0)];
        for (coef, fs) in &terms {
            for j in 0..fs[0].len() / 2 {
                // Π_f (f[2j] + X (f[2j] + f[2j+1])), coefficients low first.
                let mut p = vec![*coef];
                for f in fs {
                    let (a, d) = (f[2 * j], f[2 * j] + f[2 * j + 1]);
                    let mut q = vec![zero(); p.len() + 1];
                    for (i, &c) in p.iter().enumerate() {
                        q[i] += c * a;
                        q[i + 1] += c * d;
                    }
                    p = q;
                }
                for (i, c) in p.into_iter().enumerate() {
                    s[i] += c;
                }
            }
        }
        assert!(s[degree + 1..].iter().all(|&c| c == zero()), "round polynomial above its degree");
        s.truncate(degree + 1);
        let r = prove_round(tr, &s, grind);
        point.push(r);
        for (_, fs) in &mut terms {
            for f in fs.iter_mut() {
                *f = (0..f.len() / 2).map(|j| f[2 * j] + r * (f[2 * j] + f[2 * j + 1])).collect();
            }
        }
    }
    (point, terms)
}
