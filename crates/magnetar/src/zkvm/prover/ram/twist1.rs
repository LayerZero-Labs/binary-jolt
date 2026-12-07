//! Guest RAM Twist. Step 1 batches the two read claims with three obligations:
//! an accessed address is in the RAM domain, protected words keep their value,
//! and the final output words equal the statement. Step 2 reduces both read
//! values to initial memory and the preceding increments at their address.
//! DL-A receives address bits from Trees A.

use super::final_ram::OutputBlock;
use crate::subprotocols::twist::ram::PartialMle;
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

/// The public part both sides use: the ramaddr bits' z columns (L of them), the masks, the output block and the M0
/// terms (In first; then AdU, AdT, Img when present).
pub struct Twist1<'a> {
    pub bits: &'a [usize],
    pub masks: &'a Masks,
    pub output: &'a OutputBlock,
    pub terms: &'a [&'a dyn M0Term],
}

/// The prover's per-cycle columns: ramaddr (window index, below 2^L <= 2^32, as `TraceColumns::ramaddr`), Inc_ram (the XOR increment); and M0's
/// nonzero words (window index, value), the whole initial memory.
pub struct Trace1<'a> {
    pub addr: &'a [u32],
    pub inc: &'a [u64],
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

    /// Shapes both sides check before the transcript: L in [1, 32], the output block inside 2^L words.
    pub(crate) fn check_shape(&self) -> bool {
        let (l, v) = (self.l(), self.output.v as usize);
        (1..=32).contains(&l) && v <= l && (self.output.c + 1) << v <= 1u64 << l
    }

    /// The claims of the step-1 values, the step-2 values and the M0 terms, in production order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn output(&self, pts: [&[K]; 4], s1: &Step1, terms: Claims, r_o: &[K], r_val: &[K], s2: &[K]) -> Claims {
        let [rho1_o, _, rho2_o, _] = pts;
        let inc = |nu: &[K], value: K| Claim { poly: Poly::Committed(Component::IncRam), point: [nu, r_val].concat(), value };

        let addr = |rho: &[K], point: &[K], value: K| EqAddrClaim {
            bits: self.bits.to_vec(),
            rho: rho.to_vec(),
            point: point.to_vec(),
            value,
        };
        let mut out = terms;
        out.claims.extend([
            inc(rho1_o, s2[1]),
            inc(rho2_o, s2[2]),
            Claim { poly: Poly::Committed(Component::IncRam), point: [r_o, &s1.r_t].concat(), value: s1.sent[3] },
        ]);
        out.addr.extend([
            addr(&s1.r_k, &s1.r_t, s1.sent[2]),
            addr(&s1.r_k, r_val, s2[0]),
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
        tr.check_grind(grind_bits((n + v + WORD_VARS + 1) as u64))?;
        let pt = tr.challenges(n + v + WORD_VARS);
        let (rho_z, pt) = pt.split_at(n);
        let (r_f, r_o) = pt.split_at(v);
        let io = self.output.weight(r_f);
        let g = tr.challenges(5);
        let (r_t, c) = verify_rounds(tr, g[0] * values[0] + g[1] * values[1] + g[3] * self.output.d_mle(r_f, r_o), n, 3, grind_bits(CYCLE_LOSS))?;
        let (r_k, c) = verify_rounds(tr, c, l, 2, grind_bits(ADDRESS_LOSS))?;
        let m = tr.recv(4)?;
        let (e1, e2, ez) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t), eq_eval(&rho_z, &r_t));
        let protected = self.masks.protected.mle(&r_k);
        let outside = self.masks.outside.mle(&r_k);
        let output = io.bind(&r_k)(0);
        if c != m[2] * (g[0] * e1 * m[0] + g[1] * e2 * m[1] + m[3] * (ez * g[2] * protected + g[3] * output) + ez * g[4] * outside) {
            return Err(Error::Reject("guest RAM Twist read-checking final identity"));
        }
        let sent = tr.recv(self.sent_terms())?;
        let (m0, terms) = self.m0_terms([rho1_o, rho2_o], &r_k, &sent)?;
        let s1 = Step1 { r_t, r_k, sent: m };
        // Step 2.
        tr.check_grind(grind_bits(1))?;
        let b = tr.challenges(2);
        let claim = b[0] * (s1.sent[0] + m0[0]) + b[1] * (s1.sent[1] + m0[1]);
        let (r_val, fin) = verify_rounds(tr, claim, n, 3, grind_bits(VAL_LOSS))?;
        let s2 = tr.recv(3)?;
        if fin != lt_eval(&r_val, &s1.r_t) * s2[0] * (b[0] * s2[1] + b[1] * s2[2]) {
            return Err(Error::Reject("guest RAM Twist Val evaluation final identity"));
        }
        Ok(self.output(pts, &s1, terms, r_o, &r_val, &s2))
    }

    /// Dense reference prover: O(2^(L + n)) memory and time, for tests and as the definition of the bytes. The fast
    /// prover (`crate::subprotocols::twist::guest_ram`) sends the same bytes; it uses the pub(crate) pieces above
    /// ([`parse`], [`Step1`], [`Twist1::output`], ...), so both take the transcript from here.
    pub fn prove_reference<P: ProverTr + ?Sized>(&self, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
        let (pts, _) = parse(inputs)?;
        let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
        let (n, l, v) = (rho1_t.len(), self.l(), self.output.v as usize);
        let (t_len, k_len) = (1usize << n, 1usize << l);
        let ok = self.check_shape()
            && l + n <= 24
            && [trace.addr.len(), trace.inc.len()] == [t_len; 2]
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
        tr.grind(grind_bits((n + v + WORD_VARS + 1) as u64));
        let pt = tr.challenges(n + v + WORD_VARS);
        let (rho_z, pt) = pt.split_at(n);
        let (r_f, r_o) = pt.split_at(v);
        let io = self.output.weight(r_f);
        let g = tr.challenges(5);
        let all = |f: &dyn Fn(usize, usize) -> K| -> Vec<K> { (0..k_len << n).map(|x| f(x & (t_len - 1), x >> n)).collect() };
        let bit = |b: bool| if b { K::from_raw(1) } else { zero() };
        let (eq1, eq2, eqz) = (crate::field::eq::eq_table(rho1_t), crate::field::eq::eq_table(rho2_t), crate::field::eq::eq_table(&rho_z));
        let (fo1, fo2) = (crate::subprotocols::twist::WordFold::at(rho1_o), crate::subprotocols::twist::WordFold::at(rho2_o));
        let ra = all(&|t, k| bit(trace.addr[t] as usize == k));
        let v1 = all(&|t, k| fo1.fold(val[t + (k << n)]));
        let v2 = all(&|t, k| fo2.fold(val[t + (k << n)]));
        let output_weight = io.bind(&[]);
        let fold = crate::subprotocols::twist::WordFold::at(r_o);
        let changes = all(&|t, _| fold.fold(trace.inc[t]));
        let terms = vec![
            (g[0], vec![all(&|t, _| eq1[t]), ra.clone(), v1]),
            (g[1], vec![all(&|t, _| eq2[t]), ra.clone(), v2]),
            (g[2], vec![all(&|t, _| eqz[t]), changes.clone(), ra.clone(), all(&|_, k| bit(self.masks.protected.contains(k as u64)))]),
            (g[3], vec![changes, ra.clone(), all(&|_, k| output_weight(k as u64))]),
            (g[4], vec![all(&|t, _| eqz[t]), ra, all(&|_, k| bit(self.masks.outside.contains(k as u64)))]),
        ];
        let (r_t, terms) = dense_rounds(tr, terms, n, 3, grind_bits(CYCLE_LOSS));
        let (r_k, terms) = dense_rounds(tr, terms, l, 2, grind_bits(ADDRESS_LOSS));
        let fin = |i: usize, j: usize| terms[i].1[j][0];
        let m = vec![fin(0, 2), fin(1, 2), fin(0, 1), fin(2, 1)];
        tr.send(&m);
        let mut sent = Vec::with_capacity(self.sent_terms());
        for nu in [rho1_o, rho2_o] {
            sent.extend(self.prover_values(trace, nu, &r_k)?);
        }
        tr.send(&sent);
        let (_, claims) = self.m0_terms([rho1_o, rho2_o], &r_k, &sent).map_err(|_| Error::Witness("M0 terms"))?;
        let s1 = Step1 { r_t, r_k, sent: m };
        // Step 2: tables over t′.

        tr.grind(grind_bits(1));
        let b = tr.challenges(2);
        let eq_t = crate::field::eq::eq_table(&s1.r_t);
        let mut lt = vec![zero(); t_len];
        for t in (0..t_len.saturating_sub(1)).rev() {
            lt[t] = lt[t + 1] + eq_t[t + 1];
        }
        let ra_k: Vec<K> = trace.addr.iter().map(|&a| crate::field::eq::eq_at(&s1.r_k, a as usize)).collect();
        let inc_at = |nu: &[K]| -> Vec<K> {
            let f = crate::subprotocols::twist::WordFold::at(nu);
            trace.inc.iter().map(|&w| f.fold(w)).collect()
        };
        let (i1, i2) = (inc_at(rho1_o), inc_at(rho2_o));
        let incb: Vec<K> = i1.iter().zip(&i2).map(|(&x, &y)| b[0] * x + b[1] * y).collect();
        let terms = vec![(K::from_raw(1), vec![lt, ra_k.clone(), incb])];
        let (r_val, _) = dense_rounds(tr, terms, n, 3, grind_bits(VAL_LOSS));
        let at = |table: &[K]| crate::protocol::mle(table, &r_val);
        let s2 = vec![at(&ra_k), at(&i1), at(&i2)];
        tr.send(&s2);
        Ok(self.output(pts, &s1, claims, r_o, &r_val, &s2))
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

/// Step 1's end: its points and the values sent (two read values, RA and the increment), for [`Twist1::output`].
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{jt, mle, TestRng};
    use crate::subprotocols::twist::WordFold;
    use crate::zkvm::prover::ram::masks::Mask;

    #[test]
    fn zero_read_cycles_preserve_the_address_claim_and_dense_transcript() {
        let bits = [4, 5, 6];
        let masks = Masks { outside: Mask(vec![(7, 8)]), protected: Mask(vec![(0, 1)]) };
        let output = OutputBlock { k_out: 1, expected: vec![0, 0, 0], v: 2, c: 0 };
        let stage = Twist1 { bits: &bits, masks: &masks, output: &output, terms: &[] };
        let mut rng = TestRng(1183);
        let reads: Vec<_> = (0..2).map(|_| Claim {
            poly: Poly::Virtual(Segment::RamRv), point: rng.ks(9), value: zero(),
        }).collect();
        for addr in [[0; 8], [1, 4, 3, 6, 0, 0, 0, 0], [2, 5, 1, 4, 6, 2, 0, 1]] {
            let trace = Trace1 { addr: &addr, inc: &[0; 8], m0: &[], terms: &[] };
            let mut dense = jt::prover(b"zero RAM cycles");
            let mut sparse = jt::prover(b"zero RAM cycles");
            let expected = stage.prove_reference(&mut dense, &trace, &reads).unwrap();
            let actual = stage_prover().prove(&stage, &mut sparse, &trace, &reads).unwrap();
            assert_eq!(dense.narg(), sparse.narg());
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn sparse_and_dense_proofs_agree_on_partial_output_blocks() {
        let bits = [4, 5, 6];
        let masks = Masks { outside: Mask(vec![(7, 8)]), protected: Mask(vec![(0, 1)]) };
        let addr = [1, 4, 1, 0, 0, 0, 0, 0];
        let inc = [81, 43, 0, 0, 0, 0, 0, 0];
        let old = [0, 0, 81, 0, 0, 0, 0, 0];
        let trace = Trace1 { addr: &addr, inc: &inc, m0: &[], terms: &[] };
        let mut rng = TestRng(1439);
        let reads: Vec<_> = (0..2).map(|_| {
            let point = rng.ks(9);
            let fold = WordFold::at(&point[..6]);
            let value = mle(&old.map(|word| fold.fold(word)), &point[6..]);
            Claim { poly: Poly::Virtual(Segment::RamRv), point, value }
        }).collect();
        // The nonzero word at address 4 lies outside the public output.
        let output = OutputBlock { k_out: 1, expected: vec![81, 0, 0], v: 2, c: 0 };
        let stage = Twist1 { bits: &bits, masks: &masks, output: &output, terms: &[] };
        let mut dense = jt::prover(b"RAM parity");
        let mut sparse = jt::prover(b"RAM parity");
        stage.prove_reference(&mut dense, &trace, &reads).unwrap();
        stage_prover().prove(&stage, &mut sparse, &trace, &reads).unwrap();
        assert_eq!(dense.narg(), sparse.narg());
        let verify = |stage: &Twist1| {
            let mut transcript = jt::verifier(b"RAM parity", sparse.narg());
            stage.verify(&mut transcript, &reads)?;
            transcript.finish()
        };
        verify(&stage).unwrap();
        let wrong = OutputBlock { expected: vec![80, 0, 0], ..output };
        assert!(verify(&Twist1 { output: &wrong, ..stage }).is_err());
        let restricted = Masks { protected: Mask(vec![(0, 2)]), ..masks.clone() };
        assert!(verify(&Twist1 { masks: &restricted, ..stage }).is_err());
    }
}
