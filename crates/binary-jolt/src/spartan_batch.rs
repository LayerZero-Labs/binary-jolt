//! CPU Spartan and M-Spartan as one batched Spartan (README 5.9.1 paragraph 6), under the shared-cycle schedule for an
//! image with M operations. Each instance is [`spartan::prove`] on its own circuit (CPU: n cycle variables; the M
//! table: ℓ < n rows) and keeps its own τ, λ and ρ; every sumcheck phase of the two instances runs as one batched
//! sumcheck over the larger instance's variables, the smaller instance zero-extended (padding variables bound first):
//!
//! 1. τ_CPU (its site, ⌈log2(n + 12)⌉ bits), then τ_M (⌈log2(ℓ + 12)⌉ bits).
//! 2. F2^128 row phase: max(5, 4) = 5 rounds, degree 3, member coefficients (1, 1) on the two zero claims. The prover
//!    sends c_M, M's row-phase claim at its row point; the verifier sets c_CPU = final + P_M·c_M.
//! 3. (λ_CPU, λ_M, β_cyc): one site of three elements (loss 2, 1 bit).
//! 4. Cycle phase: n rounds, degree 3, coefficients (1, β_cyc) on (c_CPU, c_M); M is zero-extended by n − ℓ.
//! 5. The CPU's (S_2, a_128, b_128, c_128), then M's.
//! 6. β_F2 (loss 1, 0 bits); F2 row phase: max(7, 8) = 8 rounds, degree 3, coefficients (1, β_F2) on (S_2,CPU, S_2,M);
//!    the CPU is zero-extended by 1.
//! 7. The CPU's (a_2, b_2, c_2), then M's.
//! 8. (ρ_CPU, ρ_M): one site of 6 + 6 elements (loss 1, 0 bits); inner phase: max(10, 11) = 11 rounds, degree 2, on
//!    Σ ρ_CPU·v_CPU + Σ ρ_M·v_M (the ρ already batch); the CPU is zero-extended by 1.
//! 9. The CPU's Z_b, then M's.
//!
//! The prover runs both instances' unchanged provers on worker threads whose transcripts are channels; the
//! coordinator here owns the real transcript, adds the members' compressed messages (linear in the round polynomial
//! and the running claim), tracks each member's running claim to recover c_M, and hands each worker its challenges.

use crate::circuit::Circuit;
use crate::eq::eq_eval;
use crate::protocol::*;
use crate::spartan::{self, SpartanOut};
use crate::coord::{self, Ended, Member, Pipe, Pool, OFF_SCRIPT};
use crate::witness::Planes;

/// Loss of the (λ_CPU, λ_M, β_cyc) site: the batched cycle claim's error λ_CPU·H_CPU + δ_CPU + β·(λ_M·H_M + δ_M) is a
/// polynomial of total degree 2 in the site's elements, nonzero unless every error is zero.
pub(crate) const LAMBDA_SITE_LOSS: u64 = 2;

/// One instance's shape: cycle, F2 row, F2^128 row and z variables.
#[derive(Clone, Copy, Debug)]
struct Dims {
    n: usize,
    f2v: usize,
    f128v: usize,
    z: usize,
}

impl Dims {
    fn of(c: &Circuit, n: usize) -> Self {
        Dims { n, f2v: spartan::f2_row_vars(c), f128v: spartan::f128_row_vars(c), z: c.z_bits }
    }

    fn tau_len(&self) -> usize {
        self.n + self.f2v + self.f128v
    }
}

/// The F2^128 row phase starts both members from the zero claim with coefficients (1, 1): sound because each
/// instance's zero-check H(τ) = Σ_x eq(τ, x)·R(x) is the multilinear extension of its residuals, which vanish on a
/// padding row (a row index of the F2^128 relation beyond its rows), so a nonzero H is not constant and
/// H_CPU(τ_CPU) + H_M(τ_M) = 0 has probability at most the τ sites' losses (README 5.9.1 paragraph 6). Both circuits
/// must have such a row.
fn has_padding_row(c: &Circuit) -> bool {
    c.f128.len() < 1 << spartan::f128_row_vars(c)
}

/// The M table has fewer rows than the cycles (ℓ < n), and the CPU at least as many F2^128 row variables (5 ≥ 4), so
/// the CPU member of the row phase is not padded and its claim is the final value minus M's padded term.
fn shapes_ok(cpu: &Dims, m: &Dims) -> bool {
    m.n < cpu.n && m.f128v <= cpu.f128v
}

// ---------------------------------------------------------------------------------------------
// Prover: the instances' provers on channel transcripts (`crate::coord`).
// ---------------------------------------------------------------------------------------------

/// One batched phase of the two instances (CPU first), each zero-extended over its first max − own rounds.
#[allow(clippy::too_many_arguments)]
fn phase<P: ProverTr>(tr: &mut P, pipes: &[Pipe; 2], rounds: [usize; 2], weights: [K; 2], claims: [K; 2], degree: usize, grind: u32) -> Result<Vec<Ended>> {
    let mut ms: Vec<Member> = (0..2).map(|i| Member { pipe: &pipes[i], rounds: rounds[i], pad_at: 0, weight: weights[i], claim: claims[i] }).collect();
    Ok(coord::phase(tr, &mut ms, degree, grind)?.1)
}

/// A send of `len` values from each member, the CPU's first (not yet forwarded).
fn collect(pipes: &[Pipe; 2], len: usize) -> Result<[Vec<K>; 2]> {
    let mut out: [Vec<K>; 2] = [Vec::new(), Vec::new()];
    for i in 0..2 {
        out[i] = pipes[i].sent()?;
        if out[i].len() != len {
            return Err(OFF_SCRIPT);
        }
    }
    Ok(out)
}

/// Test forgeries of a malicious coordinator (the adversarial tests): each changes one prover message the way a cheating
/// prover would, keeping everything else honest.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Forge {
    None,
    /// c_M + 1.
    CM,
    /// S_2,CPU + 1 and S_2,M compensated so that the cycle-phase terminal identity still holds: only the F2 row phase's
    /// terminal check can catch it.
    S2Pair,
    /// The CPU's first Z_b + 1: only the inner terminal check can catch it.
    Zb,
    /// The CPU's const block value + 1 and another block's value compensating in z̃(r_u, r_y): only the const block check
    /// can catch it.
    ConstPair,
    /// M's (a_2, b_2, c_2) shifted, with the CPU's c_2 compensating in the F2 terminal identity: only the inner phase's
    /// claim (ρ) can catch it.
    V2Pair,
}

#[cfg(test)]
thread_local! {
    pub(crate) static FORGE: std::cell::Cell<Forge> = const { std::cell::Cell::new(Forge::None) };
}

fn forging(_f: &str) -> bool {
    #[cfg(test)]
    return FORGE.with(|c| format!("{:?}", c.get()) == _f);
    #[cfg(not(test))]
    false
}

fn inv(x: K) -> K {
    jolt_algebra::Field::inverse(&x).unwrap_or(zero())
}

/// The coordinator: the transcript of the module documentation, steps 1-9.
fn drive<P: ProverTr>(tr: &mut P, pipes: [Pipe; 2], d: [Dims; 2], circ: [&Circuit; 2]) -> Result<()> {
    // 1. Each instance's τ site, with its own grinding.
    let mut tau: [Vec<K>; 2] = [Vec::new(), Vec::new()];
    for i in 0..2 {
        let bits = pipes[i].draw(d[i].tau_len())?;
        let want = spartan::g_tau(d[i].n, d[i].f2v, d[i].f128v);
        if bits != want {
            return Err(OFF_SCRIPT);
        }
        tr.grind(want);
        tau[i] = tr.challenges(d[i].tau_len());
        pipes[i].answer(tau[i].clone());
    }
    // 2. F2^128 row phase from the zero claims, then c_M.
    let row = phase(tr, &pipes, [d[0].f128v, d[1].f128v], [one(), one()], [zero(), zero()], 3, spartan::G_ROW)?;
    let c128 = [row[0].claim, row[1].claim];
    tr.send(&[if forging("CM") { c128[1] + one() } else { c128[1] }]);
    // 3. λ_CPU, λ_M, β_cyc.
    for p in &pipes {
        p.draw(1)?;
    }
    tr.grind(grind_bits(LAMBDA_SITE_LOSS));
    let x = tr.challenges(3);
    pipes[0].answer(vec![x[0]]);
    pipes[1].answer(vec![x[1]]);
    // 4. Cycle phase; 5. the members' cycle-phase values.
    let mut ms: Vec<Member> = (0..2).map(|i| Member { pipe: &pipes[i], rounds: d[i].n, pad_at: 0, weight: [one(), x[2]][i], claim: c128[i] }).collect();
    let (r_u, cyc_end) = coord::phase(tr, &mut ms, 3, spartan::G_CYCLE)?;
    let mut cyc = collect(&pipes, 4)?;
    if forging("S2Pair") {
        // λ_CPU·eq_CPU·δ + β·P_M·eq_M·λ_M·δ_M = 0 with δ = 1.
        let eq = |i: usize| eq_eval(&tau[i][..d[i].n], &r_u[d[0].n - d[i].n..]);
        cyc[0][0] += one();
        cyc[1][0] += x[0] * eq(0) * inv(x[2] * cyc_end[1].scale * eq(1) * x[1]);
    }
    for v in &cyc {
        tr.send(v);
    }
    // 6. β_F2, F2 row phase; 7. the members' F2 row values.
    tr.grind(0);
    let beta = tr.challenge();
    let mut ms: Vec<Member> = (0..2).map(|i| Member { pipe: &pipes[i], rounds: d[i].f2v, pad_at: 0, weight: [one(), beta][i], claim: cyc[i][0] }).collect();
    let (r_2, f2_end) = coord::phase(tr, &mut ms, 3, spartan::G_ROW)?;
    let mut v2 = collect(&pipes, 3)?;
    if forging("V2Pair") {
        // M's c_2 + 1; the CPU's c_2 absorbs P_CPU·eq_CPU·δ_CPU = β·eq_M·1 in the F2 terminal identity.
        let eq = |i: usize| eq_eval(&tau[i][d[i].n..d[i].n + d[i].f2v], &r_2[d[1].f2v.max(d[0].f2v) - d[i].f2v..]);
        v2[1][2] += one();
        v2[0][2] += beta * eq(1) * inv(f2_end[0].scale * eq(0));
    }
    for v in &v2 {
        tr.send(v);
    }
    // 8. ρ_CPU ‖ ρ_M, inner phase on the combined claim.
    for p in &pipes {
        p.draw(6)?;
    }
    tr.grind(0);
    let rho = tr.challenges(12);
    let mut start = [zero(); 2];
    for i in 0..2 {
        let v = [v2[i][0], v2[i][1], v2[i][2], cyc[i][1], cyc[i][2], cyc[i][3]];
        start[i] = (0..6).fold(zero(), |a, k| a + rho[6 * i + k] * v[k]);
        pipes[i].answer(rho[6 * i..6 * i + 6].to_vec());
    }
    let mut ms: Vec<Member> = (0..2).map(|i| Member { pipe: &pipes[i], rounds: d[i].z, pad_at: 0, weight: one(), claim: start[i] }).collect();
    let (r_y, _) = coord::phase(tr, &mut ms, 2, spartan::G_INNER)?;
    // 9. Z_b, the CPU's first.
    for (i, p) in pipes.iter().enumerate() {
        let mut z = p.sent()?;
        if i == 0 && forging("Zb") {
            z[0] += one();
        }
        if i == 0 && forging("ConstPair") {
            let order = spartan::block_order(circ[0]);
            let ry = &r_y[r_y.len() - d[0].z..];
            let weight = |bi: usize| {
                let b = &circ[0].blocks[bi];
                let k = b.size.trailing_zeros() as usize;
                eq_eval(&ry[k..], &bits_point(b.base >> k, d[0].z - k))
            };
            let ic = order.iter().position(|&bi| circ[0].blocks[bi].name == "const.one").ok_or(OFF_SCRIPT)?;
            let io = order.iter().position(|&bi| circ[0].blocks[bi].kind == "virtual").ok_or(OFF_SCRIPT)?;
            z[ic] += one();
            z[io] += weight(order[ic]) * inv(weight(order[io]));
        }
        tr.send(&z);
    }
    Ok(())
}

/// Prove CPU Spartan (`cpu` = circuit, planes, n) and M-Spartan (`m` = circuit, planes, ℓ) as one batched Spartan;
/// returns the two instances' outputs, the CPU's first. Under the separate schedule each runs [`spartan::prove`] alone.
pub(crate) fn prove<P: ProverTr>(tr: &mut P, cpu: (&Circuit, &Planes, usize), m: (&Circuit, &Planes, usize)) -> Result<[SpartanOut; 2]> {
    if !has_padding_row(cpu.0) || !has_padding_row(m.0) {
        return Err(Error::Witness("batched Spartan needs a padding row in each F2^128 relation"));
    }
    if !shapes_ok(&Dims::of(cpu.0, cpu.2), &Dims::of(m.0, m.2)) {
        return Err(Error::Witness("batched Spartan: instance shapes"));
    }
    let d = [Dims::of(cpu.0, cpu.2), Dims::of(m.0, m.2)];
    std::thread::scope(|scope| {
        // The CPU instance on a pool of the machine's worker count, M on one of half of it (each its own: `coord::spawn`).
        let (p0, h0) = coord::spawn(scope, Pool::Companion, move |w| spartan::prove(w, cpu.0, cpu.1, cpu.2));
        let (p1, h1) = coord::spawn(scope, Pool::Member, move |w| spartan::prove(w, m.0, m.1, m.2));
        // `drive` consumes the pipes, so a worker blocked on a draw is released when the coordinator returns.
        let driven = drive(tr, [p0, p1], d, [cpu.0, m.0]);
        let out0 = coord::join(h0);
        let out1 = coord::join(h1);
        // A worker's own error is the cause of a coordinator's off-script error.
        let (o0, o1) = (out0?, out1?);
        driven?;
        Ok([o0, o1])
    })
}

// ---------------------------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------------------------

/// Π_{j<k}(1 + r_j) and the member's own point r[k..], for a member of `vars` variables in a phase over r.
fn member(r: &[K], vars: usize) -> (K, &[K]) {
    let k = r.len() - vars;
    (crate::router::joint::pad_factor(r, k), &r[k..])
}

/// The verifier of [`prove`]: `cpu` = (circuit, n, public output), `m` = (circuit, ℓ, public output, 0 for the M
/// table). Returns the two instances' outputs, the CPU's first.
pub(crate) fn verify<V: VerifierTr>(tr: &mut V, cpu: (&Circuit, usize, u64), m: (&Circuit, usize, u64)) -> Result<[SpartanOut; 2]> {
    if !has_padding_row(cpu.0) || !has_padding_row(m.0) {
        return Err(Error::Reject("batched Spartan needs a padding row in each F2^128 relation"));
    }
    if !shapes_ok(&Dims::of(cpu.0, cpu.1), &Dims::of(m.0, m.1)) {
        return Err(Error::Reject("batched Spartan: instance shapes"));
    }
    let circ = [cpu.0, m.0];
    let public = [cpu.2, m.2];
    let d = [Dims::of(cpu.0, cpu.1), Dims::of(m.0, m.1)];
    // 1. τ = (τ_u, τ_2, τ_128) per instance.
    let mut tau: [Vec<K>; 2] = [Vec::new(), Vec::new()];
    for i in 0..2 {
        tr.check_grind(spartan::g_tau(d[i].n, d[i].f2v, d[i].f128v))?;
        tau[i] = tr.challenges(d[i].tau_len());
    }
    let tau_u = |i: usize| &tau[i][..d[i].n];
    let tau_2 = |i: usize| &tau[i][d[i].n..d[i].n + d[i].f2v];
    let tau_128 = |i: usize| &tau[i][d[i].n + d[i].f2v..];
    // 2. F2^128 row phase on 0 + 0; c_M sent and c_CPU = final + P_M·c_M (the CPU has the most row variables, so it
    // is not padded and no padding factor is divided by).
    let (r, fin) = verify_rounds(tr, zero(), d[0].f128v, 3, spartan::G_ROW)?;
    let c_m = tr.recv(1)?[0];
    let (_, r128_0) = member(&r, d[0].f128v);
    let (p1, r128_1) = member(&r, d[1].f128v);
    let c128 = [fin + p1 * c_m, c_m];
    let r128 = [r128_0.to_vec(), r128_1.to_vec()];
    let e128 = [eq_eval(tau_128(0), &r128[0]), eq_eval(tau_128(1), &r128[1])];
    // 3. λ_CPU, λ_M, β_cyc.
    tr.check_grind(grind_bits(LAMBDA_SITE_LOSS))?;
    let x = tr.challenges(3);
    let (lambda, beta_cyc) = ([x[0], x[1]], x[2]);
    // 4-5. Cycle phase and the members' values.
    let w = [one(), beta_cyc];
    let (r, fin) = verify_rounds(tr, c128[0] + beta_cyc * c128[1], d[0].n.max(d[1].n), 3, spartan::G_CYCLE)?;
    let mut r_u: [Vec<K>; 2] = [Vec::new(), Vec::new()];
    let mut s2 = [zero(); 2];
    let mut v128 = [[zero(); 3]; 2];
    let mut want = zero();
    for i in 0..2 {
        let m = tr.recv(4)?;
        s2[i] = m[0];
        v128[i] = [m[1], m[2], m[3]];
    }
    for i in 0..2 {
        let (p, ru) = member(&r, d[i].n);
        r_u[i] = ru.to_vec();
        want += w[i] * p * eq_eval(tau_u(i), ru) * (lambda[i] * s2[i] + e128[i] * (v128[i][0] * v128[i][1] + v128[i][2]));
    }
    if fin != want {
        return Err(Error::Reject("spartan cycle-phase final check"));
    }
    // 6-7. β_F2, F2 row phase and the members' values.
    tr.check_grind(0)?;
    let beta = tr.challenge();
    let w = [one(), beta];
    let (r, fin) = verify_rounds(tr, s2[0] + beta * s2[1], d[0].f2v.max(d[1].f2v), 3, spartan::G_ROW)?;
    let mut r_2: [Vec<K>; 2] = [Vec::new(), Vec::new()];
    let mut v2 = [[zero(); 3]; 2];
    for v in v2.iter_mut() {
        let m = tr.recv(3)?;
        *v = [m[0], m[1], m[2]];
    }
    let mut want = zero();
    for i in 0..2 {
        let (p, r2) = member(&r, d[i].f2v);
        r_2[i] = r2.to_vec();
        want += w[i] * p * eq_eval(tau_2(i), r2) * (v2[i][0] * v2[i][1] + v2[i][2]);
    }
    if fin != want {
        return Err(Error::Reject("spartan F2 row-phase final check"));
    }
    // 8. ρ_CPU ‖ ρ_M and the inner phase.
    let v = [0, 1].map(|i| [v2[i][0], v2[i][1], v2[i][2], v128[i][0], v128[i][1], v128[i][2]]);
    tr.check_grind(0)?;
    let rho = tr.challenges(12);
    let claim = (0..12).fold(zero(), |a, k| a + rho[k] * v[k / 6][k % 6]);
    let (r, fin) = verify_rounds(tr, claim, d[0].z.max(d[1].z), 2, spartan::G_INNER)?;
    // 9. Z_b per instance (the CPU's first), each against its own blocks.
    let mut want = zero();
    let mut outs = Vec::with_capacity(2);
    for i in 0..2 {
        let (p, r_y) = member(&r, d[i].z);
        let order = spartan::block_order(circ[i]);
        let vals = tr.recv(order.len())?;
        let mut z = zero();
        let mut z_blocks = Vec::with_capacity(order.len());
        for (&bi, &zb) in order.iter().zip(&vals) {
            let b = &circ[i].blocks[bi];
            let k = b.size.trailing_zeros() as usize;
            z += eq_eval(&r_y[k..], &bits_point(b.base >> k, d[i].z - k)) * zb;
            match b.name.as_str() {
                "const.one" if zb != one() => return Err(Error::Reject("const block")),
                "public.output" => {
                    let out: Vec<K> = (0..b.size).map(|j| K::from_raw(((public[i] >> j) & 1) as u128)).collect();
                    if zb != mle(&out, &r_y[..k]) {
                        return Err(Error::Reject("public output block"));
                    }
                }
                _ => {}
            }
            z_blocks.push((bi, zb));
        }
        want += p * spartan::inner_weight_eval(circ[i], &r_2[i], &r128[i], &rho[6 * i..6 * i + 6], r_y) * z;
        let claims = spartan::route_claims(circ[i], &z_blocks, &r_u[i], r_y);
        outs.push(SpartanOut { r_u: r_u[i].clone(), r_2: r_2[i].clone(), r_128: r128[i].clone(), v: v[i], r_y: r_y.to_vec(), z_blocks, claims });
    }
    if fin != want {
        return Err(Error::Reject("spartan inner final check"));
    }
    let o1 = outs.pop().expect("two instances");
    Ok([outs.pop().expect("two instances"), o1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{fixture_m, fixture_words_l, fixture_words_pairs, random_program_m, random_program_pairs, Fixture};

    /// Records the byte offset of every top-level send (the batched messages and the forwarded values).
    struct Record {
        tr: jt::P<jt::ProverState>,
        sends: Vec<(usize, usize)>,
    }

    impl ProverTr for Record {
        fn send(&mut self, v: &[K]) {
            let at = self.tr.narg().len();
            self.tr.send(v);
            self.sends.push((at, self.tr.narg().len() - at));
        }
        fn challenge(&mut self) -> K {
            self.tr.challenge()
        }
        fn challenges(&mut self, n: usize) -> Vec<K> {
            self.tr.challenges(n)
        }
        fn grind(&mut self, bits: u32) {
            self.tr.grind(bits);
        }
    }

    #[allow(clippy::type_complexity)]
    fn prove_on(f: &Fixture, cpu: &Planes, m: &Planes) -> Result<(Vec<u8>, Vec<(usize, usize)>, [SpartanOut; 2])> {
        let mut p = Record { tr: jt::prover(b"spartan-batch"), sends: Vec::new() };
        let out = prove(&mut p, (&f.circuit, cpu, f.n), (&f.mcircuit, m, f.l))?;
        Ok((p.tr.narg().to_vec(), p.sends, out))
    }

    fn verify_on(f: &Fixture, narg: &[u8]) -> Result<[SpartanOut; 2]> {
        let mut v = jt::verifier(b"spartan-batch", narg);
        let out = verify(&mut v, (&f.circuit, f.n, f.trace.public_output), (&f.mcircuit, f.l, 0))?;
        v.finish()?;
        Ok(out)
    }

    fn bit(p: &Planes, y: usize, u: usize) -> bool {
        (p.word(y, u >> 6) >> (u & 63)) & 1 == 1
    }

    /// Every Z_b equals the dense MLE of its block's columns at (r_y,low ‖ r_u) (test oracle).
    fn check_blocks(c: &Circuit, p: &Planes, n: usize, out: &SpartanOut) {
        for &(bi, zb) in &out.z_blocks {
            let b = &c.blocks[bi];
            let k = b.size.trailing_zeros() as usize;
            let mut table = vec![zero(); b.size << n];
            for u in 0..1usize << n {
                for j in 0..b.size {
                    table[j + b.size * u] = K::from_raw(bit(p, b.base + j, u) as u128);
                }
            }
            let mut pt = out.r_y[..k].to_vec();
            pt.extend_from_slice(&out.r_u);
            assert_eq!(zb, mle(&table, &pt), "block {}", b.name);
        }
    }

    /// The shapes of the module documentation: smallest n (9, ℓ = 8 = L_MIN = n − 1), ℓ = L_MIN well below n, ℓ = n − 1,
    /// a padding tail before the last chunk, the default ℓ, and design C's pair table (whose CPU planes carry the pair
    /// columns).
    fn shapes() -> Vec<(&'static str, Fixture)> {
        let few = |n: usize, seed| fixture_words_l(n, random_program_m(seed, (1 << n) / 16, 1), Some(crate::mtable::L_MIN));
        let pairs = random_program_pairs(0xC0FFEE, (1 << 12) - (1 << 12) / 8 - 4, 4, &crate::rom::MOp::ALL, 1);
        vec![
            ("n=9 l=8", few(9, 301)),
            ("n=11 l=L_MIN", few(11, 302)),
            ("n=11 l=n-1", crate::testkit::fixture_m_l(11, 303, 10)),
            ("tail", fixture_words_l(11, random_program_m(97, (1 << 11) * 3 / 8, 4), None)),
            ("default l", fixture_m(10, 191)),
            ("pairs", fixture_words_pairs(12, pairs, None, Some(10))),
        ]
    }

    /// Completeness: the honest proof verifies, the prover's and verifier's outputs agree, every Z_b of both instances
    /// is the witness's MLE (so every routed claim is true), the transcript has the schedule's shape (5 row rounds, c_M,
    /// n cycle rounds, 2 × 4 values, 8 F2 rounds, 2 × 3 values, 11 inner rounds, 2 Z_b lists), and the dense passes
    /// give the same bytes.
    #[test]
    fn batched_spartan_is_complete_on_every_shape() {
        for (what, f) in shapes() {
            assert!(f.l < f.n && f.l >= crate::mtable::L_MIN, "{what}");
            let (narg, sends, pout) = prove_on(&f, &f.planes, &f.mplanes).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let vout = verify_on(&f, &narg).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(pout, vout, "{what}");
            check_blocks(&f.circuit, &f.planes, f.n, &vout[0]);
            check_blocks(&f.mcircuit, &f.mplanes, f.l, &vout[1]);
            assert_eq!(sends.len(), 5 + 1 + f.n + 2 + 8 + 2 + 11 + 2, "{what}: transcript shape");
            assert_eq!(vout[1].r_u.len(), f.l);
            crate::witness::DENSE_PASSES.with(|d| d.set(true));
            let dense = prove_on(&f, &f.planes, &f.mplanes);
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            assert!(dense.unwrap().0 == narg, "{what}: dense passes");
        }
    }

    /// A witness whose CPU or M table violates one constraint (a false zero-check claim of one member): the honest
    /// prover's algorithm on it does not produce a verifying proof.
    #[test]
    fn batched_spartan_rejects_a_violated_member() {
        let f = crate::testkit::fixture_m_l(10, 191, 9);
        assert!(verify_on(&f, &prove_on(&f, &f.planes, &f.mplanes).unwrap().0).is_ok());
        let mut cases = Vec::new();
        for (m_side, c, p, n) in [(false, &f.circuit, &f.planes, f.n), (true, &f.mcircuit, &f.mplanes, f.l)] {
            // Single flips of direct columns, kept by kind: an F2-only violation and an F2^128-only violation (the latter
            // reaches the (1, 1) row phase on the zero claims).
            let direct: Vec<usize> = c.blocks.iter().filter(|b| b.kind == "direct").flat_map(|b| b.base..b.base + b.size).collect();
            let (mut f2_only, mut f128_only) = (0, 0);
            'search: for u in [3usize, 77, 130, (1 << n) / 2 + 5] {
                for &y in &direct {
                    let mut g = p.clone();
                    *g.dense_word_mut(y, u >> 6) ^= 1 << (u & 63);
                    let (f2_bad, f128_bad) = (crate::witness::check_f2(c, &g) > 0, !crate::spartan::f128_satisfied(c, &g));
                    if f2_bad && !f128_bad && f2_only < 2 {
                        f2_only += 1;
                        cases.push((m_side, false, g));
                    } else if f128_bad && !f2_bad && f128_only < 2 {
                        f128_only += 1;
                        cases.push((m_side, true, g));
                    }
                    if f2_only == 2 && f128_only == 2 {
                        break 'search;
                    }
                }
            }
            assert!(f2_only > 0 && f128_only > 0, "violations of each kind (M side: {m_side}): {f2_only}, {f128_only}");
        }
        let mut proved = 0;
        for (m_side, f128, g) in &cases {
            let (cpu, m) = if *m_side { (&f.planes, g) } else { (g, &f.mplanes) };
            if let Ok((narg, _, _)) = prove_on(&f, cpu, m) {
                proved += 1;
                assert!(verify_on(&f, &narg).is_err(), "violated member (M side: {m_side}, F2^128: {f128}) accepted");
            }
        }
        assert!(proved * 2 >= cases.len(), "the honest algorithm produced proofs to reject ({proved} of {})", cases.len());
    }

    /// Targeted forgeries on the batched transcript: a message of a padding round (M's first F2^128 row round and first
    /// cycle round, the CPU's first F2 and inner rounds), the first and last rounds of each phase, c_M, each member's
    /// values, and the members' value sends swapped (CPU's and M's 4 cycle-phase values, then their 3 F2 values).
    #[test]
    fn batched_spartan_rejects_targeted_forgeries() {
        let f = crate::testkit::fixture_m_l(11, 192, 9);
        let (narg, sends, _) = prove_on(&f, &f.planes, &f.mplanes).unwrap();
        let n = f.n;
        // Send indices: rows 0..5, c_M 5, cycle 6..6+n, values 6+n and 7+n, F2 8+n..16+n, values 16+n, 17+n,
        // inner 18+n..29+n, Z_b 29+n, 30+n.
        let idx = [0, 4, 5, 6, 6 + n - f.l - 1, 6 + n - f.l, 5 + n, 6 + n, 7 + n, 8 + n, 15 + n, 16 + n, 17 + n, 18 + n, 28 + n, 29 + n, 30 + n];
        for &i in &idx {
            let (at, len) = sends[i];
            for off in [0, len - 1] {
                let mut bad = narg.clone();
                bad[at + off] ^= 0x01;
                let r = verify_on(&f, &bad);
                // A Z_b forgery changes the routed claims instead (later stages check them), unless the inner check fires.
                if i >= 29 + n {
                    assert!(r.as_ref().map_or(true, |o| o != &verify_on(&f, &narg).unwrap()), "send {i}: silent");
                } else {
                    assert!(r.is_err(), "send {i} byte {off}: forged message accepted");
                }
            }
        }
        for (a, b) in [(6 + n, 7 + n), (16 + n, 17 + n)] {
            let ((pa, la), (pb, lb)) = (sends[a], sends[b]);
            assert_eq!(la, lb);
            let mut bad = narg.clone();
            bad.copy_within(pa..pa + la, pb);
            bad[pa..pa + la].copy_from_slice(&narg[pb..pb + lb]);
            assert!(verify_on(&f, &bad).is_err(), "swapped member values {a}, {b} accepted");
        }
    }

    /// Malicious coordinators, each changing one message as a cheating prover would with everything else honest; each is
    /// caught by the check named (the S2 and Z_b forgeries pass every other check, so they pin the F2 row-phase and
    /// inner terminal checks), and a padding-round message without its padding factor is rejected.
    #[test]
    fn batched_spartan_rejects_cheating_coordinators() {
        let f = crate::testkit::fixture_m_l(11, 192, 9);
        let cases = [
            (Forge::CM, "spartan cycle-phase final check"),
            (Forge::S2Pair, "spartan F2 row-phase final check"),
            (Forge::V2Pair, "spartan inner final check"),
            (Forge::Zb, "spartan inner final check"),
            (Forge::ConstPair, "const block"),
        ];
        for (forge, want) in cases {
            FORGE.with(|c| c.set(forge));
            let r = prove_on(&f, &f.planes, &f.mplanes);
            FORGE.with(|c| c.set(Forge::None));
            let (narg, _, _) = r.expect("a cheating coordinator still produces a proof");
            assert_eq!(verify_on(&f, &narg).err(), Some(Error::Reject(want)), "{forge:?}");
        }
        for pad in [coord::PadForge::InWindow, coord::PadForge::AfterWindow] {
            coord::PAD_FORGE.with(|c| c.set(pad));
            let r = prove_on(&f, &f.planes, &f.mplanes);
            coord::PAD_FORGE.with(|c| c.set(coord::PadForge::Off));
            assert!(verify_on(&f, &r.expect("proof").0).is_err(), "{pad:?}: messages without the padding factor accepted");
        }
    }

    /// A proof of the separate schedule's two Spartans (CPU, then M) on the same transcript does not verify as the
    /// batched Spartan, and the batched proof does not verify as the two separate ones.
    #[test]
    fn batched_and_separate_spartan_proofs_do_not_cross_verify() {
        let f = fixture_m(10, 191);
        let mut p = jt::prover(b"spartan-batch");
        spartan::prove(&mut p, &f.circuit, &f.planes, f.n).unwrap();
        spartan::prove(&mut p, &f.mcircuit, &f.mplanes, f.l).unwrap();
        let separate = p.narg().to_vec();
        assert!(verify_on(&f, &separate).is_err());
        let (batched, _, _) = prove_on(&f, &f.planes, &f.mplanes).unwrap();
        let mut v = jt::verifier(b"spartan-batch", &batched);
        let sep = spartan::verify(&mut v, &f.circuit, f.n, f.trace.public_output).and_then(|_| spartan::verify(&mut v, &f.mcircuit, f.l, 0)).and_then(|_| v.finish());
        assert!(sep.is_err());
    }

    /// Shapes the batch refuses: ℓ = n (no padding), and the instances in the other order.
    #[test]
    fn batched_spartan_refuses_other_shapes() {
        let f = fixture_m(10, 191);
        let mut p = jt::prover(b"spartan-batch");
        assert!(prove(&mut p, (&f.mcircuit, &f.mplanes, f.l), (&f.circuit, &f.planes, f.n)).is_err());
        let mut v = jt::verifier(b"spartan-batch", &[]);
        assert_eq!(verify(&mut v, (&f.circuit, f.n, 0), (&f.mcircuit, f.n, 0)).err(), Some(Error::Reject("batched Spartan: instance shapes")));
        // An M circuit whose F2^128 relation fills its 2^4 rows has no padding row: refused by both sides.
        let mut full = Circuit::m_table_for(f.n, f.rom.m_ops());
        while full.f128.len() < 16 {
            full.f128.push(full.f128[0].clone());
        }
        let mut p = jt::prover(b"spartan-batch");
        assert!(prove(&mut p, (&f.circuit, &f.planes, f.n), (&full, &f.mplanes, f.l)).is_err());
        let (narg, _, _) = prove_on(&f, &f.planes, &f.mplanes).unwrap();
        let mut v = jt::verifier(b"spartan-batch", &narg);
        assert_eq!(verify(&mut v, (&f.circuit, f.n, f.trace.public_output), (&full, f.l, 0)).err(), Some(Error::Reject("batched Spartan needs a padding row in each F2^128 relation")));
    }

    /// The CPU's public output block is checked inside the batch: a wrong public output word is rejected.
    #[test]
    fn batched_spartan_checks_the_public_output() {
        let f = fixture_m(10, 191);
        let (narg, _, _) = prove_on(&f, &f.planes, &f.mplanes).unwrap();
        let mut v = jt::verifier(b"spartan-batch", &narg);
        let r = verify(&mut v, (&f.circuit, f.n, f.trace.public_output ^ 1), (&f.mcircuit, f.l, 0));
        assert_eq!(r.err(), Some(Error::Reject("public output block")));
    }
}
