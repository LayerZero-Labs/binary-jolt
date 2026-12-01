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
