//! Virtual Spartan over the two SIMD relations (README 5.1).
//!
//! 1. tau = (tau_u in K^n, tau_2 in K^f2v, tau_128 in K^5), one site of n + f2v + 5 elements
//!    (f2v = ceil(log2 F2 rows) = 7 for the base protocol, so n + 12).
//! 2. F2^128 row phase (5 rounds, degree 3) from one-pass moments; it ends at r_128 with the claim
//!    e_128 sum_u eq(tau_u, u)(A128 B128 + C128)(u, r_128), e_128 = eq(tau_128, r_128).
//! 3. lambda, then the cycle phase over u (n rounds, degree 3) of
//!    sum_u eq(tau_u, u) [lambda sum_row eq(tau_2, row)(A2 B2 + C2)(u, row) + e_128 (A128 B128 + C128)(u, r_128)]
//!    with the F2 rows still free. The prover sends S_2 = sum_row eq(tau_2, row)(A2 B2 + C2)(r_u, row)
//!    and (A128, B128, C128)(r_u, r_128); the verifier checks the final identity.
//! 4. F2 row phase (7 rounds, degree 3) proving S_2; the prover sends (A2, B2, C2)(r_u, r_2).
//! 5. Inner phase: rho in K^6, a degree-2 sumcheck over y in {0,1}^10.
//! 6. Segment split: Z_b for every z block in ascending base order.
//!
//! In characteristic 2 the residual A B - C is A B + C.

mod f128_rows;
pub mod kernels;

use f128_rows::{f128_bound, f128_moments, f128_round_msg, F128Rows};

use crate::circuit::Circuit;
use crate::columns::Component;
use crate::eq::{eq_eval, eq_table};
use crate::protocol::*;
use self::kernels::{small_round, small_value_sums, F2Tables, Grid};
use crate::sumcheck::fold_in_place;
use crate::witness::Planes;
use std::ops::Range;

/// F2 row variables: ceil(log2(F2 rows)) (the base protocol: 84 rows -> 7; M-extension CPU 85 -> 7, M table 254 -> 8).
pub fn f2_row_vars(c: &Circuit) -> usize {
    (c.f2.len().max(2) - 1).ilog2() as usize + 1
}
/// F2^128 row variables: ceil(log2(K rows)) (CPU: 23 rows -> 5; M table: 14 rows -> 4).
pub fn f128_row_vars(c: &Circuit) -> usize {
    (c.f128.len().max(2) - 1).ilog2() as usize + 1
}
/// The CPU circuit's values (README 5.1); the M table has 4 and 11 (rv64m.md M6).
pub const F128_ROW_VARS: usize = 5;
pub const Z_VARS: usize = 10;

/// The F2 rows in groups of at most `kernels::MAX_ROWS` (the small-value kernels hold a group's
/// row vectors in two words per cycle); the row sums are linear in the row weights, so the group
/// messages add up.
fn f2_groups(c: &Circuit) -> Vec<std::ops::Range<usize>> {
    let m = self::kernels::MAX_ROWS;
    (0..c.f2.len().div_ceil(m)).map(|g| g * m..((g + 1) * m).min(c.f2.len())).collect()
}
/// Cycle rounds of the F2 part computed from small-value sums. The next round is streamed from the
/// row bit planes (a 64-cycle chunk is one pair of 32-cycle blocks) and per-row tables take over
/// after it.
const SMALL_ROUNDS: usize = 5;

/// Grinding per site (fiat-shamir.md). The tau site's loss is its number of coordinates,
/// n + f2v + 5: the ledger's n + 12 for the base protocol, whose R2 has 7 row variables (binary-jolt: 8, n + 13).
pub(crate) fn g_tau(n: usize, f2v: usize, f128v: usize) -> u32 {
    grind_bits((n + f2v + f128v) as u64)
}
pub(crate) const G_ROW: u32 = 2; // loss 3
pub(crate) const G_CYCLE: u32 = 2; // loss 3
pub(crate) const G_INNER: u32 = 1; // loss 2

/// Spartan's output: the points, the relation values and the per-block segment values.
#[derive(Clone, Debug, PartialEq)]
pub struct SpartanOut {
    pub r_u: Vec<K>,
    pub r_2: Vec<K>,
    pub r_128: Vec<K>,
    /// (A2, B2, C2)(r_u, r_2) and (A128, B128, C128)(r_u, r_128).
    pub v: [K; 6],
    pub r_y: Vec<K>,
    /// (block index into `Circuit::blocks`, Z_b) in ascending base order.
    pub z_blocks: Vec<(usize, K)>,
    /// Committed (Mosaic) claims and virtual claims routed to their owners.
    pub claims: Vec<Claim>,
}

/// Sumcheck of sum_{x in {0,1}^m} eq(tau, x)(a b + c)(x) = claim over dense tables of 2^m entries
/// (degree 3, Gruen form). Returns the point and (a, b, c) bound there.
fn eq_rows_prove<P: ProverTr>(tr: &mut P, tau: &[K], mut t: [Vec<K>; 3], mut claim: K) -> Result<(Vec<K>, [K; 3])> {
    let mut pi = one();
    let mut point = Vec::with_capacity(tau.len());
    for k in 0..tau.len() {
        let rest = eq_table(&tau[k + 1..]);
        let [a, b, c] = &t;
        let (mut q0, mut qi) = (zero(), zero());
        for (j, &e) in rest.iter().enumerate() {
            q0 += e * (a[2 * j] * b[2 * j] + c[2 * j]);
            qi += e * ((a[2 * j] + a[2 * j + 1]) * (b[2 * j] + b[2 * j + 1]));
        }
        let s = gruen_coeffs(claim, pi, tau[k], q0, &[qi])?;
        let r = prove_round(tr, &s, G_ROW);
        claim = poly_eval(&s, r);
        pi *= eq1(tau[k], r);
        for v in t.iter_mut() {
            fold_in_place(v, r);
        }
        point.push(r);
    }
    debug_assert_eq!(claim, pi * (t[0][0] * t[1][0] + t[2][0]));
    Ok((point, [t[0][0], t[1][0], t[2][0]]))
}

// ---------------------------------------------------------------------------------------------
// Prover
// ---------------------------------------------------------------------------------------------

/// Prove the Spartan stage. `n` = log2 T; `planes` holds z for all T cycles.
///
/// Padding-aware (prover only): every pass over the cycles reads the chunks before the planes'
/// constant tail (`Planes::tail_chunks`, the halted padding of a trace) and adds the tail's one
/// row times the eq mass of its cycles, so the proof bytes are those of the dense passes.
pub fn prove<P: ProverTr>(tr: &mut P, circ: &Circuit, planes: &Planes, n: usize) -> Result<SpartanOut> {
    prove_live(tr, circ, planes, n, &planes.tail_chunks())
}

/// [`prove`] with the tail chunks given: an empty range runs the dense passes (tests compare the
/// two).
fn prove_live<P: ProverTr>(tr: &mut P, circ: &Circuit, planes: &Planes, n: usize, tail: &Range<usize>) -> Result<SpartanOut> {
    assert_eq!(planes.words * 64, 1 << n);
    assert!(n >= 8, "T >= 256");
    assert!(tail.end <= planes.words);
    // 1. tau
    let f2v = f2_row_vars(circ);
    let f128v = f128_row_vars(circ);
    let z_vars = circ.z_bits;
    tr.grind(g_tau(n, f2v, f128v));
    let tau = tr.challenges(n + f2v + f128v);
    let (tau_u, rest) = tau.split_at(n);
    let (tau_2, tau_128) = rest.split_at(f2v);
    let e2: Vec<K> = eq_table(tau_2)[..circ.f2.len()].to_vec();

    // 2. F2^128 row phase from one-pass moments.
    let sp = crate::timing::span("spartan.f128_rows");
    let rows = F128Rows::new(circ);
    let (mm, ll) = f128_moments(&rows, planes, tau_u, tail);
    let mut claim = zero();
    let mut pi = one();
    let mut r_128 = Vec::with_capacity(f128v);
    for k in 1..=f128v {
        let (q0, qi) = f128_round_msg(&mm, &ll, tau_128, &r_128, k);
        let s = gruen_coeffs(claim, pi, tau_128[k - 1], q0, &[qi])?;
        let r = prove_round(tr, &s, G_ROW);
        claim = poly_eval(&s, r);
        pi *= eq1(tau_128[k - 1], r);
        r_128.push(r);
    }
    let (claim_128, e_128) = (claim, pi);
    drop(sp);

    // 3. Cycle phase.
    tr.grind(0);
    let lambda = tr.challenge();
    let sp = crate::timing::span("spartan.f128_bound");
    let (mut f128, mut m128) = f128_bound(&rows, planes, &r_128, &tau_u[1..], tail);
    drop(sp);
    let sp = crate::timing::span("spartan.f2_small");
    let grid = Grid::new(SMALL_ROUNDS);
    let groups = f2_groups(circ);
    let q = groups.iter().map(|g| small_value_sums(&circ.f2[g.clone()], planes, &grid, tau_u, &e2[g.clone()], tail)).reduce(|a, b| a.iter().zip(&b).map(|(&x, &y)| x + y).collect()).expect("F2 rows");
    drop(sp);
    let sp = crate::timing::span("spartan.cycle");
    let w2: Vec<K> = e2.iter().map(|&e| lambda * e).collect();
    let mut f2: Option<Vec<F2Tables>> = None;
    let add = |a: (K, K), b: (K, K)| (a.0 + b.0, a.1 + b.1);
    let mut m2 = (zero(), zero());
    let mut claim = claim_128;
    let mut pi = one();
    let mut r_u = Vec::with_capacity(n);
    for i in 0..n {
        if i < SMALL_ROUNDS {
            let (a, b) = small_round(&q, &r_u, &tau_u[i + 1..SMALL_ROUNDS]);
            m2 = (lambda * a, lambda * b);
        }
        let s = gruen_coeffs(claim, pi, tau_u[i], m2.0 + e_128 * m128.0, &[m2.1 + e_128 * m128.1])?;
        let r = prove_round(tr, &s, G_CYCLE);
        claim = poly_eval(&s, r);
        pi *= eq1(tau_u[i], r);
        r_u.push(r);
        let next = (i + 2).min(n);
        if i + 1 < n {
            m128 = f128.fold_message(r, &tau_u[next..]);
        } else {
            f128.fold(r);
        }
        // F2 part: small-value rounds 0..SMALL_ROUNDS, round SMALL_ROUNDS streamed from the bit
        // planes, then tables bound at the first SMALL_ROUNDS + 1 challenges.
        match &mut f2 {
            Some(ts) if i + 1 < n => m2 = ts.iter_mut().map(|t| t.fold_message(r, &tau_u[next..])).fold((zero(), zero()), add),
            Some(ts) => ts.iter_mut().for_each(|t| t.fold(r)),
            None if i + 1 == SMALL_ROUNDS => {
                let _sp = crate::timing::span("spartan.f2_stream");
                m2 = groups
                    .iter()
                    .map(|g| F2Tables::stream_message(&circ.f2[g.clone()], planes, &r_u, &w2[g.clone()], &tau_u[next..], tail))
                    .fold((zero(), zero()), add);
            }
            None if i == SMALL_ROUNDS => {
                let _sp = crate::timing::span("spartan.f2_tables");
                // The F128 tables now fill a 2^-(SMALL_ROUNDS + 1) part of their storage: keep that
                // part and pool the storage, so the F2 tables do not stack on it.
                f128.compact();
                let mut ts = Vec::new();
                m2 = (zero(), zero());
                for g in &groups {
                    let (t, m) = F2Tables::new_with_message(&circ.f2[g.clone()], planes, &r_u, &w2[g.clone()], &tau_u[next..], tail);
                    m2 = add(m2, m);
                    ts.push(t);
                }
                f2 = Some(ts);
            }
            None => {}
        }
    }
    let v128 = f128.values();
    // The tables keep their first-round capacity: back to the pool for the next stages.
    f128.recycle();
    drop(sp);

    // Row values at r_u from z~(r_u, y), which the inner phase needs too.
    let sp = crate::timing::span("spartan.values");
    let zt = z_at(circ, planes, &r_u, tail);
    let rows2 = 1usize << f2v;
    let mut t2: [Vec<K>; 3] = std::array::from_fn(|_| vec![zero(); rows2]);
    for (row, sides) in circ.f2.iter().enumerate() {
        for (s, ys) in sides.iter().enumerate() {
            t2[s][row] = ys.iter().fold(zero(), |a, &y| a + zt[y]);
        }
    }
    let s2 = (0..circ.f2.len()).fold(zero(), |acc, row| acc + e2[row] * (t2[0][row] * t2[1][row] + t2[2][row]));
    if let Some(ts) = &f2 {
        for (t, g) in ts.iter().zip(&groups) {
            let (vals, rr) = (t.values(), g.len());
            debug_assert!((0..rr).all(|k| vals[k] == t2[0][g.start + k] && vals[rr + k] == w2[g.start + k] * t2[1][g.start + k]));
        }
    }
    f2.into_iter().flatten().for_each(F2Tables::recycle);
    tr.send(&[s2, v128[0], v128[1], v128[2]]);

    // 4. F2 row phase.
    let (r_2, v2) = eq_rows_prove(tr, tau_2, t2, s2)?;
    tr.send(&v2);
    let v = [v2[0], v2[1], v2[2], v128[0], v128[1], v128[2]];
    drop(sp);
    let sp = crate::timing::span("spartan.inner");

    // 5. Inner phase.
    tr.grind(0);
    let rho = tr.challenges(6);
    let w = inner_weights(circ, &r_2, &r_128, &rho);
    let mut claim = (0..6).fold(zero(), |acc, i| acc + rho[i] * v[i]);
    let (mut ww, mut zz) = (w, zt.clone());
    let mut r_y = Vec::with_capacity(z_vars);
    for _ in 0..z_vars {
        let h = ww.len() / 2;
        let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
        for j in 0..h {
            let (a0, a1, b0, b1) = (ww[2 * j], ww[2 * j + 1], zz[2 * j], zz[2 * j + 1]);
            c0 += a0 * b0;
            c2 += (a0 + a1) * (b0 + b1);
            c1 += a0 * (b0 + b1) + (a0 + a1) * b0;
        }
        debug_assert_eq!(c1 + c2, claim);
        let r = prove_round(tr, &[c0, c1, c2], G_INNER);
        claim = poly_eval(&[c0, c1, c2], r);
        for j in 0..h {
            ww[j] = ww[2 * j] + r * (ww[2 * j] + ww[2 * j + 1]);
            zz[j] = zz[2 * j] + r * (zz[2 * j] + zz[2 * j + 1]);
        }
        ww.truncate(h);
        zz.truncate(h);
        r_y.push(r);
    }

    // 6. Segment split.
    let order = block_order(circ);
    let mut z_blocks = Vec::with_capacity(order.len());
    let mut values = Vec::with_capacity(order.len());
    for &bi in &order {
        let b = &circ.blocks[bi];
        let k = b.size.trailing_zeros() as usize;
        let e = eq_table(&r_y[..k]);
        let zb = (0..b.size).fold(zero(), |acc, j| acc + e[j] * zt[b.base + j]);
        z_blocks.push((bi, zb));
        values.push(zb);
    }
    tr.send(&values);
    let claims = route_claims(circ, &z_blocks, &r_u, &r_y);
    drop(sp);
    Ok(SpartanOut { r_u, r_2, r_128, v, r_y, z_blocks, claims })
}

/// W(y) = sum_{t,M} rho_{t,M} M~_t(r_t, y) for y in {0,1}^z_bits, order (A2, B2, C2, A128, B128, C128).
pub fn inner_weights(circ: &Circuit, r_2: &[K], r_128: &[K], rho: &[K]) -> Vec<K> {
    let mut w = vec![zero(); 1 << circ.z_bits];
    let e2 = eq_table(r_2);
    for (row, sides) in circ.f2.iter().enumerate() {
        for (s, ys) in sides.iter().enumerate() {
            let c = rho[s] * e2[row];
            for &y in ys {
                w[y] += c;
            }
        }
    }
    let e128 = eq_table(r_128);
    for (row, sides) in circ.f128.iter().enumerate() {
        for (s, ys) in sides.iter().enumerate() {
            let c = rho[3 + s] * e128[row];
            for &(y, k) in ys {
                w[y] += c * K::from_raw(k);
            }
        }
    }
    w
}

/// W~(r_y) evaluated sparsely by the verifier in O(nnz + 2^10).
pub(crate) fn inner_weight_eval(circ: &Circuit, r_2: &[K], r_128: &[K], rho: &[K], r_y: &[K]) -> K {
    let ey = eq_table(r_y);
    let e2 = eq_table(r_2);
    let e128 = eq_table(r_128);
    let mut acc = zero();
    for (row, sides) in circ.f2.iter().enumerate() {
        for (s, ys) in sides.iter().enumerate() {
            let sum = ys.iter().fold(zero(), |a, &y| a + ey[y]);
            acc += rho[s] * e2[row] * sum;
        }
    }
    for (row, sides) in circ.f128.iter().enumerate() {
        for (s, ys) in sides.iter().enumerate() {
            let sum = ys.iter().fold(zero(), |a, &(y, k)| a + ey[y] * K::from_raw(k));
            acc += rho[3 + s] * e128[row] * sum;
        }
    }
    acc
}

/// z~(r_u, y) for every y in a block (others zero).
fn z_at(circ: &Circuit, planes: &Planes, r_u: &[K], tail: &Range<usize>) -> Vec<K> {
    let mut ys: Vec<usize> = circ.blocks.iter().flat_map(|b| b.base..b.base + b.size).collect();
    ys.sort_unstable();
    let mut out = vec![zero(); 1 << circ.z_bits];
    for (&y, v) in ys.iter().zip(self::kernels::columns_at_many_live(planes, &[(&ys, r_u)], tail).pop().expect("one item")) {
        out[y] = v;
    }
    out
}

/// Blocks in ascending base order (README 5.1 step 6).
pub fn block_order(circ: &Circuit) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..circ.blocks.len()).collect();
    idx.sort_by_key(|&i| circ.blocks[i].base);
    idx
}

/// Direct blocks become Mosaic claims; virtual blocks go to their owners; public/const blocks
/// are checked by the verifier and produce no claim.
pub(crate) fn route_claims(circ: &Circuit, z_blocks: &[(usize, K)], r_u: &[K], r_y: &[K]) -> Vec<Claim> {
    let mut out = Vec::new();
    for &(bi, zb) in z_blocks {
        let b = &circ.blocks[bi];
        let k = b.size.trailing_zeros() as usize;
        let mut point = r_y[..k].to_vec();
        point.extend_from_slice(r_u);
        if b.name == "direct.state.pc_hi" {
            // Jolt (J9.1): D.pc_hi of w_hi = 2^k columns.
            out.push(Claim { poly: Poly::Committed(Component::PcHi(k as u8)), point, value: zb });
        } else if let Some(comp) = Component::from_z_block(&b.name) {
            out.push(Claim { poly: Poly::Committed(comp), point, value: zb });
        } else if let Some(seg) = crate::columns::virtual_segment(&b.name) {
            out.push(Claim { poly: Poly::Virtual(seg), point, value: zb });
        } else {
            assert!(b.name == "public.output" || b.name == "const.one", "unrouted block {}", b.name);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------------------------

pub fn verify<V: VerifierTr>(tr: &mut V, circ: &Circuit, n: usize, public_output: u64) -> Result<SpartanOut> {
    let f2v = f2_row_vars(circ);
    let f128v = f128_row_vars(circ);
    tr.check_grind(g_tau(n, f2v, f128v))?;
    let tau = tr.challenges(n + f2v + f128v);
    let (tau_u, rest) = tau.split_at(n);
    let (tau_2, tau_128) = rest.split_at(f2v);
    let (r_128, claim_128) = verify_rounds(tr, zero(), f128v, 3, G_ROW)?;
    let e_128 = eq_eval(tau_128, &r_128);
    tr.check_grind(0)?;
    let lambda = tr.challenge();
    let (r_u, fin) = verify_rounds(tr, claim_128, n, 3, G_CYCLE)?;
    let m = tr.recv(4)?;
    let (s2, v128) = (m[0], [m[1], m[2], m[3]]);
    if fin != eq_eval(tau_u, &r_u) * (lambda * s2 + e_128 * (v128[0] * v128[1] + v128[2])) {
        return Err(Error::Reject("spartan cycle-phase final check"));
    }
    let (r_2, fin) = verify_rounds(tr, s2, f2v, 3, G_ROW)?;
    let v2 = tr.recv(3)?;
    if fin != eq_eval(tau_2, &r_2) * (v2[0] * v2[1] + v2[2]) {
        return Err(Error::Reject("spartan F2 row-phase final check"));
    }
    let v = [v2[0], v2[1], v2[2], v128[0], v128[1], v128[2]];
    tr.check_grind(0)?;
    let rho = tr.challenges(6);
    let claim = (0..6).fold(zero(), |acc, i| acc + rho[i] * v[i]);
    let (r_y, fin) = verify_rounds(tr, claim, circ.z_bits, 2, G_INNER)?;
    let order = block_order(circ);
    let vals = tr.recv(order.len())?;
    let mut z = zero();
    let mut z_blocks = Vec::with_capacity(order.len());
    for (&bi, &zb) in order.iter().zip(&vals) {
        let b = &circ.blocks[bi];
        let k = b.size.trailing_zeros() as usize;
        let hi = bits_point(b.base >> k, circ.z_bits - k);
        z += eq_eval(&r_y[k..], &hi) * zb;
        match b.name.as_str() {
            "const.one" => {
                if zb != one() {
                    return Err(Error::Reject("const block"));
                }
            }
            "public.output" => {
                let out: Vec<K> = (0..b.size).map(|i| K::from_raw(((public_output >> i) & 1) as u128)).collect();
                if zb != mle(&out, &r_y[..k]) {
                    return Err(Error::Reject("public output block"));
                }
            }
            _ => {}
        }
        z_blocks.push((bi, zb));
    }
    if fin != inner_weight_eval(circ, &r_2, &r_128, &rho, &r_y) * z {
        return Err(Error::Reject("spartan inner final check"));
    }
    let claims = route_claims(circ, &z_blocks, &r_u, &r_y);
    Ok(SpartanOut { r_u, r_2, r_128, v, r_y, z_blocks, claims })
}

/// Jolt (jolt.md J9.1): the CPU circuit has no `public.output` block and the statement no public output
/// word, so the verifier has no public block to evaluate. A circuit with a public block is refused (the base protocol's goes
/// through [`verify`] with the RV64IMAC protocol's public output).
pub fn verify_k1<V: VerifierTr>(tr: &mut V, circ: &Circuit, n: usize) -> Result<SpartanOut> {
    if circ.blocks.iter().any(|b| b.kind == "public") {
        return Err(Error::Reject("guest CPU circuit: has a public block"));
    }
    verify(tr, circ, n, 0)
}
