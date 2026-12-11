// SPDX-License-Identifier: MIT OR Apache-2.0
//! Red-team attacks on the prime lane: cheating provers (forged rounds, forged final values, fake broadcast rows, a
//! forged BitZ Round 1), witness substitution, transcript tampering, and a census of what the lane accepts by design
//! (non-canonical representatives). Every attack asserts that the verifier rejects or that W's opening fails;
//! "accepted" means `check` returns Ok(claim) and W's multilinear extension at claim.point equals claim.value.

use super::*;
use crate::field::eq::eq_table_par;
use super::super::reference;
use super::super::tests::signed;
use crate::protocol::{jt, ProverTr, K};
use crate::subprotocols::bitz::{arith, expo::Comb, fold, forest, gkr::LevelClaim, prime as bprime, reduce};
use crate::subprotocols::fpcheck::field::P;
use sha3::Digest;

// ---------------------------------------------------------------------------------------------------------------
// The test harness (as in `tests`).
// ---------------------------------------------------------------------------------------------------------------

fn calls(n: usize, seed: u64) -> Vec<Words> {
    (0..n)
        .map(|i| {
            let (pk, mu, sig) = signed(seed + i as u64);
            witness(&reference::verify(&pk, &mu, &sig).expect("fixed streams suffice"))
        })
        .collect()
}

fn statement(lay: &Layout, calls: &[Words]) -> Vec<u8> {
    let mut h = sha3::Sha3_256::new();
    for w in calls {
        for x in w.bits(lay) {
            h.update(x.to_le_bytes());
        }
    }
    h.finalize().to_vec()
}

fn w_mle(m: &bitz::BitMatrix, point: &[K]) -> K {
    let e = eq_table_par(point);
    let (t, s) = (m.log_rows(), m.log_cols());
    let mut acc = K::from_raw(0);
    for (i, &word) in m.words().iter().enumerate() {
        let (wr, c) = (i >> s, i & ((1 << s) - 1));
        let mut x = word;
        while x != 0 {
            let j = x.trailing_zeros() as usize;
            acc += e[(wr * 64 + j) + (c << t)];
            x &= x - 1;
        }
    }
    acc
}

/// The verifier on `narg` against the statement of `stmt` at batch size 2^b.
fn check_at(lay: &Layout, stmt: &[Words], b: usize, narg: &[u8]) -> Result<WClaim> {
    let st = statement(lay, stmt);
    let mut v = jt::verifier(&st, narg);
    let out = verify(&mut v, &st, lay, Shape::new(b))?;
    v.finish()?;
    Ok(out)
}

fn check(lay: &Layout, stmt: &[Words], narg: &[u8]) -> Result<WClaim> {
    check_at(lay, stmt, stmt.len().trailing_zeros() as usize, narg)
}

/// The full verdict: Ok only if the lane accepts AND W's opening at the output claim holds.
fn verdict(lay: &Layout, stmt: &[Words], narg: &[u8]) -> std::result::Result<(), String> {
    match check(lay, stmt, narg) {
        Err(e) => Err(format!("lane rejects: {e:?}")),
        Ok(c) => {
            if w_mle(&bit_matrix(lay, stmt), &c.point) == c.value {
                Ok(())
            } else {
                Err("lane accepts, W's opening fails".into())
            }
        }
    }
}

fn expect_reject(name: &str, v: std::result::Result<(), String>, want: &str) {
    eprintln!("[attack] {name}: {v:?}");
    match v {
        Ok(()) => panic!("ATTACK SUCCEEDS: {name}"),
        Err(e) => assert!(e.contains(want), "{name}: rejected, but not where expected ({want}): {e}"),
    }
}

/// Over Z, every relation of one call holds (the lane's statement for that call).
fn relations_hold(w: &Words) -> bool {
    let (q, g2) = (Q as i128, GAMMA2 as i128);
    for i in 0..K {
        for m in 0..N {
            let x = i * N + m;
            let mut acc = w.get(Grp::Wh)[x] as i128 + w.get(Grp::Ch)[m] as i128 * w.get(Grp::Th)[x] as i128
                - q * (w.get(Grp::G)[x] as i128 - G_OFF as i128);
            for j in 0..L {
                acc -= w.get(Grp::Ah)[(i * L + j) * N + m] as i128 * w.get(Grp::Zh)[j * N + m] as i128;
            }
            let dec = w.get(Grp::W)[x] as i128 - 2 * g2 * w.get(Grp::U)[x] as i128 - w.get(Grp::R0)[x] as i128 + g2 - 1;
            if acc != 0 || dec != 0 {
                return false;
            }
        }
    }
    families().iter().all(|f| family_quotients(f, w).as_deref() == Some(w.get(f.f)))
}

/// Recompute G and every family quotient from the other words; false if no in-width quotient exists.
fn refit(w: &mut Words) -> bool {
    let q = Q as i128;
    for i in 0..K {
        for m in 0..N {
            let x = i * N + m;
            let mut acc = w.get(Grp::Wh)[x] as i128 + w.get(Grp::Ch)[m] as i128 * w.get(Grp::Th)[x] as i128;
            for j in 0..L {
                acc -= w.get(Grp::Ah)[(i * L + j) * N + m] as i128 * w.get(Grp::Zh)[j * N + m] as i128;
            }
            if acc.rem_euclid(q) != 0 {
                return false;
            }
            let g = acc / q + G_OFF as i128;
            if g < 0 || g >> Layout::width(Grp::G) != 0 {
                return false;
            }
            w.get_mut(Grp::G)[x] = g as u64;
        }
    }
    for fam in families() {
        match family_quotients(&fam, w) {
            Some(f) => *w.get_mut(fam.f) = f,
            None => return false,
        }
    }
    relations_hold(w)
}

// ---------------------------------------------------------------------------------------------------------------
// The cheating prover: `prove` with hooks.
// ---------------------------------------------------------------------------------------------------------------

type TabHook = Box<dyn Fn(&mut [Vec<Fp>])>;
type EvalHook = Box<dyn Fn(&mut [Fp])>;

#[derive(Default)]
struct Cheat {
    /// Replace the zerocheck's input tables (row x = s + 256·i + 1024·c) by fake ones before the rounds.
    tables: Option<TabHook>,
    /// Forge every round: send s(X) − (s(0) + s(1) − claim)·(1 − X), which is consistent with the running claim.
    forge_rounds: bool,
    /// In this round, add λ·(1 − 2X) (zero sum) so that the sent s(0) is 0.
    s0_zero_round: Option<usize>,
    /// After the rounds, move this input value so the final check eq(τ, r)·C(evals) = claim holds.
    fix_eval: Option<usize>,
    /// Edit the final values before sending (after `fix_eval`).
    evals: Option<EvalHook>,
    /// Forge BitZ Round 1: µ′ with the claimed residue, one fold moved so the reconstruction holds mod q′.
    forge_bitz: bool,
    /// Prove on these words' bits (and tables) instead of the statement's.
    witness: Option<Vec<Words>>,
}

struct Forged {
    narg: Vec<u8>,
    /// NARG offset of the first round message and of the final values.
    first_msg_at: usize,
    evals_at: usize,
}

fn cheat_prove(lay: &Layout, stmt: &[Words], c: &Cheat) -> Result<Forged> {
    let st = statement(lay, stmt);
    let calls = c.witness.as_deref().unwrap_or(stmt);
    let mut tr = jt::prover(&st);
    let shape = Shape::new(calls.len().trailing_zeros() as usize);
    let l = LOG_ROWS + shape.b;
    bind(&mut tr, &st, shape)?;
    tr.grind(g_tau(l));
    let ch = tr.challenges_fp(1 + l);
    let (beta, tau) = (ch[0], ch[1..].to_vec());
    let ins = inputs();
    let mut tabs: Vec<Vec<Fp>> = ins
        .iter()
        .map(|inp| {
            let mut t = vec![zero(); 1 << l];
            t.par_chunks_mut(1 << LOG_ROWS).zip(calls.par_iter()).for_each(|(rows, w)| {
                for i in 0..K {
                    for s in 0..N {
                        rows[s + N * i] = fp(w.get(inp.g)[i * inp.si + s * inp.ss + inp.off]);
                    }
                }
            });
            t
        })
        .collect();
    if let Some(h) = &c.tables {
        h(&mut tabs);
    }
    let mut eq = eq_table(&tau);
    let mut claim = zero();
    let mut r = Vec::with_capacity(l);
    let first_msg_at = tr.narg().len();
    for round in 0..l {
        let half = eq.len() / 2;
        let mut s: [Fp; 4] = (0..half)
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|y| {
                let mut out = [zero(); 4];
                let mut x = [zero(); INPUTS];
                for (t, o) in out.iter_mut().enumerate() {
                    let tt = fp(t as u64);
                    for (k, tab) in tabs.iter().enumerate() {
                        let (a, b) = (tab[2 * y], tab[2 * y + 1]);
                        x[k] = a + tt * (b - a);
                    }
                    let e = eq[2 * y] + tt * (eq[2 * y + 1] - eq[2 * y]);
                    *o = e * constraint(&x, beta);
                }
                out
            })
            .reduce(|| [zero(); 4], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        if s[0] + s[1] != claim {
            if !c.forge_rounds {
                return Err(Error::Witness("cheater: the tables violate a relation"));
            }
            let d = s[0] + s[1] - claim;
            for (t, v) in s.iter_mut().enumerate() {
                *v -= d * (one() - fp(t as u64));
            }
        }
        if c.s0_zero_round == Some(round) {
            let lam = zero() - s[0];
            for (t, v) in s.iter_mut().enumerate() {
                *v += lam * (one() - fp(2 * t as u64));
            }
        }
        debug_assert!(s[0] + s[1] == claim);
        tr.send_fp(&[s[0], s[2], s[3]]);
        tr.grind(g_round(round));
        let rv = tr.challenge_fp();
        claim = interp3(s, rv);
        let fold = |t: &mut Vec<Fp>| {
            let h = t.len() / 2;
            let n: Vec<Fp> = (0..h).into_par_iter().map(|y| t[2 * y] + rv * (t[2 * y + 1] - t[2 * y])).collect();
            *t = n;
        };
        tabs.iter_mut().for_each(fold);
        fold(&mut eq);
        r.push(rv);
    }
    let mut evals: Vec<Fp> = tabs.iter().map(|t| t[0]).collect();
    if let Some(k) = c.fix_eval {
        let want = claim * inv(eq_eval(&tau, &r)).expect("eq ≠ 0");
        let c0 = constraint(&evals, beta);
        let mut e1 = evals.clone();
        e1[k] += one();
        let a = constraint(&e1, beta) - c0;
        evals[k] += (want - c0) * inv(a).expect("C is affine in each input with a nonzero slope");
    }
    if let Some(h) = &c.evals {
        h(&mut evals);
    }
    let evals_at = tr.narg().len();
    tr.send_fp(&evals);
    tr.grind(g_lin());
    let lin = tr.challenges_fp(LOG_ROWS + INPUTS + families().len() - 1);
    let (tau_lin, rho) = split_lin(&lin);
    let (u1, target) = combined_claim(lay, &r[..LOG_ROWS], &evals, &tau_lin, &rho);
    let r_call = &r[LOG_ROWS..];
    let cols: Vec<Vec<u64>> = calls.par_iter().map(|w| w.bits(lay)).collect();
    let wc = super::super::reshape::fold_calls(&cols, r_call, LOG_LOCAL);
    let (r_star, v) = cheat_reshape(&mut tr, u1, wc, target);
    let point: Vec<Fp> = r_star.iter().chain(r_call).copied().collect();
    let lc = eq_claim(&point, v, &shape.bitz());
    let bits = flat_matrix(&cols, shape);
    if c.forge_bitz {
        cheat_bitz(&mut tr, &shape.bitz(), &lc, &bits)?;
    } else {
        bitz::prove(&mut tr, &shape.bitz(), &lc, &bits)?;
    }
    Ok(Forged { narg: tr.narg().to_vec(), first_msg_at, evals_at })
}

/// The reshape sumcheck that never refuses: on a false claim it forges every round consistently with the running
/// claim (s − (s(0) + s(1) − claim)·(1 − X)) and solves the final value v = claim / u1~(r*), so the forgery reaches
/// BitZ (which must then reject the false claim W~_p(r*) = v).
fn cheat_reshape(tr: &mut jt::P<jt::ProverState>, mut u1: Vec<Fp>, mut wc: Vec<Fp>, mut claim: Fp) -> (Vec<Fp>, Fp) {
    use super::super::reshape::g_round as g_reshape;
    let n = u1.len().trailing_zeros() as usize;
    let mut r = Vec::with_capacity(n);
    let fold = |t: &mut Vec<Fp>, rv: Fp| {
        let h = t.len() / 2;
        *t = (0..h).map(|y| t[2 * y] + rv * (t[2 * y + 1] - t[2 * y])).collect();
    };
    for _ in 0..n {
        let h = u1.len() / 2;
        let mut s = [zero(); 3];
        for y in 0..h {
            let (a0, a1, b0, b1) = (u1[2 * y], u1[2 * y + 1], wc[2 * y], wc[2 * y + 1]);
            s[0] += a0 * b0;
            s[1] += a1 * b1;
            s[2] += (a1 + a1 - a0) * (b1 + b1 - b0);
        }
        let d = s[0] + s[1] - claim;
        for (t, v) in s.iter_mut().enumerate() {
            *v -= d * (one() - fp(t as u64));
        }
        tr.send_fp(&[s[0], s[2]]);
        tr.grind(g_reshape());
        let rv = tr.challenge_fp();
        // The quadratic through s(0), s(1), s(2) at rv.
        let i2 = inv(fp(2)).expect("2 ≠ 0");
        let (a, b) = (rv - one(), rv - fp(2));
        claim = s[0] * a * b * i2 - s[1] * rv * b + s[2] * rv * a * i2;
        fold(&mut u1, rv);
        fold(&mut wc, rv);
        r.push(rv);
    }
    let v = if u1[0] == zero() { wc[0] } else { claim * inv(u1[0]).expect("nonzero") };
    tr.send_fp(&[v]);
    (r, v)
}

/// `bitz::prove` with Round 1 forged: µ′ ≡ target (mod p) although the bits' µ′ is not, and fold 0 moved so that
/// Σ cols·folds ≡ µ′ (mod q′). Images, GKR and the post-GKR sumcheck are the honest ones for the real bits.
fn cheat_bitz(tr: &mut jt::P<jt::ProverState>, p: &bitz::Params, claim: &bitz::LinearClaim, bits: &bitz::BitMatrix) -> Result<WClaim> {
    let q = bitz::Q;
    let exact = fold::exact_folds(bits, &claim.rows);
    let mu_true = fold::mu_prime(&claim.cols, &exact);
    let res = mu_true.rem(&arith::Mont::new(q));
    let diff = if claim.target >= res { claim.target - res } else { q - (res - claim.target) };
    let mut mu = mu_true.clone();
    mu.add_assign(&arith::Nat::from_u128(diff));
    tr.send(&fold::encode_mu_prime(&mu));
    let r1 = p.round1();
    tr.grind_par(r1.grind_bits);
    let seed = tr.challenge().to_raw();
    let qp = bprime::sample_prime(seed, r1.a, r1.b).ok_or(Error::Witness("bitz: no prime from the seed"))?.q;
    let rem = arith::RemQ::new(qp);
    let rows: Vec<u128> = claim.rows.iter().map(|&x| rem.rem(x)).collect();
    let mut folds: Vec<u128> = fold::fold_lanes::<2>(bits, &fold::split_weights(&rows))
        .into_iter()
        .map(|[l, h]| fold::join_lanes(l, h).0)
        .collect();
    let mq = arith::Mont::new(qp);
    let cols: Vec<u128> = claim.cols.iter().map(|&x| rem.rem(x)).collect();
    let have = fold::dot_mod(&mq, &cols, &folds);
    let want = mu.rem(&mq);
    let need = if want >= have { want - have } else { qp - (have - want) };
    let delta = mq.mul(need, mq.pow(cols[0], qp - 2));
    folds[0] += delta;
    if folds[0] > (qp - 1) << p.t {
        folds[0] -= qp;
    }
    tr.send(&folds.iter().map(|&x| K::from_raw(x)).collect::<Vec<_>>());
    let comb = Comb::generator();
    let images = comb.pows_below(&rows, 128 - qp.leading_zeros());
    let roots = comb.pows(&folds);
    tr.grind(p.zeta_grind());
    let zeta = tr.challenges(p.s);
    let e = crate::field::eq::eq_table(&zeta);
    let value = e.iter().zip(&roots).fold(K::from_raw(0), |a, (&x, &y)| a + x * y);
    let root = LevelClaim { point_y: Vec::new(), point_c: zeta, value };
    let mut times = forest::GkrTimes::default();
    let leaf = forest::Prover::new(bits, &images, p.mat_log).prove(tr, root, &mut times)?;
    reduce::prove(tr, bits, &images, &leaf, p.post_grind)
}

fn honest_narg(lay: &Layout, cs: &[Words]) -> Vec<u8> {
    cheat_prove(lay, cs, &Cheat::default()).expect("honest proof").narg
}

/// Two calls, call 1's pointwise row (i = 1, slot 17) off by one quotient unit.
fn pointwise_violation(seed: u64) -> Vec<Words> {
    let mut cs = calls(2, seed);
    cs[1].get_mut(Grp::G)[N + 17] += 1;
    assert!(!relations_hold(&cs[1]));
    cs
}

// ---------------------------------------------------------------------------------------------------------------
// A. Forged zerocheck messages and final values (W violates a relation).
// ---------------------------------------------------------------------------------------------------------------

/// A1: rounds forged to stay consistent with the running claim; the last claim absorbed into ŵ's final value.
#[test]
fn a1_forged_rounds_absorbed_in_w_hat() {
    let lay = Layout::new();
    let cs = pointwise_violation(0xa1);
    let f = cheat_prove(&lay, &cs, &Cheat { forge_rounds: true, fix_eval: Some(I_WH), ..Default::default() }).unwrap();
    expect_reject("A1 forged rounds, ŵ final value fixed", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

/// A2: as A1, the round-0 message rewritten to s(0) = 0 (an arbitrary s(0), zero-sum adjustment), G's value fixed.
/// The same proof with the zero word sent as the non-canonical word p (≡ 0) is a decode error.
#[test]
fn a2_arbitrary_s0_and_noncanonical_zero() {
    let lay = Layout::new();
    let cs = pointwise_violation(0xa2);
    let f = cheat_prove(&lay, &cs, &Cheat { forge_rounds: true, s0_zero_round: Some(0), fix_eval: Some(I_G), ..Default::default() }).unwrap();
    let at = f.first_msg_at;
    assert_eq!(&f.narg[at..at + 16], &[0u8; 16], "s(0) = 0 is the first word");
    expect_reject("A2 s(0) = 0, G final value fixed", verdict(&lay, &cs, &f.narg), "µ′ residue");
    let mut n2 = f.narg.clone();
    n2[at..at + 16].copy_from_slice(&P.to_le_bytes());
    expect_reject("A2' s(0) sent as p (non-canonical 0)", verdict(&lay, &cs, &n2), "non-canonical F_p element");
}

/// A3: honest W, honest rounds, one final value moved (t̂1 + 1): the final check fails.
#[test]
fn a3_final_value_not_matching() {
    let lay = Layout::new();
    let cs = calls(2, 0xa3);
    let f = cheat_prove(&lay, &cs, &Cheat { evals: Some(Box::new(|e| e[I_TH] += one())), ..Default::default() }).unwrap();
    expect_reject("A3 t̂1 final value + 1", verdict(&lay, &cs, &f.narg), "zerocheck final evaluation");
}

/// A4: honest W, final values that satisfy the final check but are not W's (ŵ + q, G + 1 cancel in C).
#[test]
fn a4_final_values_consistent_but_false() {
    let lay = Layout::new();
    let cs = calls(2, 0xa4);
    let f = cheat_prove(
        &lay,
        &cs,
        &Cheat {
            evals: Some(Box::new(|e| {
                e[I_WH] += fp(Q as u64);
                e[I_G] += one();
            })),
            ..Default::default()
        },
    )
    .unwrap();
    expect_reject("A4 ŵ + q, G + 1 (C unchanged)", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

/// A5: A1's forgery (u's final value fixed) carried through BitZ: µ′ forged to the claimed residue and fold 0 moved
/// so the reconstruction holds mod q′; the GKR (honest, on the real bits) must then fail.
#[test]
fn a5_forged_rounds_and_forged_bitz_round1() {
    let lay = Layout::new();
    let cs = pointwise_violation(0xa5);
    let f = cheat_prove(&lay, &cs, &Cheat { forge_rounds: true, fix_eval: Some(I_U), forge_bitz: true, ..Default::default() });
    match f {
        Err(e) => eprintln!("[attack] A5: the cheating BitZ prover could not continue: {e:?}"),
        Ok(f) => expect_reject("A5 forged rounds + forged µ′/fold", verdict(&lay, &cs, &f.narg), "lane rejects"),
    }
}

/// A6: Decompose violated (r0 + 1, nothing else); forged rounds, r0's final value fixed.
#[test]
fn a6_decompose_violation_forged() {
    let lay = Layout::new();
    let mut cs = calls(2, 0xa6);
    let i = (0..K * N).find(|&x| cs[0].get(Grp::R0)[x] + 1 < 1 << R0_BITS).unwrap();
    cs[0].get_mut(Grp::R0)[i] += 1;
    assert!(!relations_hold(&cs[0]));
    let f = cheat_prove(&lay, &cs, &Cheat { forge_rounds: true, fix_eval: Some(I_R0), ..Default::default() }).unwrap();
    expect_reject("A6 Decompose violation, r0 final value fixed", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

/// A7: a linear family violated (w + 1 with r0 + 1, so every zerocheck row holds): the prover cannot know ρ or τ_lin
/// when it sends the final values; it shifts w's and r0's values by the same amount (final check kept) as a guess.
#[test]
fn a7_family_violation_with_shifted_values() {
    let lay = Layout::new();
    let mut cs = calls(2, 0xa7);
    let i = (0..K * N).find(|&x| cs[1].get(Grp::R0)[x] + 1 < 2 * GAMMA2 as u64).unwrap();
    cs[1].get_mut(Grp::W)[i] += 1;
    cs[1].get_mut(Grp::R0)[i] += 1;
    assert!(!relations_hold(&cs[1]));
    let f = cheat_prove(
        &lay,
        &cs,
        &Cheat {
            evals: Some(Box::new(|e| {
                e[I_W] -= one();
                e[I_R0] -= one();
            })),
            ..Default::default()
        },
    )
    .unwrap();
    expect_reject("A7 w-family violation, w/r0 values shifted", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

// ---------------------------------------------------------------------------------------------------------------
// B. The broadcast inputs (ẑ_j and ĉ read with stride 0 over the polynomial index).
// ---------------------------------------------------------------------------------------------------------------

/// B1: call 1's pointwise row (i = 1, s = 17) is off by −q; the prover's ẑ_j table gives that row (only) a different
/// ẑ value that makes it hold over F_p. The zerocheck is then honest on the fake tables; only the broadcast
/// structure in the combined claim can catch it.
#[test]
fn b1_per_row_z_hat() {
    let lay = Layout::new();
    let cs = pointwise_violation(0xb1);
    let (i, s) = (1, 17);
    let j = (0..L).find(|&j| cs[1].get(Grp::Ah)[(i * L + j) * N + s] != 0).unwrap();
    let a = fp(cs[1].get(Grp::Ah)[(i * L + j) * N + s]);
    // c0 = −q on the row; moving ẑ_j by δ changes c0 by −Â·δ: δ = −q/Â.
    let delta = zero() - fp(Q as u64) * inv(a).unwrap();
    let row = s + N * i + (1 << LOG_ROWS);
    let f = cheat_prove(&lay, &cs, &Cheat { tables: Some(Box::new(move |t| t[I_ZH + j][row] += delta)), ..Default::default() })
        .expect("the fake tables satisfy every row");
    expect_reject("B1 per-row ẑ (stride-0 input)", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

/// B2: as B1 with ĉ: c0 moves by δ·t̂1 on the row.
#[test]
fn b2_per_row_c_hat() {
    let lay = Layout::new();
    let mut cs = calls(2, 0xb2);
    let (i, s) = (2, (0..N).find(|&s| cs[1].get(Grp::Th)[2 * N + s] != 0).unwrap());
    cs[1].get_mut(Grp::G)[i * N + s] += 1;
    let t = fp(cs[1].get(Grp::Th)[i * N + s]);
    let delta = fp(Q as u64) * inv(t).unwrap();
    let row = s + N * i + (1 << LOG_ROWS);
    let f = cheat_prove(&lay, &cs, &Cheat { tables: Some(Box::new(move |tb| tb[I_CH][row] += delta)), ..Default::default() })
        .expect("the fake tables satisfy every row");
    expect_reject("B2 per-row ĉ (stride-0 input)", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

// ---------------------------------------------------------------------------------------------------------------
// C. Batches: one wrong call among four.
// ---------------------------------------------------------------------------------------------------------------

/// C1: n = 4, only call 3 violates a pointwise row; forged rounds, G's final value fixed.
#[test]
fn c1_one_wrong_call_of_four_forged() {
    let lay = Layout::new();
    let mut cs = calls(4, 0xc1);
    cs[3].get_mut(Grp::G)[3 * N + 200] -= 1;
    let f = cheat_prove(&lay, &cs, &Cheat { forge_rounds: true, fix_eval: Some(I_G), ..Default::default() }).unwrap();
    expect_reject("C1 n = 4, call 3 pointwise violation", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

/// C2: n = 4, only call 2 breaks the ẑ family (ẑ + 1 with G rebalanced on all four polynomials, so every zerocheck
/// row holds): honest prover.
#[test]
fn c2_one_wrong_family_of_four() {
    let lay = Layout::new();
    let mut cs = calls(4, 0xc2);
    let k = (0..L * N).find(|&x| cs[2].get(Grp::Zh)[x] + 1 < 1 << 23).unwrap();
    cs[2].get_mut(Grp::Zh)[k] += 1;
    let (j, s) = (k / N, k % N);
    // ŵ − Σ Â·ẑ changes by −Â_ij: absorb it into ŵ (ŵ + Â mod q) and G (refit's G pass; its family pass fails).
    for i in 0..K {
        let a = cs[2].get(Grp::Ah)[(i * L + j) * N + s];
        cs[2].get_mut(Grp::Wh)[i * N + s] = (cs[2].get(Grp::Wh)[i * N + s] + a) % Q as u64;
    }
    assert!(!refit(&mut cs[2]), "the ẑ (and w) families are off");
    // ŵ moved and w did not, so the w family is off too; every zerocheck row holds.
    let f = cheat_prove(&lay, &cs, &Cheat::default()).expect("every zerocheck row holds");
    expect_reject("C2 n = 4, call 2 family violation", verdict(&lay, &cs, &f.narg), "µ′ residue");
}

// ---------------------------------------------------------------------------------------------------------------
// D. Witness substitution: the statement's W and the prover's W differ.
// ---------------------------------------------------------------------------------------------------------------

/// D1: the statement is a violating W; the prover runs on a valid W′ (the same calls, honest G). The lane accepts
/// (its transcript only binds the statement), and the output claim is W′'s: W's opening must fail.
#[test]
fn d1_prove_for_valid_w_prime_present_violating_w() {
    let lay = Layout::new();
    let bad = pointwise_violation(0xd1);
    let good = calls(2, 0xd1);
    let f = cheat_prove(&lay, &bad, &Cheat { witness: Some(good.clone()), ..Default::default() }).unwrap();
    let c = check(&lay, &bad, &f.narg).expect("the lane's checks do not see W");
    assert_eq!(w_mle(&bit_matrix(&lay, &good), &c.point), c.value, "the claim is W′'s");
    expect_reject("D1 proof for W′, statement W", verdict(&lay, &bad, &f.narg), "opening fails");
}

/// D2: the statement lists calls [A, B]; the prover proves [B, A] (each call valid): only W's opening catches it.
#[test]
fn d2_reordered_calls_in_the_witness() {
    let lay = Layout::new();
    // An odd seed: `calls(n, seed)` seeds TestRng(seed | 1), so an even seed gives call 1 = call 0.
    let cs = calls(2, 0xd3);
    assert_ne!(cs[0], cs[1]);
    let swapped = vec![cs[1].clone(), cs[0].clone()];
    let f = cheat_prove(&lay, &cs, &Cheat { witness: Some(swapped), ..Default::default() }).unwrap();
    expect_reject("D2 statement [A, B], witness [B, A]", verdict(&lay, &cs, &f.narg), "opening fails");
}

// ---------------------------------------------------------------------------------------------------------------
// E. Transcript-level tampering on one honest proof.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn e_transcript_tampering() {
    let lay = Layout::new();
    let cs = calls(2, 0xe1);
    assert_ne!(cs[0], cs[1]);
    let f = cheat_prove(&lay, &cs, &Cheat::default()).unwrap();
    let narg = f.narg.clone();
    let claim = check(&lay, &cs, &narg).expect("honest");
    let m = bit_matrix(&lay, &cs);
    assert_eq!(w_mle(&m, &claim.point), claim.value);

    // Statement substitution: reordered calls, another valid W.
    let swapped = vec![cs[1].clone(), cs[0].clone()];
    expect_reject("E1 statement reordered", verdict(&lay, &swapped, &narg), "lane rejects");
    let other = calls(2, 0xe9);
    expect_reject("E2 statement of another valid W", verdict(&lay, &other, &narg), "lane rejects");
    // Batch size: the same statement read at b = 0 and b = 2.
    for b in [0usize, 2] {
        let v = check_at(&lay, &cs, b, &narg).map(|_| ()).map_err(|e| format!("lane rejects: {e:?}"));
        expect_reject(&format!("E3 replay at b = {b}"), v, "lane rejects");
    }
    // A b = 0 proof of call 0 replayed as the b = 1 statement [A, A].
    let single = vec![cs[0].clone()];
    let n1 = honest_narg(&lay, &single);
    expect_reject("E4 b = 0 proof as [A, A]", verdict(&lay, &[cs[0].clone(), cs[0].clone()], &n1), "lane rejects");
    // Truncated and extended NARG.
    expect_reject("E5 truncated by 1 byte", verdict(&lay, &cs, &narg[..narg.len() - 1]), "lane rejects");
    expect_reject("E6 truncated by 16 bytes", verdict(&lay, &cs, &narg[..narg.len() - 16]), "lane rejects");
    let mut ext = narg.clone();
    ext.extend_from_slice(&[0u8; 16]);
    expect_reject("E7 extended by 16 zero bytes", verdict(&lay, &cs, &ext), "trailing bytes");
    // Non-canonical F_p words: u128::MAX in the first round message, p + canonical value in a final value word
    // (only representable when that value is below 2^128 − p; otherwise any word ≥ p).
    let mut n2 = narg.clone();
    let at = f.first_msg_at;
    n2[at..at + 16].copy_from_slice(&u128::MAX.to_le_bytes());
    expect_reject("E8 round word = 2^128 − 1", verdict(&lay, &cs, &n2), "non-canonical");
    let mut n3 = narg.clone();
    let at = f.evals_at;
    let v = u128::from_le_bytes(n3[at..at + 16].try_into().unwrap());
    let alias = v.checked_add(P).unwrap_or(P);
    n3[at..at + 16].copy_from_slice(&alias.to_le_bytes());
    expect_reject("E9 final value word ≥ p", verdict(&lay, &cs, &n3), "non-canonical");
    // One bit flipped in BitZ's part (the last message words).
    let mut n4 = narg.clone();
    let k = n4.len() - 40;
    n4[k] ^= 1;
    expect_reject("E10 a flipped bit in the last messages", verdict(&lay, &cs, &n4), "lane rejects");
    // Opening on a W with a bit flipped beyond the layout's words (bits the lane never reads).
    // Bit lay.used + 5 of call 1, at flat index x + 2^19·c: row i mod 2^t, column i >> t.
    let i = lay.used + 5 + (1 << LOG_LOCAL);
    let (row, col) = (i & ((1 << m.log_rows()) - 1), i >> m.log_rows());
    let mut words = m.words().to_vec();
    words[((row / 64) << m.log_cols()) + col] ^= 1 << (row % 64);
    let m2 = bitz::BitMatrix::from_words(m.log_rows(), m.log_cols(), words);
    assert_ne!(w_mle(&m2, &claim.point), claim.value, "E11: an unread bit still changes W's opening");
    eprintln!("[attack] E11 unread-bit flip: opening fails");
    // Grind/challenge-dependence: bytes of the NARG are all bound: flip the first byte.
    let mut n5 = narg.clone();
    n5[0] ^= 0x80;
    expect_reject("E12 first byte flipped", verdict(&lay, &cs, &n5), "lane rejects");
}

// ---------------------------------------------------------------------------------------------------------------
// F. What the lane accepts by design: non-canonical representatives and out-of-range comparison operands.
// ---------------------------------------------------------------------------------------------------------------

/// F1: one call carrying, at distinct positions, ŵ + q, w + q (u + 44, r0 + 1), r0 + 2γ₂ (u − 1), ẑ + q, ĉ + q,
/// t̂1 + q, Â + q and c⁺ = c⁻ = 1 at a zero coefficient, quotients refitted. The prime lane accepts it and W opens:
/// those ranges are the F2 lane's / the comparators' to enforce (V3 steps 3, 4, 8; w < q, r0 < 2γ₂, u ≤ 44).
#[test]
fn f1_noncanonical_census_is_accepted() {
    let lay = Layout::new();
    let mut cs = calls(1, 0xf1);
    let w = &mut cs[0];
    let qq = Q as u64;
    let lim = 1u64 << 23;
    let mut log = Vec::new();
    let mut used = std::collections::HashSet::new();
    // ŵ + q (an ŵ below 2^23 − q).
    if let Some(x) = (0..K * N).find(|&x| w.get(Grp::Wh)[x] + qq < lim) {
        w.get_mut(Grp::Wh)[x] += qq;
        used.insert(x % N);
        log.push(format!("ŵ[{x}] + q"));
    }
    // w + q, u + M, r0 + 1 (q = 2γ₂·M + 1, M = W1_MOD).
    if let Some(x) = (0..K * N).find(|&x| w.get(Grp::W)[x] + qq < lim && w.get(Grp::U)[x] + (W1_MOD as u64) < 1 << U_BITS && !used.contains(&(x % N))) {
        w.get_mut(Grp::W)[x] += qq;
        w.get_mut(Grp::U)[x] += W1_MOD as u64;
        w.get_mut(Grp::R0)[x] += 1;
        used.insert(x % N);
        // w ≥ q forces u = 44 exactly: u ≥ 45 needs w ≥ 90γ₂ − γ₂ + 1 > 2^23 − 1, so the widths alone give u ≤ 44.
        log.push(format!("w[{x}] + q (u = {})", w.get(Grp::U)[x]));
    }
    // r0 + 2γ₂, u − 1.
    let g2 = 2 * GAMMA2 as u64;
    if let Some(x) = (0..K * N).find(|&x| w.get(Grp::R0)[x] + g2 < 1 << R0_BITS && w.get(Grp::U)[x] >= 1 && !used.contains(&(x % N))) {
        w.get_mut(Grp::R0)[x] += g2;
        w.get_mut(Grp::U)[x] -= 1;
        used.insert(x % N);
        log.push(format!("r0[{x}] + 2γ₂ (stored r0 ≥ 2γ₂)"));
    }
    // ẑ + q.
    if let Some(k) = (0..L * N).find(|&k| w.get(Grp::Zh)[k] + qq < lim && !used.contains(&(k % N))) {
        w.get_mut(Grp::Zh)[k] += qq;
        used.insert(k % N);
        log.push(format!("ẑ[{k}] + q"));
    }
    // ĉ + q.
    if let Some(k) = (0..N).find(|&k| w.get(Grp::Ch)[k] + qq < lim && !used.contains(&k)) {
        w.get_mut(Grp::Ch)[k] += qq;
        used.insert(k);
        log.push(format!("ĉ[{k}] + q"));
    }
    // t̂1 + q.
    if let Some(x) = (0..K * N).find(|&x| w.get(Grp::Th)[x] + qq < lim && !used.contains(&(x % N))) {
        w.get_mut(Grp::Th)[x] += qq;
        used.insert(x % N);
        log.push(format!("t̂1[{x}] + q"));
    }
    // Â + q.
    if let Some(x) = (0..K * L * N).find(|&x| w.get(Grp::Ah)[x] + qq < lim && !used.contains(&(x % N))) {
        w.get_mut(Grp::Ah)[x] += qq;
        used.insert(x % N);
        log.push(format!("Â[{x}] + q"));
    }
    // c⁺ = c⁻ = 1 where c = 0.
    if let Some(m) = (0..N).find(|&m| w.get(Grp::Cp)[m] == 0 && w.get(Grp::Cn)[m] == 0) {
        w.get_mut(Grp::Cp)[m] = 1;
        w.get_mut(Grp::Cn)[m] = 1;
        log.push(format!("c⁺[{m}] = c⁻[{m}] = 1"));
    }
    assert!(refit(w), "the census witness has in-width quotients");
    eprintln!("[attack] F1 census: {log:?}");
    let narg = honest_narg(&lay, &cs);
    let v = verdict(&lay, &cs, &narg);
    eprintln!("[attack] F1 census verdict: {v:?}");
    assert_eq!(v, Ok(()), "the non-canonical census is accepted by the prime lane (by design)");
}

/// F2 (no proof): no word can leave its range, and no relation can wrap mod p: the layout's words are disjoint and
/// each relation's integer range, recomputed here term by term, is below p.
#[test]
fn f2_layout_disjoint_and_ranges_below_p() {
    let lay = Layout::new();
    let mut spans: Vec<(usize, usize)> = ALL.iter().map(|&g| (lay.base[g as usize], lay.base[g as usize] + Layout::count(g) * Layout::width(g))).collect();
    spans.sort();
    for w in spans.windows(2) {
        assert!(w[0].1 <= w[1].0, "overlapping groups");
    }
    // Every input's word index stays inside its group.
    for inp in inputs() {
        let max = (K - 1) * inp.si + (N - 1) * inp.ss + inp.off;
        assert!(max < Layout::count(inp.g), "{:?} reads past its group", inp.g);
    }
    // Ranges: max |relation| over all in-width words, per relation, below p.
    let m = |g: Grp| (1u128 << Layout::width(g)) - 1;
    let q = Q as u128;
    let pw_pos = m(Grp::Wh) + m(Grp::Ch) * m(Grp::Th) + q * G_OFF as u128;
    let pw_neg = L as u128 * m(Grp::Ah) * m(Grp::Zh) + q * m(Grp::G);
    assert!(pw_pos.max(pw_neg) < P);
    for f in families() {
        let pos = m(f.out) + q * m(f.f);
        let neg = f.cst.iter().map(|&c| c as u128).max().unwrap() + q + f.inputs.iter().map(|(g, mm)| mm.iter().map(|r| r.iter().map(|&c| c as u128).sum::<u128>()).max().unwrap() * m(*g)).sum::<u128>();
        assert!(pos.max(neg) < P, "{:?}", f.out);
        eprintln!("[attack] F2 family {:?}: range < 2^{}", f.out, 128 - pos.max(neg).leading_zeros());
    }
}
