// SPDX-License-Identifier: MIT OR Apache-2.0
//! The F2 circuit on honest witnesses (valid and invalid calls, total semantics) and on forged ones (V10.2).

use super::*;
use super::super::keccak::Shake;
use super::super::reference::{self, Trace};
use super::super::tests::signed;
use super::super::f2::F2_REST_BASE;
use std::sync::OnceLock;

fn circuit() -> &'static (Circuit, CircuitLayout) {
    static C: OnceLock<(Circuit, CircuitLayout)> = OnceLock::new();
    C.get_or_init(|| {
        let t0 = std::time::Instant::now();
        let c = build();
        eprintln!(
            "F2 circuit: {} rows (2^{} padded), {} F2 witness bits in {:?} ({:.2}% of the 2^{} − F2_REST_BASE = {} above the statement), \
             {} permutations, built in {:.1}s",
            c.1.rows,
            c.0.log_rows(),
            c.1.bits,
            c.1.f2,
            100.0 * c.1.bits as f64 / ((1usize << CALL_LOG) - F2_REST_BASE) as f64,
            CALL_LOG,
            (1usize << CALL_LOG) - F2_REST_BASE,
            c.1.keccak_in.len(),
            t0.elapsed().as_secs_f64()
        );
        for (name, r) in &c.1.sections {
            eprintln!("  {name:>10}: {} rows", r.len());
        }
        c
    })
}

struct Call {
    pk: [u8; PK_BYTES],
    mu: [u8; 64],
    sig: [u8; SIG_BYTES],
    t: Trace,
    words: prime::Words,
}

fn call(pk: [u8; PK_BYTES], mu: [u8; 64], sig: [u8; SIG_BYTES]) -> Call {
    let t = reference::verify(&pk, &mu, &sig).expect("fixed streams suffice");
    let words = prime::witness(&t);
    Call { pk, mu, sig, t, words }
}

fn seeded(seed: u64) -> Call {
    let (pk, mu, sig) = signed(seed);
    call(pk, mu, sig)
}

impl Call {
    fn bits_with(&self, words: &prime::Words, out: bool, tweak: &Tweak) -> Vec<u64> {
        gen(&self.pk, &self.mu, &self.sig, None, words, out, tweak).0
    }
    fn honest(&self) -> Vec<u64> {
        call_bits(&self.pk, &self.mu, &self.sig, &self.t, &self.words, self.t.out)
    }
}

/// The first violated row must lie in the named section.
#[track_caller]
fn fails_in(bits: &[u64], section: &str) {
    let (c, lay) = circuit();
    let t0 = std::time::Instant::now();
    match c.check(bits) {
        Ok(()) => panic!("forged witness accepted (expected a violation in {section})"),
        Err(i) => assert_eq!(lay.section_of(i), section, "first violated row {i}"),
    }
    assert!(t0.elapsed().as_secs_f64() < 5.0);
}

#[test]
fn layout_is_the_same_in_both_modes() {
    let (c, lay) = circuit();
    let x = seeded(11);
    let (_, wl) = gen(&x.pk, &x.mu, &x.sig, Some(&x.t), &x.words, x.t.out, &Tweak::default());
    assert_eq!(&wl, lay);
    assert_eq!(lay.rows, c.rows.len());
    assert_eq!(lay.keccak_in.len(), USED_PERMS);
    assert_eq!(perm_order().len(), USED_PERMS);
    assert_eq!(lay.f2.iter().map(|r| r.len()).sum::<usize>(), lay.bits);
    assert!(lay.f2.iter().all(|r| r.end <= 1 << CALL_LOG));
}

/// Every slot the GKR instances cover has Keccak-f of its input as output; the used inputs are the trace's
/// permutations, the rest 0. The slots above the cover are 0 in both regions (V16).
#[test]
fn keccak_slots_are_filled() {
    let x = seeded(12);
    let bits = x.honest();
    let state = |base: usize| -> [u64; 25] { std::array::from_fn(|l| bits[base / 64 + l]) };
    for k in 0..1usize << f2::PERMS_LOG {
        let (ib, ob) = (f2::KECCAK_IN_BASE + (k << f2::STATE_LOG), f2::KECCAK_OUT_BASE + (k << f2::STATE_LOG));
        let mut st = state(ib);
        assert_eq!(st, if k < USED_PERMS { x.t.perms[k] } else { [0; 25] }, "slot {k}");
        if k < super::super::keccak_gkr::KECCAK_COVER {
            super::super::keccak::f1600(&mut st);
        }
        assert_eq!(st, state(ob), "slot {k}");
        for g in 1600..1 << f2::STATE_LOG {
            assert!(!f2::get(&bits, ib + g) && !f2::get(&bits, ob + g), "slot {k} padding");
        }
    }
}

#[test]
fn honest_valid_signatures_satisfy_the_circuit() {
    let (c, lay) = circuit();
    for seed in [1u64, 2, 3] {
        let x = seeded(seed);
        assert!(x.t.out);
        let bits = x.honest();
        let t0 = std::time::Instant::now();
        assert_eq!(c.check(&bits), Ok(()), "seed {seed}");
        eprintln!("check: {:.3}s", t0.elapsed().as_secs_f64());
        for f in [Flag::Hok, Flag::Zok, Flag::Eq, Flag::ExpA, Flag::Ball, Flag::Out] {
            assert!(f2::get(&bits, lay.flag(f)), "seed {seed}: {f:?}");
        }
    }
}

/// The tampered inputs of `mldsa::tests` (and a few more malformed hints): each has an honest witness with out = 0.
#[test]
fn honest_invalid_calls_satisfy_the_circuit_with_out_zero() {
    let (c, lay) = circuit();
    let (pk, mu, sig) = signed(0x7a);
    let hint_at = CTILDE_BYTES + L * Z_POLY_BYTES;
    let mut cases: Vec<(&str, [u8; PK_BYTES], [u8; 64], [u8; SIG_BYTES])> = Vec::new();
    let mut s = sig;
    s[0] ^= 1;
    cases.push(("c̃ bit", pk, mu, s));
    let mut m = mu;
    m[5] ^= 0x10;
    cases.push(("μ bit", pk, m, sig));
    let mut s = sig;
    s[CTILDE_BYTES + 100] ^= 0x04;
    cases.push(("z bit", pk, mu, s));
    let mut s = sig;
    s[CTILDE_BYTES] = 0;
    s[CTILDE_BYTES + 1] = 0;
    s[CTILDE_BYTES + 2] &= !((1u8 << (Z_BITS - 16)) - 1);
    cases.push(("z = γ₁", pk, mu, s));
    let mut p = pk;
    p[40] ^= 0x01;
    cases.push(("t1 bit", p, mu, sig));
    let mut p = pk;
    p[3] ^= 0x80;
    cases.push(("ρ bit", p, mu, sig));
    let mut s = sig;
    s[hint_at + OMEGA] = OMEGA as u8 + 1;
    cases.push(("hint count > ω", pk, mu, s));
    let mut s = sig;
    s[hint_at + OMEGA + K - 1] = 0;
    cases.push(("hint counts decrease", pk, mu, s));
    let mut s = sig;
    s[hint_at + OMEGA - 1] = 7;
    cases.push(("hint padding", pk, mu, s));
    let n0 = sig[hint_at + OMEGA] as usize;
    assert!(n0 >= 2);
    let mut s = sig;
    s[hint_at + 1] = s[hint_at];
    cases.push(("hint repeated index", pk, mu, s));
    let mut s = sig;
    s[hint_at] = 0xff;
    s[hint_at + 1] = 0x10;
    cases.push(("hint decreasing indices", pk, mu, s));
    let mut s = sig;
    s[hint_at + OMEGA + K - 1] = 0xff;
    cases.push(("hint last count 255", pk, mu, s));
    for (name, pk, mu, sig) in cases {
        let x = call(pk, mu, sig);
        assert!(!x.t.out, "{name} must be invalid");
        let bits = x.honest();
        assert_eq!(c.check(&bits), Ok(()), "{name}");
        assert!(!f2::get(&bits, lay.flag(Flag::Out)), "{name}");
        let hok = x.t.hint.is_some();
        assert_eq!(f2::get(&bits, lay.flag(Flag::Hok)), hok, "{name}: hok");
        assert_eq!(f2::get(&bits, lay.flag(Flag::Zok)), x.t.z_ok, "{name}: zok");
        assert_eq!(f2::get(&bits, lay.flag(Flag::Eq)), x.t.ctilde2 == x.t.ctilde, "{name}: eq");
        // And the claim out = 1 is unsatisfiable.
        fails_in(&x.bits_with(&x.words, true, &Tweak::default()), "out");
    }
}

#[test]
fn forged_out_and_flags_are_rejected() {
    let x = seeded(5);
    let tw = Tweak::default();
    // An out bit of 0 on a valid call.
    fails_in(&x.bits_with(&x.words, false, &tw), "out");
    // hok, zok, eq, expA_ok, ball_ok forced to 0 on a valid call (the downstream out follows the forced flag).
    for (f, sec) in [(Flag::Hok, "hint"), (Flag::Zok, "norm"), (Flag::Eq, "challenge"), (Flag::ExpA, "expand_a"), (Flag::Ball, "ball")] {
        let tw = Tweak { force: vec![(f, false)], w1: None };
        fails_in(&x.bits_with(&x.words, false, &tw), sec);
    }
    // hok and zok forced to 1, out forced to 1, on invalid calls.
    let hint_at = CTILDE_BYTES + L * Z_POLY_BYTES;
    let mut s = x.sig;
    s[hint_at + 1] = s[hint_at];
    let bad = call(x.pk, x.mu, s);
    assert!(bad.t.hint.is_none());
    fails_in(&bad.bits_with(&bad.words, false, &Tweak { force: vec![(Flag::Hok, true)], w1: None }), "hint");
    let mut s = x.sig;
    s[CTILDE_BYTES] = 0;
    s[CTILDE_BYTES + 1] = 0;
    s[CTILDE_BYTES + 2] &= !((1u8 << (Z_BITS - 16)) - 1);
    let bad = call(x.pk, x.mu, s);
    assert!(!bad.t.z_ok);
    fails_in(&bad.bits_with(&bad.words, false, &Tweak { force: vec![(Flag::Zok, true)], w1: None }), "norm");
    fails_in(&bad.bits_with(&bad.words, true, &Tweak { force: vec![(Flag::Out, true)], w1: None }), "out");
}

#[test]
fn forged_keccak_and_statement_are_rejected() {
    let (_, lay) = circuit();
    let (c, _) = circuit();
    let x = seeded(6);
    let honest = x.honest();
    let flipped = |at: usize| {
        let mut bits = honest.clone();
        let v = !f2::get(&bits, at);
        f2::set(&mut bits, at, v);
        bits
    };
    // A flipped input-state bit (a later absorbed or squeezed block, the rate and the capacity, the slot padding):
    // that slot's sponge rows fail.
    // (ML-DSA-44's slots: 80 is SampleInBall's first block, 82 the challenge hash's first, 88 its last.)
    let ea = K * L * EXPANDA_BLOCKS;
    for (p, g) in [(3usize, 777usize), (ea + 1, 5), (ea + 2, 1000), (USED_PERMS - 1, 1599), (10, 1700)] {
        let i = c.check(&flipped(lay.keccak_in[p] + g)).expect_err("flipped input bit");
        assert!(lay.keccak_rows[p].contains(&i), "permutation {p}: row {i}");
    }
    // A flipped output bit feeding the next block: the next slot's input row fails.
    for p in [2usize, ea, ea + 5] {
        let i = c.check(&flipped(lay.keccak_out[p] + 300)).expect_err("flipped output bit");
        assert!(lay.keccak_rows[p + 1].contains(&i), "permutation {p}: row {i}");
    }
    // A flipped output bit read by a consumer: c̃′. (An ExpandA sample bit is read by the comparator only near q, and
    // otherwise only by the ExpandA filter (V14), which rejects it: `expand_filter::tests`.)
    // The challenge hash's last block; tr's blocks, then (fixed-length variant, V17) the message's, follow it.
    let challenge_last = USED_PERMS - MSG_BLOCKS - TR_BLOCKS - 1;
    fails_in(&flipped(lay.keccak_out[challenge_last] + 3), "challenge");
    // tr's hash output (V15), read by the tr comparison.
    fails_in(&flipped(lay.keccak_out[USED_PERMS - MSG_BLOCKS - 1] + 100), "tr");
    if MSG_BLOCKS != 0 {
        // The message's hash output (V17), read by the μ comparison.
        fails_in(&flipped(lay.keccak_out[USED_PERMS - 1] + 100), "message");
    }
    // An output slot's padding, and an unused slot's input.
    fails_in(&flipped(lay.keccak_out[20] + 1601), "expand_a");
    let cover = super::super::keccak_gkr::KECCAK_COVER;
    fails_in(&flipped(f2::KECCAK_IN_BASE + ((USED_PERMS + (cover - USED_PERMS) / 2) << f2::STATE_LOG) + 9), "keccak_slots");
    // An unconsumed output bit (the last challenge block's capacity) is the GKR's to reject, not this circuit's.
    assert_eq!(c.check(&flipped(lay.keccak_out[challenge_last] + 1500)), Ok(()));
    // A statement byte changed without updating the witness.
    let flip = |byte: usize, j: usize| {
        let mut bits = honest.clone();
        let at = f2::STMT_BASE + 8 * byte + j;
        let v = !f2::get(&bits, at);
        f2::set(&mut bits, at, v);
        bits
    };
    fails_in(&flip(STMT_PK + 3, 7), "expand_a");
    fails_in(&flip(STMT_PK + 40, 0), "bind");
    fails_in(&flip(STMT_SIG, 0), "ball");
    fails_in(&flip(STMT_SIG + CTILDE_BYTES + 100, 2), "bind");
    fails_in(&flip(STMT_SIG + CTILDE_BYTES + L * Z_POLY_BYTES + 2, 1), "hint");
    fails_in(&flip(STMT_SIG + CTILDE_BYTES + L * Z_POLY_BYTES + OMEGA, 0), "hint");
    fails_in(&flip(STMT_MU + 5, 4), "challenge");
    // tr (V15): a statement tr bit changed without the witness's tr flag.
    fails_in(&flip(STMT_TR + 7, 2), "tr");
    if MSG_BYTES != 0 {
        // The fixed-length variant's message (V17): a changed byte breaks the μ comparison.
        fails_in(&flip(STMT_MSG + 3, 1), "message");
    }
    fails_in(&flip(STMT_OUT, 3), "out");
    // The record tail after the verdict byte (V12.1): every bit is zero, its first and last included.
    fails_in(&flip(STMT_OUT + 1, 0), "out");
    fails_in(&flip((1 << (f2::STMT_LOG - 3)) - 1, 7), "out");
}

#[test]
fn forged_sample_in_ball_is_rejected() {
    let x = seeded(8);
    let tw = Tweak::default();
    // c⁺ = c⁻ = 1 at a nonzero position.
    let m = (0..N).find(|&m| x.t.c[m] == 1).expect("a +1");
    let mut w = x.words.clone();
    w.get_mut(prime::Grp::Cn)[m] = 1;
    fails_in(&x.bits_with(&w, true, &tw), "ball");
    // A skipped acceptable byte: step 0 takes the second acceptable byte instead of the first.
    let mut h = Shake::shake256();
    h.absorb(&x.t.ctilde);
    let stream = h.squeeze(BALL_BLOCKS * 136);
    let signs = u64::from_le_bytes(stream[..8].try_into().unwrap());
    let mut c = [0i8; N];
    let mut p = 8;
    for i in N - TAU..N {
        let mut skip = i == N - TAU;
        let j = loop {
            let j = stream[p];
            p += 1;
            if j as usize <= i {
                if skip {
                    skip = false;
                    continue;
                }
                break j;
            }
        };
        c[i] = c[j as usize];
        c[j as usize] = if (signs >> (i + TAU - N)) & 1 == 1 { -1 } else { 1 };
    }
    assert_ne!(c, x.t.c);
    let mut w = x.words.clone();
    for m in 0..N {
        w.get_mut(prime::Grp::Cp)[m] = (c[m] == 1) as u64;
        w.get_mut(prime::Grp::Cn)[m] = (c[m] == -1) as u64;
    }
    fails_in(&x.bits_with(&w, true, &tw), "ball");
}

#[test]
fn forged_decompose_and_use_hint_are_rejected() {
    let x = seeded(9);
    let tw = Tweak::default();
    let us = x.words.get(prime::Grp::U).to_vec();
    let r0s = x.words.get(prime::Grp::R0).to_vec();
    // (u − 1, R0 + 2γ₂): the prime relation still holds, R0 < 2γ₂ fails.
    let xi = (0..K * N).find(|&i| us[i] >= 1 && r0s[i] + 2 * (GAMMA2 as u64) < 1 << R0_BITS).expect("a coefficient");
    let mut w = x.words.clone();
    w.get_mut(prime::Grp::U)[xi] -= 1;
    w.get_mut(prime::Grp::R0)[xi] += 2 * GAMMA2 as u64;
    fails_in(&x.bits_with(&w, true, &tw), "decompose");
    // A non-canonical w (w + q, or q itself).
    let mut w = x.words.clone();
    w.get_mut(prime::Grp::W)[0] = Q as u64;
    fails_in(&x.bits_with(&w, true, &tw), "decompose");
    // w1′ + M (M = W1_MOD, with b adjusted so the adders still agree): only w1′ < M rejects it. ML-DSA-87's
    // w1′ + 16 does not fit w1′'s 4 bits, so there is nothing to forge there.
    let h = x.t.hint.expect("valid hint");
    let cand = |i: usize| {
        let pos = r0s[i] >= GAMMA2 as u64;
        let hh = h[i / N][i % N] as i64;
        us[i] as i64 + if pos { hh } else { -hh }
    };
    let xi = (0..K * N).find(|&i| (0..=(W1_MOD as i64 - 2).min(19)).contains(&cand(i))).expect("a small w1′");
    if cand(xi) as u32 + W1_MOD < 1 << W1_BITS {
        let tw2 = Tweak { force: vec![], w1: Some((xi, cand(xi) as u32 + W1_MOD, false, true)) };
        fails_in(&x.bits_with(&x.words, true, &tw2), "decompose");
    }
    // The honest override is accepted (the tweak itself is sound).
    let tw3 = Tweak { force: vec![], w1: Some((xi, cand(xi) as u32, false, false)) };
    assert_eq!(circuit().0.check(&x.bits_with(&x.words, true, &tw3)), Ok(()));
    // A wrong w1′ congruence (w1′ + 1 with honest a, b).
    let tw4 = Tweak { force: vec![], w1: Some((xi, cand(xi) as u32 + 1, false, false)) };
    fails_in(&x.bits_with(&x.words, true, &tw4), "decompose");
    // u = M hashed unreduced when h = 0.
    let mut found = false;
    for seed in 9u64..30 {
        let y = seeded(seed);
        let us = y.words.get(prime::Grp::U);
        let h = y.t.hint.expect("valid");
        if let Some(i) = (0..K * N).find(|&i| us[i] == W1_MOD as u64 && !h[i / N][i % N]) {
            // w1′ = M itself where it fits w1′'s bits (ML-DSA-44); else (ML-DSA-87, M = 2^W1_BITS) w1′ = 0 with a = 0:
            // the unreduced sum fails the adder equality either way.
            let forged = if W1_MOD < 1 << W1_BITS { W1_MOD } else { 0 };
            let tw = Tweak { force: vec![], w1: Some((i, forged, false, false)) };
            fails_in(&y.bits_with(&y.words, true, &tw), "decompose");
            found = true;
            break;
        }
    }
    assert!(found, "no u = M coefficient");
}

/// Coverage (V3 "Consistency and coverage", structurally): every F2-region bit and every Keccak input bit is
/// determined by the rows from the bits other proofs fix, so the prover chooses nothing. Fixed from outside the rows:
/// the prime lane's words (its relations and these rows' ranges), the statement region (the statement or, linked, T),
/// the Keccak output slots (the GKR: out = Keccak-f(in)) and UseHint's w1′ (pinned by its adder equation:
/// `lane_use_hint_equals_fips_for_every_w`). A row determines a bit when it is a·b = c with a, b determined and c one
/// undetermined bit, or a linear row 1·e = 0 with e one undetermined bit; rows are swept until nothing changes.
/// UseHint's two helper bits (a, b) are not determined ((0, 0) and (1, 1) both satisfy the adder when w1′ is fixed),
/// nor are the adders' carries that depend on them (8 per coefficient for ML-DSA-44, 2 for ML-DSA-87): they are
/// "tainted", and every row that reads a tainted bit must be a decompose row, so they feed nothing but the adder
/// equality. w1′ itself is pinned by that equality over the integers (w1′ ≡ u ± h mod M and w1′ < M).
#[test]
fn every_f2_bit_is_determined_by_the_rows() {
    let (c, lay) = circuit();
    let plo = prime::Layout::new();
    let n = 1usize << CALL_LOG;
    let mut det = vec![false; n];
    det[PRIME_BASE..PRIME_BASE + plo.used].fill(true);
    det[f2::STMT_BASE..f2::STMT_BASE + (1 << f2::STMT_LOG)].fill(true);
    det[f2::KECCAK_OUT_BASE..f2::KECCAK_OUT_BASE + (1 << (f2::STATE_LOG + f2::PERMS_LOG))].fill(true);
    let mut helpers = std::collections::HashSet::new();
    for &b in &lay.w1p {
        det[b..b + W1_BITS].fill(true);
        helpers.insert(b + W1_BITS);
        helpers.insert(b + W1_BITS + 1);
    }
    // Tainted: a helper, or a bit determined by a row that reads a tainted bit.
    let mut taint = vec![false; n];
    for &h in &helpers {
        det[h] = true;
        taint[h] = true;
    }
    let tainted = |l: &Lin, t: &[bool]| l.bits.iter().any(|&b| t[b as usize]);
    let undet = |l: &Lin, det: &[bool]| l.bits.iter().filter(|&&b| !det[b as usize]).count();
    let mut passes = 0;
    loop {
        passes += 1;
        let mut changed = 0usize;
        for r in &c.rows {
            let one_a = r.a.bits.is_empty() && r.a.one;
            if one_a {
                // 1·b = c: b ⊕ c = 0, linear.
                let e = norm(r.b.clone().xor(&r.c));
                let u: Vec<u32> = e.bits.iter().copied().filter(|&b| !det[b as usize]).collect();
                if u.len() == 1 {
                    det[u[0] as usize] = true;
                    taint[u[0] as usize] = tainted(&e, &taint);
                    changed += 1;
                }
            } else if undet(&r.a, &det) == 0 && undet(&r.b, &det) == 0 {
                let u: Vec<u32> = norm(r.c.clone()).bits.into_iter().filter(|&b| !det[b as usize]).collect();
                if u.len() == 1 {
                    det[u[0] as usize] = true;
                    taint[u[0] as usize] = tainted(&r.a, &taint) || tainted(&r.b, &taint) || tainted(&r.c, &taint);
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
        assert!(passes < 50, "no fixpoint");
    }
    // The input slots the GKR instances cover; above them both regions are proved zero by the zero claims (V16).
    let in_region = f2::KECCAK_IN_BASE..f2::KECCAK_IN_BASE + (super::super::keccak_gkr::KECCAK_COVER << f2::STATE_LOG);
    let filter = f2::ACC_BASE..1 << CALL_LOG;
    let missing: Vec<usize> = in_region.chain(lay.f2.iter().flat_map(|r| r.clone())).chain(filter).filter(|&b| !det[b]).collect();
    assert!(missing.is_empty(), "{} undetermined bits, first {:?} (passes {passes})", missing.len(), &missing[..missing.len().min(8)]);
    // Tainted bits feed only decompose rows; w1′ is not tainted.
    let dec = lay.sections.iter().find(|(s, _)| *s == "decompose").expect("decompose").1.clone();
    for (i, r) in c.rows.iter().enumerate() {
        if [&r.a, &r.b, &r.c].iter().any(|l| tainted(l, &taint)) {
            assert!(dec.contains(&i), "row {i} ({}) reads a bit derived from UseHint's helpers", lay.section_of(i));
        }
    }
    assert!(lay.w1p.iter().all(|&b| (b..b + W1_BITS).all(|x| !taint[x])));
    let nt = taint.iter().filter(|&&t| t).count();
    eprintln!("coverage: every Keccak input bit and all {} F2 bits determined in {passes} passes; {nt} bits derived from UseHint's helpers, read only by decompose rows", lay.bits);
}
