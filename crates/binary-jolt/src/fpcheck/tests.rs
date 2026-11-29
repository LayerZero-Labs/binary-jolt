// SPDX-License-Identifier: MIT OR Apache-2.0
//! fpcheck tests: oracles for the constraints (integer residuals, RISC-V reference, exhaustive
//! uniqueness at narrow width), honest round trips against direct MLE evaluation of the inputs and
//! bits, invalid witnesses, tampered proofs and the Fiat–Shamir census.

use super::design_a::{DesignA, Words};
use super::design_b::{self, catalogue, honest_row, op, DesignB, MTable, Row, ALL_OPS, FLAG_OV, FLAG_Z, MUL_MULHU};
use super::field::{self, fp, mle, Fp, P};
use super::oracle::{residuals_a, residuals_b, riscv_ref, I256};
use super::*;
use crate::protocol::{jt, Error, ProverTr, TestRng, K};

const STATEMENT: &[u8] = b"fpcheck-test";

/// Operands that exercise every boundary of the RV64M rules.
fn edge_words() -> Vec<u64> {
    vec![
        0,
        1,
        2,
        3,
        7,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        0x1_8000_0001,
        (1 << 63) - 1,
        1 << 63,
        (1 << 63) + 1,
        u64::MAX - 1,
        u64::MAX,
        0xffff_ffff_8000_0000,
        0xffff_ffff_ffff_fffe,
        0xdead_beef_0123_4567,
    ]
}

fn rng_word(rng: &mut TestRng) -> u64 {
    // Mostly random, sometimes an edge value, sometimes small.
    match rng.next_u64() % 8 {
        0 => edge_words()[(rng.next_u64() % edge_words().len() as u64) as usize],
        1 => rng.next_u64() % 9,
        2 => (rng.next_u64() as i64 >> (rng.next_u64() % 64)) as u64,
        _ => rng.next_u64(),
    }
}

// ------------------------------------------------------------------------------------------------
// Input and bit oracles: values from the rows' bits through the Input terms, independent of load.
// ------------------------------------------------------------------------------------------------

/// Bit f of column c on row j, from the row's words.
type BitFn<'a> = dyn Fn(usize, usize, u32) -> u64 + 'a;

fn input_value(input: &Input, bit: &BitFn<'_>, j: usize) -> Fp {
    input.terms.iter().fold(field::zero(), |acc, t| if bit(j, t.column, t.bit) == 1 { acc + Input::coeff(t) } else { acc })
}

fn check_claims<S: System>(sys: &S, bit: &BitFn<'_>, n: usize, claims: &Claims, bc: &BitClaim) {
    for (k, input) in sys.inputs().iter().enumerate() {
        let table: Vec<Fp> = (0..n).map(|j| input_value(input, bit, j)).collect();
        assert_eq!(mle(&table, &claims.point), claims.evals[k], "input {} at the point", input.name);
    }
    let mut sum = field::zero();
    for (c, col) in sys.columns().iter().enumerate() {
        for f in 0..col.width {
            let table: Vec<Fp> = (0..n).map(|j| fp(bit(j, c, f))).collect();
            sum += bc.weights[c][f as usize] * mle(&table, &bc.point);
        }
    }
    assert_eq!(sum, bc.value, "the combined bit claim holds on the bits");
    assert_eq!(bc.point, claims.point);
}

fn bits_a<'a>(w: &'a Words<'a>) -> impl Fn(usize, usize, u32) -> u64 + 'a {
    move |j, c, f| [w.a[j], w.b[j], w.lo[j], w.hi[j]][c] >> f & 1
}

fn bits_b<'a>(t: &'a MTable) -> impl Fn(usize, usize, u32) -> u64 + 'a {
    move |j, c, f| [t.x[j], t.y[j], t.w[j], t.q[j], t.r[j], t.d[j], t.k[j] as u64, t.flags[j] as u64][c] >> f & 1
}

// ------------------------------------------------------------------------------------------------
// Proof helpers.
// ------------------------------------------------------------------------------------------------

fn prove_all<S: System>(sys: &S, w: &S::Witness<'_>, cfg: Config) -> (Vec<u8>, Claims, BitClaim) {
    let mut p = jt::prover(STATEMENT);
    let claims = prove_with(&mut p, sys, w, cfg).expect("prove");
    let bc = combine_prove(&mut p, sys, &claims);
    (p.narg().to_vec(), claims, bc)
}

fn verify_all<S: System>(sys: &S, narg: &[u8], log_n: usize) -> crate::protocol::Result<(Claims, BitClaim)> {
    let mut v = jt::verifier(STATEMENT, narg);
    let claims = verify(&mut v, sys, log_n)?;
    let bc = combine_verify(&mut v, sys, &claims)?;
    v.finish()?;
    Ok((claims, bc))
}

/// Honest round trip under several prover configurations: identical bytes, accepted, and claims
/// that match the oracle.
fn round_trip<S: System>(sys: &S, w: &S::Witness<'_>, bit: &BitFn<'_>) -> Vec<u8> {
    let l = sys.log_len(w);
    let mut first: Option<Vec<u8>> = None;
    for s in [0, 1, 2, 3, 30] {
        let (narg, claims, bc) = prove_all(sys, w, Config { small_rounds: s });
        match &first {
            Some(f) => assert_eq!(&narg, f, "l={l} small_rounds={s}: the configuration changed the proof"),
            None => {
                let (vc, vbc) = verify_all(sys, &narg, l).expect("honest proof accepted");
                assert_eq!(vc, claims);
                assert_eq!(vbc, bc);
                check_claims(sys, bit, 1 << l, &claims, &bc);
                first = Some(narg);
            }
        }
    }
    first.unwrap()
}

fn rejects<S: System>(sys: &S, w: &S::Witness<'_>) -> bool {
    let l = sys.log_len(w);
    let (narg, _, _) = prove_all(sys, w, Config::for_inputs(sys.inputs().len()));
    verify_all(sys, &narg, l).is_err()
}

// ------------------------------------------------------------------------------------------------
// Design A.
// ------------------------------------------------------------------------------------------------

struct OwnedWords {
    a: Vec<u64>,
    b: Vec<u64>,
    lo: Vec<u64>,
    hi: Vec<u64>,
}

impl OwnedWords {
    fn honest(l: usize, rng: &mut TestRng) -> Self {
        let n = 1 << l;
        let edges = edge_words();
        let mut w = OwnedWords { a: vec![0; n], b: vec![0; n], lo: vec![0; n], hi: vec![0; n] };
        for j in 0..n {
            let (a, b) = if j < edges.len() && l >= 4 { (edges[j], edges[edges.len() - 1 - j]) } else { (rng_word(rng), rng_word(rng)) };
            w.set(j, a, b, a as u128 * b as u128);
        }
        w
    }
    fn set(&mut self, j: usize, a: u64, b: u64, l: u128) {
        self.a[j] = a;
        self.b[j] = b;
        self.lo[j] = l as u64;
        self.hi[j] = (l >> 64) as u64;
    }
    fn view(&self) -> Words<'_> {
        Words { a: &self.a, b: &self.b, lo: &self.lo, hi: &self.hi }
    }
}

#[test]
fn design_a_honest_round_trips() {
    let mut rng = TestRng(0xa11ce);
    let sys = DesignA::new();
    for l in 1..=10 {
        let w = OwnedWords::honest(l, &mut rng);
        for j in 0..1 << l {
            assert!(residuals_a(w.a[j], w.b[j], w.lo[j], w.hi[j]).iter().all(I256::is_zero));
        }
        let view = w.view();
        round_trip(&sys, &view, &bits_a(&view));
    }
}

#[test]
fn design_a_fp_constraints_match_integer_residuals() {
    let mut rng = TestRng(0xa0c);
    let sys = DesignA::new();
    let mut ints = [0u128; 6];
    for i in 0..20000 {
        let (a, b, lo, hi) = (rng_word(&mut rng), rng_word(&mut rng), rng_word(&mut rng), rng_word(&mut rng));
        let (lo, hi) = if i % 2 == 0 { (lo, hi) } else { let p = a as u128 * b as u128; (p as u64 ^ (lo & 1), (p >> 64) as u64) };
        let w = Words { a: &[a], b: &[b], lo: &[lo], hi: &[hi] };
        sys.load(&w, 0, &mut ints);
        let x: Vec<Fp> = ints.iter().map(|&v| field::fp_u(v)).collect();
        let r = residuals_a(a, b, lo, hi);
        let beta1 = fp(7 + i);
        assert_eq!(sys.eval(&x, &[field::one(), field::zero()], 1), r[0].to_fp());
        assert_eq!(sys.eval(&x, &[field::one(), beta1], 1), r[0].to_fp() + beta1 * r[1].to_fp());
    }
}

#[test]
fn design_a_rejects_wrong_words_and_the_alias() {
    let mut rng = TestRng(0xbad);
    let sys = DesignA::new();
    let l = 7;
    let corrupt = |f: &dyn Fn(&mut OwnedWords, usize)| {
        let mut rng = TestRng(0xbad);
        let mut w = OwnedWords::honest(l, &mut rng);
        let j = 77;
        f(&mut w, j);
        assert!(!residuals_a(w.a[j], w.b[j], w.lo[j], w.hi[j]).iter().all(I256::is_zero), "the oracle sees the corruption");
        w
    };
    // Wrong lo, wrong hi (one bit each), wrong operand.
    type Corrupt<'a> = &'a dyn Fn(&mut OwnedWords, usize);
    let cases: [(&str, Corrupt<'_>); 5] = [
        ("lo", &|w: &mut OwnedWords, j: usize| w.lo[j] ^= 1 << 17),
        ("lo0", &|w: &mut OwnedWords, j: usize| w.lo[j] ^= 1),
        ("hi", &|w: &mut OwnedWords, j: usize| w.hi[j] ^= 1 << 63),
        ("hi+1", &|w: &mut OwnedWords, j: usize| w.hi[j] = w.hi[j].wrapping_add(1)),
        ("a", &|w: &mut OwnedWords, j: usize| w.a[j] ^= 4),
    ];
    for (name, f) in cases {
        let w = corrupt(f);
        assert!(rejects(&sys, &w.view()), "wrong {name} accepted");
    }
    // The alias L = A·B + p: c_0 ≡ 0 mod p, caught only by the parity constraint.
    let mut w = OwnedWords::honest(l, &mut rng);
    let j = 5;
    let (a, b) = (3u64, 5u64);
    w.set(j, a, b, 15 + P);
    let r = residuals_a(a, b, w.lo[j], w.hi[j]);
    assert_eq!(r[0].to_fp(), field::zero(), "the alias vanishes mod p");
    assert!(!r[0].is_zero() && !r[1].is_zero());
    assert!(rejects(&sys, &w.view()), "alias accepted with the parity constraint");
    let loose = DesignA::without_parity();
    let view = w.view();
    let (narg, _, _) = prove_all(&loose, &view, Config::for_inputs(3));
    assert!(verify_all(&loose, &narg, l).is_ok(), "without parity the alias is accepted (the reason for the parity row)");
    // The same alias at the largest product with room for it: A·B < 2^128 − p = C.
    let c = 0u128.wrapping_sub(P);
    let mut w = OwnedWords::honest(l, &mut rng);
    let (a, b) = (0xffff_a7f6u64, 1u64);
    assert!((a as u128) * (b as u128) < c);
    w.set(9, a, b, a as u128 * b as u128 + P);
    assert!(rejects(&sys, &w.view()));
}

// ------------------------------------------------------------------------------------------------
// Design B: constraint oracles.
// ------------------------------------------------------------------------------------------------

fn all_ops() -> impl Iterator<Item = u32> {
    0..op::COUNT
}

/// The F_p values of the active constraints of an instance, against the integer residuals.
/// The instance reads only the op bits of its set (M15: the others are 0 on every row), so the
/// oracle sees the row with the other op bits cleared.
fn check_row_against_oracle(sys: &DesignB, row: &Row) -> Vec<I256> {
    let row = &Row { k: row.k & sys.ops(), ..*row };
    let ints: Vec<I256> = residuals_b::<I256>(64, row);
    let active: Vec<I256> = catalogue().iter().zip(&ints).filter(|(c, _)| c.1 & sys.ops() != 0).map(|(_, &v)| v).collect();
    let mut x = vec![field::zero(); sys.inputs().len()];
    sys.row_inputs(row, &mut x);
    let fps = sys.eval_each(&x);
    assert_eq!(fps.len(), active.len());
    for ((v, f), name) in active.iter().zip(&fps).zip(design_b::constraint_names(sys.ops())) {
        assert_eq!(v.to_fp(), *f, "{name} on {row:x?}");
    }
    active
}

#[test]
fn honest_rows_follow_the_isa_and_satisfy_every_constraint() {
    let mut rng = TestRng(0x15a);
    let full = DesignB::new(ALL_OPS);
    let edges = edge_words();
    let mut pairs: Vec<(u64, u64)> = edges.iter().flat_map(|&x| edges.iter().map(move |&y| (x, y))).collect();
    for _ in 0..2000 {
        pairs.push((rng_word(&mut rng), rng_word(&mut rng)));
    }
    for o in all_ops() {
        for &(x, y) in &pairs {
            let row = honest_row(Some(o), x, y);
            assert_eq!(row.w, riscv_ref(o, 64, x, y), "{} {x:#x} {y:#x}", op::NAMES[o as usize]);
            let res = check_row_against_oracle(&full, &row);
            assert!(res.iter().all(I256::is_zero), "{} {x:#x} {y:#x}: {res:?}", op::NAMES[o as usize]);
            let single = DesignB::new(1 << o);
            assert!(check_row_against_oracle(&single, &row).iter().all(I256::is_zero));
        }
    }
    // Padding rows satisfy everything, whatever their words.
    for &(x, y) in &pairs[..50] {
        let mut row = honest_row(None, x, y);
        row.w = x ^ y;
        row.q = y;
        row.flags = FLAG_Z | FLAG_OV;
        assert!(check_row_against_oracle(&full, &row).iter().all(I256::is_zero));
    }
}

#[test]
fn fp_constraints_match_integer_residuals_on_arbitrary_rows() {
    let mut rng = TestRng(0x0ac1e);
    for ops in [ALL_OPS, MUL_MULHU, 1 << op::DIVW, 1 << op::MULHSU | 1 << op::REMUW] {
        let sys = DesignB::new(ops);
        for _ in 0..3000 {
            let row = Row {
                x: rng_word(&mut rng),
                y: rng_word(&mut rng),
                w: rng_word(&mut rng),
                q: rng_word(&mut rng),
                r: rng_word(&mut rng),
                d: rng_word(&mut rng),
                k: (rng.next_u64() as u16 & ALL_OPS) & if rng.next_u64().is_multiple_of(2) { 1 << (rng.next_u64() % 13) } else { u16::MAX },
                flags: (rng.next_u64() % 4) as u8,
            };
            check_row_against_oracle(&sys, &row);
        }
    }
}

#[test]
fn column_loads_match_row_reads() {
    let mut rng = TestRng(0x10ad);
    for ops in [ALL_OPS, MUL_MULHU, 1 << op::DIVW, 1 << op::MULHSU | 1 << op::REMUW, 1 << op::REM] {
        let sys = DesignB::new(ops);
        let rows: Vec<Row> = (0..64)
            .map(|_| Row {
                x: rng_word(&mut rng),
                y: rng_word(&mut rng),
                w: rng_word(&mut rng),
                q: rng_word(&mut rng),
                r: rng_word(&mut rng),
                d: rng_word(&mut rng),
                k: rng.next_u64() as u16 & ALL_OPS,
                flags: (rng.next_u64() % 4) as u8,
            })
            .collect();
        let t = MTable::from_rows(&rows);
        let m = sys.inputs().len();
        let (mut a, mut b) = (vec![0u128; m], vec![0u128; m]);
        for (j, row) in rows.iter().enumerate() {
            assert_eq!(sys.load(&t.view(), j, &mut a), sys.row_ints(row, &mut b));
            assert_eq!(a, b);
            // Each integer is the input's linear form on the row's bits.
            let bit = bits_b(&t);
            for (k, input) in sys.inputs().iter().enumerate() {
                assert_eq!(field::fp_u(a[k]), input_value(input, &bit, j), "{}", input.name);
            }
        }
    }
}

/// `reads(mask)` lists every input the evaluation reads under `mask`: changing the others never
/// changes the value.
#[test]
fn evaluation_reads_only_the_declared_inputs() {
    let mut rng = TestRng(0x4ead);
    for ops in [ALL_OPS, MUL_MULHU, 1 << op::DIVW | 1 << op::MULW, 1 << op::MULHSU | 1 << op::REMUW | 1 << op::DIV] {
        let sys = DesignB::new(ops);
        let m = sys.inputs().len();
        let nc = sys.num_constraints();
        for it in 0..3000 {
            let mask = if it % 3 == 0 { 1u32 << (rng.next_u64() % 13) } else { rng.next_u64() as u32 & 0x1fff } & ops as u32;
            let beta: Vec<Fp> = (0..nc).map(|_| fp(rng.next_u64())).collect();
            let x: Vec<Fp> = (0..m).map(|_| field::fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128)).collect();
            let reads = sys.reads(mask);
            let y: Vec<Fp> = x.iter().enumerate().map(|(k, &v)| if reads >> k & 1 == 1 { v } else { fp(rng.next_u64()) }).collect();
            assert_eq!(sys.eval(&x, &beta, mask), sys.eval(&y, &beta, mask), "ops {ops:#x} mask {mask:#x}");
        }
    }
}

/// Every residual stays strictly inside (−p, p) on bit-valued rows, except the two unsigned
/// product bodies, which stay in [−(2^128 − 1), (2^64 − 1)^2] (their only alias is −p).
#[test]
fn residuals_stay_inside_the_exactness_ranges() {
    let corners = [0u64, 1, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, 1 << 63, u64::MAX - 1, u64::MAX];
    let mut rng = TestRng(0x7a9e);
    let p = I256::from_u128(P);
    let lo_mul = -I256::from_u128(u128::MAX);
    let hi_mul = I256::from_u128(u64::MAX as u128 * u64::MAX as u128);
    let names: Vec<&str> = catalogue().iter().map(|c| c.0).collect();
    let mut count = 0usize;
    for o in all_ops() {
        for _ in 0..4000 {
            let pick = |rng: &mut TestRng| corners[(rng.next_u64() % corners.len() as u64) as usize];
            let row = Row {
                x: pick(&mut rng),
                y: pick(&mut rng),
                w: pick(&mut rng),
                q: pick(&mut rng),
                r: pick(&mut rng),
                d: pick(&mut rng),
                k: 1 << o,
                flags: (rng.next_u64() % 4) as u8,
            };
            for (v, name) in residuals_b::<I256>(64, &row).into_iter().zip(&names) {
                count += 1;
                if *name == "mul" || *name == "mulhu" {
                    assert!(lo_mul <= v && v <= hi_mul, "{name} on {row:x?}");
                } else {
                    assert!(-p < v && v < p, "{name} out of (−p, p) on {row:x?}: {v:?}");
                }
            }
        }
    }
    assert!(count > 1_000_000);
}

/// At word width 4 (half width 2), the constraints of each op admit exactly the RV64M result for
/// w, for every operand pair, over every choice of the auxiliary words and flags (completeness
/// and uniqueness of the constraint system, independent of field arithmetic).
#[test]
fn constraints_determine_the_result_exhaustively_at_width_4() {
    const N: u32 = 4;
    const M: u64 = 1 << N;
    // Constraints that read w; the others are checked once per auxiliary tuple.
    let reads_w: Vec<bool> = catalogue().iter().map(|c| c.0.starts_with("out.") || c.0 == "sext" || c.0.starts_with("mul")).collect();
    for o in all_ops() {
        let division = !matches!(o, op::MUL | op::MULH | op::MULHSU | op::MULHU | op::MULW);
        // W-form divisions read only the low halves of Q, R and D.
        let aux = if matches!(o, op::DIVW | op::DIVUW | op::REMW | op::REMUW) { 1 << (N / 2) } else { M };
        let (qs, rs, ds, fls) = if division { (aux, aux, aux, 4u8) } else { (M, 1, 1, 1) };
        for x in 0..M {
            for y in 0..M {
                let expect = riscv_ref(o, N, x, y) & (M - 1);
                let mut found = std::collections::BTreeSet::new();
                for q in 0..qs {
                    for r in 0..rs {
                        for d in 0..ds {
                            for flags in 0..fls {
                                let mut row = Row { x, y, w: 0, q, r, d, k: 1 << o, flags };
                                let base = residuals_b::<i128>(N, &row);
                                if base.iter().zip(&reads_w).any(|(v, &rw)| !rw && *v != 0) {
                                    continue;
                                }
                                for w in 0..M {
                                    row.w = w;
                                    if residuals_b::<i128>(N, &row).iter().all(|v| *v == 0) {
                                        found.insert(w);
                                    }
                                }
                            }
                        }
                    }
                }
                assert_eq!(found.into_iter().collect::<Vec<_>>(), vec![expect], "{} x={x} y={y}", op::NAMES[o as usize]);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Design B: protocol.
// ------------------------------------------------------------------------------------------------

/// A table of honest rows: ops drawn from `ops` (and padding rows), operands random or edge.
fn honest_table(l: usize, ops: u16, rng: &mut TestRng) -> MTable {
    let list: Vec<u32> = all_ops().filter(|&o| ops >> o & 1 == 1).collect();
    let edges = edge_words();
    let rows: Vec<Row> = (0..1usize << l)
        .map(|j| {
            let o = if rng.next_u64().is_multiple_of(8) { None } else { Some(list[(rng.next_u64() % list.len() as u64) as usize]) };
            let (x, y) = if j < 2 * edges.len() && rng.next_u64().is_multiple_of(2) {
                (edges[j % edges.len()], edges[(j / 2) % edges.len()])
            } else {
                (rng_word(rng), rng_word(rng))
            };
            honest_row(o, x, y)
        })
        .collect();
    MTable::from_rows(&rows)
}

#[test]
fn design_b_honest_round_trips() {
    let mut rng = TestRng(0xb0b);
    for ops in [ALL_OPS, MUL_MULHU, 1 << op::DIV, 1 << op::REMW | 1 << op::MULH, (1 << op::MULW) | (1 << op::DIVUW)] {
        let sys = DesignB::new(ops);
        // Degree 4 (5 with eq) only with a signed division (DIV, REM, DIVW, REMW).
        assert_eq!(sys.degree(), if ops & 0xaa0 != 0 { 4 } else { 3 }, "ops {ops:#x}");
        for l in 1..=8 {
            let t = honest_table(l, ops, &mut rng);
            round_trip(&sys, &t.view(), &bits_b(&t));
        }
    }
    // A table of padding rows only (every pair is skipped by the mask).
    let sys = DesignB::new(ALL_OPS);
    let t = MTable::from_rows(&(0..64).map(|j| honest_row(None, j, 3 * j)).collect::<Vec<_>>());
    round_trip(&sys, &t.view(), &bits_b(&t));
}

/// One corrupted row of op `o` per case: (name, row). Each violates the relation for its k bits.
fn invalid_rows() -> Vec<(&'static str, Row)> {
    let mut v = Vec::new();
    let mut mul = honest_row(Some(op::MUL), 0x1234_5678_9abc_def1, 0xfedc_ba98_7654_3211);
    mul.w ^= 1 << 9;
    v.push(("MUL wrong lo", mul));
    let mut mul = honest_row(Some(op::MUL), 0x1234_5678_9abc_def1, 0xfedc_ba98_7654_3211);
    mul.q = mul.q.wrapping_add(1);
    v.push(("MUL wrong hi", mul));
    // The alias W + 2^64 Q = X·Y + p (X·Y = 15 < C): only the parity constraint catches it.
    let alias = 15u128 + P;
    v.push(("MUL alias +p", Row { x: 3, y: 5, w: alias as u64, q: (alias >> 64) as u64, k: 1 << op::MUL, ..Row::default() }));
    v.push(("MULHU alias +p", Row { x: 3, y: 5, q: alias as u64, w: (alias >> 64) as u64, k: 1 << op::MULHU, ..Row::default() }));
    let mut mulh = honest_row(Some(op::MULH), u64::MAX, 7);
    mulh.w = 0; // unsigned high half instead of the signed one
    v.push(("MULH unsigned high half", mulh));
    let mut mulw = honest_row(Some(op::MULW), 0x8000_0000, 1);
    mulw.w &= 0xffff_ffff; // not sign-extended
    v.push(("MULW without sign extension", mulw));
    // Flag mismatch: the k bits say MUL, the words are MULHU's.
    let mut swapped = honest_row(Some(op::MULHU), 0x1234_5678_9abc_def1, 0xfedc_ba98_7654_3211);
    swapped.k = 1 << op::MUL;
    v.push(("k says MUL, words of MULHU", swapped));
    let mut divrem = honest_row(Some(op::REMU), 100, 7);
    divrem.k = 1 << op::DIVU;
    v.push(("k says DIVU, w is the remainder", divrem));
    // Wrong quotient / remainder.
    let mut q1 = honest_row(Some(op::DIVU), 100, 7);
    q1.q += 1;
    q1.w = q1.q;
    q1.r = q1.r.wrapping_sub(7);
    v.push(("DIVU quotient + 1", q1));
    let mut range = honest_row(Some(op::DIVU), 100, 7);
    range.q -= 1;
    range.w = range.q;
    range.r += 7;
    range.d = range.d.wrapping_sub(7);
    v.push(("DIVU remainder >= divisor", range));
    let mut absr = honest_row(Some(op::DIV), 14, (-7i64) as u64);
    absr.q = u64::MAX;
    absr.w = absr.q;
    absr.r = 7;
    absr.d = u64::MAX;
    v.push(("DIV remainder = |y|", absr));
    let mut floor = honest_row(Some(op::DIV), (-7i64) as u64, 2);
    floor.q = (-4i64) as u64;
    floor.w = floor.q;
    floor.r = 1;
    floor.d = 0;
    v.push(("DIV floor division", floor));
    let mut sign = honest_row(Some(op::REM), 7, 2);
    sign.q = 4;
    sign.r = u64::MAX;
    sign.w = sign.r;
    sign.d = 0;
    v.push(("REM remainder of the wrong sign", sign));
    let mut div0 = honest_row(Some(op::DIVU), 9, 0);
    div0.q = 0;
    div0.w = 0;
    v.push(("DIVU by zero with q != 2^64 - 1", div0));
    let mut z_forged = honest_row(Some(op::DIVU), 9, 4);
    (z_forged.q, z_forged.r, z_forged.flags, z_forged.d) = (u64::MAX, 9, FLAG_Z, 0);
    z_forged.w = z_forged.q;
    v.push(("z set with a nonzero divisor", z_forged));
    let mut z_missing = honest_row(Some(op::DIVU), 9, 0);
    z_missing.flags = 0;
    v.push(("z clear with a zero divisor", z_missing));
    let mut ov_missing = honest_row(Some(op::DIV), 1 << 63, u64::MAX);
    ov_missing.flags = 0;
    v.push(("ov clear at the overflow", ov_missing));
    let mut ov_forged = honest_row(Some(op::DIV), 1 << 63, 1);
    ov_forged.flags = FLAG_OV;
    v.push(("ov set off the overflow", ov_forged));
    let mut dw64 = honest_row(Some(op::DIVW), (-8i64) as u64, 3);
    dw64.w = ((-8i64) / 3) as u64 & 0xffff_ffff;
    v.push(("DIVW with a 64-bit answer", dw64));
    let mut divw = honest_row(Some(op::DIVW), 0x8000_0000, 0xffff_ffff);
    divw.flags = 0;
    v.push(("DIVW ov clear at the 32-bit overflow", divw));
    let mut remuw = honest_row(Some(op::REMUW), 0x1_0000_0009, 0x1_0000_0004);
    remuw.w = 9 % 4 + 7;
    v.push(("REMUW wrong remainder", remuw));
    v
}

#[test]
fn design_b_rejects_invalid_witnesses() {
    let sys = DesignB::new(ALL_OPS);
    for (name, row) in invalid_rows() {
        let res = check_row_against_oracle(&sys, &row);
        assert!(res.iter().any(|v| !v.is_zero()), "{name}: the oracle sees no violation");
        let mut rng = TestRng(0xbad0 + name.len() as u64);
        let l = 6;
        let mut t = honest_table(l, ALL_OPS, &mut rng);
        t.set(37, row);
        assert!(rejects(&sys, &t.view()), "{name}: accepted");
        // The op's own specialized instance rejects it too.
        let single = DesignB::new(row.k);
        assert!(rejects(&single, &t.view()), "{name}: accepted by its op instance");
    }
    // The unsigned-product alias vanishes mod p in the product constraint; only parity rejects it.
    for (name, row) in invalid_rows().into_iter().filter(|(n, _)| n.contains("alias")) {
        let res = check_row_against_oracle(&sys, &row);
        let names = design_b::constraint_names(ALL_OPS);
        let nonzero: Vec<&str> = res.iter().zip(&names).filter(|(v, _)| v.to_fp() != field::zero()).map(|(_, &n)| n).collect();
        let own = if row.k == 1 << op::MUL { "mul.par" } else { "mulhu.par" };
        assert_eq!(nonzero, vec![own], "{name}");
    }
}

#[test]
fn tampered_or_truncated_proofs_are_rejected() {
    let mut rng = TestRng(0x7a3);
    let sys = DesignB::new(MUL_MULHU);
    let l = 5;
    let t = honest_table(l, MUL_MULHU, &mut rng);
    let (narg, _, _) = prove_all(&sys, &t.view(), Config::for_inputs(sys.inputs().len()));
    assert!(verify_all(&sys, &narg, l).is_ok());
    for pos in (0..narg.len()).step_by(narg.len() / 23) {
        let mut bad = narg.clone();
        bad[pos] ^= 0x10;
        assert!(verify_all(&sys, &bad, l).is_err(), "byte {pos} flipped");
    }
    assert!(verify_all(&sys, &narg[..narg.len() - 1], l).is_err());
    // Another op set (degree 4 instead of 3) or ℓ (round count) is another statement.
    assert!(verify_all(&DesignB::new(ALL_OPS), &narg, l).is_err());
    assert!(verify_all(&sys, &narg, l - 1).is_err());
    assert!(verify_all(&sys, &narg, l + 1).is_err());
    // A non-canonical F_p word (raw p) in place of the first round message is a decode error.
    let mut p = jt::prover(STATEMENT);
    p.label(&header(&sys.label(), 1));
    p.grind(super::prove::g_tau(1, sys.num_constraints()));
    let _ = crate::protocol::ProverTr::challenges(&mut p, sys.num_constraints());
    crate::protocol::ProverTr::send(&mut p, &[K::from_raw(P); 4]);
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(STATEMENT, &narg);
    assert_eq!(verify(&mut v, &sys, 1).err(), Some(Error::Decode("non-canonical F_p element")));
}

/// The scalar, native-lane (AVX-512 IFMA on x86) and portable-lane evaluations give the same proof.
#[test]
fn evaluation_modes_produce_identical_proofs() {
    use super::lanes::{Mode, FORCE};
    let mut rng = TestRng(0x1a2e);
    let modes = [Mode::Scalar, Mode::Native, Mode::Portable];
    let check = |name: &str, f: &dyn Fn() -> Vec<u8>| {
        let proofs: Vec<Vec<u8>> = modes
            .iter()
            .map(|&mode| {
                FORCE.with(|c| c.set(Some(mode)));
                let narg = f();
                FORCE.with(|c| c.set(None));
                narg
            })
            .collect();
        assert!(proofs.iter().all(|p| p == &proofs[0]), "{name}: the evaluation modes disagree");
    };
    for l in [1, 2, 3, 5, 9] {
        let w = OwnedWords::honest(l, &mut rng);
        let sys = DesignA::new();
        check("design A", &|| prove_all(&sys, &w.view(), Config { small_rounds: 2 }).0);
        for ops in [ALL_OPS, MUL_MULHU, 1 << op::DIV | 1 << op::REMUW] {
            let t = honest_table(l, ops, &mut rng);
            let sys = DesignB::new(ops);
            for s in [0, 3] {
                check("design B", &|| prove_all(&sys, &t.view(), Config { small_rounds: s }).0);
            }
        }
    }
    // An invalid witness too: the modes compute the same (rejected) proof.
    let mut t = honest_table(6, ALL_OPS, &mut rng);
    t.set(11, invalid_rows()[0].1);
    let sys = DesignB::new(ALL_OPS);
    check("invalid", &|| prove_all(&sys, &t.view(), Config { small_rounds: 2 }).0);
}

// ------------------------------------------------------------------------------------------------
// Fiat–Shamir census: the implemented transcript against the ledger.
// ------------------------------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
enum Ev {
    Send,
    Grind(u32),
    Draw(usize),
}

struct Rec<'a> {
    inner: jt::P<jt::ProverState>,
    log: &'a mut Vec<Ev>,
}

impl crate::protocol::ProverTr for Rec<'_> {
    fn send(&mut self, v: &[K]) {
        self.log.push(Ev::Send);
        self.inner.send(v);
    }
    fn challenge(&mut self) -> K {
        self.log.push(Ev::Draw(1));
        self.inner.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.log.push(Ev::Draw(n));
        self.inner.challenges(n)
    }
    fn grind(&mut self, bits: u32) {
        self.log.push(Ev::Grind(bits));
        self.inner.grind(bits);
    }
}

impl Labeled for Rec<'_> {
    fn label(&mut self, bytes: &[u8]) {
        self.inner.label(bytes);
    }
}

#[test]
fn transcript_matches_the_ledger() {
    let mut rng = TestRng(0xce5);
    let ta = OwnedWords::honest(6, &mut rng);
    let tb = honest_table(6, ALL_OPS, &mut rng);
    let tm = honest_table(6, MUL_MULHU, &mut rng);
    let a = DesignA::new();
    let b = DesignB::new(ALL_OPS);
    let bm = DesignB::new(MUL_MULHU);
    let cases: Vec<(ledger::Shape, Vec<Ev>)> = vec![
        (ledger::Shape::of(&a), record(&a, &ta.view())),
        (ledger::Shape::of(&b), record(&b, &tb.view())),
        (ledger::Shape::of(&bm), record(&bm, &tm.view())),
    ];
    for (shape, log) in cases {
        // Sites from the log: each grinding check opens a site; its draws follow; a send before it
        // makes it fresh.
        let mut sites: Vec<(u32, usize, bool)> = Vec::new();
        let mut fresh = true;
        for ev in &log {
            match ev {
                Ev::Send => fresh = true,
                Ev::Grind(b) => {
                    sites.push((*b, 0, fresh));
                    fresh = true;
                }
                Ev::Draw(n) => sites.last_mut().expect("a draw after a grinding check").1 += n,
            }
        }
        let expect: Vec<(u32, usize, bool)> = ledger::sites(shape, 6, true).iter().map(|s| (s.grind, s.elements, s.fresh)).collect();
        assert_eq!(sites, expect, "{shape:?}");
    }
}

fn record<S: System>(sys: &S, w: &S::Witness<'_>) -> Vec<Ev> {
    let mut log = Vec::new();
    let mut tr = Rec { inner: jt::prover(STATEMENT), log: &mut log };
    let claims = prove(&mut tr, sys, w).unwrap();
    combine_prove(&mut tr, sys, &claims);
    log
}

#[test]
fn ledger_shapes_of_the_instances() {
    let a = ledger::Shape::of(&DesignA::new());
    assert_eq!((a.constraints, a.degree, a.inputs), (2, 2, 6));
    let m = ledger::Shape::of(&DesignB::new(MUL_MULHU));
    assert_eq!((m.constraints, m.degree, m.inputs), (4, 3, 10));
    let f = ledger::Shape::of(&DesignB::new(ALL_OPS));
    assert_eq!((f.constraints, f.degree, f.inputs), (36, 4, 41));
    // ΣL at ℓ = 22 with the combination site: A 90, B {MUL, MULHU} 112, B full 134.
    assert_eq!(ledger::total_loss(a, 22, true), 23 + 66 + 1);
    assert_eq!(ledger::total_loss(m, 22, true), 23 + 88 + 1);
    assert_eq!(ledger::total_loss(f, 22, true), 23 + 110 + 1);
}
