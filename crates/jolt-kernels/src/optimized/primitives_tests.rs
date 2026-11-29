//! Independent Boolean-cube sums for the public reusable primitive boundary.

use super::{
    lazy_ra::{ChunkIndexSource, LazyFoldedRa, LazyRaError},
    SplitLt,
};
use jolt_field::{Field, Fr, JoltField, F128};
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial};
use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng};
use std::cell::Cell;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Clone)]
struct Indices {
    rows: Vec<Vec<Option<usize>>>,
    cycles: usize,
    prefix: usize,
    bound: Option<usize>,
    calls: Arc<AtomicUsize>,
}
impl ChunkIndexSource for Indices {
    fn num_columns(&self) -> usize {
        self.rows.len()
    }
    fn cycles(&self) -> usize {
        self.cycles
    }
    fn constant_suffix_start(&self) -> usize {
        self.prefix
    }
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        let _ = self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows[column][cycle]
    }
    fn index_bound(&self, _: usize) -> Option<usize> {
        self.bound
    }
}

fn source(rows: Vec<Vec<Option<usize>>>, cycles: usize, prefix: usize) -> Indices {
    Indices {
        rows,
        cycles,
        prefix,
        bound: None,
        calls: Arc::new(AtomicUsize::new(0)),
    }
}

fn low_weight<F: Field>(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if index & (1 << i) == 0 {
                F::one() - x
            } else {
                x
            }
        })
        .product()
}

fn check_lazy<F: JoltField>() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x7430_355f_6c61_7a79);
    for bits in [0, 1, 4, 5, 7] {
        let cycles = 1 << bits;
        for columns in [1, 3, 16] {
            for prefix in [0, 1, cycles / 2 + 1, cycles] {
                let prefix = prefix.min(cycles);
                let tables = (0..columns)
                    .map(|_| (0..4).map(|_| F::random(&mut rng)).collect::<Vec<_>>())
                    .collect::<Vec<_>>();
                let rows = (0..columns)
                    .map(|c| {
                        (0..cycles)
                            .map(|j| {
                                if j >= prefix {
                                    if c % 2 == 0 {
                                        Some(0)
                                    } else {
                                        None
                                    }
                                } else if (c + j) % 5 == 0 {
                                    None
                                } else {
                                    Some((c + j) % 4)
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let original = rows
                    .iter()
                    .zip(&tables)
                    .map(|(row, table)| {
                        row.iter()
                            .map(|index| index.map_or(F::zero(), |i| table[i]))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let mut actual = LazyFoldedRa::try_new(tables, source(rows, cycles, prefix))
                    .expect("valid source");
                let challenges = (0..bits)
                    .map(|i| match i {
                        0 => F::zero(),
                        1 => F::one(),
                        _ => F::random(&mut rng),
                    })
                    .collect::<Vec<_>>();
                for round in 0..=bits {
                    let values = original
                        .iter()
                        .map(|table| {
                            (0..cycles >> round)
                                .map(|j| {
                                    (0..1 << round)
                                        .map(|branch| {
                                            low_weight(&challenges[..round], branch)
                                                * table[(j << round) + branch]
                                        })
                                        .sum::<F>()
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(actual.num_polys(), columns);
                    assert_eq!(actual.prefix_len(), prefix.div_ceil(1 << round));
                    for (i, values) in values.iter().enumerate() {
                        for (j, &value) in values.iter().enumerate() {
                            assert_eq!(actual.value(i, j), value);
                        }
                    }
                    if round == bits {
                        assert_eq!(
                            actual.final_values(),
                            values.iter().map(|v| v[0]).collect::<Vec<_>>()
                        );
                        break;
                    }
                    for row in 0..cycles >> (round + 1) {
                        for out_len in [0, columns - 1, columns, columns + 2] {
                            let sentinel = (F::one(), F::one());
                            let mut out = vec![sentinel; out_len];
                            actual.lo_hi_all(row, &mut out);
                            for (i, &value) in out.iter().enumerate() {
                                assert_eq!(
                                    value,
                                    if i < columns {
                                        (values[i][2 * row], values[i][2 * row + 1])
                                    } else {
                                        sentinel
                                    }
                                );
                            }
                        }
                    }
                    actual.bind(challenges[round]);
                }
            }
        }
    }
}

#[test]
fn public_lazy_sources_match_direct_cube_sums_binary_and_prime() {
    check_lazy::<F128>();
    check_lazy::<Fr>();
}

#[test]
fn public_lazy_constructor_reports_shape_and_first_bad_index() {
    let error = |tables, source| {
        LazyFoldedRa::<F128, _>::try_new(tables, source)
            .err()
            .expect("invalid source")
    };
    assert_eq!(
        error(vec![], source(vec![vec![None; 2]], 2, 2)),
        LazyRaError::TableCount {
            tables: 0,
            columns: 1
        }
    );
    assert_eq!(error(vec![], source(vec![], 2, 2)), LazyRaError::NoColumns);
    for cycles in [0, 3] {
        assert_eq!(
            error(
                vec![vec![]],
                source(vec![vec![None; cycles]], cycles, cycles)
            ),
            LazyRaError::CyclesNotPowerOfTwo { cycles }
        );
    }
    assert_eq!(
        error(vec![vec![]], source(vec![vec![None; 2]], 2, 3)),
        LazyRaError::InvalidSuffix {
            start: 3,
            cycles: 2
        }
    );
    let mut rows = vec![vec![None; 8]; 2];
    rows[0][3] = Some(4);
    rows[0][7] = Some(9);
    rows[1][0] = Some(7);
    assert_eq!(
        error(vec![vec![F128::from_raw(0); 4]; 2], source(rows, 8, 8)),
        LazyRaError::IndexOutOfRange {
            column: 0,
            cycle: 3,
            index: 4,
            len: 4
        }
    );
    let mut input = source(vec![vec![Some(0); 8]], 8, 8);
    input.bound = Some(2);
    assert_eq!(
        error(vec![vec![F128::from_raw(0)]], input),
        LazyRaError::IndexBoundExceedsTable {
            column: 0,
            bound: 2,
            len: 1
        }
    );
    let mut input = source(vec![vec![Some(0); 8]], 8, 8);
    input.bound = Some(1);
    let calls = input.calls.clone();
    let _ =
        LazyFoldedRa::try_new(vec![vec![F128::from_raw(7)]], input).expect("valid promised bound");
    assert_eq!(calls.load(Ordering::Relaxed), 1); // constant-tail initialization, no scan
    let empty = LazyFoldedRa::<F128, _>::try_new(vec![vec![]], source(vec![vec![None; 2]], 2, 0))
        .expect("cold column");
    assert_eq!(empty.value(0, 0), F128::from_raw(0));
}

fn check_lt<F: JoltField>() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x7430_355f_7370_6c74);
    for bits in 0..=7 {
        let point = (0..bits).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        let constant = F::random(&mut rng);
        let weights = (0..1 << bits)
            .map(|i| low_weight(&point.iter().copied().rev().collect::<Vec<_>>(), i))
            .collect::<Vec<_>>();
        let original = (0..1 << bits)
            .map(|i| constant + weights[i + 1..].iter().copied().sum::<F>())
            .collect::<Vec<_>>();
        let mut actual = SplitLt::new_plus_constant(&point, constant);
        let challenges = (0..bits).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
        for round in 0..=bits {
            let values = (0..original.len() >> round)
                .map(|i| {
                    (0..1 << round)
                        .map(|branch| {
                            low_weight(&challenges[..round], branch)
                                * original[(i << round) + branch]
                        })
                        .sum::<F>()
                })
                .collect::<Vec<_>>();
            if round == bits {
                assert_eq!(actual.bound_value(), Some(values[0]));
                break;
            }
            assert_eq!(actual.bound_value(), None);
            for i in 0..values.len() / 2 {
                assert_eq!(actual.pair(i), (values[2 * i], values[2 * i + 1]));
            }
            actual.bind(challenges[round]);
        }
        actual.bind(F::zero());
        assert_eq!(actual.bound_value(), None);
    }
}

#[test]
fn public_split_lt_matches_independent_boolean_comparison_sums() {
    check_lt::<F128>();
    check_lt::<Fr>();
}

fn eq<F: Field>(a: &[F], b: &[F]) -> F {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| (F::one() - a) * (F::one() - b) + a * b)
        .product()
}
fn mle<F: Field>(table: &[F], point: &[F]) -> F {
    table
        .iter()
        .enumerate()
        .map(|(i, &value)| value * low_weight(&point.iter().copied().rev().collect::<Vec<_>>(), i))
        .sum()
}

fn check_gruen<F: JoltField>() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x7430_355f_6772_7565);
    for order in [BindingOrder::LowToHigh, BindingOrder::HighToLow] {
        for exceptional in [None, Some(F::zero()), Some(F::one())] {
            let a = (0..16).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
            let b = (0..16).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
            let mut w = (0..4).map(|_| F::random(&mut rng)).collect::<Vec<_>>();
            if let Some(value) = exceptional {
                w[1] = value;
            }
            let challenges = [
                F::zero(),
                F::one(),
                F::random(&mut rng),
                F::random(&mut rng),
            ];
            let mut split = GruenSplitEqPolynomial::new(&w, order);
            for round in 0..4 {
                let current = if order == BindingOrder::LowToHigh {
                    3 - round
                } else {
                    round
                };
                let remaining = (0..4)
                    .filter(|&i| {
                        if order == BindingOrder::LowToHigh {
                            i < current
                        } else {
                            i > current
                        }
                    })
                    .collect::<Vec<_>>();
                let assignment = |x: F, index: usize| {
                    let mut point = vec![F::zero(); 4];
                    for (i, &challenge) in challenges[..round].iter().enumerate() {
                        point[if order == BindingOrder::LowToHigh {
                            3 - i
                        } else {
                            i
                        }] = challenge;
                    }
                    point[current] = x;
                    for (j, &i) in remaining.iter().enumerate() {
                        point[i] = if index & (1 << (remaining.len() - j - 1)) == 0 {
                            F::zero()
                        } else {
                            F::one()
                        };
                    }
                    point
                };
                let mut q = [F::zero(); 3];
                for i in 0..1 << remaining.len() {
                    let zero = assignment(F::zero(), i);
                    let one = assignment(F::one(), i);
                    let head = remaining
                        .iter()
                        .map(|&j| {
                            if zero[j].is_zero() {
                                F::one() - w[j]
                            } else {
                                w[j]
                            }
                        })
                        .product::<F>();
                    let (a0, a1, b0, b1) =
                        (mle(&a, &zero), mle(&a, &one), mle(&b, &zero), mle(&b, &one));
                    q[0] += head * a0 * b0;
                    q[1] += head * a1 * b1;
                    q[2] += head * (a1 - a0) * (b1 - b0);
                }
                let direct = |x: F| {
                    (0..1 << remaining.len())
                        .map(|i| {
                            let point = assignment(x, i);
                            eq(&w, &point) * mle(&a, &point) * mle(&b, &point)
                        })
                        .sum::<F>()
                };
                let hint = direct(F::zero()) + direct(F::one());
                let calls = Cell::new(0);
                let one = split
                    .recover_q_one(q[0], hint, || {
                        calls.set(calls.get() + 1);
                        q[1]
                    })
                    .expect("valid hint");
                assert_eq!(one, q[1]);
                assert_eq!(
                    calls.get(),
                    usize::from(split.current_linear_evals().1.is_zero())
                );
                let polynomial = split
                    .gruen_poly_deg_3(q[0], q[2], hint, || q[1])
                    .expect("valid cubic");
                assert_eq!(polynomial.coefficients().len(), 4);
                assert_eq!(
                    polynomial,
                    split.round_poly_from_q_coeffs(&[q[0], q[1] - q[0] - q[2], q[2]])
                );
                for x in [F::zero(), F::one(), F::random(&mut rng), challenges[round]] {
                    assert_eq!(polynomial.evaluate(x), direct(x));
                }
                if split.current_linear_evals().1.is_zero() {
                    assert_eq!(
                        split.recover_q_one(q[0], hint + F::one(), || q[1]),
                        Err(hint)
                    );
                }
                split.bind(challenges[round]);
            }
        }
    }
}

#[test]
fn coefficient_gruen_rounds_match_independent_cube_sums_in_both_characteristics() {
    check_gruen::<F128>();
    check_gruen::<Fr>();
}
