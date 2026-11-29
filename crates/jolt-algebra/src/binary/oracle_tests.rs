//! Independent coefficient-by-coefficient polynomial arithmetic, with no
//! carry-less intrinsics, production reducers or field products in the oracle.

use super::{F128, F192, F64};
use crate::{Accumulator, ExtField, Ring, WithAccumulator};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_core::RngCore;

fn polynomial_product(a: u128, b: u128, degree: usize, tail: &[usize]) -> u128 {
    let mut coefficients = [false; 256];
    for i in 0..degree {
        if a & (1u128 << i) != 0 {
            for j in 0..degree {
                if b & (1u128 << j) != 0 {
                    coefficients[i + j] ^= true;
                }
            }
        }
    }
    // Polynomial long division, eliminating one leading monomial at a time.
    for i in (degree..2 * degree).rev() {
        if coefficients[i] {
            coefficients[i] = false;
            for &power in tail {
                coefficients[i - degree + power] ^= true;
            }
        }
    }
    coefficients[..degree]
        .iter()
        .enumerate()
        .fold(0, |word, (i, bit)| word | (u128::from(*bit) << i))
}

fn product64(a: u64, b: u64) -> u64 {
    polynomial_product(u128::from(a), u128::from(b), 64, &[0, 1, 3, 4]) as u64
}

fn product128(a: u128, b: u128) -> u128 {
    polynomial_product(a, b, 128, &[0, 1, 2, 7])
}

fn product192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let mut coefficients = [0u64; 5];
    for (i, &a) in a.iter().enumerate() {
        for (j, &b) in b.iter().enumerate() {
            coefficients[i + j] ^= product64(a, b);
        }
    }
    // Divide the tower polynomial by y^3 + y + 1 independently of the
    // production Karatsuba/reduction formulas.
    for i in (3..5).rev() {
        coefficients[i - 3] ^= coefficients[i];
        coefficients[i - 2] ^= coefficients[i];
        coefficients[i] = 0;
    }
    [coefficients[0], coefficients[1], coefficients[2]]
}

fn raw128(rng: &mut impl RngCore) -> u128 {
    u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64)
}

fn tower(raw: [u64; 3]) -> F192 {
    F192::from_base_fn(|i| F64::from_raw(raw[i]))
}

#[test]
fn binary_products_match_independent_polynomial_long_division() {
    for i in 0..128 {
        for j in 0..128 {
            let (a, b) = (1u128 << i, 1u128 << j);
            assert_eq!(
                (F128::from_raw(a) * F128::from_raw(b)).to_raw(),
                product128(a, b)
            );
        }
    }
    let mut rng = ChaCha20Rng::seed_from_u64(0x7430_355f_6f72_6163);
    for _ in 0..128 {
        let (a, b) = (raw128(&mut rng), raw128(&mut rng));
        assert_eq!(
            (F64::from_raw(a as u64) * F64::from_raw(b as u64)).to_raw(),
            product64(a as u64, b as u64)
        );
        assert_eq!(
            (F128::from_raw(a) * F128::from_raw(b)).to_raw(),
            product128(a, b)
        );
        let a = std::array::from_fn(|_| rng.next_u64());
        let b = std::array::from_fn(|_| rng.next_u64());
        let actual = tower(a) * tower(b);
        assert_eq!(
            std::array::from_fn(|i| actual.base_coefficient(i).to_raw()),
            product192(a, b)
        );
    }
}

#[test]
fn word_products_keep_all_coefficients_instead_of_integer_parity() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x7430_355f_776f_7264);
    let values = [0, 1, 1u128 << 127, u128::MAX]
        .into_iter()
        .chain((0..128).map(|_| raw128(&mut rng)))
        .collect::<Vec<_>>();
    for a in values {
        for b in [0, 1, 2, 1u64 << 63, u64::MAX] {
            assert_eq!(
                F128::from_raw(a).mul_word(b).to_raw(),
                product128(a, u128::from(b))
            );
        }
        assert_eq!(F128::from_raw(a).mul_x().to_raw(), product128(a, 2));
    }
    let a = F128::from_raw(u128::MAX);
    assert_eq!((a * F128::from_u64(2)).to_raw(), 0);
    assert_ne!(a.mul_word(2).to_raw(), 0);
    let mut integer = <F128 as WithAccumulator>::Accumulator::default();
    integer.fmadd_u64(a, 2);
    assert_eq!(integer.reduce().to_raw(), 0);
    let mut word = <F128 as WithAccumulator>::Accumulator::default();
    word.fmadd_word(a, 2);
    assert_eq!(word.reduce().to_raw(), product128(a.to_raw(), 2));
}

#[test]
fn mixed_binary_accumulators_match_independent_products_and_merge_partitions() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x7430_355f_6d65_7267);
    for count in [0, 1, 2, 31, 257] {
        let mut a64 = [<F64 as WithAccumulator>::Accumulator::default(); 2];
        let mut a128 = [<F128 as WithAccumulator>::Accumulator::default(); 2];
        let mut a192 = [<F192 as WithAccumulator>::Accumulator::default(); 2];
        let (mut e64, mut e128, mut e192) = (0u64, 0u128, [0u64; 3]);
        for i in 0..count {
            let partition = i % 2;
            let (a, b) = (raw128(&mut rng), raw128(&mut rng));
            let (c, d) = (
                std::array::from_fn(|_| rng.next_u64()),
                std::array::from_fn(|_| rng.next_u64()),
            );
            a64[partition].fmadd(F64::from_raw(a as u64), F64::from_raw(b as u64));
            a128[partition].fmadd(F128::from_raw(a), F128::from_raw(b));
            a192[partition].fmadd(tower(c), tower(d));
            e64 ^= product64(a as u64, b as u64);
            e128 ^= product128(a, b);
            for (value, term) in e192.iter_mut().zip(product192(c, d)) {
                *value ^= term;
            }
            if i % 3 == 0 {
                a64[partition].add(F64::from_raw(b as u64));
                a128[partition].add(F128::from_raw(b));
                a192[partition].add(tower(d));
                e64 ^= b as u64;
                e128 ^= b;
                for (value, term) in e192.iter_mut().zip(d) {
                    *value ^= term;
                }
                let word = rng.next_u64();
                a128[partition].fmadd_word(F128::from_raw(a), word);
                e128 ^= product128(a, u128::from(word));
            }
        }
        let [mut left64, right64] = a64;
        left64.merge(right64);
        let [mut left128, right128] = a128;
        left128.merge(right128);
        let [mut left192, right192] = a192;
        left192.merge(right192);
        assert_eq!(left64.reduce().to_raw(), e64);
        assert_eq!(left128.reduce().to_raw(), e128);
        let actual192 = left192.reduce();
        assert_eq!(
            std::array::from_fn(|i| actual192.base_coefficient(i).to_raw()),
            e192
        );
    }
}
