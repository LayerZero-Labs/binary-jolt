//! GF(2^256) = Poly64[y] / (y^4 + y^3 + y + c), c = x^3 + x, over Plonky3's `Poly64`
//! (GF(2^64) in the polynomial basis of x^64 + x^4 + x^3 + x + 1).
//!
//! Binary WHIR for binary-jolt: the challenge field of the GF(2^64)-alphabet commitment. It
//! contains GF(2^128) (degree 4 is even), so binary-jolt's GHASH claim point embeds through the field
//! isomorphism [`GhashEmbedding`] (a root theta of t^128 + t^7 + t^2 + t + 1, found with Sage, see
//! `poly256.sage`). Products are schoolbook over carry-less 64x64 products with deferred
//! reduction (`Poly64::dot_product`, CLMUL / PMULL in Plonky3), then the quartic fold
//!
//! ```text
//!     y^4 = y^3 + y + c,   y^5 = y^3 + y^2 + (1 + c) y + c,   y^6 = (1 + c) y^2 + (1 + c) y + c.
//! ```
//!
//! `PackedPoly256` is four `PackedPoly64` registers (one per coordinate), as Plonky3's `PackedPoly192`.

use core::fmt::{self, Debug, Display, Formatter};
use core::iter::{Product, Sum};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use num_bigint::BigUint;
use p3_binary_field::{BitCoordinates, Gf2, Poly64, TowerLevel};
use p3_binary_pcs::BitChallengeField;
use p3_field::op_assign_macros::{
    impl_add_assign, impl_add_base_field, impl_div_methods, impl_mul_methods, impl_sub_assign,
    impl_sub_base_field, ring_sum,
};
use p3_field::{
    Algebra, AlgebraIdentity, BasedVectorSpace, ExtensionField, Field, Packable, PackedFieldExtension,
    PackedValue, Powers, PrimeCharacteristicRing, RawDataSerializable,
};
use p3_sumcheck::strategy::FromTable;
use rand::distr::{Distribution, StandardUniform};
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

type B = Poly64;

// Plonky3 exports `PackedPoly64` only on these targets; anywhere else the alias below would fail with a bare
// "not found". crates/binary-jolt/.cargo/config.toml builds x86-64 for the host CPU.
#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx2", target_feature = "avx512f")
    ),
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "aes"
    )
)))]
compile_error!(
    "binary-jolt's WHIR backend needs x86-64 with VPCLMULQDQ and AVX2 (build with -C target-cpu=native on a capable \
     CPU) or aarch64 with AES"
);

/// The packing of the coordinate field: `PackedPoly64` on the CLMUL/PMULL targets this prototype
/// builds for (x86-64 with VPCLMULQDQ, aarch64 with AES). Named concretely so coherence can tell it
/// apart from `PackedPoly256`; `_same_packing` checks it is the field's packing.
pub type P64 = p3_binary_field::PackedPoly64;

#[allow(dead_code)]
fn _same_packing(x: P64) -> <Poly64 as Field>::Packing {
    x
}

const C: u64 = 0b1010; // x^3 + x
const C1: u64 = 0b1011; // 1 + c

/// Images of y^i under the 2^64-power Frobenius, as coordinates (Sage, `poly256.sage`).
const FROB: [[u64; 4]; 4] = [
    [1, 0, 0, 0],
    [0x2724382463a08b98, 0x641329be3878051a, 0x641329be3878051b, 0x2047d0871f060ba3],
    [0xbfaea96e3ee2e19c, 0x05a852e88d141139, 0x05a852e88d141138, 0xd8f00e376accb142],
    [0x2171da360e2e2b8b, 0x6370c11d44de8521, 0x6370c11d44de8521, 0x61bb7b56b56c1423],
];

/// GF(2^256) as four `Poly64` coordinates of 1, y, y^2, y^3.
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Poly256([B; 4]);

#[inline(always)]
const fn b(v: u64) -> B {
    Poly64::new(v)
}

impl Poly256 {
    pub const BITS: usize = 256;

    #[inline]
    pub const fn new(c: [u64; 4]) -> Self {
        Self([b(c[0]), b(c[1]), b(c[2]), b(c[3])])
    }

    #[inline]
    pub fn to_u64s(self) -> [u64; 4] {
        self.0.map(Poly64::to_bits)
    }

    #[inline]
    const fn embed(a: B) -> Self {
        Self([a, Poly64::ZERO, Poly64::ZERO, Poly64::ZERO])
    }

    /// The 2^64-power Frobenius: linear over Poly64.
    #[inline]
    pub fn frobenius(self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let coords = [a1, a2, a3];
        let column = |j: usize| B::dot_product::<3>(&coords, &[b(FROB[1][j]), b(FROB[2][j]), b(FROB[3][j])]);
        // Frobenius fixes the base field. Columns 1 and 2 differ by [0, 1, 1, 0].
        let y = column(1);
        Self([a0 + column(0), y, y + a1 + a2, column(3)])
    }

    /// Fold the seven product coefficients d_0..d_6 into four.
    #[inline(always)]
    fn fold(d: [B; 7]) -> Self {
        let (c, c1) = (b(C), b(C1));
        let s456 = d[4] + d[5] + d[6];
        let s56 = d[5] + d[6];
        Self([
            d[0] + c * s456,
            d[1] + d[4] + c1 * s56,
            d[2] + d[5] + c1 * d[6],
            d[3] + d[4] + d[5],
        ])
    }
}

/// The schoolbook product's seven coefficients, each one deferred-reduction dot product.
#[inline(always)]
fn coefficients<R: PrimeCharacteristicRing + Copy>(a: &[R; 4], b: &[R; 4]) -> [R; 7] {
    [
        a[0] * b[0],
        R::dot_product::<2>(&[a[0], a[1]], &[b[1], b[0]]),
        R::dot_product::<3>(&[a[0], a[1], a[2]], &[b[2], b[1], b[0]]),
        R::dot_product::<4>(&[a[0], a[1], a[2], a[3]], &[b[3], b[2], b[1], b[0]]),
        R::dot_product::<3>(&[a[1], a[2], a[3]], &[b[3], b[2], b[1]]),
        R::dot_product::<2>(&[a[2], a[3]], &[b[3], b[2]]),
        a[3] * b[3],
    ]
}

impl Packable for Poly256 {}

impl Display for Poly256 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let c = self.to_u64s();
        write!(f, "0x{:016x}{:016x}{:016x}{:016x}", c[3], c[2], c[1], c[0])
    }
}

impl Debug for Poly256 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}

impl Distribution<Poly256> for StandardUniform {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Poly256 {
        Poly256::new([rng.random(), rng.random(), rng.random(), rng.random()])
    }
}

impl Add for Poly256 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1], self.0[2] + rhs.0[2], self.0[3] + rhs.0[3]])
    }
}

impl Sub for Poly256 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl Neg for Poly256 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self
    }
}

impl Mul for Poly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::fold(coefficients(&self.0, &rhs.0))
    }
}

impl Mul<B> for Poly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: B) -> Self {
        Self(self.0.map(|a| a * rhs))
    }
}

impl Mul<Poly256> for B {
    type Output = Poly256;
    #[inline]
    fn mul(self, rhs: Poly256) -> Poly256 {
        rhs * self
    }
}

impl Mul<Gf2> for Poly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Gf2) -> Self {
        if rhs.is_one() { self } else { Self::ZERO }
    }
}

impl Mul<Poly256> for Gf2 {
    type Output = Poly256;
    #[inline]
    fn mul(self, rhs: Poly256) -> Poly256 {
        rhs * self
    }
}

impl From<B> for Poly256 {
    #[inline]
    fn from(a: B) -> Self {
        Self::embed(a)
    }
}

impl From<Gf2> for Poly256 {
    #[inline]
    fn from(a: Gf2) -> Self {
        Self::embed(Poly64::from_prime_subfield(a))
    }
}

impl_add_assign!(Poly256);
impl_sub_assign!(Poly256);
impl_mul_methods!(Poly256);
impl_div_methods!(Poly256, Poly256);
impl_div_methods!(Poly256, B);
ring_sum!(Poly256);
impl_add_base_field!(Poly256, B);
impl_sub_base_field!(Poly256, B);
impl_add_base_field!(Poly256, Gf2);
impl_sub_base_field!(Poly256, Gf2);

impl PrimeCharacteristicRing for Poly256 {
    type PrimeSubfield = Gf2;

    const ZERO: Self = Self::new([0; 4]);
    const ONE: Self = Self::new([1, 0, 0, 0]);
    const TWO: Self = Self::new([0; 4]);
    const NEG_ONE: Self = Self::new([1, 0, 0, 0]);

    #[inline]
    fn from_prime_subfield(f: Gf2) -> Self {
        Self::embed(Poly64::from_prime_subfield(f))
    }

    /// Squaring is F_2-linear: (sum a_i y^i)^2 = sum a_i^2 y^(2i).
    #[inline]
    fn square(&self) -> Self {
        let s = self.0.map(|a| a.square());
        Self::fold([s[0], B::ZERO, s[1], B::ZERO, s[2], B::ZERO, s[3]])
    }

    #[inline]
    fn double(&self) -> Self {
        Self::ZERO
    }

    #[inline]
    fn halve(&self) -> Self {
        panic!("halve is undefined in characteristic 2")
    }

    #[inline]
    fn xor(&self, y: &Self) -> Self {
        *self + *y
    }

    #[inline]
    fn mul_2exp_u64(&self, exp: u64) -> Self {
        if exp == 0 { *self } else { Self::ZERO }
    }

    #[inline]
    fn div_2exp_u64(&self, _exp: u64) -> Self {
        panic!("div_2exp_u64 is undefined in characteristic 2")
    }
}

impl Field for Poly256 {
    type Packing = Self;

    /// (x + 1) y: an element of order 2^256 - 1 (Sage, full factorization).
    const GENERATOR: Self = Self::new([0, 3, 0, 0]);

    /// a^-1 = s(a) s^2(a) s^3(a) / N(a), s the 2^64-power Frobenius, N(a) in GF(2^64).
    #[inline]
    fn try_inverse(&self) -> Option<Self> {
        let f1 = self.frobenius();
        let f2 = f1.frobenius();
        let f3 = f2.frobenius();
        let conj = f1 * f2 * f3;
        let norm = (*self * conj).0[0];
        let inv = norm.try_inverse()?;
        Some(conj * inv)
    }

    #[inline]
    fn try_sqrt(&self) -> Option<Self> {
        Some(self.exp_power_of_2(255))
    }

    #[inline]
    fn order() -> BigUint {
        BigUint::from(1u8) << Self::BITS
    }

    #[inline]
    fn bits() -> usize {
        Self::BITS
    }
}

impl RawDataSerializable for Poly256 {
    const NUM_BYTES: usize = 4 * B::NUM_BYTES;

    #[inline]
    fn into_bytes(self) -> impl IntoIterator<Item = u8> {
        self.0.into_iter().flat_map(RawDataSerializable::into_bytes)
    }
}

impl Algebra<B> for Poly256 {
    /// Per coordinate one deferred-reduction dot product.
    #[inline]
    fn mixed_dot_product<const N: usize>(a: &[Self; N], f: &[B; N]) -> Self {
        Self(core::array::from_fn(|j| {
            let col: [B; N] = core::array::from_fn(|i| a[i].0[j]);
            B::dot_product::<N>(&col, f)
        }))
    }
}

impl Algebra<Gf2> for Poly256 {}

impl AlgebraIdentity<B> for Poly256 {
    fn algebra_id() -> Vec<u8> {
        b"magnetar-whir:poly64-quartic:y^4+y^3+y+(x^3+x):64:256".to_vec()
    }
}

impl BasedVectorSpace<B> for Poly256 {
    const DIMENSION: usize = 4;

    #[inline]
    fn as_basis_coefficients_slice(&self) -> &[B] {
        &self.0
    }

    #[inline]
    fn from_basis_coefficients_fn<Fn: FnMut(usize) -> B>(f: Fn) -> Self {
        Self(core::array::from_fn(f))
    }

    #[inline]
    fn from_basis_coefficients_iter<I: ExactSizeIterator<Item = B>>(iter: I) -> Option<Self> {
        (iter.len() == 4).then(|| {
            let mut c = [Poly64::ZERO; 4];
            for (slot, v) in c.iter_mut().zip(iter) {
                *slot = v;
            }
            Self(c)
        })
    }

    #[inline]
    fn flatten_slice_to_base(values: &[Self]) -> Option<&[B]> {
        // SAFETY: `Poly256` is `repr(transparent)` over `[Poly64; 4]`, coordinates in basis order.
        Some(unsafe { p3_util::as_base_slice(values) })
    }

    #[inline]
    fn flatten_to_base(vec: Vec<Self>) -> Vec<B> {
        // SAFETY: as above.
        unsafe { p3_util::flatten_to_base::<B, Self>(vec) }
    }

    #[inline]
    fn reconstitute_from_base(vec: Vec<B>) -> Vec<Self> {
        // SAFETY: as above; every coordinate quadruple is an element.
        unsafe { p3_util::reconstitute_from_base::<B, Self>(vec) }
    }
}

impl ExtensionField<B> for Poly256 {
    type ExtensionPacking = PackedPoly256;

    #[inline]
    fn is_in_basefield(&self) -> bool {
        self.0[1] == Poly64::ZERO && self.0[2] == Poly64::ZERO && self.0[3] == Poly64::ZERO
    }

    #[inline]
    fn as_base(&self) -> Option<B> {
        <Self as ExtensionField<B>>::is_in_basefield(self).then_some(self.0[0])
    }
}

impl BitCoordinates for Poly256 {
    const DIMENSION: usize = Self::BITS;

    #[inline]
    fn from_coordinate_bytes(mut bytes: impl Iterator<Item = u8>) -> Self {
        Self(core::array::from_fn(|_| Poly64::from_le_byte_iter(&mut bytes)))
    }
}

impl FromTable<B> for Poly256 {}

impl BitChallengeField<B> for Poly256 {
    type SumcheckRepr = Self;
}

// ---------------------------------------------------------------------------------------------
// GHASH -> Poly256 (the subfield GF(2^128))
// ---------------------------------------------------------------------------------------------

/// theta^j for j < 128, theta a root of the GHASH modulus in Poly256 (Sage).
/// ψ: the images of t^0 .. t^127 (GHASH) in Poly256, bound into the protocol identity.
pub(crate) const THETA_TABLE: &str = include_str!("theta_table.tsv");

/// The field embedding GF(2^128) (GHASH polynomial basis, bit j = coefficient of t^j) -> Poly256.
pub struct GhashEmbedding {
    /// Byte-indexed tables: image of the byte `v` at byte position `k`.
    tables: Vec<[Poly256; 256]>,
}

impl GhashEmbedding {
    pub fn new() -> Self {
        let powers: Vec<Poly256> = THETA_TABLE
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| {
                let w: Vec<u64> = l.split_whitespace().map(|h| u64::from_str_radix(h, 16).unwrap()).collect();
                Poly256::new([w[0], w[1], w[2], w[3]])
            })
            .collect();
        assert_eq!(powers.len(), 128, "theta table");
        let tables = (0..16)
            .map(|k| {
                let mut t = [Poly256::ZERO; 256];
                for v in 1..256usize {
                    let low = v.trailing_zeros() as usize;
                    t[v] = t[v & (v - 1)] + powers[8 * k + low];
                }
                t
            })
            .collect();
        Self { tables }
    }

    #[inline]
    pub fn apply(&self, x: u128) -> Poly256 {
        (0..16).fold(Poly256::ZERO, |acc, k| acc + self.tables[k][((x >> (8 * k)) & 0xff) as usize])
    }
}

impl Default for GhashEmbedding {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------
// The packing: one PackedPoly64 register per coordinate
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PackedPoly256([P64; 4]);

const WIDTH: usize = <P64 as PackedValue>::WIDTH;

impl PackedPoly256 {
    #[inline(always)]
    fn fold(d: [P64; 7]) -> Self {
        let (c, c1) = (P64::from(b(C)), P64::from(b(C1)));
        let s456 = d[4] + d[5] + d[6];
        let s56 = d[5] + d[6];
        Self([d[0] + c * s456, d[1] + d[4] + c1 * s56, d[2] + d[5] + c1 * d[6], d[3] + d[4] + d[5]])
    }
}

impl From<Poly256> for PackedPoly256 {
    #[inline]
    fn from(v: Poly256) -> Self {
        Self(v.0.map(P64::from))
    }
}

impl From<P64> for PackedPoly256 {
    #[inline]
    fn from(v: P64) -> Self {
        Self([v, P64::ZERO, P64::ZERO, P64::ZERO])
    }
}

impl From<B> for PackedPoly256 {
    #[inline]
    fn from(v: B) -> Self {
        Self::from(P64::from(v))
    }
}

impl From<Gf2> for PackedPoly256 {
    #[inline]
    fn from(v: Gf2) -> Self {
        Self::from(Poly64::from_prime_subfield(v))
    }
}

impl Add for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1], self.0[2] + rhs.0[2], self.0[3] + rhs.0[3]])
    }
}

impl Sub for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl Neg for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self
    }
}

impl Mul for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::fold(coefficients(&self.0, &rhs.0))
    }
}

impl Mul<P64> for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: P64) -> Self {
        Self(self.0.map(|a| a * rhs))
    }
}

impl Mul<Poly256> for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Poly256) -> Self {
        self * Self::from(rhs)
    }
}

impl Mul<B> for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: B) -> Self {
        self * P64::from(rhs)
    }
}

impl Mul<Gf2> for PackedPoly256 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Gf2) -> Self {
        if rhs.is_one() { self } else { Self::ZERO }
    }
}

macro_rules! packed_add_sub {
    ($($t:ty),*) => {$(
        impl Add<$t> for PackedPoly256 {
            type Output = Self;
            #[inline]
            fn add(self, rhs: $t) -> Self {
                self + Self::from(rhs)
            }
        }
        impl Sub<$t> for PackedPoly256 {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: $t) -> Self {
                self + Self::from(rhs)
            }
        }
    )*};
}
packed_add_sub!(Poly256, P64, B, Gf2);

impl_add_assign!(PackedPoly256);
impl_sub_assign!(PackedPoly256);
impl_mul_methods!(PackedPoly256);

impl Sum for PackedPoly256 {
    #[inline]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, b| a + b)
    }
}

impl PrimeCharacteristicRing for PackedPoly256 {
    type PrimeSubfield = Gf2;

    const ZERO: Self = Self([P64::ZERO; 4]);
    const ONE: Self = Self([P64::ONE, P64::ZERO, P64::ZERO, P64::ZERO]);
    const TWO: Self = Self([P64::ZERO; 4]);
    const NEG_ONE: Self = Self([P64::ONE, P64::ZERO, P64::ZERO, P64::ZERO]);

    #[inline]
    fn from_prime_subfield(f: Gf2) -> Self {
        Self::from(f)
    }

    #[inline]
    fn square(&self) -> Self {
        let s = self.0.map(|a| a.square());
        Self::fold([s[0], P64::ZERO, s[1], P64::ZERO, s[2], P64::ZERO, s[3]])
    }

    #[inline]
    fn double(&self) -> Self {
        Self::ZERO
    }

    #[inline]
    fn halve(&self) -> Self {
        panic!("halve is undefined in characteristic 2")
    }

    #[inline]
    fn xor(&self, y: &Self) -> Self {
        *self + *y
    }

    #[inline]
    fn mul_2exp_u64(&self, exp: u64) -> Self {
        if exp == 0 { *self } else { Self::ZERO }
    }

    #[inline]
    fn div_2exp_u64(&self, _exp: u64) -> Self {
        panic!("div_2exp_u64 is undefined in characteristic 2")
    }
}

impl Algebra<Gf2> for PackedPoly256 {}
impl Algebra<B> for PackedPoly256 {}
impl Algebra<Poly256> for PackedPoly256 {}

impl Algebra<P64> for PackedPoly256 {
    #[inline]
    fn mixed_dot_product<const N: usize>(a: &[Self; N], f: &[P64; N]) -> Self {
        Self(core::array::from_fn(|j| {
            let col: [P64; N] = core::array::from_fn(|i| a[i].0[j]);
            P64::dot_product::<N>(&col, f)
        }))
    }
}

impl BasedVectorSpace<P64> for PackedPoly256 {
    const DIMENSION: usize = 4;

    #[inline]
    fn as_basis_coefficients_slice(&self) -> &[P64] {
        &self.0
    }

    #[inline]
    fn from_basis_coefficients_fn<Fn: FnMut(usize) -> P64>(f: Fn) -> Self {
        Self(core::array::from_fn(f))
    }

    #[inline]
    fn from_basis_coefficients_iter<I: ExactSizeIterator<Item = P64>>(iter: I) -> Option<Self> {
        (iter.len() == 4).then(|| {
            let mut c = [P64::ZERO; 4];
            for (slot, v) in c.iter_mut().zip(iter) {
                *slot = v;
            }
            Self(c)
        })
    }
}

impl PackedFieldExtension<B, Poly256> for PackedPoly256 {
    #[inline]
    fn from_ext_fn(f: impl Fn(usize) -> Poly256) -> Self {
        let rows: [Poly256; WIDTH] = core::array::from_fn(f);
        Self(core::array::from_fn(|j| P64::from_fn(|lane| rows[lane].0[j])))
    }

    #[inline]
    fn from_ext_slice(slice: &[Poly256]) -> Self {
        assert_eq!(slice.len(), WIDTH, "slice length is not the width");
        Self(core::array::from_fn(|j| P64::from_fn(|lane| slice[lane].0[j])))
    }

    #[inline]
    fn extract(&self, lane: usize) -> Poly256 {
        Poly256(self.0.map(|c| c.as_slice()[lane]))
    }

    #[inline]
    fn add_assign_lane(&mut self, lane: usize, value: Poly256) {
        for (c, v) in self.0.iter_mut().zip(value.0) {
            c.as_slice_mut()[lane] += v;
        }
    }

    #[inline]
    fn packed_ext_powers(base: Poly256) -> Powers<Self> {
        let powers = base.powers().collect_n(WIDTH + 1);
        Powers { base: Self::from(powers[WIDTH]), current: Self::from_ext_slice(&powers[..WIDTH]) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn parse(w: &[&str]) -> Poly256 {
        let v: Vec<u64> = w.iter().map(|h| u64::from_str_radix(h, 16).unwrap()).collect();
        Poly256::new([v[0], v[1], v[2], v[3]])
    }

    #[test]
    fn products_and_inverses_match_sage() {
        let text = include_str!("vectors256.tsv");
        let mut n = 0;
        for line in text.lines().filter(|l| !l.is_empty()) {
            let w: Vec<&str> = line.split_whitespace().collect();
            let (a, bb, ab, ai) = (parse(&w[0..4]), parse(&w[4..8]), parse(&w[8..12]), parse(&w[12..16]));
            assert_eq!(a * bb, ab, "product");
            assert_eq!(a.inverse(), ai, "inverse");
            assert_eq!(a.square(), a * a);
            n += 1;
        }
        assert_eq!(n, 8);
    }

    #[test]
    fn the_ghash_embedding_is_a_ring_map_and_matches_sage() {
        let e = GhashEmbedding::new();
        let text = include_str!("ghash_vectors.tsv");
        for line in text.lines().filter(|l| !l.is_empty()) {
            let w: Vec<&str> = line.split_whitespace().collect();
            let g = u128::from_str_radix(w[0], 16).unwrap();
            assert_eq!(e.apply(g), parse(&w[2..6]), "image");
        }
        // Ring map on random GHASH elements, with an independent GHASH multiply.
        let gmul = |a: u128, b: u128| -> u128 {
            let mut r = 0u128;
            let mut a = a;
            for i in 0..128 {
                if (b >> i) & 1 == 1 {
                    r ^= a;
                }
                let carry = a >> 127;
                a <<= 1;
                if carry == 1 {
                    a ^= 0x87;
                }
            }
            r
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        for _ in 0..50 {
            let (x, y): (u128, u128) = (rng.random(), rng.random());
            assert_eq!(e.apply(x) * e.apply(y), e.apply(gmul(x, y)));
            assert_eq!(e.apply(x) + e.apply(y), e.apply(x ^ y));
        }
        assert_eq!(e.apply(1), Poly256::ONE);
    }

    #[test]
    fn field_axioms_and_packing() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..200 {
            let (a, bb, c): (Poly256, Poly256, Poly256) = (rng.random(), rng.random(), rng.random());
            assert_eq!(a * (bb * c), (a * bb) * c);
            assert_eq!(a * (bb + c), a * bb + a * c);
            if a != Poly256::ZERO {
                assert_eq!(a * a.inverse(), Poly256::ONE);
            }
            assert_eq!(a.square().try_sqrt().unwrap(), a);
            let f: Poly64 = rng.random();
            assert_eq!(a * f, a * Poly256::from(f));
            // mixed dot product
            let fs: [Poly64; 3] = [rng.random(), rng.random(), rng.random()];
            let as_: [Poly256; 3] = [a, bb, c];
            assert_eq!(
                <Poly256 as Algebra<Poly64>>::mixed_dot_product(&as_, &fs),
                a * fs[0] + bb * fs[1] + c * fs[2]
            );
        }
        // Frobenius has order 4 and fixes exactly GF(2^64).
        let a: Poly256 = rng.random();
        assert_eq!(a.frobenius().frobenius().frobenius().frobenius(), a);
        assert_eq!(a.frobenius(), a.exp_power_of_2(64));
        // Packed arithmetic lane by lane.
        let xs: Vec<Poly256> = (0..WIDTH).map(|_| rng.random()).collect();
        let ys: Vec<Poly256> = (0..WIDTH).map(|_| rng.random()).collect();
        let from = |v: &[Poly256]| <PackedPoly256 as PackedFieldExtension<Poly64, Poly256>>::from_ext_slice(v);
        let ext = |p: &PackedPoly256, lane| <PackedPoly256 as PackedFieldExtension<Poly64, Poly256>>::extract(p, lane);
        let (px, py) = (from(&xs), from(&ys));
        let prod = px * py;
        let sq = px.square();
        for lane in 0..WIDTH {
            assert_eq!(ext(&prod, lane), xs[lane] * ys[lane]);
            assert_eq!(ext(&sq, lane), xs[lane].square());
        }
        let f = P64::from_fn(|_| rng.random());
        let pf = px * f;
        for lane in 0..WIDTH {
            assert_eq!(ext(&pf, lane), xs[lane] * f.as_slice()[lane]);
        }
    }
}
