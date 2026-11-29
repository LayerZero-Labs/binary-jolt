// SPDX-License-Identifier: MIT OR Apache-2.0
//! The arithmetic the constraint evaluations are written in: scalar F_p, or eight F_p lanes.
//!
//! [`System::eval`](super::System::eval) is generic over [`Arith`], so one constraint definition
//! serves the verifier (scalar), the scalar prover and the lane prover. The prover's lane path puts
//! the evaluation points of one or more pairs into the lanes of an [`F8`] (x86-64 with AVX-512 IFMA:
//! [`super::x86::F8`]); elsewhere the prover stays scalar. [`PortableF8`] is eight scalars, the
//! reference the vector type is tested against.

use super::field::{self, Fp};
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

/// Field arithmetic, scalar or in lanes.
pub trait Arith: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self> + AddAssign {
    /// Every lane equal to v.
    fn splat(v: Fp) -> Self;
    fn zero() -> Self {
        Self::splat(field::zero())
    }
    fn one() -> Self {
        Self::splat(field::one())
    }
    /// self · 2^e, 0 ≤ e ≤ 64.
    fn mul_pow2(self, e: u32) -> Self;
}

impl Arith for Fp {
    #[inline(always)]
    fn splat(v: Fp) -> Self {
        v
    }
    #[inline(always)]
    fn mul_pow2(self, e: u32) -> Self {
        field::mul_pow2(self, e)
    }
}

/// Eight F_p lanes as eight scalars: the reference for the vector lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortableF8(pub [Fp; 8]);

impl PortableF8 {
    fn zip(self, o: Self, f: impl Fn(Fp, Fp) -> Fp) -> Self {
        PortableF8(std::array::from_fn(|i| f(self.0[i], o.0[i])))
    }
}

impl Add for PortableF8 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        self.zip(o, |a, b| a + b)
    }
}
impl Sub for PortableF8 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self.zip(o, |a, b| a - b)
    }
}
impl Mul for PortableF8 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.zip(o, |a, b| a * b)
    }
}
impl Neg for PortableF8 {
    type Output = Self;
    fn neg(self) -> Self {
        PortableF8(self.0.map(|a| -a))
    }
}
impl AddAssign for PortableF8 {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl Arith for PortableF8 {
    fn splat(v: Fp) -> Self {
        PortableF8([v; 8])
    }
    fn mul_pow2(self, e: u32) -> Self {
        PortableF8(self.0.map(|a| field::mul_pow2(a, e)))
    }
}

/// Lane types the prover can batch evaluation points into.
pub trait Lanes8: Arith {
    /// An unreduced sum of lane values.
    type Acc: Copy + Default;
    /// Addends an accumulator takes before [`Lanes8::acc_lanes`] must reduce it.
    const ACC_CAPACITY: usize;
    fn from_fps(v: &[Fp; 8]) -> Self;
    fn acc_add(acc: &mut Self::Acc, v: Self);
    fn acc_lanes(acc: &Self::Acc) -> [Fp; 8];
}

impl Lanes8 for PortableF8 {
    type Acc = [Fp; 8];
    const ACC_CAPACITY: usize = usize::MAX;
    fn from_fps(v: &[Fp; 8]) -> Self {
        PortableF8(*v)
    }
    fn acc_add(acc: &mut [Fp; 8], v: Self) {
        for (a, x) in acc.iter_mut().zip(v.0) {
            *a += x;
        }
    }
    fn acc_lanes(acc: &[Fp; 8]) -> [Fp; 8] {
        *acc
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512ifma"))]
impl Lanes8 for super::x86::F8 {
    type Acc = super::x86::Acc8;
    const ACC_CAPACITY: usize = super::x86::Acc8::CAPACITY;
    #[inline(always)]
    fn from_fps(v: &[Fp; 8]) -> Self {
        super::x86::F8::from_fps(v)
    }
    #[inline(always)]
    fn acc_add(acc: &mut Self::Acc, v: Self) {
        acc.add(v)
    }
    fn acc_lanes(acc: &Self::Acc) -> [Fp; 8] {
        acc.lanes()
    }
}

/// The native lane type: AVX-512 IFMA where compiled in, else the portable reference.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512ifma"))]
pub type NativeF8 = super::x86::F8;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512ifma")))]
pub type NativeF8 = PortableF8;

/// How the prover evaluates the round polynomials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// One pair and one point at a time, in scalar F_p.
    Scalar,
    /// Points of several pairs in the lanes of [`NativeF8`].
    Native,
    /// The same with [`PortableF8`] (tests).
    Portable,
}

/// Lanes pay from this degree on (measured on Zen 5, ℓ = 22): a lane product costs 0.83 ns against
/// 1.86 ns scalar, but moving a scalar into a lane costs about 0.6 ns, so lanes win only where a
/// point evaluation does enough products: design B (degree 3 and 4) gains 2–10%, design A
/// (degree 2) loses 3%.
pub const LANE_MIN_DEGREE: usize = 3;

/// The prover's evaluation mode for a system of degree `degree`: native lanes when [`enabled`]
/// and the degree reaches [`LANE_MIN_DEGREE`], scalar otherwise (tests can force any mode per
/// thread).
pub fn mode(degree: usize) -> Mode {
    #[cfg(test)]
    if let Some(m) = FORCE.with(|f| f.get()) {
        return m;
    }
    // FPCHECK_LANES=0 / 1 overrides the degree rule (benchmarks).
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let wanted = ENV.get_or_init(|| std::env::var("FPCHECK_LANES").ok().map(|v| v != "0")).unwrap_or(degree >= LANE_MIN_DEGREE);
    if wanted && enabled() && degree <= 8 {
        Mode::Native
    } else {
        Mode::Scalar
    }
}

/// Whether the vector lanes are available: compiled in on x86-64 with AVX-512F and IFMA (the
/// crate's x86 builds use `-C target-cpu=native`), confirmed at run time.
#[inline]
pub fn enabled() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512ifma"))]
    {
        use std::sync::OnceLock;
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512ifma"))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512ifma")))]
    {
        false
    }
}

#[cfg(test)]
thread_local! {
    /// Test override of [`mode`] for the current thread (rayon workers read the caller's setting
    /// only through the mode captured at the start of each round).
    pub(crate) static FORCE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}
