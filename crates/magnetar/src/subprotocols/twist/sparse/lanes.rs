//! Up to four field elements handled as one, one per term of a cycle polynomial: in one ZMM register on x86-64
//! with AVX-512F and VPCLMULQDQ (one product per instruction for all of them), elsewhere in an array. The register
//! Twist keeps its per-cell sums, folded values and pair sums in this form, so each of its accesses, writes and
//! products is one operation instead of one per term.

use crate::protocol::K;
#[cfg(not(zmm))]
use crate::field::simd::{Mul, Wide, V};
#[cfg(zmm)]
use crate::field::simd::{Mul, Mul4, Wide4, V, V4};

/// N field elements (N <= 4), lane t the term t's; with ZMM the lanes from N on are zero.
#[derive(Clone, Copy)]
pub(crate) struct Lanes<const N: usize>(#[cfg(zmm)] V4, #[cfg(not(zmm))] [V; N]);

/// A fixed multiplier per lane (its Karatsuba fold computed once).
#[derive(Clone, Copy)]
pub(crate) struct LaneMul<const N: usize>(#[cfg(zmm)] Mul4, #[cfg(not(zmm))] [Mul; N]);

/// Unreduced sums of lane-by-lane products, one reduction per lane in `reduced`.
#[derive(Clone, Copy)]
pub(crate) struct LaneAcc<const N: usize>(#[cfg(zmm)] Wide4, #[cfg(not(zmm))] [Wide; N]);

#[cfg(zmm)]
impl<const N: usize> Lanes<N> {
    const FITS: () = assert!(N <= 4, "at most four lanes");

    #[inline(always)]
    pub fn zero() -> Self {
        let () = Self::FITS;
        Lanes(V4::zero())
    }

    /// Lane t is f(t) (t < N).
    #[inline(always)]
    pub fn of(f: impl Fn(usize) -> K) -> Self {
        let () = Self::FITS;
        Lanes(V4::from_lanes(std::array::from_fn(|t| if t < N { V::of(f(t)) } else { V::zero() })))
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Lanes(self.0.add(o.0))
    }

    /// The N lanes.
    #[inline(always)]
    pub fn get(self) -> [K; N] {
        let l = self.0.lanes();
        std::array::from_fn(|t| l[t].get())
    }

    /// The lanes s[0..N] (a masked load: nothing past them is read).
    #[inline(always)]
    pub fn load(s: &[K]) -> Self {
        use std::arch::x86_64::_mm512_maskz_loadu_epi64;
        assert!(s.len() >= N);
        // SAFETY: the mask covers the 2N words of s[0..N] (asserted in bounds); masked-out words are not
        // accessed; K is a 16-byte u128 wrapper; the module is compiled only with avx512f.
        Lanes(V4(unsafe { _mm512_maskz_loadu_epi64(Self::WORDS, s.as_ptr() as *const i64) }))
    }

    /// Write the lanes into s[0..N] (a masked store: nothing past them is written).
    #[inline(always)]
    pub fn store(self, s: &mut [std::mem::MaybeUninit<K>]) {
        use std::arch::x86_64::_mm512_mask_storeu_epi64;
        assert!(s.len() >= N);
        // SAFETY: as in `load`, for writes.
        unsafe { _mm512_mask_storeu_epi64(s.as_mut_ptr() as *mut i64, Self::WORDS, self.0 .0) }
    }

    /// The 64-bit words of N lanes.
    const WORDS: u8 = ((1u16 << (2 * N)) - 1) as u8;
}

#[cfg(not(zmm))]
impl<const N: usize> Lanes<N> {
    #[inline(always)]
    pub fn zero() -> Self {
        Lanes([V::zero(); N])
    }

    /// Lane t is f(t).
    #[inline(always)]
    pub fn of(f: impl Fn(usize) -> K) -> Self {
        Lanes(std::array::from_fn(|t| V::of(f(t))))
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Lanes(std::array::from_fn(|t| self.0[t].add(o.0[t])))
    }

    /// The N lanes.
    #[inline(always)]
    pub fn get(self) -> [K; N] {
        self.0.map(V::get)
    }

    /// The lanes s[0..N].
    #[inline(always)]
    pub fn load(s: &[K]) -> Self {
        Lanes(std::array::from_fn(|t| V::at(s, t)))
    }

    /// Write the lanes into s[0..N].
    #[inline(always)]
    pub fn store(self, s: &mut [std::mem::MaybeUninit<K>]) {
        for (d, x) in s[..N].iter_mut().zip(self.0) {
            d.write(x.get());
        }
    }
}

#[cfg(zmm)]
impl<const N: usize> LaneMul<N> {
    /// The lanes of `m` as multipliers.
    #[inline(always)]
    pub fn of(m: Lanes<N>) -> Self {
        LaneMul(Mul4::of(m.0))
    }

    /// `m` in every lane.
    #[inline(always)]
    pub fn splat(m: K) -> Self {
        LaneMul(Mul4::splat(&Mul::new(m)))
    }

    /// m x, lane by lane.
    #[inline(always)]
    pub fn mul(&self, x: Lanes<N>) -> Lanes<N> {
        Lanes(self.0.mul(x.0))
    }
}

#[cfg(not(zmm))]
impl<const N: usize> LaneMul<N> {
    /// The lanes of `m` as multipliers.
    #[inline(always)]
    pub fn of(m: Lanes<N>) -> Self {
        LaneMul(m.0.map(Mul::of))
    }

    /// `m` in every lane.
    #[inline(always)]
    pub fn splat(m: K) -> Self {
        LaneMul([Mul::new(m); N])
    }

    /// m x, lane by lane.
    #[inline(always)]
    pub fn mul(&self, x: Lanes<N>) -> Lanes<N> {
        Lanes(std::array::from_fn(|t| self.0[t].mul(x.0[t])))
    }
}

#[cfg(zmm)]
impl<const N: usize> LaneAcc<N> {
    #[inline(always)]
    pub fn zero() -> Self {
        LaneAcc(Wide4::zero())
    }

    /// self += m x, lane by lane.
    #[inline(always)]
    pub fn madd(&mut self, m: &LaneMul<N>, x: Lanes<N>) {
        self.0.madd(&m.0, x.0);
    }

    /// self += a b, lane by lane.
    #[inline(always)]
    pub fn madd2(&mut self, a: Lanes<N>, b: Lanes<N>) {
        self.0.madd2(a.0, b.0);
    }

    #[inline(always)]
    pub fn reduced(self) -> Lanes<N> {
        Lanes(self.0.reduced())
    }
}

#[cfg(not(zmm))]
impl<const N: usize> LaneAcc<N> {
    #[inline(always)]
    pub fn zero() -> Self {
        LaneAcc([Wide::zero(); N])
    }

    /// self += m x, lane by lane.
    #[inline(always)]
    pub fn madd(&mut self, m: &LaneMul<N>, x: Lanes<N>) {
        for t in 0..N {
            self.0[t].madd(&m.0[t], x.0[t]);
        }
    }

    /// self += a b, lane by lane.
    #[inline(always)]
    pub fn madd2(&mut self, a: Lanes<N>, b: Lanes<N>) {
        for t in 0..N {
            self.0[t].madd2(a.0[t], b.0[t]);
        }
    }

    #[inline(always)]
    pub fn reduced(self) -> Lanes<N> {
        Lanes(self.0.map(Wide::reduced))
    }
}

/// The folds of a 64-bit word at N value points at once (lane t: the t-th fold): 8 byte tables whose rows are
/// [`Lanes`], so a fold is eight row loads and their sum.
pub(crate) struct LaneFold<const N: usize> {
    rows: Box<[Lanes<N>; 8 * 256]>,
}

impl<const N: usize> LaneFold<N> {
    /// Lane t folds by `folds[t]`.
    pub fn new(folds: [&super::super::WordFold; N]) -> Self {
        let rows: Vec<Lanes<N>> = (0..8 * 256).map(|i| Lanes::of(|t| folds[t].tables[i / 256][i % 256])).collect();
        LaneFold { rows: rows.into_boxed_slice().try_into().ok().expect("8 tables of 256 rows") }
    }

    /// fold_t(w) in lane t.
    #[inline(always)]
    pub fn fold(&self, w: u64) -> Lanes<N> {
        let r = &self.rows;
        let at = |g: usize| r[(g << 8) | ((w >> (8 * g)) & 0xff) as usize];
        (at(0).add(at(1)).add(at(2).add(at(3)))).add(at(4).add(at(5)).add(at(6).add(at(7))))
    }
}
