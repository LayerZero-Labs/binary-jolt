// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keccak-f[1600] on several states at once, for the proof-of-work search ([`super`]).
//!
//! One generic round function over a [`Lane`] type: `u64` (one state, the portable fallback), `__m512i` (eight
//! states, x86-64 with AVX-512F: `vpternlogq` for θ's three-way XOR and χ, `vprolvq` for the rotations) and
//! `uint64x2_t` (two states, AArch64 NEON), and on AArch64 with the SHA3 extension `Sha3x2` (two states: EOR3, RAX1,
//! XAR, BCAX) and [`Mix`] (two lane types side by side, e.g. a `Sha3x2` beside a scalar state). Lane i of every word
//! belongs to state i. The round is written out with literal lane indices ([`round`]), and the proof-of-work check
//! needs only word 0, whose last round computes nothing else ([`permute_word0`]). The x86 and SHA3 kernels are
//! selected at run time ([`is_x86_feature_detected`], `is_aarch64_feature_detected`) and run inside
//! `#[target_feature]` functions, so the portable build stays correct on any host. Every kernel is tested against
//! the scalar permutation, and the written-out round against the textbook one.
//!
//! **Safety of the API.** [`Lane`] and [`permute`] are crate-private: the `__m512i` and `Sha3x2` lanes execute
//! AVX-512F and SHA3 instructions from safe methods, which is sound only inside a function entered after the feature
//! check.
//! Outside the crate, [`f1600`] is the scalar permutation and [`permute_x8`] the eight-way one, which checks
//! the feature itself.

/// The 24 round constants (ι).
pub const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// ρ's rotation of lane x + 5y.
pub const ROT: [u32; 25] =
    [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14];

/// π's destination of lane x + 5y: lane y + 5·((2x + 3y) mod 5) (the textbook round of the tests and of the guest
/// Keccak circuit, `keccak::circuit`; [`round`] has it written out).
#[cfg(any(test, feature = "pcs-flock"))]
pub(crate) const PI: [usize; 25] = {
    let mut t = [0usize; 25];
    let mut i = 0;
    while i < 25 {
        let (x, y) = (i % 5, i / 5);
        t[i] = y + 5 * ((2 * x + 3 * y) % 5);
        i += 1;
    }
    t
};

/// The word operations of the permutation, on one or several states. Crate-private: see the module's safety note.
pub(crate) trait Lane: Copy {
    fn xor(self, o: Self) -> Self;
    fn xor3(self, a: Self, b: Self) -> Self;
    /// self ^ (!a & b).
    fn chi(self, a: Self, b: Self) -> Self;
    fn rotl(self, n: u32) -> Self;
    fn splat(c: u64) -> Self;
    /// self ^ rotl(b, 1) (θ's column parity; one RAX1 with the SHA3 extension).
    #[inline(always)]
    fn rax1(self, b: Self) -> Self {
        self.xor(b.rotl(1))
    }
    /// rotl(self ^ d, L), given R = (64 − L) mod 64 as well (θ's update, then ρ; one XAR with the SHA3 extension,
    /// whose immediate is the right rotation).
    #[inline(always)]
    fn xor_rotl<const L: u32, const R: i32>(self, d: Self) -> Self {
        self.xor(d).rotl(L)
    }
}

/// Two lane types side by side: one permutation step runs on both (independent instruction streams the core
/// interleaves, e.g. NEON states next to a scalar state on the integer pipes).
/// Used by the AArch64 Hybrid kernel (and the tests) only.
#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) struct Mix<A, B>(pub A, pub B);

impl<A: Lane, B: Lane> Lane for Mix<A, B> {
    #[inline(always)]
    fn xor(self, o: Self) -> Self {
        Mix(self.0.xor(o.0), self.1.xor(o.1))
    }
    #[inline(always)]
    fn xor3(self, a: Self, b: Self) -> Self {
        Mix(self.0.xor3(a.0, b.0), self.1.xor3(a.1, b.1))
    }
    #[inline(always)]
    fn chi(self, a: Self, b: Self) -> Self {
        Mix(self.0.chi(a.0, b.0), self.1.chi(a.1, b.1))
    }
    #[inline(always)]
    fn rotl(self, n: u32) -> Self {
        Mix(self.0.rotl(n), self.1.rotl(n))
    }
    #[inline(always)]
    fn splat(c: u64) -> Self {
        Mix(A::splat(c), B::splat(c))
    }
    #[inline(always)]
    fn rax1(self, b: Self) -> Self {
        Mix(self.0.rax1(b.0), self.1.rax1(b.1))
    }
    #[inline(always)]
    fn xor_rotl<const L: u32, const R: i32>(self, d: Self) -> Self {
        Mix(self.0.xor_rotl::<L, R>(d.0), self.1.xor_rotl::<L, R>(d.1))
    }
}

impl Lane for u64 {
    #[inline(always)]
    fn xor(self, o: u64) -> u64 {
        self ^ o
    }
    #[inline(always)]
    fn xor3(self, a: u64, b: u64) -> u64 {
        self ^ a ^ b
    }
    #[inline(always)]
    fn chi(self, a: u64, b: u64) -> u64 {
        self ^ (!a & b)
    }
    #[inline(always)]
    fn rotl(self, n: u32) -> u64 {
        self.rotate_left(n)
    }
    #[inline(always)]
    fn splat(c: u64) -> u64 {
        c
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Lane;
    use std::arch::x86_64::*;

    /// [`super::permute_x8`] once AVX-512F is known to be present.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn permute_x8(states: &mut [[u64; 25]; 8], times: usize) {
        let mut v: [__m512i; 25] = std::array::from_fn(|w| {
            let lanes: [u64; 8] = std::array::from_fn(|l| states[l][w]);
            _mm512_loadu_si512(lanes.as_ptr() as *const _)
        });
        for _ in 0..times {
            super::permute(&mut v);
        }
        for (w, x) in v.iter().enumerate() {
            let mut lanes = [0u64; 8];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, *x);
            for (state, lane) in states.iter_mut().zip(lanes) {
                state[w] = lane;
            }
        }
    }

    // SAFETY (every method): `Lane` is crate-private, and the crate uses the `__m512i` lane only inside
    // `#[target_feature(enable = "avx512f")]` functions entered after detecting AVX-512F at run time
    // (`pow::Kernel::scan`, [`super::permute_x8`], the tests).
    impl Lane for __m512i {
        #[inline(always)]
        fn xor(self, o: Self) -> Self {
            unsafe { _mm512_xor_si512(self, o) }
        }
        #[inline(always)]
        fn xor3(self, a: Self, b: Self) -> Self {
            unsafe { _mm512_ternarylogic_epi64::<0x96>(self, a, b) }
        }
        #[inline(always)]
        fn chi(self, a: Self, b: Self) -> Self {
            // self ^ (!a & b): the truth table over (self, a, b) is 0xD2.
            unsafe { _mm512_ternarylogic_epi64::<0xD2>(self, a, b) }
        }
        #[inline(always)]
        fn rotl(self, n: u32) -> Self {
            unsafe { _mm512_rolv_epi64(self, _mm512_set1_epi64(n as i64)) }
        }
        #[inline(always)]
        fn splat(c: u64) -> Self {
            unsafe { _mm512_set1_epi64(c as i64) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lane;
    use std::arch::aarch64::*;

    // SAFETY (every method): NEON is baseline on AArch64.
    impl Lane for uint64x2_t {
        #[inline(always)]
        fn xor(self, o: Self) -> Self {
            unsafe { veorq_u64(self, o) }
        }
        #[inline(always)]
        fn xor3(self, a: Self, b: Self) -> Self {
            unsafe { veorq_u64(self, veorq_u64(a, b)) }
        }
        #[inline(always)]
        fn chi(self, a: Self, b: Self) -> Self {
            // vbicq(b, a) = b & !a.
            unsafe { veorq_u64(self, vbicq_u64(b, a)) }
        }
        #[inline(always)]
        fn rotl(self, n: u32) -> Self {
            if n == 0 {
                return self;
            }
            // A negative shift count shifts right.
            unsafe { vorrq_u64(vshlq_u64(self, vdupq_n_s64(n as i64)), vshlq_u64(self, vdupq_n_s64(n as i64 - 64))) }
        }
        #[inline(always)]
        fn splat(c: u64) -> Self {
            unsafe { vdupq_n_u64(c) }
        }
    }

    /// Two states per register with the SHA3 extension (FEAT_SHA3): EOR3 for θ's three-way XORs, RAX1 for its
    /// column update, XAR for θ's update and ρ together, BCAX for χ. Crate-private like [`Lane`]: its methods execute
    /// SHA3 instructions, sound only inside a function entered after detecting the feature
    /// (`pow::Kernel::scan`, the tests).
    #[derive(Clone, Copy)]
    pub(crate) struct Sha3x2(pub(crate) uint64x2_t);

    // SAFETY (every method): NEON is baseline on AArch64; the SHA3 instructions run only after the feature check
    // (see the type's note).
    impl Lane for Sha3x2 {
        #[inline(always)]
        fn xor(self, o: Self) -> Self {
            unsafe { Sha3x2(veorq_u64(self.0, o.0)) }
        }
        #[inline(always)]
        fn xor3(self, a: Self, b: Self) -> Self {
            unsafe { Sha3x2(veor3q_u64(self.0, a.0, b.0)) }
        }
        #[inline(always)]
        fn chi(self, a: Self, b: Self) -> Self {
            // BCAX: self ^ (b & !a).
            unsafe { Sha3x2(vbcaxq_u64(self.0, b.0, a.0)) }
        }
        #[inline(always)]
        fn rotl(self, n: u32) -> Self {
            Sha3x2(self.0.rotl(n))
        }
        #[inline(always)]
        fn splat(c: u64) -> Self {
            unsafe { Sha3x2(vdupq_n_u64(c)) }
        }
        #[inline(always)]
        fn rax1(self, b: Self) -> Self {
            unsafe { Sha3x2(vrax1q_u64(self.0, b.0)) }
        }
        #[inline(always)]
        fn xor_rotl<const L: u32, const R: i32>(self, d: Self) -> Self {
            // XAR: rotr(self ^ d, R) = rotl(self ^ d, L).
            unsafe { Sha3x2(vxarq_u64::<R>(self.0, d.0)) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Sha3x2;

/// θ and the inputs of χ of one round: the column parities, their updates d, and every lane's ρ∘π image
/// b[π(i)] = rotl(a[i] ^ d[x], ρ[i]), plane by plane, each lane index and rotation a literal (so every word stays in a
/// register and the SHA3 extension's XAR takes its immediate).
macro_rules! theta_rho_pi {
    ($a:ident, $L:ty => $c:ident, $d:ident) => {
        let $c: [$L; 5] = [
            $a[0].xor3($a[5], $a[10]).xor3($a[15], $a[20]),
            $a[1].xor3($a[6], $a[11]).xor3($a[16], $a[21]),
            $a[2].xor3($a[7], $a[12]).xor3($a[17], $a[22]),
            $a[3].xor3($a[8], $a[13]).xor3($a[18], $a[23]),
            $a[4].xor3($a[9], $a[14]).xor3($a[19], $a[24]),
        ];
        let $d: [$L; 5] = [$c[4].rax1($c[1]), $c[0].rax1($c[2]), $c[1].rax1($c[3]), $c[2].rax1($c[4]), $c[3].rax1($c[0])];
    };
}

/// b = rotl(a[i] ^ d, l) with l a literal.
macro_rules! xr {
    ($a:ident[$i:literal], $d:expr, $l:literal) => {
        $a[$i].xor_rotl::<$l, { (64 - $l) % 64 }>($d)
    };
}

/// One plane of χ: out[k] = b[k] ^ (!b[k + 1] & b[k + 2]) (indices mod 5).
macro_rules! chi5 {
    ($b:ident) => {
        [$b[0].chi($b[1], $b[2]), $b[1].chi($b[2], $b[3]), $b[2].chi($b[3], $b[4]), $b[3].chi($b[4], $b[0]), $b[4].chi($b[0], $b[1])]
    };
}

/// One round of Keccak-f[1600] on every lane (word x + 5y), round constant `rc`.
#[inline(always)]
fn round<L: Lane>(a: &mut [L; 25], rc: u64) {
    theta_rho_pi!(a, L => c, d);
    let _ = c;
    // ρ∘π: plane y of b takes lanes x + 5·((x + 3y) mod 5)… written out (b[π(i)] = rotl(a[i] ^ d[i mod 5], ρ[i])).
    let p0 = [a[0].xor(d[0]), xr!(a[6], d[1], 44), xr!(a[12], d[2], 43), xr!(a[18], d[3], 21), xr!(a[24], d[4], 14)];
    let p1 = [xr!(a[3], d[3], 28), xr!(a[9], d[4], 20), xr!(a[10], d[0], 3), xr!(a[16], d[1], 45), xr!(a[22], d[2], 61)];
    let p2 = [xr!(a[1], d[1], 1), xr!(a[7], d[2], 6), xr!(a[13], d[3], 25), xr!(a[19], d[4], 8), xr!(a[20], d[0], 18)];
    let p3 = [xr!(a[4], d[4], 27), xr!(a[5], d[0], 36), xr!(a[11], d[1], 10), xr!(a[17], d[2], 15), xr!(a[23], d[3], 56)];
    let p4 = [xr!(a[2], d[2], 62), xr!(a[8], d[3], 55), xr!(a[14], d[4], 39), xr!(a[15], d[0], 41), xr!(a[21], d[1], 2)];
    let [o0, o1, o2, o3, o4] = chi5!(p0);
    let [o5, o6, o7, o8, o9] = chi5!(p1);
    let [o10, o11, o12, o13, o14] = chi5!(p2);
    let [o15, o16, o17, o18, o19] = chi5!(p3);
    let [o20, o21, o22, o23, o24] = chi5!(p4);
    // ι.
    *a = [
        o0.xor(L::splat(rc)),
        o1,
        o2,
        o3,
        o4,
        o5,
        o6,
        o7,
        o8,
        o9,
        o10,
        o11,
        o12,
        o13,
        o14,
        o15,
        o16,
        o17,
        o18,
        o19,
        o20,
        o21,
        o22,
        o23,
        o24,
    ];
}

/// Keccak-f[1600] on every lane (word x + 5y).
#[inline(always)]
pub(crate) fn permute<L: Lane>(state: &mut [L; 25]) {
    let mut a = *state;
    for rc in RC {
        round(&mut a, rc);
    }
    *state = a;
}

/// Word 0 of Keccak-f[1600](state) on every lane: the proof-of-work check word. The last round computes only what
/// word 0 needs (its θ parities, three ρ∘π lanes and one χ).
#[inline(always)]
pub(crate) fn permute_word0<L: Lane>(state: &[L; 25]) -> L {
    let mut a = *state;
    for &rc in &RC[..23] {
        round(&mut a, rc);
    }
    theta_rho_pi!(a, L => c, d);
    let _ = c;
    let (b0, b1, b2) = (a[0].xor(d[0]), xr!(a[6], d[1], 44), xr!(a[12], d[2], 43));
    b0.chi(b1, b2).xor(L::splat(RC[23]))
}

/// The scalar permutation.
pub fn f1600(a: &mut [u64; 25]) {
    permute(a)
}

/// `times` successive Keccak-f[1600] permutations of eight states at once (AVX-512F, state l in lane l), or `None`
/// on a host without AVX-512F. Safe: it checks the feature before the eight-lane kernel runs.
pub fn permute_x8(states: &mut [[u64; 25]; 8], times: usize) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512F was detected just above.
        unsafe { x86::permute_x8(states, times) };
        return Some(());
    }
    let _ = (states, times);
    None
}

/// The 25 little-endian words of a 200-byte state.
pub fn words(state: &[u8; 200]) -> [u64; 25] {
    std::array::from_fn(|i| u64::from_le_bytes(state[8 * i..8 * i + 8].try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    fn random_states(rng: &mut TestRng, n: usize) -> Vec<[u64; 25]> {
        (0..n).map(|_| std::array::from_fn(|_| rng.next_u64())).collect()
    }

    /// The textbook round (θ, ρ, π, χ, ι from the tables [`ROT`] and [`PI`]), the reference of the written-out one.
    fn textbook(a: &mut [u64; 25]) {
        for rc in RC {
            let c: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |acc, y| acc ^ a[x + 5 * y]));
            let mut b = [0u64; 25];
            for i in 0..25 {
                let x = i % 5;
                let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
                b[PI[i]] = (a[i] ^ d).rotate_left(ROT[i]);
            }
            for i in 0..25 {
                let (x, y) = (i % 5, i / 5);
                a[i] = b[i] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
            }
            a[0] ^= rc;
        }
    }

    #[test]
    fn the_written_out_round_is_the_textbook_round() {
        let mut rng = TestRng(0x6ece);
        // Keccak-f[1600] of the zero state (Keccak team reference, first and last words).
        let mut z = [0u64; 25];
        f1600(&mut z);
        assert_eq!((z[0], z[24]), (0xF1258F7940E1DDE7, 0xEAF1FF7B5CECA249));
        for s in random_states(&mut rng, 20) {
            let (mut want, mut got) = (s, s);
            textbook(&mut want);
            f1600(&mut got);
            assert_eq!(got, want);
            assert_eq!(permute_word0(&s), want[0]);
            // Two lane types side by side.
            let mut mix: [Mix<u64, u64>; 25] = std::array::from_fn(|i| Mix(s[i], s[(i + 7) % 25]));
            permute(&mut mix);
            let mut other: [u64; 25] = std::array::from_fn(|i| s[(i + 7) % 25]);
            f1600(&mut other);
            assert!((0..25).all(|i| mix[i].0 == want[i] && mix[i].1 == other[i]));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sha3_lanes_match_the_scalar_permutation() {
        use std::arch::aarch64::*;
        if !std::arch::is_aarch64_feature_detected!("sha3") {
            eprintln!("no FEAT_SHA3: the SHA3 kernel is not exercised on this host");
            return;
        }
        let mut rng = TestRng(0x6ecf);
        for _ in 0..20 {
            let states = random_states(&mut rng, 2);
            // SAFETY: NEON is baseline on AArch64, and FEAT_SHA3 was detected above.
            let mut v: [Sha3x2; 25] = std::array::from_fn(|w| Sha3x2(unsafe { vld1q_u64([states[0][w], states[1][w]].as_ptr()) }));
            let w0 = permute_word0(&v);
            permute(&mut v);
            for (l, s) in states.iter().enumerate() {
                let mut want = *s;
                f1600(&mut want);
                let lane = |x: uint64x2_t| {
                    let mut o = [0u64; 2];
                    // SAFETY: NEON is baseline on AArch64; the store writes a two-element array.
                    unsafe { vst1q_u64(o.as_mut_ptr(), x) };
                    o[l]
                };
                let got: [u64; 25] = std::array::from_fn(|w| lane(v[w].0));
                assert_eq!(got, want);
                assert_eq!(lane(w0.0), want[0]);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn two_lanes_match_the_scalar_permutation() {
        use std::arch::aarch64::*;
        let mut rng = TestRng(0x6ecd);
        for _ in 0..20 {
            let states = random_states(&mut rng, 2);
            // SAFETY: NEON is baseline on AArch64.
            let mut v: [uint64x2_t; 25] =
                std::array::from_fn(|w| unsafe { vld1q_u64([states[0][w], states[1][w]].as_ptr()) });
            permute(&mut v);
            for (l, s) in states.iter().enumerate() {
                let mut want = *s;
                f1600(&mut want);
                let got: [u64; 25] = std::array::from_fn(|w| {
                    let mut x = [0u64; 2];
                    unsafe { vst1q_u64(x.as_mut_ptr(), v[w]) };
                    x[l]
                });
                assert_eq!(got, want);
            }
        }
    }
}
