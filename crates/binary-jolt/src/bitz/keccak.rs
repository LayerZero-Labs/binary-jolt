// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keccak-f[1600] on several states at once, for the proof-of-work search ([`super::grind`]).
//!
//! One generic round function over a [`Lane`] type: `u64` (one state, the portable fallback), `__m512i` (eight
//! states, x86-64 with AVX-512F: `vpternlogq` for θ's three-way XOR and χ, `vprolvq` for the rotations) and
//! `uint64x2_t` (two states, AArch64 NEON). Lane i of every word belongs to state i. The x86 kernel is selected at
//! run time ([`is_x86_feature_detected`]) and runs inside a `#[target_feature(enable = "avx512f")]` function, so the
//! portable build stays correct on any x86-64. Every kernel is tested against the scalar permutation, and the
//! scalar one against SHA3-256.
//!
//! **Safety of the API.** [`Lane`] and [`permute`] are crate-private: the `__m512i` lane executes AVX-512F
//! instructions from safe methods, which is sound only inside a function entered after the feature check (review
//! m1). Outside the crate, [`f1600`] is the scalar permutation and [`permute_x8`] the eight-way one, which checks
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

/// π's destination of lane x + 5y: lane y + 5·((2x + 3y) mod 5).
const PI: [usize; 25] = {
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
    // (`grind::Kernel::scan`, [`super::permute_x8`], the tests).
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
}

/// Repeats `$body` with `$i` bound to 0, 1, 2, 3, 4. The round is written out this way so that every state index
/// is a constant: the compiler then keeps the 25 words in registers (a rolled loop over the state can leave it in
/// memory, several times slower).
macro_rules! unroll5 {
    ($i:ident => $body:block) => {{
        {
            let $i = 0usize;
            $body
        }
        {
            let $i = 1usize;
            $body
        }
        {
            let $i = 2usize;
            $body
        }
        {
            let $i = 3usize;
            $body
        }
        {
            let $i = 4usize;
            $body
        }
    }};
}

/// Keccak-f[1600] on every lane (word x + 5y).
#[inline(always)]
pub(crate) fn permute<L: Lane>(state: &mut [L; 25]) {
    let mut a = *state;
    for rc in RC {
        // θ.
        let mut c = [a[0]; 5];
        unroll5!(x => { c[x] = a[x].xor3(a[x + 5], a[x + 10]).xor3(a[x + 15], a[x + 20]); });
        // θ's column update, ρ and π.
        let mut b = [a[0]; 25];
        unroll5!(x => {
            let d = c[(x + 4) % 5].xor(c[(x + 1) % 5].rotl(1));
            unroll5!(y => {
                let i = x + 5 * y;
                b[PI[i]] = a[i].xor(d).rotl(ROT[i]);
            });
        });
        // χ.
        unroll5!(y => {
            unroll5!(x => {
                a[x + 5 * y] = b[x + 5 * y].chi(b[(x + 1) % 5 + 5 * y], b[(x + 2) % 5 + 5 * y]);
            });
        });
        // ι.
        a[0] = a[0].xor(L::splat(rc));
    }
    *state = a;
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
    use sha3::Digest;

    /// SHA3-256 of a message shorter than one 136-byte block, through [`f1600`].
    fn sha3_256(msg: &[u8]) -> [u8; 32] {
        let mut block = [0u8; 200];
        block[..msg.len()].copy_from_slice(msg);
        block[msg.len()] ^= 0x06;
        block[135] ^= 0x80;
        let mut st = words(&block);
        f1600(&mut st);
        std::array::from_fn(|i| st[i / 8].to_le_bytes()[i % 8])
    }

    #[test]
    fn the_permutation_is_sha3s() {
        for msg in [&b""[..], b"abc", b"magnetar bitz proof of work", &[0x5a; 135]] {
            assert_eq!(sha3_256(msg).to_vec(), sha3::Sha3_256::digest(msg).to_vec(), "len {}", msg.len());
        }
        // Keccak-f[1600] of the zero state (Keccak team reference, first and last words).
        let mut z = [0u64; 25];
        f1600(&mut z);
        assert_eq!((z[0], z[24]), (0xF1258F7940E1DDE7, 0xEAF1FF7B5CECA249));
    }

    fn random_states(rng: &mut TestRng, n: usize) -> Vec<[u64; 25]> {
        (0..n).map(|_| std::array::from_fn(|_| rng.next_u64())).collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn eight_lanes_match_the_scalar_permutation() {
        let mut rng = TestRng(0x6ecc);
        for times in [1usize, 1, 2, 3] {
            let states = random_states(&mut rng, 8);
            let mut got: [[u64; 25]; 8] = std::array::from_fn(|l| states[l]);
            if permute_x8(&mut got, times).is_none() {
                assert!(!is_x86_feature_detected!("avx512f"));
                eprintln!("no AVX-512F: the eight-lane kernel is not exercised on this host");
                return;
            }
            for (s, g) in states.iter().zip(got) {
                let mut want = *s;
                for _ in 0..times {
                    f1600(&mut want);
                }
                assert_eq!(g, want, "{times} permutations");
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
