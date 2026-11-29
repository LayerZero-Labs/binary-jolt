//! Keccak-f[1600] (FIPS 202 §3.2–§3.3), written from the standard.
//!
//! The state is 25 lanes, lane (x, y) at index `x + 5 * y`, each a little-endian `u64` (FIPS 202 §B.1). The round
//! constants and the ρ offsets are derived at compile time from the standard's algorithms (the `rc` LFSR of
//! Algorithm 5 and the (t + 1)(t + 2) / 2 walk of Algorithm 2), not copied from a table.
//!
//! `no_std`: an external RISC-V cost harness compiles this file for the guest.

/// Lanes in the state.
pub const LANES: usize = 25;
/// Rate of Keccak-256 in 64-bit lanes (1088 bits): the block the absorb inline XORs in.
pub const RATE_LANES: usize = 17;
/// Rounds of Keccak-f[1600] (12 + 2·ℓ with ℓ = 6).
pub const ROUNDS: usize = 24;

/// Bit `rc(t)` of FIPS 202 Algorithm 5: an 8-bit LFSR, R[i] held in bit i.
const fn rc(t: usize) -> u64 {
    let mut r: u32 = 1; // R = 10000000
    let mut i = 0;
    while i < t % 255 {
        // R = 0 || R; R[0], R[4], R[5], R[6] ^= R[8]; R = Trunc8(R).
        let r8 = (r >> 7) & 1;
        r = (r << 1) & 0xff;
        if r8 == 1 {
            r ^= 0b0111_0001;
        }
        i += 1;
    }
    (r & 1) as u64
}

/// ι round constants (FIPS 202 Algorithm 6): bit 2^j − 1 of RC[i] is rc(j + 7i).
const fn round_constants() -> [u64; ROUNDS] {
    let mut out = [0u64; ROUNDS];
    let mut i = 0;
    while i < ROUNDS {
        let mut j = 0;
        while j <= 6 {
            out[i] |= rc(j + 7 * i) << ((1usize << j) - 1);
            j += 1;
        }
        i += 1;
    }
    out
}

/// ρ offsets (FIPS 202 Algorithm 2), indexed `x + 5 * y`.
const fn rho_offsets() -> [u32; LANES] {
    let mut out = [0u32; LANES];
    let (mut x, mut y) = (1usize, 0usize);
    let mut t = 0;
    while t < 24 {
        out[x + 5 * y] = (((t + 1) * (t + 2) / 2) % 64) as u32;
        let next_y = (2 * x + 3 * y) % 5;
        x = y;
        y = next_y;
        t += 1;
    }
    out
}

pub const ROUND_CONSTANTS: [u64; ROUNDS] = round_constants();
pub const RHO: [u32; LANES] = rho_offsets();

/// Keccak-f[1600] in place.
pub fn keccak_f1600(a: &mut [u64; LANES]) {
    for rc in ROUND_CONSTANTS {
        // θ: XOR every lane with the parities of two neighbouring columns.
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        // ρ then π: lane (x, y) rotates by r[x, y] and moves to (y, 2x + 3y).
        let mut b = [0u64; LANES];
        for x in 0..5 {
            for y in 0..5 {
                b[y + 5 * ((2 * x + 3 * y) % 5)] = a[x + 5 * y].rotate_left(RHO[x + 5 * y]);
            }
        }
        // χ: the only nonlinear step, row by row.
        for y in 0..5 {
            for x in 0..5 {
                a[x + 5 * y] = b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
            }
        }
        // ι
        a[0] ^= rc;
    }
}

/// Jolt's KECCAK256_ABSORB_PERMUTE: XOR a rate block into the first 17 lanes, then permute.
pub fn absorb_permute(state: &mut [u64; LANES], block: &[u64; RATE_LANES]) {
    for (lane, word) in state.iter_mut().zip(block) {
        *lane ^= word;
    }
    keccak_f1600(state);
}
