// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keccak-f[1600] and the SHAKE sponges (FIPS 202), with every permutation's input recorded for the F2 lane
//! (specs/nullstar/mldsa.md V4.1).

/// Round constants ι_r.
pub const RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000, 0x000000000000808b,
    0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008a, 0x0000000000000088,
    0x0000000080008009, 0x000000008000000a, 0x000000008000808b, 0x800000000000008b, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];

/// ρ rotation offsets, lane index x + 5y.
pub const RHO: [u32; 25] = [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14];

/// One round on the state (lane x + 5y).
#[inline]
pub fn round(a: &mut [u64; 25], rc: u64) {
    // θ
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
    // ρ and π: B[y, 2x + 3y] = rot(A[x, y], r[x, y])
    let mut b = [0u64; 25];
    for x in 0..5 {
        for y in 0..5 {
            b[y + 5 * ((2 * x + 3 * y) % 5)] = a[x + 5 * y].rotate_left(RHO[x + 5 * y]);
        }
    }
    // χ
    for y in 0..5 {
        for x in 0..5 {
            a[x + 5 * y] = b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
        }
    }
    // ι
    a[0] ^= rc;
}

/// Keccak-f[1600].
pub fn f1600(a: &mut [u64; 25]) {
    for &rc in &RC {
        round(a, rc);
    }
}

/// A SHAKE sponge (rate in bytes: 168 for SHAKE128, 136 for SHAKE256) that records the input state of every
/// permutation it runs.
#[derive(Clone, Debug)]
pub struct Shake {
    rate: usize,
    state: [u64; 25],
    buf: Vec<u8>,
    squeezing: bool,
    out: Vec<u8>,
    pos: usize,
    /// Input state of every permutation, in order.
    pub perms: Vec<[u64; 25]>,
}

impl Shake {
    pub fn new(rate: usize) -> Self {
        Shake { rate, state: [0; 25], buf: Vec::new(), squeezing: false, out: Vec::new(), pos: 0, perms: Vec::new() }
    }
    pub fn shake128() -> Self {
        Self::new(168)
    }
    pub fn shake256() -> Self {
        Self::new(136)
    }

    fn permute(&mut self) {
        self.perms.push(self.state);
        f1600(&mut self.state);
    }

    fn xor_block(&mut self, block: &[u8]) {
        for (i, chunk) in block.chunks(8).enumerate() {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            self.state[i] ^= u64::from_le_bytes(w);
        }
    }

    pub fn absorb(&mut self, data: &[u8]) {
        assert!(!self.squeezing, "absorb after squeeze");
        self.buf.extend_from_slice(data);
        while self.buf.len() >= self.rate {
            let block: Vec<u8> = self.buf.drain(..self.rate).collect();
            self.xor_block(&block);
            self.permute();
        }
    }

    /// Pad (SHAKE domain bits 1111, then pad10*1) and run the first squeezing permutation.
    fn finish(&mut self) {
        let mut block = std::mem::take(&mut self.buf);
        let len = block.len();
        block.resize(self.rate, 0);
        block[len] ^= 0x1f;
        block[self.rate - 1] ^= 0x80;
        self.xor_block(&block);
        self.permute();
        self.squeezing = true;
        self.refill();
    }

    fn refill(&mut self) {
        self.out = self.state.iter().flat_map(|w| w.to_le_bytes()).take(self.rate).collect();
        self.pos = 0;
    }

    /// Squeeze `n` bytes.
    pub fn squeeze(&mut self, n: usize) -> Vec<u8> {
        if !self.squeezing {
            self.finish();
        }
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            if self.pos == self.rate {
                self.permute();
                self.refill();
            }
            let take = (n - v.len()).min(self.rate - self.pos);
            v.extend_from_slice(&self.out[self.pos..self.pos + take]);
            self.pos += take;
        }
        v
    }
}
