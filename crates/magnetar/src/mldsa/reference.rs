// SPDX-License-Identifier: MIT OR Apache-2.0
//! FIPS 204 `Verify_internal` for the instance's parameter set (ML-DSA-44 or ML-DSA-87) with external μ, keeping every intermediate value the two lanes read
//! (specs/nullstar/mldsa.md V3). This is the executable semantics of one call: [`verify`] returns the output bit and
//! the [`Trace`].

use super::keccak::Shake;
use super::params::*;

/// a·b mod q.
#[inline]
pub fn mulq(a: u32, b: u32) -> u32 {
    ((a as u64 * b as u64) % Q as u64) as u32
}

/// ζ^brv8(k) mod q for k < 256 (FIPS 204 Appendix B), ζ = 1753.
pub fn zetas() -> [u32; N] {
    let mut pow = [0u32; N];
    pow[0] = 1;
    for k in 1..N {
        pow[k] = mulq(pow[k - 1], ZETA);
    }
    std::array::from_fn(|k| pow[(k as u8).reverse_bits() as usize])
}

/// FIPS 204 Algorithm 41 (NTT), canonical residues in and out.
pub fn ntt(w: &[u32; N]) -> [u32; N] {
    let z = zetas();
    let mut a = *w;
    let (mut m, mut len) = (0, 128);
    while len >= 1 {
        let mut start = 0;
        while start < N {
            m += 1;
            for j in start..start + len {
                let t = mulq(z[m], a[j + len]);
                a[j + len] = (a[j] + Q - t) % Q;
                a[j] = (a[j] + t) % Q;
            }
            start += 2 * len;
        }
        len /= 2;
    }
    a
}

/// FIPS 204 Algorithm 42 (NTT⁻¹), canonical residues in and out.
pub fn intt(w: &[u32; N]) -> [u32; N] {
    let z = zetas();
    let mut a = *w;
    let (mut m, mut len) = (N, 1);
    while len < N {
        let mut start = 0;
        while start < N {
            m -= 1;
            let zm = Q - z[m];
            for j in start..start + len {
                let t = a[j];
                a[j] = (t + a[j + len]) % Q;
                a[j + len] = mulq(zm, (t + Q - a[j + len]) % Q);
            }
            start += 2 * len;
        }
        len *= 2;
    }
    a.map(|x| mulq(x, N_INV))
}

/// RejNTTPoly (FIPS 204 Algorithm 30) on the fixed 5-block stream: the accepted coefficients, the 280 samples and
/// their accept bits. `None` if 5 blocks hold fewer than 256 accepted samples (probability below 2^-128; V3.4).
pub struct ExpandEntry {
    pub coeffs: [u32; N],
    pub samples: Vec<u32>,
    pub accept: Vec<bool>,
    pub perms: Vec<[u64; 25]>,
}

pub fn rej_ntt_poly(rho: &[u8; 32], s: u8, r: u8) -> Option<ExpandEntry> {
    let mut g = Shake::shake128();
    g.absorb(rho);
    g.absorb(&[s, r]);
    let stream = g.squeeze(EXPANDA_BLOCKS * 168);
    let samples: Vec<u32> =
        stream.chunks(3).map(|b| b[0] as u32 | (b[1] as u32) << 8 | ((b[2] & 0x7f) as u32) << 16).collect();
    let accept: Vec<bool> = samples.iter().map(|&x| x < Q).collect();
    let acc: Vec<u32> = samples.iter().copied().filter(|&x| x < Q).take(N).collect();
    if acc.len() < N {
        return None;
    }
    Some(ExpandEntry { coeffs: std::array::from_fn(|i| acc[i]), samples, accept, perms: g.perms })
}

/// SampleInBall (FIPS 204 Algorithm 29) on the fixed 2-block stream: c ∈ {−1, 0, 1}^256 and the swap positions.
/// `None` if two blocks are not enough (never for τ = 39: 264 bytes after the signs, 39 needed, each accepted with
/// probability ≥ 218/256).
pub struct BallTrace {
    pub c: [i8; N],
    pub signs: u64,
    pub positions: Vec<u8>,
    pub perms: Vec<[u64; 25]>,
}

pub fn sample_in_ball(ctilde: &[u8; CTILDE_BYTES]) -> Option<BallTrace> {
    let mut h = Shake::shake256();
    h.absorb(ctilde);
    let stream = h.squeeze(BALL_BLOCKS * 136);
    let signs = u64::from_le_bytes(stream[..8].try_into().ok()?);
    let mut c = [0i8; N];
    let mut positions = Vec::with_capacity(TAU);
    let mut p = 8;
    for i in N - TAU..N {
        let j = loop {
            let j = *stream.get(p)?;
            p += 1;
            if j as usize <= i {
                break j;
            }
        };
        c[i] = c[j as usize];
        c[j as usize] = if (signs >> (i + TAU - N)) & 1 == 1 { -1 } else { 1 };
        positions.push(j);
    }
    Some(BallTrace { c, signs, positions, perms: h.perms })
}

/// Little-endian bit unpacking of `bits`-bit fields.
pub fn unpack(bytes: &[u8], bits: usize, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (0..bits).fold(0u32, |v, b| v | (((bytes[(i * bits + b) / 8] >> ((i * bits + b) % 8)) & 1) as u32) << b))
        .collect()
}

/// Little-endian bit packing of `bits`-bit fields.
pub fn pack(vals: &[u32], bits: usize) -> Vec<u8> {
    let mut out = vec![0u8; (vals.len() * bits).div_ceil(8)];
    for (i, &v) in vals.iter().enumerate() {
        for b in 0..bits {
            out[(i * bits + b) / 8] |= (((v >> b) & 1) as u8) << ((i * bits + b) % 8);
        }
    }
    out
}

/// HintBitUnpack (FIPS 204 Algorithm 21); `None` is ⊥.
pub fn hint_unpack(y: &[u8]) -> Option<[[bool; N]; K]> {
    let mut h = [[false; N]; K];
    let mut index = 0usize;
    for (i, hi) in h.iter_mut().enumerate() {
        let end = y[OMEGA + i] as usize;
        if end < index || end > OMEGA {
            return None;
        }
        let first = index;
        while index < end {
            if index > first && y[index - 1] >= y[index] {
                return None;
            }
            hi[y[index] as usize] = true;
            index += 1;
        }
    }
    if y[index..OMEGA].iter().any(|&b| b != 0) {
        return None;
    }
    Some(h)
}

/// Decompose (FIPS 204 Algorithm 36) of a canonical r: (r1, r0) with r0 ∈ (−γ₂, γ₂] (or r0 − 1 in the corner case).
pub fn decompose(r: u32) -> (u32, i32) {
    let a = 2 * GAMMA2 as i32;
    let mut r0 = (r as i32) % a;
    if r0 > a / 2 {
        r0 -= a;
    }
    if r as i32 - r0 == Q as i32 - 1 {
        (0, r0 - 1)
    } else {
        (((r as i32 - r0) / a) as u32, r0)
    }
}

/// UseHint (FIPS 204 Algorithm 40).
pub fn use_hint(h: bool, r: u32) -> u32 {
    let m = W1_MOD;
    let (r1, r0) = decompose(r);
    match (h, r0 > 0) {
        (false, _) => r1,
        (true, true) => (r1 + 1) % m,
        (true, false) => (r1 + m - 1) % m,
    }
}

/// Every value of one verification that the lanes read. Signed coefficients are kept as integers; NTT-domain and
/// coefficient-domain values mod q are canonical.
#[derive(Clone, Debug)]
pub struct Trace {
    pub rho: [u8; 32],
    /// t1 (10-bit fields).
    pub t1: [[u32; N]; K],
    pub ctilde: [u8; CTILDE_BYTES],
    /// The Z_BITS-bit encodings e = γ₁ − z.
    pub z_enc: [[u32; N]; L],
    /// The hint, `None` if malformed.
    pub hint: Option<[[bool; N]; K]>,
    pub a_hat: [[[u32; N]; L]; K],
    pub c: [i8; N],
    pub z_hat: [[u32; N]; L],
    pub c_hat: [u32; N],
    /// NTT(t1·2^d).
    pub t1_hat: [[u32; N]; K],
    pub w_hat: [[u32; N]; K],
    pub w: [[u32; N]; K],
    pub w1p: [[u32; N]; K],
    pub ctilde2: [u8; CTILDE_BYTES],
    pub z_ok: bool,
    pub out: bool,
    /// The record's tr (the verdict requires tr = SHAKE256(pk, 64)).
    pub tr: [u8; 64],
    /// The fixed-length variant's message (V17; empty in the default variant).
    pub msg: [u8; MSG_BYTES],
    /// Keccak permutation inputs: ExpandA (K·L entries, 5 each), SampleInBall (2), the challenge hash, tr's hash.
    pub perms: Vec<[u64; 25]>,
}

/// z as a signed integer from its encoding.
pub fn z_of(enc: u32) -> i64 {
    GAMMA1 as i64 - enc as i64
}

/// Reduce a signed integer mod q into [0, q).
pub fn modq(x: i64) -> u32 {
    x.rem_euclid(Q as i64) as u32
}

/// tr = SHAKE256(pk, 64), FIPS 204's public-key hash (Algorithm 8 line 6), and its permutation inputs.
pub fn tr_of(pk: &[u8; PK_BYTES]) -> ([u8; 64], Vec<[u64; 25]>) {
    let mut h = Shake::shake256();
    h.absorb(pk);
    let tr: [u8; 64] = h.squeeze(64).try_into().expect("64 bytes");
    (tr, h.perms)
}

/// μ = SHAKE256(tr ‖ 0x00 ‖ 0x00 ‖ M, 64) (FIPS 204 Algorithm 3 with an empty context string) and its permutation inputs.
pub fn mu_of(tr: &[u8; 64], msg: &[u8]) -> ([u8; 64], Vec<[u64; 25]>) {
    let mut h = Shake::shake256();
    h.absorb(tr);
    h.absorb(&[0, 0]);
    h.absorb(msg);
    let mu: [u8; 64] = h.squeeze(64).try_into().expect("64 bytes");
    (mu, h.perms)
}

/// `Verify_internal` with external μ, for a record holding tr = SHAKE256(pk, 64). `None` only on a completeness failure
/// of the fixed streams (V3.4, V3.5), never on a malformed input.
pub fn verify(pk: &[u8; PK_BYTES], mu: &[u8; 64], sig: &[u8; SIG_BYTES]) -> Option<Trace> {
    verify_with_tr(pk, mu, &tr_of(pk).0, sig)
}

/// The lane's verdict on a record (V15): `Verify_internal` with external μ, and the record's `tr` equal to
/// SHAKE256(pk, 64) (otherwise out = 0). The trace's permutations end with tr's hash, which the circuit computes.
pub fn verify_with_tr(pk: &[u8; PK_BYTES], mu: &[u8; 64], tr: &[u8; 64], sig: &[u8; SIG_BYTES]) -> Option<Trace> {
    verify_record(pk, mu, tr, &[0; MSG_BYTES], sig)
}

/// The lane's verdict on a whole record: [`verify_with_tr`], and in the fixed-length variant (MSG_BYTES > 0, V17) also
/// μ = SHAKE256(tr ‖ 0x00 ‖ 0x00 ‖ msg, 64), whose permutations follow tr's.
pub fn verify_record(pk: &[u8; PK_BYTES], mu: &[u8; 64], tr: &[u8; 64], msg: &[u8; MSG_BYTES], sig: &[u8; SIG_BYTES]) -> Option<Trace> {
    let rho: [u8; 32] = pk[..32].try_into().ok()?;
    let t1v = unpack(&pk[32..], 10, K * N);
    let t1: [[u32; N]; K] = std::array::from_fn(|i| std::array::from_fn(|m| t1v[i * N + m]));
    let ctilde: [u8; CTILDE_BYTES] = sig[..CTILDE_BYTES].try_into().ok()?;
    let zv = unpack(&sig[CTILDE_BYTES..], Z_BITS, L * N);
    let z_enc: [[u32; N]; L] = std::array::from_fn(|j| std::array::from_fn(|m| zv[j * N + m]));
    let hint = hint_unpack(&sig[CTILDE_BYTES + L * Z_POLY_BYTES..]);

    let mut perms = Vec::new();
    let mut a_hat = [[[0u32; N]; L]; K];
    for (r, row) in a_hat.iter_mut().enumerate() {
        for (s, e) in row.iter_mut().enumerate() {
            let x = rej_ntt_poly(&rho, s as u8, r as u8)?;
            *e = x.coeffs;
            perms.extend(x.perms);
        }
    }
    let ball = sample_in_ball(&ctilde)?;
    perms.extend(ball.perms);
    let c = ball.c;

    let z_hat: [[u32; N]; L] = std::array::from_fn(|j| ntt(&z_enc[j].map(|e| modq(z_of(e)))));
    let c_hat = ntt(&c.map(|x| modq(x as i64)));
    let t1_hat: [[u32; N]; K] = std::array::from_fn(|i| ntt(&t1[i].map(|x| mulq(x, 1 << D))));
    let w_hat: [[u32; N]; K] = std::array::from_fn(|i| {
        std::array::from_fn(|k| {
            let mut acc = 0u64;
            for j in 0..L {
                acc += mulq(a_hat[i][j][k], z_hat[j][k]) as u64;
            }
            ((acc + Q as u64 - mulq(c_hat[k], t1_hat[i][k]) as u64) % Q as u64) as u32
        })
    });
    let w: [[u32; N]; K] = std::array::from_fn(|i| intt(&w_hat[i]));
    let h = hint.unwrap_or([[false; N]; K]);
    let w1p: [[u32; N]; K] = std::array::from_fn(|i| std::array::from_fn(|m| use_hint(h[i][m], w[i][m])));

    let mut hh = Shake::shake256();
    hh.absorb(mu);
    for poly in &w1p {
        hh.absorb(&pack(poly, W1_BITS));
    }
    let ctilde2: [u8; CTILDE_BYTES] = hh.squeeze(CTILDE_BYTES).try_into().ok()?;
    perms.extend(hh.perms);
    let (tr_pk, tr_perms) = tr_of(pk);
    perms.extend(tr_perms);
    let tr_ok = *tr == tr_pk;
    let msg_ok = MSG_BYTES == 0 || {
        let (m, p) = mu_of(tr, msg);
        perms.extend(p);
        m == *mu
    };
    let tr = *tr;
    let msg = *msg;

    let bound = (GAMMA1 - BETA) as i64;
    let z_ok = z_enc.iter().flatten().all(|&e| z_of(e).abs() < bound);
    let out = hint.is_some() && z_ok && ctilde2 == ctilde && tr_ok && msg_ok;
    Some(Trace { rho, t1, ctilde, z_enc, hint, a_hat, c, z_hat, c_hat, t1_hat, w_hat, w, w1p, ctilde2, z_ok, out, tr, msg, perms })
}
