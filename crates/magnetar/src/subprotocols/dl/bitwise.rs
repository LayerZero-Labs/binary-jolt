//! Split-eq bitwise products binding bit coordinates before cycle coordinates.

use super::{layer, Layer, StageOut, G_ROUND};
use crate::zkvm::circuit::Circuit;
use crate::field::eq::{eq_eval, eq_table, subset_sums, ByteTables};
use crate::protocol::*;
use crate::field::simd::{Wide, V};
use crate::zkvm::witness::Planes;
use rayon::prelude::*;

/// Per-cycle 64-bit words of the given single columns (bit k = column k), of two column lists.
/// The x and y words (bit k = column k of the side) of the cycles outside the tail chunks `tail`
/// (the tail's entries are not written).
fn words_of(planes: &Planes, x: &[usize], y: &[usize], tail: &std::ops::Range<usize>) -> (Vec<u64>, Vec<u64>) {
    let t = planes.words * 64;
    let (mut xo, mut yo): (Vec<u64>, Vec<u64>) = (crate::runtime::pool::take(t), crate::runtime::pool::take(t));
    let (mut xi, mut yi) = (x.to_vec(), y.to_vec());
    // One reader for both sides: a chunk is read (or rebuilt) once.
    let rd = planes.reader(&mut [&mut xi, &mut yi]);
    xo.par_chunks_mut(64).zip(yo.par_chunks_mut(64)).enumerate().filter(|(w, _)| !tail.contains(w)).for_each_init(|| rd.buf(), |buf, (w, (xc, yc))| {
        let cw = rd.chunk(w, buf);
        for (idx, out) in [(&xi, xc), (&yi, yc)] {
            let mut m = [0u64; 64];
            for (k, &z) in idx.iter().enumerate() {
                m[k] = cw[z];
            }
            crate::zkvm::witness::transpose64(&mut m);
            out.copy_from_slice(&m);
        }
    });
    (xo, yo)
}

/// The x and y words of cycle 64 w (chunk w's first cycle).
fn words_at(planes: &Planes, x: &[usize], y: &[usize], w: usize) -> [u64; 2] {
    let mut buf = planes.buf();
    let cw = planes.chunk_into(w, &mut buf);
    let word = |cols: &[usize]| cols.iter().enumerate().fold(0u64, |a, (k, &z)| a | (cw[z] & 1) << k);
    [word(x), word(y)]
}

/// Compact the even bits of a 64-bit word into the low 32 bits.
#[inline]
fn even_bits(mut x: u64) -> u64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
}
/// One bit round j of the bitwise layer, per cycle: with g = 2^j bits per position, positions
/// 2q and 2q+1 form the pair of the round variable and
///   q0 = sum_q eq_rest[q] X(2q) Y(2q),   q_inf = sum_q eq_rest[q] (X(2q) + X(2q+1)) (Y(2q) + Y(2q+1)),
/// X(p) = sum_{b<g} e[b] x_{gp+b} (e = eq over the bound bit variables). X(2q) + X(2q+1) is X of
/// the XOR of the two positions, so both parts use the same kernel on (x, y) and (x ^ x >> g, ...).
///
/// Every bit-round kernel reads 16-bit tables (2^16 entries, 1 MiB, L2-resident): half the lookups
/// of byte tables, which wins on the M4 although byte tables stay in L1. The cycle rounds
/// ([`bitwise_cycles`]) read them too, except with the GFNI kernels of `field::bit_sums`.
enum BitRound {
    /// g = 1: q0 = sum eq_rest[q] x_{2q} y_{2q}, one weighted sum of the compacted AND.
    Bits(Vec<Tab16>),
    /// 2g <= 8: each position's (x field, y field) is one 2g-bit index; one lookup per 16 bits of
    /// the interleaved word gives sum eq_rest X Y for their pairs.
    Packed { tabs: Vec<Tab16>, mask: u64, g: u32 },
    /// g = 8: eq_rest[q] X(2q) Y(2q) from one table per q, indexed by the x and y bytes (no
    /// products).
    Bytes { tabs: Vec<Vec<K>> },
    /// g >= 16: X(2q) and eq_rest[q] Y(2q) per 16-bit chunk of a field (x[c], and y[q][c] scaled
    /// by eq_rest[q]), one product per pair.
    Product { x: Vec<Tab16>, y: Vec<Vec<Tab16>>, g: usize },
}

/// A table over 16-bit indices, t[m] = f (a[m & 0xff] + b[m >> 8]) for byte tables a, b: one
/// lookup in a 1 MiB table, or on x86-64 two in the scaled byte tables (8 KiB, L1 resident; the
/// big tables miss Zen 5's 1 MiB L2, the M4's shared L2 holds them).
struct Tab16 {
    #[cfg(not(target_arch = "x86_64"))]
    t: Vec<K>,
    #[cfg(target_arch = "x86_64")]
    ab: Box<[[K; 256]; 2]>,
}

impl Tab16 {
    /// t[m] = a[m & 0xff] + b[m >> 8] for m < 2^16, scaled by f.
    #[cfg(not(target_arch = "x86_64"))]
    fn new(a: &[K], b: &[K], f: K) -> Self {
        Tab16 { t: (0..1usize << 16).into_par_iter().map(|m| f * (a[m & 0xff] + b[m >> 8])).collect() }
    }

    #[cfg(target_arch = "x86_64")]
    fn new(a: &[K], b: &[K], f: K) -> Self {
        Tab16 { ab: Box::new([std::array::from_fn(|m| f * a[m]), std::array::from_fn(|m| f * b[m])]) }
    }

    #[inline(always)]
    fn at(&self, m: usize) -> V {
        #[cfg(not(target_arch = "x86_64"))]
        return V::at(&self.t, m);
        #[cfg(target_arch = "x86_64")]
        V::at(&self.ab[0], m & 0xff).add(V::at(&self.ab[1], m >> 8))
    }
}

/// The 16-bit tables of byte tables: t[c][m] = bytes[2c][m & 0xff] + bytes[2c + 1][m >> 8].
fn tables16(bytes: &ByteTables) -> Vec<Tab16> {
    let z = [zero(); 256];
    (0..bytes.tables.len().div_ceil(2)).map(|c| Tab16::new(&bytes.tables[2 * c], bytes.tables.get(2 * c + 1).unwrap_or(&z), one())).collect()
}

/// sum_c t[c][16-bit chunk c of w].
#[inline]
fn sum16(t: &[Tab16], w: u64) -> K {
    if w == 0 {
        return zero();
    }
    t.iter().enumerate().fold(V::zero(), |a, (c, tc)| a.add(tc.at(((w >> (16 * c)) & 0xffff) as usize))).get()
}

impl BitRound {
    fn new(j: usize, e: &[K], eq_rest: &[K]) -> Self {
        let g = 1usize << j;
        if g == 1 {
            return BitRound::Bits(tables16(&ByteTables::new(eq_rest)));
        }
        if 2 * g <= 8 {
            let fe = subset_sums(e);
            let per = 8 / (2 * g);
            let fm = (1usize << g) - 1;
            let tables = (0..8)
                .map(|k| {
                    let mut t = [zero(); 256];
                    for (byte, o) in t.iter_mut().enumerate() {
                        for s in 0..per {
                            let f = byte >> (2 * g * s);
                            *o += eq_rest[k * per + s] * fe[f & fm] * fe[(f >> g) & fm];
                        }
                    }
                    t
                })
                .collect();
            let mask = match g {
                2 => 0x3333_3333_3333_3333,
                _ => 0x0F0F_0F0F_0F0F_0F0F,
            };
            return BitRound::Packed { tabs: tables16(&ByteTables { tables }), mask, g: g as u32 };
        }
        let tx: Vec<Vec<K>> = (0..g / 8).map(|c| subset_sums(&e[8 * c..8 * c + 8])).collect();
        if g == 8 {
            let t = &tx[0];
            let tabs = (0..4).map(|q| (0..1usize << 16).into_par_iter().map(|m| eq_rest[q] * (t[m & 0xff] * t[m >> 8])).collect()).collect();
            return BitRound::Bytes { tabs };
        }
        let x: Vec<Tab16> = (0..g / 16).map(|c| Tab16::new(&tx[2 * c], &tx[2 * c + 1], one())).collect();
        let y = (0..32 / g).map(|q| (0..g / 16).map(|c| Tab16::new(&tx[2 * c], &tx[2 * c + 1], eq_rest[q])).collect()).collect();
        BitRound::Product { x, y, g }
    }

    /// (q0, q_inf) contributions of one cycle.
    #[inline]
    fn eval(&self, x: u64, y: u64) -> (K, K) {
        match self {
            BitRound::Bits(tabs) => (sum16(tabs, even_bits(x & y)), sum16(tabs, even_bits((x ^ (x >> 1)) & (y ^ (y >> 1))))),
            BitRound::Packed { tabs, mask, g } => {
                let w = |x: u64, y: u64| (x & mask) | ((y & mask) << g);
                (sum16(tabs, w(x, y)), sum16(tabs, w(x ^ (x >> g), y ^ (y >> g))))
            }
            BitRound::Bytes { tabs } => {
                let (xi, yi) = (x ^ (x >> 8), y ^ (y >> 8));
                let (mut s0, mut si) = (zero(), zero());
                for (q, t) in tabs.iter().enumerate() {
                    let at = |a: u64, b: u64| t[((a >> (16 * q)) & 0xff | ((b >> (16 * q)) & 0xff) << 8) as usize];
                    s0 += at(x, y);
                    si += at(xi, yi);
                }
                (s0, si)
            }
            BitRound::Product { x: tx, y: ty, g } => {
                // Lookups summed in vector registers, products added unreduced (one reduction each).
                let (xi, yi) = (x ^ (x >> g), y ^ (y >> g));
                let (mut s0, mut si) = (Wide::zero(), Wide::zero());
                for (q, tq) in ty.iter().enumerate() {
                    let sh = 2 * q * g;
                    let side = |w: u64, t: &[Tab16]| t.iter().enumerate().fold(V::zero(), |a, (c, tc)| a.add(tc.at(((w >> (sh + 16 * c)) & 0xffff) as usize)));
                    s0.madd2(side(x, tx), side(y, tq));
                    si.madd2(side(xi, tx), side(yi, tq));
                }
                (s0.get(), si.get())
            }
        }
    }
}

/// If one operand takes only a few values, group its nonzero products by
/// that word. Store the other operand's 64 weighted bit sums in each group.
/// All six bit rounds can then use the same sums without rereading the trace.
struct WordGroup {
    word: u64,
    bits: [K; 64],
}

impl WordGroup {
    fn message(&self, prefix: &[K], suffix: &[K]) -> [K; 2] {
        let g = prefix.len();
        let (mut c0, mut c2) = (zero(), zero());
        for (q, &high) in suffix.iter().enumerate() {
            let base = 2 * g * q;
            let mut x = [zero(); 2];
            let mut y = [zero(); 2];
            for (j, &w) in prefix.iter().enumerate() {
                for side in 0..2 {
                    let bit = base + side * g + j;
                    x[side] += w * self.bits[bit];
                    if self.word & (1 << bit) != 0 { y[side] += w; }
                }
            }
            c0 += high * x[0] * y[0];
            c2 += high * (x[0] + x[1]) * (y[0] + y[1]);
        }
        [c0, c2]
    }
}

fn word_groups(
    x: &[u64], y: &[u64], r: &[K], tail: Option<[u64; 2]>, cycles: &std::ops::Range<usize>,
) -> Option<Vec<WordGroup>> {
    const MAX_WORDS: usize = 4;
    let pair = |i: usize| if cycles.contains(&i) { tail.expect("tail words") } else { [x[i], y[i]] };
    // The sample selects candidates only. Every contributing cycle must match
    // one of them before the groups can replace the full pass.
    let mut sample = [Vec::new(), Vec::new()];
    for i in (0..x.len()).step_by((x.len() / 64).max(16)).flat_map(|base| base..(base + 16).min(x.len())) {
        let words = pair(i);
        if !words.contains(&0) {
            for (values, word) in sample.iter_mut().zip(words) {
                if values.len() <= MAX_WORDS && !values.contains(&word) { values.push(word); }
            }
        }
        // Either operand can index the groups because multiplication commutes.
        if sample.iter().all(|s| s.len() > MAX_WORDS) { return None; }
    }
    let side = usize::from(sample[1].len() <= sample[0].len());
    let keys = &sample[side];
    let split = r.len().min(10);
    let low = eq_table(&r[..split]);
    let high = eq_table(&r[split..]);
    let empty = || vec![[zero(); 64]; keys.len()];
    let add = |dst: &mut [[K; 64]], words: [u64; 2], w: K| {
        if words.contains(&0) { return Some(()); }
        let bits = &mut dst[keys.iter().position(|&key| key == words[side])?];
        let mut set = words[1 - side];
        while set != 0 {
            bits[set.trailing_zeros() as usize] += w;
            set &= set - 1;
        }
        Some(())
    };
    let hole = crate::subprotocols::sumcheck::tail::hole_blocks(high.len(), low.len(), cycles);
    let mut sums = high.par_iter().enumerate().filter(|(b, _)| !hole.contains(b))
        .try_fold(empty, |mut sums, (b, &h)| {
            let mut partial = empty();
            for (i, &l) in low.iter().enumerate() { add(&mut partial, pair(b * low.len() + i), l)?; }
            for (dst, src) in sums.iter_mut().zip(partial) {
                for (a, v) in dst.iter_mut().zip(src) { *a += h * v; }
            }
            Some(sums)
        })
        .try_reduce(empty, |mut a, b| {
            for (a, b) in a.iter_mut().zip(b) {
                for (a, b) in a.iter_mut().zip(b) { *a += b; }
            }
            Some(a)
        })?;
    if !hole.is_empty() {
        add(&mut sums, tail.expect("tail words"), crate::subprotocols::sumcheck::tail::hole_mass(&high, hole))?;
    }
    Some(keys.iter().copied().zip(sums).map(|(word, bits)| WordGroup { word, bits }).collect())
}

pub fn prove_bitwise<P: ProverTr>(tr: &mut P, c: &Circuit, planes: &Planes, seg: Segment, claim: &Claim) -> Result<StageOut> {
    let _sp = crate::runtime::measure::span("dl.bitwise");
    let b = bitwise_prefix(tr, c, planes, seg, claim)?;
    let (rr, vals) = bitwise_cycles(tr, &b)?;
    tr.send(&vals);
    Ok(b.out(&rr, vals))
}

/// The bitwise layer after its lw bit rounds: the words, the running claim and eq prefix, and the bound bit
/// challenges; its n cycle rounds ([`bitwise_cycles`]) are the rest of the sumcheck.
struct BitwiseRun {
    x_seg: Segment,
    y_seg: Segment,
    r: Vec<K>,
    xw: Vec<u64>,
    yw: Vec<u64>,
    tail: Option<[u64; 2]>,
    cycles: std::ops::Range<usize>,
    g: crate::subprotocols::sumcheck::GruenClaim,
    pre: Vec<K>,
}

impl BitwiseRun {
    /// The claims on x and y at (bit challenges ‖ cycle point `rr`) with the values `vals`.
    fn out(self, rr: &[K], vals: [K; 2]) -> StageOut {
        let mut p1 = self.pre.clone();
        p1.extend_from_slice(rr);
        crate::runtime::pool::give(self.xw);
        crate::runtime::pool::give(self.yw);
        StageOut { claims: vec![Claim { poly: Poly::Virtual(self.x_seg), point: p1.clone(), value: vals[0] }, Claim { poly: Poly::Virtual(self.y_seg), point: p1, value: vals[1] }] }
    }
}

/// The bit rounds of the bitwise layer (lw rounds, degree 3): the sumcheck of [`prove_bitwise`] up to its cycle rounds.
fn bitwise_prefix<P: ProverTr + ?Sized>(tr: &mut P, c: &Circuit, planes: &Planes, seg: Segment, claim: &Claim) -> Result<BitwiseRun> {
    let Layer::Bitwise(bw) = layer(c, seg) else { panic!("not bitwise") };
    let lw = bw.lw;
    assert_eq!(lw, 6, "bitwise layer over 64-bit words");
    if claim.poly != Poly::Virtual(seg) || claim.point.len() < lw {
        return Err(Error::Reject("bitwise claim shape"));
    }
    let (rho, r) = claim.point.split_at(lw);
    let n = r.len();
    // Padding-aware: the words of the cycles outside the planes' constant tail are built, the tail's
    // cycles read its one word pair (`word`), and every pass weighs the tail by its eq mass.
    let chunks = planes.tail_chunks();
    let (xw, yw) = words_of(planes, &bw.x, &bw.y, &chunks);
    let tail = (!chunks.is_empty()).then(|| words_at(planes, &bw.x, &bw.y, chunks.start));
    let cycles = 64 * chunks.start..64 * chunks.end;
    let word = |v: &[u64], side: usize, u: usize| if cycles.contains(&u) { tail.map_or(0, |t| t[side]) } else { v[u] };
    let mut g = crate::subprotocols::sumcheck::GruenClaim { claim: claim.value, pi: one() };
    let mut pre: Vec<K> = Vec::new();
    let spb = crate::runtime::measure::span("dl.bitwise.bits");
    let groups = word_groups(&xw, &yw, r, tail, &cycles);
    for j in 0..lw {
        let (prefix, suffix) = (eq_table(&pre), eq_table(&rho[j + 1..]));
        if let Some(groups) = &groups {
            let [q0, qi] = groups.iter().map(|g| g.message(&prefix, &suffix))
                .fold([zero(); 2], |[a, b], [c, d]| [a + c, b + d]);
            pre.push(g.round(tr, rho[j], q0, &[qi], G_ROUND)?);
            continue;
        }
        let round = BitRound::new(j, &prefix, &suffix);
        let tv = tail.map_or(Vec::new(), |t| {
            let (a, b) = round.eval(t[0], t[1]);
            vec![a, b]
        });
        let pt = tail.map(|_| crate::subprotocols::sumcheck::PassTail { pairs: cycles.clone(), vals: &tv });
        let (q, _) = crate::subprotocols::sumcheck::eq_pass_tail(&[r], 2, 1 << n, &mut [], 0, pt, |u0, _, out| {
            for (k, o) in out.chunks_exact_mut(2).enumerate() {
                let (a, b) = round.eval(word(&xw, 0, u0 + k), word(&yw, 1, u0 + k));
                o[0] = a;
                o[1] = b;
            }
        });
        pre.push(g.round(tr, rho[j], q[0], &[q[1]], G_ROUND)?);
    }
    drop(spb);
    Ok(BitwiseRun { x_seg: bw.x_seg, y_seg: bw.y_seg, r: r.to_vec(), xw, yw, tail, cycles, g, pre })
}

/// The n cycle rounds of the bitwise layer on `tr` (degree 3), from [`bitwise_prefix`]; returns the cycle point and
/// the values of x and y there (not sent).
fn bitwise_cycles<P: ProverTr + ?Sized>(tr: &mut P, b: &BitwiseRun) -> Result<(Vec<K>, [K; 2])> {
    let (r, xw, yw, tail, cycles, g, pre) = (&b.r[..], &b.xw, &b.yw, b.tail, b.cycles.clone(), b.g, &b.pre);
    let n = r.len();
    let word = |v: &[u64], side: usize, u: usize| if cycles.contains(&u) { tail.map_or(0, |t| t[side]) } else { v[u] };
    let _spc = crate::runtime::measure::span("dl.bitwise.cyc");
    // Cycle rounds on x(rho'', u) y(rho'', u), with x(rho'', u) a weighted sum of the word's bits:
    // round 0 streamed from the words, then tables produced already bound to its challenge. The
    // sums come from the 16-bit tables one word at a time, or, with the GFNI kernels of
    // `field::bit_sums` (under the same cfg), from `BitSums` eight words per pass (four cycle
    // pairs, or four positions of two sides).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
    let bs = crate::field::bit_sums::BitSums::new(&eq_table(pre));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
    let tv = tail.map_or(Vec::new(), |t| {
        let s = bs.sums_at(0, &[t[0], t[1], 0, 0, 0, 0, 0, 0]);
        vec![s[0] * s[1], zero()]
    });
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni")))]
    let bt = tables16(&ByteTables::new(&eq_table(pre)));
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni")))]
    let tv = tail.map_or(Vec::new(), |t| vec![sum16(&bt, t[0]) * sum16(&bt, t[1]), zero()]);
    let pt = tail.map(|_| crate::subprotocols::sumcheck::PassTail { pairs: cycles.start / 2..cycles.end / 2, vals: &tv });
    let (q, _) = crate::subprotocols::sumcheck::eq_pass_tail(&[&r[1..]], 2, 1 << (n - 1), &mut [], 0, pt, |j0, _, out| {
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni")))]
        for (k, o) in out.chunks_exact_mut(2).enumerate() {
            let u = 2 * (j0 + k);
            let (x0, y0, x1, y1) = (word(xw, 0, u), word(yw, 1, u), word(xw, 0, u + 1), word(yw, 1, u + 1));
            let (xs, ys) = (sum16(&bt, x0), sum16(&bt, y0));
            let (xd, yd) = (sum16(&bt, x0 ^ x1), sum16(&bt, y0 ^ y1));
            o[0] = xs * ys;
            o[1] = xd * yd;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
        for (c, out) in out.chunks_mut(8).enumerate() {
            let (mut s, mut d) = ([0u64; 8], [0u64; 8]);
            for k in 0..out.len() / 2 {
                let u = 2 * (j0 + 4 * c + k);
                let (x0, y0, x1, y1) = (word(xw, 0, u), word(yw, 1, u), word(xw, 0, u + 1), word(yw, 1, u + 1));
                (s[2 * k], s[2 * k + 1], d[2 * k], d[2 * k + 1]) = (x0, y0, x0 ^ x1, y0 ^ y1);
            }
            let (s, d) = (bs.sums_at(0, &s), bs.sums_at(0, &d));
            for (k, o) in out.chunks_exact_mut(2).enumerate() {
                o[0] = s[2 * k] * s[2 * k + 1];
                o[1] = d[2 * k] * d[2 * k + 1];
            }
        }
    });
    let mut inst = crate::subprotocols::sumcheck::ProductInst { tau: r.to_vec(), coef: one(), claim: g.claim, pi: g.pi, prods: vec![(0, 1)], lin: vec![] };
    let r0 = crate::subprotocols::sumcheck::gruen_round(tr, std::slice::from_mut(&mut inst), 0, &q, G_ROUND)?;
    let rows = |p0: usize, rows: &mut [u128]| {
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni")))]
        for (k, row) in rows.chunks_exact_mut(2).enumerate() {
            let u = 2 * (p0 + k);
            for (side, (o, w)) in row.iter_mut().zip([xw, yw]).enumerate() {
                let (w0, w1) = (word(w, side, u), word(w, side, u + 1));
                *o = (sum16(&bt, w0) + r0 * sum16(&bt, w0 ^ w1)).to_raw();
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
        for (c, rows) in rows.chunks_mut(8).enumerate() {
            let (mut s, mut d) = ([0u64; 8], [0u64; 8]);
            for k in 0..rows.len() / 2 {
                let u = 2 * (p0 + 4 * c + k);
                for (side, w) in [xw, yw].into_iter().enumerate() {
                    let (w0, w1) = (word(w, side, u), word(w, side, u + 1));
                    (s[2 * k + side], d[2 * k + side]) = (w0, w0 ^ w1);
                }
            }
            let (s, d) = (bs.sums_at(0, &s), bs.sums_at(0, &d));
            let m = rows.len() & !1;
            for (i, o) in rows[..m].iter_mut().enumerate() {
                *o = (s[i] + r0 * d[i]).to_raw();
            }
        }
    };
    let mut rr = vec![r0];
    // Positions are cycle pairs bound at r0 (32 per tail chunk); `produce_bound` gives `produce` +
    // `prove_rounds`' bytes (n - 1 >= 2) without the tail's positions.
    let mut batch = if n >= 3 {
        let (b, r1) = crate::subprotocols::sumcheck::ProductBatch::produce_bound(2, n - 1, vec![inst], 1, (Vec::new(), Vec::new()), rows, tr, G_ROUND, cycles.start / 2..cycles.end / 2, 1)?;
        rr.extend(r1);
        b
    } else {
        crate::subprotocols::sumcheck::ProductBatch::produce(2, n - 1, vec![inst], 1, (Vec::new(), Vec::new()), rows, 0..0)
    };
    rr.extend(batch.prove_rounds(tr, G_ROUND)?);
    let f = batch.finals();
    Ok((rr, [f[0], f[1]]))
}

pub fn verify_bitwise<V: VerifierTr>(tr: &mut V, c: &Circuit, seg: Segment, claim: &Claim) -> Result<StageOut> {
    let Layer::Bitwise(bw) = layer(c, seg) else { panic!("not bitwise") };
    let lw = bw.lw;
    if claim.poly != Poly::Virtual(seg) || claim.point.len() < lw {
        return Err(Error::Reject("bitwise claim shape"));
    }
    let n = claim.point.len() - lw;
    let (pt, fin) = verify_rounds(tr, claim.value, lw + n, 3, G_ROUND)?;
    let v = tr.recv(2)?;
    if fin != eq_eval(&claim.point, &pt) * v[0] * v[1] {
        return Err(Error::Reject("bitwise layer final check"));
    }
    Ok(StageOut {
        claims: vec![Claim { poly: Poly::Virtual(bw.x_seg), point: pt.clone(), value: v[0] }, Claim { poly: Poly::Virtual(bw.y_seg), point: pt, value: v[1] }],
    })
}

#[cfg(test)]
mod sparse_tests {
    use super::*;

    #[test]
    fn grouped_bit_products_match_every_dense_round() {
        let mut rng = TestRng(1428);
        let n = 12;
        let x: Vec<_> = (0..1 << n).map(|_| rng.next_u64()).collect();
        let y: Vec<_> = (0..1 << n).map(|i| [0, 7, 1 << 63, 0x5c][i % 4]).collect();
        let cycles = 1234..1 << n;
        // Entries inside the tail are deliberately unrelated to the tail row.
        let tail = [u64::MAX, 7];
        let (p, rho, pt) = (rng.ks(n), rng.ks(6), rng.ks(6));
        let weights = eq_table(&p);
        for (x, y, tail) in [(&x, &y, tail), (&y, &x, [tail[1], tail[0]])] {
            let groups = word_groups(x, y, &p, Some(tail), &cycles).unwrap();
            for j in 0..6 {
                let (lo, hi) = (eq_table(&pt[..j]), eq_table(&rho[j + 1..]));
                let round = BitRound::new(j, &lo, &hi);
                let expected = weights.iter().enumerate().fold([zero(); 2], |[a, b], (i, &w)| {
                    let [x, y] = if cycles.contains(&i) { tail } else { [x[i], y[i]] };
                    let (c, d) = round.eval(x, y);
                    [a + w * c, b + w * d]
                });
                let actual = groups.iter().map(|g| g.message(&lo, &hi)).fold([zero(); 2], |[a, b], [c, d]| [a + c, b + d]);
                assert_eq!(actual, expected);
            }
        }
        // A value absent from the sample invalidates the shortcut.
        let mut y = y;
        y[17] = 983;
        assert!(word_groups(&x, &y, &p, None, &(0..0)).is_none());
    }
}
