//! Next's sum-check rounds Σ_x K~(r_u, x) d(x), d = Σ_c w_c z_c, without T-entry tables (prover only; the
//! messages are the dense rounds').
//!
//! - Rounds 0..3 come from one walk over the planes. With x = 8m + i and E = eq(r_u, ·) = E3(i) F3(m),
//!   K(8m + i) = E3(i − 1) F3(m) for i ≥ 1, K(8m) = E3(7) F3(m − 1) (m ≥ 1) and the wrap E(T − 1) at x = T − 1, so
//!   every message of the first three rounds is a combination of the 16 sums R[i] = Σ_m F3(m) d(8m + i) and
//!   R′[i] = Σ_{m≥1} F3(m − 1) d(8m + i) ([`group_message`]).
//! - Round 3 on: d and K bound at the first three challenges, stored up to Next's constant tail, then the tail-aware
//!   product rounds with K's closed form ([`SuccTail`]).
//!
//! The halted tail: the chunks from which Next's columns repeat the last chunk's words, each 0 or all ones
//! ([`next_tail`]); its cycles all have the last cycle's d and are not read.

use crate::field::eq::{eq_at, eq_suffix_mass, eq_table, eq_table_par, Acc, ByteTables};
use crate::protocol::{eq1, one, prove_round, zero, ProverTr, K};
use crate::subprotocols::sumcheck::product::{
    product_rounds_tail, tail_stored, ProductTail, TailEntries,
};
use crate::subprotocols::sumcheck::tail::{hole_blocks, hole_mass, outside, run_start};
use crate::zkvm::witness::{dense_passes, Planes, Reader};
use jolt_algebra::Accumulator;
use rayon::prelude::*;

/// The low variables of F3's split eq (blocks of 2^lv groups of 8 cycles): blocks of up to 2^9 groups (tables of
/// 2 × 64 × 4 KiB), and at least 256 blocks when T/8 allows it (blocks of at least 8 groups).
pub(super) fn lo_vars(n: usize) -> usize {
    n.saturating_sub(11).clamp(3, 9).min(n - 3)
}

/// The 8×8 bit transpose of a word read as 8 bytes: bit 8i + q of the result is bit 8q + i of `x`. For a column word
/// (cycle 8q + i at bit 8q + i), byte i of the result holds residue i of the word's 8 groups of 8 cycles.
#[inline]
pub(super) fn transpose8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^= t ^ (t << 28);
    x
}

/// K~(r_u, ·) bound at its first cycle variables (README 5.2's succ, with succ(T − 1) = T − 1): with E = eq(r, ·)
/// over the unbound variables r, entry y is a E(y) + b E(y − 1) [y ≥ 1] + c E(y) [y = top]. Binding the low variable
/// at ρ (r_0 the next r): a′ = a eq(r_0, ρ) + b ρ (1 + r_0), b′ = b (1 + ρ) r_0, c′ = c ρ r_0 (`succ_mle`'s prefix).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SuccTail {
    r: Vec<K>,
    a: K,
    b: K,
    c: K,
}

impl SuccTail {
    /// K~(r_u, ·) itself.
    pub(super) fn new(r_u: &[K]) -> Self {
        SuccTail {
            r: r_u.to_vec(),
            a: zero(),
            b: one(),
            c: one(),
        }
    }
}

impl TailEntries for SuccTail {
    fn at(&self, p: usize) -> K {
        let top = (1usize << self.r.len()) - 1;
        let mut v = self.a * eq_at(&self.r, p);
        if p >= 1 {
            v += self.b * eq_at(&self.r, p - 1);
        }
        if p == top {
            v += self.c * eq_at(&self.r, top);
        }
        v
    }

    /// Σ_{q ≥ from} K(2q) = a (1 + r_0) Σ_{q≥from} F(q) + b r_0 Σ_{q≥max(from,1)} F(q − 1), F = eq(r_>0, ·).
    fn even_sum(&self, from: usize) -> K {
        let (&r0, rest) = self.r.split_first().expect("a bound variable");
        if from >= 1usize << rest.len() {
            return zero();
        }
        // Σ_{q'=max(from,1)−1}^{M−2} F(q') = mass(max(from,1) − 1) − F(M − 1), F(M − 1) = Π r_>0.
        let last = rest.iter().fold(one(), |a, &x| a * x);
        self.a * (one() + r0) * eq_suffix_mass(rest, from)
            + self.b * r0 * (eq_suffix_mass(rest, from.max(1) - 1) + last)
    }

    fn bind(&mut self, rho: K) {
        let r0 = self.r.remove(0);
        self.a = self.a * eq1(r0, rho) + self.b * rho * (one() + r0);
        self.b *= (one() + rho) * r0;
        self.c *= rho * r0;
    }
}

/// Round k's (c0, c2) for k = len(ρ) < 3 from P[i][i′] = Σ_m K(8m + i) d(8m + i′): a level-k pair (2m′, 2m′ + 1),
/// m′ = 2^(2−k) m + j, is cycles 8m + j 2^(k+1) + [0, 2^(k+1)), its even half the first 2^k, each weighted by eq(ρ, ·).
pub(super) fn group_message(p: &[[K; 8]; 8], rho: &[K]) -> (K, K) {
    let e = eq_table(rho);
    let h = e.len();
    assert!(h <= 4, "rounds 0..3 only");
    let (mut c0, mut c2) = (zero(), zero());
    for j in (0..8).step_by(2 * h) {
        for (b, &eb) in e.iter().enumerate() {
            for (b2, &eb2) in e.iter().enumerate() {
                let (x, y) = (j + b, j + b2);
                let w = eb * eb2;
                c0 += w * p[x][y];
                c2 += w * (p[x][y] + p[x][y + h] + p[x + h][y] + p[x + h][y + h]);
            }
        }
    }
    (c0, c2)
}

/// Next's halted tail: the first chunk w_t from which every Next column word repeats the last chunk's, each 0 or all
/// ones (`words` when there is none, or with the dense passes), and the last chunk's words.
fn next_tail(rd: &Reader, idx: &[usize], words: usize) -> (usize, Vec<u64>) {
    let last: Vec<u64> = {
        let mut buf = rd.buf();
        let cw = rd.chunk(words - 1, &mut buf);
        idx.iter().map(|&y| cw[y]).collect()
    };
    if dense_passes() || last.iter().any(|&x| x != 0 && x != u64::MAX) {
        return (words, last);
    }
    let start = run_start(words, |w| {
        let mut buf = rd.buf();
        let cw = rd.chunk(w, &mut buf);
        idx.iter().zip(&last).all(|(&y, &l)| cw[y] == l)
    });
    (start, last)
}

/// d at the 8 cycles 8q .. 8q + 8 of a chunk: Σ_c w_c bit.
fn d_group(cw: &[u64], idx: &[usize], w: &[K], q: usize) -> [K; 8] {
    let mut out = [zero(); 8];
    for (&y, &wc) in idx.iter().zip(w) {
        let byte = (cw[y] >> (8 * q)) & 0xff;
        for (i, o) in out.iter_mut().enumerate() {
            if (byte >> i) & 1 == 1 {
                *o += wc;
            }
        }
    }
    out
}

/// The split of F3 = eq(r_≥3, ·) over the T/8 groups: blocks of 2^lv groups (lv low variables).
struct Split {
    lv: usize,
    lo: Vec<K>,
    hi: Vec<K>,
}

impl Split {
    fn new(r3: &[K], lv: usize) -> Self {
        Split {
            lv,
            lo: eq_table(&r3[..lv]),
            hi: eq_table_par(&r3[lv..]),
        }
    }

    fn block(&self) -> usize {
        1 << self.lv
    }

    /// Chunks (64 cycles = 8 groups) per block.
    fn block_words(&self) -> usize {
        self.block() / 8
    }
}

/// Pass 1: R[i] = Σ_m F3(m) d(8m + i) and R′[i] = Σ_{m≥1} F3(m − 1) d(8m + i), reading the blocks of chunks not
/// wholly in the tail (from chunk `w_t` on, d = `d_tail`).
fn residue_sums(
    rd: &Reader,
    idx: &[usize],
    w: &[K],
    sp: &Split,
    w_t: usize,
    words: usize,
    d_tail: K,
) -> ([K; 8], [K; 8]) {
    let (l, bw) = (sp.block(), sp.block_words());
    let blocks = words / bw;
    let shifted: Vec<K> = (0..l)
        .map(|j| if j == 0 { zero() } else { sp.lo[j - 1] })
        .collect();
    // One 32-byte row per mask: [F3lo subset sum, shifted subset sum] (the shift runs across the whole block).
    let (tr, ts) = (ByteTables::new(&sp.lo), ByteTables::new(&shifted));
    let rows: Vec<[[K; 2]; 256]> = tr
        .tables
        .iter()
        .zip(&ts.tables)
        .map(|(a, b)| std::array::from_fn(|m| [a[m], b[m]]))
        .collect();
    let hole = hole_blocks(blocks, bw, &(w_t..words));
    let cols = idx.len();
    let bnd = sp.lo[l - 1];
    let fresh = || ([Acc::default(); 8], [Acc::default(); 8]);
    let active: Vec<usize> = outside(blocks, &hole).collect();
    let (r, s) = active
        .into_par_iter()
        .with_min_len(1)
        .fold(
            || {
                (
                    fresh(),
                    vec![[zero(); 8]; cols],
                    vec![[zero(); 8]; cols],
                    rd.buf(),
                )
            },
            |((mut r, mut s), mut ar, mut as_, mut buf), h| {
                ar.iter_mut().for_each(|a| *a = [zero(); 8]);
                as_.iter_mut().for_each(|a| *a = [zero(); 8]);
                for (p, row) in rows.iter().enumerate() {
                    let cw = rd.chunk(h * bw + p, &mut buf);
                    if p == 0 && h >= 1 {
                        // The block's first group: Σ_{m≥1} F3(m − 1) d(8m + i) at m = h·L reads F3(hL − 1).
                        let first = d_group(cw, idx, w, 0);
                        let c = sp.hi[h - 1] * bnd;
                        for (x, &v) in s.iter_mut().zip(&first) {
                            x.fmadd(c, v);
                        }
                    }
                    for ((&y, a_r), a_s) in idx.iter().zip(ar.iter_mut()).zip(as_.iter_mut()) {
                        let word = cw[y];
                        if word == 0 {
                            continue;
                        }
                        let t = transpose8(word);
                        for i in 0..8 {
                            let [x, z] = row[((t >> (8 * i)) & 0xff) as usize];
                            a_r[i] += x;
                            a_s[i] += z;
                        }
                    }
                }
                let hh = sp.hi[h];
                for i in 0..8 {
                    let (mut u, mut v) = (Acc::default(), Acc::default());
                    for ((&wc, a_r), a_s) in w.iter().zip(&ar).zip(&as_) {
                        u.fmadd(wc, a_r[i]);
                        v.fmadd(wc, a_s[i]);
                    }
                    r[i].fmadd(hh, u.reduce());
                    s[i].fmadd(hh, v.reduce());
                }
                ((r, s), ar, as_, buf)
            },
        )
        .map(|(acc, ..)| acc)
        .reduce(fresh, |(mut r, mut s), (r2, s2)| {
            for (x, y) in r.iter_mut().zip(r2) {
                x.merge(y);
            }
            for (x, y) in s.iter_mut().zip(s2) {
                x.merge(y);
            }
            (r, s)
        });
    let (mut r, mut s) = (r.map(|a| a.reduce()), s.map(|a| a.reduce()));
    if !hole.is_empty() {
        // Unread blocks hold d_tail at every cycle; Σ F3lo = 1, and the shifted weights of a block sum to 1 + F3lo(L − 1)
        // with F3lo(L − 1) F3hi(h − 1) from its first group.
        let mass = hole_mass(&sp.hi, hole.clone());
        let before = hole_mass(&sp.hi, hole.start.max(1) - 1..hole.end - 1);
        let (dr, ds) = (
            d_tail * mass,
            d_tail * ((one() + bnd) * mass + bnd * before),
        );
        for (x, y) in r.iter_mut().zip(s.iter_mut()) {
            *x += dr;
            *y += ds;
        }
    }
    (r, s)
}

/// Pass 2: d and K bound at ρ_0, ρ_1, ρ_2 for the first `stored` entries (of T/8), and round 3's (c0, c2) over their
/// pairs.
#[allow(clippy::too_many_arguments)]
fn bound_tables(
    rd: &Reader,
    idx: &[usize],
    w: &[K],
    sp: &Split,
    rho: &[K],
    succ: &SuccTail,
    stored: usize,
    len: usize,
) -> (Vec<K>, Vec<K>, (K, K)) {
    let e3 = eq_table(rho);
    let sums = ByteTables::new(&e3).tables[0];
    // d_3(y) = Σ_c Tab_c[byte y mod 8 of the column's chunk y / 8], Tab_c[b] = w_c Σ_{i∈b} eq(ρ, i).
    let tabs: Vec<[K; 256]> = w.iter().map(|&wc| sums.map(|x| wc * x)).collect();
    let (l, bw) = (sp.block(), sp.block_words());
    let (a, b, c) = (succ.a, succ.b, succ.c);
    // K_3(hL + j) = F3hi(h) (a F3lo(j) + b F3lo(j − 1)) for j ≥ 1; at j = 0 the b part reads F3hi(h − 1) F3lo(L − 1).
    let klo: Vec<K> = (0..l)
        .map(|j| a * sp.lo[j] + if j >= 1 { b * sp.lo[j - 1] } else { zero() })
        .collect();
    let wrap = c * sp.lo[l - 1] * sp.hi[sp.hi.len() - 1];
    let (mut kt, mut dt): (Vec<K>, Vec<K>) = (
        crate::runtime::pool::storage(stored),
        crate::runtime::pool::storage(stored),
    );
    let cols = idx.len();
    let (c0, c2) = kt.spare_capacity_mut()[..stored]
        .par_chunks_mut(l)
        .zip(dt.spare_capacity_mut()[..stored].par_chunks_mut(l))
        .enumerate()
        .fold(
            || {
                (
                    (Acc::default(), Acc::default()),
                    Vec::with_capacity(cols),
                    rd.buf(),
                )
            },
            |(mut acc, mut live, mut buf), (h, (ok, od))| {
                let hh = sp.hi[h];
                // Whole chunks: `stored` and L are multiples of 8.
                for (p, (ok, od)) in ok.chunks_mut(8).zip(od.chunks_mut(8)).enumerate() {
                    let cw = rd.chunk(h * bw + p, &mut buf);
                    live.clear();
                    live.extend(
                        idx.iter()
                            .enumerate()
                            .filter(|&(_, &y)| cw[y] != 0)
                            .map(|(c, &y)| (cw[y], c)),
                    );
                    let (mut kv, mut dv) = ([zero(); 8], [zero(); 8]);
                    for q in 0..8 {
                        let j = 8 * p + q;
                        dv[q] = live.iter().fold(zero(), |s, &(word, c)| {
                            s + tabs[c][((word >> (8 * q)) & 0xff) as usize]
                        });
                        kv[q] = hh * klo[j];
                        if j == 0 && h >= 1 {
                            kv[q] += b * sp.lo[l - 1] * sp.hi[h - 1];
                        }
                        if h * l + j == len - 1 {
                            kv[q] += wrap;
                        }
                        od[q].write(dv[q]);
                        ok[q].write(kv[q]);
                    }
                    for t in (0..8).step_by(2) {
                        acc.0.fmadd(kv[t], dv[t]);
                        acc.1.fmadd(kv[t] + kv[t + 1], dv[t] + dv[t + 1]);
                    }
                }
                (acc, live, buf)
            },
        )
        .map(|(acc, ..)| acc)
        .reduce(
            || (Acc::default(), Acc::default()),
            |(mut a0, mut a2), (b0, b2)| {
                a0.merge(b0);
                a2.merge(b2);
                (a0, a2)
            },
        );
    // SAFETY: the chunks cover the first `stored` slots and every one was written.
    unsafe {
        kt.set_len(stored);
        dt.set_len(stored);
    }
    (kt, dt, (c0.reduce(), c2.reduce()))
}

/// The n rounds of Σ_x K~(r_u, x) d(x) = claim (degree 2, low variable first, as `sumcheck::dense_product_rounds`
/// sends them), d = Σ_c w_c z_c over the columns `cols` of `planes`. Returns the challenges. `lv`: the split eq
/// tables' low variables, 3 ..= n − 3 ([`lo_vars`]; tests vary it).
#[allow(clippy::too_many_arguments)]
pub(super) fn rounds<P: ProverTr + ?Sized>(
    tr: &mut P,
    planes: &Planes,
    n: usize,
    cols: &[usize],
    w: &[K],
    r_u: &[K],
    mut claim: K,
    grind: u32,
    lv: usize,
) -> Vec<K> {
    let words = planes.words;
    assert!(
        n >= 6
            && words << 6 == 1usize << n
            && r_u.len() == n
            && cols.len() == w.len()
            && (3..=n - 3).contains(&lv)
    );
    let mut idx = cols.to_vec();
    let rd = planes.reader(&mut [&mut idx]);
    let (w_t, last) = next_tail(&rd, &idx, words);
    // Without a tail every entry is stored and the closed forms add zero.
    let d_tail = if w_t == words {
        zero()
    } else {
        last.iter()
            .zip(w)
            .fold(zero(), |a, (&x, &wc)| if x != 0 { a + wc } else { a })
    };
    crate::runtime::measure::note(|| format!("next: tail from chunk {w_t} of {words}"));

    let sp = Split::new(&r_u[3..], lv);
    let _sp = crate::runtime::measure::span("next.residues");
    let (rr, rs) = residue_sums(&rd, &idx, w, &sp, w_t, words, d_tail);
    drop(_sp);
    // P[i][i′] = Σ_m K(8m + i) d(8m + i′).
    let e3 = eq_table(&r_u[..3]);
    let all = r_u.iter().fold(one(), |a, &x| a * x);
    let dlast = {
        let mut buf = rd.buf();
        d_group(rd.chunk(words - 1, &mut buf), &idx, w, 7)
    };
    let mut p = [[zero(); 8]; 8];
    for (i, row) in p.iter_mut().enumerate() {
        for (i2, v) in row.iter_mut().enumerate() {
            *v = if i == 0 {
                e3[7] * rs[i2]
            } else {
                e3[i - 1] * rr[i2]
            };
            if i == 7 {
                *v += all * dlast[i2];
            }
        }
    }
    let mut point = Vec::with_capacity(n);
    for _ in 0..3 {
        let (c0, c2) = group_message(&p, &point);
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
    }

    let _sp = crate::runtime::measure::span("next.tables");
    let mut succ = SuccTail::new(r_u);
    for &r in &point {
        succ.bind(r);
    }
    let len = 1usize << (n - 3);
    let stored = if w_t == words {
        len
    } else {
        tail_stored(8 * w_t, len)
    };
    let (kt, dt, (mut c0, c2)) = bound_tables(&rd, &idx, w, &sp, &point, &succ, stored, len);
    if stored < len {
        c0 += d_tail * succ.even_sum(stored / 2);
    }
    drop(_sp);
    let _sp = crate::runtime::measure::span("next.rounds");
    let tail = ProductTail {
        constant: d_tail,
        other: succ,
        constant_is_a: false,
    };
    product_rounds_tail(tr, kt, dt, (c0, c2), claim, grind, &mut point, tail, len);
    point
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;

    #[test]
    fn transpose8_moves_residues_to_bytes() {
        let mut rng = TestRng(7);
        for _ in 0..200 {
            let x = rng.next_u64();
            let t = transpose8(x);
            for q in 0..8 {
                for i in 0..8 {
                    assert_eq!((t >> (8 * i + q)) & 1, (x >> (8 * q + i)) & 1);
                }
            }
        }
    }

    /// The table K~(r, ·) bound at ρ_<k, by folding.
    fn bound_k(r: &[K], rho: &[K]) -> Vec<K> {
        let e = eq_table(r);
        let t = e.len();
        let mut k = vec![zero(); t];
        k[1..].copy_from_slice(&e[..t - 1]);
        k[t - 1] += e[t - 1];
        for &x in rho {
            k = (0..k.len() / 2)
                .map(|j| k[2 * j] + x * (k[2 * j] + k[2 * j + 1]))
                .collect();
        }
        k
    }

    #[test]
    fn succ_tail_matches_the_bound_successor_table() {
        let mut rng = TestRng(11);
        for n in 1..=7 {
            let r = rng.ks(n);
            let rho = rng.ks(n);
            let mut s = SuccTail::new(&r);
            for k in 0..n {
                let tab = bound_k(&r, &rho[..k]);
                for (p, &v) in tab.iter().enumerate() {
                    assert_eq!(s.at(p), v, "n {n} k {k} p {p}");
                }
                let pairs = tab.len() / 2;
                for from in 0..=pairs + 1 {
                    let want = (from.min(pairs)..pairs).fold(zero(), |a, q| a + tab[2 * q]);
                    assert_eq!(s.even_sum(from), want, "n {n} k {k} from {from}");
                }
                s.bind(rho[k]);
            }
        }
    }

    #[test]
    fn group_messages_match_the_dense_rounds() {
        let mut rng = TestRng(13);
        let n = 6;
        let r = rng.ks(n);
        let d: Vec<K> = rng.ks(1 << n);
        let k = bound_k(&r, &[]);
        let mut p = [[zero(); 8]; 8];
        for (i, row) in p.iter_mut().enumerate() {
            for (i2, v) in row.iter_mut().enumerate() {
                *v = (0..8).fold(zero(), |a, m| a + k[8 * m + i] * d[8 * m + i2]);
            }
        }
        let rho = rng.ks(3);
        let (mut a, mut b) = (k, d);
        for j in 0..3 {
            let h = a.len() / 2;
            let c0 = (0..h).fold(zero(), |s, m| s + a[2 * m] * b[2 * m]);
            let c2 = (0..h).fold(zero(), |s, m| {
                s + (a[2 * m] + a[2 * m + 1]) * (b[2 * m] + b[2 * m + 1])
            });
            assert_eq!(group_message(&p, &rho[..j]), (c0, c2), "round {j}");
            a = (0..h)
                .map(|m| a[2 * m] + rho[j] * (a[2 * m] + a[2 * m + 1]))
                .collect();
            b = (0..h)
                .map(|m| b[2 * m] + rho[j] * (b[2 * m] + b[2 * m + 1]))
                .collect();
        }
    }
}
