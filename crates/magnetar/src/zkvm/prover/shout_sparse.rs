//! The sparse Shout prover (specs/nullstar/jolt/J9-program.md J9.4 "Sparse prover",
//! informative): histograms over the executed rows, the table values dense, both siblings folded. Prover-only: the
//! rounds it sends are the dense prover's, field element for field element (first checked on the RV64IMAC protocol's 31 digests).
//!
//! Shout's address rounds prove sum_k sum_g F_g(k) V_g(k), with F_g(k) = sum_t eq(r_g, t) [a(t) = k] (one histogram
//! per distinct cycle point r_g) and V_g(k) = sum_{i in g} gamma_i X_i(eta_i, k). F_g is zero off the support
//! S = {a(t)}, the executed rows; every term of a round polynomial is a product with F_g, so a pair of rows where F_g
//! is zero at both contributes nothing. The rounds below visit the support only and give the dense sums exactly
//! (exact field arithmetic: skipping zero terms changes no sum). The V_g fold densely: V is a table value, nonzero at
//! rows no cycle fetched, so a fold never assumes a zero sibling (J9.4).
//!
//! Above [`STREAM_ABOVE`] address variables the V_g are streamed in blocks through the first rounds
//! ([`address_rounds_streamed`], J9.4 "Streaming schedule").

use crate::field::eq::{eq_table, eq_table_par};
use crate::protocol::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::BuildHasher;

thread_local! {
    /// Tests: force the sparse address rounds in the RV64IMAC protocol's Shout prover on this thread.
    pub static SPARSE_SHOUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the RV64IMAC protocol's Shout prover (`prover::stage::shout`) runs its address rounds here instead of densely: the process-wide
/// switch `MAGNETAR_SHOUT_SPARSE=1` (read once), or a test's [`SPARSE_SHOUT`]. Prover-only: the proof bytes are the
/// same either way.
pub fn enabled() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("MAGNETAR_SHOUT_SPARSE").is_ok_and(|v| v == "1")) || SPARSE_SHOUT.with(|s| s.get())
}

/// Sparse fetch-address histograms. For address k, point g and low cycle
/// residue b, store the equality mass of cycles fetching k at residue b.
#[derive(Clone, Debug, PartialEq)]
pub struct AddressSupport<const BINS: usize> {
    /// The distinct fetch addresses, ascending.
    pub keys: Vec<u32>,
    /// One histogram at index i * ng + g for address keys[i] and point g.
    pub vals: Vec<[K; BINS]>,
    pub ng: usize,
}

pub type ParitySupport = AddressSupport<2>;

/// Block-local buckets: an open-addressing table over the (address, parity) keys a block of cycle pairs touches,
/// with a per-call random odd multiplier (a guest cannot choose addresses that share one probe chain) and
/// generation tags (no clearing between blocks).
struct Local {
    /// Per slot: (generation, key, index into `touched`).
    slots: Vec<(u32, u32, u32)>,
    mask: usize,
    shift: u32,
    mul: u64,
    generation: u32,
    /// The keys of this block in first-touch order; their sums are `sums[i * ng..(i + 1) * ng]`.
    touched: Vec<u32>,
    sums: Vec<K>,
}

impl Local {
    fn new(cycles: usize, ng: usize, mul: u64) -> Self {
        // At most one key per cycle.
        let bits = (2 * cycles).next_power_of_two().trailing_zeros().max(4);
        Local {
            slots: vec![(0, 0, 0); 1 << bits],
            mask: (1 << bits) - 1,
            shift: 64 - bits,
            mul,
            generation: 0,
            touched: Vec::with_capacity(cycles),
            sums: Vec::with_capacity(cycles * ng),
        }
    }

    fn start(&mut self) {
        self.generation += 1;
        self.touched.clear();
        self.sums.clear();
    }

    /// The index of `key` in this block's `touched`, added (with zero sums) on its first touch.
    #[inline]
    fn index(&mut self, key: u32, ng: usize) -> usize {
        let mut p = ((key as u64).wrapping_mul(self.mul) >> self.shift) as usize;
        loop {
            let (g, k, i) = self.slots[p];
            if g != self.generation {
                let i = self.touched.len();
                self.slots[p] = (self.generation, key, i as u32);
                self.touched.push(key);
                self.sums.resize(self.sums.len() + ng, zero());
                return i;
            }
            if k == key {
                return i as usize;
            }
            p = (p + 1) & self.mask;
        }
    }
}

/// [`ParitySupport`] of the fetch addresses `addr` (one per cycle, 2 * 2^len(h) of them, each below 2^31) for the
/// points `hs`. eq is split at 10 variables: within a block of pairs (one high coordinate) the low eq values of every
/// point are summed per touched key, then each touched key's sums are scaled once by the block's high eq values.
/// Padding-aware: the pairs from `tail` on have both cycles at the last cycle's address (a halted tail; `tail` = the
/// pair count without one); the blocks wholly inside it are not read, and their eq mass goes to both parities of
/// that address. The values are exact field sums, so they depend neither on the thread count nor on the hash.
pub fn parity_support(addr: &[u32], hs: &[&[K]], tail: usize) -> ParitySupport {
    address_support(addr, hs, tail)
}

/// Group consecutive cycles into BINS residues. Whole blocks in the constant
/// tail add their equality mass to each residue of the last address.
pub(crate) fn address_support<const BINS: usize>(addr: &[u32], hs: &[&[K]], tail: usize) -> AddressSupport<BINS> {
    let ng = hs.len();
    assert!(ng > 0 && BINS.is_power_of_two());
    let vars = hs[0].len();
    assert!(addr.len() == BINS << vars && hs.iter().all(|h| h.len() == vars));
    let bits = BINS.trailing_zeros();
    // Keep the number of raw cycles per block and worker scratch bounded.
    let s = vars.min(11 - bits as usize);
    let los: Vec<Vec<K>> = hs.iter().map(|h| eq_table(&h[..s])).collect();
    let his: Vec<Vec<K>> = hs.iter().map(|h| eq_table_par(&h[s..])).collect();
    let (all, groups) = (his[0].len(), 1usize << s);
    // The blocks with a pair before the tail's.
    let nblk = tail.div_ceil(groups).min(all);
    let parts = nblk.clamp(1, rayon::current_num_threads());
    let per = nblk.div_ceil(parts).max(1);
    let state = std::hash::RandomState::new();
    let mul = state.hash_one(0x5eed_u64) | 1;
    // Per part: its keys (first-touch order; the merge below sorts) and sums.
    let tables: Vec<(Vec<u32>, Vec<K>)> = (0..nblk.div_ceil(per))
        .into_par_iter()
        .map(|part| {
            let mut local = Local::new(BINS * groups, ng, mul);
            let mut index: HashMap<u32, u32> = HashMap::with_hasher(state.clone());
            let (mut keys, mut sums): (Vec<u32>, Vec<K>) = (Vec::new(), Vec::new());
            for b in part * per..((part + 1) * per).min(nblk) {
                local.start();
                for (l, cycles) in addr[b * BINS * groups..(b + 1) * BINS * groups].chunks_exact(BINS).enumerate() {
                    for (residue, &a) in cycles.iter().enumerate() {
                        assert!(a <= u32::MAX >> bits, "fetch address {a}");
                        let key = a << bits | residue as u32;
                        let i = local.index(key, ng);
                        for (x, lo) in local.sums[i * ng..(i + 1) * ng].iter_mut().zip(&los) {
                            *x += lo[l];
                        }
                    }
                }
                for (i, &key) in local.touched.iter().enumerate() {
                    let at = *index.entry(key).or_insert_with(|| {
                        keys.push(key);
                        sums.resize(sums.len() + ng, zero());
                        (keys.len() - 1) as u32
                    }) as usize;
                    for g in 0..ng {
                        sums[at * ng + g] += his[g][b] * local.sums[i * ng + g];
                    }
                }
            }
            (keys, sums)
        })
        .collect();
    // Merge: every (part, entry) sorted by key, equal keys added up.
    let mut entries: Vec<(u32, u32, u32)> =
        tables.iter().enumerate().flat_map(|(p, (keys, _))| keys.iter().enumerate().map(move |(i, &k)| (k, p as u32, i as u32))).collect();
    entries.par_sort_unstable_by_key(|e| e.0);
    let mut out = AddressSupport { keys: Vec::new(), vals: Vec::new(), ng };
    for (key, p, i) in entries {
        let (a, par) = (key >> bits, key as usize & (BINS - 1));
        if out.keys.last() != Some(&a) {
            out.keys.push(a);
            out.vals.resize(out.vals.len() + ng, [zero(); BINS]);
        }
        let base = out.vals.len() - ng;
        let src = &tables[p as usize].1[i as usize * ng..(i as usize + 1) * ng];
        for (v, &x) in out.vals[base..].iter_mut().zip(src) {
            v[par] += x;
        }
    }
    if nblk < all {
        let a = addr[addr.len() - 1];
        let at = match out.keys.binary_search(&a) {
            Ok(i) => i,
            Err(i) => {
                out.keys.insert(i, a);
                out.vals.splice(i * ng..i * ng, std::iter::repeat_n([zero(); BINS], ng));
                i
            }
        };
        for (g, hi) in his.iter().enumerate() {
            let mass = crate::subprotocols::sumcheck::tail::hole_mass(hi, nblk..all);
            for v in &mut out.vals[at * ng + g] {
                *v += mass;
            }
        }
    }
    out
}

impl ParitySupport {
    /// The dense tables [F_even,g, F_odd,g] over 2^bits addresses (the RV64IMAC prover's form; tests and small tables).
    pub fn dense(&self, bits: usize) -> Vec<[Vec<K>; 2]> {
        let mut out: Vec<[Vec<K>; 2]> = (0..self.ng).map(|_| [vec![zero(); 1 << bits], vec![zero(); 1 << bits]]).collect();
        for (i, &k) in self.keys.iter().enumerate() {
            for (g, o) in out.iter_mut().enumerate() {
                let [e, d] = self.vals[i * self.ng + g];
                o[0][k as usize] = e;
                o[1][k as usize] = d;
            }
        }
        out
    }

}

impl<const BINS: usize> AddressSupport<BINS> {
    /// For each point and residue, multiply its histogram by e on the address support.

    pub fn dots(&self, e: impl Fn(u32) -> K + Sync) -> Vec<[K; BINS]> {
        let ng = self.ng;
        let add = |mut a: Vec<[K; BINS]>, b: Vec<[K; BINS]>| {
            for (x, y) in a.iter_mut().zip(&b) {
                for (a, b) in x.iter_mut().zip(y) { *a += *b; }
            }
            a
        };
        self.keys
            .par_iter()
            .enumerate()
            .fold(
                || vec![[zero(); BINS]; ng],
                |mut acc, (i, &k)| {
                    let ek = e(k);
                    for (a, v) in acc.iter_mut().zip(&self.vals[i * ng..(i + 1) * ng]) {
                        for (a, &v) in a.iter_mut().zip(v) { *a += v * ek; }
                    }
                    acc
                },
            )
            .reduce(|| vec![[zero(); BINS]; ng], add)
    }
}

/// The histograms F_g = (1 + r_g,0) F_even,g + r_g,0 F_odd,g on a sparse support, folded round by round with the
/// address challenges. Keys stay ascending.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseHist {
    pub keys: Vec<u32>,
    /// F_g(keys[i]) at i * ng + g.
    pub vals: Vec<K>,
    pub ng: usize,
}

/// A sorted key list cut into parallel chunks that never separate a pair (2i, 2i + 1).
fn pair_chunks(keys: &[u32]) -> Vec<std::ops::Range<usize>> {
    let parts = (keys.len() / 4096).clamp(1, 4 * rayon::current_num_threads());
    let mut cuts = vec![0];
    for p in 1..parts {
        let mut c = keys.len() * p / parts;
        // Move the cut past the odd member of a pair whose even member is before it.
        if c > 0 && c < keys.len() && keys[c] & 1 == 1 && keys[c - 1] + 1 == keys[c] {
            c += 1;
        }
        if c > *cuts.last().unwrap() && c < keys.len() {
            cuts.push(c);
        }
    }
    cuts.push(keys.len());
    cuts.windows(2).map(|w| w[0]..w[1]).collect()
}

impl SparseHist {
    /// F_g from the parity histograms and each point's first cycle coordinate r_g,0.
    pub fn combine(sup: &ParitySupport, r0: &[K]) -> SparseHist {
        assert_eq!(r0.len(), sup.ng);
        let vals = sup.vals.par_chunks(sup.ng.max(1)).flat_map_iter(|v| v.iter().zip(r0).map(|(&[e, d], &r)| (one() + r) * e + r * d)).collect();
        SparseHist { keys: sup.keys.clone(), vals, ng: sup.ng }
    }

    /// Weight the low cycle residues to recover the full-cycle histogram of each point.
    pub(crate) fn combine_residues<const BINS: usize>(sup: &AddressSupport<BINS>, weights: &[Vec<K>]) -> SparseHist {
        let vals = sup.vals.par_chunks(sup.ng).with_min_len(128).flat_map_iter(|groups| {
            groups.iter().zip(weights).map(|(residues, weights)| {
                residues.iter().zip(weights).fold(zero(), |sum, (&v, &w)| sum + v * w)
            })
        }).collect();
        SparseHist { keys: sup.keys.clone(), vals, ng: sup.ng }
    }

    /// The round polynomial (c0, c1, c2) of sum_k sum_g F_g(k) V_g(k) over the low address variable: per pair of rows
    /// with an F entry at one of them, a0 b0, a0 (b0 + b1) + (a0 + a1) b0 and (a0 + a1)(b0 + b1), as the dense prover.
    pub fn round(&self, vs: &[Vec<K>]) -> [K; 3] {
        let ng = self.ng;
        assert_eq!(vs.len(), ng);
        pair_chunks(&self.keys)
            .into_par_iter()
            .map(|range| {
                let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
                let mut p = range.start;
                while p < range.end {
                    let k = self.keys[p];
                    let both = k & 1 == 0 && p + 1 < range.end && self.keys[p + 1] == k + 1;
                    let (lo, hi) = match (k & 1, both) {
                        (0, true) => (Some(p), Some(p + 1)),
                        (0, false) => (Some(p), None),
                        _ => (None, Some(p)),
                    };
                    let i = (k >> 1) as usize;
                    for (g, v) in vs.iter().enumerate() {
                        let a0 = lo.map_or(zero(), |q| self.vals[q * ng + g]);
                        let a1 = hi.map_or(zero(), |q| self.vals[q * ng + g]);
                        let (b0, b1) = (v[2 * i], v[2 * i + 1]);
                        c0 += a0 * b0;
                        c2 += (a0 + a1) * (b0 + b1);
                        c1 += a0 * (b0 + b1) + (a0 + a1) * b0;
                    }
                    p += 1 + both as usize;
                }
                [c0, c1, c2]
            })
            .reduce(|| [zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
    }

    /// Binds the low address variable at r: F'(i) = F(2i) + r (F(2i) + F(2i + 1)), on the pairs of the support.
    pub fn fold(&mut self, r: K) {
        let ng = self.ng;
        let parts: Vec<(Vec<u32>, Vec<K>)> = pair_chunks(&self.keys)
            .into_par_iter()
            .map(|range| {
                let (mut keys, mut vals) = (Vec::new(), Vec::new());
                let mut p = range.start;
                while p < range.end {
                    let k = self.keys[p];
                    let both = k & 1 == 0 && p + 1 < range.end && self.keys[p + 1] == k + 1;
                    keys.push(k >> 1);
                    for g in 0..ng {
                        let (a0, a1) = match (k & 1, both) {
                            (0, true) => (self.vals[p * ng + g], self.vals[(p + 1) * ng + g]),
                            (0, false) => (self.vals[p * ng + g], zero()),
                            _ => (zero(), self.vals[p * ng + g]),
                        };
                        vals.push(a0 + r * (a0 + a1));
                    }
                    p += 1 + both as usize;
                }
                (keys, vals)
            })
            .collect();
        self.keys = parts.iter().flat_map(|p| p.0.iter().copied()).collect();
        self.vals = parts.into_iter().flat_map(|p| p.1).collect();
    }

    /// F_g at the one address left after every address round (zero when the support is empty).
    pub fn last(&self) -> Vec<K> {
        match self.keys.first() {
            Some(&0) => self.vals[..self.ng].to_vec(),
            _ => vec![zero(); self.ng],
        }
    }
}

/// Shout's address rounds (degree 2, `grind` bits each) over the log2(vs[g].len()) address variables, with the
/// histograms sparse and the values dense: returns r_k and the running claim. Sends exactly what the dense prover
/// sends.
pub fn address_rounds<P: ProverTr + ?Sized>(tr: &mut P, f: &mut SparseHist, vs: &mut [Vec<K>], mut claim: K, grind: u32) -> (Vec<K>, K) {
    let len = vs[0].len();
    assert!(len.is_power_of_two() && vs.iter().all(|v| v.len() == len));
    let rounds = len.trailing_zeros() as usize;
    let mut r_k = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let m = f.round(vs);
        debug_assert_eq!(m[1] + m[2], claim);
        let r = prove_round(tr, &m, grind);
        claim = poly_eval(&m, r);
        f.fold(r);
        vs.par_iter_mut().for_each(|v| crate::subprotocols::sumcheck::fold_in_place(v, r));
        r_k.push(r);
    }
    (r_k, claim)
}

/// Above this many address variables the value tables are streamed (J9.4: "above w_f ≈ 24 the prover does not
/// materialize V_q"); the stored folded table then has 2^STREAM_ABOVE entries per point.
pub const STREAM_ABOVE: usize = 24;

/// [`address_rounds`] with the value tables streamed through the first `s` rounds (J9.4 "Streaming schedule"):
/// the 2^w rows are read in aligned blocks of 2^b (b ≥ s), which fold on their own through b rounds.
/// For each round j < s every block is rebuilt (`values(g, start, len)`: V_g at rows start..start + len), folded with
/// r_0..r_{j−1} and adds its pairs' part of round j's polynomial; the message is sent only after every block (a
/// barrier), and the folded blocks are dropped. The last streamed pass keeps its blocks, folded once more after
/// r_{s−1}: a table of 2^(w − s) entries per point, on which the remaining rounds run as [`address_rounds`]. Sends
/// exactly what the dense prover sends; returns r_k, the running claim and every V_g(r_k).
#[allow(clippy::too_many_arguments)]
pub fn address_rounds_streamed<P: ProverTr + ?Sized>(
    tr: &mut P,
    f: &mut SparseHist,
    w: usize,
    s: usize,
    b: usize,
    values: impl Fn(usize, usize, usize) -> Vec<K> + Sync,
    mut claim: K,
    grind: u32,
) -> (Vec<K>, K, Vec<K>) {
    let ng = f.ng;
    assert!(s >= 1 && s <= b && b <= w, "1 <= s <= b <= w");
    let blocks = 1usize << (w - b);
    let mut r_k: Vec<K> = Vec::with_capacity(w);
    let mut kept: Vec<Vec<K>> = Vec::new();
    for j in 0..s {
        let last = j + 1 == s;
        // Per block: its folded tables (one per point) and its part of round j.
        let per: Vec<(Vec<Vec<K>>, [K; 3])> = (0..blocks)
            .into_par_iter()
            .map(|blk| {
                let vs: Vec<Vec<K>> = (0..ng)
                    .map(|g| {
                        let mut v = values(g, blk << b, 1 << b);
                        assert_eq!(v.len(), 1 << b);
                        for &r in &r_k {
                            crate::subprotocols::sumcheck::fold_in_place(&mut v, r);
                        }
                        // `fold_in_place` truncates small tables in place: a kept block must drop its full 2^b
                        // capacity, or the last pass holds 2^w entries per point instead of 2^(w − s + 1) (measured:
                        // 68 GB at w = 29 with eight points).
                        if last {
                            v.shrink_to_fit();
                        }
                        v
                    })
                    .collect();
                // The support keys in this block's folded range [blk·2^(b−j), (blk + 1)·2^(b−j)).
                let width = 1u32 << (b - j);
                let lo = f.keys.partition_point(|&k| k < (blk as u32) * width);
                let hi = f.keys.partition_point(|&k| k < (blk as u32 + 1) * width);
                let sub = SparseHist { keys: f.keys[lo..hi].iter().map(|&k| k - blk as u32 * width).collect(), vals: f.vals[lo * ng..hi * ng].to_vec(), ng };
                let part = sub.round(&vs);
                (if last { vs } else { Vec::new() }, part)
            })
            .collect();
        let m = per.iter().fold([zero(); 3], |a, (_, p)| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
        debug_assert_eq!(m[1] + m[2], claim);
        let r = prove_round(tr, &m, grind);
        claim = poly_eval(&m, r);
        f.fold(r);
        r_k.push(r);
        if last {
            // Each block's tables (folded j times) folded once more with r, moved into the stored table as the
            // blocks are consumed: the peak is the last pass's blocks, 2^(w − s + 1) entries per point (J9.4).
            let width = 1usize << (b - s);
            let mut per = per;
            per.par_iter_mut().for_each(|(vs, _)| vs.iter_mut().for_each(|v| crate::subprotocols::sumcheck::fold_in_place(v, r)));
            kept = (0..ng).map(|_| Vec::with_capacity(blocks * width)).collect();
            for (vs, _) in per {
                for (k, v) in kept.iter_mut().zip(vs) {
                    k.extend_from_slice(&v);
                }
            }
        }
    }
    let (rest, claim) = address_rounds(tr, f, &mut kept, claim, grind);
    r_k.extend(rest);
    (r_k, claim, kept.iter().map(|v| v[0]).collect())
}
