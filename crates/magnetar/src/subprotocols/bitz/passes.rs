// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit-major passes of the GKR prover's low layers (levels ℓ ≤ 5 of [`super::forest`]).
//!
//! **Units.** The prover never stores a level below 6: its values are read off the bit patterns through
//! per-unit tables. A unit is a chunk of 16 rows at ℓ ≤ 3 (four per storage word), a level-(ℓ + 1) position at
//! ℓ = 4 (two per word) and at ℓ = 5 (one per word). For every column a unit gives the layer's two children
//! (E, O): two table lookups at ℓ ≤ 3, products of level-3 table values at ℓ = 4 and 5 ([`Units`]). A pass scales
//! each unit's first table by the eq factor of the unit bits bound so far (a copy in L1, made where the unit's word is
//! read), so a sum of units is a folded value; the tables themselves are never rewritten.
//!
//! **Sets.** A pass sums the units in sets of 2^b consecutive units, column by column, and either reduces each pair
//! of sets (2p, 2p + 1) to the two Gruen sums of the round that binds unit bit b ([`message`]: a lookup round) or
//! writes every set as one row of a table ([`store`]: the folded layer after b lookup rounds, which the dense rounds
//! read). A task owns a block of sets (whole storage words) and a tile of columns; it walks its words in order and,
//! inside a word, every column of the tile. So the word's tables (32 KiB at ℓ ≤ 3) stay in L1, every pattern is
//! read once per pass, and the per-column sums (at most 256 KiB) stay in L2. The lookup passes of the earlier
//! prover took 128 columns at a time and read 2^(j+1) chunk tables per block, which left the tables in L3 or memory
//! once 2^(j+1)·8 KiB exceeded L2.
//!
//! **Zero columns.** The columns from [`Units::live`] on are zero in every row (the trailing columns of a matrix
//! whose last rows are zero, such as an M table's padding), so every unit reads pattern 0 there and a set has the same
//! (E, O) in all of them. A tile that reaches them computes its live columns and the first zero one, which stands for
//! the rest: the message weighs it by the sum of their eq_c values, the store writes its values into all of them.
//!
//! The sums are exact field sums (XOR), so any order of summation gives the same values and the same proof bytes.

use crate::protocol::{zero, K};
use crate::field::simd::V;
use rayon::prelude::*;

/// Per-thread scratch of `n` raw values (stale contents), for the passes here and [`super::forest`]'s.
pub(super) fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [u128]) -> R) -> R {
    thread_local!(static S: std::cell::Cell<Vec<u128>> = const { std::cell::Cell::new(Vec::new()) });
    // Taken out while in use: a nested call on this thread (Rayon work stealing inside `f`) finds it empty and
    // allocates its own.
    let mut buf = S.with(|c| c.take());
    if buf.len() < n {
        buf.resize(n, 0);
    }
    let r = f(&mut buf[..n]);
    S.with(|c| c.set(buf));
    r
}

/// The byte tables a word row's units read (eight of 256 entries; [`Units::tables`] gives their order).
pub(super) type RowTables = [*const u128; 8];

/// The units of a low layer, read word row by word row.
pub(super) trait Units: Sync {
    /// log₂ of the units per storage word.
    const LOG_PER_WORD: usize;

    /// The columns before the trailing zero ones: every column from it on is zero in every word row.
    fn live(&self) -> usize;

    /// The byte tables of word row `wr`'s units (256 entries each, indexed by a pattern byte), unit k's first tables
    /// scaled by f[k] (`None`: by 1), written into `scratch` (8 × 256 entries) from the units' compact tables.
    fn tables(&self, wr: usize, f: &[Option<K>; 4], scratch: &mut [u128]) -> RowTables;

    /// The units of word row `wr` for the columns col .. col + n, from the row's byte tables `tabs`, split into `SPLIT` equal runs of consecutive units: run k's E and O values are added
    /// (written, with `ASSIGN`) into acc[2(set + k)·stride + i] and acc[(2(set + k) + 1)·stride + i] for column col + i.
    ///
    /// # Safety
    /// `tabs` are the row's tables from [`Units::tables`] (each 256 readable entries).
    #[allow(clippy::too_many_arguments)]
    unsafe fn row<const SPLIT: usize, const ASSIGN: bool>(
        &self,
        wr: usize,
        col: usize,
        n: usize,
        acc: &mut [u128],
        set: usize,
        stride: usize,
        tabs: &RowTables,
    );
}

/// A table of `nib`'s two 16-entry halves, scaled by `f`, written out as the 256-entry table it stands for:
/// out[e8] = lo[e8 mod 16] ∘ hi[e8 / 16] for the low half lo = nib[..16] and the high half hi = nib[16..], ∘ the sum
/// (`PRODUCT` false) or the product. A product scales with one half, a sum with both.
#[inline(always)]
fn expand<const PRODUCT: bool>(nib: &[u128], f: Option<K>, out: &mut [u128]) -> *const u128 {
    let mut h = [0u128; 32];
    match f {
        Some(f) => super::kernels::scale_into(&nib[..32 >> PRODUCT as usize], f, &mut h[..32 >> PRODUCT as usize]),
        None => h[..32 >> PRODUCT as usize].copy_from_slice(&nib[..32 >> PRODUCT as usize]),
    }
    if PRODUCT {
        h[16..].copy_from_slice(&nib[16..32]);
    }
    let lo: [u128; 16] = std::array::from_fn(|i| h[i]);
    for (row, &hi) in out[..256].chunks_exact_mut(16).zip(&h[16..]) {
        if PRODUCT {
            super::kernels::scale_into(&lo, K::from_raw(hi), row);
        } else {
            for (o, &l) in row.iter_mut().zip(&lo) {
                *o = l ^ hi;
            }
        }
    }
    out.as_ptr()
}

/// acc[p] ← v (`ASSIGN`) or acc[p] + v.
///
/// # Safety
/// `p` points to a writable element.
#[inline(always)]
unsafe fn put<const ASSIGN: bool>(p: *mut u128, v: V) {
    if ASSIGN {
        v.store(p)
    } else {
        V::load(p).add(v).store(p)
    }
}

/// Levels ℓ = `L` ≤ 3: chunk 4·wr + k of a word row has its E byte (the bits of its rows with bit ℓ of the in-chunk
/// offset clear, in order) at bits 16k .. 16k + 8 and its O byte at 16k + 8 .. 16k + 16 of the compacted word
/// [`pattern`]`(words[wr·2^s + c])`, and its compact tables at g[(2·chunk + side)·32 ..][..32]: two halves
/// whose sum (ℓ < 3, [`super::forest`]'s folded tables) or product (ℓ = 3, the level-3 tables) is the entry of a
/// pattern byte. A pass expands them to byte tables in L1 per word row and tile ([`expand`]): an eighth of the memory
/// it would read for byte tables, for 256 additions (or products) per table. Row tables: (E, O) of chunk k at 2k,
/// 2k + 1.
pub(super) struct Chunks<'a, const L: usize> {
    pub words: &'a [u64],
    pub g: &'a [u128],
    pub s: usize,
    /// [`Units::live`] (2^s: none are skipped).
    pub live: usize,
}

/// A word's E/O patterns at level `L` (the raw word at ℓ = 3; [`super::bits::e8_lanes`] and
/// [`super::bits::o8_lanes`] below), computed where a pass reads the word rather than stored.
#[inline(always)]
pub(super) fn pattern<const L: usize>(x: u64) -> u64 {
    if L == 3 {
        x
    } else {
        super::bits::e8_lanes(x, L) | (super::bits::o8_lanes(x, L) << 8)
    }
}

impl<const L: usize> Units for Chunks<'_, L> {
    const LOG_PER_WORD: usize = 2;

    fn live(&self) -> usize {
        self.live
    }

    #[inline(always)]
    fn tables(&self, wr: usize, f: &[Option<K>; 4], scratch: &mut [u128]) -> RowTables {
        let mut out: RowTables = [std::ptr::null(); 8];
        for (i, t) in out.iter_mut().enumerate() {
            let (k, side) = (i / 2, i % 2);
            let src = &self.g[(2 * (4 * wr + k) + side) << 5..][..32];
            let out = &mut scratch[i << 8..(i + 1) << 8];
            *t = if L == 3 { expand::<true>(src, f[k], out) } else { expand::<false>(src, f[k], out) };
        }
        out
    }

    #[inline(always)]
    unsafe fn row<const SPLIT: usize, const ASSIGN: bool>(
        &self,
        wr: usize,
        col: usize,
        n: usize,
        acc: &mut [u128],
        set: usize,
        stride: usize,
        tabs: &RowTables,
    ) {
        let words = &self.words[(wr << self.s) + col..][..n];
        assert!(n <= stride && (2 * (set + SPLIT)) * stride <= acc.len());
        assert!(SPLIT == 1 || SPLIT == 2 || SPLIT == 4);
        let te: [*const u128; 4] = std::array::from_fn(|k| tabs[2 * k]);
        let to: [*const u128; 4] = std::array::from_fn(|k| tabs[2 * k + 1]);
        let ap = acc.as_mut_ptr();
        for (i, &w) in words.iter().enumerate() {
            let x = pattern::<L>(w);
            let byte = |k: usize, side: usize| ((x >> (16 * k + 8 * side)) & 0xff) as usize;
            // SAFETY: the tables hold 256 entries (the caller's) and the pattern bytes are below 256; the sums of run k
            // lie in `acc` (asserted for the last run, i < n ≤ stride).
            unsafe {
                let e: [V; 4] = std::array::from_fn(|k| V::load(te[k].add(byte(k, 0))));
                let o: [V; 4] = std::array::from_fn(|k| V::load(to[k].add(byte(k, 1))));
                match SPLIT {
                    1 => {
                        put::<ASSIGN>(ap.add(2 * set * stride + i), e[0].add(e[1]).add(e[2].add(e[3])));
                        put::<ASSIGN>(ap.add((2 * set + 1) * stride + i), o[0].add(o[1]).add(o[2].add(o[3])));
                    }
                    2 => {
                        put::<ASSIGN>(ap.add(2 * set * stride + i), e[0].add(e[1]));
                        put::<ASSIGN>(ap.add((2 * set + 1) * stride + i), o[0].add(o[1]));
                        put::<ASSIGN>(ap.add(2 * (set + 1) * stride + i), e[2].add(e[3]));
                        put::<ASSIGN>(ap.add((2 * (set + 1) + 1) * stride + i), o[2].add(o[3]));
                    }
                    _ => {
                        for k in 0..4 {
                            put::<ASSIGN>(ap.add(2 * (set + k) * stride + i), e[k]);
                            put::<ASSIGN>(ap.add((2 * (set + k) + 1) * stride + i), o[k]);
                        }
                    }
                }
            }
        }
    }
}

/// Levels 4 and 5: the children of next-level position x, each the product of `PER` = 2^(ℓ − 3) level-3 values,
/// T3[y3][byte] for y3 = (2x + side)·PER + i, which reads byte y3 mod 8 of word row y3 / 8; the first one (i = 0)
/// carries the unit's factor. The level-3 tables are the product halves of [`Chunks`] at ℓ = 3
/// (t3h[y3·32 ..][..32]). Two units per word row at ℓ = 4, one at ℓ = 5; row tables of unit u, child `side`,
/// factor i at (2u + side)·PER + i.
pub(super) struct Products<'a, const PER: usize> {
    pub words: &'a [u64],
    pub t3h: &'a [u128],
    pub s: usize,
    /// [`Units::live`] (2^s: none are skipped).
    pub live: usize,
}

impl<const PER: usize> Units for Products<'_, PER> {
    const LOG_PER_WORD: usize = if PER == 2 { 1 } else { 0 };

    fn live(&self) -> usize {
        self.live
    }

    #[inline(always)]
    fn tables(&self, wr: usize, f: &[Option<K>; 4], scratch: &mut [u128]) -> RowTables {
        let mut out: RowTables = [std::ptr::null(); 8];
        let upw = 1usize << Self::LOG_PER_WORD;
        for (idx, t) in out.iter_mut().enumerate().take(2 * upw * PER) {
            let (u, side, i) = (idx / (2 * PER), (idx / PER) % 2, idx % PER);
            let y3 = (2 * (upw * wr + u) + side) * PER + i;
            let src = &self.t3h[y3 << 5..][..32];
            *t = expand::<true>(src, if i == 0 { f[u] } else { None }, &mut scratch[idx << 8..(idx + 1) << 8]);
        }
        out
    }

    #[inline(always)]
    unsafe fn row<const SPLIT: usize, const ASSIGN: bool>(
        &self,
        wr: usize,
        col: usize,
        n: usize,
        acc: &mut [u128],
        set: usize,
        stride: usize,
        tabs: &RowTables,
    ) {
        assert!(PER == 2 || PER == 4);
        let upw = 1usize << Self::LOG_PER_WORD;
        assert!(SPLIT == 1 || SPLIT == upw);
        assert!(n <= stride && (2 * (set + SPLIT)) * stride <= acc.len());
        let words = &self.words[(wr << self.s) + col..][..n];
        let ap = acc.as_mut_ptr();
        for u in 0..upw {
            let x = upw * wr + u;
            // Run of unit u: with SPLIT = 1 every unit of the row goes to `set`, and only the first one assigns.
            let (dst, lead) = if SPLIT == 1 { (set, u == 0) } else { (set + u, true) };
            for side in 0..2 {
                let y3 = (2 * x + side) * PER;
                let t: [*const u128; PER] = std::array::from_fn(|i| tabs[(2 * u + side) * PER + i]);
                let shifts: [u32; PER] = std::array::from_fn(|i| 8 * ((y3 + i) & 7) as u32);
                // SAFETY: the sums of `dst` lie in `acc` (asserted), i < n ≤ stride; the tables are the caller's.
                let out = unsafe { ap.add((2 * dst + side) * stride) };
                if ASSIGN && lead {
                    products::<PER, true>(words, &t, &shifts, out);
                } else {
                    products::<PER, false>(words, &t, &shifts, out);
                }
            }
        }
    }
}

/// out[i] (← or +=) Π_k tabs[k][(words[i] >> shifts[k]) & 0xff] for i < words.len(): four columns per ZMM product
/// on x86-64 with AVX-512 and VPCLMULQDQ, two at a time on AArch64, one at a time otherwise.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(unreachable_code, unused_variables))]
fn products<const PER: usize, const ASSIGN: bool>(words: &[u64], tabs: &[*const u128; PER], shifts: &[u32; PER], out: *mut u128) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the table entries lie in their tables (bytes below 256) and out .. out + words.len() is the caller's.
    unsafe {
        use super::kernels::neon;
        let (k, z) = neon::consts();
        let at = |w: u64, f: usize| neon::ld(tabs[f].add(((w >> shifts[f]) & 0xff) as usize));
        let put = |p: *mut u128, v: neon::U| if ASSIGN { neon::st(p, v) } else { neon::st(p, neon::add(neon::ld(p), v)) };
        let mut i = 0;
        while i + 2 <= words.len() {
            let (w0, w1) = (words[i], words[i + 1]);
            let (mut p0, mut p1) = (at(w0, 0), at(w1, 0));
            for f in 1..PER {
                let (y0, y1) = (at(w0, f), at(w1, f));
                p0 = neon::mulr(p0, y0, neon::swap(y0), k, z);
                p1 = neon::mulr(p1, y1, neon::swap(y1), k, z);
            }
            put(out.add(i), p0);
            put(out.add(i + 1), p1);
            i += 2;
        }
        if i < words.len() {
            let w = words[i];
            let mut p = at(w, 0);
            for f in 1..PER {
                let y = at(w, f);
                p = neon::mulr(p, y, neon::swap(y), k, z);
            }
            put(out.add(i), p);
        }
        return;
    }
    // The columns the vector kernel covers; the scalar loop does the rest.
    let done = if cfg!(zmm) { words.len() & !3 } else { 0 };
    #[cfg(zmm)]
    {
        use crate::field::simd::{mul4, V4};
        for i in (0..done).step_by(4) {
            let w: [u64; 4] = std::array::from_fn(|l| words[i + l]);
            // SAFETY: the table entries lie in their tables (bytes below 256) and out + i .. out + i + 4 is the caller's.
            unsafe {
                let gather = |k: usize| V4::from_lanes(std::array::from_fn(|l| V::load(tabs[k].add(((w[l] >> shifts[k]) & 0xff) as usize))));
                let mut p = gather(0);
                for k in 1..PER {
                    p = mul4(p, gather(k));
                }
                if ASSIGN {
                    p.store(out.add(i))
                } else {
                    V4::load(out.add(i)).add(p).store(out.add(i))
                }
            }
        }
    }
    for (i, &w) in words.iter().enumerate().skip(done) {
        // SAFETY: as above.
        unsafe {
            let mut p = V::load(tabs[0].add(((w >> shifts[0]) & 0xff) as usize));
            for k in 1..PER {
                p = crate::field::simd::mul(p, V::load(tabs[k].add(((w >> shifts[k]) & 0xff) as usize)));
            }
            put::<ASSIGN>(out.add(i), p);
        }
    }
}

/// How a pass splits its work: sets of 2^b units, 2^tb sets per task (whole word rows), tiles of `tile` columns.
struct Layout {
    lpw: usize,
    b: usize,
    tb: usize,
    sets_log: usize,
    s: usize,
    tile: usize,
}

/// Values of the per-column sums a task keeps (2^tb sets × 2 sides × tile ≤ 256 KiB).
const SUM_VALUES: usize = 1 << 14;
/// Columns of the smallest tile (fewer when the matrix has fewer).
const MIN_TILE: usize = 64;

impl Layout {
    /// `min_tb`: 1 when the sets are reduced in pairs.
    fn new<U: Units>(units_log: usize, b: usize, s: usize, min_tb: usize) -> Self {
        let lpw = U::LOG_PER_WORD;
        assert!(units_log >= lpw && b <= units_log);
        let sets_log = units_log - b;
        let tb = lpw.saturating_sub(b).max(min_tb);
        assert!(tb <= sets_log, "passes: fewer sets than a task");
        let half = 1usize << s;
        let mut tile = half.min(SUM_VALUES >> (tb + 1)).max(1);
        // Enough tasks for every thread (a few each), without tiles below MIN_TILE columns.
        let want = 4 * rayon::current_num_threads();
        while (1usize << (sets_log - tb)) * ((1usize << s) / tile) < want && tile > MIN_TILE.min(half) {
            tile /= 2;
        }
        Layout { lpw, b, tb, sets_log, s, tile }
    }

    /// Every task: (set block, tile).
    fn tasks(&self) -> impl IndexedParallelIterator<Item = (usize, usize)> {
        let tiles = (1usize << self.s) / self.tile;
        (0..(1usize << (self.sets_log - self.tb)) * tiles).into_par_iter().map(move |i| (i / tiles, i % tiles))
    }

    /// Raw values of a task's sums.
    fn acc_len(&self) -> usize {
        (2 * self.tile) << self.tb
    }

    /// The first column of a tile.
    fn col0(&self, tile: usize) -> usize {
        tile * self.tile
    }

    /// The sums of the sets of block `blk` over the first `m` columns of `tile`: set k's E values at
    /// acc[2k·tile ..][..m], its O values at acc[(2k + 1)·tile ..][..m]. Unit v's first tables are scaled by
    /// factors[v mod factors.len()] (one factor is 1); the row tables go to `tabs`, one word row at a time
    /// ([`Units::tables`]).
    #[allow(clippy::too_many_arguments)]
    fn sums<U: Units>(&self, u: &U, blk: usize, tile: usize, m: usize, acc: &mut [u128], factors: &[K], tabs: &mut [u128]) {
        let col = self.col0(tile);
        let (n, lpw, b) = (self.tile, self.lpw, self.b);
        assert!(m >= 1 && m <= n);
        let set0 = blk << self.tb;
        let mask = factors.len() - 1;
        assert!(factors.len().is_power_of_two() && tabs.len() >= TABS);
        // Word rows of the block: its units are [set0·2^b, (set0 + 2^tb)·2^b).
        let (w0, w1) = ((set0 << b) >> lpw, ((set0 + (1 << self.tb)) << b) >> lpw);
        for wr in w0..w1 {
            let unit = wr << lpw;
            let f: [Option<K>; 4] = std::array::from_fn(|k| (mask != 0 && k < 1 << lpw).then(|| factors[(unit + k) & mask]));
            let row = u.tables(wr, &f, tabs);
            let set = (unit >> b) - set0;
            // A row starts its sets when b ≤ log₂(units per word), or when it is the first row of a larger set.
            let assign = unit & ((1usize << b) - 1) == 0;
            // SAFETY: `row` holds the row's tables (in `tabs`).
            unsafe {
                match (lpw.saturating_sub(b), assign) {
                    (0, true) => u.row::<1, true>(wr, col, m, acc, set, n, &row),
                    (0, false) => u.row::<1, false>(wr, col, m, acc, set, n, &row),
                    (1, _) => u.row::<2, true>(wr, col, m, acc, set, n, &row),
                    (_, _) => u.row::<4, true>(wr, col, m, acc, set, n, &row),
                }
            }
        }
    }
}

/// Raw values of the per-thread row tables scratch (eight byte tables).
const TABS: usize = 8 * 256;

/// The two Gruen sums of the lookup round that binds unit bit `b`: over the pairs of sets (2p, 2p + 1) and the
/// columns c′, Σ eq_r[p]·eq_c[c′]·(E₀·O₀, (E₀ + E₁)·(O₀ + O₁)), E_u and O_u the values of set 2p + u at c′, each unit
/// v scaled by factors[v mod factors.len()].
#[allow(clippy::too_many_arguments)]
pub(super) fn message<U: Units>(u: &U, units_log: usize, b: usize, s: usize, factors: &[K], eq_r: &[K], eq_c: &[K]) -> [K; 2] {
    pass(u, units_log, b, s, factors, Some((eq_r, eq_c)), None)
}

/// The folded layer after `b` unit bits: row v of the table (2^s positions of (E, O), position-major) is set v,
/// out[2(v·2^s + c′)] = E and out[2(v·2^s + c′) + 1] = O, each unit v scaled by factors[v mod factors.len()].
pub(super) fn store<U: Units>(u: &U, units_log: usize, b: usize, s: usize, factors: &[K]) -> Vec<u128> {
    table(2usize << (units_log - b + s), |out| {
        pass(u, units_log, b, s, factors, None, Some(out));
    })
}

/// [`store`] and [`message`] in one pass: the round's sums and the table.
#[allow(clippy::too_many_arguments)]
pub(super) fn store_message<U: Units>(
    u: &U,
    units_log: usize,
    b: usize,
    s: usize,
    factors: &[K],
    eq_r: &[K],
    eq_c: &[K],
) -> ([K; 2], Vec<u128>) {
    let mut sums = [zero(); 2];
    let out = table(2usize << (units_log - b + s), |out| sums = pass(u, units_log, b, s, factors, Some((eq_r, eq_c)), Some(out)));
    (sums, out)
}

/// A table of `len` raw values that `write` fills completely through the pointer it is given (streamed when large:
/// each writing task fences its own stores, [`write_rows`]), on a pooled table's pages when one fits (no pass of zero
/// stores first).
fn table(len: usize, write: impl FnOnce(Shared)) -> Vec<u128> {
    let mut v: Vec<u128> = crate::runtime::pool::storage(len);
    write(Shared(v.spare_capacity_mut()[..len].as_mut_ptr() as *mut u128));
    // SAFETY: `write` wrote every entry.
    unsafe { v.set_len(len) };
    v
}

/// rows[i] ← src[i]: streamed into tables beyond the last-level cache ([`crate::subprotocols::sumcheck::streams`]), plain stores
/// otherwise (the next pass reads them soon). A task that streamed calls [`crate::field::simd::stream_fence`] before it ends
/// (SFENCE orders only the calling thread's stores).
///
/// # Safety
/// dst .. dst + src.len() is writable and belongs to the caller alone.
#[inline]
unsafe fn write_rows(dst: *mut u128, src: &[u128], stream: bool) {
    if stream {
        super::kernels::stream_into(dst, src);
    } else {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
}

/// A pass: the round sums over (eq_r, eq_c) when given, the rows through `out` (2^(units_log − b + s) positions)
/// when given.
fn pass<U: Units>(u: &U, units_log: usize, b: usize, s: usize, factors: &[K], eqs: Option<(&[K], &[K])>, out: Option<Shared>) -> [K; 2] {
    if let Some((eq_r, eq_c)) = eqs {
        assert!(b < units_log && eq_r.len() == 1 << (units_log - b - 1) && eq_c.len() == 1 << s);
    }
    let lay = Layout::new::<U>(units_log, b, s, eqs.is_some() as usize);
    let n = lay.tile;
    let stream = crate::subprotocols::sumcheck::streams(2usize << (units_log - b + s));
    let live = u.live().min(1 << s);
    lay.tasks()
        .map(|(blk, tile)| {
            let c0 = lay.col0(tile);
            // A tile that reaches the zero columns computes its live ones and the first zero one, column c0 + m − 1,
            // which stands for every zero column of the tile (module notes).
            let zeros = c0 + n > live;
            let m = if zeros { live.saturating_sub(c0) + 1 } else { n };
            with_scratch(lay.acc_len() + TABS + 2 * n, |sc| {
                let (acc, rest) = sc.split_at_mut(lay.acc_len());
                let (tabs, row) = rest.split_at_mut(TABS);
                lay.sums(u, blk, tile, m, acc, factors, tabs);
                if let Some(dst) = out {
                    for k in 0..1usize << lay.tb {
                        let v = (blk << lay.tb) + k;
                        let (e, o) = (&acc[2 * k * n..2 * k * n + m], &acc[(2 * k + 1) * n..(2 * k + 1) * n + m]);
                        super::kernels::interleave(e, o, row);
                        for pair in row[2 * m..].chunks_exact_mut(2) {
                            pair[0] = e[m - 1];
                            pair[1] = o[m - 1];
                        }
                        // SAFETY: row v's positions c0 .. c0 + n lie in the table (2^(sets + s) positions) and belong
                        // to this task alone.
                        unsafe { write_rows(dst.ptr().add(2 * ((v << s) + c0)), row, stream) };
                    }
                    if stream {
                        crate::field::simd::stream_fence();
                    }
                }
                let mut sums = [zero(); 2];
                if let Some((eq_r, eq_c)) = eqs {
                    let ec = &eq_c[c0..c0 + n];
                    // The live columns' weights, then the zero columns' total on column m − 1.
                    let (lw, zw) = if zeros { (&ec[..m - 1], Some([ec[m - 1..].iter().fold(zero(), |a, &x| a + x)])) } else { (ec, None) };
                    for p in 0..1usize << (lay.tb - 1) {
                        let at = |k: usize| &acc[k * n..k * n + m];
                        let ml = lw.len();
                        let [mut a, mut c] = super::kernels::pair_sums(at(4 * p), at(4 * p + 1), at(4 * p + 2), at(4 * p + 3), lw);
                        if let Some(zw) = &zw {
                            let z = |k: usize| &at(k)[ml..];
                            let [az, cz] = super::kernels::pair_sums(z(4 * p), z(4 * p + 1), z(4 * p + 2), z(4 * p + 3), zw);
                            a += az;
                            c += cz;
                        }
                        let w = eq_r[(blk << (lay.tb - 1)) + p];
                        sums[0] += w * a;
                        sums[1] += w * c;
                    }
                }
                sums
            })
        })
        .reduce(|| [zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
}

/// A dense round on a stored table (rows of 2^cvars positions of (E, O), position-major): `src`'s rows (2q, 2q + 1)
/// bound at x into row q of the returned table, and the two Gruen sums of the round that binds its lowest row bit,
/// Σ eq_r[p]·eq_c[c′]·(E₀·O₀, (E₀ + E₁)·(O₀ + O₁)) over its row pairs (2p, 2p + 1). One read of `src`, one write of
/// the half-size table.
pub(super) fn fold_message(src: &[u128], x: K, cvars: usize, eq_r: &[K], eq_c: &[K]) -> ([K; 2], Vec<u128>) {
    let row = 2usize << cvars;
    let pairs = eq_r.len();
    assert!(eq_c.len() == 1 << cvars && src.len() == 4 * pairs * row);
    let cc = 1usize << cvars;
    let mut tile = cc.min(SUM_VALUES / 4);
    while pairs * (cc / tile) < 4 * rayon::current_num_threads() && tile > MIN_TILE.min(cc) {
        tile /= 2;
    }
    let tiles = cc / tile;
    let stream = crate::subprotocols::sumcheck::streams(src.len() / 2);
    let mut sums = [zero(); 2];
    let out = table(src.len() / 2, |out| {
        sums = (0..pairs * tiles)
            .into_par_iter()
            .map(|i| {
                let (p, c0) = (i / tiles, (i % tiles) * tile);
                let seg = |q: usize| &src[q * row + 2 * c0..q * row + 2 * (c0 + tile)];
                with_scratch(4 * tile, |sc| {
                    let (d0, d1) = sc.split_at_mut(2 * tile);
                    super::kernels::fold_into(seg(4 * p), seg(4 * p + 1), x, d0);
                    super::kernels::fold_into(seg(4 * p + 2), seg(4 * p + 3), x, d1);
                    // SAFETY: rows 2p and 2p + 1 of the table, positions c0 .. c0 + tile, belong to this task alone.
                    unsafe {
                        write_rows(out.ptr().add(2 * p * row + 2 * c0), d0, stream);
                        write_rows(out.ptr().add((2 * p + 1) * row + 2 * c0), d1, stream);
                    }
                    if stream {
                        crate::field::simd::stream_fence();
                    }
                    let [a, c] = super::kernels::pair_sums_rows(d0, d1, &eq_c[c0..c0 + tile]);
                    [eq_r[p] * a, eq_r[p] * c]
                })
            })
            .reduce(|| [zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
    });
    (sums, out)
}

/// An output table shared by the tasks of a pass (each writes its own rows and columns): the store passes here and
/// [`super::forest`]'s forward pass.
#[derive(Clone, Copy)]
pub(super) struct Shared(pub(super) *mut u128);
// SAFETY: the tasks write disjoint ranges.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// The pointer (a method, so closures capture the Sync wrapper, not its field).
    #[inline(always)]
    pub(super) fn ptr(self) -> *mut u128 {
        self.0
    }
}
