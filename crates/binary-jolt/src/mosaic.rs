//! Mosaic lift and batching (README 7.1-7.2) and the packed committed polynomial P (README 4.3),
//! i.e. the frontend side of the PCS seam. the base protocol: Mosaic's claim G~(r_G) = v_G is the PCS claim
//! itself (README 7.3, an Akita word claim of width 1); there is no ring switch.
//!
//! G has n+8 variables; component c (width 2^k) sits at G index base_c T + b + 2^k u, PI at
//! 232 T + (b + 64 w) (the RV64IMAC protocol; 236 T in the base protocol through BitZ). P(v) = sum_j beta_j G(j || v), v in {0,1}^(n+1), packs 128 bits per word:
//! G index 128 w + j is bit j of word w, so G's 7 low variables select the bit and its n+1 high
//! variables the word, little-endian (the variable order of Akita's width-1 word claim).

use crate::circuit::Circuit;
use crate::columns::{Component, GLayout};
use crate::eq::{eq_eval, eq_table, eq_table_par};
use crate::exec::TraceColumns;
use crate::protocol::*;
use crate::simd::{Mul, Wide, V};
use crate::twist::WordFold;
use crate::witness::{transpose64, Planes};
use rayon::prelude::*;

pub const LO: usize = 7;
const G_LOW: u32 = 1; // loss 2
const G_HIGH: u32 = 1; // loss 2

/// G variables for T = 2^n without an M table (the base protocol; tests).
pub fn g_vars(n: usize) -> usize {
    n + crate::columns::G_LOG_PER_CYCLE
}

/// The lift of a committed claim to G (README 7.1, rv64m.md M12): z = x || s, with s the Boolean
/// suffix of the component's base.
pub fn lift(c: &Claim, lay: &GLayout) -> Vec<K> {
    let Poly::Committed(comp) = c.poly else { panic!("lift of a virtual claim") };
    let (base, size) = lay.of(comp);
    assert_eq!(c.point.len(), size, "{comp:?} claim arity");
    let mut z = c.point.clone();
    z.extend(bits_point(base >> size, lay.n_g - size));
    z
}

// ---------------------------------------------------------------------------------------------
// Packing (README 4.3)
// ---------------------------------------------------------------------------------------------

/// The bits of block `zb..zb + width` of `planes`, row-major (bit f of row u at f + width u), into
/// `region` (128-bit words; width a power of two <= 64 dividing 128, region covering every row).
fn pack_block(planes: &Planes, zb: usize, width: usize, region: &mut [u128]) {
    assert!(width.is_power_of_two() && width <= 64 && region.len() * 128 == planes.words * 64 * width);
    let per_word = 128 / width;
    // Committed blocks are stored columns (also in compact planes): read their slots in place.
    let sb = planes.stored_range(zb, width);
    if width == 1 {
        region.par_iter_mut().enumerate().for_each(|(w, out)| {
            *out = planes.stored_chunk(2 * w)[sb] as u128 | ((planes.stored_chunk(2 * w + 1)[sb] as u128) << 64);
        });
        return;
    }
    let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    region.par_chunks_mut(64 * width / 128).enumerate().for_each(|(chunk, out)| {
        let cw = planes.stored_chunk(chunk);
        let mut m = [0u64; 64];
        for (i, mi) in m.iter_mut().enumerate().take(width) {
            *mi = cw[sb + i];
        }
        transpose64(&mut m);
        out.iter_mut().for_each(|o| *o = 0);
        for (u, &row) in m.iter().enumerate() {
            out[u / per_word] |= ((row & mask) as u128) << ((u % per_word) * width);
        }
    });
}

/// Pack G without a pair table ([`pack_with_pairs`] with none).
pub fn pack(lay: &GLayout, circ: &Circuit, planes: &Planes, trace: &TraceColumns, mcirc: &Circuit, mplanes: &Planes, private: &[u64; 16]) -> Vec<u128> {
    pack_with_pairs(lay, circ, planes, trace, mcirc, mplanes, None, private)
}

/// The pair table's τ′ bits (P.T, bitz.md M16) into its region: block p.T of the pair planes.
fn pack_pairs(lay: &GLayout, pplanes: Option<&Planes>, region: &mut [u128]) {
    let pl = pplanes.expect("a layout with P.T needs the pair-table planes");
    assert_eq!(pl.words * 64, 1 << lay.lp);
    let c = Circuit::pair_table();
    let blk = c.blocks.iter().find(|b| Some(b.name.as_str()) == Component::PT.z_block()).expect("p.T");
    pack_block(pl, blk.base, blk.size, region);
}

/// Pack G into 2^(n_G - 7) words of 128 bits (README 4.3, rv64m.md M12, bitz.md M16): the CPU components
/// from the CPU planes and the per-cycle increments, the M components from the M-table planes, the
/// pair table's P.T from its planes, and the private window (16 words).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[allow(clippy::too_many_arguments)]
pub fn pack_with_pairs(lay: &GLayout, circ: &Circuit, planes: &Planes, trace: &TraceColumns, mcirc: &Circuit, mplanes: &Planes, pplanes: Option<&Planes>, private: &[u64; 16]) -> Vec<u128> {
    let (n, l) = (lay.n, lay.l);
    let t = 1usize << n;
    assert_eq!(trace.len(), t);
    assert_eq!(planes.words * 64, t);
    assert_eq!(mplanes.words * 64, if l == crate::mtable::NO_TABLE { 0 } else { 1 << l });
    let mut words = par_zeros_u128(1 << (lay.n_g - LO));
    // Regions are disjoint and placed in order; split them off one by one.
    let mut rest: &mut [u128] = &mut words;
    let mut at = 0usize;
    for &(comp, base, size) in &lay.placed {
        let (start, len) = (base / 128, ((1usize << size) / 128).max(1));
        let (_, tail) = rest.split_at_mut(start - at);
        let (region, tail) = tail.split_at_mut(len);
        rest = tail;
        at = start + len;
        let width = 1usize << comp.log_width();
        match comp {
            Component::IncReg | Component::IncRam => {
                region.par_iter_mut().enumerate().for_each(|(w, out)| {
                    let inc = if comp == Component::IncReg { &trace.inc_reg } else { &trace.inc_ram };
                    let (x, y) = (inc[2 * w], inc[2 * w + 1]);
                    *out = x as u128 | ((y as u128) << 64);
                });
            }
            Component::Pi => {
                // 1024 bits at PI's base: bit b + 64 w = bit b of private word w.
                for (w, &v) in private.iter().enumerate() {
                    region[w / 2] |= (v as u128) << (64 * (w % 2));
                }
            }
            Component::PT => pack_pairs(lay, pplanes, region),
            c => {
                let (pl, cc) = if c.is_m() { (mplanes, mcirc) } else { (planes, circ) };
                let blk = cc.blocks.iter().find(|b| Some(b.name.as_str()) == c.z_block()).expect("block");
                assert_eq!(blk.size, width);
                pack_block(pl, blk.base, width, region);
            }
        }
    }
    words
}

/// Pack the kind-1 G (jolt.md J10.2, `GLayout::kind1`) into 2^(n_G - 7) words of 128 bits: the RV64IMAC protocol's components as
/// [`pack_with_pairs`] packs them (the CPU components from the kind-1 planes, Inc_reg and Inc_ram from the per-cycle
/// increments, M from the M-table planes, P.T from the pair planes), D.pc_hi from the kind-1 circuit's
/// `direct.state.pc_hi` block (w_hi columns), U from the untrusted-advice words (U(o ‖ j) = bit o of word j, 64 bits per
/// row: `u` holds 2^(d_U - 3) words), and no PI. Each component at its layout base; G is zero elsewhere.
#[allow(clippy::too_many_arguments)]
pub fn pack_kind1(
    lay: &GLayout,
    circ: &Circuit,
    planes: &Planes,
    inc_reg: &[u64],
    inc_ram: &[u64],
    mcirc: &Circuit,
    mplanes: &Planes,
    pplanes: Option<&Planes>,
    u: Option<&[u64]>,
) -> Vec<u128> {
    let (n, l) = (lay.n, lay.l);
    let t = 1usize << n;
    assert_eq!((inc_reg.len(), inc_ram.len()), (t, t), "one increment per cycle");
    assert_eq!(planes.words * 64, t);
    assert_eq!(mplanes.words * 64, if l == crate::mtable::NO_TABLE { 0 } else { 1 << l });
    let mut words = par_zeros_u128(1 << (lay.n_g - LO));
    let mut rest: &mut [u128] = &mut words;
    let mut at = 0usize;
    for &(comp, base, size) in &lay.placed {
        let (start, len) = (base / 128, ((1usize << size) / 128).max(1));
        let (_, tail) = rest.split_at_mut(start - at);
        let (region, tail) = tail.split_at_mut(len);
        rest = tail;
        at = start + len;
        let width = 1usize << comp.log_width();
        match comp {
            Component::IncReg | Component::IncRam => {
                let inc = if comp == Component::IncReg { inc_reg } else { inc_ram };
                region.par_iter_mut().enumerate().for_each(|(w, out)| *out = inc[2 * w] as u128 | ((inc[2 * w + 1] as u128) << 64));
            }
            Component::U => {
                let u = u.expect("a layout with U needs the untrusted-advice words");
                assert_eq!(u.len() * 64, 1 << size, "U holds 2^(d_U - 3) words of 64 bits");
                for (j, &word) in u.iter().enumerate() {
                    region[j / 2] |= (word as u128) << (64 * (j % 2));
                }
            }
            Component::PT => pack_pairs(lay, pplanes, region),
            Component::PcHi(_) => {
                let blk = circ.blocks.iter().find(|b| b.name == "direct.state.pc_hi").expect("the kind-1 circuit's D.pc_hi block");
                assert_eq!(blk.size, width, "D.pc_hi's width");
                pack_block(planes, blk.base, width, region);
            }
            Component::Pi => unreachable!("kind 1 has no PI"),
            c => {
                let (pl, cc) = if c.is_m() { (mplanes, mcirc) } else { (planes, circ) };
                let blk = cc.blocks.iter().find(|b| Some(b.name.as_str()) == c.z_block()).expect("block");
                assert_eq!(blk.size, width);
                pack_block(pl, blk.base, width, region);
            }
        }
    }
    words
}

/// `pack_with_pairs` with the CPU-plane components packed in one pass over the CPU planes: a task
/// reads 64 chunks of plane words once (they stay in cache) and packs every component's rows of
/// them, writing each component's part with non-temporal stores, instead of one pass over the
/// planes per component.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[allow(clippy::too_many_arguments)]
pub fn pack_with_pairs(lay: &GLayout, circ: &Circuit, planes: &Planes, trace: &TraceColumns, mcirc: &Circuit, mplanes: &Planes, pplanes: Option<&Planes>, private: &[u64; 16]) -> Vec<u128> {
    let (n, l) = (lay.n, lay.l);
    let t = 1usize << n;
    assert_eq!(trace.len(), t);
    assert_eq!(planes.words * 64, t);
    assert_eq!(mplanes.words * 64, if l == crate::mtable::NO_TABLE { 0 } else { 1 << l });
    let mut words = par_zeros_u128(1 << (lay.n_g - LO));
    // CPU-plane components: (stored slot, width, region start as an address), packed after the loop.
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    // The IncReg and IncRam regions (addresses), packed after the loop in one pass over the trace columns.
    let mut incs: [Option<usize>; 2] = [None, None];
    // Regions are disjoint and placed in order; split them off one by one.
    let mut rest: &mut [u128] = &mut words;
    let mut at = 0usize;
    for &(comp, base, size) in &lay.placed {
        let (start, len) = (base / 128, ((1usize << size) / 128).max(1));
        let (_, tail) = rest.split_at_mut(start - at);
        let (region, tail) = tail.split_at_mut(len);
        rest = tail;
        at = start + len;
        let width = 1usize << comp.log_width();
        match comp {
            Component::IncReg | Component::IncRam => {
                assert_eq!(region.len(), t / 2);
                incs[(comp == Component::IncRam) as usize] = Some(region.as_mut_ptr() as usize);
            }
            Component::Pi => {
                // 1024 bits at PI's base: bit b + 64 w = bit b of private word w.
                for (w, &v) in private.iter().enumerate() {
                    region[w / 2] |= (v as u128) << (64 * (w % 2));
                }
            }
            Component::PT => pack_pairs(lay, pplanes, region),
            c => {
                let (pl, cc) = if c.is_m() { (mplanes, mcirc) } else { (planes, circ) };
                let blk = cc.blocks.iter().find(|b| Some(b.name.as_str()) == c.z_block()).expect("block");
                assert_eq!(blk.size, width);
                if c.is_m() {
                    pack_block(pl, blk.base, width, region);
                } else {
                    assert!(width.is_power_of_two() && width <= 64 && region.len() * 128 == planes.words * 64 * width);
                    // The block's stored slots (committed blocks are stored in compact planes).
                    jobs.push((planes.stored_range(blk.base, width), width, region.as_mut_ptr() as usize));
                }
            }
        }
    }
    // Both increment components in one pass over the two increment columns.
    const WORDS: usize = 1 << 10;
    (0..(t / 2).div_ceil(WORDS)).into_par_iter().for_each(|k| {
        let (w0, w1) = (k * WORDS, ((k + 1) * WORDS).min(t / 2));
        let mut buf = [[0u128; WORDS]; 2];
        for w in w0..w1 {
            let (reg, ram) = (&trace.inc_reg[2 * w..2 * w + 2], &trace.inc_ram[2 * w..2 * w + 2]);
            buf[0][w - w0] = reg[0] as u128 | (reg[1] as u128) << 64;
            buf[1][w - w0] = ram[0] as u128 | (ram[1] as u128) << 64;
        }
        for (dst, b) in incs.iter().zip(&buf) {
            if let Some(dst) = *dst {
                // SAFETY: words w0 .. w1 of the region (t / 2 words) belong to this task.
                unsafe { crate::simd::stream_copy((dst as *mut u128).add(w0), b.as_ptr(), w1 - w0) };
            }
        }
        crate::simd::stream_fence();
    });
    const GROUP: usize = 64;
    (0..planes.words.div_ceil(GROUP)).into_par_iter().for_each(|g| {
        let (c0, c1) = (g * GROUP, ((g + 1) * GROUP).min(planes.words));
        let mut buf = [0u128; GROUP * 32];
        for &(zb, width, dst) in &jobs {
            let dst = dst as *mut u128;
            if width == 1 {
                // Chunks 2i, 2i + 1 make word i.
                let w0 = c0 / 2;
                for (k, o) in buf[..(c1 - c0).div_ceil(2)].iter_mut().enumerate() {
                    let c = c0 + 2 * k;
                    let hi = if c + 1 < c1 { planes.stored_chunk(c + 1)[zb] } else { 0 };
                    *o = planes.stored_chunk(c)[zb] as u128 | (hi as u128) << 64;
                }
                // SAFETY: the words of chunks c0 .. c1 lie in this component's region and belong
                // to this task (GROUP is even).
                unsafe { crate::simd::stream_copy(dst.add(w0), buf.as_ptr(), (c1 - c0).div_ceil(2)) };
                continue;
            }
            let (per_word, per_chunk) = (128 / width, width / 2);
            let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
            for c in c0..c1 {
                let cw = planes.stored_chunk(c);
                let mut m = [0u64; 64];
                m[..width].copy_from_slice(&cw[zb..zb + width]);
                transpose64(&mut m);
                let out = &mut buf[(c - c0) * per_chunk..(c - c0 + 1) * per_chunk];
                out.iter_mut().for_each(|o| *o = 0);
                for (u, &row) in m.iter().enumerate() {
                    out[u / per_word] |= ((row & mask) as u128) << ((u % per_word) * width);
                }
            }
            // SAFETY: words c0 per_chunk .. c1 per_chunk of the region belong to this task.
            unsafe { crate::simd::stream_copy(dst.add(c0 * per_chunk), buf.as_ptr(), (c1 - c0) * per_chunk) };
        }
        crate::simd::stream_fence();
    });
    words
}

#[cfg(not(target_arch = "x86_64"))]
fn par_zeros_u128(len: usize) -> Vec<u128> {
    crate::pool::reserve(len * 16);
    let mut v = Vec::with_capacity(len);
    v.par_extend(rayon::iter::repeat_n(0u128, len));
    v
}

/// Zeroed pages from the allocator: the regions are then written once, by the packing tasks,
/// instead of after a pass of zero stores (memory bandwidth bounds the x86 prover).
#[cfg(target_arch = "x86_64")]
fn par_zeros_u128(len: usize) -> Vec<u128> {
    crate::pool::reserve(len * 16);
    vec![0u128; len]
}

/// Dense G as K values (test oracle only; 2^(n+8) entries).
pub fn dense_g(words: &[u128]) -> Vec<K> {
    let mut g = Vec::with_capacity(words.len() * 128);
    for &w in words {
        for j in 0..128 {
            g.push(K::from_raw((w >> j) & 1));
        }
    }
    g
}

// ---------------------------------------------------------------------------------------------
// Mosaic batching (README 7.2)
// ---------------------------------------------------------------------------------------------

/// Claims grouped by their high point z[7..]: the region of words where the Boolean suffix of
/// the high point matches, and eq over the remaining high coordinates.
struct Group {
    hi: Vec<K>,
    members: Vec<usize>,
    /// Region start (word) and log size.
    start: usize,
    log_size: usize,
}

fn is_bool(x: K) -> Option<usize> {
    if x == zero() {
        Some(0)
    } else if x == one() {
        Some(1)
    } else {
        None
    }
}

fn groups(z: &[Vec<K>], hv: usize) -> Vec<Group> {
    let mut out: Vec<Group> = Vec::new();
    for (i, zi) in z.iter().enumerate() {
        let hi = &zi[LO..];
        if let Some(g) = out.iter_mut().find(|g| g.hi.as_slice() == hi) {
            g.members.push(i);
            continue;
        }
        // Longest Boolean suffix.
        let mut m = 0;
        let mut val = 0usize;
        while m < hv {
            match is_bool(hi[hv - 1 - m]) {
                Some(b) => {
                    val |= b << (hv - 1 - m);
                    m += 1;
                }
                None => break,
            }
        }
        let log_size = hv - m;
        out.push(Group { hi: hi.to_vec(), members: vec![i], start: val, log_size });
    }
    out
}

/// sum_x w_x bit_x(v) for 128-bit words v and 128 weights: two unrolled 64-bit byte-table folds
/// (the sums `ByteTables::sum_bits` gives).
struct Fold128(WordFold, WordFold);

impl Fold128 {
    fn new(w: &[K]) -> Self {
        assert_eq!(w.len(), 128);
        Fold128(WordFold::new(&w[..64]), WordFold::new(&w[64..]))
    }

    #[inline(always)]
    fn fold(&self, v: u128) -> K {
        self.0.fold(v as u64) + self.1.fold((v >> 64) as u64)
    }
}

/// Subset-sum tables of `e` in groups of 8: entry m of table g is the sum of e[8g + b] over the
/// set bits b of m.
fn subset_tables(e: &[K]) -> Vec<[K; 256]> {
    e.chunks(8)
        .map(|e8| {
            let mut tab = [zero(); 256];
            for (b, &ev) in e8.iter().enumerate() {
                let step = 1usize << b;
                for m in 0..step {
                    tab[m + step] = tab[m] + ev;
                }
            }
            tab
        })
        .collect()
}

/// For 8 words w_0..w_7 of 128 bits, idx[x] = sum_b bit_x(w_b) << b (as `sumcheck::column_bytes`):
/// on AArch64 a byte transpose by zips, then an 8 x 8 bit transpose in each 64-bit lane.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn column_bytes8(w: &[u128; 8]) -> [u8; 128] {
    use std::arch::aarch64::*;
    let mut out = [0u8; 128];
    // SAFETY: NEON is baseline on AArch64; the loads read the 8 words and the stores write `out`.
    unsafe {
        let p = w.as_ptr() as *const u8;
        let v: [uint8x16_t; 8] = std::array::from_fn(|b| vld1q_u8(p.add(16 * b)));
        macro_rules! zip {
            ($a:expr, $b:expr, $z1:ident, $z2:ident, $out:ident) => {
                ($out($z1($a, $b)), $out($z2($a, $b)))
            };
        }
        // u16 lane q: bytes q of a word pair (lanes 0..7: q = 0..7, then q = 8..15).
        let (a0, a1) = zip!(v[0], v[1], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        let (a2, a3) = zip!(v[2], v[3], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        let (a4, a5) = zip!(v[4], v[5], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        let (a6, a7) = zip!(v[6], v[7], vzip1q_u8, vzip2q_u8, vreinterpretq_u16_u8);
        // u32 lane: bytes q of four words; b0..b3 cover q = 0..3, 4..7, 8..11, 12..15 of words 0..3.
        let (b0, b1) = zip!(a0, a2, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        let (b2, b3) = zip!(a1, a3, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        let (b4, b5) = zip!(a4, a6, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        let (b6, b7) = zip!(a5, a7, vzip1q_u16, vzip2q_u16, vreinterpretq_u32_u16);
        // u64 lane q: byte b = byte q of word b; c_i holds q = 2i, 2i + 1.
        let (c0, c1) = zip!(b0, b4, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let (c2, c3) = zip!(b1, b5, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let (c4, c5) = zip!(b2, b6, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let (c6, c7) = zip!(b3, b7, vzip1q_u32, vzip2q_u32, vreinterpretq_u64_u32);
        let o = out.as_mut_ptr();
        for (i, mut x) in [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate() {
            macro_rules! stage {
                ($j:literal, $m:expr) => {{
                    let t = vandq_u64(veorq_u64(x, vshrq_n_u64::<$j>(x)), vdupq_n_u64($m));
                    x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<$j>(t)));
                }};
            }
            stage!(7, 0x00AA_00AA_00AA_00AA);
            stage!(14, 0x0000_CCCC_0000_CCCC);
            stage!(28, 0x0000_0000_F0F0_F0F0);
            vst1q_u8(o.add(16 * i), vreinterpretq_u8_u64(x));
        }
    }
    out
}

/// On x86-64 with AVX-512 VBMI and GFNI: a two-source byte permutation gathers byte q of the
/// eight words into 64-bit lane q (word b in byte 7 - b), and GF2P8AFFINEQB with that lane as
/// the matrix transposes it: byte j of lane q gets bit j of byte q of every word (as
/// `witness::transpose64`'s steps 1 and 2).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
#[inline(always)]
fn column_bytes8(w: &[u128; 8]) -> [u8; 128] {
    use std::arch::x86_64::*;
    /// Output byte o of half h (lane q = 8h + o / 8, byte 7 - b) from input byte 16 b + q.
    const fn index(h: usize) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut o = 0;
        while o < 64 {
            t[o] = (16 * (7 - o % 8) + 8 * h + o / 8) as u8;
            o += 1;
        }
        t
    }
    const LO: [u8; 64] = index(0);
    const HI: [u8; 64] = index(1);
    let mut out = [0u8; 128];
    // SAFETY: the cfg guarantees AVX-512F/BW/VBMI and GFNI; the loads read the 128 bytes of `w`
    // and the stores write the 128 bytes of `out`.
    unsafe {
        let p = w.as_ptr() as *const __m512i;
        let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
        let unit = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
        let o = out.as_mut_ptr() as *mut __m512i;
        for (h, idx) in [LO, HI].iter().enumerate() {
            let q = _mm512_permutex2var_epi8(a, _mm512_loadu_si512(idx.as_ptr() as *const _), b);
            _mm512_storeu_si512(o.add(h), _mm512_gf2p8affine_epi64_epi8::<0>(unit, q));
        }
    }
    out
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))))]
#[inline(always)]
fn column_bytes8(w: &[u128; 8]) -> [u8; 128] {
    crate::sumcheck::column_bytes(w)
}

/// Low eq variables of the column sums: their byte tables (2^v / 8 tables of 4 KB per point) stay
/// cache resident, at one multiplication per column, parity and 2^(v+1) words.
const COLUMN_LO_VARS: usize = 8;

/// Column sums of one region by word parity, for several eq points at once: for each h in `hs`,
/// (E, O) with E(x) = sum_j eq(h, j) bit_x(P(2j)) and O(x) = sum_j eq(h, j) bit_x(P(2j + 1)) over
/// the 2^len(h) word pairs j of `words`. eq is split into a low part (`COLUMN_LO_VARS`: byte
/// tables over 8-pair chunks, shared by both parities) and a high part (one multiplication per
/// block, column and parity); the column bytes of each chunk are computed once for all points.
/// Padding-aware: the words from `tail` on all equal the last one (a halted tail's constant run,
/// `region_tail`); the blocks inside it are not read and add their eq mass times its bits.
fn weighted_pairs(words: &[u128], hs: &[&[K]], tail: usize) -> Vec<([K; 128], [K; 128])> {
    let vars = hs[0].len();
    assert!(words.len() == 2 << vars && hs.iter().all(|h| h.len() == vars));
    let np = hs.len();
    let lo_vars = vars.min(COLUMN_LO_VARS);
    let tabs: Vec<Vec<[K; 256]>> = hs.iter().map(|h| subset_tables(&eq_table(&h[..lo_vars]))).collect();
    let e_hi: Vec<Vec<K>> = hs.iter().map(|h| eq_table_par(&h[lo_vars..])).collect();
    let blk: usize = 2 << lo_vars;
    let (blocks, live) = (words.len() / blk, tail.div_ceil(blk));
    // Accumulators (point, parity, column) live on the heap: rayon moves fold states through its
    // recursion.
    let init = || (vec![zero(); 256 * np], vec![zero(); 256 * np]);
    let (mut acc, _) = words[..live * blk]
        .par_chunks(blk)
        .enumerate()
        .with_min_len(8)
        .fold(init, |(mut acc, mut inner), (b, ws)| {
            inner.fill(zero());
            for (ci, w16) in ws.chunks(16).enumerate() {
                let (mut ev, mut od) = ([0u128; 8], [0u128; 8]);
                for (k, p) in w16.chunks_exact(2).enumerate() {
                    (ev[k], od[k]) = (p[0], p[1]);
                }
                let (xe, xo) = (column_bytes8(&ev), column_bytes8(&od));
                for (t, inn) in tabs.iter().zip(inner.chunks_exact_mut(256)) {
                    let tab = &t[ci];
                    let (ie, io) = inn.split_at_mut(128);
                    for x in 0..128 {
                        ie[x] += tab[xe[x] as usize];
                        io[x] += tab[xo[x] as usize];
                    }
                }
            }
            for ((eh, inn), a) in e_hi.iter().zip(inner.chunks_exact(256)).zip(acc.chunks_exact_mut(256)) {
                for (ax, &ix) in a.iter_mut().zip(inn) {
                    *ax += eh[b] * ix;
                }
            }
            (acc, inner)
        })
        .reduce(init, |(mut a, i), (b, _)| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            (a, i)
        });
    if live < blocks {
        let last = words[words.len() - 1];
        for (eh, a) in e_hi.iter().zip(acc.chunks_exact_mut(256)) {
            let mass = crate::eq::hole_mass(eh, live..blocks);
            for x in (0..128).filter(|&x| last >> x & 1 == 1) {
                a[x] += mass;
                a[128 + x] += mass;
            }
        }
    }
    acc.chunks_exact(256)
        .map(|a| (std::array::from_fn(|x| a[x]), std::array::from_fn(|x| a[128 + x])))
        .collect()
}

/// Column sums of a group's region with e(v) = eq(hi, v - start): `all`(x) = sum_v e(v) bit_x(P(v))
/// (the low rounds' table); its even-word part; and the sum over word pairs j of
/// (e(2j) + e(2j+1)) bit_x(P(2j) + P(2j+1)). The last two give the first high round's message.
struct RegionCols {
    all: [K; 128],
    even: [K; 128],
    pairs: [K; 128],
}

/// Padding-aware: the start of the run of words equal to the last one that ends `words` (a component
/// region's halted tail: the tail row's bits repeated), found from the end in parallel blocks, so
/// the work follows the run; `words.len()` with the padding-aware passes off. A data check.
fn region_tail(words: &[u128]) -> usize {
    let n = words.len();
    if n == 0 || crate::witness::dense_passes() {
        return n;
    }
    let last = words[n - 1];
    crate::eq::run_start(n, |i| words[i] == last)
}

/// Padding-aware: each placed component's word range (start, end) of G and the start of its
/// constant tail (`region_tail`; `end` without one).
fn region_tails(words: &[u128], lay: &GLayout) -> Vec<(usize, usize, usize)> {
    lay.placed
        .iter()
        .map(|&(_, base, size)| {
            let (s, e) = (base / 128, base / 128 + ((1usize << size) / 128).max(1));
            (s, e, s + region_tail(&words[s..e]))
        })
        .collect()
}

/// The column sums of every group, one pass per distinct region.
fn region_columns(words: &[u128], gs: &[Group], tails: &[(usize, usize, usize)]) -> Vec<RegionCols> {
    let mut out: Vec<Option<RegionCols>> = gs.iter().map(|_| None).collect();
    let bits = |w: u128| -> [K; 128] { std::array::from_fn(|x| K::from_raw((w >> x) & 1)) };
    for (i, g) in gs.iter().enumerate() {
        if out[i].is_some() {
            continue;
        }
        if g.log_size == 0 {
            let w = words[g.start];
            let even = if g.start % 2 == 0 { bits(w) } else { [zero(); 128] };
            out[i] = Some(RegionCols { all: bits(w), even, pairs: bits(w ^ words[g.start ^ 1]) });
            continue;
        }
        // e(start + 2j + b) = eq(h0, b) eq(hi[1..], j); e(2j) + e(2j + 1) = eq(hi[1..], j).
        let same: Vec<usize> = (i..gs.len()).filter(|&k| gs[k].start == g.start && gs[k].log_size == g.log_size).collect();
        let hs: Vec<&[K]> = same.iter().map(|&k| &gs[k].hi[1..g.log_size]).collect();
        let (a, b) = (g.start, g.start + (1 << g.log_size));
        let region = &words[a..b];
        // A group's range that ends where a component's does shares its tail; any other is scanned.
        let tail = match tails.iter().find(|&&(s, e, _)| s <= a && b == e) {
            Some(&(_, _, t)) => t.max(a) - a,
            None => region_tail(region),
        };
        let sums = weighted_pairs(region, &hs, tail);
        for (&k, (e, o)) in same.iter().zip(sums) {
            let h0 = gs[k].hi[0];
            out[k] = Some(RegionCols {
                all: std::array::from_fn(|x| (one() + h0) * e[x] + h0 * o[x]),
                even: e.map(|v| (one() + h0) * v),
                pairs: std::array::from_fn(|x| e[x] + o[x]),
            });
        }
    }
    out.into_iter().map(|c| c.expect("every group")).collect()
}

/// W[v] += c eq(h, v) over the region (split eq, one multiplication per word). Padding-aware: the
/// region starts at position `at` of W, and the blocks inside `holes` (positions of W) are not
/// written (W there has closed forms, [`WTerm`]).
fn accumulate_weight(w: &mut [K], h: &[K], c: K, at: usize, holes: &[std::ops::Range<usize>]) {
    let lo_vars = h.len().min(8);
    let e_lo = eq_table(&h[..lo_vars]);
    let e_hi = eq_table_par(&h[lo_vars..]);
    let blk = e_lo.len();
    w.par_chunks_mut(blk).zip(e_hi.par_iter()).enumerate().for_each(|(b, (chunk, &eh))| {
        let (lo, hi) = (at + b * blk, at + b * blk + chunk.len());
        if holes.iter().any(|x| x.start <= lo && hi <= x.end) {
            return;
        }
        let s = c * eh;
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        let done = {
            // Four entries per ZMM product.
            use crate::simd::{Mul, Mul4, V4};
            let m = Mul4::splat(&Mul::new(s));
            let n4 = chunk.len().min(e_lo.len()) & !3;
            let (xp, ep) = (chunk.as_mut_ptr() as *mut u128, e_lo.as_ptr() as *const u128);
            for i in (0..n4).step_by(4) {
                // SAFETY: i + 4 <= chunk.len(), e_lo.len(); K is a 16-byte u128 wrapper.
                unsafe { V4::load(xp.add(i)).add(m.mul(V4::load(ep.add(i)))).store(xp.add(i)) };
            }
            n4
        };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        let done = 0;
        for (x, &el) in chunk.iter_mut().zip(&e_lo).skip(done) {
            *x += s * el;
        }
    });
}

/// One group's part of Mosaic's weight table W, in closed form: c eq(tau, x - base) for the
/// positions x in [base, base + 2^len(tau)) (a single position when tau is empty).
#[derive(Clone, Debug)]
struct WTerm {
    c: K,
    tau: Vec<K>,
    base: usize,
}

impl WTerm {
    fn len(&self) -> usize {
        1 << self.tau.len()
    }

    fn at(&self, x: usize) -> K {
        if x < self.base || x >= self.base + self.len() {
            return zero();
        }
        self.c * crate::eq::eq_at(&self.tau, x - self.base)
    }

    /// The sum of the even positions x in [a, b) (a, b even) of the term.
    fn even_sum(&self, a: usize, b: usize) -> K {
        let (lo, hi) = (a.max(self.base), b.min(self.base + self.len()));
        if lo >= hi {
            return zero();
        }
        if self.tau.is_empty() {
            return if self.base.is_multiple_of(2) { self.c } else { zero() };
        }
        // base is even (the range is aligned to its length >= 2): the even x are the pairs
        // q = (x - base) / 2 of tau[1..], each weighted 1 + tau_0.
        let (q0, q1) = ((lo - self.base).div_ceil(2), (hi - self.base).div_ceil(2));
        let mass = crate::eq::eq_suffix_mass(&self.tau[1..], q0) + crate::eq::eq_suffix_mass(&self.tau[1..], q1);
        self.c * (one() + self.tau[0]) * mass
    }

    /// Bind the low variable of the positions at r.
    fn bind(&mut self, r: K) {
        if self.tau.is_empty() {
            self.c *= if self.base.is_multiple_of(2) { one() + r } else { r };
        } else {
            self.c *= eq1(self.tau[0], r);
            self.tau.remove(0);
        }
        self.base /= 2;
    }
}

/// Mosaic's high rounds (`product_rounds_after` on W and P') with holes: the positions of each
/// hole hold P' = its constant (a component's halted tail) and W = the sum of `terms` there, and
/// are not read: a pass folds the positions outside the holes and adds each hole's pairs as its
/// constant times the even sum of W (nothing to c2: equal P' pairs). Before each pass a hole
/// stores its edges so that it starts and ends at a multiple of 4 (whole output pairs); once
/// the tables are short, the holes are stored and the dense rounds finish. The same field
/// elements as the dense rounds.
#[allow(clippy::too_many_arguments)]
fn product_rounds_holes<P: ProverTr + ?Sized>(
    tr: &mut P,
    mut w: Vec<K>,
    mut pl: Vec<K>,
    msg: (K, K),
    mut claim: K,
    grind: u32,
    point: &mut Vec<K>,
    mut holes: Vec<(std::ops::Range<usize>, K)>,
    mut terms: Vec<WTerm>,
) -> (K, K, K) {
    let mut len = w.len();
    assert!(len.is_power_of_two() && pl.len() == len);
    let w_at = |terms: &[WTerm], x: usize| terms.iter().fold(zero(), |a, t| a + t.at(x));
    let (mut c0, mut c2) = msg;
    // Store a hole's positions [a, b) (W from the terms, P' its constant).
    let store = |w: &mut [K], pl: &mut [K], terms: &[WTerm], range: std::ops::Range<usize>, p: K| {
        for x in range {
            w[x] = w_at(terms, x);
            pl[x] = p;
        }
    };
    // Tests switch to the dense rounds later, so that short tables exercise the holes too.
    const DENSE_BELOW: usize = if cfg!(test) { 16 } else { 1 << 10 };
    let mut spare = (Vec::new(), Vec::new());
    loop {
        if len <= DENSE_BELOW || holes.is_empty() {
            for (h, p) in std::mem::take(&mut holes) {
                store(&mut w, &mut pl, &terms, h, p);
            }
            w.truncate(len);
            pl.truncate(len);
            drop(spare);
            return product_rounds_after(tr, w, pl, (c0, c2), claim, grind, point, false);
        }
        // Holes start and end at multiples of 4 (whole output pairs); their edges are stored.
        holes = holes
            .into_iter()
            .filter_map(|(h, p)| {
                let (a, b) = (h.start.next_multiple_of(4), h.end / 4 * 4);
                if a >= b {
                    store(&mut w, &mut pl, &terms, h, p);
                    None
                } else {
                    store(&mut w, &mut pl, &terms, h.start..a, p);
                    store(&mut w, &mut pl, &terms, b..h.end, p);
                    Some((a..b, p))
                }
            })
            .collect();
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        let half = len / 2;
        crate::eq::reuse(&mut spare.0, half);
        crate::eq::reuse(&mut spare.1, half);
        (c0, c2) = (zero(), zero());
        // The positions outside the holes, folded with the next message.
        let mut at = 0;
        for end in holes.iter().map(|(h, _)| h.start).chain([len]) {
            if end > at {
                let (x0, x2) = fold_msg(&w[at..end], &pl[at..end], &mut spare.0[at / 2..end / 2], &mut spare.1[at / 2..end / 2], r);
                c0 += x0;
                c2 += x2;
            }
            at = holes.iter().find(|(h, _)| h.start == end).map_or(len, |(h, _)| h.end);
        }
        for t in terms.iter_mut() {
            t.bind(r);
        }
        for (h, p) in holes.iter_mut() {
            *h = h.start / 2..h.end / 2;
            c0 += *p * terms.iter().fold(zero(), |a, t| a + t.even_sum(h.start, h.end));
        }
        std::mem::swap(&mut w, &mut spare.0);
        std::mem::swap(&mut pl, &mut spare.1);
        w.truncate(half);
        pl.truncate(half);
        len = half;
    }
}

// ---------------------------------------------------------------------------------------------
// Degree-2 product rounds (Mosaic, Next, Shout)
// ---------------------------------------------------------------------------------------------

// Per-task sums of products are added unreduced in registers (`simd::Wide`); tasks merge reduced.
type Acc2 = (K, K);

fn acc2() -> Acc2 {
    (zero(), zero())
}

fn merge2((a, b): Acc2, (c, d): Acc2) -> Acc2 {
    (a + c, b + d)
}

/// Pairs per parallel task in a pass over `items` pairs (even).
fn pair_chunk(items: usize) -> usize {
    2 * (items / 2).div_ceil(rayon::current_num_threads() * 8).max(256)
}

/// Bind the low variable of a and b at r into oa, ob (half length, even) and return the next
/// round's (c0, c2) of sum a b from the bound pairs.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
fn fold_msg(a: &[K], b: &[K], oa: &mut [K], ob: &mut [K], r: K) -> (K, K) {
    let half = oa.len();
    debug_assert!(half >= 2 && half % 2 == 0 && a.len() == 2 * half && b.len() == a.len() && ob.len() == half);
    let c = pair_chunk(half);
    let rm = Mul::new(r);
    let (s0, s2) = oa
        .par_chunks_mut(c)
        .zip(ob.par_chunks_mut(c))
        .enumerate()
        .map(|(k, (xa, xb))| {
            let (mut s0, mut s2) = (Wide::zero(), Wide::zero());
            let base = 2 * k * c;
            for i in (0..xa.len()).step_by(2) {
                let j = base + 2 * i;
                let (a0, a1, b0, b1) = (rm.fold_at(a, j), rm.fold_at(a, j + 2), rm.fold_at(b, j), rm.fold_at(b, j + 2));
                a0.put(xa, i);
                a1.put(xa, i + 1);
                b0.put(xb, i);
                b1.put(xb, i + 1);
                s0.madd2(a0, b0);
                s2.madd2(a0.add(a1), b0.add(b1));
            }
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    (s0, s2)
}

/// `fold_msg` with four pairs per ZMM product; large tables are written with non-temporal stores
/// (the next round reads them from memory anyway).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
fn fold_msg(a: &[K], b: &[K], oa: &mut [K], ob: &mut [K], r: K) -> (K, K) {
    use crate::simd::{Mul4, Wide4, V4};
    let half = oa.len();
    debug_assert!(half >= 2 && half % 2 == 0 && a.len() == 2 * half && b.len() == a.len() && ob.len() == half);
    assert!(a.len() >= 2 * half && b.len() >= 2 * half && ob.len() >= half);
    let c = pair_chunk(half);
    let nt = crate::sumcheck::streams(half);
    let rm = Mul::new(r);
    let rm4 = Mul4::splat(&rm);
    let (s0, s2) = oa
        .par_chunks_mut(c)
        .zip(ob.par_chunks_mut(c))
        .enumerate()
        .map(|(k, (xa, xb))| {
            let base = 2 * k * c;
            // Outputs i .. i + 8 of a table (from inputs base + 2i .. + 16) and their even and odd
            // entries: the four pairs' (x0, x1).
            let fold8 = |t: &[K], o: &mut [K], i: usize| -> (V4, V4) {
                // SAFETY: base + 2i + 16 <= 2 half <= t.len() and i + 8 <= o.len() (callers);
                // K is a 16-byte u128 wrapper.
                unsafe {
                    let (p, q) = (t.as_ptr().add(base + 2 * i) as *const u128, o.as_mut_ptr().add(i) as *mut u128);
                    let (u0, u1, u2, u3) = (V4::load(p), V4::load(p.add(4)), V4::load(p.add(8)), V4::load(p.add(12)));
                    let y1 = rm4.fold(V4::evens(u0, u1), V4::odds(u0, u1));
                    let y2 = rm4.fold(V4::evens(u2, u3), V4::odds(u2, u3));
                    if nt {
                        y1.stream(q);
                        y2.stream(q.add(4));
                    } else {
                        y1.store(q);
                        y2.store(q.add(4));
                    }
                    (V4::evens(y1, y2), V4::odds(y1, y2))
                }
            };
            let n8 = xa.len() & !7;
            let (mut w0, mut w2) = (Wide4::zero(), Wide4::zero());
            for i in (0..n8).step_by(8) {
                let ((a0, a1), (b0, b1)) = (fold8(a, &mut *xa, i), fold8(b, &mut *xb, i));
                w0.madd2(a0, b0);
                w2.madd2(a0.add(a1), b0.add(b1));
            }
            let (mut s0, mut s2) = (w0.sum(), w2.sum());
            for i in (n8..xa.len()).step_by(2) {
                let j = base + 2 * i;
                let (a0, a1, b0, b1) = (rm.fold_at(a, j), rm.fold_at(a, j + 2), rm.fold_at(b, j), rm.fold_at(b, j + 2));
                a0.put(xa, i);
                a1.put(xa, i + 1);
                b0.put(xb, i);
                b1.put(xb, i + 1);
                s0.madd2(a0, b0);
                s2.madd2(a0.add(a1), b0.add(b1));
            }
            if nt {
                crate::simd::stream_fence();
            }
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    (s0, s2)
}

/// The remaining rounds of the degree-2 product sumcheck sum_x a(x) b(x) = claim (low variable
/// first, messages as `sumcheck::dense_product_rounds` sends them), from tables a, b of equal
/// power-of-two length >= 2 and the current round's (c0, c2). Each round binds and computes the
/// next message in one pass between two buffers. Appends the challenges to `point`; returns a and
/// b at the point and the final claim. `pool`: give the tables back to the pool for the next
/// stages (else they are freed here: Mosaic, the last stage).
#[allow(clippy::too_many_arguments)]
pub(crate) fn product_rounds_after<P: ProverTr + ?Sized>(
    tr: &mut P,
    a: Vec<K>,
    b: Vec<K>,
    msg: (K, K),
    mut claim: K,
    grind: u32,
    point: &mut Vec<K>,
    pool: bool,
) -> (K, K, K) {
    let mut len = a.len();
    assert!(len >= 2 && len.is_power_of_two() && b.len() == len);
    let (mut c0, mut c2) = msg;
    let mut cur = [a, b];
    let mut spare = [Vec::new(), Vec::new()];
    loop {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        if len == 2 {
            let [a, b] = &cur;
            let out = (a[0] + r * (a[0] + a[1]), b[0] + r * (b[0] + b[1]), claim);
            if pool {
                // The tables keep their first capacity: back to the pool for the next stages.
                cur.into_iter().chain(spare).for_each(crate::pool::give);
            }
            return out;
        }
        let half = len / 2;
        for s in spare.iter_mut() {
            crate::eq::reuse(s, half);
        }
        let ([a, b], [sa, sb]) = (&cur, &mut spare);
        (c0, c2) = fold_msg(&a[..len], &b[..len], &mut sa[..half], &mut sb[..half], r);
        std::mem::swap(&mut cur, &mut spare);
        len = half;
    }
}

/// The entries of a table's halted tail with closed forms ([`ProductTail`]).
pub(crate) trait TailEntries {
    /// The entry at position p.
    fn at(&self, p: usize) -> K;
    /// The sum of the entries 2p over the pairs p >= `from`.
    fn even_sum(&self, from: usize) -> K;
    /// Bind the low variable at r.
    fn bind(&mut self, r: K);
}

/// sum_g w_g eq(tau_g, x) over the unbound variables (Shout's E).
pub(crate) struct EqSum(pub Vec<(K, Vec<K>)>);

impl TailEntries for EqSum {
    fn at(&self, p: usize) -> K {
        self.0.iter().fold(zero(), |acc, (w, tau)| acc + *w * crate::eq::eq_at(tau, p))
    }

    fn even_sum(&self, from: usize) -> K {
        self.0.iter().fold(zero(), |acc, (w, tau)| acc + *w * (one() + tau[0]) * crate::eq::eq_suffix_mass(&tau[1..], from))
    }

    fn bind(&mut self, r: K) {
        for (w, tau) in self.0.iter_mut() {
            *w *= crate::protocol::eq1(tau[0], r);
            tau.remove(0);
        }
    }
}

/// The successor kernel's eq part bound at the low variables (Next's K): with M = 2^len(tau)
/// positions, K(m) = alpha eq(tau, m) + beta eq(tau, m - 1) [m >= 1] + gamma [m = M - 1]. Unbound,
/// K(u) = eq(r_u, u - 1) + eq(r_u, T - 1) [u = T - 1]: (alpha, beta, gamma) = (0, 1, eq(r_u, T - 1)).
/// Binding m's low bit at r keeps the form: eq(tau, 2m') = (1 + tau_0) eq(tau', m'), eq(tau, 2m' + 1)
/// = tau_0 eq(tau', m'), and 2m' - 1 = 2(m' - 1) + 1.
pub(crate) struct ShiftedEq {
    pub alpha: K,
    pub beta: K,
    pub gamma: K,
    pub tau: Vec<K>,
}

impl TailEntries for ShiftedEq {
    fn at(&self, p: usize) -> K {
        let last = (1usize << self.tau.len()) - 1;
        let shifted = if p >= 1 { self.beta * crate::eq::eq_at(&self.tau, p - 1) } else { zero() };
        self.alpha * crate::eq::eq_at(&self.tau, p) + shifted + if p == last { self.gamma } else { zero() }
    }

    fn even_sum(&self, from: usize) -> K {
        let (t0, rest) = (self.tau[0], &self.tau[1..]);
        let pairs = 1usize << rest.len();
        if from >= pairs {
            return zero();
        }
        // sum_{p >= from} eq(tau, 2p) = (1 + t0) S(rest, from); sum_{p >= max(from, 1)} eq(tau, 2p - 1)
        // = t0 sum_{max(from, 1) - 1 <= q <= pairs - 2} eq(rest, q); the last position is odd.
        let even = (one() + t0) * crate::eq::eq_suffix_mass(rest, from);
        let odd = t0 * (crate::eq::eq_suffix_mass(rest, from.max(1) - 1) + crate::eq::eq_at(rest, pairs - 1));
        self.alpha * even + self.beta * odd
    }

    fn bind(&mut self, r: K) {
        let t0 = self.tau[0];
        // alpha' = alpha eq(t0, r) + r beta (1 + t0), beta' = (1 + r) beta t0, gamma' = r gamma.
        self.alpha = self.alpha * crate::protocol::eq1(t0, r) + r * self.beta * (one() + t0);
        self.beta = (one() + r) * self.beta * t0;
        self.gamma *= r;
        self.tau.remove(0);
    }
}

/// The halted tail of a degree-2 product sumcheck's tables ([`product_rounds_tail`]): from the
/// stored length on, one table is the constant `constant` (Shout's RA at the halted fetch address,
/// Next's D of the halted pc, cause, halt) and the other has closed-form entries (`other`). A pair
/// of tail positions adds constant x other(2p) to c0 and nothing to c2 (c + c = 0), so the tail's
/// share of a message, and any tail entry, is a closed form.
pub(crate) struct ProductTail<T: TailEntries> {
    pub constant: K,
    pub other: T,
    /// Whether a (else b) is the constant table.
    pub constant_is_a: bool,
}

impl<T: TailEntries> ProductTail<T> {
    /// The tail pairs' c0: sum over pairs p >= `from` of a(2p) b(2p).
    pub fn c0(&self, from: usize) -> K {
        self.constant * self.other.even_sum(from)
    }

    /// (a, b) at position p.
    fn at(&self, p: usize) -> (K, K) {
        let x = self.other.at(p);
        if self.constant_is_a {
            (self.constant, x)
        } else {
            (x, self.constant)
        }
    }
}

/// Stored lengths of [`product_rounds_tail`]'s tables are multiples of this (or the full length):
/// a fold's outputs then come in whole pairs and whole groups of the x86 pass's 8.
pub(crate) const TAIL_STORE: usize = 16;

/// The stored length of a table of `len` entries whose first `entries` are not the tail's: a
/// multiple of [`TAIL_STORE`], at least that, at most `len`.
pub(crate) fn tail_stored(entries: usize, len: usize) -> usize {
    entries.next_multiple_of(TAIL_STORE).max(TAIL_STORE).min(len)
}

/// [`product_rounds_after`] with a halted tail: a and b hold the first entries of tables of `len`
/// entries (a multiple of [`TAIL_STORE`] of them, or all), every later entry `tail`'s; `msg`
/// includes the tail pairs' share. Each round folds the stored pairs, adds the tail's share in
/// closed form and stores the tail's entries up to the next multiple of TAIL_STORE: the same field
/// elements as the dense rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn product_rounds_tail<P: ProverTr + ?Sized>(
    tr: &mut P,
    a: Vec<K>,
    b: Vec<K>,
    msg: (K, K),
    mut claim: K,
    grind: u32,
    point: &mut Vec<K>,
    mut tail: ProductTail<impl TailEntries>,
    mut len: usize,
) -> (K, K, K) {
    let mut stored = a.len();
    assert!(len >= 2 && len.is_power_of_two() && b.len() == stored && stored <= len && (stored == len || stored.is_multiple_of(TAIL_STORE)));
    let (mut c0, mut c2) = msg;
    let mut cur = [a, b];
    let mut spare = [Vec::new(), Vec::new()];
    loop {
        let c1 = claim + c2;
        let r = prove_round(tr, &[c0, c1, c2], grind);
        claim = c0 + r * (c1 + r * c2);
        point.push(r);
        if len == 2 {
            assert_eq!(stored, 2);
            let [a, b] = &cur;
            let out = (a[0] + r * (a[0] + a[1]), b[0] + r * (b[0] + b[1]), claim);
            cur.into_iter().chain(spare).for_each(crate::pool::give);
            return out;
        }
        let half = len / 2;
        tail.other.bind(r);
        let out = stored / 2;
        let next = if stored == len { half } else { tail_stored(out, half) };
        for s in spare.iter_mut() {
            crate::eq::reuse(s, next);
        }
        let ([a, b], [sa, sb]) = (&cur, &mut spare);
        (c0, c2) = fold_msg(&a[..stored], &b[..stored], &mut sa[..out], &mut sb[..out], r);
        for p in out..next {
            (sa[p], sb[p]) = tail.at(p);
        }
        // Pairs of the folded tables from out / 2 on are tail pairs (the stored ones among them too).
        c0 += tail.c0(out / 2);
        std::mem::swap(&mut cur, &mut spare);
        (len, stored) = (half, next);
    }
}

/// The degree-2 product sumcheck sum_x a(x) b(x) = claim over `rounds >= 2` variables (messages
/// as `sumcheck::dense_product_rounds` sends them), with the tables given chunkwise by
/// `fill(start, a, b)` (entries start.. of each): round 0 runs on filled chunks, and the tables are
/// stored only once bound to its challenge. Returns the point, a and b there and the final claim.
///
/// Padding-aware: with `tail` = (live, tail), `fill` is called only for the entries before `live`
/// (a multiple of 256, or all), and every later entry is the tail's ([`product_rounds_tail`]).
pub(crate) fn product_rounds_virtual_tail<P: ProverTr + ?Sized, T: TailEntries>(
    tr: &mut P,
    rounds: usize,
    claim: K,
    grind: u32,
    fill: impl Fn(usize, &mut [K], &mut [K]) + Sync,
    tail: Option<(usize, ProductTail<T>)>,
) -> (Vec<K>, K, K, K) {
    const CH: usize = 1 << 8;
    assert!(rounds >= 2);
    let len = 1usize << rounds;
    let ch = CH.min(len);
    let live = tail.as_ref().map_or(len, |t| t.0);
    assert!(live == len || (live.is_multiple_of(CH) && live < len));
    let (s0, s2) = (0..live / ch)
        .into_par_iter()
        .map(|k| {
            let (mut a, mut b) = ([zero(); CH], [zero(); CH]);
            fill(k * ch, &mut a[..ch], &mut b[..ch]);
            let (mut s0, mut s2) = (Wide::zero(), Wide::zero());
            for j in (0..ch).step_by(2) {
                let (a0, b0) = (V::at(&a, j), V::at(&b, j));
                s0.madd2(a0, b0);
                s2.madd2(a0.add(V::at(&a, j + 1)), b0.add(V::at(&b, j + 1)));
            }
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    let (c0, c2) = (s0 + tail.as_ref().map_or(zero(), |(_, t)| t.c0(live / 2)), s2);
    let mut point = Vec::with_capacity(rounds);
    let c1 = claim + c2;
    let r = prove_round(tr, &[c0, c1, c2], grind);
    let claim = c0 + r * (c1 + r * c2);
    point.push(r);
    // Bind at r into half-length tables, with the next message.
    let half = len / 2;
    let out = live / 2;
    let nt = crate::sumcheck::streams(out);
    let stored = if live == len { half } else { tail_stored(out, half) };
    let (mut na, mut nb): (Vec<K>, Vec<K>) = (crate::pool::storage(stored), crate::pool::storage(stored));
    let (s0, s2) = na.spare_capacity_mut()[..out]
        .par_chunks_mut(ch / 2)
        .zip(nb.spare_capacity_mut()[..out].par_chunks_mut(ch / 2))
        .enumerate()
        .map(|(k, (oa, ob))| {
            let (mut a, mut b) = ([zero(); CH], [zero(); CH]);
            fill(k * ch, &mut a[..ch], &mut b[..ch]);
            let rm = Mul::new(r);
            let (mut s0, mut s2) = (Wide::zero(), Wide::zero());
            for i in (0..ch / 2).step_by(2) {
                let (a0, a1, b0, b1) = (rm.fold_at(&a, 2 * i), rm.fold_at(&a, 2 * i + 2), rm.fold_at(&b, 2 * i), rm.fold_at(&b, 2 * i + 2));
                a0.write_to(&mut oa[i], nt);
                a1.write_to(&mut oa[i + 1], nt);
                b0.write_to(&mut ob[i], nt);
                b1.write_to(&mut ob[i + 1], nt);
                s0.madd2(a0, b0);
                s2.madd2(a0.add(a1), b0.add(b1));
            }
            crate::simd::stream_fence();
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    // SAFETY: the chunks partition the first `out` slots and each wrote all of its slots.
    unsafe {
        na.set_len(out);
        nb.set_len(out);
    }
    let (af, bf, claim) = match tail {
        Some((_, mut t)) if live < len => {
            t.other.bind(r);
            // The tail's entries up to the stored length; its pairs' share of the message.
            for p in out..stored {
                let (x, y) = t.at(p);
                na.push(x);
                nb.push(y);
            }
            let s0 = s0 + t.c0(out / 2);
            product_rounds_tail(tr, na, nb, (s0, s2), claim, grind, &mut point, t, half)
        }
        _ => product_rounds_after(tr, na, nb, (s0, s2), claim, grind, &mut point, true),
    };
    (point, af, bf, claim)
}

/// The batched G claim G~(r_g) = v_g: the frontend's last claim and the PCS claim (README 7.3).
#[derive(Clone, Debug, PartialEq)]
pub struct GClaim {
    pub r_g: Vec<K>,
    pub v_g: K,
}

pub fn batch_prove<P: ProverTr>(tr: &mut P, words: &[u128], claims: &[Claim], lay: &GLayout) -> Result<GClaim> {
    let hv = lay.n_g - LO;
    assert_eq!(words.len(), 1 << hv);
    check_claims(claims, lay)?;
    let z: Vec<Vec<K>> = claims.iter().map(|c| lift(c, lay)).collect();
    tr.grind(0);
    let alpha = tr.challenges(claims.len());
    let gs = groups(&z, hv);
    let mut _ph = crate::timing::span("mosaic.columns");
    // Padding-aware: every component's constant tail of words (a halted trace's padding).
    let tails = region_tails(words, lay);
    // Per group: C(x_lo), and its region's column sums.
    let cols = region_columns(words, &gs, &tails);
    _ph = crate::timing::span("mosaic.low");
    let mut cvec: Vec<Vec<K>> = Vec::with_capacity(gs.len());
    for g in &gs {
        let mut c = vec![zero(); 128];
        for &i in &g.members {
            let el = eq_table(&z[i][..LO]);
            for (x, &v) in el.iter().enumerate() {
                c[x] += alpha[i] * v;
            }
        }
        cvec.push(c);
    }
    let mut qvec: Vec<Vec<K>> = cols.iter().map(|c| c.all.to_vec()).collect();
    let mut claim = claims.iter().zip(&alpha).fold(zero(), |a, (c, &al)| a + al * c.value);
    let mut r_lo = Vec::with_capacity(LO);
    for _ in 0..LO {
        let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
        for (cv, qv) in cvec.iter().zip(&qvec) {
            for j in 0..cv.len() / 2 {
                let (a0, a1, b0, b1) = (cv[2 * j], cv[2 * j + 1], qv[2 * j], qv[2 * j + 1]);
                c0 += a0 * b0;
                c2 += (a0 + a1) * (b0 + b1);
                c1 += a0 * (b0 + b1) + (a0 + a1) * b0;
            }
        }
        debug_assert_eq!(c1 + c2, claim);
        let r = prove_round(tr, &[c0, c1, c2], G_LOW);
        claim = poly_eval(&[c0, c1, c2], r);
        for v in cvec.iter_mut().chain(qvec.iter_mut()) {
            let h = v.len() / 2;
            for j in 0..h {
                v[j] = v[2 * j] + r * (v[2 * j] + v[2 * j + 1]);
            }
            v.truncate(h);
        }
        r_lo.push(r);
    }
    drop(qvec);
    // High rounds: sum_v W(v) P'(v), W(v) = sum_g C~_g(r_lo) e_g(v) over the group's region,
    // P'(v) = sum_x eq(r_lo, x) bit_x(P(v)). The first message comes from the column sums:
    // c0 = sum_g C_g <eq(r_lo), even_g> and c2 = sum_g C_g <eq(r_lo), pairs_g>.
    let el = eq_table(&r_lo);
    let dot = |q: &[K; 128]| (0..128).fold(zero(), |a, x| a + el[x] * q[x]);
    let (mut c0, mut c2) = (zero(), zero());
    for (cv, col) in cvec.iter().zip(&cols) {
        c0 += cv[0] * dot(&col.even);
        c2 += cv[0] * dot(&col.pairs);
    }
    let mut r_g = r_lo;
    let c1 = claim + c2;
    let r = prove_round(tr, &[c0, c1, c2], G_HIGH);
    claim = c0 + r * (c1 + r * c2);
    r_g.push(r);
    // W and P' bound at r (2^n entries): a group's region halves, its weight scaled by
    // eq(h_0, r); P'(2j) + r (P'(2j) + P'(2j+1)) from byte tables of (1 + r) eq(r_lo) and r eq(r_lo).
    _ph = crate::timing::span("mosaic.weights");
    let half = 1usize << (hv - 1);
    // One byte-table set (64 KB, cache resident): P'(2j) + r (P'(2j) + P'(2j+1)).
    let bt = Fold128::new(&el);
    let ch = pair_chunk(half);
    // Padding-aware: the word pairs inside a component's constant tail have one P', its word's fold,
    // and W there is the groups' closed form (`WTerm`): the whole chunks of them (`holes`) are
    // neither weighted nor folded, here or in the high rounds (`product_rounds_holes`).
    let holes: Vec<(std::ops::Range<usize>, K)> = tails
        .iter()
        .map(|&(_, e, t)| (t.div_ceil(2).next_multiple_of(ch)..e / 2 / ch * ch, bt.fold(words[e - 1])))
        .filter(|(h, _)| h.start < h.end)
        .collect();
    let hole_ranges: Vec<std::ops::Range<usize>> = holes.iter().map(|(h, _)| h.clone()).collect();
    let mut terms: Vec<WTerm> = Vec::with_capacity(gs.len());
    // Zeroed pages (faulted where written): the holes are never touched.
    let zeroed = |len: usize| -> Vec<K> { <K as crate::pool::Pooled>::from_raw(vec![0u128; len]) };
    let mut w = zeroed(half);
    for (g, cv) in gs.iter().zip(&cvec) {
        if g.log_size == 0 {
            let c = cv[0] * if g.start % 2 == 0 { one() + r } else { r };
            w[g.start >> 1] += c;
            terms.push(WTerm { c, tau: Vec::new(), base: g.start >> 1 });
        } else {
            let s = g.start >> 1;
            let c = cv[0] * eq1(g.hi[0], r);
            accumulate_weight(&mut w[s..s + (1 << (g.log_size - 1))], &g.hi[1..g.log_size], c, s, &hole_ranges);
            terms.push(WTerm { c, tau: g.hi[1..g.log_size].to_vec(), base: s });
        }
    }
    _ph = crate::timing::span("mosaic.partial");
    let rm = Mul::new(r);
    let pl_at = |j: usize| rm.fold(V::of(bt.fold(words[2 * j])), V::of(bt.fold(words[2 * j + 1]))).get();
    let mut pl: Vec<K> = zeroed(half);
    // SAFETY: zero pages; the pass writes the chunks outside the holes and the length is restored
    // below (every entry is initialized either way).
    unsafe { pl.set_len(0) };
    let nt = crate::sumcheck::streams(half);
    let (s0, s2) = pl.spare_capacity_mut()[..half]
        .par_chunks_mut(ch)
        .zip(w.par_chunks(ch))
        .enumerate()
        .map(|(k, (op, wc))| {
            let range = k * ch..k * ch + op.len();
            if hole_ranges.iter().any(|h| h.start <= range.start && range.end <= h.end) {
                return (zero(), zero());
            }
            let (mut s0, mut s2) = (Wide::zero(), Wide::zero());
            #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            let start = {
                // Eight outputs (four pairs) per step: the folds and the pair products on ZMM.
                use crate::simd::{Mul4, Wide4, V4};
                let m4 = Mul4::splat(&rm);
                let (mut a0, mut a2) = (Wide4::zero(), Wide4::zero());
                let n8 = op.len() & !7;
                let word = |j: usize| V::of(bt.fold(words[j]));
                for i in (0..n8).step_by(8) {
                    let j = 2 * (k * ch + i);
                    let fold4 = |o: usize| m4.fold(V4::from_lanes(std::array::from_fn(|l| word(j + o + 2 * l))), V4::from_lanes(std::array::from_fn(|l| word(j + o + 2 * l + 1))));
                    let (y1, y2) = (fold4(0), fold4(8));
                    // SAFETY: i + 8 <= op.len() <= wc.len(); the slots are 16-byte aligned K.
                    unsafe {
                        let q = op.as_mut_ptr().add(i) as *mut u128;
                        if nt {
                            y1.stream(q);
                            y2.stream(q.add(4));
                        } else {
                            y1.store(q);
                            y2.store(q.add(4));
                        }
                        let wp = wc.as_ptr().add(i) as *const u128;
                        let (w1, w2) = (V4::load(wp), V4::load(wp.add(4)));
                        let (p0, p1, w0, wo) = (V4::evens(y1, y2), V4::odds(y1, y2), V4::evens(w1, w2), V4::odds(w1, w2));
                        a0.madd2(w0, p0);
                        a2.madd2(w0.add(wo), p0.add(p1));
                    }
                }
                s0.merge(a0.sum());
                s2.merge(a2.sum());
                n8
            };
            #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
            let start = 0;
            for i in (start..op.len()).step_by(2) {
                let (p0, p1) = (V::of(pl_at(k * ch + i)), V::of(pl_at(k * ch + i + 1)));
                p0.write_to(&mut op[i], nt);
                p1.write_to(&mut op[i + 1], nt);
                let w0 = V::at(wc, i);
                s0.madd2(w0, p0);
                s2.madd2(w0.add(V::at(wc, i + 1)), p0.add(p1));
            }
            crate::simd::stream_fence();
            (s0.get(), s2.get())
        })
        .reduce(acc2, merge2);
    // SAFETY: the chunks outside the holes wrote all of their slots; the holes keep their zero
    // pages.
    unsafe { pl.set_len(half) };
    // The holes' pairs: their P' times W's even sum, nothing to c2.
    let s0 = holes.iter().fold(s0, |a, (h, p)| a + *p * terms.iter().fold(zero(), |b, t| b + t.even_sum(h.start, h.end)));
    _ph = crate::timing::span("mosaic.high");
    let (_w_fin, v_g, _fin) = product_rounds_holes(tr, w, pl, (s0, s2), claim, G_HIGH, &mut r_g, holes, terms);
    tr.send(&[v_g]);
    Ok(GClaim { r_g, v_g })
}

/// The Mosaic list: nonempty, committed claims only, each with its component's arity.
fn check_claims(claims: &[Claim], lay: &GLayout) -> Result<()> {
    let ok = |c: &Claim| match c.poly {
        Poly::Committed(comp) => lay.placed.iter().any(|p| p.0 == comp) && c.point.len() == comp.log_width() + lay.row_vars(comp),
        Poly::Virtual(_) => false,
    };
    if claims.is_empty() || !claims.iter().all(ok) {
        return Err(Error::Reject("mosaic claim list"));
    }
    Ok(())
}

pub fn batch_verify<V: VerifierTr>(tr: &mut V, claims: &[Claim], lay: &GLayout) -> Result<GClaim> {
    check_claims(claims, lay)?;
    let z: Vec<Vec<K>> = claims.iter().map(|c| lift(c, lay)).collect();
    tr.check_grind(0)?;
    let alpha = tr.challenges(claims.len());
    let claim = claims.iter().zip(&alpha).fold(zero(), |a, (c, &al)| a + al * c.value);
    let (r_lo, cl) = verify_rounds(tr, claim, LO, 2, G_LOW)?;
    let (r_hi, fin) = verify_rounds(tr, cl, lay.n_g - LO, 2, G_HIGH)?;
    let v_g = tr.recv(1)?[0];
    let mut r_g = r_lo;
    r_g.extend(r_hi);
    let w = z.iter().zip(&alpha).fold(zero(), |a, (zi, &al)| a + al * eq_eval(zi, &r_g));
    if fin != w * v_g {
        return Err(Error::Reject("mosaic final check"));
    }
    Ok(GClaim { r_g, v_g })
}

/// The Jolt mode's per-slot Mosaic (jolt.md J10.4) for a precommitted slot S of 2^n_S bits, its logical size: the claims of
/// the slot's list reduced to one, (r_S, v_S) with v_S = S~(r_S). Variables are G's order (7 bit variables, then the
/// carrier variables, little-endian). A list of one claim on the whole of S passes through; otherwise the verifier
/// samples α (one per claim), one degree-2 sumcheck over the n_S variables, low first, proves
/// Σ_c α_c v_c = Σ_x (Σ_c α_c eq(x_c ‖ s_c, x)) S(x) (one grinding bit per round, as G's Mosaic), and the prover sends
/// v_S, absorbed. This dense prover holds S and the weights as 2^n_S field elements; the slots it serves (the program
/// slot, trusted advice) are small next to G.
pub mod slot_mosaic {
    use super::{eq_eval, eq_table, zero, Error, Result, K};
    use crate::eq::ByteTables;
    use crate::protocol::{eq1, one, prove_round, verify_rounds, ProverTr, VerifierTr};
    use rayon::prelude::*;

    const GRIND: u32 = 1; // loss 2 per round, as G's Mosaic

    /// A claim on a component of S: `point` over the component's variables (low first), the component's base in S as
    /// `suffix`, its high bits (S's variables above the component's, little-endian), and the claimed value.
    #[derive(Clone, Debug, PartialEq)]
    pub struct SlotLift {
        pub point: Vec<K>,
        pub suffix: Vec<bool>,
        pub value: K,
    }

    impl SlotLift {
        /// The claim's point in S's n_S variables: the component's point, then its suffix bits as 0/1.
        fn lifted(&self) -> Vec<K> {
            let one = K::from_raw(1);
            self.point.iter().copied().chain(self.suffix.iter().map(|&b| if b { one } else { zero() })).collect()
        }
    }

    fn check(n_s: usize, claims: &[SlotLift]) -> Result<()> {
        if claims.is_empty() || claims.iter().any(|c| c.point.len() + c.suffix.len() != n_s) {
            return Err(Error::Reject("slot mosaic claim list"));
        }
        Ok(())
    }

    /// One claim on the whole of S (no suffix): S's PCS claim as it is, nothing sent or sampled.
    fn pass_through(claims: &[SlotLift]) -> Option<(Vec<K>, K)> {
        match claims {
            [only] if only.suffix.is_empty() => Some((only.point.clone(), only.value)),
            _ => None,
        }
    }

    /// The prover: `bits` is S's logical bits (2^n_S, each 0 or 1). Returns (r_S, v_S).
    pub fn prove<P: ProverTr>(tr: &mut P, bits: &[K], claims: &[SlotLift]) -> Result<(Vec<K>, K)> {
        let n_s = bits.len().trailing_zeros() as usize;
        if !bits.len().is_power_of_two() {
            return Err(Error::Reject("slot mosaic: a slot of 2^n bits"));
        }
        check(n_s, claims)?;
        if let Some(out) = pass_through(claims) {
            return Ok(out);
        }
        tr.grind(0);
        let alpha = tr.challenges(claims.len());
        let mut w = vec![zero(); bits.len()];
        for (c, &a) in claims.iter().zip(&alpha) {
            for (wi, e) in w.iter_mut().zip(eq_table(&c.lifted())) {
                *wi += a * e;
            }
        }
        let mut s = bits.to_vec();
        let mut r = Vec::with_capacity(n_s);
        for _ in 0..n_s {
            let half = w.len() / 2;
            let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
            for j in 0..half {
                let (w0, w1, s0, s1) = (w[2 * j], w[2 * j + 1], s[2 * j], s[2 * j + 1]);
                let (dw, ds) = (w1 + w0, s1 + s0); // characteristic 2: w1 - w0
                c0 += w0 * s0;
                c1 += w0 * ds + dw * s0;
                c2 += dw * ds;
            }
            let x = prove_round(tr, &[c0, c1, c2], GRIND);
            for j in 0..half {
                w[j] = w[2 * j] + x * (w[2 * j + 1] + w[2 * j]);
                s[j] = s[2 * j] + x * (s[2 * j + 1] + s[2 * j]);
            }
            w.truncate(half);
            s.truncate(half);
            r.push(x);
        }
        let v_s = s[0];
        tr.send(&[v_s]);
        Ok((r, v_s))
    }

    /// The variables inside one 128-bit carrier.
    const IN_CARRIER: usize = 7;

    /// [`prove`] on S's carriers (bit i of S is bit i % 128 of `words[i / 128]`; S is the first 2^n_s bits), with the
    /// same transcript, without holding S as field elements (2^n_s of them: 8 GiB at n_P = 29).
    ///
    /// w = Σ_c α_c eq(l_c, ·) is a sum of eq tables, so at every round it factors per claim. The first seven rounds
    /// bind the bits inside a carrier: claim c reaches S through its 128 weighted column sums
    /// A_c(x) = Σ_v eq(l_c[7..], v) bit_x(words[v]), over the carriers its suffix selects, and its weight
    /// β_c = α_c eq(l_c[..i], r[..i]). With T_c(b) = Σ_y eq(l_c[i+1..7], y) A_c(b, y) and e_c = eq(l_c[i], 0), the round's
    /// coefficients are c0 = Σ β_c e_c T_c(0), c1 = Σ β_c (e_c (T_c(0) + T_c(1)) + T_c(0)), c2 = Σ β_c (T_c(0) + T_c(1)):
    /// the dense prover's sums regrouped (characteristic 2: eq(l, 0) + eq(l, 1) = 1). Then S folded at r[..7] and w are
    /// dense over the 2^(n_s − 7) carriers, and the remaining rounds are the dense prover's. A slot inside one carrier
    /// takes the dense prover.
    pub fn prove_words<P: ProverTr>(tr: &mut P, words: &[u128], n_s: usize, claims: &[SlotLift]) -> Result<(Vec<K>, K)> {
        if words.len() * 128 < 1 << n_s {
            return Err(Error::Witness("a slot's carriers below its logical size"));
        }
        if n_s < IN_CARRIER {
            let bits: Vec<K> = (0..1usize << n_s).map(|i| K::from_raw((words[0] >> i) & 1)).collect();
            return prove(tr, &bits, claims);
        }
        check(n_s, claims)?;
        if let Some(out) = pass_through(claims) {
            return Ok(out);
        }
        tr.grind(0);
        let alpha = tr.challenges(claims.len());
        let words = &words[..1 << (n_s - IN_CARRIER)];
        let lifted: Vec<Vec<K>> = claims.iter().map(SlotLift::lifted).collect();
        let carriers: Vec<(usize, Vec<K>)> = claims.iter().map(carrier_weights).collect();
        let mut cols: Vec<Vec<K>> = carriers.iter().map(|(start, eq)| weighted_columns(&words[*start..*start + eq.len()], eq)).collect();
        let mut beta = alpha;
        let mut r = Vec::with_capacity(n_s);
        for i in 0..IN_CARRIER {
            let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
            for ((col, l), &b) in cols.iter().zip(&lifted).zip(&beta) {
                let (mut t0, mut t1) = (zero(), zero());
                for (y, &e) in eq_table(&l[i + 1..IN_CARRIER]).iter().enumerate() {
                    t0 += e * col[2 * y];
                    t1 += e * col[2 * y + 1];
                }
                let (e0, d) = (one() + l[i], t0 + t1);
                c0 += b * e0 * t0;
                c1 += b * (e0 * d + t0);
                c2 += b * d;
            }
            let x = prove_round(tr, &[c0, c1, c2], GRIND);
            for ((col, l), b) in cols.iter_mut().zip(&lifted).zip(beta.iter_mut()) {
                let half = col.len() / 2;
                for y in 0..half {
                    col[y] = col[2 * y] + x * (col[2 * y + 1] + col[2 * y]);
                }
                col.truncate(half);
                *b *= eq1(l[i], x);
            }
            r.push(x);
        }
        // S at r[..7] per carrier, and w = Σ_c β_c eq(l_c[7..], v) on each claim's carriers.
        let tables = ByteTables::new(&eq_table(&r));
        let mut s: Vec<K> = words.par_iter().map(|&w| tables.sum_bits(&[w as u64, (w >> 64) as u64])).collect();
        let mut w = vec![zero(); words.len()];
        for ((start, eq), &b) in carriers.iter().zip(&beta) {
            w[*start..*start + eq.len()].par_iter_mut().zip(eq.par_iter()).for_each(|(wi, &e)| *wi += b * e);
        }
        for _ in IN_CARRIER..n_s {
            let half = w.len() / 2;
            let (c0, c1, c2) = (0..half)
                .into_par_iter()
                .with_min_len(1 << 12)
                .map(|j| {
                    let (w0, w1, s0, s1) = (w[2 * j], w[2 * j + 1], s[2 * j], s[2 * j + 1]);
                    let (dw, ds) = (w1 + w0, s1 + s0);
                    (w0 * s0, w0 * ds + dw * s0, dw * ds)
                })
                .reduce(|| (zero(), zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
            let x = prove_round(tr, &[c0, c1, c2], GRIND);
            w = (0..half).into_par_iter().map(|j| w[2 * j] + x * (w[2 * j + 1] + w[2 * j])).collect();
            s = (0..half).into_par_iter().map(|j| s[2 * j] + x * (s[2 * j + 1] + s[2 * j])).collect();
            r.push(x);
        }
        let v_s = s[0];
        tr.send(&[v_s]);
        Ok((r, v_s))
    }

    /// The carriers a claim's eq weight is nonzero on, and the weights: its suffix bits fix every carrier variable above
    /// its point, so they are the aligned block of 2^(len(point) − 7) carriers (one carrier for a point inside a
    /// carrier) weighted by eq(point[7..], ·).
    fn carrier_weights(c: &SlotLift) -> (usize, Vec<K>) {
        let vars = c.point.len();
        let above = c.suffix.iter().enumerate().skip(IN_CARRIER.saturating_sub(vars));
        let start = above.map(|(j, &b)| (b as usize) << (vars + j - IN_CARRIER)).sum();
        let eq = if vars > IN_CARRIER { super::eq_table_par(&c.point[IN_CARRIER..]) } else { vec![one()] };
        (start, eq)
    }

    /// A(x) = Σ_v eq[v] bit_x(words[v]) for the 128 bit positions x.
    fn weighted_columns(words: &[u128], eq: &[K]) -> Vec<K> {
        words
            .par_iter()
            .zip(eq.par_iter())
            .with_min_len(1 << 12)
            .fold(
                || vec![zero(); 128],
                |mut a, (&w, &e)| {
                    let mut m = w;
                    while m != 0 {
                        a[m.trailing_zeros() as usize] += e;
                        m &= m - 1;
                    }
                    a
                },
            )
            .reduce(|| vec![zero(); 128], |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, &y)| *x += y);
                a
            })
    }

    /// The verifier's side of [`prove`] for a slot of 2^n_s bits. Returns (r_S, v_S).
    pub fn verify<V: VerifierTr>(tr: &mut V, n_s: usize, claims: &[SlotLift]) -> Result<(Vec<K>, K)> {
        check(n_s, claims)?;
        if let Some(out) = pass_through(claims) {
            return Ok(out);
        }
        tr.check_grind(0)?;
        let alpha = tr.challenges(claims.len());
        let claim = claims.iter().zip(&alpha).fold(zero(), |acc, (c, &a)| acc + a * c.value);
        let (r, fin) = verify_rounds(tr, claim, n_s, 2, GRIND)?;
        let v_s = tr.recv(1)?[0];
        let w = claims.iter().zip(&alpha).fold(zero(), |acc, (c, &a)| acc + a * eq_eval(&c.lifted(), &r));
        if fin != w * v_s {
            return Err(Error::Reject("slot mosaic final check"));
        }
        Ok((r, v_s))
    }

    /// [`prove_words`] sends [`prove`]'s bytes on the slot's logical bits, and returns the same (r_S, v_S): slots inside
    /// one carrier, of one carrier and of several; claims on the whole slot, on Prog-like components of descending
    /// sizes (inside a carrier, one carrier, many), two claims on one component, one component with a suffix; carriers
    /// with nonzero bits above the logical size (ignored).
    #[cfg(test)]
    #[test]
    fn prove_words_sends_the_dense_bytes() {
        use crate::protocol::jt;
        let rand = |seed: u64, i: u64| K::from_raw(((seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i.wrapping_mul(0xbf58_476d)) as u128) << 13 | i as u128);
        for n_s in [6usize, 7, 8, 10, 13] {
            let words: Vec<u128> = (0..(1u64 << n_s.saturating_sub(7)) + 3).map(|i| (rand(n_s as u64, i).to_raw()).wrapping_mul(0x2545_f491_4f6c_dd1d)).collect();
            let bits: Vec<K> = (0..1usize << n_s).map(|i| K::from_raw((words[i / 128] >> (i % 128)) & 1)).collect();
            // A claim on the component of 2^vars bits at block `block` (base block·2^vars).
            let comp = |vars: usize, block: usize, seed: u64| SlotLift {
                point: (0..vars as u64).map(|i| rand(seed, i)).collect(),
                suffix: (0..n_s - vars).map(|i| (block >> i) & 1 == 1).collect(),
                value: zero(),
            };
            let mut lists = vec![
                vec![comp(n_s, 0, 1), comp(n_s, 0, 2)],
                vec![comp(n_s - 2, 3, 3), comp(n_s - 1, 0, 4), comp(n_s - 2, 2, 5)],
                vec![comp(n_s - 2, 1, 7)],
            ];
            // Prog-like: sizes n_s − 1, n_s − 2, ... packed descending, two claims on the largest, down to 2^2 bits.
            let mut prog = vec![comp(n_s - 1, 0, 8), comp(n_s - 1, 0, 9)];
            let mut base = 1usize << (n_s - 1);
            for (k, vars) in (2..n_s - 1).rev().enumerate() {
                prog.push(comp(vars, base >> vars, 10 + k as u64));
                base += 1 << vars;
            }
            lists.push(prog);
            for claims in lists {
                let mut dense = jt::prover(b"slot mosaic");
                let out = prove(&mut dense, &bits, &claims).unwrap();
                let mut packed = jt::prover(b"slot mosaic");
                assert_eq!(prove_words(&mut packed, &words, n_s, &claims).unwrap(), out, "n_s = {n_s}, {} claims", claims.len());
                assert_eq!(packed.narg(), dense.narg(), "n_s = {n_s}, {} claims: the same bytes", claims.len());
            }
        }
    }
}

/// The prover before the parity-split column sums and fused rounds, kept as a test oracle: the
/// current prover must send the same bytes.
#[cfg(test)]
pub(crate) mod reference {
    use super::*;
    use crate::eq::ByteTables;

    /// Q(x) = sum_{v in region} eq(h, v) bit_x(P(v)) with eq split into a low part (8 variables,
    /// byte tables over 8-word chunks) and a high part (one multiplication per 256-word block and x).
    fn weighted_columns_split(words: &[u128], h: &[K]) -> [K; 128] {
        let lo_vars = h.len().min(8);
        let e_lo = eq_table(&h[..lo_vars]);
        let e_hi = eq_table_par(&h[lo_vars..]);
        let blk = e_lo.len();
        // Subset-sum tables of e_lo for each 8-word chunk of a block.
        let tabs: Vec<[K; 256]> = e_lo
            .chunks(8)
            .map(|e8| {
                let mut tab = [zero(); 256];
                for (b, &ev) in e8.iter().enumerate() {
                    let step = 1usize << b;
                    for m in 0..step {
                        tab[m + step] = tab[m] + ev;
                    }
                }
                tab
            })
            .collect();
        words
            .par_chunks(blk)
            .zip(e_hi.par_iter())
            .with_min_len(16)
            .fold(
                || [zero(); 128],
                |mut q, (ws, &eh)| {
                    let mut inner = [zero(); 128];
                    for (ci, w8) in ws.chunks(8).enumerate() {
                        let mut wa = [0u128; 8];
                        wa[..w8.len()].copy_from_slice(w8);
                        let idx = crate::sumcheck::column_bytes(&wa);
                        let tab = &tabs[ci];
                        for x in 0..128 {
                            inner[x] += tab[idx[x] as usize];
                        }
                    }
                    for x in 0..128 {
                        q[x] += eh * inner[x];
                    }
                    q
                },
            )
            .reduce(
                || [zero(); 128],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            )
    }

    /// P'(v) = sum_x eq(r_lo, x) bit_x(P(v)).
    fn partial_lo(words: &[u128], r_lo: &[K]) -> Vec<K> {
        let bt = ByteTables::new(&eq_table(r_lo));
        words.par_iter().map(|&w| bt.sum_bits(&[w as u64, (w >> 64) as u64])).collect()
    }

    pub fn batch_prove<P: ProverTr>(tr: &mut P, words: &[u128], claims: &[Claim], lay: &GLayout) -> Result<GClaim> {
        let hv = lay.n_g - LO;
        assert_eq!(words.len(), 1 << hv);
        check_claims(claims, lay)?;
        let z: Vec<Vec<K>> = claims.iter().map(|c| lift(c, lay)).collect();
        tr.grind(0);
        let alpha = tr.challenges(claims.len());
        let gs = groups(&z, hv);
        // Per group: e over the region, C(x_lo), Q(x_lo).
        let mut cvec: Vec<Vec<K>> = Vec::with_capacity(gs.len());
        let mut qvec: Vec<Vec<K>> = Vec::with_capacity(gs.len());
        for g in &gs {
            let region = &words[g.start..g.start + (1 << g.log_size)];
            let q = weighted_columns_split(region, &g.hi[..g.log_size]);
            let mut c = vec![zero(); 128];
            for &i in &g.members {
                let el = eq_table(&z[i][..LO]);
                for (x, &v) in el.iter().enumerate() {
                    c[x] += alpha[i] * v;
                }
            }
            cvec.push(c);
            qvec.push(q.to_vec());
        }
        let mut claim = claims.iter().zip(&alpha).fold(zero(), |a, (c, &al)| a + al * c.value);
        let mut r_lo = Vec::with_capacity(LO);
        for _ in 0..LO {
            let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
            for (cv, qv) in cvec.iter().zip(&qvec) {
                for j in 0..cv.len() / 2 {
                    let (a0, a1, b0, b1) = (cv[2 * j], cv[2 * j + 1], qv[2 * j], qv[2 * j + 1]);
                    c0 += a0 * b0;
                    c2 += (a0 + a1) * (b0 + b1);
                    c1 += a0 * (b0 + b1) + (a0 + a1) * b0;
                }
            }
            debug_assert_eq!(c1 + c2, claim);
            let r = prove_round(tr, &[c0, c1, c2], G_LOW);
            claim = poly_eval(&[c0, c1, c2], r);
            for v in cvec.iter_mut().chain(qvec.iter_mut()) {
                let h = v.len() / 2;
                for j in 0..h {
                    v[j] = v[2 * j] + r * (v[2 * j] + v[2 * j + 1]);
                }
                v.truncate(h);
            }
            r_lo.push(r);
        }
        drop(qvec);
        // High rounds: sum_v W(v) P'(v), W(v) = sum_g C~_g(r_lo) e_g(v) over the group's region.
        let pl = partial_lo(words, &r_lo);
        let mut w = vec![zero(); words.len()];
        for (g, c) in gs.iter().zip(&cvec) {
            accumulate_weight(&mut w[g.start..g.start + (1 << g.log_size)], &g.hi[..g.log_size], c[0], g.start, &[]);
        }
        let (r_hi, _w_fin, v_g, fin) = crate::sumcheck::dense_product_rounds(tr, w, pl, claim, hv, G_HIGH);
        debug_assert_eq!(fin, _w_fin * v_g);
        tr.send(&[v_g]);
        let mut r_g = r_lo;
        r_g.extend(r_hi);
        Ok(GClaim { r_g, v_g })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{fixture, fixture_m, Fixture};

    /// `ShiftedEq` and `EqSum` follow their tables through every bind: each entry and every even
    /// suffix sum.
    #[test]
    fn tail_entries_follow_their_tables() {
        let mut rng = TestRng(0x5e9);
        for m in [1usize, 2, 3, 6, 8] {
            let len = 1usize << m;
            let r_u = rng.ks(m);
            let e = eq_table(&r_u);
            // K(u) = eq(r_u, u - 1) for u >= 1, plus eq(r_u, len - 1) at len - 1.
            let mut k: Vec<K> = (0..len).map(|u| if u >= 1 { e[u - 1] } else { zero() }).collect();
            k[len - 1] += e[len - 1];
            let mut se = ShiftedEq { alpha: zero(), beta: one(), gamma: e[len - 1], tau: r_u.clone() };
            let terms: Vec<(K, Vec<K>)> = (0..2).map(|_| (rng.k(), rng.ks(m))).collect();
            let mut es: Vec<K> = (0..len).map(|p| terms.iter().fold(zero(), |a, (w, tau)| a + *w * eq_table(tau)[p])).collect();
            let mut eqs = EqSum(terms);
            loop {
                let n = k.len();
                for p in 0..n {
                    assert_eq!(se.at(p), k[p], "m={m} len={n} K at {p}");
                    assert_eq!(eqs.at(p), es[p], "m={m} len={n} E at {p}");
                }
                if n == 1 {
                    break;
                }
                for from in 0..=n / 2 {
                    let sum = |t: &[K]| (from..n / 2).fold(zero(), |a, p| a + t[2 * p]);
                    assert_eq!(se.even_sum(from), sum(&k), "m={m} len={n} K even from {from}");
                    assert_eq!(eqs.even_sum(from), sum(&es), "m={m} len={n} E even from {from}");
                }
                let r = rng.k();
                let fold = |t: &[K]| (0..t.len() / 2).map(|j| t[2 * j] + r * (t[2 * j] + t[2 * j + 1])).collect::<Vec<K>>();
                (k, es) = (fold(&k), fold(&es));
                se.bind(r);
                eqs.bind(r);
            }
        }
    }

    /// `product_rounds_tail` gives `product_rounds_after`'s bytes and values on tables whose tail
    /// (a constant, b a sum of eq tables) starts at every kind of position, stored at every
    /// allowed length.
    #[test]
    fn product_rounds_with_a_tail_match_dense() {
        let mut rng = TestRng(0x7a11);
        for m in [1usize, 2, 4, 5, 7, 9] {
            let len = 1usize << m;
            for from in [0, 1, len / 3, len / 2, len - 1, len] {
                let terms: Vec<(K, Vec<K>)> = (0..2).map(|_| (rng.k(), rng.ks(m))).collect();
                let at = |p: usize| terms.iter().fold(zero(), |acc, (w, tau)| acc + *w * crate::eq::eq_at(tau, p));
                let ta = rng.k();
                let a: Vec<K> = (0..len).map(|p| if p < from { rng.k() } else { ta }).collect();
                let b: Vec<K> = (0..len).map(|p| if p < from { rng.k() } else { at(p) }).collect();
                let (mut c0, mut c2) = (zero(), zero());
                for p in 0..len / 2 {
                    c0 += a[2 * p] * b[2 * p];
                    c2 += (a[2 * p] + a[2 * p + 1]) * (b[2 * p] + b[2 * p + 1]);
                }
                let claim = rng.k();
                let mut p1 = jt::prover(b"tail-rounds");
                let mut pt1 = Vec::new();
                let want = product_rounds_after(&mut p1, a.clone(), b.clone(), (c0, c2), claim, 1, &mut pt1, false);
                let stored = tail_stored(from, len);
                let tail = ProductTail { constant: ta, other: EqSum(terms.clone()), constant_is_a: true };
                let (mut s0, mut s2) = (zero(), zero());
                for p in 0..stored / 2 {
                    s0 += a[2 * p] * b[2 * p];
                    s2 += (a[2 * p] + a[2 * p + 1]) * (b[2 * p] + b[2 * p + 1]);
                }
                s0 += tail.c0(stored / 2);
                assert_eq!((s0, s2), (c0, c2), "m={m} from={from}: first message");
                let mut p2 = jt::prover(b"tail-rounds");
                let mut pt2 = Vec::new();
                let got = product_rounds_tail(&mut p2, a[..stored].to_vec(), b[..stored].to_vec(), (s0, s2), claim, 1, &mut pt2, tail, len);
                assert_eq!((got, &pt2), (want, &pt1), "m={m} from={from}");
                assert_eq!(p1.narg(), p2.narg(), "m={m} from={from}: bytes");
            }
        }
    }

    /// Every component's bits sit at base + f + 2^k u (README 4.3, rv64m.md M12), for CPU and M
    /// components, and nothing outside |G|_used is set.
    #[test]
    fn pack_places_components_per_the_layout() {
        // n = 13: two groups of 64 plane chunks for the one-pass x86 packing.
        for f in [fixture(9, 61), fixture_m(10, 62), fixture(13, 64)] {
            let n = f.n;
            let private: [u64; 16] = core::array::from_fn(|i| 0x0123_4567_89ab_cdef ^ (i as u64) << 40);
            let lay = f.layout();
            let words = f.pack(&private);
            assert_eq!(words.len(), 1 << (lay.n_g - LO));
            let g = dense_g(&words);
            for &(comp, base, _) in &lay.placed {
                let k = comp.log_width();
                let rows = 1usize << lay.row_vars(comp);
                for u in [0usize, 1, 77 % rows, 4095 % rows, 4096 % rows, 4097 % rows, rows - 1].into_iter().filter(|&u| u < rows) {
                    for b in 0..(1usize << k) {
                        let idx = base + b + (u << k);
                        let want = match comp {
                            Component::IncReg => (f.trace.cycles[u].inc_reg >> b) & 1 == 1,
                            Component::IncRam => (f.trace.cycles[u].inc_ram >> b) & 1 == 1,
                            Component::Pi => (private[(b + 64 * u) / 64] >> (b % 64)) & 1 == 1,
                            c if c.is_m() => {
                                let blk = f.mcircuit.blocks.iter().find(|x| Some(x.name.as_str()) == c.z_block()).unwrap();
                                (f.mplanes.word(blk.base + b, u >> 6) >> (u & 63)) & 1 == 1
                            }
                            c => {
                                let blk = f.circuit.blocks.iter().find(|x| Some(x.name.as_str()) == c.z_block()).unwrap();
                                f.bit(blk.base + b, u)
                            }
                        };
                        assert_eq!(g[idx] == one(), want, "{comp:?} u={u} b={b}");
                    }
                }
            }
            let m_bits = if f.l == crate::mtable::NO_TABLE { 0 } else { 416 * (1 << f.l) };
            assert_eq!(lay.used_bits, crate::columns::COMMITTED_BITS_PER_CYCLE * (1 << n) + m_bits + 1024);
            for i in lay.used_bits..g.len() {
                assert_eq!(g[i], zero());
            }
        }
    }

    /// The placement rule, never a closed formula (review finding 3): sizes descending,
    /// ties CPU first, each base a multiple of its size; for l <= 4 PI is preceded by a gap.
    #[test]
    fn layout_follows_the_placement_rule() {
        for (n, l) in [(17usize, 1usize), (17, 4), (17, 8), (17, 12), (17, 13), (22, 20), (24, 23)] {
            let lay = GLayout::new(n, l);
            let mut end = 0;
            for w in lay.placed.windows(2) {
                assert!(w[0].2 >= w[1].2 || w[1].0 == Component::Pi);
            }
            for &(_, base, size) in &lay.placed {
                assert_eq!(base % (1 << size), 0);
                assert!(base >= end);
                end = base + (1 << size);
            }
            assert_eq!(lay.used_bits, end);
            assert_eq!(lay.n_g, n + 8 + (l + 4 >= n) as usize, "n={n} l={l}");
        }
        // l = 1: the M components total 832 bits; PI starts at the next multiple of 1024.
        let lay = GLayout::new(17, 1);
        assert_eq!(lay.of(Component::Pi).0, 232 * (1 << 17) + 1024);
        // No M table (an image without M operations): the CPU components and PI only, n_G = n + 8.
        let lay = GLayout::new(17, crate::mtable::NO_TABLE);
        assert!(lay.placed.iter().all(|p| !p.0.is_m()));
        assert_eq!((lay.of(Component::Pi).0, lay.used_bits, lay.n_g), (232 << 17, (232 << 17) + 1024, 25));
    }

    fn honest_claims(f: &Fixture, words: &[u128], rng: &mut TestRng) -> Vec<Claim> {
        let lay = f.layout();
        let g = dense_g(words);
        let mut out = Vec::new();
        for &(comp, _, _) in &lay.placed {
            let rv = lay.row_vars(comp);
            let r_shared = rng.ks(rv);
            for variant in 0..3 {
                let k = comp.log_width();
                let point: Vec<K> = match variant {
                    0 => rng.ks(k + rv),
                    1 => {
                        let mut p = bits_point(0, k);
                        p.extend_from_slice(&r_shared);
                        p
                    }
                    _ => {
                        let mut p = rng.ks(k);
                        p.extend(bits_point((1 << rv) - 1, rv));
                        p
                    }
                };
                let c = Claim { poly: Poly::Committed(comp), point, value: zero() };
                let z = lift(&c, &lay);
                let value = mle(&g, &z);
                out.push(Claim { value, ..c });
            }
        }
        out
    }

    #[test]
    fn batch_roundtrip_ends_in_a_true_bit_claim() {
        let f = fixture_m(10, 62);
        let words = f.pack(&[7u64; 16]);
        let mut rng = TestRng(62);
        let claims = honest_claims(&f, &words, &mut rng);
        let lay = f.layout();
        let mut p = jt::prover(b"mosaic");
        let gp = batch_prove(&mut p, &words, &claims, &lay).unwrap();
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"mosaic", &narg);
        let gv = batch_verify(&mut v, &claims, &lay).unwrap();
        v.finish().unwrap();
        assert_eq!(gp, gv);
        assert_eq!(gv.r_g.len(), lay.n_g);
        assert_eq!(gv.v_g, mle(&dense_g(&words), &gv.r_g));
    }

    #[test]
    fn provers_match_the_reference_bytes() {
        let mut rng = TestRng(66);
        for (n, seed, random_words) in [(9usize, 65u64, true), (10, 66, false), (11, 67, true)] {
            let f = fixture(n, seed);
            let private: [u64; 16] = core::array::from_fn(|i| 0x5555_aaaa_0f0f_f0f0 ^ (i as u64) << 33);
            let mut words = f.pack(&private);
            if random_words {
                words.iter_mut().for_each(|w| *w = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128);
            }
            let claims = honest_claims(&f, &words, &mut rng);
            let lay = f.layout();
            let run = |fast: bool| {
                let mut p = jt::prover(b"mosaic-reference");
                let g = if fast { batch_prove(&mut p, &words, &claims, &lay).unwrap() } else { reference::batch_prove(&mut p, &words, &claims, &lay).unwrap() };
                (p.narg().to_vec(), g)
            };
            assert_eq!(run(true), run(false), "n={n}");
        }
    }

    /// Padding-aware: random words with a constant run ending every component region (the whole
    /// region, half of it, one pair, one word, an odd start, none) give the reference prover's bytes.
    #[test]
    fn region_tails_match_the_reference_bytes() {
        let mut rng = TestRng(69);
        for (n, seed, honest) in [(9usize, 70u64, false), (11, 71, false), (12, 72, true), (13, 73, false)] {
            let f = fixture(n, seed);
            let lay = f.layout();
            let mut words = f.pack(&[0; 16]);
            if honest {
                let claims = honest_claims(&f, &words, &mut rng);
                let run = |fast: bool| {
                    let mut p = jt::prover(b"mosaic-tails");
                    let g = if fast { batch_prove(&mut p, &words, &claims, &lay).unwrap() } else { reference::batch_prove(&mut p, &words, &claims, &lay).unwrap() };
                    (p.narg().to_vec(), g)
                };
                assert_eq!(run(true), run(false), "n={n} honest");
                continue;
            }
            words.iter_mut().for_each(|w| *w = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128);
            for (k, &(_, base, size)) in lay.placed.iter().enumerate() {
                let (s, e) = (base / 128, base / 128 + ((1usize << size) / 128).max(1));
                let len = e - s;
                let run = [len, len / 2, 2, 1, (len / 3) | 1, 0][k % 6].min(len);
                let last = words[e - 1];
                words[e - run..e].iter_mut().for_each(|w| *w = last);
            }
            let claims = honest_claims(&f, &words, &mut rng);
            let run = |fast: bool| {
                let mut p = jt::prover(b"mosaic-tails");
                let g = if fast { batch_prove(&mut p, &words, &claims, &lay).unwrap() } else { reference::batch_prove(&mut p, &words, &claims, &lay).unwrap() };
                (p.narg().to_vec(), g)
            };
            assert_eq!(run(true), run(false), "n={n}");
        }
    }

    #[test]
    fn column_bytes8_matches_the_scalar_transpose() {
        let mut rng = TestRng(68);
        for _ in 0..200 {
            let w: [u128; 8] = std::array::from_fn(|_| ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128);
            assert_eq!(column_bytes8(&w), crate::sumcheck::column_bytes(&w));
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "honest prover on a forged witness: release only")]
    fn false_claims_are_rejected() {
        let f = fixture(9, 63);
        let lay = f.layout();
        let words = f.pack(&[0; 16]);
        let mut rng = TestRng(63);
        let mut claims = honest_claims(&f, &words, &mut rng);
        let mut p = jt::prover(b"mosaic");
        batch_prove(&mut p, &words, &claims, &lay).unwrap();
        let narg = p.narg().to_vec();
        claims[5].value += one();
        let mut v = jt::verifier(b"mosaic", &narg);
        assert!(batch_verify(&mut v, &claims, &lay).is_err());
        claims[5].value += one();
        let mut bad = words.clone();
        bad[3] ^= 1 << 9;
        let mut p = jt::prover(b"mosaic");
        if batch_prove(&mut p, &bad, &claims, &lay).is_ok() {
            let narg = p.narg().to_vec();
            let mut v = jt::verifier(b"mosaic", &narg);
            if let Ok(gv) = batch_verify(&mut v, &claims, &lay) {
                assert_ne!(gv.v_g, mle(&dense_g(&words), &gv.r_g));
            }
        }
    }
}

/// The kind-1 G packing against the RV64IMAC protocol's (an independent route through the same planes): without D.pc_hi and U, kind 1's
/// G is the RV64IMAC protocol's G without PI, word for word; with them, D.pc_hi's bits are its block's columns and U's are the advice
/// words, at their layout bases, and every other component keeps its bits.
#[cfg(test)]
mod kind1_tests {
    use super::*;
    use crate::mtable::NO_TABLE;

    fn bit(words: &[u128], i: usize) -> bool {
        (words[i / 128] >> (i % 128)) & 1 == 1
    }

    #[test]
    fn kind1_packing_is_rv64imac_without_pi_then_places_pc_hi_and_u() {
        let mut f = crate::testkit::fixture(crate::pcs::N_MIN, 0x9ac1);
        let (n, l, lp) = (f.n, f.l, f.lp);
        let pairs = (lp != NO_TABLE).then_some(&f.pplanes);
        let rv64imac = pack_with_pairs(&GLayout::with_pairs(n, l, lp), &f.circuit, &f.planes, &f.columns, &f.mcircuit, &f.mplanes, pairs, &[0; 16]);
        let plain = GLayout::kind1(n, l, lp, None, None);
        let k1 = pack_kind1(&plain, &f.circuit, &f.planes, &f.columns.inc_reg, &f.columns.inc_ram, &f.mcircuit, &f.mplanes, pairs, None);
        assert_eq!(k1[..], rv64imac[..k1.len()], "the RV64IMAC protocol's components, word for word");
        assert!(rv64imac[k1.len()..].iter().all(|&w| w == 0), "only PI (zero here) beyond");
        // D.pc_hi of 4 bits (a stand-in block over the first 4 columns of D.rest1) and U of 2^7 bytes.
        let rest1 = f.circuit.blocks.iter().find(|b| b.name == "direct.rest1").unwrap().clone();
        f.circuit.blocks.push(crate::circuit::Block { name: "direct.state.pc_hi".into(), size: 4, ..rest1 });
        let pairs = (lp != NO_TABLE).then_some(&f.pplanes);
        let d_u = 7u8;
        let u: Vec<u64> = (0..1u64 << (d_u - 3)).map(|j| j.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1).collect();
        let g = GLayout::kind1(n, l, lp, Some(2), Some(d_u));
        let words = pack_kind1(&g, &f.circuit, &f.planes, &f.columns.inc_reg, &f.columns.inc_ram, &f.mcircuit, &f.mplanes, pairs, Some(&u));
        let (hi, _) = g.of(Component::PcHi(2));
        let (r1, _) = g.of(Component::Rest1);
        for j in 0..1usize << n {
            for c in 0..4 {
                assert_eq!(bit(&words, hi + c + 4 * j), bit(&words, r1 + c + 16 * j), "D.pc_hi column {c}, cycle {j}");
            }
        }
        let (ub, _) = g.of(Component::U);
        for (j, &w) in u.iter().enumerate() {
            for o in 0..64 {
                assert_eq!(bit(&words, ub + o + 64 * j), (w >> o) & 1 == 1, "U bit {o} of word {j}");
            }
        }
        // Every RV64IMAC component keeps its bits at its own base in either layout.
        for &(c, base, size) in &plain.placed {
            let (b, s) = g.of(c);
            assert_eq!(s, size);
            for i in (0..1usize << size).step_by(97) {
                assert_eq!(bit(&words, b + i), bit(&k1, base + i), "{c:?} bit {i}");
            }
        }
    }
}

