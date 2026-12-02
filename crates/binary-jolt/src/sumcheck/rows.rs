//! Low-variable folding of interleaved rows and scratch storage for streamed writes.

use crate::protocol::K;
use crate::simd::{Mul, V};

/// Fold positions 2p, 2p+1 of interleaved tables (`width` values per position) into position p,
/// in place, for p in `range` ascending. Position p overwrites the rows of position p, which the
/// caller has already folded into position p/2 (or, for p = 0, reads first).
///
/// # Safety
/// `base` points to at least 2 * range.end * width values, no other thread touches the rows of
/// positions `range` or 2 * range, and every position in p / 2 for p in `range`, p > 0, outside
/// `range` has been folded already.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
pub(super) unsafe fn fold_rows_in_place(base: *mut u128, range: std::ops::Range<usize>, width: usize, r: K) {
    let m = Mul::new(r);
    for p in range {
        // Value c of position p from values c of positions 2p and 2p + 1. For p = 0 the output
        // row is the first input row: each value is read before it is overwritten.
        // SAFETY: positions up to 2 range.end - 1 lie in the buffer, and the caller owns them.
        for c in 0..width {
            let x0 = V::load(base.add(2 * p * width + c));
            let x1 = V::load(base.add((2 * p + 1) * width + c));
            x0.add(m.mul(x0.add(x1))).store(base.add(p * width + c));
        }
    }
}

/// `fold_rows_in_place` with four values per ZMM product (see [`fold_rows_x4`]). The batched
/// reads of a step (positions 2p .. 2p + 2s) all precede its writes (positions p .. p + s), and
/// the positions it writes, other than those it reads, were read by earlier steps.
///
/// # Safety
/// As `fold_rows_in_place`.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub(super) unsafe fn fold_rows_in_place(base: *mut u128, range: std::ops::Range<usize>, width: usize, r: K) {
    fold_rows_x4(base, base, range, width, r)
}

/// Position p of `dst` (`width` values) from positions 2p, 2p + 1 of `src`, for p in `range`
/// ascending, on ZMM registers: four positions per product for width 1, two for width 2, else
/// four values of a position per product and the last width mod 4 one at a time.
///
/// # Safety
/// `src` holds positions up to 2 range.end - 1 and `dst` up to range.end - 1. When they overlap,
/// `dst == src` and every position written was read before (as `fold_rows_in_place`).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
unsafe fn fold_rows_x4(src: *const u128, dst: *mut u128, range: std::ops::Range<usize>, width: usize, r: K) {
    use crate::simd::{Mul4, V4};
    let m = Mul::new(r);
    let m4 = Mul4::splat(&m);
    let mut p = range.start;
    match width {
        1 => {
            while p + 4 <= range.end {
                let (a, b) = (V4::load(src.add(2 * p)), V4::load(src.add(2 * p + 4)));
                m4.fold(V4::evens(a, b), V4::odds(a, b)).store(dst.add(p));
                p += 4;
            }
        }
        2 => {
            while p + 2 <= range.end {
                let (a, b) = (V4::load(src.add(4 * p)), V4::load(src.add(4 * p + 4)));
                m4.fold(V4::low_halves(a, b), V4::high_halves(a, b)).store(dst.add(2 * p));
                p += 2;
            }
        }
        w if w % 4 == 2 => {
            // Two positions per step (2w values, w / 2 ZMM products): position p's chunks, the
            // chunk straddling p and p + 1 (two 32-byte halves), then position p + 1's chunks.
            // From p = 2 on a step's writes (positions p, p + 1) miss its reads (2p .. 2p + 4), so
            // in place too; positions 0 and 1 go one at a time.
            let h = w - 2;
            let one = |p: usize| {
                let (s0, s1, d) = (src.add(2 * p * w), src.add((2 * p + 1) * w), dst.add(p * w));
                for c in (0..h).step_by(4) {
                    m4.fold(V4::load(s0.add(c)), V4::load(s1.add(c))).store(d.add(c));
                }
                for c in h..w {
                    m.fold(V::load(s0.add(c)), V::load(s1.add(c))).store(d.add(c));
                }
            };
            while p < range.end && p < 2 {
                one(p);
                p += 1;
            }
            while p + 2 <= range.end {
                let (a, b, d) = (src.add(2 * p * w), src.add((2 * p + 2) * w), dst.add(p * w));
                for c in (0..h).step_by(4) {
                    m4.fold(V4::load(a.add(c)), V4::load(a.add(w + c))).store(d.add(c));
                }
                m4.fold(V4::load2(a.add(h), b), V4::load2(a.add(w + h), b.add(w))).store(d.add(h));
                for c in (2..w).step_by(4) {
                    m4.fold(V4::load(b.add(c)), V4::load(b.add(w + c))).store(d.add(w + c));
                }
                p += 2;
            }
        }
        _ => {
            let w4 = width & !3;
            while p < range.end {
                let (s0, s1, d) = (src.add(2 * p * width), src.add((2 * p + 1) * width), dst.add(p * width));
                for c in (0..w4).step_by(4) {
                    m4.fold(V4::load(s0.add(c)), V4::load(s1.add(c))).store(d.add(c));
                }
                for c in w4..width {
                    m.fold(V::load(s0.add(c)), V::load(s1.add(c))).store(d.add(c));
                }
                p += 1;
            }
        }
    }
    while p < range.end {
        for c in 0..width {
            m.fold(V::load(src.add(2 * p * width + c)), V::load(src.add((2 * p + 1) * width + c))).store(dst.add(p * width + c));
        }
        p += 1;
    }
}
/// Fold the low variable of interleaved tables (`width` raw values per position) by r: position p
/// of `dst` from positions 2p, 2p+1 of `src`, for dst positions p0 .. p0 + dst.len() / width.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub(super) fn fold_rows(src: &[u128], dst: &mut [u128], p0: usize, width: usize, r: K) {
    let rows = dst.len() / width;
    assert!(src.len() >= 2 * (p0 + rows) * width);
    // SAFETY: src holds positions 2 p0 .. 2 (p0 + rows) and dst positions p0 .. p0 + rows
    // (relative to its start); they do not overlap.
    unsafe { fold_rows_x4(src[2 * p0 * width..].as_ptr(), dst.as_mut_ptr(), 0..rows, width, r) }
}

/// Fold the low variable of interleaved tables (`width` raw values per position) by r: position p
/// of `dst` from positions 2p, 2p+1 of `src`, for dst positions p0 .. p0 + dst.len() / width.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
pub(super) fn fold_rows(src: &[u128], dst: &mut [u128], p0: usize, width: usize, r: K) {
    let m = Mul::new(r);
    let s = &src[2 * p0 * width..];
    for (p, row) in dst.chunks_exact_mut(width).enumerate() {
        let (a, b) = (&s[2 * p * width..(2 * p + 1) * width], &s[(2 * p + 1) * width..(2 * p + 2) * width]);
        for c in 0..width {
            let (x0, x1) = (V::at_raw(a, c), V::at_raw(b, c));
            x0.add(m.mul(x0.add(x1))).put_raw(row, c);
        }
    }
}

/// Fold `filled` (2^(j+1) rows per pair, `width` raw values per row) by rs[0], .., rs[j-1] (low variable first) into
/// `dst` (2 rows per pair), through `tmp` (at least half of `filled`; unused when j = 1). The deep producers' rows at
/// their bound positions.
pub(super) fn fold_chain(filled: &mut [u128], tmp: &mut [u128], dst: &mut [u128], width: usize, rs: &[K]) {
    let mut rows = filled.len() / width;
    let (mut a, mut b): (&mut [u128], &mut [u128]) = (filled, tmp);
    for (i, &r) in rs.iter().enumerate() {
        let half = rows / 2;
        if i + 1 == rs.len() {
            fold_rows(&a[..rows * width], &mut dst[..half * width], 0, width, r);
        } else {
            fold_rows(&a[..rows * width], &mut b[..half * width], 0, width, r);
            std::mem::swap(&mut a, &mut b);
        }
        rows = half;
    }
}

/// Tables of more bytes than this are written with non-temporal stores on x86-64 (`streamed`):
/// they exceed the last-level cache, so the next pass reads them from memory anyway, and plain
/// stores would first read every line they write (half again the traffic of a fold). Unit tests
/// stream from 1 KiB, so that both paths run.
const STREAM_BYTES: usize = if cfg!(test) { 1 << 10 } else { 64 << 20 };

/// Whether a table of `len` raw values is written through `streamed` (or with non-temporal
/// stores directly).
#[inline]
pub(crate) fn streams(len: usize) -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")) && len * 16 > STREAM_BYTES
}

/// `f` on a per-thread scratch table of `len` values (stale contents), whose values then go to
/// dst .. dst + len with non-temporal stores (fenced). The scratch stays in cache, so `f` can
/// read back what it wrote.
///
/// # Safety
/// dst .. dst + len is writable and no other thread accesses it during the call.
pub(super) unsafe fn streamed<R>(dst: *mut u128, len: usize, f: impl FnOnce(&mut [u128]) -> R) -> R {
    with_scratch(len, |buf| {
        let r = f(buf);
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            crate::simd::stream_copy(dst, buf.as_ptr(), len);
            crate::simd::stream_fence();
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, len);
        r
    })
}

/// `f` on a per-thread scratch table of `len` values (stale contents).
pub(super) fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [u128]) -> R) -> R {
    thread_local!(static SCRATCH: std::cell::Cell<Vec<u128>> = const { std::cell::Cell::new(Vec::new()) });
    // Taken out while in use: a nested call on this thread (rayon work stealing inside `f`)
    // finds it empty and allocates its own.
    let mut buf = SCRATCH.with(|c| c.take());
    if buf.len() < len {
        buf.resize(len, 0);
    }
    let r = f(&mut buf[..len]);
    SCRATCH.with(|c| c.set(buf));
    r
}
