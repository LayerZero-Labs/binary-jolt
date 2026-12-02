//! Dense tables: folds of the low variable.

use crate::protocol::K;

/// Pairs per parallel task.
pub(crate) fn chunk_len(items: usize) -> usize {
    items.div_ceil(rayon::current_num_threads() * 8).max(64)
}

/// Fold the low variable of a dense table at r.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
fn fold_low(v: &[K], r: K) -> Vec<K> {
    let m = crate::simd::Mul::new(r);
    crate::pool::collect(v.len() / 2, |j| m.fold_at(v, 2 * j).get())
}

/// Fold the low variable of a dense table at r.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
fn fold_low(v: &[K], r: K) -> Vec<K> {
    crate::sumcheck::folded(v, r)
}

/// Fold a dense table in place of the old one (returned to the table pool).
pub(crate) fn fold_table(v: &mut Vec<K>, r: K) {
    let out = fold_low(v, r);
    crate::pool::give(std::mem::replace(v, out));
}
