//! Product sumchecks over GF(2^128), binding the low variable first.

mod batch;
mod dense;
mod passes;
mod rows;

pub use batch::{ProductBatch, ProductInst};
pub use dense::{dense_product_rounds, fold_in_place, EqProduct};
pub use passes::{eq_pass, eq_pass_tail, eq_pass_waves, eq_pass_waves_tail, PassTail, BLOCK};
pub(crate) use passes::pass_blocks;
pub(crate) use rows::streams;
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub(crate) use dense::folded;

/// Cycle counters of the batch passes' parts (fill, fold, pair values, weigh, stream copies), on
/// with BINARY_JOLT_BATCH_PROF (x86-64; profiling only, printed per traced batch).
pub(crate) mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static FILL: AtomicU64 = AtomicU64::new(0);
    pub static FOLD: AtomicU64 = AtomicU64::new(0);
    pub static PAIR: AtomicU64 = AtomicU64::new(0);
    pub static WEIGH: AtomicU64 = AtomicU64::new(0);
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        cfg!(target_arch = "x86_64") && *ON.get_or_init(|| std::env::var_os("BINARY_JOLT_BATCH_PROF").is_some())
    }
    #[inline(always)]
    pub fn t() -> u64 {
        #[cfg(target_arch = "x86_64")]
        if on() {
            // SAFETY: RDTSC is baseline on x86-64.
            return unsafe { std::arch::x86_64::_rdtsc() };
        }
        0
    }
    #[inline(always)]
    pub fn add(c: &AtomicU64, t0: u64) {
        if on() {
            c.fetch_add(t().wrapping_sub(t0), Ordering::Relaxed);
        }
    }
    /// Print and reset the counters (milliseconds of thread time at the TSC rate in GHz).
    pub fn dump(label: &str) {
        if on() {
            let ghz = 4.3;
            let g = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / ghz / 1e6;
            eprintln!("[batchprof] {label} fill={:.1} fold={:.1} pair={:.1} weigh={:.1} (thread-ms)", g(&FILL), g(&FOLD), g(&PAIR), g(&WEIGH));
        }
    }
}
