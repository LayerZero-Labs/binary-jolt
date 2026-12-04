//! Register and RAM Twist (specs/binary-jolt README 5.6 and 5.7).
//!
//! Both reductions prove read (and, for registers, write) values against a memory whose cells
//! evolve only through committed increments:
//!
//!   Val(k, o, t) = M0(k, o) + sum_{t' < t} WA(k, t') Inc(o, t'),
//!
//! with k the address, o in {0,1}^6 the bit of a 64-bit word and t the cycle. A value point
//! nu in K^6 folds the word: Val_nu(k, t) = sum_o eq(nu, o) Val(k, o, t). Each Twist runs
//!
//! 1. read(/write) checking, batched over its input claims: n cycle rounds (degree 3), then the
//!    address rounds (degree 2), ending with the prover's values at (r_k, r_t);
//! 2. Val evaluation, batched over every distinct value point: n rounds (degree 3) of
//!    sum_{t'} LT(t', r_t) WA(r_k, t') Inc_nu(t'), ending at r'.
//!
//! The prover never materializes Val(k, t). The cycle rounds run on a cycle-major sparse matrix
//! ([`sparse`]): one entry per accessed (cycle, address), adjacent cycle rows merged as each
//! cycle variable binds, so the entry count never grows. Each Twist builds the rows of its first
//! cycle rounds directly from the trace and stores the matrix only from a higher level on
//! (`register::Rows`; `ram::Rows`, from the replayed trace, which leaves out the cells that stay
//! zero, as the stored levels do). The RAM Twist runs its address rounds on the nonzero support
//! (`ram`), the register Twist on dense K-length vectors. The Val evaluation runs its first round
//! on the trace, then on T/2-length tables, binding and computing the next message in one pass;
//! the RAM Twist's, when few cycles store, runs on the pairs of cycles that hold a store until it
//! stores a level (`val_rounds_sparse`).
//! Round messages take q(1) from per-point claims (Gruen) when the input claims are given; the values sent are
//! the same as computing q(1) from the tables, so with a wrong input claim the proof fails a
//! later check instead of the first one.

mod dense;
pub(crate) mod guest_ram;
pub mod ram;
pub mod register;
pub(crate) mod sparse;
mod val;
mod word;

pub(crate) use dense::{chunk_len, fold_table};
#[cfg(all(test, feature = "pcs-whir"))]
pub(crate) use val::prove_val_eval;
pub use val::lt_eval;
pub(crate) use val::{halted_tail, prove_val_eval_tail, val_rounds, val_rounds_sparse, verify_val_eval, ValEval, SPARSE_DENSE_LEN};
pub(crate) use word::WordFold;
pub(crate) use word::{split_point, word_mle_multi, word_mle_sparse};

use crate::protocol::K;

/// Variables of a 64-bit word: value points live in K^6.
pub const WORD_VARS: usize = 6;

/// Interactive losses per challenge site (fiat-shamir.md, rows 5.6/5.7).
pub(crate) const GAMMA_LOSS: u64 = 1;
pub(crate) const CYCLE_LOSS: u64 = 3;
pub(crate) const ADDRESS_LOSS: u64 = 2;
pub(crate) const VAL_LOSS: u64 = 3;

/// The claims a Twist hands on, and the points it ended at (for the caller and for oracles).
#[derive(Clone, Debug, PartialEq)]
pub struct TwistOutput {
    /// Mosaic claims (Inc components; PI for RAM).
    pub mosaic: Vec<crate::protocol::Claim>,
    /// Address claims for the product trees (stage 9).
    pub addr: Vec<crate::protocol::EqAddrClaim>,
    /// Cycle point of read/write checking.
    pub r_t: Vec<K>,
    /// Address point of read/write checking.
    pub r_k: Vec<K>,
    /// Cycle point of the Val evaluation.
    pub r_val: Vec<K>,
    /// Val_nu(r_k, r_t) for every distinct value point, in input order, as the prover sent them.
    pub val: Vec<K>,
}

/// Phase timer, printed when MAGNETAR_TWIST_TRACE is set (benchmarks only).
pub(crate) struct Phases {
    on: bool,
    start: std::time::Instant,
    name: &'static str,
}

impl Phases {
    pub fn new(name: &'static str) -> Self {
        Phases { on: std::env::var_os("MAGNETAR_TWIST_TRACE").is_some(), start: std::time::Instant::now(), name }
    }
    pub fn mark(&mut self, phase: &str) {
        if self.on {
            eprintln!("[{}] {phase}: {:.4}s", self.name, self.start.elapsed().as_secs_f64());
            self.start = std::time::Instant::now();
        }
    }
}
