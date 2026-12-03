//! Product sumchecks over GF(2^128), binding the low variable first.

mod batch;
mod dense;
mod passes;
pub(crate) mod product;
mod rows;
pub mod tail;

pub use batch::{gruen_round, ProductBatch, ProductInst};
pub use dense::{dense_product_rounds, fold_in_place, GruenClaim};
pub(crate) use dense::plain_msg;
pub use passes::{eq_pass_tail, PassTail};
pub(crate) use passes::pass_blocks;
pub(crate) use rows::streams;
#[cfg(zmm)]
pub(crate) use dense::folded;
