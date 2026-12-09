//! Batched Keccak-f permutations over a committed input and output table.
mod circuit;
mod inner;
mod layout;
pub(crate) mod module;
mod outer;
use layout::Packing;
type State = [u64; 25];
