//! Frontend reductions in [`super::frontend`]. Stages consume virtual claims from the pool
//! in production order and label each output with its producer for the next reduction.

pub mod definition_layers;
pub mod multiplication;
pub mod mosaic;
pub mod next;
pub mod ram;
pub mod register;
pub mod routers;
pub mod shout;
pub mod spartan;
pub mod memory_address_trees;
pub mod register_address_trees;
