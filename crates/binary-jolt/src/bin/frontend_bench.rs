//! Run the Jolt guest frontend and replay its verifier, excluding commitments and openings.
#![allow(unexpected_cfgs)]
#[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
mod guest_bench;

#[cfg(not(binary_jolt_system_alloc))]
#[global_allocator]
static ALLOCATOR: binary_jolt::pool::RoomAllocator = binary_jolt::pool::RoomAllocator;

#[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
fn main() -> binary_jolt::pcs::Result<()> {
    guest_bench::run(&std::env::args().skip(1).collect::<Vec<_>>(), false)
}

#[cfg(not(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock")))]
fn main() -> binary_jolt::pcs::Result<()> {
    Err("enable a PCS backend for the guest parameters".into())
}
