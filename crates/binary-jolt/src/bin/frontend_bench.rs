//! Run the Jolt guest frontend and replay its verifier, excluding commitments and openings.
#![allow(unexpected_cfgs)]
mod guest_bench;

#[cfg(not(binary_jolt_system_alloc))]
#[global_allocator]
static ALLOCATOR: binary_jolt::runtime::pool::RoomAllocator = binary_jolt::runtime::pool::RoomAllocator;

fn main() -> binary_jolt::pcs::Result<()> {
    guest_bench::run(&std::env::args().skip(1).collect::<Vec<_>>(), false)
}
