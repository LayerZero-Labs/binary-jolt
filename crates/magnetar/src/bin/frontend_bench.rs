//! Run the Jolt guest frontend and replay its verifier, excluding commitments and openings.
#![allow(unexpected_cfgs)]
mod guest_bench;

#[cfg(not(magnetar_system_alloc))]
#[global_allocator]
static ALLOCATOR: magnetar::runtime::pool::RoomAllocator = magnetar::runtime::pool::RoomAllocator;

fn main() -> magnetar::pcs::Result<()> {
    guest_bench::run(&std::env::args().skip(1).collect::<Vec<_>>(), false)
}
