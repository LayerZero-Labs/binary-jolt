#![cfg_attr(feature = "guest", no_std)]
#[jolt::provable(heap_size = 32768, max_trace_length = 65536)]
fn workload(n:u64,seed:u64)->u64 { let mut x=seed; for i in 0..n { x=x.wrapping_add(i^0x9e37); x^=x<<7; x^=x>>9; } x }
