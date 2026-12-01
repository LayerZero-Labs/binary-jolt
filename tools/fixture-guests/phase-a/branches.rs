#![cfg_attr(feature = "guest", no_std)]
#[jolt::provable(heap_size = 32768, max_trace_length = 65536)]
fn workload(n:u64,seed:u64)->u64 { let mut x=seed; for i in 0..n { if (x^(i<<1))&1 !=0 { x=(x<<3).wrapping_add(i).wrapping_add(17); } else { x=(x>>1)^(i<<11)^0xd1b5; } x^=x<<5; } x }
