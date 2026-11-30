#![cfg_attr(feature="guest",no_std)]
mod workloads;
#[jolt::provable(heap_size=32768,max_trace_length=65536)]
fn workload(n:u64,seed:u64)->u64 { workloads::software_sha256(n,seed) }
