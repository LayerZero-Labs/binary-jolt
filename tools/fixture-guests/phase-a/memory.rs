#![cfg_attr(feature = "guest", no_std)]
#[jolt::provable(heap_size = 32768, max_trace_length = 65536)]
fn workload(n:u64,seed:u64)->u64 { let mut a=[0u64;16]; for (i,v) in a.iter_mut().enumerate() { *v=seed^((i as u64)<<7)^((i as u64)<<19); } let mut x=seed; for i in 0..n { let j=((x^i)&15) as usize; // SAFETY: j is masked to 0..16, and a lives through this read.
 let old=unsafe { core::ptr::read_volatile(&a[j]) }; x=x.wrapping_add(old)^(i<<9); // SAFETY: the same masked j indexes the live 16-word array exclusively.
 unsafe { core::ptr::write_volatile(&mut a[j],(old<<1)^(x>>3)^i); } } for v in a { x^=v; } x }
