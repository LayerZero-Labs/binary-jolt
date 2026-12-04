# Modifications to Plonky3

This directory is a copy of part of [Plonky3](https://github.com/Plonky3/Plonky3) at commit
`0d803737b681774186cd283b1fd2d8e493655c82`. Plonky3 is Copyright (c) 2022 The Plonky3 Authors and dual licensed
under the MIT License (`LICENSE-MIT`) and the Apache License, Version 2.0 (`LICENSE-APACHE`).

Only the 24 crates in the dependency closure of the crates magnetar's WHIR backend uses are included, and of each only
`src/`, `build.rs` and `README.md`. The changes below were made by LayerZero Labs in 2026 (Apache License 2.0,
section 4(b)). `local.diff` holds the changes the backend's protocol identity binds and `local-prover.diff` the
prover-only ones, each as one patch against the upstream commit. All other included source files are unchanged.

| File | Change |
| --- | --- |
| `binary-dft/src/butterfly/mod.rs` | prover-only (`local-prover.diff`): adds `ButterflyField::ZERO_VEC_ALLOCATES_ZEROED`, true for `Poly64`, whose `zero_vec` is a zeroed allocation (no transcript, proof or verifier change) |
| `binary-dft/src/cache.rs` | prover-only (`local-prover.diff`): per-worker cache shares from the pool size (`CacheBudget::spread`), so a worker alone on its core gets the core's whole L2 and its slice of L3; the budget and the threads sharing one L2 come from one CPUID read and are cached together; the hardware threads are the process's, whichever thread reads them (on Linux the CPUs its main thread may run on, from `/proc/self/status`), and are read only with the crate's own `parallel` feature, which `p3-binary-pcs`'s `parallel` does not forward; the spread assumes no other work runs on the idle sibling threads, which costs time only where it does (no transcript, proof or verifier change) |
| `binary-dft/src/lch/mod.rs` | prover-only (`local-prover.diff`): a borrowed encode (`ntt_batch_borrowed`, `ntt_batch_borrowed_with`) takes a codeword of 64 MiB and more of such a field from the allocator's zeroed pages instead of a parallel zeroing pass, since the transform writes every element before it reads one (the same codeword bit for bit); tests: the codeword's zeros on both sides of the threshold, an encode into a buffer full of poison, the tile rule at a WHIR commit's shapes and over a grid of shapes and budgets, whose small matrices with a tile between the budgets' depths run against the plain transform; the budget a pool and machine give (`Schedule::for_pool`); and the spilling tile's expected depth (no transcript, proof or verifier change) |
| `binary-dft/src/lch/schedule.rs` | prover-only (`local-prover.diff`): each worker's budget is its share of the caches (`Schedule::for_pool`); the contiguous tile is the shallowest between the private and the shared budget's depth that reaches the fewest sweeps (the same butterflies with the same twiddles, each stage after the one it reads; only their grouping into passes changes; no transcript, proof or verifier change) |
| `binary-dft/src/lib.rs` | prover-only (`local-prover.diff`): `std` under `parallel`, for the hardware thread count (no transcript, proof or verifier change) |
| `binary-pcs/src/lib.rs` | exports `BitChallengeField` |
| `binary-pcs/src/whir/boolean.rs` | `verify_weighted_deferred` fails closed when the deferred closing weight refuses a point (it returned a zero weight) |
| `merkle-tree/src/merkle_tree.rs` | adds the prover-only `MerkleTree::{take_leaves, put_leaves}`, so the WHIR prover can release the committed codeword between commitment and opening and restore a bit-identical re-encoding (no transcript, proof or verifier change) |
| `sumcheck/src/ring_switch/bits/basis.rs` | the ring switch's coordinate buffer grows from 24 to 32 bytes, for a GF(2^256) challenge field |
| `sumcheck/src/ring_switch/bits/deferred.rs` | adds the read-only accessor `DeferredWeight::into_folded_parts`; prover-only (`local-prover.diff`): `ClaimHead::new`, `DeferredWeight::new`, its rounds and its folded weights work on the claims in parallel, the folded weights as one fused table (the same field sums; no transcript, proof or verifier change) |
| `sumcheck/src/ring_switch/bits/claims.rs` | prover-only (`local-prover.diff`): the deferred prover computes the suffix banks of all the claims on one packing in one pass (`BitRingSwitch::suffix_bank_tensors_many`; the same banks bit for bit; no transcript, proof or verifier change), and each claim's total from its banks in parallel over the claims (the same F_2 sums) |
| `sumcheck/src/ring_switch/bits/reduction.rs` | prover-only (`local-prover.diff`): adds `BitRingSwitch::suffix_bank_tensors_many`, which computes the suffix banks of several claims on one packing in one pass over cache-sized tiles of the packing instead of a bank-major copy of the whole packing per claim (the same sums bit for bit); `suffix_bank_tensors` becomes that function on one claim, compiled for the tests only (no transcript, proof or verifier change); the pass takes `wide.rs`'s bit-block products where they serve, and `BitRingSwitchBatch::weights_from_generators_sum` sums the claims' weight tables into one (the same sums) |
| `sumcheck/src/ring_switch/bits/mod.rs` | prover-only (`local-prover.diff`): `mod wide;` on x86-64 with GFNI, AVX-512BW and VBMI, and the test-support counters `bank_passes` (kernel and sweep bank passes; no transcript, proof or verifier change) |
| `sumcheck/src/ring_switch/bits/wide.rs` | added, prover-only (`local-prover.diff`): the suffix banks over 64-bit words as GFNI bit-block products over tiles of the packing, per-run accumulators, the same banks bit for bit (no transcript, proof or verifier change) |
| `util/src/lib.rs` | a slice cast that builds on stable Rust 1.95 (no `maybe_uninit_slice`) |
| `*/Cargo.toml` (24 manifests) | rewritten to stand alone: workspace fields resolved, path dependencies, no dev-dependencies, benches, examples or tests, `publish = false`, and a first line pointing to this file |
| `README.md` | replaced: the vendoring notes |
| `local.diff`, `local-prover.diff`, `vendor.py` | added: the two patches, and the script that regenerates this directory from the upstream commit |
