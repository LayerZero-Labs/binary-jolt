# Modifications to Plonky3

This directory is a copy of part of [Plonky3](https://github.com/Plonky3/Plonky3) at commit
`0d803737b681774186cd283b1fd2d8e493655c82`. Plonky3 is Copyright (c) 2022 The Plonky3 Authors and dual licensed
under the MIT License (`LICENSE-MIT`) and the Apache License, Version 2.0 (`LICENSE-APACHE`).

Only the 24 crates in the dependency closure of the crates binary-jolt's WHIR backend uses are included, and of each only
`src/`, `build.rs` and `README.md`. The changes below were made by LayerZero Labs in 2026 (Apache License 2.0,
section 4(b)). `local.diff` holds the changes the backend's protocol identity binds and `local-prover.diff` the
prover-only ones, each as one patch against the upstream commit. All other included source files are unchanged.

| File | Change |
| --- | --- |
| `binary-pcs/src/lib.rs` | exports `BitChallengeField` |
| `binary-pcs/src/whir/boolean.rs` | `verify_weighted_deferred` fails closed when the deferred closing weight refuses a point (it returned a zero weight) |
| `merkle-tree/src/merkle_tree.rs` | adds the prover-only `MerkleTree::{take_leaves, put_leaves}`, so the WHIR prover can release the committed codeword between commitment and opening and restore a bit-identical re-encoding (no transcript, proof or verifier change) |
| `sumcheck/src/ring_switch/bits/basis.rs` | the ring switch's coordinate buffer grows from 24 to 32 bytes, for a GF(2^256) challenge field |
| `sumcheck/src/ring_switch/bits/deferred.rs` | adds the read-only accessor `DeferredWeight::into_folded_parts` |
| `sumcheck/src/ring_switch/bits/claims.rs` | prover-only (`local-prover.diff`): the deferred prover computes the suffix banks of all the claims on one packing in one pass (`BitRingSwitch::suffix_bank_tensors_many`; the same banks bit for bit; no transcript, proof or verifier change) |
| `sumcheck/src/ring_switch/bits/reduction.rs` | prover-only (`local-prover.diff`): adds `BitRingSwitch::suffix_bank_tensors_many`, which computes the suffix banks of several claims on one packing in one pass over cache-sized tiles of the packing instead of a bank-major copy of the whole packing per claim (the same sums bit for bit); `suffix_bank_tensors` becomes that function on one claim, compiled for the tests only (no transcript, proof or verifier change) |
| `util/src/lib.rs` | a slice cast that builds on stable Rust 1.95 (no `maybe_uninit_slice`) |
| `*/Cargo.toml` (24 manifests) | rewritten to stand alone: workspace fields resolved, path dependencies, no dev-dependencies, benches, examples or tests, `publish = false`, and a first line pointing to this file |
| `README.md` | replaced: the vendoring notes |
| `local.diff`, `local-prover.diff`, `vendor.py` | added: the two patches, and the script that regenerates this directory from the upstream commit |
