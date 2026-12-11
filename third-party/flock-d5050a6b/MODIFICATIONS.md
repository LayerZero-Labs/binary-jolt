# Modifications to Flock

This directory is a copy of [Flock](https://github.com/succinctlabs/flock) at commit
`d5050a6baaccec3270c0609dd74c9f8d75dd5f24`. Flock is Copyright (c) 2026 Succinct Labs, Benedikt Bunz, and William
Wang, and dual licensed under the MIT License (`LICENSE-MIT`) and the Apache License, Version 2.0 (`LICENSE-APACHE`).
Files derived from Binius64 keep "Copyright 2025 The Binius Developers" and "Copyright 2025 Irreducible, Inc.", and
`crates/flock-core/src/pcs/ligerito.rs` (derived from bolt-rs) keeps "Copyright (c) 2026 Bain Capital Crypto, LP and
Ron Rothblum". Those headers are unchanged.

Only part of Flock is included: the crates magnetar links (`flock-core`, `flock-field`, `flock-hash`,
`flock-merkle`, `flock-multilinear`, `flock-parallel`, `flock-transcript`), `cuda-ghash/`, the licences, the README,
the workspace manifest and `docs/128-bit-grinding-audit.md`. The files below were changed by LayerZero Labs in 2026
(Apache License 2.0, section 4(b)); each change is marked `NULLSTAR FORK` in the source, except the comment edit
noted below. All other included files are unchanged.

| File | Change |
| --- | --- |
| `crates/flock-core/src/pcs/ligerito/extension.rs` | every out-of-domain point of a recursive level is drawn before any out-of-domain answer is absorbed, in the prover and the verifier (transcript order only) |
| `crates/flock-core/src/pcs/ligerito/extension.rs` | the verifier's final residual check builds its split basis from initialized values (`split_basis_initialized`) instead of `split_basis`, whose buffer length is set before its elements are written; same values |
| `crates/flock-core/src/pcs.rs` | a single claim gets no batching coefficient (γ = 1, nothing drawn), in the mixed and merged openings, prover and verifier; packed-direct claims given as `EqPoint` are combined from two factored eq tables instead of a dense table (same bytes, less memory) |
| `crates/flock-core/src/pcs/ligerito.rs` | adds `LigeritoLevelConfig::refresh_diagnostics`, which recomputes a level's declared diagnostics after its query counts and grinding are re-derived; drops one word from a comment on `soundcalc`'s convention (no code change, no marker) |
| `Cargo.toml` | the workspace lists only the included crates |
| `crates/flock-core/src/zerocheck/univariate_skip_optimized.rs` | accepts pairs of 64-bit lane words in the first univariate zerocheck round and shares the window accumulation kernel |
| `crates/flock-core/src/pcs/commit.rs`, `crates/flock-core/src/ntt/additive_ntt_f128.rs` | builds the Merkle tree a half-coset at a time and regenerates queried rows from the message |
| `crates/flock-core/src/pcs.rs`, `crates/flock-core/src/pcs/ligerito.rs`, `crates/flock-core/src/pcs/ligerito/extension.rs` | opens the tree from stored or regenerated rows, combines factored claims in blocks and releases the input basis before allocating the folded witness |
| `crates/flock-core/src/zerocheck/univariate_skip_optimized.rs` | generates Keccak blocks in worker-local storage and extends the reduced polynomial once |
| `FORK.md` | added: notes on the changes above |
| `fork.diff` | added: the changes above as one patch against the upstream commit (how it is produced: `FORK.md`) |
