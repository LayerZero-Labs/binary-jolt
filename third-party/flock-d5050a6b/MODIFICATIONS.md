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
| `crates/flock-core/src/pcs.rs` | accumulate factored binding claims and ring-switch terms in the same block |
| `crates/flock-core/src/pcs/commit.rs` | read ranged inputs into the encoder buffer and skip copy-only butterflies for zero coefficient tails |
| `crates/flock-core/src/pcs/ligerito/extension.rs` | evaluate the first two folds of sparse base carriers from precomputed bit weights and calculate the L0 out-of-domain round coefficients with a factored equality table |
| `crates/flock-core/src/pcs/ligerito/{deferred_l0,extension}.rs`, `crates/flock-core/src/pcs/ligerito.rs` | preflight repeated upper-coordinate coefficient vectors, share two further transform layers for repeated triples in commitments and openings, and rebuild queried L0 leaves when the caller releases the dense codeword before opening |
| `crates/flock-core/src/pcs/ring_switch.rs` | evaluate sparse Boolean chunks by their set-bit indices and combine repeated carriers |
| `crates/flock-core/src/pcs/ligerito.rs` | adds `LigeritoLevelConfig::refresh_diagnostics`, which recomputes a level's declared diagnostics after its query counts and grinding are re-derived; drops one word from a comment on `soundcalc`'s convention (no code change, no marker) |
| `Cargo.toml` | the workspace lists only the included crates |
| `FORK.md` | added: notes on the changes above |
| `fork.diff` | added: the changes above as one patch against the upstream commit (how it is produced: `FORK.md`) |
