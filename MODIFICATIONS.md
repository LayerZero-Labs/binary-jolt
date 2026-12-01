# Modifications to Jolt

This repository is a fork of [Jolt](https://github.com/a16z/jolt) at commit `92688c2d4618a84e2012cc72c1c46fc2bb1b587b`. Jolt is
Copyright (c) a16z and dual licensed under the MIT License (`LICENSE-MIT`) and the Apache License, Version 2.0
(`LICENSE-APACHE`); some of its crates declare `MIT` only. Jolt's own copyright, licence and attribution notices are
kept in every file that carries them.

Every file below was taken from Jolt at that commit and changed by LayerZero Labs in 2026 (Apache License 2.0,
section 4(b)). 769 other Jolt files are included unchanged. Every other file in this repository that is not under
`third-party/` was written for binary-jolt, except the Akita files `NOTICE` lists
(`crates/binary-jolt/src/akita_catalog/`). The changes to the vendored third-party code are listed in
`third-party/*/MODIFICATIONS.md`. Jolt's prover, verifier, guest SDK and examples are not included: the workspace
keeps the Jolt crates binary-jolt builds on (the tracer, the guest platform and inline crates, and shared crates for
algebra, transcripts and RISC-V programs).

| File | Change |
| --- | --- |
| `.cargo/audit.toml` | drops the advisory exemption that only the removed signature-recovery example needed |
| `.gitattributes` | turns off line-ending conversion for every file (hashed and embedded files must keep their bytes) |
| `.gitignore` | adds ignore patterns for local build outputs |
| `.gitmodules` | replaced: declares only the `third-party/jolt` submodule (Jolt's own submodule entries are not included) |
| `Cargo.lock` | regenerated for the trimmed workspace |
| `Cargo.toml` | workspace: trimmed to the Jolt crates binary-jolt builds on (no prover, verifier, guest SDK or examples, so no Akita dependency) and excludes the `third-party/jolt` submodule |
| `LICENSE-MIT` | adds the LayerZero Labs copyright line; Jolt's is kept |
| `README.md` | replaced by binary-jolt's README (Jolt's licensing statement is carried in NOTICE) |
| `common/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-algebra/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-algebra/benches/binary_kernels.rs` | adds benchmarks for the new binary-field kernels |
| `crates/jolt-algebra/build.rs` | tracks the Fp64 certification inputs when the proof-linkage feature uses them |
| `crates/jolt-algebra/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-algebra/src/algebra.rs` | documentation link fix |
| `crates/jolt-algebra/src/binary/accumulator.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/f128.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/kernels.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/mod.rs` | adds GF(2^128) operations binary-jolt uses and uses an Itoh–Tsujii addition chain for binary-field inversion |
| `crates/jolt-algebra/src/binary/portable.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/tests.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-field/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-poly/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-poly/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-poly/src/split_eq.rs` | split-eq tables over the binary field |
| `crates/jolt-program/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-riscv/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-transcript/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-transcript/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-transcript/src/grind_bits.rs` | adds the computation of proof-of-work bits per Fiat-Shamir challenge from its loss factor, with tests |
| `crates/jolt-transcript/src/lib.rs` | exports the grinding-bits module, a full-prefix helper and the prover's proof-of-work API |
| `crates/jolt-transcript/src/pow.rs` | adds a configurable proof-of-work search for the prover |
| `crates/jolt-transcript/src/prover.rs` | the proof-of-work search starts from the sponge state |
| `crates/jolt-utils/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/bigint/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/blake2/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/blake3/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/fixtures/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/grumpkin/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/keccak256/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/ntt/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/p256/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/sdk/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/secp256k1/Cargo.toml` | marks the package `publish = false` |
| `jolt-inlines/sha2/Cargo.toml` | marks the package `publish = false` |
| `jolt-platform/Cargo.toml` | marks the package `publish = false` |
| `jolt-platform/src/size_class_alloc.rs` | the module comment describes the allocator's motivation without the upstream workload and its figures |
| `tracer/Cargo.toml` | marks the package `publish = false` |
| `tracer/fuzz/Cargo.toml` | marks the package `publish = false` |
| `tracer/src/lib.rs` | the muldiv test guest is read from the committed corpus (`tests/fixtures/jolt-guests`) instead of being built with Jolt's CLI |

Removed from the fork (not in this repository):

- `examples/sig-recovery/`: Jolt's signature-recovery example (guest and host)
