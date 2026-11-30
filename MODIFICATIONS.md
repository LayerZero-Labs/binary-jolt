# Modifications to Jolt

This repository is a fork of [Jolt](https://github.com/a16z/jolt) at commit `92688c2d4618a84e2012cc72c1c46fc2bb1b587b`. Jolt is
Copyright (c) a16z and dual licensed under the MIT License (`LICENSE-MIT`) and the Apache License, Version 2.0
(`LICENSE-APACHE`); some of its crates declare `MIT` only. Jolt's own copyright, licence and attribution notices are
kept in every file that carries them.

Every file below was taken from Jolt at that commit and changed by LayerZero Labs in 2026 (Apache License 2.0,
section 4(b)). 1809 other Jolt files are included unchanged. Every other file in this repository that is not under
`third-party/` was written for binary-jolt. The changes to the vendored third-party code are listed in
`third-party/*/MODIFICATIONS.md`.

| File | Change |
| --- | --- |
| `.cargo/audit.toml` | drops the advisory exemption that only the removed signature-recovery example needed |
| `.gitignore` | adds ignore patterns for local build outputs |
| `.gitmodules` | replaced: declares only the `third-party/jolt` submodule (Jolt's own submodule entries are not included) |
| `Cargo.lock` | regenerated for the workspace changes |
| `Cargo.toml` | workspace: adds binary-jolt's crates and features, declares the licence as `MIT OR Apache-2.0`, points the Akita dependency at the binary-jolt-compatible branch, and excludes the `third-party/jolt` submodule |
| `LICENSE-MIT` | adds the LayerZero Labs copyright line; Jolt's is kept |
| `README.md` | replaced by binary-jolt's README (Jolt's licensing statement is carried in NOTICE) |
| `common/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-akita/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-akita/src/configs.rs` | follows the Akita version binary-jolt uses (the fold-challenge configuration type) |
| `crates/jolt-algebra/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-algebra/benches/binary_kernels.rs` | adds benchmarks for the new binary-field kernels |
| `crates/jolt-algebra/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-algebra/src/algebra.rs` | documentation link fix |
| `crates/jolt-algebra/src/binary/accumulator.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/f128.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/kernels.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/mod.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/portable.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-algebra/src/binary/tests.rs` | adds GF(2^128) operations binary-jolt uses (multiplication by x and by a 64-bit polynomial, accumulator fused multiply-adds), with tests |
| `crates/jolt-claims-derive/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-claims-derive/src/lib.rs` | derive macro support for the new claim identifiers |
| `crates/jolt-claims-derive/src/tests.rs` | tests for the derive macro changes |
| `crates/jolt-claims/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-claims/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-claims/src/protocols/composed/claims.rs` | claims for the binary-field protocol |
| `crates/jolt-claims/src/protocols/composed/ids.rs` | claim identifiers for the binary-field protocol |
| `crates/jolt-claims/src/protocols/composed/mod.rs` | module export |
| `crates/jolt-crypto/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-crypto/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-dory/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-dory/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-field/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-host/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-kernels-derive/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-kernels-derive/src/lib.rs` | derive macro support for the binary-field kernels |
| `crates/jolt-kernels-derive/src/tests.rs` | tests for the derive macro changes |
| `crates/jolt-kernels/Cargo.toml` | dependency features |
| `crates/jolt-kernels/src/backend.rs` | kernel backend over the binary field |
| `crates/jolt-kernels/src/lib.rs` | module export |
| `crates/jolt-kernels/src/opening.rs` | binary-field opening kernel |
| `crates/jolt-kernels/src/optimized/booleanity.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/booleanity/bulk.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/bytecode_read_raf.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/hamming_weight_claim_reduction.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/inc_claim_reduction.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/instruction_ra_virtualization/categorical.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/instruction_read_raf.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/lazy_ra.rs` | lazy read-address kernels over the binary field |
| `crates/jolt-kernels/src/optimized/lazy_ra/paired.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/mod.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/ram_hamming_booleanity.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/ram_ra_virtualization.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/ram_trace.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/ram_val_check.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/registers_claim_reduction.rs` | kernels adapted to the binary field |
| `crates/jolt-kernels/src/optimized/support.rs` | kernel support routines over the binary field |
| `crates/jolt-kernels/src/reference/naive.rs` | reference kernels extended for the binary field |
| `crates/jolt-lookup-tables/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-lookup-tables/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-openings/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-openings/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-poly/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-poly/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-poly/src/split_eq.rs` | split-eq tables over the binary field |
| `crates/jolt-profiling/Cargo.toml` | dependency features |
| `crates/jolt-program/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-prover/Cargo.toml` | dependencies for the binary-field stages |
| `crates/jolt-prover/src/driver.rs` | prover driver adapted to the binary-field stages |
| `crates/jolt-prover/src/lib.rs` | module export |
| `crates/jolt-prover/src/stages/drivers.rs` | stage drivers for the binary-field prover |
| `crates/jolt-r1cs/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-riscv/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-sumcheck/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-sumcheck/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-sumcheck/src/batch.rs` | batched sumcheck takes the grinding schedule |
| `crates/jolt-sumcheck/src/pow.rs` | adds proof-of-work grinding before sumcheck challenges |
| `crates/jolt-sumcheck/tests/external-consumer/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-transcript/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-transcript/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-transcript/src/grind_bits.rs` | adds the computation of proof-of-work bits per Fiat-Shamir challenge from its loss factor, with tests |
| `crates/jolt-transcript/src/lib.rs` | exports the grinding-bits module, a full-prefix helper and the prover's proof-of-work API |
| `crates/jolt-transcript/src/pow.rs` | adds a configurable proof-of-work search for the prover |
| `crates/jolt-transcript/src/prover.rs` | the proof-of-work search starts from the sponge state |
| `crates/jolt-utils/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-verifier-derive/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-verifier-derive/src/lib.rs` | derive macro support for the binary-field verifier stages |
| `crates/jolt-verifier/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-verifier/fuzz/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-verifier/src/stages/ids.rs` | stage identifiers for the binary-field verifier |
| `crates/jolt-verifier/src/stages/zk/blindfold/mod.rs` | verifier stage adapted to the binary field |
| `crates/jolt-verifier/src/stages/zk/blindfold/stage2.rs` | verifier stage adapted to the binary field |
| `crates/jolt-verifier/src/stages/zk/blindfold/stage4.rs` | verifier stage adapted to the binary field |
| `crates/jolt-verifier/src/stages/zk/blindfold/stage5.rs` | verifier stage adapted to the binary field |
| `crates/jolt-verifier/src/stages/zk/blindfold/stage6a.rs` | verifier stage adapted to the binary field |
| `crates/jolt-verifier/src/stages/zk/blindfold/stage6b.rs` | verifier stage adapted to the binary field |
| `crates/jolt-witness-derive/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-witness/Cargo.toml` | marks the package `publish = false` |
| `crates/jolt-zk/Cargo.toml` | marks the package `publish = false` |
| `examples/advice-consumer/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/advice-demo/Cargo.toml` | marks the package `publish = false` |
| `examples/advice-demo/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/akita-recursion/Cargo.toml` | marks the package `publish = false` |
| `examples/akita-recursion/advice-guest/Cargo.toml` | marks the package `publish = false` |
| `examples/akita-recursion/external-guest/Cargo.toml` | marks the package `publish = false` |
| `examples/akita-recursion/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/akita-recursion/replay/Cargo.toml` | marks the package `publish = false` |
| `examples/alloc/Cargo.toml` | marks the package `publish = false` |
| `examples/alloc/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/backtrace/Cargo.toml` | marks the package `publish = false` |
| `examples/backtrace/guest-nostd/Cargo.toml` | marks the package `publish = false` |
| `examples/backtrace/guest-std/Cargo.toml` | marks the package `publish = false` |
| `examples/btreemap/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/btreemap/host/Cargo.toml` | marks the package `publish = false` |
| `examples/collatz/Cargo.toml` | marks the package `publish = false` |
| `examples/collatz/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/fibonacci/Cargo.toml` | marks the package `publish = false` |
| `examples/fibonacci/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/field-limbs/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/field-ops/Cargo.toml` | marks the package `publish = false` |
| `examples/field-ops/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/hash-bench/Cargo.toml` | marks the package `publish = false` |
| `examples/hash-bench/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/large-alloc/Cargo.toml` | marks the package `publish = false` |
| `examples/large-alloc/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/malloc/Cargo.toml` | marks the package `publish = false` |
| `examples/malloc/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/memory-ops/Cargo.toml` | marks the package `publish = false` |
| `examples/memory-ops/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/merkle-tree-save/Cargo.toml` | marks the package `publish = false` |
| `examples/merkle-tree/Cargo.toml` | marks the package `publish = false` |
| `examples/merkle-tree/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/modinv/Cargo.toml` | marks the package `publish = false` |
| `examples/modinv/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/muldiv/Cargo.toml` | marks the package `publish = false` |
| `examples/muldiv/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/multi-function/Cargo.toml` | marks the package `publish = false` |
| `examples/multi-function/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/overflow/Cargo.toml` | marks the package `publish = false` |
| `examples/overflow/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/p256-ecdsa-verify/Cargo.toml` | marks the package `publish = false` |
| `examples/p256-ecdsa-verify/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/random/Cargo.toml` | marks the package `publish = false` |
| `examples/random/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/recover-ecdsa/Cargo.toml` | marks the package `publish = false` |
| `examples/recover-ecdsa/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/recursion/Cargo.toml` | marks the package `publish = false` |
| `examples/recursion/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/run_ci_benchmarks.sh` | drops the removed signature-recovery example from the exclusion list |
| `examples/secp256k1-ecdsa-verify/Cargo.toml` | marks the package `publish = false` |
| `examples/secp256k1-ecdsa-verify/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/sha2-chain/Cargo.toml` | marks the package `publish = false` |
| `examples/sha2-chain/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/sha2-ex/Cargo.toml` | marks the package `publish = false` |
| `examples/sha2-ex/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/sha3-chain/Cargo.toml` | marks the package `publish = false` |
| `examples/sha3-chain/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/sha3-ex/Cargo.toml` | marks the package `publish = false` |
| `examples/sha3-ex/guest/Cargo.toml` | marks the package `publish = false` |
| `examples/stdlib/Cargo.toml` | marks the package `publish = false` |
| `examples/stdlib/guest/Cargo.toml` | marks the package `publish = false` |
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
| `jolt-sdk/Cargo.toml` | marks the package `publish = false` |
| `jolt-sdk/macros/Cargo.toml` | marks the package `publish = false` |
| `tracer/Cargo.toml` | marks the package `publish = false` |
| `tracer/fuzz/Cargo.toml` | marks the package `publish = false` |

Removed from the fork (not in this repository):

- `examples/sig-recovery/`: Jolt's signature-recovery example (guest and host)
