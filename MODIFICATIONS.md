# Modifications to Jolt

This repository is a fork of [Jolt](https://github.com/a16z/jolt) at commit `92688c2d4618a84e2012cc72c1c46fc2bb1b587b`. Jolt is
Copyright (c) a16z and dual licensed under the MIT License (`LICENSE-MIT`) and the Apache License, Version 2.0
(`LICENSE-APACHE`); some of its crates declare `MIT` only. Jolt's own copyright, licence and attribution notices are
kept in every file that carries them.

Every file below was taken from Jolt at that commit and changed by LayerZero Labs in 2026 (Apache License 2.0,
section 4(b)). Other Jolt files are included unchanged. Every other file in this repository that is not under
`third-party/` was written for binary-jolt, except the Akita files `NOTICE` lists
(`crates/binary-jolt/src/pcs/akita/catalog/`). The changes to the vendored third-party code are listed in
`third-party/*/MODIFICATIONS.md`.

Only two Jolt crates remain in the tree, both because Akita's Jolt pin (`1976ced1`) must be redirected to them through
the `[patch]` in `crates/binary-jolt/Cargo.toml`: `crates/jolt-field` (Jolt's re-export of `jolt-algebra`) and the
`crates/jolt-transcript` fork. Everything else binary-jolt uses from Jolt is an unmodified Git dependency: the tracer,
common runtime, inline registry and RISC-V types at the execution pin `44a878f0`, and `jolt-algebra` at the fork base
`92688c2d`. Akita's `jolt-poly` resolves at Akita's own pin.

| File | Change |
| --- | --- |
| `.gitattributes` | turns off line-ending conversion for every file (hashed and embedded files must keep their bytes) |
| `.gitignore` | adds ignore patterns for local build outputs |
| `.gitmodules` | replaced: declares only the `third-party/jolt` submodule (Jolt's own submodule entries are not included) |
| `LICENSE-MIT` | adds the LayerZero Labs copyright line; Jolt's is kept |
| `README.md` | replaced by binary-jolt's README (Jolt's licensing statement is carried in NOTICE) |
| `crates/jolt-field/Cargo.toml` | marks the package `publish = false`; a standalone manifest whose `jolt-algebra` is the Git crate at `92688c2d` |
| `crates/jolt-transcript/Cargo.toml` | marks the package `publish = false`; a standalone workspace (explicit dependency versions, Jolt's workspace lints, its own `Cargo.lock`); `jolt-field` from Git at `92688c2d`; keeps only the Keccak sponge and the `solinas`/`binary` fields: drops the `bn254`, `transcript-blake2b`, `transcript-poseidon` and `blake2-inline` features, their dependencies, the arkworks `[patch]` and the benchmark |
| `crates/jolt-transcript/fuzz/Cargo.toml`, `fuzz/fuzz_targets/*.rs` | marks the package `publish = false`; Keccak only |
| `crates/jolt-transcript/src/challenge.rs`, `src/grind_bits.rs`, `src/prover.rs`, `src/verifier.rs` | without the BN254 challenge codec, the Blake2b `UniformBytes` impl and their tests and docs |
| `crates/jolt-transcript/src/full_prefix.rs`, `src/full_prefix/`, `tests/full_prefix.rs` | adds the full-prefix transcript records (Akita's `akita-transcript` re-exports `ChallengeTape`), with tests |
| `crates/jolt-transcript/src/grind_bits.rs` | adds the computation of proof-of-work bits per Fiat-Shamir challenge from its loss factor, with tests |
| `crates/jolt-transcript/src/lib.rs` | exports the grinding-bits module, the full-prefix module and the prover's proof-of-work API; no Poseidon sponge (`src/poseidon.rs` removed) or Blake2b bridge |
| `crates/jolt-transcript/src/pow.rs` | adds a configurable proof-of-work search for the prover |
| `crates/jolt-transcript/src/prover.rs` | the proof-of-work search starts from the sponge state |
| `crates/jolt-transcript/tests/` | `pow_tests.rs`: the `'static` bound of the proof-of-work search, Keccak only; `common/mod.rs`, `keccak_tests.rs` (its known vector re-pinned), `native_traits_tests.rs`, `challenge_tests.rs`: `F128` instead of BN254 `Fr`; `narg_eof_tests.rs`: Keccak instead of Blake2b; `blake2b_tests.rs`, `poseidon_tests.rs` removed |

Removed from the fork (not in this repository):

- `examples/sig-recovery/`: Jolt's signature-recovery example (guest and host)
- the root Cargo workspace and its crates `tracer`, `common`, `jolt-platform`, `jolt-inlines/{sdk,sha2,keccak256,blake2}`,
  `crates/jolt-program` and `crates/jolt-riscv`: binary-jolt imports these from Jolt at the execution pin, and no tool
  built the local copies (`tools/jolt-examples` and `tools/jolt-inlines/jolt-rows` build against a Jolt checkout)
- `crates/jolt-algebra`: replaced by the unmodified Git crate at `92688c2d`. The fork's GF(2^128) word products
  (`F128Accumulator::fmadd_word`) are `binary_jolt::field::WordAcc`; its `F128::mul_x` and `F128::mul_word` had no
  caller; its Itoh–Tsujii inversion (same results, about twice as fast per inversion) is not on a hot path
- `crates/jolt-poly`: its only change, split-eq rounds in characteristic two, had no caller (binary-jolt does not use
  `jolt-poly`, and Akita uses only its univariate types), so Akita resolves the unmodified crate at its own pin
- `.cargo/audit.toml`: an empty advisory list for the removed root workspace
