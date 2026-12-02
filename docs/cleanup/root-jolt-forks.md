# Cleanup: the root workspace and the Jolt forks

## 1. Scope

The repository-root Cargo workspace (`Cargo.toml`, `Cargo.lock`), the Jolt crates it held (`crates/jolt-{algebra,field,poly,
transcript,program,riscv}`, `tracer/`, `common/`, `jolt-platform/`, `jolt-inlines/*`), `MODIFICATIONS.md`, `NOTICE`,
`.cargo/audit.toml`, and the dependency and `[patch]` sections of `crates/binary-jolt/Cargo.toml`.

| | Before | After |
| --- | --- | --- |
| Rust lines in the area (`git ls-files '*.rs'`) | 82,996 (668 files) | 6,038: `crates/jolt-transcript` 5,786, `crates/jolt-field` 7, `crates/binary-jolt/src/field.rs` 245 |
| Root `Cargo.toml` + `Cargo.lock` | 2,225 lines | none (`crates/jolt-transcript/Cargo.lock`: 427 lines) |
| Cargo workspaces | 2 (root, `crates/binary-jolt`) | 1 (`crates/binary-jolt`), plus `crates/jolt-transcript` as a standalone package for its own tests |
| Local Jolt forks | 4 field/poly/transcript crates + 9 legacy crates | 1 fork (`jolt-transcript`) + 1 re-export (`jolt-field`) |

## 2. Jolt comparison

| Component | Jolt counterpart | Decision | Reason |
| --- | --- | --- | --- |
| `tracer`, `common`, `jolt-platform`, `jolt-inlines/{sdk,sha2,keccak256,blake2}`, `crates/jolt-program`, `crates/jolt-riscv` | the same crates at the execution pin `44a878f0` | imported (already); local copies deleted | binary-jolt already depends on `tracer`, `common`, `jolt-riscv` and `jolt-inlines-fixtures` from Git at `44a878f0`. Nothing outside the root workspace built the copies: CI builds only `crates/binary-jolt`; `tools/jolt-examples/dumper` and `tools/jolt-inlines/jolt-rows` are their own workspaces on a Jolt checkout (`../jolt` symlink to the submodule or an external checkout); no script, fixture generator or doc command used them except the root-workspace test command in `docs/magnetar-cleanup.md` |
| `crates/jolt-algebra` (fork of `92688c2d`, 20,400 lines) | `jolt-algebra` at `92688c2d` | imported unmodified | The fork's delta was 220 lines: `F128Accumulator::fmadd_word` (used by `spartan/f128_rows.rs`), `F128::mul_x`, `F128::mul_word` (no caller in binary-jolt or Akita: Akita's `mul_x` calls are on its own `BinaryField128`), an Itoh–Tsujii inversion, and tests. `fmadd_word` needs the accumulator's private limbs, so it moved to `binary_jolt::field::WordAcc` (two PMULL/PCLMULQDQ per word product, as before). The inversion is the same function, faster per call, but binary-jolt inverts a handful of GF(2^128) elements per proof and Akita's binary route uses its own field type |
| `crates/jolt-poly` (fork of `92688c2d`) | `jolt-poly` at Akita's pin `1976ced1` | imported unmodified | Its only change, split-eq Gruen rounds in characteristic two, had no caller: binary-jolt does not depend on `jolt-poly`, and Akita uses only `UnivariatePoly`, `CompressedPoly`, `OmittedConstantPoly` and `UnivariatePolynomial`, whose sources are identical at `1976ced1` and `92688c2d`. Dropping the patch lets Akita resolve exactly its own pin; `jolt-poly@1976ced1` compiles against the patched `jolt-field` |
| `crates/jolt-field` | `jolt-field` at `92688c2d` (a re-export of `jolt-algebra`) | kept as a 7-line path crate, source unmodified | Akita pins `jolt-field@1976ced1` (then a full crate). It must be redirected to the `jolt-algebra` binary-jolt uses so the field types are one type. Cargo refuses a `[patch]` whose replacement has the patched URL itself (`points to the same source`), so the redirect target cannot be `jolt-field` from Git at `92688c2d`; a path crate with upstream's `lib.rs`, depending on the Git `jolt-algebra`, is the minimal form |
| `crates/jolt-transcript` (fork of `92688c2d`) | `jolt-transcript` at `92688c2d`, `44a878f0`, `main` | kept, trimmed to Keccak and the binary/Solinas fields | Akita's `akita-transcript` re-exports `jolt_transcript::full_prefix::ChallengeTape`, and Akita uses `grind_bits_for_loss`, `MAX_POW_BITS`; binary-jolt uses `set_pow_search`, `PowProbe`, `PowSearch`. None of these exists upstream (pin or `main`), and the sponge-state proof-of-work search changes the nonces, so proofs depend on the fork. Moving to `44a878f0`'s transcript would also pull its private-coin and claim-domain changes (#2399, #2334), which change transcripts. Upstream changes are out of scope, so the fork drops what no consumer enables: the BN254 codec, the Blake2b bridge, the Poseidon sponge, their tests, benchmark and fuzz cases (−607 lines; the lockfile loses arkworks, light-poseidon, blake2 and criterion) |

## 3. Changes made

1. **Delete the root workspace and the legacy Jolt copies.** `Cargo.toml`, `Cargo.lock`, `tracer/`, `common/`,
   `jolt-platform/`, `jolt-inlines/`, `crates/jolt-program`, `crates/jolt-riscv`, `.cargo/audit.toml` (an empty
   advisory list for that workspace) and a stale `.gitattributes` line for `crates/jolt-akita`. `.gitignore` ignores
   every `target/`.
2. **Unmodified Jolt algebra.** `crates/binary-jolt` takes `jolt-algebra` from Git at `92688c2d`; the fork is deleted.
   `src/field.rs` (new) is `WordAcc`, the word-product accumulator, with an AArch64 (PMULL, NEON registers), an
   x86-64 (PCLMULQDQ, XMM registers) and a portable (`K` products) implementation, and a test against `K`
   arithmetic; `spartan/f128_rows.rs` uses it instead of `Acc::fmadd_word` (mechanical: the type name, one import).
   binary-jolt's direct `jolt-field` dependency is gone (`akita_catalog` names `jolt_algebra`, the same items).
3. **No `jolt-poly` patch.** The fork is deleted; Akita resolves `jolt-poly` (and `jolt-utils`) at its own pin.
4. **Standalone forks.** `crates/jolt-field` and `crates/jolt-transcript` have explicit dependency versions instead of
   root-workspace inheritance. `jolt-transcript` is its own workspace (Jolt's workspace lints, a committed
   `Cargo.lock`), so `cd crates/jolt-transcript && cargo test --locked --all-features` runs
   its tests. Its `blake2-inline` feature (a RISC-V guest inline from the deleted `jolt-inlines/blake2`) is
   removed; `tests/pow_tests.rs`, which no longer compiled since the fork's `'static` bound on the proof-of-work
   search (the root workspace ran only `--lib`), gets that bound.
5. **Run-time carry-less detection in `WordAcc`.** The fork's `fmadd_word` chose at compile time: with `aes`
   (AArch64) or `pclmulqdq` (x86-64) in the target features it used the vector kernels; otherwise jolt-algebra's
   portable backend, which detects PMULL/PCLMULQDQ at run time on every product (`is_*_feature_detected!`, cached).
   CI never takes the portable path: `ci.yml` builds with `crates/binary-jolt/.cargo/config.toml`'s
   `target-cpu=native` on x86-64, `full-tests.yml` sets an x86-64 level with
   `+pclmulqdq,+vpclmulqdq` in `RUSTFLAGS`, and `aarch64-apple-darwin` (macOS portability build) has `aes` by default.
   The README build does reach it on AArch64 Linux, where `aes` is not a default target feature and the config sets no
   `target-cpu`. The first version's fallback (`K` products) would have been slower there, so the portable `WordAcc`
   now keeps the two-limb unreduced sum and detects the instruction at run time exactly as the fork did, with
   shift-and-XOR only on a CPU without it.
6. **Transcript fork in CI.** `ci.yml` job `transcript-fork` (required by the CI gate) runs the fork's tests twice:
   with binary-jolt's and Akita's features (`binary,solinas,prover-grinding,test-utils`, where the known-answer
   vectors run) and with `--all-features` (`keccak256-digests`).
7. **Transcript fork trimmed.** Removed `src/poseidon.rs`, the BN254 challenge codec (`Fr`, `Fq`), the Blake2b
   `UniformBytes` bridge, the `bn254`, `transcript-blake2b`, `transcript-poseidon` features, the arkworks
   `[patch]`, the benchmark, `tests/{blake2b,poseidon}_tests.rs`, and the Blake2b/Poseidon fuzz cases. The tests that
   used BN254 `Fr` or Blake2b as a generic carrier now use `F128` and Keccak (the Keccak known vector is re-pinned as
   an `F128`). Akita's `akita-transcript` still names `jolt-transcript/transcript-blake2b` in an optional feature;
   Cargo accepts that while the feature is off, and binary-jolt enables only Keccak. Akita builds, and every digest
   below is unchanged after this step.
8. **Documents.** `MODIFICATIONS.md` (rewritten for what is left), `NOTICE`, `README.md`, `typos.toml`,
   `docs/third-party-provenance.md`, `docs/magnetar-cleanup.md`.

Evidence (Apple M-series, `RAYON_NUM_THREADS=8`, build-fast; the machine was shared with other builds, load 30-50):

| Run | sha256 (equal to the baseline) |
| --- | --- |
| `e2e_bench --pcs whir` | `0f5fb820dca906660eff07960645c72a384d533c706f4f94ffd9acdaf1ab0788` |
| `e2e_bench --pcs flock` | `b643ec9a47a74db293cd2096e1dfac2bc03a84bdb44f78ec012468262cdbe4df` |
| `e2e_bench --pcs akita` | `5c1c0d2c5379d4d3a3da778efee0ee26d06633e39c9259ece2535a0b5cf422b1` |
| `frontend_bench` | `b8f2b7defa7648559eddb34e8c448f0fb33bd2be406f423601c778d67309f410` |
| `e2e_bench --pcs whir --guest …/sha2-chain` | `dc4f662bb609adee908b70c47019b30aa8c05ac9ebe1aac18b58a6ccf1ff24ae` |
| `e2e_bench --pcs whir --guest …/muldiv` | `0424171e86ba20b5202449c4eb1284327d36b86352b0cc6c4a0fafc134188241` |

Kernel microbenchmark (4 interleaved accumulators, 4096 words, 4000 passes; the fork's `F128Accumulator::fmadd_word`
against `WordAcc`; equal results asserted):

| Target | fork | `WordAcc` |
| --- | --- | --- |
| AArch64, PMULL (native) | 1.19-1.55 ns | 1.18-1.19 ns |
| x86-64, PCLMULQDQ (Rosetta) | 1.32-1.34 ns | 1.25 ns |
| x86-64 without PCLMULQDQ at compile time (Rosetta) | 4.7 ns | 3.0 ns (run-time detection) |
| AArch64 without `aes` at compile time (native) | 2.9 ns | 2.0 ns (run-time detection) |

(Best of three rounds; the machine was under heavy load, and single rounds varied by up to 3x for both columns. Before
the run-time detection, the portable `WordAcc` measured 31 ns on x86-64 without PCLMULQDQ.)

GF(2^128) inversion: 0.57 µs (fork, Itoh–Tsujii) against 1.1 µs (upstream). binary-jolt calls it a handful of times per
proof, so the end-to-end effect is below a millisecond.

End-to-end `e2e_bench --pcs whir --reps 5` (last reported `prove_ms`), baseline binary and this branch interleaved, two
rounds, under a load average of 85-100 from other agents' builds: sha2-chain 12,622 / 2,375 ms (baseline) against 2,171 /
2,059 ms; muldiv 391 / 669 ms against 433 / 467 ms. The noise exceeds any effect; the kernel microbenchmark above is
the evidence for the only hot-path change. Re-measure on a quiet machine before merging.

## 4. Proposed, not done

1. **Upstream the transcript delta to Jolt and Akita, then drop the fork** (out of scope for now). `full_prefix`, the public `grind_bits`
   module, `PowSearch`/`set_pow_search` and the sponge-state nonce search are general. Once Jolt carries them and
   Akita's `experimental` branch moves its Jolt pin to that commit, the `[patch]` reduces to `jolt-field` (or to
   nothing, if Akita also switches to `jolt-algebra`). Changing the sponge-state search upstream changes Jolt's own
   nonces, so it needs Jolt's agreement; binary-jolt's proof bytes stay the same only if the semantics do.
2. **Drop the `jolt-field` re-export by moving Akita to `jolt-algebra`.** Akita names `jolt-field` in 14 manifests; with
   `jolt-algebra` there, the patch entry and `crates/jolt-field` disappear (−1 crate). Akita-side change only.
3. **One carry-less module.** `simd.rs` and `spartan/kernels.rs` hold other hand-written PMULL/PCLMULQDQ kernels
   (other agents' areas); `field.rs` could join them, sharing one `clmul` and one cfg gate.

## 5. Cross-area notes

- `crates/binary-jolt/src/spartan/f128_rows.rs`: `Acc` → `crate::field::WordAcc` (4 sites and the `Buckets` field), one
  import removed. `crates/binary-jolt/src/akita_catalog/{config,claims}.rs`: `jolt_field::` → `jolt_algebra::`.
  `crates/binary-jolt/src/lib.rs`: `pub mod field;`.
- `crate::eq::Acc` (the jolt-algebra accumulator alias) is still used by other modules for general products.
- `.github/workflows/ci.yml`: new `transcript-fork` job, added to `ci-gate`'s `needs`.
