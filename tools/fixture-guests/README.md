# Sources of magnetar's own fixture guests

`tests/fixtures` holds two kinds of guest programs. Jolt's examples (`tests/fixtures/jolt-guests`) are built from the
`third-party/jolt` submodule by `tools/jolt-examples/generate.sh`. This directory has the sources, generators and
build scripts of the other ones, magnetar's own test guests, and `check.sh`, which rebuilds them and compares the
results with the committed files:

```sh
tools/fixture-guests/check.sh <build-dir> [asm] [phase-a] [m-isa]
```

| Family | Committed files | Source | Reproduces |
|---|---|---|---|
| `asm` | `advice-guests` (6 ELFs, recorded in `elfs.sha256` but not committed; their `program.json` and `fixture/` files), `vr40-classes` | `asm/`: Python generators with their own RV64 assembler and ELF writer | byte for byte, anywhere (Python 3 only) |
| `phase-a` | `guests-phase-a/*.elf` (6) | `phase-a/`: Rust guests on Jolt's SDK, built with Jolt's CLI at the fork base `92688c2d` (Rust 1.95) | byte for byte on Linux x86-64; on macOS every byte except the `.comment` section |
| `m-isa` | `m-isa/rv64i`, `m-isa/rv64im` (14 ELFs, 14 ROMs), `guests-phase-a/*.rom` (5, the same as the `rv64im` ROMs) | `m-isa/`: C workloads compiled to RISC-V bitcode by clang 21.1.8, then optimised, linked and laid out by Rust 1.95's `rust-lld` | byte for byte on Linux x86-64, with clang from LLVM's 21.1.8 release (`m-isa/fetch_llvm.sh`) |

The committed `phase-a` and `m-isa` files were built on Linux x86-64; builds in three different directories gave the
same files.

## What depends on the build host

- **phase-a: the linker's identification string.** `rust-lld` writes its version into the ELF's `.comment` section.
  Rust 1.95's Linux build writes `Linker: LLD 22.1.2 (/checkout/src/llvm-project/llvm 1cb4e38…)`; its macOS build
  writes `Linker: LLD 22.1.2 (https://github.com/rust-lang/llvm-project.git 1cb4e38…)`. It is the same LLD commit:
  the earlier, macOS-built files differed from a Linux build of the same sources only there. `check.sh` reports that
  case explicitly.
- **m-isa: the C front end.** The bitcode, and so the code, depends on the clang build: the earlier files, compiled
  by Apple's clang 21, differ in code from LLVM's clang 21.1.8 with the same flags. `check.sh` uses the pinned
  release (`CLANG`, or `m-isa/fetch_llvm.sh`, which fetches it, 2.0 GB, checked by SHA-256) and skips this family on
  other hosts.

## What each family needs

- `asm`: Python 3.
- `phase-a`: git, rustup and network access. `phase-a/build.sh` clones https://github.com/a16z/jolt at `92688c2d`,
  builds its CLI with Jolt's toolchain (Rust 1.95, the `riscv64imac-unknown-none-elf` target and `rust-src`), then one
  guest crate per workload from `Cargo.toml.in`, `main.rs` and the workload's `lib.rs`. `ram-shifts-stack8192` is
  `ram-shifts` built with an 8192-byte stack. The package name, `t27-guest`, is the one the committed files were
  built with.
- `m-isa`: Linux x86-64, LLVM's clang 21.1.8 (`CLANG`, or fetched by `m-isa/fetch_llvm.sh`), Rust 1.95 (`rust-lld`,
  and `llvm-tools` for inspection), and network access. `m-isa/fetch_crt.sh` fetches the compiler-rt builtins the
  rv64i guests link (llvm-project `llvmorg-21.1.8`, Apache-2.0 WITH LLVM-exception) and checks them against
  `m-isa/compiler-rt.sha256`.
  `m-isa/build.py` writes a record of every command and the SHA-256 of every source, intermediate and output.

The advice guests' `tracer.json` files are reference outputs of Jolt's tracer, not generated here.

## ML-DSA batch guests (`mldsa/`)

`tests/fixtures/mldsa-guests/mldsa-batch-<N>` (N = 1, 4, 32) are batch-proving fixtures: one guest run verifies N
ML-DSA-44 (FIPS 204) signatures with RustCrypto's `ml-dsa` 0.1.2 (no_std, no alloc), in the external-mu form
(`VerifyingKey::verify_mu`). Each entry has the layout of a `jolt-guests` entry (`program.elf`, `program.json`,
`fixture/`), so magnetar loads it the same way (`--guest tests/fixtures/mldsa-guests/mldsa-batch-4`). They are not
part of `check.sh` and have no MANIFEST; `program.json` also has an `mldsa` record with N, the expected output and the
trace statistics of Jolt's tracer.

```sh
tools/fixture-guests/mldsa/build.sh <build-dir> [N]      # N in 1..=256, default 4
rsync -a <build-dir>/out/mldsa-batch-<N>/ tests/fixtures/mldsa-guests/mldsa-batch-<N>/
```

- `gen/`: the batch generator (own workspace and lock). For each i it derives a key pair from a fixed seed, signs a
  fixed message deterministically (empty context) and writes pk || mu || sig, with
  mu = SHAKE256(SHAKE256(pk, 64) || 0x00 || 0x00 || M, 64) computed independently and checked against `ml-dsa`'s
  `compute_mu`. Five of every sixteen cases are invalid on purpose (i mod 16 = 3 flipped c~ byte, 6 wrong message,
  9 hint count above omega, 12 z coefficient = gamma1, 15 another key's pk); the expected bitmap is `ml-dsa`'s own
  native result on the exact bytes. Outputs `batch.bin` (the guest's input) and `expected.json`.
- `guest/`: `verify_batch(batch: &[u8]) -> (valid_count: u32, bitmap: [u64; 4])` with the batch as public input
  (`fixture/input.bin` is the SDK's postcard serialization). `lib.rs.in` is sized by `build.sh` for N
  (`max_input_size`), so the ELF differs per N; stack 128 KiB, heap 32 KiB.
- `runner/`: the host. It compiles the guest through the SDK with Jolt's CLI at the execution pin `708e6a05` (the
  `jolt-guests` corpus's pin), traces it with Jolt's tracer, checks the public output against `expected.json` and
  writes the entry, as `tools/jolt-examples/dumper` does. `Cargo.toml.in` is the build workspace (guest and runner),
  `Cargo.lock` its lock.

Needs git, rustup (Rust 1.99.1, Jolt's toolchain) and network access.

## Linked ML-DSA guests (`mldsa-linked/`)

`tests/fixtures/mldsa-linked-guests/mldsa-linked-<N>` (N = 1, 4, 32, 128) are the fixtures of linked mode
([specs/nullstar/mldsa.md](../../specs/nullstar/mldsa.md) V12).

- **Advice.** The N signatures sit in trusted advice as 4096-byte records, and the N verdicts in untrusted advice as
  u64 words.
- **Guest.** It reads every verdict with one load and never touches the signatures; the ML-DSA lane of the zkVM proof
  verifies them.
- **Format.** Each entry has the `jolt-guests` layout plus `trusted_advice.bin` and `untrusted_advice.bin`, and a
  `MANIFEST`. `zkvm::prover::e2e`'s `mldsa_linked_guest_4` and `mldsa_linked_bench` load them.

```sh
tools/fixture-guests/mldsa-linked/build.sh <build-dir> [N]   # N a power of two in 1..=256, default 4
rsync -a <build-dir>/out/mldsa-linked-<N>/ tests/fixtures/mldsa-linked-guests/mldsa-linked-<N>/
```

`mldsa-linked/README.md` describes the record layout, the guest and the runner. The cases come from `mldsa/gen`.
