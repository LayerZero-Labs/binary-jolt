# Linked ML-DSA guests (`mldsa-linked-<N>`)

Fixtures for linked ML-DSA mode ([specs/nullstar/mldsa.md](../../../specs/nullstar/mldsa.md) V12). The signatures sit
in trusted advice and the verdicts in untrusted advice; the ML-DSA lane proves the verifications, so the guest only
reads verdicts.

```sh
tools/fixture-guests/mldsa-linked/build.sh <build-dir> [N]   # N a power of two in 1..=256, default 4
rsync -a <build-dir>/out/mldsa-linked-<N>/ tests/fixtures/mldsa-linked-guests/mldsa-linked-<N>/
```

- **Advice.** Trusted advice: N records of 4096 bytes, record j = pk (1312) ‖ σ (2420) ‖ μ (64) ‖ zeros (V12.1,
  `STMT_*` of `crates/magnetar/src/mldsa/f2.rs`). Untrusted advice: N u64 LE words, word j = 1 iff record j verifies
  (V12.3). `max_trusted_advice_size = 4096 N`, `max_untrusted_advice_size = 8 N` (powers of two, at least 8); input
  8, output 32, stack 8192, heap 4096.
- **Guest** (`guest/src/lib.rs.in`, sized for N by `build.sh`): `linked_verdicts() -> (u64, u64)`. For each j it
  loads verdict word j (one LD; panics unless it is 0 or 1) and the first 8 bytes of record j's μ (trusted offset
  4096 j + 3732, two aligned LWUs), and folds them into `x = x.rotate_left(5) ^ word`. Output: (valid count, x),
  postcard-coded by the SDK. It reads the advice regions in place at the addresses of Jolt's `MemoryLayout` rather
  than through `TrustedAdvice<T>`/`UntrustedAdvice<T>` arguments, which the SDK postcard-decodes (a copy of every
  byte, and no raw V12 layout).
- **Cases**: `../mldsa/gen`, the same deterministic ML-DSA-44 cases as the `mldsa-batch` guests (5 of every 16
  invalid: flipped c̃ byte, wrong message, malformed hint, z out of range, wrong key). Verdicts are `ml-dsa` 0.1.2's
  native `verify_mu` on the exact bytes (FIPS 204, external μ).
- **Runner** (`runner/`): compiles the guest with Jolt's CLI at the execution pin `708e6a05`, traces it with Jolt's
  tracer with the raw advice, checks the guest's advice addresses against the host `MemoryLayout`, the output
  against the count and checksum computed natively, and that a verdict word of 2 panics the guest, then writes
  `program.elf`, `program.json` (`mem_conf`, and an `mldsa_linked` record with the trace length) and `fixture/`
  (`input.bin` (empty), `trusted_advice.bin`, `untrusted_advice.bin`, `expected.json` with per-record verdicts and
  the expected output).

Needs git, rustup (Rust 1.99.1, Jolt's toolchain) and network access. `JOLT_REPO` may point at a local Jolt clone
that has the pin.
