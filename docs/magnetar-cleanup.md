# Magnetar cleanup handoff

## Baseline and scope

The cleanup is based on the landed PR #52 commit `a6eb4d05f9ef46bb0536f18b66cb65e29c442a7f` on `main`. Its tree is identical to the tested #52 feature tip `e79a47c95e400bf9204faf7b91a3ab6c7ca3c4d7`. PR #49 landed as `f01c6d2` and PR #47 as `845c032`. GitHub reported conflicts against the retired stack after the three PRs landed. PR #51 was replayed onto the equivalent landed revision. PR #52 changes only `.github/workflows/ci.yml`, moving the macOS and Ubuntu portability builds to manual dispatch. The baseline sources, fixtures, lockfiles and compiler settings used for the #49 comparisons below also apply to #52. The root Cargo workspace contains the inherited Jolt crates. The Magnetar application has its own workspace, profiles and lockfile at `crates/binary-jolt`. [PR #47](https://github.com/LayerZero-Labs/binary-jolt/pull/47) · [PR #49](https://github.com/LayerZero-Labs/binary-jolt/pull/49) · [PR #52](https://github.com/LayerZero-Labs/binary-jolt/pull/52)

PR #49 removes raw-image execution and turns on the full backend CI pass by default. The rebase preserves the upstream workflow, the guest-only executor and the removed test inventory. The earlier cleanup's raw trace-column constructor, legacy Mosaic packing, raw multiplication-pair fixture builder, and raw test kit were dropped. The optional guest multiplication pair protocol, Jolt trace adapter, and supported PCS backends remain. All end-to-end measurements below compare against a clean archive of #49.

Two upstream revisions matter. The execution contract is Jolt `44a878f0`. The local arithmetic and transcript family derives from `92688c2d`. The comparison uses those revisions so differences can be attributed to an implementation or protocol decision. The Magnetar paper describes a binary-field RV64I design. This checkout adds Jolt-compatible RV64IMAC guests, advice, and multiple commitment backends. Use the checkout's specifications for wire-format and admission decisions. [Jolt execution source](https://github.com/a16z/jolt/tree/44a878f0748ccb176064312794d95440f525a180) · [Jolt fork base](https://github.com/a16z/jolt/tree/92688c2d4618a84e2012cc72c1c46fc2bb1b587b) · [Magnetar paper](https://eprint.iacr.org/2026/2423.pdf) · [Repository specification](../specs/binary-jolt/README.md)

## Changes to the proof path

| Component | Upstream comparison and resulting decision |
| --- | --- |
| Guest loading and execution | PR #47 already uses Jolt's tracer, common runtime, RISC-V types and inline registry at the execution pin. Both Magnetar's checked address-layout constructor and tracer setup now consume the same Jolt memory configuration. The checked constructor delegates boundary calculation to Jolt. Invalid configurations surface Jolt's diagnostic text. The second local emulator (`jolt_eei::machine`) and its digests are gone: tests and corpus drivers step Jolt's tracer itself (`jolt_eei::reference`), and the ROM supplies Magnetar witness rows ([execution cleanup](cleanup/execution.md)). |
| Program image, decoder, ROM and inline templates | Keep the ELF checks, guest table compiler, placement, admission premises, and bit-vector row schema. Jolt's decoded instruction and expanded trace types do not carry Magnetar's ROM commitments, selector planes, or template premises. One canonical provider list now drives production and fixture assembly. |
| Circuit and witness | The differential contract for the circuit generator is the committed Python artifact grid. Serde's serializer with a one-space formatter, sorted maps and trailing newline replaces the local JSON writer. Matrix emission counts nonzero coefficients and members while producing rows. The compiler and artifact encoder are separate files. The bit-plane witness, sparse storage, and transposition stay local. Jolt's witness extraction uses a different trace-row model. The surviving guest witness streams through `prover/assemble.rs`. |
| Owned inputs and stage order | `prover/inputs.rs` owns the public/witness views and guest fixture loading. The Fibonacci assembly test now calls the production frontend instead of maintaining its own 14-stage copy. The benchmark already used the production schedule and now imports its loader from the input module. The memory-access mask constructor serves both assembly and honest execution. Jolt's stage driver batches sumchecks through its own field, claim and transcript interfaces. Magnetar retains an explicit order at `prover/frontend.rs`, where a reader can follow the handoff from committed inputs to slot openings. |
| Spartan and definition layers | Spartan orchestration, F2 kernels and F128 row compilation have separate owners under `spartan`. Definition-layer reductions share their challenge schedule, batch claim construction, and weighted passes. The binary packed and sparse reductions keep their existing field representation and SIMD kernels. |
| Sumcheck and polynomial evaluation | Row-based, dense, batch and weighted-pass kernels now live under `sumcheck/`. The unused product-tree experiment and its dedicated sumcheck implementation were removed. The production address product trees remain in `tree.rs`. Their verifier now takes one column map and the optional weighted root that the public API can supply. The prover directly constructs address pairs, eliminating a function parameter with only one possible value. Jolt's general sumcheck layer would require translating the field operations, factor storage, and challenge stream. |
| Shifts, loads, stores and lookup tables | Each router's prover and verifier live together under `router/` alongside the tensor definitions, guest row adapter and shared round kernels. Keep the local binary tensor contractions and zero-padding optimizations. Jolt's instruction lookup tables expose instruction queries and prefix/suffix decompositions with a different claim interface. |
| Multiplication | Guest multiplication rows, product proof, row merge and router now live in `mtable/` and its parent module. The router owns the cycle sumcheck. Its Intel fast path keeps its specialized arithmetic. BitZ owns the field code it consumes. |
| Next, Twist, Shout and boundary checks | Keep the register/RAM and ROM reductions. Their outputs feed Magnetar's address trees and definition layers through binary-field claims. Keep the advice-region layout, trap/boundary semantics and initial/final RAM contributions. The fixture oracle remains independent of the shared production memory masks. |
| BitZ, FpCheck and packed field arithmetic | These prove Magnetar-specific prime/binary consistency and multiplicative relations. Preserve the parity constraint and specialized kernels. Unsupported routes and test hooks without consumers were removed. The membership of the committed columns and the loss schedule remain protocol inputs. |
| Mosaic and commitment slots | Carrier packing, the per-slot Mosaic protocol, and the trace reduction are separate source units. The bit order, lift, slot suffixes and packed word representation are Magnetar interfaces. Keep these at the PCS boundary. |
| Commitment backends | Akita owns its setup cache, artifact IO and grouped-opening code in separate modules. Typed setup handles replace a deep clone. A cache miss has an explicit optional result. WHIR and Flock share the stable role/lifetime codes for common slot identities. Akita retains its distinct domain encoding. Keep the three backends and their conformance and tamper tests. |
| Runtime and measurements | Keep the aligned/pooled buffers, platform-specific arithmetic dispatch, worker pools, RSS hooks and timing labels. The companion worker pool runs work that can block on the main proof pool. |
| CLI, corpus and tooling | The old `jolt_prove` binary printed a redirection to the working CLI and exited. The working prove-and-verify command is `e2e_bench`. Keep `frontend_bench`, the execute-only reporter, trusted-advice utility and arithmetic benchmarks. Keep the fixture generator, protocol generator and committed artifacts as independent references. |

### Stage names

| Previous implementation name | Current location or name |
| --- | --- |
| `mblock` | `prover/stage/multiplication.rs` |
| `trees_a`, `trees_b` | `memory_address_trees`, `register_address_trees` |
| DL-A, DL-B, DL-C wrappers | `definition_layers::{memory, operands, registers_and_control}` |
| `mstages` | `mtable::{product, row_merge, router}` |
| `mtable_pair` | PR #49 retired the raw-image pair-table builder. |
| `spartan2` | `spartan::kernels` |
| Fixture-owned `Parts` | `prover::inputs::ProverInputs` |
| Top-level `madv_*` files | Advice and BitZ tests live under their owning modules. Seven empty skeletons were removed. |

The committed artifact labels and historical timing series still use terms such as `trees_a` and `mblock`. They are useful when comparing output to PR #47. The report under `docs/report` links to its own historical implementation pin.

## Crate-by-crate reuse decisions

| Crate or family | Disposition and reason |
| --- | --- |
| `binary-jolt` | Own the binary-field statement, witness and proof. Reuse Jolt's execution packages and layout calculation directly. See the component decisions above. |
| `jolt-utils` | Replaced the local source with the original Git dependency at `92688c2d`. The four utility operations checked compiled to identical optimized Apple AArch64 assembly. The old and new application graphs have 262 nodes with matching package features, edges, target kinds and dependency kinds after normalizing that source ID. |
| `jolt-algebra` | Keep the fork. Magnetar uses GF(2¹²⁸) word products, fused accumulator operations and binary inversion changes. Replacing these would require a kernel-level benchmark and an equivalent implementation at the selected pin. |
| `jolt-poly` | Keep split-equality evaluation for the binary field. Follow upstream's module organization by putting its 634 lines of tests in `split_eq/tests.rs`. Uses upstream `jolt-utils`. |
| `jolt-field` | Retain the shared field type identity used by patched Akita, algebra and polynomial crates. An independent Git package with the same name creates a different Rust type origin. |
| `jolt-transcript` | Retain the fork's grinding policy, sponge-state search and binary transcript extensions. Its source identity is shared with Akita. |
| `tracer` | The application imports Jolt's guest tracer. The historical local workspace still exercises the parallel-trace and ELF corpus tests. Fix the local tracer's parallel-test race by making injected faults belong to each test trace. |
| `jolt-program`, `jolt-riscv`, `common`, `jolt-platform` | Retain the historical workspace types used by its tracer, feature builds, and tests. Application guest semantics resolve to the newer execution pin. |
| `jolt-inlines-sdk`, `sha2`, `keccak256`, `blake2` | Retain the root tracer's inline/test dependencies and the optional digest feature. The application registry already comes from upstream. |
| `jolt-inlines-fixtures`, `bigint`, `blake3`, `grumpkin`, `ntt`, `p256`, `secp256k1` | Removed the unused historical copies. Compared every file in the selected packages to its fork-base counterpart, normalizing publication metadata. The active application still resolves its full upstream registry. |
| `jolt-rows`, example dumper, fuzz manifests | The standalone tools operate against a separate execution-pin checkout when generating fixtures. The retained algebra, poly and transcript fuzz packages have their own manifests. Check those lockfiles separately. |
| Flock vendor workspace | Keep its seven upstream-derived crates together. The core, field, multilinear, hash, Merkle, parallel and transcript layers implement the vendored binary Ligerito stack. Jolt's guest or proof APIs cannot replace this commitment format. |
| Plonky3 vendor workspace | Keep the 24 pinned crates supporting the binary WHIR backend. Field/DFT, matrix/multilinear, challenger/commitment, hashing/Merkle, sumcheck, security and WHIR code belong to that vendor snapshot. Changes to those crates require their own upstream comparison. |

Eight historical copies accounted for 51 tracked files, including 42 Rust files and 9,232 Rust lines. The root workspace went from 21 members to 13 and from 245 resolved packages to 210. The smaller application change is a single package-source substitution in its lockfile. [Fork modifications](../MODIFICATIONS.md) · [Vendor provenance](third-party-provenance.md)

## Verification method

Both release binaries are built with Rust 1.95.0, locked dependencies and the release profile for Apple AArch64. The comparison starts from a clean archive of PR #49 and uses identical guest bytes, worker counts, and backend settings. CI runs on Linux x86-64. Its host timings require a separate execution run.

For an independent proof check, a small temporary driver used `guest_parts::<DefaultPcs>` on the checked-in Fibonacci guest, derived keys from each revision, wrote the result of `e2e::prove_owned`, and fed the serialized bytes to the other revision's `e2e::verify_unadmitted`. This exercises commitments, the Fiat–Shamir transcript, the frontend, PCS openings, and EOF handling. Each direction derives its own verifier key. The ordinary benchmark exercises the same guest through its CLI.

The reference for the circuit artifacts is `artifacts/protocol/cpu-jolt/grid.json`. The exhaustive check constructs every admitted pair of RAM width and PC width and verifies all six generated artifact hashes, the manifest hash and digest, and the digest of the embedded generator sources. The heavier check can be run explicitly from the application workspace.

```sh
cargo test --locked --lib every_instance_equals_the_generator -- --ignored
cargo test --locked --test router --test j4x_exec --test j4g_traps --test j4d_routers_stage --test statement_binding
RAYON_NUM_THREADS=4 cargo run --locked --release --bin e2e_bench -- --pcs whir --guest ../../tests/fixtures/jolt-guests/fibonacci --reps 3
```

For the root workspace, use `cargo test --locked --workspace --lib` and `cargo check --locked --workspace --all-targets`. The change to fault injection fixes a baseline failure that can otherwise make a parallel tracer parity test observe another test's injected row count. The same failure was reproduced on the archived PR source.

## Performance decisions

- Upstream's checked memory layout was timed on valid guest configurations. Reading the resulting heap boundary cost 3 ns per call versus 4 ns locally in the median of seven runs. This is a setup microbenchmark. The executor and proof measurements below cover the complete call path.
- Keep the local little-endian word packer. The repository had two copies of the reverse-fold conversion, which now use one implementation. Timing the upstream converter on a 64 KiB input with a partial final word did not establish a speed advantage.
- Keep Jolt's batch driver out of the proof protocol. Its round-polynomial interfaces can inspire module boundaries. Importing them here would change how the binary prover handles split equality, tail holes, and the interleaving of field-specific reductions. A fair future experiment would need the same proof schedule and paired kernel measurements.
- The single-table guest runner sets the pair table absent. Multiplication guest timing exercises the ordinary M table. A guest-only roundtrip uses 128 MUL/MULHU pairs to exercise the paired product prover and verifier. PR #49 retired the builder for the older combined raw-image fixture.

- Preserve the guest trace's byte stream and decode directly from the available 64 KiB read buffer. A record spanning a buffer boundary retries at its original position through the streaming reader. The initial PR #47 release comparison found that ThinLTO had changed buffered varint decoding from an inlined byte read to repeated calls to `read_exact`. Before the repair, this added 14% to SHA-2 witness assembly and 24% to multiplication. The code now explicitly selects the slice path. A framed-record experiment increased multiplication witness time by about 5% versus PR #47 and was discarded. The selected reader cut median assembly time from 1,058 to 1,014 ms on SHA-2 and from 2,561 to 2,356 ms on multiplication in the isolated two-pair comparison. The end-to-end table below uses the release CLI.

## Remaining engineering work

1. **Address trees and Twist.** The tree verifier now consumes one column map. The sparse register prover selects from its real supported shapes and retains the dynamic fallback for other shapes. The remaining large files contain performance-sensitive logic. In `tree.rs`, the address histograms/radix ordering and the layer proof are separable units. In `twist/register.rs` and `twist/sparse.rs`, separate physical table representation from transcript rounds if a subsequent change touches both. Validate dense-oracle round trips, pinned proof bytes and the Intel specialization together.
2. **Shared product rounds.** `mosaic::ProductTail`, `EqSum` and `ShiftedEq` also serve Next and Shout. A future move of these algorithms into `sumcheck` should test all three call paths and both CPU dispatches. Keep carrier packing and slot identities in Mosaic.
3. **ROM and image validation.** The compressed-instruction decoder classifies the admitted Zca forms and emits illegal rows outside that set. Jolt's general decompressor accepts additional encodings. A substitution needs exhaustive halfword comparison and the existing Jolt row/control differential tests.
4. **WHIR.** The vendored Plonky3 polynomial library has candidate replacements for the big-endian equality table and base-word evaluation. Compare variable order, extension-field evaluation, transcript known-answer vectors and commit throughput before replacing either helper.
5. **Measurements outside this machine.** Run the existing Linux x86-64 native release workflow and the same benchmark inputs on the deployment CPU. A compile check exercises conditional compilation. An execution benchmark is required for Intel instruction throughput, memory bandwidth and real multi-core scaling.

Remaining large modules include address trees, register/sparse Twist, Mosaic batching, and the Akita and WHIR adapters. Vendor snapshots and normative artifacts have separate ownership; their line counts do not measure Magnetar's implementation complexity.

## Code size and kernel checks

Relative to PR #49, the cleanup removes **10,104 net Rust lines**, including **806 net lines from the Magnetar application source**. These counts exclude code that #49 itself already removed and include the new regression tests.

The weighted-pass oracle checks every sum, written destination and skipped region against a dense fold, including padding that starts inside a block. It covers no destination, disjoint outputs, and dependency-ordered writes. In the final microbenchmark, PR #47 and the cleanup used the same executable and Rayon pool, alternating order, with two warmups and eight timed samples per variant per pair. Each row summarizes 30 pairs on 2¹⁷ input pairs, two points and three components. Positive percentages mean slower.

| Worker setting | No destination | Write output | Dependency-ordered writes |
| --- | ---: | ---: | ---: |
| 1 | +0.04% | +0.64% | −1.13% |
| 4 | −5.95% | −6.15% | −4.50% |

One candidate scheduler made the serial no-destination case 3–5% slower. The final implementation retains the baseline traversal for that case and removes an unnecessary scratch-vector allocation during partial-result reduction.

## Verification results

All **535 root-workspace library tests** passed on the rebased branch, and its all-targets compile check passed. A pristine PR #49 prover and the cleanup independently produced the same **246,403-byte Fibonacci WHIR proof**. Each revision verified the other's proof. SHA-256: `0f5fb820dca906660eff07960645c72a384d533c706f4f94ffd9acdaf1ab0788`. The PR #47 run also exercised all 352 circuit manifests, the cold Akita setup-cache case, and a dense oracle for weighted sumcheck. One debug-profile Flock test failed identically on pristine #47 and the cleanup. It supplies different carriers for an existing commitment, reaches a vendor debug assertion, then rejects the resulting schedule error. The PR #49 CI profile inherits release settings.

The original census suite exposed a stale checksum inherited from commit `29b27f8`. The fix re-pins the JSON digest to the byte-identical ledger fixture and generator output. All 11 census tests passed after this repair.

The rebased application passed **240 enabled tests** in the release-derived CI profile, including the isolated timed malformed-proof rejection, Flock precommitment rejection, guest paired products and oversized trace replay. Fourteen cases were ignored by default. The exhaustive circuit test also passed explicitly, covering all 352 configurations. The limits inventory now records the renamed Jolt identity byte and the private trace buffer capacity. Its three checks passed after the inventory correction.

The application compiled with frontend only, with each of WHIR, Flock and Akita individually, and with all targets for x86-64 macOS using Ice Lake instructions. Native throughput measurements here are on Apple silicon. Hosted workflow results are available on [PR #51](https://github.com/LayerZero-Labs/binary-jolt/pull/51/checks).

## End-to-end measurements

The release binaries ran in pairs, alternating which revision went first. Both used four Rayon workers. The small workloads used four pairs with three proofs per process. The first proof warmed each process, leaving eight timed samples per revision. The two larger workloads used four pairs and one proof per process. Tables report median witness, prove and verify times in milliseconds. Peak RSS is the median process high-water mark in MiB, including setup and warmup. Proof size is in bytes. Results below use the repeat after the build and test jobs finished.

The small guests are in `tests/fixtures/jolt-guests`. The larger inputs are sibling workspace fixtures. The SHA-2 ELF has SHA-256 `2572ddefda3481ba089161abe942a287c73d20c7335371a3e5ef128170956c4f`, with input digest `7efa68ed6395309af77a6b8c777e7175843676780ed3fab097ced479313a0af9`. The multiplication ELF digest is `6c2890f968f41bec145a476176a8cb3d8fc2bf18de6e5842e3950d2c2057c883`. Reproduction commands from either revision's application workspace, with the workspace fixture directory and a populated Akita setup supplied by the caller:

```sh
export RAYON_NUM_THREADS=4
cargo build --release --locked --bin frontend_bench --bin e2e_bench
target/release/e2e_bench --pcs whir --guest "$FIXTURES/sha2-log23/guest" --fixture "$FIXTURES/sha2-log23/fixture" --reps 1
target/release/e2e_bench --pcs flock --guest "$FIXTURES/mul-log24/guest" --reps 1
BINARY_JOLT_AKITA_SETUP_DIR="$AKITA_SETUP" target/release/e2e_bench --pcs akita --guest ../../tests/fixtures/jolt-guests/fibonacci --reps 3
```

| Guest and backend | Witness ms | Prove ms | Verify ms | Peak RSS MiB | Proof bytes (both) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fibonacci · WHIR | 14 → 14 | 121 → 121 | 18 → 19 | 145.6 → 144.2 | 246,403 |
| muldiv · WHIR | 14 → 14 | 537 → 537.5 | 19 → 19 | 147.6 → 156.7 | 252,259 |
| sha2-ex · WHIR | 19 → 18.5 | 116 → 116 | 24.5 → 24 | 152.9 → 156.2 | 246,855 |
| Fibonacci · frontend only | 14.5 → 15 | 767 → 766 | 4 → 4 | 145.1 → 144.5 | 73,239 |
| Fibonacci · Flock | 14 → 14.5 | 342 → 342 | 17 → 17 | 150.6 → 146.2 | 300,977 |
| Fibonacci · Akita | 15 → 15 | 671 → 677.5 | 21 → 22 | 2,080.5 → 2,075.4 | 164,221 |
| SHA-2 log23 · WHIR | 1,297 → 1,126.5 | 4,029 → 4,055 | 20 → 20 | 5,121 → 5,130 | 334,711 |
| Multiplication log24 · Flock | 2,898 → 2,353 | 7,669.5 → 7,697.5 | 16.5 → 17 | 14,682 → 14,695 | 461,836 |

Each arrow goes from PR #49 to the cleanup. The large SHA-2 and multiplication witnesses took 13.1% and 18.8% less time. Their prove medians rose 0.65% and 0.37%, and peak RSS rose 9.1 and 13.0 MiB (under 0.2% for each). The sum of the three median operation times decreased on both. The CLI records short verifier operations at 1 ms resolution. Every proof length matched. These results cover the stated guests and host, and some individual metric medians rose.

The four-pair muldiv run showed a 9.1 MiB increase in peak RSS. A separate 16-pair repeat on the same WHIR guest measured 165.0 MiB on the baseline and 164.7 MiB on the cleanup. Witness, proving and verification medians in that repeat were 14, 535 and 18 ms on both revisions.
