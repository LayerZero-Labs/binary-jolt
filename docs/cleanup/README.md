# Magnetar architecture cleanup: handoff

This is the entry point for any agent continuing the cleanup. Per-area detail is in the sibling reports listed at the
end; this file is the summary, the verification record and the open-work list.

## Baseline and result

| | |
| --- | --- |
| Baseline | PR #54 (`shared-row-rounds`) head `2bd0ec3`, LayerZero-Labs/binary-jolt |
| Result branch | `cleanup/pr54-architecture` (local, not pushed), head `0c81ae5` |
| Diff | 1,070 files, +14,651 / −129,436 |
| Rust lines outside `third-party/` | 164,372 → 77,092 |
| `crates/binary-jolt/src` | 69,183 → 60,560 lines; files over 1,000 lines: 8 → 0 |
| `crates/binary-jolt/tests` | 9,574 → 8,109 lines |
| Proof bytes | identical on every benchmark (table below) |
| Performance | equal or faster everywhere measured (table below) |

There is no production use and no compatibility requirement, so names, module paths and public APIs changed freely.
Protocol behaviour did not change: every proof digest is byte-identical to the baseline.

## Repository layout after the cleanup

- **One Cargo workspace:** `crates/binary-jolt` (its own `Cargo.lock`). The repository-root workspace is gone.
- **Jolt forks kept:**
  - `crates/jolt-transcript`, trimmed. Akita needs `full_prefix` and `grind_bits`, and the sponge-state proof-of-work search determines proof bytes.
  - `crates/jolt-field`, a 7-line re-export. Akita's git pin names `jolt-field`, and Cargo cannot patch a git URL to itself.
- **Jolt crates now used unmodified as git dependencies:**
  - `jolt-algebra` at fork base `92688c2d`.
  - `tracer`, `common`, `jolt-riscv` and `jolt-inlines-fixtures` at the execution pin `44a878f0`.
  - Akita takes `jolt-poly` from its own pin.
- **Deleted:** the root-workspace copies of `tracer`, `common`, `jolt-program`, `jolt-riscv`, `jolt-platform`, `jolt-inlines/*`, and the `jolt-algebra` and `jolt-poly` forks (about 82k lines).
- **`crates/binary-jolt/src` is layered:**

```
field/          simd (incl. simd_word = WordAcc, x86 kernels), eq
subprotocols/   sumcheck (incl. product, tail), spartan, tree, dl, twist, router, next, mosaic, mtable, bitz, fpcheck
zkvm/           jolt_eei, rom, circuit, witness, columns, statement, prover/ (stages, e2e, assemble, advice, table, ...)
pcs/            Pcs trait, select/dispatch, channel, akita/ (incl. catalog), hash/whir, flock, pins
pow/            proof-of-work grinding and Keccak-f (shared by every Keccak transcript)
runtime/        pool (RoomAllocator), workers, measure
protocol.rs     transcript session, Labeled, F_p codec
bin/            e2e_bench, frontend_bench, bitz_bench, fpcheck_bench, jolt_trusted_advice, guest_bench/
```

- **Backends:** each is an optional Cargo feature (`pcs-akita`, `pcs-whir`, `pcs-flock`, all three in the default build; `--no-default-features` builds the frontend alone). Which built backend proves is chosen at run time: `BINARY_JOLT_PCS={whir|flock|akita}` (WHIR when unset and built, else the first built one), and binary WHIR's rate set by `BINARY_JOLT_WHIR_RATES={quarter|per-role}`. There are no `default-pcs-*` features. CI builds one integration binary with every backend and sets the variable per backend job; the lint job type-checks every target with no backend and with each backend alone. `cfg(all_pcs)` (from `build.rs`) marks the tests that name several backends.
- **x86 AVX-512 paths:** gated by `cfg(zmm)`, emitted by `build.rs`, instead of a four-feature condition repeated 117 times.

## What changed, by area

| Area | Lines before → after | Main changes | Jolt reuse decision |
| --- | --- | --- | --- |
| Root workspace and Jolt forks ([report](root-jolt-forks.md)) | ~83k → ~6k | Deleted unused Jolt copies and the root workspace. `jolt-algebra` unmodified; its only used fork addition is now `WordAcc` (run-time PMULL/PCLMUL detection, as fast as the fork or faster). Transcript fork trimmed (Poseidon, BN254 and Blake2b removed), with its tests in CI. | Imported `jolt-algebra`. `jolt-poly` via Akita's pin. Transcript fork kept: its delta must go upstream first. |
| Execution ([report](execution.md)) | 14.9k → 9.7k (−28.5k including data files) | Deleted the second RISC-V emulator (`jolt_eei::machine`) and the CLI built on it. Tests now step Jolt's tracer as the oracle. `src/inlines/` deleted: inline advice comes from Jolt's `InlineRegistration::build_advice`, and tests compare against the tracer. One `HonestHost` instead of four host types. | Imported Jolt's tracer as the oracle and its advice builders. Kept `MachineJ` and the image code: Magnetar's rows carry ROM/selector data Jolt's `Cycle` lacks. |
| Circuit and witness ([report](circuit-witness.md)) | 8.2k → 8.2k | Circuit built directly from the generator; JSON kept only for hashing, with a 352-instance equality test. M table parsed once per process. One declarative block table (`columns::BLOCKS`). Dead loaders and duplicate advice digests removed; one definition evaluator. | Kept ours: `jolt-r1cs` and `jolt-witness` are prime-field, and the artifacts must stay byte-identical to the Python generator. |
| Sumcheck core ([report](sumcheck-core.md)) | 9.1k → 8.5k | `tree.rs` (1,922 lines) split into eight files. One batched Gruen round shared by trees, `ProductBatch`, Spartan and the definition layers. One `ProductBatch` producer. Tree prover split into phases. Padding-tail helpers in `sumcheck::tail`. | Kept ours: Jolt's driver encodes rounds differently (proof bytes would change), its split-eq binds variables in the opposite order, and its binary kernels are slower than ours. |
| Memory checking ([report](memory-checking.md)) | 7.8k → 7.0k | Twist split by concern; no file over 1,000 lines. Generality for other register-file sizes and initial memory removed. Register and RAM share one address-round kernel; the stored-level fallback is gone. Router tensors described once; shared shift/load driver. Dead `Rom` removed. | Kept ours: same protocol family, but the binary-field claim shapes and bit-sliced rows differ. |
| Multiplication / BitZ ([report](mul-bitz.md)) | 11.3k → 8.4k | Deleted the never-wired FpCheck design B, BitZ Method 2, the batched reduction and the ledgers. FpCheck is concrete design-A code. σ batch dimension removed. Router `t_phase_sorted` split into named phases. `bit_claim` uses `jolt_algebra::Fp`. Grinding and Keccak moved to `pow/`. | Imported `jolt-algebra`'s `Fp`. Kept our proof-of-work search: Jolt's is single-threaded, ours is parallel. |
| Orchestration ([report](orchestration.md)) | 10.7k → 10.6k (plus moves) | One `stages!` list drives both prover and verifier. `testkit` is test-only. One `e2e::prove`. Dead slots/params/honest code removed. `Setup::of` shared. | Kept the allocator, worker pool and measurement: measured need, and `jolt-profiling` would add a second Jolt rev while deleting nothing. |
| PCS backends ([report](pcs.md)) | 13.1k → 12.8k | `akita.rs` and `whir/{mod,tests}.rs` split below 1,000 lines. Akita catalog moved under `pcs/akita/catalog` (eight dead items surfaced). One conformance suite now runs over every backend: since PR #40, Akita, WHIR 1/4 and Flock never ran it. Features removed, run-time default added. One commitment-header codec, pinned by known-answer tests. | Kept ours: `jolt-akita` uses Akita's prime-field route, and `jolt-openings` is prime-field. |
| Cross-area ([report](cross-area.md)) | 60.6k → 60.6k (mostly moves) | One `eq_at` and `subset_sums`; one `statement` module. One proof session, with `Labeled` and the codec in `protocol`. `exec.rs` dissolved into `prover::trace` and `router::route`. Product kernels in `sumcheck::product`; `timing` merged into `measure`. `cfg(zmm)` added; `WordAcc` lives in `field::simd`. Layered crate layout. Docs, specs and `limits.tsv` follow the moves. | n/a |

## Verification

Commands run from `crates/binary-jolt` on an Apple M-series host with `RAYON_NUM_THREADS=8` and the `build-fast` profile. CI is x86-64 Linux; x86 code was compile-checked with `cargo check --target x86_64-apple-darwin`, both with `-C target-cpu=sapphirerapids` (zmm on) and with CI's full-test flags (zmm off).

### Proof digests: identical at every merge and at `0c81ae5`

| Run | Bytes | sha256 |
| --- | --- | --- |
| `e2e_bench --pcs whir` (fibonacci) | 246,403 | `0f5fb820dca906660eff07960645c72a384d533c706f4f94ffd9acdaf1ab0788` |
| `e2e_bench --pcs flock` | 300,977 | `b643ec9a47a74db293cd2096e1dfac2bc03a84bdb44f78ec012468262cdbe4df` |
| `e2e_bench --pcs akita` | 164,221 | `5c1c0d2c5379d4d3a3da778efee0ee26d06633e39c9259ece2535a0b5cf422b1` |
| `frontend_bench` | 73,239 | `b8f2b7defa7648559eddb34e8c448f0fb33bd2be406f423601c778d67309f410` |
| `e2e_bench --pcs whir --guest …/sha2-chain` | 300,884 | `dc4f662bb609adee908b70c47019b30aa8c05ac9ebe1aac18b58a6ccf1ff24ae` |
| `e2e_bench --pcs whir --guest …/muldiv` | 252,259 | `0424171e86ba20b5202449c4eb1284327d36b86352b0cc6c4a0fafc134188241` |

Proving is deterministic, so these digests are the regression oracle. Any refactor that changes them changes the protocol.

### Timing: baseline binary vs merged binary, interleaved, WHIR

| Guest | Prove (ms) | Verify (ms) | Witness (ms) |
| --- | --- | --- | --- |
| fibonacci | 146 → 134 | 25 → 18 | 16 → 13 |
| muldiv | 361 → 349 | 25 → 18 | 16 → 13 |
| sha2-chain | ~1,455 → ~1,330–1,370 | 27 → 20 | ~278 → ~275 |

Akita fibonacci proves in about 700–800 ms, and the baseline measured 650–1,550 ms in the same session, so there is no regression. Most of the verify gain comes from building circuits directly and parsing the M table once. The cross-area head (`0c81ae5`) times within noise of `2de5160`, which the table measures.

Timing caveat: compare binaries built in the same target directory. Two builds of one commit in different worktrees differed by about 1%.

### Tests

- **Full suite** (`cargo test --profile build-fast --locked --no-fail-fast`): all lib and integration tests pass, with one exception below.
- **`j4h_limits`:** already failing on the baseline; fixed by the cleanup.
- **The exception:** `pcs::robustness::malformed_proofs_are_rejected_without_a_panic` fails only when it shares a process with the heavy `prover::e2e` / `program_slot` tests. One of its findings is "too slow to reject", a wall-clock limit. Run alone it passes: Akita 871, WHIR 1,487 and Flock 1,375 malformed proofs, 0 findings. CI already runs it on its own runner.
- **Circuit artifacts:** `every_instance_equals_the_generator` (ignored, run explicitly) passes for all 352 instances.
- **Other checks:** doc guardrails (`python3 .github/scripts/doc_guardrails.py`, run with an arm64 python that can call git) report 0 findings. Build and test compiles have no warnings. `cargo clippy` reports 48 warnings, none on lines the cleanup added.

To re-verify:

```bash
cd crates/binary-jolt
cargo test --profile build-fast --locked --no-run
cargo build --profile build-fast --locked --bins
for p in whir flock akita; do RAYON_NUM_THREADS=8 ./target/build-fast/e2e_bench --pcs $p --reps 1; done
RAYON_NUM_THREADS=8 ./target/build-fast/frontend_bench --reps 1
for g in sha2-chain muldiv; do RAYON_NUM_THREADS=8 ./target/build-fast/e2e_bench --pcs whir --guest ../../tests/fixtures/jolt-guests/$g --reps 1; done
cargo test --profile build-fast --locked --lib pcs::robustness   # alone
cargo test --profile build-fast --locked --lib every_instance_equals_the_generator -- --ignored
```

## Not verified here

- **CI workflows:** `ci.yml` (new `transcript-fork` job) and `full-tests.yml` (one integration build, `BINARY_JOLT_PCS` per backend) were edited but have not run in GitHub Actions.
- **x86-64 timing:** no x86 timing was taken. Kernels were only compile-checked for x86, and no hot-loop arithmetic was changed except as listed in [mul-bitz.md](mul-bitz.md) §3 (constant loop bounds, closure to function, a removed multiply-by-one).
- **LaTeX documents:** the report and security document were not touched. `docs/security/sections/delta-jolt-eei.tex` still describes the deleted machine. `AGENTS.md` requires a report revision after this merges.
- **Vendored docs:** `third-party/flock/FORK.md`, `third-party/plonky3-0d803737/README.md` and `vendor.py` still name the removed `pcs-*` features.
- **Fuzz lockfile:** the `jolt-transcript` fuzz crate's lockfile was not regenerated, because the nightly fuzz toolchain is not installed here.

## Feature-preservation review (external, on `ac221cb`)

A separate review checked the cleanup for lost features and reported six findings. Each was checked against the code.

| # | Finding | Verdict | Outcome |
| --- | --- | --- | --- |
| 1 | Per-role WHIR rates no longer selectable from the CLI, provider or corpus | Confirmed and important: on #54 the `whir-per-role` feature made committed-program and trusted-advice proofs 11–18% smaller | Restored as the run-time `BINARY_JOLT_WHIR_RATES=per-role`, used by `pcs::dispatch` and therefore by every entry point, by the corpus runner and by `guest_bench --pcs whir-per-role`. A selector test was added, and a CI step proves `merkle-tree` (program, trusted advice and trace slots) under it. |
| 2 | The `jolt_exec` execute-only CLI was deleted | Confirmed, but not restored | No script, CI job or tool invoked it on #54. Its checkpoint, census and trace-digest outputs came from the deleted second emulator. For execute-only runs, use Jolt's own emulator binary (`jolt-emu` in Jolt's `tracer`) or `jolt_eei::reference::Reference`. |
| 3 | The tracer differential missed extra stores and discarded advice reads | Confirmed and important | `testkit::lockstep::Lockstep` compares, at every boundary: the PC; the registers; the set of stored RAM addresses on both sides, plus their values; and the advice-tape read cursor (`Boundary::tape_at` against the tracer's `VirtualAdviceLoad` bytes). Both lockstep drivers use it. A new test shows that a forged extra store and a moved cursor are each caught. All 33 runnable fixture guests still agree under it. |
| 4 | The backend features are gone, so every build compiles all three backends | Confirmed | Restored as optional features `pcs-akita`, `pcs-whir` and `pcs-flock` (default: all three), keeping run-time selection among the built ones. A frontend-only build has none of the 42 Akita, Plonky3 or Flock packages. A one-backend build defaults to its backend (a Flock-only build gives the baseline Flock digest), and naming an unbuilt backend is an error that names the feature. All eight feature combinations build every target with no warnings, and CI checks the four reduced ones. The `default-pcs-*` features are not restored: run-time selection replaces them. |
| 5 | Corpus records changed fields under unchanged schema tags | Confirmed | Now `i1-corpus/v4` and `j4h-corpus/v2`, with the field mapping in each driver's module doc. The i1 number skips one because the doc guardrail reserves that label for protocol versions. |
| 6 | The transcript fuzz workspace lockfile was stale | Confirmed: `cargo metadata --locked` exited 101 | Regenerated; the transcript CI job now checks it with `cargo metadata --locked`. |

The review's other compatibility notes cover deliberate removals of code no proof used and are left as they are: FpCheck design B and BitZ Method 2 benchmark modes, the extra transcript sponges, the old RV64IMAC session, and the moved Rust paths.

## Known pre-existing issues (also on the baseline)

- **`advice-consumer` guest:** `e2e_bench --guest …/advice-consumer` fails verification with "guest RAM Twist Val evaluation final identity". The bench probably does not supply this guest's advice input.

## Open work, ranked

### Owner decisions (protocol or policy)

1. **Grouped Akita backend:** merge `Akita` and `AkitaGrouped`, or delete the uncertified grouped backend (about 1,300 lines).
   - It is unreachable from production: `BackendId::ALL` is Akita, WHIR and Flock only, and only its own tests call it.
   - Twelve size classes are certified.
   - A one-slot grouped proof is not byte-identical to a plain Akita proof, so merging the two changes Akita proofs.
2. **Verifier admission gate:** `prover::admitted()` is `const false`, so `e2e::verify` always refuses and callers use `verify_unadmitted`, which is the same verifier without the check.
   - Removing the gate means declaring the Jolt-compatible frontend reviewed (J5).
   - Proof bytes and verifier logic are unaffected either way.
3. **Circuit artifact hashing:** verification generates and hashes three circuit artifacts it never reads (`counts`, `block-manifest`, `rom-schema`).
   - Taking their hashes from `grid.json` would save about 2–3 ms per circuit build.
   - The run-time self-consistency check would become a test-time one. That test, `every_instance_equals_the_generator`, is `#[ignore]` and not run in CI today, so it would need to be added to CI first.

Decided: the precommitment OOD transcript's RV64IMAC tag is retired. Its session tag is now `magnetar/jolt/precommitment/1`, separate from the proof session `magnetar/jolt/1`.
- This changes C_P and C_T, and therefore committed-mode and trusted-advice proofs, for WHIR and Flock. Akita does not use this transcript.
- The two known answers covering it (WHIR's per-role transcripts and the committed `[P, T, G]` statement) are re-pinned.
- The six benchmark digests above are unchanged: those runs have no precommitted slot.

### Engineering (behaviour-preserving)

5. **Portable/ZMM twin kernels → one kernel with a shared scalar tail.** Candidates: `F2Tables::pair`, `AddrHist::{sum2, isum}`, the row folds, `eq_table_par`, twist `message_*`/`message_*4` and `products`/`products4`, and the prologue of `router::kernels::cycle_rounds`. This needs AVX-512 timing on an x86 host. See [sumcheck-core.md](sumcheck-core.md) and [memory-checking.md](memory-checking.md).
6. **Phase table for Spartan:** `spartan::prove_live` and `spartan::verify` both spell out the phase order. Give them one phase table, in the style of the `stages!` list.
7. **Prover/verifier stage symmetry:** stages name two functions each; one signature per stage would let the stage list carry a single entry. Thinner stage wrappers were deliberately skipped, because they would make generic reductions depend on prover pool types. See [orchestration.md](orchestration.md) and [cross-area.md](cross-area.md).
8. **One carry-less module:** `field::simd` and `spartan::kernels` still hold separate PMULL/PCLMUL kernels.
9. **`test-support` feature:** test-only hooks such as `whir/hooks.rs` should move behind one feature, so out-of-crate backends (GPU) can run the conformance suite.
10. **Rename `prover::honest`:** it is the production executor pass that chooses n, L, ℓ and d_U.
11. **Upstream the `jolt-transcript` delta, then delete the fork:** `full_prefix`, `grind_bits` and the sponge-state proof-of-work search go to Jolt and Akita first. Then move Akita from `jolt-field` to `jolt-algebra` and delete the re-export. With a new transcript rev, Jolt main's `verifier_message_oracle` can replace `pow::sponge_state`'s probe of the spongefish layout.
12. **Clippy:** clear the 48 remaining warnings, all on lines the cleanup did not add.

## Per-area reports

Each report has a Jolt comparison table, commit-by-commit evidence and a "proposed, not done" section. Some proposals in
those sections were later completed by follow-ups or the cross-area pass; the open-work list above is the current one.

- [root-jolt-forks.md](root-jolt-forks.md): root workspace, Jolt forks, `WordAcc`
- [execution.md](execution.md): emulator removal, tracer oracle, inline advice
- [circuit-witness.md](circuit-witness.md): circuit, witness, columns, statement, advice
- [sumcheck-core.md](sumcheck-core.md): sumcheck, eq, SIMD, trees, Spartan, definition layers
- [memory-checking.md](memory-checking.md): Twist, Next, ROM, routers
- [mul-bitz.md](mul-bitz.md): BitZ, FpCheck, M table, PoW
- [orchestration.md](orchestration.md) and [orchestration-layout.sh](orchestration-layout.sh): stages, e2e, Mosaic, runtime, layout
- [pcs.md](pcs.md): Akita, WHIR, Flock, features, conformance
- [cross-area.md](cross-area.md): the final single-writer pass
