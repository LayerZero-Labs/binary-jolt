# Cleanup: orchestration (prover driver, stages, runtime, crate layout)

Branch `cleanup/orchestration` (from `cleanup/pr54-architecture` @ 2bd0ec3).

## 1. Scope

`crates/binary-jolt/src/`: `prover/{mod,e2e,assemble,shout_sparse,sites,slots,honest,params,types,keygen,inputs,frontend,testkit}.rs`,
`prover/stage/`, `prover/ram/`, `mosaic.rs` + `mosaic/`, `pool.rs`, `workers.rs`, `timing.rs`, `measure.rs`, `lib.rs`,
`bin/{e2e_bench,frontend_bench}.rs`, `bin/guest_bench/`, the unowned integration tests, and the crate layout.

LOC of these files: 10,731 → 10,604 (−127, plus 279 lines moved from `mosaic.rs` into the new `mosaic/product.rs`).
The deletions are modest by design: the files in this area are mostly protocol logic that the component areas'
kernels call into; the large reductions available here are structural (section 4), and need the other areas'
branches merged first.

## 2. Jolt comparison

| component | Jolt counterpart (main 708e6a05) | decision | reason |
| --- | --- | --- | --- |
| frontend stage order (`prover/frontend.rs`) | `jolt-verifier` stage batch structs + `jolt-verifier-derive` member lists, expanded on the prove side by `jolt-prover::driver::impl_stage_prover!` | **adopted (idea)** | One stage list now drives both sides (`stages!`). Jolt's derive machinery (typed input/output claim aggregates, kernel bundles, recorder generics: `driver.rs` 609 + `stages/drivers.rs` 993 lines) is built for Jolt's sumcheck batches with uniform per-member kernels; our 13 stages are heterogeneous reductions (Spartan, Twist, trees, DL, Routers, Shout) exchanging claims through a tagged `Pool`, so a 20-line `macro_rules!` list gives the single-source ordering without the derive layer. |
| claim exchange (`prover/types.rs` `Pool`) | `jolt-openings` opening accumulator, `jolt-claims` | kept | Our pool carries virtual/address/committed binary-field claims tagged by producer and checked per consumer (`take_exact`); the openings are batched once at the end by the PCS seam, not per-polynomial as in Jolt's accumulator. Field type (GF(2^128) `K`) and claim shape differ; nothing to import unmodified. |
| end-to-end API (`e2e`, `assemble`, `keygen`, `inputs`) | `jolt-prover::{preprocessing, prover}`, `jolt-host::program` | kept, trimmed | Jolt's `preprocessing → prove → verify` split matches ours (`Preprocessed::{full,committed}` → `parts` → `e2e::prove*`/`verify*`); removed the duplicate `_with` entry points. |
| timing / measurement (`timing.rs`, `measure.rs`) | `jolt-profiling` (tracing-chrome/subscriber, memory-stats, sysinfo, pprof) | kept | `jolt-profiling` is a subscriber for `tracing` spans; we have no `tracing` instrumentation (only Akita's optional dep), and `measure.rs` records what jolt-profiling does not: per-stage NARG bytes and the `RoomAllocator`'s live-large-bytes peak. Importing it is a different Jolt rev (second tracer/common in the graph) plus ~6 deps for no deletion. Merge of our two modules proposed (section 4). |
| table pool + `RoomAllocator` (`pool.rs`) | none (Jolt uses the system allocator; tests install counting allocators) | kept | Measured in its own docs: avoids the kernel zero-fill of every >128 MiB (macOS) / >32 MiB (glibc) table per stage at 2^22..2^24 cycles, and the allocator keeps pooled tables under the live peak. The fibonacci/sha2 benches here never reach the pool's threshold, so removing it cannot be measured on them and would be a blind regression on large traces. |
| rayon pools (`workers.rs`) | `jolt-prover/src/profile.rs` builds its own `ThreadPoolBuilder` pools; Jolt's tests use 128 MiB stacks | kept | 64 MiB worker stacks (recorded overflows at n = 27) and a separate companion pool for the joint DL stages, which would deadlock as a job of the stage's pool. Plain rayon global pool cannot express either. |
| test scaffolding (`testkit.rs`) | Jolt keeps fixtures in `tests/support` and `#[cfg(test)]` modules | **adopted** | `testkit` is now compiled only for tests (`#[cfg(any(test, feature = "testkit"))]`, enabled for integration tests by a self dev-dependency). |
| product-sumcheck rounds (`mosaic/product.rs`) | `jolt-sumcheck` | kept | GF(2^128) fold-and-message kernels with x86 ZMM paths and a closed-form halted tail; Jolt's engine is prime-field and round-polynomial generic. Belongs in `sumcheck/` (other area) — see section 4. |

## 3. Changes made

All commits: `cargo build --profile build-fast --locked --bins` and `cargo test --profile build-fast --locked --no-run`
warning-free; proof digests equal to `BASELINE.md` for whir `0f5fb820…`, flock `b643ec9a…`, akita `5c1c0d2c…`,
frontend_bench `b8f2b7de…`, sha2-chain `dc4f662b…`, muldiv `0424171e…`.

1. **frontend: one stage list for the prover and the verifier** (`prover/frontend.rs`). The 13 pre-Mosaic stages were
   listed twice (prover with measurement scopes and interleaved witness releases; verifier bare). A `stages!` macro now
   holds `(name, prover, verifier [, release <witness columns>])` once; `prove_before_mosaic` and `verify` expand it.
   The `measured` helper is gone; the measurement names are unchanged (`frontend.<name>`).
2. **testkit only for tests** (`prover/mod.rs`, `Cargo.toml`, `Cargo.lock`). `prover::testkit` (940 lines: RV64
   encoders, random programs, synthetic stage fixtures, transcript round-trip helpers) has no non-test consumer; it is
   now `#[cfg(any(test, feature = "testkit"))]`, and `[dev-dependencies] binary-jolt = { path = ".", features =
   ["testkit"] }` enables it for the integration tests only. Release builds and the bins no longer compile it.
3. **dead code and needless optionality.**
   - `prover/slots.rs`: deleted `SlotLayout::kind1_with_fallback` + `with_fallback_under` + `enum Opening` (the
     grouped/per-slot Akita fallback; no caller), the `layout_geometry`/`slot_row_digest` pass-through wrappers and the
     unused `role_code`/`lifetime_code` re-export; inlined the single-caller `of_backend` into `for_program`.
   - `prover/params.rs`: `Backend::of` returned `Option` but every `BackendId` maps; now returns `Backend`. Deleted the
     unused `Backend::from_byte`. Call sites updated (incl. 3 mechanical cross-area edits, section 5).
   - `prover/mod.rs`: deleted unused `SEPARATOR`, `cells::INLINE_START`, `cells::STRICT_S0` (folded into the doc).
   - `prover/honest.rs`: deleted `run_streamed` (no caller; a one-line wrapper of `run_with_trace`); the duplicated
     `Setup` construction of `honest::run` and `assemble::parts_of` is one `Setup::of(record, table, n_max)`.
   - `prover/assemble.rs`, `prover/inputs.rs`: deleted `parts_from_elf_with` and `parts_from_elf_committed_with`
     (option-passing duplicates); `guest_parts` calls `Preprocessed::full(..).parts(.., opts)` directly.
   - `mosaic`: `product_rounds_after`'s `pool: bool` was `false` at its only call site; removed with its branch.
4. **mosaic.rs below 1000 lines**: the degree-2 product-sumcheck kernels (`fold_msg` x2 arch variants,
   `product_rounds_after`, `product_rounds_tail`, `ProductTail`, `EqSum`, `TailEntries`, `tail_stored`) moved to
   `mosaic/product.rs` (279 lines); `mosaic.rs` 1058 → 777.
5. **deslop** across the area's files: removed work-plan/ticket references (`J4a`/`J4b1`/`J4b2`/`J4c`/`J4k`/`J4m`/`J4x`,
   `I1-20`, `I1-13`, `G5 M2/M4`, `M3`, `P1`, `plan §2.15 item/interface N`, "frozen signature") from comments; kept
   spec-section references (`J6.5`, `J13.2`, …) that point into `specs/binary-jolt/`.

6. **clippy** in touched files: `is_multiple_of` (3 sites), a `Copy` clone; the remaining warnings there predate this
   branch (`params.rs` `x << 0`-style no-ops kept for layout readability, one complex type in `assemble.rs`).

Tests: `--lib` filters `mosaic`, `prover::stage`, `prover::slots`, `prover::assemble`, `prover::e2e` (8 end-to-end tests,
all backends), `workers`; integration tests `room_allocator`, `measure_peak`, `j4d_routers_stage`, `statement_binding`,
`j4x_run`, `j4c_precommit`: all pass.

Timing: no hot-path code changed (the stage macro expands to the same calls in the same order; the kernel move is a
file move; the deleted `pool` flag was constant `false`). The machine was saturated by other agents' builds during
this work (sha2-chain prove_ms 5–13 s vs 1.4 s baseline for *both* the baseline and this branch's binaries, run
interleaved), so timings could not resolve differences below that noise; a re-run on a quiet machine is advised.

## 4. Proposed, not done

1. **Crate layout** (`docs/cleanup/orchestration-layout.sh`). The crate root has 30 flat modules. Proposed layers:
   - `field/`: `simd` (+ `simd_x86`), `eq`
   - `subprotocols/`: `sumcheck`, `spartan`, `twist`, `tree`, `router`, `dl`, `next`, `mosaic`, `mtable`, `bitz`, `fpcheck`
   - `zkvm/`: `exec`, `rom`, `inlines`, `jolt_eei`, `witness`, `columns`, `circuit`, `statement`, `statement_jolt`, `prover`
   - `pcs/`: unchanged, plus `pcs_pins.rs` → `pcs/pins.rs`, `akita_catalog/` → `pcs/akita_catalog/`
   - `runtime/`: `pool`, `workers`, `timing`, `measure`
   - root: `lib.rs`, `protocol.rs`

   Phase A of the script moves the files with `git mv`, writes the layer `mod.rs` files, fixes the relative
   `include_*!`/`#[path]` paths (circuit, inline templates, Akita catalog, pins; and `tools/gen_pcs_pins.py`), and keeps
   every old `crate::x`/`binary_jolt::x` path compiling through root re-exports, so it can run on the merged tree with
   no conflicts (it also rewrites `pub(in crate::x)` visibilities, which a re-export cannot satisfy). Phase B
   (`--rewrite`) rewrites the paths and drops the re-exports; grouped imports need a manual pass. Tried on a scratch
   worktree of the baseline (2bd0ec3): phase A passes `cargo check --all-targets` as is; after phase B, three grouped
   imports remain (`bin/guest_bench/mod.rs`, `tests/pcs_seam.rs`: `binary_jolt::{prover::..}`;
   `bitz/profile_tests.rs`: `crate::{mtable::..}`). Run after all area branches are merged; then `doc_guardrails.py`
   for moved-file links. Risk: none to proofs; only paths. Effect: navigation; LOC neutral.
2. **Product-sumcheck kernels into `sumcheck/`.** `mosaic/product.rs` is used by Mosaic and Shout; it is the same
   degree-2 fold as `sumcheck::dense` (`dense_product_rounds`) with a fused message pass and a halted-tail variant.
   Plan: move to `sumcheck/product.rs`, make `dense_product_rounds` call `product_rounds_after`, delete the slower
   duplicate; measure sha2-chain prove_ms. Needs the sumcheck area's branch first.
3. **One measurement module.** `timing.rs` (`BINARY_JOLT_TIMING` stderr spans, ~100 call sites in other areas) and
   `measure.rs` (`BINARY_JOLT_MEASURE` JSON scopes with NARG bytes, 14 call sites) both time wall/CPU and sample RSS.
   Plan: one `Scope` type with an optional NARG length, rendered as either the stderr line or the JSON record;
   `timing::span(name)` becomes `measure::scope(name, None)`; the RSS sampler and `/proc` peak logic merge. Expected
   −120 lines; cross-area call-site rename, so after merge.
4. **Stage functions with one signature.** The stage list still names two functions per stage because the stage
   modules export `prove_*`/`verify_*` free functions with different names (`routers::prove_store`,
   `definition_layers::prove_memory`, …). A `trait Stage { const NAME; fn prove(..); fn verify(..); fn release(..) }`
   on 13 unit structs would make the list a tuple of types and let tests iterate it (e.g. the per-stage negative tests
   in `tests/j4d_routers_stage.rs`), but it adds ~13 impl blocks for no deletion; worth it only together with item 5.
5. **Prover/verifier stage symmetry.** Each stage's prover and verifier both take their inputs from the pool and push
   the same claim layout (`register::inputs`/`push`, `routers::routers_claims`/`store_claims`, …), and several stages
   (`spartan`, `register`, `routers`) are 3-line wrappers over `crate::<subprotocol>::{prove, verify}`. Folding the
   pool take/push into the subprotocols' outputs (each subprotocol returning a `Claims` directly) would delete most of
   `prover/stage/{spartan,register,next,routers}.rs` (~300 lines). Needs the router/twist/spartan areas.
6. **`e2e::verify` admission gate.** `prover::admitted()` is `const false`, so `e2e::verify` always refuses and every
   caller uses `verify_unadmitted`. If kind 1 is the only kind, drop the gate and rename `verify_unadmitted` →
   `verify`; that is a policy decision (the gate marks the unreviewed status), so it is left to the owner.
7. **`e2e::prove*` entry points.** Done (follow-up commit): `prove`, `prove_owned` and `prove_owned_with_sizes` are
   one `prove(key, pub, wit, g, pre) -> (narg, Sizes)`; callers that keep G pass `wit.slots.words.clone()`. The
   workers install site is now `prover::e2e::prove`.
8. **`prover::honest` naming.** `honest.rs` is the production run (the executor pass that chooses n, L, ℓ, d_U), not
   test scaffolding; `testkit::honest` is unrelated test fixtures. Rename `honest` → `run` and `testkit::honest` →
   `testkit::programs` after merge (touches ~10 integration tests and `trace.rs`/`guest_trace.rs`).

## 5. Cross-area notes

Mechanical edits outside this area (all from `Backend::of` no longer returning `Option`):
- `src/bin/jolt_trusted_advice.rs`: `Backend::of(B::ID).ok_or_else(..)?` → `Backend::of(B::ID)`.
- `src/prover/advice/forgery_tests.rs`: dropped `.expect("a Jolt backend")`.
- `tests/j4c_precommit.rs`: dropped `.expect(..)`.

Follow-up (item 7) call-site edits in other areas: `pcs/robustness.rs`, `pcs/select.rs` (also its workers pin name),
`prover/program_slot/committed_tests.rs`, `docs/magnetar-cleanup.md`.

For other areas: `mosaic::{product_rounds_tail,
tail_stored, ProductTail, EqSum}` are still re-exported from `crate::mosaic` for `prover/stage/shout.rs`.
