# Execution area cleanup

Branch `cleanup/execution`, from `cleanup/pr54-architecture` (2bd0ec3).

## 1. Scope

`crates/binary-jolt/src/`: `jolt_eei.rs` and `jolt_eei/`, `exec.rs` and `exec/`, `inlines/`, `prover/templates/`,
`prover/exec.rs`, `prover/guest_trace.rs`, `prover/trace.rs`, `bin/jolt_exec.rs`, `bin/jolt_trusted_advice.rs`, and
the execution tests (`jolt_exec`, `j4x_exec`, `j4x_run`, `j4x_honest`, `exec_review`, `j4g_traps`, `j4d_inlines`,
`fs_census_jolt`, `j4h_limits`). The corpus drivers `tests/corpus.rs` and `tests/j4h_corpus.rs` used the deleted
machine as their reference and were ported too.

LOC (the files above plus `prover/advice_source.rs`, `find … -name '*.rs' | xargs wc -l`): **14 898 → 9 685**
(−5 213). First round (machine): −3 210; second round (inlines, advice, `Host`): about −2 000 Rust lines, plus the
21 900-line `src/inlines/templates-44a878f0.rows` data file only the deleted interpreter read.

## 2. Jolt comparison

| Component | Jolt counterpart (pin 44a878f0) | Decision | Reason |
|---|---|---|---|
| `jolt_eei::machine::Machine` (1 020 lines) + `machine/diagnostics.rs` (census, `TraceDigest`, state hash) + `jolt_eei::inline` (dispatch) + `jolt_eei::temps` (vr40) | `tracer::emulator::Emulator` / `Cpu::tick` | **imported (deleted ours)** | The proving path already ran Jolt's tracer (`prover::guest_trace`); the local machine was a second, independently written emulator used only by the `jolt_exec` CLI and as the test oracle for `MachineJ`. The tests now step the tracer itself (`jolt_eei::reference`, 170 lines), so the oracle is the pinned implementation instead of a re-implementation of it. Every differential test that used the machine passes unchanged in substance against the tracer (`j4x_exec`, `j4g_traps` including its mutation test, `j4x_run`, `j4h_corpus`), which shows the machine added no checking power. |
| `bin/jolt_exec` (execute-only CLI, JSON report with census/digests/checkpoints) | `tracer` binary (`tracer/src/main.rs`) | **deleted** | Only consumer of the machine's census and checkpoints; no script or doc in the repo runs it. |
| J2 trace digest inside the prover's executor (`prover::exec::absorb_step`, `Host::absorb_tape`, `RunJ::digest`, `RunFacts::digest`, `assemble::PartsOptions { j2_digest }`) | — | **deleted** | Existed only to be compared with the deleted machine; no proof reads it. Removes a per-instruction journal sort and register scan from the default (`j2_digest: true`) witness pass, a whole options type and two `*_with` entry points. |
| `prover::exec::MachineJ` (row-level executor over Magnetar's table) | `tracer` cycles + `jolt-witness` | **kept** | It produces Magnetar's rows: templates differ from Jolt's virtual sequences (split rows, fused loads, Magnetar temporaries, pool rows at odd fetch coordinates, window RAM, the J6.3 refusals). Jolt's cycles already feed it (`guest_trace`: operands and results of single-row instructions, advice words, stores); the intermediate cells of a template have no Jolt counterpart. |
| `prover::guest_trace` (tracer → per-instruction records) | `tracer::trace`, `Cycle` | **kept** (already Jolt's tracer) | Thin adapter; it streams one instruction's cycles at a time to a temp file. |
| `jolt_eei::image` (ELF admission + runtime image) | `jolt-program` `decode_elf`, `tracer::emulator::setup_program` | **kept**, dead parts deleted | The table builder needs Jolt's *admission* sweep starts and section-order image, which `jolt-program` at the pin does not expose as a reusable value (it builds bytecode directly). Deleted the four functions only the CLI used (`admission_byte_map`, `byte_map`, `code_words`, `segment_mismatches`) and the PT_LOAD parser `exec/elf.rs` they needed. |
| `jolt_eei::layout` | `common::jolt_device::MemoryLayout` | **kept** (already delegates to Jolt) | Checked constructor over Jolt's layout; `MemError` (machine-only) deleted; the advice-write range check moved here from the machine. |
| `jolt_eei::decode`, `jolt_eei::ext` | `tracer::instruction::Instruction::decode` | **kept** | Used by the table builder and templates to classify words without running the tracer. |
| `inlines/` (pure re-implementation of 14 inline kinds, their advice, 256-bit arithmetic, an inline-template interpreter; 1 986 lines + a 21 900-line row file) | `tracer` (`Emulator::tick` on the inline word) and `InlineRegistration::build_advice` of the linked `jolt-inlines-*` crates | **imported (deleted ours)** | `tests/j4d_inlines.rs` now runs each call on the tracer (state set through `Reference::cpu()`), taking its RAM and `VirtualAdvice` words; untraced `MachineJ` runs call Jolt's own advice builders (`find_inline_registration(..).build_advice` over the machine's registers and window RAM), which also covers the 13 kinds ours never implemented. The D6 Grumpkin non-termination check in `guest_trace` keeps two moduli constants and uses `glv::divrem`. |
| `prover::exec::Host` trait, `AdviceSource` trait, `QueueAdvice`, `NoAdvice` | — | **collapsed** into `HonestHost` | One concrete host: `begin(m, pc_f, traced)`, `next`, `panic_stored`. The only other behaviour tests needed (arbitrary advice for refutation tests) is `HonestHost::with_forged_advice`. The executor takes `&mut HonestHost` instead of `&mut dyn Host`. |
| `prover/templates/` (Magnetar templates) | `jolt-program/src/expand/*` | **kept** | Templates are Magnetar row programs over 128 binary-field cells with Magnetar's modes; Jolt's sequences are the reference they are checked against (`j4g_traps`, `j4d_inlines`, `guest_trace`'s `Origin::Jolt` mapping). |
| `bin/jolt_trusted_advice` | — | **kept** | Provider tool with its own test (`j4c_precommit`). |

## 3. Changes made

**28efe3b — execution: step Jolt's tracer instead of a second local emulator** (code and tests; the spec/doc
updates and this report are the next commit).

- New `jolt_eei::reference` (170 lines): `Reference` wraps `tracer::create_emulator` and steps it one guest
  instruction at a time (`Emulator::tick`), returning the stored doublewords; exposes `pc`, `registers()` (Jolt's
  `x[1..40]`: guest registers, the two reservation virtual registers, the six CSR virtual registers, the same
  numbering as `MachineJ`), `halted`, `outputs`, `panicked`, `take_advice_tape`, and `cpu()` for tests that set or read
  state directly. Tracer panics become `Fault { pc, message }`. `minimal_elf` replaces four copies of the same ELF
  builder in the tests.
- Deleted `jolt_eei/machine.rs` (1 020), `machine/diagnostics.rs` (258), `jolt_eei/inline.rs` (129),
  `jolt_eei/temps.rs` (177), `bin/jolt_exec.rs` (162), `tests/jolt_exec.rs` (959), `tests/exec_review.rs` (214),
  `exec/elf.rs` (167), and the CLI-only `Image` helpers and `layout::MemError`.
- Ported to the tracer: `j4x_exec` (MachineJ lockstep: PC, x1..x39 and every stored doubleword at every
  instruction boundary, tape at the end; unsatisfiable runs stop where the tracer panics), `j4g_traps` (every J8
  template from a chosen state, including the mutation test, against one tracer step), `j4x_run` (advice-write
  cases), `j4h_corpus` and `corpus` (reference outputs/panic/steps; JSON keys `j2` → `tracer`,
  `outputs_match_j2` → `outputs_match_tracer`; `digest_match_j2` dropped).
- Executor: removed the J2 digest (`absorb_step`, the store journal, `Host::absorb_tape`, `DeviceView`, the
  `with_digest` flag, `RunJ`/`StreamEnd`/`RunFacts::digest`); `on_boundary` takes `(&MachineJ, &Boundary)`; the
  executor takes `panic_k: Option<u64>`. `assemble::PartsOptions`, `parts_from_elf_with` and
  `parts_from_elf_committed_with` are gone (their only option was the digest).
- `advice_write_range`/`ADVICE_WRITE_CALL_ID` moved from the machine to `jolt_eei::layout`; `Device` to `jolt_eei`.

Evidence (Apple Silicon, `RAYON_NUM_THREADS=8`, build-fast):

| bench | sha256 (= baseline) |
|---|---|
| e2e whir | 0f5fb820…ab0788 |
| e2e flock | b643ec9a…4cdbe4df |
| e2e akita | 5c1c0d2c…cf422b1 |
| frontend | b8f2b7de…309f410 |
| e2e whir sha2-chain | dc4f662b…1ae |
| e2e whir muldiv | 0424171e…88241 |

`witness_ms` on sha2-chain, `--reps 5`, baseline and branch binaries interleaved twice on a machine shared with other
agents (prove_ms ≈ 4× the quiet baseline): baseline 1192/1067/960/506/555 and 683/610/750/491/651; branch
551/519/492/580/681 and 587/567/801/566/565 (medians 960, 651 vs 551, 567). No regression; the benches already ran
with `j2_digest: false`, so the timed path only loses a branch. The default `parts_from_elf` path (corpus, e2e
tests) no longer sorts a store journal and scans 39 registers per instruction.

Tests run green: `j4x_exec`, `j4x_run`, `j4x_honest`, `j4x_planes`, `j4g_traps`, `j4d_inlines`, `j4d_routers_stage`,
`fs_census_jolt`, `j4h_limits`, `j4h_corpus`, `corpus` (default whir backend), `j4c_advice`, `j4c_precommit`,
`j4b1_table`, and the lib tests under `jolt_eei`, `prover::{exec, guest_trace, advice_source, templates, honest,
trace}`, `inlines`, `mtable::product`. `cargo build --bins` and `cargo test --no-run` have no warnings; clippy reports
nothing new in touched code (the pre-existing complex-type and doc-indent lints in tests remain).

**Docs and specs commit.** The specs that named the deleted machine as the executable semantics (`eei.md`,
`jolt.md`, `jolt/J5, J6, J8, J11, J12, J14`) now name the tracer and `jolt_eei::reference`; `docs/magnetar-cleanup.md`
updated. `tools/jolt-examples/limits.tsv`: `EEI_KIND` renamed `JOLT_EEI_ID` and `TRACE_BUFFER_BYTES` added (the
whitelist test failed on the baseline already).

**Second round (proposals 1 to 3): the tracer as the inline oracle, Jolt's advice builders, one host.**

- `tests/j4d_inlines.rs`: `call()` and `glv_honest()` run the inline word on the tracer (`[inline, j .]`, registers
  x1..x31 and the operand RAM set through `Reference::cpu()`, stack-resident operands) and compare the template
  interpreter's RAM, registers and advice consumption with the tracer's; a tracer panic must be an unsatisfiable
  sequence. Thresholds unchanged (honest calls: > 1 000 matched, > 20 faults; strict edges: > 300 / > 100), all pass.
  `Reference::advice()` returns the last step's `VirtualAdvice` words.
- `prover/advice_source.rs`: untraced runs take inline advice from `InlineRegistration::build_advice` (a
  `MachineView` implements Jolt's `InlineAdviceContext`; a builder panic is an `AdviceError`). `Host`,
  `AdviceSource`, `QueueAdvice`, `NoAdvice` and `WindowView` deleted; `HonestHost::{begin, next, panic_stored}` are
  inherent; `with_forged_advice` replaces the test-only `AnyAdvice` host in `j4x_exec`.
- `src/inlines/` deleted (all of it); `guest_trace`'s D6 check uses `GRUMPKIN_Q`/`GRUMPKIN_R` (whitelisted in
  `limits.tsv`) and `glv::divrem`.
- Specs J11/J12 and `docs/third-party-provenance.md` no longer cite the deleted modules.

Evidence: the six digests are again identical to the baseline (whir 0f5fb820…, flock b643ec9a…, akita 5c1c0d2c…,
frontend b8f2b7de…, sha2-chain dc4f662b…, muldiv 0424171e…). sha2-chain `witness_ms`, 5 reps, interleaved twice:
baseline 420/587/835/788/537 and 432/332/429/324/292 (medians 587, 332); branch 504/384/319/313/426 and
309/587/455/312/331 (medians 384, 331). The prover path is traced, so it never calls the advice builders; the
remaining change on it is static dispatch to `HonestHost`. `guest_trace`'s
`adapted_witness_matches_each_reference_cycle` (untraced run with Jolt's builders against the traced run, cycle for
cycle, on muldiv, sha2-ex, advice-demo and secp256k1-ecdsa-verify) and every test listed above pass.

## 4. Proposed, not done

1. **Delete `rom::Rom::jolt` (other area; the coordinator handles it at merge).** Its only callers were the deleted machine and tests; `rom::jolt_row`
   stays (the table compiler uses it).
2. **Rename `exec.rs`.** After this cleanup it holds only `Col` and the shift/load/store routers; `trace_col.rs` (or
   moving the routers next to `router/` and `Col` next to `prover::trace`) would match its content. Pure move,
   touches the router area's imports (6 files).
3. **Keep `MachineJ` and `jolt_eei::image`.** Deriving Magnetar's rows directly from Jolt's `Cycle`s would need a
   per-template map from Jolt's virtual-sequence rows to Magnetar rows for every template (the `Origin::Jolt` map
   exists only for inlines) plus the window-RAM and J6.3 checks `MachineJ` performs; it would not shorten the code.
   `jolt-program` at the pin builds bytecode from `decode_elf` but does not expose the admission sweep and section-
   order image the table builder needs.

## 5. Cross-area notes

Call-site updates in other areas (mechanical, required by the API change):
- `prover/honest.rs`: `run_with_trace`/`run_streamed` lose `with_digest`; `RunFacts::digest` and the `DeviceView`
  construction are gone (`panic_k` instead).
- `prover/assemble.rs`: `PartsOptions`, `parts_from_elf_with`, `parts_from_elf_committed_with` removed;
  `Preprocessed::parts(fixture)`.
- `prover/inputs.rs`: `guest_parts` calls `parts_from_elf`.
- `prover/advice_source.rs`: imports from `jolt_eei::layout`; `absorb_tape` and the `digested` field removed.
- `prover/testkit.rs`: `Device` path and two doc comments.
- `mtable/product.rs` (test), `tests/j4x_planes.rs`, `tests/j4x_honest.rs`, `tests/j4d_routers_stage.rs`: `None`
  for `DeviceView::default()`, two-argument `on_boundary`.
- `tests/corpus.rs`, `tests/j4h_corpus.rs`: ported to `jolt_eei::reference` (JSON keys renamed as above).
- `tools/jolt-examples/limits.tsv`: two entries (pre-existing failure).

Second round: `src/lib.rs` (the `inlines` module line), `tools/jolt-examples/limits.tsv` (two Grumpkin moduli),
`tools/jolt-inlines/jolt-rows/src/glv.rs` (a doc comment), `docs/third-party-provenance.md` (three rows now say
removed).

Suggestions: the `rom` area can drop `Rom::jolt` (item 4); `docs/security/sections/delta-jolt-eei.tex` still
describes the J2 machine (LaTeX left untouched per the brief).
