# Cleanup report: `pcs`

## 1. Scope

`crates/binary-jolt/src/pcs/` (seam, select, channel, conformance, robustness, `akita` + `akita/`, `flock/`,
`hash/whir/`), `src/akita_catalog/` (now `src/pcs/akita/catalog/`), `src/pcs_pins.rs`, `tests/pcs_seam.rs`,
`tests/grouped_uncertified.rs`.

| | before (2bd0ec3) | after |
| --- | --- | --- |
| Rust lines (`find src/pcs src/akita_catalog src/pcs_pins.rs tests/pcs_seam.rs tests/grouped_uncertified.rs -name '*.rs' \| xargs wc -l`) | 13,128 | 12,798 (12,776 after the first round; the second adds the header known answers) |
| files over 1000 lines | 3 (`akita.rs` 1066, `whir/mod.rs` 1010, `whir/tests.rs` 1049) | 0 (largest: `akita/grouped.rs` 929) |
| Cargo features of the area | 9 (`pcs`, `pcs-{akita,whir,flock}`, `default-pcs-{akita,whir,flock}`, `whir-per-role`, `default`) | 0 (default backend chosen at run time) |

## 2. Jolt comparison

| component | Jolt counterpart | decision | reason |
| --- | --- | --- | --- |
| `Pcs` trait (params, keys, commit/encode/decode, send/receive commitment, open/verify over a layout) | `jolt-openings::CommitmentScheme` + `BatchOpeningScheme` (main 708e6a05), `jolt-crypto::Commitment` | kept | Jolt's trait is over `JoltField` (prime) and `MultilinearPoly<F>`; ours opens GF(2)-valued bit claims on packed 128-bit carriers, binds a slot `Layout` and a parameter identity, and runs on binary-jolt's `jt` transcript with typed hints. Jolt's design point that we already share: stateless, no accumulator (the seam hands the batch explicitly). Jolt splits batching into an extension trait; ours has exactly one batch shape (one claim per slot), so a second trait would only add a layer. |
| opening accumulator / batched openings | `jolt-openings::{claims,prefix}` (`PrefixPackedLayout`, `HomomorphicBatch`) | kept | No homomorphic batching across our backends (two hash-based, Akita batches inside its own grouped root); the PIOP reduces every shape to one bit claim per slot. |
| Akita glue (`pcs/akita*`) | `jolt-akita` (main) | kept | `jolt-akita` targets Akita's prime-field Solinas route with Jolt's one-hot families (`one_hot_family.rs`, `trace_onehot/`), depends on `jolt-openings`/`jolt-crypto` and Akita's main branch. We use Akita's *binary* root (`BinaryCarrierSource`, `binary-claim` shape, `experimental` branch rev 90af197f). No shared code path; importing it would add a second Akita in the graph and none of our routes. |
| backend shaping (one type per backend behind one trait) | `jolt-dory`, `jolt-hyperkzg` (`scheme.rs` + `types.rs`) | adopted (layout only) | Same idea already in place; `akita` and `whir` now follow the scheme / types / helpers split (`akita/{row,sites,catalog}`, `whir/{adapter,residency,hooks}`). |
| transcript channel glue (`channel.rs`) | `jolt-transcript` | kept | Built on binary-jolt's `jt` (GF(2^128)/GF(2^256) squeezes, hint tokens bound to absorbed data); other areas own the transcript. |

## 3. Changes made

All commits on `cleanup/pcs`; every gate run from `crates/binary-jolt`.

1. **b47ab43 `pcs/akita`: Akita catalog moved under `pcs/akita/catalog`, dead code dropped.** The four adapted Akita
   example files were compiled via `#[path = "../akita_catalog/…"]` under `allow(dead_code)`. Removing the allow showed
   eight dead items (`build`/`plan_only`/`load` benchmark entry points, `Claims`, `words`, `evaluate`, `host`, …).
   Deleted; `claims.rs`'s one live function (the source descriptor) folded into `plan.rs` (ex-`catalog.rs`); the
   one-function `metrics` module inlined into `akita::hex`. NOTICE, MODIFICATIONS.md, provenance and README paths
   updated.
2. **c3c3e16 features.** Removed the legacy alias `pcs = ["pcs-akita"]` and the `whir-per-role` mode (later restored as the run-time `BINARY_JOLT_WHIR_RATES=per-role`; see README.md) (it only changed
   what `DefaultHash` aliases; `PerRoleHash` keeps naming the per-role set, and its tests already name it). Spec J10,
   the WHIR note and the README updated.
3. **9417416 `pcs/akita` decomposition.** `akita.rs` 1066 → 724: pinned rows and identities to `akita/row.rs`, the T79
   site table to `akita/sites.rs`. Prover and verifier keys share row lookup, layout assembly and `PcsKey`
   (`row_key!`); `prover_key`/`verifier_key` became one-liners. The grouped backend reuses the singleton's
   `root_sites`/`plan_sites` instead of a copy. `equals_registered_derivation` lost its env-gated `eprintln!` debug
   dump; `setup.rs` lost its `BINARY_JOLT_SETUP_TIMING` step printer (the crate has `timing`).
4. **63d3a24 `pcs/hash/whir` decomposition.** `mod.rs` 1010 → 715: Plonky3 adapter to `adapter.rs` (now
   `pub(super)`, was `#[doc(hidden)] pub` with no outside user), residency release/restore to `residency.rs`, test
   hooks (`lie`, `verdict`, `lying`) to `hooks.rs`. `tests.rs` → `tests/mod.rs` + `tests/per_role.rs`. Reasoned
   clippy allows on the characteristic-2 `Sub` impls; type aliases for two complex test types.
5. **971ea7b generic conformance run; deslop.** Finding: `Pcs`'s doc makes admission conditional on the conformance
   suite, but since #40 only grouped Akita and per-role WHIR still ran it — not Akita, WHIR 1/4 or flock.
   `conformance::suite` + `every_registered_backend_passes_the_suite` runs it through `dispatch` on each registered
   backend's smallest certified trace layout (one test, parameterized by backend). Plan-ID references (J1, J1b, J7,
   J7w, J7f) and links to deleted design docs removed from module docs. `tests/pcs_seam.rs` clippy fixes.

Gates (head of the branch, Apple Silicon, `RAYON_NUM_THREADS=8`, build-fast): bins and all test targets build with
no warnings; clippy clean on the touched files (pre-existing: `channel.rs` "items after a test module").
`--lib pcs::hash`: 31 passed, 1 ignored (423 s); `--lib pcs:: --skip pcs::hash`: 15 passed, 5 ignored (503 s,
including the new suite run, robustness and the select end-to-end test); `--test pcs_seam`, `--test
grouped_uncertified`: pass. Proof digests equal BASELINE.md for all four: whir `0f5fb820…0788` (246,403 B), flock
`b643ec9a…e4df` (300,977 B), akita `5c1c0d2c…22b1` (164,221 B), frontend_bench `b8f2b7de…f409` (73,239 B). No hot-path
code was edited (moves, visibility, key assembly, test code, docs), so timings were not compared beyond the single
reps above, which were taken while other agents were building (noisy).

### Second round (after review)

0. **Akita timing.** The single 3442 ms rep was noise. Interleaved runs, `--reps 3` each, `RAYON_NUM_THREADS=8`,
   baseline binary vs branch binary (head b765ba4), load average 30 to 60 from other agents:

   | round | baseline prove_ms | branch prove_ms |
   | --- | --- | --- |
   | 1 | 1189, 1138, 992 | 1469, 1342, 1057 |
   | 2 | 1882, 1666, 2523 | 851, 757, 684 |

   The ranges overlap and swap order between rounds; digests identical (`5c1c0d2c…`). No regression; nothing to bisect.
6. **30e723e every backend built; run-time default.** The `pcs-akita`/`pcs-whir`/`pcs-flock` and `default-pcs-*`
   features are gone (Cargo.toml has no `[features]`; the backend dependencies are unconditional). The default is
   `pcs::default_backend()`: `BINARY_JOLT_PCS` = `akita` | `whir` | `flock`, binary WHIR when unset. `dispatch` is
   total (a const check pins each arm's id), so `registered()`, `is_registered()` and the unreachable arm are gone.
   `DefaultPcs` became `with_default_pcs!` in the default-backend tests (skipped under Akita where an Akita test
   exists), `DefaultHash` where a test needs some backend, and a `CorpusPcs` trait with a run-time match in the corpus
   driver (WHIR's residency and cache stay WHIR-only). `full-tests.yml`: one `build-integration` job builds `corpus`
   and `statement_binding` once; each backend job sets `BINARY_JOLT_PCS`. The unused `e2e-akita` cargo alias is gone.
7. **830d406 header known answers**, then **a2accf8 the shared header** (`pcs::commitment_header`, used by WHIR's and flock's
   encode and decode), and `channel::record` moved to `channel/record.rs`, which clears clippy's "items after a test
   module" warning.

Gates for the second round (head a2accf8): bins and all test targets build with no warnings; clippy clean on the
touched files. Digests unchanged on the head binary: whir `0f5fb820…0788` (prove 153 ms), flock `b643ec9a…e4df`
(222 ms), akita `5c1c0d2c…22b1` (739 ms), frontend `b8f2b7de…f409`; the run-time default was checked too (no flag:
whir; `BINARY_JOLT_PCS=flock`: flock's digest). Lib tests: `pcs::select`, `prover::e2e`,
`prover::program_slot::committed_tests`, `prover::slots`, `prover::assemble`, `prover::advice::forgery_tests`: 34
passed; `pcs::header_kats`, `pcs::flock`, `pcs::hash`: 42 passed, 1 ignored.
`statement_binding`, `j4c_precommit`, `pcs_seam`, `grouped_uncertified` and the corpus `a_small_guest_proves_and_verifies`
pass with `BINARY_JOLT_PCS` set to each of whir, flock and akita.

Later, after the feature-preservation review, the per-backend features came back as optional `pcs-akita`, `pcs-whir` and
`pcs-flock` (default: all three), with run-time selection among the built backends; see [README.md](README.md).

## 4. Proposed, not done

1. **Collapse `Akita` and `AkitaGrouped`.** Both implement `Pcs` with overlapping key/geometry/verify code
   (`grouped.rs` re-implements the descriptor/pin checks of `verify_opening_on`). Grouped Akita is uncertified; if it
   is the future multi-slot path, the singleton could become its one-slot case (needs byte-identical singleton
   proofs, which a one-slot grouped root does not give today: different root). Otherwise delete `grouped.rs`
   (929 + 368 test lines) until it is certified. Decision for the protocol owner.
2. **Move test-only hooks out of production modules behind one `test-support` feature.** `whir/hooks.rs`,
   `transport::regions`, `channel::record`, channel's vacuity detector, flock's equivalents: all `cfg(test)`, which
   also blocks running the suite from another crate (the trait doc's GPU-backend obligation).
3. **Vendored docs still name the old features.** `third-party/flock/FORK.md`, `third-party/plonky3-0d803737/README.md`
   and `vendor.py` mention `pcs-flock`/`pcs-whir`; they are read-only here, so update them with the next vendoring.

`pcs_pins.rs` / `tools/gen_pcs_pins.py` / `flock/rows.pins`: all needed. `pcs_pins.rs` is the generated pin table
read by Rust (`include!`) and by five security scripts (`docs/security/artifacts/*`); the generator enforces
`certified-rows.json`; `rows.pins` is flock's certified-row list checked by `rows_equal_the_pins` and the external
site checker. No duplication between them (different backends, different evidence).

## 5. Cross-area notes

Mechanical edits outside the area: `tests/corpus.rs` (the `whir-per-role` doc line; then the run-time backend:
`CorpusPcs`, `drive_with`), `tests/{j4c_precommit,statement_binding}.rs`, `src/bin/{e2e_bench,frontend_bench,
jolt_trusted_advice,guest_bench/mod}.rs`, `src/prover/{e2e,slots,assemble}.rs`, `src/prover/advice/forgery_tests.rs`,
`src/prover/program_slot/committed_tests.rs` (cfg lines removed, `DefaultPcs` replaced), `.github/workflows/full-tests.yml`,
`crates/binary-jolt/.cargo/config.toml`, `docs/flock-backend.md`, `README.md`, `NOTICE`, `MODIFICATIONS.md`, `docs/third-party-provenance.md`,
`docs/notes/binary-whir-backend.md`, `specs/binary-jolt/jolt/J10-slots.md` (feature and path mentions only).
Public API change: `pcs::DefaultPcs`, `DEFAULT_BACKEND`, `registered()` and `BackendId::is_registered` are gone;
`choose` returns `Result`, `dispatch` returns `J::Output` directly; new `default_backend`, `DEFAULT_ENV`,
`with_default_pcs!`. Callers in other areas should prove with `dispatch(choose(None)?, job)`.
