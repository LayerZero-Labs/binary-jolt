# Cleanup: memory checking (Twist, Routers, Next, ROM)

Branch `cleanup/memory-checking`, from `cleanup/pr54-architecture` (2bd0ec3).

## 1. Scope

`crates/binary-jolt/src/`: `twist/` (register, RAM, sparse matrix, Val evaluation), `next.rs`, `rom.rs` + `rom/`,
`router.rs` + `router/`; the integration tests `tests/{router,router_row_rounds,j4d_router,j4d_router_k1,
j4d_routers_stage,j4b1_next,j4b2_memory,j4b2_shout,j4g_register}.rs`.

| | before | after |
| --- | --- | --- |
| source (`find src/twist src/next.rs src/rom.rs src/rom src/router.rs src/router -name '*.rs' \| xargs wc -l`) | 7781 | 7367 |
| largest file | `twist/register.rs` 1552 | `twist/val.rs` 637 |
| files over 1000 lines | 3 (`register.rs`, `sparse.rs`, `mod.rs` at 986) | 0 |
| integration tests | 1396 | 1396 |

Layout after the change:

```
twist/mod.rs          module docs, losses, TwistOutput, Phases, re-exports            90
twist/word.rs         WordFold, EqSplit, eq_int, word_mle_multi                       175
twist/dense.rs        fold_low/fold_table, chunk_len, Quadratic (address rounds)      101
twist/val.rs          LT, the Val evaluation (shared by both Twists), FinalRam       637
twist/sparse.rs       Layout, MultiFold, Source/Level, the cycle-rounds driver       458
twist/sparse/matrix.rs   CycleMajor, Segment, RowWriter (bound in place)             378
twist/sparse/kernels.rs  Rounds: Fixed<NA,NQ,NT,S> and DynRounds                     363
twist/sparse/extras.rs   dense extras (EXTRA_CHUNK, fold_extra) and BitProducts      199
twist/register.rs     plan, prove/verify, address MLEs                               459
twist/register/trace.rs  compact trace, snapshots, Walk, CellSet                     200
twist/register/rows.rs   rows from the trace (virtual rounds) and their kernels      622
twist/ram.rs, guest_ram.rs   RAM replay/address rounds; the fast RAM prover       582+138
router/tensor.rs      the three public tensors and their MLE/contraction             184
```

## 2. Jolt comparison

Jolt pin `44a878f0` (jolt-core style) and latest main `708e6a05` (`jolt-kernels`, `jolt-verifier`).

| component | Jolt counterpart | decision | reason |
| --- | --- | --- | --- |
| Cycle-major sparse read/write matrix (`twist/sparse*`) | main `jolt-kernels/src/optimized/rw_matrix.rs` (`CycleMajorMatrix`, `round0_bind`, `PairCursor`); pin `jolt-core` `ReadWriteMatrixCycleMajor` | kept (already its design) | Our module is already modelled on `rw_matrix`. Jolt entries carry one field `val` each over a prime `JoltField`; ours keep the raw `prev`/`next` u64 words and fold Val at several value points (`o ∈ {0,1}^6`, the bit-sliced word) in GF(2^128), store a runtime stride of `ra` + value slots, bind segments in place and carry a repeated halted-tail row. Not importable unmodified (field trait, entry layout). |
| Register Twist read/write checking (`twist/register*`) | main `jolt-kernels/src/optimized/registers_read_write/{rows,sparse,address_first}.rs` | kept; structure adopted | Jolt also splits "rows from the trace" from the stored sparse phase (`rows.rs`/`sparse.rs`); we now mirror that split (`register/rows.rs`, `register/trace.rs`). Kernels differ: three ports combined through 8 access-mask weights (`comb`), word folds at value points, u128 cell sets over 128 cells, ZMM lane packing on Zen 5. |
| RAM Twist (`twist/ram.rs`, `guest_ram.rs`) | main `optimized/ram_read_write.rs`, `ram_trace.rs`, `ram_val_check.rs`, `ram_output_check.rs` | kept | The protocol and dense reference are `prover::ram::twist1` (other area). Our replay is O(T) for any L ≤ 32 and the address rounds run on the nonzero support with public masks evaluated at both siblings; Jolt's address phase is dense in K or address-major. |
| Val evaluation (`twist/val.rs`) | main `optimized/registers_val_evaluation.rs` and `ram_val_check.rs` (two separate kernels) | kept (ours is the more unified design) | One prover (`val_rounds`) serves both Twists; the RAM final-output term joins through the `ValExtra` hook. LT is evaluated from split tables, never stored. |
| Output check / final RAM | main `optimized/ram_output_check.rs` | kept | Folded into the Val evaluation as `FinalRam` (J6.5), so no separate sumcheck. |
| Hamming weight, booleanity, RA virtualization | main `optimized/{booleanity,hamming_weight_claim_reduction,ram_ra_virtualization}.rs` | not applicable | Magnetar does not commit one-hot `ra` chunks: address claims are `EqAddrClaim`s discharged by product trees (stage 9). |
| Routers' public tensors (`router/tensor.rs`) | `jolt-lookup-tables` (prefix/suffix MLEs) | kept | The Routers prove bit-routing through 0/1 tensors with tiny supports, evaluated in O(support); there is no table decomposition to share. |
| Router cycle rounds (`router/kernels.rs`) | main `optimized/spartan_product.rs`, `eq_prefix.rs` (Gruen split-eq products) | kept | Already the single shared kernel of the three Routers (PR #54's row rounds included); GF(2^128) SIMD types (`V`, `Wide`, `V4`) and the fused x86 fold. |
| Next (`next.rs`) | main `optimized/spartan_shift.rs` | kept | Char-2 `succ` MLE over bit columns read from the planes; Jolt's shift sumcheck is over field-valued columns. |
| ROM decode (`rom.rs`, `rom/`) | `jolt-riscv` decode, `jolt-program` | kept | Produces Magnetar's control rows; dead parts deleted (below). |

## 3. Changes made

Every commit was gated: `cargo build --profile build-fast --locked --bins` and `cargo test --no-run` without warnings,
`cargo clippy --all-targets` clean for the touched files, `cargo check --target x86_64-apple-darwin` with
`+pclmulqdq,+avx512f,+vpclmulqdq` (the `*4`/ZMM paths), the area's unit and integration tests, and byte-identical
proofs (`RAYON_NUM_THREADS=8`, build-fast) against `BASELINE.md`:

| run | sha256 (all commits) |
| --- | --- |
| e2e whir fibonacci | `0f5fb820…ab0788` |
| e2e flock fibonacci | `b643ec9a…4cdbe4df` |
| e2e akita fibonacci | `5c1c0d2c…f422b1` |
| frontend_bench | `b8f2b7de…309f410` |
| e2e whir sha2-chain | `dc4f662b…ff24ae` |
| e2e whir muldiv | `0424171e…188241` |

1. **twist/register: drop the retired cell-count generic, split trace and rows.** The register file is only Jolt's 128
   zero-initialized cells, so `const C`, `RegFile` (with its always-zero `m0_eval`/`fold_word` and init loops), the
   `CellSet` macro over u64/u128 and the `CellCount` trait went; `CellSet` is a u128 newtype. The scalar and ZMM
   block-pair message kernels shared ~90 identical lines of per-cell accumulation; that is now `pair_cells`, which
   both call with their product function. The `#[ignore]`d stack probe (a one-off diagnostic for a fixed overflow,
   with helpers referencing a removed test) was deleted. The module is split into `register/{trace,rows}.rs`.
2. **twist: split `mod.rs` and `sparse.rs` by concern; deslop.** Pure moves into `word.rs`, `dense.rs`, `val.rs`,
   `sparse/{matrix,kernels,extras}.rs`; re-exports keep every external path (`crate::twist::WordFold`, …). `eq_int`
   now forwards to `eq::eq_at` (same formula). Removed the unused `ram::MAX_L`, comments narrating the retired RV64IMAC
   protocol and a stray `#[allow]`. Updated `specs/binary-jolt/jolt/J6-ram.md` (`prove_val_eval` is in `twist/val.rs`).
3. **router: one `Tensor` for the three Routers' MLE and contraction.** `shift_mle`/`load_mle`/`store_mle` and
   `shift_/load_/store_contract` were six copies of one loop over a 0/1 support. Each tensor is now described once
   (kinds, middle values, sources, binding index, arity) and both the verifier's R~ and the prover's contraction come
   from it. `shift_source_k` merged into `shift_source`.
4. **rom: delete the retired W-vector machinery.** `WField`, `W_FIELDS`, `W_WIDTH`, `REG_FIELD_BITS` (64 cells),
   `RomRow::{get,w_fields,w_bits,selectors,b_cases_exclusive}`, `ROM_WORDS`, `MASK`, `enc::loop_program`: no users
   (the Jolt W vector is `prover::table::wvec`).
5. **register rows: pass the accumulator to `pair_cells` explicitly** (follow-up to 1). Capturing the accumulator
   `&mut` in the closure cost ~10% in the virtual rounds (lost no-alias information); passing it as an argument
   restores the baseline.

Timing (Apple M-series, the machine at load average 30–80 from parallel agents, so 8-thread timings were unusable
(3.0–8.3 s for a 1.45 s baseline). Measured single-threaded instead, interleaving the baseline binary and ours, sha2-chain
n = 21, minimum over 6 reps each, `BINARY_JOLT_TWIST_TRACE=1`):

| | prove_ms | register virtual rounds 0..5, message s | register round-5 materialize s |
| --- | --- | --- | --- |
| baseline 2bd0ec3 | 10189 | 0.1007 0.1372 0.1186 0.1031 0.0914 0.0791 | 0.0705 |
| this branch | 10035 | 0.1002 0.1370 0.1189 0.1031 0.0920 0.0807 | 0.0707 |

RAM Twist cycle rounds (0.097 s) and the register Val evaluation (0.128 s) are unchanged too. Re-measure 8-thread
medians on a quiet machine before merging.

## 3b. Follow-up (after merging `cleanup/pr54-architecture` at d58e5de)

Area source 7368 -> 7049 lines (7781 -> 7049 since the start of this branch). Same gates; all six digests unchanged.

6. **rom: delete `Rom` (`Rom::jolt`), `JOLT_BASE`, `enc::{mword, aword}`**, unused since the execution cleanup.
7. **twist: fix the register claim shapes; one sparse address-round kernel** (proposals 1 and 2 below). The register
   stage takes Spartan's three claims and the store Router's rv2, plus the M Router's rv1/rv2/wv when the image has
   M instructions, each group at its own (value, cycle) point: (terms, values) is (2, 2) or (3, 3). Every runnable
   guest of `tests/fixtures/jolt-guests` and `frontend_bench` runs (3, 3) (`BINARY_JOLT_TWIST_TRACE`). `Plan` now
   rejects other shapes, and the stored-level fallback (`CycleMajor::build_with`, the matrix start of the cycle-round
   driver, `NoSource`), `DynRounds`, the (4,4,4)/(6,6,6) `Fixed` instances and three dead helpers went. The RAM
   address rounds became `ram::address_rounds<S>` over `AddressTerms` (slot products, linear slots, masks); the
   register address rounds run it on the 128 cells with slots [RA1, RA2, WA, Val..], one product per (term, port)
   instead of a coefficient table (equal in exact arithmetic), and `Quadratic` is deleted.
8. **router: one driver for the shift and load Routers** (proposal 3). `router/word.rs` holds scatter, small rounds,
   cycle rounds and the verifier; `shift.rs`/`load.rs` (36 lines each) give the row's (Q, m, W) split and outputs.
   `Tensor` carries its binding order (`index`, `split`) instead of an index closure.

Timing (single-threaded, interleaved, sha2-chain n = 21, minimum of 6): register address rounds 0.031 -> 0.022 s,
RAM address rounds 0.0071 -> 0.0072 s; router spans identical before and after commit 8 (shift cycle 0.1853 s both,
load cycle 0.0540/0.0543 s, scatter and small rounds equal). Total prove_ms 10006 (2bd0ec3) vs 9330 (this head; most
of the gain is from other merged branches).

Note: `e2e_bench --guest .../advice-consumer` fails verification ("guest RAM Twist Val evaluation final identity") on
the original baseline binary too (probably it needs advice input the bench does not supply); not caused here.

## 4. Proposed, not done

Items 1-3 were done in the follow-up (3b); 4 waits for AVX-512 timing; 5 is the coordinator's.

1. **Drop the register Twist's stored-level fallback.** `prove_file` keeps a second path for claim shapes without a
   `Rows` instance (level 0 materialized with `CycleMajor::build_with`, `sparse::cycle_rounds`/`Start::Matrix`,
   `NoSource`), and `sparse::kernels` keeps `DynRounds` for the same reason. If the register stage's claim shapes are
   fixed by the CPU circuit (rv1/rv2/wv at Spartan's points), enumerate them, instantiate `Rows`/`Fixed` for exactly
   those, and return an error otherwise. Steps: log the `(terms, values)` shapes over the guest corpus and the
   `j4g_register` lists; keep tests for each; delete the fallback, `NoSource`, `Start`, `DynRounds`. About -250
   lines; risk: an untested shape becomes an error, so test-only shapes must move to a `Rows` instance.
2. **One sparse address-round kernel.** The register address rounds run the dense `Quadratic` over 128-entry vectors;
   the RAM ones run `ram::address_rounds` on the support. Both send the same degree-2 messages (exact arithmetic), so
   a single sparse kernel with N value slots and a term list could serve both and delete `Quadratic`. About -80
   lines; perf-neutral (128 cells).
3. **A `Router` trait for shift/load.** `router/{shift,load}.rs` differ only in segments, tensor, scatter visitor and
   per-row values; `prove`, `verify`, `prove_cycles`, `out` and `terminal` could be one generic driver (store keeps
   its prefix). About -80 lines; no hot-path change.
4. **Term lanes as one abstraction.** `message_cycles`/`message_cycles4` and `message_impl`/`message_impl4` (and
   `products`/`products4`) differ only in whether the NT terms sit in scalars or ZMM lanes. A `Lanes<NT>` type with
   a scalar and a ZMM implementation would halve them (about -150 lines). Needs an AVX-512 host to verify perf.
5. **Cross-area helper dedupe.** Replace `twist::eq_int` (now a forwarder) with `eq::eq_at` at its five call sites in
   `prover/ram/*`, `prover/advice*`; move `subset_sums` (duplicated in `router/kernels.rs` and `dl/bitwise.rs`) to
   `eq.rs`. A handful of lines; done here only within this area to avoid conflicts.
6. The x86-fused and portable `router::kernels::cycle_rounds` share their prologue (tail values, round closure, row
   rounds); a shared helper would cut ~40 lines.

## 5. Cross-area notes

- Edited outside the area: `specs/binary-jolt/jolt/J6-ram.md` (one path). `tests/j4d_router_k1.rs` (clippy
  `is_multiple_of`) is in the area.
- No public API changed except removals: `twist::register::m0_eval` (always zero, no users), `router::tensor::{SHIFT_KINDS, shift_source_k}`,
  the `rom` items listed above, `twist::ram::MAX_L`. `twist::eq_int`, `WordFold`, `lt_eval`, `prove_val_eval`,
  `verify_val_eval`, `register::{prove_columns, prove_bits, verify, verify_bits, RegisterColumns, CELLS}` keep their
  paths.
- `docs/security/artifacts/frontend-code-sites.json` cites `router.rs`/`twist/mod.rs`/`twist/register.rs` line numbers
  that were already stale before this branch; regenerate it with the evidence, not by hand.
- `j4g_register` and `j4b2_memory` are `#[ignore]`d, so CI never runs the register Twist's honest/forgery round trips;
  consider a small un-ignored size.
- `python3 .github/scripts/doc_guardrails.py` fails under an x86_64 (Rosetta) Python on this host (`xcrun` cannot load
  for `git`); run it with an arm64 Python (`arch -arm64 /usr/bin/python3`): 0 findings.
