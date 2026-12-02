# Cleanup report: sumcheck core

Area: the shared sumcheck machinery of `crates/binary-jolt` and its main users that live next to it: `sumcheck.rs` and
`sumcheck/`, `eq.rs`, `simd.rs`, `simd_x86.rs`, `tree.rs` (now `tree.rs` and `tree/`), `spartan.rs` and `spartan/`,
`dl.rs` and `dl/` (definition layers). Branch `cleanup/sumcheck-core`, based on `cleanup/pr54-architecture` (2bd0ec3).

## 1. Scope

| | before (2bd0ec3) | after round 1 (be074ae) | after round 2 |
| --- | ---: | ---: | ---: |
| `sumcheck.rs`, `sumcheck/*` | 1643 | 1367 | 1439 |
| `eq.rs` | 402 | 386 | 285 |
| `simd.rs`, `simd_x86.rs` | 1258 | 1221 | 1221 |
| `tree.rs` (+ `tree/*` after) | 1922 | 1833 | 1896 |
| `spartan.rs`, `spartan/*` | 1904 | 1786 | 1788 |
| `dl.rs`, `dl/*` | 1927 | 1875 | 1875 |
| **total** | **9056** | **8468** | **8504 (-552, -6.1%)** |

Round 2 (proposals 3 to 5) moved code between files (`eq.rs` to `sumcheck/tail.rs`) and traded line count for
structure in `tree/prove.rs` (phase methods with their own signatures and docs, +59 lines); the producer unification
removed 17 net lines.

Counted with `wc -l` over the files above. Largest file before: `tree.rs` (1922 lines); after: `dl.rs` (854); `sumcheck/batch.rs` is 712, `tree/prove.rs` 429.
No integration test in `crates/binary-jolt/tests/` is specific to this area; the area is exercised end to end by every
proof (the digest gates below) and by `tests/j4b2_memory.rs`, `tests/j4b2_shout.rs`, `tests/j4g_register.rs` and
`tests/router_row_rounds.rs`.

## 2. Jolt comparison

Jolt references: execution pin `44a878f0` (`third-party/jolt`) and `main` at `708e6a05`.

| Component | Jolt counterpart | Decision | Reason |
| --- | --- | --- | --- |
| Batched sumcheck driver (`ProductBatch`, `ProductInst`) | `jolt-sumcheck` (`ProveRounds`, `prove_batch`, `BatchPrelude`, `SumcheckVerifier`) on `main`; `jolt-core` `BatchedSumcheck` / `SumcheckInstanceProver` at the pin | **adopted the shape, kept the code** | Jolt's driver owns the transcript protocol: it absorbs the input claims, draws the batching coefficients, scales members of different lengths (`BatchPrelude::member_output_scale`) and appends round polynomials in its own encoding. Our proofs draw coefficients and send coefficient vectors through `ProverTr` with per-round grinding (`prove_round(.., grind)`), so importing it changes every proof byte. Its member trait hands the driver one round polynomial per member per round, which is the shape we now use: `ProductInst` is a member (eq point, coefficient, running claim, eq prefix), `sumcheck::gruen_round` is the one batched round (combine, send, bind every member), and `GruenClaim` the single-member round. The verifier side was already shared: `protocol::verify_rounds` checks every one of these round structures. |
| Gruen eq-factored rounds | `jolt-poly` `split_eq::GruenSplitEqPolynomial` (`gruen_poly_deg_3`, `bind`) | **kept** | Same algorithm (s(X) = pi eq(tau_k, X) q(X), q from (q(0), q_inf)). Ours binds the low variable first and is little-endian (`eq.rs`: `r[0]` is the lowest index bit); Jolt's split-eq defaults to big-endian binding with `E_out`/`E_in` built in that order. Switching would reorder challenges and change the proof. Our split tables are plain `Vec<F128>` halves consumed by SIMD kernels (`sumcheck/passes.rs`), so a wrapper type would add a layer without removing code. |
| `eq.rs` eq tables | `jolt-poly` `EqPolynomial::evals`, `split_eq::TensorEqTable` (local fork at `crates/jolt-poly`, already binary-capable) | **kept** | `eq_table` is 13 lines; `eq_table_par` writes the lo x hi product straight into pooled, non-temporal storage with four products per ZMM multiply, which Jolt's generic `Field` code does not do. `jolt-poly` is not a dependency of `binary-jolt` (only Akita's), and the endianness argument above applies. |
| `simd.rs`, `simd_x86.rs` (NEON / PCLMULQDQ / VPCLMULQDQ GF(2^128) kernels) | `jolt-algebra` binary field (`binary/kernels.rs`, `F128Accumulator`) | **kept** | jolt-algebra's kernels take and return `u128` in integer registers, one product at a time; ours keep operands in vector registers, cache the multiplier's lane swap per pass (`Mul`), accumulate 255-bit products unreduced across a whole pass (`Wide`, `Wide4`) and run four lanes per ZMM product. These are the hot loops of every pass (see the `simd.rs` module doc). The portable fallback already uses `K` arithmetic. |
| Product trees (`tree`) | none (Jolt's RA virtualization is `jolt-kernels` `ram_ra_virtualization` / `instruction_ra_virtualization`: one-hot chunks, prime field) | **kept, restructured** | Magnetar's address check is a GKR-style product tree over bit-decomposed addresses (README 5.0) with address histograms and byte-slot lookups; nothing in Jolt has this shape. |
| Spartan (`spartan`) | `jolt-spartan-prover` / `jolt-spartan-verifier`, `jolt-r1cs`, `jolt-kernels::optimized::spartan_outer` | **kept** | Jolt proves uniform prime-field R1CS with univariate skip and an integer-domain first round. Magnetar's relation is split into F2 rows (small-value grid sums over bit planes, `spartan/kernels.rs`) and F2^128 rows (`spartan/f128_rows.rs`), with its own outer/row/inner schedule (README 5.1). Only the eq-factored round helper is shared now. |
| Definition layers (`dl`) | none | **kept** | Magnetar-specific (virtual-defined columns as broadcast/bitwise layers over bit planes). |
| Dense product sumcheck (`dense_product_rounds`, `fold_in_place`) | `jolt-poly` `DensePolynomial::bind`, `jolt-sumcheck` single-instance prover | **kept** | Already the canonical local helper; it now also serves Spartan's inner phase. |

Nothing was imported: every candidate either changes the transcript or replaces a specialized kernel with a slower
generic one.

## 3. Changes made

Gates for every commit: `cargo build --profile build-fast --locked --bins` (no warnings), proof digests equal to
`BASELINE.md` on all six runs (whir, flock, akita, frontend, sha2-chain guest, muldiv guest):

| run | sha256 (all commits) |
| --- | --- |
| e2e whir | `0f5fb820dca906660eff07960645c72a384d533c706f4f94ffd9acdaf1ab0788` |
| e2e flock | `b643ec9a47a74db293cd2096e1dfac2bc03a84bdb44f78ec012468262cdbe4df` |
| e2e akita | `5c1c0d2c5379d4d3a3da778efee0ee26d06633e39c9259ece2535a0b5cf422b1` |
| frontend | `b8f2b7defa7648559eddb34e8c448f0fb33bd2be406f423601c778d67309f410` |
| sha2-chain (whir) | `dc4f662bb609adee908b70c47019b30aa8c05ac9ebe1aac18b58a6ccf1ff24ae` |
| muldiv (whir) | `0424171e86ba20b5202449c4eb1284327d36b86352b0cc6c4a0fafc134188241` |

### 3.1 Dead code, profiling counters, producer wrappers

Found by making the area's modules private in `lib.rs` and reading the dead-code warnings (then checking bins and
tests by `rg`).

- Deleted, no caller anywhere: `sumcheck::EqProduct` and its two message helpers (~110 lines),
  `ProductBatch::produce_with_bound{,_live}`, `eq_pass_waves`, unused `sumcheck` re-exports (`eq_pass`, `BLOCK`,
  `eq_pass_waves*`), `eq::{acc_zero, par_zeros}`, `Hole::is_empty`, `MultiByteTables::cols`,
  `spartan::{F128_ROW_VARS, Z_VARS}`, `spartan::kernels::{CycleWeights, F2Tables::{new, is_empty, message}}`,
  `tree::{ra_value, prove_weighted_points, ExtraRoot}` with the extra-root-point branches inside the tree prover, and the
  never-read fields `dl::layer::{Block::base, Bitwise::{seg, base}}`.
- `simd::fold_pairs` (two cfg variants) existed only for its own unit test; the test now checks `fold_pairs_raw`, the
  kernel production uses.
- The `BINARY_JOLT_BATCH_PROF` and `BINARY_JOLT_GRID_PROF` counters (RDTSC/Instant reads threaded through the fill,
  fold and weigh closures of every pass, with a hard-coded 4.3 GHz) were an undocumented second profiling mechanism;
  `timing::span` is the crate's one. Removed.
- `ProductBatch` constructors: `produce`/`produce_live` became `produce(.., tail)`;
  `produce_bound`/`produce_bound_live`/`produce_bound_deep_live` became `produce_bound(.., tail, depth)`;
  `produce_with_bound_deep_live` became `produce_with_bound`. Five copies of the struct literal became one private
  `ProductBatch::new`; the `set_len` wrapper of `pool::fit` is gone.

### 3.2 `tree`: decomposition and shared rounds

`tree.rs` (1922 lines) split by role, each file one concern:

| file | contents |
| --- | --- |
| `tree.rs` | public claims (`RootWeight`, `WeightedAddrClaim`), prove/verify entry points, lockstep rules (`check_lockstep`, `finished`), `tail_eq_pass` |
| `tree/addr.rs` | per-cycle addresses, `Pairs` (small alphabets) |
| `tree/hist.rs` | eq-weighted address histograms, `AddrGroups`, radix sort |
| `tree/values.rs` | gate tables, `ByteSlots`, `ChildValues` |
| `tree/prove.rs` | the lockstep prover and leaf openings |
| `tree/root.rs` | the weighted root layer (R6) |
| `tree/verify.rs` | the lockstep verifier |
| `tree/merge.rs` | the claim merge before the trees |

Behavior-preserving simplifications made during the split:

- `gate_tables` is `gate_tables_at` per gate (its `scale` argument was always `None`); the merge's `RaTables` are
  `gate_tables_at` chunks (field products are exact, so the tables are identical).
- `finished(dds, s)` is the single rule for which trees open their leaves at step s; prover and verifier both use it
  (they had copied the `take_while` arithmetic, including the special final step).
- `tail_eq_pass` replaces three copies of "tail values, then `eq_pass_tail` with an optional `PassTail`".
- `TreeOut` (alias of `Vec<Claim>`) removed.

New shared round helpers in `sumcheck` (the Jolt-style member/driver split, see section 2):

- `gruen_round(tr, insts, k, q, grind)`: from each member's (q(0)[, q_inf]) send sum_i coef_i s_i and bind every
  member's variable k. Replaces four hand-written copies in the tree prover (i rounds, first two u rounds, merge) and
  `ProductBatch::{round_polys, combine, bind}`. The tree's i and u rounds now run on one member list over (i, u), so
  `TreeLayer` lost its running `pi`.
- `GruenClaim::round`: the single-member round. Replaces copies in Spartan's F128-row, cycle and F2-row phases and in
  `dl/bitwise.rs`.
- Spartan's inner phase is `dense_product_rounds` (its hand-written loop sent the same (c0, c1, c2): c1 = claim + c2).

### 3.3 Performance

No kernel was changed; the round helpers replace scalar bookkeeping executed once per round. The machine was shared
with other agents' builds (load average 25 to 60 on 16 cores), so wall-clock `prove_ms` varied 1.5 to 9.5 s for the
same binary and is not comparable with `BASELINE.md`. The comparison therefore uses the CPU time of the phases this
area owns (`BINARY_JOLT_TIMING=1`, sum of `cpu=` over the `spartan.*`, `dl.*`, `tree.*` and `treegroup.*` spans),
sha2-chain guest, whir, `RAYON_NUM_THREADS=8`, baseline binary built from 2bd0ec3 and this branch run interleaved,
four pairs:

| phase CPU seconds | baseline (4 runs) | this branch (4 runs) |
| --- | --- | --- |
| spartan | 1.012 / 0.986 / 1.039 / 1.007 | 1.015 / 1.085 / 0.988 / 1.009 |
| dl | 4.077 / 3.729 / 3.751 / 4.079 | 4.072 / 3.999 / 3.539 / 3.677 |
| tree | 1.907 / 1.778 / 1.742 / 1.860 | 1.864 / 1.845 / 1.674 / 1.718 |

Equal within noise. One change that would have cost a multiplication per address lookup in the merge (`RaTables::at`
folding from `one()`) was reverted before measuring. A quiet-machine wall-clock re-run is still worth doing at merge
time.

### 3.4 Round 2: proposals 3 to 5 (requested after the first merge)

- **`eq` holds eq tables only** (0db726b). `Hole`, `hole_blocks`, `hole_mass`, `run_start`, `outside` moved to
  `sumcheck/tail.rs` (`crate::sumcheck::tail::*`); `drop_in_background` moved to `pool.rs`; `eq::reuse` (a wrapper
  of `pool::fit`) is gone. Call sites in `mosaic`, `twist`, `router`, `prover`, `bitz` are path-only edits.
- **One first-round pass for every `ProductBatch` producer** (95ce6bb). `ProductBatch::first_pass(m, comps, store,
  tail, tail_vals, fill)` is the single pass (stored and streamed past the caches, stored in place, or scratch rows);
  `produce`, `produce_bound`, `produce_with`, `produce_with_bound` give it their fill (rows plus `pair_values`, or the
  caller's components) and differ only in what they do after it. The fill closures are the same; `eq_pass` (no tail)
  lost its last caller; `pair_msgs` replaces four copies of the (q(0), q_inf) chunking.
- **`tree::prove_with_leaves` as phases**. Setup is `tree_layers` and `address_groups`; R6 is
  `weighted_root_layer`; a layer is `Layer::prove` with `hists`, `i_round`, `u_round0_pairs` / `u_round0_streamed`,
  `pair_tables`, `small_tables` (small alphabets, n >= 3) and `wide_tables`. The loop body is now the lockstep
  schedule, the layer sumcheck and the sigma step. Fill closures and round order are unchanged.

Gates: digests equal on all six runs after round 2; `cargo test --no-run` without warnings; area tests pass; x86-64
AVX-512 check clean; clippy has no new findings. sha2-chain wall clock in the quietest interleaved window: baseline
1471 / 1491 / 1551 ms, this branch 1442 / 1455 / 1468 ms.

## 4. Proposed, not done

1. **One cfg alias for the ZMM paths (crate-wide).** `all(target_arch = "x86_64", target_feature = "pclmulqdq",
   target_feature = "avx512f", target_feature = "vpclmulqdq")` is written out 117 times (14 in `simd.rs`, 11 in the
   tree, 10 in `spartan/kernels.rs`, 16 in `bitz/kernels.rs`, ...). Add `build.rs` emitting `cargo:rustc-cfg=zmm` (and
   `cargo::rustc-check-cfg=cfg(zmm)`) under the same condition read from `CARGO_CFG_TARGET_FEATURE`, then replace the
   attribute everywhere. Zero runtime effect; touches every area, so it should be one mechanical commit after the
   merge. About -100 long lines.
2. **Pair kernels: one `cfg` dispatch per kernel.** Several kernels exist as a portable and a ZMM twin with the same
   doc and signature (`spartan::kernels::F2Tables::pair`, `tree::hist::AddrHist::{sum2, isum}`,
   `tree::values::i_round_value`, `sumcheck/rows.rs` fold variants, `eq::eq_table_par`). Keep the ZMM body behind
   `if cfg!(zmm)`-style inner blocks with a shared scalar tail, as `tree::root::cubic_sum` already does. Moderate risk
   (hot loops); each change needs an x86-64 AVX-512 timing run, which this Apple Silicon host cannot do.
3. **Spartan verifier/prover phase table.** `spartan::prove_live` and `spartan::verify` both spell out the phase order
   (tau, F128 rows, lambda, cycle, F2 rows, rho, inner, blocks) and grinding sites. A small `const PHASES` description
   (variables, degree, grind) consumed by both would make the transcript order single-sourced, as Jolt's
   `SumcheckStatement` / `BatchPrelude` do. Byte-identical by construction; ~40 lines.

## 5. Cross-area notes

- `bitz/forest.rs` (one line): `ProductBatch::produce(.., fill)` now takes the tail range; it passes `0..0`.
- Round 2 path-only edits in other areas: `crate::eq::{Hole, hole_blocks, hole_mass, run_start, outside}` became
  `crate::sumcheck::tail::*` in `mosaic.rs`, `twist/{mod,ram,register,sparse}.rs`, `router/{kernels,store}.rs`,
  `prover/shout_sparse.rs`, `prover/stage/shout.rs`; `crate::eq::reuse` became `crate::pool::fit` in `mosaic.rs`;
  `crate::eq::drop_in_background` became `crate::pool::drop_in_background` in `bitz/forest.rs` and `pool.rs`.
- `sumcheck::gruen_round` and `sumcheck::GruenClaim` are available to other areas: the same hand-written round
  (`gruen_coeffs` + `prove_round` + `poly_eval` + `eq1`) appears in `router/kernels.rs` (2x), `bitz/forest.rs` (2x),
  `dl/grid.rs`, `router.rs`, `mtable/router/*` and `twist/*`.
- `BINARY_JOLT_TWIST_TRACE` still prints batch shapes from `sumcheck/batch.rs` and `dl.rs`; it is shared with `twist`,
  so it was left.

## 6. Evidence

- Digests: section 3 (each commit, all six runs).
- `cargo build --profile build-fast --locked --bins` and `cargo test --profile build-fast --locked --no-run`: no
  warnings.
- `cargo check --target x86_64-apple-darwin --lib --tests --bins` with `target-cpu=sapphirerapids` (AVX-512 +
  VPCLMULQDQ paths) and with the AVX2 level CI uses for full tests: clean. The first run caught `Hole::is_empty`, used only on the
  AVX-512 router path; it was restored.
- `cargo clippy --locked --all-targets`: no new findings in touched files (remaining ones predate the branch:
  `type_complexity` in `dl.rs`, `redundant_locals` for the `let tab = tab;` closure captures in `sumcheck/batch.rs`,
  `too_many_arguments` on `passes::run_pass`).
- Tests: `--lib` filters for the area (`sumcheck::passes`, `dl`), and `tests/j4b2_memory.rs`, `tests/j4b2_shout.rs`,
  `tests/j4g_register.rs`, `tests/router_row_rounds.rs`: pass.
- `python3 .github/scripts/doc_guardrails.py`: 0 findings.
