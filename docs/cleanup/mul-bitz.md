# Cleanup report: mul-bitz (M product: fpcheck, BitZ, M table, Router, PoW search)

Branch `cleanup/mul-bitz`, worktree `/Users/omid.bodaghi/Desktop/magnetar/wt-mul-bitz`, base `2bd0ec3`
(`cleanup/pr54-architecture`).

## 1. Scope

Files (under `crates/binary-jolt/`): `src/bitz/`, `src/fpcheck/`, `src/mtable.rs`, `src/mtable/` (product, row merge,
router, `router/cycle_sumcheck.rs`, `router/fold_x86.rs`), `src/bin/bitz_bench.rs`, `src/bin/fpcheck_bench.rs`, and
`src/pow.rs` + `src/pow/keccak.rs` (moved out of `src/bitz/`).

| | files | lines |
| --- | ---: | ---: |
| before (`find src/bitz src/fpcheck src/mtable src/mtable.rs src/bin/{bitz,fpcheck}_bench.rs -name '*.rs'`) | 34 | 11 278 |
| after the first round (same set plus `src/pow.rs`, `src/pow/`) | 29 | 8 453 |
| after the second round (proposals 1–3 done) | 29 | 8 352 |

−2 926 lines (−26 %). Largest single deletions: fpcheck design B (788), fpcheck's eight-lane arithmetic and AVX-512
IFMA lanes (529), the generic prover's lane/guard machinery (~270), BitZ Method 2 and the batched reduction (~450),
the two Fiat–Shamir ledger modules (202), legacy benchmark modes (~330).

## 2. Jolt comparison

| component | Jolt counterpart | decision | reason |
| --- | --- | --- | --- |
| fpcheck F_p arithmetic (`fpcheck/field.rs`) | `jolt-algebra` `Prime128OffsetA7F7` (Solinas fp128, BMI2/ADX and AArch64 asm) | **imported** (already) | `Fp` *is* jolt-algebra's type; `field.rs` only adds the unreduced `Acc` (on jolt-algebra's `mul_wide`/`reduce_product`), eq tables and the F_p⇄K transcript codec. Dead helpers (`fp_i`, `mul_pow2`, `mle`, `Acc::add`) removed. |
| BitZ claim in F_p (`bitz/words.rs::bit_claim`) | `jolt-algebra` Fp128 | **adopted** | Used to recompute the eq tables and the 2^t claim rows with the crate's own u128 Montgomery (`arith::Mont`, `eq_table_p`); now uses jolt-algebra's `Fp` directly (same canonical residues, so same bytes). `FP128` duplicate of `fpcheck::P` removed. |
| `bitz/arith.rs` (u128 Montgomery, naturals) | none usable | kept | It works modulo the *sampled* projection prime q′ (a runtime modulus up to 2^128); jolt-algebra's fields have compile-time moduli. `Nat` carries µ′ (up to 384 bits). |
| fpcheck zerocheck prover/verifier | `jolt-sumcheck` (zerocheck / Gruen split-eq patterns) | kept (pattern already the same) | Same Gruen/Dao–Thaler split-eq structure as Jolt's; ours specialises the first rounds to integer rows (masked add / 64×128 products, no table) and keeps the F_p⇄K codec of the K transcript. Jolt's sumcheck crates are generic over a Jolt `Field` and a Jolt transcript, not over our `ProverTr`; importing would mean an adapter for 1 caller with no speedup. |
| BitZ GKR / forest / passes | `jolt-sumcheck` GKR | kept | Binary-field (GF(2^128)) low-entropy grand-product prover with lookup passes over bit-packed words; Jolt has no GF(2^128) or bit-sliced counterpart. |
| PoW search (`bitz/grind.rs` → `pow.rs`) | `jolt-transcript` `pow.rs` (pin and main) | kept, moved | Jolt (pin and main 708e6a05) scans nonces sequentially on one thread; ours is a parallel 8-way AVX-512 / 2-way NEON Keccak search returning the same least nonce, installed through the forked `jolt-transcript`'s `set_pow_search` hook. It serves every Keccak transcript (Akita's opening, all sites), so it moved from `bitz` to `crate::pow`. |
| Keccak-f[1600] (`bitz/keccak.rs` → `pow/keccak.rs`) | `sha3`/`keccak` crates (via jolt-transcript/spongefish), `inlines/keccak.rs` | kept | Not a duplicate of the sponge: it is the multi-state permutation (8 states per AVX-512 call, 2 per NEON call) the search needs; the `keccak` crate offers only a scalar `f1600` (multi-way only on nightly `simd`). The scalar path is the same generic round function, so dropping it for the crate saves nothing. (`src/inlines/keccak.rs` has a second scalar Keccak-f; see §5.) |
| MUL/DIV handling (`mtable.rs`, `product.rs`) | `jolt-riscv` virtual sequences, `jolt-lookup-tables` | kept | Magnetar proves RV64M with an M table (committed Q/R/carry chains, fpcheck + BitZ product) instead of Jolt's virtual-instruction expansion; different protocol, nothing to import. |
| Router cycle sumcheck (`router/cycle_sumcheck.rs`, `fold_x86.rs`) | none | kept | GF(2^128) streaming kernels over bit planes, AVX-512 VPCLMULQDQ; no Jolt analogue. |

## 3. Changes made

All digests below were reproduced after each commit (`RAYON_NUM_THREADS=8`, build-fast): whir `0f5fb820…`, flock
`b643ec9a…`, akita `5c1c0d2c…`, frontend `b8f2b7de…`, sha2-chain `dc4f662b…`, muldiv `0424171e…` — all equal to
BASELINE.md. Benchmarks of the area: `fpcheck_bench a 20` digest `e1d4b3bfb161e480` and `bitz_bench 24 14` digest
`323032e4…` unchanged.

1. **`fpcheck: keep only design A`** (7027d2a). Deleted design B (`design_b.rs`, the full RV64M constraint system of the
   study, never wired into the prover), `lanes.rs` and `x86.rs` (the eight-lane `Arith`/`Lanes8` abstraction and the
   AVX-512 IFMA `F8`: selected only for degree ≥ 3, so never for design A's degree 2), the guard-mask machinery
   (`guarded`, `reads`, masks, `Need`), the `PairSink` trait with its `LaneSink`, `Config`/`prove_with` (now the
   `SMALL_ROUNDS` constant), `clear_tables`, and `fpcheck/ledger.rs` (no Rust consumer). `System::eval` takes F_p
   values. `fpcheck_bench` keeps `a` and `micro`. Prover time `fpcheck_bench a 20` median: base 23.6/35.9 ms, new
   13.3/24.3 ms (interleaved, loaded machine): no regression.
2. **`bitz: Round 1 only`** (27654af). `Profile::check` admits only Round 1, so `Method::Method2` (CRT fold messages,
   ν packing, the second grand-product batch, the batch coordinate in the reduction) could never reach a proof:
   removed with `Method`, `Params::{method, q}` (and the per-call 80-round Miller–Rabin of q). Removed the unused
   `prove_batched`/`verify_batched`/`prove_split` path (`TensorClaim`, `batch_prove`, `row_mle`, `G_LAMBDA`,
   `G_BETA_BATCHED`, the last-β plumbing in the forest and the GKR verifier), the `RowImages` trait (one concrete
   `LazyImages`), unused test forgeries (`MU`, `IMAGES`, `NO_FOLD_RANGE`; `FOLDS` kept for its ignored t5 test), and
   `bitz/ledger.rs`. `words::bit_claim` takes fpcheck's claim and computes on jolt-algebra `Fp` (§2).
   `mtable::product`: one prove/verify per table taking `bitz::Params` (`mul_prove`, `mul_prove_words`,
   `mul_verify`; the profile wrappers and `single_bitz_params` folded into `table_bitz_params`); `pair_words`
   private. `bitz_bench` loses `m2` and the old-vs-new `rowside` mode. Spec and ledger script references updated.
3. **`pow: move the parallel proof-of-work search out of bitz`** (416c9d8). `bitz::grind` → `crate::pow`,
   `bitz::keccak` → `crate::pow::keccak`; no code change.
4. **`bitz, mtable: delete dead helpers`** (21b2ef3) and **`clippy fixes in touched files`** (dc99c8e). Found with the `pub` → `pub(crate)` sweep: `Mont::modulus`,
   `BitMatrix::{zeros, from_columns, from_fn, set, flip}`, `bits::lane`, `Comb::pow`, `forest::Prover::with_lookups`,
   `prime::{is_probable_prime, fold_bound_holds}`, `MTable::planes_compact`, `router::stored_cpu_blocks`. Review-ID
   and plan-task references removed from comments; stale `docs/m-extension-bitz-study.md` links replaced. x86-64
   (`-C target-cpu=sapphirerapids`, so the AVX-512/VPCLMULQDQ/IFMA cfgs compile) `cargo check --all-targets` clean.

**Tests.** `cargo test --no-run` clean; lib tests matching bitz/fpcheck/mtable/pow/`prover::sites` (5 run, 2 ignored:
the 2^31-bit t5 and a speed probe), `tests/pow_hook_fallback`, `tests/fs_census_jolt` (11), `tests/statement_binding`
pass. `cargo clippy --all-targets`: no warnings in the touched files. `doc_guardrails.py`: 0 findings.

**Timing.** The machine ran at load 65–146 on 16 cores during this work (other agents building), so wall-clock
comparisons were noise: interleaved base/new medians of `e2e_bench --reps 5` swung ±50 % in both directions
(fibonacci whir 1141/787 then 880/1430 ms; muldiv 1165/1484 then 2234/1759 ms), and `fpcheck_bench a 22`
(280/320, 333/313, 231/200 ms) and `bitz_bench 24 14` (1402/944, 1145/816, 933/1058 ms) likewise. No hot loop's
arithmetic changed: the fpcheck prover lost a per-pair mask test and the lane-mode dispatch, BitZ lost an
always-false batch branch; the only new arithmetic is `bit_claim` on jolt-algebra's Solinas `Fp` instead of the
generic Montgomery u128 (2^t ≈ 131k products per proof, both sides). A quiet-machine `--reps 5` rerun of
muldiv and sha2-chain is still advisable before merging.

**Second round** (requested by the coordinator: proposals 1–3 of the first report).

5. **`fpcheck: concrete design A instead of the System trait`** (b0d7b81). The trait had one implementation:
   `Column`/`Term`/`Input`, the per-input kind classification and `DesignA` become `design_a::{INPUTS, CONSTRAINTS,
   DEGREE, KINDS, load, eval, bit_weights}`; `prove(tr, &Words)`, `verify(tr, ℓ)`, `combine_{prove,verify}(tr,
   &claims)`; `BitClaim.weights: [[Fp; 64]; 4]`. Same field values (the combined weights are field sums, order-free).
   `fpcheck_bench a 20` `e1d4b3bfb161e480` and muldiv `0424171e…` unchanged.
   *Hot-loop note for timing:* the prover's m = 6 and d = 2 are now compile-time constants (previously struct fields),
   so the per-pair loops in `Sink::push`, `accumulate` and the table round have constant bounds; the loop bodies are
   unchanged. Time `fpcheck_bench a 22` and `mul.fpcheck` in muldiv.
6. **`router: split the sorted t phase into named phases`** (7d79200). `t_phase_sorted` (≈270 lines) is now a
   `TPhase` context built once (pairs, occupied blocks and slots, the row-free tail and its U) with
   `first_message` (U generation, round 0), `fold_first` (round 1), `fold_in_place` (rounds 2 ..= 5) and `compact`
   (round 6 into the compact tables); `fold_block` is a free `#[inline]` fn (was a closure), and the transcript
   rounds share `round()`. Loop bodies moved verbatim. All six baseline digests unchanged.
   *Hot-loop note:* `fold_block` and `rows(w)` were closures and are now a free fn and a method (both inlinable);
   time the `m.router.u` / `m.router.t1` spans on sha2-chain and muldiv.
7. **`bitz: one batch in the GKR prover`** (f389361). The forest and its passes lose the σ batch dimension:
   `images: &[K]`, no `nsig`/`cvars`/`split_col`/`eq_sig`, `Units::tables` without `sig`, `Chunks`/`Products`
   without `ns`, `passes::{message, store, store_message}` without `cvars`, `Layout` without the batch half. With
   one batch every removed index was `x·1 + 0`, so the table layouts are identical. `bitz_bench 24 14` `323032e4…`
   and `26 17` (lookup and store-message paths) `06d86bc6…` equal to the base build; all six baseline digests
   unchanged.
   Round-2 gates: all six digests OK, x86-64 (sapphirerapids) check clean, the same lib and integration tests pass,
   clippy clean on touched files.
   *Hot-loop note:* in `cross_sums` the term `eq_sig[σ]·val` (eq_sig = [1]) is now `val`: one GF(2^128)
   multiplication by one fewer per (α, β) corner pair and bucket; the σ loops of `fill_low_tables`, `cross_sums`,
   `t3_tables`/`t3_halves` and `t3_row` have one iteration less of index arithmetic. Time `gkr_ms` of
   `bitz_bench 26 17` (and the `l3..l0` parts).

## 4. Proposed, not done

Proposals 1–3 of the first report (single-batch forest, `t_phase_sorted` split, concrete design A) are done (§3,
items 5–7).

1. **Use Jolt main's PoW oracle instead of probing spongefish's layout.** `pow::sponge_state` locates spongefish's
   private state bytes by probing; Jolt main's `ProverTranscript::verifier_message_oracle` exposes an owned sponge
   oracle (spongefish#306). When binary-jolt moves its `jolt-transcript` fork to that API, the probe (~80 lines) and
   its fallback can go; it needs a jolt-transcript rev change (cross-area, transcript owner).
2. **Move `fpcheck::Labeled` and the F_p codec next to `protocol`.** `Labeled` is the domain-separator trait of every
   prover/verifier (`ProverJ: ParGrind + Labeled`), not an fpcheck concept; `protocol.rs` is the natural home (with
   `pow::ParGrind`). Cross-area (protocol owner); mechanical.
3. **`MTable::{l, mcov}` are never read** in the library (only built by `prover/assemble.rs`, `prover/trace.rs`);
   dropping them is a cross-area edit in the prover.

## 5. Cross-area notes

- APIs changed (call sites updated mechanically): `bitz::{Method, Params::q, Params::method, Profile::method,
  arith::FP128, prove_batched, verify_batched, TensorClaim, words::{eq_table_p, word_claim}}` removed;
  `bitz::Params::new(t, s)`; `bitz::Q`; `product::{mul_prove, mul_verify}` take `&bitz::Params` (were `_with`);
  `bitz::grind` → `crate::pow`, `bitz::keccak` → `crate::pow::keccak`; `fpcheck::{System, Column, Term, Input,
  design_a::DesignA}` removed, `fpcheck::{prove, verify, combine_prove, combine_verify}` without the system argument;
  `bitz::forest::Prover::new` takes `&[K]`. Touched outside the area:
  `src/lib.rs` (`pub mod pow`), `src/protocol.rs` (`crate::pow::install()`), `src/prover/mod.rs` (`ParGrind`
  import), `src/prover/stage/multiplication.rs` (renamed calls), `src/prover/sites.rs` (`fpcheck::verify` call), `tests/pow_hook_fallback.rs` (import),
  `specs/binary-jolt/bitz.md`, `docs/security/artifacts/ledger_bitz.py` (comment paths).
- `Profile::encode` still writes the method byte 1, and both stage labels still push byte 1: parameter-set identity
  and transcripts are unchanged.
- `src/inlines/keccak.rs` has its own scalar `keccak_f1600`; `pow::keccak::f1600` is another. The inlines owner could
  call `crate::pow::keccak::f1600` (same permutation, tested against SHA3-256) and drop theirs.
- `src/bin/{bitz,fpcheck}_bench.rs` duplicate `peak_rss_bytes`, `median/stats` and a splitmix helper with the other
  benches; a shared `bench_util` module (bins owner) would remove ~40 lines.
