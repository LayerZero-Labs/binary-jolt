# Cleanup: cross-area pass

Branch `cleanup/cross-area`, from `cleanup/pr54-architecture` @ 2de5160 (all eight area branches merged). One commit
per item, in the requested order. Every code commit passed the gate: `cargo build --profile build-fast --locked
--bins` and `cargo test --profile build-fast --locked --no-run` warning-free, and the six proof digests of
`BASELINE.md` unchanged (whir `0f5fb820…`, flock `b643ec9a…`, akita `5c1c0d2c…`, frontend_bench `b8f2b7de…`,
sha2-chain `dc4f662b…`, muldiv `0424171e…`), plus the tests named per item.

LOC of `crates/binary-jolt/src` (`*.rs`): 60,633 → 60,560 (−73; most items move code rather than delete it, and `build.rs` adds 11 lines outside `src/`).

## Done

| # | commit | item | notes |
| --- | --- | --- | --- |
| 1 | b27859c | `twist::eq_int` → `eq::eq_at`; one `eq::subset_sums` | `eq_int` was a wrapper of `eq_at`; callers in `prover::ram`, `prover::advice` call `eq_at`. The identical `subset_sums` of `router::kernels` and `dl::bitwise` is one function in `eq.rs`. Tests: `prover::ram`, `prover::advice`, `router`, `dl`, `eq`, `twist` (lib). |
| 2 | 09f9a9b | one `statement` module | `statement.rs` (framing, `PcsIdentity`) + `statement_jolt.rs` → `statement.rs`; `statement_jolt::` → `statement::` everywhere. Tests: `statement` (lib), `statement_binding`. |
| 3 | beaef45 | retire the RV64IMAC transcript session; `Labeled` and the F_p codec in `protocol` | `jt::prover`/`verifier` are now the Jolt session's (formerly `jolt_prover`/`jolt_verifier`); the RV64IMAC `prover`/`verifier` are gone. **Partly kept:** WHIR's and flock's precommitment OOD points were derived from a transcript on the RV64IMAC tag. Changing it would change every precommitment (C_P, C_T) and so committed-mode and trusted-advice proofs; the tag stays as `jt::PRECOMMITMENT_SESSION` behind one helper, `jt::precommitment(domain)`. `fpcheck::Labeled` and `FpProver`/`FpVerifier` (+ `to_k`/`from_k`) moved to `protocol`. The per-role WHIR conformance known answers (a test-only transcript on the old session) were updated; the precommitment encodings in the same test are unchanged, which confirms that precommitments are unaffected. Tests: `pcs`, `fpcheck`, `bitz`, `mtable`, `pow`, `protocol`, `prover::sites` (lib); `pow_hook_fallback` (now frames its statement as `jt::prover` does), `fs_census_jolt`, `pcs_seam`, `j4*` router/memory/shout tests. |
| 4 | 54f4d23 | drop `MTable::{l, mcov}`; stale doc references; limits whitelist | No reader of either field. Repointed `Rom::m_ops` (circuit.rs), `exec::Machine::micro_step`, `crate::frontend`, `crate::shout` doc references. `tools/jolt-examples/limits.tsv`: removed the seven stale entries (NO_UNTRUSTED, TRUSTED_ADVICE_TAG, INLINE_START, SEPARATOR, STRICT_S0, wvec REG_BITS, `w_pc <= 16`); `j4h_limits` passes. |
| 5 | fabdefb | `exec.rs` dissolved | `Col` → `prover::trace::Col` (with the columns that use it); `shift_route`/`load_route`/`store_route` → `router::route`. |
| 6 | 82662e9 | product-sumcheck kernels into `sumcheck/` | `mosaic/product.rs` → `sumcheck/product.rs`. `dense_product_rounds` (Spartan inner, Next) now runs on `product_rounds_after` (the fused fold-and-message kernel with the ZMM path); its own `fold_and_msg` is deleted. sha2-chain prove_ms interleaved, 3×3 reps: 1342–1373 (new) vs 1342–1367 (old): equal. |
| 7 | 5fc36c0 | one measurement module | `timing.rs` merged into `measure.rs` (shared CPU-time and RSS readers); `crate::timing::span` → `crate::measure::span`. Output formats unchanged (257 `phase=` lines on a whir run with both env vars on). |
| 9 | 40549a4 | `cfg(zmm)` from `build.rs` | Replaces the four-feature condition (117 sites, incl. `cfg!`, `not(...)`, `all(test, ...)`, and the two-feature form inside `simd_x86.rs`, which is only compiled with pclmulqdq). Verified: `cargo check --target x86_64-apple-darwin --all-targets` with `-C target-cpu=sapphirerapids` (build script emits `zmm`) and with the target CPU and features `full-tests.yml` sets (no `zmm`), both warning-free in this crate; this caught an unused `Wide` import under `zmm` introduced by item 6, fixed in the same commit. |
| 10 | 4f34e97 | `field.rs` (WordAcc) into `simd` | `field.rs` → `simd_word.rs`, included by `simd.rs` as `simd_x86.rs` is; `crate::field::WordAcc` → `crate::simd::WordAcc` (one caller). x86 checked as in item 9. |
| 11 | f3946ca | crate layout | `docs/cleanup/orchestration-layout.sh` phase A + B (script updated for the merged tree: no `exec`, `inlines`, `statement_jolt`, `timing`, `akita_catalog`; `pcs_pins.rs` → `pcs/pins.rs` with `pcs/akita/row.rs`'s `include!` and `tools/gen_pcs_pins.py`; `pow` stays at the root beside `protocol`). Root: `field`, `pcs`, `pow`, `protocol`, `runtime`, `subprotocols`, `zkvm`. Three grouped imports fixed by hand. `tests/j4h_limits.rs` scans `src/zkvm/prover`; `limits.tsv` paths and three values (`crate::runtime::workers::…`, `crate::zkvm::prover::…`, the inline-template `include_str!` depth) follow. Doc/spec/tool paths `crates/binary-jolt/src/<module>` rewritten in 19 files (not `docs/report/`, not the historical `docs/cleanup/` reports); two stale `exec.rs`/`statement_jolt.rs` spec references repointed. `doc_guardrails`: 0 findings. |

## Skipped

- **8. Thinner stage wrappers (subprotocols return pool claims).** Not done. Each `prover/stage/*.rs` function
  carries Jolt-specific input selection and setup (which claims, from which producer, in which order; the circuit's
  segments; window/boundary data), and its pool glue is two or three lines. Making `crate::{spartan, next, tree,
  twist, router}` return the prover's `Claims` would make the generic reductions depend on the Jolt prover's pool type
  (an upward dependency, `subprotocols → zkvm::prover`) to save roughly 40 lines. Not worth the layering cost.
- **3 (partial, completed later).** The precommitment OOD transcript kept the RV64IMAC tag here, because changing it
  changes the proof bytes of committed-mode and trusted-advice proofs. The owner later approved retiring it; see
  [README.md](README.md).

## Gates on the final head

- Build (`--bins`) and `cargo test --no-run`: warning-free. `cargo clippy --all-targets`: 48 warnings, none in lines this
  branch added (checked with `git blame`; the one moved line that warned, in the timer merged into `measure.rs`, is fixed).
- x86: `cargo check --target x86_64-apple-darwin --all-targets` clean under `target-cpu=sapphirerapids` (`zmm` on) and
  the CI full-tests flags (`zmm` off); only the vendored flock-field's pre-existing unused-import warning remains.
- Digests: all six equal `BASELINE.md`.
- Tests: the whole `--lib` suite and all 28 integration tests pass, with one exception:
  `pcs::robustness::malformed_proofs_are_rejected_without_a_panic` fails when run in the same process as the
  `prover::e2e`/`program_slot` tests and passes alone (akita 871, whir 1487, flock 1375 malformed proofs, 0 findings).
  It fails the same way at 2de5160 (the coordinator's open investigation); not caused by this branch.
- Timing (sha2-chain, whir, RAYON_NUM_THREADS=8, 3 reps × 2 rounds, interleaved, quiet machine): the binaries of
  2de5160, b27859c, beaef45, 54f4d23, 82662e9 and the head, all built in this worktree, are equal within noise
  (1338–1391 ms, overlapping ranges). A 2de5160 binary built in another worktree (wt-pcs) is about 1% faster than the
  same commit built here, so that gap comes from the build, not the code; compare binaries from one target directory.
