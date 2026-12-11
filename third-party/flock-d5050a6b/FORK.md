# magnetar's fork of Flock

**Upstream:** [succinctlabs/flock](https://github.com/succinctlabs/flock) at `d5050a6baaccec3270c0609dd74c9f8d75dd5f24`
(main, 2026-11-25), Apache-2.0 OR MIT (`LICENSE-APACHE`, `LICENSE-MIT`; Copyright (c) 2026 Succinct Labs, Benedikt
Bunz, and William Wang; files derived from binius64 and bcc-research/bolt-rs keep their own headers). This directory is
built as a path dependency of `crates/magnetar` (feature `pcs-flock`) and is never fetched at build time.

**What is imported:** the crates the backend links (`flock-core`, `-field`, `-hash`, `-merkle`, `-multilinear`,
`-parallel`, `-transcript`), the CUDA kernels (`cuda-ghash/`, a starting point for GPU support), the licences, README,
the workspace manifest and `docs/128-bit-grinding-audit.md`. `flock-prover` and `flock-cuda-ffi` are not imported.
This repository's history starts from a single snapshot, so the changes are not separate commits here: every
change below is listed against the upstream commit and marked `NULLSTAR FORK` in the source (the comment edit
in `ligerito.rs` has no marker).

| change | files | why |
|---|---|---|
| **Out-of-domain draws**: every OOD point of a recursive level is drawn before any OOD answer is absorbed (prover and verifier, level 1 and later levels; the four loops) | `crates/flock-core/src/pcs/ligerito/extension.rs` | Soundness: with the points drawn one after the other, the second point and the first glue form one round and Flock's two-point bound C(L,2)(μ/2^128)^2 does not hold per round. Drawn together, it does (225–237 bits). The intro messages are the round polynomials of each new eq term alone, so moving the draws changes no message. Transcript change only. The affine-fold path (`affine.rs`), which magnetar never runs, is unchanged. |
| **Single claim**: a single claim gets no batching coefficient (γ = 1, nothing squeezed), in the mixed and the merged openings, prover and verifier (four sites) | `crates/flock-core/src/pcs.rs` | Soundness margin: with one claim, Flock squeezed γ right after r'' with nothing absorbed in between, and γ = 0 zeroes the claim, so the ring-switch round was (7 + 1)/2^128 behind its PoW. With γ = 1 the round is 7/2^128. Two or more claims are unchanged. |
| **Factored binding claims**: packed-direct claims given as `DirectEqInd::EqPoint` ride the general (mixed) combine factored, two √L eq tables with γ in the low half, each entry rebuilt as lo[u & mask]·hi[u >> n_lo]; the fused fast path is skipped when such a claim is present | `crates/flock-core/src/pcs.rs` (`compute_combined_basis_and_target`) | Memory: magnetar's two binding claims (the per-proof and the precommitment binding) cost two 2^L-word dense tables (8 GiB at 2^28 carriers). Exact field arithmetic makes the factored entries bitwise the dense ones, so b_combined and every proof byte are unchanged (magnetar's test `factored_binding_claims_prove_the_same_bytes`). Upstream accepted EqPoint only alone, with no ring-switched claim. |
| **Initialized verifier split**: the verifier's final residual check builds its split basis with `split_basis_initialized` (a plain collect) instead of `split_basis`, which calls `set_len` on an uninitialized buffer before writing it (outside `Vec::set_len`'s contract); the prover keeps `split_basis` | `crates/flock-core/src/pcs/ligerito/extension.rs` | Rust soundness on the verifier path. Same values (`magnetar_fork_tests::the_initialized_split_is_split_basis`); no proof byte changes. |
| a comment: one word dropped from the sentence on `soundcalc`'s convention ("hash-based IOPs"); no code change | `crates/flock-core/src/pcs/ligerito.rs` | wording only. |
| the workspace lists only the imported crates | `Cargo.toml` | `flock-prover` and `flock-cuda-ffi` are not imported. |
| `LigeritoLevelConfig::refresh_diagnostics` | `crates/flock-core/src/pcs/ligerito.rs` | magnetar re-derives Flock's query counts and grinding at 129 bits (derive at 129, certify at 128); this recomputes the level's declared diagnostics from Flock's own formulas, so `validate()` checks the re-derived values. No behaviour change otherwise. |
| Packed Keccak lane products for the first zerocheck round | `crates/flock-core/src/zerocheck/univariate_skip_optimized.rs` | The prover reads the two packed factors directly and derives their product. |
| Tree-only commitments and openings | `pcs/commit.rs`, `ntt/additive_ntt_f128.rs`, `pcs.rs`, `pcs/ligerito.rs`, `pcs/ligerito/extension.rs` in `crates/flock-core/src` | The prover hashes half-cosets, keeps the Merkle tree and regenerates the queried rows. It folds the basis before allocating the folded witness. |
| Streamed Keccak skip round | `crates/flock-core/src/zerocheck/univariate_skip_optimized.rs` | Workers generate and validate one permutation block at a time. |

Provenance rows: `docs/third-party-provenance.md` (Code table and Ledger).

## Base and update

- **Base:** succinctlabs/flock at `d5050a6baaccec3270c0609dd74c9f8d75dd5f24`; the directory is named after its first
  8 hex digits. The imported paths are `$P` below.
- **`fork.diff`:** the changes above, with the notice lines, as one patch against that commit, limited to the imported
  paths (`FORK.md`, `MODIFICATIONS.md` and `fork.diff` are not in it). Applied with `git apply` to the upstream paths,
  it gives this directory byte for byte. Produced in POSIX `sh`, from an empty directory, with `REPO` the repository
  root:

  ```sh
  P="Cargo.toml LICENSE-APACHE LICENSE-MIT README.md cuda-ghash docs/128-bit-grinding-audit.md crates/flock-core
    crates/flock-field crates/flock-hash crates/flock-merkle crates/flock-multilinear crates/flock-parallel
    crates/flock-transcript"
  git clone -q https://github.com/succinctlabs/flock && cd flock
  git checkout -q d5050a6baaccec3270c0609dd74c9f8d75dd5f24
  rm -r $P && cp -R "$REPO"/third-party/flock-d5050a6b/. . && rm FORK.md MODIFICATIONS.md fork.diff
  git add -A -- $P
  git diff --cached --full-index --no-renames --no-color --no-ext-diff --diff-algorithm=myers -- $P \
    > "$REPO"/third-party/flock-d5050a6b/fork.diff
  ```

- **Update to a new upstream commit C:** clone flock at C and, in the clone, `git apply --3way` this `fork.diff` (the
  clone holds the base's blobs, so a hunk that no longer applies becomes a conflict); resolve, and check each change
  against the new code. Copy the imported paths, `FORK.md` and `MODIFICATIONS.md` to `third-party/flock-<first 8 hex
  digits of C>` and `git rm -r` this directory. Replace every `third-party/flock-d5050a6b` reference (`git grep`,
  including the notice lines and the path dependencies in `crates/magnetar/Cargo.toml`) and the base commit in these
  notes, then regenerate `fork.diff` with the commands above at C. Last, update `FORK` in
  `crates/magnetar/src/pcs/flock/mod.rs`: it names the upstream commit and the fork's changes and is bound into the
  backend's protocol identity, so a new base is a new identity. The directory name is not hashed.
