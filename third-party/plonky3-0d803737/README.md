# Plonky3 @ 0d803737, vendored for the binary-WHIR backend

- **Source:** [Plonky3/Plonky3](https://github.com/Plonky3/Plonky3) @ `0d803737b681774186cd283b1fd2d8e493655c82`
  (2026-10-26), MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`, Copyright (c) 2022 The Plonky3 Authors).
- **What:** the 24 crates in the dependency closure of the crates `magnetar`'s feature `pcs-whir` uses (`p3-binary-dft`,
  `p3-binary-field`, `p3-binary-pcs`, `p3-challenger`, `p3-commit`, `p3-field`, `p3-keccak`, `p3-maybe-rayon`,
  `p3-merkle-tree`, `p3-multilinear-util`, `p3-sumcheck`, `p3-symmetric`, `p3-util`, `p3-whir` and what they depend
  on): `src/`, `build.rs` and `README.md` only.
- **Changes:** `local.diff`: export `BitChallengeField` from `p3-binary-pcs`; the ring switch's coordinate buffer
  24 -> 32 bytes for a GF(2^256) challenge field; a slice cast in `p3-util` for rustc 1.95, which lacks
  `maybe_uninit_slice`; `verify_weighted_deferred` fails closed when the deferred closing weight refuses a point
  (it returned a zero weight); and a read-only accessor for a GPU port, `DeferredWeight::into_folded_parts` (no
  transcript or proof byte changes). The manifests are rewritten by `vendor.py` to stand alone (workspace fields resolved, path
  dependencies, no dev-dependencies, benches, examples or tests, `publish = false`, a modification notice line); no
  source line besides `local.diff`, `local-prover.diff` and the one-line modification notices differs from upstream.
- **Prover-only changes:** `local-prover.diff`, kept apart from `local.diff` because they change no transcript, proof or
  verifier computation, so the backend's protocol identity (which binds `local.diff`) does not move. Each is marked
  `BINARY-JOLT FORK` in the source:
  - `p3-merkle-tree`: `MerkleTree::{take_leaves, put_leaves}` (added for the WHIR prover), so the WHIR prover can
    release the committed codeword between the commitment and the opening and put back a bit-identical re-encoding
    (`WhirKey::residency`).
  - `p3-sumcheck`: the deferred bit ring switch's `BitRingSwitch::suffix_bank_tensors` computes the suffix banks
    from cache-sized tiles of the word-major packing instead of a bank-major copy of the whole packing per claim
    (perf, 2026-11-29); every bank sum is the copy's, so the banks are bit for bit the same. The deferred prover
    (`claims.rs`) computes the banks of all the claims on one packing in one pass,
    `BitRingSwitch::suffix_bank_tensors_many`, so each tile is gathered once for all of them; each claim's banks are
    bit for bit the one-claim pass's, and `suffix_bank_tensors` is now that function on one claim, for the tests
    (perf, 2026-11-29).
  - `p3-sumcheck`: on x86-64 with GFNI, AVX-512BW and VBMI, the suffix banks over 64-bit words are bit-block products
    over tiles of the packing (`wide.rs`, new), each run of tiles summing into its own accumulator; the deferred
    prover's per-claim loops (`ClaimHead::new`, `DeferredWeight`'s rounds and folded weights, `prove_deferred`'s
    totals) run in parallel. Every bank and every weight is the same F_2 sum, so the banks and the proof are bit for
    bit the same; elsewhere the tile sweep runs. `bank_passes` (test support) counts which path each bank pass took
    (perf, 2026-12-02).
  - `p3-whir`: `InitialRows` and `WhirProver::open_with_initial_weight_rows`, and `p3-binary-pcs`:
    `BooleanWhirPcs::open_weighted_deferred_rows`, so a prover that released the committed codeword puts back, right
    after the first query phase draws its indices and before any leaf is read, only the rows it opens (the caller
    re-encodes them and checks them against the root). The plain entry points pass no rows; the proof is unchanged
    (prover memory, 2026-12-04).
  - `p3-binary-dft`: `LchNtt::shifted_ntt_batch_rows`, the forward transform's rows asked for alone (every stage above
    the contiguous tiles, then only the tiles holding one of the rows), for the re-encoded rows above; and
    `LchNtt::coset_ntt_borrowed_with`, one coset of the encoding read from a borrowed message into a coset-sized
    buffer, each finished tile handed to a row sink while it is in cache (the same rows as the full encoding), for a
    commitment that never holds the whole codeword (prover memory, 2026-12-04).
- **Regenerate:** clone Plonky3 at the commit, `git apply local.diff local-prover.diff`, then
  `python3 -I vendor.py <checkout> third-party/plonky3-0d803737` (the notice lines on the changed source files,
  listed in `MODIFICATIONS.md`, are added by hand).
- **Provenance row:** `docs/third-party-provenance.md` (2026-11-27).
