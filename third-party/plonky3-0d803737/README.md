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
  - `p3-binary-dft`: each worker's cache budget is its share of the machine's caches. A pool with fewer workers than
    hardware threads gives a worker alone on its core the core's whole L2 and its slice of L3, where one hardware
    thread's share left half of it unused, and the contiguous tile is the shallowest that reaches the fewest sweeps.
    The same butterflies run with the same twiddles, each stage after the one it reads; only their grouping into
    passes changes, so the codeword is bit for bit the same. The spread assumes no other work runs on the idle sibling
    threads; where some does, it costs time only. The hardware thread count is the process's, whichever thread reads
    it, and needs the crate's own `parallel` feature: `p3-binary-pcs`'s `parallel` does not forward it, so `magnetar`
    enables it directly (perf, 2026-12-04).
  - `p3-binary-dft`: a borrowed encode (`LchNtt::ntt_batch_borrowed{,_with}`) writes every element of its codeword
    before it reads one, so a `Poly64` codeword of 64 MiB and more takes its zeros from the allocator's fresh pages
    (`zero_vec`, a zeroed allocation) instead of a second, parallel zeroing pass; the same codeword bit for bit
    (perf, 2026-12-04).
  - `p3-commit`, `p3-merkle-tree`, `p3-whir`, `p3-binary-pcs`: a WHIR round in the suffix variable order hashes
    its codeword into the Merkle tree as the encoder finishes each row (`ExtensionMmcs::commit_matrix_streamed_flat`
    over `WhirDomain::encode_extension_batch_borrowed_with`; the binary domain's runs the base encoder's row sink),
    where it encoded the whole codeword and then read it again to hash it. The rows, their order, the hasher and the
    tree are the same, so the roots and the openings are bit for bit the same; `Mmcs::commit_matrix_streamed` takes
    the produced matrix type as a parameter for it (perf, 2026-12-04).
  - `p3-commit`, `p3-whir`: a shared reference to a scheme forwards `Mmcs::commit_matrix_streamed`, so a borrowed
    scheme streams as the scheme it borrows; a suffix round's unpacked message belongs to the encode, which frees it
    when it returns, so it is no longer held beside the tree's upper layers. With tests of the multi-row opening on
    streamed prover data and of the rows an encode into a poisoned codeword buffer hands its sink; the same bytes
    (prover memory, 2026-12-04).
  - `p3-sumcheck`, test-only: a lib test of `jagged/ingest.rs` writes `ColumnSource::Bits::<F> { .. }` where upstream
    writes `ColumnSource::<F>::Bits { .. }`, which rustc 1.95 rejects for an enum with a lifetime parameter (E0107,
    E0109), so the crate's lib tests did not build. It changes no library code. It sits here rather than in
    `local.diff`, whose bytes the protocol identity binds, as a change to no transcript, proof or verifier computation
    (2026-12-04).
- **Regenerate:** clone Plonky3 at the commit, `git apply local.diff local-prover.diff`, then
  `python3 -I vendor.py <checkout> third-party/plonky3-0d803737` (the notice lines on the changed source files,
  listed in `MODIFICATIONS.md`, are added by hand, each as its file's first line).
- **Round trip:** `bash roundtrip.sh <Plonky3 clone>` (a clone that has the commit, which it only reads; the work
  happens in temporary worktrees of a private repository on the clone's objects, and no line-ending conversion applies
  from the clone's, the user's or the system's git configuration or attributes files; upstream has no
  `.gitattributes`). It writes `local-prover.diff` again from the vendored crate files (`src/`, `build.rs`,
  `README.md`), as `git diff` from upstream with `local.diff` in one fixed format, so after a change to a vendored
  file, an added or deleted one included, it brings the patch up to date; binary files are refused, as the patches
  carry text only. It also checks the rest: `local.diff` comes back from upstream hunk for hunk (its bytes are bound
  into the protocol identity, so it is checked, never rewritten); upstream with the two diffs applied, through
  vendor.py, gives these crates back byte for byte; and each source file (`.rs`) the two diffs change has exactly one
  notice line, its first, and no other source file has one. A tree in sync is a fixed point; CI
  (`.github/workflows/ci.yml`) runs it and fails when it changes a file.
- **Provenance row:** `docs/third-party-provenance.md` (2026-11-27).
