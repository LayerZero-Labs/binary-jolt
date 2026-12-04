# J17. GPU review: mirrored stages and flags

Criterion: the whole prover is to move to GPU; each choice either mirrors a stage of Jolt's prover
(`jolt:` at the pin), so that a GPU form of that stage carries over with the field swapped (Jolt's 128-bit prime
field to GF(2^128)), or has a stated GPU-acceptable form; a CPU-good, GPU-bad choice must come with an alternative. "Kernel family" names the existing
Magnetar kernel the new work reuses.

Sumcheck rounds are memory-bound, so no row assumes a penalty for GF(2^128) multiplication against Jolt's prime
field.

## J17.1 Part A

| Stage or choice | Jolt stage | Mirror? / GPU form | Flag |
|---|---|---|---|
| final-RAM I/O check (J6.4): one RA·Inc term over the cycles, batched into RAM Twist's Val evaluation | `RamOutputCheck` (+ `RamValCheck` for Val_final) | **Not mirrored, by choice.** Jolt's identity runs over the address space (log K rounds, O(K) work on Val_final, K = 2^24-2^28); Magnetar's Twist never materializes Val_final, and the output words are a 2^v-word block, so Jolt adds one dense degree-2 product over T to a sumcheck that exists. GPU form: the Val-evaluation kernel (dense products of cycle arrays), no new kernel | none |
| region check (J6.3): two terms eq·acc·φ_F in RAM Twist's read checking | none (Jolt's prover does not check regions) | GPU form: φ_F(t) is a per-cycle interval test of ramaddr against <= 6 intervals (embarrassingly parallel); the terms are dense degree-3 products in the t rounds, the Twist read-check kernel family; the k rounds add F(k), a public structured table, evaluated at both siblings (also untouched ones, J6.5) | none |
| RAM window with biased immediates, L per proof <= 32 (J6.1) | `RamReadWriteChecking`, Jolt's per-proof `ram_K` | **Partly**: the same two-phase (cycle, address) read checking and Val evaluation; port the round structure, not the data layout (bit-level addresses, sorted sparse levels: a GPU radix sort) | sparse levels need care (radix sort), GPU-acceptable |
| advice in M0 (J7) | `AdviceClaimReduction` (trusted, untrusted), `Stage4UntrustedAdviceOpenings` | **Partly**: the M0 term is the same evaluation of the advice polynomial at the Twist's address point; the trusted slot's two claims are reduced per slot (J10, mirrors Jolt's advice claim reduction); untrusted advice is G's component, whose claims Mosaic batches (no separate opening) | none |
| 128-cell register file (J8.4) | `RegistersReadWriteChecking`, `RegistersValEvaluation` (128 registers) | **Partly**: same K = 128 and round structure; Magnetar's read and write selectors are functions of the fetched row, which both program modes route through bytecode Shout's selector views (J9.4); committed mode then authenticates them with a width-eight product tree over the bytecode rows, not over the execution cycles | none |
| traps, CSRs, RV64A, EBREAK as template sequences (J8) | the same instructions as Jolt's inline expansions (bytecode rows) | **Yes in kind**: sequences of ordinary rows, as Jolt's; a Magnetar expander produces them from the same compressed trace, as Jolt's bytecode / trace expansion does | none (rows only when executed) |
| public zero trap state and final ROM exit marker (J5.7) | `SpartanShift` end-of-trace handling | O(1) known-value claims | none |

## J17.2 Part B (J9, J10, J13)

| Choice | GPU form | Mirrors a Jolt stage | Verdict |
|---|---|---|---|
| Halfword table with a pool and `fetch.parity` (J9.1, J9.2) | one more F2 row in Spartan; the table is built once per program (key generation) | no (Jolt's bytecode is indexed by expanded row) | GPU-neutral |
| Pc 16 + w_hi (D.pc_hi; 16 + 8 for w_pc 21..24) | one more committed block (w_hi bits per cycle, J9.1: 0 at w_pc ≤ 16, 1 at 17, 2 at 18, 4 at 19..20, 8 at 21..24, 16 at 25..30) | no counterpart | GPU-neutral |
| Committed program slot | committed once per program; per proof one opening and one per-slot Mosaic | yes: `BytecodeClaimReduction`, `ProgramImageClaimReduction` | GPU-good (dense, the kernel of G's Mosaic) |
| Sparse Shout prover (J9.4) | histograms over executed rows (sort-and-reduce or atomics) + one dense pass over the table + dense folds + one more pass over the 2^w_f rows with eq(r_k, ·) for the m per-claim values V_i(r_k) in committed mode, O(2^w_f·W) bit operations, row-parallel; above w_f ≈ 24 the first s ≤ b address rounds stream the table in blocks of 2^b rows, one pass per round with a barrier before each challenge (block-parallel within a pass); the last pass keeps its partly folded blocks, 2^(w_f − s + 1) entries per point, and folds them with r_s after its barrier (J9.4) and eq(r_k, ·) is two factored tables of 2^⌈w_f/2⌉ and 2^⌊w_f/2⌋ entries | address phase of `BytecodeReadRaf` | GPU-acceptable (histograms need care); no CPU-only step |
| Per-slot Mosaic (J10.4) | G's Mosaic kernel on another polynomial | claim reductions | GPU-good |
| One Akita opening per slot (interim, J10.4) | the existing Akita opening per slot | Jolt's Akita mode opens its polynomials in one grouped opening (`jolt:crates/jolt-prover/src/akita/preprocessing.rs` `grouped_setup`) | GPU-neutral; Akita multigroup (J15) would mirror that grouping |
| Slot binding order (J10.3) | transcript order only | — | GPU-neutral |

No part-B choice is CPU-good and GPU-bad.

## J17.3 Part C (J11, J12)

From J11.4 "GPU": the new modes (ANDN, ADVICE, `xr`) are elementwise F2 rows; ROTR/ROTRW are two more tensor entries of
the universal shift Router, GPU-neutral. **Flag: inlines as sequences (J11) are CPU-good, GPU-risky as a whole**: inline rows
lengthen the sequential trace, by the template length of every call (J11.1's table T0), and every row runs the whole
frontend. The GPU-acceptable alternative exists and is decided: precompiles (BLAKE2b and secp256k1 first,
then Keccak), per-call data-parallel, for which J12.5 fixes the hooks. Only their timing is open.

## J17.4 Verdict

No part-A or part-B choice is CPU-good and GPU-bad without an alternative. Part C's route a+ is CPU-good, GPU-risky,
with the decided alternative of precompiles (J12.5), so it meets the criterion.
