# ML-DSA verification lane: batch proving with two SIMD constraint systems over one commitment

Status: **implemented, not admitted** (`crates/magnetar/src/mldsa/`). This document specifies a dedicated lane that
proves **many ML-DSA verifications at once** (FIPS 204). It works standalone as a batch SNARK, and inside the zkVM in
linked mode (V12): the signatures sit in trusted advice and the guest reads each verdict from untrusted advice. V9's
opcode route (`MLDSA_VERIFY`, J12.5 hooks H1–H6) is superseded by V12.

The lane has three parts:
- **One commitment** to one bit matrix W.
- **Two uniform (SIMD) constraint systems** over the bits of W:
  - the **F2 lane** (Keccak-f[1600] and the bitwise checks), proved over K = GF(2^128) like CPU Spartan;
  - the **prime lane** (the arithmetic mod q = 8380417, as exact integer relations), proved over F_p by fpcheck.
- **BitZ Round 1** turns the prime lane's claim into a claim on the same committed bits. Both lanes read the same
  columns of W, so their consistency costs nothing: there is no copy constraint and no second commitment.

The NTT is never arithmetized step by step. The NTT-domain values are witnesses. Each NTT is one *linear* relation
mod q, which the prime lane checks under a random combination whose weights are shared by the whole batch (V3.6).

"M9′" is a section of [bitz.md](bitz.md), "J x" of the Jolt spec, "R x.y" of the README. Sections are V0 … V17:
V13 is ML-DSA-87, V14 ExpandA's filter sumcheck (which replaced the compaction network), V15 the message (tr in the
lane, μ in the guest), V16 the Keccak GKR instances and V17 the fixed-length message variant.
Nothing outside this lane changes. An image or batch without ML-DSA runs no V stage.

## V0. Decisions

| Decision | Choice | Where |
| --- | --- | --- |
| Granularity | one call = one full verification (`Verify_internal`, FIPS 204 Algorithm 8, external μ) | V1 |
| Proof system | two SIMD constraint systems (F2 and F_p), one bit commitment, BitZ as the bridge | V4, V5 |
| NTT | witness NTT-domain values; NTT and NTT⁻¹ as batch-shared linear relations mod q | V3.6 |
| Keccak | the F2 lane, every round's state committed (θ, ρ, π, ι virtual; χ the only degree-2 step) | V4.1 |
| Parameter sets | ML-DSA-44 first; 65 and 87 by the same construction with their constants | V1 |
| zkVM | inline key custom-0, funct7 = 10; memory linkage by the CPU's load rows (J12.5 H2); W is a component of G | V9 |

## V1. Statement and semantics

**Call.** The inputs are pk (1312 bytes for ML-DSA-44), μ (64 bytes) and σ (2420 bytes). The output is one bit:
`Verify_internal(pk, μ, σ)`, with μ supplied externally (FIPS 204's external-μ form,
μ = SHAKE256(SHAKE256(pk, 64) ‖ M′, 64)). The caller computes μ. In the zkVM that is guest code with the Keccak
inline, proved like every other guest instruction.

**Semantics are total, with one negligible exception.**
- Every byte string gives a bit.
- Every comparison bit (hok, zok, acc, pos, eq, out) is constrained in both directions. A prover can no more force 0 on
  a valid signature than 1 on an invalid one.
- The h columns are gated by hok, so a malformed hint stays satisfiable.
- **The exception is the fixed-stream event (V3.4, V3.5):**
  - an ExpandA entry with fewer than 256 accepted samples in 5 blocks: 2^-132.4 per entry, 2^-128.4 per pk for a
    random ρ. Such ρ exist, and finding one costs about 2^132 SHAKE128 evaluations;
  - SampleInBall needing a third block: 2^-575 per c̃.
- On that event, the flags expA_ok and ball_ok are ANDed into out, so out = 0. This departs from FIPS 204 only on
  these events, and only towards rejection.

**Standalone statement.** N′ calls (pk_j, μ_j, σ_j, out_j), padded to N = 2^b by duplicating call 0.
- The verifier fixes N′ and ignores columns ≥ N′.
- The verifier holds the list or its commitment (open question O4).
- The list (or its digest) is absorbed before the first challenge.
- pk, μ, σ and out are W columns bound to it: the t1 and z fields are the pk and σ bits, with identical packing.
- Binding μ to tr = H(pk) of the same pk is the caller's responsibility (external μ).

## V2. The opcode

`MLDSA_VERIFY`: custom-0 (0x0B), funct7 = 10, funct3 = the parameter set (0: ML-DSA-44, 1: ML-DSA-65,
2: ML-DSA-87). The operands follow Jolt's inline convention (J11.2):

| Register | Meaning |
| --- | --- |
| x10 = r1 | pointer to pk |
| x11 = r2 | pointer to σ |
| x12 = r3 | pointer to a 72-byte record: μ (64 bytes, read), then out (u64 LE, written: 1 or 0) |

Inlines write no guest register (P-I5), so the result goes to memory. The reference semantics is a Jolt inline crate
`jolt-inlines/mldsa` whose sequence is a plain RV64IM verifier. The tracer's effect is then the contract, and this
needs a Jolt pin that contains the crate (decision D1, carried over).

## V3. The relation, step by step (ML-DSA-44 constants)

k = l = 4, d = 13, τ = 39, γ₁ = 2^17, γ₂ = (q − 1)/88, β = 78, ω = 80. Each step says which lane proves it and which
witness columns it adds. "Linear" means the step has no constraint: its values are bit-linear forms of existing
columns, read with weights.

1. **Decode pk** (linear). ρ = pk[0..32). t1_i is the 10-bit fields of pk. The columns are the input bits.
2. **Decode σ** (linear, plus the F2 lane). c̃ = σ[0..32). z_j = γ₁ − (18-bit field).
   - **Well-formedness.** `hok` is the exact AND of exact comparator bits:
     - cnt_i ≥ cnt_{i−1} and cnt_i ≤ ω;
     - y_{t−1} < y_t for cnt_{i−1} < t < cnt_i;
     - y_t = 0 for t ≥ cnt_{k−1}.
   - **The scatter is not linear.**
     - oh_t = one-hot(y_t), 80 × 256 bits, with Σ_m m·oh_t(m) = y_t;
     - membership bits act(t, i) = [cnt_{i−1} ≤ t < cnt_i], computed exactly;
     - h[i][m] = Σ_t hok·act(t, i)·oh_t(m).
   - Without the hok gate, a repeated index would give h = 2 and the call would be unsatisfiable.
3. **Norm** (F2 lane). ‖z‖∞ < γ₁ − β, as the exact bit `zok`: each field e = γ₁ − z must satisfy β < e < 2γ₁ − β.
   That is two comparisons against constants per coefficient; zok is the AND over the 1024 coefficients.
4. **ExpandA** (F2 lane + prime lane). For each (i, j): SHAKE128(ρ ‖ j ‖ i), **5 blocks fixed** (280 three-byte
   samples). The squeezed state bits are W columns of the Keccak lane.
   - Sample s is the 23 low bits of its three bytes.
   - **Accept bits.** acc_s is the exact bit [sample_s < q], an F2-lane comparator against the constant q
     (`lt_const`), so it is fixed in both directions.
   - **Compaction.** A 5-bit counter of the rejections before sample s (with a sticky overflow bit) is s's shift.
     A log-depth compaction network moves every accepted sample s to position s − shift_s: stage k moves an item by
     2^k when bit k of its shift is set, LSB first, and no two accepted items ever meet. Its last stage writes
     positions 0..255 into the Â_ij words of the prime region, and each of those positions' valid bits must be 1
     when expA_ok = 1. The routing is determined by the accept bits, so the prover chooses nothing.
     A dense selector would cost 16 × 256 × 280 ≈ 1.15 Mbit per call. An offset encoding that does not force
     "the selected sample is accepted" would admit about C(280, 24) ≈ 2^127 shifted matrices per entry.
   - **Failure probability.** The stream holds fewer than 256 accepted samples (≥ 25 rejections) with probability
     2^-132.4 per entry and 2^-128.4 per pk. About 2^127.6 such ρ exist, and finding one costs about 2^132 SHAKE128
     evaluations. On that event, expA_ok = 0 (V1).
5. **SampleInBall** (F2 lane). SHAKE256(c̃), **2 blocks fixed**. The 39 swap steps give c ∈ {−1, 0, 1}^256.
   - sign_t is bit t (t < 39) of bytes 0..7, little-endian.
   - **Scan.** A scan over the 264 index bytes with a per-step threshold i (217 → 255):
     - the selected byte is ≤ i;
     - **every byte skipped before it is > i**;
     - all 39 steps complete within 264 bytes (otherwise ball_ok = 0; probability 2^-575 per c̃).
   - **Swaps.** States S_0..S_39 (two bits per position). S_{t+1} writes sign_t at j_t and moves S_t[j_t] to position
     i. Then (c⁺, c⁻) = S_39, and c⁺·c⁻ = 0 follows by induction.
   - "j_i ≤ i" alone lets the prover choose c.
6. **NTT relations** (prime lane, linear). Witnesses: ẑ_j, ĉ, t̂1_i (of t1_i·2^d), ŵ_i in the NTT domain, w_i in
   coefficients, and quotients E. For each polynomial, X̂_k = Σ_m Ω_km·X_m − q·E_k over Z, Ω_km = ζ^((2·brv(k)+1)·m)
   mod q, canonical. (For w: w_m = Σ_k Ω⁻¹_mk·ŵ_k − q·E′_m.) These are linear constraints with dense public rows.
   Because the system is uniform, the verifier's weight Σ_k eq(r, k)·Ω_km costs O(256²) once per batch, not per call.
7. **Pointwise products** (prime lane, degree 2). For every i and every slot k:
   ŵ_ik = Σ_j Â_ijk·ẑ_jk − ĉ_k·t̂1_ik + q·P_ik over Z, P_ik the committed quotient.
   One constraint holds five products, as in fpcheck design A (degree 2, sums of products), so there are no product
   columns.
8. **Decompose and UseHint.**
   - **Prime lane.** The unadjusted form w + γ₂ − 1 = 2γ₂·u + R0.
   - **F2 lane.** It adds the ranges and the hint:
     - 0 ≤ w < q and 0 ≤ R0 < 2γ₂. Without R0 < 2γ₂, the pair (u − 1, R0 + 2γ₂) also fits for 37.6% of
       coefficients; u ≤ 44 follows from the ranges;
     - pos = [R0 ≥ γ₂];
     - w1′ = (u + h·(2·pos − 1)) mod 44, with 0 ≤ w1′ ≤ 43 proven. The reduction also applies when h = 0: u = 44
       maps to 0, on 1/88 of coefficients.
   - **Equivalence.** For every w < q and h ∈ {0, 1}, this equals FIPS Decompose followed by UseHint, checked
     exhaustively. The sign is +1 if w0 > 0 and −1 if w0 ≤ 0.
   - **Why w must be canonical.** w = 0 and w = q differ when h = 1.
9. **Challenge hash** (F2 lane). w1Encode packs w1′ into 6-bit fields (w1′ ≤ 43 proven in step 8). Those bits are
   the absorbed message bits of SHAKE256(μ ‖ w1Encode(w1′)), 7 blocks. c̃′ is its first 32 bytes.
10. **Output** (F2 lane). out = hok ∧ zok ∧ [c̃′ = c̃].

**Consistency and coverage.**
- **Consistency.** Every Keccak input bit is a W column of the lane that produces it: ρ and c̃ are statement bits,
  and w1Encode is w1′'s bits. The prime lane's words that come from F2-side data are separate columns, pinned by F2
  rows: Ze and T1 equal the σ and pk fields bit for bit (the `bind` rows), Â is written by ExpandA's compaction
  network, c± by SampleInBall's swap network, and W, U and R0 are read by the F2 range and UseHint rows.
- **Coverage.** Soundness also needs every column a lane reads to be determined from the statement by some
  constraint. Every bit the F2 builder allocates is the output of its defining row (`mul`, `commit`, `flag`, `mux`),
  except UseHint's (w1′ and two helper bits), which its equation pins; the prime lane's NTT-domain words (ẑ, ĉ, t̂1,
  ŵ) are free only within their residue class mod q, which the relations tolerate. No structural test yet asserts
  that every allocated bit has exactly one defining row.
- **Region.** A shared column needs the bits involved to lie in BitZ's region:
  - the Keccak bits the prime lane reads (the ExpandA samples and SampleInBall bytes);
  - the w1′ bits Keccak reads.
  Otherwise, the F2 lane adds one equality row per copied bit, which is cheap and sound.

## V4. The two SIMD constraint systems

Both are **uniform**: one local constraint system C_loc over the 2^m bits of one call, repeated for every call
j ∈ {0,1}^b. The verifier's cost depends on C_loc, not on N.

### V4.1 The F2 lane

- **System.** F2 rows of degree ≤ 2 in the bits of W, the form of CPU Spartan's rows (R 5.1).
- **Keccak-f[1600].** Per round, a′ = χ(π(ρ(θ(a)))) ⊕ ι_r, where θ, ρ, π and ι are linear over F2.
  - The state after each round is committed: 24 × 1600 bits per permutation.
  - Each round contributes 1600 degree-2 rows: a′ = b ⊕ (1 ⊕ b′)·b″, with b, b′, b″ linear forms of the previous
    state.
  - Sponge padding and the capacity are constant columns, absorption is a linear XOR, and the squeezed bits are state
    columns.
- **Also in this lane.** Step 2's hint well-formedness, step 10, and the boolean structure of the selectors.
- **Proof.** A zerocheck over K (`mldsa::f2lane`) whose rows are tensor-indexed by (call j, local row), with a
  small-field prover for its first rounds, then a reshape sumcheck of 21 degree-2 rounds over the local bits. The
  verifier evaluates the uniform row structure at (r_j ‖ r_loc) in O(|C_loc|). The output is evaluation claims on W
  at points over K. They go to Mosaic.

### V4.2 The prime lane

- **System.** Degree-2 constraints Σ_t A_t(z)·B_t(z) + L(z) = 0 over Z. Each A_t, B_t and L is a linear form with
  integer coefficients in the bits of W: words are Σ 2^f·bit_f, and constants come from the constant column.
- **Exactness.** Each constraint's integer range is stated with it, and all must lie strictly inside (−p, p) with
  p = 2^128 − 2^32 + 22537. Then a constraint holds over Z iff it holds mod p, and no parity row is needed. The
  largest range is the w = NTT⁻¹(ŵ) family's, below 2^55.58 (its quotient Fw has 32 bits); step 7's products stay
  below 2^51. The ledger script (V8) and `prime::ranges_fit` check every range; both restate the relations by hand,
  and the ledger's source anchors pin `prime::constraint` and `prime::families`, so a changed relation fails the
  ledger until its range is restated.
- **Proof.** fpcheck generalized to uniform systems (design V):
  - One site draws β (the batching of the constraint types) and τ ∈ F_p^(b + log|C_loc|).
  - The (b + log|C_loc|) rounds of Σ_x eq(τ, x)·C(x) = 0 have degree 3.
  - The final values are the linear forms at r.
  - ρ combines them into **one linear claim on the bits** over F_p, Σ_{j, β} eq_p(r_j, j)·u(β)·bit(β, j) = µ. The
    weights factor as (local weight u) ⊗ (call weight eq_p(r_j, ·)): that is BitZ's claim shape u1 ⊗ u2 exactly
    (`bitz::LinearClaim`, rows = local bits, columns = calls).

## V5. One commitment; BitZ proves the bridge

1. **Commitment.** W is the bit matrix of 2^m local bits × 2^b calls, committed once by the existing binary PCS
   backends (Akita, WHIR or flock; one Mosaic, one opening). In the zkVM, W is a component of G in G's spare region
   (J12.5 H3), so the zkVM proof still has one trace commitment.
2. **The F2 lane** sends its claims on W straight to Mosaic.
3. **The prime lane:**
   - fpcheck (V4.2) produces one F_p linear claim Σ_{x,c} u1[x]·eq(r_call, c)·W(x, c) = µ on the prime-lane region of
     W.
   - **The reshape sumcheck** (`mldsa::reshape`) reduces it to W~_p(r* ‖ r_call), in 19 degree-2 rounds over the
     local variables. Σ_c eq(r_call, c)·W(x, c) is already W~_p(x, r_call), so no call rounds are needed. The
     verifier evaluates u1~(r*) in O(2^19).
   - The claim's weights are then eq_p(r* ‖ r_call), a tensor at every split of the flat bit index. So **BitZ Round 1**
     (`bitz::prove` / `bitz::verify`, unchanged) takes the protocol's t rule (t = 17 below 2^30 bits), not the local
     region's 19, and its columns are no longer the calls.
   - BitZ's output is bits~(β ‖ α_c), a claim on W over K → Mosaic.
4. **Consistency.** Where both lanes use a value, F2 rows tie the prime lane's column to the F2 data (V3
   "Consistency and coverage": the `bind` rows, the targets of the compaction and swap networks, the range and
   UseHint rows on W, U and R0). Those rows are the linking argument, and they are part of the F2 lane. Both lanes'
   claims land on the same committed polynomial and are opened together, so on the extracted W both relations hold
   on the same bits. BitZ's binding premise (M9′ "Binding") holds because W is committed before the
   first challenge of either lane.
5. **The κ₀ term** (BitZ's projection error) is charged **once** for the whole batch: one BitZ instance covers all
   calls and all prime-lane relations.

## V6. Costs (estimates, ML-DSA-44; the template builder fixes them)

| Item | Per call |
| --- | ---: |
| Keccak permutations | 80 (ExpandA) + 2 (SampleInBall) + 7 (challenge) = 89 |
| F2-lane committed bits | 89 × 24 × 1600 ≈ 3.42 Mbit |
| Prime-lane committed bits (Â selectors, NTT-domain values, quotients E and P, Decompose and hint bits, comparators) | ≈ 0.4 Mbit |
| Total | ≈ 3.8 Mbit → local region 2^22 bits |

Keccak is about 90% of W, and ExpandA is 80 of the 89 permutations. ExpandA depends on pk alone, so **a batch of
signatures under few keys** shares it (open question O2): with one key, about 0.75 Mbit per call. A batch of 2^10
calls is about 2^32 bits, which is above today's admitted sizes (open question O5).

### V6.1 Measured (implementation `crates/magnetar/src/mldsa/`, 16-core Mac, 2026-12-08)

The standalone batch proof (`batch::prove` / `batch::verify`) commits W at 2^21 bits per call: prime words [0, 2^19),
Keccak input and output slots [2^19, 2^20) (2^18 each), the statement [2^20, 2^20 + 2^15), the rest of the F2 witness
above (`f2`'s call layout). It has these parts:
- **The F2 circuit:** 807,267 rows per call, padded to 2^20, with V14's ExpandA filter and V15's tr hash. Some of the
  rows force the statement region's tail to zero (V12.1).
- **The Keccak GKR** (`keccak_gkr`). Only each permutation's input and output state are committed, in 128 slots per
  call. The 24 rounds are proved by a data-parallel GKR: per round, a degree-3 sumcheck for χ over (position, slot,
  call), then a degree-2 sumcheck for the θρπ wiring.
- **The prime lane**, the statement claim, and one batched opening of the five claims.

All calls are valid ML-DSA-44 signatures. Proof sizes include the PCS opening. First, the earlier layout (2^23 bits per
call) with the dense zerocheck prover (every table lifted to K after round 0, full eq table):

| signatures | PCS | prove s | F2 lane s | Keccak GKR s | verify s | proof KB | peak RSS |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | WHIR 1/4 | 0.37 | 0.07 | 0.07 | 0.11 | 199 | |
| 32 | WHIR 1/4 | 0.95 | 0.28 | 0.50 | 0.13 | 264 | 6.1 GB |
| 1 | Ligerito (flock slim) | 0.27 | 0.08 | 0.07 | 0.04 | 237 | |
| 32 | Ligerito (flock slim) | 0.91 | 0.24 | 0.51 | 0.06 | 246 | 6.1 GB |
| 128 | Ligerito (flock slim) | 3.54 | 0.93 | 1.79 | 0.07 | 346 | 18.7 GB |

**After the 2^21 relayout and the small-field zerocheck prover** (F2 lane and Keccak layer sumchecks: A·z, B·z, C·z
bit-packed for the first 5 rounds via subset-sum lookups of eq(r, ·), K tables of 2^(l−5) entries after, split eq
tables; messages unchanged), Ligerito (flock slim), one process per row:

| signatures | prove s | F2 lane s | Keccak GKR s | verify s | proof KB | peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.27 | 0.04 | 0.03 | 0.04 | 230 | 0.47 GB |
| 32 | 0.66 | 0.09 | 0.20 | 0.05 | 287 | 0.70 GB |
| 128 | 1.44 | 0.30 | 0.71 | 0.05 | 256 | 1.49 GB |
| 1024 | 8.56 | 2.00 | 5.50 | 0.08 | 432 | 8.6 GB |
| 4096 | 44.1 | 8.79 | 30.5 | 0.14 | 520 | 27.5 GB |

4096 signatures (the largest power of two under 48 GB; 8192 would need about 55 GB) take 44 s plus 44 s of witness
generation.

- **Before the GKR** (every Keccak round committed, 4.45M rows per call), 32 signatures took 2.23 s with WHIR, with
  a 227 KB proof and 18.8 GB peak.
- **Witness generation** adds about 10 ms per signature.
- **Prime-lane time varies run to run.** It is mostly BitZ's 25-bit proof-of-work.
- **For comparison,** the zkVM route on the same kind of guest (`tests/fixtures/mldsa-guests/mldsa-batch-32`,
  RV64IM with software Keccak) proves 32 signatures in 17.7 s, with a 501 KB proof and 28.7 GB peak.

## V7. Order of stages

1. W's commitment (standalone: the first message; zkVM, linked mode: G's component W, V12.5).
2. The F2 lane's Spartan.
3. The Keccak GKR (O1).
4. The prime lane's fpcheck, then ρ, then BitZ Round 1.
5. Standalone: the statement point, then W's batched opening. Linked mode: the link's ρ ‖ ρ_ν, t and o, then δ_V; the
   claims on W go to G's Mosaic and the main opening.

Both lanes start after W is absorbed, so their order is free. The F2 lane goes first, so BitZ's seed follows every
F2 message.

## V8. Fiat–Shamir and the ledger

New sites (each squeeze run ≤ 2^-128 with grinding, by the ledger's rule):
- the F2 Spartan sites at (b + log rows) variables;
- fpcheck design V's β ‖ τ, rounds and ρ;
- BitZ's seed (⌈128 + log₂ κ₀⌉ bits), ζ, the GKR layers and the post-GKR rounds;
- Mosaic's additional claims.

The ledger gains `docs/security/artifacts/ledger_mldsa.py`, which also checks every prime-lane constraint's integer
range against p. Linked mode: `ledger_mldsa.py --linked` prices the lane instance and the lane's sites on the main
transcript, and `--census` writes `ledger-mldsa-census.json`, against which `mldsa::link`'s live census test records
the implemented lane verifier draw by draw (V12.9). Every site and squeeze run meets 2^-128 per query for b ≤ 20.

## V9. zkVM integration (J12.5)

Superseded by V12 for H1, H2 and H5: linked mode needs no opcode route, no call Router and no coverage. H3 is
implemented as G's component W (V12.5).

- **H1.** The program key's route list gains (10, f3, `mldsa-verify/v1`).
- **H2.** A call site keeps its memory rows as CPU rows: the loads of pk (164 LD), σ (303 LD) and μ (8 LD), and the
  store of out (1 SD). That is about 476 CPU rows per call, against millions for a sequence. A W bit marks these I/O
  rows. A **call Router** (the load Router's form, R 5.4) proves that call j's input bits in W equal the loaded
  values at its I/O cycles, and that out_j is the stored value. Coverage proves that every marked cycle belongs to
  exactly one call.
- **H3.** W is a G component, so there is one commitment.
- **H4.** The semantics is the tracer's (V2).
- **H5.** The sites of V8.
- **H6.** Per call, the lane is data-parallel.

## V10. Test obligations

1. **Reference.** Witness generation against the RustCrypto `ml-dsa` crate and the ACVP ML-DSA sigVer vectors: valid,
   invalid c̃, out-of-range z, and each malformed-hint class. out matches in every case.
2. **Constraints.** Every V3 step's local system is satisfied by honest witnesses, and each forged witness is rejected:
   a wrong NTT value with E adjusted (a non-canonical but congruent NTT-domain value is valid by design: the relations are mod q), a wrong compaction selector, a skipped rejection, a wrong
   UseHint at the q − 1 corner, a flipped Keccak χ bit, an out bit of 1 on an invalid signature **and an out bit of 0
   on a valid one**. Further forged cases:
   - c⁺ = c⁻ = 1;
   - (u − 1, R0 + 2γ₂);
   - w + q at w = 0 with h = 1;
   - a selected rejected sample, or a mislabelled acc bit;
   - a skipped SampleInBall byte;
   - w1′ + 44, or u = 44 hashed unreduced when h = 0;
   - hok, zok or eq forced to 0 on a valid call;
   - a malformed hint with a repeated index, which must stay satisfiable (out = 0).
3. **Bridge.** A W where the prime lane uses a different value than the Keccak lane's column cannot exist by
   construction. The test flips one shared bit and checks that both lanes then fail.
4. **Batch.** Prove and verify at N = 1, 2, 2^k with mixed valid and invalid calls. The verifier's time is flat in N
   apart from the statement.
5. **Ledger and census.** As V8.
6. **Bench.** Batch prover throughput against N, and against the RV64IM-sequence route in the zkVM.

## V11. Implementation plan

| Phase | Deliverable | Reuses |
| --- | --- | --- |
| P0 | Native witness generator for one call (all V3 columns) and the oracle tests (V10.1) | `ml-dsa` crate as oracle |
| P1 | Prime lane standalone: fpcheck design V (uniform), BitZ on W's prime region, prove/verify V3.3, 3.6–3.8 with Keccak outputs taken as given | `fpcheck`, `bitz` |
| P2 | F2 lane: Keccak-f[1600] uniform rows, the sponge, V3.2 and V3.10 | `mldsa::f2lane` |
| P3 | One commitment: W layout, Mosaic, PCS; the standalone `mldsa_batch` binary and its bench | `mosaic`, `pcs` |
| P4 | zkVM: opcode, Jolt crate, call Router, coverage, W in G | `router`, M Router |
| P5 | Key sharing (O2), ML-DSA-65 and ML-DSA-87 | — |

Proposed modules: `crates/magnetar/src/mldsa/{witness, layout, f2_lane, prime_lane, prove, verify}.rs` and
`subprotocols/fpcheck/design_v.rs`.

## V12. Linked mode: signatures from trusted advice

V12 replaces V9's H2 (a call Router over 476 load and store rows per call). The guest does not pass the signatures
through the CPU at all. They sit in trusted advice, which the verifier already holds a commitment to, and the lane
proves an identity between W's statement region and that commitment. The guest reads each verdict with one load.

**V12.1 Record layout.** Trusted advice T holds 2^b records of 4096 bytes (2^15 bits; 8192 for ML-DSA-87) from
offset 0, and after them whatever the guest reads (the messages, V15). Record j is pk ‖ σ ‖ μ ‖ tr at the `STMT_*`
byte offsets of `f2.rs`, tr = SHAKE256(pk, 64) (V15); from byte `STMT_OUT` to the end the record is
0 (the circuit's statement region is zero there). T's bit 64w + o is bit o of the 8-byte little-endian word w, so bit y of record j is T's bit 2^15·j + y, the same
index as W's statement bit y of call j. Record slots that the provider leaves zero are verified as all-zero calls,
which the circuit accepts with out = 0 (V3 totality). The circuit forces bits 1..7 of byte `STMT_OUT` and every byte
after it to zero, so through the identity a record with a nonzero tail has no satisfying W. b is declared by the
program key and is a proof parameter, with 2^b records fitting in s_T (V12.5).

**V12.2 The identity.** On the lane's transcript the verifier draws ρ = (ρ_y, ρ_c) ∈ K^(15+b). The prover sends
t = T̃(ρ_y, ρ_c, 0, …, 0) and o = W̃_stmt(y_out, ρ_c), with y_out = 8·`STMT_OUT`. Both sides set

    v_W = t + eq(ρ_y, y_out) · o

and W is opened at (ρ, v_W) and at ((y_out, ρ_c), o).
v_W and o are claims on W (they join the lane's other claims on G's component W, V12.5); t is a slot claim on T, at a point with ρ_y as its first 15
coordinates (ν then the word index), ρ_c next and zeros above, which goes to T's slot Mosaic in the main proof. As
polynomials, the check says W_stmt(y, c) = T(y, c) + [y = y_out]·W_stmt(y_out, c) for every y, c < 2^b. At y = y_out it
forces T's byte `STMT_OUT` bit 0 to be 0, and elsewhere W = T. Soundness error (15 + b)/|K|.

**V12.3 Verdicts.** Untrusted advice U carries one 8-byte word per record, word j = out_j ∈ {0, 1}, from offset 0. The
verifier draws ρ_ν ∈ K^6 and emits the claim Ũ(ρ_ν, ρ_c, 0, …, 0) = eq(ρ_ν, 0)·o on G's component U. This forces the
whole word, not only its low bit, so a guest may read the word as a boolean. It needs U's declared length D ≥ 8·2^b.
The host computes the verdicts natively and supplies them as untrusted advice before the guest runs.

**V12.4 No router and no coverage.** The lane verifies every record slot below 2^b, and the guest can read only those
verdicts, so there is nothing to route and nothing to cover. A guest that verifies one signature pays one LD. The
`MLDSA_VERIFY` opcode of V2 becomes optional syntax (a template that loads word j of U).

**V12.5 Parameters, W and the transcript.**

- **The program declares the lane.** The program key (J4.2) carries the lane the program uses, `ProgramKey::mldsa`
  = (set, b) (set 44 or 87, V13), from key generation's options or program.json's `mldsa_lane`. The key digest
  gains one framed part, `magnetar/jolt/mldsa-lane` ‖ set ‖ b, only then, so every other key keeps its digest. The
  lane verifies the 2^b records at the start of T; the rest of T is the guest's (the messages, V15). The key refuses
  (row V12) a declaration whose regions cannot hold it: 2^b records above s_T, b > `B_MAX`, or s_U < 8·2^b. The verifier fixes the program, so it requires the lane: without this a prover could drop the lane,
  or shrink b, and U would be plain untrusted advice holding any verdicts it likes. The statement carries no lane.
- **The lane is also a proof parameter.** `ProofParams::mldsa = Some((set, b))`, and the parameter-set identity
  (J4.1 item 8) gains the framed part `magnetar/jolt/mldsa-lane` ‖ set ‖ b, only with the lane, so a parameter set
  without it keeps its identity. Before the transcript (row V12) the verifier refuses a proof whose lane differs from
  the key's (`ProgramKey::mldsa_lane`, either side `None` included), trusted advice absent from the statement, and
  d_U absent or below b + 3. The frontend rejects a public lane that is not the parameter set's, and a lane without
  one. `B_MAX` (20 for ML-DSA-44, 19 for ML-DSA-87) is the lane's own bound; G's certified sizes bound b further (O5),
  and `committed_log` refuses a G too large for any row (J14.4).
- **The circuit is the verifier's.** The lane's public input is (set, b) alone. Its F2 circuit is the set's canonical
  build (`circuit::canonical` of the set's instance), never the caller's: neither the identity nor the transcript names the circuit, so a
  verifier handed another circuit (an empty one satisfies every W) would accept any verdict. The standalone
  `batch::verify` takes no circuit for the same reason.
- **W is G's component W.** It holds 2^(21+b) bits, with W(o ‖ j) = bit o of 64-bit word j (U's form), placed
  among G's components by size. W is committed with the trace before the main transcript forks the lane. The lane's
  sub-protocols therefore bind the constant label `W_IN_MAIN` where the standalone batch binds W's commitment bytes,
  because σ_V already depends on W's commitment.
- **The lane's transcript.** The lane forks from the main chain at the frontend's start, after the commitment
  exchange (G with W, and C_T's absorption): label `magnetar/piop/mldsa-lane/fork`, the bytes (set id, b), then σ_V. On its own
  instance it runs:
  1. the F2 lane, the Keccak GKR and the prime lane;
  2. grinding for loss 21 + 2b;
  3. ρ and ρ_ν;
  4. the prover's t and o;
  5. the digest label and δ_V, the lane's last draw, after which the verifier requires the end of the lane's string.
- **The join.** It comes after Shout and the Trees M join, before Mosaic. It labels the main chain, sends δ_V, and
  pushes under the pool tag `mldsa`:
  - the claim on U;
  - the six claims on W (F2, prime, Keccak out, Keccak in, then v_W at ρ and o at (y_out, ρ_c)), as claims on
    G's component W, each at a point of exactly 21 + b coordinates;
  - the slot claim on T.

  The order is the pool's, so it fixes the order of Mosaic's α coefficients.

  Mosaic reduces W's claims with G's, so W costs no opening of its own.
- **Concurrency.** The lane needs nothing of the main chain after σ_V, so the prover runs it beside the whole
  frontend.
- **The proof frame.** It gains the lane's section after the M lanes' (u64 LE length, then the string), exactly
  when the public input has the lane.
- **The statement.** The instance digest already binds C_T, the program key (with the set) and the parameter set
  (with set and b), so the lane needs no statement digest of its own.

**V12.6 Why a lane may claim a precommitted slot.** The fork draws σ_V after C_T is absorbed, so every lane point is
chosen after T is fixed; the join binds every lane message into the main chain before T's slot Mosaic draws its
coefficients. That is the same argument as for the lane's claims on G. The lane's claims enter the pool through
`Pool::push` under the tag `mldsa`; `Pool::splice`, which the M lanes use, still refuses slot claims.

**V12.7 Costs.** The guest's CPU rows per call: one LD per verdict it reads (V9's H2 needed about 476).

- **The proof** gains:
  - the lane section (the F2 lane, the Keccak GKR, the prime lane and the link: about 44 KB at b = 0 and 57 KB at
    b = 5);
  - seven coefficients of Mosaic's α and one of T's slot α;
  - G's growth by 2^(21+b) bits, at most one more Mosaic round per doubling of G.
- **The verifier**
  - no longer reads the signatures: it needs C_T's encoding, as for any trusted-advice proof;
  - spends about 17 ms on the lane (F2 8 ms, prime 7 ms, Keccak 1.4 ms, warm, 16 threads).
- **Measured on fibonacci with one record (WHIR):** NARG 388 KB, against 343 KB without the lane and 520 KB when W
  had its own opening.
- **Measured against `main`'s zkVM proving the ML-DSA ELF** (`docs/notes/mldsa-lane-vs-zkvm.md`, 2026-12-08,
  WHIR): at 32 signatures, witness + prove 1.19 s against 13.9 s, proof 420 against 489 KiB, peak RSS 0.90 against
  40.5 GB, verify 25 against 11 ms. The linked verify time is from the test binary with its vacuity probe turned off
  (`pcs::channel::VACUITY_PROBE`), which otherwise reruns every opening check per mutation.

**V12.8 Implementation** (`crates/magnetar/src/mldsa/link.rs`). Done. The production assembly
(`zkvm::prover::assemble`) builds trusted advice and the lane:
- `TrustedCommitment::new` commits T as its provider does (J10.5): C_T's encoding, T's carriers, and a fresh
  precommitment per proof (`TrustedCommitment::pre`). Where the verifier obtains C_T is outside the proof system.
- `Preprocessed::full_from_json` reads the program key's lane from `program.json` (`mldsa_lane`: 44 or 87);
  `Preprocessed::full_with` takes it directly.
- `Preprocessed::parts_trusted` puts C_T's digest in the statement and T in the advice part and the slots; when the
  key declares a lane it sets the parameter set's (set, b) from the key, computes the lane's witness from T's records
  (`LaneWitness::from_advice`), refuses untrusted advice whose first 2^b words are not those verdicts, and packs W into
  G.
- `inputs::guest_parts_trusted` does all three from a guest directory.

The linked fixture guests declare their set in `program.json` (written by the runner of
`tools/fixture-guests/mldsa-linked`), and the linked end-to-end tests and the benchmark go through this path. The
test helpers `add_trusted_advice` and `attach_lane` (`zkvm/prover/e2e.rs`) remain for the forgery tests, which build
parts the honest assembly refuses.

1. **Lane side.** `mldsa::link::{prove, verify}` on a lane transcript return the claims on W, T and U. A standalone
   test checks them against W̃, T̃ and Ũ computed directly.
2. **Frontend.** The fork and join (`mldsa_fork`, `mldsa_join` in `frontend.rs`), the lane section in the proof
   frame, b in `ProofParams`, the parameter-set identity and the statement.
3. **Layout.** G's component W (`zkvm::columns::Component::W`) and its packing.
4. **End to end.** Fibonacci with one record (WHIR, flock, and Akita behind `--ignored`), and the
   `mldsa-linked-<N>` guests (`tools/fixture-guests/mldsa-linked`), which read their verdicts from U and μ words
   from T.
5. **Ledger and census.** `ledger_mldsa.py --linked --census`, and the census tests of V12.9.

**V12.9 Tests.**

- **Rejections:**
  - a flipped T byte (wrong C_T);
  - a flipped verdict word in U, its high bits included;
  - another W;
  - a flipped byte of the lane's section;
  - the proof under a public input without the lane;
  - the lane outside the parameter set, or another b;
  - the lane dropped: a run proved without the lane, with a forged verdict in U, verifies under a statement that does
    not require the lane and is refused (row V12) under one that does;
  - a proof made with another circuit: the plumbing test's empty-circuit proof verifies against that circuit and is
    rejected by the public `batch::verify`;
  - a flipped bit in the record tail (the first byte after `STMT_OUT` and the last byte of the record) violates the
    circuit's `out` section.
- **Edge cases:**
  - a nonzero byte from `STMT_OUT` on in a record is refused before proving;
  - a record slot left zero gives verdict 0;
  - a guest reading word 2^b of U gets no guarantee (documented, not an error).
- **Census and statement.** Three tests pin the transcript and the statement:
  - `the_lane_transcript_is_the_ledgers_census`: the implemented lane verifier equals the ledger's sites draw by draw
    for b = 0, 1, 2 (elements, grinding, freshness, challenge set, round widths), and every squeeze run is within
    2^-128;
  - `the_linked_lane_changes_the_main_transcript_only_at_its_fork_and_join`: on the main transcript the lane adds
    only σ_V (loss 0), δ_V's words, and coefficients to Mosaic's α and T's slot α (loss 1 for any count);
  - `the_statement_binds_the_mldsa_lane`: the statement digest is J4.3's eight parts without the lane and nine with it,
    and differs between b values.

## V13. ML-DSA-87

**V13.1 One source, two instances.** The lane's sources read every constant from their instance's `params`
(`crates/magnetar/src/mldsa/params44.rs`, `params87.rs`) and compile once per set (`mldsa::v44`, `mldsa::v87`). The
instances share no circuit, label or layout: each sub-protocol's label names the set (`magnetar/mldsa87/…`), and the
fork binds (set id, b) (V12.5). `mldsa::lane` dispatches on `lane::Set` for the zkVM.

**V13.2 Constants and layout (ML-DSA-87).** k = 8, l = 7, τ = 60, γ₁ = 2^19, γ₂ = (q − 1)/32, β = 120, ω = 75, c̃ 64
bytes. pk 2592 bytes, σ 4627 bytes. Field widths: z 20 bits, w1′ 4 bits (W1_MOD = 16), u 5 bits, r0 + γ₂ − 1 19 bits.
The fixed streams are ML-DSA-44's: 5 SHAKE128 blocks per ExpandA entry, 2 SHAKE256 blocks for SampleInBall, so 56·5 +
2 + 9 = 291 permutations (the challenge hash absorbs 64 + 1024 bytes). Call layout: CALL_LOG = 22 (prime region
2^20 bits, Keccak in and out 2^20 each at 512 slots, the statement 2^16 bits at 3·2^20, then the F2 witness and
V14's filter columns at the top). The F2 witness fills the prime region's free bits first (209,920 above the prime
words' 838,656), then the space after the statement: 2^22 holds it only so (23 before V14).
Trusted-advice records are 8192 bytes (2^16 bits), so V12's identity uses STMT_LOG = 16. The ML-DSA-87 F2 circuit has
1,934,667 rows per call, padded to 2^21 (with V14's filter, V15's tr hash and V16's GKR instances). `B_MAX` = 39 − 20 = 19.

**V13.3 What changes in the relation.** Only widths and counts, with one exception in UseHint: W1_MOD = 16 = 2^4
does not fit w1′'s 4 bits, so both sides of w1′ + M·a + h·¬pos = u + M·b + h·pos are evaluated at u's width (5 bits)
before they are equated; the check w1′ < M is then vacuous (4 bits). `lane_use_hint_equals_fips_for_every_w` checks
the lanes' Decompose and UseHint against FIPS 204's for every w < q and h, for both sets.

**V13.4 Completeness.** The fixed streams only ever reject. ExpandA: 2^-132.4 per entry, so 2^-126.6 per key (56
entries; ML-DSA-44: 2^-128.4). SampleInBall: 264 index bytes for 60 swaps, negligible.

**V13.5 Ledger.** `ledger_mldsa.py --set 87` reads `params87.rs`. Every site and run meets 2^-128 per query for
b ≤ 19; the largest prime-lane range is 2^55.58 < p/2 (the families'); the census
(`ledger-mldsa87-census.json`) equals the live verifier's draws for b = 0, 1, 2.

**V13.6 Measured (WHIR rate 1/4, 16-core M4 Max, medians).** Baseline: `main`'s zkVM on the RustCrypto guest
`mldsa87-batch-N` (5.17 M RISC-V instructions, 7.39 M rows per signature). Linked: this lane.

| N | baseline witness + prove | linked witness + prove | verify baseline / linked | peak RSS baseline / linked |
|---:|---:|---:|---:|---:|
| 1 | 0.25 + 1.26 s | 0.35 + 0.33 s | 10 / 48 ms | 5.68 / 1.81 GB |
| 4 | 0.89 + 5.43 s | 0.37 + 0.53 s | 10 / 49 ms | 21.8 / 1.86 GB |
| 32 | about 130 GB: not run | 1.04 + 1.81 s | — / 48 ms | — / 3.08 GB |
| 128 | — | 3.92 + 4.86 s | — / 64 ms | — / 8.96 GB |

## V14. ExpandA by a filter sumcheck

**Status: implemented** (`crates/magnetar/src/mldsa/expand_filter.rs`; the rows in `circuit::expand_entry`). It
replaces V3 step 4's compaction network. The relation, the statement and
every other section are unchanged; the claim the lane certifies about Â is the same.

**V14.1 Why.** The network is most of the F2 witness: 30,934 bits per ExpandA entry, 77% of `expand_a`'s bits
(ML-DSA-44: 0.49 M of the circuit's 0.90 M F2 bits; ML-DSA-87: 1.73 M of 2.70 M), and about three quarters of its
rows. A grand-product or logUp permutation check would avoid it but costs too much under the per-query rule: its
challenge enters a polynomial of degree equal to the number of terms (2^20 and more over a batch), so that one site
would need 20 bits of grinding or more. The filter below keeps every loss below 32.

**V14.2 Notation.** Per call c (b coordinates) and ExpandA entry e = i·l + j < E = k·l (padded to 2^ε, ε = 4 for
ML-DSA-44, 6 for ML-DSA-87), the samples are n < 280 (V3.4). Flatten them per call as t = 280·e + n < 280·E, padded
to 2^τ_s (τ_s = 13 for ML-DSA-44, 14 for ML-DSA-87). sample_f(t) is bit f < 23 of sample n of entry e, a bit of a
Keccak output slot (slot 5e + ⌊n/56⌋, bit 24·(n mod 56) + f): a fixed injective map ψ(t, f) into the call's bits.
Â_f(e, m) is bit f of word e·256 + m of the prime lane's group Ah: a fixed injective map φ(e, m, f).

**V14.3 Committed columns** (F2 region, rows as today, every bit determined from the samples):
- acc(t) = [sample(t) < q], the comparator of V3.4, 0 for padding t ≥ 280·E;
- A(t), a 9-bit counter per entry: A = 0 at n = 0, A(t + 1) = A(t) + acc(t) within the entry (one increment row set),
  so A(t) is the number of accepted samples before n; 0 for padding;
- a(t) = acc(t)·¬A₈(t), one product: sample t is accepted with rank A(t) < 256;
- ok_e = bit 8 of the entry's final count A(280e + 279) + acc(280e + 279) (the count is at most 280 < 512), so
  ok_e = [at least 256 accepted]; expA_ok = AND over e < E of ok_e, a flag as today.

The rank bits A₀ … A₇ form one aligned block of 8 columns of 2^τ_s bits (3 selector coordinates), and a one aligned
column. Their padding is zero by rows. The rejection counter, its overflow bit and the network go away.

**V14.4 The identity.** For every c, e < E, m < 256, f < 23:

  Â_f(e, m) = Σ_{n < 280} a(280e + n) · [A₀..₇(280e + n) = m] · sample_f(280e + n)       (F)

**Lemma.** If the V14.3 rows hold, (F) holds for every m if and only if Â(e, m) is the m-th accepted sample of entry
e for every m < min(count_e, 256) and Â(e, m) = 0 for the rest. In particular, when ok_e = 1, (F) is exactly the
network's guarantee.
*Proof.* The rows determine acc, A and a from the samples (coverage, V10's structural test). A increases by one exactly
at accepted samples, so the accepted samples of rank below 256 have the distinct ranks 0, 1, …, min(count_e, 256) − 1,
and a selects exactly those. So for each m the sum in (F) has at most one nonzero term, the m-th accepted sample's,
and none for m ≥ count_e. Over K (characteristic 2) a sum with at most one nonzero term equals that term. ∎

When ok_e = 0 the call's out is 0 whatever Â is (V3 step 10), as today.

**V14.5 The protocol** (on the lane's transcript, after the Keccak GKR, before the prime lane; W is already bound).
1. **Point.** Grinding, then ζ = (ζ_m ∈ K^8, ζ_f ∈ K^5, ζ_e ∈ K^ε, ζ_c ∈ K^b). Let
   Δ(c, e, m, f) = Â_f − (the right side of (F)), and Δ = 0 for e ≥ E or f ≥ 23. The prover sends
   R = Σ_{c,e,m,f} eq(ζ_c, c)·eq(ζ_e, e)·eq(ζ_m, m)·eq(ζ_f, f)·Â_f(e, m) (c over all 2^b calls).
2. **Filter sumcheck** for R = Σ_{t,c} eq(ζ_c, c)·w_e(t)·a(t, c)·Π_{i<8} eq₁(ζ_{m,i}, A_i(t, c))·S(t, c), where
   eq₁(z, x) = z·x + (1 − z)(1 − x), w_e(t) = eq(ζ_e, ⌊t/280⌋) for t < 280·E and 0 above (public), and
   S(t, c) = Σ_f eq(ζ_f, f)·sample_f(t, c). τ_s + b rounds of degree 11 (w is multilinear: eq(ζ_e, ·) on t's
   variables times eq(ζ_c, ·) on the calls'). At the end, the point (r_t, r_c): the prover sends a~, A_0~ … A_7~ and S~ there; the verifier computes w_e~(r_t) in
   O(280·E) and checks the last round.
3. **Columns.** The verifier draws ξ ∈ K^3. Claims on W: the rank block at (r_t, ξ, its selector bits, r_c) with
   value Σ_i eq(ξ, i)·A_i~, and the a column at (r_t, its selector bits, r_c) with value a~.
4. **Gather sumchecks.** Two, each over its region's local coordinates, degree 2:
   - R = Σ_x Φ(x)·W~_prime(x, ζ_c) over the prime region (PRIME_LOG rounds), Φ(x) = eq(ζ_e, e)·eq(ζ_m, m)·eq(ζ_f, f)
     at x = φ(e, m, f) and 0 elsewhere; it ends at r_x, where the prover sends u₁ = W~_prime(r_x, ζ_c) and the
     verifier checks Φ~(r_x)·u₁, computing Φ~(r_x) in O(E·256·23);
   - S~ = Σ_x Ψ(x)·W~_keccak-out(x, r_c) over the Keccak output region (STATE_LOG + PERMS_LOG rounds),
     Ψ(x) = eq(r_t, t)·eq(ζ_f, f) at x = ψ(t, f); it ends at r_x′ with u₂ and Ψ~(r_x′) in O(280·E·23).
   Claims on W: u₁ at the prime region's point (r_x, ζ_c), u₂ at the output region's point (r_x′, r_c).

The four new W claims join the opening's list (standalone: from 5 to 9 claims) or, linked, the pool's claims on G's
component W (from 6 to 10; Mosaic's α gains four coefficients, loss still 1).

**V14.6 Soundness.** Fix W (bound before every draw here). Suppose (F) fails somewhere: Δ ≠ 0.
1. **Point.** Δ's multilinear extension in (ζ_c, ζ_e, ζ_m, ζ_f) is a nonzero polynomial of degree at most one in each
   of its b + ε + 13 variables, so Σ eq·Δ = 0 with probability at most (b + ε + 13)/|K|: loss b + ε + 13. Otherwise
   the true filter sum differs from R (R must equal the Â side, which step 4 enforces).
2. **Filter sumcheck.** A false sum survives a round of degree 11 with probability at most 11/|K|: loss 11 per
   round. Its last check uses the sent values; each is tied to W by step 3 or 4.
3. **Columns.** If a sent A_i~ is wrong, Σ eq(ξ, i)·(A_i~ − A_i(r_t, r_c)) = 0 with probability at most 3/|K| (the
   block's other selector values are zero columns by rows, V14.3): loss 3. Then a claim on W is false.
4. **Gather sumchecks.** If R (or S~) is not the Â side's (the samples') true sum, its gather starts from a false
   claim: loss 2 per round. A wrong u₁ or u₂ makes a claim on W false.
5. **Opening.** Every claim on W is the opening's (or, linked, Mosaic's) to refute, as for the other sub-protocols.

So on the extracted W, (F) holds, and with the lemma Â is the network's Â. Every site is preceded by a prover message
or a nonce (its own squeeze run), and grinds the least bits for its loss as the other K sites do (`grind_bits`):
the point 5 to 6 bits, the filter rounds 4, ξ 2, the gather rounds 1. `ledger_mldsa.py` has these sites (anchored
to the code); the census has them in order (`ledger-mldsa-census.json`, `ledger-mldsa87-census.json`), equal to the
live verifier's draws; and the lane's footprint on the main transcript has the four Mosaic coefficients (eleven in
all). The lane's single-run error without κ₀ moves from 2^-116.6 to 2^-116.5 at b = 0 (ML-DSA-44).

**V14.7 Coverage.** The rows still determine every F2 bit (`every_f2_bit_is_determined_by_the_rows`, both sets),
now including acc, A, a and ok; the padding columns are zero by rows. The filter adds no free witness.

**V14.8 Tests.** `expand_filter::tests`: the honest filter verifies and its four claims are W's (1 and 2 calls);
rejected, by a cheating prover sending either side's R: a flipped Â bit, Â shifted to select a rejected sample, Â
shifted to skip an accepted one, and a flipped sample bit that no row reads (bit 22 of a sample whose bit 21 is 0:
the comparator does not depend on it, so before V14 only the network read it).

**V14.9 Effect.** Measured: F2 bits per call (filter columns included) ML-DSA-44 0.90 M → 0.47 M, ML-DSA-87
2.70 M → 1.07 M; F2 rows 1,335,058 → 802,786 (2^21 → 2^20 padded) and 4,292,466 → 2,318,922 (2^23 → 2^22; 452,608
of them zero the 221 unused Keccak slots' inputs, so the Keccak follow-up would reach 2^21). Estimates:
- W's size per call: ML-DSA-44 stays 2^21 (its prime and Keccak regions already fill 2^20). ML-DSA-87 drops from 2^23
  to 2^22, with the F2 witness also in the prime region's free bits (V13.2): half of W, and one more doubling of b
  under G's certified sizes (O5). The prime lane's BitZ matrix is then W's prime region as committed
  (`prime::prove_with_region`), F2 bits included; the linear claim gives them weight 0.
- Proving: the F2 lane (about 20% of the lane's proving at N = 32) roughly halves, and the network's witness
  generation goes away; the Keccak GKR (the largest phase, 291 of 512 slots used for ML-DSA-87) is unchanged.
- Verifier: two short sumchecks and O(E·280·23) for the public weights, against the F2 lane's smaller row count.

## V15. The message: tr in the lane, μ in the guest

**V15.1 Why split.** μ = SHAKE256(tr ‖ M′, 64) with tr = SHAKE256(pk, 64) and, for an empty context string,
M′ = 0x00 ‖ 0x00 ‖ M (FIPS 204 Algorithm 3). tr has a fixed length per set, so the uniform circuit computes it at no
waste. M′ does not: a circuit absorbs a fixed number of blocks, so every call would pay for the largest admitted
message and longer ones would be refused. The guest hashes M′ instead and pays for each message's own length. A
context string is up to 255 more bytes in front of M, the same cost as a longer message; the lane does not change.

**V15.2 The lane.** The record holds tr at `STMT_TR` = `STMT_MU` + 64, before `STMT_OUT`. The circuit computes
SHAKE256(pk, 64) (TR_BLOCKS = PK_BYTES/136 + 1 permutations: 10 for ML-DSA-44, 20 for ML-DSA-87, after the
challenge hash's slots; 99 and 311 of 128 and 512 slots used) and a flag that the record's tr equals it, which joins
the final AND: out = 1 requires tr = SHAKE256(pk, 64). A flag rather than an equality keeps V3's totality: an all-zero
record slot (whose tr is not SHAKE256(0…)) still has verdict 0. The F2 circuit stays within 2^20 rows (ML-DSA-44)
and 2^22 (ML-DSA-87), so the ledger and census are unchanged.

**V15.3 The program key declares b.** T holds the 2^b records and then the guest's data, so b is no longer
s_T / record size: the key declares (set, b) (`program.json`: `"mldsa_lane": {"set": 44 or 87, "b": b}`; J14.1 Π8),
the key digest's lane part is `magnetar/jolt/mldsa-lane` ‖ set ‖ b, and the key check requires 2^b · record ≤ s_T,
b ≤ B_MAX and s_U ≥ 8 · 2^b.

**V15.4 The guest** (`tools/fixture-guests/mldsa-linked`). After the records, T holds a message area: per record an
entry at a multiple of 8, the u32 LE length L_j, six zero bytes, the L_j bytes of M_j, zeros to a multiple of 8. M_j
then starts at 2 mod 8, as it does in the hashed stream tr ‖ 0x00 ‖ 0x00 ‖ M_j (offset 66), so the guest moves it into
the 136-byte blocks of Jolt's Keccak absorb-permute inline a doubleword at a time, masking every byte outside
[64, 66 + L_j). For each record whose verdict word is 1 it computes SHAKE256(tr ‖ 0x00 ‖ 0x00 ‖ M_j, 64) and accepts
the record only if that equals the record's μ; the public output is (accepted count, digest of the accepted indices: x = 0, then x = x.rotate_left(5) ^ (j + 1) per accepted j), which has a fixed size for any batch. The guest panics on a
verdict word other than 0 or 1 and on an entry that overflows T.

**V15.5 Guarantee.** An accepted record j has a signature that FIPS 204's ML-DSA.Verify(pk_j, M_j, σ_j, ctx = "")
accepts: the lane proves Verify_internal(pk_j, μ_j, σ_j) and tr_j = SHAKE256(pk_j, 64), and the guest proves
μ_j = SHAKE256(tr_j ‖ 0x00 ‖ 0x00 ‖ M_j, 64), which is Algorithm 3's μ. The program key fixes the guest's code, so the
verifier knows this check runs. The guest's cost is about 3,600 trace rows per 136-byte block of tr ‖ M′ (about 21k
rows for a 668-byte message), and only for records the lane accepts.

## V16. The Keccak GKR in power-of-two instances

**V16.1 Why.** The data-parallel GKR runs over (slot, call) with a power of two of slots per call. ML-DSA-87 uses 311
permutations (V15), so one instance needs 512 slots: 39% empty, with GKR work, memory and 452,608 F2 rows (zeroing
the empty slots' inputs) spent on them. Measured at 128 calls (leopard, WHIR, lane inline): the GKR is 62% of the
prover's time and its tables are the proof's memory peak, 2.47 GB above the resident set.

**V16.2 Layout.** Each set's parameter file lists the instances `KECCAK_GKR` (first slot, log₂ slots), aligned blocks
that tile [0, `KECCAK_COVER`) ⊇ every used slot, and the zero blocks `KECCAK_ZERO`, aligned blocks that tile
[`KECCAK_COVER`, 2^PERMS_LOG). ML-DSA-87: instances (0, 8) and (256, 6), so 320 slots; zero blocks (320, 6) and
(384, 7). ML-DSA-44: one instance (0, 7), no zero blocks, and its transcript is unchanged. W's Keccak regions keep
their size and alignment, so W per call does not change.

**V16.3 Protocol.** The instances run in order on the lane's transcript, each the V4.1 GKR with log₂ slots in place of
PERMS_LOG, its label naming its first slot unless it is the whole region; each ends in its two claims on W (out, in)
at points restricted to its block. Then, with zero blocks, a label, grinding for the zero claims' loss, and one point
z ∈ K^(STATE_LOG + max log + b); each zero block of both regions is claimed 0 at z's restriction (its state and slot
coordinates, then the calls'). The claims join W's others (standalone opening or, linked, Mosaic's α: four more
claims for ML-DSA-87's second instance and its zero blocks).

**V16.4 Soundness.** Each instance is V4.1's GKR with fewer variables, so its terms are V4.1's with log₂ slots for
PERMS_LOG. A zero block holding a 1 anywhere (any call) has a nonzero multilinear extension in its STATE_LOG + log + b
variables, so its claim is false but with probability at most that over |K|; the site's loss is the sum over both
regions' blocks (`ledger_mldsa.py`), and the grinding meets 2^-128 per query. Unused slots below the cover keep their
zero rows and are Keccak-f(0) under the GKR. Every claim lands on W, so extraction is unchanged; the coverage test
counts the zero-claimed slots as determined.

**V16.5 Effect** (ML-DSA-87, 128 calls, leopard): GKR time 4.12 → 2.63 s, its memory above the resident set 2.47 →
1.23 GB (the larger instance has half the slots), the proof's peak 5.92 → 4.62 GB, prove 6.65 → 4.91 s; F2 rows
2,318,922 + V15's → 1,934,667 (2^22 → 2^21 padded; 18,432 zeroing rows instead of 452,608); the lane section +36 KiB
(82 → 118 KiB at b = 7). The single-run lane error without κ₀ moves 2^-116.37 → 2^-115.72 at b = 0.

## V17. The fixed-length message variant

**V17.1 Why.** The default variant (V15) leaves M′ to the guest, so any length works and each message costs its own
blocks, but the guest's Keccak inline commits about 0.7 M bits per permutation against 4,096 in the lane's GKR. For a
fixed message length the lane can hash M′ itself at a fixed cost; the benchmarks compare both variants at 512-byte
messages (the guest's built with `MSG_FIXED=1 MSG_BYTES=512`). Both variants stay; the program
key chooses.

**V17.2 Instances.** `mldsa::v44m` and `mldsa::v87m` are the lane sources compiled with `params44m.rs` /
`params87m.rs`: their set's file with `MSG_BYTES` = 512 and their own labels (`magnetar/mldsa44m512/…`); ML-DSA-44's
variant also has 8192-byte records (`STMT_LOG` = 16), since its 4096-byte record has about 236 spare bytes. The default
instances have `MSG_BYTES` = 0, which removes every V17 row, permutation and field. `lane::Set` has the four
instances; `Set::id` stays the FIPS byte (44, 87) and `Set::message_bytes` is 0 or 512.

**V17.3 Record and relation.** The record is pk ‖ σ ‖ μ ‖ tr ‖ M ‖ zeros, M at `STMT_MSG` = `STMT_TR` + 64 (`MSG_BYTES`
bytes; within 8192 bytes for both sets). The circuit adds MSG_BLOCKS = (66 + MSG_BYTES)/136 + 1 SHAKE256 permutations (5
for 512 bytes; 104 of 128 and 316 of 320 slots), after tr's, and a flag that the record's μ equals SHAKE256(tr ‖ 0x00
‖ 0x00 ‖ M, 64) over the record's tr and M; it joins the final AND. With V15's tr flag, out = 1 means σ passes FIPS
204's ML-DSA.Verify(pk, M, σ, ctx = "") for the record's own M. The Fiat–Shamir sites are the set's (the message adds
permutations and rows only), so the ledger reads the variant's own parameter file, checks it differs from its set's only in
`MSG_BYTES` and `STMT_LOG`, and writes its census (`ledger-mldsa44m-census.json`, `ledger-mldsa87m-census.json`).

**V17.4 Key and identity.** `program.json`: `"mldsa_lane": {"set": 44 or 87, "b": b, "message_bytes": 512}`. The lane's
digest bytes, in the key's part, the parameter-set identity and the fork label, are set ‖ b ‖ (message length, u16
LE) only when the length is nonzero, so default identities are unchanged.

**V17.5 Guest.** The linked guest built with `MSG_IN_LANE=512` reads each verdict with one load and accepts it as is:
no message area and no hashing. Tests: the variant's guests prove and verify under binary WHIR, flock and binary Akita;
a changed message byte turns that record's verdict to 0, U claiming the old verdict is refused, and with U holding the
lane's verdicts the proof verifies and counts one record fewer; the circuit refuses a changed message byte or message
hash output.

## Open questions

- **D1.** The reference semantics: a Jolt fork with `jolt-inlines/mldsa` (proposed), or a nullstar-only key.
- **O1 (Keccak commitment), done:** `keccak_gkr` commits only each permutation's input and output; V6.1 has the numbers. Original text: Committing every round's state costs 3.4 Mbit per call. A data-parallel GKR over the 24
  rounds (BitZ's GKR machinery is already there) would commit only the inputs and outputs, at the cost of a second
  proof shape in the F2 lane.
- **O2 (key sharing).** A key table with a Router from calls to keys would run ExpandA once per distinct pk.
- **O3 (external μ).** It keeps the message out of the uniform circuit. A fixed-length-message variant could compute
  tr and μ in the lane.
- **O4 (standalone statement).** The verifier reads the list (linear), or receives a commitment to it that an outer
  proof opens.
- **O5 (sizes).** In linked mode W sits in G, so G's certified sizes bound b. Once W dominates G, G holds
  2^(CALL_LOG + b + 1) bits; binary WHIR certifies slots up to 2^32 carriers (2^39 bits) and flock 2^31 (2^38), so
  b ≤ 17 for ML-DSA-44 and b ≤ 16 for ML-DSA-87 (CALL_LOG 22) under WHIR, below `B_MAX`. Prover memory binds earlier (about 16 MB
  per ML-DSA-44 signature and 56 MB per ML-DSA-87 signature at N = 128). Beyond: W in its own slots, or the batch
  split across proofs.
