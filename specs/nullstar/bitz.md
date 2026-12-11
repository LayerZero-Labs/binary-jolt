# BitZ for the M table

Status: research prototype, not admitted. This document specifies how the M extension ([rv64m.md](rv64m.md))
proves the M table's product relation: fpcheck design A over F_p, then BitZ Round 1 (BitZ, ePrint 2026/2141,
Construction 4.4 and Theorem 4.7). It also specifies the optional pair table (design C, M16) and the admitted trace
sizes (M17, M17′). Modules: `crates/magnetar/src/subprotocols/fpcheck/`, `crates/magnetar/src/subprotocols/bitz/`,
`mtable::product::{mul_prove, mul_verify}`.

It defines these sections of the M extension:
- **M9′**, the product relation (stage 5b of rv64m.md M11);
- **M11′, M12′, M13′, M14′**: its place in the claim flow, the parameter set (BitZ's profile r₁ and the method, and
  the t rule), its Fiat–Shamir sites and its tests.

The M table, its rows, the committed components and the layout of G (rv64m.md M4, M12), the definitions (M5),
M-Spartan (M6), the M Router with coverage (M7, M8), DL-M1, DL-M2 and Trees M (M10) are the M extension's. The
product relation adds no committed data and no PCS instance.

**M16 (design C)** adds an optional pair table for MUL/MULHU pairs on equal operands (one committed component,
P.T, and no new PCS row). Without a pair table (ℓ′ = 0) every stage is as below; the parameter-set identity frames
ℓ′ (0 then).

## M9′. The product relation (stage 5b)

**Relation.** For every row j of the M table (2^ℓ rows):

  A(j)·B(j) = LO(j) + 2^64·HI(j) over Z,

where A = Σ_{f<64} 2^f·a_f, and B, LO and HI likewise. Here a, b, lo, hi are the 64-bit z_M words of rv64m.md M5:
a, b, lo defined by DL-M2, hi by DL-M1. Padding rows hold a = b = lo = hi = 0.

**Binding (the premise of BitZ's κ₀).** BitZ's bit matrix is (a, b, lo, hi) of the canonical completion. Each of
these words is an F₂ function of committed bits and of Router columns (rv64m.md M5; E, Lemma B extended), so on the
extracted table it is a bit column.

The completion is a function of G and of the public statement. It contains no prover message sent after G's
commitment: the Router columns are functions of the committed τ and of the CPU completion, itself a function of
the committed trace. So the bit matrix rests on the same premise as every Schwartz–Zippel term of the frontend.
G's commitment is absorbed before the frontend's first challenge (README 5.9), so the matrix is fixed
before every challenge of this stage:
- β ‖ τ,
- ρ,
- the Round 1 seed that fixes q′.

Binding fixes the bit matrix, and absorption of µ′ fixes the discrepancy before the seed draw (Theorem 4.7: the bits
are fixed before q′ is sampled). For projection j, the fresh-stream estimate κ₀,j applies when D_j is independent of
its prime stream. On every fixed good public stream the estimate is (9/8)·κ₀,j for every D_j, including one chosen
using an earlier projection (M9′ step 3). No commitment is added for it. The stage's word claims are then discharged against the definitions by DL-M2 and DL-M1.

**Protocol.** Both parties run these steps on the frontend transcript, after M-Spartan's last message (its Z_b
values).
1. **Label.** Absorb `magnetar/m-mul/fpcheck-bitz/v1` ‖ t (u64 LE) ‖ s (u64 LE) ‖ 0x01 (Round 1), where
   - t is M12′'s t rule at 2^(ℓ + 8) bits and s = ℓ + 8 − t;
   - r₁ is a field of the parameter set (M12′); the verifier takes it from its own parameter set
     (`frontend::Public::bitz`), never from the proof or the environment;
   - the label binds t, s and the method into the transcript, and the parameter-set identity binds r₁.
2. **fpcheck v1, design A** (`fpcheck::design_a`), over F_p with p = 2^128 − 2^32 + 22537.
   - **System.** Two constraints of degree 2:
     - c₀ = A·B − L with L = LO + 2^64·HI;
     - c₁ = a₀·b₀ − lo₀, the parity row.

     Six inputs, in order: A, B, L, a₀, b₀, lo₀.
   - **Header.** Absorb the label `magnetar/fpcheck/v1` ‖ `/design-a` ‖ ℓ.
   - **Batching and point.** One site draws β₁ and τ ∈ F_p^ℓ.
   - **Rounds.** ℓ rounds of Σ_j eq(τ, j)·(c₀ + β₁c₁)(j) = 0, low variable first. Each round sends the
     coefficients (a₀, a₂, a₃) of its cubic s(X) = a₀ + a₁X + a₂X² + a₃X³ as F_p elements (16-byte canonical words;
     `fpcheck::prove`), grinds, and draws r_v ∈ F_p. The verifier recovers a₁ = claim − 2a₀ − a₂ − a₃ from
     s(0) + s(1) = claim (`fpcheck::prove::compressed_eval`) and continues with s(r_v).
   - **Final values.** The prover sends the six input values at r. The verifier checks eq(τ, r)·C(values)
     against the last round's claim.
3. **Combination.** Draw ρ₁, …, ρ₅ ∈ F_p (with ρ₀ = 1). This gives one linear claim on the 256·2^ℓ bits,
   Σ_{w,f} weight_w,f·bit~_w,f(r) = µ over F_p, where:
   - weight_a,f = ρ_A·2^f + [f = 0]·ρ_a₀, and b, lo likewise with their own ρ;
   - weight_hi,f = ρ_L·2^(64+f);
   - µ = Σ_k ρ_k·v_k (`fpcheck::combine`).
4. **BitZ, Round 1** (`bitz::prove` / `bitz::verify` with `Params::new(t, s, Method::Round1)`, q = p).
   - **Bit matrix** (`bitz::words::word_matrix([a, b, lo, hi], t)`): 2^t rows × 2^s columns.
     - Row index b = f + 64·w + 256·j_low; column c = j_high; j = j_low + 2^(t−8)·c.
     - Here f is the bit, w the word (a, b, lo, hi = 0..3) and j the M row.
   - **Claim** (`bitz::words::bit_claim`): u1[b] = weight_w,f·eq_p(r_low, j_low), u2[c] = eq_p(r_high, c), target µ.
   - **Steps, as in the BitZ core:**
     - µ′ (3 K elements), checked: µ′ ≤ the bound and µ′ ≡ µ (mod p);
     - the grinding of ⌈128 + log₂ κ₀⌉ bits, then the seed, which fixes q′ among the primes of [2^a, 2^(128−t));
     - the folds, 2^s K elements, each range-checked to [0, (q′ − 1)·2^t], with the reconstruction
       Σ u2·fold ≡ µ′ (mod q′);
     - ζ ∈ K^s (if s > 0);
     - the t GKR layers (degree-3 rounds, then (L, R) and β);
     - the t post-GKR rounds (degree 2), then bv = bits~(β ‖ α_c).
5. **Word values.**
   - **Split.** BitZ's point (β ‖ α_c) has t + s = ℓ + 8 coordinates. They split into:
     - the bit point f (the first 6);
     - the word selector σ (the next 2);
     - the M-row point r′ (the last ℓ: j_low, then j_high).
   - **Message.** The prover sends v_w = W̃_w(f ‖ r′) for w = a, b, lo, hi (4 K elements).
   - **Check.** The verifier checks Σ_w eq(σ, w)·v_w = bv.
   - **Output.** Four claims go to the pool, in this order: ã(f ‖ r′) = v_a, b̃ = v_b, lõ = v_lo (DL-M2) and
     h̃i = v_hi (DL-M1). These are the four words at **one bit point and one row point**.

DL-M1's γ follows the word values. It is therefore fresh.

### Soundness of M9′

Fix the extracted table and its completion. Suppose some row violates the relation. Then outside the
following error events, some output claim is false. Each false output claim is caught downstream by DL-M2/DL-M1.
The events are listed in transcript order:

1. **fpcheck** (design A's module documentation).
   - **Exactness modulo p.** On bit-valued words, h = A·B − L ∈ [−(2^128 − 1), (2^64 − 1)²].
     - The only nonzero multiple of p in that range is −p.
     - h = −p means L = A·B + p, and p is odd, so lo₀ = a₀·b₀ ⊕ 1 and c₁ = ±1 ≠ 0.
     - So a violated row has c₀ ≠ 0 or c₁ ≠ 0 modulo p. There is no fingerprinting error.
     - The parity row is load-bearing: without it the alias is accepted (the removed test
       `mul_stage_rejects_wrong_products` showed this).
   - **Losses.**
     - β ‖ τ: ℓ + 1 (Schwartz–Zippel in τ of degree ℓ, plus 1 for β).
     - Each round: 3 (s_v has degree 3).
   - **Output.** Six linear claims on the bits over F_p (in_k~(r) = v_k).
2. **Combination ρ.** Loss 1: Σ_k ρ_k·(v_k − in_k~(r)) vanishes for a wrong v_k with probability ≤ 1/p.
3. **BitZ Round 1** (BitZ Theorem 4.7, Lemma 4.3).
   - **Projection.** A wrong claim has µ′ ≠ Σ u1·u2·bits over Z. This includes µ′ chosen to be correct mod p. For a
     discrepancy D chosen independently of the prime stream it survives the projection to q′ with probability at
     most κ₀ = ⌊log₂ N/a⌋/L(a, 128 − t) + 2^-148, where:
     - N = 2^(1 + (t+s) + 256) bounds 2ℓ(p − 1)²;
     - P is the set of primes in [2^a, 2^(128−t)), and L(a, 128 − t) ≤ |P| is the Dusart lower bound that
       `round1_params` uses;
     - a is chosen to minimise κ₀ (`bitz::prime::round1_params`);
     - 2^-148 bounds the probability that Miller–Rabin accepts a composite q′ anywhere in the search. For an odd
       composite candidate n, at most (n − 1)/4 bases in 1, …, n − 1 are strong liars. Excluding the two trivial
       liars 1, n − 1 leaves a fraction at most 1/4 − 3/[2(n − 3)]. Reduction of a uniform 256-bit draw modulo
       n − 3 adds at most (n − 3)/2^256 to this probability. Since n < 2^120, each round still passes with
       probability at most 1/4. Thus 80 independent rounds and at most 2^12 candidates give 2^-148.

     **Assumptions.** q′ is sampled as fresh uniform odd candidates in [2^a, 2^(128−t)) from a SHA3-256 counter
     stream of the seed. It is uniform over P only if that stream is modelled as a random oracle, a second one
     besides the transcript sponge (classical XOF-ROM for both, as for the frontend). A search that finds no prime
     in 2^12 candidates (probability below 2^-140) makes the prover fail: it affects completeness only.
     **The stream fixed.** The stream depends on the seed alone, and µ′ is absorbed before the seed, so the difference
     D ≠ 0 is fixed when the seed is drawn, though it may depend on the stream. For a fixed D, the number of seeds whose
     search returns a prime divisor of D or accepts a composite, X_D, is binomial (distinct seeds query disjoint
     inputs). Put m = 2^128·κ₀. Since E X_D ≤ m, Chernoff gives Pr[X_D > (9/8)·m] ≤ exp[−m((9/8)·ln(9/8) − 1/8)].
     There are at most 2^296 positive discrepancy magnitudes and Σ_{t=8}^{23}(40 − t) = 392 shapes (8 ≤ t ≤ 23,
     t + s ≤ 39). Using m ≥ 42081, their union has probability at most 2^-151.06977 < 2^-151: this is ε_q, over the
     stream, charged once. On such a good stream a wrong µ′ survives on a set of seeds of measure at most (9/8)·κ₀,
     which the seed's grinding covers at every shape (at least 0.469 bits to spare, at t = 8 with 16 bits): neither
     the grinding nor κ₀ changes.
     **A fresh stream.** κ₀ bounds the survival probability for a D chosen independently of the stream; the reported
     interactive figures are these. Averaged over the stream, a prover that expanded h seeds before the draw gains at
     most ⌊log₂ N/a⌋·E[M]·2^-128 beyond κ₀, M the maximum load of h uniform balls in |P| bins (Pr[M ≥ 8] ≤
     h^8/(8!·|P|^7) < 2^-66 and E[M] < 8 for h ≤ 2^80, |P| ≥ L(a, 128 − t) ≥ 2^98.8): at most 2^-124 per projection.
     In the first-touch bound a projection's rate is taken per fixed good stream, 2^-b·(9/8)·κ₀ with b its seed's
     grinding; the reported interactive figures use κ₀.

     At t = 17: κ₀ = 2^-103.75, so the seed grinds 25 bits. At t = 16 (ℓ = 8): 2^-104.74, 24 bits.
   - **Exponent step.** The folds are range-checked to [0, (q′ − 1)·2^t]. Since (q′ − 1)·2^t < 2^128 − 1 = ord(g),
     the exponent equality is an equality over Z (eq. (45)). It adds no error.
   - **GKR** (BitZ Lemma 6.3).
     - ζ: loss s.
     - Each degree-3 round: loss 3, ground 2 bits.
     - Each β: loss 1.
   - **Post-GKR sumcheck.** Each degree-2 round: loss 2, ground 1 bit.
4. **Split.** No challenge and no loss. If bv is false, then since Σ_w eq(σ, w)·W̃_w(f ‖ r′) = bits~(f ‖ σ ‖ r′),
   some v_w is false.

**Per query (gated).** Every site of M9′ is preceded by a prover message or nonce, so each is its own squeeze run:
- **fpcheck sites** draw from F_p (|C| = p < 2^128). Each grinds the least b with p·2^b ≥ L·2^128: one bit more
  than over K when L is a power of two.
  - β ‖ τ: ℓ + 1 = 21 at ℓ = 20, so 5 bits.
  - Rounds: 2 bits.
  - ρ: 1 bit.
- **BitZ sites** draw from K. The ledger's exported seed rates are the fresh-stream figures κ₀·2^-grind: κ₀·2^-25 ≤
  2^-128 at t = 17, and ≤ 2^-128 at every t. On a fixed good prime stream the seed's first-touch weight is 9/8 of
  that, 2^-grind·(9/8)·κ₀ with grind = ⌈128 + log₂ κ₀⌉ the shipped grinding, and it is still ≤ 2^-128 at every
  shape, the tightest (t, s) = (8, 8) at 2^-128.469 (the ledger asserts 9·L ≤ 8·2^grind for L = ⌈2^128·κ₀⌉). The
  fresh-stream interactive contribution is κ₀.
- **Every run has rate ≤ 2^-128.** The ledger (`docs/security/artifacts/ledger_bitz.py`; `docs/security/artifacts/ledger_rv64imac.py` with the t rule) checks this
  exactly (L·2^128 ≤ |C|·2^b).

**Single copy (reported, not gated).** The interactive error includes κ₀:
- κ₀ + ΣL/2^128, with ΣL without κ₀ (M13′);
- at n = 22, ℓ = 20 in the RV64IMAC protocol: 2^-103.75 + 4450·2^-128 = 2^-103.75.

So the single-copy frontend error is dominated by the Round 1 projection. The per-query target (every squeeze run at
≤ 2^-128, grinding counted), which gates, holds. Method 2 (BitZ Remark A.1, M18) removes κ₀ and its grinding; it is
implemented as an opt-in profile and not selected.

## M11′. Stage order and claim flow

Stage 5b of the M extension (rv64m.md M11) is M9′:
- it takes the M table's word columns;
- it produces DL-M2 (a, b, lo) and DL-M1 (hi) claims, at one point.

The Mosaic list is the M extension's (87 + n claims for the full operation set in the RV64IMAC protocol).

## M12′. Parameter set, separator, proof size and verifier cost

**Parameter-set identity.** After ℓ the parameter set holds ℓ′ (M16) and BitZ's profile; its full field list and tag
are the protocol's (for the RV64IMAC protocol, rv64imac.md C8, framed under `magnetar/rv64imac/parameter-set`;
`statement::ParameterSet::identity`). The BitZ profile is encoded as r₁ (u64 LE) ‖ method (one byte: Round 1 = 1;
Method 2 = 2, M18). It is part of the verifier's trusted `Public`, like (n, L, ℓ):
- r₁ ∈ [12, 20] with Round 1 or Method 2 (M18) is admitted (`bitz::Profile::check`, `Profile::R1_RANGE`). Anything else is a parameter
  error for the prover and the verifier, never a panic.
  - t ≥ 8 keeps whole M rows in every column.
  - T_MAX = 23 bounds the verifier's 2^t row images and the seed's grinding.
  - The shape's size t + s = ℓ + 8 does not depend on r₁: ℓ ≤ n − 1 bounds it.
- The ledger (`docs/security/artifacts/ledger_rv64imac.py`, `docs/security/artifacts/ledger-rv64imac.json`) checks the per-query target (≥ 128 bits per squeeze run,
  grinding counted) at every site for every
  admitted r₁ with the t rule, every nonempty operation-set class, 9 ≤ n ≤ 32 and 1 ≤ ℓ ≤ n − 1, and with a pair
  table (M16) for the full set and {MUL, MULHU}, 9 ≤ n ≤ 32, L_MIN ≤ ℓ ≤ n − 1 and L_MIN ≤ ℓ′ ≤ n: 215,171,004 squeeze
  runs, none above 2^-128. κ₀ depends on ℓ only through log₂ N; at (n, ℓ) = (22, 20):
  - r₁ = 12: κ₀ = 2^-108.69, 20 grinding bits;
  - r₁ = 17: κ₀ = 2^-103.75, 25 grinding bits (below);
  - r₁ = 20: κ₀ = 2^-100.79, 28 grinding bits.
- The selected profile is r₁ = 17, Round 1 (`bitz::Profile::SHIPPED`). The census, the proof sizes and the single-copy
  figures below are for it. Another admitted r₁ makes another parameter set. Benchmarks may select one with
  `MAGNETAR_BITZ_R1` (in `e2e_bench` only, for both its prover and its verifier).

**The t rule.** Every BitZ instance of the M stages takes

  t = clamp(log₂ bits − 13, r₁, 23), at most log₂ bits

(`bitz::Profile::t_for`, with `Profile::S_MAX` = 13 and `Profile::T_MAX` = 23): M9′ at 2^(ℓ + 8) bits, the single
table with a pair table at min(t, max(8, ℓ)) (M16.2), and the pair stage at 2^(ℓ′ + 7) bits (M16.2). So the folds,
and with them the stage's proof, stay bounded as the M table grows.
- r₁ is the least t from 2^r₁ bits on (below, t = log₂ bits). Up to 2^(r₁ + 13) bits (2^30 at r₁ = 17: ℓ ≤ 22,
  ℓ′ ≤ 23) the rule is min(r₁, log₂ bits). Up to n = 24 it is above r₁ only at ℓ = 23 and ℓ′ = 24 (2^31 bits, t = 18).
  In the implemented range (n ≤ 30, `pcs::N_MAX`, M17′) it also reaches ℓ = 24 … 29 and ℓ′ = 25 … 30 (2^32 … 2^37
  bits, t = 19 … 23).
- Above 2^30 bits t grows by one per doubling and s stays 13, up to 2^36 bits (t = 23); beyond, t stays 23 and the
  folds grow again (s = 16 at the end of the ledger's range, 2^39 bits).
- S_MAX and T_MAX are protocol constants, not fields of the parameter set: the profile's encoding (r₁ ‖ method) and
  the admitted r₁ ∈ [12, 20] carry no more, and the labels (M9′ step 1, M16.2) bind t and s.
- κ₀ and the seed's grinding at the rule's shapes (`round1_params(t, t + 13)`; q′ among the primes of
  [2^a, 2^(128 − t))):

  | t | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | bits | 2^30 | 2^31 | 2^32 | 2^33 | 2^34 | 2^35 | 2^36 |
  | κ₀ | 2^-103.75 | 2^-102.77 | 2^-101.78 | 2^-100.79 | 2^-99.80 | 2^-98.81 | 2^-97.82 |
  | seed grinding (bits) | 25 | 26 | 27 | 28 | 29 | 30 | 31 |

- The per-query target holds at every site (`docs/security/artifacts/ledger_rv64imac.py`: every admitted r₁ with the rule, so t up to 23, for
  9 ≤ n ≤ 32). The single-copy frontend error follows κ₀ (M13′): 2^-98.81 at t = 22 (bignum-mul's pair table at
  n = 30), 2^-97.82 at t = 23 (divrem's table at n = 30). t = 23 holds from 2^36 bits on (ℓ ≥ 28 or ℓ′ ≥ 29), so
  from n = 29. A layout with a pair table runs two Round 1 projections (the single table's and the pair table's),
  so its single-copy error carries both κ₀: the worst admitted layout's single-copy error is 2^-97.81 at n = 28
  ((ℓ, ℓ′) = (27, 28), two projections at t = 22), 2^-96.82 at n = 29 ((28, 29)) and 2^-96.81 at n = 30 ((29, 30),
  two projections at t = 23; M17′); with one table at t = 23 (ℓ = 29 without pairs, or ℓ′ = 30 with ℓ = 8) it is
  2^-97.81. Grinding cannot change κ₀: κ₀ is the interactive error of one Round 1
  projection, and more grinding bits lower only the per-query rate κ₀·2^-grind (M13′). At (t, s) = (23, 13) and
  (23, 14), the fresh-stream exponents round to −97.82 and −97.81, respectively. With a cap of 22 the worst
  deployed-size exponent would round to −98.81 per projection and −97.81 for two, for proof size: about 128 KiB
  more at 2^36 bits (2^14 folds of 16 bytes
  instead of 2^13) and 256 KiB more at 2^37. The selected cap is T_MAX = 23.
- Proof size (the stage's K words, formula below; the instance that grows: bignum-mul's pair table at 2^(n+5) bits,
  divrem's table at 2^(n+6) bits):

  | n | bignum-mul ℓ′ = n − 2: t, s | words | divrem ℓ = n − 2: t, s | words |
  | ---: | --- | ---: | --- | ---: |
  | 25 | 17, 13 | 9,412 | 18, 13 | 9,508 |
  | 26 | 18, 13 | 9,509 | 19, 13 | 9,608 |
  | 27 | 19, 13 | 9,609 | 20, 13 | 9,711 |
  | 28 | 20, 13 | 9,712 | 21, 13 | 9,817 |
  | 29 | 21, 13 | 9,818 | 22, 13 | 9,926 |
  | 30 | 22, 13 | 9,927 | 23, 13 | 10,038 |

  So the stage stays near 150–160 KB: 2^13 folds (128 KB), plus a GKR of 3·(t(t − 1)/2 + 13t) + 2t words that grows
  from 18 KB at t = 17 to 27 KB at t = 23.

**Domain separator.** R 8 item 1's: `magnetar/rv64imac/1` in the RV64IMAC protocol (rv64imac.md C8), `magnetar/jolt/3`
under the Jolt-compatible parameter set ([jolt.md](jolt.md)). The program-image, public-memory, circuit-manifest
and M-circuit digests keep their own tags (among them `magnetar/rv64m/circuit-manifests` and
`magnetar/rv64m/m-circuit`): their inputs and encodings do not depend on the separator.

**Proof size.** The stage sends these K-sized words (16 bytes each) for 2^ℓ rows, with the t rule's (t, s):
- fpcheck: 3ℓ + 6;
- BitZ:
  - µ′: 3;
  - the folds: 2^s;
  - GKR: 3·(t(t − 1)/2 + t·s) + 2t;
  - post-GKR: 2t + 1;
- the word values: 4.

Grinding nonces add a few bytes per site.

| (n, ℓ) | t, s | M9′ elements |
| --- | --- | ---: |
| (22, 20) bignum-mul 28800 | 17, 11 | 3,159 |
| (23, 21) divrem 104000 | 17, 12 | 5,261 |
| (24, 22) bignum-mul 115000 | 17, 13 | 9,411 |

The folds dominate: 2^s·16 bytes, i.e. 128 KB at s = 13.

**Verifier cost.** Besides its sumchecks, the verifier computes 2^t row images and 2^s fold images (fixed-base
exponentiations in K), builds the 2^t-entry row weights of the claim, and reads the 2^s folds: O(2^s + 2^t) work.
Under the t rule the folds are at most 2^13 up to 2^36 bits and the row images at most 2^23 (8,388,608) for each
instance. Per row the verifier forms the claim's row weight u1[b] = w_f·eq_p(r_low, j) (one Montgomery product),
reduces it mod q′, exponentiates and accumulates eq(α, b)·eq(β, b)·(A_b + 1) into w̃(β). The implementation:
- reduces mod q′ with a floating-point estimate of the quotient (q′ ≥ 2^89, so the quotient of a 128-bit value is
  below 2^40 and the estimate is off by at most one; `bitz::arith::RemQ`);
- exponentiates with 12-bit windows, ⌈bits(q′)/12⌉ table entries per row: 9 for t ≥ 20 (q′ < 2^108), 9 or 10 for
  t = 17..19 (10 when q′ ≥ 2^108, so mostly 10), 11 for a 128-bit exponent (Method 2, the folds), multiplied as a
  balanced tree, four rows at a time (`bitz::expo::Comb::pow4`: one VPCLMULQDQ product per tree node on x86 with
  AVX-512 VPCLMULQDQ, selected at compile time; elsewhere a portable path, lane by lane);
- computes the row images inside the post-GKR check and never stores them: eq(α, ·)·eq(β, ·) is a product of two
  tables of 2^⌈t/2⌉ and 2^⌊t/2⌋ entries, and each block's sum is accumulated unreduced
  (`bitz::reduce::image_sum`).

## M13′. Fiat–Shamir sites

The product relation's sites (M9′), in the M extension's site list (rv64m.md M13):

| Stage | Site | Loss | b | set |
| --- | --- | --- | --- | --- |
| fpcheck | β₁ ‖ τ (ℓ + 1 elements) | ℓ + 1 | least b with p·2^b ≥ L·2^128 | F_p |
| fpcheck | rounds (ℓ), degree 3 | 3 | 2 | F_p |
| fpcheck | ρ₁..ρ₅ | 1 | 1 | F_p |
| BitZ | Round 1 seed (q′) | 2^128·κ₀, fresh stream (t = 17: 2^24.25; 9/8 of it on a good stream, M9′) | ⌈128 + log₂ κ₀⌉ (t = 17: 25) | K |
| BitZ | ζ (s elements, if s > 0) | s | ⌈log₂ s⌉ | K |
| BitZ | GKR layer level = t − 1 .. 0: t − level − 1 + s rounds, then β | 3; 1 | 2; 0 | K |
| BitZ | post-GKR rounds (t) | 2 | 1 | K |
| DL-M1 | γ (5 claims): fresh (the word values precede it) | 1 | 0 | K |

The fpcheck and BitZ sites transcribe the provers' grinding rules: `fpcheck/prove.rs` (`g_tau`, `g_round`) and
`fpcheck::g_rho` (design A, with the combination), and `bitz/mod.rs`, `bitz/gkr.rs`, `bitz/reduce.rs` (`G_ROUND`,
`G_BETA`, `G_POST`, Round 1).

**Squeeze runs.** Every site of M9′ is its own run, and DL-M1's γ is fresh. The totals of the M extension in the
RV64IMAC protocol are **22** multi-site runs for 17 ≤ n ≤ 32 and **21** for 9 ≤ n ≤ 16 (16 for P = 0).

**ΣL (without κ₀).** M9′ contributes, for the full operation set:
- fpcheck: 4ℓ + 2;
- BitZ: Λ(t, s) = s + 3·(t(t − 1)/2 + t·s) + 3t.

The frontend's closed forms in the RV64IMAC protocol (rv64imac.md C7), for 17 ≤ n ≤ 32:
- for 9 ≤ ℓ ≤ min(n − 1, 22) (t = 17, s = ℓ − 9): **103n + 81ℓ + 562 + 2·[ℓ ≥ n − 4]**;
- for every 1 ≤ ℓ ≤ n − 1: 103n + 29ℓ + 571 + Λ(t, s) + 2·[ℓ ≥ n − 4] at the t rule's shape.

An operation set without a division has ΣL − 4, and P = 0 has 103n + 428. At n = 22, ℓ = 20 ΣL = 4450. κ₀ is
reported apart (2^-103.75 at t = 17). The ledger enumerates and checks every site, every run and these totals
(`docs/security/artifacts/ledger_bitz.py` and `docs/security/artifacts/ledger-bitz.json` for the product relation's sites, `docs/security/artifacts/ledger_rv64imac.py`
and `docs/security/artifacts/ledger-rv64imac.json` for the totals). `crates/magnetar/tests/fs_census_rv64imac.rs` checked the
implemented verifier against it site by site; it was removed with the raw RV64IMAC proof path. For guest ELFs,
`crates/magnetar/tests/fs_census_jolt.rs` records the implemented frontend verifier draw by draw against the Jolt
census (`docs/security/artifacts/ledger-jolt-census.json`, whose M and BitZ sites `ledger_jolt.py` asserts are this
ledger's, apart from their transcript instance) on honest frontend proofs of every census case with n ≥ 17
([J13.3](jolt/J13-fs.md), J16); the n = 12 cases and every other configuration are checked on the ledger's data alone.

## M14′. Test obligations

The product relation's tests. Most of the tests named here, those of `src/madv.rs` and most of the handoff and
transcript tests, have been removed; each item still records what its test checked, and the tests that remain are
marked.
- **Stage, honest** (`madv::mul_stage_proves_the_word_claims`). Proofs verify at the default r₁ and at r₁ = 12.
  The four word claims share one point and equal the words' bit extensions there.
- **Wrong products** (`mul_stage_rejects_wrong_products`).
  - A flipped bit in a, b, lo or hi on one row (bits 0 and 37) is rejected.
  - The p-alias L = A·B + p is rejected with the parity row, and accepted when both sides drop the row.
  - Binius64's Mersenne alias (A·B = 0, lo = hi = 2^64 − 1) is rejected.
- **Forged messages** (`mul_stage_rejects_forged_folds_and_word_claims`).
  - A tampered fold is rejected.
  - A forged word value is rejected.
  - Word values forged along the selector's kernel pass the stage. They are false claims, which the end-to-end test
    shows the DL layers reject.
- **End to end** (`madv::product_forgeries_are_rejected`, `product_relation_forgeries_are_rejected`).
  - MUL's wrong lo, MULHU's wrong hi and swapped lo/hi are rejected, and so are the p-alias (accepted without the
    parity row) and the selector-kernel forgery.
  - M-stage byte flips are rejected.
- **Census.** `crates/magnetar/tests/fs_census_rv64imac.rs` checked the defaults and `FS_CENSUS_NL` against the ledger,
  and checked `docs/security/artifacts/ledger-bitz.json`; it was removed with the raw RV64IMAC proof path (M13′).
- **Handoff and transcript tests** (`bitz::profile_tests`, which now keeps only the r₁ test and the t rule's
  test at ℓ = 23, [RV64IMAC](rv64imac.md) C9).
  - The fpcheck → ρ → BitZ handoff. Final values that keep C pass fpcheck's own check, so BitZ gets a false
    combined claim:
    - the honest µ′ is rejected at the residue check;
    - µ′ moved by δ ≡ µ − µ_Z (mod p) is rejected at the fold reconstruction;
    - with a fold also patched modulo q′, it is rejected at the GKR;
    - a zero fold sent as 2^128 − 1, with µ′ moved to match, is rejected by the fold range check only. Without
      that check the stage accepts it. (The test uses b = 0, so that moving A alone keeps fpcheck's final check
      and lets the cheater choose the claim's error before ρ; in general the error is ρ-dependent and the alias
      needs a subset of zero folds found after q′, which the range check also excludes.)
  - Truncations at every message and nonce boundary of [m.begin, m.end) and flips of every nonce byte there,
    including the seed nonce, are errors, never panics.
  - r₁ is in the parameter set: a proof at r₁ = 12 is rejected at 17, and under an unspecified profile the stage
    verifier rejects and the stage prover refuses, without a panic (`t3_r1_is_part_of_the_parameter_set`,
    remaining).
  - The proof-of-work hook engages after challenges and at full rate (a removed test). It falls back to the
    sequential scan on an in-range failing nonce (`crates/magnetar/tests/pow_hook_fallback.rs`, remaining).
- **Arch tests.** The rv64m suite (`crates/magnetar/tests/rv64m.rs`, `MAGNETAR_REQUIRE_ACT=1`), removed with the raw
  RV64IMAC proof path.

## M16. Design C: the pair table

Modules: `mtable::pairs` (the table), `mtable::product::{pair_prove, pair_verify}` (the stage), the M Router over two tables
(`mtable::router::router_with_dlb_*`, `RouterTables`), `columns::GLayout::new`, `circuit::Circuit::pair_table`.

### M16.1 Parameters, table and layout

- **ℓ′.** The parameters become (n, L, ℓ, ℓ′, P). ℓ′ = 0 (`mtable::NO_TABLE`) means no pair table. Otherwise
  L_MIN ≤ ℓ′ ≤ n, P holds MUL and MULHU, and ℓ ≠ 0 (`Public::check`). The verifier takes ℓ′ from the public
  parameters, like ℓ.
- **Binding.** ℓ′ is part of the parameter-set identity (M12′: ℓ′ (u64 LE, 0 without a pair table) after ℓ;
  `statement::ParameterSet`), so the statement binds it before the commitment and every challenge; the pair stage's
  label repeats it. ℓ′ also fixes the layout and so N, which the PCS geometry carries.
- **The table.** 2^ℓ′ slots in two halves of 2^(ℓ′−1). Slot j < 2^(ℓ′−1) is the MUL of pair row j and slot
  j + 2^(ℓ′−1) its MULHU: the pair bit is the top slot bit. Slot j points at a cycle τ′(j).
- **Committed: τ′ only.** Component P.T holds τ′(j) in 32 bit columns per slot (`Circuit::pair_table`, block
  `p.T`), 32·2^ℓ′ bits. It is placed by the layout rule of rv64m.md M12 (sizes descending; ties CPU, M, P.T; PI last;
  `GLayout::new`). Its claims have ℓ′ row variables. τ′(j) is the low n bits of the column word: the pair
  table's tree reads bits 0 … n − 1 only (`mtable::router::pair_tau_bits`), and unlike M.T (the M table's row m.tau_zero,
  rv64m.md M6) no row constrains bits n … 31, so they carry no meaning (an extractor reads τ′ mod 2^n).
- **Virtual blocks.** The M Router's sources read at τ′, as for the single table: PX = rv2 (x, ports swapped on M
  rows as in rv64m.md M2), PY = rv1, PW = wv and PK = rom3 at the cycle's fetch (the 16-bit `mop` one-hot), each over
  the 2^ℓ′ slots.
- **The single table** is the M table (with M9′) for every M cycle the pair table does not hold.
- **Honest prover** (`mtable::pairs::choose`). It pairs each MUL with the earliest unmatched MULHU of the same
  (rv1, rv2) and vice versa, in cycle order (`mtable::pairs::find_pairs`), and drops the pair with the latest MUL if
  their number m is odd. The choice below needs only m, the sum over the operand keys of min(#MUL, #MULHU) made even
  (`mtable::pairs::count_pairs`); the pairs are matched only for a run that takes the table. It builds no pair table
  below 64 pairs or when the paired cycles are under half of the M cycles (4m < count). Otherwise ℓ′ is the least with
  2^(ℓ′−1) ≥ m, at least L_MIN (and at most n), and ℓ is the single table's for the count − 2m singles (`choose_l`, at
  least L_MIN). It pairs only when the committed M bits strictly decrease, 32·2^ℓ′ + 416·2^ℓ < 416·2^ℓ0 with ℓ0 the
  single table's ℓ for all count M cycles; otherwise it proves at (ℓ0, 0). (The frontend of `specs/nullstar/jolt/`
  commits R and C1..C4 on a 2^ℓ_g-row prefix of the single table, J10.2, so its rule compares
  32·2^ℓ′ + 96·2^ℓ < 96·2^ℓ0, its jolt.md J2.3.) With a pair table it fills the 2^(ℓ′−1) − m
  padding rows of each half with copies of pair 0. That number is even. In the Jolt frontend a run without M cycles
  never reaches this choice: it takes no M table, ℓ = ℓ′ = 0, for every P (jolt.md J2.3).
- **Layout.** At n = 24, ℓ = 8, ℓ′ = 22 (with the RV64IMAC protocol's 232 bits per cycle):
  232·2^24 + 32·2^22 + 416·2^8 + 1024 < 2^32, so n_G = 32 and N = 2^25 (without a pair table, ℓ = 22: n_G = 33,
  N = 2^26). In general 32·2^ℓ′ + 416·2^ℓ < 2^(n+8) − 232·2^n − 1024 keeps n_G = n + 8, and n_G ≤ n + 9 always
  (232 + 32 + 208 < 512). So N ∈ {2^(n+1), 2^(n+2)}, as without a pair table; the PCS rows are those of M17 and M17′.
  **No PCS row, SIS instance or catalog entry is added.**

### M16.2 The single table's product; the pair stage (after M9′, before DL-M1)

**The single table's BitZ shape.** With a pair table, M9′ on the single table uses t = min(t_rule, max(8, ℓ)) and
s = ℓ + 8 − t (`mtable::product::table_bitz_params` with `pairs`; t_rule M12′'s t at 2^(ℓ + 8) bits; the label carries t and s): at least
8 column variables while t < r₁. The seed then grinds about t + 8 bits instead of ℓ + 16: 16 bits at ℓ = 8
(κ₀ = 2^-112.64) against 24, for 2^8 folds (4 KB). From ℓ = r₁ on it is M9′'s shape. Without a pair table M9′ is as
in M9′.

**The pair stage.**

Both parties, with a pair table, after M9′'s word values:
1. **Label.** Absorb `magnetar/m-pair/fpcheck-bitz/v1` ‖ ℓ′ ‖ t ‖ s (u64 LE) ‖ 0x01, with t M12′'s t rule at
   2^(ℓ′ + 7) bits and s = ℓ′ + 7 − t (`mtable::product::pair_bitz_params`).
2. **Words.** On the 2^(ℓ′−1) pair rows: X = PX and Y = PY on the low half, W_lo = PW on the low half (the MUL's rd),
   W_hi = PW on the high half (the MULHU's rd).
3. **Product.** M9′'s steps 2–4 (fpcheck design A with the parity row, ρ, BitZ Round 1) on (X, Y, W_lo, W_hi) at
   ℓ′ − 1 row variables, with one change: BitZ's post-GKR rounds grind 2 bits (`Params::post_grind`).
4. **Word values.** As M9′ step 5: v_x, v_y, v_lo, v_hi at (f ‖ r), r the ℓ′ − 1 row coordinates of BitZ's point,
   checked by Σ_w eq(σ, w)·v_w = bv.
5. **β.** Grind 1 bit and draw β ∈ K. Four claims go to the pool, at the row point r ‖ β of the pair table (ρ_k =
   f[..4]):
   - PX(f, r ‖ β) = v_x and PY(f, r ‖ β) = v_y;
   - PW(f, r ‖ β) = (1 + β)·v_lo + β·v_hi;
   - PK(ρ_k, r ‖ β) = (1 + β)·eq(ρ_k, MUL) + β·eq(ρ_k, MULHU).

DL-M1's γ follows β with no message: one squeeze run of loss 2 at 1 bit.

### M16.3 The single table's row merge; the M Router, coverage and Trees M over two tables

- **Row merge** (after DL-M2, with a pair table and ℓ ≤ n − 3; `mtable::row_merge::should_merge`, `merge_rows_prove`). The single
  table's Router claims B̃_i(ρ_i, r_i) = v_i (blocks MX, MY, MW, MCc, MK; the row points of M-Spartan, DL-M1 and DL-M2)
  go to one row point:
  1. draw γ ∈ K^k (k claims; DL-M2's last κ precedes it with no message, one squeeze run of loss 4 + 1 at 3 bits);
  2. ℓ rounds of degree 2 (1 bit each) of Σ_j Σ_i γ_i eq(r_i, j)·g_i(j) = Σ_i γ_i v_i over the single table's rows,
     with g_i(j) = B̃_i(ρ_i, j) = Σ_f eq(ρ_i, f)·B_i,f(τ(j)) (bit f of the source block at cycle τ(j));
  3. the prover sends v*_i = g̃_i(r*) at the rounds' point r*; the verifier checks Σ_i γ_i eq(r_i, r*)·v*_i against the
     last round's claim; the claims B̃_i(ρ_i, r*) = v*_i replace the k claims, in order.

  The single table then gives the Router one row point instead of three, at the cost of ℓ rounds on 2^ℓ rows.
  **Size rule.** The merge's prover work is linear in the single table's rows and it saves two Router row points
  over the cycles, so it runs only while ℓ ≤ n − 3. The rule is a function of (n, ℓ, ℓ′), which the parameter-set
  identity carries; both parties apply it.

- **Router claims.** The routed list (rv64m.md M7) gains PX, PY, PW, PK (`mtable::router::ROUTED`). The Router's γ batches
  them with the single table's claims and mcov (4 more elements). Each claim is at a row point of its own table: ℓ row
  variables for the single table, ℓ′ for the pair table.
- **t phase.** H(t) = Σ over both tables Σ_j weight(j)·[τ_table(j) = t], each routed row point with weight
  eq(r, j) in its table. The coverage pair (rv64m.md M8) sums the slots of **both** tables, with its constant
  γ_c·eq(r_u, r_t) on every slot. The joint rounds with DL-B have the same number and degree.
- **Coverage.** mcov(t) is the parity of the slots of both tables pointing at t (`build`: the XOR of the two
  tables' parities); CPU Spartan's row `m.cover`, g_m·(1 ⊕ mcov) = 0 (rv64m.md M3 item 5), is unchanged.
- **e_p.** After DL-B's κ_4, the prover sends e_p = Σ_j W_p(j)·eq(r_t, τ′(j)), the pair table's part of the t
  phase's final value e_t (W_p the pair table's row weight). The single table's weighted address claim has value
  e_t − e_p, the pair table's e_p.
- **Trees M.** The single table's tree (rv64m.md M10), then the pair table's on the n low bits of P.T with row
  weight W_p at its root (`tree::prove_weighted` on `Circuit::pair_table`). Its n leaf claims join Mosaic (87 + 2n
  claims for the full set in the RV64IMAC protocol).

### M16.4 Soundness

Fix the extracted G (CPU, single table, P.T) and the completion. The pair blocks PX, PY, PW, PK are F₂ functions
of committed bits and Router columns (as M9′'s words), so they are fixed before every challenge of the frontend.
Suppose an M cycle is computed wrongly. Outside the events below, some claim that reaches a later stage is false
and is caught there (rv64m.md, M9′).

1. **Coverage (padding parity).** CPU Spartan checks g_m·(1 ⊕ mcov) = 0 (`m.cover`), and the Router (with coverage
   folded in) checks that mcov is the parity of the slots of both tables at every cycle. So every cycle with
   g_m = 1 (a normal cycle of an M instruction with rd ≠ x0) has an odd number of slots, at least one, in the single
   table or in the pair table. Cycles with g_m = 0 are unconstrained by coverage: a slot there is still checked by
   its table's relations (2–4), so it only adds constraints on that cycle. Honest padding copies pair 0 an even
   number of times, so it keeps pair 0's parity; duplicates of any slot are harmless as long as the parity is
   right, because every slot is checked. The coverage error is the Router's (rv64m.md M8; one more table changes no
   degree and no loss).
2. **Kinds.** PK on the low half is e_MUL and on the high half e_MULHU (as polynomials, item 5). k is rom3 at the
   cycle's fetch, the instruction's 16-bit `mop` one-hot. So every low slot points at a cycle whose instruction is
   MUL and every high slot at one whose instruction is MULHU; a cycle of any other instruction fails. A slot at a
   non-normal cycle (or rd = x0) of a MUL or MULHU passes the kind check but has g_m = 0, so it covers nothing
   and only adds the pair relations on that cycle's values.
3. **Operands.** PX and PY agree on the two halves (item 5): x(j) = x(j + 2^(ℓ′−1)) and y likewise, so both cycles
   of a pair row have the same (rv1, rv2).
4. **Product.** fpcheck and BitZ (M9′'s argument, exact modulo p with the parity row) prove
   X·Y = W_lo + 2^64·W_hi on every pair row, with X, Y the operands of the MUL slot (= the MULHU's by 3), W_lo the
   MUL's rd and W_hi the MULHU's rd. So the MUL's rd is the low half and the MULHU's the high half of the unsigned
   product of the same operands: both cycles are right. BitZ's matrix is (X, Y, W_lo, W_hi) of the completion,
   fixed before its seed (Theorem 4.7's premise, as in M9′).
5. **The 2-to-1 reduction and the point checks.** The word values bind v_x = X̃(f, r), v_y, v_lo, v_hi to BitZ's
   claim (split check). Write D_x = PX(·, ·‖1) − PX(·, ·‖0), D_y likewise, D_k0 = PK(·, ·‖0) − eq(·, MUL) and
   D_k1 = PK(·, ·‖1) − eq(·, MULHU): fixed multilinear polynomials of (f, r) (D_k of the first 4 coordinates of f).
   - **β (loss 1).** Each of the four claims is (1 + β)·a₀ + β·a₁ = (1 + β)·c₀ + β·c₁ with (a₀, a₁) the true values
     at r ‖ 0 and r ‖ 1, fixed before β. If some pair (a₀, a₁) ≠ (c₀, c₁), that claim is a nonzero polynomial of
     degree 1 in β and holds for at most one β: the bad set for the false pair alone has size ≤ 1, so the union
     over the four claims is not needed. Exact by multilinearity in the pair bit.
   - **The point (loss +1 per coordinate).** Given item 5's claims at r ‖ 0 and r ‖ 1, D_x(f, r) = D_y(f, r) =
     D_k0(ρ_k, r) = D_k1(ρ_k, r) = 0. Combine D(σ, f, r) = Σ_i eq(σ, i)·D_i over the four i (σ the word selector of
     BitZ's point): D is multilinear, fixed, and zero at BitZ's point (σ, f, r). If some D_i ≢ 0, D ≢ 0, and
     round by round each coordinate of the point zeroes the restricted polynomial with probability ≤ 1/|K|. The
     point's coordinates are drawn by BitZ's t post-GKR rounds (f, σ and the low t − 8 bits of r) and layer 0's s
     column rounds (the high s bits of r, α_c). So those rounds carry loss 2 + 1 = 3 (ground 2 bits instead of 1)
     and 3 + 1 = 4 (within their 2 bits); no other site changes.
6. **The row merge.** g_i is a fixed function of the extracted G (τ and the source blocks), and
   g̃_i(r_i) = B̃_i(ρ_i, r_i) by multilinearity in the row variables. If some v_i is false, Σ_i γ_i v_i is false
   outside loss 1 (γ); each degree-2 round then keeps a false claim outside loss 2; at the end, the verifier's check
   holds only if some v*_i ≠ g̃_i(r*) (a false output claim, caught by the Router). The merged claims are at a row
   point drawn after the extracted G, as the Router's own premise requires.
7. **The two-table Router and e_p.** The t phase proves the batched claim on Σ over both tables; a false routed
   claim (or false coverage) makes e_t false outside the Router's losses (rv64m.md M7; the t phase's degree is the
   same). e_p is a message: if e_t is false, e_t − e_p or e_p is false, and the tree of that table rejects (the
   weighted root's argument, rv64m.md M7, per table). No challenge, no loss; e_p makes Trees M's first γ fresh.
8. **Binding of ℓ′** (M16.1): absorbed before the first challenge, so the prover cannot pick ℓ′ after a challenge.

**Per query.** Every new site is within 2^-128 (`docs/security/artifacts/ledger_bitz.py`, exact): the pair fpcheck (F_p), the pair BitZ (seed: the fresh-stream κ₀
at the t rule's t, M12′; 25 bits at t = 17; 9/8 of it on a fixed good stream, M9′), the rounds above, β's run (loss 2, 1 bit), the pair tree's sites (Trees
M's sites at ℓ′ row variables).

### M16.5 Fiat–Shamir sites and totals

Sites with a pair table:

| Stage | Site | Loss | b | set |
| --- | --- | --- | --- | --- |
| pair fpcheck | β₁ ‖ τ (ℓ′ elements) | ℓ′ | least b with p·2^b ≥ L·2^128 | F_p |
| pair fpcheck | rounds (ℓ′ − 1), degree 3; ρ₁..ρ₅ | 3; 1 | 2; 1 | F_p |
| pair BitZ | seed, ζ, GKR layers t − 1 .. 1, betas | as M9′ | as M9′ | K |
| pair BitZ | GKR layer 0: column rounds (s) | 4 | 2 | K |
| pair BitZ | post-GKR rounds (t) | 3 | 2 | K |
| pair stage | β, then DL-M1's γ in its run | 1 + 1 | 1 | K |
| row merge | γ (k: the single table's Router claims; in DL-M2's last κ run), then ℓ rounds of degree 2 | 1; 2 | 0; 1 | K |
| DL-B + Router | γ: 4 more elements (PX, PY, PW, PK) | 1 | 0 | K |
| Trees M | first γ: fresh (e_p precedes it) | 1 | 0 | K |
| Trees M pair | tree D = 2^⌈log₂ n⌉ on ℓ′ rows (as Trees M) | 1, 3, 1 | 0, 2, 1 | K |
| Mosaic | α: n more elements; rounds n_G of the layout with P.T | 1; 2 | 0; 1 | K |

**Runs.** Against the M extension without a pair table: −1 (κ_4 and Trees M's γ), +1 (β and DL-M1's γ), +1 (DL-M2's
last κ and the row merge's γ), + ⌈log₂ n⌉ − 1 (the pair tree): **27** multi-site runs for 17 ≤ n ≤ 32 and **25** for
9 ≤ n ≤ 16, one fewer without the row merge (ℓ > n − 3).

**ΣL (without the κ₀'s).** The pair stage adds fpcheck's 4ℓ′ − 2, BitZ's 2s + 3·(t(t − 1)/2 + t·s) + 4t and β's 1:
**57ℓ′ − 55** at t = 17 (10 ≤ ℓ′ ≤ 23 under the shipped profile: the pair table's 2^(ℓ′ + 7) bits reach the t rule's
t = 18 at ℓ′ = 24, M12′, where the pair stage adds 1354, not 1313; from there BitZ's term is taken at the t rule's
shape, as the ledger's `pair_loss(ℓ′, TRule)` does). The pair tree adds 40 + 15ℓ′ (D = 32) and the row merge 1 + 2ℓ
(while ℓ ≤ n − 3). For 17 ≤ n ≤ 32, ℓ ≤ n − 3 and 10 ≤ ℓ′ ≤ 23: **ΣL = ΣL_M9′(n, ℓ) − 2·[ℓ ≥ n − 4] + 2·(n_G − n − 8) + 72ℓ′ + 2ℓ − 14**
(2ℓ + 1 less for ℓ > n − 3), n_G of the layout with P.T and ΣL_M9′'s BitZ term s + 3·(t(t − 1)/2 + t·s) + 3t taken at
the single table's shape (100 less at ℓ = 8, none from ℓ = 17 on). At bignum-mul 115000's shape (n = 24, ℓ = 8,
ℓ′ = 22, P = {MUL, MULHU}), with both seeds (t = 8 and 17), the single-copy interactive error is 2^-103.75. The ledger
checks every site and run for P ∈ {full set, {MUL, MULHU}}, 9 ≤ n ≤ 32, L_MIN ≤ ℓ ≤ n − 1, L_MIN ≤ ℓ′ ≤ n, and the
closed form, at r₁ = 17 and at every admitted r₁ ∈ [12, 20] with the t rule, every run within 2^-128 per query
(`docs/security/artifacts/ledger_bitz.py`; `docs/security/artifacts/ledger_rv64imac.py` with the t rule); `docs/security/artifacts/ledger-bitz.json` lists
bignum-mul's shape for n = 17..24 (`pairs`) and two census configurations with pairs;
`crates/magnetar/tests/fs_census_rv64imac.rs` checked the implemented verifier against both, site by site; it was
removed with the raw RV64IMAC proof path.

### M16.6 Proof size

The pair stage sends M9′'s elements at ℓ′ − 1 rows (fpcheck 3(ℓ′ − 1) + 6, BitZ µ′ 3, the folds 2^s, GKR, post-GKR,
the word values 4) and e_p: 5,262 elements at ℓ′ = 22 (s = 12), against 9,411 for M9′ alone at ℓ = 22 (s = 13). The
single table at ℓ = 8 (t = 8, s = 8) sends 602, its 2^8 folds included (t = 16, s = 0: 463). The row merge sends
2ℓ + k, the pair tree a tree's messages at ℓ′ rows; Mosaic's opening shrinks with N.

**Verifier cost.** With a pair table the verifier runs a second BitZ (M12′'s verifier cost, at 2^(ℓ′−1) rows). Under
the t rule (M12′) each instance keeps t ≤ 23 and s ≤ 13 up to 2^36 bits, so the two compute at most 2^24 row images
and 2^14 fold images there. The single table's shape keeps s ≥ 8 (2^8 fold images) while t < r₁.

### M16.7 Test obligations

The `madv` tests and the census test named in this list have been removed; each of their items records what its
test checked. The pair matching and the honest prover's choice of (ℓ, ℓ′) are `mtable::pairs` (`find_pairs`,
`count_pairs`, `choose` / `choose_with` and `split`), tested by `find_pairs_is_the_sequential_rule`,
`find_pairs_at_scale`, `find_pairs_hand_cases`, `choose_thresholds_and_the_cost_rule`,
`the_prefix_follows_the_general_singles` and `split_covers_each_m_cycle_once`.
`mtable::product::tests::paired_products_from_guest_cycles_roundtrip` runs the pair stage (`pair_prove`,
`pair_verify`) on MUL and MULHU guest cycles at ℓ′ = L_MIN. End to end, `zkvm::prover::assemble::pair_tests` proves
and verifies paired proofs (`paired_proofs_verify_on_both_sides_of_the_row_merge`), rejects forged pair witnesses
(`forged_pair_witnesses_are_rejected`), checks that the pair count `choose` takes without matching is the matcher's on
the corpus guests (`the_pair_count_is_the_matchers_on_the_guests`), and checks that the stored and the streamed
producers give the same witness (`paired_witness_is_the_same_stored_and_streamed`,
`split_witness_is_the_same_stored_and_streamed`).

- **Table** (`mtable::pairs::tests`): matching, layout and parity, ℓ′ choice.
- **Honest** (`madv::pair_table_honest_runs_are_accepted`): pairs with single operations, permuted pair rows and
  extra padding copies of even multiplicity, for the programs' own op sets and the full set.
- **Forgeries** (`madv::pair_table_forgeries_are_rejected`), each keeping the other relations true where it can, and
  each asserting the check that rejects it (`madv::rejected`; the trees' rejections name their tree, `frontend`):
  - a pair with different operands whose product holds (MUL(2, 3), MULHU(1, 6)): the operand claims;
  - a MULHU paired with the wrong MUL, with the products holding (both MULHUs 0) and failing;
  - an M operation in neither table, with mcov the tables' parity (Spartan) and honest (the Router's coverage);
  - a MUL paired with a non-M cycle: the kind claim;
  - slot coverage: a missing slot, a duplicated slot and padding of odd multiplicity, each with mcov the tables'
    parity and honest;
  - a low-half slot pointing at a MULHU, with the product failing (fpcheck) and holding (pair (5, 0): the kinds).
- **Forged messages and results** (`madv::pair_stage_forged_messages_and_results_are_rejected`): the pair word
  values along BitZ's selector kernel, e_p + 1, a paired MULHU with a wrong result, a paired MUL with a bit flipped,
  and the p-alias on a pair (rejected with the parity row, accepted without it: the row is load-bearing).
- **Row merge** (`madv::pair_table_forgeries_are_rejected`): a forged value at the merged point is rejected.
- **Proof bytes** (`madv::pair_stage_byte_flips_and_truncations_are_rejected`): flips of every `MADV_STRIDE`-th byte
  of the M block (the pair stage with its nonces, the row merge) and of DL-B with the Router (e_p) and both trees
  are rejected or change the final claim; the proof cut anywhere there is rejected.
- **Census** (`crates/magnetar/tests/fs_census_rv64imac.rs`, removed with the raw RV64IMAC proof path): {MUL, MULHU}
  at (12, 8, ℓ′ = 10) and the full set at (12, 11, ℓ′ = 9), `FS_CENSUS_NL` with an ℓ′ field, and
  `docs/security/artifacts/ledger-bitz.json`'s census.
- **Without pairs** (ℓ′ = 0): every stage is M9′'s and the rest of the M extension's; ℓ′ = 0 is framed in the
  parameter-set identity.

## M17. Admitted trace sizes

**Rule.** n is admitted when every layout of n has a certified, pinned PCS row for its carrier count
N = 2^(n_G − 7) (rv64m.md M12, M16 above): `pcs::N_MAX` = LOG_MAX − 2, so n ≤ 30 (M17′). The rows are `pcs::PINS`,
contiguous from 2^18 and generated by `crates/magnetar/tools/gen_pcs_pins.py` from the binary's own derivation
(`e2e_bench --pins`, `--verifier-pins` and the planned catalogs), so `pcs::LOG_MAX` is the last row.
`pcs::log_carriers_with` rejects a layout whose N has no row before any key is derived. A row is added only with its
certification: every SIS instance of the planned row at ≥ 169 modeled quantum bits and every PCS Fiat–Shamir site at
≤ 2^-128 per query with grinding counted. The certified rows are `docs/security/artifacts/certified-rows.json`, which
`docs/security/artifacts/certified_rows.py` generates from that evidence (each row's catalog, its SHA-256 and the plan
digest the evidence prices). The pin generator pins exactly those rows
and refuses any other, whatever rows the derivation lists, and `pcs::tests::pins_are_the_certified_rows` checks every
pin against them (row and plan digests recomputed from the certified catalog file). Both re-derive the manifest from
the committed evidence files with `certified_rows.py`'s assertions (`docs/security/artifacts/pcs_sites_base.json`,
`docs/security/artifacts/base/sis-summary.json`, `docs/security/artifacts/large-rows/pcs_sites_large.json`: every PCS site at its target, every SIS instance ≥ 169.07 modeled quantum bits, the large
rows' Fiat–Shamir runs ≥ 128 bits per query and binding instance > 169 quantum and ≥ 128 classical bits; the catalog
SHA-256s) and refuse a manifest that differs. So a row whose evidence lacks it, or fails a threshold, is neither
pinned nor accepted by `cargo test`, and the range cannot outgrow the committed evidence. The evidence files
themselves (the SIS estimates, the site pricing) come from the scripts that write them; the test reads their
recorded figures and does not recompute them.

**Rows up to 2^28.** The single-block `wide-c-v1` rows are 2^18 … 2^26 and 2^27, 2^28 (C = 1024, m = 32768 and 65536
ring rows). Every layout at n ≤ 26 has a row (N ≤ 2^(n+2) ≤ 2^28). A layout fits n_G = n + 8 when its G, placed as
M16 places it, fits 2^(n+8) bits: 232·2^n + 416·2^ℓ + 32·2^ℓ′ + 1024 ≤ 2^(n+8), where the 416·2^ℓ term is present only
with an M table (8 ≤ ℓ ≤ n − 1) and the 32·2^ℓ′ term only with a pair table (8 ≤ ℓ′ ≤ n). (The frontend of
`specs/nullstar/jolt/` commits R and C1..C4 on a 2^ℓ_g-row prefix of the single table and has its own budget,
J10.2.) At n = 27 that is:
- no M operations (ℓ = 0);
- without a pair table, 8 ≤ ℓ ≤ n − 5 = 22;
- with a pair table, 8 ≤ ℓ ≤ 21 with ℓ′ ≤ n − 1 = 26, and ℓ = 22 with ℓ′ ≤ 25 (bignum-mul's ℓ = 8, ℓ′ = n − 2 among
  them).

Every other layout of n = 27 (ℓ ≥ 23, divrem's ℓ = n − 2 among them; ℓ′ = n; (ℓ, ℓ′) = (22, 26)) needs 2^29 carriers,
a block row (M17′).

The pinned rows (`src/pcs/pins.rs`, generated): 2^27 row `d89565fd…1406`, plan `baa7bd62…ee6a`, catalog `71b52d23…0217`,
verifier-setup pin `ac40e30f…a89c`; 2^28 row `7c4fe6c8…ed33`, plan `128ebf02…1694`, catalog `2b7092a6…d59d`,
verifier-setup pin `9f8554b3…e375` (2^26: row `dedf41b4…2d88`, plan `429ccbef…861f`, catalog `0fb8366e…aeb8`,
verifier-setup pin `b7771523…48f2`). Akita admits 2^27 and 2^28 carriers only for the identity their evidence covers,
Magnetar's: `binary-claim` on `wide-c-v1`, one P128 polynomial with a word claim, no prime planes, no ordinary group,
padded-stride lanes; every other identity fails closed above 2^26.

**Security up to 2^28.** The rows 2^18 … 2^26 have their SIS instances (46 at 2^26, 39 used, every one at ≥ 169.07
modeled quantum bits; `docs/security/artifacts/base/sis-summary.json`) and their PCS sites (`docs/security/artifacts/pcs_sites_base.json`;
at 2^26, 554 sites, interactive error 2^-115.93). The 2^27 and 2^28 rows
have every SIS instance proven at ≥ 169 modeled quantum bits and ≥ 128 classical bits (exact minima 169.335 at 2^27,
the binding instance of all three rows, and 171.455 at 2^26 and 2^28) and every Fiat–Shamir run ≥ 128 bits per query
(`docs/security/artifacts/large-rows/`: catalogs, probe and exact probe); `docs/security/artifacts/large-rows/pcs_sites_large.py`
rebuilds the site ledger with the same site model as the rows up to 2^26 (its 2^26 entry equals theirs): 575 sites
at 2^27 (interactive error 2^-115.84) and 665 at 2^28 (2^-115.43), every one ≤ 2^-128 per query with grinding.
`docs/security/artifacts/ledger_bitz.py` (and `docs/security/artifacts/ledger_rv64imac.py`) checks every frontend site and squeeze run for
n = 9..32 (every ℓ, every op-set class, and design C for every
ℓ, ℓ′), so the frontend side of every n ≤ 32 is checked; `docs/security/artifacts/ledger_bitz_large.py` and
`docs/security/artifacts/ledger_rv64imac_large.py` add the combined figures from n = 25 on: every admitted shape
has all runs within 2^-128 per query; in the RV64IMAC protocol the single-copy error is 2^-115.17, 2^-115.09 and
2^-114.82 for an image without M operations at n = 25, 26, 27. The M shapes follow κ₀ at the t rule's shapes (M12′):
bignum-mul's (n, 8, ℓ′ = n − 2) at n = 25, 26, 27 (its pair stage at t = 17, 18, 19) has 2^-103.75, 2^-102.76 and
2^-101.78, and divrem's (n, n − 2) at n = 24, 25, 26 (t = 17, 18, 19) 2^-103.75, 2^-102.77 and 2^-101.78. The rule
moves BitZ's shape in 217 admitted full-set configurations of 25 ≤ n ≤ 27 (t = 18 … 20), and in each only BitZ's own
sites change (`docs/security/artifacts/ledger_rv64imac_large.py`, `check_t_rule`).

**Identity.** The parameter-set identity frames n; no tag or separator depends on the PCS row.

## M17′. Block rows to 2^32 carriers, n ≤ 30

**Block rows.** Above 2^28 carriers Akita applies block-diagonal A: each column's m = N/(4C) ring rows are split into
G = m/m_A blocks of m_A = min(m, 65536) rows and the same rank-3 q24 A is applied to every block. Up to 2^28 a column
is one block; at 2^29 … 2^32, G = 2, 4, 8, 16 (C = 1024). Only the evidenced block widths have a descriptor (the
descriptor's encoding binds m_A), and only for Magnetar's identity.

**Rule.** `pcs::N_MAX` = LOG_MAX − 2: n is admitted when every layout of n has a row (N ≤ 2^(n+2)), so every layout of
an admitted n has one. The rows are 2^18 … 2^26, the single-block rows 2^27 and 2^28 (M17) and the block rows
2^29 … 2^32, so n ∈ {17, …, 30}. n = 31 is not admitted, although its M-light layouts would fit 2^32: the target is
2^30 cycles. The frontend's 32-bit indices hold at n ≤ 30: every u32 cycle, row or access-position index is below 2^n
(or 2^ℓ, 2^ℓ′ ≤ 2^n), the u64 packings keep both halves below 2^32, the register Twist's 3 accesses per cycle total
3·2^30 < 2^32 and are never stored as one count. The first 32-bit limits are asserts, not wraps, beyond n ≤ 30:
n ≤ 31 for the u32 positions (`AddrGroups::new`, `tree.rs`, fails at n = 32) and n ≤ 32 for τ (`circuit.rs`,
`tree.rs`, `mtable/router.rs`, and the u32 cycle indices, fail at n = 33). At n = 30 the M-light layouts (no M operations,
ℓ ≤ n − 5, bignum-mul's design C shape) take 2^31 carriers and the M-heavy ones (divrem's ℓ = n − 2) 2^32. At n = 27
the layouts that need 2^29 carriers (M17) take a block row.

**Rows.** `src/pcs/pins.rs` (generated by `gen_pcs_pins.py` from `e2e_bench --pins` / `--verifier-pins`) has the rows up
to 2^28 and the four block rows; the catalogs the binary plans for them equal Akita's evidence catalogs byte for byte:

| N | G | row | grinding plan | catalog sha256 | verifier-setup pin |
|---|---:|---|---|---|---|
| 2^29 | 2 | `52fdd607…4e48` | `df55dd8d…64b9` | `9923ea39…240d` | `69885405…f872` |
| 2^30 | 4 | `37f844df…0fab` | `3eb70f0b…7a77` | `45977468…829e` | `b969579f…5451` |
| 2^31 | 8 | `207d125f…6343` | `7a5e5d7f…e553` | `3b4908bc…eaa2` | `e8a7ae59…af69` |
| 2^32 | 16 | `db2d6dec…d65e` | `b0770075…1d9c` | `eb3fb218…7774` | `c5ab9db5…fb2e` |

`docs/security/artifacts/certified_rows.py` takes the block rows from `docs/security/artifacts/block-rows/pcs_sites_block.json` (a row has
at most one large evidence set); `pcs::tests::pins_are_the_certified_rows` re-derives the manifest the same way, so the range still cannot
outgrow the committed evidence. Both trust the derived site ledgers (`docs/security/artifacts/block-rows/pcs_sites_block.json`, and
`docs/security/artifacts/large-rows/pcs_sites_large.json`): they assert on the ledger's recorded figures, not on the probe tables
it is built from, and `cargo test` does not re-run `docs/security/artifacts/block-rows/pcs_sites_block.py`. The ledgers
regenerate byte for byte from the probe tables (`docs/security/artifacts/block-rows/pcs_sites_block.py`,
`docs/security/artifacts/large-rows/pcs_sites_large.py`), so a hand-edited ledger is caught only by that regeneration.

**Security.** Akita's argument for the block rows: binding reduces to A per block with the same norm (Lemma A: a
nonzero kernel vector of diag(A, …, A) has a nonzero block in A's kernel), so the q24 Module-SIS instance is unchanged
(rank 3, width m_A, radius 1,506,960; 212.80 bits exact at every width); extraction keeps the flat combiner over C
coordinates because the blocks share the column challenges (Lemma B), so the extraction debit C/|S46| = 2^-126.30 and
the column work g = 2 are unchanged; the A-identity projection has one independent row entry per A owner and A row, so
its error stays q^-7 for any G, and 2 UJ < P with thirteen-byte projections (UJ < 2^99 at 2^32); the parity carry
takes 11 digits at 2^29 … 2^31 and 12 at 2^32 (every malicious no-wrap bound below P); root B binds the image digits
of all blocks at width 243 C G (497,664 … 3,981,312, P128 rank 2: 323.30 … 248.31 bits exact), below the generated
rank-two cutoff 106,021,444 beyond which Akita fails closed; D stays at width 2592. The evidence (`docs/security/artifacts/block-rows/`): the four planned
catalogs, every SIS instance proven ≥ 169 modeled quantum and ≥ 128.188 classical bits, the binding instance 169.335
exact (level-1 setup-prefix A) at 2^29 … 2^31 and 171.985 (level-1 shared D) at 2^32, every Fiat–Shamir run ≥ 128
bits per query. `docs/security/artifacts/block-rows/pcs_sites_block.py` prices the sites with
`docs/security/artifacts/large-rows/pcs_sites_large.py`'s model (blocks change none of the three unplanned root sites): 584, 587, 593 and 685 sites, all ≤ 2^-128 per query with grinding, interactive error 2^-115.54, 2^-115.46,
2^-115.65, 2^-115.35. The frontend side is checked for n ≤ 32 as before; `docs/security/artifacts/ledger_rv64imac_large.py`
(`docs/security/artifacts/ledger-rv64imac-large.json`) lists the combined figures for 25 ≤ n ≤ 30:
every admitted shape has all runs within 2^-128 per query; in the RV64IMAC protocol the single-copy error is
2^-114.87, 2^-114.81 and 2^-114.90 without M operations at n = 28, 29, 30; bignum-mul's (n, 8, ℓ′ = n − 2) at t = 20,
21, 22 has 2^-100.79, 2^-99.80, 2^-98.81, divrem's (n, n − 2) at t = 21, 22, 23 has 2^-99.80, 2^-98.81, 2^-97.82. The
worst admitted layout carries two Round 1 projections (a pair table and a large single table): 2^-97.81 at n = 28
((ℓ, ℓ′) = (27, 28), t = 22 twice), 2^-96.82 at n = 29 ((28, 29), t = 23 twice) and 2^-96.81 at n = 30 ((29, 30),
t = 23, s = 14, twice; `ledger_rv64imac.frontend_sites` over every admitted (ℓ, ℓ′)). t = 23 is reached at n = 29 by
43 configurations (ℓ = 28 or ℓ′ = 29; one of them with both) and at n = 30 by 88 (four with both); with one projection
at t = 23 the error is 2^-97.82 at n = 29 and 2^-97.81 at n = 30.
t = 23 holds from 2^36 bits on, so from n = 29. The t rule moves BitZ's shape in 1003 admitted full-set
configurations of 25 ≤ n ≤ 30 (t = 18 … 23), changing only BitZ's own sites; 12 design C configurations open G on the
row of half the carriers.

**Coverage.** The rows 2^31 and 2^32 (every n = 30 layout, and the M-heavy layouts of n = 29) are admitted on the
evidence and the planner: the catalogs the binary plans equal the evidence, the pins derive from them, the verifier
keys derive and load (`VerifierKey::new` at 2^31 and 2^32), and the SIS and Fiat–Shamir evidence certifies them. No
end-to-end proof at 2^31 or 2^32 carriers has been run yet. The block code is generic in G and tested end to end at
G = 2 and 4 in Akita, so this is a gap in test coverage, not in the security evidence.

**Identity.** The parameter-set identity frames n; no tag or separator depends on the PCS row.

## M18. Method 2 (opt-in profile)

BitZ Remark A.1, Method 2, relaxes the exponent step's bound on the row weights from (|K| − 1)/ℓ₁ to |K| − 1 by also
proving the fold equalities modulo ℓ₁. The paper presents it as a way to take projection primes log ℓ₁ bits larger; it
also notes that the conditions under which Round 1 is skipped relax the same way. Here the claim modulus is fp128's
p = 2^128 − 2^32 + 22537 < 2^128 − 1 = ord(g), so under Method 2 Round 1 is skipped: the claim's own residues are the
row weights, and there is no projection at all (`bitz::method2`, `Method::Method2`, `Profile::METHOD2`).

**Protocol** (shape (t, s), t ≤ 32; the claim Σ u1[b]·u2[c]·bit(b, c) ≡ µ (mod p) as in M9′):
1. The prover sends, per column, the exact fold F_c = Σ_b u1[b]·bit(b, c) ∈ [0, (p − 1)·ℓ₁] as F_c mod 2^128 (one K word)
   and, two columns per K word, the 32-bit fields ⌊F_c / 2^128⌋ and a_c, the ℓ₁-digit of
   m_c = Σ_b (u1[b] mod ℓ₁)·bit(b, c) = (F_c mod ℓ₁) + a_c·ℓ₁ < ℓ₁².
2. The verifier checks every field below ℓ₁, F_c ≤ (p − 1)·ℓ₁ and Σ_c u2[c]·F_c ≡ µ (mod p), and computes the roots
   R(c) = g^(F_c mod (2^128 − 1)) and R′(c) = g^(m_c).
3. After ⌈log₂(s + 1)⌉ grinding bits it draws ζ ∈ K^s and the tree selector η; the GKR proves
   Σ_c eq(ζ, c)·((1 + η)·R(c) + η·R′(c)) on level t of the stacked tree of 2^(t+1) rows (the bits twice, row images
   A_b = g^(u1[b]) and then A′_b = g^(u1[b] mod ℓ₁)): layers t − 1 .. 0, each with one more in-tree variable than Round
   1's.
4. The post-GKR sumcheck is Round 1's on the t row variables, with the images mixed at the leaf point's top coordinate
   η′: Ã_b = (1 + η′)·A_b + η′·A′_b (the stacked bits do not depend on η′). Its output is a claim on the committed bits,
   as in Round 1.

**Soundness.** Suppose the claim is false. If the reconstruction passes, some sent F_c differs from the true fold F*_c.
If every root is the true product, g^(F_c) = g^(F*_c), so F_c ≡ F*_c (mod 2^128 − 1); and g^(m_c) = g^(m*_c) with both
below ℓ₁² < 2^128 − 1, so m_c = m*_c, hence F_c ≡ m_c ≡ m*_c ≡ F*_c (mod ℓ₁). ℓ₁ = 2^t is coprime to 2^128 − 1, so
F_c ≡ F*_c modulo ℓ₁·(2^128 − 1) > (p − 1)·ℓ₁ ≥ |F_c − F*_c|, and F_c = F*_c: a contradiction. So some root is false, and
the batched root claim is a nonzero multilinear polynomial in (ζ, η): loss s + 1. The GKR layers and the post-GKR
rounds are Round 1's terms (Lemma 6.3) with one more in-tree variable per layer. The second batch is what catches a
fold shifted by a multiple of 2^128 − 1 (`bitz::tests::method2_rejects_forged_folds`).

Method 2 has no κ₀, no seed, no projection prime, no Miller–Rabin error and no second random oracle (the SHA3-256
prime stream of M9′ and its ε_q): the exponent step is exact. The Fiat–Shamir sites that change (M13′):

| Site | Round 1: loss | grinding | Method 2: loss | grinding |
| --- | --- | --- | --- | --- |
| Round 1 seed (q′) | 2^128·κ₀ (t = 17: 2^24.25; t = 23: 2^30.18) | ⌈128 + log₂ κ₀⌉ (25; 31) | — | — |
| ζ (Method 2: ζ ‖ η) | s | ⌈log₂ s⌉ | s + 1 | ⌈log₂(s + 1)⌉ |
| GKR layer ℓ = t − 1 .. 0 | t − ℓ − 1 + s rounds of 3, β of 1 | 2; 0 | t − ℓ + s rounds of 3, β of 1 | 2; 0 |
| post-GKR rounds (t) | 2 | 1 | 2 | 1 |

Every run stays at ≤ 2^-128 per query (grinding counted). BitZ's ΣL becomes
Λ₂(t, s) = s + 1 + 3·(t(t + 1)/2 + t·s) + 3t = Λ(t, s) + 3t + 1, and the single-copy error loses its κ₀ term:

| (n, ℓ), full set | t, s | Round 1: κ₀, seed grinding | Round 1: single copy | Method 2: single copy | ΣL (R1 → M2) |
| --- | --- | --- | --- | --- | --- |
| (22, 20) | 17, 11 | 2^-103.75, 25 bits | 2^-103.75 | 2^-115.87 | 4444 → 4496 |
| (24, 22) | 17, 13 | 2^-103.75, 25 bits | 2^-103.75 | 2^-115.75 | 4812 → 4864 |
| (28, 27) | 22, 13 | 2^-98.81, 30 bits | 2^-98.81 | 2^-115.47 | 5864 → 5931 |
| (30, 29) | 23, 14 | 2^-97.81, 31 bits | 2^-97.81 | 2^-115.36 | 6306 → 6376 |

`docs/security/artifacts/ledger_bitz_method2.py` (output `ledger-bitz-method2.json`) replaces ledger_bitz.py's BitZ sites
by Method 2's in M9′ and M16 and checks every site and run within the per-query target for every admitted r₁ (BitZ's
min(r₁, log₂ bits) and the t rule), every nonempty operation-set class, 9 ≤ n ≤ 32, 1 ≤ ℓ ≤ n − 1, and with a pair table:
431,575,865 squeeze runs, the worst at 2^-128.000; no site is a seed.

**Proof size.** The fold message is 2^s + ⌈2^s/2⌉ K words (Round 1: µ′ 3 and 2^s), and the GKR has 3t more words:
+1,072 words (17 KB) at (t, s) = (17, 11), +4,144 (65 KB) at (17, 13), +8,258 (129 KB) at (23, 14).

**Verifier.** Per row, two exponentiations instead of one (g^(u1[b]) over 11 windows, g^(u1[b] mod ℓ₁) over
⌈t/12⌉), no mod-q′ reduction; per column, two root exponentiations; no prime search.

**Prover cost.** The second batch doubles the GKR's leaves (the stacked tree; the bits are copied once, 2^(t+s)/8 bytes);
the post-GKR sumcheck and the folds barely change; there is no proof of work.

Measured with `bitz_bench <log_bits> <t> r1|m2` (Apple M4 Max, 64 GB; ms; Round 1 is the
non-grinding time, mean over 6 transcripts (`BITZ_SEED`; 7 at 2^30 on 10 threads), plus the expected grinding 2^b·(time per hash) from
`bitz_bench grind` over 32 transcripts: 8.06 ns at 10 threads, 78.7 ns at 1; Method 2 is the mean of 3 runs; ± is a 95%
confidence interval):

| bits (t, s) | threads | Round 1: rest | + grinding (b) | Round 1 mean | Method 2 | change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2^28 (17, 11) | 10 | 128.1 ± 3.1 | 270 (25) | 398 | 228.9 ± 1.9 | −43% |
| 2^30 (17, 13) | 10 | 446.9 ± 14.6 | 270 (25) | 717 | 845.2 ± 18.5 | +18% |
| 2^32 (19, 13) | 10 | 1,723 ± 35 | 1,082 (27) | 2,805 | 3,110 ± 30 | +11% |
| 2^28 (17, 11) | 1 | 958.5 ± 5.0 | 2,642 (25) | 3,601 | 1,827 ± 29 | −49% |
| 2^30 (17, 13) | 1 | 3,631 ± 3 | 2,642 (25) | 6,273 | 6,702 ± 29 | +7% |
| 2^32 (19, 13) | 1 | 14,474 ± 122 | 10,569 (27) | 25,043 | 26,745 ± 179 | +7% |

The GKR doubles (2^30, 10 threads: 381 → 782 ms); peak memory about doubles (2^30: 1.76 → 2.87 GB; 2^32: 5.2 →
10.7 GB). Method 2's time is deterministic, while Round 1's grinding is a geometric draw (standard deviation equal to
its mean). At 2^28 bits (the stage at ℓ = 20) Method 2 is 43–49% faster: Round 1's 25 grinding bits are fixed below 2^30
bits while the GKR shrinks. At 2^30 and 2^32 bits (where the t rule grows t, and the grinding, by one per doubling) it
costs 7–18% more on this machine; the crossover lies between 2^28 and 2^30 bits. Faster hashing (the AVX-512 eight-way
Keccak) moves it lower.

**Selection.** The profile's method byte (M12′) and the stage labels (M9′ step 1, M16.2) bind the method. Round 1 stays
the selected profile (`Profile::SHIPPED`): its proofs are byte-identical to before, and its prover time is unchanged
(interleaved runs against the previous build, 10 each: 2^28 bits 127.5 → 127.6 ms on 10 threads and 960.0 → 957.5 ms on
1, 2^30 bits 421.0 → 421.9 ms, 2^32 bits 1,694 → 1,701 ± 15 ms, grinding excluded). `Profile::METHOD2` (r₁ = 17,
Method 2) is admitted and opt-in; every r₁ in [12, 20] may take either method. Guest proofs assembled from an ELF
(`zkvm::prover::assemble`, the corpus and benchmark drivers) take `Profile::selected()`: Round 1, or Method 2 with the
benchmark switch `MAGNETAR_BITZ_METHOD=2`, which sets the parameter set both the prover and the driver's verifier use.

On the mul-chain guest (2^23 steps, the pair table at 2^29 bits, t = 17; Apple M4 Max, all 16 threads, 5 interleaved
proofs each) Method 2 proves in 3,535 ms against 3,046 ms with WHIR (+16%) and 3,173 ms against 2,706 ms with Flock
(+17%): its BitZ GKR takes 1,440–1,470 ms against 890–925 ms, while Round 1's grinding on that transcript took 50–92 ms
(205 ms expected on 16 threads). Proofs grow by 35 KB (415,278 → 450,480 bytes with WHIR).

## Open questions

1. Method 2 (M18) as the selected profile: it is faster below 2^30 bits and slower above (measured on one machine);
   a size rule (Method 2 below a threshold) or a cheaper second batch (sharing the bit passes of the two trees)
   would remove the large-instance cost.
2. 2^28 carriers as two blocks of 32768 rows (Akita's evidenced `wide-c-v1-a32768` width): a narrower A makes the
   prover key cheaper to derive and the proof slightly smaller, but it is a byte change at 2^28 (a new pin and new
   digests for n = 27 and the M-heavy layouts of n = 26). Revisit if one proof per process becomes the deployment
   model, or if memory binds at 2^28.
