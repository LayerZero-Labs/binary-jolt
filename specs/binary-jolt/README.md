# binary-jolt specification

binary-jolt implements the Magnetar protocol [ePrint 2026/2423](https://eprint.iacr.org/2026/2423).

Status: research prototype, not admitted for production. This file specifies Magnetar's base execution argument: the
binary-field CPU circuit, its reductions, Mosaic batching and the hand-off to the polynomial commitment scheme (PCS).
The execution argument is the Magnetar paper's Construction 3; the PCS sits behind one seam (4.3) with three
backends: binary WHIR (the default), Akita's binary-source opening (LaBinius) and flock.

The prover accepts Jolt guest ELFs. The [guest protocol](jolt.md) defines their execution rules and [stage order](jolt/J13-fs.md). The base reductions below give the derivations it uses. Raw-image parameters are historical reference values.
- **this file:** the CPU circuit with its *virtual-defined* words (nine derived words have a `dag.json` definition, no
  R1CS row, and are proved by a definition layer, 5.10; the one committed bit `we`), the reductions, Mosaic, and the
  PCS seam, where Mosaic's batched claim G̃(r_G) = v_G is itself the PCS statement (7.3);
- **[the M extension](rv64m.md):** RV64M by an M table of 2^ℓ rows (416 committed bits per row, 8 ≤ ℓ ≤ n)
  with its own Spartan, two definition layers, the M Router, a coverage reduction and product trees over the M rows;
  the M circuit is specialized to the image's public operation set, and an image without M operations runs no M stage;
- **[BitZ for the M table](bitz.md):** the M table's product relation is proved by fpcheck design A over F_p
  followed by BitZ Round 1 on the 256 bits of every M row; the parameter set carries BitZ's profile, r₁ and the method
  (r₁ ∈ [12, 20] admitted, r₁ = 17 selected), and BitZ's t follows the instance's size, t = clamp(log₂ bits − 13, r₁, 23);
- **[RV64IMAC](rv64imac.md):** the RV64IMAC protocol on raw RV64IMAC images with IALIGN = 16. The code table has one row per byte PC
  (2^16 rows, Shout on pc[0:16]): compressed parcels compile as their expansion with successor pc + 2, and A
  instructions as AMOSWAP's one row or as micro-sequences of ordinary rows in odd rows (premises P3–P5), with Sail's
  aligned 8-byte reservation granule. The CPU circuit has no alignment faults, `active` is the linear form 1 ⊕ halt,
  and register addresses have 6 bits (a 64-cell register file, x32..x63 for the sequences): 232 committed bits per
  cycle. The parameter set carries the A mode, both values admitted: 1 = RV64IMAC, 0 = RV64IMC (every A word illegal).
  The public memory holds at most 2^13 words;
- **[Jolt compatibility](jolt.md):** Jolt, Jolt ELFs: Jolt's guest execution environment, advice, traps and
  inlines, committed program and trusted-advice slots, and the PCS backends per slot.

- **CPU circuit.** `tools/protocol/cpu` generates the RV64IMAC circuit (generator version `magnetar-rv64imac-cpu-proto`,
  [RV64IMAC](rv64imac.md) C3), and it is emitted under `artifacts/protocol/cpu/ram<L>/`. The manifest pins the
  generator and its imported modules. Jolt's circuit is generated per instance (J9 of [Jolt compatibility](jolt.md)).
- **EEI and refinement argument.** See [eei.md](eei.md).
- **Fiat–Shamir ledger.** See [fiat-shamir.md](fiat-shamir.md).

## 1. Security target and scope

- **Fiat–Shamir.** In the classical random-oracle model, every challenge role has a per-query rate of at most 2^-128: every squeeze run has per-query rate at most 2^-128 with the shipped grinding. For a BitZ projection this rate holds on every fixed good prime stream. The unconditional bound adds ε_q < 2^-151 once across all projections, slots and replays ([BitZ](bitz.md) M9′ step 3). Equivalently, for interactive loss L over challenge set C with b grinding bits, L/(|C|·2^b) ≤ 2^-128. The query ledger is typed, first-touch, includes sites the verifier completes, and counts every grinding and retry probe in Q.
- **SIS (Akita only).** Every induced Module-SIS instance has at least 169 modeled quantum bits (Quantum169BitADPS16) at its malicious, verifier-enforced radius. This is a separate estimator assumption per instance; the estimator treats the ring as unstructured (the structured-ring caveat is in the security report). **Scope of the Akita+LaBinius claims:** per-query Fiat–Shamir at most 2^-128 with grinding and every SIS instance at least 169 modeled quantum bits; the PCS's binary-root composition proved, reviewed only by AI agents, for commitments of up to 2^26 carriers, and its composition with the frontend (`thm:pcs`) at N = 2^(n+1) for 17 ≤ n ≤ 24 (up to 2^25 carriers); larger admitted layouts (2^26 composed, the rows 2^27 … 2^32) in draft for review; no end-to-end bound; upstream Akita makes no security claim for this route.
- **No end-to-end concrete claim.** No end-to-end concrete 128-bit theorem pricing the extractor's reduction loss is claimed. There is no aggregate-interactive target. The single-proof interactive error is computed in [fiat-shamir.md](fiat-shamir.md) and recomputed in the security report.
- **One proof copy.**
- **Hash backends: binary WHIR (the default, rate 1/4 for every slot; optionally rate 1/16 for every slot, or the
  opt-in per-role set: the precommitted program and trusted advice at rate 1/16 and the trace at rate 1/4, J10.3)
  and flock.** Not admitted.
  - *Model and assumptions.* The classical ROM for the Keccak-f[1600] overwrite duplex (the ideal-permutation reduction
    is not priced); the backend's Merkle hash modeled as a random oracle for its binding (the BCS16 compilation,
    Keccak-256 under WHIR, SHA-256 under flock, both on fixed-length inputs): a commitment's root fixes the word its query
    log determines when the root is first absorbed (unqueried positions read as 0), failing only on a collision or an
    inversion, about (Q² + Q)/2^256. The bounds (each query step's disagreement set, the out-of-domain bounds over a list
    fixed before the challenge, a precommitment's point independent of its word) are for that fixed word; collision
    resistance alone does not give it, and the compilation's reduction is not priced. SHA3-256 statement digests
    ((Q_h + V)/2^256); no lattice assumption. Under WHIR, `docs/notes/binary-whir-backend.md` §3.2 states the
    extraction in detail: the queries of whoever produced a precommitment are in the log, and the hash bad event (a
    collision, or a first evaluation hitting a digest or root fixed before it without a logged preimage) is charged
    once over the trees' life, at most 3(Q_h + V)²/2^256 + H·T/2^256.
  - *Proved.* Every Fiat–Shamir squeeze run is at most 2^-128 per random-oracle query, with grinding counted (a BitZ
    projection seed's on every fixed good prime stream, [BitZ](bitz.md) M9′): the frontend
    (worst exactly 2^-128) and every WHIR opening on the certified rows 2^15 … 2^32 (worst 2^-129.08). So a prover making
    Q_A queries (every probe and retry included), against a verifier completing R, succeeds through a challenge with
    probability at most (Q_A + R)·2^-128, plus the Merkle and digest terms and, with an M table, the fork/join term
    κ_bind ≤ 3(Q_A + R)²/2^512 ([J13.1](jolt/J13-fs.md); one term for the M lane and the Trees M lane together), charged once (0 without an M lane). Every frontend using a
    BitZ projection also incurs the prime stream's ε_q < 2^-151, charged once ([BitZ](bitz.md) M9′).
  - *Reported (union bound, not gated).* The single-proof interactive error under WHIR is 2^-110.10 (rate 1/4) /
    2^-110.57 (the per-role set) / 2^-111.18 (rate 1/16) at (w_f, L, n_P, n_T) = (21, 24, 29, 22), n = 24, without M
    operations, 2^-103.74 at (n, ℓ, L) = (24, 17, 23) with M operations, and about 2^-96.81 for point 1's largest
    fixture ((n, ℓ, ℓ′) = (30, 29, 30), ℓ′ ∈ {0, 30} chosen by Akita's error: two BitZ projections at 2^37 bits, each κ₀ = 2^-97.81 (t = 23, s = 14); a layout with one has 2^-97.81 in all), under each of the
    three. These are fresh-stream figures (κ₀; on a good prime stream (9/8)·κ₀, [BitZ](bitz.md) M9′).
  - *Not claimed.* End-to-end concrete soundness or knowledge soundness, an aggregate 2^-128, QROM or **any post-quantum
    claim under WHIR or flock** (about 2^64 generic quantum work per site), zero knowledge, recursion, production
    admission.
- **Exclusions.** No fallback with a lower target, no QROM, hiding, recursion, weakened validation or unpriced preprocessing.
- **ISA scope.** RV64IMAC with IALIGN = 16: RV64I, M, C (Zca) and A (Zaamo, Zalrsc). Both A modes are part of the protocol: A mode 1 proves RV64A with Sail's 8-byte reservation granule, A mode 0 proves RV64IMC images ([RV64IMAC](rv64imac.md) C1, C8, C10). Every other extension (F, D, Zicsr, Zifencei's FENCE.I, Zabha, Zacas, custom opcodes) is excluded; its words are illegal (cause 2). Jolt adds Jolt's inline and virtual instructions and its trap and CSR templates ([Jolt compatibility](jolt.md)).

## 2. Notation and parameters

- **Fields.** B = GF(2). K = GF(2^128) = F2[X]/(X^128+X^7+X^2+X+1), where bit i of an element is the coefficient of X^i. β_j = X^j is the F2-basis of K.
- **Multilinear extensions.** Variables are little-endian: index bit 0 is the first variable. eq(x, y) = Π(x_i y_i + (1+x_i)(1+y_i)).
- **Trace.** The trace has T = 2^n cycles with n ≥ 17 and a pinned PCS row for its carriers under the parameter set's backend (n ∈ {17, …, 30} today). Cycles are indexed by u ∈ {0,1}^n.
  - **Admitted sizes.** n ≥ 17 is admitted when *every* layout of n with ℓ ≤ n − 1 has a pinned PCS row for its carrier count N = 2^(n_G − 7) ([the M extension](rv64m.md) M12, [BitZ](bitz.md) M16, the 232-bit layout of [RV64IMAC](rv64imac.md)). Every such layout has N ≤ 2^(n+2), so `pcs::N_MAX` = LOG_MAX − 2, the last row's log minus 2 (a layout with ℓ = n, the M extension's M4, takes up to N = 2^(n+3) and is admitted where that row exists); `pcs::log_carriers_with` still rejects a layout without a row before any key is derived. Under Akita the rows pinned are exactly the certified rows of `docs/security/artifacts/certified-rows.json` (generated from the SIS and Fiat–Shamir evidence; the pin generator and a test enforce it): 2^18 … 2^32 carriers, that is the analyzed rows 2^18 … 2^26, the single-block `wide-c-v1` rows 2^27 and 2^28, and the block rows 2^29 … 2^32 (the same q24 A on 2, 4, 8, 16 blocks of 65536 ring rows per column); Akita admits the rows above 2^26 for Magnetar's identity only (one P128 polynomial, word claim, padded stride). So n ∈ {17, …, 30}, with every layout of each (at n = 30 the M-light layouts take 2^31 carriers, a layout with ℓ = n − 2 takes 2^32). n = 31 is refused by the N_MAX rule, although its M-light layouts would fit 2^32. The rows 2^27 … 2^32 add catalog rows, pins and SIS instances, each with estimator and Fiat–Shamir evidence, not a proof (every SIS instance ≥ 169 modeled quantum bits, the lowest exact 169.335 at 2^27 and 2^29 … 2^31, a 0.34-bit margin; every PCS site ≤ 2^-128 per query with grinding; the composition for these rows is a draft for review); no Fiat–Shamir site outside the ledgers' checked range (n ≤ 32) is added. No prove/verify run exists yet at 2^31 or 2^32 carriers: those rows are admitted on the evidence and the planner. The hash backends' rows are J10.5's of [Jolt compatibility](jolt.md) (WHIR 2^15 … 2^32, flock 2^15 … 2^31).
- **RAM.** L = log2 RAM words. The default is 20, and the circuit and layout are emitted per L.
- **Witness columns.** The per-cycle witness z has 2^10 columns y (`layout.json`); for L = 20, 991 of them lie in its 31 blocks (970 used columns and 21 padding columns of their blocks; z 974, 975 and 993 … 1023 lie in no block). Every column has one kind:
  - **committed** (`direct`): a column of a committed component (4.1);
  - **virtual**: a column whose claims a later reduction owns (Shout, a Twist, a Router, Next);
  - **virtual-defined**: a virtual column with a `dag.json` definition marked `virtual: true` and no R1CS row; its owner is a definition layer (5.10);
  - **public** (`public.output`) and **const** (`const.one`), which the verifier evaluates.
- **Relations.**
  - R2 is over F2: 81 rows, padded to 2^7.
  - R128 is over K: 22 rows, padded to 2^5.
  - Their matrices are `matrices.json`, re-indexed by `layout.json` `column_to_z`.
- **Parameter set identity.** It is the tuple (spec version, n, L, ℓ, ℓ′, circuit manifest digest, PCS protocol identity, PCS geometry identity, PCS setup identity), with the A mode ([RV64IMAC](rv64imac.md) C8) and BitZ's profile, r₁ and method ([BitZ](bitz.md)) (`statement::ParameterSet::identity`); the RV64IMAC protocol's spec version is `magnetar/rv64imac`; under the Jolt-compatible parameter set (J4.1 of [Jolt compatibility](jolt.md)) Jolt uses the spec version `magnetar/jolt/register-selectors/v1` and the backend byte. Under Akita, the PCS geometry identity names the carriers N = 2^(n_G − 7) of 128 bits (2^(n+1) without the M table, up to 2^(n+2) with it: "Admitted sizes" above), the opened word width 1 and logical length 2^n_G, the column count C and the geometry label `wide-c-v1`, one polynomial, the field profile, the catalog shape `binary-claim`, and the pinned catalog row and root grinding plan for N.

## 3. Execution and witness

The honest machine is the Rust executor (normative for halfword rows), with `datapath_rv64imac.micro_step` the reference for RV64I rows ([RV64IMAC](rv64imac.md) C4). Every cycle, active or not, reads the ROM row at its own PC. The last cycle is halted with cause 3. Halted cycles hold.

For each cycle u, the prover produces:

- **Virtual ports.** These are the ROM fields of ROM(pc[0:16]) (one row per byte PC), rv1, rv2, wv, rx and ly. Section 5 gives their owners.
- **Direct inputs.** These are pc[0..15], halt and cause[0..3].
- **Direct auxiliary columns.** These are evaluated in `dag.json` order, from z[c] = (⊕A)(⊕B) ⊕ (⊕offset) and from selector columns ⊕_k (⊕guard)(⊕source). The committed column `we` = n·⊕_k rom.mode[k] (one F2 row), where n = (1 ⊕ halt) ⊕ static_trap ⊕ mem_fault is the normal-retire form.
- **Virtual-defined columns.** These are xa, b, and (64 bits each), ramaddr (L bits), ra1, ra2, wa (6 bits each), mode_guard (12 bits) and static_cause (4 bits). They are evaluated from their `dag.json` definitions in `dag.json` order, like auxiliary columns, and are not committed. The padding columns of their blocks are zero (5.10.1).
- **Increments.** Inc_reg(o, u) = wv ⊕ Reg_before[wa] and Inc_ram(o, u) = new ⊕ old at ramaddr.

## 4. Committed polynomial G and the PCS seam

### 4.1 Committed components

These are bit-valued polynomials p(b, u) with index b + 2^k·u.

| Component | Width 2^k (bits per cycle) | Contents (`layout.json` block, columns in offset order) |
| --- | ---: | --- |
| D.rest0 | 64 | `direct.rest0`: carry[1..64] |
| Inc_reg | 64 | register increments |
| Inc_ram | 64 | RAM increments |
| D.pc | 16 | `direct.state.pc`: state.pc |
| D.rest1 | 16 | `direct.rest1`: offset[0..2], static_trap, ebreak_fires, mem_misaligned[0..2], mem_aligned01, mem_aligned, mem_fault, mem_fault_store, branch_eq, branch_lt, control, retire |
| D.cause | 4 | `direct.state.cause`: state.cause |
| D.rest2 | 2 | `direct.rest2`: retire_jalr, memory_access |
| D.halt | 1 | `direct.state.halt`: state.halt |
| D.rest3 | 1 | `direct.rest3`: we |
| PI | 2^10 total (not per cycle) | private input window, RAM words 528..543 (= 33·16 + w), p(b, w) with b ∈ {0,1}^6, w ∈ {0,1}^4 |

There are 232 committed bits per cycle (104 direct, 128 increments), plus 1024 fixed bits ([RV64IMAC](rv64imac.md) C3). Every committed block is full (no padding). Exact column lists are in `layout.json`. The M extension adds the M table's components ([the M extension](rv64m.md)).

### 4.2 Layout of G

- G has n+8 variables (256 bits per cycle).
- Per-cycle components are sorted by size, descending, with ties broken by table order; PI comes last. Each is placed at the next base that is a multiple of its size.
- G(x ‖ s_i) = p_i(x), where s_i is the binary suffix of base_i/|p_i|. Every other index of G is zero in the honest packing; no claim reads those indices (every lifted claim's weight vanishes there), so a proof establishes the components only, not the zero tail.
- The resulting bases, in bits per cycle (multiply by T for G indices), are: D.rest0 0, Inc_reg 64, Inc_ram 128, D.pc 192, D.rest1 208, D.cause 224, D.rest2 228, D.halt 230, D.rest3 231. PI starts at G index 232·T, which is a multiple of 2^10 because n ≥ 8. G is zero on [232·T + 2^10, 256·T).
- The `committed_components` list in `layout.json` names the committed z-blocks; it is not the G order. The G order is the one above.
- With M components (and design C's pair table P.T) the placement rule of [the M extension](rv64m.md) M12 applies to these components, and n_G = ⌈log2 of the placed size⌉, which can exceed n + 8 (for example (n, ℓ) = (17, 13): n_G = 26); against the 236-bit layout it replaces, n_G never grows ([RV64IMAC](rv64imac.md) C8).

### 4.3 Packing and the seam

- The prover packs G into 2^(n+1) words of 128 bits: word w holds G bits 128w … 128w+127, with bit j the coefficient of β_j. The packed polynomial is P(v) = Σ_{j<128} β_j·G(j ‖ v) with v ∈ {0,1}^(n+1).
- The prover commits P with the parameter set's PCS backend and absorbs the commitment. Under Akita, P is committed by the binary-source PCS as one binary group with one polynomial; under the hash backends (binary WHIR, flock), by the backend's own commitment behind the same seam (J10 of [Jolt compatibility](jolt.md)).
- **The seam.** The protocol ends with exactly one PCS statement per committed slot: for the trace, Mosaic's claim G̃(r_G) = v_G, with r_G ∈ K^(n+8) and v_G ∈ K (7.2), opened under Akita as a word claim of width ℓ = 1 on P (7.3). The opening runs on the caller's transcript. There is no frontend ring switch.
- **The width-1 reading of P.** The PCS source descriptor is `BinaryIndexMap(ℓ = 1, logical length 128·2^(n+1), 2^(n+1) carriers, C columns)`: Akita's logical word u = 128w + j is bit j of carrier w, i.e. the coefficient of β_j in P(w), which is G at index u by the packing above. Akita's word MLE of width 1 has n+8 variables, the 7 low ones selecting the word within a carrier and the n+1 high ones the carrier, little-endian; it is G̃ with the variable order of 4.2. No permutation or re-encoding is involved, and the committed carriers, the commitment and its rows are those of P.
- **What the PCS provides (Akita).** The `wide-c-v1` catalog rows, with C = clamp(N/2^15, 256, 1024) columns (256 for N ≤ 2^23, 512 at 2^24, 1024 from 2^25), their SIS cells and root grinding plans, for the carrier counts of section 2. Live data is 232/256 of the words; the zero tail may be exploited.

## 5. Reductions

### 5.0 Conventions

**Sumchecks.**
- A sumcheck over K sends, per round, the coefficients of its round polynomial without the linear coefficient, in increasing degree (c0, c2, …, cd), in characteristic-2 compressed form.
- In batched sumchecks, every member's claim is absorbed before its independent batching coefficient is sampled.
- "Rounds" are listed per variable group, in binding order.

**Claims and their routing.** A claim names a polynomial (a committed component, or a z block), a point (within-cycle variables first, then the n cycle variables) and a value. A *column claim* on column c with offset o in a block or component of width 2^k is a claim at (bits_k(o) ‖ r), where bits_k(o) ∈ {0,1}^k is o low bit first. The verifier routes claims as follows; every list below is in this order.
- **Mosaic list.** Every claim on a committed component is appended to the Mosaic list (7.2) when it is produced.
- **Pool.** Every claim on a virtual block is appended to one ordered pool when it is produced. Spartan's Z_b claims enter first, in ascending `base` order (5.1); each later stage appends its outputs in its output order.
- **Taking.** A stage that owns a set of blocks takes from the pool, in pool order, every claim on those blocks; the taken claims leave the pool. The shift Router, the load Router and the bitwise layer each take the claims on one block (rx, ly, and) and reject unless there is exactly one.
- **Direct hand-over.** Three kinds of claims bypass the pool: the load and store Routers' ramrv claims go to RAM Twist (5.7), the store Router's rv2 claim goes to register Twist (5.6), and every address claim RA_ρ (Router E's, Twist RA/WA, Shout RA) goes to the tree stage that follows its producer (below).
- **Exhaustion.** After the Shout stage the pool must be empty; otherwise the verifier rejects.

The pool rule fixes every claim list of the stages. Sections 5.6, 5.8, 5.10.4 and 7.2 restate the resulting lists for the emitted layout; those lists are normative.

**Product tree for bit-decomposed addresses.** For bits a_0 … a_{d−1} and a point ρ ∈ K^d, let RA_ρ(u) = Π_t eq(ρ_t, a_t(u)).
- Over F2, eq(ρ_t, a) = 1 + ρ_t + a, so leaf f_t(u) = 1 + ρ_t + a_t(u), and f̃_t = 1 + ρ_t + ã_t. Leaves are padded to D = 2^⌈log2 d⌉ with 1.
- Layer 0 holds the leaves, V_0(t, u) = f_t(u) for t ∈ {0,1}^(log2 D). For l ≥ 1, V_l(i, u) = V_{l−1}(2i, u)·V_{l−1}(2i+1, u) with i ∈ {0,1}^(log2 D − l); the root V_{log2 D}(u) = RA_ρ(u) has no index variables.
- The tree reduces a claim Ṽ_l(r_i, r_u) = c, with r_i ∈ K^(log2 D − l), layer by layer for l = log2 D … 1:
  1. Run a sumcheck over (i, u) of Σ eq(r_i, i)·eq(r_u, u)·V_{l−1}(2i, u)·V_{l−1}(2i+1, u): (log2 D − l) + n rounds, degree 3. It ends at (r′_i, r′_u).
  2. The prover sends the two child values Ṽ_{l−1}(0 ‖ r′_i, r′_u) and Ṽ_{l−1}(1 ‖ r′_i, r′_u), left then right, and the verifier checks the sumcheck's final identity with them.
  3. The verifier samples σ and continues with the claim (1+σ)·left + σ·right on Ṽ_{l−1} at (σ ‖ r′_i, r′_u). The child index has its low bit first.
- **Leaf opening.** Layer 1 ends with a claim Ṽ_0(r_idx, ρ″) = c_0, with r_idx ∈ K^(log2 D).
  1. The prover sends ã_t(ρ″) for each t < d, in increasing t.
  2. The verifier checks c_0 = Σ_{t<d} eq(r_idx, t)·(1 + ρ_t + ã_t(ρ″)) + Σ_{d≤t<D} eq(r_idx, t).
  3. Each ã_t(ρ″) becomes the column claim at (bits(o_t) ‖ ρ″) on the polynomial holding bit a_t: a Mosaic claim if the bit is committed, a pool claim on its block if it is virtual or virtual-defined.
- **Tree groups.** A tree stage receives a list of address claims, all with n cycle variables, and first merges it (below). It then partitions the merged list by D = 2^⌈log2 d⌉ into groups, keeping list order inside each group, and runs the groups one after another in ascending D. Every group needs D ≥ 2.
- **Batching inside a group.** The m trees of a group (same D) are batched layer by layer, for l = log2 D … 1:
  1. The verifier samples γ ∈ K^m, one coefficient per tree, also when m = 1 (one site, 0 grinding bits).
  2. One sumcheck proves Σ_j γ_j·c_j, the γ-combination of the m single-tree layer sums of the reduction above ((log2 D − l) + n rounds, degree 3), where c_j is tree j's current claim. It ends at a point (r′_i, r′_u) shared by the group.
  3. The prover sends the child pairs tree by tree, each left then right. The verifier checks Σ_j γ_j·eq((r_i,j, r_u,j), (r′_i, r′_u))·left_j·right_j against the final claim.
  4. The verifier samples σ ∈ K^m (one site, 1 grinding bit); tree j continues with σ_j. Nothing is absorbed between σ and the next layer's γ (step 1), so the two draws are one squeeze run of loss 2, which σ's bit gates (fiat-shamir.md, "Squeeze runs"); 0 bits would leave that run at 2^-127 per query.
  
  After layer 1 the prover sends the leaf openings tree by tree, each in increasing t. All trees of a group share ρ″ = r′_u of layer 1. Only the trees of one group share sumchecks; trees of different D never do, even where two layers have the same number of variables.

**Merging tree claims.** A tree stage first merges address claims on the same function RA_ρ. Two address claims are on the same function iff they have the same bit columns (as an ordered list) and the same ρ.
1. Partition the stage's address-claim list into groups of claims on the same function, in order of first occurrence; inside a group keep list order: claims c_0 … c_{m−1} with cycle points r_c and values v_c.
2. A group with m = 1 passes through unchanged. Nothing is sent or sampled.
3. For m ≥ 2, the verifier samples γ_1 … γ_{m−1} ∈ K (one site, 0 grinding bits) and sets γ_0 = 1. One sumcheck over u (n rounds, degree 2, low variable first) proves
   Σ_c γ_c v_c = Σ_u W(u)·RA_ρ(u),  W(u) = Σ_c γ_c·eq(r_c, u).
   It ends at r* with final claim e. The prover sends a = R̃A_ρ(r*), and the verifier checks e = (Σ_c γ_c·eq(r_c, r*))·a.
4. The claim R̃A_ρ(r*) = a, on the same bits and ρ, replaces the group at the position of its first claim.

With these claim lists exactly two groups have m = 2: RAM RA at (r_t, r′) (5.7, Trees A) and register WA at (r_t, r′) (5.6, Trees B). Setting γ_0 = 1 loses nothing: if only c_0 is false the combination is false for every γ, and otherwise it is a nonzero affine function of some γ_c (loss 1).

### 5.1 Virtual Spartan

This section is self-contained: its inputs are the commitment-bound transcript, and its outputs are the Z_b claims of step 8. The F2^128 rows are bound first, then the cycles (jointly), then the F2 rows ("cycles first" for F2). In characteristic 2 the residual A·B − C is A·B + C.

1. Sample τ_u ∈ K^n, τ_2 ∈ K^7 and τ_128 ∈ K^5, as one site of n+12 elements. The F2 row count is ⌈log2 81⌉ = 7 variables.
2. **F2^128 row phase.** Run a sumcheck over row ∈ {0,1}^5 (5 rounds) of
   Σ_row eq(τ_128, row)·Σ_u eq(τ_u, u)·(Ã_128 B̃_128 + C̃_128)(u, row) = 0.
   The round polynomial is s_i(X) = π_i·eq(τ_128,i, X)·q_i(X), where π_i is the bound prefix eq factor and deg q_i ≤ 2, so deg s_i ≤ 3. The prover sends s_i in the compressed form of 5.0, (c0, c2, c3). It may compute s_i from q_i (Gruen's factorization), but the verifier never divides by π_i or τ entries, so no nonzero condition on τ or on the challenges is needed. It ends at r_128 with claim c_128. Let e_128 = eq(τ_128, r_128).
3. Sample λ.
4. **Cycle phase.** Run one sumcheck over u ∈ {0,1}^n (n rounds, degree 3, low variable first) of
   Σ_u eq(τ_u, u)·[λ·Σ_{row∈{0,1}^7} eq(τ_2, row)·(Ã_2 B̃_2 + C̃_2)(u, row) + e_128·(Ã_128 B̃_128 + C̃_128)(u, r_128)] = c_128.
   The F2 rows are not bound: per u the summand is a sum of 2^7 + 1 products of multilinear functions of u, so every round polynomial has degree ≤ 3, sent as (c0, c2, c3). It ends at r_u with value f.
5. The prover sends S_2, a_128, b_128, c_128, in this order, claiming S_2 = Σ_row eq(τ_2, row)·(Ã_2 B̃_2 + C̃_2)(r_u, row) and (a_128, b_128, c_128) = (Ã_128, B̃_128, C̃_128)(r_u, r_128). The verifier checks f = eq(τ_u, r_u)·(λ·S_2 + e_128·(a_128·b_128 + c_128)).
6. **F2 row phase.** Run a sumcheck over row ∈ {0,1}^7 (7 rounds, degree 3, compressed (c0, c2, c3)) of Σ_row eq(τ_2, row)·(Ã_2 B̃_2 + C̃_2)(r_u, row) = S_2. It ends at r_2 with value f_2. The prover sends a_2, b_2, c_2 = (Ã_2, B̃_2, C̃_2)(r_u, r_2), in this order, and the verifier checks f_2 = eq(τ_2, r_2)·(a_2·b_2 + c_2).
7. Let v = (a_2, b_2, c_2, a_128, b_128, c_128) = (v_{2,A}, v_{2,B}, v_{2,C}, v_{128,A}, v_{128,B}, v_{128,C}) and r_t the row point of relation t.

8. **Inner phase.** Sample ρ ∈ K^6, then run a sumcheck over y ∈ {0,1}^10 (10 rounds, degree 2) of
   Σ ρ_{t,M} v_{t,M} = Σ_y (Σ ρ_{t,M} M̃_t(r_t, y))·z̃(r_u, y).
   The verifier evaluates the sparse matrix MLEs directly, in O(nnz) = O(4·10^3).
9. **Segment split.** The prover sends Z_b = Z̃_b(r_u, r_y,low(b)) for every block b of `layout.json`, in ascending `base` order. The verifier checks
   z̃(r_u, r_y) = Σ_b eq(r_y,high(b), base_b/size_b)·Z_b.
   Z_b is the claim on block b at (r_y[0..k) ‖ r_u), where 2^k = size_b; padding columns of a block are included in Z_b. Routing (5.0):
   - public.output evaluates to out̃(r_y,low); const evaluates to 1. Neither produces a claim.
   - Direct blocks become Mosaic claims on their components.
   - virtual.rom0, virtual.rom1 and virtual.rom2 go to Shout; rv1, rv2 and wv go to register Twist; rx goes to the shift Router; ly goes to the load Router; next.* goes to Next.
   - xa and b go to DL-B; and goes to the bitwise layer of DL-A; ramaddr goes to DL-A; ra1, ra2, wa, mode_guard and static_cause go to DL-C (5.10).

   No R1CS row reads ramaddr, ra1, ra2, wa or rv2 (they are read by the Twists and the definition layers only). Their Z_b claims are still sent and discharged like the others.

**Soundness of the order.** If z violates a row of relation t at some cycle, H_t(τ_u, τ_t) = Σ_{u,row} eq(τ_u, u)·eq(τ_t, row)·R_t(u, row) is a nonzero polynomial of degree ≤ n + 7, so it vanishes with probability ≤ (n+7)/|K| (the ledger charges the conservative n+12). Then either the F2^128 row phase starts from a false claim (loss 3 per round), or c_128 is correct and the cycle-phase sum G(λ) = λ·H_2 + e_128·T_128 equals c_128 for at most one λ (loss 1); a false cycle-phase claim survives the n rounds with loss 3 per round and forces S_2 or (a, b, c)_128 to be wrong; a wrong S_2 survives the F2 row phase with loss 3 per round and forces (a, b, c)_2 to be wrong. The inner phase is unchanged.

**Informative (prover).** The F2 part of the cycle phase uses small-value sums for its first 5 rounds (over F2 the extension of a bit column to {0,1,∞}^5 stays bit-valued, so the grid products are ANDs of row-bit vectors combined with byte tables of eq(τ_2, ·)); round 6 is streamed from the bit planes and later rounds fold per-row tables. A prover with a non-satisfying witness produces wrong messages, which the verifier rejects.

### 5.2 Next and boundary

- succ(u) = u+1 for u < T−1, and succ(T−1) = T−1. For each X ∈ {pc, cause, halt}, next_X(u, b) = D.X(succ(u), b).
- The three next claims at (r_u, r_y,low) are batched with μ.
- One sumcheck over u′ (n rounds, degree 2) proves Σ_X μ_X next_X(r_u, ·) = Σ_{u′} K̃(r_u, u′)·Σ_X μ_X D̃.X(u′, ·). Here K(r, u′) = Σ_u eq(r, u)[succ(u) = u′]. The verifier computes K̃(r, r′) = Σ_{u<T−1} eq(r, u)·eq(r′, u+1) + eq(r, T−1)·eq(r′, T−1) in O(n), using the shift-eq recurrence.
- The prover then sends D̃.pc(r′, b_pc), D̃.cause(r′, b_cause) and D̃.halt(r′), in this order, where b_X is the bit point of the next_X claim. They are Mosaic claims.
- **Boundary.** The verifier samples bit points b_X and adds Mosaic claims with known values:
  - D.pc(0, b) = 0, D.cause(0, b) = 0, D.halt(0) = 0;
  - D.halt(T−1) = 1, D.cause(T−1, b) = 3̃(b).

  The bit points are one site of 6 elements, β_pc ∈ K^4 then β_cause ∈ K^2, and the five claims are appended in the order listed.

### 5.3 Universal shift Router

The relation, with the shift tensor R_sh(o, h, s, i) (`onecycle_router.py`), is
rx(r_t, r_o) = Σ_{t,h,s,i} eq(r_t, t)·R_sh(r_o, h, s, i)·Q_kind(t, h)·XA(t, i)·E_s(t),
where E_s(t) = Π_{k<6}(1 + s_k + b_k(t)) and b_k is bit k of the B operand (block virtual.b, virtual-defined).

1. Run a sumcheck over h (3), s (6) and i (6) at degree 2, then t (n) at degree 4. E is handled as a virtual multilinear in (s, t). The verifier evaluates R̃_sh(r_o, η, σ, ι) in O(64·8·64) (`evaluate_mle`).
2. **Outputs.** The prover sends Q̃_kind, XÃ and Ẽ_σ at the final point, in this order.
   - Q̃_kind(r′_t, η) goes to Shout.
   - XÃ(r′_t, ι) is a claim on virtual.xa; it goes to DL-B.
   - Ẽ_σ(r′_t) is an address claim on the bits b[0..5] with ρ = σ, discharged by a product tree (6 leaves, D = 8) in Trees A. Its leaf claims b̃_k(ρ″) are column claims on virtual.b and go to DL-B.

### 5.4 Load Router

The relation is
ly(r_t, r_o) = Σ_{t,h,x,a′} eq(r_t, t)·R_ld(r_o, x, h, a′)·Q_ld(t, h)·ramrv(t, x)·E_{a′}(t),
with h ∈ {0,1}^3, x ∈ {0,1}^6 and E_{a′}(t) = Π_{k<3}(1 + a′_k + offset_k(t)).

1. Run a sumcheck over h, x, a′ (12 rounds, degree 2), then t (n rounds, degree 4).
2. **Outputs.** The prover sends Q̃_ld, ramrṽ and Ẽ_α at the final point, in this order.
   - Q̃_ld(r′_t, η) goes to Shout.
   - ramrṽ(r′_t, ξ) goes to RAM Twist (point 1).
   - Ẽ_{α}(r′_t) is discharged by a product tree (3 leaves, D = 4, Trees A), giving Mosaic claims on the committed offset bits.
3. R_ld is the load tensor (`onecycle_router.py`). The verifier evaluates its MLE in O(2^15).

### 5.5 Fresh increment point and store Router

1. The verifier samples ν_t ∈ K^n and ν_o ∈ K^6.
2. The prover sends Ĩnc_ram(ν_t, ν_o). This is a Mosaic claim and the store Router's input.
3. The store relation, with X_st(t, x) = ramrv(t, x_{0..5}) if x_6 = 0, else rv2(t, x_{0..5}), is
   Inc_ram(ν_t, ν_o) = Σ_{t,h,x,a′} eq(ν_t, t)·g(t)·R_st(ν_o, x, h, a′)·Q_st(t, h)·X_st(t, x)·E_{a′}(t).
   Here g = memory_access (direct), h ∈ {0,1}^2 and x ∈ {0,1}^7.
4. Run a sumcheck over h, x, a′ (12 rounds, degree 2), then t (n rounds, degree 5).
5. **Outputs.** The prover sends g̃, Q̃_st, ramrṽ, rṽ2 and Ẽ_α at the final point, in this order.
   - g̃(r′_t) is a Mosaic claim (column claim on memory_access, D.rest2 offset 1).
   - Q̃_st(r′_t, η) goes to Shout.
   - The prover sends ramrṽ(r′_t, ξ_{0..5}) and rṽ2(r′_t, ξ_{0..5}). The verifier checks X̃_st(r′_t, ξ) = (1+ξ_6)·ramrv + ξ_6·rv2. These go to RAM Twist (point 2) and to register Twist (fourth claim of its list, 5.6).
   - Ẽ_α(r′_t) is discharged by a product tree (D = 4, Trees A) giving offset-bit claims.

### 5.6 Register Twist

- K = 64 cells. Addresses ra1, ra2 and wa (6 bits each, virtual-defined, proved by DL-C) give RA_s(k, t) = eq(k, ra_s(t)) for the ports s ∈ {1, 2, W} (RA_1, RA_2, WA). These are one-hot by [eei.md](eei.md) Lemma B.
- **Memory.** Val(k, o, t) = M0(k, o) + Σ_{t′<t} WA(k, t′)·Inc_reg(o, t′). M0 has x2 = 8192, x10 = 4096 and every other cell (x32..x63 included) 0; the verifier evaluates it in O(1).
- For a value point ν: Val_ν(k, t) = Σ_o eq(ν, o)·Val(k, o, t) and Inc_ν(t) = Σ_o eq(ν, o)·Inc_reg(o, t).
- **Claim list (normative).** The stage takes every pool claim on rv1, rv2 and wv (all of them leave the pool) and forms:
  1. c_1, c_2, c_3: the first taken claim on rv1, on rv2 and on wv respectively, which are Spartan's Z_b claims (reject if one is missing);
  2. c_4: the store Router's rv2 claim (direct hand-over, 5.0);
  3. then every other taken claim, in pool order, except a claim equal (same block, point and value) to one of c_1 … c_4.

  With the stages of 5.9 the list is [rv1, rv2, wv (Spartan, at (r_y[0..6) ‖ r_u)); rv2 (store, at (ξ_{0..5} ‖ r′_t)); rv1, rv2 (DL-B, at (κ_6 ‖ r′_B))], m = 6.
- **Claim semantics.** Claim i is on port s_i (RA_1 for rv1, RA_2 for rv2, WA for wv) at point (o_i ‖ t_i), with o_i ∈ K^6 and t_i ∈ K^n, and states
  - rv1, rv2: v_i = Σ_t eq(t_i, t)·Σ_k RA_{s_i}(k, t)·Val_{o_i}(k, t);
  - wv: v_i = Σ_t eq(t_i, t)·Σ_k WA(k, t)·(Val_{o_i}(k, t) + Inc_{o_i}(t)).
- **Numbering.** Over the list, by first appearance and exact equality: the distinct cycle points t_(j), the distinct value points ν_(q), the write points (the distinct value points of wv claims, in first-appearance order), and the terms (distinct pairs (j, q)). For this list: cycle points r_u, r′_t (store), r′_B; value points r_y[0..6), ξ_{0..5}, κ_6; one write point, r_y[0..6); three terms.
- **Steps.**
  1. **Read/write checking.** The verifier samples γ ∈ K^m (one per claim, in list order; one site). One sumcheck proves
     Σ_i γ_i v_i = Σ_{k,t} Σ_i γ_i·eq(t_i, t)·RA_{s_i}(k, t)·(Val_{o_i}(k, t) [+ Inc_{o_i}(t) if s_i = W]),
     over t (n rounds, degree 3), then k (6 rounds, degree 2). It ends at (r_k, r_t), r_k ∈ K^6.
     - The prover sends Val_{ν_(q)}(r_k, r_t) for every value point q, in order; then Ĩnc_reg(ν_w ‖ r_t) for every write point w, in order; then RA_1, RA_2 and WA at (r_k, r_t), in this port order, each only if some claim reads that port.
     - The verifier checks the final claim against Σ_i γ_i·eq(t_i, r_t)·A_{s_i}·(Val_{q(i)} [+ Inc_{w(i)} if s_i = W]), with A_s the sent port values.
     - The Inc values are Mosaic claims on Inc_reg. The port values are address claims RA_s(r_t) with ρ = r_k.
  2. **Val evaluation.** The verifier samples β ∈ K^Q, one per value point (one site). For every value point ν_q,
     Val_{ν_q}(r_k, r_t) = M̃0_{ν_q}(r_k) + Σ_{t′} LT(t′, r_t)·WA(r_k, t′)·Inc_{ν_q}(t′),
     batched with β into one sumcheck over t′ (n rounds, degree 3) of Σ_q β_q·(Val_q − M̃0_q) = Σ_{t′} LT(t′, r_t)·WA(r_k, t′)·Σ_q β_q Inc_{ν_q}(t′). It ends at r′. The verifier computes LT̃(r′, r_t) in O(n).
     - The prover sends WA(r_k, r′), then Ĩnc_reg(ν_q ‖ r′) for every value point q, in order.
     - The verifier checks the final claim against LT̃(r′, r_t)·WA·Σ_q β_q Inc_q.
- **Outputs.**
  - Mosaic claims, in order: Inc_reg(ν_w ‖ r_t) per write point, then Inc_reg(ν_q ‖ r′) per value point.
  - Address claims, in order: RA_1(r_t), RA_2(r_t), WA(r_t) (each only if read), then WA(r′), all with ρ = r_k. WA(r_t) and WA(r′) are on the same function and are merged (5.0) in Trees B.

### 5.7 RAM Twist

- K = 2^L words. Address ramaddr (L bits, virtual-defined, proved by DL-A) gives RA(k, t), one-hot by [eei.md](eei.md) Lemma B. Each cycle reads at RA, then writes Inc_ram (zero without a store).
- **Memory.** Val(k, o, t) = M0(k, o) + Σ_{t′<t} RA(k, t′)·Inc_ram(o, t′).
- **M0** is the public initial memory (sparse public words and the public input window) plus the private window. The private window contributes eq(r_k,4..L−1, 33)·P̃I(ν, r_k,0..3), which is a Mosaic claim on PI.
- The sparse public words number at most 2^13, a statement constant; prover and verifier reject a longer list before the transcript starts. M0's public part then has at most 2^13 + 16 words, and the verifier's evaluation at the two value points is linear in it, O(#words·(L + 64)) each. The list enters the transcript only through its digest (8, item 4).
- **Claims.** ramrv at point 1 from the load Router and point 2 from the store Router.
- **Steps.**
  1. **Read checking.** Σ_{k,t} RA(k, t)·[γ_1 eq(ρ1_t, t) Val_{ρ1}(k, t) + γ_2 eq(ρ2_t, t) Val_{ρ2}(k, t)].
     Sum over t (n rounds, degree 3), then k (L rounds, degree 2).
     - The prover sends Val_{ρ1} and Val_{ρ2} at (r_k, r_t), and RA(r_k, r_t), in this order, then P̃I(ρ1_o, r_k,0..3) and P̃I(ρ2_o, r_k,0..3).
  2. **Val evaluation.** As in 5.6 with RA, batched with β over the two value points ρ1_o, ρ2_o. The prover sends RA(r_k, r′), then Ĩnc_ram(ρ1_o, r′) and Ĩnc_ram(ρ2_o, r′).
- **Outputs.**
  - Mosaic claims, in order: PI(ρ1_o ‖ r_k,0..3), PI(ρ2_o ‖ r_k,0..3), Inc_ram(ρ1_o ‖ r′), Inc_ram(ρ2_o ‖ r′).
  - Address claims, in order: RA(r_t), RA(r′), both on ramaddr with ρ = r_k. They are merged (5.0) in Trees A, and the merged claim is a product tree with L leaves (D = 2^⌈log2 L⌉, 32 for L = 20).

### 5.8 Shout (micro-ROM)

- **Table.** ROM(k, f) has rows k ∈ {0,1}^16, row k the code-table row at byte PC k ([RV64IMAC](rv64imac.md) C2), built from the image and the A mode. Jolt's code table has 2^w_f rows (J9 of [Jolt compatibility](jolt.md)).
  - **W bits.** The 212 W bits are the `rom-schema.json` `rom_w_fields` in order, each field low bit first ([RV64IMAC](rv64imac.md) C3).
  - **ROM blocks.** The W bits form four unpadded column groups, which are the z blocks virtual.rom0/1/2/3 in the same order:
    - rom0, f ∈ {0,1}^7: W bits 0..127 (live, strap, scause, ebreak, last, ra1, ra2, wd, use_imm, sub, sgn, jump, jalr, br_eq, br_lt, br_inv, mem, store, m1, m2, m3, mode, imm, pc4[0..12]);
    - rom1, f ∈ {0,1}^6: W bits 128..191 (pc4[13..16], target[0..59]);
    - rom2, f ∈ {0,1}^2: W bits 192..195 (target[60..63]);
    - rom3, f ∈ {0,1}^4: W bits 196..211 (mop, [the M extension](rv64m.md)).

    Column f of a ROM block is W bit (first bit of the block) + f.
  - Separate column groups hold the selectors q_kind (8), q_ld (8, last zero) and q_st (4).
- **Address.** a(t) = D.pc(t, bits 0..15), so RA(k, t) = eq(k, a(t)).
- **Claims (normative order, which fixes the γ indices).** The Shout stage takes every pool claim on rom0, rom1, rom2, rom3, q_kind, q_ld and q_st, in pool order:
  1. rom0, rom1, rom2, rom3 (Spartan, at (r_y[0..k) ‖ r_u) with k = 7, 6, 2, 4);
  2. Q_kind (shift Router), Q_ld (load Router), at their (η ‖ r′_t);
  3. Q_st (store Router), at its (η ‖ r′_t);
  4. rom0 from DL-A, then rom0 from DL-B, each at (κ_7 ‖ r′) of its layer (5.10);
  5. rom3 from the M Router, at (κ_4 ‖ r′_B) (only when the image has M operations: the M Router runs inside DL-B and
     its outputs follow DL-B's, [the M extension](rv64m.md) M7);
  6. rom0 from DL-C, at (κ_7 ‖ r′), then rom3 from DL-C, at (κ_4 ‖ r′).

  That is 12 claims, 11 for an image without M operations.
- **Protocol.** The verifier samples γ, one per claim (one site). With W(k, t) = Σ_i γ_i·eq(r_ti, t)·Val_i(k), where Val_i(k) = Σ_f eq(η_i, f)·ROM_i(k, f) and ROM_i is the column group of claim i, run
  Σ_{k,t} RA(k, t)·W(k, t)
  over k (16 rounds, degree 2), then t (n rounds, degree 2). The prover sends RA(r_k, r′_t).
- **Output.** RA(r_k, r′_t) goes to a product tree (16 leaves, D = 16), giving Mosaic claims on D.pc bits 0..15.
- **Verifier.** It builds the 2^16 rows from the image and the A mode, makes one pass over them (skipping the zero odd rows) with the eq table of r_k to sum every table column, then evaluates each claim's Val_i in O(its width) from those sums. One-hotness and nonemptiness hold by construction.

### 5.9 Order of stages

1. Statement absorption.
2. Commitment.
3. Virtual Spartan (5.1).
4. Next/boundary (5.2).
5. Shift Router (5.3) and load Router (5.4).
6. Fresh Inc_ram point and store Router (5.5).
7. RAM Twist (5.7).
8. **Trees A** (5.0). Input address claims, in order: the shift Router's Ẽ_σ (bits b[0..5]), the load Router's Ẽ_α (offset), the store Router's Ẽ_α (offset), RAM RA(r_t), RAM RA(r′). Merging joins the two RAM claims. The groups run in ascending D:
   - D = 4: load offset, store offset (leaf claims: Mosaic);
   - D = 8: shift amount (leaf claims on virtual.b, to DL-B);
   - D = 32: merged RAM RA (leaf claims on virtual.ramaddr, to DL-A).
9. **DL-A** (5.10): the bitwise layer on `and`, then the broadcast layer on {ramaddr}.
10. **DL-B** (5.10): the broadcast layer on {xa, b}.
11. Register Twist (5.6).
12. **Trees B** (5.0). Input: RA_1(r_t), RA_2(r_t), WA(r_t), WA(r′). Merging joins the two WA claims. One group, D = 8: RA_1, RA_2, merged WA (6 leaves each; leaf claims on virtual.ra1, ra2, wa, to DL-C).
13. **DL-C** (5.10): the broadcast layer on {ra1, ra2, wa, mode_guard, static_cause}.
14. Shout (5.8), then the Shout product tree (D = 16, one group).
15. Mosaic batching (7.1–7.2).
16. PCS opening of G̃(r_G) = v_G (7.3).

The M extension inserts its stages (the M Router after the load Router, the M table's Spartan, definition layers, coverage reduction, BitZ and Trees M) as [the M extension](rv64m.md) and [BitZ](bitz.md) specify.

Every stage consumes only claims produced earlier. Every claim is absorbed before the coefficients that batch it.

**Claim flow.** The stage order is the reverse of the semantic dependency order of the virtual-defined columns ([eei.md](eei.md) Lemma B): a claim on a defined column produces claims on its sources, which a later stage owns.

| Stage | Takes claims from | Produces claims for |
| --- | --- | --- |
| Spartan | — | Mosaic, Next, Routers, DL-A, DL-B, DL-C, register Twist, Shout |
| Routers | Spartan (rx, ly) | Shout (Q), DL-B (XA), Trees A (E), RAM Twist (ramrv), register Twist (store rv2), Mosaic |
| RAM Twist | Routers | Mosaic, Trees A |
| Trees A | Routers, RAM Twist | Mosaic (offset bits), DL-B (b[0..5]), DL-A (ramaddr bits) |
| DL-A | Spartan (and, ramaddr), Trees A | DL-B (xa, b), Shout (rom0), Mosaic (carry[3..22], memory_access) |
| DL-B | Spartan, shift Router, Trees A, DL-A | register Twist (rv1, rv2), Shout (rom0) |
| Register Twist | Spartan, store Router, DL-B | Mosaic, Trees B |
| Trees B | register Twist | DL-C (ra1, ra2, wa bits) |
| DL-C | Spartan, Trees B | Shout (rom0, rom3), Mosaic (static_trap, mem_fault, halt, we) |
| Shout and its tree | Spartan, Routers, DL-A, DL-B, DL-C | Mosaic (pc[0..15]) |

#### 5.9.1 Shared cycle rounds for raw RV64IMAC

For historical comparison, the retired raw-image prover used the following shorter schedule. It uses
`magnetar/rv64imac/shared-cycles` as the spec version in the parameter-set digest, so a proof under one schedule never
verifies under the other. The verifier selects the schedule. It changes three places; every other stage, the commitment
layout, the execution statement and the boundary conditions are as in 5.9.

**1. Shared cycle rounds (replaces entries 4–6 and DL-A's bitwise layer).**
1. Draw Next's three batching coefficients. Run the shift, load and store Router local rounds in that order, including
   the store Router's fresh increment point and claim before its local rounds, then the bitwise layer's 6 bit rounds
   (5.10.3 step 2, the bit variables only). Each leaves one claim on a sum over the same n cycle variables as Next.
2. Draw five independent coefficients γ over K, in Next, shift, load, store, bitwise order, after all five starting
   claims are fixed by the transcript. Run one sumcheck of degree at most five on their weighted sum, with three
   grinding bits per round. Members of lower degree contribute zero coefficients above their degree (the compressed
   messages of 5.0 are linear in the round polynomial and the running claim, so the batch's message is the γ-weighted
   sum of the members').
3. Send the shift, load, store and bitwise (x̃a, b̃) terminal values, then Next's, at the common cycle point. The verifier
   checks the weighted terminal identity, each term the terminal expression of its own reduction. Route every resulting
   claim to its original consumer; the bitwise layer's xa and b claims enter the pool right after the Routers' claims
   (so DL-B's list holds them before the claims of later stages). Draw the Next boundary points after the terminal values
   (3 grinding bits without M operations, where RAM Twist's γ follows them with nothing absorbed between; 2 with M
   operations).

Soundness: for fixed starting claims and summands, a nonzero vector of claim errors cancels with probability at most
1/|K| over γ; each shared round loses at most 5/|K|.

**2. Trees without merge sumchecks.**
- Trees A: the verifier draws γ ∈ K (one site, 1 grinding bit: the lockstep's first γ follows it with nothing absorbed
  between, so it heads a squeeze run of loss 2, [fiat-shamir.md](fiat-shamir.md) "Shared-cycle schedule"). RAM Twist's two RA claims (at r_t and r′, same bits and
  ρ) become one weighted address claim Σ_u (eq(r_t, u) + γ·eq(r′, u))·RA_ρ(u) = v_t + γ·v′, whose tree's root layer uses
  that weight (the general root weight of the M extension's R6). As for the merge (5.0), if only the first claim is false
  the combination is false for every γ, otherwise it is a nonzero affine function of γ (loss 1).
- Trees B: the two WA claims are not merged; they are two trees of the D = 8 group.

**3. Lockstep tree batches (Trees A).** Every Trees A tree (the RAM tree above, the shift amount, the load and store
offsets) runs in one batch, ordered by D descending (stable). At step s = 0, 1, … every tree with log2 D > s is s layers
below its root, so it has s index variables and n cycle variables: one sumcheck per step (degree 3, the group batching
of 5.0 with one γ per active tree, then the child pairs and one σ per active tree) serves every active tree. A tree whose
last layer was step s opens its leaves (5.0 "Leaf opening") at the start of step s + 1, before that step's γ; the deepest
trees open theirs after the last step. With equal D this is exactly the group batching of 5.0. Each tree's reduction is
the one of 5.0, so the soundness loss per step is 3/|K| per round, as for a group.

**4. The M block (with M operations).** The input-free M stages, M-Spartan (5a, batched with CPU Spartan: paragraph 6), the product relation (5b) and the
pair table's stage ([BitZ](bitz.md) M16), run right after CPU Spartan, before the shared stage. DL-M1 (5c) is then a
member of the shared batch: its γ draw (1 grinding bit: it heads a squeeze run with the batching coefficients) runs
after the bitwise layer's bit rounds, its coefficient comes last among the
batching coefficients, and its source values are sent after the bitwise layer's; its κ draws come after Next's boundary
points; its output claims enter the pool right after the bitwise layer's. DL-M1 sums over the M table's ℓ ≤ n row
variables, so it is **zero-extended**: the member is Π_{j<n−ℓ}(1 + y_j)·g(x) over n variables, the n − ℓ padding
variables (none at ℓ = n) bound first. Its claim is unchanged (Σ_y Π(1 + y_j) = 1); during the padding rounds its round polynomial is
P·c·(1 + X) with P = Π(1 + r_j) over the padding challenges so far (compressed: c0 = P·c); afterwards its messages are
scaled by P, and its terminal value is P·(its final value at the last ℓ shared challenges). (Scaling the claim by
2^{n−ℓ}, the usual padding over large-characteristic fields, would be 0 in K.) A zero-extended member is a sumcheck of the
same degree over n variables, so the loss per round is unchanged.

**5. DL-M2 inside RAM Twist's read checking.** DL-M2 (5d) takes its claims from the pool right after the shared stage
and joins RAM Twist's read-checking sumcheck (5.7 step 1, n + L rounds) as a member zero-extended by its first
n + L − ℓ variables. Order: DL-M2's γ draw; the member's coefficient β (one site, 1 grinding bit: it heads a squeeze run with RAM Twist's γ); RAM Twist's γ and
rounds, the batch's message being RAM Twist's plus β times the member's (scaled by its padding factor as above), the L
address rounds now at degree 3 (grinding as for degree 3); RAM Twist's terminal values and PI values; DL-M2's source
values; then Val evaluation (5.7 step 2) and DL-M2's κ draws. The verifier checks one final identity: RAM Twist's
read-checking expression plus β·Π_{j<n+L−ℓ}(1 + r_j)·(DL-M2's final value at the last ℓ challenges). β is drawn after
DL-M2's claim and before RAM Twist's γ: if RAM Twist's inputs are wrong the batched claim's error is a nonzero affine
function of RAM Twist's γ, otherwise it is β times DL-M2's error (loss 2 in total). DL-M2's output claims enter the pool
and the Mosaic list right after RAM Twist's read checking and Val evaluation complete, before RAM Twist's own Mosaic
claims; the row merge then follows.

**Mosaic list under this schedule (normative order).** CPU Spartan's direct Z_b; with M operations M-Spartan's (the
batched Spartan's second instance, paragraph 6) and the pair table's committed claims; Next and boundary; DL-M1's committed claims (with M operations); the store Router's
(Inc_ram, memory_access); DL-M2's committed claims (with M operations); RAM Twist's; then the remaining items of R 7.2 in
their order (Trees A leaves in the lockstep's opening order — the D = 4 trees, the D = 8 tree, then the RAM tree —, DL-A,
DL-B, the M Router's D.rest0, register Twist, then paragraph 7's lockstep batch in its opening order (Trees B, whose
leaf claims are virtual, then Trees M and the pair table's tree), DL-C, Shout and its tree). It differs from the separate schedule's list ([the M extension](rv64m.md) M11) by the M-Spartan claims preceding Next's,
DL-M1's and DL-M2's claims moving to the positions above, and (with M operations, paragraph 7) Trees M's and the pair
table's tree's leaf claims moving from right after D.rest0 to right after register Twist's claims.

Losses are written over |K|; the challenges are drawn from the challenge set S of [fiat-shamir.md](fiat-shamir.md), so
each bound reads with |S| in place of |K|.

**6. One Spartan for the CPU and the M table (with M operations).** CPU Spartan (5.1: n cycle variables, 7 F2 and 5
F2^128 row variables, 10 z variables) and M-Spartan ([the M extension](rv64m.md) M6: ℓ ≤ n row variables, 8, 4 and 11)
run as one batched Spartan at CPU Spartan's place. Each instance keeps its own τ, λ, ρ, points and outputs; every
sumcheck phase of the two runs as one sumcheck over the larger instance's variables, the smaller zero-extended (padding
variables bound first, as in paragraph 4: during padding its round polynomial is P·c·(1 + X), afterwards its messages and
terminal are scaled by P = Π(1 + r_j)). The transcript, in order:
1. τ_CPU (n + 12 elements, ⌈log2(n + 12)⌉ grinding bits), then τ_M (ℓ + 12 elements, ⌈log2(ℓ + 12)⌉ bits).
2. F2^128 row phase: 5 rounds (degree 3, 2 bits) of the sum of the two instances' row-phase sums (5.1 step 2), M's
   zero-extended by its first row variable, on the claim 0 + 0. The prover sends c_M, M's row-phase claim at its row
   point (the last 4 challenges); the verifier sets c_CPU = (final value) + (1 + r_0)·c_M. The CPU, which has the most
   row variables, is not padded, so no padding factor is divided by.
3. One site of three elements (λ_CPU, λ_M, β_cyc), 1 grinding bit.
4. Cycle phase: n rounds (degree 3, 2 bits) of G_CPU + β_cyc·Π_{j<n−ℓ}(1 + u_j)·G_M on the claim c_CPU + β_cyc·c_M,
   where G_X is instance X's cycle-phase summand (5.1 step 4) with its own λ_X, e_128,X and τ_u,X.
5. The CPU's (S_2, a_128, b_128, c_128), then M's. The verifier checks the final value against
   T_CPU(r) + β_cyc·P_M·T_M(r_{n−ℓ..}), T_X the expression of 5.1 step 5.
6. β_F2 (one element, 0 bits); F2 row phase: 8 rounds (degree 3, 2 bits) of (1 + y_0)·F_CPU + β_F2·F_M on the claim
   S_2,CPU + β_F2·S_2,M (F_X the summand of 5.1 step 6; the CPU's 7 row variables zero-extended by the first).
7. The CPU's (a_2, b_2, c_2), then M's; the verifier checks the final value against the β_F2-combination of 5.1 step 6's
   terminal expressions, the CPU's scaled by its padding factor.
8. ρ = (ρ_CPU, ρ_M), one site of 6 + 6 elements (0 bits); inner phase: 11 rounds (degree 2, 1 bit) of
   (1 + y_0)·W_CPU·z̃_CPU + W_M·z̃_M on the claim Σ ρ_CPU·v_CPU + Σ ρ_M·v_M (5.1 step 8 per instance; ρ already batches).
9. The CPU's Z_b, then M's (5.1 step 9 per instance, each with its own const and public blocks); the verifier checks the
   final value against P_CPU·W̃_CPU·z̃_CPU at r_y,1.. plus W̃_M·z̃_M at r_y.

The CPU's claims, then M's, are routed as before: they enter the pool and the Mosaic list in the order they had when
M-Spartan ran right after CPU Spartan (nothing is routed between the two), so every consumer receives the same claim
list. The 4 + ℓ + 7 + 10 = ℓ + 21 rounds of the smaller instance in each phase are saved, and M-Spartan is no longer a
stage of its own.

*Soundness.* Every round has the degree of the phase it is in (3, or 2 for the inner phase); a zero-extended member is a
polynomial of the same degree over the batch's variables whose sum is the member's (Σ_y Π(1 + y_j) = 1 for each
padding variable), so each round loses at most degree/|K| whatever P is (a challenge r_j = 1 makes P = 0, which removes
the member from the rest of the phase: that is one event of the round's polynomial identity, already inside the round's
bound, and no step divides by P). For a false statement:
- *τ.* Each instance's zero-check H_X(τ_X) = Σ_x eq(τ_X, x)·R_X(x) of its F2^128 relation is the multilinear extension of
  its residuals R_X. Both relations have a padding row (23 < 2^5 and 14 < 2^4 rows; prover and verifier check this),
  where R_X vanishes at every cycle, so a nonzero H_X is not constant. If H_M ≠ 0 then for any τ_CPU,
  H_CPU(τ_CPU) + H_M(τ_M) = 0 is a nonzero polynomial equation in τ_M (loss ℓ + 12 at τ_M's site, the conservative count
  of 5.1); if H_M = 0 and H_CPU ≠ 0 the sum is H_CPU(τ_CPU), nonzero but with loss n + 12 at τ_CPU's site. So the
  coefficients (1, 1) of step 2 lose nothing beyond the two τ sites (both claims are the constant 0, fixed before any
  challenge).
- *Row phase.* A false 0 + 0 survives the 5 rounds with loss 3 per round. Afterwards the verifier's (c_CPU, c_M) satisfy
  c_CPU + P_M·c_M = (true value) when the final value is true; c_M is absorbed before step 3.
- *Step 3.* With the errors δ_X = (claimed c_X) − (true row value of X) and H2_X the F2 zero-check of X at τ_X, the batched
  cycle claim's error is (λ_CPU·H2_CPU + δ_CPU) + β_cyc·(λ_M·H2_M + δ_M), a polynomial of total degree 2 in the site's
  three elements, which are drawn after everything it depends on is absorbed; it is the zero polynomial only if every
  H2_X and δ_X vanishes. Loss 2 (1 grinding bit); this replaces the two λ sites of loss 1.
- *Cycle phase.* Loss 3 per round. Its terminal identity uses only the values of step 5, which are absorbed before
  β_F2; if the identity holds with a wrong value, either S_2,X is wrong, and the F2 row phase starts from a false claim
  except with probability 1/|K| over β_F2 (drawn after both S_2), or an (a, b, c)_128,X is wrong and enters the inner
  claim below.
- *F2 row phase.* Loss 3 per round; its terminal values (step 7) are absorbed before ρ.
- *Inner phase.* The claim Σ ρ·v over the twelve values is false except with probability 1/|K| if any value is wrong
  (one site of loss 1, replacing the two ρ sites); loss 2 per round; the Z_b values are absorbed before any later
  challenge and become the claims of 5.1 step 9, which later stages discharge.
- No step uses integer arithmetic or scales by 2^k: the padding factors are products of (1 + r_j), the coefficients are
  challenges or 1.
- The schedule binding of this section (the spec version in the parameter-set digest) is unchanged, so a proof of one
  schedule never verifies under the other.
In total the batched Spartan has the losses of the two Spartans minus the removed rounds' (12 + 3ℓ + 21 + 20 = 3ℓ + 53),
plus β_F2's 1, minus one ρ site's 1: ΣL is lower by 3ℓ + 53.

*Completeness.* Each instance's prover runs unchanged on the batch's challenges; its messages satisfy its own sumcheck
identities, so the weighted sums of the zero-extended messages satisfy the batch's (the compressed messages are linear
in the round polynomial and the running claim), its terminal values are its true values at its point, and the
verifier's c_CPU equals the CPU's own row-phase claim because the final value is exactly c_CPU + P_M·c_M.

**7. Trees M in lockstep with Trees B (with M operations).** Trees M (the M Router's weighted address claim on the M
table's τ bits, ℓ row variables, D_M = 2^⌈log2 n⌉) and, with a pair table, the pair table's tree (ℓ′ slot variables)
output only to the Mosaic list, so they move from DL-B's place to Trees B's and run in one lockstep batch with Trees B's
group(s) (n cycle variables, D = 8). This generalizes paragraph 3 to trees on their own planes, column maps and
cycle-variable counts n_j. The batch's trees are ordered deepest first (stable on the list Trees M, the pair table's
tree, Trees B's trees). At step s = 0, 1, …, every tree with log2 D_j > s is active, with s index variables and its n_j
cycle variables:
1. The trees whose last layer was step s − 1 open their leaves (5.0 "Leaf opening"), in list order.
2. γ: one coefficient per active tree, one site (0 grinding bits).
3. One sumcheck of s + N_s rounds (degree 3, 2 bits each), N_s = max n_j over the active trees, of Σ_j γ_j·(tree j's layer
   sum of 5.0, its root layer with its general weight), where tree j is zero-extended by N_s − n_j cycle variables placed
   right after the s index variables: its member is Π_{k∈pad}(1 + y_k)·g_j(i, u_j), whose sum is g_j's; during those
   rounds its round polynomial is P·c·(1 + X) and afterwards its messages are scaled by P = Π(1 + r_k).
4. The child pairs of every active tree, one message, in list order. The verifier checks
   final = Σ_j γ_j·P_j·W_j(r_j)·left_j·right_j, where r_j is the step's point without tree j's padding coordinates and W_j
   is eq at tree j's current point (at step 0 its root weight).
5. σ: one per active tree, one site (1 grinding bit); tree j continues at (σ_j ‖ r_j).
The deepest trees open their leaves after the last step. With equal n_j this is paragraph 3's lockstep; with one tree it
is that tree's reduction.

The leaf claims enter the Mosaic list (Trees M's and the pair table's are committed: M.T, P.T) and the pool (Trees B's are
virtual, for DL-C) in the opening order: Trees B's at the start of step 3, then Trees M's, then the pair table's tree's.
The pool order of DL-C's claims is unchanged (no other claim enters the pool between register Twist and Trees B); the
Mosaic list changes as stated in the paragraph above.

*Soundness.* Every round of a step has degree 3 (each member is eq·left·right in its variables; a padding variable adds
degree 1 to a product whose other factors are constant in it), so a round loses 3/|K|; P = 0 (some r_k = 1) is an event
of the round's own polynomial identity, and no step divides by P. γ is drawn after every active tree's current claim is
fixed (the input claims, or the previous step's child pairs and σ, all absorbed); for a nonzero error vector the γ
combination vanishes with probability 1/|K| (loss 1 per site). The child pairs are absorbed before σ, and the leaf values
before the next γ; each tree's reduction is 5.0's, so a false leaf claim of any tree is caught by its leaf check
(β-free: the check is per tree). No step uses integer arithmetic or 2^k scaling. The schedule binding is unchanged.
Relative to running Trees M and the pair table's tree alone (after DL-B), the batch removes their rounds of the steps it
shares with Trees B (each merged step has s + N_s rounds instead of (s + n) + (s + ℓ) [+ (s + ℓ′)]) and their γ and σ
sites of those steps (merged into one site each).

*Completeness.* Each member's prover runs unchanged on the batch's challenges; the zero-extended messages and the
weighted sum satisfy the batch identity exactly (5.0's compressed messages are linear), and each tree's child values and
leaves are the true ones at its own point, which is exactly what the verifier's check of step 4 and the leaf checks use.

Together this saves 3n cycle rounds (shared rounds), 6 + n rounds (the bitwise layer), 2ℓ rounds (DL-M1, DL-M2), two merge
sumchecks, five tree layers of Trees A, ℓ + 21 Spartan rounds and Trees M's stage of its own (with M operations); the
39 local Router rounds stay.

### 5.10 Definition layers

A definition layer owns the claims on virtual-defined blocks. It reduces them, by one sumcheck, to claims on the columns the definitions read.

#### 5.10.1 Virtual-defined blocks and layer membership

- **Blocks.** A virtual-defined block B is a `layout.json` block of width 2^{lw_B} whose `used` columns (the block's `columns` list, u_B of them) all have `dag.json` definitions marked `virtual: true`. Column k < u_B of B has definition F_{B,k}:
  - product: F_{B,k} = (⊕A)·(⊕B) ⊕ (⊕offset);
  - select: F_{B,k} = ⊕_j (⊕guard_j)·(⊕source_j).

  Here ⊕ of a column list is the sum in K of its column values, and the const column has value 1. F_{B,k} is a polynomial of degree ≤ 2 with coefficients in F2.
- **Semantics.** For every cycle u, V_{B,k}(u) = F_{B,k}(z(u)) for k < u_B, and V_{B,k}(u) = 0 for u_B ≤ k < 2^{lw_B}. **Padding columns are identically zero by definition**, and every sum over k below runs over k < u_B only: a claim's weights eq(ρ, k) for k ≥ u_B are ignored. A claim on B states Ṽ_B(ρ, r) = Σ_u eq(r, u)·Σ_{k<u_B} eq(ρ, k)·V_{B,k}(u).
- **The blocks** (for every cycle u):

| Block | Width (used) | Definition of column k |
| --- | --- | --- |
| xa | 64 (64) | (1 ⊕ br_eq)·rv1_k |
| b | 64 (64) | select(br_eq: rv1_k ⊕ rv2_k; use_imm: imm_k; 1 ⊕ br_eq ⊕ use_imm: rv2_k) |
| and | 64 (64) | xa_k·b_k |
| ramaddr | 32 (L = 20) | memory_access·(xa_{k+3} ⊕ b_{k+3} ⊕ rom.sub ⊕ br_eq ⊕ carry[k+3]) = g_mem·s_{k+3} |
| ra1 | 8 (6) | (1 ⊕ halt)·rom.ra1_k ⊕ [k ∈ {1, 3}]·halt (i.e. ⊕ halt·[10]_k) |
| ra2 | 8 (6) | (1 ⊕ halt)·rom.ra2_k |
| wa | 8 (6) | we·rom.wd_k |
| mode_guard | 16 (12) | n·rom.mode_k, n = (1 ⊕ halt) ⊕ static_trap ⊕ mem_fault |
| static_cause | 4 (4) | (1 ⊕ halt)·rom.scause_k |

  ROM fields (br_eq, use_imm, imm, sub, ra1, ra2, wd, mode, scause) are columns of virtual.rom0; `active` is the linear form 1 ⊕ halt. `dag.json` is normative for the exact column lists.
- **Layer membership (normative).**
  - **DL-A** = {and (bitwise layer, 5.10.3), ramaddr (broadcast layer)}, run in this order;
  - **DL-B** = {xa, b} (broadcast layer);
  - **DL-C** = {ra1, ra2, wa, mode_guard, static_cause} (broadcast layer).

  The `dag.json` `owner` strings (`dl.operands`, `dl.and`, `dl.addresses`, `dl.control`) are informative; they do not define the layers (ramaddr and ra1 share `dl.addresses` but belong to DL-A and DL-C).
- **Well-formedness** (checked by the implementation for the emitted circuit; true for `ram20`):
  1. *Broadcast form.* For a broadcast block, a product's A list is the same for every k (the guard G), or its B list is; a select's guard lists are the same for every k. So V_{B,k} = Σ_t G_t·S_{t,k} ⊕ O_k with guards G_t independent of k.
  2. *Bitwise form.* The and block has A_k = {xa_k}, B_k = {b_k} and no offset, for all 64 k; xa and b are full 64-column blocks with xa_k at base(xa) + k and b_k at base(b) + k.
  3. *Sources.* Every column a definition reads is the const column, a committed column, or a column of a virtual block owned by a stage that runs after the layer (5.9). No definition reads a public column.

#### 5.10.2 Broadcast layer

Input: the layer's claim list c_1 … c_m (5.10.4), claim c_i on block B_i at (ρ_i ‖ r_i), ρ_i ∈ K^{lw_{B_i}}, r_i ∈ K^n, value v_i.

1. **Batching.** The verifier samples γ ∈ K^m, one per claim in list order (one site, 0 grinding bits).
2. **Sumcheck.** One sumcheck over u ∈ {0,1}^n (n rounds, degree 3, low variable first) proves
   Σ_i γ_i v_i = Σ_u Σ_i γ_i·eq(r_i, u)·Σ_{k<u_{B_i}} eq(ρ_i, k)·F_{B_i,k}(z̃(u)),
   where z̃_c is the multilinear extension in u of column c. It ends at r′ ∈ K^n with final claim e.
3. **Source values.** The source-column set S of the layer is defined as follows:
   - take every column listed in the definition of every used column of **every** block of the layer, whether or not the block has a claim (A, B and offset lists, or guard and source lists);
   - remove the const column;
   - replace every column of a virtual block by all 2^lw columns of its block, padding included;
   - sort by z index, ascending.

   The prover sends ζ_c = z̃_c(r′) for every c ∈ S, in this order.
4. **Final check.** The verifier sets ζ_const = 1 and checks
   e = Σ_i γ_i·eq(r_i, r′)·Σ_{k<u_{B_i}} eq(ρ_i, k)·F_{B_i,k}(ζ).
5. **κ draws.** Let W be the distinct widths lw of the virtual blocks in S, ordered by the first block of that width in ascending z. For each lw ∈ W, in order: ⌈log2 lw⌉ grinding bits (0 if lw ≤ 1), then the verifier samples κ_lw ∈ K^lw (one site). All κ sites come after all source values are absorbed. Every virtual source block of width lw uses κ_lw.
   The **last** κ site of a layer grinds ⌈log2(lw + 1)⌉ bits instead, because no message follows it and its squeeze run also holds the next stage's batching γ (loss 1); every other κ site keeps ⌈log2 lw⌉. This is ⌈log2 L_run⌉ of the run each site opens ([the M extension](rv64m.md) M10 item 3): DL-A and DL-B κ_6: 3 bits; DL-C κ_7: 3 bits; DL-C κ_4: 3 bits (its run with Shout's γ has loss 5).
6. **Output claims**, in ascending z over S:
   - a committed column c, offset o in component p: the column claim p̃(bits(o) ‖ r′) = ζ_c (Mosaic);
   - a virtual source block B′ (at its first column): the claim Ṽ_{B′}(κ_{lw(B′)} ‖ r′) = Σ_{k<2^{lw}} eq(κ_{lw(B′)}, k)·ζ_{base(B′)+k}, computed by the verifier (pool).

**Why one κ per width suffices (intersection argument).** Suppose the final check passed and some sent values of virtual source blocks of width lw are wrong. Let B_1 … B_m be those blocks, and P_j(κ) = Σ_k eq(κ, k)·(ζ_{B_j,k} − z̃_{B_j,k}(r′)). Each P_j is a nonzero multilinear polynomial in κ ∈ K^lw, fixed before κ is sampled (step 3 precedes step 5), so Pr[P_j(κ_lw) = 0] ≤ lw/|K|. The output claim on B_j is false iff P_j(κ_lw) ≠ 0. The prover escapes only if every output claim is true, which is the intersection ∩_j {P_j(κ_lw) = 0} ⊆ {P_1(κ_lw) = 0}, of probability at most lw/|K|. It is an intersection, not a union, so sharing κ_lw among m blocks costs loss lw, not m·lw, and ⌈log2 lw⌉ grinding bits meet the per-query target. Wrong committed source values give false Mosaic claims directly, with no challenge.

**Implementation freedom (transcript-invariant).**
- *Merging.* A prover or verifier may merge the claims on one block at one cycle point into weights W(k) = Σ_i γ_i eq(ρ_i, k). This is an exact rewrite of steps 2 and 4.
- *Select rewrite.* A select whose guard lists sum (as column sets modulo 2) to {const} may be evaluated as s_last ⊕ ⊕_{j<last} g_j·(s_j ⊕ s_last). Then G̃_last = 1 + Σ_{j<last} G̃_j as polynomials, so the summand of step 2, the set S and the value of step 4 are unchanged. The rewrite is optional; it changes no transcript byte.

#### 5.10.3 Bitwise layer

The bitwise layer owns the and block (V_k = xa_k·b_k, 64 columns).

1. **Input.** Exactly one claim on and: Spartan's Z_b, at (ρ ‖ r) with ρ ∈ K^6, r ∈ K^n, value v. The verifier rejects any other count.
2. **Sumcheck.** One sumcheck over (k, u) ∈ {0,1}^6 × {0,1}^n, the 6 bit variables first, then the n cycle variables (6 + n rounds, degree 3), proves
   v = Σ_{k,u} eq((ρ, r), (k, u))·x̃a(k, u)·b̃(k, u),
   where x̃a and b̃ are the (6+n)-variate block MLEs. It ends at (ρ″, r′) with final claim e. There is no batching coefficient and no κ.
3. The prover sends x̃a(ρ″, r′), then b̃(ρ″, r′). The verifier checks e = eq((ρ, r), (ρ″, r′))·x̃a·b̃.
4. **Outputs**, in order: the claim on xa at (ρ″ ‖ r′), then the claim on b at (ρ″ ‖ r′). Both go to the pool (DL-B).

#### 5.10.4 The layer runs

The claim lists follow from the pool rule (5.0). For `ram20` they are as follows; Z_b claims are Spartan's (5.1), "leaf t" is the column claim of tree leaf t at (bits(t) ‖ ρ″) of its tree group.

**DL-A** runs the bitwise layer (input: the and Z_b claim), then the broadcast layer on {ramaddr}:

| Item | Value |
| --- | --- |
| Input claims (21) | ramaddr Z_b; ramaddr leaves t = 0..19 (Trees A, D = 32) |
| S (277 values) | virtual.rom0 (z 0..127), carry[3..22] (z 130..149, D.rest0 offsets 2..21), virtual.xa (576..639), virtual.b (640..703), memory_access (969, D.rest2 offset 1) |
| κ sites | κ_7 (rom0), then κ_6 (xa and b) |
| Output claims | rom0 at (κ_7 ‖ r′) → Shout; carry[3..22] → Mosaic; xa at (κ_6 ‖ r′), b at (κ_6 ‖ r′) → DL-B; memory_access → Mosaic |

**DL-B** runs the broadcast layer on {xa, b}:

| Item | Value |
| --- | --- |
| Input claims (13) | xa Z_b; b Z_b; shift Router XA; b leaves t = 0..5 (Trees A, D = 8); bitwise xa; bitwise b; DL-A xa; DL-A b |
| S (256 values) | virtual.rom0 (z 0..127), virtual.rv1 (256..319), virtual.rv2 (320..383) |
| κ sites | κ_7 (rom0), then κ_6 (rv1 and rv2) |
| Output claims | rom0 at (κ_7 ‖ r′) → Shout; rv1, rv2 at (κ_6 ‖ r′) → register Twist |

**DL-C** runs the broadcast layer on {ra1, ra2, wa, mode_guard, static_cause}:

| Item | Value |
| --- | --- |
| Input claims (23) | mode_guard Z_b; ra1 Z_b; ra2 Z_b; wa Z_b; static_cause Z_b; ra1 leaves t = 0..5, ra2 leaves t = 0..5, wa leaves t = 0..5 (Trees B, D = 8) |
| S (148 values) | virtual.rom0 (z 0..127), static_trap (883, D.rest1 offset 3), mem_fault (890, D.rest1 offset 10), halt (970, D.halt), we (971, D.rest3), virtual.rom3 (976..991) |
| κ sites | κ_7 (rom0), then κ_4 (rom3), 3 grinding bits each |
| Output claims | rom0 at (κ_7 ‖ r′), rom3 at (κ_4 ‖ r′) → Shout; static_trap, mem_fault, halt, we → Mosaic |

The Z_b claims enter each list in ascending block base, not in the layer's block order.

## 6. Verifier work

The verifier evaluates:
- the R2 and R128 matrix MLEs;
- R̃_sh, R̃_ld and R̃_st;
- K̃ (Next) and LT̃;
- register M0 and the public RAM M0;
- the ROM columns at r_k (the 2^16-row code table built from the image, with premises P1–P5 and the image-domain check, and one pass over it for Shout);
- the boundary and public-output values;
- the definitions F_{B,k} at the sent source values and the eq weights of every definition-layer claim (O(Σ claims·64 + |S|) per layer), and the bitwise final identity.

All of this is linear in the code table (2^16 rows), the public memory (at most 2^13 + 16 words) and n, plus the fixed tensor evaluations (O(2^15)). The PCS evaluates its own claim weights (7.3).

## 7. Mosaic batching and the PCS claim

### 7.1 Lift

Every claim p̃_i(x_i) = v_i on a component becomes G̃(x_i ‖ s_i) = v_i.

### 7.2 Batch

Sample independent α_i, one per claim of the Mosaic list in list order (one site), and run one sumcheck over the n+8 variables of G (degree 2), the 7 low variables first, then the n+1 high ones:
Σ_i α_i v_i = Σ_x (Σ_i α_i eq(x_i ‖ s_i, x))·G(x).
This yields r_G and the prover's value G̃(r_G) = v_G, which the verifier checks at the end. v_G is the last frontend message; (r_G, v_G) is the PCS claim (7.3).

**Mosaic list (normative, `ram20`; 72 claims for an image without M operations).** Claims are appended in production order (5.0):
1. Spartan Z_b claims on the direct blocks, ascending base: D.rest0, D.pc, D.rest1, D.cause, D.rest2, D.halt, D.rest3 (7).
2. Next: D.pc, D.cause, D.halt at r′; then the boundary claims D.pc(0), D.cause(0), D.halt(0), D.halt(T−1), D.cause(T−1) (8).
3. Store stage: Inc_ram(ν_o ‖ ν_t), then memory_access at the store Router's r′_t (2).
4. RAM Twist: PI(ρ1_o ‖ r_k,0..3), PI(ρ2_o ‖ r_k,0..3), Inc_ram(ρ1_o ‖ r′), Inc_ram(ρ2_o ‖ r′) (4).
5. Trees A, group D = 4: load-tree offset bits 0, 1, 2, then store-tree offset bits 0, 1, 2 (6).
6. DL-A: carry[3], …, carry[22], then memory_access (D.rest2 offset 1) (21).
7. Register Twist: Inc_reg(r_y[0..6) ‖ r_t), then Inc_reg(ν_q ‖ r′) for the value points r_y[0..6), ξ_{0..5}, κ_6 (4).
8. DL-C: static_trap, mem_fault, halt, we (4).
9. Shout tree: D.pc bits 0, …, 15 (16).

The M stages and design C append their claims as [the M extension](rv64m.md) and [BitZ](bitz.md) specify (87 + n claims for the full operation set).

### 7.3 The PCS claim: width-1 hand-off

Mosaic's claim goes to the PCS directly, with no ring switching in between. Under Akita:

1. **The statement.** The PCS opens one Akita `BinaryWordClaim` on polynomial P under the descriptor of 4.3 (ℓ = 1): point r_G (n+8 coordinates, each 16 bytes LE in raw polynomial-coefficient order, 7.2's order: r_G[0..7) the bit coordinates, r_G[7..n+8) the carrier coordinates) and value v_G. Akita admits exactly 7 + (n+1) coordinates for this descriptor and rejects any other polynomial identifier.
2. **Why it is the same polynomial.** By 4.3, Akita's width-1 word MLE of P at r_G is Σ_{u ∈ {0,1}^(n+8)} eq(r_G, u)·G(u) = G̃(r_G). The claim the PCS proves is therefore exactly the claim Mosaic's verifier accepted; no reduction runs between them.
3. **What the PCS does with it (informative; the PCS specification and the security report own it).** Akita's carrier field switch sends the 128 row partials q_k of P at the carrier point r_hi = r_G[7..], and its verifier first checks v_G = Σ_{k<128} X^k·L(q_k), with the public F2-linear L(x) = Σ_{s<128} bit_s(x)·eq(r_lo, s), r_lo = r_G[0..7). This check is made on the PCS's own partials, with no new random test. The PCS then batches the partials, runs its (n+1)-round sumcheck and ends in the GF(2^162) whole-carrier terminal its root authenticates, exactly as for a width-128 claim; only L and the claim's point arity differ.
4. **Costs.** The frontend sends no ring-switching message and draws no ring-switching challenge ([fiat-shamir.md](fiat-shamir.md)).

Under the hash backends (binary WHIR, flock) the same claim is opened by the backend's own opening behind the seam (J10 of [Jolt compatibility](jolt.md)).

## 8. Transcript and proof framing

Transcript: jolt-transcript Keccak full-prefix Fiat–Shamir. The PCS opening uses the same transcript.

**Absorbed in order:**
1. the domain separator `magnetar/rv64imac/1` (under the Jolt-compatible parameter set, Jolt: `magnetar/jolt/3`, J13 of [Jolt compatibility](jolt.md));
2. the parameter set identity (32-byte digest, with the spec version `magnetar/rv64imac` and the A mode, [RV64IMAC](rv64imac.md) C8);
3. the program image digest;
4. the public initial memory digest;
5. the public output (u64 LE);
6. the PCS commitment (the backend's canonical encoding).

Every prover message is then absorbed in order.

**Grinding** precedes each challenge site in [fiat-shamir.md](fiat-shamir.md). The nonce is the jolt-transcript `grind` nonce: it is absorbed as a u64 LE word and written to the NARG string in canonical LEB128. A site with 0 grinding bits absorbs and writes nothing.

**Challenges.** A site draws its m challenges as one jolt-transcript `challenge_vector(m)`; a sumcheck round challenge is m = 1, and a site with m = 0 (a merge group of one claim, κ_0) draws nothing. The sites and their order are the ones of sections 5 and 7, in the stage order of 5.9.

**Proof bytes** are the exact NARG string of the transcript (under [Jolt compatibility](jolt.md) with an M table, the proof is `u64 LE len(L_M) ‖ L_M ‖ u64 LE len(L_TM) ‖ L_TM ‖ N`: the M lane's NARG string L_M, the Trees M lane's L_TM and the main one N, each read to exact EOF and encoded as below; which messages each string holds and how many rounds each layer has are [J13.2](jolt/J13-fs.md)'s (DL-M1 and DL-M2 have ℓ rounds, and the PCS proof is in N), J13.1 items 3a and 4a):
- K elements are 16 bytes LE in raw polynomial-coefficient order;
- round messages follow 5.0;
- the Z_b values come in ascending base order, one per block;
- product-tree groups run in the order of 5.9; inside a group, each layer's round messages are followed by the child pairs tree by tree (left then right), and after layer 1 the leaf values ã_t(ρ″) follow tree by tree, in increasing t (under Jolt compatibility, Trees A's two RAM trees, on the same ordered bit columns, send one list of L leaf values, [J13.3](jolt/J13-fs.md));
- tree merges: per merged group, n round messages (c0, c2), then R̃A_ρ(r*);
- broadcast layers: n round messages (c0, c2, c3), then the source values ζ_c in ascending z; the κ sites follow and add only their grinding nonces;
- bitwise layer: 6 + n round messages (c0, c2, c3), then x̃a(ρ″, r′) and b̃(ρ″, r′);
- Twist, Router and Shout messages are in the orders stated in 5.3–5.8;
- the PCS proof is embedded as its canonical self-delimiting bytes;
- exact EOF is required.

There is no duplicated data.

**Frontend size (informative).** Up to the PCS proof, the NARG string's K elements and grinding nonces are linear in n; the counts per configuration are fixed by the ledger ([fiat-shamir.md](fiat-shamir.md)). `crates/magnetar/tests/fs_census_rv64imac.rs`, which cross-checked them against the implementation, was removed with the raw RV64IMAC proof path.

## 9. Retained binding requirements

- **Full-prefix binding.** The statement, program/ROM, parameter set, setup identity and commitment are bound before any challenge.
- **Setup and namespaces (Akita).** The setup seed is registered and the prover cannot choose it. Setup and Fiat–Shamir namespaces are disjoint.
- **PCS-internal requirements (Akita).** These are the direct binary challenge tape, total weak-source decoding with full-key source comparison, terminal source checks even at zero weight, invertible challenge differences and no-wrap conditions. The security report verifies them, reviewed only by AI agents, at the exact parameters for N ≤ 2^26; for 2^27 … 2^32 the argument is a draft for review, and upstream Akita makes no security claim for this route.
- **SIS (Akita)** is priced at malicious, verifier-enforced radii.

## 10. Costs that drive the design

**Committed size.** At 2^22 cycles, G has 2^30 bits (2^23 carriers) for an image without M operations: 232 committed bits per cycle, padded to 256.

**Definition layers.** Proving a degree-2-defined word by a definition layer costs one n-round sumcheck plus its source values; committing the word costs 64 bits per cycle of PCS work. The definition layers replace 243 committed bits per cycle by three broadcast layers, one bitwise layer, two tree merges and one extra D = 8 tree group.

**Shout address handling.** A single sumcheck over the 16 address bits would have degree 17. The product tree (5.0) replaces it.

This specification quotes no timings.

**Heaviest stages.** RAM Twist (K = 2^20) read checking and the store Router (degree 5).

## Open questions

The items below are orders or layouts that may deserve a change; each change would alter the transcript and needs its own review.

1. **Register Twist list, step 3 (5.6).** Extra claims equal to one of c_1 … c_4 (same block, point and value) are dropped, as the implementation does. A purely positional rule (take every remaining claim) is simpler; the two differ only when a later stage reproduces an earlier claim exactly.
2. **rom0 sent three times.** Every ROM field a definition reads lies in rom0, so DL-A, DL-B and DL-C each send all 128 rom0 values (about 6 KB in total) and add one Shout claim each. DL-C reads 34 ROM bits (ra1, ra2, wd: 6 each; mode: 12; scause: 4); ordering the W fields so that each layer's ROM sources fill a small block would cut this. It changes the ROM blocks and the transcript.
3. **Blocks without R1CS readers.** ramaddr, ra1, ra2, wa and rv2 sit in z although no R1CS row reads them. Each costs a Spartan Z_b value and, for the four defined blocks, a definition-layer claim. Taking them out of z changes the layout and the transcript.
4. **Committed sources.** The committed source columns of one component could be sent whole and κ-compressed like virtual blocks (for example carry[3..22] as one D.rest0 claim instead of 20 Mosaic claims).
5. **Tree batching across D.** Groups of different D never share a sumcheck (5.0). Batching layers of equal shape across groups of one tree stage would save rounds; the implementation does not do it.
6. **Artifact ownership.** The `dag.json` `owner` strings do not name the layers of 5.10.1. Emitting the layer (DL-A, DL-B, DL-C) as the owner would let the artifact carry the normative membership.
7. **n = 16.** n ≥ 17 holds until a 2^17-carrier PCS row is certified (section 2).
