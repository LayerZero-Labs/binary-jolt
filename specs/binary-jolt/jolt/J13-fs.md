# J13. Fiat-Shamir sites, stage order, ledger, TeX

Part B. Inputs: J3.6 (the sites of A and C as the registry fixes
them), J4 (statement and identity), J9, J10 (slots). The security target is README 1's, unchanged: every challenge
role at most 2^-128 per query in the classical ROM with grinding counted (parameters derived at 129 bits and
certified at 128 where a backend's analysis is asymptotic: derive@129 / certify@128); every Module-SIS instance of
Akita at least 169 modeled quantum bits; BitZ's T_MAX = 23 (RV64IMAC C8); no QROM, hiding, recursion or end-to-end
concrete claim. The single-copy interactive error is reported, not gated (README 1).

**Status of the figures.** The ledger (`docs/security/artifacts/ledger_jolt.py`, J13.4) computes part B's sites
and part A's sites as J6.5 and J8.4 state them ("with A" below). Part C states no new site (J11, J12: two ROM mode
bits, ADVICE and ANDN, the W bit `xr` and shift-Router kinds 6 and 7, no committed bit), so the ledger adds none for
it. Every number below is the ledger's.

## J13.1 Transcript: the sponge, the model, the absorption order

**The sponge (from the code, not the docs).** Magnetar's transcript `jt` (`crates/magnetar/src/protocol.rs`,
module `jt`) is jolt-transcript's `ProverState`/`VerifierState` over `jolt_transcript::Keccak`, which is spongefish
0.8.0's `instantiations::Keccak` = `DuplexSponge<KeccakF1600, 200, 136>` (`crates/jolt-transcript/src/lib.rs`;
feature `transcript-keccak`, which `crates/magnetar/Cargo.toml` selects):
- **permutation:** Keccak-f[1600], the full 24-round permutation of FIPS 202 (the `keccak` crate's `f1600`) on 25
  64-bit lanes, serialized as 200 bytes little-endian;
- **mode:** spongefish's **overwrite-mode duplex** (Chiesa and Orrù 2025, eprint 2025/536, Construction 3.3, with
  spongefish's changes): an absorb **overwrites** the rate bytes from the current absorb position (no XOR), calling the
  permutation when the rate is full; a squeeze first calls the permutation if the squeeze position is at the end of the
  rate, then reads rate bytes; an absorb sets the squeeze position to the rate's end (so the next squeeze permutes
  first); a squeeze sets the absorb position to 0; absorbing or squeezing nothing is a no-op
  (`spongefish-0.8.0/src/duplex_sponge.rs`);
- **rate 136 bytes, capacity 64 bytes (512 bits)**;
- **not SHA-3 and not SHAKE**: no padding rule and no domain-separation suffix (spongefish's own warning on the type);
  domain separation is by the initial absorptions below.
**Initialization** (`crates/jolt-transcript/src/setup.rs`): the session identifier is spongefish's
`derive_session_id::<Shake128>(PROTOCOL_ID)`, computed with **SHAKE128 (FIPS 202)**: the draft-irtf-cfrg-fiat-shamir
initialization (`irtf-cfrg-fiat-shamir/session-id` absorbed padded to one 168-byte rate block), then PROTOCOL_ID
(`a16z/jolt-transcript/v2/sha3`, zero-padded to 32 bytes), then 32 squeezed bytes (known answer in `setup.rs`'s test).
The duplex starts from the zero state and absorbs that 32-byte identifier, then the **instance**: the caller's 32-byte
session tag (`protocol_tag(b"magnetar/jolt/3")`, zero-padded) followed by the statement as a byte string (a u64 LE
length, the bytes, zero padding to a multiple of 8). Two other kinds of instance use the same initialization with their
own session tag and instance: the precommitment transcripts (session `magnetar/jolt/precommitment/1`, J10.3) and, with
an M table, the **M lane** (session tag `protocol_tag(b"magnetar/piop/m-lane")`, instance σ_M as one framed 64-byte
string; item 3a below) and the **Trees M lane** (session tag `protocol_tag(b"magnetar/piop/trees-m-lane")`, instance
σ_TM as one framed 64-byte string; item 4a below). **Encodings:** every absorb and squeeze is a whole number of
8-byte words; a K element is 16 bytes LE in raw coefficient order (absorbed and in the NARG); a byte string is framed
as above; a proof-of-work nonce is one u64 LE word in the sponge and canonical LEB128 in the NARG, and the check reads
the next 8 squeezed bytes as a u64 LE whose low b bits must be 0 (`pow.rs`); m K challenges are one
`challenge_vector(m)`: 16·m squeezed bytes, element i = bytes 16i..16i + 15 LE (a bijection on 16-byte strings, so
each challenge is uniform on K). **Statement digests** (parameter-set identity, program key, public data, the
trusted-advice and public-memory digests) use `digest_framed` over jolt-transcript's digest hash, **SHA3-256**
(FIPS 202; `crates/jolt-transcript/src/digest_hash.rs`, the default, which PROTOCOL_ID's suffix `sha3` names).

**The model.** The ledger's per-query rates are stated in the classical random-oracle model of README 1 and the TeX's
Section `sec:model`: a logical address is the whole absorbed prefix, a squeeze run (challenges drawn with nothing
absorbed between them) is one oracle answer, uniform given the address. The bridge from the transcript to that model
is the ideal-permutation model for Keccak-f[1600] with this overwrite duplex, the setting in which Chiesa and Orrù
analyse the construction (spongefish states that a formal analysis exists only for ideal permutations used with
`DuplexSponge`); its generic terms depend on the number of permutation calls and on the 512-bit capacity. We do not
re-derive or price that reduction here (adding the reference and quoting its bound is an
open item of the TeX's model section): the random-oracle abstraction is the baseline (README 1's classical
random-oracle model, an XOF-ROM), and Jolt changes neither the sponge nor its use. The proof-of-work steps are priced
per permutation call as the TeX's model does (`pow.rs`'s security note). The 256-bit statement digests cost
(Q_h + V)/2^256 per hash query (Theorem `thm:pcs`'s ε_hash). **Three instances (the M lane and the Trees M lane).** With an M
table the frontend draws on three transcript instances, the main one, the M lane (item 3a, J13.2) and the Trees M lane
(item 4a). A lane address carries only its seed (σ_M, σ_TM), and an address after a join only that lane's digest (δ_M,
δ_TM), so the TeX's fork/join lemma (`composition.tex`, Lemma `lem:fork-join`, for the two lanes in series: the Trees
M fork follows the M join) moves the run to a logical oracle in which every address names its whole history (the main
prefix through the fork, the lane's transcript, the main suffix after the join, lane by lane in fork order) and charges
the move once: **κ_bind ≤ 3(Q_A + R)²/2^512** (a hit or a collision of a lane's 512-bit seed or digest, σ_M, δ_M, σ_TM
or δ_TM, within that lane, over the labeled first evaluations of both lanes), at most 3(Q_A + R)/2^512 per query, within 2^-128
only while Q_A + R ≤ 2^384/3 (about 2^382.4). It is a typed term of its own in eq. `typed`, kept apart from the site rates of J13.3 and from
the unpriced ideal-permutation bridge above. A hash backend's Merkle hash (WHIR, flock) is separate
from the transcript and priced in its own section.

**Absorption order (Jolt).** The instance, then the precommitments, then the per-proof commitment, then the
protocol (J10.1's absorption order):
1. the instance: the session tag `magnetar/jolt/3`, then **exactly the 32-byte statement digest of J4.3**
   (`digest_framed(magnetar/jolt/statement, parts)` with J4.3's eight parts in J4.3's order; J4.3 gives the C_T digest's
   framing and known-answer values), as the byte string the transcript's instance encoding frames (a u64 LE length 32,
   then the digest);
2. **the precommitments, in layout order** (J10.1): for the program slot (committed mode) and the trusted-advice slot
   (C_T present), **two public byte strings**, each absorbed with the byte-string framing above (a u64 LE length, the
   bytes, zero padding to a multiple of 8) and not written to the NARG: first `magnetar-pcs/precommitment` ‖ slot id
   (1 byte), then the backend's canonical encoding of the commitment (`pcs/seam.rs` `absorb_precommitment`). The
   verifier first checks that C_P's encoding equals its program key's and that C_T's digest equals the
   statement's. Each slot is
   bound as J10.3 requires: by data in its encoding (WHIR's and flock slim/fast's precommitted slots carry their
   out-of-domain answers, with the points derived from the commitment itself) or by an exchange right after its
   absorption; Akita and flock P-UD need neither;
3. **the trace commitment** (the first NARG message; `Pcs::send_commitment`), with its binding exchange right after it
   when the backend has one (WHIR's commit-time OOD sample and answers; flock's commit-time samples);
3a. [M] **the fork** (with an M table, ℓ ≠ `NO_TABLE`; J13.2 item 2a): the label `magnetar/piop/m-lane/fork` (public,
   framed, not in the NARG), then **σ_M**, 4 K challenges (element i at bytes 16i..16i + 15 LE), the frontend's first
   squeeze, before Spartan's grinding and τ. σ_M seeds the **M lane**, a transcript instance of its own (the
   initialization above with session tag `magnetar/piop/m-lane` and σ_M as its one framed byte string). The lane runs
   J13.2's items 6–8, then the label `magnetar/piop/m-lane/digest` and **δ_M**, 4 K challenges squeezed after its last
   message: the digest of the completed lane transcript. The verifier finishes the lane (no trailing bytes). The main
   transcript receives δ_M as a 4-element message at the join (J13.2 item 12a, after the label
   `magnetar/piop/m-lane/join`), and the verifier rejects unless the lane accepted and the received δ′_M equals δ_M in
   all four elements. The proof is `u64 LE len(L_M) ‖ L_M ‖ u64 LE len(L_TM) ‖ L_TM ‖ N`, with L_M the M lane's NARG,
   L_TM the Trees M lane's (item 4a) and N the main one; whether the headers exist follows from the validated parameter
   set, each length is checked against the rest of the proof, every NARG is consumed exactly, and without an M table
   the proof is N alone, unchanged;
4. the protocol's messages and challenges in the stage order of J13.2, then the opening (J10.4).
4a. [M] **the Trees M lane** (with an M table; J13.2 items 13a, 13b and 17a): right after DL-B's last site (κ_4), or
   after e_P with a pair table, the label `magnetar/piop/trees-m-lane/fork` (public, framed, not in the NARG), then
   **σ_TM**, 4 K challenges, on the main transcript. σ_TM seeds the **Trees M lane**, a transcript instance of its own
   (the initialization above with session tag `magnetar/piop/trees-m-lane` and σ_TM as its one framed byte string).
   The lane runs Trees M and, with a pair table, the pair table's tree (J13.2 item 13b), then the label
   `magnetar/piop/trees-m-lane/digest` and **δ_TM**, 4 K challenges squeezed after the last tree's leaf values. The
   verifier finishes the lane (no trailing bytes). The main transcript receives δ_TM as a 4-element message at the
   join (J13.2 item 17a: after Shout, before Mosaic's α, after the label `magnetar/piop/trees-m-lane/join`), and the
   verifier rejects unless the lane accepted and the received δ′_TM equals δ_TM in all four elements. L_TM, the lane's
   NARG, is the proof's second section (item 3a). The two lanes are in series: the Trees M fork follows the M join.

Everything a challenge depends on is absorbed before it, **in its own instance**: every Π-derived quantity (w_f, the
layout, n_P, the masks of J6) is a function of the statement digest's inputs (item 1), and every slot's commitment and
its binding (data in the encoding or an exchange right after it, J10.3; items 2, 3) precede the first challenge of the
protocol (σ_M with an M table, else τ). A lane challenge depends on σ_M, hence on items 1–3, and on the lane's own
messages; a main challenge before the join depends on the main messages; from the join on, the main challenges depend
on the lane through δ_M. A Trees M lane challenge depends on σ_TM, hence on the main prefix through DL-B (the M lane
included, through δ′_M), and on that lane's own messages; from the Trees M join on, the main challenges depend on that
lane through δ′_TM.

## J13.2 Order of stages

The RV64IMAC protocol's full order (README 5.9 as amended by the M extension's M11, M11′ and M16, and by the
RV64IMAC protocol), with Jolt's changes at their places. Stages marked [M] run only with an M table, ℓ ≠ 0 (in the
RV64IMAC protocol iff P ≠ 0, M12, M15), stages marked [C] only with design C's pair table (M16). M6 … M16 below are the
M extension's sections. In this frontend ℓ = 0 is admitted for every P, and the honest prover takes it iff the run has
no M cycle (J2.3): the [M] stages do not run, G has no M components, and the verifier accepts Spartan's claim on
virtual.mcov only with value 0 (M15's public zero column), so `m.cover` makes g_m ≡ 0, i.e. the run has no guarded M
cycle (M15's Lemma S3, with g_m ≡ 0 proved by Spartan rather than read off the ROM). The sites are then those of P = 0
site for site. P (in committed mode the program key's, J4.2, J9.3) still selects the M circuit and stays bound in the
program key. With an M table, items 6–8 (the M block) run on
the **M lane** (J13.1 item 3a), a transcript instance of their own between the fork (2a) and the join (12a), and item
13b (Trees M and the pair table's tree) runs on the **Trees M lane** (J13.1 item 4a) between its fork (13a) and its join
(17a); every other item runs on the main transcript. With ℓ = 0 there is no M block and no lane.
1. Statement absorption (J13.1 item 1).
2. Precommitments, then the trace commitment, each bound as J10.3 requires (J13.1 items 2, 3).
2a. [M] The fork (J13.1 item 3a): σ_M on the main transcript, which seeds the M lane.
3. CPU Spartan (shared rows and four-row skip below, without `public.output`, J9.1).
4. Next reduces the shifted PC claim and, when present, the shifted high PC claim. The boundary binds the entry PC and the exit instruction (J5.7).
5. Batched shift and load Routers (5.3–5.4 and J13.3 below).
6. [M] M-Spartan (M6), on the M lane.
7. [M] The product relation M9′ (fpcheck design A over F_p, then BitZ Round 1 at the t rule's shape; M9′, RV64IMAC
   C8); [C] then the pair stage (M16); on the M lane.
8. [M] DL-M1, then DL-M2 (M10); [C] with ℓ ≤ n − 3, the single table's row merge (M16.3); on the M lane, which then
   squeezes its digest δ_M.
9. Fresh Inc_ram point and store Router (5.5).
10. RAM Twist (J6.5). Step 1 checks the two reads, protection, output and the address bound. Step 2 proves the two strict-prefix value identities.
11. Trees A batches the load and store offset trees, the shift amount tree and the merged RAM address tree.
12. DL-A proves the bitwise definitions and the broadcast RAM address definition.
12a. [M] The join: δ_M received on the main transcript (J13.1 item 3a), before DL-B's first challenge.
13. DL-B with the M Router (M7, R3: [M] the Router's part, which also proves coverage; [C] then e_P, M16).
13a. [M] The Trees M fork (J13.1 item 4a): σ_TM on the main transcript, right after DL-B's last site (κ_4), or after
    e_P with a pair table, which seeds the Trees M lane.
13b. [M] Trees M (M10, R6), then [C] the pair table's tree (M16), on the Trees M lane, which then squeezes its digest
    δ_TM.
14. Register Twist (K = 128, J8.4).
16. DL-C.
17. **Shout** (J9.4: w_f address rounds; committed mode sends V_i and authenticates the register selectors over bytecode rows) and the Shout tree (D_S).
17a. [M] The Trees M join: δ_TM received on the main transcript (J13.1 item 4a), before Mosaic's α.
18. Mosaic on G (7.2).
19. **Per-slot Mosaics** in layout order: program, trusted advice (J10.4), each over the slot's logical size.
20. **The openings**: one per slot, in layout order (J10.4), under every backend.

The stage boundaries follow claim dependencies. Upstream Jolt's stage 3 aligns register
claim reductions with the shifted Spartan cycle point. Its stages 5 and 6b illustrate a
different dependency: an instruction read produces a claim on a virtual read-address
polynomial, then a later sumcheck reduces that claim to committed address chunks.
In Magnetar, CPU Spartan fixes both router outputs; their reductions produce operands for
RAM Twist, the address trees and Shout. The load and store offset trees can share a leaf
opening only after the tree reductions have produced the same cycle point. Mosaic combines
the resulting committed claims after the virtual owners have discharged all their inputs.
[Upstream stage 3](https://github.com/a16z/jolt/blob/beff054df424f93cb24f6bfa93959a875e4a09b3/crates/jolt-verifier/src/stages/stage3/registers_claim_reduction.rs)
and [instruction address reduction](https://github.com/a16z/jolt/blob/beff054df424f93cb24f6bfa93959a875e4a09b3/crates/jolt-verifier/src/stages/stage6b/instruction_ra_virtualization.rs).

With an M table the order is a **partial order**: the main chain (items 3–5 and 9–12) and the lane (items 6–8) are
unordered between the fork and the join, and the join precedes item 13. The M block makes claims on M segments only and
takes only its own claims (with an M table, none of Spartan's), and no stage from item 9 to item 12 takes an M-segment
claim; DL-B with the M Router is the first stage that takes claims from both branches (the lane's routed claims and
Spartan's mcov), all fixed before its first challenge, which follows δ_M. The lane's claims enter the pool at item 6's
place, so the pool, Mosaic's claim order and the claim lists of J13.3 are those of the serial order 1–20. The Trees M
lane follows in series (12a precedes 13, which precedes 13a, so at most one lane is open at any point of the main
chain): the main chain (items 14–17) and the lane (item 13b) are unordered between 13a and 17a, and 17a precedes item
18. The lane takes no pool claim (its input is DL-B's weighted address claims, fixed before σ_TM) and makes only
committed claims (on M.T, and on P.T with a pair table), which no stage takes; Mosaic is the first stage that batches
claims from both branches, all fixed before its α, which follows δ_TM. The lane's claims enter the pool at item 13's
place.

A verifier may run each lane at its serial place or concurrently with the main chain between its fork and its join;
it accepts and rejects the same proofs either way, while for a proof malformed on both branches the error it reports
first may differ.

Every stage consumes only claims produced earlier (in that partial order), and every claim is absorbed before the
coefficients that batch it (README 5.9's rule); no virtual or address claim is left after Shout (with an M table the
Trees M lane's committed claims enter at its join, at item 13's place). C's modes add no stage (J11, J12).
`ledger_jolt.py` enumerates the sites in the serial order 1–20 (from `ledger_rv64imac.py`'s, which follows the RV64IMAC
protocol's order including the M stages), each with its instance (main, M lane or Trees M lane), and forms the squeeze
runs per instance.

## J13.3 Sites

**Jolt, changed and new sites** against the RV64IMAC protocol (K = GF(2^128) throughout; loss L, grinding
b = ⌈log2 L⌉ unless stated; "fresh" = something is absorbed right before the site's squeeze):

| Stage | Site | RV64IMAC protocol | Jolt | Loss | b | Run | Part |
|---|---|---|---|---|---|---|---|
| CPU Spartan | initial point and mixing coefficient | separate row points, later λ | one draw of n + 6 elements | n + 6 | ⌈log2(n + 6)⌉ | fresh | J13.3 |
| CPU Spartan | outer rounds | 5 packed row rounds, n cycle rounds, 7 binary row rounds | one four-row skip, 5 shared row rounds, n shared cycle rounds | 8 / 3 / 3 | 3 / 2 / 2 | fresh per round | J13.3 |
| 5.3–5.4 Routers | shift prefix and batch coefficient λ | shift and load run separately | 3 shift-only degree-2 rounds, then λ | 2 per round, 1 for λ | 1, 1, 2, 0 | the third round and λ share a run of loss 3 at gate 2 | J13.3 |
| 5.3–5.4 Routers | joint small and cycle rounds | 12 remaining shift rounds, 12 load rounds and 2n cycle rounds | 12 degree-2 rounds and n degree-4 rounds | 2 / 4 per round | 1 / 2 | fresh per round | J13.3 |
| 5.8 Shout | address rounds | 16 | **w_f** (e.g. 21) | 2 | 1 | fresh, alone | B (J9.4) |
| Program register selectors (committed mode) | product-tree group | — | D = 8 for three distinct register selectors over w_f row variables | 3 per round, 1 per γ/σ | 2 / 0 / 1 | σ with the next γ twice | J9.4 |
| Shout tree | product-tree group | D = 16 (12n + 26) | **D_S = 2^⌈log2 w_f⌉** (D = 32: 15n + 40) | 3 per round, 1 per γ/σ | 2 / 0 / 1 | the RV64IMAC protocol's tree runs: σ_l with the next γ (loss 2, gate 1), one more run for D = 32 | B (J9.4) |
| 5.2 Next | μ | 3 elements | **2** (pc, pc_hi) when w_hi > 0, **1** otherwise | 1 | 0 | alone | B (J9.1) |
| 5.2 Next | boundary bit points | 6 elements | **4 + log2 w_hi** (β_pc, β_pc_hi) when w_hi > 0, **4** otherwise | 4 (the largest coordinate count, fiat-shamir.md) | 2 | alone | B, A |
| 5.8 Shout | γ | 11 (+1 with an M table) | **15** (+1 with an M table), including four register-selector claims | 1 | 0 | the RV64IMAC protocol's (with DL-C's last κ) | A, B |
| 7.2 Mosaic | α | 72 + … | **the Jolt list below**: 26 + L + w_f + 2[U] (w_hi > 0; 23 + L + w_f + 2[U] at w_hi = 0) + the M and design C claims as in the RV64IMAC protocol | 1 | 0 | alone | B |
| 7.2 Mosaic | rounds | n_G (the RV64IMAC protocol's layout) | **n_G (J10.2 layout)**: n + 8 under J10.2's sufficient condition | 2 | 1 | fresh, alone | B |
| 7.4 program slot | α | — | **new**: m_P = 34 without an M table and 35 with one (two image claims, 11 or 12 ordinary table claims, and 21 program register bits) | 1 | 0 | fresh (after v_G), alone | B (J10.4) |
| 7.4 program slot | rounds | — | **new**: n_P, the slot's **logical** size (29 at w_f = 21 with an image of at most 2^19 doublewords; J10.4) | 2 | 1 | fresh, alone | B |
| 7.4 trusted-advice slot | α | — | **new** (C_T present: J7.3's 2 claims): m_T = 2 elements; over n_T variables, n_T ≥ 6 (s_T ≥ 8 bytes; J10.4 for n_T < 7) | 1 | 0 | fresh (after v_P or v_G), alone | B |
| 7.4 trusted-advice slot | rounds | — | **new**: n_T = ⌈log2(8·s_T)⌉, the logical size (22 for s_T = 512 KiB, 26 for 8 MiB; J10.4) | 2 | 1 | fresh, alone | B |
| 5.7 RAM Twist | address rounds | 20 | **L** (17 ≤ L ≤ 32, J14) | 2 | 1 | fresh, alone | A (J6.1); Trees A keep D = 32 |
| 5.7 RAM Twist | region and output points | — | n + v + 6 elements | n + v + 6 | ⌈log2(n + v + 7)⌉ | with read γ | J6.5 |
| 5.7 RAM Twist | read batching γ | 2 elements | 5 elements | 1 | 0 | same run | J6.5 |
| 5.7 RAM Twist | Val-evaluation β | 2 elements | 2 elements | 1 | 0 | fresh | J6.5 |
| Trees A | product-tree layers | groups of depths 2, 3 and 5 | layers 0 through 4 have 4, 4, 2, 1 and 1 active trees. Layer s has n+s cubic rounds | 1 per γ/σ draw, 3 per round | 0 / 1 / 2 | γ follows an opening at layers 0, 2 and 3, and shares the previous σ run at 1 and 4 | J6.5 |
| 5.6 register Twist | address rounds | 6 | **7** (K = 128) | 2 | 1 | fresh, alone | A (J8.4) |
| DL-A | γ | 21 claims at L = 20 | 1 + L claims | 1 | 0 | unchanged | RAM address definition |
| DL-C | γ | 23 claims | **5** Spartan Z_b claims | 1 | 0 | unchanged | A |
| M lane fork | σ_M (4), main | — | **new** with an M table (J13.1 item 3a): 4 elements, the first frontend squeeze (a backend's commitment-time exchange, as WHIR's, precedes it, J13.1); not fresh (a label is not a message, and the census frame starts at the frontend) | 0 | 0 | starts the main instance's first run, of loss 0 (Spartan's τ stays fresh by its own grinding) | B (J13.1) |
| M block | every site of items 6–8 | main transcript | **on the M lane**: stage, role, loss, degree, grinding and freshness unchanged; τ_M, the lane's first site, is fresh by its own positive grinding | as before | as before | the M block's runs, on the lane | B (J13.2) |
| M lane digest | δ_M (4), M lane | — | **new** with an M table: 4 elements, right after the M block's last site | 0 | 0 | with the row merge (ℓ ≤ n − 3 with a pair table) fresh after the merge's final values, alone (loss 0); otherwise in DL-M2's last κ run, whose loss is unchanged | B (J13.1) |
| DL-B + M Router | γ (the first site) | in DL-A's last κ run (loss 7, gate 3) | **fresh** with an M table: δ′_M, 4 words, is received before it (`message_words` = 4) | 1 | 0 | alone: loss 1, gate 0, exactly 2^-128, like every fresh batching γ of grind 0 (Trees A's; with an M table neither the register Twist's first γ nor Trees M's is fresh: the Trees M lane's rows below); DL-A's last κ run goes from loss 7 to 6 at gate 3 | B (J13.2) |
| Trees M lane fork | σ_TM (4), main | — | **new** with an M table (J13.1 item 4a): 4 elements, right after DL-B's last site; fresh with a pair table (e_P is received after DL-B's κ_4), not fresh without one | 0 | 0 | with a pair table it starts a run, which register's γ joins (loss 1, gate 0); without one the census puts it in DL-B's last κ run (κ_4, σ_TM and register's γ: loss 5, gate 3), physically the fork address below | B (J13.1) |
| Trees M, Trees M pair | every site of item 13b | main transcript | **on the Trees M lane**: stage, role, loss, degree and grinding unchanged; the first γ, the lane's first site, is not fresh (nothing is received on the lane before it; it was fresh after e_P with a pair table, and in κ_4's run without one); every other site keeps its freshness | as before | as before | the first γ starts the lane's first run, alone (loss 1, gate 0); the trees' other runs as before, on the lane | B (J13.2) |
| Trees M lane digest | δ_TM (4), Trees M lane | — | **new** with an M table: 4 elements, right after the last tree site; fresh (after the last tree's n leaf values) | 0 | 0 | alone (loss 0) | B (J13.1) |
| 5.6 register Twist | read/write batching γ | fresh (after the trees' leaf values), alone | **not fresh** with an M table: nothing is absorbed on main between σ_TM and it | 1 | 0 | with σ_TM: with a pair table loss 1, gate 0, exactly 2^-128; without one in the census run {κ_4, σ_TM, γ} (loss 5, gate 3), physically the fork address (loss 1, gate 0, exactly 2^-128) | B (J13.2) |
| 7.2 Mosaic | α (the Trees M join) | fresh, alone | with an M table the Shout tree's w_f leaf values, then δ′_TM (4 words), are received before it (`message_words` = w_f + 4) | 1 | 0 | fresh, alone, as before | B (J13.2) |
| PCS | slot binding (J10.3) | — | Akita: none. WHIR: one **"precommitment OOD" site per precommitted slot** (z from a transcript instance of its own, session `magnetar/jolt/precommitment/1`, domain `magnetar/pcs/binary-whir/precommitment-ood`, over (I_S, root), I_S J10.3's slot-local precommitment domain, without the slot id; ã in the encoding; proved in the opening as ring-switch claim 2), and the trace's commit-time OOD sample. flock slim/fast: one **"precommitment OOD" site per precommitted slot** (two K points from one RO output of a session-`magnetar/jolt/precommitment/1` transcript over (I_S, the whole cap), I_S = `magnetar/pcs/flock/precommitted-slot-v2` over backend, profile, role, size, row descriptor; 32 B of answers in the encoding; a union over RO queries, ≤ 2^-235.8 per query), and D1's samples for the trace; flock P-UD: none | per backend (each OOD term at the slot's row) | per the backend's plan | the commitment itself (precommitments: the RO over the commitment); right after the commitment (per-proof) | B (J10), J7 |
| PCS | the openings | one Akita opening | **one per slot under every backend** (J10.4), each with its row's sites from the backend's table; a batched multi-slot opening is NotAdmitted (J10.4) | per backend | per plan | Akita: each opening absorbs its instance descriptor first; WHIR, flock: no separate descriptor, the row, commitment and claim are already absorbed (J10.4); each opening starts with its ring-switch message (flock: after its two fixed labels) | B (J10) |

**Batched shift and load Routers.** Spartan fixes the evaluations of Rx and Ly at one cycle point u.
The shift tensor has 15 small coordinates and the load tensor has 12. First the verifier binds the three
shift-kind coordinates. It draws λ after the third compressed polynomial, so the residual shift claim s and
the original load claim l are fixed at the time of mixing. If either is false, its error survives in s + λl
except with probability at most 1/|K|. The two tensors then use the same 12 challenges in their respective
binding orders, followed by the same n cycle challenges r. Writing cᵢ for the public tensor evaluation and
Qᵢ, Wᵢ, Eᵢ for the three opened factors of each router, the verifier checks the final claim against
eq(u, r) (cₛ Qₛ Wₛ Eₛ + λ cₗ Qₗ Wₗ Eₗ). Shout, DL-B, RAM Twist and Trees A receive the same six factor
obligations as in the individual reductions. Linearity keeps the round degrees at 2 for the small coordinates
and 4 for the cycles. Stage 5 sends 24 + 4n fewer field elements and uses 12 + n fewer sumcheck rounds.

**RAM challenges.** Step 1 draws the cycle point, output points and five batching coefficients in one run. The joint loss is n + v + 7. The prover grinds ⌈log₂(n + v + 7)⌉ bits before the draw. Step 2 draws two coefficients for the strict-prefix value claims.

**The M lane's sites (normative for J13.1, J13.2).** With an M table the frontend's sites keep their serial position
and each names its instance: σ_M first (main), the M block at its place between the load Router and the store (M
lane), δ_M right after the M block's last site (M lane), and DL-B's first γ fresh (main). Squeeze runs are formed per
instance: the first site of an instance starts a run whatever its freshness, and a run never crosses instances. The
main instance's runs are today's minus the M block's, plus σ_M's run and DL-B's γ split off DL-A's last κ run; the
lane's are the M block's, plus δ_M's run with the row merge. So every census case with an M table (ℓ ≠ 0: 19 of the 35)
gains 2 sites and 2 runs, or 3 with the row merge, and keeps ΣL; σ_M and δ_M have loss 0, so they add no error and no
grinding, and a run of loss 0 has no rate (`null` in the data). For example, with the M lane alone point 1 at n = 20
with the full set has 167 sites and 1238 runs (main 892, lane 346), and design C at n = 20 with the full set has 215
sites and 1454 runs (main 954, lane 500). Every squeeze run has per-query rate at most 2^-128 with the shipped grinding. For a BitZ projection this rate holds
on every fixed good prime stream. The unconditional bound adds ε_q < 2^-151 once across all projections, slots and
replays. The worst stays exactly 2^-128 (DL-A's last κ run and
DL-B's γ run change individually). Without an M table nothing changes. The single-copy interactive error
L_K/2^128 + L_Fp/p + Σκ₀ is unchanged for a fresh prime stream (ΣL·2^-128 + κ₀ is its reporting shorthand); on a good
stream (9/8)·Σκ₀ replaces Σκ₀ and ε_q < 2^-151 is charged once ([BitZ](../bitz.md) M9′ step 3, the TeX's Lemma
`lem:bz-round1`); the fork/join term κ_bind (J13.1) is reported apart.

**The Trees M lane's sites (normative for J13.1, J13.2).** With an M table σ_TM sits on main right after DL-B's last
site, Trees M and the pair table's tree on the Trees M lane at their serial place, δ_TM right after the last tree site
(Trees M lane), register's first γ is not fresh (main), and Mosaic's α receives w_f + 4 words (main). Squeeze runs are
formed per instance in the order main, M lane, Trees M lane. Every census case with an M table gains 2 more sites and
1 more run and keeps ΣL, the grinding count and every per-site field other than freshness and instance: without a pair
table the main instance loses the trees' runs and register's γ run, and the Trees M lane gains Trees M's first γ run,
the trees' other runs and δ_TM's run; with one the main instance trades the trees' runs and register's γ run for
σ_TM's run, and the lane gains all the trees' runs and δ_TM's run. For example, point 1 at n = 20 with the full set has
169 sites and 1239 runs (main 806, M lane 346, Trees M lane 87), and design C at n = 20 with the full set has 217 sites
and 1455 runs (main 807, M lane 500, Trees M lane 148). Every squeeze run stays within 2^-128 per query, the worst
exactly 2^-128, and the single-copy interactive error is unchanged.

**The pair-free physical addresses.** Without a pair table the census groups DL-B's κ_4, σ_TM and register's γ into one
run, because the recorder ignores labels (loss 5, gate 3, 5·2^-131). The fork label is absorbed, so physically κ_4 is
answered alone (loss 4, gate 3, 2^-129), and the fork address answers σ_TM and then, after register's 0-bit grind
check, register's γ (loss 1, gate 0, exactly 2^-128). The first-touch accounting uses these two addresses; the census
run is a grouping of the census only. The ledger forms the physical addresses on its whole grid (J13.4) and checks
each, these two included, within 2^-128 per query. With a pair table e_P already separates κ_4 from σ_TM, so the census run and the
physical address agree. The wire protocol and the grinding are the same either way. (The M lane's δ_M without the row
merge is the precedent: the census puts it in DL-M2's last κ run, and the fork/join lemma counts it as its own labeled
address at loss 0; there the census run's rate is the κ's own and bounds both addresses, here it does not, hence the
explicit prices.)

**Trees A.** After the RAM address merge, the four roots are fixed. Order them by decreasing
depth (RAM, shift, load, store). At distance $s$ from the roots, every active relation has $s$
index variables and $n$ cycle variables. Draw an independent coefficient for each active claim,
then run one cubic sumcheck in $n+s$ rounds. Absorb both child values per tree before drawing
its child interpolation coordinate. The successive batches have 4, 4, 2, 1 and 1 trees.
Short trees open their leaves before the next batch begins. Both offset trees finish on the
same three columns at the same cycle point. Send these three evaluations once and check
both leaf equations, each with its own address point and index coordinates. The RAM tree
sends its $L$ address-bit claims to DL-A. This schedule saves $5n+4$ cubic rounds relative
to separate depth groups.

**Public trap state.** For Jolt's accepted executions the trap latch starts and finishes at
zero. A latched trap disables both sources of a new trap, so a set latch persists. It follows
that the latch is zero on every row. The running-cause constraint then forces all four cause
bits to zero. The verifier can therefore supply the zero polynomial for these five columns and
their shifts, including at non-Boolean challenges. The CPU transition constraints still require
the trap update to agree with zero, and the final program-table lookup binds the exit instruction
to the public success or panic status.

**Claim lists of Jolt** (the pool rule of README 5.0 applied to the stages of J13.2: every list is in production
order). This prose is commentary on the normative data (J4.4). `ledger-jolt.json` "claim_lists" gives each list as
ordered claim identifiers for the shapes (w_f, L, n_P, n_T) = (21, 24, 29, 22) and (w_f, L, n_P, n_T) = (21, 28, 29, 26): Mosaic's CPU part with and without U, DL-A, DL-C, Shout
and the program slot for P = 0 and the full set, and the trusted-advice slot. Each entry names its producing stage
and, for the program slot, the ROM group. The ledger asserts every list's length against the site table. The census
(`tests/fs_census_jolt.rs`) checks the lists on the data (each in production order along the pool tags, `tag::ORDER`,
each of J13.3's length and of the length of the census site that batches it; Mosaic's CPU lists are the CPU part of
its α, which with an M table also batches the M claims) and checks that the claim manifest the verifier is built with
(`zkvm::circuit::jolt::claim_lists`) equals them, identifier for identifier, each entry's pool tag the one of the stage
it names. At run time the verifier checks DL-A's and DL-C's intake against that manifest, claim by claim
(`take_checked`: producing stage and segment; DL-A's bitwise claim, which precedes its list, is taken alone); Mosaic,
Shout and the slots take their claims in pool order without a list check, and the live recording does not see which
claim a γ, α or V_i index multiplies:
- **Mosaic on G**, in production order (README 7.2 as amended by RV64IMAC C6): (1) Spartan Z_b on the direct blocks
  in ascending z base (J9.1's Jolt layout and tie rule): D.rest0, D.pc, D.rest1, then D.pc_hi at its
  place by w_hi (after D.rest1 for widths 4, 8 and 16, after D.rest2 for width 2, and last for width 1),
  D.rest2 and D.rest3 (5 + [w_hi > 0]). (2) Next opens D.pc and any D.pc_hi at r′ and at cycle zero
  (2 + 2·[w_hi > 0]). (3) The store contributes Inc_ram(ν) and memory_access (2). (4) RAM Twist adds U's two claims if U is
  present (J7.2; Jolt has no PI), Inc_ram(ρ1_o ‖ r′), Inc_ram(ρ2_o ‖ r′), Inc_ram(r_o ‖ r_t) (3 + 2·[U]); (5) Trees
  A, D = 4: the three shared offset bits (3); (6) DL-A: carry[3], …, carry[2 + L], then memory_access (L + 1); (7) register
  Twist: 4 (the RV64IMAC protocol's); (8) DL-C: static_trap, mem_fault, we (3); (9) Shout tree: pc bits 1..w_f
  (w_f); then, with an M table (ℓ ≠ 0), the RV64IMAC protocol's M and design C claims at their places (15 + n for the full set, fewer under the ROM specialization;
  n more with a pair table). Without an M table: **26 + L + w_f + 2·[U]** claims with w_hi > 0 (**23** + L + w_f +
  2·[U] with w_hi = 0: 5 + 2 + 2 + 3 + 3 + 1 + 4 + 3). At (L, w_f) = (24, 21) with U present the count is 73. At (28, 21) it is 77.
- **DL-A broadcast** batches the Spartan RAM address claim and L address-bit claims from Trees A. DL-C batches its five Spartan claims. Register Twist sends its four selector claims to Shout.
- **Shout** γ, in production (pool) order (README 5.0's pool rule with M11's R3, which
  runs the M Router inside DL-B): Spartan's rom0, rom1, rom3 (stage 3); the boundary's exit-kind claim (rom0 at
  cycle T − 1, stage 4, J5.7); Q_kind, Q_ld (stage 5); Q_st (stage 9); rom0 from DL-A (stage 12); rom0 from DL-B, then
  [M] rom3 from the M Router (stage 13); four register selectors, then rom0 and rom3 from DL-C (stage 16): **15 without an M table (ℓ = 0), 16 with**
  (the RV64IMAC protocol's list has rom2's claim instead of halt_ok's). The γ coefficients and the program slot's V_i follow this
  order.
- **Program slot** (committed mode): the two image claims (J9.5; RAM Twist step 1, stage 10), then Shout's m values
  ordinary V_i in Shout's claim order, then 21 register program-bit openings (stage 17): **m_P = 34 or 35**. **Trusted-advice slot**: J7.3's two claims (m_T = 2).
Every γ and α site has loss 1 whatever its element count, so these counts change no rate and no ΣL; they fix the
transcript's lengths and the census.

**Why every new site meets the target.** The CPU four-row skip has loss 8 and 3 grinding bits. The shared router cycle rounds have loss four and two grinding bits. The shared tree rounds have loss three and two grinding bits. These rates are at most 2^-128. Every batching coefficient (α, γ, μ, σ) has loss 1, with 0 bits (σ: 1 bit), alone in its
run or in a run whose gate covers the run's total (the tree σ-γ runs: loss 2, gate 1, σ's bit; the joint RAM point and read batch have loss n + v + 7 and gate ⌈log2(n + v + 7)⌉). The point sites (ρ_z, the final-RAM point) are multilinear identity tests with loss equal to their
coordinate count and ⌈log2⌉ of it in grinding. No new kind of site is added: every row of the table is an existing
kind of fiat-shamir.md with its existing rule; J13.4's ledger checks each exactly.
The lanes' fork and digest sites test
nothing (loss 0, no grinding, no rate): what binds the lane to the main transcript is the fork/join lemma's κ_bind
(J13.1), not a site.

**CPU Spartan.** Zero-pad both row families to 128 rows. Draw the cycle equality point,
the five high row coordinates and a field coefficient λ together (loss and coordinate count n + 6).
The residual is λ(A₂B₂ + C₂) + AₚBₚ + Cₚ. The operands of each family use the same row and cycle point.

Bind four rows in one round. For D = {0,1,2,3} in the binary field's raw polynomial basis, let
P(X) = X(X+1), H(X) = P(X)/P(2), L(X) = X + 2H(X), and V(X) = P(X)(P(X)+P(2)).
The pairs (L,H) on D are the four low Boolean row addresses in order. Let F(X) be the residual at
(L(X),H(X)), summed over the remaining Boolean rows and cycles with their equality weights.
Every honest constraint vanishes on D. Each operand on this curve has the form a·LH + B(X)
with deg B ≤ 2. The only term in F above degree six comes from (LH)², so its degree-seven
coefficient is zero. V is monic of degree four with no cubic coefficient. Thus the honest quotient
F/V has basis 1, X, X², X⁴. Send its evaluations at 4, 5, 6 and 8. These points are affinely
independent over GF(2), so the four values determine the quotient uniquely. Grind three bits and
draw x. The running claim is V(x)·(F/V)(x). A false quotient identity has degree at most eight.

Run five high-row rounds, then n cycle rounds. Each cubic sends the constant and quadratic
coefficients of its quadratic factor. Recover the linear coefficient from the incoming claim
and the known equality factor. Grind two bits at each round. Open both families' A, B and C
values at the shared point through the six-value inner reduction of 5.1. The equality factor
covers only the high rows and cycles. This schedule removes 20 from the CPU contribution to ΣL.

**ΣL (Jolt).** For a configuration (n, ℓ, ℓ′, ℓ_g, P, w_f, L, n_P, n_T, v, d_U), with n_P and n_T the slots' logical
sizes, ℓ_g the single table's general-row prefix (J10.2; ℓ_g = ℓ is the full table) and d_U the declared
untrusted-advice size (none when absent, J7.2), both of which enter only through n_G^{Jolt}, G's J10.2 layout:
  ΣL(Jolt) = ΣL_RV64IMAC(n, ℓ, ℓ′, P_e) − 20 − (19n + 45) + 2(w_f − 16) + [tree(D_S) − tree(16)] + 2(n_G^{Jolt} − n_G^{RV64IMAC})
               + 2(L − 20) + [committed]·(1 + 2 n_P) + [m_T ≥ 2]·(1 + 2 n_T) + A_sites,
with ΣL_RV64IMAC and n_G^{RV64IMAC} the RV64IMAC protocol's (its full table), taken at the effective operation set P_e = P if ℓ ≠ 0
and P_e = 0 if ℓ = 0 (a run without an M table has the sites of P = 0, J13.2; the RV64IMAC protocol admits ℓ = 0
only with P = 0), with tree(2^d) = 3(dn + d(d − 1)/2) + 2d (README 5.0; 15n + 40 − (12n + 26) = 3n + 14 for 17 ≤ w_f ≤ 29) and
A_sites = n + v + 8 − (1 + 2n) − (9n + 15) + [committed]·(9w_f + 15). The last three terms remove the WA merge and the trace-domain register tree and add the committed-program tree (J8.4, J9.4).
Each of ℓ_g and d_U can move n_G, so each is part of the configuration: on the full-program shape at n = 17, ℓ = 14,
ℓ_g = 6 and no U, G uses 31,346,688 bits (n_G = 25); with 2^21 bits of untrusted advice it uses 33,443,840 bits
(n_G = 25); with ℓ_g = ℓ = 14 and no U, 36,569,088 bits (n_G = 26). For
a run without an M table (ℓ = 0) at (w_f, L, n_P, n_T) = (21, 24, 29, 22) (no U, n_G = n + 8) this is
**87n + 499** (part B's sites; the RV64IMAC protocol: 103n + 428) and **77n + 696** with A's sites at v = 1; at
(w_f, L, n_P, n_T) = (21, 28, 29, 26) **87n + 515** and **77n + 712**. At (21, 24, 29, 22), n = 24, without
an M table: ΣL = 2587 (the RV64IMAC protocol: 2900; 2544 with A's sites), single-copy frontend error 2^-116.66
(2^-116.69 with A's sites), 2^-114.11 with one Akita opening per slot (trace 2^25, program 2^22, trusted advice raised
to 2^18 carriers for the PCS only). With an M table BitZ's κ₀ dominates as in the RV64IMAC protocol (2^-103.75 at
ℓ = n − 6 for 24 ≤ n ≤ 28, 2^-101.78 at n = 30; RV64IMAC C7). The per-query gate holds for every configuration of J13.4's grid.

**Census (implementation).** `crates/magnetar/tests/fs_census_jolt.rs` transcribes the ledger: w_f address rounds, D_S, μ's elements (2 with pc_hi, 1 without) and
the boundary's coordinates, the claim counts above (Mosaic, DL-A, DL-C, Shout, the slots), the per-slot Mosaics over
the logical sizes, L, the register Twist's 7 rounds, the joint RAM point and five read-batching coefficients, the shared router rounds and the lockstep address trees. At this revision it replays the **census data**
through the recorder (`Recorder<Replay>`: the data's own draws, messages and grinding) and checks the data's runs, the
recorder and the comparison's fault detection. It also records the implemented verifier draw by draw against the
data (J16): `prover::frontend::verify` under a `Recorder` on an honest frontend proof built to the case's exact
configuration (`prover::testkit::census`), then `prover::sites::{compare, check_runs}`; each recording matches its
own case and no other, except that a case without an M table and the case that differs from it only in P (at ℓ = 0
both have P = 0's sites) match each other's recordings (J13.2). With an M table the verifier draws on three instances: the census records all three (`frontend::verify_with`, a
`Recorder` around the main transcript and one around each lane's, each finished at its digest), compares and
run-checks each against the case's sites of that instance (`Case::sites_of`), and requires the instances' runs to
number the case's; "no other case" compares the recording as a triple, lane presence included. The words received
before DL-B's first γ and before Mosaic's α are checked exactly (`message_words` = 4: δ′_M; w_f + 4: the Shout tree's
leaf values, then δ′_TM), which certifies both joins' widths. The cases recorded, each for P = 0
and the full set: the full-program shape at n ∈ {17, 20};
both committed shapes with trusted advice at n ∈ {17, 20, 22, 24} (the n ∈ {22, 24} tests are ignored by default,
T = 2^22, 2^24; the full tests, `.github/workflows/full-tests.yml`, run them); the committed shape without trusted advice at n = 20; design C for the full set, P = 0x0009 and P = 0x0049 (the 29th to
31st cases below), whose proofs use the pair table at ℓ′ = 9 as the cases define it; the full set without an M table at n ∈ {17, 20}, proved from a run without M
cycles (J2.3); and both cases of the general-row prefix pair below, whose proofs use the case's ℓ_g (the run's general
rows fit the shorter prefix; a longer one is admitted, J2.3), so the live verifier runs on both layouts. No proof exists below `pcs::N_MIN` = 17, so the n = 12 cases are checked on the
data alone. These are all the census cases with n ≥ 17; a test checks the recorded list against the data, and the full
tests run the census on every pull request. A round message is the compressed polynomial over both fields (`sites::round_words`: d words; fpcheck's F_p
rounds included, `fpcheck::verify`). The data is `ledger-jolt-census.json`,
whose sha256 `ledger-jolt.json` records under "census". **Its coverage, exactly** (`census_specs`) is 35 cases, each
with ℓ_g = ℓ (the full table) except the last two. The
first 28 are each for P = 0 without U and for the full set at
ℓ = max(8, n − 6) (ℓ ≥ L_MIN = 8, `mtable::L_MIN`) with the shape's U, at ℓ′ = 0:
- the shapes (w_f, L, n_P, n_T) = (21, 24, 29, 22) and (w_f, L, n_P, n_T) = (21, 28, 29, 26) (committed program, trusted advice) at n ∈ {12, 17, 20, 22, 24};
- (w_f, L, n_P) = (21, 24, 29) (committed program) without trusted advice at n = 20;
- a full-program shape (mode 0: w_f = 15, L = 20, no U, the trace slot alone) without trusted advice at
  n ∈ {12, 17, 20}.
The 29th is **design C**: (w_f, L, n_P, n_T) = (21, 24, 29, 22) at n = 20, the full set at ℓ = 14 with the pair table
at ℓ′ = 9. The 30th and 31st are design C at the same shape (committed program, trusted advice, n = 20, ℓ = 14,
ℓ′ = 9) for P = 0x0009 (MUL, MULHU: the class without division) and P = 0x0049 (MUL, MULHU, DIVU: the class with
unsigned division only); the third class with MUL and MULHU (signed division) has the full set's transcript.
The 32nd and 33rd are the full set **without an M table** (ℓ = ℓ′ = 0, no U; J2.3): (w_f, L, n_P, n_T) =
(21, 24, 29, 22) at n ∈ {17, 20}. Their sites and runs are those of the P = 0 cases at the same shape and n, site for
site (J13.2), which the census asserts. The 34th and 35th are the **general-row prefix pair** (J10.2): the full-program
shape at n = 17 with an explicit ℓ = 14 (not the ℓ = max(8, n − 6) = 11 of the rule above, at which the prefix moves
no rounded length), the full set, ℓ′ = 0, no U, at ℓ_g = 6 (n_G = 25) and at ℓ_g = ℓ = 14 (n_G = 26); they differ
only in Mosaic's n_G rounds (the ledger asserts it; the census asserts both n_G).
Throughout: A's sites at v = 1 and the default BitZ rule (recorded in each case header with ℓ′, the program
mode and the trusted-advice flag). Design C's own sites are the RV64IMAC protocol's verbatim, which the ledger asserts
with and without A's sites (J13.4: grid (b), and grid (c) at ℓ′ ∈ {L_MIN, n}); other BitZ profiles change only the M
stages' sites, which are the RV64IMAC protocol's verbatim and which its ledger checks for every admitted r₁
(`ledger_rv64imac.py`; the RV64IMAC census that also covered them was removed with the raw RV64IMAC proof path).
Each case lists its sites in serial stage order, each with: stage, role, challenge set, element count;
multiplicity (rounds), loss per round, degree, grind bits; `fresh` (whether a prover message or PoW nonce is absorbed
before each round: the absorb boundary); `transcript` (the instance it is drawn on: `main`, `m lane` for the M
block and δ_M, or `trees m lane` for Trees M, the pair table's tree and δ_TM); `message_words`, where the ledger fixes
the words received before a site that is not a round (with an M table only DL-B's first γ, 4, and Mosaic's α,
w_f + 4); and the squeeze runs it belongs to, as global indices into the case's runs (the main instance's first, then
the M lane's, then the Trees M lane's). Each case also lists its runs (gate bits, loss, challenge set, instance,
rate; the rate is `null` exactly at loss 0). For any other configuration the normative data is `ledger_jolt.py`'s
`frontend_sites` with that configuration's parameters (n, ℓ, P, ℓ′, ℓ_g, w_f, L, the slots, U, the BitZ rule, A's
registry) at the spec's commit.

**What the live census compares.** The recorder sees draws, grinds and the number of words received before each
draw; it sees no label, no stage or role name and no claim. Per transcript instance, the recorded draws are matched in
order to the case's sites of that instance expanded by multiplicity (`sites::compare`): their number, exactly; for
each draw its element count, challenge set (F_p or K), grind bits and `fresh`, exactly; before a sumcheck round, the
words received, `round_words(degree, field)`, exactly from a site's second round on and at least that on its first
(other messages may precede it); and the words received before DL-B's first γ and Mosaic's α (`message_words`: 4 and
w_f + 4), exactly. The live test also checks that the five Trees A child messages contain
8, 8, 4, 2 and 2 elements, and that the next layer receives three shared offset bits at depth 2 and six shift
bits at depth 3. The squeeze runs are then re-formed from the recorded `fresh` and grind bits with the ledger's loss per draw
(`sites::check_runs`), each within 2^-128 per query, and their number must be the case's. The live census so fixes,
per instance, the sequence of (element count, challenge set, grind bits, absorb boundary: `fresh` is set by received
words or by a positive grind), the number of words received before every round of a site after its first (exactly the
`round_words` of the ledger's degree; on a site's first round that count is only bounded below), and the instance of
every draw.

**What is data only.** Stage and role names, the loss per round, the runs' gate and loss values, the site-to-run
indices and the claim lists are checked on the data (the ledger's own assertions and the census file's data tests),
not on the live verifier. In particular: the boundary between two adjacent sites with the same draw tuple and degree
(Spartan's joint and F2 sumchecks, Shout's address and cycle phases, M-Spartan's joint and F2) is seen only through the
words received at it, a lower bound at a site's first round, so a round moved across it can pass when no message
lies between the two sites; where a prover message is absorbed is seen as `fresh` and as word counts (exact from a
site's second round on, before the two lane joins' batching draws, and at the listed Trees A child and leaf openings), so a message moved from one
absorb boundary to another that already absorbs something can pass when it keeps every draw's `fresh` and every
exact and minimum word count; and the loss model is checked only on the data (each round's loss at least its degree,
the stored runs and ΣL re-formed from the sites), so an error in it that is consistent across the data, keeps
every run within target and meets the values the tests assert on their own (as the fork's and the digest's loss 0)
can pass, since the tests do not regenerate the ledger. At the shapes with "claim_lists" the
lists are checked as the claim-list paragraph says: on the data, and against the verifier's claim manifest identifier
for identifier. At run time `take_checked` checks, for DL-A and DL-C only, each
position's producing stage and segment, which does not tell apart claims of one producer on one segment (Trees A's L
leaf bits in pool order); no live check sees a
claim identifier.

## J13.4 Ledger and census

`docs/security/artifacts/ledger_jolt.py` (output `ledger-jolt.json`,
`ledger-jolt-census.json`, `sections/gen-jolt-totals.tex`, `sections/gen-jolt-headline.tex`,
`sections/gen-jolt-backends.tex`, `sections/gen-jolt-whir-r.tex`) imports `ledger_rv64imac.py` unchanged and:
- builds Jolt's sites from the RV64IMAC protocol's: Shout's w_f rounds and D_S tree, Next's μ and boundary, Mosaic's α and n_G (the
  J10.2 layout, without PI), L with one RAM address tree, the per-slot Mosaics over the logical slot sizes, and
  (with `registry`) A's sites of J6.5 and J8.4 and the Jolt claim counts of J13.3 (`mosaic_cpu`, DL-A's 1 + L,
  Shout's count, the slot lists, in production order: "claim_lists");
- forms the squeeze runs **per transcript instance** (main first, then the M lane, then the Trees M lane; a run never
  crosses instances, and an instance's first site starts a run), with `rate_log2` null for a run of loss 0 and maxima over the finite rates;
  and the **physical addresses** (`physical_runs`): those runs split at every absorbed label, that is at each lane's
  fork squeeze (main) and digest squeeze (the lane), the joins' labels being followed by the digest, a message. The
  census runs group draws across labels, as the recorder does; the per-query rates gated are the addresses';
- asserts both lanes' structure before any comparison (J13.3, `check_lanes`): with an M table exactly one σ_M site
  (main, first) and one δ_M site (the lane, right after the M block, fresh exactly after the row merge), the lane
  holding exactly the M block and δ_M; exactly one σ_TM site (main, right after DL-B's last site, fresh exactly with a
  pair table) and one δ_TM site (the Trees M lane, right after the last tree site, fresh, loss 0), the Trees M lane
  holding exactly the trees' sites and δ_TM, Trees M's first γ and register's first γ not fresh; and `message_words`
  = 4 on DL-B's first γ, which is fresh, and w_f + 4 on Mosaic's α, and nowhere else; without an M table none of these
  and every site on main. The comparisons below take the **serial projection**: σ_M, δ_M, σ_TM and δ_TM dropped,
  `transcript` and `message_words` stripped;
- checks the closed form on the RV64IMAC-sized public table (w_f = 15, L = 20) at both general-prefix
  endpoints. The CPU outer reduction contributes −20, the router and tree batches contribute −(19n + 45),
  and the shorter Shout address contributes −2. The committed layout contributes twice the difference in n_G.
  Including the EEI sites and the direct selectors adds n + v + 8 − (11n + 16) on the public table, checked at v ∈ {1, 4, 12}.
- asserts, site for site, that outside the changed sites Jolt is the RV64IMAC protocol (stage, role, loss, grinding,
  elements, freshness, field; with an M table DL-B's first γ differing in freshness only, false → true, and register's
  first γ and, with a pair table, Trees M's first γ, true → false), and that every M and BitZ site is the RV64IMAC
  protocol's verbatim apart from its instance (and, with a pair table, Trees M's first γ's freshness), for P = 0, every operation-set class and every
  ℓ, design C for the first mask with MUL and MULHU of each pair-capable operation-set class (0x0009, 0x0029,
  0x0049): every ℓ ∈ [L_MIN, n − 1] and every ℓ′ ∈ [L_MIN, n], 9 ≤ n ≤ 32, w_f ∈ {15, 21, 29}, full-program and committed modes,
  with and without the trusted-advice slot; so ledger_rv64imac.py's profile-range check (every admitted r₁ with the t rule,
  215,171,004 runs) carries over to Jolt unchanged;
- accounts a run without an M table (ℓ = 0) at its effective operation set P_e = 0 (J13.3's ΣL) and asserts, for every
  operation-set class at ℓ = ℓ′ = 0, that its sites are P = 0's site for site, in each part of the grid below (with
  and without U, and with A's sites);
- checks every site and every squeeze run within 2^-128 per query, exactly (per challenge set, grinding counted), on
  the grid: every w_f ∈ [8, 29] × the slot cases × 9 ≤ n ≤ 32 × L ∈ {17, 20, 32} × (P = 0 and the full set at
  ℓ ∈ {1, n − 5, n − 1}), the grid above (at L = 24), and A's sites with (v, L, U) ∈ {(1, 24, 2^25 bits), (4, 17, none),
  (12, 32, 2^16 bits)}, there also with design C (the full set at ℓ = max(8, n − 5), ℓ′ ∈ {8, n};
  checking the A_sites formula above and its multi-site run count in each program mode); each configuration with an M table at both ends of its
  general-row prefix, ℓ_g ∈ {6, ℓ} (ℓ_g = ℓ alone when ℓ ≤ 6), which covers every admitted ℓ_g: the sites depend on
  ℓ_g only through n_G, the placement is gap-free so G's used length grows with ℓ_g, and the two ends differ by
  320·(2^ℓ − 2^6) < 160·2^n bits against at least 227·2^n bits of CPU components, so every intermediate n_G is an
  end's (asserted per configuration, each intermediate ℓ_g's n_G checked too; at ℓ_g = ℓ the layout is the full
  table's, asserted): **330,801 configurations (7,497 with A's sites), 533,217,263 squeeze runs, the worst at exactly
  2^-128.00** (`ledger-jolt.json` "grid"), and, split at the lanes' labels,
  **533,372,309 physical addresses, the worst at exactly 2^-128.00**; among them, in the
  63,873 configurations with an M table and no pair table: κ_4's address at 2^-129.00 and the fork address at 2^-128.00
  (`trees_m_lane` also asserts both in every configuration it builds);
- checks ℓ = n apart (`check_l_eq_n`; the M extension's M4, J10.2): every operation-set class and, for the three
  design C masks, every ℓ′ ∈ [L_MIN, n], 9 ≤ n ≤ 32, w_f ∈ {15, 21, 29} with the grid's slot cases at L = 24, and A's
  sites for the full set at ℓ′ ∈ {0, 8, n} with the three (v, L, U) above, each at both general-row prefix ends
  (ℓ_g = 6: n_G = n + 9 without U or a pair table; ℓ_g = n: n + 10): every site, squeeze run and physical address
  within target, the site-for-site comparison with the RV64IMAC protocol and its closed forms at ℓ = n, and n_G at
  most that of the same tables at n + 1: **16,584 configurations, 64,337,930 runs and physical addresses, the worst
  at exactly 2^-128.00** (printed, not part of `ledger-jolt.json`);
- asserts the closed forms (J13.3) for every configuration it checks (ΣL and the grinding count unchanged by the
  lanes), the multi-site run counts (five fewer from the CPU outer, router and Trees A reductions together,
  plus the change in Shout tree depth and one extra for A's joint RAM point and read γ; with an M table − 1, DL-B's γ leaving DL-A's last κ run, + 1 more without the row merge,
  δ_M joining DL-M2's last κ run, and + 1 more with a pair table, σ_TM and register's γ forming a run of two; without
  one DL-B's last κ run stays one of several, Trees M's γ leaving it and σ_TM and register's γ joining it), and the
  layout (J10.2);
- combines the frontend (its per-slot Mosaics over the logical sizes) with Akita's per-row PCS figures for every slot
  (every slot on its raised row, J10.5: the trace's PCS row is max(n_G − 7, 18), its Mosaic logical) for the two
  shapes above at 22 ≤ n ≤ 30 (`ledger-jolt.json` "shapes", `gen-jolt-totals.tex`);
- writes the census data (J13.3): `ledger-jolt-census.json`, 35 cases with
  every site and squeeze run, each run asserted within target and the sites' ΣL equal to the case's; the writer forms
  the runs itself, per instance with global indices (the main instance's runs first, then the M lane's, then the
  Trees M lane's), cross-checks them against `ledger_bitz.runs`, and asserts `message_words` on DL-B's first γ and
  Mosaic's α in every case with an M table; its
  sha256 and a per-case summary in `ledger-jolt.json` "census";
- **imports and re-checks the hash backends' certified rows** (J10.5): WHIR's per-row site exports
  (rows 2^15..2^32, both rates) and flock's per-row exports for per-proof and
  precommitted slots with their squeeze runs (rows 2^15..2^31,
  slim, fast, P-UD), under `docs/security/artifacts/backends/` with their sha256 in `ledger-jolt.json`
  ("backend_sources"). Every site's per-query rate is recomputed from its loss or error, set and grinding and must be
  ≤ 2^-128; every squeeze run must be ≤ 2^-129 (derive@129, certify@128). The run check is
  exact for flock on its exported `runs`/`run_grind_bits` (J10.5 on its glue runs) and J10.5's grind-headed joint
  bound for WHIR: weakest 129.00
  bits, flock P-UD's α. Each row's single-copy error must equal the export's; a precommitted slot takes WHIR's
  precommitment-OOD site (the commitment OOD's loss, the point from (I_S, root)) or flock's precommitment binding site
  (≤ 2^-235.8 per RO query; none for P-UD). For the two shapes above at 22 ≤ n ≤ 30 the ledger instantiates
  every backend per slot (trace,
  program, trusted advice on their raised rows), marks a layout `NotAdmitted` when a slot has no row, and reports
  the frontend plus the openings (`ledger-jolt.json` "shapes"/"backends", `gen-jolt-backends.tex`). WHIR's
  opt-in per-role set (J10.3) is the backend entry `whir-R`, rate 1/16's precommitted rows with rate 1/4's trace rows;
  its layouts' opening totals and protocol_R are `ledger-jolt.json` "whir_R" and `gen-jolt-whir-r.tex` (J10.5). Under
  every backend the openings are one per slot (J10.4); a batched multi-slot opening is NotAdmitted until its theorem and
  per-layout site table exist. No frontend
  site depends on the backend (J10.4's logical sizes): the frontend figures above hold for all three.

## J13.5 TeX and theorem audit

`docs/security/sections/delta-jolt.tex` (included after `delta-rv64imac.tex`) analyses this section, J9 and J10, and
states their lemmas: fetch parity (J9.1), committed Shout and the image term (J9.4, J9.5), the per-slot Mosaic
(J10.4), the multi-slot composition with Premise K (J9.3), the layout and backend binding (J10.3). Its theorem audit
lists every theorem and lemma of the report and how it applies to the Jolt-compatible parameter set (unchanged /
applies per slot / amended / replaced in Jolt / the historical RV64IMAC protocol only). A's and C's lemmas (eei.md's Jolt EEI section for
Jolt, J8, J11, J12) are in the sections that follow it, `delta-jolt-eei.tex` and `delta-jolt-inlines.tex`.
