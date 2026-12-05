# Fiat–Shamir challenge sites, grinding and interactive error

Status: research prototype, not admitted for production. This file is the Fiat–Shamir ledger of the RV64IMAC
baseline and the guest protocol. The paragraphs below give the ledgers
and the sites of the M stages and of the guest protocol; the sections "Squeeze runs", "Sites", "Single-copy interactive error"
and "Grinding cost" enumerate the frontend of the RV64IMAC protocol for an image without M operations.

**The RV64IMAC protocol.** [RV64IMAC](rv64imac.md) C7 sets its sites, with no new kind of site: the Shout
address rounds are 16 (2^16 rows, address pc[0:16]) and the register Twist's 6 (K = 64), each of loss 2 and 1
grinding bit; DL-C's γ has 23 elements and Mosaic's α 72 CPU elements; Mosaic's rounds follow the 232-bit layout.
Neither A mode adds a site (A is ROM rows of the public table), and the public-memory cap of 2^13 words adds none: the
public memory is absorbed only as its digest and RAM Twist's rounds do not depend on it. The ledger is
`docs/security/artifacts/ledger_rv64imac.py` (`docs/security/artifacts/ledger-rv64imac.json`), which imports `docs/security/artifacts/ledger_bitz.py` unchanged and checks
every site and run within 2^-128 per query for every admitted configuration and r₁ (215,171,004 runs).

**The M stages.** [The M extension](rv64m.md) M13 and M15 and [BitZ](bitz.md) M13′ and M16.5 set them. An
image with M operations adds M-Spartan, the product relation (fpcheck over F_p, where a site of loss L grinds the
least b with p·2^b ≥ L·2^128, then BitZ Round 1, whose seed grinds ⌈128 + log2 κ₀⌉ bits), DL-M1, DL-M2, the M Router
(which also certifies CPU Spartan's mcov claim: coverage is folded into it, M7 and M8; its t phase runs inside DL-B's
sumcheck and its j phase in Trees M's root layer) and Trees M (one tree); Mosaic has n_G rounds. With a pair table
(design C, [BitZ](bitz.md) M16.5) it adds the pair stage, the single table's row merge, e_p and the pair table's
tree when ℓ′ ≠ 0 (the row merge while ℓ ≤ n − 3). A κ site grinds ⌈log2 L_run⌉ of the run it opens (the last κ of a
definition layer ⌈log2(lw + 1)⌉, README 5.10.2 step 5). The ledgers are `docs/security/artifacts/ledger_rv64m.py`,
which enumerates every site of the M stages for every n = 9..32, every ℓ and every operation set, and `docs/security/artifacts/ledger_bitz.py`
(`docs/security/artifacts/ledger-bitz.json`), which imports it unchanged and replaces stage 5b by the product relation.

**Totals** (without κ₀, which is reported apart). For 17 ≤ n ≤ 32 and the full operation set, 9 ≤ ℓ ≤ min(n − 1, 22):
ΣL = **103n + 81ℓ + 562 + 2·[ℓ ≥ n − 4]** (t = 17); for every 1 ≤ ℓ ≤ n, 103n + 29ℓ + 571 + Λ(t, s) +
2·[ℓ ≥ n − 4] + 2·[ℓ = n] with BitZ's term Λ(t, s) = s + 3·(t(t − 1)/2 + t·s) + 3t at the t rule's shape. An operation set without
a division has ΣL − 4 (DL-M1 has no κ_4); an image without M operations has **103n + 428** (the tables below). With a
pair table, ΣL is [BitZ](bitz.md) M16.5's closed form with the single-table total above and n_G of the 232-bit
layout with P.T; for the 39 design C configurations whose pair table lowers n_G by 1, Mosaic has one round fewer and G
is opened on the catalog row of half the carriers. The multi-site squeeze runs number 22 for 17 ≤ n ≤ 32 and 21 for
9 ≤ n ≤ 16, 16 without M operations; with a pair table 27 and 25, one fewer without the row merge; every run is
within 2^-128 per query for every admitted r₁.

**Kinds 0 and 1.** [Jolt compatibility](jolt.md) section J13 amends this ledger for the Jolt-compatible
parameter set; the ledger is `docs/security/artifacts/ledger_jolt.py` (`docs/security/artifacts/ledger-jolt.json`), which imports
`docs/security/artifacts/ledger_rv64imac.py` unchanged.
*Transcript.* The RV64IMAC protocol's, named exactly (J13.1): spongefish 0.8.0's overwrite-mode duplex sponge on the
full Keccak-f[1600] permutation (`DuplexSponge<KeccakF1600, 200, 136>`: rate 136 bytes, capacity 64 bytes), which is
not SHA-3 or SHAKE; the session identifier is derived with SHAKE128 from jolt-transcript's `PROTOCOL_ID`, and the
instance is the 32-byte session tag (`magnetar/jolt/3`) followed by the statement as a byte string; statement digests
are SHA3-256. The per-query rates below are in the classical random-oracle model of README 1 (each squeeze run one
oracle answer); that model rests on the ideal-permutation analysis of this construction (Chiesa and Orrù 2025,
Construction 3.3), which this ledger does not re-derive (J13.1).
For guest proofs, Shout's address rounds are w_f
(the historical RV64IMAC protocol: 16) and its tree D = 2^⌈log2 w_f⌉ (one D = 32 group for 17 ≤ w_f ≤ 29); Next's μ and boundary points gain
D.pc_hi; Mosaic's α and n_G follow the Jolt layout (J10.2); RAM Twist's address rounds are L; each precommitted
slot (committed program, trusted advice) adds a per-slot Mosaic over its logical size, α (loss 1, 0 bits) and n_S
rounds (loss 2, 1 bit), after G's Mosaic, so no frontend site depends on the backend; and the register and RAM sites
of J8.4 and J6.5 (register Twist 7 address rounds; the region check's zero-check point ρ_z, which with the read
batching γ forms one squeeze run of loss n + 1 and grinds ⌈log2(n + 1)⌉ bits; the final-RAM point (r_f, r_o) of
v + 6 coordinates, which with the Val β forms one run of loss v + 7 and grinds ⌈log2(v + 7)⌉ bits). No new kind of
site. The register selectors go to Shout (J9.4): the WA merge (1 + 2n) and the register tree over the cycles (9n + 15)
go, and a committed program adds the selector tree over its rows (9w_f + 15). ΣL(Jolt) = ΣL(RV64IMAC) − 20 − (19n + 45) + 2(w_f − 16) + [tree(D_S) − tree(16)] + 2Δn_G + 2(L − 20) + Σ_slots (1 + 2n_S) +
n + v + 8 − (11n + 16) + [committed]·(9w_f + 15); for an image without M operations at (w_f, L, n_P, n_T) = (21, 24, 29, 22) (output
block 2^v words with v = 1) **77n + 696** (without the sites of J8.4 and J6.5 and the register selectors' terms: 87n + 499). Every site and squeeze
run within 2^-128 per query (J13.4's grid). The PCS sections are per backend and per slot (J10.5), one opening per
slot: Akita on its certified rows (2^18 … 2^32), WHIR (2^15 … 2^32) and flock (2^15 … 2^31) on their exported site
tables, which `docs/security/artifacts/ledger_jolt.py` imports and re-checks site by site and run by run (every squeeze run ≤ 2^-129 with
grinding: flock's by its exported run membership, WHIR's by J10.5's grind-headed joint bound), precommitment binding
sites included.

Below, all challenges are uniform in K = GF(2^128), |C| = 2^128 (the M stages' fpcheck sites are uniform in F_p).

For a site with interactive loss L (the size of the bad set in Schwartz–Zippel or sumcheck terms), the grinding bits are b = `grind_bits_for_loss(L, 2^128, 128)`, i.e. ⌈log2 L⌉. A b-bit grinding proof is absorbed immediately before the site's challenge. The target is the per-query rate L/(2^128·2^b) ≤ 2^-128 for every role.

Section numbers refer to [README.md](README.md). Below, n = log2 T and L_ram = log2 RAM words. A site is one challenge draw of m elements (README 8); "one per claim" means one site whose m is the claim count.

## Squeeze runs

Challenges drawn back to back with nothing absorbed between them (a 0-bit grinding check absorbs nothing) come from one oracle query. The per-query rate is therefore priced per **squeeze run**: a maximal sequence of challenge sites with no absorption between them, gated by the grinding proof of its first site. A run with total loss L_run and gate b must satisfy L_run/(2^128·2^b) ≤ 2^-128. The frontend of an image without M operations has 16 runs with more than one site:

| Run | L_run | Gate b | Rate |
| --- | --- | --- | --- |
| product-tree σ_l, then the next layer's γ (layers l ≥ 2; 12 runs per proof: Trees A 1+2+4, Trees B 2, Shout tree 3) | 2 | 1 (σ grinding) | 2^-128 |
| last F2^128 row-phase round challenge, then λ (5.1) | 4 | 2 | 2^-128 |
| a definition layer's last κ_lw, then the next stage's batching γ (DL-A's and DL-B's κ_6: 7; DL-C's κ_4: 5) | ≤ 7 | 3 | ≤ 2^-128 |

Every other site is alone in its run, and the per-site rows below are the per-query rates. The interactive error (sum of losses) does not depend on how sites group into runs.

**The seam.** The last frontend site is Mosaic's last high round (loss 2, 1 bit). The prover then sends v_G, which is absorbed, so that round's challenge is alone in its run and no frontend challenge shares a squeeze with the PCS: the PCS opening absorbs its own order-0 data and the binary statement before its first challenge (its sites are priced by its grinding plan, below). `crates/magnetar/tests/fs_census_rv64imac.rs` recorded the implemented verifier's sites, grinding checks and absorptions and checked these 16 runs (12 of gate 1, one of gate 2, three of gate 3) and no other; it was removed with the raw RV64IMAC proof path.

## Sites

| Stage | Site | Loss L | b |
| --- | --- | --- | --- |
| 5.1 | τ = (τ_u, τ_2, τ_128), n+12 elements | n+12 (zero-check polynomial multilinear in τ) | ⌈log2(n+12)⌉ |
| 5.1 | F2^128 row-phase rounds (5) | 3 | 2 |
| 5.1 | λ | 1 | 0 |
| 5.1 | cycle-phase rounds (n) | 3 | 2 |
| 5.1 | F2 row-phase rounds (7, after the cycle phase) | 3 | 2 |
| 5.1 | ρ (6 coefficients) | 1 | 0 |
| 5.1 | inner rounds (10) | 2 | 1 |
| 5.2 | μ | 1 | 0 |
| 5.2 | Next rounds (n) | 2 | 1 |
| 5.2 | boundary bit points (pc: 4 coordinates; cause: 2; one site) | 4 | 2 |
| 5.3 | shift Router h, s, i rounds (15) | 2 | 1 |
| 5.3 | shift Router t rounds (n) | 4 | 2 |
| 5.4 | load Router h, x, a′ rounds (12) | 2 | 1 |
| 5.4 | load Router t rounds (n) | 4 | 2 |
| 5.5 | fresh increment point (ν_t, ν_o) | n+6 | ⌈log2(n+6)⌉ |
| 5.5 | store Router h, x, a′ rounds (12) | 2 | 1 |
| 5.5 | store Router t rounds (n) | 5 | 3 |
| 5.6, 5.7 | Twist read/write batching γ (one per claim) | 1 | 0 |
| 5.6, 5.7 | Twist read/write cycle rounds (n) | 3 | 2 |
| 5.6, 5.7 | Twist address rounds (6 / L_ram) | 2 | 1 |
| 5.6, 5.7 | Val-evaluation β (one per value point) | 1 | 0 |
| 5.6, 5.7 | Val-evaluation rounds (n) | 3 | 2 |
| 5.0 | tree-merge γ_1 … γ_{m−1} (one site per merged group, γ_0 = 1) | 1 | 0 |
| 5.0 | tree-merge rounds (n) | 2 | 1 |
| 5.0 | product-tree batching γ (one site per layer per group, one per tree) | 1 | 0 |
| 5.0 | product-tree layer rounds ((log2 D − l)+n per layer) | 3 | 2 |
| 5.0 | product-tree σ (one site per layer per group, one per tree); with the next layer's γ it forms one squeeze run of loss 2 | 1 (run: 2) | 1 |
| 5.10.2 | definition-layer γ (one per input claim) | 1 | 0 |
| 5.10.2 | definition-layer rounds (n) | 3 | 2 |
| 5.10.2 | definition-layer κ_lw (one site per distinct virtual source width per layer) | lw | ⌈log2 lw⌉ (0 if lw ≤ 1); a layer's last κ: ⌈log2(lw + 1)⌉ |
| 5.10.3 | bitwise-layer rounds (6 + n) | 3 | 2 |
| 5.8 | Shout γ (one per claim) | 1 | 0 |
| 5.8 | Shout address rounds (16) and cycle rounds (n) | 2 | 1 |
| 7.2 | Mosaic α_i (one per claim) | 1 | 0 |
| 7.2 | Mosaic rounds (7 + (n+1) = n+8) | 2 | 1 |
| 7.3 | none: Mosaic's claim is the PCS statement, with no frontend ring switch | — | — |
| PCS | binary-source internal sites, on the width-1 claim G̃(r_G) = v_G | per its grinding plan | per plan |

The verifier completes no challenge site. All verifier work is deterministic (README section 6).

**Losses.**
- **τ.** The zero-check Σ_row eq(τ_t, row)·Σ_u eq(τ_u, u)·(…) is multilinear in each of the n + 7 + 5 = n+12 coordinates of τ. The grinding is ⌈log2(n+12)⌉ (`crates/magnetar/src/subprotocols/spartan.rs` `g_tau`, pinned by a test for n = 8…30).
- **κ_lw.** Loss lw for the whole site, however many blocks share κ_lw: the escape event is an intersection over the wrong blocks, bounded by one block's lw/|K| (README 5.10.2, "Why one κ per width suffices"). A union bound would give m·lw and is not the right argument. Without M operations the κ sites are κ_7 and κ_6 (DL-A), κ_7 and κ_6 (DL-B), κ_7 and κ_4 (DL-C): 3 grinding bits each.
- **Boundary bit points.** The same intersection argument gives loss max(4, 2) = 4 for the single site.
- **Tree merge.** γ_0 = 1 keeps the loss at 1 (README 5.0). The merge sumcheck has degree 2 (W·RA).
- **Bitwise layer.** It has one input claim, so no batching coefficient; its rounds have degree 3 (eq·xa·b).

## Single-copy interactive error (frontend, exact)

The single-copy interactive error is ΣL/2^128, where ΣL sums the loss of every frontend site the verifier runs for an image without M operations, in the stage order of README 5.9, at L_ram = 20. The table enumerates every site. Spartan's rows are listed separately.

A product-tree group with D = 2^d runs d layers. Layer l has (d − l) + n rounds of loss 3 plus one γ site and one σ site of loss 1, so a group costs 3·(d·n + d(d−1)/2) + 2d whatever its number of trees: D = 4 gives 6n + 7, D = 8 gives 9n + 15, D = 16 gives 12n + 26, D = 32 gives 15n + 40.

| Stage | Sites (loss each) | ΣL |
| --- | --- | --- |
| Spartan: τ | 1 site (n+12) | n + 12 |
| Spartan: F2 row phase | 7 rounds (3) | 21 |
| Spartan: F128 row phase | 5 rounds (3) | 15 |
| Spartan: λ | 1 site (1) | 1 |
| Spartan: cycle phase | n rounds (3) | 3n |
| Spartan: ρ | 1 site (1) | 1 |
| Spartan: inner phase | 10 rounds (2) | 20 |
| Next/boundary | μ (1); n rounds (2); boundary point (4) | 2n + 5 |
| Shift Router | 15 rounds (2); n rounds (4) | 4n + 30 |
| Load Router | 12 rounds (2); n rounds (4) | 4n + 24 |
| Fresh point and store Router | ν (n+6); 12 rounds (2); n rounds (5) | 6n + 30 |
| RAM Twist | γ (1); n rounds (3); 20 address rounds (2); β (1); n Val rounds (3) | 6n + 42 |
| Trees A: merge of RAM RA (2 claims) | γ (1); n rounds (2) | 2n + 1 |
| Trees A: group D = 4 (load and store offsets) | 2 layers | 6n + 7 |
| Trees A: group D = 8 (shift amount) | 3 layers | 9n + 15 |
| Trees A: group D = 32 (merged RAM RA) | 5 layers | 15n + 40 |
| DL-A: bitwise layer | 6 + n rounds (3) | 3n + 18 |
| DL-A: broadcast layer (ramaddr) | γ (1); n rounds (3); κ_7 (7); κ_6 (6) | 3n + 14 |
| DL-B: broadcast layer (xa, b) | γ (1); n rounds (3); κ_7 (7); κ_6 (6) | 3n + 14 |
| Register Twist | γ (1); n rounds (3); 6 address rounds (2); β (1); n Val rounds (3) | 6n + 14 |
| Trees B: merge of WA (2 claims) | γ (1); n rounds (2) | 2n + 1 |
| Trees B: group D = 8 (RA_1, RA_2, WA) | 3 layers | 9n + 15 |
| DL-C: broadcast layer | γ (1); n rounds (3); κ_7 (7); κ_4 (4) | 3n + 12 |
| Shout | γ (1); 16 rounds (2); n rounds (2) | 2n + 33 |
| Shout tree, group D = 16 | 4 layers | 12n + 26 |
| Mosaic | α (1); n+8 rounds (2) | 2n + 17 |
| **Total** | | **103n + 428** |

Spartan contributes 4n + 70 in total. In general the RAM Twist address rounds contribute 2·L_ram and the RAM tree group has D = 2^⌈log2 L_ram⌉; the total above is for L_ram = 20.

| n | ΣL | Interactive error (frontend) |
| ---: | ---: | --- |
| 17 | 2179 | 2^-116.91 |
| 20 | 2488 | 2^-116.72 |
| 22 | 2694 | 2^-116.60 |
| 24 | 2900 | 2^-116.50 |

The total is the sum of the 26 rows above (Spartan's 7 rows, 4n + 70 in total, then 19 stage rows), re-added row by row: 103n + 428, the figures of `docs/security/artifacts/ledger-rv64imac.json` for an image without M operations.

**This figure is reported, not gated.** The non-interactive guarantee is the per-query rate above. The PCS adds its own interactive terms (under Akita, for its `wide-c-v1` rows and the width-1 claim). The security report recomputes the sum against the code.

## Shared-cycle schedule (README 5.9.1)

The opt-in schedule changes these sites; every other site of the tables above is unchanged. Grinding follows the
rule of the sites above: a site grinds ⌈log2 L_run⌉ of the squeeze run it heads (⌈log2 L⌉ when it is alone in its run).
Four sites head a longer run under this schedule because nothing is absorbed after them, so they grind more than
their own loss needs (marked †).

| Stage | Site | Loss L | b |
| --- | --- | --- | --- |
| shared | bitwise bit rounds (6), unchanged, now before the batching coefficients; without M operations the last one's run holds the coefficients (run: 4) | 3 | 2 |
| shared | with M operations: DL-M1's γ (5 claims), after the bitwise bit rounds; † its run holds the coefficients (run: 2) | 1 | 1 |
| shared | batching coefficients (5, or 6 with M operations; one site, after every member's starting claim) | 1 | 0 |
| shared | shared rounds (n), replacing the cycle rounds of Next (2), the shift and load Routers (4), the store Router (5), the bitwise layer (3) and, with M operations, DL-M1's ℓ rounds (3, zero-extended) | 5 | 3 |
| shared | Next's boundary points, after the terminal values; † without M operations RAM Twist's γ joins their run (run: 5); with M operations DL-M1's κ_6 (3 bits) follows | 4 | 3 (2 with M) |
| RAM Twist | with M operations: DL-M2's γ, in the run of DL-M1's last κ_3 (run: 4, as in the separate schedule) | 1 | 0 |
| RAM Twist | with M operations: DL-M2's coefficient β (one site); † RAM Twist's γ joins its run (run: 2) | 1 | 1 |
| RAM Twist | with M operations: address rounds (L) at degree 3, replacing degree 2; DL-M2's ℓ rounds (3) removed; DL-M2's κ's after Val evaluation | 3 | 2 |
| Trees A | RAM root coefficient γ (one site), replacing the merge's coefficient and its n merge rounds (loss 2); † the lockstep's first γ joins its run (run: 2) | 1 | 1 |
| Trees A | lockstep steps: step s has one γ and one σ over its active trees (4, 4, 2, 1, 1) and s + n rounds (3); 5 steps for D_max = 32, replacing the D = 4, 8, 32 groups; the load and store trees open their leaves before step 2's γ and the shift tree before step 3's, so only steps 1 and 4 have a σ–γ run | 1 / 3 / 1 | 0 / 2 / 1 |
| Trees B | no merge (its coefficient and n rounds removed); the D = 8 group has four trees (γ and σ of 4 elements) | — | — |
| DL-C | γ over 29 claims (the second WA tree's 6 leaves added) | 1 | 0 |
| Spartan | with M operations, CPU Spartan and M-Spartan batched (README 5.9.1 paragraph 6): τ_CPU and τ_M unchanged (each its own site and grinding) | n + 12; ℓ + 12 | ⌈log2(n + 12)⌉; ⌈log2(ℓ + 12)⌉ |
| Spartan | with M operations: batched F2^128 row rounds (5), replacing 5 + 4; c_M is absorbed after the last, so no row-challenge–λ run | 3 | 2 |
| Spartan | with M operations: (λ_CPU, λ_M, β_cyc), one site, replacing the two λ sites (1 each) | 2 | 1 |
| Spartan | with M operations: batched cycle rounds (n), replacing n + ℓ | 3 | 2 |
| Spartan | with M operations: β_F2 (new); batched F2 row rounds (8), replacing 7 + 8 | 1; 3 | 0; 2 |
| Spartan | with M operations: (ρ_CPU, ρ_M), one site of 12 elements, replacing two | 1 | 0 |
| Spartan | with M operations: batched inner rounds (11), replacing 10 + 11 | 2 | 1 |
| Trees B and M | with M operations, Trees M and the pair table's tree in lockstep with Trees B (README 5.9.1 paragraph 7), after register Twist: per step one γ site and one σ site over every active tree (Trees M, the pair tree, Trees B's four), replacing one each per tree group; DL-B's κ_4 now runs with register Twist's γ (run: 5, as with Trees M's first γ before; fresh with a pair table, e_p between); Trees B's leaves open before step 3's γ | 1 | 0 / 1 |
| Trees B and M | with M operations: step s has s + N_s rounds, N_s the most cycle variables of its active trees (Trees M and the pair tree zero-extended), replacing (s + n), (s + ℓ) [and (s + ℓ′)] | 3 | 2 |

ΣL is lower by **32n + 22** without M operations at D_max = 32: the replaced sites sum to 18n (cycle rounds) + 2(2n + 1)
(two merges) + 30n + 62 (three Trees A groups), the new ones to 5n + 1 (shared rounds and coefficients) + 1 (RAM root
γ) + 15n + 40 (lockstep Trees A). With M operations the zero-extended members add no rounds and remove DL-M1's and
DL-M2's 3ℓ each, the address rounds add L = 20 (degree 3 instead of 2) and β adds 1: with M operations ΣL is lower by
**32n + 18ℓ + 69** without a pair table (32n + 22 + 6ℓ − 21, plus the batched Spartan's 3ℓ + 53: the smaller
instance's 4 + ℓ + 7 rounds of loss 3 and 10 of loss 2 and one ρ site removed, β_F2 added; plus 9ℓ + 15 for Trees M in
lockstep with Trees B: Trees M's γ, σ and s + ℓ rounds in Trees B's 3 steps). A pair table adds, for the pair tree in
the same batch, 2d + Σ_{s<3} 3(s + ℓ′) + Σ_{3≤s<d} 3(s + min(ℓ, ℓ′)) (its γ and σ at every step, its rounds in Trees
B's steps, and the shorter of its and Trees M's rounds in the later ones). The frontend has 14 multi-site squeeze runs
without M operations (Spartan's λ; the last bitwise bit round with the coefficients; the boundary points with RAM
Twist's γ; the RAM root γ with step 0's γ; the σ–γ runs into lockstep steps 1 and 4; DL-A's and DL-B's κ_6, DL-C's κ_4
with the next γ; Trees B 2; the Shout tree 3) and 10 + d with M operations (the batched Spartan has no row-challenge–λ run: CPU Spartan's and M-Spartan's are gone;
the Trees B + M lockstep has σ–γ runs into every step but step 3, where Trees B's leaves open: d − 2, replacing Trees
B's 2 and Trees M's d − 1; DL-B's κ_4 runs with register Twist's γ instead of Trees M's first), d = ⌈log2 n⌉ the depth of Trees M (a
pair table adds, while ℓ ≤ n − 3, DL-M2's κ_4 with the row merge's γ; its tree is in the lockstep); every run is within
2^-128 per query. For an image without M operations:

| n | ΣL (shared) | ΣL (separate) | Interactive error (frontend) | Grinding work |
| ---: | ---: | ---: | --- | ---: |
| 17 | 1613 | 2179 | 2^-117.34 | 2056 |
| 20 | 1826 | 2488 | 2^-117.17 | 2332 |
| 22 | 1968 | 2694 | 2^-117.06 | 2548 |
| 24 | 2110 | 2900 | 2^-116.96 | 2732 |

The ledger is `docs/security/artifacts/ledger_rv64imac_shared.py` (`docs/security/artifacts/ledger-rv64imac-shared.json`),
which imports `ledger_rv64imac.py` unchanged, re-orders and replaces its sites as above and checks the deltas, the run
counts, the grinding rule and the per-query target for P = 0, every op-set class and design C, n = 9..32.
`crates/magnetar/tests/fs_census_rv64imac.rs` recorded the implemented verifier under the shared schedule
(`shared_cycles_census_matches_the_ledger`: RV64I, RV64IM op sets, with and without a pair table) and checked it site by
site against its transcription and against the JSON's `census` list; it was removed with the raw RV64IMAC proof path.

## Grinding cost

The expected prover work is Σ 2^b over all sites with b ≥ 1. With the sites above it is 2722, 3112, 3404 and 3664 hash calls at n = 17, 20, 22 and 24. There are 34n + 166 sites with b ≥ 1 (914 at n = 22), including the 17 product-tree σ sites (1 bit each). The verifier checks every nonce. `crates/magnetar/tests/fs_census_rv64imac.rs` counted both from the implemented verifier (`FS_CENSUS_NL` selected further (n, ℓ) shapes); it was removed with the raw RV64IMAC proof path.
