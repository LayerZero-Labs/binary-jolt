# Fiat–Shamir challenge sites, grinding and interactive error

Status: research prototype, not admitted for production. This file is the Fiat–Shamir ledger of the RV64IMAC
protocol on raw images, whose sites kind 0 shares, and of kind 1 (Jolt ELFs). The paragraphs below give the ledgers
and the sites of the M stages and of kind 1; the sections "Squeeze runs", "Sites", "Single-copy interactive error"
and "Grinding cost" enumerate the frontend of the RV64IMAC protocol, in the stage order of README 5.9, for an image
without M operations.

**The RV64IMAC protocol.** [RV64IMAC](rv64imac.md) C7 sets its sites, with no new kind of site: the Shout
address rounds are 16 (2^16 rows, address pc[0:16]) and the register Twist's 6 (K = 64), each of loss 2 and 1
grinding bit; DL-C's γ has 29 elements and Mosaic's α 72 CPU elements; Mosaic's rounds follow the 232-bit layout.
Neither A mode adds a site (A is ROM rows of the public table), and the public-memory cap of 2^13 words adds none: the
public memory is absorbed only as its digest and RAM Twist's rounds do not depend on it. The ledger is
`docs/security/artifacts/ledger_rv64imac_shared.py` (`docs/security/artifacts/ledger-rv64imac-shared.json`). It takes
every site from `docs/security/artifacts/ledger_rv64imac.py`, which enumerates them in kind 1's stage order (J13.2)
on top of `docs/security/artifacts/ledger_bitz.py`, orders and replaces them as README 5.9 does (the shared cycle
stage, the trees without merge sumchecks and in lockstep, the M block, DL-M2 inside RAM Twist, the batched Spartan),
checks its sums against that base as a self-check, and checks every site and run within 2^-128 per query for every
admitted configuration and r₁ (158,928,384 runs).

**The M stages.** [The M extension](rv64m.md) M13 and M15 and [BitZ](bitz.md) M13′ and M16.5 set them. An
image with M operations adds M-Spartan (batched with CPU Spartan, README 5.9.6), the product relation (fpcheck over
F_p, where a site of loss L grinds the least b with p·2^b ≥ L·2^128, then BitZ Round 1, whose seed grinds
⌈128 + log2 κ₀⌉ bits), DL-M1 (a member of the shared cycle stage, README 5.9.4), DL-M2 (a member of RAM Twist's read
checking, README 5.9.5), the M Router (which also certifies CPU Spartan's mcov claim: coverage is folded into it, M7
and M8; its t phase runs inside DL-B's sumcheck and its j phase in Trees M's root layer) and Trees M (one tree, in
lockstep with Trees B, README 5.9.7); Mosaic has n_G rounds. With a pair table (design C, [BitZ](bitz.md) M16.5) it
adds the pair stage, the single table's row merge, e_p and the pair table's tree when ℓ′ ≠ 0 (the row merge while
ℓ ≤ n − 3). A κ site grinds ⌈log2 L_run⌉ of the run it opens (the last κ of a definition layer ⌈log2(lw + 1)⌉,
README 5.10.2 step 5). The ledgers are `docs/security/artifacts/ledger_rv64m.py`, which enumerates every site of the
M stages for every n = 9..32, every ℓ and every operation set, and `docs/security/artifacts/ledger_bitz.py`
(`docs/security/artifacts/ledger-bitz.json`), which imports it unchanged and replaces its product stage by the
product relation; `ledger_rv64imac_shared.py` places their sites in README 5.9's order.

**Totals** (without κ₀, which is reported apart). For 17 ≤ n ≤ 32 and the full operation set, 9 ≤ ℓ ≤ min(n − 1, 22):
ΣL = **71n + 63ℓ + 493 + 2·[ℓ ≥ n − 4]** (t = 17); for every 1 ≤ ℓ ≤ n − 1, 71n + 11ℓ + 502 + Λ(t, s) +
2·[ℓ ≥ n − 4] with BitZ's term Λ(t, s) = s + 3·(t(t − 1)/2 + t·s) + 3t at the t rule's shape. An operation set without
a division has ΣL − 4 (DL-M1 has no κ_4); an image without M operations has **71n + 406** (the tables below). With a
pair table, ΣL is [BitZ](bitz.md) M16.5's closed form with the single-table total above and n_G of the 232-bit
layout with P.T; for the 39 design C configurations whose pair table lowers n_G by 1, Mosaic has one round fewer and G
is opened on the catalog row of half the carriers. The multi-site squeeze runs number 10 + ⌈log2 n⌉ with M operations
(15 for 17 ≤ n ≤ 32, 14 for 9 ≤ n ≤ 16), 14 without M operations; with a pair table 16 and 15, one fewer without the
row merge; every run is within 2^-128 per query for every admitted r₁.

**Kinds 0 and 1.** [Jolt compatibility](jolt.md) section J13 amends this ledger for the Jolt-compatible
parameter set; the ledger is `docs/security/artifacts/ledger_jolt.py` (`docs/security/artifacts/ledger-jolt.json`), which imports
`docs/security/artifacts/ledger_rv64imac.py` unchanged.
*Transcript.* The RV64IMAC protocol's, named exactly (J13.1): spongefish 0.8.0's overwrite-mode duplex sponge on the
full Keccak-f[1600] permutation (`DuplexSponge<KeccakF1600, 200, 136>`: rate 136 bytes, capacity 64 bytes), which is
not SHA-3 or SHAKE; the session identifier is derived with SHAKE128 from jolt-transcript's `PROTOCOL_ID`, and the
instance is the 32-byte session tag (`magnetar/jolt/1`) followed by the statement as a byte string; statement digests
are SHA3-256. The per-query rates below are in the classical random-oracle model of README 1 (each squeeze run one
oracle answer); that model rests on the ideal-permutation analysis of this construction (Chiesa and Orrù 2025,
Construction 3.3), which this ledger does not re-derive (J13.1).
*Kind 0*: the RV64IMAC protocol's sites, site for site, in README 5.9's order. *Kind 1* (the Jolt EEI) has its own
stage order (J13.2): Next, the shift and load Routers, the M block, the store Router, RAM Twist, Trees A (merge, then
groups by ascending D), DL-A (bitwise layer, then broadcast), DL-B with the M Router, Trees M, register Twist, Trees B
(merge), DL-C, Shout, each reduction with its own cycle rounds. Its base is the site list of `ledger_rv64imac.py`'s
`frontend_sites`: that order with the RV64IMAC protocol's table sizes (the rows marked "kind 1" in "Sites" below in
place of the shared cycle stage, the lockstep batches and the batched Spartan). On that base Shout's address rounds
are w_f (base: 16) and its tree D = 2^⌈log2 w_f⌉ (one D = 32 group for 17 ≤ w_f ≤ 29); Next's μ and boundary points gain
D.pc_hi; Mosaic's α and n_G follow the kind-1 layout (J10.2); RAM Twist's address rounds are L; each precommitted
slot (committed program, trusted advice) adds a per-slot Mosaic over its logical size, α (loss 1, 0 bits) and n_S
rounds (loss 2, 1 bit), after G's Mosaic, so no frontend site depends on the backend; and the register and RAM sites
of J8.4 and J6.5 (register Twist 7 address rounds; the region check's zero-check point ρ_z, which with the read
batching γ forms one squeeze run of loss n + 1 and grinds ⌈log2(n + 1)⌉ bits; the final-RAM point (r_f, r_o) of
v + 6 coordinates, which with the Val β forms one run of loss v + 7 and grinds ⌈log2(v + 7)⌉ bits). No new kind of
site. ΣL(kind 1) = ΣL_base + 2(w_f − 16) + [tree(D_S) − tree(16)] + 2Δn_G + 2(L − 20) + Σ_slots (1 + 2n_S) +
n + v + 8, where ΣL_base is the base's ΣL: for an image without M operations at L = 20, **103n + 428**, the rows of
"Single-copy interactive error" below with the shared cycle stage's batching coefficients and shared rounds (5n + 1)
replaced by Next's n rounds (2n), the three Routers' t rounds (4n, 4n, 5n) and the bitwise layer's cycle rounds (3n),
Trees A's root coefficient and lockstep (15n + 41) by a merge (2n + 1) and the D = 4, 8, 32 groups (30n + 62), and a
merge (2n + 1) before Trees B; for an image without M operations at (w_f, L, n_P, n_T) = (21, 24, 29, 22) (output
block 2^v words with v = 1) **107n + 573** (without the sites of J8.4 and J6.5: 106n + 564). Every site and squeeze
run within 2^-128 per query (J13.4's grid). The PCS sections are per backend and per slot (J10.5), one opening per
slot: Akita on its certified rows (2^18 … 2^32), WHIR (2^15 … 2^32) and flock (2^15 … 2^31) on their exported site
tables, which `docs/security/artifacts/ledger_jolt.py` imports and re-checks site by site and run by run (every squeeze run ≤ 2^-129 with
grinding: flock's by its exported run membership, WHIR's by J10.5's grind-headed joint bound), precommitment binding
sites included.

Below, all challenges are uniform in K = GF(2^128), |C| = 2^128 (the M stages' fpcheck sites are uniform in F_p).

For a site with interactive loss L (the size of the bad set in Schwartz–Zippel or sumcheck terms), the grinding bits are b = `grind_bits_for_loss(L, 2^128, 128)`, i.e. ⌈log2 L⌉; a site that heads a squeeze run of several sites grinds ⌈log2 L_run⌉ of its run (below), except a product-tree σ (1 bit). A b-bit grinding proof is absorbed immediately before the site's challenge. The target is the per-query rate L/(2^128·2^b) ≤ 2^-128 for every role.

Section numbers refer to [README.md](README.md). Below, n = log2 T and L_ram = log2 RAM words. A site is one challenge draw of m elements (README 8); "one per claim" means one site whose m is the claim count.

## Squeeze runs

Challenges drawn back to back with nothing absorbed between them (a 0-bit grinding check absorbs nothing) come from one oracle query. The per-query rate is therefore priced per **squeeze run**: a maximal sequence of challenge sites with no absorption between them, gated by the grinding proof of its first site. A run with total loss L_run and gate b must satisfy L_run/(2^128·2^b) ≤ 2^-128. The frontend of an image without M operations has 14 runs with more than one site:

| Run | L_run | Gate b | Rate |
| --- | --- | --- | --- |
| product-tree σ, then the next layer's or lockstep step's γ (7 runs per proof: Trees A's lockstep into steps 1 and 4, Trees B 2, Shout tree 3) | 2 | 1 (σ grinding) | 2^-128 |
| Trees A's RAM root coefficient, then the lockstep's step-0 γ (5.9.2) | 2 | 1 | 2^-128 |
| last F2^128 row-phase round challenge, then λ (5.1) | 4 | 2 | 2^-128 |
| the bitwise layer's last bit-round challenge, then the shared cycle stage's batching coefficients (5.9.1) | 4 | 2 | 2^-128 |
| Next's boundary points, then RAM Twist's γ (5.9.1 step 4) | 5 | 3 | 2^-128.68 |
| a definition layer's last κ_lw, then the next stage's batching γ (DL-A's and DL-B's κ_6: 7; DL-C's κ_4: 5) | ≤ 7 | 3 | ≤ 2^-128 |

Every other site is alone in its run, and the per-site rows below are the per-query rates. The interactive error (sum of losses) does not depend on how sites group into runs.

**The seam.** The last frontend site is Mosaic's last high round (loss 2, 1 bit). The prover then sends v_G, which is absorbed, so that round's challenge is alone in its run and no frontend challenge shares a squeeze with the PCS: the PCS opening absorbs its own order-0 data and the binary statement before its first challenge (its sites are priced by its grinding plan, below). `crates/binary-jolt/tests/fs_census_rv64imac.rs` records the implemented verifier's sites, grinding checks and absorptions and checks these 14 runs (8 of gate 1, two of gate 2, four of gate 3) and no other.

## Sites

Rows marked "kind 1" are sites of kind 1's order (J13.2) only; the RV64IMAC protocol runs those reductions' cycle rounds in the shared cycle stage and has no merge sumcheck.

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
| 5.2 | boundary bit points (pc: 4 coordinates; cause: 2; one site), after the shared cycle stage's terminal values; with RAM Twist's γ in its run without M operations | 4 (run: 5) | 3 (2 with M operations) |
| 5.3 | shift Router h, s, i rounds (15) | 2 | 1 |
| 5.4 | load Router h, x, a′ rounds (12) | 2 | 1 |
| 5.5 | fresh increment point (ν_t, ν_o) | n+6 | ⌈log2(n+6)⌉ |
| 5.5 | store Router h, x, a′ rounds (12) | 2 | 1 |
| 5.10.3 | bitwise-layer bit rounds (6), before the batching coefficients | 3 | 2 |
| 5.9.1 | shared cycle stage batching coefficients (5; one site, after every member's starting claim) | 1 | 0 |
| 5.9.1 | shared cycle rounds (n; Next, the shift, load and store Routers' t phases, the bitwise layer's cycle rounds) | 5 | 3 |
| 5.2 | Next rounds (n; kind 1) | 2 | 1 |
| 5.3, 5.4 | shift and load Router t rounds (n each; kind 1) | 4 | 2 |
| 5.5 | store Router t rounds (n; kind 1) | 5 | 3 |
| 5.10.3 | bitwise-layer cycle rounds (n; kind 1, after its 6 bit rounds) | 3 | 2 |
| 5.6, 5.7 | Twist read/write batching γ (one per claim) | 1 | 0 |
| 5.6, 5.7 | Twist read/write cycle rounds (n) | 3 | 2 |
| 5.6, 5.7 | Twist address rounds (6 / L_ram) | 2 | 1 |
| 5.6, 5.7 | Val-evaluation β (one per value point) | 1 | 0 |
| 5.6, 5.7 | Val-evaluation rounds (n) | 3 | 2 |
| 5.9.2 | Trees A's RAM root coefficient γ (one site); the lockstep's step-0 γ follows it in its run | 1 (run: 2) | 1 |
| 5.9.3 | Trees A lockstep: per step s, one γ (one per active tree), s + n rounds, one σ (one per active tree); 5 steps for D_max = 32 | 1 / 3 / 1 | 0 / 2 / 1 |
| 5.0 | tree-merge γ_1 … γ_{m−1} (one site per merged group, γ_0 = 1; kind 1) | 1 | 0 |
| 5.0 | tree-merge rounds (n; kind 1) | 2 | 1 |
| 5.0 | product-tree batching γ (one site per layer per group, one per tree) | 1 | 0 |
| 5.0 | product-tree layer rounds ((log2 D − l)+n per layer) | 3 | 2 |
| 5.0 | product-tree σ (one site per layer per group, one per tree); with the next layer's γ it forms one squeeze run of loss 2 | 1 (run: 2) | 1 |
| 5.10.2 | definition-layer γ (one per input claim) | 1 | 0 |
| 5.10.2 | definition-layer rounds (n) | 3 | 2 |
| 5.10.2 | definition-layer κ_lw (one site per distinct virtual source width per layer) | lw | ⌈log2 lw⌉ (0 if lw ≤ 1); a layer's last κ: ⌈log2(lw + 1)⌉ |
| 5.8 | Shout γ (one per claim) | 1 | 0 |
| 5.8 | Shout address rounds (16) and cycle rounds (n) | 2 | 1 |
| 7.2 | Mosaic α_i (one per claim) | 1 | 0 |
| 7.2 | Mosaic rounds (7 + (n+1) = n+8) | 2 | 1 |
| 7.3 | none: Mosaic's claim is the PCS statement, with no frontend ring switch | — | — |
| PCS | binary-source internal sites, on the width-1 claim G̃(r_G) = v_G | per its grinding plan | per plan |

With M operations the batched Spartan (README 5.9.6), DL-M1 in the shared cycle stage (5.9.4), DL-M2 in RAM Twist (5.9.5) and the Trees B and M lockstep (5.9.7) set their sites as [the M extension](rv64m.md) M13 lists them; the shared rounds keep loss 5 and 3 bits (DL-M1's zero-extended rounds have degree 3).

The verifier completes no challenge site. All verifier work is deterministic (README section 6).

**Losses.**
- **τ.** The zero-check Σ_row eq(τ_t, row)·Σ_u eq(τ_u, u)·(…) is multilinear in each of the n + 7 + 5 = n+12 coordinates of τ. The grinding is ⌈log2(n+12)⌉ (`crates/binary-jolt/src/spartan.rs` `g_tau`, pinned by a test for n = 8…30).
- **κ_lw.** Loss lw for the whole site, however many blocks share κ_lw: the escape event is an intersection over the wrong blocks, bounded by one block's lw/|K| (README 5.10.2, "Why one κ per width suffices"). A union bound would give m·lw and is not the right argument. Without M operations the κ sites are κ_7 and κ_6 (DL-A), κ_7 and κ_6 (DL-B), κ_7 and κ_4 (DL-C): 3 grinding bits each.
- **Boundary bit points.** The same intersection argument gives loss max(4, 2) = 4 for the single site.
- **Shared cycle stage.** The batching coefficients have loss 1 (a nonzero error vector cancels for one coefficient vector in |K|); the shared rounds have degree 5, the store Router's t phase (README 5.9.1).
- **RAM root coefficient.** If only RA(r_t)'s claim is false the combination is false for every γ, otherwise it is affine in γ: loss 1 (README 5.9.2).
- **Tree merge (kind 1).** γ_0 = 1 keeps the loss at 1 (README 5.0). The merge sumcheck has degree 2 (W·RA).
- **Bitwise layer.** It has one input claim, so no coefficient of its own; its rounds have degree 3 (eq·xa·b).

## Single-copy interactive error (frontend, exact)

The single-copy interactive error is ΣL/2^128, where ΣL sums the loss of every frontend site the verifier runs for an image without M operations, in the stage order of README 5.9, at L_ram = 20. The table enumerates every site. Spartan's rows are listed separately.

A product-tree group with D = 2^d runs d layers. Layer l has (d − l) + n rounds of loss 3 plus one γ site and one σ site of loss 1, so a group costs 3·(d·n + d(d−1)/2) + 2d whatever its number of trees: D = 4 gives 6n + 7, D = 8 gives 9n + 15, D = 16 gives 12n + 26, D = 32 gives 15n + 40. A lockstep batch whose deepest tree has D = 2^d costs the same as one group of that D (README 5.9.3).

| Stage | Sites (loss each) | ΣL |
| --- | --- | --- |
| Spartan: τ | 1 site (n+12) | n + 12 |
| Spartan: F2 row phase | 7 rounds (3) | 21 |
| Spartan: F128 row phase | 5 rounds (3) | 15 |
| Spartan: λ | 1 site (1) | 1 |
| Spartan: cycle phase | n rounds (3) | 3n |
| Spartan: ρ | 1 site (1) | 1 |
| Spartan: inner phase | 10 rounds (2) | 20 |
| Shared cycle stage: Next's μ | 1 site (1) | 1 |
| Shared cycle stage: shift Router local rounds | 15 rounds (2) | 30 |
| Shared cycle stage: load Router local rounds | 12 rounds (2) | 24 |
| Shared cycle stage: fresh point and store Router local rounds | ν (n+6); 12 rounds (2) | n + 30 |
| Shared cycle stage: bitwise bit rounds | 6 rounds (3) | 18 |
| Shared cycle stage: coefficients and shared rounds | coefficients (1); n rounds (5) | 5n + 1 |
| Shared cycle stage: Next's boundary points | 1 site (4) | 4 |
| RAM Twist | γ (1); n rounds (3); 20 address rounds (2); β (1); n Val rounds (3) | 6n + 42 |
| Trees A: RAM root coefficient | 1 site (1) | 1 |
| Trees A: lockstep (D_max = 32) | 5 steps: γ (1); s + n rounds (3); σ (1) | 15n + 40 |
| DL-A: broadcast layer (ramaddr) | γ (1); n rounds (3); κ_7 (7); κ_6 (6) | 3n + 14 |
| DL-B: broadcast layer (xa, b) | γ (1); n rounds (3); κ_7 (7); κ_6 (6) | 3n + 14 |
| Register Twist | γ (1); n rounds (3); 6 address rounds (2); β (1); n Val rounds (3) | 6n + 14 |
| Trees B: group D = 8 (RA_1, RA_2, two WA trees) | 3 layers | 9n + 15 |
| DL-C: broadcast layer | γ (1); n rounds (3); κ_7 (7); κ_4 (4) | 3n + 12 |
| Shout | γ (1); 16 rounds (2); n rounds (2) | 2n + 33 |
| Shout tree, group D = 16 | 4 layers | 12n + 26 |
| Mosaic | α (1); n+8 rounds (2) | 2n + 17 |
| **Total** | | **71n + 406** |

Spartan contributes 4n + 70 in total and the shared cycle stage 6n + 108. In general the RAM Twist address rounds contribute 2·L_ram and the RAM tree has D = 2^⌈log2 L_ram⌉; the total above is for L_ram = 20.

| n | ΣL | Interactive error (frontend) |
| ---: | ---: | --- |
| 17 | 1613 | 2^-117.34 |
| 20 | 1826 | 2^-117.17 |
| 22 | 1968 | 2^-117.06 |
| 24 | 2110 | 2^-116.96 |

The total is the sum of the 25 rows above (Spartan's 7 rows, 4n + 70 in total, then 18 stage rows), re-added row by row: 71n + 406, the figures of `docs/security/artifacts/ledger-rv64imac-shared.json` for an image without M operations, which `ledger_rv64imac_shared.py` also checks row by row.

**This figure is reported, not gated.** The non-interactive guarantee is the per-query rate above. The PCS adds its own interactive terms (under Akita, for its `wide-c-v1` rows and the width-1 claim). The security report recomputes the sum against the code.

`crates/binary-jolt/tests/fs_census_rv64imac.rs` records the implemented verifier and checks it site by site against its transcription and against the `census` list of `docs/security/artifacts/ledger-rv64imac-shared.json` (RV64I, RV64IM operation sets, with and without a pair table).

## Grinding cost

The expected prover work is Σ 2^b over all sites with b ≥ 1. With the sites above it is 2056, 2332, 2548 and 2732 hash calls at n = 17, 20, 22 and 24. There are 23n + 158 sites with b ≥ 1 (664 at n = 22), including the 13 one-bit coefficient sites (Trees A's RAM root coefficient and the 12 product-tree σ sites: Trees A's lockstep 5, Trees B 3, the Shout tree 4). The verifier checks every nonce. `crates/binary-jolt/tests/fs_census_rv64imac.rs` counts both from the implemented verifier (`FS_CENSUS_NL` selects further (n, ℓ) shapes).
