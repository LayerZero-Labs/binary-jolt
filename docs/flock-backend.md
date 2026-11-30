# Flock backend: protocol-to-code map, security, GPU seam

**Status:** one of binary-jolt's three PCS backends (`BackendId::Ligerito = 2`, feature `pcs-flock`). Binary WHIR at
rate 1/4 is the default hash backend, and flock stays fully supported with all three profiles. Slim and fast are the
Johnson-radius profiles; P-UD (unique decoding) is the conservative-assumptions option. This backend was reviewed by
AI agents (a deep review, cited in code comments as the flock review and in the generated site tables as DR-F), and
the fixes listed below came out of that review; it is not admitted, and the review
itself is not part of this release.

Flock's binary Ligerito (succinctlabs/flock @ `d5050a6b`, vendored as a fork in `third-party/flock/`, changes
in `third-party/flock/FORK.md`) commits a slot's carriers and opens its bit claim through Flock's ring switch and the
split-GF(2^256) Ligerito recursion. Every byte is on binary-jolt's transcript (the PCS channel,
`crates/binary-jolt/src/pcs/channel.rs`). Flock is a path dependency, so nothing is fetched from the upstream
repository at build time.

## Files

| file | what |
|---|---|
| `crates/binary-jolt/src/pcs/flock/mod.rs` | the `Pcs` impl (`Flock<P>`, `FlockSlim`, `FlockFast`, `FlockUd`), F1 (`send_commitment`, `receive_commitment`, `p_hat`), per-slot opening (`open_slot`) and verification (`verify_slot`, `rebuild`), level hints (`encode_level`, `decode_level`), identity |
| `pcs/flock/params.rs` | the profiles and their rows (`ProfileKind`, `security_config`, `SlotRow`) |
| `pcs/flock/schedule.rs` | the exact op list of a slot's opening (the protocol-to-code map below) and the level shapes |
| `pcs/flock/challenger.rs` | Flock's `Challenger` on both sides: `ProverChallenger` (enforces the schedule), `replay` (verifier phase 1), `ReplayChallenger` (phase 2) |
| `pcs/flock/sites.rs` | one Fiat-Shamir site per round, with its bound |
| `pcs/flock/tests.rs` | the tests listed below |
| `src/bin/e2e_bench.rs` | `--pcs akita\|flock-slim\|flock-fast\|flock-ud`, `--pcs-sites --pcs flock-*` |

## Field, packing and claim

K = GF(2^128) in the GHASH polynomial basis. binary-jolt's `u128` (bit i = coefficient of x^i) and Flock's
`F128 { lo, hi }` are the same bits in the same memory order, so carriers are passed without conversion. Bit 128w + j
of P's bit vector is bit j of carrier w, which is Flock's packing. A bit claim G~(r) = v with
r = (r_0..r_6 bit coordinates, r_7.. carrier coordinates) is Flock's ring-switched claim in Flock's convention: a
six-variable skip with claim-check weights `eq(r[0..6], ·)` (64 values) and `x_outer = r[6..]`, whose first coordinate
is the seventh packing bit (`ring_switch.rs`, `build_claim_weights_from_skip`).

## Profiles

| profile | backend name | regime | L0 rate | F1 | transport PoW (ring switch / batching) | review |
|---|---|---|---|---|---|---|
| slim | `slim-r129` | Johnson, η = 0.02, 2 OOD points per recursive level | 1/4 | yes | 4 / 8 (three claims; the run holds z₀) | reviewed, with the first six fixes below; derived at 129 |
| fast | `fast-r129` | as slim | 1/2 | yes | 4 / 8 | as slim |
| P-UD | `ud2-r129` | unique decoding, no OOD | 1/4 | no | 4 / none (one claim, no coefficient) | reviewed, with the ring-switch PoW, single-claim and 129-bit fixes below; derived at 129 |

slim and fast use Flock's `derive_profile` ladder with every query count re-derived at 129 bits
(`floor((129 − 16) / per-query bits) + 1` behind the 16-bit query PoW), every claim-batching PoW one bit higher than
Flock's and the consistency PoW at least Flock's strict bits for the new count. P-UD is Flock's
`derive_paper_compatible(m, 2, 128)` ladder with `ceil(113 / per-query bits)` queries behind the 16-bit query PoW, claim
PoW 1 and consistency PoW `ceil(1 + log2 ⌈log2 Q⌉)` (4 everywhere). **P-UD is derived at 129** too (the ring-switch
PoW, single-claim and 129-bit fixes below; the review's fixed ud2 ladder). SHA-256 Merkle trees everywhere.
Rows exist for 2^15..2^31 carriers (m = 22..38).

**Precommitted slots** (a committed program, trusted advice): every profile admits them, bound at commit time by
slot-local points as the WHIR backend binds its precommitted slots (W-C1, option (a)), with the review's obligations.
Under slim and fast a precommitment is bound when it is committed: its two K
points are one RO output (`challenge_k(2 log N)`) of a jt transcript of their own (domain
`magnetar/pcs/flock/precommitment-ood`) over slot-local data only: the backend id, the profile, the slot's role,
its size and row descriptor, and its whole cap (`precommitment_points_of`; never the layout, so one precommitment
serves every layout with a slot of that role and size); its two answers y = P̂(z) (32 B) end its
encoding `[0xF7, role, log2 N] ‖ cap ‖ y_a ‖ y_b`, which names the slot's role, not its slot id (a P-UD precommitment is `[0xF7, role, log2 N] ‖ cap`). `decode` recomputes the points from the cap and never reads them from the
bytes; the encoding stays canonical. The seam absorbs the encoding before any per-proof commitment, and every
opening proves both answers as packed-direct claims, batched with the bit claim behind the transport's 8-bit PoW (the
union over Λ₀), as for F1. The verifier recomputes the points again before the opening. Its site is F1's bound per RO
query (C(L₀,2)(log_n/2^128)², at most 2^-235.8 at the largest slim row). The same code serves a program commitment
the verifier recomputes itself. P-UD's precommitments carry nothing more: its list has one member.
`send_commitment` and `receive_commitment` refuse a precommitted slot. Tests:
`wc1_precommitted_slots_are_bound_at_commit_time`, `wc1_one_program_commitment_serves_any_n_layout_and_slot_id` (one
program commitment, the same bytes, verifies in proofs of two layouts with different n, slots and program slot id;
the bytes are refused as trusted advice of the same size, and another program's commitment fails); the conformance suite runs on a layout with a program and a
trusted-advice slot beside the trace for every profile.

**Backend id**: `BackendId::Ligerito = 2`, the one `BackendId` enum every backend uses (0 Akita, 1 binary WHIR,
2 flock's Ligerito, and no other; `backend_ids_are_jolt_mode`). The RV64IMAC protocol (domain separator `magnetar/rv64imac/1`)
encodes no backend byte, so its Akita proof bytes do not move.

## Protocol-to-code map

### Commitment (`commit`, `send_commitment`; verifier `receive_commitment`)

1. Flock's `commit` of the slot's carriers (L0 codeword and Merkle tree, below). The commitment is the cap at depth
   c = floor(log2 Q_0); the NARG bytes are `[slot id, log2 N] ‖ cap`, absorbed with `send_bytes`.
2. **F1** (slim, fast): one `challenge_k(2L)` gives z_a, z_b ∈ K^L (L = log2 N); the prover sends
   y_a = P̂(z_a), y_b = P̂(z_b) (`send_k`), P̂ the multilinear extension of the carriers. This happens right after the
   cap, before the frontend's first challenge. The opening proves both values as packed-direct claims.

### Opening (`open_slot`; verifier `verify_slot`)

`schedule::opening(row, packed_direct)` lists every call Flock's mixed opening makes, in order. Each op lands on the
transcript as follows:

| op | Flock call (prover / verifier) | binary-jolt transcript |
|---|---|---|
| `Public(Label)` | `observe` of a protocol label | absorbed as a public message, not written |
| `Public(InitialCap)` | Flock re-observes the L0 cap at the Ligerito start | absorbed public (the slot's commitment) |
| `Public(PackedValue(k))` | the k-th packed-direct claim value | absorbed public (F1's y_k, already in the NARG) |
| `Message{ShatV, 128}` | ring switch ŝ (128 K) | `send_k` / `recv_k` |
| `Derived{1}` | the batched Ligerito target Σ γ_k·claim_k, which both sides compute | **not sent, not absorbed** (a function of the transcript; 16 B saved); Flock's verifier uses its own value |
| `Message{OodValue}` | an out-of-domain answer | sent |
| `Message{SumcheckHalf}` | half of a GF(2^256) sumcheck message | sent (2 K) |
| `Message{Cap{l}}` | level l's Merkle cap (l >= 1) | `send_bytes` (an `Absorbed` token for level l's hint) |
| `Message{Yr}` | the final block y_r, in clear | sent |
| `Squeeze{n, site}` | `sample_*` | `challenge_k(n)`; a GF(2^256) challenge is two K |
| `Grind{bits}` | `grind` / `verify_pow` | the channel's `grind` / `check_grind` (nonce in the NARG) |
| `Unsent{2}` | the round message after the final level's last fold (the unsent final message, below) | **not sent, not absorbed**; Flock's verifier reads zeros |

The transport: labels, ŝ, `Grind(ring switch)`, `Squeeze(7, RingSwitch)`, the packed-direct labels and values,
`Grind(batching)` and `Squeeze(3, Transport)` (three claims; a single claim draws no coefficient, below). The Ligerito part, from `extension.rs`: the target
(derived, not sent), L0's point z_0 (Johnson: one sample, in the transport's round since nothing the prover chooses
comes between; its answer, its glue), the first sumcheck message, `initial_k` fold rounds, level 1's
cap, F2b's points of level 1 (all drawn, then the answers and glues), L0's query PoW and positions, consistency PoW and
α, the consistency glue into level 1; then each recursive level's k folds, the next cap, its F2b points, its queries,
α, glue; the last level's last fold is followed by Flock's unchecked round message (not sent), then y_r, its queries and
α, and the final glue.

After the slot's ops, each level's opening is written as one **hint** against its cap's `Absorbed` token (L0: the
commitment's token; level l >= 1: the token of `Message{Cap{l}}`):

- the opened rows: Q_l × 2^k_l words (16 B each), in Flock's query order;
- the capped Merkle paths: Q_l × (log2 n_l − c_l) hashes (32 B each), n_l the level's codeword length.

Their lengths are fixed by the row (`LevelShape::hint_len`). The verifier replays the schedule on the channel (phase 1:
reads messages, draws challenges, checks grinds), reads the hints, rebuilds Flock's `BatchOpeningProofLigerito` from
the records and hints (`rebuild`), runs Flock's verifier against a `ReplayChallenger` that must see exactly the
recorded calls (phase 2), and requires exact EOF. Every hint byte is checked: rows through the leaf hashes and paths
through the cap.

### Identity

`protocol` hashes the fork's commit and changes (`FORK`), the transcript version (`TRANSCRIPT`), the analysis the rows are
certified under (`ANALYSIS`: derive at 129 bits and certify at 128 per round with grinding, the site table of this
document, slot-local precommitment points, the per-squeeze-run check and the transport PoW, and the MCA theorems with
the list size, so the identity pins the analysis), the
profile and the Merkle hash; `geometry` hashes the layout and each row's descriptor (the Ligerito TOML plus cap depth,
transport PoW and F1); `setup` is transparent.

## The review's fixes

Each fix has a named test in `pcs/flock/tests.rs`.

| fix | what the backend does | test |
|---|---|---|
| **F1** (commit-time binding) | the commitment's two OOD points are one challenge (`challenge_k(2L)`) right after its cap, before the frontend; the answers y = P̂(z) are sent and opened as two packed-direct claims (batched behind 8 PoW bits). Cost: 32 B of answers, two P̂ evaluations; the opening's two claims ride factored (the fork's EqPoint in the general combine: two √L tables each, no 2^L-word eq table; `BINARY_JOLT_FLOCK_DENSE_F1=1` restores the dense tables for A/B comparisons, same bytes). L0's own late OOD point stays (Flock's validator requires it); it has no bad event and shares the transport's round | `d1_commit_time_points_bind_the_commitment_before_the_frontend`: the frontend's first challenge depends on the answers and a flipped answer is rejected; an equivocating prover (commits to P, answers with P′ ≠ P in one carrier, opens P honestly) gets no accepting proof |
| **F2b** (a level's points first) | the fork draws every OOD point of a recursive level before any answer (`extension.rs`, four loops, 19+/8−, `BINARY-JOLT FORK`): one round, C(L,2)(μ/2^128)^2 | `d2_every_point_of_a_level_is_drawn_before_its_answers`: the level's points are consecutive squeezes before its first answer (Flock's live calls follow the schedule), and changing level 1's first answer leaves both points unchanged and is rejected |
| **Ring-switch PoW** | ring-switch PoW 4 bits in every profile: 7/2^128 behind 4 = 2^-129.19 | `d3_the_ring_switch_grinds_four_bits` (every row of every profile) |
| **Single claim** | the fork: a single claim gets γ = 1 and nothing is squeezed (mixed and merged openings, prover and verifier, `pcs.rs`, four sites); P-UD's ring-switch round is 7/2^128, not 8/2^128 | `d4_a_single_claim_draws_no_batching_coefficient`: no transport squeeze in P-UD's schedule or live draws, its ring-switch loss is 7, its proof verifies; three claims keep their PoW (8 bits) |
| **Fold-round bounds** | fold rounds: BCGM25 Thm 5 (MCA up to Johnson, peer reviewed), a = (m+½)^7 n²/(3ρ^(3/2)), m = max(⌈√ρ/(2η)⌉, 3); P-UD: BCIKS20 Thm 4.1 with the review's Lemma A (CA ⇒ MCA), a = n. Never BCHKS25 Thm 4.6 | `d5_fold_rounds_use_proven_mca_bounds`: each fold site's bound recomputed from the theorem statements (and BCGM25's radius condition), its reference names the theorem, never BCHKS25 |
| **Derived at 129** | every site derived at 129 (slim, fast and P-UD) | `d6_every_site_of_every_row_is_derived_at_129` (2^15..2^31, all profiles) and the ledger checker |
| **Unsent final message** | Flock's verifier reads the round message after the final level's last fold and checks nothing about it. The backend does not send it (`Op::Unsent`): neither written nor absorbed, Flock's verifier gets zeros (−64 B) | `m5_the_detector_finds_flocks_unchecked_final_message`: tamper-and-continue over every prover message of the as-run transcript (the message sent, as Flock does) accepts exactly the two halves of that message and nothing else; `every_prover_message_is_checked`: with the fix, altering any prover message (tamper-and-continue, slim, fast, P-UD, and slim at 2^18) is rejected |

**Every prover message is checked or provably irrelevant.** Transcript messages: `every_prover_message_is_checked`
alters each one and lets the prover continue honestly from the altered transcript (a flipped byte in a finished proof
proves less: it changes every later challenge, so even an unchecked message would be rejected). Level hints (rows,
paths) enter no challenge, so a flipped byte is already tamper-and-continue; `every_field_hint_and_query_is_bound` flips
every query's row and path at every level. PoW nonces are checked by the grind (the test replaces each by the nonce one
smaller, which fails because the prover sends the least passing nonce); any other passing nonce is an equally valid
proof of work, the only thing a nonce stands for. The unsent message is the verifier's constant.

Other review items: the consistency α is charged ⌈log2 Q⌉/2^128 (the bound candidate only), which is the site table's
bound; the identity pins the analysis (`ANALYSIS`); Flock's verifier asserts on malformed shapes, which is caught:
phase 2 runs inside `catch_unwind` and any panic is a `Reject`; `panic = "abort"` is a compile error
(`cfg(panic = "abort")`), since it would turn that into an abort.

A zero-bit grind would merge the squeezes around it into one round; rows with one are refused
(`schedule::every_grind_has_bits`, checked in `SlotRow::new`) and the verifier's replay rejects one; z₀'s site is
recorded with loss 0; the hint-mutation test covers fast as well. F1's eq tables are factored (the same bytes as the
dense tables, `factored_binding_claims_prove_the_same_bytes`), and the redundant target message is not sent
(`Op::Derived`; 16 B less per slot; z_0's squeeze then joins the transport's squeeze run).

**Per-squeeze-run accounting** (the Jolt spec's ledger, J10.5). A squeeze run is a squeeze and any squeeze joined to it
(nothing the prover chooses in between). The export lists each site row's runs (`runs`) and each run's PoW
(`run_grind_bits`; `pcs::flock::site_runs`). Rows that share a run add their errors in it. Two kinds of run are shared.
The transport's also holds L0's z_0; its PoW is 8 bits for slim and fast, so the run stays at least 129 bits even if
z_0 is charged as much as the batching (at 7 bits slim's run would be 2^-128.36). Each consistency glue (into level
l + 1) also holds level l + 1's first fold round: Flock's verifier draws the glue's coefficient and then the first fold
challenge with nothing absorbed between them, so the fold round shares the glue's run and its PoW (a fold site's other
rounds have none). The fold round is at most 2^-40 of the glue's error (2^-90 under P-UD), so slim's and fast's glue
runs keep their 129.10 bits and more, and P-UD's, whose glue alone is 2^-129 with its one bit, are at most
2^-129 (1 + 2^-90), less than 10^-26 bits below 129. The test `every_squeeze_run_is_derived_at_129` checks every run
of every row (2^15..2^31, as the trace and as a precommitted slot) at 129 in f64, and
`the_exported_runs_are_the_transcripts_squeeze_runs` checks the export's run membership against the schedule's
absorptions. The imported exports (`docs/security/artifacts/backends/flock/`) and the checker's log predate the
shared glue runs (they list the glue and the first fold round as two runs) and are to be re-exported.

## Security

Policy (fixed): every round >= 128 bits with its grinding counted; derived at 129, certified at 128; every site in the
export and checked against the live configuration; the union stated. T_MAX = 23 and Akita's policy are unchanged. No
claim of production admission, QROM, hiding or new security parameters.

**Sites** (`sites.rs`; the review's site analysis, Flock's list bound L = 1/(2η√ρ)): F1 binding (C(L_0,2)(L/2^128)^2,
one round); ring switch r″ (7/2^128); transport batching (L_0/2^128, three claims; L0's point z_0 is drawn in the same round and has no bad event once
F1 or W-C1 binds the commitment); fold rounds ((2^(ℓ−1)·a + 2L)/2^256 with the fold-round MCA count a above, j = 1, the worst round);
F2b points (C(L_i,2)(μ_i/2^128)^2); OOD glue (L_i/2^128); queries ((1 − γ_i)^Q_i, behind 16 PoW bits; stratified
sampling, the review's Lemma C); consistency α (⌈log2 Q⌉/2^128, the bound member only); consistency glue (L_{i+1}/2^128);
final glue (1/2^128).

**Ledger checker.** An independent checker reads only the export of
`e2e_bench --pcs-sites --pcs flock-*`. Per row it re-derives the configuration from Flock's ladder rules and the
profile's policy and requires the live TOML to equal it (ladder, shapes, queries, every PoW, OOD samples, no fold PoW,
SHA-256, cap depth, transport PoW, F1), rebuilds the site table round by round with 60-digit decimals (the MCA counts
from the theorem statements) and requires the export to equal it (role, level, multiplicity, set, grind, loss exactly,
bounds to 1e-6 bits), then certifies every round at 129. Each size is checked twice, as the trace (F1's binding site)
and as a precommitted program slot (W-C1's binding site); every row's descriptor must also hash to its line of
`crates/binary-jolt/src/pcs/flock/rows.pins`, which `rows_equal_the_pins` checks against the live rows. Result for
slim, fast and P-UD at 2^15..2^31 carriers (the rows J10.5 certifies, the small program and advice slots included):
102 rows equal and pinned (`docs/security/artifacts/backends/flock/flock-sites-check.log`). The weakest round is
129.10 bits for fast, 129.12-129.19 for slim and 129.00 for P-UD (the consistency α: 2^3/2^128 behind 4 bits). P-UD
equals the review's fixed ud2 ledger (2^-125.184 at n = 22, 2^-124.545 at n = 30). The rows' descriptors exported by
an x86 build equal those of a macOS build byte for byte, so the pins and the identity do not depend on the platform.
Mutating a query count, a PoW or a bound, or dropping a site, fails the check.

**Interactive error sum (reported, not gated).** The gate is every Fiat–Shamir round at
least 128 bits with grinding counted, derived at 129, consistent with BitZ's κ0 = 2^-97.82, likewise reported and not
gated. The sum over the
PCS's own rounds without grinding is reported here; no queries were added for it. The second figure is the same sum
with grinding counted, then the weakest round, all for the trace slot:

| n (carriers) | slim | fast | P-UD |
|---|---|---|---|
| 22 (2^23) | 2^-111.62 / 2^-125.20 / 129.19 | 2^-111.18 / 2^-125.27 / 129.10 | 2^-111.16 / 2^-125.18 / 129.00 |
| 23 (2^24) | 2^-111.45 / 2^-124.96 / 129.19 | 2^-111.01 / 2^-124.99 / 129.10 | 2^-110.83 / 2^-124.92 / 129.00 |
| 24 (2^25) | 2^-111.45 / 2^-124.96 / 129.19 | 2^-111.01 / 2^-124.99 / 129.10 | 2^-110.78 / 2^-124.91 / 129.00 |
| 25 (2^26) | 2^-111.45 / 2^-124.96 / 129.19 | 2^-111.01 / 2^-124.99 / 129.10 | 2^-110.83 / 2^-124.92 / 129.00 |
| 26 (2^27) | 2^-111.06 / 2^-124.72 / 129.19 | 2^-110.93 / 2^-124.84 / 129.10 | 2^-110.69 / 2^-124.74 / 129.00 |
| 27 (2^28) | 2^-111.06 / 2^-124.72 / 129.19 | 2^-110.93 / 2^-124.84 / 129.10 | 2^-110.60 / 2^-124.71 / 129.00 |

A precommitted slot of the same size has the same figures.

**Tests** (`pcs/flock/tests.rs`, `cargo test --release --lib pcs::flock`, 26 pass): the fixes' tests above, and

| test | what |
|---|---|
| `conformance_slim`, `conformance_fast`, `conformance_ud` | the conformance suite (`crates/binary-jolt/src/pcs/conformance.rs`: encodings, invariance, commitments absorbed, any flipped byte rejected, swapped commitments rejected; `Keys::new` asserts the site table meets the target) on a trace layout, a three-slot layout and a layout with a program and a trusted-advice slot committed before the proof |
| `rows_are_the_reviews_r129` | slim's and fast's query and PoW ladders equal the soundness analysis's r129 ladders, P-UD's equal the review's fixed ud2 |
| `the_schedule_is_flocks_transcript_and_the_draws_are_the_site_table` | Flock's real calls equal the schedule op by op (logs 15, 16, 18, all profiles), and the live draws equal the site table's rounds |
| `every_field_hint_and_query_is_bound` | every transcript field (each message byte at three places, each nonce one smaller), every query's row and path at every level: rejected (slim, fast, P-UD) |
| `rows_equal_the_pins` | every profile's rows 2^15..2^31 hash to `pcs/flock/rows.pins` (certified by the checker with `--pins`) |
| `proofs_do_not_depend_on_the_thread_count` | the same proof bytes with 1, 3 and 8 threads |
| `the_values_are_the_independent_oracles` | P̂(z) and the bit claim against independent evaluations |
| `level_check_refuses_an_opening_at_another_position` | the level hint check alone, on capped trees (cap depth 0 to d): the opening of every other position is refused in a position's slot, the honest one accepted |
| `an_opening_at_another_position_is_rejected` | end to end, every level, slim, fast and P-UD: a query answered with another query's valid opening (swapped or copied) is rejected |
| `an_honest_opening_at_other_positions_is_rejected` | a second honest proof of the same words under another statement: its level-0 hint spliced into the first proof is rejected, the first proof's own accepted |
| `each_opening_is_bound_to_its_own_token` | a precommitted program slot and two per-proof slots: true and forged-with-true-data tokens accepted; two slots' tokens swapped, or one cap bit flipped, rejected (the header bytes are bound where the commitment is decoded) |

The last four probe what the hint detector cannot see: it flips hint bytes, so it cannot see a check that ignores the
asked position or takes the cap from somewhere other than the token's data; these do.

## GPU seam

The CPU backend calls Flock's `commit` (L0) and Flock's opening (recursive levels inside it). A GPU commit is a drop-in
when it produces the same cap, codeword and tree (Flock's CUDA NTT and SHA-256 kernels can serve unmodified).

**L0 commit of a slot with N = 2^L carriers** (`third-party/flock/crates/flock-core/src/pcs/commit.rs` `commit`):

- message: t = 2^ik lanes (ik = `initial_k`: 6 for every row in use, except slim and fast at 2^21 (4) and 2^22 (5) carriers; the row's descriptor is the source) × 2^(L − ik) columns, **LSB-lane, position-major
  SoA**: element (column p, lane l) = carrier p·t + l, stored at `msg[p·t + l]` (the carrier array as is);
- encoding: per lane, Flock's additive NTT (`AdditiveNttF128::standard(log_cols + r)`) at rate 2^-r. The message is
  replicated into the 2^r sub-blocks (the state after the first r layers on [z, 0, ..., 0]), then layers r..(cols + r)
  run. Codeword element (position p, lane l) at `codeword[p·t + l]`, 2^(L − ik + r) positions;
- leaf p = SHA-256 of the t·16 bytes of position p (lanes in order, each K as its little-endian u128);
- parent = SHA-256(left ‖ right), 64 B in, 32 B out;
- cap = the 2^c nodes at depth c, c = floor(log2 Q_0) (slim 6, fast 7, P-UD 7), left to right. The commitment's NARG
  bytes are `[slot id, log2 N] ‖ cap`.

**Recursive level l** (`extension.rs` `commit_split`, `ligerito.rs` `ligero_commit`): the folded F256 table is split
into F128 coordinates (c0, c1 adjacent, `split_coordinates`), then committed with the same layout, lanes 2^k_l
(k_l = 4), columns split_dim − k_l, rate r_l, cap depth floor(log2 Q_l).

**What the opening reads from the commitment:** Flock's `ProverData` (L0 codeword and tree: the rows at the queried
positions and their paths up to the cap) and the carriers again (`wants_carriers`: the ring switch and the first
sumcheck read P). Queries are stratified (Flock's `LevelSchedule`: Q = Σ 2^c_i, one position per depth-c_i subtree per
summand), drawn after the level's query PoW; rows and paths are emitted in that order.

**Fold schedule** (`schedule.rs` `opening`): L0 has `initial_k` fold rounds (6, but 4 and 5 for slim and fast at 2^21 and 2^22 carriers), each recursive level k_l = 4; per level
rate, columns and queries (n = 22..27 are 2^23..2^28 carriers). The final level's last fold sends no round message
(the unsent final message):

| carriers | slim: (rate, cols, Q) per level | fast | P-UD |
|---|---|---|---|
| 2^23 | (2,17,120) (4,14,60) (6,11,41) (8,8,32) (10,5,27); y_r 2^5 | (1,17,246) (2,14,120) (3,11,80) (4,8,60) (5,5,49) | (2,17,167) (3,14,137) (4,11,124) (5,8,119) (6,5,117) |
| 2^24 | (2,18,120) ... (12,3,24); y_r 2^3 | (1,18,246) ... (6,3,41) | (2,18,167) ... (7,3,116) |
| 2^26 | (2,20,120) ... (12,5,24); y_r 2^5 | (1,20,246) ... (6,5,41) | (2,20,167) ... (7,5,115) |
| 2^28 | (2,22,120) (4,19,60) (6,16,41) (8,13,32) (10,10,27) (12,7,24) (14,4,22); y_r 2^4 | (1,22,246) (2,19,120) (3,16,80) (4,13,60) (5,10,49) (6,7,41) (7,4,36) | (2,22,167) (3,19,137) (4,16,124) (5,13,119) (6,10,116) (7,7,115) (8,4,114) |

The full per-row configuration is the descriptor in the `--pcs-sites` export.

**Hooks.** Flock's `commit` already tries `crate::gpu_commit::try_commit` first (Metal, BLAKE3, rate 1/2 only; inert
here). A CUDA SHA-256 commit can plug in at that hook in the fork, or at `Pcs::commit` in `pcs/flock/mod.rs`, as long
as `FlockData` ends up holding Flock's `ProverData` with the same codeword and tree (or a GPU-resident equivalent the
opening can read rows and paths from).

## Limits and open items

- The CPU opening is Flock's; no GPU opening yet.
- No hiding, no recursion, classical XOF-ROM only, as for Akita.
