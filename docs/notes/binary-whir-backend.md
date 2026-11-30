# Binary WHIR behind the `Pcs` trait: design note

**Status:** experimental, non-admitted. Code: `crates/binary-jolt/src/pcs/hash/whir/` (feature `pcs-whir`), vendored
library `third-party/plonky3-0d803737/`. Soundness: [the binary-WHIR soundness analysis](binary-whir-adaptation.md)
(cited below by section and lemma: Lemma A, Lemma 2′, Lemma O3, Lemma O4″, Theorem 11), which an independent review
of the protocol as implemented checked; the review itself is not part of this repository. Its findings (W-*) are built
in, each with its test (§6). This note fixes the formats a GPU prover must reproduce bit for bit and maps every
protocol step to its code.
Security claim (the spec's README §1, `specs/binary-jolt/README.md`, as the analysis states it): every Fiat–Shamir
squeeze run is at most 2^-128 per random-oracle query in the classical ROM, grinding counted (runs that hold two sites,
r″ with λ and a round's indices with γ, are summed by the security ledger's run check; the analysis's §7), so (Q_A + R)·2^-128 for Q_A prover queries and R
verifier queries; the Merkle trees are compiled as in BCS16 with Keccak-256 modeled as a random oracle (a root fixes
the word its query log determines; collision or inversion about (Q² + Q)/2^256; adaptation note, opening); no end-to-end bound and
no post-quantum claim. Interactive sum (reported, not a gate): Σ_s ε_s without grinding is 2^-112.6 .. 2^-111.0 at
rate 1/4 and 2^-113.0 .. 2^-112.3 at rate 1/16 over the certified rows (§4).

## 1. Parameter sets

Both are Plonky3's `BinaryWhirProfile::proven_list_decoding` (Johnson regime, agreement 1.05·√ρ, η = √ρ/20 > 0
pinned: beyond Johnson the needed conjectures are false in characteristic 2) at a 129-bit per-term target
with a 16-bit query-PoW budget, first fold 6 variables dropping 4 domain bits, then folds of 4 dropping 1, 3..6
variables sent in the clear. The query phases are pinned (`params.rs`); every key re-derives the schedule and refuses
it unless the profile is one of the two, the size is certified, the derived phases are the pin (m3) and the
shape is the priced one (one OOD point per round, no folding PoW, no opening-time commitment OOD; W-I3, W-I4).
Certified rows: 2^15 ..= 2^32 carriers: both sizes `admits_n` asks for (N = 2^(n+1), 2^(n+2)) at n = 22..30
(W-P1), and the small program and advice slots of the Jolt-compatible parameter set down to 2^15. Anything else is `NotAdmitted`.

| set | type | rate | query phases (t, g), rounds 1.. then final |
|---|---|---|---|
| default (binary-jolt's default hash backend; `pcs::hash::DefaultHash`) | `BinaryWhir<Quarter>` | 1/4 | (122, 16), (59, 16), (33, 16), (23, 16), (18, 14), (15, 11), (12, 16) |
| optional smallest-proof profile (multi-GPU nodes) | `BinaryWhir<Sixteenth>` | 1/16 | (59, 16), (39, 15), (26, 14), (20, 11), (16, 11), (13, 13), (11, 15) |

A geometry with R rounds uses the first R + 1 phases (R = 1 at 2^15, 2 at 2^16..2^19, 3 at 2^20..2^23, 4 at
2^24..2^27, 5 at 2^28..2^31, 6 at 2^32; the exact schedule of every row is in the export).
The review's independent derivation gives exactly these phases for both sets (W-P3).

**Fold schedule at 2^L carriers** (μ₀ = L + 1 packed variables): folds [6, 4, …, 4] while more than 6 variables
remain, then the final sumcheck on the rest. Round i's polynomial has μ_i = μ₀ − 6 − 4(i − 1) variables; its codeword
has rate 2^-R_i with R_i = R₀ + 2 + 3(i − 1) (R₀ = 2 or 4): 4, 7, 10, 13, 16, 19 for rate 1/4 and 6, 9, 12, 15, 18, 21
for 1/16 (the sixth round only at 2^32 carriers).

## 2. Commitment (a GPU prover reproduces it exactly)

1. **Words.** Carrier w (128 bits, GHASH bit order) is words 2w (bits 0..63) and 2w + 1 (bits 64..127) of Plonky3's
   `Poly64` = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1), bit v of a word the coefficient of x^v. So the 2^(L+1) words are P's
   bytes read as little-endian u64.
2. **Matrix.** The words as a row-major 2^(μ₀−6) × 64 matrix: column b holds the words whose 6 low index bits are b
   (suffix stacking), row w′ is words 64w′ .. 64w′ + 63.
3. **Encode.** Each column's 2^(μ₀−6) entries are novel-basis coefficients: c_b(y) = Σ_w′ m_(w′,b)·Π_i W_i(y)^(w′_i),
   W₀ = x, W_(i+1) = W_i² + W_i, evaluated at y_j = Σ_r j_r·v_r for j < 2^(μ₀−6+R₀) (Plonky3's Cantor basis
   v₀ = 1, v_r² + v_r = v_(r−1); the table is `CANTOR_BASIS` in `binary-field/src/poly64.rs`). Codeword row j is the 64 values
   c_b(y_j), natural order. Equivalently: replicate the message 2^R₀ times and run the LCH butterflies
   (u′ = u + t·v, v′ = v + u′) on layers R₀ .. d₀ − 1, block b's twiddle Σ_r b_r v_(r+1).
4. **Merkle.** Leaf j = Keccak-256 (original padding 0x01, not SHA3's 0x06) of row j's 64 words as little-endian bytes
   (512 bytes); parent = Keccak-256(left ‖ right); one root (cap height 0).
5. **Commitment bytes.** Per-proof slot: `[0x57, slot, L, R₀] ‖ root` (36 bytes). Precommitted slot (program, trusted
   advice): `[0x58, role, L, R₀] ‖ root ‖ t~(z)` (68 bytes, §3.1; the role, not the slot id, so the same bytes serve
   every layout). `decode` checks header, slot or role, and shape against the key.

A GPU prototype (not part of this repository) reproduces this root bit for bit at n = 22..27. Its opening replays Plonky3's own drivers and reads the folded ring-switch weight through one read-only accessor in the
vendored copy, `DeferredWeight::into_folded_parts` (in `local.diff`; no transcript or proof byte changes). The GPU
prover writes the same hint with `codec::encode_hint` (`#[doc(hidden)] pub`, with the other seam helpers).

## 3. Transcript (all on binary-jolt's jt transcript through the PCS channel, `pcs/channel.rs`)

**Commit time, per-proof slot** (`send_commitment` / `receive_commitment`, before the PIOP's first challenge):
1. message: the 36 commitment bytes (the root absorbed);
2. z = `challenge_k2(μ₀)`, each 32-byte squeeze read as a `Poly256` = Poly64[y]/(y^4 + y^3 + y + x^3 + x) element
   (limbs c₀..c₃, 8 bytes LE each): uniform on EF^μ₀;
3. message: t~(z) = Σ_w eq(z, w)·t(w) (eq big-endian over the word index), 32 bytes.

**Opening** (`open` / `verify`): Plonky3's `open_weighted_deferred` on two weighted claims, (1) Mosaic's G~(r) = v as
the point r reversed and embedded (GHASH → GF(2^256), the θ table) with eq low weights over the 6 bit coordinates,
and (2) the OOD claim t~(z) with low weights x^v. Plonky3's challenger traits run on the channel (`transport.rs`):

- every observed value is appended to the pending *observe run* as a tagged item (1 ‖ 8-byte `Poly64`, or 2 ‖ a
  32-byte Merkle root); before each *draw group* (a maximal run of draws) the run is sent as one byte message;
- a `Poly64` draw is the low 64 bits of `challenge_k(1)` (an EF draw is four); a query index of b bits is
  `challenge_positions(1, b)`; a PoW is the channel's `grind(g)` (jt Keccak, nonce in the NARG; Plonky3's witness 0).

The draw groups, from the parameters alone (`transport::schedule`):

| step | message before it carries | draws |
|---|---|---|
| ring switch | Plonky3's framing, both claims' tensors ŝ₁, ŝ₂ (each 256 `Poly64` rows in ascending order u = 0..255: bit v of row u is GF(2)-coordinate u, bit u mod 64 of limb ⌊u/64⌋, of the tensor's EF column v) | r″ (8 EF), λ (1 EF) |
| WHIR batching | framing | 1 EF |
| first fold, ×6 | the round's sumcheck polynomial | 1 EF |
| round i: OOD | round i's root | 1 EF per OOD point (one) |
| round i: queries | the OOD answer | PoW g_i; t_i stratified indices of the previous codeword (for each set bit 2^j of t_i, highest first, 2^j indices of b − j bits, b = log2 of its rows); γ (1 EF) |
| round i: folds, ×4 | the sumcheck polynomial | 1 EF |
| final queries | the final polynomial | PoW g; stratified indices |
| final sumcheck, ×final_vars | the sumcheck polynomial | 1 EF |

The prover checks its own draw groups against the schedule and refuses to write a proof otherwise.

**Several slots (W-C3).** One independent opening per slot, in layout order, on the same transcript: each slot's
two claims, its own ring switch, its own WHIR rounds, then its hint; errors add. No batched
multi-codeword WHIR. Exact EOF after the last slot.

**Hints (W-C2), compact codec (`codec.rs`).** One per slot, after that slot's last message, written and read against
the slot's absorbed commitment (the channel's token: the commitment message of a per-proof slot, the seam's absorbed
encoding of a precommitment; both carry the root at bytes 4..36). The verifier reads it with `recv_hint(token, check)`,
and the check runs the whole opening: it takes the root from the token's data, rebuilds the proof object from the tape
and the hint, and runs Plonky3's verifier on the tape, so it accepts exactly the hints of an accepting opening. The
crate's tests probe this with mutations of every hint the check accepts (one flipped bit per byte up to 4 KiB, 256
sampled positions and both ends above; a byte appended, the last byte removed) and with targeted mutations of every
hint field (`every_hint_field_is_checked`); they sample, they do not try every mutation. The hint is the
query phases' Merkle decommitments and nothing else, at fixed width. Per phase (rounds 1.., then the final phase), r
opened rows of 2^fold elements (8 bytes per `F` in the first phase, 32 bytes per `EF` after: limbs c₀..c₃, 8 bytes
LE each), then the sibling count (u32 LE) and the digests (32 bytes each, Plonky3's pruned multiproof order). Row
counts and widths come from the geometry; the hint must be consumed exactly and is at most `max_hint_bytes(g)` (rows
plus unpruned paths), checked before it is parsed.

The verifier rebuilds every other field of Plonky3's proof object (both ring-switch tensors, every sumcheck
polynomial, the round roots, the OOD answers, the final polynomial) from the messages it absorbed (`reconstruct`):
each is the trailing part of its message, in the schedule's order (message 0 holds claim 0's setup and tensor, then
claim 1's setup, its point and 64 low weights, and tensor). PoW witnesses are Plonky3's 0 and are not sent. So no
absorbed value has a second copy in the proof, and the only data not absorbed are Merkle decommitments checked
against absorbed roots. A wrong layout could only break completeness: Plonky3's verifier still checks
every observation against the tape. The honest prover rebuilds its own proof object from its own events and refuses
a hint that does not (`codec::rebuilds`). `every_transcript_element_is_bound` and `every_hint_field_is_checked` check
this on the channel (§6).

**Verifier, two passes.** (1) `read_tape` replays the schedule on the channel: it reads each message, parses its
items, draws exactly the prover's draws and checks each PoW. (2) Plonky3's verifier (vendored, with the W-I1 patch)
runs on the decoded proof object with `TapeVerifier`: every observation must equal the tape's next item, every draw
returns the tape's next value of that kind and width, every PoW check consumes the tape's next PoW with witness 0, and
the tape must be fully consumed. Then the next slot; then exact EOF.

### 3.1 Precommitted slots (W-C1)

The seam absorbs a precommitment (the program at key generation, trusted advice from its provider) as two public byte
strings, each framed as a byte string and not written to the NARG: `absorb_public(tag ‖ slot)` with the tag
`magnetar-pcs/precommitment` and the slot id (1 byte), then `absorb_public(encode(c))` (`seam::absorb_precommitment`;
J13.1 item 2, J10.3), before the per-proof commitments, and never calls `send_commitment` for it.
The analysis (§10.2, and §10.5 for precommitted slots) needs every committed slot's OOD sample fixed before the PIOP's first challenge. The backend puts it
into the commitment:

1. `commit` computes the root, then z ∈ EF^μ₀ = the first μ₀ K2 squeezes (read as EF, as above) of a jt transcript of
   its own, `magnetar/pcs/binary-whir/precommitment-ood`, over a slot-local domain and the root; then ã = t~(z).
   The domain (`SlotGeometry::precommitment_domain`) is the backend id, the profile (rate, folds, PoW budget,
   derivation target, pinned phases), the row descriptor, the slot's carrier count and its role. It does not include
   the slot id, the layout, the trace size or any other slot, so one commitment of the program
   C_P or of trusted advice C_T serves every proof that uses it (`w_c1_a_precommitment_serves_every_trace_size_and_layout`:
   the same bytes verify under a 2^23-trace layout and a 2^24-trace layout with advice, the program at different
   slot ids).
2. The commitment is `[0x58, role, L, R₀] ‖ root ‖ ã`. `decode` derives z again from the domain and the root.
3. The seam's public absorb of `encode(c)` absorbs ã before any per-proof commitment and before the PIOP.
4. The opening proves (z, ã) as ring-switch claim 2, exactly as for a per-proof slot (c = 2).

*Argument.* Model the precommitment transcript as a random oracle H on (domain, root). The extractor reads f₀
from the provider's hash-oracle queries that built the tree under the root (BCS16, with Keccak-256 modeled as a random
oracle; the openings alone do not reveal f₀), so f₀ is fixed when the root is first used, except on a hash collision
or inversion; for a fixed root, z = H(·, root) is uniform on EF^μ₀ and independent of everything chosen
before the root, so by the analysis's §10.2 two distinct list members u ≠ u′ ∈ Λ(f₀, δ₀) agree at z with probability at most
C(ℓ₀, 2)·μ₀/|EF|. A provider may try Q roots; each try is one oracle query, so the error is Q·C(ℓ₀, 2)·μ₀/2^256 ≤
Q·2^-240 at μ₀ ≤ 33, ρ = 1/4: the per-query site "precommitment OOD" that `Pcs::sites` lists for a precommitted
slot, of the same size as the per-proof commitment OOD (the static exports `j7w_sites_*.json` hold the per-proof row
only; the security ledger maps it to the precommitted slots, `docs/security/artifacts/ledger_jolt.py`). Outside that event at most one list member is consistent with ã, the committed witness is
fixed when the commitment is (before any proof that uses it, so before the PIOP's first challenge), and the PIOP's
sites are not multiplied by ℓ₀. ã is bound by the seam's absorb (a different ã changes every later challenge;
`w_c1_precommitments_bind_their_ood_sample`), and a false ã fails the opening's claim 2, which the opening checks
with the ring-switch, batching and WHIR errors (Lemma O4″, the analysis's §10.4). The
precommitment is tied to binary WHIR and to this slot's parameters: `decode` refuses another role, size or rate (the
encoding names the role, not the slot id, so the same bytes serve the program at any slot id),
and the parameter set fixes one backend. Two slots of one role and size get the same point for the same root,
which needs nothing: the point only has to be fixed before the PIOP and independent of the committed word, and it is
a function of the root. The seam is unchanged.

## 4. Fiat–Shamir sites and the ledger

`sites.rs` computes every site from the live geometry: the analysis's formulas (commitment or precommitment OOD, ring
switch r″ and λ with c = 2, per-round OOD and γ, query phases, final sumcheck), and the folds priced with BCGM26's
line-MCA count (m + ½)^7·n²/(3ρ^(3/2)) at m = 20 (W-P2; DKT26's sharper count is not used); `Pcs::sites` lists every
slot's sites in layout order and refuses a row with a site above 2^-128 per query. The export is
`docs/security/artifacts/binary-whir/j7w_sites_<profile>.json` (both sets, 2^15..2^32). Checks against the live
configuration:
- the implementation ledger `docs/security/artifacts/binary-whir/impl_sites_ae1f1c054.json` (rate 1/4,
  2^23..2^31): every non-fold site row for row;
- the review's independent tables (`docs/security/artifacts/binary-whir/dr_w_sites_b2ebe6c2a_r{2,4}_bcgm26_m20.json`,
  both sets, 2^15..2^32): geometry, every query phase and every fold;
- the export file equals what the live configuration computes now.

**Interactive sum (reported, not a gate).** The export's `interactive_error_log2` (Σ_s ε_s, before grinding) over the
certified rows: rate 1/4, 2^-112.61 (2^15) .. 2^-111.43 (2^23) .. 2^-110.99 (2^32); rate 1/16, 2^-113.04 .. 2^-112.27.
With grinding counted the union is 2^-128.6 .. 2^-126.7 for both sets. The policy is per site (every site ≤ 2^-128 per
query after grinding); the sum is reported only, with no extra queries: it is consistent with BitZ's reported
κ₀ = 2^-97.82 and the per-round ≥ 128-bit convention. Bringing the union with grinding below 2^-128 at every certified
row would take one more query in phases 3, 4, 5 and 7 at rate 1/4 (worst union 2^-128.04), or in phases 2, 3, 4 and 6
at rate 1/16 (2^-128.10), at the same PoW: at most four more queries per opening.

## 5. Fields (W-C4)

F = GF(2^64) is Plonky3's `Poly64` (x^64 + x^4 + x^3 + x + 1, bit v the coefficient of x^v); EF = GF(2^256) is
`Poly256` = F[y]/(y^4 + y^3 + y + x^3 + x), limbs c₀..c₃, with F as c₀. K = GHASH GF(2^128) embeds by ψ, the θ table
(images of t^0..t^127; `field.rs`). The channel's K2 transport form (c0 then c1, 16 bytes LE each) is read as the four EF limbs
(8 bytes LE each): a bijection on 32-byte strings, used for challenges only (z), never as arithmetic. EF goes on the
wire as its four limbs. The protocol identity binds these descriptions and the θ table itself.

## 6. Obligations → tests

O1–O5 and m1–m3 are the analysis's obligations; W-* are the review's findings.

| obligation (source) | test |
|---|---|
| O1, Lemma A: Cantor recurrence below d₀ (review, recommended) | `oracles::obligation_o1_the_cantor_basis_satisfies_its_recurrence` |
| O2, Lemma 2′ (M1): stacked leaves, novel basis, T-fold | `oracles::obligation_o2_stacked_leaves_are_the_columns_encodings` (the committed leaves against an independent encoding; the T-fold identity on those leaves in reference arithmetic, not the verifier's own leaf fold, whose order an honest proof exercises) |
| O3, Lemma O3: stratified query positions, against the Merkle openings | `oracles::obligation_o3_queries_are_stratified` |
| O4, Lemma O4″: ring switch with 2 claims, weights, OOD column oracle (recommended) | `oracles::obligation_o4_ring_switch_two_claims_match_the_oracle` |
| GHASH embedding, reversed point order | `oracles::obligation_embedding_and_reversed_order_carry_g_tilde` |
| m2: c = 2 claims, live claim structure | `oracles::obligation_m2_the_live_claim_structure` (the configuration's OOD counts and folding PoW; c = 2 only through the site table's labels: the two claims themselves are built in `open_slot` / `verify_slot` and fixed by the transport schedule) |
| m3: pinned schedule, drift refused | `oracles::obligation_m3_the_pin_is_enforced` |
| m1/O5: per-site accounting, ledger from the live configuration | `tests::quarter_sites_equal_the_implementation_ledger`, `tests::every_certified_row_meets_128_bits` |
| W-P1, W-P2, W-P3: rows for 2^15..2^32, folds by BCGM26, rate 1/16 pinned | `tests::sites_equal_the_deep_review_tables`, `tests::the_site_export_is_the_live_configuration` |
| W-C1: precommitted slots bind an OOD sample before the PIOP; slot-local, reusable across n and layouts | `tests::w_c1_precommitments_bind_their_ood_sample`, `tests::w_c1_a_precommitment_serves_every_trace_size_and_layout`, `tests::conformance_with_precommitted_slots` |
| W-C2: every message absorbed before the next draw; the hint is Merkle data only | `tests::every_transcript_element_is_bound`, `tests::every_hint_field_is_checked`, `tests::the_transport_schedule_is_the_provers` |
| W-C3: one opening per slot | `tests::conformance_with_precommitted_slots`, `tests::swapped_commitments_are_rejected` |
| W-C4: fixed field representations | `tests::w_c4_field_representations_are_fixed`, `field::tests::the_ghash_embedding_is_a_ring_map_and_matches_sage` |
| W-I1: the closing weight fails closed | `tests::w_i1_the_closing_weight_fails_closed` (vendored patch in `local.diff`) |
| W-I2: leaves never node-sized (512-byte leaves, 64-byte node inputs) | `tests::w_i2_leaves_are_not_node_sized` |
| W-I3, W-I4: uncertified sizes, profiles, pins and shapes refused | `tests::uncertified_geometries_are_refused`, `oracles::obligation_m3_the_pin_is_enforced` |
| invalid witnesses: false claim, false OOD answer (per-proof and precommitted), moved point | `tests::false_claims_and_ood_answers_are_rejected`, `tests::w_c1_precommitments_bind_their_ood_sample`, `pcs::conformance::openings` |
| determinism across thread counts | `tests::proofs_are_identical_across_thread_counts` |
| PCS conformance suite | `tests::conformance_quarter`, `tests::conformance_sixteenth` |
