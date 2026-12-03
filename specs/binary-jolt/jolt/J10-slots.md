# J10. Slots, G layout and budget, backend byte

Part B. Interfaces: J3.4 (committed data), J4 (identity, program key, statement), the PCS interface (the `Pcs` trait
and its types in `crates/magnetar/src/pcs/mod.rs`; its conformance cases in `pcs/conformance.rs`). Sites: J13.

**Threat model of the PCS interface.** Proof and wire bytes, and anything decoded from them (a commitment's or a
precommitment's encoding, the openings and their hints), are untrusted: a backend checks all of them, and a malformed
or forged one is a typed rejection. Typed PCS objects and prover-side data passed to the public Rust API (keys and
parameters, `Commitment` and `ProverData` values, the precommitments handed to the prover) are trusted caller state:
misusing them may make a call panic or fail, but must never make an honest verifier, holding an honest key, accept a
wrong proof from wire bytes. The backends' checks of such inputs (a key against its parameter set, a precommitment
against its key) are typed refusals offered to callers, not part of the soundness argument.

## J10.1 Slots (role, lifetime, size, absorption order)

A parameter set fixes a **layout**: an ordered list of commitment slots (`Layout`). The order is the absorption
order: precommitments first, then the per-proof commitments (`pcs/mod.rs`, "Slots").

| Order | Slot (`SlotId`) | Role | Lifetime | Present iff | Polynomial | Size (bits) | Committed by | The verifier has it from |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | Program | Preprocessed | program mode 1 (J9.3) | Prog (J9.3) | 2^n_P | key generation, once per program and slot-local commitment parameters (J10.3's I_S: backend, row, profile; WHIR's default and per-role sets commit it at different profiles, and a C_P of the uniform rate-1/16 set serves the per-role set) | the program key (J4) |
| 2 | 1 | TrustedAdvice | Trusted | the statement carries C_T (J7.3: optional, as Jolt; only if s_T > 0) | the trusted-advice bits T (J7.3) | 2^n_T, n_T = ⌈log2(8·s_T)⌉ | the advice provider, before proving, under the same backend, at the row and profile the parameter set opens it at (J10.3) | the statement (its digest; J4, J7) |
| 3 | 0 (`TRACE`) | Trace | Proof | always | G (J10.2), packed as P (README 4.3) | 2^n_G | the prover, first message of the main NARG | the main NARG |

- **Untrusted advice** is not a slot: it is the component U of G at the declared length (A's J7; J10.2).
- **Precompile witnesses** (later, J12.5): G components in the spare region, budgeted in J10.2; a slot of their own
  only if a later spec version decides it, when G's budget overflows (J12.5 H3).
- **Sizes.** Each slot has a **logical** size 2^n_S bits (n_G, n_P, n_T), over which its Mosaic runs (J10.4), and a
  **committed** size, 2^(n_S − 7) carriers raised to the backend's smallest certified row (J10.5), which only the
  commitment and the PCS claim use; the layout records the committed count (`SlotSpec.log_carriers`). `SlotSpec.live_carriers` is `None`: no backend
  admits a length-aware commitment.
- **One backend per parameter set**: every slot uses the parameter set's backend and setup; a
  precommitment made under one backend does not verify under another (J10.3).

## J10.2 G's components and per-program budget (Pc 16 + w_hi, 16 + 8 at w_pc 21..24; U, M tables)

**Components of G (Jolt).** Per cycle, the RV64IMAC protocol's nine components with the PC split of J9.1: D.rest0 (64), Inc_reg
(64), Inc_ram (64), D.pc (16), D.rest1 (16), **D.pc_hi (w_hi)**, D.cause (4), D.rest2 (2), D.halt (1), D.rest3 (1):
232 + w_hi bits per cycle (J9.1: 233 at w_pc = 17, 234 at 18, 236 at 19..20, 240 at 21..24, 248 at 25..30). Then
the M components of the RV64IMAC protocol's single table (M4), in this frontend's layout: MQ and MT (96 bits per
row) on all 2^ℓ rows and MR, MC1..MC4 (320 bits per row) on the first 2^ℓ_g rows only (**the general-row prefix**,
below; ℓ_g = ℓ is that protocol's 416-bit row on every row), and design C's P.T (32 bits per pair-table slot, 2^ℓ′
slots, M16) as in the RV64IMAC protocol; **U** (untrusted advice: 2^(d+3) bits at the declared length 2^d bytes, J7.2;
absent when d_U = none). J6.5 places untrusted advice in U. A's and C's sections add no other committed
bit (J3.4: the wider register addresses, acc_ld, acc_st, the new modes and the helper rows are ROM fields or
virtual-defined columns).

**The general-row prefix (this frontend's override of M4's and M12's layout).** The honest single table is ordered
[general rows | simple rows | padding], each part in cycle order, the padding repeating T − 1 as in M4. MUL, MULHU and
MULW are **simple**: their honest row has R = C1 = … = C4 = 0, and this frontend's honest prover sets z_R (C1's bit 63)
to 0 on them (M6 leaves z_R a one-sided hint on MUL and MULHU rows: z_R·R = 0 holds), so a simple row is valid at any
position. With z_R = 0 and the chains 0, a simple row inside the prefix leaves R_f free exactly where lo_f = 0: `m.c3`
reads it as lo_f·R_f, its other readers are guarded off on these operations, and the product words a, b, lo, hi (hence
w) do not read R. These are M14 item 2's free R bits on multiplication rows, the cells the RV64IMAC protocol leaves to
any prover that sets z_R = 0. MULH, MULHSU and the eight divisions are **general**: a valid row can need R or a chain.
The parameter set fixes ℓ_g with L_G_MIN = 6 ≤ ℓ_g ≤ ℓ (one 64-row word of the planes; ℓ_g = 0 without an M table) and
binds it (J4.1 item 3); the honest prover takes ℓ_g = max(6, ⌈log2(#general rows)⌉) (pairs take only MUL and MULHU, so
every general M cycle is a single) and refuses its own witness when a row from 2^ℓ_g on has R or a chain nonzero. G
holds MR, MC1..MC4 on 2^ℓ_g rows; every constraint (R2_M, R128_M, the definitions, the product relation, the Router) is
evaluated on the full table whose rows from 2^ℓ_g on have R = C1 = … = C4 = 0 (the zero extension of the committed
components), which J10.4's claim conversion makes exact. A full M witness of the RV64IMAC protocol's relation with
those columns zero beyond the prefix is therefore what an accepted proof yields (the restriction removes satisfying
assignments, never adds one), and Q, T and the padding τ = T − 1 are unchanged. The general rows first make τ
non-monotone; the Router's row views sort any table (no change there).

**Placement (M12's rule).** Sizes descending; ties CPU (in the order above), M (M12's order), P.T, U. Each component sits at the next base that is a multiple of its size; G is zero elsewhere. Every
component size is a power of two, and a descending list of powers of two packs without gaps, so the used length is
the sum of the sizes. **n_G = ⌈log2(used length)⌉**, N = 2^(n_G − 7) carriers, and Mosaic's
rounds are n_G (7 low + n_G − 7 high, README 7.2).

**The budget.** n_G = n + 8 (the size of a full 256-bit-per-cycle G) iff
  (232 + w_hi)·2^n + (96·2^ℓ + 320·2^ℓ_g)·[ℓ > 0] + 32·2^ℓ′·[ℓ′ > 0] + 2^(d+3)·[U] ≤ 2^(n+8).
With the 16 + 8 split (w_hi = 8) the spare is 16·2^n bits. Sufficient, for every admitted ℓ_g (96·2^ℓ + 320·2^ℓ_g ≤
416·2^ℓ): ℓ ≤ n − 5 (M ≤ 13·2^n), no pair table, and a declared advice length of at most 2^(n−2) bytes (U ≤ 2·2^n
bits): 13 + 2 ≤ 16. With a full prefix (ℓ_g = ℓ) ℓ = n − 4 overflows under any Pc layout (M = 26·2^n); with a short
prefix the M cost is 96·2^ℓ + 320·2^ℓ_g (at ℓ = n − 4 and ℓ_g = 6, 6·2^n + 20,480 bits, which fits). Overflow is
**admitted**: n_G is ⌈log2(used length)⌉ whatever it is (n + 9 when the
overflow is below 2^(n+8), more for a large U: at n = 17 a declared 32 MiB of untrusted advice alone is 2^28 bits, so
n_G = 29), provided the backend has the row; it costs prover time (the PCS share and Mosaic's packing), never
soundness. Every
quantity in the condition is a parameter of the parameter set (n, w_pc, ℓ, ℓ′, ℓ_g) or of the statement (d), all bound
before the trace commitment (J13.1), so prover and verifier compute the same layout.

**Why 16 + 8.** w_pc ≤ 24 (a code window of up to 16 MiB) needs w_hi = 8, so 16 + 8 committed PC bits and 240 bits
per cycle, which leaves 16·2^n spare bits: room for an M table of ℓ = n − 5 (13·2^n bits) plus a declared advice
region of up to 2·2^n bits at n_G = n + 8. A 32-wide Pc block (248 bits per cycle) would leave only 8·2^n bits, so
with a full prefix (ℓ_g = ℓ) every program whose M table needs ℓ = n − 5 would overflow to n_G = n + 9; with a short
prefix it need not (at n = 17, ℓ = 12 and ℓ_g = 6 with a 32-wide Pc block, no pair table and no U, n_G = 25 = n + 8).
Precompiles (J12.5) add witness bits and
remove the inline M operations; they are budgeted when their components are specified.

**At the limit.** A proof whose layout needs a row the backend has not certified (N above c_max, J10.5) is refused
with a typed error before the transcript (J14.4).

## J10.3 Backend byte and PCS identity per slot

**The backend byte** (one byte of the parameter-set identity, right after the A mode; J4):

| Byte | Backend | Code | Security section |
|---|---|---|---|
| 0 | Akita binary source (LaBinius), `wide-c-v1` rows | Akita (`experimental`); Magnetar's `pcs/akita.rs` | the security report's PCS sections (`pcs-a.tex` … `pcs-suffix.tex` and `sis.tex` in `docs/security/sections/`): every PCS site ≤ 2^-128 per query, every SIS instance ≥ 169 modeled quantum bits |
| 1 | binary WHIR | `pcs/hash/whir/` (`docs/notes/binary-whir-backend.md`) | the binary-field adaptation of WHIR's soundness (`docs/notes/binary-whir-adaptation.md`) and its site table (J10.5); its Merkle hash (Keccak-256) modeled as a random oracle, the BCS16 compilation (256-bit digests, about (Q² + Q)/2^256, classical 128-bit claim; README 1); extraction, with the producers' queries for precommitments and its lifetime hash term: `binary-whir-backend.md` §3.2 |
| 2 | flock (binary Ligerito) | `pcs/flock/` (`docs/flock-backend.md`) | flock's soundness for its three profiles (P-UD; slim and fast with their precommitment binding; the soundness argument for this backend is not part of this release) and its site table (J10.5); its Merkle hash (SHA-256) modeled as a random oracle, the BCS16 compilation (README 1) |

Every other byte value is refused by prover and verifier with a typed error before the transcript (J14.4). The
backend's **profile** (WHIR's rate 1/4 or 1/16; flock's slim, fast or P-UD; the Merkle hash and leaf format) is not
part of the byte. It is in the PCS identity's digests (below), field by field:
- WHIR's row digest of each slot (`Geometry::identity().geometry`, in the layout geometry): the log carriers, the
  profile tag (rate, folds, PoW budget, derivation target), the pinned query phases and the derived schedule, so
  WHIR's uniform sets differ in the geometry, not in the protocol digest;
- WHIR's protocol digest (`protocol_identity()`): the backend id, the vendored library's revision and local diff, the
  transport (its row and sibling encodings), the field representations and θ table, the parameter derivation rule,
  the Merkle hash and tree shape (Keccak-256, cap height 0), the commitment and precommitment OOD rules, one opening
  per slot, and the site pricing; protocol_R (below) adds the per-role rule;
- flock's protocol digest: its fork, transcript and analysis, the profile name and the Merkle hash (SHA-256).

The byte is a field of the Jolt-compatible parameter-set identity (spec version `magnetar/jolt/shared-row-skip4/v1`) only (J4.1 item 5;
J13.1): the RV64IMAC protocol's identity has no backend field and stays byte-identical. `BackendId` (`pcs/mod.rs`) has
exactly this table's three values, `Akita = 0, BinaryWhir = 1, Ligerito = 2` (flock), and no other.

**WHIR's parameter sets.** The uniform rate-1/4 set `BinaryWhir<Quarter>` commits and opens every slot at the
rate-1/4 profile `r2-k6-d4-f4-pow16-b129`; the uniform rate-1/16 set `BinaryWhir<Sixteenth>` (profile
`r4-k6-d4-f4-pow16-b129`) is optional. Both bind today's `protocol_identity()`. The default WHIR set, the
alias `pcs::hash::DefaultHash`, is `BinaryWhir<Quarter>`; the per-role set `BinaryWhir<PerRole>` (below) is reached by
name.

**WHIR's per-role parameter set (R), opt-in.** `pcs::hash::PerRoleHash` (`BinaryWhir<PerRole>`) commits and opens the precommitted slots, Program (lifetime
Preprocessed) and TrustedAdvice (lifetime Trusted), under the certified rate-1/16 profile, and every per-proof slot
(today the trace alone, J10.1) under the rate-1/4 profile. Nothing changes for the default.
- **Selection.** Backend byte 1 runs `BinaryWhir<Quarter>` (`DefaultHash`, `BackendId::BinaryWhir`, the
  corpus driver); `PerRoleHash` names R. No byte names the set: the PCS identity tells the sets apart where they
  differ.
- **Where the sets differ.** A layout with a precommitted slot binds protocol_R and its precommitted rows at rate
  1/16 under R, so its statement and proofs verify only under R, and the default's only under the default. A
  trace-only layout has the same identity, statement digest and proof under the default and under R (below), so
  such a proof verifies under both.
- **Validation first.** The rate of a slot is chosen only after the layout is validated against J10.1: every slot is
  one of J10.1's (id, role, lifetime) triples, (2, Program, Preprocessed), (1, TrustedAdvice, Trusted) or (0, Trace,
  Proof), in that order, ids unique, and a layout of several slots contains the trace. A one-slot key-generation
  layout ([P] or [T]) is valid and takes its role's profile; a per-proof slot is never at rate 1/16. So under R a
  precommitment is used only at its J10.1 slot id; its bytes stay slot-local (I_S names no slot id).
- **Not batched.** Each slot is still opened alone, in layout order, by the per-slot protocol on its own certified
  row (J10.4); no challenge, out-of-domain point or query is shared between slots.
- **Protocol digest.** A layout with a precommitted slot binds
  protocol_R = digest_framed(`magnetar/pcs/binary-whir/protocol-r`, [`protocol_identity()`, RULE]), RULE the ASCII
  bytes of `params.rs` `PER_ROLE_RULE` (307 bytes, no trailing newline):
  ```text
  per-role profiles after J10.1 validation: Program (Preprocessed) and TrustedAdvice (Trusted) slots at r4-k6-d4-f4-pow16-b129 (rate 1/16), every per-proof slot at r2-k6-d4-f4-pow16-b129 (rate 1/4); each slot opened alone in layout order; a layout with no precommitted slot runs under the base protocol digest
  ```
  Known answer, over today's `protocol_identity()` (`dbe34005…`):
  `af259b23a7c837f9ee43b1b9eca840294bb57c6e6b729b006cdbc476de82417d` (pinned by `per_role_rates_follow_the_role`,
  recomputed by `ledger_jolt.py`). A layout with no precommitted slot (the trace alone: a full-program layout without trusted advice) binds today's `protocol_identity()`, so its statement digest and its proofs
  are the default set's, byte for byte.
- **Precommitments.** A precommitment names its rate in its header (the rate byte R of `[0x58, role, L, R]`) and its
  profile in its precommitment domain I_S, so a C_P or C_T made under the default rate-1/4 set does not decode under
  R, and one made under R does not decode under the default: a deployment that opts into R makes its program keys
  and trusted-advice commitments under R. One made under the uniform rate-1/16 set is already R's (same header and
  I_S) and decodes unchanged. Before the transcript exists, the Jolt prover
  (`prover::e2e::prove_on`) checks each precommitment against the key (`Pcs::check_precommitment`; WHIR decodes
  it again under the key and checks that the prover data's OOD answer and Merkle tree are the commitment's); the seam
  checks again, before its first precommitment absorb, for other callers. A prover holding a C_P or C_T that the
  set does not open at its role's row and rate (one made under the default, under R) gets a typed refusal, not a
  failure inside the opening; one made under the uniform rate-1/16 set passes, being R's. This is a prover-side check of the prover's own data; the
  verifier decodes each precommitment from the bytes it absorbs.
- **Tag.** protocol_R's tag stays in the `magnetar/…` family, as every hash-backend tag does, until the planned
  project-wide tag rename, which renames every tag at once.

**The PCS identity of a parameter set** (J4.1 item 7, "the PCS identity of every slot of the layout, in slot
order", is encoded as follows, one backend per parameter set): the triple of `PcsIdentity` (protocol, geometry, setup) with every slot in the geometry
digest:
- **protocol**: the backend's protocol digest (Akita: its `protocol_identity`; WHIR: its `protocol_identity()`, or
  protocol_R for a layout with a precommitted slot under the per-role parameter set, above);
- **geometry**: digest_framed(`magnetar/jolt/pcs-layout`, parts), **one framed part per field**,
  2 + 5k parts for k slots:
  - the backend byte (1 byte: 0 Akita, 1 WHIR, 2 flock);
  - the slot count k (u64 LE);
  - then per slot, in layout order, five parts: the slot id (1 byte, J10.1: 2 program, 1 trusted advice, 0 trace);
    the role (1 byte: 0 Trace, 1 UntrustedAdvice, 2 TrustedAdvice, 3 Program, 0x80 | i Precompile(i)); the lifetime
    (1 byte: 0 Preprocessed, 1 Trusted, 2 Proof); log_carriers after J10.5's raise (u64 LE); and the backend's
    32-byte geometry digest of that slot's certified row (`Pcs::row_digest`; Akita: `geometry_identity(log, pin)`;
    WHIR: the row's `Geometry::identity().geometry`, over log_carriers, the profile tag, its pinned query phases and
    the derived schedule).
  The role and lifetime codes are `pcs/mod.rs`'s `role_code` and `lifetime_code` (WHIR's and flock's code mirror them). **Known-answer
  values** (`specs/binary-jolt/kat/pcs_layout_kat.py`, independent of the Rust code; placeholder row digests, as
  J4.3's KAT): one slot (Akita; trace: id 0, Trace, Proof, 2^25 carriers, row digest 0x33 × 32) →
  `6368b166fbc6ec60a914d0d952192bbcd564569604b646c73ee682b13dd61f57`; three slots (WHIR; program: id 2, Program,
  Preprocessed, 2^22, 0x44 × 32; trusted advice: id 1, TrustedAdvice, Trusted, 2^15, 0x55 × 32; the same trace) →
  `67386ba4f0f0c05b3960c56f9680713188120b77ac8c7c40cc44617d6f534c2d`. The implementation (`layout_geometry`) must reproduce both;
  with WHIR's real rows at rate 1/4 (program `50a465989aa22d16a07767182717c256c7af28483b140612bccb4f28eac096a3`,
  trusted advice `de2f99782ec78f2b63c70ea5c12d4150fd694c3184c85dd71ea9626282c8ec7f`, trace
  `1f984afe6f9243c553f70d5f370983333e39ecfe1711239bf2fa40cbcc61e19f`), the same three slots give
  `31c37c538b14c4fdaecb53ad467bd869962081b112ff44fba679de4d5db74399`, which the rate-1/4 parameter set's identity reproduces
  (`identity_is_j10_3s_layout_geometry`, `pcs/hash/whir/tests.rs`);
- **setup**: the backend's setup digest (Akita: the registered seed's digest).
An Akita layout of one slot (with neither C_P nor C_T) keeps its row's `geometry_identity(log, pin)` as
the geometry: the bytes the RV64IMAC protocol's PCS identity has, since one `Akita::identity` serves both. Two or more
slots use the formula. The parameter-set identity still separates the protocols (spec version, backend byte), and the
one-slot digest binds the same row, so nothing loses binding. WHIR uses the formula on every layout, one slot
included. flock's identity does not use the formula yet: it hashes its own layout encoding, which binds the same
fields; a later change aligns it.

**Binding.** The parameter-set identity (with the byte and the PCS identity) is part of the statement digest (J4.3),
absorbed in the instance before any message (J13.1 item 1). Proofs under two backends, two layouts or two rows share no transcript state after it, and the
verifier takes the backend from its own parameter set, never from the proof. The program key (J4) contains
C_P's encoding under its backend; the trusted-advice digest in the statement is the digest of C_T's encoding under
its backend (A's J7). A precommitment presented under another backend fails `Pcs::decode` against the slot (which refuses any
non-canonical encoding or another shape) or the digest comparison, before the transcript starts.

**Slot binding (every backend; requirement).** A backend may need more than the absorbed commitment to bind a
committed word to one polynomial (in the list-decoding regime, an out-of-domain evaluation: for WHIR's precommitted slots
and for flock's per-proof commitments). Magnetar requires: **every backend binds every
slot before any challenge that depends on it**, in one of two forms, stated in the backend's section and priced as
sites of its table (`Pcs::sites`) whenever the backend needs either:
1. **data carried in the commitment's canonical encoding**, which the seam absorbs (a precommitment as two public byte
   strings, `magnetar-pcs/precommitment` ‖ slot id, then its encoding, each framed as J13.1 frames a byte string, in
   layout order, before any per-proof commitment and before the PIOP (J13.1 item 2); a per-proof
   commitment as its NARG message); or
2. **an exchange right after the commitment's absorption**: challenges squeezed from the transcript and the prover's
   answers, absorbed, with nothing else absorbed or squeezed in between, and ending before the next slot's commitment
   and before the protocol's first challenge (τ, J13.2).
Every slot is therefore bound before τ, in layout order (J10.1).

**Slot-local identity.** What a backend derives from
a precommitment at commit time (form 1) depends only on the committed object, never on where or in which layout it is
used. So one program commitment C_P, or one C_T, serves every proof of its program: every n, with or without trusted
advice, and at any slot id the parameter set admits for its role (WHIR's per-role set admits J10.1's ids only).
That input is the backend's **precommitment domain** I_S, together with the commitment's
own data (root, cap). I_S binds exactly:
- the backend id;
- the profile with its parameters (WHIR: rate, folds, PoW budget, derivation target, pinned phases);
- the slot's **role** (program or trusted advice);
- its size (carrier count, i.e. the certified row c_S, J10.5) and the row descriptor.

It binds nothing else: not the slot id, the layout, the trace's size or any other slot. Each backend fixes its own
bytes: WHIR's `SlotGeometry::precommitment_domain`, whose precommitment encoding names its role, not its slot id
([0x58, role, L, R] ‖ root ‖ ã); flock's `precommitment_points_of`. The binding to a specific slot stays in the per-proof instance: the seam absorbs
`magnetar-pcs/precommitment` ‖ slot id, then the encoding (form 1 above, J13.1 item 2), in layout order (J10.1), under the parameter-set
identity that names the layout (J4.1, J13.1). A precommitment made for another profile,
row or role is not reusable (I_S differs), as J10.3's binding requires. Portability is by role and certified row:
the same bytes serve every parameter set of the backend that opens that role at that row and profile (WHIR: a C_P or
C_T made under the uniform rate-1/16 set is the same commitment under the per-role set, and the reverse).

Per backend:
- **Akita:** nothing beyond the encoding: the SIS commitment binds the committed words under the SIS assumption; the
  slot's size and row are not bound by the commitment itself but come from the verifier's manifest and parameter set
  (`pcs-grouped.tex`, R4′; `pcs/akita.rs` enforces the manifest).
- **WHIR**, precommitted slots, form 1 (`binary-whir-adaptation.md` §10.5): `commit` derives the
  out-of-domain point z from a jolt-transcript instance of its own over (I_S, the full Merkle root), and appends
  ã = t̃(z) to the commitment's encoding (header ‖ root ‖ ã). The seam absorbs that encoding as the precommitment's
  public message, so (z, ã) is fixed by the precommitment before any per-proof commitment and before the PIOP; the
  opening proves (z, ã) as its ring-switch claim 2, and WHIR's site table exports one **"precommitment OOD" site per precommitted slot** (its error is WHIR's
  OOD term for that slot's row, priced per query to the dedicated instance, as every site; J13.3). Per-proof slots
  (the trace): WHIR's commit-time OOD sample and answers in form 2 (`Pcs::send_commitment`; `binary-whir-adaptation.md` §10.2).
- **flock**: per-proof slots, form 2. Precommitted slots, form 1: profiles **slim and fast** derive **two K points from one random-oracle output over (I_S, the whole
  Merkle cap)** and carry the **32 bytes of answers** in the commitment's encoding; flock's site table exports one
  **"precommitment OOD" site per precommitted slot**, priced as a union over the random-oracle queries, **at most 2^-235.8 per query**.
  Profile **P-UD** (unique decoding, list size ≤ 1) binds precommitments as they are, with no extra data or site.
- So the rule has one instance per backend, and every instance for a precommitted slot is form 1: no seam change is
  needed (form 2 for per-proof slots is `Pcs::send_commitment`). A future backend that needed form 2 for a
  precommitted slot would add it in its own section, with a seam call right after the precommitment's absorption.

## J10.4 Per-slot Mosaic and opening claims

**Claim lists.** Every claim on a component of a slot is appended to that slot's list when it is produced (README 5.0's
rule for the Mosaic list, per slot):
- **trace**: the RV64IMAC protocol's Mosaic list (README 7.2 as amended by RV64IMAC C6) with J9's changes (D.pc_hi's Spartan Z_b, Next
  and boundary claims; the Shout tree's leaves on pc bits 1..w_f) and the claims of A's and C's stages (J13.3 lists
  the merged list);
- **program** (committed mode): RAM Twist's image claims Prog.img(ν_q ‖ r_k[0:M]) = u_q (J9.5; two value points), then
  Shout's Prog.X_i(η_i ‖ r_k) = V_i (J9.4; m claims, claim order);
- **trusted advice**: J7.3's two claims T̃(ρ1_o ‖ r_k[0..α_T)) and T̃(ρ2_o ‖ r_k[0..α_T)) (RAM Twist step 1).

**The general-row prefix's claims (trace slot, J10.2).** Before G's Mosaic lifts a claim to G (README 7.1's suffix),
every claim (point, v) on MR, MC1..MC4 is converted, by prover and verifier alike. Its point must have exactly 6 + ℓ
coordinates, (c ‖ r_lo ‖ r_hi) with c the 6 column coordinates, r_lo the low ℓ_g and r_hi the high ℓ − ℓ_g row
coordinates; any other length is rejected (an already-short point would otherwise pass Mosaic's own length check
unconverted). The claim becomes (c ‖ r_lo) with value v · eq(r_hi, 0)^(-1), eq(r_hi, 0) = Π_i (1 + r_hi,i)
(characteristic 2); the verifier rejects when eq(r_hi, 0) = 0 (some r_hi,i = 1). The conversion is exact: G packs a
component row-major (bit f of row u at f + 64u), and a component zero on its rows from 2^ℓ_g on has
X(c, r_lo, r_hi) = eq(r_hi, 0)·X′(c, r_lo) with X′ the committed short component. Nothing is sent or sampled, no
site changes, and with ℓ_g = ℓ it is the identity. The rejection at eq = 0 is a completeness error only, at most
3(ℓ − ℓ_g)·2^-128 over the row challenges (the five components' claims share at most three row points: M-Spartan's,
DL-M1's and DL-M2's).

**Reduction (one bit claim per slot).** For a slot S with polynomial S(x), x ∈ {0,1}^{n_S}
(7 bit variables, then the carrier variables, little-endian; the same order as G's, README 4.3), and claims
p̃_c(x_c) = v_c on components p_c at base_c (suffix s_c, README 7.1):
- **pass-through:** if the list is one claim on the whole of S (no suffix), it is S's PCS claim; nothing is sent or
  sampled;
- **otherwise** (a **per-slot Mosaic**, README 7.2 on S): the verifier samples α ∈ K^m, one element per claim (one
  site, loss 1, 0 grinding bits). One sumcheck over the n_S variables of S, low first, degree 2, proves
  Σ_c α_c·v_c = Σ_x (Σ_c α_c·eq(x_c ‖ s_c, x))·S(x) (n_S rounds; loss 2 and 1 grinding bit each, as G's Mosaic). It ends
  at r_S; the prover sends v_S = S̃(r_S), which is absorbed; the verifier checks the final identity with v_S and
  computes the eq weights in O(m·n_S). (r_S, v_S) is S's PCS claim.

**Order.** G's Mosaic (README 7.2; stage 15 of README 5.9) first, then the per-slot Mosaics of the other slots in
layout order (program, then trusted advice), then the opening (J13.2). Each slot's α is drawn after the previous
slot's value v_G or v_S was absorbed, so it is alone in its squeeze run (J13.3).

**Zero padding.** Every slot's Mosaic, G's included, runs over the slot's **logical** n_S
variables, so **no frontend site depends on the backend**. If J10.5 raises S to n′ > n_S variables for the PCS, the
commitment is to S′ (S below index 2^{n_S}, zero above) and the PCS claim is S̃′(r_S ‖ 0^{n′ − n_S}) = v_S with the
same value (S̃′(r_S ‖ 0…0) = S̃(r_S) exactly); the zero high coordinates are fixed by the rule, not sampled. This
holds for the trace slot too: G's Mosaic runs over n_G and, when n_G − 7 < c_min(B), the trace commitment is to G
padded to c_min(B) + 7 variables. A precommitment is to S′ at its backend's raised size. **A slot below one carrier**
(n_S < 7: the smallest trusted advice, s_T = 8 bytes, has n_T = 6): its Mosaic runs over its n_S variables and the PCS
claim fixes the remaining bit coordinates n_S..6 to 0 as well, (r_S ‖ 0^{7 − n_S} ‖ 0^{c_S}).
**Trusted advice above its logical size** (with A's J7.3): no claim reads S′'s bits at or above 2^{n_T}
(the PCS claim's high coordinates are 0), so the trusted advice a proof uses is the logical slice of the committed
polynomial; the provider commits zeros there (canonical padding), and a nonzero padding changes nothing proved.

**The opening.** One `B::open` call (`Pcs::open`) with one `BitClaim` per slot, in layout order, on the live transcript,
ending at exact EOF. Under Akita (interim): one Akita binary-source opening per
slot, in layout order, each on its slot's certified row, each absorbing its own instance descriptor before its first
challenge (as the single-slot opening does); an Akita multigroup opening replaces them by one grouped opening when its
rows are certified (a later amendment). **Under WHIR and flock: also one opening per slot**, in layout order, each on
its slot's certified row (under WHIR's per-role parameter set, J10.3, the precommitted slots' rows at rate 1/16 and
the trace's at rate 1/4) with the backend's own site table for that row. Neither absorbs a separate instance descriptor:
everything one would carry is in the transcript before the opening's first draw. The row (profile, rate, schedule,
transport) is in the PCS identity the statement binds (J10.3's layout geometry, the protocol digest); the slot's
commitment (header with role and size, root) is absorbed at commit time (a per-proof slot, with its OOD point drawn
after it and its answer absorbed) or by the seam with its slot id (a precommitted slot, its OOD answer in the
encoding); the claim's point is challenges and its value an absorbed message (Mosaic's v_G, a per-slot Mosaic's v_S);
the slot an opening is for is its position in the bound layout, which both sides check. A WHIR opening starts with
its ring-switch message; a flock opening absorbs its two fixed protocol labels (`flock-pcs-open-batch-v0`,
`flock-ring-switch-v0`) before its ring-switch message and first draw, and the slot's cap again before L0's point.
**A batched multi-slot opening is `NotAdmitted`** for every backend until its
section gives the batched knowledge-soundness theorem and a per-layout site table that the ledger checks.

**Soundness.** Each per-slot Mosaic is README 7.2's batching on another polynomial, and its argument is the same: if
some claim is false then Σ_c α_c(v_c − p̃_c(x_c)) ≠ 0 except with probability 1/|K| over α (a nonzero affine function of
α); the sumcheck's rounds have degree 2 (loss 2 each); the final claim is the slot's PCS claim, which the opening
proves under the backend's binding and extractability (its security section, J10.3). With Premise K (J9.3) for the program slot and A's
J7 premise for the trusted-advice commitment, every program and advice value the frontend used is the committed one.
Jolt's counterparts are `BytecodeClaimReduction`, `ProgramImageClaimReduction` and `AdviceClaimReduction` (J17).

**Prover cost and GPU.** A per-slot Mosaic costs O(2^{n_S}) per proof (S is bit-valued: the first rounds are
additions), the kernel of G's Mosaic: the program slot at n_P = 29 costs about G's Mosaic at n = 21. GPU: the same kernel as
G's Mosaic.

## J10.5 Certified rows (Akita SIS ≥ 169q; hash backends' parameters)

**Rule.** A slot of 2^{n_S} bits (its logical size) opens on c_S = max(n_S − 7, c_min(B)) log carriers, where
c_min(B) is the backend's smallest certified row (zero padding, J10.4); **a parameter set is admitted under B iff every
slot's c_S is a row of B's imported, checked table** (below; c_S ≤ c_max(B)), and is otherwise `NotAdmitted` before
the transcript (no admitted layout relies on an unchecked row). The same rule applies to the trace slot,
N = 2^(max(n_G − 7, c_min(B))) carriers: under Akita n ≥ 17 (`N_MIN`) keeps n_G − 7 ≥ 18 = c_min; under WHIR and
flock (c_min 15) the trace is never raised for n ≥ 17. The raise changes the commitment and the PCS claim only, never
the slot's Mosaic (J10.4). The program key binds the logical n_P; the PCS geometry (J10.3) records c_P.

| Backend (profiles) | Certified rows (log carriers) | Evidence imported and re-checked by `ledger_jolt.py` | c_min, c_max |
|---|---|---|---|
| Akita (0) | 18 … 32 | `docs/security/artifacts/certified-rows.json` (rows 18-32, each with its Akita catalog and evidence): every PCS site ≤ 2^-128 per query with grinding, every SIS instance ≥ 169.07 modeled quantum bits | 18, 32 |
| WHIR (1): rate 1/4 (`r2-k6-d4-f4-pow16-b129`), rate 1/16 (`r4-…`) | **15 … 32** | WHIR's site export per row (in `docs/security/artifacts/backends/whir/`; `CERTIFIED_LOGS = 15..=32`); a precommitted slot's table is the row's with its first site the precommitment OOD (same loss; `sites.rs` `slot_sites`) | 15, 32 |
| flock (2): slim, fast, P-UD | **15 … 31** | flock's site export per row, per-proof and precommitted, with its squeeze runs (in `docs/security/artifacts/backends/flock/`, from `e2e_bench --pcs-sites`; its `flock-sites-check.log`: 102 rows equal to the configuration and pinned, every squeeze run ≥ 129 bits); slim and fast carry the precommitment binding site (≤ 2^-235.8 per RO query), P-UD's precommitted rows equal its per-proof rows | 15, 31 |

`ledger_jolt.py` recomputes every imported site's per-query rate from its loss or error, its challenge set and its
grinding, requires it ≤ 2^-128 and equal to the export's, and requires each row's single-copy error to equal the
export's (`backends` in `ledger-jolt.json`; `gen-jolt-backends.tex`).

**Per squeeze run.** The target is per squeeze run, so the ledger also checks every run of
every imported row (`row_runs`) and requires each ≤ 2^-129 per query (derive@129; certify@128):
- **flock, exact.** flock's export gives the run membership: per site, `runs`, the run of each of its rounds; per row,
  `run_grind_bits`, each run's PoW. Each run's rate is the sum of the errors of its site rounds over 2^(its PoW).
  Two kinds of
  run hold two sites, each with nothing the prover chooses between them: the transport's batching coefficients
  with L0's point z_0, which joins them, and each consistency glue into a level with that level's first fold round. z_0 has its own row with loss 0, since it has no bad event once the commitment is bound
  (J10.3's slot binding). The transport PoW is 8 bits for slim and fast, so that run is ≥ 129 bits even if
  z_0 were charged as much as the batching. A fold round is at most 2^-40 of its glue's error (2^-90 under P-UD), so
  a P-UD glue run, whose glue alone is 2^-129 with its bit, is at most 2^-129(1 + 2^-90), less than 10^-26 bits
  below 129 (`flock::tests::every_squeeze_run_is_derived_at_129`). The checked-in exports list each glue and its
  fold round as two runs; a fresh export joins them, and the run check passes on both with the same weakest run
  per profile to six decimals (`docs/security/artifacts/backends/README.md`). The level-0 out-of-domain glue is a
  run of its own: L0's OOD answer is absorbed, then its own PoW. Weakest runs: slim 129.12 bits, fast 129.10, P-UD
  129.00 (the consistency α, alone in its run; each glue run is within 10^-26 bits of it, above). The transport run is 130.36 bits for slim and 130.86 for fast.
- **WHIR, by a grind-headed joint bound.** WHIR's export gives no membership, so the ledger uses a bound that needs
  only the export. A proof of work absorbs its nonce, so every round of a grinding site starts its own run, and two
  grinding sites never share one (spongefish's PoW). A non-grinding site may share any run, so a grinding round's run
  is at most (its own error + E_0)/2^grind, where E_0 sums the errors of every non-grinding site of the row with
  multiplicity; a run of non-grinding sites alone is at most E_0. This holds for every placement of the non-grinding
  sites. Weakest runs: 129.08 bits at rate 1/16 (2^32's query phase) and 129.16 at rate 1/4; E_0 adds at most
  3.4·10^-7 bits to any run. A WHIR export with run membership would be checked exactly by the same code.

**WHIR's per-role parameter set (R, J10.3) adds no row.** A precommitted slot opens on the rate-1/16 export's
precommitted row and the trace on the rate-1/4 export's row, both certified at 2^15 … 2^32, so c_min and c_max are
unchanged. The ledger's `whir-R` entry (`ledger_jolt.py` `WHIR_R`, `whir_r`) takes those two tables (each export's
sha256 in `backend_sources`), recomputes protocol_R from WHIR's pinned `protocol_identity()` and the rule, and sums each
layout's openings, without the frontend (`ledger-jolt.json` `whir_R`; `gen-jolt-whir-r.tex`):
- [P 2^15, T 2^15, G 2^28]: 94 sites, union with grinding 2^-126.22, interactive sum 2^-110.66, weakest run 2^-129.18;
- [P 2^15, G 2^28] or [T 2^15, G 2^28]: 71 sites, union with grinding 2^-126.55;
- [G 2^28], the rate-1/4 row alone under WHIR's protocol digest: 48 sites, union with grinding 2^-126.97.

Every site is at most 2^-128 per query and every run at most 2^-129; the weakest run is the trace row's. Each opening
starts with a prover message, so no squeeze run spans two slots and a layout's runs are its rows' runs.

**Akita: no new row and no new SIS instance.** Every slot of an admitted Jolt parameter set opens on a row of
2^18 … 2^32 carriers that the certified-row table above already certifies: the program slot has 2^(n_P − 7)
carriers for its logical n_P (2^22 at n_P = 29; larger than 2^(w_f+1) when the image block dominates, J9.3), raised to 2^18 when
smaller; the trusted-advice slot has 2^(n_T − 7) carriers raised to 2^18 (e.g. n_T = 22: 2^15 → 2^18; n_T = 26: 2^19); the
trace's rows are the RV64IMAC protocol's. So Section `sec:sis` of the TeX applies verbatim to every slot, and each opening's sites are the
row's (J13.4 sums them per slot). Padding costs one opening at the 2^18 floor (88 KB as a separate interim
opening); certifying rows 2^15 … 2^17 (in Akita: catalog rows, SIS cells and the FS site model) would remove it and is
optional; Akita's grouped (multigroup) rows supersede both.

**Hash backends.** Both cover 2^15 carriers, so under WHIR and flock no slot of 2^15 carriers or more is padded,
and every admitted layout's slots have imported, checked rows: WHIR up to 2^32 carriers, flock up to 2^31 (a trace or
slot above 2^31 carriers is `NotAdmitted` under flock).

**Proof size.** Akita interim: +88 KB per precommitted slot (two slots: +176 KB); a multigroup opening about +3 KB
instead. Hash backends: one opening per slot, the program and advice openings at their own, smaller rows; a batched
opening (not admitted yet) would approach the one-slot proof size.

## J10.6 Tests (implementation obligations)

- Layouts: the slot list, ids, order and log_carriers for every guest layout (every combination of program mode,
  cap_T and the statement's C_T presence flag: with s_T > 0, a statement without C_T has no trusted-advice slot and
  one with C_T has it, and the two geometry digests differ); the geometry digest changes with each
  field; a proof verified under a parameter set with another layout,
  another backend byte or another row is rejected; byte values 3 … 255 refused before the transcript.
- G: `layout` (Rust) equals `ledger_jolt.layout` for every (n, ℓ, ℓ′, ℓ_g, w_pc, d) of the ledger's grid, ℓ_g at
  both endpoints (L_G_MIN and ℓ) and at an intermediate value (L_G_MIN < ℓ_g < ℓ); the layouts at w_hi = 8 with
  ℓ = n − 5 and a declared advice region of 2·2^n bits (J10.2's sufficient condition at its bound).
- The general-row prefix (J10.2, J10.4): a component zero beyond 2^ℓ_g rows evaluates as eq(r_hi, 0) times its prefix
  and the conversion is the identity at ℓ_g = ℓ; a claim on MR given to Mosaic unconverted, an already-short claim and
  a point with eq(r_hi, 0) = 0 (v = 0 and v ≠ 0) are rejected; the stored and the streamed witness agree on a run whose
  general rows follow simple ones; a general row placed beyond the prefix is refused by the honest assembly, and the
  same row with R and the chains zeroed fails the product relation; ℓ_g substituted after proving at an equal n_G
  (n = 17, ℓ = 14: ℓ_g = 6 and 7) changes the statement digest and is rejected; ℓ_g below L_G_MIN or above ℓ is
  refused by the parameter check.
- Per-slot Mosaic: honest multi-claim slots; a forged claim value on each slot (program V_i, image u_q, advice) rejected;
  a pass-through slot; the zero padding (a claim on the padded polynomial with a nonzero high coordinate rejected);
  swapped slot claims rejected.
- Precommitments: a program key or trusted-advice commitment of another backend refused before the transcript; a
  program key of another program rejected (J9.6); **one C_P reused**, the same bytes, verifies under WHIR and flock
  across two trace sizes n, with and without trusted advice, and at a different slot id (I_S is slot-local), and a
  C_P made for another row, profile or role is rejected. The backends' tests:
  - WHIR: `w_c1_a_precommitment_serves_every_trace_size_and_layout` covered two trace sizes, with
    and without advice, and slot 3, then slot 2 (under the default rate-1/4 set; the per-role set, J10.3, admits
    J10.1's ids only). It has been removed: `per_role_two_proofs_from_one_precommitment_cache` still checks one
    cached C_P and C_T serving two proofs with different traces of one size, and reuse across trace sizes and
    slot ids has no WHIR test at this revision;
  - flock: one C_P across two layouts with different traces, and at a different slot id, is an open test.
    flock's `precommitment_points_of` takes no slot id, so a missing slot-id case is a test gap, not a binding gap.
- WHIR's per-role parameter set (R, J10.3), in `pcs/hash/whir/tests.rs`:
  - [G], [P, G], [T, G] and [P, T, G] prove and verify with the precommitted slots at rate 1/16 and the trace at
    rate 1/4 (`conformance_per_role`); each slot's row is the uniform profile's row of its rate, and protocol_R is
    bound exactly when a precommitted slot is present and equals `ledger_jolt.py`'s value
    (`per_role_rates_follow_the_role`);
  - the rate follows the validated role only: a slot that is not one of J10.1's (id, role, lifetime) triples (a forged
    or swapped pair, a trace at rate 1/16, another id), a misordered layout and a layout of several slots without the
    trace are refused before the transcript (`per_role_refuses_what_j10_1_does_not_name`); a repeated id is refused
    by `Layout::new`;
  - a C_P or C_T made at rate 1/4 is refused under R (`per_role_refuses_a_rate_quarter_precommitment`);
  - C_P and C_T swapped, one dropped, or one presented as the other are rejected, and one slot's encoding does not
    decode under the other's id; the order in which the verifier's caller lists the (id, precommitment) pairs does
    not matter, since the seam absorbs them in layout order
    (`per_role_swapped_dropped_or_replayed_precommitments_are_rejected`);
  - with C_P and C_T fixed, the proof's opening regions swapped, dropped or repeated are rejected
    (`per_role_opening_regions_cannot_be_swapped_dropped_or_repeated`), and malformed claim vectors are refused at
    the prover and at the verifier (`per_role_malformed_claim_vectors_are_refused_at_both_endpoints`);
  - the endpoints refuse a key of another WHIR parameter set, and the verifier derives a precommitment's OOD point
    from its absorbed bytes, never from a caller's typed value
    (`per_role_endpoints_refuse_another_sets_key_and_ignore_a_typed_ood_point`);
  - [G] alone: the identity at 2^15 … 2^32 and the NARG byte-identical to the rate-1/4 parameter set's, each
    verifying under the other (`per_role_trace_alone_is_rate_quarter_byte_for_byte`); at the Jolt entry points, the
    statement digest and the NARG equal the rate-1/4 set's (`i1_fibonacci_trace_slot_per_role_is_rate_quarter`);
  - the sites: [P 2^15, T 2^15, G 2^28] has 94, the rate-1/16 precommitted rows and the rate-1/4 trace row, and [G]
    48 (`per_role_sites_are_the_two_rates_rows`), the counts `ledger_jolt.py` checks; the live table equals the
    imported exports field by field, a precommitted slot's first site carrying the precommitment OOD's role and
    reference as the ledger does (`per_role_sites_match_the_imported_exports_field_by_field`);
  - two proofs of different traces from one C_P, one C_T and their caches both verify, each NARG carrying its own
    trace root, and the first instance proved again is byte-identical
    (`per_role_two_proofs_from_one_precommitment_cache`); the cache refuses released prover data and commits the
    slot as specified (`per_role_cache_refuses_released_data_and_precommit_keeps_the_spec`); known-answer NARG
    digests for [G] and [P, T, G] and the C_P and C_T encodings (`per_role_known_answer_transcripts`);
  - end to end, with the per-role set selected explicitly: a committed program ([P, G], the in-tree program;
    `i1_02_long_program_committed_under_whir_per_role`); a small committed program whose slot falls below c_min = 15,
    committed on the 2^15 row at rate byte 4 (`i1_02_small_program_committed_under_whir_per_role`); a real Jolt
    [P, T, G] statement whose PCS identity carries protocol_R, with C_P's and C_T's headers at rate byte 4 and its
    statement digest and NARG pinned (`i1_02_per_role_mixed_statement_known_answer`), whose recorded transcript has
    exactly the absorbs [`magnetar-pcs/precommitment` ‖ 2, C_P, `magnetar-pcs/precommitment` ‖ 1, C_T] before the
    openings, P's ring-switch message (10,674 bytes: the program slot at 2^17 carriers, 18 packed variables) as the
    first opening message, and the hint tokens [C_P's encoding, C_T's encoding, G's commitment message] on both
    sides, its prefix through the first opening draw pinned; trusted advice on the fibonacci guest ([T, G];
    `i1_fibonacci_with_trusted_advice_under_whir_per_role`, an explicit run that needs the guest). The default
    backend's end-to-end tests run the rate-1/4 set;
  - [G]'s transcript prefix at the Jolt entry points under both the rate-1/4 and the per-role set: no public absorb
    before the openings, G's header `[0x57, 0, L_G, 2]`, G's ring-switch message (9·(530 + 8·(L_G + 65)) bytes) as the
    first opening message, the one hint checked against G's commitment message on both sides; the statement digest,
    the NARG through the first opening message and the first opening draw pinned, and equal (with the whole NARG)
    under both sets (`i1_per_role_trace_only_transcript_prefix`).
