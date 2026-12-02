# Cleanup report: circuit-witness

Branch `cleanup/circuit-witness`, based on `cleanup/pr54-architecture` (2bd0ec3).

## 1. Scope

`crates/binary-jolt/src/`: `circuit.rs`, `circuit/jolt.rs`, `circuit/jolt/artifacts.rs`, `witness.rs`, `columns.rs`,
`statement.rs`, `statement_jolt.rs`, `protocol.rs`, `prover/table/`, `prover/circuit.rs`, `prover/program_slot.rs` (+
`program_slot/`), `prover/advice.rs` (+ `advice/`), `prover/advice_source.rs`; the integration tests that exercise them.
`artifacts/protocol/` and `tools/protocol/` were read only.

LOC of the area: 8231 before; 7986 after round 1 (-245); 8159 after round 2 (+173, from proposals 1, 2 and 4 below).
Whole branch: 24 files, +488 / -564.

## 2. Jolt comparison

| Component | Jolt counterpart | Decision | Reason |
| --- | --- | --- | --- |
| CPU circuit generator (`circuit/jolt.rs`, `artifacts.rs`) | `jolt-r1cs` (`R1csBuilder`, `ConstraintMatrices`) at main | kept | `jolt-r1cs` builds prime-field R1CS over `JoltField`. Ours is GF(2) rows plus F128 rows packed 64 members per row, with product folding and CSE. It must emit the Python generator's JSON byte for byte, because the artifact SHA-256s go into the circuit manifest digest and from there into the parameter-set identity. No Jolt builder produces those bytes. |
| `Circuit` loader (`circuit.rs`) | Jolt's uniform R1CS constraints are Rust code, not loaded artifacts | adopted for the CPU circuit (round 2) | Like Jolt, the CPU circuit now comes straight from Rust builder code. The JSON is emitted only to hash it, and a 352-instance equality test guards it. The M table is still parsed from its pinned artifacts, once per process. |
| Bit-sliced witness planes (`witness.rs`) | `jolt-witness` (+derive): trace to atomic witnesses to bundles over field elements | kept | Our z is 2^10 bit columns, 64 cycles per `u64`. Compact planes rebuild ROM lanes and definitions per chunk. `jolt-witness` produces field-valued per-cycle witnesses for a prime-field Spartan, so its layout and kernels do not carry over. |
| Column map / G layout (`columns.rs`) | `jolt-witness` shapes, `jolt-claims` ids | kept | Claims here are on bit offsets inside power-of-two z blocks, and the G packing is Magnetar's (aligned bases, carriers of 128 bits). |
| `protocol.rs` (transcript traits, compressed sumcheck rounds) | `jolt-transcript` (imported already), `jolt-sumcheck` | kept | We already import `jolt-transcript` (Keccak, grinding, `ChallengeCodec`). `jolt-sumcheck`'s compressed round recovers c1 as claim - 2c0 - ...; in characteristic 2 s(0)+s(1) = c1+...+cd, so the message format differs. The Gruen split-eq helper is likewise char-2 specific. |
| Statement binding (`statement.rs`, `statement_jolt.rs`) | jolt-verifier public-IO preamble, `jolt-program` `preprocess/public_io.rs` | kept, deduplicated | Magnetar binds a 32-byte framed digest of a spec-defined parameter set, program key and statement (J4.1-J4.3) as the transcript instance. Jolt absorbs IO into the transcript directly. The digest formats are a protocol contract. |
| Code table (`prover/table/`) | `jolt-program` `preprocess/bytecode.rs` | kept | Halfword rows of a bit-packed W vector, template expansion and the J9.2 premises are Magnetar-specific. Jolt's bytecode preprocessing makes field-encoded instruction rows for prime-field Shout. |
| Program slot / committed program (`program_slot.rs`) | `jolt-program` preprocess + Jolt's committed-bytecode mode | kept | Same idea (Prog committed once at keygen, as a precommitment). The slot geometry (carriers, c_P) and the Img M0 term are tied to our PCS layout. |
| Trusted / untrusted advice (`prover/advice.rs`) | jolt-prover/jolt-verifier trusted/untrusted advice | kept, deduplicated | Same split as Jolt: trusted advice is committed ahead, untrusted advice is committed in-proof. Ours enters RAM Twist's M0 as terms over a binary-field slot, with G-packed U. |

## 3. Changes made

All gates were run after the last code commit, as a full rebuild of bins and tests. Proof digests match BASELINE.md byte for
byte:

| bench | sha256 |
| --- | --- |
| e2e whir | 0f5fb820dca906660eff07960645c72a384d533c706f4f94ffd9acdaf1ab0788 |
| e2e flock | b643ec9a47a74db293cd2096e1dfac2bc03a84bdb44f78ec012468262cdbe4df |
| e2e akita | 5c1c0d2c5379d4d3a3da778efee0ee26d06633e39c9259ece2535a0b5cf422b1 |
| frontend | b8f2b7defa7648559eddb34e8c448f0fb33bd2be406f423601c778d67309f410 |
| sha2-chain | dc4f662bb609adee908b70c47019b30aa8c05ac9ebe1aac18b58a6ccf1ff24ae |
| muldiv | 0424171e86ba20b5202449c4eb1284327d36b86352b0cc6c4a0fafc134188241 |

The generator check `every_instance_equals_the_generator` (all 352 (L, w_pc) instances against `grid.json`, normally
`#[ignore]`) passes. So do the lib tests `circuit::`, `witness::`, `prover::table`, `prover::advice` (forgery tests),
`prover::program_slot` and `statement`, and the integration tests j4x_planes, j4b1_table, j4b1_next, statement_binding,
j4c_precommit and j4c_advice.

Timing: sha2-chain was run 3 reps × 2 rounds, interleaved, against the baseline binary on a loaded machine. Min witness_ms
was 288 (ours) against 292 (baseline), and prove_ms and verify_ms are within noise. No hot-path regression was observed.

1. **circuit: delete dead loaders, plane-input tables and column helpers** (96cacf3).
   - Deleted `Circuit::load`, `from_manifest`, `m_table` and the "unmanifested" digest. `parse` hashed about 450 KB to make
     a digest that every caller then overwrote.
   - Folded `m_table_from` into `m_table_for`.
   - The M table's manifest-pin check covers `include_str!` constants, so it moved from every `CircuitsJ::new` call (prover
     and verifier) to the unit test `m_table_artifacts_match_their_manifest_pins`.
   - Deleted the unused `jolt::{plane_inputs, PlaneInput, cpu_components, roles}`, `Segment::Rom2` (Jolt has no rom2
     block), `ColumnMap::of`, `Component::base_per_cycle`, `COMMITTED_BITS_PER_CYCLE` and the dead role constants.
   - Fixed the `columns.rs` docs that described the base protocol's PI component.
2. **statement: one trusted-advice digest and one d_U none byte** (ad26d9a).
   - `prover::advice` had its own copies of `TRUSTED_ADVICE_TAG`, `trusted_digest` and `NO_UNTRUSTED`, plus
     `statement_parts`, which re-derived parts 6-8 of `statement_digest` for the forgery harness.
   - `statement_jolt::trusted_advice_digest(backend_byte, …)` and `D_U_NONE` are now the only definitions. The harness
     builds a `JoltStatement` and calls `statement_digest`.
   - The two tests that asserted "both copies agree" went with the copies.
3. **circuit/jolt: take the W-field list, REG_BITS and w_hi from one place** (1d3d682).
   - The generator's hand-written W vector now comes from `wvec::W_FIELDS_J`. Its emitted `rom-schema.json` is unchanged:
     the grid check passes for all 352 instances. This settles wvec's TODO to "test against J4k's rom-schema".
   - `wvec::REG_BITS` re-exports `prover::cells::REG_BITS`.
   - The duplicate `table::w_hi` is deleted.
4. **witness: evaluate definitions with the compiled Program everywhere** (3433356).
   - `generate`, `DenseBuilder` and `generate_compact` ran a second, interpretive evaluator (`eval_defs`) beside the flat
     `Program` that the compact-plane rebuild already uses. All of them now compile once and run `Program::eval`.
   - Deleted the dead `Planes::to_dense` and `tail_found`.
5. **deslop** (a9de083 and the docs in the commits above). Removed:
   - work-package IDs (J4b1, J4k, J4m, J4s, J4x, J4d, J4g, J4l);
   - "frozen by the J4 skeleton" notes;
   - TODOs that are already done or stale (compile.rs, sweep.rs, wvec.rs).

   Spec section references (J9.1, J4.3 item 7, …) are kept, because they state protocol meaning.

### Round 2 (coordinator's proposals 1, 2 and 4)

6. **circuit: build the Jolt circuit from the generator, cache the M table, resolve block owners once** (af37eb2).
   - *Proposal 1, direct build.*
     - `jolt::instance` returns the instance's artifacts and its circuit over wire ids (`RawCircuit`), and
       `Circuit::from_raw` re-indexes that into z order.
     - `Circuit::jolt` no longer parses the JSON it emits. The JSON is still emitted, SHA-256'd and checked against
       `grid.json`.
     - The packed F128 rows are computed once (`Builder::packed`) and feed both the JSON and the circuit.
     - `every_instance_equals_the_generator` now also asserts, for all 352 instances, that
       `from_raw(built) == from_raw(parse(artifacts))`. `Circuit` derives `PartialEq` for this. The test passes.
   - *Proposal 2, M table.*
     - The embedded M artifacts are parsed once per process (`OnceLock`) and cloned per (n, ops).
     - `parse` no longer allocates a `String` key for every column lookup: `column_to_z` becomes a `Vec`, and the M
       table's wire ids skip 1198-1200.
     - A Rust generator for the M table, mirroring the CPU one, was not written. It would mean porting the M
       generator's Python (several hundred lines), for about 1.7 ms of one-off cold parse.
   - *Proposal 4, one block table.*
     - `columns::BLOCKS` is the single table of z block names to claim owners (committed component, D.pc_hi, or
       virtual segment).
     - `Block::poly` is resolved once, when a circuit is built (`columns::block_poly`, with the width check).
     - `ColumnMap::new`, Spartan's `route_claims` and `dl::layer::layer` now compare `b.poly` and no longer match
       names. `Component::from_z_block` and `columns::virtual_segment` are deleted.
     - `Block::kind` is a `BlockKind` enum; the unused `owner` field is dropped.
     - `witness.rs` uses `Def::col`.
   - Edits in other areas, all mechanical:
     - `spartan.rs`: `route_claims` matches on `b.poly`, and `b.kind == BlockKind::Public`.
     - `dl/layer.rs`: one `find` predicate.
     - `mosaic/packing.rs` was left untouched: it still finds blocks through `Component::z_block`, which now reads
       `BLOCKS`.

   Gates:
   - All six proof digests equal the baseline (table above).
   - The generator test with the new equality check passes.
   - Lib tests pass for `spartan::`, `dl::`, `columns::`, `mosaic::`, `circuit::`, `witness::` and `mtable::`.
   - Integration tests pass: j4x_planes, j4b1_next, j4d_routers_stage, j4d_router, statement_binding, j4b1_table,
     j4x_run.

   Timings (machine shared with other agents):

   | measurement | baseline | this branch |
   | --- | --- | --- |
   | `CircuitsJ::new`, warm | ~7.5 ms | ~4.1 ms |
   | `Circuit::jolt` | ~4.8 ms | ~3.6 ms |
   | `m_table_for`, cold | ~2.4 ms | ~1.7 ms |
   | `m_table_for`, cached | — | ~0.2 ms |
   | e2e whir `verify_ms`, median | 25 / 26 / 25 | 19 / 19 / 19 |
   | sha2-chain `verify_ms` | ~28 | ~21 |

   - The e2e whir row is 3 interleaved rounds of `--reps 5` against the baseline binary.
   - `frontend_bench` and all `prove_ms` values are unchanged within noise.
   - The e2e verifier runs in the same process as the prover, so its M table is already cached. A standalone verifier
     pays the 1.7 ms cold parse once.
   - What remains of `Circuit::jolt` (about 3.6 ms) is building the circuit plus emitting and hashing the six artifacts.
     Dropping emission of the artifacts the circuit does not need (`counts`, `block-manifest`, `rom-schema`) in favour
     of `grid.json`'s recorded hashes would change runtime fail-closed into test-time proof, so it is left as a policy
     decision.
   - LOC: this round adds code to the area (+173). The direct path needs `RawCircuit`/`from_raw` and `Builder::raw`,
     and the block table spells out owners that the old `match`es held implicitly. `spartan.rs` and `dl/layer.rs`
     shrink.

## 4. Proposed, not done

Items 1, 2 and 4 below were done in round 2 (section 3, item 6); they are kept here for the record.


1. **Build the Jolt `Circuit` directly from the Builder; keep JSON only for hashing.**
   - Today `Circuit::jolt` emits six JSON artifacts, SHA-256s them, checks them against `grid.json`, then re-parses
     `matrices`/`dag`/`layout` with serde. Measured on this machine (loaded): `CircuitsJ::new` takes about 7-15 ms, of which
     `Circuit::jolt` is about 5 ms and the M table about 2.4 ms. Baseline `verify_ms` is about 22 ms, so this is a large
     share of verification.
   - Plan:
     1. Add `Builder::to_circuit(&layout)`, which maps wire ids through the computed `column_to_z`.
     2. Keep `instance()` for the digests.
     3. Add a test that compares `to_circuit` with `parse(emit)` for all 352 instances.
     4. Drop `parse` for the Jolt path.
   - A further step: emitting `counts.json`/`block-manifest.json`/`rom-schema.json` only to hash them could be replaced by
     looking the hashes up in `grid.json` once the exhaustive test has proved emission matches. That is a policy choice
     (runtime fail-closed against test-time proof), so it is left to the owner.
   - Expected effect: -2 to -3 ms verify, -2 ms prove, about -40 LOC (the `Matrices`/`Dag`/`Layout` serde structs stay for
     the M table).
   - Risk: low, given the exhaustive equality test.
2. **Cache the parsed base M table.** `m_table_for` parses about 480 KB of embedded JSON on every call (twice per prove:
   `e2e.rs` and `assemble.rs`, once per verify). Parse it once into a `OnceLock<Circuit>`, then clone, add the n row and
   specialize. Only the in-process repeat calls benefit. Better still, emit the M table as a Rust-side builder like the CPU
   one.
3. **Merge `statement.rs` into `statement_jolt.rs` as one `statement` module.**
   - `statement.rs` is 30 lines: `digest_bytes`, `digest_framed` and `PcsIdentity`.
   - `statement_jolt.rs` holds every Jolt digest. Their split is historical (RV64IMAC and Jolt).
   - It touches 16 files in other areas (`statement_jolt::` → `statement::`), which is mechanical. It is not done here, to
     avoid cross-area churn during the parallel cleanup.
4. **One declarative column table for the Jolt circuit.**
   - The block names and segment strings are spelled out in four places:
     - `circuit/jolt.rs` (`layout`, `spec_bases`, `build_cycle`);
     - `columns::{Component::z_block, virtual_segment, roles}`;
     - `spartan.rs`;
     - `dl/layer.rs`.
   - A single `const BLOCKS: [BlockSpec]` (name, kind, owner, `Poly`, width rule) used by the generator's layout, by
     `ColumnMap::new` and by Spartan's Z_b routing would replace the string matches. This is the `jolt-witness`/`jolt-claims`
     idea (one id vocabulary), adapted to bit blocks.
   - Expected effect: about -150 LOC and no `&str` lookups on the verifier path. Proof bytes are unchanged if the generator
     output stays byte-identical, which the grid check enforces.
5. **Retire the RV64IMAC remnants in `protocol.rs`/`columns.rs`.**
   - `jt::SESSION`/`jt::prover`/`jt::verifier` (the RV64IMAC session tag, double-framed statement) are used only by tests,
     benches and the PCS conformance suite. Every Jolt proof uses `jolt_prover`/`jolt_verifier`.
   - Moving those callers to the Jolt session (or a `testing` session) deletes the second session and the `BytesMsg` path.
   - `Component`'s RV64IMAC/BitZ commentary and the M-table component list could follow.
   - It touches about 20 test files in other areas.

Smaller notes:
- `wvec::group_bits` rebuilds the whole 256-bit W vector bit by bit for each of 6 groups per row.
  `ProgramSlot::from_groups` calls it 6 × 2^w_f times. Computing `w_bits` once per row would be cheap to fix, but it is
  keygen-only.
- `prover/slots.rs::log_w_hi` is a third w_hi helper. It could call `circuit::jolt::w_hi`.
- `premises.rs` still has "J4k's Router" inside a refusal string; it was left alone because it is a runtime message.

## 5. Cross-area notes

Mechanical call-site edits outside the area:
- `src/prover/e2e.rs`: `trusted_digest` → `statement_jolt::trusted_advice_digest` (2 call sites, 2 imports).
- `src/prover/stage/next.rs`: `table::w_hi(w_pc) as usize` → `circuit::jolt::w_hi(w_pc as usize)` (1 line, import, doc).
- `src/bin/jolt_trusted_advice.rs`, `tests/corpus.rs`, `tests/j4c_precommit.rs`: the same digest rename.

API changes:
- `statement_jolt::trusted_advice_digest` now takes the backend byte (`u8`) rather than `Backend`. Callers pass
  `backend as u8`.
- Removed `prover::advice::{trusted_digest, statement_parts, NO_UNTRUSTED, TRUSTED_ADVICE_TAG}` and
  `prover::table::w_hi`.
- `Circuit::parse` is private.
- `Circuit::m_table_for` panics (as before, but now via `assert!`) on n outside 1..=32 or an invalid op set. `CircuitsJ::new`
  refuses both earlier.
