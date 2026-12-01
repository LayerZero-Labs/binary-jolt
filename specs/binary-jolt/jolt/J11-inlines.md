# J11. Inlines, route a+

Interfaces: the normative registry J3 of the [main Jolt spec](../jolt.md) (cells J3.1, per-site templates J3.2,
biased memory rows J3.3, C's modes J3.5). The modes, assertion rows and strict secp256k1 / P-256 blocks are specified
in [J12](J12-virtual.md) and used here.

**Contract (bit-exact with the tracer).** An inline call is one guest instruction. Its effect is the effect of Jolt's
tracer at the pin executing the inline (`jolt:tracer/src/instruction/inline.rs`, `INLINE::trace`: Jolt's materialized
row sequence plus its runtime advice). A call on which the tracer panics is unsatisfiable, and no result the tracer
never writes is provable, with one exception: the stored words of the four SDK-checked advice-only
kinds (J11.6, deviations D1-D6; J2.2 "The one deviation"). J2's `crates/binary-jolt/src/inlines/` is the executable
semantics of 14 of the kinds (checked by a differential against the tracer). `tools/jolt-inlines/` (J11.8) checks this section against the tracer for all
27 kinds.

**Overview.** Inline words (custom-0 0x0B) of the kinds Jolt registers at the pin become row
sequences in the code table, one per call site. A site's sequence is built from its kind's **template**: Jolt's own
row sequence, translated row by row into binary-jolt rows (J11.3). Four helper modes and one W bit (J11.4) keep the
translation at one binary-jolt row per Jolt row, except in two places. Inlines add no committed bit, stage or
Fiat-Shamir site.

## J11.1 Inline set and dispatch

**Keys.** Jolt's tracer decodes every 32-bit word with major opcode 0x0B (custom-0) or 0x2B (custom-1) as `INLINE`
and dispatches it by (opcode, funct3, funct7) to an inline registered at link time (`inline.rs` `find_inline`). With
no inline registered for the key, the tracer panics when the word executes. The inlines Jolt ships
(`jolt-inlines/*`, linked together by Jolt's fixture crate `jolt-inlines/fixtures`; profile
`RV64IMAC_JOLT_ALL_INLINES`) are **27**, all under 0x0B.

**The reference registry.** Registration is link-time, so which keys the tracer runs depends on the host build. The
reference tracer of the contract (J2.1) is the pin's tracer with **Jolt's all-inlines registry**: the 27 registrations
of the in-tree crates, all linked (as the fixture crate `jolt-inlines/fixtures` links them, with the profile
`RV64IMAC_JOLT_ALL_INLINES`). A host that links fewer crates aborts at a key it did not link, where Jolt proves the
call. A tracer that links only six crates (sha2, keccak256, blake2, blake3, bigint, secp256k1) would abort on a guest
using grumpkin, P-256 or NTT (J12.7 row "Inline registry of the reference tracer").

**The supported set S_J** is exactly those 27 keys. Table T0 lists each one, with its template's cost in rows per
call:

| Inline | f7, f3 | Jolt rows | of which resets | binary-jolt rows | of which added (J12.4, J11.6) | LD + SD (Jolt) | advice rows (Jolt) | assert rows (Jolt) | class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| SHA256_INLINE | 0, 0 | 1900 | 36 | 1864 | 0 | 16 | 0 | 0 | hash |
| SHA256_INIT_INLINE | 0, 1 | 1864 | 28 | 1836 | 0 | 12 | 0 | 0 | hash |
| KECCAK256_INLINE | 1, 0 | 3087 | 37 | 3170 | 0 | 50 | 0 | 0 | hash |
| KECCAK256_ABSORB_PERMUTE_INLINE | 1, 1 | 3121 | 37 | 3204 | 0 | 67 | 0 | 0 | hash |
| BLAKE2_INLINE | 2, 0 | 1067 | 40 | 1027 | 0 | 34 | 0 | 0 | hash |
| BLAKE3_INLINE | 3, 0 | 648 | 32 | 616 | 0 | 18 | 0 | 0 | hash |
| BLAKE3_KEYED64_INLINE | 3, 1 | 646 | 32 | 614 | 0 | 16 | 0 | 0 | hash |
| BIGINT256_MUL_INLINE | 4, 0 | 141 | 11 | 130 | 0 | 16 | 0 | 0 | integer |
| SECP256K1_MULQ | 5, 0 | 186 | 16 | 191 | 21 | 12 | 4 | 5 | strict |
| SECP256K1_SQUAREQ | 5, 1 | 167 | 13 | 175 | 21 | 8 | 4 | 5 | strict |
| SECP256K1_DIVQ | 5, 2 | 194 | 16 | 232 | 54 | 12 | 8 | 9 | strict |
| SECP256K1_MULR | 5, 4 | 232 | 17 | 236 | 21 | 12 | 4 | 5 | strict |
| SECP256K1_SQUARER | 5, 5 | 213 | 14 | 220 | 21 | 8 | 4 | 5 | strict |
| SECP256K1_DIVR | 5, 6 | 240 | 17 | 277 | 54 | 12 | 8 | 9 | strict |
| SECP256K1_GLVR_ADV | 5, 7 | 13 | 1 | 1,039 | 1,027 (pinning check, J11.6) | 6 | 6 | 0 | advice-only, pinned |
| GRUMPKIN_DIVQ_ADV | 6, 0 | 9 | 1 | 16 | 8 (guard loads, R5) | 4 | 4 | 0 | advice-only, SDK-checked |
| GRUMPKIN_DIVR_ADV | 6, 1 | 9 | 1 | 16 | 8 (guard loads, R5) | 4 | 4 | 0 | advice-only, SDK-checked |
| GRUMPKIN_GLVR_ADV | 6, 2 | 13 | 1 | 16 | 4 (guard loads, R5) | 6 | 6 | 0 | advice-only, SDK-checked |
| P256_MULQ | 7, 0 | 264 | 18 | 267 | 21 | 12 | 4 | 5 | strict |
| P256_SQUAREQ | 7, 1 | 245 | 15 | 251 | 21 | 8 | 4 | 5 | strict |
| P256_DIVQ | 7, 2 | 272 | 18 | 308 | 54 | 12 | 8 | 9 | strict |
| P256_MULR | 7, 4 | 252 | 18 | 255 | 21 | 12 | 4 | 5 | strict |
| P256_SQUARER | 7, 5 | 233 | 15 | 239 | 21 | 8 | 4 | 5 | strict |
| P256_DIVR | 7, 6 | 260 | 18 | 296 | 54 | 12 | 8 | 9 | strict |
| P256_FAKE_GLV_ADV | 7, 7 | 29 | 1 | 40 | 12 (guard loads, R5) | 14 | 14 | 0 | advice-only, SDK-checked |
| NTT64_I32_FORWARD | 8, 0 | 3407 | 74 | 3205 | 0 | 99 | 0 | 0 | integer |
| NTT64_I32_POINTWISE_DOT6 | 9, 0 | 3363 | 52 | 3311 | 0 | 461 | 0 | 0 | integer |

binary-jolt rows = Jolt rows - resets + one per `VirtualXORROTL1` (Keccak: 120) - two per LW group (NTT forward: 64) +
the added rows (the strict blocks of J12.4, the GLV pinning check and the guard loads of J11.6). Before the
added rows, the two Keccak kinds are the only ones that cost more rows than Jolt's (+83 rows, +2.7%), because
`VirtualXORROTL1` takes two rows (J11.4). With the added rows, so do the 12 strict kinds (+3 to +38 rows),
SECP256K1_GLVR_ADV (+1,026, the pinning check) and the four SDK-checked kinds (+3 to +11, the guard loads); the other
8 kinds cost fewer rows than Jolt's. The strict secp256k1 and P-256 rows are the cost of the strict semantics
(J12.4).

**Dispatch.** At every PC where B's compile rule (J3.2 item 1) decodes a 0x0B or 0x2B word, the row is:
1. the entry of the site's sequence (J11.2), if the PC is an instruction start of Jolt's linear sweep
   (`decode_elf`, as `jolt_eei::decode`), the key is in S_J, and the site passes rule S2 (J11.2);
2. otherwise a **non-live row**: executing it is unsatisfiable (`fetch.live_slot`). That is where:
   - the tracer panics ("No inline registered");
   - J5.6 normalizes a site with rs3 = x0 (row N8);
   - J5.6 normalizes an inline word at an interior even PC, inside a 32-bit instruction (row N9). Jolt's prover cannot
     prove such a run either, since its bytecode holds the sweep's instructions only. The tracer runs it only after
     a jump into the middle of an instruction.

**Not covered (J14 Π6, J18).**
- (a) custom-1 (0x2B) keys: **non-live rows**. Jolt's decoder accepts every 0x0B and 0x2B word as `Inline`, so the
  ELF is admitted, and a site of a key outside S_J is a non-live row (item 2 above). No in-tree crate registers a
  0x2B key; external crates register them at link time. A guest built against such a crate is provable in Jolt only
  with that crate linked, and here only once a spec delta adds its template.
- (b) the `field-inline` source extension (`FIELD_INLINE_OPCODE`): **refused at admission at a sweep start**. Its
  opcode is outside 0x0B/0x2B, and the pin's decoder decodes it only under the `field-inline` feature
  (`jolt:crates/jolt-program/src/image/decode.rs:87-89`), which `RV64IMAC_JOLT_ALL_INLINES` does not include. So
  `decode_elf`'s admission sweep refuses an ELF with such a word at a sweep start (J5.3, J9.2, J14 Π1), as Jolt's
  preprocessing does with the same profile; an interior word with that opcode (inside another instruction, e.g. the
  word at offset 2 of `37 00 7b 00 01 00`, LUI then c.nop) is admitted and gets a non-live row (J5.5, J3.2 item 1).
  The extension also runs on a separate field register file. It is out of scope; J5.5, J14 Π6 and J18 state the
  same.

**The program's inline set** I(Π) is the set of keys at its inline sites. It is a function of the image, which the
program key binds (J4), and of the spec version, which fixes the templates by their digests (J11.2). It adds no field
to the program key. It is J14's Π6 row; at the limit (a key outside S_J) the row is non-live.

## J11.2 Templates and per-site instantiation

**Template.** For a kind k ∈ S_J, its template J_k is the row list that Jolt's static expander produces for one
`INLINE` source row with operands rs1 = x10, rs2 = x11, rs3 = x12:
`jolt_program::expand::expand_instruction_with_provider(source, ExpansionAllocator::new(),
TracerInlineExpansionProvider::new(), RV64IMAC_JOLT_ALL_INLINES)`. These are the rows Jolt's bytecode holds for the
call, and the rows the tracer executes: `INLINE::trace` runs the same materialized sequence. Each row is
(kind, rd, rs1, rs2, imm), with `kind` Jolt's canonical name (`JoltInstructionKind::canonical_name`).

The templates are data. `tools/jolt-inlines/data/templates.json` (schema `j3-inline-templates/v1`) carries every
row and the SHA-256 of each template, regenerated by `jolt-rows dump` from the pin. The same tool re-derives Jolt's
own fixture `jolt-inlines/fixtures/fixtures/registered_inline_expand_parity_hashes.jsonl` (108 cases: 27 kinds × 4
operand scenarios, byte-identical SHA-256). So the templates are the pin's rows, not a re-implementation.

**binary-jolt's sequence.** M_k = R(J_k) is J11.3's translation of J_k: binary-jolt rows over the cells of J3.1, with the
operands still x10, x11, x12.

**Instantiation (S1).** Take a site at pc_A with operand fields (r1, r2, r3) = (w[19:15], w[24:20], w[11:7]) and
r3 ≠ x0. It gets M_k with x10, x11, x12 replaced by r1, r2, r3 in every register field; aliasing is allowed (e.g.
r1 = r2 = r3).
- The first row is the guest row at pc_A (the entry). The others are sequence rows that B places (J3.2 item 2), each
  with the next row as its sequential successor. The last row's successor is pc_A + 4 (exit (a); inline words are
  never compressed).
- No row of M_k reads the PC.
- *Why one template suffices.* For every operand triple, Jolt's expansion at the site equals J_k with x10, x11, x12
  renamed. `jolt-rows check` verifies this for all 512 triples over {x0, x1, x2, x5, x10, x11, x12, x31}^3 for each
  of the 27 kinds; triples with r3 = x0 are rule S2's. Jolt's inline recipes name the operands only through
  `InlineOperands`, and the allocator's register choices do not depend on them.

**Rule S2 (rs3 = x0).** Before expanding an instruction with side effects, Jolt's materializer rewrites an
`rd = x0` operand to a fresh temp (`jolt:crates/jolt-program/src/expand/materialize.rs:78` `dispatch_source`). An
inline's rd slot is its rs3, so a site with r3 = x0 expands with rs3 = vr40. Where the inline reads its third
pointer, the tracer then reads vr40's leftover value (temps 40..47 are not reset between instructions). That value
is not architectural state, in J2 or here. Hence:
- if J_k reads x12 (19 of the 27 kinds: BLAKE3_KEYED64, BIGINT256_MUL and every secp256k1, grumpkin and P-256 kind;
  the classification is generated from the template operands, `translate.json` field `reads_rs3`), a site with
  r3 = x0 gets a **non-live row** (J5.6 row N8);
- otherwise (the 8 kinds SHA256, SHA256_INIT, KECCAK256, KECCAK256_ABSORB_PERMUTE, BLAKE2, BLAKE3 and the two NTT
  kinds) the rewrite only renumbers Jolt's temps. `jolt-rows check` confirms the expansion equals J_k up to the
  rename r3 → vr40 and a first-occurrence renaming of 40..47. The site gets M_k with x10 and x11 renamed; its x12 is
  never named.

J2's executor keeps vr40 as the tracer does (`jolt_eei::machine`, `Machine::vr40`) and runs such a call with that
pointer, so it is bit-exact here.

**Table rows.** Per-site instantiation adds Σ_sites (|M_k| - 1) sequence rows to Π's table (B's code-size
parameter, J14). The sites are the live inline words of J11.1: instruction starts of the sweep, registered keys, not
excluded by S2. `tools/jolt-inlines/sites.py` scans every even halfword of the executable sections. It classifies
each inline word as a live site or as non-live (N9 interior, N8, unregistered key), and counts the sequence rows from
T0. The template rows of J8 are not included:

| ELF | text halfwords | live sites | non-live interior words (N9) | sequence rows | table rows | table rows without N9 |
|---|---:|---:|---:|---:|---:|---:|
| a test guest (one site per inline crate) | 10,724 | 21 | 3 | 12,382 | 23,106 (< 2^15) | 25,173 |

The interior words are inline-looking words formed by an instruction's upper halfword and the next halfword
(immediates, register fields). Without N9 each would add its whole template to the table, and in a large text they
occur by chance. Inline words of unregistered keys, mostly interior, are non-live in either case.

*Considered and not selected: one shared copy per kind, entered through a hidden link.* It needs 3 operand copies, a
link row and a JALR exit (+5 rows per call), and a control-flow premise for the link cell. It would save the sequence
rows above. Per-site copies are Jolt's own bytecode model and have no dynamic exit; they cost Σ_sites (|M_k| − 1)
table rows, small against the text unless inline sites dominate it. The case to revisit is a program whose inline sites alone would
cross a power of two (J15).

## J11.3 The translation R

M_k = R(J_k) applies five rules, R1 to R5 in that order, then τ (table T1) to every remaining row; T0's counts need
R1 before R4, which appends blocks after J_k's reset suffix. The spec text and its normative data
(`templates.json`, J11.2, and the GLV check's rows, J11.6) are normative; the Rust ROM compiler must reproduce them.
The table builder applies R and checks the premises fail-closed, as for the RV64IMAC protocol's premises P1-P5: P-I1, P-I2, P-I4 and
P-I7 (J12.4) on the template J_k, before R; P-I3, P-I5, P-I6 and P-X (J11.4) on the result M_k. P-I7 must be checked before R4 and R5, whose blocks
deliberately use the cells it reserves.

- **R1 (resets).** Drop the maximal suffix of rows `ADDI vr, x0, 0` with vr ≥ 32. Jolt appends one such row per
  inline register the recipe allocated (`materialize.rs`, `append_inline_resets`), so that those cells are 0 at the
  next inline's entry. Under P5J (J3.1), with R2, no cell 40..127 is read before it is written in the same sequence,
  so the resets are dead: 1 to 74 rows per kind (T0).
- **R2 (zero reads).** A read (rs1 or rs2 field) of an inline cell c ∈ 48..127 that no earlier row of J_k writes
  reads x0 instead. *Justification:* in Jolt every inline cell is 0 at every inline's entry, for three reasons:
  - only inline recipes write those cells (the materializer rejects any other write, `InvalidInlineWriteTarget`);
  - every recipe ends with R1's reset rows for every cell it allocated;
  - the initial state is 0.

  So the tracer reads 0 there, as x0 does. At the pin R2 fires twice, both in BLAKE3_KEYED64 (`VirtualXORROTW16`
  reading x60 and x61, its zero counter words). An unwritten read of a temp 40..47 has no such invariant: P-I3
  refuses it (none at the pin).
- **R3 (LW group).** Jolt lowers a word load into three rows (`jolt:tracer/src/instruction/{virtual_load_w,
  virtual_window_mask_w,virtual_pext_signed,floor_access}.rs`):
  - `VirtualLoadW d, b, o` loads the doubleword holding ea = x[b] + o, and panics unless ea is 4-aligned;
  - `VirtualWindowMaskW m, b, o`;
  - `VirtualPextSigned rd, d, m`.

  The group, with d, m ∉ {b} and d ≠ m, becomes one binary-jolt `LW rd, o(b)`: the sign-extended word at a 4-aligned ea,
  unsatisfiable when misaligned, where the tracer panics. d and m are temps 40..47 that no later row reads (P-I3).
  Only NTT64_I32_FORWARD has LW groups (64 of them).
- **R4 (strict blocks).** The 12 modular kinds (class "strict" in T0) get the blocks of J12.4. SECP256K1_GLVR_ADV
  gets the pinning check of J11.6.
- **R5 (guard loads).** The four SDK-checked kinds (J11.6) start with an `LD x49, 8i(rs)` of every input doubleword
  their host advice function reads, prepended to the template (so before its stores; rs3 may alias an input) in this
  order: the rs1 words in increasing i, then the rs2 words in increasing i. Nothing reads x49. The
  loads make a pointer the tracer cannot read unsatisfiable, as the tracer's host function panics there:
  - GRUMPKIN_DIVQ_ADV, DIVR_ADV: rs1 words 0..3 and rs2 words 0..3;
  - GRUMPKIN_GLVR_ADV: rs1 words 0..3;
  - P256_FAKE_GLV_ADV: rs1 words 0..3 and rs2 words 0..7 (x at rs2, y at rs2 + 32).

**Table T1: τ.**
- The tracer-semantics column is each row's `exec` at the pin (`jolt:tracer/src/instruction/<file>`).
- Jolt's immediates are u64 in the tracer, so τ reads the low 64 bits of the row's i128 immediate.
- The shift amount of a `Virtual*` shift is `trailing_zeros(imm)` of that u64, written tz(imm) (64 for imm = 0).
- "s" is the shift-Router amount (B's low 6 bits, from `imm`).
- Every binary-jolt row is one of the RV64IMAC protocol's row kinds or a J11.4/J12 mode. rd = x0 writes nothing (as in
  the historical RV64IMAC protocol).
- **Fields** (J9.2's register-field rule covers the rest). A template M row (`rv64.mul`, `mulhu`, `mulw`
  and muli's `MUL rd, rs1, rd`) is exactly the M extension's `rom::m_row` (M2): ra1 = rs2, ra2 = rs1, wd = rd, use_imm = 1,
  imm = 2^64 - 1, mode 0, `mop` one-hot at the operation's bit and `mop` = 0 when rd = x0 (`rom::check_p2`). A
  template SRAI row (here and J12.1's AdviceL*) has imm = s, the shift amount, not RV64's I-immediate 0x400 + s, with
  ra1 = rs1, ra2 = 0, wd = rd, use_imm = 1, q_kind = 1 ≪ 2 and mode SHIFT (an SLLI, SRLI or SRLIW I-immediate is its
  amount already).

| Jolt kind | Tracer semantics (`exec`) | binary-jolt row(s) |
|---|---|---|
| `rv64.add`, `sub`, `xor`, `or`, `and`, `sltu` | RV64I | the RV64IMAC protocol's R-type row |
| `rv64.addw`, `subw` | RV64I (sext of the 32-bit result) | the RV64IMAC protocol's W row |
| `rv64.addi`, `xori`, `andi`, `addiw` | x[rs1] op imm (u64 imm, wrapping) | the RV64IMAC protocol's I-type row with the 64-bit `imm` field = imm |
| `rv64.lui` | rd = imm (u64) | mode IMM with imm |
| `rv64.mul`, `mulhu`, `mulw` | RV64M | the M extension's M row (M2) |
| `rv64.ld` | rd = M8[x[rs1] + imm] (8-aligned, else panic) | LD with J3.3's biased immediate, `ld` = 1 |
| `rv64.sd` | M8[x[rs1] + imm] = x[rs2] (8-aligned, else panic) | SD with J3.3's biased immediate, `store` = 1 |
| `rv64.andn` (`andn.rs:18`) | rd = x[rs1] & !x[rs2] | mode ANDN (J11.4) |
| `jolt.virtual.muli` (`virtual_muli.rs:20`) | rd = x[rs1] · imm (wrapping) | imm = 2^j: SLLI rd, rs1, j (all 80 such rows at the pin have imm = 2^32); otherwise IMM rd, imm; MUL rd, rs1, rd (rd ≠ rs1, P-I4) |
| `jolt.virtual.srli`, `srai` (`virtual_srli.rs:21`, `virtual_srai.rs:21`) | x[rs1] >> tz(imm) with Rust's `wrapping_shr` (amount mod 64), logical / arithmetic | SRLI / SRAI by tz(imm) mod 64 |
| `jolt.virtual.srliw` (`virtual_srliw.rs:20`) | sext32((x[rs1] as u32) >> tz(imm)); 0 if tz(imm) ≥ 32 | SRLIW by tz(imm); IMM rd, 0 if tz(imm) ≥ 32 |
| `jolt.virtual.rotri` (`virtual_rotri.rs:19`) | x[rs1].rotate_right(tz(imm)) | shift kind 6 (ROTR), s = tz(imm) mod 64 |
| `jolt.virtual.rotriw` (`virtual_rotriw.rs:21`) | zext32((x[rs1] as u32).rotate_right(min(tz(imm), 32))) | shift kind 7 (ROTRW), s = min(tz(imm), 32) mod 32 |
| `jolt.virtual.xorrot{32,24,16,63}` (`virtual_xor_rot.rs:20`) | (x[rs1] ^ x[rs2]).rotate_right(r) | shift kind 6, xr = 1, s = r |
| `jolt.virtual.xorrotw{16,12,8,7,22,19,6}` (`virtual_xor_rotw.rs:20`) | zext32(((x[rs1] ^ x[rs2]) as u32).rotate_right(r)) | shift kind 7, xr = 1, s = r |
| `jolt.virtual.xorrotl1` (`virtual_xor_rotl1.rs:18`) | x[rs1] ^ x[rs2].rotate_left(1) | ROTR rd, rs2, s = 63; XOR rd, rs1, rd (two rows; rd ≠ rs1, P-I4) |
| `jolt.virtual.rev8_w` (`virtual_rev8w.rs:18`) | each 32-bit half byte-reversed | shift kind 7, s = 32 (REV8W, J11.4) |
| `jolt.virtual.zero_extend_word` (`virtual_zero_extend_word.rs:18`) | x[rs1] & 0xFFFF_FFFF | ANDI rd, rs1, imm = 0xFFFF_FFFF |
| `jolt.virtual.advice` (`virtual_advice.rs:62`) | rd = the next runtime advice word | mode ADVICE (J12.1) |
| `jolt.virtual.assert_eq` (`virtual_assert_eq.rs:18`) | panic unless x[rs1] = x[rs2] (imm = 0 in every template) | assertion row "branch if x[rs1] ≠ x[rs2]" to SINK (J12.2) |
| `jolt.virtual.assert_lte` (`virtual_assert_lte.rs:18`) | panic unless x[rs1] ≤ x[rs2] (unsigned) | assertion row "branch if x[rs2] < x[rs1] (unsigned)" to SINK (J12.2) |
| `jolt.virtual.loadw`, `windowmaskw`, `pextsigned` | the LW group | R3 |

These 31 Jolt kinds (counting each braced group as one row) are the whole union over the 27 templates
(`templates.json` `kinds`). Any other kind in a template makes the table builder refuse the kind (P-I1).
`jolt-rows dump` and `check` are rerun at every pin move.

**Premises (table builder, fail-closed).**
- **P-I1** Every row of J_k outside R1 and R3 has a kind in T1's domain.
- **P-I2** Every `VirtualLoadW` starts an LW group of R3's shape, and every `VirtualWindowMaskW` and
  `VirtualPextSigned` is inside one.
- **P-I3** P5J holds on M_k: every read of a cell in 32..127 follows a write to it in M_k. With R2, this means J_k
  never reads an unwritten temp 40..47, nor a group's d or m after the group.
- **P-I4** T1's rd ≠ rs1 conditions hold (`VirtualMULI` with an imm that is not a power of two,
  `VirtualXORROTL1`). They hold for every row at the pin.
- **P-I5** (J11's inline sequences M_k only; J12's guest-instruction templates write their rd under J12's premise P-V) M_k writes only
  x0 and cells 40..127: no guest register, reservation or CSR cell. Its memory rows are LD,
  SD and LW whose base is x10, x11, x12 or a cell M_k wrote. They carry J3.3's access bits (LD and LW: `ld`; SD:
  `store`).
- **P-I6** M_k's only control rows are J12.2's assertion rows (branch rows with the static target SINK). It has no
  JAL, JALR, AUIPC, LINK-mode, trap or EBREAK row.

## J11.4 Helper modes and rows (route a+)

Each helper extends existing machinery: a W-field value (B places the bits in the W layout) and a row or tensor in an
existing relation. None adds a committed bit, a block width, a claim or a Fiat-Shamir site (J3.4, J3.6).

1. **Mode ANDN.** One more value of the one-hot `mode` field, with the F2 row
   `wv.mode.ANDN: mode_guard[ANDN] · (wv ⊕ xa ⊕ and) = 0`. So wv = xa ∧ ¬b, read from the existing `and` block
   (and_k = xa_k·b_k, DL-A's bitwise layer). On ANDN rows br_eq = use_imm = 0, so xa = rv1 and b = rv2. `we` reads
   the new mode bit like the others: we = n·(⊕mode ⊕ m_any).
2. **Shift-Router kinds 6 and 7.** The universal shift Router's tensor R_sh(o, h, s, i) (README 5.3;
   `onecycle_router.py`) has 8 kinds (h ∈ {0,1}^3), of which the base protocol's rows use 0..5; the `q_kind` selector already
   has 8 bits. This section defines, for o, i, s ∈ [0, 64):
   - **kind 6 (ROTR):** R_sh(o, 6, s, i) = [i = (o + s) mod 64], so rx = rotr64(xa, s);
   - **kind 7 (ROTRW / REV8W):** for s < 32, R_sh(o, 7, s, i) = [o < 32]·[i = (o + s) mod 32], so rx is the 32-bit
     rotation of xa's low word, zero-extended. For s ≥ 32, R_sh(o, 7, s, i) = [i = 32⌊o/32⌋ +
     8(3 - ⌊(o mod 32)/8⌋) + (o mod 8)], so rx = rev8w(xa), each 32-bit half byte-reversed (Jolt's `rev8w`,
     `virtual_rev8w.rs`). REV8W rows use s = 32.

   Rows of kinds 6 and 7 use mode SHIFT (wv = rx) and use_imm = 1 (s = imm[0..6]). Their fields: imm = s
   exactly, T1's amount from Jolt's immediate (rotri: tz(imm) mod 64; rotriw: min(tz(imm), 32) mod 32; REV8W: 32;
   xorrot and xorrotw: the fixed r); q_kind = 1 ≪ 6 or 1 ≪ 7; mode SHIFT for both kinds; use_imm = 1; ra1 = rs1;
   wd = rd; `xr` = 1 and ra2 = the xr operand (rs2) only on xr rows, otherwise `xr` = 0 and ra2 = 0; every other
   field 0. Apart from the operand substitution, no field comes from an instruction word, VirtualRev8W's guest word
   included (J12.3). The Router's sumcheck, rounds, degree and outputs are the RV64IMAC protocol's. Only the verifier's evaluation
   of R̃_sh changes, and it stays O(64·8·64) by
   enumeration (`evaluate_mle`). The router lemma is parametric in the tensor: its binding argument is about Q_kind,
   E_s and XA, not the tensor's entries. So it gives rx_o = Σ_i R_sh(o, h, s, i)·xa_i for the new kinds too.
3. **W bit `xr` (xor-rotate).** DL-B's definition of xa becomes the select
   xa_k = (1 ⊕ br_eq)·rv1_k ⊕ xr·rv2_k.
   It is in broadcast form (the guards do not depend on k), and rv2 is already a DL-B source, so DL-B's source set
   S and its κ sites do not change. Premise **P-X** (table builder): xr = 1 only on rows with mode SHIFT,
   q_kind ∈ {6, 7}, use_imm = 1, br_eq = 0, mem = 0 and no branch or jump; P1 still holds. On those rows the shifted
   source is rv1 ⊕ rv2. The adder, the `and` block and the RAM address read xa there without effect, because the
   result mode is SHIFT, g_mem = 0 and ctl = 0.
4. **Mode ADVICE.** One more value of `mode` with **no** `wv.mode.*` row, so `we` = 1 and wv is the value the
   register Twist's write gives, i.e. the prover's. J12.1 states where it is used and how its range is constrained.
   An ADVICE row has mode ADVICE, wd = rd and live = last = 1; every other field is 0.

`mode` gains two values (ANDN, ADVICE). The mode_guard block keeps width 16 (the base protocol's 12 modes + 2 + m_any: 15
used). `xr` is one new W bit. The `rom0`/W layout and DL-C's source list are B's (J9, J13).

**GPU (J17).** The new modes are elementwise F2 rows. The tensor kinds are two more entries of the
shift Router's table, handled by the same kernel. `xr` is one more guarded term in DL-B's broadcast sum. All of this
is GPU-neutral. Inlines as sequences stay, as a whole, **CPU-good, GPU-risky** (inline rows lengthen the sequential trace by
each call's template length, T0). That is the reason for the precompiles of J12.5; it does not block this
section.

## J11.5 Refinement

Let σ be a state at the entry of a site of kind k, with operands (r1, r2, r3).
- **Premises.** The call's memory accesses avoid the restrictions that Jolt imposes by design (J5.5) and by
  normalization (J5.6): no store to a doubleword overlapping the text (J5.5 item 2), no load of the panic or
  termination word (N1), no store to the panic doubleword when p = 0 (N2), no access outside the window (N4), and
  the site is not one of J5.6's non-live sites: N8 (rs3 = x0 with an rs3-reading kind) or N9 (an inline word at an even
  PC that is not an instruction start of `decode_elf`'s sweep). Under these, the tracer's memory faults are exactly J6.3's masks
  and the window bound. Outside them, the call is unsatisfiable while the tracer may complete it: a completeness
  restriction that J5.5/J5.6 list.
- **Claim** (under the premises). The site's binary-jolt rows have a satisfying assignment from σ iff the tracer's
  `INLINE::trace` completes from σ, and then both reach the same x1..x31 and the same RAM. `INLINE::trace` runs
  Jolt's host advice builder (which reads its inputs and may panic), then Jolt's rows with that advice. For the four SDK-checked kinds of J11.6
  the claim holds except for the call's stored words, which are the prover's (D1-D4), and except D5, where the
  tracer aborts on an off-curve P-256 point while the rows are satisfiable.
- Cells 40..127 are not architectural (J2.1), and RAM changes only through M_k's SD rows.

The proof composes three lemmas.

- **Lemma J11.R (rows).** For every row ρ of J_k outside R1 and R3, and every register state, τ(ρ) does one of:
  - writes Jolt's value to ρ's rd (table T1, case by case against the cited `exec`);
  - for LD and SD, accesses the same doubleword with the same value;
  - is unsatisfiable exactly where `exec` panics. Alignment faults go through the RV64IMAC protocol's `mem_misaligned`, which Jolt
    mode makes unsatisfiable (J5.5). Region faults go through J6.3's masks, which equal the tracer's MMU faults (J6)
    under the premises above.

  An R3 group gives the same rd for every 4-aligned ea and is unsatisfiable otherwise. Assertion rows are J12.2's
  lemma. Advice rows constrain nothing (J12.1).
- **Lemma J11.Z (zero reads).** Under Jolt's invariant (R2), x[c] = 0 at the entry of J_k for every inline cell c, so
  replacing an unwritten read by x0 changes no value. Under P5J and P-I3, no row of M_k reads a cell 32..127 before
  writing it, so M_k's result does not depend on those cells at entry. Leftovers from earlier sequences are
  harmless, and R1 may drop the resets.
- **Lemma J11.S (sequence).** By induction over J_k's rows, with J11.R and J11.Z: for every choice of the advice
  words, M_k without R4 and R5 runs iff **Jolt's rows** run with those advice words (no assertion fails, no memory
  row faults), and then both write the same register values and the same RAM. This compares rows with rows under
  supplied advice. The reference is the tracer's call, which first runs the host advice builder. R5's guard loads
  and the GLV check's loads of k read exactly the input doublewords that the builder reads, so they fail exactly when
  the builder panics on a bad pointer. With them, M_k matches the tracer's call.
  - **Jolt's rows alone are relational** in the advice: the tracer's result (its advice is the host function
    `build_advice`) is one of possibly several.
  - For the hash and integer kinds there is no advice, so the relation is a function and equals the tracer.
  - For the strict kinds, J12.4's lemma shows that R4's blocks admit exactly the tracer's advice, and are
    unsatisfiable exactly when the tracer's advice builder panics.

**Abort classes.** Where the tracer panics during an inline, the site is unsatisfiable:

| Tracer panic during an inline | binary-jolt |
|---|---|
| a pointer not 8-aligned (4 for an LW group): `floor_access` / MMU assert | the memory row is unsatisfiable (alignment, J5.5) |
| an access outside the tracer's memory (MMU error) | the memory row fails the region check (J6.3) or the window bound (J3.3) |
| a failed `VirtualAssertEQ` / `VirtualAssertLTE` | the assertion row is taken (J12.2) |
| secp256k1 / P-256 advice: quotient overflow, inversion of 0 | R4's blocks (J12.4) |
| secp256k1 / P-256 DIV: dividend ≥ m (`VirtualAssertEQ` fails on the honest advice) | R4's blocks (J12.4) |
| an advice-only kind's host function cannot read an input (bad pointer) | R5's guard load, or the GLV check's load of k, is unsatisfiable |
| P256_FAKE_GLV_ADV's host function: the point is not on the curve (`Affine::new`) | **not refuted**: deviation D5 (J11.6) |
| an unregistered key | non-live row (J11.1) |

**Honest prover.** The advice words are the tracer's: Jolt's `build_advice` at the pin. J2's `inlines::effect`
reproduces them, in Jolt's order (`Effect::advice`), for the 14 kinds it implements (tested by the differential
above). The implementation computes them for the other kinds with advice rows (the P-256 kinds and the four
SDK-checked kinds: Jolt's host functions at the pin), and the GLV check's own advice (J11.6: β1, ρ1, β2, ρ2);
BIGINT256_MUL and the NTT kinds have no advice rows.

## J11.6 Advice-only kinds

Five templates only store advice words: `VirtualAdvice`, then `SD` to rs3, with no load and no check. Jolt's rows
therefore admit any stored words, while the tracer stores one specific output, computed by a host function from
memory the rows never read. They are handled as follows:
1. **SECP256K1_GLVR_ADV** gets an **exact pinning check** (below). Its sites are exact:
   Lemma J11.S with the tracer's words.
2. **GRUMPKIN_DIVQ_ADV, GRUMPKIN_DIVR_ADV, GRUMPKIN_GLVR_ADV, P256_FAKE_GLV_ADV** are provable as pure advice rows
   (Jolt's template plus R5's guard loads). They rely on the guest SDK's checks after each call, which end in
   `spoil_proof` (a hard constraint, J12.2). This is an accepted, documented deviation from the strict tracer contract:
   it is the one deviation of J2.2, listed exactly below.

**SECP256K1_GLVR_ADV: the pinning check** (`tools/jolt-inlines/jolt-rows/src/glv.rs`; 1,039 rows per call against
Jolt's 13). Jolt's host function (`jolt:jolt-inlines/secp256k1/src/glv.rs` `decompose_scalar`; J2's
`inlines::secp256k1::glv_decompose`) stores (sign(k1), |k1| low, |k1| high, sign(k2), |k2| low, |k2| high), where:
- k' = k mod n;
- β_c = div + [2·rem > n] for k'·c = div·n + rem, which equals ⌊(2k'c + n - 1)/(2n)⌋, for c ∈ {A1, B1};
- k1 = k' - β1·A1 - β2·A2 and k2 = β1·B1 - β2·A1, with sign word 1 iff the value is negative.

The sequence M is Jolt's 12 rows (R1), with these additions:
1. 4 `LD` rows of k from rs1 at the start, before the template's stores (rs3 may alias rs1, J11.2). A k the tracer
   cannot read is then unsatisfiable, as the tracer's host function panics there;
2. after each of the template's six `SD rs3, x48, 8i`, a copy `ADDI x(49+i), x48, 0` of the stored word;
3. k' = k - n·[k ≥ n] (a borrow-chain comparison with n, a mask and a 4-limb subtraction);
4. 16 `ADVICE` rows: β1 and β2 (3 limbs each), ρ1 and ρ2 (5 limbs each);
5. for each c: (2c)·k' + (n - 1) = (2n)·β_c + ρ_c as 8-limb integers, each side computed column by column with every
   carry counted (as J12.4's template), and ρ_c < 2n (a 5-limb comparison and an assertion row). The two conditions
   force β_c = ⌊(2k'c + n - 1)/(2n)⌋;
6. k1 = k' - β1·A1 - β2·A2 and k2 = β1·B1 - β2·A1 mod 2^320, which is exact because every value is below 2^260. Each
   must equal (-1)^s·m for its stored sign word s and magnitude m (an XOR with -s, then + s, compared limb by limb),
   with s ∈ {0, 1} (`BGEU s, imm = 2 → SINK`) and s = 1 ⇒ m ≠ 0 (Jolt's zero has sign 0).

The check uses cells 49..127 and only the RV64IMAC protocol's row kinds and J11.4/J12 modes. P5J holds (`jolt-rows
translate` checks it). **The sequence's rows are normative data**: `tools/jolt-inlines/data/glv-check.json` (schema
`j3-glv-check/v1`: M_k's 1,039 rows over x10, x11, x12 in `templates.json`'s row fields, as binary-jolt rows, each with
its origin: the Jolt template row it translates, or null for a row this section adds; file SHA-256
`198ca16ef8216c8333585cf169254652c9829a4777529b2d7648bf97bf0a454f`, `rows_sha256`
`4d63f7bf7c789be998f41a778d51eef3b3b3887562ec2bee9a8bce6201cff53a`), emitted by `jolt-rows glv-check` from
`glv.rs`. The steps above are commentary on that data, as J11.2's prose
is on the templates. **Lemma (GLV).** Steps 3 and 5 force k' and β1, β2 to be Jolt's; step 6 then forces the six words to be Jolt's
encoding of Jolt's k1, k2; step 1 makes the call unsatisfiable exactly where the tracer's host function cannot read k.
That function has no other abort.

*Evidence* (300 calls): the tracer's 294 completed calls match in lockstep with the tracer's words, and its 6 aborts
(bad rs1) are unsatisfiable. All 1,379 alternative words are rejected, while Jolt's rows alone accept every one: 795
other GLV-lattice points with magnitudes < 2^128, 78 negative zeros, 294 sign words of 2, and 212 cases of β1 - 1
with ρ1 + 2n. Every one of 2,000 random k has such lattice alternatives (3.0 on average), so the SDK's check alone
(sign words and ±k1 ± λ·k2 ≡ k mod n, `secp256k1/src/sdk.rs:760-781`) never pins the tracer's words.

**The four SDK-checked kinds: where the proved execution can differ from the tracer's.** At a call of one of these
kinds, every register and every RAM word other than the call's stored words is the tracer's. A pointer the tracer
cannot read is unsatisfiable (R5). The stored words W can differ from the tracer's words W_T exactly as follows:

| # | Kind | Proved W | Tracer W_T | Through the guest SDK |
|---|---|---|---|---|
| D1 | GRUMPKIN_DIVQ_ADV, DIVR_ADV (c: 4 words, Montgomery limbs) | any 4 words | (b⁻¹·a) in the field, or 0 when b = 0 (`grumpkin/src/sequence_builder.rs` `GrumpkinDivAdv::advice`) | `div_assume_nonzero` (`grumpkin/src/sdk.rs:324-347`) accepts c iff c < modulus and b·c = a in the field, so W = W_T **except when a = b = 0**: there every canonical c is accepted, while the tracer stores 0. `div` spoils on b = 0 first. |
| D3 | GRUMPKIN_GLVR_ADV (6 words, as secp256k1's) | any 6 words | Jolt's GLV decomposition of k (`grumpkin/src/glv.rs`) | sign words ∈ {0, 1}, canonical magnitude limbs, ±k1 ± λ·k2 ≡ k (`grumpkin/src/sdk.rs:539-565`). **Every other GLV-lattice point** with magnitudes < 2^128 is accepted, and so is a negative zero. |
| D4 | P256_FAKE_GLV_ADV (14 words: R.x, R.y, a, sign(a), b, sign(b)) | any 14 words | R = s·P (canonical affine coordinates) and Jolt's half-GCD (a, b) with b·s ≡ a mod n (`p256/src/sequence_builder.rs` `FakeGlvAdvBuilder::advice`, `p256/src/fake_glv.rs`) | `verify_ecdsa_inner` (`p256/src/sdk.rs:844-940`; its only caller is `ecdsa_verify`) checks R canonical and on the curve, b ≠ 0, b·u ≡ a mod n and a·P - b·R = O. So R = W_T's R, but **(a, b) can be any solution with \|a\|, \|b\| < 2^128**: always (-a, -b), and other short vectors of the lattice {(a, b) : a ≡ b·u}. |
| D5 | P256_FAKE_GLV_ADV | any 14 words | none: the tracer aborts when the point P read from rs2 is not on the curve (`ark_secp256r1::Affine::new` asserts) | `ecdsa_verify` checks Q on the curve (and canonical) before the call, and G is on the curve, so through the SDK this case never arises. |
| D6 | GRUMPKIN_DIVQ_ADV, DIVR_ADV with a raw divisor b = k·m, k ≥ 1 (the Montgomery limbs rs2 points at are a nonzero multiple of the modulus) | any 4 words | none: the tracer **does not terminate**: the advice builder inverts `Fq::new_unchecked(b)`, whose representation is not zero, and its binary inversion halves v = 0 forever (`grumpkin/src/sequence_builder.rs` `GrumpkinDivAdv::advice`); J2 refuses the run at once with `Invalid::NonTerminating` (`inlines/bignum.rs` `inverse`) | unreachable through the SDK's constructors, arithmetic and deserialization, which give canonical limbs (`from_u64_arr` and ark-ff's deserializer go through `from_bigint`, `grumpkin/src/sdk.rs:257-261`); reachable by wrapping a non-canonical arkworks element (`Fp::new_unchecked`, or its public representation) in `GrumpkinField::new` (`sdk.rs:249`) and calling `div`, whose zero test compares the representation (`sdk.rs:353-358`), or `div_assume_nonzero`; and by a hand-written call (D2). Where the SDK's check runs after the call (`sdk.rs:324-347`), it accepts exactly a = 0 (all four limbs of the dividend zero) with any canonical c, and spoils for every other a: arkworks' Montgomery product of b = k·m with a canonical c is exactly 0 (every intermediate of the CIOS is a multiple of m at most k·m < 2^256, the last one is < 2m), and the check compares limbs. |
| D2 | all four | any words | W_T | a guest that executes the inline word **without** the SDK's check afterwards can prove any stored words |

The SDK's checks are hard: a failing check reaches `spoil_proof`, a hard constraint (J12.2). So for a guest whose
field elements and points come from the SDK's own constructors, arithmetic and deserialization, the proved run
differs from the tracer's only at D1, D3 and D4, and then only in those words (D5 is unreachable through
`ecdsa_verify`; D6 needs a non-canonical arkworks element wrapped by `GrumpkinField::new`, or a hand-written call). What the guest
relies on still holds: an accepted DIV result satisfies b·c = a (the quotient, except at 0/0), and accepted GLV or
fake-GLV words are a valid decomposition, so the scalar multiplication they feed gives the same point.
J2.2 ("The one deviation"), J14 Π6 and J18 state the same.

*Evidence* (300 calls per kind). With R5's guard loads, the tracer's aborts on bad pointers are unsatisfiable for all
four kinds. Honest calls match the tracer in lockstep: 294 per grumpkin kind (random and edge operands), and 265
P-256 calls with valid scalars and curve points (ark-secp256r1 at the pin's arkworks). D5 shows on 29 calls with
random, off-curve words: the tracer aborts and the rows are satisfiable.

## J11.7 Cost

Rows per call: table T0 (Jolt's rows and binary-jolt's, per kind). A run's binary-jolt cycle count is its instruction
count minus its inline calls plus the binary-jolt rows of those calls: each call's one instruction row becomes its
template's rows.

## J11.8 Evidence and tests

`tools/jolt-inlines/` has its own Cargo workspace, with path dependencies on a read-only Jolt checkout at the
pin.
- `jolt-rows dump data/templates.json`: J_k for the 27 kinds (rows, SHA-256, kind histograms).
- `jolt-rows check`:
  - Jolt's fixture hashes (108/108);
  - the substitution property S1 on 512 operand triples per kind (13,824 triples), and S2's shape for r3 = x0;
  - register discipline: writes only x0 and 40..127; reads only x0, the operands and 40..127;
  - unwritten reads: temps 40..47, none; inline cells, R2's list (BLAKE3_KEYED64 x60, x61).
- `jolt-rows translate N`:
  - builds M_k by R and τ (`src/translate.rs`, an independent implementation of T1 and of binary-jolt's row
    semantics), and checks P5J and P-I5 on it;
  - runs N random calls per kind on Jolt's tracer (`INLINE::trace`, fresh emulator) and on the interpreter, in
    lockstep. The calls cover operand aliasing, overlapping pointers, misaligned and out-of-range pointers, NTT
    parameter tables, and secp256k1 / P-256 edge operands (0, 1, m - 2, m - 1, m, m + 1, 2^256 - m - 1 + δ,
    2^256 - 1) as well as random values;
  - after the binary-jolt rows of each Jolt row, Jolt's written register must match. At the end x1..x31, RAM and the
    ordered RAM writes must match, and every advice word must be consumed;
  - the interpreter starts with random junk in cells 32..127 (Lemma J11.Z);
  - a call the tracer aborts must be unsatisfiable;
  - for the strict kinds it also runs J12.4's relational attacks.

  Results at 300 calls per kind (`data/translate.json`): 8,100 calls. 7,411 complete on the tracer and match in
  lockstep (SECP256K1_GLVR_ADV with its pinning check; P-256 fake-GLV calls on valid scalars and curve points). 689
  abort on the tracer, and every one is unsatisfiable except the 29 P-256 fake-GLV calls on an off-curve point
  (deviation D5, accepted). The strict kinds face 1,380 relational attacks: Jolt's rows accept 1,259, and the strict
  blocks reject all 1,380 (J12.4). The GLV check rejects all 1,379 alternative words (J11.6).
- `sites.py`: the table-row census of J11.2.

Test obligations for the implementation (collected in J16):
- every kind proved against the tracer on the translate corpus;
- the adversarial witnesses of J12.6;
- a site with r3 = x0 of an rs3-reading kind, an unregistered key and a 0x2B key are each unsatisfiable;
- the table builder refuses templates that break P-I1..P-I6 and P-X;
- the R1/R2 cases: BLAKE3_KEYED64 proves the tracer's result with junk in x60 and x61 at entry.

## J11.9 Open questions (part C, for J15)

1. **Advice-only kinds: decided** (J11.6). Pinning checks for the four SDK-checked kinds remain
   possible later (rough sizes: grumpkin DIV 300-500 rows, the GLVs as secp256k1's, P-256 (a, b) 200-400 rows; R
   needs a scalar multiplication), if a guest's correctness ever depends on more than the SDK's checks.
2. **A shared pool for inline sequences** (J11.2): revisit if a program's inline sites alone would push its table
   across a power of two.
3. **`VirtualXORROTL1` in one row**: a mode wv = rx ⊕ rv1 with rv2 routed to xa would save 120 rows per Keccak call
   (+2.7% → -1.2% against Jolt). It would use the last free mode_guard column. Not worth it while Keccak is due for a
   precompile (J12.5).
4. **A machine check of the strict templates' identity** (J12.4's carry argument): for instance an SMT check over
   bit-vectors of the twelve templates, as `jolt:z3-verifier` does for Jolt's built-in virtual sequences (it does not
   cover the registered inlines).
