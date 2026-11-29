# J12. Virtual rows and 0x5B customs

Part C. Interfaces: C's modes in the registry ([the Jolt spec](../jolt.md) J3.5), cells J3.1, templates J3.2,
J11 (inline sequences use every row defined here). The contract is J2's (bit-exact with Jolt's tracer at the pin),
with the strict rule: nothing the tracer aborts on, and no outcome the tracer never produces, is provable.

**The 0x5B guest instructions.** The tracer decodes them at `jolt:tracer/src/instruction/mod.rs:1339-1374`; J2 runs
them in `jolt_eei::ext::decode` and `Machine::ext_exec`. Each is a 32-bit word. Its guest row is the entry of a
template (J3.2), with successor pc_A + 4:

| Word (f3, f7) | Jolt | Rows (this section) |
|---|---|---|
| f3 0, f7 0/1/2/3 | AdviceLB / LH / LW / LD rd: the next 1/2/4/8 tape bytes, sign-extended | J12.1: ADVICE, then SLLI + SRAI (3 rows; LD: 1 row) |
| f3 0, f7 5 | VirtualRev8W rd, rs1 | J12.3: 1 row (shift kind 7, s = 32) |
| f3 1 (B format) | VirtualAssertEQ rs1, rs2, imm: imm = 0 `check_advice` (panic), imm ≠ 0 `spoil_proof` (warning) | J12.2: 1 assertion row, unsatisfiable on unequal registers for every imm (`spoil_proof` is a hard constraint) |
| f3 2, rd = 0 | VirtualHostIO | J12.3: 1 no-op row |
| any other | decode failure | refused at admission at a sweep start (J5.3, J5.5: `decode_elf` refuses the ELF); a non-live row elsewhere, e.g. inside a 32-bit instruction (J3.2 item 1) |

**Premise P-V** (table builder, on every row of an instance of a J12 template; J11's P-I5 does not apply to them):
a row writes only x0 or the instruction's rd (AdviceL{B,H,W,D}: `ADVICE rd`, then `SLLI rd`, `SRAI rd`; VirtualRev8W:
rd), and reads only x0, the instruction's register fields and registers the template wrote earlier. Assertion rows
and HostIO write nothing. No J12 row names a cell in 32..127.

## J12.1 Advice rows

**Mode ADVICE** (J11.4 item 4, which also fixes the row's fields): rd receives a 64-bit value the circuit does not constrain. There is no `wv.mode`
row, so `we` = 1 and the register Twist writes whatever the prover's increment gives. It is used in two places,
each time with Jolt's own constraints around it.

1. **Inline advice** (`VirtualAdvice`, table T1 in J11.3). Jolt's row is unconstrained as well (`jolt-riscv`
   `instructions/virt/advice.rs`: circuit flags `Advice`, `WriteLookupOutputToRD`), so the rows of a template admit
   any advice words. Which words make a sequence satisfiable is the template's business: J12.4 pins them for the
   strict kinds, J11.6 rules on the advice-only kinds. The honest prover supplies the tracer's words (J11.5).
2. **Guest advice loads** AdviceLB/LH/LW/LD rd (0x5B, f3 0, f7 = 0, 1, 2, 3; b = 1, 2, 4, 8 bytes). The tracer reads
   the next b bytes of the runtime advice tape (little-endian), advances its read position by b, and writes their
   sign extension to rd. It panics if the tape has fewer than b bytes left (J2 `Machine::ext_exec` `AdviceLoad`,
   `Fault::AdviceTape`). The template is Jolt's own lowering (`jolt:crates/jolt-program/src/expand/memory/shared.rs`
   `expand_advice_load`):
   - b = 8: `ADVICE rd` (1 row);
   - b < 8: `ADVICE rd; SLLI rd, rd, 64 - 8b; SRAI rd, rd, 64 - 8b` (3 rows; Jolt has the same 3 rows);
   - rd = x0: one no-op row, FENCE's (J8.5), as the read moves only the tape position, which no row
     observes (see below).

   So rd ∈ {sext_{8b}(v) : v < 2^{8b}}, exactly the values the tracer can write: the high bits are not free.

**The runtime tape is existential.** It is neither committed nor in the statement. J2.2 item 1 quantifies an initial
tape that is prover-chosen and long enough that no read reaches its end, as in Jolt's proof, which also leaves
`VirtualAdviceLoad` unconstrained (`instructions/virt/advice_load.rs`: the same flags as `VirtualAdvice`). This is
the tracer's semantics, not a relaxation of it. Take any sequence of values v_1, v_2, ... that a run's advice loads
return, at widths b_1, b_2, .... The initial tape made of their bytes in order (then padding) makes the tracer return
exactly those values. Bytes that `VirtualHostIO` appends during the run (J12.3) land after the padding and are never
read. The tape-end panic (`Fault::AdviceTape`) then never happens; J5.5 lists it.

**Honest prover.** The values J2's executor reads from the fixture's tape (`advice_tape.bin`, or the tape a
`compute_advice` pass wrote).

## J12.2 Assertion rows

An **assertion row** is a conditional branch row of the RV64IMAC protocol's circuit whose static `target` is **SINK**, an address below code_base
that fails J9's transfer bound when the branch is taken (J3.2 item 5; J3.5). It writes nothing (mode 0, we = 0), has
no memory access and no trap, and its sequential successor is the next row (the next sequence row, or pc_A + len on a
guest row). The forms are:

| Assertion | Row | Taken (⇒ unsatisfiable) iff |
|---|---|---|
| EQ(a, b): x[a] = x[b] | BNE a, b → SINK (br_eq, br_inv) | x[a] ≠ x[b] |
| LEU(a, b): x[a] ≤ x[b] unsigned | BLTU b, a → SINK (br_lt, sgn = 0) | x[b] < x[a] |
| GEU(a, k): x[a] ≥ k, immediate k | BLTU a, imm = k → SINK (br_lt, use_imm) | x[a] < k |
| LEU(a, k): x[a] ≤ k, immediate k < 2^64 - 1 | BGEU a, imm = k + 1 → SINK (br_lt, br_inv, use_imm) | x[a] ≥ k + 1 |
| EQ(a, k): x[a] = k, immediate | GEU(a, k) then LEU(a, k) (two rows) | x[a] ≠ k |
| NZ(a): x[a] ≠ 0 | BEQ a, x0 → SINK (br_eq) | x[a] = 0 |

LEU(a, 2^64 - 1) holds trivially and compiles to no row. The immediate forms are branch rows with use_imm = 1,
which the RV64IMAC protocol's premise P1 (C2) allows (P1 excludes only br_eq·use_imm). The comparator reads b = imm and computes
lt = [xa < b] with sub = 1, as for BLTU on registers. A uses GEU in LR/SC (J8.3: `BLTU rs1, imm = 2^31, SINK`).

**Lemma J12.A.** On a running cycle that fetches an assertion row:
- the row writes no register and no RAM, and does not trap;
- if the condition is false, next pc = the row's pc4;
- if it is true, the circuit's control bit is 1 and next pc = SINK, which no satisfying assignment admits (J9's
  bound rows).

*Proof:* the branch-row lemma (eei.md "Refinement argument": ctl = jump ⊕ br_inv ⊕ br_eq·eq ⊕ br_lt·lt computes
the branch condition from rv1, rv2 or imm), then the transfer bound. This needs no new constraint, column or site.

**Uses.**
- **Inline templates**: `VirtualAssertEQ` (imm = 0 everywhere) → EQ; `VirtualAssertLTE` → LEU (table T1 in J11.3). The tracer
  panics exactly when the row is taken: `assert_eq!` / `assert!` in `virtual_assert_eq.rs:18`,
  `virtual_assert_lte.rs:18`.
- **Guest `VirtualAssertEQ`** (0x5B f3 1; rs1 = w[19:15], rs2 = w[24:20]; the B-format imm, decoded as
  `jolt_eei::ext::decode` does, is not read by the row): one EQ row with imm 0, for **every** imm, so `check_advice`
  and `spoil_proof` sites have the same row.
  - imm = 0 (`check_advice`): the tracer panics on unequal registers, and the row is unsatisfiable. Bit-exact.
  - imm ≠ 0 (`spoil_proof`, e.g. imm = 2 from `.insn b 0x5B, 1, …, . + 2`): the tracer only warns and continues
    (`virtual_assert_eq.rs:24-31`, J2's `spoiled` flag), while the row is unsatisfiable. **Decision:**
    `spoil_proof` is a hard constraint, so a run that spoils is not provable (J5.5 item 3). Jolt's prover cannot
    prove it either: its R1CS asserts rs1 = rs2 whatever the imm, the "constraint 0 = 1" of
    `jolt:jolt-platform/src/spoil.rs`. In guest code compiled with the SDK, every `VirtualAssertEQ` is a `spoil_proof`
    site, and none fires on an honest run (J2 census). The same
    decision covers the SDK's re-checks after the SDK-checked advice-only inlines (J11.6, the accepted deviation).

## J12.3 VirtualRev8W and VirtualHostIO

- **VirtualRev8W** rd, rs1 (0x5B f3 0 f7 5; also 16 rows in the SHA-256 templates): rd = rev8w(x[rs1]), each 32-bit
  half byte-reversed (`virtual_rev8w.rs:18`, J2 `rev8w`). It is one row: shift-Router kind 7 with s = 32 (J11.4 item
  2), mode SHIFT, use_imm = 1, imm = 32. It never panics.
- **VirtualHostIO** (0x5B f3 2, rd = 0): one no-op row, FENCE's (J8.5), whatever the word's other
  bits: mode 0, no memory access. The tracer's effects are host-only:
  - an advice write (x10 = the advice-write call id) appends the guest bytes [x11, x11 + x12) to the runtime tape
    when they are host-readable, and otherwise ignores the call (J2 `Machine::advice_write`);
  - cycle markers and prints.

  None of these effects is architectural. A run may read back bytes it appended (an advice write, then AdviceL*): it is still provable, because the tape is
  existential (J12.1). For every run, the initial tape made of the values its advice loads return gives the same
  values, whatever their origin, and the appended bytes land after that tape's padding, where no load reads them.
  HostIO
  never panics, so the no-op row is bit-exact. f3 2 with rd ≠ 0 is a decode failure: refused at admission at a sweep start (J5.3, J5.5), a non-live row elsewhere.

## J12.4 secp256k1 and P-256: strict semantics

**Contract.** For the 12 modular kinds (class "strict" in J11.1's table T0: secp256k1 and P-256, base field "Q" and
scalar field "R"), the modulus m is one of four primes, each > 2^255:

| Kinds | m |
|---|---|
| SECP256K1_*Q | p = 2^256 - 2^32 - 977 |
| SECP256K1_*R | n = 0xFFFF…FFFE BAAEDCE6 AF48A03B BFD25E8C D0364141 |
| P256_*Q | p = 0xFFFFFFFF 00000001 00000000 00000000 00000000 FFFFFFFF FFFFFFFF FFFFFFFF |
| P256_*R | n = 0xFFFFFFFF 00000000 FFFFFFFF FFFFFFFF BCE6FAAD A7179E84 F3B9CAC2 FC632551 |

a, b are the raw 256-bit little-endian words at rs1, rs2, and c is stored at rs3. The tracer computes the advice with
the shared host functions `mulq_quotient_advice` and `mulq_division_advice` (`jolt-inlines/sdk`; secp256k1 and P-256
call them with their moduli). J2's `inlines::secp256k1::{mul, div}` is the executable semantics for secp256k1; P-256
is the same with its moduli. The semantics:
- **MUL / SQUARE** (b := a): c = a·b mod m. Abort iff ⌊a·b/m⌋ ≥ 2^256 (the quotient advice does not fit).
- **DIV**: abort iff b ≡ 0 mod m (0/0 included: the inversion panics), or a ≥ m (the honest advice fails Jolt's
  `VirtualAssertEQ`). Otherwise c = a·b^(-1) mod m.

The outputs are canonical (c < m). The divisor may be unreduced.

**Jolt's rows alone are relational.** The template checks a·b + w·(2^256 - m) = 2^256·w + c (MUL) or
c·b + w·(2^256 - m) = 2^256·w + a (DIV) as 512-bit integers, with the quotient w (and, for DIV, c) as advice:
`jolt:jolt-inlines/secp256k1/src/sequence_builder.rs:56-68` and `p256/src/sequence_builder.rs`. With 0 ≤ c, w < 2^256
this admits:
- for MUL, c + m whenever c + m < 2^256 (with w - 1), and, when ⌊ab/m⌋ = 2^256 with a small remainder, w = 2^256 - 1
  with a non-canonical c on a call the tracer aborts;
- for DIV, a dividend ≥ m (with w = (c·b - a)/m), any c when b = 0 = a or b = m with a = 0, and c + m.

`jolt-rows translate` builds these advice words (the "relational attacks") on 1,380 of its calls. **Jolt's rows
accept 1,259 of them**; the 121 others are quotient-overflow attempts that Jolt's rows also reject.

**R4: the strict blocks.** They use the cells s0..s6 = 120..126 (inline cells, J3.1), which no strict kind's template
names (P-I7 below). M = m's four little-endian limbs.

- **LT256(x, M)**, unsatisfiable unless x < m, for x in four cells (17 rows; borrow-chain comparison, high limb
  decides):
  ```
  SLTU  s0, x0, imm=M0                 # bw = [x0 < M0]
  for i = 1, 2, 3:
    SLTU s1, xi, imm=Mi                # lt = [xi < Mi]
    XOR  s2, xi, imm=Mi
    SLTU s2, s2, imm=1                 # eq = [xi = Mi]
    AND  s2, s2, s0
    OR   s0, s1, s2                    # bw = lt | (eq & bw)
  NZ(s0)                               # J12.2: BEQ s0, x0 -> SINK
  ```
- **NZM(y, M)**, unsatisfiable if y = 0 or y = m (12 rows): `OR s0, y0, y1; OR s0, s0, y2; OR s0, s0, y3; NZ(s0);
  XOR s0, y0, imm=M0; then for i = 1..3: XOR s1, yi, imm=Mi; OR s0, s0, s1; NZ(s0)`.
- **MUL / SQUARE** (+21 rows). After each of the template's four result stores `SD rs3, r, 8i`, insert `ADDI
  s(3+i), r, 0` (copy limb i of c). At the end, append LT256(s3..s6, M). The template stores each limb as it
  computes it, before its last asserts. Any failing assert or block makes the whole run unsatisfiable, so the
  order is immaterial.
- **DIV** (+54 rows). Insert before the template's first store to rs3 (the four result stores come last, after
  every check of Jolt's, `sequence_builder.rs` "WARNING" about rs3 aliasing rs1):
  1. LT256(c, M) on the four registers those stores write (17 rows);
  2. `LD s(3+i), 8i(rs1)` for i = 0..3, then LT256(s3..s6, M) (4 + 17 rows; a < m);
  3. `LD s(3+i), 8i(rs2)` for i = 0..3, then NZM(s3..s6, M) (4 + 12 rows; b ≢ 0).

  The reloads read the doublewords the template already read: nothing is stored in between, the `ld` bit is set, and
  the region check is the same as for Jolt's own loads.

**Premise P-I7** (table builder, checked on the templates J_k before R4 and R5, which deliberately use these
cells): no template of a strict kind names a cell in 120..126 (at the pin they use cells up to 65); the
SECP256K1_GLVR_ADV template and the four SDK-checked templates name no cell in 49..127 (at the pin each names only
48), which the GLV check (J11.6) and R5's guard loads use.

**Why the template enforces the identity exactly.** The complement p' = 2^256 - m has these limbs (little-endian):

| m | p' |
|---|---|
| secp256k1 p | (2^32 + 977, 0, 0, 0) |
| secp256k1 n | (0x402DA1732FC9BEBF, 0x4551231950B75FC4, 1, 0) |
| P-256 p | (1, 0xFFFFFFFF00000000, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFE) |
| P-256 n | (0x0C46353D039CDAAF, 0x4319055258E8617B, 0, 0xFFFFFFFF) |

The template computes the 512-bit left-hand side column by column (`secp256k1/src/sequence_builder.rs`,
`p256/src/sequence_builder.rs`: `mac_low`, `mac_high`, `m2ac_*`; a limb of p' equal to 1 is an `ADD` of the w limb).
Four facts make the rows hold iff the identity holds as integers:
- **Columns 0 to 6.** Column k is summed into one 64-bit register r[k mod 2]. Every addition's carry is counted by
  an `SLTU` into r[(k+1) mod 2], which then starts column k + 1. The count is at most the number of additions in a
  column (< 40), so it never wraps.
- **Column 7** (the top word). Its register starts with column 6's count (< 40), then adds the high halves of the
  column-6 products: hi(a3·b3) and, for P-256 only, hi(w3·p'3). Products w_i·p'_j with i + j = 6 exist only for
  i = j = 3, and p'3 = 0 for secp256k1.
  - For P-256, the template adds hi(w3·p'3) without a wrap check (`p256/src/sequence_builder.rs:509-520`). It cannot
    wrap: p'3 ≤ 2^32 - 1 (0xFFFFFFFE for p, 0xFFFFFFFF for n), so hi(w3·p'3) < 2^32, and the register stays below
    2^32 + 40.
  - The last addition, of hi(a3·b3), is checked not to wrap (`VirtualAssertLTE aux, r1`).

  So column 7's register equals the true integer sum of the column, which is then below 2^64, and nothing lies above
  bit 511.
- **The limbs.** Columns 0..3 are c's limbs (stored, or compared with a's for DIV). Columns 4..7 are asserted equal to
  w's limbs (`VirtualAssertEQ`).

The evidence agrees: on honest calls the rows compute the tracer's values, and the attacks built from the identity
are accepted exactly where the identity allows a 4-limb w.

**Lemma J12.S (strictness).** For each strict kind, under J11.5's premises (the call's accesses avoid J5.5's and
J5.6's restrictions):
1. some choice of the advice words satisfies M_k iff the tracer completes the call;
2. every choice that satisfies M_k stores the tracer's c.

*Proof.* By J11.S and the four facts above, a choice of advice satisfies the template's rows iff the 512-bit identity
holds, with c and w the advised 4-limb values.
- *MUL/SQUARE.* Let the advice satisfy M_k. Then a·b = w·m + c and LT256 gives 0 ≤ c < m, so c = ab mod m (the
  tracer's c) and w = ⌊ab/m⌋. Such a w fits in 4 limbs iff ⌊ab/m⌋ < 2^256, which is exactly when the tracer's quotient
  advice does not overflow, i.e. when the tracer completes; the tracer's own (w, c) then satisfies every block.
- *DIV.* Let the advice satisfy M_k. NZM gives b ∉ {0, m}. Since b < 2^256 < 2m, b ≢ 0 (mod m), and b is invertible
  (m is prime). LT256(a) and LT256(c) give a, c < m. With c·b = w·m + a, this forces c = a·b^(-1) mod m (the tracer's
  c) and w = (c·b - a)/m, which is < 2^256 because c·b < m·2^256. Such advice therefore exists iff b ≢ 0 and a < m,
  which is exactly when the tracer completes, and then the tracer's own (c, w) satisfies every block.

**Evidence** (`jolt-rows translate 300`, `data/translate.json`): 3,600 calls on the 12 strict kinds.
- 3,013 complete on the tracer and match in lockstep; 587 abort on the tracer and are unsatisfiable.
- All 1,380 relational attacks (977 non-canonical c + m, 141 dividends ≥ m, 134 divisors ≡ 0, 128 quotient
  overflows) are rejected by the strict blocks; Jolt's rows alone accept 1,259 of them.

**SECP256K1_GLVR_ADV**: the exact pinning check of J11.6.

**Cost.** +21 rows per MUL/SQUARE call, +54 per DIV call (table T0), on templates of 167 to 277 rows per call.

**Not selected: relational semantics.** Take the template without R4, and leave
canonicity, the divisor and the dividend to the guest SDK's re-checks (`is_fq_non_canonical` → `spoil_proof`, a hard
constraint, J12.2). That saves the rows above. But every SDK-free call would then be able to prove results the tracer never
writes, and a call the tracer aborts, which the strict contract forbids.

## J12.5 Hooks for precompiles

A later precompile component will replace the sequence of some inline kinds (BLAKE2b and secp256k1 first, then
Keccak; SHA-256 and the other kinds stay sequences). This spec fixes what such a replacement must keep, so
that it changes neither the statement nor A's or B's parts:
- **H1 (route).** The program key (J4) has no route field: every kind in S_J is a sequence. The spec version
  that adds the first precompile adds to the program key a list of (key, component version) that replaces J11's
  sequence for those keys. The verifier derives it from the program, as the inline set.
- **H2 (memory linkage).** A precompiled site keeps its template's memory rows as CPU rows: the loads of its inputs
  and the stores of its outputs, with the same addresses, order and `ld`/`store` bits. RAM Twist and the region check
  (J6.3) then see the call exactly as today, and the call's RAM effect stays in the time-ordered trace. The component's I/O is tied to the values of those
  rows by an argument the precompile's specification defines; it needs a W bit marking the I/O rows, which B adds
  then.
- **H3 (committed data).** The component's witness goes in G's spare region at a declared per-proof length (J3.4 row
  "precompile witnesses", B's budget, J10). There is no slot of its own unless G's budget overflows.
- **H4 (semantics).** A component implements the kind's semantics exactly as J11/J12 do: the tracer's function,
  aborts unsatisfiable, canonical outputs (J12.4's lemma is its acceptance criterion). The J11 sequence stays the
  differential reference. A secp256k1 precompile must state the strict conditions (c < m, a < m and b ∉ {0, m}
  for DIV, quotient overflow) in its relation.
- **H5 (Fiat-Shamir).** Each component brings its own sites and ledger rows, accounted when it is added. There is
  none yet.
- **H6 (GPU).** Components are per-call data-parallel: the GPU-friendly path for the hash kinds, whose sequences
  run one row per cycle.

## J12.6 Tests

Evidence in `tools/jolt-inlines/` (J11.8). Test obligations (collected in J16):
- **Assertion rows:** unequal operands (EQ, register and immediate forms) and x[b] < x[a] (LEU) are unsatisfiable,
  equal ones prove. An EQ row is unsatisfiable on unequal registers with imm = 0 and with imm = 2 (`spoil_proof`) in
  guest code. A forged witness that takes the branch to SINK and continues at pc4 is rejected.
- **ADVICE rows:** an AdviceLW whose rd has a high bit that is not the sign extension is rejected; any 32-bit value
  sign-extended proves.
- **Strict blocks:** for each strict kind, the four attack classes of J12.4 are rejected by the verifier. A witness
  that skips a strict row (its rows are in the table, so Shout rejects a different PC) is rejected. A DIV with
  b = m, a = 0 is unsatisfiable, and so is 0/0.
- **REV8W and HostIO:** a run that executes REV8W (each of its rows checked against J2's `rev8w`) proves; a HostIO advice
  write proves, and so does a run that appends with HostIO and then reads the appended bytes with AdviceL* (the
  honest prover's tape holds the values the run reads, J12.1; the test corpus runs J2's guests `advice` and
  `x-advice-io-end`).
- **Decode:** 0x5B words outside the table above, and HostIO with rd ≠ 0: at a sweep start the ELF is refused at
  admission (`decode_elf`, J5.3); off the sweep (the test word inside a 32-bit instruction) the row is non-live.

## J12.7 Rows for J18 (part C)

Format and levels as J18. Status of every row: *spec*.

| Item | Level | binary-jolt (kind 1) | Jolt at the pin | Reason | Soundness / security | Evidence |
|---|---|---|---|---|---|---|
| Inline set | same semantics | the 27 inlines Jolt's crates register (S_J), each by its key | the inlines linked into the tracer / prover | bit-exact with the tracer (J2); generality | an unregistered key is a non-live row, as the tracer panics | J11.1 T0 |
| Inline registry of the reference tracer | differs (completeness, wider) | the reference is the pin's tracer with Jolt's all-inlines registry (all 27 registrations linked, as `jolt-inlines/fixtures` links them; profile `RV64IMAC_JOLT_ALL_INLINES`) | registration is link-time: a host that links fewer crates (e.g. six: sha2, keccak256, blake2, blake3, bigint, secp256k1) panics at an unlinked key ("No inline registered") | one fixed reference set, independent of the host build | none: the sequence is the tracer's effect with the crate linked; a run that such a host aborts at an unlinked key is provable here | J11.1 |
| Unregistered inline word in code that never runs | differs (completeness, wider) | the program is admitted: the word's slot is a non-live row (J11.1 dispatch: a key outside S_J, every 0x2B key included), so a run that never executes it is provable and a run that executes it is unsatisfiable | the prover's preprocessing expands every instruction of the `decode_elf` sweep (`build_jolt_program_with_inline_provider` → `expand_program_with_provider`, `jolt:crates/jolt-program/src/execution/mod.rs:48-50`, `expand/mod.rs:299`), and the inline provider refuses a key it has no registration for (`jolt:tracer/src/instruction/inline.rs:113` `lookup_inline`: `ExpansionError::UnsupportedInstruction`), so Jolt refuses the whole program even when the word is dead code; its tracer panics only when it executes the word | the code table is total over the sweep (J9.2); only executing the word matters, as for the tracer | none: executing the word is unsatisfiable, as the tracer panics there; the wider set is programs Jolt refuses at preprocessing | J11.1; tests (J16): an unregistered and a 0x2B key give non-live rows, a program with such a word in dead code is admitted and proved (J5) |
| Inline execution | bit-exact (architectural) | per-site sequences built from Jolt's own templates by a row translation (resets dropped, unwritten inline cells read x0, LW group as one row) | per-site expansion in the bytecode | inlines as sequences first, precompiles later (J12.5); helper rows (J11.4) | Lemmas J11.R, J11.Z, J11.S | J11.2-J11.5; `jolt-rows check`, `translate` (8,100 calls, lockstep) |
| Inline rows per call | differs (cost) | Jolt's rows - resets, +1 per `VirtualXORROTL1`, -2 per LW group, + strict rows (T0): e.g. BLAKE2b 1,027 vs 1,067, Keccak 3,204 vs 3,121, SECP256K1_DIVQ 232 vs 194 | T0 Jolt rows | binary-field row kinds; strict semantics | none | J11.1 T0, J11.7 |
| Helper rows | differs (mechanism) | modes ANDN and ADVICE, shift-Router kinds ROTR and ROTRW/REV8W, W bit `xr` (xor-rotate); no committed bit, no FS site | one lookup table per virtual instruction | binary-jolt's Routers are linear over GF(2) | the shift Router's lemma is tensor-parametric | J11.4 |
| Inline reset rows | differs | dropped; P5J | appended after every inline | dead rows under P5J | Lemma J11.Z | J11.3 R1, R2 |
| secp256k1 / P-256 MUL, SQUARE, DIV | differs (stronger) | canonical results; quotient overflow, divisor ≡ 0 (0/0 included) and dividend ≥ m unsatisfiable (strict blocks, +21 / +54 rows) | relational: non-canonical results, dividends ≥ m and zero divisors are provable with crafted advice; the SDK re-checks and spoils | strict tracer semantics (J12.4) | Lemma J12.S | J12.4; 1,380 attacks, Jolt's rows accept 1,259, all rejected |
| SECP256K1_GLVR_ADV | differs (stronger) | the tracer's six words exactly: an in-sequence pinning check recomputes Jolt's GLV decomposition (1,039 rows per call) | relational: any six words, checked by the guest SDK (other lattice points and negative zeros pass) | strict tracer semantics: the exact pinning check (J11.6) | Lemma (GLV), J11.6 | J11.6; 294 calls exact, 1,379 alternatives rejected |
| Grumpkin and P-256 advice-only inlines: rows | differs (stronger on pointers) | Jolt's pure-advice rows plus guard loads of the inputs (a bad pointer is unsatisfiable, as the tracer's host function panics) | Jolt's pure-advice rows | the SDK's checks are accepted (J2.2) | the one deviation of J2.2 | J11.6 R5 |
| Deviation D1: GRUMPKIN_DIVQ/DIVR_ADV at a = b = 0 through `div_assume_nonzero` | differs (accepted deviation) | any canonical c | the tracer stores 0 | the SDK accepts every canonical c there | the stored words only | J11.6 |
| Deviation D3: GRUMPKIN_GLVR_ADV | differs (accepted deviation) | any GLV-lattice alternative with magnitudes < 2^128, or a negative zero | Jolt's decomposition | the SDK checks the recomposition only | the stored words only; the scalar multiplication is the same | J11.6 |
| Deviation D4: P256_FAKE_GLV_ADV's (a, b) | differs (accepted deviation) | any (a, b) with b·u ≡ a, b ≠ 0, \|a\|, \|b\| < 2^128 (always (-a, -b) too); R is pinned by the SDK's MSM | Jolt's half-GCD (a, b) | the SDK checks the relation, not the half-GCD output | the stored words only | J11.6 |
| Deviation D5: P256_FAKE_GLV_ADV on an off-curve point | differs (accepted deviation) | provable with any words | the tracer aborts (`Affine::new`) | `ecdsa_verify` checks the point first, so it never arises through the SDK | a call outside the SDK | J11.6 |
| Deviation D2: the four kinds without the SDK's check | differs (accepted deviation) | any stored words | the host function's words | a guest that skips the SDK's check | the stored words only | J11.6 |
| Assertions (`VirtualAssertEQ`, `VirtualAssertLTE`) | same semantics | branch rows to an unsatisfiable target; register and immediate forms | R1CS / lookup rows | no new row kind | Lemma J12.A | J12.2 |
| `spoil_proof` (`VirtualAssertEQ` imm ≠ 0) | same semantics as Jolt's prover (the tracer warns and continues) | unsatisfiable on unequal registers | unsatisfiable (constraint 0 = 1) | `spoil_proof` is a hard constraint (J12.2) | Lemma J12.A | J12.2 |
| AdviceLB/LH/LW/LD | same semantics | ADVICE then SLLI/SRAI (Jolt's lowering): rd is the sign extension of 1, 2, 4 or 8 free bytes; the tape is existential | `VirtualAdviceLoad` (unconstrained) then SLLI/SRAI | — | J12.1 | J12.1 |
| VirtualRev8W | bit-exact | one row (shift kind 7, s = 32) | one row | — | — | J12.3 |
| VirtualHostIO | bit-exact | no-op row; host effects (tape appends, markers, prints) not architectural | no-op row | — | none: a run that reads back bytes it appended is provable with the existential tape of J12.1 | J12.3 |
| Precompiles | not yet supported | hooks H1-H6 only (memory rows kept, G's spare region, strict semantics) | — (Jolt has none) | inlines as sequences first, precompiles later | — | J12.5 |
