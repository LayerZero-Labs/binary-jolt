# The M extension (RV64M)

Status: research prototype, not admitted. This document specifies the M extension of the base execution argument: the
RISC-V M instructions, proved on a separate **M table**. It amends [README.md](README.md), [eei.md](eei.md) and
[fiat-shamir.md](fiat-shamir.md); a section it does not change is unchanged. The product relation of the M table is
specified in [BitZ for the M table](bitz.md) (its section M9′, cited here as M9). The M extension is a layer of both
the RV64IMAC protocol ([rv64imac.md](rv64imac.md)) and the Jolt-compatible parameter set ([jolt.md](jolt.md));
the counts of the CPU side stated here are the RV64IMAC protocol's (232 committed bits per cycle).

"R x.y" is a README section, "E" is eei.md, "F" is fiat-shamir.md. The sections of this document are numbered
M1 … M15; where they become README sections the number is given.

## M0. Overview

The M extension adds the RISC-V M extension (13 instructions, 64-bit and W forms) to the EEI. Multiplication and
division are proved on a separate **M table** of n_m = 2^ℓ rows; the CPU row gains no committed bit. The table below
describes an image that contains M operations; M15 says what changes for a smaller operation set and for an image
without M operations.

| Item | With the M extension | Where |
| --- | --- | --- |
| ISA | RV64IM: 13 M operations; an M word is legal | M1, E |
| ROM W bits | new field `mop` (16 bits, one-hot M operation) in the block rom3 | M2 |
| CPU circuit | one more F2 row (`m.cover`); `mode_guard` has 13 used columns; `we` reads `mop`; new virtual column `mcov` | M3 |
| M table | 2^ℓ rows, 416 committed bits per row, 2^11-column witness z_M, its own Spartan (M-Spartan), two definition layers (DL-M1, DL-M2) | M4–M6 |
| Router | shift, load, store, plus the **M Router** (M-table rows read their CPU cycle τ(j)), which also proves **coverage** | M7, M8 |
| Product relation | a·b = 2^64·hi + lo on the M table's words, by fpcheck and BitZ | M9 |
| Product trees | over the n cycle variables, plus **Trees M** over the ℓ M-row variables (bits τ): one tree | M10 |
| G | the CPU components, 416·2^ℓ bits of M components and PI; n_G = n + 8 + [ℓ ≥ n − 4] + [ℓ = n] variables | M12 |
| Parameters | (n, L, ℓ, P): P the image's operation set; L_MIN = 8 ≤ ℓ ≤ n if P ≠ 0, ℓ = 0 if P = 0 | M12, M15 |
| ROM specialization | P (the OR of `mop` over the image) is public; the M circuit C_M(n, P) deletes the cases of absent operations; P = 0 runs no M stage; P is bound into the M-circuit digest and the parameter set | M15 |

The security target, the exclusions and the "no end-to-end concrete claim" of R 1 cover the ISA extension M.

## M1. EEI: RV64IM

The EEI with the M extension is the EEI of E with the M extension of the RISC-V unprivileged ISA, version 20240411,
chapter "M Extension for Integer Multiplication and Division" (The RISC-V Instruction Set Manual, Volume I:
Unprivileged ISA, version 20240411).
Everything else in E is unchanged: the code image, bounded RAM, faults and their priority, and the successful
completion.

**Decoding.** A word is an M word iff its opcode is OP (0x33) or OP-32 (0x3b), funct7 = 0000001, and, for OP-32,
funct3 ∈ {0, 4, 5, 6, 7}. OP-32 with funct7 = 1 and funct3 ∈ {1, 2, 3} stays an illegal word (cause 2). This is
`MOp::decode` (`crates/magnetar/src/zkvm/rom.rs`).

**Semantics.** Let x = reg[rs1], y = reg[rs2] (64-bit words), x_s, y_s their two's-complement readings, and
sext32(v) the sign extension of bit 31 of v. An M instruction writes rd (no write if rd = x0), accesses no memory,
cannot trap, and continues at pc + 4 (a successor outside the code image is unsatisfiable, E bound 1).

| op | rd |
| --- | --- |
| MUL | (x·y) mod 2^64 |
| MULH | ⌊x_s·y_s / 2^64⌋ mod 2^64 (high word of the signed 128-bit product) |
| MULHSU | ⌊x_s·y / 2^64⌋ mod 2^64 |
| MULHU | ⌊x·y / 2^64⌋ |
| MULW | sext32((x·y) mod 2^32) |
| DIV | y = 0: 2^64 − 1; x_s = −2^63 ∧ y_s = −1: 2^63; else trunc(x_s / y_s) mod 2^64 |
| DIVU | y = 0: 2^64 − 1; else ⌊x / y⌋ |
| REM | y = 0: x; x_s = −2^63 ∧ y_s = −1: 0; else x_s − y_s·trunc(x_s / y_s) mod 2^64 (sign of x_s, or 0) |
| REMU | y = 0: x; else x mod y |
| DIVW, REMW | the DIV/REM rules on x′ = sext32(x), y′ = sext32(y) with 32-bit overflow (x′ = −2^31, y′ = −1: DIVW gives sext32(2^31) = −2^31, REMW gives 0), result sext32 of the low word |
| DIVUW, REMUW | the DIVU/REMU rules on x′ = x mod 2^32, y′ = y mod 2^32, result sext32 of the low word (y′ = 0: DIVUW gives 2^64 − 1, REMUW gives sext32(x)) |

trunc rounds toward zero. The reference semantics is `MOp::eval`. `crates/magnetar/tests/rv64m.rs` tested it against
an independent i128/u128 oracle and against the **operand vectors** of the 6,656 riscv-arch-test rv64i/M cases (suite
revision `a7c99303`; the arch-test sources carry operands, not reference results, so the expected value of each case
came from the oracle). That harness, with its `MAGNETAR_REQUIRE_ACT=1` switch (M14), was removed with the raw
RV64IMAC proof path. Now `random_programs_match_the_tracer_at_every_boundary` (`crates/magnetar/tests/j4x_exec.rs`)
runs the executor, which computes an M row's result with `MOp::eval`, in lockstep with Jolt's tracer on random RV64IM
programs whose instruction pool includes all 13 operations, and compares the registers at every instruction boundary.

An M word never traps: the ROM compiler emits the M row of M2 for it, and the prover accepts images with M words.

## M2. ROM schema

**New W field.** `rom_w_fields` gains `mop` (16 bits), the block rom3: W bits 196..211 in the RV64IMAC protocol (rv64imac.md C3).
Bit f of `mop` is the one-hot indicator of M operation f in this order:

| f | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13–15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op | MUL | MULH | MULHSU | MULHU | MULW | DIV | DIVU | REM | REMU | DIVW | DIVUW | REMW | REMUW | zero |
| `MOp` discriminant | 0 | 1 | 2 | 3 | 8 | 4 | 5 | 6 | 7 | 9 | 10 | 11 | 12 | — |

**The `mop` order is not the `MOp` order.** `MOp` declares Mul, Mulh, Mulhsu, Mulhu, Div, Divu, Rem, Remu, Mulw, Divw,
Divuw, Remw, Remuw, so bits 4–8 differ. The one mapping between the two is the table above, which the implementation
holds as `rom::MOP_BITS = [0, 1, 2, 3, 5, 6, 7, 8, 4, 9, 10, 11, 12]` (indexed by the `MOp` discriminant, value f) and
its inverse `MOp::MOP_ORDER`. `op as usize` must never be used as a `mop` bit: with it, DIV would set bit 4, the
circuit would read MULW, and since the verifier builds the same mislabeled ROM, a proof of `div` returning
sext32(x·y) would be accepted.

The other W fields keep their positions. The `mop` bits form an unpadded column group, the z block **virtual.rom3**
(f ∈ {0,1}^4, 16 columns); column f is `mop` bit f. Columns 13..15 are zero in every row.

**The M row.** For an M word with operation op at pc, the one-cycle row is:
- live = 1, last = 1, strap = 0, scause = 0, ebreak = 0;
- **ra1 = rs2, ra2 = rs1** (the ports are swapped: rv1 reads rs2 and rv2 reads rs1), wd = rd;
- **use_imm = 1, imm = 2^64 − 1**, sub = 0, sgn = 0;
- jump = jalr = br_eq = br_lt = br_inv = tmis = mem = store = m1 = m2 = m3 = 0;
- mode = 0 (all 12 bits); pc4 = pc + 4, target = 0;
- mop = e_op (bit op set) if rd ≠ 0, and mop = 0 if rd = 0;
- Router selectors q_kind = q_ld = q_st = 0.

With these fields the CPU adder computes rv1 + (2^64 − 1) = y − 1 on every M cycle (M3), which the M table uses for
its comparator and its zero test. An M word with rd = x0 compiles to a row with mop = 0 and mode = 0: it writes
nothing and continues at pc + 4, which is its RISC-V meaning.

**Premise P2 (M rows), stated per word class.** For every row of the code table, including illegal words and the zero
padding word:
1. *every row:* at most one bit of `mop` is set, and bits 13..15 are 0;
2. *a non-M word* (every word that `MOp::decode` rejects, including the reserved OP-32 encodings, illegal words
   and the padding word) keeps its row without the M extension, with mop = 0;
3. *an M word with rd ≠ x0* compiles to the M row above with mop = e_op, the bit of its decoded operation in the
   table above;
4. *an M word with rd = x0* compiles to the M row above with mop = 0 (mode = 0, so it writes nothing and continues
   at pc + 4, its RISC-V meaning; it never traps).

The M row is exact field by field: live = last = use_imm = 1, imm = 2^64 − 1, ra1 = rs2, ra2 = rs1, wd = rd,
strap = sub = sgn = br_eq = 0, every control and memory flag 0, scause = 0, mode = 0, pc4 = pc + 4, target = 0,
q_kind = q_ld = q_st = 0. (Reading "if mop = 0, the row is the row without the M extension" literally would give
`mul x0, x1, x2` the static-trap row of an illegal word and make every program that executes it unprovable.)

**Enforcement.** On raw images `Rom::new` checked P2 on every row and panicked on a violating row (`rom::check_p2`:
a non-M row compared with the row the compiler emits without the M extension, an M row field by field with its
decoded operation); both were removed with raw-image execution. In Jolt the table builder checks P2J on every row
and refuses a violating table with a typed error (`table::premises::check`: `mop` one-hot over the 13 operations
or 0, bits 13..15 clear; [J9.2](jolt/J9-program.md)), and a guest M word's row is `rom::m_row` by construction
(`rom::jolt_row`). P1 (E) still holds on M rows (br_eq = 0). Like P1, P2 is a property of the public ROM compiler,
and the verifier's table is the table builder's (`TableJ::build_with`, run by key generation in both modes: in
full-program mode the verifier is given that table, its provenance the obligation of the party that runs or trusts key
generation; in committed mode the verifier has none, Premise K; J9.3), so P2 holds on every accepted run by
construction.

## M3. CPU circuit changes

The CPU generator (`tools/protocol/cpu/datapath_rv64imac.py`) has these M-specific places:

1. **ROM block.** rom3 is read as `rom.mop` (16 bits, `code_shout`). z: virtual.rom3 at base 976 (size 16).
2. **Write enable.** The committed product `c0.we` is we = n·(⊕_{k<12} rom.mode[k] ⊕ ⊕_{f<13} rom.mop[f]). It is one
   F2 row and one committed column (D.rest3 in the RV64IMAC protocol).
3. **M guard.** virtual.mode_guard (width 16) has 13 used columns: columns 0..11 are n·rom.mode[k], and column 12 is
   g_m := n·(⊕_{f<13} rom.mop[f]). g_m = 1 exactly on a normal cycle of an M instruction with rd ≠ x0.
4. **No CPU result for M.** There is no `wv.mode` row for g_m. On an M cycle every `wv.mode.*` guard is 0, so the
   CPU rows leave wv free; the M table binds it (M7). `reg.wv_zero_without_write` is unchanged.
5. **Coverage port.** A virtual column `mcov` (block virtual.mcov, base 992, size 1, owner `m_coverage`), and the F2
   row
   - `m.cover`: g_m·(1 ⊕ mcov) = 0.

   Its owner (M8) defines mcov(t) = ⊕_{j} [τ(j) = t], the parity of the number of M-table rows pointing at cycle t.
6. **The adder on M cycles (no change to the rows).** On an M row, xa = (1 ⊕ br_eq)·rv1 = y, b = imm = 2^64 − 1
   (use_imm = 1, P1), sub = sgn = 0, so the committed carries satisfy carry[0] = 0 and
   carry[i+1] = y_i ∨ carry[i]: **carry[k] = [y mod 2^k ≠ 0]** for k = 1..64, and the sum is s = y − 1 mod 2^64,
   s_k = y_k ⊕ 1 ⊕ carry[k]. The M table reads these carries (block D.rest0) through the M Router.

The CPU circuit's counts with these places are the RV64IMAC protocol's (rv64imac.md C3: 232 committed bits per
cycle).

**Downstream CPU changes** (consequences of the above, normative):
- Spartan (R 5.1): two more Z_b values (rom3, mcov), in ascending base. rom3 goes to Shout, mcov to the M Router
  (coverage, M8).
- DL-C (R 5.10.4): mode_guard column 12 reads rom3, so S holds virtual.rom3 (z 976..991, 16 values) after the
  committed sources; the κ sites are κ_7 (rom0, 3 grinding bits), then κ_4 (rom3, **3 grinding bits**). κ_4 is the
  layer's last κ, so its squeeze run also holds Shout's γ (loss 4 + 1 = 5) and it grinds ⌈log2 5⌉ = 3, by the rule of
  R 5.10.2 step 5 as amended in M10 item 3 (with ⌈log2 lw⌉ = 2 bits that run would have rate 5·2^-130 = 2^-127.68).
  Output claims add rom3 at (κ_4 ‖ r′) → Shout. This holds for every image, including P = 0 (M15).
- Shout (R 5.8): rom3 is a fourth ROM column group (16 columns). The claim list is, in pool order: rom0, rom1,
  rom2, rom3 (Spartan); Q_kind (shift Router), Q_ld (load Router); Q_st (store Router); rom0 (DL-A, DL-B); rom3
  (M Router, M7, which runs inside DL-B, M11, and whose outputs follow DL-B's); rom0 (DL-C); rom3 (DL-C). 12 claims
  (11 for P = 0: no M Router).
- Register Twist (R 5.6): it also reduces the M Router's wv claim at DL-B's point (M7); the Router's rv1 and rv2 are
  DL-B's own claims there. For P = 0 it has no M Router claim.
- Mosaic (R 7.2): the list gains the M claims (M11). Its sumcheck has n_G rounds (M12).

## M4. The M table: rows, witness and committed components

**Rows.** For an image with P ≠ 0 (M15) the M table has n_m = 2^ℓ rows j ∈ {0,1}^ℓ (little-endian),
L_MIN ≤ ℓ ≤ n with **L_MIN = 8** (`mtable::L_MIN`: the bit-sliced kernels work on 64-row chunks and M-Spartan
needs 2^8 rows). The security analysis covers every 1 ≤ ℓ ≤ n, so the floor is an implementation choice with no
security effect. Each row is an **M row** (it points at an M cycle) or a **padding row**. The honest prover uses one
row per cycle with g_m = 1, in cycle order, and points every padding row at cycle T − 1 (halted, whose ROM row has
mop = 0). ℓ is a parameter (M12): the prover uses the least ℓ ≥ L_MIN with 2^ℓ ≥ #{t : g_m(t) = 1}. ℓ = n holds
more than T/2 M cycles at the same n: it takes N = 2^(n+3) carriers here, the carriers that padding to n + 1 with
ℓ = n would need (M12), and halves the CPU part. An image with P = 0 has no M table (ℓ = 0, M15).

**Witness z_M.** Each row has a witness z_M of 2^11 columns in aligned blocks, like z (R 2). Router blocks are
virtual, owned by the M Router (M7). DL-M1 and DL-M2 blocks are virtual-defined (M5). Committed blocks are the M
components of G. Columns outside every block are 0.

| Block | Base | Size (used) | Kind, owner | Column f |
| --- | ---: | ---: | --- | --- |
| x | 0 | 64 | Router | x_f = bit f of rs1's value = rv2(τ(j), f) |
| y | 64 | 64 | Router | y_f = bit f of rs2's value = rv1(τ(j), f) |
| w | 128 | 64 | Router | w_f = wv(τ(j), f), the value written to rd |
| cc | 192 | 64 | Router | cc_f = D.rest0(τ(j), f) = carry[f+1] of the CPU adder at τ(j) |
| Q | 256 | 64 | committed `M.Q` | quotient (divisions); the unused product half (multiplications) |
| R | 320 | 64 | committed `M.R` | remainder (divisions); 0 otherwise |
| C1 | 384 | 64 | committed `M.C1` | f < 63: c1_{f+1}; f = 63: z_R |
| C2 | 448 | 64 | committed `M.C2` | f < 63: c2_{f+1}; f = 63: ov |
| C3 | 512 | 64 | committed `M.C3` | c3_{f+1} |
| C4 | 576 | 64 | committed `M.C4` | c4_{f+1} |
| a | 640 | 64 | DL-M2 | the product relation's first operand |
| b | 704 | 64 | DL-M2 | the product relation's second operand (y′) |
| lo | 768 | 64 | DL-M2 | low product word |
| E | 832 | 64 | DL-M2 | base word of the high-word chain |
| p | 896 | 64 | DL-M1 | s_a·b |
| pp | 960 | 64 | DL-M1 | (s_y64 ⊕ s_yW)·a |
| hi | 1024 | 64 | DL-M1 | high product word |
| yn | 1088 | 64 | DL-M1 | comparator operand ¬Ŷ |
| T | 1152 | 32 (n) | committed `M.T` | τ_f = bit f of the row's cycle index τ(j), f < n; 0 for f ≥ n |
| k | 1184 | 16 (13) | Router | k_f = rom3(τ(j), f) = mop bit f |
| sg | 1200 | 8 (5) | DL-M2 | s_a, s_y64, s_yW, s_x, nzd (columns 0..4) |
| const | 1208 | 1 | const | 1 |

**Committed bits per M row: 416** (M.Q, M.R, M.C1, M.C2, M.C3, M.C4: 64 each; M.T: 32). The seven M components are
full blocks. The columns of M.T at f ≥ n are committed and constrained to 0 (`m.tau_zero`). (This is the RV64IMAC
protocol's layout; the frontend of `specs/binary-jolt/jolt/` commits R and C1..C4 on a 2^ℓ_g-row prefix of the single table, J10.2.)

**Notation.** c1_0 = c2_0 = c3_0 = 0; c4_0 := s_x; carry_0 := 0 and carry_k := cc_{k−1} for k = 1..64. Sums of
`mop` columns have names. On an M row exactly one k_f is 1 (P2, M7); on a padding row all are 0.

| Name | Sum | Operations |
| --- | --- | --- |
| mul | k0 ⊕ k1 ⊕ k2 ⊕ k3 ⊕ k4 | all multiplications |
| mul64 | k0 ⊕ k1 ⊕ k2 ⊕ k3 | MUL, MULH, MULHSU, MULHU |
| mh | k1 ⊕ k2 ⊕ k3 | MULH, MULHSU, MULHU |
| mhs | k1 ⊕ k2 | MULH, MULHSU |
| d64 | k5 ⊕ k6 ⊕ k7 ⊕ k8 | DIV, DIVU, REM, REMU |
| dW | k9 ⊕ k10 ⊕ k11 ⊕ k12 | DIVW, DIVUW, REMW, REMUW |
| dv | d64 ⊕ dW | all divisions |
| sd64 | k5 ⊕ k7 | DIV, REM |
| sdW | k9 ⊕ k11 | DIVW, REMW |
| sd | sd64 ⊕ sdW | signed divisions |
| ud | k6 ⊕ k8 ⊕ k10 ⊕ k12 | unsigned divisions |
| nW | mul64 ⊕ d64 | 64-bit operations |

## M5. M definitions (virtual-defined M blocks)

Every definition is a degree-2 polynomial with F2 coefficients in the select form of R 5.10.1. Guards are `mop`
sums (Router columns k), sg columns, or `const`. "f < 32" and "f ≥ 32" split a 64-column block. The tables below
give each column's definition. Several blocks use different guards for f < 32 and f ≥ 32 (a, b, lo, yn), and the
five sg columns each have their own guards, so the column-wise tables are not in broadcast form. **The normative
form is the normalized one** in "Normalized guard lists" below: one guard list per block, shared by every column,
with an empty source where a column does not use a guard. It is the same polynomial for every column, so the
definition layer's degree (3), its source set S and every loss are those of the column-wise form. The emitter
(`tools/protocol/m/mtable.py`) writes exactly these lists, and the ROM specialization (M15) operates on them.

**DL-M2 blocks** (sources: Router blocks and committed components only):

| Column | Definition |
| --- | --- |
| a_f, f < 32 | dv·Q_f ⊕ mul·x_f |
| a_f, f ≥ 32 | dv·Q_f ⊕ mul64·x_f |
| b_f, f < 32 | (mul ⊕ dv)·y_f |
| b_f, f ≥ 32 | nW·y_f ⊕ sdW·y_31 |
| lo_f, f < 32 | k0·w_f ⊕ k4·w_f ⊕ mh·Q_f ⊕ dv·(x_f ⊕ R_f ⊕ c3_f) |
| lo_f, f ≥ 32 | k0·w_f ⊕ k4·Q_f ⊕ mh·Q_f ⊕ dv·(R_f ⊕ c3_f) ⊕ d64·x_f ⊕ sdW·x_31 |
| E_f, every f | mh·w_f ⊕ k0·Q_f ⊕ sd64·x_63 ⊕ sdW·x_31 ⊕ sd·(R_63 ⊕ c3_63 ⊕ ov) |
| s_a (sg 0) | mhs·x_63 ⊕ sd·Q_63 |
| s_y64 (sg 1) | (k1 ⊕ sd64)·y_63 |
| s_yW (sg 2) | sdW·y_31 |
| s_x (sg 3) | sd64·x_63 ⊕ sdW·x_31 |
| nzd (sg 4) | d64·cc_63 ⊕ dW·cc_31 |

**Meaning on an M row.** Let x′ = x for 64-bit operations, sext32(x) for DIVW and REMW, and x mod 2^32 for DIVUW,
REMUW and (in a) MULW; y′ likewise. Then:
- a = Q for divisions, x′ for multiplications; b = y′.
- lo = w (MUL); (w mod 2^32) + 2^32·⌊Q/2^32⌋ (MULW); Q (MULH, MULHSU, MULHU); x′ ⊕ R ⊕ c3 (divisions: the sum
  bits of lo + R = x′, chain C3 of M6).
- E = w (MULH, MULHSU, MULHU); Q (MUL); 0 (MULW, unsigned divisions); (lo_63 ⊕ ov)·(2^64 − 1) for signed
  divisions (x′_63 ⊕ R_63 ⊕ c3_63 is lo_63 there).
- s_a and s_y64 ⊕ s_yW are the sign bits of a and of b where the operation reads them as signed, else 0
  (MULH: x_63, y_63; MULHSU: x_63, 0; signed divisions: Q_63, y′_63). s_x is the sign bit of x′ on signed
  divisions, else 0.
- nzd = [y′ ≠ 0] on divisions (carry[64] = [y ≠ 0], carry[32] = [y mod 2^32 ≠ 0], M3 item 6), else 0.

**DL-M1 blocks** (sources: DL-M2 blocks, Router blocks, committed components):

| Column | Definition |
| --- | --- |
| p_f | s_a·b_f (product) |
| pp_f | (s_y64 ⊕ s_yW)·a_f (product) |
| hi_f | select(s_a: b_f; s_y64 ⊕ s_yW: a_f; const: E_f ⊕ c1_f ⊕ c2_f) = p_f ⊕ pp_f ⊕ E_f ⊕ c1_f ⊕ c2_f |
| yn_f, f < 32 | d64·(y_f ⊕ carry_f) ⊕ dW·(y_f ⊕ carry_f) ⊕ s_y64·carry_f ⊕ s_yW·carry_f |
| yn_f, f ≥ 32 | d64·(y_f ⊕ carry_f) ⊕ dW·carry_32 ⊕ s_y64·carry_f |

On a division row, yn = ¬Ŷ, where Ŷ := 2^64 − 1 if y′ = 0, and otherwise
- **Ŷ := y′ − 1, with y′ read as an unsigned word, on unsigned divisions** (ud rows: DIVU, REMU, DIVUW, REMUW);
- **Ŷ := |y′_s| − 1 on signed divisions** (sd rows: DIV, REM, DIVW, REMW), y′_s the two's-complement reading.

The two agree when y′_s > 0. They differ for an unsigned divisor at or above 2^63: for DIVU with y = 2^63 + 1,
Ŷ = 2^63, not |y′_s| − 1 = 2^63 − 2. In bits: Ŷ = y′ − 1 has bits y_f ⊕ 1 ⊕ carry_f for f < 32, and above bit 31 the
bits y_f ⊕ 1 ⊕ carry_f (64-bit forms) or 1 ⊕ carry_32 (W forms, y′ < 2^32); for y′_s < 0, Ŷ = ¬y′ (s_y64 or s_yW
cancels the carry term); for y′ = 0 every carry is 0 and yn = 0.

**Normalized guard lists (normative).** Each block has one guard list, shared by all its columns; the entries
are the sources of the corresponding guard (0 = empty source). c1_f, c2_f, c3_f, carry_f are the shifted chain
reads of M4 (c_0 = 0), ov = C2 column 63, and `const` is the constant column.

| Block | Guard list | Sources, f < 32 | Sources, f ≥ 32 |
| --- | --- | --- | --- |
| a | (dv, mul, mul64) | (Q_f, x_f, 0) | (Q_f, 0, x_f) |
| b | (mul ⊕ dv, nW, sdW) | (y_f, 0, 0) | (0, y_f, y_31) |
| lo | (k0, k4, mh, dv, d64, sdW) | (w_f, w_f, Q_f, x_f ⊕ R_f ⊕ c3_f, 0, 0) | (w_f, Q_f, Q_f, R_f ⊕ c3_f, x_f, x_31) |
| E | (mh, k0, sd64, sdW, sd) | (w_f, Q_f, x_63, x_31, R_63 ⊕ c3_63 ⊕ ov) | the same |
| sg | (mhs, sd, k1 ⊕ sd64, sdW, sd64, d64, dW) | s_a: (x_63, Q_63, 0, 0, 0, 0, 0); s_y64: (0, 0, y_63, 0, 0, 0, 0); s_yW: (0, 0, 0, y_31, 0, 0, 0); s_x: (0, 0, 0, x_31, x_63, 0, 0); nzd: (0, 0, 0, 0, 0, cc_63, cc_31) | — |
| p | (s_a) | (b_f) | the same |
| pp | (s_y64 ⊕ s_yW) | (a_f) | the same |
| hi | (s_a, s_y64 ⊕ s_yW, const) | (b_f, a_f, E_f ⊕ c1_f ⊕ c2_f) | the same |
| yn | (d64, dW, s_y64, s_yW) | (y_f ⊕ carry_f, y_f ⊕ carry_f, carry_f, carry_f) | (y_f ⊕ carry_f, carry_32, carry_f, 0) |

No guard list sums to {const}, so the optional select rewrite of R 5.10.2 never applies to an M block.

**Padding rows.** If k = 0, every definition is 0 except hi = c1 ⊕ c2, and the rows `m.c1`, `m.c2` force
c1 = c2 = 0 (E = p = pp = 0). So a = b = lo = hi = 0 and the product relation holds. Padding rows are inert,
whatever τ(j) they hold.

## M6. M-Spartan and the M rows

**Relations.** R2_M is over F2 with 254 rows, padded to 2^8; R128_M is over K with 14 rows, padded to 2^4. Each
row is (⊕A)·(⊕B) = (⊕C) on the columns of z_M, as in R 2. A K row packs a 64-bit equality g·(u ⊕ v) = 0 as
g·Σ_{f<64} X^f·(u_f ⊕ v_f) = 0. The X^f (f < 64) are F2-independent, so the row holds iff every bit equality does.

**R2_M (F2 rows).**

| Label | Rows | Row |
| --- | --- | --- |
| `m.c1[f]` | f = 0..62 | (E_f ⊕ c1_f)·(p_f ⊕ c1_f) = c1_{f+1} ⊕ c1_f |
| `m.c2[f]` | f = 0..62 | (E_f ⊕ p_f ⊕ c1_f ⊕ c2_f)·(pp_f ⊕ c2_f) = c2_{f+1} ⊕ c2_f |
| `m.c3[f]` | f = 0..63 | (lo_f ⊕ c3_f)·(R_f ⊕ c3_f) = c3_{f+1} ⊕ c3_f |
| `m.c4[f]` | f = 0..63 | (R_f ⊕ s_x ⊕ c4_f)·(yn_f ⊕ c4_f) = c4_{f+1} ⊕ c4_f, with c4_0 = s_x |

Each is the CPU's carry form c_{f+1} = maj(u_f, v_f, c_f) (`datapath_rv64imac.py`, steps 1–4). C1 adds u = E and
v = p. C2 adds u = E + p (bit f: E_f ⊕ p_f ⊕ c1_f) and v = pp, so hi = E + p + pp mod 2^64. C3 adds lo and R.
C4 adds A := R ⊕ s_x·(2^64 − 1) and yn with carry-in s_x. The carries out c1_64 and c2_64 are not formed.

**R128_M (K rows, packed).**

| # | Label | Row |
| --- | --- | --- |
| 1 | `m.zr` | z_R·Σ_f X^f R_f = 0 |
| 2 | `m.ov.y` | ov·Σ_f X^f (y_f ⊕ 1) = 0 |
| 3 | `m.ov.x` | ov·Σ_f X^f (x_f ⊕ [f = 63]) = 0 |
| 4 | `m.ov.r` | ov·Σ_f X^f R_f = 0 |
| 5 | `m.ov.op` | ov·(1 ⊕ k5 ⊕ k7) = 0 |
| 6 | `m.div0` | (dv ⊕ nzd)·Σ_f X^f (Q_f ⊕ 1) = 0 |
| 7 | `m.nowrap` | ud·c3_64 = 0 |
| 8 | `m.cmp` | c4_64·(1 ⊕ z_R) = 0 |
| 9 | `m.out.q` | (k5 ⊕ k6)·Σ_f X^f (w_f ⊕ Q_f) = 0 |
| 10 | `m.out.r` | (k7 ⊕ k8)·Σ_f X^f (w_f ⊕ R_f) = 0 |
| 11 | `m.out.qw` | (k9 ⊕ k10)·Σ_f X^f (w_f ⊕ Q_{min(f,31)}) = 0 |
| 12 | `m.out.rw` | (k11 ⊕ k12)·Σ_f X^f (w_f ⊕ R_{min(f,31)}) = 0 |
| 13 | `m.out.mulw` | k4·Σ_{f≥32} X^f (w_f ⊕ w_31) = 0 |
| 14 | `m.tau_zero` | 1·Σ_{n≤f<32} X^f τ_f = 0 |

dv ⊕ nzd equals dv·[y′ = 0] on M rows and 0 on padding rows. Multiplication results need no output row: the
definitions of lo (MUL, MULW) and E (MULH, MULHSU, MULHU) contain w, so the product relation is the output check.

**Arithmetic meaning.** Lemma M (E, "The M table") states and proves: on an M row with Boolean columns, if every
R2_M and R128_M row holds, the product relation a·b = 2^64·hi + lo holds over the integers and cc are the carries of
y + (2^64 − 1), then w = op(x, y) as in M1. Conversely the honest row of every M cycle satisfies every row, with the
honest values of M4 (Q, R the RISC-V quotient and remainder on (x′, y′), or the unused product half in Q; the
carries; z_R = [R = 0]; ov = [DIV or REM with x = 2^63, y = 2^64 − 1]).

**M-Spartan** is R 5.1 with these substitutions: cycles u ∈ {0,1}^n → M rows j ∈ {0,1}^ℓ; R2, R128 → R2_M,
R128_M (8 and 4 row variables); z → z_M (2^11 columns, so 11 inner rounds); the segment split runs over all 22
blocks of M4, const included, in ascending base (as R 5.1 step 9: const's value must be 1 and gives no claim). In
order:
1. τ_M = (τ_j ∈ K^ℓ, τ_2 ∈ K^8, τ_128 ∈ K^4): one site of ℓ + 12 elements.
2. The K-row phase (4 rounds, degree 3); λ_M; the joint phase over j (ℓ rounds, degree 3) with the F2 rows
   unbound; the prover's S_2, a_128, b_128, c_128; the F2-row phase (8 rounds, degree 3) and a_2, b_2, c_2,
   exactly as R 5.1 steps 2–6.
3. ρ_M ∈ K^6, then the inner sumcheck over y ∈ {0,1}^11 (11 rounds, degree 2). The verifier evaluates the sparse
   MLEs of R2_M and R128_M.
4. The Z_b values of the 22 blocks, in ascending base (const's checked to be 1; the other 21 are claims). Routing: M.Q, M.R, M.C1, M.C2, M.C3, M.C4, M.T → Mosaic;
   x, y, w, cc, k → pool (M Router); a, b, lo, E, sg → pool (DL-M2); p, pp, hi, yn → pool (DL-M1).

The soundness argument of R 5.1 ("Soundness of the order") carries over with n → ℓ and (7, 5) → (8, 4).

## M7. The M Router (README 5.13)

The M Router owns the Router blocks of z_M. It proves that M row j holds the values of CPU cycle τ(j):

| M block | CPU source block | Width |
| --- | --- | ---: |
| x | virtual.rv2 (rs1's value, the ports being swapped, M2) | 64 |
| y | virtual.rv1 | 64 |
| w | virtual.wv | 64 |
| cc | committed D.rest0 (carry[1..64]) | 64 |
| k | virtual.rom3 | 16 |

**Relation.** For an M block B with source S(B) and a claim Ṽ_B(ρ ‖ r) = v (ρ ∈ K^{lw}, r ∈ K^ℓ):
v = Σ_{j ∈ {0,1}^ℓ} eq(r, j)·Σ_{t ∈ {0,1}^n} RA(t, j)·Ṽ_{S(B)}(ρ, t), with RA(t, j) = Π_{i<n} (1 + t_i + τ_i(j)) =
eq(t, τ(j)) on Boolean (t, j). τ_i are the committed columns of M.T, so RA(·, j) is one-hot.

**Input.** The stage takes every pool claim on x, y, w, cc and k, in pool order: c_1 … c_m, claim c_i on B_i at
(ρ_i ‖ r_i). With the full operation set, m = 13: the Z_b claims of x, y, w, cc, k (M-Spartan); y, cc, k (DL-M1);
x, y, w, cc, k (DL-M2). Under the ROM specialization the DL-M1 and DL-M2 claims are those of the blocks in their
source sets (M15), so m ∈ {10, 12, 13}; the five M-Spartan claims are always present, so the Router always has the
values of all five source blocks (272 values, step 2). It also takes the one pool claim on virtual.mcov, CPU
Spartan's Z_b c_cov: m̃cov(r_u) = v_c with r_u ∈ K^n (coverage, M8).

**Steps.** These steps run inside DL-B (below, "Inside DL-B").
1. The verifier samples γ ∈ K^(m+1) (one site): γ_1 … γ_m for c_1 … c_m in pool order, then γ_c for c_cov.
2. One sumcheck over t (n rounds, degree 2) proves
   Σ_i γ_i v_i + γ_c v_c = Σ_{t,j} RA(t, j)·W(t, j), W(t, j) = Σ_i γ_i·eq(r_i, j)·Ṽ_{S(B_i)}(ρ_i, t) + γ_c·eq(r_u, t),
   ending at r_t with final claim e_t. At r_t the values ζ_{S,f} = Ṽ_S(f, r_t) for every column f of every source
   block are sent, in ascending CPU z: D.rest0 (z 128..191), rv1 (256..319), rv2 (320..383), wv (384..447), rom3
   (976..991): 272 values (inside DL-B, rv1 and rv2 are DL-B's sent values).
3. **Row weight.** With ζ, e_t = Σ_j RA(r_t, j)·E(j) where
   E(j) = Σ_i γ_i·eq(r_i, j)·Σ_f eq(ρ_i, f)·ζ_{S(B_i),f} + γ_c·eq(r_u, r_t) (the coverage term's row weight is the
   constant γ_c·eq(r_u, r_t)). Grouped by distinct row point r (first occurrence in pool order), E(j) =
   Σ_r C_r·eq(r, j) + γ_c·eq(r_u, r_t) with C_r = Σ_{i: r_i = r} γ_i·Σ_f eq(ρ_i, f)·ζ_{S(B_i),f}; prover and verifier
   both compute it from ζ. Trees M's root layer proves this sum (M10).
4. **κ draws.** The κ sites of DL-B (below): κ_6 compresses the 64-wide blocks, κ_4 the rom3 block (**3 grinding
   bits**: no message follows it, so its squeeze run holds Trees M's first γ, loss 4 + 1 = 5; M13).
5. **Outputs**, in order: D.rest0 at (κ_6 ‖ r_t) with value Σ_f eq(κ_6, f)ζ_{D.rest0,f} → Mosaic; wv at
   (κ_6 ‖ r_t) → pool (register Twist); rom3 at (κ_4 ‖ r_t) → pool (Shout); the **weighted address claim**
   Σ_j E(j)·RA_{r_t}(j) = e_t on the bits τ_0..τ_{n−1} with ρ = r_t and row weight E → Trees M (the only Trees M
   input; its root layer runs with E, M10).

**Inside DL-B.** The Router runs at DL-B's position (M11) and shares DL-B's sumcheck over the cycles:
1. One γ site draws DL-B's 13 coefficients (its pool order), then the Router's m + 1 (step 1).
2. The n rounds prove claim_B + claim_R = Σ_t [f_B(t) + f_R(t)], f_B DL-B's degree-3 summand and f_R the Router's
   degree-2 summand of step 2: each round sends the compressed degree-3 polynomial of the sum (c0, c2, c3; c1 from
   the running claim), grinding as DL-B's rounds (2 bits). Both end at r′_B = r_t.
3. The prover sends DL-B's source values at r′_B (R 5.10.2), then the Router's source blocks DL-B does not send,
   whole, in ascending CPU z: D.rest0, wv, rom3 (144 values; rv1 and rv2 are DL-B sources, so the Router's ζ for
   them is DL-B's sent values).
4. The verifier computes DL-B's final value f_B(r′_B) from DL-B's values as in R 5.10.2, and the Router's t-phase
   final claim is e_t = fin − f_B(r′_B). Step 3's row weight and step 5's outputs follow from ζ and e_t.
5. **κ sites:** DL-B's κ_7 (3 bits) and κ_6 (3 bits), then κ_4 (rom3; last, 3 bits: its run holds Trees M's first
   γ, loss 4 + 1 = 5).
6. **Outputs:** DL-B's claims (R 5.10.2), then the Router's D.rest0 → Mosaic, wv at (κ_6 ‖ r′_B) → register Twist,
   rom3 at (κ_4 ‖ r′_B) → Shout, the weighted address claim → Trees M. The Router's rv1 and rv2 claims are DL-B's
   rv1, rv2 claims (same point, same values) and are not repeated.

**Why it is sound.** The t-phase summand Σ_j RA(t, j)·W(t, j) is multilinear in t twice (RA and Ṽ, or RA and
eq(r_u, ·)), so degree 2. At r_t the t phase's final claim is Σ_p H̃_p(r_t)·Ũ_p(r_t) + H̃_c(r_t)·Ũ_c(r_t) with
H̃_p(r_t) = Σ_j eq(r_p, j)·RA(r_t, j) and Ũ_p(r_t) a fixed linear form in ζ, so it equals Σ_j RA(r_t, j)·E(j) exactly
when ζ is true; Trees M's root layer proves that sum (below). The κ compression is the intersection argument of
R 5.10.2 (one κ per width, all sent values absorbed before κ); for D.rest0, a wrong ζ makes the compressed Mosaic
claim false except on the same κ bad set (Lemma "M layers" of the security analysis).

**Soundness of coverage in the Router.** Let mcov*(t) = Σ_j RA(t, j) for Boolean t: the number of rows j with
τ(j) = t, reduced in K, i.e. its parity (characteristic 2). The virtual column mcov is defined as mcov* (M8), so
c_cov states v_c = Σ_t eq(r_u, t)·mcov*(t) = Σ_{t,j} RA(t, j)·eq(r_u, t), and c_i states
v_i = Σ_j eq(r_i, j)·Σ_t RA(t, j)·Ṽ_{S(B_i)}(ρ_i, t). The claimed sum of step 2 is Σ_i γ_i v_i + γ_c v_c and the
true sum is the same combination of the true values. Each claim and its error term:
- **Batching (γ, one site, loss 1).** If any of the m + 1 claims is false, the difference between claimed and true
  sum is a nonzero linear form in the independent uniform γ ∈ K^(m+1), which vanishes with probability ≤ 1/|K|.
  The coverage claim adds a coefficient, not a loss: the site's loss is 1.
- **t rounds.** The verifier computes the coverage term's U(r_t) = γ_c·eq(r_u, r_t) itself and its row weight is
  the constant of step 3, so no prover value is trusted for it.
- **Final check.** Made by Trees M's root layer (below); the summand γ_c·eq(r_u, r_t) of E is public.
- **Squeeze run.** (DL-B's κ_4, Trees M's first γ) is one run of loss 5 at 3 grinding bits, rate 5·2^-131 ≤ 2^-128.
So a false mcov claim is caught by one batching coefficient, and Lemma C (`m.cover`, M8) reads mcov*, which the
Router certifies.

**Soundness of the row weight in Trees M's root.** The address claim is the weighted sum Σ_j R̃A(r_t, j)·E(j) = e_t.
The tree's root layer proves it by one degree-3 sumcheck Σ_u E(u)·V(0, u)·V(1, u) = e_t (the tree's γ scales both
sides). On Boolean u, V(0, u)·V(1, u) = Π_i (1 + r_{t,i} + τ_i(u)) = RA(r_t, u), so the claimed sum is the t phase's.
Each claim and its error term:
- **Root layer (ℓ rounds, loss 3 each).** Each round's polynomial has degree ≤ 3 (E is multilinear, V(0, ·) and
  V(1, ·) multilinear), so a false claim survives a round with probability ≤ 3/|K|.
- **Final check.** The verifier evaluates Ẽ(r′) = Σ_r C_r·eq(r, r′) + γ_c·eq(r_u, r_t) itself from ζ (E's
  multilinear extension is the same formula) and checks fin = γ·Ẽ(r′)·L·R; L, R are the children claims the next
  layer reduces. ζ was absorbed before every challenge that depends on it.
So the Router–Trees M pair proves the address statement with ℓ rounds; the address claim is a weighted sum whose
weight the verifier computes.

**Soundness of the Router inside DL-B.** Two sumchecks over the same n variables are batched by independent
coefficients: γ draws DL-B's and the Router's coefficients in one site after every input claim of both is absorbed,
so a false claim of either list makes claim_B + claim_R differ from the true sum except with probability ≤ 1/|K|
(loss 1). Each claim and its error term:
- **Joint rounds (n sites, loss 3 each).** The summand f_B + f_R has degree ≤ 3 per variable (f_B degree 3, f_R
  degree 2), so each round's error is ≤ 3/|K|.
- **Split of the final claim.** The verifier computes f_B(r′_B) itself from DL-B's sent values (R 5.10.2's final
  identity) and takes e_t = fin − f_B(r′_B). If DL-B's values are true and fin is the true value of the joint sum's
  final polynomial, e_t is the true f_R(r_t); a false DL-B value is caught by DL-B's κ outputs (R 5.10.2, Lemma
  "M layers"), and a false e_t by Trees M's root (above).
- **Shared values.** The Router's ζ for rv1 and rv2 are DL-B's sent values: one value per column, absorbed before
  every κ, compressed once by κ_6 into the rv1, rv2 claims both stages need. The Router's other values (D.rest0, wv,
  rom3) are absorbed after DL-B's and before the κ sites.
- **κ sites.** κ_6 compresses the 64-wide blocks of both lists at the same point, so one intersection argument covers
  both lists; κ_4 compresses rom3 (loss 4).
- **Squeeze runs.** (DL-B κ_4, Trees M's first γ) is one run, loss 5 at 3 bits. The store stage's fresh point follows
  DL-M2's last κ_4, and Trees M's leaf values precede the register Twist's γ, so neither of those sites shares a run.
So the Router's statement is proved inside DL-B's rounds, and DL-B's statement is unchanged.

**Prover (informative).** H_p(t) = Σ_j eq(r_p, j)·[τ(j) = t] per distinct row point r_p (γ folded into U_p),
plus the coverage pair H_c(t) = Σ_j [τ(j) = t] = mcov*(t) with U_c(t) = γ_c·eq(r_u, t); each is a T-entry table
built in O(n_m) (or streamed per block for a non-decreasing τ); the t phase is then a dense degree-2 sumcheck over
T entries, and the root layer reads E as a dense 2^ℓ table. For a non-decreasing τ the coverage pair needs no
table: after k rounds (challenges ρ), U_c^(k) = γ_c·eq(r_u[..k], ρ)·eq(r_u[k..], ·) is an eq and
H_c^(k)(t') = Σ_{j: τ(j) >> k = t'} eq(ρ, τ(j) mod 2^k) comes from the rows.

## M8. Coverage (README 5.14), in the M Router

**Relation.** mcov(t) = ⊕_{j ∈ {0,1}^ℓ} [τ(j) = t] = Σ_j RA(t, j) for Boolean t (in K), so Spartan's Z_b claim
m̃cov(r_u) = v reads v = Σ_{t,j} RA(t, j)·eq(r_u, t): a Router term whose source is eq(r_u, ·) and whose row weight
is 1.

**Protocol.** There is no coverage stage. The claim is the M Router's last input (M7: its own γ coefficient γ_c,
the pair (mcov, γ_c·eq(r_u, ·)) in the t phase, the constant γ_c·eq(r_u, r_t) in the row weight E, which Trees M's
root layer carries). Its soundness argument is in M7.

**What `m.cover` gives (E, Lemma C).** g_m(t)·(1 ⊕ mcov(t)) = 0 says that every M cycle t is the cycle of an odd,
hence nonzero, number of M-table rows. Cycles with g_m = 0 are unconstrained, so padding rows may point anywhere.

## M9. The product relation (README 5.12)

The M table's words a, b, lo (DL-M2) and hi (DL-M1) satisfy a(j)·b(j) = 2^64·hi(j) + lo(j) over the integers for
every row j. The stage that proves it is specified in [BitZ for the M table](bitz.md), section M9′: fpcheck
design A over F_p reduces the relation to linear claims on the bits of the four words, and BitZ Round 1 proves those
claims. It runs on the frontend transcript after M-Spartan's last message (its Z_b values, stage 5b of M11), and
hands four word claims at **one bit point and one row point** to the pool: ã, b̃, lõ (→ DL-M2) and h̃i (→ DL-M1).

**Booleanity.** The relation needs a, b, lo, hi to be bit columns. They are virtual-defined columns with F2
definitions in bits (E, Lemma B, extended), so they are bits on the extracted table.

## M10. M definition layers and Trees M

**DL-M1 and DL-M2** are broadcast layers (R 5.10.2) over the M rows, with three changes:
1. the summation runs over j ∈ {0,1}^ℓ (ℓ rounds, degree 3) and the claims' row points are in K^ℓ;
2. **committed sources are compressed:** a committed M component (or D.rest0) with a column in S contributes all
   its columns to S; its output is the single Mosaic claim p̃(κ_lw ‖ r′) = Σ_f eq(κ_lw, f)·ζ_{p,f}, and the κ
   sites cover the widths of virtual and committed source blocks alike (one κ per width);
3. **grinding of the κ sites (R 5.10.2 step 5, for every broadcast layer):** every κ_lw site grinds ⌈log2 lw⌉ bits,
   except the layer's **last** κ site, which grinds ⌈log2(lw + 1)⌉ bits: no message follows it, so its squeeze run
   also holds the next stage's batching γ (loss 1). This is ⌈log2 L_run⌉ of the run each site opens where such a γ
   follows; the rule is applied uniformly, so it over-grinds (by at most one bit, conservative) where something is
   absorbed first: DL-M2's last κ before the store stage's fresh point (its nonce, without the row merge) and the
   joint DL-B's last κ_4 before e_p (with a pair table, bitz.md M16). The rule gives
   DL-A and DL-B κ_7: 3, κ_6 (last): 3; DL-C κ_7: 3, κ_4 (last): 3; DL-M1 κ_6: 3, κ_4: 2, κ_3 (last): 2; DL-M2
   κ_6: 3, κ_4 (last): 3. The implementation is `dl::kappa_grinds`.

The table is for the full operation set. Under the ROM specialization the source sets shrink (M15).

| Layer | Input claims (pool order) | S (ascending z_M) | κ sites | Output claims |
| --- | --- | --- | --- | --- |
| DL-M1 (p, pp, hi, yn) | Z_b p, pp, hi, yn; the product relation's hi (5) | y, cc, M.C1, M.C2, a, b, E (64 each), k (16), sg (8): 472 values | κ_6, κ_4, κ_3 | y, cc, k → M Router; M.C1, M.C2 → Mosaic; a, b, E, sg → DL-M2 |
| DL-M2 (a, b, lo, E, sg) | Z_b a, b, lo, E, sg; the product relation's a, b, lo; DL-M1 a, b, E, sg (12) | x, y, w, cc, M.Q, M.R, M.C2, M.C3 (64 each), k (16): 528 values | κ_6, κ_4 | x, y, w, cc, k → M Router; M.Q, M.R, M.C2, M.C3 → Mosaic |

Well-formedness (R 5.10.1) holds: broadcast form (M5), and every source is const, committed, a Router block
(owned by the M Router, which runs later) or, for DL-M1, a DL-M2 block (DL-M2 runs later).

**Trees M (README 5.15)** reduce the address claim on the bits τ of M.T. They are the product trees of R 5.0
with the n cycle variables replaced by the ℓ M-row variables: a layer of a tree with D = 2^d leaves has
(d − l) + ℓ rounds of degree 3, the leaves are 1 + ρ_i + τ̃_i, padding leaves are 1, and the leaf values become
column claims on M.T at (bits_5(i) ‖ ρ″) → Mosaic. Merging (R 5.0) applies unchanged. The input list is
[M Router's address claim]: one group with D = 2^⌈log2 n⌉ and **one tree** (its γ and σ have one element):
D = 32 and 5 layers for 17 ≤ n ≤ 32, D = 16 and 4 layers for 9 ≤ n ≤ 16. Its first γ follows DL-B's κ_4 with no
message in between (M13).

**Weighted root layer.** The Router's address claim is Σ_u E(u)·RA_{r_t}(u) = e_t with the row weight E of M7 step 3
(E(u) = Σ_r C_r·eq(r, u) + c, c = γ_c·eq(r_u, r_t)), not a point value. The root layer (l = d: no index rounds)
proves γ·e_t = Σ_u γ·E(u)·V(0, u)·V(1, u) in ℓ rounds of degree 3 (coefficients c0, c2, c3 per round, c1 from the
running claim), the prover sends L = V(0, r′), R = V(1, r′), and the verifier checks fin = γ·Ẽ(r′)·L·R with
Ẽ(r′) = Σ_r C_r·eq(r, r′) + c computed from ζ. σ and the layers below are those of R 5.0 (`tree::prove_weighted`,
`tree::verify_weighted`).

## M11. Order of stages and claim flow (README 5.9)

The base order with the M block inserted after the shift and load Routers (item 5), so that τ_M follows the load
Router's sent values, and the M Router inside DL-B (the separate schedule; the shared-cycle schedule of README 5.9.1 runs
M-Spartan and the product relation right after CPU Spartan, which is sound because the M table is committed before every
challenge):

1–5. Statement, commitment, CPU Spartan, Next/boundary, shift and load Routers (README 5.9).
5a. M-Spartan (M6).
5b. The product relation (M9).
5c. DL-M1, 5d. DL-M2 (M10). Their claims for the M Router stay in the pool.
6–9. Fresh increment point and store Router, RAM Twist, Trees A, DL-A (README 5.9).
10. DL-B with the M Router (M7 "Inside DL-B", which also proves coverage, M8), then 10a. Trees M (M10; one tree,
    its root with the Router's row weight).
11–16. Register Twist, Trees B, DL-C, Shout and its tree, Mosaic, PCS opening (README 5.9), with the claim lists of M3.

For an image with P = 0, stages 5a–5d and the Router's part of 10 and 10a are not run (DL-B runs alone), and the
verifier checks CPU Spartan's claim on mcov against 0 (M15).

| Stage | Takes claims from | Produces claims for |
| --- | --- | --- |
| CPU Spartan | — | as in README 5.9, plus Shout (rom3), M Router (mcov) |
| M-Spartan | — | Mosaic (M components), DL-M1, DL-M2, M Router |
| Product relation (M9) | (the M table's word columns) | DL-M2 (a, b, lo), DL-M1 (hi), at one point |
| DL-M1 | M-Spartan, product relation | DL-M2, M Router, Mosaic |
| DL-M2 | M-Spartan, product relation, DL-M1 | M Router, Mosaic |
| M Router (inside DL-B) | M-Spartan, DL-M1, DL-M2, CPU Spartan (mcov) | register Twist (wv; rv1, rv2 are DL-B's), Shout (rom3), Mosaic (D.rest0), Trees M |
| Trees M | M Router | Mosaic (M.T bits) |
| DL-C | as in README 5.9 | as in README 5.9, plus Shout (rom3) |

Every stage consumes only claims produced earlier, and the pool is empty after Shout.

**Mosaic list (normative order).** The list of R 7.2 (the RV64IMAC protocol's, rv64imac.md C6) with the M claims inserted where they
are produced (the M block runs after Next and before the store stage): (1) CPU Spartan direct Z_b; (2) Next and
boundary (8); (3) M-Spartan: M.Q, M.R, M.C1, M.C2, M.C3, M.C4, M.T (7); (4) DL-M1: M.C1, M.C2 (2);
(5) DL-M2: M.Q, M.R, M.C2, M.C3 (4); then the remaining items of R 7.2, where right after DL-B's items come
(6) M Router: D.rest0 (1) and (7) Trees M leaves: bits 0..n−1 of its one tree (n), and the register Twist's Inc_reg
claims are for 2 write points and 3 value points (5). In the RV64IMAC protocol the list has **87 + n claims** for the
full operation
set and 72 for P = 0 (rv64imac.md C6). Under the ROM specialization, items (4) and (5) hold only the components in
the layers' source sets (M15).

## M12. Committed layout, size, carriers and parameters

**Components of G.** The CPU's per-cycle components (R 4.1; 232 bits per cycle in the RV64IMAC protocol), the seven M components
(M.Q, M.R, M.C1, M.C2, M.C3, M.C4 of 64·2^ℓ bits and M.T of 32·2^ℓ bits; p(f, j) with index f + 2^k·j), and PI.
(The frontend of `specs/binary-jolt/jolt/` commits R and C1..C4 on a 2^ℓ_g-row prefix of the single table, J10.2, with its own budget.)

**Layout (R 4.2).** All components except PI are sorted by size, descending; ties are broken by table order with the
CPU components (R 4.1 order) before the M components (in the order above); PI comes last. Each is placed at the next
base that is a multiple of its size. **The bases are defined by this placement rule**, not by a closed formula: an
implementation computes them by running the rule (`columns::GLayout`), and the Mosaic suffixes s_i follow from them.

The sorted components are powers of two in descending order, so they pack without gaps, and they end at
232·2^n + 416·2^ℓ. PI (2^10 bits) then starts at the next multiple of 2^10. The CPU part is a multiple of 2^10
(n ≥ 8), and 416·2^ℓ = 13·2^(ℓ+5) is one iff ℓ ≥ 5. So

  |G|_used = 232·2^n + 416·2^ℓ + 1024 bits for ℓ ≥ 5,

and for ℓ = 1, 2, 3, 4 the placement leaves a gap of 192, 384, 768 and 512 bits before PI. G has
n_G = ⌈log2 |G|_used⌉ variables. The gaps change no n_G, since all such ℓ satisfy ℓ ≤ n − 5, and the implementation's
ℓ ≥ L_MIN = 8 never has one.

For n ≥ 17 and 1 ≤ ℓ ≤ n this gives **n_G = n + 8 if ℓ ≤ n − 5, n_G = n + 9 if n − 4 ≤ ℓ ≤ n − 1, and n_G = n + 10
if ℓ = n** (ℓ = n − 5: 245·2^n + 1024 ≤ 2^(n+8); ℓ = n − 4: 258·2^n > 2^(n+8); ℓ = n − 1: 440·2^n + 1024 ≤ 2^(n+9);
ℓ = n: 2^(n+9) < 648·2^n + 1024 ≤ 2^(n+10)).
The CPU components keep their bases without M components iff ℓ ≤ n − 6 (every M component is then smaller than every
CPU component it would tie with or precede); at ℓ ≥ n − 5 the sort moves some of them. The committed layout does not
depend on the operation set P ≠ 0 (M15); for P = 0 there are no M components (n_G = n + 8). `docs/security/artifacts/ledger_rv64m.py` runs the placement rule for every n = 17..32 and ℓ = 1..n and checks
these statements.

**Carrier count.** P has N = 2^(n_G − 7) carriers; without M components N = 2^(n+1):
- ℓ ≤ n − 5 (at most 2^(n−5) M rows, about 3% of the cycles): N = 2^(n+1).
- n − 4 ≤ ℓ ≤ n − 1 (up to T/2 M rows): **N crosses one power of two**, N = 2^(n+2).
- ℓ = n (more than T/2 M rows): N = 2^(n+3). That is what padding to n + 1 with ℓ = n needs (880·2^n + 1024 bits:
  n_G = (n + 1) + 9), so admitting ℓ = n costs no PCS work and halves the CPU part of an M-heavy trace. A layout with
  ℓ = n is admitted where the backend has its row; one without a row is refused before the transcript, as the padded
  n + 1 would be.

M-heavy workloads (21–25% M cycles, such as bignum-mul and divrem) have ℓ = n − 2 or n − 1, so they use
N = 2^(n+2). No layout of 416-bit rows can avoid the crossing there: the slack of the CPU part below 2^(n+8) is
24·T − 1024 bits, which holds at most T/17.3 M rows. The admitted trace sizes and the PCS rows they use are those of
[BitZ for the M table](bitz.md), M17.

**PCS.** One binary group, one polynomial, word width ℓ_PCS = 1; Mosaic's claim G̃(r_G) = v_G has r_G ∈ K^(n_G)
(7 bit coordinates, then n_G − 7 carrier coordinates). The backend's parameters for N are its own (README 4.3).
Under Akita's binary-source opening the descriptor is BinaryIndexMap(1, 2^(n_G), N, C(N)), with the `wide-c-v1`
catalog row and grinding plan for N.

**PCS sites in the code.** The PCS layer is keyed by the carrier count N = 2^(n_G − 7), not by n:
`pcs::log_carriers(n, ℓ)` gives log2 N through `columns::GLayout` and rejects ℓ outside L_MIN..n for P ≠ 0 (P = 0
has ℓ = 0 and N = 2^(n+1)); the pin table, `columns`, `source_descriptor`, `Geometry::unpinned`,
`geometry_identity`, the verifier setup pins and the Mosaic sizes take N or n_G. Under Akita, the 2^26 `wide-c-v1`
row is pinned with row digest `dedf41b4b7a0057a6bc37342126c2983c65d3994401bdf1345261b79ca802d88`, plan digest
`429ccbefdd2d6ace07114a806e4e0678ee9597bbdc0ac9a6a113c48c21fb861f` and catalog SHA-256
`0fb8366e54fc9d61b606f3c60e817818806405561c1a332a896c739ace32aeb8`.

**Parameter-set identity (R 2).** The parameter set holds n, L, ℓ and the circuit manifest digest; its full field list
and tag are those of rv64imac.md C8 (with BitZ's profile and ℓ′, [BitZ for the M table](bitz.md) M12′). The
circuit manifest digest is digest_framed(`magnetar/rv64m/circuit-manifests`, [CPU manifest digest, m_circuit(P)]) with
m_circuit(P) = digest_framed(`magnetar/rv64m/m-circuit`, [M manifest digest, P as u16 LE]), so it binds the operation
set P (M15); ℓ = 0 iff P = 0. (The parameter set of [jolt.md](jolt.md) extends its own admission, J2.3: there a run
without M cycles takes ℓ = 0 for every P. This protocol's rule is unchanged.) The PCS geometry identity names N = 2^(n_G − 7) carriers of 128 bits, ℓ_PCS = 1 and
logical length 2^(n_G), and the backend's own parameters for N (under Akita: C(N), `wide-c-v1`, one polynomial, the
field profile, `binary-claim`, and the pinned catalog row and root grinding plan for N). The verifier computes all of
it from its own trusted (n, L, ℓ) and from P, which it derives from the ROM it builds (never from the proof).

**Domain separator.** R 8 item 1's: `magnetar/rv64imac/1` in the RV64IMAC protocol (rv64imac.md C8), `magnetar/jolt/3`
under the Jolt-compatible parameter set ([jolt.md](jolt.md)).

**Proof size (informative).** The M stages add, in K elements: M-Spartan 3ℓ + 65 round coefficients and values plus
22 Z_b values (const's included) (4ℓ + 72 is its ΣL, not its size); the product relation as in [BitZ for the M table](bitz.md)
M12′; DL-M1 3ℓ + 472 and DL-M2 3ℓ + 528; the M Router 144 (its rounds are DL-B's, and rv1, rv2 are DL-B's values; it
sends D.rest0, wv, rom3); Trees M (one tree) 15ℓ + n + 40 (three coefficients per degree-3 round, 10 child values,
n leaf openings); plus the nonces and the CPU-side extras (the rom3 and mcov Z_b values, DL-C's 16 rom3 values, the
register Twist's extra claim). The census (M14) counts the implemented proof exactly.

## M13. Fiat–Shamir sites (fiat-shamir.md amended)

All challenges are uniform in K (the product relation's fpcheck sites draw from F_p, M9); a site's grinding is
⌈log2 L_run⌉ of the squeeze run it opens (for the κ sites of definition layers this is the rule of M10 item 3). The
M sites for the full operation set, in stage order (ℓ = log2 n_m); M15 lists what the specialization removes:

| Stage | Site | Loss | b |
| --- | --- | --- | --- |
| M-Spartan | τ_M (ℓ + 12 elements) | ℓ + 12 | ⌈log2(ℓ + 12)⌉ |
| M-Spartan | K-row rounds (4); λ_M; row rounds (ℓ); F2-row rounds (8) | 3; 1; 3; 3 | 2; 0; 2; 2 |
| M-Spartan | ρ_M (6); inner rounds (11) | 1; 2 | 0; 1 |
| Product relation | the sites of [BitZ for the M table](bitz.md) M13′ (fpcheck, then BitZ Round 1) | | |
| DL-M1 | γ (5, fresh: the word values precede it); rounds (ℓ); κ_6; κ_4; κ_3 | 1; 3; 6; 4; 3 | 0; 2; 3; 2; 2 |
| DL-M2 | γ (12); rounds (ℓ); κ_6; κ_4 | 1; 3; 6; 4 | 0; 2; 3; 3 |
| DL-B with the M Router | γ (13 + 13 + 1: DL-B's claims, the routed claims, mcov); joint rounds (n, DL-B's); κ_7, κ_6 (DL-B's); κ_4 (last) | 1; 3; 7, 6; 4 | 0; 2; 3, 3; **3** |
| Trees M | D = 32, **1 tree**, layers l = 5..1: γ, (5 − l + ℓ) rounds, σ; the first γ follows DL-B's κ_4 (not fresh); the root layer's ℓ rounds carry the Router's row weight | 1, 3, 1 | 0, 2, 1 |
| register Twist | γ: 7 claims (the Router's rv1, rv2 are DL-B's), fresh (Trees M's leaf values precede it); β: 3 value points | 1 | 0 |
| DL-C | κ_4 (after κ_7) | 4 | 3 |
| Mosaic | rounds: n_G (n + 8 or n + 9) | 2 | 1 |
| Shout, register Twist, Mosaic | γ, β, α: more coefficients | 1 | 0 |

**Squeeze runs.** Besides the runs without M stages (DL-C's is (κ_4, Shout γ), of loss 5 and gate 3), the M stages
have these multi-site runs: (last K-row round, λ_M) loss 4 gate 2; (DL-M1 κ_3, DL-M2 γ) loss 4 gate 2; (DL-B κ_4,
Trees M's first γ) loss 5 gate 3; Trees M (σ_l, γ_{l−1}) for l = 5..2 loss 2 gate 1. The store stage's fresh point
follows DL-M2's κ_4, so that κ_4 is alone in its run, and every site of the product relation is its own run. In the
RV64IMAC protocol the total is **22** multi-site runs for 17 ≤ n ≤ 32 and 21 for 9 ≤ n ≤ 16 (Trees M with D = 16, hence 4 layers and 3
tree runs), and 16 for P = 0, every one at rate ≤ 2^-128 (rv64imac.md C7). The ROM specialization keeps the count
(it removes only DL-M1's κ_4, which is alone in its run).

**Single-copy interactive error (frontend, reported, not gated).** In the RV64IMAC protocol, for 17 ≤ n ≤ 32 and the
full operation
set with 9 ≤ ℓ ≤ min(n − 1, 22): ΣL = **103n + 81ℓ + 562 + 2·[ℓ ≥ n − 4]** (BitZ at t = 17); for every
1 ≤ ℓ ≤ n, 103n + 29ℓ + 571 + Λ(t, s) + 2·[ℓ ≥ n − 4] + 2·[ℓ = n] with BitZ's term Λ(t, s) at its shape (ℓ = n adds
one Mosaic round); an operation set
without a division has **ΣL − 4** (it removes DL-M1's κ_4); for P = 0, **103n + 428** (rv64imac.md C7). BitZ's κ₀ is
reported apart ([BitZ for the M table](bitz.md) M9′). The closed forms hold only for 17 ≤ n ≤ 32; below, the
enumeration applies. `docs/security/artifacts/ledger_rv64imac.py` enumerates every site for every
n = 9..32 and ℓ = 1..n (ℓ = n in `check_l_eq_n`), for every nonempty operation set (the transcript depends on P only through the DL-M
source sets, and the 8191 sets fall into 5 classes, one enumeration each) and for P = 0, and asserts these totals,
the grinding counts, the run counts and every run's rate.

## M14. Test obligations

**Conventions the M code must not copy from a reference executor without M rows:**
- the `MOp` discriminant order is not the `mop` bit order (M2): use `MOP_BITS` / `MOP_ORDER`, never `op as usize`;
- an executor's `Cycle` with unswapped ports (`rv1 = reg[rs1]`, `ra1 = rs1`) is not the M row, which has
  ra1 = rs2, rv1 = y;
- an executor that leaves `offset = 0` and no adder carries is not the M row: on an M row the committed `offset`
  (D.rest1) is (y − 1) mod 8 and D.rest0 holds the carries of y + 2^64 − 1, both recomputed from the M row;
- a compiler that emits the static-trap row for M words is not the M row of M2.

The reference for M-cycle *values* is `MOp::eval`; the reference for M-cycle *records* is the executor, which runs the
M row like any other row (`exec.rs`).

**Circuit (Python generator, independent oracle; `tools/protocol/m/test_mtable.py`,
`tools/protocol/cpu/test_datapath_rv64imac.py`).**
1. Honest rows: the M-row witness builder, every R2_M/R128_M row and the product relation hold on every operation
   over an edge grid (16×16) and edge-biased random pairs, including x0 as rs1/rs2/rd, W forms with nonzero upper
   bits, division by zero and both overflow cases; padding rows are inert.
2. **Liveness, per row kind, and uniqueness of rd.** Some committed cells are free by design: no row, definition or
   Router term pins them, and no M cycle's operands or result depend on them.
   - Multiplication rows: z_R when R = 0 (M6's z_R·R = 0 is a one-sided hint), and R wherever the rows admit it with
     the chains re-solved (on MUL, MULHU and MULW with z_R = 0 and the chains 0, R_f exactly where lo_f = 0; on MULH
     `m.c4` and `m.cmp` can exclude an R, as R = 2 with x ≥ 0 and y = −1); on MULW also Q's low half.
   - A division row with R = 0 and a non-negative dividend: z_R.
   - A padding row (k = 0): Q and R jointly (Q is read only under operation selectors, all 0 there; lo = 0 forces
     C3 = 0, and s_x = yn = 0 with the zero initial carry force C4 = 0, whatever R is); z_R when R = 0; and τ, among the cycles whose ROM row has mop = 0 (the row stays a
     padding row, and M8 constrains coverage only at M cycles).
   - The pair table's P.T (design C, [BitZ](bitz.md) M16.1): bits n … 31 of every slot. The slot's 32 columns are
     committed, but the pair table has no rows and its tree reads only bits 0 … n − 1
     (`mtable::router::pair_tau_bits`), so an extractor reads τ′ mod 2^n.

   Under the general-row prefix of [J10.2](jolt/J10-slots.md), R and C1..C4 (z_R included) are committed only on the
   first 2^ℓ_g rows and are 0 beyond them. A row beyond the prefix has no R or z_R cell, so a padding row there keeps
   only Q and τ free. Inside the prefix the cells above stay free, and a simple row (MUL, MULHU, MULW, with z_R = 0 and
   the chains 0) leaves R_f free where lo_f = 0, as above (J10.2).

   So the obligation is (a) every committed column of the M table (M.Q, M.R, M.C1 … M.C4, M.T) is rejected by some row
   **on some witness** of a row kind that reads it (for example, flip R only on division rows), except τ's bits below n,
   which no M row reads (`m.tau_zero` reads those from n on): the M Router and Trees M bind them (M7, M8), and (b) **rd
   is unique**: no flipped result bit can be completed, with
   Q and R re-solved for it. The free bits are harmless: rd is unique (brute force: 0 inputs with more than one rd at
   W = 4..10), and the protocol does not target zero knowledge. By construction of the generator, the row-label
   difference of the CPU circuit with and without the M extension is exactly `m.cover` added and `c0.we` changed.
   The pair table ([BitZ](bitz.md) M16.1) has no rows: its P.T bits 0 … n − 1 are bound by the M Router and the pair
   table's tree, and bits n … 31 are read by nothing.
3. P2 in the ROM builder (fail closed; on raw images `Rom::new`, removed with raw-image execution), with tests over
   every M encoding (each of the 13 pinned to its `mop` bit through `MOP_ORDER` and its M row evaluated against
   `MOp::eval`), the reserved OP-32 encodings, illegal and padding words, and rd = x0
   (`crates/magnetar/tests/rv64m.rs`, removed with the raw RV64IMAC proof path). In Jolt,
   `table::premises::check` refuses a table that breaks P2J ([J9.2](jolt/J9-program.md)).

**Honest proofs.** Prove and verify end to end (the `rv64m::` tests named here were in `crates/magnetar/tests/rv64m.rs`,
removed with the raw RV64IMAC proof path):
- the riscv-arch-test rv64i/M operand vectors (all 13 × 512 = 6,656 cases, suite `a7c99303`, each loading its
  operands and running `op rd, rs1, rs2`, folded into public output, batched into programs; the expected output
  is the fold of the independent i128/u128 oracle): `rv64m::act4_rv64im_cases_prove_and_verify`. **The harness
  fails closed:** with `MAGNETAR_REQUIRE_ACT=1` (and `RISCV_ARCH_TEST_DIR` pointing at the suite) a missing vector
  directory fails the test instead of printing SKIPPED, so a passing run with the variable set is evidence that the
  6,656 cases ran. Every evidence run sets it;
- a program using all 13 operations, including rd = x0, at ℓ = L_MIN and ℓ = n − 1
  (`rv64m::the_all_ops_program_proves_and_verifies`);
- the rv64im guests (bignum-mul, divrem) and RV64I programs (P = 0: no M stage);
- ROM-specialized images (M15): images with operation sets {MUL}, {MUL, MULHU}, divisions only, divrem's set and
  the full set prove and verify.

**Invalid witnesses (each must be rejected; every owner made consistent with the forgery).** The tests named here
were in `src/madv.rs` and `src/tree.rs` and have been removed; each item records what its test checked.
- Product relation: [BitZ for the M table](bitz.md) M14′.
- MUL/MULHU: wrong rd value; MULH/MULHSU: wrong sign correction (s_a or s_b flipped), a wrong carry in C1/C2;
  MULW: upper bits not sign-extended.
- Division: a wrong quotient with a consistent remainder (x = q·y + r with r ≥ y), r = y, r ≥ |y| for every sign
  case, a remainder of the wrong sign (x < 0, r > 0 and x > 0, r < 0), a negative remainder with r = −|y|, the
  floor-division answer for negative x, division by zero with q ≠ 2^64 − 1 or r ≠ x, overflow with ov = 0 (no
  witness exists) and with ov = 1 on non-overflow inputs, unsigned wrap (c3_64 = 1), W forms with a 64-bit
  answer, z_R = 1 with R ≠ 0.
- Router: a misrouted operand (x read from another cycle; τ(j) of a non-M cycle with forged k), a wrong kind
  selector (k of another op), swapped x/y, w not equal to the CPU's wv, a forged cc.
- Coverage (proved by the M Router): an M cycle with no M row, with two M rows (parity 0), an M row dropped and
  replaced by padding; mcov forged on an M cycle and on a non-M cycle; two M cycles routed to each other's rows
  (τ swapped, coverage intact); the M Router with Trees M given a wrong mcov value or the mcov claim at another
  point (`madv::m_stage_claim_lists_are_bound`).
- Router row weight in Trees M's root: a forged ζ value (it sets the weight's C_r) is rejected; the honest Router
  proof against a weighted claim with its value, constant, a scale, a term's point, a dropped term or ρ changed is
  rejected (`madv::m_stage_claim_lists_are_bound`); a weighted root on a 20-bit and a 5-bit address matches the
  oracle and rejects forged values, weights, points and tampered bytes
  (`tree::tests::weighted_root_matches_the_oracle_and_rejects_forgeries`).
- DL-B with the M Router: the joint stage with Trees M rejects a wrong DL-B claim, a wrong routed claim, a wrong
  mcov value, a forged value of a column both read (rv1, sent with DL-B's values) and forged Router-only values
  (D.rest0, wv, rom3) (`madv::m_stage_claim_lists_are_bound`); the full-frontend forgeries above (misrouted
  operand, w ≠ wv, swapped x/y, coverage) run through it; proof bytes of DL-B with the Router are flipped
  (`madv::m_stage_byte_flips_are_rejected`). Completeness off the honest layout: the M rows permuted (τ not sorted)
  prove and verify (`madv::permuted_m_rows_are_accepted`); the honest table against its definition
  (`madv::honest_table_matches_definition`).
- Claim lists: dropped, swapped and duplicated claims in DL-M1, DL-M2, the M Router and Trees M.
- Proof mutations: bytes of the M stages flipped (low and high bit) at small n and ℓ.
- **Op-set binding (M15):** a proof made under C_M(n, P′) for P′ ≠ P (the full circuit for a smaller image, a
  smaller set for a larger image, or the M stages skipped for an image with M words) is rejected by the verifier
  of the image with operation set P; an M row with a k bit outside P is rejected.

**Census.** `crates/magnetar/tests/fs_census_rv64imac.rs`, removed with the raw RV64IMAC proof path, wrapped the
implemented verifier and checked its sites, grinding checks and absorptions site by site against a transcription of
`docs/security/artifacts/ledger_rv64m.py`'s `frontend_sites(n, ℓ, P)`, recomputing every squeeze run. It compared
against the **enumeration**, not the closed form: at n = 12 Trees M has D = 16. The default configurations were
(n, ℓ, P) = (12, 8 and 11, full), (12, 8 and 11, {MUL}), (12, 8 and 11, {MUL, MULHU}), (12, 11, divrem's set
`1ff6`), (12, 8 and 11, {DIVU}), (12, 11, {DIV}) and RV64I at n = 12 and 13, so every class of M15 had at least one;
the full set at (17, 15), (20, 18), (22, 20) and other (n, ℓ, P) ran with `FS_CENSUS_NL`. A second test read the
`census` list of `docs/security/artifacts/ledger-rv64m.json` and compared every listed triple site by site (loss,
elements, grinding, freshness), so the verifier was checked against the ledger file itself and not only against its
transcription. The census pinned the κ grinding of M10 item 3, the 3 bits of DL-B's κ_4 whose run holds Trees M's
first γ, and that non-fresh first γ.

## M15. ROM specialization (normative)

**Operation set.** P is the bitwise OR, over every row of the code table built from the public program image, of
the row's `mop` field: a 13-bit mask in the order of M2 (bits 13..15 are 0 by P2). Prover and verifier compute it
from the image; it is never read from the proof. In Jolt it is the table builder's output `TableJ::ops`, which
the program key carries (`ProgramKey::ops`); in committed mode the verifier takes it from the key
([J9.3](jolt/J9-program.md)). The raw-image `Rom::new` and `Rom::m_ops` were removed with raw-image execution. An M word with rd = x0 has
mop = 0 and adds nothing; dead code adds its operations (P over-approximates the executed operations, which is
sound and only costs the cases kept).

**The specialized M circuit C_M(n, P), P ≠ 0.** It is the M circuit of M4–M6 with the constant 0 substituted for
every k_o, o ∉ P:
1. *Definitions (M5, normalized guard lists).* Every guard is a sum of k columns, or an sg column (or a sum of sg
   columns), or `const`; k appears in no source, no product and no R2_M row. k_o is removed from every guard; a
   case whose guard becomes empty is deleted. sg and `const` guards are never touched: there is no propagation of
   zeros through defined columns (s_a, p, pp, hi and yn keep their remaining cases even where they vanish).
2. *Rows (M6).* k_o is removed from every A and B list of R128_M (only `m.ov.op` has k in B: 1 ⊕ k5 ⊕ k7). Every row
   keeps its slot: a K row whose A list becomes empty is the true row 0 = 0. R2_M (254 rows, padded to 2^8) and
   R128_M (14 rows, padded to 2^4) keep their sizes, so M-Spartan's sites are those of the full circuit.
3. *Nothing else changes:* z_M, the blocks, the committed M components (416 bits per M row), the layout of G,
   the product relation, the M Router's sources and its 272 values ζ, the coverage term (M8) and Trees M.

**What the stages derive from C_M(n, P).** Every layer builds its claim plumbing from the specialized circuit by the
rules of R 5.10.2 step 3 and M10: S is the set of blocks read by the remaining guards and sources (virtual blocks
whole, committed blocks whole and compressed), one κ per distinct width in S, one output claim per block of S.
M-Spartan still sends the Z_b values of all 22 blocks (the 21 claims and const), so the M Router always has claims on all five of its sources.
The source sets reduce to:
- **DL-M1:** S = {cc, M.C1, M.C2, a, b, E, sg} ∪ ({y, k} if P contains a division). The only k-guarded cases of
  DL-M1 are yn's d64 and dW cases; cc stays through yn's s_y64 and s_yW cases. So **DL-M1's κ_4 (loss 4, 2 bits)
  exists iff P contains a division**; κ_6 and κ_3 (last, 2 bits) always exist. Its γ always has 5 claims.
- **DL-M2:** S = {x, y, Q, k} ∪ ({w} if P contains a multiplication) ∪ ({cc, M.R, M.C3} if P contains a division)
  ∪ ({M.C2} if P contains a signed division: E's sd case reads ov = C2 column 63). κ_6 and κ_4 (last, 3 bits)
  always exist. Its γ always has 12 claims.
- **M Router:** m(P) = 5 + |{y, cc, k} ∩ S_DL-M1| + |{x, y, w, cc, k} ∩ S_DL-M2|.
- **Mosaic:** in the RV64IMAC protocol, 73 + 7 + |{M.C1, M.C2} ∩ S_DL-M1| + |{M.Q, M.R, M.C2, M.C3} ∩ S_DL-M2| + 1 + n claims, in the
  M11 order with absent items omitted.

The transcript therefore depends on P only through three facts: whether P contains a multiplication, a division, a
signed division. The 8191 nonempty sets fall into five classes (Mosaic counts of the RV64IMAC protocol):

| P contains | example | DL-M1 κ | M Router m | Mosaic | ΣL against the full set | sets |
| --- | --- | --- | ---: | --- | ---: | ---: |
| mult., signed div. | full set `1fff`; divrem's `1ff6` | κ_6, κ_4, κ_3 | 13 | 87 + n | 0 | 7440 |
| mult., unsigned div. only | {MUL, DIVU} | κ_6, κ_4, κ_3 | 13 | 86 + n | 0 | 465 |
| no mult., signed div. | {DIV} `0020` | κ_6, κ_4, κ_3 | 12 | 87 + n | 0 | 240 |
| no mult., unsigned div. only | {DIVU} `0040` | κ_6, κ_4, κ_3 | 12 | 86 + n | 0 | 15 |
| mult., no division | {MUL} `0001`; bignum-mul's `0009` | κ_6, κ_3 | 10 | 84 + n | −4 | 31 |

Every loss of C_M(n, P) is at most the full circuit's, every remaining site keeps its grinding, and the deleted κ_4
is alone in its run, so each class keeps the run count of M13 at rate ≤ 2^-128.

**Images without M operations (P = 0).** There is no M table: ℓ := 0 in the parameter set, stages 5a–5d
(M-Spartan, the product relation, DL-M1, DL-M2) and the M Router's part of stage 10 (with coverage) and stage 10a
(Trees M) are not run (DL-B runs alone, M11), and G has no M components (n_G = n + 8, N = 2^(n+1)). The CPU circuit
keeps mop/rom3, we, g_m and `m.cover`. mcov is the public zero column: the verifier accepts CPU Spartan's Z_b claim
on virtual.mcov only with value 0 (the MLE of the zero column). Shout takes 11 claims (no M Router rom3), the register
Twist has no M Router claim, and Mosaic has the list without M claims (72 in the RV64IMAC protocol). ΣL and the run count are those
of M13 for P = 0.

**Soundness.** Write k*(j) := rom3(τ(j)), the `mop` field at row j's cycle.
- *Lemma S1 (absent guards vanish on every admitted row).* For every o ∉ P and every row j, k*_o(j) = 0. τ(j) is a
  committed bit vector with the bits ≥ n forced to 0 (`m.tau_zero`), so τ(j) < T; rom3(t) is the `mop` field of
  the ROM row at fetch(t), which Shout binds to the public ROM for every cycle; bit o of every ROM row's `mop` is 0
  because o is not in their OR.
- *Lemma S2 (the specialized relation is the full relation on admitted rows).* On a row whose Router columns are the
  CPU values at τ(j) (M Router, M7, with RA one-hot), every R2_M/R128_M row and every definition of C_M(n, P)
  holds iff the corresponding full row or definition holds with k = k*(j). Removing a column from an F2-linear form
  is substituting 0 for it, and a deleted case had guard 0, so its term g·s was 0; the specialized form reads only
  k_p, p ∈ P, and the full form reads k*_o(j) = 0 for o ∉ P (S1).
- *Completion.* The canonical completion (E, Lemma B) defines the DL-M blocks by the definitions of C_M(n, P); by S2
  they equal the full definitions on every row of the extracted table. Booleanity is unchanged (deleting terms keeps
  an F2 polynomial of bits), and so are the product relation's premise and the Trees M leaves.
- *Theorem.* For P ≠ 0, Lemma C, Lemma M and the M-cycle step of E hold for C_M(n, P) as for the full circuit:
  for an M cycle t, coverage gives a row j with τ(j) = t, the Router columns at j are the CPU values at t,
  k*(j) = mop(t) = e_p with p ∈ P, and by S2 the specialized rows at j are the full rows with k = e_p, which is
  Lemma M's hypothesis for operation p. Padding rows and rows at cycles with g_m = 0 need no separate claim:
  S1 and S2 hold on every admitted row, so the full circuit's argument applies to them unchanged.
- *Lemma S3 (P = 0).* g_m = n·⊕_{f<13} mop_f and mop(t) is a ROM row's field, so g_m(t) = 0 for every cycle t: no
  cycle needs an M row. The verifier's check of the mcov claim against 0 makes mcov ≡ 0 on the completion, and
  `m.cover` then requires g_m ≡ 0, which holds. No other claim refers to the M block: the register Twist, Shout and
  Mosaic are sound for any claim list, and the pool-empty check after Shout is unchanged.
- *Binding.* P is a deterministic function of the program image, which the statement digests (R 8 item 3) and from
  which the verifier builds its ROM; the prover cannot choose it. P is also in the parameter-set identity through
  m_circuit(P), and ℓ = 0 iff P = 0 (M12), so a proof under another operation set has another transcript from the
  first absorbed byte and is rejected.

The proofs are in E ("ROM specialization") and in the security analysis (Lemma "ROM specialization").

**Effect.** For bignum-mul (P = {MUL, MULHU}) the specialization removes one κ site and three claims of the M Router
and three of Mosaic; for RV64I programs it removes the whole M block (the M Router's dense t phase over T, the product
relation on a padding table, and the M components of G).

## Open questions

1. **Committed width.** 416 bits per M row; 256 of them are the four carry chains. Checking the chain sums in the
   exponent would need 156 bits per row, but it is slower on division-heavy work, and at the M-heavy workloads
   (ℓ = n − 2) every variant crosses to N = 2^(n+2) anyway. Not proposed.
2. **The CPU adder on M cycles** (ra1/ra2 swapped, imm = 2^64 − 1) saves one 64-bit chain and the zero test of y,
   and couples the M table to the CPU carries through the Router (block cc).
3. **Splitting the M table** into a multiplication table and a division table would cut PCS work only where the
   carrier count does not cross anyway; deferred until measurements.
4. **ℓ = n** (more than T/2 M cycles at fixed n) needs N = 2^(n+3), the same carriers as n + 1: admitted (M4, M12).
