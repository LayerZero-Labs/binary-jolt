# J8. Traps, CSRs, RV64A, EBREAK, FENCE and the register file

Kind 1 supports M-mode traps and CSRs: ECALL to mtvec, MRET, CSRRW and CSRRS on mstatus, mtvec, mepc, mcause, mtval
and mscratch, bit-exact with `jolt:specs/m-mode-trap-csr-semantics.md` (the M-mode trap/CSR fix #2383,
in the pin). The executable formulas are J2's (`jolt_eei::machine::Machine::ext_exec`, `csr_op`, `amo`), which match
the pin's tracer on the trapping guests of the executor's test corpus (ECALL round trips, mtvec WARL cases,
aliased CSRRW, a guest whose system calls are ECALLs into its own trap handler).

**Template notation.** A template is a list of rows of the RV64IMAC protocol's row kinds on register cells (J3.1), handed to J9 for
placement; its first row is the entry (the guest row at the instruction's PC). `t0`..`t3` are cells 40..43. An
immediate is the row's 64-bit `imm` (any 64-bit constant; the ROM `imm` field is 64 bits wide). `IMM rd, c` is a
row of mode IMM (wd ← imm). `pc_A` is the instruction's architectural PC, a ROM constant of every row of its sequence
(J3.2 item 3). A memory row's immediate is biased by J9 (J6.1); its `ld`/`store` bits are as J6.3. `JALR x0, rs, 0` as
the last row is exit kind (b) of J3.2 item 4 (pc ← rs & !1); every other template exits sequentially to pc_A + len.
Every row with rd = x0 writes nothing (mode 0, as in kind 0). A row's register fields its operation does not read are 0
(`ADDI t0, rs1, 0` has ra2 = 0; an IMM row has ra1 = ra2 = 0), and wd is 0 on a row that writes nothing
(J9.2 "Register fields"; a guest row instead keeps its encoding's fields).

## J8.1 Architectural formulas (J2 = the pin's tracer)

The CSR cells hold: v34 = mtvec, v35 = mscratch, v36 = mepc, v37 = mcause, v38 = mtval, v39 = mstatus & 0x88. With x
the value of rs1 **before** the instruction and old the cell's value:

| | Formula |
|---|---|
| read(c) | v39 \| 0x1800 for mstatus (MPP = M reads as 0b11); the cell otherwise |
| M(x) | !0 if bit 1 of x is 0, else !3 |
| legal(c, x) | mstatus: x & 0x88; mepc: x & !1; mtvec: x & M(x); raw (mscratch, mcause, mtval): x |
| CSRRW rd, c, rs1 | c ← (mtvec: old ^ ((x ^ old) & M(x)); else legal(c, x)); rd ← read(c) before the write |
| CSRRS rd, c, rs1 | if rs1 ≠ x0: c ← old \| legal(c, x); rd ← read(c) before the write |
| ECALL | v36 ← pc; v37 ← 11; v38 ← 0; v39 ← (v39 & 8) << 4; pc ← v34 & !1 |
| MRET | v39 ← (v39 >> 4) \| 0x80; pc ← v36 & !1 |

These are `csr_op` and `ext_exec` (`jolt_eei/machine.rs`) and the spec's formulas (MPIE := MIE, MIE := 0 on a trap;
MIE := MPIE, MPIE := 1 on MRET; mtvec WARL keeps the old MODE on a reserved MODE; mepc bit 0 clear). Invariants of
the pin's spec, which hold at every instruction boundary of every satisfying trace (proved with the templates below):
v39 & !0x88 = 0; bit 1 of v34 is 0; bit 0 of v36 is 0. Only CSRRW and CSRRS on these six CSRs are in the EEI; CSRRC,
CSRRWI, CSRRSI, CSRRCI, any other CSR and every other SYSTEM word (WFI, SRET, ...) is a decode fault (J5.5).

## J8.2 Templates: ECALL, MRET, CSRRW, CSRRS

| Instruction | Rows |
|---|---|
| ECALL (6) | `IMM v36, pc_A`; `ADDI v37, x0, 11`; `ADDI v38, x0, 0`; `ANDI t0, v39, 8`; `SLLI v39, t0, 4`; `JALR x0, v34, 0` |
| MRET (3) | `SRLI v39, v39, 4`; `ORI v39, v39, 0x80`; `JALR x0, v36, 0` |
| CSRRW rd, c, rs1 | `ADDI t0, rs1, 0`; READ; WRITE(c) |
| CSRRS rd, c, x0 | READ if rd ≠ x0, else the no-op row (FENCE's, J8.5) |
| CSRRS rd, c, rs1 ≠ x0 | `ADDI t0, rs1, 0`; READ; LEGAL(c); `OR c, c, t0` |

with READ = nothing if rd = x0, `ORI rd, v39, 0x1800` for mstatus, `ADDI rd, c, 0` otherwise; and

| c | WRITE(c) (from t0) | LEGAL(c) (t0 ← legal(c, t0)) |
|---|---|---|
| mstatus | `ANDI v39, t0, 0x88` | `ANDI t0, t0, 0x88` |
| mepc | `ANDI v36, t0, !1` | `ANDI t0, t0, !1` |
| mscratch, mcause, mtval | `ADDI c, t0, 0` | (none) |
| mtvec | `XOR t1, t0, v34`; `ANDI t2, t0, 2`; `ADDI t3, x0, -1`; `SLL t2, t3, t2`; `AND t1, t1, t2`; `XOR v34, v34, t1` | `ANDI t2, t0, 2`; `ADDI t3, x0, -1`; `SLL t2, t3, t2`; `AND t0, t0, t2` |

**Design choices.** Every template first copies rs1 into t0, so aliasing (rd = rs1) needs no case split; the cost
is one row more than Jolt's best sequence in some operand cases, on instructions that run a handful of times per
program. Jolt's `VirtualShiftRightBitmask` (`!0 << (x & 63)`) is the two rows
`ADDI t3, x0, -1; SLL t2, t3, t2` (an existing shift-Router kind), so no row kind is added for traps and CSRs; the
templates use only the RV64IMAC protocol's row kinds: ADDI, ANDI, ORI, XOR, AND, OR, SLL, SLLI, SRLI, IMM, JALR. Row counts therefore differ
from Jolt's (J18), the architectural effect does not.

**Template lemma (CSR, trap).** Run from any state with the J8.1 invariants, each template ends with x1..x31 and
v32..v39 as J8.1's formula, the PC as the formula (sequential pc_A + len for CSRRW and CSRRS), cells 40..43
arbitrary, and the invariants preserved.
*Proof sketch* (each row is a one-cycle row of an RV64IMAC-protocol row kind on cells 0..127, J8.4).
- t0 = x: the copy precedes every write, and no row before it writes rs1.
- READ precedes WRITE and LEGAL's OR, so rd = read(old) for every rd, including rd = rs1 (rd is written once, after
  t0 holds x).
- mtvec, CSRRW: t2 = !0 << (x & 2) = M(x) (x & 2 ∈ {0, 2}); t1 = (x ^ old) & M(x); v34 ← old ^ t1, the formula. Bit 1
  of the result: bit 1 of x if bit 1 of x is 0 (so 0), else bit 1 of old (0 by the invariant).
- mtvec, CSRRS: t0 ← x & M(x) = legal(mtvec, x), bit 1 of which is 0; OR keeps bit 1 of v34 at 0.
- mstatus, mepc: the masks 0x88 and !1 give legal(c, x); the invariants follow from the masks.
- ECALL: `IMM v36, pc_A` writes the source PC (Jolt's `AUIPC v36, 0` with the source address); v39 ← (v39 & 8) << 4
  ∈ {0, 0x80}, keeping the invariant; the exit JALR jumps to v34 & !1 (JALR clears bit 0; with bit 1 of v34 = 0 this
  is BASE, as the spec states for Direct and Vectored MODE).
- MRET: (v39 >> 4) moves bit 7 to bit 3 and drops bit 3; | 0x80 sets MPIE; the exit jumps to v36 & !1 = v36.
- The exit target must be a live guest row in the code window (J3.2 item 5); a trap vector or mepc elsewhere is
  execution outside the text (J5.5), as for any jump.

## J8.3 RV64A as Jolt

Jolt's RV64A (J2 `Machine::amo`; `jolt:crates/jolt-program/src/expand/memory/`; the pin's spec, "LR/SC: decisions"):
- every A instruction reads its aligned word or doubleword (a load: faults as one) and, except LR, writes it (a
  store: faults as one); misaligned (addr & 3 for .W, addr & 7 for .D) is a fault;
- AMO: o = old value (.W: sign-extended word lane), s = rs2 (.W: sign-extended low word), new = op(o, s) (SWAP: s;
  ADD, XOR, AND, OR; MIN/MAX signed with o kept on ties; MINU/MAXU unsigned on the sign-extended values), the lane
  written with new (.W: its low word); rd ← o;
- LR.W: v32 ← addr, v33 ← 0; LR.D: v32 ← addr, v33 ← addr; rd ← o;
- SC.W (SC.D): ok = [v32 = addr] ([v33 = addr]); the lane is **always written**, with s if ok and the old lane
  otherwise; rd ← 1 - ok; v32 ← 0, v33 ← 0;
- LR and SC with addr < `RAM_START` fault (Jolt's `VirtualAssertLTE`); AMOs have no such bound.

In kind 1 this replaces kind 0's granule reservation (kind 0 keeps it). Templates (`t0`..`t3`; ASSERT_GE is J12's
`VirtualAssertLTE` row with the immediate `RAM_START` as the lower operand: unsatisfiable unless x[rs1] >= 2^31,
unsigned: the branch row `BLTU rs1, imm = 2^31, SINK`, J3.5):

| Instruction | Rows |
|---|---|
| LR.W / LR.D (4) | `ADDI v32, rs1, 0`; ASSERT_GE rs1, 2^31; `ADDI v33, x0, 0` / `ADDI v33, rs1, 0`; `LW` / `LD rd, 0(rs1)` |
| SC.W / SC.D (12) | `L{W,D} t0, 0(rs1)`; ASSERT_GE rs1, 2^31; `XOR t1, v32/v33, rs1`; `SLTIU t1, t1, 1`; `SUB t2, x0, t1`; `XOR t3, rs2, t0`; `AND t3, t3, t2`; `XOR t3, t3, t0`; `S{W,D} t3, 0(rs1)`; `XORI rd, t1, 1`; `ADDI v32, x0, 0`; `ADDI v33, x0, 0` |
| AMOSWAP (1) | the RV64IMAC protocol's swap row (`ld` = `store` = 1): rd ← o, lane ← rs2 |
| AMOADD/XOR/AND/OR (3) | `L{W,D} t0, 0(rs1)`; `OP t1, t0, rs2`; swap row of t1 (rd ← o, lane ← t1) |
| AMOMIN/MAX(U).D (7), .W (8) | the RV64IMAC protocol's templates (C5 of the RV64IMAC spec, `rom/atomic.rs`) with v0..v3 renamed t0..t3, the entry a plain load (no store-cause entry) |

**Template lemma (RV64A).** From any state, each template ends with x1..x31, v32, v33 and memory as the J2 formula and
pc = pc_A + 4, or is unsatisfiable exactly where J2 faults **or where J5.5/J5.6 restrict by design**:
an SC or AMO whose doubleword overlaps the text is unsatisfiable even when it rewrites identical bytes
(J5.5 item 2), and one on the panic word with p = 0 or a reading access to the panic or termination word is
unsatisfiable (N1, N2), where J2 completes them. The CSR and trap templates (J8.2) access no memory, so the region
restrictions do not apply to them; their one design restriction is J8.2's exit premise: ECALL's and MRET's exit
target (v34 & !1, v36) is a live guest row in the code window; otherwise the exit row (an out-of-window target,
`next.pc.jalr_target_bound`) or the cycle after it (an in-window target at a non-live row, `fetch.live_slot`, J5.5;
an even in-window target that indexes a pool row, e.g. MRET to code_base + 2·J_G, `fetch.parity`, J9.2's Lemma J9.1)
is unsatisfiable where J2 completes the template (e.g. ECALL with mtvec = 0: target 0 is below code_base, so the exit
row is refuted, and J2 faults at the next fetch).
*Proof sketch.* Faults: misaligned → the RV64IMAC protocol's misalignment trap on the first memory row, unsatisfiable (J5.7); a memory
fault → the region check on that row's kind (J6.3; the SC's load and store rows check both kinds, as J2's `read` and
`write`); LR/SC below `RAM_START` → ASSERT_GE. These templates start with a plain row and put ASSERT_GE
second (J9's P4J.1 would also admit a SINK-branch entry); a row before the assert that writes v32 or reads memory is
harmless, because a failing assert makes the whole trace unsatisfiable. LR: the reservation rows precede the load, so rd = rs1 is harmless.
SC: t1 = ok (XOR then SLTIU 1 tests equality); t3 = ok ? rs2 : t0 (the RV64IMAC protocol's select); the store writes t3's low lane,
which is the old lane when not ok (J2 writes `old >> off`, the same lane); rd = 1 - ok is written after every read of
rs1 and rs2; both reservations are cleared last (they are not guest registers). AMOs: the RV64IMAC protocol's template lemma, whose
proof uses the store-cause entry only for the trap cause, which kind 1 never needs; .W operations on the 64-bit
sign-extended t0 and rs2 produce the right low word for ADD, XOR, AND, OR, and the RV64IMAC protocol's argument for MIN/MAX(U).W. ∎

## J8.4 The register file: 128 cells

- **Cells and roles**: J3.1 (Jolt's numbering, `jolt:tracer/src/utils/virtual_registers.rs`,
  `jolt:common/src/constants.rs` `REGISTER_COUNT` = 128). Initial value 0 on every cell (J5.2; the initial
  x2 = 8192, x10 = 4096 are the RV64IMAC protocol's).
- **Circuit.** REG_BITS = 7: rom.ra1, rom.ra2, rom.wd and the virtual-defined ra1, ra2, wa have 7 bits (the RV64IMAC
  protocol's definitions with one more bit; the halted read of x10 is unchanged and unused in kind 1, where no cycle is halted).
  Register Twist: K = 128, 7 address rounds (kind 0: 6); Trees B: 7 leaves, D = 8 (as in kind 0). The W vector has 3
  more bits than kind 0's (J9 lays it out). No committed bit.
- **Premise P5J** (J3.1, per row class; J9's table builder, fail-closed): a row compiled from a plain instruction has
  ra1, ra2, wd < 32; the rows of an instance of a J8 template, its entry at the guest slot and the one-row templates
  (`CSRRS rd, c, x0`, EBREAK, FENCE) included, address only x0, the instruction's operands and the cells the template
  names (ECALL's entry `IMM v36, pc_A` and LR's entry `ADDI v32, rs1, 0` write CSR or reservation cells by design);
  only J8's templates name cells 32..39; a row reads a cell in 40..127 only after an earlier row of the same instance
  wrote it.
- **Lemma (registers).** At every instruction boundary of a satisfying trace, cells 1..31 hold the guest registers,
  32..39 the reservations and CSRs of J5.2, and no later instruction depends on cells 40..127: guest rows do not read
  them (P5J), and a sequence reads one only after writing it.
- **Cost.** 128 cells instead of kind 0's 64 add one address round to the register Twist. Jolt has 128 registers
  too.

## J8.5 EBREAK, FENCE, other SYSTEM words

- **EBREAK** (also C.EBREAK) is a single-row instruction whose row jumps to pc_A without writing a register (a
  static jump with target pc_A, rd = x0); `halt_ok` = 1. Jolt expands it to `JAL t, 0`, a self-jump that writes a
  virtual temporary, and the tracer halts there (the pin's spec, "`EBREAK` halts the hart": an M-only hart with
  `dcsr.ebreakm` set; no CSR changes); J2 returns pc unchanged and changes no register.
- **FENCE** (funct3 0): its row is the no-op row with imm 0, and no field it does not use is set (FENCE
  is a one-row template in kind 1, J9.2, unlike kind 0's guest row, which carries the decoded I-immediate, e.g. 255 for
  `fence iorw,iorw`; the row reads and writes nothing, but every field enters the table digest and C_P). So live =
  last = 1, use_imm = 0 and every other field is 0. It is kind 1's only template no-op row (a guest `addi x0, x0, 0`
  word keeps its guest row, J9.2): CSRRS with rd = rs1 = x0 (J8.2) and C's no-op rows (J12.1, J12.3) are this row
  too (a template `ADDI x0, x0, 0` row would set use_imm while reading nothing). FENCE.I and the other
  MISC-MEM words are decode faults: refused at admission at a sweep start, non-live elsewhere (J5.5).
- CSRRW and CSRRS on a CSR without a virtual register decode (`decode_system` maps funct3 1 and 2 to CSRRW and CSRRS
  for every CSR) and only Jolt's expansion refuses them: admitted, with a non-live row (J5.5, J18's dead-code row).
- Every other SYSTEM word (CSRRC, the immediate CSR forms, WFI, SRET, ...) is one Jolt's decoder rejects, a decode
  fault (J5.5): refused at admission at a sweep start, its row non-live elsewhere.

## J8.6 Tests

- The trapping guests of the executor's test corpus and a guest whose system calls are ECALLs into its own trap
  handler prove, and their J2 state hashes
  (registers x1..x31, v32..v39) at instruction boundaries equal the honest trace's projection.
- Template unit tests against J2's `csr_op`, `ext_exec` and `amo` on every operand case of the pin's tables (rd = x0,
  rs1 = x0, rd = rs1, reserved and legal mtvec MODEs, mepc odd writes, MIE/MPIE combinations) and on random states.
- Adversarial: a guest row addressing a cell >= 32 (the table builder refuses it); a forged CSR value at a boundary;
  an SC that succeeds without a matching reservation, with the other width's reservation, or after an intervening
  SC; LR/SC below `RAM_START`; a misaligned AMO; mtvec pointing outside the text.
