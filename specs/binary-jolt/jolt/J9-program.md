# J9. Program: code table, wide PC, sequences, committed program, sparse Shout

Interfaces used: J3.1 (register cells), J3.2 (this
section specifies it), J3.3 items 1, 3 and 5
(biased immediates, `ld`, the image term of M0), J3.4, J3.6. Sites: J13. Slots and the per-slot claim reduction:
J10.

Notation. Bits are little-endian (bit 0 first); x[a:b] is bits a..b−1. code_base = `RAM_START` = 2^31 (J5.3).
pc_A is the architectural PC (64 bits), pc_F the **fetch coordinate** (the committed PC bits). Π is the program
record of J14 (ELF image, entry, text range [text_start, text_end), `MemoryConfig`, inline set, program mode).

## J9.1 Code window, row index space, Pc 16 + w_hi (16 + 8 at w_pc 21..24)

**Code window.** The fetch coordinate of a guest instruction at pc_A is pc_F = pc_A − code_base. The code window is
[code_base, code_base + 2^w_pc): pc_F has w_pc significant bits. Rows are indexed by halfwords: the **row index** of a
cycle is j = pc_F[1 : w_f + 1] with **w_f = w_pc − 1**, and the table has **2^w_f rows**. The low bit pc_F[0] is the
**pool bit**: guest instructions sit at even pc_F (IALIGN = 16), pool rows (J9.2) at odd pc_F.

**The row index space** (a function of Π and of the templates of A and C, computed by the table builder, J9.2):
- **guest slots** j ∈ [0, J_G), J_G = ⌈(text_end − code_base)/2⌉: slot j is the halfword at pc_A = code_base + 2j;
- **pool rows** j ∈ [J_G, J_G + R_pool): the R_pool sequence rows of J9.2, executed at pc_F = 2j + 1;
- **zero rows**: every other j < 2^w_f (every field 0, so `live` = 0).

**The width rule.** w_f = max(W_F_MIN, ⌈log2(J_G + R_pool)⌉) with W_F_MIN = 8, and Π is in the Jolt domain only if
w_f ≤ W_F_MAX = 29 (w_pc ≤ 30: a code window of at most 1 GiB). The table builder computes w_f from Π; it is a field
of the program key (J4) and enters the circuit manifest (the bound rows below are per w_pc). A program beyond W_F_MAX
is refused with a typed error at key generation and by the verifier before the transcript starts (J14.4). The bound
keeps code_base + pc4 carry-free (pc4 ≤ 2^30 < 2^31 = code_base), so LINK below is an F2-linear constant, and keeps
the window inside [2^31, 2^31 + 2^30).
Example: with C's inline sequences instantiated per call site (J11) and the phantom inline words of N9 non-live
(J9.2), a program whose J_G + R_pool lies in (2^20, 2^21] halfword rows has **w_f = 21, w_pc = 22** (a 4 MiB code
window); one in (2^19, 2^20] has **w_f = 20, w_pc = 21**.

**Committed PC bits (Pc 16 + w_hi; 16 + 8 at w_pc 21..24).** The state pc has P_W = 16 + w_hi committed bits, w_hi = 0 if w_pc ≤ 16, else
w_hi = 2^⌈log2(w_pc − 16)⌉ (1, 2, 4, 8 or 16). They are two committed components of G (J10.2): **D.pc** = pc_F[0:16]
and, when w_hi > 0, **D.pc_hi** = pc_F[16 : 16 + w_hi]. Bits pc_F[w_pc : P_W] are zero on every cycle (the bound rows
below with Next and the boundary pc(0) = entry). The committed bits per cycle are **232 + w_hi**:
233 at w_pc = 17, 234 at 18, 236 at 19..20, **240 at 21..24 (16 + 8: a code window of up to 16 MiB)**,
248 at 25..30; the historical RV64IMAC protocol has 232 (J10.2 compares a fixed 32-wide block, 248).

**ROM fields of the PC** (W fields; their positions: the Jolt W vector below):
- `pc4`: w_pc + 1 bits, the fetch coordinate of the row's sequential successor (J9.2); the value 2^w_pc is the
  **out-of-window marker** (a successor at or past the window's end);
- `target`: w_pc + 1 bits, the fetch coordinate of the row's static control target, or the marker 2^w_pc when the
  target is outside the window (below code_base, or at or after code_base + 2^w_pc). The marker is also **SINK**,
  the target of C's assert rows (J12): a branch whose target is SINK is unsatisfiable when taken
  (`next.pc.static_target_bound`) and falls through to pc4 otherwise. the base protocol's 64-bit `target` also
  serves AUIPC (mode TARGET); in Jolt **AUIPC compiles to mode IMM** with imm = pc_A + sext(imm20 ≪ 12) (mod 2^64),
  a per-row constant, so `target` holds only control targets (64 → w_pc + 1 bits per row, J9.3's slot budget);
- `odd` (1 bit): 1 exactly on pool rows;
- `halt_ok` (1 bit, J3.2 item 7; A's definition): 1 exactly on live guest rows of single-row instructions other than a
  JALR with rd = rs1 ≠ x0 (J5.7's boundary reads it at cycle T − 1).

**Jolt W vector (normative order; J8.4: "J9 lays it out").** Each field low bit first, in this order: `live` (1),
`strap` (1), `scause` (4), `ebreak` (1), `last` (1), `ra1` (7), `ra2` (7), `wd` (7), `use_imm`, `sub`, `sgn`, `jump`,
`jalr`, `br_eq`, `br_lt`, `br_inv` (1 each), `mem` (1), `store` (1), **`ld`** (1, J6.3), `m1`, `m2`, `m3` (1 each),
`mode` (the base protocol's 12 modes, then C's ADVICE and ANDN: 14), **`xr`** (1, C's J11), **`odd`** (1), **`halt_ok`** (1),
`imm` (64), `pc4` (w_pc + 1), `target` (w_pc + 1), `mop` (16): 124 + 2(w_pc + 1) + 16 bits, 186 at w_pc = 22.
Every single-bit field and `mode` lie in W bits 0..59, inside **rom0 = W bits 0..127**, so the definition layers' κ
sites over rom0 (as in the historical RV64IMAC protocol) cover `ld`, `store`, the new modes, `xr`, `odd` and `halt_ok` and no new κ site arises (J13.3).
The ROM blocks are rom0 (W 0..127), **rom1** and **rom3** = `mop` (16). **rom1 is a 64-column block for every
w_pc** (J4.4 item 2): its first 2·w_pc − 2 columns are W 128 .. (W − 17), the tail of `pc4` and `target` (16 at
w_pc = 9, 42 at w_pc = 22, 58 at w_pc = 30), followed by zero W columns up to 64. So the z bases below and the
ledger's table groups (128, 64, 16, 8, 8, 4) hold at every w_pc. Jolt has no counterpart of the base protocol's rom2 because this tail fits in
64 columns for every admitted w_pc ≤ 30 (with C's and A's fields as above). C's shift-Router kinds 6 and 7 use q_kind's two unused
columns; the Router selectors are the base protocol's q_kind (8), q_ld (8), q_st (4).

**CPU rows of the PC (Jolt).** the base protocol's rows of step 6 (`next.pc.*`, `datapath_rv64imac.build_cycle`), amended as follows;
pcn is the next state's pc (P_W bits), s the adder's sum (64 bits), [x] the zero extension of x[0:w_pc] to P_W bits
(J4.4 item 3: whether P_W > w_pc or P_W = w_pc; bit w_pc of `pc4` and `target`, the out-of-window marker, is read
by the two bound rows below, and bit w_pc of `pc4` also by LINK, which reads all w_pc + 1 bits), and
retire, control, retire_jalr are the base protocol's committed columns:
- `next.pc.hold`: (1 ⊕ retire)·(pcn ⊕ pc) = 0 (P_W bits);
- `next.pc.sequential`: (retire ⊕ control)·(pcn ⊕ [pc4]) = 0, and `next.pc.sequential_bound`:
  (retire ⊕ control)·pc4[w_pc] = 0;
- `next.pc.static_target`: (control ⊕ retire_jalr)·(pcn ⊕ [target]) = 0, and `next.pc.static_target_bound`:
  (control ⊕ retire_jalr)·target[w_pc] = 0;
- `next.pc.jalr_target`: retire_jalr·(pcn ⊕ (0, s[1:w_pc], 0^{P_W − w_pc})) = 0, and `next.pc.jalr_target_bound`:
  retire_jalr·(s[w_pc:64] ⊕ code_base[w_pc:64]) = 0. Since code_base ≡ 0 (mod 2^w_pc), s − code_base and s agree on
  bits 0..w_pc − 1, so the JALR successor's fetch coordinate is (s − code_base)[0:w_pc] with bit 0 cleared, and a JALR
  target outside the window is unsatisfiable;
- **`fetch.parity`** (new F2 row, unconditional): pc[0] ⊕ rom.odd = 0;
- `fetch.pc` (Shout's address claim, J9.4): pc[1 : w_f + 1], i.e. pc bits 1..w_f: D.pc bits 1..min(15, w_f), then, when w_f ≥ 16, D.pc_hi bits 0..w_f − 16;
- **LINK** (mode LINK): wv = code_base | pc4 (64 bits; an F2-linear constant since pc4 < 2^31). On a guest row
  pc4 = pc_F + len, so LINK is Jolt's pc_A + len. On a sequence row pc4 is the next pool row's coordinate (J9.2), so
  sequences do not use LINK (P4J.3); a template that needs pc_A or pc_A + len as a value uses mode IMM, whose imm the
  builder fills (J3.2 item 3);
- mode TARGET: no Jolt row sets it (premise P_T); its circuit row stays and is never selected.

Every other the historical RV64IMAC protocol row is unchanged by this section (A's and C's sections amend others). The rows above are the base protocol's
rows with w_pc in the bounds, P_W in the equalities, a w_pc + 1-bit `pc4` and `target`, the JALR bound against
code_base and LINK offset by code_base; `fetch.parity` is the only new row (R2: 81 → 82 rows before A's and C's,
padded to 2^7; J13). **Packed F128 rows**: Spartan's kernel packs a row's B and C words into 64-bit
lanes, so an F128 row holds at most 64 members; the `retire_jalr` group (`next.pc.jalr_target` and its bound) has
P_W + 64 − w_pc members (64 + (P_W − w_pc), i.e. 65 to 71, when P_W > w_pc; 66 at w_pc = 22). The generator splits a group of more than 64 members across rows, each with the group's guard, and the
rows' conjunction is the group's equation, so the relation is unchanged. Jolt then has 23 packed F128 rows when
P_W > w_pc (22 otherwise), still padded to 2^5 as the base protocol's 22: the F128 row phase keeps 5 rounds, τ keeps n + 12
elements, and no site, z base or committed bit changes. The count is the generated manifest's (J4.4).

**No public output in Jolt.** the base protocol's `public.output` z block (64 columns) and its row
`public.output` ((halt ⊕ ebreak_fires)·(rv1 ⊕ pubout) = 0: a0 at EBREAK) are **removed** from the Jolt circuit.
Jolt's outputs are final-RAM words (J6.4) and no Jolt cycle halts or fires an EBREAK trap (J5.7, P_noTrap), so the
row is vacuous there; Spartan's verifier has no public block to evaluate in Jolt (the statement has no public
output word, J4.3).

**Witness layout (z).** D.pc_hi adds a direct block `direct.state.pc_hi` (w_hi columns) and the Next map a virtual
block `next.pc_hi` (w_hi columns); Spartan's Z_b claims on them go to Mosaic and to Next (μ's second element: Next
batches (pc, pc_hi, cause, halt) in this order, J13.3).
Jolt's z blocks, placed by `layout_rv64imac.py`'s rule (sizes descending, then rom3 and mcov), are the base protocol's without
`public.output` (−64) and `rom2` (−4: J9.1's W layout puts the tail of `pc4` and `target` in rom1), plus the two PC
blocks (+2·w_hi). A's `acc_ld` and `acc_st` are **not** z columns (J6.3): they are defined only in
DL-A, no CPU row reads them and Spartan sends no Z_b on them. **Tie rule:** a Jolt block of a size the historical RV64IMAC protocol already has is
placed after the base protocol's blocks of that size, state before next. The bases:
rom0 0 (128); the ten 64-column blocks 128..767; ramaddr 768 (32; 17 ≤ L ≤ 32); the 16-column blocks state.pc, rest1,
mode_guard (14 modes + the M column: 15 used), next.pc, then (w_hi = 16) state.pc_hi, next.pc_hi; the 8-column blocks
ra1, ra2, wa (7 used each), then (w_hi = 8) state.pc_hi, next.pc_hi; cause, static_cause, next.cause, then (w_hi = 4)
the PC pair (4); rest2, then (w_hi = 2) the PC pair (2); halt, rest3, next.halt, const, then (w_hi = 1) the PC pair (1);
then rom3 (16) and mcov (1). **The last used column is 944 (w_hi = 8) or 960 (w_hi = 16)**, and at most that for
w_hi ≤ 4, so **z stays within 2^10 columns for every admitted
w_pc ≤ 30**, and Spartan's inner rounds stay 10 (J13.3). With `public.output` kept, w_hi = 16 would put mcov at 1024.
The Jolt generator asserts `z_bits == 10` and these bases (J9.6).

## J9.2 Guest rows, sequences and the pool; premises

**Guest rows (J3.2 item 1).** Slot j < J_G is **live** iff pc_A = code_base + 2j is in [text_start, text_end), Jolt's
execution decoder accepts the instruction at pc_A (`jolt_eei::decode::instruction(.., When::Execute)`; a compressed
parcel is expanded, `rvc::expand_rvc`) and all its bytes lie in [text_start, text_end). A live slot holds:
- for a **single-row instruction** (an RV64IMC instruction with Jolt's semantics, J5; a single-row mode of C, J12;
  or a one-row template of A, J8: `CSRRS rd, c, x0`, EBREAK, FENCE): its one-cycle row, with pc4 = pc_F + len (len ∈ {2, 4}, or the marker), `halt_ok` as J9.1, `odd` = 0, and
  for a control row `target` = the static target's fetch coordinate, or the marker (SINK) when the target is outside
  the window or the row is an assert (C's single-row asserts, J12);
- for a **multi-row instruction** (a template of A, J8, or C, J11/J12; J3.2 item 2): the template's **entry row**
  (below), with `halt_ok` = 0, `odd` = 0.

Every other slot is a zero row (not live): outside the text, undecodable at execution, straddling text_end, or
**holding a phantom inline word** (below). Fetching it is unsatisfiable (`fetch.live_slot`: (1 ⊕ halt)·(1 ⊕ live) = 0,
and no Jolt cycle is halted, J5.7). An undecodable slot is the tracer's `Decode` fault (J5.5); a slot outside the
text or straddling text_end is unsatisfiable **by design** (J5.5 item 1: the tracer runs code there, the proof uses
the fixed image). A slot inside a
32-bit instruction is otherwise compiled from the parcel there, as the tracer decodes a jump target there.

**Instruction starts and phantom inline words (N9, J5.6).** The **instruction starts**
are exactly the PCs at which Jolt's `decode_elf` emits an instruction (`jolt:crates/jolt-program/src/image/elf.rs`,
`decode_elf`, `merge_ranges`, `decode_text_section`):
1. the **executable ranges** are [address, address + size) of every section of the **admission image** (J5.3) at or
   above `RAM_START` whose kind is text (`SectionKind::Text`), sorted by start and **merged** where one starts at or
   before the previous one's end (`merge_ranges`: overlapping or adjacent sections form one range, so an instruction
   may straddle a section boundary);
2. each merged range [a, e) is swept from a over the admission image's bytes (zero where no section supplies one): at
   offset s, if the halfword h at s has low bits ≠ 11, then s is a start iff h ≠ 0 (a zero halfword is padding, not a
   start) and the sweep moves to s + 2; otherwise s is a start (a 32-bit word) and the sweep moves to s + 4;
3. the **instruction-start map** is the set of all starts of all merged ranges.
**Its encoding** (bound by the full-mode program key, J4.2 item 2): `digest_framed(magnetar/jolt/instruction-starts,
[ranges, bitmap])`, where `ranges` is the number of merged ranges (u64 LE) followed by each range's start and end
(u64 LE each, in ascending order), and `bitmap` has **one bit per guest slot** j < J_G (J9.1: pc_A = code_base + 2j),
bit j (byte j ≫ 3, bit j & 7, little-endian) set iff code_base + 2j is a start, zero-padded to
a whole byte (⌈J_G/8⌉ bytes). The bitmap is indexed by guest slot, not from text_start, so it names the even starts
whatever the parity of text_start. A start at an odd address (a sweep from a range beginning at an odd address) has no
bit: guest PCs are even (J9.1; pool rows are rows of their own, not guest addresses) and N9 is about even PCs, so the
table depends only on the even starts and the ranges. Key test: an ELF whose lowest executable section is padding-only at an odd address, followed by
an even-addressed section with the entry and two sites of one inline kind; an admission-only overlay suppressing
either site (same runtime bytes, merged ranges, entry, operation set and pool size) must give a different key. In
committed mode the table, and with it the live set, is fixed by C_P (Premise K).

A **phantom inline word** is a slot whose 32-bit word is an inline word (opcode 0x0B or 0x2B with a key of the inline
set, J11.1) at an even PC that is not an instruction start. Its slot is a zero row: a jump into the middle of an
instruction that lands on an inline word is unsatisfiable (Jolt's bytecode holds only the sweep's instructions, so
Jolt cannot prove it either; J5.6 N9, J18). Its template is not instantiated, so it adds no pool rows: without N9 every
phantom word would add its whole template (up to 3,311 rows) to the pool, and phantom words occur by chance inside
other instructions' encodings in any large text. A slot inside an instruction that holds any other word is compiled as above (PIOP-B2, J18).

**Templates (J3.2 items 2-4).** A template is a list of rows r_0, r_1, …, r_m (m ≥ 1; a one-row template, m = 0, is a
single-row instruction above) over the RV64IMAC protocol's row kinds and C's
modes, with symbolic operands (rd, rs1, rs2, imm, pc_A, len), instantiated **per instruction**: at every guest slot
holding the instruction (A's templates, and C's: J11 instantiates every inline per call site, Jolt's bytecode model).
It has one exit kind:
- **(a) sequential:** r_m is not a control row, or is a SINK branch; the instruction continues at pc_A + len;
- **(b) register jump:** r_m is a JALR row (`jump` = `jalr` = `use_imm` = 1, imm = 0, rd = x0) on a register cell the
  template names (A: ECALL → v34 mtvec, MRET → v36 mepc, J8).
Rows r_1..r_m are **sequence rows**. Any row r_i with i < m (the entry included) may be a **SINK branch**: a
conditional branch row (`br_eq` or `br_lt`, possibly `br_inv`; `jump` = `jalr` = 0) with `target` = SINK. A's and C's
asserts are such rows (A's LR/SC range check `BLTU rs1, 2^31, SINK` as the second row, J8.3; C's VirtualAssert*
rows, J12): taken, they are unsatisfiable; not taken, they fall through.

**Instantiation and placement (normative: the table is a deterministic function of Π and the templates).** Walk the
live guest slots in increasing j. For a multi-row instruction at slot j: substitute the operands (memory rows get the
biased immediate imm + c_ram and their `ld`/`store` bits, J3.3; P_mem); r_0 is the guest row at slot j; r_1..r_m take
the next m free pool indices p_1 < … < p_m (the pool fills from J_G upward: sequences in slot order, rows in template
order). Then pc4(r_0) = 2p_1 + 1, pc4(r_i) = 2p_{i+1} + 1 for 1 ≤ i < m, and pc4(r_m) = 2j + len (for exit (a) the
successor; for (b) unused, r_m being a control row). R_pool is the number of pool rows so placed; J_G + R_pool
determines w_f (J9.1). **Targets:** a non-SINK static control row's `target` is the fetch coordinate of
pc_A + its imm (the marker when that lies outside the window); a SINK row's `target` is the marker; every other row's
`target` is 0. Non-SINK static control rows occur only on guest slots, where the PC is pc_A (inside a sequence P4J
admits only non-control rows, SINK branches and the exit JALR), so this is the target `next.pc.static_target` takes;
EBREAK's row (imm 0) targets its own slot, the self-jump of J8.5. **Register fields** (the table and C_P
hold every field, and in full mode the verifier is given the table key generation builds, so unread fields are
pinned too): on a guest row
ra1 and ra2 are the (expanded) 32-bit word's bits 15..19 and 20..24 and wd its bits 7..11 when the row writes
(mode ≠ 0), else 0, whatever the operation reads (the RV64IMAC protocol's `rom::decode` and `rom::i_row`), except that an M word's row
(the M extension's M2) has ra1 = rs2, ra2 = rs1 and wd = rd with mode 0, as it writes through `mop` (the M
extension's `rom::m_row`, which `rom::jolt_row` emits for an M word); on a template row (A's J8,
C's J11 and J12, the entry included) a register field the row's operation does not read is 0 (ra2 of an
immediate-operand row, ra1 and ra2 of an IMM row) and wd is 0 when the row writes nothing. C's other template-row fields are
pinned where they are defined (J11.3's M and SRAI rows, J11.4's kind-6, kind-7 and ADVICE rows, J12's no-op and guest
assertion rows). Where it says "every other field 0", the placement fields `odd`, `halt_ok`, `pc4` and `target`
are excepted: this section and J3.2 item 7 set them.

**Premises (Jolt).** The table builder enforces every premise, fail closed, at key generation in both modes (J9.3):
`table::premises::check` checks each row's fields (as P2J's one-hot `mop` and P_mem's flags), and the row
constructors establish what the checks take as given (the c_ram bias of P_mem's immediates, which `mop` bit an M
row's decoded operation sets); the verifier is given the result (full mode: the table, whose cached header and row count
`check_derived` compares with the key; committed mode: the key, Premise K), and that it is key generation's is the
obligation of the party that runs or trusts key generation. They replace the base protocol's P2-P5 in
Jolt; P1 and P2′ are the base protocol's.
- **P1** br_eq·use_imm = 0. **P2′** q_st < 16.
- **P2J (M rows).** `mop` is one-hot over the 13 operations or 0 on every row; a guest M row is the M row of its
  instruction (the M extension's M2); a sequence row is an M row only if its template says so (C's inlines). The operation set P is
  the OR of `mop` over the whole table, pool rows included, so the binding of the M extension's M15 is unchanged.
- **P3J (guest rows).** On every live guest row: `odd` = 0; on the row of a single-row instruction pc4 is pc_F + len
  or the marker, and `halt_ok` = 1 unless the row is a JALR with rd = rs1 ≠ x0; every static control target the
  circuit can take (any of `jump`, `br_eq`, `br_lt`, `br_inv` set and `jalr` clear) is even or SINK (the marker).
- **P4J (sequences).** For every instantiated sequence (entry r_0 at slot j, rows r_1..r_m at pool indices
  p_1..p_m):
  1. the entry r_0 is live, non-control or a SINK branch, `halt_ok` = 0, with pc4 = 2p_1 + 1;
  2. every r_i (i ≥ 1) is live with `odd` = 1, `halt_ok` = 0 and `last` = 1; for i < m it is not a control row or is
     a SINK branch, with pc4 = 2p_{i+1} + 1; r_m ends by its exit kind ((a): non-control or a SINK branch,
     pc4 = 2j + len; (b): the JALR row above);
  3. no sequence row is a LINK row; no row of a sequence (entry included) sets `strap` or `ebreak`;
  4. every pool row lies in exactly one sequence; no static target in the table is odd (every static target is even
     or SINK);
  5. m ≤ MAX_SEQ = 3,310, a spec-version constant: the longest template of A and C has 3,311 rows
     (NTT64_I32_POINTWISE_DOT6, J11.1's table T0; J4.4) (the base protocol's bound is 11).
- **P5J** (J3.1, per row class): a row compiled from a plain instruction (the one-cycle row of
  an RV64IMC instruction or of a single-row mode of C) addresses cells 0..31 only; every row of an instance of A's
  templates (J8; the entry at the guest slot and the one-row templates included) addresses only x0, the instruction's
  operand registers and the cells its template names, and only these templates name cells 32..39; every row of an
  instance of C's templates names only x0, the site's operands and cells 40..127; within an instance, a row reads a
  cell in 40..127 only after an earlier row of the same instance wrote it. J3.1 is the normative statement.
- **P_mem** (J3.3): `mem` = 1 iff `ld` ∨ `store`; every memory row's imm carries c_ram.
- **P_T**: no row sets mode TARGET. **P_noTrap** (Jolt, with J5.7): no row sets `strap` or `ebreak` (EBREAK and
  ECALL compile as A's rows, J8.5).
- **P_zero**: a zero row has every W field 0 (so `live` = `odd` = `halt_ok` = 0).
- **P_entry** (with A's J5.7 and J14 Π1): `e_entry` is even, lies in [text_start, text_end), is an
  instruction start of the sweep (above; Jolt's prover likewise needs the entry to be a sweep instruction, its
  `entry_bytecode_index`; J5.7, J14 Π1, J18) and its slot is live. The table builder refuses Π otherwise (a typed error
  at key generation, in both modes). Before the transcript the verifier checks only that the key's `e_entry` is even
  and lies in [text_start, text_end) (Π1); that it is a sweep start on a live row rests on the key being key
  generation's (J9.3: the obligation above in full mode, Premise K in committed mode). Lemma J9.1's base case uses it: pc(0) = e_entry − code_base is an even
  coordinate below 2^w_pc whose row is a live guest row.

**Lemma J9.1 (fetch parity).** In a satisfying Jolt assignment, for every cycle t: either (i) pc_F(t) is even and
the row at index pc_F(t)[1 : w_f + 1] is a live guest row, or (ii) pc_F(t) is odd and cycle t executes row r_i (i ≥ 1)
of one sequence instance, entered at the last cycle t′ < t with an even pc_F, with t − t′ = i, the cycles in between
executing r_1..r_{i−1} in order.

*Proof.* Induction on t. t = 0: pc(0) = e_entry − code_base (J5.7's boundary) is even and in the window (P_entry), and
`fetch.live_slot` with `fetch.parity` makes its row a live guest row (zero rows are not live; pool rows have
`odd` = 1 ≠ pc[0] = 0). Step from a cycle that retires (no Jolt cycle halts, J5.7): the successor is pc4, the static
target or the JALR target (rows `next.pc.*`). A taken SINK branch is refuted by `next.pc.static_target_bound` (SINK's
bit w_pc is set), so a SINK branch's successor is its pc4. From (i): pc4 is pc_F + len (even), the marker (refuted by
`sequential_bound`) or 2p_1 + 1 of the row's own sequence (P4J.1); a taken static target is even (P3J); a JALR target
has bit 0 cleared. An even successor with index j′ fetches a live guest row: if its row is a pool row, `odd` = 1
refutes `fetch.parity`; a zero row refutes `fetch.live_slot`. An odd successor 2p_1 + 1 fetches pool row p_1 (Shout
authenticates the row at index p_1), r_1 of the sequence just entered (P4J.1, P4J.4: no other row's pc4 or target
reaches it). From (ii) with i < m: r_i's successor is pc4 = 2p_{i+1} + 1, row r_{i+1} of the same instance (P4J.2).
From r_m: exit (a) goes to the even 2j + len, (b) to an even JALR target, each a live guest row as above. ∎

*Consequences.* Guest code reaches a pool row only through its entry; no guest JAL, branch or JALR (including one
through a register the guest forged) lands inside a sequence, and a target past the text or on an undecodable slot is
unsatisfiable (J3.2 item 5): on an undecodable slot as the tracer's `Decode` fault, past the text by design (J5.5
item 1). Register isolation (P5J), the template lemmas (A's J8,
C's J11 and J12) and Lemma J9.1 together refine a sequence instance to its guest instruction, as the RV64IMAC protocol's Lemma P with
P4/P5 does for its A-extension sequences (eei.md, the RV64A section). What differs from the historical RV64IMAC protocol: the pool is a contiguous region of
halfword indices executed at odd PCs instead of odd byte rows interleaved with the even ones, which halves the table
(2^w_f halfword rows instead of 2^(w_f+1) byte rows) for one ROM bit (`odd`) and one F2 row; no committed bit is added
(pc[0] is committed in the historical RV64IMAC protocol too).

## J9.3 Program modes: full program and committed program

The **program mode** is a field of the program key (J4): 0 = full program (the verifier is given the table key
generation builds), 1 = committed program. Both run the same Shout stage (J9.4) on the same table; they differ in who evaluates the table at
Shout's address point and the image at RAM's.

**Full program (mode 0).** Admitted only for w_f ≤ 15 (at most 2^15 rows, the base protocol's table size counted in halfwords)
and an image of at most 2^13 doublewords (the base protocol's public-memory cap, RV64IMAC C1). Key generation builds the table from Π and the
templates (J9.2, premises fail closed). The verifier is given that table and the image with the key: `check_derived`
compares the table's cached header (w_f, J_G, R_pool, P) and its row count 2^w_f with the key's, without refolding the
rows, and that the table and the image are key generation's from Π is the obligation of the party that runs or trusts
key generation. The verifier evaluates every Shout value V_i (J9.4) and the image term (J9.5) itself,
as the base protocol's verifier does (one pass over the rows with the eq table of r_k). No program slot. Outside these bounds mode 0 is a
typed refusal before the transcript (J14.4).

**Committed program (mode 1).** Any admitted w_f; the mode for every program beyond full-program mode's bounds. The **program slot** (J10.1:
role Program, lifetime Preprocessed) holds one bit polynomial Prog whose components are placed by G's placement rule
(the M extension's M12: sizes descending, ties in the order below; power-of-two components pack without gaps):
- **the table's column groups**, each a component Prog.X(f, k) of 2^(w_f + c_X) bits for row k ∈ {0,1}^w_f and
  column f ∈ {0,1}^c_X: the ROM blocks of Jolt's W vector (J9.1: rom0, 128 columns; rom1, 64; rom3 = `mop`, 16)
  and the Router selectors q_kind (8), q_ld (8), q_st (4): the column groups Shout's claims name (J9.4);
- **the image component** Prog.img(b, j) for b ∈ {0,1}^6, j ∈ {0,1}^M: Img′ of J9.5 (2^(M+6) bits, with M of
  J9.5's aligned block: ⌈log2 N⌉ when N ≤ 2^w, up to ⌈log2 N⌉ + 1 otherwise).

Its **logical** variable count is n_P = ⌈log2(Σ component sizes)⌉ (the slot is zero above its components): the
program key binds this n_P (J4.2 item 5), the slot's Mosaic runs over it (J10.4), and only the commitment and the PCS
claim use the raised count c_P = max(n_P − 7, c_min(B)) carriers (J10.5). **Budget.** With the narrowed `pc4` and `target` of J9.1 the W vector has
212 − 81 + 2(w_pc + 1) + 2 bits (`odd`, `halt_ok`) plus A's (`ld`; 3 more register-field bits) and C's (two mode
bits, ADVICE and ANDN, and the W bit `xr`; J11, J12); at w_pc = 22 that is 179 + 4 + 3 = 186. The column groups then
take rom0 (128) + one 64-wide block (the 42 W bits between rom0 and `mop`) + mop (16) + the selectors (20; C's
shift-Router kinds 6 and 7 use q_kind's two unused columns) = **228 bits per row**, and an image block of
2^M ≤ 2^(w_f−2) doublewords (J9.5's M; 2^(w_f+1) bytes, the code window's size) fits in the remaining 16 bits per row:
n_P = w_f + 8; a larger block raises n_P by the placement rule. If C's fields push the bits between rom0 and `mop` past 64, that block becomes 128 wide and
n_P = w_f + 9 (one doubling); J13's ledger takes n_P from the merged schema. At w_f = 21 with an image
of at most 2^19 doublewords (M = 19, a block of 2^25 bits): table 228·2^21 bits → **n_P = 29, 2^22 carriers**.

**Key generation.** Whoever builds the verifying key runs the table builder on Π (J9.2, every premise fail closed),
forms Prog and commits it under the parameter set's backend on the slot's certified row: C_P = Commit(Prog). The
**program key** (J4.2) holds Π's digest fields, w_f, J_G, R_pool, the program mode, n_P (0 in full mode), the
operation set P (the OR of `mop` over the whole table, pool rows included: P2J) and the canonical encoding of C_P. The
verifier (`e2e::verify`, the program key in its public input) takes P from the key in both modes: in full mode the
table it is given carries P in its header, which `check_derived` compares with the key's, the table's provenance being
the obligation above; in committed mode it has no table and relies on Premise K (the image's real P selects the M
circuit, J4.1 item 6, and stays bound in the key; ℓ selects whether the M stages run, J2.3 and J13.2). The commitment is deterministic, so anyone holding Π can recompute and audit it. A program key is tied to one
backend (J10.3).

**Premise K (honest program key).** The verifier trusts its program key as it trusts Π: C_P commits to the Prog the
builder produces from Π. This is the trust Jolt's preprocessing has (`jolt:crates/jolt-prover/src/akita/
preprocessing.rs` `preprocess_committed`: the verifier preprocessing carries the bytecode and program-image
commitments). Under Premise K and the PCS's binding (J10.5), every opening claim on the program slot is a claim on
that Prog. A forged program key names a different program; it is not a soundness break of this one.

**Prover data.** The prover keeps Prog (or recomputes it from Π: one table pass) and the
backend's prover data for C_P (`Precommitment`, `pcs/mod.rs`).

## J9.4 Shout (Jolt) and the sparse prover

**Table and address.** Rows k ∈ {0,1}^w_f (J9.1, J9.2), column groups as in J9.3. The address of cycle t is
a(t) = pc(t)[1 : w_f + 1] (pc bits 1..w_f: D.pc bits 1..min(15, w_f), then, when w_f ≥ 16, D.pc_hi bits 0..w_f − 16), RA(k, t) = eq(k, a(t)). Fetch parity is a
CPU row (`fetch.parity`, J9.1), not part of Shout.

**Claims.** As in the historical RV64IMAC protocol (README 5.8, 5.0 "Taking"): the stage takes every pool claim on the table's column groups (the
ROM blocks and q_kind, q_ld, q_st), in pool order; claim i is on column group X_i at (η_i ‖ r_ti),
η_i ∈ K^{c_{X_i}}. In Jolt that is **11 claims without an M table (ℓ = 0) and 12 with**: Spartan's rom0,
rom1 and rom3 (Jolt has no rom2 block, J9.1), the three Router selectors, rom0 from DL-A, DL-B and DL-C, rom3 from
DL-C, the boundary's `halt_ok` claim on rom0 at cycle T − 1 (J5.7), and rom3 from the M Router when ℓ ≠ 0 (J13.3
lists them in order). In this frontend ℓ = 0 is admitted for every P, and the honest prover takes it iff the run has no
M cycle (J2.3); the RV64IMAC protocol requires the Router claim whenever P ≠ 0.

**Protocol.** The verifier samples γ ∈ K^m (one site). One sumcheck proves Σ_i γ_i v_i = Σ_{k,t} RA(k, t)·W(k, t),
W(k, t) = Σ_i γ_i·eq(r_ti, t)·X̃_i(η_i, k), over k (**w_f rounds**, degree 2), then t (n rounds, degree 2), ending at
(r_k, r′_t). The prover sends RA(r_k, r′_t), then, **in committed mode only**, the values V_i = X̃_i(η_i, r_k) for
i = 1..m in claim order. The verifier checks the final claim e = RA(r_k, r′_t)·Σ_i γ_i·eq(r_ti, r′_t)·V_i; in
full-program mode it computes each V_i itself (one pass over the 2^w_f rows with the eq table of r_k, the base protocol's
`shout::column_sums`).

**Outputs.**
- RA(r_k, r′_t) → one product tree with **w_f leaves** (D_S = 2^⌈log2 w_f⌉: 8 for w_f = 8, 16 for 9 ≤ w_f ≤ 16, 32 for
  17 ≤ w_f ≤ 29), one group; its leaf claims are Mosaic claims on pc bits 1..w_f: D.pc bits 1..min(15, w_f), then, when w_f ≥ 16, D.pc_hi bits 0..w_f − 16, in increasing bit.
- Committed mode: for each i, the claim Prog.X_i(η_i ‖ r_k) = V_i on the program slot, appended to the slot's list
  (J10.4) in claim order.

**Soundness.** The stage is the base protocol's Shout with a table of 2^w_f rows; its sumcheck's soundness is parametric in the
address width (README 5.8; TeX Section `sec:trees` and Theorem `thm:frontend`). In committed mode the verifier's own
evaluation of V_i is replaced by the prover's values and their opening claims on the program slot, discharged by the
per-slot Mosaic (J10.4) and the PCS (J10.5) under Premise K: a false V_i survives only if the slot reduction's or the
opening's sites fail (J13) or the PCS binding breaks. One-hotness of RA over the w_f committed address bits is the
product tree's, as in the historical RV64IMAC protocol (Booleanity is free for committed bits over GF(2)).

**Sparse prover (informative; prover-only, the transcript is the dense prover's).** The cost splits into a
trace-dependent part and a table part:
- *Histograms.* For each distinct cycle point r_(q) among the claims, H_q(k) = Σ_{t: a(t) = k} eq(r_(q), t) over the
  support S = {a(t)} (the executed rows, typically far fewer than the 2^w_f table rows): one pass over the
  trace, O(T) time and O(|S|) memory per point, in a sorted or hashed map. (the base protocol's prover keeps a dense bucket per
  (parity, PC) per thread: 2^16 each; at 2^21 rows that would be 32 times the memory per thread.)
- *Table values.* V_q(k) = Σ_{i: t_i = r_(q)} γ_i·X̃_i(η_i, k) for every row k: one pass over the 2^w_f rows, adding
  the eq(η_i, ·) weight of every set column bit: O(2^w_f·W) bit operations, independent of T (the base protocol's verifier
  pass, parallel over rows).
- *Address rounds.* The w_f rounds of Σ_k Σ_q H_q(k)·V_q(k). The histograms fold sparsely while their support is below
  2^(w_f − round); the V_q fold densely, since a round polynomial needs V at the siblings of the support and the final
  V_i(r_k) needs the whole table. Total O(|S| + 2^w_f) field operations per distinct point. The table part is
  unavoidable for a prover that ends at a random address (Jolt's bytecode read-raf checking and its claim reduction
  are O(K) too).
- *Cycle rounds.* RA(r_k, t) = eq(r_k, a(t)) read from the eq table of r_k at a(t): the base protocol's n rounds.
- *Committed values.* The folds above combine the claims of one cycle point with their γ
  coefficients, so they do not give the individual V_i. After the address rounds the prover computes the m values
  V_i(r_k) = X̃_i(η_i, r_k) by one more pass over the 2^w_f rows with the eq table of r_k (the base protocol's verifier pass,
  `shout::column_sums`: for each row, add eq(r_k, k) to the sum of every set column, then O(w_i) per claim), or keeps
  one fold per claim instead of per point. Either costs O(2^w_f·W) bit operations more, independent of T (J17).
- *Siblings and memory* (the analogue of J6.6's region-term note). The folds of V_q never assume a zero
  sibling: V is a table value, nonzero at rows no cycle fetched, so every fold reads both children (only H_q, the
  histogram, is zero off the support). The dense V_q take 2^w_f K elements per distinct cycle point (16 B each: about
  200 MB at w_f = 21 with six points, 50 GB at w_f = 29). Above w_f ≈ 24 the prover does not materialize V_q.
  **Streaming schedule.** The table is read in blocks of 2^b rows, aligned to
  the variables the first address rounds bind, so a block folds on its own through b rounds; the schedule streams the
  first **s ≤ b** rounds. For each round j = 1..s:
  1. the prover streams every block, rebuilds its V_q rows from the program (O(2^b·W) bit operations), folds them
     with r_1..r_(j−1) and adds the block's part of round j's polynomial;
  2. a **barrier**: round j's message is complete only after every block has contributed; it is absorbed and r_j is
     drawn;
  3. for j < s the folded blocks are dropped and recomputed in the next pass; **pass s keeps them** (each block folded
     with r_1..r_(s−1): 2^(w_f − s + 1) entries per point in all), and after the barrier folds them with r_s.
  After round s the folded table has 2^(w_f − s) entries per point; it is stored and the remaining rounds run densely.
  The cost is s passes over the table, O(s·2^w_f·W) bit operations, with a peak of O(2^b + 2^(w_f − s + 1)) K
  elements per point (during pass s). At w_f = 29 with s = 5 that is five passes and a peak of 2^25 entries per point
  (one more pass instead, folding with r_1..r_s, would keep the peak at 2^(w_f − s)). The histograms H_q fold sparsely as above.
  **The eq table of r_k** for the cycle rounds and the committed-value pass is **factored**:
  eq(r_k, k) = eq(r_k^lo, k_lo)·eq(r_k^hi, k_hi), with two tables of 2^⌈w_f/2⌉ and 2^⌊w_f/2⌋ entries (2^15 and 2^14 at
  w_f = 29: 768 KiB), so each read is one product. A dense 2^w_f table would be 8 GiB at w_f = 29.
  Implementation obligation: the streamed schedule and the factored table at every w_f > 24, with peak prover memory
  reported at w_f = 21 and at the largest admitted w_f (J17).
- *GPU.* Histograms by sort-and-reduce or atomics (GPU-acceptable); the table pass
  and the folds are dense and data-parallel (GPU-good). No CPU-only choice.

## J9.5 The image term of M0

The program image is the initial memory of [code_base, code_base + program_size) (J5.3; `jolt_eei::image::Image`:
the loaded sections at or above `RAM_START`, zero elsewhere): N = ⌈program_size/8⌉ doublewords at window word indices
[ram_w, ram_w + N), ram_w = 2^w the biased word index of `RAM_START` (J6.1: the I/O block is 2^w doublewords ending
at `RAM_START`). img_i(b) is bit b of doubleword i (little-endian), i < N.

**The aligned block.** M is the least integer with ⌊ram_w/2^M⌋ = ⌊(ram_w + N − 1)/2^M⌋, and a₀ = ⌊ram_w/2^M⌋·2^M; so
[ram_w, ram_w + N) ⊆ [a₀, a₀ + 2^M). Since ram_w = 2^w: if N ≤ 2^w then M = ⌈log2 N⌉ and a₀ = 2^w (the image is
aligned to its own power-of-two size); if N > 2^w then a₀ = 0 and M = ⌈log2(2^w + N)⌉ ≤ ⌈log2 N⌉ + 1 (the block also
covers the I/O block, where the image term is zero). Img′(j) = img_{a₀ + j − ram_w} if ram_w ≤ a₀ + j < ram_w + N,
else 0, for j ∈ [0, 2^M). M ≤ L is required (the image lies in the window; J6.1's L range ensures it).

**The term** (J3.3 item 5), for r_k ∈ K^L and ν ∈ K^6:
  M̃0_img(ν, r_k) = eq(r_k[M:L], a₀ ≫ M) · Ĩmg′(ν, r_k[0:M]),
where eq(r_k[M:L], a₀ ≫ M) = Π_{i=M}^{L−1} eq(r_{k,i}, bit_{i−M}(a₀ ≫ M)) costs O(L). The identity is exact: M0's
image part is zero outside the block and equals Img′ inside it.
- **Full-program mode:** the verifier computes Ĩmg′(ν, r_k[0:M]) = Σ_{i<N} eq(r_k[0:M], ram_w + i − a₀)·Σ_b eq(ν, b)·
  img_i(b), O(N·(M + 64)) with N ≤ 2^13 (J9.3).
- **Committed mode:** for each value point ν_q at which RAM Twist evaluates M0 (J6.2: its two value points), the prover
  sends u_q = Ĩmg′(ν_q, r_k[0:M]) at the position J6.5 fixes, the verifier uses eq(r_k[M:L], a₀ ≫ M)·u_q as the
  term, and the claim Prog.img(ν_q ‖ r_k[0:M]) = u_q joins the program slot's list (J10.4).
- **Soundness:** an exact identity of multilinear extensions; a false u_q is caught by the program slot's reduction
  and opening, as a false V_i in J9.4.

## J9.6 Tests (implementation obligations)

Table builder (Rust, against an independent Python model of J9.2): the row index space, w_f, J_G, R_pool and the
placement order on the generality corpus (J14); every premise refused when broken (one mutation
per premise; a typed error in prover and verifier alike); AUIPC as IMM equals Jolt's value at every AUIPC of the
corpus; LINK equals pc_A + len on every guest control row. **Targets:**
- an EBREAK template (A's `JAL x0, 0`) at a slot away from code_base targets its own slot;
- a template's non-SINK JAL or branch targets the fetch coordinate of pc_A + imm;
- one whose pc_A + imm lies outside the window targets the marker;
- a SINK row targets the marker.
The tests include the generated vr40-classes guest, which halts with C.EBREAK at 0x80000b7a, and a mutant without the
relocation, which these tests kill.

Circuit (generator): `fetch.parity`, the P_W/w_pc rows and the marker for w_pc ∈ {16, 17, 21, 22, 24, 25, 30}; every
committed PC column rejected when flipped; pc bits ≥ w_pc forced to zero; no `public.output` block or row in Jolt;
`z_bits == 10` and the z bases of J9.1 for w_hi ∈ {0, 1, 2, 4, 8, 16}.

Adversarial (Rust): a JALR into a pool row (even PC, `odd` = 1); a table with an odd static target refused (P4J.4);
a branch target past text_end; leaving a sequence early (a pool row's successor forged to an even PC); a taken SINK
branch; a guest row addressing cell 32 or above; a forged V_i in committed mode (rejected at the
program slot's opening); a forged image value u_q; the program key of a sibling program (rejected by Shout or the
slot); a full-program table above 2^15 rows refused before the transcript; the marker successor at the window's end.

Prover: the sparse Shout prover's proof bytes equal the dense prover's on every test program at n ≤ 24, including a table
whose unfetched sibling rows are nonzero (no zero-sibling shortcut on V); its memory at 2^21 rows and at the largest
admitted w_f; the table pass's time.
