# RV64IMAC: IALIGN = 16, the C and A extensions

This file records the historical RV64IMAC execution model and its conformance evidence. The current prover accepts [Jolt guest ELFs](jolt.md). The guest specification cites the shared reductions in this file by section number.

Design choices this part applies:
- **One shape for A.** A 64-cell register file and a code table with one row per byte PC (pc[0:16]), so that A adds
  ROM rows and no circuit, stage or site.
- **`active` is the linear form 1 ⊕ halt** (232 committed bits, not 233), a pure linear substitution (C3).
- **IALIGN = 16 for every image.** One EEI and one protocol for all images; RV64IM images pay the same shape.
- **The Rust ROM compiler is normative for halfword rows**, as it is for M rows ([the M extension](rv64m.md) M2,
  [eei.md](eei.md) "Honest machine"). The Python reference (`tools/protocol/cpu/datapath_rv64imac.py`) stays the
  reference for RV64I rows at pc ≡ 0 (mod 4) and for the zero parcel.
- **Scope and the A mode.** This part covers the whole of RV64IMAC in one protocol: C, and A with its premises
  (P3–P5), the AMOSWAP lemma, the sequence lemmas and the reservation semantics. A is bound by one parameter-set byte,
  the A mode (C8): **both A modes are part of the protocol** (release admission stays a separate decision). A mode 1
  (RV64IMAC) proves images with A instructions; A mode 0 (RV64IMC, every A word illegal) proves images without them.
- **The reservation is Sail's aligned 8-byte granule** (C1). LR reserves addr & ~7, for either width; an SC succeeds
  iff a reservation is valid and is the granule of its own address, whatever the two widths; every SC clears it.
  Evidence: the ACT4 self-checking ELFs' signatures match Sail's, every LR/SC file included.
- **The public memory holds at most 2^13 words**, an EEI and statement constant (C1, C8). No Fiat–Shamir site depends
  on it (C7). ACT4's `I-jal-00`, whose code exceeds 2^16 bytes, is split into three ELFs (the ±8192 cases each need a
  2^14-aligned block); the image stays 2^16 bytes.
- **The image domain is explicit** (C1): a typed check that prover and verifier both run on the statement's image
  before anything is proved; the premises P3–P5 are cited by the refinement argument (C4, C5), not only consistency
  checks.

## C0. Summary

- **EEI (C1).** RV64IMAC (Zca without F/D, Zaamo, Zalrsc) on one hart with IALIGN = 16, or RV64IMC under A mode 0.
  No PC or target is ever misaligned, so there is no misaligned-PC or misaligned-target fault (cause 0). The
  register file has 64 cells: x0..x31 are architectural, x32..x63 are the A sequences' virtual registers, x63 holds
  the reservation. The public memory holds at most 2^13 words.
- **Code table (C2).** One row per byte PC (2^16 rows). An even row compiles the parcel there (a compressed parcel as
  its expansion with successor pc + 2, a 32-bit parcel with successor pc + 4); AMOSWAP is one row; every other A
  instruction is a micro-sequence whose further rows fill odd rows. Premises P3–P5 are checked fail-closed when
  prover and verifier build the table.
- **CPU circuit (C3).** active = running (the linear form 1 ⊕ halt); there are no `pc_aligned`, `active`,
  `jalr_target_bit1` or `target_fault` columns; `tmis` is unread; register fields and addresses have 6 bits; the Shout
  fetch index is pc[0:16]. **232 committed bits per cycle**, 81 F2 rows and 22 F128 rows (padded to 2^7 and 2^5).
  Every row and definition is the base circuit's under the substitution of C3.
- **Reductions (C6).** Shout's table has 2^16 rows (16 address rounds); the register Twist has K = 64 (6 address
  rounds); DL-C takes 23 claims; Mosaic takes 72 CPU claims; G's components are packed as in C3. The M stages, the
  Routers, RAM Twist, Next, the PCS and every SIS instance are the base argument's.
- **Fiat–Shamir (C7).** No new kind of site; every squeeze run within 2^-128 per query.
- **Parameter set (C8).** Spec version `magnetar/rv64imac`, domain separator `magnetar/rv64imac/1`, the circuit manifest, and
  the A mode (one byte).
- **BitZ's t rule (C7, C8; [BitZ](bitz.md) M12′).** Every BitZ instance of the M stages takes t = clamp(log₂ bits
  − 13, r₁, 23): the shapes of min(r₁, log₂ bits) up to 2^30 bits, then 2^13 folds up to 2^36 bits, so each
  instance's part of the proof stays near 150–160 KB up to n = 30. T_MAX = 23. At (t, s) = (23, 13) and (23, 14), the
  fresh-stream exponents round to −97.82 and −97.81, respectively: the largest admitted shapes (43 full-set configurations at n = 29 and 88 at
  n = 30) with one such instance have a single-proof error of 2^-97.82 at n = 29 and 2^-97.81 at n = 30; a layout with a
  pair table and a large single table runs two, and the worst admitted layout has 2^-97.81 at n = 28 ((ℓ, ℓ′) =
  (27, 28)), 2^-96.82 at n = 29 ((28, 29)) and 2^-96.81 at n = 30 ((29, 30)).
  With a cap of 22 the worst deployed-size exponent would round to −98.81 per projection and −97.81 for two, for
  about 128 KiB more proof at 2^36 bits and 256 KiB at 2^37; grinding cannot
  lower κ₀.

## C1. EEI: RV64IMAC

The RV64IM EEI of the M extension ([eei.md](eei.md)) with these changes.

**A modes.** The A mode of the parameter set (C8) selects one of two EEIs; both are part of the protocol:
- **A mode 1: RV64IMAC**, everything below.
- **A mode 0: RV64IMC**, the same except that every word of the 0x2F opcode space, the 22 A instructions included,
  is illegal (cause 2). No sequence exists, every odd row is zero and the reservation is never set.

An image that executes no A instruction has the same execution under both A modes; a satisfying trace under A mode 0
never executes an A word ([eei.md](eei.md) "A mode 0"), so A mode 0 accepts only true RV64IMAC statements. Images
with A instructions are proved under A mode 1, the others under A mode 0.

**IALIGN = 16.** Instructions are 2 or 4 bytes long and start at even addresses. The initial PC is 0; a sequential
successor is pc + 2 (compressed) or pc + 4; JAL and branch targets are pc + imm with an even imm; JALR clears bit 0.
So every PC and every target is even, and no instruction-address-misaligned exception exists. A transfer to
pc ≡ 2 (mod 4) executes the parcel there (a compressed instruction, or a 32-bit instruction that starts in the upper
half of a word, also inside another instruction), as an RV64IMAC hart does. Faults are: illegal instruction (2),
EBREAK (3, the successful halt), load/store address misaligned (4/6) and ECALL (8); halted states hold.

**RV64C (Zca, no F/D).** Every 16-bit parcel with bits[1:0] ≠ 11 is a compressed instruction. A legal one executes
as its 32-bit expansion (unprivileged ISA 20240411, chapter "C"; `rvc::expand_rvc`), with successor pc + 2; C.JALR
links pc + 2. HINTs execute as their expansion (they write x0 or nothing). The parcel 0x0000, the reserved encodings
and the F/D forms (C.FLD, C.FSD, C.FLDSP, C.FSDSP) are illegal (cause 2). Magnetar decodes strictly, as Sail does
(an exhaustive decode check of all 2^16 parcels, a differential against Jolt's decoder, and ACT4's Zca signatures
against Sail).

**RV64A (Zaamo, Zalrsc), one hart (A mode 1).** The 22 instructions LR, SC, AMOSWAP, AMOADD, AMOXOR, AMOAND,
AMOOR, AMOMIN, AMOMAX, AMOMINU, AMOMAXU (.W, .D): opcode 0x2F, funct3 010 or 011; LR requires rs2 = 0. aq and rl are
accepted and have no effect. Every other word of the 0x2F space is illegal (cause 2), Zabha and Zacas included.
- *Atomicity.* With one hart, an AMO is its load, its operation and its store in program order: rd ← the old value
  (.W sign-extended), memory ← op(old, rs2) at the access width.
- *Alignment.* LR at a misaligned address traps with cause 4, SC and the AMOs with cause 6; nothing is written and
  the reservation is unchanged.
- *Reservation.* One hidden register R ∈ {none} ∪ {g : g an 8-aligned address}, the reserved granule.
  LR.W and LR.D at a set R = a & ~7, the aligned 8 bytes holding a. SC.W and SC.D at a succeed iff R ≠ none and
  R = a & ~7, **whatever the widths of the LR and the SC**: an LR.W or LR.D at a covers SC.W at a & ~7 and at
  (a & ~7) + 4, and SC.D at a & ~7. On success the SC stores rs2 at its width and writes rd = 0; on failure memory
  is unchanged and rd = 1. **Every SC sets R = none**, succeeding or not; nothing else changes R (ordinary loads and
  stores, AMOs). R = none initially. This is sail-riscv 0.10's rule with `reservation_set_size_exp` 3
  (`load_reservation`, `match_reservation`), the configuration ACT4's signatures are made with. A containment rule
  ([a, a + w) inside the LR's byte range) would differ: under it LR.W would not cover SC.D at its address nor SC.W at
  the other half of its granule.

**Architectural state.** Registers x0..x31 (x0 = 0), the PC, halt, cause, RAM, and R. The register file of the
machine has 64 cells; x32..x62 are temporaries of the A sequences and are not architectural; x63 encodes R (C5).
All 64 cells start at 0 except sp = 8192 and a0 = 4096 (so R = none).

**Bounds.** Code image: the first 2^16 bytes (the program image keeps its 2^14 words; a parcel read
past them is 0); a normal transfer or sequential successor at or above 2^16 is unsatisfiable (bound 1). RAM: 2^L
words (bound 2). A 32-bit instruction at 0xFFFE reads 0 as its upper half and has successor 0x10002.

**Public memory.** The initial state's public memory is a canonical sparse list of **at most 2^13 words**:
aligned byte addresses, ascending, nonzero values, outside the two input windows and below 2^(L+3) bytes. A statement
with a longer list is outside the EEI: prover and verifier reject it before the transcript starts, as a typed error (`exec::PUBLIC_MEMORY_WORDS` = 2^13, checked by `Init::eei` and by `Public::check` and `Statement::new` on the words
outside the public input window). RAM Twist's verifier rejects, inside the transcript, a list that is not strictly
ascending, reaches 2^L words or touches the private window (`twist::ram::canonical_public`); it accepts an explicit
zero value, which leaves M0 unchanged but makes another statement digest (`Init::eei` never writes one, and the
statement of an `Init` therefore never has one).
With the public input window's 16 words, RAM Twist's public M0 then has at most 2^13 + 16 words (README 5.7). The
cap is a constant of spec version `magnetar/rv64imac`, not a parameter-set field; the public-memory digest has the M
extension's format and tag. The cap holds the data of ACT4's runnable self-checking ELFs (at most 6,762 nonzero data
words).

**Image domain (A mode 1).** Every even PC compiles (C2), so a 32-bit parcel that decodes as an A instruction
only where a jump could land (inside another instruction) also takes odd rows. An image is in A mode 1's domain iff
it has at most 2^14 words and its A parcels need at most 2^15 odd rows (`halfword::odd_rows_needed(words) ≤ 2^15`);
every image of at most 2^14 words is in A mode 0's. Prover and verifier evaluate this rule (`halfword::check_domain`,
through `Rom::admit`; both removed with raw-image execution) on the statement's image and A mode before anything is proved, and reject an image outside the
domain as a typed parameter error, never a panic. Real images are far inside it (the benchmark ROMs need 0 odd
rows, the atomics guest 96; random data about one phantom A parcel per ~1500 even PCs).

## C2. The code table and premises P1–P5

**Rows.** The table has 2^16 rows, one per byte PC; Shout authenticates the row at pc[0:16] on every cycle. The W
fields are the base circuit's without `tmis` (C3); register fields have 6 bits. `halfword::compile(words, A mode)`
(normative for halfword rows) builds it from the 2^14 image words:
- *Even row pc, compressed parcel p:* the one-cycle row of `expand_rvc(p)` at pc with pc4 = pc + 2 (the zero word's
  illegal row if p is illegal).
- *Even row pc, 32-bit parcel:* the instruction w = parcel(pc) | parcel(pc + 2) << 16.
  - An M word: its M row ([the M extension](rv64m.md) M2, pc4 = pc + 4).
  - An A word, A mode 1, pc + 4 inside the image: its sequence (C5): the entry row at pc, the other rows in the next
    free odd rows (ascending, a global pool), each row's pc4 the next row's PC, the last row's pc4 = pc + 4.
    AMOSWAP is its entry row alone.
  - An A word at 0xFFFC or 0xFFFE (A mode 1): its entry row alone with pc4 = pc + 4 and no virtual-register write,
    so it traps at pc or is unsatisfiable there (bound 1), as the instruction itself is.
  - An A word with A mode 0, or any other word: its one-cycle row (illegal words: the static-trap row, cause 2) with
    pc4 = pc + 4.
- *Odd rows:* rows of sequences, or the all-zero row (live = 0).

For a 32-bit RV64I parcel at pc ≡ 0 (mod 4) the row is the reference's one-cycle row of that word with tmis = 0, and
for the zero parcel the illegal row with pc4 = pc + 2 (`datapath_rv64imac.Image`, which checks this against the reference
compiler). M words (which the reference compiles illegal) and, under A mode 1, A words have the Rust rows above.

**Terms.** A *sequence* is a sequence entry (an even row with an odd pc4) and the odd rows reached from it through
pc4 (P4); these are its *sequence rows*. **Guest rows** are the rows outside sequences: every even row that is not an
entry (AMOSWAP's one row included) and the zero odd rows. **Even rows** are the guest rows at even PCs and the
sequence entries.

**Premises.** Prover and verifier build the same table from the public image and A mode, and
`Rom::halfword(words, A mode)` (`Rom::rv64imc` for A mode 0, `Rom::rv64imac` for A mode 1) checks every premise on
every row, fail closed: P1 (`b_cases_exclusive`) and P2–P5 (`halfword::check`). Like P1 and P2 they are properties
of the public ROM compiler, enforced on every accepted run; the refinement argument (C4, C5) cites them. These
builders were removed with raw-image execution; Jolt's table builder checks Jolt's premises
([J9.2](jolt/J9-program.md): `table::premises::check`).
- **P1** (every row): br_eq·use_imm = 0.
- **P2** ([the M extension](rv64m.md) M2, on the halfword table): `mop` is one-hot over the 13 operations or 0; a 32-bit M parcel at an
  even PC compiles to its M row; no other row (no odd row) is an M row.
- **P2′ (store selector).** Every row's `q_st` is below 16; `Rom::halfword` refuses a table that breaks it (in Jolt,
  `table::premises::check`), and Shout's verifier relies on it for the selector column's width.
- **P3 (even rows).** On every even row: pc4 = pc + len(parcel at pc), unless pc4 is odd, in which case the parcel
  is 32-bit and the row is a sequence entry (P4); every static control target is even, on every row whose target the
  circuit can take (any of jump, br_eq, br_lt, br_inv set and jalr clear: the circuit's ctl = jump ⊕ br_inv ⊕
  br_eq·eq ⊕ br_lt·lt reads all four); no row of the table sets `tmis`.
- **P4 (sequences).** An even row with an odd pc4 is a sequence entry: a live memory row whose alignment masks are
  one of the natural sets (none, M1, M1|M2, M1|M2|M3) and whose entry + 4 is inside the image. Following pc4 through
  odd rows, the sequence ends at entry + 4 within 11 rows (`MAX_SEQUENCE`, SC's length); no odd row lies in two
  sequences, and an odd row in none is all-zero. Every register field (ra1, ra2, wd) of a sequence row is below 64
  (checked here, before P5). No row of a sequence is a control, link (mode LINK or TARGET), trap (strap, EBREAK) or
  M row, and every row is live with last = 1. Every memory row of a sequence reads the entry's base register with
  offset 0 in adder mode (use_imm, no sub, no br_eq), has the entry's mask set and Router kinds of that width; no row
  before the last memory row writes the base register; only the last row may write a guest register (x1..x31). A
  row without a memory access selects no memory kind and no `store`. Virtual registers: a sequence reads x32..x62
  only after writing them; it writes x63 at most once, only after an entry of 4 or 8 bytes, and only as
  `ORI x63, base, 7` after an entry without `store` (LR of either width) or as `ADDI x63, x0, 0` after an entry with
  `store` (SC; the AMO templates, whose entries also have `store`, do not write x63).
- **P5 (register isolation).** Guest rows address x0..x31 only; sequence rows (entries included) address x0..x63.

`check_p4` compares the mask set, not the number of masks.

## C3. CPU circuit and committed layout

Generator `tools/protocol/cpu/datapath_rv64imac.py`, version `magnetar-rv64imac-cpu-proto`, emitted to
`artifacts/protocol/cpu/ram20/` (`emit_rv64imac.py`, `layout_rv64imac.py`).

**`build_cycle` relative to the base circuit.**
1. *Activity.* active = running = 1 ⊕ halt, a linear form; the rows `pc_aligned` = (1 ⊕ pc0)(1 ⊕ pc1) and
   `active` = running·aligned are deleted.
2. *Target fault.* The rows `jalr_target_bit1` = jalr·s1 and `target_fault` = control·(tmis ⊕ jalr_target_bit1) are
   deleted, so n = x ⊕ mem_fault, g_ctl = control, and trap = static_trap ⊕ mem_fault (the base circuit's terms
   running ⊕ active were the misaligned-PC fault, which IALIGN = 16 removes). `tmis` is unread
   (ROM_UNREAD), so it is no W bit and no claim reads it.
3. *Registers.* REG_BITS = 6: rom.ra1, rom.ra2, rom.wd and the virtual-defined ra1, ra2, wa have 6 bits;
   ra1 = (1 ⊕ halt)·rom.ra1 ⊕ halt·[10] (bit 5 of 10 is 0), ra2 = (1 ⊕ halt)·rom.ra2, wa = we·rom.wd.
4. *Fetch.* code Shout's claim on the state is pc[0:16].

Every other row is unchanged. **Counts:** 104 direct and 128 increment bits, **232** committed bits per cycle;
R2 has 81 rows (padded to 2^7) and R128 22 (padded to 2^5), so Spartan's row rounds (5 + 7), its τ (n + 12) and its
inner rounds (10) are the base circuit's; z keeps 2^10 columns.

**Why `active` is 1 ⊕ halt (232 bits).** In the base circuit `active` is the committed column fixed by the row
active = running·aligned. With IALIGN = 16 there is no aligned predicate, and the row would read active = running, an
F2-linear identity between committed columns. Removing a column that a linear identity fixes, and substituting its
linear form everywhere it is read, maps the satisfying assignments of the two systems one to one (extend by the
identity, project by forgetting the column), so every row, definition and lemma reads the same values. The
substitution reaches no degree: products such as static_trap = active·strap keep degree 2, and the definitions
that read `active` (ra1, ra2, static_cause, and mode_guard through n) read halt instead, a committed column of
the same level in Lemma B. So the refinement argument is the base circuit's with "active" read as 1 ⊕ halt, and
keeping the column (233 bits) would buy nothing. The generator applies σ column by name: every F2 row, every F128
member and every `dag.json` definition is the base one under σ: active ↦ 1 ⊕ halt, pc_aligned ↦ 0, jalr_target_bit1 ↦ 0, target_fault ↦ 0, rom.tmis ↦ 0
(deleting the four columns' own rows), plus the three sixth-bit definitions of item 3; and the owner claims are
the base ones except the four of items 3 and 4 (`fetch.pc` on pc[0:16], and `ra1`, `ra2`, `wa` with bit 5). The
images of pc_aligned, jalr_target_bit1 and rom.tmis are vacuous: in the base circuit they are read only by the rows
of `active` and `target_fault`, which σ deletes (the generator's module docstring writes the equivalent
pc_aligned := 1; this text uses ↦ 0). The generator tests check the resulting circuit directly (C9).

**Layout (README 4.1, 4.2 amended).** The direct columns other than the state are carry[1..64] and 19 control
columns, split into power-of-two blocks:

| Component | Width (bits per cycle) | Contents (`layout.json` block) | G base |
| --- | ---: | --- | ---: |
| D.rest0 | 64 | `direct.rest0`: carry[1..64] | 0 |
| Inc_reg | 64 | register increments | 64 |
| Inc_ram | 64 | RAM increments | 128 |
| D.pc | 16 | `direct.state.pc`: pc[0..15] | 192 |
| D.rest1 | 16 | `direct.rest1`: offset[0..2], static_trap, ebreak_fires, mem_misaligned[0..2], mem_aligned01, mem_aligned, mem_fault, mem_fault_store, branch_eq, branch_lt, control, retire | 208 |
| D.cause | 4 | `direct.state.cause` | 224 |
| D.rest2 | 2 | `direct.rest2`: retire_jalr, memory_access | 228 |
| D.halt | 1 | `direct.state.halt` | 230 |
| D.rest3 | 1 | `direct.rest3`: we | 231 |
| PI | 2^10 total | unchanged | 232·T |

The placement rule is [the M extension](rv64m.md) M12's (sizes descending, ties by this table's order, then the M components and design C's
P.T, PI last). G has n + 8 variables for images without M operations, and G is zero on [232·T + 2^10, 256·T).

**z layout.** The virtual blocks keep the base circuit's bases except: rom2 has 4 columns (W 192..195, z 956..959), ra1/ra2/wa
have 6 used columns of 8 (z 928, 936, 944), and the small direct blocks move (D.rest2 at z 968, D.halt 970, D.rest3
971, next.halt 972, const 973; rom3 976, mcov 992 as in the M extension). `layout.json` is normative.

**ROM W vector (README 5.8 amended).** 212 bits: rom0 = W 0..127 (live, strap, scause, ebreak, last, ra1, ra2, wd,
use_imm, sub, sgn, jump, jalr, br_eq, br_lt, br_inv, mem, store, m1, m2, m3, mode, imm, pc4[0..12]); rom1 = W 128..191
(pc4[13..16], target[0..59]); rom2 = W 192..195 (target[60..63]); rom3 = W 196..211 (mop). The Router selectors
are unchanged.

## C4. Refinement: IALIGN = 16 and compressed instructions

[eei.md](eei.md), section "IALIGN = 16 and RV64C", states the claim and the argument; in short:
- **Claim, for either A mode.** A satisfying assignment of every relation projects, at instruction
  boundaries (cycles with an even PC), onto the execution of C1's EEI for its A mode from the initial state; it never
  leaves the bounds; the public output is a0 at EBREAK. Under A mode 0 that execution is also the RV64IMAC one:
  it executes no A word (eei.md "A mode 0").
- **Lemma P (PC parity).** Every cycle has an even PC or lies inside a sequence entered from its entry (P3, P4,
  Next, pc(0) = 0, and the circuit's JALR bit-0 clear). So no running cycle fetches a zero odd row.
- **Inactive cycles** are exactly the halted ones; a halted PC is an even row's. Item 2 (fetch index pc[0:16])
  and Lemma B (6-bit register addresses, 64 cells) read `active` as 1 ⊕ halt.
- **Transfers.** Every taken transfer retires (no target fault): targets are even (P3, JALR clears bit 0).
- **Compressed rows** are their expansion's one-cycle row with pc4 = pc + 2; the circuit uses pc4 only as the
  sequential successor and as LINK, so the row executes the compressed instruction (C.JALR links pc + 2). That
  `expand_rvc` is the ISA's expansion is tested evidence, not a premise: an exhaustive check of all 2^16 parcels
  against an independent table decoder, the Jolt differential over the 49,152 compressed parcels, and ACT4's Zca
  files against Sail.
- **Honest machine.** `datapath_rv64imac.micro_step` (the reference under IALIGN = 16) on the reference's rows, the Rust
  executor everywhere; `test_datapath_rv64imac` checks the circuit against it and rejects the reference's cause-0 traps.

## C5. Refinement: the A extension

[eei.md](eei.md), section "RV64A", states and proves (A mode 1; under A mode 0 no sequence exists):
- **Row lemma.** An A row (a sequence row or AMOSWAP's row) is an RV64I one-cycle row on registers x0..x63, possibly
  with a store-cause entry (cause 6 on misalignment, no write) or a swap (a store of the load's width at the same
  address).
- **AMOSWAP lemma.** On one cycle the load Router and the store Router read the same old word (the one RAM read of the
  cycle): rd ← sext_w(old) and M_w[a] ← rs2_w.
- **Lemma T.** Inside a sequence no cycle traps and no bound fails unless the entry's did: traps happen at the
  instruction's PC before any write (cause 4 for LR, 6 for SC and the AMOs).
- **Template lemma.** Each of the 22 instructions' rows, run from a non-trapping entry with arbitrary x32..x62,
  leaves x1..x31, memory and x63 as RISC-V does under C1 (AMOSWAP 1 row; AMOADD/XOR/AND/OR 3; AMOMIN/MAX(U) 7 for .D
  and 8 for .W; LR 3; SC.W and SC.D 11 each).
- **Reservation lemma.** x63 = enc(R) at every instruction boundary (enc(none) = 0, enc(g) = g | 7 for a granule g),
  and SC's success test x63 = rs1 | 7 is C1's granule rule. The lemma rests on P4 and the template lemma together:
  P4 fixes which rows write x63 and with which tag (LR's `ORI x63, base, 7`, SC's clear), while the SC's success
  compare is fixed by the compiled template (P4 does not check it; tables are always compiled from the image).

## C6. Reductions (README 4, 5, 7 amended)

- **4.1, 4.2.** The components and G bases of C3; 232 committed bits per cycle; PI at G index 232·T.
- **5.6 register Twist.** K = 64 cells; addresses ra1, ra2, wa have 6 bits; the read/write sumcheck runs over t
  (n rounds) then k (**6 rounds**, degree 2), ending at (r_k, r_t) with r_k ∈ K^6. Claim lists, value points and
  outputs are the base argument's. Trees B: the address trees have 6 leaves (D = 8).
- **5.7 RAM Twist.** The base argument's, with the public M0 of at most 2^13 + 16 words (C1).
- **5.8 Shout.** Rows k ∈ {0,1}^16 (row k = the table row at byte PC k, C2); W bits as in C3; address a(t) =
  D.pc(t, bits 0..15); the sumcheck runs over k (**16 rounds**, degree 2) then t (n rounds). The claim list is
  README 5.8's (12 claims, 11 without M operations). Output: RA(r_k, r′_t) goes to a product tree with 16 leaves
  (D = 16), giving Mosaic claims on D.pc bits **0..15**. Verifier, from the table it builds from the image (C2): one
  pass over the 2^16 rows (the zero odd rows are skipped) with the eq
  table of r_k, summing every table column, then O(w_i) per claim on those sums (`shout::column_sums`).
- **5.10.1.** ra1, ra2, wa: 8 columns (6 used), definitions of C3 item 3; mode_guard: n·rom.mode_k with
  n = (1 ⊕ halt) ⊕ static_trap ⊕ mem_fault (column 12: n·⊕ mop, the M extension); static_cause: (1 ⊕ halt)·rom.scause_k.
- **5.10.4 DL-A.** The base argument's, with memory_access at z 969 (D.rest2 offset 1).
- **5.10.4 DL-C.** Input claims (**23**): mode_guard, ra1, ra2, wa, static_cause Z_b (ascending block base), then
  the ra1, ra2, wa leaves t = 0..5 (Trees B, D = 8). S (148 values): virtual.rom0 (z 0..127), static_trap (883,
  D.rest1 offset 3), mem_fault (890, D.rest1 offset 10), halt (970, D.halt), we (971, D.rest3), virtual.rom3
  (976..991). κ sites: κ_7 (rom0), then κ_4 (rom3), 3 grinding bits each. Outputs: rom0 and rom3 → Shout;
  static_trap, mem_fault, halt, we → Mosaic.
- **7.2 Mosaic list (72 claims for an image without M operations).** 1. Spartan Z_b on the direct blocks, ascending
  base: D.rest0, D.pc, D.rest1, D.cause, D.rest2, D.halt, D.rest3 (7). 2. Next and boundary (8). 3. Store: Inc_ram,
  memory_access (2). 4. RAM Twist (4). 5. Trees A, D = 4 (6). 6. DL-A: carry[3..22], memory_access (21).
  7. Register Twist (4). 8. DL-C: static_trap, mem_fault, halt, we (4). 9. Shout tree: D.pc bits 0..15 (16).
  The M stages and design C add their claims (full operation set: 87 + n; with a pair table n more).
- **Proof framing (README 8).** The base argument's framing with these values: one Z_b value per block, DL-C's 148
  source values, Shout's 16 and the register Twist's 6 address rounds (degree 2, 2 coefficients each), and the leaf
  values of the 16-leaf Shout tree and the three 6-leaf register-address trees. The census checked the frontend's
  bytes per configuration (`crates/magnetar/tests/fs_census_rv64imac.rs`, removed with the raw RV64IMAC proof
  path); the PCS opening's size varies with the transcript.

## C7. Fiat–Shamir sites

`docs/security/artifacts/ledger_rv64imac.py` (`ledger-rv64imac.json`) is the RV64IMAC protocol's ledger. It imports `ledger_bitz.py` (the
M extension's and BitZ's sites) and sets these sites, all of existing kinds with existing grinding rules:

| Site | Rounds or elements | Loss each | b |
| --- | --- | --- | --- |
| 5.8 Shout address rounds | 16 | 2 | 1 |
| 5.6 register Twist address rounds | 6 | 2 | 1 |
| DL-C γ | 23 elements | 1 | 0 |
| Mosaic α | 72 + … | 1 | 0 |

Mosaic's rounds follow n_G of the 232-bit layout. Every other site is the M extension's and BitZ's (asserted for
P = 0, every nonempty operation-set class, design C and n = 9..32); these sites are fresh rounds of their own squeeze
runs.
Neither A mode adds a site: AMOSWAP is one ordinary row, the sequences are ordinary rows of the public table, and
both A modes have the same transcript shape. The public-memory cap adds no site either: the public memory
enters the transcript only as its 32-byte digest (README 8 item 4), and RAM Twist's rounds depend on n and L, not on
the list, whose M̃0 the verifier evaluates exactly.

**Totals.** For 17 ≤ n ≤ 32 and the full operation set, 9 ≤ ℓ ≤ min(n − 1, 22):
ΣL = **103n + 81ℓ + 562 + 2·[ℓ ≥ n − 4]** (t = 17; minus 4 without a division); for every 1 ≤ ℓ ≤ n, 103n + 29ℓ + 571 + Λ(t, s) + 2·[ℓ ≥ n − 4] + 2·[ℓ = n]
(ℓ = n: n_G = n + 10, one more Mosaic round) with BitZ's term Λ(t, s) = s + 3·(t(t − 1)/2 + t·s) + 3t at the t rule's shape (C8); for an image without M operations
**103n + 428**; **22** multi-site runs (16 for P = 0). For the 39 design C configurations whose pair table saves 4 bits
per cycle and lowers n_G by 1, the Mosaic rounds are one fewer.
At (n, ℓ) = (22, 20) ΣL = 4450, with 1484 grinding sites; the single-proof frontend error is 2^-103.75 (BitZ's κ₀
dominates). ΣL = 2694 at n = 22 for an RV64I image (no M operations; frontend error 2^-116.60). With a pair table, the 4
bits saved per cycle lower n_G by 1 for 39 design C configurations (9 ≤ n ≤ 32; 16 of them with 17 ≤ n ≤ 24, e.g.
(n, ℓ, ℓ′) = (22, 16, 21)), which then open G on the catalog row of half as many carriers (C8). `gen-rv64imac-totals.tex`
lists (n, ℓ) = (20, 18), (22, 20), (24, 22), RV64I images at n = 22, 24 and bignum-mul's design C shape at n = 22, 24.

**BitZ's t rule ([BitZ](bitz.md) M12′, C8).** The ledger takes BitZ's t from the rule (`ledger_bitz.TRule`). The
rule keeps BitZ's shape t = min(r₁, ℓ + 8) up to 2^30 bits. From 2^31 bits on, only BitZ's own sites change:
it moves BitZ's shape in 1,725 full-set configurations of 9 ≤ n ≤ 32 (33 with n ≤ 24: ℓ = 23 or ℓ′ = 24), and in
1003 admitted configurations of the large traces (25 ≤ n ≤ 30), t = 18 … 23 (`ledger_rv64imac_large.py`).
At t = 22, κ₀ = 2^-98.81 and 30 grinding bits; 2^-97.82 and 31 bits at t = 23 (s = 13).
At n = 30 the pair stage of bignum-mul's shape (ℓ′ = 28, t = 22) sends 9,927 words and its single-proof frontend
error is 2^-98.81; divrem's table (ℓ = 28, t = 23) sends 10,038 words, error 2^-97.82. `gen-rv64imac-trule.tex` lists both for 25 ≤ n ≤ 32. t = 23 holds from 2^36 bits on, so already at n = 29
(ℓ = 28 or ℓ′ = 29: 2^-97.82); T_MAX = 23.

**Per-query target.** `ledger_rv64imac.py` checks every site and every squeeze run (exactly, per challenge set, grinding
counted) for P = 0 and every nonempty operation-set class, 9 ≤ n ≤ 32, 1 ≤ ℓ ≤ n − 1; for design C with the full set
and {MUL, MULHU}, L_MIN ≤ ℓ ≤ n − 1, L_MIN ≤ ℓ′ ≤ n; and for every admitted r₁ (12..20, each with the t rule, so t up
to 23) on the same ranges: 215,171,004 squeeze runs, none above 2^-128. ℓ = n ([the M extension](rv64m.md) M4) is
checked apart (`check_l_eq_n`): every class, and design C with every L_MIN ≤ ℓ′ ≤ n, for 9 ≤ n ≤ 32 and every admitted
r₁ with the t rule, 6,912 configurations and 14,055,967 squeeze runs, none above 2^-128, with the closed forms and the
site-for-site comparison with BitZ. `crates/magnetar/tests/fs_census_rv64imac.rs` transcribed the ledger (register address 6, Shout
address 16, DL-C 23, Mosaic 72 and 87 + n) and checked the implemented verifier against it site by site; it was
removed with the raw RV64IMAC proof path.

## C8. Parameter set, separator, statement, PCS

- **Parameter-set identity ([BitZ](bitz.md) M12′).** (spec version `magnetar/rv64imac`, n, L, ℓ, ℓ′, BitZ profile, **A
  mode**, circuit manifest digest, PCS protocol, geometry and setup identities), framed under
  `magnetar/rv64imac/parameter-set`. The A mode is one byte after the BitZ profile: **0 = RV64IMC** (every A word is the
  illegal row, cause 2; no sequence; every image of at most 2^14 words in the domain), **1 = RV64IMAC** (RV64A with
  the granule reservation of C1; the image domain of C1). Both are part of the protocol. It is part of the verifier's trusted
  `Public`; the table the verifier builds is `compile(image, A mode)`, so a proof made for one A mode does not verify
  under the other (C9). The binding is not needed for soundness: both A modes accept only true RV64IMAC statements
  (C4); it makes a mismatch fail early and explicitly, as the M operation set's binding does ([the M extension](rv64m.md) M15).
- **Image domain.** Before anything is proved, prover and verifier run the same check on the statement's image
  and A mode (`Rom::admit`: `halfword::check_domain`, then the table kind; removed with raw-image execution): at most 2^14 words, and under A mode 1
  `odd_rows_needed(words) ≤ 2^15`. Outside the domain the prover returns a typed error and the verifier rejects;
  neither panics.
- **Separator.** `magnetar/rv64imac/1`. The program-image digest's input is the 2^14 image words; the spec version, the
  separator and the A mode name the table built from it (the digest does not name the layout).
- **Statement.** The public memory is the canonical list of C1, at most 2^13 words (the statement constant); its
  digest has the M extension's format and tag. A longer list is a typed error at the prover and a rejection at the
  verifier, before the transcript starts.
- **Circuit manifest.** `artifacts/protocol/cpu/ram20/manifest.json`; the M circuit is the M extension's.
- **PCS and SIS.** The committed layout has 232 bits per cycle. Every `wide-c-v1` row the RV64IMAC protocol uses at a given n is a
  certified row (asserted by `pcs_bounds.py`, `rv64imac_instances`, on 17 ≤ n ≤ 24, and by `ledger_rv64imac_large.py` for the
  large traces, 25 ≤ n ≤ 30 on the rows to 2^32): the catalog rows, their SIS cells (≥ 169 modeled quantum bits) and
  their root bounds are those `pcs_bounds.py` recomputes. The 39 design C configurations whose n_G drops open G on the
  row of half the carriers. Images without M operations keep 2^(n+1) carriers; with halfword rows, "without M
  operations" means without an M parcel at any even PC (the operation set P is the OR of `mop` over the whole table,
  so it includes M parcels inside other instructions; P is still a function of the image, so the binding argument of
  [the M extension](rv64m.md) M15 applies).
- **BitZ's t rule ([BitZ](bitz.md) M12′).** The BitZ profile keeps its encoding (r₁ ‖ method) and its admitted
  r₁ ∈ [12, 20]; S_MAX = 13 and T_MAX = 23 are constants of spec version `magnetar/rv64imac` (`bitz::Profile::t_for`), and
  the M stages' labels carry (t, s), so a proof at another shape of the same size is rejected at the label (C9). Proof
  size, κ₀ and the verifier's row images under the rule are in M12′. The seed's grinding is ⌈128 + log₂ κ₀⌉ = t + 8
  bits, one geometric search; the other grinding sites are a few bits each.
- **Verifier cost.** Shout: one pass over the 2^16 rows, then O(w_i) per claim (C6). Building the halfword table from
  the image and checking P1–P5, and the image-domain check. RAM Twist's public M̃0 at its two value points:
  O(#words·(L + 64)) each, linear in the list, at most about 3.3·10^5 K multiplications at 2^13 + 16 words and L = 20.
  Everything else is the base argument's.

## C9. Test obligations

Generator: `tools/protocol/cpu/test_datapath_rv64imac.py`: the budget (232) and liveness; honest traces including
transfers to 6 and 10; every committed column rejected when flipped; the out-of-bounds forgeries; owner relations with
the fetch index pc; the layout; `Rv64imacImage` (the reference's rows); the reference's cause-0 traps rejected (`CauseZeroTraps`); whole
executions against the independent reference oracle.

Rust:
- `Rom` builds the halfword table for every image of A mode 0 and every in-domain image of A mode 1, checks P1–P5,
  and refuses out-of-domain images with a typed error in prover and verifier alike (`Rom::admit`). `Rom` was
  removed with raw-image execution, and these tests before it.
- Executor against `crates/magnetar/tests/data/vectors.json` regenerated by `crates/magnetar/tools/gen_vectors.py` (fetch = pc,
  `outside` records) and against the independent byte-level interpreter (`crates/magnetar/tests/imac_ref/`), with the granule
  reservation. The vectors file and the interpreter were removed with the raw RV64IMAC proof path;
  `gen_vectors.py` remains, and no test reads its output.
- End to end with the RV64IMAC protocol's artifacts: the rv64im benchmarks and rv64imc builds prove and verify at n = 22–24 under A
  mode 0; ACT4's self-checking ELFs (I, M, Zca, Zaamo, Zalrsc; `I-jal-00` as three ELFs) prove and verify, those with
  A instructions under A mode 1, with public output a0 = 1 (every Sail check passed); the census
  (`crates/magnetar/tests/fs_census_rv64imac.rs`, with `ledger-rv64imac.json`); the suite with `MAGNETAR_REQUIRE_ACT=1`.
  These end-to-end tests, the census and the suite were removed with the raw RV64IMAC proof path.
- **BitZ's t rule.** One test remains: `bitz::profile_tests::t5_rule_shape_at_two_to_the_31_bits` (`--ignored`)
  checks `bitz_params` at ℓ = 23 (t = 18, s = 13), that a stage proof at the rule's shape verifies and one at a
  neighbouring shape of the same size is rejected by the stage verifier, and that a fold moved by q′ is rejected.
  The other checks were removed (`bitz::tests` now holds only `post_grind_below_its_loss_is_refused`, and
  `single_bitz_params` is now `table_bitz_params` with `pairs`): `bitz_params`, `single_bitz_params` and `pair_bitz_params`
  follow the rule for every ℓ and admitted r₁ and change no shape up to 2^(r₁ + 13) bits; a stage proof at the rule's
  shape verifies and one at a neighbouring shape of the same size is rejected by the stage verifier (at ℓ = 8, and at
  ℓ = 23, 2^31 bits, the first table the rule moves, with a fold moved by q′ rejected there too; `--ignored`); honest
  proofs at t = 18, 20 and 23 verify and forged folds are rejected; a prover whose GKR runs on a compensating pair of
  forged row images (two rows with identical bits, one image ×g and the other ×g⁻¹, so the GKR holds) is rejected at
  the post-GKR check's final product, for pairs across the verifier's blocks; a claim with one row changed is
  rejected there too, for every row at t = 7; the verifier's row images (computed four at a time, never stored) equal
  the prover's; `RemQ` matches a long division on adversarial inputs, and the comb square-and-multiply, with its
  window bound asserted in every build; the census transcription followed the rule to n = 32 and matched
  `ledger-rv64imac.json`'s `t_rule` entries (`crates/magnetar/tests/fs_census_rv64imac.rs`, removed with the raw
  RV64IMAC proof path).
- Adversarial (C, `madv_c`, removed with the raw RV64IMAC proof path): next.pc = pc + 4 on a compressed row and pc + 2 on a 32-bit row; fetching the
  neighbouring halfword's row; an odd PC; a JALR target with bit 0 set; a successor past the image; a jump to
  2 mod 4 accepted; and a witness built from a sibling image's table, whose row at one PC has
  the other length, checked against the claimed image's table, which only P3 and Shout can reject.
- Adversarial (A, `madv_a`, under A mode 1; removed with the raw RV64IMAC proof path): rd ≠ old on a swap row; a forged new value in the RAM increment; SC
  success without a reservation or with a forged x63; leaving a sequence early; guest code jumping into an odd row; a
  guest row writing x32+; a forged misaligned-AMO cause; `Rom` refusing tables that break P3, P4 or P5.
- **A-mode separation, both directions.** An A mode 1 execution (one that runs a sequence) checked against the image's
  A mode 0 table is rejected, and an A mode 0 execution (an A word trapping as illegal) checked against the A mode 1
  table is rejected. Both directions were runnable tests on the raw proof path. By C4 the separation is not a
  soundness requirement; it makes a mismatch fail early. Evidence, removed with the raw RV64IMAC proof path: `madv_a`
  (an A mode 1 run against the A mode 0 table is rejected by the load Router, the converse by Shout), `e2e_binding`
  (an A mode 0 proof rejected under A mode 1), and every ACT4 self-checking proof rejected when verified under the
  other A mode.

## C10. A mode 1

A mode 1 is part of the protocol (release admission is a separate decision):
1. **Reservation policy.** Sail-signature checks (ACT4 for Zaamo and Zalrsc, plus a custom granule file) fix Sail's
   aligned 8-byte granule; the templates implement it (LR tags `rs1 | 7` for both widths, one compare, SC.W and SC.D
   11 rows each), as do C1's reservation paragraph, C5's template and reservation lemmas, P4's x63 condition and
   eei.md.
2. **Adversarial tests.** `madv_a` ran under A mode 1 (C9); it was removed with the raw RV64IMAC proof path.

Neither the circuit, the stages, the ledger nor the census depends on A: A is ROM rows. A mode 0 stays enabled: images
without A instructions are proved under it.

## Open questions

1. **Shout width per image.** RV64IM images pay 16 address rounds and a 2^16-row table; a per-image width (pc[1:16]
   without sequences, pc[2:16] for IALIGN = 32 images) would be an extra parameter binding.
2. **The register Twist at K = 64** for RV64IM images: a small fraction of the prove.
3. **Image size.** The image stays 2^16 bytes; each doubling costs one committed bit and 2× Shout.
