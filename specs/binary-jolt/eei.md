# Execution environment and refinement argument

Status: research prototype, not admitted for production. This file states the EEI and its refinement argument. The base EEI and the base argument (RV64I with one-cycle ROM rows, and the virtual-defined columns of README 5.10) come first. The section "The M table" extends the EEI to RV64IM and gives the refinement argument for the M table, the M Router and coverage ([the M extension](rv64m.md), cited as "M" below), and the section "ROM specialization" gives it for the ROM specialization (M M15). These two sections leave every statement of the base argument true; on M cycles they complete it. The last section, "The Jolt EEI", is the refinement argument of Jolt guest ELFs.

The sections "IALIGN = 16 and RV64C" and "RV64A" extend the EEI to RV64IMAC with IALIGN = 16 ([RV64IMAC](rv64imac.md) C1, cited as "C" below), or to RV64IMC under A mode 0, the parameter-set byte that makes every A word illegal; both A modes are part of the protocol (release admission is a separate decision). This is the EEI of the RV64IMAC protocol on raw images. These two sections amend the base argument and take precedence where they differ. In particular they replace: the fault list (cause 0 is gone: no PC or target is misaligned); bound 4 and item 7 (registers have 6 bits and the file 64 cells: x0..x31 architectural, x32..x63 the A sequences' virtual registers, x63 the reservation, Sail's aligned 8-byte granule); the inactive-cycle lemma (inactive iff halted); the fetch index pc[2:16] of item 2 and Lemma B (pc[0:16] instead, one table row per byte PC); and they read `active` as the linear form 1 ⊕ halt (C3). The public memory holds at most 2^13 words (C1). They add premises P3–P5 (C2), the PC-parity lemma, the A mode 0 argument, the row, AMOSWAP, template and reservation lemmas and Lemma T (traps only at a sequence's entry).

## EEI

The base EEI is the 52-operation RV64I Harvard EEI of the reference refinement argument ("the reference" below), executed by the one-cycle variant: every instruction, including register shifts, takes one micro-cycle. The reference's refinement theorem assumes that one bit-valued source supplies the CPU relations, that every virtual port has its unique authenticated owner and the direct Router copies equal those owners' values, that Next and boundary bind the architectural PC and status, that a 64-cell register history (guest indices 0..31, a private temp32 and reserved cells) authenticates reads and writes, and that Shout authenticates the deterministic public expansion of the program; the *public-ROM lemma* is the set of public compiler assertions on that expansion (among them exclusive B-selector cases, "`br_eq` and `use_imm` are exclusive"). The architectural state is:

- registers 32×64 with x0 = 0;
- initial PC 0, sp = 8192, a0 = 4096;
- public and private input windows 4096..4224 and 4224..4352. The private window is RAM words 528..543.

EBREAK with cause 3 is the only successful completion, and a0 is the public output.

**RV64IM.** The EEI includes the RISC-V M extension (unprivileged ISA 20240411, M chapter): MUL, MULH, MULHSU, MULHU, MULW, DIV, DIVU, REM, REMU, DIVW, DIVUW, REMW and REMUW, with the exact semantics of M M1. This includes division by zero (quotient 2^64 − 1, remainder the dividend; for REMW and REMUW the sign-extended low word of the dividend), signed overflow −2^63 / −1 (quotient −2^63, remainder 0; for DIVW and REMW, −2^31 / −1 gives −2^31 and 0) and the sign extension of every W-form result from bit 31.
- An M word (`MOp::decode`) is legal. It writes rd (nothing if rd = x0), accesses no memory, never traps and continues at pc + 4; a successor at or above 2^16 is unsatisfiable (bound 1 below).
- The reserved OP-32 encodings with funct7 = 1 and funct3 ∈ {1, 2, 3} are illegal words.
- **Reference semantics.** `MOp::eval` (`crates/binary-jolt/src/zkvm/rom.rs`). Its test harness against an independent i128/u128 oracle and the operand vectors of the 6,656 riscv-arch-test rv64i/M cases (`crates/binary-jolt/tests/rv64m.rs`, suite `a7c99303`, M M14) was removed with the raw RV64IMAC proof path. Now `random_programs_match_the_tracer_at_every_boundary` (`crates/binary-jolt/tests/j4x_exec.rs`) checks the executor against Jolt's tracer at every instruction boundary on random RV64IM programs whose instruction pool includes all 13 M operations. The executor (`crates/binary-jolt/src/zkvm/prover/exec.rs`) runs an M row like any other ROM row, with the swapped ports of M M2, and computes its result with `MOp::eval`.

The base EEI differs from the reference in three bounds and one representation:

1. **Code image.** The image is the first 2^16 bytes, so the PC is a 16-bit value. A **normal** control transfer whose target, or whose sequential successor, needs a bit at or above 16 makes the execution **unsatisfiable**. It is not a trap. This replaces the reference's out-of-ROM trap (cause 1). Classic Jolt equally cannot prove a fetch outside its bytecode.
2. **RAM.** RAM consists of the aligned words 0 .. 2^L − 1, i.e. byte addresses below 2^(L+3). A **normal** load or store whose effective word index is ≥ 2^L makes the execution **unsatisfiable**. Classic Jolt equally bounds RAM by its memory layout. L is part of the parameter set. L = 20 covers 8 MiB, including the stack at 8192 and both input windows.
3. **No phase register.** Every live one-cycle ROM row is a final phase, so the reference's micro-phase is always 0 and is not represented.
4. **Register addresses are 5 bits.** One-cycle ROM rows address only guest registers 0..31 (public-ROM lemma: ra1, ra2, wd < 32, and halted reads use x10). The base table stores these fields in 5 bits, and the generator asserts that every row fits. The reference's private temp32 and reserved cells 33..63 do not exist in the base EEI (item 7 of "IALIGN = 16 and RV64C" gives the 64-cell file).

Faults keep the reference's causes and priority: misaligned PC (0), illegal word (2; an M word is not illegal), EBREAK (3), misaligned load/store (4/6), misaligned target (0) and ECALL (8). Halted states hold.

**Faults take priority over the bounds.** The bound rows are guarded by g_mem = n·mem and g_ctl = x·ctl + f_tgt, and both exclude faulting cycles. A misaligned access or target therefore traps normally whatever its address. A test covers a misaligned store at byte 2^30. Under IALIGN = 16 there is no misaligned PC or target, so no cause 0 and g_ctl = control (C3).

## Refinement argument

**Claim.** Let a satisfying assignment be given for every relation of the base circuit: the emitted CPU rows on every cycle, Next and boundary, the owner relations of every virtual port (Shout for ROM fields and Router selectors, register and RAM Twist, Routers), and the definition of every virtual-defined column (README 5.10.1, proved by its definition layer). Then:

- the projection onto (x1..x31, PC, halt, cause, RAM) is the reference EEI's execution from the stated initial state;
- that execution never leaves the bounds of the base EEI;
- the public output equals its a0 at EBREAK.

**Proof structure.** The argument reuses the reference refinement theorem, which assumes owner-authenticated ports, Router-bound direct copies and the public-ROM lemma (including its exclusive and exhaustive B-selector cases: in the *row form* of the circuit, where the nine virtual-defined words are committed columns bound by emitted rows, the completeness of the `b` select rows depended on them; with the definitions they are soundness premise P1 below). For each bound and representation item above, it checks the places where the reference's proof uses the changed item. For the virtual-defined columns it adds the substitution below, two premises (P1 and Lemma B) and the Router-copy answer.

**Substitution (virtual-defined columns).** Compared with the row form, the circuit removes exactly these emitted rows (the row-label diff of the two circuits' artifacts confirms it):
- the 64 F2 rows `and[k]` and the 12 F2 rows `mode_guard.*`;
- the F128 members `define:c0.xa` (64), `select:c0.b` (192), `define:c0.static_cause` (4), `reg.ra1`, `reg.ra2`, `reg.wa` (5 each) and `ram.address` (L).

It adds one F2 row, `we` = n·⊕_k rom.mode[k], which makes `we` a committed column. Each removed row is replaced by the definition of the column it determined, and the two are the **same equation**:
- `define` and F2 product rows (xa, static_cause, and, mode_guard) are the definitions verbatim.
- A `require(g, x, y)` row states g·x_k = y_k on every cycle, with y the port. So `reg.ra1` (active·rom.ra1_k = ra1_k ⊕ halt·[10]_k), `reg.ra2`, `reg.wa` and `ram.address` (g_mem·s_{3+k} = ramaddr_k) are exactly the definitions of ra1, ra2, wa and ramaddr solved for the port. The row form already pinned these columns on every cycle: for example ramaddr = 0 off normal accesses (item 4) and ra1 = 10 on halted cycles.
- `select:c0.b` states g_c·(b ⊕ x_c) = 0 for the three cases c, and the definition is b = ⊕_c g_c·x_c. The two agree exactly when one guard is 1, which premise P1 guarantees.
- The row form's `we` was the linear form ⊕_k mode_guard_k. Since mode_guard_k = n·mode[k], it equals n·⊕_k mode[k], so the committed `we` has the row form's value; committing it gives wa's definition a committed guard. Its readers (wa, `reg.wv_zero_without_write`) are unchanged. On halted cycles n = 0, so we = wa = wv = Inc_reg = 0.

So the definitions are identical to the removed rows, not stronger. Every other row is unchanged, and `ram.address_bound` stays an R1CS row (item 4).

**Premise P1 (exclusive B-selector; a soundness premise).** For every row of the ROM table of every program image, i.e. for the one-cycle row of every 32-bit word including illegal words and the zero padding word, br_eq·use_imm = 0. Then the guards br_eq, use_imm and 1 ⊕ br_eq ⊕ use_imm are bits with exactly one equal to 1, and the definition of b equals the row form's select rows. P1 is needed for every row, not only for live instructions, because Shout authenticates ROM(pc[2:16]) on every cycle (item 2). Without it, a row with br_eq = use_imm = 1 makes all three guards 1 and defines b = rv1 ⊕ imm, which has no meaning in the reference, whereas the row form's rows were unsatisfiable there.
- *Sources.* The reference's public-ROM lemma ("`br_eq` and `use_imm` are exclusive") covers decodable words. Illegal words and the zero word compile to a static-trap row whose control fields are all zero ("static trap has no normal effects", "illegal raw reads x0/x0").
- *Checks.* The Python one-cycle generator asserts P1 per row (`tools/protocol/base/onecycle_microcode.py`, "exclusive B selector cases"). The Rust verifier-side ROM builder of raw images (`Rom::new`) checked every row, including illegal-word and padding rows, and failed closed on a violation (`assert_b_cases_exclusive`, with tests over random, opcode, illegal and padding words); the builder and its tests have since been removed. In Jolt the table builder checks P1 on every row and refuses a violating table with a typed error (`table::premises::check`, [J9.2](jolt/J9-program.md)).

**Lemma B (bit-valued columns, one-hot addresses).** In a satisfying assignment, every z column takes values in F2 ⊂ K on every cycle, and for every address a ∈ {ra1, ra2, wa, ramaddr, pc[2:16]} the function RA(k, u) = eq(k, a(u)) is one-hot over k.

*Proof.* By induction over this acyclic order of the columns:
1. const, the public output and every committed column are bits (the binary-source PCS binds bits; the security report checks this).
2. ROM fields and Router selectors: Shout's RA is one-hot because the pc bits are committed bits, so the read value is the public table entry ROM(pc[2:16], f) ∈ {0,1}.
3. ra1, ra2, wa, mode_guard, static_cause: their definitions are polynomials with F2 coefficients in columns of steps 1 and 2 (active, halt, we, the terms of n, ROM fields), so they are bits. Hence RA_1, RA_2 and WA are one-hot.
4. rv1, rv2, wv: Val(k, o, t) = M0(k, o) ⊕ ⊕_{t′<t} WA(k, t′)·Inc_reg(o, t′) is a bit (WA one-hot, Inc_reg committed bits), and each read value is Val at a one-hot address (wv adds Inc_reg), so these are bits.
5. xa and b: F2 polynomials in rv1, rv2 and ROM bits.
6. and and ramaddr: F2 polynomials in xa, b, ROM bits and the committed carry and memory_access. Hence the RAM RA is one-hot.
7. ramrv is Val of a bit-valued memory at a one-hot address; rx and ly are Router outputs of bit-valued inputs with 0/1 public tensors and one-hot selectors, as in the row form.

Each level reads only lower levels: the register addresses use only committed and ROM bits, rv1 and rv2 use only the register addresses and committed increments, and ramaddr uses rv1/rv2-derived words, ROM and committed bits. ∎

*Consequences.* (i) The product-tree leaves 1 + ρ_t + a_t(u) equal eq(ρ_t, a_t(u)), and RA_ρ is the eq function of a Boolean address, so the reference's one-hot, nonempty and collision obligations hold by construction for the virtual-defined addresses too. (ii) Every emitted F2 and F128 row holds over F2 bit by bit, as the reference's proof assumes. (iii) The claim flow of README 5.9 runs this order backwards: DL-A (and, ramaddr), DL-B (xa, b), register Twist, DL-C (addresses), Shout.

**Router copies.** The reference's "Router-bound direct copies" obligation requires every Router input that aliases a datapath word to read the same authenticated values as the rows. With the definitions it is discharged by construction. The R1CS rows (through Spartan's Z_b), the shift Router's XA claim, the amount-tree leaves b[0..5], the bitwise layer and DL-A all make claims on the single virtual polynomials xa and b, one z block each, and DL-B proves all of them against one definition. There is no second copy to bind, just as the row form's Routers read the one committed D.xa.

**Lemma (inactive cycles; base circuit, replaced in "IALIGN = 16 and RV64C").** In a satisfying trace, a cycle is inactive (active = running·aligned = 0) only if it is halted, or it is running with a misaligned PC. A running misaligned cycle traps with cause 0 and is followed by halted cycles at the same PC. A halted PC is the PC of the instruction that halted (EBREAK, a trap, or the misaligned PC itself). That PC is in the image, and its row is a well-formed public row.

1. **PC width (bound 1).**
   - Next binds next.pc[0..15] to the following cycle's pc[0..15].
   - The bound rows force the high bits of pc4, of the static target and of the JALR sum s[16..63] to zero whenever that successor is selected (`next.pc.sequential_bound`, `next.pc.static_target_bound`, `next.pc.jalr_target_bound`).
   - So the reference's 64-bit PC equals the zero-extension of the 16-bit PC on every reachable state. The reference's in-ROM predicate is then identically 1, `active` coincides with the reference's, and the reference's f_rom term of cause_next is zero. The hold row keeps a halted PC.
2. **Fetch index.** Shout authenticates ROM(pc[2:16]) on every cycle; the reference fetched row 0 on inactive cycles. Every use of a ROM field in the circuit is either:
   - **guarded by `active`**, directly or through x, n and their products: static_trap, ebreak_fires, the definitions of ra1 and ra2 (row form: rows `reg.ra1`, `reg.ra2`), fetch.live_slot, the definition of static_cause, the mem/ctl/target faults, retire, the mode-guard definitions, the committed write enable `we` = n·⊕_k mode[k] and, through `we`, the definition of wa; or
   - **used only to define auxiliary values**: xa, b and the and word (virtual-defined), sub, sgn, the carry chain, the misalignment products, offset, ramaddr (whose definition is guarded by g_mem = n·mem), and the Router inputs (ly is used only under `mode_guard.LOAD`, and rx only under the SHIFT modes).

   The definitions change only how these values are bound (definitions instead of the row form's rows, with identical equations), so the case split is the row form's.

   By the inactive-cycle lemma, every inactive cycle fetches a well-formed public row. With that row the guarded rows reproduce the reference's halted and trap transitions exactly, and the auxiliary values are owner-consistent. The honest machine (`datapath_rv64imac.micro_step`) builds the ports of every inactive cycle from ROM(pc[2:16]). The owner-relation test checks every ROM port and Router output against that row on every cycle, including halted cycles on an EBREAK row (`slli_at_0`, which halts at its EBREAK) and on a store row (`halted_on_store`, whose misaligned SD traps).
3. **Virtual-defined addresses.** In the row form the rows `reg.ra1`, `reg.ra2`, `reg.wa` and `ram.address` bound committed address columns. In the circuit the same equations are the definitions of the virtual-defined columns
   ra1 = active·rom.ra1 ⊕ halt·[10], ra2 = active·rom.ra2, wa = we·rom.wd, ramaddr = g_mem·s[3..3+L],
   proved by DL-C and DL-A (README 5.10). Register and RAM Twist use RA(k, u) = eq(k, addr(u)). By Lemma B the address columns are bits, so this is exactly one-hot. The reference's one-hot, nonempty and collision obligations are therefore discharged by construction, and the Twist identities authenticate reads and writes at exactly the CPU's addresses.
4. **Bounded RAM (bound 2).** `ram.address_bound` is still an emitted R1CS row over s (which now reads the virtual-defined xa and b); it forces g_mem·s[3+L..63] = 0. The definition of ramaddr is g_mem·s[3..3+L]. So on every normal access (g_mem = 1) the word index s[3..63] equals the L-bit ramaddr. On other cycles ramaddr = 0 by definition, RAM Twist reads word 0, and the store gate makes Inc_ram = 0, so memory is unchanged. The bound row does not move into the definition and must not: the definition alone would not exclude high word-index bits.
5. **No Router copies.**
   - **Store.** The store Router reads the virtual ramrv and rv2, which Twist authenticates as the old word at ramaddr and as register rs2. It is multiplied by the committed g_mem. On a normal store it computes the reference's increment from the same old word, source and offset. Otherwise Inc_ram = 0. A test covers halted cycles that fetch a store row.
   - **Load.** The load Router computes ly from the ungated ramrv. It is consumed only under `mode_guard.LOAD = n·mode[LOAD]`. On a normal load, g_mem = 1 and ramrv is the accessed word, so ly equals the reference's value.
6. **No phase (bound 3).** `onecycle.final_phase` forces n·(1+last) = 0, matching the one-cycle public-ROM lemma, under which every live row has last = 1.
7. **5-bit registers** (base circuit; item 7 of "IALIGN = 16 and RV64C" replaces it).
   - Guest-only register fields and the halted read of x10 fit 5 bits, so the definitions of ra1, ra2 and wa (row form: the rows `reg.ra1`, `reg.ra2` and `reg.wa`) are the reference's port equations restricted to cells 0..31.
   - The register file has 32 cells, and x0 stays 0: a write to x0 has mode = 0 in its public row, so the committed we = n·⊕_k mode[k] is 0, wa = we·rom.wd = 0 by definition and wv = 0 (`reg.wv_zero_without_write`), giving Inc_reg = 0.

**Independent checks.** The generator's test suite checks the bound and representation items above:

- honest traces satisfy every row and Next. They cover all 52 operations (including FENCE) and every fault class, with traps at nonzero PCs;
- every committed column is rejected by some row when flipped;
- forged out-of-bounds witnesses (RAM above 2^L, JALR, JAL and sequential successors at or above 2^16) are rejected by the bound rows;
- owner relations hold on every cycle (ROM ports equal ROM(pc), shift/load/store Routers, RAM reads);
- the aligned layout re-indexes all rows faithfully;
- whole executions equal the reference's independent oracle, including random ALU programs.

**Evidence for the definitions.** These checks are implemented and pass:
1. *Tests ported from the row form.*
   - The forged out-of-bounds test solves the virtual-defined ports from their definitions instead of supplying them; all four forged witnesses are rejected by `ram.address_bound`, `next.pc.jalr_target_bound` and `next.pc.static_target_bound`.
   - `Circuit.liveness` counts definition-layer sources as readers; the expected unread set is empty.
   - The layout test expects 232 committed bits.
2. *New circuit checks.*
   - A test that `Rom::new` rejects a row violating P1, covering illegal and zero-padding words (since removed, with
     `Rom::new`).
   - The honest machine's ports equal the definitions on every cycle class (908 cycles, 3632 port checks, 0 failures).
3. *Rust integration evidence.* The shift Router integration tests use an oracle for virtual.xa. `crates/binary-jolt/tests/exec_vs_reference.rs`, which ran the executor on the generator's vectors, was removed with the raw RV64IMAC proof path.
4. *Adversarial end-to-end tests* (frontend prove/verify with every owner made consistent with the forgery):
   - one virtual-defined column violating its definition on one cycle: ramaddr redirected to another in-bounds word with the RAM Twist built from the forged address; ra1 = x5 instead of x10 on a halted cycle; wa nonzero on a non-write cycle; xa ignoring br_eq; one and bit; one mode_guard bit; static_cause;
   - claims on padding columns (ramaddr, ra1, ra2, wa, mode_guard) at a Boolean ρ: rejected when the value is nonzero, accepted when zero;
   - κ sharing: tampering rv2's sent values only (rv1 honest) makes the rv2 output claim false; an unused rom0 value tampered in DL-B makes its rom0 claim false, so Shout rejects;
   - definition-layer claim lists: swapped, dropped, duplicated and wrong-block claims are rejected;
   - the bitwise layer: wrong value, tampered round bytes, a forged and bit;
   - tree merge: three or more claims, a wrong value at index 0 (the γ_0 = 1 path) and at other indices, same bits with different ρ kept apart, a tampered R̃A(r*), and the merged claim checked through the trees against an oracle;
   - the full frontend on the fault and halted test programs (`halted_on_store`, `trap_*`, `ram_top_word`, `slli_at_0`) at n = 8–9, padded with halted cycles.

## The M table

**Claim (RV64IM).** Let a satisfying assignment be given for every relation of the M extension: the base relations above (with the CPU changes of M M3), the M-table rows R2_M and R128_M on every M-table row (M M6), the product relation on every row ([BitZ](bitz.md) M9′), the owner relations of the M Router (M M7) and of `mcov` (coverage, M M8), and the definitions of every M block (M M5). This section states the argument for the full M circuit; the section "ROM specialization" reduces the specialized circuit C_M(n, P) and the case P = 0 to it. Then the projection onto (x1..x31, PC, halt, cause, RAM) is the RV64IM execution of the EEI from the stated initial state, it never leaves the bounds of the base EEI, and the public output equals its a0 at EBREAK.

**Proof structure.** RV64I cycles are covered by the base argument, whose items 1–7 do not use the new rows. The M table adds no definition of a CPU column except `mcov`, which is read only by `m.cover` under g_m; so on cycles with g_m = 0 nothing changes. The new work is Lemma B (extended), premise P2, Lemma C (coverage), Lemma M (the arithmetic of one M row) and the M-cycle step.

**Premise P2 (M rows), per word class.** As stated in M M2: (1) on every row `mop` has at most one bit set and bits 13..15 are 0; (2) a non-M word (illegal words, reserved OP-32 encodings and the padding word included) keeps its base row with mop = 0; (3) an M word with rd ≠ x0 compiles to the M row with mop = e_op; (4) an M word with rd = x0 compiles to the M row with mop = 0. The M row is ra1 = rs2, ra2 = rs1, wd = rd, use_imm = 1, imm = 2^64 − 1, sub = sgn = br_eq = 0, mode = 0, every control and memory field 0, live = last = 1, strap = 0, scause = 0, pc4 = pc + 4, target = 0, no Router selector. So a row with mop ≠ 0 is exactly the M row of an M word with rd ≠ x0. **Implemented** on raw images by `Rom::new`, which checked P2 on every row and panicked on a violation (`rom::check_p2`; a non-M row compared with `compile_base`, an M row field by field); both were removed with raw-image execution. In Jolt the table builder checks P2J on every row and refuses a violating table with a typed error (`table::premises::check`, [J9.2](jolt/J9-program.md)), and prover and verifier use the same table. Like P1, it is a property of the public ROM compiler, enforced on every accepted run.

**Lemma B (extended).** Every column of z_M is a bit on every M-table row, mcov is a bit on every cycle, and RA(·, j) = eq(·, τ(j)) is one-hot over the cycles.
*Proof.* Extend the induction of Lemma B: (1) the M components are committed, so bits (total decoding, checked in the security report), in particular τ; hence RA(t, j) = Π_i eq(t_i, τ_i(j)) is one-hot. (2) The Router blocks are CPU columns at cycle τ(j): rv1, rv2, wv (Lemma B level 4), rom3 (level 2), D.rest0 (level 1), so bits. (3) The DL-M2 blocks are F2 polynomials in (1) and (2); (4) the DL-M1 blocks are F2 polynomials in (1)–(3). (5) mcov(t) = ⊕_j [τ(j) = t] is a sum of bits in F2. The order is acyclic: the M blocks read CPU columns of levels ≤ 4 and committed bits, and no CPU column below level 7 reads an M block. ∎ Consequently a, b, lo, hi are bit columns, the premise of the product relation's proof ([BitZ](bitz.md) M9′, "Binding"), and the Trees M leaves 1 + ρ_i + τ_i are eq(ρ_i, τ_i).

**Lemma C (coverage).** If `m.cover` holds on every cycle, every cycle t with g_m(t) = 1 is τ(j) for an odd, hence nonzero, number of M-table rows j.
*Proof.* g_m(t) = 1 forces mcov(t) = 1, and mcov(t) is the parity of #{j : τ(j) = t}. ∎
Rows pointing at a cycle with g_m = 0 are unconstrained by coverage, and an even number of rows may point at any cycle; neither matters, because the M table only checks (below).

**Lemma M (one M row).** Let row j have Boolean columns with k = e_op for one operation op, let every R2_M and R128_M row hold, let a·b = 2^64·hi + lo over the integers (the product relation, with a, b, hi, lo read as unsigned 64-bit words), and let cc_f = carry[f+1] with carry[k] = [y mod 2^k ≠ 0]. Then w = op(x, y) (M M1). Write x′, y′ for the extended operands of M M5, z_s for the two's-complement reading of a word z, and ¬z = 2^64 − 1 − z.

*Chains.* `m.c1` and `m.c2` make c1, c2 the carries of E + p and of (E + p mod 2^64) + pp, so hi (its definition) = E + p + pp mod 2^64. On division rows the definition of lo gives lo_f ⊕ R_f ⊕ c3_f = x′_f and `m.c3` makes c3 the carries of lo + R, so lo + R = x′ + 2^64·c3_64. `m.c4` makes c4 the carries of A + yn + s_x with A = R ⊕ s_x·(2^64 − 1). On division rows yn = ¬Ŷ, with Ŷ = 2^64 − 1 if y′ = 0 and otherwise Ŷ = y′ − 1 (y′ read as an unsigned word) on unsigned divisions and Ŷ = |y′_s| − 1 on signed divisions; the two agree when y′_s > 0 and differ for an unsigned divisor at or above 2^63 (DIVU with y = 2^63 + 1: Ŷ = 2^63). This uses the carry premise (y′ − 1 has bits y_f ⊕ 1 ⊕ carry_f, and 1 ⊕ carry_32 above bit 31 for the W forms) and ¬y′ = |y′_s| − 1 for y′_s < 0 (M M5).

*Multiplications.* For every multiplication a = x′, b = y′ with x′ = x, y′ = y except MULW (x mod 2^32, y mod 2^32).
- MUL: lo = w, E = Q, s_a = s_b = 0, so p = pp = 0 and hi = Q; x·y = 2^64·Q + w gives w = x·y mod 2^64.
- MULHU: lo = Q, E = w, p = pp = 0: hi = w = ⌊x·y/2^64⌋.
- MULHSU: s_a = x_63, s_b = 0: hi = w + x_63·y mod 2^64. Since x_s·y = x·y − 2^64·x_63·y = 2^64·(hi − x_63·y) + lo with 0 ≤ lo < 2^64, ⌊x_s·y/2^64⌋ ≡ hi − x_63·y = w (mod 2^64).
- MULH: s_a = x_63, s_b = y_63: hi = w + x_63·y + y_63·x mod 2^64, and x_s·y_s = 2^64·(hi − x_63·y − y_63·x + 2^64·x_63·y_63) + lo, so ⌊x_s·y_s/2^64⌋ ≡ w (mod 2^64).
- MULW: a, b < 2^32, so a·b < 2^64 and hi = 0 (E = p = pp = 0 agrees). lo = (w mod 2^32) + 2^32·⌊Q/2^32⌋ = a·b gives w mod 2^32 = x·y mod 2^32, and `m.out.mulw` gives w = sext32(w mod 2^32).

*Unsigned divisions* (DIVU, REMU, DIVUW, REMUW; s_a = s_b = s_x = 0, E = 0). Then hi = 0, so Q·y′ = lo; `m.nowrap` gives c3_64 = 0, so x′ = Q·y′ + R exactly.
- y′ ≠ 0 (nzd = 1): Ŷ = y′ − 1 and A = R, so c4_64 = [R ≥ y′]. If c4_64 = 1, `m.cmp` gives z_R = 1, `m.zr` gives R = 0, and then c4_64 = [0 ≥ y′] = 0, a contradiction. So R < y′, and (Q, R) = (⌊x′/y′⌋, x′ mod y′).
- y′ = 0: `m.div0` gives Q = 2^64 − 1; lo = Q·0 = 0, so R = x′.
- The output rows give w = Q (DIVU), R (REMU), sext32(Q mod 2^32) (DIVUW), sext32(R mod 2^32) (REMUW): the RISC-V values, including division by zero (sext32(2^32 − 1) = 2^64 − 1; REMUW gives sext32(x)).

*Signed divisions* (DIV, REM, DIVW, REMW; a = Q, b = y′, s_a = Q_63, s_b = y′_63, s_x = x′_63, E = (lo_63 ⊕ ov)·(2^64 − 1)). From the product relation and the high-word chain,
Q_s·y′_s = Q·y′ − 2^64·(Q_63·y′ + y′_63·Q) + 2^128·Q_63·y′_63 ≡ 2^64·(hi − p − pp) + lo ≡ 2^64·E + lo (mod 2^128).
- *ov = 0.* Then 2^64·E + lo ≡ lo_s (mod 2^128), and since |Q_s·y′_s| ≤ 2^126 and lo_s ∈ [−2^63, 2^63), **Q_s·y′_s = lo_s**. From C3, lo_s ≡ x′_s − R_s (mod 2^64).
  - *Remainder range (y′ ≠ 0).* If R ≠ 0 then z_R = 0 (`m.zr`) and c4_64 = 0 (`m.cmp`), i.e. A + s_x ≤ Ŷ = |y′_s| − 1 ≤ 2^63 − 1. If s_x = 0: R ≤ |y′_s| − 1, so R_s = R ∈ (0, |y′_s|). If s_x = 1: A = ¬R and ¬R + 1 ≤ |y′_s| − 1, so R_s = R − 2^64 ∈ [1 − |y′_s|, −1]. Hence R_s is the canonical remainder: |R_s| < |y′_s| and R_s = 0 or sign(R_s) = sign(x′_s). (This is where s_x = 1 with R = 0 needs z_R: then A + s_x = 2^64 and c4_64 = 1.)
  - Then x′_s − R_s ∈ [−2^63, 2^63), and lo_s is in the same interval and congruent mod 2^64, so lo_s = x′_s − R_s. Hence **x′_s = Q_s·y′_s + R_s** with canonical R_s, and by uniqueness of truncated division Q_s = trunc(x′_s/y′_s). In particular trunc(x′_s/y′_s) ∈ [−2^63, 2^63): ov = 0 is impossible on the overflow input x_s = −2^63, y_s = −1 of DIV and REM. (For DIVW and REMW, x′ and y′ are sign-extended 32-bit values, so the quotient is in range; the 32-bit overflow −2^31/−1 gives Q = 2^31 and DIVW returns sext32(2^31) = −2^31, as RISC-V requires.)
  - *y′ = 0.* `m.div0` gives Q = 2^64 − 1, so lo = 0 and R ≡ x′, R = x′. (ov = 1 is impossible here: `m.ov.y` would force y = 2^64 − 1.)
- *ov = 1.* `m.ov.op`, `m.ov.y`, `m.ov.x`, `m.ov.r` force op ∈ {DIV, REM}, y = 2^64 − 1, x = 2^63 and R = 0. Then lo ≡ x − R = 2^63, so lo_63 = 1 and E = 0, and Q_s·(−1) ≡ 2^63 (mod 2^128) gives Q_s = −2^63, Q = 2^63.
- The output rows give w = Q (DIV), R (REM), sext32(Q mod 2^32) (DIVW), sext32(R mod 2^32) (REMW), which are the values of M M1 in every case, including division by zero and both overflows. ∎

*Completeness.* For every M cycle the honest row of M M4 (one operation bit, Q and R the RISC-V quotient and remainder of (x′, y′) or Q the unused product half, the honest carries, z_R = [R = 0], ov = [DIV or REM, x = 2^63, y = 2^64 − 1], τ the cycle) satisfies every R2_M and R128_M row and the product relation; padding rows (k = 0, all committed M columns 0, τ = T − 1) do too (M M5). This is checked against the M reference oracle (M M14).

**The M-cycle step.** Let t be a cycle with g_m(t) = 1, i.e. normal (n = 1) with an M row of operation op and rd ≠ x0 (P2).
1. *CPU rows.* The row's fields (P2) make the cycle a sequential, memory-free, trap-free retire: ctl = 0, g_mem = 0, every fault term is 0, and `next.pc.sequential` with its bound row sets pc ← pc + 4 (unsatisfiable at 2^16, bound 1). we = 1 and wa = rd. ra1 = rs2 and ra2 = rs1, so rv1 = reg[rs2] = y and rv2 = reg[rs1] = x. Every `wv.mode.*` guard is 0, so the CPU rows leave wv free. The adder rows give carry[k] = [y mod 2^k ≠ 0] (M M3 item 6).
2. *Coverage.* By Lemma C some row j has τ(j) = t.
3. *Router.* By the M Router's relation (with RA one-hot, Lemma B), row j holds x(j) = x, y(j) = y, w(j) = wv(t), k(j) = mop(t) = e_op and cc(j) = carry(t)[1..64].
4. *Arithmetic.* By Lemma M, wv(t) = op(x, y). Register Twist writes wv(t) to rd, which is the RV64IM step.

**Other cycles.** An M word with rd = x0 compiles to the M row with mop = 0 and mode = 0 (P2 item 4): we = wa = wv = 0, no memory, no trap, pc + 4, which is its RISC-V meaning. An inactive cycle that fetches an M row (halted at, or misaligned onto, an M word) has n = 0, hence g_m = 0 and we = 0; its M-row fields only define auxiliary values (the adder, xa, b), which item 2 of the base argument already covers. M-table rows that point at a cycle with g_m = 0 only add constraints on M-table columns.

**What item 2 (fetch index) gains.** The ROM fields read on M cycles are ra1, ra2, wd, use_imm, imm, sub, sgn, mode and mop, all guarded by `active`/`n` (registers, we, g_m) or only defining auxiliary values (adder operands), as in the base argument.

**Honest machine.** `datapath_rv64imac.micro_step` (the reference one-cycle machine) has no M semantics. The implementation generates the M-cycle records from the executor, which runs the M row (swapped ports, adder y − 1, wv = op(x, y)); records with unswapped ports, offset = 0 or no carries are not M-row records (M M14). The CPU rows and the M rows are checked against it on every cycle class (M M14).

## ROM specialization

M M15 specializes the M circuit to the image's operation set P (the bitwise OR of `mop` over the rows of the ROM table built from the public image; never read from the proof): for P ≠ 0 the circuit C_M(n, P) substitutes 0 for every k_o with o ∉ P in the definitions and in the R128_M rows (cases with an empty guard are deleted, rows keep their slots); for P = 0 there is no M table and no M stage, and mcov is the public zero column.

**Claim (RV64IM, specialized).** The claim of "The M table" holds for a satisfying assignment of the relations in which the M circuit is C_M(n, P) (P ≠ 0), or in which the M relations are absent and mcov ≡ 0 (P = 0).

Write k*(j) := rom3(τ(j)) for an M-table row j, the `mop` field of the ROM row at the row's cycle.

**Lemma S1 (absent guards vanish).** For every o ∉ P and every row j, k*_o(j) = 0.
*Proof.* τ(j) is the committed bit vector M.T(j) with its bits ≥ n forced to 0 (`m.tau_zero`), so τ(j) is a cycle t < T. rom3(t) is defined (Lemma B level 2, Shout) as the `mop` field of the public ROM row at fetch(t). Every ROM row's `mop` is a subset of P, the OR of all of them, so bit o is 0. ∎

**Lemma S2 (specialized = full on admitted rows).** Let row j have Router columns equal to the CPU values at τ(j) (the M Router's relation with RA(·, j) one-hot, Lemma B extended). Then every R2_M and R128_M row and every M-block definition of C_M(n, P) holds at j iff the corresponding row or definition of the full circuit holds at j with k = k*(j).
*Proof.* Each guard and each R128_M A or B list is an F2-linear form in its columns; removing k_o from it is substituting k_o = 0, and a deleted case had the guard 0 after the substitution, so its term g·s was 0. The specialized forms read only k_p with p ∈ P, which equal k*_p(j); the full forms at k*(j) read k*_o(j) = 0 for o ∉ P (S1). Both evaluate identically. ∎

**What changes in the argument of "The M table" (P ≠ 0).**
- *Lemma B (extended).* Unchanged in structure: the DL-M2 and DL-M1 blocks are defined by the definitions of C_M(n, P), which are F2 polynomials in committed bits and Router columns (terms are only deleted), so every column of z_M is a bit and the levels are as before. By S2 they equal the full circuit's definitions on every row of the completion; in particular a, b, lo, hi are the bit columns the product relation requires.
- *Lemma C.* Unchanged (coverage, `mcov` and `m.cover` do not depend on P).
- *Lemma M.* Applied through S2: at a row j with τ(j) = t for an M cycle t, k*(j) = mop(t) = e_p for the operation p of the ROM row at fetch(t), and p ∈ P because mop(t) is a ROM row's field. The specialized rows hold at j iff the full rows hold with k = e_p, which is the hypothesis of Lemma M for p, so wv(t) = p(x, y).
- *Padding rows and rows at cycles with g_m = 0.* No separate claim about k*(j) is needed (such a cycle may fetch an M row, see "Other cycles"): S1 and S2 hold on every admitted row, so the full circuit's argument applies unchanged and these rows only constrain M-table columns.
- *The M-cycle step, item 2 (fetch index) and "Other cycles".* Unchanged.

**Lemma S3 (P = 0).** If P = 0 then g_m(t) = 0 for every cycle t, and the relations without an M table imply the RV64IM execution.
*Proof.* g_m = n·⊕_{f<13} rom.mop[f] (mode_guard column 12), and rom.mop at every cycle is a ROM row's `mop`, which is 0. So no cycle is an M cycle; `m.cover` reads g_m·(1 ⊕ mcov) = 0 for any mcov, and the verifier fixes mcov to the zero column (it accepts CPU Spartan's claim on mcov only with value 0). An M word with rd = x0 (the only M words an image with P = 0 can contain) is covered by "Other cycles". Every other cycle is an RV64I cycle of the base argument. The M block defines no CPU column other than mcov, so removing it removes no constraint that a CPU cycle relies on. ∎

**Binding.** P is a function of the public image, which the statement digests and from which the verifier builds its own ROM, and m_circuit(P) binds it into the parameter-set identity (M M12), with ℓ = 0 iff P = 0. A proof made for another operation set (the full circuit for a smaller image, a smaller circuit for a larger one, or no M stage for an image with M words) runs a different transcript from the first absorbed byte. Soundness does not need this binding, since S1–S3 hold for the P the verifier derives; the binding makes the mismatch fail early and explicitly (`op_set_binding` tests, M M14).

**Tests (M M14).** Images with operation sets {MUL}, {MUL, MULHU}, divisions only, divrem's set and the full set prove and verify; an RV64I image proves without M stages; proofs made under another operation set are rejected.

## IALIGN = 16 and RV64C

**Claim (RV64IMAC), for either A mode.** Let a satisfying assignment be given for every relation (those of the M
extension and BitZ with the CPU circuit of C3, the 2^16-row Shout table `compile(image, A mode)` (C2) and the 64-cell
register Twist). Then its projection onto the architectural state (C1) at instruction boundaries (the cycles whose
PC is even) is the execution of the EEI of its A mode (C1: RV64IMAC for A mode 1, RV64IMC for A mode 0) from
the initial state, it never leaves the bounds, and the public output is a0 at EBREAK. Under A mode 0 that execution
is also the RV64IMAC execution of the image ("A mode 0" below), so under either A mode the claim's execution is the
RV64IMAC one.

**Terms (C2).** A *sequence* is an entry (an even row with an odd pc4) and the odd rows it reaches through pc4; its
rows, the entry included, are *sequence rows*. *Guest rows* are the rows outside sequences (AMOSWAP's one row is a
guest row); *even rows* are the guest rows at even PCs and the entries.

**What changes in the base and M arguments (the sections above).** Items 1 (PC width), 3–6 and the M sections are
unchanged, reading active as 1 ⊕ halt (C3). The changes:

**Lemma P (PC parity).** In a satisfying trace, every cycle t either has an even PC, or lies inside a sequence:
pc(t) is the i-th row of the sequence whose entry is the PC of the last cycle t₀ < t with an even PC, and the cycles
t₀..t followed the sequence's rows in order.
*Proof.* By induction over t with the boundary pc(0) = 0 and Next. A halted cycle holds its PC. A running cycle at an
even PC fetches an even row (a guest row or an entry): a trap holds the PC; a normal retire continues at pc4 (even,
or odd only for an entry, whose pc4 is its sequence's second row, P3 and P4), at a static target (even, P3, on every
row whose target the circuit can take) or at the JALR target, whose bit 0 the circuit clears (`next.pc.jalr_target`:
next.pc = 0 ‖ s[1:16]). A cycle at an odd row of a sequence is running, and it does not trap (Lemma T, section
"RV64A"), so it retires to its pc4: the next row of the sequence or entry + 4 (even). ∎
So no running cycle fetches a zero odd row (`fetch.live_slot` would make it unsatisfiable), and odd rows are
reached only from their entries.

**Lemma (inactive cycles; replaces the base argument's).** A cycle is inactive iff it is halted. A halted PC is the PC of the
cycle that halted, an even row (traps happen only at even rows, a sequence's only at its entry: Lemma T), so halted
cycles fetch a well-formed public row.

**Item 2 (fetch index).** Shout authenticates ROM(pc[0:16]) on every cycle. The case split of the base argument's item 2 is
unchanged with "guarded by `active`" read as "guarded by running = 1 ⊕ halt".

**Lemma B (amended).** The address list is {ra1, ra2, wa, ramaddr, pc[0:16]}; ra1, ra2 and wa are 6-bit F2
polynomials in committed bits (halt, we) and ROM bits, so RA_1, RA_2 and WA are one-hot over 64 cells; every other
level is unchanged. The register Twist has K = 64 cells; M0 has x2 = 8192, x10 = 4096 and every other cell 0.

**Item 7 (6-bit registers; replaces the base argument's 5-bit item).** Guest rows address x0..x31 (P5), so on guest cycles the
definitions of ra1, ra2, wa are the reference's port equations restricted to cells 0..31 and the halted read of x10; x0 stays 0
as before (a write to x0 has mode 0, so we = wa = wv = 0). x32..x63 are read and written only by sequence rows, the
entries included (P5; an entry writes v0 = x32), so instructions other than the A sequences neither see nor change
them. Counting the entry as part of its A instruction, x32..x62 carry nothing from one instruction to the next (P4:
a sequence reads them only after writing them), and x63 only the reservation (reservation lemma).

**Public memory (C1).** The initial RAM is the statement's public list (at most 2^13 words),
the public input window and the private window, and RAM Twist's M0 is its multilinear extension as before
(README 5.7). Nothing in the argument depends on the list's length: the cap bounds the statement and the verifier's
O(#words·L) evaluation of the public M̃0.

**Transfers (no target fault).** The base circuit's target fault excluded targets ≡ 2 (mod 4). Here every taken transfer
retires (g_ctl = control): JAL and branch targets are even (P3, which checks every row with jump, br_eq, br_lt or
br_inv set, the fields the circuit's ctl = jump ⊕ br_inv ⊕ br_eq·eq ⊕ br_lt·lt reads) and the JALR target has bit 0
cleared, so a transfer lands on an even PC, which is a row of the table (C2). The reference's refinement step for a normal
control retire applies to every taken transfer, and its trap step to none.

**Compressed rows.** The row of a compressed parcel p is the one-cycle row of its 32-bit expansion E =
`expand_rvc(p)` at the same pc, except pc4 = pc + 2. The reference's public-ROM lemma holds for that row with "own-PC
successor pc4 = pc + 4" replaced by pc4 = pc + 2, and the circuit uses pc4 only as the sequential successor
(`next.pc.sequential`) and as LINK = zext(pc4). So a normal cycle on that row performs E's effect with successor
pc + 2 and, for C.JALR (JALR x1), link pc + 2: the RISC-V semantics of the compressed instruction. Branch and jump
offsets of C.J, C.BEQZ, C.BNEZ are even, so their static targets are even (P3). An illegal or reserved parcel
compiles to the illegal row (cause 2). That E is the ISA's expansion of p was tested evidence, not one of P1–P5: an
exhaustive check of all 2^16 parcels against the independent table decoder of `crates/binary-jolt/tests/imac_ref`, the differential
against Jolt's expander over the 49,152 compressed parcels, and ACT4's Zca files (lockstep runs and signatures
against Sail). None of these tests remains: `imac_ref` and the ACT4 harness were removed with the raw RV64IMAC
proof path.

**32-bit parcels at pc ≡ 2 (mod 4).** Their row is the one-cycle row of the 32-bit instruction at that pc (target
pc + imm, pc4 = pc + 4), the same compiler as at pc ≡ 0 (mod 4); the reference's lemma does not depend on pc mod 4 except
through these two fields.

**Honest machine.** `datapath_rv64imac.micro_step` is the reference one-cycle machine under IALIGN = 16: a running cycle is
active at every PC, and a transfer that the reference traps with cause 0 (target ≡ 2 mod 4) retires (`_retire_transfer`, which writes
the link and continues at the target). It covers the rows of `datapath_rv64imac.Image` and raises `OutsideReference`
elsewhere; the Rust executor (`crates/binary-jolt/src/zkvm/prover/exec.rs`, `MachineJ`) is normative for every row (C4). The
generator's test suite checks the circuit against it: the fault and halted test programs (including transfers to 6 and 10, which reach the
zero parcel there and trap with cause 2), and the reference's cause-0 traps (a JALR to 6, a branch to 10, a JAL to 2, a running cycle at
pc 2), which every witness rejects at `next.halt`.

## RV64A

Under A mode 1 the A instructions compile to ordinary rows (C2). Their argument has four parts: what one row does
(the row lemma), the swap row (the AMOSWAP lemma), what a sequence does (the template lemma, with Lemma T) and the
reservation (Sail's aligned 8-byte granule, C1). Under A mode 0 none of it is used ("A mode 0" at the end).

**Row lemma.** An A row (a sequence row, or AMOSWAP's guest row) is the one-cycle row `i_row` of an RV64I operation
on registers in x0..x63 (C2), with one of two extras on memory rows:
- *store-cause entry*: the W bit `store` is set and q_st = 0 (the entry of an SC or of a non-swap AMO);
- *swap*: `store` is set and q_st selects the store kind of the load's width (AMOSWAP's row and the last row of an
  AMO).

A normal cycle on a plain row performs its operation on the 64-cell register file: the reference's refinement step, whose
register file has 64 physical cells (its TEMP and reserved cells), with 6-bit addresses (Lemma B). On a store-cause
entry, mem_fault_store = mem_fault·store makes a misaligned access trap with cause 6 instead of 4, and the store
Router with q_st = 0 gives Inc_ram = 0, so memory is unchanged; otherwise the row is its load. The exclusions of
the reference's "memory opcode class" lemma that these rows break (mem·store without a store kind, or with both a load and a
store kind) are not used by the circuit: each R2/R128 row and each Router reads only its own fields.

**AMOSWAP lemma.** On a normal cycle of a swap row of width w (4 or 8) at address a = rv1 (offset 0, aligned):
rd ← sext_w(M_w[a]) and M_w[a] ← rs2_w, where M_w[a] is the w-byte value at a before the cycle.
*Proof.* g_mem = 1 and ramaddr = a >> 3 (bound row and definition, item 4 of the base argument). The cycle reads RAM once: the
virtual ramrv is Σ_k RA(k, t)·Val(k, t), the old word, and both the load Router (README 5.4) and the store Router
(5.5) are claims on that one polynomial at their points, which RAM Twist proves against the same Val and RA. The
load Router gives ly = load_w(ramrv, offset) (sign-extended for LW, as LD is full width) and `wv.mode.LOAD` sets
wv = ly (if rd ≠ x0; rd = x0 has mode 0 and writes nothing). The store Router gives Inc_ram = ramrv ⊕
store_w(ramrv, rv2, offset), so the new word holds rv2's low w bytes at a and the old bytes elsewhere. rv2 is read
before the cycle's register write (register Twist: reads at t see Val(k, t), writes enter at t + 1), so rd = rs2
stores the old rs2. A misaligned a traps with cause 6 (store = 1) and writes nothing. ∎
AMOSWAP.W/D is exactly this row (`Extra::Swap` on L{W,D} rd, 0(rs1) with source rs2).

**Lemma T (traps and bounds only at the entry).** Inside a sequence no cycle traps and no bound row can fail unless
the entry's did. *Proof.* P4: no sequence row is a static trap; every memory row reads the entry's base register,
which no earlier row of the sequence writes, with offset 0 and the entry's mask set, so it computes the entry's
address and alignment check, which passed (else the entry trapped and halted, Lemma P); its RAM word index is the
entry's, which passed `ram.address_bound`. The rows' successors are odd rows (< 2^16) or entry + 4, inside the image
(P4). ∎ A trap therefore happens at the instruction's PC, before any write: cause 4 for LR, cause 6 for SC and the
AMOs (store-cause entry), and an access outside RAM is unsatisfiable at the entry, as for any load or store.

**Template lemma.** For each of the 22 instructions, running its rows from a non-trapping entry (the base register
holding a, aligned) with any values in x32..x62 and x63 = enc(R) ends at entry + 4 with x1..x31, memory and x63 equal
to the RISC-V result of the instruction under C1 (rd written last, so rd = rs1 or rd = rs2 aliasing is harmless), and
x32..x62 arbitrary. Write v0..v3 for x32..x35, w for the width, old = M_w[a], and sext for sext_w (identity for
w = 8). The base register holds a on every row up to the last memory row (P4: no earlier row writes it). (`crates/binary-jolt/src/zkvm/rom/atomic.rs`,
checked by `sequences_compute_the_oracle` on edge and random values at both word offsets.)
- *AMOSWAP* (1 row): the AMOSWAP lemma.
- *AMOADD, AMOXOR, AMOAND, AMOOR* (3 rows): L{W,D} v0 (store-cause) gives v0 = sext(old); OP v1, v0, rs2; the swap
  row of v1 gives rd = sext(old), M_w[a] = (v1)_w. The low w bytes of v0 OP rs2 depend only on the low w bytes of the
  operands for ADD, XOR, AND, OR, so (v1)_w = old OP rs2_w at width w.
- *AMOMIN, AMOMAX, AMOMINU, AMOMAXU .D* (7 rows): v0 = old; take = SLT(U)(rs2, v0) for MIN(U), SLT(U)(v0, rs2) for
  MAX(U), so take = 1 iff the result is rs2; mask = 0 − take (all ones iff take); d = (v0 ⊕ rs2) ∧ mask;
  new = v0 ⊕ d = take ? rs2 : old; the swap row stores new and writes rd = old.
- *… .W* (8 rows): as .D with src = v3 = ADDIW(rs2, 0) = sext32(rs2) after the entry, and v0 = sext32(old). Signed
  order of sign-extended values is the signed order of the 32-bit values; sign extension maps [0, 2^31) to itself and
  [2^31, 2^32) to [2^64 − 2^31, 2^64) increasingly, so SLTU on the sign-extended values is the unsigned order of the
  32-bit values. SW stores the low 32 bits of the selected value; rd = sext32(old).
- *LR.W/LR.D* (3 rows): L{W,D} v0 (no store flag: misaligned → cause 4); ORI x63, rs1, 7, so x63 = a | 7 =
  (a & ~7) | 7 = enc(a & ~7) for either width (a is 4- or 8-aligned); ADDI rd, v0, 0, so rd = sext(old). Memory is
  unchanged.
- *SC.W/SC.D* (11 rows each): entry L{W,D} v0 (store-cause: misaligned → cause 6); succ = [x63 = a | 7] (ORI v1,
  rs1, 7; XOR v1, v1, x63; SLTIU v1, v1, 1); ADDI x63, x0, 0; v2 = 0 − succ (SUB v2, x0, v1); v3 = ((rs2 ⊕ v0) ∧ v2)
  ⊕ v0 = succ ? rs2 : v0 (XOR, AND, XOR); S{W,D} v3, 0(rs1); XORI rd, v1, 1. The store writes the low w bytes of v3:
  rs2_w on success and old (memory unchanged) otherwise; rd = 1 − succ; R = none. Since a | 7 = enc(a & ~7), succ = 1
  iff R = a & ~7 (reservation lemma), whatever the widths of the SC and of the LR that set R.

**Reservation lemma.** Let enc(none) = 0 and enc(g) = g | 7 for an 8-aligned g: enc is injective (it only sets the
three low bits, which are 0 in every g) and never 0. At every instruction boundary x63 = enc(R).
*Proof.* Initially x63 = 0 (C1). Guest rows never write x63 (P5: they address x0..x31). Within a sequence, P4 allows
x63 to be written at most once, only as LR's `ORI x63, base, 7` (= enc(a & ~7), a the entry's address) or SC's
`ADDI x63, x0, 0` (= enc(none)); an entry is a load row (mode LOAD, writing v0), neither of these, so P4 forbids an
entry to write x63, and AMO sequences do not write it (their templates). A trapping entry writes nothing. So x63
changes exactly as R does under C1: LR sets the granule of its address, every SC clears it, nothing else touches it. SC's success test x63 = a | 7 = enc(a & ~7) holds iff R = a & ~7, by injectivity and
enc(none) = 0 ≠ enc(a & ~7). This is C1's granule rule. ∎

**A mode 0.** Under A mode 0 the table has no sequence: every A word compiles to its one-cycle row, the illegal row
(cause 2) with pc4 = pc + 4, every odd row is zero, and P4 and P5 hold vacuously for odd rows (`halfword::compile`).
The argument of the previous section (this section's lemmas are not used) then proves the claim for C1's RV64IMC
EEI, in which every 0x2F word is illegal. That execution is also the image's RV64IMAC execution, because no
satisfying trace executes an A word:
1. A running cycle at an A word fetches the illegal row, so it traps with cause 2 (static_trap = (1 ⊕ halt)·strap,
   static_cause = scause = 2) and the next cycle is halted (next.halt = halt ⊕ trap).
2. A halted state holds its PC and cause (the hold rows; on a halted cycle static_trap = 0 and mem_fault = 0, so
   trap = 0).
3. The boundary requires halt = 1 and cause = 3 at T − 1 (README 5.2). A cycle t executing an A word is running, so
   t < T − 1, and by 1 and 2 cause(T − 1) = 2: no satisfying trace contains one.
4. Up to its first A word, an image's RV64IMC and RV64IMAC executions coincide (every other word, including the
   other 0x2F words, means the same under both). A satisfying trace reaches EBREAK without executing an A word, so its
   projection is the RV64IMAC execution.

So A mode 0 accepts only true RV64IMAC statements, those whose execution reaches EBREAK without executing an A
instruction: a loss of completeness (images that execute A instructions are proved under A mode 1), not of soundness.

**A mode 1.** An image's A parcels compile to sequences wherever they are (also phantom parcels inside other
instructions, which a jump may reach), and the lemmas above hold for each; the image is in the domain of C1, which
prover and verifier check before anything is proved.

## The Jolt EEI

The [guest protocol](jolt.md) uses Jolt's tracer at the pin
`44a878f0`, stated in [J5](jolt/J5-eei.md) with the tracer itself (`crates/binary-jolt/src/zkvm/jolt_eei/reference.rs`) as the
executable semantics; this section is its refinement argument. Section numbers J2-J14 are those of
[Jolt compatibility](jolt.md).

**Claim (Jolt; J2.2).** Let a satisfying assignment be given for every Jolt relation: the RV64IMAC protocol's CPU rows
with 7-bit register fields (J8.4) and J9's PC, Next and the Jolt boundary (J5.7), Shout on the Jolt table (J9), the
register Twist with K = 128 and M0 = 0, the RAM Twist of J6.5 (window, M0 of J6.2, region terms, final-RAM term), the
Routers, the definition layers (with acc_ld and acc_st in DL-A), and the slot claims (J7, J9, J10). Then there are an
untrusted string of at most D bytes, the trusted string committed in C_T (or none), and an initial advice tape such
that the tracer's run from the entry state halts within T cycles without a fault; the projection of the assignment
onto (pc, x1..x31, v32..v39, RAM) at instruction boundaries is that run, step by step, repeated at its halt; and the
tracer's panic flag at the halt is p, the final output words are the statement's outputs and the termination word is
1 - p. (Stated deviation, J2.2, J11.6 D1-D6: at a call of one of the four grumpkin and P-256 advice-only inlines
the run is the tracer's with that call's stored words replaced by the proved ones, which the guest SDK's check accepts
when the guest runs it after the call (under D2, any words), or, at D5 and D6, a step the tracer refuses (D5) or
never completes (D6).)

**Proof structure.** Induction over instruction boundaries (the cycles that fetch a guest row), using the
one-cycle refinement step for single-row instructions and the template lemmas for sequences, with these facts.
1. **Lemma B (amended).** The address list is {ra1, ra2, wa (7 bits), ramaddr (L bits), the fetch coordinate (J9)};
   acc_ld and acc_st are F2 polynomials in the committed memory_access and the ROM bits `ld` and `store`, so they
   are bits (level 3 of Lemma B, below the RAM address they gate); every other level is as in "IALIGN = 16 and RV64C". RA, RA_1, RA_2, WA are one-hot.
2. **No trap, the halt** (J5.7): halt(T - 1) = 0 with persistent halts gives trap(t) = 0 on every cycle; the last
   cycle is a non-trapping step from pc to pc on a `halt_ok` row, so the trace ends in the tracer's halt state.
3. **Lemma W** (J6.1): every access is at its window index; an access outside the window is unsatisfiable.
4. **Lemma R** (J6.3): no access in F_ld (loads) or F_st (stores); with the J5.4 table this is "no memory fault of the
   tracer, no load of the panic or termination word, no store into the text, and with p = 0 no store into the panic
   doubleword".
5. **Lemma M0** (J6.2, J7): RAM Twist's M0 is the entry memory as the tracer's loads see it on every load-permitted
   doubleword.
6. **Lemma D (the device as a memory).** Under 4 and 5, every load returns the tracer's value. *Proof.* A permitted
   load is in [0, k_pan) or [k_ram, k_h). Advice and input doublewords are store-forbidden, so they keep M0's value,
   which is the device's immutable string (`JoltDevice::load`). The output region is a memory in the tracer too: a
   store writes each byte into `outputs` (a narrow store first reads the doubleword through the device, then writes
   all eight bytes back), and a load returns `outputs` or 0; M0 = 0 there. RAM from k_ram up is the tracer's RAM. The
   panic and termination doublewords are never loaded, and no swap or AMO reads them (those rows have `ld` = 1), so
   the values RAM Twist keeps there are never observed. ∎
7. **Lemma F (fixed image).** Every cycle at an instruction boundary fetches the row compiled from the image's
   instruction at its PC (Shout and J9's compile rule), which is live only if Jolt's execution decoder accepts the
   instruction and its bytes lie in the text (and, for an inline word, only at an instruction start of Jolt's linear
   sweep, J5.6 N9). By 4 no store reaches a text doubleword, so the tracer, which fetches
   from memory (`fetch_word` reads four bytes; a compressed parcel uses the low two), sees the image's instruction.
   An instruction the tracer would refuse, or a PC outside the text, has a non-live row: `fetch.live_slot` makes the
   cycle unsatisfiable. ∎
8. **Registers** (J8.4): P5J; cells 1..31 and 32..39 are the architectural registers at every boundary; temporaries
   carry nothing across boundaries.
9. **Sequences.** The template lemmas of J8.2 (CSR, trap), J8.3 (RV64A), J11 and J12, under J9's placement premises
   (entry at the guest row, rows in order, exits of J3.2 item 4).
10. **Statement** (J6.4, Lemma O): the final words of the output window are E.

*Step.* At boundary cycle t_i with projection σ_i (the tracer's state after i steps), the cycle fetches the image's
instruction X at pc_i (7). If the tracer faults on X from σ_i, the corresponding row condition fails (J5.5 table: a
non-live row, a misalignment trap excluded by 2, a forbidden access excluded by 4, a failed assert of J8.3 or J12, an
inline abort of J11). Otherwise, for a single-row X, the one-cycle step applies on cells 0..127 with RAM accesses
at the window index (3) returning the tracer's values (6), so the next boundary's projection is the tracer's σ_{i+1};
for a sequence, the template lemma gives σ_{i+1} at the sequence's exit. By 2 the trace's last cycle repeats the
tracer's halting step, which changes nothing, so the final state is the halt state, and 10 gives the I/O words; the
panic flag equals p by J5.7. ∎

**Honest machine.** The tracer's `Cpu::tick` is the reference for every Jolt step; the Jolt witness generator must
produce, on every corpus run, the tracer's PC, registers x1..x39 and stored doublewords at every instruction boundary
(J5.9).
