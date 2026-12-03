# Jolt guest execution protocol

Status: research prototype, not admitted: no production admission, QROM, hiding or new security parameter is claimed.
This specification covers Jolt guest ELFs in the Jolt execution environment. The base reductions are specified in [RV64IMAC](rv64imac.md).
J15 lists the open items; none changes a site or a constraint of this text.

**Citations.** Unprefixed paths are this repository. `jolt:` is a16z/jolt at the pin
`44a878f0748ccb176064312794d95440f525a180`. **The executor `crates/magnetar/src/zkvm/jolt_eei/` is the executable
semantics** of the Jolt EEI (`machine.rs`, `layout.rs`, `image.rs`, `decode.rs`, `ext.rs`, `inline.rs`, with
`crates/magnetar/src/inlines/`), checked by a differential against Jolt's tracer that is bit-exact at every step on
the tested programs. Where this spec and the executor differ, the spec names the difference in J5.6 or J18.

## J0. Summary

- **Spec version** `magnetar/jolt/shared-row-skip4/v1`, separator `magnetar/jolt/1`. The parameter-set identity includes the fixed EEI identifier 1 and the PCS backend byte.
- **Guest semantics** (J5): Jolt's tracer at the pin, bit-exact at instruction boundaries, on Jolt's memory layout from a
  per-program `MemoryConfig`; every condition under which the tracer panics is unsatisfiable; the statement is read
  from final RAM as Jolt's verifier reads it.
- **RAM** (J6): one window of 2^L words from `io_start`, addresses biased in the ROM immediates; a per-cycle region
  check (loads and stores against public masks of the layout) inside the RAM Twist; M0 composed of the input, the
  advice and the program image; a final-RAM I/O check on the output, panic and termination words.
- **Advice** (J7): untrusted advice in G at a prover-declared power-of-two length; trusted advice in its own slot.
- **Traps, CSRs, RV64A, register file** (J8): 128 register cells in Jolt's numbering; ECALL, MRET, CSRRW, CSRRS and
  RV64A as sequences of existing row kinds with Jolt's semantics.
- **Program** (J9): a halfword code table over a code window of 2^w_pc bytes from `RAM_START` (w_pc <= 30, per
  program), sequences in a pool executed at odd fetch coordinates, committed PC bits 16 + w_hi (240 per cycle for
  text up to 16 MiB), AUIPC as a constant, two program modes (full for small images, committed with a program
  slot), and a sparse Shout prover.
- **Slots and backend** (J10): the layout program (preprocessed), trusted advice (trusted), trace G (per proof); the
  backend byte 0 Akita, 1 WHIR, 2 flock; one per-slot Mosaic per precommitted slot over its logical size (so the
  frontend's sites do not depend on the backend), one opening per slot, every commitment on a certified row (Akita:
  no new row or SIS instance).
- **Inlines** (J11) and **virtual rows** (J12): Jolt's own inline templates at the pin, translated row by row into
  per-site sequences (route a+: helper modes ANDN, ADVICE, ROTR/ROTRW, the W bit `xr`), for all 27 of the pin's
  inline kinds; asserts as branches to an unsatisfiable target; `spoil_proof` a hard constraint; strict secp256k1 and
  P-256 (canonical outputs, aborts unsatisfiable); SECP256K1_GLVR_ADV with an exact pinning check; the four other
  advice-only kinds as pure-advice rows checked by the guest SDK (the one stated deviation from the tracer, J2.2).
- **Fiat-Shamir** (J13): every new site of J3.6 within 2^-128 per query with grinding; the ledger, TeX and theorem
  audit.
- **Generality** (J14): every limit is a per-program or per-proof parameter with a stated range, binding and
  behaviour at the limit; nothing is sized to particular programs.

## J1. Design decisions

**Precedence.** The tracer's functional semantics is the contract: nothing the tracer aborts on, and no outcome the
tracer never produces, may be provable, with the single exception of J2.2 ("The one deviation").

| Decision | Where |
|---|---|
| Bit-exact with Jolt's tracer at the pin | J2 (the contract), J5, J8, J11, J12 |
| M-mode traps and CSRs, bit-exact with `jolt:specs/m-mode-trap-csr-semantics.md` | J8 |
| Inlines as RV64IM sequences (route a+, helper rows); precompiles later | J11 |
| A new spec version | J4 |
| The PCS behind one seam, binary-only commitments, BitZ option A, the backend byte in the identity | J10, J13 |
| Proof-size targets (<= 0.6 MB Akita, <= 1 MB hash backends) | J10, J13 |
| Untrusted advice in G at a declared power-of-two length | J7, J10 |
| `spoil_proof` (`VirtualAssertEQ` imm 2) is a hard constraint | J12 |
| SECP256K1_GLVR_ADV gets an **exact pinning check** | J11.6 |
| GRUMPKIN_DIVQ_ADV, GRUMPKIN_DIVR_ADV, GRUMPKIN_GLVR_ADV, P256_FAKE_GLV_ADV: **the guest SDK's checks are accepted**: provable pure-advice rows, the SDK's checks enforced by the hard `spoil_proof`; the one deviation from the strict tracer contract, stated in J2.2 | J11.6, J12.7, J14, J18 |
| Helper rows (route a+) | J11 |
| secp256k1 semantics **strict**: division by zero or a dividend >= m aborts and is unprovable; outputs are canonical | J12 |
| PC bits 16 + 8 (P_W = 16 + w_hi, J9.1) | J9, J10 |
| Committed-program mode (the verifier-rebuilt table stays for small images) | J9, J10 |
| Generality: every limit a per-program or per-proof parameter | J14 |
| Unprovable by design: self-modifying code, execution outside the fixed image, the tracer's panics | J5.5 |

## J2. The contract, terms and notation

### J2.1 The reference semantics

The **Jolt EEI** E_J(Π) of a program Π (J14) is the partial transition system that Jolt's tracer at the pin, built
with Jolt's full inline registry (`jolt-inlines/fixtures`, profile `RV64IMAC_JOLT_ALL_INLINES`: the 27 0x0B kinds of
J11.1), implements for Π's ELF and `MemoryConfig` (`jolt_eei::reference` steps it per guest instruction): an
architectural state σ = (pc, x1..x31, the reservation registers v32, v33, the six CSR registers v34..v39, RAM from
`RAM_START` to the heap end, the I/O device below it, the advice tape and its read position), one step per guest
instruction, and **no step** where the tracer panics (`jolt_eei::reference::Fault`). J5 states E_J normatively; J5.6
lists the places where it **normalizes** the tracer (where the tracer's device is not a memory, or where Jolt's
prover could not prove the tracer's run), each a completeness restriction, never a different successor state.

### J2.2 What a Jolt proof claims (soundness)

For a statement (Π, n, L, public I/O (inputs, outputs, panic bit p), trusted-advice commitment, declared untrusted
advice length) and a satisfying assignment of every Jolt relation:
1. there are an untrusted-advice string U (at most the declared length), a trusted-advice string A_T (the one
   committed in the trusted slot) and an initial advice tape (prover-chosen; long enough that no advice read reaches
   its end, so every advice read is free, as in Jolt's proof) such that E_J(Π) with these inputs runs from the entry
   state **to the tracer's halt** (the first step that leaves the PC unchanged and would leave it unchanged again,
   `Cpu::tick`, `has_stalled`), whose halting step is executed at one of the T = 2^n cycles,
   without reaching a state with no step;
2. the projection of the assignment onto the architectural state at instruction boundaries is that run, step for
   step (every register, CSR register, reservation and the PC equal; every RAM doubleword from `RAM_START` equal;
   below `RAM_START`, the output bytes equal and the inputs and advice unchanged), followed by repetitions of the
   halting step, which change nothing (J5.7);
3. the tracer's panic flag at the halt equals p, and the final-RAM words of the output region equal the statement's
   outputs (zero-padded) and the termination word equals 1 - p, the words Jolt's verifier checks
   (`jolt:crates/jolt-program/src/preprocess/public_io.rs` `PublicIoMemory::new`).

**The one deviation.** It concerns the four SDK-checked advice-only inlines GRUMPKIN_DIVQ_ADV,
GRUMPKIN_DIVR_ADV, GRUMPKIN_GLVR_ADV and P256_FAKE_GLV_ADV (J11.6). Jolt's rows for them only store advice words, and
the tracer's words come from a host function that the rows never check; the guest SDK's checks after each call are
accepted instead, and they end in `spoil_proof` (a hard constraint, J12). At such a call every register and every RAM word
other than the call's stored words is the tracer's (a pointer the tracer cannot read is unsatisfiable, J11.3 R5), and
the stored words W may differ from the tracer's W_T exactly as J11.6 lists:
- **D1**: GRUMPKIN_DIVQ_ADV, DIVR_ADV with a = b = 0, where `div_assume_nonzero` accepts every canonical c and the
  tracer stores 0;
- **D2**: any of the four, called without the SDK's check that follows it: any words;
- **D3**: GRUMPKIN_GLVR_ADV: any other GLV-lattice point with magnitudes < 2^128, or a negative zero;
- **D4**: P256_FAKE_GLV_ADV: any (a, b) with b·u ≡ a, |a|, |b| < 2^128 and b ≠ 0 (the SDK spoils on b = 0,
  `jolt:jolt-inlines/p256/src/sdk.rs:908-912`), including (-a, -b) (R itself is pinned by the SDK's curve checks);
- **D5**: P256_FAKE_GLV_ADV with an off-curve point, where the tracer **aborts** but the rows are satisfiable
  (unreachable through the SDK: `ecdsa_verify` checks the point first);
- **D6**: GRUMPKIN_DIVQ_ADV, DIVR_ADV with a raw divisor b = k·m, k ≥ 1 (its Montgomery limbs a nonzero
  multiple of the modulus), where the tracer **does not terminate** and J2 refuses the run as `NonTerminating`, but
  the rows are satisfiable with any stored words (R5 checks only the pointers); unreachable through the SDK's own
  constructors, arithmetic and deserialization, reachable by wrapping a non-canonical arkworks element in
  `GrumpkinField::new` or by a hand-written call; where the SDK's check follows, it accepts only the dividend 0, with
  any canonical c (J11.6).
For a program that executes such a call, items 1-3 hold for the run of E_J(Π) in which each such call stores the
proved words W instead of W_T (D1-D4) or, at D5 and D6, takes the step the tracer refuses (D5) or never completes
(D6); where the guest runs the SDK's
check after the call, the check holds on W (else the trace is unsatisfiable), and under D2 nothing constrains W. For a guest whose elements and points come from the SDK's own constructors, arithmetic and
deserialization only D1, D3 and D4 remain, and they preserve what the guest
relies on (b·c = a; a valid decomposition, so the same point). No other kind, instruction or EEI rule deviates.
SECP256K1_GLVR_ADV is exact (its pinning check, J11.6).

Jolt's proof is of a **prefix** of the run (its trace may end after any jump). The termination word rules out a
truncated success claim only under the SDK's convention of writing it last (`jolt:crates/jolt-program/src/preprocess/public_io.rs:47-50`);
a general ELF need not follow it. Jolt proves the whole run to the halt instead (a boundary condition, J5.7), which
excludes a prefix for every ELF, because a prefix can claim outputs the tracer's run never ends with; the termination
word is still checked, as Jolt checks it.

### J2.3 What an honest prover can prove (completeness)

Every run of E_J(Π) on inputs within Π's limits that reaches the tracer's halt on a `halt_ok` instruction (J5.7)
at a cycle < T = 2^n for an admitted n, with the termination word 1 - p and the panic word p, that stays inside the
declared window 2^L (J6.1), and whose M cycles number at most T/2 (they then fit one table of 2^ℓ0 rows,
L_MIN <= ℓ0 <= n - 1, the M extension's M4; with a pair table its 2^ℓ′ slots hold the paired M cycles and the single
table's 2^ℓ rows the others; a run without M cycles has no table, ℓ = 0), has a satisfying assignment **for some admitted (ℓ, ℓ′)**: the honest
prover takes ℓ′ = 0 (no pair table) whenever BitZ's M16 matching does not exist for the run, for example an image
that contains MULHU but executes only MUL. In this frontend ℓ = 0 (no M table, no M stage) is admitted for every P,
an extension of the RV64IMAC protocol's admission, whose M12 keeps ℓ = 0 iff P = 0: the honest prover takes ℓ = 0
(and ℓ′ = 0) iff the run has no M cycle, and Spartan's m.cover row with the public zero mcov column then proves that no
cycle is a guarded M cycle (J13.2). The restrictions against the tracer are exactly J5.5 and J5.6, each also a restriction of Jolt's prover
at the pin or listed in J18 as a difference.

**The general-row prefix (ℓ_g, J10.2).** This frontend commits the single M table's R and carry chains C1..C4 on its
first 2^ℓ_g rows only (L_G_MIN = 6 ≤ ℓ_g ≤ ℓ; ℓ_g = 0 without an M table), Q and T on all 2^ℓ rows. Its honest table
is ordered [general rows | simple rows | padding] (simple: MUL, MULHU, MULW; general: MULH, MULHSU and the eight
divisions), each part in cycle order, with z_R = 0 on the simple rows (which M6 permits: there R = 0 and z_R is a
one-sided hint), and the honest ℓ_g is max(6, ⌈log2(#general rows)⌉). Every run with a satisfying assignment at
ℓ_g = ℓ has one at that ℓ_g. The honest pairing rule (bitz.md M16.1) compares the committed M bits with this
frontend's row cost: the pair table is taken iff pairing is on, P has MUL and MULHU, the pairs p number at least 64 and at
least a quarter of the M cycles, ℓ′ = max(L_MIN, 1 + ⌈log2 p⌉) ≤ n, and 32·2^ℓ′ + 96·2^ℓ < 96·2^ℓ0, the prefix's 320·2^ℓ_g bits being the
same with or without pairs (pairs take only MUL and MULHU) and cancelling; M16.1's text keeps the 416-bit row for the
RV64IMAC protocol.

### J2.4 Terms

- **Guest instruction**: one instruction the tracer executes (one tick). **Cycle**: one row of Magnetar's trace.
  A guest instruction is one cycle or a **sequence** of cycles (J9 places sequences; A, C and the trap/CSR
  instructions define them).
- **Guest row**: a code-table row compiled from the instruction at its own PC. **Sequence row**: a row of a sequence
  other than its entry. **Pool row**: a sequence row placed outside the guest PCs (J9).
- **Architectural PC** pc_A (64 bits, Jolt's) and **fetch coordinate** pc_F (the committed PC bits, J9). On every
  cycle of a guest row pc_A = code_base + pc_F; sequence rows carry their instruction's pc_A as a ROM constant.
- **Window**: the 2^L doublewords [io_start, io_start + 2^(L+3)) (J6.1). **Biased address** s' = addr - io_start
  (mod 2^64). **Word index** k = s'[3..3+L].
- **Region masks** F_ld, F_st ⊆ {0,1}^L: the word indices a load, resp. a store, may not touch (J6.3).
- Every other symbol is the RV64IMAC protocol's (README 2; [rv64imac.md](rv64imac.md) C0-C8).

## J3. Interfaces between the parts (normative registry)

Every item a part defines that another part reads. **Part A** is the execution environment (J5-J8, J14, J17, J18),
**part B** the program and the commitments (J9, J10, J13), **part C** the inlines and virtual instructions (J11,
J12).

### J3.1 Register file (part A, J8.4)

| Cells | Role (Jolt's numbering, `jolt:tracer/src/utils/virtual_registers.rs`) | Written by | Read by |
|---|---|---|---|
| 0 | x0 (zero) | nobody (we = 0) | all |
| 1..31 | guest registers | guest rows; the rows of A's templates (J8) and of C's guest-instruction templates (J12: AdviceLB/LH/LW write their declared rd) that write the instruction's rd; never C's inline sequences (J11, P-I5) | all |
| 32, 33 | LR/SC reservation, word and doubleword (v32, v33) | A's RV64A sequences only | A's RV64A sequences |
| 34..39 | mtvec, mscratch, mepc, mcause, mtval, mstatus (MIE, MPIE only) | A's trap/CSR sequences only | A's trap/CSR sequences |
| 40..47 | sequence temporaries (Jolt's instruction registers) | any sequence | the same sequence, after writing |
| 48..127 | inline registers (Jolt's `allocate_for_inline`) | C's inline sequences | the same sequence, after writing (where Jolt's sequence reads a never-written inline register, which Jolt keeps at 0 between inlines, C's template reads x0) |

7-bit register fields (ra1, ra2, wd and the virtual-defined ra1, ra2, wa); register Twist K = 128. Initial values all
0 (Jolt's entry state; mstatus reads 0x1800 because reads OR in MPP). Premise **P5J** (register isolation; checked
by the table builder on every row, J9), per row class:
1. a row compiled from a plain instruction (the one-cycle row of an RV64IMC instruction, or a single-row mode of C,
   J12) addresses cells 0..31 only;
2. every row of an instance of one of A's templates (J8, including the one-row templates such as `CSRRS rd, c, x0`,
   and the template's entry at the guest slot) addresses only x0, the instruction's operand registers and the cells
   its template names; only these templates name cells 32..39, each exactly the cells J8 lists for it;
3. every row of an instance of one of C's inline templates (J11) names only x0, the site's operands and cells 40..127
   (P-I5); a row of one of C's guest-instruction templates (J12, the AdviceL* lowering) writes only x0 or the
   instruction's declared rd and never a cell in 32..127 (J12's premise P-V);
4. within an instance, a row reads a cell in 40..127 only after an earlier row of the same instance wrote it.
Jolt's rows that zero the inline registers at the end of an inline are therefore dropped (C, J11): no cell in
40..127 carries a value across an instruction boundary that any row reads.

### J3.2 Code table and sequences (part B, J9)

B defines the row index space, the committed PC bits (16 + w_hi; 16 + 8 for text up to 16 MiB), the guest rows, the placement of sequences and the
premises the table builder checks. What A and C rely on:
1. **Compile.** Each guest row is compiled from the instruction Jolt's execution decoder accepts at that PC
   (`jolt_eei::decode::instruction(.., When::Execute)`), with compressed parcels expanded. A PC whose instruction
   Jolt does not decode, or whose bytes are not all inside the text `[text_start, text_end)`, or that holds an inline
   word (0x0B, 0x2B) but is not an instruction start of Jolt's linear sweep (J5.6 N9), gets a **non-live row**:
   fetching it is unsatisfiable (`fetch.live_slot`).
2. **Templates.** A (J8: ECALL, MRET, CSRRW, CSRRS, EBREAK, FENCE, the 22 RV64A instructions) and C (J11, J12) hand B
   *templates*: a row list over the RV64IMAC protocol's row kinds plus C's new modes, with symbolic operands (rd, rs1, rs2, rs3, imm,
   the instruction's pc_A and length). B instantiates every template **per instruction site** (entry at the guest
   row, the other rows in the pool), as Jolt's bytecode does, and checks the template premises.
3. **Constants.** Every sequence row can use the instruction's pc_A (or pc_A + len) as its 64-bit `imm` (mode IMM);
   LINK is not used in sequences (J9's P4J.3), and AUIPC compiles to mode IMM (J9.1).
4. **Exits.** A sequence ends (a) sequentially at pc_A + len, or (b) at a dynamic target through JALR on a register
   (ECALL → mtvec, MRET → mepc: J8). The RV64IMAC protocol's P4 forbids control rows in sequences; B's premise replaces it
   for (b). Asserts (C) are branch rows to an unsatisfiable target (below).
5. **Transfers.** A taken JAL, branch or JALR target must lie in the code window and on a live guest row
   (unsatisfiable otherwise); B states the bound rows for code_base = `RAM_START` = 2^31.
6. **Memory rows.** Every row with `mem` = 1 (guest, sequence or pool) carries the **biased immediate** imm + c_ram
   (J3.3) and the access-kind bits `ld`, `store` of J3.3; B's and C's compilers apply both.
7. **`halt_ok`.** A W bit that is 1 exactly on guest rows of single-row instructions other than a JALR with
   rd = rs1 ≠ x0; A's boundary (J5.7) claims rom.halt_ok(T - 1) = 1 (a Shout claim).

### J3.3 RAM (part A, J6)

1. c_ram = 2^64 - io_start (mod 2^64) is added to the 64-bit `imm` of every memory row; the adder gives
   s' = rs1 + imm + c_ram = addr - io_start. io_start is a multiple of 2^(w+3) >= 8, so s'[0..3] = addr[0..3] and
   the alignment checks and Router offsets are the RV64IMAC protocol's.
2. ramaddr = g_mem·s'[3..3+L]; `ram.address_bound` forces g_mem·s'[3+L..64] = 0 (the RV64IMAC protocol's rows, unchanged).
3. **Access kinds.** W bit `store` = 1 iff the row writes RAM; new W bit **`ld`** = 1 iff the row's access is a
   read the guest observes (a load, including rd = x0; a swap; an LR or AMO read). Premise P_mem (table builder):
   `mem` = 1 iff `ld` ∨ `store`. Virtual-defined columns **acc_ld** = g_mem·rom.ld and **acc_st** = g_mem·rom.store,
   proved by DL-A (J6.3).
4. **Region check** (J6.3): one more pair of terms in RAM Twist's read-checking sumcheck, at a fresh point ρ_z ∈ K^n,
   proving acc_ld(t)·F_ld(ramaddr(t)) = acc_st(t)·F_st(ramaddr(t)) = 0 on every cycle. No committed bit. The masks
   are public functions of the layout and of the statement's panic bit (with p = 0 the panic word is store-forbidden,
   so the tracer's flag stays clear; the panic and termination words are always load-forbidden, J5.6).
5. **M0** (J6.2) = input (public) + trusted advice (slot claim, J7) + untrusted advice (G claim, J7) + program image
   (B: verifier-computed in full-program mode, a program-slot claim in committed mode) + zero elsewhere. Interface:
   each term is a function of (r_k ∈ K^L, ν ∈ K^6) supplied by the part that defines it; A adds them.
6. **Final-RAM I/O check** (J6.4): one more term, RA((r_f ‖ c), t)·Inc_ram(r_o, t) over the aligned block holding
   the output, panic and termination words, batched into RAM Twist's Val evaluation; outputs: one RAM address claim
   (a second tree in Trees A's D = 32 group) and one Mosaic claim on Inc_ram.

### J3.4 Committed data (part B, J10; contributions)

| Contribution | Part | Bits | Placed by |
|---|---|---|---|
| the RV64IMAC protocol's CPU components (232 bits per cycle) | — | 232·T | B (that protocol's placement) |
| high PC block D.pc_hi | B | w_hi·T, w_hi = 2^⌈log2(w_pc − 16)⌉ for w_pc > 16 and 0 otherwise (8 for 21 <= w_pc <= 24; J9.1) | B |
| untrusted advice U, 8·D bits at the declared D = 2^d bytes | A (J7) | 8·D | B (G's spare region) |
| M tables and design C's P.T, the RV64IMAC protocol's with this frontend's general-row prefix (J10.2) | — | single table 96·2^ℓ + 320·2^ℓ_g, P.T 32·2^ℓ′ | B |
| precompile witnesses (not yet supported, J12.5) | C (hooks only) | — | B (budget only) |
| trusted advice, its own slot (8·cap_T bits) | A (J7) | slot | B (slot layout) |
| program table and image words, the program slot (committed mode) | B | slot | B |

A and C add **no other committed bit per cycle**: the register file's wider addresses, acc_ld, acc_st, the new modes
and the helper rows are ROM fields or virtual-defined columns.

### J3.5 New row kinds and modes (part C, J11, J12; used by A)

C defines the mode ADVICE (no wv row: the written value is the prover's, within the
range the tracer can produce: for AdviceL{B,H,W,D} the sign extension of 1, 2, 4 or 8 bytes);
the mode ANDN (wv = xa ^ and); the shift-Router kinds 6 = ROTR and 7 = ROTRW (zero-extended; an amount >= 32 gives
REV8W); the W bit `xr` (xa = rv1 ^ rv2); `VirtualHostIO` as a no-op row; and **asserts as ordinary branch rows to an
unsatisfiable SINK target** (below code_base, so the transfer bound of J3.2 item 5 fails when the branch is taken):
`VirtualAssertEQ rs1, rs2` is "branch if rs1 ≠ rs2 to SINK", `VirtualAssertLTE` "branch if rs2 < rs1 (unsigned) to
SINK". A uses the immediate form of the latter in LR/SC (J8.3): `BLTU rs1, imm = 2^31, SINK` (br_lt with use_imm,
which premise P1 allows). mode_guard stays 16 wide. No committed bit and no new Fiat-Shamir site (J3.4, J3.6).

### J3.6 Stages, claims and Fiat-Shamir sites (part B, J13; contributions)

| New or changed | Part | Sites (B accounts them) |
|---|---|---|
| register Twist K = 128 (7 address rounds) | A | 7 address rounds |
| RAM Twist: L address rounds for L up to 32 (J14) | A | L rounds |
| RAM Twist read checking: region terms, zero-check point ρ_z | A | ρ_z (n elements, loss n) and γ (4 elements) in one run of loss n + 1, ρ_z grinding ⌈log2(n + 1)⌉ |
| RAM Twist M0: advice terms | A | none (claims only) |
| final-RAM I/O check, batched into RAM Twist's Val evaluation | A | (r_f, r_o): v + 6 elements, loss v + 6, and β (3 elements) in one run of loss v + 7, grinding ⌈log2(v + 7)⌉; **no new rounds** (J6.4, J6.5) |
| Trees A: a second tree in the D = 32 group (RA at ρ = (r_f ‖ c)) | A | γ, σ of that group: one more element each |
| DL-A: acc_ld, acc_st | A | DL-A's γ: 2 more claims |
| boundary: pc(0) = entry, halt(T - 1) = 0, rom.halt_ok(T - 1) = 1 | A | none: known-value claims (J5.7) |
| Shout over the wide table, sparse, committed program, per-slot Mosaic | B | B |
| C's new modes and Router families | C | C states them; B accounts |

Order of stages: B (J13.2); A's region check and final-RAM check run inside RAM Twist's steps 1 and 2 (J6.5).

### J3.7 Parameters (part A, J14; rows from B and C)

The per-program record Π and the per-proof values, each with its range, binding and behaviour at the limit: J14. B
contributes the code-size, program-mode, backend and slot rows; C the inline-set row.

## J4. Parameter set, program key and statement (part A; B's fields marked)

Every digest is the RV64IMAC protocol's `digest_framed(tag, parts)` = H(‖_{x ∈ [tag] ++ parts} u64_le(len x) ‖ x), with H
jolt-transcript's digest hash, SHA3-256 by default: **the tag is length-framed like every part**
(`crates/magnetar/src/zkvm/statement.rs:38-44`). The verifier computes every field from its
own inputs (the program key from its caller, the statement's public values), never from the proof. Values outside
their J14 ranges are refused before the transcript starts.

### J4.1 Parameter-set identity

Tag `magnetar/jolt/parameter-set`; parts, in order:
1. spec version `magnetar/jolt/shared-row-skip4/v1`;
2. **Execution environment identifier**, one fixed byte: 1 (J5);
3. n, L, ℓ, ℓ′, ℓ_g (u64 LE each; ℓ_g the single M table's general-row prefix, J10.2, 0 without an M table), the
   BitZ profile (the RV64IMAC protocol's encoding);
4. A mode, one byte: 1 for RV64A as specified by Jolt (J8.3);
5. **backend byte** (B, J10): 0 = Akita, 1 = WHIR, 2 = flock, right after the A mode;
6. the **circuit manifest digest**. `digest_framed(magnetar/jolt/circuit-manifest, [kind (1 byte), L (u64 LE), w_pc (u64 LE),
   A mode (1 byte), the parametric description's digest, the instance's CPU manifest digest, the M circuit's manifest
   digest for the operation set P])`. Jolt CPU circuits are **instantiated from one parametric description**
   (the Jolt generator of `tools/protocol/cpu`), which prover and verifier run for their (L, w_pc); they are not
   distributed as one artifact set per pair (the 16 × 22 = 352 pairs of J14's ranges). The preimages
   (`tools/protocol/cpu/emit_jolt.py`; the store Router's claims carry the producer `store`, the pool tag):
   - **PD**, the parametric description's digest: `digest_framed(magnetar/jolt/cpu-parametric-description,
     [VERSION, path_1, bytes_1, ..., path_10, bytes_10])` with VERSION = `magnetar-jolt-kind1-cpu-proto` and the ten
     generator sources in this order (`emit_jolt.PARAMETRIC_SOURCES`): `tools/protocol/cpu/{datapath_jolt, layout_jolt,
     emit_jolt, datapath_rv64imac}.py`, `tools/protocol/base/{circuit, datapath, microcode, onecycle_datapath,
     onecycle_microcode, onecycle_router}.py` (repository paths as bytes, then each file's bytes). Pinned value:
     PD = `c3408f307198cd49147baac525600e95c4c057ceb6a8906320652fd3eb999e51`; a generator change changes PD and the
     spec;
   - **IM**, the instance's CPU manifest digest: SHA3-256 of the instance's `manifest.json`, the JSON object
     {`version`: VERSION, `kind`: 1, `L`, `w_pc`, `w_hi`, `a_mode`, `artifacts`: {each of `matrices.json`,
     `dag.json`, `layout.json`, `rom-schema.json`, `block-manifest.json`, `counts.json`: its SHA-256},
     `parametric_description`: PD (hex), `admitted`: false} with sorted keys, indent 1, ASCII and a trailing newline,
     as the RV64IMAC protocol's CPU manifest digest; `artifacts/protocol/cpu-jolt/grid.json` lists all 352
     (`identity_known_answers` in `crates/magnetar/src/zkvm/circuit/jolt.rs` recomputes IM in this format);
   - **M**, the M circuit's digest for P: `digest_framed(magnetar/rv64m/m-circuit, [SHA3-256(artifacts/protocol/m/
     manifest.json), P as u16 LE])` (`Circuit::m_table_for`'s);
   - **known-answer values** (`specs/binary-jolt/kat/identity_kat.json`, pinned by the tests
     `identity_known_answers` and `identity_equals_the_spec_pin` of `crates/magnetar/src/zkvm/circuit/jolt.rs`): for (L, w_pc) = (24, 22), IM = `b003af3f…32d688`; the circuit
     manifest is `053d2ecf655c454fc93a104a3f0e316ee48e96ee6b62a6f868d5719e5abcade0` for P = 0 and
     `f170cff9b1093d4d20d768a388a250d4faace5101f34ca1f2a5d0994f225245b` for the full set P = 0x1FFF; the identity of
     (Jolt, n = 24, L = 24, ℓ = 20, ℓ′ = 0, ℓ_g = 6, r₁ = 17 Round1, A mode 1, Akita, that manifest) with placeholder
     PCS digests 0x44/0x55/0x66 × 32 is `4e3b2f375dd7058baab0a6af95a7c6f712da0fbda9f1d8cdb02bdfc12dc48bcf`, pinned by
     the tests of `crates/binary-jolt/src/zkvm/statement.rs`. The generator's tests check every instance against the
     generator byte for byte, and a generator change changes PD and these values;
7. the PCS identity of every slot of the layout, in slot order (B, J10: protocol, geometry and setup digests).

### J4.2 Program key (Jolt)

`digest_framed(magnetar/jolt/program-key, parts)` with **one framed part per field**, in this order (the Π fields of
J14.1):
1. one part: the program mode, one byte (B, J9.3: 0 = full, the verifier is given the table key generation builds;
   1 = committed);
2. the image:
   - **full mode, one part**: the 32-byte program-image digest `digest_framed(magnetar/jolt/program-image, [bytes,
     text_start, text_end, e_entry, starts])`, one framed part per field: `bytes` the loaded bytes of
     [`RAM_START`, stack_end) (J5.3's runtime image, program_size bytes), text_start, text_end and `e_entry` (u64 LE
     each), and `starts` the 32-byte digest of the **instruction-start map** of Jolt's linear sweep over the
     admission image's merged executable ranges (J9.2 gives its encoding), on which N9's live set depends (without it two ELFs
     with the same runtime bytes but different section flags would build different tables);
   - **committed mode, four parts**: the canonical encoding of the program slot's commitment C_P under the proof's
     backend (its table already fixes the live set), then text_start, text_end and `e_entry` (u64 LE each) (B, J9.3).
     C_P's encoding carries **no backend byte**: the statement binds the parameter-set identity (J4.3 item 1, J4.1),
     which fixes the backend (J14 S9), and the verifier interprets C_P only under that backend, so the key and the
     parameter set together name the commitment and its scheme (Jolt's statement binds the PCS identity and every
     public value). C_T's digest (J4.3 item 7) keeps a backend byte because C_T
     reaches the verifier separately from the key;
3. seven parts, u64 LE each: program_size, then the six `MemoryConfig` fields in J14.1's order (max_input_size,
   max_output_size, max_trusted_advice_size, max_untrusted_advice_size, stack_size, heap_size) **as declared**: the
   raw maxima, before J5.3's rounding up to 8. The layout, s_in, s_out, s_T, s_U and L_lo, L_hi follow from them
   deterministically, and J14 S3 bounds the inputs by s_in = ⌈max_input_size⌉₈ (the rounded bounds are derived, so
   they change neither this encoding nor the KATs below);
4. one part: n_max(Π), one byte;
5. five parts (B, J9.3): w_f, J_G, R_pool and n_P (u64 LE each; n_P = 0 in full mode, which has no program slot),
   then the operation set P (u16 LE: bit o set iff some row of the table has `mop` bit o, the M extension's M15), which
   key generation computes from the table it builds from Π and the verifier takes from the key in both modes (J9.3: in
   full mode `check_derived` compares the given table's cached header, P included, and its row count with the key's,
   and that the table is key generation's from Π is the obligation of the party that runs or trusts key generation; in
   committed mode the verifier has no table, Premise K). The image's real P selects the M circuit of J4.1 item 6 and
   stays bound in the key, while ℓ, from the parameter set, selects whether the M stages run (J2.3).

So a full-mode key has 1 + 1 + 7 + 1 + 5 = 15 parts and a committed-mode key 1 + 4 + 7 + 1 + 5 = 18. The mode byte
comes first, and every part is length-framed, so the encoding is injective over both modes. **Known-answer values**
(`specs/binary-jolt/kat/identity_kat.json`; pinned by the tests of `crates/magnetar/src/zkvm/statement.rs`). They
use a synthetic 12-byte text at `RAM_START` whose sweep (J9.2) the tests check: `addi x0, x0, 0` (0x00000013) at offsets 0
and 6 and `c.nop` (0x0001) at 4 and 10, so one merged range [RAM_START, RAM_START + 12) with J_G = 6 and starts at
slots 0, 2, 3 and 5 (bitmap byte 0x2d). Its instruction-start digest is `823661a5e268c5babca7743129bb7e4913ff7177ee1b0cfa0781aee1a5340946`.
With the loaded bytes `13000000 0100 13000000 0100 aabbccdd` (the text, then four data bytes; program_size 16) and
e_entry = text_start = RAM_START, the program-image digest is
`c939020841bdd342739d7fb2031e55bcf3ea96a9f48624e241c580cbcca5a28d`. Both keys below use MemoryConfig
(100, 4, 0, 8, 4096, 2^20), n_max 26, w_f 8, J_G 6 and R_pool 0:
- the full-mode key (n_P 0, P 0) is `f2cf3ace77223820f8982d57b68e1bec1f90e37ab4afae066ecda3edeb231dd8`;
- the committed-mode key, with C_P encoded as the four bytes `aabbccdd`, the same text, n_P 29 and P 0x1fff (synthetic
  fields: a framing vector only; this text has no M operation and J9.3 would size its slot otherwise; a committed-mode
  key on a real program, with n_P and P derived per J9.3, is a test obligation of J9.6), is
  `ad5570d7cfa28d8b97d28174e5643bdd6eba08e426bfd144c918e00d0983e9b8`.

The layout (J5.3) and L_lo, L_hi are derived from parts 2-3 by both sides. The inline set is not a field: it is the
set of keys at the image's inline sites, and the spec version fixes every template by its digest (J11.1, J11.2).

### J4.3 Statement

**Jolt.** The statement is one 32-byte digest (J13.1 absorbs exactly this),
`digest_framed(magnetar/jolt/statement, parts)` with the parts, in order:
1. the parameter-set identity (32 bytes, J4.1);
2. the program key digest (32 bytes, J4.2);
3. the input bytes (at most s_in = ⌈max_input_size⌉₈, J14 S3);
4. the output bytes with trailing zero bytes removed (Jolt's verifier normalizes them the same way), at most s_out;
5. p, one byte (0 or 1);
6. the trusted-advice presence flag, one byte (0 or 1);
7. if the flag is 1, C_T's digest `digest_framed(magnetar/jolt/trusted-advice, [backend byte, the backend's canonical
   encoding of C_T])` (32 bytes; J7.3, J10.3); if 0, the empty part (framed as length 0);
8. d_U, one byte (0xFF = none, else 3..log2 s_U; J7.2).

The transcript's instance is the session tag `magnetar/jolt/1` followed by this 32-byte digest as its byte string
(J13.1 item 1). **Known-answer values** (`digest_framed` with SHA3-256, jolt-transcript's digest hash; generated by
the independent script `specs/binary-jolt/kat/statement_kat.py`, output `specs/binary-jolt/kat/statement_kat.json`,
pinned by the tests of `crates/magnetar/src/zkvm/statement.rs`): with backend byte 0 and a C_T
encoding of the four bytes `aabbccdd`, C_T's digest is
`554c1236f154195340a29aacdda14b5b29bc8369d85ed93d5c2f4d3b81dffaae`; with identity = 32 bytes `0x11`, program key =
32 bytes `0x22`, inputs `010203`, outputs `070000` (trimmed to `07`), p = 0, flag 1 with that C_T digest and d_U = 3,
the statement digest is `89f3a4f8afd2dee1f013c18576adb746605688583f0f7c7cfe4058441a15b03d`; with the same identity,
key, inputs and outputs, p = 1, flag 0 (empty part) and d_U = 0xFF it is
`10b0095f95198aa55b997d1dfd04f4ee765d64d792b9f2e4d818040c0623cf1d`. A transcript vector through the first challenge is a
test obligation (J16).

### J4.4 Normative data and spec-version constants

**Normative data.** For every count the ledger and the census use (claim lists and their order, z bases,
block widths, Mosaic's list, the sites and runs, the packed F128 row count of J9.1), the normative sources are the
generated **Jolt block manifest** (the instance's `layout.json` and claim manifest, J4.1 item 6),
`docs/security/artifacts/ledger-jolt.json` and `docs/security/artifacts/ledger-jolt-census.json` (the per-case
site and claim-list data, J13.3). `crates/magnetar/tests/fs_census_jolt.rs` records the implemented frontend verifier
on honest frontend proofs (placeholder slot commitments, `prover::testkit::census`) of every census case with n ≥ 17
(J16), among them the full set without an M table (ℓ = 0, a run
without M cycles, J2.3) at n ∈ {17, 20}, and compares its draws, per transcript instance and in order, with the case's
sites: element counts, challenge sets, grind bits, absorb boundaries, the words received before each sumcheck round
(exactly from a site's second round on, at least the round's width on its first) and the instance. Losses, the runs' values, stage and role names and the claim lists are checked on the data only, the claim
lists also against the claim manifest the verifier is built with; J13.3 ("What the live census compares") says exactly
what each check covers. The prose of J9.1 and J13.3 is
commentary on that data and must agree with it; a disagreement is a spec defect to fix in the prose.

**Jolt CPU circuit details** (J9.1 states the same):
1. **`ebreak_fires` stays.** In Jolt no row sets the W bit `ebreak` (P_noTrap, J9.2; EBREAK is a self-jump, J8.5),
   so its defining row `c0.ebreak_fires` = active·ebreak forces the column to 0 on every satisfying trace; it has no
   reader. It is kept, one committed bit in D.rest1 (the RV64IMAC protocol's layout: offset[0..2], static_trap,
   ebreak_fires, ...; D.rest3 is `we`), so that the Jolt circuit is that protocol's rows under substitution and every count (232 + w_hi bits,
   R2's rows, Mosaic's Z_b claims) holds. Removing it, which would let D.rest3 (`we`) move into D.rest1, would be an
   optimization that changes the circuit, not a soundness question.
2. **rom1 is a 64-column block for every w_pc**: its 2·w_pc − 2 used columns (16 to 32 for w_pc <= 17) are followed by
   zero W columns, so J9.1's z bases and the ledger's table groups hold at every w_pc.
3. **[x] for `pc4` and `target`** is the zero extension of x[0:w_pc] to the P_W committed PC bits, whether P_W > w_pc or
   P_W = w_pc (w_pc ∈ {16, 17, 18, 20, 24}). Bit w_pc of `pc4` and `target`, the out-of-window marker, is read by
   the bound rows (`next.pc.sequential_bound`, `next.pc.static_target_bound`), which make a selected marker
   unsatisfiable, and the marker of `pc4` also by LINK = code_base | pc4 (J9.1), which reads all w_pc + 1 bits: a
   JAL or JALR (compressed or not) whose pc + len is the window's end (R_pool = 0, the text filling 2^w_pc bytes)
   links code_base + 2^w_pc, as Jolt does (the generator's `zext(rom["pc4"], 64)`). The PC bits at or
   above w_pc are zero on every cycle (J9.1).

**Spec-version constants** of `magnetar/jolt/shared-row-skip4/v1` (each changes only with the spec version, e.g. when the Jolt pin moves):
- **MAX_SEQ = 3,310**: the longest sequence a template may place after its entry (J9's P4J.5); the longest template at
  the pin is NTT64_I32_POINTWISE_DOT6 with 3,311 rows (J11.1 T0; next: KECCAK256_ABSORB_PERMUTE 3,204, NTT64 forward
  3,205, A's longest J8 template 12);
- the 27 inline templates by their digests (J11.2), the register-cell map (J3.1), `RAM_START` = 2^31 and the 128-byte
  canary, L in [17, 32], w_f in [8, 29] (J14.3).

## Section files

| § | File | Part | Contents |
|---|---|---|---|
| J5 | [jolt/J5-eei.md](jolt/J5-eei.md) | A | the Jolt EEI, memory map, faults, normalizations, entry, termination and panic, boundary |
| J6 | [jolt/J6-ram.md](jolt/J6-ram.md) | A | the window and the remap with parametric L, M0, the region check, the final-RAM I/O check |
| J7 | [jolt/J7-advice.md](jolt/J7-advice.md) | A | untrusted advice in G, trusted advice in its slot |
| J8 | [jolt/J8-traps.md](jolt/J8-traps.md) | A | ECALL, MRET, CSRRW, CSRRS, EBREAK, FENCE, RV64A as Jolt, the 128-cell register file |
| J9 | [jolt/J9-program.md](jolt/J9-program.md) | B | code table, wide PC, sequences and pool, committed program, sparse Shout, image term of M0 |
| J10 | [jolt/J10-slots.md](jolt/J10-slots.md) | B | slots, G layout and budget, backend byte, per-slot Mosaic, certified rows |
| J11 | [jolt/J11-inlines.md](jolt/J11-inlines.md) | C | inline route a+ |
| J12 | [jolt/J12-virtual.md](jolt/J12-virtual.md) | C | virtual rows, 0x5B customs, `spoil_proof`, secp256k1 semantics, precompile hooks |
| J13 | [jolt/J13-fs.md](jolt/J13-fs.md) | B | Fiat-Shamir sites, stage order, ledger, TeX, theorem audit |
| J14 | [jolt/J14-generality.md](jolt/J14-generality.md) | A | every parameter: range, binding, behaviour at the limit |
| J17 | [jolt/J17-gpu.md](jolt/J17-gpu.md) | A | mirrored-stage table and GPU flags |
| J18 | [jolt/J18-delta.md](jolt/J18-delta.md) | A | the differences from Jolt, row by row |

## J15. Open questions

1. **Hash backends' batched openings** (J10.4, J10.5): every backend opens one slot per opening; a batched multi-slot
   opening is `NotAdmitted` until a batched knowledge-soundness theorem and a per-layout site table the ledger checks
   are given. The single-slot rows are imported and checked: WHIR 2^15..2^32 carriers, flock 2^15..2^31 (above 2^31
   `NotAdmitted`), as J10.5 states. The backends' exports equal the imported site files, except a 1-ULP difference in
   flock-ud's export that `docs/security/artifacts/backends/README.md` records; the imports are the normative data.
2. **Akita multigroup**: one grouped Akita opening over all slots would replace one opening per slot (J10.4) once it
   is certified.
3. **The duplex's ideal-permutation bound** (J13.1): its reference is to be quoted in the TeX's model section; the
   random-oracle abstraction (classical XOF-ROM) is the baseline.
4. **Certified rows below the backends' floors** (Akita 2^18 carriers; WHIR and flock 2^15, J10.5): a smaller slot
   is padded to the floor, which is sound; certifying smaller Akita rows is optional (J10.5).
5. **Part C's open questions** (J11.9): a shared pool if a program's inline sites alone cross a power of two;
   `VirtualXORROTL1` in one row; a machine check (SMT) of the strict templates' identity.
6. **Jumps into the middle of a 32-bit instruction** (J18 PIOP-B2): provable here, as the tracer runs them; Jolt's
   prover cannot map such a PC. The slot is the compile of the image's parcel at that PC (Lemma F), so the step is
   the tracer's. **Except inline words** (J5.6 N9): an inline word that is not an instruction start of Jolt's linear
   sweep gets a non-live row, so a jump onto it is unsatisfiable.
7. **Deterministic site exports**: flock-ud's export differs from its imported site file by 1 ULP in two f64
   error_log2 values at 2^31. Its f64 summation order should be made deterministic, or the export check should
   compare at a stated tolerance. The imports are the normative data, and the checker passes on both.

## J16. Test obligations

Each section lists its own:
- J5.9 (EEI: the J2 corpus as completeness oracle; traps, truncation, panic, text, entry forgeries), J6.6 (window
  edges, masks, every forbidden access, forged acc and output words), J7.5 (advice), J8.6 (trap/CSR/RV64A templates
  against J2's formulas), J9.6 (table builder, circuit, adversarial fetches, committed program), J10.6 (layouts,
  per-slot Mosaic, precommitments), J11 and J12 (C), J13 (census against the ledger, as `crates/magnetar/tests/fs_census_jolt.rs`).
- Generality corpus (J14): Jolt's examples at the pin and the generated and trapping guests of the executor's corpus
  (J2.1); every run either proves at J14's parameters or is refused or unsatisfiable for a reason J5.5,
  J5.6 or J14 names.
