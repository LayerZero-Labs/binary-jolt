# J5. The Jolt EEI (kind 1)

The executable semantics is J2's executor (`crates/binary-jolt/src/jolt_eei/`), which matches Jolt's tracer at the pin
at every step on the executor's test corpus (input fixtures and generated guests); every rule below
cites the J2 function that implements it and the Jolt file it reproduces. `jolt:` paths are a16z/jolt at `44a878f0`.

## J5.1 EEI kinds

The parameter set carries one **EEI kind** byte (J4):
- **kind 0**: the RV64IMAC EEI on raw images ([eei.md](../eei.md),
  [the RV64IMAC spec](../rv64imac.md) C1) with that protocol's circuit, table, stages, statement and A mode,
  unchanged, except the parameter-set identity, which is J4's (version, separator, backend byte). In particular
  nothing kind 1 adds to shared machinery reaches kind 0: the universal shift Router's tensor keeps kinds 6 and 7 at
  zero (kind 0's padding; kind 1 defines them, J11.4), so kind 0's verifier evaluates the RV64IMAC protocol's R̃_sh;
  kind 0 has no ADVICE or ANDN mode, no W bit `ld`, `xr`, `odd` or `halt_ok`, and DL-B's xa select has no `xr` term.
- **kind 1, Jolt EEI**: this section. Everything in J5-J8, J11 and J12 applies to kind 1 only.

A proof made under one kind does not verify under the other: the kind is in the identity, among the first absorbed
bytes (J13), and the two kinds build different tables from different inputs (J9). As with the RV64IMAC protocol's A mode, the binding is
not what makes either kind sound; it makes a mismatch fail early.

## J5.2 The machine

**Hart.** One RV64 hart, M-mode only, IALIGN = 16, little-endian, no interrupt sources, executing RV64I, M, C (Zca
without F/D), A (Zaamo, Zalrsc; J8.3), CSRRW and CSRRS on six CSRs, ECALL, EBREAK, MRET, FENCE (J8), and Jolt's
custom instructions: opcode 0x5B (J12) and the inline opcodes 0x0B and 0x2B (J11). An instruction belongs to the EEI
iff Jolt's execution decoder accepts it: `jolt_eei::decode::accepts(w, When::Execute)`, which reproduces
`jolt:tracer/src/instruction/mod.rs` `Instruction::decode` after the compressed expansion of
`uncompress_instruction` (the executor's test corpus checks it against the pin on every 16-bit parcel and on 2^21
structured 32-bit words).

**State.** σ = (pc, x1..x31, v32, v33, v34..v39, RAM, device, tape): pc a 64-bit PC; x1..x31 the guest registers
(x0 = 0); v32, v33 the word and doubleword LR/SC reservations (J8.3); v34..v39 = mtvec, mscratch, mepc, mcause, mtval,
mstatus, where v39 holds only MIE (bit 3) and MPIE (bit 7) (J8.1); RAM the doublewords from `RAM_START` to the heap
end (J5.3); the device, i.e. the I/O block below `RAM_START` (inputs, advice, outputs, the panic flag); the runtime
advice tape and its read position (J12). These are the fields of `jolt_eei::machine::Machine` (`pc`, `x`,
`reservation`, `csr`, `ram`, `device`, `advice_tape`, `tape_at`) and of its state hash (`Machine::state_hash`).

**Entry state** (`jolt_eei::Program::machine`, `Machine::new`; `jolt:tracer/src/emulator/mod.rs` `setup_program`):
pc = the ELF's `e_entry`; every register, reservation and CSR register 0 (so mstatus reads 0x1800, J8.1); RAM holds the
program image (J5.3) and 0 elsewhere; the device holds the statement's inputs and the two advice strings, no output,
the panic flag clear; the tape holds the prover's initial tape, read position 0.

**Step.** One step executes the instruction at pc, as one tick of Jolt's tracer (`jolt:tracer/src/emulator/cpu.rs`
`Cpu::tick`; J2 `Machine::step`): RV64I, M and C as the unprivileged ISA (20240411); A, CSRs, traps as J8; customs
and inlines as J12 and J11. The instruction is the one in the program image as loaded (J5.5 items 1 and 2).

**Halt.** The tracer stops after the first step that leaves pc unchanged and would leave it unchanged again
(`Cpu::tick`, `jolt:tracer/src/emulator/cpu.rs:570`: `stalled = pc == instruction_address && self_jump_repeats`;
J2 `Machine::step`, `Machine::repeats`): for a JALR with rd = rs1 ≠ x0 the repeated step must land on pc again; for
every other instruction a step from pc to pc suffices. EBREAK is such a step (J8.5). The SDK exits through `j .`
(J5.7).

## J5.3 Memory map

From the program's `MemoryConfig` (J14: max_input_size, max_output_size, max_trusted_advice_size,
max_untrusted_advice_size, stack_size, heap_size) and its program_size, Jolt's `MemoryLayout::try_new`
(`jolt:common/src/jolt_device.rs:381-534`; J2 `jolt_eei::layout::Layout::new`, checked against the layout the
reference tracer prints, `layout::tests`) gives, with ⌈x⌉₈ = x rounded up to a multiple of 8 and `RAM_START` = 2^31:

| Symbol | Definition |
|---|---|
| s_T, s_U, s_in, s_out | ⌈max_trusted_advice_size⌉₈, ⌈max_untrusted_advice_size⌉₈, ⌈max_input_size⌉₈, ⌈max_output_size⌉₈; s_T and s_U must each be 0 or a power of two (else Jolt refuses the configuration) |
| 2^w | io-block doublewords: the least power of two >= (s_in + s_T + s_U + s_out + 16)/8 |
| io_start | `RAM_START` - 8·2^w (Jolt requires io_start > 0) |
| advice | if s_T >= s_U: trusted [io_start, io_start + s_T), untrusted [io_start + s_T, io_start + s_T + s_U); otherwise untrusted first |
| inputs | [input_start, input_start + s_in) with input_start = max(trusted end, untrusted end) |
| outputs | [output_start, output_start + s_out) with output_start = input_start + s_in |
| panic, termination | the doublewords at panic = output_start + s_out and termination = panic + 8 |
| io_end | termination + 8 <= `RAM_START`; [io_end, `RAM_START`) is the **gap** |
| stack_end | `RAM_START` + program_size: the end of the program image, not necessarily 8-aligned |
| canary | the 128 bytes [stack_end, stack_end + 128) |
| stack | [stack_end + 128, stack_top), stack_top = stack_end + 128 + ⌈stack_size⌉₈; it grows down from stack_top |
| heap | [stack_top, heap_end), heap_end = stack_top + ⌈heap_size⌉₈, not necessarily 8-aligned |

Every I/O boundary is a multiple of 8, and io_start is a multiple of 8·2^w (it is 2^31 - 8·2^w and 8·2^w divides 2^31).
Jolt's own condition io_start > 0 already gives 8·2^w <= 2^30 (a power of two below 2^31), so io_start >= 2^30 lies
above every emulator peripheral (`jolt:tracer/src/emulator/mmu.rs` `unsupported_peripheral`, highest 0x1000_1FFF);
binary-jolt adds no condition here.

**Two images.** Jolt builds two byte maps from the ELF, both in section-header order (a
later header's bytes win where sections overlap): the **admission image** of `decode_elf`
(`jolt:crates/jolt-program/src/image/elf.rs:45-76`), which overlays every section at or above `RAM_START` (NOBITS as
no bytes) and on which Jolt's decode sweep refuses ELFs, and the **runtime image** of the tracer's `setup_program`
(below), which the run executes. binary-jolt refuses exactly what the admission image's decode sweep refuses
(`image::decode_sweep`), and takes M0, the fetched bytes and the code table from the runtime image. The two differ
wherever a section at or above `RAM_START` outside the runtime whitelist has bytes: over the text (pathological) and
elsewhere, for example an allocated SHT_NOTE section with nonzero bytes, which the admission image holds and the
runtime image reads as 0. binary-jolt follows the tracer: the admission image serves only the decode sweep and the
instruction-start map (J9.2).

**Runtime image** (`jolt_eei::image::Image::parse`; `jolt:tracer/src/emulator/mod.rs` `setup_program`): the bytes of
every ELF section of type PROGBITS,
INIT_ARRAY, FINI_ARRAY or PREINIT_ARRAY at an address >= `RAM_START` with a nonzero file offset and size, placed in
**section-header order**, so that where two overlap the later header's bytes win, as the tracer's `setup_program`
(`jolt:tracer/src/emulator/mod.rs:242-253`) and `decode_elf` (`jolt:crates/jolt-program/src/image/elf.rs:45-76`) do;
NOBITS sections (`.bss`) and every other byte read 0. program_size = (the largest end of any section at or above
`RAM_START`, NOBITS included) - `RAM_START`. The **text** [text_start, text_end) is the hull of the loaded sections
with SHF_EXECINSTR. Jolt refuses the ELF, and so does binary-jolt's preprocessing (J14), if a nonzero parcel of its
executable sections does not decode (`image::decode_sweep`, `When::Load`). binary-jolt also refuses an ELF that defines a
nonzero `tohost` symbol (`image::tohost`, as J2 does): Jolt's tracer does not refuse it but runs it in riscv-tests
mode, with a warning and its memory sized to the test capacity instead of the layout
(`jolt:tracer/src/emulator/mod.rs:219-234`); this is a binary-jolt admission restriction (J18).

## J5.4 Memory accesses and the device

Every guest access is to the aligned doubleword d containing its address a (`jolt_eei::machine`, module text):
LH/LHU/SH need 2-byte, LW/LWU/SW 4-byte, LD/SD 8-byte alignment, and a narrow store reads, merges and writes back its
whole doubleword. The tracer serves or refuses an access as follows (`jolt:tracer/src/emulator/mmu.rs`
`address_fault`, `device_readable`, `unsupported_peripheral`; `jolt:tracer/src/emulator/memory.rs` `out_of_bounds`;
`jolt:common/src/jolt_device.rs` `JoltDevice::load`, `JoltDevice::store`; J2 `Machine::peek`, `device_doubleword`,
`store`):

| Region of d | Load | Store |
|---|---|---|
| below io_start | 0 (a fault in a peripheral range) | fault (`UnmappedDevice`) |
| advice, inputs | the device bytes, 0 past the string | fault (`UnmappedDevice`) |
| outputs | the bytes stored so far, 0 elsewhere | stored (`outputs` grows) |
| panic word | the panic flag in every byte | sets the panic flag, whatever the value or width |
| termination word | 0 | ignored |
| gap [io_end, `RAM_START`) | fault (`IoOverflow`) | fault |
| [`RAM_START`, ⌈heap_end⌉₈) | RAM | RAM, except a doubleword d with stack_end <= d < stack_end + 128 (`StackCanary`) |
| at or above ⌈heap_end⌉₈ | fault (`OutOfBounds`) | fault (`HeapOverflow`) |

A misaligned access faults (`Fault::Misaligned`). The fetch reads the four bytes at pc from memory
(`Machine::fetch_word`; Jolt's `Mmu::fetch_word`).

## J5.5 Unsatisfiable by design

The Jolt EEI has **no step** from a state where the tracer panics, and binary-jolt makes every such step unsatisfiable
(J5.8). The list is `jolt_eei::machine::Fault`, which J2 states to be exhaustive ("every condition under which the
tracer panics is a Fault, and there is no other fault"):

| Fault (J2) | Mechanism in binary-jolt |
|---|---|
| `Decode`: a word Jolt does not decode, an unsupported CSR, a reserved compressed parcel | at a sweep start of the text (J9.2) no such word of the admission image exists in an admitted ELF (where a non-whitelisted section overlaps the text, J5.3, the runtime word there can differ, and its row is then non-live): Jolt's `decode_elf` refuses the ELF at any swept parcel its decoder rejects, and so does binary-jolt (J5.3), among them field-inline opcodes (outside 0x0B/0x2B, feature-gated off at the pin), FENCE.I and invalid 0x5B words. Elsewhere (a PC that is not a sweep start, outside the text) the row at that PC is non-live (J3.2 item 1, J9): fetching it fails `fetch.live_slot`. An unsupported CSR, and an unregistered 0x0B/0x2B key, decode at admission and are refused by Jolt's expansion even in code that never runs; binary-jolt admits the program, gives the slot a non-live row and refuses only executing it (J18) |
| `Fetch`: a fetch byte outside readable memory | the PC leaves the code window or reaches a non-live row (J9) |
| `Misaligned` | the circuit's misalignment trap; no trap is satisfiable (J5.7) |
| `Memory`: every access the J5.4 table marks as a fault | the window bound (J6.1) or the region check (J6.3) |
| `AssertEq`: `VirtualAssertEQ` with imm 0 on unequal registers | the assert row (J12) |
| `AdviceTape`: an advice read past the tape's end | nothing: the initial tape is the prover's and as long as the reads need (J2.2 item 1) |
| `ReservationOutsideRam`: LR or SC below `RAM_START` | the assert row of the LR/SC templates (J8.3) |
| `Inline`: an inline aborts | J11: every abort class unsatisfiable, except D5 (J2.2, J11.6): P256_FAKE_GLV_ADV with an off-curve point, where the host builder aborts on readable inputs and the rows are satisfiable (part of J2.2's one deviation, unreachable through the SDK) |
| `Steps`: the step budget | the trace length: a run of more than T - 1 cycles to its halt has no trace of T cycles |

Also unsatisfiable, **by design** (the proof uses a fixed image; the tracer runs these):
1. **Execution outside the text.** A PC whose instruction bytes are not all inside [text_start, text_end) has a
   non-live row (J3.2 item 1), whatever memory holds there; the tracer fetches from memory and runs code placed in
   the heap or the input.
2. **Self-modifying code.** A store to a doubleword that overlaps the text is store-forbidden (J6.3); the tracer would
   execute the stored instruction, the fixed table cannot.
3. **`spoil_proof`**: `VirtualAssertEQ` with imm ≠ 0 on unequal registers, on which the tracer only warns and which
   J12 makes a hard constraint.

## J5.6 Normalizations of the tracer

Each row is a place where the tracer's device is not a memory, or where the boundary cannot see the halt. binary-jolt
never proves a successor state the tracer does not take: it makes such a step unsatisfiable (a completeness
restriction) or proves the tracer's own outcome.

| # | Tracer | binary-jolt | Jolt's prover at the pin | Reason |
|---|---|---|---|---|
| N1 | a load of the panic word returns the flag in every byte; of the termination word, 0 | unsatisfiable (load-forbidden, J6.3) | a RAM read, which differs once the word is written | not a memory; no SDK guest loads either word |
| N2 | a store anywhere in the panic doubleword sets the flag | with p = 0 unsatisfiable (store-forbidden); with p = 1 proved, and the final panic word must be 1 | reads p from the final panic word | a p = 0 proof must not hide a flag the tracer set; a p = 1 guest that leaves another value there is unprovable, as in Jolt |
| N3 | a store to the termination word is ignored | stored as RAM (unobservable: the word is load-forbidden); its final value must be 1 - p | records each store as a write from 0 (the device reads 0) to the stored value (`mmu.rs` `trace_store`), so a repeated store of 1 is a 0 → 1 write over a word its RAM checking holds at 1; binary-jolt's word simply stays 1 | the statement word Jolt's verifier checks |
| N4 | a load below io_start (outside the peripherals) returns 0 | outside the window: unsatisfiable | unprovable (`MemoryLayout::remap_word_address`, `AddressBelowLowest`) | the window starts at io_start |
| N5 | a run that halts on a multi-row instruction (an ECALL whose mtvec is its own PC, an MRET whose mepc is) or on a JALR with rd = rs1 ≠ x0 | unsatisfiable (the halt row must be `halt_ok`, J5.7) | proves a prefix | the boundary reads one single-row instruction |
| N6 | every access below the heap end | an access outside the declared window 2^L is unsatisfiable; the honest prover declares an L that covers every access (J6.1, J14) | the same with its prover-chosen `ram_K` (`jolt:crates/jolt-verifier/src/verifier.rs` `validate_inputs_from_parts`) | per-proof window, as Jolt |
| N7 | a store into a doubleword holding both text and non-text bytes (text_start or text_end not 8-aligned) changes only the non-text bytes | unsatisfiable (the region check works on doublewords: [k_t0, k_t1) covers every doubleword that overlaps the text) | proves it | doubleword granularity | none |
| N8 | an inline whose template reads rs3 (secp256k1, BLAKE3_KEYED64) at a site with rs3 = x0: Jolt's materializer renames rs3 to the temporary v40, and the tracer uses v40's leftover value as the pointer | unsatisfiable (the site's row is non-live, J11) | uses v40's leftover value | v40 holds whatever Jolt's own expansion of an earlier instruction left there, which is not architectural state and which binary-jolt's rows (different from Jolt's) do not reproduce | none: in the corpus every site with rs3 = x0 is a SHA-256, BLAKE2b or Keccak call, which does not read rs3 (secp256k1 sites all have rs3 ≠ x0) |
| N9 | a jump to an even PC inside a 32-bit instruction where the halfwords there form a registered inline word (0x0B or 0x2B): the tracer executes that inline | unsatisfiable: an inline word that is not an instruction start of Jolt's linear sweep (`decode_elf`, J5.3's admission image) gets a non-live row (J9.2, J11) | unprovable (its bytecode holds only the sweep's instructions; PIOP-B2) | a phantom inline would add its whole template (up to 3.3 k rows) per interior site, and such words occur by chance inside other instructions' encodings in any large text, so admitting them would add a whole template to the code table per occurrence | none: reached only by a jump into the middle of an instruction |

Every other difference from Jolt at the pin is a J18 row. The one deviation is not a normalization:
the grumpkin and P-256 advice-only inlines store prover-chosen words that the guest SDK checks (J2.2, "The one
deviation"; J11.6).

## J5.7 Termination, panic and the boundary

**The guest's exit** (`jolt:jolt-sdk/macros/src/lib.rs:925-960`, `jolt:jolt-platform/src/exit.rs`): on success the
guest's `main` stores the byte 1 at the termination address and loops on `j .`; on a panic, `jolt_panic` stores the
byte 1 at the panic address and the runtime loops. The tracer halts at the loop (J5.2). The statement's outcome is
(outputs, p), the device's output bytes and panic flag; Jolt's verifier checks on final RAM the input and output words,
the panic word = p and, if p = 0, the termination word = 1; its io mask covers [input_start, `RAM_START`), so with
p = 1 the termination word must be 0 (`jolt:crates/jolt-program/src/preprocess/public_io.rs` `PublicIoMemory::new`).

**Boundary (kind 1)**, replacing kind 0's (README 5.2 "Boundary"):
1. D.pc(0) = the fetch coordinate of `e_entry` (J9 states it for the wide PC), D.cause(0) = 0, D.halt(0) = 0 (as in
   kind 0). **Admission:** key generation and the verifier refuse a program
   whose `e_entry` is odd, outside [text_start, text_end), not an instruction start of Jolt's linear sweep, or not on
   a live guest row (J14 Π1, J9.2's P_entry). Otherwise an odd entry would start the trace on a pool row and an entry
   beyond the window would alias another slot. The sweep-start condition is Jolt's prover's own (its committed
   program needs `entry_bytecode_index`, a sweep instruction) and a completeness restriction against the tracer,
   which can start at any fetchable halfword (J18);
2. **D.halt(T - 1) = 0** (kind 0: D.halt(T - 1) = 1 and D.cause(T - 1) = 3);
3. **rom.halt_ok(T - 1) = 1**: a claim with known value 1 on the W bit `halt_ok` at cycle T - 1, which goes to Shout.
   `halt_ok` (J3.2 item 7) is 1 exactly on guest rows of single-row instructions that are not a JALR with
   rd = rs1 ≠ x0;
4. register M0 = 0 on all 128 cells (J8.4); RAM M0 as J6.2.

**Consequences** (J5.8 uses them):
- *No cycle traps.* Halted states hold (on a halted cycle static_trap = mem_fault = 0 and next.halt = halt), so
  halt(T - 1) = 0 gives halt(t) = 0 for every t, and next.halt = halt ⊕ trap gives trap(t) = 0 for t < T - 1. Since
  succ(T - 1) = T - 1 (README 5.2), next.halt(T - 1) = halt(T - 1) and trap(T - 1) = 0 as well. So no static trap and
  no misaligned access occurs on any cycle.
- *The last cycle is a stall.* Since succ(T - 1) = T - 1, Next binds next.pc(T - 1) = D.pc(T - 1): the row at T - 1
  is a running, non-trapping step from pc to pc. By `halt_ok` it is one whole instruction other than a JALR with
  rd = rs1 ≠ x0, so the tracer, at that step, sees a step to pc that repeats: it halts there or at an earlier step.
- *The trace ends in the tracer's halt state.* Let s* be the first instruction boundary at which the tracer halts,
  on instruction X at pc*. Each repetition of X from pc* lands on pc* again (for JAL, a branch and EBREAK because the
  target does not depend on any register the step writes, for JALR by `self_jump_repeats`, for ECALL and MRET because
  they change neither mtvec nor mepc), so every cycle after s* executes X again at pc*. The boundary makes the row at T - 1
  `halt_ok`, so X is a single-row instruction other than a JALR with rd = rs1 ≠ x0; for these a repetition from the
  post-state writes only values already there (JAL and JALR write the same link; a branch and EBREAK write nothing).
  Hence the state after cycle T - 1, and in particular the final RAM, is the tracer's state at its halt.
- *Panic flag = p.* With p = 0 no store touches the panic doubleword (region check, N2), so the flag stays clear. With
  p = 1 the final panic word is 1 (J6.4) and starts at 0, so some store touched it and the flag is set.

**Honest trace.** Execute the semantics from the entry state to s*, then repeat X until the trace has T cycles, as
Jolt pads with the stall (`fill_trace_domain`, `jolt:crates/jolt-prover/tests/support/mod.rs`). This needs the
cycle that executes s* to be < T, cycles counted in rows (J8, J11 and J12 give each instruction's rows).

## J5.8 Refinement argument (the Jolt EEI section of [eei.md](../eei.md))

*(The proofs are written with J6-J8.)*
- **Lemma W (window).** s' = addr - io_start (mod 2^64) maps the window [io_start, io_start + 2^(L+3)) bijectively
  onto [0, 2^(L+3)); on every memory cycle ramaddr is the index of the accessed doubleword in the window, and an access
  outside the window is unsatisfiable (J6.1).
- **Lemma R (regions).** A satisfying trace performs no access the J5.4 table marks as a fault, loads neither the panic
  nor the termination word, stores into no doubleword that overlaps the text and, with p = 0, into no panic doubleword
  (J6.3).
- **Lemma M0.** RAM Twist's M0 is the multilinear extension of the entry state's memory as the tracer's loads see it:
  image, inputs, advice, zero elsewhere, the panic and termination words included (J6.2, J7).
- **Lemma D (the device as a memory).** Under Lemma R every load returns what the tracer returns: the advice and input
  regions are never stored to, the output region is a memory in the tracer too (`JoltDevice::store`, `load`), and the
  panic and termination words are never loaded.
- **Lemma F (fixed image).** Every instruction-boundary cycle executes the row compiled from the image's instruction
  at its PC (J9; pool rows, at odd PCs, are reached only through a template's entry, J9.2), and the memory bytes of
  the text equal the image's at every step (Lemma R), so the tracer, which fetches from memory, executes the same
  instruction.
- **Register file.** P5J (J3.1, per row class): a row compiled from a plain instruction addresses x0..x31 only; a
  template's rows, its entry at the guest slot included (ECALL's `IMM v36, pc_A`), address only x0, the instruction's
  operands and the cells its template names (A's: 32..39 as J8 lists them; C's inlines: 40..127; C's AdviceL*: its
  rd); the CSRs and reservations change only through J8's sequences; temporaries carry nothing across instruction
  boundaries.
- **Sequences.** One template lemma per instruction class (J8.2, J8.3, J11, J12) under B's placement premises (J9).
- **Boundary** (J5.7): no trap; the final state is the tracer's halt state; the panic flag is p.
- **Statement** (J6.4): the final-RAM check proves exactly Jolt's verifier's I/O words.

## J5.9 Tests

- **Completeness oracle.** Every J2 corpus run (the input fixtures, the trapping guests, the generated guests that halt)
  proves at J14's parameters, and its statement is J2's run: the outputs (J2's `Device::outputs`, trailing zero bytes
  removed) and p (`Device::panic`) are the run's, and the proof's final words on W_o are J6.4's E (the outputs
  zero-padded to s_out, the panic word p, the termination word 1 - p). J2's `Machine::io_digest` is not this
  comparison: it hashes the I/O region as a load sees it, where the panic word reads the flag in every byte and the
  termination word reads 0 (N1).
- **Dead-code CSR**: an ELF with a CSRRW on an unsupported CSR (no virtual register) in code that never
  runs proves, and the same ELF with a run that executes it has no satisfying trace (the slot is non-live).
- **Section order (J2):** `Image::parse` and `Machine::new` apply the loaded sections in header order (J5.3); a test ELF
  with two overlapping loaded sections in non-address header order gives the tracer's initial memory and table.
- **Adversarial** (each rejected): a trap on any cycle (a misaligned load at T - 3; a live illegal row); a last cycle
  that is not a stall, or a stall on a JALR with rd = rs1; a trace that ends before the halt with the termination word
  already 1; a p = 0 proof of a run that stores into the panic word; a load of the panic or termination word; a store
  into a text doubleword; a fetch outside the text (heap code); a forged entry PC.
