# J5. The Jolt EEI

The executable semantics is Jolt's tracer at the pin (`crates/magnetar/src/zkvm/jolt_eei/reference.rs` steps it per guest
instruction); every rule below cites the Jolt file that implements it. `jolt:` paths are a16z/jolt at `708e6a05`.

## J5.1 Execution environment identifier

The parameter set binds the Jolt EEI byte, 1 (J4.1).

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
advice tape and its read position (J12). These are the tracer's `Cpu` state (`pc`, `x[1..40]`, the MMU's memory and
`JoltDevice`, `advice_tape`).

**Entry state** (`jolt_eei::Program::reference`; `jolt:tracer/src/emulator/mod.rs` `setup_program`):
pc = the ELF's `e_entry`; every register, reservation and CSR register 0 (so mstatus reads 0x1800, J8.1); RAM holds the
program image (J5.3) and 0 elsewhere; the device holds the statement's inputs and the two advice strings, no output,
the panic flag clear; the tape holds the prover's initial tape, read position 0.

**Step.** One step executes the instruction at pc, as one tick of Jolt's tracer (`jolt:tracer/src/emulator/cpu.rs`
`Cpu::tick`): RV64I, M and C as the unprivileged ISA (20240411); A, CSRs, traps as J8; customs
and inlines as J12 and J11. The instruction is the one in the program image as loaded (J5.5 items 1 and 2).

**Halt.** The tracer records the exit kind when it executes jolt.success, EBREAK or C.EBREAK. A repeated self-jump without a halt instruction ends the run with an error.

## J5.3 Memory map

From the program's `MemoryConfig` (J14: max_input_size, max_output_size, max_trusted_advice_size,
max_untrusted_advice_size, stack_size, heap_size) and its program_size, Jolt's `MemoryLayout::try_new`
(`jolt:common/src/jolt_device.rs:381-534`; J2 `jolt_eei::layout::Layout::new`, checked against the layout the
reference tracer prints, `layout::tests`) gives, with ⌈x⌉₈ = x rounded up to a multiple of 8 and `RAM_START` = 2^31:

| Symbol | Definition |
|---|---|
| s_T, s_U, s_in, s_out | ⌈max_trusted_advice_size⌉₈, ⌈max_untrusted_advice_size⌉₈, ⌈max_input_size⌉₈, ⌈max_output_size⌉₈; s_T and s_U must each be 0 or a power of two (else Jolt refuses the configuration) |
| 2^w | io-block doublewords: the least power of two >= (s_in + s_T + s_U + s_out + 8)/8 |
| io_start | `RAM_START` - 8·2^w (Jolt requires io_start > 0) |
| advice | if s_T >= s_U: trusted [io_start, io_start + s_T), untrusted [io_start + s_T, io_start + s_T + s_U); otherwise untrusted first |
| inputs | [input_start, input_start + s_in) with input_start = max(trusted end, untrusted end) |
| outputs | [output_start, output_start + s_out) with output_start = input_start + s_in |
| io_end | output_start + s_out <= `RAM_START`; [io_end, `RAM_START`) is the **gap** |
| stack_end | `RAM_START` + program_size: the end of the program image, not necessarily 8-aligned |
| canary | the 128 bytes [stack_end, stack_end + 128) |
| stack | [stack_end + 128, stack_top), stack_top = stack_end + 128 + ⌈stack_size⌉₈; it grows down from stack_top |
| heap | [stack_top, heap_end), heap_end = stack_top + ⌈heap_size⌉₈, not necessarily 8-aligned |

Every I/O boundary is a multiple of 8, and io_start is a multiple of 8·2^w (it is 2^31 - 8·2^w and 8·2^w divides 2^31).
Jolt's own condition io_start > 0 already gives 8·2^w <= 2^30 (a power of two below 2^31), so io_start >= 2^30 lies
above every emulator peripheral (`jolt:tracer/src/emulator/mmu.rs` `unsupported_peripheral`, highest 0x1000_1FFF);
Magnetar adds no condition here.

**Two images.** Jolt builds two byte maps from the ELF, both in section-header order (a
later header's bytes win where sections overlap): the **admission image** of `decode_elf`
(`jolt:crates/jolt-program/src/image/elf.rs:45-76`), which overlays every section at or above `RAM_START` (NOBITS as
no bytes) and on which Jolt's decode sweep refuses ELFs, and the **runtime image** of the tracer's `setup_program`
(below), which the run executes. Magnetar refuses exactly what the admission image's decode sweep refuses
(`image::decode_sweep`), and takes M0, the fetched bytes and the code table from the runtime image. The two differ
wherever a section at or above `RAM_START` outside the runtime whitelist has bytes: over the text (pathological) and
elsewhere, for example an allocated SHT_NOTE section with nonzero bytes, which the admission image holds and the
runtime image reads as 0. Magnetar follows the tracer: the admission image serves only the decode sweep and the
instruction-start map (J9.2).

**Runtime image** (`jolt_eei::image::Image::parse`; `jolt:tracer/src/emulator/mod.rs` `setup_program`): the bytes of
every ELF section of type PROGBITS,
INIT_ARRAY, FINI_ARRAY or PREINIT_ARRAY at an address >= `RAM_START` with a nonzero file offset and size, placed in
**section-header order**, so that where two overlap the later header's bytes win, as the tracer's `setup_program`
(`jolt:tracer/src/emulator/mod.rs:242-253`) and `decode_elf` (`jolt:crates/jolt-program/src/image/elf.rs:45-76`) do;
NOBITS sections (`.bss`) and every other byte read 0. program_size = (the largest end of any section at or above
`RAM_START`, NOBITS included) - `RAM_START`. The **text** [text_start, text_end) is the hull of the loaded sections
with SHF_EXECINSTR. Jolt refuses the ELF, and so does Magnetar's preprocessing (J14), if a nonzero parcel of its
executable sections does not decode (`image::decode_sweep`, `When::Load`). Magnetar also refuses an ELF that defines a
nonzero `tohost` symbol (`image::tohost`): Jolt's tracer does not refuse it but runs it in riscv-tests
mode, with a warning and its memory sized to the test capacity instead of the layout
(`jolt:tracer/src/emulator/mod.rs:219-234`); this is a Magnetar admission restriction (J18).

## J5.4 Memory accesses and the device

Naturally aligned accesses use doublewords in the upstream RAM domain. A store to a protected word must preserve its value. The I/O gap and the padding after the heap accept reads and writes. They start at zero. LR and SC require an address at or above RAM_START. See [RAM Twist](J6-ram.md) for the proof obligations.

## J5.5 Unsatisfiable by design

The Jolt EEI has **no step** from a state where the tracer panics, and Magnetar makes every such step unsatisfiable
(J5.8). The tracer panics exactly in these cases:

| Tracer fault | Mechanism in Magnetar |
|---|---|
| `Decode`: a word Jolt does not decode, an unsupported CSR, a reserved compressed parcel | at a sweep start of the text (J9.2) no such word of the admission image exists in an admitted ELF (where a non-whitelisted section overlaps the text, J5.3, the runtime word there can differ, and its row is then non-live): Jolt's `decode_elf` refuses the ELF at any swept parcel its decoder rejects, and so does Magnetar (J5.3), among them field-inline opcodes (outside 0x0B/0x2B, feature-gated off at the pin), FENCE.I and invalid 0x5B words. Elsewhere (a PC that is not a sweep start, outside the text) the row at that PC is non-live (J3.2 item 1, J9): fetching it fails `fetch.live_slot`. An unsupported CSR, and an unregistered 0x0B/0x2B key, decode at admission and are refused by Jolt's expansion even in code that never runs; Magnetar admits the program, gives the slot a non-live row and refuses only executing it (J18) |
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
2. **`spoil_proof`**: `VirtualAssertEQ` with imm ≠ 0 on unequal registers, on which the tracer only warns and which
   J12 makes a hard constraint.

## J5.6 Normalizations of the tracer

Each row is a place where the tracer's device is not a memory, or where the boundary cannot see the halt. Magnetar
never proves a successor state the tracer does not take: it makes such a step unsatisfiable (a completeness
restriction) or proves the tracer's own outcome.

| # | Tracer | Magnetar | Jolt's prover at the pin | Reason |
|---|---|---|---|---|
| N8 | an inline whose template reads rs3 (secp256k1, BLAKE3_KEYED64) at a site with rs3 = x0: Jolt's materializer renames rs3 to the temporary v40, and the tracer uses v40's leftover value as the pointer | unsatisfiable (the site's row is non-live, J11) | uses v40's leftover value | v40 holds whatever Jolt's own expansion of an earlier instruction left there, which is not architectural state and which binary-jolt's rows (different from Jolt's) do not reproduce | none: in the corpus every site with rs3 = x0 is a SHA-256, BLAKE2b or Keccak call, which does not read rs3 (secp256k1 sites all have rs3 ≠ x0) |
| N9 | a jump to an even PC inside a 32-bit instruction where the halfwords there form a registered inline word (0x0B or 0x2B): the tracer executes that inline | unsatisfiable: an inline word that is not an instruction start of Jolt's linear sweep (`decode_elf`, J5.3's admission image) gets a non-live row (J9.2, J11) | unprovable (its bytecode holds only the sweep's instructions; PIOP-B2) | a phantom inline would add its whole template (up to 3.3 k rows) per interior site, and such words occur by chance inside other instructions' encodings in any large text, so admitting them would add a whole template to the code table per occurrence | none: reached only by a jump into the middle of an instruction |

Every other difference from Jolt at the pin is a J18 row. The one deviation is not a normalization:
the grumpkin and P-256 advice-only inlines store prover-chosen words that the guest SDK checks (J2.2, "The one
deviation"; J11.6).

## J5.7 Termination, panic and the boundary

The SDK emits the exact word 0x0000305b for success. EBREAK and its compressed encoding signal panic. Each halt lowers to an inert self-loop at its instruction address. Padding repeats that row. For a successful statement the final ROM opening selects halt_ok. For a panic statement it selects ebreak. Both claims have value one. The table builder marks only decoded instruction starts. This binds the public exit kind without a RAM status word.

## J5.8 Refinement argument (the Jolt EEI section of [eei.md](../eei.md))

*(The proofs are written with J6-J8.)*
- **Lemma W (window).** s' = addr - io_start (mod 2^64) maps the window [io_start, io_start + 2^(L+3)) bijectively
  onto [0, 2^(L+3)); on every memory cycle ramaddr is the index of the accessed doubleword in the window, and an access
  outside the window is unsatisfiable (J6.1).
- **Lemma R.** The RAM domain check bounds every access. The protection check keeps every protected doubleword equal to its initial value.
- **Initial and final RAM.** M0 supplies program, input and advice. RAM Twist binds each final output word to the public statement. Other writable words can change freely.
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

The corpus driver compares the upstream tracer's exit kind and output with the verified proof. Differential tests cover canonical success, compressed and uncompressed panic, bare self-jumps, I/O gap writes, unchanged protected stores and the RAM bound.
