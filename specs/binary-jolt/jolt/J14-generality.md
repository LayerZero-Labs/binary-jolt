# J14. Generality: every parameter, its range, its binding and the behaviour at the limit

Part A; rows marked B and C belong to parts B (J9, J10) and C (J11).

The goal is a large class of ELFs, like current Jolt: every limit is a per-program parameter
fixed at preprocessing or a per-proof value bound in the statement, the way Jolt's `MemoryConfig` and preprocessing
work (`jolt:common/src/jolt_device.rs` `MemoryConfig`; `jolt:crates/jolt-verifier/src/verifier.rs`
`validate_inputs_from_parts`). Nothing below is sized to particular programs.

**Three kinds of limit behaviour.**
- **Refusal** (typed error, before the transcript): the prover returns an error and the verifier rejects, both from
  their own copies of the program key and the statement; neither panics. Used for every parameter outside its range.
- **Unsatisfiable**: a run that leaves a limit at run time (a fault of J5.5, an access outside the window) has no
  satisfying trace; the honest prover detects it while executing and returns a typed error.
- **Prover error**: a run longer than the largest admitted trace.

## J14.1 Per program: the program key Π

Π is fixed at preprocessing, as Jolt's verifier preprocessing is, and enters the transcript as the program key digest
(J4). The verifier receives Π from its caller (the verifying key), never from the proof.

| # | Parameter | Source | Range | Bound by | Outside the range |
|---|---|---|---|---|---|
| Π1 | ELF image: loaded sections, `e_entry`, text [text_start, text_end) | `program.elf` (J5.3) | Jolt accepts it: every nonzero text parcel decodes at load; at least one executable section at or above `RAM_START`; binary-jolt adds: no nonzero `tohost` symbol (Jolt would run riscv-tests mode, J5.3), and `e_entry` even, in [text_start, text_end), an instruction start of Jolt's linear sweep and on a live guest row (J5.7, J9.2 P_entry) | program key: the image digest (full mode) or the program-slot commitment (committed mode), J9 | refusal (Jolt's `decode_elf` refuses the first; the `tohost` refusal is binary-jolt's, J18) |
| Π2 | code window: 2^w_pc bytes from `RAM_START`, w_pc = w_f + 1 (J9.1; J14.5) | derived by the table builder | 8 <= w_f <= 29 (window <= 1 GiB) | program key | refusal |
| Π3 | program_size | derived: the largest section end at or above `RAM_START`, NOBITS included, minus `RAM_START` | with Π4: span <= 2^32 doublewords (below) | program key (layout) | refusal |
| Π4 | `MemoryConfig`: max_input_size, max_output_size, max_trusted_advice_size, max_untrusted_advice_size, stack_size, heap_size | Jolt's one `MemoryConfig` record, whatever produced it (below): `program.json` `mem_conf` for guests built outside the Jolt SDK (`heap_size`, or its older name `memory_size`; J2 `MemConfig::from_program_json`), the `#[jolt::provable]` attributes for Jolt-SDK guests | Jolt's: after rounding up to 8, both advice sizes 0 or a power of two, io_start > 0 (which implies an io block 8·2^w <= 2^30 bytes, J5.3), no overflow (`MemoryLayout::try_new`); **binary-jolt adds**: span = k_h = ⌈(heap_end - io_start)/8⌉ <= 2^32 doublewords (the raw advice maxima need not be multiples of 8: J14.4) | program key (the six fields; the layout of J5.3 is derived from them and Π3) | refusal |
| Π5 | n_max(Π): the largest admitted log2 trace length, in **binary-jolt cycles** | a resource parameter of the program key, chosen at key generation | N_MIN <= n_max(Π) <= N_MAX, N_MAX = the largest n with certified PCS rows for the layout and backend (**B**, J10) | program key | refusal of a proof with n > n_max(Π) |
| Π6 | inline set I(Π): the keys (opcode, funct3, funct7) at the image's inline sites | **C** (J11.1) | S_J, all 27 of the pin's 0x0B kinds (the grumpkin and P-256 advice-only kinds with the SDK-checked semantics of J11.6, the deviation of J2.2); **not covered**: the 0x2B (external) inlines and Jolt's feature-gated field inlines | the image (program key) and the spec version (each template's digest, J11.2) | a 0x0B/0x2B site of any other key has a non-live row: executing it is unsatisfiable (Jolt's dispatcher panics on an unregistered key; on a registered external inline Jolt proves what binary-jolt cannot: J18 "not yet supported"). A field inline (an opcode outside 0x0B/0x2B, decoded only under Jolt's field-inline feature) at a sweep start fails the admission sweep, so the ELF is refused (J5.3, J14 Π1), as Jolt refuses it at the pin's profile; a word with that opcode at a PC that is not a sweep start (inside another instruction) leaves the ELF admitted and has a non-live row, as N9's phantom inline words |
| Π7 | program mode: full (the verifier is given the table key generation builds) or committed | **B** (J9) | B | program key and parameter set | B |

**Where `MemoryConfig` comes from.** Both sources produce the same record, field for field. A
Jolt-SDK guest declares it in `#[jolt::provable(...)]` (`jolt:common/src/attributes.rs:70-145`): `heap_size`,
`stack_size`, `max_input_size`, `max_output_size`, `max_trusted_advice_size`, `max_untrusted_advice_size`, with
defaults 32 MiB, 4096, 4096, 4096, 4096 and 4096 bytes (`jolt:common/src/constants.rs:23-30`). A guest built outside
the Jolt SDK can ship a `program.json` with the same names under `mem_conf`, where `memory_size` is an older name of
`heap_size` (J2's `MemConfig::from_program_json` accepts both). program_size comes from the ELF in both cases (Π3). The
attribute `max_trace_length` (default 2^24) is not a `MemoryConfig` field: it is Jolt's trace cap, not binary-jolt's
n_max (Π5).

**Derived per-program bounds on L.** L_lo(Π) = max(17, ⌈log2 k_c0⌉) (the window covers the io block and the program
image; Jolt's `compute_min_ram_k` likewise covers the image); L_hi(Π) = max(L_lo(Π), ⌈log2 k_h⌉) <= 32 (the window
can cover everything up to the heap end). k_c0, k_h: J6.1.

## J14.2 Per proof

| # | Value | Who chooses | Range | Bound by | Outside / at the limit |
|---|---|---|---|---|---|
| S1 | n (T = 2^n cycles) | prover | N_MIN <= n <= n_max(Π) (**B**, J13: N_MIN from the ledger's range) | parameter set | refusal; a run needing more than T - 1 cycles to its halt, or more than T/2 M cycles (the honest prover's n holds every M cycle in one table of 2^ℓ0 <= T/2 rows, ℓ0 >= L_MIN, the M extension's M4; with a pair table its 2^ℓ′ slots then hold the paired M cycles and the single table's 2^ℓ rows the others; a run without M cycles takes ℓ = 0): prover error at n_max, otherwise the prover takes a larger n |
| S2 | L (window 2^L doublewords) | prover | L_lo(Π) <= L <= L_hi(Π) | parameter set | refusal; an access outside the window: unsatisfiable (N6), so the honest prover takes the least L covering its accesses |
| S3 | inputs | statement | length <= s_in = ⌈max_input_size⌉₈, the 8-rounded size, as Jolt's SDK path and verifier (`jolt:jolt-sdk/src/host_utils.rs:285-294`, `jolt:crates/jolt-verifier/src/verifier.rs:494`; J14.4) | statement | refusal |
| S4 | outputs | statement | length <= s_out = ⌈max_output_size⌉₈ (the device accepts every byte of the 8-aligned region, `JoltDevice::store`, and Jolt's verifier bounds outputs by the region); zero-padded to s_out (trailing zero bytes carry no information, as Jolt's verifier normalizes them away) | statement | refusal |
| S5 | panic bit p | statement | {0, 1} | statement; the region masks (J6.3) and the final-RAM check (J6.4) | — |
| S6 | trusted-advice commitment C_T | the advice provider, ahead of time | optional if s_T > 0 (absent: the region reads 0, as Jolt), forbidden if s_T = 0; made with the proof's backend and setup | statement (presence flag and digest, absorbed before G) | refusal if present with s_T = 0; a commitment to another string makes the proof fail |
| S7 | declared untrusted length d_U | prover | none, or 3 <= d_U <= log2 s_U | statement | refusal |
| S8 | initial advice tape | prover (private) | any length | not bound (prover-chosen, as in Jolt's proof; J2.2 item 1) | — |
| S9 | backend byte | **B** (J10) | Akita, WHIR, flock | parameter set; C_T and the program slot must be made under the same backend | refusal |

## J14.3 Protocol constants of Jolt

`RAM_START` = 2^31 and the 128-byte stack canary (Jolt's constants); 128 register cells (J8.4); the committed PC
bits P_W = 16 + w_hi with w_hi derived from w_pc (B, J9.1; 16 + 8 at w_pc 21..24); L in [17, 32]
(17: the RAM address tree stays in Trees A's D = 32 group, the shape the ledger checks); io block <= 2^30 bytes;
BitZ's T_MAX = 23; the certified rows (B, J10).

**Π5 and Jolt's trace cap.** Jolt's verifier compares the (power-of-two) trace length with
`max_padded_trace_length`, derived from the program's `max_trace_length` attribute, default
`DEFAULT_MAX_TRACE_LENGTH` = 2^24 (`jolt:crates/jolt-verifier/src/verifier.rs:927`, `jolt:common/src/constants.rs:31`).
That cap counts Jolt's rows, which differ from binary-jolt's (a byte load is 1 binary-jolt row against 3 Jolt rows; an
inline call counts its template's rows, J11.1 T0), so it is not transferred: n_max(Π) is binary-jolt's own resource bound
in binary-jolt cycles, and is not tracer semantics (the tracer has no step budget; J2's `Fault::Steps` is J2's own,
J5.5). J18 records the difference.

## J14.4 Equivalence with Jolt's MemoryConfig

Every field of Jolt's `MemoryConfig` (`max_input_size`, `max_trusted_advice_size`, `max_untrusted_advice_size`,
`max_output_size`, `stack_size`, `heap_size`, `program_size`) is a Π field with Jolt's own meaning and layout. Jolt's
per-proof `ram_K` (a power of two between `compute_min_ram_k` and `compute_max_ram_k`, as small as the layout needs,
e.g. 256 words in the pin's small-layout test) plays the role of binary-jolt's per-proof L, but the domains differ:
binary-jolt always has L >= 17, so for a small layout its window extends past the heap end, where the
region masks forbid every access (J6.3), and L <= 32 bounds the span. Jolt's
`max_padded_trace_length` is **not** n_max(Π): Jolt's cap counts Jolt's rows (default 2^24), n_max(Π) counts binary-jolt
cycles (Π5). binary-jolt narrows Jolt's admitted configurations in three places, each a J18 row: the span is at most
2^35 bytes (the RAM Twist's L <= 32); an ELF with a `tohost` symbol is refused (Π1); and `e_entry` must be even, in
the text, a sweep instruction start and on a live guest row (Π1).
**Rounded maxima** (to prove any ELF as Jolt does).
Jolt has two host paths: the tracer's `create_emulator` asserts the raw maxima (`jolt:tracer/src/lib.rs:367-378`),
while the SDK rebuilds the `MemoryConfig` from the layout's 8-rounded maxima (`jolt:jolt-sdk/src/host_utils.rs:285-294`)
and the verifier bounds inputs by the rounded `max_input_size` (`jolt:crates/jolt-verifier/src/verifier.rs:494`).
binary-jolt takes Jolt's SDK path and verifier: inputs of at most s_in = ⌈max_input_size⌉₈ bytes (S3), trusted and untrusted
advice strings of at most s_T and s_U bytes (J7.4), and any raw advice maximum whose 8-rounding is 0 or a power of two
(Π4, Jolt's own check). The tests check input lengths 9, 10, 16 (accepted) and 17 (refused) against
max_input_size = 10, and an advice maximum of 4 bytes (s_X = 8, accepted with an 8-byte string); the same lengths run
through J2's `Program::machine`, which must then bound by s_in, s_T, s_U instead of the raw maxima (a J2 fix, J7.1).
- **The key binds the raw maxima.** The program key (J4.2) binds the raw declared maxima; the layout derives s_in,
  s_T, s_U (and every bound above) from them deterministically, so the key's encoding and its KATs do not depend on
  the rounding.
- **No unconstrained bytes.** A region of s_X bytes whose bytes past the raw maximum the tracer forced to 0 while the
  commitment (U, or the trusted slot) left them free would hold unconstrained bytes. With the rounded
  bound the admissible strings are exactly the strings of at most s_X bytes, and the tracer serves each one
  zero-padded to s_X (`JoltDevice::load`), so every content of the region (s_X bytes) is the region of the admissible
  string equal to those bytes: no committed byte is outside what the statement "for some admissible string" covers.
  For the trusted string the slot's content is that string zero-padded to s_T, which C_T fixes; for the inputs the
  verifier zero-pads the statement's at most s_in bytes itself (J6.2's In). The io block's 2^30-byte bound is
Jolt's own, implied by io_start > 0.

## J14.5 Part B's derived parameters (J9, J10, J13)

| Parameter | Source | Range | Bound by | At the limit |
|---|---|---|---|---|
| w_f: code-table index width (2^w_f rows; w_pc = w_f + 1 significant PC bits, of P_W = 16 + w_hi committed PC bits; code window 2^w_pc bytes from `RAM_START`) | derived from Π by the table builder: max(8, ⌈log2(J_G + R_pool)⌉) (J9.1) | 8 ≤ w_f ≤ 29 (constants W_F_MIN, W_F_MAX) | program key digest (in the statement digest, J4.3) and the circuit manifest (the bound rows are per w_pc), both in the transcript before any message | w_f > 29 (text plus pool above 2^29 halfwords, a window above 1 GiB): typed refusal at key generation and by the verifier before the transcript |
| J_G (guest slots) and R_pool (pool rows) | derived: J_G = ⌈(text_end − 2^31)/2⌉; R_pool = the instantiated sequence rows (J9.2) | J_G + R_pool ≤ 2^w_f | program key digest | covered by w_f's limit |
| MAX_SEQ (longest sequence) | a constant of the spec version: the longest template of A and C | 3,310 (J4.4) | the spec version | a template with more than MAX_SEQ rows after its entry (m > MAX_SEQ) is refused by the table builder (P4J.5); NTT64_I32_POINTWISE_DOT6 (3,311 rows, m = 3,310) is the equality case |
| Program mode | Π (chosen at key generation) | 0 = full program, 1 = committed | program key digest | mode 0 with w_f > 15 or an image above 2^13 doublewords: typed refusal before the transcript (use mode 1) |
| Image size N (doublewords) and its block (M, a₀) | derived from Π's program image and A's layout (J9.5) | M ≤ L | program key digest (Π, layout) | an image outside the window: refused by A's layout check (J6.1) |
| n_P: program-slot variables | derived: placement of the table's column groups and the image (J9.3) | n_P − 7 ≤ c_max(B) after the raise to c_min(B) (J10.5) | program key (n_P, C_P) and the PCS layout geometry (parameter-set identity) | no certified row for the slot: typed refusal before the transcript |
| Backend byte | the parameter set | 0 Akita, 1 WHIR, 2 flock | parameter-set identity (right after the A mode) | any other value: typed refusal before the transcript |
| Backend profile (WHIR rate 1/4 or 1/16, or per role: 1/16 for the precommitted slots and 1/4 for the trace; flock slim, fast, P-UD; Merkle hash and leaf format) | the parameter set | as the backend's section admits | the PCS identity (J10.3 lists each digest's fields): flock's profile and Merkle hash in its protocol digest; WHIR's rate, folds, PoW budget and pinned phases in each slot's row digest (the layout geometry), its Merkle hash and leaf format in its protocol digest, and the per-role rule in protocol_R | an unadmitted profile: the backend's `params` refuses (`NotAdmitted`) |
| Layout (slots present, order, ids, roles, lifetimes) | derived from the program mode, cap_T and the statement's C_T presence flag (J10.1: the trusted-advice slot is present iff the statement carries C_T, which needs s_T > 0) | [program], [trusted advice], trace | PCS layout geometry digest | — |
| n_T: trusted-advice slot variables | derived from s_T (A's J7): the logical size ⌈log2(8·s_T)⌉, over which its per-slot Mosaic runs; only the commitment is raised to c_min(B) + 7 (J10.4, J10.5) | n_T ≥ 6 (s_T ≥ 8 bytes; J7.3's 6-variable case); raised size ≤ c_max(B) + 7 | layout geometry digest; the statement's C_T digest | no certified row: typed refusal |
| n_G (G's variables) and N | derived from (n, ℓ, ℓ′, ℓ_g, w_pc, d) by the placement rule (J10.2; ℓ_g the single M table's general-row prefix) | n_G − 7 ≤ c_max(B) | layout geometry digest; ℓ_g in the parameter-set identity (J4.1); the statement's d | no certified row for N: typed refusal; a layout above 2^(n+8) bits is admitted, with n_G = ⌈log2 used length⌉ (J10.2) |
| D.pc_hi width w_hi | derived from w_pc (J9.1): 0 at w_pc ≤ 16, else 2^⌈log2(w_pc − 16)⌉ (1, 2, 4, 8, 16), so P_W = 16 + w_hi committed PC bits: 16 at w_pc ≤ 16, 24 at w_pc 21..24 (16 + 8), 32 at 25..30 | — | the circuit manifest | — |
