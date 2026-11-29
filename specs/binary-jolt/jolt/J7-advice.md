# J7. Advice in M0

Design: untrusted advice in G at a prover-declared power-of-two length; trusted advice in its own slot, a
precommitment tied to one backend. The runtime advice tape
(`VirtualAdvice`, AdviceLB/LH/LW/LD) is a different thing and is J12's.

## J7.1 Jolt's advice regions

Jolt's layout (J5.3) has two advice regions at the bottom of the io block, the larger first (trusted first on a tie),
of s_T and s_U bytes, each 0 or a power of two. The guest reads them as memory; the tracer serves the string's bytes
and 0 past its end (`JoltDevice::load`; J2 `Device::byte`); a store into either faults (J5.4). The string lengths are
at most the capacities s_T, s_U, the 8-rounded maxima (J14.4), as Jolt's `create_emulator` checks under the SDK's
rounded `MemoryConfig`. **J2 fix:** J2's `jolt_eei::Program::machine` still bounds the strings and the inputs by
the raw maxima (`len > max_*`); it must bound them by s_in, s_T, s_U, so that J5.9's completeness oracle admits what
binary-jolt admits (tests in J14.4).

In window indices each region is an **aligned block**: with α_X = log2(s_X/8) (s_X >= 8), region X = {k ∈ {0,1}^L :
k[α_X..L) = pre_X}, where pre_T = 0 and pre_U = s_T/s_U if s_T >= s_U, and pre_U = 0 and pre_T = s_U/s_T otherwise
(the second region starts at a multiple of its own size, because s_U and s_T are powers of two). Advice bytes are
little-endian within a doubleword; bit o ∈ {0,1}^6 of word j is bit (8·byte + bit) of the doubleword.

**Bit polynomials.** For a byte string S of capacity 8·2^α bytes, zero-padded, let S(o, j) be bit o of its word j,
j ∈ {0,1}^α, with multilinear extension S̃(o ‖ j) in the variable order (o first, then j), as the RV64IMAC protocol's private window
(README 5.7 `P̃I(ν, r_k,0..3)`).

## J7.2 Untrusted advice: component U of G at the declared length

- **Statement field** d_U: the prover declares D = 2^(d_U) bytes with 3 <= d_U <= log2 s_U and D >= the length of its
  untrusted string, or d_U = none (no untrusted string; then nothing of this subsection applies and the region's M0
  term is 0). The verifier rejects an out-of-range d_U before the transcript starts (J14). The honest prover
  declares D = max(8, the least power of two >= the string's length).
- **Commitment.** G gets the component U of 8·D bits, U(o ‖ j) = bit o of word j of the string zero-padded to D bytes
  (j ∈ {0,1}^(d_U - 3)); J10 places it in G's spare region and gives its base.
- **M0 term.** AdU_ν(r_k) = eq(r_k[α_U..L), pre_U)·Π_{i = d_U - 3}^{α_U - 1} (1 + r_{k,i})·Ũ(ν ‖ r_k[0..d_U - 3)),
  the multilinear extension of "the string's words at the region's first D/8 indices, 0 at the rest of the region,
  0 outside it".
- **Protocol.** At the end of RAM Twist step 1 (J6.5) the prover sends Ũ(ρ1_o ‖ r_k[0..d_U - 3)) and
  Ũ(ρ2_o ‖ r_k[0..d_U - 3)), each at its value point's position (J6.5: point by point, U1, T1, I1, U2, T2, I2);
  they are Mosaic claims on U, in this order. No challenge site is added.
- **Soundness.** d_U is in the statement, absorbed before G (J13), so the zero part of the region is fixed before any
  challenge; the term is exactly the multilinear extension of the region's initial words given U, so Lemma M0 holds
  with untrusted string = U's words. A guest load in the region beyond D/8 reads 0, as Jolt's tracer reads 0 past a
  string shorter than the capacity. The statement then claims "for some untrusted string of at most D bytes", which
  is Jolt's statement for the untrusted advice (prover-chosen) restricted to strings of at most D bytes.
- **Why in G.** Sized at capacity, U would often overflow G's spare bits; at the declared length it fits them under
  J10.2's sufficient condition with the 16 + 8 Pc split (a declared length of at most 2^(n−2) bytes, with ℓ ≤ n − 5 and
  no pair table). If 8·D bits do not fit G's spare region at the proof's n, J10's rule applies (G grows),
  never a silent truncation.

## J7.3 Trusted advice: its own slot

- **Slot** (J10): role trusted advice, lifetime Trusted (committed ahead of time by the advice provider, with the same
  backend and setup as the proof; a precommitment is tied to one backend), content T(o ‖ j) = bit o of word j of
  the trusted string zero-padded to s_T bytes, 8·s_T bits (j ∈ {0,1}^(α_T)). The slot exists iff s_T > 0 and the
  statement carries C_T; without C_T the trusted region is zero (no slot, no term, no claim), as Jolt's verifier adds
  an advice block only when its commitment is present (`jolt:crates/jolt-verifier/src/stages/stage4/ram_val_check.rs`
  `ram_val_check_init_structure`).
- **Statement.** A presence flag and, if set, the digest of the trusted slot's commitment C_T, absorbed before G
  (J13); the flag is set only if s_T > 0 (Jolt absorbs the same presence flags, `jolt:crates/jolt-verifier/src/verifier.rs:399`). The
  verifier takes C_T from its caller, as Jolt's verifier takes the trusted-advice commitment
  (`jolt:crates/jolt-prover/src/akita/preprocessing.rs` `commit_trusted_advice`).
- **M0 term.** AdT_ν(r_k) = eq(r_k[α_T..L), pre_T)·T̃(ν ‖ r_k[0..α_T)).
- **Protocol.** At the end of RAM Twist step 1 the prover sends T̃(ρ1_o ‖ r_k[0..α_T)) and T̃(ρ2_o ‖ r_k[0..α_T)), at
  the positions J6.5 fixes (point by point, after U's value at the same point):
  two claims on the trusted slot, which J10's per-slot reduction turns into the slot's one opening claim (one claim
  per slot, J10.4).
- **Soundness.** Binding of C_T is the backend's; the two claims are values of the committed polynomial at points
  fixed by the transcript after C_T was absorbed; the reduction is J10's.
- **What A_T is.** The trusted string A_T of J2.2 is the **logical slice** of the committed
  slot: its 8·s_T bits T(o ‖ j), j ∈ {0,1}^(α_T). When the backend raises the slot to a larger certified row (J10.5),
  the per-slot Mosaic runs over the logical size and the PCS claim fixes every raised coordinate to 0 (J10.4), so
  bits above the slice are never read, whatever the provider committed there.
- **The smallest slot.** s_T = 8 bytes gives 64 bits: n_T = 6 variables, fewer than the 7
  bit coordinates of a 128-bit carrier. The per-slot Mosaic runs over those 6 variables and the PCS claim fixes the
  seventh bit coordinate (and every raised coordinate) to 0 (J10.4).
- **Size.** s_T bytes give 2^⌈log2(8·s_T)⌉ bits (e.g. 512 KiB: 2^22 bits; 8 MiB: 2^26 bits). J10 states the certified row
  each size uses under each backend (Akita's rows start at 2^18 carriers: a slot below 2^18 carriers, such as 512 KiB's
  2^15, is padded or gets a new certified row).

## J7.4 Edge cases

| Case | Behaviour |
|---|---|
| s_T = 0, or no trusted string | no C_T (flag clear): no trusted slot, no AdT term; the region reads 0 |
| s_U = 0 | d_U = none forced; no U, no AdU term |
| string shorter than the capacity | zero-filled (Jolt's `JoltDevice::load` returns 0 past the string) |
| d_U = log2 s_U | U fills the whole region (Jolt's own size) |
| a string longer than its capacity | refused before the transcript by prover and verifier (Jolt refuses it at `create_emulator`) |
| a raw advice maximum that is not a multiple of 8 | admitted (J14.4): the capacity is s_X = ⌈maximum⌉₈, as Jolt's SDK path (`jolt:jolt-sdk/src/host_utils.rs:285-294`); every string of at most s_X bytes is admissible and the region holds it zero-padded, so no byte of the region or of its commitment is unconstrained |
| an untrusted string longer than D | the prover returns a typed error (the honest prover never declares such D) |

## J7.5 Tests

- A wrong C_T (another string's commitment), an advice byte changed after commitment, the trusted claims at a
  forged point: rejected.
- d_U smaller than the string the run reads (a load beyond D/8 that needs a nonzero byte): unsatisfiable; d_U above
  log2 s_U or a malformed field: rejected before the transcript.
- Programs with real advice prove with it at their declared lengths. Trusted advice: one bit
  of the string flipped against the fixed C_T is rejected. Untrusted advice is existential (the statement binds only
  d_U, J2.2), so a proof with a different string is a different valid proof; the test is instead a changed opening:
  with G fixed, a Ũ value that differs from G's component is rejected (by Mosaic), and the honest value is accepted.
