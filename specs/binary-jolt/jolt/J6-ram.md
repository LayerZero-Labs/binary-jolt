# J6. RAM in the prover: window, remap with parametric L, M0, region check, final-RAM I/O check

Base: README 5.4, 5.5, 5.7 as amended by [the RV64IMAC spec](../rv64imac.md) C6. Code:
`crates/magnetar/src/subprotocols/twist/ram.rs`, `twist/mod.rs`, `twist/sparse.rs`, `src/rom/` (biased immediates), the CPU
generator `tools/protocol/cpu/` (artifacts `ram<L>` for every admitted L).

Notation: J5.3's layout symbols; K = GF(2^128); for a byte address a that is a multiple of 8, its **window index** is
k(a) = (a - io_start)/8. Bits of a word index k ∈ {0,1}^L are k_0 (least significant) .. k_{L-1}; a point r ∈ K^L
is read in the same order. eq(x, y) = xy + (1 + x)(1 + y) = 1 + x + y over K (characteristic 2).

## J6.1 The window and the remap

**Window.** One window of 2^L doublewords, W_L = [io_start, io_start + 2^(L+3)). L is declared per proof (like n and
like Jolt's `ram_K`), in [L_lo(Π), L_hi(Π)] (J14), and is in the parameter set. The honest prover declares the least
admitted L whose window contains every doubleword its run accesses.

**Biased immediates.** The table compiler (J9, J11, J12) sets the 64-bit immediate of every row with `mem` = 1 to
imm' = imm + c_ram (mod 2^64), with c_ram = 2^64 - io_start. Such a row's adder (use_imm = 1, no sub) gives
s' = rv1 + imm' = a - io_start (mod 2^64), where a = rv1 + imm is the access's byte address. The circuit is the RV64IMAC protocol's:
- ramaddr = g_mem·s'[3..3+L] (DL-A, README 5.10), with g_mem = memory_access, the committed bit of a normal access;
- `ram.address_bound`: g_mem·s'[3+L..64] = 0;
- the misalignment products read s'[0..3] and the load and store Routers read offset = s'[0..3].

io_start is a multiple of 8·2^w >= 8 (J5.3), so s'[0..3] = a[0..3]: alignment checks and Router offsets are those of
the true address.

**Lemma W (window).** For every a ∈ {0,1}^64, s' = a - io_start (mod 2^64) satisfies s'[3+L..64] = 0 iff a ∈ W_L, and
then ramaddr = k(a & !7). So on a satisfying trace every normal access is to a doubleword of W_L and RAM Twist reads
and writes it at its window index; an access outside W_L (in particular any a < io_start, which gives s' >= 2^64 -
io_start >= 2^63) is unsatisfiable.
*Proof.* a ↦ a - io_start (mod 2^64) is a bijection of {0,1}^64; it maps W_L onto [0, 2^(L+3)) because
io_start + 2^(L+3) <= 2^31 + 2^35 < 2^64, so no wrap occurs inside W_L; the bound row is the RV64IMAC protocol's, read on s'. ∎

**Window indices of the layout.** Every boundary below is a multiple of 8 except stack_end and heap_end:

| Index | Value | Meaning |
|---|---|---|
| k_ad | 0 | io_start: the first advice region |
| k_in, k_out | k(input_start), k(output_start) | inputs, outputs |
| k_ioend | k(output_end) | first word after the output |
| k_ram | 2^w = k(`RAM_START`) | the program image starts here |
| k_t0, k_t1 | ⌊(text_start - io_start)/8⌋, ⌈(text_end - io_start)/8⌉ | doublewords overlapping the text |
| k_c0, k_c1 | ⌊(stack_end - io_start)/8⌋, ⌈(stack_end + 128 - io_start)/8⌉ | the canary doublewords d (stack_end <= d < stack_end + 128) |
| k_h | ⌈(heap_end - io_start)/8⌉ = k_ram + `Layout::ram_doublewords` | the first doubleword at or above ⌈heap_end⌉₈ |

J14 requires the code span inside the image. The minimum window includes the final partial word of the image, even when the canary shares it.

## J6.2 M0

RAM Twist's initial memory is M0(k, o), bit o ∈ {0,1}^6 of the doubleword at window index k ∈ {0,1}^L, at the entry
state (J5.2) as the tracer reads it. For a value point ν ∈ K^6 and r_k ∈ K^L,

M̃0_ν(r_k) = In_ν(r_k) + AdT_ν(r_k) + AdU_ν(r_k) + Img_ν(r_k),

the sum of four terms on disjoint index sets (zero everywhere else, the output region, the I/O
gap words, stack and heap included):

| Term | Index set | Value | Supplied by |
|---|---|---|---|
| In | [k_in, k_in + s_in/8) | the statement's input bytes, zero-padded to s_in, as little-endian words | the verifier: Σ_j eq(r_k, k_in + j)·fold_ν(word j), O((s_in/8)·(L + 8)) K operations (fold_ν by 8 byte tables, `twist::WordFold`) |
| AdT | the trusted region (an aligned block of s_T/8 words, J7.1) | the trusted advice string, zero-padded to s_T | J7.3: a claim on the trusted-advice slot |
| AdU | the untrusted region (an aligned block of s_U/8 words, J7.1) | the untrusted string, zero-padded to s_U; zero beyond the declared D | J7.2: a claim on G's component U |
| Img | [k_ram, k_ram + m), m = ⌈program_size/8⌉ | the program image (J5.3), zero in NOBITS bytes | J9: the verifier from the image (full program mode) or a claim on the program slot (committed mode) |

**Lemma M0.** M0 is the entry state's memory as the tracer's loads see it, on every doubleword of W_L the region check
lets a load read (J6.3).
*Proof.* Inputs and advice: `JoltDevice::load` returns the string's byte or 0 past it (J5.4), the regions are those of
J5.3. Image: the tracer's `setup_program` writes the loaded sections into zeroed RAM. Outputs: no bytes at entry, so 0. The I/O gap, stack, heap and padding start at zero. ∎

## J6.3 The region check

Let C(k) indicate a protected doubleword. It covers input and advice, every word from the first source instruction through the last, and every word that overlaps the canary. Let B(k) indicate a word at or above max_ram_k within the proof window. The CPU enforces the window bound. The address tree binds RA(k,t) to the selected word. Idle cycles select word zero with a zero increment.

An address in B is invalid on any access. At an address in C each bit of the XOR increment must be zero. A store that writes back the same value is legal. The store Router already proves the increment. DL-A needs only the RAM address definition for this stage.

## J6.4 The final-RAM I/O check

Let O be the half-open interval of output words. Let v be the number of low address bits in the smallest aligned block containing O. An empty output has v = 0. At random points f in K^v and o in K^6, define W_f(k) on Boolean addresses as the output indicator times eq(f,k_low). Extend this table multilinearly. E(f,o) is the sum of W_f(k) times the word-bit fold of the public output at k. The initial output words are zero.

## J6.5 RAM Twist

Step 1 samples a cycle point z, the output points f and o, then five independent batching coefficients. Write I_o(t) for the increment evaluated at bit point o. The read sumcheck has target γ₁·read₁ + γ₂·read₂ + γ₄·E(f,o). Its summand is RA(k,t) times

    γ₁ eq(t₁,t) Val₁(k,t) + γ₂ eq(t₂,t) Val₂(k,t)
    + γ₃ eq(z,t) I_o(t) C(k)
    + γ₄ I_o(t) W_f(k)
    + γ₅ eq(z,t) B(k).

All factors denote their individual multilinear extensions. The first n rounds bind cycle variables at degree three. The next L bind address variables at degree two. The verifier computes C, B and W_f at the address point. Mosaic opens I_o at the cycle point. Initial RAM terms use the same address as the two read values.

Step 2 uses two fresh coefficients to batch the usual strict-prefix Val identities. The two RA evaluations at the common address merge before Trees A. Trees A sends one set of RAM address-bit claims to DL-A. The transcript census gives the grinding schedule.
