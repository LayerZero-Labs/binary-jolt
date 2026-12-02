# J6. RAM in the prover: window, remap with parametric L, M0, region check, final-RAM I/O check

Base: README 5.4, 5.5, 5.7 as amended by [the RV64IMAC spec](../rv64imac.md) C6. Code:
`crates/binary-jolt/src/subprotocols/twist/ram.rs`, `twist/mod.rs`, `twist/sparse.rs`, `src/rom/` (biased immediates), the CPU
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
| k_pan, k_term, k_ioend | k(panic), k_pan + 1, k_pan + 2 | panic word, termination word, io_end |
| k_ram | 2^w = k(`RAM_START`) | the program image starts here |
| k_t0, k_t1 | ⌊(text_start - io_start)/8⌋, ⌈(text_end - io_start)/8⌉ | doublewords overlapping the text |
| k_c0, k_c1 | ⌈(stack_end - io_start)/8⌉, ⌈(stack_end + 128 - io_start)/8⌉ | the canary doublewords d (stack_end <= d < stack_end + 128) |
| k_h | ⌈(heap_end - io_start)/8⌉ = k_ram + `Layout::ram_doublewords` | the first doubleword at or above ⌈heap_end⌉₈ |

J14 requires k_ioend <= k_ram <= k_t0 < k_t1 <= k_c0 and that W_{L_lo} contain [0, k_c0).

## J6.2 M0

RAM Twist's initial memory is M0(k, o), bit o ∈ {0,1}^6 of the doubleword at window index k ∈ {0,1}^L, at the entry
state (J5.2) as the tracer's loads see it; the panic and termination words read 0 there (the flag is clear, and the
termination word reads 0 in the tracer and is 0 in RAM). For a value point ν ∈ K^6 and r_k ∈ K^L,

M̃0_ν(r_k) = In_ν(r_k) + AdT_ν(r_k) + AdU_ν(r_k) + Img_ν(r_k),

the sum of four terms on disjoint index sets (zero everywhere else, the output region, the panic, termination and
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
J5.3. Image: the tracer's `setup_program` writes the loaded sections into zeroed RAM. Outputs: no bytes at entry, so 0. Panic and
termination: load-forbidden. Gap and beyond ⌈heap_end⌉₈: load-forbidden. Stack and heap: 0. ∎

## J6.3 The region check

**Access kinds.** The table gets one more W bit, **`ld`** (J3.3): `ld` = 1 iff the row's access is a read whose value
the guest observes (a load, also with rd = x0; a swap row; the reading row of an LR, SC or AMO template), and `store`
(the RV64IMAC protocol's W bit) = 1 iff the row writes RAM. Premise **P_mem** (table builder, fail-closed, J9), on every live row:
(a) `mem` = 1 iff `ld` = 1 or `store` = 1; (b) `store` = 1 iff q_st ≠ 0 (Jolt has no store-cause entries, J8.3);
(c) mode LOAD = 1 implies `ld` = 1. By (b) and the store Router (Inc_ram = 0 unless memory_access = 1 and q_st ≠ 0,
README 5.5), a cycle with Inc_ram ≠ 0 has acc_st = 1; by (c) a cycle whose loaded value reaches a register has
acc_ld = 1. Two
**virtual-defined** columns (README 5.10.1), proved by DL-A (whose sources already include the committed
memory_access and rom0):

acc_ld = memory_access·rom.ld,   acc_st = memory_access·rom.store.

On a satisfying trace (Lemma B), acc_ld(t) and acc_st(t) are bits: 1 iff cycle t makes a normal access of that kind.
**They are not z columns:** no CPU row reads them, so they are not blocks of the CPU
circuit's `layout.json`, Spartan sends no Z_b for them, and their only claims are RAM Twist's two (step 1), which DL-A
takes and proves from its sources (memory_access and rom0) like any virtual-defined column (DL-A's γ: 1 + L + 2,
J13.3).

**Masks.** Two public subsets of {0,1}^L, functions of the layout (J6.1) and of the statement's panic bit p, as
unions of intervals of window indices (each interval clipped to [0, 2^L)):

- F_ld = [k_pan, k_ram) ∪ [k_h, 2^L): the panic and termination words (N1), the gap, and everything at or above
  ⌈heap_end⌉₈;
- F_st = [0, k_out) ∪ P_p ∪ [k_ioend, k_ram) ∪ [k_t0, k_t1) ∪ [k_c0, k_c1) ∪ [k_h, 2^L), with P_p = {k_pan} if p = 0
  and ∅ if p = 1: advice and inputs, the panic word unless p = 1 (N2), the gap, the text (J5.5 item 2), the canary and
  everything at or above ⌈heap_end⌉₈.

Comparing with J5.4 row by row: a load is in F_ld iff the tracer faults on it or it is N1's; a store is in F_st iff
the tracer faults on it, or it reaches the text, or it is N2's with p = 0. Accesses below io_start are outside W_L
(N4).

**MLEs of the masks.** For 0 <= c <= 2^L, the indicator of [0, c) has the multilinear extension
LT_c(r) = Σ_{i: c_i = 1} (1 + r_i)·Π_{j > i} eq(r_j, c_j) for c < 2^L, and LT_{2^L} = 1. The verifier sorts and
merges each mask's intervals into disjoint [a_1, b_1), ..., [a_m, b_m) and evaluates F̃(r) = Σ_i (LT_{b_i}(r) +
LT_{a_i}(r)): O(L·m) operations, m <= 6.

**Claim.** On a satisfying trace, for every cycle t:
A(t) := acc_ld(t)·F_ld(ramaddr(t)) = 0 and B(t) := acc_st(t)·F_st(ramaddr(t)) = 0, where F(ramaddr(t)) =
Σ_k RA(k, t)·F(k).

**Protocol** (inside RAM Twist step 1, J6.5). The verifier samples **ρ_z ∈ K^n** (one site) before the batching
coefficients; the read-checking sumcheck gains the two terms

eq(ρ_z, t)·(γ_3·acc_ld(t)·RA(k, t)·F_ld(k) + γ_4·acc_st(t)·RA(k, t)·F_st(k)),

with claimed value 0 for each. In the t rounds the prover uses φ_F(t) = F(ramaddr(t)), a bit per cycle: Σ_k RA(k, t)
F(k) = φ_F(t) on the hypercube and, RA being multilinear in t, the bound sum over k is the multilinear extension
φ̃_F. So each new term is a dense product eq·ãcc·φ̃ of degree 3 in the t rounds (the existing terms' degree), and RA·F
of degree 2 in the k rounds. At the end the prover sends ãcc_ld(r_t) and ãcc_st(r_t) (claims for DL-A), and the
verifier computes F̃_ld(r_k), F̃_st(r_k) itself.

**Lemma R (regions).** If the batched sumcheck accepts and the claims it outputs are true, then except with
probability (n + 1)/|K| plus the sumcheck's own error, A = B = 0 on every cycle.
*Proof.* A and B are bit-valued (Lemma B) and fixed before ρ_z is sampled (they are functions of the committed G and
the public table). If A ≠ 0, its multilinear extension Ã is a nonzero polynomial of total degree <= n, so
Pr_{ρ_z}[Ã(ρ_z) = 0] <= n/|K| (Schwartz–Zippel); likewise for B. The two terms of the batched sumcheck sum to
γ_3·Ã(ρ_z) + γ_4·B̃(ρ_z) against a claimed 0, and the batching coefficients are sampled after ρ_z, so a false claim
survives batching with probability <= 1/|K| (Twist's GAMMA_LOSS = 1). The rest is the sumcheck's soundness at its
per-round losses (3 per t round, 2 per k round). ∎

**Why not as Jolt.** Jolt's prover checks neither the advice regions nor the canary, the text or the heap end: its
RAM accepts any write below 8·`ram_K` above io_start, and only the I/O words it reads at the end are constrained. The
region check is what makes a Jolt proof imply that the tracer took every step (J2.2), at the cost of two dense terms
in an existing sumcheck and two definition-layer claims: no committed bit, no new round.

## J6.4 The final-RAM I/O check

**Output window.** W_o = [k_out, k_ioend): the s_out/8 output words, the panic word and the termination word. Let v be
the least integer with ⌊k_out/2^v⌋ = ⌊(k_ioend - 1)/2^v⌋ and c = ⌊k_out/2^v⌋ (L - v bits): the aligned block
B_o = {k: k[v..L) = c} of 2^v words contains W_o, and B_o ⊆ [0, k_ram) (the io block is itself an aligned block of 2^w
words, so v <= w).

**Expected words.** E(k) = output word k - k_out (the statement's output bytes zero-padded to s_out) for
k ∈ [k_out, k_pan); E(k_pan) = p and E(k_term) = 1 - p (as 64-bit words: 1 or 0). E is defined on W_o only. Jolt's verifier checks
the same words, and also that the input words and the gap are unchanged
(`jolt:crates/jolt-program/src/preprocess/public_io.rs`); here those are store-forbidden (J6.3), so they keep their M0
values.

**Identity.** The final value of every word of B_o is Val_fin(k, o) = M0(k, o) + Σ_t RA(k, t)·Inc_ram(o, t). On W_o,
M0 = 0 (J6.2), so the statement's words hold iff Σ_t RA(k, t)·Inc_ram(o, t) = bit o of E(k) there. On B_o \ W_o
(⊆ [0, k_out) ∪ [k_ioend, k_ram) ⊆ F_st) no cycle stores (Lemma R), so Σ_t RA(k, t)·Inc_ram(o, t) = 0 there, whatever
M0 holds (B_o may contain input or advice words: with Jolt's defaults, 4096 bytes for each of the four I/O and advice
capacities, k_out = 1536, k_pan = 2048 and k_term = 2049, so B_o = [0, 4096) with v = 12 holds every advice and input
word). With
D(k_lo, o) := bit o of E(k_lo ‖ c) if (k_lo ‖ c) ∈ W_o, and 0 otherwise,
the statement's words hold iff
Δ(k_lo, o) := Σ_t RA((k_lo ‖ c), t)·Inc_ram(o, t) + D(k_lo, o) = 0 for all (k_lo, o) ∈ {0,1}^v × {0,1}^6,
and an honest trace has Δ = 0 on all of B_o. (D does not include M0, which is nonzero on input words of B_o.)

**Protocol** (batched into RAM Twist step 2, J6.5). After step 1, the verifier samples **r_f ∈ K^v and r_o ∈ K^6**
(one site of v + 6 elements); the claim is Σ_t RA((r_f ‖ c), t)·Ĩnc_ram(r_o, t) = D̃(r_f, r_o), which the verifier
computes from the statement in O((s_out/8 + 2)·(v + 8)) operations. It joins the Val-evaluation sumcheck with one more
batching coefficient β_f, as a term of degree 2 in t′ (RA·Inc). The outputs are an address claim RA((r_f ‖ c), r′),
whose point ρ has Boolean high coordinates c, for Trees A, and a Mosaic claim Inc_ram(r_o ‖ r′).

**Lemma O (final RAM).** If the batched sumcheck accepts and its output claims are true, then except with probability
(v + 6 + 1)/|K| plus the sumcheck's error, the final RAM holds E on W_o: the outputs, panic word p and termination word
1 - p.
*Proof.* Δ is F2-valued (RA one-hot by Lemma B, Inc_ram bits, M0 bits) and fixed before (r_f, r_o); if Δ ≠ 0 then
Pr[Δ̃(r_f, r_o) = 0] <= (v + 6)/|K|, and β_f is sampled after the claim, so a false claim survives batching with
probability <= 1/|K|. The final value of word k ∈ B_o is M0 ⊕ the XOR of its increments (Twist), which is E(k) on W_o
iff Δ = 0. ∎

**Relation to Jolt** (J17). Jolt proves `RamOutputCheck` as a sumcheck over the address space (log K rounds on
Val_final with the io mask) and `RamValCheck` for Val_final. binary-jolt needs no Val_final: the output window's final
words are one more RA·Inc product over the cycles, batched into the Val evaluation that RAM Twist runs anyway (no
extra rounds). Prover cost: one more dense product over T cycles; no O(K) pass, which matters for large address
spaces (K up to 2^28 words and beyond).

## J6.5 RAM Twist, Jolt (README 5.7 as amended)

- K = 2^L words, L per proof (J6.1); address ramaddr (L bits, DL-A); RA(k, t) = eq(k, ramaddr(t)); Val(k, o, t) =
  M0(k, o) + Σ_{t′<t} RA(k, t′)·Inc_ram(o, t′). There is no public memory list and no private input window in Jolt:
  M0 is J6.2's.
- **Claims** (unchanged): ramrv at the load Router's point (ρ1_o ‖ ρ1_t) and at the store Router's (ρ2_o ‖ ρ2_t).
- **Step 1, read checking and regions.** The verifier samples ρ_z ∈ K^n (one site), then γ ∈ K^4 (one site), back
  to back: one squeeze run of loss n + 1, gated by ρ_z's grinding of ⌈log2(n + 1)⌉ bits (J13.3). One
  sumcheck proves γ_1 v_1 + γ_2 v_2 = Σ_{k,t} RA(k, t)·[γ_1 eq(ρ1_t, t) Val_ρ1(k, t) + γ_2 eq(ρ2_t, t) Val_ρ2(k, t) +
  eq(ρ_z, t)·(γ_3 acc_ld(t) F_ld(k) + γ_4 acc_st(t) F_st(k))], over t (n rounds, degree 3), then k (L rounds,
  degree 2), ending at (r_k, r_t). The prover sends, in order: Val_ρ1(r_k, r_t), Val_ρ2(r_k, r_t), RA(r_k, r_t),
  ãcc_ld(r_t), ãcc_st(r_t), then the M0 terms' values **point by point** (a fixed transcript order, the
  `M0Term` contract): at ρ1_o, Ũ's value (J7.2, if U is present), T̃'s (J7.3, if the statement carries C_T) and, in
  committed program mode, Ĩmg′'s (J9.5); then the same at ρ2_o; that is U1, T1, I1, U2, T2, I2, each present term
  in this order. The verifier checks the final claim with F̃_ld(r_k),
  F̃_st(r_k) and eq(ρ_z, r_t) computed itself.
- **Step 2, Val evaluation and final RAM.** The verifier samples (r_f, r_o) ∈ K^(v+6) (one site), then
  β ∈ K^3 (one site: β_1, β_2 for the two value points, β_f), back to back: one squeeze run of loss (v + 6) + 1, gated
  by the point's grinding of ⌈log2(v + 7)⌉ bits. One sumcheck over t′ (n rounds, degree 3) proves
  Σ_q β_q (Val_q(r_k, r_t) - M̃0_q(r_k)) + β_f D̃(r_f, r_o) = Σ_{t′} [LT(t′, r_t)·RA(r_k, t′)·Σ_q β_q Inc_{ν_q}(t′) +
  β_f·RA((r_f ‖ c), t′)·Inc_{r_o}(t′)], with M̃0_q from J6.2 (the verifier adds In, the sent advice and image values,
  or computes Img itself in full program mode). It ends at r′. The prover sends RA(r_k, r′), RA((r_f ‖ c), r′), then
  Ĩnc_ram(ρ1_o ‖ r′), Ĩnc_ram(ρ2_o ‖ r′), Ĩnc_ram(r_o ‖ r′).
- **Outputs.** Mosaic claims, in order: the J7.2 claims on U, Inc_ram(ρ1_o ‖ r′), Inc_ram(ρ2_o ‖ r′),
  Inc_ram(r_o ‖ r′); slot claims: J7.3 (trusted advice), J9 (program); definition-layer claims (DL-A):
  acc_ld(r_t), acc_st(r_t); address claims on ramaddr: RA(r_t) and RA(r′) with ρ = r_k (merged, as in the historical RV64IMAC protocol), and
  RA(r′) with ρ = (r_f ‖ c), a different function (README 5.0, "Merging"), so a second tree in Trees A's D = 32
  group (L leaves), batched with the merged RAM tree. Both trees' leaf openings are the same columns at the group's
  shared ρ″, so **the prover sends the L leaf values once** and the verifier uses them in both trees' leaf checks,
  each with its own ρ (normative in J13.3); DL-A receives them once (DL-A's γ: 1 + L + 2).
- **Sites** (for J13): ρ_z (n elements; loss n, the zero-check) and γ (4 elements; loss 1), one run of loss n + 1;
  t and k rounds (as in the historical RV64IMAC protocol, with L per proof); (r_f, r_o) (v + 6 elements; loss v + 6) and β (3 elements; loss 1),
  one run of loss v + 7; the Val rounds (as in the historical RV64IMAC protocol: n, degree 3). The final-RAM check adds **no rounds**.
- **Proof bytes** against the base protocol's RAM Twist: + 2 K (acc values) + 1 K (the second RA) + 1 K (Inc at r_o) + the advice and image
  values (J7, J9) - the two P̃I values. No round message is added.
- **Prover cost.** Step 1: two dense degree-3 products over T cycles (eq_z·acc·φ) and their k-round share; step 2: one
  dense degree-2 product over T. Both are streaming passes of the kind RAM Twist already runs.
- **Prover obligations.**
  - *Sparse M0 and replay at L = 32.* A dense M0 (`vec![0u64; 1 << l]`, cloned for the replay) would be 32 GiB twice
    at L = 32. Jolt builds M0's replay from the sparse initial words (the image, the input, the advice regions) and
    never allocates 2^L words; its peak memory is measured at L = 24, 28 and 32.
  - *Replay key.* The replay's open-addressing table (`twist/ram.rs`) accepts every word index, a = 2^32 - 1 (L = 32)
    included: a key `a + 1` in a u32 with 0 as empty would overflow there, so the table uses a u64 key or an
    occupancy bit.
  - *The Val-evaluation eq table.* eq(r_k, ·) over all 2^L addresses (`prove_val_eval`, `twist/val.rs`) would be
    2^32 × 16 bytes = 64 GiB at L = 32. Jolt factors it as eq(r_k,low) ⊗ eq(r_k,high) (two tables
    of 2^⌈L/2⌉ entries) or evaluates it only at the visited addresses, and does the same for the final-RAM term's
    point (r_f ‖ c), whose high coordinates are the fixed Boolean prefix c.
  - *Masks at untouched siblings.* In the k rounds a pair of siblings may have one cell that no cycle touched: its RA
    is 0 there, but the region terms' F is a public function that can be 1 there, so a round polynomial's degree-2
    coefficient (RA_1 - RA_0)(F_1 - F_0) needs F̃ at that sibling. The sparse kernel evaluates F̃ at both siblings
    (LT_c's prefix form gives F̃ at a partly bound point in O(L)), never assuming F = 0 off the support.

## J6.6 Tests

- Generator: biased immediates on every memory row (guest, sequence, pool) and P_mem; the bound row and the
  misalignment rows read on s' (window-edge cases: the first and last doubleword of W_L, a < io_start, a with bit 63
  set, io_start + 2^(L+3) exactly).
- Masks: F̃ against a brute-force MLE for random layouts and L <= 16; every J5.4 fault class of J2's generated guests
  maps into F_ld or F_st.
- Adversarial (the `madv_j*` tests, since removed): a store into the advice, the inputs, the gap, the text, the canary, above ⌈heap_end⌉₈ and,
  with p = 0, the panic word; a load of the panic and termination words, the gap and above ⌈heap_end⌉₈; each with the
  RA, Inc and Twist values made consistent with the forgery; a forged acc_ld or acc_st claim (rejected by DL-A);
  outputs, panic and termination words that differ from the statement in one bit; a store-then-restore of an input
  word (rejected by the region check, which Jolt's final check would miss).
- Honest: a run whose last doubleword in the heap is partial (heap_end ≡ 4 mod 8) proves (J2 item 12).
- Prover: a run that writes and reads window word 2^32 - 1 at L = 32 goes through the replay path (the u64 key);
  the sparse k-round kernel against a dense reference on random tables where untouched siblings have F = 1; peak memory
  at L = 32 without a dense M0, measured through step 2 (the Val evaluation's factored eq table included).
