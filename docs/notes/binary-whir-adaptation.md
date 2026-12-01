# Binary WHIR: the soundness of the binary (additive Cantor) adaptation, with per-site bounds

**What this note does.** WHIR's round-by-round theorem (ACFY25 Thm 5.2) is stated for multiplicative smooth domains
only, while the binary WHIR backend runs Plonky3's binary WHIR on additive (Cantor) domains. This note carries the
proof over: the three domain conditions with proofs (§2), the proven coding-theory inputs (§3), ACFY25 Lemma 4.21,
Thm 4.20 and Lemma 4.5 restated and proved for the additive fold (§4), Thm 5.2 for the protocol as Plonky3 runs it
(§5), Plonky3's six extra obligations (§6), and the exact bound of every Fiat–Shamir site (§7). §2–§9 are written for
GF(2^128) words; §10 shows that they hold verbatim for the GF(2^64) words the backend commits (Lemma A) and proves the
commit-time out-of-domain sample in the form the backend runs it (Lemma O4″), for per-proof and precommitted slots.

**What is claimed** (the spec README's security target): every Fiat–Shamir site of a WHIR opening on the certified
rows is at most 2^-128 per random-oracle query, grinding counted (the worst is 2^-129.08, the rate-1/16 profile's
least query margin of 1.085 bits; §7), in the classical random-oracle model for the
Keccak-f[1600] overwrite duplex (the reduction from the ideal permutation is not priced). The Merkle trees are
compiled as in BCS16 (Ben-Sasson–Chiesa–Spooner, ePrint 2016/116): Keccak-256, the leaf hash and the two-to-one compression, is modeled
as a random oracle too, not only as a collision-resistant hash. A root then fixes the word its query log determines
(the straight-line extractor reads every committed function from the hash queries that built the tree under the root,
when the root is first absorbed; a position with no such query reads as 0), except on a collision or an inversion of
the hash, about (Q² + Q)/2^256 for Q hash queries; every bound of this note is for that fixed word, and the reduction
from the compiled argument to it is BCS16's, not priced here (`binary-whir-backend.md` §3.2 states the completed word,
the hash bad event and its lifetime bound, the producers' queries for precommitments included). The union of the interactive errors is reported, not
gated. Not claimed: an end-to-end concrete soundness or knowledge-soundness bound (the extractor's
reduction loss is not priced), an aggregate 2^-128, QROM or any post-quantum security (generic quantum attacks on a
128-bit Fiat–Shamir site cost about 2^64), zero knowledge, recursion, production use.

**Numbering.** ACFY25 = Arnon, Chiesa, Fenzi, Yogev, *WHIR*, ePrint 2024/1586 (EUROCRYPT 2025), numbered as in
Puškin's Tartu MSc thesis (2026), which re-proves it and fixes several index errors; we follow Puškin's corrected
statements (Lemma 3.40 = ACFY25 Lemma 4.21, Thm 3.41 = Thm 4.20, Lemma 3.43 = Lemma 4.5, Thm 5.3 = Thm 5.2,
Thm 5.7 = Thm 5.6). DP24 = Diamond–Posen, ePrint 2024/504. BCGM26 = ePrint 2025/2051 (CCC 2026).

## 0. Status of every step

| step | content | status |
|---|---|---|
| D1–D3 | the Cantor chain satisfies the three domain conditions | proved here (Lemma 1), elementary; DP24 §4 for the fold structure |
| fold | the additive fold, its decomposition, fold of a codeword, locality | proved here (Lemma 2); published as H24 §6.2 eq. (36)–(38) and DP24 Def. 4.6 / Lemma 4.9 |
| dict | Plonky3's convention: table encoding Enc(t), claims on t̃, fold Fold_T, select weights, stacked leaves | proved here (Lemma 2′) |
| MCA | line MCA up to Johnson for RS on any evaluation set, any characteristic | **published theorem**: BCGM26 Thm 5, the line case due to Haböck (ePrint 2025/2110) (Theorem 3) |
| list | Johnson list bound | classical (Thm 4) |
| L7 | ACFY25 Lemma 4.21 for the additive fold, in both conventions | proved here (Lemma 7, Lemma 7′) |
| T8 | ACFY25 Thm 4.20 | proved here (Thm 8), verbatim induction; not used by Thm 11 |
| L9 | ACFY25 Lemma 4.5 / 4.24 (OOD) | proved here (Lemma 9), domain-free |
| T11 | ACFY25 Thm 5.2 for the additive protocol as Plonky3 runs it | proved here (Thm 11) |
| O1–O6 | subfield descent, stacked leaves, stratified queries, ring switch over F ⊗ EF, per-term accounting, commit-time OOD | proved here (§6) |
| A | §2–§6 and Thm 11 over any alphabet GF(2^(2^e)) ⊆ EF with d₀ ≤ 2^e (the backend's GF(2^64) words) | proved here (Lemma A, §10.1) |
| O4″ | k weighted ring-switch claims under one r″ and one λ (the commitment OOD as a second claim) | proved here (Lemma O4″, §10.3) |
| FS | round-by-round soundness with grinding ⇒ per-site Fiat–Shamir bound | classical random-oracle model (assumption; the duplex reduction is not priced) |
| hash | Merkle trees fix the committed words (32-byte digests) | BCS16 compilation, Keccak-256 modeled as a random oracle: collision or inversion, about (Q² + Q)/2^256 (assumption, separate term; the extraction's form, the producers' queries for precommitments included: `binary-whir-backend.md` §3.2) |
| impl | the verifier computes the ring-switch weight, selectors and leaf transform as specified | implementation obligation (§6.4, §8), tested, not a theorem |
| — | **conjectures** | **none**. Nothing below uses capacity-regime or beyond-Johnson bounds, which are refuted for these domains |

## 1. Setting and notation

- F = GF(2^128) (committed alphabet), EF = GF(2^256) ⊃ F (every challenge). |EF| = 2^256: the transcript's draws are
  uniform 256-bit strings, which are uniform EF elements.
- **Cantor basis.** v₀ = 1, v_i² + v_i = v_(i−1) (i ≥ 1), v_i ∈ F for i < 128. V_d := span_GF(2)(v₀, …, v_(d−1)).
- q(x) := x² + x, a GF(2)-linear map F → F (and EF → EF) with kernel {0, 1}. q^(∘j) is its j-fold iterate.
- φ_μ(x) := (x, q(x), q^(∘2)(x), …, q^(∘(μ−1))(x)) ∈ EF^μ for x ∈ EF ("φ" when μ is clear).
- pow_μ(z) := (z, z², z⁴, …, z^(2^(μ−1))).
- Multilinear polynomials P ∈ EF[X₁, …, X_μ] (degree ≤ 1 in each variable). X₁ is the first variable folded.
- **Code.** RS_(d,μ) := {P∘φ_μ restricted to V_d : P multilinear}, for d > μ; length N = 2^d, rate ρ = 2^(μ−d),
  ρ₋ := (2^μ − 1)/2^d. For a codeword u we write û for its multilinear in ACFY25's convention, u = û∘φ (unique by
  Lemma 1(c)); §2–§4 use it. Plonky3 instead identifies u with a table τ_u, u = Enc(τ_u) = Σ_b τ_u(b)·X_b, and states
  claims about τ̃_u, the multilinear extension of τ_u; §5–§6 use that convention, through the dictionary Lemma 2′.
- **Blocks.** For 0 ≤ k ≤ d and z ∈ V_(d−k): Block_k(z) := {x ∈ V_d : q^(∘k)(x) = z}.
  Block distance Δ_k(f, g) := |{z : ∃x ∈ Block_k(z), f(x) ≠ g(x)}| / 2^(d−k); Δ₀ is the relative Hamming distance.
  List(C, f, δ) := {u ∈ C : Δ₀(f, u) ≤ δ}; Listb(C, k, f, δ) := {u ∈ C : Δ_k(f, u) ≤ δ}.
- **Regime.** δ := 1 − (1 + 1/20)·√ρ (Plonky3's η = √ρ/20), for every code of the protocol at its own rate.
- **CRS.** For a weight ŵ(Z, X) and target σ, CRS[d, μ, ŵ, σ] := {u ∈ RS_(d,μ) : Σ_(b∈{0,1}^μ) ŵ(û(b), b) = σ}
  (ACFY25 Def. 4.5–4.6). Every weight here has the form Z·w(X) with w multilinear.

## 2. The domain conditions and the additive fold

**Lemma 1 (Cantor chain).** For 1 ≤ μ < d ≤ 128:
(a) q(V_d) = V_(d−1), and q restricted to V_d is exactly 2-to-1 with fibers {x, x + 1};
(b) φ_μ(x) = (x, φ_(μ−1)(q(x))) as an identity of polynomial maps (**D1**), and (a) is **D2**;
(c) the polynomials X_b(x) := Π_j (q^(∘j)(x))^(b_j), b ∈ {0,1}^μ, have degree exactly Σ_j b_j 2^j, so
P ↦ P∘φ_μ is an EF-linear bijection from multilinears onto EF[x]_(<2^μ) (**D3**), and RS_(d,μ) is the Reed–Solomon
code of dimension 2^μ on V_d.

*Proof.* (a) q is GF(2)-linear, q(v₀) = 0 and q(v_i) = v_(i−1) for i ≥ 1, so q(V_d) = span(v₀, …, v_(d−2)) = V_(d−1);
its kernel on V_d is {0, 1} = {0, v₀}, so fibers are cosets {x, x + 1}. (b) is the definition of φ. (c) q^(∘j) has
degree 2^j and leading coefficient 1, so X_b has degree Σ_j b_j 2^j; these degrees are the distinct integers
0, …, 2^μ − 1, so {X_b} is a basis of EF[x]_(<2^μ). Since 2^μ < 2^d = |V_d|, a polynomial of degree < 2^μ is determined
by its values on V_d. ∎

The X_b are the Lin–Chung–Han novel basis for the Cantor basis (W_j = q^(∘j) are its normalized subspace polynomials,
W_j(v_j) = 1), and φ is exactly the coordinate vector Plonky3's `BinaryWhirDomain::query_point` computes
(`value = value.square() + value`, binary-pcs/src/whir/domain.rs @ 0d803737). The multiplicative instance of ACFY25
has q(x) = x², φ = pow and fibers {x, −x}; Lemma 1 is the only place the two differ.

**Lemma 2 (additive fold).** Let f: V_d → EF. For y ∈ V_(d−1) with fiber {x, x + 1} put

  B_f(y) := f(x) + f(x + 1),   A_f(y) := (x + 1)·f(x) + x·f(x + 1),   Fold(f, α) := A_f + α·B_f  (α ∈ EF).

(a) A_f, B_f do not depend on the choice of x in the fiber, and f(x) = A_f(q(x)) + x·B_f(q(x)) for all x ∈ V_d; the map
(f(x), f(x + 1)) ↦ (A_f(y), B_f(y)) is invertible (determinant (x + 1) − x = 1).
(b) If f = P∘φ_μ with P = P₀(X₂, …) + X₁·P₁(X₂, …), then A_f = P₀∘φ_(μ−1), B_f = P₁∘φ_(μ−1) on V_(d−1), and
Fold(f, α) = P(α, ·)∘φ_(μ−1): **the fold of a codeword of RS_(d,μ) is the codeword of the partially evaluated
multilinear in RS_(d−1,μ−1).**
(c) (locality) If f = g on a fiber {x, x + 1}, then Fold(f, α) = Fold(g, α) at q(x), for every α.
(d) For α = (α₁, …, α_k), Fold(f, α) := Fold(…Fold(f, α₁)…, α_k) on V_(d−k) satisfies Fold(P∘φ, α) = P(α, ·)∘φ, and
its value at z depends only on f restricted to Block_k(z).

*Proof.* (a) Swapping x ↔ x + 1 maps B to itself and A to x·f(x + 1) + (x + 1)·f(x), the same. In characteristic 2,
A + x·B = (x + 1 + x)f(x) + (x + x)f(x + 1) = f(x), and A + (x + 1)B = f(x + 1). (b) By D1, f(x) = P(x, φ_(μ−1)(q(x)))
= P₀(φ_(μ−1)(q(x))) + x·P₁(φ_(μ−1)(q(x))), so (P₀∘φ, P₁∘φ) at y = q(x) solves the 2×2 system of (a), whose solution is
unique. Then Fold(f, α) = (P₀ + α P₁)∘φ = P(α, ·)∘φ. (c) A_f(y), B_f(y) are functions of f(x), f(x + 1). (d) Induction
on k with (b) and (c); Block_k(z) is the union of the fibers over Block_(k−1)(z) ⊆ V_(d−1). ∎

*Other fold conventions.* Lemma 2 is ACFY25's convention (codeword û∘φ, fold A_f + αB_f, in-domain points read
as û(φ(z))). Plonky3 runs a different one, and changing only the fold pair is not enough: the in-domain weights change
too. Lemma 2′ below is the dictionary; §5 is stated in Plonky3's convention through it. DP24
Def. 4.6 folds by (1 − r, r)·[[x₁, −x₀], [−1, 1]]·(f(x₀), f(x₁)) = (1 − r)A_f + rB_f = A_f + r(A_f + B_f)
(x₁ − x₀ = 1, characteristic 2), which is Plonky3's Fold_T. DP24 Lemma 4.9 (iterated fold = invertible butterfly per
fiber) is Lemma 2(a)+(d); ArkLib checks it as `Binius.BinaryBasefold.iteratedFold_eq_matrix_form`, and the
fold-of-codeword property as `fold_mem_code`.

*Published counterpart.* H24 §6.2 (Haböck, ePrint 2024/1571, current revision, eq. (36)–(38)) sets up exactly this
structure for additive FFTs: a chain of F2-linear quadratic projections π_i(x) = x(x − b_i), twiddles t_i(X) = X
(normalized so that t_i(x + b_(i+1)) = t_i(x) + 1), the basis b_(n,i) = Π_k (t_k∘π_k∘…∘π₁)^(i_k), the decomposition
f_i(x) = f_(i,0)(π_(i+1)(x)) + t_i(x)·f_(i,1)(π_(i+1)(x)) (37) and its butterfly (38). With b_i = 1 this is the Cantor
chain and Lemma 2(a). H24 then states that its Basefold analysis (Thm 1) "holds verbatim" in this setting because its
subcode correlated-agreement theorems hold in arbitrary characteristic.

**Lemma 2′ (Plonky3's convention).** For a table t: {0,1}^μ → EF let Enc(t) := Σ_b t(b)·X_b on V_d (X_b of
Lemma 1(c)), and let t̃ be the multilinear extension of t (t̃ = t on {0,1}^μ). Put
Fold_T(f, α) := (1 + α)·A_f + α·B_f = A_f + α(A_f + B_f) and sel(y, X) := Π_j (1 + X_j(y_j + 1)).
(a) t ↦ Enc(t) is an EF-linear bijection onto RS_(d,μ) (as polynomials: the novel basis {X_b} is triangular in the
monomials, with GF(2) coefficients); Enc(t) is F-valued on V_d
iff t is F-valued.
(b) A_Enc(t) = Enc(t(0, ·)) and B_Enc(t) = Enc(t(1, ·)) on V_(d−1). Hence Fold_T(Enc(t), α) = Enc(t̃(α, ·)), the
encoding of the table of t̃(α, ·) on {0,1}^(μ−1).
(c) For every z ∈ EF, Enc(t)(z) = Σ_b t(b)·sel(φ(z), b), and sel(φ(z), X) is multilinear in X.
(d) For k ≤ μ, write c_b := Enc_(V_(d−k))(t(b, ·)) for b ∈ {0,1}^k (the stacked columns). Then
Enc_(V_d)(t)(x) = Σ_b sel(φ_k(x), b)·c_b(q^(∘k)(x)). For arbitrary committed columns c_b define the stack's function
f(x) := Σ_b sel(φ_k(x), b)·c_b(q^(∘k)(x)) (= Enc(t) when every column is honest). The leaf fold Σ_b eq(α, b)·c_b(y)
equals Fold_T^k(f, α)(y), and the map from the leaf (c_b(y))_b to f on Block_k(y) is invertible.

*Proof.* (a) Lemma 1(c); each X_b lies in GF(2)[x] and the X_b are triangular in degree. If t is F-valued, Enc(t) has
F coefficients and V_d ⊂ F; conversely the interpolant of F-values on |V_d| > 2^μ points of F has F coefficients, and
the GF(2)-triangular change of basis keeps them in F. (b) By D1, W_(j+1) = W_j∘q (W_j = q^(∘j)), so
X_(b₁,b′)(x) = x^(b₁)·X′_(b′)(q(x)), where b₁ is the bit paired with W₀ = x. Hence
Enc(t)(x) = Enc(t(0, ·))(q(x)) + x·Enc(t(1, ·))(q(x)), and the uniqueness in Lemma 2(a) identifies A and B. Then
(1 + α)A + αB = Enc((1 + α)t(0, ·) + αt(1, ·)) = Enc(t̃(α, ·)) by linearity, since 1 − α = 1 + α.
(c) X_b(z) = Π_j φ_j(z)^(b_j) = sel(φ(z), b) for b ∈ {0,1}^μ.
(d) One step of Fold_T at α₁ maps Σ_b sel(φ_k(x), b)·c_b(q^(∘k)(x)) to
Σ_(b′) sel(φ_(k−1)(y), b′)·((1 + α₁)c_(0b′) + α₁c_(1b′))(q^(∘(k−1))(y)), by the split of (b) (D1) and the uniqueness in
Lemma 2(a); k steps give Σ_b eq(α, b)·c_b, the leaf fold. Invertibility: Σ_b sel(φ_k(x), b)·c_b(y) is a polynomial of
degree < 2^k in x with novel-basis coefficients (c_b(y))_b, and Block_k(y) has 2^k distinct points. ∎

Plonky3 @ 0d803737 runs exactly this: it commits the sumcheck table itself (`commit_extension(…,
sumcheck_prover.evals_view(), …)`, encoded as the coefficient matrix by `encode_extension_batch_padded`), states every
claim over the table (`Basis::Evaluation`), folds a leaf as an evaluation-form multilinear (`Poly::eval_base`), weights
an in-domain point by a `SelectStatement` (select(X, Y) = Π_i (X_i·Y_i + 1 − Y_i) with X = `query_point`(z) = φ(z) and
Y the table's coordinates, so select(φ(z), b) = sel(φ(z), b) on {0,1}^μ), and
answers OOD points with t̃(pow(z)) (`expand_from_univariate`, an `EqStatement`). Under its `VariableOrder::Suffix`, the
variable paired with W₀ = x is the last one in its indexing; that is a relabelling.


## 3. The proven inputs

**Mutual correlated agreement (MCA, ACFY25 Def. 4.9, ℓ = 2).** The generator (1, α) has MCA for a code C ⊆ EF^N at
distance δ with error err* if for all f₀, f₁: Pr_α[∃W, |W| ≥ (1 − δ)N, ∃v ∈ C: v = f₀ + αf₁ on W, but f₀ or f₁ agrees
with no codeword on all of W] ≤ err*.

**Theorem 3 (line MCA up to Johnson; BCGM26 Thm 5).** Let C = RS[E, D, K] be the Reed–Solomon code of dimension K on
any evaluation set D ⊆ E (N = |D|, ρ = K/N) over any finite field E, of any characteristic. For every m ≥ 3 and every
δ ≤ 1 − (1 + 1/(2m))·√ρ, the line generator (1, α) has MCA at distance δ with error

  err* ≤ (m + ½)^7·N²/(3ρ^(3/2)·|E|).

- BCGM26 Theorem 5 states it for polynomial generators (error Σ d_i/|E|); the explicit (m + ½)^7·d·N²/(3ρ^(3/2)) count
  is in its proof overview, and the full proof is ePrint 2025/2051. BCGM26 attributes the line case to Haböck,
  ePrint 2025/2110 (distance 1 − (1 + 1/(2m))√ρ, error O(m^7 N²/ρ^(3/2))/|E|). There is no characteristic hypothesis,
  and D is arbitrary.
- **Our regime.** δ = 1 − 1.05√ρ = 1 − (1 + 1/(2m))√ρ with m = 10, so every m ≥ 10 applies. **Every fold is priced with
  m = 20**: BCGM26's distance condition δ ≤ 1 − (1 + 1/(2m))√ρ holds at m = 20 (1.025√ρ ≤ 1.05√ρ), and m = 20 gives
  the larger count. (BCHKS25 states its parameter with ρ₋ = (K − 1)/N, ⌈√ρ₋/η⌉, which can be smaller, e.g. 9 for the
  last fold at 2^16 carriers; it is not what the fold sites use.) E = EF, |E| = 2^256. The theorem is applied over EF to F- or EF-valued words on V_d ⊂ F ⊂ EF.
- Sharper counts give the same conclusion with more margin and are **not relied on**: DKT26 (ePrint 2026/2056)
  Thm 5.12's (8/3)·N·(m + ½)³/(ρ₋·|E|), with ρ₋ := (K − 1)/N, and BCHKS25 (ePrint 2025/2055) Thm 1.5 / 4.6. BCIKS20
  Thm 5.1 proves the same count for correlated agreement in any characteristic.

**Theorem 4 (Johnson list bound).** For an [N, K] code with K > 1 (the simplified bound below divides by √ρ₋, which
is 0 for K = 1; a constant code has at most ⌊N/⌈(1 − δ)N⌉⌋ members in the list, and no site of the protocol is on
one) of relative distance Δ_C = (N − K + 1)/N and
1 − δ > √(1 − Δ_C) = √ρ₋: |List(C, f, δ)| ≤ Δ_C/((1 − δ)² − ρ₋) ≤ 1/(2√ρ₋·η_A), where 1 − δ = √ρ₋ + η_A (Johnson;
Guruswami–Rudra–Sudan; Puškin Cor. 3.11 / Thm 3.19). We write ℓ(C) := ⌊1/(2√ρ₋·η_A)⌋ (≈ 10/ρ) and use this bound
throughout. It is conservative: the same counting argument gives (a − ρ₋)/(a² − ρ₋), a = 1 − δ, which is 10 instead of
39 at ρ = 1/4, 31 instead of 159 at 2^-4 and 908 instead of 81 167 at 2^-13; every list-dependent site clears 128 bits
with the weaker bound, so nothing is gained by switching. By ACFY25 Claim 4.19 (Puškin Prop. 3.39, whose proof only
counts blocks of size 2^k, true here by Lemma 1(a)), |Listb(C, k, f, δ)| ≤ |List(C, f, δ)| ≤ ℓ(C).

## 4. ACFY25's folding and OOD lemmas for the additive fold

Fix d > μ ≥ 1, C := RS_(d,μ), C′ := RS_(d−1,μ−1) (same rate ρ), δ = 1 − 1.05√ρ, err* := the Theorem 3 bound for C′.

**Lemma 7 (= ACFY25 Lemma 4.21; Puškin Lemma 3.40).** For every f: V_d → EF and 1 ≤ k ≤ μ,
Pr_(α←EF)[Fold(Listb(C, k, f, δ), α) ≠ Listb(C′, k − 1, Fold(f, α), δ)] ≤ err*.

*Proof.* (⊆, every α.) Let u ∈ Listb(C, k, f, δ) and Z := {z ∈ V_(d−k) : f = u on Block_k(z)}, so |Z| ≥ (1 − δ)2^(d−k).
For z ∈ Z, Block_k(z) is the union of the fibers {x, x + 1} over the points y of the (k−1)-block of z in V_(d−1)
(Lemma 1(a): q^(∘k)(x) = q^(∘(k−1))(q(x))). By Lemma 2(c), Fold(f, α) = Fold(u, α) on that (k−1)-block, so
Δ_(k−1)(Fold(f, α), Fold(u, α)) ≤ δ; and Fold(u, α) ∈ C′ by Lemma 2(b).

(⊇, except with probability err*.) Write f₀ := A_f, f₁ := B_f, so Fold(f, α) = f₀ + αf₁ (Lemma 2). Fix α outside the
exceptional set of MCA for C′ applied to (f₀, f₁) (Theorem 3; probability ≤ err*). Let
v ∈ Listb(C′, k − 1, Fold(f, α), δ), Z := {z ∈ V_(d−k) : v = Fold(f, α) on the (k−1)-block of z}, W := union of
those blocks. Then |W| = 2^(k−1)|Z| ≥ (1 − δ)2^(d−1) and v = f₀ + αf₁ on W, so by MCA there are u₀, u₁ ∈ C′ with u₀ = f₀
and u₁ = f₁ on W. Let P := û₀(X₂, …) + X₁·û₁(X₂, …) and u := P∘φ_μ ∈ C. For every x ∈ V_d with q(x) ∈ W, D1 gives
u(x) = û₀(φ(q(x))) + x·û₁(φ(q(x))) = f₀(q(x)) + x·f₁(q(x)) = f(x) (Lemma 2(a)). The set {x : q(x) ∈ W} is the union of
Block_k(z), z ∈ Z, so u ∈ Listb(C, k, f, δ). By Lemma 2(b), Fold(u, α) = u₀ + αu₁, which equals v on W. Since
|W| ≥ (1 − δ)2^(d−1) = 1.05√ρ·2^(d−1) > ρ·2^(d−1) = 2^(μ−1), and two codewords of C′ agreeing on more than 2^(μ−1) − 1
points are equal, v = Fold(u, α). ∎

The proof is ACFY25's with (x, −x) → (x, x + 1), ((f(x) + f(−x))/2, (f(x) − f(−x))/(2x)) → (A_f, B_f) and pow → φ.
It uses MCA for C′ only, as in Puškin's corrected statement.

**Lemma 7′ (Lemma 7 for Plonky3's fold).** Lemma 7 holds with Fold_T (Lemma 2′) in place of Fold.

*Proof.* (⊆) Fold_T(f, α)(y) depends only on f on the fiber of y (it is (1 + α)A_f + αB_f), and
Fold_T(u, α) ∈ C′ by Lemma 2′(b). (⊇) Fold_T(f, α) = g₀ + αg₁ with (g₀, g₁) := (A_f, A_f + B_f). Apply MCA for C′ to
(g₀, g₁) and get u₀, u₁ ∈ C′ agreeing with g₀, g₁ on W. Let u ∈ C be the codeword with A_u = u₀ and B_u = u₀ + u₁
(u := Enc(t) with t(0, ·), t(1, ·) the tables of u₀ and u₀ + u₁, Lemma 2′(b)). For x with q(x) ∈ W,
u(x) = A_u(q(x)) + x·B_u(q(x)) = g₀ + x(g₀ + g₁) = A_f(q(x)) + x·B_f(q(x)) = f(x), so u ∈ Listb(C, k, f, δ); and
Fold_T(u, α) = A_u + α(A_u + B_u) = u₀ + αu₁ = v on W, hence v = Fold_T(u, α) by the same uniqueness. ∎

**Theorem 8 (= ACFY25 Thm 4.20; Puškin Thm 3.41).** Let C^(i) := RS_(d−i, μ−i). For f: V_d → EF and 1 ≤ k ≤ μ,
Pr_(α←EF^k)[Fold(Listb(C, k, f, δ), α) ≠ List(C^(k), Fold(f, α), δ)] ≤ Σ_(i=1..k) err*(C^(i)).

*Proof.* Call (α₁, …, α_i) good if Fold(Listb(C, k, f, δ), (α₁..α_i)) = Listb(C^(i), k − i, Fold(f, (α₁..α_i)), δ).
The empty prefix is good. If (α₁..α_(i−1)) is good, Lemma 7 applied to C^(i−1), the function Fold(f, (α₁..α_(i−1)))
and k − i + 1 makes (α₁..α_i) good except with probability err*(C^(i)), by the chain of equalities of Puškin's proof
(definition of the iterated fold, goodness, Lemma 7). A union bound over i, and Listb(·, 0, ·) = List, end the proof. ∎

Thm 11 does not use Thm 8: it applies Lemma 7′ with k = 1 once per fold challenge, with block list ⊆ Hamming list
(Prop. 3.39). Thm 8 is kept for completeness; with Fold_T it holds by the same induction on Lemma 7′.

**Lemma 9 (= ACFY25 Lemma 4.24 + 4.5; Puškin Lemma 3.42–3.43), s = 1.** For f: V_d → EF with |List(C, f, δ)| ≤ ℓ:
Pr_(z←EF)[∃u ≠ u′ ∈ List(C, f, δ) : û(pow_μ(z)) = û′(pow_μ(z))] ≤ C(ℓ, 2)·(2^μ − 1)/|EF|. Equivalently, except with
that probability, for every y at most one list member satisfies the constraint û(pow(z)) = y, i.e. the CRS with
weight Z·eq(pow(z), X) and target y has at most one δ-close codeword.

*Proof.* u ≠ u′ gives û ≠ û′ (Lemma 1(c)). If û − û′ = Σ_b c_b X^b (monomial form, not all c_b zero), then
(û − û′)(pow(z)) = Σ_b c_b z^(Σ_j b_j 2^j) is a nonzero univariate polynomial of degree ≤ 2^μ − 1 (distinct exponents),
with at most 2^μ − 1 roots. Union bound over C(ℓ, 2) pairs. The equivalence is ACFY25 Lemma 4.24, whose proof uses only
Σ_b û(b)eq(r, b) = û(r). ∎

This is domain-free: it uses pow, not φ, exactly as Plonky3 samples OOD points (`Point::expand_from_univariate`).
Sampling φ(z), or a uniform point of EF^μ (error μ/|EF| per pair), would serve as well. In Plonky3's convention the OOD
answer is τ̃_u(pow(z)) for u = Enc(τ_u); the lemma holds verbatim with τ̃_u in place of û, since distinct codewords
have distinct tables (Lemma 2′(a)) and t̃ ↦ t̃∘pow is injective (Kronecker substitution).
## 5. The protocol and its round-by-round soundness

### 5.1 The protocol (Plonky3's binary WHIR with the deferred ring switch, GF(2^128) words)

Stated in Plonky3's convention (Lemma 2′): a committed oracle is the encoding Enc(t) of a table t, every claim is
about t̃, folds are Fold_T, in-domain points are weighted by sel(φ(z), ·), OOD points by eq(pow(z), ·). For a weight
ŵ(Z, X) = Z·w(X) with w multilinear, the CRS constraint of Enc(t) is Σ_b ŵ(t̃(b), b) = Σ_b w(b)·t(b) = σ.

Parameters: μ₀ variables, R₀ = log₂(1/ρ₀), fold schedule (k₀, k₁, …, k_(M−1)), final m_M ≤ 6 variables, domains
L₀ = V_(μ₀+R₀) and L_i = V_(d_i) with d_i := μ_i + R_i ≤ d_(i−1) − 1 (Plonky3: d₁ = d₀ − 3, then −1 per round),
μ_i := μ₀ − Σ_(j<i) k_j, query counts t_i, PoW bits g_i, all pinned (§8.3).

0. *Commit.* P sends the root of f₀ = Enc(τ₀), τ₀ the table of 2^(μ₀) packed GF(2^128) carriers, as stacked leaves
   (Lemma 2′(d)). **Commit-time OOD (O6):** V draws z₀ ∈ EF; P sends y₀ = τ̃₀(pow(z₀)). The frontend then runs, ending
   with one bit claim G~(r) = v.
1. *Ring switch (O4).* P sends ŝ ∈ F ⊗ EF; V checks its column relation and draws r″ ∈ EF^8; the claim becomes
   Σ_w τ₀(w)·A(w) = s₀ with A determined by (r, r″): a claim about the packed words.
2. *Initial batching.* Exactly **c = 2 claims**: the commitment OOD and the ring-switch claim. V draws λ
   and the two are combined under powers of λ: ŵ₀ = Z·(eq(pow(z₀), X) + λ·A(X)), σ₀ = y₀ + λ·s₀. (Plonky3's layout
   batches every recorded claim under powers of its batching challenge, and the ring-switch weight, passed as the
   `InitialWeightCheck` of `BooleanWhirPcs::verify_weighted_deferred`, takes the power after all of them; which claim
   carries λ does not change the bound.) A second opening claim or a second OOD sample makes c = 3 and changes the
   batching row of §7.
3. *Initial sumcheck.* For s = 1..k₀: P sends h_(0,s) (degree ≤ 2; Plonky3 sends h(0), h(∞) and derives h(1)), V draws
   α_(0,s) ∈ EF.
4. *Rounds* i = 1..M−1: P sends the root of f_i = Enc(τ_i): L_i → EF (stacked leaves), honestly
   τ_i = τ̃_(i−1)(α_(i−1), ·); V draws z_(i,0) ∈ EF, P sends y_(i,0) = τ̃_i(pow(z_(i,0))); P grinds g_i bits; V draws t_i
   stratified indices (O3) of q^(∘k_(i−1))(L_(i−1)) = V_(d_(i−1) − k_(i−1)), opens the leaves of f_(i−1) over them and
   computes g_(i−1)(z_(i,j)) := Σ_b eq(α_(i−1), b)·c_b(z_(i,j)) = Fold_T^(k_(i−1))(f_(i−1), α_(i−1))(z_(i,j))
   (Lemma 2′(d)); V draws γ_i; the weight becomes ŵ_i = ŵ_(i−1)(·, α_(i−1), ·) + γ_i·Z·eq(pow(z_(i,0)), X)
   + Σ_(j=1..t_i) γ_i^(j+1)·Z·sel(φ(z_(i,j)), X) and the target σ_i = σ_(i−1) + γ_i·y_(i,0)
   + Σ_(j=1..t_i) γ_i^(j+1)·g_(i−1)(z_(i,j)) (σ_(i−1) the carried claim after round i − 1's folds); then k_i sumcheck
   rounds with α_(i,s) ∈ EF.
5. *Final.* P sends the table τ_M (m_M variables) in the clear; P grinds; V draws t_M stratified indices r_j of
   V_(d_(M−1) − k_(M−1)) and checks Σ_b τ_M(b)·sel(φ(r_j), b) = g_(M−1)(r_j); then m_M final sumcheck rounds on the
   explicit τ_M and the final check claimed = w(ρ)·τ̃_M(ρ), with w the multilinear part of the carried weight
   ŵ = Z·w (equivalently ŵ(τ̃_M(ρ), ρ)).

Against ACFY25 Construction 5.1 the differences are: smooth domains → Cantor subspaces; the codeword/claim convention
(Enc and t̃, Lemma 2′) with Fold_T and in-domain weights sel(φ(z), ·) instead of eq(pow(z), ·); the commit-time OOD
and the ring switch in front (O4, O6); the shift message split into two transcript draws (indices after PoW, then γ);
stratified indices (O3); the final sumcheck on τ_M; stacked leaves (O2); and the alphabet split F/EF (O1).

### 5.2 Theorem 11 (= ACFY25 Thm 5.2 for the additive protocol)

Let ℓ_(i,s) := ℓ(RS_(d_i − s, μ_i − s)) (Theorem 4), err*_(i,s) := the Theorem 3 bound for RS_(d_i − s, μ_i − s) over
EF, and δ_i := 1 − 1.05√ρ_i. Steps 2–5 form an IOPP for the claims of step 2 (each one separately: the combined
weight ŵ₀ depends on λ, which the protocol draws): perfectly complete when f₀ is an encoding Enc(t) whose t satisfies
every claim, and round-by-round sound when no member of List(RS_(d₀,μ₀), f₀, δ₀) satisfies them all (a word that is
only δ₀-close to such an encoding is promised neither), with round-by-round soundness errors

| verifier message | error |
|---|---|
| λ (batching, c = 2) | ε_batch ≤ ℓ_(0,0)·(c − 1)/\|EF\| = ℓ_(0,0)/\|EF\| |
| α_(0,s), s = 1..k₀ | ε_fold(0,s) ≤ 2ℓ_(0,s−1)/\|EF\| + err*_(0,s) |
| z_(i,0) (OOD of f_i) | ε_out(i) ≤ C(ℓ_(i,0), 2)·(2^(μ_i) − 1)/\|EF\| |
| query indices of round i | ε_query(i) ≤ (1 − δ_(i−1))^(t_i) |
| γ_i | ε_comb(i) ≤ ℓ_(i,0)·(t_i + 1)/\|EF\| |
| α_(i,s), s = 1..k_i | ε_fold(i,s) ≤ 2ℓ_(i,s−1)/\|EF\| + err*_(i,s) |
| final indices | ε_fin ≤ (1 − δ_(M−1))^(t_M) |
| final sumcheck rounds j = 1..m_M | ε_fsc(j) ≤ 2/\|EF\| |

These are ACFY25's terms with three refinements, all sound: the sumcheck degree is 2 (weights Z·w(X), w multilinear;
sel and eq are multilinear), so two distinct round polynomials agree on ≤ 2 points instead of ACFY's looser d*; the OOD
term counts pairs and the exact degree 2^μ − 1; and the shift error is split into its two draws.

*Proof.* We use Puškin's state function (§5.4.2) with three edits, and check each case. For a codeword u of a code of
the protocol we write τ_u for its table (u = Enc(τ_u), Lemma 2′(a)).

- **State.** Rejection is absorbing: once a check of the verifier has failed on the transcript, State = 0 from then
  on. Initially State = 1 iff some u ∈ List(RS_(d₀,μ₀), f₀, δ₀) satisfies every step-2 constraint; after λ, iff some
  list member satisfies the combined constraint ŵ₀ with target σ₀. After
  α_(i,s): State = 1 iff the transcript is sumcheck-valid and some member of List(RS_(d_i−s, μ_i−s), f_(i,s), δ_i)
  satisfies the folded constraint, where f_(i,s) := Fold_T(f_i, (α_(i,1..s))). After z_(i,0): State = 1 iff the
  previous condition holds again, or two members of List(RS_(d_i,μ_i), f_i, δ_i) have τ̃_u(pow(z_(i,0))) equal.
  **Edit 1 (split shift).** After the indices: State = 1 iff some u ∈ List(RS_(d_i,μ_i), f_i, δ_i) satisfies
  τ̃_u(pow(z_(i,0))) = y_(i,0), the carried constraint Σ_b ŵ_(i−1,k)(τ̃_u(b), b) = σ_(i−1,k), and
  Σ_b τ_u(b)·sel(φ(z_(i,j)), b) = g_(i−1)(z_(i,j)) for all j; after γ_i: State = 1 iff some list member satisfies the
  combined constraint ŵ_i (and sumcheck-valid). Only oracle answers (the opened leaves) lie between the indices and γ_i,
  and the PoW nonce is a prover message before the indices, so the intermediate state is admissible.
  **Edit 2 (final).** After the final indices: State = 1 iff all final query checks hold and τ_M satisfies the carried
  constraint; after each final sumcheck round: the usual sumcheck state for the explicit τ_M (0 if a final query check
  failed, by the absorbing rule). **Edit 3 (convention and
  domain).** Puškin's f̂ becomes τ̃_u, Fold becomes Fold_T (Lemma 7′), and an in-domain value f̂(pow(z)) becomes
  Σ_b t(b)·sel(φ(z), b) = Enc(t)(z) (Lemma 2′(c)); OOD points stay pow(z).
- **Folds (i, s).** If State = 0 and the transcript is sumcheck-valid, no member of the list of f_(i,s−1) satisfies the
  constraint. By Lemma 7′ with k = 1 (on RS_(d_i−s+1, μ_i−s+1)), except with probability err*_(i,s) the list of the
  fold is the fold of the 1-block list, whose size is ≤ ℓ_(i,s−1) (Theorem 4). For each such u, which fails the
  constraint, the polynomial X ↦ Σ_b ŵ(τ̃_u(…, X, b), …, X, b) differs from the prover's h_(i,s) (Puškin Prop. 5.4 /
  ACFY25 Claim 5.3; with Plonky3's message format h(0) + h(1) = C holds by construction, so h_u ≠ h); both have degree
  ≤ 2, so they agree at α_(i,s) with probability ≤ 2/|EF|; otherwise Fold_T(u, α) = Enc(τ̃_u(α, ·)) (Lemma 2′(b)) fails
  the folded constraint. Union bound. The domain enters only through Lemma 7′.
- **OOD (i).** The state can flip only if two list members of f_i agree at pow(z_(i,0)): Lemma 9 (table form).
- **Query indices (i).** State = 0 before them means: at most one u ∈ List(f_i) is consistent with y_(i,0), and no
  member of the list of g_(i−1) on V_(d_(i−1) − k_(i−1)) satisfies the carried constraint (or the transcript is not
  sumcheck-valid, which persists). If no u is consistent, or u fails the carried constraint, the new state is 0.
  Otherwise x ↦ Σ_b τ_u(b)·sel(φ(x), b) = Enc(τ_u)(x) restricted to V_(d_(i−1) − k_(i−1)) is a codeword of
  RS_(d_(i−1) − k_(i−1), μ_i) (Lemma 2′(a),(c)) that satisfies the carried constraint, hence δ_(i−1)-far from g_(i−1).
  The set of disagreeing indices has density > δ_(i−1) and is fixed before the draw (f_(i−1)'s root, α_(i−1), u,
  z_(i,0) are fixed before the nonce), so all t_i stratified indices miss it with probability ≤ (1 − δ_(i−1))^(t_i) (O3).
- **γ_i.** If no list member satisfies all t_i + 2 constraints, then for each member the combined target minus the
  combined sum is a nonzero polynomial in γ_i of degree ≤ t_i + 1 (constant term the carried claim, γ^1 the OOD,
  γ^(j+1) the queries; Plonky3's `Constraint::new_with_existing_claim`), so it vanishes with probability
  ≤ (t_i + 1)/|EF|; union over ≤ ℓ_(i,0) members (ACFY25 Claim 5.4).
- **Final indices.** State = 0 before them: no member of the list of g_(M−1) satisfies the carried constraint. If
  Enc(τ_M) on V_(d_(M−1) − k_(M−1)) (a codeword, Lemma 2′(a)) is δ-close to g_(M−1), τ_M fails the carried constraint
  and the state stays 0; if it is δ-far, all t_M indices agree with probability ≤ (1 − δ_(M−1))^(t_M).
- **Final sumcheck.** A false claim about an explicit table τ_M and a known weight: each round's polynomials have
  degree ≤ 2, error 2/|EF| per round; the verifier's last check computes w(ρ)·τ̃_M(ρ) itself.
- **Batching λ.** For each list member, two constraints of which at least one fails give a nonzero polynomial of
  degree c − 1 = 1 in λ; union over ℓ_(0,0) members. This per-list-member charge is the correct statement for the
  proximity relation; Puškin's Thm 5.7 (his correction of ACFY25 Thm 5.6) uses an exact-membership state function and
  has no list factor, so it is the per-member step only.
- **Decision.** As in Puškin: with State = 0 at the end, a verifier check fails. ∎

So the theorem's proof is ACFY25's (as corrected by Puškin), with the domain and convention used only through
Lemma 7′ (folds), Lemma 2′(a),(c) (the in-domain values of a list member form a codeword of the folded domain) and
Lemma 9 (OOD); the rest is untouched.
## 6. Plonky3's six obligations

### O1. GF(2^128) words, GF(2^256) challenges: subfield descent

**Lemma O1.** Let f: V_d → F (d ≤ 128) and u ∈ RS_(d,μ) over EF with |Agr(f, u)| ≥ 2^μ. Then u has coefficients in F,
and its table τ_u (u = Enc(τ_u)) is F-valued. In particular every member of List(RS_(d,μ), f, δ) at δ = 1 − 1.05√ρ has
an F-valued table, and so does every MCA pair (u₀, u₁) of an F-valued pair (f₀, f₁).

*Proof.* Let σ be the generator of Gal(EF/F) (x ↦ x^(2^128)) and σ(u) the polynomial with conjugated coefficients.
V_d ⊂ F is fixed by σ, so σ(u)(x) = σ(u(x)), which equals σ(f(x)) = f(x) wherever u(x) = f(x). Then u − σ(u), of degree
< 2^μ, vanishes on Agr(f, u), which has ≥ 2^μ points, so u = σ(u) and u's coefficients lie in F; the table is F-valued
by Lemma 2′(a). In our regime |Agr| ≥ 1.05√ρ·2^d > ρ·2^d = 2^μ. ∎

Use: the theorems of §3–§5 are applied over EF (|EF| = 2^256) to F-valued f₀ on V_d ⊂ F ⊂ EF. The member u singled
out by the commit-time OOD has an F-valued table of packed words, so its entries decompose into bits (O4 needs this).
Flock's audit states the same argument ("subfield descent"); ArkLib's `ReedSolomon.HasExactCorrelatedPair.descend` is
the case z ∈ F.

### O2. Stacked Merkle leaves

Plonky3 commits f₀ as the stack (c_b)_(b∈{0,1}^k): leaf y ∈ V_(d−k) holds (c_b(y))_b, each column b = the encoding of
t(b, ·) on V_(d−k); it opens a leaf per query and folds it as an evaluation-form multilinear, Σ_b eq(α, b)·c_b(y).

**Lemma O2.** This is Lemma 2′(d): the stack's function f(x) = Σ_b sel(φ_k(x), b)·c_b(q^(∘k)(x)) is uniquely determined
by the committed columns and equals Enc(t) when they are honest; the leaf map (c_b(y))_b ↦ f|_(Block_k(y)) is
invertible; and the leaf fold equals Fold_T^k(f, α)(y). Hence (i) committing the stack is committing a unique
f: V_d → EF (or F); (ii) f's k-block distance to a codeword equals the leaf (row) distance of the stacks; (iii) the
verifier's leaf fold is the fold Thm 11 analyses. So Thm 11 applies to the committed stack. (DP24 Lemma 4.9 and
eq. (41)–(42) state the same structure; ArkLib proves it as `preTensorCombine_apply_eq_iteratedFold` and
`mem_fiberwiseDisagreementSet_iff_getSymbol_preTensorCombine_ne`, Soundness/Lift.lean.) ∎

### O3. Stratified queries

Plonky3 (`whir/src/transcript/mod.rs`, `assemble_query_indices`) writes t = Σ_j 2^(c_j) and, for each summand, draws one
uniform index in each of the 2^(c_j) equal strata (top c_j index bits fixed). A saturated phase (t ≥ domain size)
opens every position (error 0). Index draws are uniform (rejection-sampled bits; with the transcript's draws, power-of-two domains need no
rejection).

**Lemma O3.** For a set B of density β fixed before the draw, Pr[no index in B] ≤ (1 − β)^t.

*Proof.* For one summand with stratum densities β_s (mean β), the misses are independent: Π_s(1 − β_s) ≤ (1 − β)^(2^c)
by AM–GM. Summands are independent; multiply. ∎ (Plonky3 PR #2198's review gives the same argument and a brute-force
check.)

### O4. The deferred bit ring switch over F ⊗ EF

Let G: {0,1}^7 × {0,1}^μ → GF(2) be the bits, β_v (v ∈ {0,1}^7) the GF(2)-basis of F used for packing,
t(w) := Σ_v G(v, w)β_v ∈ F, and the claim G~(r_v, r_w) = s with (r_v, r_w) ∈ EF^7 × EF^μ. Let γ_u (u ∈ {0,1}^8) be a
GF(2)-basis of EF, 𝔸 := F ⊗_GF(2) EF, and for e ∈ EF let [e]_u ∈ GF(2) be its coordinates. Every a ∈ 𝔸 has unique
column coordinates (a = Σ_v β_v ⊗ a_v, a_v ∈ EF) and row coordinates (a = Σ_u a′_u ⊗ γ_u, a′_u ∈ F).

1. P sends ŝ ∈ 𝔸 (honestly ŝ* := Σ_w t(w) ⊗ eq(r_w, w), whose columns are ŝ*_v = G~(v, r_w)).
2. V checks s = Σ_v eq(r_v, v)·ŝ_v.
3. V draws r″ ∈ EF^8 and sets s₀ := Σ_u eq(r″, u)·ŝ′_u. The new claim is Σ_w t(w)·A(w) = s₀ with
   A(w) := Σ_u eq(r″, u)·[eq(r_w, w)]_u.

**Lemma O4.** (a) Completeness: ŝ*'s columns are G~(v, r_w), its rows are ŝ*′_u = Σ_w [eq(r_w, w)]_u·t(w), and
Σ_u eq(r″, u)ŝ*′_u = Σ_w t(w)A(w). (b) Soundness: for a fixed F-valued t (O1), if G~(r) ≠ s and step 2 passes, then
Pr_(r″)[Σ_w t(w)A(w) = s₀] ≤ 8/|EF|.

*Proof.* (a) t(w) ⊗ e = Σ_v G(v, w)β_v ⊗ e (G is GF(2)-valued), giving the columns; e = Σ_u [e]_u γ_u gives the rows;
the last identity is linearity. (b) Step 2 is a function of ŝ and fails for ŝ* (whose columns give G~(r) ≠ s), so
ŝ ≠ ŝ* and D_u := ŝ′_u − ŝ*′_u ∈ F is not identically zero. s₀ − Σ_w t(w)A(w) = Σ_u eq(r″, u)D_u is the multilinear
extension in r″ of a nonzero function on {0,1}^8: a nonzero polynomial of total degree ≤ 8, zero with probability
≤ 8/|EF| (Schwartz–Zippel). ∎

(For several weighted claims under one r″ and one λ, as the backend runs it, see Lemma O4″, §10.3.)

This is DP24 §3's ring switching (Construction 3.1) with the algebra L ⊗ L replaced by 𝔸 = F ⊗ EF; the proof only uses
the two coordinate systems of a tensor product of GF(2)-spaces. In the list regime it is applied per list member: ≤
8ℓ/|EF| without the commit-time OOD's uniqueness, which is how §7 charges it. Plonky3's
`bit_ring_switch_tensors_error` charges (8 + 2μ)/|EF| for its standalone reduction, whose own degree-2 sumcheck runs
μ rounds; the deferred opening the backend runs has no such sumcheck (its weighted claim is WHIR's initial claim,
discharged by WHIR's fold and final-sumcheck sites of §7), so no 2μ row is added. The new claim
is about the committed table of packed words τ₀ = t (Lemma 2′), with weight Z·A(X), which is what step 2 batches; Plonky3
states the same per-candidate charge for its pre-opening claim batch (`boolean.rs`: "charged over every candidate the
commitment still leaves open").

*Implementation obligation (not a theorem).* The verifier must evaluate the multilinear extension Ã at the final
sumcheck point ρ ∈ EF^μ correctly. With φ_E(e) := e ⊗ 1 and φ′_E(e) := 1 ⊗ e in EF ⊗_GF(2) EF, the element
ẽ := Π_i (φ_E(r_w,i)·φ′_E(ρ_i) + (1 − φ_E(r_w,i))(1 − φ′_E(ρ_i))) equals Σ_w φ_E(eq(r_w, w))·φ′_E(eq(ρ, w)); writing
ẽ = Σ_u γ_u ⊗ e_u along the first factor gives e_u = Σ_w [eq(r_w, w)]_u·eq(ρ, w), hence Ã(ρ) = Σ_u eq(r″, u)·e_u. A
consistent error in both prover and verifier would not fail completeness, so this needs an independent oracle (a direct
Σ_w A(w)eq(ρ, w) at small μ) against Plonky3's `deferred.rs` banks, together with the GHASH ↔ tower isomorphism ψ and
the backend's reversed variable order (ψ(G~(r)) = G~(ψ(r)) because G is GF(2)-valued).

### O5. Per-term accounting

binary-jolt's ledger certifies every Fiat–Shamir site separately: rate = loss/|C|·2^(−grind) ≤ 2^-128. Plonky3 offers
two derivations. `BinaryWhirProfile` → `WhirConfig` makes each term reach the target, which is the ledger's convention;
`BitCommitment::new` instead raises the per-term target until the union of all terms reaches it. Use the former. The
discharge is §7: every site of the pinned schedule is listed with its multiplicity, loss, grinding and margin; the
backend computes every site from its live configuration and refuses a row with a site above 2^-128 per query. The
union over all sites is reported for information, not gated.

### O6. The commitment's OOD sample, drawn right after the root

**Lemma O6.** Let Π be the frontend, round-by-round sound with errors ε_j for any fixed committed multilinear, with a
state function that is 0 at the end only if Π's verifier has rejected or the claim Π hands to the opening is false for
that multilinear (the frontend theorem's property of passing transcripts; with several slots, false for at least one
slot's fixed word). Compile it with the commitment of step 0 and the opening of steps 1–5.
(a) With the commit-time OOD (z₀ drawn from the transcript after absorbing the root and before Π's first challenge), the compiled
protocol is round-by-round sound with Π's errors ε_j unchanged, plus ε_OOD,0 ≤ C(ℓ₀, 2)(2^(μ₀) − 1)/|EF| at z₀, plus the
opening's errors (O4, Thm 11).
(b) Without it (no OOD, or an OOD drawn at opening time), the bound for each round of Π is ℓ₀·ε_j, ℓ₀ = ℓ(RS_(d₀,μ₀)).

*Proof.* (a) Define the compiled state right after the draw z₀ as: 1 if two list members of f₀ agree at pow(z₀)
(probability ≤ ε_OOD,0, Lemma 9) or some list member has Π's state 1 (the maximum over the answers y₀ the prover may
send). After y₀: 1 on the collision; otherwise Π's state for the unique member u with τ̃_u(pow(z₀)) = y₀, and 0 if
there is none (then every list member fails the OOD claim, and the opening's errors apply to the OOD claim directly).
The prover's answer can only lower the state, so the draw is charged only for the collision. The candidate u is
fixed before Π's first challenge, so each of Π's rounds has error ε_j. At the end Π's state 0 means the final claim is
false for u, and no other member satisfies the OOD constraint, so Thm 11's relation (some list member satisfies all
constraints) fails and the opening's errors apply. (b) Without the OOD the state must be "Π's state is 1 for some list
member", which a round flips with probability ≤ Σ_u ε_j(u) ≤ ℓ₀ε_j. ∎

Cost: 32 bytes and one evaluation of τ̃₀ at pow(z₀) at commit time. If violated, every frontend site loses
log₂ℓ₀ ≈ log₂(10/ρ₀) bits (5.3 at ρ₀ = 1/4). Plonky3's `CommitmentParams::commitment_ood` is off by default and, when
on, is drawn at opening time: the adapter must take the OOD answer at commit time (`WhirProver::prove` accepts
`initial_ood_answers`). The backend instead draws z₀ uniformly in EF^(μ₀), answers it at commit time and proves it in
the opening as a second ring-switch claim; §10.2–§10.4 cover that form.


## 7. Per-site bounds

**Regime.** Johnson, δ_i = 1 − 1.05√ρ_i, |EF| = 2^256, one OOD per committed codeword, a 16-bit PoW budget per query
phase, no folding PoW. In the GF(2^128) protocol of §5 (μ₀ = n + 1 for 2^(n+1) carriers) the first fold binds k₀ = 5
variables and drops 3 domain bits; in the protocol the backend runs (§10, GF(2^64) words, μ₀ = n + 2) it binds 6 and
drops 4. Both then bind k = 4 variables and drop one domain bit per round, and send ≤ 6 final variables in the clear,
so from round 1 on the two protocols run the same codes. At rate 1/4 the codes have rates 2^-2, 2^-4, 2^-7, 2^-10,
2^-13, 2^-16, 2^-19 (the rounds present depend on the size).

**Derive at 129 bits, certify at 128.** Query counts and PoW bits are derived at a 129-bit target and every site is
certified at 128. The pinned values are t = ⌈(129 − 16)/−log₂(1.05√ρ)⌉ and g = ⌈129 + t·log₂(1.05√ρ)⌉; Plonky3's own
derivation, which for a round's phase grinds against the query error plus the combination error γ (the final phase
against the query error alone), gives the same integers on every certified row. Derived at 128, the least query
margin would be 0.155 bits (the seventh phase, reached only at 2^32 carriers; 0.18 bits, round 3, below 2^32), minimal
by construction and flipped by an agreement factor of 1.054 instead of 1.05; the extra bit makes every query site
clear 128 by more than one bit:

| rate (phase) | 2^-2 (1) | 2^-4 (2) | 2^-7 (3) | 2^-10 (4) | 2^-13 (5) | 2^-16 (6) | 2^-19 (7) |
|---|---:|---:|---:|---:|---:|---:|---:|
| queries t | 122 | 59 | 33 | 23 | 18 | 15 | 12 |
| PoW bits g | 16 | 16 | 16 | 16 | 14 | 11 | 16 |
| margin over 128 (bits) | 1.41 | 1.85 | 1.18 | 1.38 | 1.73 | 1.94 | 1.155 |

The seventh phase is reached only by the largest certified row (2^32 carriers). The optional rate-1/16 profile is
pinned the same way, with (t, g) = (59, 16), (39, 15), (26, 14), (20, 11), (16, 11), (13, 13), (11, 15) at rates 2^-4,
2^-6, …, and least query margin 1.085 bits.

**Exact per-site bounds** (the Thm 11 / O4 / O6 terms, with ℓ computed for each code's own length and ρ₋):

- commitment OOD: C(ℓ₀, 2)(2^(μ₀) − 1)/2^256 at pow(z₀) (§5); in the backend's form, C(ℓ₀, 2)·μ₀/2^256 at a uniform
  point of EF^(μ₀) (§10.2); ℓ₀ = ⌊1/(2√ρ₋·η_A)⌋ = 39 at rate 1/4;
- ring switch r″: 8ℓ₀/2^256; initial batching λ: ℓ₀·(c − 1)/2^256 with c = 2;
- fold α_(i,s): (2ℓ_(i,s−1) + (m + ½)^7·N_(i,s)²/(3ρ_i^(3/2)))/2^256 with m = 20 (Theorem 3), N_(i,s) = 2^(d_i − s) the
  length of the folded code;
- OOD z_(i,0): C(ℓ_(i,0), 2)(2^(μ_i) − 1)/2^256;
- query indices of round i: (1.05·2^(−R_(i−1)/2))^(t_i), after g_i bits of PoW;
- γ_i: ℓ_(i,0)(t_i + 1)/2^256;
- final indices: (1.05·2^(−R_(M−1)/2))^(t_M), after g_M bits; final sumcheck rounds: 2/2^256.

**Site table of the protocol the backend runs** (§10; rate 1/4, 2^27 carriers, the trace slot of a 2^26-cycle
trace: μ₀ = 28, folds 6/4/4/4/4, final 6 variables; log₂ values; rate = loss − 256 − grind for EF sites, probability −
grind for query sites; margin = −128 − rate):

| round | site | mult. | log₂ loss | grind | log₂ rate | margin |
|---:|---|---:|---:|---:|---:|---:|
| commit | commitment OOD, uniform point of EF^(μ₀) (ℓ₀ = 39) | 1 | 14.34 | 0 | −241.66 | 113.66 |
| 0 | ring switch r″ (8 coordinates, 2 weighted claims) | 1 | 8.29 | 0 | −247.71 | 119.71 |
| 0 | ring-switch batching λ (c = 2: the bit claim and the commitment OOD) | 1 | 5.29 | 0 | −250.71 | 122.71 |
| 0 | fold α_(0,1..6) (Theorem 3, m = 20) | 6 | 89.92 … 79.92 | 0 | ≤ −166.08 | ≥ 38.08 |
| 1 | OOD z_(1,0) (ℓ = 159) | 1 | 35.62 | 0 | −220.38 | 92.38 |
| 1 | queries on f₀ (t = 122, ρ = 2^-2) | 1 | −113.41 | 16 | −129.41 | 1.41 |
| 1 | combination γ₁ (ℓ·(t+1) = 159·123) | 1 | 14.26 | 0 | −241.74 | 113.74 |
| 1 | fold α_(1,1..4) | 4 | 84.92 … 78.92 | 0 | ≤ −171.08 | ≥ 43.08 |
| 2 | OOD z_(2,0) (ℓ = 1279) | 1 | 37.64 | 0 | −218.36 | 90.36 |
| 2 | queries on f₁ (t = 59, ρ = 2^-4) | 1 | −113.85 | 16 | −129.85 | 1.85 |
| 2 | combination γ₂ | 1 | 16.23 | 0 | −239.77 | 111.77 |
| 2 | fold α_(2,1..4) | 4 | 87.42 … 81.42 | 0 | ≤ −168.58 | ≥ 40.58 |
| 3 | OOD z_(3,0) (ℓ = 10234) | 1 | 39.64 | 0 | −216.36 | 88.36 |
| 3 | queries on f₂ (t = 33, ρ = 2^-7) | 1 | −113.18 | 16 | −129.18 | **1.18** |
| 3 | combination γ₃ | 1 | 18.41 | 0 | −237.59 | 109.59 |
| 3 | fold α_(3,1..4) | 4 | 89.92 … 83.92 | 0 | ≤ −166.08 | ≥ 38.08 |
| 4 | OOD z_(4,0) (ℓ = 81167) | 1 | 41.62 | 0 | −214.38 | 86.38 |
| 4 | queries on f₃ (t = 23, ρ = 2^-10) | 1 | −113.38 | 16 | −129.38 | 1.38 |
| 4 | combination γ₄ | 1 | 20.89 | 0 | −235.11 | 107.11 |
| 4 | fold α_(4,1..4) | 4 | 92.42 … 86.42 | 0 | ≤ −163.58 | ≥ 35.58 |
| final | queries on f₄ (t = 18, ρ = 2^-13) | 1 | −115.73 | 14 | −129.73 | 1.73 |
| final | final sumcheck rounds | 6 | 1.00 | 0 | −255.00 | 127.00 |

44 sites; every margin ≥ 1.177 bits (the table's values are rounded to the nearest 0.01; the least, round 3's, is
1.17715); the least non-query margin is 35.58 bits (a fold). Over every certified row
(2^15 … 2^32 carriers, both profiles):

| profile | sites | least margin (bits) | least non-query margin (bits) | Σ_s ε_s before grinding | union with grinding |
|---|---:|---:|---:|---:|---:|
| rate 1/4 | 23 … 55 | 1.155 (2^32: the seventh phase), else 1.177 or 1.413 | 62.08 (2^15) … 20.58 (2^32), folds | 2^-112.61 … 2^-110.99 | 2^-128.61 … 2^-126.68 |
| rate 1/16 | 23 … 55 | 1.085 … 1.255 | 55.08 (2^15) … 13.58 (2^32), folds | 2^-113.04 … 2^-112.27 | 2^-128.52 … 2^-126.67 |

The per-site policy is the claim (every site ≤ 2^-128 per query after grinding); the sums are reported, not gated.
The backend computes every site from its live geometry with the formulas above, refuses a row with a site above
2^-128 per query, and exports the table per profile; an independent recomputation of every query phase and fold
agrees with it.

**Squeeze runs.** A random-oracle query answers a whole squeeze run (the draws with nothing absorbed between them),
so a per-query claim needs each run's errors summed, not each site alone. Two runs here hold more than one site: r″
with λ (at most 9ℓ₀/|EF|), and a round's query indices with its γ after the round's proof of work (at most
2^(−g_i)·((1.05·2^(−R_(i−1)/2))^(t_i) + ℓ_i·(t_i + 1)/|EF|)); every other draw is a run of its own. The per-site check
above does not establish these sums by itself; the security ledger's run check does, conservatively
(`docs/security/artifacts/ledger_jolt.py`, `row_runs`: every grinding round's run charged its own error plus every
non-grinding site of the row), and every certified row passes it (the least run margins equal the least site margins
to six decimals).


## 8. Implementation obligations and assumptions

1. **Independent route (H24).** H24 (Haböck, *Basefold in the list decoding regime*, ePrint 2024/1571, current
   revision) gives: §6.2, the additive-FFT chain of Lemma 1–2 and Basefold's list-decoding soundness (Thm 1) over it
   "verbatim"; §6.3 Thm 6, round-by-round soundness of *row-batched* FRI-Binius in the Johnson regime over additive
   domains; §6.4 (Lemmas 6–8), a soundness proof for a **variant** of WHIR by subcode correlated agreement (its Thm 4)
   instead of MCA. Its values-to-coefficients convention is Plonky3's (its kernel Q_n(z)(w) = Π_i(1 + w_i(z^(2^(i−1)) − 1))
   is sel(pow(z), ·), where Plonky3 answers OOD points with eq(pow(z), ·)), but it is proved for the first folding round
   and one claim only ("the other rounds are treated in the same manner"), with OOD points from F \ D₁ and, "for
   technical reasons", a new domain D₁ **disjoint** from π_k(D₀). Plonky3's Cantor domains are nested
   (π_k(D₀) = V_(d₀−k) ⊆ V_(d₁) = D₁), so H24 §6.4 does not cover them. ACFY25's route, followed in Thm 11, needs no
   disjointness: the query step only compares the OOD-pinned Enc(τ_u) with g_(i−1) on π_k(D_(i−1)) and never reads f_i
   there (ACFY25's own multiplicative instance, L_i = L_(i−1)^(2) ⊇ L_(i−1)^(2^k), is nested too). H24 is therefore an
   independent published check of §2 and of the list-decoding style of argument; Thm 11 stays this note's.
2. **Implementation obligations** (tests with independent oracles, not theorems):
   - the ring-switch weight Ã (O4); `query_point` = φ and the select weights (Lemma 2′(c)); the leaf transform and the
     leaf fold (Lemma 2′(d)); stratified index assembly (O3); the transcript order with the commit-time OOD before the
     frontend (O6); every prover message absorbed before the next draw;
   - **pin the schedule:** the backend fixes the fold schedule, the rates, t_i, g_i, the OOD counts and c = 2, binds
     them into its protocol identity and refuses any key whose derived schedule differs; it must not let Plonky3
     re-derive them (`BitCommitment::new`'s composed search, O5, or `commitment_ood` drawn at opening time, O6, give
     other parameters);
   - **check before accepting:** the verifier checks the configured t_i and g_i before accepting a proof;
   - **ledger from the live configuration:** the site table is recomputed from the backend's live configuration with
     the formulas of §7, and every site must clear 2^-128 per query.
3. **ACFY25's text.** Every ACFY25 statement here is used as quoted and corrected in Puškin's thesis, which gives the
   original numbers and marks its corrections. The proofs are re-done here and do not depend on the original numbering.
4. **Assumptions:** the classical random-oracle model for the transcript's duplex sponge (the ideal-permutation
   reduction is not priced), with grinding counted per site; the Merkle hash (Keccak-256) modeled as a random oracle
   for the BCS16 compilation (a root fixes the word its query log determines; collision and inversion about
   (Q² + Q)/2^256; `binary-whir-backend.md` §3.2).
   No QROM and no post-quantum claim.

## 9. Sources

- ACFY25 (ePrint 2024/1586), through M. Puškin, *An analysis of the WHIR interactive oracle proof of proximity*, MSc
  thesis, University of Tartu 2026 (Defs. 3.17–3.37, Lemma 3.40, Thm 3.41, Lemma 3.42–3.43, Constr. 5.1, Thm 5.3,
  §5.4.2–5.4.3, Thm 5.7).
- BCGM26 (ePrint 2025/2051, CCC 2026) Thm 5; Haböck ePrint 2025/2110 (the line case).
- Not relied on, for comparison: DKT26 (ePrint 2026/2056) Thm 5.12; BCHKS25 (ePrint 2025/2055) Thm 1.5 / 4.6;
  BCIKS20 Thm 5.1.
- H24: Haböck, *Basefold in the list decoding regime*, ePrint 2024/1571, current revision: §6.2 eq. (36)–(38), §6.3
  Thm 6 and Lemma 5, §6.4 Protocol 4 and Lemmas 6–8, Thm 2 and Thm 4.
- DP24 (ePrint 2024/504) Def. 4.6, 4.8, Lemma 4.9, eq. (41)–(42), §3 Construction 3.1.
- Plonky3 @ 0d803737: `binary-pcs/src/whir/{domain,commitment,profile,boolean}.rs`, `whir/src/pcs/verifier/mod.rs`,
  `whir/src/pcs/prover/mod.rs` (`commit_extension`, the evaluation-basis sumcheck table), `whir/src/transcript/mod.rs`,
  `sumcheck/src/constraints/statement/select.rs`, `sumcheck/src/ring_switch/bits/deferred.rs`,
  `security/src/{multilinear,proximity,assumption}.rs`; Plonky3 PR #2198.
- Flock (ePrint 2026/1329) App. C (subfield descent).

## 10. The protocol as the backend runs it (Lemma A and Lemma O4″)

The backend differs from §5.1 in two places, plus the slots it commits:

- **D1, the alphabet.** P's 2^(n+1) carriers are committed as 2^(n+2) words of Plonky3's `Poly64`,
  GF(2)[x]/(x^64 + x^4 + x^3 + x + 1) (bit v of a word is the coefficient of x^v); μ₀ = n + 2, the code is on V_(n+4) at
  ρ₀ = 1/4, the first fold binds k₀ = 6 variables and drops 4 domain bits, the later folds bind 4 and drop 1; the ring
  switch has 6 bit coordinates; every challenge lives in EF = `Poly256` = Poly64[y]/(y^4 + y^3 + y + x^3 + x).
- **D2, the commitment OOD.** After the root, V draws a uniform z₀ ∈ EF^(μ₀) and P sends y₀ = τ̃₀(z₀) as a NARG message,
  absorbed before the frontend's first challenge (Plonky3's own commitment OOD is off). At opening, the OOD and Mosaic's
  claim are two weighted claims of the bit ring switch (Mosaic's with high point r_w and low weights eq(r_v, ·); the
  OOD's with high point z₀ and low weights x^v) under one r″ and one λ; WHIR's own batching then holds a single weight.

### 10.1 Lemma A: another binary alphabet

> **Lemma A (another binary alphabet).** Let F = GF(2^(2^e)) ⊆ EF with d₀ ≤ 2^e. Let (v_i)_(i<2^e) be a Cantor basis
> of F (v₀ = 1, v_i² + v_i = v_(i−1)), and (β_v)_(v∈{0,1}^e) the GF(2)-basis of F that packs the bits. Then §2–§6 and
> Thm 11 hold with F in place of GF(2^128), with these changes:
> - O1 uses σ := (x ↦ x^|F|);
> - O4 uses G: {0,1}^e × {0,1}^μ → GF(2), so 𝔸 = F ⊗_GF(2) EF has 2^e columns, and still
>   log₂[EF : GF(2)] = 8 row variables.
>
> No error term changes its form.
>
> *Proof.* F enters the proofs in three places.
> - (i) Lemma 1 needs V_d ⊆ F with the Cantor recurrence. The hypotheses give it for d ≤ 2^e.
> - (ii) O1 needs σ to fix V_d and f's values, and needs Fix(σ) = F. The map x ↦ x^|F| generates Gal(EF/F). Then
>   u − σ(u) has degree < 2^μ and at least 2^μ roots, as before.
> - (iii) O4(a) and (b) use only that the β_v and the γ_u are GF(2)-bases of the two factors. The Schwartz–Zippel
>   degree is the row count, log₂[EF : GF(2)] = 8. ∎

**The instance (e = 6).**
- **The lemma's condition.** It needs d₀ = n + 4 ≤ 64.
- **The ring switch.** It has 64 columns, and each tensor is 256 rows × 8 B = 2 KiB.
- **After round 0.** Both protocols reach the same codes, (d₁, μ₁) = (n, n − 4): (n + 3, n + 1) drops 3 domain bits and
  5 variables, and (n + 4, n + 2) drops 4 and 6. So every site from round 1 on is unchanged.
- **The pinned schedule.** Folds [6, 4, …], one OOD per folded oracle, no folding PoW, and the pinned t and g.

**Bound changes, round 0 only.** There are six fold sites instead of five, on RS[2^(n+4−s), 2^(n+2−s)] for s = 1..6
(μ₀ = n + 2, d₀ = n + 4). Each is about 2 bits worse than the GF(2^128) protocol's fold at the same position: the code
is twice as long at the same rate, and the line-MCA count grows with N². For example,
fold 1 at 2^27 carriers has 38.08 bits of margin (§7). ℓ₀ = 39 is unchanged.

### 10.2 The commitment OOD at a uniform multilinear point

**The sample: covered as is.** Lemma 9's last paragraph already allows "a uniform point of EF^μ (error μ/|EF| per
pair)". In table form the proof is one line. Distinct list members have distinct tables (Lemma 2′(a)), so τ̃_u − τ̃_u′
is a nonzero multilinear of total degree ≤ μ₀, and Schwartz–Zippel applies. So ε_OOD,0 ≤ C(ℓ₀, 2)·μ₀/|EF|. That is
2^-241.7 at 2^27 carriers (μ₀ = 28), against C(ℓ₀, 2)·(2^28 − 1)/|EF| = 2^-218.5 for pow(z₀).

**Proving it as a ring-switch claim: O4 needs restating.** O4 is stated for one claim with eq low weights. §5.1
step 2 instead batches the OOD as an `EqStatement` under WHIR's λ.

### 10.3 Lemma O4″: k weighted claims under one r″ and one λ

> **Lemma O4″ (k weighted claims, one r″, one λ).** Fix an F-valued table t with bits G_t. For i = 1..k, claim i is
> Σ_v L_i(v)·G̃_t(v, h_i) = s_i, with any L_i ∈ EF^(2^e). The protocol:
> 1. P sends ŝ₁, …, ŝ_k ∈ 𝔸.
> 2. After all of them are bound, V draws r″ ∈ EF^8, then λ ∈ EF.
> 3. V checks s_i = Σ_v L_i(v)·ŝ_(i,v) for every i.
> 4. The new claim is Σ_w t(w)·Σ_i λ^(i−1)A_i(w) = Σ_i λ^(i−1)s₀^(i), where A_i(w) := Σ_u eq(r″, u)·[eq(h_i, w)]_u and
>    s₀^(i) := Σ_u eq(r″, u)·ŝ′_(i,u).
>
> (a) *Completeness.* ŝ*_i has columns G̃_t(v, h_i), so the honest reading of claim i is Σ_v L_i(v)·G̃_t(v, h_i). With
> L(v) = β_v it is Σ_w eq(h, w)·t(w) = t̃(h).
>
> (b) *Soundness.* Suppose claim i is false for t and every column check passes. Then
> Pr_(r″)[reduced claim i holds for t] ≤ 8/|EF|. If some reduced claim is false, then
> Pr_λ[the combined claim holds for t] ≤ (k − 1)/|EF|.
>
> *Proof.*
> - (a) This is O4(a): the reading is linear in the columns.
> - (b), first part. This is O4(b) for claim i alone. Its column check is a function of ŝ_i that fails for ŝ*_i. So
>   the row difference D_i is nonzero, and Σ_u eq(r″, u)·D_(i,u) is a nonzero 8-variate multilinear in r″. Every ŝ_j is
>   bound before r″ is drawn, so the bound holds whatever the other elements are.
> - (b), second part. The combined discrepancy Σ_i λ^(i−1)(s₀^(i) − Σ_w t(w)·A_i(w)) is a nonzero polynomial of degree
>   ≤ k − 1 in λ. ∎

Plonky3's own soundness comment in `claims.rs` gives the same total degree: d_log + (K − 1) + (k − 1) = 8 + 0 + 1 = 9,
since each claim sends K = 1 element when there are no successor elements.

### 10.4 O6 with Lemma O4″

- **The state after (z₀, y₀).** It is 1 on an OOD collision. Otherwise it is Π's state for the unique member u with
  τ̃_u(z₀) = y₀, or 0 if there is none.
- **At the end.** Every list member fails at least one of the two claims: u fails Mosaic's, and every other member fails
  the OOD claim.
- **The opening rows.** Lemma O4″ then applies per member with k = 2. A union over the ℓ₀ members gives:
  - **r″:** 8ℓ₀/|EF|. This is the note's ring-switch row, with the same value.
  - **λ:** ℓ₀(k − 1)/|EF| = ℓ₀/|EF|. This is the note's batching row with c = 2, now drawn by the ring switch.
  - **WHIR's own batching:** one weight of degree 0, so no row. The rule of §5.1 step 2 ("a second OOD sample makes
    c = 3") does not apply, because the OOD is not a WHIR claim here.
- **The rest of Thm 11.** It starts from ŵ₀ = Z·(A₁ + λA₂) and σ₀ = s₀^(1) + λs₀^(2). Steps 3–5 are unchanged: the A_i
  are multilinear, so the sumcheck still has degree 2.

**Soundness does not depend on the low weights being exactly x^v.** For any GF(2)-independent low weights L, the
reading is Σ_w eq(z₀, w)·ℓ(t(w)) with ℓ: F → EF injective, and the collision bound is the same, provided the state
of §10.4 selects the member by that reading (the u with (ℓ∘τ_u)~(z₀) = y₀, and the collision event over ℓ∘τ_u), not
by τ̃_u(z₀); with x^v, ℓ is the inclusion F ⊂ EF and the two readings coincide. A slip in the
convention would therefore break only completeness. The prover's cross-check of its OOD answer against the committed
words would catch it.

### 10.5 Precommitted slots

A precommitted slot (the program, or trusted advice) is committed before the proof, so its OOD exchange cannot run
on the proof's transcript. Its commitment is (root, ã): z ∈ EF^(μ₀) is the first μ₀ draws of a transcript of its own
over a slot-local domain (the backend id, the profile, the row descriptor, the carrier count, the role) and the
root, and ã = t̃(z) is part of the commitment's encoding, which the proof absorbs with the slot's id before any
per-proof commitment and before the frontend's first challenge. Model that transcript as a random oracle on
(domain, root): the root fixes the committed word (the BCS16 extraction of the summary above, from the provider's hash
queries before the root is first used), and for a fixed root z is uniform on EF^(μ₀) and independent of that word, so
§10.2's bound
holds per root, and a prover grinding Q roots raises it to Q·C(ℓ₀, 2)·μ₀/|EF|. The point only has to be fixed before
the frontend and independent of the committed word; that it is a function of the root is enough. The opening then
proves (z, ã) as ring-switch claim 2 exactly as for a per-proof slot (§10.3–§10.4, c = 2); a false ã fails that
claim, which the opening checks with the ring-switch, batching and WHIR errors of §10.4 (not deterministically).

### 10.6 Several slots

A layout with several slots (a precommitted program, trusted advice, the trace) is opened by one separate WHIR
opening per slot, in layout order, all on the proof's one transcript: each with its own two claims, its own ring
switch and its own rounds. The errors add, site by site, by a union bound, which needs no independence between the
slots; each slot's sites are those of §7 for its own size and profile. The slots of one layout need not share a
profile: WHIR's per-role parameter set (J10.3) opens the precommitted slots at the certified rate-1/16 profile and the
trace at rate 1/4, and nothing above changes, since each opening is the per-slot argument above (Theorem 11 with
§10.3–§10.5) on its own certified row and shares no challenge, OOD point or query with another slot. A
precommitment's OOD point is a function of its domain and root only (§10.5), so the same commitment used at another
slot id or in another layout has the same point; it is charged once, when its root is first queried. A batched
opening of several codewords of different sizes is not covered by this note.

### 10.7 The ledger of the protocol that runs

The query sites depend only on (t, g, ρ), so they are the same in both protocols: t = 122, 59, 33, 23, 18, 15, 12 and
g = 16, 16, 16, 16, 14, 11, 16 at rate 1/4, with margins 1.41, 1.85, **1.18**, 1.38, 1.73, 1.94 and 1.155 bits. The
non-query sites of the protocol that runs are §7's table: the six round-0 folds, the commitment OOD at a uniform
point of EF^(μ₀) and the two-claim ring switch replace the GF(2^128) protocol's five folds, OOD at pow(z₀) and
single-claim ring switch with WHIR batching. The backend's ledger test recomputes every site from its live
configuration (schedule, packed variables μ₀ = log carriers + 1, no WHIR commitment OOD, one commit-time OOD point in
EF^(μ₀), two ring-switch claims) and checks it against the exported table, and the key refuses any schedule that
drifts from the pinned 129-bit derivation.
