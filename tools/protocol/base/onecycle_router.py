"""T72 additive one-architectural-cycle candidate: universal shift owner.

Builder module (T72). CANDIDATE/ANALYSIS
ONLY: no security profile, native geometry, admission or speed is claimed.
It imports nothing from the independent oracles or v1; ``circuit`` is used
only by ``self_check`` to cross-check the local F128 multiplier.

Universal tensor R(o, h, s, i), dimensions 64 x 8 x 64 x 64
-----------------------------------------------------------
h encodes SLL64, SRL64, SRA64, SLLW, SRLW, SRAW (0..5); padded kinds 6, 7 are
identically zero. s is the 6-bit amount, i the input bit and o the output bit.
For width w = 64 (h < 3) or 32 (W kinds) let a = s mod w and o' = o (64-bit)
or min(o, 31) (W). The unique input coordinate, when present, is

    left:              i = o' - a          if o' >= a
    logical right:     i = o' + a          if o' + a < w
    arithmetic right:  i = min(o' + a, w - 1)

and R is 1 exactly there. W input indices are always < 32, outputs 32..63
repeat output 31 and the s / s+32 slices coincide: W ignores amount bit 5 and
input bits 32..63 and ALWAYS sign-extends, even for amount 0 (also SLLW/SRLW).

Boolean cycle identity (Q zero-or-one-hot kind selector, B the DIRECT operand
word, XA the DIRECT shift source):

    Y(o,t) = sum_{h,s,i} R(o,h,s,i) Q(t,h) XA(t,i) prod_{k<6} (1 + s_k + B_k(t)).

Random-point identity: a SUM over Boolean t, h, s, i (not a product of input
MLEs at r_t):

    Y(r_t,r_o) = sum_{t,h,s,i} eq(r_t,t) R(r_o,h,s,i) Q(t,h) XA(t,i) prod_k(1+s_k+B_k(t)).

Degrees: 9 per cycle variable (eq, Q, XA and six B factors), 2 per h/s/i
variable; nu + 15 rounds. Terminal: eight independent evaluations Q(tau,eta)
(public Shout table), XA(tau,iota) and six B_k(tau) (actual DIRECT G at the
same tau/copy/context). All arithmetic is GHASH F128 = F2[X]/(X^128+X^7+X^2+X+1).

Public API
----------
KINDS, DIMS, source(o,h,s), tensor(), tensor_counts(), closed_form_counts()
semantic(h,b,x)          integer RV64I reference of one kind (b: low 6 bits)
route(h,s,x), apply(q,b,x)  Boolean/integer evaluator through the tensor
evaluate_boolean(q,b,x)  literal chi-product sum over sparse entries
gf_mul, eq_table, contract_output(r_o), evaluate_mle(r_o,eta,sigma,iota)
terminal_claims(cycles,tau,eta,iota), terminal_product(...)
reference_prove / reference_verify / analysis_challenges   ANALYSIS ONLY
metadata(nu=None), exhaustive_basis_check(), self_check()
"""

VERSION = "T72-onecycle-universal-shift-v1"
MASK = (1 << 64) - 1
M32 = (1 << 32) - 1
KINDS = ("SLL64", "SRL64", "SRA64", "SLLW", "SRLW", "SRAW")
KIND_SLOTS = 8                      # 3 kind bits; kinds 6 and 7 are padding (all-zero)
OUTPUT_BITS, KIND_BITS, AMOUNT_BITS, INPUT_BITS = 6, 3, 6, 6
DIMS = (64, KIND_SLOTS, 64, 64)     # (o, h, s, i)
SUMMED_HSI = KIND_BITS + AMOUNT_BITS + INPUT_BITS   # 15 summed non-cycle variables
CYCLE_DEGREE = 9                    # eq + Q + XA + six B factors
HSI_DEGREE = 2                      # R times one of Q / (1+s_k+B_k) / XA
F128_MODULUS = "X^128+X^7+X^2+X+1"
_M128 = (1 << 128) - 1


# --------------------------------------------------------------------------
# Public tensor
# --------------------------------------------------------------------------
def kind_width(h):
    return 64 if h < 3 else 32


def source(o, h, s):
    """Unique input coordinate i with R(o,h,s,i)=1, or None."""
    if not (0 <= o < 64 and 0 <= h < KIND_SLOTS and 0 <= s < 64):
        raise ValueError("tensor coordinate out of range")
    if h >= len(KINDS):
        return None                 # padded kinds 6, 7
    width = kind_width(h)
    a = s % width
    out = o if h < 3 else min(o, 31)
    op = h % 3
    if op == 0:
        return out - a if out >= a else None
    if op == 1:
        return out + a if out + a < width else None
    return min(out + a, width - 1)


# _SRC[h][s][o] -> input index or None (public, 32768 entries).
_SRC = tuple(tuple(tuple(source(o, h, s) for o in range(64)) for s in range(64))
             for h in range(KIND_SLOTS))
_TENSOR = None


def tensor():
    """Sorted sparse public tensor: tuple of (o, h, s, i), enumerated."""
    global _TENSOR
    if _TENSOR is None:
        out = []
        for o in range(64):
            for h in range(KIND_SLOTS):
                for s in range(64):
                    i = _SRC[h][s][o]
                    if i is not None:
                        out.append((o, h, s, i))
        _TENSOR = tuple(sorted(out))
    return _TENSOR


def closed_form_counts():
    """Per-kind nonzero counts by an independent counting argument (not enumeration).

    For each amount s: SLL64/SRL64 have 64-a outputs; SRA64/SRAW all 64;
    SLLW: (32-a) low outputs plus 32 high outputs (o'=31 >= a always);
    SRLW: (32-a) low outputs plus 32 high outputs only when a=0.
    """
    sll = sum(64 - s for s in range(64))
    sra = 64 * 64
    sllw = sum((32 - s % 32) + 32 for s in range(64))
    srlw = sum((32 - s % 32) + (32 if s % 32 == 0 else 0) for s in range(64))
    return [sll, sll, sra, sllw, srlw, sra]


def tensor_counts():
    """Enumerated counts, cross-checked against ``closed_form_counts``."""
    entries = tensor()
    per = [0] * KIND_SLOTS
    for _, h, _, _ in entries:
        per[h] += 1
    closed = closed_form_counts()
    if per[:len(KINDS)] != closed or any(per[len(KINDS):]):
        raise AssertionError(("tensor enumeration disagrees with closed form", per, closed))
    dense = DIMS[0] * DIMS[1] * DIMS[2] * DIMS[3]
    return dict(dims=dict(output=DIMS[0], kind=DIMS[1], amount=DIMS[2], input=DIMS[3]),
                dense_entries=dense, sparse_nonzeros=len(entries),
                per_kind={KINDS[h]: per[h] for h in range(len(KINDS))},
                padded_kinds={"6": per[6], "7": per[7]},
                derivation="explicit enumeration of source(o,h,s), equal to an independent closed-form count")


# --------------------------------------------------------------------------
# Integer / Boolean evaluators
# --------------------------------------------------------------------------
def _word(value, bits, what):
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError(f"{what} must be a {bits}-bit unsigned int")
    return value


def _sx32(value):
    value &= M32
    return (value - (1 << 32) if value >> 31 else value) & MASK


def semantic(h, b, x):
    """Integer reference of kind h; amount = b & 63 (W kinds use b & 31)."""
    _word(h, 3, "kind")
    _word(b, 64, "operand B")
    _word(x, 64, "input")
    s = b & 63
    if h == 0:
        return (x << s) & MASK
    if h == 1:
        return x >> s
    if h == 2:
        return ((x - (1 << 64) if x >> 63 else x) >> s) & MASK
    a, low = s & 31, x & M32
    if h == 3:
        return _sx32(low << a)
    if h == 4:
        return _sx32(low >> a)
    if h == 5:
        return _sx32((low - (1 << 32) if low >> 31 else low) >> a)
    return 0


def route(h, s, x):
    """y(o) = x(i) for the unique R(o,h,s,i)=1 entry (zero if none)."""
    y = 0
    for o, i in enumerate(_SRC[h][s]):
        if i is not None and (x >> i) & 1:
            y |= 1 << o
    return y


def apply(q, b, x):
    """Boolean cycle evaluation: XOR over set kind bits q_h of route(h, b&63, x)."""
    _word(q, KIND_SLOTS, "kind selector Q")
    _word(b, 64, "operand B")
    _word(x, 64, "shift source XA")
    s, y = b & 63, 0
    for h in range(KIND_SLOTS):
        if (q >> h) & 1:
            y ^= route(h, s, x)
    return y


def evaluate_boolean(q, b, x):
    """Literal sum_{h,s,i} R(o,h,s,i) Q_h X_i prod_k (1+s_k+B_k) over the sparse tensor."""
    _word(q, KIND_SLOTS, "kind selector Q")
    _word(b, 64, "operand B")
    _word(x, 64, "shift source XA")
    y = 0
    for o, h, s, i in tensor():
        chi = 1
        for k in range(AMOUNT_BITS):
            chi &= 1 ^ ((s >> k) & 1) ^ ((b >> k) & 1)
        y ^= ((q >> h) & (x >> i) & chi & 1) << o
    return y


def exhaustive_basis_check():
    """route == semantic on every (kind incl. padding, amount, input basis vector).

    The map is F2-linear in x, so the 8*64*64 basis cases cover every input.
    Amounts 0..63 exercise B5 for W kinds. Returns the number of cases.
    """
    cases = 0
    for h in range(KIND_SLOTS):
        for s in range(64):
            for i in range(64):
                x = 1 << i
                if route(h, s, x) != semantic(h, s, x):
                    raise AssertionError(("universal tensor disagrees with integer semantics", h, s, i))
                cases += 1
    return cases


# --------------------------------------------------------------------------
# GHASH F128 arithmetic (characteristic two; no integer interpolation)
# --------------------------------------------------------------------------
def _fe(value):
    if type(value) is not int or not 0 <= value <= _M128:
        raise ValueError("F128 element must be an int in [0, 2^128)")
    return value


def gf_mul(a, b):
    """Product in F2[X]/(X^128+X^7+X^2+X+1); bit i is the coefficient of X^i."""
    _fe(a)
    _fe(b)
    if not a or not b:
        return 0
    if a == 1:
        return b
    if b == 1:
        return a
    table = [0] * 16
    for k in range(1, 16):
        table[k] = (table[k >> 1] << 1) ^ (a if k & 1 else 0)
    product, shift = 0, 0
    while b:
        nibble = b & 15
        if nibble:
            product ^= table[nibble] << shift
        b >>= 4
        shift += 4
    for _ in range(2):  # X^128 = X^7 + X^2 + X + 1; two folds suffice (deg <= 254)
        high = product >> 128
        if not high:
            break
        product = (product & _M128) ^ high ^ (high << 1) ^ (high << 2) ^ (high << 7)
    return product


def eq_table(point):
    """eq(point, x) for all x, little-endian: bit l of the index is x_l."""
    table = [1]
    for r in point:
        r = _fe(r)
        table = [gf_mul(v, r ^ 1) for v in table] + [gf_mul(v, r) for v in table]
    return table


def eq_eval(r, x):
    """eq(r, x) for field points r and x: prod_l (r_l x_l + (1+r_l)(1+x_l))."""
    if len(r) != len(x):
        raise ValueError("eq arity")
    out = 1
    for a, b in zip(r, x):
        a, b = _fe(a), _fe(b)
        out = gf_mul(out, gf_mul(a, b) ^ gf_mul(a ^ 1, b ^ 1))
    return out


def _horner(coeffs, r):
    acc = 0
    for c in reversed(coeffs):
        acc = gf_mul(acc, r) ^ c
    return acc


def _hsi_index(h, s, i):
    return h | (s << KIND_BITS) | (i << (KIND_BITS + AMOUNT_BITS))


def contract_output(r_o):
    """Dense public table R(r_o, h, s, i), index h | s<<3 | i<<9 (2^15 F128 values).

    Built by XOR of eq(r_o, o) over the sparse entries; no multiplications.
    """
    if len(r_o) != OUTPUT_BITS:
        raise ValueError("r_o has 6 coordinates")
    eo = eq_table(r_o)
    table = [0] * (1 << SUMMED_HSI)
    for o, h, s, i in tensor():
        table[_hsi_index(h, s, i)] ^= eo[o]
    return table


def evaluate_mle(r_o, eta, sigma, iota):
    """R(r_o, eta, sigma, iota) at general F128 points from the public sparse tensor."""
    if (len(eta), len(sigma), len(iota)) != (KIND_BITS, AMOUNT_BITS, INPUT_BITS):
        raise ValueError("point arity (3, 6, 6)")
    table = contract_output(r_o)
    eh, es, ei = eq_table(eta), eq_table(sigma), eq_table(iota)
    total = 0
    for h in range(KIND_SLOTS):
        for s in range(64):
            inner = 0
            for i in range(64):
                v = table[_hsi_index(h, s, i)]
                if v:
                    inner ^= gf_mul(v, ei[i])
            if inner:
                total ^= gf_mul(gf_mul(eh[h], es[s]), inner)
    return total


def _validate_cycles(cycles):
    if not cycles or len(cycles) & (len(cycles) - 1):
        raise ValueError("cycle count must be a power of two")
    out = []
    for c in cycles:
        out.append((_word(c["q"], KIND_SLOTS, "Q"), _word(c["b"], 64, "B"), _word(c["xa"], 64, "XA")))
    return out


def terminal_claims(cycles, tau, eta, iota):
    """The eight terminal evaluations computed directly from Boolean cycle data.

    Q(tau,eta) = sum_{t,h} eq(tau,t) eq(eta,h) Q_t[h]
    XA(tau,iota) = sum_{t,i} eq(tau,t) eq(iota,i) XA_t[i]
    B_k(tau) = sum_t eq(tau,t) B_k(t),  k = 0..5 (six separate field values)
    """
    data = _validate_cycles(cycles)
    et, eh, ei = eq_table(tau), eq_table(eta), eq_table(iota)
    if len(et) != len(data):
        raise ValueError("tau arity must equal log2(cycles)")
    q_val, x_val, b_val = 0, 0, [0] * AMOUNT_BITS
    for t, (q, b, x) in enumerate(data):
        qh = 0
        for h in range(KIND_SLOTS):
            if (q >> h) & 1:
                qh ^= eh[h]
        xi = 0
        for i in range(64):
            if (x >> i) & 1:
                xi ^= ei[i]
        q_val ^= gf_mul(et[t], qh)
        x_val ^= gf_mul(et[t], xi)
        for k in range(AMOUNT_BITS):
            if (b >> k) & 1:
                b_val[k] ^= et[t]
    return dict(Q=q_val, XA=x_val, B=b_val)


def terminal_product(r_t, r_o, tau, eta, sigma, iota, q_val, xa_val, b_vals):
    """Verifier's final value eq(r_t,tau) R(r_o,eta,sigma,iota) Q XA prod_k(1+sigma_k+B_k)."""
    if len(b_vals) != AMOUNT_BITS:
        raise ValueError("six separate B_k(tau) values are required")
    out = gf_mul(eq_eval(r_t, tau), evaluate_mle(r_o, eta, sigma, iota))
    out = gf_mul(out, gf_mul(_fe(q_val), _fe(xa_val)))
    for k in range(AMOUNT_BITS):
        out = gf_mul(out, 1 ^ _fe(sigma[k]) ^ _fe(b_vals[k]))
    return out


# --------------------------------------------------------------------------
# ANALYSIS-ONLY finite reference sumcheck (coefficient messages)
# --------------------------------------------------------------------------
def analysis_challenges(seed):
    """ANALYSIS ONLY deterministic challenges for tests.

    This is NOT the protocol transcript, domain separation, sampling or
    Fiat-Shamir rule; those are T73/T77 decisions.
    """
    import hashlib
    seed = seed.encode() if isinstance(seed, str) else bytes(seed)

    def challenge(round_index, message):
        h = hashlib.sha256(b"T72-onecycle-ANALYSIS-ONLY-challenge" + seed +
                           round_index.to_bytes(4, "little") +
                           b"".join(_fe(c).to_bytes(16, "little") for c in message))
        return int.from_bytes(h.digest()[:16], "little")
    return challenge


def _lin(f0, f1):
    """f(v) = f0 + v (f0 + f1) as coefficients."""
    return [f0, f0 ^ f1]


def _pmul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for a, ca in enumerate(p):
        if ca:
            for b, cb in enumerate(q):
                if cb:
                    out[a + b] ^= gf_mul(ca, cb)
    return out


def _padd(acc, p, scale=1):
    for j, c in enumerate(p):
        if c:
            acc[j] ^= gf_mul(scale, c) if scale != 1 else c
    return acc


def _fold(table, r):
    return [table[2 * m] ^ gf_mul(r, table[2 * m] ^ table[2 * m + 1]) for m in range(len(table) // 2)]


def _message(coeffs, running, round_index):
    high = coeffs[2:]
    c1 = running
    for c in high:
        c1 ^= c
    if c1 != coeffs[1]:
        raise AssertionError(("prover round inconsistent with running claim", round_index))
    return [coeffs[0]] + high


def reference_prove(cycles, r_t, r_o, challenge):
    """ANALYSIS ONLY: finite reference prover for the degree-9 universal shift sumcheck.

    cycles: 2^nu dicts {q: 8-bit Q kind selector, b: 64-bit DIRECT B word (only
    bits 0..5 enter), xa: 64-bit DIRECT XA}. Variable order: h0..h2, s0..s5,
    i0..i5 (degree 2), then t0..t_{nu-1} (degree 9). Messages are coefficient
    vectors with c1 omitted: degree-2 rounds send [c0, c2]; degree-9 rounds
    send [c0, c2..c9]. No amount one-hot table (64*T) is materialized; the
    public R(r_o,.,.,.) is materialized densely (2^15 F128) for simplicity.
    This is neither a bounded kernel nor a timing model.
    """
    data = _validate_cycles(cycles)
    T = len(data)
    nu = T.bit_length() - 1
    if len(r_t) != nu or len(r_o) != OUTPUT_BITS:
        raise ValueError("r_t has nu coordinates and r_o has 6")
    E = eq_table(r_t)
    eo = eq_table(r_o)
    claim = 0
    for t, (q, b, x) in enumerate(data):
        y, yo = apply(q, b, x), 0
        for o in range(64):
            if (y >> o) & 1:
                yo ^= eo[o]
        claim ^= gf_mul(E[t], yo)

    R = contract_output(r_o)
    b6 = [b & 63 for _, b, _ in data]
    xbits = [[i for i in range(64) if (x >> i) & 1] for _, _, x in data]
    Qt = [[(q >> h) & 1 for h in range(KIND_SLOTS)] for q, _, _ in data]
    Xt = [[(x >> i) & 1 for i in range(64)] for _, _, x in data]
    sb = [1] * T
    running, messages, point = claim, [], []

    def finish(coeffs, round_index):
        nonlocal running
        msg = _message(coeffs, running, round_index)
        r = _fe(challenge(round_index, tuple(msg)))
        messages.append(msg)
        point.append(r)
        running = _horner(coeffs, r)
        return r

    rnd = 0
    # Kind rounds: unbound Boolean s collapses to B_t[0:6]; i is still Boolean.
    for l in range(KIND_BITS):
        coeffs = [0, 0, 0]
        for t in range(T):
            if not E[t]:
                continue
            qt = Qt[t]
            for rest in range(len(qt) // 2):
                q0, q1 = qt[2 * rest], qt[2 * rest + 1]
                if not (q0 or q1):
                    continue
                a0 = a1 = 0
                for i in xbits[t]:
                    idx = (rest << 1) | (b6[t] << (KIND_BITS - l)) | (i << (KIND_BITS + AMOUNT_BITS - l))
                    a0 ^= R[idx]
                    a1 ^= R[idx | 1]
                _padd(coeffs, _pmul(_lin(a0, a1), _lin(q0, q1)), E[t])
        r = finish(coeffs, rnd)
        rnd += 1
        R = _fold(R, r)
        Qt = [_fold(qt, r) for qt in Qt]
    Qs = [qt[0] for qt in Qt]              # Q(t, eta) for Boolean t
    # Amount rounds: factor (1 + s_k + B_k(t)); later s bits collapse to B_t.
    for k in range(AMOUNT_BITS):
        coeffs = [0, 0, 0]
        for t in range(T):
            w = gf_mul(gf_mul(E[t], Qs[t]), sb[t])
            if not w:
                continue
            bk, rest = (b6[t] >> k) & 1, b6[t] >> (k + 1)
            a0 = a1 = 0
            for i in xbits[t]:
                idx = (rest << 1) | (i << (AMOUNT_BITS - k))
                a0 ^= R[idx]
                a1 ^= R[idx | 1]
            _padd(coeffs, _pmul(_lin(a0, a1), _lin(1 ^ bk, bk)), w)
        r = finish(coeffs, rnd)
        rnd += 1
        R = _fold(R, r)
        sb = [gf_mul(sb[t], 1 ^ ((b6[t] >> k) & 1) ^ r) for t in range(T)]
    # Input rounds: R and XA both linear in the bound variable.
    for l in range(INPUT_BITS):
        coeffs = [0, 0, 0]
        for t in range(T):
            w = gf_mul(gf_mul(E[t], Qs[t]), sb[t])
            if not w:
                continue
            xt, acc = Xt[t], [0, 0, 0]
            for rest in range(len(xt) // 2):
                x0, x1 = xt[2 * rest], xt[2 * rest + 1]
                if x0 or x1:
                    _padd(acc, _pmul(_lin(R[2 * rest], R[2 * rest + 1]), _lin(x0, x1)))
            _padd(coeffs, acc, w)
        r = finish(coeffs, rnd)
        rnd += 1
        R = _fold(R, r)
        Xt = [_fold(xt, r) for xt in Xt]
    r_final = R[0]
    eta, sigma = point[0:3], point[3:9]
    # Cycle rounds: nine linear factors per pair; R(r_o,eta,sigma,iota) scales.
    tabs = [list(E), Qs, [xt[0] for xt in Xt]]
    tabs += [[1 ^ sigma[k] ^ ((b6[t] >> k) & 1) for t in range(T)] for k in range(AMOUNT_BITS)]
    for l in range(nu):
        coeffs = [0] * (CYCLE_DEGREE + 1)
        for m in range(len(tabs[0]) // 2):
            poly = [1]
            for tab in tabs:
                poly = _pmul(poly, _lin(tab[2 * m], tab[2 * m + 1]))
            _padd(coeffs, poly)
        coeffs = [gf_mul(r_final, c) for c in coeffs]
        r = finish(coeffs, rnd)
        rnd += 1
        tabs = [_fold(tab, r) for tab in tabs]
    iota, tau = point[9:15], point[15:]
    terminal = dict(Q=tabs[1][0], XA=tabs[2][0],
                    B=[tabs[3 + k][0] ^ 1 ^ sigma[k] for k in range(AMOUNT_BITS)])
    direct = terminal_claims(cycles, tau, eta, iota)
    if direct != terminal:
        raise AssertionError("folded terminal values disagree with direct Boolean-table evaluation")
    expected = terminal_product(r_t, r_o, tau, eta, sigma, iota, terminal["Q"], terminal["XA"], terminal["B"])
    if expected != running:
        raise AssertionError("reference prover final claim mismatch")
    return dict(version=VERSION, analysis_only=True, claim=claim, messages=messages,
                point=dict(eta=eta, sigma=sigma, iota=iota, tau=tau), terminal=terminal,
                final_claim=running, rounds=len(messages),
                coefficients_sent=sum(len(m) for m in messages))


def reference_verify(claim, proof, r_t, r_o, challenge):
    """ANALYSIS ONLY verifier for ``reference_prove`` output.

    Reconstructs c1 = running + sum(c2..cd) in characteristic two, evaluates
    by Horner (no division, zero/one challenges allowed), and checks the final
    value against eq(r_t,tau) R(r_o,eta,sigma,iota) Q XA prod_k(1+sigma_k+B_k).
    Acceptance here is CONDITIONAL on the eight returned terminal claims being
    later bound to the onecycle code Shout (Q) and actual DIRECT G (XA, B_k).
    """
    nu = len(r_t)
    messages = proof["messages"]
    if len(messages) != nu + SUMMED_HSI or len(r_o) != OUTPUT_BITS:
        return dict(accepted=False, reason="round count")
    running, point = _fe(claim), []
    for j, msg in enumerate(messages):
        degree = HSI_DEGREE if j < SUMMED_HSI else CYCLE_DEGREE
        if len(msg) != degree:
            return dict(accepted=False, reason=f"round {j} message length")
        msg = [_fe(c) for c in msg]
        c1 = running
        for c in msg[1:]:
            c1 ^= c
        coeffs = [msg[0], c1] + msg[1:]
        r = _fe(challenge(j, tuple(msg)))
        running = _horner(coeffs, r)
        point.append(r)
    eta, sigma, iota, tau = point[0:3], point[3:9], point[9:15], point[15:]
    term = proof["terminal"]
    if len(term["B"]) != AMOUNT_BITS:
        return dict(accepted=False, reason="six separate B_k terminal values required")
    expected = terminal_product(r_t, r_o, tau, eta, sigma, iota, term["Q"], term["XA"], term["B"])
    outstanding = [dict(claim="Q(tau,eta)", owner="onecycle_code_shout (public q_kind table)", value=term["Q"])]
    outstanding.append(dict(claim="XA(tau,iota)", owner="DIRECT G (c*.xa)", value=term["XA"]))
    outstanding += [dict(claim=f"B_{k}(tau)", owner=f"DIRECT G (c*.b[{k}])", value=term["B"][k])
                    for k in range(AMOUNT_BITS)]
    return dict(accepted=running == expected, final_claim=running, expected=expected,
                point=dict(eta=eta, sigma=sigma, iota=iota, tau=tau),
                outstanding_terminal_claims=outstanding, analysis_only=True)


# --------------------------------------------------------------------------
# Metadata (derived from enumeration and formulas; not measurements)
# --------------------------------------------------------------------------
def metadata(nu=None):
    counts = tensor_counts()
    dense = counts["dense_entries"]
    nnz = counts["sparse_nonzeros"]
    meta = dict(
        version=VERSION, owner="universal_shift_router", production_admission=False,
        kinds=list(KINDS), padded_kinds=[6, 7], kind_selector="Q(t,h): new authenticated Shout read value "
        "(onecycle ROM q_kind, 8 bits, zero-or-one-hot, zero on nonshift rows, bits 6/7 never set)",
        variables=dict(cycle="nu (summed)", kind=KIND_BITS, amount=AMOUNT_BITS, input=INPUT_BITS,
                       output="6 (fixed at r_o by the incoming Y claim; not summed)"),
        boolean_identity="Y(o,t)=sum_{h,s,i} R(o,h,s,i) Q(t,h) XA(t,i) prod_k(1+s_k+B_k(t))",
        random_point_identity="Y(r_t,r_o)=sum_{Boolean t,h,s,i} eq(r_t,t) R(r_o,h,s,i) Q(t,h) XA(t,i) "
                              "prod_k(1+s_k+B_k(t)); NOT a product of input MLEs at r_t",
        degrees=dict(cycle=CYCLE_DEGREE, cycle_factors=["eq(r_t,t)", "Q(t,h)", "XA(t,i)"] +
                     [f"1+s_{k}+B_{k}(t)" for k in range(AMOUNT_BITS)],
                     kind=HSI_DEGREE, amount=HSI_DEGREE, input=HSI_DEGREE),
        rounds="nu+15", tensor=counts,
        storage=dict(dense_boolean_entries=dense, dense_bitpacked_bytes=dense // 8,
                     dense_f128_bytes=dense * 16, sparse_nonzeros=nnz, sparse_coordinate_bits=21,
                     sparse_u32_coordinate_list_bytes=4 * nnz,
                     reference_contracted_table=dict(f128_entries=1 << SUMMED_HSI, bytes=16 << SUMMED_HSI,
                         note="R(r_o,.,.,.) dense in the analysis helper; bounded kernel is later work"),
                     retained_amount_onehot_per_cycle=0,
                     note="no committed or retained 64*T amount one-hot table"),
        codec=dict(field=f"GHASH F128 {F128_MODULUS}, bit i = coefficient of X^i",
                   degree9_round="send c0,c2..c9 (9 values); c1=running_claim+sum(c2..c9)",
                   degree2_round="send c0,c2 (2 values); c1=running_claim+c2",
                   forbidden=["prime-integer interpolation or integer differences/division",
                              "sending only p(0)/p(1)", "multiplicative F128->S162 embedding",
                              "dropping or dividing out zero endpoint claims",
                              "replacing six B_k evaluations by one packed-word evaluation"]),
        terminal=dict(count=8, claims=["Q(tau,eta) through the onecycle public Shout kind table",
                                       "XA(tau,iota) through actual DIRECT G",
                                       "B_k(tau), k=0..5, six separate evaluations through actual DIRECT G "
                                       "at the same tau/copy/context"],
                      verifier_public_work=["eq(r_t,tau)", "R(r_o,eta,sigma,iota) from the public sparse tensor"],
                      retired=["q_amount Shout terminal (no amount selector exists)"]),
        error=dict(per_run="(9nu+30)/2^128: single algebraic round-degree union bound for one sumcheck run",
                   not_claimed=["128-bit whole-protocol security", "Fiat-Shamir/transcript soundness",
                                "claim batching, profiles, nonce/retry, preprocessing, extraction work"]),
        mandatory_unchanged=["two complete independent proof copies",
                             "strict SIS rate 397 / reference estimator 400 / quantum lattice floor 169",
                             "full classical 128-bit work ledger re-derivation (fresh, not inherited)"],
        not_claimed=["bounded fast prover kernel", "timing/speed", "native parameters", "admission"])
    if nu is not None:
        if type(nu) is not int or nu < 0:
            raise ValueError("nu must be a nonnegative int")
        coeffs = CYCLE_DEGREE * nu + HSI_DEGREE * SUMMED_HSI
        static = 4 * nu + HSI_DEGREE * SUMMED_HSI  # degree-4 static Router, same h/s/i domains
        meta["at_nu"] = dict(
            nu=nu, rounds=nu + SUMMED_HSI, coefficients_per_copy=coeffs,
            coefficient_bytes_per_copy=16 * coeffs, copies=2, coefficient_bytes_both_copies=32 * coeffs,
            terminal_values_per_copy=8, error_numerator=coeffs, error_bound=f"{coeffs}/2^128",
            like_for_like_degree4_static_router=dict(
                coefficients_per_copy=static, terminal_values_per_copy=3,
                extra_coefficients_per_copy=coeffs - static, extra_terminal_values_per_copy=5,
                extra_bytes_per_copy=16 * (coeffs - static + 5),
                note="message/terminal sizes only; not proof bytes, not a speed model"))
    return meta


def self_check():
    """Builder self-consistency checks (the independent oracle is separate)."""
    try:
        from . import circuit as cc
    except ImportError:
        import circuit as cc
    import random
    rng = random.Random(0x72)
    for _ in range(64):
        a, b = rng.getrandbits(128), rng.getrandbits(128)
        if gf_mul(a, b) != cc.gf128_mul(a, b):
            raise AssertionError("local F128 multiplier disagrees with circuit.gf128_mul")
    counts = tensor_counts()
    for _ in range(16):
        q, b, x = 1 << rng.randrange(KIND_SLOTS), rng.getrandbits(64), rng.getrandbits(64)
        if apply(q, b, x) != evaluate_boolean(q, b, x):
            raise AssertionError("route evaluator disagrees with chi-product evaluator")
        h = q.bit_length() - 1
        if apply(q, b, x) != semantic(h, b, x):
            raise AssertionError("route evaluator disagrees with integer semantics")
    return dict(gf_mul=True, tensor=counts, evaluators=True)
