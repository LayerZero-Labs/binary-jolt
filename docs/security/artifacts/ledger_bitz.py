#!/usr/bin/env python3
"""T79 BitZ Fiat-Shamir ledger: BitZ milestone A (specs/binary-jolt/bitz.md, M9') on top of the M extension.

The M-extension ledger (ledger_rv64m.py, imported unchanged, with R1, R6 and R3) enumerates every frontend site. BitZ
replaces its IntMul sites and kappa_I (stage 5b) by the product relation of M9':
- fpcheck v1, design A (crates/magnetar/src/subprotocols/fpcheck/prove.rs g_tau/g_round: 2 constraints of degree 2, 6 inputs, with
  the combination): beta_1 || tau (loss l + 1), l rounds (loss 3), rho (loss 1). Its challenges are uniform in
  F_p, p = 2^128 - 2^32 + 22537: a site of loss L grinds the least b with p 2^b >= L 2^128 (one bit more than
  over K exactly when L is a power of two), and a run meets the target iff L_run 2^128 <= p 2^gate;
- BitZ Round 1 (crates/magnetar/src/subprotocols/bitz/mod.rs `prove`) on the 256 2^l bits of (a, b, lo, hi), with
  t = min(r1, l + 8) rows and s = l + 8 - t columns, r1 = 17 the parameter set's (bitz::Profile::SHIPPED, bitz.md M12'):
  the seed (its loss is the integer bound ceil(2^128 kappa_0), ground ceil(128 + log2 kappa_0) bits; kappa_0 from
  bitz/prime.rs `round1_params` in the same f64 operations: the projection bound plus Miller-Rabin's 2^-148 over
  the whole prime search; its exported rate is the fresh-stream one, and the 9/8 kappa_0 weight on a fixed good prime
  stream is asserted within the same grinding: 9 L <= 8 2^b), zeta (loss s), the GKR layers t - 1 .. 0
  (t - level - 1 + s rounds of loss 3 and 2 bits, then beta of loss 1), and the t post-GKR rounds (loss 2, 1 bit);
- then the four word values are sent, so DL-M1's gamma (which ran with kappa_I) is fresh.
Every other site is the M extension's. sigma_L is reported without kappa_0; the single-copy interactive error is
sigma_L / 2^128 + kappa_0.

Self-checks (asserted): the non-M part and P = 0 are the M extension's site for site; for every nonempty P (the 5 classes of
the M extension) and n = 9..32, l = 1..n-1: every site and every run within the per-query target (exactly, per challenge
set); the same for every admitted r1 (bitz::Profile::R1_RANGE = 12..=20, bitz.md M12'); for 17 <= n <= 32 the
closed forms below and 22 multi-site runs, 21 for 9 <= n <= 16, 16 for P = 0; l = n (rv64m.md M4) separately
(check_l_eq_n: every class and, with a pair table, every l', every admitted r1); bitz.md quotes the closed form,
run counts, totals and the kappa_0 of the admitted range's ends.

Output: ledger-bitz.json (its TeX tables are no longer part of the report).
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys
from collections import namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_rv64m as rv64m  # noqa: E402

K_LOG2 = rv64m.K_LOG2
P_FP = 2 ** 128 - 2 ** 32 + 22537   # fp128: fpcheck's challenge field (|C| = p)
BITZ_R1 = 17                        # bitz::Profile::SHIPPED.r1, the parameter set's r1 (bitz.md M12'), capped at l + 8
LOG2_MR_ERROR = -148                # bitz/prime.rs: MAX_CANDIDATES 4^-MR_ROUNDS = 2^12 4^-80
R1_RANGE = range(12, 21)            # bitz::Profile::R1_RANGE: the r1 a BitZ parameter set admits
FULL = rv64m.FULL
MUL, MULHU = rv64m.OPS.index("MUL"), rv64m.OPS.index("MULHU")   # mop bits
PT_BITS = 32                        # design C: committed bits per pair-table slot (P.T, columns.rs)
G_PAIR_BETA = 1                     # mtable::product::G_PAIR_BETA: beta's run holds DL-M1's gamma (loss 2)
G_PAIR_POST = 2                     # mtable::product::pair_bitz_params: post-GKR rounds carry loss 2 + 1
G_MERGE = 1                         # mtable::row_merge::G_MERGE: the single table's row-merge rounds (degree 2)
MAT_LOG = 21                        # bitz::gkr::MAT_LOG (layer 0's round order)


def grind_fp(loss):
    """fpcheck/field.rs grind_bits_fp: the least b with p 2^b >= loss 2^128."""
    b = 0
    while P_FP << b < loss << K_LOG2:
        b += 1
    return b


def within_target(loss, gate, field):
    """L_run / (|C| 2^gate) <= 2^-128, exactly."""
    return loss << K_LOG2 <= (P_FP if field == "Fp" else 1 << K_LOG2) << gate


def rate_log2(loss, gate):
    """log2(L / 2^(128 + gate)), the ledger's per-query rate; None for loss 0 (no bad event: the rate is 0)."""
    return None if loss == 0 else math.log2(loss) - K_LOG2 - gate


# J13.1: the transcript instances. A site without "transcript" is on the main transcript. The M lane and the Trees M
# lane (ledger_jolt.py) are instances of their own: the M lane is seeded from the main transcript after the commitment
# and joined back before DL-B; the Trees M lane is seeded after DL-B and joined back before Mosaic's alpha.
MAIN, M_LANE, TREES_M_LANE = "main", "m lane", "trees m lane"
INSTANCES = (MAIN, M_LANE, TREES_M_LANE)


def instances(lg):
    """The expanded sites per transcript instance, in the order main, the M lane, the Trees M lane (each lane only if
    a site is on it)."""
    ex = list(lg.expanded())
    assert all(s.get("transcript", MAIN) in INSTANCES for s in ex)
    out = [(MAIN, [s for s in ex if s.get("transcript", MAIN) == MAIN])]
    for lane in INSTANCES[1:]:
        sites = [s for s in ex if s.get("transcript", MAIN) == lane]
        out += [(lane, sites)] if sites else []
    return out


# BitZ Round 1 (bitz/prime.rs): kappa_0 and its grinding, in the same f64 operations.
def log2_pi_lower(k):
    ln_x = k * math.log(2)
    return k - math.log2(ln_x) + math.log2(1.0 + 1.0 / ln_x)


def log2_pi_upper(k):
    ln_x = k * math.log(2)
    return k - math.log2(ln_x) + math.log2(1.0 + 1.2762 / ln_x)


def log2_primes_between(a, b):
    hi, lo = log2_pi_lower(b), log2_pi_upper(a)
    return hi + math.log2(1.0 - 2.0 ** (lo - hi))


def round1_params(t, log_bits, log2_q=128):
    """q' uniform among the primes of [2^a, 2^b), b = 128 - t; kappa_0 = floor(log2(N)/a) / L(a,b) + 2^-148, where
    L(a,b) is the Dusart lower bound on the number of primes in the interval, with N = 2^(1 + log_bits + 2 log2_q)
    >= 2 l (q - 1)^2 (BitZ Lemma 4.3); a minimises kappa_0."""
    b = 128 - t
    log2_n = 1 + log_bits + 2 * log2_q
    best = None
    for a in range(max(b // 2, 20), b):
        k = math.log2(max(log2_n // a, 1)) - log2_primes_between(a, b)
        if best is None or k < best[1]:
            best = (a, k)
    a, log2_projection = best
    # A composite q' passes Miller-Rabin with probability at most 2^-148 over the whole search: added to kappa_0.
    log2_kappa0 = math.log2(2.0 ** log2_projection + 2.0 ** LOG2_MR_ERROR)
    return dict(a=a, b=b, log2_kappa0=log2_kappa0, grind_bits=max(0, math.ceil(128.0 + log2_kappa0 + 1e-9)))


# The RV64IMAC protocol's t rule (bitz.md M12', bitz::Profile::t_for): t = clamp(log_bits - s_max, r1, t_max), at most log_bits.
# Wherever a function below takes r1, it takes either an integer (BitZ: t = min(r1, log_bits)) or a TRule.
TRule = namedtuple("TRule", "r1 s_max t_max")


def bitz_t(log_bits, r1=BITZ_R1):
    """BitZ's t on 2^log_bits bits: min(r1, log_bits) for an integer r1 (BitZ), the t rule for a TRule (the RV64IMAC protocol)."""
    if isinstance(r1, TRule):
        return min(log_bits, max(r1.r1, min(r1.t_max, log_bits - r1.s_max)))
    return min(r1, log_bits)


def bitz_shape(l, r1=BITZ_R1):
    """(t, s): t = bitz_t(l + 8, r1) rows of the 256 2^l bits (min(r1, l + 8) in BitZ), s = l + 8 - t columns."""
    t = bitz_t(l + 8, r1)
    return t, l + 8 - t


def shape_bits(l, r1):
    """round1_params' (t, log_bits) at 2^l M rows and r1."""
    t, s = bitz_shape(l, r1)
    return t, t + s


class Ledger(rv64m.Ledger):
    def add(self, stage, role, loss, m=1, rounds=1, degree=None, b=None, fresh=True, note="", field="K",
            kind="site"):
        """rv64m's add with the challenge set (K or Fp) and the kind ("seed": BitZ's Round 1 seed)."""
        if rounds == 0:
            return
        if loss == 0:
            assert not b, "a site of loss 0 has no bad event, so it grinds nothing"
            b = 0
        elif b is None:
            b = rv64m.ceil_log2(loss) if field == "K" else grind_fp(loss)
        if kind == "seed":
            # bitz.md M9': on a fixed good prime stream the seed's first-touch weight is (9/8) kappa_0, within its grinding
            assert 9 * loss <= 8 << b, (stage, role, loss, b)
        self.sites.append(dict(stage=stage, role=role, loss=loss, elements=m, multiplicity=rounds,
                               degree=degree, grind_bits=b, fresh=fresh if rounds == 1 else True,
                               rate_log2=rate_log2(loss, b), field=field, kind=kind, note=note))


def single_shape(l, r1=BITZ_R1):
    """Design C (M16.2): the single table's BitZ shape with a pair table, t = min(bitz_t(l + 8, r1), max(8, l)),
    s = l + 8 - t (mtable::product::table_bitz_params with pairs; BitZ: min(r1, max(8, l)))."""
    t = min(bitz_t(l + 8, r1), max(8, l))
    return t, l + 8 - t


def mul_sites(lg, l, r1=BITZ_R1, shape=None):
    """The product relation of the M table (M9'): fpcheck design A, then BitZ Round 1 with the profile's r1 (shape:
    (t, s), default bitz_shape(l, r1))."""
    st = "M product: fpcheck"
    lg.add(st, "beta_1 and tau in F_p^l (one site)", l + 1, m=l + 1, field="Fp",
           note="l for tau (Schwartz-Zippel, degree l) + 1 for beta; after M-Spartan's final message")
    lg.add(st, "rounds (eq times A B - L and the parity row: degree 3)", 3, rounds=l, degree=3, field="Fp")
    lg.add(st, "rho_1..rho_5 (combination of the 6 input claims)", 1, m=5, field="Fp")
    st = "M product: BitZ"
    t, s = shape or bitz_shape(l, r1)
    r1 = round1_params(t, t + s)
    lg.add(st, f"Round 1 seed (q' among the primes of [2^{r1['a']}, 2^{r1['b']}))",
           math.ceil(2.0 ** (128.0 + r1["log2_kappa0"])), b=r1["grind_bits"], kind="seed",
           note=f"kappa_0 = 2^{r1['log2_kappa0']:.3f}; after mu' and the nonce")
    if s > 0:
        lg.add(st, "zeta (root batch, s column variables)", s, m=s)
    for level in range(t - 1, -1, -1):
        lg.add(st, f"GKR layer {level} rounds", 3, rounds=t - level - 1 + s, degree=3, b=2)
        lg.add(st, f"GKR layer {level} beta", 1, b=0)
    lg.add(st, "post-GKR rounds", 2, rounds=t, degree=2, b=1)


def layer0_order(t, s):
    """bitz::gkr::layer_order at level 0: k_bit = 3 and J = clamp(t - 4 + s - MAT_LOG, 0, t - 4) early row
    rounds, then the s column rounds, then the remaining row rounds (t - 1 in all)."""
    early = 3 + min(max(t - 4 + s - MAT_LOG, 0), t - 4)
    return early, s, t - 1 - early


def pair_sites(lg, lp, r1=BITZ_R1):
    """Design C's pair stage (M16) on the 2^(lp-1) pair rows: fpcheck design A (lp - 1 row variables), BitZ
    Round 1 on the 256 2^(lp-1) bits of (x, y, w_lo, w_hi), the four word values, then beta.

    The kind and operand checks are evaluated at BitZ's output point (f, sigma, r): their combination
    D(sigma, f, r) = sum_i eq(sigma, i) D_i is a fixed multilinear polynomial (it depends on committed data
    only), so each coordinate of that point carries loss 1 more than the round that draws it: the t
    post-GKR rounds (2 + 1, ground 2 bits) and layer 0's s column rounds (3 + 1, within their 2 bits)."""
    st = "M pairs: fpcheck"
    lg.add(st, "beta_1 and tau in F_p^(l'-1) (one site)", lp, m=lp, field="Fp",
           note="l' - 1 for tau + 1 for beta; after M9''s word values")
    lg.add(st, "rounds (eq times X Y - W and the parity row: degree 3)", 3, rounds=lp - 1, degree=3, field="Fp")
    lg.add(st, "rho_1..rho_5 (combination of the 6 input claims)", 1, m=5, field="Fp")
    st = "M pairs: BitZ"
    t, s = bitz_shape(lp - 1, r1)
    rp = round1_params(t, t + s)
    lg.add(st, f"Round 1 seed (q' among the primes of [2^{rp['a']}, 2^{rp['b']}))",
           math.ceil(2.0 ** (128.0 + rp["log2_kappa0"])), b=rp["grind_bits"], kind="seed",
           note=f"kappa_0 = 2^{rp['log2_kappa0']:.3f}; after mu' and the nonce")
    if s > 0:
        lg.add(st, "zeta (root batch, s column variables)", s, m=s)
    for level in range(t - 1, -1, -1):
        if level == 0 and s > 0:
            early, cols, late = layer0_order(t, s)
            lg.add(st, "GKR layer 0 row rounds (first)", 3, rounds=early, degree=3, b=2)
            lg.add(st, "GKR layer 0 column rounds (+1: the operand and kind checks at alpha_c)", 4, rounds=cols,
                   degree=3, b=2)
            lg.add(st, "GKR layer 0 row rounds (rest)", 3, rounds=late, degree=3, b=2)
        else:
            lg.add(st, f"GKR layer {level} rounds", 3, rounds=t - level - 1 + s, degree=3, b=2)
        lg.add(st, f"GKR layer {level} beta", 1, b=0)
    lg.add(st, "post-GKR rounds (+1: the operand and kind checks at beta)", 3, rounds=t, degree=2, b=G_PAIR_POST)
    lg.add("M pairs: 2-to-1", "beta (claims at r||0 and r||1 to one at r||beta; run with DL-M1's gamma)", 1,
           b=G_PAIR_BETA, note="after the four word values")


def frontend_sites(n, l, P=FULL, lp=0, r1=BITZ_R1):
    """rv64m.frontend_sites(n, l, P) with stage 5b replaced by M9' (P != 0, BitZ at r1); DL-M1's gamma is then fresh.
    lp != 0: design C (M16) with a pair table of 2^lp slots (P must hold MUL and MULHU): the pair stage after
    M9' (its beta's run holds DL-M1's gamma), 4 more Router claims, e_p before Trees M (its first gamma
    fresh), the pair table's tree after it, n more Mosaic claims (P.T) and the layout's n_G."""
    assert lp == 0 or (P >> MUL & 1 and P >> MULHU & 1 and rv64m.L_MIN <= lp <= n), (n, l, P, lp)
    old = rv64m.frontend_sites(n, l, P=P)
    lg = Ledger()
    replaced = False
    trees_m = [i for i, x in enumerate(old.sites) if x["stage"] == "Trees M"]
    for i, site in enumerate(old.sites):
        if site["stage"] in ("IntMul", "IntMul output"):
            if not replaced:
                mul_sites(lg, l, r1, single_shape(l, r1) if lp else None)
                if lp:
                    pair_sites(lg, lp, r1)
                replaced = True
            continue
        site = dict(site, field="K", kind="site")
        if site["stage"] == "DL-M1" and site["role"].startswith("gamma"):
            assert not site["fresh"], "DL-M1's gamma ran with kappa_I"
            site["fresh"] = not lp
            if lp:
                site["role"] += " (run with the pair stage's beta)"
        if lp and site["stage"] == "DL-B + M Router" and site["role"].startswith("gamma"):
            site["elements"] += 4
            site["role"] += " + 4 pair claims (PX, PY, PW, PK)"
        if lp and trees_m and i == trees_m[0]:
            assert not site["fresh"]
            site["fresh"] = True
            site["note"] = "e_p (the pair table's part of the Router's final value) precedes it (M16)"
        if lp and l + 3 <= n and site["stage"] == "5.5 store" and lg.sites[-1]["stage"] == "DL-M2":
            # M16.3: the single table's Router claims at one row point; gamma runs with DL-M2's last kappa (no
            # message between; that kappa grinds for its loss + 1).
            k = rv64m.m_claims(P)["router"]
            lg.add("M16 single-table row merge", f"gamma ({k} Router claims; run with DL-M2's last kappa)", 1, m=k, b=0,
                   fresh=False)
            lg.add("M16 single-table row merge", "rounds (eq times the claims' row functions: degree 2)", 2, rounds=l,
                   degree=2, b=G_MERGE, note="then the k values at r* (a message: the store's point stays fresh)")
        if lp and site["stage"] == "7.2 Mosaic":
            if site["role"] == "alpha":
                site["elements"] += n
            else:
                assert site["role"].startswith("rounds"), site["role"]
                site["multiplicity"] = layout(n, l, lp)["n_G"]
        lg.sites.append(site)
        if lp and trees_m and i == trees_m[-1]:
            rv64m.tree_group(lg, "Trees M pair", 2 ** rv64m.ceil_log2(n), 1, lp, first_fresh=True)
    assert replaced == (P != 0), (n, l, P)
    return lg


def layout(n, l, lp=0):
    """rv64m.layout(n, l) with the pair table's P.T (32 bits per slot, 2^lp slots) placed by the same rule
    (columns.rs GLayout::new: sizes descending, ties CPU, M, P.T; PI last)."""
    if not lp:
        return rv64m.layout(n, l)
    comps = [(name, bits << n, 0, i) for i, (name, bits) in enumerate(rv64m.CPU_COMPONENTS)]
    if l:
        comps += [(name, bits << l, 1, i) for i, (name, bits) in enumerate(rv64m.M_COMPONENTS)]
    comps.append(("P.T", PT_BITS << lp, 2, 0))
    comps.sort(key=lambda c: (-c[1], c[2], c[3]))
    base = 0
    for name, size, _, _ in comps + [("PI", rv64m.PI_BITS, 3, 0)]:
        base = -(-base // size) * size
        base += size
    n_g = rv64m.ceil_log2(base)
    return dict(used_bits=base, n_G=n_g, log_carriers=n_g - 7, crosses=(n_g > n + 8))


def runs(lg, split=None):
    """The squeeze runs, per transcript instance (main, then the M lane, then the Trees M lane): a fresh round, and the
    first round of an instance, starts a run; a run never crosses instances. With split, a round for which split is
    true starts a run as well (a label absorbed right before it: the physical addresses of ledger_jolt.physical_runs)."""
    out = []
    for transcript, ex in instances(lg):
        start = len(out)
        for s in ex:
            if len(out) > start and not s["fresh"] and not (split and split(s)):
                assert out[-1]["field"] == s["field"], s
                out[-1]["sites"].append(f'{s["stage"]}: {s["role"]}')
                out[-1]["loss"] += s["loss"]
            else:
                out.append(dict(sites=[f'{s["stage"]}: {s["role"]}'], loss=s["loss"], gate=s["grind_bits"],
                                field=s["field"], transcript=transcript))
    for r in out:
        r["rate_log2"] = rate_log2(r["loss"], r["gate"])
        r["within_target"] = within_target(r["loss"], r["gate"], r["field"])
    return out


def summary(lg):
    ex = list(lg.expanded())
    rs = runs(lg)
    multi = [r for r in rs if len(r["sites"]) > 1]
    sigma = sum(s["loss"] for s in ex if s["kind"] != "seed")
    seeds = [s for s in ex if s["kind"] == "seed"]
    kappa0 = sum(2.0 ** (math.log2(s["loss"]) - K_LOG2) for s in seeds)
    return dict(site_count=len(ex), sigma_L=sigma, kappa0_log2=math.log2(kappa0) if seeds else None,
                sigma_L_error_log2=math.log2(sigma) - K_LOG2,
                interactive_error_log2=math.log2(sigma * 2.0 ** -K_LOG2 + kappa0),
                all_runs_within_target=all(r["within_target"] for r in rs),
                sites_with_grinding=sum(1 for s in ex if s["grind_bits"] >= 1),
                grinding_work_sum_2b=sum(2 ** s["grind_bits"] for s in ex if s["grind_bits"] >= 1),
                challenge_elements=sum(s["elements"] for s in ex),
                fp_sites=sum(1 for s in ex if s["field"] == "Fp"),
                non_fresh_sites=sum(1 for s in ex if not s["fresh"]),
                multi_site_runs=len(multi),
                max_run_rate_log2=max(r["rate_log2"] for r in rs if r["rate_log2"] is not None),
                multi_site_squeeze_runs=[dict(sites=r["sites"], loss=r["loss"], gate_bits=r["gate"],
                                              rate_log2=r["rate_log2"]) for r in multi])


def bitz_loss(t, s):
    """BitZ's sigma_L at shape (t, s) (without kappa_0): zeta s, the GKR 3 (t(t - 1)/2 + t s), the betas t and
    the post-GKR rounds 2t."""
    return s + 3 * (t * (t - 1) // 2 + t * s) + 3 * t


def product_loss(l, shape=None, r1=BITZ_R1):
    """sigma_L of M9' (without kappa_0): fpcheck 4l + 2, BitZ s + 3 (t(t - 1)/2 + t s) + 3t."""
    t, s = shape or bitz_shape(l, r1)
    return 4 * l + 2 + bitz_loss(t, s)


def closed_form(n, l, P=FULL, r1=BITZ_R1):
    """sigma_L (without kappa_0), 17 <= n <= 32: the M extension's closed form with IntMul's 41l + 107 and kappa_I's 6
    replaced by M9': 103n + 29l + 565 + bitz_loss(t, s) + 2[l >= n - 4] at BitZ's shape, i.e. 103n + 81l + 556
    + 2[l >= n - 4] for l >= 9 at t = 17, 103n + 29l + 565 + 3t(t + 1)/2 + 2[l >= n - 4] for l <= 9 (t = l + 8);
    minus 4 without a division; + 2 at l = n (n_G = n + 10: one more Mosaic round); 103n + 422 for P = 0."""
    if P == 0:
        return rv64m.closed_form(n, l, P)
    t, s = bitz_shape(l, r1)
    return (103 * n + 29 * l + 565 + bitz_loss(t, s) + 2 * (l >= n - 4) + 2 * (l == n)
            - 4 * (not rv64m.has(P, rv64m.DV)))


def pair_loss(lp, r1=BITZ_R1):
    """sigma_L of the pair stage (without kappa_0): fpcheck 4 lp - 2, BitZ 2s + 3 (t(t - 1)/2 + t s) + 4t
    (t = bitz_t(lp + 7, r1), s = lp + 7 - t), beta 1; 57 lp - 55 at t = 17."""
    t, s = bitz_shape(lp - 1, r1)
    return 4 * lp - 2 + 2 * s + 3 * (t * (t - 1) // 2 + t * s) + 4 * t + 1


def closed_form_pairs(n, l, lp, P=FULL, r1=BITZ_R1):
    """sigma_L (without the kappa_0's), 17 <= n <= 32, with a pair table: closed_form(n, l) with its crossing
    terms 2[l >= n - 4] + 2[l = n] replaced by 2(n_G - n - 8) of the layout with P.T, plus the pair stage's pair_loss(lp)
    (57 lp - 55 at t = 17, lp >= 10), the pair table's tree (D = 32: 40 + 15 lp) and the single table's row merge
    (1 + 2l, while l <= n - 3): 72 lp - 15 + (2l + 1)[l <= n - 3] in all at t = 17."""
    assert 17 <= n <= 32
    v = closed_form(n, l, P, r1) - 2 * (l >= n - 4) - 2 * (l == n) + 2 * (layout(n, l, lp)["n_G"] - n - 8)
    v += product_loss(l, single_shape(l, r1)) - product_loss(l, r1=r1)
    return v + pair_loss(lp, r1) + 40 + 15 * lp + (1 + 2 * l) * (l + 3 <= n)


def pair_proof_elements(lp, r1=BITZ_R1):
    """K-sized words the pair stage sends: proof_elements(lp - 1) (fpcheck, BitZ, the four word values) and e_p."""
    return proof_elements(lp - 1, r1) + 1


def proof_elements(l, r1=BITZ_R1):
    """K-sized words M9' sends (16 bytes each, nonces apart): fpcheck 3l + 6; BitZ mu' 3, the folds 2^s,
    GKR 3 (t(t - 1)/2 + t s) + 2t, post-GKR 2t + 1; the word values 4. IntMul and kappa_I: 39l + 518."""
    t, s = bitz_shape(l, r1)
    return 3 * l + 6 + 3 + 2 ** s + 3 * (t * (t - 1) // 2 + t * s) + 2 * t + 2 * t + 1 + 4


def verifier_cost(l, r1=BITZ_R1):
    """What M9''s verifier computes beyond its sumchecks at 2^l M rows: 2^t row images and 2^s fold images
    (fixed-base exponentiations in K), and it reads the 2^s folds (16 bytes each)."""
    t, s = bitz_shape(l, r1)
    return dict(t=t, s=s, exponentiations=2 ** t + 2 ** s, fold_bytes=16 * 2 ** s,
                proof_elements=proof_elements(l, r1))


def check_profile_range(classes, profiles=R1_RANGE):
    """Every admitted r1 (R1_RANGE, or the given profiles: integers or TRules): every site and every run within the
    per-query target (grinding counted) for every nonempty P class and n = 9..32, l = 1..n-1; and with a pair table
    (design C, M16: the pair stage at t = bitz_t(l' + 7, r1), the single table at t = min(bitz_t(l + 8, r1),
    max(8, l))) for P in {full set, {MUL, MULHU}}, n = 9..32, l = L_MIN..n-1, l' = L_MIN..n. Returns (runs checked,
    worst run rate log2)."""
    checked, worst = 0, -1e9

    def check(lg, where):
        nonlocal checked, worst
        assert all(rv64m_site_ok(x) for x in lg.sites), where
        for r in runs(lg):
            assert r["within_target"], (where, r["sites"][:2])
            checked += 1
            worst = max(worst, r["rate_log2"])

    for r1 in profiles:
        for members in classes.values():
            for n in range(9, 33):
                for l in range(1, n):
                    check(frontend_sites(n, l, P=members[0], r1=r1), (r1, n, l, members[0]))
        for P in (FULL, 0x0009):
            for n in range(9, 33):
                for l in range(rv64m.L_MIN, n):
                    for lp in range(rv64m.L_MIN, n + 1):
                        check(frontend_sites(n, l, P=P, lp=lp, r1=r1), (r1, n, l, P, lp))
    return checked, worst


def check_l_eq_n(classes, profiles=R1_RANGE):
    """l = n (more than T/2 M cycles, rv64m.md M4): N = 2^(n+3) (n_G = n + 10, one more Mosaic round). For every
    admitted r1 (profiles), n = 9..32, every nonempty P class and, with a pair table, P in {full set, {MUL, MULHU}}
    and every lp in L_MIN..n: every site and every run within the per-query target; at r1 = BITZ_R1 also
    check_frontend's run counts and closed forms (closed_form's 2[l = n], closed_form_pairs). Returns
    (configurations, runs checked, worst run rate log2)."""
    configs, checked, worst = 0, 0, -1e9

    def check(n, P, lp, r1):
        nonlocal configs, checked, worst
        assert layout(n, n, lp)["n_G"] == n + 10, (n, lp)
        lg = frontend_sites(n, n, P=P, lp=lp, r1=r1)
        assert all(rv64m_site_ok(x) for x in lg.sites), (r1, n, P, lp)
        for r in runs(lg):
            assert r["within_target"], ((r1, n, P, lp), r["sites"][:2])
            checked += 1
            worst = max(worst, r["rate_log2"])
        if r1 == BITZ_R1:
            check_frontend(n, n, P, lg, summary(lg), lp)
        configs += 1

    for r1 in profiles:
        for members in classes.values():
            for n in range(9, 33):
                check(n, members[0], 0, r1)
        for P in (FULL, 0x0009):
            for n in range(9, 33):
                for lp in range(rv64m.L_MIN, n + 1):
                    check(n, P, lp, r1)
    return configs, checked, worst


# Design C census configurations (n, l, P, lp) of crates/magnetar/tests/fs_census_rv64imac.rs (removed with the raw
# RV64IMAC proof path): bignum-mul's op set with
# every M operation paired (an all-padding single table), and the full set with single operations too.
CENSUS_PAIRS = [(12, 8, 0x0009, 10), (12, 11, FULL, 9)]


def check_frontend(n, l, P, lg, s, lp=0):
    assert s["all_runs_within_target"], (n, l, P, lp)
    assert all(rv64m_site_ok(x) for x in lg.sites), (n, l, P, lp)
    if lp:
        # Runs: -1 (kappa_4 and Trees M's gamma: e_p between), +1 (beta, DL-M1's gamma), +1 (DL-M2's last kappa, the
        # row merge's gamma; only with the merge, l <= n - 3), + the pair tree's d - 1.
        d = rv64m.ceil_log2(n)
        want = (22 if n >= 17 else 21) + d - 1 + (l + 3 <= n)
        assert s["multi_site_runs"] == want, (n, l, P, lp, s["multi_site_runs"])
        if 17 <= n <= 32 and lp >= 10:
            assert s["sigma_L"] == closed_form_pairs(n, l, lp, P), (n, l, lp, s["sigma_L"])
            t, s_ = bitz_shape(lp - 1)
            assert pair_loss(lp) == 57 * lp - 55 and t == BITZ_R1
        return
    if 17 <= n <= 32:
        assert s["sigma_L"] == closed_form(n, l, P), (n, l, P, s["sigma_L"])
        assert s["multi_site_runs"] == (16 if P == 0 else 22), (n, l, P, s["multi_site_runs"])
    elif 9 <= n <= 16 and P != 0:
        assert s["multi_site_runs"] == 21, (n, l, P, s["multi_site_runs"])


def rv64m_site_ok(x):
    return within_target(x["loss"], x["grind_bits"], x["field"])


def check_against_rv64m():
    """Outside stage 5b (and DL-M1's gamma freshness) BitZ is M-extension site for site; P = 0 is identical."""
    for n in range(9, 33):
        for l, P in [(0, 0)] + [(l, FULL) for l in range(1, n)]:
            old = [s for s in rv64m.frontend_sites(n, l, P=P).expanded() if s["stage"] not in ("IntMul", "IntMul output")]
            new = [s for s in frontend_sites(n, l, P=P).expanded() if not s["stage"].startswith("M product")]
            assert len(old) == len(new), (n, l, P)
            for a, b in zip(old, new):
                b = dict(b)
                if b["stage"] == "DL-M1" and b["role"].startswith("gamma"):
                    b["fresh"] = False
                assert {k: a[k] for k in a} == {k: b[k] for k in a}, (n, l, P, a["role"])
            if 17 <= n <= 32 and P:
                t, s = bitz_shape(l)
                assert closed_form(n, l, P) == rv64m.closed_form(n, l, P) - (41 * l + 107) - 6 + product_loss(l), (n, l)


def entry_for(n, l, P, pcs, with_sites, lp=0):
    lg = frontend_sites(n, l, P=P, lp=lp)
    s = summary(lg)
    check_frontend(n, l, P, lg, s, lp)
    lay = layout(n, l, lp)
    p = pcs[str(lay["log_carriers"])]
    comb = 2.0 ** s["interactive_error_log2"] + p["interactive_error_num"] / p["interactive_error_den"]
    e = dict(layout=lay, summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"},
             pcs=dict(log_carriers=lay["log_carriers"], interactive_error_log2=p["interactive_error_log2"]),
             combined_interactive_log2=math.log2(comb))
    if P != 0:
        t, s_ = bitz_shape(l)
        e["product"] = dict(t=t, s=s_, round1=round1_params(t, t + s_), sigma_L=product_loss(l),
                            proof_elements=proof_elements(l), intmul_proof_elements=39 * l + 518)
    if lp:
        t, s_ = bitz_shape(lp - 1)
        e["pairs"] = dict(lp=lp, t=t, s=s_, round1=round1_params(t, t + s_), sigma_L=pair_loss(lp),
                          tree_sigma_L=sum(x["loss"] * x["multiplicity"] for x in lg.sites
                                           if x["stage"] == "Trees M pair"),
                          proof_elements=pair_proof_elements(lp))
    if with_sites:
        e["sites"] = lg.sites
        e["multi_site_squeeze_runs"] = s["multi_site_squeeze_runs"]
    return e


def headline(out):
    """The figures delta-bitz.tex and bitz.md quote, as TeX macros (name -> text)."""
    a = closed_form(18, 10) - closed_form(17, 10)
    b = closed_form(17, 11) - closed_form(17, 10)
    c = closed_form(17, 10) - 17 * a - 10 * b
    assert all(closed_form(n, l) == a * n + b * l + c + 2 * (l >= n - 4) for n in range(17, 33) for l in range(9, n))
    census = {(e["n"], e["l"], e["P"]): e["summary"] for e in out["census"] if not e["lp"]}
    e2220, e2422 = out["frontend"][22][20], out["frontend"][24][22]
    s2220 = e2220["summary"]
    r17 = round1_params(17, 30)
    m_ops = [e for d in out["frontend"].values() for l, e in d.items() if l >= rv64m.L_MIN]
    m_ops += [e for key, d in out["op_sets"].items() if key != "0000" for dl in d.values() for l, e in dl.items()
              if l >= rv64m.L_MIN]
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    return dict(vbzCfN=a, vbzCfL=b, vbzCfC=c,
                vbzRuns=s2220["multi_site_runs"], vbzRunsSmall=census[(12, 8, "1fff")]["multi_site_runs"],
                vbzSmallEight=census[(12, 8, "1fff")]["sigma_L"], vbzSmallEleven=census[(12, 11, "1fff")]["sigma_L"],
                vbzSigmaTT=s2220["sigma_L"], vbzSigmaErrTT=f2(s2220["sigma_L_error_log2"]),
                vbzErrTT=f2(s2220["interactive_error_log2"]), vbzGrindTT=s2220["grinding_work_sum_2b"],
                vbzKappaSeventeen=f2(r17["log2_kappa0"]), vbzSeedGrindSeventeen=r17["grind_bits"],
                vbzSeedA=r17["a"], vbzSeedB=r17["b"],
                vbzKappaSixteen=f2(round1_params(16, 24)["log2_kappa0"]),
                vbzSeedGrindSixteen=round1_params(16, 24)["grind_bits"],
                vbzFeLo=f2(min(e["summary"]["interactive_error_log2"] for e in m_ops)),
                vbzFeHi=f2(max(e["summary"]["interactive_error_log2"] for e in m_ops)),
                vbzCoLo=f2(min(e["combined_interactive_log2"] for e in m_ops)),
                vbzCoHi=f2(max(e["combined_interactive_log2"] for e in m_ops)),
                vbzElemsTT=e2220["product"]["proof_elements"], vbzElemsTTF=e2422["product"]["proof_elements"],
                vbzIntmulTT=e2220["product"]["intmul_proof_elements"],
                vbzIntmulTTF=e2422["product"]["intmul_proof_elements"],
                vbzProductTT=e2220["product"]["sigma_L"],
                vbzErrThreeThree=f2(rv64m.summary(rv64m.frontend_sites(22, 20))["interactive_error_log2"]),
                vbzRangeLo=min(R1_RANGE), vbzRangeHi=max(R1_RANGE),
                vbzKappaRangeLo=f2(round1_params(*shape_bits(20, min(R1_RANGE)))["log2_kappa0"]),
                vbzSeedRangeLo=round1_params(*shape_bits(20, min(R1_RANGE)))["grind_bits"],
                vbzKappaRangeHi=f2(round1_params(*shape_bits(20, max(R1_RANGE)))["log2_kappa0"]),
                vbzSeedRangeHi=round1_params(*shape_bits(20, max(R1_RANGE)))["grind_bits"],
                vbzRangeRuns=f'{out["profile_range"]["runs_checked"]:,}',
                vbzMaxS=out["verifier_cost"]["31"]["s"],
                vbzMaxExps=f'{out["verifier_cost"]["31"]["exponentiations"]:,}',
                vbzMaxFoldMiB=out["verifier_cost"]["31"]["fold_bytes"] // 2 ** 20,
                vbzMaxElems=f'{out["verifier_cost"]["31"]["proof_elements"]:,}',
                vbzMaxMiB=f'{16 * out["verifier_cost"]["31"]["proof_elements"] / 2 ** 20:.1f}',
                **pair_headline(out))


def pair_headline(out):
    """Design C's figures (M16): the pair stage's and tree's closed forms, runs and bignum-mul's shape."""
    pa, pb = pair_loss(11) - pair_loss(10), pair_loss(10) - 10 * (pair_loss(11) - pair_loss(10))
    assert all(pair_loss(lp) == pa * lp + pb for lp in range(10, 33))
    big = out["pairs"][24][22]
    small = {(e["n"], e["l"], e["lp"]): e["summary"] for e in out["census"] if e["lp"]}
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    return dict(vbcPairA=pa, vbcPairB=-pb, vbcRuns=big["summary"]["multi_site_runs"],
                vbcRunsSmall=small[(12, 8, 10)]["multi_site_runs"],
                vbcTree=big["pairs"]["tree_sigma_L"], vbcSigmaBig=big["summary"]["sigma_L"],
                vbcSigmaErrBig=f2(big["summary"]["sigma_L_error_log2"]),
                vbcErrBig=f2(big["summary"]["interactive_error_log2"]), vbcPairBig=big["pairs"]["sigma_L"],
                vbcNgBig=big["layout"]["n_G"], vbcLogNBig=big["layout"]["log_carriers"],
                vbcElemsBig=big["pairs"]["proof_elements"], vbcCoBig=f2(big["combined_interactive_log2"]),
                vbcCensusA=small[(12, 8, 10)]["sigma_L"], vbcCensusB=small[(12, 11, 9)]["sigma_L"])


def check_quotes(h):
    """bitz.md's quotes of this ledger's figures, verbatim.

    The spec gives current values only. The figures of this ledger that hold unchanged in the RV64IMAC protocol are
    quoted below. The superseded ones are quoted nowhere, and the spec gives the current values from ledger-rv64imac.json:
    - the closed form (vbzCf*), ΣL at (22, 20) (vbzSigmaTT) and the n = 12 totals (vbzSmall*): M13′ gives the RV64IMAC
      protocol's closed forms and ΣL = 4450 at (22, 20) (as rv64imac.md C7 does, where ledger_rv64imac.py checks them);
    - the costs at ℓ = 31 without the t rule (vbzMaxS, vbzMaxExps, vbzMaxFoldMiB, vbzMaxElems, vbzMaxMiB): M12′'s t
      rule bounds the folds (s ≤ 13 up to 2^36 bits), and rv64imac.md C7 gives the largest stages' words;
    - the runs checked over the admitted r₁ (vbzRangeRuns): M12′ gives the count with the t rule;
    - the M extension's error beside κ₀ (vbzErrThreeThree): M13′ states the current error only;
    - design C's ΣL and its error at bignum-mul's shape (vbcSigmaBig, vbcSigmaErrBig): M16.5 gives the closed form.
    """
    with open(os.path.join(HERE, "..", "..", "..", "specs", "binary-jolt", "bitz.md"), encoding="utf-8") as f:
        text = f.read()
    for q in [f"**{h['vbzRuns']}** multi-site runs for 17 ≤ n ≤ 32", f"**{h['vbzRunsSmall']}** for 9 ≤ n ≤ 16",
              f"κ₀ = 2^{h['vbzKappaSeventeen']}, so the seed grinds {h['vbzSeedGrindSeventeen']} bits",
              f"At t = 16 (ℓ = 8): 2^{h['vbzKappaSixteen']}, {h['vbzSeedGrindSixteen']} bits",
              f"r₁ ∈ [{h['vbzRangeLo']}, {h['vbzRangeHi']}]",
              f"r₁ = {h['vbzRangeLo']}: κ₀ = 2^{h['vbzKappaRangeLo']}, {h['vbzSeedRangeLo']} grinding bits",
              f"r₁ = {h['vbzRangeHi']}: κ₀ = 2^{h['vbzKappaRangeHi']}, {h['vbzSeedRangeHi']} grinding bits",
              # M16 (design C)
              f"**{h['vbcRuns']}** multi-site runs for 17 ≤ n ≤ 32 and **{h['vbcRunsSmall']}** for\n9 ≤ n ≤ 16",
              f"**{h['vbcPairA']}ℓ′ − {h['vbcPairB']}** at t = 17",
              f"interactive error is 2^{h['vbcErrBig']}",
              f"n_G = {h['vbcNgBig']} and N = 2^{h['vbcLogNBig']}",
              f"{h['vbcElemsBig']:,} elements at ℓ′ = 22"]:
        assert q in text, ("bitz.md", q)


def main():
    check_against_rv64m()
    pcs = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(rv64m.opset_signature(P), []).append(P)
    assert len(classes) == 5
    for members in classes.values():
        rep = members[0]
        for n in range(9, 33):
            for l in range(1, n):
                lg = frontend_sites(n, l, P=rep)
                check_frontend(n, l, rep, lg, summary(lg))
    for n in range(9, 33):
        lg = frontend_sites(n, 0, P=0)
        check_frontend(n, 0, 0, lg, summary(lg))
    # Design C: every P with MUL and MULHU (the full set and bignum-mul's), l in [L_MIN, n - 1], lp in [L_MIN, n].
    for P in (FULL, 0x0009):
        for n in range(9, 33):
            for l in range(rv64m.L_MIN, n):
                for lp in range(rv64m.L_MIN, n + 1):
                    lg = frontend_sites(n, l, P=P, lp=lp)
                    check_frontend(n, l, P, lg, summary(lg), lp)
    range_runs, range_worst = check_profile_range(classes)
    l_eq_n = check_l_eq_n(classes)

    out = dict(version="BitZ milestone A: M-extension (ledger_rv64m.py: R1, R6, R3) with the M product relation by fpcheck "
                       "design A and BitZ Round 1 at r1 = 17 (M9'), replacing IntMul and kappa_I",
               target="per-query rate L_run/(|C| 2^gate) <= 2^-128 for every squeeze run (|C| = 2^128 over K, p over F_p)",
               bitz_r1=BITZ_R1, p_fp=str(P_FP),
               closed_form=dict(full="sigma_L (without kappa_0) = 103n + 81l + 556 + 2[l >= n-4] (17 <= n <= 32, "
                                     "9 <= l <= n-1; t = 17), 103n + 29l + 565 + 3t(t+1)/2 + 2[l >= n-4] with "
                                     "t = l + 8 (1 <= l <= 9); minus 4 without a division; 103n + 422 for P = 0",
                                kappa0="Round 1: kappa_0 = round1_params(t, l + 8), ground ceil(128 + log2 kappa_0) "
                                       "bits; single-copy error sigma_L / 2^128 + kappa_0",
                                runs="22 multi-site runs (17 <= n <= 32), 21 (9 <= n <= 16), 16 for P = 0"),
               bitz_profile="r1 = 17, Round 1 (the selected profile): fields of the parameter set (bitz.md M12'), not of "
                            "the process; admitted r1 in 12..=20, Round 1 only",
               verifier_cost={str(l): verifier_cost(l) for l in (8, 20, 22, 24, 28, 31)},
               profile_range=dict(r1=[min(R1_RANGE), max(R1_RANGE)], runs_checked=range_runs,
                                  worst_run_rate_log2=range_worst,
                                  kappa0_log2_at_22_20={r1: round1_params(*shape_bits(20, r1))["log2_kappa0"]
                                                        for r1 in R1_RANGE},
                                  seed_grind_bits_at_22_20={r1: round1_params(*shape_bits(20, r1))["grind_bits"]
                                                            for r1 in R1_RANGE}),
               frontend={}, op_sets={}, census=[])
    for n in range(17, 25):
        out["frontend"][n] = {l: entry_for(n, l, FULL, pcs, l in (8, n - 4, n - 2)) for l in range(1, n)}
    for key, P in rv64m.OP_SETS.items():
        if P == FULL:
            continue
        out["op_sets"][key] = {n: ({0: entry_for(n, 0, 0, pcs, False)} if P == 0 else
                                   {l: entry_for(n, l, P, pcs, False) for l in range(1, n)})
                               for n in range(17, 25)}
    # Design C: bignum-mul's shape (l = L_MIN, every M operation paired but the setup) for n = 17..24.
    out["pairs"] = {n: {lp: entry_for(n, rv64m.L_MIN, 0x0009, pcs, lp in (n - 2, n - 1), lp)
                        for lp in range(rv64m.L_MIN, n + 1)} for n in range(17, 25)}
    for n, l, P, lp in [c + (0,) for c in rv64m.CENSUS] + CENSUS_PAIRS:
        lg = frontend_sites(n, l, P=P, lp=lp)
        s = summary(lg)
        check_frontend(n, l, P, lg, s, lp)
        out["census"].append(dict(n=n, l=l, P=f"{P:04x}", lp=lp, summary={k: v for k, v in s.items()
                                                                            if k != "multi_site_squeeze_runs"},
                                  sites=lg.sites, multi_site_squeeze_runs=s["multi_site_squeeze_runs"]))
    with open(os.path.join(HERE, "ledger-bitz.json"), "w") as f:
        json.dump(out, f, indent=1)

    sec = os.path.join(os.path.dirname(HERE), "sections")
    rows = []
    for n, l in ((20, 18), (22, 20), (23, 21), (24, 22)):
        e = out["frontend"][n][l]
        s, pr = e["summary"], e["product"]
        rows.append(f'{n}&{l}&{pr["t"]}, {pr["s"]}&{pr["sigma_L"]}&{s["sigma_L"]}&$2^{{{pr["round1"]["log2_kappa0"]:.2f}}}$&'
                    f'{pr["round1"]["grind_bits"]}&$2^{{{s["interactive_error_log2"]:.2f}}}$&'
                    f'{s["multi_site_runs"]}&{pr["proof_elements"]}&{pr["intmul_proof_elements"]}&'
                    f'$2^{{{e["combined_interactive_log2"]:.2f}}}$\\\\')
    head = headline(out)
    check_quotes(head)
    print("ok: M-extension outside stage 5b reproduced (n = 9..32); every nonempty P (5 classes) and P = 0 checked for "
          "n = 9..32, l = 1..n-1 (exact per-set targets); every admitted r1 (12..=20) too "
          f"({range_runs} runs, worst 2^{range_worst:.2f}); l = n: {l_eq_n[0]} configurations, every admitted r1 "
          f"({l_eq_n[1]} runs, worst 2^{l_eq_n[2]:.2f}); bitz.md quotes the ledger")
    print("\n".join(rows))
    print(head)


if __name__ == "__main__":
    sys.exit(main())
