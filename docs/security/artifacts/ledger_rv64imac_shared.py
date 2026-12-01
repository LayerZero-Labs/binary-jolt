"""Fiat-Shamir ledger of the RV64IMAC protocol (specs/binary-jolt/README.md 5.9, fiat-shamir.md, rv64imac.md C7).

ledger_rv64imac.py (imported unchanged) enumerates every site in the separate stage order with the RV64IMAC CPU shape:
kind 1's base (ledger_jolt.py). frontend_sites below orders and replaces those sites as README 5.9 does:
- with M operations CPU Spartan and M-Spartan run as one batched Spartan (README 5.9.6: tau_CPU, tau_M; 5 F2^128 row
  rounds; c_M absorbed; one site (lambda_CPU, lambda_M, beta_cyc) of loss 2 and 1 bit; n cycle rounds; beta_F2; 8 F2 row
  rounds; rho_CPU || rho_M, one site of 12; 11 inner rounds), then the product relation and the pair stage (README 5.9.4);
  the pair stage's beta (1 bit) runs with Next's mu;
- the shared cycle stage (README 5.9.1): Next's mu; the shift, load and store Routers' local rounds (with the store's
  fresh point nu); the bitwise layer's 6 bit rounds (loss 3, 2 bits; the last one runs with the batching coefficients
  when DL-M1's gamma does not come between); with M operations DL-M1's gamma (5 claims), which heads the run
  {gamma, coefficients} of loss 2 and so grinds 1 bit; the batching coefficients (5, or 6 with M operations; one site,
  0 bits); n shared rounds of degree 5 (loss 5, 3 bits), in which Next (2), the shift and load Routers (4), the store
  Router (5), the bitwise layer (3) and DL-M1's zero-extended l rounds (3) run;
- Next's boundary points (loss 4): without M operations RAM Twist's gamma follows them with nothing absorbed between,
  so they head the run {points, gamma} of loss 5 and grind 3 bits; with M operations DL-M1's kappa's follow (kappa_6
  grinds 3 bits), and the points keep 2 bits;
- with M operations DL-M2 inside RAM Twist's read checking (README 5.9.5): DL-M2's gamma (in the run of DL-M1's last
  kappa, kappa_3: 3 + 1), the member coefficient beta (loss 1), which heads the run {beta, RAM Twist's gamma} of loss 2
  and grinds 1 bit; RAM Twist's address rounds at degree 3 (loss 3, 2 bits); DL-M2's kappa's after Val evaluation,
  then the row merge (design C);
- Trees A (README 5.9.2, 5.9.3): the RAM root coefficient (loss 1), which heads the run {root gamma, the lockstep's first
  gamma} of loss 2 and grinds 1 bit; one lockstep batch over the RAM tree (D = 32), the shift amount (8) and the load and
  store offsets (4), deepest first: step s = 0..4 has one gamma over its active trees, s + n rounds of loss 3 and one
  sigma (1 bit); a tree that finished opens its leaves before the next step's gamma (fresh), otherwise that gamma runs
  with the previous sigma;
- DL-A without the bitwise layer; Trees B without merge: the D = 8 group has four trees (RA_1, RA_2 and the two WA
  claims), so DL-C's gamma has 29 claims; with M operations Trees M and the pair tree in one lockstep with Trees B after
  the register Twist (README 5.9.7), whose gamma then runs with DL-B's kappa_4 unless e_p comes between.
Every other site is the base's, with the same loss, grinding and freshness.

As an internal self-check of this derivation, sigma_L(base) - sigma_L = 32n + 22 without M operations (D_max = 32: the
replaced sites sum to 18n + 2(2n + 1) + 30n + 62, the new ones to 5n + 1 + 1 + 15n + 40), and 32n + 22 + (6l - 21) with
M operations (DL-M1's and DL-M2's 3l rounds, RAM Twist's L = 20 address rounds one loss higher, beta's 1), plus 3l + 53
for the batched Spartan and trees_bm_delta for the Trees B and M lockstep.

Self-checks (asserted), for P = 0, every nonempty op-set class (5), n = 9..32, l = 1..n-1, and design C with P in {full
set, {MUL, MULHU}}, l = L_MIN..n-1, l' = L_MIN..n: every site and squeeze run within the per-query target; the grinding
rule at every run head over K (b = ceil(log2 L_run), except a product-tree sigma, 1 bit, and a definition layer's
last kappa_lw, ceil(log2(lw + 1))); the closed forms (17 <= n <= 32) as the specs write them; the run counts; the
derivation against the base; every admitted r1 with the t rule (ledger_rv64imac.check_profile_range on these sites);
fiat-shamir.md's per-stage rows.

Output: ledger-rv64imac-shared.json (with the census list and the t rule's entries). Asserts that fiat-shamir.md,
rv64imac.md C7, rv64m.md M13 and bitz.md quote the closed forms, totals, run counts and runs checked.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_rv64m as rv64m  # noqa: E402
import ledger_bitz as bitz  # noqa: E402
import ledger_rv64imac as rv64imac  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FULL = rv64m.FULL
L_RAM = rv64m.L_RAM
DL_C_CLAIMS = 29                       # 5 Z_b claims + 4 register address trees x 6 leaves
SHARED_DEGREE = 5                      # the store Router's t phase
SHARED = "5.9.1 shared cycle stage"    # the stage label of the shared cycle stage's own sites
# Census configurations (n, l, P, l'), as crates/binary-jolt/tests/fs_census_rv64imac.rs's
# census of the RV64IMAC protocol (ledger-rv64imac-shared.json "census").
CENSUS = [(12, 0, 0, 0), (13, 0, 0, 0), (12, 8, FULL, 0), (12, 11, FULL, 0), (12, 8, 0x0009, 0),
          (12, 11, 0x0040, 0), (12, 11, 0x0020, 0), (12, 8, 0x0009, 10), (12, 11, FULL, 9)]


def site(stage, role, loss, m=1, rounds=1, b=None, fresh=True, degree=None, note=""):
    lg = bitz.Ledger()
    lg.add(stage, role, loss, m=m, rounds=rounds, degree=degree, b=b, fresh=fresh, note=note)
    return lg.sites[0]


def frontend_sites(n, l, P=FULL, lp=0, r1=rv64imac.BITZ_RULE):
    """ledger_rv64imac.frontend_sites(n, l, P, lp, r1) in README 5.9's order with its replaced sites."""
    old = rv64imac.frontend_sites(n, l, P=P, lp=lp, r1=r1).sites
    by = {}
    for s in old:
        by.setdefault(s["stage"], []).append(s)

    def one(stage, prefix):
        hits = [s for s in by[stage] if s["role"].startswith(prefix)]
        assert len(hits) == 1, (stage, prefix, hits)
        return dict(hits[0])

    m_ops = P != 0
    pairs = lp != 0
    lg = bitz.Ledger()
    out = lg.sites
    if m_ops:
        # README 5.9.6: CPU Spartan and M-Spartan batched.
        out.append(one("5.1 Spartan", "tau"))
        out.append(one("M-Spartan", "tau_M"))
        out.append(site("5.9.6 batched Spartan", "F2^128 row rounds (c_M absorbed after the last)", 3, rounds=5, degree=3))
        out.append(site("5.9.6 batched Spartan", "(lambda_CPU, lambda_M, beta_cyc)", 2, m=3, b=1))
        out.append(site("5.9.6 batched Spartan", "cycle rounds", 3, rounds=n, degree=3))
        out.append(site("5.9.6 batched Spartan", "beta_F2", 1, b=0))
        out.append(site("5.9.6 batched Spartan", "F2 row rounds", 3, rounds=8, degree=3))
        out.append(site("5.9.6 batched Spartan", "rho_CPU || rho_M (12)", 1, m=12, b=0))
        out.append(site("5.9.6 batched Spartan", "inner rounds", 2, rounds=11, degree=2))
        out += [s for s in old if s["stage"].startswith("M product") or s["stage"].startswith("M pairs")]
    else:
        out += by["5.1 Spartan"]
    mu = one("5.2 Next", "mu")
    mu["fresh"] = not pairs
    if pairs:
        out[-1] = dict(out[-1], role="beta (claims at r||0 and r||1 to one at r||beta; run with Next's mu)")
    out.append(mu)
    out.append(one("5.3 shift Router", "h, s, i"))
    out.append(one("5.4 load Router", "h, x, a'"))
    out.append(one("5.5 store", "fresh increment point"))
    out.append(one("5.5 store Router", "h, x, a'"))
    out.append(site(SHARED, "bitwise bit rounds (5.10.3 step 2)", 3, rounds=6, degree=3))
    if m_ops:
        g = one("DL-M1", "gamma")
        out.append(dict(g, role="gamma (5 claims; heads the run with the batching coefficients: 2)", grind_bits=1,
                        fresh=True, rate_log2=-129.0))
    out.append(site(SHARED, f"batching coefficients ({5 + m_ops})", 1, m=5 + m_ops, b=0, fresh=False))
    out.append(site(SHARED, "shared cycle rounds", SHARED_DEGREE, rounds=n, degree=SHARED_DEGREE))
    bd = one("5.2 Next", "boundary")
    if not m_ops:
        bd = dict(bd, role="boundary bit points (run with RAM Twist's gamma: 5)", grind_bits=3,
                  rate_log2=math.log2(4) - 128 - 3)
    out.append(bd)
    if m_ops:
        out += [s for s in by["DL-M1"] if s["role"].startswith("kappa")]
        out.append(one("DL-M2", "gamma"))
        out.append(site("DL-M2", "beta (member coefficient; heads the run with RAM Twist's gamma: 2)", 1, b=1))
    ram = by["5.7 RAM Twist"]
    assert [s["role"] for s in ram] == ["read batching gamma", "cycle rounds", "address rounds", "Val-evaluation beta",
                                        "Val-evaluation rounds"]
    out.append(dict(ram[0], fresh=False))
    out.append(ram[1])
    if m_ops:
        out.append(dict(ram[2], role="address rounds (degree 3: DL-M2 a member)", loss=3, degree=3, grind_bits=2,
                        rate_log2=math.log2(3) - 128 - 2))
    else:
        out.append(ram[2])
    out += ram[3:]
    if m_ops:
        out += [s for s in by["DL-M2"] if s["role"].startswith("kappa")]
        out += by.get("M16 single-table row merge", [])
    out.append(site("Trees A", "RAM root coefficient gamma (heads the run with the lockstep's first gamma: 2)", 1, b=1))
    dds = [rv64m.ceil_log2(L_RAM), 3, 2, 2]
    for s_ in range(dds[0]):
        k = sum(1 for d in dds if d > s_)
        k_prev = sum(1 for d in dds if d + 1 > s_)
        out.append(site("Trees A", f"lockstep step {s_} batching gamma ({k} trees)", 1, m=k, b=0,
                        fresh=s_ > 0 and k < k_prev, note="fresh after leaf openings, else in the previous sigma's run"))
        out.append(site("Trees A", f"lockstep step {s_} rounds", 3, rounds=s_ + n, degree=3))
        out.append(site("Trees A", f"lockstep step {s_} sigma", 1, m=k, b=1))
    i = next(j for j, s in enumerate(old) if s["stage"] == "DL-A broadcast")
    lockstep_done = False
    for s in old[i:]:
        if m_ops and s["stage"] in ("Trees M", "Trees M pair"):
            # README 5.9.7: Trees M and the pair tree run in lockstep with Trees B, after register Twist.
            continue
        if m_ops and s["stage"] == "5.6 register Twist" and s["role"].startswith("read/write batching gamma"):
            # It follows DL-B's last kappa_4 with nothing absorbed (run 4 + 1 = 5 within kappa_4's 3 bits), unless the
            # pair table's e_p is sent between.
            s = dict(s, fresh=pairs)
        if m_ops and s["stage"] == "Trees B":
            if not lockstep_done:
                out.extend(trees_bm_lockstep(n, l, lp))
                lockstep_done = True
            continue
        if s["stage"] == "Trees B":
            if s["role"].startswith("tree-merge"):
                continue
            if not s["role"].endswith("rounds"):
                assert s["elements"] == 3, s
                s = dict(s, elements=4)
        elif s["stage"] == "DL-C broadcast" and s["role"].startswith("gamma"):
            s = dict(s, elements=DL_C_CLAIMS, role=f"gamma ({DL_C_CLAIMS} claims)")
        out.append(s)
    return lg


def trees_bm_lockstep(n, l, lp):
    """README 5.9.7: Trees M (D = 2^ceil(log2 n), l row variables), the pair tree (same D, l' variables) and
    Trees B's four D = 8 trees (n variables), deepest first. Step s: Trees B's leaves before step 3's gamma (fresh), else
    the gamma runs with the previous sigma (step 0's is fresh: register Twist's values precede it); one gamma and one
    sigma over the active trees; s + N_s rounds, N_s the most cycle variables of the active trees."""
    d = rv64m.ceil_log2(n)
    trees = [(d, l)] + ([(d, lp)] if lp else []) + [(3, n)] * 4
    sites = []
    for s_ in range(d):
        active = [t for t in trees if t[0] > s_]
        k, k_prev = len(active), sum(1 for t in trees if t[0] + 1 > s_)
        n_s = max(v for _, v in active)
        sites.append(site("Trees B and M", f"lockstep step {s_} batching gamma ({k} trees)", 1, m=k, b=0,
                          fresh=s_ == 0 or k < k_prev))
        sites.append(site("Trees B and M", f"lockstep step {s_} rounds", 3, rounds=s_ + n_s, degree=3))
        sites.append(site("Trees B and M", f"lockstep step {s_} sigma", 1, m=k, b=1))
    return sites


def trees_bm_delta(n, l, lp):
    """sigma_L of Trees M (and the pair tree) and Trees B run apart minus run in one lockstep batch: Trees M's gamma, sigma
    and s + l rounds of Trees B's 3 steps (9l + 15), and with a pair tree its gamma and sigma at every step, its s + l'
    rounds in Trees B's steps and min(s + l, s + l') in the later ones."""
    d = rv64m.ceil_log2(n)
    out = 9 * l + 15
    if lp:
        out += 2 * d + sum(3 * (s + lp) for s in range(3)) + sum(3 * (s + min(l, lp)) for s in range(3, d))
    return out


def delta(n, l, P, lp=0):
    """sigma_L(base) - sigma_L: the derivation's self-check (module docstring)."""
    return 32 * n + 22 + ((6 * l - 21 + 3 * l + 53 + trees_bm_delta(n, l, lp)) if P else 0)


def runs_count(n, l, P, lp):
    """Multi-site squeeze runs: 14 without M operations; 10 + d with them (the batched Spartan has no
    row-challenge-lambda run; Trees B + M in one lockstep) (d = log2 of Trees M's D); a pair table
    adds, while l <= n - 3, DL-M2's kappa_4 with the row merge's gamma (its tree is in the lockstep)."""
    if not P:
        return 14
    d = rv64m.ceil_log2(n)
    # Trees B + M in one lockstep (README 5.9.7): its sigma-gamma runs into every step but step 3 (Trees B's
    # leaves open there), d - 2, replace Trees B's 2 and Trees M's (and the pair tree's) d - 1 each; DL-B's kappa_4 runs
    # with register Twist's gamma instead of Trees M's first (fresh with a pair table, as before).
    return 10 + d + ((l + 3 <= n) if lp else 0)


def grinding_rule_ok(lg):
    """At every run head over K: b = ceil(log2 L_run), but a sigma grinds 1 and a last kappa_lw ceil(log2(lw + 1))."""
    for r, head in zip(bitz.runs(lg), run_heads(lg)):
        if r["field"] != "K" or head["kind"] == "seed":
            continue
        rule = rv64m.ceil_log2(r["loss"])
        fixed = ("sigma" in head["role"] and r["gate"] == 1) or \
                ("kappa" in head["role"] and r["gate"] == rv64m.ceil_log2(head["loss"] + 1))
        if not (r["gate"] == rule or (fixed and r["gate"] >= rule)):
            return False
    return True


def run_heads(lg):
    heads = []
    for s in lg.expanded():
        if not heads or s["fresh"]:
            heads.append(s)
    return heads


def closed_form(n, l, P=FULL):
    """sigma_L (without kappa_0), 17 <= n <= 32, no pair table: 71n + 11l + 502 + bitz_loss(t, s) + 2[l >= n - 4] at the t
    rule's shape (71n + 63l + 493 + 2[l >= n - 4] for 9 <= l <= 22, t = 17), minus 4 without a division; 71n + 406 for
    P = 0. Derived from the separate base: rv64imac.closed_form - delta."""
    return rv64imac.closed_form(n, l, P) - delta(n, l, P)


def closed_form_pairs(n, l, lp, P=FULL):
    """sigma_L (without the kappa_0's), 17 <= n <= 32, with a pair table (bitz.md M16.5): the single table's
    closed_form at its BitZ shape, its crossing term replaced by 2 (n_G - n - 8) of the layout with P.T, plus the pair
    stage's pair_loss(lp) (57 lp - 55 at t = 17), the pair tree's rounds beyond Trees M's in lockstep steps 3 and 4
    (6 max(0, lp - l)) and the row merge's 1 + 2l (while l <= n - 3)."""
    return rv64imac.closed_form_pairs(n, l, lp, P) - delta(n, l, P, lp)


def check_literals():
    """The closed forms as the specs write them (fiat-shamir.md, rv64imac.md C7, rv64m.md M13, bitz.md M13', M16.5)."""
    rule = rv64imac.BITZ_RULE
    for n in range(17, 33):
        assert closed_form(n, 0, 0) == 71 * n + 406, n
        for l in range(1, n):
            t, s_ = bitz.bitz_shape(l, rule)
            want = 71 * n + 11 * l + 502 + bitz.bitz_loss(t, s_) + 2 * (l >= n - 4)
            assert closed_form(n, l) == want, (n, l)
            assert closed_form(n, l, 0x0009) == want - 4, (n, l)
            if 9 <= l <= 22:
                assert closed_form(n, l) == 71 * n + 63 * l + 493 + 2 * (l >= n - 4), (n, l)
        for P in (FULL, 0x0009):
            for l in range(rv64m.L_MIN, n):
                m9 = closed_form(n, l, P) - bitz.product_loss(l, r1=rule) + bitz.product_loss(l, bitz.single_shape(l, rule))
                for lp in range(10, n + 1):
                    want = (m9 - 2 * (l >= n - 4) + 2 * (rv64imac.layout(n, l, lp)["n_G"] - n - 8) + bitz.pair_loss(lp, rule)
                            + 6 * max(0, lp - l) + (1 + 2 * l) * (l + 3 <= n))
                    assert closed_form_pairs(n, l, lp, P) == want, (n, l, lp, P)
                    if bitz.bitz_shape(lp - 1, rule)[0] == 17 and l + 3 <= n:
                        assert want == m9 - 2 * (l >= n - 4) + 2 * (rv64imac.layout(n, l, lp)["n_G"] - n - 8) \
                            + 57 * lp + 2 * l - 54 + 6 * max(0, lp - l), (n, l, lp)


# fiat-shamir.md "Single-copy interactive error": the rows of an image without M operations, as (label, predicate).
STAGE_ROWS = [
    ("Spartan: τ", lambda s: s["stage"] == "5.1 Spartan" and s["role"].startswith("tau")),
    ("Spartan: F2 row phase", lambda s: s["stage"] == "5.1 Spartan" and s["role"].startswith("F2 row")),
    ("Spartan: F128 row phase", lambda s: s["stage"] == "5.1 Spartan" and s["role"].startswith("F128 row")),
    ("Spartan: λ", lambda s: s["stage"] == "5.1 Spartan" and s["role"].startswith("lambda")),
    ("Spartan: cycle phase", lambda s: s["stage"] == "5.1 Spartan" and "cycle-phase" in s["role"]),
    ("Spartan: ρ", lambda s: s["stage"] == "5.1 Spartan" and s["role"].startswith("rho")),
    ("Spartan: inner phase", lambda s: s["stage"] == "5.1 Spartan" and s["role"].startswith("inner")),
    ("Shared cycle stage: Next's μ", lambda s: s["stage"] == "5.2 Next" and s["role"].startswith("mu")),
    ("Shared cycle stage: shift Router local rounds", lambda s: s["stage"] == "5.3 shift Router"),
    ("Shared cycle stage: load Router local rounds", lambda s: s["stage"] == "5.4 load Router"),
    ("Shared cycle stage: fresh point and store Router local rounds", lambda s: s["stage"] in ("5.5 store", "5.5 store Router")),
    ("Shared cycle stage: bitwise bit rounds", lambda s: s["stage"] == SHARED and s["role"].startswith("bitwise")),
    ("Shared cycle stage: coefficients and shared rounds", lambda s: s["stage"] == SHARED and not s["role"].startswith("bitwise")),
    ("Shared cycle stage: Next's boundary points", lambda s: s["stage"] == "5.2 Next" and s["role"].startswith("boundary")),
    ("RAM Twist", lambda s: s["stage"] == "5.7 RAM Twist"),
    ("Trees A: RAM root coefficient", lambda s: s["stage"] == "Trees A" and s["role"].startswith("RAM root")),
    ("Trees A: lockstep (D_max = 32)", lambda s: s["stage"] == "Trees A" and s["role"].startswith("lockstep")),
    ("DL-A: broadcast layer (ramaddr)", lambda s: s["stage"] == "DL-A broadcast"),
    ("DL-B: broadcast layer (xa, b)", lambda s: s["stage"] == "DL-B broadcast"),
    ("Register Twist", lambda s: s["stage"] == "5.6 register Twist"),
    ("Trees B: group D = 8 (RA_1, RA_2, two WA trees)", lambda s: s["stage"] == "Trees B"),
    ("DL-C: broadcast layer", lambda s: s["stage"] == "DL-C broadcast"),
    ("Shout", lambda s: s["stage"] == "5.8 Shout"),
    ("Shout tree, group D = 16", lambda s: s["stage"] == "Shout tree"),
    ("Mosaic", lambda s: s["stage"] == "7.2 Mosaic"),
]


def stage_rows():
    """Per-row sigma_L of an image without M operations, linear in n (checked for n = 17..32): label -> (a, c)."""
    def sums(n):
        out = {label: 0 for label, _ in STAGE_ROWS}
        for s in frontend_sites(n, 0, P=0).sites:
            hits = [label for label, pred in STAGE_ROWS if pred(s)]
            assert len(hits) == 1, (s["stage"], s["role"], hits)
            out[hits[0]] += s["loss"] * s["multiplicity"]
        return out
    s17, s18 = sums(17), sums(18)
    rows = {k: (s18[k] - s17[k], s17[k] - 17 * (s18[k] - s17[k])) for k in s17}
    for n in range(17, 33):
        assert all(v == rows[k][0] * n + rows[k][1] for k, v in sums(n).items()), n
    return rows


def lin(a, c):
    """a n + c as the specs write it."""
    head = "" if a == 0 else ("n" if a == 1 else f"{a}n")
    if not head:
        return str(c)
    return head if c == 0 else f"{head} + {c}"


def check_frontend(n, l, P, lg, s, lp=0):
    """Per configuration (the signature of ledger_rv64imac.check_frontend): runs within target, the grinding rule, the
    run count and, for 17 <= n <= 32, the closed forms."""
    assert s["all_runs_within_target"], (n, l, P, lp)
    assert all(bitz.rv64m_site_ok(x) for x in lg.sites), (n, l, P, lp)
    assert grinding_rule_ok(lg), (n, l, P, lp)
    assert s["multi_site_runs"] == runs_count(n, l, P, lp), (n, l, P, lp, s["multi_site_runs"])
    if 17 <= n <= 32:
        if not lp:
            assert s["sigma_L"] == closed_form(n, l, P), (n, l, P, s["sigma_L"])
        elif lp >= 10:
            assert s["sigma_L"] == closed_form_pairs(n, l, lp, P), (n, l, P, lp, s["sigma_L"])


def check(n, l, P, lp=0):
    lg = frontend_sites(n, l, P=P, lp=lp)
    s = bitz.summary(lg)
    sep = bitz.summary(rv64imac.frontend_sites(n, l, P=P, lp=lp))
    check_frontend(n, l, P, lg, s, lp)
    # Self-check of the derivation against the separate base.
    assert sep["sigma_L"] - s["sigma_L"] == delta(n, l, P, lp), (n, l, P, lp, sep["sigma_L"] - s["sigma_L"])
    return lg, s, sep


def entry(n, l, P, lp=0, with_sites=False):
    lg, s, sep = check(n, l, P, lp)
    e = dict(n=n, l=l, P=f"{P:04x}", lp=lp, summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"},
             base=dict(sigma_L=sep["sigma_L"], sites_with_grinding=sep["sites_with_grinding"],
                       grinding_work_sum_2b=sep["grinding_work_sum_2b"], multi_site_runs=sep["multi_site_runs"]),
             base_minus_sigma_L=sep["sigma_L"] - s["sigma_L"])
    if with_sites:
        e["sites"] = lg.sites
        e["multi_site_squeeze_runs"] = s["multi_site_squeeze_runs"]
    return e


def figures(out):
    """The figures the specs quote (name -> text)."""
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    rv = {n: out["rv64i"][n]["summary"] for n in range(17, 25)}
    ga = rv[18]["sites_with_grinding"] - rv[17]["sites_with_grinding"]
    gc = rv[17]["sites_with_grinding"] - 17 * ga
    assert all(s["sites_with_grinding"] == ga * n + gc for n, s in rv.items()), "grinding sites not linear in n"
    tt = out["full"][22][20]["summary"]
    tr = out["t_rule"]
    return dict(SIGMATT=tt["sigma_L"], GRINDTT=tt["sites_with_grinding"], ERRTT=f2(tt["interactive_error_log2"]),
                SIGMARV=rv[22]["sigma_L"], ERRRV=f2(rv[22]["interactive_error_log2"]),
                TBIGERR=f2(tr["bignum_mul"][30]["summary"]["interactive_error_log2"]),
                TDIVERR=f2(tr["divrem"][30]["summary"]["interactive_error_log2"]),
                RANGE=f'{out["profile_range"]["runs_checked"]:,}', GA=ga, GC=gc, G22=rv[22]["sites_with_grinding"],
                WORK=[rv[n]["grinding_work_sum_2b"] for n in (17, 20, 22, 24)],
                RV=[(n, rv[n]["sigma_L"], f2(rv[n]["interactive_error_log2"])) for n in (17, 20, 22, 24)])


def check_quotes(out):
    """fiat-shamir.md, rv64imac.md C7, rv64m.md M13 and bitz.md (M9', M13', M16.5, M12', M17) quote this ledger's
    figures verbatim (whitespace-insensitive)."""
    h = figures(out)
    norm = lambda s: " ".join(s.split())  # noqa: E731
    cf = ["**71n + 63ℓ + 493 + 2·[ℓ ≥ n − 4]**", "71n + 11ℓ + 502 + Λ(t, s)", "**71n + 406**"]
    rows = stage_rows()
    fs = [f"| {n} | {s} | 2^{e} |" for n, s, e in h["RV"]]
    fs += [f"it is {h['WORK'][0]}, {h['WORK'][1]}, {h['WORK'][2]} and {h['WORK'][3]} hash calls at n = 17, 20, 22 and 24",
           f"There are {h['GA']}n + {h['GC']} sites with b ≥ 1 ({h['G22']} at n = 22)",
           f"({h['RANGE']} runs)", "has 14 runs with more than one site",
           "number 10 + ⌈log2 n⌉ with M operations (15 for 17 ≤ n ≤ 32, 14 for 9 ≤ n ≤ 16), 14 without M operations; "
           "with a pair table 16 and 15", "checks these 14 runs (8 of gate 1, two of gate 2, four of gate 3)",
           "Spartan contributes 4n + 70 in total and the shared cycle stage 6n + 108"] + cf
    a = sum(v[0] for v in rows.values())
    c = sum(v[1] for v in rows.values())
    assert (a, c) == (71, 406), (a, c)
    rv = [f"At (n, ℓ) = (22, 20) ΣL = {h['SIGMATT']}, with {h['GRINDTT']} grinding sites; the single-proof frontend error "
          f"is 2^{h['ERRTT']}", f"ΣL = {h['SIGMARV']} at n = 22 for an RV64I image (no M operations; frontend error "
          f"2^{h['ERRRV']})", "**15** multi-site runs (14 for P = 0)", f"error is 2^{h['TBIGERR']}; divrem's table",
          f"words, error 2^{h['TDIVERR']}", f"{h['RANGE']} squeeze runs, none above 2^-128", "DL-C γ | 29 elements"] + cf
    m = ["multi-site runs: **15** for 17 ≤ n ≤ 32 and 14 for 9 ≤ n ≤ 16", "and 14 for P = 0"] + cf
    bz = ["**15** multi-site runs for 17 ≤ n ≤ 32 and **14** for 9 ≤ n ≤ 16 (14 for P = 0",
          "**71n + 63ℓ + 493 + 2·[ℓ ≥ n − 4]**", "71n + 11ℓ + 502 + Λ(t, s)", "P = 0 has 71n + 406",
          f"At n = 22, ℓ = 20 ΣL = {h['SIGMATT']}", f"+ {h['SIGMATT']}·2^-128",
          "**16** multi-site runs for 17 ≤ n ≤ 32 and **15** for 9 ≤ n ≤ 16",
          "**ΣL = ΣL_M9′(n, ℓ) − 2·[ℓ ≥ n − 4] + 2·(n_G − n − 8) + 57ℓ′ + 2ℓ − 54 + 6·max(0, ℓ′ − ℓ)**",
          f"{h['RANGE']} squeeze runs"]
    spec = os.path.join(ROOT, "specs", "binary-jolt")
    for name, qs in (("fiat-shamir.md", fs), ("rv64imac.md", rv), ("rv64m.md", m), ("bitz.md", bz)):
        with open(os.path.join(spec, name), encoding="utf-8") as f:
            text = f.read()
        for q in qs:
            assert norm(q) in norm(text), (name, q)
        if name == "fiat-shamir.md":
            lines = [x.strip() for x in text.split("\n")]
            for label, (ra, rc) in rows.items():
                hit = [x for x in lines if x.startswith(f"| {label} |")]
                assert len(hit) == 1 and hit[0].endswith(f"| {lin(ra, rc)} |"), (label, lin(ra, rc), hit)


def main():
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(rv64m.opset_signature(P), []).append(P)
    assert len(classes) == 5
    check_literals()
    checked = 0
    for n in range(9, 33):
        check(n, 0, 0)
        checked += 1
        for members in classes.values():
            for l in range(1, n):
                check(n, l, members[0])
                checked += 1
        for P in (FULL, 0x0009):
            for l in range(rv64m.L_MIN, n):
                for lp in range(rv64m.L_MIN, n + 1):
                    check(n, l, P, lp)
                    checked += 1
    range_runs, range_worst = rv64imac.check_profile_range(classes, sites=frontend_sites)
    out = dict(version="the RV64IMAC protocol (README 5.9): ledger_rv64imac.py's sites (the separate stage order, kind 1's "
                       "base) ordered and replaced as README 5.9 and fiat-shamir.md state",
               target="per-query rate L_run/(|C| 2^gate) <= 2^-128 for every squeeze run (|C| = 2^128 over K, p over F_p)",
               closed_form=dict(full="sigma_L (without kappa_0) = 71n + 11l + 502 + bitz_loss(t, s) + 2[l >= n-4] (17 <= n <= 32), "
                                     "i.e. 71n + 63l + 493 + 2[l >= n-4] for 9 <= l <= 22 (t = 17); minus 4 without a "
                                     "division; 71n + 406 for P = 0",
                                pairs="bitz.md M16.5: the single table's closed form at its shape - 2[l >= n-4] + 2(n_G - n - 8) "
                                      "+ pair_loss(l') + 6 max(0, l' - l) + (1 + 2l)[l <= n - 3]",
                                base="sigma_L(separate base) - sigma_L = 32n + 22 without M operations, 32n + 18l + 69 with "
                                     "them (plus the pair tree's term), D_max = 32, L = 20 (self-check)"),
               runs="14 multi-site runs without M operations; 10 + d with them (d = ceil(log2 n)); a pair table adds "
                    "[l <= n - 3]",
               configurations_checked=checked,
               profile_range=dict(r1=[min(bitz.R1_RANGE), max(bitz.R1_RANGE)], t_rule=[rv64imac.S_MAX, rv64imac.T_MAX],
                                  runs_checked=range_runs, worst_run_rate_log2=range_worst),
               stage_rows={k: dict(a=v[0], c=v[1]) for k, v in stage_rows().items()},
               rv64i={n: entry(n, 0, 0) for n in range(17, 25)},
               full={n: {l: entry(n, l, FULL) for l in sorted({8, 20, n - 4, n - 2} & set(range(1, n)))} for n in range(17, 25)},
               pairs={n: {lp: entry(n, rv64m.L_MIN, 0x0009, lp) for lp in (n - 2, n - 1)} for n in range(17, 25)},
               t_rule=dict(bignum_mul={n: rv64imac.t_rule_entry(n, rv64m.L_MIN, 0x0009, n - 2, sites=frontend_sites)
                                       for n in range(17, 33)},
                           divrem={n: rv64imac.t_rule_entry(n, n - 2, rv64imac.DIVREM_P, sites=frontend_sites)
                                   for n in range(17, 33)},
                           largest={n: rv64imac.t_rule_entry(n, n - 1, FULL, sites=frontend_sites) for n in range(17, 33)}),
               census=[entry(n, l, P, lp, True) for n, l, P, lp in CENSUS])
    with open(os.path.join(HERE, "ledger-rv64imac-shared.json"), "w") as f:
        json.dump(out, f, indent=1)
    h = figures(out)
    print({k: v for k, v in h.items()})
    for label, (a, c) in stage_rows().items():
        print(f"  | {label} | ... | {lin(a, c)} |")
    check_quotes(out)
    for n in (17, 20, 22, 24):
        e = out["rv64i"][n]
        print(f"n={n} RV64I sigma_L={e['summary']['sigma_L']} (base {e['base']['sigma_L']}) "
              f"err=2^{e['summary']['interactive_error_log2']:.2f} work={e['summary']['grinding_work_sum_2b']} "
              f"grind_sites={e['summary']['sites_with_grinding']} runs={e['summary']['multi_site_runs']}")
    for n in (20, 22, 24):
        e = out["full"][n][n - 2]
        print(f"n={n} l={n - 2} full sigma_L={e['summary']['sigma_L']} (base {e['base']['sigma_L']})")
    print(f"ok: {checked} configurations (n = 9..32), every run within target and on the grinding rule, the closed forms; "
          f"every admitted r1 with the t rule ({range_runs:,} runs, worst 2^{range_worst:.2f}); spec quotes checked")


if __name__ == "__main__":
    sys.exit(main())
