#!/usr/bin/env python3
"""Fiat-Shamir ledger of the RV64IMAC protocol under the shared-cycle schedule (specs/binary-jolt/README.md 5.9.1,
fiat-shamir.md "Shared-cycle schedule").

The separate schedule's ledger (ledger_rv64imac.py, imported unchanged; ledger_jolt.py keeps importing its
frontend_sites) gives every site. frontend_sites below re-orders and replaces them as the shared schedule does:
- the input-free M stages (M-Spartan, the product relation, the pair stage) run right after CPU Spartan; the pair
  stage's beta (1 bit) then runs with Next's mu instead of DL-M1's gamma;
- Next's mu; the shift, load and store Routers' local rounds (with the store's fresh point nu); the bitwise layer's 6
  bit rounds (loss 3, 2 bits; the last one runs with the batching coefficients when DL-M1's gamma does not come between);
  with M operations DL-M1's gamma (5 claims), which heads the run {gamma, coefficients} of loss 2 and so grinds 1 bit;
  the batching coefficients (5, or 6 with M operations; one site, 0 bits); n shared rounds of degree 5 (loss 5,
  3 bits). They replace the n cycle rounds of Next (2), the shift and load Routers (4), the store Router (5), the
  bitwise layer (3) and DL-M1's l rounds (3);
- Next's boundary points (loss 4): without M operations RAM Twist's gamma follows them with nothing absorbed between,
  so they head the run {points, gamma} of loss 5 and grind 3 bits; with M operations DL-M1's kappa's follow (kappa_6
  grinds 3 bits), and the points keep 2 bits;
- with M operations DL-M2's gamma (in the run of DL-M1's last kappa, kappa_3: 3 + 1, as in the separate schedule), the
  member coefficient beta (loss 1), which heads the run {beta, RAM Twist's gamma} of loss 2 and grinds 1 bit; RAM
  Twist's address rounds at degree 3 (loss 3, 2 bits); DL-M2's l rounds removed; DL-M2's kappa's after Val evaluation,
  then the row merge (design C);
- Trees A: the RAM root coefficient (loss 1), which heads the run {root gamma, the lockstep's first gamma} of loss 2
  and grinds 1 bit, replacing the merge (gamma and n rounds of loss 2); one lockstep batch over the RAM tree (D = 32),
  the shift amount (8) and the load and store offsets (4), deepest first: step s = 0..4 has one gamma over its active
  trees, s + n rounds of loss 3 and one sigma (1 bit); a tree that finished opens its leaves before the next step's
  gamma (fresh), otherwise that gamma runs with the previous sigma; replacing the D = 4, 8, 32 groups;
- no bitwise layer in DL-A; Trees B without merge: the D = 8 group has four trees (RA_1, RA_2 and the two WA claims),
  so DL-C's gamma has 29 claims (the second WA tree's 6 leaves).
Every other site is the separate schedule's, with the same loss, grinding and freshness.

So sigma_L(shared) = sigma_L(separate) - (32n + 22) without M operations (D_max = 32: the replaced sites sum to
18n + 2(2n + 1) + 30n + 62, the new ones to 5n + 1 + 1 + 15n + 40), and - (32n + 22) - (6l - 21) with M operations
(DL-M1's and DL-M2's 3l rounds removed, RAM Twist's L = 20 address rounds one loss higher, beta's 1), and - (3l + 53)
more for the batched Spartan of README 5.9.1 paragraph 6 (tau_CPU, tau_M; 5 F2^128 row rounds; c_M absorbed; one site
(lambda_CPU, lambda_M, beta_cyc) of loss 2 and 1 bit; n cycle rounds; beta_F2; 8 F2 row rounds; rho_CPU || rho_M, one site
of 12; 11 inner rounds), and - trees_bm_delta more for Trees M (and the pair tree) in lockstep with Trees B (README 5.9.1
paragraph 7: after register Twist, whose gamma then runs with DL-B's kappa_4 unless e_p comes between).

Self-checks (asserted), for P = 0, every nonempty op-set class (5), n = 9..32, l = 1..n-1, and design C with P in {full
set, {MUL, MULHU}}, l = L_MIN..n-1, l' = L_MIN..n: every site and squeeze run within the per-query target; the grinding
rule at every run head over K (b = ceil(log2 L_run), except a product-tree sigma, 1 bit, and a definition layer's
last kappa_lw, ceil(log2(lw + 1))); sigma_L against the separate schedule by the deltas above; the run counts below.

Output: ledger-rv64imac-shared.json. Asserts that fiat-shamir.md quotes the deltas, the totals table and the run counts.
"""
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
# Census configurations (n, l, P, l'), as crates/binary-jolt/tests/fs_census_rv64imac.rs's
# shared_cycles_census_matches_the_ledger had them (that test was removed with the raw RV64IMAC proof path).
CENSUS = [(12, 0, 0, 0), (13, 0, 0, 0), (12, 8, FULL, 0), (12, 11, FULL, 0), (12, 8, 0x0009, 0),
          (12, 11, 0x0040, 0), (12, 11, 0x0020, 0), (12, 8, 0x0009, 10), (12, 11, FULL, 9)]


def site(stage, role, loss, m=1, rounds=1, b=None, fresh=True, degree=None, note=""):
    lg = bitz.Ledger()
    lg.add(stage, role, loss, m=m, rounds=rounds, degree=degree, b=b, fresh=fresh, note=note)
    return lg.sites[0]


def frontend_sites(n, l, P=FULL, lp=0, r1=rv64imac.BITZ_RULE):
    """ledger_rv64imac.frontend_sites(n, l, P, lp, r1) in the shared schedule's order with its replaced sites."""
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
        # README 5.9.1 paragraph 6: CPU Spartan and M-Spartan batched.
        out.append(one("5.1 Spartan", "tau"))
        out.append(one("M-Spartan", "tau_M"))
        out.append(site("5.9.1 batched Spartan", "F2^128 row rounds (c_M absorbed after the last)", 3, rounds=5, degree=3))
        out.append(site("5.9.1 batched Spartan", "(lambda_CPU, lambda_M, beta_cyc)", 2, m=3, b=1))
        out.append(site("5.9.1 batched Spartan", "cycle rounds", 3, rounds=n, degree=3))
        out.append(site("5.9.1 batched Spartan", "beta_F2", 1, b=0))
        out.append(site("5.9.1 batched Spartan", "F2 row rounds", 3, rounds=8, degree=3))
        out.append(site("5.9.1 batched Spartan", "rho_CPU || rho_M (12)", 1, m=12, b=0))
        out.append(site("5.9.1 batched Spartan", "inner rounds", 2, rounds=11, degree=2))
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
    out.append(site("5.9.1 shared", "bitwise bit rounds (5.10.3 step 2)", 3, rounds=6, degree=3))
    if m_ops:
        g = one("DL-M1", "gamma")
        out.append(dict(g, role="gamma (5 claims; heads the run with the batching coefficients: 2)", grind_bits=1,
                        fresh=True, rate_log2=-129.0))
    out.append(site("5.9.1 shared", f"batching coefficients ({5 + m_ops})", 1, m=5 + m_ops, b=0, fresh=False))
    out.append(site("5.9.1 shared", "shared cycle rounds", SHARED_DEGREE, rounds=n, degree=SHARED_DEGREE))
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
            # README 5.9.1 paragraph 7: Trees M and the pair tree run in lockstep with Trees B, after register Twist.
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
    """README 5.9.1 paragraph 7: Trees M (D = 2^ceil(log2 n), l row variables), the pair tree (same D, l' variables) and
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
    """sigma_L(separate) - sigma_L(shared) (fiat-shamir.md "Shared-cycle schedule")."""
    return 32 * n + 22 + ((6 * l - 21 + 3 * l + 53 + trees_bm_delta(n, l, lp)) if P else 0)


def runs_count(n, l, P, lp):
    """Multi-site squeeze runs: 14 without M operations; 10 + d with them (the batched Spartan has no
    row-challenge-lambda run; Trees B + M in one lockstep) (d = log2 of Trees M's D); a pair table
    adds, while l <= n - 3, DL-M2's kappa_4 with the row merge's gamma (its tree is in the lockstep)."""
    if not P:
        return 14
    d = rv64m.ceil_log2(n)
    # Trees B + M in one lockstep (README 5.9.1 paragraph 7): its sigma-gamma runs into every step but step 3 (Trees B's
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


def check(n, l, P, lp=0):
    lg = frontend_sites(n, l, P=P, lp=lp)
    s = bitz.summary(lg)
    sep = bitz.summary(rv64imac.frontend_sites(n, l, P=P, lp=lp))
    assert s["all_runs_within_target"], (n, l, P, lp)
    assert grinding_rule_ok(lg), (n, l, P, lp)
    assert sep["sigma_L"] - s["sigma_L"] == delta(n, l, P, lp), (n, l, P, lp, sep["sigma_L"] - s["sigma_L"])
    assert s["multi_site_runs"] == runs_count(n, l, P, lp), (n, l, P, lp, s["multi_site_runs"])
    return lg, s, sep


def entry(n, l, P, lp=0, with_sites=False):
    lg, s, sep = check(n, l, P, lp)
    e = dict(n=n, l=l, P=f"{P:04x}", lp=lp, summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"},
             separate=dict(sigma_L=sep["sigma_L"], sites_with_grinding=sep["sites_with_grinding"],
                           grinding_work_sum_2b=sep["grinding_work_sum_2b"], multi_site_runs=sep["multi_site_runs"]),
             delta_sigma_L=sep["sigma_L"] - s["sigma_L"])
    if with_sites:
        e["sites"] = lg.sites
        e["multi_site_squeeze_runs"] = s["multi_site_squeeze_runs"]
    return e


def check_quotes(out):
    """fiat-shamir.md's shared-schedule section quotes the deltas, the RV64I totals and the run counts."""
    with open(os.path.join(ROOT, "specs", "binary-jolt", "fiat-shamir.md"), encoding="utf-8") as f:
        fs = f.read()
    rv = out["rv64i"]
    quotes = [f"| {n} | {rv[n]['summary']['sigma_L']} | {rv[n]['separate']['sigma_L']} | "
              f"2^{rv[n]['summary']['interactive_error_log2']:.2f} | {rv[n]['summary']['grinding_work_sum_2b']} |"
              for n in (17, 20, 22, 24)]
    quotes += ["ΣL is lower by **32n + 22**", "with M operations ΣL is lower by\n**32n + 18ℓ + 69**",
               "14 multi-site squeeze runs", "10 + d with M operations"]
    for q in quotes:
        assert q in fs, ("fiat-shamir.md", q)


def main():
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(rv64m.opset_signature(P), []).append(P)
    assert len(classes) == 5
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
    out = dict(version="RV64IMAC under the shared-cycle schedule (README 5.9.1): ledger_rv64imac.py's sites re-ordered "
                       "and replaced as fiat-shamir.md \"Shared-cycle schedule\" states",
               target="per-query rate L_run/(|C| 2^gate) <= 2^-128 for every squeeze run (|C| = 2^128 over K, p over F_p)",
               delta="sigma_L(separate) - sigma_L(shared) = 32n + 22 without M operations, 32n + 18l + 69 with them (plus the pair tree's term) "
                     "(D_max = 32, L = 20)",
               runs="14 multi-site runs without M operations; 10 + d with them (d = ceil(log2 n)); a pair "
                    "table adds [l <= n - 3]",
               configurations_checked=checked,
               rv64i={n: entry(n, 0, 0) for n in range(17, 25)},
               full={n: {l: entry(n, l, FULL) for l in (8, n - 4, n - 2)} for n in range(17, 25)},
               pairs={n: {lp: entry(n, rv64m.L_MIN, 0x0009, lp) for lp in (n - 2, n - 1)} for n in range(17, 25)},
               census=[entry(n, l, P, lp, True) for n, l, P, lp in CENSUS])
    with open(os.path.join(HERE, "ledger-rv64imac-shared.json"), "w") as f:
        json.dump(out, f, indent=1)
    check_quotes(out)
    for n in (17, 20, 22, 24):
        e = out["rv64i"][n]
        print(f"n={n} RV64I shared sigma_L={e['summary']['sigma_L']} separate={e['separate']['sigma_L']} "
              f"err=2^{e['summary']['interactive_error_log2']:.2f} work={e['summary']['grinding_work_sum_2b']} "
              f"grind_sites={e['summary']['sites_with_grinding']}")
    for n in (20, 22, 24):
        e = out["full"][n][n - 2]
        print(f"n={n} l={n - 2} full shared sigma_L={e['summary']['sigma_L']} separate={e['separate']['sigma_L']} "
              f"delta={e['delta_sigma_L']}")
    print(f"ok: {checked} configurations (n = 9..32), every run within target and on the grinding rule; spec quotes checked")


if __name__ == "__main__":
    sys.exit(main())
