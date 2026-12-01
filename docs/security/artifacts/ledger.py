#!/usr/bin/env python3
"""T79 typed Fiat-Shamir ledger for binary-jolt (base-protocol) + the T75 binary-source PCS (staged tree e0fc0ca7).

The frontend sites are enumerated from the base normative spec (README 5.0-5.10, 7,
8 and fiat-shamir.md), stage by stage in the order of README 5.9, for L_ram = 20.
The PCS sites are read from pcs_sites.json (written by the T79 analyst from the
T75 code and catalog rows); if it is absent the PCS part is omitted.

For a site with interactive loss L over a challenge set C with b grinding bits the
per-query rate is L / (|C| 2^b); the target is <= 2^-128 for every site.
grind_bits(L, |C|) is the least b with |C| 2^b >= L 2^128 (jolt-transcript
grind_bits_for_loss); over K = GF(2^128) that is ceil(log2 L).

Output: ledger.json (all sites at n = 17..24 and the summaries), printed checks.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys
from fractions import Fraction

K_LOG2 = 128
TARGET = 128
L_RAM = 20


def ceil_log2(x):
    return 0 if x <= 1 else (x - 1).bit_length()


def grind_bits_K(loss):
    return ceil_log2(loss)


def site(stage, role, loss, m=1, rounds=1, degree=None, note="", b=None):
    b = grind_bits_K(loss) if b is None else b
    return {
        "stage": stage,
        "role": role,
        "field": "K=GF(2^128)",
        "card_log2": K_LOG2,
        "elements": m,
        "multiplicity": rounds,
        "degree": degree,
        "loss": loss,
        "grind_bits": b,
        "rate_log2": math.log2(loss) - K_LOG2 - b,
        "margin_bits": TARGET + (math.log2(loss) - K_LOG2 - b) * -1 - TARGET,
        "note": note,
    }


def tree_group(stage, D, trees, n):
    out = []
    d = int(math.log2(D))
    for l in range(d, 0, -1):
        out.append(site(stage, f"product-tree D={D} layer {l} batching gamma", 1, m=trees,
                        note="one site per layer per group, one coefficient per tree"))
        out.append(site(stage, f"product-tree D={D} layer {l} rounds", 3, rounds=(d - l) + n,
                        degree=3))
        out.append(site(stage, f"product-tree D={D} layer {l} sigma", 1, m=trees, b=1,
                        note="line through the two child values, one per tree; G_SIGMA = 1 "
                             "(base-protocol tree.rs:23,249,631) gates the run sigma_l + gamma_(l-1)"))
    return out


def merge(stage, what, claims, n):
    return [
        site(stage, f"tree-merge {what} gamma_1..gamma_{claims-1}", 1, m=claims - 1,
             note="gamma_0 = 1"),
        site(stage, f"tree-merge {what} rounds", 2, rounds=n, degree=2),
    ]


VERSION = "the base protocol"   # the base protocol: no PIOP ring switch; Mosaic's bit claim goes to the PCS at word width 1


def frontend_sites(n, l_ram=L_RAM, version=VERSION):
    s = []
    # 5.1 Virtual Spartan, in the core protocol's order: F128 rows, lambda, joint cycle phase, F2 rows
    s.append(site("5.1 Spartan", "tau = (tau_u, tau_2, tau_128)", n + 12, m=n + 12,
                  note="zero-check multilinear in n+12 coordinates (intersection bound n+7)"))
    s.append(site("5.1 Spartan", "F128 row-phase rounds", 3, rounds=5, degree=3))
    s.append(site("5.1 Spartan", "lambda (F2 zero-check + F128 cycle claim)", 1))
    s.append(site("5.1 Spartan", "joint cycle-phase rounds (F2 rows unbound)", 3, rounds=n, degree=3))
    s.append(site("5.1 Spartan", "F2 row-phase rounds (after S_2)", 3, rounds=7, degree=3))
    s.append(site("5.1 Spartan", "rho (6 matrix-evaluation coefficients)", 1, m=6))
    s.append(site("5.1 Spartan", "inner rounds", 2, rounds=10, degree=2))
    # 5.2 Next and boundary
    s.append(site("5.2 Next", "mu (3 next claims)", 1, m=3))
    s.append(site("5.2 Next", "Next rounds", 2, rounds=n, degree=2))
    s.append(site("5.2 Next", "boundary bit points (beta_pc in K^4, beta_cause in K^2)", 4, m=6,
                  note="intersection: max(4, 2)"))
    # 5.3 shift Router, 5.4 load Router
    s.append(site("5.3 shift Router", "h, s, i rounds", 2, rounds=15, degree=2))
    s.append(site("5.3 shift Router", "t rounds", 4, rounds=n, degree=4))
    s.append(site("5.4 load Router", "h, x, a' rounds", 2, rounds=12, degree=2))
    s.append(site("5.4 load Router", "t rounds", 4, rounds=n, degree=4))
    # 5.5 fresh point and store Router
    s.append(site("5.5 store", "fresh increment point (nu_t, nu_o)", n + 6, m=n + 6,
                  note="table identity of Inc_ram, multilinear in n+6 variables"))
    s.append(site("5.5 store Router", "h, x, a' rounds", 2, rounds=12, degree=2))
    s.append(site("5.5 store Router", "t rounds", 5, rounds=n, degree=5))
    # 5.7 RAM Twist
    s.append(site("5.7 RAM Twist", "read batching gamma", 1, m=2))
    s.append(site("5.7 RAM Twist", "cycle rounds", 3, rounds=n, degree=3))
    s.append(site("5.7 RAM Twist", "address rounds", 2, rounds=l_ram, degree=2))
    s.append(site("5.7 RAM Twist", "Val-evaluation beta", 1, m=2))
    s.append(site("5.7 RAM Twist", "Val-evaluation rounds", 3, rounds=n, degree=3))
    # 8. Trees A
    ram_D = 2 ** ceil_log2(l_ram)
    s += merge("Trees A", "RAM RA (2 claims)", 2, n)
    s += tree_group("Trees A", 4, 2, n)
    s += tree_group("Trees A", 8, 1, n)
    s += tree_group("Trees A", ram_D, 1, n)
    # 9. DL-A: bitwise then broadcast {ramaddr}
    s.append(site("DL-A bitwise", "bit and cycle rounds", 3, rounds=6 + n, degree=3))
    s.append(site("DL-A broadcast", "gamma (21 claims)", 1, m=1 + l_ram))
    s.append(site("DL-A broadcast", "rounds", 3, rounds=n, degree=3))
    s.append(site("DL-A broadcast", "kappa_7 (rom0)", 7, m=7, note="intersection over blocks of width 7"))
    s.append(site("DL-A broadcast", "kappa_6 (xa, b)", 6, m=6, note="intersection over blocks of width 6"))
    # 10. DL-B
    s.append(site("DL-B broadcast", "gamma (13 claims)", 1, m=13))
    s.append(site("DL-B broadcast", "rounds", 3, rounds=n, degree=3))
    s.append(site("DL-B broadcast", "kappa_7 (rom0)", 7, m=7))
    s.append(site("DL-B broadcast", "kappa_6 (rv1, rv2)", 6, m=6))
    # 11. register Twist (6 claims, 3 value points)
    s.append(site("5.6 register Twist", "read/write batching gamma", 1, m=6))
    s.append(site("5.6 register Twist", "cycle rounds", 3, rounds=n, degree=3))
    s.append(site("5.6 register Twist", "address rounds", 2, rounds=5, degree=2))
    s.append(site("5.6 register Twist", "Val-evaluation beta (3 value points)", 1, m=3))
    s.append(site("5.6 register Twist", "Val-evaluation rounds", 3, rounds=n, degree=3))
    # 12. Trees B
    s += merge("Trees B", "WA (2 claims)", 2, n)
    s += tree_group("Trees B", 8, 3, n)
    # 13. DL-C
    s.append(site("DL-C broadcast", "gamma (20 claims)", 1, m=20))
    s.append(site("DL-C broadcast", "rounds", 3, rounds=n, degree=3))
    s.append(site("DL-C broadcast", "kappa_7 (rom0)", 7, m=7))
    # 14. Shout and its tree
    s.append(site("5.8 Shout", "gamma (9 claims)", 1, m=9))
    s.append(site("5.8 Shout", "address rounds", 2, rounds=14, degree=2))
    s.append(site("5.8 Shout", "cycle rounds", 2, rounds=n, degree=2))
    s += tree_group("Shout tree", 16, 1, n)
    # 15-16. Mosaic and ring switching
    s.append(site("7.2 Mosaic", "alpha (73 claims)", 1, m=73))
    s.append(site("7.2 Mosaic", "rounds (7 low + n+1 high)", 2, rounds=n + 8, degree=2))
    if version == "base-ring-switch":
        s.append(site("7.3 ring switching", "r'' (row batching)", 7, m=7))
        s.append(site("7.3 ring switching", "rounds", 2, rounds=n + 1, degree=2))
    return s


def squeeze_runs(sites):
    """Multi-site squeeze runs: consecutive challenge sites with nothing absorbed between
    them (README/fiat-shamir.md "Squeeze runs"). Returns (runs, index set of sites that are
    the non-first member of a run). Rounds are aggregated, so the run joins the LAST round
    of an aggregated entry with the next site."""
    runs, tail = [], set()
    for i, x in enumerate(sites[:-1]):
        y = sites[i + 1]
        join = False
        if "sigma" in x["role"] and "layer 1 " not in x["role"] + " " and not x["role"].endswith("layer 1 sigma"):
            join = "batching gamma" in y["role"] and y["stage"] == x["stage"]
        if x["role"] == "F128 row-phase rounds" and y["role"].startswith("lambda"):
            join = True
        if x["role"].startswith("kappa") and y["role"].startswith("gamma") or (
                x["role"].startswith("kappa") and "gamma" in y["role"]):
            nxt_is_kappa = y["role"].startswith("kappa")
            join = not nxt_is_kappa
        if join:
            L = x["loss"] + y["loss"]
            b = x["grind_bits"]
            runs.append({"first": f'{x["stage"]}: {x["role"]}', "second": f'{y["stage"]}: {y["role"]}',
                         "occurrences": 1, "loss": L, "gate_bits": b,
                         "rate_log2": math.log2(L) - K_LOG2 - b,
                         "margin_bits": -TARGET - (math.log2(L) - K_LOG2 - b)})
            tail.add(i + 1)
    return runs, tail


def summarize(sites):
    sigma_L = sum(x["loss"] * x["multiplicity"] for x in sites)
    ground = sum(x["multiplicity"] for x in sites if x["grind_bits"] >= 1)
    work = sum(x["multiplicity"] * 2 ** x["grind_bits"] for x in sites if x["grind_bits"] >= 1)
    nsites = sum(x["multiplicity"] for x in sites)
    runs, _ = squeeze_runs(sites)
    worst = max(sites, key=lambda x: x["rate_log2"])
    worst_run = max(runs, key=lambda r: r["rate_log2"]) if runs else None
    return {
        "multi_site_squeeze_runs": runs,
        "multi_site_squeeze_runs_note": "only runs of two or more sites are listed; every other site is alone in its run and its own rate is its per-query rate",
        "multi_site_runs": len(runs),
        "max_run_rate_log2": worst_run["rate_log2"] if worst_run else None,
        "site_count": nsites,
        "sigma_L": sigma_L,
        "interactive_error_log2": math.log2(sigma_L) - K_LOG2,
        "sites_with_grinding": ground,
        "grinding_work_sum_2b": work,
        "max_rate_log2": worst["rate_log2"],
        "min_margin_bits": -TARGET - worst["rate_log2"],
        "worst_site": f'{worst["stage"]}: {worst["role"]}',
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = {"target": "per-query rate L/(|C| 2^b) <= 2^-128 for every site",
           "L_ram": L_RAM,
           "version": VERSION,
           "objects": {
               "frontend": "the base protocol's specification and code with G_SIGMA (tree.rs sha256 d027fb8a...), minus the PIOP ring switch (Mosaic's bit claim goes to the PCS at word width 1); the code recounted statically and reproduced at n=17..24 (103n+418, 34n+162 grinding sites, 16 multi-site squeeze runs)",
               "pcs": "akita-B (the audited Akita tree with wide-c-v1); PCS sites from the SIS probe run (artifacts/base/probe-wide.tsv) via pcs_sites_base.py",
               "previous": "an earlier ledger, agreed and reproduced in review (not part of this tree)",
           },
           "frontend": {}, "pcs": None, "combined": {}}
    for n in range(17, 25):
        sites = frontend_sites(n)
        for x in sites:
            x["margin_bits"] = -TARGET - x["rate_log2"]
        summ = summarize(sites)
        if VERSION == "base-ring-switch":
            assert summ["sigma_L"] == 105 * n + 427, (n, summ["sigma_L"])
            assert summ["sites_with_grinding"] == 35 * n + 164, (n, summ["sites_with_grinding"])
        else:
            assert summ["sigma_L"] == 103 * n + 418, (n, summ["sigma_L"])
            assert summ["sites_with_grinding"] == 34 * n + 162, (n, summ["sites_with_grinding"])
        assert all(x["rate_log2"] <= -TARGET + 1e-12 for x in sites)
        assert summ["multi_site_runs"] == 16, (n, summ["multi_site_runs"])
        assert all(r["rate_log2"] <= -TARGET + 1e-12 for r in summ["multi_site_squeeze_runs"]), summ["multi_site_squeeze_runs"]
        runs, tail = squeeze_runs(sites)
        for i, x in enumerate(sites):
            x["run"] = ("joined to previous site (squeeze run)" if i in tail else
                        ("first of a squeeze run" if any(r["first"] == f'{x["stage"]}: {x["role"]}' for r in runs) else "alone"))
        out["frontend"][n] = {"summary": summ, "sites": sites}
    spec_work = {17: 2718 + 34, 20: 3114 + 34, 22: 3410 + 34, 24: 3674 + 34}  # +17 sigma sites at 2^1
    for n, w in spec_work.items():
        if VERSION == "the base protocol":
            w -= 2**3 + 2 * (n + 1)  # no ring switching: r'' (3 bits) and n+1 rounds (1 bit)
        assert out["frontend"][n]["summary"]["grinding_work_sum_2b"] == w, (
            n, out["frontend"][n]["summary"]["grinding_work_sum_2b"], w)
    pcs_path = os.path.join(here, "pcs_sites_base.json" if VERSION == "the base protocol" else "pcs_sites.json")
    if os.path.exists(pcs_path):
        with open(pcs_path) as f:
            pcs = json.load(f)
        out["pcs"] = pcs
        for n in range(17, 25):
            key = str(n + 1)
            if key not in pcs.get("per_log_carriers", {}):
                continue
            p = pcs["per_log_carriers"][key]
            fe = out["frontend"][n]["summary"]
            interactive = Fraction(fe["sigma_L"], 2**128) + Fraction(p["interactive_error_num"], p["interactive_error_den"])
            out["combined"][n] = {
                "log_carriers": n + 1,
                "frontend_sigma_L": fe["sigma_L"],
                "frontend_interactive_log2": fe["interactive_error_log2"],
                "pcs_interactive_log2": math.log2(p["interactive_error_num"]) - math.log2(p["interactive_error_den"]),
                "single_copy_interactive_log2": math.log2(interactive.numerator) - math.log2(interactive.denominator),
                "min_margin_bits": min(fe["min_margin_bits"], p["min_margin_bits"]),
                "pcs_min_margin_bits": p["min_margin_bits"],
                "pcs_worst_site": p["worst_site"],
            }
    path = os.path.join(here, "ledger.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("ok", path)
    for n in range(17, 25):
        s = out["frontend"][n]["summary"]
        print(n, s["sigma_L"], round(s["interactive_error_log2"], 3), s["site_count"],
              s["sites_with_grinding"], s["grinding_work_sum_2b"], round(s["min_margin_bits"], 6))
    for n, c in out["combined"].items():
        print("combined", n, c)


if __name__ == "__main__":
    sys.exit(main())
