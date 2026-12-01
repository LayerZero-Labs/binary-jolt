#!/usr/bin/env python3
"""PCS site ledger for base (akita-B, geometry wide-c-v1) from T79's own probe run.

Input: base/probe-wide.tsv, written by the wide-c-probe built and run by T79 under the host
lock on akita-B (tree b72d068f): PLAN lines = the real binary_root_grinding_plan applied to
the ordinary plan of each wide-c-v1 catalog row. Adds the three unplanned root sites
(field-switch lambda, its n_P rounds, J). Rates use exact cardinalities: P = 2^128 - 275 for
field sites, |S46| for the root fold, 2^set_bits for ordinary sparse families.
Output: pcs_sites_base.json (same shape as pcs_sites.json).
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys
from fractions import Fraction

S46 = sum(math.comb(162, j) for j in range(47))
P = 2**128 - 275
Q = 14_253_409


def lg(fr):
    fr = Fraction(fr)
    return math.log2(fr.numerator) - math.log2(fr.denominator)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = {}
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "base", "probe-wide.tsv")
    with open(src) as f:
        for line in f:
            t = line.rstrip("\n").split("\t")
            if t[0] == "ROW" and t[2] == "wide-c-v1":
                rows.setdefault(int(t[1]), {"plan": []})["row"] = dict(
                    kv.split("=", 1) for kv in t[3:])
            if t[0] == "PLANSUM" and t[2] == "wide-c-v1":
                rows.setdefault(int(t[1]), {"plan": []})["plansum"] = t[3:]
            if t[0] == "PLAN" and t[2] == "wide-c-v1":
                rows.setdefault(int(t[1]), {"plan": []})["plan"].append(t)
    out = {"source": "T79 probe run on akita-B (base/probe-wide.tsv), geometry wide-c-v1", "per_log_carriers": {}}
    for log, r in sorted(rows.items()):
        C = int(r["row"]["columns"])
        sites = []
        # unplanned root sites (order 2 and 6)
        sites.append(dict(order="2", level=0, role="field-switch lambda (7 coords)", card=Fraction(2**162), mult=1, loss=7, b=0))
        sites.append(dict(order="2", level=0, role="field-switch sumcheck rounds", card=Fraction(2**162), mult=log, loss=2, b=0))
        sites.append(dict(order="6", level=0, role="J: seven uniform q-valued rows", card=Fraction(Q**7), mult=1, loss=1, b=0))
        for t in r["plan"]:
            _, _, _, idx, level, name, kind, loss, b, setbits, mult = t
            level, loss, b, setbits, mult = int(level), int(loss), int(b), int(setbits), int(mult)
            if kind in ("FoldResponse", "FoldChallengeGroup"):
                continue  # the response nonce and the per-group messages belong to the work run
            if kind == "FoldChallengeWork":
                card = Fraction(S46) if level == 0 else Fraction(2**setbits)
                role = "binary fold column challenges (work check + tape, one run)" if level == 0 else "suffix fold challenges (work check + group messages, one run)"
            else:
                card = Fraction(P)
                role = name
            sites.append(dict(order="4" if (level == 0 and kind == "FoldChallengeWork") else ("7-10" if level == 0 else "11"),
                              level=level, role=role, card=card, mult=mult, loss=loss, b=b))
        inter = sum(Fraction(x["mult"] * x["loss"]) / x["card"] for x in sites)
        norm = []
        for x in sites:
            rate = Fraction(x["loss"]) / (x["card"] * 2**x["b"])
            norm.append({"order": x["order"], "level": x["level"], "role": x["role"],
                         "card_log2": lg(x["card"]), "multiplicity": x["mult"], "loss": x["loss"],
                         "grind_bits": x["b"], "rate_log2": lg(rate), "margin_bits": -128 - lg(rate),
                         "meets_target": rate <= Fraction(1, 2**128)})
        assert all(x["meets_target"] for x in norm), log
        worst = min(norm, key=lambda x: x["margin_bits"])
        pos = [x for x in norm if x["margin_bits"] > 1e-9]
        root_fold = next(x for x in norm if x["level"] == 0 and "column" in x["role"])
        fold_losses = [x["loss"] for x in norm if x["level"] > 0 and "suffix fold" in x["role"]]
        # tree factor: 2 (app) * (1+C) (root star) * 2 (J) * prod_h 2(1+L_h) * (1+L_term);
        # the plan lists the terminal fold as the last fold-challenge work run
        tf = math.log2(2 * (1 + C) * 2)
        for L in fold_losses[:-1]:
            tf += math.log2(2 * (1 + L))
        tf += math.log2(1 + fold_losses[-1])
        out["per_log_carriers"][str(log)] = {
            "columns": C, "m": (2**log // C) // 4, "plan_digest": r["plansum"][-1].split("=", 1)[1],
            "site_count": sum(x["multiplicity"] for x in norm),
            "interactive_error_num": inter.numerator, "interactive_error_den": inter.denominator,
            "interactive_error_log2": lg(inter),
            "min_margin_bits": worst["margin_bits"],
            "worst_site": f'order {worst["order"]} level {worst["level"]}: {worst["role"]}',
            "min_positive_margin_bits": min(x["margin_bits"] for x in pos),
            "root_fold": {"loss": root_fold["loss"], "grind_bits": root_fold["grind_bits"], "margin_bits": root_fold["margin_bits"]},
            "tree_factor_log2": tf,
            "sites": norm,
        }
        v = out["per_log_carriers"][str(log)]
        print(log, C, v["site_count"], round(v["interactive_error_log2"], 3), round(v["min_margin_bits"], 4),
              round(v["min_positive_margin_bits"], 4), v["root_fold"], round(tf, 2), v["plan_digest"][:16])
    json.dump(out, open(os.path.join(here, "pcs_sites_base.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
