#!/usr/bin/env python3
"""PCS site ledger for the wide-c-v1 rows 2^26..2^28 from the Akita probe run.

Input: probe-26-28.tsv and probe-26-28-exact.tsv (the Akita tree's specs/evidence/binary-source-wide-columns/,
copied here with the catalogs they evaluated). Its RUN lines are the grinding plan of each planned row (the binary root plan applied to the
ordinary plan), the same entries as T79's PLAN lines. The site model is ../pcs_sites_base.py's, unchanged: the three
unplanned root sites (field-switch lambda, its log2 N rounds, J), exact cardinalities (P = 2^128 - 275 for field
sites, |S46| for the root fold, 2^set_bits for the suffix folds), the response and group messages counted in their
work run.

Checks (asserted): every site at <= 2^-128 per query with grinding; every SIS instance at >= 169.07 modeled quantum
bits (SISMIN, ROOTSIS ProvenAboveTarget: a certified lower bound at the 169-bit target); the exact re-estimate's
binding instance (EXACTMIN, no early classification) above 169 quantum and 128 classical bits (2^27: 169.335); at 2^26 the result equals T79's pcs_sites_base.json entry (site count,
interactive error, minimum margin), which validates the reading of the RUN lines; the catalogs' SHA-256 are the
pinned ones (crates/binary-jolt/src/pcs/pins.rs).

Output: pcs_sites_large.json (per_log_carriers 26, 27, 28; same fields as pcs_sites_base.json).
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import hashlib
import json
import math
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..", "..")
S46 = sum(math.comb(162, j) for j in range(47))
P = 2**128 - 275
Q = 14_253_409


def lg(fr):
    fr = Fraction(fr)
    return math.log2(fr.numerator) - math.log2(fr.denominator)


def site_ledger(probe, exact, catalogs):
    """The site ledger of every row of a probe run: {log: entry} as pcs_sites_large.json lists it, with every check of
    the module docstring but T79's. probe/exact: the probe's normal and --exact TSVs; catalogs: the directory of the
    catalogs it evaluated (their SHA-256 must be the pinned ones where crates/binary-jolt/src/pcs/pins.rs pins the
    row). Also used by ../block-rows/pcs_sites_block.py for the block rows."""
    rows = {}
    for line in open(probe):
        t = line.rstrip("\n").split("\t")
        if t[0] == "ROW":
            rows.setdefault(int(t[1]), {"runs": [], "sis": []})["row"] = dict(kv.split("=", 1) for kv in t[2:])
        elif t[0] == "RUN":
            rows.setdefault(int(t[1]), {"runs": [], "sis": []})["runs"].append(t)
        elif t[0] == "SISMIN":
            rows[int(t[1])]["sismin"] = float(t[2])
        elif t[0] == "FSMIN":
            rows[int(t[1])]["fsmin"] = float(t[2])
        elif t[0] == "ROOTSIS":
            rows[int(t[1])]["sis"].append(t)
    for line in open(exact):
        t = line.rstrip("\n").split("\t")
        if t[0] == "EXACTMIN":
            q = float(re.fullmatch(r"quantum=exact:([\d.]+)", t[2]).group(1))
            c = float(re.fullmatch(r"classical=>=([\d.]+)", t[4]).group(1))
            rows[int(t[1])]["exact"] = dict(quantum_bits=q, instance=t[3], classical_bits_at_least=c)
    pins = open(os.path.join(ROOT, "crates", "binary-jolt", "src", "pcs", "pins.rs")).read()
    pinned = dict(re.findall(r'log_carriers: (\d+),.*?catalog_sha256: "(\w+)"', pins, re.S))
    out = {}
    for log, r in sorted(rows.items()):
        C = int(r["row"]["columns"])
        assert r["sismin"] >= 169.07 and all("ProvenAboveTarget" in s[7] for s in r["sis"]), log
        assert r["exact"]["quantum_bits"] > 169 and r["exact"]["classical_bits_at_least"] >= 128, (log, r["exact"])
        cat = os.path.join(catalogs, f"native-catalog-current-{log}-binary-claim-wide-c-v1.json")
        digest = hashlib.sha256(open(cat, "rb").read()).hexdigest()
        if str(log) in pinned:
            assert digest == pinned[str(log)], (log, digest)
        sites = [dict(level=0, role="field-switch lambda (7 coords)", card=Fraction(2**162), mult=1, loss=7, b=0),
                 dict(level=0, role="field-switch sumcheck rounds", card=Fraction(2**162), mult=log, loss=2, b=0),
                 dict(level=0, role="J: seven uniform q-valued rows", card=Fraction(Q**7), mult=1, loss=1, b=0)]
        for t in r["runs"]:
            name, kind = t[3], t[4]
            kv = dict(x.split("=", 1) for x in t[5:])
            level = int(re.search(r"level: (\d+)", name).group(1))
            loss, b, setbits, mult = int(kv["loss"]), int(kv["grind"]), int(kv["set_bits"]), int(kv["mult"])
            if kind in ("FoldResponse", "FoldChallengeGroup"):
                continue
            if kind == "FoldChallengeWork":
                card = Fraction(S46) if level == 0 else Fraction(2**setbits)
                role = ("binary fold column challenges (work check + tape, one run)" if level == 0
                        else "suffix fold challenges (work check + group messages, one run)")
            else:
                card = Fraction(P)
                role = name
            sites.append(dict(level=level, role=role, card=card, mult=mult, loss=loss, b=b))
        inter = sum(Fraction(x["mult"] * x["loss"]) / x["card"] for x in sites)
        norm = []
        for x in sites:
            rate = Fraction(x["loss"]) / (x["card"] * 2**x["b"])
            norm.append({"level": x["level"], "role": x["role"], "card_log2": lg(x["card"]), "multiplicity": x["mult"],
                         "loss": x["loss"], "grind_bits": x["b"], "rate_log2": lg(rate),
                         "margin_bits": -128 - lg(rate), "meets_target": rate <= Fraction(1, 2**128)})
        assert all(x["meets_target"] for x in norm), log
        worst = min(norm, key=lambda x: x["margin_bits"])
        out[str(log)] = {
            "columns": C, "m": (2**log // C) // 4, "catalog_sha256": digest,
            "site_count": sum(x["multiplicity"] for x in norm),
            "interactive_error_num": inter.numerator, "interactive_error_den": inter.denominator,
            "interactive_error_log2": lg(inter), "min_margin_bits": worst["margin_bits"],
            "worst_site": f'level {worst["level"]}: {worst["role"]}',
            "sis_min_bits": r["sismin"], "sis_exact_min": r["exact"], "fs_min_bits_per_query": r["fsmin"],
            "sites": norm}
        v = out[str(log)]
        print(f"2^{log}: C={C} m={v['m']} sites={v['site_count']} interactive 2^{v['interactive_error_log2']:.3f} "
              f"min margin {v['min_margin_bits']:.4f} SIS min {r['sismin']} (exact {r['exact']['quantum_bits']}: "
              f"{r['exact']['instance']}) catalog {digest[:16]}")
    return out


def main():
    out = {"source": "the Akita probe of the wide-c-v1 catalogs 2^26..2^28 (Akita "
                     "specs/evidence/binary-source-wide-columns/), site model of pcs_sites_base.py",
           "per_log_carriers": site_ledger(os.path.join(HERE, "probe-26-28.tsv"),
                                           os.path.join(HERE, "probe-26-28-exact.tsv"), os.path.join(HERE, "catalogs"))}
    t79 = json.load(open(os.path.join(HERE, "..", "pcs_sites_base.json")))["per_log_carriers"]["26"]
    ours = out["per_log_carriers"]["26"]
    assert (ours["site_count"], ours["interactive_error_num"], ours["interactive_error_den"]) == \
        (t79["site_count"], t79["interactive_error_num"], t79["interactive_error_den"]), "2^26 differs from T79"
    assert abs(ours["min_margin_bits"] - t79["min_margin_bits"]) < 1e-12
    print("2^26 equals T79's pcs_sites_base.json entry (sites, interactive error, minimum margin)")
    json.dump(out, open(os.path.join(HERE, "pcs_sites_large.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
