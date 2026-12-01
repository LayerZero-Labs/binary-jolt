#!/usr/bin/env python3
"""RV64IMAC Fiat-Shamir ledger for large traces (bitz.md M17 under the RV64IMAC protocol).

ledger_rv64imac_shared.py, the RV64IMAC protocol's ledger (README 5.9's order), already checks every frontend site and
squeeze run for n = 9..32 (every l, every op-set class, and design C's pair table for every l, l'; every admitted r1),
so admitting larger n adds no frontend site outside its check. This script adds the combined (frontend + PCS) figures
(ledger_rv64imac.entry_for on ledger_rv64imac_shared.frontend_sites, with ledger_rv64imac_shared.check_frontend) for
every n from 25 up to the largest admitted one: the shapes whose
carrier count N = 2^(n_G - 7) (RV64IMAC layout, 232 committed bits) has a pinned row (crates/binary-jolt/src/pcs_pins.rs).
N_MAX = LOG_MAX - 2 (pcs::N_MAX): every layout of an admitted n has a row (N <= 2^(n+2)); with the rows to 2^32, n <= 30.
A shape without a row is listed as rejected. PCS figures: T79 the base protocol's rows 2^18..2^26 (pcs_sites_base.json), the rows
2^27, 2^28 of Akita 5f3ff8d6 (large-rows/pcs_sites_large.json, same site model; its 2^26 entry equals T79's) and the
block rows 2^29..2^32 of Akita 84695eaa (block-rows/pcs_sites_block.json, same site model).

As pcs_bounds.py's rv64imac_instances does for 17 <= n <= 24, it also asserts for 25 <= n <= N_MAX (every l = 0 or
1 <= l <= n - 1, and design C's L_MIN <= l, l' <= n) that the RV64IMAC carrier count is at most BitZ's and differs only
with a pair table: the RV64IMAC protocol adds no catalog row or SIS instance at large n either.

BitZ's t rule (bitz.md M12' as amended by the RV64IMAC protocol) is in force: the site generators take t from it. For the
admitted full-set layouts of 25 <= n <= N_MAX (l = 1 .. n - 1 without pairs, design C's l, l' with pairs) it runs
ledger_rv64imac.check_t_rule (the rule changes only BitZ's own sites, and only where it moves a shape) and counts those
whose shape moves, with the range of t they reach.

Also listed: the campaign's shapes at classic k = 25, 26, 27 (arithmetic and bignum-mul at n = k, divrem at
n = k - 1; e2e_bench's l and l') and the same three workloads' shapes at n = 28, 29, 30 (arithmetic without M
operations, bignum-mul's design C l = 8, l' = n - 2, divrem's l = n - 2), each with its BitZ instances under the rule
(ledger_rv64imac.t_rule_entry on the RV64IMAC protocol's sites: t, s, kappa_0, the seed's grinding and the stage's words, BitZ's beside).

Output: ledger-rv64imac-large.json. Asserts: every listed shape has all runs within the per-query target, and every
admitted shape's carrier count has a row.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_rv64m as rv64m  # noqa: E402
import ledger_bitz as bitz  # noqa: E402
import ledger_rv64imac as rv64imac  # noqa: E402
import ledger_rv64imac_shared as shared  # noqa: E402

PINS = os.path.join(HERE, "..", "..", "..", "crates", "binary-jolt", "src", "pcs_pins.rs")
# (workload, n, l, P, lp) of the large-n campaign (classic k = 25, 26, 27).
CAMPAIGN = [("arithmetic-3690000", 25, 0, 0x0000, 0), ("divrem-208000", 24, 22, 0x1FF6, 0),
            ("bignum-mul-230000", 25, 8, 0x0009, 23),
            ("arithmetic-7380000", 26, 0, 0x0000, 0), ("divrem-417000", 25, 23, 0x1FF6, 0),
            ("bignum-mul-461000", 26, 8, 0x0009, 24),
            ("arithmetic-14700000", 27, 0, 0x0000, 0), ("divrem-834000", 26, 24, 0x1FF6, 0),
            ("bignum-mul-922000", 27, 8, 0x0009, 25)]
# The same workloads' shapes at n = 28..30 (the block rows: N = 2^29..2^32).
CAMPAIGN += [(f"{w}-n{n}", n, l, P, lp) for n in (28, 29, 30)
             for w, l, P, lp in (("arithmetic", 0, 0x0000, 0), ("divrem", n - 2, 0x1FF6, 0), ("bignum-mul", 8, 0x0009, n - 2))]


def entry(n, l, P, pcs, log_max, lp=0):
    lay = rv64imac.layout(n, l, lp)
    if lay["log_carriers"] > log_max:
        lg = shared.frontend_sites(n, l, P=P, lp=lp)
        s = bitz.summary(lg)
        shared.check_frontend(n, l, P, lg, s, lp)
        return dict(layout={k: v for k, v in lay.items() if k != "bases"}, admitted=False,
                    reason=f"N = 2^{lay['log_carriers']} has no pinned row")
    e = rv64imac.entry_for(n, l, P, pcs, False, lp, sites=shared.frontend_sites, check=shared.check_frontend)
    e["admitted"] = True
    return e


def rows_not_added(n_max):
    """rv64imac_instances (pcs_bounds.py) on 25 <= n <= n_max: the RV64IMAC protocol's carrier count <= BitZ's, equal without pairs."""
    moved = []
    for n in range(25, n_max + 1):
        for l in [0] + list(range(1, n)):
            for lp in [0] + (list(range(rv64m.L_MIN, n + 1)) if l >= rv64m.L_MIN else []):
                a = bitz.layout(n, l, lp)["log_carriers"]
                b = rv64imac.layout(n, l, lp)["log_carriers"]
                assert b <= a and (b == a or lp), (n, l, lp, a, b)
                if b != a:
                    moved.append((n, l, lp, a, b))
    return moved


def t_rule_moved(n_max, log_max):
    """ledger_rv64imac.check_t_rule on every admitted full-set layout of 25 <= n <= n_max (l = 1..n-1 without pairs, design
    C's L_MIN <= l <= n - 1 and L_MIN <= l' <= n): (n, l, l', largest t of its BitZ instances) of those it moves."""
    moved = []
    for n in range(25, n_max + 1):
        for l in range(1, n):
            for lp in [0] + (list(range(rv64m.L_MIN, n + 1)) if l >= rv64m.L_MIN else []):
                if rv64imac.layout(n, l, lp)["log_carriers"] <= log_max and rv64imac.check_t_rule(n, l, rv64imac.FULL, lp):
                    moved.append((n, l, lp, max(s[0] for s in rv64imac.bitz_shapes(l, lp, rv64imac.BITZ_RULE) if s)))
    return moved


def main():
    pcs = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    large = json.load(open(os.path.join(HERE, "large-rows", "pcs_sites_large.json")))["per_log_carriers"]
    large.update(json.load(open(os.path.join(HERE, "block-rows", "pcs_sites_block.json")))["per_log_carriers"])
    for log, v in large.items():
        if log in pcs:
            assert (pcs[log]["interactive_error_num"], pcs[log]["interactive_error_den"]) == \
                (v["interactive_error_num"], v["interactive_error_den"]), log
        pcs.setdefault(log, v)
    logs = sorted(int(x) for x in re.findall(r"log_carriers: (\d+),", open(PINS).read()))
    log_max = logs[-1]
    assert logs == list(range(18, log_max + 1)) and all(str(x) in pcs for x in logs), (logs, sorted(pcs))
    n_max = log_max - 2
    moved = rows_not_added(n_max)
    t_moved = t_rule_moved(n_max, log_max)
    out = dict(version="RV64IMAC large traces (README 5.9's order): ledger_rv64imac.entry_for on ledger_rv64imac_shared's sites for n = 25..N_MAX on the pinned rows "
                       f"2^18..2^{log_max} (T79 the base protocol to 2^26, Akita 5f3ff8d6 rows 2^27/2^28, Akita 84695eaa block rows "
                       "2^29..2^32), BitZ's t rule in force",
               log_max=log_max, n_max=n_max,
               pcs={log: dict((k, pcs[str(log)][k]) for k in ("columns", "m", "site_count", "interactive_error_log2",
                                                               "min_margin_bits")) for log in logs if log >= 26},
               n_G_moved=dict(count=len(moved), configurations=moved),
               t_rule_moved=dict(count=len(t_moved), t=[min(c[3] for c in t_moved), max(c[3] for c in t_moved)],
                                 configurations=t_moved),
               frontend={}, op_sets={}, pairs={}, campaign={})
    for log in logs:
        if log >= 27:
            out["pcs"][log]["sis_exact_min"] = large[str(log)]["sis_exact_min"]
    for n in range(25, n_max + 1):
        out["frontend"][n] = {l: entry(n, l, rv64imac.FULL, pcs, log_max) for l in range(1, n)}
        for key, P in rv64m.OP_SETS.items():
            if P == rv64imac.FULL:
                continue
            out["op_sets"].setdefault(key, {})[n] = ({0: entry(n, 0, 0, pcs, log_max)} if P == 0 else
                                                     {l: entry(n, l, P, pcs, log_max) for l in range(1, n)})
        out["pairs"][n] = {lp: entry(n, rv64m.L_MIN, 0x0009, pcs, log_max, lp) for lp in range(rv64m.L_MIN, n + 1)}
        admitted = [l for l, e in out["frontend"][n].items() if e["admitted"]]
        # every l (N <= 2^(n+2) <= 2^LOG_MAX for n <= N_MAX = LOG_MAX - 2), and every l' of design C.
        assert admitted == list(range(1, n)), (n, admitted)
        assert all(e["admitted"] for e in out["pairs"][n].values()), n
        pairs = [lp for lp, e in out["pairs"][n].items() if e["admitted"]]
        print(f"n = {n}: full set admitted for l = 1..{admitted[-1]}; design C (l = {rv64m.L_MIN}) for l' = "
              f"{pairs[0]}..{pairs[-1]}; without M operations: "
              f"{'admitted' if out['op_sets']['0000'][n][0]['admitted'] else 'rejected'}")
    for name, n, l, P, lp in CAMPAIGN:
        if rv64imac.layout(n, l, lp)["log_carriers"] > log_max:
            print(f"{name}: N = 2^{rv64imac.layout(n, l, lp)['log_carriers']} has no pinned row yet")
            continue
        e = entry(n, l, P, pcs, log_max, lp)
        assert e["admitted"], name
        t_rule = {}
        if l:
            t = rv64imac.t_rule_entry(n, l, P, lp, sites=shared.frontend_sites)
            t_rule = {k: t[k] for k in ("product", "pairs") if k in t}
        out["campaign"][name] = dict(n=n, l=l, P=f"{P:04x}", lp=lp, t_rule=t_rule, **e)
        s = e["summary"]
        k0 = s["kappa0_log2"]
        shapes = " ".join(f"{k} t={b['t']} s={b['s']} words={b['proof_elements']} (BitZ t={b['bitz']['t']} "
                          f"words={b['bitz']['proof_elements']})" for k, b in t_rule.items())
        print(f"{name}: n={n} l={l} lp={lp} N=2^{e['layout']['log_carriers']} sigma_L={s['sigma_L']} "
              f"kappa0={'none' if k0 is None else f'2^{k0:.2f}'} frontend 2^{s['interactive_error_log2']:.2f} "
              f"worst run 2^{s['max_run_rate_log2']:.2f} PCS 2^{e['pcs']['interactive_error_log2']:.2f} "
              f"with PCS 2^{e['combined_interactive_log2']:.2f}{' BitZ ' + shapes if shapes else ''}")
    print(f"RV64IMAC carrier count <= BitZ's for 25 <= n <= {n_max}; {len(moved)} design C configurations on the row of "
          "half the carriers")
    print(f"t rule: {len(t_moved)} admitted full-set configurations of 25 <= n <= {n_max} move BitZ's shape "
          f"(t = {out['t_rule_moved']['t'][0]}..{out['t_rule_moved']['t'][1]}); only BitZ's own sites change")
    with open(os.path.join(HERE, "ledger-rv64imac-large.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
