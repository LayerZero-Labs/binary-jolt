#!/usr/bin/env python3
"""BitZ Fiat-Shamir ledger for large traces (bitz.md M17).

ledger_bitz.py already checks every frontend site and squeeze run for n = 9..32 (every l, every op-set class, and
design C's pair table for every l, l'), so admitting larger n adds no frontend site outside its check. Its
ledger-bitz.json lists the combined (frontend + PCS) figures for n = 17..24 only. This script adds them, unchanged in
method (ledger_bitz.entry_for), for every n from 25 up to the largest admitted one: the shapes whose carrier count
N = 2^(n_G - 7) has a pinned row (crates/binary-jolt/src/pcs/pins.rs; the BitZ record keeps the rows 2^18..2^28 it
ran with, BITZ_LOG_MAX). A shape without a row is listed as rejected.
PCS figures: T79 the base protocol's rows 2^18..2^26 (pcs_sites_base.json) and the rows 2^27, 2^28 of Akita 5f3ff8d6
(catalogs unchanged from 5c889047; large-rows/pcs_sites_large.json, same site model; its 2^26 entry equals T79's).

Also listed: the campaign's shapes at classic k = 25, 26, 27 (arithmetic and bignum-mul at n = k, divrem at
n = k - 1; e2e_bench's l and l').

Output: ledger-bitz-large.json. Asserts: every listed shape has all runs within the per-query target, and every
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

PINS = os.path.join(HERE, "..", "..", "..", "crates", "binary-jolt", "src", "pcs", "pins.rs")
BITZ_LOG_MAX = 28
# (workload, n, l, P, lp) of the large-n campaign (classic k = 25, 26, 27).
CAMPAIGN = [("arithmetic-3690000", 25, 0, 0x0000, 0), ("divrem-208000", 24, 22, 0x1FF6, 0),
            ("bignum-mul-230000", 25, 8, 0x0009, 23),
            ("arithmetic-7380000", 26, 0, 0x0000, 0), ("divrem-417000", 25, 23, 0x1FF6, 0),
            ("bignum-mul-461000", 26, 8, 0x0009, 24),
            ("arithmetic-14700000", 27, 0, 0x0000, 0), ("divrem-834000", 26, 24, 0x1FF6, 0),
            ("bignum-mul-922000", 27, 8, 0x0009, 25)]


def entry(n, l, P, pcs, log_max, lp=0):
    lay = bitz.layout(n, l, lp)
    if lay["log_carriers"] > log_max:
        lg = bitz.frontend_sites(n, l, P=P, lp=lp)
        s = bitz.summary(lg)
        bitz.check_frontend(n, l, P, lg, s, lp)
        return dict(layout=lay, admitted=False, reason=f"N = 2^{lay['log_carriers']} has no pinned row")
    e = bitz.entry_for(n, l, P, pcs, False, lp)
    e["admitted"] = True
    return e


def main():
    pcs = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    large = json.load(open(os.path.join(HERE, "large-rows", "pcs_sites_large.json")))["per_log_carriers"]
    for log, v in large.items():
        if log in pcs:
            assert (pcs[log]["interactive_error_num"], pcs[log]["interactive_error_den"]) == \
                (v["interactive_error_num"], v["interactive_error_den"]), log
        pcs.setdefault(log, v)
    # The BitZ record: the rows pinned when BitZ ran large traces (2^18..2^28). The RV64IMAC protocol's larger range (the block rows
    # 2^29..2^32) is ledger_rv64imac_large.py's; these rows are still the first ones of crates/binary-jolt/src/pcs/pins.rs.
    log_max = BITZ_LOG_MAX
    logs = sorted(int(x) for x in re.findall(r"log_carriers: (\d+),", open(PINS).read()))[:log_max - 17]
    assert logs == list(range(18, log_max + 1)) and all(str(x) in pcs for x in logs), (logs, sorted(pcs))
    n_max = log_max - 1
    out = dict(version="BitZ large traces: ledger_bitz.entry_for for n = 25..N_MAX on the pinned rows "
                       f"2^18..2^{log_max} (T79 the base protocol to 2^26, Akita 5f3ff8d6 rows 2^27/2^28)",
               log_max=log_max, n_max=n_max,
               pcs={log: dict((k, pcs[str(log)][k]) for k in ("columns", "m", "site_count", "interactive_error_log2",
                                                               "min_margin_bits")) for log in logs if log >= 26},
               frontend={}, op_sets={}, pairs={}, campaign={})
    for n in range(25, n_max + 1):
        out["frontend"][n] = {l: entry(n, l, bitz.FULL, pcs, log_max) for l in range(1, n)}
        for key, P in rv64m.OP_SETS.items():
            if P == bitz.FULL:
                continue
            out["op_sets"].setdefault(key, {})[n] = ({0: entry(n, 0, 0, pcs, log_max)} if P == 0 else
                                                     {l: entry(n, l, P, pcs, log_max) for l in range(1, n)})
        out["pairs"][n] = {lp: entry(n, rv64m.L_MIN, 0x0009, pcs, log_max, lp) for lp in range(rv64m.L_MIN, n + 1)}
        admitted = [l for l, e in out["frontend"][n].items() if e["admitted"]]
        # n < N_MAX: every l (N <= 2^(n+2) <= 2^LOG_MAX); n = N_MAX: l <= n - 5 (n_G = n + 8).
        assert admitted == list(range(1, n if n < n_max else n - 4)), (n, admitted)
        print(f"n = {n}: full set admitted for l = 1..{admitted[-1]}")
    for name, n, l, P, lp in CAMPAIGN:
        if bitz.layout(n, l, lp)["log_carriers"] > log_max:
            print(f"{name}: N = 2^{bitz.layout(n, l, lp)['log_carriers']} has no pinned row yet")
            continue
        e = entry(n, l, P, pcs, log_max, lp)
        assert e["admitted"], name
        out["campaign"][name] = dict(n=n, l=l, P=f"{P:04x}", lp=lp, **e)
        s = e["summary"]
        k0 = s["kappa0_log2"]
        print(f"{name}: n={n} l={l} lp={lp} N=2^{e['layout']['log_carriers']} sigma_L={s['sigma_L']} "
              f"kappa0={'none' if k0 is None else f'2^{k0:.2f}'} frontend 2^{s['interactive_error_log2']:.2f} "
              f"worst run 2^{s['max_run_rate_log2']:.2f} PCS 2^{e['pcs']['interactive_error_log2']:.2f} "
              f"with PCS 2^{e['combined_interactive_log2']:.2f}")
    with open(os.path.join(HERE, "ledger-bitz-large.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
