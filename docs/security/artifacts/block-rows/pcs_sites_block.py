#!/usr/bin/env python3
"""PCS site ledger for the wide-c-v1 block rows 2^29..2^32 (block-diagonal A) from the Akita probe run.

Input: probe-29-32.tsv and probe-29-32-exact.tsv (the Akita tree's specs/evidence/binary-source-block-rows/,
copied here with the catalogs they evaluated). The site model and every check are ../large-rows/pcs_sites_large.py's
(site_ledger): the three unplanned root sites (field-switch lambda, its log2 N rounds, J), the planned runs at their
exact cardinalities, every site at <= 2^-128 per query with grinding, every SIS instance at >= 169.07 modeled quantum
bits (ProvenAboveTarget), the exact binding instance above 169 quantum and 128 classical bits, and the catalogs'
SHA-256 equal to the pinned ones (crates/binary-jolt/src/pcs_pins.rs). Blocks change none of the root sites: the column
challenges are shared by the blocks (one work run over C = 1024 coordinates), and J has one independent row per A
owner and A row, so its error stays q^-7 for any number of blocks (Akita specs/binary-source-block-rows.md (b), (c)).

Block-row checks (asserted from the ROW and ROOTSIS records): C = 1024; the default A blocks, a_block_rows =
min(m, 65536) with G = m / a_block_rows blocks (2, 4, 8, 16); root A_q24 at width a_block_rows; root B at width
243 C G within the generated rank-two cutoff 106,021,444 (akita-params sis/generated_sis_table, q128 d 64 rank 2
radius 7, Exact); root D at 2592.

Output: pcs_sites_block.json (per_log_carriers 29..32; the fields of pcs_sites_large.json plus a_block_rows, blocks).
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "large-rows"))
sys.dont_write_bytecode = True
from pcs_sites_large import site_ledger  # noqa: E402

B_RANK_TWO_CUTOFF = 106_021_444


def main():
    rows = site_ledger(os.path.join(HERE, "probe-29-32.tsv"), os.path.join(HERE, "probe-29-32-exact.tsv"),
                       os.path.join(HERE, "catalogs"))
    records = {}
    for line in open(os.path.join(HERE, "probe-29-32.tsv")):
        t = line.rstrip("\n").split("\t")
        if t[0] == "ROW":
            records.setdefault(int(t[1]), {})["row"] = dict(kv.split("=", 1) for kv in t[2:])
        elif t[0] == "ROOTSIS":
            records.setdefault(int(t[1]), {})[t[2]] = dict(kv.split("=", 1) for kv in t[3:6])
    assert sorted(rows) == ["29", "30", "31", "32"], sorted(rows)
    for log, v in rows.items():
        r = records[int(log)]
        C, m, a, g = (int(r["row"][k]) for k in ("columns", "ring_rows", "a_block_rows", "blocks"))
        assert C == 1024 and m == 2**int(log) // (4 * C) == v["m"], log
        assert a == min(m, 65536) and g == m // a and g == 2**(int(log) - 28), log
        assert int(r["A_q24"]["width"]) == a and int(r["A_q24"]["rank"]) == 3, log
        assert int(r["B"]["width"]) == 243 * C * g <= B_RANK_TWO_CUTOFF and int(r["B"]["rank"]) == 2, log
        assert int(r["D"]["width"]) == 2592, log
        v["a_block_rows"], v["blocks"] = a, g
        print(f"2^{log}: G = {g} blocks of {a} rows, root B width {243 * C * g} (cutoff {B_RANK_TWO_CUTOFF})")
    out = {"source": "the Akita probe of the wide-c-v1 block-row catalogs 2^29..2^32 (Akita "
                     "specs/evidence/binary-source-block-rows/), site model of pcs_sites_base.py",
           "per_log_carriers": rows}
    json.dump(out, open(os.path.join(HERE, "pcs_sites_block.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
