#!/usr/bin/env python3
"""The certified PCS rows (bitz.md M17): the carrier counts N = 2^log whose `wide-c-v1` catalog row has its SIS and
Fiat-Shamir certification in this directory, with the catalog and the digests that certification fixes. binary-jolt
pins exactly these rows: crates/binary-jolt/tools/gen_pcs_pins.py refuses any other row, and the test
`pcs::tests::pins_are_the_certified_rows` checks crates/binary-jolt/src/pcs_pins.rs against this file. Both also
re-derive the rows from the evidence (the generator with derive() below, the test with the same assertions in Rust)
and refuse a certified-rows.json that differs from that derivation.

Evidence per row (each asserted here):
  2^18..2^26  T79 the base protocol. pcs_sites_base.json: every PCS site <= 2^-128 per query with grinding; its plan_digest is the
              PLANSUM digest of base/probe-wide.tsv. base/sis-summary.json: every SIS instance of the ordinary
              schedule >= 169.07 modeled quantum bits, none below 169 (sis_summary), and the binary root's B, D and
              q24 A instances at the row's geometry >= 169.07 (extra_cells, root_cells). The catalogs the probe evaluated are
              tests/fixtures/catalog-cache-wide/ (SHA-256 list catalog-cache-wide.sha256) for
              2^18..2^25; 2^26's are large-rows/catalogs/'s.
  2^26..2^28  Akita 5f3ff8d6. large-rows/pcs_sites_large.json: every PCS site <= 2^-128 per query, every Fiat-Shamir run
              >= 128 bits per query, every SIS instance >= 169.07 modeled quantum bits, the exact binding instance
              > 169 quantum and >= 128 classical bits, and the catalog_sha256 of large-rows/catalogs/.
  2^29..2^32  Akita 84695eaa (stage 2, block-diagonal A). block-rows/pcs_sites_block.json: the same assertions, with
              the catalog_sha256 of block-rows/catalogs/.
A row has at most one of these large evidence sets.
A row's digest and grinding-plan digest are functions of its catalog's native row (Akita's schedule_row_digest and
the binary root plan): the Rust test recomputes both from the catalog file named here.

Output: certified-rows.json, rows contiguous from 2^18, each with log_carriers, catalog (path from the repository
root), catalog_sha256, plan_digest (the plan the evidence prices; null where it names the catalog only) and evidence.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
LOG_MIN = 18
BASE_CATALOGS = "tests/fixtures/catalog-cache-wide"
# The large evidence sets: (site ledger, its catalogs).
LARGE = [("large-rows/pcs_sites_large.json", "docs/security/artifacts/large-rows/catalogs"),
         ("block-rows/pcs_sites_block.json", "docs/security/artifacts/block-rows/catalogs")]


def catalog_name(log):
    return f"native-catalog-current-{log}-binary-claim-wide-c-v1.json"


def sha256(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def root_cells(log):
    """The binary root's SIS instances at N = 2^log (sis.tex): the outer B (rank 2, width 243 C) and D (rank 2, width
    ceil(162 C / 64)) digit tables at l_inf radius 7 and the q24 root A (rank 3, width m = N / (4 C), radius
    4 Gamma Delta = 1,506,960), C = clamp(N / 2^15, 256, 1024) (pcs-a.tex). sis_summary covers the ordinary schedule
    only; these are base/sis-summary.json's extra_cells."""
    n = 1 << log
    c = min(max(n >> 15, 256), 1024)
    return [(f"binary B image digits C={c}", "rank=2", f"width={243 * c}", "linf=7"),
            (f"binary D U digits C={c}", "rank=2", f"width={-(-162 * c // 64)}", "linf=7"),
            ("q24 A", "rank=3", f"width={n // (4 * c)}", "eta=1506960")]


def root_cells_certified(log, cells):
    """Every root instance of 2^log has a record in cells at >= 169.07 modeled quantum bits."""
    for want in root_cells(log):
        found = [x for x in cells if (x["name"], x["rank"], x["width"], x["radius"]) == want]
        assert found, f"2^{log}: no SIS record for {want}"
        bits = float(found[0]["rop"].split("log2:")[1].split("}")[0])
        assert bits >= 169.07, f"2^{log}: {want} at {bits}"


def derive():
    """The certified rows as certified-rows.json lists them, every assertion below holding, and a summary line per
    row."""
    base_ledger = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    summary = json.load(open(os.path.join(HERE, "base", "sis-summary.json")))
    sis32, cells = summary["sis_summary"], summary["extra_cells"]
    listed = dict(line.split()[::-1] for line in open(os.path.join(ROOT, BASE_CATALOGS + ".sha256")))
    rows = {}
    for log, e in base_ledger.items():
        s = sis32[log]
        assert all(x["meets_target"] for x in e["sites"]) and e["min_margin_bits"] >= 0, log
        assert s["min_bits"] >= 169.07 and s["below169"] == 0, log
        root_cells_certified(int(log), cells)
        rows[int(log)] = dict(plan_digest=e["plan_digest"],
                              evidence=["pcs_sites_base.json", "base/sis-summary.json"])
    for ledger, catalogs in LARGE:
        for log, e in json.load(open(os.path.join(HERE, ledger)))["per_log_carriers"].items():
            assert all(x["meets_target"] for x in e["sites"]) and e["min_margin_bits"] >= 0, log
            assert e["fs_min_bits_per_query"] >= 128, log
            assert e["sis_min_bits"] >= 169.07, log
            assert e["sis_exact_min"]["quantum_bits"] > 169 and e["sis_exact_min"]["classical_bits_at_least"] >= 128, log
            row = rows.setdefault(int(log), dict(plan_digest=None, evidence=[]))
            assert "catalog_sha256" not in row, f"2^{log} has two large evidence sets"
            row["catalog_sha256"], row["catalogs"] = e["catalog_sha256"], catalogs
            row["evidence"].append(ledger)
    logs = sorted(rows)
    assert logs == list(range(LOG_MIN, LOG_MIN + len(logs))), logs
    out, lines = [], []
    for log in logs:
        row = rows[log]
        if "catalog_sha256" in row:
            catalog = f"{row['catalogs']}/{catalog_name(log)}"
            assert sha256(catalog) == row["catalog_sha256"], log
        else:
            catalog = f"{BASE_CATALOGS}/{catalog_name(log)}"
            assert sha256(catalog) == listed[catalog_name(log)], log
        digest = sha256(catalog)
        out.append(dict(log_carriers=log, catalog=catalog, catalog_sha256=digest, plan_digest=row["plan_digest"],
                        evidence=row["evidence"]))
        lines.append(f"2^{log}: catalog {digest[:16]} ({catalog.split('/')[-2]}) plan "
                     f"{(row['plan_digest'] or 'from the catalog')[:16]} evidence {', '.join(row['evidence'])}")
    return out, lines


def main():
    out, lines = derive()
    print("\n".join(lines))
    doc = {"note": "generated by certified_rows.py from the SIS and Fiat-Shamir evidence; the rows Magnetar may pin "
                   "(gen_pcs_pins.py, pcs::tests::pins_are_the_certified_rows)",
           "rows": out}
    with open(os.path.join(HERE, "certified-rows.json"), "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"certified rows 2^{out[0]['log_carriers']}..2^{out[-1]['log_carriers']}")


if __name__ == "__main__":
    sys.exit(main())
