#!/usr/bin/env python3
"""Generate src/pcs/pins.rs, the pinned PCS rows (R5) and verifier-setup pins (key cache Level 1), from the binary's
own derivation instead of hand-typed digests, for exactly the certified rows.

Inputs (one row per N = 2^log, contiguous from 2^18):
  PINS       `e2e_bench --pins [--logs ...]` output: `pin log_carriers=L row=<hex> plan=<hex> seed_digest=<hex>`
  VERIFIER   `e2e_bench --verifier-pins [--logs ...]` output: `verifier_pin log_carriers=L digest=<hex>`
  CATALOGS   the BINARY_SOURCE_CATALOG_CACHE directory those runs planned into
             (`native-catalog-current-L-binary-claim-wide-c-v1.json`); `catalog_sha256` is each file's SHA-256.
  CERTIFIED  docs/security/artifacts/certified-rows.json (the default), the rows with SIS and Fiat-Shamir
             certification, generated from the evidence by certified_rows.py there. CERTIFIED must be exactly what
             certified_rows.derive() re-derives from the evidence now (a hand-edited or stale manifest is refused).
The table pins exactly the certified rows, whatever logs PINS lists. A row absent from CERTIFIED is refused, and so
is a row whose planned catalog's SHA-256 is not the certified catalog's or whose plan digest is not the one the
evidence prices, and inputs that omit a certified row. The row and plan digests are functions of the catalog:
`pcs::tests::pins_are_the_certified_rows` recomputes both from the certified catalog file. Every row's seed digest
must be the registered seed's.

usage: gen_pcs_pins.py PINS VERIFIER CATALOGS [OUT] [--certified CERTIFIED]
       (OUT default: ../src/pcs/pins.rs beside this script)
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(HERE, "..", "..", "..", "docs", "security", "artifacts")
REGISTERED_SETUP_SEED_DIGEST = "9ddc1cc05ec1ed5ba6fce62810fa88d54ecfabb6b2e361b6e834af136a89eb85"
LOG_MIN = 18
CERTIFIED = os.path.join(ARTIFACTS, "certified-rows.json")


def parse(path, pattern):
    rows = {}
    for line in open(path):
        m = re.match(pattern, line.strip())
        if m:
            log = int(m.group(1))
            if log in rows:
                raise SystemExit(f"{path}: two lines for log {log}")
            rows[log] = m.groups()[1:]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pins")
    ap.add_argument("verifier")
    ap.add_argument("catalogs")
    ap.add_argument("out", nargs="?", default=os.path.join(HERE, "..", "src", "pcs", "pins.rs"))
    ap.add_argument("--certified", default=CERTIFIED)
    args = ap.parse_args()
    h = r"([0-9a-f]{64})"
    pins = parse(args.pins, rf"^pin log_carriers=(\d+) row={h} plan={h} seed_digest={h}$")
    verifier = parse(args.verifier, rf"^verifier_pin log_carriers=(\d+) digest={h}$")
    manifest = json.load(open(args.certified))["rows"]
    sys.path.insert(0, ARTIFACTS)
    sys.dont_write_bytecode = True  # no __pycache__ in the hashed source tree
    import certified_rows  # noqa: E402
    if manifest != certified_rows.derive()[0]:
        raise SystemExit(f"{args.certified} is not the rows the evidence certifies: re-run "
                         "docs/security/artifacts/certified_rows.py")
    certified = {r["log_carriers"]: r for r in manifest}
    logs = sorted(pins)
    uncertified = [log for log in logs if log not in certified]
    if uncertified:
        raise SystemExit(f"rows {uncertified} are not certified ({args.certified}): a row is pinned only with its SIS "
                         "and Fiat-Shamir evidence (docs/security/artifacts/certified_rows.py)")
    if logs != sorted(certified):
        raise SystemExit(f"rows {logs} are not the certified rows {sorted(certified)}")
    if not logs or logs != list(range(LOG_MIN, LOG_MIN + len(logs))):
        raise SystemExit(f"rows must be contiguous from 2^{LOG_MIN}: {logs}")
    if sorted(verifier) != logs:
        raise SystemExit(f"verifier pins {sorted(verifier)} do not match rows {logs}")
    body = []
    for log in logs:
        row, plan, seed = pins[log]
        cert = certified[log]
        if seed != REGISTERED_SETUP_SEED_DIGEST:
            raise SystemExit(f"log {log}: seed digest {seed} is not the registered seed's")
        cat = os.path.join(args.catalogs, f"native-catalog-current-{log}-binary-claim-wide-c-v1.json")
        catalog = hashlib.sha256(open(cat, "rb").read()).hexdigest()
        if catalog != cert["catalog_sha256"]:
            raise SystemExit(f"log {log}: planned catalog {catalog} is not the certified {cert['catalog_sha256']}")
        if cert["plan_digest"] is not None and plan != cert["plan_digest"]:
            raise SystemExit(f"log {log}: plan {plan} is not the certified {cert['plan_digest']}")
        body.append(f"    Pin {{\n        log_carriers: {log},\n        row_digest: hex32(\"{row}\"),\n"
                    f"        grinding_plan_digest: hex32(\"{plan}\"),\n        catalog_sha256: \"{catalog}\",\n"
                    f"        verifier_setup: Some(hex32(\"{verifier[log][0]}\")),\n    }},")
    text = ("// @generated by crates/binary-jolt/tools/gen_pcs_pins.py from `e2e_bench --pins`, `e2e_bench\n"
            "// --verifier-pins` and the catalogs they planned. Do not edit by hand: re-derive and regenerate.\n"
            f"// Rows 2^{logs[0]}..=2^{logs[-1]} (geometry `wide-c-v1`, shape `binary-claim`).\n"
            "pub const PINS: &[Pin] = &[\n" + "\n".join(body) + "\n];\n")
    with open(args.out, "w") as f:
        f.write(text)
    print(f"wrote {args.out}: {len(logs)} rows 2^{logs[0]}..=2^{logs[-1]}, each certified")


if __name__ == "__main__":
    main()
