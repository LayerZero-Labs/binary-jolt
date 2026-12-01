#!/usr/bin/env python3
"""Check that the full pass's library-test shards select every library test exactly once.

Usage: check_lib_test_shards.py LIB_TEST_BINARY < SHARDS_JSON

SHARDS_JSON is the lib-tests job's matrix (full-tests.yml): a list of {"shard": name, "filter": libtest arguments}.
The script lists every test of the binary (libtest --list), then the tests each shard's filter selects, and fails
unless each test is selected by exactly one shard. It runs no test.
"""
import json
import shlex
import subprocess
import sys
from collections import Counter


def listed(binary, args):
    out = subprocess.run([binary, "--list", "--format", "terse", *args], check=True, capture_output=True, text=True)
    return [line[: -len(": test")] for line in out.stdout.splitlines() if line.endswith(": test")]


def main():
    binary = sys.argv[1]
    shards = json.load(sys.stdin)
    if not shards:
        sys.exit("no shards given")
    everything = listed(binary, [])
    count = Counter()
    for shard in shards:
        names = listed(binary, shlex.split(shard["filter"]))
        print(f"{shard['shard']}: {len(names)} tests ({shard['filter']})")
        count.update(names)
    missing = sorted(n for n in everything if count[n] == 0)
    repeated = sorted(n for n, k in count.items() if k > 1)
    for name in missing:
        print(f"::error::no shard runs {name}")
    for name in repeated:
        print(f"::error::{count[name]} shards run {name}")
    print(f"{len(everything)} tests, {len(missing)} in no shard, {len(repeated)} in more than one")
    sys.exit(1 if missing or repeated else 0)


if __name__ == "__main__":
    main()
