#!/usr/bin/env python3
"""Compare complete guest proofs in fresh processes, alternating execution order."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from trace_benchmark import guest


def measure(binary, directory, backend, verify_reps, encoding="stock"):
    if encoding == "stock":
        command = [binary, "--guest", directory, "--pcs", backend]
    else:
        fixture = directory / "fixture"
        command = [binary, "--zkvm", directory, fixture if fixture.is_dir() else directory,
                   backend, encoding, "1"]
    if verify_reps:
        command.extend(["--verify-reps", str(verify_reps)])
    with tempfile.TemporaryFile(mode="w+") as log:
        child = subprocess.Popen(command, stdout=log, stderr=log)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        log.seek(0)
        output = log.read()
    if child.returncode:
        raise RuntimeError(f"{binary.name} on {directory.name} ({backend})\n{output}")
    record = next(line for line in output.splitlines() if line.startswith("rep="))
    fields = dict(word.split("=", 1) for word in record.split())
    result = {k: float(fields[k]) for k in ("witness_ms", "prove_ms", "verify_ms")}
    result.update(n=int(fields["n"]), bytes=int(fields["bytes"]), encoding=encoding)
    for key in ("commit_ms", "frontend_ms", "open_ms"):
        if key in fields:
            result[key] = float(fields[key])
    result["sha256"] = fields["sha256"]
    if encoding != "stock":
        for line in output.splitlines():
            if line.startswith(("protocol=", "pc_block_bits=")):
                meta = dict(word.split("=", 1) for word in line.split())
                for key in ("index_bytes", "carriers", "pc_block_bits", "projection_fields"):
                    if key in meta:
                        result[key] = int(meta[key])
    # Darwin returns bytes, Linux returns KiB. This is one fresh child per proof.
    result["peak_rss_bytes"] = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if verify_reps:
        replay = next(line for line in output.splitlines() if line.startswith("verify_reps="))
        result["verify_median_us"] = float(dict(word.split("=") for word in replay.split())["verify_median_us"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bin", type=Path, required=True)
    parser.add_argument("--head-bin", type=Path, required=True)
    encodings = ("stock", "packed", "pc-one-hot", "one-hot")
    parser.add_argument("--base-encoding", choices=encodings, default="stock")
    parser.add_argument("--head-encoding", choices=encodings, default="stock")
    parser.add_argument("--guest", type=Path, action="append", default=[], help="Existing guest directory with program.elf")
    parser.add_argument("--kind", choices=("add", "mul", "mul-chain"), action="append", default=[], help="Generate a CI trace")
    parser.add_argument("--log", type=int, default=25)
    parser.add_argument("--backend", choices=("whir", "flock-fast", "flock-slim"), action="append")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1, help="Paired warmups per case, recorded separately")
    parser.add_argument("--verify-reps", type=int, default=0, help="Extra warm verifications per proof (both binaries must support this flag)")
    parser.add_argument("--out", type=Path, required=True, help="Raw JSON Lines output")
    args = parser.parse_args()
    if not args.guest and not args.kind:
        parser.error("supply a guest or a CI trace kind")
    if min(args.verify_reps, args.warmups) < 0 or args.repeats < 1:
        parser.error("invalid repetition count")
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        parser.error("peak RSS measurement supports macOS and Linux")
    bins = {"base": args.base_bin.resolve(), "head": args.head_bin.resolve()}
    modes = {"base": args.base_encoding, "head": args.head_encoding}
    with tempfile.TemporaryDirectory() as scratch:
        guests = [path.resolve() for path in args.guest]
        for kind in args.kind:
            directory = Path(scratch) / f"{kind}-{args.log}"
            guest(directory, "HEAD", args.log, kind)
            guests.append(directory)
        digests = {}
        with args.out.open("x") as out:
            for run in range(-args.warmups, args.repeats):
                for directory in guests:
                    for slot, backend in enumerate(args.backend or ["flock-fast", "whir"]):
                        order = ("base", "head") if (run + slot) % 2 == 0 else ("head", "base")
                        for label in order:
                            row = measure(bins[label], directory, backend, args.verify_reps, modes[label])
                            fingerprint = (row["bytes"], row["sha256"])
                            if digests.setdefault((directory, backend, modes[label]), fingerprint) != fingerprint:
                                raise RuntimeError(f"proof bytes changed on {directory.name} ({backend})")
                            row.update(binary=label, guest=directory.name, backend=backend, run=run, warmup=run < 0)
                            out.write(json.dumps(row) + "\n")
                            out.flush()
                            print(f"{directory.name} {backend} {label} {run}: {row['prove_ms']} ms", flush=True)


if __name__ == "__main__":
    main()
