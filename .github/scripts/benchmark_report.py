"""Publish one numeric comparison for the current PR and target commits."""
import argparse
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess

MARKER = "<!-- trace-benchmarks-v1 -->"
METRICS = (("prove_ms", "Prove ms", 1), ("verify_ms", "Verify ms", 1), ("proof_bytes", "Proof bytes", 1),
           ("prove_peak_bytes", "Prover MiB", 2**20), ("verify_peak_bytes", "Verifier MiB", 2**20))


def render(directory, base, head):
    lines = [MARKER, "### Trace benchmarks", "",
             f"Target `{base[:12]}` → PR `{head[:12]}`. Each cell shows target → PR and the percent change.",
             "Medians of three verified proofs per revision on the same runner. Memory is peak resident size "
             "during the call. The driver releases the prover key and witness before measuring verification.",
             "MUL-CHAIN checks both halves of each full product in 8,388,600 guest steps and pads to exactly 2^23 rows.", "",
             "| Guest steps (rounded up) | Backend | Guest | " + " | ".join(name for _, name, _ in METRICS) + " |",
             "|---|---|---|" + "---:|" * len(METRICS)]
    cases = itertools.product((17, 20, 25), ("whir", "flock"), ("add", "mul"))
    mul_chain = ((23, backend, "mul-chain") for backend in ("whir", "flock"))
    for log, backend, guest in itertools.chain(cases, mul_chain):
        path = directory / f"trace-result-{log}-{backend}-{guest}" / "benchmark.json"
        data = json.loads(path.read_text())
        if (data["log"], data["backend"], data["guest"]) != (log, backend, guest):
            raise ValueError(f"{path}: wrong case")
        values = []
        for label, sha in (("base", base), ("head", head)):
            case = data[label]
            samples = case["samples"]
            if case["sha"] != sha or len(samples) != 3 or any(s["steps"] != 2**log - 8 for s in samples):
                raise ValueError(f"{path}: wrong revision or workload")
            row = []
            for key, _, divisor in METRICS:
                numbers = [s[key] for s in samples]
                if not all(type(n) is int and 0 < n < 2**63 for n in numbers):
                    raise ValueError(f"{path}: invalid {key}")
                row.append(statistics.median(numbers) / divisor)
            values.append(row)
        cells = []
        for (before, after), (_, _, divisor) in zip(zip(*values), METRICS):
            precision = 1 if divisor > 1 else 0
            cells.append(f"{before:,.{precision}f} → {after:,.{precision}f} ({100*(after/before-1):+.1f}%)")
        name = {"whir":"WHIR", "flock":"Ligerito"}[backend]
        lines.append(f"| 2^{log} | {name} | {guest.upper()} | " + " | ".join(cells) + " |")
    keccak = json.loads((directory / "trace-result-23-flock-keccak" / "benchmark.json").read_text())
    if (keccak["guest"], keccak["backend"], keccak["log"]) != ("keccak", "flock", 23):
        raise ValueError("wrong Keccak benchmark")
    lines.extend(("", "### Keccak-256 chain", "",
                  "100,000 dependent calls with checked stores and Flock Fast. Each sample includes full guest verification.",
                  "End-to-end time runs from native discovery through verification.", "",
                  "| Revision | Active CPU rows | Padded CPU rows | Prove ms | Verify ms | End to end ms | Proof bytes |",
                  "|---|---:|---:|---:|---:|---:|---:|"))
    for side, sha in (("base", base), ("head", head)):
        case = keccak[side]
        samples = case["samples"]
        if case["sha"] != sha:
            raise ValueError("wrong Keccak benchmark revision")
        if side == "base" and samples == []:
            lines.append("| Target (guest unavailable) | — | — | — | — | — | — |")
            continue
        if len(samples) != 3 or any(sample["calls"] != 100_000 for sample in samples):
            raise ValueError("wrong Keccak workload")
        for sample in samples:
            if not (type(sample["steps"]) is int and 0 < sample["steps"] <= 2**32
                    and sample["n"] == (sample["steps"] - 1).bit_length()
                    and type(sample["proof_bytes"]) is int and 0 < sample["proof_bytes"] < 2**63):
                raise ValueError("invalid Keccak proof geometry")
            for key in ("prove_ms", "verify_ms", "end_to_end_ms"):
                if type(sample[key]) not in (int, float) or not 0 < sample[key] < 2**63:
                    raise ValueError(f"invalid Keccak timing for {key}")
        def med(key):
            return statistics.median(sample[key] for sample in samples)
        label = "Target" if side == "base" else "PR"
        lines.append(f"| {label} | {med('steps'):,} | {2**int(med('n')):,} | {med('prove_ms'):,.1f} | "
                     f"{med('verify_ms'):,.2f} | {med('end_to_end_ms'):,.1f} | {med('proof_bytes'):,} |")
    run = os.environ.get("BENCHMARK_RUN_ID", os.environ["GITHUB_RUN_ID"])
    lines.extend(("", f"[Run and raw samples](https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run})"))
    return "\n".join(lines)


def api(endpoint, *opts, body=None):
    command = ["gh", "api", endpoint, *opts]
    if body is not None:
        command.extend(("--input", "-"))
    out = subprocess.check_output(command, input=json.dumps(body) if body is not None else None, text=True)
    return json.loads(out)


def post(number, directory):
    repo = os.environ["GITHUB_REPOSITORY"]
    pr = api(f"repos/{repo}/pulls/{number}")
    revisions = (pr["base"]["sha"], pr["head"]["sha"])
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
        event_pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
        run_revisions = (event_pr["base"]["sha"], event_pr["head"]["sha"])
        if run_revisions != revisions:
            print(f"PR #{number} changed since this benchmark run. Skipping its superseded comparison.")
            return
    body = render(directory, *revisions)
    endpoint = f"repos/{repo}/issues/{number}/comments"
    pages = api(endpoint + "?per_page=100", "--paginate", "--slurp")
    existing = next((c for page in pages for c in page if c["user"]["login"] == "github-actions[bot]"
                     and c["body"].startswith(MARKER)), None)
    if existing:
        api(f"repos/{repo}/issues/comments/{existing['id']}", "-X", "PATCH", body={"body":body})
    else:
        api(endpoint, "-X", "POST", body={"body":body})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pr", type=int)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    post(args.pr, args.directory)
