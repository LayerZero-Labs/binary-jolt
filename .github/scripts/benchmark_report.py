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
             "during the call. The driver releases the prover key and witness before measuring verification.", "",
             "| Trace | Backend | Guest | " + " | ".join(name for _, name, _ in METRICS) + " |",
             "|---|---|---|" + "---:|" * len(METRICS)]
    for log, backend, guest in itertools.product((17, 20, 25), ("whir", "flock"), ("add", "mul", "reth")):
        if guest == "reth" and log != 25:
            continue
        path = directory / f"trace-result-{log}-{backend}-{guest}" / "benchmark.json"
        data = json.loads(path.read_text())
        if (data["log"], data["backend"], data["guest"]) != (log, backend, guest):
            raise ValueError(f"{path}: wrong case")
        values = []
        for label, sha in (("base", base), ("head", head)):
            case = data[label]
            samples = case["samples"]
            if case["sha"] != sha or len(samples) != 3:
                raise ValueError(f"{path}: wrong revision or workload")
            expected_steps = 25_963_175 if guest == "reth" else 2**log - 8
            if any(s["steps"] != expected_steps for s in samples):
                raise ValueError(f"{path}: unexpected guest instruction count")
            if guest == "reth" and label == "head" and any(s.get("cycles_to_halt") != 32_932_781 for s in samples):
                raise ValueError(f"{path}: unexpected Reth cycle count")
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
        workload = "Reth #26,439,257" if guest == "reth" else guest.upper()
        lines.append(f"| 2^{log} | {name} | {workload} | " + " | ".join(cells) + " |")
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
