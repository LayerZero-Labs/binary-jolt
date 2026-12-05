"""Run the same near-full guest on the target and PR corpus binaries."""
import argparse
import json
import os
import shutil
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/fixture-guests/asm"))
import gen_review_elfs as rv


MUL_CHAIN_SHA256 = "6d0a00c63d80f79625823ef7be872b68bc55f7bb60edd82d36d7ac985688c5a2"


def admits_l_eq_n(revision):
    """Whether the revision admits an M table as large as the trace (ℓ = n, rv64m.md M4). One that does not pads a run
    with more than T/2 M cycles to the next n."""
    try:
        src = subprocess.check_output(
            ["git", "show", f"{revision}:crates/magnetar/src/subprotocols/mtable.rs"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return False
    return "(l <= n).then_some(l)" in src


def guest(directory, revision, log, kind):
    directory.mkdir()
    (directory / "program.json").write_text(json.dumps({"mem_conf": rv.MC}))
    if kind == "mul-chain":
        if log != 25:
            raise ValueError("the mul-chain ELF runs 2^25 - 8 instructions")
        shutil.copyfile(ROOT / "tests/fixtures/benchmarks/mul-chain.elf", directory / "program.elf")
        # 229,823 iterations of 64 full products, each one MUL and one MULHU.
        return 229_823 * 64 * 2

    multiply = kind == "mul"
    # Use the same halt convention as this revision's own small test ELFs.
    gen = subprocess.check_output(
        ["git", "show", f"{revision}:crates/magnetar/src/zkvm/prover/testkit.rs"],
        cwd=ROOT, text=True,
    )
    halt = next(line for line in gen.splitlines() if "pub const HALT: u32 =" in line)
    # Reserve space for setup and exit. Fill the last partial loop with ADDI.
    target = (1 << log) - 8
    iterations = (target - 20) // 64
    a = rv.Asm(rv.RAM)
    a.li("t0", iterations)
    a.li("t1", 3)
    a.li("t2", 5)
    setup = a.size() // 4
    a.label("loop")
    # One MUL or ADD in the same slot. Both produce live operands for the next iteration.
    a.r(int(multiply), rv.R["t2"], rv.R["t1"], 0, rv.R["t1"], 0x33)
    for _ in range(61):
        a.addi("t1", "t1", 1)
    a.addi("t0", "t0", -1)
    a.b_label(1, "t0", "zero", "loop")

    end = rv.Asm(rv.RAM)
    if "JOLT_SUCCESS_WORD" in halt:
        end.w(0x305B)
    elif "0x0000_006f" in halt:
        rv.finish(end, rv.layout(rv.MC, 0))
    else:
        raise ValueError(f"unsupported halt instruction: {halt}")
    for _ in range(target - setup - 64 * iterations - end.size() // 4):
        a.addi("t1", "t1", 1)
    code = a.bytes() + end.bytes()
    (directory / "program.elf").write_bytes(rv.elf([(".text", "progbits", rv.RAM, code, 6)], rv.RAM))
    return iterations if multiply else 0


def run(binary, directory, backend, log, kind, expected_m, expected_n):
    report = directory / "report.jsonl"
    report.unlink(missing_ok=True)
    env = dict(os.environ, MAGNETAR_PCS=backend, CORPUS_BENCH_RSS="1", CORPUS_MANIFEST=str(directory / "manifest"),
               CORPUS_SCRATCH=str(directory / "scratch"), CORPUS_OUT=str(report), CORPUS_RELEASE_CPU="1")
    subprocess.run([binary, "--ignored", "--exact", "corpus", "--nocapture"], env=env, check=True)
    doc = json.loads(report.read_text())
    proof = doc["i1"]
    if proof["verdict"] != "proved":
        raise RuntimeError(proof)
    if not (proof["outputs_match_tracer"] and proof["steps_match_tracer"] and doc["tracer"]["halted"]
            and not doc["tracer"]["panic"] and proof["steps"] == (1 << log) - 8
            and doc["backend"] == {"whir": "BinaryWhir", "flock": "Ligerito"}[backend]):
        raise ValueError(f"unexpected benchmark shape: {doc}")
    if kind == "mul-chain":
        # Paired MUL/MULHU cycles do not appear in the single M table. Their 29.4M M cycles need a table of 2^25 rows:
        # n = 25 where ℓ = n is admitted, 26 before.
        if doc["elf_sha256"] != MUL_CHAIN_SHA256 or proof["n"] != expected_n:
            raise ValueError(f"unexpected mul-chain shape: {doc}")
    elif proof["n"] != log or proof["m_rows"] - proof["m_padding_rows"] != expected_m:
        raise ValueError(f"unexpected benchmark shape: {doc}")
    return {key: proof[key] for key in ("n", "steps", "prove_ms", "verify_ms", "proof_bytes", "prove_peak_bytes", "verify_peak_bytes", "narg_sha256")}


def compare(args, work):
    results = {}
    for label, revision in (("base", args.base), ("head", args.head)):
        directory = work / label
        expected_m = guest(directory, revision, args.log, args.kind)
        (directory / "manifest").write_text(f"bench\t{directory}\n")
        expected_n = args.log + (args.kind == "mul-chain" and not admits_l_eq_n(revision))
        results[label] = dict(sha=revision, samples=[], mul_cycles=expected_m, expected_n=expected_n)
    for i in range(args.repeats):
        for label in (("base", "head") if i % 2 == 0 else ("head", "base")):
            item = results[label]
            binary = args.base_bin if label == "base" else args.head_bin
            sample = run(binary, work / label, args.backend, args.log, args.kind, item["mul_cycles"], item["expected_n"])
            if item["samples"] and sample["narg_sha256"] != item["samples"][0]["narg_sha256"]:
                raise ValueError(f"{label}: proof bytes changed between repetitions")
            item["samples"].append(sample)
    return dict(backend=args.backend, log=args.log, guest=args.kind, **results)


# TEMPORARY DIAGNOSTIC (PR #80, remove before merge): why the PR's verify is slower on CI only. Runs at 2^17: the two
# binaries alternate under switches both revisions read, with the child's rusage per run; then Callgrind's instruction
# count inside verification (corpus::verify_without_witness) for each binary.
def diag(args, work):
    import resource
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"({e})"
    print("DIAG env:", sh("lscpu | grep -E '^Model name'"), "|", sh("uname -r"), "|",
          sh("cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag | tr '\\n' ' '"),
          "|", sh("ldd --version | head -1"), flush=True)
    variants = [("ci", {}, None), ("release-off", {"CORPUS_RELEASE_CPU": "0"}, None),
                ("hugepages-off", {"MAGNETAR_HUGEPAGES": "0"}, None),
                ("mmap-fixed", {"GLIBC_TUNABLES": "glibc.malloc.mmap_threshold=131072"}, None),
                ("1-thread", {"RAYON_NUM_THREADS": "1"}, None), ("prefault-off", {"MAGNETAR_PREFAULT": "0"}, None),
                ("no-bench-rss", {}, "CORPUS_BENCH_RSS")]
    for name, extra, drop in variants:
        rows = {"base": [], "head": []}
        for i in range(5):
            for label in (("base", "head") if i % 2 == 0 else ("head", "base")):
                d = work / label
                report = d / "report.jsonl"
                report.unlink(missing_ok=True)
                env = dict(os.environ, MAGNETAR_PCS=args.backend, CORPUS_BENCH_RSS="1", CORPUS_MANIFEST=str(d / "manifest"),
                           CORPUS_SCRATCH=str(d / "scratch"), CORPUS_OUT=str(report), CORPUS_RELEASE_CPU="1")
                env.update(extra)
                if drop:
                    env.pop(drop, None)
                r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
                subprocess.run([args.base_bin if label == "base" else args.head_bin, "--ignored", "--exact", "corpus"],
                               env=env, check=True, capture_output=True)
                r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                i1 = json.loads(report.read_text())["i1"]
                rows[label].append((i1["verify_ms"], i1["prove_ms"], r1.ru_minflt - r0.ru_minflt, r1.ru_nvcsw - r0.ru_nvcsw,
                                    r1.ru_nivcsw - r0.ru_nivcsw, round((r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), 3)))
        for label in ("base", "head"):
            v = rows[label]
            med = lambda k: statistics.median(x[k] for x in v)
            print(f"DIAG {name:13s} {label}: verify med {med(0)} all {[x[0] for x in v]} | prove med {med(1)} | "
                  f"minflt med {med(2)} | vcsw med {med(3)} | ivcsw med {med(4)} | cpu_s med {med(5)}", flush=True)
    if args.backend != "flock":
        return
    import shutil
    print("DIAG callgrind install:", sh("sudo apt-get update -qq >/dev/null 2>&1; sudo apt-get install -y -qq valgrind >/dev/null 2>&1; valgrind --version"), flush=True)
    for label in ("base", "head") if shutil.which("valgrind") else ():
        d = work / label
        report = d / "report.jsonl"
        report.unlink(missing_ok=True)
        env = dict(os.environ, MAGNETAR_PCS=args.backend, CORPUS_BENCH_RSS="1", CORPUS_MANIFEST=str(d / "manifest"),
                   CORPUS_SCRATCH=str(d / "scratch"), CORPUS_OUT=str(report), CORPUS_RELEASE_CPU="1")
        out = work / f"cg-{label}.out"
        # Every thread's instructions between verification's entry and exit (zeroed at entry, dumped at exit).
        r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}",
                            "--zero-before=*verify_without_witness*", "--dump-after=*verify_without_witness*",
                            args.base_bin if label == "base" else args.head_bin, "--ignored", "--exact", "corpus"],
                           env=env, capture_output=True, text=True)
        parts = sorted(str(f) for f in work.glob(f"cg-{label}.out*"))
        summ = sh(f"grep -H -E '^(summary|totals):' {' '.join(parts)}")
        dump = next((f for f in parts if f.endswith(".1")), out)
        top = sh(f"callgrind_annotate --inclusive=no {dump} 2>/dev/null | sed -n '/Ir/,$p' | head -30")
        print(f"DIAG callgrind {label}: exit {r.returncode} {summ}\n{top}\n{r.stderr[-300:] if r.returncode else ''}", flush=True)


def summary(result):
    lines = [f"### {result['backend']} · {result['guest']} · 2^{result['log']}",
             "", f"{result['head']['samples'][0]['steps']:,} guest steps, "
             f"{result['head']['mul_cycles']:,} multiplications. Median of "
             f"{len(result['head']['samples'])} verified proofs per revision.", "",
             "| Metric | Target | PR | Change |", "|---|---:|---:|---:|"]
    for key, name in (("prove_ms", "Prove (ms)"), ("verify_ms", "Verify (ms)"), ("proof_bytes", "Proof (bytes)"),
                      ("prove_peak_bytes", "Prover peak RSS (bytes)"), ("verify_peak_bytes", "Verifier peak RSS (bytes)")):
        base, head = (statistics.median(s[key] for s in result[v]["samples"]) for v in ("base", "head"))
        lines.append(f"| {name} | {base:,} | {head:,} | {(head / base - 1) * 100:+.1f}% |")
    if result["guest"] == "mul-chain":
        base_n, head_n = (result[side]["samples"][0]["n"] for side in ("base", "head"))
        lines.extend(("", f"Padded proof rows were 2^{base_n} on the target and 2^{head_n} on the PR."))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "head", "base-bin", "head-bin"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--log", type=int, choices=(17, 20, 25), required=True)
    parser.add_argument("--backend", choices=("whir", "flock"), required=True)
    parser.add_argument("--kind", choices=("mul", "add", "mul-chain"), required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 10), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = compare(args, Path(tmp).resolve())
        if args.log == 17 and args.kind == "add":
            diag(args, Path(tmp).resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(summary(result))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary(result))
