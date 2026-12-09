"""Run the same near-full guest on the target and PR corpus binaries."""
import argparse
import hashlib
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
from gen_mul_chain import MUL_INSTRUCTIONS
from gen_keccak_shout import generate as generate_keccak


MUL_CHAIN_SHA256 = "70a508f83199235a8895e34403b8be36f8bd8fb1d4bfdaa4ec953a0f689686bb"


def guest(directory, revision, log, kind):
    directory.mkdir()
    (directory / "program.json").write_text(json.dumps({"mem_conf": rv.MC}))
    if kind == "mul-chain":
        if log != 23:
            raise ValueError("the mul-chain ELF runs 2^23 - 8 instructions")
        shutil.copyfile(ROOT / "tests/fixtures/benchmarks/mul-chain.elf", directory / "program.elf")
        return MUL_INSTRUCTIONS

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


def run(binary, directory, backend, log, kind, expected_m):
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
        # Paired MUL/MULHU cycles do not appear in the single M table.
        if (doc["elf_sha256"] != MUL_CHAIN_SHA256 or proof["n"] != log
                or proof["lp"] != 1 + (expected_m // 2 - 1).bit_length()
                or proof["m_rows"] != proof["m_padding_rows"]):
            raise ValueError("unexpected mul-chain ELF")
    elif proof["n"] != log or proof["m_rows"] - proof["m_padding_rows"] != expected_m:
        raise ValueError(f"unexpected benchmark shape: {doc}")
    return {key: proof[key] for key in ("n", "steps", "prove_ms", "verify_ms", "proof_bytes", "prove_peak_bytes", "verify_peak_bytes", "narg_sha256")}


KECCAK_CALLS = 100_000
KECCAK_DIGEST = "46eb3eaf0729c331ff0f28c840b0a50afcbeef62c74f998f81f52d7d5fcede2d"
KECCAK_INPUTS = "ff8b13c999d388432bcf4da51becdfc3a723b8fb662d97db43f052cc7466607d"


def run_keccak(binary, directory):
    proof = directory / "keccak.proof"
    env = dict(os.environ, MAGNETAR_BENCH_PROOF_OUT=str(proof))
    output = subprocess.check_output(
        [binary, directory, str(KECCAK_CALLS), "--checked-stores"], env=env, text=True)
    fields = dict(item.split("=", 1) for item in output.strip().splitlines()[-1].split())
    if (int(fields["calls"]) != KECCAK_CALLS or fields["digest"] != KECCAK_DIGEST
            or fields["inputs_sha3_256"] != KECCAK_INPUTS):
        raise ValueError(f"unexpected Keccak chain: {fields}")
    rows = int(fields["active_rows"])
    padded = int(fields["padded_rows"])
    if rows <= 0 or padded != 1 << (rows - 1).bit_length() or proof.stat().st_size != int(fields["proof_bytes"]):
        raise ValueError(f"unexpected Keccak proof geometry or length: {fields}")
    return dict(calls=KECCAK_CALLS, steps=rows, n=padded.bit_length()-1,
                prove_ms=1000 * float(fields["prove_s"]), verify_ms=1000 * float(fields["verify_s"]),
                end_to_end_ms=1000 * float(fields["end_to_end_s"]), proof_bytes=proof.stat().st_size,
                narg_sha256=hashlib.sha256(proof.read_bytes()).hexdigest())


def compare(args, work):
    results = {}
    keccak = args.kind == "keccak"
    for label, revision in (("base", args.base), ("head", args.head)):
        directory = work / label
        item = dict(sha=revision, samples=[])
        results[label] = item
        if keccak:
            if label == "base" and subprocess.run(
                    ["git", "cat-file", "-e", revision + ":crates/magnetar/src/bin/module_bench.rs"],
                    cwd=ROOT, stderr=subprocess.DEVNULL).returncode:
                continue
            generate_keccak(directory, KECCAK_CALLS)
        else:
            item["mul_cycles"] = guest(directory, revision, args.log, args.kind)
            (directory / "manifest").write_text(f"bench\t{directory}\n")
    for i in range(args.repeats):
        for label in (("base", "head") if i % 2 == 0 else ("head", "base")):
            directory = work / label
            if not directory.exists():
                continue
            item = results[label]
            binary = args.base_bin if label == "base" else args.head_bin
            if keccak:
                sample = run_keccak(binary, directory)
            else:
                sample = run(binary, directory, args.backend, args.log, args.kind, item["mul_cycles"])
            if item["samples"] and sample["narg_sha256"] != item["samples"][0]["narg_sha256"]:
                raise ValueError(f"{label}: proof bytes changed between repetitions")
            item["samples"].append(sample)
    return dict(backend=args.backend, log=args.log, guest=args.kind, **results)


def summary(result):
    if result["guest"] == "keccak":
        lines = ["### Keccak-256 · 100,000 dependent calls", "",
                 "| Revision | Active CPU rows | Padded CPU rows | Prove (ms) | Verify (ms) | End to end (ms) | Proof bytes |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for side in ("base", "head"):
            samples = result[side]["samples"]
            if samples:
                med = lambda k: statistics.median(x[k] for x in samples)
                lines.append(f"| {side} | {med('steps'):,} | {2**int(med('n')):,} | {med('prove_ms'):,.1f} | "
                             f"{med('verify_ms'):,.1f} | {med('end_to_end_ms'):,.1f} | {med('proof_bytes'):,} |")
            else:
                lines.append(f"| {side} (guest unavailable) | — | — | — | — | — | — |")
        return "\n".join(lines) + "\n"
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
    parser.add_argument("--log", type=int, choices=(17, 20, 23, 25), required=True)
    parser.add_argument("--backend", choices=("whir", "flock"), required=True)
    parser.add_argument("--kind", choices=("mul", "add", "mul-chain", "keccak"), required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 10), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = compare(args, Path(tmp).resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(summary(result))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary(result))
