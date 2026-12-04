"""Run the same near-full guest on the target and PR corpus binaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/fixture-guests/asm"))
import gen_review_elfs as rv


def guest(directory, revision, log, multiply):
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
    directory.mkdir()
    (directory / "program.elf").write_bytes(rv.elf([(".text", "progbits", rv.RAM, code, 6)], rv.RAM))
    (directory / "program.json").write_text(json.dumps({"mem_conf": rv.MC}))
    return iterations if multiply else 0


RETH_FIXTURE = ROOT / "tests/fixtures/reth-mainnet-26439257"


def reth_block():
    block = json.loads((RETH_FIXTURE / "block.json").read_text())
    for filename, field in (("program.elf", "elf_sha256"), ("fixture/input.bin", "input_sha256")):
        if hashlib.sha256((RETH_FIXTURE / filename).read_bytes()).hexdigest() != block[field]:
            raise ValueError(f"Reth benchmark fixture changed: {filename}")
    return block


def run(binary, directory, backend, log, expected_m, block, label):
    report = directory / "report.jsonl"
    report.unlink(missing_ok=True)
    env = dict(os.environ, MAGNETAR_PCS=backend, CORPUS_BENCH_RSS="1", CORPUS_MANIFEST=str(directory / "manifest"),
               CORPUS_SCRATCH=str(directory / "scratch"), CORPUS_OUT=str(report), CORPUS_RELEASE_CPU="1")
    if block:
        # Keep the per-phase diagnostics in the job log. Full measurement scopes
        # change RSS accounting, so the timed comparison uses the independent spans.
        env["MAGNETAR_TIMING"] = "1"
        print(f"Reth {backend} proof for {label}", flush=True)
    subprocess.run([binary, "--ignored", "--exact", "corpus", "--nocapture"], env=env, check=True)
    doc = json.loads(report.read_text())
    proof = doc["i1"]
    if proof["verdict"] != "proved":
        raise RuntimeError(proof)
    if not (proof["outputs_match_tracer"] and proof["steps_match_tracer"] and doc["tracer"]["halted"]
            and not doc["tracer"]["panic"] and not proof["p"] and proof["n"] == log
            and doc["backend"] == {"whir": "BinaryWhir", "flock": "Ligerito"}[backend]):
        raise ValueError(f"unexpected benchmark shape: {doc}")
    if block is None:
        if proof["steps"] != (1 << log) - 8 or proof["m_rows"] - proof["m_padding_rows"] != expected_m:
            raise ValueError(f"unexpected synthetic workload: {proof}")
    else:
        output = b"".join(bytes.fromhex(block[k][2:]) for k in ("block_hash", "state_root", "receipts_root"))
        if (doc["elf_sha256"] != block["elf_sha256"] or proof["steps"] != block["guest_steps"]
                or doc["tracer"]["outputs_sha256"] != hashlib.sha256(output).hexdigest()):
            raise ValueError("Reth guest did not reproduce the pinned Ethereum block and roots")
        # Archived target binaries that predate this workload do not export the halt cycle.
        if label == "head" or "cycles_to_halt" in proof:
            if proof.get("cycles_to_halt") != block["cycles_to_halt"]:
                raise ValueError(f"unexpected Reth CPU cycle count: {proof.get('cycles_to_halt')}")
    sample = {key: proof[key] for key in ("steps", "prove_ms", "verify_ms", "proof_bytes", "prove_peak_bytes", "verify_peak_bytes", "narg_sha256")}
    if "cycles_to_halt" in proof:
        sample["cycles_to_halt"] = proof["cycles_to_halt"]
    return sample


def compare(args, work):
    results = {}
    block = reth_block() if args.kind == "reth" else None
    if block and args.log != 25:
        raise ValueError("the Reth benchmark requires log 25")
    for label, revision in (("base", args.base), ("head", args.head)):
        directory = work / label
        results[label] = dict(sha=revision, samples=[])
        if block:
            directory.mkdir()
            manifest = f"reth-{block['block_number']}\t{RETH_FIXTURE}\t{RETH_FIXTURE / 'fixture'}\n"
        else:
            results[label]["mul_cycles"] = guest(directory, revision, args.log, args.kind == "mul")
            manifest = f"bench\t{directory}\n"
        (directory / "manifest").write_text(manifest)
    for i in range(args.repeats):
        for label in (("base", "head") if i % 2 == 0 else ("head", "base")):
            item = results[label]
            binary = args.base_bin if label == "base" else args.head_bin
            sample = run(binary, work / label, args.backend, args.log, item.get("mul_cycles"), block, label)
            if item["samples"] and sample["narg_sha256"] != item["samples"][0]["narg_sha256"]:
                raise ValueError(f"{label}: proof bytes changed between repetitions")
            item["samples"].append(sample)
    return dict(backend=args.backend, log=args.log, guest=args.kind, **results)


def summary(result):
    if result["guest"] == "reth":
        cycles = result["head"]["samples"][0]["cycles_to_halt"]
        padding = (1 << result["log"]) - cycles
        workload = f"Ethereum block 26,439,257, {cycles:,} CPU cycles and {padding:,} padding rows"
    else:
        workload = f"{result['head']['mul_cycles']:,} multiplications"
    lines = [f"### {result['backend']} · {result['guest']} · 2^{result['log']}",
             "", f"{result['head']['samples'][0]['steps']:,} guest steps, "
             f"{workload}. Median of "
             f"{len(result['head']['samples'])} verified proofs per revision.", "",
             "| Metric | Target | PR | Change |", "|---|---:|---:|---:|"]
    for key, name in (("prove_ms", "Prove (ms)"), ("verify_ms", "Verify (ms)"), ("proof_bytes", "Proof (bytes)"),
                      ("prove_peak_bytes", "Prover peak RSS (bytes)"), ("verify_peak_bytes", "Verifier peak RSS (bytes)")):
        base, head = (statistics.median(s[key] for s in result[v]["samples"]) for v in ("base", "head"))
        lines.append(f"| {name} | {base:,} | {head:,} | {(head / base - 1) * 100:+.1f}% |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "head", "base-bin", "head-bin"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--log", type=int, choices=(17, 20, 25), required=True)
    parser.add_argument("--backend", choices=("whir", "flock"), required=True)
    parser.add_argument("--kind", choices=("mul", "add", "reth"), required=True)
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
