"""Emit the M-extension M-table artifacts (artifacts/protocol/m): matrices.json, dag.json,
layout.json and a manifest with SHA-256 pins. Deterministic. Proto A, not admitted."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mtable as m  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def dump(path, value):
    data = (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def emit():
    out = os.path.join(ROOT, "artifacts", "protocol", "m")
    os.makedirs(out, exist_ok=True)
    matrices, dag, layout = m.emit()
    digests = {
        "matrices.json": dump(os.path.join(out, "matrices.json"), matrices),
        "dag.json": dump(os.path.join(out, "dag.json"), dag),
        "layout.json": dump(os.path.join(out, "layout.json"), layout),
    }
    generator = {name: hashlib.sha256(open(os.path.join(HERE, name), "rb").read()).hexdigest()
                 for name in ("mtable.py", "emit_m.py")}
    dump(os.path.join(out, "manifest.json"), dict(version=m.VERSION, artifacts=digests, generator_sha256=generator,
                                                  z_bits=m.Z_BITS, committed_bits_per_row=layout["committed_bits_per_row"],
                                                  admitted=False))
    return out, matrices["counts"], layout["committed_bits_per_row"]


if __name__ == "__main__":
    print(*emit())
