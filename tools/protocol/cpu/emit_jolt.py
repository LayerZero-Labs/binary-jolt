"""Emit kind-1 CPU circuit instances (J4.1 item 6, J4.4) and the committed grid of their digests.

Kind-1 circuits are instantiated from one parametric description, this generator (`datapath_jolt.py`,
`layout_jolt.py`, `emit_jolt.py` and the RV64IMAC modules they import), for each admitted (L, w_pc): 16 x 22 = 352
instances. No instance is committed. What is committed is `artifacts/protocol/cpu-jolt/grid.json`:
- the parametric description's identity: VERSION, the SHA-256 of every source file in PARAMETRIC_SOURCES order, and
  its digest PD = digest_framed("magnetar/jolt/cpu-parametric-description", [VERSION, path_1, bytes_1, ...]) with
  `statement.rs`'s framing (each part a u64 LE length and its bytes) and SHA3-256 (the jolt-transcript digest hash);
- for every instance, the SHA-256 of each emitted artifact and the instance manifest's digest
  IM = SHA3-256(manifest.json bytes), which the Rust instantiation (`Circuit::jolt`) must reproduce byte for byte.

The kind-1 circuit manifest of the parameter set (J4.1 item 6) is then
digest_framed("magnetar/jolt/circuit-manifest", [kind (1 byte), L (u64 LE), w_pc (u64 LE), A mode (1 byte), PD, IM,
the M circuit's manifest digest for the operation set P]); `circuit_manifest_digest` below computes it.

Usage: python3 emit_jolt.py grid             # rewrite grid.json (every admitted pair)
       python3 emit_jolt.py check            # recompute and compare with the committed grid.json
       python3 emit_jolt.py instance L w_pc DIR   # write one instance's artifacts to DIR (inspection only)
"""
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import datapath_jolt as d  # noqa: E402
import layout_jolt  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GRID = os.path.join(ROOT, "artifacts", "protocol", "cpu-jolt", "grid.json")
PD_TAG = b"magnetar/jolt/cpu-parametric-description"
MANIFEST_TAG = b"magnetar/jolt/circuit-manifest"
M_CIRCUIT_TAG = b"magnetar/rv64m/m-circuit"
# The parametric description: every source file whose bytes can change an instance, in this order (repo paths).
PARAMETRIC_SOURCES = (
    "tools/protocol/cpu/datapath_jolt.py",
    "tools/protocol/cpu/layout_jolt.py",
    "tools/protocol/cpu/emit_jolt.py",
    "tools/protocol/cpu/datapath_rv64imac.py",
    "tools/protocol/base/circuit.py",
    "tools/protocol/base/datapath.py",
    "tools/protocol/base/microcode.py",
    "tools/protocol/base/onecycle_datapath.py",
    "tools/protocol/base/onecycle_microcode.py",
    "tools/protocol/base/onecycle_router.py",
)
ARTIFACTS = ("matrices.json", "dag.json", "layout.json", "rom-schema.json", "block-manifest.json", "counts.json")


def dumps(value):
    """The artifact encoding (the RV64IMAC protocol's `emit_rv64imac.dump`): sorted keys, indent 1, ASCII, trailing newline."""
    data = (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()
    if not data.isascii():
        raise AssertionError("artifacts are ASCII")
    return data


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sha3(data):
    return hashlib.sha3_256(data).digest()


def digest_framed(tag, parts):
    """`statement.rs` digest_framed: SHA3-256 over (u64 LE length, bytes) of the tag, then of each part."""
    h = hashlib.sha3_256()
    for part in (tag,) + tuple(parts):
        h.update(struct.pack("<Q", len(part)))
        h.update(part)
    return h.digest()


def source_bytes(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return f.read()


def parametric_description():
    files = [(p, source_bytes(p)) for p in PARAMETRIC_SOURCES]
    parts = [d.VERSION.encode()]
    for p, data in files:
        parts += [p.encode(), data]
    return dict(version=d.VERSION, sources=[[p, sha256(data)] for p, data in files],
                digest=digest_framed(PD_TAG, parts).hex())


def instance(L, w_pc, pd=None):
    """Every artifact of the instance (L, w_pc), as bytes, and its manifest."""
    built = d.build_candidate(L, w_pc)
    c, em = built["circuit"], built["emitted"]
    defs = []
    for column, a, b, offset in c.defs:
        if column in c.selector_defs:
            defs.append(dict(column=column, select=[dict(guard=sorted(g), source=sorted(s))
                                                    for g, s in c.selector_defs[column]]))
        else:
            defs.append(dict(column=column, A=sorted(a), B=sorted(b), offset=sorted(offset)))
        if column in c.vdefs:
            defs[-1]["virtual"] = True
            defs[-1]["owner"] = c.wires[column]["owner"]
    lay = layout_jolt.segments(L, w_pc, built)
    lay_out = dict(lay, column_to_z={str(k): v for k, v in sorted(lay["column_to_z"].items())})
    summary = d.summary(L, w_pc, built)
    summary["liveness"] = {k: (v if isinstance(v, int) else len(v)) for k, v in summary["liveness"].items()}
    data = {
        "matrices.json": dumps(em),
        "dag.json": dumps(dict(version=d.VERSION, semantics="z[column] = (XOR_A z)(XOR_B z) XOR (XOR_offset z); select: XOR_k (XOR_guard z)(XOR_source z); evaluate in list order",
                               definitions=defs)),
        "layout.json": dumps(lay_out),
        "rom-schema.json": dumps(d.rom_schema(w_pc)),
        "block-manifest.json": dumps(layout_jolt.block_manifest(L, w_pc, built, lay)),
        "counts.json": dumps(summary),
    }
    pd = pd or parametric_description()
    manifest = dict(version=d.VERSION, kind=d.KIND, L=L, w_pc=w_pc, w_hi=d.w_hi(w_pc), a_mode=d.A_MODE,
                    artifacts={name: sha256(data[name]) for name in ARTIFACTS},
                    parametric_description=pd["digest"], admitted=False)
    data["manifest.json"] = dumps(manifest)
    return data


def instance_record(L, w_pc, pd=None):
    data = instance(L, w_pc, pd)
    return dict(L=L, w_pc=w_pc, artifacts={name: sha256(data[name]) for name in ARTIFACTS},
                manifest_sha256=sha256(data["manifest.json"]), manifest_digest=sha3(data["manifest.json"]).hex())


def m_circuit_digest(ops):
    """`Circuit::m_table_for`'s digest: digest_framed(M_CIRCUIT_TAG, [SHA3-256(M manifest), ops as u16 LE])."""
    manifest = source_bytes("artifacts/protocol/m/manifest.json")
    return digest_framed(M_CIRCUIT_TAG, [sha3(manifest), struct.pack("<H", ops)])


def circuit_manifest_digest(L, w_pc, m_digest, pd_digest, instance_digest):
    """J4.1 item 6, kind 1."""
    return digest_framed(MANIFEST_TAG, [bytes([d.KIND]), struct.pack("<Q", L), struct.pack("<Q", w_pc),
                                        bytes([d.A_MODE]), pd_digest, instance_digest, m_digest])


def grid():
    pd = parametric_description()
    rows = [instance_record(L, w_pc, pd) for L in d.L_RANGE for w_pc in d.W_PC_RANGE]
    return dict(version=d.VERSION, kind=d.KIND, a_mode=d.A_MODE, L=[d.L_RANGE[0], d.L_RANGE[-1]],
                w_pc=[d.W_PC_RANGE[0], d.W_PC_RANGE[-1]], parametric_description=pd,
                artifacts=list(ARTIFACTS), instances=rows, admitted=False)


def main(argv):
    cmd = argv[0] if argv else "grid"
    if cmd == "grid":
        os.makedirs(os.path.dirname(GRID), exist_ok=True)
        data = dumps(grid())
        with open(GRID, "wb") as f:
            f.write(data)
        print(GRID, sha256(data))
    elif cmd == "check":
        with open(GRID, "rb") as f:
            committed = f.read()
        fresh = dumps(grid())
        if fresh != committed:
            print("grid.json differs from the generator")
            return 1
        print("grid.json matches the generator", sha256(fresh))
    elif cmd == "instance":
        L, w_pc, out = int(argv[1]), int(argv[2]), argv[3]
        os.makedirs(out, exist_ok=True)
        for name, data in instance(L, w_pc).items():
            with open(os.path.join(out, name), "wb") as f:
                f.write(data)
        print(out)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
