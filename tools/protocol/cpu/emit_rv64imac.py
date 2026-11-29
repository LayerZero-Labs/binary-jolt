"""Emit the exact Magnetar CPU circuit artifacts consumed by the T74 runtime (RV64IMAC shape).

Writes artifacts/protocol/cpu/ram<L>/{matrices.json, dag.json, rom-schema.json, counts.json}
and a manifest with SHA-256 digests. Deterministic: the same generator source gives the same bytes.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datapath_rv64imac as d  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def dump(path, value):
    data = (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def emit(log_ram_words):
    built = d.build_candidate(log_ram_words)
    c, em = built["circuit"], built["emitted"]
    out = os.path.join(ROOT, "artifacts", "protocol", "cpu", f"ram{log_ram_words}")
    os.makedirs(out, exist_ok=True)
    defs = []
    for column, a, b, offset in c.defs:
        if column in c.selector_defs:
            defs.append(dict(column=column, select=[dict(guard=sorted(g), source=sorted(s))
                                                    for g, s in c.selector_defs[column]]))
        else:
            defs.append(dict(column=column, A=sorted(a), B=sorted(b), offset=sorted(offset)))
        if column in c.vdefs:  # the base protocol: virtual-defined (owned by a definition layer, no R1CS row)
            defs[-1]["virtual"] = True
            defs[-1]["owner"] = c.wires[column]["owner"]
    digests = {}
    digests["matrices.json"] = dump(os.path.join(out, "matrices.json"), em)
    digests["dag.json"] = dump(os.path.join(out, "dag.json"), dict(
        version=d.VERSION, semantics="z[column] = (XOR_A z)(XOR_B z) XOR (XOR_offset z); select: XOR_k (XOR_guard z)(XOR_source z); evaluate in list order",
        definitions=defs))
    digests["rom-schema.json"] = dump(os.path.join(out, "rom-schema.json"), dict(
        version=d.VERSION, rom_version=d.om.ROM_VERSION, fetch_index="pc[0:16] (the RV64IMAC protocol: one row per byte PC; row pc = 4k holding a 32-bit parcel is MicroROM.row(8*k) with tmis = 0, other rows are the Rust ROM compiler's, rv64imac.md Q4)",
        rom_w_fields=[[n, d.ROM_FIELD_WIDTH.get(n, w)] for n, w in d.ROM_W_FIELDS if n not in d.ROM_UNREAD],
        router_fields=[[n, w] for n, w in d.om.ROUTER_FIELDS], unread=list(d.ROM_UNREAD)))
    import layout_rv64imac
    lay = layout_rv64imac.segments(log_ram_words)
    lay["column_to_z"] = {str(k): v for k, v in sorted(lay["column_to_z"].items())}
    digests["layout.json"] = dump(os.path.join(out, "layout.json"), lay)
    summary = d.summary(log_ram_words)
    summary["liveness"] = {k: (v if isinstance(v, int) else len(v)) for k, v in summary["liveness"].items()}
    digests["counts.json"] = dump(os.path.join(out, "counts.json"), summary)
    generator = {name: hashlib.sha256(open(os.path.join(HERE, name), "rb").read()).hexdigest()
                 for name in ("datapath_rv64imac.py", "emit_rv64imac.py", "layout_rv64imac.py")}
    v2 = os.path.join(HERE, "..", "..", "protocol", "base")
    imported_t72 = {name: hashlib.sha256(open(os.path.join(v2, name), "rb").read()).hexdigest()
                    for name in ("circuit.py", "datapath.py", "microcode.py", "onecycle_microcode.py",
                                 "onecycle_router.py", "onecycle_datapath.py")}
    generator["imported_t72"] = imported_t72
    dump(os.path.join(out, "manifest.json"), dict(version=d.VERSION, log_ram_words=log_ram_words,
                                                  artifacts=digests, generator_sha256=generator,
                                                  admitted=False))
    return out, summary


if __name__ == "__main__":
    for log in [int(a) for a in sys.argv[1:]] or [d.DEFAULT_LOG_RAM_WORDS]:
        out, s = emit(log)
        print(out, s["committed_bits"], s["f2_rows"], s["f128_rows"])
