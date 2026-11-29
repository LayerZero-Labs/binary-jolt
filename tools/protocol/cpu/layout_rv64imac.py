"""Aligned column layout of the Magnetar SIMD witness z (the Virtual Spartan / Mosaic seam).

Every segment of z is a power-of-two block at an aligned base inside a 2^Z_BITS column space, so
Virtual Spartan's claim on z splits exactly into one claim per segment. Direct (committed) blocks
become Mosaic components; virtual blocks go to their owner argument; public/const blocks are
evaluated by the verifier. Padding columns are identically zero in every owner's definition.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datapath_rv64imac as d  # noqa: E402

Z_BITS = 10


def _pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _split_pow2(columns):
    """Split a column list into descending power-of-two blocks with no padding."""
    out, rest = [], list(columns)
    while rest:
        size = 1 << (len(rest).bit_length() - 1)
        out.append(rest[:size])
        rest = rest[size:]
    return out


def segments(log_ram_words=d.DEFAULT_LOG_RAM_WORDS):
    built = d.build_candidate(log_ram_words)
    em = built["emitted"]
    seg = em["segments"]
    wires = em["wires"]

    def ids(name):
        s = seg[name]
        return list(range(s["first"], s["first"] + s["width"]))

    blocks = []
    # Committed blocks with external word claims keep their own aligned block.
    named_direct = [("direct.state.pc", "c0.state.pc"),
                    ("direct.state.cause", "c0.state.cause"), ("direct.state.halt", "c0.state.halt")]
    used = set()
    for label, name in named_direct:
        cols = ids(name)
        assert len(cols) == _pow2(len(cols)), name
        blocks.append(dict(name=label, kind="direct", owner="mosaic", columns=cols))
        used.update(cols)
    rest = [w["id"] for w in wires if w["kind"] == "direct" and w["id"] not in used]
    for k, cols in enumerate(_split_pow2(rest)):
        blocks.append(dict(name=f"direct.rest{k}", kind="direct", owner="mosaic", columns=cols))
    # Virtual blocks grouped by owner argument (zero-padded to a power of two).
    rom = [c for name in seg if name.startswith("c0.rom.") and name != "c0.rom.mop" for c in ids(name)]
    rom.sort()
    # the base protocol: the 194 ROM columns as unpadded power-of-two blocks (128, 64, 2), one Shout claim each.
    # the RV64IMAC protocol: 196 columns (tmis unread, 6-bit ra1/ra2/wd): blocks of 128, 64 and 4.
    for k, cols in enumerate(_split_pow2(rom)):
        blocks.append(dict(name=f"virtual.rom{k}", kind="virtual", owner="code_shout", columns=cols))
    for name, owner in (("c0.rv1", "register_twist"), ("c0.rv2", "register_twist"),
                        ("c0.wv", "register_twist"), ("c0.rx", "universal_shift_router"),
                        ("c0.ly", "load_router")):
        blocks.append(dict(name=f"virtual.{name[3:]}", kind="virtual", owner=owner, columns=ids(name)))
    # the base protocol: virtual-defined words, one block each, owned by their definition layer.
    for name in ("c0.xa", "c0.b", "c0.and", "c0.ramaddr", "c0.ra1", "c0.ra2", "c0.wa",
                 "c0.mode_guard", "c0.static_cause"):
        blocks.append(dict(name=f"virtual.{name[3:]}", kind="virtual", owner=seg[name]["owner"],
                           columns=ids(name)))
    for part in ("pc", "cause", "halt"):
        blocks.append(dict(name=f"virtual.next.{part}", kind="virtual", owner="next",
                           columns=ids(f"next.{part}")))
    blocks.append(dict(name="public.output", kind="public", owner="statement", columns=ids("public.output")))
    blocks.append(dict(name="const.one", kind="const", owner="public", columns=[0]))
    # M-extension (M2, M3): rom3 (W bits 194..209, the 16 mop columns) and mcov are placed after the base
    # blocks, which keep their bases: rom3 at 976, mcov at 992.
    appended = [dict(name="virtual.rom3", kind="virtual", owner="code_shout", columns=ids("c0.rom.mop")),
                dict(name="virtual.mcov", kind="virtual", owner="m_coverage", columns=ids("c0.mcov"))]
    covered = sorted(c for b in blocks + appended for c in b["columns"])
    if covered != list(range(len(wires))):
        raise AssertionError("layout must cover every circuit column exactly once")
    # Aligned placement: descending size, then the fixed order above (deterministic); the M-extension
    # blocks follow in their listed order.
    order = sorted(range(len(blocks)), key=lambda i: (-_pow2(len(blocks[i]["columns"])), i))
    order += list(range(len(blocks), len(blocks) + len(appended)))
    blocks += appended
    base = 0
    for i in order:
        size = _pow2(len(blocks[i]["columns"]))
        base = (base + size - 1) // size * size
        blocks[i]["size"], blocks[i]["base"] = size, base
        base += size
    if base > 1 << Z_BITS:
        raise AssertionError("layout exceeds the column space")
    zindex = {}
    for b in blocks:
        for k, col in enumerate(b["columns"]):
            zindex[col] = b["base"] + k
    committed = [dict(name=b["name"], width=b["size"], used=len(b["columns"])) for b in blocks
                 if b["kind"] == "direct"]
    committed += [dict(name="increment.register", width=64, used=64),
                  dict(name="increment.ram", width=64, used=64)]
    return dict(version=d.VERSION, z_bits=Z_BITS, blocks=blocks, column_to_z=zindex,
                committed_components=committed,
                committed_bits_per_cycle=sum(c["width"] for c in committed))


if __name__ == "__main__":
    lay = segments()
    for b in sorted(lay["blocks"], key=lambda b: b["base"]):
        print(f'{b["base"]:5d} {b["size"]:4d} {len(b["columns"]):4d} {b["kind"]:8s} {b["owner"]:24s} {b["name"]}')
    print("committed bits/cycle", lay["committed_bits_per_cycle"])
