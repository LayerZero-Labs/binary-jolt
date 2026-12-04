"""Aligned z layout of the kind-1 CPU circuit (J9.1 "Witness layout (z)"), and its block manifest.

The RV64IMAC protocol's rule (`layout_rv64imac.py`): every block is a power-of-two span at an aligned base inside 2^10 columns; blocks are
placed by size descending, ties in the RV64IMAC protocol's fixed order, then rom3 and mcov. Kind 1 changes the block set:
- the current and shifted halt/cause blocks are public zero (J5.7); public output is bound by RAM Twist;
- the ROM columns before `mop` are rom0 (W 0..127) and rom1 (W 128 .. W - 17: the tails of pc4 and target), one
  64-column block for every w_pc (J9.1: 2 w_pc - 2 used columns, at most 58; the ledger's TABLE_GROUPS likewise pad
  rom1 to 64), so the RV64IMAC protocol's rom2 disappears;
- D.pc_hi (`direct.state.pc_hi`) and Next's `virtual.next.pc_hi`, w_hi columns each, when w_hi > 0.
Tie rule (J9.1): a new block of a size RV64IMAC already has goes after the RV64IMAC protocol's blocks of that size, state before next.
acc_ld and acc_st are not blocks (J6.3): no CPU row reads them.

The block manifest (J4.4: normative for the census's counts) is this layout plus the circuit's claim list: which
blocks Spartan's Z_b claims go to (direct blocks to Mosaic in ascending base, virtual blocks to their owners) and the
external claims on direct columns (Routers, Next and the boundary, the Twists, Shout's fetch index).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import datapath_jolt as d  # noqa: E402

Z_BITS = 10
ROM1_SIZE = 64


def _pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _split_pow2(columns):
    """the RV64IMAC protocol's split of a column list into descending power-of-two blocks with no padding."""
    out, rest = [], list(columns)
    while rest:
        size = 1 << (len(rest).bit_length() - 1)
        out.append(rest[:size])
        rest = rest[size:]
    return out


def segments(L, w_pc, built=None):
    built = built or d.build_candidate(L, w_pc)
    em = built["emitted"]
    seg, wires = em["segments"], em["wires"]
    h = d.w_hi(w_pc)

    def ids(name):
        s = seg[name]
        return list(range(s["first"], s["first"] + s["width"]))

    # The RV64IMAC protocol's blocks in the RV64IMAC protocol's fixed order (the tie order within a size).
    blocks = []
    named_direct = [("direct.state.pc", "c0.state.pc"),
                    ("direct.state.cause", "c0.state.cause"), ("direct.state.halt", "c0.state.halt")]
    used = set(ids("c0.state.pc_hi")) if h else set()
    for label, name in named_direct:
        cols = ids(name)
        assert len(cols) == _pow2(len(cols)), name
        kind, owner = ("direct", "mosaic") if name == "c0.state.pc" else ("zero", "public")
        blocks.append(dict(name=label, kind=kind, owner=owner, columns=cols))
        used.update(cols)
    rest = [w["id"] for w in wires if w["kind"] == "direct" and w["id"] not in used]
    for k, cols in enumerate(_split_pow2(rest)):
        blocks.append(dict(name=f"direct.rest{k}", kind="direct", owner="mosaic", columns=cols))
    rom = sorted(c for name in seg if name.startswith("c0.rom.") and name != "c0.rom.mop" for c in ids(name))
    if len(rom) != d.w_width(w_pc) - d.MOP_WIDTH or not 128 < len(rom) <= 128 + ROM1_SIZE:
        raise AssertionError("the ROM columns before mop are rom0 (128) and rom1 (at most 64)")
    blocks.append(dict(name="virtual.rom0", kind="virtual", owner="code_shout", columns=rom[:128]))
    blocks.append(dict(name="virtual.rom1", kind="virtual", owner="code_shout", columns=rom[128:], size=ROM1_SIZE))
    for name, owner in (("c0.rv1", "register_twist"), ("c0.rv2", "register_twist"),
                        ("c0.wv", "register_twist"), ("c0.rx", "universal_shift_router"),
                        ("c0.ly", "load_router")):
        blocks.append(dict(name=f"virtual.{name[3:]}", kind="virtual", owner=owner, columns=ids(name)))
    for name in ("c0.xa", "c0.b", "c0.and", "c0.ramaddr", "c0.ra1", "c0.ra2", "c0.wa",
                 "c0.mode_guard", "c0.static_cause"):
        blocks.append(dict(name=f"virtual.{name[3:]}", kind="virtual", owner=seg[name]["owner"],
                           columns=ids(name)))
    for part in ("pc", "cause", "halt"):
        kind, owner = ("virtual", "next") if part == "pc" else ("zero", "public")
        blocks.append(dict(name=f"virtual.next.{part}", kind=kind, owner=owner,
                           columns=ids(f"next.{part}")))
    blocks.append(dict(name="const.one", kind="const", owner="public", columns=[0]))
    # Kind 1's new blocks (J9.1 tie rule: after the RV64IMAC protocol's blocks of their size, state before next).
    new = []
    if h:
        new = [dict(name="direct.state.pc_hi", kind="direct", owner="mosaic", columns=ids("c0.state.pc_hi")),
               dict(name="virtual.next.pc_hi", kind="virtual", owner="next", columns=ids("next.pc_hi"))]
    appended = [dict(name="virtual.rom3", kind="virtual", owner="code_shout", columns=ids("c0.rom.mop")),
                dict(name="virtual.mcov", kind="virtual", owner="m_coverage", columns=ids("c0.mcov"))]
    every = blocks + new + appended
    covered = sorted(c for b in every for c in b["columns"])
    if covered != list(range(len(wires))):
        raise AssertionError("layout must cover every circuit column exactly once")
    for b in every:
        b.setdefault("size", _pow2(len(b["columns"])))
        if b["size"] != _pow2(b["size"]) or b["size"] < len(b["columns"]):
            raise AssertionError(b["name"])
    order = sorted(range(len(blocks) + len(new)),
                   key=lambda i: (-(blocks + new)[i]["size"], i >= len(blocks), i))
    order += list(range(len(blocks) + len(new), len(every)))
    base = 0
    for i in order:
        size = every[i]["size"]
        base = (base + size - 1) // size * size
        every[i]["base"] = base
        base += size
    if base > 1 << Z_BITS:
        raise AssertionError("layout exceeds the column space")
    zindex = {}
    for b in every:
        for k, col in enumerate(b["columns"]):
            zindex[col] = b["base"] + k
    blocks = [every[i] for i in order]
    # J9.6: the generator asserts z_bits == 10 and J9.1's bases.
    if Z_BITS != 10 or {b["name"]: b["base"] for b in blocks} != spec_bases(h):
        raise AssertionError("the kind-1 layout differs from J9.1's bases")
    committed = [dict(name=b["name"], width=b["size"], used=len(b["columns"])) for b in blocks
                 if b["kind"] == "direct"]
    committed += [dict(name="increment.register", width=64, used=64),
                  dict(name="increment.ram", width=64, used=64)]
    return dict(version=d.VERSION, kind=d.KIND, L=L, w_pc=w_pc, w_hi=h, z_bits=Z_BITS, blocks=blocks,
                column_to_z=zindex, committed_components=committed,
                committed_bits_per_cycle=sum(c["width"] for c in committed))


def spec_bases(h):
    """J9.1's bases as the spec states them (for w_hi = h), which `segments` asserts: rom0 0; the ten 64-column
    blocks 128..767; ramaddr 768; then the 16-, 8-, 4-, 2- and 1-column blocks in the RV64IMAC protocol's order, the PC pair after
    the RV64IMAC protocol's blocks of its size; then rom3 and mcov."""
    e = {"virtual.rom0": 0}
    for k, name in enumerate(("direct.rest0", "virtual.rom1", "virtual.rv1", "virtual.rv2", "virtual.wv",
                              "virtual.rx", "virtual.ly", "virtual.xa", "virtual.b", "virtual.and")):
        e[name] = 128 + 64 * k
    e["virtual.ramaddr"] = 768
    base = 800

    def put(names, size):
        nonlocal base
        base = -(-base // size) * size
        for name in names:
            e[name] = base
            base += size
    pair = ["direct.state.pc_hi", "virtual.next.pc_hi"]
    put(["direct.state.pc", "direct.rest1", "virtual.mode_guard", "virtual.next.pc"] + (pair if h == 16 else []), 16)
    put(["virtual.ra1", "virtual.ra2", "virtual.wa"] + (pair if h == 8 else []), 8)
    put(["direct.state.cause", "virtual.static_cause", "virtual.next.cause"] + (pair if h == 4 else []), 4)
    put(["direct.rest2"] + (pair if h == 2 else []), 2)
    put(["direct.state.halt", "direct.rest3", "virtual.next.halt", "const.one"] + (pair if h == 1 else []), 1)
    put(["virtual.rom3"], 16)
    put(["virtual.mcov"], 1)
    return e


def bases(lay):
    return {b["name"]: b["base"] for b in lay["blocks"]}


def last_used_column(lay):
    return max(b["base"] + len(b["columns"]) - 1 for b in lay["blocks"])


# J13.3's claim lists (J4.4: normative data with ledger-jolt.json "claim_lists"), in production order. Each entry is
# [identifier, producer]: the identifier is the ledger's (`ledger_jolt.claim_lists`), the producer the kind-1 stage
# whose pool tag pushes the claim (J4 plan §2.15 item 16, `jolt_mode::types::tag`, in production order: spartan, next (Next
# and the boundary), routers (shift and load), mblock, store, ram, trees_a, dl_a, dl_b (with the M Router and Trees M
# inside DL-B), register, dl_c, shout).
def _zb_order(h):
    z = ["D.rest0", "D.pc", "D.rest1", "D.rest2", "D.rest3"]
    if h:
        after = {16: "D.rest1", 8: "D.rest1", 4: "D.rest1", 2: "D.rest2"}.get(h, "D.rest3")
        z.insert(z.index(after) + 1, "D.pc_hi")
    return z


def mosaic_cpu_list(L, w_pc, u_present):
    """Mosaic's CPU part without M operations (with M operations the RV64IMAC protocol's M and design C claims join at their places)."""
    w_f, h = w_pc - 1, d.w_hi(w_pc)
    hi = ["D.pc_hi"] if h else []
    out = [[f"Spartan Z_b {b} (stage 3)", "spartan"] for b in _zb_order(h)]
    out += [[f"Next {b}(r')", "next"] for b in ["D.pc"] + hi]
    out += [[f"boundary {b}(0)", "next"] for b in ["D.pc"] + hi]
    out += [["store Inc_ram(nu_o || nu_t)", "store"], ["store memory_access(r'_t)", "store"]]
    if u_present:
        out += [["RAM Twist U(rho1_o || r_k[0..d_U-3))", "ram"], ["RAM Twist U(rho2_o || r_k[0..d_U-3))", "ram"]]
    out += [[f"RAM Twist Inc_ram({q} || r')", "ram"] for q in ("rho1_o", "rho2_o")]
    out += [["RAM Twist Inc_ram(r_o || r_t)", "ram"]]
    out += [[f"Trees A shared offset bit {i}", "trees_a"] for i in range(3)]
    out += [[f"DL-A carry[{i}]", "dl_a"] for i in range(3, 3 + L)] + [["DL-A memory_access", "dl_a"]]
    out += [["register Twist Inc_reg(r_y[0..6) || r_t)", "register"]]
    out += [[f"register Twist Inc_reg({q} || r')", "register"] for q in ("r_y[0..6)", "xi_0..5", "kappa_6")]
    out += [[f"DL-C {c}", "dl_c"] for c in ("static_trap", "mem_fault", "we")]
    out += [[f"Shout tree pc bit {i} ({'D.pc' if i < 16 else 'D.pc_hi'})", "shout"] for i in range(1, w_f + 1)]
    return out


def shout_list(p_nonzero):
    """Shout's gamma, as [identifier, producer, ROM group]."""
    out = [["Spartan rom0 (stage 3)", "spartan", "rom0"], ["Spartan rom1 (stage 3)", "spartan", "rom1"],
           ["Spartan rom3 (stage 3)", "spartan", "rom3"], ["boundary exit kind at T-1 (stage 4)", "next", "rom0"],
           ["shift Router Q_kind (stage 5)", "routers", "q_kind"], ["load Router Q_ld (stage 5)", "routers", "q_ld"],
           ["store Router Q_st (stage 9)", "store", "q_st"], ["DL-A rom0 (stage 12)", "dl_a", "rom0"],
           ["DL-B rom0 (stage 13)", "dl_b", "rom0"]]
    if p_nonzero:
        out.append(["M Router rom3 (stage 13, inside DL-B)", "dl_b", "rom3"])
    out += [["DL-C rom0 (stage 16)", "dl_c", "rom0"], ["DL-C rom3 (stage 16)", "dl_c", "rom3"]]
    return out


def claim_lists(L, w_pc):
    """Every list of J13.3 for the instance: Mosaic's CPU part with and without U, DL-A's and DL-C's gamma, Shout's
    gamma and the program slot's alpha for P = 0 and P != 0, and the trusted-advice slot's alpha."""
    dl_a = [["Spartan ramaddr Z_b (stage 3)", "spartan"]]
    dl_a += [[f"Trees A ramaddr leaf bit {i} (stage 11)", "trees_a"] for i in range(L)]
    dl_c = [[f"Spartan {b} Z_b", "spartan"] for b in ("mode_guard", "ra1", "ra2", "wa", "static_cause")]
    out = dict(mosaic_cpu_without_U=mosaic_cpu_list(L, w_pc, False), mosaic_cpu_with_U=mosaic_cpu_list(L, w_pc, True),
               dl_a=dl_a, dl_c=dl_c,
               trusted_advice_slot=[["T(rho1_o || r_k[0..alpha_T)) (stage 10)", "ram"],
                                    ["T(rho2_o || r_k[0..alpha_T)) (stage 10)", "ram"]])
    for tag, p in (("P0", False), ("Pfull", True)):
        sh = shout_list(p)
        out[f"shout_{tag}"] = [[c, by] for c, by, _ in sh]
        out[f"shout_{tag}"][-2:-2] = [[f"register Twist {port} selector at {pt}", "register"]
                                for port, pt in (("ra1", "read/write"), ("ra2", "read/write"),
                                                 ("wa", "read/write"), ("wa", "value"))]
        out[f"program_slot_{tag}"] = [["Prog.img(rho1_o || r_k[0:M]) (stage 10)", "ram"],
                                      ["Prog.img(rho2_o || r_k[0:M]) (stage 10)", "ram"]]
        # V_i numbers Shout's batch, the four register selectors included: DL-C's two claims follow them (J13.3).
        out[f"program_slot_{tag}"] += [[f"Prog.{g}(eta_{k} || r_k) = V_{k}: {c} (stage 17)", "shout"]
                                       for i, (c, _, g) in enumerate(sh) for k in [i + 1 + 4 * (i >= len(sh) - 2)]]
        out[f"program_slot_{tag}"] += [[f"Shout program {port} bit {i}", "shout"]
                                      for port in ("ra1", "ra2", "wa") for i in range(d.REG_BITS)]
    return out


def block_manifest(L, w_pc, built=None, lay=None):
    """J4.4's kind-1 block manifest of one instance: the z blocks (name, kind, owner, base, size, used) in base order,
    where Spartan's Z_b claim on each goes (J13.3: direct blocks to Mosaic in ascending base, virtual blocks to their
    owner, public zero blocks omitted), the circuit's external claims on direct columns as
    (owner, role, width), and J13.3's ordered claim lists (`claim_lists`; with ledger-jolt.json, J4.4)."""
    built = built or d.build_candidate(L, w_pc)
    lay = lay or segments(L, w_pc, built)
    em = built["emitted"]
    blocks = [dict(name=b["name"], kind=b["kind"], owner=b["owner"], base=b["base"], size=b["size"],
                   used=len(b["columns"])) for b in sorted(lay["blocks"], key=lambda b: b["base"])]
    z_b = []
    for b in blocks:
        if b["kind"] in ("const", "zero"):
            continue
        dest = "mosaic" if b["kind"] == "direct" else b["owner"]
        z_b.append(dict(block=b["name"], to=dest))
    claims = [dict(owner=c["owner"], role=c["role"], width=len(c["columns"])) for c in em["claims"]]
    return dict(version=d.VERSION, kind=d.KIND, L=L, w_pc=w_pc, w_hi=d.w_hi(w_pc), z_bits=lay["z_bits"],
                last_used_column=last_used_column(lay), public_blocks=[b["name"] for b in blocks if b["kind"] in ("public", "zero")],
                blocks=blocks, spartan_z_b=z_b,
                mosaic_direct_blocks=[b["name"] for b in blocks if b["kind"] == "direct"],
                committed_bits_per_cycle=lay["committed_bits_per_cycle"], external_claims=claims,
                claim_lists=claim_lists(L, w_pc),
                f2_rows=em["counts"]["f2_rows"], f128_rows=em["counts"]["f128_rows"])


if __name__ == "__main__":
    L, w_pc = (int(a) for a in (sys.argv[1:3] if len(sys.argv) > 2 else (24, 22)))
    lay = segments(L, w_pc)
    for b in sorted(lay["blocks"], key=lambda b: b["base"]):
        print(f'{b["base"]:5d} {b["size"]:4d} {len(b["columns"]):4d} {b["kind"]:8s} {b["owner"]:24s} {b["name"]}')
    print("committed bits/cycle", lay["committed_bits_per_cycle"], "last used column", last_used_column(lay))
