"""T72 additive one-architectural-cycle candidate: distinct public micro-ROM.

Builder module (T72). CANDIDATE ONLY; no
admission, security profile or speed claim. It imports the primary decoder
and compiler (read-only reuse for non-shift structure) and the new universal
shift module; never an independent oracle or v1.

The table keeps the primary geometry for like-for-like comparison: 64-bit
architectural PC, a separate 3-bit phase, STRIDE=8 slots per instruction and
2^17 Shout rows. EVERY live entry (all 52 operations and illegal raw words)
is a single phase-0 row with last=1, nphase=0; slots 1..7 are unused,
all-zero and forbidden (live=0).

Differences from the primary table (validated field by field):
* W fields omit ``stat`` and ``dyn``; Router fields omit ``q_amt``.
* Register shifts are ONE row reading original guest rs1/rs2 and writing rd
  once (mode SHIFT/SHIFTW by the final operation; rd=0 disables the write).
  No TEMP read or write exists anywhere in this table.
* Immediate shifts set use_imm=1, so the DIRECT B word is the decoded
  immediate whose low six bits equal SHAMT (upper SRAI function bits are
  irrelevant to the universal owner).
* q_kind selects the universal tensor kind (bits 6/7 never set).

Public API
----------
ROM_VERSION, ROM_W_FIELDS, ROM_W_WIDTH, ROUTER_FIELDS, ROUTER_WIDTH
compile_instruction(raw, pc) -> 8 rows (phase 0 live, 1..7 unused)
assert_rom_row(row)          explicit onecycle public-ROM premises
MicroROM(words)              lazily compiled 2^17-row table
opcode_coverage(pc), expansion_comparison(pc), table_schema()
"""
try:
    from . import microcode as mc
    from . import onecycle_router as orr
except ImportError:  # flat import, as the parent's tests run inside this directory
    import microcode as mc
    import onecycle_router as orr

ROM_VERSION = "T72-onecycle-public-ROM-v1"
MASK = mc.MASK
ROM_BYTES, ROM_WORDS, STRIDE, MICRO_ROWS = mc.ROM_BYTES, mc.ROM_WORDS, mc.STRIDE, mc.MICRO_ROWS
PHYS_REGS, TEMP = mc.PHYS_REGS, mc.TEMP   # physical64 shape retained; TEMP is never addressed here
GUEST_REGS = 32
OPS, MODES, TEMPLATES = mc.OPS, mc.MODES, mc.TEMPLATES
decode, micro_address = mc.decode, mc.micro_address
LOAD_KINDS, STORE_KINDS, WIDTH_BYTES = mc.LOAD_KINDS, mc.STORE_KINDS, mc.WIDTH_BYTES

REMOVED_ROM_FIELDS = ("stat", "dyn")
REMOVED_ROUTER_FIELDS = ("q_amt",)
ROM_W_FIELDS = tuple((n, w) for n, w in mc.ROM_W_FIELDS if n not in REMOVED_ROM_FIELDS)
ROM_W_WIDTH = sum(w for _, w in ROM_W_FIELDS)
ROUTER_FIELDS = tuple((n, w) for n, w in mc.ROUTER_FIELDS if n not in REMOVED_ROUTER_FIELDS)
ROUTER_WIDTH = sum(w for _, w in ROUTER_FIELDS)
_FIELD_NAMES = tuple(n for n, _ in ROM_W_FIELDS)
_ROUTER_NAMES = tuple(n for n, _ in ROUTER_FIELDS)
_FIELD_WIDTH = dict(ROM_W_FIELDS)
_ROUTER_WIDTH = dict(ROUTER_FIELDS)

# Universal kind index = position in onecycle_router.KINDS.
IMM_SHIFT = {"SLLI": 0, "SRLI": 1, "SRAI": 2, "SLLIW": 3, "SRLIW": 4, "SRAIW": 5}
REG_SHIFT = {"SLL": 0, "SRL": 1, "SRA": 2, "SLLW": 3, "SRLW": 4, "SRAW": 5}
SHIFT_OPS = tuple(IMM_SHIFT) + tuple(REG_SHIFT)
BRANCHES = ("BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU")
_IMM_OPERAND = {"JALR", "ADDI", "SLTI", "SLTIU", "XORI", "ORI", "ANDI", "ADDIW",
                *LOAD_KINDS, *STORE_KINDS, *IMM_SHIFT}
_RESULT_MODE = {"LUI": "IMM", "AUIPC": "TARGET", "JAL": "LINK", "JALR": "LINK",
                "ADD": "ADD", "SUB": "ADD", "ADDI": "ADD", "ADDW": "ADDW", "SUBW": "ADDW",
                "ADDIW": "ADDW", "SLT": "LT", "SLTI": "LT", "SLTU": "LT", "SLTIU": "LT",
                "AND": "AND", "ANDI": "AND", "OR": "OR", "ORI": "OR", "XOR": "XOR", "XORI": "XOR",
                **{op: "LOAD" for op in LOAD_KINDS},
                **{op: ("SHIFT" if k < 3 else "SHIFTW") for op, k in IMM_SHIFT.items()},
                **{op: ("SHIFT" if k < 3 else "SHIFTW") for op, k in REG_SHIFT.items()}}

# Explicit cross-module premises (checked at import, not assumed).
if set(SHIFT_OPS) != {op for op in OPS if op in IMM_SHIFT or op in REG_SHIFT} or len(SHIFT_OPS) != 12:
    raise AssertionError("twelve RV64I shift operations")
if tuple(orr.KINDS) != ("SLL64", "SRL64", "SRA64", "SLLW", "SRLW", "SRAW"):
    raise AssertionError("universal kind order")
if any(n not in dict(mc.ROM_W_FIELDS) for n in REMOVED_ROM_FIELDS) or "q_amt" not in dict(mc.ROUTER_FIELDS):
    raise AssertionError("removed fields must exist in the primary roster")
if set(_RESULT_MODE) | {"FENCE", "ECALL", "EBREAK", *BRANCHES, *STORE_KINDS} != set(OPS):
    raise AssertionError("result-mode table covers all 52 operations")


def _kind(op):
    return IMM_SHIFT[op] if op in IMM_SHIFT else REG_SHIFT[op]


def _zero_fields():
    return {n: 0 for n in _FIELD_NAMES}


def _zero_router():
    return {n: 0 for n in _ROUTER_NAMES}


def _row(raw, pc, phase, d, fields, router, live, op, route):
    mode = MODES[fields["mode"].bit_length() - 1] if fields["mode"] else None
    writes = bool(fields["mode"])
    return dict(version=ROM_VERSION, micro_address=micro_address(pc, phase), raw=raw, pc=pc,
                phase=phase, length=1, last=live, live=live, op=op if live else None,
                mode=mode, route=route,
                read=dict(ra1=fields["ra1"], ra2=fields["ra2"], ra1_is_temp=False),
                write=dict(writes=writes, wd=fields["wd"] if writes else 0, temp=False),
                fields=fields, router=router, decoded=d)


def _shift_entry(raw, pc, d):
    op, rd = d["op"], d["rd"]
    kind = _kind(op)
    immediate = op in IMM_SHIFT
    mode = (1 << MODES.index(_RESULT_MODE[op])) if rd else 0
    f = _zero_fields()
    f.update(live=1, last=1, nphase=0, ra1=d["rs1"], ra2=d["rs2"], wd=rd if mode else 0,
             use_imm=int(immediate), mode=mode, imm=d["imm"], pc4=pc + 4)
    q = _zero_router()
    q["q_kind"] = 1 << kind
    route = dict(kind=orr.KINDS[kind], kind_index=kind, width=orr.kind_width(kind),
                 amount_source=("B[0:6] = decoded imm[0:6] = SHAMT (use_imm=1)" if immediate
                                else "B[0:6] = original guest RV2[0:6] (use_imm=0)"),
                 static_shamt=d["shamt"] if immediate else None,
                 owner="universal_shift_router")
    return f, q, route


def _crosscheck_primary(op, d, f, q, primary):
    """Validate the unchanged base plus every transformed field against the primary compile."""
    def require(cond, reason):
        if not cond:
            raise AssertionError(("onecycle/primary cross-check", reason, op, primary[0]["pc"]))
    p0 = primary[0]
    pf, pq = p0["fields"], p0["router"]
    if op in REG_SHIFT:
        length = p0["length"]
        last = primary[length - 1]["fields"]
        require(length == (5 if op.endswith("W") else 6), "primary register-shift schedule")
        require(pf["ra1"] == d["rs1"] and pf["wd"] == TEMP and last["ra1"] == TEMP, "primary temp schedule")
        expected = {n: pf[n] for n in _FIELD_NAMES}
        expected.update(last=1, nphase=0, wd=last["wd"], mode=last["mode"])  # final write, once
        require(all(primary[k]["router"]["q_kind"] == pq["q_kind"] for k in range(length)), "constant kind")
    elif op in IMM_SHIFT:
        require(p0["length"] == 1 and pf["stat"] == 1 and pf["use_imm"] == 0 and pf["dyn"] == 0,
                "primary immediate shift used stat with use_imm=0")
        require(pq["q_amt"] == 1 << d["shamt"], "primary static distance equals SHAMT")
        expected = {n: pf[n] for n in _FIELD_NAMES}
        expected.update(use_imm=1)                      # B := imm, so B[0:6] = SHAMT
    else:
        require(p0["length"] == 1 and pf["stat"] == 0 and pf["dyn"] == 0, "nonshift has no amount control")
        require(pq["q_amt"] == 0 and pq["q_kind"] == 0, "nonshift has no shift selectors")
        expected = {n: pf[n] for n in _FIELD_NAMES}
    require(f == expected, ("transformed W fields", {n: (f[n], expected[n]) for n in f if f[n] != expected[n]}))
    require(q == {n: pq[n] for n in _ROUTER_NAMES}, "Router selectors (q_amt dropped)")


def compile_instruction(raw, pc):
    """Deterministic 8-slot onecycle expansion of the instruction at byte PC ``pc``."""
    if type(pc) is not int or not 0 <= pc < ROM_BYTES or pc & 3:
        raise ValueError("instruction PC must be an aligned ROM byte address")
    d = decode(raw)
    op = d["op"]
    primary = mc.compile_instruction(raw, pc)  # runs the primary lemma on its own table
    if op in IMM_SHIFT or op in REG_SHIFT:
        f, q, route = _shift_entry(raw, pc, d)
    else:
        f = {n: primary[0]["fields"][n] for n in _FIELD_NAMES}
        q = {n: primary[0]["router"][n] for n in _ROUTER_NAMES}
        route = None
    _crosscheck_primary(op, d, f, q, primary)
    rows = [_row(raw, pc, 0, d, f, q, True, op, route)]
    for k in range(1, STRIDE):
        rows.append(_row(raw, pc, k, d, _zero_fields(), _zero_router(), False, None, None))
    for row in rows:
        assert_rom_row(row)
    return tuple(rows)


def assert_rom_row(row):
    """Executable onecycle public-ROM lemma (public compiler checks, not witness constraints).

    Shout must authenticate precisely this checked table, including its unused
    slots. Failures raise explicitly (enabled under python -O).
    """
    f, q, d = row["fields"], row["router"], row["decoded"]
    op, phase, length, pc = d["op"], row["phase"], row["length"], row["pc"]

    def require(condition, reason):
        if not condition:
            raise AssertionError(("onecycle public ROM lemma", reason, op, pc, phase))

    require(row.get("version") == ROM_VERSION, "distinct onecycle table version")
    require(type(pc) is int and 0 <= pc < ROM_BYTES and pc % 4 == 0 and phase in range(STRIDE), "slot range")
    require(row["micro_address"] == micro_address(pc, phase), "range-first slot identity")
    require(type(row["raw"]) is int and 0 <= row["raw"] < 1 << 32 and d == decode(row["raw"]),
            "decoded original raw word")
    require(tuple(f) == _FIELD_NAMES, "exact onecycle W roster (no stat/dyn)")
    require(tuple(q) == _ROUTER_NAMES, "exact Router roster (no q_amt)")
    for name, width in ROM_W_FIELDS:
        require(type(f[name]) is int and 0 <= f[name] < 1 << width, ("field range", name))
    for name, width in ROUTER_FIELDS:
        require(type(q[name]) is int and 0 <= q[name] < 1 << width, ("selector range", name))
    require(length == 1, "every entry, including illegal raw, is a single phase")
    if phase >= 1:
        require(not row["live"] and not row["last"] and row["op"] is None, "unused metadata")
        require(not any(f.values()) and not any(q.values()), "unused slot fields/selectors all zero")
        require(row["route"] is None and row["mode"] is None, "unused route/mode")
        require(row["read"] == dict(ra1=0, ra2=0, ra1_is_temp=False) and
                row["write"] == dict(writes=False, wd=0, temp=False), "unused read/write metadata")
        return
    require(row["live"] is True and f["live"] == 1 and row["op"] == op, "live binding")
    require(row["last"] is True and f["last"] == 1 and f["nphase"] == 0, "phase0 is the only and final phase")
    require(f["pc4"] == pc + 4 and f["imm"] == d["imm"], "own-PC successor/immediate")
    target = (pc + d["imm"]) & MASK if op in ("AUIPC", "JAL") or op in BRANCHES else 0
    require(f["target"] == target, "own-PC full64 static target")
    require(not (f["mode"] & (f["mode"] - 1)), "one-hot-or-zero mode")
    require(row["mode"] == (MODES[f["mode"].bit_length() - 1] if f["mode"] else None), "row mode name")
    expected_mode = _RESULT_MODE.get(op) if d["rd"] else None
    require(f["mode"] == ((1 << MODES.index(expected_mode)) if expected_mode else 0),
            "exact result mode by operation; rd=0 disables the write")
    require(f["mode"] != 0 or f["wd"] == 0, "disabled write has zero destination")
    require(f["mode"] == 0 or (f["wd"] != 0 and f["wd"] == d["rd"]), "enabled write binds final guest rd, never x0")
    require(max(f["ra1"], f["ra2"], f["wd"]) < GUEST_REGS, "guest-only namespace: TEMP/33..63 never addressed")
    require(row["read"] == dict(ra1=f["ra1"], ra2=f["ra2"], ra1_is_temp=False), "read metadata")
    require(row["write"] == dict(writes=bool(f["mode"]), wd=f["wd"], temp=False), "write metadata")
    require(f["use_imm"] == int(op in _IMM_OPERAND), "exact B-operand class (immediate shifts use_imm=1)")
    require(not (f["br_eq"] and f["use_imm"]), "exclusive B selector cases")
    require(not f["br_eq"] or (op in ("BEQ", "BNE") and not f["sub"] and not f["sgn"]), "shared EQ carry premise")
    require(not f["sgn"] or (f["sub"] and not f["br_eq"]), "signed subtract premise")
    control = any(f[k] for k in ("jump", "br_eq", "br_lt", "br_inv"))
    require(not control or (not f["mem"] and not f["strap"]), "control nonmemory/nontrap")
    require(not f["jump"] or not any(f[k] for k in ("br_eq", "br_lt", "br_inv")), "jump/branch exclusivity")
    require(not (f["br_eq"] and f["br_lt"]) and (not f["br_inv"] or f["br_eq"] or f["br_lt"]), "branch guard shape")
    require(f["jump"] == int(op in ("JAL", "JALR")) and f["jalr"] == int(op == "JALR"), "exact jump classes")
    require(f["br_eq"] == int(op in ("BEQ", "BNE")) and f["br_lt"] == int(op in ("BLT", "BGE", "BLTU", "BGEU")) and
            f["br_inv"] == int(op in ("BNE", "BGE", "BGEU")), "exact branch classes")
    require(not (f["mem"] and f["strap"]), "memory/static trap exclusivity")
    require(not f["scause"] or f["strap"], "static cause gated by trap")
    expected_cause = 2 if op is None else 3 if op == "EBREAK" else 8 if op == "ECALL" else 0
    require(f["scause"] == expected_cause and f["strap"] == int(bool(expected_cause)),
            "exact static traps (illegal raw: live phase0 cause2)")
    require(not f["strap"] or not any(f[k] for k in ("mode", "mem", "store", "jump", "jalr", "br_eq", "br_lt",
                                                       "br_inv", "use_imm")), "static trap has no normal effects")
    require(op is not None or (f["ra1"] == 0 and f["ra2"] == 0), "illegal raw reads x0/x0")
    require(f["ebreak"] == int(op == "EBREAK") and (not f["ebreak"] or (f["strap"] and f["scause"] == 3)),
            "EBREAK binding")
    require(not f["ebreak"] or f["ra1"] == 10, "EBREAK reads x10 for the public output")
    require(not f["jalr"] or (op == "JALR" and f["jump"] and f["use_imm"] and not f["tmis"]), "JALR target bit rule")
    require(f["tmis"] == ((target >> 1) & 1 if op == "JAL" or op in BRANCHES else 0), "static target alignment")
    for name, value in q.items():
        require(value.bit_count() <= 1, ("one-hot-or-zero Router selector", name))
    require(bool(q["q_st"]) == (op in STORE_KINDS) and bool(q["q_ld"]) == (op in LOAD_KINDS), "memory selector classes")
    require(q["q_st"] == (1 << STORE_KINDS.index(op) if op in STORE_KINDS else 0) and
            q["q_ld"] == (1 << LOAD_KINDS.index(op) if op in LOAD_KINDS else 0), "exact memory Router selectors")
    require(bool(f["mem"]) == (op in LOAD_KINDS or op in STORE_KINDS) and bool(f["store"]) == (op in STORE_KINDS),
            "memory opcode class")
    width = WIDTH_BYTES.get(op, 0)
    require([f["m1"], f["m2"], f["m3"]] == [int(width >= 2), int(width >= 4), int(width >= 8)],
            "exact alignment masks; nonmemory has none")
    shift = op in IMM_SHIFT or op in REG_SHIFT
    require(q["q_kind"] >> len(orr.KINDS) == 0, "padded kinds 6/7 never selected")
    require(bool(q["q_kind"]) == shift, "Q is nonzero exactly on shift rows")
    if shift:
        kind = _kind(op)
        require(q["q_kind"] == 1 << kind, "exact universal kind selector")
        require(f["ra1"] == d["rs1"] and f["ra2"] == d["rs2"], "original guest rs1/rs2 (read before write)")
        require(not any(f[k] for k in ("br_eq", "sub", "sgn", "mem", "store", "jump", "jalr", "br_lt", "br_inv",
                                       "strap", "ebreak", "tmis")), "XA=RV1, plain B, no other effect")
        if op in IMM_SHIFT:
            require(f["use_imm"] == 1 and f["imm"] & 63 == d["shamt"], "B[0:6] = SHAMT via use_imm=1")
            require(kind < 3 or d["shamt"] < 32, "legal W immediate shift has shamt[5]=0")
        else:
            require(f["use_imm"] == 0 and f["imm"] == 0, "register shift B = original RV2")
        route = row["route"]
        require(route is not None and route["kind_index"] == kind and route["kind"] == orr.KINDS[kind],
                "route metadata")
    else:
        require(row["route"] is None, "nonshift has no route")


class MicroROM:
    """Lazily compiled onecycle public micro-ROM: row(a) = compile_instruction(word, pc)[phase]."""

    version = ROM_VERSION

    def __init__(self, words):
        words = list(words)
        if len(words) > ROM_WORDS or any(type(w) is not int or not 0 <= w < 1 << 32 for w in words):
            raise ValueError("at most 2^14 canonical u32 ROM words")
        self.words = words + [0] * (ROM_WORDS - len(words))
        self._cache = {}

    def row(self, address):
        if type(address) is not int or not 0 <= address < MICRO_ROWS:
            raise ValueError("micro address out of range")
        index = address // STRIDE
        if index not in self._cache:
            self._cache[index] = compile_instruction(self.words[index], 4 * index)
        return self._cache[index][address % STRIDE]


def opcode_coverage(pc=64):
    """Compile the primary coverage words (rd=3, rs1=4, rs2=5 inserted) in the onecycle table."""
    out = {}
    for name, item in mc.opcode_coverage(pc).items():
        rows = compile_instruction(item["raw"], pc)
        live = [r for r in rows if r["live"]]
        out[name] = dict(raw=item["raw"], length=len(live), modes=[r["mode"] for r in live],
                         kinds=[r["route"]["kind"] if r["route"] else None for r in live],
                         use_imm=[r["fields"]["use_imm"] for r in live],
                         writes=[(r["write"]["wd"] if r["write"]["writes"] else None) for r in live],
                         reads=[(r["read"]["ra1"], r["read"]["ra2"]) for r in live])
    return out


def expansion_comparison(pc=64):
    """Per-operation live microcycles: primary expansion vs onecycle (architectural = 1)."""
    primary = mc.opcode_coverage(pc)
    onecycle = opcode_coverage(pc)
    return {name: dict(architectural_cycles=1, primary_live_microcycles=primary[name]["length"],
                       onecycle_live_microcycles=onecycle[name]["length"])
            for name in OPS}


def table_schema():
    return dict(version=ROM_VERSION, architectural_PC_bits=64, separate_phase_bits=3, stride=STRIDE,
                ROM_rows=MICRO_ROWS, live_phases_per_entry=1, unused_slots_forbidden=True,
                ROM_W_fields=list(ROM_W_FIELDS), ROM_W_width=ROM_W_WIDTH,
                Router_fields=list(ROUTER_FIELDS), Router_selector_width=ROUTER_WIDTH,
                removed_vs_primary=dict(W=list(REMOVED_ROM_FIELDS), Router=list(REMOVED_ROUTER_FIELDS)),
                primary_widths=dict(W=mc.ROM_W_WIDTH, Router=sum(w for _, w in mc.ROUTER_FIELDS)),
                bitpacked_public_table_bytes=MICRO_ROWS * (ROM_W_WIDTH + ROUTER_WIDTH) // 8,
                table_binding="public full architectural ROM; KeyGen recomputes controls; fetch range checked "
                              "on the full 64-bit PC before slot derivation")
