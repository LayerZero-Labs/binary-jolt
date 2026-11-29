"""Deterministic public micro-ROM expansion for the T72 packed RV64I candidate.

Builder module (T72). It imports neither the
independent oracle nor any earlier evaluator. Nothing here is a proof or an admission.

Public API (all values are plain ints/strings/dicts/tuples)
----------------------------------------------------------
OPS                       the 52 frozen operation names, in frozen order.
TEMPLATES                 canonical raw u32 per op: required opcode/funct bits
                          only, all register/immediate fields zero.
decode(raw)               -> dict(op, rd, rs1, rs2, imm, shamt); op is None for
                          illegal/reserved words. imm is the u64 two's-complement
                          sign-extended semantic immediate; shamt=raw[25:20].
compile_instruction(raw, pc)
                          -> tuple of exactly STRIDE=8 descriptor rows, phase 0..7.
                          Unused slots have live=False and all-zero fields.
micro_address(pc, phase)  -> (pc>>2)*STRIDE + phase  (17-bit Shout index).
MicroROM(words)           lazily compiled 2^17-row public table for a ROM image.
opcode_coverage()         per-op summary of the compiled TEMPLATES rows.

Descriptor row fields
---------------------
``fields`` holds the ROM_W_FIELDS values that the CPU R1CS reads (virtual ROM
segment, owner: code Shout). ``router`` holds ROUTER_FIELDS that only the
shift/store/load Router instances read (also Shout-authenticated table columns,
not W columns). ``raw``, ``pc``, ``phase``, ``length``, ``op`` and ``decoded`` are
the public binding columns of the same table row: KeyGen computes every row
from (raw, pc, phase) alone, so the fetched row binds the raw instruction, the
original architectural PC, the phase and the static route.

Expansion policy
----------------
* Register-amount shifts (SLL/SRL/SRA: 6 phases; SLLW/SRLW/SRAW: 5 phases).
  Phase k applies the static route "shift by 2^k" iff bit k of the ORIGINAL
  rs2 value is one (re-read from the guest register every phase; no phase
  writes a guest register before the last). Phase 0 reads rs1; phases >= 1
  read the private physical temp register TEMP=32. Phases < last write TEMP;
  the last phase writes rd (if rd != 0) and is the only phase that may change
  the architectural PC. W final results are sign-extended from bit 31 by the
  SHIFTW result mode unconditionally.
* Immediate shifts: one phase, one static route (kind, shamt), control c=1.
* Everything else: one phase.
Physical register file: 64 cells. 0..31 guest, 32 TEMP, 33..63 reserved and
never addressed by any ROM row.
"""

MASK = (1 << 64) - 1
ROM_BYTES = 65536
ROM_WORDS = ROM_BYTES // 4
STRIDE = 8
MICRO_ROWS = ROM_WORDS * STRIDE  # 2^17
TEMP = 32
PHYS_REGS = 64

OPS = ("LUI AUIPC JAL JALR BEQ BNE BLT BGE BLTU BGEU LB LH LW LD LBU LHU LWU "
       "SB SH SW SD ADDI SLTI SLTIU XORI ORI ANDI SLLI SRLI SRAI ADD SUB SLL SLT "
       "SLTU XOR SRL SRA OR AND ADDIW SLLIW SRLIW SRAIW ADDW SUBW SLLW SRLW SRAW "
       "FENCE ECALL EBREAK").split()
OPS = tuple(OPS)
assert len(OPS) == 52

# Result modes: one guarded packed equality per distinct functional mode.
MODES = ("ADD", "ADDW", "LT", "AND", "OR", "XOR", "IMM", "TARGET", "LINK",
         "SHIFT", "SHIFTW", "LOAD")
SHIFT_KINDS = ("SLL64", "SRL64", "SRA64", "SLL32", "SRL32", "SRA32")
LOAD_KINDS = ("LB", "LH", "LW", "LD", "LBU", "LHU", "LWU")
STORE_KINDS = ("SB", "SH", "SW", "SD")
WIDTH_BYTES = {"LB": 1, "LBU": 1, "LH": 2, "LHU": 2, "LW": 4, "LWU": 4, "LD": 8,
               "SB": 1, "SH": 2, "SW": 4, "SD": 8}

# (name, width). Order is the canonical virtual ROM segment order read by W.
ROM_W_FIELDS = (
    ("live", 1), ("strap", 1), ("scause", 4), ("ebreak", 1), ("last", 1),
    ("nphase", 3), ("ra1", 6), ("ra2", 6), ("wd", 6), ("use_imm", 1),
    ("sub", 1), ("sgn", 1), ("jump", 1), ("jalr", 1), ("br_eq", 1),
    ("br_lt", 1), ("br_inv", 1), ("tmis", 1), ("mem", 1), ("store", 1),
    ("m1", 1), ("m2", 1), ("m3", 1), ("stat", 1), ("dyn", 6),
    ("mode", len(MODES)), ("imm", 64), ("pc4", 17), ("target", 64))
ROM_W_WIDTH = sum(w for _, w in ROM_W_FIELDS)
# Router-only selector columns (claims from Router reductions go to Shout).
ROUTER_FIELDS = (("q_amt", 64), ("q_kind", 8), ("q_st", 4), ("q_ld", 7))

_ALU = {  # op: (mode, use_imm, sub, sgn)
    "ADD": ("ADD", 0, 0, 0), "SUB": ("ADD", 0, 1, 0), "ADDI": ("ADD", 1, 0, 0),
    "ADDW": ("ADDW", 0, 0, 0), "SUBW": ("ADDW", 0, 1, 0), "ADDIW": ("ADDW", 1, 0, 0),
    "SLT": ("LT", 0, 1, 1), "SLTI": ("LT", 1, 1, 1),
    "SLTU": ("LT", 0, 1, 0), "SLTIU": ("LT", 1, 1, 0),
    "AND": ("AND", 0, 0, 0), "ANDI": ("AND", 1, 0, 0),
    "OR": ("OR", 0, 0, 0), "ORI": ("OR", 1, 0, 0),
    "XOR": ("XOR", 0, 0, 0), "XORI": ("XOR", 1, 0, 0)}
_BRANCH = {  # op: (br_eq, br_lt, br_inv, sub, sgn)
    "BEQ": (1, 0, 0, 0, 0), "BNE": (1, 0, 1, 0, 0),
    "BLT": (0, 1, 0, 1, 1), "BGE": (0, 1, 1, 1, 1),
    "BLTU": (0, 1, 0, 1, 0), "BGEU": (0, 1, 1, 1, 0)}
_IMM_SHIFT = {"SLLI": 0, "SRLI": 1, "SRAI": 2, "SLLIW": 3, "SRLIW": 4, "SRAIW": 5}
_REG_SHIFT = {"SLL": 0, "SRL": 1, "SRA": 2, "SLLW": 3, "SRLW": 4, "SRAW": 5}


def _sext(value, width):
    value &= (1 << width) - 1
    return (value - (1 << width) if value >> (width - 1) else value) & MASK


def decode(raw):
    """Public decoder. Legality and immediate extraction are separate."""
    if type(raw) is not int or not 0 <= raw < 1 << 32:
        raise ValueError("canonical u32 instruction required")
    major, f3, f7, f6 = raw & 0x7F, (raw >> 12) & 7, raw >> 25, raw >> 26
    op = None
    if major == 0x37:
        op = "LUI"
    elif major == 0x17:
        op = "AUIPC"
    elif major == 0x6F:
        op = "JAL"
    elif major == 0x67:
        op = "JALR" if f3 == 0 else None
    elif major == 0x63:
        op = {0: "BEQ", 1: "BNE", 4: "BLT", 5: "BGE", 6: "BLTU", 7: "BGEU"}.get(f3)
    elif major == 0x03:
        op = {0: "LB", 1: "LH", 2: "LW", 3: "LD", 4: "LBU", 5: "LHU", 6: "LWU"}.get(f3)
    elif major == 0x23:
        op = {0: "SB", 1: "SH", 2: "SW", 3: "SD"}.get(f3)
    elif major == 0x13:
        if f3 == 1:
            op = "SLLI" if f6 == 0 else None
        elif f3 == 5:
            op = {0: "SRLI", 16: "SRAI"}.get(f6)
        else:
            op = {0: "ADDI", 2: "SLTI", 3: "SLTIU", 4: "XORI", 6: "ORI", 7: "ANDI"}[f3]
    elif major == 0x33:
        op = {(0, 0): "ADD", (0, 32): "SUB", (1, 0): "SLL", (2, 0): "SLT",
              (3, 0): "SLTU", (4, 0): "XOR", (5, 0): "SRL", (5, 32): "SRA",
              (6, 0): "OR", (7, 0): "AND"}.get((f3, f7))
    elif major == 0x1B:
        if f3 == 0:
            op = "ADDIW"
        else:
            op = {(1, 0): "SLLIW", (5, 0): "SRLIW", (5, 32): "SRAIW"}.get((f3, f7))
    elif major == 0x3B:
        op = {(0, 0): "ADDW", (0, 32): "SUBW", (1, 0): "SLLW", (5, 0): "SRLW",
              (5, 32): "SRAW"}.get((f3, f7))
    elif major == 0x0F:
        op = "FENCE" if f3 == 0 else None
    elif raw == 0x00000073:
        op = "ECALL"
    elif raw == 0x00100073:
        op = "EBREAK"
    if major in (0x37, 0x17):
        imm = _sext(raw & 0xFFFFF000, 32)
    elif major == 0x6F:
        imm = _sext(((raw >> 31) << 20) | (((raw >> 12) & 0xFF) << 12) |
                    (((raw >> 20) & 1) << 11) | (((raw >> 21) & 0x3FF) << 1), 21)
    elif major == 0x63:
        imm = _sext(((raw >> 31) << 12) | (((raw >> 7) & 1) << 11) |
                    (((raw >> 25) & 0x3F) << 5) | (((raw >> 8) & 0xF) << 1), 13)
    elif major == 0x23:
        imm = _sext(((raw >> 25) << 5) | ((raw >> 7) & 0x1F), 12)
    elif major in (0x33, 0x3B):
        imm = 0
    else:
        imm = _sext(raw >> 20, 12)
    return dict(op=op, rd=(raw >> 7) & 31, rs1=(raw >> 15) & 31,
                rs2=(raw >> 20) & 31, imm=imm, shamt=(raw >> 20) & 63)


def _templates():
    t = {"LUI": 0x37, "AUIPC": 0x17, "JAL": 0x6F, "JALR": 0x67,
         "FENCE": 0x0F, "ECALL": 0x73, "EBREAK": 0x100073}
    for f3, name in ((0, "BEQ"), (1, "BNE"), (4, "BLT"), (5, "BGE"), (6, "BLTU"), (7, "BGEU")):
        t[name] = 0x63 | (f3 << 12)
    for f3, name in enumerate(LOAD_KINDS):
        t[name] = 0x03 | (f3 << 12)
    for f3, name in enumerate(STORE_KINDS):
        t[name] = 0x23 | (f3 << 12)
    for f3, name in ((0, "ADDI"), (2, "SLTI"), (3, "SLTIU"), (4, "XORI"), (6, "ORI"),
                     (7, "ANDI"), (1, "SLLI"), (5, "SRLI")):
        t[name] = 0x13 | (f3 << 12)
    t["SRAI"] = 0x40005013
    for f3, f7, name in ((0, 0, "ADD"), (0, 32, "SUB"), (1, 0, "SLL"), (2, 0, "SLT"),
                         (3, 0, "SLTU"), (4, 0, "XOR"), (5, 0, "SRL"), (5, 32, "SRA"),
                         (6, 0, "OR"), (7, 0, "AND")):
        t[name] = 0x33 | (f3 << 12) | (f7 << 25)
    t.update(ADDIW=0x1B, SLLIW=0x101B, SRLIW=0x501B, SRAIW=0x4000501B, ADDW=0x3B,
             SUBW=0x4000003B, SLLW=0x103B, SRLW=0x503B, SRAW=0x4000503B)
    return {name: t[name] for name in OPS}


TEMPLATES = _templates()
assert all(decode(w)["op"] == n for n, w in TEMPLATES.items())


def micro_address(pc, phase):
    """17-bit micro-ROM index of an in-ROM aligned PC and phase."""
    if not 0 <= pc < ROM_BYTES or pc & 3 or not 0 <= phase < STRIDE:
        raise ValueError("micro address requires an aligned in-ROM PC and phase < 8")
    return (pc >> 2) * STRIDE + phase


def _zero_fields():
    return {name: 0 for name, _ in ROM_W_FIELDS}


def _zero_router():
    return {name: 0 for name, _ in ROUTER_FIELDS}


def _phase(fields, router=None, route=None, mode=None):
    f = _zero_fields()
    f.update(fields)
    r = _zero_router()
    r.update(router or {})
    return dict(fields=f, router=r, route=route, mode=mode)


def _route(kind, amount, dynamic_bit=None):
    width = 64 if kind < 3 else 32
    if not 0 <= amount < width:
        raise ValueError("static route amount outside its kind width")
    meta = dict(kind=SHIFT_KINDS[kind], kind_index=kind, amount=amount,
                index=kind * 64 + amount, dynamic_bit=dynamic_bit)
    return meta, dict(q_kind=1 << kind, q_amt=1 << amount)


def _expand(raw, pc):
    d = decode(raw)
    op, rd = d["op"], d["rd"]
    pc4 = pc + 4
    target = (pc + d["imm"]) & MASK

    def m(name):
        # Mode flags are static: zero when the architectural write is to x0.
        return (1 << MODES.index(name)) if rd else 0

    base = dict(ra1=d["rs1"], ra2=d["rs2"], wd=rd, pc4=pc4, imm=d["imm"])
    if op is None:
        # Illegal/reserved (and zero padding): reads x0/x0 like the EEI.
        return [_phase(dict(strap=1, scause=2, pc4=pc4, imm=d["imm"]))]
    if op == "ECALL":
        return [_phase(dict(base, strap=1, scause=8, wd=0))]
    if op == "EBREAK":
        # Proof-only read of x10 for the public output, as the frozen EEI.
        return [_phase(dict(base, strap=1, scause=3, ebreak=1, ra1=10, wd=0))]
    if op == "FENCE":
        return [_phase(dict(base, wd=0))]
    if op == "LUI":
        return [_phase(dict(base, mode=m("IMM")), mode="IMM")]
    if op == "AUIPC":
        return [_phase(dict(base, target=target, mode=m("TARGET")), mode="TARGET")]
    if op == "JAL":
        return [_phase(dict(base, jump=1, target=target, tmis=(target >> 1) & 1,
                            mode=m("LINK")), mode="LINK")]
    if op == "JALR":
        return [_phase(dict(base, jump=1, jalr=1, use_imm=1, mode=m("LINK")), mode="LINK")]
    if op in _BRANCH:
        eq, lt, inv, sub, sgn = _BRANCH[op]
        return [_phase(dict(base, wd=0, br_eq=eq, br_lt=lt, br_inv=inv, sub=sub, sgn=sgn,
                            target=target, tmis=(target >> 1) & 1))]
    if op in LOAD_KINDS or op in STORE_KINDS:
        w = WIDTH_BYTES[op]
        masks = dict(m1=int(w >= 2), m2=int(w >= 4), m3=int(w >= 8))
        if op in LOAD_KINDS:
            return [_phase(dict(base, use_imm=1, mem=1, mode=m("LOAD"), **masks),
                           router=dict(q_ld=1 << LOAD_KINDS.index(op)), mode="LOAD")]
        return [_phase(dict(base, wd=0, use_imm=1, mem=1, store=1, **masks),
                       router=dict(q_st=1 << STORE_KINDS.index(op)))]
    if op in _ALU:
        mode, use_imm, sub, sgn = _ALU[op]
        return [_phase(dict(base, use_imm=use_imm, sub=sub, sgn=sgn, mode=m(mode)), mode=mode)]
    if op in _IMM_SHIFT:
        kind = _IMM_SHIFT[op]
        mode = "SHIFT" if kind < 3 else "SHIFTW"
        meta, router = _route(kind, d["shamt"])
        return [_phase(dict(base, stat=1, mode=m(mode)), router=router, route=meta, mode=mode)]
    if op in _REG_SHIFT:
        kind = _REG_SHIFT[op]
        length = 6 if kind < 3 else 5
        rows = []
        for k in range(length):
            last = k == length - 1
            meta, router = _route(kind, 1 << k, dynamic_bit=k)
            fields = dict(base, ra1=d["rs1"] if k == 0 else TEMP, dyn=1 << k)
            if last:
                mode = "SHIFT" if kind < 3 else "SHIFTW"
                fields.update(wd=rd, mode=m(mode))
            else:
                mode = "SHIFT"  # raw intermediate word into TEMP; never sign-extended here
                fields.update(wd=TEMP, mode=1 << MODES.index("SHIFT"))
            rows.append(_phase(fields, router=router, route=meta,
                               mode=mode if fields["mode"] else None))
        return rows
    raise AssertionError(op)


_FIELD_WIDTH = dict(ROM_W_FIELDS)
_ROUTER_WIDTH = dict(ROUTER_FIELDS)


def assert_rom_row(row):
    """Executable public-ROM lemma, a premise of the CPU refinement theorem.

    These are public compiler checks, not extra witness constraints. Shout must
    authenticate precisely this checked table, including its unused slots.
    Explicit failures remain enabled even if a caller uses Python -O.
    """
    f,q,d=row["fields"],row["router"],row["decoded"]
    op=d["op"];phase=row["phase"];length=row["length"];pc=row["pc"]
    def require(condition,reason):
        if not condition:raise AssertionError(("public ROM lemma",reason,op,pc,phase))
    require(0<=pc<ROM_BYTES and pc%4==0 and phase in range(STRIDE),"slot range")
    require(row["micro_address"]==micro_address(pc,phase),"range-first slot identity")
    require(d==decode(row["raw"]),"decoded original raw word")
    for name,width in ROM_W_FIELDS:require(type(f[name]) is int and 0<=f[name]<1<<width,("field range",name))
    for name,width in ROUTER_FIELDS:require(type(q[name]) is int and 0<=q[name]<1<<width,("selector range",name))
    require(1<=length<=STRIDE,"length")
    if phase>=length:
        require(not row["live"] and not row["last"] and row["op"] is None,"unused metadata")
        require(not any(f.values()) and not any(q.values()),"unused fields/selectors all zero")
        require(row["route"] is None and row["mode"] is None,"unused route/mode")
        return
    require(row["live"] and f["live"]==1 and row["op"]==op,"live binding")
    require(row["last"]==(phase==length-1) and f["last"]==int(phase==length-1),"final phase")
    require(f["nphase"]==(0 if phase==length-1 else phase+1),"phase successor")
    require(f["pc4"]==pc+4 and f["imm"]==d["imm"],"own-PC successor/immediate")
    target=(pc+d["imm"])&MASK if op in ("AUIPC","JAL") or op in _BRANCH else 0
    require(f["target"]==target,"own-PC full64 static target")
    require(not(f["mode"]&(f["mode"]-1)),"one-hot-or-zero mode")
    require(f["mode"]!=0 or f["wd"]==0,"disabled write has zero destination")
    require(f["mode"]==0 or (f["wd"]!=0 and f["wd"]==(TEMP if not f["last"] else d["rd"])),"enabled write protects x0 and binds final rd/interior TEMP")
    require(max(f["ra1"],f["ra2"],f["wd"])<=TEMP,"guest/temp namespace")
    require(not(f["br_eq"] and f["use_imm"]),"exclusive B selector cases")
    require(not f["br_eq"] or (op in ("BEQ","BNE") and not f["sub"] and not f["sgn"]),"shared EQ carry premise")
    require(not f["sgn"] or (f["sub"] and not f["br_eq"]),"signed subtract premise")
    control=any(f[k] for k in ("jump","br_eq","br_lt","br_inv"))
    require(not control or (f["last"] and not f["mem"] and not f["strap"]),"control final/nonmemory/nontrap")
    require(not f["jump"] or not any(f[k] for k in ("br_eq","br_lt","br_inv")),"jump/branch exclusivity")
    require(not(f["br_eq"] and f["br_lt"]) and (not f["br_inv"] or f["br_eq"] or f["br_lt"]),"branch guard shape")
    require(f["jump"]==int(op in ("JAL","JALR")) and f["jalr"]==int(op=="JALR"),"exact jump classes")
    require(f["br_eq"]==int(op in ("BEQ","BNE")) and f["br_lt"]==int(op in ("BLT","BGE","BLTU","BGEU")) and
            f["br_inv"]==int(op in ("BNE","BGE","BGEU")),"exact branch classes")
    require(not(f["mem"] and f["strap"]),"memory/static trap exclusivity")
    require(not f["scause"] or f["strap"],"static cause gated by trap")
    require(not f["strap"] or f["scause"] in (2,3,8),"static trap cause roster")
    expected_cause=2 if op is None else 3 if op=="EBREAK" else 8 if op=="ECALL" else 0
    require(f["scause"]==expected_cause and f["strap"]==int(bool(expected_cause)),"exact static traps")
    require(not f["strap"] or not any(f[k] for k in ("mode","mem","store","jump","jalr","br_eq","br_lt","br_inv")),"static trap has no normal effects")
    require(f["ebreak"]==int(op=="EBREAK") and (not f["ebreak"] or (f["strap"] and f["scause"]==3)),"EBREAK binding")
    require(not f["jalr"] or (op=="JALR" and f["jump"] and f["use_imm"] and not f["tmis"]),"JALR target bit rule")
    require(f["tmis"]==((target>>1)&1 if op=="JAL" or op in _BRANCH else 0),"static target alignment")
    require(f["dyn"].bit_count()<=1 and not(f["stat"] and f["dyn"]),"exclusive static/dynamic amount")
    for name,value in q.items():require(value.bit_count()<=1,("one-hot-or-zero Router selector",name))
    require(bool(q["q_amt"])==bool(q["q_kind"]),"paired shift selectors")
    require(bool(q["q_st"])==(op in STORE_KINDS) and bool(q["q_ld"])==(op in LOAD_KINDS),"memory selector classes")
    require(bool(q["q_kind"])==(op in _REG_SHIFT or op in _IMM_SHIFT),"shift selector class")
    require(q["q_st"]==(1<<STORE_KINDS.index(op) if op in STORE_KINDS else 0) and
            q["q_ld"]==(1<<LOAD_KINDS.index(op) if op in LOAD_KINDS else 0),"exact memory Router selectors")
    if op in _REG_SHIFT or op in _IMM_SHIFT:
        kind=_REG_SHIFT[op] if op in _REG_SHIFT else _IMM_SHIFT[op]
        amount=1<<phase if op in _REG_SHIFT else d["shamt"]
        require(q["q_kind"]==1<<kind and q["q_amt"]==1<<amount,"exact shift kind/distance selectors")
    require(f["stat"]==int(op in _IMM_SHIFT),"immediate shift control")
    require(bool(f["mem"])==(op in LOAD_KINDS or op in STORE_KINDS) and bool(f["store"])==(op in STORE_KINDS),"memory opcode class")
    memory_width=WIDTH_BYTES.get(op,0)
    require([f["m1"],f["m2"],f["m3"]]==[int(memory_width>=2),int(memory_width>=4),int(memory_width>=8)],"exact alignment masks; nonmemory has none")
    if not f["last"]:
        require(not any(f[k] for k in ("mem","store","jump","jalr","br_eq","br_lt","br_inv","strap","scause","ebreak")),"interior has no effects/traps/control")
        require(op in _REG_SHIFT and f["wd"]==TEMP and f["mode"]==1<<MODES.index("SHIFT"),"interior temp write")
        require(phase+1<length,"interior successor in live range")
    if op in _REG_SHIFT:
        require(length==(5 if op.endswith("W") else 6) and f["dyn"]==1<<phase and not f["stat"],"register shift schedule")
        require(f["ra1"]==(d["rs1"] if phase==0 else TEMP) and f["ra2"]==d["rs2"],"original source/amount binding")
    else:require(length==1,"single-cycle non-register-shift")


def compile_instruction(raw, pc):
    """Deterministic STRIDE-row expansion of the instruction at byte PC ``pc``."""
    if type(pc) is not int or not 0 <= pc < ROM_BYTES or pc & 3:
        raise ValueError("instruction PC must be an aligned ROM byte address")
    d = decode(raw)
    phases = _expand(raw, pc)
    length = len(phases)
    assert 1 <= length <= STRIDE
    rows = []
    for k in range(STRIDE):
        if k < length:
            p = phases[k]
            f, r = p["fields"], p["router"]
            last = k == length - 1
            f["live"], f["last"] = 1, int(last)
            f["nphase"] = 0 if last else k + 1
            if not f["mode"]:
                mode = None
            else:
                mode = MODES[f["mode"].bit_length() - 1]
            writes = bool(f["mode"])
            op = d["op"]
            row = dict(micro_address=micro_address(pc, k), raw=raw, pc=pc, phase=k,
                       length=length, last=last, live=True, op=op, mode=mode,
                       route=p["route"],
                       read=dict(ra1=f["ra1"], ra2=f["ra2"], ra1_is_temp=f["ra1"] == TEMP),
                       write=dict(writes=writes, wd=f["wd"] if writes else 0,
                                  temp=writes and f["wd"] == TEMP),
                       fields=f, router=r, decoded=d)
            if not writes:
                f["wd"] = 0
        else:
            row = dict(micro_address=micro_address(pc, k), raw=raw, pc=pc, phase=k,
                       length=length, last=False, live=False, op=None, mode=None,
                       route=None, read=dict(ra1=0, ra2=0, ra1_is_temp=False),
                       write=dict(writes=False, wd=0, temp=False),
                       fields=_zero_fields(), router=_zero_router(), decoded=d)
        assert_rom_row(row)
        rows.append(row)
    return tuple(rows)


class MicroROM:
    """Lazily compiled public micro-ROM: row(a) = compile_instruction(word, pc)[phase]."""

    def __init__(self, words):
        words = list(words)
        if len(words) > ROM_WORDS or any(type(w) is not int or not 0 <= w < 1 << 32 for w in words):
            raise ValueError("at most 2^14 canonical u32 ROM words")
        self.words = words + [0] * (ROM_WORDS - len(words))
        self._cache = {}

    def row(self, address):
        if not 0 <= address < MICRO_ROWS:
            raise ValueError("micro address out of range")
        index = address // STRIDE
        if index not in self._cache:
            self._cache[index] = compile_instruction(self.words[index], 4 * index)
        return self._cache[index][address % STRIDE]


def opcode_coverage(pc=64):
    """Compile every TEMPLATE (rd=3, rs1=4, rs2=5 inserted) and summarize."""
    out = {}
    for name, word in TEMPLATES.items():
        if name not in ("ECALL", "EBREAK", "FENCE"):
            word |= (3 << 7)
            if name not in ("LUI", "AUIPC", "JAL"):
                word |= (4 << 15)
            if name in _BRANCH or name in STORE_KINDS or name in _REG_SHIFT or name in _ALU and not _ALU[name][1]:
                word |= (5 << 20)
        rows = compile_instruction(word, pc)
        live = [r for r in rows if r["live"]]
        out[name] = dict(raw=word, length=len(live), modes=[r["mode"] for r in live],
                         routes=[r["route"]["index"] if r["route"] else None for r in live],
                         writes=[(r["write"]["wd"] if r["write"]["writes"] else None) for r in live],
                         reads=[(r["read"]["ra1"], r["read"]["ra2"]) for r in live])
    return out
