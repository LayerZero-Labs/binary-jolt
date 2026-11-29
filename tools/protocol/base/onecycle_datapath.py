"""T72 additive one-architectural-cycle candidate: circuit factory, owners, honest machine.

Builder module (T72). CANDIDATE ONLY: no
security profile, native geometry, admission or measured speed is claimed.
It imports the primary datapath (read-only reuse through the explicit
``build_cycle(..., onecycle_shift=True)`` seam, ``_state`` and the primary
scalar ``micro_step`` behind an honest-generation adapter), the onecycle
microcode and the universal shift module. It never imports an independent
oracle, test or earlier evaluator and never rewrites/filters emitted matrices or DAG
nodes by name.

Public API (mirrors datapath.py)
--------------------------------
build_candidate(tile)      -> dict(circuit, emitted, tile, obligations); tile 1 or 4
candidate_summary(tile)    -> counts, per-microcycle, categories, like-for-like vs primary
obligations(tile)          -> owner list (all UNADMITTED)
route_tensor(name), route_tensor_summary()   name in {universal_shift, store, load}
Machine, initial_machine, micro_step(rom, m), execute(words, ...)
instance_inputs / instance_witness / check_trace / next_closure / boundary
owner maps: onehot_sources, address_ports, register_history, ram_history,
            code_reads, shift_owner_check, load_owner_check, owner_check
shift_cycles(records)      -> per-cycle (Q, B, XA) inputs of the universal owner
"""
try:
    from . import datapath as dp
    from . import onecycle_microcode as om
    from . import onecycle_router as orr
except ImportError:  # flat import, as the parent's tests run inside this directory
    import datapath as dp
    import onecycle_microcode as om
    import onecycle_router as orr

cc, mc = dp.cc, dp.mc
VERSION = "T72-onecycle-candidate-v1"
MASK = om.MASK
TILES = dp.TILES
STATE = dp.STATE
INITIAL_STATE, FINAL_STATUS = dp.INITIAL_STATE, dp.FINAL_STATUS
CODE_OWNER = "onecycle_code_shout"
SHIFT_OWNER = "universal_shift_router"
PORT_NAMES = ("fetch", "rv1", "rv2", "wv", "ra1", "ra2", "wa", "ramrv", "ramaddr", "rx", "ly")
Machine = dp.Machine                 # same EEI state: PC64, phase, halt, cause, physical64 registers, RAM
initial_machine = dp.initial_machine  # x2=0x2000, x10=0x1000; same initial memory semantics


# --------------------------------------------------------------------------
# Generator (explicit shared seam; no copy of the primary CPU body)
# --------------------------------------------------------------------------
_CACHE = {}


def build_candidate(tile=1):
    if tile not in TILES:
        raise ValueError("candidates are tile=1 and tile=4")
    if tile in _CACHE:
        return _CACHE[tile]
    c = cc.Circuit(f"T72-onecycle-rv64i-tile{tile}")
    pubout = c.word("public.output", 64, "public", "statement")
    states = [dp._state(c, "c0.state", "direct", "state")]
    for t in range(tile):
        if t + 1 < tile:
            nxt = dp._state(c, f"c{t + 1}.state", "direct", "state")
        else:
            nxt = dp._state(c, "next", "virtual", "next")
        dp.build_cycle(c, f"c{t}.", states[t], nxt, pubout, onecycle_shift=True)
        states.append(nxt)
    for name, _ in STATE:
        c.claim("next+boundary", f"c0.state.{name}", states[0][name],
                "instance state-in read by the Next map and initial/final PITs")
    _verify_structure(c, tile)
    built = dict(circuit=c, emitted=c.emit(), tile=tile, obligations=obligations(tile))
    _CACHE[tile] = built
    return built


def _verify_structure(c, tile):
    """Positive structural assertions on the actually built circuit (read-only)."""
    def require(condition, reason):
        if not condition:
            raise AssertionError(("onecycle circuit structure", reason))
    names = set(c.segments)
    roster = tuple(n for n, _ in om.ROM_W_FIELDS)
    for t in range(tile):
        P = f"c{t}."
        rom = {n[len(P) + 4:]: s for n, s in c.segments.items() if n.startswith(P + "rom.")}
        require(tuple(rom) == roster, "seam ROM roster equals the onecycle table roster (no stat/dyn)")
        for name, width in om.ROM_W_FIELDS:
            s = rom[name]
            require(s["kind"] == "virtual" and s["owner"] == CODE_OWNER and len(s["ids"]) == width, ("ROM", name))
        fetch, rx = c.segments[P + "fetch"], c.segments[P + "rx"]
        require(fetch["kind"] == "virtual" and fetch["owner"] == CODE_OWNER and len(fetch["ids"]) == 17, "fetch")
        require(rx["kind"] == "virtual" and rx["owner"] == SHIFT_OWNER and len(rx["ids"]) == 64, "rx owner")
        require(P + "shiftz" not in names and not any(n.startswith(P + "shift_amount_bit") for n in names),
                "no ShiftZ word and no amount-control products")
        b_ids, xa_ids = c.segments[P + "b"]["ids"], c.segments[P + "xa"]["ids"]
        require(all(c.wires[i]["kind"] == "direct" for i in b_ids + xa_ids), "B and XA are DIRECT")
        claims = [(cl["role"], cl["columns"]) for cl in c.claims
                  if cl["owner"] == SHIFT_OWNER and cl["role"].startswith(P)]
        expected = [(P + "X_sh", xa_ids)] + [(P + f"amount[{k}]", [b_ids[k]]) for k in range(6)]
        require(claims == expected, "XA plus six separate DIRECT B_k claims per cycle")
    require(sum(cl["owner"] == SHIFT_OWNER for cl in c.claims) == 7 * tile, "shift claim count")


def candidate_summary(tile=1):
    built = build_candidate(tile)
    c, em = built["circuit"], built["emitted"]
    direct, virtual = {}, {}
    for w in c.wires:
        if w["kind"] == "direct":
            key = dp._category(w["segment"])
            direct[key] = direct.get(key, 0) + 1
        elif w["kind"] == "virtual":
            key = f"{w['owner']}:{dp._category(w['segment'])}"
            virtual[key] = virtual.get(key, 0) + 1
    counts = em["counts"]
    per_cycle = {k: counts[k] / tile for k in ("f2_rows", "f128_rows", "f2_nnz", "f128_nnz")}
    per_cycle.update({f"{k}_columns": v / tile for k, v in counts["by_kind"].items()})
    primary = dp.build_candidate(tile)["emitted"]["counts"]
    like = {key: dict(primary=primary[key], onecycle=counts[key], delta=counts[key] - primary[key])
            for key in ("columns", "f2_rows", "f128_rows", "f128_members", "f2_nnz", "f128_nnz")}
    for kind in ("direct", "virtual", "public"):
        p, o = primary["by_kind"].get(kind, 0), counts["by_kind"].get(kind, 0)
        like[f"{kind}_columns"] = dict(primary=p, onecycle=o, delta=o - p, delta_per_microcycle=(o - p) / tile)
    return dict(version=VERSION, name=em["name"], tile=tile, counts=counts, per_micro_cycle=per_cycle,
                direct_by_category=dict(sorted(direct.items())), virtual_by_owner=dict(sorted(virtual.items())),
                rom_w_width=om.ROM_W_WIDTH, router_selector_width=om.ROUTER_WIDTH,
                liveness=c.liveness(), routes=route_tensor_summary(),
                like_for_like_primary=dict(per_instance=like,
                    note="same tile, PC64/phase3/status and physical64 shape; actual emitted counts of both builds. "
                         "Per-microcycle only: trace length V also changes (register shifts 1 instead of 6/5)."),
                expansion=om.expansion_comparison(), universal_shift=orr.metadata(),
                production_admission=False, native_parameters_selected=False, speed_claimed=False)


# --------------------------------------------------------------------------
# Owners and obligations
# --------------------------------------------------------------------------
def obligations(tile=1):
    status = "UNADMITTED: defining map executable here (micro_step/owner_check); proof reduction not implemented or priced"
    per = f"per micro-cycle (x{tile} per SIMD instance)"
    primary = {o["owner"]: o for o in dp.obligations(tile)}

    def reused(name, note):
        return dict(primary[name], status=status, candidate=VERSION,
                    candidate_note="primary owner semantics reused unchanged; separately unadmitted. " + note)

    return [
        dict(owner=CODE_OWNER, ports=["rom.* (primary roster minus stat/dyn)", "fetch"],
             width=om.ROM_W_WIDTH + 17, multiplicity=per, table_version=om.ROM_VERSION,
             defining_map="rom(j)=OnecycleMicroROM[fetch(j)]; table=onecycle_microcode.compile_instruction"
                          "(words[i],4i)[phase], 2^17 rows; only phase 0 is live, slots 1..7 all-zero and "
                          "forbidden by active*(1+live)=0; fetch=(PC/4)*8+phase only after the full 64-bit "
                          "PC alignment/range test",
             address_reading="5 nibble one-hot factors read 20 bits; readings 0..16 = FETCH, 17..19 MUST be zero",
             committed_sources=["code one-hot address components"],
             extra_claims="Router selector columns q_kind (universal Q), q_st, q_ld are read values of the SAME "
                          "lookup; no q_amt column exists. Q(tau,eta) is one universal-shift terminal claim",
             degree="Shout read-value sumcheck plus component product virtualization (T73 to fix)",
             closure="T77/T78: one-hot validity, Shout reduction of every W field and Router selector claim",
             status=status),
        dict(owner="register_twist", ports=["rv1", "rv2", "wv", "ra1", "ra2", "wa"], multiplicity=per,
             defining_map="K=64 physical cells retained for like-for-like comparison: 0..31 guest; 32 (TEMP) and "
                          "33..63 are never addressed by any onecycle ROM row (halted rows read x10); "
                          "rv_k(j)=Val(ra_k(j), j) read before the single write wa(j) <- wv(j); Val from committed "
                          "increments and one-hot address histories with public M0 (x2=0x2000, x10=0x1000)",
             committed_sources=["three semantic register address families plus fourth FREE-BUT-EXACTLY-ONE-HOT "
                                "bookkeeping family", "register increments"],
             bookkeeping="no semantic reader; any one-hot physical address is allowed. Honest x0 is a producer "
                         "choice, not a fixed/public predicate",
             address_reading="RA_f[b]=sum_a bit(a,b mod3)*H_f[floor(b/3),a], b0..5, f=RA1/RA2/WA",
             aliasing="one read-before-write row per architectural instruction: rd=rs1=rs2 aliases are safe",
             degree="Twist read/write-checking (T73/T78)",
             closure="register ports are NOT free witnesses: only meaningful once Twist histories are proved",
             status=status),
        reused("ram_twist", "Increment equals the store Router output; word-index readings 61..63 must be zero."),
        dict(owner=SHIFT_OWNER, ports=["rx"], width=64, multiplicity=per,
             defining_map="rx(o,t)=sum_{h,s,i} R(o,h,s,i) Q(t,h) XA(t,i) prod_{k<6}(1+s_k+B_k(t)); "
                          "R=onecycle_router.tensor() (64x8x64x64, enumerated sparse); Q=onecycle ROM q_kind; "
                          "B=DIRECT operand word (register shift: original RV2; immediate shift: imm via use_imm=1, "
                          "low six bits = SHAMT); XA=DIRECT shift source (=RV1 on shift rows). W kinds are fully "
                          "sign-extended by the tensor; the CPU's SHIFTW sx32 is idempotent",
             random_point_identity="Y(r_t,r_o)=sum over Boolean t,h,s,i of eq(r_t,t) R(r_o,h,s,i) Q(t,h) XA(t,i) "
                                   "prod_k(1+s_k+B_k(t)); not a product of input MLEs at r_t",
             committed_sources=["DIRECT XA (c*.xa)", "DIRECT B bits 0..5 (c*.b[0..5]), six separate claims",
                                "Q via onecycle code Shout"],
             Boolean_extraction_premise="On Boolean cycle/kind/input vertices, every XA coordinate, every B_k "
                 "and every Q coordinate is a bit under the global bit-valued-source/extraction premise. "
                 "Q additionally equals the authenticated public zero-or-one-hot ROM selector. The chi product "
                 "is an exact amount indicator only for Boolean B[0..5]. Binding arbitrary field evaluations "
                 "alone does not establish these premises; final source extraction and Shout must discharge them. "
                 "Random-point evaluations are general F128 elements and are not required to be bits",
             degree="cycle:9 (eq, Q, XA, six B factors), kind:2 (3 vars), amount:2 (6 vars), input:2 (6 vars); "
                    "nu+15 rounds",
             terminal_claims=["Q(tau,eta) via onecycle code Shout", "XA(tau,iota) via DIRECT G",
                              "B_k(tau), k=0..5: six independent evaluations via DIRECT G (same tau/copy/context)"],
             codec="degree9: c0,c2..c9 with c1=running+sum(c2..c9); degree2: c0,c2. GHASH F128 only",
             error="(9nu+30)/2^128 per run: single algebraic round bound, NOT 128-bit whole-protocol security",
             halted_rows="dummy ROM0 may be a shift: Y is defined and may be nonzero; architectural use only "
                         "through the normal-mode n*mode SHIFT/SHIFTW guard",
             retired=["q_amt column and its Shout terminal", "stat/dyn ROM fields", "6 amount-control products",
                      "64 DIRECT ShiftZ bits", "6/5-phase register-shift expansion and TEMP traffic"],
             closure="claim on rx from Virtual Spartan; leaves DIRECT XA, six DIRECT B_k and one Shout Q claim. "
                     "Reduction, codec, transcript slot, error/work ledger and bounded kernel unimplemented",
             status=status),
        reused("store_router", "Its q_st claim goes to onecycle_code_shout."),
        reused("load_router", "Its q_ld claim goes to onecycle_code_shout."),
        reused("next", "Final instance must already be halted stutter."),
        reused("boundary", "Unchanged initial/final status."),
        reused("statement", "Public output stays bound to original RV1."),
    ]


def route_tensor(name):
    if name == "universal_shift":
        return list(orr.tensor())
    if name in ("store", "load"):
        return dp.route_tensor(name)
    raise ValueError(name)


def route_tensor_summary():
    return dict(universal_shift=orr.tensor_counts(),
                store=dict(entries=len(dp.route_tensor("store"))),
                load=dict(entries=len(dp.route_tensor("load"))))


# --------------------------------------------------------------------------
# Honest micro machine (adapter over the primary scalar micro_step)
# --------------------------------------------------------------------------
def _sx32(value):
    value &= (1 << 32) - 1
    return (value - (1 << 32) if value >> 31 else value) & MASK


def operand_b(fields, rv1, rv2):
    """Value of the DIRECT B select word under the authenticated ROM cases."""
    if fields["br_eq"]:
        return rv1 ^ rv2
    return fields["imm"] if fields["use_imm"] else rv2


def shift_source(fields, rv1):
    """Value of the DIRECT XA word: (1+br_eq)*RV1."""
    return 0 if fields["br_eq"] else rv1


class _HonestPrimaryView:
    """HONEST-GENERATION ADAPTER ONLY; never the degree-9 proof.

    Presents the single fetched onecycle row in primary format so the primary
    scalar micro_step supplies unchanged EEI/fault/next-state semantics. The
    static amount route (stat=1, q_amt=2^amount) is synthesized locally per
    row from the honest B value; it is not a table column and not committed.
    """

    def __init__(self, rom, address, amount):
        self._rom, self._address, self._amount = rom, address, amount

    def row(self, address):
        if address != self._address:
            raise AssertionError("adapter fetched at an unexpected micro address")
        new = self._rom.row(address)
        f = {n: (0 if n in om.REMOVED_ROM_FIELDS else new["fields"][n]) for n, _ in mc.ROM_W_FIELDS}
        q = {n: (0 if n in om.REMOVED_ROUTER_FIELDS else new["router"][n]) for n, _ in mc.ROUTER_FIELDS}
        if new["router"]["q_kind"]:
            f["stat"] = 1
            q["q_amt"] = 1 << self._amount
        return dict(new, fields=f, router=q)


def micro_step(rom, m):
    """Execute one onecycle micro-cycle; returns (record, next machine). Never mutates ``m``."""
    if not isinstance(rom, om.MicroROM):
        raise TypeError("onecycle micro_step requires onecycle_microcode.MicroROM")
    running = not m.halt
    aligned = m.pc & 3 == 0
    inrom = m.pc < om.ROM_BYTES          # full 64-bit PC tested before the bounded micro address
    active = running and aligned and inrom
    fetch = om.micro_address(m.pc, m.phase) if active else 0
    row = rom.row(fetch)
    if active and not row["live"]:
        raise ValueError("fetching an unused onecycle slot is unsatisfiable (active*(1+live)=0)")
    f, q = row["fields"], row["router"]
    ra1 = 10 if m.halt else (f["ra1"] if active else 0)
    ra2 = f["ra2"] if active else 0
    rv1, rv2 = m.regs[ra1], m.regs[ra2]
    b, xa = operand_b(f, rv1, rv2), shift_source(f, rv1)
    kind = q["q_kind"].bit_length() - 1 if q["q_kind"] else None
    amount = None if kind is None else (b & 63) % orr.kind_width(kind)
    record, after = dp.micro_step(_HonestPrimaryView(rom, fetch, amount), m)

    P = record["ports"]
    if (P["fetch"], P["ra1"], P["ra2"], P["rv1"], P["rv2"]) != (fetch, ra1, ra2, rv1, rv2):
        raise AssertionError("honest adapter disagrees with the primary port derivation")
    y = orr.apply(q["q_kind"], b, xa)
    if kind is None:
        if y or P["rx"]:
            raise AssertionError("Q=0 rows must have Y=0")
    elif (P["rx"] if kind < 3 else _sx32(P["rx"])) != y:
        raise AssertionError("universal tensor disagrees with the static-route adapter")
    mode = mc.MODES[f["mode"].bit_length() - 1] if f["mode"] else None
    if record["side"]["normal"] and mode in ("SHIFT", "SHIFTW") and P["wv"] != y:
        raise AssertionError("shift result is written once and equals the fully extended Y")
    if after.regs[32:] != m.regs[32:]:
        raise AssertionError("onecycle never writes TEMP or reserved physical cells")

    ports = {f"rom.{n}": f[n] for n, _ in om.ROM_W_FIELDS}
    for name in PORT_NAMES:
        ports[name] = P[name]
    ports["rx"] = y
    side = dict(record["side"])
    side.update(router=dict(q), rom_version=om.ROM_VERSION, operand_b=b,
                universal_shift=dict(q_kind=q["q_kind"], xa=xa, b_low6=b & 63, y=y,
                                     adapter_static_amount=amount,
                                     adapter_note="honest-generation helper only; not the degree-9 proof"))
    return dict(state=record["state"], next=record["next"], ports=ports, side=side), after


def execute(words, memory=None, cycles=64, registers=None):
    rom = words if isinstance(words, om.MicroROM) else om.MicroROM(words)
    m = initial_machine(memory, registers)
    records = []
    for _ in range(cycles):
        record, m = micro_step(rom, m)
        records.append(record)
    return records, m


# --------------------------------------------------------------------------
# Witness generation and direct sparse checking
# --------------------------------------------------------------------------
def instance_inputs(c, records, public_output):
    for r in records:
        if set(r["ports"]) != {f"rom.{n}" for n, _ in om.ROM_W_FIELDS} | set(PORT_NAMES):
            raise ValueError("records must carry exactly the onecycle ports (no stat/dyn)")
    return dp.instance_inputs(c, records, public_output)


def instance_witness(c, records, public_output):
    return c.solve(instance_inputs(c, records, public_output))


next_closure = dp.next_closure
boundary = dp.boundary
public_output_of = dp._public_output


def check_trace(records, tile=1, public_output=None):
    if not records or len(records) % tile:
        raise ValueError("trace length must be a positive multiple of the tile")
    built = build_candidate(tile)
    c, em = built["circuit"], built["emitted"]
    if public_output is None:
        public_output = public_output_of(records)
    report = dict(version=VERSION, tile=tile, instances=len(records) // tile, public_output=public_output,
                  f2_failures={}, f128_failures={})
    for j in range(0, len(records), tile):
        z = instance_witness(c, records[j:j + tile], public_output)
        bad2, bad128 = cc.check_f2(em, z), cc.check_f128(em, z)
        if bad2:
            report["f2_failures"][j // tile] = [em["f2"][i]["label"] for i in bad2]
        if bad128:
            report["f128_failures"][j // tile] = [em["f128"][i]["labels"] for i in bad128]
    report["next_failures"] = next_closure(records, tile)
    report["boundary_failures"] = boundary(records, tile)
    report["rows_ok"] = not report["f2_failures"] and not report["f128_failures"]
    return report


# --------------------------------------------------------------------------
# Executable owner maps (Boolean semantics; no random-point proofs)
# --------------------------------------------------------------------------
REGISTER_FACTORS, RAM_FACTORS, CODE_FACTORS = (3, 3), (4,) * 16, (4,) * 5


def _onehot(value, widths):
    groups = []
    for w in widths:
        g = [0] * (1 << w)
        g[value & ((1 << w) - 1)] = 1
        groups.append(g)
        value >>= w
    if value:
        raise ValueError("value exceeds the factor capacity")
    return groups


def linear_address(groups, widths):
    """Component bit reading r[c,b]=XOR_{a: bit(a,b)=1} H[c,a] (little-endian), exact one-hot required."""
    if len(groups) != len(widths):
        raise ValueError("factor count")
    result, offset = 0, 0
    for group, width in zip(groups, widths):
        if len(group) != 1 << width or any(type(x) is not int or x not in (0, 1) for x in group):
            raise ValueError("Boolean factor shape")
        if sum(group) != 1:
            raise ValueError("exact one-hot factor required (parity alone cannot authenticate an address)")
        for bit in range(width):
            value = 0
            for coordinate, h in enumerate(group):
                if (coordinate >> bit) & 1:
                    value ^= h
            result |= value << (offset + bit)
        offset += width
    return result


def onehot_sources(records, bookkeeping=0):
    """Honest committed one-hot address components (producer choices explicit).

    RAM reads a full 64-bit WORD index from 16 nibble factors (high readings
    61..63 zero); code reads 20 bits from 5 nibbles (17..19 zero); registers
    use two 3-bit factors. The fourth register family is free-but-one-hot:
    ``bookkeeping`` is the honest producer's choice (x0 by default).
    """
    out = []
    for r in records:
        P = r["ports"]
        out.append(dict(register=dict(ra1=_onehot(P["ra1"], REGISTER_FACTORS), ra2=_onehot(P["ra2"], REGISTER_FACTORS),
                                      wa=_onehot(P["wa"], REGISTER_FACTORS),
                                      bookkeeping=_onehot(bookkeeping, REGISTER_FACTORS)),
                        ram=_onehot(P["ramaddr"], RAM_FACTORS), code=_onehot(P["fetch"], CODE_FACTORS)))
    return out


def address_ports(onehot):
    """Boolean owner reading AND the mandatory high-zero predicates (not free)."""
    ram = linear_address(onehot["ram"], RAM_FACTORS)
    code = linear_address(onehot["code"], CODE_FACTORS)
    if ram >> 61:
        raise ValueError("RAM word-index readings 61..63 must be zero")
    if code >> 17:
        raise ValueError("code-index readings 17..19 must be zero")
    regs = {name: linear_address(onehot["register"][name], REGISTER_FACTORS) for name in ("ra1", "ra2", "wa")}
    linear_address(onehot["register"]["bookkeeping"], REGISTER_FACTORS)  # exactly one-hot, otherwise free
    return dict(ramaddr=ram, fetch=code, **regs)


def register_history(records, registers=None):
    """Replay the physical64 register file: reads before the single write, Twist increments."""
    regs = list(initial_machine(None, registers).regs)
    bad, increments = [], []
    for j, r in enumerate(records):
        P = r["ports"]
        if max(P["ra1"], P["ra2"], P["wa"]) >= om.GUEST_REGS:
            bad.append((j, "TEMP/reserved physical cell addressed"))
        if P["rv1"] != regs[P["ra1"]] or P["rv2"] != regs[P["ra2"]]:
            bad.append((j, "register read does not match history"))
        increments.append(P["wv"] ^ regs[P["wa"]])
        regs[P["wa"]] = P["wv"]
        if regs[0]:
            bad.append((j, "x0 changed"))
        if r["state"]["halt"] and P["ra1"] != 10:
            bad.append((j, "halted row must read x10"))
    return dict(violations=bad, increments=increments, final=regs)


def ram_history(records, memory=None):
    """Replay RAM: aligned-word reads, full-byte EA, gated store increments, high-zero word index."""
    mem = {k: v for k, v in dict(memory or {}).items() if v}
    bad, increments = [], []
    for j, r in enumerate(records):
        P, s = r["ports"], r["side"]
        if P["ramaddr"] >> 61:
            bad.append((j, "word-index readings 61..63 nonzero"))
        if P["ramrv"] != mem.get(P["ramaddr"], 0):
            bad.append((j, "RAM read does not match history"))
        if s["memory_access"]:
            ea = (P["rv1"] + P["rom.imm"]) & MASK
            if P["ramaddr"] != ea >> 3 or s["offset"] != ea & 7:
                bad.append((j, "RAM word index/offset is not the full 64-bit byte EA"))
        xm, xs = (P["ramrv"], P["rv2"]) if s["memory_access"] else (0, 0)
        inc = s["inc"]
        if inc != dp.apply_store_router(xm, xs, s["router"]["q_st"], s["offset"]):
            bad.append((j, "increment is not the store Router output"))
        if inc and not (s["memory_access"] and P["rom.store"]):
            bad.append((j, "nonzero increment outside a normal store"))
        increments.append(inc)
        if inc:
            new = P["ramrv"] ^ inc
            if new:
                mem[P["ramaddr"]] = new
            else:
                mem.pop(P["ramaddr"], None)
    return dict(violations=bad, increments=increments, final=mem)


def code_reads(records, rom):
    """Code Shout: every ROM field and Router selector equals the onecycle table row at FETCH."""
    bad = []
    for j, r in enumerate(records):
        st, P = r["state"], r["ports"]
        active = not st["halt"] and st["pc"] & 3 == 0 and st["pc"] < om.ROM_BYTES
        expected = om.micro_address(st["pc"], st["ph"]) if active else 0
        if P["fetch"] != expected or P["fetch"] >> 17:
            bad.append((j, "fetch is not the range-first micro address"))
            continue
        row = rom.row(P["fetch"])
        if any(P[f"rom.{n}"] != row["fields"][n] for n, _ in om.ROM_W_FIELDS):
            bad.append((j, "ROM field differs from the onecycle table"))
        if r["side"]["router"] != row["router"]:
            bad.append((j, "Router selector differs from the onecycle table"))
        if active and not row["live"]:
            bad.append((j, "unused slot fetched"))
    return bad


def shift_owner_check(records):
    """rx equals the universal Y(Q, B, XA) on every row (including halted/faulted dummy rows)."""
    bad = []
    for j, r in enumerate(records):
        P = r["ports"]
        f = {n: P[f"rom.{n}"] for n, _ in om.ROM_W_FIELDS}
        b, xa = operand_b(f, P["rv1"], P["rv2"]), shift_source(f, P["rv1"])
        if P["rx"] != orr.apply(r["side"]["router"]["q_kind"], b, xa):
            bad.append(j)
    return bad


def load_owner_check(records):
    bad = []
    for j, r in enumerate(records):
        P, s = r["ports"], r["side"]
        xm = P["ramrv"] if s["memory_access"] else 0
        if P["ly"] != dp.apply_load_router(xm, s["router"]["q_ld"], s["offset"]):
            bad.append(j)
    return bad


def owner_check(records, rom, memory=None, registers=None):
    """All executable Boolean owner maps for one honest trace (no random-point proof)."""
    reading = []
    for j, (r, oh) in enumerate(zip(records, onehot_sources(records))):
        ports = address_ports(oh)
        if any(ports[k] != r["ports"][k] for k in ports):
            reading.append(j)
    reg, ram = register_history(records, registers), ram_history(records, memory)
    report = dict(register=reg["violations"], ram=ram["violations"], code=code_reads(records, rom),
                  universal_shift=shift_owner_check(records), load=load_owner_check(records),
                  address_readings=reading)
    report["ok"] = not any(report.values())
    return report


def shift_cycles(records):
    """Per-cycle (Q, B, XA) inputs of the universal owner, for onecycle_router.reference_prove."""
    out = []
    for r in records:
        u = r["side"]["universal_shift"]
        out.append(dict(q=u["q_kind"], b=r["side"]["operand_b"], xa=u["xa"]))
    return out
