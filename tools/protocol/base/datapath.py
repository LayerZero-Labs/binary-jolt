"""T72 packed RV64I micro-cycle datapath candidate (builder generator).

Builder module (T72). It imports only circuit.py
and microcode.py (never the independent oracle or v1). It emits a CANDIDATE:
no security profile, native geometry, admission or measured speed is claimed.

Public API
----------
build_candidate(tile)      -> dict(circuit=Circuit, emitted=dict, tile, ports, obligations)
                              tile=1 (one micro-cycle per SIMD instance) or 4.
candidate_summary(tile)    -> inspectable counts: per-instance and per-micro-cycle
                              columns by kind/owner/category, rows, nnz, liveness.
obligations(tile)          -> list of virtual-port / Router / Next / boundary
                              proof obligations (all status "unadmitted").
route_tensor(name)         -> sorted sparse public Router entries; name in
                              {"shift", "store", "load"}; route_tensor_summary().
shift_sources / store_sources / load_sources -> R(o, ., h[, a]) as source tuples.
initial_machine(memory, registers) / micro_step(rom, machine) / execute(words, ...)
                           -> reference micro machine (owner semantics of every
                              virtual port) producing per-cycle records.
instance_inputs(circuit, records, public_output) / instance_witness(...)
                           -> {column: bit} inputs / full z for one instance.
check_trace(records, tile, public_output) -> dict report: sparse F2/F128 row
                              failures per instance (evaluated directly from the
                              emitted rows), Next closure and boundary results.
next_closure(records, tile) / boundary(records, tile) -> lists of violations.

Ownership classes: const (column 0), public (public.output), direct (committed
state-in, copies and auxiliaries), virtual (owner argument named in ``owner``),
derived (linear forms: no column). Every virtual port's defining map and
required closure is listed by ``obligations``; none is discharged here.
"""
from dataclasses import dataclass, field

try:
    from . import circuit as cc
    from . import microcode as mc
except ImportError:  # flat import, as the parent's tests run inside this directory
    import circuit as cc
    import microcode as mc

Word, xor, zeros, const, zext, sext = cc.Word, cc.xor, cc.zeros, cc.const, cc.zext, cc.sext
ONE_F, ZERO = cc.ONE_F, cc.ZERO
MASK = mc.MASK
TILES = (1, 4)

STATE = (("pc", 64), ("ph", 3), ("halt", 1), ("cause", 4))
PORTS = (  # per micro-cycle virtual ports besides the ROM fields: name, width, owner
    ("fetch", 17, "code_shout"),
    ("rv1", 64, "register_twist"), ("rv2", 64, "register_twist"), ("wv", 64, "register_twist"),
    ("ra1", 6, "register_twist"), ("ra2", 6, "register_twist"), ("wa", 6, "register_twist"),
    ("ramrv", 64, "ram_twist"), ("ramaddr", 61, "ram_twist"),
    ("rx", 64, "shift_router"), ("ly", 64, "load_router"))
INITIAL_STATE = dict(pc=0, ph=0, halt=0, cause=0)
FINAL_STATUS = dict(halt=1, cause=3)


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------
def _state(c, prefix, kind, owner):
    return {name: c.word(f"{prefix}.{name}", width, kind, owner) for name, width in STATE}


def build_cycle(c, tag, st, nx, pubout, *, onecycle_shift=False):
    """Emit one micro-cycle; the default remains the reviewed612-bit primary.

    The explicit experimental seam only supports the additive degree9 shift
    owner. Its distinct ROM/owner maps, tensor and refinement live in the new
    onecycle modules; enabling this seam alone is not an admitted candidate.
    """
    def P(name):
        return f"{tag}{name}"

    def prod(a, b, name, offset=ZERO):
        return c.prod(a, b, P(name), offset)

    code_owner="onecycle_code_shout" if onecycle_shift else "code_shout"
    shift_owner="universal_shift_router" if onecycle_shift else "shift_router"
    rom = {name: c.word(P(f"rom.{name}"), width, "virtual", code_owner)
           for name, width in mc.ROM_W_FIELDS if not onecycle_shift or name not in ("stat","dyn")}
    port = {name: c.word(P(name), width, "virtual", shift_owner if name=="rx" else code_owner if name=="fetch" else owner)
            for name, width, owner in PORTS}

    def bit(name):
        return rom[name][0]

    pc, ph, cause = st["pc"], st["ph"], st["cause"]
    halt = st["halt"][0]
    running = xor(1, halt)
    rv1, rv2, wv = port["rv1"], port["rv2"], port["wv"]

    # 1. On EQ modes use A=0, B=R1 XOR R2, sub=1; the same carry chain
    #    then computes Eq64 as c64. All controls are authenticated ROM fields.
    #    No EQ mode activates the shift Router, so its existing direct XA copy
    #    can serve this selected operand. Public output binds original RV1.
    eq_mode=bit("br_eq")
    xa = c.define(P("xa"), xor(1,eq_mode), rv1)
    b = c.select(P("b"), [(eq_mode,rv1^rv2), (bit("use_imm"),rom["imm"]),
                         (xor(1,eq_mode,bit("use_imm")),rv2)])
    sub, sgn = xor(bit("sub"),eq_mode), bit("sgn")

    # 2. One shared 64-bit adder/subtractor: b' = b + sub, c0 = sub,
    #    (a_i + c_i)(b'_i + c_i) = c_{i+1} + c_i. Signed comparison flips bit 63
    #    of BOTH operands inside the carry chain only (a <s b iff a^2^63 <u b^2^63);
    #    the flips cancel in the sum bit 63, so no extra product is needed.
    carry = [sub]
    for i in range(64):
        ai, bi = xa[i], xor(b[i], sub)
        if i == 63:
            ai, bi = xor(ai, sgn), xor(bi, sgn)
        carry.append(prod(xor(ai, carry[i]), xor(bi, carry[i]), f"carry[{i + 1}]", carry[i]))
    s = Word(xor(xa[i], b[i], sub, carry[i]) for i in range(64))
    # Router offset claims require direct source coordinates, not arbitrary
    # affine expressions. Keep and price exactly these three bit copies.
    offset=c.define(P("offset"),ONE_F,s[:3])
    lt = xor(1, carry[64])  # meaningful when sub=1: no final borrow-free carry

    # 3. Shared AND word; OR = a+b+and, XOR = a+b are derived.
    andw = Word(prod(xa[i], b[i], f"and[{i}]") for i in range(64))

    # 4. In EQ mode c_i*(1+B_i+c_i)=c_next+c_i and c_i^2=c_i,
    #    hence c_next=(1+B_i)c_i; c0=1 gives c64=product(1+R1_i+R2_i).
    eq = carry[64]

    # 5. Fetch and exact fault priority:
    #    halted; PC misaligned (0); out of ROM (1); static trap: illegal (2),
    #    EBREAK (3), ECALL (8); load/store misaligned (4/6); taken target
    #    misaligned (0); normal.
    aligned = prod(xor(1, pc[0]), xor(1, pc[1]), "pc_aligned")
    run_al = prod(running, aligned, "running_aligned")
    inrom = xor(1, pc[16])
    for i in range(17, 64):
        inrom = prod(inrom, xor(1, pc[i]), f"inrom_prefix[{i}]")
    active = prod(run_al, inrom, "active")
    f_rom = xor(run_al, active)
    f_static = prod(active, bit("strap"), "static_trap")
    x = xor(active, f_static)  # active and statically legal non-trapping
    f_eb = prod(active, bit("ebreak"), "ebreak_fires")
    mis = [prod(bit(f"m{k + 1}"), s[k], f"mem_misaligned[{k}]") for k in range(3)]
    ok01 = prod(xor(1, mis[0]), xor(1, mis[1]), "mem_aligned01")
    ok = prod(ok01, xor(1, mis[2]), "mem_aligned")
    f_mem = prod(x, xor(1, ok), "mem_fault")
    f_mem_store = prod(f_mem, bit("store"), "mem_fault_store")
    ctl = xor(bit("jump"), bit("br_inv"),
              prod(bit("br_eq"), eq, "branch_eq"), prod(bit("br_lt"), lt, "branch_lt"))
    xc = prod(x, ctl, "control")
    tmis = xor(bit("tmis"), prod(bit("jalr"), s[1], "jalr_target_bit1"))
    f_tgt = prod(xc, tmis, "target_fault")
    n = xor(x, f_mem, f_tgt)                 # normal (effects commit this micro-cycle)
    nl = prod(n, bit("last"), "retire")      # normal final phase
    advance = xor(n, nl)                     # normal interior phase
    g_ctl = xor(xc, f_tgt)                   # normal control transfer
    g_jalr = prod(g_ctl, bit("jalr"), "retire_jalr")
    g_mem = prod(n, bit("mem"), "memory_access")
    gm = [prod(n, rom["mode"][k], f"mode_guard.{name}") for k, name in enumerate(mc.MODES)]
    we = xor(*gm)                            # ROM mode flags are zero unless writing
    trap = xor(running, active, f_static, f_mem, f_tgt)

    # 6. Next state (PC, phase, halt, cause). Guards are exclusive bits whose
    #    sum is 1: hold = 1+nl, sequential = nl+g_ctl, static = g_ctl+g_jalr, jalr.
    pcn, phn, cn, hn = nx["pc"], nx["ph"], nx["cause"], nx["halt"]
    c.require(xor(1, nl), pcn ^ pc, zeros(64), P("next.pc.hold"))
    c.require(xor(nl, g_ctl), pcn ^ zext(rom["pc4"], 64), zeros(64), P("next.pc.sequential"))
    c.require(xor(g_ctl, g_jalr), pcn ^ rom["target"], zeros(64), P("next.pc.static_target"))
    c.require(g_jalr, pcn ^ (const(0, 1) + s[1:]), zeros(64), P("next.pc.jalr_target"))
    c.require(advance, rom["nphase"], phn, P("next.phase"))
    c.require(ONE_F, Word([xor(halt, trap)]), hn, P("next.halt"))
    scause = c.define(P("static_cause"), active, rom["scause"])
    cause_next = Word([xor(cause[0], f_rom, scause[0]), xor(cause[1], scause[1], f_mem_store),
                       xor(cause[2], scause[2], f_mem), xor(cause[3], scause[3])])
    c.require(ONE_F, cause_next, cn, P("next.cause"))
    c.require(running, cause, zeros(4), P("state.running_cause_zero"))

    # 7. Register/fetch ports (packed address products; no per-bit muxes).
    ra1_expected = Word(xor(port["ra1"][k], halt if (10 >> k) & 1 else 0) for k in range(6))
    c.require(active, rom["ra1"], ra1_expected, P("reg.ra1"))       # halted rows read x10
    c.require(active, rom["ra2"], port["ra2"], P("reg.ra2"))
    # Micro-ROM index = (pc>>2)*8 + phase: phase bits low, PC[2:16] high.
    c.require(active, ph + pc[2:16], port["fetch"], P("fetch.address"))
    c.require(active, Word([xor(1, bit("live"))]), zeros(1), P("fetch.live_slot"))
    c.require(we, rom["wd"], port["wa"], P("reg.wa"))
    c.require(xor(1, we), wv, zeros(64), P("reg.wv_zero_without_write"))

    # 8. Shift: c = stat + sum_k dyn_k * rv2_k (6 aux products). Unconditional
    #    c*(RX + XA) = ShiftZ + XA; the result-mode row then guards ShiftZ.
    if onecycle_shift:
        shiftz=port["rx"]  # degree9 owner supplies the full shift; no hidden CPU product
    else:
        cbit = xor(bit("stat"), *[prod(rom["dyn"][k], rv2[k], f"shift_amount_bit[{k}]")
                                 for k in range(6)])
        shiftz = c.define(P("shiftz"), cbit, port["rx"] ^ xa, xa)

    # 9. One guarded packed result equality per functional mode.
    results = dict(ADD=s, ADDW=sext(s, 32, 64), LT=zext(Word([lt]), 64), AND=andw,
                   OR=xa ^ b ^ andw, XOR=xa ^ b, IMM=rom["imm"], TARGET=rom["target"],
                   LINK=zext(rom["pc4"], 64), SHIFT=shiftz,
                   SHIFTW=sext(shiftz, 32, 64),  # unconditional sx32 of the final word
                   LOAD=port["ly"])
    for k, name in enumerate(mc.MODES):
        c.require(gm[k], wv ^ results[name], zeros(64), P(f"wv.mode.{name}"))

    # 10. RAM: word address and gated direct Router source copies.
    c.require(g_mem, s[3:], port["ramaddr"], P("ram.address"))
    xm = c.define(P("ram_old_copy"), g_mem, port["ramrv"])
    xs = c.define(P("store_source_copy"), g_mem, rv2)

    # 11. Public output: EBREAK rows and halted rows read x10 through port 1.
    c.require(xor(halt, f_eb), rv1 ^ pubout, zeros(64), P("public.output"))

    c.claim(shift_owner, P("X_sh"), xa, "direct shift source (alias of ALU operand A)")
    if onecycle_shift:
        for k in range(6):
            c.claim(shift_owner,P(f"amount[{k}]"),Word([b[k]]),"independent B_k(tau) evaluation; not one packed-word claim")
    c.claim("store_router", P("X_st.old"), xm, "direct copy of old RAM word, zero unless memory_access")
    c.claim("store_router", P("X_st.src"), xs, "direct copy of rs2, zero unless memory_access")
    c.claim("load_router", P("X_ld"), xm, "same direct old RAM copy")
    c.claim("store_router+load_router", P("offset"), offset, "a(j) = affine sum[0:3], three direct copies")
    return dict(rom=rom, port=port)


_CACHE = {}


def build_candidate(tile=1):
    if tile not in TILES:
        raise ValueError("candidates are tile=1 and tile=4")
    if tile in _CACHE:
        return _CACHE[tile]
    c = cc.Circuit(f"T72-packed-rv64i-micro-tile{tile}")
    pubout = c.word("public.output", 64, "public", "statement")
    states = [_state(c, "c0.state", "direct", "state")]
    for t in range(tile):
        if t + 1 < tile:
            nxt = _state(c, f"c{t + 1}.state", "direct", "state")
        else:
            nxt = _state(c, "next", "virtual", "next")
        build_cycle(c, f"c{t}.", states[t], nxt, pubout)
        states.append(nxt)
    for name, _ in STATE:
        c.claim("next+boundary", f"c0.state.{name}", states[0][name],
                "instance state-in read by the Next map and initial/final PITs")
    built = dict(circuit=c, emitted=c.emit(), tile=tile, obligations=obligations(tile))
    _CACHE[tile] = built
    return built


def _category(segment):
    if segment.startswith("c") and "." in segment and segment[1].isdigit():
        segment = segment.split(".", 1)[1]
    return segment.split("[")[0]


def candidate_summary(tile=1):
    built = build_candidate(tile)
    c, em = built["circuit"], built["emitted"]
    direct = {}
    for w in c.wires:
        if w["kind"] == "direct":
            key = _category(w["segment"])
            direct[key] = direct.get(key, 0) + 1
    virtual = {}
    for w in c.wires:
        if w["kind"] == "virtual":
            key = f"{w['owner']}:{_category(w['segment'])}"
            virtual[key] = virtual.get(key, 0) + 1
    counts = em["counts"]
    per_cycle = {k: counts[k] / tile for k in ("f2_rows", "f128_rows", "f2_nnz", "f128_nnz")}
    per_cycle.update({f"{k}_columns": v / tile for k, v in counts["by_kind"].items()})
    return dict(name=em["name"], tile=tile, counts=counts, per_micro_cycle=per_cycle,
                direct_by_category=dict(sorted(direct.items())),
                virtual_by_owner=dict(sorted(virtual.items())),
                rom_w_width=mc.ROM_W_WIDTH, liveness=c.liveness(),
                routes=route_tensor_summary())


# --------------------------------------------------------------------------
# Interfaces: every virtual port has one owner and an executable defining map.
# --------------------------------------------------------------------------
def obligations(tile=1):
    status = "UNADMITTED: defining map executable here (micro_step); proof reduction not implemented or priced"
    per = f"per micro-cycle (x{tile} per SIMD instance)"
    return [
        dict(owner="code_shout", ports=["rom.*", "fetch"], width=mc.ROM_W_WIDTH + 17, multiplicity=per,
             defining_map="rom(j) = MicroROM[fetch(j)]; fetch bits are the linear readings of the committed "
                          "one-hot code-address components; table = compile_instruction(words[i],4i)[phase], 2^17 rows",
             committed_sources=["code one-hot address components"],
             extra_claims="Router selector columns q_amt,q_kind,q_st,q_ld are read values of the SAME lookup",
             degree="Shout read-value sumcheck plus component product virtualization (T73 to fix)",
             closure="T77/T78: one-hot validity, Shout reduction of every W ROM field and Router selector claim",
             status=status),
        dict(owner="register_twist", ports=["rv1", "rv2", "wv", "ra1", "ra2", "wa"], multiplicity=per,
             defining_map="K=64 physical cells (0..31 guest, 32 TEMP, 33..63 reserved never addressed); "
                          "rv_k(j)=Val(ra_k(j), j); write wa(j) gets wv(j); Val from committed increments and "
                          "one-hot address histories with public M0 (x2=0x2000, x10=0x1000, all else 0)",
             committed_sources=["three semantic register address families plus fourth FREE-BUT-EXACTLY-ONE-HOT bookkeeping family", "register increments"],
             bookkeeping="no semantic reader; any one-hot physical address is allowed. Honest x0 is a producer choice, not a fixed/public predicate",
             address_reading="RA_f[b]=sum_a bit(a,b mod3)*H_f[floor(b/3),a], b0..5, f=RA1/RA2/WA; bit/component order little-endian; exact one-hot separately required",
             degree="Twist read/write-checking (T73/T78)",
             closure="register ports are NOT free witnesses: only meaningful once Twist histories are proved",
             status=status),
        dict(owner="ram_twist", ports=["ramrv", "ramaddr"], multiplicity=per,
             defining_map="ramrv(j)=RAM(ramaddr(j), j) before the write; write at the same word with "
                          "committed Inc(j); low3 byte-address bits are the direct offset; word index=full64 EA>>3",
             address_reading="16 one-hot nibble factors give full64 word-index readings: R[b]=sum_a bit(a,b mod4)*H[floor(b/4),a]. R[0..60]=RAMADDR; R[61..63]=0 are mandatory separately priced owner predicates",
             committed_sources=["RAM one-hot address components", "RAM Inc"],
             degree="Twist (T73/T78); full-address product virtualization degree depends on factorization",
             closure="Inc(j) must ALSO equal the store Router output (fresh Inc point claim)",
             status=status),
        dict(owner="shift_router", ports=["rx"], width=64, multiplicity=per,
             defining_map="rx(o,j)=sum_{u,h} XA(u,j)*q_amt(h_lo,j)*q_kind(h_hi,j)*R_sh(o,u,h), h=64*kind+amount",
             committed_sources=["direct XA (this file)", "q_amt/q_kind via code Shout"],
             degree="u:2 (6 vars), h_lo:2 (6 vars), h_hi:2 (3 vars), cycle:4 (eq*XA*q_amt*q_kind)",
             closure="claim from Virtual Spartan; leaves direct XA + two Shout selector claims",
             status=status),
        dict(owner="store_router", ports=["(Inc, committed by ram_twist, not in W)"], multiplicity=per,
             defining_map="Inc(o,j)=sum_{u,h} X(u,j)*q_st(h,j)*R_st(o,u,h,a(j)); X = XM||XS (128 sources); "
                          "a(j)=offset[0:3], three DIRECT copies of affine sum; XM/XS are zero unless memory_access, so Inc=0 on faults/halt/nonstores",
             committed_sources=["direct XM, XS, offset[0:3]", "q_st via code Shout", "Inc"],
             degree="u:2 (7 vars), h:2 (2 vars), cycle:6 (eq*X*q_st*R(3 offset MLEs))",
             closure="fresh Inc point from RAM Twist; leaves XM||XS, q_st, three offset-bit claims, Inc claim",
             status=status),
        dict(owner="load_router", ports=["ly"], width=64, multiplicity=per,
             defining_map="ly(o,j)=sum_{u,h} XM(u,j)*q_ld(h,j)*R_ld(o,u,h,a(j)); includes LB/LH/LW sign "
                          "fill from source 8a+8w-1 and LBU/LHU/LWU zero fill",
             committed_sources=["direct XM, offset[0:3]", "q_ld via code Shout"],
             degree="u:2 (6 vars), h:2 (3 vars, 7 used), cycle:6 (eq*XM*q_ld*R(3 offset MLEs))",
             closure="NEW Router instance NOT in Magnetar 5.4 (paper has shift and store only). Needs its own "
                     "review, error ledger, transcript slot and pricing; it inherits nothing from the store or "
                     "static-shift instances by name",
             status=status),
        dict(owner="next", ports=["next.pc", "next.ph", "next.halt", "next.cause"], width=72,
             multiplicity="one per SIMD instance",
             defining_map="next(o,j)=state_in(o,j+1) for j<J-1 and next(o,J-1)=state_in(o,J-1) "
                          "(final instance must already stutter)",
             committed_sources=["direct c0.state.*"],
             degree="instance-variable sumcheck with public shifted-eq weight, degree 2",
             closure="T77 Virtual Spartan next-MLE; intra-tile cycles chain by sharing direct columns",
             status=status),
        dict(owner="boundary", ports=["c0.state.* at j=0 and j=J-1"],
             defining_map="state_in(.,0)=(pc 0, phase 0, running, cause 0); "
                          "state_in(halt,J-1)=1 and state_in(cause,J-1)=3",
             committed_sources=["direct c0.state.*"], degree="local-bit PITs",
             closure="whole-VM statement; CPU rows alone are not a VM proof", status=status),
        dict(owner="statement", ports=["public.output"], width=64,
             defining_map="the same 64-bit public value in every instance; equals x10 at EBREAK and while halted",
             committed_sources=[], degree="public", closure="verifier-computed public column",
             status=status),
    ]


# --------------------------------------------------------------------------
# Public Router tensors R(o, u, h[, a]).
# --------------------------------------------------------------------------
def shift_sources(kind, amount, o):
    width = 64 if kind < 3 else 32
    if not 0 <= o < 64 or not 0 <= amount < 64 or o >= width or amount >= width:
        return ()
    op = kind % 3
    if op == 0:
        return (o - amount,) if o >= amount else ()
    if op == 1:
        return (o + amount,) if o + amount < width else ()
    return (min(o + amount, width - 1),)


def store_sources(h, a, o):
    """Sources 0..63 = old RAM word copy, 64..127 = store-source copy."""
    lo, w = 8 * a, 8 * mc.WIDTH_BYTES[mc.STORE_KINDS[h]]
    return (o, 64 + o - lo) if lo <= o < min(lo + w, 64) else ()


def load_sources(h, a, o):
    name = mc.LOAD_KINDS[h]
    w, base = 8 * mc.WIDTH_BYTES[name], 8 * a
    if o < w:
        u = base + o
    elif name in ("LB", "LH", "LW"):
        u = base + w - 1
    else:
        return ()
    return (u,) if u < 64 else ()


def route_tensor(name):
    out = []
    if name == "shift":
        for kind in range(6):
            for amount in range(64 if kind < 3 else 32):
                for o in range(64):
                    out += [(o, u, 64 * kind + amount) for u in shift_sources(kind, amount, o)]
    elif name == "store":
        for h in range(4):
            for a in range(8):
                for o in range(64):
                    out += [(o, u, h, a) for u in store_sources(h, a, o)]
    elif name == "load":
        for h in range(7):
            for a in range(8):
                for o in range(64):
                    out += [(o, u, h, a) for u in load_sources(h, a, o)]
    else:
        raise ValueError(name)
    return sorted(out)


def route_tensor_summary():
    return {name: dict(entries=len(route_tensor(name))) for name in ("shift", "store", "load")}


def _bits(value):
    return [(value >> i) & 1 for i in range(64)]


def apply_shift_router(xa, q_kind, q_amt):
    x, y = _bits(xa), 0
    for kind in range(6):
        if not (q_kind >> kind) & 1:
            continue
        for amount in range(64):
            if (q_amt >> amount) & 1:
                for o in range(64):
                    for u in shift_sources(kind, amount, o):
                        y ^= x[u] << o
    return y


def apply_store_router(xm, xs, q_st, a):
    x, y = _bits(xm) + _bits(xs), 0
    for h in range(4):
        if (q_st >> h) & 1:
            for o in range(64):
                for u in store_sources(h, a, o):
                    y ^= x[u] << o
    return y


def apply_load_router(xm, q_ld, a):
    x, y = _bits(xm), 0
    for h in range(7):
        if (q_ld >> h) & 1:
            for o in range(64):
                for u in load_sources(h, a, o):
                    y ^= x[u] << o
    return y


# --------------------------------------------------------------------------
# Reference micro machine: honest owner semantics of every port.
# --------------------------------------------------------------------------
def _sx(value, width):
    value &= (1 << width) - 1
    return (value - (1 << width) if value >> (width - 1) else value) & MASK


def _signed(value):
    return value - (1 << 64) if value >> 63 else value


@dataclass
class Machine:
    pc: int
    phase: int
    halt: bool
    cause: int
    regs: list = field(default_factory=lambda: [0] * mc.PHYS_REGS)
    mem: dict = field(default_factory=dict)  # 61-bit word index -> nonzero u64


def initial_machine(memory=None, registers=None):
    """EEI initial state. ``memory`` maps word index (byte address >> 3) to u64."""
    regs = [0] * mc.PHYS_REGS
    if registers is None:
        regs[2], regs[10] = 8192, 4096
    else:
        if len(registers) != 32 or registers[0] != 0:
            raise ValueError("32 guest registers with x0=0")
        regs[:32] = list(registers)
    mem = {k: v for k, v in dict(memory or {}).items() if v}
    return Machine(0, 0, False, 0, regs, mem)


def micro_step(rom, m):
    """Execute one micro-cycle; returns (record, next machine). Never mutates ``m``."""
    running = not m.halt
    aligned = m.pc & 3 == 0
    inrom = m.pc < mc.ROM_BYTES
    active = running and aligned and inrom
    fetch = mc.micro_address(m.pc, m.phase) if active else 0
    row = rom.row(fetch)
    f, q = row["fields"], row["router"]
    ra1 = 10 if m.halt else (f["ra1"] if active else 0)
    ra2 = f["ra2"] if active else 0
    rv1, rv2 = m.regs[ra1], m.regs[ra2]
    b = f["imm"] if f["use_imm"] else rv2
    s = (rv1 + (b ^ MASK if f["sub"] else b) + f["sub"]) & MASK
    x = active and not f["strap"]
    misaligned = bool((f["m1"] and s & 1) or (f["m2"] and s & 2) or (f["m3"] and s & 4))
    f_mem = x and misaligned
    lt = _signed(rv1) < _signed(b) if f["sgn"] else rv1 < b
    cond = bool((f["br_eq"] and rv1 == b) or (f["br_lt"] and lt)) ^ bool(f["br_inv"])
    ctl = bool(f["jump"]) or cond
    target = (s & ~1) & MASK if f["jalr"] else f["target"]
    f_tgt = x and ctl and bool(target & 3)
    normal = x and not f_mem and not f_tgt
    if m.halt:
        nxt = (m.pc, 0, True, m.cause)
    elif not normal:
        if not aligned or (f_tgt and not f_mem):
            cause = 0
        elif not inrom:
            cause = 1
        elif f["strap"]:
            cause = f["scause"]
        else:
            cause = 6 if f["store"] else 4
        nxt = (m.pc, 0, True, cause)
    elif not f["last"]:
        nxt = (m.pc, f["nphase"], False, 0)
    else:
        nxt = (target if ctl else f["pc4"], 0, False, 0)

    cbit = bool(f["stat"]) or any((f["dyn"] >> k) & 1 and (rv2 >> k) & 1 for k in range(6))
    rx = apply_shift_router(rv1, q["q_kind"], q["q_amt"])
    shiftz = rx if cbit else rv1
    g_mem = normal and bool(f["mem"])
    ramaddr = s >> 3 if g_mem else 0
    ramrv = m.mem.get(ramaddr, 0)
    xm, xs = (ramrv, rv2) if g_mem else (0, 0)
    offset = s & 7
    ly = apply_load_router(xm, q["q_ld"], offset)
    inc = apply_store_router(xm, xs, q["q_st"], offset)
    mode = mc.MODES[f["mode"].bit_length() - 1] if f["mode"] else None
    we = normal and mode is not None
    results = dict(ADD=s, ADDW=_sx(s, 32), LT=int(lt), AND=rv1 & b, OR=rv1 | b, XOR=rv1 ^ b,
                   IMM=f["imm"], TARGET=f["target"], LINK=f["pc4"], SHIFT=shiftz,
                   SHIFTW=_sx(shiftz, 32), LOAD=ly)
    wv = results[mode] if we else 0
    wa = f["wd"] if we else 0

    regs = list(m.regs)
    regs[wa] = wv
    mem = dict(m.mem)
    if inc:
        new = ramrv ^ inc
        if new:
            mem[ramaddr] = new
        else:
            mem.pop(ramaddr, None)
    after = Machine(nxt[0], nxt[1], nxt[2], nxt[3], regs, mem)
    ports = {f"rom.{k}": v for k, v in f.items()}
    ports.update(fetch=fetch, rv1=rv1, rv2=rv2, wv=wv, ra1=ra1, ra2=ra2, wa=wa,
                 ramrv=ramrv, ramaddr=ramaddr, rx=rx, ly=ly)
    record = dict(
        state=dict(pc=m.pc, ph=m.phase, halt=int(m.halt), cause=m.cause),
        next=dict(pc=after.pc, ph=after.phase, halt=int(after.halt), cause=after.cause),
        ports=ports,
        side=dict(micro_address=fetch, op=row["op"] if active else None, phase=m.phase,
                  live=running, normal=normal, retire=normal and bool(f["last"]),
                  trap=running and not normal, inc=inc, offset=offset, memory_access=g_mem,
                  router=dict(q), guest_after=tuple(regs[:32]), temp_after=regs[mc.TEMP]))
    return record, after


def execute(words, memory=None, cycles=64, registers=None):
    rom = words if isinstance(words, mc.MicroROM) else mc.MicroROM(words)
    m = initial_machine(memory, registers)
    records = []
    for _ in range(cycles):
        record, m = micro_step(rom, m)
        records.append(record)
    return records, m


# --------------------------------------------------------------------------
# Witness generation and direct sparse checking.
# --------------------------------------------------------------------------
def _public_output(records):
    for r in records:
        if r["state"]["halt"] or (r["side"]["op"] == "EBREAK" and r["ports"]["ra1"] == 10):
            return r["ports"]["rv1"]
    return 0


def instance_inputs(c, records, public_output):
    values = {"public.output": public_output}
    for t, r in enumerate(records):
        for name, v in r["ports"].items():
            values[f"c{t}.{name}"] = v
        for name, v in r["state"].items():
            values[f"c{t}.state.{name}"] = v
    for name, v in records[-1]["next"].items():
        values[f"next.{name}"] = v
    for t in range(1, len(records)):  # intra-tile chaining is column identity
        if records[t - 1]["next"] != records[t]["state"]:
            raise ValueError("records are not a consecutive micro trace")
    return c.inputs_from(values)


def instance_witness(c, records, public_output):
    return c.solve(instance_inputs(c, records, public_output))


def next_closure(records, tile=1):
    chunks = [records[i:i + tile] for i in range(0, len(records), tile)]
    bad = []
    for j, chunk in enumerate(chunks):
        successor = chunks[j + 1][0]["state"] if j + 1 < len(chunks) else chunk[0]["state"]
        if chunk[-1]["next"] != successor:
            bad.append(j)
    return bad


def boundary(records, tile=1):
    out = []
    if records[0]["state"] != INITIAL_STATE:
        out.append("initial state")
    last = records[len(records) - tile]["state"]
    if (last["halt"], last["cause"]) != (FINAL_STATUS["halt"], FINAL_STATUS["cause"]):
        out.append("final instance is not halted with cause 3")
    return out


def check_trace(records, tile=1, public_output=None):
    if not records or len(records) % tile:
        raise ValueError("trace length must be a positive multiple of the tile")
    built = build_candidate(tile)
    c, em = built["circuit"], built["emitted"]
    if public_output is None:
        public_output = _public_output(records)
    report = dict(tile=tile, instances=len(records) // tile, public_output=public_output,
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
