"""Magnetar packed one-cycle CPU circuit (T73 generator, RV64IMAC shape).

Derived from the reviewed T72 one-cycle candidate (tools/protocol/base), which this module
imports unchanged: the typed DAG/dual-field R1CS builder (circuit.py), the micro-ROM
(onecycle_microcode.py), the universal shift tensor (onecycle_router.py) and the store/load route
semantics (datapath.py). Only the per-cycle datapath differs. The Magnetar changes, each priced in
committed bits per cycle, are:

(A) Memory-checking addresses are bit-decomposed and DIRECT: register read/write addresses
    (ra1, ra2, wa: 6 bits each) and the RAM word index (LOG_RAM_WORDS bits) are committed columns,
    so BinaryTwist uses ra(k, j) = eq(k, addr(j)) with no one-hot components or collision checks.
(B) RAM is bounded: on a memory access, effective-address word-index bits at or above
    LOG_RAM_WORDS must be zero. An out-of-range access is unsatisfiable (no trap), as in classic
    Jolt's memory layout.
(C) The PC is 16 bits. The code image is 2^16 bytes, so every representable PC is in the image and
    T72's 47-product in-ROM prefix and its cause-1 trap disappear. A transfer whose target needs bit
    16 or above is unsatisfiable, as in classic Jolt's bytecode bound.
(D) The code fetch index is the linear form (ph, pc[2:16]) of committed state bits, read
    unconditionally: inactive cycles (halted or misaligned PC) fetch the public row at their own
    PC, and every semantic use of a ROM field is guarded by `active`/`normal` (or proved
    irrelevant) in the refinement argument.

RV64IMAC (specs/magnetar/rv64imac.md C1-C3): the code table has one row per byte PC (IALIGN = 16;
the Rust ROM compiler is normative for halfword rows, Q4), so
- the fetch index is pc[0:16] and no PC or target is ever misaligned: `pc_aligned`, the target fault
  (`jalr_target_bit1`, `target_fault`) and cause 0 are deleted and `tmis` is unread;
- `active` = running is the linear form 1 + halt, no longer a committed column (decision Q2): every
  BitZ row is the BitZ row with active := 1 + halt, pc_aligned := 1 and target_fault := 0;
- register fields and addresses are 6 bits (x32..x63 for the A sequences' virtual registers).
(E) No Router copies: the store Router reads the virtual RAM old word and rs2 directly, with the
    committed `memory_access` bit as an extra factor; the load Router reads the virtual RAM old word.
    Twist (RAM, registers) accepts these second read-value claims.

This is a T73 specification artifact, not a runtime. Nothing here is admitted.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

_V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "protocol", "base")
if _V2 not in sys.path:
    sys.path.insert(0, _V2)

import circuit as cc  # noqa: E402  (reviewed T72 builder, unchanged)
import datapath as dp  # noqa: E402
import microcode as mc  # noqa: E402
import onecycle_microcode as om  # noqa: E402
import onecycle_router as orr  # noqa: E402

Word, xor, zeros, const, zext, sext = cc.Word, cc.xor, cc.zeros, cc.const, cc.zext, cc.sext
ONE_F, ZERO = cc.ONE_F, cc.ZERO
MASK = mc.MASK
VERSION = "magnetar-rv64imac-cpu-proto"
PC_BITS = 16
assert om.ROM_BYTES == 1 << PC_BITS
DEFAULT_LOG_RAM_WORDS = 20
REG_BITS = 6
# the RV64IMAC protocol: the register file has 64 cells. Guest rows address x0..x31 (premise P5); the rows of the A
# micro-sequences also address the virtual registers x32..x63. ROM rows store ra1/ra2/wd in 6 bits.
ROM_FIELD_WIDTH = {"ra1": REG_BITS, "ra2": REG_BITS, "wd": REG_BITS}
# nphase: every live row is final. tmis (the RV64IMAC protocol): no target is misaligned with IALIGN = 16 (P3: every
# row of the RV64IMAC table has tmis = 0); it stays a T72 field and is authenticated by no claim.
ROM_UNREAD = ("nphase", "tmis")
# M-extension (specs/magnetar/rv64m.md M2): the W vector gains `mop` (16 bits, one-hot RV64M
# operation, bits 13..15 zero) after `target`: W bits 194..209, the z block virtual.rom3.
M_OPS = ("MUL", "MULH", "MULHSU", "MULHU", "MULW", "DIV", "DIVU", "REM", "REMU", "DIVW", "DIVUW",
         "REMW", "REMUW")
MOP_WIDTH = 16
ROM_W_FIELDS = tuple(om.ROM_W_FIELDS) + (("mop", MOP_WIDTH),)

STATE = (("pc", PC_BITS), ("halt", 1), ("cause", 4))
INITIAL_STATE = dict(pc=0, halt=0, cause=0)
FINAL_STATUS = dict(halt=1, cause=3)


def ports(log_ram_words):
    """Per-cycle input ports: name, width, kind, owner."""
    return (
        ("rv1", 64, "virtual", "register_twist"), ("rv2", 64, "virtual", "register_twist"),
        ("wv", 64, "virtual", "register_twist"),
        ("rx", 64, "virtual", "universal_shift_router"), ("ly", 64, "virtual", "load_router"))


def _state(c, prefix, kind, owner):
    return {name: c.word(f"{prefix}.{name}", width, kind, owner) for name, width in STATE}


def build_cycle(c, tag, st, nx, pubout, log_ram_words):
    if not 1 <= log_ram_words <= 61:
        raise ValueError("RAM word-index width")

    def P(name):
        return f"{tag}{name}"

    def prod(a, b, name, offset=ZERO):
        return c.prod(a, b, P(name), offset)

    # nphase is not read: every live one-cycle row is final (see onecycle.final_phase).
    rom = {name: c.word(P(f"rom.{name}"), ROM_FIELD_WIDTH.get(name, width), "virtual", "code_shout")
           for name, width in ROM_W_FIELDS if name not in ROM_UNREAD}
    port = {name: c.word(P(name), width, kind, owner)
            for name, width, kind, owner in ports(log_ram_words)}

    def bit(name):
        return rom[name][0]

    pc, cause = st["pc"], st["cause"]
    halt = st["halt"][0]
    running = xor(1, halt)
    rv1, rv2, wv = port["rv1"], port["rv2"], port["wv"]

    # 1-4. Operands, shared adder, AND word and Eq64 exactly as T72.
    eq_mode = bit("br_eq")
    xa = c.vdefine(P("xa"), xor(1, eq_mode), rv1, owner="dl.operands")
    b = c.vselect(P("b"), [(eq_mode, rv1 ^ rv2), (bit("use_imm"), rom["imm"]),
                           (xor(1, eq_mode, bit("use_imm")), rv2)], owner="dl.operands")
    sub, sgn = xor(bit("sub"), eq_mode), bit("sgn")
    carry = [sub]
    for i in range(64):
        ai, bi = xa[i], xor(b[i], sub)
        if i == 63:
            ai, bi = xor(ai, sgn), xor(bi, sgn)
        carry.append(prod(xor(ai, carry[i]), xor(bi, carry[i]), f"carry[{i + 1}]", carry[i]))
    s = Word(xor(xa[i], b[i], sub, carry[i]) for i in range(64))
    offset = c.define(P("offset"), ONE_F, s[:3])
    lt = xor(1, carry[64])
    andw = c.vprod_word(P("and"), xa, b, owner="dl.and")
    eq = carry[64]

    # 5. Fetch and fault priority. (C): no in-ROM prefix; every 16-bit PC is in the image.
    # RV64IMAC (IALIGN = 16, Q2): every running cycle is active; `active` is the linear form 1 + halt.
    active = running
    f_static = prod(active, bit("strap"), "static_trap")
    x = xor(active, f_static)
    f_eb = prod(active, bit("ebreak"), "ebreak_fires")
    mis = [prod(bit(f"m{k + 1}"), s[k], f"mem_misaligned[{k}]") for k in range(3)]
    ok01 = prod(xor(1, mis[0]), xor(1, mis[1]), "mem_aligned01")
    ok = prod(ok01, xor(1, mis[2]), "mem_aligned")
    f_mem = prod(x, xor(1, ok), "mem_fault")
    f_mem_store = prod(f_mem, bit("store"), "mem_fault_store")
    ctl = xor(bit("jump"), bit("br_inv"),
              prod(bit("br_eq"), eq, "branch_eq"), prod(bit("br_lt"), lt, "branch_lt"))
    xc = prod(x, ctl, "control")
    # the RV64IMAC protocol: no target fault (JAL/branch targets are even, JALR clears bit 0; rv64imac.md C1).
    n = xor(x, f_mem)
    nl = prod(n, bit("last"), "retire")
    g_ctl = xc
    g_jalr = prod(g_ctl, bit("jalr"), "retire_jalr")
    g_mem = prod(n, bit("mem"), "memory_access")
    # M-extension (M3 items 2, 3): column 12 of mode_guard is g_m = n * (XOR of the 13 mop bits), and
    # we also reads mop. g_m = 1 exactly on a normal cycle of an M instruction with rd != x0.
    m_any = xor(*rom["mop"][:len(M_OPS)])
    gm = c.vdefine(P("mode_guard"), n, rom["mode"] + Word([m_any]), owner="dl.control")
    we = prod(n, xor(*rom["mode"], m_any), "we")
    trap = xor(f_static, f_mem)

    # 6. Next state. (C): the next PC has PC_BITS bits; a taken target, sequential successor or
    # JALR target with a nonzero bit at or above PC_BITS is unsatisfiable.
    pcn, cn, hn = nx["pc"], nx["cause"], nx["halt"]
    c.require(xor(1, nl), pcn ^ pc, zeros(PC_BITS), P("next.pc.hold"))
    c.require(xor(nl, g_ctl), pcn ^ rom["pc4"][:PC_BITS], zeros(PC_BITS), P("next.pc.sequential"))
    c.require(xor(nl, g_ctl), rom["pc4"][PC_BITS:], zeros(len(rom["pc4"]) - PC_BITS),
              P("next.pc.sequential_bound"))
    c.require(xor(g_ctl, g_jalr), pcn ^ rom["target"][:PC_BITS], zeros(PC_BITS),
              P("next.pc.static_target"))
    c.require(xor(g_ctl, g_jalr), rom["target"][PC_BITS:], zeros(64 - PC_BITS),
              P("next.pc.static_target_bound"))
    c.require(g_jalr, pcn ^ (const(0, 1) + s[1:PC_BITS]), zeros(PC_BITS), P("next.pc.jalr_target"))
    c.require(g_jalr, s[PC_BITS:], zeros(64 - PC_BITS), P("next.pc.jalr_target_bound"))
    # One-cycle ROM: every live row is a final phase, so a normal cycle never advances a phase.
    c.require(n, Word([xor(1, bit("last"))]), zeros(1), P("onecycle.final_phase"))
    c.require(ONE_F, Word([xor(halt, trap)]), hn, P("next.halt"))
    scause = c.vdefine(P("static_cause"), active, rom["scause"], owner="dl.control")
    cause_next = Word([xor(cause[0], scause[0]), xor(cause[1], scause[1], f_mem_store),
                       xor(cause[2], scause[2], f_mem), xor(cause[3], scause[3])])
    c.require(ONE_F, cause_next, cn, P("next.cause"))
    c.require(running, cause, zeros(4), P("state.running_cause_zero"))

    # 7. Register ports (the base protocol: virtual-defined addresses, equal to the honest ports on every cycle:
    #    active cycles read the row's fields, halted cycles read x10 on port 1, writes use we).
    ra1 = c.vdefine(P("ra1"), active, rom["ra1"], Word(halt if (10 >> k) & 1 else ZERO for k in range(REG_BITS)),
                    owner="dl.addresses")
    ra2 = c.vdefine(P("ra2"), active, rom["ra2"], owner="dl.addresses")
    c.require(active, Word([xor(1, bit("live"))]), zeros(1), P("fetch.live_slot"))
    wa = c.vdefine(P("wa"), we, rom["wd"], owner="dl.addresses")
    c.require(xor(1, we), wv, zeros(64), P("reg.wv_zero_without_write"))
    port = dict(port, ra1=ra1, ra2=ra2, wa=wa)

    # 8-9. One-cycle universal shift result and guarded packed result equalities.
    shiftz = port["rx"]
    results = dict(ADD=s, ADDW=sext(s, 32, 64), LT=zext(Word([lt]), 64), AND=andw,
                   OR=xa ^ b ^ andw, XOR=xa ^ b, IMM=rom["imm"], TARGET=rom["target"],
                   LINK=zext(rom["pc4"], 64), SHIFT=shiftz, SHIFTW=sext(shiftz, 32, 64),
                   LOAD=port["ly"])
    for k, name in enumerate(mc.MODES):
        c.require(gm[k], wv ^ results[name], zeros(64), P(f"wv.mode.{name}"))
    # M-extension (M3 items 4, 5): no CPU result for M (the M table binds wv); the coverage port mcov
    # (owner m_coverage) and the F2 row m.cover: g_m (1 + mcov) = 0.
    mcov = c.word(P("mcov"), 1, "virtual", "m_coverage")
    g_m = gm[len(mc.MODES)]
    c.f2.append((g_m, xor(1, mcov[0]), ZERO, "m.cover"))

    # 10. RAM word index ((A), (B)): direct, zero without an access, bounded.
    port["ramaddr"] = c.vdefine(P("ramaddr"), g_mem, s[3:3 + log_ram_words], owner="dl.addresses")
    c.require(g_mem, s[3 + log_ram_words:], zeros(61 - log_ram_words), P("ram.address_bound"))

    # 11. Public output: EBREAK rows and halted rows read x10 through port 1.
    c.require(xor(halt, f_eb), rv1 ^ pubout, zeros(64), P("public.output"))

    # External readers of direct columns. (E): Routers read virtual words, so only the shift
    # source, amount bits, offset bits and the memory-access gate are claimed here.
    c.claim("universal_shift_router", P("X_sh"), xa, "direct shift source (alias of ALU operand A)")
    for k in range(6):
        c.claim("universal_shift_router", P(f"amount[{k}]"), Word([b[k]]),
                "independent B_k evaluation")
    c.claim("store_router+load_router", P("offset"), offset, "a(j) = sum[0:3], three direct copies")
    c.claim("store_router", P("memory_access"), Word([g_mem]),
            "gate of the store routing identity; Inc is zero without a normal access")
    for name in ("ra1", "ra2", "wa"):
        c.claim("register_twist", P(f"address.{name}"), port[name], "bit-decomposed register address")
    c.claim("ram_twist", P("address"), port["ramaddr"], "bit-decomposed bounded RAM word index")
    c.claim("code_shout", P("fetch.pc"), pc[0:PC_BITS], "fetch index PC[0:16] (one row per byte PC, the RV64IMAC protocol)")
    return dict(rom=rom, port=port)


def build_candidate(log_ram_words=DEFAULT_LOG_RAM_WORDS):
    c = cc.Circuit(f"magnetar-rv64i-onecycle-ram{log_ram_words}")
    pubout = c.word("public.output", 64, "public", "statement")
    state = _state(c, "c0.state", "direct", "state")
    nxt = _state(c, "next", "virtual", "next")
    build_cycle(c, "c0.", state, nxt, pubout, log_ram_words)
    for name, _ in STATE:
        c.claim("next+boundary", f"c0.state.{name}", state[name],
                "state-in read by the Next map and initial/final boundary")
    return dict(circuit=c, emitted=c.emit(), log_ram_words=log_ram_words)


# --------------------------------------------------------------------------
# Honest reference machine (RV64IMAC semantics) built on the T72 one-cycle machine
# --------------------------------------------------------------------------
class Unsatisfiable(ValueError):
    """The execution leaves the Magnetar EEI: no satisfying witness exists."""


class OutsideReference(ValueError):
    """A row or cycle the Python reference does not cover (rv64imac.md Q4): compressed parcels, 32-bit parcels
    at pc = 2 (mod 4) and the A micro-sequences are compiled and executed by the Rust ROM compiler and
    executor, which are normative for halfword rows (as for M)."""


class Image:
    """The RV64IMAC code table (one row per byte PC) on the Python reference's domain (Q4).

    - pc = 0 (mod 4) holding a 32-bit parcel: T72's one-cycle row of the word at pc, with tmis = 0
      (premise P3; the field is unread);
    - the zero parcel at any even pc: the illegal-instruction row (cause 2) with pc4 = pc + 2;
    - every odd pc: the all-zero row (live = 0), which no guest cycle reaches (P3) and only an A
      sequence fills (Rust);
    - any other row raises OutsideReference.
    """

    def __init__(self, words):
        self.t72 = words if isinstance(words, om.MicroROM) else om.MicroROM(words)

    def parcel(self, pc):
        return (self.t72.words[pc >> 2] >> (8 * (pc & 2))) & 0xFFFF

    def row(self, pc):
        if type(pc) is not int or not 0 <= pc < 1 << PC_BITS:
            raise ValueError("row index is a 16-bit PC")
        if pc & 1:
            return _ZERO_ROM.row(1)               # a T72 unused slot: every field and selector 0
        p = self.parcel(pc)
        if p == 0:
            row = _ZERO_ROM.row(om.STRIDE * (pc >> 2))   # the illegal row of the zero word
            return dict(row, fields=dict(row["fields"], pc4=pc + 2, tmis=0))
        if pc & 3 == 0 and p & 3 == 3:
            row = self.t72.row(om.STRIDE * (pc >> 2))
            return dict(row, fields=dict(row["fields"], tmis=0))
        raise OutsideReference(f"the row at pc {pc:#x} (parcel {p:#06x}) is the Rust ROM compiler's (Q4)")


_ZERO_ROM = om.MicroROM([])


def word_row(raw, pc):
    """The RV64IMAC row at pc = 0 (mod 4) of an image whose word there is `raw` (Image.row for one word):
    T72's row with tmis = 0 for a 32-bit parcel, the illegal row with pc4 = pc + 2 for a zero low
    halfword; a compressed low halfword is the Rust compiler's (OutsideReference)."""
    if type(pc) is not int or pc & 3 or not 0 <= pc < 1 << PC_BITS:
        raise ValueError("word_row takes a 4-aligned 16-bit PC")
    if raw & 0xFFFF == 0:
        row = om.compile_instruction(0, pc)[0]
        return dict(row, fields=dict(row["fields"], pc4=pc + 2, tmis=0))
    if raw & 3 == 3:
        row = om.compile_instruction(raw, pc)[0]
        return dict(row, fields=dict(row["fields"], tmis=0))
    raise OutsideReference(f"the row of a compressed parcel ({raw & 0xFFFF:#06x}) is the Rust ROM compiler's (Q4)")


def micro_step(rom, m, log_ram_words=DEFAULT_LOG_RAM_WORDS):
    """One RV64IMAC cycle: T72's one-cycle step under IALIGN = 16 (rv64imac.md C1).

    T72 traps with cause 0 on a misaligned PC or taken target. With IALIGN = 16 neither exists: a
    running cycle is active at every PC, and a transfer to pc = 2 (mod 4) retires normally
    (`_retire_transfer`). On the reference's domain every other T72 transition is the RV64IMAC protocol's."""
    import onecycle_datapath as od
    image = rom if isinstance(rom, Image) else Image(rom)
    if m.pc >> PC_BITS:
        raise Unsatisfiable("PC outside the 2^16-byte code image")
    if m.phase:
        raise AssertionError("one-cycle machine never leaves phase 0")
    row = fetch_row(image, m.pc)
    if not m.halt and not row["fields"]["live"]:
        raise Unsatisfiable("an active cycle fetches a row with live = 0 (fetch.live_slot)")
    if m.halt or (m.pc & 3 == 0 and image.parcel(m.pc)):
        record, after = od.micro_step(image.t72, m)
        if not m.halt and after.halt and after.cause == 0:
            record, after = _retire_transfer(record, after, row["fields"], m)
    else:
        # The illegal row at an even PC (a zero parcel): T72's static trap at the aligned PC below,
        # held at m.pc.
        aligned = dp.Machine(m.pc & ~3, 0, m.halt, m.cause, list(m.regs), dict(m.mem))
        record, after = od.micro_step(_ZERO_ROM, aligned)
        if not (after.halt and after.cause == 2):
            raise AssertionError("the zero parcel traps with cause 2")
        after = dp.Machine(m.pc, 0, True, 2, after.regs, after.mem)
        record = dict(record, state=dict(record["state"], pc=m.pc), next=dict(record["next"], pc=m.pc))
    P, side = record["ports"], record["side"]
    if side["memory_access"] and P["ramaddr"] >> log_ram_words:
        raise Unsatisfiable("RAM word index outside the bounded layout")
    if not after.halt and after.pc >> PC_BITS:
        raise Unsatisfiable("control transfer outside the code image")
    if after.halt and after.pc >> PC_BITS:
        raise Unsatisfiable("trap PC outside the code image")
    if after.phase:
        raise AssertionError("one-cycle machine never leaves phase 0")
    ports_cpu = {k: v for k, v in P.items() if k not in ("fetch", "ramrv")}
    for name, _ in ROM_W_FIELDS:
        if name in row["fields"]:
            ports_cpu[f"rom.{name}"] = row["fields"][name]
    side = dict(side, router=dict(row["router"]))
    if m.halt:
        # (D): a halted cycle fetches the public row at its own PC (T72 fetched row 0). Only
        # owner-defined ports change; every architectural effect is guarded by `active`/`normal`.
        side = dict(side, **_inactive_ports(image, m, ports_cpu))
    else:
        # The committed offset column is the circuit's adder sum s[0:3]. On EQ rows (BEQ/BNE) the
        # circuit adds A = 0 and B = rv1 ^ rv2 with sub = 1, which differs from T72's side value.
        _, _, _, s_sum = operands(row["fields"], P["rv1"], P["rv2"])
        side = dict(side, offset=s_sum & 7)
    # (E): the load Router reads the virtual RAM word ungated; on cycles without a normal access
    # the LOAD result is never written (guarded by `normal`), so only the owner definition changes.
    q_ld = side["router"]["q_ld"]
    ly = dp.apply_load_router(P["ramrv"], q_ld, side["offset"])
    if side["memory_access"] and ly != P["ly"]:
        raise AssertionError("ungated load route must agree with T72 on normal accesses")
    ports_cpu["ly"] = ly
    state = {k: v for k, v in record["state"].items() if k != "ph"}
    nxt = {k: v for k, v in record["next"].items() if k != "ph"}
    record = dict(state=state, next=nxt, ports=ports_cpu, side=side, fetch=m.pc, ramrv=P["ramrv"])
    return record, after


def _retire_transfer(record, after, f, m):
    """the RV64IMAC protocol: the cycle T72 traps with cause 0 because its taken target is 2 (mod 4) retires normally.

    Only a running cycle at an aligned PC whose control row is taken (no memory, no static trap)
    reaches T72's target fault; RV64IMAC writes the link (mode LINK) and continues at the target."""
    P, side = record["ports"], record["side"]
    control = f["jump"] or f["br_eq"] or f["br_lt"]
    if m.halt or m.pc & 3 or not control or f["mem"] or f["strap"] or side["normal"]:
        raise AssertionError("only a taken transfer to 2 (mod 4) traps with cause 0 at an aligned PC")
    b = f["imm"] if f["use_imm"] else P["rv2"]
    s = (P["rv1"] + (b ^ MASK if f["sub"] else b) + f["sub"]) & MASK
    target = s & ~1 & MASK if f["jalr"] else f["target"]
    if target & 3 != 2:
        raise AssertionError("T72's target fault is exactly target bit 1")
    mode = mc.MODES[f["mode"].bit_length() - 1] if f["mode"] else None
    if mode not in (None, "LINK"):
        raise AssertionError("a control row writes nothing or its link")
    wv, wa = (f["pc4"], f["wd"]) if mode else (0, 0)
    regs = list(after.regs)
    regs[wa] = wv
    regs[0] = 0
    after = dp.Machine(target, 0, False, 0, regs, dict(after.mem))
    ports = dict(P, wv=wv, wa=wa)
    side = dict(side, normal=True, retire=True, trap=False, guest_after=tuple(regs[:32]))
    nxt = dict(record["next"], pc=target, halt=0, cause=0)
    return dict(record, next=nxt, ports=ports, side=side), after


def fetch_row(rom, pc):
    """The public row authenticated by code Shout on every cycle: index pc[0:16] (the RV64IMAC protocol)."""
    image = rom if isinstance(rom, Image) else Image(rom)
    row = image.row(pc & ((1 << PC_BITS) - 1))
    for name, width in ROM_FIELD_WIDTH.items():
        if row["fields"][name] >> width:
            raise AssertionError("RV64IMAC ROM register fields fit 6 bits")
        if row["fields"][name] >> 5:
            raise AssertionError("premise P5: a guest row addresses x0..x31 only")
    return row


def operands(fields, rv1, rv2):
    """xa, b, effective sub and the adder sum s exactly as the circuit computes them."""
    eq_mode = fields["br_eq"]
    xa = 0 if eq_mode else rv1
    b = (rv1 ^ rv2) if eq_mode else (fields["imm"] if fields["use_imm"] else rv2)
    sub = fields["sub"] ^ eq_mode
    s = (xa + (b ^ (MASK if sub else 0)) + sub) & MASK
    return xa, b, sub, s


def _inactive_ports(image, m, ports):
    """Rewrite the owner-defined ports of a halted cycle from ROM(pc[0:16]); returns side updates."""
    row = fetch_row(image, m.pc)
    f, q = row["fields"], row["router"]
    for name, _ in ROM_W_FIELDS:
        if name not in ROM_UNREAD:
            ports[f"rom.{name}"] = f.get(name, 0)
    if not m.halt:
        raise AssertionError("the RV64IMAC protocol: a cycle is inactive iff it is halted")
    rv1, rv2 = m.regs[10], m.regs[0]
    if (ports["ra1"], ports["ra2"], ports["rv1"], ports["rv2"]) != (10, 0, rv1, rv2):
        raise AssertionError("halted register ports are fixed by the EEI, not by the row")
    if ports["wv"] or ports["wa"] or ports["ramaddr"]:
        raise AssertionError("halted cycles write nothing and access no RAM")
    xa, b, _, s = operands(f, rv1, rv2)
    ports["rx"] = orr.apply(q["q_kind"], b, xa)
    return dict(router=dict(q), offset=s & 7, memory_access=False, inc=0)


def execute(words, memory=None, cycles=64, registers=None, log_ram_words=DEFAULT_LOG_RAM_WORDS):
    image = words if isinstance(words, Image) else Image(words)
    m = dp.initial_machine(memory, registers)
    records = []
    for _ in range(cycles):
        record, m = micro_step(image, m, log_ram_words)
        records.append(record)
    return records, m


def instance_inputs(c, record, public_output):
    values = {"public.output": public_output}
    # the M extension: the T72 machine has no M semantics, so its records carry no mop or mcov port. On its
    # RV64I programs mop = 0 in every row and no M-table row points at any cycle (mcov = 0).
    record = dict(record, ports={"rom.mop": 0, "mcov": 0, **record["ports"]})
    for name, v in record["ports"].items():
        if name.startswith("rom.") and name[4:] in ROM_UNREAD:
            continue
        seg = c.segments.get(f"c0.{name}")
        if seg is not None and seg["ids"][0] in c.defined:
            continue  # the base protocol: virtual-defined port, solved from its definition
        values[f"c0.{name}"] = v
    for name, v in record["state"].items():
        values[f"c0.state.{name}"] = v
    for name, v in record["next"].items():
        values[f"next.{name}"] = v
    return c.inputs_from(values)


def check_trace(records, log_ram_words=DEFAULT_LOG_RAM_WORDS, public_output=None):
    built = build_candidate(log_ram_words)
    c, em = built["circuit"], built["emitted"]
    if public_output is None:
        public_output = dp._public_output(records)
    bad = {}
    for j, r in enumerate(records):
        z = c.solve(instance_inputs(c, r, public_output))
        f2, f128 = cc.check_f2(em, z), cc.check_f128(em, z)
        if f2 or f128:
            bad[j] = dict(f2=[em["f2"][i]["label"] for i in f2],
                          f128=[em["f128"][i]["labels"] for i in f128])
    nxt = [j for j in range(len(records) - 1) if records[j]["next"] != records[j + 1]["state"]]
    return dict(version=VERSION, rows_ok=not bad, failures=bad, next_failures=nxt)


def summary(log_ram_words=DEFAULT_LOG_RAM_WORDS):
    built = build_candidate(log_ram_words)
    em = built["emitted"]
    direct = sum(1 for w in em["wires"] if w["kind"] == "direct")
    return dict(version=VERSION, log_ram_words=log_ram_words, direct_bits=direct,
                increment_bits=128, committed_bits=direct + 128,
                f2_rows=em["counts"]["f2_rows"], f128_rows=em["counts"]["f128_rows"],
                f2_nnz=em["counts"]["f2_nnz"], f128_nnz=em["counts"]["f128_nnz"],
                by_kind=em["counts"]["by_kind"], liveness=built["circuit"].liveness())


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=1, default=str)[:3000])
