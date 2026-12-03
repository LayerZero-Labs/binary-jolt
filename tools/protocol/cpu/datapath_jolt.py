"""Magnetar kind-1 (Jolt EEI) CPU circuit: the parametric generator (J4k).

specs/magnetar/jolt.md J4.1 item 6 and J4.4; jolt/J9-program.md J9.1 (the kind-1 W vector, the PC rows,
`fetch.parity`, LINK, no `public.output`, the z layout), J8.4 (REG_BITS = 7), J6.1 (ramaddr of L bits, read on the
biased sum s'), J6.3 (the W bit `ld`; acc_ld and acc_st are not z columns), J11.4 (modes ADVICE and ANDN, the W bit
`xr` in DL-B's xa select). This is the parametric description of J4.1 item 6: every kind-1 CPU circuit is
`build_candidate(L, w_pc)` for an admitted pair (L in [17, 32], w_pc in [9, 30]), and prover and verifier instantiate
the same circuit (the Rust instantiation is checked against this generator byte for byte, `emit_jolt.py`).

Kind 0 keeps the RV64IMAC protocol's circuit (artifacts/protocol/cpu/ram20, `datapath_rv64imac.py`), which this module imports read-only
and never changes. Against the RV64IMAC protocol's `build_cycle` the kind-1 cycle differs exactly as follows (each a spec item; the
delta test in `test_datapath_jolt.py` checks the list row by row):

- W vector (J9.1): the normative field order, without the RV64IMAC protocol's unread `nphase` and `tmis`; 7-bit register fields (J8.4);
  `ld` (J6.3); `mode` with ADVICE and ANDN after the RV64IMAC protocol's twelve modes (J11.4); `xr` (J11.4); `odd` and `halt_ok` (J9.1,
  J5.7); `pc4` and `target` of w_pc + 1 bits (the value 2^w_pc is the out-of-window marker and SINK).
- PC (J9.1, Pc 16 + 8): the state has P_W = 16 + w_hi committed PC bits, the direct words `state.pc` (16) and, when
  w_hi > 0, `state.pc_hi` (w_hi); the next state likewise (`next.pc`, `next.pc_hi`). The rows of step 6 use P_W, the
  bounds use w_pc, and the JALR bound compares s[w_pc:64] with code_base[w_pc:64] (code_base = RAM_START = 2^31).
- `fetch.parity`: the new F2 row pc[0] + rom.odd = 0 (unconditional). Shout's fetch claim reads pc[1 : w_pc].
- LINK = code_base | pc4 (64 bits, linear); mode TARGET's row stays (zero-extended `target`) and no kind-1 row sets it.
- Mode ANDN: wv = xa + and (= xa AND NOT b); mode ADVICE: no `wv.mode` row; mode_guard has 14 modes + m_any.
- xa = (1 + br_eq) rv1 + xr rv2 (a select in DL-B's broadcast form; the RV64IMAC protocol: (1 + br_eq) rv1).
- ramaddr = g_mem s[3 : 3 + L] and `ram.address_bound` on s[3 + L : 64] (the RV64IMAC protocol's rows with L for LOG_RAM_WORDS).
- No `public.output` word or row: kind 1's outputs are final-RAM words (J6.4).

acc_ld and acc_st (J6.3) are not columns of this circuit: DL-A defines them from memory_access and rom0 (`ld`, `store`).
Packed F_{2^128} rows hold at most 64 members (`Circuit` below; Spartan's word kernel), the RV64IMAC protocol's at most 128 (all <= 64).
Every other row, definition and claim is the RV64IMAC protocol's. Nothing here is admitted.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import datapath_rv64imac as rv64imac  # noqa: E402  (the RV64IMAC protocol's generator, read-only; it puts the base modules on sys.path)

cc, mc, om = rv64imac.cc, rv64imac.mc, rv64imac.om
Word, xor, zeros, const, zext, sext = cc.Word, cc.xor, cc.zeros, cc.const, cc.zext, cc.sext
ONE_F, ZERO = cc.ONE_F, cc.ZERO

VERSION = "magnetar-jolt-kind1-cpu-proto"
KIND = 1
A_MODE = 1                          # kind 1 admits only A mode 1 (RV64A as Jolt, J4.1 item 4)
CODE_BASE = 1 << 31                 # RAM_START (J5.3, J9.1)
REG_BITS = 7                        # J8.4: 128 register cells
L_RANGE = range(17, 33)             # J14.3: L in [17, 32]
W_F_MIN, W_F_MAX = 8, 29            # J9.1 / J14.3: w_f in [8, 29]
W_PC_RANGE = range(W_F_MIN + 1, W_F_MAX + 2)   # w_pc = w_f + 1 in [9, 30]
PC_LO = 16                          # D.pc: pc_F[0:16]
M_OPS = rv64imac.M_OPS
MOP_WIDTH = rv64imac.MOP_WIDTH
# J11.4: the RV64IMAC protocol's twelve result modes, then C's ADVICE and ANDN (14 values of the one-hot `mode`).
MODES = tuple(mc.MODES) + ("ADVICE", "ANDN")
MODES_WITHOUT_ROW = ("ADVICE",)     # J11.4 item 4: `we` = 1 and wv is the register write's value
ROUTER_FIELDS = tuple(om.ROUTER_FIELDS)   # q_kind (8; kinds 6 and 7 are J11.4's), q_st (4), q_ld (7 of 8)


def ceil_log2(x):
    return (x - 1).bit_length()


def check_params(L, w_pc):
    if type(L) is not int or L not in L_RANGE:
        raise ValueError(f"kind 1 admits L in [17, 32], not {L!r}")
    if type(w_pc) is not int or w_pc not in W_PC_RANGE:
        raise ValueError(f"kind 1 admits w_pc in [9, 30], not {w_pc!r}")


def w_hi(w_pc):
    """J9.1: D.pc_hi's width: 0 up to 16 PC bits, else the next power of two at or above w_pc - 16."""
    return 0 if w_pc <= PC_LO else 1 << ceil_log2(w_pc - PC_LO)


def pc_bits(w_pc):
    """P_W = 16 + w_hi: the committed PC bits of the state."""
    return PC_LO + w_hi(w_pc)


def w_fields(w_pc):
    """The kind-1 W vector (J9.1), normative order, each field low bit first."""
    return (("live", 1), ("strap", 1), ("scause", 4), ("ebreak", 1), ("last", 1),
            ("ra1", REG_BITS), ("ra2", REG_BITS), ("wd", REG_BITS),
            ("use_imm", 1), ("sub", 1), ("sgn", 1), ("jump", 1), ("jalr", 1), ("br_eq", 1), ("br_lt", 1),
            ("br_inv", 1), ("mem", 1), ("store", 1), ("ld", 1), ("m1", 1), ("m2", 1), ("m3", 1),
            ("mode", len(MODES)), ("xr", 1), ("odd", 1), ("halt_ok", 1),
            ("imm", 64), ("pc4", w_pc + 1), ("target", w_pc + 1), ("mop", MOP_WIDTH))


def w_width(w_pc):
    """124 + 2 (w_pc + 1) + 16 bits (J9.1): 186 at w_pc = 22."""
    return sum(width for _, width in w_fields(w_pc))


def state_fields(w_pc):
    """State words in creation order: the RV64IMAC protocol's (pc, halt, cause) with pc_hi after pc when w_hi > 0."""
    h = w_hi(w_pc)
    return (("pc", PC_LO),) + ((("pc_hi", h),) if h else ()) + (("halt", 1), ("cause", 4))


def ports():
    """Per-cycle input ports (the RV64IMAC protocol's): name, width, kind, owner."""
    return rv64imac.ports(None)


def _state(c, prefix, kind, owner, w_pc):
    return {name: c.word(f"{prefix}.{name}", width, "public", "zero") if name in ("halt", "cause")
            else c.word(f"{prefix}.{name}", width, kind, owner) for name, width in state_fields(w_pc)}


def _pc(st):
    """The P_W committed PC bits as one word: state.pc then state.pc_hi."""
    return st["pc"] + st["pc_hi"] if "pc_hi" in st else st["pc"]


def build_cycle(c, tag, st, nx, L, w_pc):
    """One kind-1 cycle (the RV64IMAC protocol's `build_cycle` with the changes of the module docstring)."""
    check_params(L, w_pc)
    P_W = pc_bits(w_pc)

    def P(name):
        return f"{tag}{name}"

    def prod(a, b, name, offset=ZERO):
        return c.prod(a, b, P(name), offset)

    rom = {name: c.word(P(f"rom.{name}"), width, "virtual", "code_shout") for name, width in w_fields(w_pc)}
    port = {name: c.word(P(name), width, kind, owner) for name, width, kind, owner in ports()}

    def bit(name):
        return rom[name][0]

    pc, cause = _pc(st), st["cause"]
    halt = st["halt"][0]
    running = xor(1, halt)
    rv1, rv2, wv = port["rv1"], port["rv2"], port["wv"]

    # 1-4. Operands, shared adder, AND word and Eq64 as the RV64IMAC protocol, with J11.4's xr term in xa (DL-B's select).
    eq_mode = bit("br_eq")
    xa = c.vselect(P("xa"), [(xor(1, eq_mode), rv1), (bit("xr"), rv2)], owner="dl.operands")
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

    # 5. Fetch and fault priority (the RV64IMAC protocol: every running cycle is active).
    active = running
    f_static = prod(active, bit("strap"), "static_trap")
    x = xor(active, f_static)
    # The RV64IMAC protocol's ebreak_fires column stays (J9.1 removes only public.output's row and block; R2 counts 82 rows and the
    # committed bits are 227 + w_hi). Kind 1 has no reader of it besides its own product row.
    prod(active, bit("ebreak"), "ebreak_fires")
    mis = [prod(bit(f"m{k + 1}"), s[k], f"mem_misaligned[{k}]") for k in range(3)]
    ok01 = prod(xor(1, mis[0]), xor(1, mis[1]), "mem_aligned01")
    ok = prod(ok01, xor(1, mis[2]), "mem_aligned")
    f_mem = prod(x, xor(1, ok), "mem_fault")
    f_mem_store = prod(f_mem, bit("store"), "mem_fault_store")
    ctl = xor(bit("jump"), bit("br_inv"),
              prod(bit("br_eq"), eq, "branch_eq"), prod(bit("br_lt"), lt, "branch_lt"))
    xc = prod(x, ctl, "control")
    n = xor(x, f_mem)
    nl = prod(n, bit("last"), "retire")
    g_ctl = xc
    g_jalr = prod(g_ctl, bit("jalr"), "retire_jalr")
    g_mem = prod(n, bit("mem"), "memory_access")
    m_any = xor(*rom["mop"][:len(M_OPS)])
    gm = c.vdefine(P("mode_guard"), n, rom["mode"] + Word([m_any]), owner="dl.control")
    we = prod(n, xor(*rom["mode"], m_any), "we")
    trap = xor(f_static, f_mem)

    # 6. Next state (J9.1): P_W committed PC bits; pc4 and target have w_pc + 1 bits, bit w_pc being the marker.
    # [x] below is x[0:w_pc] zero-extended to P_W bits (P_W >= w_pc); the marker bit is the bound row's.
    pcn, cn, hn = _pc(nx), nx["cause"], nx["halt"]

    def ext(word):
        return zext(word[:w_pc], P_W)

    c.require(xor(1, nl), pcn ^ pc, zeros(P_W), P("next.pc.hold"))
    c.require(xor(nl, g_ctl), pcn ^ ext(rom["pc4"]), zeros(P_W), P("next.pc.sequential"))
    c.require(xor(nl, g_ctl), rom["pc4"][w_pc:], zeros(1), P("next.pc.sequential_bound"))
    c.require(xor(g_ctl, g_jalr), pcn ^ ext(rom["target"]), zeros(P_W), P("next.pc.static_target"))
    c.require(xor(g_ctl, g_jalr), rom["target"][w_pc:], zeros(1), P("next.pc.static_target_bound"))
    c.require(g_jalr, pcn ^ zext(const(0, 1) + s[1:w_pc], P_W), zeros(P_W), P("next.pc.jalr_target"))
    c.require(g_jalr, s[w_pc:] ^ const(CODE_BASE >> w_pc, 64 - w_pc), zeros(64 - w_pc),
              P("next.pc.jalr_target_bound"))
    c.require(n, Word([xor(1, bit("last"))]), zeros(1), P("onecycle.final_phase"))
    c.require(ONE_F, Word([xor(halt, trap)]), hn, P("next.halt"))
    scause = c.vdefine(P("static_cause"), active, rom["scause"], owner="dl.control")
    cause_next = Word([xor(cause[0], scause[0]), xor(cause[1], scause[1], f_mem_store),
                       xor(cause[2], scause[2], f_mem), xor(cause[3], scause[3])])
    c.require(ONE_F, cause_next, cn, P("next.cause"))
    c.require(running, cause, zeros(4), P("state.running_cause_zero"))
    # J9.1: guest rows sit at even pc_F, pool rows at odd pc_F (an F2 row, unconditional).
    c.f2.append((ONE_F, xor(pc[0], bit("odd")), ZERO, P("fetch.parity")))

    # 7. Register ports: 7-bit addresses (J8.4); the halted read of x10 is the RV64IMAC protocol's (no kind-1 cycle is halted).
    ra1 = c.vdefine(P("ra1"), active, rom["ra1"], Word(halt if (10 >> k) & 1 else ZERO for k in range(REG_BITS)),
                    owner="dl.addresses")
    ra2 = c.vdefine(P("ra2"), active, rom["ra2"], owner="dl.addresses")
    c.require(active, Word([xor(1, bit("live"))]), zeros(1), P("fetch.live_slot"))
    wa = c.vdefine(P("wa"), we, rom["wd"], owner="dl.addresses")
    c.require(xor(1, we), wv, zeros(64), P("reg.wv_zero_without_write"))
    port = dict(port, ra1=ra1, ra2=ra2, wa=wa)

    # 8-9. Results. LINK = code_base | pc4 (pc4 < 2^31); TARGET is never selected in kind 1 (P_T); ANDN = xa AND NOT b;
    # ADVICE has no row.
    shiftz = port["rx"]
    results = dict(ADD=s, ADDW=sext(s, 32, 64), LT=zext(Word([lt]), 64), AND=andw,
                   OR=xa ^ b ^ andw, XOR=xa ^ b, IMM=rom["imm"], TARGET=zext(rom["target"], 64),
                   LINK=zext(rom["pc4"], 64) ^ const(CODE_BASE, 64), SHIFT=shiftz, SHIFTW=sext(shiftz, 32, 64),
                   LOAD=port["ly"], ANDN=xa ^ andw)
    for k, name in enumerate(MODES):
        if name not in MODES_WITHOUT_ROW:
            c.require(gm[k], wv ^ results[name], zeros(64), P(f"wv.mode.{name}"))
    mcov = c.word(P("mcov"), 1, "virtual", "m_coverage")
    g_m = gm[len(MODES)]
    c.f2.append((g_m, xor(1, mcov[0]), ZERO, "m.cover"))

    # 10. RAM word index (J6.1): s is the biased sum s' = a - io_start, so these are the RV64IMAC protocol's rows with L bits.
    port["ramaddr"] = c.vdefine(P("ramaddr"), g_mem, s[3:3 + L], owner="dl.addresses")
    c.require(g_mem, s[3 + L:], zeros(61 - L), P("ram.address_bound"))

    # 11. No public output (J9.1).

    c.claim("universal_shift_router", P("X_sh"), xa, "direct shift source (alias of ALU operand A)")
    for k in range(6):
        c.claim("universal_shift_router", P(f"amount[{k}]"), Word([b[k]]),
                "independent B_k evaluation")
    c.claim("store_router+load_router", P("offset"), offset, "a(j) = sum[0:3], three direct copies")
    c.claim("store_router", P("memory_access"), Word([g_mem]),
            "gate of the store routing identity; Inc is zero without a normal access")
    for name in ("ra1", "ra2", "wa"):
        c.claim("register_twist", P(f"address.{name}"), port[name], "bit-decomposed register address")
    c.claim("ram_twist", P("address"), port["ramaddr"], "bit-decomposed window index (L bits)")
    c.claim("code_shout", P("fetch.pc"), pc[1:w_pc], "fetch index pc[1:w_f+1] (one row per halfword, J9.1)")
    return dict(rom=rom, port=port)


PACK = 64


class Circuit(cc.Circuit):
    """The base builder with packed F_{2^128} rows of at most PACK = 64 members (the RV64IMAC protocol's rows already have at most 64).
    Spartan's row kernel (`spartan.rs`, `WordForm`) packs each row's B and C words into 64-bit lanes; kind 1's
    `retire_jalr` group has P_W + 64 - w_pc members (66 when P_W > w_pc), so it takes two rows. Any packing is sound
    (the members' beta_k = X^k stay F2-independent); only the row count changes."""

    def _f128_rows(self):
        rows = []
        for guard, chunks in self.groups.items():
            bins = []
            for label, members in chunks:
                for start in range(0, len(members), PACK):
                    piece = members[start:start + PACK]
                    for b in bins:
                        if sum(len(p) for _, p in b) + len(piece) <= PACK:
                            b.append((label, piece))
                            break
                    else:
                        bins.append([(label, piece)])
            for b in bins:
                coeff_b, coeff_c, labels, k = {}, {}, [], 0
                for label, piece in b:
                    labels.append([label, k, len(piece)])
                    for x, y in piece:
                        beta = 1 << k
                        for col in x:
                            coeff_b[col] = coeff_b.get(col, 0) ^ beta
                        for col in y:
                            coeff_c[col] = coeff_c.get(col, 0) ^ beta
                        k += 1
                rows.append(dict(labels=labels, members=k,
                                 A=[[col, 1] for col in sorted(guard)],
                                 B=[[c, v] for c, v in sorted(coeff_b.items()) if v],
                                 C=[[c, v] for c, v in sorted(coeff_c.items()) if v]))
        return rows


def build_candidate(L, w_pc):
    check_params(L, w_pc)
    c = Circuit(f"magnetar-jolt-kind1-onecycle-L{L}-wpc{w_pc}")
    state = _state(c, "c0.state", "direct", "state", w_pc)
    nxt = _state(c, "next", "virtual", "next", w_pc)
    build_cycle(c, "c0.", state, nxt, L, w_pc)
    for name in ("pc", "pc_hi"):
        if name not in state:
            continue
        c.claim("next+boundary", f"c0.state.{name}", state[name],
                "state-in read by the Next map and initial/final boundary")
    return dict(circuit=c, emitted=c.emit(), L=L, w_pc=w_pc)


def summary(L, w_pc, built=None):
    built = built or build_candidate(L, w_pc)
    em = built["emitted"]
    direct = sum(1 for w in em["wires"] if w["kind"] == "direct")
    return dict(version=VERSION, kind=KIND, L=L, w_pc=w_pc, w_hi=w_hi(w_pc), direct_bits=direct,
                increment_bits=128, committed_bits=direct + 128,
                f2_rows=em["counts"]["f2_rows"], f128_rows=em["counts"]["f128_rows"],
                f2_nnz=em["counts"]["f2_nnz"], f128_nnz=em["counts"]["f128_nnz"],
                by_kind=em["counts"]["by_kind"], liveness=built["circuit"].liveness())


def rom_schema(w_pc):
    """The kind-1 table row the CPU circuit reads (J4b1's W vector must equal it): W fields and widths in order."""
    return dict(version=VERSION, kind=KIND, w_pc=w_pc, w_f=w_pc - 1, code_base=CODE_BASE,
                fetch_index=f"pc[1:{w_pc}] (one row per halfword: row j = pc_F[1:w_f+1], 2^w_f rows; J9.1)",
                rom_w_fields=[[n, w] for n, w in w_fields(w_pc)], w_bits=w_width(w_pc),
                modes=list(MODES), router_fields=[[n, w] for n, w in ROUTER_FIELDS])


if __name__ == "__main__":
    import json
    print(json.dumps(summary(24, 22), indent=1, default=str)[:3000])
