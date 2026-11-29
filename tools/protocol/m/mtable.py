"""Magnetar M table (specs/magnetar/rv64m.md M4-M6): z_M layout, R2_M and R128_M
rows, and the DL-M2 / DL-M1 definitions, plus an independent honest-row oracle in Python ints.

z_M has 2^11 columns in aligned blocks (M4). Wire ids: wire 0 is the constant (z 1208); every
other wire's id is its z column + 1 (so the column map is z = id - 1, except the constant).

Rows (M6): R2_M has 254 F2 rows (the carry chains C1..C4) and R128_M 14 packed K rows. Row 14
(`m.tau_zero`) depends on n: it is emitted as a parametric row (its guard and the M.T columns) and
the runtime instantiates it with B = sum_{n <= f < 32} X^f tau_f.

This is a measurement-prototype artifact (proto A), not admitted.
"""
from __future__ import annotations

import functools
import itertools
import random

VERSION = "magnetar-rv64m-m-proto"
Z_BITS = 11
M_OPS = ("MUL", "MULH", "MULHSU", "MULHU", "MULW", "DIV", "DIVU", "REM", "REMU", "DIVW", "DIVUW",
         "REMW", "REMUW")
MASK = (1 << 64) - 1

# name, base, size, used, kind, owner  (M4)
BLOCKS = (
    ("m.x", 0, 64, 64, "virtual", "m_router"),
    ("m.y", 64, 64, 64, "virtual", "m_router"),
    ("m.w", 128, 64, 64, "virtual", "m_router"),
    ("m.cc", 192, 64, 64, "virtual", "m_router"),
    ("m.Q", 256, 64, 64, "direct", "mosaic"),
    ("m.R", 320, 64, 64, "direct", "mosaic"),
    ("m.C1", 384, 64, 64, "direct", "mosaic"),
    ("m.C2", 448, 64, 64, "direct", "mosaic"),
    ("m.C3", 512, 64, 64, "direct", "mosaic"),
    ("m.C4", 576, 64, 64, "direct", "mosaic"),
    ("m.a", 640, 64, 64, "virtual", "dl.m2"),
    ("m.b", 704, 64, 64, "virtual", "dl.m2"),
    ("m.lo", 768, 64, 64, "virtual", "dl.m2"),
    ("m.E", 832, 64, 64, "virtual", "dl.m2"),
    ("m.p", 896, 64, 64, "virtual", "dl.m1"),
    ("m.pp", 960, 64, 64, "virtual", "dl.m1"),
    ("m.hi", 1024, 64, 64, "virtual", "dl.m1"),
    ("m.yn", 1088, 64, 64, "virtual", "dl.m1"),
    ("m.T", 1152, 32, 32, "direct", "mosaic"),
    ("m.k", 1184, 16, 13, "virtual", "m_router"),
    ("m.sg", 1200, 8, 5, "virtual", "dl.m2"),
    ("const.one", 1208, 1, 1, "const", "public"),
)
BASE = {name: base for name, base, *_ in BLOCKS}
CONST_Z = BASE["const.one"]


def z(block, f=0):
    return BASE[block] + f


def wid(zc):
    """Wire id of z column zc."""
    return 0 if zc == CONST_Z else zc + 1


ONE = frozenset((CONST_Z,))


def S(*cols):
    """An F2 form (set of z columns) as the XOR of the given columns/forms."""
    out = frozenset()
    for c in cols:
        out ^= c if isinstance(c, frozenset) else frozenset((c,))
    return out


# Named columns (M4 notation).
x = lambda f: z("m.x", f)  # noqa: E731
y = lambda f: z("m.y", f)  # noqa: E731
w = lambda f: z("m.w", f)  # noqa: E731
cc = lambda f: z("m.cc", f)  # noqa: E731
Q = lambda f: z("m.Q", f)  # noqa: E731
R = lambda f: z("m.R", f)  # noqa: E731
a_ = lambda f: z("m.a", f)  # noqa: E731
b_ = lambda f: z("m.b", f)  # noqa: E731
lo = lambda f: z("m.lo", f)  # noqa: E731
E = lambda f: z("m.E", f)  # noqa: E731
p = lambda f: z("m.p", f)  # noqa: E731
pp = lambda f: z("m.pp", f)  # noqa: E731
hi = lambda f: z("m.hi", f)  # noqa: E731
yn = lambda f: z("m.yn", f)  # noqa: E731
T = lambda f: z("m.T", f)  # noqa: E731
k = lambda f: z("m.k", f)  # noqa: E731
sg = lambda f: z("m.sg", f)  # noqa: E731


def chain(block, f):
    """c_f of a carry chain block: c_0 = 0, c_f = column f - 1 (column f holds c_{f+1})."""
    return S() if f == 0 else S(z(block, f - 1))


c1 = lambda f: chain("m.C1", f)  # noqa: E731
c2 = lambda f: chain("m.C2", f)  # noqa: E731
c3 = lambda f: chain("m.C3", f)  # noqa: E731
Z_R = z("m.C1", 63)
OV = z("m.C2", 63)
s_a, s_y64, s_yW, s_x, nzd = (sg(i) for i in range(5))


def c4(f):
    return S(s_x) if f == 0 else S(z("m.C4", f - 1))


def carry(f):
    """carry_f of the CPU adder: carry_0 = 0, carry_f = cc_{f-1}."""
    return S() if f == 0 else S(cc(f - 1))


def ksum(*ops):
    return S(*(k(M_OPS.index(o)) for o in ops))


mul = ksum("MUL", "MULH", "MULHSU", "MULHU", "MULW")
mul64 = ksum("MUL", "MULH", "MULHSU", "MULHU")
mh = ksum("MULH", "MULHSU", "MULHU")
mhs = ksum("MULH", "MULHSU")
d64 = ksum("DIV", "DIVU", "REM", "REMU")
dW = ksum("DIVW", "DIVUW", "REMW", "REMUW")
dv = d64 ^ dW
sd64 = ksum("DIV", "REM")
sdW = ksum("DIVW", "REMW")
sd = sd64 ^ sdW
ud = ksum("DIVU", "REMU", "DIVUW", "REMUW")
nW = mul64 ^ d64
k0, k1, k4 = S(k(0)), S(k(1)), S(k(4))


@functools.lru_cache(maxsize=None)
def definitions():
    """(layer, block, column z, guards, sources): z[col] = XOR_j guard_j * source_j (M5).
    The guard list is the same for every column of a block (broadcast form)."""
    out = []

    def block(layer, name, used, guards, sources):
        for f in range(used):
            srcs = sources(f)
            assert len(srcs) == len(guards)
            out.append((layer, name, z(name, f), guards, [S(*s) if not isinstance(s, frozenset) else s
                                                           for s in srcs]))

    # DL-M2 (sources: Router blocks and committed components only).
    block("dl.m2", "m.a", 64, [dv, mul, mul64],
          lambda f: [S(Q(f)), S(x(f)) if f < 32 else S(), S() if f < 32 else S(x(f))])
    block("dl.m2", "m.b", 64, [mul ^ dv, nW, sdW],
          lambda f: [S(y(f)), S(), S()] if f < 32 else [S(), S(y(f)), S(y(31))])
    block("dl.m2", "m.lo", 64, [k0, k4, mh, dv, d64, sdW],
          lambda f: ([S(w(f)), S(w(f)), S(Q(f)), S(x(f), R(f)) ^ c3(f), S(), S()] if f < 32 else
                     [S(w(f)), S(Q(f)), S(Q(f)), S(R(f)) ^ c3(f), S(x(f)), S(x(31))]))
    block("dl.m2", "m.E", 64, [mh, k0, sd64, sdW, sd],
          lambda f: [S(w(f)), S(Q(f)), S(x(63)), S(x(31)), S(R(63), OV) ^ c3(63)])
    sg_guards = [mhs, sd, k1 ^ sd64, sdW, sd64, d64, dW]
    sg_src = [
        [S(x(63)), S(Q(63)), S(), S(), S(), S(), S()],          # s_a = mhs x63 + sd Q63
        [S(), S(), S(y(63)), S(), S(), S(), S()],               # s_y64 = (k1 + sd64) y63
        [S(), S(), S(), S(y(31)), S(), S(), S()],               # s_yW = sdW y31
        [S(), S(), S(), S(x(31)), S(x(63)), S(), S()],          # s_x = sd64 x63 + sdW x31
        [S(), S(), S(), S(), S(), S(cc(63)), S(cc(31))],        # nzd = d64 cc63 + dW cc31
    ]
    block("dl.m2", "m.sg", 5, sg_guards, lambda f: sg_src[f])
    # DL-M1 (sources: DL-M2 blocks, Router blocks, committed components).
    block("dl.m1", "m.p", 64, [S(s_a)], lambda f: [S(b_(f))])
    block("dl.m1", "m.pp", 64, [S(s_y64, s_yW)], lambda f: [S(a_(f))])
    block("dl.m1", "m.hi", 64, [S(s_a), S(s_y64, s_yW), ONE],
          lambda f: [S(b_(f)), S(a_(f)), S(E(f)) ^ c1(f) ^ c2(f)])
    block("dl.m1", "m.yn", 64, [d64, dW, S(s_y64), S(s_yW)],
          lambda f: ([S(y(f)) ^ carry(f), S(y(f)) ^ carry(f), carry(f), carry(f)] if f < 32 else
                     [S(y(f)) ^ carry(f), carry(32), carry(f), S()]))
    return out


@functools.lru_cache(maxsize=None)
def f2_rows():
    """R2_M: (label, A, B, C) over z_M columns (M6)."""
    rows = []
    for f in range(63):
        rows.append((f"m.c1[{f}]", S(E(f)) ^ c1(f), S(p(f)) ^ c1(f), c1(f + 1) ^ c1(f)))
    for f in range(63):
        rows.append((f"m.c2[{f}]", S(E(f), p(f)) ^ c1(f) ^ c2(f), S(pp(f)) ^ c2(f), c2(f + 1) ^ c2(f)))
    for f in range(64):
        rows.append((f"m.c3[{f}]", S(lo(f)) ^ c3(f), S(R(f)) ^ c3(f), S(z("m.C3", f)) ^ c3(f)))
    for f in range(64):
        rows.append((f"m.c4[{f}]", S(R(f), s_x) ^ c4(f), S(yn(f)) ^ c4(f), S(z("m.C4", f)) ^ c4(f)))
    assert len(rows) == 254
    return tuple(rows)


def word(fn, fs=range(64)):
    """sum_f X^f fn(f) as {z: coefficient} (fn(f) is a form)."""
    out = {}
    for f in fs:
        for c in fn(f):
            out[c] = out.get(c, 0) ^ (1 << f)
    return {c: v for c, v in out.items() if v}


def addw(*ws):
    out = {}
    for m in ws:
        for c, v in m.items():
            out[c] = out.get(c, 0) ^ v
    return {c: v for c, v in out.items() if v}


ALL64 = MASK


@functools.lru_cache(maxsize=None)
def f128_rows():
    """R128_M rows 1..13 (label, guard form, B {z: coef}); row 14 is parametric (tau_zero)."""
    hi32 = MASK ^ ((1 << 32) - 1)
    rows = [
        ("m.zr", S(Z_R), word(lambda f: S(R(f)))),
        ("m.ov.y", S(OV), addw(word(lambda f: S(y(f))), {CONST_Z: ALL64})),
        ("m.ov.x", S(OV), addw(word(lambda f: S(x(f))), {CONST_Z: 1 << 63})),
        ("m.ov.r", S(OV), word(lambda f: S(R(f)))),
        ("m.ov.op", S(OV), {CONST_Z: 1, k(5): 1, k(7): 1}),
        ("m.div0", dv ^ S(nzd), addw(word(lambda f: S(Q(f))), {CONST_Z: ALL64})),
        ("m.nowrap", ud, {z("m.C3", 63): 1}),
        ("m.cmp", S(z("m.C4", 63)), {CONST_Z: 1, Z_R: 1}),
        ("m.out.q", ksum("DIV", "DIVU"), word(lambda f: S(w(f), Q(f)))),
        ("m.out.r", ksum("REM", "REMU"), word(lambda f: S(w(f), R(f)))),
        ("m.out.qw", ksum("DIVW", "DIVUW"), addw(word(lambda f: S(w(f))), word(lambda f: S(Q(f)), range(32)),
                                                  {Q(31): hi32})),
        ("m.out.rw", ksum("REMW", "REMUW"), addw(word(lambda f: S(w(f))), word(lambda f: S(R(f)), range(32)),
                                                  {R(31): hi32})),
        ("m.out.mulw", k4, addw(word(lambda f: S(w(f)), range(32, 64)), {w(31): hi32})),
    ]
    return tuple(rows)


def tau_zero_row(n):
    return ("m.tau_zero", ONE, word(lambda f: S(T(f)), range(n, 32)))


def emit():
    """The artifacts in the CPU circuit's JSON formats (matrices, dag, layout)."""
    wires = [dict(id=0, name="one", kind="const", owner="public", segment="one", bit=0)]
    blocks = []
    column_to_z = {"0": CONST_Z}
    for name, base, size, used, kind, owner in BLOCKS:
        if kind == "const":
            blocks.append(dict(name=name, kind=kind, owner=owner, columns=[0], size=1, base=base))
            continue
        cols = []
        for f in range(used):
            i = wid(base + f)
            wires.append(dict(id=i, name=f"{name}[{f}]", kind=kind, owner=owner, segment=name, bit=f))
            column_to_z[str(i)] = base + f
            cols.append(i)
        blocks.append(dict(name=name, kind=kind, owner=owner, columns=cols, size=size, base=base))
    wires.sort(key=lambda w: w["id"])
    ids = lambda form: sorted(wid(c) for c in form)  # noqa: E731
    f2 = [dict(label=l, A=ids(a), B=ids(b), C=ids(c)) for l, a, b, c in f2_rows()]
    f128 = [dict(labels=[[l, 0, 1]], members=1, A=[[i, 1] for i in ids(g)],
                 B=[[wid(c), v] for c, v in sorted(bw.items(), key=lambda t: wid(t[0]))], C=[])
            for l, g, bw in f128_rows()]
    matrices = dict(name="magnetar-rv64m-m-table", version=VERSION, wires=wires, f2=f2, f128=f128,
                    parametric_f128=[dict(label="m.tau_zero", A=[[0, 1]],
                                          columns=[wid(T(f)) for f in range(32)],
                                          rule="B = sum_{n <= f < 32} X^f column[f] (n = log2 T)")],
                    counts=dict(f2_rows=len(f2), f128_rows=len(f128) + 1, z_bits=Z_BITS))
    defs = []
    for layer, name, col, guards, sources in definitions():
        defs.append(dict(column=wid(col), select=[dict(guard=ids(g), source=ids(s))
                                                  for g, s in zip(guards, sources)],
                         virtual=True, owner=layer))
    dag = dict(version=VERSION, semantics="z[column] = XOR_k (XOR_guard z)(XOR_source z); evaluate in list order "
                                          "(DL-M2 blocks, then DL-M1 blocks)", definitions=defs)
    layout = dict(version=VERSION, z_bits=Z_BITS, blocks=blocks, column_to_z=column_to_z,
                  committed_bits_per_row=sum(b["size"] for b in blocks if b["kind"] == "direct"))
    return matrices, dag, layout


# --------------------------------------------------------------------------------------------
# Independent honest-row oracle (Python ints)
# --------------------------------------------------------------------------------------------

def s64(v):
    return v - (1 << 64) if v >> 63 else v


def sext32(v):
    v &= 0xFFFFFFFF
    return (v | (MASK ^ 0xFFFFFFFF)) if v >> 31 else v


def tdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def eval_op(op, xv, yv):
    """RV64M semantics (M1), from integer arithmetic."""
    xs, ys = s64(xv), s64(yv)
    if op == "MUL":
        return (xv * yv) & MASK
    if op == "MULH":
        return ((xs * ys) >> 64) & MASK
    if op == "MULHSU":
        return ((xs * yv) >> 64) & MASK
    if op == "MULHU":
        return (xv * yv) >> 64
    if op == "MULW":
        return sext32(xv * yv)
    if op in ("DIV", "REM", "DIVW", "REMW"):
        W = op.endswith("W")
        a = s64(sext32(xv)) if W else xs
        b = s64(sext32(yv)) if W else ys
        lim = 1 << (31 if W else 63)
        if b == 0:
            q, r = -1, a
        elif a == -lim and b == -1:
            q, r = (lim if W else -lim), 0
        else:
            q = tdiv(a, b)
            r = a - b * q
        v = q if op.startswith("DIV") else r
        return sext32(v) if W else v & MASK
    W = op.endswith("W")
    a = xv & 0xFFFFFFFF if W else xv
    b = yv & 0xFFFFFFFF if W else yv
    if b == 0:
        q, r = MASK, a
    else:
        q, r = a // b, a % b
    v = q if op.startswith("DIVU") else r
    return sext32(v) if W else v


def carries(u, v, cin=0):
    """c_1..c_64 of u + v + cin as a 64-bit list."""
    out, c = [], cin
    for f in range(64):
        uf, vf = (u >> f) & 1, (v >> f) & 1
        c = (uf & vf) | (uf & c) | (vf & c)
        out.append(c)
    return out


def bits_to_int(bits):
    return sum(b << i for i, b in enumerate(bits))


def honest_row(op, xv, yv, tau=0):
    """The committed M-row values (M4) for one M cycle, and the Router values."""
    wv = eval_op(op, xv, yv)
    kbits = 1 << M_OPS.index(op)
    ycarry = carries(yv, MASK)  # carry[k] of y + (2^64 - 1), k = 1..64
    qv = rv = 0
    zr = ov = 0
    if op in ("MUL", "MULH", "MULHSU", "MULHU"):
        prod = xv * yv
        qv = prod >> 64 if op == "MUL" else prod & MASK
    elif op == "MULW":
        qv = (xv & 0xFFFFFFFF) * (yv & 0xFFFFFFFF)
    else:
        W = op.endswith("W")
        signed = op in ("DIV", "REM", "DIVW", "REMW")
        if signed:
            a = s64(sext32(xv)) if W else s64(xv)
            b = s64(sext32(yv)) if W else s64(yv)
            lim = 1 << (31 if W else 63)
            if b == 0:
                qs, rs = -1, a
            elif a == -lim and b == -1:
                qs, rs = (lim if W else -lim), 0
                ov = 0 if W else 1
            else:
                qs = tdiv(a, b)
                rs = a - b * qs
            qv, rv = qs & MASK, rs & MASK
        else:
            a = xv & 0xFFFFFFFF if W else xv
            b = yv & 0xFFFFFFFF if W else yv
            qv, rv = (MASK, a) if b == 0 else (a // b, a % b)
        zr = int(rv == 0)
    if op in M_OPS[:5]:
        zr = int(rv == 0)
    row = dict(x=xv, y=yv, w=wv, cc=bits_to_int(ycarry), k=kbits, Q=qv, R=rv, T=tau)
    # The chains need the defined columns: evaluate DL-M2 from the inputs (C1..C4 enter only via
    # c3 in lo/E, which is solved below), then set the chains as the honest carries.
    z = solve_row(row, chains=None)
    lo_v = val(z, "m.lo") if op in M_OPS[:5] else None
    if op not in M_OPS[:5]:
        # lo = x' - R (mod 2^64) and C3 = carries of lo + R.
        W = op.endswith("W")
        signed = op in ("DIV", "REM", "DIVW", "REMW")
        xp = (sext32(xv) if signed else xv & 0xFFFFFFFF) if W else xv
        lo_v = (xp - rv) & MASK
    c3b = carries(lo_v, rv)
    z = solve_row(row, chains=dict(C3=c3b, C1=[0] * 64, C2=[0] * 64, C4=[0] * 64, zr=zr, ov=ov))
    e_v, p_v, pp_v = val(z, "m.E"), val(z, "m.p"), val(z, "m.pp")
    c1b = carries(e_v, p_v)
    s1 = (e_v + p_v) & MASK
    c2b = carries(s1, pp_v)
    sxv = z[s_x]
    aw = val(z, "m.R") ^ (MASK if sxv else 0)
    z = solve_row(row, chains=dict(C3=c3b, C1=c1b, C2=c2b, C4=[0] * 64, zr=zr, ov=ov))
    c4b = carries(aw, val(z, "m.yn"), sxv)
    chains = dict(C3=c3b, C1=c1b, C2=c2b, C4=c4b, zr=zr, ov=ov)
    return row, chains


def solve_row(row, chains):
    """z_M of one row from the Router values, Q, R, T and the chains (None: zero chains)."""
    zz = [0] * (1 << Z_BITS)
    zz[CONST_Z] = 1
    for name in ("x", "y", "w", "cc", "Q", "R"):
        for f in range(64):
            zz[z("m." + name, f)] = (row[name] >> f) & 1
    for f in range(32):
        zz[T(f)] = (row["T"] >> f) & 1
    for f in range(13):
        zz[k(f)] = (row["k"] >> f) & 1
    if chains is not None:
        for name in ("C1", "C2", "C3", "C4"):
            for f in range(64):
                zz[z("m." + name, f)] = chains[name][f]
        zz[Z_R] = chains["zr"]
        zz[OV] = chains["ov"]
    ev = lambda form: sum(zz[c] for c in form) & 1  # noqa: E731
    for _, _, col, guards, sources in definitions():
        zz[col] = 0
        for g, s in zip(guards, sources):
            zz[col] ^= ev(g) & ev(s)
    return zz


def val(zz, block, width=64):
    return sum(zz[z(block, f)] << f for f in range(width))


def check_rows(zz, n=24):
    """Failing row labels (R2_M, R128_M incl. tau_zero) of one z_M row."""
    ev = lambda form: sum(zz[c] for c in form) & 1  # noqa: E731
    bad = [l for l, a, b, c in f2_rows() if (ev(a) & ev(b)) != ev(c)]
    for l, g, bw in f128_rows() + (tau_zero_row(n),):
        if ev(g):
            acc = 0
            for c, v in bw.items():
                if zz[c]:
                    acc ^= v
            if acc:
                bad.append(l)
    return bad


def intmul_ok(zz):
    return val(zz, "m.a") * val(zz, "m.b") == (val(zz, "m.hi") << 64) + val(zz, "m.lo")


def edge_values():
    base = [0, 1, 2, 3, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000, (1 << 63) - 1, 1 << 63,
            MASK - 1, MASK, 0xFFFFFFFF80000000, 0x8000000080000000, 0x123456789ABCDEF0, 7]
    return base


def honest_z(op, xv, yv, tau=0):
    row, chains = honest_row(op, xv, yv, tau)
    return row, solve_row(row, chains)


COMMITTED = ("m.Q", "m.R", "m.C1", "m.C2", "m.C3", "m.C4", "m.T")


def liveness(n=24, samples=40, seed=3):
    """Committed M columns that no row rejects when flipped (M14 item 2), over honest rows of
    every op (flipping a column and re-solving the definitions); IntMul counts as a row."""
    rng = random.Random(seed)
    witnesses = []
    for op in M_OPS:
        for _ in range(samples):
            xv, yv = rng.choice(edge_values() + [rng.getrandbits(64)]), rng.choice(edge_values() + [rng.getrandbits(64)])
            witnesses.append(honest_row(op, xv, yv, tau=rng.getrandbits(n)))
    alive = set()
    for row, chains in witnesses:
        for name in COMMITTED:
            width = 32 if name == "m.T" else 64
            for f in range(width):
                if (name, f) in alive:
                    continue
                r2, ch2 = dict(row), {key: (list(v) if isinstance(v, list) else v) for key, v in chains.items()}
                if name in ("m.Q", "m.R"):
                    r2[name[2:]] ^= 1 << f
                elif name == "m.T":
                    r2["T"] ^= 1 << f
                elif name == "m.C1" and f == 63:
                    ch2["zr"] ^= 1
                elif name == "m.C2" and f == 63:
                    ch2["ov"] ^= 1
                else:
                    ch2[name[2:]][f] ^= 1
                zz = solve_row(r2, ch2)
                if name == "m.T" and f < n:
                    alive.add((name, f))  # tau bits below n are bound by the M Router and Trees M
                elif check_rows(zz, n) or not intmul_ok(zz):
                    alive.add((name, f))
    return [(name, f) for name in COMMITTED for f in range(32 if name == "m.T" else 64) if (name, f) not in alive]


if __name__ == "__main__":
    bad = 0
    rng = random.Random(1)
    for op in M_OPS:
        pairs = list(itertools.product(edge_values(), repeat=2))
        pairs += [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(500)]
        for xv, yv in pairs:
            row, zz = honest_z(op, xv, yv)
            if check_rows(zz) or not intmul_ok(zz):
                bad += 1
    print("honest M rows failing:", bad)
